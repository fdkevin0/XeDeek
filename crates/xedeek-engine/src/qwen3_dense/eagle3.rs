//! 1-layer linear-chain EAGLE-3 speculative drafter (direct HF Safetensors load):
//! weight/KV/L2 loading, `fc` projection, dual-RMSNorm `2*H` QKV forward, and Top-64 logits.

use std::path::Path;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{
    inspect_hf_draft_dir, load_fused_gate_up, load_fused_qkv, load_linear, load_norm_f32,
    HfDraftFamily, SafetensorsLoader,
};
use xedeek_l0::{
    ComputeSink, DeviceArena, DeviceBuffer, GroupCount, GroupSize, HotKernel, ImmediateList,
    KernelCatalog, KernelUnit, L0Context, L0Error, L0Result, LaunchArgs, PinnedHostBuffer,
};

use crate::causal_target::{
    capture_aux_slice, upload_bytes_arena, upload_f32_arena, with_upload_ring, DevSlice, ZERO_ALLOC,
};
use crate::kernels::fused_w4a16_gate_up_silu;
use crate::kv::paged::fused_qknorm_rope_kvwrite;
use crate::kv::paged::{PagedKvConfig, PagedKvDevice};
use crate::lm_head::{LmHeadDevice, WeightQuant, LM_VERIFY_TOPK};
use crate::qwen3_dense::loader::{build_rope_tables, stage_embed_rows, upload_buf};
use crate::EngineError;

pub(crate) const EAGLE_CHUNK_M: usize = 256;
pub(crate) const EAGLE_AUX_QUEUE_CAP: usize = 64;

pub(crate) struct Eagle3Drafter {
    cfg: ModelConfig,
    pub(crate) max_ctx: usize,
    #[expect(dead_code, reason = "owns device weight slabs referenced via DevSlice")]
    weight_arena: DeviceArena,
    ws_arena: DeviceArena,
    d_fc_w: DevSlice,
    d_fc_s: DevSlice,
    d_final_norm: DevSlice,
    lm_head: LmHeadDevice,
    draft_vocab_map: Vec<i32>,
    kv: PagedKvDevice,
    l2_boundary_aux: Vec<Vec<u8>>,
    attn_norm: DevSlice,
    hidden_norm: DevSlice,
    qkv_w: DevSlice,
    qkv_s: DevSlice,
    q_norm: DevSlice,
    k_norm: DevSlice,
    o_w: DevSlice,
    o_s: DevSlice,
    mlp_norm: DevSlice,
    gate_up_w: DevSlice,
    gate_up_s: DevSlice,
    down_w: DevSlice,
    down_s: DevSlice,
    d_rope_cos: DeviceBuffer,
    d_rope_sin: DeviceBuffer,
    d_eagle_emb: DevSlice,
    d_eagle_h_state: DevSlice,
    d_eagle_qkv_in: DevSlice,
    d_residual: DevSlice,
    d_norm: DevSlice,
    d_qkv: DevSlice,
    d_q_rot: DevSlice,
    d_attn_out: DevSlice,
    d_mlp_mid: DevSlice,
    d_aux_queue: DeviceBuffer,
    d_boundary_aux: DeviceBuffer,
    h_boundary_aux: PinnedHostBuffer,
    h_embed_stage: PinnedHostBuffer,
    pub(crate) vram_bytes: u64,
}

impl Eagle3Drafter {
    pub(crate) fn load(
        ctx: &L0Context,
        list: &mut ImmediateList,
        draft_dir: &Path,
        target_cfg: &ModelConfig,
        max_ctx: usize,
        kv_quant: KvQuantMode,
        target_l2_mb: usize,
    ) -> Result<Self, EngineError> {
        let manifest = inspect_hf_draft_dir(draft_dir)?;
        if manifest.draft_family != Some(HfDraftFamily::Eagle3) {
            return Err(EngineError::Runtime(format!(
                "expected EAGLE-3 HF directory at {}",
                draft_dir.display()
            )));
        }
        let loader = SafetensorsLoader::open(draft_dir)?;
        let fp8_block = manifest.fp8_block_size;
        let mut cfg = manifest.config;

        let lp = ["layers.0", "midlayer", "model.layers.0"]
            .into_iter()
            .find(|c| loader.has(&format!("{c}.self_attn.q_proj.weight")))
            .ok_or_else(|| {
                EngineError::Runtime(format!(
                    "could not detect EAGLE-3 layer prefix in {}",
                    draft_dir.display()
                ))
            })?;
        let has_qk_norm = loader.has(&format!("{lp}.self_attn.q_norm.weight"))
            && loader.has(&format!("{lp}.self_attn.k_norm.weight"));
        cfg.has_qk_norm = has_qk_norm;

        if cfg.aux_layers().iter().all(|&id| id == 0)
            && cfg.num_aux_layers == 3
            && target_cfg.num_hidden_layers >= 4
        {
            cfg.aux_layer_ids[0] = 2;
            cfg.aux_layer_ids[1] = target_cfg.num_hidden_layers / 2;
            cfg.aux_layer_ids[2] = target_cfg.num_hidden_layers.saturating_sub(3);
        }

        let fc_key = loader
            .find_first(&["fc.weight", "model.fc.weight"])
            .ok_or_else(|| EngineError::Runtime("EAGLE-3 missing fc.weight".into()))?;
        let fc_prefix = fc_key.strip_suffix(".weight").unwrap_or("fc");
        let norm_key = loader
            .find_first(&["norm.weight", "model.norm.weight"])
            .ok_or_else(|| EngineError::Runtime("EAGLE-3 missing norm.weight".into()))?;
        let lm_key = loader
            .find_first(&["lm_head.weight", "model.lm_head.weight"])
            .ok_or_else(|| EngineError::Runtime("EAGLE-3 missing lm_head.weight".into()))?;
        let lm_prefix = lm_key.strip_suffix(".weight").unwrap_or("lm_head");

        let lm_packed = load_linear(&loader, lm_prefix, TensorDType::W4A16G128, fp8_block)?;
        cfg.active_lm_head_vocab = lm_packed.rows() as u32;
        cfg.validate()?;
        if cfg.family != xedeek_core::ModelFamily::Eagle3Draft
            || cfg.num_hidden_layers != 1
            || cfg.head_dim != 128
        {
            return Err(EngineError::Runtime(
                "Eagle3Drafter requires 1-layer head_dim=128 EAGLE-3 HF directory".into(),
            ));
        }
        if cfg.hidden_size != target_cfg.hidden_size || cfg.vocab_size != target_cfg.vocab_size {
            return Err(EngineError::Runtime(
                "EAGLE-3 hidden_size/vocab_size mismatch with Target".into(),
            ));
        }
        cfg.normalize_active_vocab();
        let max_ctx = max_ctx.min(cfg.max_position_embeddings as usize).max(1);
        let lm_head = LmHeadDevice::load_from_packed(ctx, list, &lm_packed, 1)?;
        let active_vocab = lm_packed.rows();
        drop(lm_packed);

        let draft_vocab_map = if let Some(d2t_key) = loader.find_first(&["d2t", "model.d2t"]) {
            let (_, d2t) = loader.load_i64(d2t_key)?;
            if d2t.len() != active_vocab {
                return Err(EngineError::Runtime(format!(
                    "EAGLE-3 d2t length {} != lm_head rows {active_vocab}",
                    d2t.len()
                )));
            }
            let mut mapped = Vec::with_capacity(d2t.len());
            for (i, &delta) in d2t.iter().enumerate() {
                let tid = (i as i64) + delta;
                if tid < 0 || tid >= i64::from(cfg.vocab_size) {
                    return Err(EngineError::Runtime(format!(
                        "EAGLE-3 d2t entry produced out-of-range target ID {tid}"
                    )));
                }
                mapped.push(tid as i32);
            }
            mapped
        } else {
            if cfg.active_lm_head_vocab < cfg.vocab_size {
                return Err(EngineError::Runtime(
                    "pruned EAGLE-3 LM head missing d2t tensor".into(),
                ));
            }
            Vec::new()
        };

        let l2_mb = if target_l2_mb > 0 { 32 } else { 0 };
        let kv_cfg = PagedKvConfig::from_qwen3_config(&cfg, max_ctx, kv_quant, l2_mb)?;
        let kv = PagedKvDevice::new(ctx, kv_cfg)?;
        let l2_cap = kv.l2_stats().0;

        let (h, inter, q_dim, qkv_dim, qkv_in, fc_in) = (
            cfg.hidden_size as usize,
            cfg.intermediate_size as usize,
            cfg.q_dim() as usize,
            cfg.qkv_dim() as usize,
            cfg.effective_qkv_in_dim() as usize,
            cfg.eagle_fc_in_dim() as usize,
        );
        let w4 = WeightQuant::W4A16G128;

        // Pass 1: reserve exact DeviceArena sizes upfront.
        let mut weight_arena = DeviceArena::new();
        let (a_fc_w, a_fc_s, a_fn) = (
            weight_arena.reserve(w4.qweight_bytes(h, fc_in))?,
            weight_arena.reserve(w4.scale_bytes(h, fc_in))?,
            weight_arena.reserve(h * 4)?,
        );
        let (a_an, a_hn, a_qkv_w, a_qkv_s) = (
            weight_arena.reserve(h * 4)?,
            weight_arena.reserve(h * 4)?,
            weight_arena.reserve(w4.qweight_bytes(qkv_dim, qkv_in))?,
            weight_arena.reserve(w4.scale_bytes(qkv_dim, qkv_in))?,
        );
        let (a_qn, a_kn) = if has_qk_norm {
            (
                weight_arena.reserve(128 * 4)?,
                weight_arena.reserve(128 * 4)?,
            )
        } else {
            (ZERO_ALLOC, ZERO_ALLOC)
        };
        let (a_ow, a_os, a_mn, a_guw, a_gus, a_dw, a_ds) = (
            weight_arena.reserve(w4.qweight_bytes(h, q_dim))?,
            weight_arena.reserve(w4.scale_bytes(h, q_dim))?,
            weight_arena.reserve(h * 4)?,
            weight_arena.reserve(w4.qweight_bytes(2 * inter, h))?,
            weight_arena.reserve(w4.scale_bytes(2 * inter, h))?,
            weight_arena.reserve(w4.qweight_bytes(h, inter))?,
            weight_arena.reserve(w4.scale_bytes(h, inter))?,
        );
        weight_arena.materialize(ctx)?;

        // Pass 2: load from Safetensors and upload to DeviceArena via staging ring.
        let (
            d_fc_w,
            d_fc_s,
            d_final_norm,
            attn_norm,
            hidden_norm,
            qkv_w,
            qkv_s,
            q_norm,
            k_norm,
            o_w,
            o_s,
            mlp_norm,
            gate_up_w,
            gate_up_s,
            down_w,
            down_s,
        ) = with_upload_ring(ctx, list, |ring, list| {
            let fc_p = load_linear(&loader, fc_prefix, TensorDType::W4A16G128, fp8_block)?;
            let (d_fc_w, d_fc_s) = (
                DevSlice::from_alloc(&weight_arena, a_fc_w)?,
                DevSlice::from_alloc(&weight_arena, a_fc_s)?,
            );
            upload_bytes_arena(&mut weight_arena, list, ring, d_fc_w, fc_p.qweight_bytes())?;
            upload_bytes_arena(&mut weight_arena, list, ring, d_fc_s, fc_p.scale_bytes())?;
            drop(fc_p);

            let d_final_norm = DevSlice::from_alloc(&weight_arena, a_fn)?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                d_final_norm,
                &load_norm_f32(&loader, norm_key, false)?,
            )?;

            let attn_norm = DevSlice::from_alloc(&weight_arena, a_an)?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                attn_norm,
                &load_norm_f32(&loader, &format!("{lp}.input_layernorm.weight"), false)?,
            )?;
            let hidden_norm = DevSlice::from_alloc(&weight_arena, a_hn)?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                hidden_norm,
                &load_norm_f32(&loader, &format!("{lp}.hidden_norm.weight"), false)?,
            )?;

            let qkv_p = load_fused_qkv(
                &loader,
                &format!("{lp}.self_attn.q_proj"),
                &format!("{lp}.self_attn.k_proj"),
                &format!("{lp}.self_attn.v_proj"),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            let (qkv_w, qkv_s) = (
                DevSlice::from_alloc(&weight_arena, a_qkv_w)?,
                DevSlice::from_alloc(&weight_arena, a_qkv_s)?,
            );
            upload_bytes_arena(&mut weight_arena, list, ring, qkv_w, qkv_p.qweight_bytes())?;
            upload_bytes_arena(&mut weight_arena, list, ring, qkv_s, qkv_p.scale_bytes())?;
            drop(qkv_p);

            let (q_norm, k_norm) = if has_qk_norm {
                let qn = DevSlice::from_alloc(&weight_arena, a_qn)?;
                let kn = DevSlice::from_alloc(&weight_arena, a_kn)?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    qn,
                    &load_norm_f32(&loader, &format!("{lp}.self_attn.q_norm.weight"), false)?,
                )?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    kn,
                    &load_norm_f32(&loader, &format!("{lp}.self_attn.k_norm.weight"), false)?,
                )?;
                (qn, kn)
            } else {
                (DevSlice::null(), DevSlice::null())
            };

            let o_p = load_linear(
                &loader,
                &format!("{lp}.self_attn.o_proj"),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            let (o_w, o_s) = (
                DevSlice::from_alloc(&weight_arena, a_ow)?,
                DevSlice::from_alloc(&weight_arena, a_os)?,
            );
            upload_bytes_arena(&mut weight_arena, list, ring, o_w, o_p.qweight_bytes())?;
            upload_bytes_arena(&mut weight_arena, list, ring, o_s, o_p.scale_bytes())?;
            drop(o_p);

            let mlp_norm = DevSlice::from_alloc(&weight_arena, a_mn)?;
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                mlp_norm,
                &load_norm_f32(
                    &loader,
                    &format!("{lp}.post_attention_layernorm.weight"),
                    false,
                )?,
            )?;

            let gu_p = load_fused_gate_up(
                &loader,
                &format!("{lp}.mlp.gate_proj"),
                &format!("{lp}.mlp.up_proj"),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            let (gate_up_w, gate_up_s) = (
                DevSlice::from_alloc(&weight_arena, a_guw)?,
                DevSlice::from_alloc(&weight_arena, a_gus)?,
            );
            upload_bytes_arena(
                &mut weight_arena,
                list,
                ring,
                gate_up_w,
                gu_p.qweight_bytes(),
            )?;
            upload_bytes_arena(&mut weight_arena, list, ring, gate_up_s, gu_p.scale_bytes())?;
            drop(gu_p);

            let dn_p = load_linear(
                &loader,
                &format!("{lp}.mlp.down_proj"),
                TensorDType::W4A16G128,
                fp8_block,
            )?;
            let (down_w, down_s) = (
                DevSlice::from_alloc(&weight_arena, a_dw)?,
                DevSlice::from_alloc(&weight_arena, a_ds)?,
            );
            upload_bytes_arena(&mut weight_arena, list, ring, down_w, dn_p.qweight_bytes())?;
            upload_bytes_arena(&mut weight_arena, list, ring, down_s, dn_p.scale_bytes())?;
            drop(dn_p);
            Ok((
                d_fc_w,
                d_fc_s,
                d_final_norm,
                attn_norm,
                hidden_norm,
                qkv_w,
                qkv_s,
                q_norm,
                k_norm,
                o_w,
                o_s,
                mlp_norm,
                gate_up_w,
                gate_up_s,
                down_w,
                down_s,
            ))
        })?;
        let mut ws_arena = DeviceArena::new();
        let (r_emb, r_hst, r_qkv_in, r_res, r_nrm, r_qkv, r_qr, r_ao, r_mlp) = (
            ws_arena.reserve(EAGLE_CHUNK_M * h * 2)?,
            ws_arena.reserve(EAGLE_CHUNK_M * h * 2)?,
            ws_arena.reserve(EAGLE_CHUNK_M * qkv_in * 2)?,
            ws_arena.reserve(EAGLE_CHUNK_M * h * 2)?,
            ws_arena.reserve(EAGLE_CHUNK_M * h * 2)?,
            ws_arena.reserve(EAGLE_CHUNK_M * qkv_dim * 2)?,
            ws_arena.reserve(EAGLE_CHUNK_M * q_dim * 2)?,
            ws_arena.reserve(EAGLE_CHUNK_M * q_dim * 2)?,
            ws_arena.reserve(EAGLE_CHUNK_M * inter * 2)?,
        );
        ws_arena.materialize(ctx)?;

        let (cos_b, sin_b) = build_rope_tables(max_ctx, 128, cfg.rope_theta);
        let d_rope_cos = upload_buf(ctx, list, &cos_b)?;
        let d_rope_sin = upload_buf(ctx, list, &sin_b)?;
        let d_aux_queue = DeviceBuffer::alloc_aligned(ctx, EAGLE_AUX_QUEUE_CAP * fc_in * 2)?;
        let d_boundary_aux = DeviceBuffer::alloc_aligned(ctx, fc_in * 2)?;
        let h_boundary_aux = PinnedHostBuffer::alloc_aligned(ctx, fc_in * 2)?;
        let h_embed_stage = PinnedHostBuffer::alloc_aligned(ctx, EAGLE_CHUNK_M * h * 2)?;

        let vram_bytes = weight_arena.total_allocated_bytes() as u64
            + ws_arena.total_allocated_bytes() as u64
            + (d_rope_cos.len() + d_rope_sin.len() + d_aux_queue.len() + d_boundary_aux.len())
                as u64
            + kv.vram_bytes()
            + lm_head.vram_bytes();
        let (
            d_eagle_emb,
            d_eagle_h_state,
            d_eagle_qkv_in,
            d_residual,
            d_norm,
            d_qkv,
            d_q_rot,
            d_attn_out,
            d_mlp_mid,
        ) = (
            DevSlice::from_alloc(&ws_arena, r_emb)?,
            DevSlice::from_alloc(&ws_arena, r_hst)?,
            DevSlice::from_alloc(&ws_arena, r_qkv_in)?,
            DevSlice::from_alloc(&ws_arena, r_res)?,
            DevSlice::from_alloc(&ws_arena, r_nrm)?,
            DevSlice::from_alloc(&ws_arena, r_qkv)?,
            DevSlice::from_alloc(&ws_arena, r_qr)?,
            DevSlice::from_alloc(&ws_arena, r_ao)?,
            DevSlice::from_alloc(&ws_arena, r_mlp)?,
        );

        Ok(Self {
            cfg,
            max_ctx,
            weight_arena,
            ws_arena,
            d_fc_w,
            d_fc_s,
            d_final_norm,
            lm_head,
            draft_vocab_map,
            kv,
            l2_boundary_aux: vec![Vec::new(); l2_cap],
            attn_norm,
            hidden_norm,
            qkv_w,
            qkv_s,
            q_norm,
            k_norm,
            o_w,
            o_s,
            mlp_norm,
            gate_up_w,
            gate_up_s,
            down_w,
            down_s,
            d_rope_cos,
            d_rope_sin,
            d_eagle_emb,
            d_eagle_h_state,
            d_eagle_qkv_in,
            d_residual,
            d_norm,
            d_qkv,
            d_q_rot,
            d_attn_out,
            d_mlp_mid,
            d_aux_queue,
            d_boundary_aux,
            h_boundary_aux,
            h_embed_stage,
            vram_bytes,
        })
    }

    pub(crate) fn aux_layer_ids(&self) -> Vec<u32> {
        self.cfg.aux_layers().to_vec()
    }

    pub(crate) fn prefill_kv_chunk(
        &mut self,
        embed_mmap: &[u8],
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        tokens: &[i32],
        aux_dev: u64,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let mut off = 0usize;
        let fc_in = self.cfg.eagle_fc_in_dim() as usize;
        let hidden = self.cfg.hidden_size as i32;
        while off < tokens.len() {
            let cm = (tokens.len() - off).min(EAGLE_CHUNK_M);
            let aux_ptr = aux_dev + (off * fc_in * 2) as u64;
            xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                list,
                aux_ptr,
                self.d_fc_w.addr,
                self.d_fc_s.addr,
                self.d_eagle_h_state.addr,
                cm as i32,
                hidden,
                fc_in as i32,
                None,
                None,
                &[],
            )?;
            self.forward_1layer(
                embed_mmap,
                catalog,
                list,
                &tokens[off..off + cm],
                pos_start + off,
                false,
                false,
            )?;
            off += cm;
        }
        Ok(())
    }

    pub(crate) fn project_fc(
        &self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        aux_dev: u64,
        m: usize,
    ) -> Result<(), EngineError> {
        xedeek_l0::W4a16Kernels::new(catalog)
            .w4a16_linear(
                list,
                aux_dev,
                self.d_fc_w.addr,
                self.d_fc_s.addr,
                self.d_eagle_h_state.addr,
                m as i32,
                self.cfg.hidden_size as i32,
                self.cfg.eagle_fc_in_dim() as i32,
                None,
                None,
                &[],
            )
            .map_err(EngineError::from)
    }

    pub(crate) fn forward_1layer(
        &mut self,
        embed_mmap: &[u8],
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        tokens: &[i32],
        pos_start: usize,
        run_lm_head: bool,
        save_h_state: bool,
    ) -> Result<(), EngineError> {
        let m = tokens.len();
        let (m_i32, hidden, inter) = (
            m as i32,
            self.cfg.hidden_size as i32,
            self.cfg.intermediate_size as i32,
        );
        let (n_heads, n_kv) = (
            self.cfg.num_attention_heads as i32,
            self.cfg.num_key_value_heads as i32,
        );
        let (q_dim, qkv_dim, qkv_in) = (
            self.cfg.q_dim() as i32,
            self.cfg.qkv_dim() as i32,
            self.cfg.effective_qkv_in_dim() as i32,
        );
        let eps = self.cfg.rms_norm_eps;

        let emb_bytes = stage_embed_rows(
            embed_mmap,
            self.cfg.vocab_size,
            hidden as usize,
            tokens,
            &mut self.h_embed_stage,
        )?;
        self.kv.ensure_tokens(list, pos_start + m)?;
        self.d_eagle_emb.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.h_embed_stage,
            0,
            emb_bytes,
            None,
            &[],
        )?;

        eagle3_dual_rmsnorm_concat(
            catalog,
            list,
            self.d_eagle_emb.addr,
            self.d_eagle_h_state.addr,
            self.attn_norm.addr,
            self.hidden_norm.addr,
            self.d_eagle_qkv_in.addr,
            Some(self.d_residual.addr),
            m_i32,
            hidden,
            eps,
            self.cfg.norm_before_residual,
        )?;
        xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
            list,
            self.d_eagle_qkv_in.addr,
            self.qkv_w.addr,
            self.qkv_s.addr,
            self.d_qkv.addr,
            m_i32,
            qkv_dim,
            qkv_in,
            None,
            None,
            &[],
        )?;

        let kv_l = self.kv.layer(0)?;
        let (pt_addr, is_q4) = (self.kv.page_table_addr(), self.kv.is_q4());
        fused_qknorm_rope_kvwrite(
            catalog,
            list,
            self.d_qkv.addr,
            self.q_norm.opt_addr(),
            self.k_norm.opt_addr(),
            self.d_rope_cos.device_addr(),
            self.d_rope_sin.device_addr(),
            self.d_q_rot.addr,
            kv_l.k_pages_addr(),
            kv_l.k_scales_addr(),
            kv_l.v_pages_addr(),
            kv_l.v_scales_addr(),
            pt_addr,
            m_i32,
            pos_start as i32,
            None,
            n_heads,
            n_kv,
            eps,
            is_q4,
        )?;
        if m <= 8 {
            xedeek_l0::AttnKernels::new(catalog).gqa_flash_decoding(
                list,
                self.d_q_rot.addr,
                kv_l.k_pages_addr(),
                kv_l.k_scales_addr(),
                kv_l.v_pages_addr(),
                kv_l.v_scales_addr(),
                pt_addr,
                self.d_attn_out.addr,
                m_i32,
                pos_start as i32,
                None,
                n_heads,
                n_kv,
                0,
                is_q4,
                None,
                &[],
            )?;
        } else {
            xedeek_l0::AttnKernels::new(catalog).gqa_xmx_prefill_128(
                list,
                self.d_q_rot.addr,
                kv_l.k_pages_addr(),
                kv_l.k_scales_addr(),
                kv_l.v_pages_addr(),
                kv_l.v_scales_addr(),
                pt_addr,
                self.d_attn_out.addr,
                m_i32,
                pos_start as i32,
                n_heads,
                n_kv,
                is_q4,
                None,
                &[],
            )?;
        }
        xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
            list,
            self.d_attn_out.addr,
            self.o_w.addr,
            self.o_s.addr,
            self.d_residual.addr,
            m_i32,
            hidden,
            q_dim,
            Some(self.d_residual.addr),
            None,
            &[],
        )?;
        xedeek_l0::MiscKernels::new(catalog).rmsnorm(
            list,
            self.d_residual.addr,
            self.mlp_norm.addr,
            self.d_norm.addr,
            m_i32,
            hidden,
            eps,
            None,
            &[],
        )?;
        fused_w4a16_gate_up_silu(
            catalog,
            list,
            self.d_norm.addr,
            self.gate_up_w.addr,
            self.gate_up_s.addr,
            self.d_mlp_mid.addr,
            m_i32,
            inter,
            hidden,
        )?;

        if m == 1 && save_h_state {
            xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                list,
                self.d_mlp_mid.addr,
                self.down_w.addr,
                self.down_s.addr,
                self.d_eagle_h_state.addr,
                1,
                hidden,
                inter,
                Some(self.d_residual.addr),
                None,
                &[],
            )?;
            if !run_lm_head {
                return Ok(());
            }
            xedeek_l0::MiscKernels::new(catalog).rmsnorm(
                list,
                self.d_eagle_h_state.addr,
                self.d_final_norm.addr,
                self.d_norm.addr,
                1,
                hidden,
                eps,
                None,
                &[],
            )?;
        } else {
            xedeek_l0::W4a16Kernels::new(catalog).w4a16_linear(
                list,
                self.d_mlp_mid.addr,
                self.down_w.addr,
                self.down_s.addr,
                self.d_residual.addr,
                m_i32,
                hidden,
                inter,
                Some(self.d_residual.addr),
                None,
                &[],
            )?;
            let last_row = self
                .d_residual
                .offset_bytes((m - 1) * (hidden as usize) * 2)
                .addr;
            if save_h_state {
                capture_aux_slice(
                    catalog,
                    list,
                    last_row,
                    self.d_eagle_h_state.addr,
                    1,
                    hidden,
                    1,
                    0,
                )?;
            }
            if !run_lm_head {
                return Ok(());
            }
            xedeek_l0::MiscKernels::new(catalog).rmsnorm(
                list,
                last_row,
                self.d_final_norm.addr,
                self.d_norm.addr,
                1,
                hidden,
                eps,
                None,
                &[],
            )?;
        }
        Ok(())
    }

    pub(crate) fn draft_topk64_mapped(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        vals: &mut [f32; LM_VERIFY_TOPK],
        ids: &mut [i32; LM_VERIFY_TOPK],
    ) -> Result<(), EngineError> {
        self.lm_head
            .forward_verify_topk64(catalog, list, self.d_norm.addr, 1, vals, ids)?;
        if !self.draft_vocab_map.is_empty() {
            for id in ids.iter_mut() {
                if let Some(&mapped) = self.draft_vocab_map.get(*id as usize) {
                    *id = mapped;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn aux_row_bytes(&self) -> usize {
        (self.cfg.eagle_fc_in_dim() as usize) * 2
    }

    pub(crate) fn kv_l2_stats(&self) -> (usize, usize, u64) {
        self.kv.l2_stats()
    }

    pub(crate) fn reset_kv(&mut self) {
        self.kv.reset();
    }

    pub(crate) fn clear_prefix_cache(&mut self) {
        self.kv.clear_l2();
        for b in &mut self.l2_boundary_aux {
            b.clear();
        }
    }

    pub(crate) fn truncate_kv(&mut self, pos: usize) {
        self.kv.truncate_to_tokens(pos);
    }

    pub(crate) fn match_l2_prefix(&mut self, prompt_ids: &[i32], max_toks: usize) -> Vec<usize> {
        self.kv.match_l2_prefix(prompt_ids, max_toks)
    }

    pub(crate) fn capture_boundary_aux(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        src_row: u64,
    ) -> Result<Vec<u8>, EngineError> {
        let fc_in = self.cfg.eagle_fc_in_dim() as usize;
        let aux_row_bytes = fc_in * 2;
        capture_aux_slice(
            catalog,
            list,
            src_row,
            self.d_boundary_aux.device_addr(),
            1,
            fc_in as i32,
            1,
            0,
        )?;
        list.copy_d2h(
            &mut self.h_boundary_aux,
            &self.d_boundary_aux,
            aux_row_bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        Ok(self.h_boundary_aux.as_bytes()[..aux_row_bytes].to_vec())
    }

    pub(crate) fn push_aux_to_queue(
        &self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        src_addr: u64,
        count: usize,
        queue_slot: usize,
    ) -> Result<(), EngineError> {
        let fc_in = self.cfg.eagle_fc_in_dim() as usize;
        let dst_q = self.d_aux_queue.device_addr() + (queue_slot * fc_in * 2) as u64;
        capture_aux_slice(
            catalog,
            list,
            src_addr,
            dst_q,
            count as i32,
            fc_in as i32,
            1,
            0,
        )
        .map_err(EngineError::from)
    }

    pub(crate) fn flush_aux_queue(
        &mut self,
        embed_mmap: &[u8],
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        tokens: &[i32],
        kv_pos: usize,
        keep_tail: bool,
    ) -> Result<(), EngineError> {
        let fc_in = self.cfg.eagle_fc_in_dim() as usize;
        let q_addr = self.d_aux_queue.device_addr();
        self.prefill_kv_chunk(embed_mmap, catalog, list, tokens, q_addr, kv_pos)?;
        if keep_tail {
            let tail_aux = q_addr + (tokens.len() * fc_in * 2) as u64;
            capture_aux_slice(catalog, list, tail_aux, q_addr, 1, fc_in as i32, 1, 0)?;
        }
        Ok(())
    }

    pub(crate) fn draft_step_from_queue(
        &mut self,
        embed_mmap: &[u8],
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        tokens: &[i32],
        kv_pos: usize,
        n_pending: usize,
        save_h_state: bool,
        vals: &mut [f32; LM_VERIFY_TOPK],
        ids: &mut [i32; LM_VERIFY_TOPK],
    ) -> Result<(), EngineError> {
        self.project_fc(catalog, list, self.d_aux_queue.device_addr(), n_pending)?;
        self.forward_1layer(
            embed_mmap,
            catalog,
            list,
            tokens,
            kv_pos,
            true,
            save_h_state,
        )?;
        self.draft_topk64_mapped(catalog, list, vals, ids)
    }

    pub(crate) fn draft_step_next(
        &mut self,
        embed_mmap: &[u8],
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        tok: i32,
        pos: usize,
        save_h_state: bool,
        vals: &mut [f32; LM_VERIFY_TOPK],
        ids: &mut [i32; LM_VERIFY_TOPK],
    ) -> Result<(), EngineError> {
        self.forward_1layer(embed_mmap, catalog, list, &[tok], pos, true, save_h_state)?;
        self.draft_topk64_mapped(catalog, list, vals, ids)
    }

    pub(crate) fn restore_l2_with_boundary(
        &mut self,
        embed_mmap: &[u8],
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        e_pages: &[usize],
        next_tok: i32,
        cached_tokens: usize,
    ) -> Result<bool, EngineError> {
        self.kv.restore_l2_pages(list, e_pages)?;
        let b_aux = &self.l2_boundary_aux[e_pages[e_pages.len() - 1]];
        if b_aux.len() != self.h_boundary_aux.len() {
            self.kv.reset();
            return Ok(false);
        }
        self.h_boundary_aux.write_bytes(b_aux)?;
        list.copy_h2d(
            &mut self.d_boundary_aux,
            &self.h_boundary_aux,
            b_aux.len(),
            None,
            &[],
        )?;
        let d_addr = self.d_boundary_aux.device_addr();
        self.prefill_kv_chunk(
            embed_mmap,
            catalog,
            list,
            &[next_tok],
            d_addr,
            cached_tokens - 1,
        )?;
        list.synchronize()?;
        Ok(true)
    }

    pub(crate) fn save_l2_with_boundary(
        &mut self,
        list: &mut ImmediateList,
        prefix: &[i32],
        cached_blocks: usize,
        full_blocks: usize,
        new_b_aux: &[Vec<u8>],
    ) -> Result<bool, EngineError> {
        if !self.kv.l2_enabled() {
            return Ok(false);
        }
        self.kv.save_l2_pages(list, prefix)?;
        let e_pages = self.kv.match_l2_prefix(prefix, prefix.len());
        for (b, &pid) in
            (cached_blocks..full_blocks).zip(e_pages.get(cached_blocks..full_blocks).unwrap_or(&[]))
        {
            if let Some(slot) = self.l2_boundary_aux.get_mut(pid) {
                slot.clone_from(&new_b_aux[b - cached_blocks]);
            }
        }
        Ok(true)
    }
}

/// EAGLE-3 fused dual RMSNorm (`embed` + `h_state` -> `[m, 2*hidden]`) + optional residual select.
fn eagle3_dual_rmsnorm_concat<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    embed: u64,
    h_state: u64,
    input_ln_w: u64,
    hidden_ln_w: u64,
    qkv_in_2h: u64,
    residual_out: Option<u64>,
    m: i32,
    hidden: i32,
    eps: f32,
    norm_before_residual: bool,
) -> L0Result<()> {
    if m <= 0 || hidden <= 0 || (hidden % 32) != 0 {
        return Err(L0Error::InvalidArgument(format!(
            "eagle3_dual_rmsnorm_concat invalid dims: m={m}, hidden={hidden}"
        )));
    }
    let (threads, chunks, hot) = if (hidden % 64) == 0 && hidden <= 8192 {
        let (t, _mc, idx) = if hidden <= 1024 {
            (16, 1, 0)
        } else if hidden <= 2048 {
            (32, 1, 1)
        } else if hidden <= 4096 {
            (64, 1, 2)
        } else {
            (64, 2, 3)
        };
        (
            t,
            hidden / 64,
            HotKernel::Eagle3DualRmsnormConcatFast { idx },
        )
    } else {
        (32, hidden / 32, HotKernel::Eagle3DualRmsnormConcatGeneric)
    };
    let kernel = catalog.hot_or_find_esimd(Some(hot), KernelUnit::NormsRope, || match hot {
        HotKernel::Eagle3DualRmsnormConcatFast { .. } => {
            let mc = if hidden <= 4096 { 1 } else { 2 };
            format!("launch_eagle3_dual_rmsnorm_concat_fastILi{threads}ELi{mc}EE")
        }
        _ => "launch_eagle3_dual_rmsnorm_concatERN".to_owned(),
    })?;
    let args = LaunchArgs::new()
        .device_addr(h_state)
        .device_addr(embed)
        .scalar_i32(hidden)
        .device_addr(hidden_ln_w)
        .device_addr(input_ln_w)
        .device_addr(qkv_in_2h)
        .device_addr(residual_out.unwrap_or(0))
        .scalar_i32(chunks)
        .scalar_f32(1.0f32 / (hidden as f32))
        .scalar_f32(eps)
        .scalar_bool(norm_before_residual);

    sink.launch_kernel(
        kernel,
        GroupSize::new(threads as u32, 1, 1),
        GroupCount::new(1, 2, m as u32),
        &args,
        None,
        &[],
    )
}
