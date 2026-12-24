//! 1-layer linear-chain EAGLE-3 speculative drafter (direct HF Safetensors load):
//! weight/KV/L2 loading, `fc` projection, dual-RMSNorm `2*H` QKV forward, and Top-64 logits.

use std::path::Path;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{inspect_hf_draft_dir, load_linear, HfDraftFamily, SafetensorsLoader};
use xedeek_l0::{
    AttnKernels, ComputeSink, DeviceArena, DeviceBuffer, GroupCount, GroupSize, HotKernel,
    ImmediateList, KernelCatalog, L0Context, L0Result, L0Runtime, MiscKernels, PinnedHostBuffer,
};

use crate::arena_upload::{reserve_if, ArenaUploader, LinearAlloc};
use crate::causal_target::{capture_aux_slice, with_upload_ring, DevSlice};
use crate::kv::paged::{fused_qknorm_rope_kvwrite, PagedKvConfig, PagedKvDevice};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::lm_head::{LmHeadDevice, LM_VERIFY_TOPK};
use crate::models::loader::{
    stage_embed_to_dev, upload_rope_tables_buf, DenseMlpWeights, QkvWeight,
};
use crate::models::nvme_cache::{
    save_device_segments, LoadedSegmentBlob, NvmeStateCache, SegmentSrc,
};
use crate::workspace_layout::{define_arena_workspace, ArenaLayout};
use crate::EngineError;

pub(crate) const EAGLE_CHUNK_M: usize = 256;
pub(crate) const EAGLE_AUX_QUEUE_CAP: usize = 64;

define_arena_workspace! {
    /// Named GPU scratch slices for [`Eagle3Drafter`] (exact reservation order).
    struct Eagle3WsSlices {
        spec: Eagle3WsSpec,
        plan: Eagle3WsPlan,
        fields: {
            d_eagle_emb,
            d_eagle_h_state,
            d_eagle_qkv_in,
            d_residual,
            d_norm,
            d_qkv,
            d_q_rot,
            d_attn_out,
            d_mlp_mid,
        }
    }
}

struct Eagle3Weights {
    fc: LinearWeight,
    final_norm: DevSlice,
    attn_norm: DevSlice,
    hidden_norm: DevSlice,
    qkv: QkvWeight,
    q_norm: DevSlice,
    k_norm: DevSlice,
    o_proj: LinearWeight,
    mlp_norm: DevSlice,
    mlp: DenseMlpWeights,
}

pub(crate) struct Eagle3Drafter {
    cfg: ModelConfig,
    pub(crate) max_ctx: usize,
    #[expect(dead_code, reason = "owns device weight slabs referenced via DevSlice")]
    weight_arena: DeviceArena,
    ws_arena: DeviceArena,
    w: Eagle3Weights,
    lm_head: LmHeadDevice,
    draft_vocab_map: Vec<i32>,
    kv: PagedKvDevice,
    nvme_cache: NvmeStateCache,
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
        target_fp: &str,
        max_ctx: usize,
        kv_quant: KvQuantMode,
        target_cache: &NvmeStateCache,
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

        let fc_prefix = loader
            .find_first(&["fc.weight", "model.fc.weight"])
            .ok_or_else(|| EngineError::Runtime("EAGLE-3 missing fc.weight".into()))?
            .strip_suffix(".weight")
            .unwrap_or("fc");
        let norm_key = loader
            .find_first(&["norm.weight", "model.norm.weight"])
            .ok_or_else(|| EngineError::Runtime("EAGLE-3 missing norm.weight".into()))?;
        let lm_prefix = loader
            .find_first(&["lm_head.weight", "model.lm_head.weight"])
            .ok_or_else(|| EngineError::Runtime("EAGLE-3 missing lm_head.weight".into()))?
            .strip_suffix(".weight")
            .unwrap_or("lm_head");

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
        let max_ctx = max_ctx.clamp(1, cfg.max_position_embeddings as usize);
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
            d2t.iter()
                .enumerate()
                .map(|(i, &delta)| {
                    let tid = (i as i64) + delta;
                    if tid < 0 || tid >= i64::from(cfg.vocab_size) {
                        Err(EngineError::Runtime(format!(
                            "EAGLE-3 d2t entry produced out-of-range target ID {tid}"
                        )))
                    } else {
                        Ok(tid as i32)
                    }
                })
                .collect::<Result<Vec<_>, _>>()?
        } else if cfg.active_lm_head_vocab < cfg.vocab_size {
            return Err(EngineError::Runtime(
                "pruned EAGLE-3 LM head missing d2t tensor".into(),
            ));
        } else {
            Vec::new()
        };

        let kv = PagedKvDevice::new(
            ctx,
            PagedKvConfig::from_qwen3_config(&cfg, max_ctx, kv_quant)?,
        )?;
        let eagle_fp = format!(
            "qwen3-eagle3|target={target_fp}|draft={}|kv={kv_quant:?}|ctx={max_ctx}",
            manifest.fingerprint
        );
        let nvme_cache = target_cache.with_fingerprint(eagle_fp);

        let (h, inter, q_dim, qkv_dim, qkv_in, fc_in) = (
            cfg.hidden_size as usize,
            cfg.intermediate_size as usize,
            cfg.q_dim() as usize,
            cfg.qkv_dim() as usize,
            cfg.effective_qkv_in_dim() as usize,
            cfg.eagle_fc_in_dim() as usize,
        );
        let w4 = WeightQuant::W4A16G128;

        let mut weight_arena = DeviceArena::new();
        let a_fc = LinearAlloc::reserve(&mut weight_arena, w4, h, fc_in)?;
        let a_fn = weight_arena.reserve(h * 4)?;
        let a_an = weight_arena.reserve(h * 4)?;
        let a_hn = weight_arena.reserve(h * 4)?;
        let a_qkv = LinearAlloc::reserve(&mut weight_arena, w4, qkv_dim, qkv_in)?;
        let a_qn = reserve_if(&mut weight_arena, has_qk_norm, 128 * 4)?;
        let a_kn = reserve_if(&mut weight_arena, has_qk_norm, 128 * 4)?;
        let a_o = LinearAlloc::reserve(&mut weight_arena, w4, h, q_dim)?;
        let a_mn = weight_arena.reserve(h * 4)?;
        let a_mlp = DenseMlpWeights::reserve_probed(&mut weight_arena, &loader, lp, inter, h)?;
        weight_arena.materialize(ctx)?;

        let w = with_upload_ring(ctx, list, |ring, list| {
            let mut up = ArenaUploader::new(&mut weight_arena, list, ring, &loader, fp8_block);
            let fc = up.linear(a_fc, fc_prefix, TensorDType::W4A16G128)?;
            let final_norm = up.norm(norm_key, false, a_fn)?;
            let attn_norm = up.norm(&format!("{lp}.input_layernorm.weight"), false, a_an)?;
            let hidden_norm = up.norm(&format!("{lp}.hidden_norm.weight"), false, a_hn)?;
            let (qkv, _) = QkvWeight::upload_from_hf(&mut up, lp, a_qkv)?;
            let q_norm = up.norm(&format!("{lp}.self_attn.q_norm.weight"), false, a_qn)?;
            let k_norm = up.norm(&format!("{lp}.self_attn.k_norm.weight"), false, a_kn)?;
            let o_proj = up.linear(
                a_o,
                &format!("{lp}.self_attn.o_proj"),
                TensorDType::W4A16G128,
            )?;
            let mlp_norm = up.norm(
                &format!("{lp}.post_attention_layernorm.weight"),
                false,
                a_mn,
            )?;
            let mlp = DenseMlpWeights::upload_from_hf(&mut up, lp, a_mlp)?;
            Ok(Eagle3Weights {
                fc,
                final_norm,
                attn_norm,
                hidden_norm,
                qkv,
                q_norm,
                k_norm,
                o_proj,
                mlp_norm,
                mlp,
            })
        })?;

        let (
            ws_arena,
            Eagle3WsSlices {
                d_eagle_emb,
                d_eagle_h_state,
                d_eagle_qkv_in,
                d_residual,
                d_norm,
                d_qkv,
                d_q_rot,
                d_attn_out,
                d_mlp_mid,
            },
        ) = Eagle3WsSlices::allocate(
            ctx,
            DeviceArena::new(),
            Eagle3WsSpec {
                d_eagle_emb: EAGLE_CHUNK_M * h * 2,
                d_eagle_h_state: EAGLE_CHUNK_M * h * 2,
                d_eagle_qkv_in: EAGLE_CHUNK_M * qkv_in * 2,
                d_residual: EAGLE_CHUNK_M * h * 2,
                d_norm: EAGLE_CHUNK_M * h * 2,
                d_qkv: EAGLE_CHUNK_M * qkv_dim * 2,
                d_q_rot: EAGLE_CHUNK_M * q_dim * 2,
                d_attn_out: EAGLE_CHUNK_M * q_dim * 2,
                d_mlp_mid: EAGLE_CHUNK_M * inter * 2,
            },
        )?;

        let (d_rope_cos, d_rope_sin) = upload_rope_tables_buf(
            ctx,
            list,
            max_ctx,
            128,
            cfg.rope_theta,
            cfg.rope_yarn,
            cfg.rope_llama3,
            cfg.rope_freqs.as_deref(),
        )?;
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

        Ok(Self {
            cfg,
            max_ctx,
            weight_arena,
            ws_arena,
            w,
            lm_head,
            draft_vocab_map,
            kv,
            nvme_cache,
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
        while off < tokens.len() {
            let cm = (tokens.len() - off).min(EAGLE_CHUNK_M);
            let aux_ptr = aux_dev + (off * fc_in * 2) as u64;
            self.w
                .fc
                .linear_f16(catalog, list, aux_ptr, self.d_eagle_h_state.addr, cm as i32)?;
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
        self.w
            .fc
            .linear_f16(catalog, list, aux_dev, self.d_eagle_h_state.addr, m as i32)?;
        Ok(())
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
        let (n_heads, n_kv, qkv_dim, qkv_in, eps) = (
            self.cfg.num_attention_heads as i32,
            self.cfg.num_key_value_heads as i32,
            self.cfg.qkv_dim() as i32,
            self.cfg.effective_qkv_in_dim() as i32,
            self.cfg.rms_norm_eps,
        );

        self.kv.ensure_tokens(list, pos_start + m)?;
        stage_embed_to_dev(
            embed_mmap,
            self.cfg.vocab_size,
            hidden as usize,
            tokens,
            &mut self.h_embed_stage,
            &mut self.ws_arena,
            list,
            self.d_eagle_emb,
        )?;
        eagle3_dual_rmsnorm_concat(
            catalog,
            list,
            self.d_eagle_emb.addr,
            self.d_eagle_h_state.addr,
            self.w.attn_norm.addr,
            self.w.hidden_norm.addr,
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
            self.w.qkv.w.addr,
            self.w.qkv.s.addr,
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
        let (kp, ks, vp, vs) = (
            kv_l.k_pages_addr(),
            kv_l.k_scales_addr(),
            kv_l.v_pages_addr(),
            kv_l.v_scales_addr(),
        );
        fused_qknorm_rope_kvwrite(
            catalog,
            list,
            self.d_qkv.addr,
            self.w.q_norm.opt_addr(),
            self.w.k_norm.opt_addr(),
            self.d_rope_cos.device_addr(),
            self.d_rope_sin.device_addr(),
            self.d_q_rot.addr,
            kp,
            ks,
            vp,
            vs,
            pt_addr,
            m_i32,
            pos_start as i32,
            None,
            n_heads,
            n_kv,
            eps,
            is_q4,
        )?;
        let attn = AttnKernels::new(catalog);
        let kv_bufs = xedeek_l0::PagedKvBufs {
            k_pages: kp,
            k_scales: ks,
            v_pages: vp,
            v_scales: vs,
            page_table: pt_addr,
        };
        if m <= 8 {
            attn.gqa_flash_decoding(
                list,
                &xedeek_l0::GqaFlashDecodeArgs {
                    q_rot: self.d_q_rot.addr,
                    kv: kv_bufs,
                    attn_out: self.d_attn_out.addr,
                    m: m_i32,
                    pos_start_imm: pos_start as i32,
                    pos_start_dev: None,
                    n_heads,
                    n_kv_heads: n_kv,
                    kv_cap: 0,
                    is_q4,
                },
                None,
                &[],
            )?;
        } else {
            attn.gqa_xmx_prefill_128(
                list,
                &xedeek_l0::GqaXmxPrefill128Args {
                    q_rot: self.d_q_rot.addr,
                    kv: kv_bufs,
                    attn_out: self.d_attn_out.addr,
                    m: m_i32,
                    pos_start: pos_start as i32,
                    n_heads,
                    n_kv_heads: n_kv,
                    is_q4,
                },
                None,
                &[],
            )?;
        }
        self.w.o_proj.linear_f16_residual(
            catalog,
            list,
            self.d_attn_out.addr,
            self.d_residual.addr,
            m_i32,
            Some(self.d_residual.addr),
        )?;
        let misc = MiscKernels::new(catalog);
        misc.rmsnorm(
            list,
            self.d_residual.addr,
            self.w.mlp_norm.addr,
            self.d_norm.addr,
            m_i32,
            hidden,
            eps,
            None,
            &[],
        )?;
        let final_src = if m == 1 && save_h_state {
            self.w.mlp.dispatch_from_norm(
                catalog,
                list,
                self.d_norm.addr,
                self.d_mlp_mid.addr,
                None,
                self.d_residual.addr,
                self.d_eagle_h_state.addr,
                None,
                1,
                hidden,
                inter,
            )?;
            self.d_eagle_h_state.addr
        } else {
            self.w.mlp.dispatch_from_norm(
                catalog,
                list,
                self.d_norm.addr,
                self.d_mlp_mid.addr,
                None,
                self.d_residual.addr,
                self.d_residual.addr,
                None,
                m_i32,
                hidden,
                inter,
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
            last_row
        };
        if run_lm_head {
            misc.rmsnorm(
                list,
                final_src,
                self.w.final_norm.addr,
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

    pub(crate) fn nvme_hits(&self) -> u64 {
        self.nvme_cache.hits()
    }

    pub(crate) fn reset_kv(&mut self) {
        self.kv.reset();
    }

    pub(crate) fn truncate_kv(&mut self, pos: usize) {
        self.kv.truncate_to_tokens(pos);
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

    pub(crate) fn load_nvme_checkpoint(
        &self,
        prompt_ids: &[i32],
        target_bytes_per_page: usize,
    ) -> Option<LoadedSegmentBlob> {
        let max_toks = prompt_ids.len().saturating_sub(1);
        self.nvme_cache
            .find_and_load_segments(prompt_ids, max_toks, true, |cached_tokens| {
                if cached_tokens == 0 || !cached_tokens.is_multiple_of(crate::kv::KV_PAGE_TOKENS) {
                    return None;
                }
                let blocks = cached_tokens / crate::kv::KV_PAGE_TOKENS;
                Some(vec![
                    blocks * target_bytes_per_page,
                    blocks * self.kv.bytes_per_page(),
                    self.h_boundary_aux.len(),
                ])
            })
    }

    pub(crate) fn save_nvme_checkpoint(
        &self,
        target_kv: &PagedKvDevice,
        runtime: &mut L0Runtime,
        stage: &mut PinnedHostBuffer,
        prefix: &[i32],
        final_b_aux: &[u8],
    ) -> Result<(), EngineError> {
        if final_b_aux.len() != self.h_boundary_aux.len() {
            return Ok(());
        }
        save_device_segments(
            &self.nvme_cache,
            runtime,
            stage,
            prefix,
            None,
            &[
                SegmentSrc::PagedKv {
                    kv: target_kv,
                    slot: 0,
                    n_tokens: prefix.len(),
                },
                SegmentSrc::PagedKv {
                    kv: &self.kv,
                    slot: 0,
                    n_tokens: prefix.len(),
                },
                SegmentSrc::HostBytes(final_b_aux),
            ],
        )
    }

    pub(crate) fn restore_nvme_with_boundary(
        &mut self,
        embed_mmap: &[u8],
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        stage: &mut PinnedHostBuffer,
        cached_tokens: usize,
        kv_bytes: &[u8],
        b_aux: &[u8],
        next_tok: i32,
    ) -> Result<bool, EngineError> {
        if b_aux.len() != self.h_boundary_aux.len() {
            self.kv.reset();
            return Ok(false);
        }
        self.kv
            .restore_slot_pages_h2d(0, list, stage, cached_tokens, kv_bytes)?;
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
    xedeek_l0::ensure_l0_arg!(
        m > 0 && hidden > 0 && (hidden % 32) == 0,
        "eagle3_dual_rmsnorm_concat invalid dims: m={m}, hidden={hidden}"
    );
    let (threads, chunks, hot) = if (hidden % 64) == 0 && hidden <= 8192 {
        let (t, idx) = match hidden {
            ..=1024 => (16, 0),
            1025..=2048 => (32, 1),
            2049..=4096 => (64, 2),
            _ => (64, 3),
        };
        (
            t,
            hidden / 64,
            HotKernel::Eagle3DualRmsnormConcatFast { idx },
        )
    } else {
        (32, hidden / 32, HotKernel::Eagle3DualRmsnormConcatGeneric)
    };
    let kernel = catalog.hot_kernel(hot)?;
    let params = xedeek_l0::Eagle3DualRmsnormConcatParams {
        h_state,
        embed,
        hidden_ln_w,
        input_ln_w,
        qkv_in_2h,
        residual_out: residual_out.unwrap_or(0),
        hidden,
        chunks,
        inv_hidden: 1.0f32 / (hidden as f32),
        eps,
        norm_before_residual: u32::from(norm_before_residual),
        pad: 0,
    };
    let args = xedeek_l0::launch_args![pod: &params.to_le_bytes()];
    sink.launch_kernel(
        kernel,
        GroupSize::d1(threads),
        GroupCount::new(1, 2, m as u32),
        &args,
        None,
        &[],
    )
}
