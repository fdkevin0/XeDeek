//! 1-layer linear-chain EAGLE-3 speculative drafter (direct HF Safetensors load):
//! weight/KV/L2 loading, `fc` projection, dual-RMSNorm `2*H` QKV forward, and Top-64 logits.

use std::path::Path;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{inspect_hf_draft_dir, CheckpointSource, HfDraftFamily, SafetensorsLoader};
use xedeek_l0::{
    AttnKernels, DevBufRef, DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, L0Context,
    L0Runtime, PinnedHostBuffer, TypedResidual, TypedW4a16LinearArgs, W4a16Kernels,
};

use crate::arena_upload::{define_arena_workspace, run_two_pass, ArenaLayout};
use crate::causal_target::DevSlice;
use crate::kv::paged::{PagedKvConfig, PagedKvDevice};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::lm_head::{LmHeadDevice, LM_VERIFY_TOPK};
use crate::models::causal::rmsnorm_f16_typed;
use crate::models::loader::{
    stage_embed_to_dev, upload_rope_tables_buf, DenseMlpWeights, QkvWeight,
};
use crate::models::nvme_cache::{
    save_device_segments, LoadedSegmentBlob, NvmeStateCache, SegmentSrc,
};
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

pub(super) struct Eagle3LoadSpec<'a> {
    pub(super) draft_dir: &'a Path,
    pub(super) target_cfg: &'a ModelConfig,
    pub(super) target_fp: &'a str,
    pub(super) max_ctx: usize,
    pub(super) kv_quant: KvQuantMode,
    pub(super) target_cache: &'a NvmeStateCache,
}

pub(super) struct Eagle3Exec<'a> {
    pub(super) embed_mmap: &'a [u8],
    pub(super) catalog: &'a KernelCatalog,
    pub(super) list: &'a mut ImmediateList,
}

pub(super) struct DraftTopkOut<'a> {
    pub(super) vals: &'a mut [f32; LM_VERIFY_TOPK],
    pub(super) ids: &'a mut [i32; LM_VERIFY_TOPK],
}

pub(super) struct NvmeBoundaryRestore<'a> {
    pub(super) cached_tokens: usize,
    pub(super) kv_bytes: &'a [u8],
    pub(super) b_aux: &'a [u8],
    pub(super) next_tok: i32,
}

#[derive(Clone, Copy)]
struct ForwardOpts {
    run_lm_head: bool,
    save_h_state: bool,
}

struct Eagle3TensorKeys {
    lp: &'static str,
    fc_prefix: &'static str,
    norm_key: &'static str,
    lm_prefix: &'static str,
}

struct Eagle3Meta {
    source: CheckpointSource,
    cfg: ModelConfig,
    fp8_block: (usize, usize),
    fingerprint: String,
    keys: Eagle3TensorKeys,
}

pub(crate) struct Eagle3Drafter {
    cfg: ModelConfig,
    pub(crate) max_ctx: usize,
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
    pub(super) fn load(
        ctx: &L0Context,
        list: &mut ImmediateList,
        spec: &Eagle3LoadSpec<'_>,
    ) -> Result<Self, EngineError> {
        let mut meta = inspect_eagle3_meta(spec)?;
        let (lm_head, draft_vocab_map) =
            load_eagle3_lm_head(ctx, list, &mut meta, spec.target_cfg)?;
        let cfg = meta.cfg;
        let max_ctx = spec.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let kv = PagedKvDevice::new(
            ctx,
            PagedKvConfig::from_qwen3_config(&cfg, max_ctx, spec.kv_quant)?,
        )?;
        let eagle_fp = format!(
            "qwen3-eagle3|target={}|draft={}|kv={:?}|ctx={max_ctx}",
            spec.target_fp, meta.fingerprint, spec.kv_quant
        );
        let nvme_cache = spec.target_cache.with_fingerprint(eagle_fp);

        let (weight_arena, w) = upload_eagle3_weights(ctx, list, &meta)?;
        let (ws_arena, ws) = allocate_eagle3_workspace(ctx, &cfg)?;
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
        let (h, fc_in) = (cfg.hidden_size as usize, cfg.eagle_fc_in_dim() as usize);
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
            d_eagle_emb: ws.d_eagle_emb,
            d_eagle_h_state: ws.d_eagle_h_state,
            d_eagle_qkv_in: ws.d_eagle_qkv_in,
            d_residual: ws.d_residual,
            d_norm: ws.d_norm,
            d_qkv: ws.d_qkv,
            d_q_rot: ws.d_q_rot,
            d_attn_out: ws.d_attn_out,
            d_mlp_mid: ws.d_mlp_mid,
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

    pub(super) fn prefill_kv_chunk(
        &mut self,
        exec: &mut Eagle3Exec<'_>,
        tokens: &[i32],
        aux: DevBufRef<'_, u16>,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let mut off = 0usize;
        let fc_in = self.cfg.eagle_fc_in_dim() as usize;
        let hidden = self.cfg.hidden_size as usize;
        while off < tokens.len() {
            let cm = (tokens.len() - off).min(EAGLE_CHUNK_M);
            let aux_chunk = aux.subslice(off * fc_in, cm * fc_in)?;
            let h_state = self
                .d_eagle_h_state
                .as_typed_mut::<u16>(&mut self.ws_arena, cm * hidden)?;
            self.w.fc.borrow(&self.weight_arena)?.dispatch(
                exec.catalog,
                exec.list,
                aux_chunk,
                h_state,
                TypedResidual::None,
                cm as i32,
            )?;
            self.forward_1layer(
                exec,
                &tokens[off..off + cm],
                pos_start + off,
                ForwardOpts {
                    run_lm_head: false,
                    save_h_state: false,
                },
            )?;
            off += cm;
        }
        Ok(())
    }

    fn project_fc_from_queue(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        m: usize,
    ) -> Result<(), EngineError> {
        let fc_in = self.cfg.eagle_fc_in_dim() as usize;
        let hidden = self.cfg.hidden_size as usize;
        let aux = self.d_aux_queue.typed_subslice_ref::<u16>(0, m * fc_in)?;
        let h_state = self
            .d_eagle_h_state
            .as_typed_mut::<u16>(&mut self.ws_arena, m * hidden)?;
        self.w.fc.borrow(&self.weight_arena)?.dispatch(
            catalog,
            list,
            aux,
            h_state,
            TypedResidual::None,
            m as i32,
        )?;
        Ok(())
    }

    fn forward_1layer(
        &mut self,
        exec: &mut Eagle3Exec<'_>,
        tokens: &[i32],
        pos_start: usize,
        opts: ForwardOpts,
    ) -> Result<(), EngineError> {
        let m = tokens.len();
        let m_i32 = m as i32;
        self.kv.ensure_tokens(exec.list, pos_start + m)?;
        self.forward_qkv(exec, tokens)?;
        self.forward_attention(exec, m_i32, pos_start as i32)?;
        self.w.o_proj.linear_f16_residual(
            exec.catalog,
            exec.list,
            &self.weight_arena,
            &mut self.ws_arena,
            (self.d_attn_out, self.d_residual, Some(self.d_residual)),
            m_i32,
        )?;
        self.forward_mlp_and_norm(exec, m, opts)
    }

    fn forward_qkv(
        &mut self,
        exec: &mut Eagle3Exec<'_>,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        let m_i32 = tokens.len() as i32;
        let hidden = self.cfg.hidden_size as i32;
        let (qkv_dim, qkv_in) = (
            self.cfg.qkv_dim() as i32,
            self.cfg.effective_qkv_in_dim() as i32,
        );
        stage_embed_to_dev(
            exec.embed_mmap,
            self.cfg.vocab_size,
            hidden as usize,
            tokens,
            &mut self.h_embed_stage,
            &mut self.ws_arena,
            exec.list,
            self.d_eagle_emb,
        )?;
        xedeek_l0::MiscKernels::new(exec.catalog).eagle3_dual_rmsnorm_concat(
            exec.list,
            &xedeek_l0::Eagle3DualRmsnormConcatParams {
                embed: self.d_eagle_emb.addr(),
                h_state: self.d_eagle_h_state.addr(),
                input_ln_w: self.w.attn_norm.addr(),
                hidden_ln_w: self.w.hidden_norm.addr(),
                qkv_in_2h: self.d_eagle_qkv_in.addr(),
                residual_out: self.d_residual.addr(),
                hidden,
                eps: self.cfg.rms_norm_eps,
                norm_before_residual: u32::from(self.cfg.norm_before_residual),
                ..Default::default()
            },
            m_i32,
            None,
            &[],
        )?;
        {
            let m_u = tokens.len();
            let (qkv_dim_u, qkv_in_u) = (qkv_dim as usize, qkv_in as usize);
            let mut ws = self.ws_arena.disjoint_scope();
            let x = self
                .d_eagle_qkv_in
                .borrow_ref::<u16>(&mut ws, m_u * qkv_in_u)?;
            let y = self.d_qkv.borrow_mut::<u16>(&mut ws, m_u * qkv_dim_u)?;
            let qw = self
                .w
                .qkv
                .w
                .as_typed_ref::<u32>(&self.weight_arena, qkv_dim_u * (qkv_in_u / 8))?;
            let sc = self
                .w
                .qkv
                .s
                .as_typed_ref::<u16>(&self.weight_arena, qkv_dim_u * (qkv_in_u / 128))?;
            W4a16Kernels::new(exec.catalog).w4a16_linear(
                exec.list,
                TypedW4a16LinearArgs {
                    x,
                    qweight: qw,
                    scales: sc,
                    y,
                    m: m_i32,
                    n: qkv_dim,
                    k: qkv_in,
                    residual: TypedResidual::None,
                },
                None,
                &[],
            )?;
        }
        Ok(())
    }

    fn forward_attention(
        &self,
        exec: &mut Eagle3Exec<'_>,
        m_i32: i32,
        pos_start: i32,
    ) -> Result<(), EngineError> {
        let (n_heads, n_kv, eps) = (
            self.cfg.num_attention_heads as i32,
            self.cfg.num_key_value_heads as i32,
            self.cfg.rms_norm_eps,
        );
        let kv_l = self.kv.layer(0)?;
        let (pt_addr, is_q4) = (self.kv.page_table_addr(), self.kv.is_q4());
        let (kp, ks, vp, vs) = (
            kv_l.k_pages_addr(),
            kv_l.k_scales_addr(),
            kv_l.v_pages_addr(),
            kv_l.v_scales_addr(),
        );
        let attn = AttnKernels::new(exec.catalog);
        attn.fused_qknorm_rope_kvwrite(
            exec.list,
            &xedeek_l0::FusedQknormRopeKvwriteParams {
                qkv: self.d_qkv.addr(),
                q_norm: self.w.q_norm.opt_addr().unwrap_or(0),
                k_norm: self.w.k_norm.opt_addr().unwrap_or(0),
                rope_cos: self.d_rope_cos.device_addr(),
                rope_sin: self.d_rope_sin.device_addr(),
                q_out: self.d_q_rot.addr(),
                page_table: pt_addr,
                k_pages: kp,
                k_scales: ks,
                v_pages: vp,
                v_scales: vs,
                pos_start_imm: pos_start,
                n_heads,
                n_kv_heads: n_kv,
                eps,
                ..Default::default()
            },
            m_i32,
            is_q4,
        )?;
        let kv_bufs = xedeek_l0::PagedKvBufs {
            k_pages: kp,
            k_scales: ks,
            v_pages: vp,
            v_scales: vs,
            page_table: pt_addr,
        };
        if m_i32 <= 8 {
            attn.gqa_flash_decoding(
                exec.list,
                &xedeek_l0::GqaFlashDecodeParams {
                    q_rot: self.d_q_rot.addr(),
                    k_pages: kp,
                    k_scales: ks,
                    v_pages: vp,
                    v_scales: vs,
                    page_table: pt_addr,
                    attn_out: self.d_attn_out.addr(),
                    m: m_i32,
                    pos_start_imm: pos_start,
                    n_heads,
                    n_kv_heads: n_kv,
                    ..Default::default()
                },
                is_q4,
                None,
                &[],
            )?;
        } else {
            attn.gqa_xmx_prefill_128(
                exec.list,
                &xedeek_l0::GqaXmxPrefill128Params {
                    q_rot: self.d_q_rot.addr(),
                    k_pages: kv_bufs.k_pages,
                    k_scales: kv_bufs.k_scales,
                    v_pages: kv_bufs.v_pages,
                    v_scales: kv_bufs.v_scales,
                    page_table: kv_bufs.page_table,
                    attn_out: self.d_attn_out.addr(),
                    m: m_i32,
                    pos_start,
                    n_heads,
                    n_kv_heads: n_kv,
                    ..Default::default()
                },
                is_q4,
                None,
                &[],
            )?;
        }
        Ok(())
    }

    fn forward_mlp_and_norm(
        &mut self,
        exec: &mut Eagle3Exec<'_>,
        m: usize,
        opts: ForwardOpts,
    ) -> Result<(), EngineError> {
        let (m_i32, hidden, inter, eps) = (
            m as i32,
            self.cfg.hidden_size as i32,
            self.cfg.intermediate_size as i32,
            self.cfg.rms_norm_eps,
        );
        rmsnorm_f16_typed(
            exec.catalog,
            exec.list,
            &mut self.ws_arena,
            &self.weight_arena,
            self.d_residual,
            self.w.mlp_norm,
            self.d_norm,
            m_i32,
            hidden,
            eps,
        )?;
        let final_src = if m == 1 && opts.save_h_state {
            self.w.mlp.dispatch_from_norm(
                exec.catalog,
                &self.weight_arena,
                &mut self.ws_arena,
                exec.list,
                self.d_norm,
                self.d_mlp_mid,
                None,
                self.d_residual,
                self.d_eagle_h_state,
                None,
                1,
                hidden,
                inter,
            )?;
            self.d_eagle_h_state
        } else {
            self.w.mlp.dispatch_from_norm(
                exec.catalog,
                &self.weight_arena,
                &mut self.ws_arena,
                exec.list,
                self.d_norm,
                self.d_mlp_mid,
                None,
                self.d_residual,
                self.d_residual,
                None,
                m_i32,
                hidden,
                inter,
            )?;
            let last_row = self
                .d_residual
                .offset_bytes((m - 1) * (hidden as usize) * 2);
            if opts.save_h_state {
                xedeek_l0::MiscKernels::new(exec.catalog).capture_aux_slice(
                    exec.list,
                    last_row.addr(),
                    self.d_eagle_h_state.addr(),
                    1,
                    hidden,
                    1,
                    0,
                    None,
                    &[],
                )?;
            }
            last_row
        };
        if opts.run_lm_head {
            rmsnorm_f16_typed(
                exec.catalog,
                exec.list,
                &mut self.ws_arena,
                &self.weight_arena,
                final_src,
                self.w.final_norm,
                self.d_norm,
                1,
                hidden,
                eps,
            )?;
        }
        Ok(())
    }

    fn draft_topk64_mapped(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        out: &mut DraftTopkOut<'_>,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as usize;
        let norm_buf = self.d_norm.as_typed_ref::<u16>(&self.ws_arena, hidden)?;
        self.lm_head
            .forward_verify_topk64(catalog, list, norm_buf, 1, out.vals, out.ids)?;
        if !self.draft_vocab_map.is_empty() {
            for id in out.ids.iter_mut() {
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
        xedeek_l0::MiscKernels::new(catalog).capture_aux_slice(
            list,
            src_row,
            self.d_boundary_aux.device_addr(),
            1,
            fc_in as i32,
            1,
            0,
            None,
            &[],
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
        xedeek_l0::MiscKernels::new(catalog)
            .capture_aux_slice(
                list,
                src_addr,
                dst_q,
                count as i32,
                fc_in as i32,
                1,
                0,
                None,
                &[],
            )
            .map_err(EngineError::from)
    }

    pub(super) fn flush_aux_queue(
        &mut self,
        exec: &mut Eagle3Exec<'_>,
        tokens: &[i32],
        kv_pos: usize,
        keep_tail: bool,
    ) -> Result<(), EngineError> {
        let fc_in = self.cfg.eagle_fc_in_dim() as usize;
        let hidden = self.cfg.hidden_size as usize;
        let mut off = 0usize;
        while off < tokens.len() {
            let cm = (tokens.len() - off).min(EAGLE_CHUNK_M);
            let aux_chunk = self
                .d_aux_queue
                .typed_subslice_ref::<u16>(off * fc_in * 2, cm * fc_in)?;
            let h_state = self
                .d_eagle_h_state
                .as_typed_mut::<u16>(&mut self.ws_arena, cm * hidden)?;
            self.w.fc.borrow(&self.weight_arena)?.dispatch(
                exec.catalog,
                exec.list,
                aux_chunk,
                h_state,
                TypedResidual::None,
                cm as i32,
            )?;
            self.forward_1layer(
                exec,
                &tokens[off..off + cm],
                kv_pos + off,
                ForwardOpts {
                    run_lm_head: false,
                    save_h_state: false,
                },
            )?;
            off += cm;
        }
        if keep_tail {
            let q_addr = self.d_aux_queue.device_addr();
            let tail_aux = q_addr + (tokens.len() * fc_in * 2) as u64;
            xedeek_l0::MiscKernels::new(exec.catalog).capture_aux_slice(
                exec.list,
                tail_aux,
                q_addr,
                1,
                fc_in as i32,
                1,
                0,
                None,
                &[],
            )?;
        }
        Ok(())
    }

    pub(super) fn draft_step_from_queue(
        &mut self,
        exec: &mut Eagle3Exec<'_>,
        tokens: &[i32],
        kv_pos: usize,
        save_h_state: bool,
        out: &mut DraftTopkOut<'_>,
    ) -> Result<(), EngineError> {
        self.project_fc_from_queue(exec.catalog, exec.list, tokens.len())?;
        self.forward_1layer(
            exec,
            tokens,
            kv_pos,
            ForwardOpts {
                run_lm_head: true,
                save_h_state,
            },
        )?;
        self.draft_topk64_mapped(exec.catalog, exec.list, out)
    }

    pub(super) fn draft_step_next(
        &mut self,
        exec: &mut Eagle3Exec<'_>,
        tok: i32,
        pos: usize,
        save_h_state: bool,
        out: &mut DraftTopkOut<'_>,
    ) -> Result<(), EngineError> {
        self.forward_1layer(
            exec,
            &[tok],
            pos,
            ForwardOpts {
                run_lm_head: true,
                save_h_state,
            },
        )?;
        self.draft_topk64_mapped(exec.catalog, exec.list, out)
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

    pub(super) fn restore_nvme_with_boundary(
        &mut self,
        exec: &mut Eagle3Exec<'_>,
        stage: &mut PinnedHostBuffer,
        restore: &NvmeBoundaryRestore<'_>,
    ) -> Result<bool, EngineError> {
        if restore.b_aux.len() != self.h_boundary_aux.len() {
            self.kv.reset();
            return Ok(false);
        }
        self.kv.restore_slot_pages_h2d(
            0,
            exec.list,
            stage,
            restore.cached_tokens,
            restore.kv_bytes,
        )?;
        self.h_boundary_aux.write_bytes(restore.b_aux)?;
        exec.list.copy_h2d(
            &mut self.d_boundary_aux,
            &self.h_boundary_aux,
            restore.b_aux.len(),
            None,
            &[],
        )?;
        let fc_in = self.cfg.eagle_fc_in_dim() as usize;
        let hidden = self.cfg.hidden_size as usize;
        let aux = self.d_boundary_aux.typed_subslice_ref::<u16>(0, fc_in)?;
        let h_state = self
            .d_eagle_h_state
            .as_typed_mut::<u16>(&mut self.ws_arena, hidden)?;
        self.w.fc.borrow(&self.weight_arena)?.dispatch(
            exec.catalog,
            exec.list,
            aux,
            h_state,
            TypedResidual::None,
            1,
        )?;
        self.forward_1layer(
            exec,
            &[restore.next_tok],
            restore.cached_tokens - 1,
            ForwardOpts {
                run_lm_head: false,
                save_h_state: false,
            },
        )?;
        exec.list.synchronize()?;
        Ok(true)
    }
}

fn inspect_eagle3_meta(spec: &Eagle3LoadSpec<'_>) -> Result<Eagle3Meta, EngineError> {
    let manifest = inspect_hf_draft_dir(spec.draft_dir)?;
    if manifest.draft_family != Some(HfDraftFamily::Eagle3) {
        return Err(EngineError::Runtime(format!(
            "expected EAGLE-3 HF directory at {}",
            spec.draft_dir.display()
        )));
    }
    let loader = SafetensorsLoader::open(spec.draft_dir)?;
    let mut cfg = manifest.config;

    let lp = ["layers.0", "midlayer", "model.layers.0"]
        .into_iter()
        .find(|c| loader.has(&format!("{c}.self_attn.q_proj.weight")))
        .ok_or_else(|| {
            EngineError::Runtime(format!(
                "could not detect EAGLE-3 layer prefix in {}",
                spec.draft_dir.display()
            ))
        })?;
    cfg.has_qk_norm = loader.has(&format!("{lp}.self_attn.q_norm.weight"))
        && loader.has(&format!("{lp}.self_attn.k_norm.weight"));

    if cfg.aux_layers().iter().all(|&id| id == 0)
        && cfg.num_aux_layers == 3
        && spec.target_cfg.num_hidden_layers >= 4
    {
        cfg.aux_layer_ids[0] = 2;
        cfg.aux_layer_ids[1] = spec.target_cfg.num_hidden_layers / 2;
        cfg.aux_layer_ids[2] = spec.target_cfg.num_hidden_layers.saturating_sub(3);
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

    Ok(Eagle3Meta {
        source: CheckpointSource::Safetensors(loader),
        cfg,
        fp8_block: manifest.fp8_block_size,
        fingerprint: manifest.fingerprint,
        keys: Eagle3TensorKeys {
            lp,
            fc_prefix,
            norm_key,
            lm_prefix,
        },
    })
}

fn load_eagle3_lm_head(
    ctx: &L0Context,
    list: &mut ImmediateList,
    meta: &mut Eagle3Meta,
    target_cfg: &ModelConfig,
) -> Result<(LmHeadDevice, Vec<i32>), EngineError> {
    let lm_packed =
        meta.source
            .load_linear(meta.keys.lm_prefix, TensorDType::W4A16G128, meta.fp8_block)?;
    meta.cfg.active_lm_head_vocab = lm_packed.rows() as u32;
    meta.cfg.validate()?;
    if meta.cfg.family != xedeek_core::ModelFamily::Eagle3Draft
        || meta.cfg.num_hidden_layers != 1
        || meta.cfg.head_dim != 128
    {
        return Err(EngineError::Runtime(
            "Eagle3Drafter requires 1-layer head_dim=128 EAGLE-3 HF directory".into(),
        ));
    }
    if meta.cfg.hidden_size != target_cfg.hidden_size
        || meta.cfg.vocab_size != target_cfg.vocab_size
    {
        return Err(EngineError::Runtime(
            "EAGLE-3 hidden_size/vocab_size mismatch with Target".into(),
        ));
    }
    meta.cfg.normalize_active_vocab();
    let lm_head = LmHeadDevice::load_from_packed(ctx, list, &lm_packed, 1)?;
    let active_vocab = lm_packed.rows();
    drop(lm_packed);
    let loader = meta
        .source
        .as_safetensors()
        .ok_or_else(|| EngineError::Runtime("EAGLE-3 requires Safetensors checkpoint".into()))?;
    let draft_vocab_map = load_draft_vocab_map(loader, &meta.cfg, active_vocab)?;
    Ok((lm_head, draft_vocab_map))
}

fn load_draft_vocab_map(
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    active_vocab: usize,
) -> Result<Vec<i32>, EngineError> {
    if let Some(d2t_key) = loader.find_first(&["d2t", "model.d2t"]) {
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
            .collect()
    } else if cfg.active_lm_head_vocab < cfg.vocab_size {
        Err(EngineError::Runtime(
            "pruned EAGLE-3 LM head missing d2t tensor".into(),
        ))
    } else {
        Ok(Vec::new())
    }
}

fn upload_eagle3_weights(
    ctx: &L0Context,
    list: &mut ImmediateList,
    meta: &Eagle3Meta,
) -> Result<(DeviceArena, Eagle3Weights), EngineError> {
    let cfg = &meta.cfg;
    let lp = meta.keys.lp;
    let (h, inter, q_dim, qkv_dim, qkv_in, fc_in) = (
        cfg.hidden_size as usize,
        cfg.intermediate_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.effective_qkv_in_dim() as usize,
        cfg.eagle_fc_in_dim() as usize,
    );
    let w4 = TensorDType::W4A16G128;
    let res = run_two_pass(
        ctx,
        list,
        DeviceArena::new(),
        Some(&meta.source),
        meta.fp8_block,
        |p| {
            let fc = p.linear_fixed(meta.keys.fc_prefix, WeightQuant::W4A16G128, w4, h, fc_in)?;
            let final_norm = p.norm(meta.keys.norm_key, false, h)?;
            let attn_norm = p.norm(&format!("{lp}.input_layernorm.weight"), false, h)?;
            let hidden_norm = p.norm(&format!("{lp}.hidden_norm.weight"), false, h)?;
            let qkv = QkvWeight::load_pass(p, lp, qkv_dim, qkv_in, w4)?;
            let q_norm = p.norm_if(
                cfg.has_qk_norm,
                &format!("{lp}.self_attn.q_norm.weight"),
                false,
                128,
            )?;
            let k_norm = p.norm_if(
                cfg.has_qk_norm,
                &format!("{lp}.self_attn.k_norm.weight"),
                false,
                128,
            )?;
            let o_proj = p.linear_fixed(
                &format!("{lp}.self_attn.o_proj"),
                WeightQuant::W4A16G128,
                w4,
                h,
                q_dim,
            )?;
            let mlp_norm = p.norm(&format!("{lp}.post_attention_layernorm.weight"), false, h)?;
            let mlp = DenseMlpWeights::load_pass(p, lp, inter, h, w4)?;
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
        },
    )?;
    Ok((res.arena, res.value))
}

fn allocate_eagle3_workspace(
    ctx: &L0Context,
    cfg: &ModelConfig,
) -> Result<(DeviceArena, Eagle3WsSlices), EngineError> {
    let (h, inter, q_dim, qkv_dim, qkv_in) = (
        cfg.hidden_size as usize,
        cfg.intermediate_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.effective_qkv_in_dim() as usize,
    );
    Eagle3WsSlices::allocate(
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
    )
}
