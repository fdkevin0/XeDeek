//! Speculative decoding hooks (`DFlash2` target ref and embedded Depth-3 MoE `MTP`)
//! for [`super::CompiledEngine`].

use std::time::Instant;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_gpu::{
    DevBufRef, ImmediateList, KernelCatalog, L0Context, MiscKernels, PinnedHostBuffer,
};
use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::sampler::{StructuredOutputMask, TokenSampler};

use crate::causal_target::{
    CustomSpecOutput, DFlashTargetRef, DevSlice, PrefixRestore, SpeculativeStats, MAX_VERIFY_M,
};
use crate::kv::nvme_cache::{save_device_segments, SegmentSrc};
use crate::kv::KV_PAGE_TOKENS;
use crate::lm_head::LM_VERIFY_TOPK;
use crate::model_loader::stage_embed_to_dev;
use crate::models::causal::rmsnorm_f16_typed;
use crate::moe::{MoeGpuCtx, SplitRoutedStep};
use crate::policy::PromptLookupIndex;
use crate::spec_driver::{
    copy_recent_window, fallback_masked_token, initial_recent, ms_since, run_spec_loop_constrained,
    sample_mtp_topk_draft, CommitAccounting, CoupledSampler, CoupledSamplingMode, DraftRoundCtx,
    DraftStepDecision, DraftedBurst, MtpDraftSession, RoundReport, SpecIndexes, SpecLoopState,
    SpecSession, VerifyCommit,
};
use crate::EngineError;

use super::ops::dsa::{
    resolve_dsa_ik_state, run_dsa_kv_and_indexer_k, run_dsa_mixer_live, DsaExecEnv,
};
use super::ops::ffn::{
    dispatch_latent_finish_post, dispatch_latent_route_kernels, dispatch_latent_shared_raw,
};
use super::{
    args, compiled_split_moe_scratch, CompiledEngine, EmbeddedMtpState, MtpDeviceWeights,
    NemoChonkMtpOutput, NEMOCHONK_MTP_MAX_K,
};

macro_rules! dsa_env {
    ($s:expr, $ws:expr) => {
        args!(DsaExecEnv; catalog: &$s.catalog, cfg: &$s.cfg, weight_arena: &$s.weight_arena, ws_arena: &mut $s.ws_arena, ws: $ws)
    };
}

// --- External DFlash2 & EAGLE-3 target hooks (zero drafters imports) ---

pub(crate) type Eagle3AuxExec<'a> = (
    DevBufRef<'a, u16>,
    &'a [u8],
    &'a KernelCatalog,
    &'a mut ImmediateList,
);

impl CompiledEngine {
    pub(crate) fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        let lm = self.lm_head.as_ref()?;
        Some(args!(DFlashTargetRef;
            runtime: &mut self.runtime, catalog: &self.catalog, embed_mmap: &self.embed_tokens_f16,
            lm_head: lm.weight_ref().ok()?, vocab_size: self.cfg.vocab_size, active_vocab: self.cfg.active_lm_head_vocab,
            logits_f32_scratch: Some(lm.logits_f32_addr()), aux_hidden: self.spec.aux.as_f16_ref().ok()))
    }

    pub(crate) fn drafter_load_ctx(
        &mut self,
        want_lm_dtype: bool,
    ) -> Result<
        (
            L0Context,
            &mut ImmediateList,
            ModelConfig,
            usize,
            Option<TensorDType>,
        ),
        EngineError,
    > {
        let lm_dt = if want_lm_dtype {
            Some(self.lm_head_mut()?.dtype())
        } else {
            None
        };
        let (ctx, cfg, max_ctx) = (self.runtime.context().clone(), self.cfg, self.max_ctx);
        Ok((ctx, self.runtime.compute()?, cfg, max_ctx, lm_dt))
    }

    pub(crate) fn init_eagle3_nvme_cache(
        &mut self,
        draft_fp: &str,
        kv_quant: KvQuantMode,
        draft_max_ctx: usize,
    ) -> Result<(), EngineError> {
        let fp = format!(
            "qwen3-eagle3|target={}|draft={}|kv={kv_quant:?}|ctx={draft_max_ctx}",
            self.hf_fingerprint, draft_fp
        );
        let eagle_nvme = self.prefix_cache.as_ref().map_or_else(
            || self.cache.nvme_cache.with_fingerprint(fp.clone()),
            |pc| pc.with_nvme_fingerprint(fp.clone()),
        );
        if eagle_nvme.enabled() && self.cache.h_nvme_stage.is_none() {
            self.cache.h_nvme_stage = Some(self.runtime.alloc_pinned_aligned(16 * 1024 * 1024)?);
        }
        self.cache.eagle3_nvme = Some(eagle_nvme);
        Ok(())
    }

    pub(crate) fn eagle3_exec_parts(
        &mut self,
    ) -> Result<(&[u8], &KernelCatalog, &mut ImmediateList), EngineError> {
        Ok((
            &self.embed_tokens_f16,
            &self.catalog,
            self.runtime.compute()?,
        ))
    }

    pub(crate) fn eagle3_prefill_chunk_cap(&self, max_cap: usize) -> usize {
        self.prefill_chunk_m.min(max_cap)
    }

    pub(crate) fn ensure_eagle3_aux(
        &mut self,
        cap: usize,
        aux_layers: &[u32],
    ) -> Result<(), EngineError> {
        let ctx = self.runtime.context().clone();
        self.spec.aux.ensure_allocated(
            &ctx,
            cap,
            aux_layers,
            self.cfg.hidden_size as usize,
            self.cfg.num_hidden_layers as usize + 1,
        )
    }

    pub(crate) fn eagle3_aux_addr(&self) -> u64 {
        self.spec.aux.addr()
    }

    pub(crate) fn eagle3_aux_and_exec(&mut self) -> Result<Eagle3AuxExec<'_>, EngineError> {
        let aux_ref = self.spec.aux.as_f16_ref()?;
        Ok((
            aux_ref,
            &self.embed_tokens_f16,
            &self.catalog,
            self.runtime.compute()?,
        ))
    }

    pub(crate) fn eagle3_truncate_paged_kv(&mut self, pos: usize) {
        if let super::CompiledKvStore::Paged(kv) = &mut self.kv_store {
            kv.truncate_to_tokens(pos);
        }
    }

    pub(crate) fn eagle3_set_dc_box_frozen(&mut self, frozen: bool) {
        if let Some(dc) = self.cache.dc_box.as_mut() {
            dc.set_working_set_frozen(frozen);
        }
    }

    pub(crate) fn restore_eagle3_nvme_with<F>(
        &mut self,
        prompt_ids: &[i32],
        eagle_kv_bpp: usize,
        aux_row_bytes: usize,
        restore_eagle: F,
    ) -> Result<Option<(usize, usize, f64)>, EngineError>
    where
        F: FnOnce(
            &[u8],
            &KernelCatalog,
            &mut ImmediateList,
            &mut PinnedHostBuffer,
            (usize, i32),
            (&[u8], &[u8]),
        ) -> Result<bool, EngineError>,
    {
        let super::CompiledKvStore::Paged(kv) = &mut self.kv_store else {
            return Err(EngineError::Runtime(
                "EAGLE-3 requires PagedKvDevice".into(),
            ));
        };
        let t_bpp = kv.bytes_per_page();
        let loaded = self.cache.eagle3_nvme.as_ref().and_then(|c| {
            self.cache.h_nvme_stage.as_ref()?;
            c.find_and_load_segments(prompt_ids, prompt_ids.len().saturating_sub(1), true, |n| {
                (n > 0 && n.is_multiple_of(KV_PAGE_TOKENS)).then(|| {
                    vec![
                        (n / KV_PAGE_TOKENS) * t_bpp,
                        (n / KV_PAGE_TOKENS) * eagle_kv_bpp,
                        aux_row_bytes,
                    ]
                })
            })
        });
        if let (Some(loaded), Some(stage)) = (loaded, self.cache.h_nvme_stage.as_mut()) {
            if let Some(segs) = loaded.segments() {
                let (ct, list) = (loaded.token_count(), self.runtime.compute()?);
                kv.restore_slot_pages_h2d(0, list, stage, ct, segs[0])?;
                if restore_eagle(
                    &self.embed_tokens_f16,
                    &self.catalog,
                    list,
                    stage,
                    (ct, prompt_ids[ct]),
                    (segs[1], segs[2]),
                )? {
                    return Ok(Some((ct, ct / KV_PAGE_TOKENS, loaded.elapsed_ms())));
                }
            }
        }
        kv.reset();
        Ok(None)
    }

    pub(crate) fn save_eagle3_nvme_with<F>(
        &mut self,
        prompt_ids: &[i32],
        cached_blocks: usize,
        full_blocks: usize,
        aux_row_bytes: usize,
        b_aux: &[u8],
        capture_eagle_kv: F,
    ) -> Result<(), EngineError>
    where
        F: FnOnce(&mut ImmediateList, &mut PinnedHostBuffer, usize) -> Result<Vec<u8>, EngineError>,
    {
        let (Some(cache), Some(stage), super::CompiledKvStore::Paged(kv)) = (
            self.cache.eagle3_nvme.as_ref(),
            self.cache.h_nvme_stage.as_mut(),
            &self.kv_store,
        ) else {
            return Ok(());
        };
        let prefix = &prompt_ids[..full_blocks * KV_PAGE_TOKENS];
        if full_blocks <= cached_blocks
            || b_aux.len() != aux_row_bytes
            || !cache.can_store_exact(prefix, false)
        {
            return Ok(());
        }
        let ekv = capture_eagle_kv(self.runtime.compute()?, stage, prefix.len())?;
        let segs = [
            SegmentSrc::PagedKv {
                kv,
                slot: 0,
                n_tokens: prefix.len(),
            },
            SegmentSrc::HostBytes(&ekv),
            SegmentSrc::HostBytes(b_aux),
        ];
        save_device_segments(cache, &mut self.runtime, stage, prefix, None, &segs)
    }
}

// --- Embedded Depth-3 MoE MTP (`mtp_layers.0`) lossless speculative decoding ---

enum MtpReadout<'a> {
    None,
    TopK64(&'a mut [f32], &'a mut [i32]),
    MaskedTopK64(&'a mut [f32], &'a mut [i32], &'a [u32]),
    GreedyTop1(&'a mut (i32, f32)),
}

struct MtpPrefillOut {
    first_vals: [f32; LM_VERIFY_TOPK],
    first_ids: [i32; LM_VERIFY_TOPK],
    last_h: Vec<u8>,
}

pub(crate) enum PendingMtpSync {
    OnDeviceLastH {
        pos_start: usize,
        tokens: [i32; MAX_VERIFY_M],
        len: usize,
    },
    OnHost {
        pos_start: usize,
        tokens: Vec<i32>,
        h_f16: Vec<u8>,
    },
}

impl CompiledEngine {
    fn mtp_mut(&mut self) -> Result<&mut EmbeddedMtpState, EngineError> {
        self.spec
            .mtp
            .as_deref_mut()
            .ok_or_else(|| EngineError::Runtime("missing MTP state".into()))
    }

    fn mtp_ctx(
        &self,
        op: &str,
        m: usize,
        pos: usize,
    ) -> Result<(MtpDeviceWeights, usize, DevSlice), EngineError> {
        if m == 0 || m > self.prefill_chunk_m || pos + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "{op} invalid m={m} pos={pos}"
            )));
        }
        let w = self
            .spec
            .mtp
            .as_ref()
            .map(|x| x.w)
            .ok_or_else(|| EngineError::Runtime("MTP not loaded".into()))?;
        let p = self
            .planes
            .mtp_dsa
            .ok_or_else(|| EngineError::Runtime("missing MTP DSA plane".into()))?;
        Ok((
            w,
            self.planes.dsa.len(),
            resolve_dsa_ik_state(&self.state_arena, p, 0)?,
        ))
    }

    fn mtp_rmsnorm(
        &mut self,
        src: DevSlice,
        w: DevSlice,
        dst: DevSlice,
        m: i32,
    ) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        rmsnorm_f16_typed(
            &self.catalog,
            list,
            &mut self.ws_arena,
            &self.weight_arena,
            src,
            w,
            dst,
            m,
            self.cfg.hidden_size as i32,
            self.cfg.rms_norm_eps,
        )
    }

    fn copy_ws_d2d(
        &mut self,
        src: DevSlice,
        dst: DevSlice,
        bytes: usize,
    ) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        Ok(src.copy_d2d_same_arena(&mut self.ws_arena, dst, list, bytes, None, &[])?)
    }

    fn mtp_res_add(
        &mut self,
        a: DevSlice,
        b: DevSlice,
        out: DevSlice,
        m: usize,
        inplace: bool,
    ) -> Result<(), EngineError> {
        let (dim, list) = (self.cfg.hidden_size as usize, self.runtime.compute()?);
        let (elems, misc, mut sc) = (
            m * dim,
            MiscKernels::new(&self.catalog),
            self.ws_arena.disjoint_scope(),
        );
        if inplace {
            let (acc, src) = (
                out.borrow_mut::<u16>(&mut sc, elems)?,
                b.borrow_ref::<u16>(&mut sc, elems)?,
            );
            Ok(misc.residual_add_f16_inplace(list, acc, src, m as i32, dim as i32, None, &[])?)
        } else {
            let (ra, rb, ro) = (
                a.borrow_ref::<u16>(&mut sc, elems)?,
                b.borrow_ref::<u16>(&mut sc, elems)?,
                out.borrow_mut::<u16>(&mut sc, elems)?,
            );
            Ok(misc.residual_add_f16(list, ra, rb, ro, m as i32, dim as i32, None, &[])?)
        }
    }

    fn run_mtp_input_mix(
        &mut self,
        w: &MtpDeviceWeights,
        tokens: &[i32],
        h_prev: DevSlice,
    ) -> Result<(), EngineError> {
        let (m, dim, ws) = (tokens.len() as i32, self.cfg.hidden_size as usize, self.ws);
        let list = self.runtime.compute()?;
        stage_embed_to_dev(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            dim,
            tokens,
            &mut self.h_embed_stage,
            &mut self.ws_arena,
            list,
            ws.d_residual,
        )?;
        self.mtp_rmsnorm(ws.d_residual, w.norm_e, ws.d_wide_in, m)?;
        let list = self.runtime.compute()?;
        w.linear_e.linear_f16(
            &self.catalog,
            list,
            &self.weight_arena,
            &mut self.ws_arena,
            (ws.d_wide_in, ws.d_mtp_x),
            m,
        )?;
        self.mtp_rmsnorm(h_prev, w.norm_h, ws.d_wide_in, m)?;
        let list = self.runtime.compute()?;
        Ok(w.linear_h.linear_f16_residual(
            &self.catalog,
            list,
            &self.weight_arena,
            &mut self.ws_arena,
            (ws.d_wide_in, ws.d_mtp_x, Some(ws.d_mtp_x)),
            m,
        )?)
    }

    fn prefill_mtp_kv_only(
        &mut self,
        tokens: &[i32],
        h_prev: DevSlice,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let m = tokens.len();
        let ((w, mtp_idx, ik_cache), ws) =
            (self.mtp_ctx("prefill_mtp_kv_only", m, pos_start)?, self.ws);
        self.ensure_tiered_kv_backing_slot(0, pos_start, m)?;
        self.run_mtp_input_mix(&w, tokens, h_prev)?;
        self.mtp_rmsnorm(ws.d_mtp_x, w.attn_norm, ws.d_wide_in, m as i32)?;
        let (dst_kv, kv_quant) = match &self.kv_store {
            super::CompiledKvStore::Tiered(tkv) => {
                let dst = if tkv.is_host_migrated(0) {
                    tkv.host_sparse_kv[0]
                        .as_ref()
                        .ok_or_else(|| EngineError::Runtime("missing DSA host_sparse_kv".into()))?
                        .kv_bufs(Some(mtp_idx), false)?
                } else {
                    tkv.paged_bufs(mtp_idx, 0)
                };
                (dst, tkv.kv_quant)
            }
            _ => {
                return Err(EngineError::Runtime(
                    "MTP DSA requires TieredKvDevice".into(),
                ))
            }
        };
        let list = self.runtime.compute()?;
        run_dsa_kv_and_indexer_k(
            &mut dsa_env!(self, &ws),
            list,
            &w.dsa,
            (dst_kv, kv_quant, ik_cache),
            (ws.d_wide_in, m as i32, pos_start as i32),
        )?;
        list.synchronize()?;
        if let Some(mtp) = self.spec.mtp.as_mut() {
            mtp.seq_pos = pos_start + m;
        }
        Ok(())
    }

    fn forward_mtp_device(
        &mut self,
        tokens: &[i32],
        h_prev: DevSlice,
        out_h: DevSlice,
        pos_start: usize,
        readout: MtpReadout<'_>,
    ) -> Result<i32, EngineError> {
        let m = tokens.len();
        let ((w, mtp_idx, ik_cache), ws, m_i32) = (
            self.mtp_ctx("forward_mtp_device", m, pos_start)?,
            self.ws,
            m as i32,
        );
        self.ensure_tiered_kv_backing_slot(0, pos_start, m)?;
        self.run_mtp_input_mix(&w, tokens, h_prev)?;
        let mut mtp = self
            .spec
            .mtp
            .take()
            .ok_or_else(|| EngineError::Runtime("MTP vanished".into()))?;
        let sc = compiled_split_moe_scratch(&ws, &self.cfg, self.prefill_chunk_m);
        let res = (|| -> Result<(), EngineError> {
            self.mtp_rmsnorm(ws.d_mtp_x, w.moe.shortcut_norm, ws.d_shortcut_in, m_i32)?;
            let list = self.runtime.compute()?;
            dispatch_latent_route_kernels(
                &mut dsa_env!(self, &ws),
                list,
                &w.moe,
                (ws.d_shortcut_in, sc.d_x, m),
            )?;
            self.moe
                .exec
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("missing MoeExecutor".into()))?
                .begin_split_route_d2h(&self.ws_arena, list, &sc, m)?;
            self.mtp_rmsnorm(ws.d_mtp_x, w.attn_norm, ws.d_wide_in, m_i32)?;
            let super::CompiledKvStore::Tiered(mut tkv) =
                std::mem::replace(&mut self.kv_store, super::CompiledKvStore::empty_arena())
            else {
                return Err(EngineError::Runtime(
                    "MTP DSA requires TieredKvDevice".into(),
                ));
            };
            let dsa_res = run_dsa_mixer_live(
                &mut dsa_env!(self, &ws),
                &mut self.runtime,
                &mut tkv,
                (&w.dsa, mtp_idx, ik_cache, false),
                (ws.d_wide_in, ws.d_mlp_out, m_i32, pos_start as i32),
            );
            self.kv_store = super::CompiledKvStore::Tiered(tkv);
            dsa_res?;
            self.mtp_res_add(ws.d_mtp_x, ws.d_mlp_out, ws.d_mtp_res, m, false)?;
            self.mtp_rmsnorm(ws.d_mtp_res, w.ffn_norm, ws.d_wide_in, m_i32)?;
            let list = self.runtime.compute()?;
            dispatch_latent_shared_raw(
                &mut dsa_env!(self, &ws),
                list,
                &w.moe,
                (ws.d_wide_in, ws.d_shared_out, m),
            )?;
            let mx = self
                .moe
                .exec
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("missing MoeExecutor".into()))?;
            let mut gpu = args!(MoeGpuCtx; weight_arena: &mut self.weight_arena, ws_arena: &mut self.ws_arena, runtime: &mut self.runtime, catalog: &self.catalog);
            let step = args!(SplitRoutedStep; moe_layer_idx: None, hot: &w.moe.hot, cold_override: Some(&mtp.cold), sc: &sc, m: m, want_probe: false);
            let (latent_src, _) = mx.finish_split_routed(&step, &mut gpu)?;
            let list = self.runtime.compute()?;
            dispatch_latent_finish_post(
                &mut dsa_env!(self, &ws),
                list,
                &w.moe,
                (latent_src, ws.d_mlp_out, m),
            )?;
            self.mtp_res_add(ws.d_mtp_res, ws.d_mlp_out, ws.d_mtp_res, m, true)?;
            self.mtp_res_add(ws.d_mtp_res, ws.d_shared_out, ws.d_mtp_res, m, true)?;
            self.mtp_rmsnorm(ws.d_mtp_res, w.out_norm, out_h, m_i32)
        })();
        mtp.seq_pos = pos_start + m;
        self.spec.mtp = Some(mtp);
        res?;
        self.readout_mtp_last_h(out_h, m, readout)
    }

    fn readout_mtp_last_h(
        &mut self,
        out_h: DevSlice,
        m: usize,
        readout: MtpReadout<'_>,
    ) -> Result<i32, EngineError> {
        let dim = self.cfg.hidden_size as usize;
        let last_h = out_h
            .offset_bytes((m - 1) * dim * 2)
            .as_typed_ref::<u16>(&self.ws_arena, dim)?;
        let list = self.runtime.compute()?;
        let lm = self
            .lm_head
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing LmHead".into()))?;
        match readout {
            MtpReadout::None => Ok(-1),
            MtpReadout::TopK64(vals, ids) => {
                lm.forward_verify_topk64(&self.catalog, list, last_h, 1, vals, ids)?;
                Ok(ids[0])
            }
            MtpReadout::MaskedTopK64(vals, ids, mask_words) => {
                lm.forward_verify_topk64_masked(
                    &self.catalog,
                    list,
                    last_h,
                    1,
                    &mut |dst| {
                        dst.clear();
                        dst.extend_from_slice(mask_words);
                        Some(mask_words.len())
                    },
                    vals,
                    ids,
                )?;
                Ok(ids[0])
            }
            MtpReadout::GreedyTop1(out) => {
                let (tok, prob, _) =
                    lm.forward_last_token_argmax_top1_prob(&self.catalog, list, last_h)?;
                *out = (tok, prob);
                Ok(tok)
            }
        }
    }

    /// Runs one step of the embedded Depth-3 MoE MTP layer (`mtp_layers.0`).
    pub fn forward_mtp_step(
        &mut self,
        tokens: &[i32],
        h_prev_f16: &[u8],
        pos_start: usize,
        want_logits: bool,
    ) -> Result<NemoChonkMtpOutput, EngineError> {
        let (m, dim) = (tokens.len(), self.cfg.hidden_size as usize);
        if h_prev_f16.len() != m * dim * 2 {
            return Err(EngineError::Runtime(format!(
                "forward_mtp_step h_prev bytes={} expected {}",
                h_prev_f16.len(),
                m * dim * 2
            )));
        }
        self.upload_host_h_to_dev(self.ws.d_mtp_h_a, h_prev_f16)?;
        let _ = self.forward_mtp_device(
            tokens,
            self.ws.d_mtp_h_a,
            self.ws.d_norm,
            pos_start,
            MtpReadout::None,
        )?;
        let hidden_f16 = self.copy_last_h_slice_d2h(0, m)?;
        let (pred_token, logits) = self.lm_last_token(
            self.ws.d_norm.offset_bytes((m - 1) * dim * 2),
            dim,
            want_logits,
        )?;
        Ok(
            args!(NemoChonkMtpOutput; pred_token: pred_token, hidden_f16: hidden_f16, logits: logits),
        )
    }

    fn upload_host_h_to_dev(&mut self, dst: DevSlice, h_f16: &[u8]) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        self.h_embed_stage.as_bytes_mut()[..h_f16.len()].copy_from_slice(h_f16);
        dst.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.h_embed_stage,
            0,
            h_f16.len(),
            None,
            &[],
        )?;
        list.synchronize()?;
        Ok(())
    }

    fn restore_or_reset_for_spec(
        &mut self,
        prompt_ids: &[i32],
    ) -> Result<(PrefixRestore, Option<Vec<u8>>), EngineError> {
        let len = self.wide_l1_spec_restorable_len(prompt_ids);
        if len > 0 {
            let r = self.try_restore_wide_l1_prefix(prompt_ids, len)?;
            if r.cached_tokens == len {
                if let Some(mtp) = self.spec.mtp.as_mut() {
                    mtp.seq_pos = len - 1;
                }
                return Ok((r, Some(self.cache.mtp_ckpt_h_last.clone())));
            }
        }
        self.reset_wide_state()?;
        Ok((PrefixRestore::default(), None))
    }

    fn prefill_prompt_with_mtp(
        &mut self,
        prompt_ids: &[i32],
        start_off: usize,
        carry_h_f16: Option<Vec<u8>>,
        mask: Option<&StructuredOutputMask>,
    ) -> Result<MtpPrefillOut, EngineError> {
        let (dim_b, chunk_m, total, ws) = (
            (self.cfg.hidden_size as usize) * 2,
            self.prefill_chunk_m,
            prompt_ids.len(),
            self.ws,
        );
        let (mut off, mut first_vals, mut first_ids, mut has_carry, mut last_h) = (
            start_off,
            [0.0f32; LM_VERIFY_TOPK],
            [0i32; LM_VERIFY_TOPK],
            false,
            None,
        );
        if let Some(prev_h) = carry_h_f16 {
            self.upload_host_h_to_dev(ws.d_mtp_h_b, &prev_h)?;
            has_carry = true;
        }
        while off < total {
            let end = (off + chunk_m).min(total);
            let (chunk, m, is_last) = (&prompt_ids[off..end], end - off, end == total);
            let _ = self.run_wide_trunk_and_readout(chunk, off, true, false, &[])?;
            if has_carry {
                self.copy_ws_d2d(ws.d_mtp_h_b, ws.d_mtp_h_a, dim_b)?;
                if m > 1 {
                    self.copy_ws_d2d(ws.d_norm, ws.d_mtp_h_a.offset_bytes(dim_b), (m - 1) * dim_b)?;
                }
                self.prefill_mtp_kv_only(chunk, ws.d_mtp_h_a, off - 1)?;
            } else if m > 1 {
                self.prefill_mtp_kv_only(&chunk[1..], ws.d_norm, off)?;
            }
            if is_last {
                let readout = match mask.and_then(StructuredOutputMask::bitmask_u32) {
                    Some(words) => MtpReadout::MaskedTopK64(&mut first_vals, &mut first_ids, words),
                    None => MtpReadout::TopK64(&mut first_vals, &mut first_ids),
                };
                self.readout_mtp_last_h(ws.d_norm, m, readout)?;
                last_h = Some(self.copy_last_h_slice_d2h(m - 1, 1)?);
            } else {
                self.copy_ws_d2d(ws.d_norm.offset_bytes((m - 1) * dim_b), ws.d_mtp_h_b, dim_b)?;
                has_carry = true;
            }
            off = end;
        }
        let last_h =
            last_h.ok_or_else(|| EngineError::Runtime("MTP prefill produced no hidden".into()))?;
        Ok(args!(MtpPrefillOut; first_vals: first_vals, first_ids: first_ids, last_h: last_h))
    }

    fn flush_pending_mtp_to_kv(&mut self, pending: PendingMtpSync) -> Result<(), EngineError> {
        let (dim_b, ws) = ((self.cfg.hidden_size as usize) * 2, self.ws);
        match pending {
            PendingMtpSync::OnDeviceLastH {
                pos_start,
                tokens,
                len,
            } => {
                if len > 0 {
                    self.prefill_mtp_kv_only(&tokens[..len], ws.d_norm, pos_start)?;
                }
            }
            PendingMtpSync::OnHost {
                pos_start,
                tokens,
                h_f16,
            } => {
                let mut off = 0usize;
                while off < tokens.len() {
                    let end = (off + self.prefill_chunk_m).min(tokens.len());
                    self.upload_host_h_to_dev(ws.d_norm, &h_f16[off * dim_b..end * dim_b])?;
                    self.prefill_mtp_kv_only(&tokens[off..end], ws.d_norm, pos_start + off)?;
                    off = end;
                }
            }
        }
        Ok(())
    }

    fn sync_pending_mtp_and_draft_first(
        &mut self,
        pending: PendingMtpSync,
        readout: MtpReadout<'_>,
    ) -> Result<DevSlice, EngineError> {
        let (dim_b, ws) = ((self.cfg.hidden_size as usize) * 2, self.ws);
        match pending {
            PendingMtpSync::OnDeviceLastH {
                pos_start,
                tokens,
                len,
            } => {
                if len > 1 {
                    self.prefill_mtp_kv_only(&tokens[..len - 1], ws.d_norm, pos_start)?;
                }
                let _ = self.forward_mtp_device(
                    &tokens[len - 1..len],
                    ws.d_norm.offset_bytes((len - 1) * dim_b),
                    ws.d_mtp_h_a,
                    pos_start + len - 1,
                    readout,
                )?;
            }
            PendingMtpSync::OnHost {
                pos_start,
                tokens,
                h_f16,
            } => {
                let pfx = tokens
                    .len()
                    .checked_sub(1)
                    .ok_or_else(|| EngineError::Runtime("PendingMtpSync::OnHost empty".into()))?;
                let mut off = 0usize;
                while off < pfx {
                    let end = (off + self.prefill_chunk_m).min(pfx);
                    self.upload_host_h_to_dev(ws.d_norm, &h_f16[off * dim_b..end * dim_b])?;
                    self.prefill_mtp_kv_only(&tokens[off..end], ws.d_norm, pos_start + off)?;
                    off = end;
                }
                self.upload_host_h_to_dev(ws.d_mtp_h_b, &h_f16[pfx * dim_b..tokens.len() * dim_b])?;
                let _ = self.forward_mtp_device(
                    &tokens[pfx..],
                    ws.d_mtp_h_b,
                    ws.d_mtp_h_a,
                    pos_start + pfx,
                    readout,
                )?;
            }
        }
        Ok(ws.d_mtp_h_a)
    }

    pub(crate) fn generate_spec_mtp_constrained(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        mut mask: Option<StructuredOutputMask>,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<CustomSpecOutput, EngineError> {
        let prompt_ids = &req.prompt_ids;
        if prompt_ids.is_empty() || max_gen == 0 {
            return Ok(CustomSpecOutput::default());
        }
        let (mtp_dyn, use_lookup) = self.spec.mtp.as_mut().map_or((false, false), |m| {
            m.ctrl.reset_for_request();
            (m.ctrl.is_enabled(), m.use_prompt_lookup)
        });
        let mut coupled = (!req.sampling.is_pure_greedy()).then(|| {
            CoupledSampler::new(
                req.sampling.clone(),
                CoupledSamplingMode::GumbelMax,
                prompt_ids,
            )
        });
        let (mut recent, mut stats, t_pre) = (
            initial_recent(prompt_ids, &req.sampling, max_gen),
            SpeculativeStats::default(),
            Instant::now(),
        );
        let (restore, carry_h) = self.restore_or_reset_for_spec(prompt_ids)?;
        let MtpPrefillOut {
            first_vals,
            first_ids,
            last_h,
        } = self.prefill_prompt_with_mtp(
            prompt_ids,
            restore.cached_tokens,
            carry_h,
            mask.as_ref(),
        )?;
        stats.prefill_ms = ms_since(t_pre);
        let _ = self.save_wide_l1_checkpoint(prompt_ids);
        if self.cache.gdp_ckpt_len == prompt_ids.len() {
            self.cache.mtp_ckpt_len = prompt_ids.len();
            self.cache.mtp_ckpt_h_last.clone_from(&last_h);
        }
        let has_valid_first = first_ids.iter().any(|&id| id >= 0);
        let cur_tok = if has_valid_first {
            match coupled.as_mut() {
                Some(c) => {
                    let t = c.sample_from_topk(prompt_ids.len() - 1, &first_vals, &first_ids);
                    recent.push(t);
                    t
                }
                None => first_ids[0],
            }
        } else {
            let fb = fallback_masked_token(mask.as_ref(), req.eos_id);
            if let Some(c) = coupled.as_mut() {
                c.push_history(fb);
                recent.push(fb);
            }
            fb
        };
        if let Some(m) = mask.as_mut() {
            let _ = m.advance_token(cur_tok.max(0) as u32);
        }
        let (mut lookup, mut generated) = (PromptLookupIndex::new(), Vec::with_capacity(max_gen));
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, use_lookup);
        idx.begin(prompt_ids, &mut generated, cur_tok);
        let keep_going = on_batch(&[cur_tok]);
        stats.cancelled = !keep_going;
        let done_grammar =
            !req.has_eos() && mask.as_ref().is_some_and(StructuredOutputMask::is_complete);
        if keep_going && !req.is_eos_token(cur_tok) && !done_grammar && generated.len() < max_gen {
            let t_dec = Instant::now();
            let pending = args!(PendingMtpSync::OnHost; pos_start: prompt_ids.len() - 1, tokens: vec![cur_tok], h_f16: last_h);
            let st = super::pod!(CompiledMtpState; penalty_window = req.sampling.penalty_window, mtp_dynamic = mtp_dyn, pending = Some(pending));
            let ls = args!(SpecLoopState; cur_tok: cur_tok, cur_pos: prompt_ids.len(), max_gen: max_gen, stops: req.stop_tokens(),
                sampler: None, recent: &mut recent, generated: &mut generated, stats: &mut stats);
            let _ = run_spec_loop_constrained(
                &mut (self, st),
                &mut idx,
                ls,
                coupled.as_mut(),
                mask.as_mut(),
                req.eos_id,
                on_batch,
                || false,
            )?;
            stats.decode_ms = ms_since(t_dec);
        }
        Ok(
            args!(CustomSpecOutput; generated: generated, stats: stats, cache_tier: restore.cache_tier,
            cached_tokens: restore.cached_tokens, restore_ms: restore.restore_ms),
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "unified PromptLookup + Jump-Forward + Grammar-Masked MTP draft round"
    )]
    fn mtp_draft_round(
        &mut self,
        st: &mut CompiledMtpState,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let ctx_k = self.max_ctx.saturating_sub(ctx.cur_pos + 1);
        if ctx.forced_len == 0 && st.lookup_cooldown == 0 {
            let lookup_cap = (MAX_VERIFY_M - 1)
                .min(ctx.rem_gen.saturating_sub(1))
                .min(ctx_k);
            let lk = ctx.try_prompt_lookup_draft(MAX_VERIFY_M - 1, lookup_cap);
            if lk >= 2
                && self
                    .spec
                    .mtp
                    .as_ref()
                    .is_some_and(|m| m.ctrl.allows_lookup(lk))
            {
                if let Some(pending) = st.pending.take() {
                    self.flush_pending_mtp_to_kv(pending)?;
                }
                return Ok(Some(
                    args!(DraftedBurst; k: lk, planned_k: lk, used_lookup: true),
                ));
            }
            if lk > 0 {
                ctx.rollback_masked_draft();
            }
        }
        if ctx.forced_len > 2 {
            // Avoid multi-step MTP self-roll across long forced spans; let Target jump-forward
            // directly and deliver exact `h(f_r)` for the next round.
            return Ok(None);
        }
        let slot_rem = (MAX_VERIFY_M - 1).saturating_sub(ctx.forced_len);
        let rem_after = ctx.rem_gen.saturating_sub(ctx.forced_len + 1);
        let ctx_after = self
            .max_ctx
            .saturating_sub(ctx.cur_pos + ctx.forced_len + 1);
        let (avail_k, budget_k, is_probe) = {
            let mtp = self.mtp_mut()?;
            let ak = if rem_after >= 1 && ctx_after >= 1 && slot_rem >= 1 {
                mtp.draft_k.min(rem_after).min(ctx_after).min(slot_rem)
            } else {
                0
            };
            let (bk, ip) = if ak > 0 {
                mtp.ctrl.plan_max_k(ak)
            } else {
                (0, false)
            };
            (ak, bk, ip)
        };
        (st.last_avail_k, st.last_is_probe) = (avail_k, is_probe);
        if budget_k == 0 {
            return Ok(None);
        }
        let (td0, is_samp, has_mask) = (
            Instant::now(),
            ctx.coupled.is_some() || ctx.sampler.is_some(),
            ctx.has_mask(),
        );
        if ctx.coupled.is_none() && ctx.sampler.is_some() {
            copy_recent_window(&mut st.draft_rec, ctx.recent, st.penalty_window);
            if ctx.forced_len > 0 && st.penalty_window > 0 {
                st.draft_rec
                    .extend_from_slice(&ctx.batch[1..=ctx.forced_len]);
            }
        }
        if has_mask {
            ctx.begin_masked_draft();
        }
        let pending = st
            .pending
            .take()
            .ok_or_else(|| EngineError::Runtime("missing pending MTP sync".into()))?;
        let mut greedy_top1 = (0i32, 0.0f32);
        let mut cur_h = if ctx.forced_len == 0 {
            let mask_words = ctx.current_draft_bitmask().map(<[u32]>::to_vec);
            self.sync_pending_mtp_and_draft_first(
                pending,
                st.draft_readout(is_samp, mask_words.as_deref(), &mut greedy_top1),
            )?
        } else {
            self.sync_pending_mtp_and_draft_first(pending, MtpReadout::None)?
        };
        st.last_d1_ms = ms_since(td0);
        let committed_pos = self.spec.mtp.as_ref().map_or(0, |m| m.seq_pos);
        let (mut d_ms, mut d_steps, mut to_b) = (0.0f64, 0usize, true);
        if ctx.forced_len > 0 {
            for f_idx in 0..ctx.forced_len {
                let is_last_forced = f_idx + 1 == ctx.forced_len;
                let mask_words = is_last_forced
                    .then(|| ctx.current_draft_bitmask().map(<[u32]>::to_vec))
                    .flatten();
                let readout = if is_last_forced {
                    st.draft_readout(is_samp, mask_words.as_deref(), &mut greedy_top1)
                } else {
                    MtpReadout::None
                };
                let (ts0, out_h) = (
                    Instant::now(),
                    if to_b {
                        self.ws.d_mtp_h_b
                    } else {
                        self.ws.d_mtp_h_a
                    },
                );
                let _ = self.forward_mtp_device(
                    &[ctx.batch[1 + f_idx]],
                    cur_h,
                    out_h,
                    committed_pos + f_idx,
                    readout,
                )?;
                (d_ms, d_steps, cur_h, to_b) = (d_ms + ms_since(ts0), d_steps + 1, out_h, !to_b);
            }
        }
        ctx.batch[0] = ctx.cur_tok;
        let (mut k, mut sess) = (0usize, MtpDraftSession::new());
        for step in 0..budget_k {
            if step > 0 {
                let prev = ctx.batch[ctx.forced_len + step];
                if ctx.stops.contains(prev) {
                    break;
                }
                let mask_words = ctx.current_draft_bitmask().map(<[u32]>::to_vec);
                let (ts0, out_h) = (
                    Instant::now(),
                    if to_b {
                        self.ws.d_mtp_h_b
                    } else {
                        self.ws.d_mtp_h_a
                    },
                );
                let _ = self.forward_mtp_device(
                    &[prev],
                    cur_h,
                    out_h,
                    committed_pos + ctx.forced_len + step - 1,
                    st.draft_readout(is_samp, mask_words.as_deref(), &mut greedy_top1),
                )?;
                (d_ms, d_steps, cur_h, to_b) = (d_ms + ms_since(ts0), d_steps + 1, out_h, !to_b);
            }
            let (tok, prob) = if is_samp || has_mask {
                sample_mtp_topk_draft(
                    ctx,
                    step,
                    (&st.d_vals, &st.d_ids),
                    &mut st.draft_rec,
                    st.penalty_window,
                )?
            } else {
                greedy_top1
            };
            let dec = if st.mtp_dynamic {
                self.mtp_mut()?
                    .ctrl
                    .evaluate_step(&mut sess, prob, budget_k)
            } else {
                DraftStepDecision::Continue
            };
            if dec == DraftStepDecision::StopDrop {
                break;
            }
            (
                ctx.batch[ctx.forced_len + step + 1],
                st.round_probs[step],
                k,
            ) = (tok, prob, step + 1);
            if has_mask && !ctx.commit_masked_draft_token(tok) {
                break;
            }
            if dec == DraftStepDecision::StopKeep {
                break;
            }
        }
        if let Some(mtp) = self.spec.mtp.as_mut() {
            mtp.seq_pos = committed_pos;
        }
        (st.last_d_self_ms, st.last_d_self_steps) = (d_ms, d_steps);
        if k == 0 && ctx.forced_len == 0 {
            ctx.rollback_masked_draft();
            return Ok(None);
        }
        Ok(Some(
            args!(DraftedBurst; k: k, planned_k: budget_k, used_lookup: false),
        ))
    }

    fn mtp_prepare_target_only_topk_masked(
        &mut self,
        st: &mut CompiledMtpState,
        cur_tok: i32,
        pos: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        st.pending = match st.pending.take() {
            Some(PendingMtpSync::OnDeviceLastH {
                pos_start,
                tokens,
                len,
            }) => Some(args!(PendingMtpSync::OnHost;
                pos_start: pos_start, tokens: tokens[..len].to_vec(), h_f16: self.copy_last_h_slice_d2h(0, len)?)),
            other => other,
        };
        self.forward_wide_verify_topk64_masked(&[cur_tok], pos, 0, prepare_mask, out_vals, out_ids)
    }

    fn mtp_prepare_target_only_topk(
        &mut self,
        st: &mut CompiledMtpState,
        cur_tok: i32,
        pos: usize,
    ) -> Result<(), EngineError> {
        let mut vals = [0.0f32; LM_VERIFY_TOPK];
        let mut ids = [0i32; LM_VERIFY_TOPK];
        self.mtp_prepare_target_only_topk_masked(
            st,
            cur_tok,
            pos,
            &mut |_| None,
            &mut vals,
            &mut ids,
        )?;
        (st.d_vals, st.d_ids) = (vals, ids);
        Ok(())
    }

    fn mtp_ingest_forced_chunk(
        &mut self,
        st: &mut CompiledMtpState,
        tokens: &[i32],
        pos_start: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        if let Some(pending) = st.pending.take() {
            self.flush_pending_mtp_to_kv(pending)?;
        }
        let (dim, dim_b, chunk_m, total, ws) = (
            self.cfg.hidden_size as usize,
            (self.cfg.hidden_size as usize) * 2,
            self.prefill_chunk_m,
            tokens.len(),
            self.ws,
        );
        let (mut off, mut has_carry) = (0usize, false);
        while off < total {
            let end = (off + chunk_m).min(total);
            let (chunk, m, is_last) = (&tokens[off..end], end - off, end == total);
            let _ = self.run_wide_trunk_and_readout(chunk, pos_start + off, true, false, &[])?;
            if has_carry {
                self.copy_ws_d2d(ws.d_mtp_h_b, ws.d_mtp_h_a, dim_b)?;
                if m > 1 {
                    self.copy_ws_d2d(ws.d_norm, ws.d_mtp_h_a.offset_bytes(dim_b), (m - 1) * dim_b)?;
                }
                self.prefill_mtp_kv_only(chunk, ws.d_mtp_h_a, pos_start + off - 1)?;
            } else if m > 1 {
                self.prefill_mtp_kv_only(&chunk[1..], ws.d_norm, pos_start + off)?;
            }
            if is_last {
                self.lm_topk64_masked(
                    ws.d_norm.offset_bytes((m - 1) * dim_b),
                    1,
                    dim,
                    prepare_mask,
                    out_vals,
                    out_ids,
                )?;
                st.forced_last_h = Some(self.copy_last_h_slice_d2h(m - 1, 1)?);
            } else {
                self.copy_ws_d2d(ws.d_norm.offset_bytes((m - 1) * dim_b), ws.d_mtp_h_b, dim_b)?;
                has_carry = true;
            }
            off = end;
        }
        Ok(true)
    }

    fn mtp_commit_or_rollback(
        &mut self,
        st: &mut CompiledMtpState,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        let em = commit.emitted_tokens;
        self.rollback_gdp_after_verify(commit.pos_before, em.len() - 1, commit.k)?;
        let np = commit.pos_before + em.len();
        self.cache.slots[0].kv_high_water = np;
        self.cache.slots[0].cached_tokens.truncate(np);
        let mut tokens = [0i32; MAX_VERIFY_M];
        tokens[..em.len()].copy_from_slice(em);
        st.pending = Some(
            args!(PendingMtpSync::OnDeviceLastH; pos_start: commit.pos_before, tokens: tokens, len: em.len()),
        );
        Ok(CommitAccounting::VerifyAll)
    }

    fn mtp_on_spec_round_complete(
        &mut self,
        st: &mut CompiledMtpState,
        s: &RoundReport,
        stats: &mut SpeculativeStats,
    ) {
        stats.total_draft_proposed += s.k;
        stats.total_draft_accepted += s.accepted;
        stats.k_choice_counts[s.k.min(8)] += 1;
        if s.used_lookup {
            stats.lookup_rounds += 1;
            stats.lookup_accepted += s.accepted;
            st.lookup_cooldown = if s.accepted == 0 { 2 } else { 0 };
            if let Some(mtp) = self.spec.mtp.as_mut() {
                mtp.ctrl.observe_lookup_round(s.k, s.accepted, s.verify_ms);
            }
            return;
        }
        st.lookup_cooldown = st.lookup_cooldown.saturating_sub(1);
        if let Some(mtp) = self.spec.mtp.as_mut() {
            mtp.ctrl.observe_spec_round(
                &st.round_probs[..s.k.min(NEMOCHONK_MTP_MAX_K)],
                s.accepted,
                st.last_d1_ms,
                st.last_d_self_ms,
                st.last_d_self_steps,
                s.verify_ms,
                st.last_is_probe,
            );
        }
    }

    fn mtp_on_target_only_step(
        &mut self,
        st: &CompiledMtpState,
        step_ms: f64,
        stats: &mut SpeculativeStats,
    ) {
        stats.k_choice_counts[0] += 1;
        if let Some(mtp) = self.spec.mtp.as_mut() {
            mtp.ctrl.observe_bypass_round(step_ms, st.last_avail_k > 0);
        }
    }
}

struct CompiledMtpState {
    penalty_window: usize,
    mtp_dynamic: bool,
    pending: Option<PendingMtpSync>,
    forced_last_h: Option<Vec<u8>>,
    lookup_cooldown: usize,
    draft_rec: Vec<i32>,
    d_vals: [f32; LM_VERIFY_TOPK],
    d_ids: [i32; LM_VERIFY_TOPK],
    round_probs: [f32; NEMOCHONK_MTP_MAX_K],
    last_avail_k: usize,
    last_is_probe: bool,
    last_d1_ms: f64,
    last_d_self_ms: f64,
    last_d_self_steps: usize,
}

impl Default for CompiledMtpState {
    fn default() -> Self {
        args!(Self; penalty_window: 0, mtp_dynamic: false, pending: None, forced_last_h: None,
            lookup_cooldown: 0, draft_rec: Vec::new(),
            d_vals: [0.0; LM_VERIFY_TOPK], d_ids: [0; LM_VERIFY_TOPK], round_probs: [0.0; NEMOCHONK_MTP_MAX_K],
            last_avail_k: 0, last_is_probe: false, last_d1_ms: 0.0, last_d_self_ms: 0.0, last_d_self_steps: 0)
    }
}

impl CompiledMtpState {
    fn draft_readout<'a>(
        &'a mut self,
        is_samp: bool,
        mask_words: Option<&'a [u32]>,
        top1: &'a mut (i32, f32),
    ) -> MtpReadout<'a> {
        if let Some(words) = mask_words {
            MtpReadout::MaskedTopK64(&mut self.d_vals, &mut self.d_ids, words)
        } else if is_samp {
            MtpReadout::TopK64(&mut self.d_vals, &mut self.d_ids)
        } else {
            MtpReadout::GreedyTop1(top1)
        }
    }
}

impl SpecSession for (&mut CompiledEngine, CompiledMtpState) {
    #[inline]
    fn max_ctx(&self) -> usize {
        self.0.max_ctx
    }
    fn draft_round(
        &mut self,
        c: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        self.0.mtp_draft_round(&mut self.1, c)
    }
    fn verify_batch(
        &mut self,
        b: &[i32],
        p: usize,
        _g: bool,
        vv: &mut [f32],
        vi: &mut [i32],
    ) -> Result<(), EngineError> {
        self.0
            .forward_wide_verify_topk64_masked(b, p, 0, &mut |_| None, vv, vi)
    }
    fn verify_batch_masked(
        &mut self,
        b: &[i32],
        p: usize,
        skip: usize,
        _g: bool,
        prep: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        vv: &mut [f32],
        vi: &mut [i32],
    ) -> Result<(), EngineError> {
        self.0
            .forward_wide_verify_topk64_masked(b, p, skip, prep, vv, vi)
    }
    fn prepare_forced_only_verify(&mut self, _cur_tok: i32) -> Result<(), EngineError> {
        if let Some(pending) = self.1.pending.take() {
            self.0.flush_pending_mtp_to_kv(pending)?;
        }
        Ok(())
    }
    fn ingest_forced_chunk(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        self.0.mtp_ingest_forced_chunk(
            &mut self.1,
            tokens,
            pos_start,
            prepare_mask,
            out_vals,
            out_ids,
        )
    }
    fn finish_forced_chunk(
        &mut self,
        pos_last_forced: usize,
        next_tok: i32,
    ) -> Result<(), EngineError> {
        let h_f16 = self
            .1
            .forced_last_h
            .take()
            .ok_or_else(|| EngineError::Runtime("missing forced_last_h".into()))?;
        self.1.pending = Some(
            args!(PendingMtpSync::OnHost; pos_start: pos_last_forced, tokens: vec![next_tok], h_f16: h_f16),
        );
        Ok(())
    }
    fn decode_target_only_masked_topk64(
        &mut self,
        cur_tok: i32,
        pos: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        self.0.mtp_prepare_target_only_topk_masked(
            &mut self.1,
            cur_tok,
            pos,
            prepare_mask,
            out_vals,
            out_ids,
        )?;
        Ok(true)
    }
    fn commit_or_rollback(
        &mut self,
        c: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        self.0.mtp_commit_or_rollback(&mut self.1, c)
    }
    fn decode_target_only_step(
        &mut self,
        t: i32,
        p: usize,
        smp: Option<&mut TokenSampler>,
        rec: &[i32],
    ) -> Result<i32, EngineError> {
        self.0.mtp_prepare_target_only_topk(&mut self.1, t, p)?;
        Ok(match smp {
            Some(s) => s.sample_from_topk(&self.1.d_vals, &self.1.d_ids, rec),
            None => self.1.d_ids[0],
        })
    }
    fn decode_target_only_coupled(
        &mut self,
        t: i32,
        p: usize,
        c: &mut CoupledSampler,
    ) -> Result<i32, EngineError> {
        self.0.mtp_prepare_target_only_topk(&mut self.1, t, p)?;
        Ok(c.sample_from_topk(p, &self.1.d_vals, &self.1.d_ids))
    }
    fn on_spec_round_complete(&mut self, s: &RoundReport, stats: &mut SpeculativeStats) {
        self.0.mtp_on_spec_round_complete(&mut self.1, s, stats);
    }
    fn on_target_only_step(&mut self, ms: f64, _t: i32, _p: usize, stats: &mut SpeculativeStats) {
        self.0.mtp_on_target_only_step(&self.1, ms, stats);
    }
    fn on_target_only_continue(&mut self, tok: i32) -> Result<(), EngineError> {
        let h_new = self.0.copy_last_h_slice_d2h(0, 1)?;
        if let Some(PendingMtpSync::OnHost { tokens, h_f16, .. }) = self.1.pending.as_mut() {
            tokens.push(tok);
            h_f16.extend_from_slice(&h_new);
        }
        Ok(())
    }
}
