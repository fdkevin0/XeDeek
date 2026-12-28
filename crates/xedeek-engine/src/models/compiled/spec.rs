//! Speculative decoding hooks (`DFlash2`, `EAGLE-3`, and embedded Depth-3 MoE `MTP`)
//! for [`super::CompiledEngine`].

use std::path::Path;
use std::time::Instant;

use xedeek_l0::MiscKernels;
use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::sampler::TokenSampler;

use crate::causal_target::{
    CustomSpecOutput, CustomSpecRunOutcome, DFlashTargetRef, DevSlice, PrefixRestore,
    SpecDecodeConfig, SpeculativeStats, MAX_VERIFY_M,
};
use crate::drafters::dflash2::DFlash2Runner;
use crate::drafters::eagle3::{Eagle3Drafter, Eagle3Exec, EAGLE_CHUNK_M};
use crate::drafters::eagle3_spec::{Eagle3PrefillResult, Eagle3Target};
use crate::drafters::qwen4_mtp::spec_decode::{
    run_speculative_with_cache_interruptible, SpecCacheRunReq, SpecRunOutcome, SpeculativeDecoder,
};
use crate::kv::nvme_cache::{save_device_segments, SegmentSrc};
use crate::kv::KV_PAGE_TOKENS;
use crate::lm_head::LM_VERIFY_TOPK;
use crate::model_loader::stage_embed_to_dev;
use crate::models::causal::rmsnorm_f16_typed;
use crate::moe::{MoeGpuCtx, MoePass, SplitRoutedStep};
use crate::policy::PromptLookupIndex;
use crate::prefix_cache::PrefixCacheManager;
use crate::spec_driver::{
    copy_recent_window, initial_recent, ms_since, run_spec_loop_auto, sample_mtp_topk_draft,
    CommitAccounting, CoupledSampler, CoupledSamplingMode, DraftRoundCtx, DraftStepDecision,
    DraftedBurst, MtpDraftSession, RoundReport, SpecContinuation, SpecIndexes, SpecLoopState,
    SpecSession, VerifyCommit,
};
use crate::EngineError;

use super::ops::dsa::{resolve_dsa_state, run_dsa_kv_and_indexer_k, run_dsa_mixer, DsaExecEnv};
use super::ops::ffn::{
    dispatch_latent_finish_post, dispatch_latent_route_kernels, dispatch_latent_shared_raw,
};
use super::{
    args, compiled_split_moe_scratch, CompiledEngine, CompiledKvStore, CompiledLoadOptions,
    EmbeddedMtpState, MtpDeviceWeights, NemoChonkMtpOutput, NEMOCHONK_MTP_MAX_K,
};

macro_rules! dsa_env {
    ($s:expr, $ws:expr) => {
        args!(DsaExecEnv; catalog: &$s.catalog, cfg: &$s.cfg, weight_arena: &$s.weight_arena, ws_arena: &mut $s.ws_arena, ws: $ws)
    };
}

// --- External DFlash2 & EAGLE-3 drafters ---

impl CompiledEngine {
    pub(crate) fn load_with_dflash2(
        model_path: &Path,
        draft_path: &Path,
        opts: &CompiledLoadOptions,
    ) -> Result<(Self, DFlash2Runner), EngineError> {
        xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        let mut t = Self::load(model_path, opts)?;
        let lm_dt = t.lm_head_mut()?.dtype();
        let ctx = t.runtime.context().clone();
        let d2 = DFlash2Runner::load_with_ctx_and_target(
            &ctx,
            t.runtime.compute()?,
            draft_path,
            Some((model_path, lm_dt)),
            t.max_ctx,
        )?;
        if d2.config().hidden_size != t.cfg.hidden_size {
            return Err(EngineError::Runtime("DFlash2 hidden_size mismatch".into()));
        }
        Ok((t, d2))
    }

    pub(crate) fn load_with_eagle3(
        model_path: &Path,
        draft_path: &Path,
        opts: &CompiledLoadOptions,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        if !(1..=7).contains(&spec_cfg.draft_k) {
            return Err(EngineError::InvalidInput(format!(
                "EAGLE-3 draft_k must be in 1..=7 (got {})",
                spec_cfg.draft_k
            )));
        }
        xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        let mut t = Self::load(model_path, opts)?;
        let ctx = t.runtime.context().clone();
        let e = Eagle3Drafter::load(
            &ctx,
            t.runtime.compute()?,
            draft_path,
            &t.cfg,
            t.max_ctx,
            opts.kv_quant,
        )?;
        let fp = format!(
            "qwen3-eagle3|target={}|draft={}|kv={:?}|ctx={}",
            t.hf_fingerprint,
            e.fingerprint(),
            opts.kv_quant,
            e.max_ctx
        );
        let eagle_nvme = t
            .prefix_cache
            .as_ref()
            .map_or(&t.cache.nvme_cache, PrefixCacheManager::nvme_cache)
            .with_fingerprint(fp);
        if eagle_nvme.enabled() && t.cache.h_nvme_stage.is_none() {
            t.cache.h_nvme_stage = Some(t.runtime.alloc_pinned_aligned(16 * 1024 * 1024)?);
        }
        (t.cache.eagle3_nvme, t.spec.eagle3) = (Some(eagle_nvme), Some(Box::new((e, spec_cfg))));
        Ok(t)
    }

    pub(crate) fn load_with_qwen4_mtp(
        model_path: &Path,
        opts: &CompiledLoadOptions,
        draft_path: Option<&Path>,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        if draft_path.is_some() {
            xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        }
        let mut t = Self::load(model_path, opts)?;
        if let Some(dp) = draft_path {
            let dec = SpeculativeDecoder::new(&mut t, dp, spec_cfg)?;
            t.spec.qwen4_mtp = Some(Box::new(dec));
        }
        Ok(t)
    }

    pub(crate) fn generate_qwen4_mtp_interruptible(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
        should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<Option<CustomSpecRunOutcome>, EngineError> {
        let (Some(mut spec), Some(mut cache)) =
            (self.spec.qwen4_mtp.take(), self.prefix_cache.take())
        else {
            return Ok(None);
        };
        let spec_req = SpecCacheRunReq {
            prompt_ids: &req.prompt_ids,
            cache_plan: &req.cache_plan,
            max_new_tokens: max_gen,
            stops: req.stop_tokens(),
            sampling: &req.sampling,
        };
        let res = run_speculative_with_cache_interruptible(
            self,
            &mut spec,
            &mut cache,
            &spec_req,
            on_batch,
            should_yield,
        );
        self.spec.qwen4_mtp = Some(spec);
        self.prefix_cache = Some(cache);
        res.map(|o| {
            Some(match o {
                SpecRunOutcome::Finished(out) => CustomSpecRunOutcome::Finished(out),
                SpecRunOutcome::Yielded(cont) => CustomSpecRunOutcome::Yielded(cont),
            })
        })
    }

    pub(crate) fn resume_qwen4_mtp_slot0(
        &mut self,
        cont: &mut SpecContinuation,
        req: &GenerateRequest,
        max_gen: usize,
        mut on_batch: &mut dyn FnMut(&[i32]) -> bool,
        mut should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<bool, EngineError> {
        let Some(mut spec) = self.spec.qwen4_mtp.take() else {
            return Err(EngineError::Runtime(
                "speculative decoder missing on slot0 resume".into(),
            ));
        };
        spec.reset_draft_context(cont.cur_pos);
        spec.reset_round_state();
        let res = spec.run_decode_loop_interruptible(
            self,
            cont.cur_tok,
            cont.cur_pos,
            max_gen,
            req.stop_tokens(),
            &req.sampling,
            cont.sampler.as_mut(),
            &mut cont.generated,
            &mut cont.recent,
            true,
            &mut on_batch,
            &mut cont.stats,
            &mut should_yield,
        );
        self.spec.qwen4_mtp = Some(spec);
        match res? {
            Some((y_tok, y_pos)) => {
                cont.cur_tok = y_tok;
                cont.cur_pos = y_pos;
                cont.t_dec = Instant::now();
                Ok(true)
            }
            None => {
                if let Some(pc) = self.prefix_cache.as_mut() {
                    pc.record_recent_prompt(&req.prompt_ids, &[]);
                }
                Ok(false)
            }
        }
    }

    pub(crate) fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        let lm = self.lm_head.as_ref()?;
        Some(args!(DFlashTargetRef;
            runtime: &mut self.runtime, catalog: &self.catalog, embed_mmap: &self.embed_tokens_f16,
            lm_head: lm.weight_ref().ok()?, vocab_size: self.cfg.vocab_size, active_vocab: self.cfg.active_lm_head_vocab,
            logits_f32_scratch: Some(lm.logits_f32_addr()), aux_hidden: self.spec.aux.as_f16_ref().ok()))
    }

    fn restore_eagle_nvme(
        &mut self,
        eagle: &mut Eagle3Drafter,
        prompt_ids: &[i32],
    ) -> Result<(usize, usize, f64), EngineError> {
        let CompiledKvStore::Paged(kv) = &mut self.kv_store else {
            return Err(EngineError::Runtime(
                "EAGLE-3 requires PagedKvDevice".into(),
            ));
        };
        let (t_bpp, e_bpp, b_aux) = (
            kv.bytes_per_page(),
            eagle.kv_bytes_per_page(),
            eagle.aux_row_bytes(),
        );
        let loaded = self.cache.eagle3_nvme.as_ref().and_then(|c| {
            self.cache.h_nvme_stage.as_ref()?;
            c.find_and_load_segments(prompt_ids, prompt_ids.len().saturating_sub(1), true, |n| {
                (n > 0 && n.is_multiple_of(KV_PAGE_TOKENS)).then(|| {
                    vec![
                        (n / KV_PAGE_TOKENS) * t_bpp,
                        (n / KV_PAGE_TOKENS) * e_bpp,
                        b_aux,
                    ]
                })
            })
        });
        if let (Some(loaded), Some(stage)) = (loaded, self.cache.h_nvme_stage.as_mut()) {
            if let Some(segs) = loaded.segments() {
                let (ct, list) = (loaded.token_count(), self.runtime.compute()?);
                kv.restore_slot_pages_h2d(0, list, stage, ct, segs[0])?;
                let mut exec = args!(Eagle3Exec; embed_mmap: &self.embed_tokens_f16, catalog: &self.catalog, list: list);
                if eagle.restore_nvme_with_boundary(
                    &mut exec,
                    stage,
                    (ct, prompt_ids[ct]),
                    (segs[1], segs[2]),
                )? {
                    return Ok((ct, ct / KV_PAGE_TOKENS, loaded.elapsed_ms()));
                }
            }
        }
        kv.reset();
        eagle.reset_kv();
        Ok((0, 0, 0.0))
    }

    fn save_eagle_nvme(
        &mut self,
        eagle: &Eagle3Drafter,
        prompt_ids: &[i32],
        cached_blocks: usize,
        full_blocks: usize,
        b_aux: &[u8],
    ) -> Result<(), EngineError> {
        let (Some(cache), Some(stage), CompiledKvStore::Paged(kv)) = (
            self.cache.eagle3_nvme.as_ref(),
            self.cache.h_nvme_stage.as_mut(),
            &self.kv_store,
        ) else {
            return Ok(());
        };
        let prefix = &prompt_ids[..full_blocks * KV_PAGE_TOKENS];
        if full_blocks <= cached_blocks
            || b_aux.len() != eagle.aux_row_bytes()
            || !cache.can_store_exact(prefix, false)
        {
            return Ok(());
        }
        let ekv = eagle.capture_kv_pages_d2h(self.runtime.compute()?, stage, prefix.len())?;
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

impl Eagle3Target for CompiledEngine {
    fn eagle3_max_ctx(&self) -> usize {
        self.max_ctx
    }
    fn eagle3_exec(&mut self) -> Result<Eagle3Exec<'_>, EngineError> {
        Ok(
            args!(Eagle3Exec; embed_mmap: &self.embed_tokens_f16, catalog: &self.catalog, list: self.runtime.compute()?),
        )
    }
    fn eagle3_truncate_kv(&mut self, pos: usize) {
        if let CompiledKvStore::Paged(kv) = &mut self.kv_store {
            kv.truncate_to_tokens(pos);
        }
    }
    fn eagle3_prefill(
        &mut self,
        eagle: &mut Eagle3Drafter,
        prompt_ids: &[i32],
        aux_layers: &[u32],
        greedy: bool,
    ) -> Result<Eagle3PrefillResult, EngineError> {
        let (aux_row_bytes, tp0) = (eagle.aux_row_bytes(), Instant::now());
        let (cached_tokens, cached_blocks, restore_ms) =
            self.restore_eagle_nvme(eagle, prompt_ids)?;
        let (ctx, cap) = (
            self.runtime.context().clone(),
            self.prefill_chunk_m.min(EAGLE_CHUNK_M),
        );
        self.spec.aux.ensure_allocated(
            &ctx,
            cap,
            aux_layers,
            self.cfg.hidden_size as usize,
            self.cfg.num_hidden_layers as usize + 1,
        )?;
        let full_blocks = prompt_ids.len().saturating_sub(1) / KV_PAGE_TOKENS;
        let b_end = full_blocks
            .checked_sub(1)
            .filter(|_| full_blocks > cached_blocks)
            .map(|b| b * KV_PAGE_TOKENS + KV_PAGE_TOKENS - 1);
        let (mut final_b_aux, mut off, mut cur_tok, mut logits_opt) =
            (Vec::new(), cached_tokens, 0i32, None);
        while off < prompt_ids.len() {
            let m = (prompt_ids.len() - off).min(cap);
            let is_last = off + m == prompt_ids.len();
            let pass = if m == 1 {
                MoePass::Decode
            } else {
                MoePass::Prefill
            };
            let (tok, lopt) = self.forward_chunk_slot(
                0,
                &prompt_ids[off..off + m],
                off,
                (is_last, is_last && !greedy, true),
                pass,
            )?;
            let aux_addr = self.spec.aux.addr();
            if let Some(e) = b_end.filter(|&e| e >= off && e < off + m) {
                final_b_aux = eagle.capture_boundary_aux(
                    &self.catalog,
                    self.runtime.compute()?,
                    aux_addr + ((e - off) * aux_row_bytes) as u64,
                )?;
            }
            let aux_ref = self.spec.aux.as_f16_ref()?;
            let mut exec = args!(Eagle3Exec; embed_mmap: &self.embed_tokens_f16, catalog: &self.catalog, list: self.runtime.compute()?);
            let kv_m = m - usize::from(is_last);
            if kv_m > 0 {
                eagle.prefill_kv_chunk(
                    &mut exec,
                    &prompt_ids[off + 1..off + 1 + kv_m],
                    aux_ref,
                    off,
                )?;
            }
            if is_last {
                eagle.push_aux_to_queue(
                    exec.catalog,
                    exec.list,
                    aux_addr + ((m - 1) * aux_row_bytes) as u64,
                    1,
                    0,
                )?;
                (cur_tok, logits_opt) = (tok, lopt);
            }
            off += m;
        }
        self.save_eagle_nvme(eagle, prompt_ids, cached_blocks, full_blocks, &final_b_aux)?;
        Ok(
            args!(Eagle3PrefillResult; cur_tok: cur_tok, logits_opt: logits_opt, cached_tokens: cached_tokens,
            restore_ms: restore_ms, prefill_ms: tp0.elapsed().as_secs_f64() * 1000.0),
        )
    }
    fn eagle3_verify_batch_topk64(
        &mut self,
        batch: &[i32],
        pos: usize,
        aux_layers: &[u32],
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<u64, EngineError> {
        self.forward_topk64(batch, pos, MoePass::Verify, aux_layers, true, vvals, vids)
    }
    fn eagle3_decode_one(
        &mut self,
        cur_tok: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.forward_chunk_slot(
            0,
            &[cur_tok],
            pos,
            (true, want_logits, false),
            MoePass::Decode,
        )
    }
    fn eagle3_set_working_set_frozen(&mut self, frozen: bool) {
        if let Some(dc) = self.cache.dc_box.as_mut() {
            dc.set_working_set_frozen(frozen);
        }
    }
}

// --- Embedded Depth-3 MoE MTP (`mtp_layers.0`) lossless speculative decoding ---

enum MtpReadout<'a> {
    None,
    TopK64(&'a mut [f32], &'a mut [i32]),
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
    ) -> Result<(MtpDeviceWeights, [DevSlice; 3]), EngineError> {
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
            .ok_or_else(|| EngineError::Runtime("missing MTP DSA planes".into()))?;
        Ok((w, resolve_dsa_state(&self.state_arena, p, 0)?))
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
        let ((w, caches), ws) = (self.mtp_ctx("prefill_mtp_kv_only", m, pos_start)?, self.ws);
        self.run_mtp_input_mix(&w, tokens, h_prev)?;
        self.mtp_rmsnorm(ws.d_mtp_x, w.attn_norm, ws.d_wide_in, m as i32)?;
        let list = self.runtime.compute()?;
        run_dsa_kv_and_indexer_k(
            &mut dsa_env!(self, &ws),
            list,
            &w.dsa,
            caches,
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
        let ((w, caches), ws, m_i32) = (
            self.mtp_ctx("forward_mtp_device", m, pos_start)?,
            self.ws,
            m as i32,
        );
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
            let list = self.runtime.compute()?;
            run_dsa_mixer(
                &mut dsa_env!(self, &ws),
                list,
                &w.dsa,
                caches,
                (ws.d_wide_in, ws.d_mlp_out, m_i32, pos_start as i32),
            )?;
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
                self.readout_mtp_last_h(
                    ws.d_norm,
                    m,
                    MtpReadout::TopK64(&mut first_vals, &mut first_ids),
                )?;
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

    pub(crate) fn generate_spec_mtp(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<CustomSpecOutput, EngineError> {
        let prompt_ids = &req.prompt_ids;
        if prompt_ids.is_empty() || max_gen == 0 {
            return Ok(CustomSpecOutput::default());
        }
        let mtp_dyn = self.spec.mtp.as_mut().is_some_and(|m| {
            m.ctrl.reset_for_request();
            m.ctrl.is_enabled()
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
        } = self.prefill_prompt_with_mtp(prompt_ids, restore.cached_tokens, carry_h)?;
        stats.prefill_ms = ms_since(t_pre);
        let _ = self.save_wide_l1_checkpoint(prompt_ids);
        if self.cache.gdp_ckpt_len == prompt_ids.len() {
            self.cache.mtp_ckpt_len = prompt_ids.len();
            self.cache.mtp_ckpt_h_last.clone_from(&last_h);
        }
        let cur_tok = match coupled.as_mut() {
            Some(c) => {
                let t = c.sample_from_topk(prompt_ids.len() - 1, &first_vals, &first_ids);
                recent.push(t);
                t
            }
            None => first_ids[0],
        };
        let (mut lookup, mut generated) = (PromptLookupIndex::new(), Vec::with_capacity(max_gen));
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
        idx.begin(prompt_ids, &mut generated, cur_tok);
        let keep_going = on_batch(&[cur_tok]);
        stats.cancelled = !keep_going;
        if keep_going && !req.is_eos_token(cur_tok) && generated.len() < max_gen {
            let t_dec = Instant::now();
            let pending = args!(PendingMtpSync::OnHost; pos_start: prompt_ids.len() - 1, tokens: vec![cur_tok], h_f16: last_h);
            let st = super::pod!(CompiledMtpState; penalty_window = req.sampling.penalty_window, mtp_dynamic = mtp_dyn, pending = Some(pending));
            let ls = args!(SpecLoopState; cur_tok: cur_tok, cur_pos: prompt_ids.len(), max_gen: max_gen, stops: req.stop_tokens(),
                sampler: None, recent: &mut recent, generated: &mut generated, stats: &mut stats);
            let _ = run_spec_loop_auto(
                &mut (self, st),
                &mut idx,
                ls,
                coupled.as_mut(),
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

    fn mtp_draft_round(
        &mut self,
        st: &mut CompiledMtpState,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let ctx_k = self.max_ctx.saturating_sub(ctx.cur_pos + 1);
        let (avail_k, budget_k, is_probe) = {
            let mtp = self.mtp_mut()?;
            let ak = if ctx.rem_gen >= 2 && ctx_k >= 1 {
                mtp.draft_k.min(ctx.rem_gen - 1).min(ctx_k)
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
        let (td0, is_samp) = (
            Instant::now(),
            ctx.coupled.is_some() || ctx.sampler.is_some(),
        );
        if ctx.coupled.is_none() && ctx.sampler.is_some() {
            copy_recent_window(&mut st.draft_rec, ctx.recent, st.penalty_window);
        }
        let pending = st
            .pending
            .take()
            .ok_or_else(|| EngineError::Runtime("missing pending MTP sync".into()))?;
        let mut greedy_top1 = (0i32, 0.0f32);
        let mut cur_h = self.sync_pending_mtp_and_draft_first(
            pending,
            st.draft_readout(is_samp, &mut greedy_top1),
        )?;
        st.last_d1_ms = ms_since(td0);
        let committed_pos = self.spec.mtp.as_ref().map_or(0, |m| m.seq_pos);
        ctx.batch[0] = ctx.cur_tok;
        let (mut k, mut d_ms, mut d_steps, mut sess, mut to_b) =
            (0usize, 0.0f64, 0usize, MtpDraftSession::new(), true);
        for step in 0..budget_k {
            if step > 0 {
                let prev = ctx.batch[step];
                if ctx.stops.contains(prev) {
                    break;
                }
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
                    committed_pos + step - 1,
                    st.draft_readout(is_samp, &mut greedy_top1),
                )?;
                (d_ms, d_steps, cur_h, to_b) = (d_ms + ms_since(ts0), d_steps + 1, out_h, !to_b);
            }
            let (tok, prob) = if is_samp {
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
            (ctx.batch[step + 1], st.round_probs[step], k) = (tok, prob, step + 1);
            if dec == DraftStepDecision::StopKeep {
                break;
            }
        }
        if let Some(mtp) = self.spec.mtp.as_mut() {
            mtp.seq_pos = committed_pos;
        }
        (st.last_d_self_ms, st.last_d_self_steps) = (d_ms, d_steps);
        Ok(Some(
            args!(DraftedBurst; k: k, planned_k: budget_k, used_lookup: false),
        ))
    }

    fn mtp_prepare_target_only_topk(
        &mut self,
        st: &mut CompiledMtpState,
        cur_tok: i32,
        pos: usize,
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
        self.forward_wide_verify_topk64(&[cur_tok], pos, &mut st.d_vals, &mut st.d_ids)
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
        st: &CompiledMtpState,
        s: &RoundReport,
        stats: &mut SpeculativeStats,
    ) {
        stats.total_draft_proposed += s.k;
        stats.total_draft_accepted += s.accepted;
        stats.k_choice_counts[s.k.min(8)] += 1;
        if let Some(mtp) = self.spec.mtp.as_mut() {
            mtp.ctrl.observe_spec_round(
                &st.round_probs[..s.k],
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
        args!(Self; penalty_window: 0, mtp_dynamic: false, pending: None, draft_rec: Vec::new(),
            d_vals: [0.0; LM_VERIFY_TOPK], d_ids: [0; LM_VERIFY_TOPK], round_probs: [0.0; NEMOCHONK_MTP_MAX_K],
            last_avail_k: 0, last_is_probe: false, last_d1_ms: 0.0, last_d_self_ms: 0.0, last_d_self_steps: 0)
    }
}

impl CompiledMtpState {
    fn draft_readout<'a>(&'a mut self, is_samp: bool, top1: &'a mut (i32, f32)) -> MtpReadout<'a> {
        if is_samp {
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
        self.0.forward_wide_verify_topk64(b, p, vv, vi)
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
        self.0.mtp_on_spec_round_complete(&self.1, s, stats);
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
