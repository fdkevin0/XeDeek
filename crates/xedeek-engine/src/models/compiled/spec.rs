//! Speculative decoding hooks (`DFlash2` and `EAGLE-3`) for [`super::CompiledEngine`].

use std::path::Path;
use std::time::Instant;

use crate::causal_target::{CausalTarget, DFlashTargetRef, SpecDecodeConfig};
use crate::drafters::dflash2::DFlash2Runner;
use crate::drafters::eagle3::{Eagle3Drafter, Eagle3Exec, EAGLE_CHUNK_M};
use crate::drafters::eagle3_spec::{Eagle3PrefillResult, Eagle3Target};
use crate::kv::nvme_cache::{save_device_segments, SegmentSrc};
use crate::kv::KV_PAGE_TOKENS;
use crate::moe::MoePass;
use crate::EngineError;

use super::{args, CompiledEngine, CompiledKvStore, CompiledLoadOptions};

impl CompiledEngine {
    /// Loads a target checkpoint paired with a `DFlash2` block-diffusion drafter.
    pub(crate) fn load_with_dflash2(
        model_path: &Path,
        draft_path: &Path,
        opts: &CompiledLoadOptions,
    ) -> Result<(Self, DFlash2Runner), EngineError> {
        xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        let mut t = Self::load(model_path, opts)?;
        let lm_dt = t
            .lm_head
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("DFlash2 requires LmHeadDevice".into()))?
            .dtype();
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

    /// Loads a target checkpoint paired with a 1-layer linear-chain `EAGLE-3` drafter.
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
        (t.eagle3_nvme, t.eagle3) = (
            Some(t.nvme_cache.with_fingerprint(fp)),
            Some(Box::new((e, spec_cfg))),
        );
        Ok(t)
    }

    pub(crate) fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        let lm = self.lm_head.as_ref()?;
        Some(args!(DFlashTargetRef;
            runtime: &mut self.runtime, catalog: &self.catalog, embed_mmap: &self.embed_tokens_f16,
            lm_head: lm.weight_ref().ok()?, vocab_size: self.cfg.vocab_size,
            active_vocab: self.cfg.active_lm_head_vocab,
            logits_f32_scratch: Some(lm.logits_f32_addr()), aux_hidden: self.aux.as_f16_ref().ok()))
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
        let loaded = self.eagle3_nvme.as_ref().and_then(|c| {
            self.h_nvme_stage.as_ref()?;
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
        if let (Some(loaded), Some(stage)) = (loaded, self.h_nvme_stage.as_mut()) {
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
            self.eagle3_nvme.as_ref(),
            self.h_nvme_stage.as_mut(),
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
        save_device_segments(
            cache,
            &mut self.runtime,
            stage,
            prefix,
            None,
            &[
                SegmentSrc::PagedKv {
                    kv,
                    slot: 0,
                    n_tokens: prefix.len(),
                },
                SegmentSrc::HostBytes(&ekv),
                SegmentSrc::HostBytes(b_aux),
            ],
        )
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
        self.aux.ensure_allocated(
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
            let aux_addr = self.aux.addr();
            if let Some(e) = b_end.filter(|&e| e >= off && e < off + m) {
                final_b_aux = eagle.capture_boundary_aux(
                    &self.catalog,
                    self.runtime.compute()?,
                    aux_addr + ((e - off) * aux_row_bytes) as u64,
                )?;
            }
            let aux_ref = self.aux.as_f16_ref()?;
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
            args!(Eagle3PrefillResult; cur_tok: cur_tok, logits_opt: logits_opt, cached_tokens: cached_tokens, restore_ms: restore_ms, prefill_ms: tp0.elapsed().as_secs_f64() * 1000.0),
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
        CausalTarget::set_working_set_frozen(self, frozen);
    }
}
