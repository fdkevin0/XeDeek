//! [`CompiledEngine`] integration for the 1-layer linear-chain `EAGLE-3` drafter.
//!
//! Lives under `drafters/` (above `models/`) so `models::compiled` carries zero
//! dependencies on `drafters/`, preserving an acyclic top-level module DAG.

use std::path::Path;
use std::time::Instant;

use xedeek_runtime::api::GenerateRequest;

use super::eagle3::{
    run_eagle3_speculative, Eagle3Drafter, Eagle3Exec, Eagle3PrefillResult, Eagle3Target,
    EAGLE_CHUNK_M,
};
use crate::causal_target::{CustomSpecRunOutcome, CustomSpecRunner, SpecDecodeConfig};
use crate::kv::KV_PAGE_TOKENS;
use crate::models::compiled::{CompiledEngine, CompiledLoadOptions};
use crate::moe::MoePass;
use crate::EngineError;

/// Reusable `EAGLE-3` speculative runner implementing [`CustomSpecRunner`] for [`CompiledEngine`].
pub(crate) struct Eagle3SpecRunner {
    eagle: Eagle3Drafter,
    cfg: SpecDecodeConfig,
}

impl Eagle3SpecRunner {
    #[must_use]
    pub(crate) const fn vram_bytes(&self) -> u64 {
        self.eagle.vram_bytes
    }
}

impl CustomSpecRunner<CompiledEngine> for Eagle3SpecRunner {
    fn vram_bytes(&self) -> u64 {
        Self::vram_bytes(self)
    }

    fn run_interruptible(
        &mut self,
        target: &mut CompiledEngine,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
        _should_yield: &mut dyn FnMut() -> bool,
    ) -> Result<CustomSpecRunOutcome, EngineError> {
        run_eagle3_speculative(
            &mut CompiledEagle3Target(target),
            &mut self.eagle,
            self.cfg,
            req,
            max_gen,
            on_batch,
        )
        .map(CustomSpecRunOutcome::Finished)
    }
}

/// Loads a [`CompiledEngine`] target paired with an [`Eagle3SpecRunner`] drafter and L2 cache.
pub(crate) fn load_compiled_with_eagle3(
    model_path: &Path,
    draft_path: &Path,
    opts: &CompiledLoadOptions,
    spec_cfg: SpecDecodeConfig,
) -> Result<(CompiledEngine, Eagle3SpecRunner), EngineError> {
    if !(1..=7).contains(&spec_cfg.draft_k) {
        return Err(EngineError::InvalidInput(format!(
            "EAGLE-3 draft_k must be in 1..=7 (got {})",
            spec_cfg.draft_k
        )));
    }
    xedeek_model_io::precision::require_w4_draft(opts.weight_precision)?;
    let mut target = CompiledEngine::load(model_path, opts)?;
    let (ctx, list, cfg, max_ctx, _) = target.drafter_load_ctx(false)?;
    let eagle = Eagle3Drafter::load(&ctx, list, draft_path, &cfg, max_ctx, opts.kv_quant)?;
    target.init_eagle3_nvme_cache(eagle.fingerprint(), opts.kv_quant, eagle.max_ctx)?;
    Ok((
        target,
        Eagle3SpecRunner {
            eagle,
            cfg: spec_cfg,
        },
    ))
}

struct CompiledEagle3Target<'a>(&'a mut CompiledEngine);

impl Eagle3Target for CompiledEagle3Target<'_> {
    fn eagle3_max_ctx(&self) -> usize {
        self.0.max_ctx()
    }
    fn eagle3_exec(&mut self) -> Result<Eagle3Exec<'_>, EngineError> {
        let (embed_mmap, catalog, list) = self.0.eagle3_exec_parts()?;
        Ok(Eagle3Exec {
            embed_mmap,
            catalog,
            list,
        })
    }
    fn eagle3_truncate_kv(&mut self, pos: usize) {
        self.0.eagle3_truncate_paged_kv(pos);
    }
    fn eagle3_prefill(
        &mut self,
        eagle: &mut Eagle3Drafter,
        prompt_ids: &[i32],
        aux_layers: &[u32],
        greedy: bool,
    ) -> Result<Eagle3PrefillResult, EngineError> {
        let engine = &mut *self.0;
        let (aux_row_bytes, tp0) = (eagle.aux_row_bytes(), Instant::now());
        let restored = engine.restore_eagle3_nvme_with(
            prompt_ids,
            eagle.kv_bytes_per_page(),
            aux_row_bytes,
            |embed_mmap, catalog, list, stage, boundary, segs| {
                let mut exec = Eagle3Exec {
                    embed_mmap,
                    catalog,
                    list,
                };
                eagle.restore_nvme_with_boundary(&mut exec, stage, boundary, segs)
            },
        )?;
        let (cached_tokens, cached_blocks, restore_ms) = if let Some(hit) = restored {
            hit
        } else {
            eagle.reset_kv();
            (0, 0, 0.0)
        };
        let cap = engine.eagle3_prefill_chunk_cap(EAGLE_CHUNK_M);
        engine.ensure_eagle3_aux(cap, aux_layers)?;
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
            let (tok, lopt) = engine.forward_chunk_slot(
                0,
                &prompt_ids[off..off + m],
                off,
                (is_last, is_last && !greedy, true),
                pass,
            )?;
            let aux_addr = engine.eagle3_aux_addr();
            if let Some(e) = b_end.filter(|&e| e >= off && e < off + m) {
                let (_, catalog, list) = engine.eagle3_exec_parts()?;
                final_b_aux = eagle.capture_boundary_aux(
                    catalog,
                    list,
                    aux_addr + ((e - off) * aux_row_bytes) as u64,
                )?;
            }
            let (aux_ref, embed_mmap, catalog, list) = engine.eagle3_aux_and_exec()?;
            let mut exec = Eagle3Exec {
                embed_mmap,
                catalog,
                list,
            };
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
        engine.save_eagle3_nvme_with(
            prompt_ids,
            cached_blocks,
            full_blocks,
            aux_row_bytes,
            &final_b_aux,
            |list, stage, n| eagle.capture_kv_pages_d2h(list, stage, n),
        )?;
        Ok(Eagle3PrefillResult {
            cur_tok,
            logits_opt,
            cached_tokens,
            restore_ms,
            prefill_ms: tp0.elapsed().as_secs_f64() * 1000.0,
        })
    }
    fn eagle3_verify_batch_topk64(
        &mut self,
        batch: &[i32],
        pos: usize,
        aux_layers: &[u32],
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<u64, EngineError> {
        self.0
            .forward_topk64(batch, pos, MoePass::Verify, aux_layers, true, vvals, vids)
    }
    fn eagle3_decode_one(
        &mut self,
        cur_tok: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.0.forward_chunk_slot(
            0,
            &[cur_tok],
            pos,
            (true, want_logits, false),
            MoePass::Decode,
        )
    }
    fn eagle3_set_working_set_frozen(&mut self, frozen: bool) {
        self.0.eagle3_set_dc_box_frozen(frozen);
    }
}
