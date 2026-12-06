//! Generic causal GPU actor (`ManagedCausalEngine`) and shared DFlash2 speculative
//! decoding helpers for `Qwen3Dense`, `Qwen38Dense`, `HybridMoe`, and `Inkling`.

pub mod causal_engine;
pub(crate) mod slot_pool;
pub(crate) mod spec_helpers;

use std::time::Instant;

use crate::policy::{
    dflash2_survival_cutoff, AdaptiveKController, ChainLookupIndex, DraftDistribution,
    PromptLookupIndex,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{GenMetrics, GenerateRequest, TokenBatch};
use xedeek_runtime::sampler::{DraftDist, TokenSampler};

use crate::causal_target::{fill_custom_spec, send_stream_event, CausalTarget, CustomSpecOutput};
use crate::causal_target::{SpecDecodeConfig, SpeculativeStats, MAX_VERIFY_M};
use crate::dflash2::DFlash2Runner;
use crate::lm_head::LM_VERIFY_TOPK;
use crate::EngineError;
use slot_pool::SpecContinuation;
use spec_helpers::{
    clamp_spec_max_k, finish_draft_and_chain, make_adaptive_k_config, push_spec_tok,
    verify_draft_round,
};

pub use causal_engine::ManagedCausalEngine;

pub(crate) struct DFlashSpecState {
    dflash2: DFlash2Runner,
    cfg: SpecDecodeConfig,
    aux_layers: Vec<u32>,
    lookup: PromptLookupIndex,
    chain: ChainLookupIndex,
    adaptive: AdaptiveKController,
}

impl DFlashSpecState {
    pub(crate) fn new(dflash2: DFlash2Runner, cfg: SpecDecodeConfig) -> Self {
        let ak = make_adaptive_k_config(cfg.adaptive_k, cfg.draft_k, dflash2.block_size());
        let aux_layers = dflash2.aux_layer_ids();
        Self {
            dflash2,
            cfg: SpecDecodeConfig {
                draft_conf: cfg.draft_conf.clamp(0.0, 1.0),
                lookup_chain: cfg.lookup_chain.min(7),
                ..cfg
            },
            aux_layers,
            lookup: PromptLookupIndex::new(),
            chain: ChainLookupIndex::new(),
            adaptive: AdaptiveKController::new(ak),
        }
    }
}

pub(crate) fn run_dflash2_spec<T: CausalTarget>(
    target: &mut T,
    spec: &mut DFlashSpecState,
    req: &GenerateRequest,
    max_gen: usize,
    tx: &mpsc::Sender<TokenBatch>,
    cancel: &CancellationToken,
    metrics: &mut GenMetrics,
) -> Result<(), EngineError> {
    let _ = run_dflash2_spec_interruptible(
        target,
        spec,
        req,
        max_gen,
        tx,
        cancel,
        metrics,
        &mut || false,
    )?;
    Ok(())
}

pub(crate) fn run_dflash2_spec_interruptible<T: CausalTarget>(
    target: &mut T,
    spec: &mut DFlashSpecState,
    req: &GenerateRequest,
    max_gen: usize,
    tx: &mpsc::Sender<TokenBatch>,
    cancel: &CancellationToken,
    metrics: &mut GenMetrics,
    should_yield: &mut dyn FnMut() -> bool,
) -> Result<Option<SpecContinuation>, EngineError> {
    let (prompt_ids, greedy) = (&req.prompt_ids, req.sampling.is_pure_greedy());
    let restore = target.try_restore_prefix(
        prompt_ids,
        prompt_ids.len().saturating_sub(prompt_ids.len().min(64)),
        false,
    )?;
    if restore.cached_tokens == 0 {
        target.reset_state()?;
    }
    spec.dflash2.reset_context();
    spec.adaptive.reset_for_request();
    spec.lookup.reset();
    spec.chain.reset();
    (
        metrics.cache_tier,
        metrics.cached_tokens,
        metrics.prefix_restore_ms,
    ) = (
        restore.cache_tier,
        restore.cached_tokens as i32,
        restore.restore_ms,
    );

    let tp0 = Instant::now();
    let cps =
        crate::kv::build_checkpoints(prompt_ids.len(), restore.cached_tokens, 0, &req.cache_plan);
    let aux_start = if prompt_ids.len() - restore.cached_tokens > 128 {
        let fast_end = prompt_ids.len() - 64;
        let mut off = restore.cached_tokens;
        for &cp in &cps {
            if cp > off && cp <= fast_end {
                target.prefill(&prompt_ids[off..cp], off, false, false)?;
                let _ = target.save_prefix_checkpoint(&prompt_ids[..cp]);
                off = cp;
            }
        }
        if off < fast_end {
            target.prefill(&prompt_ids[off..fast_end], off, false, false)?;
            let _ = target.save_prefix_checkpoint(&prompt_ids[..fast_end]);
        }
        fast_end
    } else {
        restore.cached_tokens
    };
    let (mut vvals, mut vids) = (
        [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
        [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
    );
    let (mut off, mut cur_tok, mut last_take) = (aux_start, 0i32, 0usize);
    while off < prompt_ids.len() {
        let next_cp = cps.iter().copied().find(|&cp| cp > off);
        let mut take = (prompt_ids.len() - off).min(MAX_VERIFY_M);
        let hit_cp = next_cp.is_some_and(|cp| cp <= off + take);
        if let Some(cp) = next_cp.filter(|&cp| cp <= off + take) {
            take = cp - off;
        }
        let aux_addr = target.verify_batch_topk64(
            &prompt_ids[off..off + take],
            off,
            &spec.aux_layers,
            true,
            &mut vvals[..take * LM_VERIFY_TOPK],
            &mut vids[..take * LM_VERIFY_TOPK],
        )?;
        append_dflash_aux(target, &mut spec.dflash2, aux_addr, take, off)?;
        if hit_cp {
            let _ = target.save_prefix_checkpoint(&prompt_ids[..off + take]);
        }
        last_take = take;
        if off + take == prompt_ids.len() {
            cur_tok = vids[(take - 1) * LM_VERIFY_TOPK];
        }
        off += take;
    }
    let _ = target.save_prefix_checkpoint(prompt_ids);
    metrics.prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;

    let mut sampler = (!greedy).then(|| TokenSampler::new(req.sampling.clone()));
    let (mut recent, mut draft_recent) = (Vec::new(), Vec::new());
    if !greedy && req.sampling.penalty_window > 0 {
        recent.extend_from_slice(
            &prompt_ids[prompt_ids.len().saturating_sub(req.sampling.penalty_window)..],
        );
    }
    if let Some(smp) = sampler.as_mut() {
        let row = last_take.saturating_sub(1) * LM_VERIFY_TOPK;
        cur_tok = smp.sample_from_topk(
            &vvals[row..row + LM_VERIFY_TOPK],
            &vids[row..row + LM_VERIFY_TOPK],
            &recent,
        );
        recent.push(cur_tok);
    }

    let use_chain = spec.cfg.use_prompt_lookup && spec.cfg.lookup_chain > 0;
    for &t in prompt_ids {
        if spec.cfg.use_prompt_lookup {
            spec.lookup.push(t);
        }
        if use_chain {
            spec.chain.push(t);
        }
    }
    let mut generated = Vec::with_capacity(max_gen);
    push_spec_tok(
        &mut generated,
        &mut spec.lookup,
        &mut spec.chain,
        spec.cfg.use_prompt_lookup,
        use_chain,
        &mut recent,
        false,
        cur_tok,
    );
    if !send_stream_event(tx, TokenBatch::from_tokens(vec![cur_tok]), cancel)
        || (req.eos_id >= 0 && cur_tok == req.eos_id)
    {
        metrics.generated = generated;
        metrics.cancelled = cancel.is_cancelled() || tx.is_closed();
        return Ok(None);
    }

    let (mut cur_pos, mut cooldown, mut cutoff) = (prompt_ids.len(), 0usize, spec.cfg.draft_conf);
    let (target_max_ctx, draft_max_ctx, max_dk) = (
        target.max_ctx(),
        spec.dflash2.max_ctx(),
        spec.cfg.draft_k.min(spec.dflash2.block_size() - 1),
    );
    let (mut batch, mut probs, mut ddists) = ([0i32; 8], [0.0f32; 8], [DraftDist::default(); 8]);
    let mut pdists: [DraftDistribution; 8] = core::array::from_fn(|_| DraftDistribution::default());
    let (mut stats, t_dec) = (SpeculativeStats::default(), Instant::now());

    while generated.len() < max_gen {
        let max_k = clamp_spec_max_k(
            target_max_ctx,
            draft_max_ctx,
            spec.dflash2.block_size(),
            cur_pos,
        );
        if max_k < 1 {
            let (next_tok, _) = target.decode_one(cur_tok, cur_pos, false)?;
            push_spec_tok(
                &mut generated,
                &mut spec.lookup,
                &mut spec.chain,
                spec.cfg.use_prompt_lookup,
                use_chain,
                &mut recent,
                !greedy,
                next_tok,
            );
            (cur_tok, cur_pos, stats.verify_rounds, stats.total_emitted) = (
                next_tok,
                cur_pos + 1,
                stats.verify_rounds + 1,
                stats.total_emitted + 1,
            );
            if !send_stream_event(tx, TokenBatch::from_tokens(vec![next_tok]), cancel) {
                stats.cancelled = true;
                break;
            }
            if req.eos_id >= 0 && next_tok == req.eos_id {
                break;
            }
            continue;
        }
        let max_rem = (max_gen - generated.len()).min(max_k);
        let (mut k, mut planned_k, mut used_lookup) = (0usize, 0usize, false);
        if spec.cfg.use_prompt_lookup && cooldown == 0 {
            let kl = spec.lookup.match_draft(max_dk, max_rem, &mut batch[1..]);
            if kl >= 2 {
                (k, batch[0], used_lookup) = (kl, cur_tok, true);
                if !greedy {
                    for (i, d) in ddists[..k].iter_mut().enumerate() {
                        *d = DraftDist::point_mass(batch[i + 1]);
                    }
                }
            }
        }
        let td0 = Instant::now();
        if !used_lookup {
            planned_k = spec.adaptive.select_k(max_rem);
            (k, batch[0]) = (planned_k, cur_tok);
            let mut tref = target
                .dflash_target_ref()
                .ok_or_else(|| EngineError::Runtime("missing dflash_target_ref".into()))?;
            spec.dflash2.draft_step_ref(
                &mut tref,
                cur_tok,
                cur_pos,
                k,
                &mut batch[1..],
                (greedy && cutoff > 0.0).then_some(&mut probs[..k]),
                greedy,
            )?;
            k = finish_draft_and_chain(
                &mut spec.dflash2,
                &mut spec.chain,
                sampler.as_mut(),
                cur_tok,
                k,
                max_rem,
                spec.cfg.lookup_chain,
                use_chain,
                cutoff,
                req.sampling.penalty_window,
                &recent,
                &mut draft_recent,
                &probs,
                &mut batch,
                &mut pdists,
                &mut ddists,
            );
        }
        let round_draft_ms = td0.elapsed().as_secs_f64() * 1000.0;
        stats.draft_ms += round_draft_ms;

        let tv0 = Instant::now();
        let aux_addr = target.verify_batch_topk64(
            &batch[..=k],
            cur_pos,
            &spec.aux_layers,
            true,
            &mut vvals,
            &mut vids,
        )?;
        let (gen_before, pos_before) = (generated.len(), cur_pos);
        let (accepted, all_acc, hit_eos, next_cur_tok) = verify_draft_round(
            k,
            &batch,
            &vvals,
            &vids,
            &ddists,
            sampler.as_mut(),
            &mut spec.lookup,
            &mut spec.chain,
            spec.cfg.use_prompt_lookup,
            use_chain,
            &mut recent,
            &mut generated,
            max_gen,
            req.eos_id,
            cur_tok,
        );
        cur_tok = next_cur_tok;
        let emitted = generated.len() - gen_before;
        cur_pos += emitted;
        if emitted > 0 {
            target.commit_verify(emitted)?;
            append_dflash_aux(target, &mut spec.dflash2, aux_addr, emitted, pos_before)?;
        }
        let round_verify_ms = tv0.elapsed().as_secs_f64() * 1000.0;
        stats.verify_ms += round_verify_ms;
        if used_lookup {
            stats.lookup_rounds += 1;
            stats.lookup_accepted += accepted;
            if accepted == 0 {
                cooldown = 2;
            }
            spec.adaptive.observe_lookup_round(accepted);
        } else {
            cooldown = cooldown.saturating_sub(1);
            spec.adaptive.observe_neural_round_budgeted(
                planned_k as i32,
                k as i32,
                accepted as i32,
                round_draft_ms,
                round_verify_ms,
                all_acc,
            );
            cutoff = dflash2_survival_cutoff(&spec.adaptive, planned_k, spec.cfg.draft_conf);
        }
        stats.verify_rounds += 1;
        stats.total_draft_proposed += k;
        stats.total_draft_accepted += accepted;
        stats.total_emitted += emitted;
        if emitted > 0
            && !send_stream_event(
                tx,
                TokenBatch::from_tokens(generated[gen_before..].to_vec()),
                cancel,
            )
        {
            stats.cancelled = true;
            break;
        }
        if hit_eos {
            break;
        }
        if generated.len() < max_gen && should_yield() {
            spec.dflash2.reset_context();
            stats.k_choice_counts = *spec.adaptive.k_choice_counts();
            return Ok(Some(SpecContinuation {
                cur_tok,
                cur_pos,
                generated,
                recent,
                t_dec,
                stats,
                cache_tier: metrics.cache_tier,
                cached_tokens: metrics.cached_tokens,
                prefix_restore_ms: metrics.prefix_restore_ms,
                prefill_ms: metrics.prefill_ms,
            }));
        }
    }
    stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    stats.k_choice_counts = *spec.adaptive.k_choice_counts();
    fill_custom_spec(
        metrics,
        CustomSpecOutput {
            generated,
            stats,
            cache_tier: metrics.cache_tier,
            cached_tokens: metrics.cached_tokens as usize,
            restore_ms: metrics.prefix_restore_ms,
        },
    );
    Ok(None)
}

fn append_dflash_aux<T: CausalTarget>(
    target: &mut T,
    dflash2: &mut DFlash2Runner,
    aux_addr: u64,
    m: usize,
    pos_start: usize,
) -> Result<(), EngineError> {
    let tref = target
        .dflash_target_ref()
        .ok_or_else(|| EngineError::Runtime("missing dflash_target_ref".into()))?;
    let list = tref.runtime.compute()?;
    dflash2.append_context_aux(tref.catalog, list, aux_addr, m, pos_start)?;
    list.synchronize().map_err(EngineError::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_max_k_clamped_by_target_and_draft_remaining_context() {
        // Target max_ctx=16 limits max_k even when draft max_ctx=4096 has plenty of room.
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 8), 7);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 12), 3);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 14), 1);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 15), 0);
        assert_eq!(clamp_spec_max_k(16, 4096, 8, 20), 0);

        // Draft max_ctx=32 limits max_k even when target max_ctx=4096 has room.
        assert_eq!(clamp_spec_max_k(4096, 32, 8, 20), 4);
        assert_eq!(clamp_spec_max_k(4096, 32, 8, 24), 0);

        // Edge case target_max_ctx=1..=8: remaining budget never exceeds target_max_ctx - (cur_pos + 1).
        assert_eq!(clamp_spec_max_k(1, 4096, 8, 0), 0);
        assert_eq!(clamp_spec_max_k(8, 4096, 8, 0), 7);
        assert_eq!(clamp_spec_max_k(8, 4096, 8, 1), 6);
        assert_eq!(clamp_spec_max_k(8, 4096, 8, 7), 0);
    }
}
