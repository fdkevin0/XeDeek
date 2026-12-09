//! Lossless linear-chain EAGLE-3 speculative decoding loop (`k = 1..7`) with
//! synchronized L2 radix prefix caching, `PromptLookupIndex`, `ChainLookupIndex`,
//! `AdaptiveKController`, and greedy + stochastic Leviathan verification.

use std::path::Path;
use std::time::Instant;

use crate::kv::KV_PAGE_TOKENS;
use crate::policy::{
    dflash2_step_concentration, dflash2_survival_cutoff, topk_softmax_prob, topk_token_unary_prob,
    AdaptiveKController, ChainLookupIndex, DraftDistribution, PromptLookupIndex,
    CHAIN_DEFAULT_MIN_MATCH_LEN,
};
use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::sampler::{DraftDist, TokenSampler};

use crate::causal_actor::spec_helpers::make_adaptive_k_config;
use crate::causal_target::{CustomSpecOutput, SpecDecodeConfig, SpeculativeStats, MAX_VERIFY_M};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::qwen3_dense::eagle3::{Eagle3Drafter, EAGLE_AUX_QUEUE_CAP, EAGLE_CHUNK_M};
use crate::qwen3_dense::loader::DenseLoaded;
use crate::EngineError;

impl DenseLoaded {
    pub(crate) fn load_eagle3(
        &mut self,
        draft_path: &Path,
        opts: &super::Qwen3DenseOptions,
    ) -> Result<Eagle3Drafter, EngineError> {
        let ctx = self.runtime.context().clone();
        let list = self.runtime.compute()?;
        Eagle3Drafter::load(
            &ctx,
            list,
            draft_path,
            &self.cfg,
            &self.hf_fingerprint,
            self.max_ctx,
            opts.kv_quant,
            opts.kv_cache_dir.as_deref(),
            opts.kv_cache_disk_gb,
            opts.kv_cache_ttl_hours,
        )
    }

    pub(crate) fn run_eagle3_speculative(
        &mut self,
        eagle: &mut Eagle3Drafter,
        cfg: SpecDecodeConfig,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<CustomSpecOutput, EngineError> {
        let prompt_ids = &req.prompt_ids;
        let greedy = req.sampling.is_pure_greedy();
        let aux_layers = eagle.aux_layer_ids();
        let aux_row_bytes = eagle.aux_row_bytes();
        let max_ctx = self.max_ctx.min(eagle.max_ctx);

        let tp0 = Instant::now();
        let (cached_tokens, cached_blocks, restore_ms) =
            self.restore_eagle_nvme(eagle, prompt_ids)?;
        let ctx = self.runtime.context().clone();
        let prefill_cap = self.prefill_chunk_m.min(EAGLE_CHUNK_M);
        self.aux.ensure_allocated(
            &ctx,
            prefill_cap,
            &aux_layers,
            self.cfg.hidden_size as usize,
            self.cfg.num_hidden_layers as usize + 1,
        )?;

        let full_blocks = prompt_ids.len().saturating_sub(1) / KV_PAGE_TOKENS;
        let final_b_end = full_blocks
            .checked_sub(1)
            .filter(|_| full_blocks > cached_blocks)
            .map(|b| b * KV_PAGE_TOKENS + (KV_PAGE_TOKENS - 1));
        let mut final_b_aux = Vec::new();
        let (mut off, mut cur_tok, mut logits_opt) = (cached_tokens, 0i32, None);
        while off < prompt_ids.len() {
            let m = (prompt_ids.len() - off).min(prefill_cap);
            let is_last = off + m == prompt_ids.len();
            let (tok, lopt) = self.forward_chunk(
                &prompt_ids[off..off + m],
                off,
                is_last,
                is_last && !greedy,
                true,
            )?;
            let aux_addr = self.aux.addr();
            if let Some(b_end) = final_b_end.filter(|&e| e >= off && e < off + m) {
                let list = self.runtime.compute()?;
                let src_row = aux_addr + ((b_end - off) * aux_row_bytes) as u64;
                final_b_aux = eagle.capture_boundary_aux(&self.catalog, list, src_row)?;
            }
            let embed_mmap = &self.embed_tokens_f16;
            let list = self.runtime.compute()?;
            if is_last {
                if m > 1 {
                    eagle.prefill_kv_chunk(
                        embed_mmap,
                        &self.catalog,
                        list,
                        &prompt_ids[off + 1..off + m],
                        aux_addr,
                        off,
                    )?;
                }
                let last_aux = aux_addr + ((m - 1) * aux_row_bytes) as u64;
                eagle.push_aux_to_queue(&self.catalog, list, last_aux, 1, 0)?;
                cur_tok = tok;
                logits_opt = lopt;
            } else {
                eagle.prefill_kv_chunk(
                    embed_mmap,
                    &self.catalog,
                    list,
                    &prompt_ids[off + 1..off + 1 + m],
                    aux_addr,
                    off,
                )?;
            }
            off += m;
        }
        self.save_eagle_nvme(eagle, prompt_ids, cached_blocks, full_blocks, &final_b_aux)?;
        let prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;

        let mut sampler = (!greedy).then(|| TokenSampler::new(req.sampling.clone()));
        let mut recent = Vec::new();
        if !greedy && req.sampling.penalty_window > 0 {
            recent.extend_from_slice(
                &prompt_ids[prompt_ids.len().saturating_sub(req.sampling.penalty_window)..],
            );
        }
        if let (Some(smp), Some(mut l)) = (sampler.as_mut(), logits_opt) {
            cur_tok = smp.sample(&mut l, &recent);
            recent.push(cur_tok);
        }

        let (mut lookup, mut chain) = (PromptLookupIndex::new(), ChainLookupIndex::new());
        let use_chain = cfg.use_prompt_lookup && cfg.lookup_chain > 0;
        for &t in prompt_ids {
            if cfg.use_prompt_lookup {
                lookup.push(t);
            }
            if use_chain {
                chain.push(t);
            }
        }
        let mut generated = Vec::with_capacity(max_gen);
        push_tok(
            &mut generated,
            &mut lookup,
            &mut chain,
            cfg.use_prompt_lookup,
            use_chain,
            &mut recent,
            false,
            cur_tok,
        );
        // Exclude the prefill-emitted token so `fill_custom_spec` computes `(N - 1) / decode_s`.
        let mut stats = SpeculativeStats {
            prefill_ms,
            total_emitted: 0,
            ..Default::default()
        };
        let batch_ok = on_batch(&[cur_tok]);
        if !batch_ok || (req.eos_id >= 0 && cur_tok == req.eos_id) {
            stats.cancelled = !batch_ok;
            return Ok(CustomSpecOutput {
                generated,
                stats,
                cache_tier: if cached_tokens > 0 { 2 } else { 0 },
                cached_tokens,
                restore_ms,
            });
        }

        let mut adaptive =
            AdaptiveKController::new(make_adaptive_k_config(cfg.adaptive_k, cfg.draft_k, 8));
        let (mut cur_pos, mut eagle_kv_pos, mut aux_in_queue) =
            (prompt_ids.len(), prompt_ids.len() - 1, 1usize);
        let (mut cooldown, mut cutoff) = (0usize, cfg.draft_conf.clamp(0.0, 1.0));
        let mut history = prompt_ids.clone();
        history.push(cur_tok);
        let (mut batch, mut ddists) = ([0i32; 8], [DraftDist::default(); 8]);
        let (mut vvals, mut vids) = (
            [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
            [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
        );
        let (mut dvals, mut dids) = ([0.0f32; LM_VERIFY_TOPK], [0i32; LM_VERIFY_TOPK]);
        let mut draft_recent = Vec::new();
        let t_dec = Instant::now();

        while generated.len() < max_gen {
            let max_k = 7.min(max_ctx.saturating_sub(cur_pos + 1));
            if max_k < 1 {
                let (nt, mut nl) = self.forward_chunk(&[cur_tok], cur_pos, true, !greedy, false)?;
                let tok = if let (Some(smp), Some(logits)) = (sampler.as_mut(), nl.as_mut()) {
                    smp.sample(logits, &recent)
                } else {
                    nt
                };
                push_tok(
                    &mut generated,
                    &mut lookup,
                    &mut chain,
                    cfg.use_prompt_lookup,
                    use_chain,
                    &mut recent,
                    !greedy,
                    tok,
                );
                history.push(tok);
                (cur_tok, cur_pos, stats.verify_rounds, stats.total_emitted) = (
                    tok,
                    cur_pos + 1,
                    stats.verify_rounds + 1,
                    stats.total_emitted + 1,
                );
                if !on_batch(&[tok]) {
                    stats.cancelled = true;
                    break;
                }
                if req.eos_id >= 0 && tok == req.eos_id {
                    break;
                }
                continue;
            }
            let max_rem = (max_gen - generated.len()).min(max_k);
            let (mut k, mut used_lookup) = (0usize, false);
            if cfg.use_prompt_lookup && cooldown == 0 {
                let kl = lookup.match_draft(cfg.draft_k.min(7), max_rem, &mut batch[1..]);
                if kl >= 2 {
                    (k, batch[0], used_lookup) = (kl, cur_tok, true);
                    if !greedy {
                        for d in &mut ddists[..k] {
                            *d = DraftDist::point_mass(0);
                        }
                        for i in 0..k {
                            ddists[i] = DraftDist::point_mass(batch[i + 1]);
                        }
                    }
                }
            }
            let td0 = Instant::now();
            if !used_lookup {
                if aux_in_queue > 8 {
                    let flush_n = aux_in_queue - 1;
                    let embed_mmap = &self.embed_tokens_f16;
                    let list = self.runtime.compute()?;
                    eagle.flush_aux_queue(
                        embed_mmap,
                        &self.catalog,
                        list,
                        &history[eagle_kv_pos + 1..eagle_kv_pos + 1 + flush_n],
                        eagle_kv_pos,
                        true,
                    )?;
                    eagle_kv_pos += flush_n;
                    aux_in_queue = 1;
                }
                let n_pending = cur_pos - eagle_kv_pos;
                let k_plan = adaptive.select_k(max_rem);
                batch[0] = cur_tok;
                let win = req.sampling.penalty_window;
                draft_recent.clear();
                if !greedy && win > 0 && !recent.is_empty() {
                    draft_recent.extend_from_slice(&recent[recent.len().saturating_sub(win)..]);
                }
                let (mut survival, mut actual_k) = (1.0f32, 0usize);
                for s in 0..k_plan {
                    let embed_mmap = &self.embed_tokens_f16;
                    let list = self.runtime.compute()?;
                    if s == 0 {
                        eagle.draft_step_from_queue(
                            embed_mmap,
                            &self.catalog,
                            list,
                            &history[eagle_kv_pos + 1..eagle_kv_pos + 1 + n_pending],
                            eagle_kv_pos,
                            n_pending,
                            k_plan > 1,
                            &mut dvals,
                            &mut dids,
                        )?;
                        eagle_kv_pos += n_pending;
                        aux_in_queue = 0;
                    } else {
                        eagle.draft_step_next(
                            embed_mmap,
                            &self.catalog,
                            list,
                            batch[s],
                            cur_pos + s - 1,
                            s + 1 < k_plan,
                            &mut dvals,
                            &mut dids,
                        )?;
                    }
                    if let Some(smp) = sampler.as_mut() {
                        let dist = smp.build_draft_dist_from_topk(&dvals, &dids, &draft_recent);
                        if s >= 1 && cutoff > 0.0 {
                            let pdist = to_policy_dist(&dist);
                            if survival * dflash2_step_concentration(&dvals, &dids, &pdist) < cutoff
                            {
                                break;
                            }
                        }
                        let d_tok = smp.sample_from_draft_dist(&dist);
                        ddists[s] = dist;
                        batch[s + 1] = d_tok;
                        if win > 0 {
                            draft_recent.push(d_tok);
                        }
                        if cutoff > 0.0 {
                            survival *= topk_token_unary_prob(&dvals, &dids, d_tok).clamp(0.0, 1.0);
                        }
                    } else {
                        if s >= 1 && cutoff > 0.0 {
                            let p0 = topk_softmax_prob(&dvals, 0);
                            if survival * p0 < cutoff {
                                break;
                            }
                            survival *= p0;
                        } else if cutoff > 0.0 {
                            survival *= topk_softmax_prob(&dvals, 0);
                        }
                        batch[s + 1] = dids[0];
                    }
                    actual_k = s + 1;
                }
                k = actual_k;
                if use_chain && k < max_rem {
                    let mut app = [0i32; 7];
                    let na = chain.extend_after_draft(
                        &batch[1..=k],
                        &mut app[..cfg.lookup_chain.min(max_rem - k)],
                        CHAIN_DEFAULT_MIN_MATCH_LEN,
                    );
                    batch[1 + k..1 + k + na].copy_from_slice(&app[..na]);
                    if !greedy {
                        for t in k..k + na {
                            ddists[t] = DraftDist::point_mass(batch[t + 1]);
                        }
                    }
                    k += na;
                }
            }
            let round_draft_ms = td0.elapsed().as_secs_f64() * 1000.0;
            stats.draft_ms += round_draft_ms;

            let tv0 = Instant::now();
            let aux_addr = self.verify_batch_topk64(
                &batch[..=k],
                cur_pos,
                &aux_layers,
                true,
                &mut vvals,
                &mut vids,
            )?;
            let (gen_before, pos_before) = (generated.len(), cur_pos);
            let (mut accepted, mut all_acc, mut hit_eos) = (0usize, true, false);
            for i in 0..k {
                let r = i * LM_VERIFY_TOPK;
                let (acc, tok) = if let Some(smp) = sampler.as_mut() {
                    let res = smp.verify_draft_from_topk(
                        &vvals[r..r + LM_VERIFY_TOPK],
                        &vids[r..r + LM_VERIFY_TOPK],
                        batch[i + 1],
                        &ddists[i],
                        &recent,
                    );
                    (res.accepted, res.token)
                } else {
                    (vids[r] == batch[i + 1], vids[r])
                };
                push_tok(
                    &mut generated,
                    &mut lookup,
                    &mut chain,
                    cfg.use_prompt_lookup,
                    use_chain,
                    &mut recent,
                    !greedy,
                    tok,
                );
                history.push(tok);
                if acc {
                    accepted += 1;
                    if (req.eos_id >= 0 && tok == req.eos_id) || generated.len() >= max_gen {
                        all_acc = false;
                        hit_eos = req.eos_id >= 0 && tok == req.eos_id;
                        break;
                    }
                } else {
                    (cur_tok, all_acc) = (tok, false);
                    if req.eos_id >= 0 && tok == req.eos_id {
                        hit_eos = true;
                    }
                    break;
                }
            }
            if all_acc && generated.len() < max_gen {
                let r = k * LM_VERIFY_TOPK;
                cur_tok = sampler.as_mut().map_or(vids[r], |smp| {
                    smp.sample_from_topk(
                        &vvals[r..r + LM_VERIFY_TOPK],
                        &vids[r..r + LM_VERIFY_TOPK],
                        &recent,
                    )
                });
                push_tok(
                    &mut generated,
                    &mut lookup,
                    &mut chain,
                    cfg.use_prompt_lookup,
                    use_chain,
                    &mut recent,
                    !greedy,
                    cur_tok,
                );
                history.push(cur_tok);
                if req.eos_id >= 0 && cur_tok == req.eos_id {
                    hit_eos = true;
                }
            }
            let emitted = generated.len() - gen_before;
            cur_pos += emitted;
            if emitted > 0 {
                self.kv.truncate_to_tokens(pos_before + emitted);
                if !used_lookup {
                    eagle.truncate_kv(pos_before);
                    eagle_kv_pos = pos_before;
                    aux_in_queue = 0;
                }
                if aux_in_queue + emitted > EAGLE_AUX_QUEUE_CAP {
                    let embed_mmap = &self.embed_tokens_f16;
                    let list = self.runtime.compute()?;
                    eagle.flush_aux_queue(
                        embed_mmap,
                        &self.catalog,
                        list,
                        &history[eagle_kv_pos + 1..eagle_kv_pos + 1 + aux_in_queue],
                        eagle_kv_pos,
                        false,
                    )?;
                    eagle_kv_pos += aux_in_queue;
                    aux_in_queue = 0;
                }
                let list = self.runtime.compute()?;
                eagle.push_aux_to_queue(&self.catalog, list, aux_addr, emitted, aux_in_queue)?;
                aux_in_queue += emitted;
            }
            let round_verify_ms = tv0.elapsed().as_secs_f64() * 1000.0;
            stats.verify_ms += round_verify_ms;
            if used_lookup {
                stats.lookup_rounds += 1;
                stats.lookup_accepted += accepted;
                if accepted == 0 {
                    cooldown = 2;
                }
                adaptive.observe_lookup_round(accepted);
            } else {
                cooldown = cooldown.saturating_sub(1);
                adaptive.observe_neural_round(
                    k as i32,
                    accepted as i32,
                    round_draft_ms,
                    round_verify_ms,
                    all_acc,
                );
                cutoff = dflash2_survival_cutoff(&adaptive, k, cfg.draft_conf);
            }
            stats.verify_rounds += 1;
            stats.total_draft_proposed += k;
            stats.total_draft_accepted += accepted;
            stats.total_emitted += emitted;
            if emitted > 0 && !on_batch(&generated[gen_before..]) {
                stats.cancelled = true;
                break;
            }
            if hit_eos {
                break;
            }
        }
        stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        stats.k_choice_counts = *adaptive.k_choice_counts();
        Ok(CustomSpecOutput {
            generated,
            stats,
            cache_tier: if cached_tokens > 0 { 2 } else { 0 },
            cached_tokens,
            restore_ms,
        })
    }

    fn restore_eagle_nvme(
        &mut self,
        eagle: &mut Eagle3Drafter,
        prompt_ids: &[i32],
    ) -> Result<(usize, usize, f64), EngineError> {
        let reset = |t: &mut Self, e: &mut Eagle3Drafter| {
            t.kv.reset();
            e.reset_kv();
            Ok((0, 0, 0.0))
        };
        let t0 = Instant::now();
        let Some((cached_tokens, blocks, blob)) =
            eagle.load_nvme_checkpoint(prompt_ids, self.kv.bytes_per_page())
        else {
            return reset(self, eagle);
        };
        let t_bytes = blocks * self.kv.bytes_per_page();
        let e_bytes = blocks * eagle.kv_bytes_per_page();
        let Some(stage) = self.nvme_stage.as_mut() else {
            return reset(self, eagle);
        };
        let list = self.runtime.compute()?;
        self.kv
            .restore_slot_pages_h2d(0, list, stage, cached_tokens, &blob[..t_bytes])?;
        let embed_mmap = &self.embed_tokens_f16;
        if !eagle.restore_nvme_with_boundary(
            embed_mmap,
            &self.catalog,
            list,
            stage,
            cached_tokens,
            &blob[t_bytes..t_bytes + e_bytes],
            &blob[t_bytes + e_bytes..],
            prompt_ids[cached_tokens],
        )? {
            self.kv.reset();
            return Ok((0, 0, 0.0));
        }
        Ok((cached_tokens, blocks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn save_eagle_nvme(
        &mut self,
        eagle: &mut Eagle3Drafter,
        prompt_ids: &[i32],
        cached_blocks: usize,
        full_blocks: usize,
        final_b_aux: &[u8],
    ) -> Result<(), EngineError> {
        if full_blocks <= cached_blocks {
            return Ok(());
        }
        let prefix = &prompt_ids[..full_blocks * KV_PAGE_TOKENS];
        if !eagle.needs_nvme_checkpoint(prefix, final_b_aux) {
            return Ok(());
        }
        let Some(stage) = self.nvme_stage.as_mut() else {
            return Ok(());
        };
        let list = self.runtime.compute()?;
        let t_blob = self
            .kv
            .capture_slot_pages_d2h(0, list, stage, prefix.len())?;
        eagle.store_nvme_checkpoint(list, stage, prefix, t_blob, final_b_aux)
    }
}

fn to_policy_dist(d: &DraftDist) -> DraftDistribution {
    DraftDistribution {
        count: d.count,
        ids: d.ids,
        probs: d.probs,
    }
}

fn push_tok(
    generated: &mut Vec<i32>,
    lookup: &mut PromptLookupIndex,
    chain: &mut ChainLookupIndex,
    use_lookup: bool,
    use_chain: bool,
    recent: &mut Vec<i32>,
    track_recent: bool,
    tok: i32,
) {
    generated.push(tok);
    if use_lookup {
        lookup.push(tok);
    }
    if use_chain {
        chain.push(tok);
    }
    if track_recent {
        recent.push(tok);
    }
}
