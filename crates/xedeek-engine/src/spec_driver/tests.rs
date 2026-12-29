use super::*;
use crate::policy::AdaptiveKConfig;

/// Deterministic offline mock [`SpecTarget`] with an explicit KV token log so rollback
/// and exact greedy/stochastic parity can be verified without a GPU.
struct MockTarget {
    vocab_size: usize,
    max_ctx: usize,
    kv_tokens: Vec<i32>,
    rollback_events: Vec<(usize, usize, usize)>,
    verify_calls: usize,
    decode_one_calls: usize,
    yield_positions: Vec<usize>,
}

impl MockTarget {
    fn new(vocab_size: usize, max_ctx: usize, prompt: &[i32]) -> Self {
        Self {
            vocab_size,
            max_ctx,
            kv_tokens: prompt.to_vec(),
            rollback_events: Vec::new(),
            verify_calls: 0,
            decode_one_calls: 0,
            yield_positions: Vec::new(),
        }
    }

    /// Deterministic logit distribution conditioned on `(cur_tok, pos)` so every
    /// verify row and `decode_one` call agree identically.
    fn logits_for(&self, tok: i32, pos: usize) -> Vec<f32> {
        let v = self.vocab_size;
        let mut logits = vec![-10.0f32; v];
        let primary = ((tok.unsigned_abs() as usize * 7 + pos * 3 + 5) % (v - 4)) + 1;
        let second = ((primary + 11) % (v - 4)) + 1;
        let third = ((primary + 23) % (v - 4)) + 1;
        logits[primary] = 3.2;
        logits[second] = 2.6;
        logits[third] = 2.1;
        logits
    }

    fn fill_topk_row(&self, tok: i32, pos: usize, dst_vals: &mut [f32], dst_ids: &mut [i32]) {
        let logits = self.logits_for(tok, pos);
        let mut pairs: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for i in 0..LM_VERIFY_TOPK {
            if let Some(&(id, val)) = pairs.get(i) {
                dst_ids[i] = id as i32;
                dst_vals[i] = val;
            } else {
                dst_ids[i] = 0;
                dst_vals[i] = f32::NEG_INFINITY;
            }
        }
    }
}

impl SpecTarget for MockTarget {
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    fn verify_batch_topk(
        &mut self,
        batch: &[i32],
        pos: usize,
        _greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        assert_eq!(
            self.kv_tokens.len(),
            pos,
            "target KV must match pos before verify"
        );
        self.verify_calls += 1;
        // Speculatively append all `k + 1` verified tokens; rejected tail must be rolled back.
        self.kv_tokens.extend_from_slice(batch);
        for (row, &tok) in batch.iter().enumerate() {
            let r = row * LM_VERIFY_TOPK;
            self.fill_topk_row(
                tok,
                pos + row,
                &mut vvals[r..r + LM_VERIFY_TOPK],
                &mut vids[r..r + LM_VERIFY_TOPK],
            );
        }
        Ok(())
    }

    fn commit_or_rollback(
        &mut self,
        pos_before: usize,
        emitted: usize,
        proposed_k: usize,
    ) -> Result<(), EngineError> {
        let verified_m = proposed_k + 1;
        let expected_after_verify = pos_before + verified_m;
        assert_eq!(self.kv_tokens.len(), expected_after_verify);
        let keep = pos_before + emitted;
        if keep < self.kv_tokens.len() {
            self.rollback_events
                .push((pos_before, emitted, verified_m - emitted));
            self.kv_tokens.truncate(keep);
        }
        Ok(())
    }

    fn decode_one(
        &mut self,
        cur_tok: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        assert_eq!(self.kv_tokens.len(), pos);
        self.decode_one_calls += 1;
        self.kv_tokens.push(cur_tok);
        let logits = self.logits_for(cur_tok, pos);
        let (argmax, _) = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
            .unwrap();
        Ok((argmax as i32, want_logits.then_some(logits)))
    }

    fn on_yield(&mut self, cur_pos: usize) {
        self.yield_positions.push(cur_pos);
    }
}

#[derive(Clone, Copy)]
enum MockDraftMode {
    /// Mirrors the target's top-1 for the first `match_prefix` steps, then injects a mismatch.
    PartialMatch { k: usize, match_prefix: usize },
    /// Always drafts token `tok` (useful for testing 0% acceptance / rollback / roofline).
    Constant { k: usize, tok: i32 },
    /// Drafts a fixed sequence of tokens (repeats last if shorter than `k`).
    Scripted(&'static [i32]),
}

struct MockDrafter {
    vocab_size: usize,
    mode: MockDraftMode,
    draft_calls: usize,
    yield_count: usize,
}

impl MockDrafter {
    fn new(vocab_size: usize, mode: MockDraftMode) -> Self {
        Self {
            vocab_size,
            mode,
            draft_calls: 0,
            yield_count: 0,
        }
    }

    fn target_argmax(&self, tok: i32, pos: usize) -> i32 {
        let v = self.vocab_size;
        (((tok.unsigned_abs() as usize * 7 + pos * 3 + 5) % (v - 4)) + 1) as i32
    }
}

impl SpecDrafter for MockDrafter {
    fn draft(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
        target_max_ctx: usize,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let ctx_k = 7.min(target_max_ctx.saturating_sub(ctx.cur_pos + 1));
        let max_rem = ctx.rem_gen.min(ctx_k);
        if max_rem < 1 {
            return Ok(None);
        }
        self.draft_calls += 1;
        ctx.batch[0] = ctx.cur_tok;

        let k = match self.mode {
            MockDraftMode::PartialMatch { k, match_prefix } => {
                let actual_k = k.min(max_rem);
                let mut prev = ctx.cur_tok;
                for s in 0..actual_k {
                    let expected = self.target_argmax(prev, ctx.cur_pos + s);
                    let drafted = if s < match_prefix {
                        expected
                    } else {
                        ((expected as usize % (self.vocab_size - 4)) + 2) as i32
                    };
                    ctx.batch[s + 1] = drafted;
                    if ctx.sampler.is_some() {
                        ctx.ddists[s] = DraftDist::point_mass(drafted);
                    }
                    prev = drafted;
                }
                actual_k
            }
            MockDraftMode::Constant { k, tok } => {
                let actual_k = k.min(max_rem);
                for s in 0..actual_k {
                    ctx.batch[s + 1] = tok;
                    if ctx.sampler.is_some() {
                        ctx.ddists[s] = DraftDist::point_mass(tok);
                    }
                }
                actual_k
            }
            MockDraftMode::Scripted(seq) => {
                let actual_k = seq.len().min(max_rem);
                for s in 0..actual_k {
                    let tok = seq[s];
                    ctx.batch[s + 1] = tok;
                    if ctx.sampler.is_some() {
                        ctx.ddists[s] = DraftDist::point_mass(tok);
                    }
                }
                actual_k
            }
        };

        Ok(Some(DraftedBurst {
            k,
            planned_k: k,
            used_lookup: false,
        }))
    }

    fn on_yield(&mut self, _cur_pos: usize) {
        self.yield_count += 1;
    }
}

#[test]
fn round_stats_match_expected_semantics() {
    let mut stats = SpeculativeStats::default();
    record_draft_round_stats(&mut stats, true, 4, 3);
    record_draft_round_stats(&mut stats, false, 5, 2);
    assert_eq!(stats.lookup_rounds, 1);
    assert_eq!(stats.lookup_accepted, 3);
    assert_eq!(stats.total_draft_proposed, 9);
    assert_eq!(stats.total_draft_accepted, 5);
}

#[test]
fn target_only_step_requests_logits_for_penalties_and_preserves_greedy_fast_path() {
    let mut sampler = TokenSampler::new(SamplingParams {
        repetition_penalty: 2.0,
        seed: 42,
        ..SamplingParams::greedy()
    });
    let penalized = decode_target_only(Some(&mut sampler), &[0], |want_logits| {
        assert!(want_logits);
        Ok((0, Some(vec![3.0, 2.0])))
    })
    .unwrap();
    assert_eq!(penalized, 1);

    let greedy = decode_target_only(None, &[0], |want_logits| {
        assert!(!want_logits);
        Ok((0, None))
    })
    .unwrap();
    assert_eq!(greedy, 0);
}

#[test]
fn secondary_stop_cuts_a_verified_burst_before_the_bonus_and_kv_commit() {
    let mut lookup = PromptLookupIndex::new();
    let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
    let mut generated = vec![5];
    let stops = StopTokens::new(99, &[20]);
    let mut ids = [0; LM_VERIFY_TOPK * 4];
    ids[0] = 10;
    ids[LM_VERIFY_TOPK] = 20;
    ids[LM_VERIFY_TOPK * 2] = 30;
    ids[LM_VERIFY_TOPK * 3] = 40;
    let v = verify_round(
        &mut idx,
        3,
        &[5, 10, 20, 30, 0, 0, 0, 0],
        &[],
        &ids,
        &[DraftDist::default(); 8],
        None,
        &mut Vec::new(),
        &mut generated,
        8,
        stops,
        5,
    );
    assert_eq!(generated, [5, 10, 20]);
    assert_eq!(
        (v.cur_tok, v.accepted, v.all_accepted, v.hit_eos),
        (20, 2, false, true)
    );
}

#[test]
fn secondary_stop_applies_to_corrections_and_bonus_tokens_without_primary_eos() {
    let mut lookup = PromptLookupIndex::new();
    let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
    let mut ids = [0; LM_VERIFY_TOPK * 2];
    ids[0] = 7;
    ids[LM_VERIFY_TOPK] = 8;
    let mut round = |draft, stop| {
        let mut generated = vec![5];
        let result = verify_round(
            &mut idx,
            1,
            &[5, draft, 0, 0, 0, 0, 0, 0],
            &[],
            &ids,
            &[DraftDist::default(); 8],
            None,
            &mut Vec::new(),
            &mut generated,
            8,
            StopTokens::new(-1, &[stop]),
            5,
        );
        (generated, result.accepted, result.hit_eos)
    };
    assert_eq!(round(9, 7), (vec![5, 7], 0, true));
    assert_eq!(round(7, 8), (vec![5, 7, 8], 1, true));
    assert_eq!(round(7, 9), (vec![5, 7, 8], 1, false));
}

#[test]
fn prompt_lookup_only_indexes_and_matches_repeated_suffix() {
    let mut lookup = PromptLookupIndex::new();
    let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, true);
    let prompt = [
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 99, 10, 11, 12, 13, 14, 15, 16,
    ];
    let mut generated = Vec::new();
    idx.begin(&prompt, &mut generated, 17);

    let mut batch = [0i32; 8];
    assert_eq!(idx.lookup_draft_greedy(1, 4, 17, &mut batch), 1);
    assert_eq!(&batch[..2], &[17, 18]);
    let mut ddists = [DraftDist::default(); 8];
    assert_eq!(
        idx.lookup_draft(1, 4, 17, &mut batch, &mut ddists, false),
        0
    );
    assert_eq!(ddists[0].count, 0);

    let k = idx.lookup_draft_greedy(4, 4, 17, &mut batch);
    assert_eq!(k, 4);
    assert_eq!(&batch[..=4], &[17, 18, 19, 20, 21]);
}

fn greedy_baseline_tokens(prompt: &[i32], first_tok: i32, total_len: usize) -> Vec<i32> {
    let mut target = MockTarget::new(128, 64, prompt);
    let mut seq = vec![first_tok];
    let (mut cur_tok, mut cur_pos) = (first_tok, prompt.len());
    while seq.len() < total_len {
        let (next, _) = target.decode_one(cur_tok, cur_pos, false).unwrap();
        seq.push(next);
        (cur_tok, cur_pos) = (next, cur_pos + 1);
    }
    seq
}

fn run_greedy_spec_pair(
    prompt: &[i32],
    first_tok: i32,
    max_gen: usize,
    stops: StopTokens<'_>,
    mode: MockDraftMode,
) -> (Vec<i32>, Vec<i32>, SpeculativeStats, MockTarget) {
    let mut pair = SpecPair::new(
        MockTarget::new(128, 64, prompt),
        MockDrafter::new(128, mode),
    );
    let mut lookup = PromptLookupIndex::new();
    let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
    let (mut generated, mut recent, mut stats) =
        (Vec::new(), Vec::new(), SpeculativeStats::default());
    idx.begin(prompt, &mut generated, first_tok);
    let mut streamed = vec![first_tok];
    let state = SpecLoopState {
        cur_tok: first_tok,
        cur_pos: prompt.len(),
        max_gen,
        stops,
        sampler: None,
        recent: &mut recent,
        generated: &mut generated,
        stats: &mut stats,
    };
    let (outcome, _, _) = run_spec_loop_auto(
        &mut pair,
        &mut idx,
        state,
        None,
        |c| {
            streamed.extend_from_slice(c);
            true
        },
        || false,
    )
    .unwrap();
    assert_eq!(outcome, SpecLoopOutcome::Finished);
    (generated, streamed, stats, pair.target)
}

fn assert_greedy_modes_match(
    prompt: &[i32],
    first_tok: i32,
    expected: &[i32],
    modes: &[MockDraftMode],
) {
    for &mode in modes {
        let (gen, streamed, _, target) = run_greedy_spec_pair(
            prompt,
            first_tok,
            expected.len(),
            StopTokens::new(-1, &[]),
            mode,
        );
        assert_eq!((gen.as_slice(), streamed.as_slice()), (expected, expected));
        assert_eq!(target.kv_tokens.len(), prompt.len() + expected.len() - 1);
        assert_eq!(&target.kv_tokens[..prompt.len()], prompt);
        assert_eq!(
            &target.kv_tokens[prompt.len()..],
            &expected[..expected.len() - 1]
        );
    }
}

fn assert_stop_cases(
    prompt: &[i32],
    first_tok: i32,
    seq: &[i32],
    cases: &[(StopTokens<'_>, usize, bool)],
) {
    let mode = MockDraftMode::PartialMatch {
        k: 4,
        match_prefix: 4,
    };
    for &(stops, expected_len, expect_rollback) in cases {
        let (gen, streamed, _, target) = run_greedy_spec_pair(prompt, first_tok, 16, stops, mode);
        assert_eq!(
            (gen.as_slice(), streamed.as_slice()),
            (&seq[..expected_len], &seq[..expected_len])
        );
        assert_eq!(target.kv_tokens.len(), prompt.len() + expected_len - 1);
        assert_eq!(
            !target.rollback_events.is_empty(),
            expect_rollback,
            "stop at len={expected_len}"
        );
    }
}

#[test]
fn unified_loop_matches_target_only_greedy_across_full_partial_and_zero_acceptance() {
    let prompt = [3, 11, 19, 27];
    let expected = greedy_baseline_tokens(&prompt, 42, 24);
    assert_greedy_modes_match(
        &prompt,
        42,
        &expected,
        &[
            MockDraftMode::Constant { k: 4, tok: 120 },
            MockDraftMode::PartialMatch {
                k: 4,
                match_prefix: 2,
            },
            MockDraftMode::PartialMatch {
                k: 5,
                match_prefix: 5,
            },
        ],
    );
}

#[test]
fn unified_loop_truncates_on_primary_and_secondary_stops_and_rolls_back_kv() {
    let prompt = [3, 11, 19, 27];
    let seq = greedy_baseline_tokens(&prompt, 42, 11);
    assert_stop_cases(
        &prompt,
        42,
        &seq,
        &[
            (StopTokens::new(seq[3], &[]), 4, true),
            (StopTokens::new(-1, &[seq[4]]), 5, true),
            (StopTokens::new(-1, &[seq[5]]), 6, false),
        ],
    );
}

fn init_mock_stochastic_spec(
    vocab: usize,
    prompt: &[i32],
    first_tok: i32,
    max_gen: usize,
    sampling: &SamplingParams,
) -> (SpecPair<MockTarget, MockDrafter>, SpecContinuation) {
    let pair = SpecPair::new(
        MockTarget::new(vocab, 64, prompt),
        MockDrafter::new(
            vocab,
            MockDraftMode::PartialMatch {
                k: 3,
                match_prefix: 2,
            },
        ),
    );
    let mut recent = initial_recent(prompt, sampling, max_gen);
    recent.push(first_tok);
    let cont = SpecContinuation {
        cur_tok: first_tok,
        cur_pos: prompt.len(),
        generated: Vec::new(),
        recent,
        sampler: new_sampler_from_params(sampling),
        t_dec: Instant::now(),
        stats: SpeculativeStats::default(),
        cache_tier: 0,
        cached_tokens: 0,
        restore_ms: 0.0,
    };
    (pair, cont)
}

fn drive_mock_cont(
    pair: &mut SpecPair<MockTarget, MockDrafter>,
    idx: &mut SpecIndexes<'_>,
    cont: &mut SpecContinuation,
    max_gen: usize,
    on_batch: impl FnMut(&[i32]) -> bool,
    should_yield: impl FnMut() -> bool,
) -> SpecLoopOutcome {
    let state = SpecLoopState {
        cur_tok: cont.cur_tok,
        cur_pos: cont.cur_pos,
        max_gen,
        stops: StopTokens::new(-1, &[]),
        sampler: cont.sampler.as_mut(),
        recent: &mut cont.recent,
        generated: &mut cont.generated,
        stats: &mut cont.stats,
    };
    let (out, next_tok, next_pos) =
        run_spec_loop_auto(pair, idx, state, None, on_batch, should_yield).unwrap();
    (cont.cur_tok, cont.cur_pos) = (next_tok, next_pos);
    out
}

#[test]
fn unified_loop_preserves_stochastic_sampler_rng_continuity_across_yield_and_resume() {
    let (vocab, prompt, first_tok, max_gen) = (128, [2, 5, 9, 14], 7, 16);
    let sampling = SamplingParams {
        temperature: 0.9,
        top_p: 0.95,
        top_k: 16,
        repetition_penalty: 1.15,
        penalty_window: 32,
        seed: 2026_1223,
        ..SamplingParams::greedy()
    };

    // Run 1: uninterrupted stochastic speculative run.
    let (mut full_pair, mut full) =
        init_mock_stochastic_spec(vocab, &prompt, first_tok, max_gen, &sampling);
    let mut full_lookup = PromptLookupIndex::new();
    let mut full_idx = SpecIndexes::prompt_lookup_only(&mut full_lookup, false);
    full_idx.begin(&prompt, &mut full.generated, first_tok);
    assert_eq!(
        drive_mock_cont(
            &mut full_pair,
            &mut full_idx,
            &mut full,
            max_gen,
            |_| true,
            || false,
        ),
        SpecLoopOutcome::Finished
    );

    // Run 2: yield after 2 committed rounds, then resume from the saved `SpecContinuation`.
    let (mut split_pair, mut cont) =
        init_mock_stochastic_spec(vocab, &prompt, first_tok, max_gen, &sampling);
    let mut split_lookup = PromptLookupIndex::new();
    let mut split_idx = SpecIndexes::prompt_lookup_only(&mut split_lookup, false);
    split_idx.begin(&prompt, &mut cont.generated, first_tok);
    let rounds_before_yield = std::cell::Cell::new(0usize);
    let out1 = drive_mock_cont(
        &mut split_pair,
        &mut split_idx,
        &mut cont,
        max_gen,
        |_| {
            rounds_before_yield.set(rounds_before_yield.get() + 1);
            true
        },
        || rounds_before_yield.get() >= 2,
    );
    assert_eq!(out1, SpecLoopOutcome::Yielded);
    assert_eq!(split_pair.drafter.yield_count, 1);
    assert_eq!(split_pair.target.yield_positions, vec![cont.cur_pos]);

    let outcome2 = drive_mock_cont(
        &mut split_pair,
        &mut split_idx,
        &mut cont,
        max_gen,
        |_| true,
        || false,
    );
    assert_eq!(outcome2, SpecLoopOutcome::Finished);
    assert_eq!(cont.generated, full.generated);
    assert_eq!(cont.recent, full.recent);

    // Verify post-loop RNG cursors remain identical on an extra stochastic sample.
    let mut probe_a = full_pair.target.logits_for(cont.cur_tok, cont.cur_pos);
    let mut probe_b = probe_a.clone();
    let draw_a = full
        .sampler
        .as_mut()
        .unwrap()
        .sample(&mut probe_a, &full.recent);
    let draw_b = cont
        .sampler
        .as_mut()
        .unwrap()
        .sample(&mut probe_b, &cont.recent);
    assert_eq!(draw_a, draw_b);
}

#[test]
fn unified_loop_rolls_back_rejected_drafts_on_zero_and_partial_acceptance() {
    let prompt = [1, 2, 3];
    let (generated, _, stats, target) = run_greedy_spec_pair(
        &prompt,
        10,
        6,
        StopTokens::new(-1, &[]),
        MockDraftMode::Scripted(&[121, 122, 123, 124]),
    );
    assert_eq!(stats.total_draft_accepted, 0);
    // 5 rounds with clamped `k = [4, 4, 3, 2, 1]`, each emitting 1 correction token and
    // rolling back all `k` rejected draft positions.
    let emitted_and_rolled_back: Vec<_> = target
        .rollback_events
        .iter()
        .map(|&(_pos_before, emitted, rolled_back)| (emitted, rolled_back))
        .collect();
    assert_eq!(
        emitted_and_rolled_back,
        vec![(1, 4), (1, 4), (1, 3), (1, 2), (1, 1)]
    );
    assert_eq!(target.kv_tokens.len(), prompt.len() + generated.len() - 1);
}

fn normalized_probs_from_logits(logits: &[f32], temp: f32) -> Vec<f64> {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits
        .iter()
        .map(|&v| (f64::from(v - max_l) / f64::from(temp)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    weights.into_iter().map(|w| w / sum).collect()
}

fn sample_coupled_marginal_and_accept(
    mode: CoupledSamplingMode,
    target_logits: &[f32],
    draft_logits: &[f32],
    temp: f32,
    trials: usize,
) -> (Vec<f64>, f64) {
    let ids: Vec<i32> = (0..target_logits.len() as i32).collect();
    let params = SamplingParams {
        temperature: temp,
        top_p: 1.0,
        top_k: 0,
        seed: 0x5EED_C0DE_1234_5678,
        penalty_window: 0,
        ..SamplingParams::greedy()
    };
    let mut sampler = CoupledSampler::new(params, mode, &[]);
    let mut counts = vec![0usize; target_logits.len()];
    let mut accepted = 0usize;
    for pos in 0..trials {
        let mark = sampler.history_mark();
        let (draft_tok, draft_dist) = sampler.draft_from_topk(pos, draft_logits, &ids);
        sampler.rollback_history(mark);
        let res = sampler.verify_from_topk(pos, target_logits, &ids, draft_tok, &draft_dist);
        counts[res.token as usize] += 1;
        accepted += usize::from(res.accepted);
    }
    let freqs = counts
        .into_iter()
        .map(|c| (c as f64) / (trials as f64))
        .collect();
    (freqs, (accepted as f64) / (trials as f64))
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

#[test]
fn coupled_sampling_preserves_exact_target_marginal_and_boosts_acceptance() {
    let target_logits = [2.4f32, 1.9, 1.5, 1.1, 0.7, 0.3, -0.2, -0.8];
    let shifted_draft = [2.1f32, 2.0, 1.6, 1.0, 0.8, 0.4, 0.0, -0.5];
    let temp = 1.25f32;
    let exact_p = normalized_probs_from_logits(&target_logits, temp);
    let draft_q = normalized_probs_from_logits(&shifted_draft, temp);
    let independent_accept: f64 = exact_p.iter().zip(&draft_q).map(|(p, q)| p * q).sum();
    let overlap_min: f64 = exact_p.iter().zip(&draft_q).map(|(p, q)| p.min(*q)).sum();

    // 1. Exact marginal equivalence & high acceptance when q != p (both GumbelMax & PhiloxLeviathan).
    let (gm_freqs, gm_acc) = sample_coupled_marginal_and_accept(
        CoupledSamplingMode::GumbelMax,
        &target_logits,
        &shifted_draft,
        temp,
        12_000,
    );
    let (pl_freqs, pl_acc) = sample_coupled_marginal_and_accept(
        CoupledSamplingMode::PhiloxLeviathan,
        &target_logits,
        &shifted_draft,
        temp,
        12_000,
    );
    assert!(
        max_abs_diff(&gm_freqs, &exact_p) < 0.015,
        "GumbelMax marginal drift too large: {gm_freqs:?} vs {exact_p:?}"
    );
    assert!(
        max_abs_diff(&pl_freqs, &exact_p) < 0.015,
        "PhiloxLeviathan marginal drift too large: {pl_freqs:?} vs {exact_p:?}"
    );
    assert!(
        gm_acc > independent_accept * 3.0 && gm_acc > 0.75,
        "GumbelMax acceptance {gm_acc:.3} must dominate independent {independent_accept:.3}"
    );
    assert!(
        (pl_acc - overlap_min).abs() < 0.02,
        "PhiloxLeviathan acceptance {pl_acc:.3} must match maximal coupling {overlap_min:.3}"
    );

    // 2. When q == p on a flat high-temperature distribution, coupled acceptance is 100%.
    let flat_logits = [1.0f32; 8];
    let (_, gm_same) = sample_coupled_marginal_and_accept(
        CoupledSamplingMode::GumbelMax,
        &flat_logits,
        &flat_logits,
        1.5,
        512,
    );
    let (_, pl_same) = sample_coupled_marginal_and_accept(
        CoupledSamplingMode::PhiloxLeviathan,
        &flat_logits,
        &flat_logits,
        1.5,
        512,
    );
    assert!((gm_same - 1.0).abs() < 1e-12);
    assert!((pl_same - 1.0).abs() < 1e-12);
}

struct CoupledMockDrafter {
    vocab_size: usize,
    k: usize,
    logit_bias: f32,
}

impl SpecDrafter for CoupledMockDrafter {
    fn draft(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
        target_max_ctx: usize,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let max_rem = ctx
            .rem_gen
            .min(7.min(target_max_ctx.saturating_sub(ctx.cur_pos + 1)));
        if max_rem < 1 {
            return Ok(None);
        }
        let actual_k = self.k.min(max_rem);
        ctx.batch[0] = ctx.cur_tok;
        let Some(coupled) = ctx.coupled.as_deref_mut() else {
            return Ok(None);
        };
        let target_probe = MockTarget::new(self.vocab_size, target_max_ctx, &[]);
        let mut prev = ctx.cur_tok;
        let mut vals = [0.0f32; LM_VERIFY_TOPK];
        let mut ids = [0i32; LM_VERIFY_TOPK];
        for s in 0..actual_k {
            target_probe.fill_topk_row(prev, ctx.cur_pos + s, &mut vals, &mut ids);
            // Perturb top-1 slightly so draft != target while sharing the same penalty ring.
            vals[0] -= self.logit_bias;
            let (tok, dist) = coupled.draft_from_topk(ctx.cur_pos + s, &vals, &ids);
            ctx.batch[s + 1] = tok;
            ctx.ddists[s] = dist;
            prev = tok;
        }
        Ok(Some(DraftedBurst {
            k: actual_k,
            planned_k: actual_k,
            used_lookup: false,
        }))
    }
}

fn run_coupled_target_only_baseline(
    vocab: usize,
    prompt: &[i32],
    first_tok: i32,
    max_gen: usize,
    sampling: &SamplingParams,
) -> Vec<i32> {
    let mut target = MockTarget::new(vocab, 128, prompt);
    let mut coupled = CoupledSampler::new(sampling.clone(), CoupledSamplingMode::GumbelMax, prompt);
    coupled.push_history(first_tok);
    let mut seq = vec![first_tok];
    let (mut cur_tok, mut cur_pos) = (first_tok, prompt.len());
    while seq.len() < max_gen {
        let (_, logits) = target.decode_one(cur_tok, cur_pos, true).unwrap();
        let next = coupled.sample_full_logits(cur_pos, &mut logits.unwrap());
        seq.push(next);
        (cur_tok, cur_pos) = (next, cur_pos + 1);
    }
    seq
}

#[test]
fn coupled_gumbel_max_spec_loop_matches_target_only_trajectory_with_penalties() {
    let (vocab, prompt, first_tok, max_gen) = (64, [3, 7, 11, 15, 7, 3], 19, 28);
    let sampling = SamplingParams {
        temperature: 1.1,
        top_p: 0.92,
        top_k: 16,
        repetition_penalty: 1.25,
        presence_penalty: 0.15,
        frequency_penalty: 0.10,
        penalty_window: 16,
        seed: 2026_2423,
        ..SamplingParams::greedy()
    };
    let expected = run_coupled_target_only_baseline(vocab, &prompt, first_tok, max_gen, &sampling);

    let mut pair = SpecPair::new(
        MockTarget::new(vocab, 128, &prompt),
        CoupledMockDrafter {
            vocab_size: vocab,
            k: 4,
            logit_bias: 0.45,
        },
    );
    let mut coupled = CoupledSampler::new(sampling, CoupledSamplingMode::GumbelMax, &prompt);
    coupled.push_history(first_tok);
    let mut lookup = PromptLookupIndex::new();
    let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
    let (mut generated, mut recent, mut stats) =
        (Vec::new(), Vec::new(), SpeculativeStats::default());
    idx.begin(&prompt, &mut generated, first_tok);
    let state = SpecLoopState {
        cur_tok: first_tok,
        cur_pos: prompt.len(),
        max_gen,
        stops: StopTokens::new(-1, &[]),
        sampler: None,
        recent: &mut recent,
        generated: &mut generated,
        stats: &mut stats,
    };
    let (outcome, _, _) = run_spec_loop_auto(
        &mut pair,
        &mut idx,
        state,
        Some(&mut coupled),
        |_| true,
        || false,
    )
    .unwrap();
    assert_eq!(outcome, SpecLoopOutcome::Finished);
    assert_eq!(generated, expected);
    assert!(
        stats.total_draft_accepted > stats.total_draft_proposed / 2,
        "coupled acceptance should exceed 50% (got {}/{})",
        stats.total_draft_accepted,
        stats.total_draft_proposed
    );
    assert_eq!(
        pair.target.kv_tokens.len(),
        prompt.len() + expected.len() - 1
    );
}

struct GatedMockSession {
    target: MockTarget,
    adaptive: AdaptiveKController,
    policy: RoundPolicy,
    draft_rounds: usize,
    ordinary_steps: usize,
}

impl SpecSession for GatedMockSession {
    fn max_ctx(&self) -> usize {
        self.target.max_ctx()
    }
    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let Some(k) = self.policy.plan_max_k(ctx.rem_gen.min(4)) else {
            return Ok(None);
        };
        self.draft_rounds += 1;
        ctx.batch[0] = ctx.cur_tok;
        for s in 0..k {
            // Deliberately wrong token so acceptance stays 0% and trips the runtime gate.
            ctx.batch[s + 1] = 120;
        }
        Ok(Some(DraftedBurst {
            k,
            planned_k: k,
            used_lookup: false,
        }))
    }
    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.target
            .verify_batch_topk(batch, pos, greedy, vvals, vids)
    }
    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        self.target
            .commit_or_rollback(commit.pos_before, commit.emitted_tokens.len(), commit.k)?;
        Ok(CommitAccounting::Split {
            draft_ms: 8.0,
            verify_ms: 14.0,
        })
    }
    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        sampler: Option<&mut TokenSampler>,
        recent: &[i32],
    ) -> Result<i32, EngineError> {
        decode_target_only(sampler, recent, |wl| {
            self.target.decode_one(cur_tok, pos, wl)
        })
    }
    fn on_spec_round_complete(&mut self, report: &RoundReport, stats: &mut SpeculativeStats) {
        self.policy.observe(&mut self.adaptive, stats, report);
    }
    fn on_target_only_step(
        &mut self,
        _step_ms: f64,
        _emitted_tok: i32,
        _pos_after: usize,
        _stats: &mut SpeculativeStats,
    ) {
        self.ordinary_steps += 1;
        self.policy.observe_ordinary_step(10.0);
    }
}

#[test]
fn round_policy_runtime_gate_circuit_breaks_zero_accept_spec_loop_to_ordinary_decode() {
    let prompt = [3, 11, 19, 27];
    let expected = greedy_baseline_tokens(&prompt, 42, 16);
    let gate = SpecRuntimeGate::new(SpecRuntimeGateConfig {
        max_k: 4,
        min_k: 1,
        baseline_itl_ms: Some(10.0),
        consec_zero_trip: 3,
        cooldown_steps: 0,
        ..SpecRuntimeGateConfig::default()
    });
    let mut session = GatedMockSession {
        target: MockTarget::new(128, 64, &prompt),
        adaptive: AdaptiveKController::new(crate::policy::AdaptiveKConfig::for_draft_k(
            AdaptiveKMode::Calibrated,
            4,
            8,
        )),
        policy: RoundPolicy::with_gate(0.0, gate),
        draft_rounds: 0,
        ordinary_steps: 0,
    };
    let mut lookup = PromptLookupIndex::new();
    let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
    let (mut generated, mut recent, mut stats) =
        (Vec::new(), Vec::new(), SpeculativeStats::default());
    idx.begin(&prompt, &mut generated, 42);
    let state = SpecLoopState {
        cur_tok: 42,
        cur_pos: prompt.len(),
        max_gen: expected.len(),
        stops: StopTokens::new(-1, &[]),
        sampler: None,
        recent: &mut recent,
        generated: &mut generated,
        stats: &mut stats,
    };
    let (out, _, _) =
        run_spec_loop_auto(&mut session, &mut idx, state, None, |_| true, || false).unwrap();
    assert_eq!(out, SpecLoopOutcome::Finished);
    assert_eq!(generated, expected);
    assert_eq!(session.draft_rounds, 3);
    assert_eq!(session.ordinary_steps, expected.len() - 1 - 3);
    assert_eq!(
        session.policy.gate().unwrap().state(),
        crate::policy::SpecGateState::Disabled
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FreezeFault {
    None,
    FailDraft,
    FailVerify,
    FailCommit,
    FallbackTargetOnly,
}

struct FreezeAuditSession {
    target: MockTarget,
    ws: crate::kv::dc_box::StaggeredL4WorkingSet,
    fault: FreezeFault,
    draft_depths: Vec<u32>,
    verify_depths: Vec<u32>,
    commit_depths: Vec<u32>,
    target_only_depths: Vec<u32>,
    blocked_refresh_checks: usize,
}

impl FreezeAuditSession {
    fn new(prompt: &[i32], fault: FreezeFault) -> Self {
        Self {
            target: MockTarget::new(128, 64, prompt),
            ws: crate::kv::dc_box::StaggeredL4WorkingSet::new(
                2,
                crate::kv::dc_box::L4WorkingSetConfig::default(),
            )
            .unwrap(),
            fault,
            draft_depths: Vec::new(),
            verify_depths: Vec::new(),
            commit_depths: Vec::new(),
            target_only_depths: Vec::new(),
            blocked_refresh_checks: 0,
        }
    }
}

impl SpecSession for FreezeAuditSession {
    fn max_ctx(&self) -> usize {
        self.target.max_ctx()
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        self.ws.set_working_set_frozen(frozen);
    }

    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        self.draft_depths.push(self.ws.working_set_freeze_depth());
        if !self.ws.should_refresh(0, 0) && self.ws.begin_stage_refresh(0, vec![2, 3]).is_err() {
            self.blocked_refresh_checks += 1;
        }
        match self.fault {
            FreezeFault::FailDraft => {
                return Err(EngineError::Runtime("injected draft err".into()))
            }
            FreezeFault::FallbackTargetOnly => return Ok(None),
            _ => {}
        }
        let k = 2.min(ctx.rem_gen);
        ctx.batch[0] = ctx.cur_tok;
        ctx.batch[1] = 7;
        if k > 1 {
            ctx.batch[2] = 9;
        }
        Ok(Some(DraftedBurst {
            k,
            planned_k: k,
            used_lookup: false,
        }))
    }

    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        // Simulate re-entrant verify freeze nesting (like `VerifyWorkspace::acquire_working_set_freeze`).
        self.ws.set_working_set_frozen(true);
        self.verify_depths.push(self.ws.working_set_freeze_depth());
        if self.fault == FreezeFault::FailVerify {
            self.ws.set_working_set_frozen(false);
            return Err(EngineError::Runtime("injected verify err".into()));
        }
        self.target
            .verify_batch_topk(batch, pos, greedy, vvals, vids)
    }

    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        self.commit_depths.push(self.ws.working_set_freeze_depth());
        let res = if self.fault == FreezeFault::FailCommit {
            Err(EngineError::Runtime("injected commit err".into()))
        } else {
            self.target
                .commit_or_rollback(commit.pos_before, commit.emitted_tokens.len(), commit.k)
        };
        self.ws.set_working_set_frozen(false);
        res?;
        Ok(CommitAccounting::VerifyAll)
    }

    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        sampler: Option<&mut TokenSampler>,
        recent: &[i32],
    ) -> Result<i32, EngineError> {
        self.target_only_depths
            .push(self.ws.working_set_freeze_depth());
        decode_target_only(sampler, recent, |wl| {
            self.target.decode_one(cur_tok, pos, wl)
        })
    }
}

fn run_freeze_audit_case(
    prompt: &[i32],
    max_gen: usize,
    fault: FreezeFault,
) -> (
    FreezeAuditSession,
    Result<SpecLoopOutcome, EngineError>,
    Vec<i32>,
) {
    let mut session = FreezeAuditSession::new(prompt, fault);
    let mut lookup = PromptLookupIndex::new();
    let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
    let (mut generated, mut recent, mut stats) =
        (Vec::new(), Vec::new(), SpeculativeStats::default());
    idx.begin(prompt, &mut generated, 42);
    let state = SpecLoopState {
        cur_tok: 42,
        cur_pos: prompt.len(),
        max_gen,
        stops: StopTokens::new(-1, &[]),
        sampler: None,
        recent: &mut recent,
        generated: &mut generated,
        stats: &mut stats,
    };
    let res = run_spec_loop_auto(&mut session, &mut idx, state, None, |_| true, || false)
        .map(|(out, _, _)| out);
    (session, res, generated)
}

#[test]
fn l4_working_set_freeze_guard_spans_full_spec_round_nesting_fallback_and_errors() {
    let prompt = [3, 11, 19, 27];
    let expected = greedy_baseline_tokens(&prompt, 42, 6);

    // 1. Happy path: frozen (depth 1) at draft, nested (depth 2) across verify & commit, depth 0 after.
    let (ok_sess, ok_res, ok_gen) =
        run_freeze_audit_case(&prompt, expected.len(), FreezeFault::None);
    assert_eq!(ok_res.unwrap(), SpecLoopOutcome::Finished);
    assert_eq!(ok_gen, expected);
    assert_ne!(ok_sess.draft_depths, Vec::<u32>::new());
    assert!(ok_sess.draft_depths.iter().all(|&d| d == 1));
    assert!(ok_sess.verify_depths.iter().all(|&d| d == 2));
    assert!(ok_sess.commit_depths.iter().all(|&d| d == 2));
    assert_eq!(ok_sess.blocked_refresh_checks, ok_sess.draft_depths.len());
    assert_eq!(ok_sess.ws.working_set_freeze_depth(), 0);
    assert!(ok_sess.ws.should_refresh(0, 0));

    // 2. Target-only M=1 fallback unfreezes before `decode_target_only_step`.
    let (fb_sess, fb_res, fb_gen) =
        run_freeze_audit_case(&prompt, expected.len(), FreezeFault::FallbackTargetOnly);
    assert_eq!(fb_res.unwrap(), SpecLoopOutcome::Finished);
    assert_eq!(fb_gen, expected);
    assert!(fb_sess.draft_depths.iter().all(|&d| d == 1));
    assert!(fb_sess.target_only_depths.iter().all(|&d| d == 0));
    assert_eq!(fb_sess.ws.working_set_freeze_depth(), 0);

    // 3. Error returns from draft, verify, and commit MUST all unwind freeze depth cleanly to 0.
    let (err_draft, r1, _) = run_freeze_audit_case(&prompt, 6, FreezeFault::FailDraft);
    assert!(r1.is_err());
    assert_eq!(err_draft.ws.working_set_freeze_depth(), 0);

    let (err_verify, r2, _) = run_freeze_audit_case(&prompt, 6, FreezeFault::FailVerify);
    assert!(r2.is_err());
    assert_eq!(err_verify.ws.working_set_freeze_depth(), 0);

    let (err_commit, r3, _) = run_freeze_audit_case(&prompt, 6, FreezeFault::FailCommit);
    assert!(r3.is_err());
    assert_eq!(err_commit.ws.working_set_freeze_depth(), 0);
}

struct MockDraftBackend<'a> {
    target: MockTarget,
    ctrl: ExternalDraftControl<'a>,
    first_tok: i32,
    before_calls: usize,
    after_calls: usize,
    complete_early: Option<bool>,
}

impl SpecSession for MockDraftBackend<'_> {
    fn max_ctx(&self) -> usize {
        self.target.max_ctx()
    }
    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let max_k = 3.min(self.target.max_ctx().saturating_sub(ctx.cur_pos + 1));
        let (k, _) = match self.ctrl.plan_or_lookup(ctx, max_k, false) {
            None => return Ok(None),
            Some(Ok(hit)) => return Ok(Some(hit)),
            Some(Err(plan)) => plan,
        };
        let mut prev = ctx.cur_tok;
        for step in 0..k {
            let (mut vals, mut ids) = ([0.0f32; LM_VERIFY_TOPK], [0i32; LM_VERIFY_TOPK]);
            self.target
                .fill_topk_row(prev, ctx.cur_pos + step, &mut vals, &mut ids);
            let (tok, _) = self.ctrl.sample_topk_step(ctx, step, &vals, &ids);
            ctx.batch[step + 1] = tok;
            prev = tok;
        }
        Ok(Some(DraftedBurst {
            k,
            planned_k: k,
            used_lookup: false,
        }))
    }
    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.target
            .verify_batch_topk(batch, pos, greedy, vvals, vids)
    }
    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        self.target
            .commit_or_rollback(commit.pos_before, commit.emitted_tokens.len(), commit.k)?;
        Ok(CommitAccounting::VerifyAll)
    }
    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        sampler: Option<&mut TokenSampler>,
        recent: &[i32],
    ) -> Result<i32, EngineError> {
        decode_target_only(sampler, recent, |w| self.target.decode_one(cur_tok, pos, w))
    }
    fn on_spec_round_complete(&mut self, report: &RoundReport, stats: &mut SpeculativeStats) {
        self.ctrl.observe_round(report, stats);
    }
    fn on_target_only_step(&mut self, ms: f64, _: i32, _: usize, _: &mut SpeculativeStats) {
        self.ctrl.observe_ordinary(ms);
    }
}

impl DraftBackend for MockDraftBackend<'_> {
    fn prefill(
        &mut self,
        _req: &DraftRunReq<'_>,
        _max_gen: usize,
        _coupled: Option<&mut CoupledSampler>,
        _sampler: Option<&mut TokenSampler>,
        _recent: &mut Vec<i32>,
    ) -> Result<DraftPrefillOutcome, EngineError> {
        Ok(DraftPrefillOutcome {
            cur_tok: self.first_tok,
            cache_tier: 1,
            cached_tokens: 2,
            restore_ms: 0.25,
            prefill_ms: 1.5,
        })
    }
    fn before_decode_loop(&mut self, _req: &DraftRunReq<'_>) -> Result<(), EngineError> {
        self.before_calls += 1;
        Ok(())
    }
    fn after_decode_loop(&mut self) -> Result<(), EngineError> {
        self.after_calls += 1;
        Ok(())
    }
    fn on_complete(
        &mut self,
        _req: &DraftRunReq<'_>,
        _gen: &[i32],
        stats: &mut SpeculativeStats,
        early: bool,
    ) {
        self.complete_early = Some(early);
        self.ctrl.finish_stats(stats, early);
    }
}

fn yielded_cursor(outcome: CustomSpecRunOutcome) -> Option<(i32, usize)> {
    match outcome {
        CustomSpecRunOutcome::Yielded(c) => Some((c.cur_tok, c.cur_pos)),
        CustomSpecRunOutcome::Finished(_) => None,
    }
}

#[test]
fn draft_backend_orchestrates_early_exit_yield_and_completion_hooks() {
    let prompt = [3, 11, 19, 27];
    let expected = greedy_baseline_tokens(&prompt, 42, 8);
    let plan = PromptCachePlan::default();
    let cfg = SpecDecodeConfig {
        draft_k: 3,
        adaptive_k: AdaptiveKMode::Off,
        ..SpecDecodeConfig::default()
    };
    let req = DraftRunReq {
        prompt_ids: &prompt,
        cache_plan: &plan,
        stops: StopTokens::new(-1, &[]),
        sampling: &SamplingParams::greedy(),
    };

    // 1. Early exit on `max_gen == 1` skips decode loop and invokes `on_complete(early = true)`.
    let mut ak1 = AdaptiveKController::new(AdaptiveKConfig::for_draft_k(cfg.adaptive_k, 3, 4));
    let mut b1 = MockDraftBackend {
        target: MockTarget::new(128, 64, &prompt),
        ctrl: ExternalDraftControl::new(&mut ak1, &cfg, 3, 0),
        first_tok: 42,
        before_calls: 0,
        after_calls: 0,
        complete_early: None,
    };
    let out1 = run_draft_backend(&mut b1, &mut SpecIndexes::disabled(), &req, 1, &mut |_| {
        true
    })
    .unwrap();
    assert_eq!(out1.generated, vec![42]);
    assert_eq!((out1.cache_tier, out1.cached_tokens), (1, 2));
    assert_eq!(
        (b1.before_calls, b1.after_calls, b1.complete_early),
        (0, 0, Some(true))
    );

    // 2. Yield on first loop check returns `Yielded` continuation without calling `on_complete`.
    let mut ak2 = AdaptiveKController::new(AdaptiveKConfig::for_draft_k(cfg.adaptive_k, 3, 4));
    let mut b2 = MockDraftBackend {
        target: MockTarget::new(128, 64, &prompt),
        ctrl: ExternalDraftControl::new(&mut ak2, &cfg, 3, 0),
        first_tok: 42,
        before_calls: 0,
        after_calls: 0,
        complete_early: None,
    };
    let res2 = run_draft_backend_interruptible(
        &mut b2,
        &mut SpecIndexes::disabled(),
        &req,
        expected.len(),
        &mut |_| true,
        &mut || true,
    )
    .unwrap();
    assert_eq!(yielded_cursor(res2), Some((42, prompt.len())));
    assert_eq!(
        (b2.before_calls, b2.after_calls, b2.complete_early),
        (1, 1, None)
    );

    // 3. Full run matches greedy baseline and populates adaptive `k_choice_counts`.
    let mut ak3 = AdaptiveKController::new(AdaptiveKConfig::for_draft_k(cfg.adaptive_k, 3, 4));
    let mut b3 = MockDraftBackend {
        target: MockTarget::new(128, 64, &prompt),
        ctrl: ExternalDraftControl::new(&mut ak3, &cfg, 3, 0),
        first_tok: 42,
        before_calls: 0,
        after_calls: 0,
        complete_early: None,
    };
    let out3 = run_draft_backend(
        &mut b3,
        &mut SpecIndexes::disabled(),
        &req,
        expected.len(),
        &mut |_| true,
    )
    .unwrap();
    assert_eq!(out3.generated, expected);
    assert!(out3.stats.k_choice_counts[3] > 0);
    assert_eq!(
        (b3.before_calls, b3.after_calls, b3.complete_early),
        (1, 1, Some(false))
    );
}
