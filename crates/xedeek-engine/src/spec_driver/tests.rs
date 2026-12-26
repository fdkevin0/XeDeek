use super::*;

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
    let mut state = SpecLoopState {
        cur_tok: first_tok,
        cur_pos: prompt.len(),
        max_gen,
        stops,
        sampler: None,
        recent: &mut recent,
        generated: &mut generated,
        stats: &mut stats,
    };
    let outcome = run_spec_loop(
        &mut pair,
        &mut idx,
        &mut state,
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
    let mut state = SpecLoopState {
        cur_tok: cont.cur_tok,
        cur_pos: cont.cur_pos,
        max_gen,
        stops: StopTokens::new(-1, &[]),
        sampler: cont.sampler.as_mut(),
        recent: &mut cont.recent,
        generated: &mut cont.generated,
        stats: &mut cont.stats,
    };
    let out = run_spec_loop(pair, idx, &mut state, on_batch, should_yield).unwrap();
    (cont.cur_tok, cont.cur_pos) = (state.cur_tok, state.cur_pos);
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
