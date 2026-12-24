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
fn greedy_verify_and_round_stats_match_expected_semantics() {
    assert_eq!(count_greedy_accepted(&[10, 20, 30], &[10, 20, 99]), 2);
    assert_eq!(count_greedy_accepted(&[10, 20], &[10, 20]), 2);
    assert_eq!(count_greedy_accepted(&[10, 20], &[5, 20]), 0);

    let mut lookup = PromptLookupIndex::new();
    let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, true);
    let mut generated = Vec::new();
    idx.begin(&[1, 2, 3, 4], &mut generated, 5);
    assert_eq!(generated, vec![5]);

    let mut cur_pos = 4;
    let v = emit_greedy_verified(
        &mut idx,
        &[10, 20, 99, 100],
        2,
        &mut generated,
        &mut cur_pos,
        10,
        64,
        99.into(),
        5,
    );
    assert_eq!(v.accepted, 2);
    assert!(!v.all_accepted);
    assert!(v.hit_eos);
    assert_eq!(v.cur_tok, 99);
    assert_eq!(generated, vec![5, 10, 20, 99]);
    assert_eq!(cur_pos, 7);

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

    let mut dspark = vec![5];
    let mut pos = 4;
    let v = emit_greedy_verified(
        &mut idx,
        &[10, 20, 30, 40],
        3,
        &mut dspark,
        &mut pos,
        8,
        64,
        stops,
        5,
    );
    assert_eq!(dspark, [5, 10, 20]);
    assert_eq!((pos, v.accepted, v.hit_eos), (6, 2, true));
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

#[test]
fn unified_loop_matches_target_only_greedy_across_full_partial_and_zero_acceptance() {
    let vocab = 128;
    let prompt = [3, 11, 19, 27];
    let first_tok = 42;
    let max_gen = 24;

    // Baseline: pure target-only `M=1` decoding.
    let mut ref_target = MockTarget::new(vocab, 64, &prompt);
    let mut expected = vec![first_tok];
    let mut cur_tok = first_tok;
    let mut cur_pos = prompt.len();
    while expected.len() < max_gen {
        let (next, _) = ref_target.decode_one(cur_tok, cur_pos, false).unwrap();
        expected.push(next);
        cur_tok = next;
        cur_pos += 1;
    }

    // Compare against 0% acceptance, partial acceptance, and 100% acceptance drafters.
    for mode in [
        MockDraftMode::Constant { k: 4, tok: 120 },
        MockDraftMode::PartialMatch {
            k: 4,
            match_prefix: 2,
        },
        MockDraftMode::PartialMatch {
            k: 5,
            match_prefix: 5,
        },
    ] {
        let mut pair = SpecPair::new(
            MockTarget::new(vocab, 64, &prompt),
            MockDrafter::new(vocab, mode),
        );
        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
        let mut generated = Vec::new();
        idx.begin(&prompt, &mut generated, first_tok);
        let mut recent = Vec::new();
        let mut stats = SpeculativeStats::default();
        let mut streamed = vec![first_tok];

        let mut state = SpecLoopState {
            cur_tok: first_tok,
            cur_pos: prompt.len(),
            max_gen,
            stops: StopTokens::new(-1, &[]),
            sampler: None,
            recent: &mut recent,
            generated: &mut generated,
            stats: &mut stats,
        };
        let outcome = run_spec_loop(
            &mut pair,
            &mut idx,
            &mut state,
            None,
            |chunk| {
                streamed.extend_from_slice(chunk);
                true
            },
            || false,
        )
        .unwrap();

        assert_eq!(outcome, SpecLoopOutcome::Finished);
        assert_eq!(generated, expected);
        assert_eq!(streamed, expected);
        // Committed KV must contain exact `prompt + generated[..max_gen-1]` (all processed inputs).
        assert_eq!(pair.target.kv_tokens.len(), prompt.len() + max_gen - 1);
        assert_eq!(&pair.target.kv_tokens[..prompt.len()], &prompt);
        assert_eq!(
            &pair.target.kv_tokens[prompt.len()..],
            &expected[..max_gen - 1]
        );
    }
}

#[test]
fn unified_loop_truncates_on_primary_and_secondary_stops_and_rolls_back_kv() {
    let vocab = 128;
    let prompt = [3, 11, 19, 27];
    let first_tok = 42;

    // Discover the exact greedy sequence first so we can place primary & secondary stops.
    let mut probe_target = MockTarget::new(vocab, 64, &prompt);
    let mut seq = vec![first_tok];
    let mut tok = first_tok;
    for step in 0..10 {
        let (next, _) = probe_target
            .decode_one(tok, prompt.len() + step, false)
            .unwrap();
        seq.push(next);
        tok = next;
    }
    let stop_at_idx_3 = seq[3]; // mid-burst (3 emitted out of 5 verified -> 2 rolled back)
    let stop_at_idx_4 = seq[4]; // mid-burst (4 emitted out of 5 verified -> 1 rolled back)
    let stop_at_idx_5 = seq[5]; // bonus token (5 emitted out of 5 verified -> 0 rolled back)

    for (stops, expected_len, expect_rollback) in [
        (StopTokens::new(stop_at_idx_3, &[]), 4usize, true),
        (StopTokens::new(-1, &[stop_at_idx_4]), 5usize, true),
        (StopTokens::new(-1, &[stop_at_idx_5]), 6usize, false),
    ] {
        let mut pair = SpecPair::new(
            MockTarget::new(vocab, 64, &prompt),
            MockDrafter::new(
                vocab,
                MockDraftMode::PartialMatch {
                    k: 4,
                    match_prefix: 4,
                },
            ),
        );
        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
        let mut generated = Vec::new();
        idx.begin(&prompt, &mut generated, first_tok);
        let mut recent = Vec::new();
        let mut stats = SpeculativeStats::default();
        let mut streamed = vec![first_tok];

        let mut state = SpecLoopState {
            cur_tok: first_tok,
            cur_pos: prompt.len(),
            max_gen: 16,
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
            None,
            |chunk| {
                streamed.extend_from_slice(chunk);
                true
            },
            || false,
        )
        .unwrap();

        assert_eq!(outcome, SpecLoopOutcome::Finished);
        assert_eq!(generated, &seq[..expected_len]);
        assert_eq!(streamed, &seq[..expected_len]);
        // Target KV must roll back all unemitted positions past the stop token.
        assert_eq!(pair.target.kv_tokens.len(), prompt.len() + expected_len - 1);
        assert_eq!(
            !pair.target.rollback_events.is_empty(),
            expect_rollback,
            "expected rollback={expect_rollback} for stop at len={expected_len}"
        );
    }
}

#[test]
fn unified_loop_preserves_stochastic_sampler_rng_continuity_across_yield_and_resume() {
    let vocab = 128;
    let prompt = [2, 5, 9, 14];
    let first_tok = 7;
    let max_gen = 16;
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
    let mut full_pair = SpecPair::new(
        MockTarget::new(vocab, 64, &prompt),
        MockDrafter::new(
            vocab,
            MockDraftMode::PartialMatch {
                k: 3,
                match_prefix: 2,
            },
        ),
    );
    let mut full_lookup = PromptLookupIndex::new();
    let mut full_idx = SpecIndexes::prompt_lookup_only(&mut full_lookup, false);
    let mut full_gen = Vec::new();
    full_idx.begin(&prompt, &mut full_gen, first_tok);
    let mut full_recent = initial_recent(&prompt, &sampling, max_gen);
    full_recent.push(first_tok);
    let mut full_sampler = new_sampler_from_params(&sampling);
    let mut full_stats = SpeculativeStats::default();
    let mut full_state = SpecLoopState {
        cur_tok: first_tok,
        cur_pos: prompt.len(),
        max_gen,
        stops: StopTokens::new(-1, &[]),
        sampler: full_sampler.as_mut(),
        recent: &mut full_recent,
        generated: &mut full_gen,
        stats: &mut full_stats,
    };
    assert_eq!(
        run_spec_loop(
            &mut full_pair,
            &mut full_idx,
            &mut full_state,
            None,
            |_| true,
            || false,
        )
        .unwrap(),
        SpecLoopOutcome::Finished
    );

    // Run 2: yield after 2 committed rounds into `SpecContinuation`, then resume with the
    // exact saved sampler RNG cursor and recent window.
    let mut split_pair = SpecPair::new(
        MockTarget::new(vocab, 64, &prompt),
        MockDrafter::new(
            vocab,
            MockDraftMode::PartialMatch {
                k: 3,
                match_prefix: 2,
            },
        ),
    );
    let mut split_lookup = PromptLookupIndex::new();
    let mut split_idx = SpecIndexes::prompt_lookup_only(&mut split_lookup, false);
    let mut split_gen = Vec::new();
    split_idx.begin(&prompt, &mut split_gen, first_tok);
    let mut split_recent = initial_recent(&prompt, &sampling, max_gen);
    split_recent.push(first_tok);
    let mut split_sampler = new_sampler_from_params(&sampling);
    let mut split_stats = SpeculativeStats::default();
    let rounds_before_yield = std::cell::Cell::new(0usize);

    let outcome = {
        let mut state = SpecLoopState {
            cur_tok: first_tok,
            cur_pos: prompt.len(),
            max_gen,
            stops: StopTokens::new(-1, &[]),
            sampler: split_sampler.as_mut(),
            recent: &mut split_recent,
            generated: &mut split_gen,
            stats: &mut split_stats,
        };
        let out = run_spec_loop(
            &mut split_pair,
            &mut split_idx,
            &mut state,
            None,
            |_| {
                rounds_before_yield.set(rounds_before_yield.get() + 1);
                true
            },
            || rounds_before_yield.get() >= 2,
        )
        .unwrap();
        (out, state.cur_tok, state.cur_pos)
    };
    assert_eq!(outcome.0, SpecLoopOutcome::Yielded);
    assert_eq!(split_pair.drafter.yield_count, 1);
    assert_eq!(split_pair.target.yield_positions, vec![outcome.2]);

    let mut cont = SpecContinuation {
        cur_tok: outcome.1,
        cur_pos: outcome.2,
        generated: split_gen,
        recent: split_recent,
        sampler: split_sampler,
        t_dec: Instant::now(),
        stats: split_stats,
        cache_tier: 0,
        cached_tokens: 0,
        restore_ms: 0.0,
    };

    // Resume from `SpecContinuation`.
    let mut resumed_state = SpecLoopState {
        cur_tok: cont.cur_tok,
        cur_pos: cont.cur_pos,
        max_gen,
        stops: StopTokens::new(-1, &[]),
        sampler: cont.sampler.as_mut(),
        recent: &mut cont.recent,
        generated: &mut cont.generated,
        stats: &mut cont.stats,
    };
    let outcome2 = run_spec_loop(
        &mut split_pair,
        &mut split_idx,
        &mut resumed_state,
        None,
        |_| true,
        || false,
    )
    .unwrap();
    assert_eq!(outcome2, SpecLoopOutcome::Finished);
    assert_eq!(cont.generated, full_gen);
    assert_eq!(cont.recent, full_recent);

    // Verify post-loop RNG cursors remain identical on an extra stochastic sample.
    let mut probe_a = full_pair.target.logits_for(cont.cur_tok, cont.cur_pos);
    let mut probe_b = probe_a.clone();
    let draw_a = full_sampler
        .as_mut()
        .unwrap()
        .sample(&mut probe_a, &full_recent);
    let draw_b = cont
        .sampler
        .as_mut()
        .unwrap()
        .sample(&mut probe_b, &cont.recent);
    assert_eq!(draw_a, draw_b);
}

#[test]
fn unified_loop_rolls_back_rejected_drafts_on_zero_and_partial_acceptance() {
    let vocab = 128;
    let prompt = [1, 2, 3];
    let first_tok = 10;
    let mut pair = SpecPair::new(
        MockTarget::new(vocab, 64, &prompt),
        MockDrafter::new(vocab, MockDraftMode::Scripted(&[121, 122, 123, 124])),
    );
    let mut lookup = PromptLookupIndex::new();
    let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
    let mut generated = Vec::new();
    idx.begin(&prompt, &mut generated, first_tok);
    let mut recent = Vec::new();
    let mut stats = SpeculativeStats::default();
    let mut state = SpecLoopState {
        cur_tok: first_tok,
        cur_pos: prompt.len(),
        max_gen: 6,
        stops: StopTokens::new(-1, &[]),
        sampler: None,
        recent: &mut recent,
        generated: &mut generated,
        stats: &mut stats,
    };
    let outcome = run_spec_loop(&mut pair, &mut idx, &mut state, None, |_| true, || false).unwrap();
    assert_eq!(outcome, SpecLoopOutcome::Finished);
    assert_eq!(stats.total_draft_accepted, 0);
    // 5 rounds with clamped `k = [4, 4, 3, 2, 1]`, each emitting 1 correction token and
    // rolling back all `k` rejected draft positions.
    let expected_rolled_back = [4usize, 4, 3, 2, 1];
    assert_eq!(
        pair.target.rollback_events.len(),
        expected_rolled_back.len()
    );
    for (&(_pos_before, emitted, rolled_back), &expected_rb) in pair
        .target
        .rollback_events
        .iter()
        .zip(expected_rolled_back.iter())
    {
        assert_eq!(emitted, 1);
        assert_eq!(rolled_back, expected_rb);
    }
    assert_eq!(
        pair.target.kv_tokens.len(),
        prompt.len() + generated.len() - 1
    );
}

#[test]
fn roofline_cost_gate_detects_negative_speedup_bypasses_and_recovers_on_probe() {
    // Pure single-round inequality `(t_draft + t_verify) / emitted < t_decode`.
    assert!(RooflineCostGate::is_round_profitable(2.0, 12.0, 3, 10.0)); // 4.67 < 10.0
    assert!(!RooflineCostGate::is_round_profitable(5.0, 15.0, 2, 10.0)); // 10.0 == 10.0
    assert!(!RooflineCostGate::is_round_profitable(5.0, 16.0, 2, 10.0)); // 10.5 > 10.0
    assert!(!RooflineCostGate::is_round_profitable(1.0, 1.0, 0, 10.0));
    assert!(!RooflineCostGate::is_round_profitable(1.0, 1.0, 2, 0.0));
    assert!(!RooflineCostGate::is_round_profitable(
        f64::NAN,
        1.0,
        2,
        10.0
    ));

    // Stateful EMA gate: engage bypass after 3 unprofitable rounds, stay bypassed for 2
    // target-only decode steps, probe on the 3rd, and recover when speedup returns.
    let mut gate = RooflineCostGate::new(RooflineGateConfig {
        baseline_decode_ms: 10.0,
        ema_alpha: 0.5,
        min_rounds: 3,
        bypass_margin: 1.0,
        probe_interval: 2,
    });
    assert!(gate.should_speculate());
    assert!(!gate.is_bypassed());

    // 3 slow / 0-accepted rounds: (4 + 12) / 1 = 16 ms/tok > 10 ms/tok.
    for _ in 0..3 {
        gate.observe_spec_round(4.0, 12.0, 1);
    }
    assert!(gate.is_bypassed());
    assert!(!gate.should_speculate());
    assert!(gate.estimated_speedup().unwrap() < 1.0);

    // 2 target-only decode steps reach probe_interval=2.
    gate.observe_decode_round(10.0);
    assert!(!gate.should_speculate());
    gate.observe_decode_round(10.0);
    assert!(gate.should_speculate());

    // Unprofitable probe keeps bypass active and resets bypass_steps.
    gate.observe_spec_round(4.0, 10.0, 1);
    assert!(gate.is_bypassed());
    assert!(!gate.should_speculate());

    // Advance 2 decode steps again, then run a profitable probe: (2 + 12) / 4 = 3.5 < 10.0.
    gate.observe_decode_round(10.0);
    gate.observe_decode_round(10.0);
    assert!(gate.should_speculate());
    gate.observe_spec_round(2.0, 12.0, 4);
    assert!(!gate.is_bypassed());
    assert!(gate.should_speculate());
    assert!(gate.estimated_speedup().unwrap() > 1.0);

    // Drive `run_spec_loop` with a pre-bypassed gate (probe_interval=0 -> target-only M=1).
    let mut bypassed = RooflineCostGate::new(RooflineGateConfig {
        baseline_decode_ms: 10.0,
        ema_alpha: 1.0,
        min_rounds: 1,
        bypass_margin: 1.0,
        probe_interval: 0,
    });
    bypassed.observe_spec_round(5.0, 15.0, 1);
    assert!(bypassed.is_bypassed());
    assert!(!bypassed.should_speculate());

    let prompt = [4, 5, 6];
    let mut pair = SpecPair::new(
        MockTarget::new(128, 64, &prompt),
        MockDrafter::new(128, MockDraftMode::Constant { k: 4, tok: 120 }),
    );
    let mut lookup = PromptLookupIndex::new();
    let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
    let mut generated = Vec::new();
    idx.begin(&prompt, &mut generated, 11);
    let mut recent = Vec::new();
    let mut stats = SpeculativeStats::default();
    let mut state = SpecLoopState {
        cur_tok: 11,
        cur_pos: prompt.len(),
        max_gen: 6,
        stops: StopTokens::new(-1, &[]),
        sampler: None,
        recent: &mut recent,
        generated: &mut generated,
        stats: &mut stats,
    };
    let outcome = run_spec_loop(
        &mut pair,
        &mut idx,
        &mut state,
        Some(&mut bypassed),
        |_| true,
        || false,
    )
    .unwrap();
    assert_eq!(outcome, SpecLoopOutcome::Finished);
    assert_eq!(pair.drafter.draft_calls, 0);
    assert_eq!(pair.target.verify_calls, 0);
    assert_eq!(pair.target.decode_one_calls, 5);
    assert_eq!(stats.k_choice_counts[0], 5);
}
