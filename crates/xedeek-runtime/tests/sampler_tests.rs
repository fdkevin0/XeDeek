//! Unit and `proptest` tests for `xedeek-runtime::sampler`, including NaN/Inf fuzzing and Leviathan parity.

use proptest::prelude::*;
use xedeek_runtime::sampler::{
    DraftDist, ResponseFormatMode, SamplingParams, SamplingParamsError, TokenSampler,
};

fn test_params(
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    seed: u64,
) -> SamplingParams {
    SamplingParams {
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        seed,
        ..SamplingParams::default()
    }
}

fn params_with(edit: impl FnOnce(&mut SamplingParams)) -> SamplingParams {
    let mut p = SamplingParams::default();
    edit(&mut p);
    p
}

fn sample_histogram(params: SamplingParams, base: &[f32], draws: usize) -> Vec<u32> {
    let mut sampler = TokenSampler::new(params);
    let mut counts = vec![0u32; base.len()];
    let mut buf = base.to_vec();
    for _ in 0..draws {
        buf.copy_from_slice(base);
        counts[sampler.sample(&mut buf, &[]) as usize] += 1;
    }
    counts
}

fn assert_samples_within(params: SamplingParams, base: &[f32], draws: usize, allowed: &[i32]) {
    let mut sampler = TokenSampler::new(params);
    let mut buf = base.to_vec();
    for _ in 0..draws {
        buf.copy_from_slice(base);
        let tok = sampler.sample(&mut buf, &[]);
        assert!(allowed.contains(&tok), "unexpected token {tok}");
    }
}

fn reference_truncated_probs(logits: &[f32], temp: f32, top_k: usize, top_p: f32) -> Vec<f64> {
    let n = logits.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    let k = if top_k > 0 && top_k < n { top_k } else { n };
    order.truncate(k);

    let (max_l, inv_t) = (f64::from(logits[order[0]]), 1.0 / f64::from(temp));
    let mut w: Vec<f64> = order
        .iter()
        .map(|&idx| ((f64::from(logits[idx]) - max_l) * inv_t).exp())
        .collect();
    let sum: f64 = w.iter().sum();
    for v in &mut w {
        *v /= sum;
    }

    let mut keep = k;
    if top_p < 1.0 - 1e-7 {
        let mut cum = 0.0;
        keep = w
            .iter()
            .enumerate()
            .find_map(|(i, &p)| {
                cum += p;
                (cum >= f64::from(top_p)).then_some(i + 1)
            })
            .unwrap_or(k);
        let renorm: f64 = w[..keep].iter().sum();
        for v in &mut w[..keep] {
            *v /= renorm;
        }
    }

    let mut probs = vec![0.0; n];
    for i in 0..keep {
        probs[order[i]] = w[i];
    }
    probs
}

fn leviathan_tvd(
    params: SamplingParams,
    target_logits: &[f32],
    draft_ids: &[i32],
    draft_vals: &[f32],
    draws: usize,
) -> f64 {
    let p_exact = reference_truncated_probs(
        target_logits,
        params.temperature,
        params.top_k,
        params.top_p,
    );
    let mut sampler = TokenSampler::new(params);
    let mut counts = vec![0u32; target_logits.len()];
    let target_ids: Vec<i32> = (0..target_logits.len() as i32).collect();
    for _ in 0..draws {
        let q_dist = sampler.build_draft_dist_from_topk(draft_vals, draft_ids, &[]);
        let draft_tok = sampler.sample_from_draft_dist(&q_dist);
        let res =
            sampler.verify_draft_from_topk(target_logits, &target_ids, draft_tok, &q_dist, &[]);
        counts[res.token as usize] += 1;
    }
    counts
        .iter()
        .enumerate()
        .map(|(t, &c)| 0.5 * (f64::from(c) / draws as f64 - p_exact[t]).abs())
        .sum()
}

fn assert_invalid(edit: impl FnOnce(&mut SamplingParams), expected: SamplingParamsError) {
    assert_eq!(params_with(edit).validate(), Err(expected));
}

#[test]
fn sampling_params_pure_greedy_predicates() {
    assert!(!SamplingParams::default().is_pure_greedy());

    let mut p = SamplingParams::greedy();
    assert!(p.is_pure_greedy());
    p.temperature = 1e-7;
    assert!(p.is_pure_greedy());
    p.presence_penalty = 0.2;
    assert!(!p.is_pure_greedy());
}

#[test]
fn greedy_argmax_and_penalties_break_loops() {
    let mut sampler = TokenSampler::new(SamplingParams::greedy());
    let mut logits = [-2.5f32, 1.2, 4.75, 4.75, -0.1];
    assert_eq!(sampler.sample(&mut logits, &[]), 2);

    let topk_ids = [0i32, 1, 2, 3, 4];
    let acc = sampler.verify_draft_from_topk(&logits, &topk_ids, 2, &DraftDist::point_mass(2), &[]);
    assert!(acc.accepted && acc.token == 2);
    let rej = sampler.verify_draft_from_topk(&logits, &topk_ids, 1, &DraftDist::point_mass(1), &[]);
    assert!(!rej.accepted && rej.token == 2);

    let mut ps = TokenSampler::new(SamplingParams {
        repetition_penalty: 2.0,
        presence_penalty: 0.5,
        frequency_penalty: 0.25,
        penalty_window: 4,
        ..SamplingParams::greedy()
    });
    let mut l = [3.0f32, 4.0, -3.0, 2.0];
    ps.apply_penalties(&mut l, &[0, 0, 1, 2, 1, 99]);
    assert!((l[0] - 3.0).abs() < 1e-6 && (l[1] - 1.0).abs() < 1e-6);
    assert!((l[2] - (-6.75)).abs() < 1e-6 && (l[3] - 2.0).abs() < 1e-6);
}

#[test]
fn top_k_and_top_p_truncation_bounds() {
    let counts = sample_histogram(
        test_params(1.0, 3, 1.0, 1.0, 42),
        &[1.0, 2.0, 4.8, 3.0, 4.0, 4.6, 0.5, 5.0, 4.5, -1.0],
        2000,
    );
    assert!(counts[7] > 0 && counts[2] > 0 && counts[5] > 0);
    assert_eq!(
        [counts[0], counts[1], counts[3], counts[4], counts[6], counts[8], counts[9]],
        [0; 7]
    );

    let p_counts = sample_histogram(
        test_params(1.0, 0, 0.75, 1.0, 123),
        &[0.50f32.ln(), 0.30f32.ln(), 0.15f32.ln(), 0.05f32.ln()],
        2000,
    );
    assert!(p_counts[0] > 0 && p_counts[1] > 0);
    assert_eq!((p_counts[2], p_counts[3]), (0, 0));
}

#[test]
fn leviathan_verify_matches_exact_target_distribution() {
    let tvd = leviathan_tvd(
        test_params(0.8, 6, 0.90, 1.0, 202_601),
        &[
            2.6, 2.2, 1.9, 1.4, 0.9, 0.5, -0.1, -0.6, -1.2, -2.0, -2.5, -3.0,
        ],
        &[2, 0, 5, 1, 3, 7, 4, 8],
        &[2.5, 1.8, 1.6, 1.1, 0.7, 0.2, -0.4, -1.0],
        20_000,
    );
    assert!(tvd < 0.02, "TVD too large: {tvd}");
}

#[test]
fn sample_from_topk_and_build_draft_dist_parity() {
    let (topk_ids, topk_vals, recent) =
        ([10i32, 20, 30, 40], [2.0f32, 1.5, 0.8, -0.5], [10i32, 30]);
    let params = test_params(0.8, 3, 0.90, 1.2, 998_877);
    let mut s_ref = TokenSampler::new(params.clone());
    let mut s_split = TokenSampler::new(params);
    let _discard = s_split.build_draft_dist_from_topk(&topk_vals, &topk_ids, &recent);
    let d_keep = s_split.build_draft_dist_from_topk(&topk_vals, &topk_ids, &recent);
    let tok_split = s_split.sample_from_draft_dist(&d_keep);
    let d_ref = s_ref.build_draft_dist_from_topk(&topk_vals, &topk_ids, &recent);
    let tok_ref = s_ref.sample_from_draft_dist(&d_ref);
    assert_eq!(
        (tok_split, d_keep.count, d_keep.ids[0]),
        (tok_ref, d_ref.count, d_ref.ids[0])
    );
    assert!((d_keep.probs[0] - d_ref.probs[0]).abs() < 1e-12);
}

#[test]
fn large_vocab_fast_top_p_prefix_preserves_exact_z_and_fallback() {
    let mut base = vec![0.0f32; 248_320];
    base[100_000] = (248_318.0f32 * 2.5).ln();
    base[200_000] = (248_318.0f32 * 1.5).ln();
    assert_samples_within(
        test_params(1.0, 0, 0.55, 1.0, 20_261_130),
        &base,
        32,
        &[100_000, 200_000],
    );
}

#[test]
fn nan_and_inf_logits_never_panic_or_win_over_finite() {
    let mut sampler = TokenSampler::new(test_params(0.7, 4, 0.9, 1.0, 77));
    let mut logits = [f32::NAN, -1.0, f32::NAN, 2.5, f32::NEG_INFINITY, 1.0];
    let tok = sampler.sample(&mut logits, &[]);
    assert!((0..6).contains(&tok) && tok != 0 && tok != 2);

    let mut greedy = TokenSampler::new(SamplingParams::greedy());
    assert_eq!(
        greedy.sample(&mut [f32::NAN, -10.0, f32::NAN, -5.0], &[]),
        3
    );
}

proptest! {
    #[test]
    fn prop_sampler_handles_nan_inf_subnormals_without_ub(
        logits in proptest::collection::vec(prop_oneof![
            Just(f32::NAN),
            Just(f32::INFINITY),
            Just(f32::NEG_INFINITY),
            Just(0.0f32),
            Just(-0.0f32),
            Just(f32::MIN_POSITIVE / 2.0),
            -100.0f32..100.0f32,
        ], 1..300),
        temp in prop_oneof![Just(0.0f32), 0.1f32..2.0f32],
        top_k in 0usize..32,
        top_p in 0.05f32..=1.0f32,
    ) {
        let mut s = TokenSampler::new(test_params(temp, top_k, top_p, 1.05, 12345));
        let mut l = logits.clone();
        let tok = s.sample(&mut l, &[0, 1, -1, 9999]);
        prop_assert!(tok >= 0 && (tok as usize) < logits.len());
    }
}

#[test]
fn sampling_params_validate_rejects_nan_and_out_of_range() {
    assert!(SamplingParams::default().validate().is_ok());
    assert!(SamplingParams::greedy().validate().is_ok());

    assert!(matches!(
        params_with(|p| p.temperature = f32::NAN).validate(),
        Err(SamplingParamsError::InvalidTemperature(_))
    ));
    assert_invalid(
        |p| p.temperature = -0.1,
        SamplingParamsError::InvalidTemperature(-0.1),
    );
    assert_invalid(|p| p.top_p = 0.0, SamplingParamsError::InvalidTopP(0.0));
    assert_invalid(|p| p.top_p = 1.01, SamplingParamsError::InvalidTopP(1.01));
    assert_invalid(
        |p| p.repetition_penalty = 0.0,
        SamplingParamsError::InvalidRepetitionPenalty(0.0),
    );
    assert_invalid(
        |p| p.presence_penalty = f32::INFINITY,
        SamplingParamsError::InvalidPresencePenalty(f32::INFINITY),
    );
    assert!(matches!(
        params_with(|p| p.frequency_penalty = f32::NAN).validate(),
        Err(SamplingParamsError::InvalidFrequencyPenalty(_))
    ));
    assert_invalid(
        |p| p.logprobs = Some(21),
        SamplingParamsError::InvalidLogprobs(21),
    );
    assert_invalid(|p| p.min_p = -0.05, SamplingParamsError::InvalidMinP(-0.05));
    assert_invalid(|p| p.min_p = 1.05, SamplingParamsError::InvalidMinP(1.05));
    assert!(matches!(
        params_with(|p| p.min_p = f32::NAN).validate(),
        Err(SamplingParamsError::InvalidMinP(_))
    ));
    assert_invalid(
        |p| {
            p.logit_bias.insert(7, f32::INFINITY);
        },
        SamplingParamsError::InvalidLogitBias {
            token_id: 7,
            bias: f32::INFINITY,
        },
    );
    assert!(matches!(
        params_with(|p| {
            p.logit_bias.insert(3, f32::NAN);
        })
        .validate(),
        Err(SamplingParamsError::InvalidLogitBias { token_id: 3, .. })
    ));

    assert!(!SamplingParams {
        logprobs: Some(2),
        ..SamplingParams::greedy()
    }
    .is_pure_greedy());
    assert!(!SamplingParams {
        response_format: ResponseFormatMode::JsonObject,
        ..SamplingParams::greedy()
    }
    .is_pure_greedy());
    assert!(!params_with(|p| {
        *p = SamplingParams::greedy();
        p.logit_bias.insert(1, 2.0);
    })
    .is_pure_greedy());
}

#[test]
fn min_p_truncates_low_probability_tail_and_preserves_top_token() {
    // Softmax at T=1.0 over [2.0, 1.5, -2.0, -4.0]:
    // weights ~ [1.0, 0.6065, 0.0183, 0.0025] -> relative to p_max: [1.0, 0.6065, 0.0183, 0.0025].
    // With min_p = 0.5, only tokens 0 and 1 survive.
    let base = [2.0f32, 1.5, -2.0, -4.0];
    let p_half = params_with(|p| {
        p.temperature = 1.0;
        p.top_k = 0;
        p.top_p = 1.0;
        p.min_p = 0.5;
        p.repetition_penalty = 1.0;
        p.seed = 77;
    });
    assert_samples_within(p_half.clone(), &base, 400, &[0, 1]);
    let counts = sample_histogram(p_half, &base, 400);
    assert!(counts[0] > 0 && counts[1] > 0 && counts[2] == 0 && counts[3] == 0);

    // min_p = 1.0 keeps only the highest-probability token (and never empties the support).
    let p_one = params_with(|p| {
        p.temperature = 1.0;
        p.top_k = 0;
        p.top_p = 1.0;
        p.min_p = 1.0;
        p.repetition_penalty = 1.0;
        p.seed = 78;
    });
    assert_samples_within(p_one, &base, 64, &[0]);

    // min_p = 0.5 also applies cleanly on the top-K pre-extracted path.
    let mut topk_sampler = TokenSampler::new(params_with(|p| {
        p.temperature = 1.0;
        p.top_k = 0;
        p.top_p = 1.0;
        p.min_p = 0.5;
        p.repetition_penalty = 1.0;
        p.seed = 79;
    }));
    let tok = topk_sampler.sample_from_topk(&[2.0, -2.0, -4.0], &[10, 20, 30], &[]);
    assert_eq!(tok, 10);
}

#[test]
fn logit_bias_shifts_greedy_stochastic_and_topk_sampling() {
    // Positive bias promotes token 2 above token 0 in greedy decoding; out-of-range ID 999 ignored.
    let greedy_bias = params_with(|p| {
        *p = SamplingParams::greedy();
        p.logit_bias.insert(2, 5.0);
        p.logit_bias.insert(999, 100.0);
    });
    assert!(greedy_bias.validate().is_ok());
    let mut sampler = TokenSampler::new(greedy_bias);
    assert_eq!(sampler.sample(&mut [3.0, 2.0, 0.0, 1.0], &[]), 2);
    assert_eq!(
        sampler.sample_from_topk(&[3.0, 2.0, 0.0], &[0, 1, 2], &[]),
        2
    );

    // Strong negative bias suppresses token 0 in stochastic sampling.
    let suppress_zero = params_with(|p| {
        p.temperature = 0.8;
        p.top_k = 0;
        p.top_p = 1.0;
        p.repetition_penalty = 1.0;
        p.seed = 99;
        p.logit_bias.insert(0, -100.0);
    });
    assert_samples_within(suppress_zero, &[5.0, 1.0, 1.0], 200, &[1, 2]);
}

#[test]
fn nan_temperature_falls_back_to_greedy_argmax() {
    let params = params_with(|p| {
        p.temperature = f32::NAN;
        p.repetition_penalty = 1.0;
    });
    assert!(params.is_pure_greedy());
    let mut sampler = TokenSampler::new(params);
    assert_eq!(sampler.sample(&mut [1.0, 9.0, 3.0, 2.0], &[]), 1);
    assert_eq!(
        sampler.sample_from_topk(&[1.0, 9.0, 3.0], &[10, 20, 30], &[]),
        20
    );
}

#[test]
fn full_vocab_pos_inf_logit_picks_inf_argmax_not_token_zero() {
    let mut sampler = TokenSampler::new(test_params(0.8, 0, 1.0, 1.0, 42));
    // Smaller index (3) wins tie among +inf logits; must never pick unsorted index 0.
    assert_eq!(
        sampler.sample(
            &mut [-1.0, 0.5, 2.0, f32::INFINITY, 4.0, f32::INFINITY],
            &[]
        ),
        3
    );
    let verified = sampler.verify_draft_from_topk(
        &[-1.0, 0.5, 2.0, f32::INFINITY, 4.0],
        &[0, 1, 2, 3, 4],
        3,
        &DraftDist::point_mass(3),
        &[],
    );
    assert!(verified.accepted && verified.token == 3);
}
