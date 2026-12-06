//! Unit and `proptest` tests for `xedeek-runtime::sampler`, including NaN/Inf fuzzing and Leviathan parity.

use proptest::prelude::*;
use xedeek_runtime::sampler::{DraftDist, SamplingParams, TokenSampler};

fn reference_truncated_probs(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
) -> Vec<f64> {
    let n = logits.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
    let k = if top_k > 0 && top_k < n { top_k } else { n };
    order.truncate(k);

    let max_l = f64::from(logits[order[0]]);
    let inv_t = 1.0 / f64::from(temperature);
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
        keep = 0;
        for (i, &p) in w.iter().enumerate() {
            cum += p;
            keep = i + 1;
            if cum >= f64::from(top_p) {
                break;
            }
        }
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

#[test]
fn sampling_params_defaults_greedy_and_pure_greedy() {
    let def = SamplingParams::default();
    assert!((def.temperature - 0.6).abs() < 1e-6);
    assert!((def.top_p - 0.95).abs() < 1e-6);
    assert_eq!(def.top_k, 20);
    assert!((def.repetition_penalty - 1.05).abs() < 1e-6);
    assert_eq!(def.penalty_window, 256);
    assert!(!def.is_pure_greedy());

    let g = SamplingParams::greedy();
    assert!(g.is_pure_greedy());

    let mut p = g;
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

    let mut pen = SamplingParams::greedy();
    pen.repetition_penalty = 2.0;
    pen.presence_penalty = 0.5;
    pen.frequency_penalty = 0.25;
    pen.penalty_window = 4;
    let mut ps = TokenSampler::new(pen);
    let mut l = [3.0f32, 4.0, -3.0, 2.0];
    ps.apply_penalties(&mut l, &[0, 0, 1, 2, 1, 99]);
    assert!((l[0] - 3.0).abs() < 1e-6);
    assert!((l[1] - 1.0).abs() < 1e-6);
    assert!((l[2] - (-6.75)).abs() < 1e-6);
    assert!((l[3] - 2.0).abs() < 1e-6);
}

#[test]
fn top_k_and_top_p_truncation_bounds() {
    let base = [1.0f32, 2.0, 4.8, 3.0, 4.0, 4.6, 0.5, 5.0, 4.5, -1.0];
    let mut sampler = TokenSampler::new(SamplingParams {
        temperature: 1.0,
        top_k: 3,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed: 42,
        ..SamplingParams::default()
    });
    let mut counts = [0u32; 10];
    for _ in 0..2000 {
        let mut l = base;
        let tok = sampler.sample(&mut l, &[]) as usize;
        counts[tok] += 1;
    }
    assert!(counts[7] > 0 && counts[2] > 0 && counts[5] > 0);
    for &idx in &[0usize, 1, 3, 4, 6, 8, 9] {
        assert_eq!(counts[idx], 0);
    }

    let p_base = [0.50f32.ln(), 0.30f32.ln(), 0.15f32.ln(), 0.05f32.ln()];
    let mut p_sampler = TokenSampler::new(SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.75,
        repetition_penalty: 1.0,
        seed: 123,
        ..SamplingParams::default()
    });
    let mut p_counts = [0u32; 4];
    for _ in 0..2000 {
        let mut l = p_base;
        p_counts[p_sampler.sample(&mut l, &[]) as usize] += 1;
    }
    assert!(p_counts[0] > 0 && p_counts[1] > 0);
    assert_eq!(p_counts[2], 0);
    assert_eq!(p_counts[3], 0);
}

#[test]
fn leviathan_verify_matches_exact_target_distribution() {
    let target_logits = [
        2.6f32, 2.2, 1.9, 1.4, 0.9, 0.5, -0.1, -0.6, -1.2, -2.0, -2.5, -3.0,
    ];
    let draft_ids = [2i32, 0, 5, 1, 3, 7, 4, 8];
    let draft_vals = [2.5f32, 1.8, 1.6, 1.1, 0.7, 0.2, -0.4, -1.0];
    let params = SamplingParams {
        temperature: 0.8,
        top_k: 6,
        top_p: 0.90,
        repetition_penalty: 1.0,
        seed: 202_601,
        ..SamplingParams::default()
    };
    let p_exact = reference_truncated_probs(
        &target_logits,
        params.temperature,
        params.top_k,
        params.top_p,
    );
    let mut sampler = TokenSampler::new(params);
    let mut counts = vec![0u32; target_logits.len()];
    const DRAWS: usize = 20_000;
    let target_ids: Vec<i32> = (0..target_logits.len() as i32).collect();
    for _ in 0..DRAWS {
        let q_dist = sampler.build_draft_dist_from_topk(&draft_vals, &draft_ids, &[]);
        let draft_tok = sampler.sample_from_draft_dist(&q_dist);
        let res =
            sampler.verify_draft_from_topk(&target_logits, &target_ids, draft_tok, &q_dist, &[]);
        counts[res.token as usize] += 1;
    }
    let tvd: f64 = counts
        .iter()
        .enumerate()
        .map(|(t, &c)| 0.5 * (f64::from(c) / DRAWS as f64 - p_exact[t]).abs())
        .sum();
    assert!(tvd < 0.02, "TVD too large: {tvd}");
}

#[test]
fn sample_from_topk_and_build_draft_dist_parity() {
    let topk_ids = [10i32, 20, 30, 40];
    let topk_vals = [2.0f32, 1.5, 0.8, -0.5];
    let recent = [10i32, 30];
    let params = SamplingParams {
        temperature: 0.8,
        top_k: 3,
        top_p: 0.90,
        repetition_penalty: 1.2,
        seed: 998_877,
        ..SamplingParams::default()
    };

    let mut s_ref = TokenSampler::new(params.clone());
    let mut s_split = TokenSampler::new(params);
    let _discard = s_split.build_draft_dist_from_topk(&topk_vals, &topk_ids, &recent);
    let d_keep = s_split.build_draft_dist_from_topk(&topk_vals, &topk_ids, &recent);
    let tok_split = s_split.sample_from_draft_dist(&d_keep);
    let d_ref = s_ref.build_draft_dist_from_topk(&topk_vals, &topk_ids, &recent);
    let tok_ref = s_ref.sample_from_draft_dist(&d_ref);
    assert_eq!(tok_split, tok_ref);
    assert_eq!(d_keep.count, d_ref.count);
    assert_eq!(d_keep.ids[0], d_ref.ids[0]);
    assert!((d_keep.probs[0] - d_ref.probs[0]).abs() < 1e-12);
}

#[test]
fn large_vocab_fast_top_p_prefix_preserves_exact_z_and_fallback() {
    const VOCAB: usize = 248_320;
    let mut base = vec![0.0f32; VOCAB];
    base[100_000] = (248_318.0f32 * 2.5).ln();
    base[200_000] = (248_318.0f32 * 1.5).ln();

    let mut s55 = TokenSampler::new(SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 0.55,
        repetition_penalty: 1.0,
        seed: 20_261_130,
        ..SamplingParams::default()
    });
    for _ in 0..32 {
        let mut l = base.clone();
        let tok = s55.sample(&mut l, &[]);
        assert!(tok == 100_000 || tok == 200_000, "unexpected token {tok}");
    }
}

#[test]
fn nan_and_inf_logits_never_panic_or_win_over_finite() {
    let mut sampler = TokenSampler::new(SamplingParams {
        temperature: 0.7,
        top_k: 4,
        top_p: 0.9,
        repetition_penalty: 1.0,
        seed: 77,
        ..SamplingParams::default()
    });
    let mut logits = [f32::NAN, -1.0, f32::NAN, 2.5, f32::NEG_INFINITY, 1.0];
    let tok = sampler.sample(&mut logits, &[]);
    assert!((0..6).contains(&tok));
    assert_ne!(tok, 0);
    assert_ne!(tok, 2);

    let mut greedy = TokenSampler::new(SamplingParams::greedy());
    let mut g_logits = [f32::NAN, -10.0, f32::NAN, -5.0];
    assert_eq!(greedy.sample(&mut g_logits, &[]), 3);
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
        let mut s = TokenSampler::new(SamplingParams {
            temperature: temp,
            top_k,
            top_p,
            repetition_penalty: 1.05,
            seed: 12345,
            ..SamplingParams::default()
        });
        let mut l = logits.clone();
        let tok = s.sample(&mut l, &[0, 1, -1, 9999]);
        prop_assert!(tok >= 0 && (tok as usize) < logits.len());
    }
}

#[test]
fn sampling_params_validate_rejects_nan_and_out_of_range() {
    use xedeek_runtime::sampler::SamplingParamsError;

    assert!(SamplingParams::default().validate().is_ok());
    assert!(SamplingParams::greedy().validate().is_ok());

    let bad_temp = SamplingParams {
        temperature: f32::NAN,
        ..SamplingParams::default()
    };
    assert!(matches!(
        bad_temp.validate(),
        Err(SamplingParamsError::InvalidTemperature(_))
    ));
    let neg_temp = SamplingParams {
        temperature: -0.1,
        ..SamplingParams::default()
    };
    assert_eq!(
        neg_temp.validate(),
        Err(SamplingParamsError::InvalidTemperature(-0.1))
    );

    let bad_top_p = SamplingParams {
        top_p: 0.0,
        ..SamplingParams::default()
    };
    assert_eq!(
        bad_top_p.validate(),
        Err(SamplingParamsError::InvalidTopP(0.0))
    );
    let over_top_p = SamplingParams {
        top_p: 1.01,
        ..SamplingParams::default()
    };
    assert_eq!(
        over_top_p.validate(),
        Err(SamplingParamsError::InvalidTopP(1.01))
    );

    let bad_rep = SamplingParams {
        repetition_penalty: 0.0,
        ..SamplingParams::default()
    };
    assert_eq!(
        bad_rep.validate(),
        Err(SamplingParamsError::InvalidRepetitionPenalty(0.0))
    );
    let bad_pres = SamplingParams {
        presence_penalty: f32::INFINITY,
        ..SamplingParams::default()
    };
    assert_eq!(
        bad_pres.validate(),
        Err(SamplingParamsError::InvalidPresencePenalty(f32::INFINITY))
    );
    let bad_freq = SamplingParams {
        frequency_penalty: f32::NAN,
        ..SamplingParams::default()
    };
    assert!(matches!(
        bad_freq.validate(),
        Err(SamplingParamsError::InvalidFrequencyPenalty(_))
    ));
    let bad_logprobs = SamplingParams {
        logprobs: Some(21),
        ..SamplingParams::default()
    };
    assert_eq!(
        bad_logprobs.validate(),
        Err(SamplingParamsError::InvalidLogprobs(21))
    );

    let greedy_with_logprobs = SamplingParams {
        logprobs: Some(2),
        ..SamplingParams::greedy()
    };
    assert!(!greedy_with_logprobs.is_pure_greedy());

    let greedy_json = SamplingParams {
        response_format: xedeek_runtime::sampler::ResponseFormatMode::JsonObject,
        ..SamplingParams::greedy()
    };
    assert!(!greedy_json.is_pure_greedy());
}

#[test]
fn nan_temperature_falls_back_to_greedy_argmax() {
    let params = SamplingParams {
        temperature: f32::NAN,
        repetition_penalty: 1.0,
        ..SamplingParams::default()
    };
    assert!(params.is_pure_greedy());

    let mut sampler = TokenSampler::new(params);
    let mut logits = [1.0f32, 9.0, 3.0, 2.0];
    assert_eq!(sampler.sample(&mut logits, &[]), 1);

    let topk_tok = sampler.sample_from_topk(&[1.0, 9.0, 3.0], &[10, 20, 30], &[]);
    assert_eq!(topk_tok, 20);
}

#[test]
fn full_vocab_pos_inf_logit_picks_inf_argmax_not_token_zero() {
    let params = SamplingParams {
        temperature: 0.8,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed: 42,
        ..SamplingParams::default()
    };
    let mut sampler = TokenSampler::new(params);
    let mut logits = [-1.0f32, 0.5, 2.0, f32::INFINITY, 4.0, f32::INFINITY];
    // Smaller index (3) wins tie among +inf logits; must never pick unsorted index 0.
    assert_eq!(sampler.sample(&mut logits, &[]), 3);

    let logits2 = [-1.0f32, 0.5, 2.0, f32::INFINITY, 4.0];
    let ids2 = [0i32, 1, 2, 3, 4];
    let verified =
        sampler.verify_draft_from_topk(&logits2, &ids2, 3, &DraftDist::point_mass(3), &[]);
    assert!(verified.accepted);
    assert_eq!(verified.token, 3);
}
