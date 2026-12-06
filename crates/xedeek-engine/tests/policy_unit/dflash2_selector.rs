//! Unit tests for [`DFlash2PathSelector`], [`ChainLookupIndex`], and stochastic draft survival pruning.

use half::f16;
use proptest::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use xedeek_engine::policy::{
    dflash2_step_concentration, sample_dflash2_stochastic_draft, topk_softmax_prob,
    topk_token_unary_prob, truncate_draft_by_confidence, ChainLookupIndex, DFlash2PathSelector,
    DraftDistribution, DraftStepSampler,
};

fn f32_to_fp16_bits(v: f32) -> u16 {
    f16::from_f32(v).to_bits()
}

fn fp16_bits_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

fn fp64_transition_score(
    a_tbl: &[u16],
    b_tbl: &[u16],
    h_gate: &[f32],
    rank: usize,
    prev_tok: i32,
    curr_tok: i32,
    unary: f32,
) -> f64 {
    let mut dot = 0.0f64;
    for r in 0..rank {
        let av = f64::from(fp16_bits_to_f32(a_tbl[(prev_tok as usize) * rank + r]));
        let bv = f64::from(fp16_bits_to_f32(b_tbl[(curr_tok as usize) * rank + r]));
        let hv = f64::from(h_gate[r]);
        dot += (av * hv) * bv;
    }
    f64::from(unary) + dot
}

struct TestSampler {
    temperature: f32,
    top_p: f32,
    rng: ChaCha20Rng,
}

impl TestSampler {
    fn new(temperature: f32, top_p: f32, seed: u64) -> Self {
        Self {
            temperature,
            top_p,
            rng: ChaCha20Rng::seed_from_u64(seed),
        }
    }
}

impl DraftStepSampler for TestSampler {
    fn build_draft_dist_from_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        _recent_tokens: &[i32],
    ) -> DraftDistribution {
        let mut pairs: Vec<(i32, f32)> = topk_ids
            .iter()
            .copied()
            .zip(topk_vals.iter().copied())
            .filter(|&(id, _)| id >= 0)
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        if pairs.is_empty() {
            return DraftDistribution::default();
        }
        if self.temperature <= 1e-6 {
            let mut d = DraftDistribution {
                count: 1,
                ..Default::default()
            };
            d.ids[0] = pairs[0].0;
            d.probs[0] = 1.0;
            return d;
        }
        let inv_t = 1.0f64 / f64::from(self.temperature);
        let max_s = f64::from(pairs[0].1);
        let mut probs: Vec<f64> = pairs
            .iter()
            .map(|&(_, v)| ((f64::from(v) - max_s) * inv_t).exp())
            .collect();
        let sum: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }
        let mut keep = 0usize;
        let mut cum = 0.0f64;
        for &p in &probs {
            keep += 1;
            cum += p;
            if cum >= f64::from(self.top_p) {
                break;
            }
        }
        let keep_sum: f64 = probs[..keep].iter().sum();
        let mut out = DraftDistribution {
            count: keep.min(64),
            ..Default::default()
        };
        for i in 0..out.count {
            out.ids[i] = pairs[i].0;
            out.probs[i] = probs[i] / keep_sum;
        }
        out
    }

    fn sample_from_draft_dist(&mut self, dist: &DraftDistribution) -> i32 {
        if dist.count == 0 {
            return 0;
        }
        if dist.count == 1 {
            return dist.ids[0];
        }
        let u = self.rng.random::<f64>();
        let mut acc = 0.0;
        for i in 0..dist.count {
            acc += dist.probs[i];
            if u < acc {
                return dist.ids[i];
            }
        }
        dist.ids[dist.count - 1]
    }
}

fn rand_normal(rng: &mut ChaCha20Rng) -> f32 {
    let u1 = rng.random::<f64>().max(1e-12);
    let u2 = rng.random::<f64>();
    ((-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos() * 0.4) as f32
}

#[test]
fn greedy_matches_fp64_reference_scores() {
    let vocab = 128usize;
    let rank = 32usize;
    let top_k = 4usize;
    let steps = 5usize;
    let mut rng = ChaCha20Rng::seed_from_u64(42);

    let a_tbl: Vec<u16> = (0..vocab * rank)
        .map(|_| f32_to_fp16_bits(rand_normal(&mut rng)))
        .collect();
    let b_tbl: Vec<u16> = (0..vocab * rank)
        .map(|_| f32_to_fp16_bits(rand_normal(&mut rng)))
        .collect();
    let cand_ids: Vec<i32> = (0..steps * top_k)
        .map(|_| rng.random_range(0..vocab as i32))
        .collect();
    let unary: Vec<f32> = (0..steps * top_k).map(|_| rand_normal(&mut rng)).collect();
    let h_gates: Vec<f32> = (0..steps * rank).map(|_| rand_normal(&mut rng)).collect();

    let anchor = 17i32;
    let mut prev = anchor;
    let mut ref_idx = Vec::with_capacity(steps);
    let mut ref_total = 0.0f64;
    for t in 0..steps {
        let mut best_c = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        for c in 0..top_k {
            let tok = cand_ids[t * top_k + c];
            let s = fp64_transition_score(
                &a_tbl,
                &b_tbl,
                &h_gates[t * rank..(t + 1) * rank],
                rank,
                prev,
                tok,
                unary[t * top_k + c],
            );
            if s > best_s {
                best_s = s;
                best_c = c;
            }
        }
        ref_idx.push(best_c);
        ref_total += best_s;
        prev = cand_ids[t * top_k + best_c];
    }

    let mut selector = DFlash2PathSelector::new(&a_tbl, &b_tbl, vocab, rank).unwrap();
    let res = selector
        .select_greedy(anchor, &cand_ids, &unary, &h_gates, steps, top_k, 32, None)
        .unwrap();
    assert_eq!(res.cand_indices, ref_idx);
    assert!((f64::from(res.total_score) - ref_total).abs() < 1e-3);
}

#[test]
fn greedy_confidence_early_stop_and_chain_lookup_index() {
    let one = f32_to_fp16_bits(1.0);
    let a = [0, one, 0, 0, one];
    let b = [0, 0, f32_to_fp16_bits(3.0), f32_to_fp16_bits(10.0), 0];
    let mut sel = DFlash2PathSelector::new(&a, &b, 5, 1).unwrap();
    let ids = [1, 0, 3, 0, 2, 3];
    let scores = [6.0f32.ln(), 2.0f32.ln(), 2.0f32.ln(), 8.0f32.ln(), 0.0, 0.0];
    let gates = [1.0f32, 1.0];
    let mut probs = [0.0f32; 2];
    let res = sel
        .select_greedy(4, &ids, &scores, &gates, 2, 3, 2, Some(&mut probs))
        .unwrap();
    assert_eq!(res.token_ids, vec![1, 2]);
    assert_eq!(res.cand_indices, vec![0, 1]);
    let expected_p0 = 6.0f32 / (6.0f32 + 2.0f32);
    let expected_p1 = 3.0f32.exp() / (8.0f32 + 3.0f32.exp());
    assert!((probs[0] - expected_p0).abs() < 1e-4);
    assert!((probs[1] - expected_p1).abs() < 1e-4);
    // Conditioned survival stays above cutoff (0.75 * 0.715 = 0.536 > 0.08), so k=2 is preserved.
    assert_eq!(truncate_draft_by_confidence(&probs, 0.08, 1), 2);
    // Higher cutoff still truncates cleanly below survival.
    assert_eq!(truncate_draft_by_confidence(&probs, 0.60, 1), 1);

    // Stochastic conditioned survival regression: when unary score for the transition-selected
    // token is tiny (exp(-10) ~ 0), conditioned transition score (+15) keeps survival high (k=2)
    // instead of collapsing to min_k=1.
    let mut s_cond = TestSampler::new(1.0, 1.0, 9);
    let cond_scores = [5.0f32, -5.0, -5.0, -10.0, 1.0, -5.0];
    let cond_ids = [1, 2, 3, 2, 0, 3];
    let b_cond = [0, 0, f32_to_fp16_bits(15.0), 0, 0];
    let a_cond = [0, one, 0, 0, 0];
    let mut cond_sel = DFlash2PathSelector::new(&a_cond, &b_cond, 5, 1).unwrap();
    let mut c_toks = [0i32; 2];
    let mut c_dists: [DraftDistribution; 2] = Default::default();
    let kept_cond = sample_dflash2_stochastic_draft(
        &mut s_cond,
        Some(&mut cond_sel),
        4,
        &cond_scores,
        &cond_ids,
        Some(&[1.0f32, 1.0]),
        2,
        3,
        0.30,
        &mut Vec::new(),
        false,
        &mut c_toks,
        &mut c_dists,
        1,
    );
    assert_eq!(kept_cond, 2);
    assert_eq!(c_toks, [1, 2]);

    // Stable softmax and truncation boundaries.
    assert!((topk_softmax_prob(&[100.0, 100.0, 100.0, 100.0], 0) - 0.25).abs() < 1e-5);
    assert!(topk_softmax_prob(&[20.0, 10.0, 0.0, -10.0], 0) > 0.9999);
    assert_eq!(
        truncate_draft_by_confidence(&[0.02, 0.99, 0.99], 0.10, 2),
        2
    );

    // ChainLookupIndex boundary-spanning 3-gram & 5-gram match.
    let mut chain = ChainLookupIndex::new();
    for tok in [10, 20, 30, 40, 50, 60, 70, 99, 10, 20] {
        chain.push(tok);
    }
    let mut ext = [0i32; 4];
    assert_eq!(chain.extend_after_draft(&[30], &mut ext[..3], 5), 0);
    assert_eq!(chain.extend_after_draft(&[30], &mut ext[..3], 3), 3);
    assert_eq!(&ext[..3], &[40, 50, 60]);
    assert_eq!(chain.extend_after_draft(&[30, 40, 50], &mut ext[..2], 5), 2);
    assert_eq!(&ext[..2], &[60, 70]);
}

#[test]
fn stochastic_draft_survival_pruning_and_f_tm1_measurability() {
    let flat_ids = [1, 2, 3, 4, 5, 6, 7, 8];
    let flat_unary = [0.0f32; 8];
    let mut s_min1 = TestSampler::new(1.0, 1.0, 42);
    let mut recent = Vec::new();
    let mut out_toks = [0i32; 3];
    let mut out_dists: [DraftDistribution; 3] = Default::default();
    let kept = sample_dflash2_stochastic_draft(
        &mut s_min1,
        None,
        0,
        &flat_unary,
        &flat_ids,
        None,
        2,
        4,
        0.60,
        &mut recent,
        false,
        &mut out_toks,
        &mut out_dists,
        1,
    );
    assert_eq!(kept, 1);

    let ids3 = [10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33];
    let unary3 = [
        9.0f32.ln(),
        1.0f32.ln(),
        -30.0,
        -30.0,
        4.5f32.ln(),
        4.5f32.ln(),
        0.5f32.ln(),
        0.5f32.ln(),
        97.0f32.ln(),
        1.0f32.ln(),
        1.0f32.ln(),
        1.0f32.ln(),
    ];
    let mut d_step1 = DraftDistribution {
        count: 4,
        ..Default::default()
    };
    d_step1.ids[..4].copy_from_slice(&[20, 21, 22, 23]);
    d_step1.probs[..4].copy_from_slice(&[0.45, 0.45, 0.05, 0.05]);
    assert!((dflash2_step_concentration(&unary3[4..8], &ids3[4..8], &d_step1) - 0.41).abs() < 1e-5);
    assert!((topk_token_unary_prob(&unary3[..4], &ids3[..4], 10) - 0.90).abs() < 1e-5);

    // Cutoff 0.38 > 0.369 prunes BEFORE step 1 without consuming step-1 RNG draw.
    let mut s_pruned = TestSampler::new(1.0, 1.0, 77);
    let mut s_ref = TestSampler::new(1.0, 1.0, 77);
    let ref_d0 = s_ref.build_draft_dist_from_topk(&unary3[..4], &ids3[..4], &[]);
    let ref_tok0 = s_ref.sample_from_draft_dist(&ref_d0);
    let k_pruned = sample_dflash2_stochastic_draft(
        &mut s_pruned,
        None,
        0,
        &unary3,
        &ids3,
        None,
        3,
        4,
        0.38,
        &mut recent,
        false,
        &mut out_toks,
        &mut out_dists,
        1,
    );
    assert_eq!(k_pruned, 1);
    assert_eq!(out_toks[0], ref_tok0);
    let next_p = s_pruned.build_draft_dist_from_topk(&unary3[4..8], &ids3[4..8], &[]);
    let next_r = s_ref.build_draft_dist_from_topk(&unary3[4..8], &ids3[4..8], &[]);
    assert_eq!(
        s_pruned.sample_from_draft_dist(&next_p),
        s_ref.sample_from_draft_dist(&next_r)
    );

    // F_{t-1}-measurability under step 0 point-mass and step 1 {0.45, 0.45, 0.05, 0.05}:
    // step 1 truncation never depends on realized x_1; rare tail x_1=22 prunes step 2 (k=2).
    let unary_f = [
        50.0f32,
        -50.0,
        -50.0,
        -50.0,
        4.5f32.ln(),
        4.5f32.ln(),
        0.5f32.ln(),
        0.5f32.ln(),
        97.0f32.ln(),
        1.0f32.ln(),
        1.0f32.ln(),
        1.0f32.ln(),
    ];
    let mut found_tail = false;
    for seed in 1u64..100 {
        let mut s = TestSampler::new(1.0, 0.96, seed);
        let mut toks = [0i32; 3];
        let mut dists: [DraftDistribution; 3] = Default::default();
        let k = sample_dflash2_stochastic_draft(
            &mut s,
            None,
            0,
            &unary_f,
            &ids3,
            None,
            3,
            4,
            0.35,
            &mut recent,
            false,
            &mut toks,
            &mut dists,
            1,
        );
        if toks[1] == 22 {
            assert_eq!(k, 2);
            assert!((dists[1].prob_of(22) - 0.05).abs() < 1e-4);
            found_tail = true;
            break;
        }
    }
    assert!(found_tail);
}

proptest! {
    #[test]
    fn greedy_selector_returns_valid_steps_and_finite_scores(
        seed in any::<u64>(),
        steps in 1usize..=6,
        top_k in 1usize..=8,
    ) {
        let vocab = 16usize;
        let rank = 8usize;
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let a_tbl: Vec<u16> = (0..vocab * rank).map(|_| f32_to_fp16_bits(rng.random_range(-2.0f32..2.0))).collect();
        let b_tbl: Vec<u16> = (0..vocab * rank).map(|_| f32_to_fp16_bits(rng.random_range(-2.0f32..2.0))).collect();
        let cand_ids: Vec<i32> = (0..steps * top_k).map(|_| rng.random_range(0..vocab as i32)).collect();
        let unary: Vec<f32> = (0..steps * top_k).map(|_| rng.random_range(-5.0f32..5.0)).collect();
        let gates: Vec<f32> = (0..steps * rank).map(|_| rng.random_range(-1.0f32..1.0)).collect();

        let mut sel = DFlash2PathSelector::new(&a_tbl, &b_tbl, vocab, rank).unwrap();
        let grd = sel.select_greedy(0, &cand_ids, &unary, &gates, steps, top_k, 32, None).unwrap();
        prop_assert!(grd.total_score.is_finite());
        prop_assert_eq!(grd.token_ids.len(), steps);
        prop_assert_eq!(grd.cand_indices.len(), steps);
    }
}
