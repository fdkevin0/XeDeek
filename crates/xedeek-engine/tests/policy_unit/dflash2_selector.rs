//! Unit tests for [`DFlash2PathSelector`], [`ChainLookupIndex`], and stochastic draft survival pruning.

use half::f16;
use proptest::prelude::*;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha20Rng;
use xedeek_engine::policy::{
    dflash2_step_concentration, sample_dflash2_stochastic_draft, topk_softmax_prob,
    topk_token_unary_prob, truncate_draft_by_confidence, ChainLookupIndex, DFlash2PathSelector,
    DraftStepSampler,
};
use xedeek_runtime::sampler::DraftDist;

fn fp16(v: f32) -> u16 {
    f16::from_f32(v).to_bits()
}

#[expect(
    clippy::too_many_arguments,
    reason = "existing multi-parameter test reference helper"
)]
fn fp64_greedy_ref(
    a_tbl: &[u16],
    b_tbl: &[u16],
    cand_ids: &[i32],
    unary: &[f32],
    h_gates: &[f32],
    anchor: i32,
    steps: usize,
    top_k: usize,
    rank: usize,
) -> (Vec<usize>, f64) {
    let (mut prev, mut ref_idx, mut ref_total) = (anchor, Vec::with_capacity(steps), 0.0f64);
    for t in 0..steps {
        let (mut best_c, mut best_s) = (0usize, f64::NEG_INFINITY);
        for c in 0..top_k {
            let tok = cand_ids[t * top_k + c];
            let dot: f64 = (0..rank)
                .map(|r| {
                    let av = f64::from(f16::from_bits(a_tbl[(prev as usize) * rank + r]).to_f32());
                    let bv = f64::from(f16::from_bits(b_tbl[(tok as usize) * rank + r]).to_f32());
                    (av * f64::from(h_gates[t * rank + r])) * bv
                })
                .sum();
            let s = f64::from(unary[t * top_k + c]) + dot;
            if s > best_s {
                (best_s, best_c) = (s, c);
            }
        }
        ref_idx.push(best_c);
        ref_total += best_s;
        prev = cand_ids[t * top_k + best_c];
    }
    (ref_idx, ref_total)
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
    ) -> DraftDist {
        let mut pairs: Vec<(i32, f32)> = topk_ids
            .iter()
            .copied()
            .zip(topk_vals.iter().copied())
            .filter(|&(id, _)| id >= 0)
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        if pairs.is_empty() {
            return DraftDist::default();
        }
        if self.temperature <= 1e-6 {
            return DraftDist::point_mass(pairs[0].0);
        }
        let (inv_t, max_s) = (1.0 / f64::from(self.temperature), f64::from(pairs[0].1));
        let mut probs: Vec<f64> = pairs
            .iter()
            .map(|&(_, v)| ((f64::from(v) - max_s) * inv_t).exp())
            .collect();
        let sum: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }
        let (mut keep, mut cum) = (0usize, 0.0f64);
        for &p in &probs {
            keep += 1;
            cum += p;
            if cum >= f64::from(self.top_p) {
                break;
            }
        }
        let keep_sum: f64 = probs[..keep].iter().sum();
        let mut out = DraftDist {
            count: keep.min(64),
            ..Default::default()
        };
        for i in 0..out.count {
            (out.ids[i], out.probs[i]) = (pairs[i].0, probs[i] / keep_sum);
        }
        out
    }

    fn sample_from_draft_dist(&mut self, dist: &DraftDist) -> i32 {
        if dist.count <= 1 {
            return if dist.count == 1 { dist.ids[0] } else { 0 };
        }
        let (u, mut acc) = (self.rng.random::<f64>(), 0.0);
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
    let (u1, u2) = (rng.random::<f64>().max(1e-12), rng.random::<f64>());
    ((-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos() * 0.4) as f32
}

#[expect(
    clippy::too_many_arguments,
    reason = "existing multi-parameter test reference helper"
)]
fn run_stochastic<const M: usize>(
    sampler: &mut TestSampler,
    sel: Option<&mut DFlash2PathSelector<'_>>,
    anchor: i32,
    unary: &[f32],
    ids: &[i32],
    gates: Option<&[f32]>,
    steps: usize,
    top_k: usize,
    cutoff: f32,
) -> (usize, [i32; M], [DraftDist; M]) {
    let (mut toks, mut dists) = ([0i32; M], [DraftDist::default(); M]);
    let kept = sample_dflash2_stochastic_draft(
        sampler,
        sel,
        anchor,
        unary,
        ids,
        gates,
        steps,
        top_k,
        cutoff,
        &mut Vec::new(),
        false,
        &mut toks,
        &mut dists,
        1,
    );
    (kept, toks, dists)
}

fn find_tail_seed_22(unary: &[f32], ids: &[i32]) -> Option<(usize, DraftDist)> {
    for seed in 1u64..100 {
        let mut s = TestSampler::new(1.0, 0.96, seed);
        let (k, toks, dists) = run_stochastic::<3>(&mut s, None, 0, unary, ids, None, 3, 4, 0.35);
        if toks[1] == 22 {
            return Some((k, dists[1]));
        }
    }
    None
}

fn push_chain(chain: &mut ChainLookupIndex, toks: &[i32]) {
    for &t in toks {
        chain.push(t);
    }
}

#[test]
fn greedy_matches_fp64_reference_scores() {
    let (vocab, rank, top_k, steps) = (128usize, 32usize, 4usize, 5usize);
    let mut rng = ChaCha20Rng::seed_from_u64(42);
    let a_tbl: Vec<u16> = (0..vocab * rank)
        .map(|_| fp16(rand_normal(&mut rng)))
        .collect();
    let b_tbl: Vec<u16> = (0..vocab * rank)
        .map(|_| fp16(rand_normal(&mut rng)))
        .collect();
    let cand_ids: Vec<i32> = (0..steps * top_k)
        .map(|_| rng.random_range(0..vocab as i32))
        .collect();
    let unary: Vec<f32> = (0..steps * top_k).map(|_| rand_normal(&mut rng)).collect();
    let h_gates: Vec<f32> = (0..steps * rank).map(|_| rand_normal(&mut rng)).collect();

    let (ref_idx, ref_total) = fp64_greedy_ref(
        &a_tbl, &b_tbl, &cand_ids, &unary, &h_gates, 17, steps, top_k, rank,
    );
    let mut selector = DFlash2PathSelector::new(&a_tbl, &b_tbl, vocab, rank).unwrap();
    let res = selector
        .select_greedy(17, &cand_ids, &unary, &h_gates, steps, top_k, 32, None)
        .unwrap();
    assert_eq!(res.cand_indices, ref_idx);
    assert!((f64::from(res.total_score) - ref_total).abs() < 1e-3);
}

#[test]
fn greedy_confidence_early_stop_and_chain_lookup_index() {
    let one = fp16(1.0);
    let (a, b) = ([0, one, 0, 0, one], [0, 0, fp16(3.0), fp16(10.0), 0]);
    let mut sel = DFlash2PathSelector::new(&a, &b, 5, 1).unwrap();
    let ids = [1, 0, 3, 0, 2, 3];
    let scores = [6.0f32.ln(), 2.0f32.ln(), 2.0f32.ln(), 8.0f32.ln(), 0.0, 0.0];
    let mut probs = [0.0f32; 2];
    let res = sel
        .select_greedy(4, &ids, &scores, &[1.0, 1.0], 2, 3, 2, Some(&mut probs))
        .unwrap();
    assert_eq!((res.token_ids, res.cand_indices), (vec![1, 2], vec![0, 1]));
    assert!((probs[0] - 6.0 / 8.0).abs() < 1e-4);
    assert!((probs[1] - 3.0f32.exp() / (8.0 + 3.0f32.exp())).abs() < 1e-4);
    assert_eq!(truncate_draft_by_confidence(&probs, 0.08, 1), 2);
    assert_eq!(truncate_draft_by_confidence(&probs, 0.60, 1), 1);

    // Conditioned transition (+15) keeps survival high (k=2) despite tiny unary score (-10).
    let mut s_cond = TestSampler::new(1.0, 1.0, 9);
    let (ac, bc) = ([0, one, 0, 0, 0], [0, 0, fp16(15.0), 0, 0]);
    let mut cond_sel = DFlash2PathSelector::new(&ac, &bc, 5, 1).unwrap();
    let (kept_cond, c_toks, _) = run_stochastic::<2>(
        &mut s_cond,
        Some(&mut cond_sel),
        4,
        &[5.0, -5.0, -5.0, -10.0, 1.0, -5.0],
        &[1, 2, 3, 2, 0, 3],
        Some(&[1.0, 1.0]),
        2,
        3,
        0.30,
    );
    assert_eq!((kept_cond, c_toks), (2, [1, 2]));

    assert!((topk_softmax_prob(&[100.0, 100.0, 100.0, 100.0], 0) - 0.25).abs() < 1e-5);
    assert!(topk_softmax_prob(&[20.0, 10.0, 0.0, -10.0], 0) > 0.9999);
    assert_eq!(
        truncate_draft_by_confidence(&[0.02, 0.99, 0.99], 0.10, 2),
        2
    );

    let mut chain = ChainLookupIndex::new();
    push_chain(&mut chain, &[10, 20, 30, 40, 50, 60, 70, 99, 10, 20]);
    let mut ext = [0i32; 4];
    assert_eq!(chain.extend_after_draft(&[30], &mut ext[..3], 5), 0);
    assert_eq!(chain.extend_after_draft(&[30], &mut ext[..3], 3), 3);
    assert_eq!(&ext[..3], &[40, 50, 60]);
    assert_eq!(chain.extend_after_draft(&[30, 40, 50], &mut ext[..2], 5), 2);
    assert_eq!(&ext[..2], &[60, 70]);
}

#[test]
fn stochastic_draft_survival_pruning_and_f_tm1_measurability() {
    let mut s_min1 = TestSampler::new(1.0, 1.0, 42);
    let (kept, _, _) = run_stochastic::<3>(
        &mut s_min1,
        None,
        0,
        &[0.0; 8],
        &[1, 2, 3, 4, 5, 6, 7, 8],
        None,
        2,
        4,
        0.60,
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
    let mut d_step1 = DraftDist {
        count: 4,
        ..Default::default()
    };
    d_step1.ids[..4].copy_from_slice(&[20, 21, 22, 23]);
    d_step1.probs[..4].copy_from_slice(&[0.45, 0.45, 0.05, 0.05]);
    assert!((dflash2_step_concentration(&unary3[4..8], &ids3[4..8], &d_step1) - 0.41).abs() < 1e-5);
    assert!((topk_token_unary_prob(&unary3[..4], &ids3[..4], 10) - 0.90).abs() < 1e-5);

    // Cutoff 0.38 > 0.369 prunes BEFORE step 1 without consuming step-1 RNG draw.
    let (mut s_pruned, mut s_ref) = (
        TestSampler::new(1.0, 1.0, 77),
        TestSampler::new(1.0, 1.0, 77),
    );
    let ref_d0 = s_ref.build_draft_dist_from_topk(&unary3[..4], &ids3[..4], &[]);
    let ref_tok0 = s_ref.sample_from_draft_dist(&ref_d0);
    let (k_pruned, out_toks, _) =
        run_stochastic::<3>(&mut s_pruned, None, 0, &unary3, &ids3, None, 3, 4, 0.38);
    assert_eq!((k_pruned, out_toks[0]), (1, ref_tok0));
    let next_p = s_pruned.build_draft_dist_from_topk(&unary3[4..8], &ids3[4..8], &[]);
    let next_r = s_ref.build_draft_dist_from_topk(&unary3[4..8], &ids3[4..8], &[]);
    assert_eq!(
        s_pruned.sample_from_draft_dist(&next_p),
        s_ref.sample_from_draft_dist(&next_r)
    );

    // F_{t-1}-measurability: rare tail x_1=22 prunes step 2 (k=2).
    let mut unary_f = unary3;
    unary_f[..4].copy_from_slice(&[50.0, -50.0, -50.0, -50.0]);
    let (k_tail, dist1) = find_tail_seed_22(&unary_f, &ids3).expect("tail token 22 sampled");
    assert_eq!(k_tail, 2);
    assert!((dist1.prob_of(22) - 0.05).abs() < 1e-4);
}

proptest! {
    #[test]
    fn greedy_selector_returns_valid_steps_and_finite_scores(
        seed in any::<u64>(),
        steps in 1usize..=6,
        top_k in 1usize..=8,
    ) {
        let (vocab, rank) = (16usize, 8usize);
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let a_tbl: Vec<u16> = (0..vocab * rank).map(|_| fp16(rng.random_range(-2.0f32..2.0))).collect();
        let b_tbl: Vec<u16> = (0..vocab * rank).map(|_| fp16(rng.random_range(-2.0f32..2.0))).collect();
        let cand_ids: Vec<i32> = (0..steps * top_k).map(|_| rng.random_range(0..vocab as i32)).collect();
        let unary: Vec<f32> = (0..steps * top_k).map(|_| rng.random_range(-5.0f32..5.0)).collect();
        let gates: Vec<f32> = (0..steps * rank).map(|_| rng.random_range(-1.0f32..1.0)).collect();

        let mut sel = DFlash2PathSelector::new(&a_tbl, &b_tbl, vocab, rank).unwrap();
        let grd = sel.select_greedy(0, &cand_ids, &unary, &gates, steps, top_k, 32, None).unwrap();
        prop_assert!(grd.total_score.is_finite());
        prop_assert_eq!((grd.token_ids.len(), grd.cand_indices.len()), (steps, steps));
    }
}
