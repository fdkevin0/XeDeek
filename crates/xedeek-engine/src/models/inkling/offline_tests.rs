//! Offline [`RecordingComputeSink`] tests for [`super::InklingRunner`].

use xedeek_core::arch::{EngineRoute, ModelPlan};
use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_l0::{DeviceArena, INKLING_HIDDEN};

use crate::arena_upload::{ArenaLayout, ArenaPlanner};
use crate::causal_target::ExpertQuant;
use crate::linear_dispatch::WeightQuant;
use crate::models::offline_harness::*;
use crate::EngineError;

use super::forward::{dispatch_inkling_forward, BatchLmMode, InklingForwardCtx};
use super::*;

fn build_layer(w: &mut Bump, l: usize, qrgs: usize, qd: usize, kvd: usize) -> InklingLayerWeights {
    let (h, q, g, lp) = (
        INKLING_HIDDEN as usize,
        WeightQuant::W4A16G128,
        (l + 1).is_multiple_of(2),
        (1..3).contains(&l),
    );
    let eq = if l.is_multiple_of(2) {
        ExpertQuant::W4A16G128
    } else {
        ExpertQuant::Nvfp4G16
    };
    InklingLayerWeights {
        in_norms: [w.s(), w.opt(g), w.opt(g)],
        sconv: [w.s(), w.s(), w.s(), w.opt(g), w.opt(g), w.s()],
        qkv: w.lin(q, qrgs, h),
        wk: w.lin(q, kvd, h),
        wv: w.lin(q, kvd, h),
        q_clip_scale: w.s(),
        rel_clip_scale: w.s(),
        rel_bias: w.s(),
        rel_buckets: 32,
        d_rel_proj: 16,
        o_proj: w.lin(q, h, qd),
        mlp_norm: w.s(),
        router_w: w.s(),
        router_bias: w.s(),
        experts_quant: eq,
        experts: w.exp((eq, eq), [128, h, 256], eq == ExpertQuant::Nvfp4G16),
        attnres_q: w.opt(l > 0),
        mlp_query: w.s(),
        ctrl: [w.opt(lp), w.opt(lp), w.opt(lp)],
    }
}

struct InklingHarness {
    env: SyntheticModelHarness,
    cfg: ModelConfig,
    arenas: [DeviceArena; 3],
    globals: InklingGlobals,
    layers: Vec<InklingLayerWeights>,
    visits: Vec<InklingVisit>,
    ws: InklingWorkspace,
}

impl InklingHarness {
    fn open() -> Self {
        let mut env = SyntheticModelHarness::open();
        let mut cfg = base_cfg(
            ModelFamily::InklingLoopedMoe,
            [4, INKLING_HIDDEN as u32, 0, 8, 2, 128, 128],
        );
        cfg.mixer.global_attn_stride = 2;
        cfg.mixer.swa_window_size = 64;
        cfg.mixer.qk_clip = 1.0;
        cfg.mixer.rel_pos_clip = 1.0;
        cfg.residual.loop_start_layer = 1;
        cfg.residual.loop_end_layer = 3;
        cfg.residual.loop_count = 2;
        cfg.residual.attnres_block_size = 2;
        cfg.residual.final_logit_softcap = 30.0;
        cfg.moe.num_experts = 128;
        cfg.moe.num_experts_per_tok = 8;
        cfg.moe.moe_intermediate_size = 256;
        cfg.moe.route_scale = 1.0;
        cfg.moe.swiglu_gate_cap = 7.0;
        cfg.moe.swiglu_up_cap = 7.0;
        let plan = ModelPlan::from_config(&cfg).unwrap();
        assert_eq!(plan.route(), EngineRoute::InklingSoL);
        let sched = inkling_visit_schedule(&plan, 128);
        let (qd, kvd) = (cfg.q_dim() as usize, cfg.kv_dim() as usize);
        let qrgs = 2 * qd + 144;

        let (kv_a, kv_s) = env.layout_vec::<InklingKvLayerSlices>(
            "kv",
            sched.iter().map(|&(_, _, _, s)| inkling_kv_spec(&cfg, s)),
        );
        let mut ws_p = ArenaPlanner::default_arena();
        let ws_plan = InklingWorkspace::plan(&mut ws_p, inkling_ws_spec(&cfg, 16, qrgs)).unwrap();
        let rspec = inkling_ring_spec(&cfg);
        let rplans: Vec<_> = (0..sched.len())
            .map(|_| {
                ws_p.reserve_layout::<InklingVisitRingSlices>(rspec)
                    .unwrap()
            })
            .collect();
        let ws_m = env.mat("ws", ws_p);
        let ws = ws_m.resolve_layout::<InklingWorkspace>(ws_plan).unwrap();
        let rings = ws_m.resolve_vec::<InklingVisitRingSlices>(rplans).unwrap();
        let visits = sched
            .into_iter()
            .zip(kv_s)
            .zip(rings)
            .map(
                |(((phys_layer, pass_idx, is_global, max_kv_slots), kv), rings)| InklingVisit {
                    phys_layer,
                    pass_idx,
                    is_global,
                    max_kv_slots,
                    kv,
                    rings,
                },
            )
            .collect();

        let mut w = env.weights();
        let globals = InklingGlobals {
            d_embed_norm: w.s(),
            d_output_query: w.s(),
            d_cross_pass_q: w.s(),
            d_cross_pass_kv_q: w.s(),
            d_final_norm: w.s(),
            lm_head: w.lin(WeightQuant::W4A16G128, 1024, INKLING_HIDDEN as usize),
        };
        let layers = (0..4)
            .map(|l| build_layer(&mut w, l, qrgs, qd, kvd))
            .collect();
        Self {
            env,
            cfg,
            arenas: [w.arena, kv_a, ws_m.into_arena()],
            globals,
            layers,
            visits,
            ws,
        }
    }
    fn run(&mut self, m: usize, pos: usize, lm: BatchLmMode) -> Result<(), EngineError> {
        let [weight_arena, _, ws_arena] = &mut self.arenas;
        let mut ctx = InklingForwardCtx {
            catalog: &self.env.catalog,
            cfg: &self.cfg,
            attnres_block_size: 2,
            weight_arena,
            ws_arena,
            globals: self.globals,
            layers: &self.layers,
            ws: &self.ws,
            moe_top_p: 1.0,
            moe_min_k: 8,
        };
        dispatch_inkling_forward(&self.visits, &mut ctx, &mut self.env.sink, (m, pos), lm)
    }
}

#[test]
fn inkling_modes_and_strict_boundaries() {
    let mut h = InklingHarness::open();
    let lt = BatchLmMode::LastOnly {
        write_logits_f32: true,
    };
    let lf = BatchLmMode::LastOnly {
        write_logits_f32: false,
    };
    check_run!(
        h.env,
        h.run(1, 12, lt),
        "inkling_controller_v2 inkling_attn_decode_q8 moe_nvfp4_gate_up_swiglu",
        "inkling_attn_verify_q8"
    );
    check_run!(
        h.env,
        h.run(4, 12, lf),
        "inkling_attn_verify_q8 moe_build_batch_hot_meta_dev moe_nvfp4_gate_up_swiglu_grouped",
        "inkling_attn_decode_q8"
    );
    check_run!(
        h.env,
        h.run(16, 0, BatchLmMode::Skip),
        "inkling_attn_verify_q8 moe_build_prefill_hot_meta_dev",
        "inkling_f16_softcap_argmax"
    );
    assert_strict_boundaries!(
        h.env,
        h.arenas[2],
        h.ws.d_qrgs,
        h.run(1, 0, BatchLmMode::Skip),
        ""
    );
}

#[test]
fn inkling_l1_prefix_reuse_indexes_looped_attnres_and_validates_fingerprint() {
    use crate::prefix_cache::inkling_l1::{
        LoopedAttnResFingerprint, LoopedL1PrefixIndex, LoopedL1RestorePlan,
    };

    let h = InklingHarness::open();
    let plan = ModelPlan::from_config(&h.cfg).unwrap();
    let fp = LoopedAttnResFingerprint::from_plan(
        "inkling-2-mini",
        &plan,
        &h.cfg,
        (128, h.visits.len(), INKLING_SCONV_RING_SLOTS),
        (1.0, 8),
    );
    let mut idx = LoopedL1PrefixIndex::new(fp);

    let turn1: Vec<i32> = (10..50).collect();
    idx.record_prefill(0, &turn1, Some(100));
    let (root_id, ev) = idx.reserve_snapshot(&turn1, true).unwrap();
    assert_eq!(ev, Vec::<u64>::new());
    idx.record_decode(40, 100, 101);
    idx.record_decode(41, 101, 102);

    // Turn 2 multi-turn continuation reuses all 42 resident tokens at 0 ms (t2_cached = 42 > 0).
    let mut turn2 = turn1.clone();
    turn2.extend([100, 101, 102, 200, 201]);
    let append_plan = idx.plan_restore(&turn2, turn2.len(), false, fp);
    assert_eq!(
        append_plan,
        LoopedL1RestorePlan::LiveAppend { cached_tokens: 42 }
    );
    assert_eq!(idx.commit_restore(append_plan), Vec::<u64>::new());

    // Bounded `<think>` strip within SConv (16) and SWA (64) intact window rewinds in place.
    idx.record_prefill(42, &turn2[42..], Some(300));
    let mut stripped = turn1.clone();
    stripped.extend([500, 501]);
    let rewind_plan = idx.plan_restore(&stripped, stripped.len(), false, fp);
    assert_eq!(
        rewind_plan,
        LoopedL1RestorePlan::LiveRewind {
            keep_tokens: 40,
            discarded_tokens: 5,
        }
    );
    assert_eq!(idx.commit_restore(rewind_plan), Vec::<u64>::new());

    // After wrapping SConv ring (> 13 tokens beyond root), snapshot restore recovers pinned root.
    idx.record_prefill(40, &(600..630).collect::<Vec<i32>>(), Some(700));
    let snap_plan = idx.plan_restore(&stripped, stripped.len(), false, fp);
    assert_eq!(
        snap_plan,
        LoopedL1RestorePlan::SnapshotRestore {
            id: root_id,
            cached_tokens: 40,
        }
    );

    // Dynamic `moe_top_p` change alters fingerprint and invalidates L1 reuse cleanly.
    let fp_pruned = LoopedAttnResFingerprint::from_plan(
        "inkling-2-mini",
        &plan,
        &h.cfg,
        (128, h.visits.len(), INKLING_SCONV_RING_SLOTS),
        (0.85, 4),
    );
    assert_eq!(
        idx.plan_restore(&stripped, stripped.len(), false, fp_pruned),
        LoopedL1RestorePlan::Miss
    );
}
