//! Offline [`RecordingComputeSink`] tests for [`super::InklingRunner`] exercising the exact
//! production [`super::forward::dispatch_inkling_forward`] path against real `.ze_info` schemas
//! when `xedeek_acm_g10.zebin_pack` is available (or `KernelCatalog::mock_all()` in CI).

use xedeek_core::arch::{EngineRoute, ModelPlan};
use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_l0::{
    resolve_kernels_path, resolve_pack_path, ArenaAlloc, DeviceArena, KernelCatalog,
    RecordingComputeSink, INKLING_CROSS_PASS_RANK, INKLING_HIDDEN,
};

use crate::arena_upload::{ArenaLayout, ArenaPlanner};
use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::models::causal::open_offline_catalog_and_sink;
use crate::moe::HotExpertSlices;
use crate::EngineError;

use super::forward::{dispatch_inkling_forward, BatchLmMode, InklingForwardCtx};
use super::{
    inkling_kv_spec, inkling_ring_spec, inkling_visit_schedule, inkling_ws_spec, InklingGlobals,
    InklingKvLayerSlices, InklingLayerWeights, InklingVisit, InklingVisitRingSlices,
    InklingWorkspace,
};

const MAX_CTX: usize = 128;
const MAX_M: usize = 16;
const D_REL: usize = 16;
const REL_BUCKETS: usize = 32;

fn inkling_cfg() -> ModelConfig {
    ModelConfig {
        family: ModelFamily::InklingLoopedMoe,
        num_hidden_layers: 4,
        hidden_size: INKLING_HIDDEN as u32,
        num_attention_heads: 8,
        num_key_value_heads: 2,
        head_dim: 128,
        vocab_size: 1024,
        active_lm_head_vocab: 1024,
        max_position_embeddings: MAX_CTX as u32,
        mixer: xedeek_core::TokenMixerConfig {
            global_attn_stride: 2,
            swa_window_size: 64,
            qk_clip: 1.0,
            rel_pos_clip: 1.0,
            ..Default::default()
        },
        residual: xedeek_core::ResidualConfig {
            loop_start_layer: 1,
            loop_end_layer: 3,
            loop_count: 2,
            attnres_block_size: 2,
            final_logit_softcap: 30.0,
            ..Default::default()
        },
        moe: xedeek_core::MoeConfig {
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 256,
            route_scale: 1.0,
            swiglu_gate_cap: 7.0,
            swiglu_up_cap: 7.0,
            ..Default::default()
        },
        ..ModelConfig::default()
    }
}

#[derive(Clone, Copy)]
struct SyntheticLinear {
    quant: WeightQuant,
    w: ArenaAlloc,
    s: ArenaAlloc,
    rows: i32,
    cols: i32,
}

impl SyntheticLinear {
    fn reserve(arena: &mut DeviceArena, quant: WeightQuant, rows: usize, cols: usize) -> Self {
        Self {
            quant,
            w: arena.reserve(quant.qweight_bytes(rows, cols)).unwrap(),
            s: arena.reserve(quant.scale_bytes(rows, cols)).unwrap(),
            rows: rows as i32,
            cols: cols as i32,
        }
    }

    fn resolve(self, arena: &DeviceArena) -> LinearWeight {
        LinearWeight {
            quant: self.quant,
            w: DevSlice::from_alloc(arena, self.w).unwrap(),
            s: DevSlice::from_alloc(arena, self.s).unwrap(),
            global_scale: 1.0,
            out_features: self.rows,
            in_features: self.cols,
        }
    }
}

struct SyntheticInklingLayer {
    attn_norm: ArenaAlloc,
    k_in_norm: Option<ArenaAlloc>,
    v_in_norm: Option<ArenaAlloc>,
    sconv_w_static: ArenaAlloc,
    k_sconv_w: ArenaAlloc,
    v_sconv_w: ArenaAlloc,
    k_sconv_proj: Option<ArenaAlloc>,
    v_sconv_proj: Option<ArenaAlloc>,
    mlp_sconv_w: ArenaAlloc,
    qkv: SyntheticLinear,
    wk: SyntheticLinear,
    wv: SyntheticLinear,
    q_clip_scale: ArenaAlloc,
    rel_clip_scale: ArenaAlloc,
    rel_bias: ArenaAlloc,
    o_proj: SyntheticLinear,
    mlp_norm: ArenaAlloc,
    router_w: ArenaAlloc,
    router_bias: ArenaAlloc,
    experts_quant: ExpertQuant,
    gu_qw: ArenaAlloc,
    gu_sc: ArenaAlloc,
    gu_gs: Option<ArenaAlloc>,
    dn_qw: ArenaAlloc,
    dn_sc: ArenaAlloc,
    dn_gs: Option<ArenaAlloc>,
    attnres_q: Option<ArenaAlloc>,
    mlp_query: ArenaAlloc,
    ctrl_w_down: Option<ArenaAlloc>,
    ctrl_w_up_forget: Option<ArenaAlloc>,
    ctrl_w_up_gain: Option<ArenaAlloc>,
}

impl SyntheticInklingLayer {
    fn reserve(
        wa: &mut DeviceArena,
        cfg: &ModelConfig,
        l: usize,
        qrgs_rows: usize,
        (q_dim, kv_dim): (usize, usize),
    ) -> Self {
        let (h, ne, inter, rank) = (
            cfg.hidden_size as usize,
            cfg.moe.num_experts as usize,
            cfg.moe.moe_intermediate_size as usize,
            INKLING_CROSS_PASS_RANK as usize,
        );
        let is_global = (l + 1).is_multiple_of(cfg.mixer.global_attn_stride as usize);
        let is_loop =
            l >= cfg.residual.loop_start_layer as usize && l < cfg.residual.loop_end_layer as usize;
        let experts_quant = if l.is_multiple_of(2) {
            ExpertQuant::W4A16G128
        } else {
            ExpertQuant::Nvfp4G16
        };
        let lens = ExpertByteLens::compute(experts_quant, experts_quant, h, inter);
        Self {
            attn_norm: wa.reserve(h * 4).unwrap(),
            k_in_norm: is_global.then(|| wa.reserve(h * 4).unwrap()),
            v_in_norm: is_global.then(|| wa.reserve(h * 4).unwrap()),
            sconv_w_static: wa.reserve(4 * h * 4).unwrap(),
            k_sconv_w: wa.reserve(4 * kv_dim * 4).unwrap(),
            v_sconv_w: wa.reserve(4 * kv_dim * 4).unwrap(),
            k_sconv_proj: is_global.then(|| wa.reserve(32 * h * 2).unwrap()),
            v_sconv_proj: is_global.then(|| wa.reserve(32 * h * 2).unwrap()),
            mlp_sconv_w: wa.reserve(4 * h * 4).unwrap(),
            qkv: SyntheticLinear::reserve(wa, WeightQuant::W4A16G128, qrgs_rows, h),
            wk: SyntheticLinear::reserve(wa, WeightQuant::W4A16G128, kv_dim, h),
            wv: SyntheticLinear::reserve(wa, WeightQuant::W4A16G128, kv_dim, h),
            q_clip_scale: wa.reserve(cfg.num_attention_heads as usize * 4).unwrap(),
            rel_clip_scale: wa.reserve(cfg.num_attention_heads as usize * 4).unwrap(),
            rel_bias: wa.reserve(D_REL * REL_BUCKETS * 2).unwrap(),
            o_proj: SyntheticLinear::reserve(wa, WeightQuant::W4A16G128, h, q_dim),
            mlp_norm: wa.reserve(h * 4).unwrap(),
            router_w: wa.reserve(ne * h * 2).unwrap(),
            router_bias: wa.reserve(ne * 4).unwrap(),
            experts_quant,
            gu_qw: wa.reserve(ne * lens.gu_qw).unwrap(),
            gu_sc: wa.reserve(ne * lens.gu_sc).unwrap(),
            gu_gs: (experts_quant == ExpertQuant::Nvfp4G16).then(|| wa.reserve(ne * 8).unwrap()),
            dn_qw: wa.reserve(ne * lens.dn_qw).unwrap(),
            dn_sc: wa.reserve(ne * lens.dn_sc).unwrap(),
            dn_gs: (experts_quant == ExpertQuant::Nvfp4G16).then(|| wa.reserve(ne * 4).unwrap()),
            attnres_q: (l > 0).then(|| wa.reserve(h * 4).unwrap()),
            mlp_query: wa.reserve(h * 4).unwrap(),
            ctrl_w_down: is_loop.then(|| wa.reserve(4 * rank * (2 * h) * 2).unwrap()),
            ctrl_w_up_forget: is_loop.then(|| wa.reserve(4 * rank * h * 2).unwrap()),
            ctrl_w_up_gain: is_loop.then(|| wa.reserve(4 * rank * h * 2).unwrap()),
        }
    }

    fn resolve(self, wa: &DeviceArena) -> InklingLayerWeights {
        let s = |a: ArenaAlloc| DevSlice::from_alloc(wa, a).unwrap();
        let opt = |a: Option<ArenaAlloc>| a.map_or(DevSlice::null(), s);
        InklingLayerWeights {
            in_norms: [s(self.attn_norm), opt(self.k_in_norm), opt(self.v_in_norm)],
            sconv: [
                s(self.sconv_w_static),
                s(self.k_sconv_w),
                s(self.v_sconv_w),
                opt(self.k_sconv_proj),
                opt(self.v_sconv_proj),
                s(self.mlp_sconv_w),
            ],
            qkv: self.qkv.resolve(wa),
            wk: self.wk.resolve(wa),
            wv: self.wv.resolve(wa),
            q_clip_scale: s(self.q_clip_scale),
            rel_clip_scale: s(self.rel_clip_scale),
            rel_bias: s(self.rel_bias),
            rel_buckets: REL_BUCKETS as i32,
            d_rel_proj: D_REL as i32,
            o_proj: self.o_proj.resolve(wa),
            mlp_norm: s(self.mlp_norm),
            router_w: s(self.router_w),
            router_bias: s(self.router_bias),
            experts_quant: self.experts_quant,
            experts: HotExpertSlices {
                gu_qw: s(self.gu_qw),
                gu_sc: s(self.gu_sc),
                gu_gs: opt(self.gu_gs),
                dn_qw: s(self.dn_qw),
                dn_sc: s(self.dn_sc),
                dn_gs: opt(self.dn_gs),
            },
            attnres_q: opt(self.attnres_q),
            mlp_query: s(self.mlp_query),
            ctrl: [
                opt(self.ctrl_w_down),
                opt(self.ctrl_w_up_forget),
                opt(self.ctrl_w_up_gain),
            ],
        }
    }
}

struct SyntheticInklingHarness {
    cfg: ModelConfig,
    weight_arena: DeviceArena,
    _kv_arena: DeviceArena,
    ws_arena: DeviceArena,
    globals: InklingGlobals,
    layers: Vec<InklingLayerWeights>,
    visits: Vec<InklingVisit>,
    ws: InklingWorkspace,
}

impl SyntheticInklingHarness {
    fn build(sink: &mut RecordingComputeSink) -> Self {
        let cfg = inkling_cfg();
        let plan = ModelPlan::from_config(&cfg).expect("ModelPlan::from_config");
        assert_eq!(plan.route(), EngineRoute::InklingSoL);

        let schedule = inkling_visit_schedule(&plan, MAX_CTX);
        assert_eq!(schedule.len(), 6);

        let (n_heads, q_dim, kv_dim) = (
            cfg.num_attention_heads as usize,
            cfg.q_dim() as usize,
            cfg.kv_dim() as usize,
        );
        let qrgs_rows = q_dim + n_heads * D_REL + q_dim + n_heads.div_ceil(16) * 16;

        let mut kv_planner = ArenaPlanner::default_arena();
        let kv_plans: Vec<_> = schedule
            .iter()
            .map(|&(_, _, _, slots)| {
                kv_planner
                    .reserve_layout::<InklingKvLayerSlices>(inkling_kv_spec(&cfg, slots))
                    .unwrap()
            })
            .collect();
        let kv_base = sink
            .alloc("inkling_kv", kv_planner.total_reserved_bytes() as u64)
            .unwrap();
        let kv_mat = kv_planner.materialize_synthetic(kv_base).unwrap();
        let kv_slices = kv_mat
            .resolve_vec::<InklingKvLayerSlices>(kv_plans)
            .unwrap();

        let mut ws_planner = ArenaPlanner::default_arena();
        let ws_plan =
            InklingWorkspace::plan(&mut ws_planner, inkling_ws_spec(&cfg, MAX_M, qrgs_rows))
                .unwrap();
        let ring_spec = inkling_ring_spec(&cfg);
        let ring_plans: Vec<_> = (0..schedule.len())
            .map(|_| {
                ws_planner
                    .reserve_layout::<InklingVisitRingSlices>(ring_spec)
                    .unwrap()
            })
            .collect();
        let ws_base = sink
            .alloc("inkling_ws", ws_planner.total_reserved_bytes() as u64)
            .unwrap();
        let ws_mat = ws_planner.materialize_synthetic(ws_base).unwrap();
        let ws = ws_mat.resolve_layout::<InklingWorkspace>(ws_plan).unwrap();
        let ring_slices = ws_mat
            .resolve_vec::<InklingVisitRingSlices>(ring_plans)
            .unwrap();

        let visits = schedule
            .into_iter()
            .zip(kv_slices)
            .zip(ring_slices)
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

        let (weight_arena, globals, layers) =
            Self::build_weights(&cfg, qrgs_rows, (q_dim, kv_dim), sink);
        Self {
            cfg,
            weight_arena,
            _kv_arena: kv_mat.into_arena(),
            ws_arena: ws_mat.into_arena(),
            globals,
            layers,
            visits,
            ws,
        }
    }

    fn build_weights(
        cfg: &ModelConfig,
        qrgs_rows: usize,
        dims: (usize, usize),
        sink: &mut RecordingComputeSink,
    ) -> (DeviceArena, InklingGlobals, Vec<InklingLayerWeights>) {
        let (h, vocab) = (cfg.hidden_size as usize, cfg.active_lm_head_vocab as usize);
        let loop_len = (cfg.residual.loop_end_layer - cfg.residual.loop_start_layer) as usize;
        let mut wa = DeviceArena::new();
        let a_embed_norm = wa.reserve(h * 4).unwrap();
        let a_output_q = wa.reserve(h * 4).unwrap();
        let a_cp_q = wa.reserve(2 * loop_len * h * 4).unwrap();
        let a_cp_kv_q = wa.reserve(2 * loop_len * h * 4).unwrap();
        let a_final_norm = wa.reserve(h * 4).unwrap();
        let a_lm_head = SyntheticLinear::reserve(&mut wa, WeightQuant::W4A16G128, vocab, h);

        let layer_plans: Vec<_> = (0..cfg.num_hidden_layers as usize)
            .map(|l| SyntheticInklingLayer::reserve(&mut wa, cfg, l, qrgs_rows, dims))
            .collect();

        let w_base = sink
            .alloc("inkling_weights", wa.total_reserved_bytes() as u64)
            .unwrap();
        wa.materialize_synthetic(w_base).unwrap();
        let s = |a: ArenaAlloc| DevSlice::from_alloc(&wa, a).unwrap();

        let globals = InklingGlobals {
            d_embed_norm: s(a_embed_norm),
            d_output_query: s(a_output_q),
            d_cross_pass_q: s(a_cp_q),
            d_cross_pass_kv_q: s(a_cp_kv_q),
            d_final_norm: s(a_final_norm),
            lm_head: a_lm_head.resolve(&wa),
        };
        let layers = layer_plans.into_iter().map(|p| p.resolve(&wa)).collect();
        (wa, globals, layers)
    }

    fn run(
        &mut self,
        catalog: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        m: usize,
        pos_start: usize,
        lm_mode: BatchLmMode,
    ) -> Result<(), EngineError> {
        let mut ctx = InklingForwardCtx {
            catalog,
            cfg: &self.cfg,
            attnres_block_size: self.cfg.residual.attnres_block_size as usize,
            weight_arena: &self.weight_arena,
            ws_arena: &mut self.ws_arena,
            globals: self.globals,
            layers: &self.layers,
            ws: &self.ws,
            moe_top_p: 1.0,
            moe_min_k: self.cfg.moe.num_experts_per_tok as usize,
        };
        dispatch_inkling_forward(&self.visits, &mut ctx, sink, (m, pos_start), lm_mode)
    }
}

#[test]
fn inkling_m1_decode_dispatches_looped_controllers_mixed_moe_and_lm_head_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticInklingHarness::build(&mut sink);

    h.run(
        &cat,
        &mut sink,
        1,
        12,
        BatchLmMode::LastOnly {
            write_logits_f32: true,
        },
    )
    .unwrap();

    // 6 visits (3 local W4A16, 3 global NVFP4): 12 visit depth_norms + 1 prior_last + 1 final = 14
    assert_eq!(sink.launches_matching("inkling_depth_norm").len(), 14);
    // Pass 1 covers 2 loop layers * 2 controllers (attn 3-stream + moe 1-stream) = 4 controller_v2
    assert_eq!(sink.launches_matching("inkling_controller_v2").len(), 4);
    assert_eq!(sink.launches_matching("controller_v2_tail_2304").len(), 12);
    assert_eq!(sink.launches_matching("inkling_qrgs_kv_w4a16").len(), 6);
    assert_eq!(
        sink.launches_matching("inkling_attn_prep_store_q8_implILb0EE")
            .len(),
        3
    );
    assert_eq!(
        sink.launches_matching("inkling_attn_prep_store_q8_implILb1EE")
            .len(),
        3
    );
    assert_eq!(sink.launches_matching("inkling_attn_decode_q8").len(), 6);
    assert_eq!(sink.launches_matching("inkling_o_proj_sconv_res").len(), 6);
    // 2 stages per router call * 6 visits = 12
    assert_eq!(sink.launches_matching("inkling_moe_router_topk").len(), 12);
    // Mixed experts: 3 W4A16 visits + 3 NVFP4 visits
    assert_eq!(
        sink.launches_matching("inkling_moe_gate_up_swiglu").len(),
        3
    );
    assert_eq!(
        sink.launches_matching("inkling_moe_down_sconv_res").len(),
        3
    );
    assert_eq!(sink.launches_matching("moe_nvfp4_gate_up_swiglu").len(), 3);
    assert_eq!(sink.launches_matching("moe_nvfp4_down_sconv_res").len(), 3);
    // 2-stage softcap argmax
    assert_eq!(
        sink.launches_matching("inkling_f16_softcap_argmax").len(),
        2
    );
}

#[test]
fn inkling_m4_verify_dispatches_batch_hot_meta_swa_verify_and_grouped_moe_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticInklingHarness::build(&mut sink);

    h.run(
        &cat,
        &mut sink,
        4,
        12,
        BatchLmMode::LastOnly {
            write_logits_f32: false,
        },
    )
    .unwrap();

    assert_eq!(sink.launches_matching("inkling_controller_v2").len(), 4);
    assert_eq!(sink.launches_matching("controller_v2_tail_2304").len(), 12);
    assert_eq!(sink.launches_matching("inkling_attn_verify_q8").len(), 6);
    assert_eq!(sink.launches_matching("inkling_attn_decode_q8").len(), 0);
    // 2 batched sconv_res per visit (attn + moe) * 6 visits = 12
    assert_eq!(
        sink.launches_matching("inkling_sconv_res_batched").len(),
        12
    );
    assert_eq!(
        sink.launches_matching("moe_build_batch_hot_meta_dev").len(),
        6
    );
    assert_eq!(
        sink.launches_matching("moe_build_prefill_hot_meta_dev")
            .len(),
        0
    );
    // Mixed grouped MoE: 3 W4A16 + 3 NVFP4
    assert_eq!(
        sink.launches_matching("moe_gate_up_swiglu_grouped").len(),
        3
    );
    assert_eq!(
        sink.launches_matching("moe_nvfp4_gate_up_swiglu_grouped")
            .len(),
        3
    );
    assert_eq!(
        sink.launches_matching("inkling_f16_softcap_argmax").len(),
        2
    );
}

#[test]
fn inkling_m16_prefill_dispatches_prefill_hot_meta_and_skips_lm_head_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticInklingHarness::build(&mut sink);

    h.run(&cat, &mut sink, 16, 0, BatchLmMode::Skip).unwrap();

    // 12 visit depth_norms + 1 prior_last (no final LM head) = 13
    assert_eq!(sink.launches_matching("inkling_depth_norm").len(), 13);
    assert_eq!(sink.launches_matching("inkling_attn_verify_q8").len(), 6);
    assert_eq!(
        sink.launches_matching("moe_build_prefill_hot_meta_dev")
            .len(),
        6
    );
    assert_eq!(
        sink.launches_matching("moe_build_batch_hot_meta_dev").len(),
        0
    );
    assert_eq!(
        sink.launches_matching("inkling_f16_softcap_argmax").len(),
        0
    );
}

#[test]
fn inkling_strict_sink_rejects_unregistered_pointer_and_rotated_ws_arena() {
    let (cat, mut sink, has_real_pack) = open_offline_catalog_and_sink();
    let mut h = SyntheticInklingHarness::build(&mut sink);

    h.run(
        &cat,
        &mut sink,
        1,
        0,
        BatchLmMode::LastOnly {
            write_logits_f32: false,
        },
    )
    .unwrap();
    assert_eq!(
        has_real_pack,
        resolve_pack_path(&resolve_kernels_path()).is_some_and(|p| p.is_file())
    );

    // 1. Corrupting a direct pointer (ws.d_qrgs) outside registered ranges must be rejected.
    let saved_qrgs = h.ws.d_qrgs;
    h.ws.d_qrgs = DevSlice::from_raw_test_addr(0xDEAD_BEEF_0000);
    let err = h
        .run(&cat, &mut sink, 1, 0, BatchLmMode::Skip)
        .expect_err("strict sink must reject unregistered pointer");
    assert!(err.to_string().contains("outside all"));
    h.ws.d_qrgs = saved_qrgs;

    // 2. Rotating ws_arena invalidates ArenaId on stale DevSlice handles before any launch.
    let before_stale = sink.launch_count();
    h.ws_arena.reset().unwrap();
    let _ = h.ws_arena.reserve(4096).unwrap();
    let fresh_base = sink.alloc("inkling_ws_rotated", 4096).unwrap();
    h.ws_arena.materialize_synthetic(fresh_base).unwrap();
    let stale_err = h
        .run(&cat, &mut sink, 1, 0, BatchLmMode::Skip)
        .expect_err("rotated ArenaId must reject stale DevSlice handles");
    assert!(stale_err.to_string().contains("arena"));
    assert_eq!(sink.launch_count(), before_stale);
}
