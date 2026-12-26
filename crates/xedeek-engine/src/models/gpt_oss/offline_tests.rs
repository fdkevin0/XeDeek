//! Offline [`RecordingComputeSink`] tests for [`super::GptOssTarget`] exercising the exact
//! production [`super::forward::dispatch_gpt_oss_layers`] path against real `.ze_info` schemas
//! when `xedeek_acm_g10.zebin_pack` is available (or `KernelCatalog::mock_all()` in CI).

use xedeek_core::arch::{EngineRoute, ModelPlan};
use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_l0::{
    resolve_kernels_path, resolve_pack_path, ArenaAlloc, DeviceArena, KernelCatalog,
    RecordingComputeSink,
};

use crate::arena_upload::{ArenaLayout, ArenaPlanner};
use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::models::causal::open_offline_catalog_and_sink;
use crate::moe::HotExpertSlices;
use crate::EngineError;

use super::forward::{dispatch_gpt_oss_layers, GptOssStaticAddrs};
use super::{
    gpt_oss_layer_window, gpt_oss_ws_spec, GptOssAttnWindow, GptOssKvLayerSlices,
    GptOssKvLayerSpec, GptOssLayer, GptOssWsSlices, GPT_OSS_HEAD_DIM, GPT_OSS_KV_PAGE_TOKENS,
};

const MAX_CTX: usize = 256;
const MAX_M: usize = 16;

fn gpt_oss_cfg() -> ModelConfig {
    ModelConfig {
        family: ModelFamily::GptOssMoe,
        num_hidden_layers: 2,
        // 320 is 64-aligned but not 128-aligned -> pad_k = 384 > hidden exercises BOTH
        // the `d_norm_pad_m1` fast path at M=1 and `zero_pad_rows_f16` at M=16.
        hidden_size: 320,
        intermediate_size: 256,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: GPT_OSS_HEAD_DIM as u32,
        vocab_size: 1024,
        active_lm_head_vocab: 1024,
        max_position_embeddings: MAX_CTX as u32,
        mixer: xedeek_core::TokenMixerConfig {
            swa_window_size: 128,
            global_attn_stride: 2,
            ..Default::default()
        },
        moe: xedeek_core::MoeConfig {
            moe_intermediate_size: 256,
            num_experts: 8,
            num_experts_per_tok: 2,
            swiglu_limit: 7.0,
            ..Default::default()
        },
        ..ModelConfig::default()
    }
}

struct SyntheticLayerAllocs {
    input_ln: ArenaAlloc,
    post_ln: ArenaAlloc,
    qkv_w: ArenaAlloc,
    qkv_s: ArenaAlloc,
    qkv_bias: ArenaAlloc,
    o_w: ArenaAlloc,
    o_s: ArenaAlloc,
    o_bias: ArenaAlloc,
    sinks: ArenaAlloc,
    router_w: ArenaAlloc,
    router_bias: ArenaAlloc,
    gu_qw: ArenaAlloc,
    gu_sc: ArenaAlloc,
    gu_bias: ArenaAlloc,
    dn_qw: ArenaAlloc,
    dn_sc: ArenaAlloc,
    dn_bias: ArenaAlloc,
    window: GptOssAttnWindow,
}

struct SyntheticGptOssHarness {
    cfg: ModelConfig,
    pad_k: usize,
    weight_arena: DeviceArena,
    _kv_arena: DeviceArena,
    ws_arena: DeviceArena,
    ws: GptOssWsSlices,
    layers: Vec<GptOssLayer>,
    addrs: GptOssStaticAddrs,
}

impl SyntheticGptOssHarness {
    fn build(sink: &mut RecordingComputeSink) -> Self {
        let cfg = gpt_oss_cfg();
        let plan = ModelPlan::from_config(&cfg).expect("ModelPlan::from_config");
        assert_eq!(plan.route(), EngineRoute::GptOssSpecialized);
        let pad_k = (cfg.hidden_size as usize).next_multiple_of(128);
        assert!(pad_k > cfg.hidden_size as usize);
        let full_pages = MAX_CTX.div_ceil(GPT_OSS_KV_PAGE_TOKENS);
        let swa_pages = (cfg.mixer.swa_window_size as usize + 512).div_ceil(GPT_OSS_KV_PAGE_TOKENS);
        let swa_ring_cap = (swa_pages * GPT_OSS_KV_PAGE_TOKENS) as i32;
        let windows: Vec<_> = plan
            .layers
            .iter()
            .map(|lp| gpt_oss_layer_window(lp, swa_ring_cap).unwrap())
            .collect();
        assert!(matches!(windows[0], GptOssAttnWindow::Sliding { .. }));
        assert_eq!(windows[1], GptOssAttnWindow::Full);

        let mut ws_planner = ArenaPlanner::default_arena();
        let ws_plan = GptOssWsSlices::plan(&mut ws_planner, gpt_oss_ws_spec(&cfg, pad_k, MAX_M))
            .expect("plan gpt_oss workspace");
        let ws_base = sink
            .alloc("gpt_oss_ws", ws_planner.total_reserved_bytes() as u64)
            .unwrap();
        let ws_mat = ws_planner.materialize_synthetic(ws_base).unwrap();
        let ws = ws_mat.resolve_layout::<GptOssWsSlices>(ws_plan).unwrap();

        let (kv_arena, kv_layers) = Self::build_kv(&cfg, &windows, full_pages, swa_pages, sink);
        let (weight_arena, layers) = Self::build_weights(&cfg, &windows, kv_layers, pad_k, sink);
        let rope_b = (MAX_CTX * (GPT_OSS_HEAD_DIM / 2) * 2) as u64;
        let addrs = GptOssStaticAddrs {
            rope_cos: sink.alloc("gpt_oss_rope_cos", rope_b).unwrap(),
            rope_sin: sink.alloc("gpt_oss_rope_sin", rope_b).unwrap(),
            page_table: sink
                .alloc("gpt_oss_page_table", (full_pages * 4).max(64) as u64)
                .unwrap(),
            slot_table: sink
                .alloc(
                    "gpt_oss_slot_table",
                    (cfg.moe.num_experts as usize * 2).max(64) as u64,
                )
                .unwrap(),
        };
        Self {
            cfg,
            pad_k,
            weight_arena,
            _kv_arena: kv_arena,
            ws_arena: ws_mat.into_arena(),
            ws,
            layers,
            addrs,
        }
    }

    fn build_kv(
        cfg: &ModelConfig,
        windows: &[GptOssAttnWindow],
        full_pages: usize,
        swa_pages: usize,
        sink: &mut RecordingComputeSink,
    ) -> (DeviceArena, Vec<GptOssKvLayerSlices>) {
        let mut kv_planner = ArenaPlanner::default_arena();
        let kv_plans: Vec<_> = windows
            .iter()
            .map(|&w| {
                let pages = match w {
                    GptOssAttnWindow::Sliding { .. } => swa_pages,
                    GptOssAttnWindow::Full => full_pages,
                };
                let sc = pages * cfg.num_key_value_heads as usize * GPT_OSS_KV_PAGE_TOKENS;
                kv_planner
                    .reserve_layout::<GptOssKvLayerSlices>(GptOssKvLayerSpec {
                        k_pages: sc * GPT_OSS_HEAD_DIM,
                        k_scales: sc * 2,
                        v_pages: sc * GPT_OSS_HEAD_DIM,
                        v_scales: sc * 2,
                    })
                    .unwrap()
            })
            .collect();
        let kv_base = sink
            .alloc("gpt_oss_kv", kv_planner.total_reserved_bytes() as u64)
            .unwrap();
        let kv_mat = kv_planner.materialize_synthetic(kv_base).unwrap();
        let kv_layers = kv_mat.resolve_vec::<GptOssKvLayerSlices>(kv_plans).unwrap();
        (kv_mat.into_arena(), kv_layers)
    }

    fn build_weights(
        cfg: &ModelConfig,
        windows: &[GptOssAttnWindow],
        kv_layers: Vec<GptOssKvLayerSlices>,
        pad_k: usize,
        sink: &mut RecordingComputeSink,
    ) -> (DeviceArena, Vec<GptOssLayer>) {
        let (h, inter, q_dim, qkv_dim, n_heads, num_e) = (
            cfg.hidden_size as usize,
            cfg.moe.moe_intermediate_size as usize,
            cfg.q_dim() as usize,
            cfg.qkv_dim() as usize,
            cfg.num_attention_heads as usize,
            cfg.moe.num_experts as usize,
        );
        let lens = ExpertByteLens::compute(ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32, h, inter);
        let q = WeightQuant::Q8G128;
        let mut weight_arena = DeviceArena::new();
        let allocs: Vec<_> = windows
            .iter()
            .map(|&window| SyntheticLayerAllocs {
                input_ln: weight_arena.reserve(h * 4).unwrap(),
                post_ln: weight_arena.reserve(h * 4).unwrap(),
                qkv_w: weight_arena
                    .reserve(q.qweight_bytes(qkv_dim, pad_k))
                    .unwrap(),
                qkv_s: weight_arena.reserve(q.scale_bytes(qkv_dim, pad_k)).unwrap(),
                qkv_bias: weight_arena.reserve(qkv_dim * 2).unwrap(),
                o_w: weight_arena.reserve(q.qweight_bytes(h, q_dim)).unwrap(),
                o_s: weight_arena.reserve(q.scale_bytes(h, q_dim)).unwrap(),
                o_bias: weight_arena.reserve(h * 2).unwrap(),
                sinks: weight_arena.reserve(n_heads * 4).unwrap(),
                router_w: weight_arena.reserve(num_e * h * 2).unwrap(),
                router_bias: weight_arena.reserve(num_e * 2).unwrap(),
                gu_qw: weight_arena.reserve(num_e * lens.gu_qw).unwrap(),
                gu_sc: weight_arena.reserve(num_e * lens.gu_sc).unwrap(),
                gu_bias: weight_arena.reserve(num_e * 2 * inter * 2).unwrap(),
                dn_qw: weight_arena.reserve(num_e * lens.dn_qw).unwrap(),
                dn_sc: weight_arena.reserve(num_e * lens.dn_sc).unwrap(),
                dn_bias: weight_arena.reserve(num_e * h * 2).unwrap(),
                window,
            })
            .collect();
        let w_base = sink
            .alloc(
                "gpt_oss_weights",
                weight_arena.total_reserved_bytes() as u64,
            )
            .unwrap();
        weight_arena.materialize_synthetic(w_base).unwrap();
        let s = |a: ArenaAlloc| DevSlice::from_alloc(&weight_arena, a).unwrap();
        let layers = allocs
            .into_iter()
            .zip(kv_layers)
            .map(|(a, kv)| GptOssLayer {
                input_ln: s(a.input_ln),
                post_ln: s(a.post_ln),
                qkv: LinearWeight {
                    quant: q,
                    w: s(a.qkv_w),
                    s: s(a.qkv_s),
                    global_scale: 1.0,
                    out_features: qkv_dim as i32,
                    in_features: pad_k as i32,
                },
                qkv_bias: s(a.qkv_bias),
                o_proj: LinearWeight {
                    quant: q,
                    w: s(a.o_w),
                    s: s(a.o_s),
                    global_scale: 1.0,
                    out_features: h as i32,
                    in_features: q_dim as i32,
                },
                o_bias: s(a.o_bias),
                sinks: s(a.sinks),
                router_w: s(a.router_w),
                router_bias: s(a.router_bias),
                experts: HotExpertSlices {
                    gu_qw: s(a.gu_qw),
                    gu_sc: s(a.gu_sc),
                    gu_gs: DevSlice::null(),
                    dn_qw: s(a.dn_qw),
                    dn_sc: s(a.dn_sc),
                    dn_gs: DevSlice::null(),
                },
                experts_gu_bias: s(a.gu_bias),
                experts_dn_bias: s(a.dn_bias),
                window: a.window,
                kv,
            })
            .collect();
        (weight_arena, layers)
    }

    fn run(
        &mut self,
        catalog: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        m: usize,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        dispatch_gpt_oss_layers(
            catalog,
            sink,
            &self.cfg,
            (&self.weight_arena, &mut self.ws_arena),
            (&self.layers, &self.ws, self.addrs),
            (self.pad_k, MAX_M, m, pos_start),
        )
    }
}

#[test]
fn gpt_oss_m1_decode_uses_pad_m1_and_dispatches_sink_decode_and_mxfp4_m1_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticGptOssHarness::build(&mut sink);

    h.run(&cat, &mut sink, 1, 12).unwrap();

    // Per layer: rmsnorm(->pad_m1) + qkv + qkv_bias_rope_kvwrite_64 + gqa64_sink_decode + o_proj
    //            + rmsnorm + gpt_oss_router_topk + mxfp4_m1_gu + mxfp4_m1_dn = 9 -> 18 total
    assert_eq!(sink.launch_count(), 18);
    assert_eq!(sink.launches_matching("zero_pad_rows_f16").len(), 0);
    assert_eq!(sink.launches_matching("qkv_bias_rope_kvwrite_64").len(), 2);
    assert_eq!(sink.launches_matching("gqa64_sink_decode").len(), 2);
    assert_eq!(sink.launches_matching("gqa64_sink_prefill").len(), 0);
    assert_eq!(sink.launches_matching("gpt_oss_router_topk").len(), 2);
    assert_eq!(
        sink.launches_matching("moe_mxfp4_gate_up_swiglu_impl")
            .len(),
        2
    );
    assert_eq!(sink.launches_matching("moe_mxfp4_down_accum_impl").len(), 2);
}

#[test]
fn gpt_oss_m16_prefill_dispatches_zero_pad_sink_prefill_and_grouped_mxfp4_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticGptOssHarness::build(&mut sink);

    h.run(&cat, &mut sink, 16, 0).unwrap();

    // Per layer: rmsnorm + zero_pad_rows_f16 + qkv + qkv_bias_rope_kvwrite_64 + gqa64_sink_prefill
    //            + o_proj + rmsnorm + gpt_oss_router_topk + prefill_hot_meta
    //            + mxfp4_gu_grouped + mxfp4_dn_grouped_stage1 + down_reduce = 12 -> 24 total
    assert_eq!(sink.launch_count(), 24);
    assert_eq!(sink.launches_matching("zero_pad_rows_f16").len(), 2);
    assert_eq!(sink.launches_matching("gqa64_sink_prefill").len(), 2);
    assert_eq!(sink.launches_matching("gqa64_sink_decode").len(), 0);
    assert_eq!(sink.launches_matching("gpt_oss_router_topk").len(), 2);
    assert_eq!(sink.launches_matching("prefill_hot_meta").len(), 2);
    assert_eq!(
        sink.launches_matching("moe_mxfp4_gate_up_swiglu_grouped")
            .len(),
        2
    );
    assert_eq!(
        sink.launches_matching("moe_mxfp4_down_grouped_xmx_stage1")
            .len(),
        2
    );
    assert_eq!(sink.launches_matching("down_reduce").len(), 2);
}

#[test]
fn gpt_oss_strict_sink_rejects_unregistered_pointer_and_rotated_ws_arena() {
    let (cat, mut sink, has_real_pack) = open_offline_catalog_and_sink();
    let mut h = SyntheticGptOssHarness::build(&mut sink);

    h.run(&cat, &mut sink, 1, 0).unwrap();
    assert_eq!(sink.launch_count(), 18);
    assert_eq!(
        has_real_pack,
        resolve_pack_path(&resolve_kernels_path()).is_some_and(|p| p.is_file())
    );

    // 1. Corrupting a direct pointer (d_router_ids) outside registered ranges must fail.
    let saved_ids = h.ws.d_router_ids;
    h.ws.d_router_ids = DevSlice::from_raw_test_addr(0xDEAD_BEEF_0000);
    let err = h
        .run(&cat, &mut sink, 1, 0)
        .expect_err("strict sink must reject unregistered pointer");
    assert!(err.to_string().contains("outside all"));
    h.ws.d_router_ids = saved_ids;

    // 2. Rotating ws_arena invalidates ArenaId on stale DevSlice handles before any launch.
    let before_stale = sink.launch_count();
    h.ws_arena.reset().unwrap();
    let _ = h.ws_arena.reserve(4096).unwrap();
    let fresh_base = sink.alloc("gpt_oss_ws_rotated", 4096).unwrap();
    h.ws_arena.materialize_synthetic(fresh_base).unwrap();
    let stale_err = h
        .run(&cat, &mut sink, 1, 0)
        .expect_err("rotated ArenaId must reject stale DevSlice handles");
    assert!(stale_err.to_string().contains("arena"));
    assert_eq!(sink.launch_count(), before_stale);
}
