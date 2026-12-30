use xedeek_core::arch::{
    AttnWindow, ChannelMixerSpec, CoreDims, LayerPlan, ModelPlan, ModelQuantSpec, ResidualSpec,
    RopeSpec, ScheduleSpec, TensorNamingSpec, TokenMixerSpec,
};
use xedeek_core::{AttnGateType, ModelConfig, MtpConfig, TensorDType};
use xedeek_gpu::RecordingComputeSink;

use super::{
    RingGeom, RollbackKind, SnapshotMask, SpecRollbackPlan, StateKind, StateLayout,
    DEFAULT_SCONV_RING_SLOTS,
};
use crate::prefix_cache::RewindKeepConfig;

fn gqa_mixer(
    n_kv_heads: u32,
    head_dim: u32,
    window: AttnWindow,
    qsa_indexer: bool,
) -> TokenMixerSpec {
    TokenMixerSpec::Gqa {
        n_heads: 16,
        n_kv_heads,
        head_dim,
        qk_norm: true,
        attn_bias: false,
        has_o_bias: false,
        output_gate: AttnGateType::None,
        interleaved_q_gate: false,
        window,
        sinks: head_dim == 64,
        qsa_indexer,
        kv_source_layer: None,
    }
}

fn dense_mlp() -> ChannelMixerSpec {
    ChannelMixerSpec::DenseMlp {
        intermediate_size: 4096,
        bias: false,
    }
}

fn sparse_moe(dt: TensorDType) -> ChannelMixerSpec {
    ChannelMixerSpec::SparseMoe {
        num_experts: 64,
        top_k: 4,
        moe_intermediate_size: 1024,
        gu_dtype: dt,
        dn_dtype: dt,
        norm_topk_prob: true,
        route_scale: 1.0,
        router_use_sigmoid: false,
        n_group: 1,
        topk_group: 1,
        routed_scaling_factor: 1.0,
        shared_inter: 0,
        swiglu_gate_cap: 0.0,
        swiglu_up_cap: 0.0,
        tied_expert_layer: None,
    }
}

fn build_plan(
    layers: Vec<(TokenMixerSpec, ChannelMixerSpec)>,
    residual: ResidualSpec,
    schedule: ScheduleSpec,
    ple_layers: Vec<u32>,
    sconv_taps: u32,
    mtp_depth: u32,
) -> ModelPlan {
    ModelPlan {
        dims: CoreDims {
            hidden_size: 2048,
            ..CoreDims::default()
        },
        rope: RopeSpec::default(),
        residual,
        schedule,
        layers: layers
            .into_iter()
            .enumerate()
            .map(|(i, (token_mixer, channel_mixer))| LayerPlan {
                layer_idx: i as u32,
                token_mixer,
                channel_mixer,
            })
            .collect(),
        ple_layers,
        sconv_taps,
        mtp: MtpConfig {
            depth: mtp_depth,
            ..MtpConfig::default()
        },
        logit_softcap: None,
        quant: ModelQuantSpec::default(),
        tensor_map: TensorNamingSpec::default(),
    }
}

#[test]
fn compiled_pure_and_hybrid_gdn_derive_rewind_and_rollback() {
    let pure_plan = build_plan(
        vec![
            (gqa_mixer(4, 128, AttnWindow::Full, false), dense_mlp()),
            (gqa_mixer(4, 128, AttnWindow::Full, false), dense_mlp()),
        ],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
        0,
        0,
    );
    let pure = StateLayout::from_model_plan(&pure_plan, 1024, 4).unwrap();
    assert_eq!(pure.descriptors().len(), 3);
    assert!(pure.can_rewind_in_place(128, 1000));
    assert!(!pure.can_rewind_in_place(1001, 1000));
    assert_eq!(
        pure.speculative_rollback_plan(),
        SpecRollbackPlan::TruncateOnly
    );
    assert!(!pure.requires_pre_step_snapshot());
    assert!(RewindKeepConfig::default().allows_state_rewind(&pure, 200, 160));
    // 2 layers * 128 tok (2 pages) * (4 * (256 + 16)) = 2 * 128 * 1088 = 278_528 B; ephemeral = 0 B.
    let segs_full = pure.snapshot_segments(0, 100, SnapshotMask::Full);
    assert_eq!(segs_full.len(), 2);
    assert_eq!(
        pure.snapshot_total_bytes(0, 100, SnapshotMask::Full),
        278_528
    );
    assert_eq!(
        pure.snapshot_total_bytes(0, 100, SnapshotMask::WrappingOnly),
        0
    );

    let gdn = TokenMixerSpec::Gdn {
        n_k_heads: 16,
        n_v_heads: 32,
        head_dim: 128,
        conv_k: 4,
        gate_type: AttnGateType::Swish,
    };
    let hybrid_plan = build_plan(
        vec![
            (gdn, dense_mlp()),
            (gqa_mixer(4, 256, AttnWindow::Full, false), dense_mlp()),
        ],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
        0,
        0,
    );
    let hybrid = StateLayout::from_model_plan(&hybrid_plan, 1024, 2).unwrap();
    assert!(!hybrid.can_rewind_in_place(160, 200));
    assert!(!RewindKeepConfig::default().allows_state_rewind(&hybrid, 200, 160));
    assert_eq!(
        hybrid.speculative_rollback_plan(),
        SpecRollbackPlan::SnapshotAndReplay
    );
    assert!(hybrid.requires_pre_step_snapshot());
    assert_eq!(
        hybrid
            .snapshot_segments(1, 64, SnapshotMask::WrappingOnly)
            .len(),
        1
    );
    assert_eq!(hybrid.snapshot_segments(2, 64, SnapshotMask::Full).len(), 0);
}

#[test]
fn mla_moe_and_flash_next_derive_linear_kv_and_ping_pong_recurrent_state() {
    let mla_plan = build_plan(
        vec![
            (
                TokenMixerSpec::Mla {
                    n_heads: 20,
                    q_lora_rank: 768,
                    kv_lora_rank: 512,
                    qk_nope_head_dim: 192,
                    qk_rope_head_dim: 64,
                    v_head_dim: 256,
                },
                sparse_moe(TensorDType::W4A16G128),
            ),
            (
                TokenMixerSpec::Mla {
                    n_heads: 20,
                    q_lora_rank: 768,
                    kv_lora_rank: 512,
                    qk_nope_head_dim: 192,
                    qk_rope_head_dim: 64,
                    v_head_dim: 256,
                },
                sparse_moe(TensorDType::W4A16G128),
            ),
        ],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
        0,
        0,
    );
    let mla = StateLayout::from_model_plan(&mla_plan, 2048, 1).unwrap();
    assert!(mla.can_rewind_in_place(64, 512));
    assert_eq!(
        mla.speculative_rollback_plan(),
        SpecRollbackPlan::TruncateOnly
    );
    assert!(!mla.requires_pre_step_snapshot());
    // 2 layers * 100 tokens * 672 B/tok = 134_400 B.
    assert_eq!(
        mla.snapshot_total_bytes(0, 100, SnapshotMask::Full),
        134_400
    );
    assert_eq!(
        mla.snapshot_total_bytes(0, 100, SnapshotMask::WrappingOnly),
        0
    );

    let fn_plan = ModelPlan::from_config(&ModelConfig::qwen4_35b_a3b()).unwrap();
    let flash = StateLayout::from_model_plan(&fn_plan, 4096, 4).unwrap();
    assert!(!flash.can_rewind_in_place(128, 256));
    assert_eq!(
        flash.speculative_rollback_plan(),
        SpecRollbackPlan::PingPongSwap
    );
    assert!(!flash.requires_pre_step_snapshot());
    // 40 layers (30 GDN + 10 QSA) + 1 PLE + 1 ephemeral workspace = 42 descriptors.
    assert_eq!(flash.descriptors().len(), 42);
    assert_eq!(flash.snapshot_segments(0, 64, SnapshotMask::Full).len(), 41);
    assert_eq!(
        flash
            .snapshot_segments(0, 64, SnapshotMask::WrappingOnly)
            .len(),
        31
    );
}

#[test]
fn nemochonk_mtp_token_bias_and_gdp_pre_step_snapshots() {
    let gdp = TokenMixerSpec::Gdp {
        n_heads: 4,
        qk_head_dim: 128,
        v_head_dim: 64,
        conv_k: 4,
    };
    let nc_plan = build_plan(
        vec![
            (gdp, sparse_moe(TensorDType::Mxfp4G32)),
            (
                gqa_mixer(1, 256, AttnWindow::Full, true),
                ChannelMixerSpec::None,
            ),
        ],
        ResidualSpec::WideResidual { streams: 3 },
        ScheduleSpec::Linear,
        vec![],
        0,
        3,
    );
    let nc = StateLayout::from_model_plan(&nc_plan, 2048, 1).unwrap();
    assert!(!nc.can_rewind_in_place(100, 120));
    assert_eq!(
        nc.speculative_rollback_plan(),
        SpecRollbackPlan::PreStepSnapshots
    );
    assert!(nc.requires_pre_step_snapshot());
    // Descriptors: gdp.v0, kv.v1 (trunk DSA), mtp.dsa (token_bias = -1), workspace.ephemeral.
    assert_eq!(nc.descriptors().len(), 4);
    assert_eq!(nc.descriptors()[2].id.as_ref(), "mtp.dsa");

    // prefix_len = 0 -> 0 segments; prefix_len = 1 -> GDP + trunk DSA only (MTP DSA len = 0 -> omitted).
    // Q8_0 DSA KV (2*(256+2)=516 B) + FP16 IK (128*2=256 B) = 772 B/tok/layer.
    assert_eq!(nc.snapshot_segments(0, 0, SnapshotMask::Full).len(), 0);
    let segs_p1 = nc.snapshot_segments(0, 1, SnapshotMask::Full);
    assert_eq!(segs_p1.len(), 2);
    assert_eq!(segs_p1[1].byte_len, 772);

    // prefix_len = 100 -> trunk DSA = 100 * 772, MTP DSA = 99 * 772.
    let segs_p100 = nc.snapshot_segments(0, 100, SnapshotMask::Full);
    assert_eq!(segs_p100.len(), 3);
    assert_eq!(segs_p100[1].byte_len, 100 * 772);
    assert_eq!(segs_p100[2].byte_len, 99 * 772);
}

#[test]
fn gpt_oss_swa_ring_and_inkling_looped_sconv_swa_global_algebra() {
    let oss_plan = build_plan(
        vec![
            (
                gqa_mixer(8, 64, AttnWindow::Sliding(128), false),
                sparse_moe(TensorDType::Mxfp4G32),
            ),
            (
                gqa_mixer(8, 64, AttnWindow::Full, false),
                sparse_moe(TensorDType::Mxfp4G32),
            ),
        ],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
        0,
        0,
    );
    let oss = StateLayout::from_model_plan(&oss_plan, 4096, 1).unwrap();
    // SWA window=128 -> ring_cap = ceil((128 + 512) / 64) * 64 = 640.
    // Rewind to keep=200 intact up to high_water = (200 - 127) + 640 = 713; fails at 714.
    assert!(oss.can_rewind_in_place(200, 713));
    assert!(!oss.can_rewind_in_place(200, 714));
    assert_eq!(
        oss.speculative_rollback_plan(),
        SpecRollbackPlan::TruncateOnly
    );
    assert_eq!(
        oss.snapshot_segments(0, 200, SnapshotMask::WrappingOnly)
            .len(),
        1
    );
    assert_eq!(oss.snapshot_segments(0, 200, SnapshotMask::Full).len(), 2);

    // Looped Inkling-style: 4 physical layers with loop 1..3 x2 -> 6 visits; odd physical layers global.
    let ink_plan = build_plan(
        vec![
            (
                gqa_mixer(2, 128, AttnWindow::Sliding(64), false),
                sparse_moe(TensorDType::W4A16G128),
            ),
            (
                gqa_mixer(2, 128, AttnWindow::Full, false),
                sparse_moe(TensorDType::W4A16G128),
            ),
            (
                gqa_mixer(2, 128, AttnWindow::Sliding(64), false),
                sparse_moe(TensorDType::W4A16G128),
            ),
            (
                gqa_mixer(2, 128, AttnWindow::Full, false),
                sparse_moe(TensorDType::W4A16G128),
            ),
        ],
        ResidualSpec::AttnRes { block_size: 2 },
        ScheduleSpec::Looped {
            start: 1,
            end: 3,
            repeats: 2,
        },
        vec![],
        4,
        0,
    );
    let ink = StateLayout::from_model_plan(&ink_plan, 4096, 1).unwrap();
    // 6 logical visits: 3 local SWA + 3 global KV + 6 SConv rings + 1 ephemeral = 13 descriptors.
    assert_eq!(ink.descriptors().len(), 13);
    assert_eq!(
        ink.speculative_rollback_plan(),
        SpecRollbackPlan::RingCursorRewind
    );
    assert!(!ink.requires_pre_step_snapshot());
    // Local SWA (window=64, cap=64) tightens rewind bound to high_water <= keep + 1 when keep >= 63.
    assert!(ink.can_rewind_in_place(100, 101));
    assert!(!ink.can_rewind_in_place(100, 102));
    // WrappingOnly includes 3 local SWA + 6 SConv rings = 9 segments (leaves 3 global KV in VRAM).
    assert_eq!(
        ink.snapshot_segments(0, 100, SnapshotMask::WrappingOnly)
            .len(),
        9
    );
    assert_eq!(ink.snapshot_segments(0, 100, SnapshotMask::Full).len(), 12);
}

#[test]
fn state_arena_synthetic_materialization_and_recording_sink_d2d_copy() {
    let mut layout = StateLayout::new(512, 2).unwrap();
    let d_kv = layout.push(
        "kv.v0",
        StateKind::AppendOnlyPaged {
            page_tokens: 64,
            bytes_per_tok: 512,
            ring_cap: None,
            window: None,
            token_bias: 0,
        },
        true,
        Some(0),
    );
    let d_sconv = layout.push(
        "sconv.v0",
        StateKind::RecurrentFixed {
            byte_len: 4096,
            ring: Some(RingGeom {
                slots: DEFAULT_SCONV_RING_SLOTS,
                taps: 4,
            }),
            rollback: RollbackKind::RingCursor,
        },
        true,
        Some(0),
    );
    let d_ephem = layout.push(
        "scratch",
        StateKind::SlotEphemeral { byte_len: 4096 },
        false,
        None,
    );

    let mut arena = layout.materialize_synthetic(0x1000_0000).unwrap();
    assert!(arena.total_reserved_bytes() >= layout.total_reserved_bytes());
    assert!(arena.can_rewind_in_place(100, 113));
    assert!(!arena.can_rewind_in_place(100, 114));

    let s0 = arena.slice(d_sconv, 0).unwrap();
    let s1 = arena.slice(d_sconv, 1).unwrap();
    let ephem_s0 = arena.slice(d_ephem, 0).unwrap();
    let ephem_s1 = arena.slice(d_ephem, 1).unwrap();
    assert_ne!(s0.addr(), s1.addr());
    assert_eq!(ephem_s0.addr(), ephem_s1.addr());
    assert!(!arena.slice(d_kv, 0).unwrap().is_null());

    let segs = arena.snapshot_segments(1, 64, SnapshotMask::Full);
    assert_eq!(segs.len(), 2);
    assert_eq!(segs[0].slice.addr(), arena.slice(d_kv, 1).unwrap().addr());
    assert_eq!(segs[1].slice.addr(), s1.addr());

    let mut sink = RecordingComputeSink::strict();
    sink.register_range(
        "state_arena",
        0x1000_0000,
        arena.total_reserved_bytes() as u64,
    )
    .unwrap();
    arena
        .copy_segment_d2d(&mut sink, ephem_s0, s0, 4096)
        .unwrap();
    assert!(arena.copy_segment_d2d(&mut sink, s0, s0, 4096).is_err());
    assert!(arena
        .copy_segment_d2d(&mut sink, ephem_s0, s0, 8192)
        .is_err());
}
