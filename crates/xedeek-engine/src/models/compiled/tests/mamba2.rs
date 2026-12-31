//! Offline mathematical parity, GPU hazard-detector, and `StateArena` Prefix Cache / `rewind_keep`
//! tests for Mamba-2 SSD and `nemotron_h` (`M`/`*`/`E`/`-`) inside [`super::super::CompiledEngine`].

use xedeek_core::arch::{ChannelMixerSpec, LayerPlan, ModelPlan, TokenMixerSpec};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{Mamba2Config, ModelConfig, ModelFamily, MoeConfig, NemotronHLayerKind};

use crate::causal_target::{DevSlice, ExpertQuant, MAX_VERIFY_M};
use crate::kv::paged::{KvPageLayout, PagedKvLayer, PagedKvView};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::model_loader::QkvWeight;
use crate::models::offline_harness::{base_cfg, Bump, SyntheticModelHarness};
use crate::moe::MoePass;
use crate::state::SnapshotMask;

use super::super::exec::execute_program;
use super::super::loader::build_compiled_state_layout;
use super::super::ops::mamba2::{mamba2_layer_state_bytes, Mamba2LayerWeights};
use super::super::program::plan_to_compiled_config;
use super::super::*;

struct Mamba2RefParams {
    n_heads: usize,
    head_dim: usize,
    d_state: usize,
    n_groups: usize,
    conv_w: Vec<f32>,    // [4, conv_dim] tap-major
    conv_bias: Vec<f32>, // [conv_dim]
    a_neg: Vec<f32>,     // [n_heads] = -exp(A_log)
    dt_bias: Vec<f32>,   // [n_heads]
    d_skip: Vec<f32>,    // [n_heads]
    norm_w: Vec<f32>,    // [d_inner]
    dt_min: f32,
    dt_max: f32,
    eps: f32,
}

impl Mamba2RefParams {
    fn d_inner(&self) -> usize {
        self.n_heads * self.head_dim
    }
    fn conv_dim(&self) -> usize {
        self.d_inner() + 2 * self.n_groups * self.d_state
    }
    fn in_proj_dim(&self) -> usize {
        self.d_inner() + self.conv_dim() + self.n_heads
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Pure-Rust reference matching `modeling_nemotron_h.py` + `esimd_mamba2.cpp` step-by-step.
fn mamba2_ref_forward(
    p: &Mamba2RefParams,
    zxbc_dt: &[f32], // [m, in_proj_dim]
    m: usize,
    pos_start: usize,
    conv_state: &mut [f32], // [4, conv_dim] ring
    ssm_state: &mut [f32],  // [d_inner, d_state]
) -> Vec<f32> {
    let d_inner = p.d_inner();
    let conv_dim = p.conv_dim();
    let in_dim = p.in_proj_dim();
    let heads_per_group = p.n_heads / p.n_groups;
    let group_size = d_inner / p.n_groups;
    let mut out = vec![0.0f32; m * d_inner];

    for t in 0..m {
        let row = &zxbc_dt[t * in_dim..(t + 1) * in_dim];
        let z = &row[..d_inner];
        let xbc_in = &row[d_inner..d_inner + conv_dim];
        let dt_raw = &row[d_inner + conv_dim..];

        // 1. Causal depthwise conv1d (k=4 ring) + bias + SiLU
        let pos = pos_start + t;
        let write_slot = pos % 4;
        conv_state[write_slot * conv_dim..(write_slot + 1) * conv_dim].copy_from_slice(xbc_in);
        let mut xbc_conv = vec![0.0f32; conv_dim];
        for c in 0..conv_dim {
            let mut acc = p.conv_bias[c];
            for tap in 0..4usize {
                let slot = (pos + 4 - (3 - tap)) % 4;
                acc += p.conv_w[tap * conv_dim + c] * conv_state[slot * conv_dim + c];
            }
            xbc_conv[c] = silu(acc);
        }

        // 2. SSD recurrence + D skip
        let x_c = &xbc_conv[..d_inner];
        let b_c = &xbc_conv[d_inner..d_inner + p.n_groups * p.d_state];
        let c_c = &xbc_conv[d_inner + p.n_groups * p.d_state..];
        let mut y_pre = vec![0.0f32; d_inner];
        for h in 0..p.n_heads {
            let mut dt = softplus(dt_raw[h] + p.dt_bias[h]);
            if p.dt_max > 0.0 {
                dt = dt.clamp(p.dt_min, p.dt_max);
            }
            let da = (dt * p.a_neg[h]).exp();
            let g = h / heads_per_group;
            let b_g = &b_c[g * p.d_state..(g + 1) * p.d_state];
            let c_g = &c_c[g * p.d_state..(g + 1) * p.d_state];
            for d in 0..p.head_dim {
                let ch = h * p.head_dim + d;
                let x_val = x_c[ch];
                let dtx = dt * x_val;
                let st = &mut ssm_state[ch * p.d_state..(ch + 1) * p.d_state];
                let mut acc = p.d_skip[h] * x_val;
                for s in 0..p.d_state {
                    st[s] = da * st[s] + dtx * b_g[s];
                    acc += st[s] * c_g[s];
                }
                y_pre[ch] = acc;
            }
        }

        // 3. Gated group RMSNorm (`norm_before_gate = false`): rmsnorm_group(y * silu(z)) * norm_w
        let y_out = &mut out[t * d_inner..(t + 1) * d_inner];
        for g in 0..p.n_groups {
            let base = g * group_size;
            let mut gated = vec![0.0f32; group_size];
            let mut sq_sum = 0.0f32;
            for i in 0..group_size {
                let gv = y_pre[base + i] * silu(z[base + i]);
                gated[i] = gv;
                sq_sum += gv * gv;
            }
            let rrms = 1.0 / (sq_sum / (group_size as f32) + p.eps).sqrt();
            for i in 0..group_size {
                y_out[base + i] = gated[i] * rrms * p.norm_w[base + i];
            }
        }
    }
    out
}

fn synth_mamba2_ref_params() -> Mamba2RefParams {
    let (n_heads, head_dim, d_state, n_groups) = (4, 16, 128, 2);
    let d_inner = n_heads * head_dim;
    let conv_dim = d_inner + 2 * n_groups * d_state;
    let a_log = [0.1f32, -0.4, 0.25, -0.15];
    Mamba2RefParams {
        n_heads,
        head_dim,
        d_state,
        n_groups,
        conv_w: (0..4 * conv_dim)
            .map(|i| (((i * 19) % 23) as f32 - 11.0) * 0.03)
            .collect(),
        conv_bias: (0..conv_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.01)
            .collect(),
        a_neg: a_log.iter().map(|&v| -v.exp()).collect(),
        dt_bias: vec![-1.2, -0.8, -0.5, -1.5],
        d_skip: vec![0.9, 1.1, 0.85, 1.05],
        norm_w: (0..d_inner).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect(),
        dt_min: 0.0,
        dt_max: 0.0,
        eps: 1e-5,
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn synth_nemotron_h_cfg() -> ModelConfig {
    let mut cfg = base_cfg(ModelFamily::NemotronH, [4, 256, 192, 2, 1, 128, 128]);
    cfg.rope_theta = 0.0;
    cfg.rms_norm_eps = 1e-5;
    let mut pattern = [NemotronHLayerKind::Mamba; xedeek_core::NEMOTRON_H_MAX_LAYERS];
    pattern[0] = NemotronHLayerKind::Mamba;
    pattern[1] = NemotronHLayerKind::Attention;
    pattern[2] = NemotronHLayerKind::Moe;
    pattern[3] = NemotronHLayerKind::Mlp;
    cfg.mixer.mamba2 = Mamba2Config {
        num_heads: 16,
        head_dim: 16,
        ssm_state_size: 128,
        n_groups: 2,
        conv_k: 4,
        use_conv_bias: true,
        dt_min: 0.0,
        dt_max: 0.0,
        num_pattern_layers: 4,
        pattern,
    };
    cfg.moe = MoeConfig {
        num_experts: 4,
        num_experts_per_tok: 2,
        moe_intermediate_size: 192, // 3 * 64, NOT % 128 == 0!
        norm_topk_prob: true,
        decoder_sparse_step: 1,
        num_shared_experts: 1,
        shared_inter: 256,
        router_use_sigmoid: true,
        n_group: 1,
        topk_group: 1,
        routed_scaling_factor: 2.5,
        mlp_use_relu2: true,
        ..MoeConfig::default()
    };
    cfg
}

fn build_nemotron_h_layer(w: &mut Bump, cfg: &ModelConfig, lp: &LayerPlan) -> CompiledLayerWeights {
    let (h, qd, qkvd) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
    );
    let q = WeightQuant::F16;
    let m2 = &cfg.mixer.mamba2;
    let token_mixer = match lp.token_mixer {
        TokenMixerSpec::None => TokenMixerWeights::None,
        TokenMixerSpec::Mamba2 { .. } => TokenMixerWeights::Mamba2(Mamba2LayerWeights {
            in_proj: w.lin(q, m2.in_proj_dim() as usize, h),
            conv_w: w.s(),
            conv_bias: w.s(),
            dt_bias: w.s(),
            a_neg: w.s(),
            d_skip: w.s(),
            norm_w: w.s(),
            out_proj: w.lin(q, h, m2.d_inner() as usize),
        }),
        TokenMixerSpec::Gqa { .. } => {
            let l = w.lin(q, qkvd, h);
            TokenMixerWeights::Gqa(GqaLayerWeights {
                qkv: QkvWeight {
                    quant: q,
                    w: l.w,
                    s: l.s,
                    bias: DevSlice::null(),
                    gs: [1.0; 3],
                },
                qkv_out: qkvd as i32,
                qkv_in: h as i32,
                qkv_bias: DevSlice::null(),
                q_norm: DevSlice::null(),
                k_norm: DevSlice::null(),
                gate: None,
                gate_type: xedeek_core::AttnGateType::None,
                o_proj: w.lin(q, h, qd),
                o_bias: DevSlice::null(),
                sinks: DevSlice::null(),
                window: CompiledAttnWindow::Full,
            })
        }
        ref other => panic!("unexpected nemotron_h token mixer {other:?}"),
    };
    let channel_mixer = match lp.channel_mixer {
        ChannelMixerSpec::None => ChannelMixerWeights::None,
        ChannelMixerSpec::DenseMlp {
            intermediate_size, ..
        } => ChannelMixerWeights::Dense(DenseMlpWeights::Relu2 {
            w1: w.lin(q, intermediate_size as usize, h),
            w2: w.lin(q, h, intermediate_size as usize),
        }),
        ChannelMixerSpec::SparseMoe {
            num_experts,
            moe_intermediate_size,
            shared_inter,
            ..
        } => ChannelMixerWeights::Moe(MoeLayerWeights {
            router_w: w.s(),
            router_bias: w.s(),
            quants: (ExpertQuant::Mxfp4G32, ExpertQuant::W4A16G32Asym),
            experts: w.exp(
                (ExpertQuant::Mxfp4G32, ExpertQuant::W4A16G32Asym),
                [num_experts as usize, h, moe_intermediate_size as usize],
                false,
            ),
            experts_gu_bias: DevSlice::null(),
            experts_dn_bias: DevSlice::null(),
            shared_mlp: (shared_inter > 0).then(|| SeparateMlpWeights {
                gate: LinearWeight::default(),
                up: w.lin(q, shared_inter as usize, h),
                down: w.lin(q, h, shared_inter as usize),
            }),
        }),
    };
    CompiledLayerWeights {
        token_mixer,
        channel_mixer,
    }
}

fn run_nemotron_h_offline_step(
    cfg: &ModelConfig,
    program: &CompiledProgram,
    m: usize,
    pos_start: usize,
) -> usize {
    let mut env = SyntheticModelHarness::open();
    let plan = ModelPlan::from_config(cfg).unwrap();
    let sb = build_compiled_state_layout(&plan, cfg, 128, 8, 2).unwrap();
    let st_bytes = (sb.layout.total_reserved_bytes() + 65_536) as u64;
    let state_arena = sb
        .layout
        .materialize_synthetic(env.alloc("st", st_bytes))
        .unwrap();
    let (mut ws_arena, ws) = env.layout::<CompiledWsSlices>(
        "ws",
        compiled_ws_spec_full(cfg, 0, 8, cfg.qkv_dim() as usize, false),
    );
    let mut w = env.weights();
    let layers: Vec<_> = plan
        .layers
        .iter()
        .map(|lp| build_nemotron_h_layer(&mut w, cfg, lp))
        .collect();
    let norms: Vec<_> = (0..program.num_norm_weights()).map(|_| w.s()).collect();
    let mut weight_arena = w.arena;
    let kvl = KvPageLayout::plan_with_layers(cfg, 1, 128, KvQuantMode::Q8_0).unwrap();
    let mut kv_b = env.bump("kv", 16 << 20);
    let kv_layers = vec![PagedKvLayer::from_slices([
        kv_b.s(),
        kv_b.s(),
        kv_b.s(),
        kv_b.s(),
    ])];
    let pt_addrs = env.alloc2("pt", kvl.page_table_bytes as u64);
    let rope = [env.rope(128, cfg.head_dim as usize, 4); MAX_VERIFY_M];
    let slot_table = env.alloc("slot_tbl", 4096);
    let addrs = CompiledStaticAddrs {
        rope_addrs_per_slot: rope,
        page_table: 0,
        slot_table,
    };
    let mut ctx = CompiledDispatchCtx {
        catalog: &env.catalog,
        cfg,
        weight_arena: &mut weight_arena,
        state_arena: &state_arena,
        ws_arena: &mut ws_arena,
        norm_weights: &norms,
        wide_conns: &[],
        wide_readout_w: DevSlice::null(),
        dhc_hc: &[],
        dhc_final: DhcFinalWeights::default(),
        dhc_exec: DhcExecFlags::default(),
        gdn_rec_alt_addr: 0,
        gdn_rec_swapped: false,
        layers: &layers,
        kv: CompiledKvView::Paged(PagedKvView::from_parts(
            &kv_layers,
            &pt_addrs,
            KvQuantMode::Q8_0,
        )),
        gdn_planes: None,
        mamba2_planes: sb.mamba2_planes,
        qsa_k_idx_planes: &[],
        gdp_planes: &[],
        dsa_planes: &[],
        ws: &ws,
        nvfp4_seq: None,
        addrs,
        sparse_overrides: SparseOverrideSource::None,
        pad_k: cfg.hidden_size as usize,
        prefill_chunk_m: 8,
        batch: ExecBatch::Single {
            slot: 0,
            m,
            pos_start,
        },
        lm_mode: CompiledLmMode::LastOnly {
            write_logits_f32: false,
        },
        moe_pass: if m == 1 {
            MoePass::Decode
        } else {
            MoePass::Prefill
        },
        moe_top_p: 1.0,
        moe_min_k: 2,
        capture_aux: false,
        record_gdn_replay: false,
        record_gdp_snaps: false,
        probe_blocks: &[],
        spec_rollback: None,
        attn_res: None,
        mutable_patches: None,
    };
    execute_program(program.ops_for_m(m), &mut ctx, &mut env.sink).unwrap();
    env.sink.launches().len()
}

#[test]
fn mamba2_ssd_m1_sequential_matches_m6_prefill_across_conv_ring_wraparound() {
    let p = synth_mamba2_ref_params();
    let m = 6usize; // exceeds conv_k=4 so ring wraps around twice!
    let in_dim = p.in_proj_dim();
    let zxbc_dt: Vec<f32> = (0..m * in_dim)
        .map(|i| (((i * 31 + 7) % 37) as f32 - 18.0) * 0.04)
        .collect();

    // Chunked prefill (M = 6)
    let mut conv_pref = vec![0.0f32; 4 * p.conv_dim()];
    let mut ssm_pref = vec![0.0f32; p.d_inner() * p.d_state];
    let y_pref = mamba2_ref_forward(&p, &zxbc_dt, m, 0, &mut conv_pref, &mut ssm_pref);

    // Sequential M = 1 decode (6 steps)
    let mut conv_seq = vec![0.0f32; 4 * p.conv_dim()];
    let mut ssm_seq = vec![0.0f32; p.d_inner() * p.d_state];
    let mut y_seq = Vec::with_capacity(m * p.d_inner());
    let step = |t: usize, c: &mut [f32], s: &mut [f32]| {
        mamba2_ref_forward(&p, &zxbc_dt[t * in_dim..(t + 1) * in_dim], 1, t, c, s)
    };
    y_seq.extend(step(0, &mut conv_seq, &mut ssm_seq));
    y_seq.extend(step(1, &mut conv_seq, &mut ssm_seq));
    y_seq.extend(step(2, &mut conv_seq, &mut ssm_seq));
    y_seq.extend(step(3, &mut conv_seq, &mut ssm_seq));
    y_seq.extend(step(4, &mut conv_seq, &mut ssm_seq));
    y_seq.extend(step(5, &mut conv_seq, &mut ssm_seq));

    assert!(max_abs_diff(&y_pref, &y_seq) < 1e-6);
    assert!(max_abs_diff(&conv_pref, &conv_seq) < 1e-6);
    assert!(max_abs_diff(&ssm_pref, &ssm_seq) < 1e-6);
    assert!(y_pref.iter().all(|v| v.is_finite()));
    assert!(y_pref.iter().any(|v| v.abs() > 1e-3));
}

#[test]
fn nemotron_h_compiled_engine_offline_m1_m4_zero_hazards_and_state_arena_prefix_cache() {
    let cfg = synth_nemotron_h_cfg();
    cfg.validate().unwrap();
    let plan = ModelPlan::from_config(&cfg).unwrap();
    let (lowered_cfg, meta) = plan_to_compiled_config(&plan).unwrap();
    assert_eq!(lowered_cfg.family, ModelFamily::NemotronH);
    assert_eq!(meta.num_kv_layers, 1); // KV allocated ONLY on '*' attention layers!
    assert_eq!(meta.num_mamba2_layers, 1);
    assert_eq!(meta.num_moe_layers, 1);
    assert!(meta.has_dense_mlp);

    let sb = build_compiled_state_layout(&plan, &cfg, 128, 8, 2).unwrap();
    assert!(sb.mamba2_planes.is_some());
    assert!(sb.gdn_planes.is_none());
    let [conv_id, ssm_id] = sb.mamba2_planes.unwrap();
    let (exp_conv_b, exp_ssm_b) = mamba2_layer_state_bytes(&cfg);

    let mut env = SyntheticModelHarness::open();
    let st_bytes = (sb.layout.total_reserved_bytes() + 65_536) as u64;
    let state_arena = sb
        .layout
        .materialize_synthetic(env.alloc("st", st_bytes))
        .unwrap();
    assert_eq!(state_arena.slot_reserved_bytes(conv_id), Some(exp_conv_b));
    assert_eq!(state_arena.slot_reserved_bytes(ssm_id), Some(exp_ssm_b));

    // Snapshot segments capture both mamba2.conv and mamba2.ssm for L1/L2 prefix caching.
    let segs = state_arena.snapshot_segments(0, 16, SnapshotMask::Full);
    assert_eq!(segs.len(), 2);
    assert_eq!(segs[0].byte_len, exp_conv_b);
    assert_eq!(segs[1].byte_len, exp_ssm_b);
    // Recurrent SnapshotReplay planes correctly prevent destructive in-place rewind without snapshot.
    assert!(!state_arena.can_rewind_in_place(8, 16));

    let lcfg = LowerConfig {
        pad_k: cfg.hidden_size as usize,
        swa_ring_cap: 0,
        kv_quant: KvQuantMode::Q8_0,
        use_gpt_oss_swiglu: false,
    };
    let program = CompiledProgram::compile(&plan, &lcfg).unwrap();
    assert!(program
        .decode_ops()
        .iter()
        .any(|op| matches!(op, FusedOp::Mamba2Recurrent { mamba_idx: 0, .. })));
    assert!(program.decode_ops().iter().any(|op| matches!(
        op,
        FusedOp::MoeBlock {
            act: CompiledMoeAct::Relu2,
            router: CompiledRouterKind::NoAuxTc,
            ..
        }
    )));

    let m1_launches = run_nemotron_h_offline_step(&cfg, &program, 1, 0);
    let m4_launches = run_nemotron_h_offline_step(&cfg, &program, 4, 1);
    assert!(m1_launches >= 10);
    assert!(m4_launches >= 10);
}

#[test]
fn mamba2_verify_rollback_plan_and_restore_replay_matches_clean_prefix() {
    use super::super::ops::mamba2::{plan_mamba2_commit, Mamba2CommitAction};

    assert_eq!(plan_mamba2_commit(4, 4, 10), Mamba2CommitAction::NoOp);
    assert_eq!(
        plan_mamba2_commit(4, 0, 10),
        Mamba2CommitAction::RestoreOnly
    );
    assert_eq!(
        plan_mamba2_commit(4, 2, 10),
        Mamba2CommitAction::RestoreAndReplay {
            pos_start: 10,
            n_valid: 2,
        }
    );

    // Verify numerical equivalence: prefill(0..3) -> snapshot -> verify(m=4 with 2 rejected)
    // -> restore snapshot + replay(n_valid=2 at pos=3) == clean prefill(0..5) with zero drift.
    let p = synth_mamba2_ref_params();
    let in_dim = p.in_proj_dim();
    let accepted_5: Vec<f32> = (0..5 * in_dim)
        .map(|i| (((i * 29 + 5) % 41) as f32 - 20.0) * 0.03)
        .collect();
    let mut verify_rows = accepted_5[3 * in_dim..5 * in_dim].to_vec();
    let rejected_2: Vec<f32> = (0..2 * in_dim)
        .map(|i| ((i as f32) * 0.37).cos() * 2.5)
        .collect();
    verify_rows.extend_from_slice(&rejected_2);

    let mut conv_clean = vec![0.0f32; 4 * p.conv_dim()];
    let mut ssm_clean = vec![0.0f32; p.d_inner() * p.d_state];
    let _ = mamba2_ref_forward(&p, &accepted_5, 5, 0, &mut conv_clean, &mut ssm_clean);

    let mut conv_spec = vec![0.0f32; 4 * p.conv_dim()];
    let mut ssm_spec = vec![0.0f32; p.d_inner() * p.d_state];
    let _ = mamba2_ref_forward(
        &p,
        &accepted_5[..3 * in_dim],
        3,
        0,
        &mut conv_spec,
        &mut ssm_spec,
    );

    // Pre-verify snapshot, speculative verify with 2 rejected draft tokens, then restore + replay.
    let conv_snap = conv_spec.clone();
    let ssm_snap = ssm_spec.clone();
    let _ = mamba2_ref_forward(&p, &verify_rows, 4, 3, &mut conv_spec, &mut ssm_spec);
    assert!(max_abs_diff(&ssm_spec, &ssm_clean) > 1e-2);

    conv_spec.copy_from_slice(&conv_snap);
    ssm_spec.copy_from_slice(&ssm_snap);
    let _ = mamba2_ref_forward(
        &p,
        &verify_rows[..2 * in_dim],
        2,
        3,
        &mut conv_spec,
        &mut ssm_spec,
    );
    assert_eq!(conv_spec, conv_clean);
    assert_eq!(ssm_spec, ssm_clean);
}

#[test]
fn paged_nemotron_h_hot_slices_collect_moe_layers_in_compact_moe_idx_order() {
    use super::super::ops::dhc_exec::collect_moe_hot_slices;
    use crate::moe::HotExpertSlices;
    use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};

    let mut cfg = synth_nemotron_h_cfg();
    cfg.mixer.mamba2.pattern[3] = NemotronHLayerKind::Moe;
    let plan = ModelPlan::from_config(&cfg).unwrap();
    let mut env = SyntheticModelHarness::open();
    let mut w = env.weights();
    let layers: Vec<_> = plan
        .layers
        .iter()
        .map(|lp| build_nemotron_h_layer(&mut w, &cfg, lp))
        .collect();

    let hot = collect_moe_hot_slices(&layers);
    assert_eq!(hot.len(), 2);
    assert_ne!(hot[0].gu_qw.addr(), 0);
    assert_ne!(hot[1].gu_qw.addr(), 0);
    assert_ne!(hot[0].gu_qw.addr(), hot[1].gu_qw.addr());
    assert!(hot[0].gu_qw.arena_id().is_some() && hot[1].gu_qw.arena_id().is_some());

    // L2 hot_sketch restore plans swaps indexed by compact moe_idx (0..2), never full layer idx (0..4).
    let rcfg = ExpertResidencyConfig {
        num_layers: 2,
        num_experts: 4,
        hot_capacity: 2,
        max_swaps_per_rebalance: 2,
        ..Default::default()
    };
    let mut res = ExpertResidencyTracker::new(rcfg).unwrap();
    let seeded = res.seed_hot_sketch(&[2, 3, 2, 3], 2);
    assert_eq!(seeded, 4);
    let mut swaps = Vec::new();
    res.plan_prompt_hot_fill(0, 2, &mut swaps, true).unwrap();
    assert_ne!(swaps.len(), 0);
    let target: HotExpertSlices = hot[swaps[0].layer_idx as usize];
    assert_ne!(target.gu_qw.addr(), 0);
    assert!(target.gu_qw.arena_id().is_some());
}
