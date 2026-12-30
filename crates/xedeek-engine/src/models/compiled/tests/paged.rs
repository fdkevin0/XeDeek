//! Offline [`xedeek_gpu::RecordingComputeSink`] contract tests for paged GQA-128 (`Qwen3Dense`),
//! hybrid GDN + PRoPE GQA-256 (`Qwen38Dense` / `Qwen3.5-VL`), `HybridMoE` (`Router512`), `DC-Box`
//! sparse decode (`K8V4`), and multi-slot 1-stream multimodal + per-slot M-RoPE inside
//! [`super::CompiledEngine`].

use xedeek_core::arch::{
    AttnWindow, ChannelMixerSpec, CoreDims, EngineRoute, LayerPlan, ModelPlan, ModelQuantSpec,
    ResidualSpec, RopeSpec, ScheduleSpec, TensorNamingSpec, TokenMixerSpec,
};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{AttnGateType, ModelConfig, ModelFamily, MoeConfig, TensorDType};
use xedeek_gpu::{DeviceArena, GdnReplayLayerPtrs};

use crate::causal_target::{DevSlice, ExpertQuant, MAX_VERIFY_M};
use crate::gdn::{gdn_slot_state_bytes, GdnLayerWeights};
use crate::kv::dc_box::{
    compact_sparse_page_table, select_pages_dual_channel, DcBoxConfig, DcBoxIndex,
};
use crate::kv::paged::{KvPageLayout, PagedKvLayer, PagedKvView};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::model_loader::{DenseMlpWeights as FusedDenseMlpWeights, QkvWeight};
use crate::models::offline_harness::*;
use crate::moe::MoePass;
use crate::multimodal::{
    build_mrope_cos_sin_tables, overlay_multimodal_embeddings, MropeShape, MultimodalGeometry,
};
use crate::state::{SpecRollbackPlan, StateArena};
use crate::EngineError;

use super::super::exec::{execute_program, execute_program_with_moe};
use super::super::loader::build_compiled_state_layout;
use super::super::ops::encode_gdn_replay_layer_ptrs;
use super::super::program::plan_to_compiled_config;
use super::super::*;

fn build_paged_layer(
    w: &mut Bump,
    cfg: &ModelConfig,
    lp: &LayerPlan,
    gdn_seq: &mut usize,
) -> CompiledLayerWeights {
    let (h, qd, qkvd, q) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        WeightQuant::W4A16G128,
    );
    let token_mixer = match lp.token_mixer {
        TokenMixerSpec::Gqa {
            head_dim,
            qk_norm,
            interleaved_q_gate,
            output_gate,
            ..
        } => {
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
                q_norm: w.opt(qk_norm),
                k_norm: w.opt(qk_norm),
                gate: (matches!(head_dim, 128 | 256) && interleaved_q_gate)
                    .then(|| w.lin(q, qd, h)),
                gate_type: output_gate,
                o_proj: w.lin(q, h, qd),
                o_bias: DevSlice::null(),
                sinks: DevSlice::null(),
                window: CompiledAttnWindow::Full,
            })
        }
        TokenMixerSpec::Gdn { .. } => {
            let idx = *gdn_seq;
            *gdn_seq += 1;
            TokenMixerWeights::Gdn(w.gdn(idx, cfg, true))
        }
        ref other => panic!("unexpected mixer {other:?}"),
    };
    let channel_mixer = match lp.channel_mixer {
        ChannelMixerSpec::DenseMlp {
            intermediate_size, ..
        } => ChannelMixerWeights::Dense(DenseMlpWeights::Fused {
            mlp: FusedDenseMlpWeights {
                gate_up_quant: q,
                gate_up_w: w.s(),
                gate_up_s: w.s(),
                gate_up_gs: DevSlice::null(),
                down: w.lin(q, h, intermediate_size as usize),
            },
            inter: intermediate_size as i32,
        }),
        ChannelMixerSpec::SparseMoe {
            num_experts,
            moe_intermediate_size,
            router_use_sigmoid,
            shared_inter,
            ..
        } => ChannelMixerWeights::Moe(MoeLayerWeights {
            router_w: w.s(),
            router_bias: w.opt(router_use_sigmoid),
            quants: (ExpertQuant::W4A16G128, ExpertQuant::W4A16G128),
            experts: w.exp(
                (ExpertQuant::W4A16G128, ExpertQuant::W4A16G128),
                [num_experts as usize, h, moe_intermediate_size as usize],
                false,
            ),
            experts_gu_bias: DevSlice::null(),
            experts_dn_bias: DevSlice::null(),
            shared_mlp: (shared_inter > 0).then(|| SeparateMlpWeights {
                gate: w.lin(q, shared_inter as usize, h),
                up: w.lin(q, shared_inter as usize, h),
                down: w.lin(q, h, shared_inter as usize),
            }),
        }),
        ChannelMixerSpec::None => unreachable!(),
    };
    CompiledLayerWeights {
        token_mixer,
        channel_mixer,
    }
}

struct CompiledPagedHarness {
    env: SyntheticModelHarness,
    cfg: ModelConfig,
    program: CompiledProgram,
    weight_arena: DeviceArena,
    state_arena: StateArena,
    _kv_arena: DeviceArena,
    ws_arena: DeviceArena,
    norm_weights: Vec<DevSlice>,
    ws: CompiledWsSlices,
    kv_layers: Vec<PagedKvLayer>,
    pt_addrs: [u64; 2],
    kv_quant: KvQuantMode,
    gdn_planes: Option<[usize; 2]>,
    rope: [(u64, u64); MAX_VERIFY_M],
    layers: Vec<CompiledLayerWeights>,
    moe: Option<MoeState>,
}

impl CompiledPagedHarness {
    fn open(raw_cfg: &ModelConfig) -> Self {
        let mut env = SyntheticModelHarness::open();
        let plan = ModelPlan::from_config(raw_cfg).unwrap();
        assert_eq!(plan.route(), EngineRoute::Compiled);
        let (cfg, meta) = plan_to_compiled_config(&plan).unwrap();
        let sb = build_compiled_state_layout(&plan, &cfg, 256, 16, 2).unwrap();
        let program = CompiledProgram::compile(
            &plan,
            &LowerConfig {
                pad_k: cfg.hidden_size as usize,
                swa_ring_cap: 0,
                kv_quant: KvQuantMode::Q8_0,
                use_gpt_oss_swiglu: false,
            },
        )
        .unwrap();
        let st_bytes = (sb.layout.total_reserved_bytes() + 65_536) as u64;
        let state_arena = sb
            .layout
            .materialize_synthetic(env.alloc("st", st_bytes))
            .unwrap();
        let (ws_arena, ws) = env.layout::<CompiledWsSlices>(
            "ws",
            compiled_ws_spec_full(&cfg, 0, 16, cfg.qkv_dim() as usize, false),
        );
        let mut w = env.weights();
        let mut norm_weights = Vec::with_capacity(plan.layers.len() * 2 + 1);
        let mut gdn_seq = 0usize;
        let layers = plan
            .layers
            .iter()
            .map(|lp| {
                norm_weights.push(w.s());
                norm_weights.push(w.s());
                build_paged_layer(&mut w, &cfg, lp, &mut gdn_seq)
            })
            .collect();
        norm_weights.push(w.s());
        let kvl = KvPageLayout::plan_with_layers(&cfg, meta.num_kv_layers, 256, KvQuantMode::Q8_0)
            .unwrap();
        let mut kv_b = env.bump("kv", 64 << 20);
        let kv_layers = (0..meta.num_kv_layers)
            .map(|_| PagedKvLayer::from_slices([kv_b.s(), kv_b.s(), kv_b.s(), kv_b.s()]))
            .collect();
        let pt_addrs = env.alloc2("pt", kvl.page_table_bytes as u64);
        let rot = if cfg.mixer.partial_rotary_dim > 0 {
            cfg.mixer.partial_rotary_dim as usize
        } else {
            cfg.head_dim as usize
        };
        let rope = [env.rope(256, rot, 4); MAX_VERIFY_M];
        let moe = (meta.num_moe_layers > 0)
            .then(|| MoeState::new(&mut env, &cfg, meta.num_moe_layers, true));
        Self {
            env,
            cfg,
            program,
            weight_arena: w.arena,
            state_arena,
            _kv_arena: kv_b.arena,
            ws_arena,
            norm_weights,
            ws,
            kv_layers,
            pt_addrs,
            kv_quant: KvQuantMode::Q8_0,
            gdn_planes: sb.gdn_planes,
            rope,
            layers,
            moe,
        }
    }

    fn run_with(
        &mut self,
        batch: ExecBatch<'_>,
        pass: MoePass,
        sparse: SparseOverrideSource<'_>,
    ) -> Result<(), EngineError> {
        let ops = self.program.ops_for_m(batch.m());
        let mut ctx = CompiledDispatchCtx {
            catalog: &self.env.catalog,
            cfg: &self.cfg,
            weight_arena: &mut self.weight_arena,
            state_arena: &self.state_arena,
            ws_arena: &mut self.ws_arena,
            norm_weights: &self.norm_weights,
            wide_conns: &[],
            wide_readout_w: DevSlice::null(),
            dhc_hc: &[],
            dhc_final: DhcFinalWeights::default(),
            dhc_exec: DhcExecFlags::default(),
            gdn_rec_alt_addr: 0,
            gdn_rec_swapped: false,
            layers: &self.layers,
            kv: CompiledKvView::Paged(PagedKvView::from_parts(
                &self.kv_layers,
                &self.pt_addrs,
                self.kv_quant,
            )),
            gdn_planes: self.gdn_planes,
            qsa_k_idx_planes: &[],
            gdp_planes: &[],
            dsa_planes: &[],
            ws: &self.ws,
            nvfp4_seq: None,
            addrs: CompiledStaticAddrs {
                rope_addrs_per_slot: self.rope,
                page_table: 0,
                slot_table: 0,
            },
            sparse_overrides: sparse,
            pad_k: 0,
            prefill_chunk_m: 16,
            batch,
            lm_mode: CompiledLmMode::Skip,
            moe_pass: pass,
            moe_top_p: 1.0,
            moe_min_k: self.cfg.moe.num_experts_per_tok as i32,
            capture_aux: false,
            record_gdn_replay: false,
            record_gdp_snaps: false,
            probe_blocks: &[],
            spec_rollback: None,
            attn_res: None,
            mutable_patches: None,
        };
        if let Some(moe) = self.moe.as_ref() {
            let f = |c: &CompiledDispatchCtx<'_>,
                     s: &mut xedeek_gpu::RecordingComputeSink,
                     step: &crate::moe::RoutedStep<'_>| {
                moe.dispatch(c.catalog, s, step)
            };
            execute_program_with_moe(ops, &mut ctx, &mut self.env.sink, &f)
        } else {
            execute_program(ops, &mut ctx, &mut self.env.sink)
        }
    }

    fn sgl(&mut self, m: usize, pos: usize, pass: MoePass) -> Result<(), EngineError> {
        self.run_with(
            ExecBatch::Single {
                slot: 0,
                m,
                pos_start: pos,
            },
            pass,
            SparseOverrideSource::None,
        )
    }
}

fn qwen38_cfg(max_ctx: u32) -> ModelConfig {
    let mut cfg = base_cfg(ModelFamily::Qwen38Dense, [2, 512, 1024, 4, 2, 256, max_ctx]);
    cfg.mixer.full_attn_stride = 2;
    cfg.mixer.partial_rotary_dim = 64;
    cfg.mixer.has_qk_norm = true;
    cfg.mixer.attn_gate_type = AttnGateType::Swish;
    cfg.mixer.gdn_gate_type = AttnGateType::Swish;
    cfg.mixer.gdn_num_k_heads = 4;
    cfg.mixer.gdn_num_v_heads = 8;
    cfg.mixer.gdn_head_dim = 128;
    cfg.mixer.gdn_conv_k = 4;
    cfg
}

fn build_dc_box_sparse_override(
    num_kv_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    pos_start: usize,
    dc_cfg: &DcBoxConfig,
    sparse_pt_addr: u64,
) -> Vec<Option<CompiledSparseOverride>> {
    let total_tokens = pos_start + 1;
    let total_pages = total_tokens.div_ceil(KV_PAGE_TOKENS);
    let mut index =
        DcBoxIndex::new_gqa(num_kv_layers, num_kv_heads, head_dim, total_pages).unwrap();
    let full_pt: Vec<i32> = (0..total_pages as i32).collect();
    let q_heads: Vec<f32> = (0..num_kv_heads * head_dim)
        .map(|i| if (i % 2) == 0 { 0.5 } else { -0.5 })
        .collect();
    let mut out = vec![None; num_kv_layers * 2];
    if !dc_cfg.is_active(total_tokens) {
        return out;
    }
    for l in 0..num_kv_layers {
        for p in 0..total_pages {
            for kvh in 0..num_kv_heads {
                let mut keys = vec![0.02f32; KV_PAGE_TOKENS * head_dim];
                if p == 5 && kvh == 0 {
                    for d in 0..head_dim {
                        keys[d] = q_heads[d] * 4.0;
                    }
                }
                index.update_gqa_page(l, kvh, p, &keys).unwrap();
            }
        }
        let scores = index.score_gqa_pages(l, &q_heads, total_pages).unwrap();
        let selected = select_pages_dual_channel(&scores, total_pages, dc_cfg);
        assert!(selected.contains(&5), "DC-Box must recall needle page 5");
        let compacted = compact_sparse_page_table(&full_pt, &selected, pos_start, 1).unwrap();
        assert!(compacted.sparse_pos_start < pos_start);
        out[l * 2] = Some(CompiledSparseOverride {
            page_table_addr: sparse_pt_addr,
            sparse_pos: compacted.sparse_pos_start as i32,
        });
    }
    out
}

fn pod_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn pod_i32(bytes: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn assert_decode_pt_pos(
    env: &SyntheticModelHarness,
    start: usize,
    (w_sub, w_pt, w_pos): (&str, usize, usize),
    (r_sub, r_pt, r_pos): (&str, usize, usize),
    (exp_w_pt, exp_w_pos, exp_r_pt, exp_r_pos): (u64, i32, u64, i32),
) {
    let (mut writes, mut reads) = (0usize, 0usize);
    for l in &env.sink.launches()[start..] {
        if l.kernel_name.contains(w_sub) {
            let b = l.pod_bytes(0).unwrap();
            assert_eq!((pod_u64(b, w_pt), pod_i32(b, w_pos)), (exp_w_pt, exp_w_pos));
            writes += 1;
        } else if l.kernel_name.contains(r_sub) {
            let b = l.pod_bytes(0).unwrap();
            assert_eq!((pod_u64(b, r_pt), pod_i32(b, r_pos)), (exp_r_pt, exp_r_pos));
            reads += 1;
        }
    }
    assert!(writes > 0 && reads > 0);
}

fn collect_kvwrite_rope_addrs(
    env: &SyntheticModelHarness,
    start: usize,
    kernel_sub: &str,
    cos_off: usize,
    sin_off: usize,
) -> Vec<(u64, u64)> {
    env.sink.launches()[start..]
        .iter()
        .filter(|l| l.kernel_name.contains(kernel_sub))
        .map(|l| {
            let b = l.pod_bytes(0).unwrap();
            (pod_u64(b, cos_off), pod_u64(b, sin_off))
        })
        .collect()
}

fn gqa_spec(hd: u32, qk_norm: bool) -> TokenMixerSpec {
    TokenMixerSpec::Gqa {
        n_heads: 16,
        n_kv_heads: 4,
        head_dim: hd,
        qk_norm,
        attn_bias: false,
        has_o_bias: false,
        output_gate: if hd == 256 {
            AttnGateType::Swish
        } else {
            AttnGateType::None
        },
        interleaved_q_gate: hd == 256,
        window: AttnWindow::Full,
        sinks: false,
        qsa_indexer: false,
        kv_source_layer: None,
    }
}

fn mk_plan(
    layers: Vec<(TokenMixerSpec, ChannelMixerSpec)>,
    residual: ResidualSpec,
    norm_add_one: bool,
) -> ModelPlan {
    ModelPlan {
        dims: CoreDims {
            hidden_size: 2048,
            norm_add_one,
            ..Default::default()
        },
        rope: RopeSpec::default(),
        residual,
        schedule: ScheduleSpec::Linear,
        layers: layers
            .into_iter()
            .enumerate()
            .map(|(i, (token_mixer, channel_mixer))| LayerPlan {
                layer_idx: i as u32,
                token_mixer,
                channel_mixer,
            })
            .collect(),
        ple_layers: vec![],
        sconv_taps: 0,
        mtp: xedeek_core::MtpConfig::default(),
        logit_softcap: None,
        quant: ModelQuantSpec::default(),
        tensor_map: TensorNamingSpec::default(),
    }
}

#[test]
fn compiled_plan_to_config_lowers_dense_gdn_moe_and_rejects_invalid() {
    let dense_cm = |inter| ChannelMixerSpec::DenseMlp {
        intermediate_size: inter,
        bias: false,
    };
    let (cfg, meta) = plan_to_compiled_config(&mk_plan(
        vec![
            (gqa_spec(128, true), dense_cm(4096)),
            (gqa_spec(128, false), dense_cm(6144)),
        ],
        ResidualSpec::Standard,
        false,
    ))
    .unwrap();
    assert_eq!(
        (cfg.family, cfg.intermediate_size, meta.num_kv_layers),
        (ModelFamily::Qwen3Dense, 6144, 2)
    );

    let gdn_tm = TokenMixerSpec::Gdn {
        n_k_heads: 16,
        n_v_heads: 32,
        head_dim: 128,
        conv_k: 4,
        gate_type: AttnGateType::Swish,
    };
    let (q38, q38m) = plan_to_compiled_config(&mk_plan(
        vec![
            (gdn_tm, dense_cm(4096)),
            (gqa_spec(256, true), dense_cm(4096)),
        ],
        ResidualSpec::Standard,
        true,
    ))
    .unwrap();
    assert_eq!(
        (
            q38.family,
            q38m.num_kv_layers,
            q38m.num_gdn_layers,
            q38m.norm_add_one,
            q38m.has_gqa256_gate
        ),
        (ModelFamily::Qwen38Dense, 1, 1, true, true)
    );

    let moe_cm = ChannelMixerSpec::SparseMoe {
        num_experts: 128,
        top_k: 8,
        moe_intermediate_size: 768,
        gu_dtype: TensorDType::W4A16G128,
        dn_dtype: TensorDType::W4A16G128,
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
    };
    let (mc, mm) = plan_to_compiled_config(&mk_plan(
        vec![(gqa_spec(128, true), moe_cm)],
        ResidualSpec::Standard,
        false,
    ))
    .unwrap();
    assert_eq!((mc.family, mm.num_moe_layers), (ModelFamily::HybridMoe, 1));

    assert!(plan_to_compiled_config(&mk_plan(
        vec![(gqa_spec(64, false), dense_cm(4096))],
        ResidualSpec::Standard,
        false
    ))
    .is_err());
    assert!(plan_to_compiled_config(&mk_plan(
        vec![(gqa_spec(128, false), dense_cm(4096))],
        ResidualSpec::AttnRes { block_size: 2 },
        false
    ))
    .is_err());
}

#[test]
fn compiled_gdn_state_sizing_and_replay_table_encode() {
    assert_eq!(
        (
            CompiledLoadOptions::default().max_batch_size,
            MAX_GDN_BATCH_SIZE
        ),
        (1, 4)
    );
    let (conv_b, rec_b) = gdn_slot_state_bytes(48, 10_240, 48, 128);
    assert_eq!(
        (conv_b * MAX_GDN_BATCH_SIZE, rec_b * MAX_GDN_BATCH_SIZE),
        (15_728_640, 603_979_776)
    );
    let lin = |quant| LinearWeight {
        quant,
        ..Default::default()
    };
    let addr = DevSlice::from_raw_test_addr;
    let gdn_l = CompiledLayerWeights {
        token_mixer: TokenMixerWeights::Gdn(GdnLayerWeights {
            qkv: lin(WeightQuant::W4A16G128),
            z: Some(lin(WeightQuant::W4A16G128)),
            out: lin(WeightQuant::Nvfp4G16),
            conv_w: addr(0x1111_0000),
            a_log: addr(0x2222_0000),
            dt_bias: addr(0x3333_0000),
            ..Default::default()
        }),
        channel_mixer: ChannelMixerWeights::Dense(DenseMlpWeights::Fused {
            mlp: FusedDenseMlpWeights::default(),
            inter: 0,
        }),
    };
    let mut quants = Vec::new();
    gdn_l.push_projection_quants(&mut quants);
    assert_eq!(
        quants,
        [
            WeightQuant::W4A16G128,
            WeightQuant::Nvfp4G16,
            WeightQuant::W4A16G128,
            WeightQuant::W4A16G128,
            WeightQuant::W4A16G128,
        ]
    );
    assert_eq!(
        encode_gdn_replay_layer_ptrs(&[gdn_l], 1),
        GdnReplayLayerPtrs {
            conv_w: 0x1111_0000,
            a_log: 0x2222_0000,
            dt_bias: 0x3333_0000
        }
        .to_le_bytes()
    );
}

#[test]
fn compiled_qwen3_dense_modes_and_strict_boundaries() {
    let mut h = CompiledPagedHarness::open(&base_cfg(
        ModelFamily::Qwen3Dense,
        [2, 512, 1024, 4, 2, 128, 256],
    ));
    check_run!(
        h.env,
        h.sgl(1, 12, MoePass::Decode),
        "gqa_flash_decoding fused_gate_up_silu",
        "xmx_prefill"
    );
    h.kv_quant = KvQuantMode::Q4_0;
    check_run!(
        h.env,
        h.sgl(4, 12, MoePass::Verify),
        "gqa_flash_decoding fused_gate_up_silu_verify",
        ""
    );
    h.kv_quant = KvQuantMode::K8V4;
    check_run!(
        h.env,
        h.sgl(1, 12, MoePass::Decode),
        "KvQuantModeE2 gqa_flash_decoding",
        ""
    );
    h.kv_quant = KvQuantMode::Q8_0;
    check_run!(
        h.env,
        h.sgl(16, 0, MoePass::Prefill),
        "xmx_prefill_forward_impl fused_gate_up_silu",
        "gqa_flash_decoding"
    );
    check_run!(
        h.env,
        h.run_with(
            ExecBatch::Multi {
                slots: &[0, 1],
                positions: &[8, 24]
            },
            MoePass::Decode,
            SparseOverrideSource::None
        ),
        "qknorm_rope_kvwrite gqa_flash_decoding",
        ""
    );

    let s_pt = std::mem::replace(&mut h.pt_addrs[0], 0xDEAD_BEEF_1000);
    assert_err(h.sgl(1, 0, MoePass::Decode), "page_table");
    h.pt_addrs[0] = s_pt;
    let s_q = std::mem::replace(&mut h.ws.d_q_rot, BAD_SLICE);
    assert_err(h.sgl(1, 0, MoePass::Decode), "ArenaId");
    h.ws.d_q_rot = s_q;
    assert_strict_boundaries!(
        h.env,
        h.ws_arena,
        h.ws.d_moe_mid,
        h.sgl(1, 0, MoePass::Decode),
        ""
    );
}

#[test]
fn compiled_qwen38_gdn_gqa256_modes_strict() {
    let mut h = CompiledPagedHarness::open(&qwen38_cfg(256));
    assert!(h.gdn_planes.is_some());
    assert!(!h.state_arena.can_rewind_in_place(4, 8));
    assert_eq!(
        h.state_arena.speculative_rollback_plan(),
        SpecRollbackPlan::SnapshotAndReplay
    );
    check_run!(
        h.env,
        h.sgl(1, 10, MoePass::Decode),
        "gdn_recurrent gqa_decode_256",
        "gdn_chunked gqa_prefill_256"
    );
    check_run!(
        h.env,
        h.sgl(4, 10, MoePass::Verify),
        "gdn_chunked_prefill gqa_decode_256",
        "gdn_recurrent gqa_prefill_256"
    );
    check_run!(
        h.env,
        h.sgl(16, 0, MoePass::Prefill),
        "gdn_chunked_prefill gqa_prefill_256",
        "gqa_decode_256"
    );
    h.kv_quant = KvQuantMode::Q4_0;
    check_run!(
        h.env,
        h.sgl(1, 10, MoePass::Decode),
        "KvQuantModeE1 gqa_decode_256",
        "gqa_prefill_256"
    );
    h.kv_quant = KvQuantMode::K8V4;
    check_run!(
        h.env,
        h.sgl(16, 0, MoePass::Prefill),
        "KvQuantModeE2 gqa_prefill_256",
        "gqa_decode_256"
    );
    h.kv_quant = KvQuantMode::Q8_0;
    check_run!(
        h.env,
        h.run_with(
            ExecBatch::Multi {
                slots: &[0, 1],
                positions: &[6, 18]
            },
            MoePass::Decode,
            SparseOverrideSource::None
        ),
        "gdn_conv1d_silu gdn_recurrent gqa_decode_256",
        ""
    );
}

#[test]
fn compiled_hybrid_moe_router512_modes_strict() {
    let mut cfg = base_cfg(ModelFamily::HybridMoe, [2, 512, 512, 4, 2, 128, 256]);
    cfg.moe.moe_intermediate_size = 256;
    cfg.moe.num_experts = 16;
    cfg.moe.num_experts_per_tok = 4;
    cfg.moe.norm_topk_prob = true;
    cfg.moe.route_scale = 1.0;
    let mut h = CompiledPagedHarness::open(&cfg);
    check_run!(
        h.env,
        h.sgl(1, 12, MoePass::Decode),
        "gqa_flash_decoding moe_router_stage2_fast_256_m1 moe_gate_up_swiglu",
        ""
    );
    check_run!(
        h.env,
        h.sgl(4, 12, MoePass::Verify),
        "gqa_flash_decoding batch_hot_meta gate_up_swiglu_grouped",
        ""
    );
    check_run!(
        h.env,
        h.sgl(16, 0, MoePass::Prefill),
        "xmx_prefill_forward_impl prefill_hot_meta gate_up_swiglu_grouped",
        ""
    );
}

#[test]
fn compiled_dc_box_sparse_decode_gqa128_strict() {
    let dc_cfg = DcBoxConfig {
        min_context_tokens: 512,
        sink_pages: 1,
        local_window_pages: 2,
        top_k_ub: 2,
        top_k_mid: 1,
    };
    let (pos_long, pos_short) = (15 * KV_PAGE_TOKENS + 9, 3 * KV_PAGE_TOKENS + 5);
    let mut h128 = CompiledPagedHarness::open(&base_cfg(
        ModelFamily::Qwen3Dense,
        [2, 512, 1024, 4, 2, 128, 1024],
    ));
    h128.kv_quant = KvQuantMode::K8V4;
    let sparse_pt128 = h128.env.alloc("sparse_pt", 64 * 4);
    let w128 = (
        "qknorm_rope_kvwrite",
        core::mem::offset_of!(xedeek_gpu::FusedQknormRopeKvwriteParams, page_table),
        core::mem::offset_of!(xedeek_gpu::FusedQknormRopeKvwriteParams, pos_start_imm),
    );
    let r128 = (
        "gqa_flash_decoding",
        core::mem::offset_of!(xedeek_gpu::GqaFlashDecodeParams, page_table),
        core::mem::offset_of!(xedeek_gpu::GqaFlashDecodeParams, pos_start_imm),
    );
    let s0 = h128.env.sink.launch_count();
    h128.sgl(1, pos_long, MoePass::Decode).unwrap();
    assert_decode_pt_pos(
        &h128.env,
        s0,
        w128,
        r128,
        (
            h128.pt_addrs[0],
            pos_long as i32,
            h128.pt_addrs[0],
            pos_long as i32,
        ),
    );
    let below = build_dc_box_sparse_override(2, 2, 128, pos_short, &dc_cfg, sparse_pt128);
    let s1 = h128.env.sink.launch_count();
    h128.run_with(
        ExecBatch::Single {
            slot: 0,
            m: 1,
            pos_start: pos_short,
        },
        MoePass::Decode,
        SparseOverrideSource::Slice(&below, 2),
    )
    .unwrap();
    assert_decode_pt_pos(
        &h128.env,
        s1,
        w128,
        r128,
        (
            h128.pt_addrs[0],
            pos_short as i32,
            h128.pt_addrs[0],
            pos_short as i32,
        ),
    );
    let active128 = build_dc_box_sparse_override(2, 2, 128, pos_long, &dc_cfg, sparse_pt128);
    let exp_sp128 = active128[0].unwrap().sparse_pos;
    let s2 = h128.env.sink.launch_count();
    h128.run_with(
        ExecBatch::Single {
            slot: 0,
            m: 1,
            pos_start: pos_long,
        },
        MoePass::Decode,
        SparseOverrideSource::Slice(&active128, 2),
    )
    .unwrap();
    assert_decode_pt_pos(
        &h128.env,
        s2,
        w128,
        r128,
        (h128.pt_addrs[0], pos_long as i32, sparse_pt128, exp_sp128),
    );
}

#[test]
fn compiled_dc_box_sparse_decode_gqa256_strict() {
    let dc_cfg = DcBoxConfig {
        min_context_tokens: 512,
        sink_pages: 1,
        local_window_pages: 2,
        top_k_ub: 2,
        top_k_mid: 1,
    };
    let pos_long = 15 * KV_PAGE_TOKENS + 9;
    let mut h256 = CompiledPagedHarness::open(&qwen38_cfg(1024));
    h256.kv_quant = KvQuantMode::K8V4;
    let sparse_pt256 = h256.env.alloc("sparse_pt_256", 64 * 4);
    let active256 = build_dc_box_sparse_override(1, 2, 256, pos_long, &dc_cfg, sparse_pt256);
    let exp_sp256 = active256[0].unwrap().sparse_pos;
    let s3 = h256.env.sink.launch_count();
    h256.run_with(
        ExecBatch::Single {
            slot: 0,
            m: 1,
            pos_start: pos_long,
        },
        MoePass::Decode,
        SparseOverrideSource::Slice(&active256, 2),
    )
    .unwrap();
    assert_decode_pt_pos(
        &h256.env,
        s3,
        (
            "qknorm_prope_kvwrite",
            core::mem::offset_of!(xedeek_gpu::QknormPropeKvwriteParams, page_table),
            core::mem::offset_of!(xedeek_gpu::QknormPropeKvwriteParams, pos_start_imm),
        ),
        (
            "gqa_decode_256",
            core::mem::offset_of!(xedeek_gpu::Gqa256Params, page_table),
            core::mem::offset_of!(xedeek_gpu::Gqa256Params, pos_start_imm),
        ),
        (h256.pt_addrs[0], pos_long as i32, sparse_pt256, exp_sp256),
    );
}

#[test]
fn compiled_multimodal_1stream_and_per_slot_mrope_strict() {
    use xedeek_runtime::api::{MultimodalEmbedding, MultimodalPayload};

    let mm = MultimodalEmbedding {
        token_offset: 2,
        grid_thw: [1, 4, 4],
        content_hash: [0x5A; 16],
        payload: MultimodalPayload::Encoded(std::sync::Arc::from(vec![77u16; 4 * 512])),
    };
    let (cos_b, sin_b, delta) = build_mrope_cos_sin_tables(
        MropeShape {
            prompt_len: 8,
            cap_tokens: 16,
            half_rot: 64,
            rope_theta: 1_000_000.0,
            hidden_size: 512,
            geom: MultimodalGeometry {
                mrope_section: [16, 24, 24],
                mrope_interleaved: false,
                residual_streams: 1,
            },
        },
        std::slice::from_ref(&mm),
    )
    .expect("qwen3-vl mrope build");
    assert_eq!(
        (cos_b.len(), sin_b.len(), delta),
        (16 * 64 * 4, 16 * 64 * 4, -2)
    );
    let mut emb_buf = vec![11u16; 8 * 512];
    overlay_multimodal_embeddings(&[mm], 0, 8, 512, 1, bytemuck::cast_slice_mut(&mut emb_buf))
        .expect("1-stream splice");
    assert_eq!(
        (emb_buf[0], emb_buf[2 * 512], emb_buf[6 * 512]),
        (11, 77, 11)
    );

    let mut h128 = CompiledPagedHarness::open(&base_cfg(
        ModelFamily::Qwen3Dense,
        [1, 512, 1024, 4, 2, 128, 256],
    ));
    let mm_rope0 = h128.env.rope(256, 128, 4);
    let base_rope1 = h128.rope[1];
    h128.rope[0] = mm_rope0;
    let s0 = h128.env.sink.launch_count();
    h128.run_with(
        ExecBatch::Multi {
            slots: &[0, 1],
            positions: &[8, 24],
        },
        MoePass::Decode,
        SparseOverrideSource::None,
    )
    .expect("mixed GQA-128 batch");
    let got128 = collect_kvwrite_rope_addrs(
        &h128.env,
        s0,
        "qknorm_rope_kvwrite",
        core::mem::offset_of!(xedeek_gpu::FusedQknormRopeKvwriteParams, rope_cos),
        core::mem::offset_of!(xedeek_gpu::FusedQknormRopeKvwriteParams, rope_sin),
    );
    assert_eq!(got128, vec![mm_rope0, base_rope1]);

    let mut h256 = CompiledPagedHarness::open(&qwen38_cfg(256));
    let mm_rope256 = h256.env.rope(256, 64, 4);
    let base_rope256 = h256.rope[1];
    h256.rope[0] = mm_rope256;
    let s1 = h256.env.sink.launch_count();
    h256.run_with(
        ExecBatch::Multi {
            slots: &[0, 1],
            positions: &[6, 18],
        },
        MoePass::Decode,
        SparseOverrideSource::None,
    )
    .expect("mixed GDN+GQA-256 batch");
    let got256 = collect_kvwrite_rope_addrs(
        &h256.env,
        s1,
        "qknorm_prope_kvwrite",
        core::mem::offset_of!(xedeek_gpu::QknormPropeKvwriteParams, rope_cos),
        core::mem::offset_of!(xedeek_gpu::QknormPropeKvwriteParams, rope_sin),
    );
    assert_eq!(got256, vec![mm_rope256, base_rope256]);
}

const DEV_16G: u64 = 16 * 1024 * 1024 * 1024;

fn budget_moe_cfg(vocab_size: u32) -> ModelConfig {
    let cfg = ModelConfig {
        num_hidden_layers: 48,
        hidden_size: 2048,
        intermediate_size: 768,
        num_attention_heads: 32,
        num_key_value_heads: 4,
        head_dim: 128,
        vocab_size,
        active_lm_head_vocab: vocab_size,
        family: ModelFamily::HybridMoe,
        moe: MoeConfig {
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 768,
            ..MoeConfig::default()
        },
        ..Default::default()
    };
    cfg.validate().unwrap();
    cfg
}

#[test]
fn resolve_hot_capacity_fits_128_pure_gpu_and_drops_with_350mib_reserve() {
    use super::super::budget::{projection_bytes, resolve_vram_budget};
    let cfg = budget_moe_cfg(151_936);
    let opts_full = CompiledLoadOptions {
        max_ctx: 2048,
        vram_cap_bytes: Some(15_930_000_000),
        ..Default::default()
    };
    let proj =
        |lm, qkv, o| projection_bytes(&cfg, cfg.vocab_size as usize, lm, [(qkv, o); 48]).unwrap();
    let projections = proj(
        TensorDType::Q8_0,
        TensorDType::W4A16G128,
        TensorDType::W4A16G128,
    );
    let full =
        resolve_vram_budget(&cfg, &opts_full, projections, 2_433_024, 2048, DEV_16G).unwrap();
    assert_eq!((full.hot_cap, full.shared_kv_pages), (128, 32));

    let mixed = proj(TensorDType::F16, TensorDType::F16, TensorDType::W4A16G128);
    assert_eq!(mixed, 1_836_580_864);
    assert!(
        resolve_vram_budget(&cfg, &opts_full, mixed, 2_433_024, 2048, DEV_16G)
            .unwrap()
            .hot_cap
            < full.hot_cap
    );

    let opts_draft = CompiledLoadOptions {
        vram_extra_reserve_bytes: 350 * 1024 * 1024,
        ..opts_full
    };
    let draft =
        resolve_vram_budget(&cfg, &opts_draft, projections, 2_433_024, 2048, DEV_16G).unwrap();
    assert!((120..128).contains(&draft.hot_cap));
}

#[test]
fn resolve_vram_budget_uses_shared_kv_pool_preserving_hot_residency() {
    use super::super::budget::{projection_bytes, resolve_vram_budget};
    let cfg = budget_moe_cfg(151_936);
    let opts_b1 = CompiledLoadOptions {
        max_ctx: 8192,
        max_batch_size: 1,
        vram_cap_bytes: Some(16_514_146_304),
        ..Default::default()
    };
    let opts_b4 = CompiledLoadOptions {
        max_batch_size: 4,
        ..opts_b1.clone()
    };
    let projections = projection_bytes(
        &cfg,
        cfg.vocab_size as usize,
        TensorDType::W4A16G128,
        [(TensorDType::W4A16G128, TensorDType::W4A16G128); 48],
    )
    .unwrap();
    let b1 = resolve_vram_budget(&cfg, &opts_b1, projections, 2_433_024, 8192, DEV_16G).unwrap();
    let b4 = resolve_vram_budget(&cfg, &opts_b4, projections, 2_433_024, 8192, DEV_16G).unwrap();
    assert_eq!((b1.hot_cap, b4.hot_cap), (128, 128));
    assert!((128..=512).contains(&b4.shared_kv_pages));
}

#[test]
fn resolve_vram_budget_accounts_for_gguf_w4a16_g32_asym_and_q8_non_expert_weights() {
    use super::super::budget::{projection_bytes, resolve_vram_budget};
    let cfg = budget_moe_cfg(151_901);
    let under_est = projection_bytes(
        &cfg,
        cfg.vocab_size as usize,
        TensorDType::W4A16G32Asym,
        [(TensorDType::W4A16G128, TensorDType::W4A16G128); 48],
    )
    .unwrap();
    let exact_q8 = projection_bytes(
        &cfg,
        (cfg.vocab_size as usize).next_multiple_of(64),
        TensorDType::Q8_0,
        [(TensorDType::Q8_0, TensorDType::Q8_0); 48],
    )
    .unwrap();
    assert!(exact_q8 > under_est + 300 * 1024 * 1024);

    let opts = CompiledLoadOptions {
        max_ctx: 4096,
        vram_cap_bytes: Some(15_932_313_600),
        ..Default::default()
    };
    let old = resolve_vram_budget(&cfg, &opts, under_est, 2_949_120, 4096, DEV_16G).unwrap();
    let exact = resolve_vram_budget(&cfg, &opts, exact_q8, 2_949_120, 4096, DEV_16G).unwrap();
    assert!(exact.hot_cap < old.hot_cap);
    let kv_bytes = exact.shared_kv_pages * 48 * 2 * (4 * 64 * 128 + 4 * 64 * 2);
    assert!(
        ((exact_q8 + exact.hot_cap * 48 * 2_949_120 + kv_bytes + 32 * 1024 * 1024) as u64)
            <= exact.vram_cap_bytes
    );
}

#[test]
fn peephole_fusion_reduces_ops_and_preserves_residual_norm_fusion() {
    let mut cfg = base_cfg(ModelFamily::GptOssMoe, [4, 320, 256, 4, 2, 64, 256]);
    cfg.mixer.swa_window_size = 128;
    cfg.mixer.global_attn_stride = 2;
    cfg.mixer.attn_sinks = true;
    cfg.moe.moe_intermediate_size = 256;
    cfg.moe.num_experts = 8;
    cfg.moe.num_experts_per_tok = 2;
    cfg.moe.swiglu_limit = 7.0;
    let plan = ModelPlan::from_config(&cfg).unwrap();
    let prog = CompiledProgram::compile(
        &plan,
        &LowerConfig {
            pad_k: 384,
            swa_ring_cap: 640,
            kv_quant: KvQuantMode::Q8_0,
            use_gpt_oss_swiglu: true,
        },
    )
    .unwrap();
    let (ds, ps) = (prog.decode_stats(), prog.prefill_stats());
    assert_eq!(ds.ops_before, prog.unfused_op_count());
    assert!(ds.ops_after < ds.ops_before);
    assert_eq!(
        (
            ds.pad_elisions,
            ds.qkv_rope_kv_fusions,
            ds.oproj_residual_fusions,
            ds.final_norm_lm_head_fusions
        ),
        (5, 4, 4, 1)
    );
    assert_eq!(
        (
            ps.pad_elisions,
            ps.qkv_rope_kv_fusions,
            ps.oproj_residual_fusions,
            ps.final_norm_lm_head_fusions
        ),
        (0, 4, 4, 1)
    );
    let raw_rn = vec![
        FusedOp::AddResidual {
            acc: WsSlot::Residual,
            addend: WsSlot::MlpOut,
        },
        FusedOp::RmsNorm {
            src: WsSlot::Residual,
            norm: 1,
            dst: WsSlot::Norm,
        },
    ];
    let (fused_rn, rn_stats) = peephole_fuse(raw_rn, true);
    assert_eq!(rn_stats.residual_norm_fusions, 1);
    assert_eq!(
        fused_rn,
        vec![FusedOp::FusedResidualRmsNorm {
            acc: WsSlot::Residual,
            addend: WsSlot::MlpOut,
            norm: 1,
            norm_dst: WsSlot::Norm,
        }]
    );
}

#[test]
fn compiled_minicpm5_gated_gqa128_noaux_tc_and_shared_expert_offline_abi() {
    use super::super::budget::{projection_bytes, resolve_vram_budget};
    use crate::causal_target::ExpertByteLens;
    let mut cfg = base_cfg(ModelFamily::HybridMoe, [2, 512, 1024, 4, 2, 128, 256]);
    cfg.mixer.has_qk_norm = false;
    cfg.mixer.attn_gate_type = AttnGateType::Sigmoid;
    cfg.moe = MoeConfig {
        num_experts: 8,
        num_experts_per_tok: 2,
        moe_intermediate_size: 256,
        norm_topk_prob: true,
        decoder_sparse_step: 1,
        num_shared_experts: 1,
        shared_inter: 256,
        router_use_sigmoid: true,
        first_k_dense_replace: 1,
        n_group: 1,
        topk_group: 1,
        routed_scaling_factor: 3.66,
        ..MoeConfig::default()
    };
    let mut h = CompiledPagedHarness::open(&cfg);
    assert!(h
        .program
        .decode_ops()
        .iter()
        .any(|op| matches!(op, FusedOp::DenseMlp { layer: 0, .. })));
    assert!(h.program.decode_ops().iter().any(|op| matches!(
        op,
        FusedOp::MoeBlock {
            layer: 1,
            moe_idx: 0,
            router: CompiledRouterKind::NoAuxTc,
            ..
        }
    )));
    assert!(h
        .program
        .decode_ops()
        .iter()
        .any(|op| matches!(op, FusedOp::SharedExpert { layer: 1, .. })));

    check_run!(
        h.env,
        h.sgl(1, 0, MoePass::Decode),
        "gqa_flash_decoding zero_pad_rows_f16 dhc_gated_mix residual_add_f16 mla_router_logits_m1 mla_router_select_m1 mla_silu_mul_f16",
        ""
    );
    check_run!(
        h.env,
        h.sgl(16, 1, MoePass::Prefill),
        "xmx_prefill_forward_impl zero_pad_rows_f16 dhc_gated_mix residual_add_f16 mla_router_noaux_tc mla_silu_mul_f16",
        ""
    );

    // Full MiniCPM5-15B-A2.5B Q4_K_M (`W4A16_G32_ASYM`) fits all 160/160 experts in 16 GiB A770 VRAM.
    let mut full = base_cfg(
        ModelFamily::HybridMoe,
        [28, 2048, 8192, 32, 2, 128, 524_288],
    );
    full.vocab_size = 130_560;
    full.active_lm_head_vocab = 130_560;
    full.mixer.has_qk_norm = false;
    full.mixer.attn_gate_type = AttnGateType::Sigmoid;
    full.moe.num_experts = 160;
    full.moe.num_experts_per_tok = 16;
    full.moe.moe_intermediate_size = 512;
    full.moe.first_k_dense_replace = 1;
    full.moe.num_shared_experts = 1;
    full.moe.shared_inter = 512;
    full.moe.router_use_sigmoid = true;
    full.moe.routed_scaling_factor = 3.66;
    let proj = projection_bytes(
        &full,
        130_560usize.next_multiple_of(64),
        TensorDType::Q8_0,
        [(TensorDType::Q8_0, TensorDType::W4A16G32Asym); 28],
    )
    .unwrap();
    let exp_b = ExpertByteLens::compute(
        ExpertQuant::W4A16G32Asym,
        ExpertQuant::W4A16G32Asym,
        2048,
        512,
    )
    .total_bytes();
    let b = resolve_vram_budget(
        &full,
        &CompiledLoadOptions {
            max_ctx: 32_768,
            ..Default::default()
        },
        proj,
        exp_b,
        32_768,
        DEV_16G,
    )
    .unwrap();
    assert_eq!(b.hot_cap, 160);
}

#[test]
fn paged_rope_table_uses_f32_bytes_matching_kernel_abi() {
    use super::super::loader::{build_rope_table_bytes, RopeTablePrecision};
    let mut cfg = base_cfg(ModelFamily::HybridMoe, [2, 2048, 8192, 32, 2, 128, 16_384]);
    cfg.rope_theta = 5_000_000.0;
    let rot_dim = paged_rotary_dim(&cfg, 0);
    assert_eq!(rot_dim, 128);
    let (cos_f32, sin_f32) =
        build_rope_table_bytes(&cfg, 16_384, rot_dim, RopeTablePrecision::F32).unwrap();
    let (cos_f16, sin_f16) =
        build_rope_table_bytes(&cfg, 16_384, rot_dim, RopeTablePrecision::F16).unwrap();
    // Paged GQA-128/256 kernels read `const float* rope_cos/rope_sin` (4 B/elem = 4 MiB at 16K).
    assert_eq!(cos_f32.len(), 16_384 * 64 * 4);
    assert_eq!(sin_f32.len(), 16_384 * 64 * 4);
    assert_eq!(cos_f16.len(), 16_384 * 64 * 2);
    assert_eq!(sin_f16.len(), 16_384 * 64 * 2);
    let c0 = f32::from_le_bytes(cos_f32[0..4].try_into().unwrap());
    let s0 = f32::from_le_bytes(sin_f32[0..4].try_into().unwrap());
    assert!((c0 - 1.0).abs() < 1e-6);
    assert!(s0.abs() < 1e-6);
}
