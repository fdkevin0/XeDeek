//! Offline [`xedeek_gpu::RecordingComputeSink`] contract tests for MLA + Hybrid MoE inside [`super::CompiledEngine`].

use xedeek_core::arch::{ChannelMixerSpec, EngineRoute, ModelPlan};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_gpu::DeviceArena;

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::kv::dc_box::DcBoxConfig;
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::WeightQuant;
use crate::models::offline_harness::{
    assert_strict_boundaries, base_cfg, check_run, Bump, SyntheticModelHarness,
};
use crate::state::StateArena;
use crate::telemetry::op_profiler::OpClass;
use crate::EngineError;

use super::super::exec::execute_program;
use super::super::loader::build_compiled_state_layout;
use super::super::*;

fn sep_mlp(w: &mut Bump, inter: usize, h: usize) -> SeparateMlpWeights {
    let q = WeightQuant::W4A16G128;
    SeparateMlpWeights {
        gate: w.lin(q, inter, h),
        up: w.lin(q, inter, h),
        down: w.lin(q, h, inter),
    }
}

struct CompiledMlaHarness {
    env: SyntheticModelHarness,
    cfg: ModelConfig,
    plan: ModelPlan,
    program: CompiledProgram,
    weight_arena: DeviceArena,
    state_arena: StateArena,
    ws_arena: DeviceArena,
    norm_weights: Vec<DevSlice>,
    ws: CompiledWsSlices,
    layers: Vec<CompiledLayerWeights>,
    kv_planes: Vec<CompiledQuadIds>,
    addrs: CompiledStaticAddrs,
}

fn synthetic_mla_cfg() -> ModelConfig {
    let mut cfg = base_cfg(ModelFamily::MlaMoe, [2, 512, 512, 4, 4, 192, 256]);
    cfg.mixer.q_lora_rank = 256;
    cfg.mixer.kv_lora_rank = MLA_KV_LORA_RANK as u32;
    cfg.mixer.qk_nope_head_dim = 128;
    cfg.mixer.qk_rope_head_dim = MLA_ROPE_DIM as u32;
    cfg.mixer.v_head_dim = 128;
    cfg.moe.first_k_dense_replace = 1;
    cfg.moe.moe_intermediate_size = 256;
    cfg.moe.shared_inter = 256;
    cfg.moe.num_shared_experts = 1;
    cfg.moe.num_experts = 16;
    cfg.moe.num_experts_per_tok = 4;
    cfg.moe.n_group = 2;
    cfg.moe.topk_group = 1;
    cfg.moe.norm_topk_prob = true;
    cfg.moe.routed_scaling_factor = 1.0;
    cfg
}

impl CompiledMlaHarness {
    fn open(max_slots: usize) -> Self {
        let mut env = SyntheticModelHarness::open();
        let cfg = synthetic_mla_cfg();
        let plan = ModelPlan::from_config(&cfg).unwrap();
        let sb = build_compiled_state_layout(&plan, &cfg, 256, 16, max_slots).unwrap();
        let lcfg = LowerConfig {
            pad_k: 512,
            swa_ring_cap: 0,
            kv_quant: KvQuantMode::Q8_0,
            use_gpt_oss_swiglu: false,
        };
        let program = CompiledProgram::compile(&plan, &lcfg).unwrap();
        let st_base = env.alloc(
            "mla_state",
            (sb.layout.total_reserved_bytes() + 65_536) as u64,
        );
        let state_arena = sb.layout.materialize_synthetic(st_base).unwrap();
        let (ws_arena, ws) =
            env.layout::<CompiledWsSlices>("mla_ws", compiled_ws_spec_full(&cfg, 0, 16, 0, false));
        let (w4, eq) = (
            WeightQuant::W4A16G128,
            (ExpertQuant::W4A16G128, ExpertQuant::W4A16G128),
        );
        let mut w = env.weights();
        let mut norm_weights = Vec::with_capacity(5);
        let layers = plan
            .layers
            .iter()
            .map(|lp| {
                norm_weights.push(w.s());
                norm_weights.push(w.s());
                let (q_a_proj, kv_a_proj) = w.pair(w4, 256, MLA_KV_LORA_RANK + MLA_ROPE_DIM, 512);
                let channel_mixer = match lp.channel_mixer {
                    ChannelMixerSpec::DenseMlp {
                        intermediate_size, ..
                    } => ChannelMixerWeights::Dense(DenseMlpWeights::Separate(sep_mlp(
                        &mut w,
                        intermediate_size as usize,
                        512,
                    ))),
                    ChannelMixerSpec::SparseMoe { .. } => {
                        ChannelMixerWeights::Moe(MoeLayerWeights {
                            router_w: w.s(),
                            router_bias: w.s(),
                            quants: eq,
                            experts: w.exp(eq, [16, 512, 256], false),
                            experts_gu_bias: DevSlice::null(),
                            experts_dn_bias: DevSlice::null(),
                            shared_mlp: Some(sep_mlp(&mut w, 256, 512)),
                        })
                    }
                    ChannelMixerSpec::None => unreachable!(),
                };
                CompiledLayerWeights {
                    token_mixer: TokenMixerWeights::Mla(MlaAttnWeights {
                        q_a_proj,
                        q_a_norm: w.s(),
                        q_b_proj: w.lin(w4, 4 * (128 + MLA_ROPE_DIM), 256),
                        kv_a_proj,
                        qkv_a_fused: true,
                        kv_a_norm: w.s(),
                        kv_b_proj: w.lin(WeightQuant::Q8G128, 1024, MLA_KV_LORA_RANK),
                        w_uk_t_q8: w.s(),
                        w_uk_t_sc: w.s(),
                        o_proj: w.lin(w4, 512, 512),
                    }),
                    channel_mixer,
                }
            })
            .collect();
        norm_weights.push(w.s());
        let (rope_cos, rope_sin) = env.rope(256, MLA_ROPE_DIM, 2);
        let addrs = CompiledStaticAddrs::uniform(
            rope_cos,
            rope_sin,
            0,
            env.alloc("mla_st", (16 * 2) as u64),
        );
        Self {
            env,
            cfg,
            plan,
            program,
            weight_arena: w.arena,
            state_arena,
            ws_arena,
            norm_weights,
            ws,
            layers,
            kv_planes: sb.kv_planes,
            addrs,
        }
    }

    fn run_batch(
        &mut self,
        batch: ExecBatch<'_>,
        sparse_overrides: SparseOverrideSource<'_>,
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
            kv: CompiledKvView::Arena {
                kv_planes: &self.kv_planes,
                page_table: self.addrs.page_table,
                kv_quant: KvQuantMode::Q8_0,
            },
            gdn_planes: None,
            mamba2_planes: None,
            qsa_k_idx_planes: &[],
            gdp_planes: &[],
            dsa_planes: &[],
            ws: &self.ws,
            nvfp4_seq: None,
            addrs: self.addrs,
            sparse_overrides,
            pad_k: 0,
            prefill_chunk_m: 16,
            batch,
            lm_mode: CompiledLmMode::LastOnly {
                write_logits_f32: false,
            },
            moe_pass: if batch.m() == 1 {
                MoePass::Decode
            } else {
                MoePass::Prefill
            },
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
        execute_program(ops, &mut ctx, &mut self.env.sink)
    }

    fn run(&mut self, m: usize, pos: usize) -> Result<(), EngineError> {
        self.run_batch(
            ExecBatch::Single {
                slot: 0,
                m,
                pos_start: pos,
            },
            SparseOverrideSource::None,
        )
    }
}

fn populate_compiled_mla_dc_box(
    dc_cfg: DcBoxConfig,
    num_layers: usize,
    total_pages: usize,
    needle_page: usize,
    zero_host_kv: bool,
) -> (
    CompiledDcBoxState,
    Vec<f32>,
    Vec<f32>,
    [Vec<u8>; 3],
    tempfile::TempDir,
) {
    let tmp = tempfile::tempdir().unwrap();
    let mla_layout = crate::kv::DcBoxLayout::new(MLA_KV_LORA_RANK, MLA_ROPE_DIM).unwrap();
    let mut state = CompiledDcBoxState::new(
        super::super::dc_box::CompiledDcBoxTarget::Mla(mla_layout),
        dc_cfg,
        (num_layers, total_pages, 1),
        Some(tmp.path()),
        zero_host_kv,
    )
    .unwrap();
    let q_nope: Vec<f32> = (0..4 * MLA_KV_LORA_RANK)
        .map(|i| if (i % 2) == 0 { 0.5 } else { -0.5 })
        .collect();
    let q_pe: Vec<f32> = (0..4 * MLA_ROPE_DIM)
        .map(|i| if (i % 2) == 0 { 0.4 } else { -0.4 })
        .collect();
    let [c_b, sc_b, pe_b] = mla_layout.mla_plane_bytes();
    let needle_planes = [vec![0x5Au8; c_b], vec![0xA5u8; sc_b], vec![0x3Cu8; pe_b]];
    for l in 0..num_layers {
        for p in 0..total_pages {
            let mut c_kv = vec![0.01f32; KV_PAGE_TOKENS * MLA_KV_LORA_RANK];
            let mut k_pe = vec![0.01f32; KV_PAGE_TOKENS * MLA_ROPE_DIM];
            if p == needle_page {
                for d in 0..MLA_KV_LORA_RANK {
                    c_kv[d] = q_nope[d] * 3.0;
                }
                for d in 0..MLA_ROPE_DIM {
                    k_pe[d] = q_pe[d] * 3.0;
                }
            }
            state.index.update_mla_page(l, p, &c_kv, &k_pe).unwrap();
            if p == needle_page {
                state
                    .spill_cold_page_direct(
                        l,
                        p,
                        [&needle_planes[0], &needle_planes[1], &needle_planes[2]],
                    )
                    .unwrap();
            }
        }
    }
    (state, q_nope, q_pe, needle_planes, tmp)
}

fn assert_compiled_mla_decode_positions(
    env: &SyntheticModelHarness,
    start: usize,
    exp_write_pos: i32,
    exp_decode_pos: i32,
) {
    let read_i32 = |b: &[u8], off: usize| i32::from_le_bytes(b[off..off + 4].try_into().unwrap());
    let (mut writes, mut decodes) = (0usize, 0usize);
    for l in &env.sink.launches()[start..] {
        if l.kernel_name.contains("mla_rope_kv_write") {
            let b = l.pod_bytes(0).unwrap();
            assert_eq!(
                read_i32(
                    b,
                    core::mem::offset_of!(xedeek_gpu::MlaRopeKvWriteParams, pos_start)
                ),
                exp_write_pos
            );
            writes += 1;
        } else if l.kernel_name.contains("mla_absorbed_decode") {
            let b = l.pod_bytes(0).unwrap();
            assert_eq!(
                read_i32(
                    b,
                    core::mem::offset_of!(xedeek_gpu::MlaAbsorbedDecodeParams, pos_start)
                ),
                exp_decode_pos
            );
            decodes += 1;
        }
    }
    assert!(writes > 0 && decodes > 0);
}

fn count_launches_since(env: &SyntheticModelHarness, start: usize, needle: &str) -> usize {
    env.sink.launches()[start..]
        .iter()
        .filter(|l| l.kernel_name.contains(needle))
        .count()
}

#[test]
fn compiled_mla_modes_batch_profiler_and_strict_boundaries() {
    let mut h = CompiledMlaHarness::open(2);
    assert_eq!(h.plan.route(), EngineRoute::Compiled);
    assert!(h.program.decode_ops().contains(&FusedOp::MlaAttention {
        layer: 0,
        visit: 0,
        src: WsSlot::Norm,
        acc: WsSlot::Residual,
    }));
    assert!(h.program.decode_ops().contains(&FusedOp::MoeBlock {
        layer: 1,
        moe_idx: 0,
        src: WsSlot::Norm,
        acc: WsSlot::Residual,
        router: CompiledRouterKind::NoAuxTc,
        act: CompiledMoeAct::SwiGlu,
    }));
    assert!(h.program.decode_ops().contains(&FusedOp::SharedExpert {
        layer: 1,
        src: WsSlot::Norm,
        acc: WsSlot::Residual,
    }));

    check_run!(
        h.env,
        h.run(1, 12),
        "w4a16_gemv_slm mla_absorbed_decode moe_gate_up_swiglu",
        "mla_unabsorbed"
    );
    check_run!(
        h.env,
        h.run(4, 12),
        "w4a16_dpas_verify mla_absorbed_decode gate_up_swiglu_grouped",
        "mla_unabsorbed"
    );
    check_run!(
        h.env,
        h.run(16, 0),
        "mla_unabsorbed_flash_prefill_slab down_reduce",
        "mla_absorbed_decode"
    );

    let b_start = h.env.sink.launch_count();
    h.run_batch(
        ExecBatch::Multi {
            slots: &[0, 1],
            positions: &[7, 19],
        },
        SparseOverrideSource::None,
    )
    .unwrap();
    assert_eq!(
        count_launches_since(&h.env, b_start, "mla_rope_kv_write"),
        4
    );
    assert_eq!(
        count_launches_since(&h.env, b_start, "mla_absorbed_decode"),
        4
    );

    let op_bytes = compute_compiled_op_bytes(
        &h.cfg,
        &h.norm_weights,
        &h.layers,
        (4096, 256, None, None),
        12,
        None,
    );
    assert!(op_bytes[OpClass::MlaAttn as usize] > 0);
    assert!(op_bytes[OpClass::DenseMlp as usize] > 0);
    assert!(op_bytes[OpClass::SharedExpert as usize] > 0);
    assert!(op_bytes[OpClass::MoeRouterPack as usize] > 0);
    assert!(op_bytes[OpClass::MoeW3Gu as usize] > 0);
    assert!(op_bytes[OpClass::MoeW4Dn as usize] > 0);

    assert_strict_boundaries!(h.env, h.ws_arena, h.ws.d_mla_q_abs, h.run(1, 0), "");
}

#[test]
fn compiled_mla_dc_box_absorbed_cold_page_selection_strict() {
    let mut h = CompiledMlaHarness::open(1);
    let total_pages = 16usize;
    let pos_long = (total_pages - 1) * KV_PAGE_TOKENS + 11;
    let dc_cfg = DcBoxConfig {
        min_context_tokens: 512,
        sink_pages: 1,
        local_window_pages: 2,
        top_k_ub: 2,
        top_k_mid: 1,
    };
    let (mut state, q_nope, q_pe, _planes, _tmp) =
        populate_compiled_mla_dc_box(dc_cfg, 2, total_pages, 6, false);

    assert!(state
        .prepare_mla_visit_slot((0, 0, 128, 1), &q_nope, &q_pe)
        .unwrap()
        .is_none());

    let sel0 = state
        .prepare_mla_visit_slot((0, 0, pos_long, 1), &q_nope, &q_pe)
        .unwrap()
        .unwrap();
    let sel1 = state
        .prepare_mla_visit_slot((1, 0, pos_long, 1), &q_nope, &q_pe)
        .unwrap()
        .unwrap();
    assert!(sel0.selected_pages.contains(&6) && sel1.selected_pages.contains(&6));
    assert_eq!(
        (sel0.fetched_cold_pages.len(), sel1.fetched_cold_pages.len()),
        (1, 1)
    );
    let exp_sparse_pos = state.sparse_override(0, 0).unwrap().sparse_pos;
    assert!((exp_sparse_pos as usize) < pos_long);

    let s0 = h.env.sink.launch_count();
    h.run(1, pos_long).unwrap();
    assert_compiled_mla_decode_positions(&h.env, s0, pos_long as i32, pos_long as i32);

    let s1 = h.env.sink.launch_count();
    h.run_batch(
        ExecBatch::Single {
            slot: 0,
            m: 1,
            pos_start: pos_long,
        },
        SparseOverrideSource::DcBox(&state),
    )
    .unwrap();
    assert_compiled_mla_decode_positions(&h.env, s1, pos_long as i32, exp_sparse_pos);
}

#[test]
fn compiled_mla_zero_host_kv_validation_and_direct_nvme_spill() {
    let tmp = tempfile::tempdir().unwrap();
    let not_a_dir = tmp.path().join("file_marker");
    std::fs::write(&not_a_dir, b"x").unwrap();

    let (default_dc, default_vram_toks) =
        plan_zero_host_kv_window(&CompiledLoadOptions::default(), 16_384).unwrap();
    assert_eq!(default_vram_toks, 16_384);
    assert!(default_dc.is_none());

    let missing_dir_opts = CompiledLoadOptions {
        zero_host_kv: true,
        kv_cache_dir: None,
        ..CompiledLoadOptions::default()
    };
    assert!(plan_zero_host_kv_window(&missing_dir_opts, 16_384).is_err());

    let file_dir_opts = CompiledLoadOptions {
        zero_host_kv: true,
        kv_cache_dir: Some(not_a_dir),
        ..CompiledLoadOptions::default()
    };
    assert!(plan_zero_host_kv_window(&file_dir_opts, 16_384).is_err());

    let valid_opts = CompiledLoadOptions {
        zero_host_kv: true,
        kv_cache_dir: Some(tmp.path().to_path_buf()),
        ..CompiledLoadOptions::default()
    };
    let (zh_dc, zh_vram_toks) = plan_zero_host_kv_window(&valid_opts, 16_384).unwrap();
    assert!(zh_vram_toks < 16_384);
    assert!(zh_dc.is_some());

    let dc_cfg = DcBoxConfig {
        min_context_tokens: 512,
        sink_pages: 1,
        local_window_pages: 2,
        top_k_ub: 2,
        top_k_mid: 1,
    };
    assert!(CompiledDcBoxState::new(
        super::super::dc_box::CompiledDcBoxTarget::Mla(
            crate::kv::DcBoxLayout::new(MLA_KV_LORA_RANK, MLA_ROPE_DIM).unwrap()
        ),
        dc_cfg,
        (2, 16, 1),
        None,
        true
    )
    .is_err());

    let (mut state, q_nope, q_pe, needle_planes, _tmp2) =
        populate_compiled_mla_dc_box(dc_cfg, 2, 16, 6, true);
    assert!(state.is_zero_host_kv());
    assert_eq!(state.host_usm_kv_bytes(), 0);
    assert_eq!(state.vram_hot_pages(), dc_cfg.max_selected_pages());
    assert!(!state.vram_resident[0][6]);

    let archive = state.cold_archive.as_ref().unwrap();
    let block_path = archive.block_path(crate::ColdBlockKey::new(0, 0, 6));
    let on_disk_len = std::fs::metadata(&block_path).unwrap().len() as usize;
    assert_eq!(on_disk_len % xedeek_sys::DIRECT_BLOCK_ALIGN, 0);

    let pos_long = 15 * KV_PAGE_TOKENS + 9;
    let sel = state
        .prepare_mla_visit_slot((0, 0, pos_long, 1), &q_nope, &q_pe)
        .unwrap()
        .unwrap();
    assert!(sel.selected_pages.contains(&6));
    assert_eq!(sel.fetched_cold_pages.len(), 1);

    let unpacked = state
        .cold_archive
        .as_ref()
        .unwrap()
        .unpack_mla_planes(&sel.fetched_cold_pages[0])
        .unwrap();
    assert_eq!(
        unpacked,
        [
            needle_planes[0].as_slice(),
            needle_planes[1].as_slice(),
            needle_planes[2].as_slice(),
        ]
    );
}

#[test]
fn gpt_oss_20b_native_dense_f16_fits_a770_16g_and_elides_zero_pad() {
    let mut cfg = base_cfg(ModelFamily::GptOssMoe, [24, 2880, 2880, 64, 8, 64, 201_088]);
    cfg.mixer.swa_window_size = 128;
    cfg.mixer.global_attn_stride = 2;
    cfg.mixer.attn_sinks = true;
    cfg.moe.moe_intermediate_size = 2880;
    cfg.moe.num_experts = 32;
    cfg.moe.num_experts_per_tok = 4;
    cfg.moe.swiglu_limit = 7.0;
    cfg.normalize_active_vocab();
    let (h, q, kv, v, nl, ne, inter) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.kv_dim() as usize,
        cfg.vocab_size as usize,
        cfg.num_hidden_layers as usize,
        cfg.moe.num_experts as usize,
        cfg.moe.moe_intermediate_size as usize,
    );
    let plan = ModelPlan::from_config(&cfg).unwrap();
    let prog = CompiledProgram::compile(
        &plan,
        &LowerConfig {
            pad_k: h,
            swa_ring_cap: 128,
            kv_quant: KvQuantMode::Q8_0,
            use_gpt_oss_swiglu: true,
        },
    )
    .unwrap();
    let has_pad = |ops: &[FusedOp]| ops.iter().any(|o| matches!(o, FusedOp::ZeroPadRows { .. }));
    assert!(!has_pad(prog.decode_ops()));
    assert!(!has_pad(prog.prefill_ops()));

    let lens = crate::causal_target::ExpertByteLens::compute(
        ExpertQuant::Mxfp4G32,
        ExpertQuant::Mxfp4G32,
        h,
        inter,
    );
    let expert_bytes = nl * ne * lens.total_bytes();
    let f16 = WeightQuant::F16;
    let dense_f16_bytes =
        nl * (f16.total_weight_bytes(q + 2 * kv, h) + f16.total_weight_bytes(h, q));
    let lm_head_f16_bytes = f16.total_weight_bytes(v, h);
    let kv_and_ws_bytes = 256 * 1024 * 1024;
    let total_vram = expert_bytes + dense_f16_bytes + lm_head_f16_bytes + kv_and_ws_bytes;
    let a770_cap = 15_744usize * 1024 * 1024;
    assert!(
        total_vram < a770_cap,
        "gpt-oss-20b native DenseF16 + MXFP4_G32 ({:.2} GiB) must fit 16 GiB Arc A770",
        total_vram as f64 / (1024.0 * 1024.0 * 1024.0)
    );
}

fn verify_dense_quant_sink_roundtrip(q: WeightQuant, expected_sub: &str) {
    use xedeek_gpu::ComputeSink as _;
    let mut env = SyntheticModelHarness::open();
    let (n, k, m_vals) = (64usize, 256usize, [1i32, 4, 8, 16]);
    let mut wb = env.weights();
    let w_lin = wb.lin(q, n, k);
    let w_gu = wb.lin(q, 2 * n, k);
    let bias = wb.s();
    let w_arena = wb.arena;

    let mut wsb = env.weights();
    let (x, y, logits) = (wsb.s(), wsb.s(), wsb.s());
    let mut ws_arena = wsb.arena;

    for m in m_vals {
        w_lin
            .linear_f16(
                &env.catalog,
                &mut env.sink,
                &w_arena,
                &mut ws_arena,
                (x, y),
                m,
            )
            .unwrap();
        env.sink.append_barrier().unwrap();
        w_lin
            .linear_bias_residual(
                &env.catalog,
                &mut env.sink,
                &w_arena,
                &mut ws_arena,
                (x, y, bias, true),
                m,
            )
            .unwrap();
        env.sink.append_barrier().unwrap();
        crate::linear_dispatch::dispatch_shared_gu_silu(
            &env.catalog,
            &mut env.sink,
            q,
            x.addr(),
            w_gu.w.addr(),
            w_gu.s.addr(),
            0,
            None,
            y.addr(),
            m,
            n as i32,
            k as i32,
        )
        .unwrap();
        env.sink.append_barrier().unwrap();
        crate::linear_dispatch::dispatch_lm_head_f32(
            &env.catalog,
            &mut env.sink,
            q,
            x.addr(),
            w_lin.w.addr(),
            w_lin.s.addr(),
            logits.addr(),
            (m, n as i32, k as i32),
        )
        .unwrap();
        env.sink.append_barrier().unwrap();
    }
    assert!(env
        .sink
        .launches()
        .iter()
        .any(|l| l.kernel_name.contains(expected_sub)));
    assert_eq!(env.sink.launches().len(), 16);
}

#[test]
fn dense_quant_and_f16_bias_dispatch_pass_strict_sink() {
    verify_dense_quant_sink_roundtrip(WeightQuant::Mxfp8G32, "MxFp8G32Policy");
    verify_dense_quant_sink_roundtrip(WeightQuant::Fp8E4M3, "MxFp8G32Policy");
    verify_dense_quant_sink_roundtrip(WeightQuant::Q6K, "Q6KPolicy");
    verify_dense_quant_sink_roundtrip(WeightQuant::Q5K, "Q5KPolicy");
    verify_dense_quant_sink_roundtrip(WeightQuant::F16, "launch_dense_f16");
}
