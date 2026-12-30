//! Offline [`xedeek_gpu::RecordingComputeSink`] tests for WideResidual (`NemoChonk`: GDP + DSA +
//! Latent MXFP4 MoE), parallel `BF16 -> Q8_0` packing, L2 NVMe `XDNCPFX1` prefix cache roundtrips,
//! dense VRAM sizing, and embedded Depth-3 MTP coupled sampling inside [`super::super::CompiledEngine`].

use std::sync::atomic::{AtomicUsize, Ordering};

use half::{bf16, f16};
use xedeek_core::arch::{ChannelMixerSpec, EngineRoute, ModelPlan, TokenMixerSpec};
use xedeek_core::model_registry::WeightPrecision;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::quant::q8::quantize_pack_q8_g128;
use xedeek_core::quant::w4a16::{
    dequantize_unpack_w4a16_g128, quantize_pack_w4a16_g128, ref_gemm_w4a16_g128,
};
use xedeek_core::{
    ModelConfig, ModelFamily, NemoChonkBlock, NemoChonkConfig, NemoChonkFfnKind, NemoChonkMixerKind,
};
use xedeek_gpu::{ComputeSink, DeviceArena};
use xedeek_runtime::api::StopTokens;
use xedeek_runtime::sampler::SamplingParams;

use crate::causal_target::{AdaptiveKMode, DevSlice, ExpertQuant, SpeculativeStats, MAX_VERIFY_M};
use crate::kv::nvme_cache::{checked_segment_total, split_segments, NvmeStateCache};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::WeightQuant;
use crate::lm_head::LM_VERIFY_TOPK;
use crate::models::causal::rmsnorm_f16_typed;
use crate::models::offline_harness::*;
use crate::moe::{MoePass, SplitRoutedStep};
use crate::policy::{PromptLookupIndex, SpecGateState, SpecRuntimeGateConfig};
use crate::spec_driver::{
    initial_recent, run_spec_loop_auto, sample_mtp_topk_draft, CommitAccounting, CoupledSampler,
    CoupledSamplingMode, DraftRoundCtx, DraftStepDecision, DraftedBurst, MtpAdaptiveKController,
    MtpDraftSession, RoundReport, SpecIndexes, SpecLoopState, SpecSession, VerifyCommit,
};
use crate::state::StateArena;
use crate::EngineError;

use super::super::budget::plan_wide_res_vram_budget;
use super::super::exec::execute_program;
use super::super::loader::build_compiled_state_layout;
use super::super::loader::wide_res::{
    cold_load_worker_count, dense_proj_quant, estimate_dense_bytes,
    format_wide_res_weight_precision, pack_bf16_parts_q8_parallel, pack_bf16_parts_w4a16_parallel,
    run_bounded_pipeline, ProjectionSensitivityRole,
};
use super::super::ops::dsa::{resolve_dsa_ik_state, run_dsa_mixer_sink, DsaExecEnv};
use super::super::ops::ffn::{
    dispatch_latent_finish_post, dispatch_latent_route_kernels, dispatch_latent_shared_raw,
    dispatch_resident_split_mxfp4,
};
use super::super::spec::PendingMtpSync;
use super::super::wide_prefix::{
    nemochonk_nvme_fingerprint, NemoChonkPrefixHeader, NEMOCHONK_PFX_HEADER_BYTES,
};
use super::super::*;

fn conn(w: &mut Bump) -> WideResConn {
    WideResConn {
        read_w: w.s(),
        write_w: w.s(),
        ret_w: w.s(),
    }
}

fn build_dsa_weights(w: &mut Bump, d: &NemoChonkDims, wp: WeightPrecision) -> DsaLayerWeights {
    use ProjectionSensitivityRole::{Indexer, LargeMatmul};
    let qd = d.n_heads * d.head_dim;
    let q = |role, r, c| dense_proj_quant(wp, role, r, c);
    DsaLayerWeights {
        wqkv: w.lin(
            q(LargeMatmul, qd + 2 * d.head_dim, d.dim),
            qd + 2 * d.head_dim,
            d.dim,
        ),
        wo: w.lin(q(LargeMatmul, d.dim, qd), d.dim, qd),
        idx_q_norm_w: w.s(),
        idx_q_norm_b: w.s(),
        idx_k_norm_w: w.s(),
        idx_k_norm_b: w.s(),
        idx_wq_b: w.lin(
            q(Indexer, d.idx_heads * d.idx_dim, d.dim),
            d.idx_heads * d.idx_dim,
            d.dim,
        ),
        idx_wk: w.lin(q(Indexer, d.idx_dim, d.dim), d.idx_dim, d.dim),
        idx_weights_proj: w.lin(
            q(Indexer, d.idx_heads.next_multiple_of(16), d.dim),
            d.idx_heads.next_multiple_of(16),
            d.dim,
        ),
    }
}

fn build_latent_moe_weights(
    w: &mut Bump,
    d: &NemoChonkDims,
    wp: WeightPrecision,
    moe_layer_idx: Option<usize>,
) -> LatentMoeWeights {
    use ProjectionSensitivityRole::{LargeMatmul, SensitiveGating};
    let eq = (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32);
    let q = |role, r, c| dense_proj_quant(wp, role, r, c);
    LatentMoeWeights {
        moe_layer_idx,
        shortcut_read_w: w.s(),
        shortcut_norm: w.s(),
        router_w: w.s(),
        router_bias: w.s(),
        down_proj: w.lin(q(SensitiveGating, d.latent, d.dim), d.latent, d.dim),
        expert_norm: w.s(),
        up_proj: w.lin(q(SensitiveGating, d.dim, d.latent), d.dim, d.latent),
        shared_w1: w.lin(q(LargeMatmul, d.moe_inter, d.dim), d.moe_inter, d.dim),
        shared_w2: w.lin(q(LargeMatmul, d.dim, d.moe_inter), d.dim, d.moe_inter),
        hot: w.exp(eq, [d.num_experts, d.latent, d.moe_inter], false),
    }
}

fn build_wide_blocks(
    w: &mut Bump,
    plan: &ModelPlan,
    d: &NemoChonkDims,
    dq: WeightPrecision,
) -> (
    Vec<DevSlice>,
    Vec<[WideResConn; 2]>,
    Vec<CompiledLayerWeights>,
) {
    use ProjectionSensitivityRole::{LargeMatmul, SensitiveGating};
    let (mut nw, mut conns, mut layers, mut mi) = (
        Vec::with_capacity(plan.layers.len() * 2 + 1),
        Vec::with_capacity(plan.layers.len()),
        Vec::with_capacity(plan.layers.len()),
        0usize,
    );
    for lp in &plan.layers {
        let attn_conn = conn(w);
        let attn_norm = w.s();
        let token_mixer = match lp.token_mixer {
            TokenMixerSpec::Gdp { .. } => TokenMixerWeights::Gdp(GdpLayerWeights {
                wqkv: w.lin(
                    dense_proj_quant(dq, LargeMatmul, d.gdp_heads * 704, d.dim),
                    d.gdp_heads * 704,
                    d.dim,
                ),
                w_dbg: w.lin(
                    dense_proj_quant(dq, SensitiveGating, d.gdp_heads * 68, d.dim),
                    d.gdp_heads * 68,
                    d.dim,
                ),
                qkv_conv_w: w.s(),
                a_log: w.s(),
                dt_bias: w.s(),
                o_norm: w.s(),
                wo: w.lin(
                    dense_proj_quant(dq, LargeMatmul, d.dim, d.gdp_heads * 64),
                    d.dim,
                    d.gdp_heads * 64,
                ),
            }),
            TokenMixerSpec::Gqa { .. } => TokenMixerWeights::Dsa(build_dsa_weights(w, d, dq)),
            ref other => panic!("unexpected mixer {other:?}"),
        };
        let (ffn_conn, ffn_norm, channel_mixer) = match lp.channel_mixer {
            ChannelMixerSpec::None => (
                WideResConn::default(),
                DevSlice::null(),
                ChannelMixerWeights::None,
            ),
            ChannelMixerSpec::DenseMlp { .. } => (
                conn(w),
                w.s(),
                ChannelMixerWeights::Dense(DenseMlpWeights::Relu2 {
                    w1: w.lin(
                        dense_proj_quant(dq, LargeMatmul, d.dense_inter, d.dim),
                        d.dense_inter,
                        d.dim,
                    ),
                    w2: w.lin(
                        dense_proj_quant(dq, LargeMatmul, d.dim, d.dense_inter),
                        d.dim,
                        d.dense_inter,
                    ),
                }),
            ),
            ChannelMixerSpec::SparseMoe { .. } => {
                let cur = mi;
                mi += 1;
                (
                    conn(w),
                    w.s(),
                    ChannelMixerWeights::LatentMoe(build_latent_moe_weights(w, d, dq, Some(cur))),
                )
            }
        };
        nw.extend_from_slice(&[attn_norm, ffn_norm]);
        conns.push([attn_conn, ffn_conn]);
        layers.push(CompiledLayerWeights {
            token_mixer,
            channel_mixer,
        });
    }
    nw.push(w.s());
    (nw, conns, layers)
}

pub(super) struct CompiledWideResHarness {
    pub(super) env: SyntheticModelHarness,
    cfg: ModelConfig,
    program: CompiledProgram,
    weight_arena: DeviceArena,
    state_arena: StateArena,
    pub(super) ws_arena: DeviceArena,
    pub(super) ws: CompiledWsSlices,
    norm_weights: Vec<DevSlice>,
    wide_conns: Vec<[WideResConn; 2]>,
    wide_readout_w: DevSlice,
    layers: Vec<CompiledLayerWeights>,
    mtp_weights: Option<MtpDeviceWeights>,
    gdp_planes: Vec<[usize; 2]>,
    dsa_planes: Vec<usize>,
    kv_planes: Vec<CompiledQuadIds>,
    page_table_addr: u64,
    prefill_chunk_m: usize,
}

impl CompiledWideResHarness {
    fn open() -> Self {
        Self::open_with_ctx(256, 16, 16, 4, false)
    }

    fn open_with(chunk_m: usize, num_experts: u32, top_k: u32, has_mtp: bool) -> Self {
        Self::open_with_ctx_and_precision(
            256,
            chunk_m,
            num_experts,
            top_k,
            has_mtp,
            WeightPrecision::Q8,
        )
    }

    pub(super) fn open_with_ctx(
        max_ctx: usize,
        chunk_m: usize,
        num_experts: u32,
        top_k: u32,
        has_mtp: bool,
    ) -> Self {
        Self::open_with_ctx_and_precision(
            max_ctx,
            chunk_m,
            num_experts,
            top_k,
            has_mtp,
            WeightPrecision::Q8,
        )
    }

    fn open_with_precision(
        chunk_m: usize,
        num_experts: u32,
        top_k: u32,
        has_mtp: bool,
        weight_precision: WeightPrecision,
    ) -> Self {
        Self::open_with_ctx_and_precision(
            256,
            chunk_m,
            num_experts,
            top_k,
            has_mtp,
            weight_precision,
        )
    }

    fn open_with_ctx_and_precision(
        max_ctx: usize,
        chunk_m: usize,
        num_experts: u32,
        top_k: u32,
        has_mtp: bool,
        weight_precision: WeightPrecision,
    ) -> Self {
        let mut env = SyntheticModelHarness::open();
        let mut nc = NemoChonkConfig {
            num_blocks: 3,
            num_sublayers: 5,
            gdp_num_heads: 4,
            gdp_qk_head_dim: 128,
            gdp_v_head_dim: 64,
            gdp_num_householder: 3,
            gdp_conv_k: 4,
            dsa_topk: 128,
            dsa_idx_heads: 4,
            dsa_idx_head_dim: 128,
            moe_latent_dim: 256,
            ..NemoChonkConfig::default()
        };
        let b = |mixer, ffn, mixer_sublayer, ffn_sublayer| NemoChonkBlock {
            mixer,
            ffn,
            mixer_sublayer,
            ffn_sublayer,
        };
        nc.blocks[0] = b(NemoChonkMixerKind::Gdp, NemoChonkFfnKind::Dense, 0, 1);
        nc.blocks[1] = b(NemoChonkMixerKind::Gdp, NemoChonkFfnKind::Moe, 2, 3);
        nc.blocks[2] = b(NemoChonkMixerKind::Dsa, NemoChonkFfnKind::None, 4, 0);
        let mut cfg = base_cfg(ModelFamily::NemoChonk, [3, 512, 512, 4, 1, 256, 256]);
        cfg.max_position_embeddings = max_ctx.max(256) as u32;
        cfg.moe.moe_intermediate_size = 256;
        cfg.moe.num_experts = num_experts;
        cfg.moe.num_experts_per_tok = top_k;
        cfg.mtp.depth = if has_mtp { 3 } else { 0 };
        cfg.nemochonk = nc;
        let plan = ModelPlan::from_config(&cfg).unwrap();
        assert_eq!(plan.route(), EngineRoute::Compiled);
        let dims = NemoChonkDims::from_config(&cfg, max_ctx, chunk_m, has_mtp);
        let sb = build_compiled_state_layout(&plan, &cfg, max_ctx, chunk_m, 1).unwrap();
        let lcfg = LowerConfig {
            pad_k: 512,
            swa_ring_cap: 0,
            kv_quant: KvQuantMode::Q8_0,
            use_gpt_oss_swiglu: false,
        };
        let program = CompiledProgram::compile(&plan, &lcfg).unwrap();
        assert!(program.is_wide_res());

        let state_base = env.alloc("st", (sb.layout.total_reserved_bytes() + 65_536) as u64);
        let state_arena = sb.layout.materialize_synthetic(state_base).unwrap();
        let page_table_addr =
            env.alloc("pt", (max_ctx.div_ceil(KV_PAGE_TOKENS) * 4).max(256) as u64);
        let (ws_arena, ws) = env.layout::<CompiledWsSlices>(
            "ws",
            compiled_ws_spec_wide_res(&cfg, max_ctx, chunk_m, has_mtp),
        );
        let mut w = env.weights();
        let wide_readout_w = w.s();
        let (norm_weights, wide_conns, layers) =
            build_wide_blocks(&mut w, &plan, &dims, weight_precision);
        let mtp_weights = has_mtp.then(|| {
            let lq = dense_proj_quant(
                weight_precision,
                ProjectionSensitivityRole::SensitiveGating,
                dims.dim,
                dims.dim,
            );
            MtpDeviceWeights {
                norm_e: w.s(),
                norm_h: w.s(),
                linear_e: w.lin(lq, dims.dim, dims.dim),
                linear_h: w.lin(lq, dims.dim, dims.dim),
                out_norm: w.s(),
                attn_norm: w.s(),
                dsa: build_dsa_weights(&mut w, &dims, weight_precision),
                ffn_norm: w.s(),
                moe: build_latent_moe_weights(&mut w, &dims, weight_precision, None),
            }
        });
        Self {
            env,
            cfg,
            program,
            weight_arena: w.arena,
            state_arena,
            ws_arena,
            ws,
            norm_weights,
            wide_conns,
            wide_readout_w,
            layers,
            mtp_weights,
            gdp_planes: sb.gdp_planes,
            dsa_planes: sb.dsa_planes,
            kv_planes: sb.kv_planes,
            page_table_addr,
            prefill_chunk_m: chunk_m,
        }
    }

    fn with_ctx(
        &mut self,
        m: usize,
        pos: usize,
        record_gdp_snaps: bool,
        f: impl FnOnce(
            &mut CompiledDispatchCtx<'_>,
            &CompiledProgram,
            &mut xedeek_gpu::RecordingComputeSink,
        ) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let mut ctx = CompiledDispatchCtx {
            catalog: &self.env.catalog,
            cfg: &self.cfg,
            weight_arena: &mut self.weight_arena,
            state_arena: &self.state_arena,
            ws_arena: &mut self.ws_arena,
            norm_weights: &self.norm_weights,
            wide_conns: &self.wide_conns,
            wide_readout_w: self.wide_readout_w,
            dhc_hc: &[],
            dhc_final: DhcFinalWeights::default(),
            dhc_exec: DhcExecFlags::default(),
            gdn_rec_alt_addr: 0,
            gdn_rec_swapped: false,
            layers: &self.layers,
            kv: CompiledKvView::Arena {
                kv_planes: &self.kv_planes,
                page_table: self.page_table_addr,
                kv_quant: KvQuantMode::Q8_0,
            },
            gdn_planes: None,
            qsa_k_idx_planes: &[],
            gdp_planes: &self.gdp_planes,
            dsa_planes: &self.dsa_planes,
            ws: &self.ws,
            nvfp4_seq: None,
            addrs: CompiledStaticAddrs::uniform(0, 0, self.page_table_addr, 0),
            sparse_overrides: SparseOverrideSource::None,
            pad_k: 0,
            prefill_chunk_m: self.prefill_chunk_m,
            batch: ExecBatch::Single {
                slot: 0,
                m,
                pos_start: pos,
            },
            lm_mode: CompiledLmMode::AllRows,
            moe_pass: if m == 1 {
                MoePass::Decode
            } else {
                MoePass::Prefill
            },
            moe_top_p: 1.0,
            moe_min_k: 4,
            capture_aux: false,
            record_gdn_replay: false,
            record_gdp_snaps,
            probe_blocks: &[],
            spec_rollback: None,
            attn_res: None,
            mutable_patches: None,
        };
        f(&mut ctx, &self.program, &mut self.env.sink)
    }

    fn run_mtp_input_mix(&mut self, w: &MtpDeviceWeights, m_i32: i32) -> Result<(), EngineError> {
        let (dim, ws) = (self.cfg.hidden_size as i32, self.ws);
        self.env.sink.append_barrier()?;
        rmsnorm_f16_typed(
            &self.env.catalog,
            &mut self.env.sink,
            &mut self.ws_arena,
            &self.weight_arena,
            ws.d_residual,
            w.norm_e,
            ws.d_wide_in,
            m_i32,
            dim,
            self.cfg.rms_norm_eps,
        )?;
        self.env.sink.append_barrier()?;
        w.linear_e.linear_f16(
            &self.env.catalog,
            &mut self.env.sink,
            &self.weight_arena,
            &mut self.ws_arena,
            (ws.d_wide_in, ws.d_mtp_x),
            m_i32,
        )?;
        self.env.sink.append_barrier()?;
        rmsnorm_f16_typed(
            &self.env.catalog,
            &mut self.env.sink,
            &mut self.ws_arena,
            &self.weight_arena,
            ws.d_mtp_h_a,
            w.norm_h,
            ws.d_wide_in,
            m_i32,
            dim,
            self.cfg.rms_norm_eps,
        )?;
        self.env.sink.append_barrier()?;
        w.linear_h.linear_f16_residual(
            &self.env.catalog,
            &mut self.env.sink,
            &self.weight_arena,
            &mut self.ws_arena,
            (ws.d_wide_in, ws.d_mtp_x, Some(ws.d_mtp_x)),
            m_i32,
        )?;
        Ok(self.env.sink.append_barrier()?)
    }

    fn run_mtp_forward(&mut self, m: usize, pos: usize) -> Result<(), EngineError> {
        let w = self
            .mtp_weights
            .ok_or_else(|| EngineError::Runtime("MTP weights absent".into()))?;
        let (m_i32, ws) = (m as i32, self.ws);
        let ik_cache = resolve_dsa_ik_state(&self.state_arena, self.dsa_planes[0], 0)?;
        self.run_mtp_input_mix(&w, m_i32)?;
        let sc = compiled_split_moe_scratch(&ws, &self.cfg, self.prefill_chunk_m);
        self.with_ctx(m, pos, false, |ctx, _, sink| {
            dispatch_latent_route_kernels(
                &mut DsaExecEnv::from_ctx(ctx),
                sink,
                &w.moe,
                (ws.d_mtp_x, sc.d_x, m),
            )?;
            sink.append_barrier()?;
            let kv_bufs = ctx.kv.resolve(ctx.state_arena, 0, 0)?;
            let kv_quant = ctx.kv.kv_quant();
            run_dsa_mixer_sink(
                &mut DsaExecEnv::from_ctx(ctx),
                sink,
                &w.dsa,
                (kv_bufs, kv_quant, ik_cache),
                (ws.d_mtp_x, ws.d_mlp_out, m_i32, pos as i32),
            )?;
            sink.append_barrier()?;
            dispatch_latent_shared_raw(
                &mut DsaExecEnv::from_ctx(ctx),
                sink,
                &w.moe,
                (ws.d_mtp_x, ws.d_shared_out, m),
            )?;
            sink.append_barrier()?;
            let step = SplitRoutedStep {
                moe_layer_idx: None,
                hot: &w.moe.hot,
                cold_override: None,
                sc: &sc,
                m,
                want_probe: false,
            };
            let latent_src = dispatch_resident_split_mxfp4(ctx, sink, &step)?;
            sink.append_barrier()?;
            dispatch_latent_finish_post(
                &mut DsaExecEnv::from_ctx(ctx),
                sink,
                &w.moe,
                (latent_src, ws.d_mlp_out, m),
            )
        })
    }

    fn run_opts(
        &mut self,
        m: usize,
        pos: usize,
        record_gdp_snaps: bool,
    ) -> Result<(), EngineError> {
        self.with_ctx(m, pos, record_gdp_snaps, |ctx, prog, sink| {
            execute_program(prog.ops_for_m(m), ctx, sink)
        })
    }

    pub(super) fn run(&mut self, m: usize, pos: usize) -> Result<(), EngineError> {
        self.run_opts(m, pos, false)
    }
}

fn assert_split_moe_scratch_bounds(
    ws_arena: &DeviceArena,
    ws: &CompiledWsSlices,
    cfg: &ModelConfig,
    chunk_m: usize,
) {
    let (tk, ne, latent) = (
        cfg.moe.num_experts_per_tok as usize,
        cfg.moe.num_experts as usize,
        cfg.nemochonk.moe_latent_dim as usize,
    );
    let mg = split_moe_max_groups(chunk_m, tk, ne);
    let sc = compiled_split_moe_scratch(ws, cfg, chunk_m);
    let grp_elems = [
        mg,
        mg,
        mg * chunk_m,
        mg * chunk_m,
        mg * chunk_m,
        chunk_m,
        chunk_m * tk,
    ];
    for (slice, elems) in sc.d_grp.into_iter().zip(grp_elems) {
        slice.as_typed_ref::<u32>(ws_arena, elems).unwrap();
    }
    sc.d_x
        .as_typed_ref::<u16>(ws_arena, chunk_m * latent)
        .unwrap();
    sc.d_out
        .as_typed_ref::<u16>(ws_arena, chunk_m * latent)
        .unwrap();
    sc.d_y_cpu
        .as_typed_ref::<u16>(ws_arena, chunk_m * latent)
        .unwrap();
    sc.d_router_ids
        .as_typed_ref::<i32>(ws_arena, chunk_m * tk)
        .unwrap();
    sc.d_router_wts
        .as_typed_ref::<f32>(ws_arena, chunk_m * tk)
        .unwrap();
    sc.d_hot_ids.as_typed_ref::<i32>(ws_arena, tk).unwrap();
    sc.d_hot_wts.as_typed_ref::<f32>(ws_arena, tk).unwrap();
}

#[test]
fn nemochonk_modes_and_strict_boundaries() {
    let mut h = CompiledWideResHarness::open();
    check_run!(
        h.env,
        h.run(1, 0),
        "wide_res_init gdp_step qknorm_prope_kvwrite gqa_decode_256_split_s1 moe_mxfp4_up_relu2",
        "dsa_indexer_scores"
    );
    check_run!(
        h.env,
        h.run(1, 140),
        "qknorm_prope_kvwrite dsa_indexer_scores dsa_radix_topk gqa_sparse_decode_256_split_s1",
        ""
    );
    check_run!(
        h.env,
        h.run(16, 0),
        "gdp_step qknorm_prope_kvwrite gqa_prefill_256 moe_mxfp4_up_relu2_grouped moe_w4a16_down_reduce_stage2",
        "dsa_indexer_scores"
    );
    assert_strict_boundaries!(h.env, h.ws_arena, h.ws.d_streams, h.run(1, 0), "");
}

#[test]
fn nemochonk_95b_prefill_m64_decode_m1_mtp_verify_bounds_and_strict_sink() {
    let mut h = CompiledWideResHarness::open_with(128, 512, 16, true);
    assert_split_moe_scratch_bounds(&h.ws_arena, &h.ws, &h.cfg, 128);
    check_run!(
        h.env,
        h.run(64, 0),
        "wide_res_init gdp_step qknorm_prope_kvwrite gqa_prefill_256 moe_mxfp4_up_relu2_grouped moe_w4a16_down_reduce_stage2",
        "dsa_indexer_scores"
    );
    check_run!(
        h.env,
        h.run(1, 64),
        "wide_res_init gdp_step qknorm_prope_kvwrite gqa_decode_256_split_s1 moe_mxfp4_up_relu2",
        "dsa_indexer_scores"
    );
    check_run!(
        h.env,
        h.run_opts(4, 65, true),
        "wide_res_init gdp_step qknorm_prope_kvwrite gqa_decode_256_split_s1 moe_mxfp4_up_relu2_grouped",
        ""
    );
    assert_strict_boundaries!(h.env, h.ws_arena, h.ws.d_streams, h.run(64, 0), "");
}

#[test]
fn nemochonk_w4a16_dense_modes_mtp_and_strict_boundaries() {
    let mut h_full =
        CompiledWideResHarness::open_with_precision(128, 512, 16, true, WeightPrecision::W4);
    check_run!(
        h_full.env,
        h_full.run(64, 0),
        "wide_res_init w4a16_dpas_prefill_slm q8_g128_dpas_prefill_slm gdp_step qknorm_prope_kvwrite gqa_prefill_256 moe_mxfp4_up_relu2_grouped",
        "dsa_indexer_scores"
    );
    check_run!(
        h_full.env,
        h_full.run(16, 0),
        "w4a16_dpas_prefill gdp_step qknorm_prope_kvwrite gqa_prefill_256",
        "w4a16_dpas_prefill_slm"
    );
    check_run!(
        h_full.env,
        h_full.run_opts(4, 64, true),
        "w4a16_dpas_verify_slm q8_g128_linear_f16_verify gdp_step qknorm_prope_kvwrite gqa_decode_256_split_s1",
        ""
    );
    check_run!(
        h_full.env,
        h_full.run(1, 140),
        "w4a16_gemv_slm q8_g128_linear_f16 qknorm_prope_kvwrite dsa_indexer_scores dsa_radix_topk gqa_sparse_decode_256_split_s1",
        ""
    );
    check_run!(
        h_full.env,
        h_full.run_mtp_forward(1, 140),
        "w4a16_gemv_slm q8_g128_linear_f16 qknorm_prope_kvwrite dsa_indexer_scores gqa_sparse_decode_256_split_s1 moe_mxfp4_up_relu2",
        ""
    );
    check_run!(
        h_full.env,
        h_full.run_mtp_forward(4, 141),
        "w4a16_dpas_verify_slm q8_g128_linear_f16_verify qknorm_prope_kvwrite gqa_sparse_decode_256_split_s1 moe_mxfp4_up_relu2_grouped",
        ""
    );
    assert_strict_boundaries!(
        h_full.env,
        h_full.ws_arena,
        h_full.ws.d_streams,
        h_full.run(1, 0),
        ""
    );

    let mut h_cons = CompiledWideResHarness::open_with_precision(
        64,
        16,
        4,
        true,
        WeightPrecision::W4Conservative,
    );
    check_run!(
        h_cons.env,
        h_cons.run(1, 0),
        "w4a16_gemv_slm q8_g128_linear_f16 gdp_step qknorm_prope_kvwrite gqa_decode_256_split_s1",
        "dsa_indexer_scores"
    );
    check_run!(
        h_cons.env,
        h_cons.run_mtp_forward(1, 0),
        "w4a16_gemv_slm q8_g128_linear_f16 qknorm_prope_kvwrite gqa_decode_256_split_s1 moe_mxfp4_up_relu2",
        ""
    );
}

// --- Parallel BF16 -> Q8_0 / W4A16_G128 packer + bounded pipeline offline parity helpers ---

type PackBf16Fn = fn(
    &[(&[u8], usize)],
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
) -> Result<(Vec<u32>, Vec<u16>), EngineError>;
type PackF32RefFn =
    fn(&[f32], usize, usize) -> Result<(Vec<u32>, Vec<u16>), xedeek_core::CoreError>;

fn synth_bf16_matrix(rows: usize, cols: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
    let n = rows * cols;
    let (mut raw, mut f32_ref) = (Vec::with_capacity(n * 2), Vec::with_capacity(n));
    let mut x = seed.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A;
    for i in 0..n {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let val = if i % 67 == 0 {
            0.0f32
        } else if i % 131 == 0 {
            -0.0f32
        } else {
            (((x >> 8) as i32 - (1 << 23)) as f32 / (1 << 20) as f32)
                * if i % 19 == 0 { 16.0 } else { 0.5 }
        };
        let b = bf16::from_f32(val);
        raw.extend_from_slice(&b.to_le_bytes());
        f32_ref.push(b.to_f32());
    }
    (raw, f32_ref)
}

fn check_bf16_single_parity_for(
    pack_bf16: PackBf16Fn,
    pack_ref: PackF32RefFn,
    rows: usize,
    cols: usize,
    seed: u32,
) {
    let (raw, f32_ref) = synth_bf16_matrix(rows, cols, seed);
    let (ref_qw, ref_sc) = pack_ref(&f32_ref, rows, cols).unwrap();
    for workers in [1usize, 2, 4, 8] {
        let (qw, sc) = pack_bf16(&[(&raw, rows)], cols, 0, cols, rows, cols, workers).unwrap();
        assert_eq!((qw, sc), (ref_qw.clone(), ref_sc.clone()));
    }
}

fn check_bf16_fused_padded_and_split_parity_for(pack_bf16: PackBf16Fn, pack_ref: PackF32RefFn) {
    let ((r0, f0), (r1, f1), (r2, f2)) = (
        synth_bf16_matrix(24, 256, 11),
        synth_bf16_matrix(72, 256, 12),
        synth_bf16_matrix(16, 256, 13),
    );
    let mut fused_f32 = Vec::with_capacity(112 * 256);
    fused_f32.extend_from_slice(&f0);
    fused_f32.extend_from_slice(&f1);
    fused_f32.extend_from_slice(&f2);
    let ref_fused = pack_ref(&fused_f32, 112, 256).unwrap();
    for workers in [1usize, 4, 8] {
        assert_eq!(
            pack_bf16(
                &[(&r0, 24), (&r1, 72), (&r2, 16)],
                256,
                0,
                256,
                112,
                256,
                workers
            )
            .unwrap(),
            ref_fused
        );
    }
    let (rp, fp) = synth_bf16_matrix(4, 256, 21);
    let mut row_padded = vec![0.0f32; 16 * 256];
    row_padded[..4 * 256].copy_from_slice(&fp);
    assert_eq!(
        pack_bf16(&[(&rp, 4)], 256, 0, 256, 16, 256, 4).unwrap(),
        pack_ref(&row_padded, 16, 256).unwrap()
    );
    let (rk, fk) = synth_bf16_matrix(32, 200, 31);
    let mut k_padded = vec![0.0f32; 32 * 256];
    for row in 0..32 {
        k_padded[row * 256..row * 256 + 200].copy_from_slice(&fk[row * 200..(row + 1) * 200]);
    }
    assert_eq!(
        pack_bf16(&[(&rk, 32)], 200, 0, 200, 32, 256, 4).unwrap(),
        pack_ref(&k_padded, 32, 256).unwrap()
    );
    let (rm, fm) = synth_bf16_matrix(64, 512, 41);
    let (mut lf, mut rf) = (vec![0.0f32; 64 * 256], vec![0.0f32; 64 * 256]);
    for row in 0..64 {
        lf[row * 256..(row + 1) * 256].copy_from_slice(&fm[row * 512..row * 512 + 256]);
        rf[row * 256..(row + 1) * 256].copy_from_slice(&fm[row * 512 + 256..(row + 1) * 512]);
    }
    assert_eq!(
        pack_bf16(&[(&rm, 64)], 512, 0, 256, 64, 256, 4).unwrap(),
        pack_ref(&lf, 64, 256).unwrap()
    );
    assert_eq!(
        pack_bf16(&[(&rm, 64)], 512, 256, 256, 64, 256, 4).unwrap(),
        pack_ref(&rf, 64, 256).unwrap()
    );
}

fn check_pipeline_chunked_parity_for(pack_bf16: PackBf16Fn, pack_ref: PackF32RefFn) {
    let inputs: Vec<_> = [
        (16, 128, 101),
        (64, 256, 102),
        (128, 384, 103),
        (48, 512, 104),
        (96, 128, 105),
    ]
    .into_iter()
    .map(|(r, c, s)| (r, c, synth_bf16_matrix(r, c, s)))
    .collect();
    let expected: Vec<_> = inputs
        .iter()
        .map(|(r, c, (_, f))| pack_ref(f, *r, *c).unwrap())
        .collect();
    let mut got = Vec::with_capacity(inputs.len());
    run_bounded_pipeline(
        inputs.iter().enumerate(),
        2,
        |(idx, (r, c, (raw, _)))| -> Result<(usize, Vec<u32>, Vec<u16>), EngineError> {
            let (qw, sc) = pack_bf16(&[(raw, *r)], *c, 0, *c, *r, *c, 4)?;
            Ok((idx, qw, sc))
        },
        |(idx, qw, sc)| {
            got.push((idx, qw, sc));
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(got.len(), expected.len());
    for (i, ((idx, qw, sc), (rqw, rsc))) in got.into_iter().zip(expected).enumerate() {
        assert_eq!((idx, qw, sc), (i, rqw, rsc));
    }
}

fn check_w4a16_numerical_accuracy(rows: usize, cols: usize, m: usize) {
    let (raw, w_f32) = synth_bf16_matrix(rows, cols, 77);
    let (qw_par, sc_par) =
        pack_bf16_parts_w4a16_parallel(&[(&raw, rows)], cols, 0, cols, rows, cols, 4).unwrap();
    let (qw_ser, sc_ser) =
        pack_bf16_parts_w4a16_parallel(&[(&raw, rows)], cols, 0, cols, rows, cols, 1).unwrap();
    assert_eq!((&qw_par, &sc_par), (&qw_ser, &sc_ser));
    let w_deq = dequantize_unpack_w4a16_g128(&qw_par, &sc_par, rows, cols).unwrap();
    let mut dot_w = 0.0f64;
    let mut n_ref = 0.0f64;
    let mut n_deq = 0.0f64;
    for (&a, &b) in w_f32.iter().zip(&w_deq) {
        dot_w += f64::from(a) * f64::from(b);
        n_ref += f64::from(a) * f64::from(a);
        n_deq += f64::from(b) * f64::from(b);
    }
    let w_cos = dot_w / (n_ref.sqrt() * n_deq.sqrt());
    assert!(w_cos > 0.985, "W4A16 weight cosine {w_cos:.5} too low");

    let (_, x_f32) = synth_bf16_matrix(m, cols, 88);
    let x_f16: Vec<u16> = x_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    let y_w4 = ref_gemm_w4a16_g128(&x_f16, &qw_par, &sc_par, m, rows, cols).unwrap();
    let mut y_ref = vec![0.0f32; m * rows];
    for rm in 0..m {
        for rn in 0..rows {
            let acc: f64 = x_f16[rm * cols..(rm + 1) * cols]
                .iter()
                .zip(&w_f32[rn * cols..(rn + 1) * cols])
                .map(|(&xh, &wv)| f64::from(f16::from_bits(xh).to_f32()) * f64::from(wv))
                .sum();
            y_ref[rm * rows + rn] = acc as f32;
        }
    }
    let mut dot_y = 0.0f64;
    let mut ny_r = 0.0f64;
    let mut ny_q = 0.0f64;
    for (&a, &b) in y_ref.iter().zip(&y_w4) {
        dot_y += f64::from(a) * f64::from(b);
        ny_r += f64::from(a) * f64::from(a);
        ny_q += f64::from(b) * f64::from(b);
    }
    let y_cos = dot_y / (ny_r.sqrt() * ny_q.sqrt());
    assert!(y_cos > 0.985, "W4A16 GEMM cosine {y_cos:.5} too low");
}

fn check_pipeline_depth_and_errors() {
    let (in_flight, max_in_flight) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let mut seen = Vec::new();
    run_bounded_pipeline(
        0usize..16,
        2,
        |i| -> Result<usize, &'static str> {
            let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            max_in_flight.fetch_max(cur, Ordering::SeqCst);
            Ok(i * 3)
        },
        |v| {
            in_flight.fetch_sub(1, Ordering::SeqCst);
            seen.push(v);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(seen, (0..16).map(|i| i * 3).collect::<Vec<_>>());
    assert!(max_in_flight.load(Ordering::SeqCst) <= 4);
    assert_eq!(
        run_bounded_pipeline(
            0usize..10,
            2,
            |i| if i == 3 { Err("prod-fail") } else { Ok(i) },
            |_| Ok(())
        ),
        Err("prod-fail")
    );
    assert_eq!(
        run_bounded_pipeline(0usize..10, 2, Ok::<usize, &'static str>, |v| if v == 2 {
            Err("cons-fail")
        } else {
            Ok(())
        }),
        Err("cons-fail")
    );
}

#[test]
fn bf16_q8_parallel_and_pipeline_match_sequential_reference() {
    assert!(cold_load_worker_count() >= 1);
    check_bf16_single_parity_for(
        pack_bf16_parts_q8_parallel,
        quantize_pack_q8_g128,
        16,
        128,
        1,
    );
    check_bf16_single_parity_for(
        pack_bf16_parts_q8_parallel,
        quantize_pack_q8_g128,
        48,
        256,
        2,
    );
    check_bf16_single_parity_for(
        pack_bf16_parts_q8_parallel,
        quantize_pack_q8_g128,
        160,
        384,
        3,
    );
    check_bf16_fused_padded_and_split_parity_for(
        pack_bf16_parts_q8_parallel,
        quantize_pack_q8_g128,
    );
    check_pipeline_chunked_parity_for(pack_bf16_parts_q8_parallel, quantize_pack_q8_g128);
    assert!(pack_bf16_parts_q8_parallel(&[(&[0u8; 32], 1)], 16, 0, 16, 15, 128, 2).is_err());
}

#[test]
fn bf16_w4a16_parallel_pipeline_and_numerical_accuracy_match_reference() {
    check_bf16_single_parity_for(
        pack_bf16_parts_w4a16_parallel,
        quantize_pack_w4a16_g128,
        16,
        128,
        1,
    );
    check_bf16_single_parity_for(
        pack_bf16_parts_w4a16_parallel,
        quantize_pack_w4a16_g128,
        48,
        256,
        2,
    );
    check_bf16_single_parity_for(
        pack_bf16_parts_w4a16_parallel,
        quantize_pack_w4a16_g128,
        160,
        384,
        3,
    );
    check_bf16_fused_padded_and_split_parity_for(
        pack_bf16_parts_w4a16_parallel,
        quantize_pack_w4a16_g128,
    );
    check_pipeline_chunked_parity_for(pack_bf16_parts_w4a16_parallel, quantize_pack_w4a16_g128);
    check_w4a16_numerical_accuracy(64, 256, 4);
    assert!(pack_bf16_parts_w4a16_parallel(&[(&[0u8; 32], 1)], 16, 0, 16, 15, 128, 2).is_err());
}

#[test]
fn bounded_pipeline_preserves_order_bounds_depth_and_propagates_errors() {
    check_pipeline_depth_and_errors();
}

// --- L2 NVMe multi-session prefix cache roundtrip helpers ---

pub(super) fn pattern_bytes(len: usize, tag: u8) -> Vec<u8> {
    (0..len)
        .map(|i| tag.wrapping_add((i.wrapping_mul(31) ^ (i >> 7)) as u8))
        .collect()
}

type DsaOwnedSegs = [Vec<u8>; 5];
type DsaSliceSegs<'a> = [&'a [u8]; 5];
type MtpOwnedBufs = (DsaOwnedSegs, Vec<u8>);
type MtpHostSlices<'a> = (DsaSliceSegs<'a>, &'a [u8]);

#[derive(Clone, Copy)]
struct HostPrefixStateRef<'a> {
    gdp_bytes: &'a [u8],
    trunk_dsa: &'a [DsaSliceSegs<'a>],
    mtp: Option<MtpHostSlices<'a>>,
}

struct DecodedHostPrefix<'a> {
    header: NemoChonkPrefixHeader,
    gdp_bytes: &'a [u8],
    trunk_dsa: Vec<DsaSliceSegs<'a>>,
    mtp: Option<MtpHostSlices<'a>>,
}

fn dsa_seg_lens(d: &NemoChonkDims, n: usize) -> [usize; 5] {
    let [kd, ks, vd, vs] = d.dsa_kv_plane_bytes_n(n);
    [kd, ks, vd, vs, d.dsa_ik_bytes_n(n)]
}

fn encode_host_prefix_blob(
    d: &NemoChonkDims,
    prefix_len: usize,
    st: HostPrefixStateRef<'_>,
) -> Option<Vec<u8>> {
    let lens = d.segment_lens(prefix_len)?;
    if st.gdp_bytes.len() != d.gdp_total_bytes() || st.trunk_dsa.len() != d.num_dsa {
        return None;
    }
    let exp = dsa_seg_lens(d, prefix_len);
    let mut out = Vec::with_capacity(checked_segment_total(&lens)?);
    out.extend_from_slice(&NemoChonkPrefixHeader::new(d, prefix_len, st.mtp.is_some()).encode());
    out.extend_from_slice(st.gdp_bytes);
    for segs in st.trunk_dsa {
        for (s, l) in segs.iter().zip(exp) {
            if s.len() != l {
                return None;
            }
            out.extend_from_slice(s);
        }
    }
    if d.has_mtp {
        match st.mtp {
            Some((msegs, mh)) => {
                let mexp = dsa_seg_lens(d, d.mtp_kv_len(prefix_len));
                if mh.len() != d.mtp_h_last_bytes() {
                    return None;
                }
                for (s, l) in msegs.iter().zip(mexp) {
                    if s.len() != l {
                        return None;
                    }
                    out.extend_from_slice(s);
                }
                out.extend_from_slice(mh);
            }
            None => out.resize(out.len() + d.mtp_total_bytes(prefix_len), 0),
        }
    }
    Some(out)
}

fn decode_host_prefix_blob<'a>(
    blob: &'a [u8],
    d: &NemoChonkDims,
    expected_len: usize,
    require_mtp: bool,
) -> Option<DecodedHostPrefix<'a>> {
    let lens = d.segment_lens(expected_len)?;
    let segs = split_segments(blob, &lens)?;
    let header = NemoChonkPrefixHeader::decode_checked(segs[0], d, expected_len, require_mtp)?;
    let trunk_dsa = (0..d.num_dsa)
        .map(|i| {
            let b = 2 + i * 5;
            [segs[b], segs[b + 1], segs[b + 2], segs[b + 3], segs[b + 4]]
        })
        .collect();
    let mtp = header.has_mtp_state().then(|| {
        let b = 2 + d.num_dsa * 5;
        (
            [segs[b], segs[b + 1], segs[b + 2], segs[b + 3], segs[b + 4]],
            segs[b + 5],
        )
    });
    Some(DecodedHostPrefix {
        header,
        gdp_bytes: segs[1],
        trunk_dsa,
        mtp,
    })
}

struct SynthPrefixBundle {
    gdp: Vec<u8>,
    trunk_dsa: Vec<DsaOwnedSegs>,
    mtp: Option<MtpOwnedBufs>,
}

impl SynthPrefixBundle {
    fn generate(dims: &NemoChonkDims, prefix_len: usize, include_mtp: bool, tag: u8) -> Self {
        let exp = dsa_seg_lens(dims, prefix_len);
        let trunk_dsa = (0..dims.num_dsa)
            .map(|i| {
                let t = tag.wrapping_add((i as u8) * 5 + 1);
                std::array::from_fn(|j| pattern_bytes(exp[j], t.wrapping_add(j as u8)))
            })
            .collect();
        let mtp = (dims.has_mtp && include_mtp).then(|| {
            let mexp = dsa_seg_lens(dims, dims.mtp_kv_len(prefix_len));
            (
                std::array::from_fn(|j| pattern_bytes(mexp[j], tag.wrapping_add(90 + j as u8))),
                pattern_bytes(dims.mtp_h_last_bytes(), tag.wrapping_add(96)),
            )
        });
        Self {
            gdp: pattern_bytes(dims.gdp_total_bytes(), tag),
            trunk_dsa,
            mtp,
        }
    }

    fn encode(&self, dims: &NemoChonkDims, prefix_len: usize) -> Vec<u8> {
        let dsa_refs: Vec<DsaSliceSegs<'_>> = self
            .trunk_dsa
            .iter()
            .map(|a| std::array::from_fn(|j| a[j].as_slice()))
            .collect();
        let mtp_ref = self
            .mtp
            .as_ref()
            .map(|(a, h)| (std::array::from_fn(|j| a[j].as_slice()), h.as_slice()));
        encode_host_prefix_blob(
            dims,
            prefix_len,
            HostPrefixStateRef {
                gdp_bytes: &self.gdp,
                trunk_dsa: &dsa_refs,
                mtp: mtp_ref,
            },
        )
        .expect("encode host prefix blob")
    }
}

fn check_restore_bundle(
    cache: &NvmeStateCache,
    dims: &NemoChonkDims,
    query: &[i32],
    expected_len: usize,
    require_mtp: bool,
    expected: &SynthPrefixBundle,
) {
    let loaded = cache
        .find_and_load_segments(query, query.len().saturating_sub(1), true, |n| {
            dims.segment_lens(n)
        })
        .expect("expected L2 NVMe hit");
    assert_eq!(loaded.token_count(), expected_len);
    let mut flat = Vec::new();
    for s in loaded.segments().expect("segment slices") {
        flat.extend_from_slice(s);
    }
    let decoded =
        decode_host_prefix_blob(&flat, dims, expected_len, require_mtp).expect("decode blob");
    assert_eq!(decoded.header.prefix_len as usize, expected_len);
    assert_eq!(decoded.gdp_bytes, expected.gdp.as_slice());
    for (got, exp) in decoded.trunk_dsa.iter().zip(&expected.trunk_dsa) {
        let exp_s: DsaSliceSegs<'_> = std::array::from_fn(|j| exp[j].as_slice());
        assert_eq!(*got, exp_s);
    }
    match (&decoded.mtp, &expected.mtp) {
        (Some((ga, gh)), Some((ea, eh))) => {
            let exp_s: DsaSliceSegs<'_> = std::array::from_fn(|j| ea[j].as_slice());
            assert_eq!((*ga, *gh), (exp_s, eh.as_slice()));
        }
        (None, None) => {}
        other => panic!("unexpected MTP decode state: {other:?}"),
    }
}

fn check_nvme_prefix_roundtrip_and_rejection() {
    let dir = tempfile::tempdir().expect("tempdir");
    let dims = NemoChonkDims {
        dim: 64,
        dense_inter: 128,
        moe_inter: 64,
        latent: 32,
        n_heads: 4,
        head_dim: 256,
        gdp_heads: 1,
        idx_heads: 4,
        idx_dim: 8,
        dsa_topk: 32,
        num_experts: 8,
        top_k: 2,
        num_blocks: 40,
        num_dsa: 8,
        num_gdp: 32,
        num_moe: 38,
        max_ctx: 4096,
        prefill_chunk_m: 16,
        has_mtp: true,
        wide_residual_max_forget: 0.9,
        kv_quant: KvQuantMode::Q8_0,
    };
    let (fp, fp_other, fp_w4, fp_cons) = (
        nemochonk_nvme_fingerprint("sha256-model-a", &dims, WeightPrecision::Q8),
        nemochonk_nvme_fingerprint("sha256-model-b", &dims, WeightPrecision::Q8),
        nemochonk_nvme_fingerprint("sha256-model-a", &dims, WeightPrecision::W4),
        nemochonk_nvme_fingerprint("sha256-model-a", &dims, WeightPrecision::W4Conservative),
    );
    assert_eq!(
        fp,
        nemochonk_nvme_fingerprint("sha256-model-a", &dims, WeightPrecision::Auto)
    );
    assert_ne!(fp, fp_w4);
    assert_ne!(fp, fp_cons);
    assert_ne!(fp_w4, fp_cons);
    assert!(fp.starts_with("nemochonk-v2|"));
    assert_ne!(
        fp,
        nemochonk_nvme_fingerprint(
            "sha256-model-a",
            &NemoChonkDims {
                kv_quant: KvQuantMode::K8V4,
                ..dims
            },
            WeightPrecision::Q8,
        )
    );
    let (sess_a, sess_b, sess_t): (Vec<i32>, Vec<i32>, Vec<i32>) = (
        (1000..1032).collect(),
        (2000..2096).collect(),
        (3000..3024).collect(),
    );
    let (ba, bb, bt) = (
        SynthPrefixBundle::generate(&dims, sess_a.len(), true, 0x11),
        SynthPrefixBundle::generate(&dims, sess_b.len(), true, 0x55),
        SynthPrefixBundle::generate(&dims, sess_t.len(), false, 0x99),
    );
    let (blob_a, blob_b, blob_t) = (
        ba.encode(&dims, sess_a.len()),
        bb.encode(&dims, sess_b.len()),
        bt.encode(&dims, sess_t.len()),
    );
    assert!(blob_b.len() > blob_a.len());
    {
        let cache = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, fp.clone()).unwrap();
        cache.store_bytes(&sess_a, blob_a.clone(), None);
        cache.store_bytes(&sess_b, blob_b, None);
        cache.store_bytes(&sess_t, blob_t, None);
        cache.flush();
    }
    let reopened = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, fp).unwrap();
    let (mut qa, mut qb, mut qt) = (sess_a.clone(), sess_b.clone(), sess_t.clone());
    qa.extend(9000..9008);
    qb.extend(9100..9106);
    qt.extend(9200..9204);
    check_restore_bundle(&reopened, &dims, &qa, sess_a.len(), true, &ba);
    check_restore_bundle(&reopened, &dims, &qb, sess_b.len(), true, &bb);
    check_restore_bundle(&reopened, &dims, &qt, sess_t.len(), false, &bt);
    let loaded_t = reopened
        .find_and_load_segments(&qt, qt.len() - 1, true, |n| dims.segment_lens(n))
        .unwrap();
    assert!(NemoChonkPrefixHeader::decode_checked(
        loaded_t.segments().unwrap()[0],
        &dims,
        sess_t.len(),
        true
    )
    .is_none());
    let wrong_fp = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, fp_other).unwrap();
    assert!(wrong_fp
        .find_and_load_segments(&qa, qa.len() - 1, true, |n| dims.segment_lens(n))
        .is_none());
    let wrong_dq = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, fp_w4).unwrap();
    assert!(wrong_dq
        .find_and_load_segments(&qa, qa.len() - 1, true, |n| dims.segment_lens(n))
        .is_none());

    check_nvme_prefix_corruption_and_95b_scaling(&dims, &blob_a, sess_a.len());
}

fn check_nvme_prefix_corruption_and_95b_scaling(
    dims: &NemoChonkDims,
    blob_a: &[u8],
    sess_a_len: usize,
) {
    let mut bad_magic = blob_a.to_vec();
    bad_magic[0] ^= 0xFF;
    assert!(decode_host_prefix_blob(&bad_magic, dims, sess_a_len, true).is_none());
    // Stale v1 header version must be rejected cleanly so legacy FP16 caches never corrupt Q8_0.
    let mut stale_v1 = blob_a.to_vec();
    stale_v1[8..12].copy_from_slice(&1u32.to_le_bytes());
    assert!(decode_host_prefix_blob(&stale_v1, dims, sess_a_len, true).is_none());
    assert!(decode_host_prefix_blob(
        blob_a,
        &NemoChonkDims {
            kv_quant: KvQuantMode::K8V4,
            ..*dims
        },
        sess_a_len,
        true
    )
    .is_none());
    assert!(decode_host_prefix_blob(
        blob_a,
        &NemoChonkDims {
            dim: dims.dim + 16,
            ..*dims
        },
        sess_a_len,
        true
    )
    .is_none());
    assert!(decode_host_prefix_blob(&blob_a[..blob_a.len() - 1], dims, sess_a_len, true).is_none());
    let prod = NemoChonkDims {
        num_gdp: 32,
        num_dsa: 8,
        gdp_heads: 24,
        head_dim: 256,
        idx_dim: 128,
        dim: 3072,
        has_mtp: true,
        kv_quant: KvQuantMode::Q8_0,
        ..NemoChonkDims::default()
    };
    let s128: usize = prod.segment_lens(128).unwrap().iter().sum();
    let s256: usize = prod.segment_lens(256).unwrap().iter().sum();
    // 128 tokens = 2 pages across 9 DSA layers: 9 * 128 * (2*(256+2) + 128*2) = 9 * 128 * 772 B.
    assert_eq!(s256 - s128, 128 * 9 * (2 * (256 + 2) + 128 * 2));
    assert_eq!(
        prod.segment_lens(128).unwrap()[0],
        NEMOCHONK_PFX_HEADER_BYTES
    );
}

#[test]
fn nvme_prefix_roundtrip_cold_restart_and_fingerprint_rejection() {
    check_nvme_prefix_roundtrip_and_rejection();
}

// --- Dense VRAM estimate & MTP coupled sampling offline tests ---

fn test_wide_dims(has_mtp: bool) -> (ModelConfig, NemoChonkDims) {
    let mut nc = NemoChonkConfig {
        num_blocks: 10,
        num_sublayers: 18,
        gdp_num_heads: 24,
        gdp_qk_head_dim: 128,
        gdp_v_head_dim: 64,
        dsa_topk: 2048,
        dsa_idx_heads: 4,
        dsa_idx_head_dim: 128,
        moe_latent_dim: 768,
        ..NemoChonkConfig::default()
    };
    for (i, slot) in nc.blocks.iter_mut().enumerate().take(10) {
        *slot = NemoChonkBlock {
            mixer: if i == 4 || i == 9 {
                NemoChonkMixerKind::Dsa
            } else {
                NemoChonkMixerKind::Gdp
            },
            ffn: match i {
                0 => NemoChonkFfnKind::Dense,
                9 => NemoChonkFfnKind::None,
                _ => NemoChonkFfnKind::Moe,
            },
            mixer_sublayer: (i * 2) as u8,
            ffn_sublayer: (i * 2 + 1) as u8,
        };
    }
    let mut cfg = ModelConfig::qwen38_flash_next();
    cfg.family = ModelFamily::NemoChonk;
    cfg.num_hidden_layers = nc.num_blocks;
    cfg.hidden_size = 3072;
    cfg.intermediate_size = 9216;
    cfg.moe.moe_intermediate_size = 1536;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 256;
    cfg.moe.num_experts = 128;
    cfg.moe.num_experts_per_tok = 8;
    cfg.mtp.depth = if has_mtp { 3 } else { 0 };
    cfg.max_position_embeddings = 32_768;
    cfg.nemochonk = nc;
    cfg.validate().unwrap();
    let dims = NemoChonkDims::from_config(&cfg, 4096, 64, has_mtp);
    (cfg, dims)
}

pub(super) fn test_nano_scale_dims() -> (ModelConfig, NemoChonkDims) {
    let mut nc = NemoChonkConfig {
        num_blocks: 40,
        num_sublayers: 72,
        gdp_num_heads: 24,
        gdp_qk_head_dim: 128,
        gdp_v_head_dim: 64,
        dsa_topk: 2048,
        dsa_idx_heads: 4,
        dsa_idx_head_dim: 128,
        moe_latent_dim: 768,
        ..NemoChonkConfig::default()
    };
    let pat = b"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    let mut nb = 0usize;
    for (sub, &ch) in pat.iter().enumerate() {
        match ch {
            b'M' | b'*' => {
                nc.blocks[nb] = NemoChonkBlock {
                    mixer: if ch == b'M' {
                        NemoChonkMixerKind::Gdp
                    } else {
                        NemoChonkMixerKind::Dsa
                    },
                    ffn: NemoChonkFfnKind::None,
                    mixer_sublayer: sub as u8,
                    ffn_sublayer: sub as u8,
                };
                nb += 1;
            }
            b'-' => {
                nc.blocks[nb - 1].ffn = NemoChonkFfnKind::Dense;
                nc.blocks[nb - 1].ffn_sublayer = sub as u8;
            }
            b'E' => nc.blocks[nb - 1].ffn = NemoChonkFfnKind::Moe,
            _ => unreachable!(),
        }
    }
    (nc.num_blocks, nc.num_sublayers) = (nb as u32, pat.len() as u32);
    let mut cfg = ModelConfig::qwen38_flash_next();
    cfg.family = ModelFamily::NemoChonk;
    cfg.num_hidden_layers = 40;
    cfg.hidden_size = 3072;
    cfg.intermediate_size = 12_288;
    cfg.moe.moe_intermediate_size = 4096;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 256;
    cfg.moe.num_experts = 512;
    cfg.moe.num_experts_per_tok = 10;
    cfg.mtp.depth = 3;
    cfg.max_position_embeddings = 1_048_576;
    cfg.nemochonk = nc;
    cfg.validate().unwrap();
    let dims = NemoChonkDims::from_config(&cfg, 16_384, 64, true);
    (cfg, dims)
}

#[test]
fn estimate_dense_bytes_increases_with_mtp() {
    let (cfg_no, dims_no) = test_wide_dims(false);
    let (cfg_yes, dims_yes) = test_wide_dims(true);
    let (b_no, b_yes) = (
        estimate_dense_bytes(&cfg_no, &dims_no, WeightPrecision::Q8),
        estimate_dense_bytes(&cfg_yes, &dims_yes, WeightPrecision::Q8),
    );
    assert!(b_no > 0);
    assert!(b_yes > b_no);
}

#[test]
fn nemochonk_w4a16_dense_budget_expands_hot_cap_and_respects_alignment() {
    assert_eq!(
        dense_proj_quant(
            WeightPrecision::W4,
            ProjectionSensitivityRole::LargeMatmul,
            3072,
            64
        ),
        WeightQuant::Q8G128
    );
    assert_eq!(
        dense_proj_quant(
            WeightPrecision::W4,
            ProjectionSensitivityRole::Indexer,
            512,
            3072
        ),
        WeightQuant::Q8G128
    );
    assert_eq!(
        dense_proj_quant(
            WeightPrecision::W4Conservative,
            ProjectionSensitivityRole::SensitiveGating,
            768,
            3072
        ),
        WeightQuant::Q8G128
    );
    assert_eq!(
        dense_proj_quant(
            WeightPrecision::W4,
            ProjectionSensitivityRole::SensitiveGating,
            768,
            3072
        ),
        WeightQuant::W4A16G128
    );
    assert_eq!(
        dense_proj_quant(
            WeightPrecision::Auto,
            ProjectionSensitivityRole::LargeMatmul,
            3072,
            3072
        ),
        WeightQuant::Q8G128
    );
    assert!(format_wide_res_weight_precision(WeightPrecision::Auto).contains("[online RTN:"));
    assert!(format_wide_res_weight_precision(WeightPrecision::W4).contains("W4A16_G128"));
    assert!(
        format_wide_res_weight_precision(WeightPrecision::W4Conservative).contains("conservative")
    );

    let (cfg, dims) = test_nano_scale_dims();
    let b_q8 = estimate_dense_bytes(&cfg, &dims, WeightPrecision::Q8);
    let b_cons = estimate_dense_bytes(&cfg, &dims, WeightPrecision::W4Conservative);
    let b_w4 = estimate_dense_bytes(&cfg, &dims, WeightPrecision::W4);
    assert!(b_w4 < b_cons);
    assert!(b_cons < b_q8);
    assert!(b_q8 - b_w4 > 1_500 * 1024 * 1024);

    let opts = CompiledLoadOptions {
        vram_cap_bytes: Some(15_744 * 1024 * 1024),
        ..CompiledLoadOptions::default()
    };
    let non_dense_fixed = 1_237 * 1024 * 1024u64;
    let slot_bytes = (dims.num_moe * dims.expert_lens().total_bytes()) as u64;
    let (_, hot_q8) = plan_wide_res_vram_budget(
        16 * 1024 * 1024 * 1024,
        non_dense_fixed + b_q8 as u64,
        slot_bytes,
        dims.num_experts,
        &opts,
    );
    let (_, hot_cons) = plan_wide_res_vram_budget(
        16 * 1024 * 1024 * 1024,
        non_dense_fixed + b_cons as u64,
        slot_bytes,
        dims.num_experts,
        &opts,
    );
    let (_, hot_w4) = plan_wide_res_vram_budget(
        16 * 1024 * 1024 * 1024,
        non_dense_fixed + b_w4 as u64,
        slot_bytes,
        dims.num_experts,
        &opts,
    );
    assert!(hot_cons > hot_q8);
    assert!(hot_w4 > hot_cons);
    assert!(hot_w4 - hot_q8 >= 15);
}

struct MtpOfflineSpecSim {
    max_ctx: usize,
    draft_k: usize,
    draft_penalty: f32,
    ctrl: MtpAdaptiveKController,
    pending: Option<PendingMtpSync>,
    d_vals: [f32; LM_VERIFY_TOPK],
    d_ids: [i32; LM_VERIFY_TOPK],
    round_probs: [f32; NEMOCHONK_MTP_MAX_K],
    last_avail_k: usize,
    last_is_probe: bool,
    host_carry_transitions: usize,
    step_v_ms: f64,
}

impl MtpOfflineSpecSim {
    fn new(
        prompt_len: usize,
        first_tok: i32,
        draft_penalty: f32,
        ctrl: MtpAdaptiveKController,
        step_v_ms: f64,
    ) -> Self {
        Self {
            max_ctx: 256,
            draft_k: NEMOCHONK_MTP_MAX_K,
            draft_penalty,
            ctrl,
            pending: Some(PendingMtpSync::OnHost {
                pos_start: prompt_len - 1,
                tokens: vec![first_tok],
                h_f16: vec![1u8; 8],
            }),
            d_vals: [f32::NEG_INFINITY; LM_VERIFY_TOPK],
            d_ids: [0i32; LM_VERIFY_TOPK],
            round_probs: [0.0f32; NEMOCHONK_MTP_MAX_K],
            last_avail_k: 0,
            last_is_probe: false,
            host_carry_transitions: 0,
            step_v_ms,
        }
    }

    fn fill_topk(tok: i32, pos: usize, penalty: f32, vals: &mut [f32], ids: &mut [i32]) {
        vals.fill(f32::NEG_INFINITY);
        ids.fill(0);
        let base = ((tok.unsigned_abs() as usize * 11 + pos * 7 + 1) % 90) as i32 + 1;
        let mut sorted = [
            (base, 3.4 - penalty),
            ((base + 5) % 90 + 1, 2.8),
            ((base + 13) % 90 + 1, 2.3),
            ((base + 29) % 90 + 1, 1.7),
        ];
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (i, &(id, v)) in sorted.iter().enumerate() {
            (ids[i], vals[i]) = (id, v);
        }
    }

    fn spill_pending_to_host(&mut self) {
        match self.pending.take() {
            Some(PendingMtpSync::OnDeviceLastH {
                pos_start,
                tokens,
                len,
            }) => {
                self.host_carry_transitions += 1;
                self.pending = Some(PendingMtpSync::OnHost {
                    pos_start,
                    tokens: tokens[..len].to_vec(),
                    h_f16: vec![1u8; len * 8],
                });
            }
            other => self.pending = other,
        }
    }
}

impl SpecSession for MtpOfflineSpecSim {
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let ctx_k = self.max_ctx.saturating_sub(ctx.cur_pos + 1);
        let avail_k = if ctx.rem_gen >= 2 && ctx_k >= 1 {
            self.draft_k.min(ctx.rem_gen - 1).min(ctx_k)
        } else {
            0
        };
        let (budget_k, is_probe) = if avail_k > 0 {
            self.ctrl.plan_max_k(avail_k)
        } else {
            (0, false)
        };
        (self.last_avail_k, self.last_is_probe) = (avail_k, is_probe);
        if budget_k == 0 {
            return Ok(None);
        }
        let _ = self
            .pending
            .take()
            .ok_or_else(|| EngineError::Runtime("missing pending".into()))?;
        ctx.batch[0] = ctx.cur_tok;
        let (mut k, mut session, mut draft_rec) = (0usize, MtpDraftSession::new(), Vec::new());
        for step in 0..budget_k {
            Self::fill_topk(
                ctx.batch[step],
                ctx.cur_pos + step,
                self.draft_penalty,
                &mut self.d_vals,
                &mut self.d_ids,
            );
            let (tok, prob) = if ctx.coupled.is_some() || ctx.sampler.is_some() {
                sample_mtp_topk_draft(ctx, step, (&self.d_vals, &self.d_ids), &mut draft_rec, 0)?
            } else {
                (self.d_ids[0], 0.90)
            };
            let dec = if self.ctrl.is_enabled() {
                self.ctrl.evaluate_step(&mut session, prob, budget_k)
            } else {
                DraftStepDecision::Continue
            };
            if dec == DraftStepDecision::StopDrop {
                break;
            }
            (ctx.batch[step + 1], self.round_probs[step], k) = (tok, prob, step + 1);
            if dec == DraftStepDecision::StopKeep {
                break;
            }
        }
        Ok(Some(DraftedBurst {
            k,
            planned_k: budget_k,
            used_lookup: false,
        }))
    }
    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        _: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        for (r, &tok) in batch.iter().enumerate() {
            let off = r * LM_VERIFY_TOPK;
            Self::fill_topk(
                tok,
                pos + r,
                0.0,
                &mut vvals[off..off + LM_VERIFY_TOPK],
                &mut vids[off..off + LM_VERIFY_TOPK],
            );
        }
        Ok(())
    }
    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        let mut tokens = [0i32; MAX_VERIFY_M];
        tokens[..commit.emitted_tokens.len()].copy_from_slice(commit.emitted_tokens);
        self.pending = Some(PendingMtpSync::OnDeviceLastH {
            pos_start: commit.pos_before,
            tokens,
            len: commit.emitted_tokens.len(),
        });
        Ok(CommitAccounting::VerifyAll)
    }
    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        _: Option<&mut xedeek_runtime::sampler::TokenSampler>,
        _: &[i32],
    ) -> Result<i32, EngineError> {
        self.spill_pending_to_host();
        Self::fill_topk(cur_tok, pos, 0.0, &mut self.d_vals, &mut self.d_ids);
        Ok(self.d_ids[0])
    }
    fn decode_target_only_coupled(
        &mut self,
        cur_tok: i32,
        pos: usize,
        coupled: &mut CoupledSampler,
    ) -> Result<i32, EngineError> {
        self.spill_pending_to_host();
        Self::fill_topk(cur_tok, pos, 0.0, &mut self.d_vals, &mut self.d_ids);
        Ok(coupled.sample_from_topk(pos, &self.d_vals, &self.d_ids))
    }
    fn on_spec_round_complete(&mut self, s: &RoundReport, stats: &mut SpeculativeStats) {
        stats.total_draft_proposed += s.k;
        stats.total_draft_accepted += s.accepted;
        stats.k_choice_counts[s.k.min(8)] += 1;
        self.ctrl.observe_spec_round(
            &self.round_probs[..s.k],
            s.accepted,
            4.9,
            4.5 * s.k.saturating_sub(1) as f64,
            s.k.saturating_sub(1),
            self.step_v_ms,
            self.last_is_probe,
        );
    }
    fn on_target_only_step(&mut self, _: f64, _: i32, _: usize, stats: &mut SpeculativeStats) {
        stats.k_choice_counts[0] += 1;
        self.ctrl.observe_bypass_round(39.0, self.last_avail_k > 0);
    }
    fn on_target_only_continue(&mut self, emitted_tok: i32) -> Result<(), EngineError> {
        if let Some(PendingMtpSync::OnHost { tokens, h_f16, .. }) = self.pending.as_mut() {
            tokens.push(emitted_tok);
            h_f16.extend_from_slice(&[2u8; 8]);
        }
        Ok(())
    }
}

fn target_only_topk_seq(prompt: &[i32], max_gen: usize, sampling: &SamplingParams) -> Vec<i32> {
    let (mut vals, mut ids) = ([f32::NEG_INFINITY; LM_VERIFY_TOPK], [0i32; LM_VERIFY_TOPK]);
    let mut coupled = (!sampling.is_pure_greedy())
        .then(|| CoupledSampler::new(sampling.clone(), CoupledSamplingMode::GumbelMax, prompt));
    MtpOfflineSpecSim::fill_topk(
        *prompt.last().unwrap(),
        prompt.len() - 1,
        0.0,
        &mut vals,
        &mut ids,
    );
    let first = coupled.as_mut().map_or(ids[0], |c| {
        c.sample_from_topk(prompt.len() - 1, &vals, &ids)
    });
    let (mut out, mut cur, mut pos) = (vec![first], first, prompt.len());
    while out.len() < max_gen {
        MtpOfflineSpecSim::fill_topk(cur, pos, 0.0, &mut vals, &mut ids);
        let next = coupled
            .as_mut()
            .map_or(ids[0], |c| c.sample_from_topk(pos, &vals, &ids));
        out.push(next);
        (cur, pos) = (next, pos + 1);
    }
    out
}

fn run_mtp_sim(
    prompt: &[i32],
    max_gen: usize,
    sampling: &SamplingParams,
    draft_penalty: f32,
    ctrl: MtpAdaptiveKController,
    step_v_ms: f64,
) -> (Vec<i32>, SpeculativeStats, MtpOfflineSpecSim) {
    let (mut vals, mut ids) = ([f32::NEG_INFINITY; LM_VERIFY_TOPK], [0i32; LM_VERIFY_TOPK]);
    let mut coupled = (!sampling.is_pure_greedy())
        .then(|| CoupledSampler::new(sampling.clone(), CoupledSamplingMode::GumbelMax, prompt));
    let mut recent = initial_recent(prompt, sampling, max_gen);
    MtpOfflineSpecSim::fill_topk(
        *prompt.last().unwrap(),
        prompt.len() - 1,
        0.0,
        &mut vals,
        &mut ids,
    );
    let first = match coupled.as_mut() {
        Some(c) => {
            let t = c.sample_from_topk(prompt.len() - 1, &vals, &ids);
            recent.push(t);
            t
        }
        None => ids[0],
    };
    let mut sim = MtpOfflineSpecSim::new(prompt.len(), first, draft_penalty, ctrl, step_v_ms);
    let mut lookup = PromptLookupIndex::new();
    let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
    let (mut generated, mut stats) = (Vec::with_capacity(max_gen), SpeculativeStats::default());
    idx.begin(prompt, &mut generated, first);
    let st = SpecLoopState {
        cur_tok: first,
        cur_pos: prompt.len(),
        max_gen,
        stops: StopTokens::new(-1, &[]),
        sampler: None,
        recent: &mut recent,
        generated: &mut generated,
        stats: &mut stats,
    };
    let _ =
        run_spec_loop_auto(&mut sim, &mut idx, st, coupled.as_mut(), |_| true, || false).unwrap();
    (generated, stats, sim)
}

#[test]
fn nemochonk_mtp_coupled_sampling_parity_and_spec_gate_host_carry_bypass() {
    let (prompt, max_gen) = ([7, 13, 19, 23, 29], 24);
    let sampling = SamplingParams {
        temperature: 1.10,
        top_p: 0.95,
        top_k: 32,
        repetition_penalty: 1.12,
        penalty_window: 16,
        seed: 0xC00C_95B0,
        ..SamplingParams::greedy()
    };
    let expected = target_only_topk_seq(&prompt, max_gen, &sampling);
    let ctrl_ok = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3)
        .with_initial_timings(39.0, 55.0, 14.0, 4.9, 4.5);
    let (gen_ok, stats_ok, _) = run_mtp_sim(&prompt, max_gen, &sampling, 0.25, ctrl_ok, 55.0);
    assert_eq!(gen_ok, expected);
    assert!(stats_ok.total_draft_accepted > 0);

    let ctrl_trip = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3)
        .with_initial_timings(39.0, 55.0, 14.0, 4.9, 4.5)
        .with_gate_config(SpecRuntimeGateConfig {
            max_k: 3,
            min_k: 1,
            baseline_itl_ms: Some(39.0),
            min_warmup_rounds: 2,
            consec_zero_trip: 3,
            cooldown_steps: 4,
            max_reprobe_failures: 1,
            ..SpecRuntimeGateConfig::default()
        });
    let (gen_trip, stats_trip, sim_trip) =
        run_mtp_sim(&prompt, max_gen, &sampling, 5.0, ctrl_trip, 75.0);
    assert_eq!(gen_trip, expected);
    assert!(sim_trip.host_carry_transitions >= 1);
    assert!(stats_trip.k_choice_counts[0] >= 4);
    assert!(matches!(
        sim_trip.ctrl.gate_state(),
        SpecGateState::CircuitOpen { .. } | SpecGateState::Disabled
    ));

    let greedy = SamplingParams::greedy();
    let expected_g = target_only_topk_seq(&prompt, 16, &greedy);
    let ctrl_g = MtpAdaptiveKController::new(AdaptiveKMode::Off, 3)
        .with_initial_timings(39.0, 55.0, 14.0, 4.9, 4.5);
    let (gen_g, stats_g, _) = run_mtp_sim(&prompt, 16, &greedy, 0.0, ctrl_g, 55.0);
    assert_eq!(gen_g, expected_g);
    assert_eq!(stats_g.total_draft_accepted, stats_g.total_draft_proposed);
}
