//! Offline [`xedeek_gpu::RecordingComputeSink`] tests for WideResidual (`NemoChonk`: GDP + DSA +
//! Latent MXFP4 MoE), parallel `BF16 -> Q8_0` packing, L2 NVMe `XDNCPFX1` prefix cache roundtrips,
//! dense VRAM sizing, and embedded Depth-3 MTP coupled sampling inside [`super::super::CompiledEngine`].

use std::sync::atomic::{AtomicUsize, Ordering};

use half::bf16;
use xedeek_core::arch::{ChannelMixerSpec, EngineRoute, ModelPlan, TokenMixerSpec};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::quant::q8::quantize_pack_q8_g128;
use xedeek_core::{
    ModelConfig, ModelFamily, NemoChonkBlock, NemoChonkConfig, NemoChonkFfnKind, NemoChonkMixerKind,
};
use xedeek_gpu::{ComputeSink, DeviceArena};

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::kv::nvme_cache::{checked_segment_total, split_segments, NvmeStateCache};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::WeightQuant;
use crate::models::causal::rmsnorm_f16_typed;
use crate::models::offline_harness::*;
use crate::moe::{MoePass, SplitRoutedStep};
use crate::state::StateArena;
use crate::EngineError;

use super::super::exec::execute_program;
use super::super::loader::build_compiled_state_layout;
use super::super::loader::wide_res::{
    cold_load_worker_count, estimate_dense_bytes, pack_bf16_parts_q8_parallel, run_bounded_pipeline,
};
use super::super::ops::dsa::{resolve_dsa_ik_state, run_dsa_mixer_sink, DsaExecEnv};
use super::super::ops::ffn::{
    dispatch_latent_finish_post, dispatch_latent_route_kernels, dispatch_latent_shared_raw,
    dispatch_resident_split_mxfp4,
};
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

fn build_dsa_weights(w: &mut Bump, d: &NemoChonkDims) -> DsaLayerWeights {
    let qd = d.n_heads * d.head_dim;
    let q = WeightQuant::Q8G128;
    DsaLayerWeights {
        wqkv: w.lin(q, qd + 2 * d.head_dim, d.dim),
        wo: w.lin(q, d.dim, qd),
        idx_q_norm_w: w.s(),
        idx_q_norm_b: w.s(),
        idx_k_norm_w: w.s(),
        idx_k_norm_b: w.s(),
        idx_wq_b: w.lin(q, d.idx_heads * d.idx_dim, d.dim),
        idx_wk: w.lin(q, d.idx_dim, d.dim),
        idx_weights_proj: w.lin(q, d.idx_heads.next_multiple_of(16), d.dim),
    }
}

fn build_latent_moe_weights(
    w: &mut Bump,
    d: &NemoChonkDims,
    moe_layer_idx: Option<usize>,
) -> LatentMoeWeights {
    let eq = (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32);
    let q = WeightQuant::Q8G128;
    LatentMoeWeights {
        moe_layer_idx,
        shortcut_read_w: w.s(),
        shortcut_norm: w.s(),
        router_w: w.s(),
        router_bias: w.s(),
        down_proj: w.lin(q, d.latent, d.dim),
        expert_norm: w.s(),
        up_proj: w.lin(q, d.dim, d.latent),
        shared_w1: w.lin(q, d.moe_inter, d.dim),
        shared_w2: w.lin(q, d.dim, d.moe_inter),
        hot: w.exp(eq, [d.num_experts, d.latent, d.moe_inter], false),
    }
}

fn build_wide_blocks(
    w: &mut Bump,
    plan: &ModelPlan,
    d: &NemoChonkDims,
) -> (
    Vec<DevSlice>,
    Vec<[WideResConn; 2]>,
    Vec<CompiledLayerWeights>,
) {
    let q = WeightQuant::Q8G128;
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
                wqkv: w.lin(q, d.gdp_heads * 704, d.dim),
                w_dbg: w.lin(q, d.gdp_heads * 68, d.dim),
                qkv_conv_w: w.s(),
                a_log: w.s(),
                dt_bias: w.s(),
                o_norm: w.s(),
                wo: w.lin(q, d.dim, d.gdp_heads * 64),
            }),
            TokenMixerSpec::Gqa { .. } => TokenMixerWeights::Dsa(build_dsa_weights(w, d)),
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
                    w1: w.lin(q, d.dense_inter, d.dim),
                    w2: w.lin(q, d.dim, d.dense_inter),
                }),
            ),
            ChannelMixerSpec::SparseMoe { .. } => {
                let cur = mi;
                mi += 1;
                (
                    conn(w),
                    w.s(),
                    ChannelMixerWeights::LatentMoe(build_latent_moe_weights(w, d, Some(cur))),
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
        Self::open_with_ctx(256, chunk_m, num_experts, top_k, has_mtp)
    }

    pub(super) fn open_with_ctx(
        max_ctx: usize,
        chunk_m: usize,
        num_experts: u32,
        top_k: u32,
        has_mtp: bool,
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
        let (norm_weights, wide_conns, layers) = build_wide_blocks(&mut w, &plan, &dims);
        let mtp_weights = has_mtp.then(|| {
            let lq = WeightQuant::Q8G128;
            MtpDeviceWeights {
                norm_e: w.s(),
                norm_h: w.s(),
                linear_e: w.lin(lq, dims.dim, dims.dim),
                linear_h: w.lin(lq, dims.dim, dims.dim),
                out_norm: w.s(),
                attn_norm: w.s(),
                dsa: build_dsa_weights(&mut w, &dims),
                ffn_norm: w.s(),
                moe: build_latent_moe_weights(&mut w, &dims, None),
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
            mamba2_planes: None,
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
    check_run!(
        h.env,
        h.run_mtp_forward(1, 140),
        "q8_g128_linear_f16 qknorm_prope_kvwrite dsa_indexer_scores gqa_sparse_decode_256_split_s1 moe_mxfp4_up_relu2",
        ""
    );
    check_run!(
        h.env,
        h.run_mtp_forward(4, 141),
        "q8_g128_linear_f16_verify qknorm_prope_kvwrite gqa_sparse_decode_256_split_s1 moe_mxfp4_up_relu2_grouped",
        ""
    );
    assert_strict_boundaries!(h.env, h.ws_arena, h.ws.d_streams, h.run(64, 0), "");
}

// --- Parallel BF16 -> Q8_0 packer + bounded pipeline offline parity helpers ---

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

fn check_bf16_q8_parallel_and_pipeline() {
    for (rows, cols, seed) in [(16, 128, 1), (160, 384, 3)] {
        let (raw, f32_ref) = synth_bf16_matrix(rows, cols, seed);
        let expected = quantize_pack_q8_g128(&f32_ref, rows, cols).unwrap();
        for w in [1, 4] {
            assert_eq!(
                pack_bf16_parts_q8_parallel(&[(&raw, rows)], cols, 0, cols, rows, cols, w).unwrap(),
                expected
            );
        }
    }
    // Fused multi-part + row-pad + k-pad + column-split parity.
    let ((r0, f0), (r1, f1)) = (
        synth_bf16_matrix(24, 256, 11),
        synth_bf16_matrix(88, 256, 12),
    );
    let fused: Vec<f32> = f0.into_iter().chain(f1).collect();
    assert_eq!(
        pack_bf16_parts_q8_parallel(&[(&r0, 24), (&r1, 88)], 256, 0, 256, 112, 256, 4).unwrap(),
        quantize_pack_q8_g128(&fused, 112, 256).unwrap()
    );
    let (rk, fk) = synth_bf16_matrix(4, 200, 31);
    let mut pad = vec![0.0f32; 16 * 256];
    for r in 0..4 {
        pad[r * 256..r * 256 + 200].copy_from_slice(&fk[r * 200..(r + 1) * 200]);
    }
    assert_eq!(
        pack_bf16_parts_q8_parallel(&[(&rk, 4)], 200, 0, 200, 16, 256, 4).unwrap(),
        quantize_pack_q8_g128(&pad, 16, 256).unwrap()
    );
    let (rm, fm) = synth_bf16_matrix(32, 512, 41);
    let right: Vec<f32> = (0..32)
        .flat_map(|r| fm[r * 512 + 256..(r + 1) * 512].iter().copied())
        .collect();
    assert_eq!(
        pack_bf16_parts_q8_parallel(&[(&rm, 32)], 512, 256, 256, 32, 256, 4).unwrap(),
        quantize_pack_q8_g128(&right, 32, 256).unwrap()
    );
    assert!(pack_bf16_parts_q8_parallel(&[(&[0u8; 32], 1)], 16, 0, 16, 15, 128, 2).is_err());

    let (in_flight, max_in_flight) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let mut seen = Vec::new();
    run_bounded_pipeline(
        0usize..12,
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
    assert_eq!(seen, (0..12).map(|i| i * 3).collect::<Vec<_>>());
    assert!(max_in_flight.load(Ordering::SeqCst) <= 4);
    assert_eq!(
        run_bounded_pipeline(
            0usize..8,
            2,
            |i| if i == 3 { Err("p") } else { Ok(i) },
            |_| Ok(())
        ),
        Err("p")
    );
    assert_eq!(
        run_bounded_pipeline(0usize..8, 2, Ok::<usize, &'static str>, |v| {
            if v == 2 {
                Err("c")
            } else {
                Ok(())
            }
        }),
        Err("c")
    );
}

#[test]
fn bf16_q8_parallel_and_bounded_pipeline_parity() {
    assert!(cold_load_worker_count() >= 1);
    check_bf16_q8_parallel_and_pipeline();
}

// --- L2 NVMe prefix header, roundtrip, and rejection ---

pub(super) fn pattern_bytes(len: usize, tag: u8) -> Vec<u8> {
    (0..len)
        .map(|i| tag.wrapping_add((i.wrapping_mul(31) ^ (i >> 7)) as u8))
        .collect()
}

fn build_prefix_blob(dims: &NemoChonkDims, prefix_len: usize, has_mtp: bool, tag: u8) -> Vec<u8> {
    let lens = dims.segment_lens(prefix_len).unwrap();
    let total = checked_segment_total(&lens).unwrap();
    let mut blob = pattern_bytes(total, tag);
    let hdr = NemoChonkPrefixHeader::new(dims, prefix_len, has_mtp).encode();
    blob[..NEMOCHONK_PFX_HEADER_BYTES].copy_from_slice(&hdr);
    blob
}

fn check_prefix_header_rejections_and_95b_scaling(
    dims: &NemoChonkDims,
    hdr_bytes: &[u8],
    blob_a: &[u8],
) {
    let mut bad_magic = hdr_bytes.to_vec();
    bad_magic[0] ^= 0xFF;
    assert!(NemoChonkPrefixHeader::decode_checked(&bad_magic, dims, 32, true).is_none());
    let mut stale_v1 = hdr_bytes.to_vec();
    stale_v1[8..12].copy_from_slice(&1u32.to_le_bytes());
    assert!(NemoChonkPrefixHeader::decode_checked(&stale_v1, dims, 32, true).is_none());
    assert!(NemoChonkPrefixHeader::decode_checked(
        hdr_bytes,
        &NemoChonkDims {
            kv_quant: KvQuantMode::K8V4,
            ..*dims
        },
        32,
        true
    )
    .is_none());
    assert!(NemoChonkPrefixHeader::decode_checked(
        hdr_bytes,
        &NemoChonkDims {
            dim: dims.dim + 16,
            ..*dims
        },
        32,
        true
    )
    .is_none());
    assert!(split_segments(&blob_a[..blob_a.len() - 1], &dims.segment_lens(32).unwrap()).is_none());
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
    let (s128, s256): (usize, usize) = (
        prod.segment_lens(128).unwrap().iter().sum(),
        prod.segment_lens(256).unwrap().iter().sum(),
    );
    assert_eq!(s256 - s128, 128 * 9 * (2 * (256 + 2) + 128 * 2));
}

#[test]
fn nvme_prefix_roundtrip_cold_restart_and_fingerprint_rejection() {
    let dir = tempfile::tempdir().unwrap();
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
    let fp = nemochonk_nvme_fingerprint("sha256-model-a", &dims);
    let fp_k8v4 = nemochonk_nvme_fingerprint(
        "sha256-model-a",
        &NemoChonkDims {
            kv_quant: KvQuantMode::K8V4,
            ..dims
        },
    );
    assert!(fp.starts_with("nemochonk-v2|") && fp != fp_k8v4);

    let (sess_a, sess_t): (Vec<i32>, Vec<i32>) = ((1000..1032).collect(), (3000..3024).collect());
    let (blob_a, blob_t) = (
        build_prefix_blob(&dims, 32, true, 0x11),
        build_prefix_blob(&dims, 24, false, 0x99),
    );
    let cache = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, fp.clone()).unwrap();
    cache.store_bytes(&sess_a, blob_a.clone(), None);
    cache.store_bytes(&sess_t, blob_t, None);
    cache.flush();
    drop(cache);

    let reopened = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, fp).unwrap();
    let (mut qa, mut qt) = (sess_a, sess_t);
    qa.push(9000);
    qt.push(9200);
    let loaded = reopened
        .find_and_load_segments(&qa, 32, true, |n| dims.segment_lens(n))
        .unwrap();
    let flat: Vec<u8> = loaded
        .segments()
        .unwrap()
        .into_iter()
        .flatten()
        .copied()
        .collect();
    assert_eq!(flat, blob_a);
    let hdr =
        NemoChonkPrefixHeader::decode_checked(&flat[..NEMOCHONK_PFX_HEADER_BYTES], &dims, 32, true)
            .unwrap();
    assert_eq!((hdr.prefix_len, hdr.has_mtp_state()), (32, true));
    let lt = reopened
        .find_and_load_segments(&qt, 24, true, |n| dims.segment_lens(n))
        .unwrap();
    assert!(
        NemoChonkPrefixHeader::decode_checked(lt.segments().unwrap()[0], &dims, 24, true).is_none()
    );
    let wrong_fp = NvmeStateCache::open(
        Some(dir.path()),
        1.0,
        24.0,
        nemochonk_nvme_fingerprint("other", &dims),
    )
    .unwrap();
    assert!(wrong_fp
        .find_and_load_segments(&qa, 32, true, |n| dims.segment_lens(n))
        .is_none());

    check_prefix_header_rejections_and_95b_scaling(
        &dims,
        &flat[..NEMOCHONK_PFX_HEADER_BYTES],
        &blob_a,
    );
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
    let (mut cfg_no, dims_yes) = test_nano_scale_dims();
    let b_yes = estimate_dense_bytes(&cfg_no, &dims_yes);
    cfg_no.mtp.depth = 0;
    let dims_no = NemoChonkDims::from_config(&cfg_no, 16_384, 64, false);
    let b_no = estimate_dense_bytes(&cfg_no, &dims_no);
    assert!(b_no > 0 && b_yes > b_no);
}
