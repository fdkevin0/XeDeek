//! Offline [`RecordingComputeSink`] tests for [`super::NemoChonkTarget`] exercising the exact
//! production [`super::forward::dispatch_nemochonk_trunk`] path against real `.ze_info` schemas
//! when `xedeek_acm_g10.zebin_pack` is available (or `KernelCatalog::mock_all()` in CI).

use xedeek_core::arch::{ChannelMixerSpec, EngineRoute, ModelPlan, TokenMixerSpec};
use xedeek_core::{
    ModelConfig, ModelFamily, NemoChonkBlock, NemoChonkConfig, NemoChonkFfnKind, NemoChonkMixerKind,
};
use xedeek_l0::{
    resolve_kernels_path, resolve_pack_path, ArenaAlloc, ComputeSink, DeviceArena, KernelCatalog,
    RecordingComputeSink,
};

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::models::causal::open_offline_catalog_and_sink;
use crate::moe::{
    dispatch_grouped_moe_pair, dispatch_moe_dn_m1, dispatch_moe_gu_m1, GroupedHotMeta,
    GroupedMoeDispatch, GroupedMoeIo, HotExpertBiases, HotExpertSlices, M1MoeDispatch,
    MoeActivation, RouteProbe, SplitMoeScratch, SplitRoutedStep,
};
use crate::EngineError;

use super::forward::{dispatch_nemochonk_trunk, NemoChonkDispatchCtx, NemoChonkLayerBackend};
use super::{
    plan_state_arena, plan_workspace_arena, DenseFfnWeights, DsaStateSlices, DsaWeights,
    GdpStateSlices, GdpWeights, MoeWeights, NemoChonkBlockWeights, NemoChonkDims,
    NemoChonkFfnWeights, NemoChonkMixerWeights, NemoChonkWsSlices, WideResConn,
};

const MAX_CTX: usize = 256;
const MAX_M: usize = 16;

fn nemochonk_test_cfg() -> ModelConfig {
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
    nc.blocks[0] = NemoChonkBlock {
        mixer: NemoChonkMixerKind::Gdp,
        ffn: NemoChonkFfnKind::Dense,
        mixer_sublayer: 0,
        ffn_sublayer: 1,
    };
    nc.blocks[1] = NemoChonkBlock {
        mixer: NemoChonkMixerKind::Gdp,
        ffn: NemoChonkFfnKind::Moe,
        mixer_sublayer: 2,
        ffn_sublayer: 3,
    };
    nc.blocks[2] = NemoChonkBlock {
        mixer: NemoChonkMixerKind::Dsa,
        ffn: NemoChonkFfnKind::None,
        mixer_sublayer: 4,
        ffn_sublayer: 0,
    };
    ModelConfig {
        family: ModelFamily::NemoChonk,
        num_hidden_layers: 3,
        hidden_size: 512,
        intermediate_size: 512,
        num_attention_heads: 4,
        num_key_value_heads: 1,
        head_dim: 256,
        vocab_size: 1024,
        active_lm_head_vocab: 1024,
        max_position_embeddings: MAX_CTX as u32,
        moe: xedeek_core::MoeConfig {
            moe_intermediate_size: 256,
            num_experts: 16,
            num_experts_per_tok: 4,
            ..Default::default()
        },
        nemochonk: nc,
        ..ModelConfig::default()
    }
}

struct ResidentNemoChonkBackend<'a, S: ComputeSink + ?Sized> {
    sink: &'a mut S,
    dims: NemoChonkDims,
    clamp_scale: f32,
}

impl<S: ComputeSink + ?Sized> NemoChonkLayerBackend for ResidentNemoChonkBackend<'_, S> {
    type Sink = S;

    fn compute_sink(&mut self) -> Result<&mut S, EngineError> {
        Ok(self.sink)
    }

    fn begin_split_route(
        &mut self,
        _ws_arena: &DeviceArena,
        _sc: &SplitMoeScratch,
        _m: usize,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn finish_split_routed(
        &mut self,
        catalog: &KernelCatalog,
        _weight_arena: &mut DeviceArena,
        _ws_arena: &mut DeviceArena,
        step: &SplitRoutedStep<'_>,
    ) -> Result<(DevSlice, Option<RouteProbe>), EngineError> {
        let quants = (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32);
        let activation = MoeActivation::ClampedRelu2 {
            clamp_scale: self.clamp_scale,
        };
        let sc = step.sc;
        if step.m == 1 {
            let d = M1MoeDispatch {
                quants,
                activation,
                weights: step.hot.addrs(),
                biases: HotExpertBiases::default(),
                x: sc.d_x.addr(),
                mid: sc.d_moe_mid.addr(),
                y: sc.d_out.addr(),
                active_ids: sc.d_hot_ids.addr(),
                active_wts: sc.d_hot_wts.addr(),
                num_active: self.dims.top_k as i32,
                hidden: self.dims.latent as i32,
                inter: self.dims.moe_inter as i32,
                residual_add: None,
                w4_split_k: 0,
            };
            dispatch_moe_gu_m1(catalog, self.sink, &d)?;
            dispatch_moe_dn_m1(catalog, self.sink, &d, None)?;
        } else {
            let d = GroupedMoeDispatch {
                quants,
                activation,
                weights: step.hot.addrs(),
                biases: HotExpertBiases::default(),
                meta: GroupedHotMeta {
                    slots: sc.d_grp[0].addr(),
                    cnt: sc.d_grp[1].addr(),
                    tids: sc.d_grp[2].addr(),
                    pids: sc.d_grp[3].addr(),
                    wts: sc.d_grp[4].addr(),
                    hcnt: sc.d_grp[5].addr(),
                    hpids: sc.d_grp[6].addr(),
                    num_groups: self.dims.max_groups() as i32,
                    group_stride: self.dims.prefill_chunk_m as i32,
                    tok_pair_stride: self.dims.top_k as i32,
                },
                io: GroupedMoeIo {
                    x: sc.d_x.addr(),
                    mid: sc.d_moe_mid.addr(),
                    pair_out: sc.d_moe_pair_out.addr(),
                    y: sc.d_out.addr(),
                    residual_add: None,
                },
                m: step.m as i32,
                hidden: self.dims.latent as i32,
                inter: self.dims.moe_inter as i32,
            };
            dispatch_grouped_moe_pair(catalog, self.sink, &d, None)?;
        }
        Ok((sc.d_out, None))
    }
}

#[derive(Clone, Copy)]
struct SynLin {
    w: ArenaAlloc,
    s: ArenaAlloc,
    rows: i32,
    cols: i32,
}

impl SynLin {
    fn reserve(arena: &mut DeviceArena, rows: usize, cols: usize) -> Self {
        let q = WeightQuant::Q8G128;
        Self {
            w: arena.reserve(q.qweight_bytes(rows, cols)).unwrap(),
            s: arena.reserve(q.scale_bytes(rows, cols)).unwrap(),
            rows: rows as i32,
            cols: cols as i32,
        }
    }
    fn resolve(self, arena: &DeviceArena) -> LinearWeight {
        LinearWeight {
            quant: WeightQuant::Q8G128,
            w: DevSlice::from_alloc(arena, self.w).unwrap(),
            s: DevSlice::from_alloc(arena, self.s).unwrap(),
            global_scale: 1.0,
            out_features: self.rows,
            in_features: self.cols,
        }
    }
}

#[derive(Clone, Copy)]
struct SynConn([ArenaAlloc; 3]);

impl SynConn {
    fn reserve(arena: &mut DeviceArena) -> Self {
        Self([
            arena.reserve(12).unwrap(),
            arena.reserve(12).unwrap(),
            arena.reserve(12).unwrap(),
        ])
    }
    fn resolve(self, arena: &DeviceArena) -> WideResConn {
        WideResConn {
            read_w: DevSlice::from_alloc(arena, self.0[0]).unwrap(),
            write_w: DevSlice::from_alloc(arena, self.0[1]).unwrap(),
            ret_w: DevSlice::from_alloc(arena, self.0[2]).unwrap(),
        }
    }
}

enum SynMixer {
    Gdp {
        wqkv: SynLin,
        w_dbg: SynLin,
        conv_w: ArenaAlloc,
        a_log: ArenaAlloc,
        dt_bias: ArenaAlloc,
        o_norm: ArenaAlloc,
        wo: SynLin,
        state: GdpStateSlices,
    },
    Dsa {
        wqkv: SynLin,
        wo: SynLin,
        iq_w: ArenaAlloc,
        iq_b: ArenaAlloc,
        ik_w: ArenaAlloc,
        ik_b: ArenaAlloc,
        idx_wq_b: SynLin,
        idx_wk: SynLin,
        idx_wp: SynLin,
        state: DsaStateSlices,
    },
}

struct SynMoe {
    conn: SynConn,
    norm: ArenaAlloc,
    moe_idx: usize,
    sc_read: ArenaAlloc,
    sc_norm: ArenaAlloc,
    router_w: ArenaAlloc,
    router_b: ArenaAlloc,
    down_proj: SynLin,
    expert_norm: ArenaAlloc,
    up_proj: SynLin,
    shared_w1: SynLin,
    shared_w2: SynLin,
    hot: [ArenaAlloc; 4],
}

enum SynFfn {
    None,
    Dense {
        conn: SynConn,
        norm: ArenaAlloc,
        w1: SynLin,
        w2: SynLin,
    },
    Moe(Box<SynMoe>),
}

struct SynBlock {
    attn_conn: SynConn,
    attn_norm: ArenaAlloc,
    mixer: SynMixer,
    ffn: SynFfn,
}

fn reserve_syn_blocks(
    wa: &mut DeviceArena,
    plan: &ModelPlan,
    dims: &NemoChonkDims,
    gdp_st: &[GdpStateSlices],
    dsa_st: &[DsaStateSlices],
) -> Vec<SynBlock> {
    let lens = dims.expert_lens();
    let (mut gi, mut di, mut mi) = (0, 0, 0);
    plan.layers
        .iter()
        .map(|lp| {
            let attn_conn = SynConn::reserve(wa);
            let attn_norm = wa.reserve(dims.dim * 4).unwrap();
            let mixer = match lp.token_mixer {
                TokenMixerSpec::Gdp { .. } => {
                    let st = gdp_st[gi];
                    gi += 1;
                    SynMixer::Gdp {
                        wqkv: SynLin::reserve(wa, dims.gdp_heads * 704, dims.dim),
                        w_dbg: SynLin::reserve(wa, dims.gdp_heads * 68, dims.dim),
                        conv_w: wa.reserve(4 * dims.gdp_heads * 704 * 4).unwrap(),
                        a_log: wa.reserve(dims.gdp_heads * 4).unwrap(),
                        dt_bias: wa.reserve(dims.gdp_heads * 4).unwrap(),
                        o_norm: wa.reserve(dims.gdp_heads * 64 * 4).unwrap(),
                        wo: SynLin::reserve(wa, dims.dim, dims.gdp_heads * 64),
                        state: st,
                    }
                }
                TokenMixerSpec::Gqa { .. } => {
                    let st = dsa_st[di];
                    di += 1;
                    let q_dim = dims.n_heads * dims.head_dim;
                    SynMixer::Dsa {
                        wqkv: SynLin::reserve(wa, q_dim + 2 * dims.head_dim, dims.dim),
                        wo: SynLin::reserve(wa, dims.dim, q_dim),
                        iq_w: wa.reserve(dims.dim * 4).unwrap(),
                        iq_b: wa.reserve(dims.dim * 4).unwrap(),
                        ik_w: wa.reserve(dims.idx_dim * 4).unwrap(),
                        ik_b: wa.reserve(dims.idx_dim * 4).unwrap(),
                        idx_wq_b: SynLin::reserve(wa, dims.idx_heads * dims.idx_dim, dims.dim),
                        idx_wk: SynLin::reserve(wa, dims.idx_dim, dims.dim),
                        idx_wp: SynLin::reserve(wa, dims.idx_heads.next_multiple_of(16), dims.dim),
                        state: st,
                    }
                }
                ref other => panic!("unexpected NemoChonk token mixer {other:?}"),
            };
            let ffn = match lp.channel_mixer {
                ChannelMixerSpec::None => SynFfn::None,
                ChannelMixerSpec::DenseMlp { .. } => SynFfn::Dense {
                    conn: SynConn::reserve(wa),
                    norm: wa.reserve(dims.dim * 4).unwrap(),
                    w1: SynLin::reserve(wa, dims.dense_inter, dims.dim),
                    w2: SynLin::reserve(wa, dims.dim, dims.dense_inter),
                },
                ChannelMixerSpec::SparseMoe { .. } => {
                    let cur = mi;
                    mi += 1;
                    SynFfn::Moe(Box::new(SynMoe {
                        conn: SynConn::reserve(wa),
                        norm: wa.reserve(dims.dim * 4).unwrap(),
                        moe_idx: cur,
                        sc_read: wa.reserve(12).unwrap(),
                        sc_norm: wa.reserve(dims.dim * 4).unwrap(),
                        router_w: wa.reserve(dims.num_experts * dims.dim * 2).unwrap(),
                        router_b: wa.reserve(dims.num_experts * 4).unwrap(),
                        down_proj: SynLin::reserve(wa, dims.latent, dims.dim),
                        expert_norm: wa.reserve(dims.latent * 4).unwrap(),
                        up_proj: SynLin::reserve(wa, dims.dim, dims.latent),
                        shared_w1: SynLin::reserve(wa, dims.moe_inter, dims.dim),
                        shared_w2: SynLin::reserve(wa, dims.dim, dims.moe_inter),
                        hot: [
                            wa.reserve(dims.num_experts * lens.gu_qw).unwrap(),
                            wa.reserve(dims.num_experts * lens.gu_sc).unwrap(),
                            wa.reserve(dims.num_experts * lens.dn_qw).unwrap(),
                            wa.reserve(dims.num_experts * lens.dn_sc).unwrap(),
                        ],
                    }))
                }
            };
            SynBlock {
                attn_conn,
                attn_norm,
                mixer,
                ffn,
            }
        })
        .collect()
}

fn resolve_syn_blocks(wa: &DeviceArena, syn_blocks: Vec<SynBlock>) -> Vec<NemoChonkBlockWeights> {
    let sl = |a: ArenaAlloc| DevSlice::from_alloc(wa, a).unwrap();
    syn_blocks
        .into_iter()
        .map(|b| NemoChonkBlockWeights {
            attn_conn: b.attn_conn.resolve(wa),
            attn_norm: sl(b.attn_norm),
            mixer: match b.mixer {
                SynMixer::Gdp {
                    wqkv,
                    w_dbg,
                    conv_w,
                    a_log,
                    dt_bias,
                    o_norm,
                    wo,
                    state,
                } => NemoChonkMixerWeights::Gdp(GdpWeights {
                    wqkv: wqkv.resolve(wa),
                    w_dbg: w_dbg.resolve(wa),
                    qkv_conv_w: sl(conv_w),
                    a_log: sl(a_log),
                    dt_bias: sl(dt_bias),
                    o_norm: sl(o_norm),
                    wo: wo.resolve(wa),
                    state,
                }),
                SynMixer::Dsa {
                    wqkv,
                    wo,
                    iq_w,
                    iq_b,
                    ik_w,
                    ik_b,
                    idx_wq_b,
                    idx_wk,
                    idx_wp,
                    state,
                } => NemoChonkMixerWeights::Dsa(DsaWeights {
                    wqkv: wqkv.resolve(wa),
                    wo: wo.resolve(wa),
                    idx_q_norm_w: sl(iq_w),
                    idx_q_norm_b: sl(iq_b),
                    idx_k_norm_w: sl(ik_w),
                    idx_k_norm_b: sl(ik_b),
                    idx_wq_b: idx_wq_b.resolve(wa),
                    idx_wk: idx_wk.resolve(wa),
                    idx_weights_proj: idx_wp.resolve(wa),
                    state,
                }),
            },
            ffn: match b.ffn {
                SynFfn::None => NemoChonkFfnWeights::None,
                SynFfn::Dense { conn, norm, w1, w2 } => NemoChonkFfnWeights::Dense {
                    conn: conn.resolve(wa),
                    norm: sl(norm),
                    weights: DenseFfnWeights {
                        w1: w1.resolve(wa),
                        w2: w2.resolve(wa),
                    },
                },
                SynFfn::Moe(m) => NemoChonkFfnWeights::Moe {
                    conn: m.conn.resolve(wa),
                    norm: sl(m.norm),
                    weights: MoeWeights {
                        moe_layer_idx: Some(m.moe_idx),
                        shortcut_read_w: sl(m.sc_read),
                        shortcut_norm: sl(m.sc_norm),
                        router_w: sl(m.router_w),
                        router_bias: sl(m.router_b),
                        down_proj: m.down_proj.resolve(wa),
                        expert_norm: sl(m.expert_norm),
                        up_proj: m.up_proj.resolve(wa),
                        shared_w1: m.shared_w1.resolve(wa),
                        shared_w2: m.shared_w2.resolve(wa),
                        hot: HotExpertSlices {
                            gu_qw: sl(m.hot[0]),
                            gu_sc: sl(m.hot[1]),
                            dn_qw: sl(m.hot[2]),
                            dn_sc: sl(m.hot[3]),
                            ..HotExpertSlices::default()
                        },
                    },
                },
            },
        })
        .collect()
}

struct SyntheticNemoChonkHarness {
    cfg: ModelConfig,
    dims: NemoChonkDims,
    weight_arena: DeviceArena,
    _state_arena: DeviceArena,
    ws_arena: DeviceArena,
    ws: NemoChonkWsSlices,
    readout_w: DevSlice,
    final_norm: DevSlice,
    blocks: Vec<NemoChonkBlockWeights>,
}

impl SyntheticNemoChonkHarness {
    fn build(sink: &mut RecordingComputeSink) -> Self {
        let cfg = nemochonk_test_cfg();
        let plan = ModelPlan::from_config(&cfg).expect("ModelPlan::from_config");
        assert_eq!(plan.route(), EngineRoute::NemoChonkSpecialized);
        let dims = NemoChonkDims::from_config(&cfg, MAX_CTX, MAX_M, false);

        let (ws_planner, ws_plan, _) = plan_workspace_arena(&dims).unwrap();
        let ws_base = sink
            .alloc("nc_ws", ws_planner.total_reserved_bytes() as u64)
            .unwrap();
        let ws_mat = ws_planner.materialize_synthetic(ws_base).unwrap();
        let ws = ws_mat.resolve_layout::<NemoChonkWsSlices>(ws_plan).unwrap();

        let (st_planner, (gdp_p, dsa_p, _)) = plan_state_arena(&dims).unwrap();
        let st_base = sink
            .alloc("nc_state", st_planner.total_reserved_bytes() as u64)
            .unwrap();
        let st_mat = st_planner.materialize_synthetic(st_base).unwrap();
        let gdp_st = st_mat.resolve_vec::<GdpStateSlices>(gdp_p).unwrap();
        let dsa_st = st_mat.resolve_vec::<DsaStateSlices>(dsa_p).unwrap();

        let mut wa = DeviceArena::new();
        let a_readout = wa.reserve(12).unwrap();
        let a_final_norm = wa.reserve(dims.dim * 4).unwrap();
        let syn_blocks = reserve_syn_blocks(&mut wa, &plan, &dims, &gdp_st, &dsa_st);
        let w_base = sink
            .alloc("nc_weights", wa.total_reserved_bytes() as u64)
            .unwrap();
        wa.materialize_synthetic(w_base).unwrap();
        let blocks = resolve_syn_blocks(&wa, syn_blocks);
        let readout_w = DevSlice::from_alloc(&wa, a_readout).unwrap();
        let final_norm = DevSlice::from_alloc(&wa, a_final_norm).unwrap();
        Self {
            cfg,
            dims,
            weight_arena: wa,
            _state_arena: st_mat.into_arena(),
            ws_arena: ws_mat.into_arena(),
            ws,
            readout_w,
            final_norm,
            blocks,
        }
    }

    fn run(
        &mut self,
        catalog: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        m: usize,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let mut ctx = NemoChonkDispatchCtx {
            catalog,
            cfg: &self.cfg,
            weight_arena: &mut self.weight_arena,
            ws_arena: &mut self.ws_arena,
            ws: &self.ws,
        };
        let mut backend = ResidentNemoChonkBackend {
            sink,
            dims: self.dims,
            clamp_scale: self.cfg.nemochonk.relu2_clamp_scale,
        };
        dispatch_nemochonk_trunk(
            &mut ctx,
            &mut backend,
            &self.blocks,
            Some((self.readout_w, self.final_norm)),
            (m, pos_start),
            None,
            &[],
        )
    }
}

#[test]
fn offline_nemochonk_m1_short_decode_matches_strict_kernel_abi() {
    let (catalog, mut sink, has_real_pack) = open_offline_catalog_and_sink();
    assert_eq!(
        has_real_pack,
        resolve_pack_path(&resolve_kernels_path()).is_some_and(|p| p.is_file())
    );
    let mut h = SyntheticNemoChonkHarness::build(&mut sink);
    h.run(&catalog, &mut sink, 1, 0)
        .expect("M=1 pos=0 decode must satisfy strict ABI");

    assert_eq!(sink.launches_matching("wide_res_init").len(), 1);
    assert_eq!(sink.launches_matching("wide_res_read_rmsnorm").len(), 7);
    assert_eq!(sink.launches_matching("gdn_conv1d_silu").len(), 2);
    assert_eq!(sink.launches_matching("gdp_step").len(), 2);
    assert_eq!(sink.launches_matching("dsa_kv_scatter").len(), 1);
    assert_eq!(sink.launches_matching("dsa_mqa256_fwd").len(), 1);
    assert_eq!(sink.launches_matching("clamped_relu2_inplace").len(), 2);
    assert_eq!(sink.launches_matching("nemochonk_router_topk").len(), 1);
    assert_eq!(sink.launches_matching("moe_mxfp4_up_relu2").len(), 1);
    assert_eq!(sink.launches_matching("moe_mxfp4_down_accum").len(), 1);
    assert_eq!(sink.launches_matching("wide_res_write").len(), 5);
    assert_eq!(sink.launches_matching("dsa_indexer_scores").len(), 0);
    assert_eq!(sink.launches_matching("dsa_radix_topk").len(), 0);
    assert_eq!(sink.launches_matching("dsa_mqa256_split_reduce").len(), 0);
}

#[test]
fn offline_nemochonk_m1_long_context_triggers_indexer_and_split_kv() {
    let (catalog, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticNemoChonkHarness::build(&mut sink);
    h.run(&catalog, &mut sink, 1, 140)
        .expect("M=1 pos=140 long-context decode must satisfy strict ABI");

    assert_eq!(sink.launches_matching("dsa_kv_scatter").len(), 1);
    assert_eq!(sink.launches_matching("dsa_indexer_scores").len(), 1);
    assert_eq!(sink.launches_matching("dsa_radix_topk").len(), 1);
    assert_eq!(sink.launches_matching("dsa_mqa256_fwd").len(), 1);
    assert_eq!(sink.launches_matching("dsa_mqa256_split_reduce").len(), 1);
    assert_eq!(sink.launches_matching("moe_mxfp4_up_relu2").len(), 1);
    assert_eq!(sink.launches_matching("moe_mxfp4_down_accum").len(), 1);
}

#[test]
fn offline_nemochonk_m16_prefill_uses_grouped_mxfp4_relu2() {
    let (catalog, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticNemoChonkHarness::build(&mut sink);
    h.run(&catalog, &mut sink, MAX_M, 0)
        .expect("M=16 prefill must satisfy strict ABI");

    assert_eq!(sink.launches_matching("wide_res_init").len(), 1);
    assert_eq!(sink.launches_matching("gdn_conv1d_silu").len(), 2);
    assert_eq!(sink.launches_matching("gdp_step").len(), 2);
    assert_eq!(sink.launches_matching("dsa_kv_scatter").len(), 1);
    assert_eq!(sink.launches_matching("dsa_mqa256_fwd").len(), 1);
    assert_eq!(sink.launches_matching("dsa_mqa256_split_reduce").len(), 0);
    assert_eq!(
        sink.launches_matching("moe_mxfp4_up_relu2_grouped").len(),
        1
    );
    assert_eq!(
        sink.launches_matching("moe_mxfp4_down_grouped_xmx_stage1")
            .len(),
        1
    );
    assert_eq!(
        sink.launches_matching("moe_w4a16_down_reduce_stage2").len(),
        1
    );
    assert_eq!(sink.launches_matching("moe_mxfp4_up_relu2_impl").len(), 0);
}

#[test]
fn offline_nemochonk_strict_sink_rejects_corrupt_addr_and_rotated_arena() {
    let (catalog, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticNemoChonkHarness::build(&mut sink);
    let saved = h.ws.d_streams;
    h.ws.d_streams = DevSlice::from_raw_test_addr(0xDEAD_BEEF_0000);
    let err = h
        .run(&catalog, &mut sink, 1, 0)
        .expect_err("corrupted d_streams must fail strict allocation check");
    assert!(
        err.to_string().contains("outside all"),
        "expected strict allocation bounds error, got: {err}"
    );
    h.ws.d_streams = saved;

    let before = sink.launch_count();
    h.ws_arena.reset().unwrap();
    let _ = h.ws_arena.reserve(4096).unwrap();
    let fresh_base = sink.alloc("nc_ws_rotated", 4096).unwrap();
    h.ws_arena.materialize_synthetic(fresh_base).unwrap();
    let err = h
        .run(&catalog, &mut sink, 1, 0)
        .expect_err("rotated ws_arena must fail arena handle provenance check");
    assert!(
        err.to_string().contains("arena"),
        "expected arena mismatch error, got: {err}"
    );
    assert_eq!(sink.launch_count(), before);
}
