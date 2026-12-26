//! Offline [`RecordingComputeSink`] tests for [`super::NemoChonkTarget`].

use xedeek_core::arch::{ChannelMixerSpec, EngineRoute, ModelPlan, TokenMixerSpec};
use xedeek_core::{
    ModelConfig, ModelFamily, NemoChonkBlock, NemoChonkConfig, NemoChonkFfnKind, NemoChonkMixerKind,
};
use xedeek_l0::{ComputeSink, DeviceArena, KernelCatalog};

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::linear_dispatch::WeightQuant;
use crate::models::offline_harness::*;
use crate::moe::{
    dispatch_grouped_moe_pair, dispatch_moe_dn_m1, dispatch_moe_gu_m1, GroupedHotMeta,
    GroupedMoeDispatch, GroupedMoeIo, HotExpertBiases, M1MoeDispatch, MoeActivation, RouteProbe,
    SplitMoeScratch, SplitRoutedStep,
};
use crate::EngineError;

use super::forward::{dispatch_nemochonk_trunk, NemoChonkDispatchCtx, NemoChonkLayerBackend};
use super::*;

struct ResidentNemoChonkBackend<'a, S: ComputeSink + ?Sized>(&'a mut S, NemoChonkDims, f32);

impl<S: ComputeSink + ?Sized> NemoChonkLayerBackend for ResidentNemoChonkBackend<'_, S> {
    type Sink = S;
    fn compute_sink(&mut self) -> Result<&mut S, EngineError> {
        Ok(self.0)
    }
    fn begin_split_route(
        &mut self,
        _: &DeviceArena,
        _: &SplitMoeScratch,
        _: usize,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn finish_split_routed(
        &mut self,
        cat: &KernelCatalog,
        _: &mut DeviceArena,
        _: &mut DeviceArena,
        step: &SplitRoutedStep<'_>,
    ) -> Result<(DevSlice, Option<RouteProbe>), EngineError> {
        let quants = (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32);
        let activation = MoeActivation::ClampedRelu2 {
            clamp_scale: self.2,
        };
        let (sc, d) = (step.sc, self.1);
        if step.m == 1 {
            let m1 = M1MoeDispatch {
                quants,
                activation,
                weights: step.hot.addrs(),
                biases: HotExpertBiases::default(),
                x: sc.d_x.addr(),
                mid: sc.d_moe_mid.addr(),
                y: sc.d_out.addr(),
                active_ids: sc.d_hot_ids.addr(),
                active_wts: sc.d_hot_wts.addr(),
                num_active: d.top_k as i32,
                hidden: d.latent as i32,
                inter: d.moe_inter as i32,
                residual_add: None,
                w4_split_k: 0,
            };
            dispatch_moe_gu_m1(cat, self.0, &m1)?;
            dispatch_moe_dn_m1(cat, self.0, &m1, None)?;
        } else {
            let g = sc.d_grp.map(DevSlice::addr);
            let grp = GroupedMoeDispatch {
                quants,
                activation,
                weights: step.hot.addrs(),
                biases: HotExpertBiases::default(),
                meta: GroupedHotMeta {
                    slots: g[0],
                    cnt: g[1],
                    tids: g[2],
                    pids: g[3],
                    wts: g[4],
                    hcnt: g[5],
                    hpids: g[6],
                    num_groups: d.max_groups() as i32,
                    group_stride: d.prefill_chunk_m as i32,
                    tok_pair_stride: d.top_k as i32,
                },
                io: GroupedMoeIo {
                    x: sc.d_x.addr(),
                    mid: sc.d_moe_mid.addr(),
                    pair_out: sc.d_moe_pair_out.addr(),
                    y: sc.d_out.addr(),
                    residual_add: None,
                },
                m: step.m as i32,
                hidden: d.latent as i32,
                inter: d.moe_inter as i32,
            };
            dispatch_grouped_moe_pair(cat, self.0, &grp, None)?;
        }
        Ok((sc.d_out, None))
    }
}

fn conn(w: &mut Bump) -> WideResConn {
    WideResConn {
        read_w: w.s(),
        write_w: w.s(),
        ret_w: w.s(),
    }
}

fn build_blocks(
    w: &mut Bump,
    plan: &ModelPlan,
    d: &NemoChonkDims,
    gdp: &[GdpStateSlices],
    dsa: &[DsaStateSlices],
) -> Vec<NemoChonkBlockWeights> {
    let (q, eq) = (
        WeightQuant::Q8G128,
        (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
    );
    let (mut gi, mut di, mut mi) = (0, 0, 0);
    plan.layers
        .iter()
        .map(|lp| {
            let mixer = match lp.token_mixer {
                TokenMixerSpec::Gdp { .. } => {
                    gi += 1;
                    NemoChonkMixerWeights::Gdp(GdpWeights {
                        wqkv: w.lin(q, d.gdp_heads * 704, d.dim),
                        w_dbg: w.lin(q, d.gdp_heads * 68, d.dim),
                        qkv_conv_w: w.s(),
                        a_log: w.s(),
                        dt_bias: w.s(),
                        o_norm: w.s(),
                        wo: w.lin(q, d.dim, d.gdp_heads * 64),
                        state: gdp[gi - 1],
                    })
                }
                TokenMixerSpec::Gqa { .. } => {
                    di += 1;
                    let qd = d.n_heads * d.head_dim;
                    NemoChonkMixerWeights::Dsa(DsaWeights {
                        wqkv: w.lin(q, qd + 2 * d.head_dim, d.dim),
                        wo: w.lin(q, d.dim, qd),
                        idx_q_norm_w: w.s(),
                        idx_q_norm_b: w.s(),
                        idx_k_norm_w: w.s(),
                        idx_k_norm_b: w.s(),
                        idx_wq_b: w.lin(q, d.idx_heads * d.idx_dim, d.dim),
                        idx_wk: w.lin(q, d.idx_dim, d.dim),
                        idx_weights_proj: w.lin(q, d.idx_heads.next_multiple_of(16), d.dim),
                        state: dsa[di - 1],
                    })
                }
                ref other => panic!("unexpected mixer {other:?}"),
            };
            let ffn = match lp.channel_mixer {
                ChannelMixerSpec::None => NemoChonkFfnWeights::None,
                ChannelMixerSpec::DenseMlp { .. } => NemoChonkFfnWeights::Dense {
                    conn: conn(w),
                    norm: w.s(),
                    weights: DenseFfnWeights {
                        w1: w.lin(q, d.dense_inter, d.dim),
                        w2: w.lin(q, d.dim, d.dense_inter),
                    },
                },
                ChannelMixerSpec::SparseMoe { .. } => {
                    mi += 1;
                    NemoChonkFfnWeights::Moe {
                        conn: conn(w),
                        norm: w.s(),
                        weights: MoeWeights {
                            moe_layer_idx: Some(mi - 1),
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
                        },
                    }
                }
            };
            NemoChonkBlockWeights {
                attn_conn: conn(w),
                attn_norm: w.s(),
                mixer,
                ffn,
            }
        })
        .collect()
}

struct NemoChonkHarness {
    env: SyntheticModelHarness,
    cfg: ModelConfig,
    dims: NemoChonkDims,
    arenas: [DeviceArena; 3],
    ws: NemoChonkWsSlices,
    tail: (DevSlice, DevSlice),
    blocks: Vec<NemoChonkBlockWeights>,
}

impl NemoChonkHarness {
    fn open() -> Self {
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
        cfg.moe.moe_intermediate_size = 256;
        cfg.moe.num_experts = 16;
        cfg.moe.num_experts_per_tok = 4;
        cfg.nemochonk = nc;
        let plan = ModelPlan::from_config(&cfg).unwrap();
        assert_eq!(plan.route(), EngineRoute::NemoChonkSpecialized);
        let dims = NemoChonkDims::from_config(&cfg, 256, 16, false);

        let (ws_p, ws_plan, _) = plan_workspace_arena(&dims).unwrap();
        let ws_m = env.mat("ws", ws_p);
        let ws = ws_m.resolve_layout::<NemoChonkWsSlices>(ws_plan).unwrap();
        let (st_p, (gdp_p, dsa_p, _)) = plan_state_arena(&dims).unwrap();
        let st_m = env.mat("st", st_p);
        let gdp = st_m.resolve_vec::<GdpStateSlices>(gdp_p).unwrap();
        let dsa = st_m.resolve_vec::<DsaStateSlices>(dsa_p).unwrap();

        let mut w = env.weights();
        let tail = (w.s(), w.s());
        let blocks = build_blocks(&mut w, &plan, &dims, &gdp, &dsa);
        Self {
            env,
            cfg,
            dims,
            arenas: [w.arena, st_m.into_arena(), ws_m.into_arena()],
            ws,
            tail,
            blocks,
        }
    }
    fn run(&mut self, m: usize, pos: usize) -> Result<(), EngineError> {
        let [weight_arena, _, ws_arena] = &mut self.arenas;
        let mut ctx = NemoChonkDispatchCtx {
            catalog: &self.env.catalog,
            cfg: &self.cfg,
            weight_arena,
            ws_arena,
            ws: &self.ws,
        };
        let mut bk = ResidentNemoChonkBackend(
            &mut self.env.sink,
            self.dims,
            self.cfg.nemochonk.relu2_clamp_scale,
        );
        dispatch_nemochonk_trunk(
            &mut ctx,
            &mut bk,
            &self.blocks,
            Some(self.tail),
            (m, pos),
            None,
            &[],
        )
    }
}

#[test]
fn nemochonk_modes_and_strict_boundaries() {
    let mut h = NemoChonkHarness::open();
    check_run!(
        h.env,
        h.run(1, 0),
        "wide_res_init gdp_step dsa_mqa256_fwd moe_mxfp4_up_relu2",
        "dsa_indexer_scores"
    );
    check_run!(
        h.env,
        h.run(1, 140),
        "dsa_indexer_scores dsa_radix_topk dsa_mqa256_split_reduce",
        ""
    );
    check_run!(
        h.env,
        h.run(16, 0),
        "gdp_step moe_mxfp4_up_relu2_grouped moe_w4a16_down_reduce_stage2",
        "dsa_mqa256_split_reduce"
    );
    assert_strict_boundaries!(h.env, h.arenas[2], h.ws.d_streams, h.run(1, 0), "");
}
