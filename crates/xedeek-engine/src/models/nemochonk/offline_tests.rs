//! Offline [`RecordingComputeSink`] tests for [`super::NemoChonkTarget`].

use std::sync::atomic::{AtomicUsize, Ordering};

use half::bf16;
use xedeek_core::arch::{ChannelMixerSpec, EngineRoute, ModelPlan, TokenMixerSpec};
use xedeek_core::quant::q8::quantize_pack_q8_g128;
use xedeek_core::{
    ModelConfig, ModelFamily, NemoChonkBlock, NemoChonkConfig, NemoChonkFfnKind, NemoChonkMixerKind,
};
use xedeek_l0::{ComputeSink, DeviceArena, KernelCatalog};

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::kv::nvme_cache::NvmeStateCache;
use crate::linear_dispatch::WeightQuant;
use crate::models::offline_harness::*;
use crate::moe::{
    dispatch_grouped_moe_pair, dispatch_moe_dn_m1, dispatch_moe_gu_m1, GroupedHotMeta,
    GroupedMoeDispatch, GroupedMoeIo, HotExpertBiases, M1MoeDispatch, MoeActivation, RouteProbe,
    SplitMoeScratch, SplitRoutedStep,
};
use crate::EngineError;

use super::forward::{dispatch_nemochonk_trunk, NemoChonkDispatchCtx, NemoChonkLayerBackend};
use super::loader::{cold_load_worker_count, pack_bf16_parts_q8_parallel, run_bounded_pipeline};
use super::nvme_prefix::{
    decode_host_prefix_blob, encode_host_prefix_blob, nemochonk_nvme_fingerprint,
    HostPrefixStateRef, NemoChonkPrefixDims, NemoChonkPrefixHeader, NEMOCHONK_PFX_HEADER_BYTES,
};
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

// --- Parallel BF16 -> Q8_0 packer + bounded pipeline offline parity helpers ---

fn synth_bf16_matrix(rows: usize, cols: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
    let n = rows * cols;
    let mut raw = Vec::with_capacity(n * 2);
    let mut f32_ref = Vec::with_capacity(n);
    let mut x = seed.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A;
    for i in 0..n {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let val = if i % 67 == 0 {
            0.0f32
        } else if i % 131 == 0 {
            -0.0f32
        } else {
            let signed = ((x >> 8) as i32 - (1 << 23)) as f32 / (1 << 20) as f32;
            signed * if i % 19 == 0 { 16.0 } else { 0.5 }
        };
        let b = bf16::from_f32(val);
        raw.extend_from_slice(&b.to_le_bytes());
        f32_ref.push(b.to_f32());
    }
    (raw, f32_ref)
}

fn check_bf16_single_parity(rows: usize, cols: usize, seed: u32) {
    let (raw, f32_ref) = synth_bf16_matrix(rows, cols, seed);
    let (ref_qw, ref_sc) = quantize_pack_q8_g128(&f32_ref, rows, cols).unwrap();
    for workers in [1usize, 2, 4, 8] {
        let (qw, sc) =
            pack_bf16_parts_q8_parallel(&[(&raw, rows)], cols, 0, cols, rows, cols, workers)
                .unwrap();
        assert_eq!(qw, ref_qw, "qw mismatch for [{rows}, {cols}] w={workers}");
        assert_eq!(sc, ref_sc, "sc mismatch for [{rows}, {cols}] w={workers}");
    }
}

fn check_bf16_fused_padded_and_split_parity() {
    // 1. 3-way fused with non-16-aligned part boundaries (mirrors GDP w_dbg: 24 + 72 + 16 = 112).
    let (r0, f0) = synth_bf16_matrix(24, 256, 11);
    let (r1, f1) = synth_bf16_matrix(72, 256, 12);
    let (r2, f2) = synth_bf16_matrix(16, 256, 13);
    let mut fused_f32 = Vec::with_capacity(112 * 256);
    fused_f32.extend_from_slice(&f0);
    fused_f32.extend_from_slice(&f1);
    fused_f32.extend_from_slice(&f2);
    let (ref_qw, ref_sc) = quantize_pack_q8_g128(&fused_f32, 112, 256).unwrap();
    for workers in [1usize, 4, 8] {
        let (qw, sc) = pack_bf16_parts_q8_parallel(
            &[(&r0, 24), (&r1, 72), (&r2, 16)],
            256,
            0,
            256,
            112,
            256,
            workers,
        )
        .unwrap();
        assert_eq!((qw, sc), (ref_qw.clone(), ref_sc.clone()));
    }

    // 2. Zero-padded rows (mirrors DSA idx_weights_proj: 4 -> 16 rows).
    let (rp, fp) = synth_bf16_matrix(4, 256, 21);
    let mut row_padded = vec![0.0f32; 16 * 256];
    row_padded[..4 * 256].copy_from_slice(&fp);
    let (ref_qw, ref_sc) = quantize_pack_q8_g128(&row_padded, 16, 256).unwrap();
    let (qw, sc) = pack_bf16_parts_q8_parallel(&[(&rp, 4)], 256, 0, 256, 16, 256, 4).unwrap();
    assert_eq!((qw, sc), (ref_qw, ref_sc));

    // 3. Zero-padded K columns (cols=200 -> pad_k=256).
    let (rk, fk) = synth_bf16_matrix(32, 200, 31);
    let mut k_padded = vec![0.0f32; 32 * 256];
    for row in 0..32 {
        k_padded[row * 256..row * 256 + 200].copy_from_slice(&fk[row * 200..(row + 1) * 200]);
    }
    let (ref_qw, ref_sc) = quantize_pack_q8_g128(&k_padded, 32, 256).unwrap();
    let (qw, sc) = pack_bf16_parts_q8_parallel(&[(&rk, 32)], 200, 0, 200, 32, 256, 4).unwrap();
    assert_eq!((qw, sc), (ref_qw, ref_sc));

    // 4. Column-sliced halves (mirrors mtp_linear.weight: [64, 512] -> two [64, 256] halves).
    let (rm, fm) = synth_bf16_matrix(64, 512, 41);
    let (mut left_f, mut right_f) = (vec![0.0f32; 64 * 256], vec![0.0f32; 64 * 256]);
    for row in 0..64 {
        left_f[row * 256..(row + 1) * 256].copy_from_slice(&fm[row * 512..row * 512 + 256]);
        right_f[row * 256..(row + 1) * 256].copy_from_slice(&fm[row * 512 + 256..(row + 1) * 512]);
    }
    let (ref_lw, ref_ls) = quantize_pack_q8_g128(&left_f, 64, 256).unwrap();
    let (ref_rw, ref_rs) = quantize_pack_q8_g128(&right_f, 64, 256).unwrap();
    let (lw, ls) = pack_bf16_parts_q8_parallel(&[(&rm, 64)], 512, 0, 256, 64, 256, 4).unwrap();
    let (rw, rs) = pack_bf16_parts_q8_parallel(&[(&rm, 64)], 512, 256, 256, 64, 256, 4).unwrap();
    assert_eq!((lw, ls), (ref_lw, ref_ls));
    assert_eq!((rw, rs), (ref_rw, ref_rs));
}

fn check_pipeline_q8_chunked_parity() {
    let specs: [(usize, usize, u32); 5] = [
        (16, 128, 101),
        (64, 256, 102),
        (128, 384, 103),
        (48, 512, 104),
        (96, 128, 105),
    ];
    let inputs: Vec<_> = specs
        .iter()
        .map(|&(r, c, s)| (r, c, synth_bf16_matrix(r, c, s)))
        .collect();
    let expected: Vec<_> = inputs
        .iter()
        .map(|(r, c, (_, f))| quantize_pack_q8_g128(f, *r, *c).unwrap())
        .collect();
    let mut got = Vec::with_capacity(inputs.len());
    run_bounded_pipeline(
        inputs.iter().enumerate(),
        2,
        |(idx, (r, c, (raw, _)))| -> Result<(usize, Vec<u32>, Vec<u16>), EngineError> {
            let (qw, sc) = pack_bf16_parts_q8_parallel(&[(raw, *r)], *c, 0, *c, *r, *c, 4)?;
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
        assert_eq!(idx, i);
        assert_eq!(qw, rqw);
        assert_eq!(sc, rsc);
    }
}

fn check_pipeline_depth_and_errors() {
    let in_flight = AtomicUsize::new(0);
    let max_in_flight = AtomicUsize::new(0);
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
    // Bounded channel(2) + 1 item actively produced before send blocks => <= 4 in flight.
    assert!(max_in_flight.load(Ordering::SeqCst) <= 4);

    let prod_err = run_bounded_pipeline(
        0usize..10,
        2,
        |i| if i == 3 { Err("prod-fail") } else { Ok(i) },
        |_| Ok(()),
    );
    assert_eq!(prod_err, Err("prod-fail"));

    let cons_err = run_bounded_pipeline(0usize..10, 2, Ok::<usize, &'static str>, |v| {
        if v == 2 {
            Err("cons-fail")
        } else {
            Ok(())
        }
    });
    assert_eq!(cons_err, Err("cons-fail"));
}

#[test]
fn bf16_q8_parallel_and_pipeline_match_sequential_reference() {
    assert!(cold_load_worker_count() >= 1);
    check_bf16_single_parity(16, 128, 1);
    check_bf16_single_parity(48, 256, 2);
    check_bf16_single_parity(160, 384, 3);
    check_bf16_fused_padded_and_split_parity();
    check_pipeline_q8_chunked_parity();
    assert!(pack_bf16_parts_q8_parallel(&[(&[0u8; 32], 1)], 16, 0, 16, 15, 128, 2).is_err());
}

#[test]
fn bounded_pipeline_preserves_order_bounds_depth_and_propagates_errors() {
    check_pipeline_depth_and_errors();
}

// --- L2 NVMe multi-session prefix cache roundtrip helpers ---

fn pattern_bytes(len: usize, tag: u8) -> Vec<u8> {
    (0..len)
        .map(|i| tag.wrapping_add((i.wrapping_mul(31) ^ (i >> 7)) as u8))
        .collect()
}

type MtpOwnedBufs = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);

struct SynthPrefixBundle {
    gdp: Vec<u8>,
    trunk_dsa: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>,
    mtp: Option<MtpOwnedBufs>,
}

impl SynthPrefixBundle {
    fn generate(dims: NemoChonkPrefixDims, prefix_len: usize, include_mtp: bool, tag: u8) -> Self {
        let gdp = pattern_bytes(dims.gdp_total_bytes(), tag);
        let (kv_b, ik_b) = (dims.dsa_kv_bytes(prefix_len), dims.dsa_ik_bytes(prefix_len));
        let trunk_dsa = (0..dims.num_dsa)
            .map(|i| {
                let t = tag.wrapping_add((i as u8) * 3 + 1);
                (
                    pattern_bytes(kv_b, t),
                    pattern_bytes(kv_b, t.wrapping_add(1)),
                    pattern_bytes(ik_b, t.wrapping_add(2)),
                )
            })
            .collect();
        let mtp = (dims.has_mtp && include_mtp).then(|| {
            let mlen = dims.mtp_kv_len(prefix_len);
            let (mkv, mik) = (dims.dsa_kv_bytes(mlen), dims.dsa_ik_bytes(mlen));
            (
                pattern_bytes(mkv, tag.wrapping_add(90)),
                pattern_bytes(mkv, tag.wrapping_add(91)),
                pattern_bytes(mik, tag.wrapping_add(92)),
                pattern_bytes(dims.mtp_h_last_bytes(), tag.wrapping_add(93)),
            )
        });
        Self {
            gdp,
            trunk_dsa,
            mtp,
        }
    }

    fn encode(&self, dims: NemoChonkPrefixDims, prefix_len: usize) -> Vec<u8> {
        let dsa_refs: Vec<_> = self
            .trunk_dsa
            .iter()
            .map(|(k, v, ik)| (k.as_slice(), v.as_slice(), ik.as_slice()))
            .collect();
        let mtp_ref = self
            .mtp
            .as_ref()
            .map(|(k, v, ik, h)| (k.as_slice(), v.as_slice(), ik.as_slice(), h.as_slice()));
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
    dims: NemoChonkPrefixDims,
    query: &[i32],
    expected_len: usize,
    require_mtp: bool,
    expected: &SynthPrefixBundle,
) {
    let loaded = cache
        .find_and_load_segments(query, query.len().saturating_sub(1), true, |n_tok| {
            dims.segment_lens(n_tok)
        })
        .expect("expected L2 NVMe hit");
    assert_eq!(loaded.token_count(), expected_len);
    let segs = loaded.segments().expect("segment slices");
    let mut flat = Vec::new();
    for s in &segs {
        flat.extend_from_slice(s);
    }
    let decoded = decode_host_prefix_blob(&flat, dims, expected_len, require_mtp)
        .expect("decode validated prefix blob");
    assert_eq!(decoded.header.prefix_len as usize, expected_len);
    assert_eq!(decoded.gdp_bytes, expected.gdp.as_slice());
    assert_eq!(decoded.trunk_dsa.len(), expected.trunk_dsa.len());
    for (got, exp) in decoded.trunk_dsa.iter().zip(&expected.trunk_dsa) {
        assert_eq!(got.0, exp.0.as_slice());
        assert_eq!(got.1, exp.1.as_slice());
        assert_eq!(got.2, exp.2.as_slice());
    }
    match (&decoded.mtp, &expected.mtp) {
        (Some(got), Some(exp)) => {
            assert_eq!(got.0, exp.0.as_slice());
            assert_eq!(got.1, exp.1.as_slice());
            assert_eq!(got.2, exp.2.as_slice());
            assert_eq!(got.3, exp.3.as_slice());
        }
        (None, None) => {}
        other => panic!("unexpected MTP decode state: {other:?}"),
    }
}

fn check_nvme_prefix_roundtrip_and_rejection() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Full 32 GDP + 8 trunk DSA + 1 MTP DSA + MTP h_last topology with compact per-head widths.
    let dims = NemoChonkPrefixDims {
        num_gdp: 32,
        num_dsa: 8,
        gdp_heads: 1,
        head_dim: 16,
        idx_dim: 8,
        dim: 64,
        has_mtp: true,
    };
    let model_dims = NemoChonkDims {
        dim: 64,
        dense_inter: 128,
        moe_inter: 64,
        latent: 32,
        n_heads: 4,
        head_dim: 16,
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
    };
    let fp = nemochonk_nvme_fingerprint("sha256-model-a", &model_dims);
    let fp_other = nemochonk_nvme_fingerprint("sha256-model-b", &model_dims);

    let sess_a: Vec<i32> = (1000..1032).collect();
    let sess_b: Vec<i32> = (2000..2048).collect();
    let sess_trunk_only: Vec<i32> = (3000..3024).collect();
    let bundle_a = SynthPrefixBundle::generate(dims, sess_a.len(), true, 0x11);
    let bundle_b = SynthPrefixBundle::generate(dims, sess_b.len(), true, 0x55);
    let bundle_trunk = SynthPrefixBundle::generate(dims, sess_trunk_only.len(), false, 0x99);

    let blob_a = bundle_a.encode(dims, sess_a.len());
    let blob_b = bundle_b.encode(dims, sess_b.len());
    let blob_trunk = bundle_trunk.encode(dims, sess_trunk_only.len());
    assert!(blob_b.len() > blob_a.len());

    // Write all 3 sessions to DirectBlockIo L2 NVMe store, flush, and drop (cold restart).
    {
        let cache = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, fp.clone()).unwrap();
        cache.store_bytes(&sess_a, blob_a.clone(), None);
        cache.store_bytes(&sess_b, blob_b, None);
        cache.store_bytes(&sess_trunk_only, blob_trunk, None);
        cache.flush();
    }

    // Reopen fresh NvmeStateCache (cold restart / multi-session switch).
    let reopened = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, fp).unwrap();
    let mut query_a = sess_a.clone();
    query_a.extend(9000..9008);
    let mut query_b = sess_b.clone();
    query_b.extend(9100..9106);
    let mut query_t = sess_trunk_only.clone();
    query_t.extend(9200..9204);

    check_restore_bundle(&reopened, dims, &query_a, sess_a.len(), true, &bundle_a);
    check_restore_bundle(&reopened, dims, &query_b, sess_b.len(), true, &bundle_b);
    check_restore_bundle(
        &reopened,
        dims,
        &query_t,
        sess_trunk_only.len(),
        false,
        &bundle_trunk,
    );
    // Trunk-only checkpoint must be rejected cleanly when spec-MTP requires valid MTP state.
    let loaded_t = reopened
        .find_and_load_segments(&query_t, query_t.len() - 1, true, |n| dims.segment_lens(n))
        .unwrap();
    assert!(NemoChonkPrefixHeader::decode_checked(
        loaded_t.segments().unwrap()[0],
        dims,
        sess_trunk_only.len(),
        true
    )
    .is_none());

    // Mismatched model fingerprint must miss cleanly.
    let wrong_fp = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, fp_other).unwrap();
    assert!(wrong_fp
        .find_and_load_segments(&query_a, query_a.len() - 1, true, |n| dims.segment_lens(n))
        .is_none());

    check_nvme_prefix_corruption_and_95b_scaling(dims, &blob_a, sess_a.len());
}

fn check_nvme_prefix_corruption_and_95b_scaling(
    dims: NemoChonkPrefixDims,
    blob_a: &[u8],
    sess_a_len: usize,
) {
    // Corrupt magic, mismatched dimensions, and truncated payload must fail cleanly.
    let mut bad_magic = blob_a.to_vec();
    bad_magic[0] ^= 0xFF;
    assert!(decode_host_prefix_blob(&bad_magic, dims, sess_a_len, true).is_none());
    let wrong_dims = NemoChonkPrefixDims {
        dim: dims.dim + 16,
        ..dims
    };
    assert!(decode_host_prefix_blob(blob_a, wrong_dims, sess_a_len, true).is_none());
    assert!(decode_host_prefix_blob(&blob_a[..blob_a.len() - 1], dims, sess_a_len, true).is_none());

    // Verify 95B production layout scales strictly linearly with prefix_len (not max_ctx).
    let prod = NemoChonkPrefixDims {
        num_gdp: 32,
        num_dsa: 8,
        gdp_heads: 24,
        head_dim: 256,
        idx_dim: 128,
        dim: 3072,
        has_mtp: true,
    };
    let s100: usize = prod.segment_lens(100).unwrap().iter().sum();
    let s200: usize = prod.segment_lens(200).unwrap().iter().sum();
    let per_tok_9_dsa = 9 * (2 * 256 * 2 + 128 * 2);
    assert_eq!(s200 - s100, 100 * per_tok_9_dsa);
    assert_eq!(
        prod.segment_lens(100).unwrap()[0],
        NEMOCHONK_PFX_HEADER_BYTES
    );
}

#[test]
fn nvme_prefix_roundtrip_cold_restart_and_fingerprint_rejection() {
    check_nvme_prefix_roundtrip_and_rejection();
}
