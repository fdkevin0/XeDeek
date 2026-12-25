//! Offline [`RecordingComputeSink`] tests for all three Tier-1 [`super::PagedCausalTarget`]
//! architectures (`Qwen3Dense`, `Qwen38Dense`, `HybridMoe`) exercising the exact production
//! [`super::forward::dispatch_paged_layers`] path against real `.ze_info` schemas when
//! `xedeek_acm_g10.zebin_pack` is available (or `KernelCatalog::mock_all()` in CI).

use xedeek_core::arch::{ChannelMixerSpec, ModelPlan, TokenMixerSpec};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{AttnGateType, ModelConfig, ModelFamily};
use xedeek_l0::{
    resolve_kernels_path, resolve_pack_path, ArenaAlloc, ComputeSink, DeviceArena,
    GdnReplayLayerPtrs, GdnRestoreReplay36lParams, KernelCatalog, RecordingComputeSink,
};

use crate::arena_upload::{ArenaLayout, ArenaPlanner};
use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
use crate::kv::paged::{KvPageLayout, PagedKvLayer, PagedKvView};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::models::causal::open_offline_catalog_and_sink;
use crate::models::loader::{DenseMlpWeights, QkvWeight};
use crate::moe::{
    dispatch_resident_moe_step, HotExpertBiases, HotExpertSlices, MoeExecConfig, MoeExecMode,
    MoeMetaTarget, MoePass, ResidentMoeBufs, RoutedStep, DEV_HOT_META_SIZE_BYTES,
    SIZEOF_PREFILL_MOE_META,
};
use crate::EngineError;

use super::forward::dispatch_paged_layers;
use super::gdn::{dispatch_replay_gdn_slot0, dispatch_snapshot_gdn_slot0};
use super::types::{
    gdn_slot_state_bytes, paged_causal_ws_spec, paged_moe_scratch, plan_to_paged_config,
    GdnLayerWeights, PagedCausalWsSlices, PagedChannelMixer, PagedDispatchCtx, PagedExecMode,
    PagedLayerBackend, PagedLayerWeights, PagedPlanMeta, PagedTokenMixer, PagedWsFlags,
};

const MAX_CTX: usize = 256;
const MAX_M: usize = 16;

struct ResidentMoeState {
    cfg: MoeExecConfig,
    d_slot_table: u64,
    d_batch_meta: u64,
    d_prefill_meta: u64,
}

struct ResidentSinkBackend<'a, S: ComputeSink + ?Sized> {
    sink: &'a mut S,
    moe: Option<&'a ResidentMoeState>,
}

impl<S: ComputeSink + ?Sized> PagedLayerBackend for ResidentSinkBackend<'_, S> {
    type Sink = S;

    fn compute_sink(&mut self) -> Result<&mut S, EngineError> {
        Ok(self.sink)
    }

    fn exec_moe_layer(
        &mut self,
        ctx: &mut PagedDispatchCtx<'_>,
        step: &RoutedStep<'_>,
    ) -> Result<(), EngineError> {
        let moe = self
            .moe
            .ok_or_else(|| EngineError::Runtime("missing ResidentMoeState".into()))?;
        let bufs = ResidentMoeBufs {
            d_slot_row: moe.d_slot_table + (step.moe_idx * moe.cfg.num_experts * 2) as u64,
            d_batch_meta: Some(moe.d_batch_meta),
            prefill_target: MoeMetaTarget::flat_prefill(moe.d_prefill_meta),
            biases: HotExpertBiases::default(),
        };
        let dispatched = dispatch_resident_moe_step(ctx.catalog, self.sink, &moe.cfg, step, bufs)?;
        if !dispatched {
            return Err(EngineError::Runtime(
                "resident MoE step unexpectedly fell back to host CSR".into(),
            ));
        }
        Ok(())
    }
}

struct SyntheticLinearPlan {
    quant: WeightQuant,
    w: ArenaAlloc,
    s: ArenaAlloc,
    out_features: i32,
    in_features: i32,
}

impl SyntheticLinearPlan {
    fn reserve(arena: &mut DeviceArena, quant: WeightQuant, out_f: usize, in_f: usize) -> Self {
        let w = arena.reserve(quant.qweight_bytes(out_f, in_f)).unwrap();
        let s = arena.reserve(quant.scale_bytes(out_f, in_f)).unwrap();
        Self {
            quant,
            w,
            s,
            out_features: out_f as i32,
            in_features: in_f as i32,
        }
    }

    fn resolve(&self, arena: &DeviceArena) -> LinearWeight {
        LinearWeight {
            quant: self.quant,
            w: DevSlice::from_alloc(arena, self.w).unwrap(),
            s: DevSlice::from_alloc(arena, self.s).unwrap(),
            global_scale: 1.0,
            out_features: self.out_features,
            in_features: self.in_features,
        }
    }
}

enum SyntheticTokenPlan {
    Gqa128 {
        kv_layer_idx: usize,
        qkv: SyntheticLinearPlan,
        q_norm: Option<ArenaAlloc>,
        k_norm: Option<ArenaAlloc>,
        o_proj: SyntheticLinearPlan,
    },
    Gqa256Gated {
        kv_layer_idx: usize,
        qkv: SyntheticLinearPlan,
        gate: Option<SyntheticLinearPlan>,
        q_norm: Option<ArenaAlloc>,
        k_norm: Option<ArenaAlloc>,
        o_proj: SyntheticLinearPlan,
        gate_type: AttnGateType,
    },
    Gdn {
        gdn_layer_idx: usize,
        qkv_z_w: ArenaAlloc,
        qkv_z_s: ArenaAlloc,
        qkv_w_bytes: usize,
        qkv_s_bytes: usize,
        qkv_dim: i32,
        v_dim: i32,
        hidden: i32,
        a_w: ArenaAlloc,
        b_w: ArenaAlloc,
        conv_w: ArenaAlloc,
        a_log: ArenaAlloc,
        dt_bias: ArenaAlloc,
        norm_w: ArenaAlloc,
        out: SyntheticLinearPlan,
        gate_type: AttnGateType,
    },
}

enum SyntheticChannelPlan {
    Dense {
        gate_up_w: ArenaAlloc,
        gate_up_s: ArenaAlloc,
        down: SyntheticLinearPlan,
        inter: i32,
    },
    HybridMoe {
        moe_layer_idx: usize,
        router_w: ArenaAlloc,
        gu_qw: ArenaAlloc,
        gu_sc: ArenaAlloc,
        dn_qw: ArenaAlloc,
        dn_sc: ArenaAlloc,
    },
}

struct SyntheticLayerPlan {
    attn_norm: ArenaAlloc,
    token: SyntheticTokenPlan,
    mlp_norm: ArenaAlloc,
    channel: SyntheticChannelPlan,
}

struct SyntheticPagedHarness {
    cfg: ModelConfig,
    meta: PagedPlanMeta,
    weight_arena: DeviceArena,
    ws_arena: DeviceArena,
    ws: PagedCausalWsSlices,
    _kv_arena: DeviceArena,
    kv_layers: Vec<PagedKvLayer>,
    page_table_addrs: Vec<u64>,
    kv_is_q4: bool,
    rope_addrs: (u64, u64),
    gdn_conv_addrs: Vec<u64>,
    gdn_rec_addrs: Vec<u64>,
    layers: Vec<PagedLayerWeights>,
    moe: Option<ResidentMoeState>,
}

impl SyntheticPagedHarness {
    fn build(
        raw_cfg: &ModelConfig,
        max_slots: usize,
        kv_quant: KvQuantMode,
        sink: &mut RecordingComputeSink,
    ) -> Self {
        let plan = ModelPlan::from_config(raw_cfg).expect("ModelPlan::from_config");
        let (cfg, meta) = plan_to_paged_config(&plan).expect("plan_to_paged_config");
        let (ws_arena, ws) = Self::build_ws(&cfg, &meta, sink);
        let (weight_arena, layers) = Self::build_weights(&plan, &cfg, sink);
        let (kv_arena, kv_layers, page_table_addrs) =
            Self::build_kv(&cfg, &meta, max_slots, kv_quant, sink);
        let rot_dim = if cfg.partial_rotary_dim > 0 {
            cfg.partial_rotary_dim as usize
        } else {
            cfg.head_dim as usize
        };
        let rope_bytes = (MAX_CTX * (rot_dim / 2) * 4) as u64;
        let rope_addrs = (
            sink.alloc("rope_cos", rope_bytes).unwrap(),
            sink.alloc("rope_sin", rope_bytes).unwrap(),
        );
        let (gdn_conv_addrs, gdn_rec_addrs) = Self::build_gdn_states(&cfg, &meta, max_slots, sink);
        let moe = Self::build_moe(&cfg, &meta, sink);
        Self {
            cfg,
            meta,
            weight_arena,
            ws_arena,
            ws,
            _kv_arena: kv_arena,
            kv_layers,
            page_table_addrs,
            kv_is_q4: matches!(kv_quant, KvQuantMode::Q4_0),
            rope_addrs,
            gdn_conv_addrs,
            gdn_rec_addrs,
            layers,
            moe,
        }
    }

    fn build_ws(
        cfg: &ModelConfig,
        meta: &PagedPlanMeta,
        sink: &mut RecordingComputeSink,
    ) -> (DeviceArena, PagedCausalWsSlices) {
        let mut ws_planner = ArenaPlanner::default_arena();
        let ws_spec = paged_causal_ws_spec(cfg, meta, MAX_M, PagedWsFlags::default());
        let ws_plan = PagedCausalWsSlices::plan(&mut ws_planner, ws_spec).unwrap();
        let ws_base = sink
            .alloc("ws_arena", ws_planner.total_reserved_bytes() as u64)
            .unwrap();
        let ws_mat = ws_planner.materialize_synthetic(ws_base).unwrap();
        let ws = ws_mat
            .resolve_layout::<PagedCausalWsSlices>(ws_plan)
            .unwrap();
        (ws_mat.into_arena(), ws)
    }

    fn build_weights(
        plan: &ModelPlan,
        cfg: &ModelConfig,
        sink: &mut RecordingComputeSink,
    ) -> (DeviceArena, Vec<PagedLayerWeights>) {
        let mut weight_arena = DeviceArena::new();
        let mut layer_plans = Vec::with_capacity(plan.layers.len());
        let (mut kv_idx, mut gdn_idx, mut moe_idx) = (0usize, 0usize, 0usize);
        for lp in &plan.layers {
            let h = cfg.hidden_size as usize;
            let attn_norm = weight_arena.reserve(h * 4).unwrap();
            let token = Self::reserve_token(
                &mut weight_arena,
                cfg,
                &lp.token_mixer,
                &mut kv_idx,
                &mut gdn_idx,
            );
            let mlp_norm = weight_arena.reserve(h * 4).unwrap();
            let channel =
                Self::reserve_channel(&mut weight_arena, h, &lp.channel_mixer, &mut moe_idx);
            layer_plans.push(SyntheticLayerPlan {
                attn_norm,
                token,
                mlp_norm,
                channel,
            });
        }
        let w_base = sink
            .alloc("weight_arena", weight_arena.total_reserved_bytes() as u64)
            .unwrap();
        weight_arena.materialize_synthetic(w_base).unwrap();
        let layers = layer_plans
            .into_iter()
            .map(|lp| PagedLayerWeights {
                attn_norm: DevSlice::from_alloc(&weight_arena, lp.attn_norm).unwrap(),
                token: Self::resolve_token(&weight_arena, lp.token),
                mlp_norm: DevSlice::from_alloc(&weight_arena, lp.mlp_norm).unwrap(),
                channel: Self::resolve_channel(&weight_arena, lp.channel),
            })
            .collect();
        (weight_arena, layers)
    }

    fn reserve_token(
        arena: &mut DeviceArena,
        cfg: &ModelConfig,
        tm: &TokenMixerSpec,
        kv_idx: &mut usize,
        gdn_idx: &mut usize,
    ) -> SyntheticTokenPlan {
        let (h, q_dim, qkv_dim, hd) = (
            cfg.hidden_size as usize,
            cfg.q_dim() as usize,
            cfg.qkv_dim() as usize,
            cfg.head_dim as usize,
        );
        let q = WeightQuant::W4A16G128;
        match *tm {
            TokenMixerSpec::Gqa {
                head_dim: 128,
                qk_norm,
                ..
            } => {
                let cur = *kv_idx;
                *kv_idx += 1;
                SyntheticTokenPlan::Gqa128 {
                    kv_layer_idx: cur,
                    qkv: SyntheticLinearPlan::reserve(arena, q, qkv_dim, h),
                    q_norm: qk_norm.then(|| arena.reserve(hd * 4).unwrap()),
                    k_norm: qk_norm.then(|| arena.reserve(hd * 4).unwrap()),
                    o_proj: SyntheticLinearPlan::reserve(arena, q, h, q_dim),
                }
            }
            TokenMixerSpec::Gqa {
                head_dim: 256,
                qk_norm,
                interleaved_q_gate,
                output_gate,
                ..
            } => {
                let cur = *kv_idx;
                *kv_idx += 1;
                SyntheticTokenPlan::Gqa256Gated {
                    kv_layer_idx: cur,
                    qkv: SyntheticLinearPlan::reserve(arena, q, qkv_dim, h),
                    gate: interleaved_q_gate
                        .then(|| SyntheticLinearPlan::reserve(arena, q, q_dim, h)),
                    q_norm: qk_norm.then(|| arena.reserve(hd * 4).unwrap()),
                    k_norm: qk_norm.then(|| arena.reserve(hd * 4).unwrap()),
                    o_proj: SyntheticLinearPlan::reserve(arena, q, h, q_dim),
                    gate_type: output_gate,
                }
            }
            TokenMixerSpec::Gdn { gate_type, .. } => {
                let cur = *gdn_idx;
                *gdn_idx += 1;
                let (gq, gv, gvh, ghd, gck) = (
                    cfg.gdn_qkv_dim() as usize,
                    cfg.gdn_v_dim() as usize,
                    cfg.gdn_num_v_heads as usize,
                    cfg.gdn_head_dim as usize,
                    cfg.gdn_conv_k as usize,
                );
                let qkv_wb = q.qweight_bytes(gq, h);
                let qkv_sb = q.scale_bytes(gq, h);
                SyntheticTokenPlan::Gdn {
                    gdn_layer_idx: cur,
                    qkv_z_w: arena.reserve(qkv_wb + q.qweight_bytes(gv, h)).unwrap(),
                    qkv_z_s: arena.reserve(qkv_sb + q.scale_bytes(gv, h)).unwrap(),
                    qkv_w_bytes: qkv_wb,
                    qkv_s_bytes: qkv_sb,
                    qkv_dim: gq as i32,
                    v_dim: gv as i32,
                    hidden: h as i32,
                    a_w: arena.reserve(gvh * h * 2).unwrap(),
                    b_w: arena.reserve(gvh * h * 2).unwrap(),
                    conv_w: arena.reserve(gck * gq * 4).unwrap(),
                    a_log: arena.reserve(gvh * 4).unwrap(),
                    dt_bias: arena.reserve(gvh * 4).unwrap(),
                    norm_w: arena.reserve(ghd * 4).unwrap(),
                    out: SyntheticLinearPlan::reserve(arena, q, h, gv),
                    gate_type,
                }
            }
            ref other => panic!("unexpected token mixer {other:?}"),
        }
    }

    fn reserve_channel(
        arena: &mut DeviceArena,
        h: usize,
        cm: &ChannelMixerSpec,
        moe_idx: &mut usize,
    ) -> SyntheticChannelPlan {
        let q = WeightQuant::W4A16G128;
        match *cm {
            ChannelMixerSpec::DenseMlp {
                intermediate_size, ..
            } => {
                let inter = intermediate_size as usize;
                SyntheticChannelPlan::Dense {
                    gate_up_w: arena.reserve(q.qweight_bytes(2 * inter, h)).unwrap(),
                    gate_up_s: arena.reserve(q.scale_bytes(2 * inter, h)).unwrap(),
                    down: SyntheticLinearPlan::reserve(arena, q, h, inter),
                    inter: intermediate_size as i32,
                }
            }
            ChannelMixerSpec::SparseMoe {
                num_experts,
                moe_intermediate_size,
                ..
            } => {
                let cur = *moe_idx;
                *moe_idx += 1;
                let ne = num_experts as usize;
                let lens = ExpertByteLens::compute(
                    ExpertQuant::W4A16G128,
                    ExpertQuant::W4A16G128,
                    h,
                    moe_intermediate_size as usize,
                );
                SyntheticChannelPlan::HybridMoe {
                    moe_layer_idx: cur,
                    router_w: arena.reserve(ne * h * 2).unwrap(),
                    gu_qw: arena.reserve(ne * lens.gu_qw).unwrap(),
                    gu_sc: arena.reserve(ne * lens.gu_sc).unwrap(),
                    dn_qw: arena.reserve(ne * lens.dn_qw).unwrap(),
                    dn_sc: arena.reserve(ne * lens.dn_sc).unwrap(),
                }
            }
        }
    }

    fn build_kv(
        cfg: &ModelConfig,
        meta: &PagedPlanMeta,
        max_slots: usize,
        kv_quant: KvQuantMode,
        sink: &mut RecordingComputeSink,
    ) -> (DeviceArena, Vec<PagedKvLayer>, Vec<u64>) {
        let kv_layout =
            KvPageLayout::plan_with_layers(cfg, meta.num_kv_layers, MAX_CTX, kv_quant).unwrap();
        let mut kv_arena = DeviceArena::new();
        let mut kv_allocs = Vec::with_capacity(meta.num_kv_layers);
        for _ in 0..meta.num_kv_layers {
            let dl = kv_layout.data_bytes_per_layer;
            let sl = kv_layout.scale_elems_per_layer * 2;
            kv_allocs.push([
                kv_arena.reserve(dl).unwrap(),
                kv_arena.reserve(sl).unwrap(),
                kv_arena.reserve(dl).unwrap(),
                kv_arena.reserve(sl).unwrap(),
            ]);
        }
        let kv_base = sink
            .alloc("kv_arena", kv_arena.total_reserved_bytes() as u64)
            .unwrap();
        kv_arena.materialize_synthetic(kv_base).unwrap();
        let kv_layers = kv_allocs
            .into_iter()
            .map(|[kp, ks, vp, vs]| {
                PagedKvLayer::from_slices([
                    DevSlice::from_alloc(&kv_arena, kp).unwrap(),
                    DevSlice::from_alloc(&kv_arena, ks).unwrap(),
                    DevSlice::from_alloc(&kv_arena, vp).unwrap(),
                    DevSlice::from_alloc(&kv_arena, vs).unwrap(),
                ])
            })
            .collect();
        let pt_addrs = (0..max_slots)
            .map(|slot| {
                sink.alloc(
                    format!("kv_pt_slot_{slot}"),
                    kv_layout.page_table_bytes.max(64) as u64,
                )
                .unwrap()
            })
            .collect();
        (kv_arena, kv_layers, pt_addrs)
    }

    fn build_gdn_states(
        cfg: &ModelConfig,
        meta: &PagedPlanMeta,
        max_slots: usize,
        sink: &mut RecordingComputeSink,
    ) -> (Vec<u64>, Vec<u64>) {
        if meta.num_gdn_layers == 0 {
            return (Vec::new(), Vec::new());
        }
        let (conv_b, rec_b) = gdn_slot_state_bytes(
            meta.num_gdn_layers,
            cfg.gdn_qkv_dim() as usize,
            cfg.gdn_num_v_heads as usize,
            cfg.gdn_head_dim as usize,
        );
        let conv = (0..max_slots)
            .map(|s| {
                sink.alloc(format!("gdn_conv_slot_{s}"), conv_b as u64)
                    .unwrap()
            })
            .collect();
        let rec = (0..max_slots)
            .map(|s| {
                sink.alloc(format!("gdn_rec_slot_{s}"), rec_b as u64)
                    .unwrap()
            })
            .collect();
        (conv, rec)
    }

    fn build_moe(
        cfg: &ModelConfig,
        meta: &PagedPlanMeta,
        sink: &mut RecordingComputeSink,
    ) -> Option<ResidentMoeState> {
        (meta.num_moe_layers > 0).then(|| {
            let mut moe_cfg = MoeExecConfig::from_model_cfg(
                cfg,
                cfg.num_experts as usize,
                (ExpertQuant::W4A16G128, ExpertQuant::W4A16G128),
                MAX_M,
                false,
            );
            moe_cfg.num_moe_layers = meta.num_moe_layers;
            moe_cfg.mode = MoeExecMode::Standard {
                use_dynamic_keff: true,
                enable_verify_batch: true,
            };
            let st_bytes = (meta.num_moe_layers * cfg.num_experts as usize * 2).max(64) as u64;
            ResidentMoeState {
                cfg: moe_cfg,
                d_slot_table: sink.alloc("moe_slot_table", st_bytes).unwrap(),
                d_batch_meta: sink
                    .alloc("moe_batch_meta", DEV_HOT_META_SIZE_BYTES as u64)
                    .unwrap(),
                d_prefill_meta: sink
                    .alloc("moe_prefill_meta", SIZEOF_PREFILL_MOE_META as u64)
                    .unwrap(),
            }
        })
    }

    fn resolve_token(arena: &DeviceArena, token: SyntheticTokenPlan) -> PagedTokenMixer {
        let opt = |a: Option<ArenaAlloc>| {
            a.map_or(DevSlice::null(), |x| {
                DevSlice::from_alloc(arena, x).unwrap()
            })
        };
        let qkv_from = |p: SyntheticLinearPlan| {
            let lw = p.resolve(arena);
            QkvWeight {
                quant: lw.quant,
                w: lw.w,
                s: lw.s,
                bias: DevSlice::null(),
                gs: [1.0; 3],
            }
        };
        match token {
            SyntheticTokenPlan::Gqa128 {
                kv_layer_idx,
                qkv,
                q_norm,
                k_norm,
                o_proj,
            } => PagedTokenMixer::Gqa128 {
                kv_layer_idx,
                qkv: qkv_from(qkv),
                q_norm: opt(q_norm),
                k_norm: opt(k_norm),
                o_proj: o_proj.resolve(arena),
            },
            SyntheticTokenPlan::Gqa256Gated {
                kv_layer_idx,
                qkv,
                gate,
                q_norm,
                k_norm,
                o_proj,
                gate_type,
            } => PagedTokenMixer::Gqa256Gated {
                kv_layer_idx,
                qkv: qkv_from(qkv),
                gate: gate.map(|g| g.resolve(arena)),
                q_norm: opt(q_norm),
                k_norm: opt(k_norm),
                o_proj: o_proj.resolve(arena),
                gate_type,
            },
            SyntheticTokenPlan::Gdn {
                gdn_layer_idx,
                qkv_z_w,
                qkv_z_s,
                qkv_w_bytes,
                qkv_s_bytes,
                qkv_dim,
                v_dim,
                hidden,
                a_w,
                b_w,
                conv_w,
                a_log,
                dt_bias,
                norm_w,
                out,
                gate_type,
            } => {
                let w = DevSlice::from_alloc(arena, qkv_z_w).unwrap();
                let s = DevSlice::from_alloc(arena, qkv_z_s).unwrap();
                PagedTokenMixer::Gdn(GdnLayerWeights {
                    gdn_layer_idx,
                    qkv: LinearWeight {
                        quant: WeightQuant::W4A16G128,
                        w,
                        s,
                        global_scale: 1.0,
                        out_features: qkv_dim,
                        in_features: hidden,
                    },
                    z: LinearWeight {
                        quant: WeightQuant::W4A16G128,
                        w: w.offset_bytes(qkv_w_bytes),
                        s: s.offset_bytes(qkv_s_bytes),
                        global_scale: 1.0,
                        out_features: v_dim,
                        in_features: hidden,
                    },
                    a_w: DevSlice::from_alloc(arena, a_w).unwrap(),
                    b_w: DevSlice::from_alloc(arena, b_w).unwrap(),
                    conv_w: DevSlice::from_alloc(arena, conv_w).unwrap(),
                    a_log: DevSlice::from_alloc(arena, a_log).unwrap(),
                    dt_bias: DevSlice::from_alloc(arena, dt_bias).unwrap(),
                    norm_w: DevSlice::from_alloc(arena, norm_w).unwrap(),
                    out: out.resolve(arena),
                    gate_type,
                })
            }
        }
    }

    fn resolve_channel(arena: &DeviceArena, channel: SyntheticChannelPlan) -> PagedChannelMixer {
        match channel {
            SyntheticChannelPlan::Dense {
                gate_up_w,
                gate_up_s,
                down,
                inter,
            } => PagedChannelMixer::Dense {
                mlp: DenseMlpWeights {
                    gate_up_quant: WeightQuant::W4A16G128,
                    gate_up_w: DevSlice::from_alloc(arena, gate_up_w).unwrap(),
                    gate_up_s: DevSlice::from_alloc(arena, gate_up_s).unwrap(),
                    gate_up_gs: DevSlice::null(),
                    down: down.resolve(arena),
                },
                inter,
            },
            SyntheticChannelPlan::HybridMoe {
                moe_layer_idx,
                router_w,
                gu_qw,
                gu_sc,
                dn_qw,
                dn_sc,
            } => PagedChannelMixer::HybridMoe {
                moe_layer_idx,
                router_w: DevSlice::from_alloc(arena, router_w).unwrap(),
                router_bias: DevSlice::null(),
                hot_experts: HotExpertSlices {
                    gu_qw: DevSlice::from_alloc(arena, gu_qw).unwrap(),
                    gu_sc: DevSlice::from_alloc(arena, gu_sc).unwrap(),
                    gu_gs: DevSlice::null(),
                    dn_qw: DevSlice::from_alloc(arena, dn_qw).unwrap(),
                    dn_sc: DevSlice::from_alloc(arena, dn_sc).unwrap(),
                    dn_gs: DevSlice::null(),
                },
            },
        }
    }

    fn run(
        &mut self,
        catalog: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        m: usize,
        mode: PagedExecMode<'_>,
        pass: MoePass,
    ) -> Result<(), EngineError> {
        let mut ctx = PagedDispatchCtx {
            catalog,
            cfg: &self.cfg,
            weight_arena: &mut self.weight_arena,
            ws_arena: &mut self.ws_arena,
            ws: &self.ws,
            nvfp4_seq: None,
            rope_addrs: self.rope_addrs,
            kv: PagedKvView::from_parts(&self.kv_layers, &self.page_table_addrs, self.kv_is_q4),
            gdn_conv_addrs: &self.gdn_conv_addrs,
            gdn_rec_addrs: &self.gdn_rec_addrs,
            spec_rollback: None,
            moe_sc: paged_moe_scratch(&self.ws),
            moe_top_p: 1.0,
            moe_min_k: self.cfg.num_experts_per_tok as i32,
        };
        let mut backend = ResidentSinkBackend {
            sink,
            moe: self.moe.as_ref(),
        };
        dispatch_paged_layers(&self.layers, &mut ctx, &mut backend, m, mode, pass)
    }
}

fn qwen3_dense_cfg() -> ModelConfig {
    ModelConfig {
        family: ModelFamily::Qwen3Dense,
        num_hidden_layers: 2,
        hidden_size: 512,
        intermediate_size: 1024,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 128,
        has_qk_norm: true,
        vocab_size: 1024,
        active_lm_head_vocab: 1024,
        max_position_embeddings: MAX_CTX as u32,
        ..ModelConfig::default()
    }
}

fn qwen38_dense_cfg() -> ModelConfig {
    ModelConfig {
        family: ModelFamily::Qwen38Dense,
        num_hidden_layers: 2,
        full_attn_stride: 2,
        hidden_size: 512,
        intermediate_size: 1024,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 256,
        partial_rotary_dim: 64,
        has_qk_norm: true,
        attn_gate_type: AttnGateType::Swish,
        gdn_num_k_heads: 4,
        gdn_num_v_heads: 8,
        gdn_head_dim: 128,
        gdn_conv_k: 4,
        gdn_gate_type: AttnGateType::Swish,
        vocab_size: 1024,
        active_lm_head_vocab: 1024,
        max_position_embeddings: MAX_CTX as u32,
        ..ModelConfig::default()
    }
}

fn hybrid_moe_cfg() -> ModelConfig {
    ModelConfig {
        family: ModelFamily::HybridMoe,
        num_hidden_layers: 2,
        hidden_size: 512,
        intermediate_size: 512,
        moe_intermediate_size: 256,
        num_experts: 16,
        num_experts_per_tok: 4,
        norm_topk_prob: true,
        route_scale: 1.0,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 128,
        has_qk_norm: true,
        vocab_size: 1024,
        active_lm_head_vocab: 1024,
        max_position_embeddings: MAX_CTX as u32,
        ..ModelConfig::default()
    }
}

#[test]
fn qwen3_dense_m1_decode_dispatches_expected_kernels_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&qwen3_dense_cfg(), 1, KvQuantMode::Q8_0, &mut sink);
    assert_eq!(
        (h.cfg.family, h.meta.num_kv_layers),
        (ModelFamily::Qwen3Dense, 2)
    );

    h.run(
        &cat,
        &mut sink,
        1,
        PagedExecMode::Single {
            slot: 0,
            pos_start: 12,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Decode,
    )
    .unwrap();

    // 2 layers * (rmsnorm + qkv + qknorm_rope_kvwrite + flash_decode + o_proj + rmsnorm + gu_silu + down)
    assert_eq!(sink.launch_count(), 16);
    assert_eq!(sink.launches_matching("rmsnorm").len(), 4);
    assert_eq!(sink.launches_matching("qknorm_rope_kvwrite").len(), 2);
    assert_eq!(sink.launches_matching("gqa_flash_decoding").len(), 2);
    assert_eq!(sink.launches_matching("xmx_prefill_forward_impl").len(), 0);
    assert_eq!(sink.launches_matching("fused_gate_up_silu").len(), 2);
}

#[test]
fn qwen3_dense_m4_verify_dispatches_expected_kernels_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&qwen3_dense_cfg(), 1, KvQuantMode::Q4_0, &mut sink);

    h.run(
        &cat,
        &mut sink,
        4,
        PagedExecMode::Single {
            slot: 0,
            pos_start: 12,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Verify,
    )
    .unwrap();

    assert_eq!(sink.launch_count(), 16);
    assert_eq!(sink.launches_matching("qknorm_rope_kvwrite").len(), 2);
    assert_eq!(sink.launches_matching("gqa_flash_decoding").len(), 2);
    assert_eq!(sink.launches_matching("fused_gate_up_silu_verify").len(), 2);
}

#[test]
fn qwen3_dense_m16_prefill_dispatches_xmx_prefill_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&qwen3_dense_cfg(), 1, KvQuantMode::Q8_0, &mut sink);

    h.run(
        &cat,
        &mut sink,
        16,
        PagedExecMode::Single {
            slot: 0,
            pos_start: 0,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Prefill,
    )
    .unwrap();

    assert_eq!(sink.launch_count(), 16);
    assert_eq!(sink.launches_matching("qknorm_rope_kvwrite").len(), 2);
    assert_eq!(sink.launches_matching("xmx_prefill_forward_impl").len(), 2);
    assert_eq!(sink.launches_matching("gqa_flash_decoding").len(), 0);
    assert_eq!(sink.launches_matching("fused_gate_up_silu").len(), 2);
}

#[test]
fn qwen3_dense_b2_multi_slot_batch_decode_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&qwen3_dense_cfg(), 2, KvQuantMode::Q8_0, &mut sink);

    h.run(
        &cat,
        &mut sink,
        2,
        PagedExecMode::Multi {
            slots: &[0, 1],
            positions: &[8, 24],
        },
        MoePass::Decode,
    )
    .unwrap();

    // 2 layers * (rmsnorm + qkv + 2*(kvwrite + flash_decode) + o_proj + rmsnorm + gu_silu + down) = 20
    assert_eq!(sink.launch_count(), 20);
    assert_eq!(sink.launches_matching("qknorm_rope_kvwrite").len(), 4);
    assert_eq!(sink.launches_matching("gqa_flash_decoding").len(), 4);
}

#[test]
fn qwen38_dense_m1_decode_dispatches_gdn_and_gqa256_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&qwen38_dense_cfg(), 1, KvQuantMode::Q8_0, &mut sink);
    assert_eq!(
        (h.cfg.family, h.meta.num_gdn_layers, h.meta.num_kv_layers),
        (ModelFamily::Qwen38Dense, 1, 1)
    );

    h.run(
        &cat,
        &mut sink,
        1,
        PagedExecMode::Single {
            slot: 0,
            pos_start: 10,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Decode,
    )
    .unwrap();

    // Layer 0 (GDN): rmsnorm + split_qkv_z + ab_proj + conv1d_silu + recurrent + out + rmsnorm + gu_silu + down (9)
    // Layer 1 (GQA256 gated): rmsnorm + qkv + gate + prope_kvwrite + decode_256 + o_proj + rmsnorm + gu_silu + down (9)
    assert_eq!(sink.launch_count(), 18);
    assert_eq!(sink.launches_matching("gdn_ab_proj").len(), 1);
    assert_eq!(sink.launches_matching("gdn_conv1d_silu").len(), 1);
    assert_eq!(sink.launches_matching("gdn_recurrent").len(), 1);
    assert_eq!(sink.launches_matching("gdn_chunked").len(), 0);
    assert_eq!(sink.launches_matching("qknorm_prope_kvwrite").len(), 1);
    assert_eq!(sink.launches_matching("gqa_decode_256").len(), 1);
    assert_eq!(sink.launches_matching("gqa_prefill_256").len(), 0);
    assert_eq!(sink.launches_matching("fused_gate_up_silu").len(), 2);
}

#[test]
fn qwen38_dense_m4_verify_dispatches_gdn_chunked_and_gqa256_decode_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&qwen38_dense_cfg(), 1, KvQuantMode::Q8_0, &mut sink);

    h.run(
        &cat,
        &mut sink,
        4,
        PagedExecMode::Single {
            slot: 0,
            pos_start: 10,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Verify,
    )
    .unwrap();

    // Layer 0 (GDN m=4): rmsnorm + split_qkv_z + ab_proj + conv1d + 2-stage chunked_prefill + out + rmsnorm + gu_silu + down (10)
    // Layer 1 (GQA256 m=4): rmsnorm + qkv + gate + prope_kvwrite + decode_256 + o_proj + rmsnorm + gu_silu + down (9)
    assert_eq!(sink.launch_count(), 19);
    assert_eq!(sink.launches_matching("gdn_conv1d_silu").len(), 1);
    assert_eq!(sink.launches_matching("gdn_chunked_prefill").len(), 2);
    assert_eq!(sink.launches_matching("gdn_recurrent").len(), 0);
    assert_eq!(sink.launches_matching("qknorm_prope_kvwrite").len(), 1);
    assert_eq!(sink.launches_matching("gqa_decode_256").len(), 1);
    assert_eq!(sink.launches_matching("gqa_prefill_256").len(), 0);
}

#[test]
fn qwen38_dense_m16_prefill_dispatches_gdn_chunked_and_gqa256_prefill_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&qwen38_dense_cfg(), 1, KvQuantMode::Q8_0, &mut sink);

    h.run(
        &cat,
        &mut sink,
        16,
        PagedExecMode::Single {
            slot: 0,
            pos_start: 0,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Prefill,
    )
    .unwrap();

    // Layer 0 (GDN m=16): split qkv+z uses 2 GEMM launches + 2-stage chunked_prefill -> 11 launches
    // Layer 1 (GQA256 m=16): 9 launches -> 20 total
    assert_eq!(sink.launch_count(), 20);
    assert_eq!(sink.launches_matching("gdn_chunked_prefill").len(), 2);
    assert_eq!(sink.launches_matching("qknorm_prope_kvwrite").len(), 1);
    assert_eq!(sink.launches_matching("gqa_prefill_256").len(), 1);
    assert_eq!(sink.launches_matching("gqa_decode_256").len(), 0);
}

#[test]
fn qwen38_dense_b2_multi_slot_batch_decode_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&qwen38_dense_cfg(), 2, KvQuantMode::Q8_0, &mut sink);

    h.run(
        &cat,
        &mut sink,
        2,
        PagedExecMode::Multi {
            slots: &[0, 1],
            positions: &[6, 18],
        },
        MoePass::Decode,
    )
    .unwrap();

    // Multi-slot b=2 runs conv1d+recurrent twice (once per slot) and prope+gqa_decode_256 twice.
    assert_eq!(sink.launch_count(), 22);
    assert_eq!(sink.launches_matching("gdn_conv1d_silu").len(), 2);
    assert_eq!(sink.launches_matching("gdn_recurrent").len(), 2);
    assert_eq!(sink.launches_matching("qknorm_prope_kvwrite").len(), 2);
    assert_eq!(sink.launches_matching("gqa_decode_256").len(), 2);
}

#[test]
fn qwen38_dense_gdn_snapshot_and_replay_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let h = SyntheticPagedHarness::build(&qwen38_dense_cfg(), 1, KvQuantMode::Q8_0, &mut sink);
    let (conv_b, rec_b) = gdn_slot_state_bytes(
        h.meta.num_gdn_layers,
        h.cfg.gdn_qkv_dim() as usize,
        h.cfg.gdn_num_v_heads as usize,
        h.cfg.gdn_head_dim as usize,
    );
    let conv_snap = sink.alloc("gdn_conv_snap", conv_b as u64).unwrap();
    let rec_snap = sink.alloc("gdn_rec_snap", rec_b as u64).unwrap();
    let replay_qkv = sink
        .alloc(
            "gdn_replay_qkv",
            (MAX_VERIFY_M * h.cfg.gdn_qkv_dim() as usize * 2) as u64,
        )
        .unwrap();
    let replay_a = sink
        .alloc(
            "gdn_replay_a",
            (MAX_VERIFY_M * h.cfg.gdn_num_v_heads as usize * 2) as u64,
        )
        .unwrap();
    let replay_b = sink
        .alloc(
            "gdn_replay_b",
            (MAX_VERIFY_M * h.cfg.gdn_num_v_heads as usize * 2) as u64,
        )
        .unwrap();
    let layer_ptrs = sink
        .alloc("gdn_layer_ptrs", GdnReplayLayerPtrs::BYTE_SIZE as u64)
        .unwrap();

    dispatch_snapshot_gdn_slot0(
        &cat,
        &mut sink,
        &h.cfg,
        h.meta.num_gdn_layers,
        (h.gdn_conv_addrs[0], h.gdn_rec_addrs[0]),
        (conv_snap, rec_snap),
    )
    .unwrap();
    dispatch_replay_gdn_slot0(
        &cat,
        &mut sink,
        &GdnRestoreReplay36lParams {
            conv_snap,
            rec_snap,
            conv_base: h.gdn_conv_addrs[0],
            rec_base: h.gdn_rec_addrs[0],
            replay_qkv,
            replay_a,
            replay_b,
            d_layer_weights: layer_ptrs,
            n_valid: 3,
            replay_max_m: MAX_VERIFY_M as i32,
            pos_start: 10,
            num_v_heads: h.cfg.gdn_num_v_heads as i32,
            eps: h.cfg.rms_norm_eps,
            ..Default::default()
        },
        h.meta.num_gdn_layers as i32,
        h.cfg.gdn_num_k_heads as i32,
    )
    .unwrap();

    assert_eq!(sink.launch_count(), 2);
    assert_eq!(sink.launches_matching("gdn_state_copy").len(), 1);
    assert_eq!(sink.launches_matching("gdn_restore_and_replay").len(), 1);
}

#[test]
fn hybrid_moe_m1_decode_dispatches_router_and_m1_experts_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&hybrid_moe_cfg(), 1, KvQuantMode::Q8_0, &mut sink);
    assert_eq!(
        (h.cfg.family, h.meta.num_kv_layers, h.meta.num_moe_layers),
        (ModelFamily::HybridMoe, 2, 2)
    );

    h.run(
        &cat,
        &mut sink,
        1,
        PagedExecMode::Single {
            slot: 0,
            pos_start: 12,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Decode,
    )
    .unwrap();

    // Per layer: 5 GQA-128 + rmsnorm + router_512 stage1 + fast_256_m1 stage2 + m1 gate_up + m1 down = 10 -> 20 total
    assert_eq!(sink.launch_count(), 20);
    assert_eq!(sink.launches_matching("gqa_flash_decoding").len(), 2);
    assert_eq!(sink.launches_matching("router_512").len(), 2);
    assert_eq!(
        sink.launches_matching("moe_router_stage2_fast_256_m1")
            .len(),
        2
    );
    assert_eq!(sink.launches_matching("moe_gate_up_swiglu").len(), 2);
    assert_eq!(sink.launches_matching("moe_down_accum").len(), 2);
}

#[test]
fn hybrid_moe_m4_verify_dispatches_batch_hot_meta_and_grouped_experts_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&hybrid_moe_cfg(), 1, KvQuantMode::Q8_0, &mut sink);

    h.run(
        &cat,
        &mut sink,
        4,
        PagedExecMode::Single {
            slot: 0,
            pos_start: 12,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Verify,
    )
    .unwrap();

    // Per layer: 5 GQA-128 + rmsnorm + 2 router + batch_hot_meta + grouped_gu + grouped_dn(2 stages) = 12 -> 24 total
    assert_eq!(sink.launch_count(), 24);
    assert_eq!(sink.launches_matching("gqa_flash_decoding").len(), 2);
    assert_eq!(sink.launches_matching("router_512").len(), 4);
    assert_eq!(sink.launches_matching("batch_hot_meta").len(), 2);
    assert_eq!(sink.launches_matching("gate_up_swiglu_grouped").len(), 2);
    assert_eq!(sink.launches_matching("down_grouped").len(), 2);
    assert_eq!(sink.launches_matching("down_reduce").len(), 2);
}

#[test]
fn hybrid_moe_m16_prefill_dispatches_prefill_hot_meta_and_grouped_experts_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&hybrid_moe_cfg(), 1, KvQuantMode::Q8_0, &mut sink);

    h.run(
        &cat,
        &mut sink,
        16,
        PagedExecMode::Single {
            slot: 0,
            pos_start: 0,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Prefill,
    )
    .unwrap();

    // Per layer: 5 GQA-128 + rmsnorm + 2 router_prefill + prefill_hot_meta + grouped_gu + grouped_dn(2 stages) = 12 -> 24 total
    assert_eq!(sink.launch_count(), 24);
    assert_eq!(sink.launches_matching("xmx_prefill_forward_impl").len(), 2);
    assert_eq!(sink.launches_matching("router_512").len(), 4);
    assert_eq!(sink.launches_matching("prefill_hot_meta").len(), 2);
    assert_eq!(sink.launches_matching("gate_up_swiglu_grouped").len(), 2);
    assert_eq!(sink.launches_matching("down_grouped").len(), 2);
    assert_eq!(sink.launches_matching("down_reduce").len(), 2);
}

#[test]
fn strict_sink_rejects_unregistered_address_and_stale_arena() {
    let (cat, mut sink, has_real_pack) = open_offline_catalog_and_sink();
    let mut h = SyntheticPagedHarness::build(&qwen3_dense_cfg(), 1, KvQuantMode::Q8_0, &mut sink);

    // Baseline valid launch succeeds (and exercises real .ze_info schema parity when pack exists).
    h.run(
        &cat,
        &mut sink,
        1,
        PagedExecMode::Single {
            slot: 0,
            pos_start: 0,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Decode,
    )
    .unwrap();
    let valid_launches = sink.launch_count();
    assert_eq!(valid_launches, 16);
    assert_eq!(
        has_real_pack,
        resolve_pack_path(&resolve_kernels_path()).is_some_and(|p| p.is_file())
    );

    // 1. Corrupting a direct kernel pointer (d_mlp_mid) outside registered ranges must be rejected.
    let saved_mid = h.ws.d_mlp_mid;
    h.ws.d_mlp_mid = DevSlice::from_raw_test_addr(0xDEAD_BEEF_0000);
    let err = h
        .run(
            &cat,
            &mut sink,
            1,
            PagedExecMode::Single {
                slot: 0,
                pos_start: 0,
                capture_aux: false,
                record_replay: false,
            },
            MoePass::Decode,
        )
        .expect_err("strict sink must reject unregistered device address");
    assert!(err.to_string().contains("outside all"));
    h.ws.d_mlp_mid = saved_mid;

    // 1b. Corrupting a POD-embedded pointer (page_table in FusedQknormRopeKvwriteParams) must be rejected.
    let saved_pt = h.page_table_addrs[0];
    h.page_table_addrs[0] = 0xDEAD_BEEF_1000;
    let pod_err = h
        .run(
            &cat,
            &mut sink,
            1,
            PagedExecMode::Single {
                slot: 0,
                pos_start: 0,
                capture_aux: false,
                record_replay: false,
            },
            MoePass::Decode,
        )
        .expect_err("strict sink must reject corrupt POD page_table pointer");
    assert!(pod_err.to_string().contains("page_table"));
    h.page_table_addrs[0] = saved_pt;

    // 1c. Corrupting q_out (ws.d_q_rot) is caught by DevSlice::checked_addr before launch.
    let saved_qrot = h.ws.d_q_rot;
    h.ws.d_q_rot = DevSlice::from_raw_test_addr(0xDEAD_BEEF_2000);
    let qrot_err = h
        .run(
            &cat,
            &mut sink,
            1,
            PagedExecMode::Single {
                slot: 0,
                pos_start: 0,
                capture_aux: false,
                record_replay: false,
            },
            MoePass::Decode,
        )
        .expect_err("DevSlice::checked_addr must reject unbacked d_q_rot before launch");
    assert!(qrot_err.to_string().contains("ArenaId"));
    h.ws.d_q_rot = saved_qrot;

    // 2. Rotating ws_arena invalidates ArenaId on existing DevSlice handles before any launch.
    let before_stale = sink.launch_count();
    h.ws_arena.reset().unwrap();
    let _ = h.ws_arena.reserve(4096).unwrap();
    let fresh_base = sink.alloc("ws_arena_rotated", 4096).unwrap();
    h.ws_arena.materialize_synthetic(fresh_base).unwrap();
    let stale_err = h
        .run(
            &cat,
            &mut sink,
            1,
            PagedExecMode::Single {
                slot: 0,
                pos_start: 0,
                capture_aux: false,
                record_replay: false,
            },
            MoePass::Decode,
        )
        .expect_err("rotated ArenaId must reject stale workspace DevSlice handles");
    assert!(stale_err.to_string().contains("arena"));
    assert_eq!(sink.launch_count(), before_stale);
}
