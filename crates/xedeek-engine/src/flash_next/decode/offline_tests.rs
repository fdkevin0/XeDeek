//! Offline [`RecordingComputeSink`] tests for Flash-Next exercising the exact production
//! [`super::dispatch_flash_layers`], [`super::moe::dispatch_resident_flash_moe`], and
//! [`crate::ple::runtime::dispatch_ple_gpu_kernels`] paths against real `.ze_info`
//! schemas when `xedeek_acm_g10.zebin_pack` is available (or `KernelCatalog::mock_all()` in CI).

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{AttnGateType, ModelConfig, ModelFamily};
use xedeek_l0::{
    resolve_kernels_path, resolve_pack_path, ArenaAlloc, DeviceArena, KernelCatalog, PagedKvBufs,
    RecordingComputeSink,
};

use crate::arena_upload::{ArenaLayout, ArenaPlanner};
use crate::causal_target::{ExpertByteLens, ExpertQuant};
use crate::flash_next::loader::alloc::alias_workspace_phases;
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, HcLayerWeights, LayerDeviceWeights, QsaLayerDeviceWeights,
    SharedExpertWeights, TokenMixerDeviceWeights, WorkspaceSlices,
};
use crate::gdn::{GdnLayerWeights, GdnRecurrentMode, GdnStepArgs};
use crate::kv::paged::KvPageLayout;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::model_loader::flash_budget::{BaseWsSlices, WorkspaceAllocConfig};
use crate::models::causal::open_offline_catalog_and_sink;
use crate::moe::{
    HotExpertSlices, DEV_HOT_META_SIZE_BYTES, SIZEOF_BATCH_ROUTED_PACK, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK,
};
use crate::ple::runtime::{dispatch_ple_gpu_kernels, PleGpuWeights, PleWsSlices};
use crate::EngineError;

use super::moe::dispatch_resident_flash_moe;
use super::{
    dispatch_flash_layers, dispatch_gdn_mixer, DecodeSlotInput, FlashDispatchCtx, FlashExecMode,
    FlashLayerBackend,
};

const MAX_CTX: usize = 256;
const MAX_M: usize = 16;
const DHC_LOWRANK: usize = 64;
const DHC_UP_K: usize = 128;

#[derive(Clone, Copy)]
struct SyntheticSpec {
    use_dhc: bool,
    use_indexer: bool,
    max_slots: usize,
}

fn synthetic_qwen4_cfg(use_indexer: bool) -> ModelConfig {
    ModelConfig {
        family: ModelFamily::FlashNextMoe,
        num_hidden_layers: 2,
        hidden_size: 2048,
        intermediate_size: 512,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        head_dim: 256,
        vocab_size: 1024,
        active_lm_head_vocab: 1024,
        max_position_embeddings: MAX_CTX as u32,
        mixer: xedeek_core::TokenMixerConfig {
            full_attn_stride: 2, // layer 0 = GDN, layer 1 = QSA
            partial_rotary_dim: 64,
            attn_gate_type: AttnGateType::Sigmoid,
            gdn_num_k_heads: 16,
            gdn_num_v_heads: 32,
            gdn_head_dim: 128,
            gdn_conv_k: 4,
            qsa_indexer_heads: if use_indexer { 4 } else { 0 },
            qsa_indexer_head_dim: if use_indexer { 128 } else { 0 },
            qsa_compress: if use_indexer { 16 } else { 0 },
            qsa_budget: if use_indexer { 64 } else { 256 },
            ..Default::default()
        },
        residual: xedeek_core::ResidualConfig {
            hc_count: 4,
            ..Default::default()
        },
        moe: xedeek_core::MoeConfig {
            moe_intermediate_size: 512,
            shared_inter: 512,
            num_experts: 16,
            num_experts_per_tok: 4,
            ..Default::default()
        },
        ..ModelConfig::default()
    }
}

struct LinearAllocs {
    w: ArenaAlloc,
    s: ArenaAlloc,
    out_features: i32,
    in_features: i32,
}

impl LinearAllocs {
    fn reserve(arena: &mut DeviceArena, out: usize, inp: usize) -> Self {
        let q = WeightQuant::W4A16G128;
        Self {
            w: arena.reserve(q.qweight_bytes(out, inp)).unwrap(),
            s: arena.reserve(q.scale_bytes(out, inp)).unwrap(),
            out_features: out as i32,
            in_features: inp as i32,
        }
    }
    fn resolve(self, arena: &DeviceArena) -> LinearWeight {
        LinearWeight {
            quant: WeightQuant::W4A16G128,
            w: DevSlice::from_alloc(arena, self.w).unwrap(),
            s: DevSlice::from_alloc(arena, self.s).unwrap(),
            global_scale: 1.0,
            out_features: self.out_features,
            in_features: self.in_features,
        }
    }
}

struct HcAllocs {
    norm: ArenaAlloc,
    hc: ArenaAlloc,
    dhc: Option<(LinearAllocs, LinearAllocs, ArenaAlloc)>,
}

impl HcAllocs {
    fn reserve(arena: &mut DeviceArena, h: usize, use_dhc: bool) -> Self {
        let norm = arena
            .reserve((if use_dhc { 4 * h } else { h }) * 4)
            .unwrap();
        let hc = arena.reserve(96).unwrap();
        let dhc = use_dhc.then(|| {
            (
                LinearAllocs::reserve(arena, DHC_LOWRANK, 4 * h),
                LinearAllocs::reserve(arena, 4 * h, DHC_UP_K),
                arena.reserve(4 * 4 * h * 2).unwrap(),
            )
        });
        Self { norm, hc, dhc }
    }
    fn resolve(self, arena: &DeviceArena) -> HcLayerWeights {
        let norm = DevSlice::from_alloc(arena, self.norm).unwrap();
        let hc = DevSlice::from_alloc(arena, self.hc).unwrap();
        let dhc = match self.dhc {
            Some((dn, up, inj)) => DynamicHcDeviceWeights {
                active: true,
                quant: WeightQuant::W4A16G128,
                hc_norm: norm,
                down: dn.resolve(arena),
                up: up.resolve(arena),
                inject_w: DevSlice::from_alloc(arena, inj).unwrap(),
                lowrank: DHC_LOWRANK as i32,
                up_k_pad: DHC_UP_K as i32,
            },
            None => DynamicHcDeviceWeights::default(),
        };
        HcLayerWeights {
            norm,
            hc_pre: hc,
            hc_post: hc.offset_bytes(16),
            hc_res: hc.offset_bytes(32),
            dhc,
        }
    }
}

struct SyntheticLayerAllocs {
    attn_hc: HcAllocs,
    mlp_hc: HcAllocs,
    is_gdn: bool,
    gdn: Option<(LinearAllocs, LinearAllocs, LinearAllocs, [ArenaAlloc; 6])>,
    qsa: Option<(LinearAllocs, LinearAllocs, [ArenaAlloc; 7])>,
    shared: (LinearAllocs, LinearAllocs, ArenaAlloc),
    router: (ArenaAlloc, ArenaAlloc),
    experts: [ArenaAlloc; 4],
}

struct SyntheticFlashHarness {
    cfg: ModelConfig,
    weight_arena: DeviceArena,
    ws_arena: DeviceArena,
    ws: WorkspaceSlices,
    layers: Vec<LayerDeviceWeights>,
    ple_weights: PleGpuWeights,
    ple_conv_hist: u64,
    d_slot_table: u64,
    batch_addrs: (u64, u64),
    prefill_addrs: (u64, u64),
    kv_bufs: Vec<PagedKvBufs>,
    gdn_conv: Vec<u64>,
    gdn_rec: Vec<u64>,
    gdn_rec_alt: u64,
    qsa_k_idx: Vec<DevSlice>,
    _state_arena: DeviceArena,
    sparse_budget: usize,
}

impl SyntheticFlashHarness {
    fn build(spec: SyntheticSpec, sink: &mut RecordingComputeSink) -> Self {
        let cfg = synthetic_qwen4_cfg(spec.use_indexer);
        let (h, ne, inter, si) = (
            cfg.hidden_size as usize,
            cfg.moe.num_experts as usize,
            cfg.moe.moe_intermediate_size as usize,
            cfg.moe.shared_inter as usize,
        );
        let lens = ExpertByteLens::compute(ExpertQuant::W3A16G64, ExpertQuant::W4A16G128, h, inter);
        let ws_cfg = WorkspaceAllocConfig {
            max_ctx: MAX_CTX,
            dhc_lowrank: DHC_LOWRANK,
            dhc_up_k: DHC_UP_K,
            pcie_miss_cap: 0,
            expert_bytes: lens.as_bytes_array(),
            need_qkv_planar: false,
            nvfp4_gu: false,
            nvfp4_dn: false,
        };
        let (ws_spec, dims) = ws_cfg.ws_spec(&cfg, MAX_M);
        let mut ws_planner = ArenaPlanner::default_arena();
        let ws_plan = BaseWsSlices::plan(&mut ws_planner, ws_spec).unwrap();
        let ws_base = sink
            .alloc("flash_ws", ws_planner.total_reserved_bytes() as u64)
            .unwrap();
        let ws_mat = ws_planner.materialize_synthetic(ws_base).unwrap();
        let ws = alias_workspace_phases(
            &ws_mat.resolve_layout::<BaseWsSlices>(ws_plan).unwrap(),
            dims,
        );

        let (weight_arena, layers, ple_weights) =
            Self::build_weights(&cfg, spec.use_dhc, spec.use_indexer, lens, si, sink);
        let (state_arena, kv_bufs, gdn_conv, gdn_rec, gdn_rec_alt, qsa_k_idx) =
            Self::build_states(&cfg, spec.max_slots, spec.use_indexer, sink);
        let d_slot_table = sink
            .alloc("slot_table", (2 * ne * 2).max(64) as u64)
            .unwrap();
        let batch_addrs = (
            sink.alloc("batch_routed_pack", SIZEOF_BATCH_ROUTED_PACK as u64)
                .unwrap(),
            sink.alloc("batch_hot_meta", DEV_HOT_META_SIZE_BYTES as u64)
                .unwrap(),
        );
        let prefill_addrs = (
            sink.alloc("prefill_routed_pack", SIZEOF_PREFILL_ROUTED_PACK as u64)
                .unwrap(),
            sink.alloc("prefill_moe_meta", SIZEOF_PREFILL_MOE_META as u64)
                .unwrap(),
        );
        let ple_conv_hist = sink
            .alloc("ple_conv_hist", (10 * 4 * h * 4) as u64)
            .unwrap();
        Self {
            cfg,
            weight_arena,
            ws_arena: ws_mat.into_arena(),
            ws,
            layers,
            ple_weights,
            ple_conv_hist,
            d_slot_table,
            batch_addrs,
            prefill_addrs,
            kv_bufs,
            gdn_conv,
            gdn_rec,
            gdn_rec_alt,
            qsa_k_idx,
            _state_arena: state_arena,
            sparse_budget: cfg.mixer.qsa_budget as usize,
        }
    }

    fn build_weights(
        cfg: &ModelConfig,
        use_dhc: bool,
        use_indexer: bool,
        lens: ExpertByteLens,
        si: usize,
        sink: &mut RecordingComputeSink,
    ) -> (DeviceArena, Vec<LayerDeviceWeights>, PleGpuWeights) {
        let (h, ne) = (cfg.hidden_size as usize, cfg.moe.num_experts as usize);
        let mut a = DeviceArena::new();
        let allocs: Vec<_> = (0..2)
            .map(|l| Self::reserve_layer(&mut a, cfg, l == 0, use_dhc, use_indexer, lens, si))
            .collect();
        let ple_kp = LinearAllocs::reserve(&mut a, 4 * h, h);
        let ple_vp = LinearAllocs::reserve(&mut a, h, h);
        let ple_norms = [
            a.reserve(h * 4).unwrap(),
            a.reserve(h * 4).unwrap(),
            a.reserve(h * 4).unwrap(),
            a.reserve(4 * h * 4).unwrap(),
        ];
        let base = sink
            .alloc("flash_weights", a.total_reserved_bytes() as u64)
            .unwrap();
        a.materialize_synthetic(base).unwrap();
        let s = |al: ArenaAlloc| DevSlice::from_alloc(&a, al).unwrap();
        let layers = allocs
            .into_iter()
            .map(|la| Self::resolve_layer(&a, la, use_indexer, ne))
            .collect();
        let ple_weights = PleGpuWeights {
            key_proj: ple_kp.resolve(&a),
            val_proj: ple_vp.resolve(&a),
            norms: ple_norms.map(|al| s(al).addr()),
        };
        (a, layers, ple_weights)
    }

    fn reserve_layer(
        a: &mut DeviceArena,
        cfg: &ModelConfig,
        is_gdn: bool,
        use_dhc: bool,
        use_indexer: bool,
        lens: ExpertByteLens,
        si: usize,
    ) -> SyntheticLayerAllocs {
        let (h, ne) = (cfg.hidden_size as usize, cfg.moe.num_experts as usize);
        let gdn = is_gdn.then(|| {
            let (gq, gv, vh, hd, ck) = (
                cfg.gdn_qkv_dim() as usize,
                cfg.gdn_v_dim() as usize,
                cfg.mixer.gdn_num_v_heads as usize,
                cfg.mixer.gdn_head_dim as usize,
                cfg.mixer.gdn_conv_k as usize,
            );
            (
                LinearAllocs::reserve(a, gq, h),
                LinearAllocs::reserve(a, gv, h),
                LinearAllocs::reserve(a, h, gv),
                [
                    a.reserve(vh * h * 2).unwrap(),
                    a.reserve(vh * h * 2).unwrap(),
                    a.reserve(ck * gq * 4).unwrap(),
                    a.reserve(vh * 4).unwrap(),
                    a.reserve(vh * 4).unwrap(),
                    a.reserve(hd * 4).unwrap(),
                ],
            )
        });
        let qsa = (!is_gdn).then(|| {
            let (qd, qkvd, hd) = (
                cfg.q_dim() as usize,
                cfg.qkv_dim() as usize,
                cfg.head_dim as usize,
            );
            let q = WeightQuant::W4A16G128;
            let idx_rows = if use_indexer {
                ((cfg.mixer.qsa_indexer_heads + 1) * cfg.mixer.qsa_indexer_head_dim) as usize
            } else {
                0
            };
            let cat_rows = qkvd + qd + idx_rows;
            let ihd = cfg.mixer.qsa_indexer_head_dim.max(1) as usize;
            let ih = cfg.mixer.qsa_indexer_heads.max(1) as usize;
            (
                LinearAllocs::reserve(a, h, qd),
                LinearAllocs {
                    w: a.reserve(q.qweight_bytes(cat_rows, h)).unwrap(),
                    s: a.reserve(q.scale_bytes(cat_rows, h)).unwrap(),
                    out_features: qkvd as i32,
                    in_features: h as i32,
                },
                [
                    a.reserve(hd * 4).unwrap(),
                    a.reserve(hd * 4).unwrap(),
                    a.reserve(ihd * 4).unwrap(),
                    a.reserve(ihd * 4).unwrap(),
                    a.reserve(ih * 4).unwrap(),
                    a.reserve(q.qweight_bytes(qd, h)).unwrap(),
                    a.reserve(q.scale_bytes(qd, h)).unwrap(),
                ],
            )
        });
        SyntheticLayerAllocs {
            attn_hc: HcAllocs::reserve(a, h, use_dhc),
            mlp_hc: HcAllocs::reserve(a, h, use_dhc),
            is_gdn,
            gdn,
            qsa,
            shared: (
                LinearAllocs::reserve(a, 2 * si, h),
                LinearAllocs::reserve(a, h, si),
                a.reserve(h * 2).unwrap(),
            ),
            router: (a.reserve(ne * h * 2).unwrap(), a.reserve(ne * 4).unwrap()),
            experts: [
                a.reserve(ne * lens.gu_qw).unwrap(),
                a.reserve(ne * lens.gu_sc).unwrap(),
                a.reserve(ne * lens.dn_qw).unwrap(),
                a.reserve(ne * lens.dn_sc).unwrap(),
            ],
        }
    }

    fn resolve_layer(
        a: &DeviceArena,
        la: SyntheticLayerAllocs,
        use_indexer: bool,
        _ne: usize,
    ) -> LayerDeviceWeights {
        let s = |al: ArenaAlloc| DevSlice::from_alloc(a, al).unwrap();
        let mixer = if la.is_gdn {
            let (qkv, z, out, [aw, bw, cw, a_log, dtb, nw]) = la.gdn.unwrap();
            TokenMixerDeviceWeights::Gdn(GdnLayerWeights {
                gdn_idx: 0,
                qkv: qkv.resolve(a),
                z: Some(z.resolve(a)),
                a_w: s(aw),
                b_w: s(bw),
                conv_w: s(cw),
                a_log: s(a_log),
                dt_bias: s(dtb),
                norm_w: s(nw),
                out: out.resolve(a),
            })
        } else {
            let (o_proj, qkv, [qn, kn, iqn, ikn, iwt, gw, gs]) = la.qsa.unwrap();
            let qkv_lw = qkv.resolve(a);
            TokenMixerDeviceWeights::Qsa(QsaLayerDeviceWeights {
                qsa_idx: 0,
                qkv_quant: WeightQuant::W4A16G128,
                qkv_w: qkv_lw.w,
                qkv_s: qkv_lw.s,
                qkv_gs: [1.0; 3],
                gate_quant: WeightQuant::W4A16G128,
                gate_w: s(gw),
                gate_s: s(gs),
                gate_gs: 1.0,
                gate_concat: true,
                idx_qk_quant: WeightQuant::W4A16G128,
                idx_qk_w: if use_indexer {
                    qkv_lw.w
                } else {
                    DevSlice::null()
                },
                idx_qk_s: if use_indexer {
                    qkv_lw.s
                } else {
                    DevSlice::null()
                },
                idx_qk_gs: 1.0,
                idx_concat: use_indexer,
                idx_q_norm: if use_indexer {
                    s(iqn)
                } else {
                    DevSlice::null()
                },
                idx_k_norm: if use_indexer {
                    s(ikn)
                } else {
                    DevSlice::null()
                },
                idx_wt: if use_indexer {
                    s(iwt)
                } else {
                    DevSlice::null()
                },
                q_norm: s(qn),
                k_norm: s(kn),
                o_proj: o_proj.resolve(a),
            })
        };
        let (sgu, sdn, sgw) = (
            la.shared.0.resolve(a),
            la.shared.1.resolve(a),
            s(la.shared.2),
        );
        LayerDeviceWeights {
            attn_hc: la.attn_hc.resolve(a),
            mlp_hc: la.mlp_hc.resolve(a),
            mixer,
            shared_expert: Some(SharedExpertWeights {
                gu_quant: sgu.quant,
                gu_w: sgu.w,
                gu_s: sgu.s,
                gu_gs: DevSlice::null(),
                dn: sdn,
                gate_w: sgw,
            }),
            router_w: s(la.router.0),
            router_bias: s(la.router.1),
            hot_experts: HotExpertSlices {
                gu_qw: s(la.experts[0]),
                gu_sc: s(la.experts[1]),
                dn_qw: s(la.experts[2]),
                dn_sc: s(la.experts[3]),
                ..Default::default()
            },
        }
    }

    fn build_states(
        cfg: &ModelConfig,
        max_slots: usize,
        use_indexer: bool,
        sink: &mut RecordingComputeSink,
    ) -> (
        DeviceArena,
        Vec<PagedKvBufs>,
        Vec<u64>,
        Vec<u64>,
        u64,
        Vec<DevSlice>,
    ) {
        let kvl = KvPageLayout::plan_with_layers(cfg, 1, MAX_CTX, KvQuantMode::Q8_0).unwrap();
        let db = (kvl.data_bytes_per_layer * max_slots) as u64;
        let sb = (kvl.scale_elems_per_layer * 2 * max_slots) as u64;
        let (kp, ks, vp, vs) = (
            sink.alloc("k_pages", db).unwrap(),
            sink.alloc("k_scales", sb).unwrap(),
            sink.alloc("v_pages", db).unwrap(),
            sink.alloc("v_scales", sb).unwrap(),
        );
        let kv_bufs = (0..max_slots)
            .map(|slot| PagedKvBufs {
                k_pages: kp,
                k_scales: ks,
                v_pages: vp,
                v_scales: vs,
                page_table: sink
                    .alloc(format!("kv_pt_{slot}"), kvl.page_table_bytes.max(64) as u64)
                    .unwrap(),
            })
            .collect();
        let conv_b = u64::from(cfg.mixer.gdn_conv_k * cfg.gdn_qkv_dim() * 2);
        let rec_b = u64::from(
            cfg.mixer.gdn_num_v_heads * cfg.mixer.gdn_head_dim * cfg.mixer.gdn_head_dim * 4,
        );
        let gdn_conv = (0..max_slots)
            .map(|s| sink.alloc(format!("gdn_conv_{s}"), conv_b).unwrap())
            .collect();
        let gdn_rec = (0..max_slots)
            .map(|s| sink.alloc(format!("gdn_rec_{s}"), rec_b).unwrap())
            .collect();
        let gdn_rec_alt = sink.alloc("gdn_rec_alt", rec_b).unwrap();
        let mut state_arena = DeviceArena::new();
        let ki_allocs: Vec<_> = (0..max_slots)
            .map(|_| {
                let n = if use_indexer {
                    MAX_CTX.div_ceil(cfg.mixer.qsa_compress as usize)
                        * cfg.mixer.qsa_indexer_head_dim as usize
                        * 4
                } else {
                    64
                };
                state_arena.reserve(n).unwrap()
            })
            .collect();
        let st_base = sink
            .alloc("state_arena", state_arena.total_reserved_bytes() as u64)
            .unwrap();
        state_arena.materialize_synthetic(st_base).unwrap();
        let qsa_k_idx = ki_allocs
            .into_iter()
            .map(|al| {
                if use_indexer {
                    DevSlice::from_alloc(&state_arena, al).unwrap()
                } else {
                    DevSlice::null()
                }
            })
            .collect();
        (
            state_arena,
            kv_bufs,
            gdn_conv,
            gdn_rec,
            gdn_rec_alt,
            qsa_k_idx,
        )
    }

    fn run(
        &mut self,
        catalog: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        mode: FlashExecMode<'_>,
        pingpong_gdn: bool,
        (allow_fused_verify, fuse_hc): (bool, bool),
    ) -> Result<(), EngineError> {
        let layers = self.layers.clone();
        let mut backend = ResidentFlashSinkBackend {
            h: self,
            catalog,
            sink,
            pingpong_gdn,
            allow_fused_verify,
            fuse_hc,
        };
        dispatch_flash_layers(&mut backend, &layers, mode)
    }
}

struct ResidentFlashSinkBackend<'a> {
    h: &'a mut SyntheticFlashHarness,
    catalog: &'a KernelCatalog,
    sink: &'a mut RecordingComputeSink,
    pingpong_gdn: bool,
    allow_fused_verify: bool,
    fuse_hc: bool,
}

impl FlashLayerBackend for ResidentFlashSinkBackend<'_> {
    type Sink = RecordingComputeSink;

    fn with_ctx<R>(
        &mut self,
        f: impl FnOnce(&mut FlashDispatchCtx<'_>, &mut RecordingComputeSink) -> Result<R, EngineError>,
    ) -> Result<R, EngineError> {
        let mut ctx = FlashDispatchCtx {
            catalog: self.catalog,
            cfg: &self.h.cfg,
            weight_arena: &self.h.weight_arena,
            ws_arena: &mut self.h.ws_arena,
            ws: self.h.ws,
            nvfp4_seq: None,
            rope_addrs: (self.h.ws.rope_cos.addr(), self.h.ws.rope_sin.addr()),
            gu_quant: ExpertQuant::W3A16G64,
            dn_quant: ExpertQuant::W4A16G128,
            d_slot_table: self.h.d_slot_table,
            max_ctx: MAX_CTX,
            sparse_budget: self.h.sparse_budget,
            moe_top_p: 0.0,
            moe_min_k: 0,
        };
        f(&mut ctx, self.sink)
    }
    fn kv_bufs(&self, _: usize, slot: usize) -> PagedKvBufs {
        self.h.kv_bufs[slot]
    }
    fn gdn_state_addrs(&self, _: &GdnLayerWeights, slot: usize) -> (u64, u64) {
        (self.h.gdn_conv[slot], self.h.gdn_rec[slot])
    }
    fn qsa_k_idx(&self, _: usize, slot: usize) -> DevSlice {
        self.h.qsa_k_idx[slot]
    }
    fn run_gdn_layer(
        &mut self,
        gdn: &GdnLayerWeights,
        mode: FlashExecMode<'_>,
        fuse_hc: (bool, u64, i32),
    ) -> Result<(), EngineError> {
        if !self.pingpong_gdn {
            return super::dispatch_gdn_layer_default(self, gdn, mode, fuse_hc);
        }
        let FlashExecMode::Contiguous {
            slot, m, pos_start, ..
        } = mode
        else {
            return super::dispatch_gdn_layer_default(self, gdn, mode, fuse_hc);
        };
        let (cs, rs, ps) = (
            [self.h.gdn_conv[slot]],
            [self.h.gdn_rec[slot]],
            [pos_start as i32],
        );
        let rec_mode = GdnRecurrentMode::PingPongBatched(self.h.gdn_rec[slot], self.h.gdn_rec_alt);
        self.with_ctx(|ctx, sink| {
            let a = GdnStepArgs {
                replay_qkv: None,
                a_dst: ctx.ws.gdn_a.addr(),
                b_dst: ctx.ws.gdn_b.addr(),
                conv_states: &cs,
                rec_states: &rs,
                positions: &ps,
                step_m: m as i32,
                use_fused_ab_conv: true,
                rec_mode,
            };
            dispatch_gdn_mixer(ctx, sink, gdn, a, fuse_hc)
        })
    }
    fn run_moe_layer(
        &mut self,
        dl: &LayerDeviceWeights,
        layer: usize,
        m: usize,
    ) -> Result<(), EngineError> {
        let (ba, pa, af, fh) = (
            Some(self.h.batch_addrs),
            self.h.prefill_addrs,
            self.allow_fused_verify,
            self.fuse_hc,
        );
        let ok = self.with_ctx(|ctx, sink| {
            dispatch_resident_flash_moe(ctx, sink, dl, (layer, m), ba, pa, (af, fh))
        })?;
        assert!(ok, "resident MoE dispatch must succeed in offline harness");
        Ok(())
    }
}

#[test]
fn qwen4_m1_decode_dispatches_fused_dhc_gdn_qsa_and_resident_moe_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let spec = SyntheticSpec {
        use_dhc: true,
        use_indexer: false,
        max_slots: 1,
    };
    let mut h = SyntheticFlashHarness::build(spec, &mut sink);
    let mode = FlashExecMode::Contiguous {
        slot: 0,
        m: 1,
        pos_start: 12,
        allow_fuse_hc: true,
        use_fused_ab_conv: true,
        use_chunked_gdn: false,
        use_planar_qkv: false,
        use_split_gqa: true,
    };
    h.run(&cat, &mut sink, mode, false, (true, true)).unwrap();

    assert_eq!(sink.launches_matching("dhc4_fused").len(), 8);
    assert_eq!(sink.launches_matching("gdn_ab_conv1d_silu_fused").len(), 1);
    assert_eq!(sink.launches_matching("gdn_recurrent_m1").len(), 1);
    assert_eq!(sink.launches_matching("qknorm_prope_kvwrite").len(), 1);
    assert_eq!(sink.launches_matching("gqa_decode_256_split").len(), 2);
    assert_eq!(sink.launches_matching("w4a16_gemv_hc_inject_slm").len(), 2);
    assert_eq!(
        sink.launches_matching("moe_router_stage1_shared_gu_gate_m1")
            .len(),
        2
    );
    assert_eq!(
        sink.launches_matching("moe_router_stage2_fast_256_m1")
            .len(),
        2
    );
    assert_eq!(sink.launches_matching("moe_down_accum_hc_inject").len(), 2);
    assert_eq!(sink.launches_matching("hc_block_inject").len(), 0);
}

#[test]
fn qwen4_m4_verify_dispatches_dhc_gdn_pingpong_and_grouped_moe_hc_inject_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let spec = SyntheticSpec {
        use_dhc: true,
        use_indexer: false,
        max_slots: 1,
    };
    let mut h = SyntheticFlashHarness::build(spec, &mut sink);
    let mode = FlashExecMode::Contiguous {
        slot: 0,
        m: 4,
        pos_start: 16,
        allow_fuse_hc: true,
        use_fused_ab_conv: true,
        use_chunked_gdn: false,
        use_planar_qkv: false,
        use_split_gqa: true,
    };
    h.run(&cat, &mut sink, mode, true, (true, true)).unwrap();

    assert_eq!(sink.launches_matching("dhc4_fused").len(), 8);
    assert_eq!(sink.launches_matching("gdn_ab_conv1d_silu_fused").len(), 1);
    assert_eq!(
        sink.launches_matching("gdn_recurrent_batched_pingpong")
            .len(),
        1
    );
    assert_eq!(sink.launches_matching("w4a16_mb_hc_inject_slm").len(), 2);
    assert_eq!(
        sink.launches_matching("moe_router_stage1_with_shared_gu")
            .len(),
        2
    );
    assert_eq!(
        sink.launches_matching("moe_router_512_topk_mb_stage2_meta")
            .len(),
        2
    );
    assert_eq!(
        sink.launches_matching("moe_w4a16_down_mb_hc_inject_ordered")
            .len(),
        2
    );
}

#[test]
fn qwen4_m2_batch_slots_decode_dispatches_per_slot_states_and_unfused_hc_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let spec = SyntheticSpec {
        use_dhc: true,
        use_indexer: false,
        max_slots: 2,
    };
    let mut h = SyntheticFlashHarness::build(spec, &mut sink);
    let slots = [
        DecodeSlotInput {
            slot_id: 0,
            tok_id: 11,
            pos: 5,
        },
        DecodeSlotInput {
            slot_id: 1,
            tok_id: 22,
            pos: 19,
        },
    ];
    let mode = FlashExecMode::BatchSlots { slots: &slots };
    h.run(&cat, &mut sink, mode, false, (false, false)).unwrap();

    assert_eq!(sink.launches_matching("gdn_ab_proj_f16").len(), 1);
    assert_eq!(sink.launches_matching("gdn_conv1d_silu").len(), 2);
    assert_eq!(sink.launches_matching("gdn_recurrent_m1").len(), 2);
    assert_eq!(sink.launches_matching("qknorm_prope_kvwrite").len(), 2);
    assert_eq!(sink.launches_matching("gqa_decode_256_split").len(), 4);
    assert_eq!(sink.launches_matching("hc_block_inject").len(), 2);
    assert_eq!(sink.launches_matching("batch_hot_meta").len(), 2);
    assert_eq!(sink.launches_matching("hc_dual_block_inject").len(), 2);
}

#[test]
fn qwen4_m16_prefill_dispatches_generic_dhc_chunked_gdn_gqa_prefill_and_grouped_moe_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let spec = SyntheticSpec {
        use_dhc: true,
        use_indexer: false,
        max_slots: 1,
    };
    let mut h = SyntheticFlashHarness::build(spec, &mut sink);
    let mode = FlashExecMode::Contiguous {
        slot: 0,
        m: 16,
        pos_start: 0,
        allow_fuse_hc: false,
        use_fused_ab_conv: false,
        use_chunked_gdn: true,
        use_planar_qkv: false,
        use_split_gqa: false,
    };
    h.run(&cat, &mut sink, mode, false, (false, false)).unwrap();

    assert_eq!(sink.launches_matching("dhc4_fused").len(), 0);
    assert_eq!(
        sink.launches_matching("dhc_4stream_rmsnorm_inject_post")
            .len(),
        4
    );
    assert_eq!(sink.launches_matching("dhc_silu_pad").len(), 4);
    assert_eq!(sink.launches_matching("dhc_gated_mix").len(), 4);
    assert_eq!(sink.launches_matching("gdn_chunked_prefill").len(), 2);
    assert_eq!(sink.launches_matching("gqa_prefill_256").len(), 1);
    assert_eq!(sink.launches_matching("prefill_hot_meta").len(), 2);
    assert_eq!(sink.launches_matching("gate_up_swiglu_grouped").len(), 2);
    assert_eq!(sink.launches_matching("hc_dual_block_inject").len(), 2);
}

#[test]
fn static_hc_qsa_indexer_and_ple_gpu_kernels_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let spec = SyntheticSpec {
        use_dhc: false,
        use_indexer: true,
        max_slots: 1,
    };
    let mut h = SyntheticFlashHarness::build(spec, &mut sink);
    let mode = FlashExecMode::Contiguous {
        slot: 0,
        m: 1,
        pos_start: 8,
        allow_fuse_hc: true,
        use_fused_ab_conv: true,
        use_chunked_gdn: false,
        use_planar_qkv: false,
        use_split_gqa: true,
    };
    h.run(&cat, &mut sink, mode, false, (true, true)).unwrap();
    let ple_ws = PleWsSlices {
        ple_emb: h.ws.ple_emb,
        ple_key: h.ws.ple_key,
        ple_val: h.ws.ple_val,
        x_hc: h.ws.base.x_hc,
    };
    dispatch_ple_gpu_kernels(
        (&cat, &h.cfg, &h.weight_arena, ple_ws),
        &mut sink,
        &mut h.ws_arena,
        h.ple_weights,
        1,
        |_| h.ple_conv_hist,
        |_| 8,
    )
    .unwrap();

    assert_eq!(sink.launches_matching("hc_input_mix").len(), 4);
    assert_eq!(
        sink.launches_matching("qknorm_prope_kvwrite_with_idx")
            .len(),
        1
    );
    assert_eq!(sink.launches_matching("real_ple_gate_conv_add").len(), 1);
}

#[test]
fn strict_sink_rejects_unregistered_pointer_and_rotated_ws_arena() {
    let (cat, mut sink, has_real_pack) = open_offline_catalog_and_sink();
    let spec = SyntheticSpec {
        use_dhc: true,
        use_indexer: false,
        max_slots: 1,
    };
    let mut h = SyntheticFlashHarness::build(spec, &mut sink);
    let mode = FlashExecMode::Contiguous {
        slot: 0,
        m: 1,
        pos_start: 0,
        allow_fuse_hc: true,
        use_fused_ab_conv: true,
        use_chunked_gdn: false,
        use_planar_qkv: false,
        use_split_gqa: true,
    };

    h.run(&cat, &mut sink, mode, false, (true, true)).unwrap();
    assert!(sink.launch_count() > 0);
    assert_eq!(
        has_real_pack,
        resolve_pack_path(&resolve_kernels_path()).is_some_and(|p| p.is_file())
    );

    // 1. Corrupting a direct kernel pointer outside registered ranges must be rejected.
    let saved_x_hc = h.ws.base.x_hc;
    h.ws.base.x_hc = DevSlice::from_raw_test_addr(0xDEAD_BEEF_0000);
    let ptr_err = h
        .run(&cat, &mut sink, mode, false, (true, true))
        .expect_err("strict sink must reject unregistered device address");
    assert!(ptr_err.to_string().contains("outside all"));
    h.ws.base.x_hc = saved_x_hc;

    // 2. Rotating ws_arena invalidates ArenaId on existing DevSlice handles before any typed GDN/QSA/MoE launch.
    let gdn_before = sink.launches_matching("gdn_").len();
    h.ws_arena.reset().unwrap();
    let _ = h.ws_arena.reserve(4096).unwrap();
    let fresh_base = sink.alloc("ws_arena_rotated", 4096).unwrap();
    h.ws_arena.materialize_synthetic(fresh_base).unwrap();
    let stale_err = h
        .run(&cat, &mut sink, mode, false, (true, true))
        .expect_err("rotated ArenaId must reject stale workspace DevSlice handles");
    assert!(stale_err.to_string().contains("arena"));
    assert_eq!(sink.launches_matching("gdn_").len(), gdn_before);
}
