//! Offline [`RecordingComputeSink`] tests for Flash-Next forward, MoE, and PLE GPU dispatch.

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use xedeek_l0::{DeviceArena, PagedKvBufs, RecordingComputeSink};

use crate::causal_target::{ExpertByteLens, ExpertQuant};
use crate::flash_next::loader::alloc::alias_workspace_phases;
use crate::flash_next::model_types::*;
use crate::gdn::GdnLayerWeights;
use crate::kv::paged::KvPageLayout;
use crate::linear_dispatch::WeightQuant;
use crate::model_loader::flash_budget::{BaseWsSlices, WorkspaceAllocConfig};
use crate::models::offline_harness::*;
use crate::moe::*;
use crate::ple::runtime::{dispatch_ple_gpu_kernels, PleGpuWeights, PleWsSlices};
use crate::EngineError;

use super::moe::dispatch_resident_flash_moe;
use super::*;

fn build_hc(w: &mut Bump, use_dhc: bool) -> HcLayerWeights {
    let (q, norm, hc) = (WeightQuant::W4A16G128, w.s(), w.s());
    let dhc = if use_dhc {
        DynamicHcDeviceWeights {
            active: true,
            quant: q,
            hc_norm: norm,
            down: w.lin(q, 64, 8192),
            up: w.lin(q, 8192, 128),
            inject_w: w.s(),
            lowrank: 64,
            up_k_pad: 128,
        }
    } else {
        DynamicHcDeviceWeights::default()
    };
    HcLayerWeights {
        norm,
        hc_pre: hc,
        hc_post: hc.offset_bytes(16),
        hc_res: hc.offset_bytes(32),
        dhc,
    }
}

fn build_layer(
    w: &mut Bump,
    cfg: &ModelConfig,
    is_gdn: bool,
    dhc: bool,
    idx: bool,
) -> LayerDeviceWeights {
    let q = WeightQuant::W4A16G128;
    let mixer = if is_gdn {
        TokenMixerDeviceWeights::Gdn(w.gdn(0, cfg, false))
    } else {
        let (qd, qkvd) = (cfg.q_dim() as usize, cfg.qkv_dim() as usize);
        let qkv = w.lin(q, qkvd + qd + usize::from(idx) * 640, 2048);
        TokenMixerDeviceWeights::Qsa(QsaLayerDeviceWeights {
            qsa_idx: 0,
            qkv_quant: q,
            qkv_w: qkv.w,
            qkv_s: qkv.s,
            qkv_gs: [1.0; 3],
            gate_quant: q,
            gate_w: w.s(),
            gate_s: w.s(),
            gate_gs: 1.0,
            gate_concat: true,
            idx_qk_quant: q,
            idx_qk_w: if idx { qkv.w } else { DevSlice::null() },
            idx_qk_s: if idx { qkv.s } else { DevSlice::null() },
            idx_qk_gs: 1.0,
            idx_concat: idx,
            idx_q_norm: w.opt(idx),
            idx_k_norm: w.opt(idx),
            idx_wt: w.opt(idx),
            q_norm: w.s(),
            k_norm: w.s(),
            o_proj: w.lin(q, 2048, qd),
        })
    };
    let sgu = w.lin(q, 1024, 2048);
    LayerDeviceWeights {
        attn_hc: build_hc(w, dhc),
        mlp_hc: build_hc(w, dhc),
        mixer,
        shared_expert: Some(SharedExpertWeights {
            gu_quant: sgu.quant,
            gu_w: sgu.w,
            gu_s: sgu.s,
            gu_gs: DevSlice::null(),
            dn: w.lin(q, 2048, 512),
            gate_w: w.s(),
        }),
        router_w: w.s(),
        router_bias: w.s(),
        hot_experts: w.exp(
            (ExpertQuant::W3A16G64, ExpertQuant::W4A16G128),
            [16, 2048, 512],
            false,
        ),
    }
}

struct FlashHarness {
    env: SyntheticModelHarness,
    cfg: ModelConfig,
    arenas: [DeviceArena; 3],
    ws: WorkspaceSlices,
    ple: (PleGpuWeights, u64),
    moe: (u64, (u64, u64), (u64, u64)),
    kv: [PagedKvBufs; 2],
    gdn: ([u64; 2], [u64; 2]),
    qsa_idx: [DevSlice; 2],
    flags: (bool, bool),
}

impl FlashHarness {
    fn open(dhc: bool, idx: bool) -> (Self, Vec<LayerDeviceWeights>) {
        let mut env = SyntheticModelHarness::open();
        let mut cfg = ModelConfig::qwen4_35b_a3b();
        cfg.num_hidden_layers = 2;
        cfg.num_key_value_heads = 4;
        cfg.vocab_size = 1024;
        cfg.active_lm_head_vocab = 1024;
        cfg.max_position_embeddings = 256;
        cfg.mixer.full_attn_stride = 2;
        cfg.moe.num_experts = 16;
        cfg.moe.num_experts_per_tok = 4;
        cfg.mixer.qsa_indexer_heads = if idx { 4 } else { 0 };
        cfg.mixer.qsa_compress = 16;
        cfg.mixer.qsa_budget = if idx { 64 } else { 256 };

        let lens =
            ExpertByteLens::compute(ExpertQuant::W3A16G64, ExpertQuant::W4A16G128, 2048, 512);
        let ws_cfg = WorkspaceAllocConfig {
            max_ctx: 256,
            dhc_lowrank: 64,
            dhc_up_k: 128,
            pcie_miss_cap: 0,
            expert_bytes: lens.as_bytes_array(),
            need_qkv_planar: false,
            nvfp4_gu: false,
            nvfp4_dn: false,
        };
        let (ws_spec, dims) = ws_cfg.ws_spec(&cfg, 16);
        let (ws_a, base_ws) = env.layout::<BaseWsSlices>("ws", ws_spec);
        let ws = alias_workspace_phases(&base_ws, dims);

        let mut w = env.weights();
        let layers = vec![
            build_layer(&mut w, &cfg, true, dhc, idx),
            build_layer(&mut w, &cfg, false, dhc, idx),
        ];
        let ple_w = PleGpuWeights {
            key_proj: w.lin(WeightQuant::W4A16G128, 8192, 2048),
            val_proj: w.lin(WeightQuant::W4A16G128, 2048, 2048),
            norms: std::array::from_fn(|_| w.s().addr()),
        };
        let kvl = KvPageLayout::plan_with_layers(&cfg, 1, 256, KvQuantMode::Q8_0).unwrap();
        let [k_pages, v_pages] = env.alloc2("kvp", (kvl.data_bytes_per_layer * 2) as u64);
        let [k_scales, v_scales] = env.alloc2("kvs", (kvl.scale_elems_per_layer * 4) as u64);
        let kv = env
            .alloc2("pt", kvl.page_table_bytes as u64)
            .map(|page_table| PagedKvBufs {
                k_pages,
                k_scales,
                v_pages,
                v_scales,
                page_table,
            });
        let gdn = (
            env.alloc2("gc", u64::from(4 * cfg.gdn_qkv_dim() * 2)),
            env.alloc2("gr", 32 * 128 * 128 * 4),
        );
        let mut st = env.bump("st", 16 << 20);
        let qsa_idx = [st.opt(idx), st.opt(idx)];
        let ple = (ple_w, env.alloc("ple", 10 * 4 * 2048 * 4));
        let moe = (
            env.alloc("slot_t", 64),
            (
                env.alloc("bp", SIZEOF_BATCH_ROUTED_PACK as u64),
                env.alloc("bm", DEV_HOT_META_SIZE_BYTES as u64),
            ),
            (
                env.alloc("pp", SIZEOF_PREFILL_ROUTED_PACK as u64),
                env.alloc("pm", SIZEOF_PREFILL_MOE_META as u64),
            ),
        );
        (
            Self {
                env,
                cfg,
                arenas: [w.arena, st.arena, ws_a],
                ws,
                ple,
                moe,
                kv,
                gdn,
                qsa_idx,
                flags: (true, true),
            },
            layers,
        )
    }
}

impl FlashLayerBackend for FlashHarness {
    type Sink = RecordingComputeSink;
    fn with_ctx<R>(
        &mut self,
        f: impl FnOnce(&mut FlashDispatchCtx<'_>, &mut RecordingComputeSink) -> Result<R, EngineError>,
    ) -> Result<R, EngineError> {
        let [weight_arena, _, ws_arena] = &mut self.arenas;
        let mut ctx = FlashDispatchCtx {
            catalog: &self.env.catalog,
            cfg: &self.cfg,
            weight_arena,
            ws_arena,
            ws: self.ws,
            nvfp4_seq: None,
            rope_addrs_per_slot: [(self.ws.rope_cos.addr(), self.ws.rope_sin.addr());
                crate::flash_next::model_types::MAX_FLASH_NEXT_BATCH_SIZE],
            kv_quant: KvQuantMode::Q8_0,
            gu_quant: ExpertQuant::W3A16G64,
            dn_quant: ExpertQuant::W4A16G128,
            d_slot_table: self.moe.0,
            max_ctx: 256,
            sparse_budget: self.cfg.mixer.qsa_budget as usize,
            moe_top_p: 0.0,
            moe_min_k: 0,
        };
        f(&mut ctx, &mut self.env.sink)
    }
    fn kv_bufs(&self, _: usize, s: usize) -> PagedKvBufs {
        self.kv[s]
    }
    fn gdn_state_addrs(&self, _: &GdnLayerWeights, s: usize) -> (u64, u64) {
        (self.gdn.0[s], self.gdn.1[s])
    }
    fn qsa_k_idx(&self, _: usize, s: usize) -> DevSlice {
        self.qsa_idx[s]
    }
    fn run_moe_layer(
        &mut self,
        dl: &LayerDeviceWeights,
        layer: usize,
        m: usize,
    ) -> Result<(), EngineError> {
        let (ba, pa, fl) = (Some(self.moe.1), self.moe.2, self.flags);
        assert!(self.with_ctx(|ctx, sink| dispatch_resident_flash_moe(
            ctx,
            sink,
            dl,
            (layer, m),
            ba,
            pa,
            fl
        ))?);
        Ok(())
    }
}

fn c_mode(m: usize, pos_start: usize, prefill: bool) -> FlashExecMode<'static> {
    FlashExecMode::Contiguous {
        slot: 0,
        m,
        pos_start,
        allow_fuse_hc: !prefill,
        use_fused_ab_conv: !prefill,
        use_chunked_gdn: prefill,
        use_planar_qkv: false,
        use_split_gqa: !prefill,
    }
}

#[test]
fn qwen4_dhc_modes_and_strict_boundaries() {
    let (mut h, ls) = FlashHarness::open(true, false);
    check_run!(
        h.env,
        dispatch_flash_layers(&mut h, &ls, c_mode(1, 12, false)),
        "dhc4_fused gdn_recurrent_m1 gqa_decode_256_split",
        "hc_block_inject"
    );
    check_run!(
        h.env,
        dispatch_flash_layers(&mut h, &ls, c_mode(4, 16, false)),
        "dhc4_fused w4a16_mb_hc_inject_slm moe_w4a16_down_mb_hc_inject_ordered",
        ""
    );
    h.flags = (false, false);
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
    check_run!(
        h.env,
        dispatch_flash_layers(&mut h, &ls, FlashExecMode::BatchSlots { slots: &slots }),
        "gdn_conv1d_silu hc_block_inject batch_hot_meta",
        ""
    );
    check_run!(
        h.env,
        dispatch_flash_layers(&mut h, &ls, c_mode(16, 0, true)),
        "dhc_4stream_rmsnorm_inject_post gdn_chunked_prefill gqa_prefill_256",
        "dhc4_fused"
    );
    h.flags = (true, true);
    assert_strict_boundaries!(
        h.env,
        h.arenas[2],
        h.ws.base.x_hc,
        dispatch_flash_layers(&mut h, &ls, c_mode(1, 0, false)),
        "gdn_ qknorm_ moe_"
    );
}

#[test]
fn static_hc_qsa_indexer_and_ple_gpu_kernels_strict() {
    let (mut h, ls) = FlashHarness::open(false, true);
    dispatch_flash_layers(&mut h, &ls, c_mode(1, 8, false)).unwrap();
    let p = PleWsSlices {
        ple_emb: h.ws.ple_emb,
        ple_key: h.ws.ple_key,
        ple_val: h.ws.ple_val,
        x_hc: h.ws.base.x_hc,
    };
    let [wa, _, ws] = &mut h.arenas;
    dispatch_ple_gpu_kernels(
        (&h.env.catalog, &h.cfg, wa, p),
        &mut h.env.sink,
        ws,
        h.ple.0,
        1,
        |_| h.ple.1,
        |_| 8,
    )
    .unwrap();
    h.env.assert_branches(
        0,
        "hc_input_mix qknorm_prope_kvwrite_with_idx real_ple_gate_conv_add",
        "",
    );
}
