//! Offline [`RecordingComputeSink`] tests for `Qwen3Dense`, `Qwen38Dense`, and `HybridMoe`.

use xedeek_core::arch::{ChannelMixerSpec, ModelPlan, TokenMixerSpec};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{AttnGateType, ModelConfig, ModelFamily};
use xedeek_l0::{ComputeSink, DeviceArena};

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::gdn::gdn_slot_state_bytes;
use crate::kv::paged::{KvPageLayout, PagedKvLayer, PagedKvView};
use crate::linear_dispatch::WeightQuant;
use crate::model_loader::{DenseMlpWeights, QkvWeight};
use crate::models::offline_harness::*;
use crate::moe::{MoePass, RoutedStep};
use crate::EngineError;

use super::forward::dispatch_paged_layers;
use super::types::*;

struct ResidentSinkBackend<'a, S: ComputeSink + ?Sized>(&'a mut S, Option<&'a MoeState>);

impl<S: ComputeSink + ?Sized> PagedLayerBackend for ResidentSinkBackend<'_, S> {
    type Sink = S;
    fn compute_sink(&mut self) -> Result<&mut S, EngineError> {
        Ok(self.0)
    }
    fn exec_moe_layer(
        &mut self,
        ctx: &mut PagedDispatchCtx<'_>,
        s: &RoutedStep<'_>,
    ) -> Result<(), EngineError> {
        self.1
            .ok_or_else(|| EngineError::Runtime("missing moe".into()))?
            .dispatch(ctx.catalog, self.0, s)
    }
}

fn build_layer(
    w: &mut Bump,
    cfg: &ModelConfig,
    lp: &xedeek_core::arch::LayerPlan,
    idx: &mut [usize; 3],
) -> PagedLayerWeights {
    let (h, qd, qkvd, q) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        WeightQuant::W4A16G128,
    );
    let token = match lp.token_mixer {
        TokenMixerSpec::Gqa {
            head_dim,
            qk_norm,
            interleaved_q_gate,
            output_gate,
            ..
        } => {
            idx[0] += 1;
            let l = w.lin(q, qkvd, h);
            let qkv = QkvWeight {
                quant: q,
                w: l.w,
                s: l.s,
                bias: DevSlice::null(),
                gs: [1.0; 3],
            };
            let (kv_layer_idx, q_norm, k_norm, o_proj) =
                (idx[0] - 1, w.opt(qk_norm), w.opt(qk_norm), w.lin(q, h, qd));
            if head_dim == 128 {
                PagedTokenMixer::Gqa128 {
                    kv_layer_idx,
                    qkv,
                    q_norm,
                    k_norm,
                    o_proj,
                }
            } else {
                PagedTokenMixer::Gqa256Gated {
                    kv_layer_idx,
                    qkv,
                    gate: interleaved_q_gate.then(|| w.lin(q, qd, h)),
                    q_norm,
                    k_norm,
                    o_proj,
                    gate_type: output_gate,
                }
            }
        }
        TokenMixerSpec::Gdn { .. } => {
            idx[1] += 1;
            PagedTokenMixer::Gdn(w.gdn(idx[1] - 1, cfg, true))
        }
        ref other => panic!("unexpected mixer {other:?}"),
    };
    let channel = match lp.channel_mixer {
        ChannelMixerSpec::None => unreachable!(),
        ChannelMixerSpec::DenseMlp {
            intermediate_size, ..
        } => PagedChannelMixer::Dense {
            mlp: DenseMlpWeights {
                gate_up_quant: q,
                gate_up_w: w.s(),
                gate_up_s: w.s(),
                gate_up_gs: DevSlice::null(),
                down: w.lin(q, h, intermediate_size as usize),
            },
            inter: intermediate_size as i32,
        },
        ChannelMixerSpec::SparseMoe {
            num_experts,
            moe_intermediate_size,
            ..
        } => {
            idx[2] += 1;
            PagedChannelMixer::HybridMoe {
                moe_layer_idx: idx[2] - 1,
                router_w: w.s(),
                router_bias: DevSlice::null(),
                hot_experts: w.exp(
                    (ExpertQuant::W4A16G128, ExpertQuant::W4A16G128),
                    [num_experts as usize, h, moe_intermediate_size as usize],
                    false,
                ),
            }
        }
    };
    PagedLayerWeights {
        attn_norm: w.s(),
        token,
        mlp_norm: w.s(),
        channel,
    }
}

struct PagedHarness {
    env: SyntheticModelHarness,
    cfg: ModelConfig,
    arenas: [DeviceArena; 3],
    ws: PagedCausalWsSlices,
    kv_layers: Vec<PagedKvLayer>,
    pt_addrs: [u64; 2],
    kv_quant: KvQuantMode,
    rope: (u64, u64),
    gdn: ([u64; 2], [u64; 2]),
    layers: Vec<PagedLayerWeights>,
    moe: Option<MoeState>,
}

impl PagedHarness {
    fn open(raw_cfg: &ModelConfig) -> Self {
        let mut env = SyntheticModelHarness::open();
        let plan = ModelPlan::from_config(raw_cfg).unwrap();
        let (cfg, meta) = plan_to_paged_config(&plan).unwrap();
        let (ws_a, ws) = env.layout::<PagedCausalWsSlices>(
            "ws",
            paged_causal_ws_spec(&cfg, &meta, 16, PagedWsFlags::default()),
        );
        let mut w = env.weights();
        let mut idx = [0; 3];
        let layers = plan
            .layers
            .iter()
            .map(|lp| build_layer(&mut w, &cfg, lp, &mut idx))
            .collect();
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
        let gdn = if meta.num_gdn_layers == 0 {
            ([0; 2], [0; 2])
        } else {
            let (cb, rb) = gdn_slot_state_bytes(
                meta.num_gdn_layers,
                cfg.gdn_qkv_dim() as usize,
                cfg.mixer.gdn_num_v_heads as usize,
                cfg.mixer.gdn_head_dim as usize,
            );
            (env.alloc2("gc", cb as u64), env.alloc2("gr", rb as u64))
        };
        let moe = (meta.num_moe_layers > 0)
            .then(|| MoeState::new(&mut env, &cfg, meta.num_moe_layers, true));
        let rope = env.rope(256, rot, 4);
        Self {
            env,
            cfg,
            arenas: [w.arena, kv_b.arena, ws_a],
            ws,
            kv_layers,
            pt_addrs,
            kv_quant: KvQuantMode::Q8_0,
            rope,
            gdn,
            layers,
            moe,
        }
    }
    fn run(&mut self, m: usize, mode: PagedExecMode<'_>, pass: MoePass) -> Result<(), EngineError> {
        let [weight_arena, _, ws_arena] = &mut self.arenas;
        let mut ctx = PagedDispatchCtx {
            catalog: &self.env.catalog,
            cfg: &self.cfg,
            weight_arena,
            ws_arena,
            ws: &self.ws,
            nvfp4_seq: None,
            rope_addrs: self.rope,
            kv: PagedKvView::from_parts(&self.kv_layers, &self.pt_addrs, self.kv_quant),
            gdn_conv_addrs: &self.gdn.0,
            gdn_rec_addrs: &self.gdn.1,
            spec_rollback: None,
            moe_sc: paged_moe_scratch(&self.ws),
            moe_top_p: 1.0,
            moe_min_k: self.cfg.moe.num_experts_per_tok as i32,
        };
        dispatch_paged_layers(
            &self.layers,
            &mut ctx,
            &mut ResidentSinkBackend(&mut self.env.sink, self.moe.as_ref()),
            m,
            mode,
            pass,
        )
    }
    fn sgl(&mut self, m: usize, pos: usize, pass: MoePass) -> Result<(), EngineError> {
        self.run(
            m,
            PagedExecMode::Single {
                slot: 0,
                pos_start: pos,
                capture_aux: false,
                record_replay: false,
            },
            pass,
        )
    }
}

#[test]
fn qwen3_dense_modes_and_strict_boundaries() {
    let mut h = PagedHarness::open(&base_cfg(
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
        h.run(
            2,
            PagedExecMode::Multi {
                slots: &[0, 1],
                positions: &[8, 24]
            },
            MoePass::Decode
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
        h.arenas[2],
        h.ws.d_mlp_mid,
        h.sgl(1, 0, MoePass::Decode),
        ""
    );
}

#[test]
fn qwen38_dense_modes_strict() {
    let mut cfg = base_cfg(ModelFamily::Qwen38Dense, [2, 512, 1024, 4, 2, 256, 256]);
    cfg.mixer.full_attn_stride = 2;
    cfg.mixer.partial_rotary_dim = 64;
    cfg.mixer.has_qk_norm = true;
    cfg.mixer.attn_gate_type = AttnGateType::Swish;
    cfg.mixer.gdn_gate_type = AttnGateType::Swish;
    cfg.mixer.gdn_num_k_heads = 4;
    cfg.mixer.gdn_num_v_heads = 8;
    cfg.mixer.gdn_head_dim = 128;
    cfg.mixer.gdn_conv_k = 4;
    let mut h = PagedHarness::open(&cfg);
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
        h.run(
            2,
            PagedExecMode::Multi {
                slots: &[0, 1],
                positions: &[6, 18]
            },
            MoePass::Decode
        ),
        "gdn_conv1d_silu gdn_recurrent gqa_decode_256",
        ""
    );
}

#[test]
fn hybrid_moe_modes_strict() {
    let mut cfg = base_cfg(ModelFamily::HybridMoe, [2, 512, 512, 4, 2, 128, 256]);
    cfg.moe.moe_intermediate_size = 256;
    cfg.moe.num_experts = 16;
    cfg.moe.num_experts_per_tok = 4;
    cfg.moe.norm_topk_prob = true;
    cfg.moe.route_scale = 1.0;
    let mut h = PagedHarness::open(&cfg);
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
