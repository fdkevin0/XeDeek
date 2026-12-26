//! Offline [`RecordingComputeSink`] tests for [`super::GptOssTarget`].

use xedeek_core::arch::{EngineRoute, ModelPlan};
use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_l0::DeviceArena;

use crate::causal_target::ExpertQuant;
use crate::linear_dispatch::WeightQuant;
use crate::models::offline_harness::*;
use crate::EngineError;

use super::forward::{dispatch_gpt_oss_layers, GptOssStaticAddrs};
use super::*;

struct GptOssHarness {
    env: SyntheticModelHarness,
    cfg: ModelConfig,
    arenas: [DeviceArena; 3],
    ws: GptOssWsSlices,
    layers: Vec<GptOssLayer>,
    addrs: GptOssStaticAddrs,
}

impl GptOssHarness {
    fn open() -> Self {
        let mut env = SyntheticModelHarness::open();
        let mut cfg = base_cfg(ModelFamily::GptOssMoe, [2, 320, 256, 4, 2, 64, 256]);
        cfg.mixer.swa_window_size = 128;
        cfg.mixer.global_attn_stride = 2;
        cfg.moe.moe_intermediate_size = 256;
        cfg.moe.num_experts = 8;
        cfg.moe.num_experts_per_tok = 2;
        cfg.moe.swiglu_limit = 7.0;
        let plan = ModelPlan::from_config(&cfg).unwrap();
        assert_eq!(plan.route(), EngineRoute::GptOssSpecialized);
        let fp = 256usize.div_ceil(GPT_OSS_KV_PAGE_TOKENS);
        let sp = 640usize.div_ceil(GPT_OSS_KV_PAGE_TOKENS);
        let cap = (sp * GPT_OSS_KV_PAGE_TOKENS) as i32;
        let wins: Vec<_> = plan
            .layers
            .iter()
            .map(|l| gpt_oss_layer_window(l, cap).unwrap())
            .collect();

        let (ws_a, ws) = env.layout::<GptOssWsSlices>("ws", gpt_oss_ws_spec(&cfg, 384, 16));
        let (kv_a, kv_l) = env.layout_vec::<GptOssKvLayerSlices>(
            "kv",
            wins.iter().map(|&w| {
                let sc = if matches!(w, GptOssAttnWindow::Sliding { .. }) {
                    sp
                } else {
                    fp
                } * 2
                    * GPT_OSS_KV_PAGE_TOKENS;
                GptOssKvLayerSpec {
                    k_pages: sc * GPT_OSS_HEAD_DIM,
                    k_scales: sc * 2,
                    v_pages: sc * GPT_OSS_HEAD_DIM,
                    v_scales: sc * 2,
                }
            }),
        );
        let (qd, qkvd) = (cfg.q_dim() as usize, cfg.qkv_dim() as usize);
        let (q, eq) = (
            WeightQuant::Q8G128,
            (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
        );
        let mut w = env.weights();
        let layers = wins
            .into_iter()
            .zip(kv_l)
            .map(|(window, kv)| GptOssLayer {
                input_ln: w.s(),
                post_ln: w.s(),
                qkv: w.lin(q, qkvd, 384),
                qkv_bias: w.s(),
                o_proj: w.lin(q, 320, qd),
                o_bias: w.s(),
                sinks: w.s(),
                router_w: w.s(),
                router_bias: w.s(),
                experts: w.exp(eq, [8, 320, 256], false),
                experts_gu_bias: w.s(),
                experts_dn_bias: w.s(),
                window,
                kv,
            })
            .collect();
        let (rope_cos, rope_sin) = env.rope(256, GPT_OSS_HEAD_DIM, 2);
        let addrs = GptOssStaticAddrs {
            rope_cos,
            rope_sin,
            page_table: env.alloc("pt", (fp * 4) as u64),
            slot_table: env.alloc("st", 64),
        };
        Self {
            env,
            cfg,
            arenas: [w.arena, kv_a, ws_a],
            ws,
            layers,
            addrs,
        }
    }
    fn run(&mut self, m: usize, pos: usize) -> Result<(), EngineError> {
        let [wa, _, ws] = &mut self.arenas;
        let args = (&self.layers[..], &self.ws, self.addrs);
        dispatch_gpt_oss_layers(
            &self.env.catalog,
            &mut self.env.sink,
            &self.cfg,
            (wa, ws),
            args,
            (384, 16, m, pos),
        )
    }
}

#[test]
fn gpt_oss_decode_prefill_and_strict_boundaries() {
    let mut h = GptOssHarness::open();
    check_run!(
        h.env,
        h.run(1, 12),
        "gqa64_sink_decode moe_mxfp4_gate_up_swiglu_impl",
        "zero_pad_rows_f16"
    );
    check_run!(
        h.env,
        h.run(16, 0),
        "zero_pad_rows_f16 gqa64_sink_prefill moe_mxfp4_gate_up_swiglu_grouped",
        "gqa64_sink_decode"
    );
    assert_strict_boundaries!(h.env, h.arenas[2], h.ws.d_router_ids, h.run(1, 0), "");
}
