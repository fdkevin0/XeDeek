//! Offline [`RecordingComputeSink`] tests for `Qwen3Dense`, `Qwen38Dense`, and `HybridMoe`.

use xedeek_core::arch::{ChannelMixerSpec, ModelPlan, TokenMixerSpec};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{AttnGateType, ModelConfig, ModelFamily};
use xedeek_l0::{ComputeSink, DeviceArena};

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::gdn::gdn_slot_state_bytes;
use crate::kv::dc_box::{
    compact_sparse_page_table, select_pages_dual_channel, DcBoxConfig, DcBoxIndex,
};
use crate::kv::paged::{KvPageLayout, PagedKvLayer, PagedKvView, SparsePageDispatch};
use crate::kv::KV_PAGE_TOKENS;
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
    rope: [(u64, u64); crate::causal_target::MAX_VERIFY_M],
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
        let rope = [env.rope(256, rot, 4); crate::causal_target::MAX_VERIFY_M];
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
        self.run_with_sparse(m, mode, pass, None)
    }
    fn run_with_sparse(
        &mut self,
        m: usize,
        mode: PagedExecMode<'_>,
        pass: MoePass,
        sparse_decode: Option<&[Option<SparsePageDispatch>]>,
    ) -> Result<(), EngineError> {
        let [weight_arena, _, ws_arena] = &mut self.arenas;
        let mut ctx = PagedDispatchCtx {
            catalog: &self.env.catalog,
            cfg: &self.cfg,
            weight_arena,
            ws_arena,
            ws: &self.ws,
            nvfp4_seq: None,
            rope_addrs_per_slot: self.rope,
            kv: PagedKvView::from_parts(&self.kv_layers, &self.pt_addrs, self.kv_quant)
                .with_sparse_decode(sparse_decode),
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

fn build_dc_box_sparse_override(
    num_kv_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    pos_start: usize,
    dc_cfg: &DcBoxConfig,
    sparse_pt_addr: u64,
) -> Vec<Option<SparsePageDispatch>> {
    let total_tokens = pos_start + 1;
    let total_pages = total_tokens.div_ceil(KV_PAGE_TOKENS);
    let mut index =
        DcBoxIndex::new_gqa(num_kv_layers, num_kv_heads, head_dim, total_pages).unwrap();
    let full_pt: Vec<i32> = (0..total_pages as i32).collect();
    let mut q_heads = vec![0.0f32; num_kv_heads * head_dim];
    for (i, v) in q_heads.iter_mut().enumerate() {
        *v = if (i % 2) == 0 { 0.5 } else { -0.5 };
    }
    let mut out = vec![None; num_kv_layers * 2];
    if !dc_cfg.is_active(total_tokens) {
        return out;
    }
    for l in 0..num_kv_layers {
        for p in 0..total_pages {
            for kvh in 0..num_kv_heads {
                let mut keys = vec![0.02f32; KV_PAGE_TOKENS * head_dim];
                if p == 5 && kvh == 0 {
                    for d in 0..head_dim {
                        keys[d] = q_heads[d] * 4.0;
                    }
                }
                index.update_gqa_page(l, kvh, p, &keys).unwrap();
            }
        }
        let scores = index.score_gqa_pages(l, &q_heads, total_pages).unwrap();
        let selected = select_pages_dual_channel(&scores, total_pages, dc_cfg);
        assert!(selected.contains(&5), "DC-Box must recall needle page 5");
        let compacted = compact_sparse_page_table(&full_pt, &selected, pos_start, 1).unwrap();
        assert!(compacted.sparse_pos_start < pos_start);
        out[l * 2] = Some(SparsePageDispatch {
            page_table_addr: sparse_pt_addr,
            sparse_pos_start: compacted.sparse_pos_start as i32,
        });
    }
    out
}

fn pod_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn pod_i32(bytes: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn assert_gqa128_decode_pt_and_pos(
    env: &SyntheticModelHarness,
    start: usize,
    exp_write_pt: u64,
    exp_write_pos: i32,
    exp_read_pt: u64,
    exp_read_pos: i32,
) {
    let mut writes = 0usize;
    let mut reads = 0usize;
    for l in &env.sink.launches()[start..] {
        if l.kernel_name.contains("qknorm_rope_kvwrite") {
            let b = l.pod_bytes(0).unwrap();
            assert_eq!(
                pod_u64(
                    b,
                    core::mem::offset_of!(xedeek_l0::FusedQknormRopeKvwriteParams, page_table)
                ),
                exp_write_pt
            );
            assert_eq!(
                pod_i32(
                    b,
                    core::mem::offset_of!(xedeek_l0::FusedQknormRopeKvwriteParams, pos_start_imm)
                ),
                exp_write_pos
            );
            writes += 1;
        } else if l.kernel_name.contains("gqa_flash_decoding") {
            let b = l.pod_bytes(0).unwrap();
            assert_eq!(
                pod_u64(
                    b,
                    core::mem::offset_of!(xedeek_l0::GqaFlashDecodeParams, page_table)
                ),
                exp_read_pt
            );
            assert_eq!(
                pod_i32(
                    b,
                    core::mem::offset_of!(xedeek_l0::GqaFlashDecodeParams, pos_start_imm)
                ),
                exp_read_pos
            );
            reads += 1;
        }
    }
    assert!(writes > 0 && reads > 0);
}

fn assert_gqa256_decode_pt_and_pos(
    env: &SyntheticModelHarness,
    start: usize,
    exp_write_pt: u64,
    exp_write_pos: i32,
    exp_read_pt: u64,
    exp_read_pos: i32,
) {
    let mut writes = 0usize;
    let mut reads = 0usize;
    for l in &env.sink.launches()[start..] {
        if l.kernel_name.contains("qknorm_prope_kvwrite") {
            let b = l.pod_bytes(0).unwrap();
            assert_eq!(
                pod_u64(
                    b,
                    core::mem::offset_of!(xedeek_l0::QknormPropeKvwriteParams, page_table)
                ),
                exp_write_pt
            );
            assert_eq!(
                pod_i32(
                    b,
                    core::mem::offset_of!(xedeek_l0::QknormPropeKvwriteParams, pos_start_imm)
                ),
                exp_write_pos
            );
            writes += 1;
        } else if l.kernel_name.contains("gqa_decode_256") {
            let b = l.pod_bytes(0).unwrap();
            assert_eq!(
                pod_u64(
                    b,
                    core::mem::offset_of!(xedeek_l0::Gqa256Params, page_table)
                ),
                exp_read_pt
            );
            assert_eq!(
                pod_i32(
                    b,
                    core::mem::offset_of!(xedeek_l0::Gqa256Params, pos_start_imm)
                ),
                exp_read_pos
            );
            reads += 1;
        }
    }
    assert!(writes > 0 && reads > 0);
}

#[test]
fn paged_causal_dc_box_sparse_decode_gqa128_strict() {
    let mut h = PagedHarness::open(&base_cfg(
        ModelFamily::Qwen3Dense,
        [2, 512, 1024, 4, 2, 128, 1024],
    ));
    h.kv_quant = KvQuantMode::K8V4;
    let sparse_pt = h.env.alloc("sparse_pt", 64 * 4);
    let pos_long = 15 * KV_PAGE_TOKENS + 9;
    let dc_cfg = DcBoxConfig {
        min_context_tokens: 512,
        sink_pages: 1,
        local_window_pages: 2,
        top_k_ub: 2,
        top_k_mid: 1,
    };

    // Default disabled (`None`): full page table & true pos_start.
    let s0 = h.env.sink.launch_count();
    h.sgl(1, pos_long, MoePass::Decode).unwrap();
    assert_gqa128_decode_pt_and_pos(
        &h.env,
        s0,
        h.pt_addrs[0],
        pos_long as i32,
        h.pt_addrs[0],
        pos_long as i32,
    );

    // Opt-in below `min_context_tokens`: exact fallback to full page table.
    let pos_short = 3 * KV_PAGE_TOKENS + 5;
    let below = build_dc_box_sparse_override(2, 2, 128, pos_short, &dc_cfg, sparse_pt);
    let s1 = h.env.sink.launch_count();
    h.run_with_sparse(
        1,
        PagedExecMode::Single {
            slot: 0,
            pos_start: pos_short,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Decode,
        Some(&below),
    )
    .unwrap();
    assert_gqa128_decode_pt_and_pos(
        &h.env,
        s1,
        h.pt_addrs[0],
        pos_short as i32,
        h.pt_addrs[0],
        pos_short as i32,
    );

    // Opt-in above `min_context_tokens`: full KV write + compacted sparse FlashDecoding.
    let active = build_dc_box_sparse_override(2, 2, 128, pos_long, &dc_cfg, sparse_pt);
    let exp_sparse_pos = active[0].unwrap().sparse_pos_start;
    let s2 = h.env.sink.launch_count();
    h.run_with_sparse(
        1,
        PagedExecMode::Single {
            slot: 0,
            pos_start: pos_long,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Decode,
        Some(&active),
    )
    .unwrap();
    assert_gqa128_decode_pt_and_pos(
        &h.env,
        s2,
        h.pt_addrs[0],
        pos_long as i32,
        sparse_pt,
        exp_sparse_pos,
    );
}

#[test]
fn paged_causal_dc_box_sparse_decode_gqa256_strict() {
    let mut cfg256 = base_cfg(ModelFamily::Qwen38Dense, [2, 512, 1024, 4, 2, 256, 1024]);
    cfg256.mixer.full_attn_stride = 2;
    cfg256.mixer.partial_rotary_dim = 64;
    cfg256.mixer.has_qk_norm = true;
    cfg256.mixer.attn_gate_type = AttnGateType::Swish;
    cfg256.mixer.gdn_gate_type = AttnGateType::Swish;
    cfg256.mixer.gdn_num_k_heads = 4;
    cfg256.mixer.gdn_num_v_heads = 8;
    cfg256.mixer.gdn_head_dim = 128;
    cfg256.mixer.gdn_conv_k = 4;
    let mut h256 = PagedHarness::open(&cfg256);
    h256.kv_quant = KvQuantMode::K8V4;
    let sparse_pt256 = h256.env.alloc("sparse_pt_256", 64 * 4);
    let pos_long = 15 * KV_PAGE_TOKENS + 9;
    let dc_cfg = DcBoxConfig {
        min_context_tokens: 512,
        sink_pages: 1,
        local_window_pages: 2,
        top_k_ub: 2,
        top_k_mid: 1,
    };
    let active256 = build_dc_box_sparse_override(1, 2, 256, pos_long, &dc_cfg, sparse_pt256);
    let exp_pos256 = active256[0].unwrap().sparse_pos_start;
    let s3 = h256.env.sink.launch_count();
    h256.run_with_sparse(
        1,
        PagedExecMode::Single {
            slot: 0,
            pos_start: pos_long,
            capture_aux: false,
            record_replay: false,
        },
        MoePass::Decode,
        Some(&active256),
    )
    .unwrap();
    assert_gqa256_decode_pt_and_pos(
        &h256.env,
        s3,
        h256.pt_addrs[0],
        pos_long as i32,
        sparse_pt256,
        exp_pos256,
    );
}

fn collect_kvwrite_rope_addrs(
    env: &SyntheticModelHarness,
    start: usize,
    kernel_sub: &str,
    cos_off: usize,
    sin_off: usize,
) -> Vec<(u64, u64)> {
    env.sink.launches()[start..]
        .iter()
        .filter(|l| l.kernel_name.contains(kernel_sub))
        .map(|l| {
            let b = l.pod_bytes(0).unwrap();
            (pod_u64(b, cos_off), pod_u64(b, sin_off))
        })
        .collect()
}

#[test]
fn paged_causal_multimodal_1stream_and_per_slot_mrope_strict() {
    use crate::multimodal::{
        build_mrope_cos_sin_tables, overlay_multimodal_embeddings, MropeShape, MultimodalGeometry,
    };
    use xedeek_runtime::api::{MultimodalEmbedding, MultimodalPayload};

    // Verify Qwen3-VL contiguous [16, 24, 24] 1-stream M-RoPE table + embedding splice.
    let mm = MultimodalEmbedding {
        token_offset: 2,
        grid_thw: [1, 4, 4],
        content_hash: [0x5A; 16],
        payload: MultimodalPayload::Encoded(std::sync::Arc::from(vec![77u16; 4 * 512])),
    };
    let (cos_b, sin_b, delta) = build_mrope_cos_sin_tables(
        MropeShape {
            prompt_len: 8,
            cap_tokens: 16,
            half_rot: 64,
            rope_theta: 1_000_000.0,
            hidden_size: 512,
            geom: MultimodalGeometry {
                mrope_section: [16, 24, 24],
                mrope_interleaved: false,
                residual_streams: 1,
            },
        },
        std::slice::from_ref(&mm),
    )
    .expect("qwen3-vl mrope build");
    assert_eq!(
        (cos_b.len(), sin_b.len(), delta),
        (16 * 64 * 4, 16 * 64 * 4, -2)
    );
    let mut emb_buf = vec![11u16; 8 * 512];
    overlay_multimodal_embeddings(&[mm], 0, 8, 512, 1, bytemuck::cast_slice_mut(&mut emb_buf))
        .expect("1-stream splice");
    assert_eq!(
        (emb_buf[0], emb_buf[2 * 512], emb_buf[6 * 512]),
        (11, 77, 11)
    );

    // Verify per-slot RoPE dispatch on GQA-128 mixed batch (slot 0 multimodal vs slot 1 text).
    let mut h128 = PagedHarness::open(&base_cfg(
        ModelFamily::Qwen3Dense,
        [1, 512, 1024, 4, 2, 128, 256],
    ));
    let mm_rope0 = h128.env.rope(256, 128, 4);
    let base_rope1 = h128.rope[1];
    h128.rope[0] = mm_rope0;
    let s0 = h128.env.sink.launch_count();
    h128.run(
        2,
        PagedExecMode::Multi {
            slots: &[0, 1],
            positions: &[8, 24],
        },
        MoePass::Decode,
    )
    .expect("mixed GQA-128 batch");
    let got128 = collect_kvwrite_rope_addrs(
        &h128.env,
        s0,
        "qknorm_rope_kvwrite",
        core::mem::offset_of!(xedeek_l0::FusedQknormRopeKvwriteParams, rope_cos),
        core::mem::offset_of!(xedeek_l0::FusedQknormRopeKvwriteParams, rope_sin),
    );
    assert_eq!(got128, vec![mm_rope0, base_rope1]);

    // Verify per-slot RoPE dispatch on GDN+GQA-256 (Qwen3.5-VL) mixed batch.
    let mut cfg256 = base_cfg(ModelFamily::Qwen38Dense, [2, 512, 1024, 4, 2, 256, 256]);
    cfg256.mixer.full_attn_stride = 2;
    cfg256.mixer.partial_rotary_dim = 64;
    cfg256.mixer.has_qk_norm = true;
    cfg256.mixer.attn_gate_type = AttnGateType::Swish;
    cfg256.mixer.gdn_gate_type = AttnGateType::Swish;
    cfg256.mixer.gdn_num_k_heads = 4;
    cfg256.mixer.gdn_num_v_heads = 8;
    cfg256.mixer.gdn_head_dim = 128;
    cfg256.mixer.gdn_conv_k = 4;
    let mut h256 = PagedHarness::open(&cfg256);
    let mm_rope256 = h256.env.rope(256, 64, 4);
    let base_rope256 = h256.rope[1];
    h256.rope[0] = mm_rope256;
    let s1 = h256.env.sink.launch_count();
    h256.run(
        2,
        PagedExecMode::Multi {
            slots: &[0, 1],
            positions: &[6, 18],
        },
        MoePass::Decode,
    )
    .expect("mixed GQA-256 batch");
    let got256 = collect_kvwrite_rope_addrs(
        &h256.env,
        s1,
        "qknorm_prope_kvwrite",
        core::mem::offset_of!(xedeek_l0::QknormPropeKvwriteParams, rope_cos),
        core::mem::offset_of!(xedeek_l0::QknormPropeKvwriteParams, rope_sin),
    );
    assert_eq!(got256, vec![mm_rope256, base_rope256]);
}
