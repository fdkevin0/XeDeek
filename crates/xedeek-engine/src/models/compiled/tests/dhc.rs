//! Offline [`RecordingComputeSink`] and planner/verify tests for DHC-4 / QSA-256 / PLE
//! inside [`super::super::CompiledEngine`].

use std::path::Path;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_gpu::{ComputeSink, DeviceArena, PagedKvBufs};
use xedeek_model_io::SafetensorsLoader;

use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant};
use crate::gdn::{
    dispatch_gdn_core, GdnDispatchEnv, GdnLayerWeights, GdnRecurrentMode, GdnStepArgs,
};
use crate::kv::paged::KvPageLayout;
use crate::kv::PrefillPlan;
use crate::linear_dispatch::WeightQuant;
use crate::model_loader::flash_budget::{BaseWsSlices, WorkspaceAllocConfig};
use crate::models::compiled::loader::dhc::{
    resolve_native_ple_proj_dtype, resolve_prefill_plan, validate_dhc_zero_host_kv,
};
use crate::models::compiled::ops::dhc::{
    dhc_mixer_fuses_hc, dispatch_hc_input_norm, dispatch_inject_hc_block,
    dispatch_linear_or_hc_inject, dispatch_resident_dhc_moe, DynamicHcDeviceWeights,
    HcLayerWeights, PackedMoeLayerWeights, PrefillParityMode,
};
use crate::models::compiled::ops::dhc_exec::should_use_lbl_window;
use crate::models::compiled::ops::mtp_verify::{supports_fused_verify_m1_4, GdnVerifyMode};
use crate::models::compiled::ops::qsa::{
    dispatch_dense_qsa_attn, dispatch_qsa_qkv_gate_idx, QsaLayerDeviceWeights,
};
use crate::models::compiled::{
    alias_dhc_workspace_phases, ChannelMixerWeights, CompiledLayerWeights, CompiledLoadOptions,
    CompiledWsSlices, TokenMixerWeights,
};
use crate::models::offline_harness::*;
use crate::moe::*;
use crate::ple::runtime::{dispatch_ple_gpu_kernels, DecodeSlotInput, PleGpuWeights, PleWsSlices};
use crate::EngineError;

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

fn build_dhc_layer(
    w: &mut Bump,
    cfg: &ModelConfig,
    is_gdn: bool,
    dhc: bool,
    idx: bool,
) -> (CompiledLayerWeights, [HcLayerWeights; 2]) {
    let q = WeightQuant::W4A16G128;
    let token_mixer = if is_gdn {
        TokenMixerWeights::Gdn(w.gdn(0, cfg, false))
    } else {
        let (qd, qkvd) = (cfg.q_dim() as usize, cfg.qkv_dim() as usize);
        let qkv = w.lin(q, qkvd + qd + usize::from(idx) * 640, 2048);
        TokenMixerWeights::Qsa(QsaLayerDeviceWeights {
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
    let lw = CompiledLayerWeights {
        token_mixer,
        channel_mixer: ChannelMixerWeights::PackedMoe(PackedMoeLayerWeights {
            router_w: w.s(),
            router_bias: w.s(),
            shared_expert: Some(SharedExpertWeights {
                gu_quant: sgu.quant,
                gu_w: sgu.w,
                gu_s: sgu.s,
                gu_gs: DevSlice::null(),
                dn: w.lin(q, 2048, 512),
                gate_w: w.s(),
            }),
            hot_experts: w.exp(
                (ExpertQuant::W3A16G64, ExpertQuant::W4A16G128),
                [16, 2048, 512],
                false,
            ),
        }),
    };
    (lw, [build_hc(w, dhc), build_hc(w, dhc)])
}

struct DhcHarness {
    env: SyntheticModelHarness,
    cfg: ModelConfig,
    arenas: [DeviceArena; 3],
    ws: CompiledWsSlices,
    ple: (PleGpuWeights, u64),
    moe: (u64, (u64, u64), (u64, u64)),
    kv: [PagedKvBufs; 2],
    gdn: ([u64; 2], [u64; 2]),
    qsa_idx: [DevSlice; 2],
    flags: (bool, bool),
}

impl DhcHarness {
    fn open(dhc: bool, idx: bool) -> (Self, Vec<CompiledLayerWeights>, Vec<[HcLayerWeights; 2]>) {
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
        let ws = alias_dhc_workspace_phases(&base_ws, dims);

        let mut w = env.weights();
        let (l0, h0) = build_dhc_layer(&mut w, &cfg, true, dhc, idx);
        let (l1, h1) = build_dhc_layer(&mut w, &cfg, false, dhc, idx);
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
            vec![l0, l1],
            vec![h0, h1],
        )
    }

    #[expect(clippy::too_many_lines, reason = "offline DHC layer loop harness")]
    fn run_layers(
        &mut self,
        layers: &[CompiledLayerWeights],
        hcs: &[[HcLayerWeights; 2]],
        slots: Option<&[DecodeSlotInput]>,
        (m, pos_start, prefill): (usize, usize, bool),
    ) -> Result<(), EngineError> {
        let is_batch = slots.is_some();
        let m = slots.map_or(m, <[DecodeSlotInput]>::len);
        let allow_fuse = !prefill && !is_batch;
        let rope = (self.ws.d_rope_cos.addr(), self.ws.d_rope_sin.addr());
        let [w_arena, _, ws_arena] = &mut self.arenas;
        for (l, (lw, [ahc, mhc])) in layers.iter().zip(hcs).enumerate() {
            dispatch_hc_input_norm(
                (&self.env.catalog, &self.cfg, w_arena, &self.ws),
                &mut self.env.sink,
                ws_arena,
                &ahc.dhc,
                (
                    ahc.hc_pre,
                    Some(ahc.hc_res),
                    ahc.norm,
                    self.ws.d_xhc,
                    self.ws.d_norm,
                ),
                m,
                true,
            )?;
            self.env.sink.append_barrier()?;
            let fuse = dhc_mixer_fuses_hc(&self.cfg, lw, allow_fuse);
            match &lw.token_mixer {
                TokenMixerWeights::Gdn(gdn) => {
                    let (cs, rs, ps): (Vec<u64>, Vec<u64>, Vec<i32>) = match slots {
                        Some(sl) => (
                            sl.iter().map(|x| self.gdn.0[x.slot_id]).collect(),
                            sl.iter().map(|x| self.gdn.1[x.slot_id]).collect(),
                            sl.iter().map(|x| x.pos as i32).collect(),
                        ),
                        None => (
                            vec![self.gdn.0[0]],
                            vec![self.gdn.1[0]],
                            vec![pos_start as i32],
                        ),
                    };
                    let mut env = GdnDispatchEnv {
                        catalog: &self.env.catalog,
                        cfg: &self.cfg,
                        weight_arena: w_arena,
                        ws_arena,
                        ws: [
                            self.ws.d_norm,
                            self.ws.d_gdn_qkv,
                            self.ws.d_gdn_qkv_conv,
                            self.ws.d_gdn_z,
                            self.ws.d_gdn_out,
                        ],
                        gate_type: self.cfg.effective_gdn_gate_type(),
                        profile_tags: None,
                    };
                    let rec_mode = if prefill && m > 1 {
                        GdnRecurrentMode::Chunked
                    } else {
                        GdnRecurrentMode::Standard
                    };
                    let sa = GdnStepArgs {
                        replay_qkv: None,
                        a_dst: self.ws.d_gdn_a.addr(),
                        b_dst: self.ws.d_gdn_b.addr(),
                        conv_states: &cs,
                        rec_states: &rs,
                        positions: &ps,
                        step_m: if is_batch { 1 } else { m as i32 },
                        use_fused_ab_conv: allow_fuse,
                        rec_mode,
                    };
                    let mi = dispatch_gdn_core(&mut env, &mut self.env.sink, gdn, sa)?;
                    self.env.sink.append_barrier()?;
                    dispatch_linear_or_hc_inject(
                        (&self.env.catalog, w_arena, ws_arena, &self.ws),
                        &mut self.env.sink,
                        self.ws.d_gdn_out,
                        &gdn.out,
                        mi,
                        (fuse, ahc.post_addr(self.ws.d_hc_post), ahc.post_stride()),
                    )?;
                }
                TokenMixerWeights::Qsa(qsa) => {
                    let (has_g, has_idx) = dispatch_qsa_qkv_gate_idx(
                        &self.env.catalog,
                        &mut self.env.sink,
                        &self.cfg,
                        w_arena,
                        ws_arena,
                        &self.ws,
                        qsa,
                        None,
                        m as i32,
                        false,
                    )?;
                    self.env.sink.append_barrier()?;
                    let strides = crate::models::compiled::ops::qsa::qsa_row_strides(&self.cfg);
                    if let Some(sl) = slots {
                        for (ri, s) in sl.iter().enumerate() {
                            if ri > 0 {
                                self.env.sink.append_barrier()?;
                            }
                            let addrs = crate::models::compiled::ops::qsa::qsa_row_addrs(
                                strides, &self.ws, has_g, None, ri,
                            );
                            dispatch_dense_qsa_attn(
                                (
                                    &self.env.catalog,
                                    &self.cfg,
                                    w_arena,
                                    &self.ws,
                                    KvQuantMode::Q8_0,
                                ),
                                &mut self.env.sink,
                                qsa,
                                addrs,
                                (self.qsa_idx[s.slot_id], self.kv[s.slot_id], rope),
                                (256, self.cfg.mixer.qsa_budget as usize, 1, s.pos as i32),
                                (has_idx, true),
                            )?;
                        }
                    } else {
                        let addrs = (
                            self.ws.d_qkv.addr(),
                            self.ws.d_q_rot.addr(),
                            has_g.then_some(self.ws.d_attn_gate.addr()),
                            self.ws.d_attn_out.addr(),
                            self.ws.d_qsa_idx_qk_f16.addr(),
                        );
                        dispatch_dense_qsa_attn(
                            (
                                &self.env.catalog,
                                &self.cfg,
                                w_arena,
                                &self.ws,
                                KvQuantMode::Q8_0,
                            ),
                            &mut self.env.sink,
                            qsa,
                            addrs,
                            (self.qsa_idx[0], self.kv[0], rope),
                            (
                                256,
                                self.cfg.mixer.qsa_budget as usize,
                                m as i32,
                                pos_start as i32,
                            ),
                            (has_idx, !prefill),
                        )?;
                    }
                    self.env.sink.append_barrier()?;
                    dispatch_linear_or_hc_inject(
                        (&self.env.catalog, w_arena, ws_arena, &self.ws),
                        &mut self.env.sink,
                        self.ws.d_attn_out,
                        &qsa.o_proj,
                        m as i32,
                        (fuse, ahc.post_addr(self.ws.d_hc_post), ahc.post_stride()),
                    )?;
                }
                _ => {}
            }
            if !fuse {
                self.env.sink.append_barrier()?;
                dispatch_inject_hc_block(
                    (&self.env.catalog, self.cfg.hidden_size as usize, &self.ws),
                    &mut self.env.sink,
                    ahc.dhc.active,
                    self.ws.d_mlp_out,
                    ahc.hc_post,
                    m,
                )?;
            }
            self.env.sink.append_barrier()?;
            dispatch_hc_input_norm(
                (&self.env.catalog, &self.cfg, w_arena, &self.ws),
                &mut self.env.sink,
                ws_arena,
                &mhc.dhc,
                (
                    mhc.hc_pre,
                    Some(mhc.hc_res),
                    mhc.norm,
                    self.ws.d_xhc,
                    self.ws.d_norm,
                ),
                m,
                true,
            )?;
            self.env.sink.append_barrier()?;
            let ChannelMixerWeights::PackedMoe(ref pm) = lw.channel_mixer else {
                unreachable!()
            };
            assert!(dispatch_resident_dhc_moe(
                (&self.env.catalog, &self.cfg, w_arena, ws_arena, &self.ws),
                &mut self.env.sink,
                mhc,
                pm,
                (
                    (ExpertQuant::W3A16G64, ExpertQuant::W4A16G128),
                    None,
                    0.0,
                    0
                ),
                (l, m, self.moe.0),
                Some(self.moe.1),
                self.moe.2,
                self.flags,
            )?);
            self.env.sink.append_barrier()?;
        }
        Ok(())
    }
}

fn write_st(path: &Path, header: &serde_json::Value, data_len: usize) {
    let hdr = serde_json::to_vec(header).unwrap();
    let mut out = vec![0u8; 8 + hdr.len() + data_len];
    out[..8].copy_from_slice(&(hdr.len() as u64).to_le_bytes());
    out[8..8 + hdr.len()].copy_from_slice(&hdr);
    std::fs::write(path, out).unwrap();
}

#[test]
fn qwen4_dhc_modes_and_strict_boundaries() {
    let (mut h, ls, hcs) = DhcHarness::open(true, false);
    check_run!(
        h.env,
        h.run_layers(&ls, &hcs, None, (1, 12, false)),
        "dhc4_fused gdn_recurrent_m1 gqa_decode_256_split",
        "hc_block_inject"
    );
    check_run!(
        h.env,
        h.run_layers(&ls, &hcs, None, (4, 16, false)),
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
        h.run_layers(&ls, &hcs, Some(&slots), (2, 0, false)),
        "gdn_conv1d_silu hc_block_inject batch_hot_meta",
        ""
    );
    check_run!(
        h.env,
        h.run_layers(&ls, &hcs, None, (16, 0, true)),
        "dhc_4stream_rmsnorm_inject_post gdn_chunked_prefill gqa_prefill_256",
        "dhc4_fused"
    );
    h.flags = (true, true);
    assert_strict_boundaries!(
        h.env,
        h.arenas[2],
        h.ws.d_xhc,
        h.run_layers(&ls, &hcs, None, (1, 0, false)),
        "gdn_ qknorm_ moe_"
    );
}

#[test]
fn static_hc_qsa_indexer_and_ple_gpu_kernels_strict() {
    let (mut h, ls, hcs) = DhcHarness::open(false, true);
    h.run_layers(&ls, &hcs, None, (1, 8, false)).unwrap();
    let p = PleWsSlices {
        ple_emb: h.ws.d_ple_emb,
        ple_key: h.ws.d_ple_key,
        ple_val: h.ws.d_ple_val,
        x_hc: h.ws.d_xhc,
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

#[test]
fn prefill_parity_mode_roundtrips_kebab_case() {
    assert_eq!(
        serde_json::to_string(&PrefillParityMode::Fast).unwrap(),
        "\"fast\""
    );
    assert_eq!(
        serde_json::to_string(&PrefillParityMode::StrictBitwise).unwrap(),
        "\"strict-bitwise\""
    );
    assert_eq!(
        serde_json::from_str::<PrefillParityMode>("\"fast\"").unwrap(),
        PrefillParityMode::Fast
    );
    assert_eq!(
        serde_json::from_str::<PrefillParityMode>("\"strict-bitwise\"").unwrap(),
        PrefillParityMode::StrictBitwise
    );
    assert!(serde_json::from_str::<PrefillParityMode>("\"StrictBitwise\"").is_err());
}

#[test]
fn should_use_lbl_window_skips_full_resident_and_preserves_cold_expert_lbl() {
    assert!(!should_use_lbl_window(4096, 512, 4096, true));
    assert!(should_use_lbl_window(4096, 512, 4096, false));
    assert!(!should_use_lbl_window(512, 512, 4096, false));
    assert!(!should_use_lbl_window(4096, 512, 512, false));
}

#[test]
fn native_ple_dtype_preserves_packed_and_uses_f16_for_floating_autoround() {
    let dir = tempfile::tempdir().unwrap();
    let st = dir.path().join("model.safetensors");
    write_st(
        &st,
        &serde_json::json!({
            "model.layers.1.ple.key_proj.weight": {"dtype": "BF16", "shape": [16, 128], "data_offsets": [0, 4096]},
            "model.layers.1.ple.value_proj.weight": {"dtype": "BF16", "shape": [16, 128], "data_offsets": [4096, 8192]},
        }),
        8192,
    );
    let ld = SafetensorsLoader::open(dir.path()).unwrap();
    assert_eq!(
        resolve_native_ple_proj_dtype(&ld, "model.layers.", 1, TensorDType::F16),
        TensorDType::F16
    );

    write_st(
        &st,
        &serde_json::json!({
            "model.layers.1.ple.key_proj.qweight": {"dtype": "I32", "shape": [16, 16], "data_offsets": [0, 1024]},
            "model.layers.1.ple.key_proj.scales": {"dtype": "F16", "shape": [1, 16], "data_offsets": [1024, 1056]},
            "model.layers.1.ple.value_proj.weight": {"dtype": "BF16", "shape": [16, 128], "data_offsets": [1056, 5152]},
        }),
        5152,
    );
    let ld = SafetensorsLoader::open(dir.path()).unwrap();
    assert_eq!(
        resolve_native_ple_proj_dtype(&ld, "model.layers.", 1, TensorDType::F16),
        TensorDType::F16
    );

    write_st(
        &st,
        &serde_json::json!({
            "model.layers.1.ple.key_proj.qweight": {"dtype": "I32", "shape": [16, 16], "data_offsets": [0, 1024]},
            "model.layers.1.ple.key_proj.scales": {"dtype": "F16", "shape": [1, 16], "data_offsets": [1024, 1056]},
            "model.layers.1.ple.value_proj.qweight": {"dtype": "I32", "shape": [16, 16], "data_offsets": [1056, 2080]},
            "model.layers.1.ple.value_proj.scales": {"dtype": "F16", "shape": [1, 16], "data_offsets": [2080, 2112]},
        }),
        2112,
    );
    let ld = SafetensorsLoader::open(dir.path()).unwrap();
    assert_eq!(
        resolve_native_ple_proj_dtype(&ld, "model.layers.", 1, TensorDType::F16),
        TensorDType::W4A16G128
    );
}

#[test]
fn resolve_prefill_plan_selects_chunked_for_fast_and_validates_strict_bitwise() {
    assert!(matches!(
        resolve_prefill_plan(PrefillParityMode::Fast, true, 1, PREFILL_CHUNK_M),
        Ok(PrefillPlan::Chunked(PREFILL_CHUNK_M))
    ));
    assert!(matches!(
        resolve_prefill_plan(PrefillParityMode::Fast, false, 4, 256),
        Ok(PrefillPlan::Chunked(256))
    ));
    assert!(matches!(
        resolve_prefill_plan(PrefillParityMode::StrictBitwise, true, 1, PREFILL_CHUNK_M),
        Ok(PrefillPlan::PageTail)
    ));

    let err_non_indirect =
        resolve_prefill_plan(PrefillParityMode::StrictBitwise, false, 1, PREFILL_CHUNK_M)
            .err()
            .expect("StrictBitwise must reject non-indirect configs");
    assert!(matches!(err_non_indirect, EngineError::InvalidInput(_)));
    assert!(err_non_indirect.to_string().contains("indirect=false"));

    let err_batch =
        resolve_prefill_plan(PrefillParityMode::StrictBitwise, true, 2, PREFILL_CHUNK_M)
            .err()
            .expect("StrictBitwise must reject max_batch_size > 1");
    assert!(matches!(err_batch, EngineError::InvalidInput(_)));
    assert!(err_batch.to_string().contains("max_batch_size=2"));

    let err_chunk = resolve_prefill_plan(PrefillParityMode::StrictBitwise, true, 1, 256)
        .err()
        .expect("StrictBitwise must reject non-512 prefill_chunk_m");
    assert!(matches!(err_chunk, EngineError::InvalidInput(_)));
    assert!(err_chunk.to_string().contains("prefill_chunk_m=256"));
}

#[test]
fn validate_dhc_zero_host_kv_enforces_spill_dir_and_batch_bounds() {
    let tmp = tempfile::tempdir().unwrap();
    assert!(validate_dhc_zero_host_kv(&CompiledLoadOptions::default())
        .unwrap()
        .is_none());

    let missing_dir = CompiledLoadOptions {
        zero_host_kv: true,
        kv_cache_dir: None,
        cold_expert_spill_dir: None,
        ..CompiledLoadOptions::default()
    };
    assert!(validate_dhc_zero_host_kv(&missing_dir).is_err());

    let multi_batch = CompiledLoadOptions {
        zero_host_kv: true,
        kv_cache_dir: Some(tmp.path().to_path_buf()),
        max_batch_size: 2,
        ..CompiledLoadOptions::default()
    };
    assert!(validate_dhc_zero_host_kv(&multi_batch).is_err());

    let valid = CompiledLoadOptions {
        zero_host_kv: true,
        kv_cache_dir: Some(tmp.path().to_path_buf()),
        max_batch_size: 1,
        ..CompiledLoadOptions::default()
    };
    assert_eq!(
        validate_dhc_zero_host_kv(&valid).unwrap(),
        Some(tmp.path().to_path_buf())
    );
}

#[test]
fn gdn_verify_mode_and_fused_verify_m_gates_cover_m1_through_m5() {
    assert_eq!(GdnVerifyMode::select(0, 2), GdnVerifyMode::Standard);
    assert_eq!(GdnVerifyMode::select(30, 1), GdnVerifyMode::Standard);
    assert_eq!(GdnVerifyMode::select(30, 2), GdnVerifyMode::PingPongM2);
    assert_eq!(GdnVerifyMode::select(30, 3), GdnVerifyMode::PingPongBatched);
    assert_eq!(GdnVerifyMode::select(30, 4), GdnVerifyMode::PingPongBatched);
    assert_eq!(GdnVerifyMode::select(30, 5), GdnVerifyMode::Standard);

    assert!(!supports_fused_verify_m1_4(0));
    assert!(supports_fused_verify_m1_4(1));
    assert!(supports_fused_verify_m1_4(2));
    assert!(supports_fused_verify_m1_4(3));
    assert!(supports_fused_verify_m1_4(4));
    assert!(!supports_fused_verify_m1_4(5));
}

fn synthetic_dhc_manifest(dir: &std::path::Path) -> xedeek_model_io::HfDirManifest {
    use xedeek_core::ModelFamily;
    use xedeek_model_io::prequant::PreQuantFormat;
    use xedeek_model_io::{HfDirManifest, HfDynamicHcMeta, MoeQuantMode};

    let mut cfg = base_cfg(ModelFamily::FlashNextMoe, [1, 128, 128, 2, 1, 64, 16]);
    cfg.moe.num_experts = 1;
    HfDirManifest {
        model_dir: dir.to_path_buf(),
        config: cfg,
        family: ModelFamily::FlashNextMoe,
        draft_family: None,
        dflash2: None,
        prequant: PreQuantFormat::AutoRound,
        moe_quant: MoeQuantMode::W3GuW4Dn,
        lm_head_dtype: TensorDType::Q8_0,
        gu_dtype: TensorDType::W3A16G64,
        dn_dtype: TensorDType::W4A16G128,
        fp8_block_size: (128, 128),
        layer_prefix: "model.layers.".into(),
        has_vision: false,
        has_embedded_mtp: false,
        has_real_ple: false,
        ple_meta: None,
        layer_dhc: vec![Some(HfDynamicHcMeta {
            dtype: TensorDType::Q8_0,
            lowrank: 64,
            up_k_pad: 128,
            has_inject: false,
        })],
        layer_mlp_dhc: Vec::new(),
        final_dhc: None,
        total_safetensors_bytes: 0,
        draft_reserve_bytes: 0,
        fingerprint: "test-fp".into(),
    }
}

#[test]
fn prepare_native_manifest_keeps_float_under_auto_and_gates_native_experts() {
    use xedeek_core::model_registry::WeightPrecision;

    use super::super::loader::dhc::{format_dhc_weight_precision, prepare_native_manifest};

    let opts = |weight_precision| CompiledLoadOptions {
        weight_precision,
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    write_st(
        &dir.path().join("model.safetensors"),
        &serde_json::json!({
            "lm_head.weight": {"dtype": "BF16", "shape": [16, 128], "data_offsets": [0, 4096]},
            "model.layers.0.mlp.experts.0.gate_proj.qweight": {"dtype": "I32", "shape": [16, 16], "data_offsets": [4096, 5120]},
            "model.layers.0.mlp.experts.0.gate_proj.scales": {"dtype": "F16", "shape": [1, 16], "data_offsets": [5120, 5152]},
            "model.layers.0.mlp.experts.0.up_proj.qweight": {"dtype": "I32", "shape": [16, 16], "data_offsets": [5152, 6176]},
            "model.layers.0.mlp.experts.0.up_proj.scales": {"dtype": "F16", "shape": [1, 16], "data_offsets": [6176, 6208]},
            "model.layers.0.mlp.experts.0.down_proj.qweight": {"dtype": "I32", "shape": [16, 16], "data_offsets": [6208, 7232]},
            "model.layers.0.mlp.experts.0.down_proj.scales": {"dtype": "F16", "shape": [1, 16], "data_offsets": [7232, 7264]},
        }),
        7264,
    );
    let ld_packed = xedeek_model_io::CheckpointSource::Safetensors(
        SafetensorsLoader::open(dir.path()).unwrap(),
    );
    let base_man = synthetic_dhc_manifest(dir.path());

    let fmt_wp = |ld, man, fb, wp| format_dhc_weight_precision(ld, man, "lm_head", fb, wp);

    let mut auto_man = base_man.clone();
    let auto_fb =
        prepare_native_manifest(&mut auto_man, &ld_packed, &opts(WeightPrecision::Auto)).unwrap();
    assert_eq!(
        (auto_fb, auto_man.lm_head_dtype),
        (TensorDType::F16, TensorDType::F16)
    );
    assert_eq!(auto_man.layer_dhc[0].unwrap().dtype, TensorDType::F16);
    assert_eq!(
        fmt_wp(&ld_packed, &auto_man, auto_fb, WeightPrecision::Auto),
        "native (W3A16/W4A16)"
    );

    let mut w4_dhc_man = auto_man.clone();
    w4_dhc_man.layer_dhc[0].as_mut().unwrap().dtype = TensorDType::W4A16G128;
    assert_eq!(
        fmt_wp(&ld_packed, &w4_dhc_man, auto_fb, WeightPrecision::Auto),
        "native (W3A16/W4A16)"
    );

    let mut w4_man = base_man.clone();
    let w4_fb =
        prepare_native_manifest(&mut w4_man, &ld_packed, &opts(WeightPrecision::W4)).unwrap();
    assert_eq!(
        (w4_fb, w4_man.lm_head_dtype),
        (TensorDType::W4A16G128, TensorDType::Q8_0)
    );
    assert!(fmt_wp(&ld_packed, &w4_man, w4_fb, WeightPrecision::W4).contains("[online RTN:"));

    let float_dir = tempfile::tempdir().unwrap();
    write_st(
        &float_dir.path().join("model.safetensors"),
        &serde_json::json!({
            "lm_head.weight": {"dtype": "BF16", "shape": [16, 128], "data_offsets": [0, 4096]},
            "model.layers.0.mlp.experts.0.gate_proj.weight": {"dtype": "BF16", "shape": [16, 128], "data_offsets": [4096, 8192]},
        }),
        8192,
    );
    let ld_float = xedeek_model_io::CheckpointSource::Safetensors(
        SafetensorsLoader::open(float_dir.path()).unwrap(),
    );
    assert!(prepare_native_manifest(
        &mut base_man.clone(),
        &ld_float,
        &opts(WeightPrecision::Native),
    )
    .is_err());

    let mut auto_float = base_man;
    let afb =
        prepare_native_manifest(&mut auto_float, &ld_float, &opts(WeightPrecision::Auto)).unwrap();
    let auto_float_label = fmt_wp(&ld_float, &auto_float, afb, WeightPrecision::Auto);
    assert!(auto_float_label.contains("[online RTN:") && auto_float_label.contains("experts"));
}

#[test]
fn modelopt_mixed_precision_auto_native_budget_and_disclosure() {
    use xedeek_core::model_registry::WeightPrecision;

    use crate::model_loader::flash_budget::{estimate_vram_budget_slots, VramBudgetParams};
    use crate::models::compiled::loader::dhc::{
        format_dhc_weight_precision, prepare_native_manifest, probe_dhc_dense_proj_dtype,
    };
    use crate::policy::VRAM_MIB;

    let dir = tempfile::tempdir().unwrap();
    write_st(
        &dir.path().join("model.safetensors"),
        &serde_json::json!({
            "lm_head.weight": {"dtype": "F8_E4M3", "shape": [16, 128], "data_offsets": [0, 2048]},
            "lm_head.weight_scale": {"dtype": "U8", "shape": [16, 4], "data_offsets": [2048, 2112]},
            "model.layers.0.linear_attn.in_proj_qkv.weight": {"dtype": "F8_E4M3", "shape": [16, 128], "data_offsets": [2112, 4160]},
            "model.layers.0.linear_attn.in_proj_qkv.weight_scale": {"dtype": "U8", "shape": [16, 4], "data_offsets": [4160, 4224]},
            "model.layers.0.mlp.shared_expert.gate_proj.weight": {"dtype": "F8_E4M3", "shape": [16, 128], "data_offsets": [4224, 6272]},
            "model.layers.0.mlp.shared_expert.gate_proj.weight_scale": {"dtype": "U8", "shape": [16, 4], "data_offsets": [6272, 6336]},
            "model.layers.0.mlp.experts.0.gate_proj.weight": {"dtype": "U8", "shape": [16, 64], "data_offsets": [6336, 7360]},
            "model.layers.0.mlp.experts.0.gate_proj.weight_scale": {"dtype": "F8_E4M3", "shape": [16, 8], "data_offsets": [7360, 7488]},
            "model.layers.0.mlp.experts.0.gate_proj.weight_scale_2": {"dtype": "F32", "shape": [], "data_offsets": [7488, 7492]},
            "model.layers.0.mlp.experts.0.up_proj.weight": {"dtype": "U8", "shape": [16, 64], "data_offsets": [7492, 8516]},
            "model.layers.0.mlp.experts.0.up_proj.weight_scale": {"dtype": "F8_E4M3", "shape": [16, 8], "data_offsets": [8516, 8644]},
            "model.layers.0.mlp.experts.0.up_proj.weight_scale_2": {"dtype": "F32", "shape": [], "data_offsets": [8644, 8648]},
            "model.layers.0.mlp.experts.0.down_proj.weight": {"dtype": "U8", "shape": [16, 64], "data_offsets": [8648, 9672]},
            "model.layers.0.mlp.experts.0.down_proj.weight_scale": {"dtype": "F8_E4M3", "shape": [16, 8], "data_offsets": [9672, 9800]},
            "model.layers.0.mlp.experts.0.down_proj.weight_scale_2": {"dtype": "F32", "shape": [], "data_offsets": [9800, 9804]}
        }),
        9804,
    );
    let src = xedeek_model_io::CheckpointSource::Safetensors(
        SafetensorsLoader::open(dir.path()).unwrap(),
    );
    let mut base_man = synthetic_dhc_manifest(dir.path());
    (base_man.gu_dtype, base_man.dn_dtype) = (TensorDType::Nvfp4G16, TensorDType::Nvfp4G16);

    let opts = |weight_precision| CompiledLoadOptions {
        weight_precision,
        ..Default::default()
    };

    let fmt_wp = |m: &_, fb, wp| format_dhc_weight_precision(&src, m, "lm_head", fb, wp);
    let mut auto_man = base_man.clone();
    let auto_fb =
        prepare_native_manifest(&mut auto_man, &src, &opts(WeightPrecision::Auto)).unwrap();
    assert_eq!(
        (
            auto_fb,
            auto_man.lm_head_dtype,
            auto_man.layer_dhc[0].unwrap().dtype
        ),
        (TensorDType::F16, TensorDType::Q8_0, TensorDType::F16)
    );
    let st = src.as_safetensors().unwrap();
    assert_eq!(
        probe_dhc_dense_proj_dtype(st, &auto_man.layer_prefix, auto_fb),
        TensorDType::Q8_0
    );
    assert_eq!(
        fmt_wp(&auto_man, auto_fb, WeightPrecision::Auto),
        "native (NVFP4_G16+MXFP8)"
    );

    let mut native_man = base_man.clone();
    let native_fb =
        prepare_native_manifest(&mut native_man, &src, &opts(WeightPrecision::Native)).unwrap();
    assert_eq!(
        fmt_wp(&native_man, native_fb, WeightPrecision::Native),
        "native (NVFP4_G16+MXFP8)"
    );

    let mut w4_man = base_man;
    let w4_fb = prepare_native_manifest(&mut w4_man, &src, &opts(WeightPrecision::W4)).unwrap();
    assert!(fmt_wp(&w4_man, w4_fb, WeightPrecision::W4).contains("[online RTN:"));

    // Qwen4-35B-A3B ModelOpt MIXED_PRECISION VRAM budget on 16 GiB Arc A770:
    // ~75-85% hot NVFP4_G16 experts resident in VRAM, ~15-25% cold offloaded to CPU NVFP4_G16.
    let mut cfg = ModelConfig::qwen4_35b_a3b();
    cfg.normalize_active_vocab();
    let cap = 15_744 * VRAM_MIB;
    let bp = VramBudgetParams {
        max_ctx: 8_192,
        lm_head_quant: WeightQuant::Q8G128,
        has_dynamic_hc: true,
        dhc_quant: WeightQuant::F16,
        dhc_lowrank: 256,
        dhc_up_k_pad: 256,
        ple_mode: true,
        ple_proj_quant: WeightQuant::F16,
        host_sparse_kv: false,
        effective_vram_cap_bytes: cap,
        dhc_weights_bytes_override: None,
        gu_dtype: TensorDType::Nvfp4G16,
        dn_dtype: TensorDType::Nvfp4G16,
    };
    let est = estimate_vram_budget_slots(&cfg, &bp, 1, WeightQuant::Q8G128).unwrap();
    assert!(
        (175..=220).contains(&est.recommended_hot_cap),
        "expected ~75-85% hot NVFP4 experts (175..=220 of 256), got {}",
        est.recommended_hot_cap
    );
    assert!(
        est.fixed_vram_bytes + est.recommended_hot_cap * est.expert_slot_bytes_all_layers <= cap
    );
}

fn build_modelopt_q8_nvfp4_layers(
    h: &mut DhcHarness,
    hcs: &mut [[HcLayerWeights; 2]],
) -> (
    GdnLayerWeights,
    QsaLayerDeviceWeights,
    PackedMoeLayerWeights,
    PackedMoeLayerWeights,
) {
    let mut w = h.env.weights();
    let (q8, f16) = (WeightQuant::Q8G128, WeightQuant::F16);
    let nv = (ExpertQuant::Nvfp4G16, ExpertQuant::Nvfp4G16);
    let f16_hc = |w: &mut Bump| HcLayerWeights {
        norm: w.s(),
        hc_pre: w.s(),
        hc_post: w.s(),
        hc_res: w.s(),
        dhc: DynamicHcDeviceWeights {
            active: true,
            quant: f16,
            hc_norm: w.s(),
            down: w.lin(f16, 64, 8192),
            up: w.lin(f16, 8192, 64),
            inject_w: w.s(),
            lowrank: 64,
            up_k_pad: 64,
        },
    };
    let make_moe = |w: &mut Bump| {
        let sgu = w.lin(q8, 1024, 2048);
        PackedMoeLayerWeights {
            router_w: w.s(),
            router_bias: w.s(),
            shared_expert: Some(SharedExpertWeights {
                gu_quant: q8,
                gu_w: sgu.w,
                gu_s: sgu.s,
                gu_gs: DevSlice::null(),
                dn: w.lin(q8, 2048, 512),
                gate_w: w.s(),
            }),
            hot_experts: w.exp(nv, [16, 2048, 512], false),
        }
    };
    hcs[0] = [f16_hc(&mut w), f16_hc(&mut w)];
    hcs[1] = [f16_hc(&mut w), f16_hc(&mut w)];

    let mut gdn0 = w.gdn(0, &h.cfg, false);
    gdn0.qkv = w.lin(q8, h.cfg.gdn_qkv_dim() as usize, 2048);
    gdn0.z = Some(w.lin(q8, h.cfg.gdn_v_dim() as usize, 2048));
    gdn0.out = w.lin(q8, 2048, h.cfg.gdn_v_dim() as usize);
    let pm0 = make_moe(&mut w);

    let (qd, qkvd) = (h.cfg.q_dim() as usize, h.cfg.qkv_dim() as usize);
    let (qkv1, gate1, idx1) = (
        w.lin(q8, qkvd, 2048),
        w.lin(q8, qd, 2048),
        w.lin(q8, 640, 2048),
    );
    let qsa1 = QsaLayerDeviceWeights {
        qsa_idx: 0,
        qkv_quant: q8,
        qkv_w: qkv1.w,
        qkv_s: qkv1.s,
        qkv_gs: [1.0; 3],
        gate_quant: q8,
        gate_w: gate1.w,
        gate_s: gate1.s,
        gate_gs: 1.0,
        gate_concat: false,
        idx_qk_quant: q8,
        idx_qk_w: idx1.w,
        idx_qk_s: idx1.s,
        idx_qk_gs: 1.0,
        idx_concat: false,
        idx_q_norm: w.s(),
        idx_k_norm: w.s(),
        idx_wt: w.s(),
        q_norm: w.s(),
        k_norm: w.s(),
        o_proj: w.lin(q8, 2048, qd),
    };
    let pm1 = make_moe(&mut w);
    h.arenas[0] = w.arena;
    (gdn0, qsa1, pm0, pm1)
}

#[test]
fn qwen4_dhc_modelopt_q8_dense_nvfp4_experts_strict_recording_sink() {
    let (mut h, _ls, mut hcs) = DhcHarness::open(true, true);
    let (gdn_w, qsa_w, pm0, pm1) = build_modelopt_q8_nvfp4_layers(&mut h, &mut hcs);
    let nv = (ExpertQuant::Nvfp4G16, ExpertQuant::Nvfp4G16);
    let [w_arena, _, ws_arena] = &mut h.arenas;

    dispatch_hc_input_norm(
        (&h.env.catalog, &h.cfg, w_arena, &h.ws),
        &mut h.env.sink,
        ws_arena,
        &hcs[0][0].dhc,
        (
            hcs[0][0].hc_pre,
            Some(hcs[0][0].hc_res),
            hcs[0][0].norm,
            h.ws.d_xhc,
            h.ws.d_norm,
        ),
        1,
        true,
    )
    .unwrap();
    h.env.sink.append_barrier().unwrap();
    let mut gdn_env = GdnDispatchEnv {
        catalog: &h.env.catalog,
        cfg: &h.cfg,
        weight_arena: w_arena,
        ws_arena,
        ws: [
            h.ws.d_norm,
            h.ws.d_gdn_qkv,
            h.ws.d_gdn_qkv_conv,
            h.ws.d_gdn_z,
            h.ws.d_gdn_out,
        ],
        gate_type: h.cfg.effective_gdn_gate_type(),
        profile_tags: None,
    };
    let gdn_sa = GdnStepArgs {
        replay_qkv: None,
        a_dst: h.ws.d_gdn_a.addr(),
        b_dst: h.ws.d_gdn_b.addr(),
        conv_states: &[h.gdn.0[0]],
        rec_states: &[h.gdn.1[0]],
        positions: &[4],
        step_m: 1,
        use_fused_ab_conv: true,
        rec_mode: GdnRecurrentMode::Standard,
    };
    dispatch_gdn_core(&mut gdn_env, &mut h.env.sink, &gdn_w, gdn_sa).unwrap();
    h.env.sink.append_barrier().unwrap();
    assert!(dispatch_resident_dhc_moe(
        (&h.env.catalog, &h.cfg, w_arena, ws_arena, &h.ws),
        &mut h.env.sink,
        &hcs[0][1],
        &pm0,
        (nv, None, 0.0, 0),
        (0, 1, h.moe.0),
        Some(h.moe.1),
        h.moe.2,
        (true, false),
    )
    .unwrap());
    h.env.sink.append_barrier().unwrap();
    dispatch_qsa_qkv_gate_idx(
        &h.env.catalog,
        &mut h.env.sink,
        &h.cfg,
        w_arena,
        ws_arena,
        &h.ws,
        &qsa_w,
        None,
        4,
        false,
    )
    .unwrap();
    h.env.sink.append_barrier().unwrap();
    assert!(dispatch_resident_dhc_moe(
        (&h.env.catalog, &h.cfg, w_arena, ws_arena, &h.ws),
        &mut h.env.sink,
        &hcs[1][1],
        &pm1,
        (nv, None, 0.0, 0),
        (1, 4, h.moe.0),
        Some(h.moe.1),
        h.moe.2,
        (true, false),
    )
    .unwrap());
    h.env.assert_branches(
        0,
        "dhc_4stream_rmsnorm_inject_post q8_g128_linear_f16 q8_g128_gate_up_silu_f16 moe_nvfp4_gate_up_swiglu moe_nvfp4_down_accum moe_nvfp4_gate_up_swiglu_grouped moe_nvfp4_down_grouped_xmx_stage1 hc_dual_block_inject",
        "w4a16_linear_split dhc4_fused",
    );
}

fn write_minimal_qwen4_gguf(path: &std::path::Path, exp_dt: xedeek_model_io::gguf::GgmlType) {
    use xedeek_model_io::gguf::GgmlType;

    let mut kv_buf = Vec::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let mut kv_count = 0u64;
    push_str(&mut kv_buf, "general.architecture");
    kv_buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut kv_buf, "qwen4exp");
    kv_count += 1;
    let mut add_u32 = |k: &str, v: u32| {
        push_str(&mut kv_buf, k);
        kv_buf.extend_from_slice(&4u32.to_le_bytes());
        kv_buf.extend_from_slice(&v.to_le_bytes());
        kv_count += 1;
    };
    add_u32("qwen4exp.block_count", 4);
    add_u32("qwen4exp.context_length", 32768);
    add_u32("qwen4exp.embedding_length", 256);
    add_u32("qwen4exp.attention.head_count", 4);
    add_u32("qwen4exp.attention.head_count_kv", 2);
    add_u32("qwen4exp.attention.key_length", 256);
    add_u32("qwen4exp.attention.value_length", 256);
    add_u32("qwen4exp.rope.dimension_count", 64);
    add_u32("qwen4exp.full_attention_interval", 4);
    add_u32("qwen4exp.ssm.conv_kernel", 4);
    add_u32("qwen4exp.ssm.state_size", 128);
    add_u32("qwen4exp.ssm.group_count", 2);
    add_u32("qwen4exp.ssm.time_step_rank", 4);
    add_u32("qwen4exp.ssm.inner_size", 512);
    add_u32("qwen4exp.hyper_connection.count", 4);
    add_u32("qwen4exp.hyper_connection.low_rank", 256);
    add_u32("qwen4exp.expert_count", 2);
    add_u32("qwen4exp.expert_used_count", 2);
    add_u32("qwen4exp.expert_feed_forward_length", 256);
    add_u32("qwen4exp.expert_shared_feed_forward_length", 256);

    let mut tensors: Vec<(String, Vec<u64>, GgmlType)> = vec![
        ("token_embd.weight".into(), vec![256, 64], GgmlType::Q8_0),
        ("output.weight".into(), vec![256, 64], GgmlType::Q5_K),
        ("output_hc_norm.weight".into(), vec![1024], GgmlType::F32),
        (
            "output_hc_down.weight".into(),
            vec![1024, 256],
            GgmlType::BF16,
        ),
        (
            "output_hc_up.weight".into(),
            vec![256, 1024],
            GgmlType::BF16,
        ),
    ];
    for l in 0..4 {
        tensors.push((
            format!("blk.{l}.ffn_gate_exps.weight"),
            vec![256, 256, 2],
            exp_dt,
        ));
        tensors.push((
            format!("blk.{l}.ffn_up_exps.weight"),
            vec![256, 256, 2],
            exp_dt,
        ));
        tensors.push((
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![256, 256, 2],
            exp_dt,
        ));
    }
    let mut t_buf = Vec::new();
    let mut off = 0u64;
    let mut data = Vec::new();
    for (name, dims, gt) in &tensors {
        let off_aligned = off.next_multiple_of(32);
        data.resize(off_aligned as usize, 0);
        push_str(&mut t_buf, name);
        t_buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            t_buf.extend_from_slice(&d.to_le_bytes());
        }
        t_buf.extend_from_slice(&(*gt as u32).to_le_bytes());
        t_buf.extend_from_slice(&off_aligned.to_le_bytes());
        let rows: u64 = dims[1..].iter().product::<u64>().max(1);
        let blen = gt.row_bytes(dims[0], name).unwrap() * rows;
        data.resize((off_aligned + blen) as usize, 0);
        off = off_aligned + blen;
    }
    let mut file = Vec::new();
    file.extend_from_slice(b"GGUF");
    file.extend_from_slice(&3u32.to_le_bytes());
    file.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    file.extend_from_slice(&kv_count.to_le_bytes());
    file.extend_from_slice(&kv_buf);
    file.extend_from_slice(&t_buf);
    let pad = (32 - (file.len() % 32)) % 32;
    file.resize(file.len() + pad, 0);
    file.extend_from_slice(&data);
    std::fs::write(path, file).unwrap();
}

#[test]
fn qwen4exp_gguf_compiled_plan_vram_budget_and_native_precision_disclosure() {
    use xedeek_core::arch::{EngineRoute, ModelPlan};
    use xedeek_core::model_registry::WeightPrecision;
    use xedeek_model_io::gguf::GgmlType;

    use super::super::loader::dhc::{format_dhc_weight_precision, prepare_native_manifest};
    use crate::compiled::{CompiledProgram, LowerConfig};
    use crate::model_loader::flash_budget::{estimate_vram_budget_slots, VramBudgetParams};

    // 1. Offline CompiledProgram + StateLayout + 16 GB A770 VRAM budget for Qwen4-35B-A3B 3-bit GGUF
    let mut q4_35b = ModelConfig::qwen38_flash_next();
    q4_35b.num_hidden_layers = 40;
    q4_35b.hidden_size = 2048;
    q4_35b.num_attention_heads = 16;
    q4_35b.num_key_value_heads = 2;
    q4_35b.head_dim = 256;
    q4_35b.vocab_size = 248_320;
    q4_35b.active_lm_head_vocab = 248_320;
    q4_35b.moe.num_experts = 256;
    q4_35b.moe.num_experts_per_tok = 8;
    q4_35b.moe.moe_intermediate_size = 512;
    q4_35b.moe.shared_inter = 512;
    q4_35b.mixer.gdn_num_k_heads = 16;
    q4_35b.mixer.gdn_num_v_heads = 32;
    q4_35b.mixer.gdn_head_dim = 128;
    q4_35b.residual.hc_lowrank = 256;
    q4_35b.residual.ple_dim = 128;

    let plan = ModelPlan::from_config(&q4_35b).unwrap();
    let lcfg = LowerConfig {
        pad_k: q4_35b.hidden_size as usize,
        swa_ring_cap: 0,
        kv_quant: xedeek_core::quant::kv_q4::KvQuantMode::Q8_0,
        use_gpt_oss_swiglu: false,
    };
    let prog = CompiledProgram::compile(&plan, &lcfg).unwrap();
    assert_eq!(plan.route(), EngineRoute::Compiled);
    assert_eq!(plan.layers.len(), 40);
    assert!(prog.is_dhc() && prog.num_visits() == 40);

    let cap_15_4g = 15_744 * 1024 * 1024;
    let bp = VramBudgetParams {
        max_ctx: 8192,
        lm_head_quant: WeightQuant::Q8G128,
        gu_dtype: TensorDType::W3A16G64,
        dn_dtype: TensorDType::W3A16G64,
        has_dynamic_hc: true,
        dhc_quant: WeightQuant::F16,
        dhc_lowrank: 256,
        dhc_up_k_pad: 256,
        ple_mode: true,
        ple_proj_quant: WeightQuant::Q8G128,
        host_sparse_kv: false,
        effective_vram_cap_bytes: cap_15_4g,
        dhc_weights_bytes_override: None,
    };
    let est = estimate_vram_budget_slots(&q4_35b, &bp, 1, WeightQuant::Q8G128).unwrap();
    assert_eq!(est.recommended_hot_cap, 256);
    assert!(est.fixed_vram_bytes + 256 * est.expert_slot_bytes_all_layers <= cap_15_4g);

    // 2. Native precision disclosure & gate on synthetic Qwen4 GGUF (`Q3_K` vs unquantized `BF16`)
    let dir = tempfile::tempdir().unwrap();
    let q3_path = dir.path().join("qwen4_q3k.gguf");
    write_minimal_qwen4_gguf(&q3_path, GgmlType::Q3_K);
    let mut man_q3 = xedeek_model_io::inspect_model_path(&q3_path).unwrap();
    let src_q3 = xedeek_model_io::CheckpointSource::open(&q3_path).unwrap();
    let opts_native = CompiledLoadOptions {
        weight_precision: WeightPrecision::Native,
        ..Default::default()
    };
    let fb = prepare_native_manifest(&mut man_q3, &src_q3, &opts_native).unwrap();
    assert_eq!(fb, TensorDType::Q8_0);
    assert_eq!(
        format_dhc_weight_precision(&src_q3, &man_q3, "output", fb, WeightPrecision::Auto),
        "native (GGUF W3A16_G64)"
    );

    let bf16_path = dir.path().join("qwen4_bf16.gguf");
    write_minimal_qwen4_gguf(&bf16_path, GgmlType::BF16);
    let mut man_bf = xedeek_model_io::inspect_model_path(&bf16_path).unwrap();
    let src_bf = xedeek_model_io::CheckpointSource::open(&bf16_path).unwrap();
    assert!(prepare_native_manifest(&mut man_bf.clone(), &src_bf, &opts_native).is_err());
    let fb_bf =
        prepare_native_manifest(&mut man_bf, &src_bf, &CompiledLoadOptions::default()).unwrap();
    let label_bf =
        format_dhc_weight_precision(&src_bf, &man_bf, "output", fb_bf, WeightPrecision::Auto);
    assert!(label_bf.contains("[online RTN:") && label_bf.contains("MoE ->"));
}
