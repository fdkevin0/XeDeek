//! Offline [`RecordingComputeSink`] tests for [`super::MlaMoeTarget`] exercising the exact
//! production [`super::forward::dispatch_mla_layers`] path against real `.ze_info` schemas
//! when `xedeek_acm_g10.zebin_pack` is available (or `KernelCatalog::mock_all()` in CI).

use xedeek_core::arch::{ChannelMixerSpec, EngineRoute, ModelPlan};
use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_l0::{
    resolve_kernels_path, resolve_pack_path, ArenaAlloc, ComputeSink, DeviceArena, KernelCatalog,
    RecordingComputeSink,
};

use crate::arena_upload::{ArenaLayout, ArenaPlanner};
use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::models::causal::open_offline_catalog_and_sink;
use crate::moe::{
    dispatch_resident_moe_step, HotExpertBiases, HotExpertSlices, MoeExecConfig, MoeMetaTarget,
    MoePass, ResidentMoeBufs, RoutedStep, SIZEOF_PREFILL_MOE_META,
};
use crate::EngineError;

use super::forward::{dispatch_mla_layers, MlaDispatchCtx, MlaLayerBackend};
use super::{
    mla_ws_spec, MlaChannelMixer, MlaKvLayerSlices, MlaKvLayerSpec, MlaLayerWeights, MlaMlpWeights,
    MlaMoeFfnWeights, MlaWsSlices, MLA_KV_GROUPS, MLA_KV_LORA_RANK, MLA_ROPE_DIM,
};

const MAX_CTX: usize = 256;
const MAX_M: usize = 16;

fn mla_moe_cfg() -> ModelConfig {
    ModelConfig {
        family: ModelFamily::MlaMoe,
        num_hidden_layers: 2,
        hidden_size: 512,
        intermediate_size: 512,
        num_attention_heads: 4,
        num_key_value_heads: 4,
        head_dim: 192,
        vocab_size: 1024,
        active_lm_head_vocab: 1024,
        max_position_embeddings: MAX_CTX as u32,
        mixer: xedeek_core::TokenMixerConfig {
            q_lora_rank: 256,
            kv_lora_rank: MLA_KV_LORA_RANK as u32,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: MLA_ROPE_DIM as u32,
            v_head_dim: 128,
            ..Default::default()
        },
        moe: xedeek_core::MoeConfig {
            first_k_dense_replace: 1,
            moe_intermediate_size: 256,
            shared_inter: 256,
            num_shared_experts: 1,
            num_experts: 16,
            num_experts_per_tok: 4,
            n_group: 2,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            ..Default::default()
        },
        ..ModelConfig::default()
    }
}

struct ResidentMlaBackend<'a, S: ComputeSink + ?Sized> {
    sink: &'a mut S,
    cfg: MoeExecConfig,
    d_slot_table: u64,
    d_prefill_meta: u64,
}

impl<S: ComputeSink + ?Sized> MlaLayerBackend for ResidentMlaBackend<'_, S> {
    type Sink = S;

    fn compute_sink(&mut self) -> Result<&mut S, EngineError> {
        Ok(self.sink)
    }

    fn exec_moe_layer(
        &mut self,
        catalog: &KernelCatalog,
        _weight_arena: &mut DeviceArena,
        _ws_arena: &mut DeviceArena,
        step: &RoutedStep<'_>,
    ) -> Result<(), EngineError> {
        let bufs = ResidentMoeBufs {
            d_slot_row: self.d_slot_table + (step.moe_idx * self.cfg.num_experts * 2) as u64,
            d_batch_meta: None,
            prefill_target: MoeMetaTarget::flat_prefill(self.d_prefill_meta),
            biases: HotExpertBiases::default(),
        };
        let ok = dispatch_resident_moe_step(catalog, self.sink, &self.cfg, step, bufs)?;
        if !ok {
            return Err(EngineError::Runtime(
                "resident MLA MoE step unexpectedly fell back to host CSR".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct SyntheticLinear {
    quant: WeightQuant,
    w: ArenaAlloc,
    s: ArenaAlloc,
    rows: i32,
    cols: i32,
}

impl SyntheticLinear {
    fn reserve(arena: &mut DeviceArena, quant: WeightQuant, rows: usize, cols: usize) -> Self {
        Self {
            quant,
            w: arena.reserve(quant.qweight_bytes(rows, cols)).unwrap(),
            s: arena.reserve(quant.scale_bytes(rows, cols)).unwrap(),
            rows: rows as i32,
            cols: cols as i32,
        }
    }

    fn resolve(self, arena: &DeviceArena) -> LinearWeight {
        LinearWeight {
            quant: self.quant,
            w: DevSlice::from_alloc(arena, self.w).unwrap(),
            s: DevSlice::from_alloc(arena, self.s).unwrap(),
            global_scale: 1.0,
            out_features: self.rows,
            in_features: self.cols,
        }
    }
}

#[derive(Clone, Copy)]
struct SyntheticMlp {
    gate: SyntheticLinear,
    up: SyntheticLinear,
    down: SyntheticLinear,
}

impl SyntheticMlp {
    fn reserve(arena: &mut DeviceArena, quant: WeightQuant, inter: usize, hidden: usize) -> Self {
        Self {
            gate: SyntheticLinear::reserve(arena, quant, inter, hidden),
            up: SyntheticLinear::reserve(arena, quant, inter, hidden),
            down: SyntheticLinear::reserve(arena, quant, hidden, inter),
        }
    }

    fn resolve(self, arena: &DeviceArena) -> MlaMlpWeights {
        MlaMlpWeights {
            gate: self.gate.resolve(arena),
            up: self.up.resolve(arena),
            down: self.down.resolve(arena),
        }
    }
}

enum SyntheticFfn {
    Dense(SyntheticMlp),
    Moe {
        moe_layer_idx: usize,
        router_w: ArenaAlloc,
        router_e_bias: ArenaAlloc,
        gu_qw: ArenaAlloc,
        gu_sc: ArenaAlloc,
        dn_qw: ArenaAlloc,
        dn_sc: ArenaAlloc,
        shared_mlp: SyntheticMlp,
    },
}

struct SyntheticMlaLayer {
    in_norm: ArenaAlloc,
    q_a_w: ArenaAlloc,
    kv_a_w: ArenaAlloc,
    q_a_s: ArenaAlloc,
    kv_a_s: ArenaAlloc,
    q_a_norm: ArenaAlloc,
    q_b_proj: SyntheticLinear,
    kv_a_norm: ArenaAlloc,
    kv_b_proj: SyntheticLinear,
    w_uk_t_q8: ArenaAlloc,
    w_uk_t_sc: ArenaAlloc,
    o_proj: SyntheticLinear,
    post_norm: ArenaAlloc,
    ffn: SyntheticFfn,
}

struct SyntheticMlaHarness {
    cfg: ModelConfig,
    weight_arena: DeviceArena,
    _kv_arena: DeviceArena,
    ws_arena: DeviceArena,
    ws: MlaWsSlices,
    layers: Vec<MlaLayerWeights>,
    rope_addrs: (u64, u64),
    moe_cfg: MoeExecConfig,
    d_slot_table: u64,
    d_prefill_meta: u64,
}

impl SyntheticMlaHarness {
    fn build(sink: &mut RecordingComputeSink) -> Self {
        let cfg = mla_moe_cfg();
        let plan = ModelPlan::from_config(&cfg).expect("ModelPlan::from_config");
        assert_eq!(plan.route(), EngineRoute::MlaSpecialized);
        assert!(matches!(
            plan.layers[0].channel_mixer,
            ChannelMixerSpec::DenseMlp { .. }
        ));
        assert!(matches!(
            plan.layers[1].channel_mixer,
            ChannelMixerSpec::SparseMoe { .. }
        ));

        let mut ws_planner = ArenaPlanner::default_arena();
        let ws_plan = MlaWsSlices::plan(&mut ws_planner, mla_ws_spec(&cfg, MAX_M)).unwrap();
        let ws_base = sink
            .alloc("mla_ws", ws_planner.total_reserved_bytes() as u64)
            .unwrap();
        let ws_mat = ws_planner.materialize_synthetic(ws_base).unwrap();
        let ws = ws_mat.resolve_layout::<MlaWsSlices>(ws_plan).unwrap();

        let mut kv_planner = ArenaPlanner::default_arena();
        let kv_spec = MlaKvLayerSpec {
            kv_c_i8: MAX_CTX * MLA_KV_LORA_RANK,
            kv_c_sc: MAX_CTX * MLA_KV_GROUPS * 2,
            kv_k_pe: MAX_CTX * MLA_ROPE_DIM * 2,
        };
        let kv_plans: Vec<_> = (0..plan.layers.len())
            .map(|_| {
                kv_planner
                    .reserve_layout::<MlaKvLayerSlices>(kv_spec)
                    .unwrap()
            })
            .collect();
        let kv_base = sink
            .alloc("mla_kv", kv_planner.total_reserved_bytes() as u64)
            .unwrap();
        let kv_mat = kv_planner.materialize_synthetic(kv_base).unwrap();
        let kv_layers = kv_mat.resolve_vec::<MlaKvLayerSlices>(kv_plans).unwrap();

        let (weight_arena, layers, moe_count) = Self::build_weights(&plan, &cfg, kv_layers, sink);
        let rope_b = (MAX_CTX * (MLA_ROPE_DIM / 2) * 2) as u64;
        let rope_addrs = (
            sink.alloc("mla_rope_cos", rope_b).unwrap(),
            sink.alloc("mla_rope_sin", rope_b).unwrap(),
        );
        let num_e = cfg.moe.num_experts as usize;
        let moe_cfg = MoeExecConfig {
            num_moe_layers: moe_count.max(1),
            ..MoeExecConfig::from_model_cfg(
                &cfg,
                num_e,
                (ExpertQuant::W4A16G128, ExpertQuant::W4A16G128),
                MAX_M,
                false,
            )
        };
        let d_slot_table = sink
            .alloc("mla_slot_table", (moe_count * num_e * 2).max(64) as u64)
            .unwrap();
        let d_prefill_meta = sink
            .alloc("mla_prefill_meta", SIZEOF_PREFILL_MOE_META as u64)
            .unwrap();
        Self {
            cfg,
            weight_arena,
            _kv_arena: kv_mat.into_arena(),
            ws_arena: ws_mat.into_arena(),
            ws,
            layers,
            rope_addrs,
            moe_cfg,
            d_slot_table,
            d_prefill_meta,
        }
    }

    fn reserve_layers(
        plan: &ModelPlan,
        cfg: &ModelConfig,
        weight_arena: &mut DeviceArena,
    ) -> (Vec<SyntheticMlaLayer>, usize) {
        let (h, q_lora, kv_lora) = (
            cfg.hidden_size as usize,
            cfg.mixer.q_lora_rank as usize,
            cfg.mixer.kv_lora_rank as usize,
        );
        let (n_heads, d_nope, d_v) = (
            cfg.num_attention_heads as usize,
            cfg.mixer.qk_nope_head_dim as usize,
            cfg.mixer.v_head_dim as usize,
        );
        let (num_e, moe_inter, shared_inter) = (
            cfg.moe.num_experts as usize,
            cfg.moe.moe_intermediate_size as usize,
            cfg.moe.shared_inter as usize,
        );
        let (w4, q8) = (WeightQuant::W4A16G128, WeightQuant::Q8G128);
        let lens =
            ExpertByteLens::compute(ExpertQuant::W4A16G128, ExpertQuant::W4A16G128, h, moe_inter);
        let mut moe_idx = 0usize;
        let layer_plans: Vec<_> = plan
            .layers
            .iter()
            .map(|lp| {
                // Reserve q_a + kv_a weights contiguously and scales contiguously to exercise
                // `qkv_a_fused == true` (`w4a16_linear_split` on M <= 8).
                let qa_wb = w4.qweight_bytes(q_lora, h);
                let kva_wb = w4.qweight_bytes(kv_lora + MLA_ROPE_DIM, h);
                let qa_sb = w4.scale_bytes(q_lora, h);
                let kva_sb = w4.scale_bytes(kv_lora + MLA_ROPE_DIM, h);
                let ffn = match lp.channel_mixer {
                    ChannelMixerSpec::None => unreachable!("MLA has no mixer-only layers"),
                    ChannelMixerSpec::DenseMlp {
                        intermediate_size, ..
                    } => SyntheticFfn::Dense(SyntheticMlp::reserve(
                        weight_arena,
                        w4,
                        intermediate_size as usize,
                        h,
                    )),
                    ChannelMixerSpec::SparseMoe { .. } => {
                        let cur = moe_idx;
                        moe_idx += 1;
                        SyntheticFfn::Moe {
                            moe_layer_idx: cur,
                            router_w: weight_arena.reserve(num_e * h * 2).unwrap(),
                            router_e_bias: weight_arena.reserve(num_e * 4).unwrap(),
                            gu_qw: weight_arena.reserve(num_e * lens.gu_qw).unwrap(),
                            gu_sc: weight_arena.reserve(num_e * lens.gu_sc).unwrap(),
                            dn_qw: weight_arena.reserve(num_e * lens.dn_qw).unwrap(),
                            dn_sc: weight_arena.reserve(num_e * lens.dn_sc).unwrap(),
                            shared_mlp: SyntheticMlp::reserve(weight_arena, w4, shared_inter, h),
                        }
                    }
                };
                SyntheticMlaLayer {
                    in_norm: weight_arena.reserve(h * 4).unwrap(),
                    q_a_w: weight_arena.reserve(qa_wb).unwrap(),
                    kv_a_w: weight_arena.reserve(kva_wb).unwrap(),
                    q_a_s: weight_arena.reserve(qa_sb).unwrap(),
                    kv_a_s: weight_arena.reserve(kva_sb).unwrap(),
                    q_a_norm: weight_arena.reserve(q_lora * 4).unwrap(),
                    q_b_proj: SyntheticLinear::reserve(
                        weight_arena,
                        w4,
                        n_heads * (d_nope + MLA_ROPE_DIM),
                        q_lora,
                    ),
                    kv_a_norm: weight_arena.reserve(kv_lora * 2).unwrap(),
                    kv_b_proj: SyntheticLinear::reserve(
                        weight_arena,
                        q8,
                        n_heads * (d_nope + d_v),
                        kv_lora,
                    ),
                    w_uk_t_q8: weight_arena.reserve(n_heads * kv_lora * d_nope).unwrap(),
                    w_uk_t_sc: weight_arena
                        .reserve(n_heads * kv_lora * (d_nope / 64) * 2)
                        .unwrap(),
                    o_proj: SyntheticLinear::reserve(weight_arena, w4, h, n_heads * d_v),
                    post_norm: weight_arena.reserve(h * 4).unwrap(),
                    ffn,
                }
            })
            .collect();
        (layer_plans, moe_idx)
    }

    fn build_weights(
        plan: &ModelPlan,
        cfg: &ModelConfig,
        kv_layers: Vec<MlaKvLayerSlices>,
        sink: &mut RecordingComputeSink,
    ) -> (DeviceArena, Vec<MlaLayerWeights>, usize) {
        let (h, q_lora, kv_lora, w4) = (
            cfg.hidden_size as usize,
            cfg.mixer.q_lora_rank as usize,
            cfg.mixer.kv_lora_rank as usize,
            WeightQuant::W4A16G128,
        );
        let mut weight_arena = DeviceArena::new();
        let (layer_plans, moe_idx) = Self::reserve_layers(plan, cfg, &mut weight_arena);
        let w_base = sink
            .alloc("mla_weights", weight_arena.total_reserved_bytes() as u64)
            .unwrap();
        weight_arena.materialize_synthetic(w_base).unwrap();
        let s = |a: ArenaAlloc| DevSlice::from_alloc(&weight_arena, a).unwrap();
        let layers = layer_plans
            .into_iter()
            .zip(kv_layers)
            .map(|(p, kv)| {
                let q_a_proj = LinearWeight {
                    quant: w4,
                    w: s(p.q_a_w),
                    s: s(p.q_a_s),
                    global_scale: 1.0,
                    out_features: q_lora as i32,
                    in_features: h as i32,
                };
                let kv_a_proj = LinearWeight {
                    quant: w4,
                    w: s(p.kv_a_w),
                    s: s(p.kv_a_s),
                    global_scale: 1.0,
                    out_features: (kv_lora + MLA_ROPE_DIM) as i32,
                    in_features: h as i32,
                };
                let qa_wb = w4.qweight_bytes(q_lora, h) as u64;
                let qa_sb = w4.scale_bytes(q_lora, h) as u64;
                let qkv_a_fused = q_a_proj.w.addr() + qa_wb == kv_a_proj.w.addr()
                    && q_a_proj.s.addr() + qa_sb == kv_a_proj.s.addr();
                assert!(qkv_a_fused, "synthetic q_a + kv_a must be contiguous");
                let ffn = match p.ffn {
                    SyntheticFfn::Dense(mlp) => MlaChannelMixer::Dense(mlp.resolve(&weight_arena)),
                    SyntheticFfn::Moe {
                        moe_layer_idx,
                        router_w,
                        router_e_bias,
                        gu_qw,
                        gu_sc,
                        dn_qw,
                        dn_sc,
                        shared_mlp,
                    } => MlaChannelMixer::Moe(MlaMoeFfnWeights {
                        moe_layer_idx,
                        router_w: s(router_w),
                        router_e_bias: s(router_e_bias),
                        hot: HotExpertSlices {
                            gu_qw: s(gu_qw),
                            gu_sc: s(gu_sc),
                            gu_gs: DevSlice::null(),
                            dn_qw: s(dn_qw),
                            dn_sc: s(dn_sc),
                            dn_gs: DevSlice::null(),
                        },
                        shared_mlp: Some(shared_mlp.resolve(&weight_arena)),
                    }),
                };
                MlaLayerWeights {
                    in_norm: s(p.in_norm),
                    q_a_proj,
                    q_a_norm: s(p.q_a_norm),
                    q_b_proj: p.q_b_proj.resolve(&weight_arena),
                    kv_a_proj,
                    qkv_a_fused,
                    kv_a_norm: s(p.kv_a_norm),
                    kv_b_proj: p.kv_b_proj.resolve(&weight_arena),
                    w_uk_t_q8: s(p.w_uk_t_q8),
                    w_uk_t_sc: s(p.w_uk_t_sc),
                    o_proj: p.o_proj.resolve(&weight_arena),
                    post_norm: s(p.post_norm),
                    kv,
                    ffn,
                }
            })
            .collect();
        (weight_arena, layers, moe_idx)
    }

    fn run(
        &mut self,
        catalog: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        m: usize,
        pos_start: usize,
        pass: MoePass,
    ) -> Result<(), EngineError> {
        let mut ctx = MlaDispatchCtx {
            catalog,
            cfg: &self.cfg,
            weight_arena: &mut self.weight_arena,
            ws_arena: &mut self.ws_arena,
            ws: &self.ws,
            rope_addrs: self.rope_addrs,
            prefill_chunk_m: MAX_M,
        };
        let mut backend = ResidentMlaBackend {
            sink,
            cfg: self.moe_cfg,
            d_slot_table: self.d_slot_table,
            d_prefill_meta: self.d_prefill_meta,
        };
        dispatch_mla_layers(&self.layers, &mut ctx, &mut backend, (m, pos_start), pass)
    }
}

#[test]
fn mla_moe_m1_decode_dispatches_fused_qkv_a_absorbed_attn_dense_and_m1_moe_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticMlaHarness::build(&mut sink);

    h.run(&cat, &mut sink, 1, 12, MoePass::Decode).unwrap();

    // Per layer attention: rmsnorm + w4a16_linear_split(ELb1E) + rmsnorm + q_b + mla_rope_kv_write
    //   + mla_absorb_q + mla_absorbed_decode(single_split) + mla_expand_v + o_proj + rmsnorm = 10
    // Layer 0 Dense MLP: gate + up + silu_mul + down = 4
    // Layer 1 MoE + Shared: router_logits_m1 + router_select_m1 + m1_gu + m1_dn + 4 shared = 8
    // Total = 10 + 4 + 10 + 8 = 32
    assert_eq!(sink.launch_count(), 32);
    assert_eq!(sink.launches_matching("ELb1E").len(), 2);
    assert_eq!(sink.launches_matching("mla_rope_kv_write").len(), 2);
    assert_eq!(sink.launches_matching("mla_absorb_q").len(), 2);
    assert_eq!(sink.launches_matching("mla_absorbed_decode").len(), 2);
    assert_eq!(sink.launches_matching("mla_expand_v").len(), 2);
    assert_eq!(sink.launches_matching("mla_silu_mul_f16").len(), 2);
    assert_eq!(sink.launches_matching("mla_router_logits_m1").len(), 1);
    assert_eq!(sink.launches_matching("mla_router_select_m1").len(), 1);
    assert_eq!(sink.launches_matching("moe_gate_up_swiglu").len(), 1);
    assert_eq!(sink.launches_matching("moe_down_accum").len(), 1);
}

#[test]
fn mla_moe_m4_verify_dispatches_absorbed_decode_and_grouped_moe_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticMlaHarness::build(&mut sink);

    h.run(&cat, &mut sink, 4, 12, MoePass::Verify).unwrap();

    // Per layer attention: 10 (with fused w4a16_linear_split + absorbed decode)
    // Layer 0 Dense MLP: 4
    // Layer 1 MoE + Shared: router_noaux_tc + prefill_hot_meta + grouped_gu + grouped_dn
    //   + down_reduce + 4 shared = 9
    // Total = 10 + 4 + 10 + 9 = 33
    assert_eq!(sink.launch_count(), 33);
    assert_eq!(sink.launches_matching("ELb1E").len(), 2);
    assert_eq!(sink.launches_matching("mla_absorbed_decode").len(), 2);
    assert_eq!(sink.launches_matching("mla_router_noaux_tc").len(), 1);
    assert_eq!(sink.launches_matching("prefill_hot_meta").len(), 1);
    assert_eq!(sink.launches_matching("gate_up_swiglu_grouped").len(), 1);
    assert_eq!(sink.launches_matching("down_grouped").len(), 1);
    assert_eq!(sink.launches_matching("down_reduce").len(), 1);
}

#[test]
fn mla_moe_m16_prefill_dispatches_unabsorbed_flash_prefill_and_grouped_moe_strict() {
    let (cat, mut sink, _) = open_offline_catalog_and_sink();
    let mut h = SyntheticMlaHarness::build(&mut sink);

    h.run(&cat, &mut sink, 16, 0, MoePass::Prefill).unwrap();

    // Per layer attention: rmsnorm + q_a + kv_a + rmsnorm + q_b + mla_rope_kv_write
    //   + (dequant_c_kv + kv_b + unabsorbed_flash_prefill_slab) + o_proj + rmsnorm = 11
    // Layer 0 Dense MLP: 4; Layer 1 MoE + Shared: 9 -> Total = 11 + 4 + 11 + 9 = 35
    assert_eq!(sink.launch_count(), 35);
    assert_eq!(sink.launches_matching("mla_dequant_c_kv").len(), 2);
    assert_eq!(
        sink.launches_matching("mla_unabsorbed_flash_prefill_slab")
            .len(),
        2
    );
    assert_eq!(sink.launches_matching("mla_absorbed_decode").len(), 0);
    assert_eq!(sink.launches_matching("mla_router_noaux_tc").len(), 1);
    assert_eq!(sink.launches_matching("prefill_hot_meta").len(), 1);
    assert_eq!(sink.launches_matching("gate_up_swiglu_grouped").len(), 1);
    assert_eq!(sink.launches_matching("down_grouped").len(), 1);
    assert_eq!(sink.launches_matching("down_reduce").len(), 1);
}

#[test]
fn mla_moe_strict_sink_rejects_unregistered_pointer_and_rotated_ws_arena() {
    let (cat, mut sink, has_real_pack) = open_offline_catalog_and_sink();
    let mut h = SyntheticMlaHarness::build(&mut sink);

    h.run(&cat, &mut sink, 1, 0, MoePass::Decode).unwrap();
    assert_eq!(sink.launch_count(), 32);
    assert_eq!(
        has_real_pack,
        resolve_pack_path(&resolve_kernels_path()).is_some_and(|p| p.is_file())
    );

    // 1. Corrupting a direct pointer (d_q_abs) outside registered ranges must be rejected.
    let saved_q_abs = h.ws.d_q_abs;
    h.ws.d_q_abs = DevSlice::from_raw_test_addr(0xDEAD_BEEF_0000);
    let err = h
        .run(&cat, &mut sink, 1, 0, MoePass::Decode)
        .expect_err("strict sink must reject unregistered pointer");
    assert!(err.to_string().contains("outside all"));
    h.ws.d_q_abs = saved_q_abs;

    // 2. Rotating ws_arena invalidates ArenaId on stale DevSlice handles before any launch.
    let before_stale = sink.launch_count();
    h.ws_arena.reset().unwrap();
    let _ = h.ws_arena.reserve(4096).unwrap();
    let fresh_base = sink.alloc("mla_ws_rotated", 4096).unwrap();
    h.ws_arena.materialize_synthetic(fresh_base).unwrap();
    let stale_err = h
        .run(&cat, &mut sink, 1, 0, MoePass::Decode)
        .expect_err("rotated ArenaId must reject stale DevSlice handles");
    assert!(stale_err.to_string().contains("arena"));
    assert_eq!(sink.launch_count(), before_stale);
}
