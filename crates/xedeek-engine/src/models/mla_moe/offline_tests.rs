//! Offline [`RecordingComputeSink`] tests for [`super::MlaMoeTarget`].

use xedeek_core::arch::{ChannelMixerSpec, EngineRoute, ModelPlan};
use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_l0::{ComputeSink, DeviceArena, KernelCatalog};

use crate::causal_target::ExpertQuant;
use crate::linear_dispatch::WeightQuant;
use crate::models::offline_harness::*;
use crate::moe::{MoePass, RoutedStep};
use crate::EngineError;

use super::forward::{dispatch_mla_layers, MlaDispatchCtx, MlaLayerBackend};
use super::*;

struct ResidentMlaBackend<'a, S: ComputeSink + ?Sized>(&'a mut S, &'a MoeState);

impl<S: ComputeSink + ?Sized> MlaLayerBackend for ResidentMlaBackend<'_, S> {
    type Sink = S;
    fn compute_sink(&mut self) -> Result<&mut S, EngineError> {
        Ok(self.0)
    }
    fn exec_moe_layer(
        &mut self,
        c: &KernelCatalog,
        _: &mut DeviceArena,
        _: &mut DeviceArena,
        s: &RoutedStep<'_>,
    ) -> Result<(), EngineError> {
        self.1.dispatch(c, self.0, s)
    }
}

fn mlp(w: &mut Bump, i: usize, h: usize) -> MlaMlpWeights {
    let q = WeightQuant::W4A16G128;
    MlaMlpWeights {
        gate: w.lin(q, i, h),
        up: w.lin(q, i, h),
        down: w.lin(q, h, i),
    }
}

struct MlaHarness {
    env: SyntheticModelHarness,
    cfg: ModelConfig,
    arenas: [DeviceArena; 3],
    ws: MlaWsSlices,
    layers: Vec<MlaLayerWeights>,
    rope: (u64, u64),
    moe: MoeState,
}

impl MlaHarness {
    fn open() -> Self {
        let mut env = SyntheticModelHarness::open();
        let mut cfg = base_cfg(ModelFamily::MlaMoe, [2, 512, 512, 4, 4, 192, 256]);
        cfg.mixer.q_lora_rank = 256;
        cfg.mixer.kv_lora_rank = MLA_KV_LORA_RANK as u32;
        cfg.mixer.qk_nope_head_dim = 128;
        cfg.mixer.qk_rope_head_dim = MLA_ROPE_DIM as u32;
        cfg.mixer.v_head_dim = 128;
        cfg.moe.first_k_dense_replace = 1;
        cfg.moe.moe_intermediate_size = 256;
        cfg.moe.shared_inter = 256;
        cfg.moe.num_shared_experts = 1;
        cfg.moe.num_experts = 16;
        cfg.moe.num_experts_per_tok = 4;
        cfg.moe.n_group = 2;
        cfg.moe.topk_group = 1;
        cfg.moe.norm_topk_prob = true;
        cfg.moe.routed_scaling_factor = 1.0;
        let plan = ModelPlan::from_config(&cfg).unwrap();
        assert_eq!(plan.route(), EngineRoute::MlaSpecialized);

        let (ws_a, ws) = env.layout::<MlaWsSlices>("ws", mla_ws_spec(&cfg, 16));
        let ks = MlaKvLayerSpec {
            kv_c_i8: 256 * MLA_KV_LORA_RANK,
            kv_c_sc: 256 * MLA_KV_GROUPS * 2,
            kv_k_pe: 256 * MLA_ROPE_DIM * 2,
        };
        let (kv_a, kv_l) = env.layout_vec::<MlaKvLayerSlices>("kv", std::iter::repeat_n(ks, 2));

        let (kvl, w4, eq) = (
            MLA_KV_LORA_RANK,
            WeightQuant::W4A16G128,
            (ExpertQuant::W4A16G128, ExpertQuant::W4A16G128),
        );
        let mut w = env.weights();
        let mut moe_n = 0usize;
        let layers = plan
            .layers
            .iter()
            .zip(kv_l)
            .map(|(lp, kv)| {
                let (q_a_proj, kv_a_proj) = w.pair(w4, 256, kvl + MLA_ROPE_DIM, 512);
                let ffn = match lp.channel_mixer {
                    ChannelMixerSpec::DenseMlp {
                        intermediate_size, ..
                    } => MlaChannelMixer::Dense(mlp(&mut w, intermediate_size as usize, 512)),
                    ChannelMixerSpec::SparseMoe { .. } => {
                        moe_n += 1;
                        MlaChannelMixer::Moe(MlaMoeFfnWeights {
                            moe_layer_idx: moe_n - 1,
                            router_w: w.s(),
                            router_e_bias: w.s(),
                            hot: w.exp(eq, [16, 512, 256], false),
                            shared_mlp: Some(mlp(&mut w, 256, 512)),
                        })
                    }
                    ChannelMixerSpec::None => unreachable!(),
                };
                MlaLayerWeights {
                    in_norm: w.s(),
                    q_a_proj,
                    q_a_norm: w.s(),
                    q_b_proj: w.lin(w4, 4 * (128 + MLA_ROPE_DIM), 256),
                    kv_a_proj,
                    qkv_a_fused: true,
                    kv_a_norm: w.s(),
                    kv_b_proj: w.lin(WeightQuant::Q8G128, 1024, kvl),
                    w_uk_t_q8: w.s(),
                    w_uk_t_sc: w.s(),
                    o_proj: w.lin(w4, 512, 512),
                    post_norm: w.s(),
                    kv,
                    ffn,
                }
            })
            .collect();
        let moe = MoeState::new(&mut env, &cfg, moe_n, false);
        let rope = env.rope(256, MLA_ROPE_DIM, 2);
        Self {
            env,
            cfg,
            arenas: [w.arena, kv_a, ws_a],
            ws,
            layers,
            rope,
            moe,
        }
    }
    fn run(&mut self, m: usize, pos: usize, pass: MoePass) -> Result<(), EngineError> {
        self.run_with_sparse(m, pos, pass, None)
    }
    fn run_with_sparse(
        &mut self,
        m: usize,
        pos: usize,
        pass: MoePass,
        sparse_kv_pos: Option<&[Option<usize>]>,
    ) -> Result<(), EngineError> {
        let [weight_arena, _, ws_arena] = &mut self.arenas;
        let mut ctx = MlaDispatchCtx {
            catalog: &self.env.catalog,
            cfg: &self.cfg,
            weight_arena,
            ws_arena,
            ws: &self.ws,
            rope_addrs: self.rope,
            prefill_chunk_m: 16,
            sparse_kv_pos,
        };
        dispatch_mla_layers(
            &self.layers,
            &mut ctx,
            &mut ResidentMlaBackend(&mut self.env.sink, &self.moe),
            (m, pos),
            pass,
        )
    }
}

#[test]
fn mla_moe_modes_and_strict_boundaries() {
    let mut h = MlaHarness::open();
    check_run!(
        h.env,
        h.run(1, 12, MoePass::Decode),
        "ELb1E mla_absorbed_decode moe_gate_up_swiglu",
        "mla_unabsorbed"
    );
    check_run!(
        h.env,
        h.run(4, 12, MoePass::Verify),
        "ELb1E mla_absorbed_decode gate_up_swiglu_grouped",
        "mla_unabsorbed"
    );
    check_run!(
        h.env,
        h.run(16, 0, MoePass::Prefill),
        "mla_unabsorbed_flash_prefill_slab down_reduce",
        "mla_absorbed_decode"
    );
    assert_strict_boundaries!(
        h.env,
        h.arenas[2],
        h.ws.d_q_abs,
        h.run(1, 0, MoePass::Decode),
        ""
    );
}

fn populate_mla_dc_box_state_with_mode(
    dc_cfg: DcBoxConfig,
    num_layers: usize,
    total_pages: usize,
    needle_page: usize,
    zero_host_kv: bool,
) -> (
    MlaDcBoxState,
    Vec<f32>,
    Vec<f32>,
    [Vec<u8>; 3],
    tempfile::TempDir,
) {
    let tmp = tempfile::tempdir().unwrap();
    let mut state = MlaDcBoxState::new_with_mode(
        dc_cfg,
        num_layers,
        total_pages * KV_PAGE_TOKENS,
        Some(tmp.path()),
        zero_host_kv,
    )
    .unwrap();
    let q_nope: Vec<f32> = (0..4 * MLA_KV_LORA_RANK)
        .map(|i| if (i % 2) == 0 { 0.5 } else { -0.5 })
        .collect();
    let q_pe: Vec<f32> = (0..4 * MLA_ROPE_DIM)
        .map(|i| if (i % 2) == 0 { 0.4 } else { -0.4 })
        .collect();
    let [c_b, sc_b, pe_b] = DcBoxPageGeometry::mla_plane_bytes();
    let needle_planes = [vec![0x5Au8; c_b], vec![0xA5u8; sc_b], vec![0x3Cu8; pe_b]];
    for l in 0..num_layers {
        for p in 0..total_pages {
            let mut c_kv = vec![0.01f32; KV_PAGE_TOKENS * MLA_KV_LORA_RANK];
            let mut k_pe = vec![0.01f32; KV_PAGE_TOKENS * MLA_ROPE_DIM];
            if p == needle_page {
                for d in 0..MLA_KV_LORA_RANK {
                    c_kv[d] = q_nope[d] * 3.0;
                }
                for d in 0..MLA_ROPE_DIM {
                    k_pe[d] = q_pe[d] * 3.0;
                }
            }
            state.index.update_mla_page(l, p, &c_kv, &k_pe).unwrap();
            if p == needle_page {
                state
                    .spill_cold_page_direct(
                        l,
                        p,
                        [&needle_planes[0], &needle_planes[1], &needle_planes[2]],
                    )
                    .unwrap();
            }
        }
    }
    (state, q_nope, q_pe, needle_planes, tmp)
}

fn assert_mla_decode_positions(
    env: &SyntheticModelHarness,
    start: usize,
    exp_write_pos: i32,
    exp_decode_pos: i32,
) {
    let read_i32 = |b: &[u8], off: usize| i32::from_le_bytes(b[off..off + 4].try_into().unwrap());
    let mut writes = 0usize;
    let mut decodes = 0usize;
    for l in &env.sink.launches()[start..] {
        if l.kernel_name.contains("mla_rope_kv_write") {
            let b = l.pod_bytes(0).unwrap();
            assert_eq!(
                read_i32(
                    b,
                    core::mem::offset_of!(xedeek_l0::MlaRopeKvWriteParams, pos_start)
                ),
                exp_write_pos
            );
            writes += 1;
        } else if l.kernel_name.contains("mla_absorbed_decode") {
            let b = l.pod_bytes(0).unwrap();
            assert_eq!(
                read_i32(
                    b,
                    core::mem::offset_of!(xedeek_l0::MlaAbsorbedDecodeParams, pos_start)
                ),
                exp_decode_pos
            );
            decodes += 1;
        }
    }
    assert!(writes > 0 && decodes > 0);
}

#[test]
fn mla_moe_dc_box_absorbed_cold_page_selection_strict() {
    let mut h = MlaHarness::open();
    let total_pages = 16usize;
    let pos_long = (total_pages - 1) * KV_PAGE_TOKENS + 11;
    let dc_cfg = DcBoxConfig {
        min_context_tokens: 512,
        sink_pages: 1,
        local_window_pages: 2,
        top_k_ub: 2,
        top_k_mid: 1,
    };
    let (mut state, q_nope, q_pe, _planes, _tmp) =
        populate_mla_dc_box_state_with_mode(dc_cfg, 2, total_pages, 6, false);

    // Below `min_context_tokens`: exact path (no pruning).
    assert!(state
        .plan_layer_decode(0, 128, 1, &q_nope, &q_pe)
        .unwrap()
        .is_none());

    // Above `min_context_tokens`: recalls cold needle page 6 and fetches it via DirectBlockIo.
    let sel0 = state
        .plan_layer_decode(0, pos_long, 1, &q_nope, &q_pe)
        .unwrap()
        .unwrap();
    let sel1 = state
        .plan_layer_decode(1, pos_long, 1, &q_nope, &q_pe)
        .unwrap()
        .unwrap();
    assert!(sel0.selected_pages.contains(&6) && sel1.selected_pages.contains(&6));
    assert_eq!(
        (sel0.fetched_cold_pages.len(), sel1.fetched_cold_pages.len()),
        (1, 1)
    );
    let exp_sparse_pos = state.active_sparse_pos()[0].unwrap();
    assert!(exp_sparse_pos < pos_long);

    // Default disabled (`None`): full true `pos_start` for both KV write and absorbed decode.
    let s0 = h.env.sink.launch_count();
    h.run(1, pos_long, MoePass::Decode).unwrap();
    assert_mla_decode_positions(&h.env, s0, pos_long as i32, pos_long as i32);

    // Enabled above threshold: KV write uses true `pos_start`, absorbed decode uses sparse count.
    let s1 = h.env.sink.launch_count();
    h.run_with_sparse(
        1,
        pos_long,
        MoePass::Decode,
        Some(state.active_sparse_pos()),
    )
    .unwrap();
    assert_mla_decode_positions(&h.env, s1, pos_long as i32, exp_sparse_pos as i32);
}

#[test]
fn mla_moe_zero_host_kv_validation_and_direct_nvme_spill() {
    let tmp = tempfile::tempdir().unwrap();
    let not_a_dir = tmp.path().join("file_marker");
    std::fs::write(&not_a_dir, b"x").unwrap();

    let default_plan = plan_mla_kv(&MlaLoadOptions::default(), 16_384).unwrap();
    assert!(!default_plan.zero_host_kv);
    assert_eq!(default_plan.vram_kv_tokens, 16_384);
    assert_eq!(default_plan.host_usm_kv_bytes, 0);
    assert!(default_plan.dc_box.is_none());

    let missing_dir_opts = MlaLoadOptions {
        zero_host_kv: true,
        kv_cache_dir: None,
        ..MlaLoadOptions::default()
    };
    assert!(plan_mla_kv(&missing_dir_opts, 16_384).is_err());

    let file_dir_opts = MlaLoadOptions {
        zero_host_kv: true,
        kv_cache_dir: Some(not_a_dir),
        ..MlaLoadOptions::default()
    };
    assert!(plan_mla_kv(&file_dir_opts, 16_384).is_err());

    let valid_opts = MlaLoadOptions {
        zero_host_kv: true,
        kv_cache_dir: Some(tmp.path().to_path_buf()),
        ..MlaLoadOptions::default()
    };
    let zh_plan = plan_mla_kv(&valid_opts, 16_384).unwrap();
    assert!(zh_plan.zero_host_kv);
    assert_eq!(zh_plan.host_usm_kv_bytes, 0);
    assert!(zh_plan.vram_kv_tokens < 16_384);
    assert!(zh_plan.dc_box.is_some());

    let dc_cfg = DcBoxConfig {
        min_context_tokens: 512,
        sink_pages: 1,
        local_window_pages: 2,
        top_k_ub: 2,
        top_k_mid: 1,
    };
    assert!(MlaDcBoxState::new_with_mode(dc_cfg, 2, 1024, None, true).is_err());

    let (mut state, q_nope, q_pe, needle_planes, _tmp2) =
        populate_mla_dc_box_state_with_mode(dc_cfg, 2, 16, 6, true);
    assert!(state.is_zero_host_kv());
    assert_eq!(state.host_usm_kv_bytes(), 0);
    assert_eq!(state.vram_hot_pages(), dc_cfg.max_selected_pages());
    assert!(!state.vram_resident[0][6]);

    let archive = state.cold_archive.as_ref().unwrap();
    let block_path = archive.block_path(ColdBlockKey::new(0, 0, 6));
    let on_disk_len = std::fs::metadata(&block_path).unwrap().len() as usize;
    assert_eq!(on_disk_len % xedeek_cpu_moe::DIRECT_BLOCK_ALIGN, 0);

    let pos_long = 15 * KV_PAGE_TOKENS + 9;
    let sel = state
        .plan_layer_decode(0, pos_long, 1, &q_nope, &q_pe)
        .unwrap()
        .unwrap();
    assert!(sel.selected_pages.contains(&6));
    assert_eq!(sel.fetched_cold_pages.len(), 1);

    let unpacked = state
        .cold_archive
        .as_ref()
        .unwrap()
        .unpack_mla_planes(&sel.fetched_cold_pages[0])
        .unwrap();
    assert_eq!(
        unpacked,
        [
            needle_planes[0].as_slice(),
            needle_planes[1].as_slice(),
            needle_planes[2].as_slice(),
        ]
    );
}
