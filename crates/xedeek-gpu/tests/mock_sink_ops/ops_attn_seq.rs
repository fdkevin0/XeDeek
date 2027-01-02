//! Schema-validated dispatch coverage for attention, sequence, and auxiliary op families:
//! `AttnKernels`, `GdnKernels`, `MlaKernels`, `NemoChonkKernels`, `MiscKernels`, `LoopKernels`,
//! and `Dflash2Kernels`.

use super::{load_catalog, Fixture};
use xedeek_gpu::{
    AttnGateType, AttnKernels, Dflash2FusedConvFinishRmsnormParams, Dflash2FusedConvProjPrepArgs,
    Dflash2FusedQkvBidirAttnParams, Dflash2FusedRmsnormConvPrepParams, Dflash2Kernels,
    Dflash2KvAppendParams, Dflash2RmsnormF32ToF16Params, Dflash2SelectorGatesArgs,
    Dflash2TopkCandidatesArgs, Dhc4NormDownSiluParams, DhcFused2kArgs, DhcUpGatedMixArgs,
    DhcWeightFormat, DsaIndexerScoresArgs, DsaKvScatterArgs, DsaMqa256FwdParams,
    Eagle3DualRmsnormConcatParams, FusedQknormRopeKvwriteParams, GdnAbConv1dSiluParams,
    GdnConv1dArgs, GdnKernels, GdnRecurrentBatchedParams, GdnRestoreReplay36lParams,
    GpuArgmaxTop1ProbParams, Gqa256Params, GqaFlashDecodeParams, GqaSparseDecode256Params,
    GqaUsmSparseDecode256Params, GqaXmxPrefill128Params, GroupCount, GroupSize,
    InklingAttnPrepStoreQ8Params, InklingControllerV2Params, InklingDepthNormParams,
    InklingF16SoftcapArgmaxArgs, InklingOProjSconvResParams, InklingQrgsKvW4a16Params,
    InklingSconvResBatchedArgs, KernelCatalog, KvQuantMode, LayerNormF16Args, LoopKernels,
    Mamba2Conv1dParams, Mamba2GatedGroupRmsNormParams, Mamba2Kernels, Mamba2SsdScanParams,
    MiscKernels, MlaAbsorbedDecodeParams, MlaFlashPrefillParams, MlaKernels, MlaRopeKvWriteParams,
    MlaRouterNoAuxTcParams, MoeDownSconvResParams, MoeKernels, MoeM1GateUpParams,
    MoeRouter512Stage2Params, NemoChonkGdpStepParams, NemoChonkKernels,
    QknormPropeKvwriteWithIdxParams, QkvBiasRopeKvwrite64Params, QsaIndexerPrepQkParams,
    QsaIndexerScoreTopkParams, RealPleGateConvAddParams, SwaAttnDecodeParams, SwaAttnVerifyParams,
    WideResReadRmsNormArgs, WideResWriteArgs, INKLING_HIDDEN,
};

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn run_attn_and_gqa64(cat: &KernelCatalog, fx: &mut Fixture) {
    let (attn, misc) = (AttnKernels::new(cat), MiscKernels::new(cat));
    let (b, kv, kvh) = (fx.b, fx.kv, fx.kv_host);
    let scratch = fx
        .sink
        .alloc(
            "split_scratch",
            AttnKernels::gqa_decode_256_split_scratch_bytes(2, 24)
                .max(AttnKernels::gqa_decode_128_split_scratch_bytes(1, 32)) as u64,
        )
        .unwrap();

    const ALL_KV_MODES: [KvQuantMode; 3] =
        [KvQuantMode::Q8_0, KvQuantMode::Q4_0, KvQuantMode::K8V4];

    for kv_quant in ALL_KV_MODES {
        for with_norm in [false, true] {
            let (qn, kn) = if with_norm { (b[1], b[2]) } else { (0, 0) };
            let prope = pod!(FusedQknormRopeKvwriteParams; qkv => b[0], q_norm => qn, k_norm => kn, rope_cos => b[3], rope_sin => b[4], q_out => b[5], k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, pos_start_imm => 32, n_heads => 16, n_kv_heads => 2, eps => 1e-6);
            dispatched!(
                fx,
                attn.qknorm_prope_kvwrite(&mut fx.sink, &prope, 2, kv_quant, None, &[])
            );
            let idx = pod!(QknormPropeKvwriteWithIdxParams; qkv => b[0], q_norm => qn, k_norm => kn, rope_cos => b[3], rope_sin => b[4], q_out => b[5], k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, idx_qk_f16 => b[6], idx_q_norm => b[7], idx_k_norm => b[8], q_idx_out => b[9], k_idx_cache => b[10], pos_start_imm => 32, n_heads => 16, n_kv_heads => 2, m => 2, idx_compress => 4, eps => 1e-6);
            dispatched!(
                fx,
                attn.qknorm_prope_kvwrite_with_idx(&mut fx.sink, &idx, kv_quant, None, &[])
            );
            let fused = pod!(FusedQknormRopeKvwriteParams; qkv => b[0], q_norm => qn, k_norm => kn, rope_cos => b[3], rope_sin => b[4], q_out => b[5], page_table => kv.page_table, k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, pos_start_imm => 4, n_heads => 8, n_kv_heads => 2, eps => 1e-6);
            dispatched!(
                fx,
                attn.fused_qknorm_rope_kvwrite(&mut fx.sink, &fused, 1, kv_quant)
            );
        }
    }

    let gqa_base = pod!(Gqa256Params; q_rot => b[5], attn_gate => b[6], k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, sinks => b[10], out => b[7], m => 2, pos_start_imm => 512, n_heads => 16, n_kv_heads => 2);
    for kv_quant in ALL_KV_MODES {
        dispatched!(
            fx,
            attn.gqa_decode_256(
                &mut fx.sink,
                &gqa_base,
                AttnGateType::Sigmoid,
                kv_quant,
                None,
                &[]
            )
        );
        for (nh, nkv, gp, gate) in [
            (16, 2, b[6], AttnGateType::Sigmoid),
            (24, 2, 0, AttnGateType::None),
        ] {
            dispatched!(
                fx,
                attn.gqa_decode_256_split(
                    &mut fx.sink,
                    &pod!(with gqa_base; attn_gate => gp, n_heads => nh, n_kv_heads => nkv),
                    gate,
                    kv_quant,
                    scratch,
                    None,
                    None,
                    &[]
                )
            );
        }
        for (gp, gate) in [
            (0, AttnGateType::None),
            (b[6], AttnGateType::Sigmoid),
            (b[6], AttnGateType::Swish),
        ] {
            dispatched!(fx, attn.gqa_prefill_256(&mut fx.sink, &pod!(with gqa_base; attn_gate => gp, m => 32, pos_start_imm => 0, n_heads => 16, n_kv_heads => 4), gate, kv_quant));
        }
    }

    let sp = pod!(GqaSparseDecode256Params; q_rot => b[5], attn_gate => b[6], k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, row_slots => b[8], row_counts => b[9], out => b[7], m => 2, n_heads => 16, n_kv_heads => 2, row_slot_stride => 64);
    let usm = pod!(GqaUsmSparseDecode256Params; q_rot => b[5], attn_gate => b[6], k_pages_v => kv.k_pages, k_scales_v => kv.k_scales, v_pages_v => kv.v_pages, v_scales_v => kv.v_scales, page_table_v => kv.page_table, k_pages_h => kvh.k_pages, k_scales_h => kvh.k_scales, v_pages_h => kvh.v_pages, v_scales_h => kvh.v_scales, page_table_h => kvh.page_table, row_slots => b[8], row_counts => b[9], out => b[7], m => 2, n_heads => 16, n_kv_heads => 2, row_slot_stride => 64, vram_cap_tokens => 1024);
    for kv_quant in ALL_KV_MODES {
        dispatched!(
            fx,
            attn.gqa_sparse_decode_256(
                &mut fx.sink,
                &sp,
                AttnGateType::Sigmoid,
                kv_quant,
                None,
                &[]
            )
        );
        dispatched!(
            fx,
            attn.gqa_usm_sparse_decode_256(
                &mut fx.sink,
                &usm,
                AttnGateType::Swish,
                kv_quant,
                None,
                &[]
            )
        );
        for (nh, nkv, gp, gate) in [
            (16, 2, b[6], AttnGateType::Sigmoid),
            (24, 2, 0, AttnGateType::None),
            (20, 1, 0, AttnGateType::None),
        ] {
            dispatched!(
                fx,
                attn.gqa_sparse_decode_256_split(
                    &mut fx.sink,
                    &pod!(with sp; attn_gate => gp, n_heads => nh, n_kv_heads => nkv),
                    gate,
                    kv_quant,
                    scratch,
                    None,
                    &[]
                )
            );
            dispatched!(
                fx,
                attn.gqa_usm_sparse_decode_256_split(
                    &mut fx.sink,
                    &pod!(with usm; attn_gate => gp, n_heads => nh, n_kv_heads => nkv),
                    gate,
                    kv_quant,
                    scratch,
                    None,
                    &[]
                )
            );
        }
    }

    let flash = pod!(GqaFlashDecodeParams; q_rot => b[5], k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, sinks => b[10], attn_out => b[7], m => 1, pos_start_imm => 128, n_heads => 16, n_kv_heads => 4);
    let xmx = pod!(GqaXmxPrefill128Params; q_rot => b[5], k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, sinks => b[10], attn_out => b[7], m => 64, pos_start => 0, n_heads => 16, n_kv_heads => 4);
    for kv_quant in ALL_KV_MODES {
        for (m, pos) in [(1, 128), (1, 1024), (4, 128)] {
            dispatched!(
                fx,
                attn.gqa_flash_decoding(
                    &mut fx.sink,
                    &pod!(with flash; m => m, pos_start_imm => pos),
                    kv_quant,
                    None,
                    &[]
                )
            );
        }
        dispatched!(
            fx,
            attn.gqa_decode_128_split(
                &mut fx.sink,
                &pod!(with flash; pos_start_imm => 512),
                scratch,
                kv_quant,
                None,
                &[]
            )
        );
        dispatched!(
            fx,
            attn.gqa_xmx_prefill_128(&mut fx.sink, &xmx, kv_quant, None, &[])
        );
    }

    let qsa_prep = pod!(QsaIndexerPrepQkParams; qk_f16 => b[0], q_norm => b[1], k_norm => b[2], q_idx_out => b[3], k_idx_cache => b[4], k_idx_causal_out => b[5], m => 2, pos_start_imm => 16, compress => 4, eps => 1e-6);
    dispatched!(fx, attn.qsa_indexer_prep_qk(&mut fx.sink, &qsa_prep));
    dispatched!(
        fx,
        attn.qsa_indexer_prep_qk_batched(&mut fx.sink, &qsa_prep)
    );
    let qsa_score = pod!(QsaIndexerScoreTopkParams; q_idx => b[3], k_idx => b[4], k_idx_causal => b[5], head_weights => b[6], scores_scratch => b[7], out_indices => b[8], out_count => b[9], m => 2, pos_start_imm => 64, kv_len_imm => 64, compress => 4, budget => 16, score_stride => 64, out_stride => 32, use_relu => 1, scale => 0.088);
    dispatched!(
        fx,
        attn.qsa_indexer_score_topk(&mut fx.sink, &qsa_score, 64)
    );
    dispatched!(
        fx,
        attn.qsa_indexer_score_topk_batched(&mut fx.sink, &qsa_score, 64)
    );

    let qkv64 = pod!(QkvBiasRopeKvwrite64Params; qkv => b[0], qkv_bias => b[1], rope_cos => b[2], rope_sin => b[3], q_out => b[4], k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, pos_start => 0, n_heads => 32, n_kv => 8, swa_ring_cap => 128);
    dispatched!(
        fx,
        attn.qkv_bias_rope_kvwrite_64(&mut fx.sink, &qkv64, 2, None, &[])
    );
    let gqa64_base = pod!(GqaFlashDecodeParams; q_rot => b[4], k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, sinks => b[5], attn_out => b[6], m => 1, n_heads => 32, n_kv_heads => 8, q_dim => 32 * 64);
    for pos in [16, 100, 300, 1200] {
        dispatched!(
            fx,
            attn.gqa_flash_decoding(
                &mut fx.sink,
                &pod!(with gqa64_base; pos_start_imm => pos),
                KvQuantMode::Q8_0,
                None,
                &[]
            )
        );
    }
    let gqa64_pf = pod!(GqaXmxPrefill128Params; q_rot => b[4], k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, sinks => b[5], attn_out => b[6], m => 128, pos_start => 0, n_heads => 32, n_kv_heads => 8, q_dim => 32 * 64, swa_window => 128, swa_ring_cap => 128);
    dispatched!(
        fx,
        attn.gqa_xmx_prefill_128(&mut fx.sink, &gqa64_pf, KvQuantMode::Q8_0, None, &[])
    );
    dispatched!(
        fx,
        misc.zero_pad_rows_f16(&mut fx.sink, b[0], b[1], 4, 256, 512, None, &[])
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn run_gdn_and_mla(cat: &KernelCatalog, fx: &mut Fixture) {
    let (gdn, mla) = (GdnKernels::new(cat), MlaKernels::new(cat));
    let b = fx.b;

    for conv_bias in [None, Some(b[3])] {
        let a = args!(GdnConv1dArgs; qkv_in => b[0], conv_w => b[1], conv_bias => conv_bias, conv_state => b[2], qkv_out => b[4], m => 1, channels => 2048, ring_pos_imm => 3, ring_pos_dev => None);
        dispatched!(fx, gdn.gdn_conv1d_silu(&mut fx.sink, &a, None, &[]));
    }
    let ab_conv = pod!(GdnAbConv1dSiluParams; x => b[0], wa => b[1], wb => b[2], out_a => b[3], out_b => b[4], qkv_in => b[5], conv_w => b[6], conv_bias => b[7], conv_state => b[8], qkv_out => b[9], num_v_heads => 32, hidden => 2048, channels => 2048, ring_pos_imm => 3);
    dispatched!(
        fx,
        gdn.gdn_ab_conv1d_silu_fused(&mut fx.sink, &ab_conv, 2, None, &[])
    );

    let rec = pod!(GdnRecurrentBatchedParams; qkv_conv => b[0], z => b[1], a => b[2], b => b[3], a_log => b[4], dt_bias => b[5], norm_w => b[6], rec_src => b[7], rec_dst => b[8], out => b[9], m => 1, num_v_heads => 32, eps => 1e-6, q_scale => 0.088_388_35);
    for m in [1, 4] {
        dispatched!(
            fx,
            gdn.gdn_recurrent_step(
                &mut fx.sink,
                &pod!(with rec; m => m),
                16,
                AttnGateType::Swish,
                None,
                &[]
            )
        );
    }
    dispatched!(
        fx,
        gdn.gdn_recurrent_m2_pingpong(
            &mut fx.sink,
            &pod!(with rec; m => 2),
            16,
            AttnGateType::Swish,
            None,
            &[]
        )
    );
    for (z, gate) in [(b[1], AttnGateType::Swish), (0, AttnGateType::None)] {
        dispatched!(
            fx,
            gdn.gdn_recurrent_batched_pingpong(
                &mut fx.sink,
                &pod!(with rec; m => 4, z => z),
                16,
                gate,
                None,
                &[]
            )
        );
    }
    dispatched!(
        fx,
        gdn.gdn_state_copy(
            &mut fx.sink,
            Some(b[0]),
            Some(b[1]),
            Some(b[2]),
            Some(b[3]),
            2048,
            32,
            128,
            None,
            &[]
        )
    );
    let rep = pod!(GdnRestoreReplay36lParams; conv_snap => b[0], rec_snap => b[1], conv_base => b[2], rec_base => b[3], replay_qkv => b[4], replay_a => b[5], replay_b => b[6], d_layer_weights => b[7], replay_max_m => 4, pos_start => 10, num_v_heads => 32, eps => 1e-6);
    for nv in [4, 0] {
        dispatched!(
            fx,
            gdn.gdn_restore_and_replay_36l(
                &mut fx.sink,
                &pod!(with rep; n_valid => nv),
                36,
                16,
                None,
                &[]
            )
        );
    }
    let ch_pf = pod!(GdnRecurrentBatchedParams; qkv_conv => b[0], a => b[2], b => b[3], a_log => b[4], dt_bias => b[5], norm_w => b[6], rec_src => b[7], rec_dst => b[7], out => b[8], m => 16, num_v_heads => 8, eps => 1e-6, q_scale => 0.088_388_35);
    for (z, gate) in [
        (b[1], AttnGateType::Swish),
        (b[1], AttnGateType::Sigmoid),
        (0, AttnGateType::None),
    ] {
        dispatched!(
            fx,
            gdn.gdn_chunked_prefill(&mut fx.sink, &pod!(with ch_pf; z => z), 4, gate)
        );
    }
    for (nvh, hidden, m) in [(16, 2560, 10), (16, 2560, 1), (8, 1024, 1), (8, 1024, 4)] {
        dispatched!(
            fx,
            gdn.gdn_ab_proj_f16(&mut fx.sink, b[0], b[1], b[2], b[3], b[4], nvh, hidden, m)
        );
    }

    let m2 = Mamba2Kernels::new(cat);
    let m2_conv = pod!(Mamba2Conv1dParams; zxbc_in => b[0], conv_w => b[1], conv_bias => b[2], conv_state => b[3], xbc_out => b[4], m => 4, conv_dim => 6144, in_stride => 10_304, in_offset => 4096, ring_pos_imm => 1);
    dispatched!(fx, m2.mamba2_conv1d_silu(&mut fx.sink, &m2_conv, None, &[]));
    let m2_scan = pod!(Mamba2SsdScanParams; zxbc_in => b[0], xbc_conv => b[1], a_neg => b[2], d_skip => b[3], dt_bias => b[4], ssm_state => b[5], y_out => b[6], m => 4, n_heads => 64, head_dim => 64, ssm_state_size => 128, n_groups => 8, in_stride => 10_304, dt_offset => 10_240, dt_min => 0.0, dt_max => 1e9);
    dispatched!(fx, m2.mamba2_ssd_scan(&mut fx.sink, &m2_scan, None, &[]));
    let m2_norm = pod!(Mamba2GatedGroupRmsNormParams; y_in => b[0], z_in => b[1], norm_w => b[2], out => b[3], m => 4, d_inner => 4096, n_groups => 8, z_stride => 10_304, eps => 1e-5);
    dispatched!(
        fx,
        m2.mamba2_gated_group_rmsnorm(&mut fx.sink, &m2_norm, None, &[])
    );

    let mla_kv = pod!(MlaRopeKvWriteParams; kv_a => b[0], kv_a_norm_w => b[1], q_b => b[2], rope_cos => b[3], rope_sin => b[4], c_kv_i8 => b[5], c_kv_sc => b[6], k_pe_f16 => b[7], pos_start => 10, n_heads => 16, d_nope => 128, rope_interleave => 1, eps => 1e-6);
    dispatched!(fx, mla.rope_kv_write(&mut fx.sink, &mla_kv, 3, None, &[]));
    dispatched!(
        fx,
        mla.absorb_q(&mut fx.sink, b[0], b[1], b[2], b[3], 5, 16, 128, None, &[])
    );
    let dec = pod!(MlaAbsorbedDecodeParams; q_abs => b[0], q_b => b[1], c_kv_i8 => b[2], c_kv_sc => b[3], k_pe_f16 => b[4], o_latent => b[5], part_o => b[6], part_m => b[7], part_l => b[8], n_heads => 16, pos_start => 128, d_nope => 128, softmax_scale => 0.072);
    for ns in [1, 4] {
        dispatched!(
            fx,
            mla.absorbed_decode(
                &mut fx.sink,
                &pod!(with dec; num_splits => ns),
                1,
                None,
                &[]
            )
        );
    }
    dispatched!(
        fx,
        mla.split_reduce(&mut fx.sink, b[0], b[1], b[2], b[3], 2, 16, 8, None, &[])
    );
    for is_q8 in [false, true] {
        dispatched!(
            fx,
            mla.expand_v(
                &mut fx.sink,
                b[0],
                b[1],
                b[2],
                b[3],
                5,
                16,
                128,
                128,
                is_q8,
                None,
                &[]
            )
        );
    }
    let fp = pod!(MlaFlashPrefillParams; q_abs => b[0], q_b => b[1], kv_b => b[2], c_kv_i8 => b[3], c_kv_sc => b[4], k_pe_f16 => b[5], state_o => b[6], state_m => b[7], state_l => b[8], out => b[9], m => 32, pos_start => 0, n_heads => 16, d_nope => 128, kv_slab_start => 0, slab_len => 32, is_last_slab => 1, softmax_scale => 0.072);
    dispatched!(fx, mla.flash_prefill(&mut fx.sink, &fp, None, &[]));
    dispatched!(
        fx,
        mla.unabsorbed_flash_prefill_slab(&mut fx.sink, &pod!(with fp; m => 16), 128, None, &[])
    );
    let r = pod!(MlaRouterNoAuxTcParams; x => b[0], gate_w => b[1], e_bias => b[2], out_ids => b[3], out_wts => b[4], out_keff => b[5], m => 2, hidden => 2048, num_experts => 64, top_k => 4, n_group => 8, topk_group => 2, norm_topk_prob => 1, routed_scaling_factor => 1.5);
    dispatched!(fx, mla.router_noaux_tc(&mut fx.sink, &r, None, &[]));
    dispatched!(
        fx,
        mla.router_noaux_tc_m1(&mut fx.sink, &pod!(with r; m => 1), b[6], None, &[])
    );
    dispatched!(
        fx,
        mla.silu_mul_f16(&mut fx.sink, b[0], b[1], b[2], 4, 2048, None, &[])
    );
    dispatched!(
        fx,
        mla.dequant_c_kv(&mut fx.sink, b[0], b[1], b[2], 0, 8, None, &[])
    );
    for (kv_len, m, want) in [
        (64, 1, 1),
        (128, 1, 8),
        (256, 1, 16),
        (1024, 1, 32),
        (4096, 1, 64),
        (4096, 2, 1),
    ] {
        assert_eq!(MlaKernels::choose_num_splits(kv_len, m), want);
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn run_nemochonk_and_misc(cat: &KernelCatalog, fx: &mut Fixture) {
    let (nc, misc, moe) = (
        NemoChonkKernels::new(cat),
        MiscKernels::new(cat),
        MoeKernels::new(cat),
    );
    let b = fx.b;

    dispatched!(
        fx,
        misc.clamped_relu2_inplace(&mut fx.sink, b[0], 2048, 16.0, None, &[])
    );
    dispatched!(
        fx,
        nc.wide_res_init(&mut fx.sink, b[0], b[1], 2, 2048, 3, None, &[])
    );
    dispatched!(fx, nc.wide_res_read_rmsnorm(&mut fx.sink, &args!(WideResReadRmsNormArgs; streams => b[1], read_w => b[2], norm_w => b[3], out => b[4], m => 2, dim => 2048, eps => 1e-5), None, &[]));
    dispatched!(fx, nc.wide_res_write(&mut fx.sink, &args!(WideResWriteArgs; streams => b[1], u => b[4], extra => Some(b[5]), ret_w => b[2], write_w => b[3], m => 2, dim => 2048), None, &[]));
    let nc_r = pod!(MoeRouter512Stage2Params; x => b[4], logits_scratch => b[5], score_bias => b[3], out_ids => b[6], out_wts => b[7], m => 2, num_experts => 512, hidden => 2048, top_k => 8, moe_min_k => 8, use_sigmoid => 1, norm_topk_prob => 1, route_scale => 3.16, moe_top_p => 1.0);
    dispatched!(
        fx,
        moe.moe_router_512_topk_prefill(&mut fx.sink, b[2], None, &nc_r)
    );
    let gdp = pod!(NemoChonkGdpStepParams; qkv_in => b[0], dbg_in => b[5], a_log => b[2], dt_bias => b[3], o_norm_w => b[2], state => b[1], out => b[4], m => 2, n_heads => 24, norm_eps => 1e-5, decay_lb => -1e30);
    dispatched!(fx, nc.gdp_step(&mut fx.sink, &gdp, None, &[]));
    dispatched!(fx, misc.layernorm_f16(&mut fx.sink, &args!(LayerNormF16Args; x => b[0], w => b[2], b => b[3], out => b[4], m => 2, dim => 2048, eps => 1e-6), None, &[]));
    dispatched!(fx, nc.dsa_kv_scatter(&mut fx.sink, &args!(DsaKvScatterArgs; qkv_in => b[0], k_cache => b[8], v_cache => b[9], m => 2, q_dim => 2048, head_dim => 256, qkv_stride => 2560, start_pos => 0), None, &[]));
    dispatched!(fx, nc.dsa_indexer_scores(&mut fx.sink, &args!(DsaIndexerScoresArgs; iq => b[0], ik_cache => b[8], iw => b[2], scores_out => b[4], q_len => 2, kv_len => 64, start_pos => 62, score_stride => 64, iw_stride => 4, inv_sqrt_hd => 0.044_194_173), None, &[]));
    dispatched!(
        fx,
        nc.dsa_radix_topk(&mut fx.sink, b[0], b[6], 2, 62, 64, 32, None, &[])
    );
    let dsa_base = pod!(DsaMqa256FwdParams; q_in => b[0], k_cache => b[8], v_cache => b[9], q_len => 1, topk => 2048, q_stride => 2048, n_heads => 8, scale => 0.0625);
    for (ns, sp, tids, out, po, pml) in [(1, 128, 0, b[4], 0, 0), (4, 4096, b[6], 0, b[10], b[11])]
    {
        dispatched!(fx, nc.dsa_mqa256_fwd(&mut fx.sink, &pod!(with dsa_base; num_splits => ns, start_pos => sp, topk_ids => tids, out => out, partial_o => po, partial_ml => pml), None, &[]));
    }
    dispatched!(
        fx,
        nc.dsa_mqa256_split_reduce(&mut fx.sink, b[10], b[11], b[4], 2, 8, 4, None, &[])
    );

    let (r0, r1, r2, mut r3) = (fx.region(0), fx.region(1), fx.region(2), fx.region(3));
    for hidden in [1024, 2048, 4096, 6144, 3000] {
        dispatched!(
            fx,
            misc.rmsnorm(
                &mut fx.sink,
                r0.as_typed_ref::<u16>().unwrap(),
                r1.as_typed_ref::<f32>().unwrap(),
                r3.as_typed_mut::<u16>().unwrap(),
                3,
                hidden,
                1e-6,
                None,
                &[]
            )
        );
    }
    dispatched!(
        fx,
        misc.residual_add_f16(
            &mut fx.sink,
            r0.as_typed_ref::<u16>().unwrap(),
            r1.as_typed_ref::<u16>().unwrap(),
            r3.as_typed_mut::<u16>().unwrap(),
            2,
            256,
            None,
            &[]
        )
    );
    dispatched!(
        fx,
        misc.residual_add_f16_inplace(
            &mut fx.sink,
            r3.as_typed_mut::<u16>().unwrap(),
            r0.as_typed_ref::<u16>().unwrap(),
            2,
            256,
            None,
            &[]
        )
    );
    dispatched!(
        fx,
        misc.embed_lookup(
            &mut fx.sink,
            r0.as_typed_ref::<u16>().unwrap(),
            r2.as_typed_ref::<i32>().unwrap(),
            r3.as_typed_mut::<u16>().unwrap(),
            4,
            2048,
            None,
            &[]
        )
    );
    dispatched!(
        fx,
        misc.gpu_argmax_f16_single(
            &mut fx.sink,
            r0.as_typed_ref::<u16>().unwrap(),
            r3.as_typed_mut::<i32>().unwrap(),
            None,
            2,
            1024,
            None,
            &[]
        )
    );
    dispatched!(
        fx,
        misc.gpu_argmax_f16_2stage(
            &mut fx.sink,
            b[0],
            b[1],
            None,
            b[2],
            b[3],
            2,
            65_536,
            None,
            &[]
        )
    );
    dispatched!(
        fx,
        misc.gpu_argmax_f32_single(&mut fx.sink, b[0], b[1], None, 2, 1024, None, &[])
    );
    dispatched!(
        fx,
        misc.gpu_argmax_f32_2stage(
            &mut fx.sink,
            b[0],
            b[1],
            None,
            b[2],
            b[3],
            2,
            65_536,
            None,
            &[]
        )
    );
    let top1_p = pod!(GpuArgmaxTop1ProbParams;
        logits => b[0],
        scratch_vals => b[1],
        scratch_idxs => b[2],
        scratch_sums => b[3],
        out_results => b[4],
        m => 1,
        vocab => 262_144
    );
    dispatched!(
        fx,
        misc.gpu_argmax_top1_prob_f32(&mut fx.sink, &top1_p, None, &[])
    );
    dispatched!(
        fx,
        misc.gpu_topk64_logits_f16(&mut fx.sink, b[0], b[1], b[2], 4, 32_768, None, None, &[])
    );
    let last_f16_unmasked = fx.sink.launches().last().expect("f16 unmasked launch");
    assert_eq!(
        (
            last_f16_unmasked.args.len(),
            last_f16_unmasked.device_ptr(4),
            last_f16_unmasked.scalar_i32(5),
        ),
        (6, Some(0), Some(0))
    );
    dispatched!(
        fx,
        misc.gpu_topk64_logits_f16(
            &mut fx.sink,
            b[0],
            b[1],
            b[2],
            4,
            32_768,
            Some((b[3], 1024)),
            None,
            &[]
        )
    );
    let last_f16_masked = fx.sink.launches().last().expect("f16 masked launch");
    assert_eq!(
        (
            last_f16_masked.args.len(),
            last_f16_masked.device_ptr(4),
            last_f16_masked.scalar_i32(5),
        ),
        (6, Some(b[3]), Some(1024))
    );
    dispatched!(
        fx,
        misc.gpu_topk64_logits_f32(&mut fx.sink, b[0], b[1], b[2], 4, 32_768, None, None, &[])
    );
    let last_f32_unmasked = fx.sink.launches().last().expect("f32 unmasked launch");
    assert_eq!(
        (
            last_f32_unmasked.args.len(),
            last_f32_unmasked.device_ptr(4),
            last_f32_unmasked.scalar_i32(5),
        ),
        (6, Some(0), Some(0))
    );
    dispatched!(
        fx,
        misc.gpu_topk64_logits_f32(
            &mut fx.sink,
            b[0],
            b[1],
            b[2],
            4,
            32_768,
            Some((b[3], 1024)),
            None,
            &[]
        )
    );
    let last_f32_masked = fx.sink.launches().last().expect("f32 masked launch");
    assert_eq!(
        (
            last_f32_masked.args.len(),
            last_f32_masked.device_ptr(4),
            last_f32_masked.scalar_i32(5),
        ),
        (6, Some(b[3]), Some(1024))
    );
    fx.run_noop("f16_to_f32 n=0", |s| {
        misc.f16_to_f32(s, b[0], b[1], 0, None, &[])
    });
    for n in [256, 13] {
        dispatched!(fx, misc.f16_to_f32(&mut fx.sink, b[0], b[1], n, None, &[]));
    }
    dispatched!(
        fx,
        misc.capture_aux_slice(&mut fx.sink, b[0], b[1], 2, 2048, 3, 1, None, &[])
    );
    for hidden in [2048, 3040] {
        let p = pod!(Eagle3DualRmsnormConcatParams; h_state => b[0], embed => b[1], hidden_ln_w => b[2], input_ln_w => b[3], qkv_in_2h => b[4], residual_out => b[5], hidden => hidden, eps => 1e-6, norm_before_residual => 1);
        dispatched!(
            fx,
            misc.eagle3_dual_rmsnorm_concat(&mut fx.sink, &p, 2, None, &[])
        );
    }
}

fn run_misc_hc_and_ple(cat: &KernelCatalog, fx: &mut Fixture) {
    let misc = MiscKernels::new(cat);
    let b = fx.b;

    for (fmt, hidden, m, prev) in [
        (DhcWeightFormat::W4A16, 2048, 1, false),
        (DhcWeightFormat::Q8_0, 2560, 2, true),
    ] {
        let p = pod!(Dhc4NormDownSiluParams; x_hc => b[0], hc_norm_w => b[1], inject_w_f16 => b[2], down_w => b[3], down_s => b[4], out_normed => b[5], out_mid_pad => b[6], out_post => b[7], prev_block_out => if prev { b[8] } else { 0 }, prev_h_post => if prev { b[9] } else { 0 }, x_hc_injected_out => if prev { b[10] } else { 0 }, hidden => hidden, lowrank => 128, up_k_pad => 256, eps => 1e-6);
        dispatched!(
            fx,
            misc.dhc4_fused_norm_down_silu(&mut fx.sink, fmt, &p, m, None, &[])
        );
    }
    for (fmt, hidden, up_k_pad, m) in [
        (DhcWeightFormat::W4A16, 2048, 256, 1),
        (DhcWeightFormat::Q8_0, 2560, 384, 2),
    ] {
        let p = args!(DhcUpGatedMixArgs; format => fmt, mid_pad => b[6], hc_normed => b[5], up_w => b[3], up_s => b[4], out_mixed => b[7], hidden => hidden, up_k_pad => up_k_pad, m => m);
        dispatched!(
            fx,
            misc.dhc4_fused_up_gated_mix(&mut fx.sink, &p, None, &[])
        );
    }
    let f2k = args!(DhcFused2kArgs; format => DhcWeightFormat::Q8_0, x_hc => b[0], hc_norm_w => b[1], inject_w_f16 => None, down_w => b[2], down_s => b[3], up_w => b[4], up_s => b[5], hc_normed_scratch => b[6], hc_mid_pad_scratch => b[7], out_mixed => b[8], out_post => None, hidden => 2560, lowrank => 128, up_k_pad => 256, eps => 1e-6, m => 2, prev_block_out => None, prev_h_post => None, x_hc_injected_out => None);
    dispatched!(fx, misc.dhc4_fused_2k(&mut fx.sink, &f2k, None, &[]));
    dispatched!(
        fx,
        misc.hc_input_mix(
            &mut fx.sink,
            b[0],
            b[1],
            b[2],
            2048,
            2,
            Some(b[3]),
            Some(b[4])
        )
    );
    dispatched!(
        fx,
        misc.hc_block_inject(&mut fx.sink, b[0], b[1], b[2], b[3], 2048, 2, Some(b[4]))
    );
    for (hidden, wb, wr) in [(2048, true, true), (2080, false, false)] {
        dispatched!(
            fx,
            misc.hc_dual_block_inject_with_residual(
                &mut fx.sink,
                b[0],
                b[1],
                b[2],
                wb.then_some(b[3]),
                wb.then_some(b[4]),
                b[5],
                hidden,
                2,
                wr.then_some(b[6])
            )
        );
    }
    dispatched!(
        fx,
        misc.dhc_4stream_rmsnorm_inject_post(
            &mut fx.sink,
            b[0],
            b[1],
            Some(b[2]),
            b[3],
            Some(b[4]),
            2048,
            1e-6,
            2
        )
    );
    dispatched!(fx, misc.dhc_silu_pad(&mut fx.sink, b[0], b[1], 128, 256, 2));
    dispatched!(
        fx,
        misc.dhc_gated_mix(&mut fx.sink, b[0], b[1], b[2], 2048, 2)
    );
    let ple = pod!(RealPleGateConvAddParams; ple_key => b[0], ple_val => b[1], x_hc_inout => b[2], norm_key_w => b[3], norm_query_w => b[4], norm_conv_w => b[5], conv_w => b[6], conv_hist => b[7], hidden => 2048, eps => 1e-6);
    dispatched!(fx, misc.real_ple_gate_conv_add(&mut fx.sink, &ple, 12));
}

fn run_loop_and_dflash2(cat: &KernelCatalog, fx: &mut Fixture) {
    let (loops, df2) = (LoopKernels::new(cat), Dflash2Kernels::new(cat));
    let b = fx.b;

    let swa = pod!(SwaAttnDecodeParams; q_in => b[0], r_in => b[1], gate_in => b[2], sinks => b[3], k_cache => b[4], v_cache => b[5], k_scales => b[6], v_scales => b[7], out => b[8], pos_imm => 511, max_kv_slots => 4096, d_rel => 16, is_global => 1);
    for sk in [0, 8] {
        dispatched!(
            fx,
            loops.swa_attn_decode(&mut fx.sink, &swa, (16, 4), sk, None, &[])
        );
    }
    let ver = pod!(SwaAttnVerifyParams; q_in => b[0], r_in => b[1], gate_in => b[2], k_cache => b[3], v_cache => b[4], sinks => b[5], out => b[6], num_heads => 16, pos_start => 508, swa_window => 256, q_stride => 2048, r_stride => 256, gate_stride => 2048, sinks_stride => 16, d_rel => 16, max_kv_slots => 4096, rel_ext => 16);
    for (q8, sk) in [(false, 4), (true, 8)] {
        let p = pod!(with ver; k_scales => if q8 { b[7] } else { 0 }, v_scales => if q8 { b[8] } else { 0 }, rel_logits_proj => if q8 { b[9] } else { 0 });
        dispatched!(
            fx,
            loops.swa_attn_verify(&mut fx.sink, &p, (4, 4), sk, None, &[])
        );
    }
    let dn = pod!(InklingDepthNormParams; x => b[0], out0 => b[1], norm0 => b[2], hidden => INKLING_HIDDEN, n_out => 1, eps => 1e-6);
    dispatched!(fx, loops.inkling_depth_norm(&mut fx.sink, &dn, 1));
    let ctrl = pod!(InklingControllerV2Params; x0 => b[0], cp_q0 => b[1], out0 => b[2], saved => b[3], prior_last => b[4], w_down => b[5], w_up_forget => b[6], w_up_gain => b[7], norm0 => b[8], msg_scratch => b[9], cat_scratch => b[10], d_scratch => b[10] + 16_384, n_streams => 1, hidden => INKLING_HIDDEN, eps => 1e-6);
    dispatched!(fx, loops.inkling_controller_v2(&mut fx.sink, &ctrl, 1));
    let qrgs = pod!(InklingQrgsKvW4a16Params; in_q => b[0], in_k => b[1], in_v => b[2], qrgs_w => b[3], qrgs_s => b[4], wk_w => b[5], wk_s => b[6], wv_w => b[7], wv_s => b[8], qrgs_out => b[9], k_out => b[10], v_out => b[11]);
    dispatched!(
        fx,
        loops.inkling_qrgs_kv_w4a16(&mut fx.sink, &qrgs, 2048, 512, INKLING_HIDDEN)
    );
    let prep_base = pod!(InklingAttnPrepStoreQ8Params; qrgs => b[0], k_proj => b[1], v_proj => b[2], k_sconv_w => b[3], v_sconv_w => b[4], k_ring => b[5], v_ring => b[6], q_clip_scale => b[7], rel_clip_scale => b[8], k_cache => b[9], k_scales => b[10], v_cache => b[11], v_scales => b[11] + 4_096, num_heads => 16, num_kv_heads => 4, head_dim => 128, d_rel => 16, hidden => INKLING_HIDDEN, max_kv_slots => 4096, pos_imm => 12, eps => 1e-6);
    for gl in [false, true] {
        let p = pod!(with prep_base; in_k => if gl { b[0] } else { 0 }, in_v => if gl { b[1] } else { 0 }, k_sconv_proj => if gl { b[2] } else { 0 }, v_sconv_proj => if gl { b[3] } else { 0 });
        dispatched!(fx, loops.inkling_attn_prep_store_q8(&mut fx.sink, &p, gl));
    }
    let oproj = pod!(InklingOProjSconvResParams; x => b[0], o_w => b[1], o_s => b[2], w_static => b[3], ring => b[4], res_in => b[5], out => b[6], hidden => INKLING_HIDDEN, q_dim => 2048, pos_imm => 12);
    dispatched!(fx, loops.inkling_o_proj_sconv_res(&mut fx.sink, &oproj));
    let irouter = pod!(MoeRouter512Stage2Params; x => b[0], logits_scratch => b[5], score_bias => b[2], out_ids => b[3], out_wts => b[4], out_k_eff => b[6], m => 2, num_experts => 128, hidden => 2048, top_k => 8, moe_min_k => 4, use_sigmoid => 1, norm_topk_prob => 1, accum_k_eff => 1, route_scale => 1.0, moe_top_p => 0.9);
    dispatched!(
        fx,
        MoeKernels::new(cat).moe_router_512_topk_prefill(&mut fx.sink, b[1], None, &irouter)
    );
    let igu = pod!(MoeM1GateUpParams; x => b[0], experts_qw => b[1], experts_sc => b[2], active_expert_ids => b[3], out_mid => b[4], inter => 1024, act_p0 => 7.0, act_p1 => 7.0);
    dispatched!(
        fx,
        loops.inkling_moe_gate_up_swiglu(&mut fx.sink, &igu, 8, 2048)
    );
    let idn = pod!(MoeDownSconvResParams; x_mid => b[0], experts_qw => b[1], experts_sc => b[2], active_expert_ids => b[3], active_expert_weights => b[4], w_static => b[5], ring => b[6], res_in => b[7], out => b[8], num_active => 8, hidden => INKLING_HIDDEN, inter => 1024, pos_imm => 12);
    dispatched!(fx, loops.inkling_moe_down_sconv_res(&mut fx.sink, &idn));
    dispatched!(fx, loops.inkling_f16_softcap_argmax(&mut fx.sink, &args!(InklingF16SoftcapArgmaxArgs; logits_f16 => b[0], logits_f32_out => Some(b[1]), out_token => b[2], draft_vocab_map => None, argmax_vals => b[3], argmax_idxs => b[4], active_vocab => 65_536, argmax_vocab => 65_536, softcap => 30.0)));
    dispatched!(fx, loops.inkling_sconv_res_batched(&mut fx.sink, &args!(InklingSconvResBatchedArgs; cur_in => b[0], w_static => b[1], ring => b[2], res_in => Some(b[3]), out => b[4], hidden => INKLING_HIDDEN, batch_m => 4, pos_imm => 12, pos_dev => None)));

    let kv_app = pod!(Dflash2KvAppendParams; kv_in => b[0], k_ctx => b[1], v_ctx => b[2], m => 4, pos_start => 0, n_kv_heads => 8, kv_ring_cap => 128, rms_eps => 1e-6);
    dispatched!(fx, df2.dflash2_kv_append(&mut fx.sink, &kv_app));
    for hidden in [2048, 4096, 6144] {
        let p = pod!(Dflash2RmsnormF32ToF16Params; x_f32 => b[0], weight => b[1], out_f16 => b[2], hidden => hidden, eps => 1e-6);
        dispatched!(fx, df2.dflash2_rmsnorm_f32_to_f16(&mut fx.sink, &p, 4));
    }
    dispatched!(fx, df2.dflash2_fused_conv_proj_prep(&mut fx.sink, &args!(Dflash2FusedConvProjPrepArgs; norm_x => b[0], conv_base => b[1], conv_proj_w => b[2], conv_proj_s => b[3], out_delta_kernels => b[4], out_conv_f16 => b[5], block_size => 4, hidden => 2048)));
    let rconv = pod!(Dflash2FusedRmsnormConvPrepParams; residual_f32 => b[0], norm_w => b[1], conv_base => b[2], conv_proj_w => b[3], conv_proj_s => b[4], out_delta_kernels => b[5], out_conv_f16 => b[6], hidden => 2048, eps => 1e-6);
    for out_norm in [0, b[7]] {
        dispatched!(
            fx,
            df2.dflash2_fused_rmsnorm_conv_prep(
                &mut fx.sink,
                &pod!(with rconv; out_norm_f16 => out_norm),
                4
            )
        );
    }
    let bidir = pod!(Dflash2FusedQkvBidirAttnParams; qkv => b[0], q_norm => b[1], k_norm => b[2], rope_lo => b[3], rope_hi => b[4], k_ctx => b[5], v_ctx => b[6], attn_out => b[7], pos_ctx_dev => b[0], block_size => 8, n_heads => 16, n_kv_heads => 4, eff_window => 256, kv_ring_cap => 1024, rms_eps => 1e-6);
    dispatched!(
        fx,
        df2.dflash2_fused_qkv_bidir_attn_dev(&mut fx.sink, &bidir)
    );
    let fin = pod!(Dflash2FusedConvFinishRmsnormParams; x_in => b[0], residual_f32 => b[1], norm_w => b[2], out_norm_f16 => b[3], block_size => 4, eps => 1e-6);
    for (wc, hidden) in [(false, 2048), (true, 4096)] {
        let p = pod!(with fin; base_kernel_finish => if wc { b[4] } else { 0 }, delta_kernels => if wc { b[5] } else { 0 }, hidden => hidden, norm_row_offset => i32::from(wc), norm_rows => if wc { 3 } else { -1 });
        dispatched!(fx, df2.dflash2_fused_conv_finish_rmsnorm(&mut fx.sink, &p));
    }
    for is_f16 in [true, false] {
        let p = args!(Dflash2TopkCandidatesArgs; is_f16 => is_f16, logits => b[0], out_vals => b[1], out_ids => b[2], draft_vocab_map => is_f16.then_some(b[3]), scratch_vals => b[4], scratch_ids => b[5], block_size => 4, vocab => 65_536);
        dispatched!(fx, df2.dflash2_topk_candidates(&mut fx.sink, &p));
    }
    dispatched!(fx, df2.dflash2_selector_gates(&mut fx.sink, &args!(Dflash2SelectorGatesArgs; final_hidden => b[0], h_proj => b[1], out_gates => b[2], steps => 4, rank => 64, hidden => 2048)));
}

#[test]
fn attn_and_gqa64_ops_validate_against_schema() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    run_attn_and_gqa64(&cat, &mut fx);
    assert!(fx.sink.launch_count() > 0);
}

#[test]
fn gdn_and_mla_ops_validate_against_schema() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    run_gdn_and_mla(&cat, &mut fx);
    assert!(fx.sink.launch_count() > 0);
}

#[test]
fn nemochonk_and_misc_ops_validate_against_schema() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    run_nemochonk_and_misc(&cat, &mut fx);
    run_misc_hc_and_ple(&cat, &mut fx);
    assert!(fx.sink.launch_count() > 0);
}

#[test]
fn loop_and_dflash2_ops_validate_against_schema() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    run_loop_and_dflash2(&cat, &mut fx);
    assert!(fx.sink.launch_count() > 0);
}

#[test]
fn gpu_argmax_top1_prob_f32_validates_two_stage_launch_and_schema() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    let misc = MiscKernels::new(&cat);
    let b = fx.b;

    let p1 = pod!(GpuArgmaxTop1ProbParams;
        logits => b[0], scratch_vals => b[1], scratch_idxs => b[2],
        scratch_sums => b[3], out_results => b[4], m => 1, vocab => 262_144);
    let p4 = pod!(with p1; m => 4);

    misc.gpu_argmax_top1_prob_f32(&mut fx.sink, &p1, None, &[])
        .unwrap();
    xedeek_gpu::ComputeSink::append_barrier(&mut fx.sink).unwrap();
    misc.gpu_argmax_top1_prob_f32(&mut fx.sink, &p4, None, &[])
        .unwrap();

    let launches = fx.sink.launches();
    assert_eq!(launches.len(), 4);
    let p1_bytes = p1.to_le_bytes();
    let p4_bytes = p4.to_le_bytes();

    assert!(launches[0]
        .kernel_name
        .contains("launch_gpu_argmax_top1_prob_f32_stage1"));
    assert_eq!(launches[0].group_size, GroupSize::new(32, 1, 1));
    assert_eq!(launches[0].group_count, GroupCount::new(32, 1, 1));
    assert_eq!(launches[0].pod_bytes(0), Some(p1_bytes.as_slice()));

    assert!(launches[1]
        .kernel_name
        .contains("launch_gpu_argmax_top1_prob_f32_stage2"));
    assert_eq!(launches[1].group_size, GroupSize::d1(16));
    assert_eq!(launches[1].group_count, GroupCount::d1(1));
    assert_eq!(launches[1].pod_bytes(0), Some(p1_bytes.as_slice()));

    assert!(launches[2]
        .kernel_name
        .contains("launch_gpu_argmax_top1_prob_f32_stage1"));
    assert_eq!(launches[2].group_size, GroupSize::new(32, 1, 1));
    assert_eq!(launches[2].group_count, GroupCount::new(32, 4, 1));
    assert_eq!(launches[2].pod_bytes(0), Some(p4_bytes.as_slice()));

    assert!(launches[3]
        .kernel_name
        .contains("launch_gpu_argmax_top1_prob_f32_stage2"));
    assert_eq!(launches[3].group_size, GroupSize::d1(16));
    assert_eq!(launches[3].group_count, GroupCount::d1(1));
    assert_eq!(launches[3].pod_bytes(0), Some(p4_bytes.as_slice()));
}

#[test]
fn gqa_flash_decoding_routes_short_seq_through_split1_to_avoid_merge_hazard() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    let attn = AttnKernels::new(&cat);
    let b = fx.b;
    let base = pod!(GqaFlashDecodeParams;
        q_rot => b[5], k_pages => b[0], k_scales => b[1],
        v_pages => b[2], v_scales => b[3], page_table => b[4],
        attn_out => b[7], m => 1, pos_start_imm => 16, n_heads => 32, n_kv_heads => 8);

    // M=1 at pos=16..=27 (seq_len=17..=28) must stay on SPLIT_KV=1; pos=28 (seq_len=29) switches to SPLIT_KV=16.
    attn.gqa_flash_decoding(&mut fx.sink, &base, KvQuantMode::Q8_0, None, &[])
        .unwrap();
    xedeek_gpu::ComputeSink::append_barrier(&mut fx.sink).unwrap();
    attn.gqa_flash_decoding(
        &mut fx.sink,
        &pod!(with base; pos_start_imm => 27),
        KvQuantMode::Q8_0,
        None,
        &[],
    )
    .unwrap();
    xedeek_gpu::ComputeSink::append_barrier(&mut fx.sink).unwrap();
    attn.gqa_flash_decoding(
        &mut fx.sink,
        &pod!(with base; pos_start_imm => 28),
        KvQuantMode::Q8_0,
        None,
        &[],
    )
    .unwrap();
    xedeek_gpu::ComputeSink::append_barrier(&mut fx.sink).unwrap();
    // M=4 multi-token verify at pos=27 (tok 0 has seq_len=28) stays on SPLIT_KV=1; pos=28 uses GQA-group.
    attn.gqa_flash_decoding(
        &mut fx.sink,
        &pod!(with base; m => 4, pos_start_imm => 27),
        KvQuantMode::Q8_0,
        None,
        &[],
    )
    .unwrap();
    xedeek_gpu::ComputeSink::append_barrier(&mut fx.sink).unwrap();
    attn.gqa_flash_decoding(
        &mut fx.sink,
        &pod!(with base; m => 4, pos_start_imm => 28),
        KvQuantMode::Q8_0,
        None,
        &[],
    )
    .unwrap();
    xedeek_gpu::ComputeSink::append_barrier(&mut fx.sink).unwrap();
    // Ring-capped KV with kv_cap=28 also stays on SPLIT_KV=1 even at large pos_start_imm.
    attn.gqa_flash_decoding(
        &mut fx.sink,
        &pod!(with base; pos_start_imm => 128, kv_cap => 28),
        KvQuantMode::Q8_0,
        None,
        &[],
    )
    .unwrap();

    let launches = fx.sink.launches();
    assert_eq!(launches.len(), 6);
    assert!(launches[0]
        .kernel_name
        .contains("launch_gqa_flash_decoding_slmILi1ELNS_11KvQuantModeE0EE"));
    assert!(launches[1]
        .kernel_name
        .contains("launch_gqa_flash_decoding_slmILi1ELNS_11KvQuantModeE0EE"));
    assert!(launches[2]
        .kernel_name
        .contains("launch_gqa_flash_decoding_slmILi16ELNS_11KvQuantModeE0EE"));
    assert!(launches[3]
        .kernel_name
        .contains("launch_gqa_flash_decoding_slmILi1ELNS_11KvQuantModeE0EE"));
    assert!(launches[4]
        .kernel_name
        .contains("launch_gqa_group_flash_decodingILi4ELi8ELNS_11KvQuantModeE0EE"));
    assert!(launches[5]
        .kernel_name
        .contains("launch_gqa_flash_decoding_slmILi1ELNS_11KvQuantModeE0EE"));
}

#[test]
fn gqa_hd64_and_split128_forward_sinks_and_split_policy() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    let attn = AttnKernels::new(&cat);
    let b = fx.b;
    let scratch = fx
        .sink
        .alloc(
            "split128_scratch",
            AttnKernels::gqa_decode_128_split_scratch_bytes(1, 16) as u64,
        )
        .unwrap();
    let hd64 = pod!(GqaFlashDecodeParams;
        q_rot => b[5], k_pages => b[0], k_scales => b[1],
        v_pages => b[2], v_scales => b[3], page_table => b[4],
        sinks => b[6], attn_out => b[7], m => 1, pos_start_imm => 16,
        n_heads => 32, n_kv_heads => 8, q_dim => 32 * 64, swa_window => 128, swa_ring_cap => 256);
    let hd128 = pod!(GqaFlashDecodeParams;
        q_rot => b[5], k_pages => b[0], k_scales => b[1],
        v_pages => b[2], v_scales => b[3], page_table => b[4],
        sinks => b[6], attn_out => b[7], m => 1, pos_start_imm => 512,
        n_heads => 16, n_kv_heads => 4);

    attn.gqa_flash_decoding(&mut fx.sink, &hd64, KvQuantMode::Q8_0, None, &[])
        .unwrap();
    xedeek_gpu::ComputeSink::append_barrier(&mut fx.sink).unwrap();
    attn.gqa_flash_decoding(
        &mut fx.sink,
        &pod!(with hd64; pos_start_imm => 63),
        KvQuantMode::Q8_0,
        None,
        &[],
    )
    .unwrap();
    xedeek_gpu::ComputeSink::append_barrier(&mut fx.sink).unwrap();
    attn.gqa_decode_128_split(&mut fx.sink, &hd128, scratch, KvQuantMode::Q8_0, None, &[])
        .unwrap();

    let launches = fx.sink.launches();
    assert_eq!(launches.len(), 4);
    assert!(launches[0]
        .kernel_name
        .contains("launch_gqa_flash_decoding_slmILi1ELNS_11KvQuantModeE0EE"));
    assert!(launches[1]
        .kernel_name
        .contains("launch_gqa_flash_decoding_slmILi16ELNS_11KvQuantModeE0EE"));
    assert!(launches[2]
        .kernel_name
        .contains("launch_gqa_decode_128_split_s1"));
    let s1_pod = launches[2].pod_bytes(0).expect("split128 s1 pod");
    let sinks_off = core::mem::offset_of!(GqaFlashDecodeParams, sinks);
    assert_eq!(
        u64::from_le_bytes(s1_pod[sinks_off..sinks_off + 8].try_into().unwrap()),
        b[6]
    );
}
