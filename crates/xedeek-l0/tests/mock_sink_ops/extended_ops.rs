//! Extended offline integration tests covering the remaining 64 `xedeek-l0` ops facades
//! against both [`KernelCatalog::mock_all`] and (when present on disk) the real compiled
//! `.zebin_pack` `.ze_info` argument schemas.

use super::{alloc_paged_kv, KernelCatalog, RecordingComputeSink};
use xedeek_l0::{
    resolve_kernels_path, resolve_pack_path, AttnGateType, AttnKernels,
    Dflash2FusedConvFinishRmsnormParams, Dflash2FusedConvProjPrepArgs,
    Dflash2FusedQkvBidirAttnParams, Dflash2Kernels, Dflash2RmsnormF32ToF16Params,
    Dflash2SelectorGatesArgs, Dflash2TopkCandidatesArgs, Dhc4NormDownSiluParams, DhcUpGatedMixArgs,
    DhcWeightFormat, GdnKernels, GdnRecurrentBatchedParams, GdnRestoreReplay36lParams,
    GqaSparseDecode256Params, GqaUsmSparseDecode256Params, GroupCount, GroupSize,
    InklingAttnPrepStoreQ8Params, InklingOProjSconvResParams, InklingQrgsKvW4a16Params,
    InklingSconvResBatchedArgs, LoopKernels, MiscKernels, MoeDownSconvResParams, NemoChonkKernels,
    QknormPropeKvwriteWithIdxParams, SwaAttnVerifyParams, ZebinPack, INKLING_HIDDEN,
};

pub(crate) fn make_sink(require_schema: bool) -> RecordingComputeSink {
    RecordingComputeSink::strict().with_require_schema(require_schema)
}

pub(crate) fn alloc_moe_groups(sink: &mut RecordingComputeSink, tag: &str) -> [u64; 5] {
    [
        sink.alloc(format!("{tag}_slots"), 4_096).unwrap(),
        sink.alloc(format!("{tag}_cnt"), 4_096).unwrap(),
        sink.alloc(format!("{tag}_ids"), 4_096).unwrap(),
        sink.alloc(format!("{tag}_pairs"), 4_096).unwrap(),
        sink.alloc(format!("{tag}_wts"), 4_096).unwrap(),
    ]
}

fn run_extended_attn_ops(catalog: &KernelCatalog, require_schema: bool) {
    let attn = AttnKernels::new(catalog);
    let mut sink = make_sink(require_schema);

    let kv_vram = alloc_paged_kv(&mut sink, "vram");
    let kv_host = alloc_paged_kv(&mut sink, "host");
    let qkv = sink.alloc("qkv", 65_536).unwrap();
    let q_norm = sink.alloc("q_norm", 1_024).unwrap();
    let k_norm = sink.alloc("k_norm", 1_024).unwrap();
    let cos = sink.alloc("cos", 16_384).unwrap();
    let sin = sink.alloc("sin", 16_384).unwrap();
    let q_out = sink.alloc("q_out", 32_768).unwrap();
    let idx_qk = sink.alloc("idx_qk", 16_384).unwrap();
    let idx_qn = sink.alloc("idx_qn", 1_024).unwrap();
    let idx_kn = sink.alloc("idx_kn", 1_024).unwrap();
    let q_idx = sink.alloc("q_idx", 16_384).unwrap();
    let k_idx = sink.alloc("k_idx", 16_384).unwrap();
    let gate = sink.alloc("gate", 32_768).unwrap();
    let row_slots = sink.alloc("row_slots", 16_384).unwrap();
    let row_counts = sink.alloc("row_counts", 1_024).unwrap();
    let attn_out = sink.alloc("attn_out", 32_768).unwrap();
    let scratch = sink
        .alloc(
            "split_scratch",
            AttnKernels::gqa_decode_256_split_scratch_bytes(2, 24) as u64,
        )
        .unwrap();

    let mut idx_p = QknormPropeKvwriteWithIdxParams {
        qkv,
        rope_cos: cos,
        rope_sin: sin,
        q_out,
        k_pages: kv_vram.k_pages,
        k_scales: kv_vram.k_scales,
        v_pages: kv_vram.v_pages,
        v_scales: kv_vram.v_scales,
        page_table: kv_vram.page_table,
        idx_qk_f16: idx_qk,
        idx_q_norm: idx_qn,
        idx_k_norm: idx_kn,
        q_idx_out: q_idx,
        k_idx_cache: k_idx,
        pos_start_imm: 32,
        n_heads: 16,
        n_kv_heads: 2,
        m: 2,
        idx_compress: 4,
        eps: 1e-6,
        ..Default::default()
    };
    attn.qknorm_prope_kvwrite_with_idx(&mut sink, &idx_p, None, &[])
        .unwrap();
    let idx_no_norm = sink.last_launch().unwrap().clone();
    assert!(idx_no_norm
        .kernel_name
        .contains("qknorm_prope_kvwrite_with_idx_implILb0EE"));
    assert_eq!(idx_no_norm.group_size, GroupSize::d1(8));
    assert_eq!(idx_no_norm.group_count, GroupCount::d1(7));

    idx_p.q_norm = q_norm;
    idx_p.k_norm = k_norm;
    attn.qknorm_prope_kvwrite_with_idx(&mut sink, &idx_p, None, &[])
        .unwrap();
    let idx_with_norm = sink.last_launch().unwrap();
    assert!(idx_with_norm
        .kernel_name
        .contains("qknorm_prope_kvwrite_with_idx_implILb1EE"));
    assert_eq!(idx_no_norm.args.len(), 1);
    assert_eq!(idx_with_norm.args.len(), 1);
    assert_eq!(
        idx_with_norm.args[0].as_scalar_bytes().unwrap().len(),
        xedeek_l0::QknormPropeKvwriteWithIdxParams::BYTE_SIZE
    );

    idx_p.idx_compress = 0;
    assert!(attn
        .qknorm_prope_kvwrite_with_idx(&mut sink, &idx_p, None, &[])
        .is_err());

    let mut sparse = GqaSparseDecode256Params {
        q_rot: q_out,
        attn_gate: gate,
        k_pages: kv_vram.k_pages,
        k_scales: kv_vram.k_scales,
        v_pages: kv_vram.v_pages,
        v_scales: kv_vram.v_scales,
        page_table: kv_vram.page_table,
        row_slots,
        row_counts,
        out: attn_out,
        m: 2,
        n_heads: 16,
        n_kv_heads: 2,
        row_slot_stride: 64,
        ..Default::default()
    };
    attn.gqa_sparse_decode_256(&mut sink, &sparse, AttnGateType::Sigmoid, None, &[])
        .unwrap();
    let sp_rec = sink.last_launch().unwrap();
    assert!(sp_rec
        .kernel_name
        .contains("gqa_sparse_decode_256_implILNS_12AttnGateTypeE2ELb1ELi32EE"));
    assert_eq!(sp_rec.group_size, GroupSize::d1(32));
    assert_eq!(sp_rec.group_count, GroupCount::d1(32));

    sink.clear_launches();
    attn.gqa_sparse_decode_256_split(
        &mut sink,
        &sparse,
        AttnGateType::Sigmoid,
        scratch,
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("gqa_sparse_decode_256_split_s1_implILi16ELi8EE"));
    assert_eq!(sink.launches()[0].group_size, GroupSize::d1(64));
    assert_eq!(sink.launches()[0].group_count, GroupCount::d1(64));
    assert!(sink.launches()[1]
        .kernel_name
        .contains("gqa_decode_256_split_s2_implILNS_12AttnGateTypeE2ELb1ELi16EE"));

    sink.clear_launches();
    sparse.n_heads = 24;
    sparse.attn_gate = 0;
    attn.gqa_sparse_decode_256_split(&mut sink, &sparse, AttnGateType::None, scratch, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("gqa_sparse_decode_256_split_s1_implILi16ELi4EE"));

    sink.clear_launches();
    sparse.n_heads = 20;
    sparse.n_kv_heads = 1;
    attn.gqa_sparse_decode_256_split(&mut sink, &sparse, AttnGateType::None, scratch, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 1);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("gqa_sparse_decode_256_implILNS_12AttnGateTypeE0ELb0ELi32EE"));

    sparse.row_slot_stride = 0;
    assert!(attn
        .gqa_sparse_decode_256(&mut sink, &sparse, AttnGateType::None, None, &[])
        .is_err());
    assert!(attn
        .gqa_sparse_decode_256_split(&mut sink, &sparse, AttnGateType::None, scratch, None, &[])
        .is_err());

    let mut usm = GqaUsmSparseDecode256Params {
        q_rot: q_out,
        attn_gate: gate,
        k_pages_v: kv_vram.k_pages,
        k_scales_v: kv_vram.k_scales,
        v_pages_v: kv_vram.v_pages,
        v_scales_v: kv_vram.v_scales,
        page_table_v: kv_vram.page_table,
        k_pages_h: kv_host.k_pages,
        k_scales_h: kv_host.k_scales,
        v_pages_h: kv_host.v_pages,
        v_scales_h: kv_host.v_scales,
        page_table_h: kv_host.page_table,
        row_slots,
        row_counts,
        out: attn_out,
        m: 2,
        n_heads: 16,
        n_kv_heads: 2,
        row_slot_stride: 64,
        vram_cap_tokens: 1024,
        ..Default::default()
    };
    attn.gqa_usm_sparse_decode_256(&mut sink, &usm, AttnGateType::Swish, None, &[])
        .unwrap();
    let usm_rec = sink.last_launch().unwrap();
    assert!(usm_rec
        .kernel_name
        .contains("gqa_usm_sparse_decode_256_implILNS_12AttnGateTypeE1ELb1ELi32EE"));
    assert_eq!(usm_rec.group_size, GroupSize::d1(32));
    assert_eq!(usm_rec.group_count, GroupCount::d1(32));

    sink.clear_launches();
    attn.gqa_usm_sparse_decode_256_split(&mut sink, &usm, AttnGateType::Swish, scratch, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("gqa_usm_sparse_decode_256_split_s1_implILi16ELi8EE"));
    assert!(sink.launches()[1]
        .kernel_name
        .contains("gqa_decode_256_split_s2_implILNS_12AttnGateTypeE1ELb1ELi16EE"));

    sink.clear_launches();
    usm.n_heads = 24;
    usm.attn_gate = 0;
    attn.gqa_usm_sparse_decode_256_split(&mut sink, &usm, AttnGateType::None, scratch, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("gqa_usm_sparse_decode_256_split_s1_implILi16ELi4EE"));

    sink.clear_launches();
    usm.n_heads = 20;
    usm.n_kv_heads = 1;
    attn.gqa_usm_sparse_decode_256_split(&mut sink, &usm, AttnGateType::None, scratch, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 1);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("gqa_usm_sparse_decode_256_implILNS_12AttnGateTypeE0ELb0ELi32EE"));

    usm.vram_cap_tokens = -1;
    assert!(attn
        .gqa_usm_sparse_decode_256(&mut sink, &usm, AttnGateType::None, None, &[])
        .is_err());
    assert!(attn
        .gqa_usm_sparse_decode_256_split(&mut sink, &usm, AttnGateType::None, scratch, None, &[])
        .is_err());
}

fn run_extended_gdn_ops(catalog: &KernelCatalog, require_schema: bool) {
    let gdn = GdnKernels::new(catalog);
    let mut sink = make_sink(require_schema);

    let qkv = sink.alloc("qkv", 65_536).unwrap();
    let z = sink.alloc("z", 32_768).unwrap();
    let a = sink.alloc("a", 4_096).unwrap();
    let b = sink.alloc("b", 4_096).unwrap();
    let a_log = sink.alloc("a_log", 1_024).unwrap();
    let dt_bias = sink.alloc("dt_bias", 1_024).unwrap();
    let norm_w = sink.alloc("norm_w", 4_096).unwrap();
    let rec_state = sink.alloc("rec_state", 131_072).unwrap();
    let rec_spec = sink.alloc("rec_spec", 131_072).unwrap();
    let out = sink.alloc("out", 32_768).unwrap();
    let conv_snap = sink.alloc("conv_snap", 65_536).unwrap();
    let conv_base = sink.alloc("conv_base", 65_536).unwrap();
    let layer_w = sink.alloc("layer_w", 16_384).unwrap();

    let mut rec = GdnRecurrentBatchedParams {
        qkv_conv: qkv,
        z,
        a,
        b,
        a_log,
        dt_bias,
        norm_w,
        rec_src: rec_state,
        rec_dst: rec_spec,
        out,
        m: 4,
        num_v_heads: 32,
        eps: 1e-6,
        q_scale: 0.088_388_35,
        ..Default::default()
    };
    gdn.gdn_recurrent_batched_pingpong(&mut sink, &rec, 16, AttnGateType::Swish, None, &[])
        .unwrap();
    let gated = sink.last_launch().unwrap();
    assert!(gated
        .kernel_name
        .contains("launch_gdn_recurrent_batched_pingpongILNS_12AttnGateTypeE1ELb1EE"));
    assert_eq!(gated.group_size, GroupSize::new(32, 1, 1));
    assert_eq!(gated.group_count, GroupCount::new(1, 32, 1));

    rec.z = 0;
    gdn.gdn_recurrent_batched_pingpong(&mut sink, &rec, 16, AttnGateType::None, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_gdn_recurrent_batched_pingpongILNS_12AttnGateTypeE0ELb0EE"));

    rec.m = 1;
    assert!(gdn
        .gdn_recurrent_batched_pingpong(&mut sink, &rec, 16, AttnGateType::None, None, &[])
        .is_err());

    let mut replay = GdnRestoreReplay36lParams {
        conv_snap,
        rec_snap: rec_state,
        conv_base,
        rec_base: rec_spec,
        replay_qkv: qkv,
        replay_a: a,
        replay_b: b,
        d_layer_weights: layer_w,
        n_valid: 4,
        replay_max_m: 4,
        pos_start: 10,
        num_v_heads: 32,
        eps: 1e-6,
        ..Default::default()
    };
    gdn.gdn_restore_and_replay_36l(&mut sink, &replay, 36, 16, None, &[])
        .unwrap();
    let rep_rec = sink.last_launch().unwrap();
    assert!(rep_rec
        .kernel_name
        .contains("launch_gdn_restore_and_replay_36l_implILb1EE"));
    assert_eq!(rep_rec.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(rep_rec.group_count, GroupCount::new(1, 36 * 32, 1));

    // n_valid == 0 falls back to state copy.
    replay.n_valid = 0;
    gdn.gdn_restore_and_replay_36l(&mut sink, &replay, 36, 16, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_gdn_state_copy"));

    replay.n_valid = 9;
    assert!(gdn
        .gdn_restore_and_replay_36l(&mut sink, &replay, 36, 16, None, &[])
        .is_err());
}

fn run_extended_misc_and_nemochonk_ops(catalog: &KernelCatalog, require_schema: bool) {
    let misc = MiscKernels::new(catalog);
    let nc = NemoChonkKernels::new(catalog);
    let mut sink = make_sink(require_schema);

    let x_hc = sink.alloc("x_hc", 65_536).unwrap();
    let hc_norm = sink.alloc("hc_norm", 16_384).unwrap();
    let inject_w = sink.alloc("inject_w", 65_536).unwrap();
    let down_w = sink.alloc("down_w", 65_536).unwrap();
    let down_s = sink.alloc("down_s", 16_384).unwrap();
    let up_w = sink.alloc("up_w", 65_536).unwrap();
    let up_s = sink.alloc("up_s", 16_384).unwrap();
    let normed = sink.alloc("normed", 65_536).unwrap();
    let mid_pad = sink.alloc("mid_pad", 16_384).unwrap();
    let out_post = sink.alloc("out_post", 1_024).unwrap();
    let prev_out = sink.alloc("prev_out", 16_384).unwrap();
    let prev_post = sink.alloc("prev_post", 1_024).unwrap();
    let injected = sink.alloc("injected", 65_536).unwrap();
    let out = sink.alloc("out", 65_536).unwrap();
    let embed = sink.alloc("embed", 65_536).unwrap();
    let tok_ids = sink.alloc("tok_ids", 1_024).unwrap();
    let logits = sink.alloc_aligned("logits", 262_144, 64).unwrap();
    let sv = sink.alloc("sv", 8_192).unwrap();
    let si = sink.alloc("si", 8_192).unwrap();
    let topk_vals = sink.alloc("topk_vals", 8_192).unwrap();
    let topk_ids = sink.alloc("topk_ids", 8_192).unwrap();

    // dhc4_fused_norm_down_silu: W4A16 (m=1, st=8, do_inject -> role2_wgs=4) and Q8_0 (m=2, st=10).
    let mut norm_down = Dhc4NormDownSiluParams {
        x_hc,
        hc_norm_w: hc_norm,
        inject_w_f16: inject_w,
        down_w,
        down_s,
        out_normed: normed,
        out_mid_pad: mid_pad,
        out_post,
        hidden: 2048,
        lowrank: 128,
        up_k_pad: 256,
        eps: 1e-6,
        ..Default::default()
    };
    misc.dhc4_fused_norm_down_silu(&mut sink, DhcWeightFormat::W4A16, &norm_down, 1, None, &[])
        .unwrap();
    let nd1 = sink.last_launch().unwrap();
    assert!(nd1
        .kernel_name
        .contains("launch_dhc4_fused_norm_down_silu_rowsILi1ELi8EE"));
    assert_eq!(nd1.group_size, GroupSize::d1(32));
    assert_eq!(nd1.group_count, GroupCount::d1(8 + 4));

    norm_down.hidden = 2560;
    norm_down.prev_block_out = prev_out;
    norm_down.prev_h_post = prev_post;
    norm_down.x_hc_injected_out = injected;
    misc.dhc4_fused_norm_down_silu(&mut sink, DhcWeightFormat::Q8_0, &norm_down, 2, None, &[])
        .unwrap();
    let nd2 = sink.last_launch().unwrap();
    assert!(nd2
        .kernel_name
        .contains("launch_dhc4_q8_fused_norm_down_silu_rowsILi2ELi10EE"));
    assert_eq!(nd2.group_size, GroupSize::d1(40));
    assert_eq!(nd2.group_count, GroupCount::d1(8 + 2));

    norm_down.up_k_pad = 64;
    assert!(misc
        .dhc4_fused_norm_down_silu(&mut sink, DhcWeightFormat::Q8_0, &norm_down, 2, None, &[])
        .is_err());

    // dhc4_fused_up_gated_mix: W4A16 (m=1, sk=2) and Q8_0 (m=2, sk=3).
    let mut up_mix = DhcUpGatedMixArgs {
        format: DhcWeightFormat::W4A16,
        mid_pad,
        hc_normed: normed,
        up_w,
        up_s,
        out_mixed: out,
        hidden: 2048,
        up_k_pad: 256,
        m: 1,
    };
    misc.dhc4_fused_up_gated_mix(&mut sink, &up_mix, None, &[])
        .unwrap();
    let um1 = sink.last_launch().unwrap();
    assert!(um1
        .kernel_name
        .contains("launch_dhc4_fused_up_gated_mix_implILi1ELi2EE"));
    assert_eq!(um1.group_size, GroupSize::d1(16));
    assert_eq!(um1.group_count, GroupCount::d1(64));

    up_mix.format = DhcWeightFormat::Q8_0;
    up_mix.hidden = 2560;
    up_mix.up_k_pad = 384;
    up_mix.m = 2;
    misc.dhc4_fused_up_gated_mix(&mut sink, &up_mix, None, &[])
        .unwrap();
    let um2 = sink.last_launch().unwrap();
    assert!(um2
        .kernel_name
        .contains("launch_dhc4_q8_fused_up_gated_mix_implILi2ELi3EE"));
    assert_eq!(um2.group_size, GroupSize::d1(12));
    assert_eq!(um2.group_count, GroupCount::d1(160));

    up_mix.up_k_pad = 64;
    assert!(misc
        .dhc4_fused_up_gated_mix(&mut sink, &up_mix, None, &[])
        .is_err());

    // embed_lookup
    let emb_reg = xedeek_l0::SyntheticDeviceRegion::new(embed, 65_536).unwrap();
    let ids_reg = xedeek_l0::SyntheticDeviceRegion::new(tok_ids, 256).unwrap();
    let mut out_reg = xedeek_l0::SyntheticDeviceRegion::new(out, 65_536).unwrap();
    misc.embed_lookup(
        &mut sink,
        emb_reg.as_typed_ref::<u16>().unwrap(),
        ids_reg.as_typed_ref::<i32>().unwrap(),
        out_reg.as_typed_mut::<u16>().unwrap(),
        4,
        2048,
        None,
        &[],
    )
    .unwrap();
    let emb_rec = sink.last_launch().unwrap();
    assert!(emb_rec.kernel_name.contains("launch_embed_lookup"));
    assert_eq!(emb_rec.group_size, GroupSize::d1(256));
    assert_eq!(emb_rec.group_count, GroupCount::d1(32));
    assert!(misc
        .embed_lookup(
            &mut sink,
            emb_reg.as_typed_ref::<u16>().unwrap(),
            ids_reg.as_typed_ref::<i32>().unwrap(),
            out_reg.as_typed_mut::<u16>().unwrap(),
            0,
            2048,
            None,
            &[],
        )
        .is_err());

    // gpu_argmax_f32_single & gpu_argmax_f32_2stage
    misc.gpu_argmax_f32_single(&mut sink, logits, tok_ids, None, 2, 1024, None, &[])
        .unwrap();
    let am1 = sink.last_launch().unwrap();
    assert!(am1.kernel_name.contains("launch_gpu_argmax_f32"));
    assert!(am1.kernel_name.contains("nd_itemILi2EEEE0_"));
    assert_eq!(am1.group_size, GroupSize::new(64, 1, 1));
    assert_eq!(am1.group_count, GroupCount::new(1, 2, 1));
    assert!(misc
        .gpu_argmax_f32_single(&mut sink, logits + 32, tok_ids, None, 1, 1024, None, &[])
        .is_err());

    sink.clear_launches();
    misc.gpu_argmax_f32_2stage(
        &mut sink,
        logits,
        tok_ids,
        None,
        sv,
        si,
        2,
        65_536,
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("launch_gpu_argmax_f32"));
    assert!(sink.launches()[0].kernel_name.ends_with("nd_itemILi2EEEE_"));
    assert_eq!(sink.launches()[0].group_count, GroupCount::new(32, 2, 1));
    assert!(sink.launches()[1].kernel_name.ends_with("nd_itemILi1EEEE_"));
    assert!(misc
        .gpu_argmax_f32_2stage(&mut sink, logits, tok_ids, None, sv, si, 2, 1024, None, &[])
        .is_err());

    // gpu_topk64_logits_f16
    misc.gpu_topk64_logits_f16(&mut sink, logits, topk_vals, topk_ids, 4, 32_768, None, &[])
        .unwrap();
    let tk64 = sink.last_launch().unwrap();
    assert!(tk64.kernel_name.contains("launch_gpu_topk64_logits_impl"));
    assert!(tk64.kernel_name.contains("half"));
    assert_eq!(tk64.group_size, GroupSize::new(64, 1, 1));
    assert_eq!(tk64.group_count, GroupCount::new(1, 4, 1));
    assert!(misc
        .gpu_topk64_logits_f16(
            &mut sink,
            logits,
            topk_vals,
            topk_ids,
            17,
            32_768,
            None,
            &[]
        )
        .is_err());

    // NemoChonk: dsa_radix_topk & dsa_mqa256_split_reduce
    nc.dsa_radix_topk(&mut sink, logits, topk_ids, 2, 62, 64, 32, None, &[])
        .unwrap();
    let rtk = sink.last_launch().unwrap();
    assert!(rtk.kernel_name.contains("launch_dsa_radix_topkE"));
    assert_eq!(rtk.group_size, GroupSize::d1(32));
    assert_eq!(rtk.group_count, GroupCount::d1(2));
    assert!(nc
        .dsa_radix_topk(&mut sink, logits, topk_ids, 2, 62, 60, 32, None, &[])
        .is_err());

    nc.dsa_mqa256_split_reduce(&mut sink, sv, si, out, 2, 8, 4, None, &[])
        .unwrap();
    let sr = sink.last_launch().unwrap();
    assert!(sr.kernel_name.contains("launch_dsa_mqa256_split_reduceE"));
    assert_eq!(sr.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(sr.group_count, GroupCount::new(8, 2, 1));
    assert!(nc
        .dsa_mqa256_split_reduce(&mut sink, sv, si, out, 2, 8, 1, None, &[])
        .is_err());
}

fn run_extended_attn_gdn_misc_ops(catalog: &KernelCatalog, require_schema: bool) {
    run_extended_attn_ops(catalog, require_schema);
    run_extended_gdn_ops(catalog, require_schema);
    run_extended_misc_and_nemochonk_ops(catalog, require_schema);
}

fn run_extended_dflash2_ops(catalog: &KernelCatalog, require_schema: bool) {
    let df2 = Dflash2Kernels::new(catalog);
    let mut sink = make_sink(require_schema);

    let b0 = sink.alloc("b0", 65_536).unwrap();
    let b1 = sink.alloc("b1", 65_536).unwrap();
    let b2 = sink.alloc("b2", 65_536).unwrap();
    let b3 = sink.alloc("b3", 65_536).unwrap();
    let b4 = sink.alloc("b4", 65_536).unwrap();
    let b5 = sink.alloc("b5", 65_536).unwrap();
    let b6 = sink.alloc("b6", 65_536).unwrap();
    let b7 = sink.alloc("b7", 65_536).unwrap();

    // dflash2_rmsnorm_f32_to_f16 across all 3 hidden width tiers.
    let rms_p = |hidden| Dflash2RmsnormF32ToF16Params {
        x_f32: b0,
        weight: b1,
        out_f16: b2,
        hidden,
        eps: 1e-6,
        ..Default::default()
    };
    df2.dflash2_rmsnorm_f32_to_f16(&mut sink, &rms_p(2048), 4)
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_dflash2_rmsnorm_f32_to_f16_fastILi32ELi1EE"));
    assert_eq!(
        sink.last_launch().unwrap().group_size,
        GroupSize::new(32, 1, 1)
    );

    df2.dflash2_rmsnorm_f32_to_f16(&mut sink, &rms_p(4096), 4)
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_dflash2_rmsnorm_f32_to_f16_fastILi64ELi1EE"));

    df2.dflash2_rmsnorm_f32_to_f16(&mut sink, &rms_p(6144), 4)
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_dflash2_rmsnorm_f32_to_f16_fastILi64ELi2EE"));

    assert!(df2
        .dflash2_rmsnorm_f32_to_f16(&mut sink, &rms_p(32), 4)
        .is_err());

    // dflash2_fused_conv_proj_prep
    df2.dflash2_fused_conv_proj_prep(
        &mut sink,
        &Dflash2FusedConvProjPrepArgs {
            norm_x: b0,
            conv_base: b1,
            conv_proj_w: b2,
            conv_proj_s: b3,
            out_delta_kernels: b4,
            out_conv_f16: b5,
            block_size: 4,
            hidden: 2048,
        },
    )
    .unwrap();
    let cp = sink.last_launch().unwrap();
    assert!(cp
        .kernel_name
        .contains("launch_dflash2_fused_conv_proj_prep_implILi4EE"));
    assert_eq!(cp.group_size, GroupSize::d1(32));
    assert_eq!(cp.group_count, GroupCount::d1(24));
    assert!(df2
        .dflash2_fused_conv_proj_prep(
            &mut sink,
            &Dflash2FusedConvProjPrepArgs {
                norm_x: b0,
                conv_base: b1,
                conv_proj_w: b2,
                conv_proj_s: b3,
                out_delta_kernels: b4,
                out_conv_f16: b5,
                block_size: 9,
                hidden: 2048,
            },
        )
        .is_err());

    // dflash2_fused_qkv_bidir_attn_dev
    df2.dflash2_fused_qkv_bidir_attn_dev(
        &mut sink,
        &Dflash2FusedQkvBidirAttnParams {
            qkv: b0,
            q_norm: b1,
            k_norm: b2,
            rope_lo: b3,
            rope_hi: b4,
            k_ctx: b5,
            v_ctx: b6,
            attn_out: b7,
            pos_ctx_dev: b0,
            block_size: 8,
            n_heads: 16,
            n_kv_heads: 4,
            eff_window: 256,
            kv_ring_cap: 1024,
            rms_eps: 1e-6,
            ..Default::default()
        },
    )
    .unwrap();
    let qa = sink.last_launch().unwrap();
    assert!(qa
        .kernel_name
        .contains("launch_dflash2_fused_qkv_bidir_attn_devERN"));
    assert_eq!(qa.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(qa.group_count, GroupCount::new(8, 16, 1));

    // dflash2_fused_conv_finish_rmsnorm (without and with conv)
    df2.dflash2_fused_conv_finish_rmsnorm(
        &mut sink,
        &Dflash2FusedConvFinishRmsnormParams {
            x_in: b0,
            residual_f32: b1,
            norm_w: b2,
            out_norm_f16: b3,
            block_size: 4,
            hidden: 2048,
            norm_row_offset: 0,
            norm_rows: -1,
            eps: 1e-6,
            ..Default::default()
        },
    )
    .unwrap();
    let cf0 = sink.last_launch().unwrap().clone();
    assert!(cf0
        .kernel_name
        .contains("launch_dflash2_fused_conv_finish_rmsnorm_fastILi32ELi1ELb0EE"));
    assert_eq!(cf0.args.len(), 1);

    df2.dflash2_fused_conv_finish_rmsnorm(
        &mut sink,
        &Dflash2FusedConvFinishRmsnormParams {
            x_in: b0,
            base_kernel_finish: b4,
            delta_kernels: b5,
            residual_f32: b1,
            norm_w: b2,
            out_norm_f16: b3,
            block_size: 4,
            hidden: 4096,
            norm_row_offset: 1,
            norm_rows: 3,
            eps: 1e-6,
            ..Default::default()
        },
    )
    .unwrap();
    let cf1 = sink.last_launch().unwrap();
    assert!(cf1
        .kernel_name
        .contains("launch_dflash2_fused_conv_finish_rmsnorm_fastILi64ELi1ELb1EE"));
    assert_eq!(cf1.args.len(), 1);

    // dflash2_topk_candidates (FP16 and FP32)
    sink.clear_launches();
    df2.dflash2_topk_candidates(
        &mut sink,
        &Dflash2TopkCandidatesArgs {
            is_f16: true,
            logits: b0,
            out_vals: b1,
            out_ids: b2,
            draft_vocab_map: Some(b3),
            scratch_vals: b4,
            scratch_ids: b5,
            block_size: 4,
            vocab: 65_536,
        },
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("launch_dflash2_topk_candidates_f16ERN"));
    assert_eq!(sink.launches()[0].group_count, GroupCount::new(32, 4, 1));
    assert_eq!(sink.launches()[1].group_count, GroupCount::new(1, 4, 1));

    sink.clear_launches();
    df2.dflash2_topk_candidates(
        &mut sink,
        &Dflash2TopkCandidatesArgs {
            is_f16: false,
            logits: b0,
            out_vals: b1,
            out_ids: b2,
            draft_vocab_map: None,
            scratch_vals: b4,
            scratch_ids: b5,
            block_size: 4,
            vocab: 65_536,
        },
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("launch_dflash2_topk_candidatesERN"));

    // dflash2_selector_gates
    df2.dflash2_selector_gates(
        &mut sink,
        &Dflash2SelectorGatesArgs {
            final_hidden: b0,
            h_proj: b1,
            out_gates: b2,
            steps: 4,
            rank: 64,
            hidden: 2048,
        },
    )
    .unwrap();
    let sg = sink.last_launch().unwrap();
    assert!(sg.kernel_name.contains("launch_dflash2_selector_gatesERN"));
    assert_eq!(sg.group_size, GroupSize::d1(16));
    assert_eq!(sg.group_count, GroupCount::d1(4));
    assert!(df2
        .dflash2_selector_gates(
            &mut sink,
            &Dflash2SelectorGatesArgs {
                final_hidden: b0,
                h_proj: b1,
                out_gates: b2,
                steps: 17,
                rank: 64,
                hidden: 2048,
            },
        )
        .is_err());
}

fn run_extended_loop_ops(catalog: &KernelCatalog, require_schema: bool) {
    let loops = LoopKernels::new(catalog);
    let mut sink = make_sink(require_schema);

    let b0 = sink.alloc("b0", 65_536).unwrap();
    let b1 = sink.alloc("b1", 65_536).unwrap();
    let b2 = sink.alloc("b2", 65_536).unwrap();
    let b3 = sink.alloc("b3", 65_536).unwrap();
    let b4 = sink.alloc("b4", 65_536).unwrap();
    let b5 = sink.alloc("b5", 65_536).unwrap();
    let b6 = sink.alloc("b6", 65_536).unwrap();
    let b7 = sink.alloc("b7", 65_536).unwrap();
    let b8 = sink.alloc("b8", 65_536).unwrap();
    let b9 = sink.alloc("b9", 65_536).unwrap();
    let b10 = sink.alloc("b10", 65_536).unwrap();
    let b11 = sink.alloc("b11", 65_536).unwrap();

    // swa_attn_verify (FP16 no-proj and Q8 with rel_logits_proj)
    let mut verify = SwaAttnVerifyParams {
        q_in: b0,
        r_in: b1,
        gate_in: b2,
        k_cache: b3,
        v_cache: b4,
        sinks: b5,
        out: b6,
        num_heads: 16,
        pos_start: 508,
        swa_window: 256,
        q_stride: 2048,
        r_stride: 256,
        gate_stride: 2048,
        sinks_stride: 16,
        d_rel: 16,
        max_kv_slots: 4096,
        rel_ext: 16,
        ..Default::default()
    };
    loops
        .swa_attn_verify(&mut sink, &verify, (4, 4), 4, None, &[])
        .unwrap();
    let sv0 = sink.last_launch().unwrap();
    assert!(sv0
        .kernel_name
        .contains("launch_inkling_attn_verify_implILi4ELb0EE"));
    assert_eq!(sv0.group_size, GroupSize::new(4, 1, 1));
    assert_eq!(sv0.group_count, GroupCount::new(1, 64, 1));

    verify.k_scales = b7;
    verify.v_scales = b8;
    verify.rel_logits_proj = b9;
    loops
        .swa_attn_verify(&mut sink, &verify, (4, 4), 8, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_inkling_attn_verify_q8_implILi8ELb1EE"));
    assert_eq!(
        sink.last_launch().unwrap().group_size,
        GroupSize::new(8, 1, 1)
    );

    assert!(loops
        .swa_attn_verify(&mut sink, &verify, (0, 4), 8, None, &[])
        .is_err());

    // inkling_qrgs_kv_w4a16
    loops
        .inkling_qrgs_kv_w4a16(
            &mut sink,
            &InklingQrgsKvW4a16Params {
                in_q: b0,
                in_k: b1,
                in_v: b2,
                qrgs_w: b3,
                qrgs_s: b4,
                wk_w: b5,
                wk_s: b6,
                wv_w: b7,
                wv_s: b8,
                qrgs_out: b9,
                k_out: b10,
                v_out: b11,
                ..Default::default()
            },
            2048,
            512,
            INKLING_HIDDEN,
        )
        .unwrap();
    let qkv_rec = sink.last_launch().unwrap();
    assert!(qkv_rec.kernel_name.contains("launch_inkling_qrgs_kv_w4a16"));
    assert_eq!(qkv_rec.group_size, GroupSize::d1(12));
    assert_eq!(qkv_rec.group_count, GroupCount::d1(48));

    // inkling_attn_prep_store_q8 (local vs global)
    let mut prep = InklingAttnPrepStoreQ8Params {
        qrgs: b0,
        k_proj: b1,
        v_proj: b2,
        k_sconv_w: b3,
        v_sconv_w: b4,
        k_ring: b5,
        v_ring: b6,
        q_clip_scale: b7,
        rel_clip_scale: b8,
        k_cache: b9,
        k_scales: b10,
        v_cache: b11,
        v_scales: b11 + 4_096,
        num_heads: 16,
        num_kv_heads: 4,
        head_dim: 128,
        d_rel: 16,
        hidden: INKLING_HIDDEN,
        max_kv_slots: 4096,
        pos_imm: 12,
        eps: 1e-6,
        ..Default::default()
    };
    loops
        .inkling_attn_prep_store_q8(&mut sink, &prep, false)
        .unwrap();
    let p_loc = sink.last_launch().unwrap().clone();
    assert!(p_loc
        .kernel_name
        .contains("launch_inkling_attn_prep_store_q8_implILb0EE"));
    assert_eq!(p_loc.group_size, GroupSize::new(4, 1, 1));
    assert_eq!(p_loc.group_count, GroupCount::new(1, 28, 1));

    prep.in_k = b0;
    prep.in_v = b1;
    prep.k_sconv_proj = b2;
    prep.v_sconv_proj = b3;
    loops
        .inkling_attn_prep_store_q8(&mut sink, &prep, true)
        .unwrap();
    let p_glob = sink.last_launch().unwrap();
    assert!(p_glob
        .kernel_name
        .contains("launch_inkling_attn_prep_store_q8_implILb1EE"));
    assert_eq!(p_loc.args.len(), 1);
    assert_eq!(p_glob.args.len(), 1);
    assert_eq!(
        p_glob.args[0].as_scalar_bytes().unwrap().len(),
        xedeek_l0::InklingAttnPrepStoreQ8Params::BYTE_SIZE
    );

    // inkling_o_proj_sconv_res
    loops
        .inkling_o_proj_sconv_res(
            &mut sink,
            &InklingOProjSconvResParams {
                x: b0,
                o_w: b1,
                o_s: b2,
                w_static: b3,
                ring: b4,
                res_in: b5,
                out: b6,
                hidden: INKLING_HIDDEN,
                q_dim: 2048,
                pos_imm: 12,
                ..Default::default()
            },
        )
        .unwrap();
    let op = sink.last_launch().unwrap();
    assert!(op.kernel_name.contains("launch_inkling_o_proj_sconv_res"));
    assert_eq!(op.group_size, GroupSize::d1(12));
    assert_eq!(op.group_count, GroupCount::d1(72));

    // inkling_moe_down_sconv_res
    loops
        .inkling_moe_down_sconv_res(
            &mut sink,
            &MoeDownSconvResParams {
                x_mid: b0,
                experts_qw: b1,
                experts_sc: b2,
                active_expert_ids: b3,
                active_expert_weights: b4,
                w_static: b5,
                ring: b6,
                res_in: b7,
                out: b8,
                num_active: 8,
                hidden: INKLING_HIDDEN,
                inter: 1024,
                pos_imm: 12,
                ..Default::default()
            },
        )
        .unwrap();
    let md = sink.last_launch().unwrap();
    assert!(md.kernel_name.contains("launch_inkling_moe_down_sconv_res"));
    assert_eq!(md.group_size, GroupSize::d1(16));
    assert_eq!(md.group_count, GroupCount::d1(72));

    // inkling_sconv_res_batched
    loops
        .inkling_sconv_res_batched(
            &mut sink,
            &InklingSconvResBatchedArgs {
                cur_in: b0,
                w_static: b1,
                ring: b2,
                res_in: Some(b3),
                out: b4,
                hidden: INKLING_HIDDEN,
                batch_m: 4,
                pos_imm: 12,
                pos_dev: None,
            },
        )
        .unwrap();
    let sb = sink.last_launch().unwrap();
    assert!(sb.kernel_name.contains("launch_inkling_sconv_res_batched"));
    assert_eq!(sb.group_size, GroupSize::d1(16));
    assert_eq!(sb.group_count, GroupCount::d1(9));
    assert!(loops
        .inkling_sconv_res_batched(
            &mut sink,
            &InklingSconvResBatchedArgs {
                cur_in: b0,
                w_static: b1,
                ring: b2,
                res_in: None,
                out: b4,
                hidden: INKLING_HIDDEN,
                batch_m: 0,
                pos_imm: 0,
                pos_dev: None,
            },
        )
        .is_err());
}

fn run_extended_dflash2_and_loop_ops(catalog: &KernelCatalog, require_schema: bool) {
    run_extended_dflash2_ops(catalog, require_schema);
    run_extended_loop_ops(catalog, require_schema);
}

#[test]
fn extended_attn_gdn_misc_and_nemochonk_ops() {
    let catalog = KernelCatalog::mock_all();
    run_extended_attn_gdn_misc_ops(&catalog, false);
}

#[test]
fn extended_dflash2_and_loop_ops() {
    let catalog = KernelCatalog::mock_all();
    run_extended_dflash2_and_loop_ops(&catalog, false);
}

#[test]
fn extended_moe_mla_and_quant_ops() {
    let catalog = KernelCatalog::mock_all();
    super::extended_moe_ops::run_extended_moe_mla_quant_ops(&catalog, false);
}

#[test]
fn offline_real_zebin_pack_validates_extended_ops_against_ze_info() {
    let Some(pack_path) = resolve_pack_path(&resolve_kernels_path()).filter(|p| p.is_file()) else {
        eprintln!(
            "skipping offline_real_zebin_pack_validates_extended_ops_against_ze_info: no .zebin_pack found on disk"
        );
        return;
    };
    let pack = ZebinPack::from_file(&pack_path).expect("load real .zebin_pack");
    let catalog =
        KernelCatalog::from_zebin_pack_offline(&pack).expect("build offline catalog from pack");
    eprintln!(
        "validating all extended ops against real .zebin_pack ({}, {} kernels, arch={})",
        pack_path.file_name().unwrap_or_default().to_string_lossy(),
        catalog.total_kernel_count(),
        pack.device_arch(),
    );
    run_extended_attn_gdn_misc_ops(&catalog, true);
    run_extended_dflash2_and_loop_ops(&catalog, true);
    super::extended_moe_ops::run_extended_moe_mla_quant_ops(&catalog, true);
}

#[test]
fn pod_ptr_bounds_and_high_risk_op_guards_reject_corrupt_and_null_ptrs() {
    use xedeek_l0::{
        FusedQknormRopeKvwriteParams, MlaKernels, MlaRopeKvWriteParams, MoeKernels,
        MoeRouter512PrefillParams, MoeRouter512Stage2MetaParams, MoeRouter512Stage2Params,
        MoeRouterStage1SharedGuParams, QknormPropeKvwriteParams, W4a16Kernels,
        W4a16LinearSplitArgs,
    };

    const BAD_ADDR: u64 = 0xDEAD_BEEF_0000;
    let cat = KernelCatalog::mock_all();
    let mut sink = RecordingComputeSink::strict();
    let attn = AttnKernels::new(&cat);
    let moe = MoeKernels::new(&cat);
    let mla = MlaKernels::new(&cat);
    let w4 = W4a16Kernels::new(&cat);

    let kv = alloc_paged_kv(&mut sink, "guard_kv");
    let qkv = sink.alloc("qkv", 65_536).unwrap();
    let cos = sink.alloc("cos", 16_384).unwrap();
    let sin = sink.alloc("sin", 16_384).unwrap();
    let q_out = sink.alloc("q_out", 32_768).unwrap();
    let q_norm = sink.alloc("q_norm", 1_024).unwrap();
    let k_norm = sink.alloc("k_norm", 1_024).unwrap();
    let idx_qk = sink.alloc("idx_qk", 16_384).unwrap();
    let x = sink.alloc("x", 65_536).unwrap();
    let rw = sink.alloc("rw", 65_536).unwrap();
    let logits = sink.alloc("logits", 65_536).unwrap();
    let ids = sink.alloc("ids", 4_096).unwrap();
    let wts = sink.alloc("wts", 4_096).unwrap();
    let slot_tbl = sink.alloc("slot_tbl", 4_096).unwrap();
    let hot_slots = sink.alloc("hot_slots", 4_096).unwrap();
    let hot_wts = sink.alloc("hot_wts", 4_096).unwrap();
    let batch_meta = sink.alloc("batch_meta", 16_384).unwrap();
    let sh_qw = sink.alloc("sh_qw", 65_536).unwrap();
    let sh_sc = sink.alloc("sh_sc", 8_192).unwrap();
    let sh_mid = sink.alloc("sh_mid", 16_384).unwrap();
    let qw = sink.alloc("qw", 262_144).unwrap();
    let sc = sink.alloc("sc", 16_384).unwrap();
    let y0 = sink.alloc("y0", 65_536).unwrap();
    let y1 = sink.alloc("y1", 65_536).unwrap();
    let kv_a = sink.alloc("kv_a", 16_384).unwrap();
    let kv_nw = sink.alloc("kv_nw", 4_096).unwrap();
    let q_b = sink.alloc("q_b", 32_768).unwrap();
    let ckv_i8 = sink.alloc("ckv_i8", 32_768).unwrap();
    let ckv_sc = sink.alloc("ckv_sc", 4_096).unwrap();
    let kpe = sink.alloc("kpe", 8_192).unwrap();

    // 1. POD pointer bounds checks reject unregistered addresses inside POD structs.
    let mut fused = FusedQknormRopeKvwriteParams {
        qkv,
        q_norm,
        k_norm,
        rope_cos: cos,
        rope_sin: sin,
        q_out,
        page_table: kv.page_table,
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        pos_start_imm: 4,
        n_heads: 8,
        n_kv_heads: 2,
        eps: 1e-6,
        ..Default::default()
    };
    attn.fused_qknorm_rope_kvwrite(&mut sink, &fused, 1, false)
        .unwrap();
    fused.k_pages = BAD_ADDR;
    assert!(attn
        .fused_qknorm_rope_kvwrite(&mut sink, &fused, 1, false)
        .unwrap_err()
        .to_string()
        .contains("outside all"));
    fused.k_pages = kv.k_pages;

    let mut prope = QknormPropeKvwriteParams {
        qkv,
        q_norm,
        k_norm,
        rope_cos: cos,
        rope_sin: sin,
        q_out,
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        page_table: kv.page_table,
        pos_start_imm: 4,
        n_heads: 8,
        n_kv_heads: 2,
        eps: 1e-6,
        ..Default::default()
    };
    attn.qknorm_prope_kvwrite(&mut sink, &prope, 1, None, &[])
        .unwrap();
    prope.q_out = BAD_ADDR;
    assert!(attn
        .qknorm_prope_kvwrite(&mut sink, &prope, 1, None, &[])
        .unwrap_err()
        .to_string()
        .contains("outside all"));
    prope.q_out = q_out;

    let mut r_s2 = MoeRouter512Stage2Params {
        x,
        logits_scratch: logits,
        out_ids: ids,
        out_wts: wts,
        num_experts: 128,
        hidden: 256,
        top_k: 4,
        moe_min_k: 4,
        route_scale: 1.0,
        ..Default::default()
    };
    moe.moe_router_512_topk_with_hot_pack(&mut sink, rw, None, &r_s2, 1, None)
        .unwrap();
    r_s2.out_ids = BAD_ADDR;
    assert!(moe
        .moe_router_512_topk_with_hot_pack(&mut sink, rw, None, &r_s2, 1, None)
        .unwrap_err()
        .to_string()
        .contains("outside all"));
    r_s2.out_ids = ids;

    // Dual-POD launch (W4a16DpasPrefillSlmParams + PlanarSplit3 at m = 32): corrupt PlanarSplit3.y0_addr.
    let mut split = W4a16LinearSplitArgs {
        x,
        qweight: qw,
        scales: sc,
        y0,
        n0: 128,
        y1,
        n1: 128,
        y2: 0,
        n2: 0,
        m: 32,
        k: 256,
    };
    w4.w4a16_linear_split(&mut sink, &split, None, &[]).unwrap();
    split.y0 = BAD_ADDR;
    assert!(w4
        .w4a16_linear_split(&mut sink, &split, None, &[])
        .unwrap_err()
        .to_string()
        .contains("outside all"));

    // 2. High-risk required-non-null & paired-pointer guards.
    fused.k_pages = 0;
    assert!(attn
        .fused_qknorm_rope_kvwrite(&mut sink, &fused, 1, false)
        .is_err());
    fused.k_pages = kv.k_pages;
    fused.k_norm = 0;
    assert!(attn
        .fused_qknorm_rope_kvwrite(&mut sink, &fused, 1, false)
        .is_err());
    fused.k_norm = k_norm;
    fused.pos_start_imm = -1;
    assert!(attn
        .fused_qknorm_rope_kvwrite(&mut sink, &fused, 1, false)
        .is_err());

    prope.k_norm = 0;
    assert!(attn
        .qknorm_prope_kvwrite(&mut sink, &prope, 1, None, &[])
        .is_err());
    let mut prope_idx = QknormPropeKvwriteWithIdxParams {
        qkv,
        q_norm,
        k_norm,
        rope_cos: cos,
        rope_sin: sin,
        q_out,
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        page_table: kv.page_table,
        idx_qk_f16: idx_qk,
        pos_start_imm: 0,
        n_heads: 8,
        n_kv_heads: 2,
        m: 1,
        idx_compress: 4,
        eps: 1e-6,
        ..Default::default()
    };
    attn.qknorm_prope_kvwrite_with_idx(&mut sink, &prope_idx, None, &[])
        .unwrap();
    prope_idx.idx_qk_f16 = 0;
    assert!(attn
        .qknorm_prope_kvwrite_with_idx(&mut sink, &prope_idx, None, &[])
        .is_err());

    r_s2.slot_table_layer = slot_tbl;
    assert!(moe
        .moe_router_512_topk_with_hot_pack(&mut sink, rw, None, &r_s2, 1, None)
        .is_err());
    r_s2.out_hot_slots = hot_slots;
    r_s2.out_hot_wts = hot_wts;
    let bad_sh = MoeRouterStage1SharedGuParams {
        shared_gu_qw: sh_qw,
        shared_gu_sc: sh_sc,
        shared_mid: 0,
        sh_inter: 128,
        ..Default::default()
    };
    assert!(moe
        .moe_router_512_topk_with_hot_pack(&mut sink, rw, None, &r_s2, 1, Some(&bad_sh))
        .is_err());
    let good_sh = MoeRouterStage1SharedGuParams {
        shared_mid: sh_mid,
        ..bad_sh
    };
    moe.moe_router_512_topk_with_hot_pack(&mut sink, rw, None, &r_s2, 1, Some(&good_sh))
        .unwrap();

    let mut r_meta = MoeRouter512Stage2MetaParams {
        x,
        logits_scratch: logits,
        out_ids: ids,
        out_wts: wts,
        slot_table_layer: slot_tbl,
        out_batch_meta: 0,
        num_experts: 128,
        hidden: 256,
        top_k: 4,
        moe_min_k: 4,
        route_scale: 1.0,
        ..Default::default()
    };
    assert!(moe
        .moe_router_512_topk_mb_with_batch_meta(&mut sink, rw, None, &r_meta, 2, None)
        .is_err());
    r_meta.out_batch_meta = batch_meta;
    moe.moe_router_512_topk_mb_with_batch_meta(&mut sink, rw, None, &r_meta, 2, None)
        .unwrap();

    let r_pf = MoeRouter512PrefillParams {
        x,
        logits_scratch: logits,
        out_ids: ids,
        out_wts: 0,
        m: 16,
        num_experts: 128,
        hidden: 256,
        top_k: 4,
        moe_min_k: 4,
        route_scale: 1.0,
        ..Default::default()
    };
    assert!(moe
        .moe_router_512_topk_prefill(&mut sink, rw, None, &r_pf)
        .is_err());

    let mut mla_p = MlaRopeKvWriteParams {
        kv_a,
        kv_a_norm_w: kv_nw,
        q_b,
        rope_cos: cos,
        rope_sin: sin,
        c_kv_i8: ckv_i8,
        c_kv_sc: ckv_sc,
        k_pe_f16: kpe,
        pos_start: 0,
        n_heads: 8,
        d_nope: 128,
        eps: 1e-6,
        ..Default::default()
    };
    mla.rope_kv_write(&mut sink, &mla_p, 1, None, &[]).unwrap();
    mla_p.k_pe_f16 = 0;
    assert!(mla.rope_kv_write(&mut sink, &mla_p, 1, None, &[]).is_err());
}

#[test]
fn pod_struct_pointer_bounds_reject_corrupt_embedded_addresses() {
    let cat = KernelCatalog::mock_all();
    let mut sink = RecordingComputeSink::strict();
    let kv = alloc_paged_kv(&mut sink, "pod_kv");
    let qkv = sink.alloc("qkv", 65_536).unwrap();
    let cos = sink.alloc("cos", 16_384).unwrap();
    let sin = sink.alloc("sin", 16_384).unwrap();
    let q_out = sink.alloc("q_out", 32_768).unwrap();
    let x = sink.alloc("x", 16_384).unwrap();
    let rw = sink.alloc("rw", 65_536).unwrap();
    let logits = sink.alloc("logits", 16_384).unwrap();
    let ids = sink.alloc("ids", 4_096).unwrap();
    let wts = sink.alloc("wts", 4_096).unwrap();
    let qw = sink.alloc("qw", 65_536).unwrap();
    let sc = sink.alloc("sc", 16_384).unwrap();
    let y0 = sink.alloc("y0", 16_384).unwrap();
    let y1 = sink.alloc("y1", 16_384).unwrap();

    let attn = AttnKernels::new(&cat);
    let mut fused = xedeek_l0::FusedQknormRopeKvwriteParams {
        qkv,
        rope_cos: cos,
        rope_sin: sin,
        q_out,
        page_table: kv.page_table,
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        n_heads: 8,
        n_kv_heads: 2,
        ..Default::default()
    };
    attn.fused_qknorm_rope_kvwrite(&mut sink, &fused, 1, false)
        .unwrap();
    fused.k_pages = 0xDEAD_BEEF_1000;
    let err = attn
        .fused_qknorm_rope_kvwrite(&mut sink, &fused, 1, false)
        .expect_err("corrupt POD k_pages must fail strict bounds");
    assert!(err.to_string().contains("k_pages"));

    let mut prope = xedeek_l0::QknormPropeKvwriteParams {
        qkv,
        rope_cos: cos,
        rope_sin: sin,
        q_out,
        page_table: kv.page_table,
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        n_heads: 8,
        n_kv_heads: 2,
        ..Default::default()
    };
    attn.qknorm_prope_kvwrite(&mut sink, &prope, 1, None, &[])
        .unwrap();
    prope.k_pages = 0xDEAD_BEEF_2000;
    let err = attn
        .qknorm_prope_kvwrite(&mut sink, &prope, 1, None, &[])
        .expect_err("corrupt POD QknormPropeKvwriteParams::k_pages must fail strict bounds");
    assert!(err.to_string().contains("k_pages"));

    let moe = xedeek_l0::MoeKernels::new(&cat);
    let mut router = xedeek_l0::MoeRouter512Stage2Params {
        x,
        logits_scratch: logits,
        out_ids: ids,
        out_wts: wts,
        num_experts: 64,
        hidden: 256,
        top_k: 4,
        moe_min_k: 4,
        route_scale: 1.0,
        ..Default::default()
    };
    moe.moe_router_512_topk_with_hot_pack(&mut sink, rw, None, &router, 1, None)
        .unwrap();
    router.out_ids = 0xDEAD_BEEF_3000;
    let err = moe
        .moe_router_512_topk_with_hot_pack(&mut sink, rw, None, &router, 1, None)
        .expect_err("corrupt POD MoeRouter512Stage2Params::out_ids must fail strict bounds");
    assert!(err.to_string().contains("out_ids"));

    let w4 = xedeek_l0::W4a16Kernels::new(&cat);
    let mut split = xedeek_l0::W4a16LinearSplitArgs {
        x,
        qweight: qw,
        scales: sc,
        y0,
        n0: 128,
        y1,
        n1: 128,
        y2: 0,
        n2: 0,
        m: 32,
        k: 256,
    };
    w4.w4a16_linear_split(&mut sink, &split, None, &[]).unwrap();
    split.y0 = 0xDEAD_BEEF_4000;
    let err = w4
        .w4a16_linear_split(&mut sink, &split, None, &[])
        .expect_err("corrupt POD PlanarSplit3::y0_addr must fail strict bounds");
    assert!(err.to_string().contains("y0_addr"));
}

#[test]
fn high_risk_ops_reject_null_required_and_unpaired_pointers() {
    let cat = KernelCatalog::mock_all();
    let mut sink = RecordingComputeSink::strict();
    let kv = alloc_paged_kv(&mut sink, "req_kv");
    let a = sink.alloc("buf_a", 65_536).unwrap();
    let b = sink.alloc("buf_b", 65_536).unwrap();

    let attn = AttnKernels::new(&cat);
    let base_fused = xedeek_l0::FusedQknormRopeKvwriteParams {
        qkv: a,
        rope_cos: a,
        rope_sin: a,
        q_out: b,
        page_table: kv.page_table,
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        n_heads: 8,
        n_kv_heads: 2,
        ..Default::default()
    };
    let null_k = xedeek_l0::FusedQknormRopeKvwriteParams {
        k_pages: 0,
        ..base_fused
    };
    assert!(attn
        .fused_qknorm_rope_kvwrite(&mut sink, &null_k, 1, false)
        .is_err());
    let unpaired_norm = xedeek_l0::FusedQknormRopeKvwriteParams {
        q_norm: a,
        k_norm: 0,
        ..base_fused
    };
    assert!(attn
        .fused_qknorm_rope_kvwrite(&mut sink, &unpaired_norm, 1, false)
        .is_err());
    let neg_pos = xedeek_l0::FusedQknormRopeKvwriteParams {
        pos_start_imm: -1,
        ..base_fused
    };
    assert!(attn
        .fused_qknorm_rope_kvwrite(&mut sink, &neg_pos, 1, false)
        .is_err());

    let bad_prope = xedeek_l0::QknormPropeKvwriteParams {
        qkv: a,
        q_norm: a,
        k_norm: 0,
        rope_cos: a,
        rope_sin: a,
        q_out: b,
        page_table: kv.page_table,
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        n_heads: 8,
        n_kv_heads: 2,
        ..Default::default()
    };
    assert!(attn
        .qknorm_prope_kvwrite(&mut sink, &bad_prope, 1, None, &[])
        .is_err());

    let bad_prope_idx = QknormPropeKvwriteWithIdxParams {
        qkv: a,
        rope_cos: a,
        rope_sin: a,
        q_out: b,
        page_table: kv.page_table,
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        idx_qk_f16: 0,
        n_heads: 8,
        n_kv_heads: 2,
        m: 1,
        idx_compress: 4,
        ..Default::default()
    };
    assert!(attn
        .qknorm_prope_kvwrite_with_idx(&mut sink, &bad_prope_idx, None, &[])
        .is_err());

    let moe = xedeek_l0::MoeKernels::new(&cat);
    let base_router = xedeek_l0::MoeRouter512Stage2Params {
        x: a,
        logits_scratch: a,
        out_ids: b,
        out_wts: b,
        num_experts: 64,
        hidden: 256,
        top_k: 4,
        moe_min_k: 4,
        route_scale: 1.0,
        ..Default::default()
    };
    assert!(moe
        .moe_router_512_topk_with_hot_pack(&mut sink, 0, None, &base_router, 1, None)
        .is_err());
    let bad_hot_pack = xedeek_l0::MoeRouter512Stage2Params {
        slot_table_layer: a,
        out_hot_slots: 0,
        out_hot_wts: b,
        ..base_router
    };
    assert!(moe
        .moe_router_512_topk_with_hot_pack(&mut sink, a, None, &bad_hot_pack, 1, None)
        .is_err());
    let bad_sh = xedeek_l0::MoeRouterStage1SharedGuParams {
        shared_gu_qw: a,
        shared_gu_sc: a,
        shared_mid: 0,
        sh_inter: 128,
        ..Default::default()
    };
    assert!(moe
        .moe_router_512_topk_with_hot_pack(&mut sink, a, None, &base_router, 1, Some(&bad_sh))
        .is_err());

    let bad_meta = xedeek_l0::MoeRouter512Stage2MetaParams {
        x: a,
        logits_scratch: a,
        out_ids: b,
        out_wts: b,
        slot_table_layer: a,
        out_batch_meta: 0,
        num_experts: 64,
        hidden: 256,
        top_k: 4,
        moe_min_k: 4,
        ..Default::default()
    };
    assert!(moe
        .moe_router_512_topk_mb_with_batch_meta(&mut sink, a, None, &bad_meta, 2, None)
        .is_err());

    let bad_prefill = xedeek_l0::MoeRouter512PrefillParams {
        x: a,
        logits_scratch: a,
        out_ids: b,
        out_wts: 0,
        m: 16,
        num_experts: 64,
        hidden: 256,
        top_k: 4,
        moe_min_k: 4,
        ..Default::default()
    };
    assert!(moe
        .moe_router_512_topk_prefill(&mut sink, a, None, &bad_prefill)
        .is_err());

    let mla = xedeek_l0::MlaKernels::new(&cat);
    let bad_mla = xedeek_l0::MlaRopeKvWriteParams {
        kv_a: a,
        kv_a_norm_w: a,
        q_b: b,
        rope_cos: a,
        rope_sin: a,
        c_kv_i8: 0,
        c_kv_sc: b,
        k_pe_f16: b,
        pos_start: 0,
        n_heads: 8,
        d_nope: 128,
        ..Default::default()
    };
    assert!(mla
        .rope_kv_write(&mut sink, &bad_mla, 1, None, &[])
        .is_err());
    assert!(sink.is_empty());
}
