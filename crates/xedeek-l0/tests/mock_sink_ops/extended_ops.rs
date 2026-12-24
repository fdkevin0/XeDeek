//! Extended offline integration tests covering the remaining 64 `xedeek-l0` ops facades
//! against both [`KernelCatalog::mock_all`] and (when present on disk) the real compiled
//! `.zebin_pack` `.ze_info` argument schemas.

use super::{alloc_paged_kv, KernelCatalog, RecordingComputeSink};
use xedeek_l0::{
    resolve_kernels_path, resolve_pack_path, AttnGateType, AttnKernels, AttnPrepStoreQ8Args,
    Dflash2FusedConvFinishRmsnormArgs, Dflash2FusedConvProjPrepArgs, Dflash2FusedQkvBidirAttnArgs,
    Dflash2Kernels, Dflash2RmsnormF32ToF16Args, Dflash2SelectorGatesArgs,
    Dflash2TopkCandidatesArgs, DhcNormDownSiluArgs, DhcUpGatedMixArgs, DhcWeightFormat,
    DsparkAttnArgs, DsparkBlockQkRopeArgs, DsparkInitBlockArgs, DsparkMarkovPreArgs, DsparkMixArgs,
    DsparkStoreCtxKvArgs, DsparkTopk256F16Args, GdnKernels, GdnRecurrentArgs,
    GdnRestoreReplay36lArgs, GqaSparseDecode256Args, GqaUsmSparseDecode256Args, GroupCount,
    GroupSize, InklingMoeDownSconvResArgs, InklingOProjSconvResArgs, InklingQrgsKvW4a16Args,
    InklingSconvResBatchedArgs, LoopKernels, MiscKernels, MoeGroupBufs, NemoChonkKernels,
    QknormPropeKvwriteArgs, QsaIdxPrepArgs, SwaAttnBufs, SwaAttnParams, SwaAttnVerifyArgs,
    ZebinPack, DSPARK_MARKOV_RANK, INKLING_HIDDEN,
};

pub(crate) fn make_sink(require_schema: bool) -> RecordingComputeSink {
    RecordingComputeSink::strict().with_require_schema(require_schema)
}

pub(crate) fn alloc_moe_groups(sink: &mut RecordingComputeSink, tag: &str) -> MoeGroupBufs {
    MoeGroupBufs {
        slots: sink.alloc(format!("{tag}_slots"), 4_096).unwrap(),
        tok_cnt: sink.alloc(format!("{tag}_cnt"), 4_096).unwrap(),
        tok_ids: sink.alloc(format!("{tag}_ids"), 4_096).unwrap(),
        pair_ids: sink.alloc(format!("{tag}_pairs"), 4_096).unwrap(),
        tok_wts: sink.alloc(format!("{tag}_wts"), 4_096).unwrap(),
    }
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

    let mut base_kv = QknormPropeKvwriteArgs {
        qkv,
        q_norm: None,
        k_norm: None,
        rope_cos: cos,
        rope_sin: sin,
        q_out,
        kv: kv_vram,
        m: 2,
        pos_start_imm: 32,
        pos_start_dev: None,
        n_heads: 16,
        n_kv_heads: 2,
        eps: 1e-6,
    };
    let mut idx_args = QsaIdxPrepArgs {
        idx_qk_f16: idx_qk,
        idx_q_norm: Some(idx_qn),
        idx_k_norm: Some(idx_kn),
        q_idx_out: Some(q_idx),
        k_idx_cache: Some(k_idx),
        idx_compress: 4,
    };
    attn.qknorm_prope_kvwrite_with_idx(&mut sink, &base_kv, &idx_args, None, &[])
        .unwrap();
    let idx_no_norm = sink.last_launch().unwrap().clone();
    assert!(idx_no_norm
        .kernel_name
        .contains("qknorm_prope_kvwrite_with_idx_implILb0EE"));
    assert_eq!(idx_no_norm.group_size, GroupSize::d1(8));
    assert_eq!(idx_no_norm.group_count, GroupCount::d1(7));

    base_kv.q_norm = Some(q_norm);
    base_kv.k_norm = Some(k_norm);
    attn.qknorm_prope_kvwrite_with_idx(&mut sink, &base_kv, &idx_args, None, &[])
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

    idx_args.idx_compress = 0;
    assert!(attn
        .qknorm_prope_kvwrite_with_idx(&mut sink, &base_kv, &idx_args, None, &[])
        .is_err());

    let mut sparse = GqaSparseDecode256Args {
        q_rot: q_out,
        attn_gate: Some(gate),
        kv: kv_vram,
        row_slots,
        row_counts,
        row_slot_stride: 64,
        attn_out,
        m: 2,
        n_heads: 16,
        n_kv_heads: 2,
        gate_type: AttnGateType::Sigmoid,
    };
    attn.gqa_sparse_decode_256(&mut sink, &sparse, None, &[])
        .unwrap();
    let sp_rec = sink.last_launch().unwrap();
    assert!(sp_rec
        .kernel_name
        .contains("gqa_sparse_decode_256_implILNS_12AttnGateTypeE2ELb1ELi32EE"));
    assert_eq!(sp_rec.group_size, GroupSize::d1(32));
    assert_eq!(sp_rec.group_count, GroupCount::d1(32));

    sink.clear_launches();
    attn.gqa_sparse_decode_256_split(&mut sink, &sparse, scratch, None, &[])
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
    sparse.attn_gate = None;
    sparse.gate_type = AttnGateType::None;
    attn.gqa_sparse_decode_256_split(&mut sink, &sparse, scratch, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("gqa_sparse_decode_256_split_s1_implILi16ELi4EE"));

    sink.clear_launches();
    sparse.n_heads = 20;
    sparse.n_kv_heads = 1;
    attn.gqa_sparse_decode_256_split(&mut sink, &sparse, scratch, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 1);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("gqa_sparse_decode_256_implILNS_12AttnGateTypeE0ELb0ELi32EE"));

    sparse.row_slot_stride = 0;
    assert!(attn
        .gqa_sparse_decode_256(&mut sink, &sparse, None, &[])
        .is_err());
    assert!(attn
        .gqa_sparse_decode_256_split(&mut sink, &sparse, scratch, None, &[])
        .is_err());

    let mut usm = GqaUsmSparseDecode256Args {
        q_rot: q_out,
        attn_gate: Some(gate),
        kv_vram,
        vram_cap_tokens: 1024,
        kv_host,
        row_slots,
        row_counts,
        row_slot_stride: 64,
        attn_out,
        m: 2,
        n_heads: 16,
        n_kv_heads: 2,
        gate_type: AttnGateType::Swish,
    };
    attn.gqa_usm_sparse_decode_256(&mut sink, &usm, None, &[])
        .unwrap();
    let usm_rec = sink.last_launch().unwrap();
    assert!(usm_rec
        .kernel_name
        .contains("gqa_usm_sparse_decode_256_implILNS_12AttnGateTypeE1ELb1ELi32EE"));
    assert_eq!(usm_rec.group_size, GroupSize::d1(32));
    assert_eq!(usm_rec.group_count, GroupCount::d1(32));

    sink.clear_launches();
    attn.gqa_usm_sparse_decode_256_split(&mut sink, &usm, scratch, None, &[])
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
    usm.attn_gate = None;
    usm.gate_type = AttnGateType::None;
    attn.gqa_usm_sparse_decode_256_split(&mut sink, &usm, scratch, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("gqa_usm_sparse_decode_256_split_s1_implILi16ELi4EE"));

    sink.clear_launches();
    usm.n_heads = 20;
    usm.n_kv_heads = 1;
    attn.gqa_usm_sparse_decode_256_split(&mut sink, &usm, scratch, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 1);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("gqa_usm_sparse_decode_256_implILNS_12AttnGateTypeE0ELb0ELi32EE"));

    usm.vram_cap_tokens = -1;
    assert!(attn
        .gqa_usm_sparse_decode_256(&mut sink, &usm, None, &[])
        .is_err());
    assert!(attn
        .gqa_usm_sparse_decode_256_split(&mut sink, &usm, scratch, None, &[])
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

    let mut rec = GdnRecurrentArgs {
        qkv_conv: qkv,
        z: Some(z),
        a,
        b,
        a_log,
        dt_bias,
        norm_w,
        rec_state,
        out,
        m: 4,
        num_k_heads: 16,
        num_v_heads: 32,
        eps: 1e-6,
        q_scale: 0.088_388_35,
        gate_type: AttnGateType::Swish,
    };
    gdn.gdn_recurrent_batched_pingpong(&mut sink, &rec, rec_spec, None, &[])
        .unwrap();
    let gated = sink.last_launch().unwrap();
    assert!(gated
        .kernel_name
        .contains("launch_gdn_recurrent_batched_pingpongILNS_12AttnGateTypeE1ELb1EE"));
    assert_eq!(gated.group_size, GroupSize::new(32, 1, 1));
    assert_eq!(gated.group_count, GroupCount::new(1, 32, 1));

    rec.z = None;
    rec.gate_type = AttnGateType::None;
    gdn.gdn_recurrent_batched_pingpong(&mut sink, &rec, rec_spec, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_gdn_recurrent_batched_pingpongILNS_12AttnGateTypeE0ELb0EE"));

    rec.m = 1;
    assert!(gdn
        .gdn_recurrent_batched_pingpong(&mut sink, &rec, rec_spec, None, &[])
        .is_err());

    let mut replay = GdnRestoreReplay36lArgs {
        conv_snap,
        rec_snap: rec_state,
        conv_base,
        rec_base: rec_spec,
        replay_qkv: qkv,
        replay_a: a,
        replay_b: b,
        d_layer_weights: layer_w,
        num_layers: 36,
        n_valid: 4,
        replay_max_m: 4,
        pos_start: 10,
        num_k_heads: 16,
        num_v_heads: 32,
        eps: 1e-6,
    };
    gdn.gdn_restore_and_replay_36l(&mut sink, &replay, None, &[])
        .unwrap();
    let rep_rec = sink.last_launch().unwrap();
    assert!(rep_rec
        .kernel_name
        .contains("launch_gdn_restore_and_replay_36l_implILb1EE"));
    assert_eq!(rep_rec.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(rep_rec.group_count, GroupCount::new(1, 36 * 32, 1));

    // n_valid == 0 falls back to state copy.
    replay.n_valid = 0;
    gdn.gdn_restore_and_replay_36l(&mut sink, &replay, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_gdn_state_copy"));

    replay.n_valid = 9;
    assert!(gdn
        .gdn_restore_and_replay_36l(&mut sink, &replay, None, &[])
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
    let mut norm_down = DhcNormDownSiluArgs {
        format: DhcWeightFormat::W4A16,
        x_hc,
        hc_norm_w: hc_norm,
        inject_w_f16: Some(inject_w),
        down_w,
        down_s,
        out_normed: normed,
        out_mid_pad: mid_pad,
        out_post: Some(out_post),
        hidden: 2048,
        lowrank: 128,
        up_k_pad: 256,
        eps: 1e-6,
        m: 1,
        prev_block_out: None,
        prev_h_post: None,
        x_hc_injected_out: None,
    };
    misc.dhc4_fused_norm_down_silu(&mut sink, &norm_down, None, &[])
        .unwrap();
    let nd1 = sink.last_launch().unwrap();
    assert!(nd1
        .kernel_name
        .contains("launch_dhc4_fused_norm_down_silu_rowsILi1ELi8EE"));
    assert_eq!(nd1.group_size, GroupSize::d1(32));
    assert_eq!(nd1.group_count, GroupCount::d1(8 + 4));

    norm_down.format = DhcWeightFormat::Q8_0;
    norm_down.hidden = 2560;
    norm_down.m = 2;
    norm_down.prev_block_out = Some(prev_out);
    norm_down.prev_h_post = Some(prev_post);
    norm_down.x_hc_injected_out = Some(injected);
    misc.dhc4_fused_norm_down_silu(&mut sink, &norm_down, None, &[])
        .unwrap();
    let nd2 = sink.last_launch().unwrap();
    assert!(nd2
        .kernel_name
        .contains("launch_dhc4_q8_fused_norm_down_silu_rowsILi2ELi10EE"));
    assert_eq!(nd2.group_size, GroupSize::d1(40));
    assert_eq!(nd2.group_count, GroupCount::d1(8 + 2));

    norm_down.up_k_pad = 64;
    assert!(misc
        .dhc4_fused_norm_down_silu(&mut sink, &norm_down, None, &[])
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
    df2.dflash2_rmsnorm_f32_to_f16(
        &mut sink,
        &Dflash2RmsnormF32ToF16Args {
            x_f32: b0,
            weight: b1,
            out_f16: b2,
            m: 4,
            hidden: 2048,
            eps: 1e-6,
        },
    )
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

    df2.dflash2_rmsnorm_f32_to_f16(
        &mut sink,
        &Dflash2RmsnormF32ToF16Args {
            x_f32: b0,
            weight: b1,
            out_f16: b2,
            m: 4,
            hidden: 4096,
            eps: 1e-6,
        },
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_dflash2_rmsnorm_f32_to_f16_fastILi64ELi1EE"));

    df2.dflash2_rmsnorm_f32_to_f16(
        &mut sink,
        &Dflash2RmsnormF32ToF16Args {
            x_f32: b0,
            weight: b1,
            out_f16: b2,
            m: 4,
            hidden: 6144,
            eps: 1e-6,
        },
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_dflash2_rmsnorm_f32_to_f16_fastILi64ELi2EE"));

    assert!(df2
        .dflash2_rmsnorm_f32_to_f16(
            &mut sink,
            &Dflash2RmsnormF32ToF16Args {
                x_f32: b0,
                weight: b1,
                out_f16: b2,
                m: 4,
                hidden: 32,
                eps: 1e-6,
            },
        )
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
        &Dflash2FusedQkvBidirAttnArgs {
            qkv: b0,
            q_norm: Some(b1),
            k_norm: Some(b2),
            rope_lo: Some(b3),
            rope_hi: Some(b4),
            k_ctx: Some(b5),
            v_ctx: Some(b6),
            attn_out: b7,
            pos_ctx_dev: b0,
            block_size: 8,
            n_heads: 16,
            n_kv_heads: 4,
            sliding_window: 256,
            causal_block: false,
            kv_ring_cap: 1024,
            rms_eps: 1e-6,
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
        &Dflash2FusedConvFinishRmsnormArgs {
            x_in: b0,
            base_kernel_finish: None,
            delta_kernels: None,
            residual_f32: b1,
            norm_w: b2,
            out_norm_f16: b3,
            block_size: 4,
            hidden: 2048,
            eps: 1e-6,
            norm_row_offset: 0,
            norm_rows: -1,
        },
    )
    .unwrap();
    let cf0 = sink.last_launch().unwrap().clone();
    assert!(cf0
        .kernel_name
        .contains("launch_dflash2_fused_conv_finish_rmsnorm_fastILi32ELi1ELb0EE"));

    df2.dflash2_fused_conv_finish_rmsnorm(
        &mut sink,
        &Dflash2FusedConvFinishRmsnormArgs {
            x_in: b0,
            base_kernel_finish: Some(b4),
            delta_kernels: Some(b5),
            residual_f32: b1,
            norm_w: b2,
            out_norm_f16: b3,
            block_size: 4,
            hidden: 4096,
            eps: 1e-6,
            norm_row_offset: 1,
            norm_rows: 3,
        },
    )
    .unwrap();
    let cf1 = sink.last_launch().unwrap();
    assert!(cf1
        .kernel_name
        .contains("launch_dflash2_fused_conv_finish_rmsnorm_fastILi64ELi1ELb1EE"));
    assert_eq!(cf1.args.len(), cf0.args.len() + 3);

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

fn run_extended_dspark_ops(catalog: &KernelCatalog, require_schema: bool) {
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

    loops
        .inkling_dspark_mix(
            &mut sink,
            &DsparkMixArgs {
                taps: b0,
                b_count: 4,
                tap_stride: 8,
                fuse_alpha: b1,
                n0: b2,
                n1: b3,
                n2: b4,
                n3: b5,
                out_mix: b6,
                f_ring: b7,
                hidden: 2048,
                eps: 1e-6,
                pos_start: 0,
            },
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_inkling_dspark_mix"));
    assert_eq!(sink.last_launch().unwrap().group_size, GroupSize::d1(16));
    assert_eq!(sink.last_launch().unwrap().group_count, GroupCount::d1(16));

    loops
        .inkling_dspark_store_ctx_kv(
            &mut sink,
            &DsparkStoreCtxKvArgs {
                kv_in: b0,
                k_norm_ctx: b1,
                rope_cos: b2,
                rope_sin: b3,
                k_cache: b4,
                v_cache: b5,
                b_count: 4,
                n_kv: 4,
                head_dim: 128,
                cap: 512,
                eps: 1e-6,
                pos_start: 16,
            },
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_inkling_dspark_store_ctx_kv"));
    assert_eq!(sink.last_launch().unwrap().group_count, GroupCount::d1(16));

    loops
        .inkling_dspark_init_block(
            &mut sink,
            &DsparkInitBlockArgs {
                h_embed_tokens: b0,
                embed_norm: b1,
                mask_embed: b2,
                anchor_tok: 42,
                block_x: b3,
                block_size: 8,
                hidden: 2048,
                eps: 1e-6,
            },
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_inkling_dspark_init_block"));
    assert_eq!(sink.last_launch().unwrap().group_count, GroupCount::d1(8));

    loops
        .inkling_dspark_block_qk_rope(
            &mut sink,
            &DsparkBlockQkRopeArgs {
                qkv: b0,
                q_norm: b1,
                k_norm: b2,
                rope_cos: b3,
                rope_sin: b4,
                block_size: 8,
                n_heads: 12,
                n_kv: 3,
                head_dim: 128,
                eps: 1e-6,
                pos_start: 16,
            },
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_inkling_dspark_block_qk_rope"));
    assert_eq!(
        sink.last_launch().unwrap().group_count,
        GroupCount::d1(8 * 15)
    );

    loops
        .inkling_dspark_attn(
            &mut sink,
            &DsparkAttnArgs {
                qkv: b0,
                k_cache: b1,
                v_cache: b2,
                attn_out: b3,
                block_size: 8,
                n_heads: 12,
                n_kv: 3,
                head_dim: 128,
                cap: 512,
                max_win: 256,
                pos_start: 32,
            },
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_inkling_dspark_attn"));
    assert_eq!(
        sink.last_launch().unwrap().group_count,
        GroupCount::d1(8 * 12)
    );

    loops
        .inkling_dspark_swiglu(&mut sink, b0, b1, 8, 1024)
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_inkling_dspark_swiglu"));
    assert_eq!(
        sink.last_launch().unwrap().group_count,
        GroupCount::d1(8 * 16)
    );
    assert!(loops
        .inkling_dspark_swiglu(&mut sink, b0, b1, 8, 96)
        .is_err());

    loops
        .inkling_dspark_markov_pre(
            &mut sink,
            &DsparkMarkovPreArgs {
                f_ring: b0,
                normed_h: b1,
                rnn_w_f: b2,
                rnn_w_h: b3,
                c_f: b4,
                c_h: b5,
                state: b6,
                num_drafts: 7,
                hidden: 2048,
                rank: DSPARK_MARKOV_RANK as i32,
                pos_start: 16,
            },
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_inkling_dspark_markov_pre"));
    assert_eq!(
        sink.last_launch().unwrap().group_count,
        GroupCount::d1(3 * DSPARK_MARKOV_RANK as u32)
    );

    loops
        .inkling_dspark_topk256_f16(
            &mut sink,
            &DsparkTopk256F16Args {
                base_logits_f16: b0,
                cand_val: b1,
                cand_tok: b2,
                num_drafts: 7,
                vocab_stride: 65_536,
                argmax_vocab: 65_000,
            },
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_inkling_dspark_topk256_f16"));
    assert_eq!(
        sink.last_launch().unwrap().group_count,
        GroupCount::d1(7 * 32)
    );
    assert!(loops
        .inkling_dspark_topk256_f16(
            &mut sink,
            &DsparkTopk256F16Args {
                base_logits_f16: b0,
                cand_val: b1,
                cand_tok: b2,
                num_drafts: 7,
                vocab_stride: 65_000,
                argmax_vocab: 65_536,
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
    let mut verify = SwaAttnVerifyArgs {
        bufs: SwaAttnBufs {
            q_in: b0,
            r_in: Some(b1),
            gate_in: Some(b2),
            k_cache: b3,
            v_cache: b4,
            q8_scales: None,
            q_clip_scale: None,
            rel_logits_proj: None,
            rel_clip_scale: None,
            sinks: Some(b5),
            out: b6,
        },
        params: SwaAttnParams {
            num_heads: 16,
            num_kv_heads: 4,
            head_dim: 128,
            d_rel: 16,
            swa_window: 256,
            max_kv_slots: 4096,
            kv_len: 512,
            pos: 508,
            qk_clip: 0.0,
            rel_clip: 0.0,
            log_scale_floor: 1.0,
            log_scale_alpha: 0.0,
            is_global: false,
            rel_extent: 16,
        },
        m: 4,
        q_stride: 2048,
        r_stride: 256,
        gate_stride: 2048,
        sinks_stride: 16,
        force_split_kv: 4,
    };
    loops
        .swa_attn_verify(&mut sink, &verify, None, &[])
        .unwrap();
    let sv0 = sink.last_launch().unwrap();
    assert!(sv0
        .kernel_name
        .contains("launch_inkling_attn_verify_implILi4ELb0EE"));
    assert_eq!(sv0.group_size, GroupSize::new(4, 1, 1));
    assert_eq!(sv0.group_count, GroupCount::new(1, 64, 1));

    verify.bufs.q8_scales = Some((b7, b8));
    verify.bufs.rel_logits_proj = Some(b9);
    verify.force_split_kv = 8;
    loops
        .swa_attn_verify(&mut sink, &verify, None, &[])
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

    verify.m = 0;
    assert!(loops
        .swa_attn_verify(&mut sink, &verify, None, &[])
        .is_err());

    // inkling_qrgs_kv_w4a16
    loops
        .inkling_qrgs_kv_w4a16(
            &mut sink,
            &InklingQrgsKvW4a16Args {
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
                qrgs_rows: 2048,
                kv_dim: 512,
                hidden: INKLING_HIDDEN,
            },
        )
        .unwrap();
    let qkv_rec = sink.last_launch().unwrap();
    assert!(qkv_rec.kernel_name.contains("launch_inkling_qrgs_kv_w4a16"));
    assert_eq!(qkv_rec.group_size, GroupSize::d1(12));
    assert_eq!(qkv_rec.group_count, GroupCount::d1(48));

    // inkling_attn_prep_store_q8 (local vs global)
    let mut prep = AttnPrepStoreQ8Args {
        qrgs: b0,
        k_proj: b1,
        v_proj: b2,
        in_k: None,
        in_v: None,
        k_sconv_w: b3,
        v_sconv_w: b4,
        k_sconv_proj: None,
        v_sconv_proj: None,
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
        is_global: false,
        qk_clip: 0.0,
        rel_clip: 0.0,
        eps: 1e-6,
        pos_imm: 12,
        pos_dev: None,
    };
    loops.inkling_attn_prep_store_q8(&mut sink, &prep).unwrap();
    let p_loc = sink.last_launch().unwrap().clone();
    assert!(p_loc
        .kernel_name
        .contains("launch_inkling_attn_prep_store_q8_implILb0EE"));
    assert_eq!(p_loc.group_size, GroupSize::new(4, 1, 1));
    assert_eq!(p_loc.group_count, GroupCount::new(1, 28, 1));

    prep.is_global = true;
    prep.in_k = Some(b0);
    prep.in_v = Some(b1);
    prep.k_sconv_proj = Some(b2);
    prep.v_sconv_proj = Some(b3);
    loops.inkling_attn_prep_store_q8(&mut sink, &prep).unwrap();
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
            &InklingOProjSconvResArgs {
                x: b0,
                o_w: b1,
                o_s: b2,
                w_static: b3,
                ring: b4,
                res_in: Some(b5),
                out: b6,
                hidden: INKLING_HIDDEN,
                q_dim: 2048,
                pos_imm: 12,
                pos_dev: None,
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
            &InklingMoeDownSconvResArgs {
                x_mid: b0,
                experts_qw: b1,
                experts_sc: b2,
                active_expert_ids: b3,
                active_expert_weights: b4,
                w_static: b5,
                ring: b6,
                res_in: Some(b7),
                out: b8,
                num_active: 8,
                hidden: INKLING_HIDDEN,
                inter: 1024,
                pos_imm: 12,
                pos_dev: None,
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

fn run_extended_dflash2_dspark_loop_ops(catalog: &KernelCatalog, require_schema: bool) {
    run_extended_dflash2_ops(catalog, require_schema);
    run_extended_dspark_ops(catalog, require_schema);
    run_extended_loop_ops(catalog, require_schema);
}

#[test]
fn extended_attn_gdn_misc_and_nemochonk_ops() {
    let catalog = KernelCatalog::mock_all();
    run_extended_attn_gdn_misc_ops(&catalog, false);
}

#[test]
fn extended_dflash2_dspark_and_loop_ops() {
    let catalog = KernelCatalog::mock_all();
    run_extended_dflash2_dspark_loop_ops(&catalog, false);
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
    run_extended_dflash2_dspark_loop_ops(&catalog, true);
    super::extended_moe_ops::run_extended_moe_mla_quant_ops(&catalog, true);
}
