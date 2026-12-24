use super::*;

#[test]
fn gdn_ops_conv1d_fused_recurrent_and_pingpong() {
    let catalog = KernelCatalog::mock_all();
    let gdn = GdnKernels::new(&catalog);
    let mut sink = RecordingComputeSink::strict();

    let qkv_in = sink.alloc("qkv_in", 65_536).unwrap();
    let qkv_out = sink.alloc("qkv_out", 65_536).unwrap();
    let conv_w = sink.alloc("conv_w", 16_384).unwrap();
    let conv_bias = sink.alloc("conv_bias", 4_096).unwrap();
    let conv_state = sink.alloc("conv_state", 32_768).unwrap();
    let x = sink.alloc("x", 16_384).unwrap();
    let wa = sink.alloc("wa", 16_384).unwrap();
    let wb = sink.alloc("wb", 16_384).unwrap();
    let a = sink.alloc("a", 4_096).unwrap();
    let b = sink.alloc("b", 4_096).unwrap();
    let a_log = sink.alloc("a_log", 1_024).unwrap();
    let dt_bias = sink.alloc("dt_bias", 1_024).unwrap();
    let norm_w = sink.alloc("norm_w", 4_096).unwrap();
    let rec_state = sink.alloc("rec_state", 131_072).unwrap();
    let rec_spec = sink.alloc("rec_spec", 131_072).unwrap();
    let z = sink.alloc("z", 32_768).unwrap();
    let out = sink.alloc("out", 32_768).unwrap();

    let mut conv_args = GdnConv1dArgs {
        qkv_in,
        conv_w,
        conv_bias: None,
        conv_state,
        qkv_out,
        m: 1,
        channels: 2048,
        ring_pos_imm: 3,
        ring_pos_dev: None,
    };
    gdn.gdn_conv1d_silu(&mut sink, &conv_args, None, &[])
        .unwrap();
    let no_bias = sink.last_launch().unwrap().clone();
    assert!(no_bias.kernel_name.contains("gdn_conv1d_silu_implILb0EE"));
    assert_eq!(no_bias.group_count, GroupCount::d1(2));

    conv_args.conv_bias = Some(conv_bias);
    gdn.gdn_conv1d_silu(&mut sink, &conv_args, None, &[])
        .unwrap();
    assert_eq!(
        sink.last_launch().unwrap().args.len(),
        no_bias.args.len() + 1
    );

    // Heterogeneous WG-fused a/b proj + conv1d (m=2).
    gdn.gdn_ab_conv1d_silu_fused(
        &mut sink,
        &GdnAbConv1dSiluParams {
            x,
            wa,
            wb,
            out_a: a,
            out_b: b,
            qkv_in,
            conv_w,
            conv_bias,
            conv_state,
            qkv_out,
            num_v_heads: 32,
            hidden: 2048,
            channels: 2048,
            ring_pos_imm: 3,
            ..Default::default()
        },
        2,
        None,
        &[],
    )
    .unwrap();
    let fused = sink.last_launch().unwrap();
    assert!(fused
        .kernel_name
        .contains("gdn_ab_conv1d_silu_fused_implILi2ELb1EE"));
    assert_eq!(fused.group_count, GroupCount::d1(32 + 2));

    // Recurrent step M=1 (local 16) vs batched M=4 (local 32), plus M=2 ping-pong and state copy.
    let mut rec = GdnRecurrentBatchedParams {
        qkv_conv: qkv_out,
        z,
        a,
        b,
        a_log,
        dt_bias,
        norm_w,
        rec_src: rec_state,
        rec_dst: rec_spec,
        out,
        m: 1,
        num_v_heads: 32,
        eps: 1e-6,
        q_scale: 0.088_388_35,
        ..Default::default()
    };
    gdn.gdn_recurrent_step(&mut sink, &rec, 16, AttnGateType::Swish, None, &[])
        .unwrap();
    assert_eq!(
        sink.last_launch().unwrap().group_size,
        GroupSize::new(16, 1, 1)
    );
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_gdn_recurrent_m1"));

    rec.m = 4;
    gdn.gdn_recurrent_step(&mut sink, &rec, 16, AttnGateType::Swish, None, &[])
        .unwrap();
    assert_eq!(
        sink.last_launch().unwrap().group_size,
        GroupSize::new(32, 1, 1)
    );
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_gdn_recurrent_batched"));

    gdn.gdn_recurrent_m2_pingpong(&mut sink, &rec, 16, AttnGateType::Swish, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_gdn_recurrent_m2_pingpong"));

    gdn.gdn_state_copy(
        &mut sink,
        Some(conv_state),
        Some(rec_state),
        Some(qkv_in),
        Some(rec_spec),
        2048,
        32,
        128,
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_gdn_state_copy"));

    // Error paths: invalid m=9 and misaligned channels.
    rec.m = 9;
    assert!(gdn
        .gdn_recurrent_step(&mut sink, &rec, 16, AttnGateType::Swish, None, &[])
        .is_err());
    conv_args.channels = 96;
    assert!(gdn
        .gdn_conv1d_silu(&mut sink, &conv_args, None, &[])
        .is_err());
}

#[test]
fn mla_ops_rope_absorb_split_decode_slab_and_router() {
    let catalog = KernelCatalog::mock_all();
    let mla = MlaKernels::new(&catalog);
    let mut sink = RecordingComputeSink::strict();

    let kv_a = sink.alloc("kv_a", 32_768).unwrap();
    let kv_a_norm = sink.alloc("kv_a_norm", 4_096).unwrap();
    let q_b = sink.alloc("q_b", 65_536).unwrap();
    let cos = sink.alloc("cos", 16_384).unwrap();
    let sin = sink.alloc("sin", 16_384).unwrap();
    let c_kv_i8 = sink.alloc("c_kv_i8", 65_536).unwrap();
    let c_kv_sc = sink.alloc("c_kv_sc", 16_384).unwrap();
    let k_pe = sink.alloc("k_pe", 32_768).unwrap();
    let w_uk_q8 = sink.alloc("w_uk_q8", 131_072).unwrap();
    let w_uk_sc = sink.alloc("w_uk_sc", 16_384).unwrap();
    let q_abs = sink.alloc("q_abs", 65_536).unwrap();
    let o_lat = sink.alloc("o_lat", 65_536).unwrap();
    let part_o = sink.alloc("part_o", 131_072).unwrap();
    let part_m = sink.alloc("part_m", 16_384).unwrap();
    let part_l = sink.alloc("part_l", 16_384).unwrap();
    let kv_b = sink.alloc("kv_b", 131_072).unwrap();
    let o_h = sink.alloc("o_h", 65_536).unwrap();
    let x = sink.alloc("x", 16_384).unwrap();
    let gate_w = sink.alloc("gate_w", 65_536).unwrap();
    let e_bias = sink.alloc("e_bias", 4_096).unwrap();
    let out_ids = sink.alloc("out_ids", 4_096).unwrap();
    let out_wts = sink.alloc("out_wts", 4_096).unwrap();

    mla.rope_kv_write(
        &mut sink,
        &MlaRopeKvWriteParams {
            kv_a,
            kv_a_norm_w: kv_a_norm,
            q_b,
            rope_cos: cos,
            rope_sin: sin,
            c_kv_i8,
            c_kv_sc,
            k_pe_f16: k_pe,
            pos_start: 10,
            n_heads: 16,
            d_nope: 128,
            rope_interleave: 1,
            eps: 1e-6,
            ..Default::default()
        },
        3,
        None,
        &[],
    )
    .unwrap();
    assert_eq!(
        sink.last_launch().unwrap().group_count,
        GroupCount::new(1, 3, 1)
    );

    mla.absorb_q(
        &mut sink,
        q_b,
        w_uk_q8,
        w_uk_sc,
        q_abs,
        5,
        16,
        128,
        None,
        &[],
    )
    .unwrap();
    assert_eq!(
        sink.last_launch().unwrap().group_count,
        GroupCount::new(8, 16, 2)
    );

    // Single-split decode emits 1 kernel; multi-split (num_splits=4) emits absorbed_decode + split_reduce.
    sink.clear_launches();
    let mut dec = MlaAbsorbedDecodeParams {
        q_abs,
        q_b,
        c_kv_i8,
        c_kv_sc,
        k_pe_f16: k_pe,
        o_latent: o_lat,
        part_o,
        part_m,
        part_l,
        n_heads: 16,
        pos_start: 128,
        num_splits: 1,
        d_nope: 128,
        softmax_scale: 0.072,
        ..Default::default()
    };
    mla.absorbed_decode(&mut sink, &dec, 1, None, &[]).unwrap();
    assert_eq!(sink.launch_count(), 1);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("launch_mla_absorbed_decode_implILb1EE"));

    sink.clear_launches();
    dec.num_splits = 4;
    mla.absorbed_decode(&mut sink, &dec, 1, None, &[]).unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("launch_mla_absorbed_decode_implILb0EE"));
    assert!(sink.launches()[1]
        .kernel_name
        .contains("launch_mla_split_reduceE"));

    // Unabsorbed prefill slab: (128, 128) and (192, 256) valid; (128, 256) rejected.
    let slab = MlaFlashPrefillParams {
        q_b,
        kv_b,
        k_pe_f16: k_pe,
        state_o: part_o,
        state_m: part_m,
        state_l: part_l,
        out: o_h,
        m: 16,
        pos_start: 0,
        n_heads: 16,
        d_nope: 128,
        kv_slab_start: 0,
        slab_len: 32,
        is_last_slab: 1,
        softmax_scale: 0.072,
        ..Default::default()
    };
    mla.unabsorbed_flash_prefill_slab(&mut sink, &slab, 128, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("ILi128ELi128EE"));
    assert!(mla
        .unabsorbed_flash_prefill_slab(&mut sink, &slab, 256, None, &[])
        .is_err());

    // Router noaux_tc valid + invalid n_group divisibility error.
    let mut rargs = MlaRouterArgs {
        x,
        gate_w,
        e_bias: Some(e_bias),
        out_ids,
        out_wts,
        out_keff: None,
        m: 2,
        hidden: 2048,
        num_experts: 64,
        top_k: 4,
        n_group: 8,
        topk_group: 2,
        norm_topk_prob: true,
        routed_scaling_factor: 1.5,
    };
    mla.router_noaux_tc(&mut sink, &rargs, None, &[]).unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_mla_router_noaux_tcE"));
    rargs.n_group = 6;
    assert!(mla.router_noaux_tc(&mut sink, &rargs, None, &[]).is_err());
}

#[test]
fn nemochonk_ops_wide_res_gdp_router_and_dsa() {
    let catalog = KernelCatalog::mock_all();
    let nc = NemoChonkKernels::new(&catalog);
    let mut sink = RecordingComputeSink::strict();

    let buf = sink.alloc("buf", 65_536).unwrap();
    let streams = sink.alloc("streams", 131_072).unwrap();
    let w = sink.alloc("w", 32_768).unwrap();
    let b = sink.alloc("b", 32_768).unwrap();
    let out = sink.alloc("out", 65_536).unwrap();
    let extra = sink.alloc("extra", 65_536).unwrap();
    let ids = sink.alloc("ids", 8_192).unwrap();
    let wts = sink.alloc("wts", 8_192).unwrap();
    let k_cache = sink.alloc("k_cache", 65_536).unwrap();
    let v_cache = sink.alloc("v_cache", 65_536).unwrap();
    let part_o = sink.alloc("part_o", 65_536).unwrap();
    let part_ml = sink.alloc("part_ml", 8_192).unwrap();

    nc.clamped_relu2_inplace(&mut sink, buf, 2048, 16.0, None, &[])
        .unwrap();
    nc.wide_res_init(&mut sink, buf, streams, 2, 2048, 3, None, &[])
        .unwrap();
    nc.wide_res_read_rmsnorm(
        &mut sink,
        &WideResReadRmsNormArgs {
            streams,
            read_w: w,
            norm_w: b,
            out,
            m: 2,
            dim: 2048,
            eps: 1e-5,
        },
        None,
        &[],
    )
    .unwrap();
    nc.wide_res_write(
        &mut sink,
        &WideResWriteArgs {
            streams,
            u: out,
            extra: Some(extra),
            ret_w: w,
            write_w: b,
            m: 2,
            dim: 2048,
        },
        None,
        &[],
    )
    .unwrap();
    nc.router_topk(
        &mut sink,
        &NemoChonkRouterArgs {
            x: out,
            router_w: w,
            router_bias: Some(b),
            out_ids: ids,
            out_wts: wts,
            num_experts: 512,
            hidden: 2048,
            top_k: 8,
            routed_scale: 3.16,
            bias_in_score_space: true,
            m: 2,
        },
        None,
        &[],
    )
    .unwrap();
    nc.gdp_step(
        &mut sink,
        &NemoChonkGdpStepArgs {
            qkv_in: buf,
            dbg_in: extra,
            a_log: w,
            dt_bias: b,
            o_norm_w: w,
            state: streams,
            out,
            m: 2,
            n_heads: 24,
            norm_eps: 1e-5,
            decay_lb: -1e30,
            state_snaps: None,
        },
        None,
        &[],
    )
    .unwrap();
    nc.layernorm_f16(
        &mut sink,
        &LayerNormF16Args {
            x: buf,
            w,
            b,
            out,
            m: 2,
            dim: 2048,
            eps: 1e-6,
        },
        None,
        &[],
    )
    .unwrap();
    nc.dsa_kv_scatter(
        &mut sink,
        &DsaKvScatterArgs {
            qkv_in: buf,
            k_cache,
            v_cache,
            m: 2,
            q_dim: 2048,
            head_dim: 256,
            qkv_stride: 2560,
            start_pos: 0,
        },
        None,
        &[],
    )
    .unwrap();
    nc.dsa_indexer_scores(
        &mut sink,
        &DsaIndexerScoresArgs {
            iq: buf,
            ik_cache: k_cache,
            iw: w,
            scores_out: out,
            q_len: 2,
            kv_len: 64,
            start_pos: 62,
            score_stride: 64,
            iw_stride: 4,
            inv_sqrt_hd: 0.044_194_173,
        },
        None,
        &[],
    )
    .unwrap();

    // DSA MQA-256 forward: num_splits=1 (direct) vs num_splits=4 (partial_o + partial_ml).
    nc.dsa_mqa256_fwd(
        &mut sink,
        &DsaMqa256FwdArgs {
            q_in: buf,
            k_cache,
            v_cache,
            topk_ids: None,
            out: Some(out),
            partial_o: None,
            partial_ml: None,
            q_len: 1,
            start_pos: 128,
            topk: 2048,
            q_stride: 2048,
            n_heads: 8,
            num_splits: 1,
            scale: 0.0625,
        },
        None,
        &[],
    )
    .unwrap();
    nc.dsa_mqa256_fwd(
        &mut sink,
        &DsaMqa256FwdArgs {
            q_in: buf,
            k_cache,
            v_cache,
            topk_ids: Some(ids),
            out: None,
            partial_o: Some(part_o),
            partial_ml: Some(part_ml),
            q_len: 1,
            start_pos: 4096,
            topk: 2048,
            q_stride: 2048,
            n_heads: 8,
            num_splits: 4,
            scale: 0.0625,
        },
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 11);

    // Invalid dim rejected.
    assert!(nc
        .clamped_relu2_inplace(&mut sink, buf, 100, 16.0, None, &[])
        .is_err());
}

#[test]
fn misc_ops_dhc4_rmsnorm_and_argmax_sequences() {
    let catalog = KernelCatalog::mock_all();
    let misc = MiscKernels::new(&catalog);
    let mut sink = RecordingComputeSink::strict();

    let x_hc = sink.alloc("x_hc", 65_536).unwrap();
    let norm_w = sink.alloc("norm_w", 16_384).unwrap();
    let down_w = sink.alloc("down_w", 65_536).unwrap();
    let down_s = sink.alloc("down_s", 16_384).unwrap();
    let up_w = sink.alloc("up_w", 65_536).unwrap();
    let up_s = sink.alloc("up_s", 16_384).unwrap();
    let s_norm = sink.alloc("s_norm", 65_536).unwrap();
    let s_mid = sink.alloc("s_mid", 16_384).unwrap();
    let out = sink.alloc("out", 65_536).unwrap();
    let logits = sink.alloc_aligned("logits", 131_072, 64).unwrap();
    let tok_out = sink.alloc("tok_out", 256).unwrap();
    let sv = sink.alloc("sv", 4_096).unwrap();
    let si = sink.alloc("si", 4_096).unwrap();

    // DHC4 2-kernel pipeline: hidden=2560 (% 1280 == 0 -> st=10, local=40) with Q8_0 weights.
    misc.dhc4_fused_2k(
        &mut sink,
        &DhcFused2kArgs {
            format: DhcWeightFormat::Q8_0,
            x_hc,
            hc_norm_w: norm_w,
            inject_w_f16: None,
            down_w,
            down_s,
            up_w,
            up_s,
            hc_normed_scratch: s_norm,
            hc_mid_pad_scratch: s_mid,
            out_mixed: out,
            out_post: None,
            hidden: 2560,
            lowrank: 128,
            up_k_pad: 256,
            eps: 1e-6,
            m: 2,
            prev_block_out: None,
            prev_h_post: None,
            x_hc_injected_out: None,
        },
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("dhc4_q8_fused_norm_down_silu_rowsILi2ELi10EE"));
    assert_eq!(sink.launches()[0].group_size, GroupSize::d1(40));
    assert!(sink.launches()[1]
        .kernel_name
        .contains("dhc4_q8_fused_up_gated_mix_implILi2ELi2EE"));

    // RMSNorm fast tiers + generic fallback.
    sink.clear_launches();
    let x_reg = xedeek_l0::SyntheticDeviceRegion::new(x_hc, 65_536).unwrap();
    let nw_reg = xedeek_l0::SyntheticDeviceRegion::new(norm_w, 65_536).unwrap();
    let mut out_reg = xedeek_l0::SyntheticDeviceRegion::new(out, 65_536).unwrap();
    for (hidden, expected_sub, expected_tpr) in [
        (1024, "launch_rmsnorm_fastILi16ELi1EE", 16),
        (2048, "launch_rmsnorm_fastILi32ELi1EE", 32),
        (4096, "launch_rmsnorm_fastILi64ELi1EE", 64),
        (6144, "launch_rmsnorm_fastILi64ELi2EE", 64),
        (3000, "launch_rmsnormERN", 32),
    ] {
        misc.rmsnorm(
            &mut sink,
            x_reg.as_typed_ref::<u16>().unwrap(),
            nw_reg.as_typed_ref::<f32>().unwrap(),
            out_reg.as_typed_mut::<u16>().unwrap(),
            3,
            hidden,
            1e-6,
            None,
            &[],
        )
        .unwrap();
        let rec = sink.last_launch().unwrap();
        assert!(rec.kernel_name.contains(expected_sub));
        assert_eq!(rec.group_size, GroupSize::new(expected_tpr, 1, 1));
    }

    // Argmax single vs 2-stage sequence + misaligned logits error.
    sink.clear_launches();
    let logits_reg = xedeek_l0::SyntheticDeviceRegion::new(logits, 131_072).unwrap();
    let mut tok_reg = xedeek_l0::SyntheticDeviceRegion::new(tok_out, 256).unwrap();
    misc.gpu_argmax_f16_single(
        &mut sink,
        logits_reg.as_typed_ref::<u16>().unwrap(),
        tok_reg.as_typed_mut::<i32>().unwrap(),
        None,
        1,
        1024,
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 1);

    misc.gpu_argmax_f16_2stage(
        &mut sink,
        logits,
        tok_out,
        None,
        sv,
        si,
        2,
        65_536,
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 3);
    assert!(sink.launches()[1]
        .kernel_name
        .contains("launch_gpu_argmax_f16_nd_itemILi2EEEE_"));
    assert!(sink.launches()[2]
        .kernel_name
        .contains("launch_gpu_argmax_f16_nd_itemILi1EEEE_"));
    let misaligned_logits = xedeek_l0::SyntheticDeviceRegion::new(logits + 32, 4096).unwrap();
    assert!(misc
        .gpu_argmax_f16_single(
            &mut sink,
            misaligned_logits.as_typed_ref::<u16>().unwrap(),
            tok_reg.as_typed_mut::<i32>().unwrap(),
            None,
            1,
            1024,
            None,
            &[],
        )
        .is_err());
}

#[test]
fn loop_and_dspark_ops_multi_kernel_sequences() {
    let catalog = KernelCatalog::mock_all();
    let loops = LoopKernels::new(&catalog);
    let mut sink = RecordingComputeSink::strict();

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

    // SWA attention decode (Q8 KV, win_len=512 -> sk=16 auto, sk=8 forced).
    let swa = SwaAttnDecodeParams {
        q_in: b0,
        r_in: b1,
        gate_in: b2,
        sinks: b3,
        k_cache: b4,
        v_cache: b5,
        k_scales: b6,
        v_scales: b7,
        out: b8,
        pos_imm: 511,
        max_kv_slots: 4096,
        d_rel: 16,
        is_global: 1,
        ..Default::default()
    };
    loops
        .swa_attn_decode(&mut sink, &swa, (16, 4), 0, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("inkling_attn_decode_q8_implILi16ELb0EE"));
    loops
        .swa_attn_decode(&mut sink, &swa, (16, 4), 8, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("inkling_attn_decode_q8_implILi8ELb0EE"));

    // Depth norm (M=1).
    loops
        .inkling_depth_norm(
            &mut sink,
            &InklingDepthNormParams {
                x: b0,
                out0: b1,
                norm0: b2,
                hidden: INKLING_HIDDEN,
                n_out: 1,
                eps: 1e-6,
                ..Default::default()
            },
            1,
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_inkling_depth_norm"));

    // Cross-pass controller v2 emits a 4-kernel sequence.
    sink.clear_launches();
    loops
        .inkling_controller_v2(
            &mut sink,
            &InklingControllerV2Params {
                x0: b0,
                cp_q0: b1,
                out0: b2,
                saved: b3,
                prior_last: b4,
                w_down: b5,
                w_up_forget: b6,
                w_up_gain: b7,
                norm0: b8,
                msg_scratch: b9,
                cat_scratch: b10,
                d_scratch: b10 + 16_384,
                n_streams: 1,
                hidden: INKLING_HIDDEN,
                eps: 1e-6,
                ..Default::default()
            },
            1,
        )
        .unwrap();
    assert_eq!(sink.launch_count(), 4);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("launch_inkling_controller_v2"));
    assert!(sink.launches()[1]
        .kernel_name
        .contains("launch_controller_v2_tail_2304ILb0EE_nd_itemILi2EEEE_"));
    assert!(sink.launches()[2]
        .kernel_name
        .contains("launch_controller_v2_tail_2304ILb0EE_nd_itemILi2EEEE0_"));
    assert!(sink.launches()[3]
        .kernel_name
        .contains("launch_controller_v2_tail_2304ILb0EE_nd_itemILi2EEEE1_"));

    // Inkling MoE router emits 2 kernels; gate-up uses schema-adaptive u64 strides.
    sink.clear_launches();
    loops
        .inkling_moe_router_topk(
            &mut sink,
            &InklingMoeRouterTopkParams {
                x: b0,
                router_weight: b1,
                router_bias: b2,
                out_expert_ids: b3,
                out_expert_weights: b4,
                num_experts: 128,
                hidden: 2048,
                top_k: 8,
                route_scale: 1.0,
                logits_scratch: b5,
                min_k: 8,
                ..Default::default()
            },
            2,
        )
        .unwrap();
    assert_eq!(sink.launch_count(), 2);

    loops
        .inkling_moe_gate_up_swiglu(
            &mut sink,
            &MoeM1GateUpParams {
                x: b0,
                experts_qw: b1,
                experts_sc: b2,
                active_expert_ids: b3,
                out_mid: b4,
                inter: 1024,
                act_p0: 7.0,
                act_p1: 7.0,
                ..Default::default()
            },
            8,
            2048,
        )
        .unwrap();
    assert!(matches!(
        sink.last_launch().unwrap().arg(5),
        Some(KernelArg::Scalar(_))
    ));

    // Softcap argmax emits 2 kernels.
    sink.clear_launches();
    loops
        .inkling_f16_softcap_argmax(
            &mut sink,
            &InklingF16SoftcapArgmaxArgs {
                logits_f16: b0,
                logits_f32_out: Some(b1),
                out_token: b2,
                draft_vocab_map: None,
                argmax_vals: b3,
                argmax_idxs: b4,
                active_vocab: 65_536,
                argmax_vocab: 65_536,
                softcap: 30.0,
            },
        )
        .unwrap();
    assert_eq!(sink.launch_count(), 2);

    // DSpark 3-stage Markov RNN step + 2-stage rerank argmax.
    sink.clear_launches();
    loops
        .inkling_dspark_markov_step(
            &mut sink,
            &DsparkMarkovStepArgs {
                h_markov_w1: b0,
                rnn_w_sp: b1,
                rnn_bias: b2,
                c_h_i: b3,
                c_f: b4,
                hidden_out_w: b5,
                hidden_out_b: b6,
                prev_tok_dev: b7,
                state: b8,
                raw_rnn: b9,
                delta_h: b10,
                hidden: 2048,
                rank: DSPARK_MARKOV_RANK as i32,
            },
        )
        .unwrap();
    assert_eq!(sink.launch_count(), 3);
    assert_eq!(sink.launches()[2].group_count, GroupCount::d1(2048 / 4));

    sink.clear_launches();
    loops
        .inkling_dspark_markov_rerank_argmax(
            &mut sink,
            &DsparkMarkovRerankArgmaxArgs {
                lm_head_w: b0,
                lm_head_s: b1,
                delta_h: b2,
                cand_val: b3,
                cand_tok: b4,
                cand_scores: b5,
                out_tok: b6,
                hidden: 2048,
            },
        )
        .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert_eq!(
        sink.launches()[0].group_count,
        GroupCount::d1(DSPARK_CANDS as u32)
    );
}

#[test]
fn mxfp4_nvfp4_gqa64_and_dflash2_ops_coverage() {
    let catalog = KernelCatalog::mock_all();
    let mut sink = RecordingComputeSink::strict();

    let b0 = sink.alloc("b0", 65_536).unwrap();
    let b1 = sink.alloc("b1", 65_536).unwrap();
    let b2 = sink.alloc("b2", 65_536).unwrap();
    let b3 = sink.alloc("b3", 65_536).unwrap();
    let b4 = sink.alloc("b4", 65_536).unwrap();
    let b5 = sink.alloc("b5", 65_536).unwrap();
    let b6 = sink.alloc("b6", 65_536).unwrap();
    let b7 = sink.alloc("b7", 65_536).unwrap();
    let kv = alloc_paged_kv(&mut sink, "gqa64");

    // MXFP4 MoE + GptOss router.
    let mxfp4 = Mxfp4Kernels::new(&catalog);
    mxfp4
        .moe_mxfp4_gate_up_swiglu(
            &mut sink,
            &MoeM1GateUpParams {
                x: b0,
                experts_qw: b1,
                experts_sc: b2,
                experts_bias: b3,
                active_expert_ids: b4,
                out_mid: b5,
                inter: 1024,
                act_p0: 1.702,
                act_p1: 7.0,
                ..Default::default()
            },
            4,
            2048,
            None,
            &[],
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("moe_mxfp4_gate_up_swiglu_implILi4EE"));

    mxfp4
        .moe_mxfp4_down_accum(
            &mut sink,
            &MoeM1DownAccumParams {
                x_mid: b5,
                experts_qw: b1,
                experts_sc: b2,
                active_expert_ids: b4,
                active_expert_weights: b6,
                residual_add: b0,
                y: b7,
                num_active: 4,
                hidden: 2048,
                inter: 1024,
                ..Default::default()
            },
            None,
            &[],
        )
        .unwrap();
    mxfp4
        .gpt_oss_router_topk(
            &mut sink,
            &GptOssRouterArgs {
                x: b0,
                router_w: b1,
                router_bias: Some(b2),
                out_ids: b3,
                out_wts: b4,
                num_experts: 32,
                hidden: 2048,
                top_k: 4,
                m: 2,
            },
            None,
            &[],
        )
        .unwrap();

    // NVFP4 linear (M=1, M=4, M=16) + MoE gate-up + down.
    let nvfp4 = Nvfp4Kernels::new(&catalog);
    for (m, sub) in [
        (1, "launch_nvfp4_gemv_slm"),
        (4, "launch_nvfp4_dpas_verify_slmILi4E"),
        (16, "launch_nvfp4_dpas_prefillE"),
    ] {
        nvfp4
            .nvfp4_linear(
                &mut sink,
                b0,
                b1,
                b2,
                1.0,
                b3,
                m,
                2048,
                2048,
                None,
                None,
                &[],
            )
            .unwrap();
        assert!(sink.last_launch().unwrap().kernel_name.contains(sub));
    }
    nvfp4
        .moe_nvfp4_gate_up_swiglu(
            &mut sink,
            &MoeM1GateUpParams {
                x: b0,
                experts_qw: b1,
                experts_sc: b2,
                experts_global_scales: b3,
                active_expert_ids: b4,
                out_mid: b5,
                inter: 1024,
                ..Default::default()
            },
            (8, 2048),
            0,
            None,
            &[],
        )
        .unwrap();
    nvfp4
        .moe_nvfp4_down_accum(
            &mut sink,
            &MoeM1DownAccumParams {
                x_mid: b5,
                experts_qw: b1,
                experts_sc: b2,
                experts_global_scales: b3,
                active_expert_ids: b4,
                active_expert_weights: b6,
                y: b7,
                num_active: 8,
                hidden: 2048,
                inter: 1024,
                ..Default::default()
            },
            0,
            None,
            &[],
        )
        .unwrap();

    // GQA-64 sink decode split-KV window tiers + prefill + zero_pad_rows_f16.
    let gqa64 = Gqa64SinkKernels::new(&catalog);
    gqa64
        .qkv_bias_rope_kvwrite_64(
            &mut sink,
            &QkvBiasRopeKvwrite64Params {
                qkv: b0,
                qkv_bias: b1,
                rope_cos: b2,
                rope_sin: b3,
                q_out: b4,
                k_pages: kv.k_pages,
                k_scales: kv.k_scales,
                v_pages: kv.v_pages,
                v_scales: kv.v_scales,
                page_table: kv.page_table,
                pos_start: 0,
                n_heads: 32,
                n_kv: 8,
                swa_ring_cap: 128,
                ..Default::default()
            },
            2,
            None,
            &[],
        )
        .unwrap();
    for (pos, expected_sk) in [(16, 1), (100, 4), (300, 8), (1200, 16)] {
        gqa64
            .gqa64_sink_decode(
                &mut sink,
                &Gqa64SinkParams {
                    q_rot: b4,
                    k_pages: kv.k_pages,
                    k_scales: kv.k_scales,
                    v_pages: kv.v_pages,
                    v_scales: kv.v_scales,
                    page_table: kv.page_table,
                    sinks: b5,
                    out: b6,
                    m: 1,
                    pos_start: pos,
                    n_heads: 32,
                    n_kv: 8,
                    ..Default::default()
                },
                None,
                &[],
            )
            .unwrap();
        let rec = sink.last_launch().unwrap();
        assert_eq!(rec.group_size, GroupSize::new(expected_sk, 1, 1));
        assert!(rec
            .kernel_name
            .contains(&format!("gqa64_sink_decode_implILi{expected_sk}EE")));
    }
    gqa64
        .gqa64_sink_prefill(
            &mut sink,
            &Gqa64SinkParams {
                q_rot: b4,
                k_pages: kv.k_pages,
                k_scales: kv.k_scales,
                v_pages: kv.v_pages,
                v_scales: kv.v_scales,
                page_table: kv.page_table,
                out: b6,
                m: 128,
                pos_start: 0,
                n_heads: 32,
                n_kv: 8,
                swa_window: 128,
                swa_ring_cap: 128,
                ..Default::default()
            },
            None,
            &[],
        )
        .unwrap();
    gqa64
        .zero_pad_rows_f16(&mut sink, b0, b1, 4, 256, 512, None, &[])
        .unwrap();

    // DFlash2 fused vs split rmsnorm+conv prep.
    let df2 = Dflash2Kernels::new(&catalog);
    df2.dflash2_kv_append(
        &mut sink,
        &Dflash2KvAppendArgs {
            kv_in: b0,
            k_norm: None,
            rope_lo: None,
            rope_hi: None,
            k_ctx: b1,
            v_ctx: b2,
            m: 4,
            pos_start: 0,
            n_kv_heads: 8,
            kv_ring_cap: 128,
            rms_eps: 1e-6,
        },
    )
    .unwrap();

    sink.clear_launches();
    let mut prep_args = Dflash2FusedRmsnormConvPrepParams {
        residual_f32: b0,
        norm_w: b1,
        conv_base: b2,
        conv_proj_w: b3,
        conv_proj_s: b4,
        out_delta_kernels: b5,
        out_conv_f16: b6,
        hidden: 2048,
        eps: 1e-6,
        ..Default::default()
    };
    df2.dflash2_fused_rmsnorm_conv_prep(&mut sink, &prep_args, 4)
        .unwrap();
    assert_eq!(sink.launch_count(), 1);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("dflash2_fused_rmsnorm_conv_prep_implILi4EE"));

    // Distinct out_norm_f16 != out_conv_f16 splits into 2 kernels (rmsnorm + conv_proj_prep).
    sink.clear_launches();
    prep_args.out_norm_f16 = b7;
    df2.dflash2_fused_rmsnorm_conv_prep(&mut sink, &prep_args, 4)
        .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("dflash2_rmsnorm_f32_to_f16_fast"));
    assert!(sink.launches()[1]
        .kernel_name
        .contains("dflash2_fused_conv_proj_prep_implILi4EE"));
}
