//! Safety, schema, arena-lifetime, POD-pointer, and negative ABI boundary tests.

use super::{assert_all_rejected, assert_rejects_with_substr, payload_arg, Fixture};
use xedeek_gpu::{
    AttnGateType, AttnKernels, ComputeSink, DeviceArena, Dflash2FusedConvProjPrepArgs,
    Dflash2Kernels, Dflash2RmsnormF32ToF16Params, Dflash2SelectorGatesArgs, Dhc4NormDownSiluParams,
    DhcUpGatedMixArgs, DhcWeightFormat, F16Epilogue, F16LinearArgs, FusedQknormRopeKvwriteParams,
    GdnConv1dArgs, GdnKernels, GdnRecurrentBatchedParams, GdnRestoreReplay36lParams,
    GpuArgmaxTop1ProbParams, Gqa256Params, GqaSparseDecode256Params, GqaUsmSparseDecode256Params,
    HotKernel, InklingSconvResBatchedArgs, Kernel, KernelCatalog, KernelUnit, KvQuantMode, L0Error,
    L0Result, LaunchArgs, LoopKernels, MiscKernels, MlaFlashPrefillParams, MlaKernels,
    MlaRopeKvWriteParams, MlaRouterNoAuxTcParams, MoeDownReduceArgs, MoeDownReduceHcInjectParams,
    MoeGroupedDownStage1Params, MoeKernels, MoeM1DownAccumParams, MoeRouter512Stage2Params,
    MoeRouterStage1SharedGuParams, MoeW4a16DownMbHcInjectParams, Mxfp4Kernels, NemoChonkKernels,
    Nvfp4Kernels, QknormPropeKvwriteWithIdxParams, RecordingComputeSink, SwaAttnVerifyParams,
    SyntheticDeviceRegion, TypedQ8LinearArgs, TypedResidual, TypedW4a16LinearArgs,
    W4a16G32AsymKernels, W4a16HcInjectArgs, W4a16Kernels, W4a16LinearSplitArgs, ZeArgKind,
    ZeArgSchema, ZeExecutionEnv, ZeInfo, ZeKernelInfo, ZebinBlob, ZebinBundle, ZebinPack,
    ZebinPackEntry, DEFAULT_DEVICE_ARCH, INKLING_HIDDEN,
};

fn assert_all_mock_units(catalog: &KernelCatalog) {
    for unit in KernelUnit::ALL {
        assert!(catalog.has_unit(unit), "missing mock unit {unit:?}");
        catalog.ensure_unit(unit).unwrap();
    }
}

#[test]
fn mock_catalog_loads_all_units_and_passes_indirect_moe_check() {
    let catalog = KernelCatalog::mock_all();
    assert!(catalog.is_offline());
    assert_all_mock_units(&catalog);
    catalog.require_indirect_moe().unwrap();
    assert!(catalog.total_kernel_count() > 300);

    let k = catalog
        .hot_kernel(HotKernel::W4a16GemvSlm { sk_idx: 0 })
        .unwrap();
    assert!(k.is_synthetic() && !k.has_arg_schema());
}

#[test]
fn offline_zebin_pack_enforces_esimd_dedup_and_strict_schema() {
    let sycl = ZeKernelInfo {
        name: "launch_rmsnormERN_test".into(),
        execution_env: ZeExecutionEnv {
            simd_size: 16,
            ..Default::default()
        },
        payload_arguments: vec![payload_arg("arg_byvalue", Some(0), 4, None)],
        ..Default::default()
    };
    let esimd = ZeKernelInfo {
        name: "launch_rmsnormERN_test".into(),
        execution_env: ZeExecutionEnv {
            simd_size: 1,
            slm_size: 256,
            ..Default::default()
        },
        payload_arguments: vec![
            payload_arg("arg_bypointer", Some(0), 8, Some("global")),
            payload_arg("arg_byvalue", Some(1), 4, None),
            payload_arg("arg_bypointer", Some(2), 8, Some("global")),
            payload_arg("arg_byvalue", Some(3), 4, None),
            payload_arg("arg_byvalue", Some(4), 4, None),
            payload_arg("arg_bypointer", Some(5), 8, Some("global")),
        ],
        ..Default::default()
    };
    let pack = ZebinPack::new(
        DEFAULT_DEVICE_ARCH,
        vec![ZebinPackEntry {
            unit: KernelUnit::NormsRope,
            bundle: ZebinBundle {
                blobs: vec![ZebinBlob {
                    bytes: b"\x7fELF\x02\x01\x01\x00mock".to_vec(),
                    ze_info: ZeInfo {
                        version: "1.74".into(),
                        kernels: vec![sycl, esimd],
                    },
                }],
            },
        }],
    )
    .unwrap();

    let catalog = KernelCatalog::from_zebin_pack_offline(&pack).unwrap();
    assert!(catalog.is_offline() && catalog.has_unit(KernelUnit::NormsRope));
    assert!(!catalog.has_unit(KernelUnit::W4a16Gemv));
    let k = catalog.hot_kernel(HotKernel::RmsnormGeneric).unwrap();
    assert_eq!(
        (k.execution_env().simd_size, k.execution_env().slm_size),
        (1, 256)
    );
    assert!(k.has_arg_schema());

    let mut sink = RecordingComputeSink::strict().with_require_schema(true);
    let (x, w, mut out) = (
        sink.alloc_region("x", 16_384).unwrap(),
        sink.alloc_region("w", 16_384).unwrap(),
        sink.alloc_region("out", 16_384).unwrap(),
    );
    MiscKernels::new(&catalog)
        .rmsnorm(
            &mut sink,
            x.as_typed_ref::<u16>().unwrap(),
            w.as_typed_ref::<f32>().unwrap(),
            out.as_typed_mut::<u16>().unwrap(),
            2,
            3000,
            1e-6,
            None,
            &[],
        )
        .unwrap();
    let recorded = sink.launch_count();
    assert!(recorded > 0);

    let bad_args = LaunchArgs::new()
        .buf_ref(x.as_typed_ref::<u16>().unwrap())
        .scalar_i32(3000);
    let untyped = Kernel::synthetic_esimd("untyped_k");
    reject_all!(sink, recorded;
        "wrong arg count" => sink.exec_1d(k, 32, 1, &bad_args),
        "untyped kernel" => sink.exec_1d(&untyped, 1, 1, &LaunchArgs::new()),
    );
}

fn check_bounds_alignment_and_grid_rejections() -> usize {
    let schema = vec![
        ZeArgSchema {
            arg_index: 0,
            kind: ZeArgKind::ByValue { byte_size: 8 },
        },
        ZeArgSchema {
            arg_index: 1,
            kind: ZeArgKind::DevicePtr { byte_size: 8 },
        },
        ZeArgSchema {
            arg_index: 2,
            kind: ZeArgKind::DevicePtr { byte_size: 8 },
        },
        ZeArgSchema {
            arg_index: 3,
            kind: ZeArgKind::DevicePtr { byte_size: 8 },
        },
    ];
    let catalog = KernelCatalog::from_mock_units([(
        KernelUnit::NormsRope,
        vec![Kernel::synthetic_with_schema(
            "_ZTS_mock_launch_residual_add_f16_nd_itemILi1EEEE_",
            ZeExecutionEnv {
                simd_size: 1,
                ..Default::default()
            },
            schema,
        )
        .unwrap()],
    )]);
    let misc = MiscKernels::new(&catalog);
    let mut sink = RecordingComputeSink::strict()
        .with_min_ptr_alignment(16)
        .unwrap();
    sink.register_aligned_range("a", 0x10_0000, 4096, 64)
        .unwrap();
    sink.register_aligned_range("b", 0x20_0000, 4096, 32)
        .unwrap();
    sink.register_range("out", 0x30_0000, 4096).unwrap();
    sink.require_non_null_args("residual_add", [1, 2, 3]);
    assert!(matches!(
        sink.register_range("ov", 0x10_0800, 64),
        Err(L0Error::InvalidArgument(_))
    ));

    let reg = |addr| SyntheticDeviceRegion::new(addr, 512).unwrap();
    let (a_ok, b_ok, mut out_ok) = (reg(0x10_0040), reg(0x20_0020), reg(0x30_0010));
    misc.residual_add_f16(
        &mut sink,
        a_ok.as_typed_ref::<u16>().unwrap(),
        b_ok.as_typed_ref::<u16>().unwrap(),
        out_ok.as_typed_mut::<u16>().unwrap(),
        1,
        256,
        None,
        &[],
    )
    .unwrap();
    let before = sink.launch_count();
    assert!(before > 0);

    let (a_base, b_base, mut out_base) = (reg(0x10_0000), reg(0x20_0000), reg(0x30_0000));
    for (label, a_addr, out_addr) in [
        ("oob end", 0x10_1000, 0x30_0000),
        ("oob pre", 0x0f_fff0, 0x30_0000),
        ("64B align", 0x10_0020, 0x30_0000),
        ("16B align", 0x10_0000, 0x30_0008),
    ] {
        let (ra, mut ro) = (reg(a_addr), reg(out_addr));
        let res = misc.residual_add_f16(
            &mut sink,
            ra.as_typed_ref::<u16>().unwrap(),
            b_base.as_typed_ref::<u16>().unwrap(),
            ro.as_typed_mut::<u16>().unwrap(),
            1,
            256,
            None,
            &[],
        );
        assert_all_rejected(&sink, before, &[(label, res)]);
    }

    let k = catalog.hot_kernel(HotKernel::ResidualAddF16).unwrap();
    let null_args = LaunchArgs::new()
        .scalar_u64(2)
        .null_ptr()
        .buf_ref(b_base.as_typed_ref::<u16>().unwrap())
        .buf_mut(out_base.as_typed_mut::<u16>().unwrap());
    let valid_args = LaunchArgs::new()
        .scalar_u64(2)
        .buf_ref(a_base.as_typed_ref::<u16>().unwrap())
        .buf_ref(b_base.as_typed_ref::<u16>().unwrap())
        .buf_mut(out_base.as_typed_mut::<u16>().unwrap());
    let slm_k = Kernel::synthetic_esimd("slm_test");
    reject_all!(sink, before;
        "non-null" => sink.exec_1d(k, 8, 1, &null_args),
        "zero gs" => sink.exec_1d(k, 0, 1, &valid_args),
        "zero gc" => sink.exec_1d(k, 8, 0, &valid_args),
        "zero slm" => sink.exec_1d(&slm_k, 16, 1, &LaunchArgs::new().local_mem(0)),
    );
    before
}

#[test]
fn strict_sink_rejects_oob_misalignment_null_and_zero_grid() {
    assert!(check_bounds_alignment_and_grid_rejections() > 0);
}

#[test]
fn typed_buf_bounds_and_wrong_or_stale_arena_handles_rejected() {
    let cat = KernelCatalog::mock_all();
    let mut sink = RecordingComputeSink::strict();
    let (rx, rw, rsc, rsm) = (
        sink.alloc_region("x", 1024).unwrap(),
        sink.alloc_region("w", 1024).unwrap(),
        sink.alloc_region("sc", 1024).unwrap(),
        sink.alloc_region("small", 32).unwrap(),
    );
    let mut rout = sink.alloc_region("out", 1024).unwrap();
    let logits = sink.alloc_aligned("logits", 4096, 64).unwrap();
    let unaligned = SyntheticDeviceRegion::new(logits + 32, 4096).unwrap();
    let mut rtok = sink.alloc_region("tok", 16).unwrap();

    let (misc, w4) = (MiscKernels::new(&cat), W4a16Kernels::new(&cat));
    reject_all!(sink, 0;
        "undersized rmsnorm" => misc.rmsnorm(&mut sink, rsm.as_typed_ref::<u16>().unwrap(), rw.as_typed_ref::<f32>().unwrap(), rout.as_typed_mut::<u16>().unwrap(), 2, 256, 1e-6, None, &[]),
        "undersized w4a16" => w4.w4a16_linear(&mut sink, args!(TypedW4a16LinearArgs; x => rx.as_typed_ref::<u16>().unwrap(), qweight => rsm.as_typed_ref::<u32>().unwrap(), scales => rsc.as_typed_ref::<u16>().unwrap(), y => rout.as_typed_mut::<u16>().unwrap(), m => 2, n => 256, k => 256, residual => TypedResidual::None), None, &[]),
        "misaligned argmax" => misc.gpu_argmax_f16_single(&mut sink, unaligned.as_typed_ref::<u16>().unwrap(), rtok.as_typed_mut::<i32>().unwrap(), None, 1, 1024, None, &[]),
    );

    let mut arena_a = DeviceArena::with_max_slab_bytes(1024).unwrap();
    let mut arena_b = DeviceArena::with_max_slab_bytes(1024).unwrap();
    let slice_a = arena_a.reserve_typed::<f32>(32).unwrap();
    let slice_b = arena_b.reserve_typed::<f32>(32).unwrap();
    arena_a.materialize_synthetic(0x5000_0000).unwrap();
    arena_b.materialize_synthetic(0x5000_0000).unwrap();
    assert!(matches!(
        arena_a.resolve_ref(slice_b),
        Err(L0Error::InvalidArgument(_))
    ));
    assert!(matches!(
        arena_b.resolve_mut(slice_a),
        Err(L0Error::InvalidArgument(_))
    ));

    let id_before = arena_a.arena_id();
    arena_a.reset().unwrap();
    assert!(arena_a.arena_id() > id_before);
    let fresh = arena_a.reserve_typed::<f32>(32).unwrap();
    arena_a.materialize_synthetic(0x5000_0000).unwrap();
    assert!(matches!(
        arena_a.resolve_ref(slice_a),
        Err(L0Error::InvalidArgument(_))
    ));
    assert_eq!(arena_a.resolve_ref(fresh).unwrap().len(), 32);
}

#[test]
fn embedded_pod_device_pointers_reject_corrupt_addresses() {
    const BAD: u64 = 0xDEAD_BEEF_1000;
    let cat = KernelCatalog::mock_all();
    let mut fx = Fixture::new(false);
    let (attn, moe, w4) = (
        AttnKernels::new(&cat),
        MoeKernels::new(&cat),
        W4a16Kernels::new(&cat),
    );
    let (a, b, kv) = (fx.b[0], fx.b[1], fx.kv);

    let fused = pod!(FusedQknormRopeKvwriteParams; qkv => a, q_norm => a, k_norm => a, rope_cos => a, rope_sin => a, q_out => b, page_table => kv.page_table, k_pages => BAD, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, pos_start_imm => 4, n_heads => 8, n_kv_heads => 2, eps => 1e-6);
    assert_rejects_with_substr(
        "fused k_pages",
        attn.fused_qknorm_rope_kvwrite(&mut fx.sink, &fused, 1, KvQuantMode::Q8_0),
        "k_pages",
    );

    let prope = pod!(FusedQknormRopeKvwriteParams; qkv => a, rope_cos => a, rope_sin => a, q_out => BAD, k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, n_heads => 8, n_kv_heads => 2);
    assert_rejects_with_substr(
        "prope q_out",
        attn.qknorm_prope_kvwrite(&mut fx.sink, &prope, 1, KvQuantMode::Q4_0, None, &[]),
        "q_out",
    );
    assert!(fx.sink.is_empty());

    let router = pod!(MoeRouter512Stage2Params; x => a, logits_scratch => a, out_ids => BAD, out_wts => b, num_experts => 128, hidden => 256, top_k => 4, moe_min_k => 4, route_scale => 1.0);
    assert_rejects_with_substr(
        "router out_ids",
        moe.moe_router_512_topk_with_hot_pack(&mut fx.sink, a, None, &router, 1, None),
        "out_ids",
    );

    let before = fx.sink.launch_count();
    let split = args!(W4a16LinearSplitArgs; x => a, qweight => a, scales => a, y0 => BAD, n0 => 128, y1 => b, n1 => 128, y2 => 0, n2 => 0, m => 32, k => 256);
    assert_rejects_with_substr(
        "PlanarSplit3 y0_addr",
        w4.w4a16_linear_split(&mut fx.sink, &split, None, &[]),
        "y0_addr",
    );
    assert_eq!(fx.sink.launch_count(), before);
}

fn check_null_and_unpaired_pointers(cat: &KernelCatalog, fx: &mut Fixture) {
    let (attn, moe, mla, misc) = (
        AttnKernels::new(cat),
        MoeKernels::new(cat),
        MlaKernels::new(cat),
        MiscKernels::new(cat),
    );
    let (a, b, kv) = (fx.b[0], fx.b[1], fx.kv);

    let fused = pod!(FusedQknormRopeKvwriteParams; qkv => a, rope_cos => a, rope_sin => a, q_out => b, page_table => kv.page_table, k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, n_heads => 8, n_kv_heads => 2);
    let prope = pod!(FusedQknormRopeKvwriteParams; qkv => a, q_norm => a, k_norm => 0, rope_cos => a, rope_sin => a, q_out => b, k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, n_heads => 8, n_kv_heads => 2);
    let prope_idx = pod!(QknormPropeKvwriteWithIdxParams; qkv => a, rope_cos => a, rope_sin => a, q_out => b, k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, idx_qk_f16 => 0, n_heads => 8, n_kv_heads => 2, m => 1, idx_compress => 4);
    let r_s2 = pod!(MoeRouter512Stage2Params; x => a, logits_scratch => a, out_ids => b, out_wts => b, num_experts => 64, hidden => 256, top_k => 4, moe_min_k => 4, route_scale => 1.0);
    let bad_sh = pod!(MoeRouterStage1SharedGuParams; shared_gu_qw => a, shared_gu_sc => a, shared_mid => 0, sh_inter => 128);
    let r_meta = pod!(MoeRouter512Stage2Params; x => a, logits_scratch => a, out_ids => b, out_wts => b, slot_table_layer => a, out_batch_meta => 0, num_experts => 64, hidden => 256, top_k => 4, moe_min_k => 4);
    let r_pf = pod!(MoeRouter512Stage2Params; x => a, logits_scratch => a, out_ids => b, out_wts => 0, m => 16, num_experts => 64, hidden => 256, top_k => 4, moe_min_k => 4);
    let mla_p = pod!(MlaRopeKvWriteParams; kv_a => a, kv_a_norm_w => a, q_b => b, rope_cos => a, rope_sin => a, c_kv_i8 => 0, c_kv_sc => b, k_pe_f16 => b, n_heads => 8, d_nope => 128);
    let hc_red = pod!(MoeDownReduceHcInjectParams; pair_out_half => a, tok_hot_cnt => a, tok_hot_pair_ids => a, x_hc => b, mlp_post => a, shared_out => b, sh_post => 0, m => 2, top_k => 8, hidden => 2048, mlp_post_stride => 4, sh_post_stride => 4);

    reject_all!(fx.sink, 0;
        "fused null k" => attn.fused_qknorm_rope_kvwrite(&mut fx.sink, &pod!(with fused; k_pages => 0), 1, KvQuantMode::Q8_0),
        "fused norms" => attn.fused_qknorm_rope_kvwrite(&mut fx.sink, &pod!(with fused; q_norm => a, k_norm => 0), 1, KvQuantMode::K8V4),
        "fused pos<0" => attn.fused_qknorm_rope_kvwrite(&mut fx.sink, &pod!(with fused; pos_start_imm => -1), 1, KvQuantMode::Q4_0),
        "prope norms" => attn.qknorm_prope_kvwrite(&mut fx.sink, &prope, 1, KvQuantMode::K8V4, None, &[]),
        "prope_idx null" => attn.qknorm_prope_kvwrite_with_idx(&mut fx.sink, &prope_idx, KvQuantMode::Q4_0, None, &[]),
        "router null w" => moe.moe_router_512_topk_with_hot_pack(&mut fx.sink, 0, None, &r_s2, 1, None),
        "router hot" => moe.moe_router_512_topk_with_hot_pack(&mut fx.sink, a, None, &pod!(with r_s2; slot_table_layer => a, out_hot_slots => 0, out_hot_wts => b), 1, None),
        "router sh_gu" => moe.moe_router_512_topk_with_hot_pack(&mut fx.sink, a, None, &r_s2, 1, Some(&bad_sh)),
        "router_mb" => moe.moe_router_512_topk_mb_with_batch_meta(&mut fx.sink, a, None, &r_meta, 2, None),
        "router_pf" => moe.moe_router_512_topk_prefill(&mut fx.sink, a, None, &r_pf),
        "mla null c_kv" => mla.rope_kv_write(&mut fx.sink, &mla_p, 1, None, &[]),
        "hc_dual b" => misc.hc_dual_block_inject_with_residual(&mut fx.sink, a, a, a, Some(b), None, b, 2048, 1, None),
        "moe_hc sh" => moe.moe_w4a16_down_reduce_stage2_hc_inject(&mut fx.sink, &hc_red, None, &[]),
    );
}

#[test]
fn high_risk_ops_reject_null_required_and_unpaired_pointers() {
    let cat = KernelCatalog::mock_all();
    let mut fx = Fixture::new(false);
    check_null_and_unpaired_pointers(&cat, &mut fx);
    assert!(fx.sink.is_empty());
}

fn check_dense_and_moe_invalid_dims(cat: &KernelCatalog, fx: &mut Fixture) {
    let (w4, g32, moe, mx, nv) = (
        W4a16Kernels::new(cat),
        W4a16G32AsymKernels::new(cat),
        MoeKernels::new(cat),
        Mxfp4Kernels::new(cat),
        Nvfp4Kernels::new(cat),
    );
    let (rx, rqw, rsc, mut ry) = (fx.region(0), fx.region(1), fx.region(2), fx.region(3));
    let (a, b, g) = (fx.b[0], fx.b[1], fx.grp);
    for (m, n, k) in [(0, 1024, 2048), (1, 1000, 2048), (1, 1024, 2000)] {
        let res = w4.w4a16_linear(&mut fx.sink, args!(TypedW4a16LinearArgs; x => rx.as_typed_ref::<u16>().unwrap(), qweight => rqw.as_typed_ref::<u32>().unwrap(), scales => rsc.as_typed_ref::<u16>().unwrap(), y => ry.as_typed_mut::<u16>().unwrap(), m => m, n => n, k => k, residual => TypedResidual::None), None, &[]);
        assert_all_rejected(&fx.sink, 0, &[("w4a16 bad dims", res)]);
    }
    let dn = pod!(MoeM1DownAccumParams; x_mid => a, experts_qw => a, experts_sc => a, active_expert_ids => a, active_expert_weights => a, y => b, num_active => 8, hidden => 2048, inter => 1024);
    let s1 = pod!(MoeGroupedDownStage1Params; x_mid => a, experts_qw => a, experts_sc => a, group_slots => g[0], group_tok_cnt => g[1], group_pair_ids => g[3], group_tok_wts => g[4], pair_out_half => b, num_groups => 4, hidden => 2048, inter => 1024);
    let bad_s2 = args!(MoeDownReduceArgs; pair_out_half => b, tok_hot_cnt => a, tok_hot_pair_ids => a, y => b, m => 0, top_k => 0, hidden => 2048, residual_add => None);
    let mb = pod!(MoeW4a16DownMbHcInjectParams; x_mid => a, experts_qw => a, experts_sc => a, group_slots => g[0], group_tok_cnt => g[1], tok_hot_cnt => a, group_pair_ids => g[3], group_tok_wts => g[4], x_hc => b, mlp_post => a, num_groups => 4, inter => 1024, hidden => 2048);

    reject_all!(fx.sink, 0;
        "w4 hc m=5" => w4.w4a16_linear_hc_inject(&mut fx.sink, &args!(W4a16HcInjectArgs; x => a, qweight => a, scales => a, x_hc => b, hc_post => a, hc_post_stride => 4, m => 5, n => 2048, k => 2048), None, &[]),
        "w4 fused k" => w4.fused_w4a16_gate_up_silu(&mut fx.sink, a, a, a, b, 1, 512, 64),
        "f16 k=32" => w4.f16_linear(&mut fx.sink, &args!(F16LinearArgs; x => a, weight => a, out => b, m => 1, n => 256, k => 32, epilogue => F16Epilogue::Logits), None, &[]),
        "q8 in=64" => w4.q8_g128_linear_f16(&mut fx.sink, args!(TypedQ8LinearArgs; x => rx.as_typed_ref::<u16>().unwrap(), qweight => rqw.as_typed_ref::<u32>().unwrap(), scales => rsc.as_typed_ref::<u16>().unwrap(), out => ry.as_typed_mut::<u16>().unwrap(), m => 1, out_features => 2048, in_features => 64, bias => None, residual => TypedResidual::None), None, &[]),
        "g32 k=48" => g32.w4a16_g32_asym_linear(&mut fx.sink, a, a, a, b, 1, 1024, 48, None, None, &[]),
        "g32 gu" => g32.w4a16_g32_asym_fused_gate_up_silu(&mut fx.sink, a, a, a, b, 1, 15, 2048, None, &[]),
        "moe w4 sk" => moe.moe_w4a16_down_accum(&mut fx.sink, &dn, 3, None, &[]),
        "moe w3 k" => moe.moe_w3a16_down_accum(&mut fx.sink, &pod!(with dn; inter => 32), 0),
        "moe mb m=1" => moe.moe_w4a16_down_mb_hc_inject(&mut fx.sink, &mb, 1, 1, None, &[]),
        "moe meta" => moe.moe_build_batch_hot_meta_dev(&mut fx.sink, a, a, None, a, b, 9, 8, None, &[]),
        "moe g32 sk" => moe.moe_w4a16_g32_asym_down_accum(&mut fx.sink, &dn, 3, None, &[]),
        "mxfp4 grp" => mx.moe_mxfp4_down_grouped_accum(&mut fx.sink, &s1, &bad_s2, None, &[]),
        "nvfp4 grp" => nv.moe_nvfp4_down_grouped_accum(&mut fx.sink, &s1, &bad_s2, None, &[]),
    );
}

fn check_attn_seq_invalid_dims(cat: &KernelCatalog, fx: &mut Fixture) {
    let (attn, gdn, mla, nc, misc, loops, df2) = (
        AttnKernels::new(cat),
        GdnKernels::new(cat),
        MlaKernels::new(cat),
        NemoChonkKernels::new(cat),
        MiscKernels::new(cat),
        LoopKernels::new(cat),
        Dflash2Kernels::new(cat),
    );
    let (a, b, kv, kvh) = (fx.b[0], fx.b[1], fx.kv, fx.kv_host);

    let gqa = pod!(Gqa256Params; q_rot => a, k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, out => b, m => 1, n_heads => 10, n_kv_heads => 4);
    let sp = pod!(GqaSparseDecode256Params; q_rot => a, k_pages => kv.k_pages, k_scales => kv.k_scales, v_pages => kv.v_pages, v_scales => kv.v_scales, page_table => kv.page_table, row_slots => a, row_counts => a, out => b, m => 1, n_heads => 16, n_kv_heads => 2, row_slot_stride => 0);
    let usm = pod!(GqaUsmSparseDecode256Params; q_rot => a, k_pages_v => kv.k_pages, k_scales_v => kv.k_scales, v_pages_v => kv.v_pages, v_scales_v => kv.v_scales, page_table_v => kv.page_table, k_pages_h => kvh.k_pages, k_scales_h => kvh.k_scales, v_pages_h => kvh.v_pages, v_scales_h => kvh.v_scales, page_table_h => kvh.page_table, row_slots => a, row_counts => a, out => b, m => 1, n_heads => 16, n_kv_heads => 2, row_slot_stride => 64, vram_cap_tokens => -1);
    let gdn_rec = pod!(GdnRecurrentBatchedParams; qkv_conv => a, a => a, b => b, a_log => a, dt_bias => a, norm_w => a, rec_src => a, rec_dst => b, out => b, m => 9, num_v_heads => 32);
    let gdn_rep = pod!(GdnRestoreReplay36lParams; conv_snap => a, rec_snap => a, conv_base => a, rec_base => b, replay_qkv => a, replay_a => a, replay_b => a, d_layer_weights => a, n_valid => 9, replay_max_m => 4, num_v_heads => 32);
    let gdn_pf = pod!(GdnRecurrentBatchedParams; qkv_conv => a, a => a, b => b, a_log => a, dt_bias => a, norm_w => a, rec_src => b, rec_dst => b, out => b, m => 0, num_v_heads => 8);
    let mla_fp = pod!(MlaFlashPrefillParams; q_b => a, kv_b => a, k_pe_f16 => a, state_o => b, state_m => b, state_l => b, out => b, m => 16, n_heads => 16, d_nope => 128, slab_len => 32);
    let mla_r = pod!(MlaRouterNoAuxTcParams; x => a, gate_w => a, e_bias => a, out_ids => b, out_wts => b, m => 2, hidden => 2048, num_experts => 64, top_k => 4, n_group => 6, topk_group => 2);
    let dhc_nd = pod!(Dhc4NormDownSiluParams; x_hc => a, hc_norm_w => a, down_w => a, down_s => a, out_normed => b, out_mid_pad => b, hidden => 2560, lowrank => 128, up_k_pad => 64);
    let swa_v = pod!(SwaAttnVerifyParams; q_in => a, r_in => a, gate_in => a, k_cache => a, v_cache => a, sinks => a, out => b, num_heads => 16);
    let df_rms =
        pod!(Dflash2RmsnormF32ToF16Params; x_f32 => a, weight => a, out_f16 => b, hidden => 32);
    let top1_ok = pod!(GpuArgmaxTop1ProbParams; logits => a, scratch_vals => a, scratch_idxs => a, scratch_sums => a, out_results => b, m => 1, vocab => 262_144);
    let top1_m0 = pod!(with top1_ok; m => 0);
    let top1_m17 = pod!(with top1_ok; m => 17);
    let top1_v0 = pod!(with top1_ok; vocab => 0);
    let top1_unaligned_row = pod!(with top1_ok; m => 2, vocab => 25);
    let top1_bad_align = pod!(with top1_ok; out_results => b + 4);
    let top1_null_sums = pod!(with top1_ok; scratch_sums => 0);

    reject_all!(fx.sink, 0;
        "gqa ratio" => attn.gqa_decode_256(&mut fx.sink, &gqa, AttnGateType::None, KvQuantMode::Q4_0, None, &[]),
        "sparse str" => attn.gqa_sparse_decode_256(&mut fx.sink, &sp, AttnGateType::None, KvQuantMode::K8V4, None, &[]),
        "usm cap" => attn.gqa_usm_sparse_decode_256(&mut fx.sink, &usm, AttnGateType::None, KvQuantMode::Q8_0, None, &[]),
        "gdn conv" => gdn.gdn_conv1d_silu(&mut fx.sink, &args!(GdnConv1dArgs; qkv_in => a, conv_w => a, conv_bias => None, conv_state => a, qkv_out => b, m => 1, channels => 96, ring_pos_imm => 0, ring_pos_dev => None), None, &[]),
        "gdn rec" => gdn.gdn_recurrent_step(&mut fx.sink, &gdn_rec, 16, AttnGateType::None, None, &[]),
        "gdn rep" => gdn.gdn_restore_and_replay_36l(&mut fx.sink, &gdn_rep, 36, 16, None, &[]),
        "gdn pf" => gdn.gdn_chunked_prefill(&mut fx.sink, &gdn_pf, 4, AttnGateType::None),
        "gdn ab" => gdn.gdn_ab_proj_f16(&mut fx.sink, a, a, a, b, b, 8, 30, 1),
        "mla slab" => mla.unabsorbed_flash_prefill_slab(&mut fx.sink, &mla_fp, 256, None, &[]),
        "mla grp" => mla.router_noaux_tc(&mut fx.sink, &mla_r, None, &[]),
        "nc relu" => misc.clamped_relu2_inplace(&mut fx.sink, a, 100, 16.0, None, &[]),
        "nc topk" => nc.dsa_radix_topk(&mut fx.sink, a, b, 2, 62, 60, 32, None, &[]),
        "nc split" => nc.dsa_mqa256_split_reduce(&mut fx.sink, a, a, b, 2, 8, 1, None, &[]),
        "dhc nd" => misc.dhc4_fused_norm_down_silu(&mut fx.sink, DhcWeightFormat::Q8_0, &dhc_nd, 2, None, &[]),
        "dhc up" => misc.dhc4_fused_up_gated_mix(&mut fx.sink, &args!(DhcUpGatedMixArgs; format => DhcWeightFormat::Q8_0, mid_pad => a, hc_normed => a, up_w => a, up_s => a, out_mixed => b, hidden => 2560, up_k_pad => 64, m => 2), None, &[]),
        "argmax2" => misc.gpu_argmax_f32_2stage(&mut fx.sink, a, b, None, a, a, 2, 1024, None, &[]),
        "top1 m0" => misc.gpu_argmax_top1_prob_f32(&mut fx.sink, &top1_m0, None, &[]),
        "top1 m17" => misc.gpu_argmax_top1_prob_f32(&mut fx.sink, &top1_m17, None, &[]),
        "top1 v0" => misc.gpu_argmax_top1_prob_f32(&mut fx.sink, &top1_v0, None, &[]),
        "top1 row" => misc.gpu_argmax_top1_prob_f32(&mut fx.sink, &top1_unaligned_row, None, &[]),
        "top1 align" => misc.gpu_argmax_top1_prob_f32(&mut fx.sink, &top1_bad_align, None, &[]),
        "top1 null" => misc.gpu_argmax_top1_prob_f32(&mut fx.sink, &top1_null_sums, None, &[]),
        "topk64" => misc.gpu_topk64_logits_f16(&mut fx.sink, a, b, b, 17, 32_768, None, None, &[]),
        "topk64 null mask" => misc.gpu_topk64_logits_f16(&mut fx.sink, a, b, b, 1, 32_768, Some((0, 1024)), None, &[]),
        "topk64 align mask" => misc.gpu_topk64_logits_f32(&mut fx.sink, a, b, b, 1, 32_768, Some((a + 2, 1024)), None, &[]),
        "topk64 short mask" => misc.gpu_topk64_logits_f32(&mut fx.sink, a, b, b, 1, 32_768, Some((a, 1023)), None, &[]),
        "swa ver" => loops.swa_attn_verify(&mut fx.sink, &swa_v, (0, 4), 8, None, &[]),
        "sconv" => loops.inkling_sconv_res_batched(&mut fx.sink, &args!(InklingSconvResBatchedArgs; cur_in => a, w_static => a, ring => a, res_in => None, out => b, hidden => INKLING_HIDDEN, batch_m => 0, pos_imm => 0, pos_dev => None)),
        "df2 rms" => df2.dflash2_rmsnorm_f32_to_f16(&mut fx.sink, &df_rms, 4),
        "df2 conv" => df2.dflash2_fused_conv_proj_prep(&mut fx.sink, &args!(Dflash2FusedConvProjPrepArgs; norm_x => a, conv_base => a, conv_proj_w => a, conv_proj_s => a, out_delta_kernels => b, out_conv_f16 => b, block_size => 9, hidden => 2048)),
        "df2 gate" => df2.dflash2_selector_gates(&mut fx.sink, &args!(Dflash2SelectorGatesArgs; final_hidden => a, h_proj => a, out_gates => b, steps => 17, rank => 64, hidden => 2048)),
    );
}

#[test]
fn invalid_and_zero_dimensions_rejected_across_op_families() {
    let cat = KernelCatalog::mock_all();
    let mut fx = Fixture::new(false);
    check_dense_and_moe_invalid_dims(&cat, &mut fx);
    check_attn_seq_invalid_dims(&cat, &mut fx);
    assert!(fx.sink.is_empty());
}
