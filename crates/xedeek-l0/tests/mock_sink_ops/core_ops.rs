use super::*;
use xedeek_l0::{TypedQ8LinearArgs, TypedResidual, TypedW4a16LinearArgs};

#[test]
fn mock_catalog_loads_all_units_and_passes_indirect_moe_check() {
    let catalog = KernelCatalog::mock_all();
    assert!(catalog.is_offline());
    for unit in KernelUnit::ALL {
        assert!(catalog.has_unit(unit), "missing mock unit {unit:?}");
        catalog.ensure_unit(unit).unwrap();
    }
    catalog.require_indirect_moe().unwrap();
    assert!(catalog.total_kernel_count() > 300);

    let k = catalog
        .hot_kernel(HotKernel::W4a16GemvSlm {
            sk_idx: 0,
            split: false,
        })
        .unwrap();
    assert!(k.is_synthetic());
    assert!(!k.has_arg_schema());
}

#[test]
fn offline_zebin_pack_enforces_exact_schema_and_esimd_dedup() {
    let kinfo_sycl = ZeKernelInfo {
        name: "launch_rmsnormERN_test".into(),
        execution_env: ZeExecutionEnv {
            simd_size: 16,
            ..ZeExecutionEnv::default()
        },
        payload_arguments: vec![payload_arg("arg_byvalue", Some(0), 4, None)],
    };
    let kinfo_esimd = ZeKernelInfo {
        name: "launch_rmsnormERN_test".into(),
        execution_env: ZeExecutionEnv {
            simd_size: 1,
            slm_size: 256,
            ..ZeExecutionEnv::default()
        },
        payload_arguments: vec![
            payload_arg("arg_bypointer", Some(0), 8, Some("global")),
            payload_arg("arg_byvalue", Some(1), 4, None),
            payload_arg("arg_bypointer", Some(2), 8, Some("global")),
            payload_arg("arg_byvalue", Some(3), 4, None),
            payload_arg("arg_byvalue", Some(4), 4, None),
            payload_arg("arg_bypointer", Some(5), 8, Some("global")),
        ],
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
                        kernels: vec![kinfo_sycl, kinfo_esimd],
                    },
                }],
            },
        }],
    )
    .unwrap();

    let catalog = KernelCatalog::from_zebin_pack_offline(&pack).unwrap();
    assert!(catalog.is_offline());
    assert!(catalog.has_unit(KernelUnit::NormsRope));
    assert!(!catalog.has_unit(KernelUnit::W4a16Gemv));

    let k = catalog.hot_kernel(HotKernel::RmsnormGeneric).unwrap();
    assert_eq!(k.execution_env().simd_size, 1);
    assert_eq!(k.execution_env().slm_size, 256);
    assert!(k.has_arg_schema());
    assert_eq!(k.arg_schemas().len(), 6);

    let mut sink = RecordingComputeSink::strict().with_require_schema(true);
    let x = sink.alloc_region("x", 16_384).unwrap();
    let w = sink.alloc_region("w", 16_384).unwrap();
    let mut out = sink.alloc_region("out", 16_384).unwrap();

    // Generic RMSNorm takes 6 args matching our schema (hidden=3000 is not % 64).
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
    assert_eq!(sink.launch_count(), 1);
    let rec = sink.last_launch().unwrap();
    assert_eq!(rec.group_size, GroupSize::new(32, 1, 1));
    assert_eq!(rec.group_count, GroupCount::new(1, 2, 1));
    assert_eq!(rec.scalar_i32(1), Some(3000));
    assert_eq!(rec.scalar_i32(3), Some(3000 / 32));

    // Wrong arg count fails schema validation without recording.
    let bad = LaunchArgs::new()
        .buf_ref(x.as_typed_ref::<u16>().unwrap())
        .scalar_i32(3000);
    assert!(matches!(
        sink.exec_1d(k, 32, 1, &bad),
        Err(L0Error::InvalidArgument(_))
    ));
    assert_eq!(sink.launch_count(), 1);

    // Untyped kernel rejected when require_schema is true.
    let untyped = Kernel::synthetic_esimd("untyped_k");
    assert!(matches!(
        sink.exec_1d(&untyped, 1, 1, &LaunchArgs::new()),
        Err(L0Error::InvalidArgument(_))
    ));
    assert_eq!(sink.launch_count(), 1);
}

#[test]
fn bounds_alignment_null_rules_and_grid_validation() {
    let catalog = KernelCatalog::from_mock_units([(
        KernelUnit::NormsRope,
        vec![Kernel::synthetic_with_schema(
            "_ZTS_mock_launch_residual_add_f16_nd_itemILi1EEEE_",
            ZeExecutionEnv {
                simd_size: 1,
                ..ZeExecutionEnv::default()
            },
            vec![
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
            ],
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

    // Overlapping range rejected.
    assert!(sink.register_range("overlap", 0x10_0800, 64).is_err());

    let reg = |addr: u64| xedeek_l0::SyntheticDeviceRegion::new(addr, 512).unwrap();
    let (a_ok, b_ok, mut out_ok) = (reg(0x10_0040), reg(0x20_0020), reg(0x30_0010));
    let (a_base, b_base, mut out_base) = (reg(0x10_0000), reg(0x20_0000), reg(0x30_0000));

    // Valid launch at aligned bases and interior offsets.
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
    assert_eq!(sink.launch_count(), 1);

    // Out-of-bounds: exact exclusive end (base + len) is rejected.
    let a_oob_end = reg(0x10_1000);
    assert!(misc
        .residual_add_f16(
            &mut sink,
            a_oob_end.as_typed_ref::<u16>().unwrap(),
            b_base.as_typed_ref::<u16>().unwrap(),
            out_base.as_typed_mut::<u16>().unwrap(),
            1,
            256,
            None,
            &[]
        )
        .is_err());
    // Out-of-bounds: base - 16 is rejected.
    let a_oob_pre = reg(0x0f_fff0);
    assert!(misc
        .residual_add_f16(
            &mut sink,
            a_oob_pre.as_typed_ref::<u16>().unwrap(),
            b_base.as_typed_ref::<u16>().unwrap(),
            out_base.as_typed_mut::<u16>().unwrap(),
            1,
            256,
            None,
            &[]
        )
        .is_err());
    // Per-range alignment violation: 0x10_0020 is 16B-aligned but range "a" requires 64B.
    let a_bad_align = reg(0x10_0020);
    assert!(misc
        .residual_add_f16(
            &mut sink,
            a_bad_align.as_typed_ref::<u16>().unwrap(),
            b_base.as_typed_ref::<u16>().unwrap(),
            out_base.as_typed_mut::<u16>().unwrap(),
            1,
            256,
            None,
            &[]
        )
        .is_err());
    // Global alignment violation: 0x30_0008 is inside "out" (min_align=1) but fails global 16B.
    let mut out_bad_align = reg(0x30_0008);
    assert!(misc
        .residual_add_f16(
            &mut sink,
            a_base.as_typed_ref::<u16>().unwrap(),
            b_base.as_typed_ref::<u16>().unwrap(),
            out_bad_align.as_typed_mut::<u16>().unwrap(),
            1,
            256,
            None,
            &[]
        )
        .is_err());
    // Required non-null rule catches null arg[1].
    let k = catalog.hot_kernel(HotKernel::ResidualAddF16).unwrap();
    let null_args = LaunchArgs::new()
        .scalar_u64(2)
        .null_ptr()
        .buf_ref(b_base.as_typed_ref::<u16>().unwrap())
        .buf_mut(out_base.as_typed_mut::<u16>().unwrap());
    assert!(sink.exec_1d(k, 8, 1, &null_args).is_err());
    // Failed validations never mutate recorded launches.
    assert_eq!(sink.launch_count(), 1);

    // Zero group_size and zero LocalMem rejected directly on sink.
    let valid_args = LaunchArgs::new()
        .scalar_u64(2)
        .buf_ref(a_base.as_typed_ref::<u16>().unwrap())
        .buf_ref(b_base.as_typed_ref::<u16>().unwrap())
        .buf_mut(out_base.as_typed_mut::<u16>().unwrap());
    assert!(sink.exec_1d(k, 0, 1, &valid_args).is_err());
    assert!(sink.exec_1d(k, 8, 0, &valid_args).is_err());
    let slm_k = Kernel::synthetic_esimd("slm_test");
    assert!(sink
        .exec_1d(&slm_k, 16, 1, &LaunchArgs::new().local_mem(0))
        .is_err());
    assert_eq!(sink.launch_count(), 1);
}

#[test]
fn w4a16_ops_linear_split_hc_and_q8_dispatch_and_errors() {
    let catalog = KernelCatalog::mock_all();
    let w4 = W4a16Kernels::new(&catalog);
    let mut sink = RecordingComputeSink::strict();

    let x = sink.alloc("x", 256 * 1024).unwrap();
    let qw = sink.alloc("qw", 64 * 1024 * 1024).unwrap();
    let sc = sink.alloc("sc", 4 * 1024 * 1024).unwrap();
    let y0 = sink.alloc("y0", 512 * 1024).unwrap();
    let y1 = sink.alloc("y1", 65_536).unwrap();
    let y2 = sink.alloc("y2", 65_536).unwrap();
    let res = sink.alloc("res", 512 * 1024).unwrap();
    let bias = sink.alloc("bias", 16_384).unwrap();
    let x_hc = sink.alloc("x_hc", 65_536).unwrap();
    let hc_post = sink.alloc("hc_post", 4_096).unwrap();

    let reg_x = xedeek_l0::SyntheticDeviceRegion::new(x, 256 * 1024).unwrap();
    let reg_qw = xedeek_l0::SyntheticDeviceRegion::new(qw, 64 * 1024 * 1024).unwrap();
    let reg_sc = xedeek_l0::SyntheticDeviceRegion::new(sc, 4 * 1024 * 1024).unwrap();
    let mut reg_y0 = xedeek_l0::SyntheticDeviceRegion::new(y0, 512 * 1024).unwrap();
    let reg_res = xedeek_l0::SyntheticDeviceRegion::new(res, 512 * 1024).unwrap();
    let reg_bias = xedeek_l0::SyntheticDeviceRegion::new(bias, 16_384).unwrap();

    // M=1 small N=1024, K=2048 -> num_n_tiles=64 <= 128, num_k=16 -> sk=16, wg_tiles=1.
    w4.w4a16_linear(
        &mut sink,
        TypedW4a16LinearArgs {
            x: reg_x.as_typed_ref::<u16>().unwrap(),
            qweight: reg_qw.as_typed_ref::<u32>().unwrap(),
            scales: reg_sc.as_typed_ref::<u16>().unwrap(),
            y: reg_y0.as_typed_mut::<u16>().unwrap(),
            m: 1,
            n: 1024,
            k: 2048,
            residual: TypedResidual::None,
        },
        None,
        &[],
    )
    .unwrap();
    let l0 = sink.last_launch().unwrap();
    assert!(l0.kernel_name.contains("launch_w4a16_gemv_slmILi16ELb0E"));
    assert_eq!(l0.group_size, GroupSize::d1(16));
    assert_eq!(l0.group_count, GroupCount::d1(64));
    assert_eq!(l0.args.len(), 7);
    assert_eq!(l0.scalar_i32(0), Some(16)); // num_k_groups
    assert_eq!(l0.scalar_i32(1), Some(64)); // num_n_tiles
    assert_eq!(l0.device_ptr(5), Some(0)); // residual_add = None
    assert_eq!(l0.device_ptr(6), Some(y0));

    // M=1 large N=65536 (num_n_tiles=4096) -> sk=1, wg_tiles=32.
    w4.w4a16_linear(
        &mut sink,
        TypedW4a16LinearArgs {
            x: reg_x.as_typed_ref::<u16>().unwrap(),
            qweight: reg_qw.as_typed_ref::<u32>().unwrap(),
            scales: reg_sc.as_typed_ref::<u16>().unwrap(),
            y: reg_y0.as_typed_mut::<u16>().unwrap(),
            m: 1,
            n: 65_536,
            k: 2048,
            residual: TypedResidual::Separate(reg_res.as_typed_ref::<u16>().unwrap()),
        },
        None,
        &[],
    )
    .unwrap();
    let l1 = sink.last_launch().unwrap();
    assert!(l1.kernel_name.contains("launch_w4a16_gemv_slmILi1ELb0E"));
    assert_eq!(l1.group_size, GroupSize::d1(32));
    assert_eq!(l1.group_count, GroupCount::d1(128));
    assert_eq!(l1.device_ptr(5), Some(res));

    // M=4 verify -> W4a16DpasVerify m=4, N=4096, K=2048 -> sk=8, wg_tiles=2.
    w4.w4a16_linear(
        &mut sink,
        TypedW4a16LinearArgs {
            x: reg_x.as_typed_ref::<u16>().unwrap(),
            qweight: reg_qw.as_typed_ref::<u32>().unwrap(),
            scales: reg_sc.as_typed_ref::<u16>().unwrap(),
            y: reg_y0.as_typed_mut::<u16>().unwrap(),
            m: 4,
            n: 4096,
            k: 2048,
            residual: TypedResidual::None,
        },
        None,
        &[],
    )
    .unwrap();
    let l2 = sink.last_launch().unwrap();
    assert!(l2
        .kernel_name
        .contains("launch_w4a16_dpas_verify_slmILi4ELi8ELb0E"));
    assert_eq!(l2.group_size, GroupSize::d1(16));
    assert_eq!(l2.group_count, GroupCount::d1(128));
    assert_eq!(l2.args.len(), 9);

    // M=16 prefill (9..=31 -> DPAS prefill, 2D grid).
    w4.w4a16_linear(
        &mut sink,
        TypedW4a16LinearArgs {
            x: reg_x.as_typed_ref::<u16>().unwrap(),
            qweight: reg_qw.as_typed_ref::<u32>().unwrap(),
            scales: reg_sc.as_typed_ref::<u16>().unwrap(),
            y: reg_y0.as_typed_mut::<u16>().unwrap(),
            m: 16,
            n: 4096,
            k: 2048,
            residual: TypedResidual::None,
        },
        None,
        &[],
    )
    .unwrap();
    let l3 = sink.last_launch().unwrap();
    assert!(l3.kernel_name.contains("launch_w4a16_dpas_prefillILb0E"));
    assert_eq!(l3.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l3.group_count, GroupCount::new(16, 2, 1));

    // M=32 prefill (m >= 32 -> DPAS SLM prefill, 1D grid).
    w4.w4a16_linear(
        &mut sink,
        TypedW4a16LinearArgs {
            x: reg_x.as_typed_ref::<u16>().unwrap(),
            qweight: reg_qw.as_typed_ref::<u32>().unwrap(),
            scales: reg_sc.as_typed_ref::<u16>().unwrap(),
            y: reg_y0.as_typed_mut::<u16>().unwrap(),
            m: 32,
            n: 4096,
            k: 2048,
            residual: TypedResidual::None,
        },
        None,
        &[],
    )
    .unwrap();
    let l3_slm = sink.last_launch().unwrap();
    assert!(l3_slm
        .kernel_name
        .contains("launch_w4a16_dpas_prefill_slmILb0E"));
    assert_eq!(l3_slm.group_size, GroupSize::d1(32));
    assert_eq!(l3_slm.group_count, GroupCount::d1(32));

    // 3-way planar split (M=1) packs a 40-byte PlanarSplit3 POD struct at arg[5].
    w4.w4a16_linear_split(
        &mut sink,
        &W4a16LinearSplitArgs {
            x,
            qweight: qw,
            scales: sc,
            y0,
            n0: 512,
            y1,
            n1: 256,
            y2,
            n2: 256,
            m: 1,
            k: 2048,
        },
        None,
        &[],
    )
    .unwrap();
    let ls = sink.last_launch().unwrap();
    assert!(ls.kernel_name.contains("launch_w4a16_gemv_slmILi16ELb1E"));
    assert_eq!(ls.args.len(), 6);
    let sp = PlanarSplit3::from_le_bytes(ls.pod_bytes(5).unwrap()).unwrap();
    assert_eq!(sp, PlanarSplit3::new(y0, 512, y1, 256, y2, 256));

    // 2-way split with n1==0 compacts y2 into y1 slot.
    w4.w4a16_linear_split(
        &mut sink,
        &W4a16LinearSplitArgs {
            x,
            qweight: qw,
            scales: sc,
            y0,
            n0: 512,
            y1: 0,
            n1: 0,
            y2,
            n2: 256,
            m: 1,
            k: 2048,
        },
        None,
        &[],
    )
    .unwrap();
    let sp2 =
        PlanarSplit3::from_le_bytes(sink.last_launch().unwrap().pod_bytes(5).unwrap()).unwrap();
    assert_eq!(sp2, PlanarSplit3::new(y0, 512, y2, 256, 0, 0));

    // Degenerate split (n1==0 && n2==0) falls back to non-split linear (split=false).
    w4.w4a16_linear_split(
        &mut sink,
        &W4a16LinearSplitArgs {
            x,
            qweight: qw,
            scales: sc,
            y0,
            n0: 1024,
            y1: 0,
            n1: 0,
            y2: 0,
            n2: 0,
            m: 1,
            k: 2048,
        },
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_w4a16_gemv_slmILi16ELb0E"));

    // HC-inject across M=1, M=2, M=3, M=4; M=5 fails.
    for (m, expected_sub) in [
        (1, "launch_w4a16_gemv_hc_inject_slm"),
        (2, "launch_w4a16_m2_hc_inject_slm"),
        (3, "launch_w4a16_mb_hc_inject_slmILi3E"),
        (4, "launch_w4a16_mb_hc_inject_slmILi4E"),
    ] {
        w4.w4a16_linear_hc_inject(
            &mut sink,
            &W4a16HcInjectArgs {
                x,
                qweight: qw,
                scales: sc,
                x_hc,
                hc_post,
                hc_post_stride: 4,
                m,
                n: 2048,
                k: 2048,
            },
            None,
            &[],
        )
        .unwrap();
        assert!(sink
            .last_launch()
            .unwrap()
            .kernel_name
            .contains(expected_sub));
    }
    assert!(w4
        .w4a16_linear_hc_inject(
            &mut sink,
            &W4a16HcInjectArgs {
                x,
                qweight: qw,
                scales: sc,
                x_hc,
                hc_post,
                hc_post_stride: 4,
                m: 5,
                n: 2048,
                k: 2048,
            },
            None,
            &[],
        )
        .is_err());

    // Q8_0_G128 linear (M=1, M=4, M=16) and gate-up SiLU.
    for (m, expected_sub) in [
        (1, "launch_q8_g128_linear_f16_slmILi8EE"),
        (4, "launch_q8_g128_linear_f16_verify_slmILi4ELi8EE"),
        (16, "launch_q8_g128_dpas_prefill_slmE"),
    ] {
        w4.q8_g128_linear_f16(
            &mut sink,
            TypedQ8LinearArgs {
                x: reg_x.as_typed_ref::<u16>().unwrap(),
                qweight: reg_qw.as_typed_ref::<u32>().unwrap(),
                scales: reg_sc.as_typed_ref::<u16>().unwrap(),
                out: reg_y0.as_typed_mut::<u16>().unwrap(),
                m,
                out_features: 2048,
                in_features: 2048,
                bias: Some(reg_bias.as_typed_ref::<u16>().unwrap()),
                residual: TypedResidual::Separate(reg_res.as_typed_ref::<u16>().unwrap()),
            },
            None,
            &[],
        )
        .unwrap();
        assert!(sink
            .last_launch()
            .unwrap()
            .kernel_name
            .contains(expected_sub));
    }
    w4.q8_g128_gate_up_silu_f16(
        &mut sink,
        &Q8GateUpSiluArgs {
            x,
            gate_qw: qw,
            gate_sc: sc,
            up_qw: y1,
            up_sc: y2,
            out: y0,
            m: 2,
            inter_features: 1024,
            in_features: 2048,
        },
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_q8_g128_gate_up_silu_f16_slmILi8EE"));

    // Error paths: invalid dimensions.
    for (m, n, k) in [(0, 1024, 2048), (1, 1000, 2048), (1, 1024, 2000)] {
        assert!(w4
            .w4a16_linear(
                &mut sink,
                TypedW4a16LinearArgs {
                    x: reg_x.as_typed_ref::<u16>().unwrap(),
                    qweight: reg_qw.as_typed_ref::<u32>().unwrap(),
                    scales: reg_sc.as_typed_ref::<u16>().unwrap(),
                    y: reg_y0.as_typed_mut::<u16>().unwrap(),
                    m,
                    n,
                    k,
                    residual: TypedResidual::None,
                },
                None,
                &[],
            )
            .is_err());
    }
}

#[test]
fn moe_ops_w3_w4_down_reduce_and_meta() {
    let catalog = KernelCatalog::mock_all();
    let moe = MoeKernels::new(&catalog);
    let mut sink = RecordingComputeSink::strict();

    let x = sink.alloc("x", 16_384).unwrap();
    let qw = sink.alloc("qw", 262_144).unwrap();
    let sc = sink.alloc("sc", 65_536).unwrap();
    let ids = sink.alloc("ids", 4_096).unwrap();
    let wts = sink.alloc("wts", 4_096).unwrap();
    let mid = sink.alloc("mid", 65_536).unwrap();
    let y = sink.alloc("y", 16_384).unwrap();
    let x_hc = sink.alloc("x_hc", 65_536).unwrap();
    let mlp_post = sink.alloc("mlp_post", 1_024).unwrap();
    let sh_out = sink.alloc("sh_out", 16_384).unwrap();
    let sh_post = sink.alloc("sh_post", 1_024).unwrap();
    let slot_tbl = sink.alloc("slot_tbl", 4_096).unwrap();
    let groups = MoeGroupBufs {
        slots: sink.alloc("g_slots", 4_096).unwrap(),
        tok_cnt: sink.alloc("g_cnt", 4_096).unwrap(),
        tok_ids: sink.alloc("g_ids", 4_096).unwrap(),
        pair_ids: sink.alloc("g_pairs", 4_096).unwrap(),
        tok_wts: sink.alloc("g_wts", 4_096).unwrap(),
    };
    let tok_hot_cnt = sink.alloc("tok_hot_cnt", 1_024).unwrap();
    let tok_hot_pair_ids = sink.alloc("tok_hot_pair_ids", 4_096).unwrap();

    // W3A16 gate-up without softcap vs with softcap (+2 f32 args).
    moe.moe_w3a16_gate_up_swiglu(
        &mut sink,
        &MoeW3a16GateUpArgs {
            x,
            experts_qw: qw,
            experts_sc: sc,
            active_expert_ids: ids,
            out_mid: mid,
            num_active: 8,
            inter: 1024,
            hidden: 2048,
            gate_cap: 0.0,
            up_cap: 0.0,
            split_k: 0,
        },
        None,
        &[],
    )
    .unwrap();
    let no_cap = sink.last_launch().unwrap().clone();
    assert!(no_cap
        .kernel_name
        .contains("launch_moe_w3a16_gate_up_swiglu_implILi8ELb0E"));
    assert_eq!(no_cap.args.len(), 1);
    assert_eq!(
        no_cap.args[0].as_scalar_bytes().unwrap().len(),
        xedeek_l0::MoeM1GateUpParams::BYTE_SIZE
    );

    moe.moe_w3a16_gate_up_swiglu(
        &mut sink,
        &MoeW3a16GateUpArgs {
            x,
            experts_qw: qw,
            experts_sc: sc,
            active_expert_ids: ids,
            out_mid: mid,
            num_active: 8,
            inter: 1024,
            hidden: 2048,
            gate_cap: 7.0,
            up_cap: 7.0,
            split_k: 4,
        },
        None,
        &[],
    )
    .unwrap();
    let with_cap = sink.last_launch().unwrap();
    assert!(with_cap
        .kernel_name
        .contains("launch_moe_w3a16_gate_up_swiglu_implILi4ELb1E"));
    assert_eq!(with_cap.args.len(), 1);
    let cap_pod = with_cap.args[0].as_scalar_bytes().unwrap();
    assert_eq!(cap_pod.len(), xedeek_l0::MoeM1GateUpParams::BYTE_SIZE);
    let p0_off = core::mem::offset_of!(xedeek_l0::MoeM1GateUpParams, act_p0);
    let p1_off = core::mem::offset_of!(xedeek_l0::MoeM1GateUpParams, act_p1);
    assert_eq!(
        f32::from_le_bytes(cap_pod[p0_off..p0_off + 4].try_into().unwrap()),
        7.0
    );
    assert_eq!(
        f32::from_le_bytes(cap_pod[p1_off..p1_off + 4].try_into().unwrap()),
        7.0
    );

    // W4A16 down accum valid split_k=4 and invalid split_k=3.
    moe.moe_w4a16_down_accum(
        &mut sink,
        &MoeW4a16DownAccumArgs {
            x_mid: mid,
            experts_qw: qw,
            experts_sc: sc,
            active_expert_ids: ids,
            active_expert_weights: wts,
            y,
            num_active: 8,
            hidden: 2048,
            inter: 1024,
            residual_add: None,
            split_k: 4,
        },
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_down_accum_implILi4EE"));
    assert!(moe
        .moe_w4a16_down_accum(
            &mut sink,
            &MoeW4a16DownAccumArgs {
                x_mid: mid,
                experts_qw: qw,
                experts_sc: sc,
                active_expert_ids: ids,
                active_expert_weights: wts,
                y,
                num_active: 8,
                hidden: 2048,
                inter: 1024,
                residual_add: None,
                split_k: 3,
            },
            None,
            &[],
        )
        .is_err());

    // Stage 2 reduce switches between vec64 (hidden % 64 == 0, local=8) and vec16 (local=16).
    moe.moe_w4a16_down_reduce_stage2(
        &mut sink,
        &MoeDownReduceArgs {
            pair_out_half: mid,
            tok_hot_cnt,
            tok_hot_pair_ids,
            y,
            m: 4,
            top_k: 8,
            hidden: 2048,
            residual_add: None,
        },
        None,
        &[],
    )
    .unwrap();
    let r64 = sink.last_launch().unwrap();
    assert_eq!(r64.group_size, GroupSize::new(8, 1, 1));
    assert_eq!(r64.group_count, GroupCount::new(4, 4, 1));
    assert!(!r64.kernel_name.ends_with("0_"));

    moe.moe_w4a16_down_reduce_stage2(
        &mut sink,
        &MoeDownReduceArgs {
            pair_out_half: mid,
            tok_hot_cnt,
            tok_hot_pair_ids,
            y,
            m: 4,
            top_k: 8,
            hidden: 2064,
            residual_add: None,
        },
        None,
        &[],
    )
    .unwrap();
    let r16 = sink.last_launch().unwrap();
    assert_eq!(r16.group_size, GroupSize::new(16, 1, 1));
    assert!(r16.kernel_name.ends_with("0_"));

    // HC inject + prefill hot meta builder.
    moe.moe_w4a16_down_accum_hc_inject(
        &mut sink,
        &MoeDownAccumHcInjectArgs {
            x_mid: mid,
            experts_qw: qw,
            experts_sc: sc,
            active_expert_ids: ids,
            active_expert_weights: wts,
            x_hc,
            mlp_post,
            shared_out: Some(sh_out),
            sh_post: Some(sh_post),
            shared_dn: None,
            num_active: 8,
            hidden: 2048,
            inter: 1024,
            split_k: 2,
        },
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_down_accum_hc_inject_implILi2EE"));

    moe.moe_build_prefill_hot_meta_dev(
        &mut sink,
        &MoeBuildPrefillHotMetaArgs {
            d_routed_ids: ids,
            d_routed_wts: wts,
            d_k_eff: None,
            d_slot_table_layer: slot_tbl,
            groups,
            tok_hot_cnt,
            tok_hot_pair_ids,
            m: 16,
            num_experts: 128,
            top_k: 8,
            max_groups_bound: 128,
        },
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_build_prefill_hot_meta_dev"));
}

#[test]
fn attn_ops_prope_gqa256_split_and_flash() {
    let catalog = KernelCatalog::mock_all();
    let attn = AttnKernels::new(&catalog);
    let mut sink = RecordingComputeSink::strict();

    let kv = alloc_paged_kv(&mut sink, "kv");
    let qkv = sink.alloc("qkv", 65_536).unwrap();
    let q_norm = sink.alloc("q_norm", 1_024).unwrap();
    let k_norm = sink.alloc("k_norm", 1_024).unwrap();
    let cos = sink.alloc("cos", 16_384).unwrap();
    let sin = sink.alloc("sin", 16_384).unwrap();
    let q_out = sink.alloc("q_out", 32_768).unwrap();
    let gate = sink.alloc("gate", 32_768).unwrap();
    let attn_out = sink.alloc("attn_out", 32_768).unwrap();
    let scratch = sink
        .alloc(
            "split_scratch",
            AttnKernels::gqa_decode_256_split_scratch_bytes(2, 16) as u64,
        )
        .unwrap();

    // QK-norm + Partial RoPE + KV write (with vs without QK-norm changes arg count by 3).
    attn.qknorm_prope_kvwrite(
        &mut sink,
        &QknormPropeKvwriteArgs {
            qkv,
            q_norm: None,
            k_norm: None,
            rope_cos: cos,
            rope_sin: sin,
            q_out,
            kv,
            m: 2,
            pos_start_imm: 32,
            pos_start_dev: None,
            n_heads: 16,
            n_kv_heads: 2,
            eps: 1e-6,
        },
        None,
        &[],
    )
    .unwrap();
    let no_norm_len = sink.last_launch().unwrap().args.len();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("prope_kvwrite_implILb0EE"));

    attn.qknorm_prope_kvwrite(
        &mut sink,
        &QknormPropeKvwriteArgs {
            qkv,
            q_norm: Some(q_norm),
            k_norm: Some(k_norm),
            rope_cos: cos,
            rope_sin: sin,
            q_out,
            kv,
            m: 2,
            pos_start_imm: 32,
            pos_start_dev: None,
            n_heads: 16,
            n_kv_heads: 2,
            eps: 1e-6,
        },
        None,
        &[],
    )
    .unwrap();
    assert_eq!(no_norm_len, 1);
    assert_eq!(sink.last_launch().unwrap().args.len(), 1);
    assert_eq!(
        sink.last_launch().unwrap().args[0]
            .as_scalar_bytes()
            .unwrap()
            .len(),
        xedeek_l0::QknormPropeKvwriteParams::BYTE_SIZE
    );
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("prope_kvwrite_implILb1EE"));

    // 2-stage GQA-256 split decode (gqa_ratio = 8 -> Sub8 S1 + S2 with Sigmoid gate).
    sink.clear_launches();
    attn.gqa_decode_256_split(
        &mut sink,
        &GqaDecode256Args {
            q_rot: q_out,
            attn_gate: Some(gate),
            kv,
            attn_out,
            m: 2,
            pos_start_imm: 512,
            pos_start_dev: None,
            n_heads: 16,
            n_kv_heads: 2,
            gate_type: AttnGateType::Sigmoid,
        },
        scratch,
        None,
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("split_s1_implILi16ELi8EE"));
    assert_eq!(sink.launches()[0].group_size, GroupSize::d1(64));
    assert_eq!(sink.launches()[0].group_count, GroupCount::d1(64));
    assert!(sink.launches()[1]
        .kernel_name
        .contains("split_s2_implILNS_12AttnGateTypeE2ELb1ELi16EE"));

    // gqa_ratio = 12 (> 8, <= 16) selects Sub4 S1 kernel.
    sink.clear_launches();
    attn.gqa_decode_256_split(
        &mut sink,
        &GqaDecode256Args {
            q_rot: q_out,
            attn_gate: None,
            kv,
            attn_out,
            m: 1,
            pos_start_imm: 512,
            pos_start_dev: None,
            n_heads: 24,
            n_kv_heads: 2,
            gate_type: AttnGateType::None,
        },
        scratch,
        None,
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("split_s1_implILi16ELi4EE"));

    // Dense FlashDecoding (Q8 vs Q4) and XMX prefill 128.
    attn.gqa_flash_decoding(
        &mut sink,
        &GqaFlashDecodeArgs {
            q_rot: q_out,
            kv,
            attn_out,
            m: 1,
            pos_start_imm: 128,
            pos_start_dev: None,
            n_heads: 16,
            n_kv_heads: 4,
            kv_cap: 0,
            is_q4: true,
        },
        None,
        &[],
    )
    .unwrap();
    attn.gqa_xmx_prefill_128(
        &mut sink,
        &GqaXmxPrefill128Args {
            q_rot: q_out,
            kv,
            attn_out,
            m: 64,
            pos_start: 0,
            n_heads: 16,
            n_kv_heads: 4,
            is_q4: false,
        },
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("xmx_prefill_forward_implILb0EE"));

    // Invalid GQA ratio (n_heads % n_kv != 0) rejected.
    assert!(attn
        .gqa_decode_256(
            &mut sink,
            &GqaDecode256Args {
                q_rot: q_out,
                attn_gate: None,
                kv,
                attn_out,
                m: 1,
                pos_start_imm: 0,
                pos_start_dev: None,
                n_heads: 10,
                n_kv_heads: 4,
                gate_type: AttnGateType::None,
            },
            None,
            &[],
        )
        .is_err());
}

#[test]
fn typed_dev_buf_ops_validate_bounds_and_dispatch_through_recording_sink() {
    let cat = KernelCatalog::mock_all();
    let mut sink = RecordingComputeSink::strict();

    let reg_x = sink.alloc_region("x", 2 * 256 * 2).unwrap();
    let reg_w = sink.alloc_region("w", 256 * 4).unwrap();
    let mut reg_out = sink.alloc_region("out", 2 * 256 * 2).unwrap();
    let reg_qw = sink.alloc_region("qw", 256 * (256 / 8) * 4).unwrap();
    let reg_sc = sink.alloc_region("sc", 256 * (256 / 128) * 2).unwrap();
    let reg_q8_qw = sink.alloc_region("q8_qw", 256 * (256 / 4) * 4).unwrap();
    let reg_ids = sink.alloc_region("ids", 2 * 4).unwrap();
    let mut reg_toks = sink.alloc_region("toks", 2 * 4).unwrap();
    let reg_logits = sink.alloc_region("logits", 2 * 128 * 2).unwrap();
    let reg_small = sink.alloc_region("small", 16 * 2).unwrap();

    let misc = MiscKernels::new(&cat);
    misc.rmsnorm(
        &mut sink,
        reg_x.as_typed_ref::<u16>().unwrap(),
        reg_w.as_typed_ref::<f32>().unwrap(),
        reg_out.as_typed_mut::<u16>().unwrap(),
        2,
        256,
        1e-6,
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 1);
    assert_eq!(
        sink.last_launch().unwrap().device_ptr(0),
        Some(reg_x.device_addr())
    );
    assert_eq!(
        sink.last_launch().unwrap().device_ptr(2),
        Some(reg_out.device_addr())
    );

    // Under-sized input is rejected before kernel dispatch.
    assert!(misc
        .rmsnorm(
            &mut sink,
            reg_small.as_typed_ref::<u16>().unwrap(),
            reg_w.as_typed_ref::<f32>().unwrap(),
            reg_out.as_typed_mut::<u16>().unwrap(),
            2,
            256,
            1e-6,
            None,
            &[],
        )
        .is_err());
    assert_eq!(sink.launch_count(), 1);

    misc.residual_add_f16(
        &mut sink,
        reg_x.as_typed_ref::<u16>().unwrap(),
        reg_x.as_typed_ref::<u16>().unwrap(),
        reg_out.as_typed_mut::<u16>().unwrap(),
        2,
        256,
        None,
        &[],
    )
    .unwrap();
    misc.embed_lookup(
        &mut sink,
        reg_x.as_typed_ref::<u16>().unwrap(),
        reg_ids.as_typed_ref::<i32>().unwrap(),
        reg_out.as_typed_mut::<u16>().unwrap(),
        2,
        256,
        None,
        &[],
    )
    .unwrap();
    misc.gpu_argmax_f16_single(
        &mut sink,
        reg_logits.as_typed_ref::<u16>().unwrap(),
        reg_toks.as_typed_mut::<i32>().unwrap(),
        None,
        2,
        128,
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 4);

    let w4 = W4a16Kernels::new(&cat);
    w4.w4a16_linear(
        &mut sink,
        TypedW4a16LinearArgs {
            x: reg_x.as_typed_ref::<u16>().unwrap(),
            qweight: reg_qw.as_typed_ref::<u32>().unwrap(),
            scales: reg_sc.as_typed_ref::<u16>().unwrap(),
            y: reg_out.as_typed_mut::<u16>().unwrap(),
            m: 2,
            n: 256,
            k: 256,
            residual: TypedResidual::None,
        },
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 5);

    // Under-sized qweight is rejected without launching.
    assert!(w4
        .w4a16_linear(
            &mut sink,
            TypedW4a16LinearArgs {
                x: reg_x.as_typed_ref::<u16>().unwrap(),
                qweight: reg_small.as_typed_ref::<u32>().unwrap(),
                scales: reg_sc.as_typed_ref::<u16>().unwrap(),
                y: reg_out.as_typed_mut::<u16>().unwrap(),
                m: 2,
                n: 256,
                k: 256,
                residual: TypedResidual::None,
            },
            None,
            &[],
        )
        .is_err());
    assert_eq!(sink.launch_count(), 5);

    w4.q8_g128_linear_f16(
        &mut sink,
        TypedQ8LinearArgs {
            x: reg_x.as_typed_ref::<u16>().unwrap(),
            qweight: reg_q8_qw.as_typed_ref::<u32>().unwrap(),
            scales: reg_sc.as_typed_ref::<u16>().unwrap(),
            out: reg_out.as_typed_mut::<u16>().unwrap(),
            m: 2,
            out_features: 256,
            in_features: 256,
            bias: None,
            residual: TypedResidual::None,
        },
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.launch_count(), 6);
}
