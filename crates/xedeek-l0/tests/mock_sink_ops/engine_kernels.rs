use xedeek_l0::{
    resolve_kernels_path, resolve_pack_path, AttnGateType, AttnKernels, GdnKernels, GroupCount,
    GroupSize, KernelCatalog, L0Error, L0Result, MoeKernels, RecordingComputeSink,
    SharedGuFusedArgs, W4a16Kernels, ZebinPack,
};

type HcShared = (Option<u64>, Option<u64>, Option<(u64, u64, u64)>);

struct TestBufs {
    x: u64,
    qw: u64,
    sc: u64,
    out: u64,
    aux0: u64,
    aux1: u64,
    aux2: u64,
    aux3: u64,
    aux4: u64,
    aux5: u64,
    aux6: u64,
    meta0: u64,
    meta1: u64,
    meta2: u64,
    meta3: u64,
    meta4: u64,
    meta5: u64,
    meta6: u64,
}

impl TestBufs {
    fn alloc(sink: &mut RecordingComputeSink) -> Self {
        const SZ: u64 = 1 << 20;
        Self {
            x: sink.alloc("x", SZ).unwrap(),
            qw: sink.alloc("qw", SZ).unwrap(),
            sc: sink.alloc("sc", SZ).unwrap(),
            out: sink.alloc("out", SZ).unwrap(),
            aux0: sink.alloc("aux0", SZ).unwrap(),
            aux1: sink.alloc("aux1", SZ).unwrap(),
            aux2: sink.alloc("aux2", SZ).unwrap(),
            aux3: sink.alloc("aux3", SZ).unwrap(),
            aux4: sink.alloc("aux4", SZ).unwrap(),
            aux5: sink.alloc("aux5", SZ).unwrap(),
            aux6: sink.alloc("aux6", SZ).unwrap(),
            meta0: sink.alloc("meta0", SZ).unwrap(),
            meta1: sink.alloc("meta1", SZ).unwrap(),
            meta2: sink.alloc("meta2", SZ).unwrap(),
            meta3: sink.alloc("meta3", SZ).unwrap(),
            meta4: sink.alloc("meta4", SZ).unwrap(),
            meta5: sink.alloc("meta5", SZ).unwrap(),
            meta6: sink.alloc("meta6", SZ).unwrap(),
        }
    }

    fn sh_args(&self) -> SharedGuFusedArgs {
        SharedGuFusedArgs {
            qw: self.qw,
            sc: self.sc,
            out_mid: self.aux0,
            sh_inter: 256,
        }
    }

    fn gdn_prefill(
        &self,
        cat: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        z: Option<u64>,
        dims: (i32, i32, i32),
        gate: AttnGateType,
    ) -> L0Result<()> {
        GdnKernels::new(cat).gdn_chunked_prefill(
            sink,
            self.x,
            z,
            self.aux1,
            self.aux2,
            self.aux3,
            self.aux4,
            self.aux5,
            self.aux6,
            self.out,
            dims.0,
            dims.1,
            dims.2,
            1e-6,
            0.088_388_35,
            gate,
        )
    }

    fn gqa_prefill(
        &self,
        cat: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        gate_ptr: Option<u64>,
        dims: (i32, i32, i32, i32),
        gate: AttnGateType,
    ) -> L0Result<()> {
        AttnKernels::new(cat).gqa_prefill_256(
            sink, self.x, gate_ptr, self.aux0, self.aux1, self.aux2, self.aux3, self.meta0,
            self.out, dims.0, dims.1, dims.2, dims.3, gate,
        )
    }

    fn moe_gu_grp(
        &self,
        cat: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        is_w3: bool,
        dims: (i32, i32, i32),
        cap: f32,
    ) -> L0Result<()> {
        MoeKernels::new(cat).moe_gate_up_swiglu_grouped(
            sink, is_w3, self.x, self.qw, self.sc, self.meta0, self.meta1, self.meta2, self.meta3,
            self.out, dims.0, dims.1, dims.2, cap, cap,
        )
    }

    fn moe_dn_grp(
        &self,
        cat: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        is_w3: bool,
        dims: (i32, i32, i32, i32),
        residual: Option<u64>,
    ) -> L0Result<()> {
        MoeKernels::new(cat).moe_down_grouped_accum(
            sink, is_w3, self.x, self.qw, self.sc, self.meta0, self.meta1, self.meta2, self.meta3,
            self.meta4, self.meta5, self.aux0, self.out, dims.0, 8, dims.1, dims.2, dims.3,
            residual,
        )
    }

    fn moe_hc_inject(
        &self,
        cat: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        dims: (i32, i32, i32, i32),
        shared: HcShared,
    ) -> L0Result<()> {
        MoeKernels::new(cat).moe_w4a16_down_grouped_accum_hc_inject(
            sink, self.x, self.qw, self.sc, self.meta0, self.meta1, self.meta2, self.meta3,
            self.meta4, self.meta5, self.meta6, self.aux0, self.out, self.aux1, 4, shared.0,
            shared.1, 4, shared.2, dims.0, 8, dims.1, dims.2, dims.3,
        )
    }

    fn router_hot_plain(
        &self,
        cat: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        dims: (i32, i32, i32, i32),
        shared_gu: Option<SharedGuFusedArgs>,
    ) -> L0Result<()> {
        MoeKernels::new(cat).moe_router_512_topk_with_hot_pack(
            sink, self.x, self.aux1, None, self.aux3, self.meta0, self.meta1, None, dims.0, dims.1,
            dims.2, false, true, 1.0, 0.0, dims.2, None, None, None, dims.3, true, None, None,
            None, shared_gu,
        )
    }

    fn router_hot_full(
        &self,
        cat: &KernelCatalog,
        sink: &mut RecordingComputeSink,
        dims: (i32, i32, i32, i32),
    ) -> L0Result<()> {
        MoeKernels::new(cat).moe_router_512_topk_with_hot_pack(
            sink,
            self.x,
            self.aux1,
            Some(self.aux2),
            self.aux3,
            self.meta0,
            self.meta1,
            Some(self.meta2),
            dims.0,
            dims.1,
            dims.2,
            true,
            true,
            1.0,
            0.0,
            dims.2,
            Some(self.aux4),
            Some(self.aux5),
            Some(self.aux6),
            dims.3,
            false,
            Some(self.meta3),
            Some(self.meta4),
            Some(self.meta5),
            Some(self.sh_args()),
        )
    }
}

fn setup_mock() -> (KernelCatalog, RecordingComputeSink, TestBufs) {
    let catalog = KernelCatalog::mock_all();
    let mut sink = RecordingComputeSink::strict();
    let b = TestBufs::alloc(&mut sink);
    (catalog, sink, b)
}

fn assert_invalid_arg(res: L0Result<()>) {
    let err = res.expect_err("expected InvalidArgument");
    assert!(
        matches!(err, L0Error::InvalidArgument(_)),
        "expected InvalidArgument, got {err:?}"
    );
}

#[test]
fn fused_w4a16_gate_up_silu_dispatches_all_tiers_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();

    // M=1 GEMV (sk=16, wg_tiles=1)
    W4a16Kernels::new(&cat)
        .fused_w4a16_gate_up_silu(&mut sink, b.x, b.qw, b.sc, b.out, 1, 512, 2048)
        .unwrap();
    let l0 = sink.last_launch().unwrap();
    assert!(l0.kernel_name.contains("fused_gate_up_silu_m1ILi16EE"));
    assert_eq!(l0.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l0.group_count, GroupCount::new(32, 1, 1));
    assert_eq!(l0.scalar_i32(0), Some(16));
    assert_eq!(l0.scalar_i32(1), Some(32));
    assert_eq!(l0.device_ptr(2), Some(b.x));

    // M=2 verify sk=16
    W4a16Kernels::new(&cat)
        .fused_w4a16_gate_up_silu(&mut sink, b.x, b.qw, b.sc, b.out, 2, 512, 2048)
        .unwrap();
    let l1 = sink.last_launch().unwrap();
    assert!(l1
        .kernel_name
        .contains("fused_gate_up_silu_verify_slmILi2ELi16EE"));
    assert_eq!(l1.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l1.group_count, GroupCount::new(32, 1, 1));
    assert_eq!(l1.scalar_i32(4), Some(2048));
    assert_eq!(l1.scalar_i32(7), Some(512));

    // M=4 verify sk=8 (inter > 512)
    W4a16Kernels::new(&cat)
        .fused_w4a16_gate_up_silu(&mut sink, b.x, b.qw, b.sc, b.out, 4, 1024, 2048)
        .unwrap();
    let l2 = sink.last_launch().unwrap();
    assert!(l2
        .kernel_name
        .contains("fused_gate_up_silu_verify_slmILi4ELi8EE"));
    assert_eq!(l2.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l2.group_count, GroupCount::new(32, 1, 1));

    // M=6 verify sk=4 (num_kg=4)
    W4a16Kernels::new(&cat)
        .fused_w4a16_gate_up_silu(&mut sink, b.x, b.qw, b.sc, b.out, 6, 512, 512)
        .unwrap();
    let l3 = sink.last_launch().unwrap();
    assert!(l3
        .kernel_name
        .contains("fused_gate_up_silu_verify_slmILi6ELi4EE"));
    assert_eq!(l3.group_count, GroupCount::new(8, 1, 1));

    // M>=24 prefill SLM
    W4a16Kernels::new(&cat)
        .fused_w4a16_gate_up_silu(&mut sink, b.x, b.qw, b.sc, b.out, 32, 512, 2048)
        .unwrap();
    let l4 = sink.last_launch().unwrap();
    assert!(l4.kernel_name.contains("fused_gate_up_silu_prefill_slmERN"));
    assert_eq!(l4.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l4.group_count, GroupCount::new(8, 1, 1));
    assert_eq!(l4.scalar_i32(3), Some(32));

    // 9..23 DPAS fallback
    W4a16Kernels::new(&cat)
        .fused_w4a16_gate_up_silu(&mut sink, b.x, b.qw, b.sc, b.out, 16, 512, 2048)
        .unwrap();
    let l5 = sink.last_launch().unwrap();
    assert!(l5.kernel_name.contains("fused_gate_up_silu_dpasERN"));
    assert_eq!(l5.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l5.group_count, GroupCount::new(2, 2, 1));
    assert_eq!(sink.launch_count(), 6);

    // Invalid dimensions
    assert_invalid_arg(
        W4a16Kernels::new(&cat)
            .fused_w4a16_gate_up_silu(&mut sink, b.x, b.qw, b.sc, b.out, 0, 512, 2048),
    );
    assert_invalid_arg(
        W4a16Kernels::new(&cat)
            .fused_w4a16_gate_up_silu(&mut sink, b.x, b.qw, b.sc, b.out, 1, 15, 2048),
    );
    assert_invalid_arg(
        W4a16Kernels::new(&cat)
            .fused_w4a16_gate_up_silu(&mut sink, b.x, b.qw, b.sc, b.out, 1, 512, 64),
    );
    assert_eq!(sink.launch_count(), 6);
}

#[test]
fn gdn_chunked_prefill_dispatches_gate_modes_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();

    // Swish with z = Some
    b.gdn_prefill(
        &cat,
        &mut sink,
        Some(b.aux0),
        (16, 4, 8),
        AttnGateType::Swish,
    )
    .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0].kernel_name.contains("AttnGateTypeE1ELb1"));
    assert_eq!(launches[0].group_size, GroupSize::new(32, 1, 1));
    assert_eq!(launches[0].group_count, GroupCount::new(1, 16, 1));
    assert_eq!(launches[0].args.len(), 1);
    let pod0 = launches[0].args[0].as_scalar_bytes().unwrap();
    assert_eq!(pod0.len(), xedeek_l0::GdnChunkedPrefillParams::BYTE_SIZE);
    let kv_ratio_off = core::mem::offset_of!(xedeek_l0::GdnChunkedPrefillParams, kv_ratio);
    let stride_off = core::mem::offset_of!(xedeek_l0::GdnChunkedPrefillParams, qkv_stride);
    let z_off = core::mem::offset_of!(xedeek_l0::GdnChunkedPrefillParams, z);
    assert_eq!(
        i32::from_le_bytes(pod0[kv_ratio_off..kv_ratio_off + 4].try_into().unwrap()),
        2
    );
    assert_eq!(
        u64::from_le_bytes(pod0[stride_off..stride_off + 8].try_into().unwrap()),
        2048
    );
    assert!(launches[1].kernel_name.contains("AttnGateTypeE1ELb1"));
    assert_eq!(launches[1].group_size, GroupSize::new(16, 1, 1));
    assert_eq!(launches[1].group_count, GroupCount::new(8, 1, 1));
    assert_eq!(launches[1].args.len(), 1);
    let pod1 = launches[1].args[0].as_scalar_bytes().unwrap();
    assert_eq!(
        u64::from_le_bytes(pod1[z_off..z_off + 8].try_into().unwrap()),
        b.aux0
    );

    // Sigmoid with z = Some
    b.gdn_prefill(
        &cat,
        &mut sink,
        Some(b.aux0),
        (16, 4, 8),
        AttnGateType::Sigmoid,
    )
    .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0].kernel_name.contains("AttnGateTypeE2ELb1"));
    assert_eq!(launches[1].args.len(), 1);

    // z = None disables gate even when gate_type != None
    b.gdn_prefill(&cat, &mut sink, None, (16, 4, 8), AttnGateType::Swish)
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0].kernel_name.contains("AttnGateTypeE0ELb0"));
    assert_eq!(launches[1].args.len(), 1);
    let pod_ungated = launches[1].args[0].as_scalar_bytes().unwrap();
    assert_eq!(
        u64::from_le_bytes(pod_ungated[z_off..z_off + 8].try_into().unwrap()),
        0
    );

    // Invalid dimensions
    assert_invalid_arg(b.gdn_prefill(&cat, &mut sink, None, (0, 4, 8), AttnGateType::None));
    assert_invalid_arg(b.gdn_prefill(&cat, &mut sink, None, (16, 4, 6), AttnGateType::None));
    assert_eq!(sink.launch_count(), 0);
}

#[test]
fn gqa_prefill_256_dispatches_gate_variants_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();

    // Ungated
    b.gqa_prefill(&cat, &mut sink, None, (40, 128, 16, 4), AttnGateType::None)
        .unwrap();
    let l0 = sink.last_launch().unwrap();
    assert!(l0.kernel_name.contains("AttnGateTypeE0ELb0"));
    assert_eq!(l0.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l0.group_count, GroupCount::new(32, 1, 1));
    assert_eq!(l0.args.len(), 13);
    assert_eq!(l0.scalar_i32(0), Some(2));
    assert_eq!(l0.scalar_i32(1), Some(4));
    assert_eq!(l0.device_ptr(12), Some(b.out));

    // Sigmoid gated
    b.gqa_prefill(
        &cat,
        &mut sink,
        Some(b.aux4),
        (32, 0, 16, 4),
        AttnGateType::Sigmoid,
    )
    .unwrap();
    let l1 = sink.last_launch().unwrap();
    assert!(l1.kernel_name.contains("AttnGateTypeE2ELb1"));
    assert_eq!(l1.args.len(), 14);
    assert_eq!(l1.device_ptr(12), Some(b.aux4));
    assert_eq!(l1.device_ptr(13), Some(b.out));

    // Swish gated
    b.gqa_prefill(
        &cat,
        &mut sink,
        Some(b.aux4),
        (16, 0, 8, 2),
        AttnGateType::Swish,
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("AttnGateTypeE1ELb1"));

    // Invalid dimensions
    assert_invalid_arg(b.gqa_prefill(&cat, &mut sink, None, (0, 0, 8, 2), AttnGateType::None));
    assert_invalid_arg(b.gqa_prefill(&cat, &mut sink, None, (16, 0, 10, 4), AttnGateType::None));
    assert_eq!(sink.launch_count(), 3);
}

#[test]
fn gdn_ab_proj_f16_dispatches_k40_chunking_k16_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();

    // hidden % 1280 == 0 -> k_local=40, m=10 splits into cm=8 + cm=2
    GdnKernels::new(&cat)
        .gdn_ab_proj_f16(&mut sink, b.x, b.qw, b.sc, b.out, b.aux0, 16, 2560, 10)
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("gdn_ab_proj_f16_implILi8ELi40EE"));
    assert_eq!(launches[0].group_size, GroupSize::new(40, 1, 1));
    assert_eq!(launches[0].group_count, GroupCount::new(1, 16, 1));
    assert_eq!(launches[0].scalar_i32(3), Some(80));
    assert_eq!(launches[0].device_ptr(4), Some(b.x));
    assert_eq!(launches[0].scalar_i32(5), Some(16));
    assert!(launches[1]
        .kernel_name
        .contains("gdn_ab_proj_f16_implILi2ELi40EE"));
    assert_eq!(launches[1].device_ptr(4), Some(b.x + 8 * 2560 * 2));
    assert_eq!(launches[1].device_ptr(6), Some(b.out + 8 * 16 * 2));
    assert_eq!(launches[1].device_ptr(7), Some(b.aux0 + 8 * 16 * 2));

    // hidden % 1280 != 0, m=1 -> k_local=16, no hidden/32 or num_v_heads scalars
    GdnKernels::new(&cat)
        .gdn_ab_proj_f16(&mut sink, b.x, b.qw, b.sc, b.out, b.aux0, 8, 1024, 1)
        .unwrap();
    let l = sink.last_launch().unwrap();
    assert!(l.kernel_name.contains("gdn_ab_proj_f16_implILi1ELi16EE"));
    assert_eq!(l.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l.args.len(), 6);

    // Invalid dimensions
    assert_invalid_arg(
        GdnKernels::new(&cat)
            .gdn_ab_proj_f16(&mut sink, b.x, b.qw, b.sc, b.out, b.aux0, 0, 1024, 1),
    );
    assert_invalid_arg(
        GdnKernels::new(&cat).gdn_ab_proj_f16(&mut sink, b.x, b.qw, b.sc, b.out, b.aux0, 8, 30, 1),
    );
    assert_invalid_arg(
        GdnKernels::new(&cat)
            .gdn_ab_proj_f16(&mut sink, b.x, b.qw, b.sc, b.out, b.aux0, 8, 1024, 0),
    );
    assert_eq!(sink.launch_count(), 1);
}

#[test]
fn moe_w4a16_gate_up_swiglu_dispatches_sk_softcap_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();

    // Auto sk=8, no softcap
    MoeKernels::new(&cat)
        .moe_w4a16_gate_up_swiglu(
            &mut sink, b.x, b.qw, b.sc, b.meta0, b.out, 4, 256, 2048, 0.0, 0.0, 0,
        )
        .unwrap();
    let l0 = sink.last_launch().unwrap();
    assert!(l0.kernel_name.contains("moe_gate_up_swiglu_implILi8ELb0EE"));
    assert_eq!(l0.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l0.group_count, GroupCount::new(32, 1, 1));
    assert_eq!(l0.args.len(), 1);
    assert_eq!(
        l0.args[0].as_scalar_bytes().unwrap().len(),
        xedeek_l0::MoeM1GateUpParams::BYTE_SIZE
    );

    // Explicit sk=4, with softcap
    MoeKernels::new(&cat)
        .moe_w4a16_gate_up_swiglu(
            &mut sink, b.x, b.qw, b.sc, b.meta0, b.out, 2, 256, 512, 7.0, 7.0, 4,
        )
        .unwrap();
    let l1 = sink.last_launch().unwrap();
    assert!(l1.kernel_name.contains("moe_gate_up_swiglu_implILi4ELb1EE"));
    assert_eq!(l1.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l1.group_count, GroupCount::new(8, 1, 1));
    assert_eq!(l1.args.len(), 1);
    let pod1 = l1.args[0].as_scalar_bytes().unwrap();
    let p0_off = core::mem::offset_of!(xedeek_l0::MoeM1GateUpParams, act_p0);
    assert_eq!(
        f32::from_le_bytes(pod1[p0_off..p0_off + 4].try_into().unwrap()),
        7.0
    );

    // Auto sk=1 (num_kg=3)
    MoeKernels::new(&cat)
        .moe_w4a16_gate_up_swiglu(
            &mut sink, b.x, b.qw, b.sc, b.meta0, b.out, 2, 256, 384, 0.0, 0.0, 0,
        )
        .unwrap();
    let l2 = sink.last_launch().unwrap();
    assert!(l2.kernel_name.contains("moe_gate_up_swiglu_implILi1ELb0EE"));
    assert_eq!(l2.group_size, GroupSize::new(32, 1, 1));
    assert_eq!(l2.group_count, GroupCount::new(1, 1, 1));

    // Invalid dimensions
    assert_invalid_arg(MoeKernels::new(&cat).moe_w4a16_gate_up_swiglu(
        &mut sink, b.x, b.qw, b.sc, b.meta0, b.out, 0, 256, 2048, 0.0, 0.0, 0,
    ));
    assert_invalid_arg(MoeKernels::new(&cat).moe_w4a16_gate_up_swiglu(
        &mut sink, b.x, b.qw, b.sc, b.meta0, b.out, 2, 12, 2048, 0.0, 0.0, 0,
    ));
    assert_invalid_arg(MoeKernels::new(&cat).moe_w4a16_gate_up_swiglu(
        &mut sink, b.x, b.qw, b.sc, b.meta0, b.out, 2, 256, 64, 0.0, 0.0, 0,
    ));
    assert_eq!(sink.launch_count(), 3);
}

#[test]
fn moe_gate_up_swiglu_grouped_dispatches_w4_w3_sk_xmx_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();

    // num_groups <= 0 is a no-op
    MoeKernels::new(&cat)
        .moe_gate_up_swiglu_grouped(
            &mut sink, false, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.out, 0, 256,
            2048, 0.0, 0.0,
        )
        .unwrap();
    assert_eq!(sink.launch_count(), 0);

    // W4A16 sk=8, sk=4, sk=1, and XMX (num_groups > 128)
    MoeKernels::new(&cat)
        .moe_gate_up_swiglu_grouped(
            &mut sink, false, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.out, 4, 256,
            2048, 0.0, 0.0,
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("moe_gate_up_swiglu_grouped_implILi8ELb0EE"));

    MoeKernels::new(&cat)
        .moe_gate_up_swiglu_grouped(
            &mut sink, false, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.out, 4, 256,
            512, 7.0, 7.0,
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("moe_gate_up_swiglu_grouped_implILi4ELb1EE"));

    MoeKernels::new(&cat)
        .moe_gate_up_swiglu_grouped(
            &mut sink, false, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.out, 4, 256,
            384, 0.0, 0.0,
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("moe_gate_up_swiglu_grouped_implILi1ELb0EE"));

    MoeKernels::new(&cat)
        .moe_gate_up_swiglu_grouped(
            &mut sink, false, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.out, 130, 256,
            2048, 0.0, 0.0,
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("moe_w4a16_gate_up_swiglu_xmx_implILb0EE"));

    // W3A16 sk=8 (unified MoeGroupedGateUpParams POD payload), sk=4, and XMX
    b.moe_gu_grp(&cat, &mut sink, true, (4, 256, 1024), 7.0)
        .unwrap();
    let w3_cap = sink.last_launch().unwrap();
    assert!(w3_cap
        .kernel_name
        .contains("moe_w3a16_gate_up_swiglu_grouped_implILi8ELb1EE"));
    assert_eq!(w3_cap.args.len(), 1);
    let pod = w3_cap.args[0].as_scalar_bytes().unwrap();
    assert_eq!(pod.len(), xedeek_l0::MoeGroupedGateUpParams::BYTE_SIZE);
    let out_off = core::mem::offset_of!(xedeek_l0::MoeGroupedGateUpParams, out_mid);
    let inter_off = core::mem::offset_of!(xedeek_l0::MoeGroupedGateUpParams, inter);
    let p0_off = core::mem::offset_of!(xedeek_l0::MoeGroupedGateUpParams, act_p0);
    let p1_off = core::mem::offset_of!(xedeek_l0::MoeGroupedGateUpParams, act_p1);
    assert_eq!(
        u64::from_le_bytes(pod[out_off..out_off + 8].try_into().unwrap()),
        b.out
    );
    assert_eq!(
        i32::from_le_bytes(pod[inter_off..inter_off + 4].try_into().unwrap()),
        256
    );
    assert_eq!(
        f32::from_le_bytes(pod[p0_off..p0_off + 4].try_into().unwrap()),
        7.0
    );
    assert_eq!(
        f32::from_le_bytes(pod[p1_off..p1_off + 4].try_into().unwrap()),
        7.0
    );

    b.moe_gu_grp(&cat, &mut sink, true, (4, 256, 256), 0.0)
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("moe_w3a16_gate_up_swiglu_grouped_implILi4ELb0EE"));

    b.moe_gu_grp(&cat, &mut sink, true, (130, 256, 1024), 7.0)
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("moe_w3a16_gate_up_swiglu_xmx_implILb1EE"));

    // Invalid dimensions
    assert_invalid_arg(MoeKernels::new(&cat).moe_gate_up_swiglu_grouped(
        &mut sink, false, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.out, 4, 12, 2048,
        0.0, 0.0,
    ));
    assert_invalid_arg(MoeKernels::new(&cat).moe_gate_up_swiglu_grouped(
        &mut sink, false, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.out, 4, 256, 64,
        0.0, 0.0,
    ));
    assert_invalid_arg(MoeKernels::new(&cat).moe_gate_up_swiglu_grouped(
        &mut sink, true, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.out, 4, 256, 32,
        0.0, 0.0,
    ));
    assert_eq!(sink.launch_count(), 7);
}

#[test]
fn moe_down_grouped_accum_dispatches_stage1_stage2_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();

    // W4A16 m=4 (sk=4) + stage2 vec64
    MoeKernels::new(&cat)
        .moe_down_grouped_accum(
            &mut sink,
            false,
            b.x,
            b.qw,
            b.sc,
            b.meta0,
            b.meta1,
            b.meta2,
            b.meta3,
            b.meta4,
            b.meta5,
            b.aux0,
            b.out,
            4,
            8,
            6,
            2048,
            1024,
            Some(b.aux1),
        )
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("moe_w4a16_down_grouped_stage1ILi4EE"));
    assert!(launches[1]
        .kernel_name
        .contains("moe_w4a16_down_reduce_stage2ERN_E_"));
    assert_eq!(launches[1].device_ptr(6), Some(b.aux1));

    // W4A16 m=4 (sk=5, inter=640) + stage2 vec16 (hidden=80)
    MoeKernels::new(&cat)
        .moe_down_grouped_accum(
            &mut sink, false, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.meta4,
            b.meta5, b.aux0, b.out, 4, 8, 3, 80, 640, None,
        )
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("moe_w4a16_down_grouped_stage1ILi5EE"));
    assert_eq!(launches[0].group_size, GroupSize::new(20, 1, 1));
    assert!(launches[1]
        .kernel_name
        .contains("moe_w4a16_down_reduce_stage2ERN_E0_"));

    // W3A16 m=16 (XMX stage1) + stage2 vec64
    MoeKernels::new(&cat)
        .moe_down_grouped_accum(
            &mut sink,
            true,
            b.x,
            b.qw,
            b.sc,
            b.meta0,
            b.meta1,
            b.meta2,
            b.meta3,
            b.meta4,
            b.meta5,
            b.aux0,
            b.out,
            16,
            8,
            12,
            2048,
            512,
            Some(b.aux1),
        )
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("moe_w3a16_down_grouped_xmx_stage1ERN"));
    assert!(launches[1]
        .kernel_name
        .contains("moe_w3a16_down_reduce_stage2ERN_E_"));
    assert_eq!(launches[1].group_size, GroupSize::new(8, 1, 1));
    assert_eq!(launches[1].group_count, GroupCount::new(4, 16, 1));

    // Invalid dimensions
    assert_invalid_arg(MoeKernels::new(&cat).moe_down_grouped_accum(
        &mut sink, false, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.meta4, b.meta5,
        b.aux0, b.out, 0, 8, 6, 2048, 1024, None,
    ));
    assert_invalid_arg(MoeKernels::new(&cat).moe_down_grouped_accum(
        &mut sink, false, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.meta4, b.meta5,
        b.aux0, b.out, 4, 8, 6, 2048, 64, None,
    ));
    assert_invalid_arg(MoeKernels::new(&cat).moe_down_grouped_accum(
        &mut sink, true, b.x, b.qw, b.sc, b.meta0, b.meta1, b.meta2, b.meta3, b.meta4, b.meta5,
        b.aux0, b.out, 4, 8, 6, 12, 512, None,
    ));
    assert_eq!(sink.launch_count(), 0);
}

#[test]
fn moe_w4a16_down_grouped_accum_hc_inject_covers_shared_dn_and_guards() {
    let (cat, mut sink, b) = setup_mock();
    let sh_dn = Some((b.aux3, b.aux4, b.aux5));

    // M=2..4 fast path with folded shared_dn
    b.moe_hc_inject(
        &cat,
        &mut sink,
        (3, 6, 2048, 512),
        (None, Some(b.aux2), sh_dn),
    )
    .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 1);
    assert!(launches[0]
        .kernel_name
        .contains("moe_w4a16_down_mb_hc_inject_orderedILi3E"));

    // M=1 with shared_dn -> stage1 + stage2_hc_inject_shared_dn
    b.moe_hc_inject(
        &cat,
        &mut sink,
        (1, 4, 2048, 512),
        (None, Some(b.aux2), sh_dn),
    )
    .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("moe_w4a16_down_grouped_stage1"));
    assert!(launches[1]
        .kernel_name
        .contains("moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_impl"));

    // M=16 without shared_dn -> XMX stage1 + stage2_hc_inject
    b.moe_hc_inject(
        &cat,
        &mut sink,
        (16, 10, 2048, 512),
        (Some(b.aux6), Some(b.aux2), None),
    )
    .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("moe_w4a16_down_grouped_xmx_stage1ERN"));
    assert!(launches[1]
        .kernel_name
        .contains("moe_w4a16_down_reduce_stage2_hc_inject_implILi64ELi8EE"));

    // Invalid dimensions
    assert_invalid_arg(b.moe_hc_inject(&cat, &mut sink, (0, 4, 2048, 512), (None, None, None)));
    assert_invalid_arg(b.moe_hc_inject(&cat, &mut sink, (1, 4, 2048, 64), (None, None, None)));
    assert_eq!(sink.launch_count(), 0);
}

#[test]
fn moe_router_stage1_with_shared_gu_dispatches_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();
    let sh = SharedGuFusedArgs {
        qw: b.qw,
        sc: b.sc,
        out_mid: b.aux0,
        sh_inter: 256,
    };

    // m=1 -> 13 args (no trailing sh_inter)
    MoeKernels::new(&cat)
        .moe_router_stage1_with_shared_gu(&mut sink, b.x, b.aux1, None, b.out, 128, 2048, sh, 1)
        .unwrap();
    let l0 = sink.last_launch().unwrap();
    assert!(l0
        .kernel_name
        .contains("moe_router_stage1_with_shared_gu_implILi1EE"));
    assert_eq!(l0.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l0.group_count, GroupCount::new(48, 1, 1));
    assert_eq!(l0.args.len(), 13);

    // m=4 with router_bias -> 14 args (trailing sh_inter)
    MoeKernels::new(&cat)
        .moe_router_stage1_with_shared_gu(
            &mut sink,
            b.x,
            b.aux1,
            Some(b.aux2),
            b.out,
            128,
            2048,
            sh,
            4,
        )
        .unwrap();
    let l1 = sink.last_launch().unwrap();
    assert!(l1
        .kernel_name
        .contains("moe_router_stage1_with_shared_gu_implILi4EE"));
    assert_eq!(l1.args.len(), 14);
    assert_eq!(l1.device_ptr(7), Some(b.aux2));
    assert_eq!(l1.scalar_i32(13), Some(256));

    // Invalid dimensions
    assert_invalid_arg(
        MoeKernels::new(&cat).moe_router_stage1_with_shared_gu(
            &mut sink, b.x, b.aux1, None, b.out, 128, 2048, sh, 0,
        ),
    );
    assert_invalid_arg(
        MoeKernels::new(&cat).moe_router_stage1_with_shared_gu(
            &mut sink, b.x, b.aux1, None, b.out, 128, 2048, sh, 5,
        ),
    );
    assert_invalid_arg(
        MoeKernels::new(&cat).moe_router_stage1_with_shared_gu(
            &mut sink, b.x, b.aux1, None, b.out, 513, 2048, sh, 1,
        ),
    );
    assert_invalid_arg(
        MoeKernels::new(&cat)
            .moe_router_stage1_with_shared_gu(&mut sink, b.x, b.aux1, None, b.out, 128, 64, sh, 1),
    );
    assert_eq!(sink.launch_count(), 2);
}

#[test]
fn moe_router_512_topk_with_hot_pack_dispatches_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();

    // M=1, E<=256, fused shared_gu + shared HC post
    b.router_hot_full(&cat, &mut sink, (128, 2048, 8, 1))
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("moe_router_stage1_shared_gu_gate_m1ERN"));
    assert!(launches[1]
        .kernel_name
        .contains("moe_router_stage2_fast_256_m1ERN"));
    assert_eq!(launches[1].group_count, GroupCount::new(2, 1, 1));

    // M=1, E=512, plain stage1 + fast_512 stage2
    b.router_hot_plain(&cat, &mut sink, (512, 2048, 8, 1), None)
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("moe_router_512_topk_implILi1EE_nd_itemILi1EEEE_"));
    assert!(launches[1]
        .kernel_name
        .contains("moe_router_stage2_fast_512_m1ERN"));

    // M=4 multi-token stage2
    b.router_hot_plain(&cat, &mut sink, (256, 2048, 8, 4), Some(b.sh_args()))
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("moe_router_stage1_with_shared_gu_implILi4EE"));
    assert!(launches[1]
        .kernel_name
        .contains("moe_router_512_topk_implILi4EE_nd_itemILi1EEEE0_"));
    assert_eq!(launches[1].group_count, GroupCount::new(4, 1, 1));

    // Invalid dimensions
    assert_invalid_arg(b.router_hot_plain(&cat, &mut sink, (256, 2048, 8, 9), None));
    assert_invalid_arg(b.router_hot_plain(&cat, &mut sink, (4, 2048, 8, 1), None));
    assert_eq!(sink.launch_count(), 0);
}

#[test]
fn moe_router_512_topk_mb_with_batch_meta_dispatches_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();
    let sh = SharedGuFusedArgs {
        qw: b.qw,
        sc: b.sc,
        out_mid: b.aux0,
        sh_inter: 256,
    };

    // M=2 with shared_gu + shared HC post
    MoeKernels::new(&cat)
        .moe_router_512_topk_mb_with_batch_meta(
            &mut sink,
            b.x,
            b.aux1,
            None,
            b.aux3,
            b.meta0,
            b.meta1,
            Some(b.meta2),
            256,
            2048,
            8,
            true,
            true,
            1.0,
            0.0,
            8,
            Some(b.aux4),
            Some(b.aux5),
            Some(b.aux6),
            true,
            b.meta3,
            b.meta4,
            Some(sh),
            2,
        )
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("moe_router_stage1_with_shared_gu_implILi2EE"));
    assert!(launches[1]
        .kernel_name
        .contains("moe_router_512_topk_m2_stage2_metaERN"));
    assert_eq!(launches[1].group_size, GroupSize::new(32, 1, 1));
    assert_eq!(launches[1].group_count, GroupCount::new(2, 1, 1));
    assert_eq!(launches[1].args.len(), 1);
    let pod_m2 = launches[1].args[0].as_scalar_bytes().unwrap();
    assert_eq!(
        pod_m2.len(),
        xedeek_l0::MoeRouter512Stage2MetaParams::BYTE_SIZE
    );
    assert_eq!(
        u64::from_le_bytes(pod_m2[16..24].try_into().unwrap()),
        b.meta0
    );
    assert_eq!(
        u64::from_le_bytes(pod_m2[72..80].try_into().unwrap()),
        b.meta4
    );

    // M=3 without shared_gu
    MoeKernels::new(&cat)
        .moe_router_512_topk_mb_with_batch_meta(
            &mut sink, b.x, b.aux1, None, b.aux3, b.meta0, b.meta1, None, 256, 2048, 8, false,
            true, 1.0, 0.0, 8, None, None, None, false, b.meta3, b.meta4, None, 3,
        )
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("moe_router_512_topk_implILi3EE"));
    assert!(launches[1]
        .kernel_name
        .contains("moe_router_512_topk_mb_stage2_meta_implILi3EE"));
    assert_eq!(launches[1].group_size, GroupSize::new(64, 1, 1));
    assert_eq!(launches[1].group_count, GroupCount::new(1, 1, 1));
    assert_eq!(launches[1].args.len(), 1);
    let pod_m3 = launches[1].args[0].as_scalar_bytes().unwrap();
    assert_eq!(
        pod_m3.len(),
        xedeek_l0::MoeRouter512Stage2MetaParams::BYTE_SIZE
    );
    assert_eq!(u32::from_le_bytes(pod_m3[96..100].try_into().unwrap()), 0);
    assert_eq!(
        u64::from_le_bytes(pod_m3[16..24].try_into().unwrap()),
        b.meta0
    );

    // Invalid dimensions (m=1, m=5, hidden%32 != 0)
    assert_invalid_arg(
        MoeKernels::new(&cat).moe_router_512_topk_mb_with_batch_meta(
            &mut sink, b.x, b.aux1, None, b.aux3, b.meta0, b.meta1, None, 256, 2048, 8, false,
            true, 1.0, 0.0, 8, None, None, None, false, b.meta3, b.meta4, None, 1,
        ),
    );
    assert_invalid_arg(
        MoeKernels::new(&cat).moe_router_512_topk_mb_with_batch_meta(
            &mut sink, b.x, b.aux1, None, b.aux3, b.meta0, b.meta1, None, 256, 2048, 8, false,
            true, 1.0, 0.0, 8, None, None, None, false, b.meta3, b.meta4, None, 5,
        ),
    );
    assert_invalid_arg(
        MoeKernels::new(&cat).moe_router_512_topk_mb_with_batch_meta(
            &mut sink, b.x, b.aux1, None, b.aux3, b.meta0, b.meta1, None, 256, 16, 8, false, true,
            1.0, 0.0, 8, None, None, None, false, b.meta3, b.meta4, None, 2,
        ),
    );
    assert_eq!(sink.launch_count(), 0);
}

#[test]
fn moe_router_512_topk_prefill_dispatches_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();

    // With shared HC post (m=16 -> n_m_tiles=2, stage2 grid = 16 + 2 = 18)
    MoeKernels::new(&cat)
        .moe_router_512_topk_prefill(
            &mut sink,
            b.x,
            b.aux1,
            Some(b.aux2),
            b.aux3,
            b.meta0,
            b.meta1,
            Some(b.meta2),
            128,
            2048,
            8,
            true,
            true,
            1.0,
            0.0,
            8,
            Some(b.aux4),
            Some(b.aux5),
            Some(b.aux6),
            16,
            true,
        )
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert!(launches[0]
        .kernel_name
        .contains("moe_router_512_topk_prefill_nd_itemILi2E"));
    assert_eq!(launches[0].group_size, GroupSize::new(32, 1, 1));
    assert_eq!(launches[0].group_count, GroupCount::new(16, 2, 1));
    assert!(launches[1]
        .kernel_name
        .contains("moe_router_512_topk_prefill_nd_itemILi1E"));
    assert_eq!(launches[1].group_size, GroupSize::new(16, 1, 1));
    assert_eq!(launches[1].group_count, GroupCount::new(18, 1, 1));

    // Without shared HC post (m=10 -> stage2 grid = 10)
    MoeKernels::new(&cat)
        .moe_router_512_topk_prefill(
            &mut sink, b.x, b.aux1, None, b.aux3, b.meta0, b.meta1, None, 64, 1024, 4, false,
            false, 1.0, 0.0, 4, None, None, None, 10, false,
        )
        .unwrap();
    let launches = sink.take_launches();
    assert_eq!(launches.len(), 2);
    assert_eq!(launches[1].group_count, GroupCount::new(10, 1, 1));

    // Invalid dimensions
    assert_invalid_arg(MoeKernels::new(&cat).moe_router_512_topk_prefill(
        &mut sink, b.x, b.aux1, None, b.aux3, b.meta0, b.meta1, None, 128, 2048, 8, false, true,
        1.0, 0.0, 8, None, None, None, 0, false,
    ));
    assert_invalid_arg(MoeKernels::new(&cat).moe_router_512_topk_prefill(
        &mut sink, b.x, b.aux1, None, b.aux3, b.meta0, b.meta1, None, 128, 2048, 8, false, true,
        1.0, 0.0, 8, None, None, None, 513, false,
    ));
    assert_invalid_arg(MoeKernels::new(&cat).moe_router_512_topk_prefill(
        &mut sink, b.x, b.aux1, None, b.aux3, b.meta0, b.meta1, None, 128, 16, 8, false, true, 1.0,
        0.0, 8, None, None, None, 16, false,
    ));
    assert_eq!(sink.launch_count(), 0);
}

#[test]
fn moe_w3a16_down_accum_dispatches_sk_tiers_and_rejects_bad_dims() {
    let (cat, mut sink, b) = setup_mock();

    // Auto sk=2 (inter=256 -> num_kg=4) with residual_add
    MoeKernels::new(&cat)
        .moe_w3a16_down_accum(
            &mut sink,
            b.x,
            b.qw,
            b.sc,
            b.meta0,
            b.meta1,
            b.out,
            8,
            2048,
            256,
            Some(b.aux0),
            0,
        )
        .unwrap();
    let l0 = sink.last_launch().unwrap();
    assert!(l0.kernel_name.contains("moe_w3a16_down_accum_implILi2EE"));
    assert_eq!(l0.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l0.group_count, GroupCount::new(128, 1, 1));
    assert_eq!(l0.args.len(), 1);
    let pod0 = l0.args[0].as_scalar_bytes().unwrap();
    assert_eq!(pod0.len(), xedeek_l0::MoeM1DownAccumParams::BYTE_SIZE);
    let res_off = core::mem::offset_of!(xedeek_l0::MoeM1DownAccumParams, residual_add);
    assert_eq!(
        u64::from_le_bytes(pod0[res_off..res_off + 8].try_into().unwrap()),
        b.aux0
    );

    // Auto sk=1 (inter=192 -> num_kg=3), residual_add=None
    MoeKernels::new(&cat)
        .moe_w3a16_down_accum(
            &mut sink, b.x, b.qw, b.sc, b.meta0, b.meta1, b.out, 4, 2048, 192, None, 0,
        )
        .unwrap();
    let l1 = sink.last_launch().unwrap();
    assert!(l1.kernel_name.contains("moe_w3a16_down_accum_implILi1EE"));
    assert_eq!(l1.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(l1.group_count, GroupCount::new(64, 1, 1));
    assert_eq!(l1.args.len(), 1);
    let pod1 = l1.args[0].as_scalar_bytes().unwrap();
    assert_eq!(
        u64::from_le_bytes(pod1[res_off..res_off + 8].try_into().unwrap()),
        0
    );

    // Explicit sk=4
    MoeKernels::new(&cat)
        .moe_w3a16_down_accum(
            &mut sink, b.x, b.qw, b.sc, b.meta0, b.meta1, b.out, 8, 2048, 256, None, 4,
        )
        .unwrap();
    let l2 = sink.last_launch().unwrap();
    assert!(l2.kernel_name.contains("moe_w3a16_down_accum_implILi4EE"));
    assert_eq!(l2.group_size, GroupSize::new(32, 1, 1));
    assert_eq!(l2.group_count, GroupCount::new(128, 1, 1));

    // Invalid dimensions
    assert_invalid_arg(MoeKernels::new(&cat).moe_w3a16_down_accum(
        &mut sink, b.x, b.qw, b.sc, b.meta0, b.meta1, b.out, 0, 2048, 256, None, 0,
    ));
    assert_invalid_arg(MoeKernels::new(&cat).moe_w3a16_down_accum(
        &mut sink, b.x, b.qw, b.sc, b.meta0, b.meta1, b.out, 8, 12, 256, None, 0,
    ));
    assert_invalid_arg(MoeKernels::new(&cat).moe_w3a16_down_accum(
        &mut sink, b.x, b.qw, b.sc, b.meta0, b.meta1, b.out, 8, 2048, 32, None, 0,
    ));
    assert_eq!(sink.launch_count(), 3);
}

fn validate_dense_and_attn_ze_info(
    cat: &KernelCatalog,
    sink: &mut RecordingComputeSink,
    b: &TestBufs,
) {
    W4a16Kernels::new(cat)
        .fused_w4a16_gate_up_silu(sink, b.x, b.qw, b.sc, b.out, 1, 512, 2048)
        .unwrap();
    W4a16Kernels::new(cat)
        .fused_w4a16_gate_up_silu(sink, b.x, b.qw, b.sc, b.out, 1, 1024, 1024)
        .unwrap();
    W4a16Kernels::new(cat)
        .fused_w4a16_gate_up_silu(sink, b.x, b.qw, b.sc, b.out, 2, 512, 2048)
        .unwrap();
    W4a16Kernels::new(cat)
        .fused_w4a16_gate_up_silu(sink, b.x, b.qw, b.sc, b.out, 4, 1024, 2048)
        .unwrap();
    W4a16Kernels::new(cat)
        .fused_w4a16_gate_up_silu(sink, b.x, b.qw, b.sc, b.out, 6, 512, 512)
        .unwrap();
    W4a16Kernels::new(cat)
        .fused_w4a16_gate_up_silu(sink, b.x, b.qw, b.sc, b.out, 32, 512, 2048)
        .unwrap();
    W4a16Kernels::new(cat)
        .fused_w4a16_gate_up_silu(sink, b.x, b.qw, b.sc, b.out, 16, 512, 2048)
        .unwrap();

    b.gdn_prefill(cat, sink, Some(b.aux0), (16, 4, 8), AttnGateType::Swish)
        .unwrap();
    b.gdn_prefill(cat, sink, Some(b.aux0), (16, 4, 8), AttnGateType::Sigmoid)
        .unwrap();
    b.gdn_prefill(cat, sink, None, (16, 4, 8), AttnGateType::None)
        .unwrap();

    b.gqa_prefill(
        cat,
        sink,
        Some(b.aux4),
        (32, 0, 16, 4),
        AttnGateType::Sigmoid,
    )
    .unwrap();
    b.gqa_prefill(cat, sink, Some(b.aux4), (32, 0, 16, 4), AttnGateType::Swish)
        .unwrap();
    b.gqa_prefill(cat, sink, None, (32, 0, 16, 4), AttnGateType::None)
        .unwrap();

    GdnKernels::new(cat)
        .gdn_ab_proj_f16(sink, b.x, b.qw, b.sc, b.out, b.aux0, 16, 2560, 10)
        .unwrap();
    GdnKernels::new(cat)
        .gdn_ab_proj_f16(sink, b.x, b.qw, b.sc, b.out, b.aux0, 16, 2560, 1)
        .unwrap();
    GdnKernels::new(cat)
        .gdn_ab_proj_f16(sink, b.x, b.qw, b.sc, b.out, b.aux0, 8, 1024, 1)
        .unwrap();
    GdnKernels::new(cat)
        .gdn_ab_proj_f16(sink, b.x, b.qw, b.sc, b.out, b.aux0, 8, 1024, 4)
        .unwrap();
}

fn validate_moe_gate_up_ze_info(
    cat: &KernelCatalog,
    sink: &mut RecordingComputeSink,
    b: &TestBufs,
) {
    MoeKernels::new(cat)
        .moe_w4a16_gate_up_swiglu(
            sink, b.x, b.qw, b.sc, b.meta0, b.out, 4, 256, 2048, 0.0, 0.0, 0,
        )
        .unwrap();
    MoeKernels::new(cat)
        .moe_w4a16_gate_up_swiglu(
            sink, b.x, b.qw, b.sc, b.meta0, b.out, 2, 256, 512, 7.0, 7.0, 4,
        )
        .unwrap();
    MoeKernels::new(cat)
        .moe_w4a16_gate_up_swiglu(
            sink, b.x, b.qw, b.sc, b.meta0, b.out, 2, 256, 384, 7.0, 7.0, 0,
        )
        .unwrap();

    b.moe_gu_grp(cat, sink, false, (4, 256, 2048), 0.0).unwrap();
    b.moe_gu_grp(cat, sink, false, (4, 256, 2048), 7.0).unwrap();
    b.moe_gu_grp(cat, sink, false, (4, 256, 512), 7.0).unwrap();
    b.moe_gu_grp(cat, sink, false, (4, 256, 384), 0.0).unwrap();
    b.moe_gu_grp(cat, sink, false, (4, 256, 384), 7.0).unwrap();
    b.moe_gu_grp(cat, sink, false, (130, 256, 2048), 0.0)
        .unwrap();
    b.moe_gu_grp(cat, sink, false, (130, 256, 2048), 7.0)
        .unwrap();

    b.moe_gu_grp(cat, sink, true, (4, 256, 1024), 0.0).unwrap();
    b.moe_gu_grp(cat, sink, true, (4, 256, 1024), 7.0).unwrap();
    b.moe_gu_grp(cat, sink, true, (4, 256, 256), 0.0).unwrap();
    b.moe_gu_grp(cat, sink, true, (4, 256, 256), 7.0).unwrap();
    b.moe_gu_grp(cat, sink, true, (4, 256, 192), 0.0).unwrap();
    b.moe_gu_grp(cat, sink, true, (4, 256, 192), 7.0).unwrap();
    b.moe_gu_grp(cat, sink, true, (130, 256, 1024), 0.0)
        .unwrap();
    b.moe_gu_grp(cat, sink, true, (130, 256, 1024), 7.0)
        .unwrap();
}

fn validate_moe_down_ze_info(cat: &KernelCatalog, sink: &mut RecordingComputeSink, b: &TestBufs) {
    let sh_dn = Some((b.aux3, b.aux4, b.aux5));
    b.moe_dn_grp(cat, sink, false, (4, 6, 2048, 1024), Some(b.aux1))
        .unwrap();
    b.moe_dn_grp(cat, sink, false, (4, 3, 80, 640), None)
        .unwrap();
    b.moe_dn_grp(cat, sink, false, (4, 3, 2048, 512), None)
        .unwrap();
    b.moe_dn_grp(cat, sink, false, (4, 3, 2048, 256), None)
        .unwrap();
    b.moe_dn_grp(cat, sink, false, (16, 12, 2048, 1024), None)
        .unwrap();
    b.moe_dn_grp(cat, sink, true, (4, 6, 2048, 512), Some(b.aux1))
        .unwrap();
    b.moe_dn_grp(cat, sink, true, (16, 12, 80, 512), None)
        .unwrap();

    b.moe_hc_inject(cat, sink, (2, 6, 2048, 512), (None, Some(b.aux2), sh_dn))
        .unwrap();
    b.moe_hc_inject(cat, sink, (3, 6, 2048, 512), (None, Some(b.aux2), sh_dn))
        .unwrap();
    b.moe_hc_inject(cat, sink, (1, 4, 2048, 512), (None, Some(b.aux2), sh_dn))
        .unwrap();
    b.moe_hc_inject(
        cat,
        sink,
        (16, 10, 2048, 512),
        (Some(b.aux6), Some(b.aux2), None),
    )
    .unwrap();

    MoeKernels::new(cat)
        .moe_w3a16_down_accum(
            sink,
            b.x,
            b.qw,
            b.sc,
            b.meta0,
            b.meta1,
            b.out,
            8,
            2048,
            256,
            Some(b.aux0),
            0,
        )
        .unwrap();
    MoeKernels::new(cat)
        .moe_w3a16_down_accum(
            sink, b.x, b.qw, b.sc, b.meta0, b.meta1, b.out, 4, 2048, 192, None, 0,
        )
        .unwrap();
    MoeKernels::new(cat)
        .moe_w3a16_down_accum(
            sink, b.x, b.qw, b.sc, b.meta0, b.meta1, b.out, 8, 2048, 256, None, 4,
        )
        .unwrap();
}

fn validate_moe_router_ze_info(cat: &KernelCatalog, sink: &mut RecordingComputeSink, b: &TestBufs) {
    let sh = b.sh_args();
    MoeKernels::new(cat)
        .moe_router_stage1_with_shared_gu(sink, b.x, b.aux1, None, b.out, 128, 2048, sh, 1)
        .unwrap();
    MoeKernels::new(cat)
        .moe_router_stage1_with_shared_gu(sink, b.x, b.aux1, Some(b.aux2), b.out, 128, 2048, sh, 4)
        .unwrap();

    b.router_hot_full(cat, sink, (128, 2048, 8, 1)).unwrap();
    b.router_hot_plain(cat, sink, (512, 2048, 8, 1), None)
        .unwrap();
    b.router_hot_plain(cat, sink, (256, 2048, 8, 4), None)
        .unwrap();

    MoeKernels::new(cat)
        .moe_router_512_topk_mb_with_batch_meta(
            sink,
            b.x,
            b.aux1,
            None,
            b.aux3,
            b.meta0,
            b.meta1,
            Some(b.meta2),
            256,
            2048,
            8,
            true,
            true,
            1.0,
            0.0,
            8,
            Some(b.aux4),
            Some(b.aux5),
            Some(b.aux6),
            true,
            b.meta3,
            b.meta4,
            Some(sh),
            2,
        )
        .unwrap();
    MoeKernels::new(cat)
        .moe_router_512_topk_mb_with_batch_meta(
            sink, b.x, b.aux1, None, b.aux3, b.meta0, b.meta1, None, 256, 2048, 8, false, true,
            1.0, 0.0, 8, None, None, None, false, b.meta3, b.meta4, None, 3,
        )
        .unwrap();
    MoeKernels::new(cat)
        .moe_router_512_topk_mb_with_batch_meta(
            sink, b.x, b.aux1, None, b.aux3, b.meta0, b.meta1, None, 256, 2048, 8, false, true,
            1.0, 0.0, 8, None, None, None, false, b.meta3, b.meta4, None, 4,
        )
        .unwrap();
    MoeKernels::new(cat)
        .moe_router_512_topk_prefill(
            sink,
            b.x,
            b.aux1,
            Some(b.aux2),
            b.aux3,
            b.meta0,
            b.meta1,
            Some(b.meta2),
            128,
            2048,
            8,
            true,
            true,
            1.0,
            0.0,
            8,
            Some(b.aux4),
            Some(b.aux5),
            Some(b.aux6),
            16,
            true,
        )
        .unwrap();
}

#[test]
fn offline_real_zebin_pack_validates_engine_kernels_against_ze_info() {
    let Some(pack_path) = resolve_pack_path(&resolve_kernels_path()).filter(|path| path.is_file())
    else {
        return;
    };
    let pack = ZebinPack::from_file(&pack_path).expect("load real .zebin_pack");
    let cat = KernelCatalog::from_zebin_pack_offline(&pack)
        .expect("build offline catalog from .zebin_pack");
    let mut sink = RecordingComputeSink::strict().with_require_schema(true);
    let b = TestBufs::alloc(&mut sink);

    validate_dense_and_attn_ze_info(&cat, &mut sink, &b);
    validate_moe_gate_up_ze_info(&cat, &mut sink, &b);
    validate_moe_down_ze_info(&cat, &mut sink, &b);
    validate_moe_router_ze_info(&cat, &mut sink, &b);

    assert!(sink.launch_count() >= 55);
}
