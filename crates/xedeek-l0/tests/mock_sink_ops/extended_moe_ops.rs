//! Extended offline integration tests covering the remaining 64 `xedeek-l0` ops facades
//! against both [`KernelCatalog::mock_all`] and (when present on disk) the real compiled
//! `.zebin_pack` `.ze_info` argument schemas.

use super::KernelCatalog;
use xedeek_l0::{
    F16Epilogue, F16LinearArgs, GroupCount, GroupSize, MlaFlashPrefillParams, MlaKernels,
    MlaRouterNoAuxTcParams, MoeDownReduceArgs, MoeDownReduceHcInjectParams, MoeDownSconvResParams,
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeKernels, MoeM1DownAccumParams,
    MoeM1GateUpParams, MoeW4a16DownMbHcInjectParams, Mxfp4Kernels, Nvfp4Kernels,
    W4a16G32AsymKernels, W4a16Kernels,
};

use super::extended_ops::{alloc_moe_groups, make_sink};

fn run_extended_mla_ops(catalog: &KernelCatalog, require_schema: bool) {
    let mla = MlaKernels::new(catalog);
    let mut sink = make_sink(require_schema);

    let b0 = sink.alloc("b0", 65_536).unwrap();
    let b1 = sink.alloc("b1", 65_536).unwrap();
    let b2 = sink.alloc("b2", 65_536).unwrap();
    let b3 = sink.alloc("b3", 65_536).unwrap();
    let b4 = sink.alloc("b4", 65_536).unwrap();
    let b5 = sink.alloc("b5", 65_536).unwrap();
    let b6 = sink.alloc("b6", 65_536).unwrap();

    // Direct split_reduce
    mla.split_reduce(&mut sink, b0, b1, b2, b3, 2, 16, 8, None, &[])
        .unwrap();
    let sr = sink.last_launch().unwrap();
    assert!(sr.kernel_name.contains("launch_mla_split_reduceE"));
    assert_eq!(sr.group_size, GroupSize::d1(8));
    assert_eq!(sr.group_count, GroupCount::new(1, 4, 32));
    assert!(mla
        .split_reduce(&mut sink, b0, b1, b2, b3, 2, 16, 0, None, &[])
        .is_err());

    // expand_v (W4A16 and Q8_0)
    mla.expand_v(&mut sink, b0, b1, b2, b3, 5, 16, 128, 128, false, None, &[])
        .unwrap();
    let ev0 = sink.last_launch().unwrap();
    assert!(ev0.kernel_name.contains("launch_mla_expand_v_implILb0EE"));
    assert_eq!(ev0.group_size, GroupSize::d1(16));
    assert_eq!(ev0.group_count, GroupCount::new(2, 16, 2));

    mla.expand_v(&mut sink, b0, b1, b2, b3, 5, 16, 128, 128, true, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_mla_expand_v_implILb1EE"));
    assert!(mla
        .expand_v(&mut sink, b0, b1, b2, b3, 5, 16, 128, 10, false, None, &[])
        .is_err());

    // flash_prefill
    mla.flash_prefill(
        &mut sink,
        &MlaFlashPrefillParams {
            q_abs: b0,
            q_b: b1,
            c_kv_i8: b2,
            c_kv_sc: b3,
            k_pe_f16: b4,
            out: b5,
            m: 32,
            pos_start: 0,
            n_heads: 16,
            d_nope: 128,
            softmax_scale: 0.072,
            ..Default::default()
        },
        None,
        &[],
    )
    .unwrap();
    let fp = sink.last_launch().unwrap();
    assert!(fp.kernel_name.contains("launch_mla_flash_prefillE"));
    assert_eq!(fp.group_size, GroupSize::d1(16));
    assert_eq!(fp.group_count, GroupCount::new(1, 2, 16));

    // router_noaux_tc_m1 (2-stage)
    sink.clear_launches();
    let mut r_m1 = MlaRouterNoAuxTcParams {
        x: b0,
        gate_w: b1,
        e_bias: b2,
        out_ids: b3,
        out_wts: b4,
        out_keff: b5,
        m: 1,
        hidden: 2048,
        num_experts: 64,
        top_k: 4,
        n_group: 8,
        topk_group: 2,
        norm_topk_prob: 1,
        routed_scaling_factor: 1.5,
        ..Default::default()
    };
    mla.router_noaux_tc_m1(&mut sink, &r_m1, b6, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("launch_mla_router_logits_m1E"));
    assert_eq!(sink.launches()[0].group_count, GroupCount::new(1, 64, 1));
    assert!(sink.launches()[1]
        .kernel_name
        .contains("launch_mla_router_select_m1E"));
    r_m1.m = 2;
    assert!(mla
        .router_noaux_tc_m1(&mut sink, &r_m1, b6, None, &[])
        .is_err());

    // silu_mul_f16 & dequant_c_kv
    mla.silu_mul_f16(&mut sink, b0, b1, b2, 4, 2048, None, &[])
        .unwrap();
    let sm = sink.last_launch().unwrap();
    assert!(sm.kernel_name.contains("launch_mla_silu_mul_f16E"));
    assert_eq!(sm.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(sm.group_count, GroupCount::new(4, 4, 1));
    assert!(mla
        .silu_mul_f16(&mut sink, b0, b1, b2, 4, 16, None, &[])
        .is_err());

    mla.dequant_c_kv(&mut sink, b0, b1, b2, 0, 8, None, &[])
        .unwrap();
    let dq = sink.last_launch().unwrap();
    assert!(dq.kernel_name.contains("launch_mla_dequant_c_kvE"));
    assert_eq!(dq.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(dq.group_count, GroupCount::new(1, 8, 1));
    assert!(mla
        .dequant_c_kv(&mut sink, b0, b1, b2, -1, 8, None, &[])
        .is_err());

    assert_eq!(MlaKernels::choose_num_splits(64, 1), 1);
    assert_eq!(MlaKernels::choose_num_splits(128, 1), 8);
    assert_eq!(MlaKernels::choose_num_splits(256, 1), 16);
    assert_eq!(MlaKernels::choose_num_splits(1024, 1), 32);
    assert_eq!(MlaKernels::choose_num_splits(4096, 1), 64);
    assert_eq!(MlaKernels::choose_num_splits(4096, 2), 1);
}

fn run_extended_moe_w4a16_ops(catalog: &KernelCatalog, require_schema: bool) {
    let moe = MoeKernels::new(catalog);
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
    let groups = alloc_moe_groups(&mut sink, "moe_w4");

    // moe_w4a16_down_reduce_stage2_hc_inject (vec64 and vec16)
    let mut hc_red = MoeDownReduceHcInjectParams {
        pair_out_half: b0,
        tok_hot_cnt: b1,
        tok_hot_pair_ids: b2,
        x_hc: b3,
        mlp_post: b4,
        shared_out: b5,
        sh_post: b6,
        m: 2,
        top_k: 8,
        hidden: 2048,
        mlp_post_stride: 4,
        sh_post_stride: 4,
        ..Default::default()
    };
    moe.moe_w4a16_down_reduce_stage2_hc_inject(&mut sink, &hc_red, None, &[])
        .unwrap();
    let r64 = sink.last_launch().unwrap();
    assert!(r64
        .kernel_name
        .contains("launch_moe_w4a16_down_reduce_stage2_hc_inject_implILi64ELi8EE"));
    assert_eq!(r64.group_size, GroupSize::new(8, 1, 1));
    assert_eq!(r64.group_count, GroupCount::new(4, 2, 1));

    hc_red.hidden = 2064;
    hc_red.shared_out = 0;
    hc_red.sh_post = 0;
    moe.moe_w4a16_down_reduce_stage2_hc_inject(&mut sink, &hc_red, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_w4a16_down_reduce_stage2_hc_inject_implILi16ELi16EE"));

    hc_red.shared_out = b5;
    assert!(moe
        .moe_w4a16_down_reduce_stage2_hc_inject(&mut sink, &hc_red, None, &[])
        .is_err());

    // moe_w4a16_down_reduce_stage2_hc_inject_shared_dn
    let mut sh_dn = MoeDownReduceHcInjectParams {
        pair_out_half: b0,
        tok_hot_cnt: b1,
        tok_hot_pair_ids: b2,
        x_hc: b6,
        mlp_post: b7,
        sh_post: b8,
        shared_mid: b3,
        shared_dn_qw: b4,
        shared_dn_sc: b5,
        m: 2,
        top_k: 8,
        hidden: 2048,
        inter: 1024,
        mlp_post_stride: 4,
        sh_post_stride: 4,
        ..Default::default()
    };
    moe.moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(&mut sink, &sh_dn, 4, None, &[])
        .unwrap();
    let sdn = sink.last_launch().unwrap();
    assert!(sdn
        .kernel_name
        .contains("launch_moe_w4a16_down_reduce_stage2_hc_inject_shared_dn_implILi4EE"));
    assert_eq!(sdn.group_size, GroupSize::d1(16));
    assert_eq!(sdn.group_count, GroupCount::d1(32));
    sh_dn.m = 5;
    assert!(moe
        .moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(&mut sink, &sh_dn, 4, None, &[])
        .is_err());

    // moe_build_hot_pack_dev & moe_build_batch_hot_meta_dev
    moe.moe_build_hot_pack_dev(
        &mut sink,
        b0,
        b1,
        Some(b2),
        b3,
        b4,
        b5,
        Some(b6),
        8,
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_build_hot_pack_dev"));
    assert_eq!(sink.last_launch().unwrap().group_size, GroupSize::d1(1));

    moe.moe_build_batch_hot_meta_dev(&mut sink, b0, b1, Some(b2), b3, b4, 4, 8, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_build_batch_hot_meta_devERN"));
    assert_eq!(sink.last_launch().unwrap().group_size, GroupSize::d1(32));
    assert!(moe
        .moe_build_batch_hot_meta_dev(&mut sink, b0, b1, None, b3, b4, 9, 8, None, &[])
        .is_err());

    // moe_w4a16_down_mb_hc_inject (m=2 with shared_dn and m=4 without shared)
    let mut mb = MoeW4a16DownMbHcInjectParams {
        x_mid: b0,
        experts_qw: b1,
        experts_sc: b2,
        group_slots: groups[0],
        group_tok_cnt: groups[1],
        tok_hot_cnt: b3,
        group_pair_ids: groups[3],
        group_tok_wts: groups[4],
        x_hc: b4,
        mlp_post: b5,
        sh_post: b6,
        shared_mid: b7,
        shared_dn_qw: b8,
        shared_dn_sc: b0,
        num_groups: 8,
        inter: 1024,
        hidden: 2048,
        mlp_post_stride: 4,
        sh_post_stride: 4,
        ..Default::default()
    };
    moe.moe_w4a16_down_mb_hc_inject(&mut sink, &mb, 2, 2, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_w4a16_down_mb_hc_inject_orderedILi2ELi2EE"));

    mb.shared_mid = 0;
    mb.shared_dn_qw = 0;
    mb.shared_dn_sc = 0;
    mb.sh_post = 0;
    moe.moe_w4a16_down_mb_hc_inject(&mut sink, &mb, 4, 1, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_w4a16_down_mb_hc_inject_orderedILi4ELi1EE"));

    assert!(moe
        .moe_w4a16_down_mb_hc_inject(&mut sink, &mb, 1, 1, None, &[])
        .is_err());
}

fn run_extended_moe_g32_asym_ops(catalog: &KernelCatalog, require_schema: bool) {
    let moe = MoeKernels::new(catalog);
    let mut sink = make_sink(require_schema);

    let b0 = sink.alloc("b0", 65_536).unwrap();
    let b1 = sink.alloc("b1", 65_536).unwrap();
    let b2 = sink.alloc("b2", 65_536).unwrap();
    let b3 = sink.alloc("b3", 65_536).unwrap();
    let b4 = sink.alloc("b4", 65_536).unwrap();
    let b5 = sink.alloc("b5", 65_536).unwrap();
    let b6 = sink.alloc("b6", 65_536).unwrap();
    let groups = alloc_moe_groups(&mut sink, "g32");

    let mut gu = MoeM1GateUpParams {
        x: b0,
        experts_qw: b1,
        experts_sc: b2,
        active_expert_ids: b3,
        out_mid: b4,
        inter: 1024,
        ..Default::default()
    };
    moe.moe_w4a16_g32_asym_gate_up_swiglu(&mut sink, &gu, (8, 2048), 0, None, &[])
        .unwrap();
    let gu0 = sink.last_launch().unwrap().clone();
    assert!(gu0
        .kernel_name
        .contains("launch_moe_w4a16_g32_asym_gate_up_swiglu_implILi8ELb0EE"));

    gu.act_p0 = 7.0;
    gu.act_p1 = 7.0;
    moe.moe_w4a16_g32_asym_gate_up_swiglu(&mut sink, &gu, (8, 2048), 4, None, &[])
        .unwrap();
    let gu1 = sink.last_launch().unwrap();
    assert!(gu1
        .kernel_name
        .contains("launch_moe_w4a16_g32_asym_gate_up_swiglu_implILi4ELb1EE"));
    assert_eq!(gu0.args.len(), 1);
    assert_eq!(gu1.args.len(), 1);
    assert_eq!(
        gu1.args[0].as_scalar_bytes().unwrap().len(),
        xedeek_l0::MoeM1GateUpParams::BYTE_SIZE
    );

    let dn = MoeM1DownAccumParams {
        x_mid: b4,
        experts_qw: b1,
        experts_sc: b2,
        active_expert_ids: b3,
        active_expert_weights: b5,
        residual_add: b0,
        y: b6,
        num_active: 8,
        hidden: 2048,
        inter: 1024,
        ..Default::default()
    };
    moe.moe_w4a16_g32_asym_down_accum(&mut sink, &dn, 2, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_w4a16_g32_asym_down_accum_implILi2EE"));
    assert!(moe
        .moe_w4a16_g32_asym_down_accum(&mut sink, &dn, 3, None, &[])
        .is_err());

    let mut gug = MoeGroupedGateUpParams {
        x: b0,
        experts_qw: b1,
        experts_sc: b2,
        group_slots: groups[0],
        group_tok_cnt: groups[1],
        group_tok_ids: groups[2],
        group_pair_ids: groups[3],
        out_mid: b4,
        num_groups: 6,
        group_stride: 4,
        inter: 1024,
        hidden: 2048,
        ..Default::default()
    };
    moe.moe_w4a16_g32_asym_gate_up_swiglu_grouped(&mut sink, &gug, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_w4a16_g32_asym_gate_up_swiglu_grouped_xmxILb0EE"));
    assert_eq!(sink.last_launch().unwrap().group_count, GroupCount::d1(24));

    gug.act_p0 = 7.0;
    moe.moe_w4a16_g32_asym_gate_up_swiglu_grouped(&mut sink, &gug, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_w4a16_g32_asym_gate_up_swiglu_grouped_xmxILb1EE"));

    let s1 = MoeGroupedDownStage1Params {
        x_mid: b4,
        experts_qw: b1,
        experts_sc: b2,
        group_slots: groups[0],
        group_tok_cnt: groups[1],
        group_pair_ids: groups[3],
        group_tok_wts: groups[4],
        pair_out_half: b5,
        num_groups: 6,
        group_stride: 4,
        hidden: 2048,
        inter: 1024,
        ..Default::default()
    };
    moe.moe_w4a16_g32_asym_down_grouped_stage1(&mut sink, &s1, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_w4a16_g32_asym_down_grouped_xmx_stage1E"));
    assert_eq!(sink.last_launch().unwrap().group_count, GroupCount::d1(48));

    sink.clear_launches();
    let mut s2 = MoeDownReduceArgs {
        pair_out_half: b5,
        tok_hot_cnt: b3,
        tok_hot_pair_ids: b0,
        y: b6,
        m: 4,
        top_k: 8,
        hidden: 2048,
        residual_add: None,
    };
    moe.moe_w4a16_g32_asym_down_grouped_accum(&mut sink, &s1, &s2, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("launch_moe_w4a16_g32_asym_down_grouped_xmx_stage1E"));
    assert!(sink.launches()[1]
        .kernel_name
        .contains("launch_moe_w4a16_down_reduce_stage2ERN"));

    s2.m = 0;
    assert!(moe
        .moe_w4a16_g32_asym_down_grouped_accum(&mut sink, &s1, &s2, None, &[])
        .is_err());
}

fn run_extended_mxfp4_nvfp4_ops(catalog: &KernelCatalog, require_schema: bool) {
    let mxfp4 = Mxfp4Kernels::new(catalog);
    let nvfp4 = Nvfp4Kernels::new(catalog);
    let mut sink = make_sink(require_schema);

    let b0 = sink.alloc("b0", 65_536).unwrap();
    let b1 = sink.alloc("b1", 65_536).unwrap();
    let b2 = sink.alloc("b2", 65_536).unwrap();
    let b3 = sink.alloc("b3", 65_536).unwrap();
    let b4 = sink.alloc("b4", 65_536).unwrap();
    let b5 = sink.alloc("b5", 65_536).unwrap();
    let b6 = sink.alloc("b6", 65_536).unwrap();
    let b7 = sink.alloc("b7", 65_536).unwrap();
    let groups = alloc_moe_groups(&mut sink, "fp4");

    // MXFP4 grouped gate-up, down stage1, down accum, up_relu2, up_relu2_grouped.
    mxfp4
        .moe_mxfp4_gate_up_swiglu_grouped(
            &mut sink,
            &MoeGroupedGateUpParams {
                x: b0,
                experts_qw: b1,
                experts_sc: b2,
                experts_bias: b3,
                group_slots: groups[0],
                group_tok_cnt: groups[1],
                group_tok_ids: groups[2],
                group_pair_ids: groups[3],
                out_mid: b4,
                num_groups: 6,
                group_stride: 4,
                inter: 1024,
                hidden: 2048,
                act_p0: 1.702,
                act_p1: 7.0,
                ..Default::default()
            },
            None,
            &[],
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_mxfp4_gate_up_swiglu_grouped_xmxE"));
    assert_eq!(sink.last_launch().unwrap().group_count, GroupCount::d1(24));

    let mx_s1 = MoeGroupedDownStage1Params {
        x_mid: b4,
        experts_qw: b1,
        experts_sc: b2,
        experts_bias: b3,
        group_slots: groups[0],
        group_tok_cnt: groups[1],
        group_pair_ids: groups[3],
        group_tok_wts: groups[4],
        pair_out_half: b5,
        num_groups: 6,
        group_stride: 4,
        hidden: 2048,
        inter: 1024,
        ..Default::default()
    };
    mxfp4
        .moe_mxfp4_down_grouped_stage1(&mut sink, &mx_s1, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_mxfp4_down_grouped_xmx_stage1E"));
    assert_eq!(sink.last_launch().unwrap().group_count, GroupCount::d1(48));

    sink.clear_launches();
    let mut s2 = MoeDownReduceArgs {
        pair_out_half: b5,
        tok_hot_cnt: b6,
        tok_hot_pair_ids: b7,
        y: b0,
        m: 4,
        top_k: 4,
        hidden: 2048,
        residual_add: None,
    };
    mxfp4
        .moe_mxfp4_down_grouped_accum(&mut sink, &mx_s1, &s2, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("launch_moe_mxfp4_down_grouped_xmx_stage1E"));
    assert!(sink.launches()[1]
        .kernel_name
        .contains("launch_moe_w4a16_down_reduce_stage2ERN"));

    mxfp4
        .moe_mxfp4_up_relu2(
            &mut sink,
            &MoeM1GateUpParams {
                x: b0,
                experts_qw: b1,
                experts_sc: b2,
                active_expert_ids: b3,
                out_mid: b4,
                inter: 1024,
                act_p0: 16.0,
                ..Default::default()
            },
            8,
            2048,
            None,
            &[],
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_mxfp4_up_relu2_implILi4EE"));

    mxfp4
        .moe_mxfp4_up_relu2_grouped(
            &mut sink,
            &MoeGroupedGateUpParams {
                x: b0,
                experts_qw: b1,
                experts_sc: b2,
                group_slots: groups[0],
                group_tok_cnt: groups[1],
                group_tok_ids: groups[2],
                group_pair_ids: groups[3],
                out_mid: b4,
                num_groups: 6,
                group_stride: 4,
                inter: 1024,
                hidden: 2048,
                act_p0: 16.0,
                ..Default::default()
            },
            None,
            &[],
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_mxfp4_up_relu2_grouped_xmxE"));

    // NVFP4 down_sconv_res, grouped gate-up, down stage1, down accum.
    nvfp4
        .moe_nvfp4_down_sconv_res(
            &mut sink,
            &MoeDownSconvResParams {
                x_mid: b4,
                experts_qw: b1,
                experts_sc: b2,
                experts_global_scales: b3,
                active_expert_ids: b6,
                active_expert_weights: b7,
                w_static: b1,
                ring: b2,
                res_in: b5,
                out: b0,
                num_active: 8,
                hidden: 2048,
                inter: 1024,
                pos_imm: 5,
                ..Default::default()
            },
            2,
            None,
            &[],
        )
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_nvfp4_down_sconv_res_implILi2EE"));

    let mut nv_gu = MoeGroupedGateUpParams {
        x: b0,
        experts_qw: b1,
        experts_sc: b2,
        experts_global_scales: b3,
        group_slots: groups[0],
        group_tok_cnt: groups[1],
        group_tok_ids: groups[2],
        group_pair_ids: groups[3],
        out_mid: b4,
        num_groups: 6,
        group_stride: 4,
        inter: 1024,
        hidden: 2048,
        ..Default::default()
    };
    nvfp4
        .moe_nvfp4_gate_up_swiglu_grouped(&mut sink, &nv_gu, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_nvfp4_gate_up_swiglu_grouped_xmxILb0EE"));

    nv_gu.act_p0 = 7.0;
    nvfp4
        .moe_nvfp4_gate_up_swiglu_grouped(&mut sink, &nv_gu, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_nvfp4_gate_up_swiglu_grouped_xmxILb1EE"));

    let nv_s1 = MoeGroupedDownStage1Params {
        x_mid: b4,
        experts_qw: b1,
        experts_sc: b2,
        experts_global_scales: b3,
        group_slots: groups[0],
        group_tok_cnt: groups[1],
        group_pair_ids: groups[3],
        group_tok_wts: groups[4],
        pair_out_half: b5,
        num_groups: 6,
        group_stride: 4,
        hidden: 2048,
        inter: 1024,
        ..Default::default()
    };
    nvfp4
        .moe_nvfp4_down_grouped_stage1(&mut sink, &nv_s1, None, &[])
        .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_moe_nvfp4_down_grouped_xmx_stage1E"));

    sink.clear_launches();
    nvfp4
        .moe_nvfp4_down_grouped_accum(&mut sink, &nv_s1, &s2, None, &[])
        .unwrap();
    assert_eq!(sink.launch_count(), 2);
    assert!(sink.launches()[0]
        .kernel_name
        .contains("launch_moe_nvfp4_down_grouped_xmx_stage1E"));
    assert!(sink.launches()[1]
        .kernel_name
        .contains("launch_moe_w4a16_down_reduce_stage2ERN"));

    s2.top_k = 0;
    assert!(nvfp4
        .moe_nvfp4_down_grouped_accum(&mut sink, &nv_s1, &s2, None, &[])
        .is_err());
    assert!(mxfp4
        .moe_mxfp4_down_grouped_accum(&mut sink, &mx_s1, &s2, None, &[])
        .is_err());
}

fn run_extended_w4a16_and_g32_asym_ops(catalog: &KernelCatalog, require_schema: bool) {
    let w4 = W4a16Kernels::new(catalog);
    let g32 = W4a16G32AsymKernels::new(catalog);
    let mut sink = make_sink(require_schema);

    let x = sink.alloc("x", 65_536).unwrap();
    let weight = sink.alloc("weight", 524_288).unwrap();
    let scales = sink.alloc("scales", 65_536).unwrap();
    let out = sink.alloc("out", 65_536).unwrap();
    let res = sink.alloc("res", 65_536).unwrap();

    // f16_linear across all 3 epilogue modes (Linear, GateUpSilu, Logits).
    w4.f16_linear(
        &mut sink,
        &F16LinearArgs {
            x,
            weight,
            out,
            m: 9,
            n: 256,
            k: 256,
            epilogue: F16Epilogue::Linear {
                residual: Some(res),
            },
        },
        None,
        &[],
    )
    .unwrap();
    let f0 = sink.last_launch().unwrap();
    assert!(f0.kernel_name.contains("launch_dense_f16ERN"));
    assert_eq!(f0.group_size, GroupSize::new(16, 1, 1));
    assert_eq!(f0.group_count, GroupCount::new(16, 2, 1));
    assert_eq!(f0.device_ptr(3), Some(res));
    assert_eq!(f0.device_ptr(4), Some(out));
    assert_eq!(f0.device_ptr(5), Some(0));

    w4.f16_linear(
        &mut sink,
        &F16LinearArgs {
            x,
            weight,
            out,
            m: 4,
            n: 256,
            k: 256,
            epilogue: F16Epilogue::GateUpSilu,
        },
        None,
        &[],
    )
    .unwrap();
    assert_eq!(
        sink.last_launch().unwrap().device_ptr(2),
        Some(weight + 256 * 256 * 2)
    );

    w4.f16_linear(
        &mut sink,
        &F16LinearArgs {
            x,
            weight,
            out,
            m: 1,
            n: 256,
            k: 256,
            epilogue: F16Epilogue::Logits,
        },
        None,
        &[],
    )
    .unwrap();
    assert_eq!(sink.last_launch().unwrap().device_ptr(4), Some(0));
    assert_eq!(sink.last_launch().unwrap().device_ptr(5), Some(out));

    assert!(w4
        .f16_linear(
            &mut sink,
            &F16LinearArgs {
                x,
                weight,
                out,
                m: 1,
                n: 256,
                k: 32,
                epilogue: F16Epilogue::Logits,
            },
            None,
            &[],
        )
        .is_err());

    // q8_g128_linear_f16 (no bias/residual)
    let reg_x = xedeek_l0::SyntheticDeviceRegion::new(x, 65_536).unwrap();
    let q8_w = sink.alloc("q8_w", 2048 * 2048).unwrap();
    let reg_q8_w = xedeek_l0::SyntheticDeviceRegion::new(q8_w, 2048 * 2048).unwrap();
    let reg_sc = xedeek_l0::SyntheticDeviceRegion::new(scales, 65_536).unwrap();
    let mut reg_out = xedeek_l0::SyntheticDeviceRegion::new(out, 65_536).unwrap();
    w4.q8_g128_linear_f16(
        &mut sink,
        xedeek_l0::TypedQ8LinearArgs {
            x: reg_x.as_typed_ref::<u16>().unwrap(),
            qweight: reg_q8_w.as_typed_ref::<u32>().unwrap(),
            scales: reg_sc.as_typed_ref::<u16>().unwrap(),
            out: reg_out.as_typed_mut::<u16>().unwrap(),
            m: 1,
            out_features: 2048,
            in_features: 2048,
            bias: None,
            residual: xedeek_l0::TypedResidual::None,
        },
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_q8_g128_linear_f16_slmILi8EE"));
    assert!(w4
        .q8_g128_linear_f16(
            &mut sink,
            xedeek_l0::TypedQ8LinearArgs {
                x: reg_x.as_typed_ref::<u16>().unwrap(),
                qweight: reg_q8_w.as_typed_ref::<u32>().unwrap(),
                scales: reg_sc.as_typed_ref::<u16>().unwrap(),
                out: reg_out.as_typed_mut::<u16>().unwrap(),
                m: 1,
                out_features: 2048,
                in_features: 64,
                bias: None,
                residual: xedeek_l0::TypedResidual::None,
            },
            None,
            &[],
        )
        .is_err());

    // w4a16_g32_asym_linear across M=1, verify M=4, prefill small M=16, prefill SLM M=32.
    g32.w4a16_g32_asym_linear(
        &mut sink,
        x,
        weight,
        scales,
        out,
        1,
        1024,
        2048,
        Some(res),
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_w4a16_g32_asym_gemv_slmILi16EE"));

    g32.w4a16_g32_asym_linear(
        &mut sink,
        x,
        weight,
        scales,
        out,
        4,
        2048,
        2048,
        None,
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_w4a16_g32_asym_dpas_verify_slmILi4ELi8EE"));

    g32.w4a16_g32_asym_linear(
        &mut sink,
        x,
        weight,
        scales,
        out,
        16,
        2048,
        2048,
        None,
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_w4a16_g32_asym_dpas_prefill_smallE"));

    g32.w4a16_g32_asym_linear(
        &mut sink,
        x,
        weight,
        scales,
        out,
        32,
        2048,
        2048,
        None,
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_w4a16_g32_asym_dpas_prefill_slmE"));

    assert!(g32
        .w4a16_g32_asym_linear(
            &mut sink,
            x,
            weight,
            scales,
            out,
            1,
            1024,
            48,
            None,
            None,
            &[]
        )
        .is_err());

    // w4a16_g32_asym_fused_gate_up_silu across M=1, verify M=4, prefill small M=16, prefill SLM M=32.
    g32.w4a16_g32_asym_fused_gate_up_silu(
        &mut sink,
        x,
        weight,
        scales,
        out,
        1,
        512,
        2048,
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_w4a16_g32_asym_gate_up_silu_m1ILi16EE"));

    g32.w4a16_g32_asym_fused_gate_up_silu(
        &mut sink,
        x,
        weight,
        scales,
        out,
        4,
        1024,
        2048,
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_w4a16_g32_asym_gate_up_silu_verify_slmILi4ELi8EE"));

    g32.w4a16_g32_asym_fused_gate_up_silu(
        &mut sink,
        x,
        weight,
        scales,
        out,
        16,
        1024,
        2048,
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_w4a16_g32_asym_gate_up_silu_prefill_smallE"));

    g32.w4a16_g32_asym_fused_gate_up_silu(
        &mut sink,
        x,
        weight,
        scales,
        out,
        32,
        1024,
        2048,
        None,
        &[],
    )
    .unwrap();
    assert!(sink
        .last_launch()
        .unwrap()
        .kernel_name
        .contains("launch_w4a16_g32_asym_gate_up_silu_prefill_slmE"));

    assert!(g32
        .w4a16_g32_asym_fused_gate_up_silu(
            &mut sink,
            x,
            weight,
            scales,
            out,
            1,
            15,
            2048,
            None,
            &[]
        )
        .is_err());
}

pub(crate) fn run_extended_moe_mla_quant_ops(catalog: &KernelCatalog, require_schema: bool) {
    run_extended_mla_ops(catalog, require_schema);
    run_extended_moe_w4a16_ops(catalog, require_schema);
    run_extended_moe_g32_asym_ops(catalog, require_schema);
    run_extended_mxfp4_nvfp4_ops(catalog, require_schema);
    run_extended_w4a16_and_g32_asym_ops(catalog, require_schema);
}
