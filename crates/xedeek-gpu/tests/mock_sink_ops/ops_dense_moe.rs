//! Schema-validated dispatch coverage for dense quantized linear and MoE op families:
//! `W4a16Kernels`, `W4a16G32AsymKernels`, `Mxfp4Kernels`, `Nvfp4Kernels`, and `MoeKernels`.

use super::{load_catalog, Fixture};
use xedeek_core::ExpertQuant;
use xedeek_gpu::{
    classify_moe_regime, resolve_moe_kernel, DenseQuantFormat, DenseQuantGateUpArgs,
    DenseQuantKernels, DenseQuantLinearArgs, F16Epilogue, F16LinearArgs, GptOssRouterArgs,
    KernelCatalog, LowBitKernels, MoeBuildPrefillHotMetaParams, MoeDownReduceArgs,
    MoeDownReduceHcInjectParams, MoeDownSconvResParams, MoeExecutionRegime,
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeKernels, MoeM1DownAccumParams,
    MoeM1GateUpParams, MoeProjection, MoeRouter512Stage2Params, MoeRouterStage1SharedGuParams,
    MoeW4a16DownAccumHcInjectParams, MoeW4a16DownMbHcInjectParams, Mxfp4Kernels, Nvfp4Kernels,
    PlanarSplit3, Q8GateUpSiluParams, TypedQ8LinearArgs, TypedResidual, TypedW4a16LinearArgs,
    W4a16G32AsymKernels, W4a16HcInjectArgs, W4a16Kernels, W4a16LinearSplitArgs,
};

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn run_w4a16_and_g32_asym(cat: &KernelCatalog, fx: &mut Fixture) {
    let (w4, g32) = (W4a16Kernels::new(cat), W4a16G32AsymKernels::new(cat));
    let (rx, rqw, rsc, rres, rbias) = (
        fx.region(0),
        fx.region(1),
        fx.region(2),
        fx.region(4),
        fx.region(5),
    );
    let mut ry = fx.region(3);
    let b = fx.b;

    for (m, n, use_res) in [
        (1, 1024, false),
        (1, 65_536, true),
        (4, 4096, false),
        (16, 4096, false),
        (32, 4096, false),
    ] {
        let residual = if use_res {
            TypedResidual::Separate(rres.as_typed_ref::<u16>().unwrap())
        } else {
            TypedResidual::None
        };
        let a = args!(TypedW4a16LinearArgs; x => rx.as_typed_ref::<u16>().unwrap(), qweight => rqw.as_typed_ref::<u32>().unwrap(), scales => rsc.as_typed_ref::<u16>().unwrap(), y => ry.as_typed_mut::<u16>().unwrap(), m => m, n => n, k => 2048, residual => residual);
        dispatched!(fx, w4.w4a16_linear(&mut fx.sink, a, None, &[]));
    }

    for (m, n0, y1, n1, y2, n2, expected_pod) in [
        (
            1,
            512,
            b[4],
            256,
            b[5],
            256,
            Some(PlanarSplit3::new(b[3], 512, b[4], 256, b[5], 256)),
        ),
        (
            1,
            512,
            0,
            0,
            b[5],
            256,
            Some(PlanarSplit3::new(b[3], 512, b[5], 256, 0, 0)),
        ),
        (1, 1024, 0, 0, 0, 0, None),
        (
            32,
            512,
            b[4],
            256,
            0,
            0,
            Some(PlanarSplit3::new(b[3], 512, b[4], 256, 0, 0)),
        ),
    ] {
        let a = args!(W4a16LinearSplitArgs; x => b[0], qweight => b[1], scales => b[2], y0 => b[3], n0 => n0, y1 => y1, n1 => n1, y2 => y2, n2 => n2, m => m, k => 2048);
        dispatched!(fx, w4.w4a16_linear_split(&mut fx.sink, &a, None, &[]));
        if let Some(want) = expected_pod {
            let decoded = fx
                .sink
                .last_launch()
                .unwrap()
                .args
                .iter()
                .filter_map(|arg| arg.as_scalar_bytes().and_then(PlanarSplit3::from_le_bytes))
                .next_back()
                .expect("expected PlanarSplit3 POD payload");
            assert_eq!(decoded, want);
        }
    }

    for m in 1..=4 {
        let a = args!(W4a16HcInjectArgs; x => b[0], qweight => b[1], scales => b[2], x_hc => b[3], hc_post => b[4], hc_post_stride => 4, m => m, n => 2048, k => 2048);
        dispatched!(fx, w4.w4a16_linear_hc_inject(&mut fx.sink, &a, None, &[]));
    }
    for (m, inter, k) in [
        (1, 512, 2048),
        (2, 512, 2048),
        (4, 1024, 2048),
        (6, 512, 512),
        (16, 512, 2048),
        (32, 512, 2048),
    ] {
        dispatched!(
            fx,
            w4.fused_w4a16_gate_up_silu(&mut fx.sink, b[0], b[1], b[2], b[3], m, inter, k)
        );
    }
    for (m, hidden) in [(1, 2048), (4, 4096)] {
        dispatched!(
            fx,
            w4.q8_lm_head(&mut fx.sink, b[0], b[1], b[2], b[3], m, 2048, hidden)
        );
    }
    for (m, wb) in [(1, false), (1, true), (4, true), (16, true)] {
        let bias = wb.then(|| rbias.as_typed_ref::<u16>().unwrap());
        let residual = if wb {
            TypedResidual::Separate(rres.as_typed_ref::<u16>().unwrap())
        } else {
            TypedResidual::None
        };
        let a = args!(TypedQ8LinearArgs; x => rx.as_typed_ref::<u16>().unwrap(), qweight => rqw.as_typed_ref::<u32>().unwrap(), scales => rsc.as_typed_ref::<u16>().unwrap(), out => ry.as_typed_mut::<u16>().unwrap(), m => m, out_features => 2048, in_features => 2048, bias => bias, residual => residual);
        dispatched!(fx, w4.q8_g128_linear_f16(&mut fx.sink, a, None, &[]));
    }
    let q8_gu = pod!(Q8GateUpSiluParams; x => b[0], gate_qw => b[1], gate_sc => b[2], up_qw => b[4], up_sc => b[5], out => b[3], m => 2, inter_features => 1024, in_features => 2048);
    dispatched!(
        fx,
        w4.q8_g128_gate_up_silu_f16(&mut fx.sink, &q8_gu, None, &[])
    );

    for (m, epilogue) in [
        (
            9,
            F16Epilogue::Linear {
                bias: Some(b[5]),
                residual: Some(b[4]),
            },
        ),
        (4, F16Epilogue::GateUpSilu),
        (1, F16Epilogue::Logits),
    ] {
        let a = args!(F16LinearArgs; x => b[0], weight => b[1], out => b[3], m => m, n => 256, k => 256, epilogue => epilogue);
        dispatched!(fx, w4.f16_linear(&mut fx.sink, &a, None, &[]));
    }
    let dq = DenseQuantKernels::new(cat);
    for fmt in [
        DenseQuantFormat::Mxfp8G32,
        DenseQuantFormat::Q6K,
        DenseQuantFormat::Q5K,
    ] {
        for (m, fp32_out) in [(1, false), (1, true), (4, false), (8, true), (16, false)] {
            let a = args!(DenseQuantLinearArgs; x => b[0], qweight => b[1], scales => b[2], bias => Some(b[5]), residual_add => Some(b[4]), y => b[3], m => m, n => 256, k => 1024, fp32_out => fp32_out);
            dispatched!(fx, dq.linear(&mut fx.sink, fmt, &a, None, &[]));
        }
        let gu = args!(DenseQuantGateUpArgs; x => b[0], gate_qw => b[1], gate_sc => b[2], up_qw => b[4], up_sc => b[5], y => b[3], m => 2, inter => 256, hidden => 1024);
        dispatched!(fx, dq.gate_up_silu(&mut fx.sink, fmt, &gu, None, &[]));
    }
    for (m, n, res) in [
        (1, 1024, Some(b[4])),
        (4, 2048, None),
        (16, 2048, None),
        (32, 2048, None),
    ] {
        dispatched!(
            fx,
            g32.w4a16_g32_asym_linear(
                &mut fx.sink,
                b[0],
                b[1],
                b[2],
                b[3],
                m,
                n,
                2048,
                res,
                None,
                &[]
            )
        );
        let inter = if m == 1 { 512 } else { 1024 };
        dispatched!(
            fx,
            g32.w4a16_g32_asym_fused_gate_up_silu(
                &mut fx.sink,
                b[0],
                b[1],
                b[2],
                b[3],
                m,
                inter,
                2048,
                None,
                &[]
            )
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn run_mxfp4_and_nvfp4(cat: &KernelCatalog, fx: &mut Fixture) {
    let (mx, nv) = (Mxfp4Kernels::new(cat), Nvfp4Kernels::new(cat));
    let (b, g) = (fx.b, fx.grp);

    let gu_m1 = pod!(MoeM1GateUpParams; x => b[0], experts_qw => b[1], experts_sc => b[2], experts_bias => b[3], experts_global_scales => b[3], active_expert_ids => b[4], out_mid => b[5], inter => 1024, act_p0 => 1.702, act_p1 => 7.0);
    let dn_m1 = pod!(MoeM1DownAccumParams; x_mid => b[5], experts_qw => b[1], experts_sc => b[2], experts_global_scales => b[3], active_expert_ids => b[4], active_expert_weights => b[6], residual_add => b[0], y => b[7], num_active => 8, hidden => 2048, inter => 1024);
    let gu_grp = pod!(MoeGroupedGateUpParams; x => b[0], experts_qw => b[1], experts_sc => b[2], experts_bias => b[3], experts_global_scales => b[3], group_slots => g[0], group_tok_cnt => g[1], group_tok_ids => g[2], group_pair_ids => g[3], out_mid => b[5], num_groups => 6, group_stride => 4, inter => 1024, hidden => 2048, act_p0 => 1.702, act_p1 => 7.0);
    let dn_s1 = pod!(MoeGroupedDownStage1Params; x_mid => b[5], experts_qw => b[1], experts_sc => b[2], experts_bias => b[3], experts_global_scales => b[3], group_slots => g[0], group_tok_cnt => g[1], group_pair_ids => g[3], group_tok_wts => g[4], pair_out_half => b[6], num_groups => 6, group_stride => 4, hidden => 2048, inter => 1024);
    let dn_s2 = args!(MoeDownReduceArgs; pair_out_half => b[6], tok_hot_cnt => b[7], tok_hot_pair_ids => b[8], y => b[0], m => 4, top_k => 4, hidden => 2048, residual_add => None);

    dispatched!(
        fx,
        mx.moe_mxfp4_gate_up_swiglu(&mut fx.sink, &gu_m1, 4, 2048, None, &[])
    );
    dispatched!(
        fx,
        mx.moe_mxfp4_down_accum(&mut fx.sink, &pod!(with dn_m1; num_active => 4), None, &[])
    );
    dispatched!(
        fx,
        mx.moe_mxfp4_gate_up_swiglu_grouped(&mut fx.sink, &gu_grp, None, &[])
    );
    dispatched!(
        fx,
        mx.moe_mxfp4_down_grouped_stage1(&mut fx.sink, &dn_s1, None, &[])
    );
    dispatched!(
        fx,
        mx.moe_mxfp4_down_grouped_accum(&mut fx.sink, &dn_s1, &dn_s2, None, &[])
    );
    dispatched!(fx, mx.gpt_oss_router_topk(&mut fx.sink, &args!(GptOssRouterArgs; x => b[0], router_w => b[1], router_bias => Some(b[2]), out_ids => b[3], out_wts => b[4], num_experts => 32, hidden => 2048, top_k => 4, m => 2), None, &[]));
    dispatched!(
        fx,
        mx.moe_mxfp4_up_relu2(
            &mut fx.sink,
            &pod!(with gu_m1; act_p0 => 16.0, act_p1 => 0.0),
            8,
            2048,
            None,
            &[]
        )
    );
    dispatched!(
        fx,
        mx.moe_mxfp4_up_relu2_grouped(
            &mut fx.sink,
            &pod!(with gu_grp; act_p0 => 16.0, act_p1 => 0.0),
            None,
            &[]
        )
    );

    for m in [1, 4, 16] {
        dispatched!(
            fx,
            nv.nvfp4_linear(
                &mut fx.sink,
                b[0],
                b[1],
                b[2],
                1.0,
                b[3],
                m,
                2048,
                2048,
                None,
                None,
                &[]
            )
        );
    }
    dispatched!(
        fx,
        nv.moe_nvfp4_gate_up_swiglu(
            &mut fx.sink,
            &pod!(with gu_m1; act_p0 => 0.0, act_p1 => 0.0),
            (8, 2048),
            0,
            None,
            &[]
        )
    );
    for sk in [1, 8] {
        dispatched!(
            fx,
            nv.moe_nvfp4_up_relu2(
                &mut fx.sink,
                &pod!(with gu_m1; act_p0 => 0.0, act_p1 => 0.0),
                (8, 2048),
                sk,
                None,
                &[]
            )
        );
    }
    dispatched!(
        fx,
        nv.moe_nvfp4_up_relu2_grouped(
            &mut fx.sink,
            &pod!(with gu_grp; act_p0 => 0.0, act_p1 => 0.0),
            None,
            &[]
        )
    );
    dispatched!(
        fx,
        nv.moe_nvfp4_down_accum(&mut fx.sink, &dn_m1, 0, None, &[])
    );
    let sconv = pod!(MoeDownSconvResParams; x_mid => b[5], experts_qw => b[1], experts_sc => b[2], experts_global_scales => b[3], active_expert_ids => b[6], active_expert_weights => b[7], w_static => b[1], ring => b[2], res_in => b[8], out => b[0], num_active => 8, hidden => 2048, inter => 1024, pos_imm => 5);
    dispatched!(
        fx,
        nv.moe_nvfp4_down_sconv_res(&mut fx.sink, &sconv, 2, None, &[])
    );
    for cap in [0.0, 7.0] {
        dispatched!(
            fx,
            nv.moe_nvfp4_gate_up_swiglu_grouped(
                &mut fx.sink,
                &pod!(with gu_grp; act_p0 => cap, act_p1 => 0.0),
                None,
                &[]
            )
        );
    }
    dispatched!(
        fx,
        nv.moe_nvfp4_down_grouped_stage1(&mut fx.sink, &dn_s1, None, &[])
    );
    dispatched!(
        fx,
        nv.moe_nvfp4_down_grouped_accum(&mut fx.sink, &dn_s1, &dn_s2, None, &[])
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn run_moe_w4_w3_and_g32(cat: &KernelCatalog, fx: &mut Fixture) {
    let moe = MoeKernels::new(cat);
    let (b, g) = (fx.b, fx.grp);
    let gu_m1 = pod!(MoeM1GateUpParams; x => b[0], experts_qw => b[1], experts_sc => b[2], active_expert_ids => b[3], out_mid => b[4], inter => 256);
    let dn_m1 = pod!(MoeM1DownAccumParams; x_mid => b[4], experts_qw => b[1], experts_sc => b[2], active_expert_ids => b[3], active_expert_weights => b[5], y => b[6], num_active => 8, hidden => 2048, inter => 256);
    let gu_grp = pod!(MoeGroupedGateUpParams; x => b[0], experts_qw => b[1], experts_sc => b[2], group_slots => g[0], group_tok_cnt => g[1], group_tok_ids => g[2], group_pair_ids => g[3], out_mid => b[4], num_groups => 4, group_stride => 4, inter => 256, hidden => 2048);
    let dn_s1 = pod!(MoeGroupedDownStage1Params; x_mid => b[4], experts_qw => b[1], experts_sc => b[2], group_slots => g[0], group_tok_cnt => g[1], group_pair_ids => g[3], group_tok_wts => g[4], pair_out_half => b[5], num_groups => 6, group_stride => 4, hidden => 2048, inter => 1024);

    for (cap, sk, hidden) in [(0.0, 0, 2048), (7.0, 4, 512), (0.0, 0, 384)] {
        dispatched!(
            fx,
            moe.moe_w4a16_gate_up_swiglu(
                &mut fx.sink,
                &pod!(with gu_m1; act_p0 => cap, act_p1 => cap),
                4,
                hidden,
                sk
            )
        );
    }
    for (cap, sk) in [(0.0, 0), (7.0, 4)] {
        let p = pod!(with gu_m1; inter => 1024, act_p0 => cap, act_p1 => cap);
        dispatched!(
            fx,
            moe.moe_w3a16_gate_up_swiglu(&mut fx.sink, &p, (8, 2048), sk, None, &[])
        );
        dispatched!(
            fx,
            moe.moe_w4a16_g32_asym_gate_up_swiglu(&mut fx.sink, &p, (8, 2048), sk, None, &[])
        );
        dispatched!(
            fx,
            moe.moe_w4a16_g32_asym_up_relu2(&mut fx.sink, &p, (8, 2048), sk, None, &[])
        );
    }

    dispatched!(
        fx,
        moe.moe_w4a16_down_accum(&mut fx.sink, &pod!(with dn_m1; inter => 1024), 4, None, &[])
    );
    for (inter, res, sk) in [(256, b[0], 0), (192, 0, 0), (256, 0, 4)] {
        dispatched!(
            fx,
            moe.moe_w3a16_down_accum(
                &mut fx.sink,
                &pod!(with dn_m1; inter => inter, residual_add => res),
                sk
            )
        );
    }
    dispatched!(
        fx,
        moe.moe_w4a16_g32_asym_down_accum(
            &mut fx.sink,
            &pod!(with dn_m1; inter => 1024, residual_add => b[0]),
            2,
            None,
            &[]
        )
    );

    fx.run_noop("moe_gate_up_swiglu_grouped ng=0", |s| {
        moe.moe_gate_up_swiglu_grouped(s, false, &pod!(with gu_grp; num_groups => 0))
    });
    for (is_w3, ng, hidden, cap) in [
        (false, 4, 2048, 0.0),
        (false, 4, 512, 7.0),
        (false, 4, 384, 0.0),
        (false, 130, 2048, 7.0),
        (true, 4, 1024, 0.0),
        (true, 4, 256, 7.0),
        (true, 4, 192, 0.0),
        (true, 130, 1024, 7.0),
    ] {
        dispatched!(
            fx,
            moe.moe_gate_up_swiglu_grouped(
                &mut fx.sink,
                is_w3,
                &pod!(with gu_grp; num_groups => ng, hidden => hidden, act_p0 => cap, act_p1 => cap)
            )
        );
    }
    for cap in [0.0, 7.0] {
        dispatched!(
            fx,
            moe.moe_w4a16_g32_asym_gate_up_swiglu_grouped(
                &mut fx.sink,
                &pod!(with gu_grp; num_groups => 6, inter => 1024, act_p0 => cap),
                None,
                &[]
            )
        );
        dispatched!(
            fx,
            moe.moe_w4a16_g32_asym_up_relu2_grouped(
                &mut fx.sink,
                &pod!(with gu_grp; num_groups => 6, inter => 1024, act_p0 => cap),
                None,
                &[]
            )
        );
    }

    let mk_s2 = |m, hidden, res| args!(MoeDownReduceArgs; pair_out_half => b[5], tok_hot_cnt => b[8], tok_hot_pair_ids => b[9], y => b[6], m => m, top_k => 8, hidden => hidden, residual_add => res);
    for (is_w3, m, hidden, inter, res) in [
        (false, 4, 2048, 1024, Some(b[7])),
        (false, 4, 80, 640, None),
        (false, 4, 2048, 256, None),
        (false, 16, 2048, 1024, None),
        (true, 4, 2048, 512, Some(b[7])),
        (true, 16, 80, 512, None),
    ] {
        dispatched!(
            fx,
            moe.moe_down_grouped_accum(
                &mut fx.sink,
                is_w3,
                &pod!(with dn_s1; hidden => hidden, inter => inter),
                &mk_s2(m, hidden, res)
            )
        );
    }
    for hidden in [2048, 2064] {
        dispatched!(
            fx,
            moe.moe_w4a16_down_reduce_stage2(&mut fx.sink, &mk_s2(4, hidden, None), None, &[])
        );
    }
    dispatched!(
        fx,
        moe.moe_w4a16_g32_asym_down_grouped_stage1(&mut fx.sink, &dn_s1, None, &[])
    );
    dispatched!(
        fx,
        moe.moe_w4a16_g32_asym_down_grouped_accum(
            &mut fx.sink,
            &dn_s1,
            &mk_s2(4, 2048, None),
            None,
            &[]
        )
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn run_moe_hc_meta_and_routers(cat: &KernelCatalog, fx: &mut Fixture) {
    let moe = MoeKernels::new(cat);
    let (b, g) = (fx.b, fx.grp);

    let hc_acc = pod!(MoeW4a16DownAccumHcInjectParams; x_mid => b[0], experts_qw => b[1], experts_sc => b[2], active_expert_ids => b[3], active_expert_weights => b[4], x_hc => b[5], mlp_post => b[6], shared_out => b[7], sh_post => b[8], num_active => 8, hidden => 2048, inter => 1024);
    dispatched!(
        fx,
        moe.moe_w4a16_down_accum_hc_inject(&mut fx.sink, &hc_acc, 2, None, &[])
    );

    let hc_red = pod!(MoeDownReduceHcInjectParams; pair_out_half => b[0], tok_hot_cnt => b[1], tok_hot_pair_ids => b[2], x_hc => b[3], mlp_post => b[4], m => 2, top_k => 8, hidden => 2048, mlp_post_stride => 4, sh_post_stride => 4);
    for (hidden, shared_out, sh_post) in [(2048, b[5], b[6]), (2064, 0, 0)] {
        dispatched!(
            fx,
            moe.moe_w4a16_down_reduce_stage2_hc_inject(
                &mut fx.sink,
                &pod!(with hc_red; hidden => hidden, shared_out => shared_out, sh_post => sh_post),
                None,
                &[]
            )
        );
    }
    let sh_dn = pod!(with hc_red; x_hc => b[6], mlp_post => b[7], sh_post => b[8], shared_mid => b[3], shared_dn_qw => b[4], shared_dn_sc => b[5], inter => 1024);
    dispatched!(
        fx,
        moe.moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(&mut fx.sink, &sh_dn, 4, None, &[])
    );

    for (m, sk, sh) in [(2, 2, true), (4, 1, false)] {
        let p = pod!(MoeW4a16DownMbHcInjectParams; x_mid => b[0], experts_qw => b[1], experts_sc => b[2], group_slots => g[0], group_tok_cnt => g[1], tok_hot_cnt => b[3], group_pair_ids => g[3], group_tok_wts => g[4], x_hc => b[4], mlp_post => b[5], sh_post => if sh { b[6] } else { 0 }, shared_mid => if sh { b[7] } else { 0 }, shared_dn_qw => if sh { b[8] } else { 0 }, shared_dn_sc => if sh { b[0] } else { 0 }, num_groups => 8, inter => 1024, hidden => 2048, mlp_post_stride => 4, sh_post_stride => 4);
        dispatched!(
            fx,
            moe.moe_w4a16_down_mb_hc_inject(&mut fx.sink, &p, m, sk, None, &[])
        );
    }
    let grp_s1 = pod!(MoeGroupedDownStage1Params; x_mid => b[0], experts_qw => b[1], experts_sc => b[2], group_slots => g[0], group_tok_cnt => g[1], group_pair_ids => g[3], group_tok_wts => g[4], pair_out_half => b[5], num_groups => 6, hidden => 2048, inter => 512);
    for (m, sh) in [(1, true), (3, true), (16, false)] {
        let p2 = pod!(with hc_red; pair_out_half => b[5], tok_hot_cnt => b[6], tok_hot_pair_ids => b[7], x_hc => b[8], mlp_post => b[9], sh_post => b[10], shared_out => if sh { 0 } else { b[11] }, shared_mid => if sh { b[11] } else { 0 }, shared_dn_qw => if sh { b[12] } else { 0 }, shared_dn_sc => if sh { b[13] } else { 0 }, m => m, inter => 512);
        dispatched!(
            fx,
            moe.moe_w4a16_down_grouped_accum_hc_inject(&mut fx.sink, &grp_s1, &p2)
        );
    }

    dispatched!(
        fx,
        moe.moe_build_hot_pack_dev(
            &mut fx.sink,
            b[0],
            b[1],
            Some(b[2]),
            b[3],
            b[4],
            b[5],
            Some(b[6]),
            8,
            None,
            &[]
        )
    );
    dispatched!(
        fx,
        moe.moe_build_batch_hot_meta_dev(
            &mut fx.sink,
            b[0],
            b[1],
            Some(b[2]),
            b[3],
            b[4],
            4,
            8,
            None,
            &[]
        )
    );
    let pf_meta = args!(MoeBuildPrefillHotMetaParams; d_routed_ids => b[0], d_routed_wts => b[1], d_k_eff => 0, d_slot_table_layer => b[2], group_slots => g[0], group_tok_cnt => g[1], group_tok_ids => g[2], group_pair_ids => g[3], group_tok_wts => g[4], tok_hot_cnt => b[3], tok_hot_pair_ids => b[4], m => 16, num_experts => 128, top_k => 8, max_groups_bound => 128);
    dispatched!(
        fx,
        moe.moe_build_prefill_hot_meta_dev(&mut fx.sink, &pf_meta, None, &[])
    );

    let sh_gu = pod!(MoeRouterStage1SharedGuParams; x => b[0], router_w => b[1], logits_scratch => b[2], shared_gu_qw => b[3], shared_gu_sc => b[4], shared_mid => b[5], num_experts => 128, hidden => 2048, sh_inter => 256);
    for (m, bias) in [(1, 0), (4, b[6])] {
        dispatched!(
            fx,
            moe.moe_router_stage1_with_shared_gu(
                &mut fx.sink,
                &pod!(with sh_gu; router_bias => bias),
                m
            )
        );
    }
    for (ne, m, full) in [(128, 1, true), (512, 1, false), (256, 4, false)] {
        let p = pod!(MoeRouter512Stage2Params; x => b[0], logits_scratch => b[2], out_ids => b[7], out_wts => b[8], out_k_eff => if full { b[9] } else { 0 }, shared_gate_w => if full { b[10] } else { 0 }, mlp_hc_post => if full { b[11] } else { 0 }, out_shared_hc_post => if full { b[12] } else { 0 }, slot_table_layer => if full { b[13] } else { 0 }, out_hot_slots => if full { g[0] } else { 0 }, out_hot_wts => if full { g[1] } else { 0 }, num_experts => ne, hidden => 2048, top_k => 8, moe_min_k => 8, use_sigmoid => u32::from(full), norm_topk_prob => 1, broadcast_mlp_post => u32::from(!full), route_scale => 1.0);
        dispatched!(
            fx,
            moe.moe_router_512_topk_with_hot_pack(
                &mut fx.sink,
                b[1],
                full.then_some(b[6]),
                &p,
                m,
                (full || m == 4).then_some(&sh_gu)
            )
        );
    }
    for (m, sh) in [(2, true), (3, false), (4, false)] {
        let p = pod!(MoeRouter512Stage2Params; x => b[0], logits_scratch => b[2], out_ids => b[7], out_wts => b[8], out_k_eff => if sh { b[9] } else { 0 }, shared_gate_w => if sh { b[10] } else { 0 }, mlp_hc_post => if sh { b[11] } else { 0 }, out_shared_hc_post => if sh { b[12] } else { 0 }, slot_table_layer => b[13], out_batch_meta => g[0], num_experts => 256, hidden => 2048, top_k => 8, moe_min_k => 8, use_sigmoid => u32::from(sh), norm_topk_prob => 1, broadcast_mlp_post => u32::from(sh), route_scale => 1.0);
        dispatched!(
            fx,
            moe.moe_router_512_topk_mb_with_batch_meta(
                &mut fx.sink,
                b[1],
                None,
                &p,
                m,
                sh.then_some(&sh_gu)
            )
        );
    }
    for (m, sh) in [(16, true), (10, false)] {
        let p = pod!(MoeRouter512Stage2Params; x => b[0], logits_scratch => b[2], out_ids => b[7], out_wts => b[8], out_k_eff => if sh { b[9] } else { 0 }, shared_gate_w => if sh { b[10] } else { 0 }, mlp_hc_post => if sh { b[11] } else { 0 }, out_shared_hc_post => if sh { b[12] } else { 0 }, m => m, num_experts => 128, hidden => 2048, top_k => 8, moe_min_k => 8, use_sigmoid => u32::from(sh), norm_topk_prob => u32::from(sh), broadcast_mlp_post => u32::from(sh), route_scale => 1.0);
        dispatched!(
            fx,
            moe.moe_router_512_topk_prefill(&mut fx.sink, b[1], sh.then_some(b[6]), &p)
        );
    }
}

#[test]
fn w4a16_and_g32_asym_ops_validate_against_schema() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    run_w4a16_and_g32_asym(&cat, &mut fx);
    assert!(fx.sink.launch_count() > 0);
}

#[test]
fn mxfp4_and_nvfp4_ops_validate_against_schema() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    run_mxfp4_and_nvfp4(&cat, &mut fx);
    assert!(fx.sink.launch_count() > 0);
}

struct LowBitGroupedCase {
    ng: i32,
    gs: i32,
    m: i32,
    inter: i32,
    hidden: i32,
    gu: (&'static str, u32),
    dn: (&'static str, u32),
}

const LOWBIT_MOE_GROUPED_CASES: &[LowBitGroupedCase] = &[
    LowBitGroupedCase {
        ng: 16,
        gs: 8,
        m: 2,
        inter: 512,
        hidden: 2048,
        gu: ("gate_up_grouped_verify", 256),
        dn: ("down_grouped_verify_stage1", 256),
    },
    LowBitGroupedCase {
        ng: 24,
        gs: 3,
        m: 3,
        inter: 512,
        hidden: 2048,
        gu: ("gate_up_grouped_verify", 384),
        dn: ("down_grouped_verify_stage1", 384),
    },
    LowBitGroupedCase {
        ng: 32,
        gs: 8,
        m: 4,
        inter: 512,
        hidden: 2048,
        gu: ("gate_up_grouped_verify", 512),
        dn: ("down_grouped_verify_stage1", 512),
    },
    LowBitGroupedCase {
        ng: 288,
        gs: 8,
        m: 64,
        inter: 512,
        hidden: 2048,
        gu: ("gate_up_grouped_xmx", 576),
        dn: ("down_grouped_xmx_stage1", 2304),
    },
    LowBitGroupedCase {
        ng: 16,
        gs: 8,
        m: 2,
        inter: 256,
        hidden: 512,
        gu: ("gate_up_grouped_xmx", 16),
        dn: ("down_grouped_xmx_stage1", 32),
    },
];

fn run_lowbit_moe_grouped(cat: &KernelCatalog, fx: &mut Fixture) {
    let lut_base = cat.lowbit_lut_addr(0).unwrap();
    fx.sink
        .register_range(
            "lowbit_lut",
            lut_base,
            xedeek_core::quant::lowbit_luts::LOWBIT_LUT_TOTAL_BYTES as u64,
        )
        .unwrap();
    let lb = LowBitKernels::new(cat);
    let (b, g) = (fx.b, fx.grp);
    for fmt in [
        ExpertQuant::Iq4Xs,
        ExpertQuant::Q3K,
        ExpertQuant::Iq3Xxs,
        ExpertQuant::Iq3S,
        ExpertQuant::Q2K,
        ExpertQuant::Q2_0,
        ExpertQuant::Iq2Xxs,
        ExpertQuant::Iq2Xs,
        ExpertQuant::Iq2S,
    ] {
        for c in LOWBIT_MOE_GROUPED_CASES {
            let gu = pod!(MoeGroupedGateUpParams; x => b[0], experts_qw => b[1], experts_sc => b[2], group_slots => g[0], group_tok_cnt => g[1], group_tok_ids => g[2], group_pair_ids => g[3], out_mid => b[4], num_groups => c.ng, group_stride => c.gs, inter => c.inter, hidden => c.hidden);
            dispatched!(
                fx,
                lb.moe_grouped_gate_up_swiglu(&mut fx.sink, fmt, &gu, None, &[])
            );
            let gu_l = fx.sink.last_launch().unwrap();
            assert!(
                gu_l.kernel_name.contains(c.gu.0),
                "{fmt:?} ng={} gs={}: expected `{}`, got `{}`",
                c.ng,
                c.gs,
                c.gu.0,
                gu_l.kernel_name
            );
            assert_eq!(gu_l.group_count.x, c.gu.1);

            let dn = pod!(MoeGroupedDownStage1Params; x_mid => b[4], experts_qw => b[1], experts_sc => b[2], group_slots => g[0], group_tok_cnt => g[1], group_pair_ids => g[3], group_tok_wts => g[4], pair_out_half => b[5], num_groups => c.ng, group_stride => c.gs, hidden => c.hidden, inter => c.inter);
            let red = args!(MoeDownReduceArgs; pair_out_half => b[5], tok_hot_cnt => b[8], tok_hot_pair_ids => b[9], y => b[6], m => c.m, top_k => 8, hidden => c.hidden, residual_add => Some(b[7]));
            dispatched!(
                fx,
                lb.moe_grouped_down_accum(&mut fx.sink, fmt, &dn, &red, None, &[])
            );
            let dn_l = &fx.sink.launches()[fx.sink.launch_count() - 2];
            assert!(
                dn_l.kernel_name.contains(c.dn.0),
                "{fmt:?} m={} ng={}: expected `{}`, got `{}`",
                c.m,
                c.ng,
                c.dn.0,
                dn_l.kernel_name
            );
            assert_eq!(dn_l.group_count.x, c.dn.1);
        }
    }
}

#[test]
fn lowbit_moe_grouped_verify_and_prefill_validate_against_schema() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    run_lowbit_moe_grouped(&cat, &mut fx);
    assert!(fx.sink.launch_count() > 0);
}

#[test]
fn moe_w4_w3_g32_and_router_ops_validate_against_schema() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    run_moe_w4_w3_and_g32(&cat, &mut fx);
    run_moe_hc_meta_and_routers(&cat, &mut fx);
    assert!(fx.sink.launch_count() > 0);
}

const ALL_EXPERT_QUANTS: [ExpertQuant; 15] = [
    ExpertQuant::W4A16G128,
    ExpertQuant::W3A16G64,
    ExpertQuant::W4A16G32Asym,
    ExpertQuant::Nvfp4G16,
    ExpertQuant::Mxfp4G32,
    ExpertQuant::Mxfp8G32,
    ExpertQuant::Iq4Xs,
    ExpertQuant::Q3K,
    ExpertQuant::Iq3Xxs,
    ExpertQuant::Iq3S,
    ExpertQuant::Q2K,
    ExpertQuant::Q2_0,
    ExpertQuant::Iq2Xxs,
    ExpertQuant::Iq2Xs,
    ExpertQuant::Iq2S,
];

fn k_align_for(q: ExpertQuant) -> i32 {
    match q {
        ExpertQuant::W4A16G128 => 128,
        ExpertQuant::W3A16G64 | ExpertQuant::Nvfp4G16 | ExpertQuant::Mxfp4G32 => 64,
        ExpertQuant::W4A16G32Asym | ExpertQuant::Mxfp8G32 => 32,
        ExpertQuant::Iq4Xs
        | ExpertQuant::Q3K
        | ExpertQuant::Iq3Xxs
        | ExpertQuant::Iq3S
        | ExpertQuant::Q2K
        | ExpertQuant::Q2_0
        | ExpertQuant::Iq2Xxs
        | ExpertQuant::Iq2Xs
        | ExpertQuant::Iq2S => 256,
    }
}

fn dispatch_moe_gu_for_regime(
    cat: &KernelCatalog,
    fx: &mut Fixture,
    q: ExpertQuant,
    m: i32,
    ng: i32,
    inter: i32,
    hidden: i32,
) {
    let (b, g) = (fx.b, fx.grp);
    let moe = MoeKernels::new(cat);
    let nv = Nvfp4Kernels::new(cat);
    let mx = Mxfp4Kernels::new(cat);
    let dq = DenseQuantKernels::new(cat);
    let lb = LowBitKernels::new(cat);
    if m == 1 {
        let p = pod!(MoeM1GateUpParams; x => b[0], experts_qw => b[1], experts_sc => b[2], experts_global_scales => b[3], experts_bias => b[3], active_expert_ids => b[4], out_mid => b[5], inter => inter);
        dispatched!(
            fx,
            match q {
                ExpertQuant::W4A16G128 => {
                    moe.moe_w4a16_gate_up_swiglu(&mut fx.sink, &p, 8, hidden, 0)
                }
                ExpertQuant::W3A16G64 => {
                    moe.moe_w3a16_gate_up_swiglu(&mut fx.sink, &p, (8, hidden), 0, None, &[])
                }
                ExpertQuant::W4A16G32Asym => moe.moe_w4a16_g32_asym_gate_up_swiglu(
                    &mut fx.sink,
                    &p,
                    (8, hidden),
                    0,
                    None,
                    &[],
                ),
                ExpertQuant::Nvfp4G16 => {
                    nv.moe_nvfp4_gate_up_swiglu(&mut fx.sink, &p, (8, hidden), 0, None, &[])
                }
                ExpertQuant::Mxfp4G32 => {
                    mx.moe_mxfp4_gate_up_swiglu(&mut fx.sink, &p, 8, hidden, None, &[])
                }
                ExpertQuant::Mxfp8G32 => {
                    dq.moe_mxfp8_gate_up_swiglu(&mut fx.sink, &p, (8, hidden), 0, None, &[])
                }
                _ => lb.moe_m1_gate_up_swiglu(&mut fx.sink, q, &p, (8, hidden), None, &[]),
            }
        );
    } else {
        let p = pod!(MoeGroupedGateUpParams; x => b[0], experts_qw => b[1], experts_sc => b[2], experts_global_scales => b[3], experts_bias => b[3], group_slots => g[0], group_tok_cnt => g[1], group_tok_ids => g[2], group_pair_ids => g[3], out_mid => b[5], num_groups => ng, group_stride => 8, inter => inter, hidden => hidden);
        dispatched!(
            fx,
            match q {
                ExpertQuant::W4A16G128 => moe.moe_gate_up_swiglu_grouped(&mut fx.sink, false, &p),
                ExpertQuant::W3A16G64 => moe.moe_gate_up_swiglu_grouped(&mut fx.sink, true, &p),
                ExpertQuant::W4A16G32Asym => {
                    moe.moe_w4a16_g32_asym_gate_up_swiglu_grouped(&mut fx.sink, &p, None, &[])
                }
                ExpertQuant::Nvfp4G16 => {
                    nv.moe_nvfp4_gate_up_swiglu_grouped(&mut fx.sink, &p, None, &[])
                }
                ExpertQuant::Mxfp4G32 => {
                    mx.moe_mxfp4_gate_up_swiglu_grouped(&mut fx.sink, &p, None, &[])
                }
                ExpertQuant::Mxfp8G32 => {
                    dq.moe_mxfp8_gate_up_swiglu_grouped(&mut fx.sink, &p, None, &[])
                }
                _ => lb.moe_grouped_gate_up_swiglu(&mut fx.sink, q, &p, None, &[]),
            }
        );
    }
}

fn dispatch_moe_dn_for_regime(
    cat: &KernelCatalog,
    fx: &mut Fixture,
    q: ExpertQuant,
    m: i32,
    ng: i32,
    inter: i32,
    hidden: i32,
) {
    let (b, g) = (fx.b, fx.grp);
    let moe = MoeKernels::new(cat);
    let nv = Nvfp4Kernels::new(cat);
    let mx = Mxfp4Kernels::new(cat);
    let dq = DenseQuantKernels::new(cat);
    let lb = LowBitKernels::new(cat);
    if m == 1 {
        let p = pod!(MoeM1DownAccumParams; x_mid => b[5], experts_qw => b[1], experts_sc => b[2], experts_global_scales => b[3], active_expert_ids => b[4], active_expert_weights => b[6], y => b[7], num_active => 8, hidden => hidden, inter => inter);
        dispatched!(
            fx,
            match q {
                ExpertQuant::W4A16G128 => moe.moe_w4a16_down_accum(&mut fx.sink, &p, 0, None, &[]),
                ExpertQuant::W3A16G64 => moe.moe_w3a16_down_accum(&mut fx.sink, &p, 0),
                ExpertQuant::W4A16G32Asym => {
                    moe.moe_w4a16_g32_asym_down_accum(&mut fx.sink, &p, 0, None, &[])
                }
                ExpertQuant::Nvfp4G16 => nv.moe_nvfp4_down_accum(&mut fx.sink, &p, 0, None, &[]),
                ExpertQuant::Mxfp4G32 => mx.moe_mxfp4_down_accum(&mut fx.sink, &p, None, &[]),
                ExpertQuant::Mxfp8G32 => dq.moe_mxfp8_down_accum(&mut fx.sink, &p, 0, None, &[]),
                _ => lb.moe_m1_down_accum(&mut fx.sink, q, &p, None, &[]),
            }
        );
    } else {
        let s1 = pod!(MoeGroupedDownStage1Params; x_mid => b[5], experts_qw => b[1], experts_sc => b[2], experts_global_scales => b[3], experts_bias => b[3], group_slots => g[0], group_tok_cnt => g[1], group_pair_ids => g[3], group_tok_wts => g[4], pair_out_half => b[6], num_groups => ng, group_stride => 8, hidden => hidden, inter => inter);
        let s2 = args!(MoeDownReduceArgs; pair_out_half => b[6], tok_hot_cnt => b[8], tok_hot_pair_ids => b[9], y => b[7], m => m, top_k => 8, hidden => hidden, residual_add => None);
        dispatched!(
            fx,
            match q {
                ExpertQuant::W4A16G128 => moe.moe_down_grouped_accum(&mut fx.sink, false, &s1, &s2),
                ExpertQuant::W3A16G64 => moe.moe_down_grouped_accum(&mut fx.sink, true, &s1, &s2),
                ExpertQuant::W4A16G32Asym => {
                    moe.moe_w4a16_g32_asym_down_grouped_accum(&mut fx.sink, &s1, &s2, None, &[])
                }
                ExpertQuant::Nvfp4G16 => {
                    nv.moe_nvfp4_down_grouped_accum(&mut fx.sink, &s1, &s2, None, &[])
                }
                ExpertQuant::Mxfp4G32 => {
                    mx.moe_mxfp4_down_grouped_accum(&mut fx.sink, &s1, &s2, None, &[])
                }
                ExpertQuant::Mxfp8G32 => {
                    dq.moe_mxfp8_down_grouped_accum(&mut fx.sink, &s1, &s2, None, &[])
                }
                _ => lb.moe_grouped_down_accum(&mut fx.sink, q, &s1, &s2, None, &[]),
            }
        );
    }
}

fn assert_launch_regime(
    label: &str,
    q: ExpertQuant,
    m: i32,
    ng: i32,
    want: MoeExecutionRegime,
    wgs_per_group: i32,
    launch: &xedeek_gpu::RecordedLaunch,
) {
    if want == MoeExecutionRegime::SmallBatchVerify {
        assert!(
            launch.group_count.x >= 128,
            "{label} occupancy regression for {q:?} M={m}: total_wgs={} < 128 ({})",
            launch.group_count.x,
            launch.kernel_name
        );
        assert!(
            !launch.kernel_name.contains("xmx"),
            "{label} SmallBatchVerify must not route to XMX for {q:?} M={m}: {}",
            launch.kernel_name
        );
        assert_eq!(launch.group_count.x, (ng * wgs_per_group) as u32);
    } else if want == MoeExecutionRegime::PrefillXmx {
        assert!(
            launch.kernel_name.contains("xmx"),
            "{label} PrefillXmx must route to XMX for {q:?} M={m}: {}",
            launch.kernel_name
        );
    }
}

fn assert_moe_occupancy_matrix_all_14_formats(cat: &KernelCatalog, fx: &mut Fixture) {
    let lut_base = cat.lowbit_lut_addr(0).unwrap();
    fx.sink
        .register_range(
            "lowbit_lut_matrix",
            lut_base,
            xedeek_core::quant::lowbit_luts::LOWBIT_LUT_TOTAL_BYTES as u64,
        )
        .unwrap();
    let (hidden, inter) = (2048, 512);
    for q in ALL_EXPERT_QUANTS {
        let ka = k_align_for(q);
        for (m, ng, want) in [
            (1, 0, MoeExecutionRegime::SingleToken),
            (2, 16, MoeExecutionRegime::SmallBatchVerify),
            (4, 32, MoeExecutionRegime::SmallBatchVerify),
            (64, 288, MoeExecutionRegime::PrefillXmx),
        ] {
            let (gu_kg, dn_kg, gs) = (hidden / ka, inter / ka, if m == 1 { 0 } else { 8 });
            let xe_cores = cat.xe_cores();
            assert_eq!(
                classify_moe_regime(
                    q,
                    MoeProjection::GateUpSwiGlu,
                    Some(m),
                    ng,
                    gs,
                    gu_kg,
                    xe_cores
                ),
                want,
                "GU regime mismatch for {q:?} M={m}"
            );
            assert_eq!(
                classify_moe_regime(
                    q,
                    MoeProjection::DownStage1,
                    Some(m),
                    ng,
                    gs,
                    dn_kg,
                    xe_cores
                ),
                want,
                "DN regime mismatch for {q:?} M={m}"
            );
            let gu_res =
                resolve_moe_kernel(q, MoeProjection::GateUpSwiGlu, want, gu_kg, inter / 16)
                    .unwrap();
            let dn_res =
                resolve_moe_kernel(q, MoeProjection::DownStage1, want, dn_kg, hidden / 16).unwrap();

            dispatch_moe_gu_for_regime(cat, fx, q, m, ng, inter, hidden);
            let gu_l = fx.sink.last_launch().unwrap();
            assert_launch_regime("GU", q, m, ng, want, gu_res.wgs_per_group, gu_l);

            dispatch_moe_dn_for_regime(cat, fx, q, m, ng, inter, hidden);
            let dn_l = if m == 1 {
                fx.sink.last_launch().unwrap()
            } else {
                &fx.sink.launches()[fx.sink.launch_count() - 2]
            };
            assert_launch_regime("DN", q, m, ng, want, dn_res.wgs_per_group, dn_l);
        }
    }
}

#[test]
fn moe_orthogonal_matrix_enforces_small_batch_verify_occupancy_across_all_14_formats() {
    let (cat, strict) = load_catalog();
    let mut fx = Fixture::new(strict);
    assert_moe_occupancy_matrix_all_14_formats(&cat, &mut fx);
    assert!(fx.sink.launch_count() > 0);
}

#[test]
fn classify_moe_regime_scales_occupancy_threshold_by_arch_xe_cores() {
    use xedeek_core::ExpertQuant;
    use xedeek_gpu::{GpuArchSpec, INTEL_PCI_VENDOR_ID};

    let acm_g10 = GpuArchSpec::from_pci_id(INTEL_PCI_VENDOR_ID, 0x56a0).unwrap();
    let bmg_g21 = GpuArchSpec::from_pci_id(INTEL_PCI_VENDOR_ID, 0xe20b).unwrap();
    let acm_g11 = GpuArchSpec::from_pci_id(INTEL_PCI_VENDOR_ID, 0x56a5).unwrap();

    // 96 groups is <= 4*32 (128) on ACM-G10 (Verify), but > 4*20 (80) on BMG-G21 (PrefillXmx).
    assert_eq!(
        classify_moe_regime(
            ExpertQuant::W4A16G128,
            MoeProjection::GateUpSwiGlu,
            Some(4),
            96,
            8,
            16,
            acm_g10.xe_cores,
        ),
        MoeExecutionRegime::SmallBatchVerify
    );
    assert_eq!(
        classify_moe_regime(
            ExpertQuant::W4A16G128,
            MoeProjection::GateUpSwiGlu,
            Some(4),
            96,
            8,
            16,
            bmg_g21.xe_cores,
        ),
        MoeExecutionRegime::PrefillXmx
    );
    // 40 groups is <= 4*20 (80) on BMG-G21 (Verify), but > 4*8 (32) on ACM-G11 (PrefillXmx).
    assert_eq!(
        classify_moe_regime(
            ExpertQuant::W4A16G128,
            MoeProjection::GateUpSwiGlu,
            Some(4),
            40,
            8,
            16,
            bmg_g21.xe_cores,
        ),
        MoeExecutionRegime::SmallBatchVerify
    );
    assert_eq!(
        classify_moe_regime(
            ExpertQuant::W4A16G128,
            MoeProjection::GateUpSwiGlu,
            Some(4),
            40,
            8,
            16,
            acm_g11.xe_cores,
        ),
        MoeExecutionRegime::PrefillXmx
    );
}
