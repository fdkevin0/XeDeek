use super::*;
use xedeek_core::quant::nvfp4::{interleave_nvfp4_gate_up, quantize_pack_nvfp4_g16};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_core::TensorDType;
use xedeek_cpu::{CpuMoeEngine, Nvfp4ExpertGroup, Nvfp4ExpertView};

#[test]
fn expert_quant_conversions_and_sizing() {
    assert_eq!(
        ExpertQuant::from_tensor_dtype(TensorDType::W3A16G64).unwrap(),
        ExpertQuant::W3A16G64
    );
    assert_eq!(
        ExpertQuant::from_tensor_dtype(TensorDType::W4A16G128).unwrap(),
        ExpertQuant::W4A16G128
    );
    assert_eq!(
        ExpertQuant::from_tensor_dtype(TensorDType::Nvfp4G16).unwrap(),
        ExpertQuant::Nvfp4G16
    );
    assert!(ExpertQuant::from_tensor_dtype(TensorDType::F16).is_err());

    assert_eq!(
        expert_quant_cpu_moe_fmt(ExpertQuant::W3A16G64),
        Some(MoeWeightFormat::W3A16G64)
    );
    assert_eq!(
        expert_quant_cpu_moe_fmt(ExpertQuant::W4A16G128),
        Some(MoeWeightFormat::W4A16G128)
    );
    assert_eq!(expert_quant_cpu_moe_fmt(ExpertQuant::Nvfp4G16), None);
    assert_eq!(expert_quant_cpu_moe_fmt(ExpertQuant::Mxfp4G32), None);
    assert_eq!(
        ExpertQuant::from_tensor_dtype(TensorDType::Mxfp4G32).unwrap(),
        ExpertQuant::Mxfp4G32
    );
    assert_eq!(ExpertQuant::Mxfp4G32.label(), "mxfp4_g32");

    let (n, k) = (256usize, 1024usize);
    assert_eq!(
        ExpertQuant::Nvfp4G16.qweight_u32_count(n, k),
        Nvfp4G16Spec::qweight_u32_count(n, k)
    );
    assert_eq!(
        ExpertQuant::Nvfp4G16.scale_bytes(n, k),
        Nvfp4G16Spec::scale_u8_count(n, k)
    );
    assert_eq!(ExpertQuant::W3A16G64.label(), "w3a16_g64");
    assert_eq!(ExpertQuant::W4A16G128.label(), "w4a16_g128");
    assert_eq!(ExpertQuant::Nvfp4G16.label(), "nvfp4_g16");
}

#[test]
fn qkv_scales_equal_and_nvfp4_part_offsets() {
    assert!(qkv_scales_equal([0.5, 0.5, 0.5]));
    assert!(!qkv_scales_equal([0.5, 0.25, 0.5]));

    let (q_dim, kv_dim, hidden) = (4096usize, 1024usize, 2048usize);
    let (k_qw, v_qw, k_sc, v_sc) = nvfp4_qkv_part_byte_offsets(q_dim, kv_dim, hidden);
    let q_qw_exp = (Nvfp4G16Spec::qweight_u32_count(q_dim, hidden) * 4) as u64;
    let k_qw_exp = (Nvfp4G16Spec::qweight_u32_count(kv_dim, hidden) * 4) as u64;
    let q_sc_exp = Nvfp4G16Spec::scale_u8_count(q_dim, hidden) as u64;
    let k_sc_exp = Nvfp4G16Spec::scale_u8_count(kv_dim, hidden) as u64;
    assert_eq!(k_qw, q_qw_exp);
    assert_eq!(v_qw, q_qw_exp + k_qw_exp);
    assert_eq!(k_sc, q_sc_exp);
    assert_eq!(v_sc, q_sc_exp + k_sc_exp);
}

#[test]
fn eval_cold_nvfp4_experts_matches_exact_analytical_swiglu_with_distinct_scales() {
    let (hidden, inter) = (64usize, 64usize);
    let gate_w = vec![0.25f32; inter * hidden];
    let up_w = vec![0.125f32; inter * hidden];
    let down_w = vec![0.0625f32; hidden * inter];

    let (g_qw, g_sc, gate_s2) = quantize_pack_nvfp4_g16(&gate_w, inter, hidden).unwrap();
    let (u_qw, u_sc, up_s2) = quantize_pack_nvfp4_g16(&up_w, inter, hidden).unwrap();
    let (gu_qw, gu_sc) =
        interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, inter, hidden).unwrap();
    let (dn_qw, dn_sc, down_s2) = quantize_pack_nvfp4_g16(&down_w, hidden, inter).unwrap();
    assert_ne!(gate_s2.to_bits(), up_s2.to_bits());

    let mut x_f16 = vec![f32_to_f16_bits(0.25f32); 2 * hidden];
    x_f16[hidden..].fill(f32_to_f16_bits(0.5f32));
    let mut y_f16 = vec![0u16; 2 * hidden];
    let group = Nvfp4ExpertGroup {
        expert: Nvfp4ExpertView {
            gate_up_qw: &gu_qw,
            gate_up_sc: &gu_sc,
            gate_s2,
            up_s2,
            down_qw: &dn_qw,
            down_sc: &dn_sc,
            down_s2,
        },
        token_indices: &[0, 1],
        route_weights: &[0.5, 0.25],
    };
    CpuMoeEngine::new(2)
        .eval_nvfp4_grouped_f16(&x_f16, 2, &[group], hidden, inter, 0.0, 0.0, &mut y_f16)
        .unwrap();

    let g0 = 4.0f32;
    let h0 = (g0 / (1.0 + (-g0).exp())) * 2.0;
    let exp0 = (64.0 * 0.0625 * h0) * 0.5;
    let g1 = 8.0f32;
    let h1 = (g1 / (1.0 + (-g1).exp())) * 4.0;
    let exp1 = (64.0 * 0.0625 * h1) * 0.25;

    let got0 = f16_bits_to_f32(y_f16[0]);
    let got0_last = f16_bits_to_f32(y_f16[hidden - 1]);
    let got1 = f16_bits_to_f32(y_f16[hidden]);
    let got1_last = f16_bits_to_f32(y_f16[2 * hidden - 1]);
    assert!((got0 - exp0).abs() < 0.05, "got0={got0} exp0={exp0}");
    assert_eq!(got0.to_bits(), got0_last.to_bits());
    assert!((got1 - exp1).abs() < 0.05, "got1={got1} exp1={exp1}");
    assert_eq!(got1.to_bits(), got1_last.to_bits());
}

#[test]
fn stream_overflow_cancels_the_producer_without_discarding_queued_tokens() {
    let (tx, mut rx) = mpsc::channel(1);
    let cancel = CancellationToken::new();
    let send = |tok| send_stream_event(&tx, TokenBatch::from_tokens(vec![tok]), &cancel);
    assert!(send(1));
    assert_eq!(rx.try_recv().unwrap().tokens, [1]);
    assert!(send(2));
    assert!(!send(3));
    assert!(cancel.is_cancelled());
    assert_eq!(rx.try_recv().unwrap().tokens, [2]);
    assert!(!send(4));
    drop(rx);
    let other = CancellationToken::new();
    assert!(!send_stream_event(
        &tx,
        TokenBatch::from_tokens(vec![5]),
        &other
    ));
    assert!(!other.is_cancelled());
}

#[test]
fn dev_slice_resolves_typed_views_and_dispatches_offline_kernel() {
    let mut x_arena = DeviceArena::new();
    let x_alloc = x_arena.reserve(2 * 256 * 2).unwrap();
    let w_alloc = x_arena.reserve(256 * 4).unwrap();
    x_arena.materialize_synthetic(0x2000_0000).unwrap();

    let mut y_arena = DeviceArena::new();
    let y_alloc = y_arena.reserve(2 * 256 * 2).unwrap();
    y_arena.materialize_synthetic(0x3000_0000).unwrap();

    let x_slice = DevSlice::from_alloc(&x_arena, x_alloc).unwrap();
    let w_slice = DevSlice::from_alloc(&x_arena, w_alloc).unwrap();
    let y_slice = DevSlice::from_alloc(&y_arena, y_alloc).unwrap();

    let cat = KernelCatalog::mock_all();
    let mut sink = xedeek_gpu::RecordingComputeSink::strict();
    sink.register_range("x_slab", 0x2000_0000, x_arena.total_reserved_bytes() as u64)
        .unwrap();
    sink.register_range("y_slab", 0x3000_0000, y_arena.total_reserved_bytes() as u64)
        .unwrap();

    xedeek_gpu::MiscKernels::new(&cat)
        .rmsnorm(
            &mut sink,
            x_slice.as_typed_ref::<u16>(&x_arena, 2 * 256).unwrap(),
            w_slice.as_typed_ref::<f32>(&x_arena, 256).unwrap(),
            y_slice.as_typed_mut::<u16>(&mut y_arena, 2 * 256).unwrap(),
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
        Some(x_slice.addr)
    );
    assert_eq!(
        sink.last_launch().unwrap().device_ptr(2),
        Some(y_slice.addr)
    );
    assert!(x_slice.as_typed_ref::<u16>(&x_arena, 2 * 256 + 1).is_err());
}
