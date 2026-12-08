//! Live A770 schema & launch smoke test for `kernels_ext` dispatch wrappers.

use xedeek_engine::kernels_ext::*;
use xedeek_l0::{AttnGateType, DeviceBuffer, KernelCatalog, L0Context, L0Runtime};

#[test]
fn kernels_ext_a770_smoke() {
    let dir = xedeek_l0::resolve_kernels_path();
    if !dir.exists() {
        return;
    }
    let Ok(ctx) = L0Context::new() else {
        return;
    };
    let catalog = KernelCatalog::load_from_dir(&ctx, &dir).unwrap();
    let mut rt = L0Runtime::new(ctx.clone());
    let sink = rt.compute().unwrap();

    // Allocate zeroed aligned dummy buffers so schema & real L0 launch validation both run safely.
    let mut buf_a = DeviceBuffer::alloc_aligned(&ctx, 16 * 1024 * 1024).unwrap();
    let mut buf_b = DeviceBuffer::alloc_aligned(&ctx, 16 * 1024 * 1024).unwrap();
    let mut buf_c = DeviceBuffer::alloc_aligned(&ctx, 4 * 1024 * 1024).unwrap();
    sink.fill_zero(&mut buf_a, None, &[]).unwrap();
    sink.fill_zero(&mut buf_b, None, &[]).unwrap();
    sink.fill_zero(&mut buf_c, None, &[]).unwrap();
    sink.synchronize().unwrap();
    let pa = buf_a.device_addr();
    let pb = buf_b.device_addr();
    let pc = buf_c.device_addr();

    // Test all strata kernels against live `.ze_info` + GPU launch!
    hc_input_mix(&catalog, sink, pa, pb, pc, 2560, 1, Some(pb), Some(pa)).unwrap();
    hc_block_inject(&catalog, sink, pa, pb, pc, pa, 2560, 1, None).unwrap();
    hc_dual_block_inject_with_residual(
        &catalog,
        sink,
        pa,
        pb,
        pc,
        Some(pb),
        Some(pc),
        pa,
        2560,
        1,
        Some(pb),
    )
    .unwrap();
    dhc_4stream_rmsnorm_inject_post(
        &catalog,
        sink,
        pa,
        pb,
        Some(pc),
        pb,
        Some(pc),
        2560,
        1e-6,
        1,
    )
    .unwrap();
    dhc_silu_pad(&catalog, sink, pa, pb, 320, 384, 1).unwrap();
    dhc_gated_mix(&catalog, sink, pa, pb, pc, 2560, 1).unwrap();
    gdn_ab_proj_f16(&catalog, sink, pa, pb, pb, pc, pc, 32, 2560, 1).unwrap();
    gdn_ab_proj_f16(&catalog, sink, pa, pb, pb, pc, pc, 4, 256, 4).unwrap();
    moe_router_512_topk(
        &catalog,
        sink,
        pa,
        pb,
        Some(pc),
        pc,
        pb,
        pc,
        Some(pc),
        512,
        2560,
        10,
        false,
        true,
        1.0,
        1.0,
        10,
        Some(pb),
        Some(pc),
        Some(pc),
        1,
        true,
    )
    .unwrap();
    real_ple_gate_conv_add(
        &catalog, sink, pa, pb, pb, pc, pc, pc, pc, pc, 2560, 0, 1e-6,
    )
    .unwrap();
    qsa_indexer_prep_qk(
        &catalog,
        sink,
        pa,
        Some(pb),
        Some(pc),
        Some(pc),
        Some(pb),
        1,
        0,
        None,
        4,
        1e-6,
    )
    .unwrap();
    qsa_indexer_prep_qk_batched(
        &catalog,
        sink,
        pa,
        Some(pb),
        Some(pc),
        Some(pc),
        Some(pb),
        Some(pc),
        4,
        0,
        None,
        4,
        1e-6,
    )
    .unwrap();
    qsa_indexer_score_topk(
        &catalog,
        sink,
        pa,
        pb,
        Some(pc),
        pc,
        pb,
        Some(pc),
        QsaIndexerLaunchParams {
            kv_len: 16,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    qsa_indexer_score_topk_batched(
        &catalog,
        sink,
        pa,
        pb,
        Some(pc),
        Some(pc),
        pc,
        pb,
        pc,
        4,
        64,
        2048,
        16,
        None,
        QsaIndexerLaunchParams {
            budget: 2048,
            ..Default::default()
        },
    )
    .unwrap();
    xedeek_l0::AttnKernels::new(&catalog)
        .gqa_sparse_decode_256(
            sink,
            pa,
            Some(pb),
            pb,
            pc,
            pb,
            pc,
            pc,
            pc,
            pc,
            2048,
            pa,
            1,
            24,
            2,
            AttnGateType::Sigmoid,
            None,
            &[],
        )
        .unwrap();
    xedeek_l0::AttnKernels::new(&catalog)
        .gqa_usm_sparse_decode_256(
            sink,
            pa,
            Some(pb),
            pb,
            pc,
            pb,
            pc,
            pc,
            2048,
            pb,
            pc,
            pb,
            pc,
            pc,
            pc,
            pc,
            2048,
            pa,
            1,
            24,
            2,
            AttnGateType::Sigmoid,
            None,
            &[],
        )
        .unwrap();

    // GEMV / GDN / QSA prefill / F16->F32
    xedeek_l0::W4a16Kernels::new(&catalog)
        .w4a16_linear_split(sink, pa, pb, pc, pc, 256, pb, 128, 0, 0, 16, 256, None, &[])
        .unwrap();
    xedeek_l0::W4a16Kernels::new(&catalog)
        .w4a16_linear_split(sink, pa, pb, pc, pc, 256, pb, 128, 0, 0, 32, 256, None, &[])
        .unwrap();
    fused_w4a16_gate_up_silu(&catalog, sink, pa, pb, pc, pc, 1, 640, 2560).unwrap();
    fused_w4a16_gate_up_silu(&catalog, sink, pa, pb, pc, pc, 4, 640, 2560).unwrap();
    fused_w4a16_gate_up_silu(&catalog, sink, pa, pb, pc, pc, 32, 640, 2560).unwrap();
    gdn_chunked_prefill(
        &catalog,
        sink,
        pa,
        Some(pb),
        pc,
        pc,
        pb,
        pb,
        pb,
        pb,
        pb,
        32,
        16,
        32,
        1e-6,
        1.0 / (128.0_f32).sqrt(),
        AttnGateType::Sigmoid,
    )
    .unwrap();
    gqa_prefill_256(
        &catalog,
        sink,
        pa,
        Some(pb),
        pb,
        pc,
        pb,
        pc,
        pc,
        pc,
        16,
        0,
        24,
        2,
        AttnGateType::Sigmoid,
    )
    .unwrap();
    f16_to_f32(&catalog, sink, pa, pb, 4096).unwrap();

    // MoE single + grouped (zeroed `group_tok_cnt` triggers immediate clean early-return after schema pass!)
    moe_w4a16_gate_up_swiglu(&catalog, sink, pa, pb, pc, pc, pc, 1, 128, 256, 0.0, 0.0, 0).unwrap();
    moe_gate_up_swiglu_grouped(
        &catalog, sink, true, pa, pb, pc, pc, pc, pc, pc, pb, 4, 640, 2560, 0.0, 0.0,
    )
    .unwrap();
    moe_gate_up_swiglu_grouped(
        &catalog, sink, true, pa, pb, pc, pc, pc, pc, pc, pb, 160, 640, 2560, 0.0, 0.0,
    )
    .unwrap();
    moe_gate_up_swiglu_grouped(
        &catalog, sink, false, pa, pb, pc, pc, pc, pc, pc, pb, 4, 128, 256, 0.0, 0.0,
    )
    .unwrap();
    moe_gate_up_swiglu_grouped(
        &catalog, sink, false, pa, pb, pc, pc, pc, pc, pc, pb, 160, 128, 256, 0.0, 0.0,
    )
    .unwrap();
    moe_down_grouped_accum(
        &catalog, sink, true, pa, pb, pc, pc, pc, pc, pc, pc, pc, pb, pc, 4, 10, 4, 2560, 640, None,
    )
    .unwrap();
    moe_down_grouped_accum(
        &catalog, sink, true, pa, pb, pc, pc, pc, pc, pc, pc, pc, pb, pc, 32, 10, 160, 2560, 640,
        None,
    )
    .unwrap();
    moe_down_grouped_accum(
        &catalog, sink, false, pa, pb, pc, pc, pc, pc, pc, pc, pc, pb, pc, 4, 4, 4, 256, 128, None,
    )
    .unwrap();
    moe_down_grouped_accum(
        &catalog, sink, false, pa, pb, pc, pc, pc, pc, pc, pc, pc, pb, pc, 32, 4, 160, 256, 128,
        None,
    )
    .unwrap();
    sink.synchronize().unwrap();
}

fn pack_dense_kv_row_host(
    row_slots: &[i32],
    page_table: &[i32],
    n_kv_heads: usize,
    src: (&[u8], &[u8], &[u8], &[u8]),
    dst: (&mut [u8], &mut [u8], &mut [u8], &mut [u8]),
) {
    let (src_k, src_v, src_ks, src_vs) = src;
    let (dst_k, dst_v, dst_ks, dst_vs) = dst;
    let src_ks_u16: &[u16] = bytemuck::cast_slice(src_ks);
    let src_vs_u16: &[u16] = bytemuck::cast_slice(src_vs);
    let dst_ks_u16: &mut [u16] = bytemuck::cast_slice_mut(dst_ks);
    let dst_vs_u16: &mut [u16] = bytemuck::cast_slice_mut(dst_vs);
    for (dst_pos, &src_pos_i32) in row_slots.iter().enumerate() {
        let src_pos = src_pos_i32 as usize;
        let src_page = page_table[src_pos / 64] as usize;
        let src_slot = src_pos % 64;
        let dst_page = dst_pos / 64;
        let dst_slot = dst_pos % 64;
        for kvh in 0..n_kv_heads {
            let s_off = (src_page * n_kv_heads + kvh) * 64 + src_slot;
            let d_off = (dst_page * n_kv_heads + kvh) * 64 + dst_slot;
            dst_k[d_off * 256..(d_off + 1) * 256]
                .copy_from_slice(&src_k[s_off * 256..(s_off + 1) * 256]);
            dst_v[d_off * 256..(d_off + 1) * 256]
                .copy_from_slice(&src_v[s_off * 256..(s_off + 1) * 256]);
            dst_ks_u16[d_off] = src_ks_u16[s_off];
            dst_vs_u16[d_off] = src_vs_u16[s_off];
        }
    }
}

fn check_sparse_decode_zero_ulp(
    ctx: &L0Context,
    catalog: &KernelCatalog,
    rt: &mut L0Runtime,
    m: usize,
    counts: &[i32],
    gate_type: AttnGateType,
) {
    use half::f16;
    use xedeek_l0::PinnedHostBuffer;

    let n_heads = 24usize;
    let n_kv_heads = 2usize;
    let q_dim = n_heads * 256;
    let max_pages = 80usize;
    let row_slot_stride = 2048usize;
    let page_data_b = n_kv_heads * 64 * 256;
    let page_scale_b = n_kv_heads * 64 * 2;

    let mut k_pages = DeviceBuffer::alloc_aligned(ctx, max_pages * page_data_b).unwrap();
    let mut v_pages = DeviceBuffer::alloc_aligned(ctx, max_pages * page_data_b).unwrap();
    let mut k_scales = DeviceBuffer::alloc_aligned(ctx, max_pages * page_scale_b).unwrap();
    let mut v_scales = DeviceBuffer::alloc_aligned(ctx, max_pages * page_scale_b).unwrap();
    let mut pt = DeviceBuffer::alloc_aligned(ctx, max_pages * 4).unwrap();
    let mut d_q = DeviceBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    let mut d_gate = DeviceBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    let mut d_row_slots = DeviceBuffer::alloc_aligned(ctx, m * row_slot_stride * 4).unwrap();
    let mut d_row_counts = DeviceBuffer::alloc_aligned(ctx, 64).unwrap();
    let d_out_sparse = DeviceBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    let d_out_ref = DeviceBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();

    // Non-identity page table permutation over pages [32..80) so gather writes to [0..32) cleanly.
    let pt_vec: Vec<i32> = (0..max_pages)
        .map(|i| {
            if i < 32 {
                i as i32
            } else {
                (32 + ((i - 32) * 13 + 5) % (max_pages - 32)) as i32
            }
        })
        .collect();
    let pt_bytes: Vec<u8> = pt_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut h_pt = PinnedHostBuffer::alloc_aligned(ctx, pt_bytes.len()).unwrap();
    h_pt.write_bytes(&pt_bytes).unwrap();

    let mut h_k = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_data_b).unwrap();
    let mut h_v = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_data_b).unwrap();
    let mut h_ks = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_scale_b).unwrap();
    let mut h_vs = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_scale_b).unwrap();
    for (i, b) in h_k.as_bytes_mut().iter_mut().enumerate() {
        *b = (((i * 37 + 11) % 241) as i32 - 120) as i8 as u8;
    }
    for (i, b) in h_v.as_bytes_mut().iter_mut().enumerate() {
        *b = (((i * 29 + 7) % 241) as i32 - 120) as i8 as u8;
    }
    for (i, dst) in bytemuck::cast_slice_mut::<u8, u16>(h_ks.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = f16::from_f32(0.02 + ((i % 19) as f32) * 0.005).to_bits();
    }
    for (i, dst) in bytemuck::cast_slice_mut::<u8, u16>(h_vs.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = f16::from_f32(0.015 + ((i % 23) as f32) * 0.004).to_bits();
    }

    let mut h_q = PinnedHostBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    let mut h_gate = PinnedHostBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    for (i, dst) in bytemuck::cast_slice_mut::<u8, u16>(h_q.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = f16::from_f32((((i * 17) % 41) as f32 - 20.0) * 0.05).to_bits();
    }
    for (i, dst) in bytemuck::cast_slice_mut::<u8, u16>(h_gate.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = f16::from_f32((((i * 13) % 31) as f32 - 15.0) * 0.1).to_bits();
    }

    let mut h_slots = PinnedHostBuffer::alloc_aligned(ctx, m * row_slot_stride * 4).unwrap();
    let slots_mut: &mut [i32] = bytemuck::cast_slice_mut(h_slots.as_bytes_mut());
    slots_mut.fill(0);
    for (r, &cnt) in counts.iter().enumerate() {
        for j in 0..(cnt as usize) {
            slots_mut[r * row_slot_stride + j] = (2048 + ((r * 73 + j * 11) % 3000)) as i32;
        }
    }
    let mut h_cnts = PinnedHostBuffer::alloc_aligned(ctx, 64).unwrap();
    bytemuck::cast_slice_mut::<u8, i32>(h_cnts.as_bytes_mut())[..m].copy_from_slice(counts);

    let sink = rt.compute().unwrap();
    sink.copy_h2d(&mut k_pages, &h_k, max_pages * page_data_b, None, &[])
        .unwrap();
    sink.copy_h2d(&mut v_pages, &h_v, max_pages * page_data_b, None, &[])
        .unwrap();
    sink.copy_h2d(&mut k_scales, &h_ks, max_pages * page_scale_b, None, &[])
        .unwrap();
    sink.copy_h2d(&mut v_scales, &h_vs, max_pages * page_scale_b, None, &[])
        .unwrap();
    sink.copy_h2d(&mut pt, &h_pt, pt_bytes.len(), None, &[])
        .unwrap();
    sink.copy_h2d(&mut d_q, &h_q, m * q_dim * 2, None, &[])
        .unwrap();
    sink.copy_h2d(&mut d_gate, &h_gate, m * q_dim * 2, None, &[])
        .unwrap();
    sink.copy_h2d(
        &mut d_row_slots,
        &h_slots,
        m * row_slot_stride * 4,
        None,
        &[],
    )
    .unwrap();
    sink.copy_h2d(&mut d_row_counts, &h_cnts, 64, None, &[])
        .unwrap();

    let gate_opt = (gate_type != AttnGateType::None).then_some(d_gate.device_addr());
    xedeek_l0::AttnKernels::new(catalog)
        .gqa_sparse_decode_256(
            sink,
            d_q.device_addr(),
            gate_opt,
            k_pages.device_addr(),
            k_scales.device_addr(),
            v_pages.device_addr(),
            v_scales.device_addr(),
            pt.device_addr(),
            d_row_slots.device_addr(),
            d_row_counts.device_addr(),
            row_slot_stride as i32,
            d_out_sparse.device_addr(),
            m as i32,
            n_heads as i32,
            n_kv_heads as i32,
            gate_type,
            None,
            &[],
        )
        .unwrap();

    let dense_pages = 32usize;
    let mut h_k_dense = PinnedHostBuffer::alloc_aligned(ctx, dense_pages * page_data_b).unwrap();
    let mut h_v_dense = PinnedHostBuffer::alloc_aligned(ctx, dense_pages * page_data_b).unwrap();
    let mut h_ks_dense = PinnedHostBuffer::alloc_aligned(ctx, dense_pages * page_scale_b).unwrap();
    let mut h_vs_dense = PinnedHostBuffer::alloc_aligned(ctx, dense_pages * page_scale_b).unwrap();
    let slots_slice: &[i32] = bytemuck::cast_slice(h_slots.as_bytes());

    for (r, &cnt) in counts.iter().enumerate() {
        let row_slots = &slots_slice[r * row_slot_stride..r * row_slot_stride + (cnt as usize)];
        let need_pages = (cnt as usize).div_ceil(64);
        pack_dense_kv_row_host(
            row_slots,
            &pt_vec,
            n_kv_heads,
            (
                h_k.as_bytes(),
                h_v.as_bytes(),
                h_ks.as_bytes(),
                h_vs.as_bytes(),
            ),
            (
                h_k_dense.as_bytes_mut(),
                h_v_dense.as_bytes_mut(),
                h_ks_dense.as_bytes_mut(),
                h_vs_dense.as_bytes_mut(),
            ),
        );
        sink.copy_h2d(
            &mut k_pages,
            &h_k_dense,
            need_pages * page_data_b,
            None,
            &[],
        )
        .unwrap();
        sink.copy_h2d(
            &mut v_pages,
            &h_v_dense,
            need_pages * page_data_b,
            None,
            &[],
        )
        .unwrap();
        sink.copy_h2d(
            &mut k_scales,
            &h_ks_dense,
            need_pages * page_scale_b,
            None,
            &[],
        )
        .unwrap();
        sink.copy_h2d(
            &mut v_scales,
            &h_vs_dense,
            need_pages * page_scale_b,
            None,
            &[],
        )
        .unwrap();
        let row_q = d_q.device_addr() + (r * q_dim * 2) as u64;
        let row_g = (gate_type != AttnGateType::None)
            .then_some(d_gate.device_addr() + (r * q_dim * 2) as u64);
        let row_out = d_out_ref.device_addr() + (r * q_dim * 2) as u64;
        xedeek_l0::AttnKernels::new(catalog)
            .gqa_decode_256(
                sink,
                row_q,
                row_g,
                k_pages.device_addr(),
                k_scales.device_addr(),
                v_pages.device_addr(),
                v_scales.device_addr(),
                pt.device_addr(),
                row_out,
                1,
                cnt - 1,
                None,
                n_heads as i32,
                n_kv_heads as i32,
                gate_type,
                None,
                &[],
            )
            .unwrap();
        sink.synchronize().unwrap();
    }

    let mut h_sparse = PinnedHostBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    let mut h_ref = PinnedHostBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    sink.copy_d2h(&mut h_sparse, &d_out_sparse, m * q_dim * 2, None, &[])
        .unwrap();
    sink.copy_d2h(&mut h_ref, &d_out_ref, m * q_dim * 2, None, &[])
        .unwrap();
    sink.synchronize().unwrap();

    assert_eq!(
        h_sparse.as_bytes()[..m * q_dim * 2],
        h_ref.as_bytes()[..m * q_dim * 2],
        "0-ULP mismatch for m={m}, gate_type={gate_type:?}"
    );
}

#[test]
fn gqa_sparse_decode_256_zero_ulp_parity() {
    let dir = xedeek_l0::resolve_kernels_path();
    if !dir.exists() {
        return;
    }
    let Ok(ctx) = L0Context::new() else {
        return;
    };
    let catalog = KernelCatalog::load_from_dir(&ctx, &dir).unwrap();
    let mut rt = L0Runtime::new(ctx.clone());

    check_sparse_decode_zero_ulp(&ctx, &catalog, &mut rt, 1, &[211], AttnGateType::Sigmoid);
    check_sparse_decode_zero_ulp(&ctx, &catalog, &mut rt, 1, &[212], AttnGateType::Swish);
    check_sparse_decode_zero_ulp(&ctx, &catalog, &mut rt, 1, &[213], AttnGateType::None);
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[201, 204, 211, 213, 214, 217],
        AttnGateType::Sigmoid,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[2019, 2027, 2033, 2041, 2045, 2048],
        AttnGateType::Sigmoid,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[199, 200, 205, 212, 218, 223],
        AttnGateType::Swish,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[196, 197, 198, 199, 200, 203],
        AttnGateType::None,
    );
}

fn check_usm_sparse_decode_zero_ulp(
    ctx: &L0Context,
    catalog: &KernelCatalog,
    rt: &mut L0Runtime,
    m: usize,
    counts: &[i32],
    vram_cap_tokens: usize,
    gate_type: AttnGateType,
) {
    use half::f16;
    use xedeek_l0::PinnedHostBuffer;

    let n_heads = 24usize;
    let n_kv_heads = 2usize;
    let q_dim = n_heads * 256;
    let max_pages = 80usize;
    let gather_scratch_pages = 32usize;
    let ref_pages = gather_scratch_pages + max_pages;
    let vram_pages = (vram_cap_tokens / 64).max(1);
    let row_slot_stride = 2048usize;
    let page_data_b = n_kv_heads * 64 * 256;
    let page_scale_b = n_kv_heads * 64 * 2;

    let mut k_pages_v = DeviceBuffer::alloc_aligned(ctx, vram_pages * page_data_b).unwrap();
    let mut v_pages_v = DeviceBuffer::alloc_aligned(ctx, vram_pages * page_data_b).unwrap();
    let mut k_scales_v = DeviceBuffer::alloc_aligned(ctx, vram_pages * page_scale_b).unwrap();
    let mut v_scales_v = DeviceBuffer::alloc_aligned(ctx, vram_pages * page_scale_b).unwrap();
    let mut pt_v = DeviceBuffer::alloc_aligned(ctx, vram_pages * 4).unwrap();

    // Reference KV places gather scratch at logical pages [0..32) and truth KV at physical/logical [32..32+max_pages)
    // so `qwen38_kv_cache_gather_256` never overwrites its own source slots.
    let mut k_pages_ref = DeviceBuffer::alloc_aligned(ctx, ref_pages * page_data_b).unwrap();
    let mut v_pages_ref = DeviceBuffer::alloc_aligned(ctx, ref_pages * page_data_b).unwrap();
    let mut k_scales_ref = DeviceBuffer::alloc_aligned(ctx, ref_pages * page_scale_b).unwrap();
    let mut v_scales_ref = DeviceBuffer::alloc_aligned(ctx, ref_pages * page_scale_b).unwrap();
    let mut pt_h = DeviceBuffer::alloc_aligned(ctx, max_pages * 4).unwrap();
    let mut pt_ref = DeviceBuffer::alloc_aligned(ctx, ref_pages * 4).unwrap();

    let mut d_q = DeviceBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    let mut d_gate = DeviceBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    let mut d_row_slots = DeviceBuffer::alloc_aligned(ctx, m * row_slot_stride * 4).unwrap();
    let mut d_row_slots_ref = DeviceBuffer::alloc_aligned(ctx, m * row_slot_stride * 4).unwrap();
    let mut d_row_counts = DeviceBuffer::alloc_aligned(ctx, 64).unwrap();
    let d_out_usm = DeviceBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    let d_out_ref = DeviceBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();

    let ptv_bytes: Vec<u8> = (0..vram_pages as i32).flat_map(i32::to_le_bytes).collect();
    let mut h_ptv = PinnedHostBuffer::alloc_aligned(ctx, ptv_bytes.len()).unwrap();
    h_ptv.write_bytes(&ptv_bytes).unwrap();

    let pth_vec: Vec<i32> = (0..max_pages)
        .map(|i| {
            if i < 32 {
                i as i32
            } else {
                (32 + ((i - 32) * 13 + 5) % (max_pages - 32)) as i32
            }
        })
        .collect();
    let pth_bytes: Vec<u8> = pth_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut h_pth = PinnedHostBuffer::alloc_aligned(ctx, pth_bytes.len()).unwrap();
    h_pth.write_bytes(&pth_bytes).unwrap();

    let pt_ref_vec: Vec<i32> = (0..ref_pages)
        .map(|i| {
            if i < gather_scratch_pages {
                i as i32
            } else {
                (gather_scratch_pages as i32) + pth_vec[i - gather_scratch_pages]
            }
        })
        .collect();
    let pt_ref_bytes: Vec<u8> = pt_ref_vec.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut h_pt_ref = PinnedHostBuffer::alloc_aligned(ctx, pt_ref_bytes.len()).unwrap();
    h_pt_ref.write_bytes(&pt_ref_bytes).unwrap();

    // Ground-truth KV across all pages [0..max_pages).
    let mut h_k_truth = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_data_b).unwrap();
    let mut h_v_truth = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_data_b).unwrap();
    let mut h_ks_truth = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_scale_b).unwrap();
    let mut h_vs_truth = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_scale_b).unwrap();
    for (i, b) in h_k_truth.as_bytes_mut().iter_mut().enumerate() {
        *b = (((i * 37 + 11) % 241) as i32 - 120) as i8 as u8;
    }
    for (i, b) in h_v_truth.as_bytes_mut().iter_mut().enumerate() {
        *b = (((i * 29 + 7) % 241) as i32 - 120) as i8 as u8;
    }
    for (i, dst) in bytemuck::cast_slice_mut::<u8, u16>(h_ks_truth.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = f16::from_f32(0.02 + ((i % 19) as f32) * 0.005).to_bits();
    }
    for (i, dst) in bytemuck::cast_slice_mut::<u8, u16>(h_vs_truth.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = f16::from_f32(0.015 + ((i % 23) as f32) * 0.004).to_bits();
    }

    // Physical backing for `k_pages_ref`: [0..32) zeroed scratch, [32..32+max_pages) holds `h_*_truth`.
    let mut h_k_ref_init = PinnedHostBuffer::alloc_aligned(ctx, ref_pages * page_data_b).unwrap();
    let mut h_v_ref_init = PinnedHostBuffer::alloc_aligned(ctx, ref_pages * page_data_b).unwrap();
    let mut h_ks_ref_init = PinnedHostBuffer::alloc_aligned(ctx, ref_pages * page_scale_b).unwrap();
    let mut h_vs_ref_init = PinnedHostBuffer::alloc_aligned(ctx, ref_pages * page_scale_b).unwrap();
    h_k_ref_init.as_bytes_mut()[..gather_scratch_pages * page_data_b].fill(0);
    h_v_ref_init.as_bytes_mut()[..gather_scratch_pages * page_data_b].fill(0);
    h_ks_ref_init.as_bytes_mut()[..gather_scratch_pages * page_scale_b].fill(0);
    h_vs_ref_init.as_bytes_mut()[..gather_scratch_pages * page_scale_b].fill(0);
    h_k_ref_init.as_bytes_mut()[gather_scratch_pages * page_data_b..]
        .copy_from_slice(h_k_truth.as_bytes());
    h_v_ref_init.as_bytes_mut()[gather_scratch_pages * page_data_b..]
        .copy_from_slice(h_v_truth.as_bytes());
    h_ks_ref_init.as_bytes_mut()[gather_scratch_pages * page_scale_b..]
        .copy_from_slice(h_ks_truth.as_bytes());
    h_vs_ref_init.as_bytes_mut()[gather_scratch_pages * page_scale_b..]
        .copy_from_slice(h_vs_truth.as_bytes());

    // Host USM buffers: copy full truth, then poison [0..vram_cap_tokens) pages so any
    // accidental Host USM read for `< vram_cap_tokens` fails immediately.
    let mut h_k_usm = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_data_b).unwrap();
    let mut h_v_usm = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_data_b).unwrap();
    let mut h_ks_usm = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_scale_b).unwrap();
    let mut h_vs_usm = PinnedHostBuffer::alloc_aligned(ctx, max_pages * page_scale_b).unwrap();
    h_k_usm.as_bytes_mut().copy_from_slice(h_k_truth.as_bytes());
    h_v_usm.as_bytes_mut().copy_from_slice(h_v_truth.as_bytes());
    h_ks_usm
        .as_bytes_mut()
        .copy_from_slice(h_ks_truth.as_bytes());
    h_vs_usm
        .as_bytes_mut()
        .copy_from_slice(h_vs_truth.as_bytes());
    let poison_pages = vram_cap_tokens / 64;
    if poison_pages > 0 {
        h_k_usm.as_bytes_mut()[..poison_pages * page_data_b].fill(0x5A);
        h_v_usm.as_bytes_mut()[..poison_pages * page_data_b].fill(0x5A);
    }

    let mut h_q = PinnedHostBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    let mut h_gate = PinnedHostBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    for (i, dst) in bytemuck::cast_slice_mut::<u8, u16>(h_q.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = f16::from_f32((((i * 17) % 41) as f32 - 20.0) * 0.05).to_bits();
    }
    for (i, dst) in bytemuck::cast_slice_mut::<u8, u16>(h_gate.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = f16::from_f32((((i * 13) % 31) as f32 - 15.0) * 0.1).to_bits();
    }

    // Mix `< vram_cap_tokens` VRAM slots and `>= vram_cap_tokens` Host USM slots across each row.
    let mut h_slots = PinnedHostBuffer::alloc_aligned(ctx, m * row_slot_stride * 4).unwrap();
    let mut h_slots_ref = PinnedHostBuffer::alloc_aligned(ctx, m * row_slot_stride * 4).unwrap();
    let slots_mut: &mut [i32] = bytemuck::cast_slice_mut(h_slots.as_bytes_mut());
    let slots_ref_mut: &mut [i32] = bytemuck::cast_slice_mut(h_slots_ref.as_bytes_mut());
    slots_mut.fill(0);
    slots_ref_mut.fill(0);
    for (r, &cnt) in counts.iter().enumerate() {
        for j in 0..(cnt as usize) {
            let pos = if j == 0 && vram_cap_tokens > 0 {
                (vram_cap_tokens - 1) as i32
            } else if j == 1 {
                vram_cap_tokens as i32
            } else if j % 2 == 0 && vram_cap_tokens > 0 {
                ((r * 73 + j * 11) % vram_cap_tokens) as i32
            } else {
                (2048 + ((r * 73 + j * 11) % 3000)) as i32
            };
            slots_mut[r * row_slot_stride + j] = pos;
            slots_ref_mut[r * row_slot_stride + j] = pos + (gather_scratch_pages * 64) as i32;
        }
    }
    let mut h_cnts = PinnedHostBuffer::alloc_aligned(ctx, 64).unwrap();
    bytemuck::cast_slice_mut::<u8, i32>(h_cnts.as_bytes_mut())[..m].copy_from_slice(counts);

    let sink = rt.compute().unwrap();
    sink.copy_h2d(
        &mut k_pages_v,
        &h_k_truth,
        vram_pages * page_data_b,
        None,
        &[],
    )
    .unwrap();
    sink.copy_h2d(
        &mut v_pages_v,
        &h_v_truth,
        vram_pages * page_data_b,
        None,
        &[],
    )
    .unwrap();
    sink.copy_h2d(
        &mut k_scales_v,
        &h_ks_truth,
        vram_pages * page_scale_b,
        None,
        &[],
    )
    .unwrap();
    sink.copy_h2d(
        &mut v_scales_v,
        &h_vs_truth,
        vram_pages * page_scale_b,
        None,
        &[],
    )
    .unwrap();
    sink.copy_h2d(&mut pt_v, &h_ptv, ptv_bytes.len(), None, &[])
        .unwrap();

    sink.copy_h2d(
        &mut k_pages_ref,
        &h_k_ref_init,
        ref_pages * page_data_b,
        None,
        &[],
    )
    .unwrap();
    sink.copy_h2d(
        &mut v_pages_ref,
        &h_v_ref_init,
        ref_pages * page_data_b,
        None,
        &[],
    )
    .unwrap();
    sink.copy_h2d(
        &mut k_scales_ref,
        &h_ks_ref_init,
        ref_pages * page_scale_b,
        None,
        &[],
    )
    .unwrap();
    sink.copy_h2d(
        &mut v_scales_ref,
        &h_vs_ref_init,
        ref_pages * page_scale_b,
        None,
        &[],
    )
    .unwrap();
    sink.copy_h2d(&mut pt_h, &h_pth, pth_bytes.len(), None, &[])
        .unwrap();
    sink.copy_h2d(&mut pt_ref, &h_pt_ref, pt_ref_bytes.len(), None, &[])
        .unwrap();

    sink.copy_h2d(&mut d_q, &h_q, m * q_dim * 2, None, &[])
        .unwrap();
    sink.copy_h2d(&mut d_gate, &h_gate, m * q_dim * 2, None, &[])
        .unwrap();
    sink.copy_h2d(
        &mut d_row_slots,
        &h_slots,
        m * row_slot_stride * 4,
        None,
        &[],
    )
    .unwrap();
    sink.copy_h2d(
        &mut d_row_slots_ref,
        &h_slots_ref,
        m * row_slot_stride * 4,
        None,
        &[],
    )
    .unwrap();
    sink.copy_h2d(&mut d_row_counts, &h_cnts, 64, None, &[])
        .unwrap();

    let gate_opt = (gate_type != AttnGateType::None).then_some(d_gate.device_addr());
    xedeek_l0::AttnKernels::new(catalog)
        .gqa_usm_sparse_decode_256(
            sink,
            d_q.device_addr(),
            gate_opt,
            k_pages_v.device_addr(),
            k_scales_v.device_addr(),
            v_pages_v.device_addr(),
            v_scales_v.device_addr(),
            pt_v.device_addr(),
            vram_cap_tokens as i32,
            h_k_usm.as_bytes().as_ptr() as u64,
            h_ks_usm.as_bytes().as_ptr() as u64,
            h_v_usm.as_bytes().as_ptr() as u64,
            h_vs_usm.as_bytes().as_ptr() as u64,
            pt_h.device_addr(),
            d_row_slots.device_addr(),
            d_row_counts.device_addr(),
            row_slot_stride as i32,
            d_out_usm.device_addr(),
            m as i32,
            n_heads as i32,
            n_kv_heads as i32,
            gate_type,
            None,
            &[],
        )
        .unwrap();

    let mut h_k_dense =
        PinnedHostBuffer::alloc_aligned(ctx, gather_scratch_pages * page_data_b).unwrap();
    let mut h_v_dense =
        PinnedHostBuffer::alloc_aligned(ctx, gather_scratch_pages * page_data_b).unwrap();
    let mut h_ks_dense =
        PinnedHostBuffer::alloc_aligned(ctx, gather_scratch_pages * page_scale_b).unwrap();
    let mut h_vs_dense =
        PinnedHostBuffer::alloc_aligned(ctx, gather_scratch_pages * page_scale_b).unwrap();
    let slots_slice: &[i32] = bytemuck::cast_slice(h_slots.as_bytes());

    for (r, &cnt) in counts.iter().enumerate() {
        let row_slots = &slots_slice[r * row_slot_stride..r * row_slot_stride + (cnt as usize)];
        let need_pages = (cnt as usize).div_ceil(64);
        pack_dense_kv_row_host(
            row_slots,
            &pth_vec,
            n_kv_heads,
            (
                h_k_truth.as_bytes(),
                h_v_truth.as_bytes(),
                h_ks_truth.as_bytes(),
                h_vs_truth.as_bytes(),
            ),
            (
                h_k_dense.as_bytes_mut(),
                h_v_dense.as_bytes_mut(),
                h_ks_dense.as_bytes_mut(),
                h_vs_dense.as_bytes_mut(),
            ),
        );
        sink.copy_h2d(
            &mut k_pages_ref,
            &h_k_dense,
            need_pages * page_data_b,
            None,
            &[],
        )
        .unwrap();
        sink.copy_h2d(
            &mut v_pages_ref,
            &h_v_dense,
            need_pages * page_data_b,
            None,
            &[],
        )
        .unwrap();
        sink.copy_h2d(
            &mut k_scales_ref,
            &h_ks_dense,
            need_pages * page_scale_b,
            None,
            &[],
        )
        .unwrap();
        sink.copy_h2d(
            &mut v_scales_ref,
            &h_vs_dense,
            need_pages * page_scale_b,
            None,
            &[],
        )
        .unwrap();
        let row_q = d_q.device_addr() + (r * q_dim * 2) as u64;
        let row_g = (gate_type != AttnGateType::None)
            .then_some(d_gate.device_addr() + (r * q_dim * 2) as u64);
        let row_out = d_out_ref.device_addr() + (r * q_dim * 2) as u64;
        xedeek_l0::AttnKernels::new(catalog)
            .gqa_decode_256(
                sink,
                row_q,
                row_g,
                k_pages_ref.device_addr(),
                k_scales_ref.device_addr(),
                v_pages_ref.device_addr(),
                v_scales_ref.device_addr(),
                pt_ref.device_addr(),
                row_out,
                1,
                cnt - 1,
                None,
                n_heads as i32,
                n_kv_heads as i32,
                gate_type,
                None,
                &[],
            )
            .unwrap();
        sink.synchronize().unwrap();
    }

    let mut h_usm = PinnedHostBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    let mut h_ref = PinnedHostBuffer::alloc_aligned(ctx, m * q_dim * 2).unwrap();
    sink.copy_d2h(&mut h_usm, &d_out_usm, m * q_dim * 2, None, &[])
        .unwrap();
    sink.copy_d2h(&mut h_ref, &d_out_ref, m * q_dim * 2, None, &[])
        .unwrap();
    sink.synchronize().unwrap();

    assert_eq!(
        h_usm.as_bytes()[..m * q_dim * 2],
        h_ref.as_bytes()[..m * q_dim * 2],
        "USM sparse 0-ULP mismatch for m={m}, vram_cap_tokens={vram_cap_tokens}, gate_type={gate_type:?}"
    );
}

#[test]
fn gqa_usm_sparse_decode_256_zero_ulp_parity() {
    let dir = xedeek_l0::resolve_kernels_path();
    if !dir.exists() {
        return;
    }
    let Ok(ctx) = L0Context::new() else {
        return;
    };
    let catalog = KernelCatalog::load_from_dir(&ctx, &dir).unwrap();
    let mut rt = L0Runtime::new(ctx.clone());

    check_usm_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        1,
        &[211],
        2048,
        AttnGateType::Sigmoid,
    );
    check_usm_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        1,
        &[212],
        2048,
        AttnGateType::Swish,
    );
    check_usm_sparse_decode_zero_ulp(&ctx, &catalog, &mut rt, 1, &[213], 2048, AttnGateType::None);
    check_usm_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[201, 204, 211, 213, 214, 217],
        2048,
        AttnGateType::Sigmoid,
    );
    check_usm_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[2019, 2027, 2033, 2041, 2045, 2048],
        2048,
        AttnGateType::Sigmoid,
    );
    check_usm_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[199, 200, 205, 212, 218, 223],
        2048,
        AttnGateType::Swish,
    );
    check_usm_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[196, 197, 198, 199, 200, 203],
        0,
        AttnGateType::None,
    );
}

fn check_batched_indexer_bit_exact(
    ctx: &L0Context,
    catalog: &KernelCatalog,
    rt: &mut L0Runtime,
    pos_start: usize,
    m: usize,
    budget: usize,
) {
    use half::f16;
    use xedeek_l0::PinnedHostBuffer;

    let compress = 4usize;
    let max_blocks = ((pos_start + m).div_ceil(compress) + 16).max(8192);
    let qk_dim = 5 * 128usize;

    let mut d_qk = DeviceBuffer::alloc_aligned(ctx, m * qk_dim * 2).unwrap();
    let mut d_qn = DeviceBuffer::alloc_aligned(ctx, 128 * 4).unwrap();
    let mut d_kn = DeviceBuffer::alloc_aligned(ctx, 128 * 4).unwrap();
    let mut d_hw = DeviceBuffer::alloc_aligned(ctx, 4 * 4).unwrap();
    let mut d_k_init = DeviceBuffer::alloc_aligned(ctx, max_blocks * 128 * 4).unwrap();
    let mut d_k_ref = DeviceBuffer::alloc_aligned(ctx, max_blocks * 128 * 4).unwrap();
    let mut d_k_bat = DeviceBuffer::alloc_aligned(ctx, max_blocks * 128 * 4).unwrap();
    let d_k_causal = DeviceBuffer::alloc_aligned(ctx, m * 128 * 4).unwrap();
    let d_q_ref = DeviceBuffer::alloc_aligned(ctx, 4 * 128 * 4).unwrap();
    let d_q_bat = DeviceBuffer::alloc_aligned(ctx, m * 4 * 128 * 4).unwrap();
    let d_sc_ref = DeviceBuffer::alloc_aligned(ctx, max_blocks * 4).unwrap();
    let d_sc_bat = DeviceBuffer::alloc_aligned(ctx, m * max_blocks * 4).unwrap();
    let d_idx_ref = DeviceBuffer::alloc_aligned(ctx, budget * 4).unwrap();
    let d_idx_bat = DeviceBuffer::alloc_aligned(ctx, m * budget * 4).unwrap();
    let d_cnt_ref = DeviceBuffer::alloc_aligned(ctx, 64).unwrap();
    let d_cnt_bat = DeviceBuffer::alloc_aligned(ctx, 64).unwrap();

    let mut h_qk = PinnedHostBuffer::alloc_aligned(ctx, m * qk_dim * 2).unwrap();
    let mut h_qn = PinnedHostBuffer::alloc_aligned(ctx, 128 * 4).unwrap();
    let mut h_kn = PinnedHostBuffer::alloc_aligned(ctx, 128 * 4).unwrap();
    let mut h_hw = PinnedHostBuffer::alloc_aligned(ctx, 4 * 4).unwrap();
    let mut h_k_init = PinnedHostBuffer::alloc_aligned(ctx, max_blocks * 128 * 4).unwrap();
    for (i, dst) in bytemuck::cast_slice_mut::<u8, u16>(h_qk.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = f16::from_f32((((i * 19 + 3) % 53) as f32 - 26.0) * 0.125).to_bits();
    }
    for (i, dst) in bytemuck::cast_slice_mut::<u8, f32>(h_qn.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = 0.8 + (i as f32) * 0.005;
    }
    for (i, dst) in bytemuck::cast_slice_mut::<u8, f32>(h_kn.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = 1.1 - (i as f32) * 0.003;
    }
    bytemuck::cast_slice_mut::<u8, f32>(h_hw.as_bytes_mut()).copy_from_slice(&[0.7, 1.2, 0.9, 1.4]);
    for (i, dst) in bytemuck::cast_slice_mut::<u8, f32>(h_k_init.as_bytes_mut())
        .iter_mut()
        .enumerate()
    {
        *dst = (((i * 23 + 5) % 47) as f32 - 23.0) * 0.05;
    }

    let sink = rt.compute().unwrap();
    sink.copy_h2d(&mut d_qk, &h_qk, m * qk_dim * 2, None, &[])
        .unwrap();
    sink.copy_h2d(&mut d_qn, &h_qn, 128 * 4, None, &[]).unwrap();
    sink.copy_h2d(&mut d_kn, &h_kn, 128 * 4, None, &[]).unwrap();
    sink.copy_h2d(&mut d_hw, &h_hw, 4 * 4, None, &[]).unwrap();
    sink.copy_h2d(&mut d_k_init, &h_k_init, max_blocks * 128 * 4, None, &[])
        .unwrap();
    sink.copy_h2d(&mut d_k_ref, &h_k_init, max_blocks * 128 * 4, None, &[])
        .unwrap();
    sink.copy_h2d(&mut d_k_bat, &h_k_init, max_blocks * 128 * 4, None, &[])
        .unwrap();

    // Batched path (1 prep_qk_batched + 1 score_topk_batched).
    qsa_indexer_prep_qk_batched(
        catalog,
        sink,
        d_qk.device_addr(),
        Some(d_qn.device_addr()),
        Some(d_kn.device_addr()),
        Some(d_q_bat.device_addr()),
        Some(d_k_bat.device_addr()),
        Some(d_k_causal.device_addr()),
        m as i32,
        pos_start as i32,
        None,
        compress as i32,
        1e-6,
    )
    .unwrap();
    qsa_indexer_score_topk_batched(
        catalog,
        sink,
        d_q_bat.device_addr(),
        d_k_bat.device_addr(),
        Some(d_k_causal.device_addr()),
        Some(d_hw.device_addr()),
        d_sc_bat.device_addr(),
        d_idx_bat.device_addr(),
        d_cnt_bat.device_addr(),
        m as i32,
        max_blocks as i32,
        budget as i32,
        pos_start as i32,
        None,
        QsaIndexerLaunchParams {
            compress: compress as i32,
            budget: budget as i32,
            ..Default::default()
        },
    )
    .unwrap();

    let mut h_idx_bat = PinnedHostBuffer::alloc_aligned(ctx, m * budget * 4).unwrap();
    let mut h_cnt_bat = PinnedHostBuffer::alloc_aligned(ctx, 64).unwrap();
    let mut h_k_bat = PinnedHostBuffer::alloc_aligned(ctx, max_blocks * 128 * 4).unwrap();
    let mut h_sc_bat = PinnedHostBuffer::alloc_aligned(ctx, m * max_blocks * 4).unwrap();
    let mut h_hw_chk = PinnedHostBuffer::alloc_aligned(ctx, 64).unwrap();
    sink.copy_d2h(&mut h_idx_bat, &d_idx_bat, m * budget * 4, None, &[])
        .unwrap();
    sink.copy_d2h(&mut h_cnt_bat, &d_cnt_bat, 64, None, &[])
        .unwrap();
    sink.copy_d2h(&mut h_k_bat, &d_k_bat, max_blocks * 128 * 4, None, &[])
        .unwrap();
    sink.copy_d2h(&mut h_sc_bat, &d_sc_bat, m * max_blocks * 4, None, &[])
        .unwrap();
    sink.copy_d2h(&mut h_hw_chk, &d_hw, 16, None, &[]).unwrap();
    sink.synchronize().unwrap();
    assert_eq!(
        &bytemuck::cast_slice::<u8, f32>(h_hw_chk.as_bytes())[..4],
        &[0.7f32, 1.2, 0.9, 1.4],
        "d_hw overwritten!"
    );
    let bat_scores: &[f32] = bytemuck::cast_slice(h_sc_bat.as_bytes());

    let bat_cnts: &[i32] = &bytemuck::cast_slice::<u8, i32>(h_cnt_bat.as_bytes())[..m];
    let bat_all_idx: &[i32] = bytemuck::cast_slice(h_idx_bat.as_bytes());

    // Reference path: m single-row prep_qk + score_topk calls + host causal current-token rule.
    let mut h_idx_one = PinnedHostBuffer::alloc_aligned(ctx, budget * 4).unwrap();
    let mut h_cnt_one = PinnedHostBuffer::alloc_aligned(ctx, 64).unwrap();
    let mut h_sc_one = PinnedHostBuffer::alloc_aligned(ctx, max_blocks * 4).unwrap();
    for r in 0..m {
        let pos_r = pos_start + r;
        qsa_indexer_prep_qk(
            catalog,
            sink,
            d_qk.device_addr() + (r * qk_dim * 2) as u64,
            Some(d_qn.device_addr()),
            Some(d_kn.device_addr()),
            Some(d_q_ref.device_addr()),
            Some(d_k_ref.device_addr()),
            1,
            pos_r as i32,
            None,
            compress as i32,
            1e-6,
        )
        .unwrap();
        qsa_indexer_score_topk(
            catalog,
            sink,
            d_q_ref.device_addr(),
            d_k_ref.device_addr(),
            Some(d_hw.device_addr()),
            d_sc_ref.device_addr(),
            d_idx_ref.device_addr(),
            Some(d_cnt_ref.device_addr()),
            QsaIndexerLaunchParams {
                compress: compress as i32,
                budget: budget as i32,
                kv_len: (pos_r + 1) as i32,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let n_bid_r = (pos_r + 1).div_ceil(compress);
        sink.copy_d2h(&mut h_idx_one, &d_idx_ref, budget * 4, None, &[])
            .unwrap();
        sink.copy_d2h(&mut h_cnt_one, &d_cnt_ref, 64, None, &[])
            .unwrap();
        sink.copy_d2h(&mut h_sc_one, &d_sc_ref, n_bid_r * 4, None, &[])
            .unwrap();
        sink.synchronize().unwrap();

        let ref_scores: &[f32] = &bytemuck::cast_slice::<u8, f32>(h_sc_one.as_bytes())[..n_bid_r];
        let got_scores: &[f32] = &bat_scores[r * max_blocks..r * max_blocks + n_bid_r];
        assert_eq!(got_scores, ref_scores, "score mismatch at row {r}");

        let raw_n = bytemuck::cast_slice::<u8, i32>(h_cnt_one.as_bytes())[0].clamp(0, budget as i32)
            as usize;
        let raw_slice = &bytemuck::cast_slice::<u8, i32>(h_idx_one.as_bytes())[..raw_n];
        let mut expected: Vec<i32> = raw_slice
            .iter()
            .copied()
            .filter(|&x| x >= 0 && (x as usize) < pos_r)
            .take(budget - 1)
            .collect();
        expected.push(pos_r as i32);

        let got_n = bat_cnts[r] as usize;
        let got_slice = &bat_all_idx[r * budget..r * budget + got_n];
        assert_eq!(
            got_slice,
            expected.as_slice(),
            "mismatch at row {r} (pos_r={pos_r}, budget={budget})"
        );
    }

    let mut h_k_ref = PinnedHostBuffer::alloc_aligned(ctx, max_blocks * 128 * 4).unwrap();
    sink.copy_d2h(&mut h_k_ref, &d_k_ref, max_blocks * 128 * 4, None, &[])
        .unwrap();
    sink.synchronize().unwrap();
    assert_eq!(
        h_k_bat.as_bytes(),
        h_k_ref.as_bytes(),
        "k_idx_cache mismatch"
    );
}

#[test]
fn batched_qsa_indexer_matches_single_row_bit_exact() {
    let dir = xedeek_l0::resolve_kernels_path();
    if !dir.exists() {
        return;
    }
    let Ok(ctx) = L0Context::new() else {
        return;
    };
    let catalog = KernelCatalog::load_from_dir(&ctx, &dir).unwrap();
    let mut rt = L0Runtime::new(ctx.clone());

    check_batched_indexer_bit_exact(&ctx, &catalog, &mut rt, 2049, 6, 2048);
    check_batched_indexer_bit_exact(&ctx, &catalog, &mut rt, 2543, 8, 2048);
    check_batched_indexer_bit_exact(&ctx, &catalog, &mut rt, 257, 6, 64);
}
