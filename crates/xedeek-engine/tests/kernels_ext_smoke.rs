//! Live A770 schema & launch smoke test for `kernels_ext` dispatch wrappers.

use half::f16;
use xedeek_engine::kernels_ext::*;
use xedeek_l0::{
    AttnGateType, AttnKernels, DeviceBuffer, KernelCatalog, L0Context, L0Runtime, PinnedHostBuffer,
    W4a16Kernels,
};

fn try_open_l0() -> Option<(L0Context, KernelCatalog, L0Runtime)> {
    let dir = xedeek_l0::resolve_kernels_path();
    if !dir.exists() {
        return None;
    }
    let ctx = L0Context::new().ok()?;
    let catalog = KernelCatalog::load_from_dir(&ctx, &dir).unwrap();
    let rt = L0Runtime::new(ctx.clone());
    Some((ctx, catalog, rt))
}

fn pin_bytes(ctx: &L0Context, bytes: &[u8]) -> PinnedHostBuffer {
    let mut h = PinnedHostBuffer::alloc_aligned(ctx, bytes.len().max(64)).unwrap();
    h.write_bytes(bytes).unwrap();
    h
}

fn upload_slice<T: bytemuck::Pod>(ctx: &L0Context, rt: &mut L0Runtime, vals: &[T]) -> DeviceBuffer {
    let bytes = bytemuck::cast_slice(vals);
    let h = pin_bytes(ctx, bytes);
    let mut d = DeviceBuffer::alloc_aligned(ctx, bytes.len().max(64)).unwrap();
    let sink = rt.compute().unwrap();
    sink.copy_h2d(&mut d, &h, bytes.len(), None, &[]).unwrap();
    sink.synchronize().unwrap();
    d
}

fn download_bytes(ctx: &L0Context, rt: &mut L0Runtime, d: &DeviceBuffer, len: usize) -> Vec<u8> {
    let mut h = PinnedHostBuffer::alloc_aligned(ctx, len.max(64)).unwrap();
    let sink = rt.compute().unwrap();
    sink.copy_d2h(&mut h, d, len, None, &[]).unwrap();
    sink.synchronize().unwrap();
    h.as_bytes()[..len].to_vec()
}

#[test]
fn kernels_ext_a770_smoke() {
    let Some((ctx, catalog, mut rt)) = try_open_l0() else {
        return;
    };
    let sink = rt.compute().unwrap();

    let mut buf_a = DeviceBuffer::alloc_aligned(&ctx, 16 * 1024 * 1024).unwrap();
    let mut buf_b = DeviceBuffer::alloc_aligned(&ctx, 16 * 1024 * 1024).unwrap();
    let mut buf_c = DeviceBuffer::alloc_aligned(&ctx, 4 * 1024 * 1024).unwrap();
    for buf in [&mut buf_a, &mut buf_b, &mut buf_c] {
        sink.fill_zero(buf, None, &[]).unwrap();
    }
    sink.synchronize().unwrap();
    let (pa, pb, pc) = (
        buf_a.device_addr(),
        buf_b.device_addr(),
        buf_c.device_addr(),
    );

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

    let attn = AttnKernels::new(&catalog);
    attn.gqa_sparse_decode_256(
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
    attn.gqa_usm_sparse_decode_256(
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

    let w4 = W4a16Kernels::new(&catalog);
    w4.w4a16_linear_split(sink, pa, pb, pc, pc, 256, pb, 128, 0, 0, 16, 256, None, &[])
        .unwrap();
    w4.w4a16_linear_split(sink, pa, pb, pc, pc, 256, pb, 128, 0, 0, 32, 256, None, &[])
        .unwrap();
    for m in [1, 4, 32] {
        fused_w4a16_gate_up_silu(&catalog, sink, pa, pb, pc, pc, m, 640, 2560).unwrap();
    }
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

    moe_w4a16_gate_up_swiglu(&catalog, sink, pa, pb, pc, pc, pc, 1, 128, 256, 0.0, 0.0, 0).unwrap();
    for (is_w4, ng, inter, hidden) in [
        (true, 4, 640, 2560),
        (true, 160, 640, 2560),
        (false, 4, 128, 256),
        (false, 160, 128, 256),
    ] {
        moe_gate_up_swiglu_grouped(
            &catalog, sink, is_w4, pa, pb, pc, pc, pc, pc, pc, pb, ng, inter, hidden, 0.0, 0.0,
        )
        .unwrap();
    }
    for (is_w4, m, top_k, ng, hidden, inter) in [
        (true, 4, 10, 4, 2560, 640),
        (true, 32, 10, 160, 2560, 640),
        (false, 4, 4, 4, 256, 128),
        (false, 32, 4, 160, 256, 128),
    ] {
        moe_down_grouped_accum(
            &catalog, sink, is_w4, pa, pb, pc, pc, pc, pc, pc, pc, pc, pb, pc, m, top_k, ng,
            hidden, inter, None,
        )
        .unwrap();
    }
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
        let (src_page, src_slot) = (page_table[src_pos / 64] as usize, src_pos % 64);
        let (dst_page, dst_slot) = (dst_pos / 64, dst_pos % 64);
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

struct SparseKvTruth {
    pt: Vec<i32>,
    k: Vec<u8>,
    v: Vec<u8>,
    ks: Vec<u16>,
    vs: Vec<u16>,
    q: Vec<u16>,
    gate: Vec<u16>,
}

impl SparseKvTruth {
    fn build(m: usize, n_heads: usize, n_kv_heads: usize, max_pages: usize) -> Self {
        let (q_dim, page_data_b, page_scale_e) =
            (n_heads * 256, n_kv_heads * 64 * 256, n_kv_heads * 64);
        let pt = (0..max_pages)
            .map(|i| {
                if i < 32 {
                    i as i32
                } else {
                    (32 + ((i - 32) * 13 + 5) % (max_pages - 32)) as i32
                }
            })
            .collect();
        let k = (0..max_pages * page_data_b)
            .map(|i| (((i * 37 + 11) % 241) as i32 - 120) as i8 as u8)
            .collect();
        let v = (0..max_pages * page_data_b)
            .map(|i| (((i * 29 + 7) % 241) as i32 - 120) as i8 as u8)
            .collect();
        let ks = (0..max_pages * page_scale_e)
            .map(|i| f16::from_f32(0.02 + ((i % 19) as f32) * 0.005).to_bits())
            .collect();
        let vs = (0..max_pages * page_scale_e)
            .map(|i| f16::from_f32(0.015 + ((i % 23) as f32) * 0.004).to_bits())
            .collect();
        let q = (0..m * q_dim)
            .map(|i| f16::from_f32((((i * 17) % 41) as f32 - 20.0) * 0.05).to_bits())
            .collect();
        let gate = (0..m * q_dim)
            .map(|i| f16::from_f32((((i * 13) % 31) as f32 - 15.0) * 0.1).to_bits())
            .collect();
        Self {
            pt,
            k,
            v,
            ks,
            vs,
            q,
            gate,
        }
    }
}

/// Shared 0-ULP verifier for both VRAM-only (`usm_vram_cap = None`) and dual-source VRAM+Host-USM
/// (`usm_vram_cap = Some(vram_cap_tokens)`) sparse GQA-256 decode.
fn check_sparse_decode_zero_ulp(
    ctx: &L0Context,
    catalog: &KernelCatalog,
    rt: &mut L0Runtime,
    m: usize,
    counts: &[i32],
    usm_vram_cap: Option<usize>,
    gate_type: AttnGateType,
) {
    const N_HEADS: usize = 24;
    const N_KV_HEADS: usize = 2;
    const Q_DIM: usize = N_HEADS * 256;
    const MAX_PAGES: usize = 80;
    const DENSE_PAGES: usize = 32;
    const ROW_SLOT_STRIDE: usize = 2048;
    const PAGE_DATA_B: usize = N_KV_HEADS * 64 * 256;
    const PAGE_SCALE_B: usize = N_KV_HEADS * 64 * 2;

    let truth = SparseKvTruth::build(m, N_HEADS, N_KV_HEADS, MAX_PAGES);
    let mut slots = vec![0i32; m * ROW_SLOT_STRIDE];
    for (r, &cnt) in counts.iter().enumerate() {
        for j in 0..(cnt as usize) {
            slots[r * ROW_SLOT_STRIDE + j] = match usm_vram_cap {
                None => (2048 + ((r * 73 + j * 11) % 3000)) as i32,
                Some(cap) => {
                    if j == 0 && cap > 0 {
                        (cap - 1) as i32
                    } else if j == 1 {
                        cap as i32
                    } else if j % 2 == 0 && cap > 0 {
                        ((r * 73 + j * 11) % cap) as i32
                    } else {
                        (2048 + ((r * 73 + j * 11) % 3000)) as i32
                    }
                }
            };
        }
    }
    let mut cnts = vec![0i32; 16];
    cnts[..m].copy_from_slice(counts);

    let d_q = upload_slice(ctx, rt, &truth.q);
    let d_gate = upload_slice(ctx, rt, &truth.gate);
    let d_slots = upload_slice(ctx, rt, &slots);
    let d_cnts = upload_slice(ctx, rt, &cnts);
    let d_out_sparse = DeviceBuffer::alloc_aligned(ctx, m * Q_DIM * 2).unwrap();
    let d_out_ref = DeviceBuffer::alloc_aligned(ctx, m * Q_DIM * 2).unwrap();
    let gate_opt = (gate_type != AttnGateType::None).then_some(d_gate.device_addr());

    let (mut k_ref, mut v_ref, mut ks_ref, mut vs_ref, pt_ref_addr, _keep_pt_ref);
    if let Some(vram_cap_tokens) = usm_vram_cap {
        let vram_pages = (vram_cap_tokens / 64).max(1);
        let k_v = upload_slice(ctx, rt, &truth.k[..vram_pages * PAGE_DATA_B]);
        let v_v = upload_slice(ctx, rt, &truth.v[..vram_pages * PAGE_DATA_B]);
        let ks_v = upload_slice(ctx, rt, &truth.ks[..vram_pages * N_KV_HEADS * 64]);
        let vs_v = upload_slice(ctx, rt, &truth.vs[..vram_pages * N_KV_HEADS * 64]);
        let ptv: Vec<i32> = (0..vram_pages as i32).collect();
        let pt_v = upload_slice(ctx, rt, &ptv);
        let pt_h = upload_slice(ctx, rt, &truth.pt);

        // Poison [0..vram_cap_tokens) in Host USM so accidental Host USM reads for VRAM slots fail.
        let mut h_k_usm = pin_bytes(ctx, &truth.k);
        let mut h_v_usm = pin_bytes(ctx, &truth.v);
        let h_ks_usm = pin_bytes(ctx, bytemuck::cast_slice(&truth.ks));
        let h_vs_usm = pin_bytes(ctx, bytemuck::cast_slice(&truth.vs));
        let poison_pages = vram_cap_tokens / 64;
        if poison_pages > 0 {
            h_k_usm.as_bytes_mut()[..poison_pages * PAGE_DATA_B].fill(0x5A);
            h_v_usm.as_bytes_mut()[..poison_pages * PAGE_DATA_B].fill(0x5A);
        }

        AttnKernels::new(catalog)
            .gqa_usm_sparse_decode_256(
                rt.compute().unwrap(),
                d_q.device_addr(),
                gate_opt,
                k_v.device_addr(),
                ks_v.device_addr(),
                v_v.device_addr(),
                vs_v.device_addr(),
                pt_v.device_addr(),
                vram_cap_tokens as i32,
                h_k_usm.as_bytes().as_ptr() as u64,
                h_ks_usm.as_bytes().as_ptr() as u64,
                h_v_usm.as_bytes().as_ptr() as u64,
                h_vs_usm.as_bytes().as_ptr() as u64,
                pt_h.device_addr(),
                d_slots.device_addr(),
                d_cnts.device_addr(),
                ROW_SLOT_STRIDE as i32,
                d_out_sparse.device_addr(),
                m as i32,
                N_HEADS as i32,
                N_KV_HEADS as i32,
                gate_type,
                None,
                &[],
            )
            .unwrap();
        rt.compute().unwrap().synchronize().unwrap();

        k_ref = DeviceBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_DATA_B).unwrap();
        v_ref = DeviceBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_DATA_B).unwrap();
        ks_ref = DeviceBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_SCALE_B).unwrap();
        vs_ref = DeviceBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_SCALE_B).unwrap();
        let id_pt: Vec<i32> = (0..DENSE_PAGES as i32).collect();
        let pt_d = upload_slice(ctx, rt, &id_pt);
        pt_ref_addr = pt_d.device_addr();
        _keep_pt_ref = pt_d;
    } else {
        let d_k = upload_slice(ctx, rt, &truth.k);
        let d_v = upload_slice(ctx, rt, &truth.v);
        let d_ks = upload_slice(ctx, rt, &truth.ks);
        let d_vs = upload_slice(ctx, rt, &truth.vs);
        let d_pt = upload_slice(ctx, rt, &truth.pt);

        AttnKernels::new(catalog)
            .gqa_sparse_decode_256(
                rt.compute().unwrap(),
                d_q.device_addr(),
                gate_opt,
                d_k.device_addr(),
                d_ks.device_addr(),
                d_v.device_addr(),
                d_vs.device_addr(),
                d_pt.device_addr(),
                d_slots.device_addr(),
                d_cnts.device_addr(),
                ROW_SLOT_STRIDE as i32,
                d_out_sparse.device_addr(),
                m as i32,
                N_HEADS as i32,
                N_KV_HEADS as i32,
                gate_type,
                None,
                &[],
            )
            .unwrap();
        rt.compute().unwrap().synchronize().unwrap();
        k_ref = d_k;
        v_ref = d_v;
        ks_ref = d_ks;
        vs_ref = d_vs;
        pt_ref_addr = d_pt.device_addr();
        _keep_pt_ref = d_pt;
    }

    let mut h_k_dense = PinnedHostBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_DATA_B).unwrap();
    let mut h_v_dense = PinnedHostBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_DATA_B).unwrap();
    let mut h_ks_dense = PinnedHostBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_SCALE_B).unwrap();
    let mut h_vs_dense = PinnedHostBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_SCALE_B).unwrap();

    for (r, &cnt) in counts.iter().enumerate() {
        let row_slots = &slots[r * ROW_SLOT_STRIDE..r * ROW_SLOT_STRIDE + (cnt as usize)];
        let need_pages = (cnt as usize).div_ceil(64);
        pack_dense_kv_row_host(
            row_slots,
            &truth.pt,
            N_KV_HEADS,
            (
                &truth.k,
                &truth.v,
                bytemuck::cast_slice(&truth.ks),
                bytemuck::cast_slice(&truth.vs),
            ),
            (
                h_k_dense.as_bytes_mut(),
                h_v_dense.as_bytes_mut(),
                h_ks_dense.as_bytes_mut(),
                h_vs_dense.as_bytes_mut(),
            ),
        );
        let sink = rt.compute().unwrap();
        sink.copy_h2d(&mut k_ref, &h_k_dense, need_pages * PAGE_DATA_B, None, &[])
            .unwrap();
        sink.copy_h2d(&mut v_ref, &h_v_dense, need_pages * PAGE_DATA_B, None, &[])
            .unwrap();
        sink.copy_h2d(
            &mut ks_ref,
            &h_ks_dense,
            need_pages * PAGE_SCALE_B,
            None,
            &[],
        )
        .unwrap();
        sink.copy_h2d(
            &mut vs_ref,
            &h_vs_dense,
            need_pages * PAGE_SCALE_B,
            None,
            &[],
        )
        .unwrap();
        let row_q = d_q.device_addr() + (r * Q_DIM * 2) as u64;
        let row_g = (gate_type != AttnGateType::None)
            .then_some(d_gate.device_addr() + (r * Q_DIM * 2) as u64);
        let row_out = d_out_ref.device_addr() + (r * Q_DIM * 2) as u64;
        AttnKernels::new(catalog)
            .gqa_decode_256(
                sink,
                row_q,
                row_g,
                k_ref.device_addr(),
                ks_ref.device_addr(),
                v_ref.device_addr(),
                vs_ref.device_addr(),
                pt_ref_addr,
                row_out,
                1,
                cnt - 1,
                None,
                N_HEADS as i32,
                N_KV_HEADS as i32,
                gate_type,
                None,
                &[],
            )
            .unwrap();
        sink.synchronize().unwrap();
    }

    let got = download_bytes(ctx, rt, &d_out_sparse, m * Q_DIM * 2);
    let want = download_bytes(ctx, rt, &d_out_ref, m * Q_DIM * 2);
    assert_eq!(
        got, want,
        "0-ULP mismatch for m={m}, usm_vram_cap={usm_vram_cap:?}, gate_type={gate_type:?}"
    );
}

#[test]
fn gqa_sparse_decode_256_zero_ulp_parity() {
    let Some((ctx, catalog, mut rt)) = try_open_l0() else {
        return;
    };
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        1,
        &[211],
        None,
        AttnGateType::Sigmoid,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        1,
        &[212],
        None,
        AttnGateType::Swish,
    );
    check_sparse_decode_zero_ulp(&ctx, &catalog, &mut rt, 1, &[213], None, AttnGateType::None);
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[201, 204, 211, 213, 214, 217],
        None,
        AttnGateType::Sigmoid,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[2019, 2027, 2033, 2041, 2045, 2048],
        None,
        AttnGateType::Sigmoid,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[199, 200, 205, 212, 218, 223],
        None,
        AttnGateType::Swish,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[196, 197, 198, 199, 200, 203],
        None,
        AttnGateType::None,
    );
}

#[test]
fn gqa_usm_sparse_decode_256_zero_ulp_parity() {
    let Some((ctx, catalog, mut rt)) = try_open_l0() else {
        return;
    };
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        1,
        &[211],
        Some(2048),
        AttnGateType::Sigmoid,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        1,
        &[212],
        Some(2048),
        AttnGateType::Swish,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        1,
        &[213],
        Some(2048),
        AttnGateType::None,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[201, 204, 211, 213, 214, 217],
        Some(2048),
        AttnGateType::Sigmoid,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[2019, 2027, 2033, 2041, 2045, 2048],
        Some(2048),
        AttnGateType::Sigmoid,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[199, 200, 205, 212, 218, 223],
        Some(2048),
        AttnGateType::Swish,
    );
    check_sparse_decode_zero_ulp(
        &ctx,
        &catalog,
        &mut rt,
        6,
        &[196, 197, 198, 199, 200, 203],
        Some(0),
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
    const COMPRESS: usize = 4;
    let max_blocks = ((pos_start + m).div_ceil(COMPRESS) + 16).max(8192);
    let qk_dim = 5 * 128usize;

    let qk_vals: Vec<u16> = (0..m * qk_dim)
        .map(|i| f16::from_f32((((i * 19 + 3) % 53) as f32 - 26.0) * 0.125).to_bits())
        .collect();
    let qn_vals: Vec<f32> = (0..128).map(|i| 0.8 + (i as f32) * 0.005).collect();
    let kn_vals: Vec<f32> = (0..128).map(|i| 1.1 - (i as f32) * 0.003).collect();
    let hw_vals = [0.7f32, 1.2, 0.9, 1.4];
    let k_init: Vec<f32> = (0..max_blocks * 128)
        .map(|i| (((i * 23 + 5) % 47) as f32 - 23.0) * 0.05)
        .collect();

    let d_qk = upload_slice(ctx, rt, &qk_vals);
    let d_qn = upload_slice(ctx, rt, &qn_vals);
    let d_kn = upload_slice(ctx, rt, &kn_vals);
    let d_hw = upload_slice(ctx, rt, &hw_vals);
    let d_k_ref = upload_slice(ctx, rt, &k_init);
    let d_k_bat = upload_slice(ctx, rt, &k_init);
    let d_k_causal = DeviceBuffer::alloc_aligned(ctx, m * 128 * 4).unwrap();
    let d_q_ref = DeviceBuffer::alloc_aligned(ctx, 4 * 128 * 4).unwrap();
    let d_q_bat = DeviceBuffer::alloc_aligned(ctx, m * 4 * 128 * 4).unwrap();
    let d_sc_ref = DeviceBuffer::alloc_aligned(ctx, max_blocks * 4).unwrap();
    let d_sc_bat = DeviceBuffer::alloc_aligned(ctx, m * max_blocks * 4).unwrap();
    let d_idx_ref = DeviceBuffer::alloc_aligned(ctx, budget * 4).unwrap();
    let d_idx_bat = DeviceBuffer::alloc_aligned(ctx, m * budget * 4).unwrap();
    let d_cnt_ref = DeviceBuffer::alloc_aligned(ctx, 64).unwrap();
    let d_cnt_bat = DeviceBuffer::alloc_aligned(ctx, 64).unwrap();

    {
        let sink = rt.compute().unwrap();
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
            COMPRESS as i32,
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
                compress: COMPRESS as i32,
                budget: budget as i32,
                ..Default::default()
            },
        )
        .unwrap();
    }

    let hw_chk = download_bytes(ctx, rt, &d_hw, 16);
    assert_eq!(
        bytemuck::cast_slice::<u8, f32>(&hw_chk),
        &hw_vals,
        "d_hw overwritten!"
    );
    let bat_idx_bytes = download_bytes(ctx, rt, &d_idx_bat, m * budget * 4);
    let bat_cnt_bytes = download_bytes(ctx, rt, &d_cnt_bat, 64);
    let bat_k_bytes = download_bytes(ctx, rt, &d_k_bat, max_blocks * 128 * 4);
    let bat_sc_bytes = download_bytes(ctx, rt, &d_sc_bat, m * max_blocks * 4);
    let bat_scores: &[f32] = bytemuck::cast_slice(&bat_sc_bytes);
    let bat_cnts: &[i32] = &bytemuck::cast_slice::<u8, i32>(&bat_cnt_bytes)[..m];
    let bat_all_idx: &[i32] = bytemuck::cast_slice(&bat_idx_bytes);

    for r in 0..m {
        let pos_r = pos_start + r;
        {
            let sink = rt.compute().unwrap();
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
                COMPRESS as i32,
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
                    compress: COMPRESS as i32,
                    budget: budget as i32,
                    kv_len: (pos_r + 1) as i32,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        }
        let n_bid_r = (pos_r + 1).div_ceil(COMPRESS);
        let one_idx_b = download_bytes(ctx, rt, &d_idx_ref, budget * 4);
        let one_cnt_b = download_bytes(ctx, rt, &d_cnt_ref, 64);
        let one_sc_b = download_bytes(ctx, rt, &d_sc_ref, n_bid_r * 4);
        let ref_scores: &[f32] = bytemuck::cast_slice(&one_sc_b);
        assert_eq!(
            &bat_scores[r * max_blocks..r * max_blocks + n_bid_r],
            ref_scores,
            "score mismatch at row {r}"
        );

        let raw_n = bytemuck::cast_slice::<u8, i32>(&one_cnt_b)[0].clamp(0, budget as i32) as usize;
        let mut expected: Vec<i32> = bytemuck::cast_slice::<u8, i32>(&one_idx_b)[..raw_n]
            .iter()
            .copied()
            .filter(|&x| x >= 0 && (x as usize) < pos_r)
            .take(budget - 1)
            .collect();
        expected.push(pos_r as i32);
        let got_n = bat_cnts[r] as usize;
        assert_eq!(
            &bat_all_idx[r * budget..r * budget + got_n],
            expected.as_slice(),
            "mismatch at row {r} (pos_r={pos_r}, budget={budget})"
        );
    }

    let ref_k_bytes = download_bytes(ctx, rt, &d_k_ref, max_blocks * 128 * 4);
    assert_eq!(bat_k_bytes, ref_k_bytes, "k_idx_cache mismatch");
}

#[test]
fn batched_qsa_indexer_matches_single_row_bit_exact() {
    let Some((ctx, catalog, mut rt)) = try_open_l0() else {
        return;
    };
    check_batched_indexer_bit_exact(&ctx, &catalog, &mut rt, 2049, 6, 2048);
    check_batched_indexer_bit_exact(&ctx, &catalog, &mut rt, 2543, 8, 2048);
    check_batched_indexer_bit_exact(&ctx, &catalog, &mut rt, 257, 6, 64);
}

fn interleave_w4_gate_up_tiles(
    g_qw: &[u32],
    g_sc: &[u16],
    u_qw: &[u32],
    u_sc: &[u16],
    inter: usize,
    hidden: usize,
) -> (Vec<u32>, Vec<u16>) {
    let num_tiles = inter / xedeek_core::quant::w4a16::W4A16G128Spec::TILE_N;
    let num_kg = hidden / xedeek_core::quant::w4a16::W4A16G128Spec::GROUP_SIZE;
    let qw_tile = num_kg * 256;
    let sc_tile = num_kg * 16;
    let mut gu_qw = Vec::with_capacity(g_qw.len() + u_qw.len());
    let mut gu_sc = Vec::with_capacity(g_sc.len() + u_sc.len());
    for nt in 0..num_tiles {
        gu_qw.extend_from_slice(&g_qw[nt * qw_tile..(nt + 1) * qw_tile]);
        gu_qw.extend_from_slice(&u_qw[nt * qw_tile..(nt + 1) * qw_tile]);
        gu_sc.extend_from_slice(&g_sc[nt * sc_tile..(nt + 1) * sc_tile]);
        gu_sc.extend_from_slice(&u_sc[nt * sc_tile..(nt + 1) * sc_tile]);
    }
    (gu_qw, gu_sc)
}

fn max_swiglu_row_err(got_f16: &[u16], gate_f32: &[f32], up_f32: &[f32]) -> f32 {
    got_f16
        .iter()
        .zip(gate_f32.iter().zip(up_f32.iter()))
        .map(|(&got_bits, (&g, &u))| {
            let expected = (g / (1.0 + (-g).exp())) * u;
            (f16::from_bits(got_bits).to_f32() - expected).abs()
        })
        .fold(0.0f32, f32::max)
}

fn eval_w4_gu_grouped_splitk1_bn4_errors(
    ctx: &L0Context,
    catalog: &KernelCatalog,
    rt: &mut L0Runtime,
    tok_ids: [i32; 4],
    pair_ids: [i32; 4],
) -> [f32; 4] {
    use xedeek_core::quant::w4a16::{quantize_pack_w4a16_g128, ref_gemm_w4a16_g128};

    const HIDDEN: usize = 256; // num_kg = 2 -> SPLIT_K = 1
    const INTER: usize = 128;
    const M: usize = 5;

    let x_f16: Vec<u16> = (0..M * HIDDEN)
        .map(|i| {
            let v = (((i * 37 + 11) % 61) as f32 - 30.0) * 0.04;
            f16::from_f32(v).to_bits()
        })
        .collect();
    // Gate and up use distinct, negatively-biased vs positively-biased patterns so
    // any gate/up register clobber (silu(up)*up instead of silu(gate)*up) produces O(1) error.
    let w_gate: Vec<f32> = (0..INTER * HIDDEN)
        .map(|i| (((i * 29 + 7) % 43) as f32 - 25.0) * 0.008)
        .collect();
    let w_up: Vec<f32> = (0..INTER * HIDDEN)
        .map(|i| (((i * 53 + 19) % 47) as f32 - 19.0) * 0.008)
        .collect();

    let (g_qw, g_sc) = quantize_pack_w4a16_g128(&w_gate, INTER, HIDDEN).unwrap();
    let (u_qw, u_sc) = quantize_pack_w4a16_g128(&w_up, INTER, HIDDEN).unwrap();
    let (gu_qw, gu_sc) = interleave_w4_gate_up_tiles(&g_qw, &g_sc, &u_qw, &u_sc, INTER, HIDDEN);

    let ref_gate = ref_gemm_w4a16_g128(&x_f16, &g_qw, &g_sc, M, INTER, HIDDEN).unwrap();
    let ref_up = ref_gemm_w4a16_g128(&x_f16, &u_qw, &u_sc, M, INTER, HIDDEN).unwrap();

    let d_x = upload_slice(ctx, rt, &x_f16);
    let d_qw = upload_slice(ctx, rt, &gu_qw);
    let d_sc = upload_slice(ctx, rt, &gu_sc);
    let d_slots = upload_slice(ctx, rt, &[0i32]);
    let d_cnt = upload_slice(ctx, rt, &[4i32]);
    let d_tok_ids = upload_slice(
        ctx,
        rt,
        &[tok_ids[0], tok_ids[1], tok_ids[2], tok_ids[3], 0, 0, 0, 0],
    );
    let d_pair_ids = upload_slice(
        ctx,
        rt,
        &[
            pair_ids[0],
            pair_ids[1],
            pair_ids[2],
            pair_ids[3],
            0,
            0,
            0,
            0,
        ],
    );
    let d_out_mid = upload_slice(ctx, rt, &vec![f16::NAN.to_bits(); 4 * INTER]);

    {
        let sink = rt.compute().unwrap();
        moe_gate_up_swiglu_grouped(
            catalog,
            sink,
            false,
            d_x.device_addr(),
            d_qw.device_addr(),
            d_sc.device_addr(),
            d_slots.device_addr(),
            d_cnt.device_addr(),
            d_tok_ids.device_addr(),
            d_pair_ids.device_addr(),
            d_out_mid.device_addr(),
            1,
            INTER as i32,
            HIDDEN as i32,
            0.0,
            0.0,
        )
        .unwrap();
        sink.synchronize().unwrap();
    }

    let out_bytes = download_bytes(ctx, rt, &d_out_mid, 4 * INTER * 2);
    let out_f16: &[u16] = bytemuck::cast_slice(&out_bytes);
    std::array::from_fn(|r| {
        let pid = pair_ids[r] as usize;
        let tid = tok_ids[r] as usize;
        max_swiglu_row_err(
            &out_f16[pid * INTER..(pid + 1) * INTER],
            &ref_gate[tid * INTER..(tid + 1) * INTER],
            &ref_up[tid * INTER..(tid + 1) * INTER],
        )
    })
}

/// Regression test for the oneAPI 2026.2.1 IGC PHI-copy WAR clobber in
/// `launch_moe_gate_up_swiglu_grouped_impl<1, false>` (`SPLIT_K=1, BN=4`), where `r=0`
/// previously computed `silu(up) * up` instead of `silu(gate) * up`.
#[test]
fn moe_w4a16_gate_up_swiglu_grouped_splitk1_bn4_matches_scalar_ref() {
    let Some((ctx, catalog, mut rt)) = try_open_l0() else {
        return;
    };
    let errs =
        eval_w4_gu_grouped_splitk1_bn4_errors(&ctx, &catalog, &mut rt, [1, 4, 0, 3], [2, 0, 3, 1]);
    assert!(
        errs[0] < 0.01,
        "W4A16 grouped SPLIT_K=1 BN=4 r=0 mismatch: max_abs_err={}",
        errs[0]
    );
    assert!(
        errs[1] < 0.01,
        "W4A16 grouped SPLIT_K=1 BN=4 r=1 mismatch: max_abs_err={}",
        errs[1]
    );
    assert!(
        errs[2] < 0.01,
        "W4A16 grouped SPLIT_K=1 BN=4 r=2 mismatch: max_abs_err={}",
        errs[2]
    );
    assert!(
        errs[3] < 0.01,
        "W4A16 grouped SPLIT_K=1 BN=4 r=3 mismatch: max_abs_err={}",
        errs[3]
    );
}

/// Regression test proving FP32 `q8_lm_head` + `gpu_argmax_f32_{single,2stage}` preserves a
/// sub-FP16-ULP logit margin (`2 / 2048 = 0.0009765625` at `4.18359375`) where FP16 logits tie
/// and flip argmax to the lower token ID (`49 < 185`), including non-64-aligned tail vocabs.
#[test]
fn q8_lm_head_fp32_breaks_sub_fp16_ulp_margin_without_lower_id_tie() {
    use xedeek_core::quant::q8::quantize_pack_q8_g128;
    use xedeek_l0::MiscKernels;

    let Some((ctx, catalog, mut rt)) = try_open_l0() else {
        return;
    };

    const VOCAB: usize = 256;
    const HIDDEN: usize = 128;
    const SCALE: f32 = 1.0 / 2048.0; // exact power-of-2 FP16 scale
    const W_MAX: f32 = 127.0 * SCALE;
    const LARGE_VOCAB: usize = 32_781; // >= 32768 with non-64-aligned 13-element tail

    let x_f16 = [f16::from_f32(1.0).to_bits(); HIDDEN];
    let mut w_f32 = vec![0.0f32; VOCAB * HIDDEN];
    // Row 49: 67 * 127 + 57 = 8566 -> exact dot = 8566 / 2048 = 4.1826171875 (FP16 = 4.18359375)
    w_f32[49 * HIDDEN..49 * HIDDEN + 67].fill(W_MAX);
    w_f32[49 * HIDDEN + 67] = 57.0 * SCALE;
    // Row 185: 67 * 127 + 59 = 8568 -> exact dot = 8568 / 2048 = 4.18359375 (FP16 = 4.18359375)
    w_f32[185 * HIDDEN..185 * HIDDEN + 67].fill(W_MAX);
    w_f32[185 * HIDDEN + 67] = 59.0 * SCALE;

    // Non-64-aligned large FP32 logit vector: row 49 = 4.1826171875, tail row 32_775 = 4.18359375.
    let mut large_logits = vec![-1.0f32; LARGE_VOCAB];
    large_logits[49] = 8566.0 * SCALE;
    large_logits[32_775] = 8568.0 * SCALE;

    // Tiny non-64-aligned vocab (v = 17 < 64): exact tie at indices 3 and 15 must pick lower ID 3.
    let mut tiny_logits = vec![-2.0f32; 17];
    tiny_logits[3] = 8568.0 * SCALE;
    tiny_logits[15] = 8568.0 * SCALE;

    let (qw, sc) = quantize_pack_q8_g128(&w_f32, VOCAB, HIDDEN).unwrap();
    let d_x = upload_slice(&ctx, &mut rt, &x_f16);
    let d_qw = upload_slice(&ctx, &mut rt, &qw);
    let d_sc = upload_slice(&ctx, &mut rt, &sc);
    let d_large_f32 = upload_slice(&ctx, &mut rt, &large_logits);
    let d_tiny_f32 = upload_slice(&ctx, &mut rt, &tiny_logits);
    let d_logits_f16 = DeviceBuffer::alloc_aligned(&ctx, VOCAB * 2).unwrap();
    let d_out_tok_f16 = DeviceBuffer::alloc_aligned(&ctx, 64).unwrap();
    let d_logits_f32 = DeviceBuffer::alloc_aligned(&ctx, VOCAB * 4).unwrap();
    let d_out_tok_f32 = DeviceBuffer::alloc_aligned(&ctx, 64).unwrap();
    let d_out_tok_2stage = DeviceBuffer::alloc_aligned(&ctx, 64).unwrap();
    let d_out_tok_tiny = DeviceBuffer::alloc_aligned(&ctx, 64).unwrap();
    let d_scratch_vals = DeviceBuffer::alloc_aligned(&ctx, 2048).unwrap();
    let d_scratch_idxs = DeviceBuffer::alloc_aligned(&ctx, 2048).unwrap();

    {
        let sink = rt.compute().unwrap();
        let misc = MiscKernels::new(&catalog);
        W4a16Kernels::new(&catalog)
            .q8_g128_linear_f16(
                sink,
                d_x.device_addr(),
                d_qw.device_addr(),
                d_sc.device_addr(),
                d_logits_f16.device_addr(),
                1,
                VOCAB as i32,
                HIDDEN as i32,
                None,
                &[],
            )
            .unwrap();
        misc.gpu_argmax_f16_single(
            sink,
            d_logits_f16.device_addr(),
            d_out_tok_f16.device_addr(),
            None,
            1,
            VOCAB as i32,
            None,
            &[],
        )
        .unwrap();
        q8_lm_head(
            &catalog,
            sink,
            d_x.device_addr(),
            d_qw.device_addr(),
            d_sc.device_addr(),
            d_logits_f32.device_addr(),
            1,
            VOCAB as i32,
            HIDDEN as i32,
        )
        .unwrap();
        misc.gpu_argmax_f32_single(
            sink,
            d_logits_f32.device_addr(),
            d_out_tok_f32.device_addr(),
            None,
            1,
            VOCAB as i32,
            None,
            &[],
        )
        .unwrap();
        misc.gpu_argmax_f32_2stage(
            sink,
            d_large_f32.device_addr(),
            d_out_tok_2stage.device_addr(),
            None,
            d_scratch_vals.device_addr(),
            d_scratch_idxs.device_addr(),
            1,
            LARGE_VOCAB as i32,
            None,
            &[],
        )
        .unwrap();
        misc.gpu_argmax_f32_single(
            sink,
            d_tiny_f32.device_addr(),
            d_out_tok_tiny.device_addr(),
            None,
            1,
            17,
            None,
            &[],
        )
        .unwrap();
        sink.synchronize().unwrap();
    }

    let f16_bytes = download_bytes(&ctx, &mut rt, &d_logits_f16, VOCAB * 2);
    let f16_logits: &[u16] = bytemuck::cast_slice(&f16_bytes);
    let f16_argmax = i32::from_le_bytes(
        download_bytes(&ctx, &mut rt, &d_out_tok_f16, 4)[..4]
            .try_into()
            .unwrap(),
    );

    let f32_bytes = download_bytes(&ctx, &mut rt, &d_logits_f32, VOCAB * 4);
    let f32_logits: &[f32] = bytemuck::cast_slice(&f32_bytes);
    let f32_argmax_single = i32::from_le_bytes(
        download_bytes(&ctx, &mut rt, &d_out_tok_f32, 4)[..4]
            .try_into()
            .unwrap(),
    );
    let f32_argmax_2stage = i32::from_le_bytes(
        download_bytes(&ctx, &mut rt, &d_out_tok_2stage, 4)[..4]
            .try_into()
            .unwrap(),
    );
    let f32_argmax_tiny = i32::from_le_bytes(
        download_bytes(&ctx, &mut rt, &d_out_tok_tiny, 4)[..4]
            .try_into()
            .unwrap(),
    );

    let tied_f16 = f16::from_f32(8568.0 * SCALE).to_bits();
    assert_eq!(
        f16_logits[49], tied_f16,
        "FP16 row 49 should round to 4.18359375"
    );
    assert_eq!(
        f16_logits[185], tied_f16,
        "FP16 row 185 should round to 4.18359375"
    );
    assert_eq!(f16_argmax, 49, "FP16 tie-break should pick lower ID 49");

    assert_eq!(f32_logits[49], 8566.0 * SCALE, "FP32 row 49 mismatch");
    assert_eq!(f32_logits[185], 8568.0 * SCALE, "FP32 row 185 mismatch");
    assert_eq!(
        f32_argmax_single, 185,
        "FP32 single-stage argmax must pick true winner 185"
    );
    assert_eq!(
        f32_argmax_2stage, 32_775,
        "FP32 2-stage argmax must pick tail winner 32775 over 49"
    );
    assert_eq!(
        f32_argmax_tiny, 3,
        "FP32 single-stage argmax must break exact tie to lower ID 3"
    );
}
