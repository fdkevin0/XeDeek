//! Live A770 schema & launch smoke test for `kernels_ext` dispatch wrappers.

use half::f16;
use xedeek_l0::{
    AttnGateType, AttnKernels, DeviceBuffer, GdnChunkedPrefillParams, GdnKernels, Gqa256Params,
    GqaSparseDecode256Params, GqaUsmSparseDecode256Params, KernelCatalog, L0Context, L0Runtime,
    MiscKernels, MoeDownReduceArgs, MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeKernels,
    MoeM1GateUpParams, MoeRouter512Stage2MetaParams, MoeRouter512Stage2Params,
    MoeRouterStage1SharedGuParams, PinnedHostBuffer, QsaIndexerPrepQkParams,
    QsaIndexerScoreTopkParams, RealPleGateConvAddParams, TypedQ8LinearArgs, TypedResidual,
    W4a16Kernels, W4a16LinearSplitArgs,
};

fn try_open_l0() -> Option<(L0Context, KernelCatalog, L0Runtime)> {
    let dir = xedeek_l0::resolve_kernels_path();
    let ctx = dir.exists().then(L0Context::new)?.ok()?;
    let catalog = KernelCatalog::load_from_dir(&ctx, &dir).unwrap();
    Some((ctx.clone(), catalog, L0Runtime::new(ctx)))
}

fn pin_bytes(ctx: &L0Context, bytes: &[u8]) -> PinnedHostBuffer {
    let mut h = PinnedHostBuffer::alloc_aligned(ctx, bytes.len().max(64)).unwrap();
    h.write_bytes(bytes).unwrap();
    h
}

fn alloc_dev(ctx: &L0Context, bytes: usize) -> DeviceBuffer {
    DeviceBuffer::alloc_aligned(ctx, bytes.max(64)).unwrap()
}

fn upload_slice<T: bytemuck::Pod>(ctx: &L0Context, rt: &mut L0Runtime, vals: &[T]) -> DeviceBuffer {
    let bytes = bytemuck::cast_slice(vals);
    let (h, mut d) = (pin_bytes(ctx, bytes), alloc_dev(ctx, bytes.len()));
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
    let mut bufs = [
        alloc_dev(&ctx, 16 * 1024 * 1024),
        alloc_dev(&ctx, 16 * 1024 * 1024),
        alloc_dev(&ctx, 4 * 1024 * 1024),
    ];
    for buf in &mut bufs {
        sink.fill_zero(buf, None, &[]).unwrap();
    }
    sink.synchronize().unwrap();
    let [pa, pb, pc] = bufs.each_ref().map(DeviceBuffer::device_addr);

    MiscKernels::new(&catalog)
        .hc_input_mix(sink, pa, pb, pc, 2560, 1, Some(pb), Some(pa))
        .unwrap();
    MiscKernels::new(&catalog)
        .hc_block_inject(sink, pa, pb, pc, pa, 2560, 1, None)
        .unwrap();
    MiscKernels::new(&catalog)
        .hc_dual_block_inject_with_residual(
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
    MiscKernels::new(&catalog)
        .dhc_4stream_rmsnorm_inject_post(sink, pa, pb, Some(pc), pb, Some(pc), 2560, 1e-6, 1)
        .unwrap();
    MiscKernels::new(&catalog)
        .dhc_silu_pad(sink, pa, pb, 320, 384, 1)
        .unwrap();
    MiscKernels::new(&catalog)
        .dhc_gated_mix(sink, pa, pb, pc, 2560, 1)
        .unwrap();
    for (vh, h, m) in [(32, 2560, 1), (4, 256, 4)] {
        GdnKernels::new(&catalog)
            .gdn_ab_proj_f16(sink, pa, pb, pb, pc, pc, vh, h, m)
            .unwrap();
    }
    MoeKernels::new(&catalog)
        .moe_router_512_topk_with_hot_pack(
            sink,
            pb,
            Some(pc),
            &MoeRouter512Stage2Params {
                x: pa,
                logits_scratch: pc,
                out_ids: pb,
                out_wts: pc,
                out_k_eff: pc,
                shared_gate_w: pb,
                mlp_hc_post: pc,
                out_shared_hc_post: pc,
                num_experts: 512,
                hidden: 2560,
                top_k: 10,
                moe_min_k: 10,
                norm_topk_prob: 1,
                broadcast_mlp_post: 1,
                route_scale: 1.0,
                moe_top_p: 1.0,
                ..Default::default()
            },
            1,
            None,
        )
        .unwrap();
    MiscKernels::new(&catalog)
        .real_ple_gate_conv_add(
            sink,
            &RealPleGateConvAddParams {
                ple_key: pa,
                ple_val: pb,
                x_hc_inout: pb,
                norm_key_w: pc,
                norm_query_w: pc,
                norm_conv_w: pc,
                conv_w: pc,
                conv_hist: pc,
                hidden: 2560,
                eps: 1e-6,
                ..Default::default()
            },
            0,
        )
        .unwrap();
    AttnKernels::new(&catalog)
        .qsa_indexer_prep_qk(
            sink,
            &QsaIndexerPrepQkParams {
                qk_f16: pa,
                q_norm: pb,
                k_norm: pc,
                q_idx_out: pc,
                k_idx_cache: pb,
                m: 1,
                compress: 4,
                eps: 1e-6,
                ..Default::default()
            },
        )
        .unwrap();
    AttnKernels::new(&catalog)
        .qsa_indexer_prep_qk_batched(
            sink,
            &QsaIndexerPrepQkParams {
                qk_f16: pa,
                q_norm: pb,
                k_norm: pc,
                q_idx_out: pc,
                k_idx_cache: pb,
                k_idx_causal_out: pc,
                m: 4,
                compress: 4,
                eps: 1e-6,
                ..Default::default()
            },
        )
        .unwrap();
    let idx_scale = 1.0 / (128.0_f32).sqrt();
    AttnKernels::new(&catalog)
        .qsa_indexer_score_topk(
            sink,
            &QsaIndexerScoreTopkParams {
                q_idx: pa,
                k_idx: pb,
                head_weights: pc,
                scores_scratch: pc,
                out_indices: pb,
                out_count: pc,
                kv_len_imm: 16,
                compress: 4,
                budget: 2048,
                use_relu: 1,
                scale: idx_scale,
                ..Default::default()
            },
            0,
        )
        .unwrap();
    AttnKernels::new(&catalog)
        .qsa_indexer_score_topk_batched(
            sink,
            &QsaIndexerScoreTopkParams {
                q_idx: pa,
                k_idx: pb,
                k_idx_causal: pc,
                head_weights: pc,
                scores_scratch: pc,
                out_indices: pb,
                out_count: pc,
                m: 4,
                pos_start_imm: 16,
                compress: 4,
                budget: 2048,
                score_stride: 64,
                out_stride: 2048,
                use_relu: 1,
                scale: idx_scale,
                ..Default::default()
            },
            0,
        )
        .unwrap();

    let attn = AttnKernels::new(&catalog);
    attn.gqa_sparse_decode_256(
        sink,
        &GqaSparseDecode256Params {
            q_rot: pa,
            attn_gate: pb,
            k_pages: pb,
            k_scales: pc,
            v_pages: pb,
            v_scales: pc,
            page_table: pc,
            row_slots: pc,
            row_counts: pc,
            out: pa,
            m: 1,
            n_heads: 24,
            n_kv_heads: 2,
            row_slot_stride: 2048,
            ..Default::default()
        },
        AttnGateType::Sigmoid,
        None,
        &[],
    )
    .unwrap();
    attn.gqa_usm_sparse_decode_256(
        sink,
        &GqaUsmSparseDecode256Params {
            q_rot: pa,
            attn_gate: pb,
            k_pages_v: pb,
            k_scales_v: pc,
            v_pages_v: pb,
            v_scales_v: pc,
            page_table_v: pc,
            k_pages_h: pb,
            k_scales_h: pc,
            v_pages_h: pb,
            v_scales_h: pc,
            page_table_h: pc,
            row_slots: pc,
            row_counts: pc,
            out: pa,
            m: 1,
            n_heads: 24,
            n_kv_heads: 2,
            row_slot_stride: 2048,
            vram_cap_tokens: 2048,
            ..Default::default()
        },
        AttnGateType::Sigmoid,
        None,
        &[],
    )
    .unwrap();

    let w4 = W4a16Kernels::new(&catalog);
    for m in [16, 32] {
        w4.w4a16_linear_split(
            sink,
            &W4a16LinearSplitArgs {
                x: pa,
                qweight: pb,
                scales: pc,
                y0: pc,
                n0: 256,
                y1: pb,
                n1: 128,
                y2: 0,
                n2: 0,
                m,
                k: 256,
            },
            None,
            &[],
        )
        .unwrap();
    }
    for m in [1, 4, 32] {
        W4a16Kernels::new(&catalog)
            .fused_w4a16_gate_up_silu(sink, pa, pb, pc, pc, m, 640, 2560)
            .unwrap();
    }
    GdnKernels::new(&catalog)
        .gdn_chunked_prefill(
            sink,
            &GdnChunkedPrefillParams {
                qkv_conv: pa,
                z: pb,
                a: pc,
                b: pc,
                a_log: pb,
                dt_bias: pb,
                norm_w: pb,
                rec_state: pb,
                out: pb,
                m: 32,
                num_v_heads: 32,
                eps: 1e-6,
                q_scale: 1.0 / (128.0_f32).sqrt(),
                ..Default::default()
            },
            16,
            AttnGateType::Sigmoid,
        )
        .unwrap();
    AttnKernels::new(&catalog)
        .gqa_prefill_256(
            sink,
            &Gqa256Params {
                q_rot: pa,
                attn_gate: pb,
                k_pages: pb,
                k_scales: pc,
                v_pages: pb,
                v_scales: pc,
                page_table: pc,
                out: pc,
                m: 16,
                n_heads: 24,
                n_kv_heads: 2,
                ..Default::default()
            },
            AttnGateType::Sigmoid,
        )
        .unwrap();
    MiscKernels::new(&catalog)
        .f16_to_f32(sink, pa, pb, 4096, None, &[])
        .unwrap();
    MoeKernels::new(&catalog)
        .moe_w4a16_gate_up_swiglu(
            sink,
            &MoeM1GateUpParams {
                x: pa,
                experts_qw: pb,
                experts_sc: pc,
                active_expert_ids: pc,
                out_mid: pc,
                inter: 128,
                ..Default::default()
            },
            1,
            256,
            0,
        )
        .unwrap();
    for (is_w3a16, ng, inter, hidden) in [
        (true, 4, 640, 2560),
        (true, 160, 640, 2560),
        (false, 4, 128, 256),
        (false, 160, 128, 256),
    ] {
        MoeKernels::new(&catalog)
            .moe_gate_up_swiglu_grouped(
                sink,
                is_w3a16,
                &MoeGroupedGateUpParams {
                    x: pa,
                    experts_qw: pb,
                    experts_sc: pc,
                    group_slots: pc,
                    group_tok_cnt: pc,
                    group_tok_ids: pc,
                    group_pair_ids: pc,
                    out_mid: pb,
                    num_groups: ng,
                    inter,
                    hidden,
                    ..Default::default()
                },
            )
            .unwrap();
    }
    for (is_w3a16, m, top_k, ng, hidden, inter) in [
        (true, 4, 10, 4, 2560, 640),
        (true, 32, 10, 160, 2560, 640),
        (false, 4, 4, 4, 256, 128),
        (false, 32, 4, 160, 256, 128),
    ] {
        MoeKernels::new(&catalog)
            .moe_down_grouped_accum(
                sink,
                is_w3a16,
                &MoeGroupedDownStage1Params {
                    x_mid: pa,
                    experts_qw: pb,
                    experts_sc: pc,
                    group_slots: pc,
                    group_tok_cnt: pc,
                    group_pair_ids: pc,
                    group_tok_wts: pc,
                    pair_out_half: pc,
                    num_groups: ng,
                    hidden,
                    inter,
                    ..Default::default()
                },
                &MoeDownReduceArgs {
                    pair_out_half: pc,
                    tok_hot_cnt: pc,
                    tok_hot_pair_ids: pb,
                    y: pc,
                    m,
                    top_k,
                    hidden,
                    residual_add: None,
                },
            )
            .unwrap();
    }
    sink.synchronize().unwrap();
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
        let mk_kv = |mul, add| {
            (0..max_pages * page_data_b)
                .map(|i| (((i * mul + add) % 241) as i32 - 120) as i8 as u8)
                .collect()
        };
        let mk_sc = |base: f32, m_mod, step: f32| {
            (0..max_pages * page_scale_e)
                .map(|i| f16::from_f32(base + ((i % m_mod) as f32) * step).to_bits())
                .collect()
        };
        let mk_q = |mul, m_mod, off: f32, step: f32| {
            (0..m * q_dim)
                .map(|i| f16::from_f32((((i * mul) % m_mod) as f32 - off) * step).to_bits())
                .collect()
        };
        Self {
            pt: (0..max_pages)
                .map(|i| {
                    if i < 32 {
                        i as i32
                    } else {
                        (32 + ((i - 32) * 13 + 5) % (max_pages - 32)) as i32
                    }
                })
                .collect(),
            k: mk_kv(37, 11),
            v: mk_kv(29, 7),
            ks: mk_sc(0.02, 19, 0.005),
            vs: mk_sc(0.015, 23, 0.004),
            q: mk_q(17, 41, 20.0, 0.05),
            gate: mk_q(13, 31, 15.0, 0.1),
        }
    }

    fn pack_dense_row(
        &self,
        row_slots: &[i32],
        n_kv_heads: usize,
        dst: &mut [PinnedHostBuffer; 4],
    ) {
        let [dk, dv, dks_b, dvs_b] = dst;
        let (dk, dv) = (dk.as_bytes_mut(), dv.as_bytes_mut());
        let (dks, dvs): (&mut [u16], &mut [u16]) = (
            bytemuck::cast_slice_mut(dks_b.as_bytes_mut()),
            bytemuck::cast_slice_mut(dvs_b.as_bytes_mut()),
        );
        for (dst_pos, &src_pos_i32) in row_slots.iter().enumerate() {
            let src_pos = src_pos_i32 as usize;
            let (sp, ss, dp, ds) = (
                self.pt[src_pos / 64] as usize,
                src_pos % 64,
                dst_pos / 64,
                dst_pos % 64,
            );
            for kvh in 0..n_kv_heads {
                let (so, doff) = (
                    (sp * n_kv_heads + kvh) * 64 + ss,
                    (dp * n_kv_heads + kvh) * 64 + ds,
                );
                dk[doff * 256..(doff + 1) * 256].copy_from_slice(&self.k[so * 256..(so + 1) * 256]);
                dv[doff * 256..(doff + 1) * 256].copy_from_slice(&self.v[so * 256..(so + 1) * 256]);
                dks[doff] = self.ks[so];
                dvs[doff] = self.vs[so];
            }
        }
    }
}

fn check_sparse_decode_zero_ulp(
    ctx: &L0Context,
    catalog: &KernelCatalog,
    rt: &mut L0Runtime,
    counts: &[i32],
    usm_vram_cap: Option<usize>,
    gate_type: AttnGateType,
) {
    const N_HEADS: usize = 24;
    const N_KV_HEADS: usize = 2;
    const Q_DIM: usize = N_HEADS * 256;
    const MAX_PAGES: usize = 80;
    const DENSE_PAGES: usize = 32;
    const STRIDE: usize = 2048;
    const PAGE_DATA_B: usize = N_KV_HEADS * 64 * 256;
    const PAGE_SCALE_B: usize = N_KV_HEADS * 64 * 2;

    let m = counts.len();
    let truth = SparseKvTruth::build(m, N_HEADS, N_KV_HEADS, MAX_PAGES);
    let mut slots = vec![0i32; m * STRIDE];
    for (r, &cnt) in counts.iter().enumerate() {
        for j in 0..(cnt as usize) {
            slots[r * STRIDE + j] = match usm_vram_cap {
                None => (2048 + ((r * 73 + j * 11) % 3000)) as i32,
                Some(cap) => match (j, cap > 0) {
                    (0, true) => (cap - 1) as i32,
                    (1, _) => cap as i32,
                    (_, true) if j % 2 == 0 => ((r * 73 + j * 11) % cap) as i32,
                    _ => (2048 + ((r * 73 + j * 11) % 3000)) as i32,
                },
            };
        }
    }
    let mut cnts = [0i32; 16];
    cnts[..m].copy_from_slice(counts);

    let (d_q, d_gate, d_slots, d_cnts) = (
        upload_slice(ctx, rt, &truth.q),
        upload_slice(ctx, rt, &truth.gate),
        upload_slice(ctx, rt, &slots),
        upload_slice(ctx, rt, &cnts),
    );
    let (d_out_sparse, d_out_ref) = (alloc_dev(ctx, m * Q_DIM * 2), alloc_dev(ctx, m * Q_DIM * 2));
    let gate_addr = if gate_type == AttnGateType::None {
        0
    } else {
        d_gate.device_addr()
    };

    let (mut kv_ref, pt_ref) = if let Some(vram_cap_tokens) = usm_vram_cap {
        let vp = (vram_cap_tokens / 64).max(1);
        let (k_v, v_v) = (
            upload_slice(ctx, rt, &truth.k[..vp * PAGE_DATA_B]),
            upload_slice(ctx, rt, &truth.v[..vp * PAGE_DATA_B]),
        );
        let (ks_v, vs_v) = (
            upload_slice(ctx, rt, &truth.ks[..vp * N_KV_HEADS * 64]),
            upload_slice(ctx, rt, &truth.vs[..vp * N_KV_HEADS * 64]),
        );
        let (pt_v, pt_h) = (
            upload_slice(ctx, rt, &(0..vp as i32).collect::<Vec<_>>()),
            upload_slice(ctx, rt, &truth.pt),
        );
        // Poison [0..vram_cap_tokens) in Host USM so accidental Host USM reads for VRAM slots fail.
        let (mut h_k, mut h_v) = (pin_bytes(ctx, &truth.k), pin_bytes(ctx, &truth.v));
        let (h_ks, h_vs) = (
            pin_bytes(ctx, bytemuck::cast_slice(&truth.ks)),
            pin_bytes(ctx, bytemuck::cast_slice(&truth.vs)),
        );
        let poison_b = (vram_cap_tokens / 64) * PAGE_DATA_B;
        if poison_b > 0 {
            h_k.as_bytes_mut()[..poison_b].fill(0x5A);
            h_v.as_bytes_mut()[..poison_b].fill(0x5A);
        }
        AttnKernels::new(catalog)
            .gqa_usm_sparse_decode_256(
                rt.compute().unwrap(),
                &GqaUsmSparseDecode256Params {
                    q_rot: d_q.device_addr(),
                    attn_gate: gate_addr,
                    k_pages_v: k_v.device_addr(),
                    k_scales_v: ks_v.device_addr(),
                    v_pages_v: v_v.device_addr(),
                    v_scales_v: vs_v.device_addr(),
                    page_table_v: pt_v.device_addr(),
                    k_pages_h: h_k.as_bytes().as_ptr() as u64,
                    k_scales_h: h_ks.as_bytes().as_ptr() as u64,
                    v_pages_h: h_v.as_bytes().as_ptr() as u64,
                    v_scales_h: h_vs.as_bytes().as_ptr() as u64,
                    page_table_h: pt_h.device_addr(),
                    row_slots: d_slots.device_addr(),
                    row_counts: d_cnts.device_addr(),
                    out: d_out_sparse.device_addr(),
                    m: m as i32,
                    n_heads: N_HEADS as i32,
                    n_kv_heads: N_KV_HEADS as i32,
                    row_slot_stride: STRIDE as i32,
                    vram_cap_tokens: vram_cap_tokens as i32,
                    ..Default::default()
                },
                gate_type,
                None,
                &[],
            )
            .unwrap();
        rt.compute().unwrap().synchronize().unwrap();
        (
            [
                alloc_dev(ctx, DENSE_PAGES * PAGE_DATA_B),
                alloc_dev(ctx, DENSE_PAGES * PAGE_DATA_B),
                alloc_dev(ctx, DENSE_PAGES * PAGE_SCALE_B),
                alloc_dev(ctx, DENSE_PAGES * PAGE_SCALE_B),
            ],
            upload_slice(ctx, rt, &(0..DENSE_PAGES as i32).collect::<Vec<_>>()),
        )
    } else {
        let (d_k, d_v, d_ks, d_vs, d_pt) = (
            upload_slice(ctx, rt, &truth.k),
            upload_slice(ctx, rt, &truth.v),
            upload_slice(ctx, rt, &truth.ks),
            upload_slice(ctx, rt, &truth.vs),
            upload_slice(ctx, rt, &truth.pt),
        );
        AttnKernels::new(catalog)
            .gqa_sparse_decode_256(
                rt.compute().unwrap(),
                &GqaSparseDecode256Params {
                    q_rot: d_q.device_addr(),
                    attn_gate: gate_addr,
                    k_pages: d_k.device_addr(),
                    k_scales: d_ks.device_addr(),
                    v_pages: d_v.device_addr(),
                    v_scales: d_vs.device_addr(),
                    page_table: d_pt.device_addr(),
                    row_slots: d_slots.device_addr(),
                    row_counts: d_cnts.device_addr(),
                    out: d_out_sparse.device_addr(),
                    m: m as i32,
                    n_heads: N_HEADS as i32,
                    n_kv_heads: N_KV_HEADS as i32,
                    row_slot_stride: STRIDE as i32,
                    ..Default::default()
                },
                gate_type,
                None,
                &[],
            )
            .unwrap();
        rt.compute().unwrap().synchronize().unwrap();
        ([d_k, d_v, d_ks, d_vs], d_pt)
    };
    let pt_ref_addr = pt_ref.device_addr();

    let mut h_dense = [
        PinnedHostBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_DATA_B).unwrap(),
        PinnedHostBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_DATA_B).unwrap(),
        PinnedHostBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_SCALE_B).unwrap(),
        PinnedHostBuffer::alloc_aligned(ctx, DENSE_PAGES * PAGE_SCALE_B).unwrap(),
    ];
    for (r, &cnt) in counts.iter().enumerate() {
        truth.pack_dense_row(
            &slots[r * STRIDE..r * STRIDE + (cnt as usize)],
            N_KV_HEADS,
            &mut h_dense,
        );
        let need_pages = (cnt as usize).div_ceil(64);
        let sink = rt.compute().unwrap();
        for ((dst, src), len) in kv_ref.iter_mut().zip(&h_dense).zip([
            need_pages * PAGE_DATA_B,
            need_pages * PAGE_DATA_B,
            need_pages * PAGE_SCALE_B,
            need_pages * PAGE_SCALE_B,
        ]) {
            sink.copy_h2d(dst, src, len, None, &[]).unwrap();
        }
        let off = (r * Q_DIM * 2) as u64;
        AttnKernels::new(catalog)
            .gqa_decode_256(
                sink,
                &Gqa256Params {
                    q_rot: d_q.device_addr() + off,
                    attn_gate: if gate_type == AttnGateType::None {
                        0
                    } else {
                        d_gate.device_addr() + off
                    },
                    k_pages: kv_ref[0].device_addr(),
                    k_scales: kv_ref[2].device_addr(),
                    v_pages: kv_ref[1].device_addr(),
                    v_scales: kv_ref[3].device_addr(),
                    page_table: pt_ref_addr,
                    out: d_out_ref.device_addr() + off,
                    m: 1,
                    pos_start_imm: cnt - 1,
                    n_heads: N_HEADS as i32,
                    n_kv_heads: N_KV_HEADS as i32,
                    ..Default::default()
                },
                gate_type,
                None,
                &[],
            )
            .unwrap();
        sink.synchronize().unwrap();
    }
    assert_eq!(
        download_bytes(ctx, rt, &d_out_sparse, m * Q_DIM * 2),
        download_bytes(ctx, rt, &d_out_ref, m * Q_DIM * 2),
        "0-ULP mismatch for m={m}, usm_vram_cap={usm_vram_cap:?}, gate_type={gate_type:?}"
    );
}

fn run_sparse_cases(cases: &[(&[i32], Option<usize>, AttnGateType)]) {
    let Some((ctx, catalog, mut rt)) = try_open_l0() else {
        return;
    };
    for &(counts, cap, gate) in cases {
        check_sparse_decode_zero_ulp(&ctx, &catalog, &mut rt, counts, cap, gate);
    }
}

#[test]
fn gqa_sparse_decode_256_zero_ulp_parity() {
    run_sparse_cases(&[
        (&[211], None, AttnGateType::Sigmoid),
        (&[212], None, AttnGateType::Swish),
        (&[213], None, AttnGateType::None),
        (&[201, 204, 211, 213, 214, 217], None, AttnGateType::Sigmoid),
        (
            &[2019, 2027, 2033, 2041, 2045, 2048],
            None,
            AttnGateType::Sigmoid,
        ),
        (&[199, 200, 205, 212, 218, 223], None, AttnGateType::Swish),
        (&[196, 197, 198, 199, 200, 203], None, AttnGateType::None),
    ]);
}

#[test]
fn gqa_usm_sparse_decode_256_zero_ulp_parity() {
    run_sparse_cases(&[
        (&[211], Some(2048), AttnGateType::Sigmoid),
        (&[212], Some(2048), AttnGateType::Swish),
        (&[213], Some(2048), AttnGateType::None),
        (
            &[201, 204, 211, 213, 214, 217],
            Some(2048),
            AttnGateType::Sigmoid,
        ),
        (
            &[2019, 2027, 2033, 2041, 2045, 2048],
            Some(2048),
            AttnGateType::Sigmoid,
        ),
        (
            &[199, 200, 205, 212, 218, 223],
            Some(2048),
            AttnGateType::Swish,
        ),
        (&[196, 197, 198, 199, 200, 203], Some(0), AttnGateType::None),
    ]);
}

#[test]
fn batched_qsa_indexer_matches_single_row_bit_exact() {
    let Some((ctx, catalog, mut rt)) = try_open_l0() else {
        return;
    };
    const COMPRESS: usize = 4;
    const QK_DIM: usize = 5 * 128;
    for (pos_start, m, budget) in [
        (2049usize, 6usize, 2048usize),
        (2543, 8, 2048),
        (257, 6, 64),
    ] {
        let max_blocks = ((pos_start + m).div_ceil(COMPRESS) + 16).max(8192);
        let qk_vals: Vec<u16> = (0..m * QK_DIM)
            .map(|i| f16::from_f32((((i * 19 + 3) % 53) as f32 - 26.0) * 0.125).to_bits())
            .collect();
        let qn_vals: Vec<f32> = (0..128).map(|i| 0.8 + (i as f32) * 0.005).collect();
        let kn_vals: Vec<f32> = (0..128).map(|i| 1.1 - (i as f32) * 0.003).collect();
        let hw_vals = [0.7f32, 1.2, 0.9, 1.4];
        let k_init: Vec<f32> = (0..max_blocks * 128)
            .map(|i| (((i * 23 + 5) % 47) as f32 - 23.0) * 0.05)
            .collect();

        let (d_qk, d_qn, d_kn, d_hw) = (
            upload_slice(&ctx, &mut rt, &qk_vals),
            upload_slice(&ctx, &mut rt, &qn_vals),
            upload_slice(&ctx, &mut rt, &kn_vals),
            upload_slice(&ctx, &mut rt, &hw_vals),
        );
        let (d_k_ref, d_k_bat) = (
            upload_slice(&ctx, &mut rt, &k_init),
            upload_slice(&ctx, &mut rt, &k_init),
        );
        let (
            d_k_causal,
            d_q_ref,
            d_q_bat,
            d_sc_ref,
            d_sc_bat,
            d_idx_ref,
            d_idx_bat,
            d_cnt_ref,
            d_cnt_bat,
        ) = (
            alloc_dev(&ctx, m * 128 * 4),
            alloc_dev(&ctx, 4 * 128 * 4),
            alloc_dev(&ctx, m * 4 * 128 * 4),
            alloc_dev(&ctx, max_blocks * 4),
            alloc_dev(&ctx, m * max_blocks * 4),
            alloc_dev(&ctx, budget * 4),
            alloc_dev(&ctx, m * budget * 4),
            alloc_dev(&ctx, 64),
            alloc_dev(&ctx, 64),
        );
        {
            let sink = rt.compute().unwrap();
            AttnKernels::new(&catalog)
                .qsa_indexer_prep_qk_batched(
                    sink,
                    &QsaIndexerPrepQkParams {
                        qk_f16: d_qk.device_addr(),
                        q_norm: d_qn.device_addr(),
                        k_norm: d_kn.device_addr(),
                        q_idx_out: d_q_bat.device_addr(),
                        k_idx_cache: d_k_bat.device_addr(),
                        k_idx_causal_out: d_k_causal.device_addr(),
                        m: m as i32,
                        pos_start_imm: pos_start as i32,
                        compress: COMPRESS as i32,
                        eps: 1e-6,
                        ..Default::default()
                    },
                )
                .unwrap();
            AttnKernels::new(&catalog)
                .qsa_indexer_score_topk_batched(
                    sink,
                    &QsaIndexerScoreTopkParams {
                        q_idx: d_q_bat.device_addr(),
                        k_idx: d_k_bat.device_addr(),
                        k_idx_causal: d_k_causal.device_addr(),
                        head_weights: d_hw.device_addr(),
                        scores_scratch: d_sc_bat.device_addr(),
                        out_indices: d_idx_bat.device_addr(),
                        out_count: d_cnt_bat.device_addr(),
                        m: m as i32,
                        pos_start_imm: pos_start as i32,
                        compress: COMPRESS as i32,
                        budget: budget as i32,
                        score_stride: max_blocks as i32,
                        out_stride: budget as i32,
                        use_relu: 1,
                        scale: 1.0 / (128.0_f32).sqrt(),
                        ..Default::default()
                    },
                    0,
                )
                .unwrap();
        }
        assert_eq!(
            bytemuck::cast_slice::<u8, f32>(&download_bytes(&ctx, &mut rt, &d_hw, 16)),
            &hw_vals,
            "d_hw overwritten!"
        );
        let (bat_idx_b, bat_cnt_b, bat_k_b, bat_sc_b) = (
            download_bytes(&ctx, &mut rt, &d_idx_bat, m * budget * 4),
            download_bytes(&ctx, &mut rt, &d_cnt_bat, 64),
            download_bytes(&ctx, &mut rt, &d_k_bat, max_blocks * 128 * 4),
            download_bytes(&ctx, &mut rt, &d_sc_bat, m * max_blocks * 4),
        );
        let (bat_scores, bat_cnts, bat_all_idx): (&[f32], &[i32], &[i32]) = (
            bytemuck::cast_slice(&bat_sc_b),
            &bytemuck::cast_slice::<u8, i32>(&bat_cnt_b)[..m],
            bytemuck::cast_slice(&bat_idx_b),
        );
        for r in 0..m {
            let pos_r = pos_start + r;
            {
                let sink = rt.compute().unwrap();
                AttnKernels::new(&catalog)
                    .qsa_indexer_prep_qk(
                        sink,
                        &QsaIndexerPrepQkParams {
                            qk_f16: d_qk.device_addr() + (r * QK_DIM * 2) as u64,
                            q_norm: d_qn.device_addr(),
                            k_norm: d_kn.device_addr(),
                            q_idx_out: d_q_ref.device_addr(),
                            k_idx_cache: d_k_ref.device_addr(),
                            m: 1,
                            pos_start_imm: pos_r as i32,
                            compress: COMPRESS as i32,
                            eps: 1e-6,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                AttnKernels::new(&catalog)
                    .qsa_indexer_score_topk(
                        sink,
                        &QsaIndexerScoreTopkParams {
                            q_idx: d_q_ref.device_addr(),
                            k_idx: d_k_ref.device_addr(),
                            head_weights: d_hw.device_addr(),
                            scores_scratch: d_sc_ref.device_addr(),
                            out_indices: d_idx_ref.device_addr(),
                            out_count: d_cnt_ref.device_addr(),
                            kv_len_imm: (pos_r + 1) as i32,
                            compress: COMPRESS as i32,
                            budget: budget as i32,
                            use_relu: 1,
                            scale: 1.0 / (128.0_f32).sqrt(),
                            ..Default::default()
                        },
                        0,
                    )
                    .unwrap();
            }
            let n_bid_r = (pos_r + 1).div_ceil(COMPRESS);
            let (one_idx_b, one_cnt_b, one_sc_b) = (
                download_bytes(&ctx, &mut rt, &d_idx_ref, budget * 4),
                download_bytes(&ctx, &mut rt, &d_cnt_ref, 64),
                download_bytes(&ctx, &mut rt, &d_sc_ref, n_bid_r * 4),
            );
            assert_eq!(
                &bat_scores[r * max_blocks..r * max_blocks + n_bid_r],
                bytemuck::cast_slice::<u8, f32>(&one_sc_b),
                "score mismatch at row {r}"
            );
            let raw_n =
                bytemuck::cast_slice::<u8, i32>(&one_cnt_b)[0].clamp(0, budget as i32) as usize;
            let mut expected: Vec<i32> = bytemuck::cast_slice::<u8, i32>(&one_idx_b)[..raw_n]
                .iter()
                .copied()
                .filter(|&x| x >= 0 && (x as usize) < pos_r)
                .take(budget - 1)
                .collect();
            expected.push(pos_r as i32);
            assert_eq!(
                &bat_all_idx[r * budget..r * budget + (bat_cnts[r] as usize)],
                expected.as_slice(),
                "mismatch at row {r}"
            );
        }
        assert_eq!(
            bat_k_b,
            download_bytes(&ctx, &mut rt, &d_k_ref, max_blocks * 128 * 4),
            "k_idx_cache mismatch"
        );
    }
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
        MoeKernels::new(catalog)
            .moe_gate_up_swiglu_grouped(
                sink,
                false,
                &MoeGroupedGateUpParams {
                    x: d_x.device_addr(),
                    experts_qw: d_qw.device_addr(),
                    experts_sc: d_sc.device_addr(),
                    group_slots: d_slots.device_addr(),
                    group_tok_cnt: d_cnt.device_addr(),
                    group_tok_ids: d_tok_ids.device_addr(),
                    group_pair_ids: d_pair_ids.device_addr(),
                    out_mid: d_out_mid.device_addr(),
                    num_groups: 1,
                    inter: INTER as i32,
                    hidden: HIDDEN as i32,
                    ..Default::default()
                },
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

#[test]
#[ignore = "requires live Intel Arc A770 and a rebuilt kernel pack"]
fn inkling_w4_grouped_and_xmx_use_raw_gate_for_sigmoid() {
    let (ctx, catalog, mut rt) = try_open_l0().expect("live Level Zero device and kernels");
    const HIDDEN: usize = 256;
    const INTER: usize = 64;
    // Signed W4 -1 and +1 with scale 1/32 and all-ones input give gate=-8 and up=8.
    let scales = [f16::from_f32(1.0 / 32.0).to_bits(); INTER * HIDDEN / 128];
    let (weights, scales) = interleave_w4_gate_up_tiles(
        &[0x7777_7777; INTER * HIDDEN / 8],
        &scales,
        &[0x9999_9999; INTER * HIDDEN / 8],
        &scales,
        INTER,
        HIDDEN,
    );
    let x = upload_slice(&ctx, &mut rt, &[f16::ONE.to_bits(); 2 * HIDDEN]);
    let qw = upload_slice(&ctx, &mut rt, &weights);
    let sc = upload_slice(&ctx, &mut rt, &scales);
    let mut counts = [0i32; 129];
    counts[0] = 2;
    let slots = upload_slice(&ctx, &mut rt, &[0i32; 129]);
    let counts = upload_slice(&ctx, &mut rt, &counts);
    let ids = upload_slice(&ctx, &mut rt, &[0i32, 1, 0, 0, 0, 0, 0, 0]);
    let mut check = |groups| {
        let out = upload_slice(&ctx, &mut rt, &[f16::NAN.to_bits(); 2 * INTER]);
        MoeKernels::new(&catalog)
            .moe_gate_up_swiglu_grouped(
                rt.compute().unwrap(),
                false,
                &MoeGroupedGateUpParams {
                    x: x.device_addr(),
                    experts_qw: qw.device_addr(),
                    experts_sc: sc.device_addr(),
                    group_slots: slots.device_addr(),
                    group_tok_cnt: counts.device_addr(),
                    group_tok_ids: ids.device_addr(),
                    group_pair_ids: ids.device_addr(),
                    out_mid: out.device_addr(),
                    num_groups: groups,
                    inter: INTER as i32,
                    hidden: HIDDEN as i32,
                    act_p0: 4.0,
                    act_p1: 25.0,
                    ..Default::default()
                },
            )
            .unwrap();
        let raw = download_bytes(&ctx, &mut rt, &out, 4 * INTER);
        let values: &[u16] = bytemuck::cast_slice(&raw);
        // Inkling's cap(g) * sigmoid(g) * cap(u) rounds to -0.01001 in FP16.
        assert!(
            values
                .iter()
                .all(|&v| (f16::from_bits(v).to_f32() + 0.010_006).abs() < 0.000_02),
            "groups={groups}, first={}",
            f16::from_bits(values[0])
        );
    };
    check(1);
    check(129);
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
    let mut d_logits_f16 = DeviceBuffer::alloc_aligned(&ctx, VOCAB * 2).unwrap();
    let mut d_out_tok_f16 = DeviceBuffer::alloc_aligned(&ctx, 64).unwrap();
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
                TypedQ8LinearArgs {
                    x: d_x.typed_subslice_ref::<u16>(0, HIDDEN).unwrap(),
                    qweight: d_qw
                        .typed_subslice_ref::<u32>(0, VOCAB * (HIDDEN / 4))
                        .unwrap(),
                    scales: d_sc
                        .typed_subslice_ref::<u16>(0, VOCAB * (HIDDEN / 128))
                        .unwrap(),
                    out: d_logits_f16.typed_subslice_mut::<u16>(0, VOCAB).unwrap(),
                    m: 1,
                    out_features: VOCAB as i32,
                    in_features: HIDDEN as i32,
                    bias: None,
                    residual: TypedResidual::None,
                },
                None,
                &[],
            )
            .unwrap();
        misc.gpu_argmax_f16_single(
            sink,
            d_logits_f16.as_typed_ref::<u16>().unwrap(),
            d_out_tok_f16.as_typed_mut::<i32>().unwrap(),
            None,
            1,
            VOCAB as i32,
            None,
            &[],
        )
        .unwrap();
        W4a16Kernels::new(&catalog)
            .q8_lm_head(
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

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn qwen4_verify_router_matches_the_single_token_kernel() {
    use xedeek_core::quant::w4a16::quantize_pack_w4a16_g128;

    const H: usize = 2048;
    const E: usize = 256;
    const I: usize = 512;
    let (ctx, catalog, mut rt) = try_open_l0().expect("Qwen4 router requires a live A770");
    let values = |n: usize, offset: f32, scale: f32| {
        (0..n)
            .map(|i| ((i as f32 + offset) * 0.0317).sin() * scale)
            .collect::<Vec<_>>()
    };
    let halves = |v: Vec<f32>| {
        v.into_iter()
            .map(|x| f16::from_f32(x).to_bits())
            .collect::<Vec<_>>()
    };
    let x = upload_slice(&ctx, &mut rt, &halves(values(H, 17., 1.)).repeat(4));
    let router = upload_slice(&ctx, &mut rt, &halves(values(E * H, 101., 0.002)));
    let gate = upload_slice(&ctx, &mut rt, &halves(values(H, 67., 0.1)));
    let post = upload_slice(&ctx, &mut rt, &[0.2f32, 0.6, 0.8, 0.5].repeat(4));
    let weights: Vec<_> = (0..2 * I * H)
        .map(|i| (((i + 509) as f32) * 0.0213 - 0.19).cos() * 0.35)
        .collect();
    let (qw, sc) = quantize_pack_w4a16_g128(&weights, 2 * I, H).unwrap();
    let qw = upload_slice(&ctx, &mut rt, &qw);
    let sc = upload_slice(&ctx, &mut rt, &sc);
    let slots = upload_slice(&ctx, &mut rt, &[-1i16; E]);
    let meta = alloc_dev(&ctx, 16 * 1024);
    let [logits, ids, wts, shared, mid] =
        [4 * E, 32, 32, 16, 2 * I].map(|row| alloc_dev(&ctx, 4 * row));
    let [l, id, w, sh, out] = [&logits, &ids, &wts, &shared, &mid].map(DeviceBuffer::device_addr);
    let gu = MoeRouterStage1SharedGuParams {
        shared_gu_qw: qw.device_addr(),
        shared_gu_sc: sc.device_addr(),
        shared_mid: out,
        sh_inter: I as i32,
        ..Default::default()
    };
    let (x_addr, r, g, p) = (
        x.device_addr(),
        router.device_addr(),
        gate.device_addr(),
        post.device_addr(),
    );
    let run = |rt: &mut L0Runtime, m: i32| {
        MoeKernels::new(&catalog)
            .moe_router_512_topk_with_hot_pack(
                rt.compute().unwrap(),
                r,
                None,
                &MoeRouter512Stage2Params {
                    x: x_addr,
                    logits_scratch: l,
                    out_ids: id,
                    out_wts: w,
                    shared_gate_w: g,
                    mlp_hc_post: p,
                    out_shared_hc_post: sh,
                    num_experts: E as i32,
                    hidden: H as i32,
                    top_k: 8,
                    norm_topk_prob: 1,
                    route_scale: 1.,
                    moe_top_p: 1.,
                    ..Default::default()
                },
                m,
                Some(&gu),
            )
            .unwrap();
    };
    run(&mut rt, 1);
    let outputs = [
        (&mid, 2 * I, "shared GU"),
        (&logits, 4 * E, "router logits"),
        (&shared, 16, "shared post"),
        (&ids, 32, "expert IDs"),
        (&wts, 32, "routing weights"),
    ];
    let reference = outputs.map(|(buf, len, _)| download_bytes(&ctx, &mut rt, buf, len));
    let verify = |rt: &mut L0Runtime, m: usize| {
        let mut check_output = |i: usize| {
            let (buf, len, label) = outputs[i];
            let actual = download_bytes(&ctx, rt, buf, m * len);
            let first = actual
                .iter()
                .zip(reference[i].iter().cycle())
                .position(|(a, b)| a != b);
            assert_eq!(first, None, "{label} M={m}");
        };
        check_output(0);
        check_output(1);
        check_output(2);
        check_output(3);
        check_output(4);
    };
    let mut check = |m: usize| {
        MoeKernels::new(&catalog)
            .moe_router_512_topk_mb_with_batch_meta(
                rt.compute().unwrap(),
                r,
                None,
                &MoeRouter512Stage2MetaParams {
                    x: x_addr,
                    logits_scratch: l,
                    out_ids: id,
                    out_wts: w,
                    shared_gate_w: g,
                    mlp_hc_post: p,
                    out_shared_hc_post: sh,
                    slot_table_layer: slots.device_addr(),
                    out_batch_meta: meta.device_addr(),
                    num_experts: E as i32,
                    hidden: H as i32,
                    top_k: 8,
                    norm_topk_prob: 1,
                    route_scale: 1.,
                    moe_top_p: 1.,
                    ..Default::default()
                },
                m as i32,
                Some(&gu),
            )
            .unwrap();
        verify(&mut rt, m);
        run(&mut rt, m as i32);
        verify(&mut rt, m);
    };
    check(2);
    check(3);
    check(4);
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn qwen4_shared_gu_preserves_small_terms_across_verify_rows() {
    use xedeek_core::quant::w4a16::quantize_pack_w4a16_g128;

    const H: usize = 2048;
    const I: usize = 16;
    let (ctx, cat, mut rt) = try_open_l0().expect("shared GU requires a live A770");
    // Adjacent groups would round -128 + 2^-19 to -128 before cancellation.
    let mut row = vec![0u16; H];
    row[0] = f16::from_f32(128.0).to_bits();
    row[256] = f16::from_f32(-128.0).to_bits();
    row[384] = f16::from_f32(2f32.powi(-19)).to_bits();
    let mut up = vec![0.0; H];
    up[..2].copy_from_slice(&[1.0, 7.0]);
    let mut gate = up.clone();
    gate[256..258].copy_from_slice(&[1.0, 7.0]);
    gate[384..386].copy_from_slice(&[1.0, 7.0]);
    let w = [gate.repeat(I), up.repeat(I)].concat();
    let (qw, sc) = quantize_pack_w4a16_g128(&w, 2 * I, H).unwrap();
    let qw = upload_slice(&ctx, &mut rt, &qw);
    let sc = upload_slice(&ctx, &mut rt, &sc);
    let x = upload_slice(&ctx, &mut rt, &row.repeat(4));
    let out = alloc_dev(&ctx, 4 * I * 2);
    let mut run = |m: usize| {
        W4a16Kernels::new(&cat)
            .fused_w4a16_gate_up_silu(
                rt.compute().unwrap(),
                x.device_addr(),
                qw.device_addr(),
                sc.device_addr(),
                out.device_addr(),
                m as i32,
                I as i32,
                H as i32,
            )
            .unwrap();
        let bytes = download_bytes(&ctx, &mut rt, &out, m * I * 2);
        assert_eq!(
            bytemuck::cast_slice::<u8, u16>(&bytes),
            [0x0800u16; I].repeat(m),
            "M={m}"
        );
    };
    run(1);
    run(2);
    run(3);
    run(4);
}
