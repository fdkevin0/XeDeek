//! Offline tests for unified `DC-Box` indexing, dual-channel selection, pre-I/O deduplication,
//! compacted sparse page tables, and `4096 B`-aligned `DirectBlockIo` NVMe cold-page roundtrips.

use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::sync::atomic::Ordering;

use rand::RngExt as _;
use rand::SeedableRng as _;
use rand_chacha::ChaCha8Rng;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_sys::{ApstKeepaliveConfig, NvmeApstKeepalive, DIRECT_BLOCK_ALIGN};

use super::*;
use crate::kv::KV_PAGE_TOKENS;

const TEST_MLA_LAYOUT: DcBoxLayout = DcBoxLayout {
    kv_lora_dim: 512,
    k_pe_dim: 64,
};

fn apply_rope_half_split(vec: &mut [f32], pos: usize, rot_dim: usize, theta: f32) {
    let half = rot_dim / 2;
    for i in 0..half {
        let (s, c) = ((pos as f32) / theta.powf((2 * i) as f32 / (rot_dim as f32))).sin_cos();
        let (x0, x1) = (vec[i], vec[i + half]);
        (vec[i], vec[i + half]) = (x0 * c - x1 * s, x1 * c + x0 * s);
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rand_f32s(rng: &mut ChaCha8Rng, n: usize, amp: f32) -> Vec<f32> {
    (0..n).map(|_| rng.random_range(-amp..amp)).collect()
}

fn verify_gqa_zero_ub_underestimation(
    seed: u64,
    n_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rot_dim: usize,
    num_pages: usize,
) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut index = DcBoxIndex::new_gqa(1, num_kv_heads, head_dim, num_pages).unwrap();
    let pages: Vec<Vec<Vec<f32>>> = (0..num_pages)
        .map(|p| {
            (0..num_kv_heads)
                .map(|kvh| {
                    let mut buf = rand_f32s(&mut rng, KV_PAGE_TOKENS * head_dim, 1.5);
                    for t in 0..KV_PAGE_TOKENS {
                        apply_rope_half_split(
                            &mut buf[t * head_dim..(t + 1) * head_dim],
                            p * KV_PAGE_TOKENS + t,
                            rot_dim,
                            1_000_000.0,
                        );
                    }
                    index.update_gqa_page(0, kvh, p, &buf).unwrap();
                    buf
                })
                .collect()
        })
        .collect();
    let mut q_rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A);
    let mut q_heads = rand_f32s(&mut q_rng, n_q_heads * head_dim, 1.2);
    for qh in 0..n_q_heads {
        apply_rope_half_split(
            &mut q_heads[qh * head_dim..(qh + 1) * head_dim],
            num_pages * KV_PAGE_TOKENS + 5,
            rot_dim,
            1_000_000.0,
        );
    }
    let scores = index.score_gqa_pages(0, &q_heads, num_pages).unwrap();
    let gqa_ratio = n_q_heads / num_kv_heads;
    for (p, heads) in pages.iter().enumerate() {
        let exact_max = (0..n_q_heads)
            .flat_map(|qh| {
                let (q, kp) = (
                    &q_heads[qh * head_dim..(qh + 1) * head_dim],
                    &heads[qh / gqa_ratio],
                );
                (0..KV_PAGE_TOKENS).map(move |t| dot_f32(q, &kp[t * head_dim..(t + 1) * head_dim]))
            })
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            scores[p].ub + 1e-4 >= exact_max,
            "GQA UB underestimated at page {p}"
        );
    }
}

fn verify_mla_zero_ub_underestimation_with(
    seed: u64,
    n_heads: usize,
    num_pages: usize,
    layout: DcBoxLayout,
) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut index = DcBoxIndex::new_mla(1, num_pages, layout).unwrap();
    let (cd, pd) = (layout.kv_lora_dim, layout.k_pe_dim);
    let pages: Vec<(Vec<f32>, Vec<f32>)> = (0..num_pages)
        .map(|p| {
            let c_buf = rand_f32s(&mut rng, KV_PAGE_TOKENS * cd, 1.0);
            let mut pe_buf = rand_f32s(&mut rng, KV_PAGE_TOKENS * pd, 1.0);
            for t in 0..KV_PAGE_TOKENS {
                apply_rope_half_split(
                    &mut pe_buf[t * pd..(t + 1) * pd],
                    p * KV_PAGE_TOKENS + t,
                    pd,
                    10_000.0,
                );
            }
            index.update_mla_page(0, p, &c_buf, &pe_buf).unwrap();
            (c_buf, pe_buf)
        })
        .collect();
    let q_nope = rand_f32s(&mut rng, n_heads * cd, 0.8);
    let mut q_pe = rand_f32s(&mut rng, n_heads * pd, 0.8);
    for h in 0..n_heads {
        apply_rope_half_split(
            &mut q_pe[h * pd..(h + 1) * pd],
            num_pages * KV_PAGE_TOKENS + 3,
            pd,
            10_000.0,
        );
    }
    let scores = index.score_mla_pages(0, &q_nope, &q_pe, num_pages).unwrap();
    for (p, (c_buf, pe_buf)) in pages.iter().enumerate() {
        let exact_max = (0..n_heads)
            .flat_map(|h| {
                let (qn, qp) = (&q_nope[h * cd..(h + 1) * cd], &q_pe[h * pd..(h + 1) * pd]);
                (0..KV_PAGE_TOKENS).map(move |t| {
                    dot_f32(qn, &c_buf[t * cd..(t + 1) * cd])
                        + dot_f32(qp, &pe_buf[t * pd..(t + 1) * pd])
                })
            })
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            scores[p].ub + 1e-4 >= exact_max,
            "MLA UB underestimated at page {p}"
        );
    }
}

fn verify_mla_zero_ub_underestimation(seed: u64, n_heads: usize, num_pages: usize) {
    verify_mla_zero_ub_underestimation_with(seed, n_heads, num_pages, TEST_MLA_LAYOUT);
}

fn assert_pruned_and_recalled(scores: &[DcBoxScores], num_pages: usize, needle_pages: &[usize]) {
    let cfg = DcBoxConfig {
        min_context_tokens: 4096,
        sink_pages: 1,
        local_window_pages: 2,
        top_k_ub: 4,
        top_k_mid: 4,
    };
    assert!(cfg.is_active(num_pages * KV_PAGE_TOKENS));
    let selected = select_pages_dual_channel(scores, num_pages, &cfg);
    assert!(DcBoxSelectionStats::new(num_pages, selected.len()).pruning_ratio() >= 0.90);
    assert!(
        selected.contains(&0)
            && selected.contains(&(num_pages - 2))
            && selected.contains(&(num_pages - 1))
    );
    for &np in needle_pages {
        assert!(selected.contains(&np), "missed needle page {np}");
    }
}

fn verify_gqa_pruning_and_needle_recall(head_dim: usize, needle_pages: &[usize]) {
    let (num_pages, num_kv_heads, n_q_heads) = (128usize, 2usize, 4usize);
    let mut rng = ChaCha8Rng::seed_from_u64(0x1650_0001 + head_dim as u64);
    let mut index = DcBoxIndex::new_gqa(1, num_kv_heads, head_dim, num_pages).unwrap();
    let q_heads: Vec<f32> = (0..n_q_heads * head_dim)
        .map(|i| if i % 2 == 0 { 0.75 } else { -0.75 })
        .collect();
    for p in 0..num_pages {
        for kvh in 0..num_kv_heads {
            let mut keys = rand_f32s(&mut rng, KV_PAGE_TOKENS * head_dim, 0.15);
            if needle_pages.contains(&p) && kvh == 0 {
                for d in 0..head_dim {
                    keys[19 * head_dim + d] = q_heads[d] * 3.0;
                }
            }
            index.update_gqa_page(0, kvh, p, &keys).unwrap();
        }
    }
    assert_pruned_and_recalled(
        &index.score_gqa_pages(0, &q_heads, num_pages).unwrap(),
        num_pages,
        needle_pages,
    );
}

fn verify_mla_pruning_and_needle_recall(needle_pages: &[usize]) {
    let (num_pages, n_heads, cd, pd) = (
        128usize,
        4usize,
        TEST_MLA_LAYOUT.kv_lora_dim,
        TEST_MLA_LAYOUT.k_pe_dim,
    );
    let mut rng = ChaCha8Rng::seed_from_u64(0x1650_00AA);
    let mut index = DcBoxIndex::new_mla(1, num_pages, TEST_MLA_LAYOUT).unwrap();
    let q_nope: Vec<f32> = (0..n_heads * cd)
        .map(|i| if i % 3 == 0 { 0.6 } else { -0.4 })
        .collect();
    let q_pe: Vec<f32> = (0..n_heads * pd)
        .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
        .collect();
    for p in 0..num_pages {
        let mut c_buf = rand_f32s(&mut rng, KV_PAGE_TOKENS * cd, 0.1);
        let mut pe_buf = rand_f32s(&mut rng, KV_PAGE_TOKENS * pd, 0.1);
        if needle_pages.contains(&p) {
            for d in 0..cd {
                c_buf[33 * cd + d] = q_nope[d] * 2.5;
            }
            for d in 0..pd {
                pe_buf[33 * pd + d] = q_pe[d] * 2.5;
            }
        }
        index.update_mla_page(0, p, &c_buf, &pe_buf).unwrap();
    }
    assert_pruned_and_recalled(
        &index.score_mla_pages(0, &q_nope, &q_pe, num_pages).unwrap(),
        num_pages,
        needle_pages,
    );
}

fn deterministic_bytes(len: usize, seed: u64) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let v = seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            ((v >> 24) ^ (v >> 56) ^ (i as u64)) as u8
        })
        .collect()
}

fn verify_gqa_archive_roundtrip(kv_quant: KvQuantMode, head_dim: usize) {
    let geom = DcBoxPageGeometry::Gqa {
        kv_quant,
        num_kv_heads: 2,
        head_dim,
    };
    let tmp = tempfile::tempdir().unwrap();
    let mut archive = DcBoxColdArchive::new_temp(tmp.path(), geom, 64).unwrap();
    assert_eq!(archive.disk_block_bytes() % DIRECT_BLOCK_ALIGN, 0);
    let [b0, b1, b2, b3] = geom.gqa_plane_bytes().unwrap();

    let (k0, k1) = (ColdBlockKey::new(0, 0, 5), ColdBlockKey::new(1, 0, 2));
    let p0 = [
        deterministic_bytes(b0, 11),
        deterministic_bytes(b1, 12),
        deterministic_bytes(b2, 13),
        deterministic_bytes(b3, 14),
    ];
    let p1 = [
        deterministic_bytes(b0, 21),
        deterministic_bytes(b1, 22),
        deterministic_bytes(b2, 23),
        deterministic_bytes(b3, 24),
    ];
    archive
        .write_gqa_page(k0, [&p0[0], &p0[1], &p0[2], &p0[3]])
        .unwrap();
    archive
        .write_gqa_page(k1, [&p1[0], &p1[1], &p1[2], &p1[3]])
        .unwrap();
    let on_disk_len = std::fs::metadata(archive.block_path(k0)).unwrap().len() as usize;
    assert_eq!(
        (on_disk_len, on_disk_len % DIRECT_BLOCK_ALIGN),
        (archive.disk_block_bytes(), 0)
    );

    let plan = PreIoReadPlan::build(
        &[
            archive.make_request(0, k1),
            archive.make_request(1, k0),
            archive.make_request(2, k1),
        ],
        |_| false,
    );
    assert_eq!(
        (
            plan.io_blocks.len(),
            plan.dedup_saved,
            plan.io_blocks[0].key,
            plan.io_blocks[1].key
        ),
        (2, 1, k0, k1)
    );
    let fetched = archive.fetch_plan(&plan).unwrap();
    assert_eq!(
        archive.unpack_gqa_planes(&fetched[0]).unwrap(),
        [&p0[0][..], &p0[1][..], &p0[2][..], &p0[3][..]]
    );
    assert_eq!(
        archive.unpack_gqa_planes(&fetched[1]).unwrap(),
        [&p1[0][..], &p1[1][..], &p1[2][..], &p1[3][..]]
    );
}

fn verify_mla_archive_roundtrip_and_corruption() {
    let tmp = tempfile::tempdir().unwrap();
    let geom = DcBoxPageGeometry::MlaAbsorbed(TEST_MLA_LAYOUT);
    let mut archive = DcBoxColdArchive::new_temp(tmp.path(), geom, 64).unwrap();
    assert_eq!(archive.disk_block_bytes() % DIRECT_BLOCK_ALIGN, 0);
    let [c_b, sc_b, pe_b] = TEST_MLA_LAYOUT.mla_plane_bytes();
    let key = ColdBlockKey::new(2, 0, 9);
    let (c_kv, c_sc, k_pe) = (
        deterministic_bytes(c_b, 101),
        deterministic_bytes(sc_b, 102),
        deterministic_bytes(pe_b, 103),
    );
    archive.write_mla_page(key, [&c_kv, &c_sc, &k_pe]).unwrap();
    let on_disk_len = std::fs::metadata(archive.block_path(key)).unwrap().len() as usize;
    assert_eq!(
        (on_disk_len, on_disk_len % DIRECT_BLOCK_ALIGN),
        (archive.disk_block_bytes(), 0)
    );

    let plan = PreIoReadPlan::build(&[archive.make_request(0, key)], |_| false);
    let fetched = archive.fetch_plan(&plan).unwrap();
    assert_eq!(
        archive.unpack_mla_planes(&fetched[0]).unwrap(),
        [&c_kv[..], &c_sc[..], &k_pe[..]]
    );

    // Flip one payload byte on disk to verify FNV-1a corruption detection.
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(archive.block_path(key))
        .unwrap();
    file.seek(SeekFrom::Start(DC_BOX_COLD_HEADER_BYTES as u64))
        .unwrap();
    let mut byte = [0u8; 1];
    file.read_exact(&mut byte).unwrap();
    byte[0] ^= 0xFF;
    file.seek(SeekFrom::Start(DC_BOX_COLD_HEADER_BYTES as u64))
        .unwrap();
    file.write_all(&byte).unwrap();
    drop(file);
    assert!(matches!(
        archive.fetch_plan(&plan),
        Err(KvError::NvmeCorruptBlob(_))
    ));
}

#[test]
fn dc_box_post_rope_zero_ub_underestimation_gqa_and_mla() {
    verify_gqa_zero_ub_underestimation(0xD128, 4, 2, 128, 128, 16);
    verify_gqa_zero_ub_underestimation(0xD256, 4, 2, 256, 64, 16);
    verify_mla_zero_ub_underestimation(0xD512, 4, 16);
}

#[test]
fn dc_box_achieves_90pct_cold_pruning_with_full_needle_recall() {
    verify_gqa_pruning_and_needle_recall(128, &[17, 73]);
    verify_gqa_pruning_and_needle_recall(256, &[29, 91]);
    verify_mla_pruning_and_needle_recall(&[23, 88]);
}

#[test]
fn pre_io_read_plan_deduplicates_filters_vram_and_coalesces_offsets() {
    let blk = 4096u64 * 4;
    let (k_vram, k_c2, k_c3, k_c9) = (
        ColdBlockKey::new(0, 0, 1),
        ColdBlockKey::new(0, 0, 2),
        ColdBlockKey::new(0, 0, 3),
        ColdBlockKey::new(0, 0, 9),
    );
    let resident: HashSet<ColdBlockKey> = [k_vram].into_iter().collect();
    let req = |r, k, p| ColdBlockRequest {
        requester_id: r,
        key: k,
        file_offset: p * blk,
    };
    let plan = PreIoReadPlan::build(
        &[
            req(0, k_c9, 9),
            req(0, k_vram, 1),
            req(1, k_c3, 3),
            req(1, k_c9, 9),
            req(2, k_c2, 2),
            req(2, k_c3, 3),
        ],
        |k| resident.contains(&k),
    );
    assert_eq!((plan.vram_hits, plan.dedup_saved), (1, 2));
    assert_eq!(
        plan.io_blocks,
        vec![
            PlannedIoBlock {
                key: k_c2,
                file_offset: 2 * blk
            },
            PlannedIoBlock {
                key: k_c3,
                file_offset: 3 * blk
            },
            PlannedIoBlock {
                key: k_c9,
                file_offset: 9 * blk
            }
        ]
    );
    assert_eq!(
        plan.contiguous_extents(blk),
        vec![(2 * blk, 2), (9 * blk, 1)]
    );

    let payloads = ["p2", "p3", "p9"];
    assert_eq!(
        plan.resolve_for_requester(0, &payloads),
        vec![(k_c9, Some(&"p9")), (k_vram, None)]
    );
    assert_eq!(
        plan.resolve_for_requester(1, &payloads),
        vec![(k_c3, Some(&"p3")), (k_c9, Some(&"p9"))]
    );
    assert_eq!(
        plan.resolve_for_requester(2, &payloads),
        vec![(k_c2, Some(&"p2")), (k_c3, Some(&"p3"))]
    );
}

#[test]
fn direct_block_io_cold_archive_roundtrip_all_modes_and_mla() {
    verify_gqa_archive_roundtrip(KvQuantMode::Q8_0, 128);
    verify_gqa_archive_roundtrip(KvQuantMode::Q4_0, 128);
    verify_gqa_archive_roundtrip(KvQuantMode::K8V4, 128);
    verify_gqa_archive_roundtrip(KvQuantMode::Q8_0, 256);
    verify_gqa_archive_roundtrip(KvQuantMode::Q4_0, 256);
    verify_gqa_archive_roundtrip(KvQuantMode::K8V4, 256);
    verify_mla_archive_roundtrip_and_corruption();
}

#[test]
fn compact_sparse_page_table_maps_decode_and_cross_page_verify_exact() {
    let full_pt: Vec<i32> = (0..20).map(|i| 100 + i).collect();
    let decode = compact_sparse_page_table(&full_pt, &[0, 5, 11, 15], 15 * 64 + 17, 1).unwrap();
    assert_eq!(
        (
            decode.logical_pages,
            decode.physical_page_table,
            decode.sparse_pos_start
        ),
        (vec![0, 5, 11, 15], vec![100, 105, 111, 115], 3 * 64 + 17)
    );

    // Cross-page verify spanning pages 15 and 16 preserves both tail pages contiguously.
    let verify = compact_sparse_page_table(&full_pt, &[0, 7, 15], 15 * 64 + 62, 4).unwrap();
    assert_eq!(
        (
            verify.logical_pages,
            verify.physical_page_table,
            verify.sparse_pos_start
        ),
        (vec![0, 7, 15, 16], vec![100, 107, 115, 116], 2 * 64 + 62)
    );
}

fn simulate_staggered_schedule(
    num_layers: usize,
    interval: usize,
    steps: u64,
) -> (StaggeredL4WorkingSet, Vec<Vec<u64>>) {
    let mut ws = StaggeredL4WorkingSet::new(
        num_layers,
        L4WorkingSetConfig {
            refresh_interval: interval,
            ..Default::default()
        },
    )
    .unwrap();
    let mut refreshed_at = vec![Vec::new(); num_layers];
    for step in 0..steps {
        for (layer, hits) in refreshed_at.iter_mut().enumerate() {
            if ws.should_refresh(layer, step) {
                let (prev_bank, prev_pages) =
                    (ws.active_bank_id(layer), ws.active_pages(layer).to_vec());
                let new_pages = vec![layer + 10, (step as usize) + 100];
                let staged = ws.begin_stage_refresh(layer, new_pages.clone()).unwrap();
                assert_eq!(
                    (staged, ws.active_bank_id(layer), ws.active_pages(layer)),
                    (prev_bank.other(), prev_bank, prev_pages.as_slice())
                );
                assert_eq!(ws.commit_staging_swap(layer, step).unwrap(), staged);
                assert_eq!(ws.active_pages(layer), new_pages.as_slice());
                hits.push(step);
            } else {
                ws.record_reuse(layer);
            }
        }
    }
    (ws, refreshed_at)
}

#[test]
fn staggered_l4_working_set_staggers_layers_reuses_active_bank_and_swaps_double_buffers() {
    assert!(StaggeredL4WorkingSet::new(
        4,
        L4WorkingSetConfig {
            refresh_interval: 8,
            ..Default::default()
        }
    )
    .is_err());
    assert!(StaggeredL4WorkingSet::new(
        4,
        L4WorkingSetConfig {
            refresh_interval: 64,
            ..Default::default()
        }
    )
    .is_err());

    let (mut ws, refreshed_at) = simulate_staggered_schedule(4, 16, 32);
    assert_eq!(
        refreshed_at,
        vec![vec![0, 16], vec![15, 31], vec![14, 30], vec![13, 29]]
    );

    let (s0, s1) = (ws.layer_stats(0), ws.layer_stats(1));
    assert_eq!(
        (
            s0.refresh_count,
            s0.reuse_count,
            s0.active_bank,
            s0.last_refresh_step,
            s0.staging_pending
        ),
        (2, 30, BankId::BankA, Some(16), false)
    );
    assert_eq!(
        (s1.refresh_count, s1.reuse_count, s1.last_refresh_step),
        (2, 30, Some(31))
    );

    ws.set_frozen(true);
    assert!(!ws.should_refresh(0, 32) && ws.begin_stage_refresh(0, vec![5, 6]).is_err());
    ws.set_frozen(false);
    assert!(ws.should_refresh(0, 32));
}

#[test]
fn expand_and_coalesce_spans_handles_sub_box_page_boundaries_dedup_and_filtering() {
    let cfg = L4WorkingSetConfig::default();
    let total_tokens = 2048; // 32 pages: L0 sink = [0], L1_hot = [24..32]
    assert_eq!(
        (cfg.sink_pages(), cfg.local_window_start_page(total_tokens)),
        (1, 24)
    );

    let spans = [
        TokenSpan::token(10),
        TokenSpan::sub_box(7),
        TokenSpan::sub_box(12),
        TokenSpan::sub_box(12),
        TokenSpan::page(9),
        TokenSpan::token(1540),
    ];
    let resident: HashSet<usize> = [9usize].into_iter().collect();
    let plan = expand_and_coalesce_spans(&spans, total_tokens, &cfg, |p| resident.contains(&p));

    assert!([6, 7, 8, 11, 12, 13]
        .iter()
        .all(|s| plan.expanded_sub_boxes.contains(s)));
    assert_eq!(
        (
            plan.cold_pages.as_slice(),
            plan.skipped_hot_pages,
            plan.skipped_resident_pages
        ),
        ([1, 2, 3, 8, 10].as_slice(), 2, 1)
    );
    assert_eq!(
        plan.page_runs,
        vec![
            CoalescedPageRun {
                start_page: 1,
                page_count: 3
            },
            CoalescedPageRun {
                start_page: 8,
                page_count: 1
            },
            CoalescedPageRun {
                start_page: 10,
                page_count: 1
            }
        ]
    );

    let pre_io = plan.to_pre_io_plan(0, 0, 7, |k| u64::from(k.page_id) * 4096);
    assert_eq!(
        pre_io.contiguous_extents(4096),
        vec![(4096, 3), (8 * 4096, 1), (10 * 4096, 1)]
    );
}

#[test]
fn dc_box_mla_layout_supports_dynamic_model_dims_and_enforces_32_alignment() {
    let custom = DcBoxLayout::new(256, 32).unwrap();
    assert_eq!(custom.kv_scale_groups(), 8);
    assert_eq!(custom.total_dim(), 288);
    assert_eq!(
        custom.mla_plane_bytes(),
        [
            KV_PAGE_TOKENS * 256,
            KV_PAGE_TOKENS * 8 * 2,
            KV_PAGE_TOKENS * 32 * 2
        ]
    );
    verify_mla_zero_ub_underestimation_with(0x1650_0256, 4, 8, custom);

    assert!(DcBoxLayout::new(0, 64).is_err());
    assert!(DcBoxLayout::new(500, 64).is_err());
    assert!(DcBoxLayout::new(512, 48).is_err());

    let mut cfg = xedeek_core::ModelConfig::default();
    cfg.mixer.kv_lora_rank = 384;
    cfg.mixer.qk_rope_head_dim = 96;
    assert_eq!(
        DcBoxLayout::from_model_config(&cfg).unwrap(),
        DcBoxLayout {
            kv_lora_dim: 384,
            k_pe_dim: 96,
        }
    );
}

#[test]
fn dc_box_archive_apst_keepalive_wires_activity_tracker_deterministically() {
    let tmp = tempfile::tempdir().unwrap();
    let mut archive = DcBoxColdArchive::new_temp(
        tmp.path(),
        DcBoxPageGeometry::MlaAbsorbed(TEST_MLA_LAYOUT),
        16,
    )
    .unwrap();
    assert!(
        !archive
            .enable_apst_keepalive(ApstKeepaliveConfig::default())
            .unwrap()
            && archive.apst_ping_count() == 0
    );

    let key = ColdBlockKey::new(0, 0, 2);
    archive
        .write_pages(&[(key, vec![0x5Au8; archive.payload_bytes()].as_slice())])
        .unwrap();
    let tracker = archive.io_activity_tracker();
    let last_io = tracker.load(Ordering::Relaxed);
    assert!(last_io > 0);

    let mut last_ping = 0u64;
    assert!(!NvmeApstKeepalive::tick_if_due_at(
        last_io + 100,
        tracker,
        &mut last_ping,
        500
    ));
    assert!(NvmeApstKeepalive::tick_if_due_at(
        last_io + 500,
        tracker,
        &mut last_ping,
        500
    ));
    assert!(!NvmeApstKeepalive::tick_if_due_at(
        last_io + 750,
        tracker,
        &mut last_ping,
        500
    ));
    assert!(NvmeApstKeepalive::tick_if_due_at(
        last_io + 1000,
        tracker,
        &mut last_ping,
        500
    ));

    assert!(archive
        .enable_apst_keepalive(ApstKeepaliveConfig {
            enabled: true,
            interval_ms: 500
        })
        .unwrap());
    assert!(
        std::fs::metadata(archive.root_dir().join(".xedeek_apst_probe"))
            .unwrap()
            .len()
            >= DIRECT_BLOCK_ALIGN as u64
    );
    let root = archive.root_dir().to_path_buf();
    drop(archive);
    assert!(!root.exists());
}
