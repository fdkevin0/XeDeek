//! Offline tests for unified `DC-Box` indexing, dual-channel selection, pre-I/O deduplication,
//! compacted sparse page tables, and `4096 B`-aligned `DirectBlockIo` NVMe cold-page roundtrips.

use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::sync::atomic::Ordering;

use rand::Rng as _;
use rand::SeedableRng as _;
use rand_chacha::ChaCha8Rng;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_cpu_moe::dc_box::{DC_BOX_MLA_KV_LORA_DIM, DC_BOX_MLA_K_PE_DIM};
use xedeek_cpu_moe::{ApstKeepaliveConfig, NvmeApstKeepalive, DIRECT_BLOCK_ALIGN};

use super::*;
use crate::kv::KV_PAGE_TOKENS;

fn apply_rope_half_split(vec: &mut [f32], pos: usize, rot_dim: usize, theta: f32) {
    let half = rot_dim / 2;
    for i in 0..half {
        let freq = 1.0f32 / theta.powf((2 * i) as f32 / (rot_dim as f32));
        let angle = (pos as f32) * freq;
        let (s, c) = angle.sin_cos();
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn gen_rotated_gqa_pages(
    seed: u64,
    num_kv_heads: usize,
    head_dim: usize,
    rot_dim: usize,
    num_pages: usize,
) -> Vec<Vec<Vec<f32>>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut pages = Vec::with_capacity(num_pages);
    for p in 0..num_pages {
        let mut heads = Vec::with_capacity(num_kv_heads);
        for _ in 0..num_kv_heads {
            let mut buf = vec![0.0f32; KV_PAGE_TOKENS * head_dim];
            for t in 0..KV_PAGE_TOKENS {
                let row = &mut buf[t * head_dim..(t + 1) * head_dim];
                for v in row.iter_mut() {
                    *v = rng.random_range(-1.5f32..1.5f32);
                }
                apply_rope_half_split(row, p * KV_PAGE_TOKENS + t, rot_dim, 1_000_000.0);
            }
            heads.push(buf);
        }
        pages.push(heads);
    }
    pages
}

fn verify_gqa_zero_ub_underestimation(
    seed: u64,
    n_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rot_dim: usize,
    num_pages: usize,
) {
    let pages = gen_rotated_gqa_pages(seed, num_kv_heads, head_dim, rot_dim, num_pages);
    let mut index = DcBoxIndex::new_gqa(1, num_kv_heads, head_dim, num_pages).unwrap();
    for (p, heads) in pages.iter().enumerate() {
        for (kvh, keys) in heads.iter().enumerate() {
            index.update_gqa_page(0, kvh, p, keys).unwrap();
        }
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A);
    let mut q_heads = vec![0.0f32; n_q_heads * head_dim];
    for qh in 0..n_q_heads {
        let row = &mut q_heads[qh * head_dim..(qh + 1) * head_dim];
        for v in row.iter_mut() {
            *v = rng.random_range(-1.2f32..1.2f32);
        }
        apply_rope_half_split(row, num_pages * KV_PAGE_TOKENS + 5, rot_dim, 1_000_000.0);
    }
    let scores = index.score_gqa_pages(0, &q_heads, num_pages).unwrap();
    let gqa_ratio = n_q_heads / num_kv_heads;
    let mut violations = 0usize;
    for (p, heads) in pages.iter().enumerate() {
        let mut exact_max = f32::NEG_INFINITY;
        for qh in 0..n_q_heads {
            let kvh = qh / gqa_ratio;
            let q = &q_heads[qh * head_dim..(qh + 1) * head_dim];
            let k_page = &heads[kvh];
            for t in 0..KV_PAGE_TOKENS {
                let d = dot_f32(q, &k_page[t * head_dim..(t + 1) * head_dim]);
                if d > exact_max {
                    exact_max = d;
                }
            }
        }
        if scores[p].ub + 1e-4 < exact_max {
            violations += 1;
        }
    }
    assert_eq!(violations, 0, "GQA UB underestimated true dot product");
}

fn verify_mla_zero_ub_underestimation(seed: u64, n_heads: usize, num_pages: usize) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut index = DcBoxIndex::new_mla(1, num_pages).unwrap();
    let mut all_c = Vec::with_capacity(num_pages);
    let mut all_pe = Vec::with_capacity(num_pages);
    for p in 0..num_pages {
        let mut c_buf = vec![0.0f32; KV_PAGE_TOKENS * DC_BOX_MLA_KV_LORA_DIM];
        let mut pe_buf = vec![0.0f32; KV_PAGE_TOKENS * DC_BOX_MLA_K_PE_DIM];
        for v in &mut c_buf {
            *v = rng.random_range(-1.0f32..1.0f32);
        }
        for t in 0..KV_PAGE_TOKENS {
            let pe_row = &mut pe_buf[t * DC_BOX_MLA_K_PE_DIM..(t + 1) * DC_BOX_MLA_K_PE_DIM];
            for v in pe_row.iter_mut() {
                *v = rng.random_range(-1.0f32..1.0f32);
            }
            apply_rope_half_split(
                pe_row,
                p * KV_PAGE_TOKENS + t,
                DC_BOX_MLA_K_PE_DIM,
                10_000.0,
            );
        }
        index.update_mla_page(0, p, &c_buf, &pe_buf).unwrap();
        all_c.push(c_buf);
        all_pe.push(pe_buf);
    }
    let mut q_nope = vec![0.0f32; n_heads * DC_BOX_MLA_KV_LORA_DIM];
    let mut q_pe = vec![0.0f32; n_heads * DC_BOX_MLA_K_PE_DIM];
    for v in &mut q_nope {
        *v = rng.random_range(-0.8f32..0.8f32);
    }
    for h in 0..n_heads {
        let row = &mut q_pe[h * DC_BOX_MLA_K_PE_DIM..(h + 1) * DC_BOX_MLA_K_PE_DIM];
        for v in row.iter_mut() {
            *v = rng.random_range(-0.8f32..0.8f32);
        }
        apply_rope_half_split(
            row,
            num_pages * KV_PAGE_TOKENS + 3,
            DC_BOX_MLA_K_PE_DIM,
            10_000.0,
        );
    }
    let scores = index.score_mla_pages(0, &q_nope, &q_pe, num_pages).unwrap();
    let mut violations = 0usize;
    for p in 0..num_pages {
        let mut exact_max = f32::NEG_INFINITY;
        for h in 0..n_heads {
            let qn = &q_nope[h * DC_BOX_MLA_KV_LORA_DIM..(h + 1) * DC_BOX_MLA_KV_LORA_DIM];
            let qp = &q_pe[h * DC_BOX_MLA_K_PE_DIM..(h + 1) * DC_BOX_MLA_K_PE_DIM];
            for t in 0..KV_PAGE_TOKENS {
                let c_row = &all_c[p][t * DC_BOX_MLA_KV_LORA_DIM..(t + 1) * DC_BOX_MLA_KV_LORA_DIM];
                let pe_row = &all_pe[p][t * DC_BOX_MLA_K_PE_DIM..(t + 1) * DC_BOX_MLA_K_PE_DIM];
                let d = dot_f32(qn, c_row) + dot_f32(qp, pe_row);
                if d > exact_max {
                    exact_max = d;
                }
            }
        }
        if scores[p].ub + 1e-4 < exact_max {
            violations += 1;
        }
    }
    assert_eq!(violations, 0, "MLA UB underestimated true dot product");
}

fn verify_gqa_pruning_and_needle_recall(head_dim: usize, needle_pages: &[usize]) {
    let num_pages = 128usize;
    let num_kv_heads = 2usize;
    let n_q_heads = 4usize;
    let mut rng = ChaCha8Rng::seed_from_u64(0x1650_0001 + head_dim as u64);
    let mut index = DcBoxIndex::new_gqa(1, num_kv_heads, head_dim, num_pages).unwrap();

    let mut q_heads = vec![0.0f32; n_q_heads * head_dim];
    for (i, v) in q_heads.iter_mut().enumerate() {
        *v = if (i % 2) == 0 { 0.75 } else { -0.75 };
    }
    for p in 0..num_pages {
        let is_needle = needle_pages.contains(&p);
        for kvh in 0..num_kv_heads {
            let mut keys = vec![0.0f32; KV_PAGE_TOKENS * head_dim];
            for v in &mut keys {
                *v = rng.random_range(-0.15f32..0.15f32);
            }
            if is_needle && kvh == 0 {
                let slot = 19usize;
                for d in 0..head_dim {
                    keys[slot * head_dim + d] = q_heads[d] * 3.0;
                }
            }
            index.update_gqa_page(0, kvh, p, &keys).unwrap();
        }
    }
    let cfg = DcBoxConfig {
        min_context_tokens: 4096,
        sink_pages: 1,
        local_window_pages: 2,
        top_k_ub: 4,
        top_k_mid: 4,
    };
    assert!(cfg.is_active(num_pages * KV_PAGE_TOKENS));
    let scores = index.score_gqa_pages(0, &q_heads, num_pages).unwrap();
    let selected = select_pages_dual_channel(&scores, num_pages, &cfg);
    let stats = DcBoxSelectionStats::new(num_pages, selected.len());
    assert!(
        stats.pruning_ratio() >= 0.90,
        "expected >= 90% pruning, got {:.2}%",
        stats.pruning_ratio() * 100.0
    );
    assert!(selected.contains(&0));
    assert!(selected.contains(&(num_pages - 2)));
    assert!(selected.contains(&(num_pages - 1)));
    for &np in needle_pages {
        assert!(selected.contains(&np), "missed needle page {np}");
    }
}

fn verify_mla_pruning_and_needle_recall(needle_pages: &[usize]) {
    let num_pages = 128usize;
    let n_heads = 4usize;
    let mut rng = ChaCha8Rng::seed_from_u64(0x1650_00AA);
    let mut index = DcBoxIndex::new_mla(1, num_pages).unwrap();
    let q_nope: Vec<f32> = (0..n_heads * DC_BOX_MLA_KV_LORA_DIM)
        .map(|i| if (i % 3) == 0 { 0.6 } else { -0.4 })
        .collect();
    let q_pe: Vec<f32> = (0..n_heads * DC_BOX_MLA_K_PE_DIM)
        .map(|i| if (i % 2) == 0 { 0.5 } else { -0.5 })
        .collect();
    for p in 0..num_pages {
        let mut c_buf: Vec<f32> = (0..KV_PAGE_TOKENS * DC_BOX_MLA_KV_LORA_DIM)
            .map(|_| rng.random_range(-0.1f32..0.1f32))
            .collect();
        let mut pe_buf: Vec<f32> = (0..KV_PAGE_TOKENS * DC_BOX_MLA_K_PE_DIM)
            .map(|_| rng.random_range(-0.1f32..0.1f32))
            .collect();
        if needle_pages.contains(&p) {
            let slot = 33usize;
            for d in 0..DC_BOX_MLA_KV_LORA_DIM {
                c_buf[slot * DC_BOX_MLA_KV_LORA_DIM + d] = q_nope[d] * 2.5;
            }
            for d in 0..DC_BOX_MLA_K_PE_DIM {
                pe_buf[slot * DC_BOX_MLA_K_PE_DIM + d] = q_pe[d] * 2.5;
            }
        }
        index.update_mla_page(0, p, &c_buf, &pe_buf).unwrap();
    }
    let cfg = DcBoxConfig {
        min_context_tokens: 4096,
        sink_pages: 1,
        local_window_pages: 2,
        top_k_ub: 4,
        top_k_mid: 4,
    };
    let scores = index.score_mla_pages(0, &q_nope, &q_pe, num_pages).unwrap();
    let selected = select_pages_dual_channel(&scores, num_pages, &cfg);
    let stats = DcBoxSelectionStats::new(num_pages, selected.len());
    assert!(
        stats.pruning_ratio() >= 0.90,
        "expected >= 90% MLA pruning, got {:.2}%",
        stats.pruning_ratio() * 100.0
    );
    for &np in needle_pages {
        assert!(selected.contains(&np), "missed MLA needle page {np}");
    }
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

    let k0 = ColdBlockKey::new(0, 0, 5);
    let k1 = ColdBlockKey::new(1, 0, 2);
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
    assert_eq!(on_disk_len, archive.disk_block_bytes());
    assert_eq!(on_disk_len % DIRECT_BLOCK_ALIGN, 0);

    let reqs = vec![
        archive.make_request(0, k1),
        archive.make_request(1, k0),
        archive.make_request(2, k1),
    ];
    let plan = PreIoReadPlan::build(&reqs, |_| false);
    assert_eq!(plan.io_blocks.len(), 2);
    assert_eq!(plan.dedup_saved, 1);
    assert_eq!(plan.io_blocks[0].key, k0);
    assert_eq!(plan.io_blocks[1].key, k1);

    let fetched = archive.fetch_plan(&plan).unwrap();
    let rec0 = archive.unpack_gqa_planes(&fetched[0]).unwrap();
    let rec1 = archive.unpack_gqa_planes(&fetched[1]).unwrap();
    assert_eq!(rec0, [&p0[0][..], &p0[1][..], &p0[2][..], &p0[3][..]]);
    assert_eq!(rec1, [&p1[0][..], &p1[1][..], &p1[2][..], &p1[3][..]]);
}

fn verify_mla_archive_roundtrip_and_corruption() {
    let tmp = tempfile::tempdir().unwrap();
    let mut archive =
        DcBoxColdArchive::new_temp(tmp.path(), DcBoxPageGeometry::MlaAbsorbed, 64).unwrap();
    assert_eq!(archive.disk_block_bytes() % DIRECT_BLOCK_ALIGN, 0);
    let [c_b, sc_b, pe_b] = DcBoxPageGeometry::mla_plane_bytes();
    let key = ColdBlockKey::new(2, 0, 9);
    let c_kv = deterministic_bytes(c_b, 101);
    let c_sc = deterministic_bytes(sc_b, 102);
    let k_pe = deterministic_bytes(pe_b, 103);
    archive.write_mla_page(key, [&c_kv, &c_sc, &k_pe]).unwrap();
    let on_disk_len = std::fs::metadata(archive.block_path(key)).unwrap().len() as usize;
    assert_eq!(on_disk_len, archive.disk_block_bytes());
    assert_eq!(on_disk_len % DIRECT_BLOCK_ALIGN, 0);

    let plan = PreIoReadPlan::build(&[archive.make_request(0, key)], |_| false);
    let fetched = archive.fetch_plan(&plan).unwrap();
    let planes = archive.unpack_mla_planes(&fetched[0]).unwrap();
    assert_eq!(planes, [&c_kv[..], &c_sc[..], &k_pe[..]]);

    // Flip one payload byte on disk to verify FNV-1a corruption detection.
    let path = archive.block_path(key);
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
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
    let k_vram = ColdBlockKey::new(0, 0, 1);
    let k_c2 = ColdBlockKey::new(0, 0, 2);
    let k_c3 = ColdBlockKey::new(0, 0, 3);
    let k_c9 = ColdBlockKey::new(0, 0, 9);
    let resident: HashSet<ColdBlockKey> = [k_vram].into_iter().collect();

    let reqs = vec![
        ColdBlockRequest {
            requester_id: 0,
            key: k_c9,
            file_offset: 9 * blk,
        },
        ColdBlockRequest {
            requester_id: 0,
            key: k_vram,
            file_offset: blk,
        },
        ColdBlockRequest {
            requester_id: 1,
            key: k_c3,
            file_offset: 3 * blk,
        },
        ColdBlockRequest {
            requester_id: 1,
            key: k_c9,
            file_offset: 9 * blk,
        },
        ColdBlockRequest {
            requester_id: 2,
            key: k_c2,
            file_offset: 2 * blk,
        },
        ColdBlockRequest {
            requester_id: 2,
            key: k_c3,
            file_offset: 3 * blk,
        },
    ];
    let plan = PreIoReadPlan::build(&reqs, |k| resident.contains(&k));
    assert_eq!(plan.vram_hits, 1);
    assert_eq!(plan.dedup_saved, 2);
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
            },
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
    assert_eq!(decode.logical_pages, vec![0, 5, 11, 15]);
    assert_eq!(decode.physical_page_table, vec![100, 105, 111, 115]);
    assert_eq!(decode.sparse_pos_start, 3 * 64 + 17);

    // Cross-page verify spanning pages 15 and 16 preserves both tail pages contiguously.
    let verify = compact_sparse_page_table(&full_pt, &[0, 7, 15], 15 * 64 + 62, 4).unwrap();
    assert_eq!(verify.logical_pages, vec![0, 7, 15, 16]);
    assert_eq!(verify.physical_page_table, vec![100, 107, 115, 116]);
    assert_eq!(verify.sparse_pos_start, 2 * 64 + 62);
}

fn simulate_staggered_schedule(
    num_layers: usize,
    interval: usize,
    steps: u64,
) -> (StaggeredL4WorkingSet, Vec<Vec<u64>>) {
    let cfg = L4WorkingSetConfig {
        refresh_interval: interval,
        ..Default::default()
    };
    let mut ws = StaggeredL4WorkingSet::new(num_layers, cfg).unwrap();
    let mut refreshed_at = vec![Vec::new(); num_layers];
    for step in 0..steps {
        for (layer, hits) in refreshed_at.iter_mut().enumerate() {
            if ws.should_refresh(layer, step) {
                let prev_bank = ws.active_bank_id(layer);
                let prev_pages = ws.active_pages(layer).to_vec();
                let new_pages = vec![layer + 10, (step as usize) + 100];
                let staged = ws.begin_stage_refresh(layer, new_pages.clone()).unwrap();
                assert_eq!(staged, prev_bank.other());
                // Active bank remains readable and unmodified until atomic swap commits.
                assert_eq!(ws.active_bank_id(layer), prev_bank);
                assert_eq!(ws.active_pages(layer), prev_pages.as_slice());
                let swapped = ws.commit_staging_swap(layer, step).unwrap();
                assert_eq!(swapped, staged);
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
    let invalid_lo = L4WorkingSetConfig {
        refresh_interval: 8,
        ..Default::default()
    };
    let invalid_hi = L4WorkingSetConfig {
        refresh_interval: 64,
        ..Default::default()
    };
    assert!(StaggeredL4WorkingSet::new(4, invalid_lo).is_err());
    assert!(StaggeredL4WorkingSet::new(4, invalid_hi).is_err());

    let (mut ws, refreshed_at) = simulate_staggered_schedule(4, 16, 32);
    assert_eq!(refreshed_at[0], vec![0, 16]);
    assert_eq!(refreshed_at[1], vec![15, 31]);
    assert_eq!(refreshed_at[2], vec![14, 30]);
    assert_eq!(refreshed_at[3], vec![13, 29]);

    let s0 = ws.layer_stats(0);
    assert_eq!(s0.refresh_count, 2);
    assert_eq!(s0.reuse_count, 30);
    assert_eq!(s0.active_bank, BankId::BankA);
    assert_eq!(s0.last_refresh_step, Some(16));
    assert!(!s0.staging_pending);

    let s1 = ws.layer_stats(1);
    assert_eq!(s1.refresh_count, 2);
    assert_eq!(s1.reuse_count, 30);
    assert_eq!(s1.last_refresh_step, Some(31));

    // Frozen working set suppresses refreshes and swaps without mutating active bank.
    ws.set_frozen(true);
    assert!(!ws.should_refresh(0, 32));
    assert!(ws.begin_stage_refresh(0, vec![5, 6]).is_err());
    ws.set_frozen(false);
    assert!(ws.should_refresh(0, 32));
}

#[test]
fn expand_and_coalesce_spans_handles_sub_box_page_boundaries_dedup_and_filtering() {
    let cfg = L4WorkingSetConfig::default();
    let total_tokens = 2048; // 32 pages: L0 sink = [0], L1_hot = [24..32]
    assert_eq!(cfg.sink_pages(), 1);
    assert_eq!(cfg.local_window_start_page(total_tokens), 24);

    // Sub-box 7 is tokens [112..128) (last sub-box of page 1): [-1..+4] -> [111..132)
    // crosses B=16 into sub-box 6 (tok 111) AND crosses 64-token boundary into page 2 (sub-box 8).
    // Sub-box 12 is tokens [192..208) (first sub-box of page 3): [-1..+4] -> [191..212)
    // crosses 64-token boundary left into page 2 (sub-box 11) and right into sub-box 13.
    // Token 10 is in L0 sink (page 0), token 1540 is in L1_hot (page 24), page 9 is L4 resident.
    let spans = [
        TokenSpan::token(10),
        TokenSpan::sub_box(7),
        TokenSpan::sub_box(12),
        TokenSpan::sub_box(12), // duplicate span
        TokenSpan::page(9),
        TokenSpan::token(1540),
    ];
    let resident: HashSet<usize> = [9usize].into_iter().collect();
    let plan = expand_and_coalesce_spans(&spans, total_tokens, &cfg, |p| resident.contains(&p));

    // Sub-box 7 expanded -> [6, 7, 8]; sub-box 12 expanded -> [11, 12, 13].
    assert!(plan.expanded_sub_boxes.contains(&6));
    assert!(plan.expanded_sub_boxes.contains(&7));
    assert!(plan.expanded_sub_boxes.contains(&8));
    assert!(plan.expanded_sub_boxes.contains(&11));
    assert!(plan.expanded_sub_boxes.contains(&12));
    assert!(plan.expanded_sub_boxes.contains(&13));

    // Page 0 (L0) and page 24 (L1_hot) filtered out; page 9 (L4 resident) filtered out.
    // Page 9's [-1..+4] expansion touches page 8 (tok 575) and page 10 (tok 640..644)!
    assert_eq!(plan.cold_pages, vec![1, 2, 3, 8, 10]);
    assert_eq!(
        plan.page_runs,
        vec![
            CoalescedPageRun {
                start_page: 1,
                page_count: 3,
            },
            CoalescedPageRun {
                start_page: 8,
                page_count: 1,
            },
            CoalescedPageRun {
                start_page: 10,
                page_count: 1,
            },
        ]
    );
    assert_eq!(plan.skipped_hot_pages, 2);
    assert_eq!(plan.skipped_resident_pages, 1);

    let pre_io = plan.to_pre_io_plan(0, 0, 7, |k| u64::from(k.page_id) * 4096);
    assert_eq!(
        pre_io.contiguous_extents(4096),
        vec![(4096, 3), (8 * 4096, 1), (10 * 4096, 1)]
    );
}

#[test]
fn dc_box_archive_apst_keepalive_wires_activity_tracker_deterministically() {
    let tmp = tempfile::tempdir().unwrap();
    let geom = DcBoxPageGeometry::MlaAbsorbed;
    let mut archive = DcBoxColdArchive::new_temp(tmp.path(), geom, 16).unwrap();

    // Disabled by default -> returns Ok(false) and spawns no keepalive thread.
    assert!(!archive
        .enable_apst_keepalive(ApstKeepaliveConfig::default())
        .unwrap());
    assert_eq!(archive.apst_ping_count(), 0);

    // Performing a DirectBlockIo write updates the shared activity tracker.
    let key = ColdBlockKey::new(0, 0, 2);
    let payload = vec![0x5Au8; archive.payload_bytes()];
    archive.write_pages(&[(key, payload.as_slice())]).unwrap();
    let tracker = archive.io_activity_tracker();
    let last_io = tracker.load(Ordering::Relaxed);
    assert!(
        last_io > 0,
        "DirectBlockIo write must record I/O activity timestamp"
    );

    // Deterministic suppression while streaming vs firing when idle (zero sleep!).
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

    // Enabling live keepalive creates the >= 4096 B probe file and shuts down cleanly on Drop.
    let active = archive
        .enable_apst_keepalive(ApstKeepaliveConfig {
            enabled: true,
            interval_ms: 500,
        })
        .unwrap();
    assert!(active);
    let probe_meta = std::fs::metadata(archive.root_dir().join(".xedeek_apst_probe")).unwrap();
    assert!(probe_meta.len() >= DIRECT_BLOCK_ALIGN as u64);
    let root = archive.root_dir().to_path_buf();
    drop(archive);
    assert!(!root.exists());
}
