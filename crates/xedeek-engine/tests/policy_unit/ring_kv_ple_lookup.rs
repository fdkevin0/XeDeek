//! Unit tests for `DFlash2RingKvLayout`, `DFlash2FactoredRope`, `PleNgramReader`, and `PromptLookupIndex`.

use std::fs;
use tempfile::TempDir;
use xedeek_engine::policy::{
    dequantize_ple_w4a16_row, pack_ple_w4a16_row, ple_grouped_rms_norm, DFlash2FactoredRope,
    DFlash2RingKvLayout, PleNgramConfig, PleNgramReader, PromptLookupIndex,
};

fn check_rope_points(rope: &DFlash2FactoredRope, head_dim: usize, pts: &[(usize, usize)]) {
    for &(pos, dim) in pts {
        let freq = 1.0 / 1_000_000.0f64.powf((2.0 * dim as f64) / head_dim as f64);
        let ang = (pos as f64) * freq;
        let (c, s) = rope.eval(pos, dim).unwrap();
        assert!((c - ang.cos() as f32).abs() < 1e-5 && (s - ang.sin() as f32).abs() < 1e-5);
    }
}

fn build_ple_blob(cfg: &PleNgramConfig) -> (Vec<u8>, Vec<Vec<f32>>) {
    let total = (cfg.total_heads() as usize) * (cfg.num_rows_per_head as usize);
    let (rb, dim) = (cfg.row_bytes(), cfg.row_dim as usize);
    let (mut blob, mut expected) = (vec![0u8; total * rb], Vec::with_capacity(total));
    for r in 0..total {
        let vals: Vec<f32> = (0..dim)
            .map(|i| (((r * 17 + i) as f32) * 0.07).cos() * 1.5)
            .collect();
        let slice = &mut blob[r * rb..(r + 1) * rb];
        pack_ple_w4a16_row(&vals, slice, cfg.row_dim, cfg.group_size).unwrap();
        let mut deq = vec![0.0f32; dim];
        dequantize_ple_w4a16_row(slice, &mut deq, cfg.row_dim, cfg.group_size).unwrap();
        expected.push(deq);
    }
    (blob, expected)
}

fn fetch_rows(r: &mut PleNgramReader, head: u32, rows: impl IntoIterator<Item = u64>) {
    for row in rows {
        let _ = r.fetch_row(head, row).unwrap();
    }
}

fn push_seq(idx: &mut PromptLookupIndex, iter: impl IntoIterator<Item = i32>) {
    for t in iter {
        idx.push(t);
    }
}

#[test]
fn dflash2_ring_kv_layout_caps_vram_and_wraps_cleanly() {
    const MIB: usize = 1024 * 1024;
    let r512 = DFlash2RingKvLayout::create(512, 2048).unwrap();
    assert_eq!(r512.kv_ring_cap, 512);
    assert_eq!(r512.kv_vram_bytes(5, 8 * 128, 2), 10 * MIB);

    let r256 = DFlash2RingKvLayout::create(262_144, 2048).unwrap();
    assert_eq!((r256.kv_ring_cap, r256.effective_window()), (2048, 2048));
    assert_eq!(r256.kv_vram_bytes(5, 8 * 128, 2), 40 * MIB);
    assert_eq!(DFlash2FactoredRope::total_bytes(262_144, 128), 640 * 1024);

    let r1m = DFlash2RingKvLayout::create(1_048_576, 0).unwrap();
    assert_eq!(r1m.kv_ring_cap, 2048);
    assert_eq!(DFlash2FactoredRope::total_bytes(1_048_576, 128), MIB);

    assert_eq!((r256.ctx_begin(100), r256.ctx_eff(100)), (0, 100));
    assert_eq!((r256.ctx_begin(2049), r256.ctx_eff(262_144)), (1, 2048));
    assert_eq!(
        (r256.physical_slot(260_096), r256.physical_slot(262_143)),
        (0, 2047)
    );
    assert!(DFlash2RingKvLayout::create(0, 2048).is_err());
}

#[test]
fn dflash2_factored_rope_matches_fp64_reference_up_to_1m() {
    let rope = DFlash2FactoredRope::build(1_048_577, 1_000_000.0, 128).unwrap();
    assert_eq!((rope.lo_rows, rope.hi_rows), (1024, 1025));
    check_rope_points(
        &rope,
        128,
        &[
            (0, 0),
            (0, 31),
            (1, 0),
            (2047, 0),
            (2048, 0),
            (262_143, 63),
            (262_144, 32),
            (1_048_575, 1),
            (1_048_576, 0),
        ],
    );
    assert!(rope.eval(1_048_577 + 1024, 0).is_err() && rope.eval(0, 64).is_err());
}

#[test]
fn ple_w4a16_pack_dequant_rmsnorm_and_bounds_checked_reader() {
    let src: Vec<f32> = (0..160u32)
        .map(|i| ((i as f32) * 0.13).sin() * 2.1)
        .collect();
    let (mut packed, mut dst) = (vec![0u8; 82], vec![0.0f32; 160]);
    pack_ple_w4a16_row(&src, &mut packed, 160, 160).unwrap();
    dequantize_ple_w4a16_row(&packed, &mut dst, 160, 160).unwrap();
    let (num, den) = src
        .iter()
        .zip(&dst)
        .fold((0.0f64, 0.0f64), |(n, d), (&s, &r)| {
            let diff = f64::from(r) - f64::from(s);
            (n + diff * diff, d + f64::from(s) * f64::from(s))
        });
    assert!((num / den).sqrt() < 0.12);

    let mut normed = [0.0f32; 8];
    ple_grouped_rms_norm(
        &[1.0, -1.0, 1.0, -1.0, 2.0, 2.0, 2.0, 2.0],
        Some(&[1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5]),
        &mut normed,
        2,
        4,
        0.0,
    )
    .unwrap();
    assert!(
        (normed[0] - 1.0).abs() < 1e-5
            && (normed[1] + 1.0).abs() < 1e-5
            && (normed[4] - 0.5).abs() < 1e-5
    );

    let cfg = PleNgramConfig {
        num_rows_per_head: 64,
        cache_sets: 4,
        ..Default::default()
    };
    let (blob, expected_rows) = build_ple_blob(&cfg);

    let mut r = PleNgramReader::new(cfg).unwrap();
    assert!(r.fetch_row(0, 0).is_err());
    r.attach_bytes(blob.clone()).unwrap();
    assert!(r.fetch_row(16, 0).is_err() && r.fetch_row(0, 64).is_err());
    assert_eq!(
        r.hash_ngram(0, 100, 200, 300),
        r.hash_ngram(0, 999, 200, 300)
    );
    assert_ne!(
        r.hash_ngram(8, 100, 200, 300),
        r.hash_ngram(8, 999, 200, 300)
    );

    let mut out1 = vec![0.0f32; (cfg.total_heads() as usize) * 160];
    r.lookup_token(11, 22, 33, &mut out1).unwrap();
    assert_eq!((r.stats().lookups, r.stats().cache_misses), (16, 16));
    let r0 = r.hash_ngram(0, 11, 22, 33) as usize;
    assert!((out1[0] - expected_rows[r0][0]).abs() < 1e-6);

    let mut out2 = vec![0.0f32; out1.len()];
    r.lookup_token(11, 22, 33, &mut out2).unwrap();
    assert_eq!(r.stats().cache_hits, 16);
    assert_eq!(out1, out2);

    r.clear_cache();
    r.reset_stats();
    fetch_rows(&mut r, 0, (0..8u64).map(|k| k * 4));
    fetch_rows(&mut r, 0, [0]);
    assert_eq!(r.stats().cache_hits, 1);
    fetch_rows(&mut r, 0, [32, 0]);
    assert_eq!(r.stats().cache_hits, 2);
    fetch_rows(&mut r, 0, [4]);
    assert_eq!(r.stats().cache_misses, 10);

    let tmp = TempDir::new().unwrap();
    let fpath = tmp.path().join("ple.bin");
    fs::write(&fpath, &blob).unwrap();
    let mut fr = PleNgramReader::new(cfg).unwrap();
    fr.open_file(&fpath).unwrap();
    let mut out_file = vec![0.0f32; out1.len()];
    fr.lookup_token(11, 22, 33, &mut out_file).unwrap();
    assert_eq!(out_file, out1);
}

#[test]
fn prompt_lookup_index_matches_repeated_8gram_and_buckets_to_7() {
    let mut idx = PromptLookupIndex::new();
    push_seq(&mut idx, 100..120);
    push_seq(&mut idx, 105..=112);
    let mut out = [0i32; 8];
    assert_eq!(idx.match_draft(4, 16, &mut out), 7);
    assert_eq!(&out[..7], &[113, 114, 115, 116, 117, 118, 119]);
    idx.reset();
    assert_eq!(idx.match_draft(4, 16, &mut out), 0);
}

#[test]
fn dflash2_ring_kv_zero_cap_guard_does_not_divide_by_zero() {
    let r = DFlash2RingKvLayout {
        max_ctx: 0,
        sliding_window: 0,
        kv_ring_cap: 0,
    };
    assert_eq!(
        (r.kv_ring_cap(), r.physical_slot(0), r.physical_slot(4096)),
        (0, 0, 0)
    );
    let v = DFlash2RingKvLayout::create(4096, 1024).unwrap();
    assert_eq!((v.kv_ring_cap(), v.physical_slot(1025)), (1024, 1));
}
