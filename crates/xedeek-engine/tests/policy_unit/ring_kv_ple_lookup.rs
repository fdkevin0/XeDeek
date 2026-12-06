//! Unit tests for `DFlash2RingKvLayout`, `DFlash2FactoredRope`, `PleNgramReader`, and `PromptLookupIndex`.

use std::fs;
use tempfile::TempDir;
use xedeek_engine::policy::{
    dequantize_ple_w4a16_row, pack_ple_w4a16_row, ple_grouped_rms_norm, DFlash2FactoredRope,
    DFlash2RingKvLayout, PleNgramConfig, PleNgramReader, PromptLookupIndex,
};

#[test]
fn dflash2_ring_kv_layout_caps_vram_and_wraps_cleanly() {
    const MIB: usize = 1024 * 1024;
    const LAYERS: usize = 5;
    const KV_DIM: usize = 8 * 128;

    let ring_512 = DFlash2RingKvLayout::create(512, 2048).unwrap();
    assert_eq!(ring_512.kv_ring_cap, 512);
    assert_eq!(ring_512.kv_vram_bytes(LAYERS, KV_DIM, 2), 10 * MIB);

    let ring_256k = DFlash2RingKvLayout::create(262_144, 2048).unwrap();
    assert_eq!(ring_256k.kv_ring_cap, 2048);
    assert_eq!(ring_256k.effective_window(), 2048);
    assert_eq!(ring_256k.kv_vram_bytes(LAYERS, KV_DIM, 2), 40 * MIB);
    assert_eq!(DFlash2FactoredRope::total_bytes(262_144, 128), 640 * 1024);

    let ring_1m = DFlash2RingKvLayout::create(1_048_576, 0).unwrap();
    assert_eq!(ring_1m.kv_ring_cap, 2048);
    assert_eq!(DFlash2FactoredRope::total_bytes(1_048_576, 128), MIB);

    assert_eq!(ring_256k.ctx_begin(100), 0);
    assert_eq!(ring_256k.ctx_eff(100), 100);
    assert_eq!(ring_256k.ctx_begin(2049), 1);
    assert_eq!(ring_256k.ctx_eff(262_144), 2048);
    assert_eq!(ring_256k.physical_slot(260_096), 0);
    assert_eq!(ring_256k.physical_slot(262_143), 2047);
    assert!(DFlash2RingKvLayout::create(0, 2048).is_err());
}

#[test]
fn dflash2_factored_rope_matches_fp64_reference_up_to_1m() {
    let head_dim = 128usize;
    let max_ctx = 1_048_577usize;
    let rope = DFlash2FactoredRope::build(max_ctx, 1_000_000.0, head_dim).unwrap();
    assert_eq!(rope.lo_rows, 1024);
    assert_eq!(rope.hi_rows, 1025);

    for (pos, dim) in [
        (0, 0),
        (0, 31),
        (1, 0),
        (2047, 0),
        (2048, 0),
        (262_143, 63),
        (262_144, 32),
        (1_048_575, 1),
        (1_048_576, 0),
    ] {
        let freq = 1.0 / 1_000_000.0f64.powf((2.0 * dim as f64) / head_dim as f64);
        let ang = (pos as f64) * freq;
        let (got_cos, got_sin) = rope.eval(pos, dim).unwrap();
        assert!((got_cos - ang.cos() as f32).abs() < 1e-5);
        assert!((got_sin - ang.sin() as f32).abs() < 1e-5);
    }
    assert!(rope.eval(max_ctx + 1024, 0).is_err());
    assert!(rope.eval(0, 64).is_err());
}

#[test]
fn ple_w4a16_pack_dequant_rmsnorm_and_bounds_checked_reader() {
    let dim = 160u32;
    let group = 160u32;
    let src: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin() * 2.1).collect();
    let mut packed = vec![0u8; (dim as usize) / 2 + 2];
    pack_ple_w4a16_row(&src, &mut packed, dim, group).unwrap();
    let mut dst = vec![0.0f32; dim as usize];
    dequantize_ple_w4a16_row(&packed, &mut dst, dim, group).unwrap();

    let (num, den) = src
        .iter()
        .zip(&dst)
        .fold((0.0f64, 0.0f64), |(n, d), (&s, &r)| {
            let diff = f64::from(r) - f64::from(s);
            (n + diff * diff, d + f64::from(s) * f64::from(s))
        });
    assert!((num / den).sqrt() < 0.12);

    let gated = [1.0f32, -1.0, 1.0, -1.0, 2.0, 2.0, 2.0, 2.0];
    let norm_w = [1.0f32, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5];
    let mut normed = [0.0f32; 8];
    ple_grouped_rms_norm(&gated, Some(&norm_w), &mut normed, 2, 4, 0.0).unwrap();
    assert!((normed[0] - 1.0).abs() < 1e-5);
    assert!((normed[1] + 1.0).abs() < 1e-5);
    assert!((normed[4] - 0.5).abs() < 1e-5);

    let cfg = PleNgramConfig {
        ngram_size: 3,
        heads_per_ngram: 8,
        row_dim: 160,
        group_size: 160,
        num_rows_per_head: 64,
        cache_sets: 4,
        ..Default::default()
    };
    let total_rows = (cfg.total_heads() as usize) * (cfg.num_rows_per_head as usize);
    let mut blob = vec![0u8; total_rows * cfg.row_bytes()];
    let mut expected_rows = Vec::with_capacity(total_rows);
    for r in 0..total_rows {
        let vals: Vec<f32> = (0..160)
            .map(|i| (((r * 17 + i) as f32) * 0.07).cos() * 1.5)
            .collect();
        let off = r * cfg.row_bytes();
        pack_ple_w4a16_row(&vals, &mut blob[off..off + cfg.row_bytes()], 160, 160).unwrap();
        let mut deq = vec![0.0f32; 160];
        dequantize_ple_w4a16_row(&blob[off..off + cfg.row_bytes()], &mut deq, 160, 160).unwrap();
        expected_rows.push(deq);
    }

    let mut reader = PleNgramReader::new(cfg).unwrap();
    assert!(reader.fetch_row(0, 0).is_err());
    reader.attach_bytes(blob.clone()).unwrap();
    // Out-of-bounds head_idx or row_idx fails cleanly instead of SIGSEGV!
    assert!(reader.fetch_row(16, 0).is_err());
    assert!(reader.fetch_row(0, 64).is_err());

    assert_eq!(
        reader.hash_ngram(0, 100, 200, 300),
        reader.hash_ngram(0, 999, 200, 300)
    );
    assert_ne!(
        reader.hash_ngram(8, 100, 200, 300),
        reader.hash_ngram(8, 999, 200, 300)
    );

    let mut out1 = vec![0.0f32; (cfg.total_heads() as usize) * 160];
    reader.lookup_token(11, 22, 33, &mut out1).unwrap();
    assert_eq!(reader.stats().lookups, 16);
    assert_eq!(reader.stats().cache_misses, 16);

    let r0 = reader.hash_ngram(0, 11, 22, 33) as usize;
    assert!((out1[0] - expected_rows[r0][0]).abs() < 1e-6);

    let mut out2 = vec![0.0f32; out1.len()];
    reader.lookup_token(11, 22, 33, &mut out2).unwrap();
    assert_eq!(reader.stats().cache_hits, 16);
    assert_eq!(out1, out2);

    // Verify 8-way LRU eviction on set 0.
    reader.clear_cache();
    reader.reset_stats();
    for k in 0..8u64 {
        let _ = reader.fetch_row(0, k * 4).unwrap();
    }
    let _ = reader.fetch_row(0, 0).unwrap();
    assert_eq!(reader.stats().cache_hits, 1);
    let _ = reader.fetch_row(0, 32).unwrap(); // Evicts row 4
    let _ = reader.fetch_row(0, 0).unwrap();
    assert_eq!(reader.stats().cache_hits, 2);
    let _ = reader.fetch_row(0, 4).unwrap();
    assert_eq!(reader.stats().cache_misses, 10);

    // File loading path.
    let tmp = TempDir::new().unwrap();
    let fpath = tmp.path().join("ple.bin");
    fs::write(&fpath, &blob).unwrap();
    let mut file_reader = PleNgramReader::new(cfg).unwrap();
    file_reader.open_file(&fpath).unwrap();
    let mut out_file = vec![0.0f32; out1.len()];
    file_reader.lookup_token(11, 22, 33, &mut out_file).unwrap();
    assert_eq!(out_file, out1);
}

#[test]
fn prompt_lookup_index_matches_repeated_8gram_and_buckets_to_7() {
    let mut idx = PromptLookupIndex::new();
    for t in 100..120 {
        idx.push(t);
    }
    // Repeat [105..=112] (8 tokens) followed by current suffix so continuation [113..=119] exists.
    for t in 105..=112 {
        idx.push(t);
    }
    let mut out = [0i32; 8];
    let n = idx.match_draft(4, 16, &mut out);
    assert_eq!(n, 7);
    assert_eq!(&out[..7], &[113, 114, 115, 116, 117, 118, 119]);
    idx.reset();
    assert_eq!(idx.match_draft(4, 16, &mut out), 0);
}

#[test]
fn dflash2_ring_kv_zero_cap_guard_does_not_divide_by_zero() {
    let ring = DFlash2RingKvLayout {
        max_ctx: 0,
        sliding_window: 0,
        kv_ring_cap: 0,
    };
    assert_eq!(ring.kv_ring_cap(), 0);
    assert_eq!(ring.physical_slot(0), 0);
    assert_eq!(ring.physical_slot(4096), 0);

    let valid = DFlash2RingKvLayout::create(4096, 1024).unwrap();
    assert_eq!(valid.kv_ring_cap(), 1024);
    assert_eq!(valid.physical_slot(1025), 1);
}
