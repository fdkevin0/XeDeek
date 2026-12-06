//! Integration tests for [`NvmePrefixStore`].

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use tempfile::TempDir;
use xedeek_engine::kv::nvme::{fnv1a_64, DiskCheckpointMeta, PrefixHash, DIRECT_IO_ALIGN};
use xedeek_engine::kv::{NvmePrefixStore, NvmePrefixStoreConfig};

fn make_pattern_slab(bytes: usize, seed: u8) -> Arc<Vec<u8>> {
    let buf: Vec<u8> = (0..bytes)
        .map(|i| ((i.wrapping_mul(31).wrapping_add(usize::from(seed))) & 0xff) as u8)
        .collect();
    Arc::new(buf)
}

fn make_aux_pattern(elems: usize, seed: u16) -> Arc<[u16]> {
    let buf: Vec<u16> = (0..elems)
        .map(|i| ((i.wrapping_mul(17).wrapping_add(usize::from(seed))) & 0xffff) as u16)
        .collect();
    Arc::from(buf)
}

fn make_meta(
    fp: &str,
    tokens: Vec<i32>,
    state_bytes: usize,
    has_next_token: bool,
    next_token: i32,
    has_aux: bool,
    aux_start_pos: i32,
    aux_rows: u32,
) -> DiskCheckpointMeta {
    let mut m = DiskCheckpointMeta::new(fp, tokens, state_bytes as u64);
    m.has_next_token = has_next_token;
    m.next_token = next_token;
    m.has_aux = has_aux;
    m.aux_start_pos = aux_start_pos;
    m.aux_rows = aux_rows;
    m.gdn_conv_bytes = 1024;
    m.gdn_rec_bytes = 2048;
    m.qsa_num_pages = 2;
    m.qsa_k_bytes_per_layer = 512;
    m.qsa_s_bytes_per_layer = 128;
    m.qsa_idx_bytes_per_layer = 64;
    m.real_ple_hist_bytes = 256;
    m.tok_hist = [101, 202];
    m
}

fn cfg_with_clock(dir: &TempDir, clock: &Arc<AtomicI64>) -> NvmePrefixStoreConfig {
    let c = Arc::clone(clock);
    NvmePrefixStoreConfig {
        cache_dir: dir.path().to_path_buf(),
        clock_epoch_s: Some(Arc::new(move || c.load(Ordering::SeqCst))),
        ..Default::default()
    }
}

#[test]
fn compute_prefix_hash_deterministic_and_fingerprint_sensitive() {
    let toks_a = [1, 2, 3, 4, 5, 6, 7, 8];
    let toks_b = [1, 2, 3, 4, 5, 6, 7, 9];

    let h1 = NvmePrefixStore::compute_prefix_hash("model-rtn-v1", &toks_a).to_hex();
    let h2 = NvmePrefixStore::compute_prefix_hash("model-rtn-v1", &toks_a).to_hex();
    let h3 = NvmePrefixStore::compute_prefix_hash("model-w3a16-v2", &toks_a).to_hex();
    let h4 = NvmePrefixStore::compute_prefix_hash("model-rtn-v1", &toks_b).to_hex();

    assert_eq!(h1.len(), 32);
    assert_eq!(h1, h2);
    assert_ne!(h1, h3);
    assert_ne!(h1, h4);
    assert!(h1.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
}

#[test]
fn async_store_flush_and_full_reload_across_restart() {
    let tmp = TempDir::new().unwrap();
    let fake_now = Arc::new(AtomicI64::new(1_700_000_000));
    let prefix_toks = vec![10, 20, 30, 40, 50, 60];
    let state_bytes = 9000usize;
    let aux_elems = 128usize;
    let expected_slab = make_pattern_slab(state_bytes, 0x3a);
    let expected_aux = make_aux_pattern(aux_elems, 0x1100);

    {
        let store = NvmePrefixStore::new(cfg_with_clock(&tmp, &fake_now)).unwrap();
        let meta = make_meta(
            "q3a-autoround-fp",
            prefix_toks.clone(),
            state_bytes,
            true,
            999,
            true,
            0,
            6,
        );
        store.store_async(
            meta,
            Some(Arc::clone(&expected_slab)),
            state_bytes,
            Some(Arc::clone(&expected_aux)),
        );
        store.flush();

        assert_eq!(store.l3_entries(), 1);
        assert_eq!(store.l3_stores(), 1);
        assert!(store.l3_disk_bytes() > 0);
        assert_eq!(store.l3_disk_bytes() % (DIRECT_IO_ALIGN as u64), 0);
    }

    fake_now.fetch_add(60, Ordering::SeqCst);
    {
        let store = NvmePrefixStore::new(cfg_with_clock(&tmp, &fake_now)).unwrap();
        assert_eq!(store.l3_entries(), 1);
        assert!(store.l3_disk_bytes() > 0);

        let query = [10, 20, 30, 40, 50, 60, 70, 80];
        let matched = store
            .find_longest_prefix("q3a-autoround-fp", &query, true, true, 0, 0)
            .expect("expected prefix match");
        assert_eq!(matched.tokens, prefix_toks);
        assert_eq!(matched.next_token, 999);
        assert!(matched.has_next_token);
        assert!(matched.has_aux);
        assert_eq!(matched.aux_start_pos, 0);
        assert_eq!(matched.aux_rows, 6);
        assert_eq!(matched.tok_hist, [101, 202]);
        assert_eq!(matched.gdn_conv_bytes, 1024);
        assert_eq!(matched.gdn_rec_bytes, 2048);

        let mut dst_slab = vec![0u8; 12288];
        let mut dst_aux = vec![0u16; aux_elems];
        store
            .load_blob(&matched, &mut dst_slab, state_bytes, Some(&mut dst_aux))
            .unwrap();
        assert_eq!(store.l3_hits(), 1);
        assert_eq!(&dst_slab[..state_bytes], &expected_slab[..]);
        assert_eq!(&dst_aux[..], &expected_aux[..]);

        assert!(store
            .find_longest_prefix("q3a-w3a16-fp", &query, true, true, 0, 0)
            .is_none());
    }
}

#[test]
fn longest_prefix_matching_respects_need_logits_and_need_aux() {
    let tmp = TempDir::new().unwrap();
    let fake_now = Arc::new(AtomicI64::new(1_700_000_000));
    let store = NvmePrefixStore::new(cfg_with_clock(&tmp, &fake_now)).unwrap();

    let p4 = vec![1, 2, 3, 4];
    let p6 = vec![1, 2, 3, 4, 5, 6];
    let p8 = vec![1, 2, 3, 4, 5, 6, 7, 8];

    store.store_async(
        make_meta("fp", p4.clone(), 4096, true, 5, true, 0, 4),
        Some(make_pattern_slab(4096, 1)),
        4096,
        Some(make_aux_pattern(16, 1)),
    );
    store.store_async(
        make_meta("fp", p6.clone(), 4096, true, 7, false, 0, 0),
        Some(make_pattern_slab(4096, 2)),
        4096,
        None,
    );
    store.store_async(
        make_meta("fp", p8.clone(), 4096, false, 0, false, 0, 0),
        Some(make_pattern_slab(4096, 3)),
        4096,
        None,
    );
    store.flush();

    let m1 = store
        .find_longest_prefix("fp", &p8, false, false, 0, 0)
        .unwrap();
    assert_eq!(m1.tokens, p6);

    let m2 = store
        .find_longest_prefix("fp", &p8, false, true, 0, 0)
        .unwrap();
    assert_eq!(m2.tokens, p4);

    let m3 = store
        .find_longest_prefix("fp", &p6, false, false, 0, 0)
        .unwrap();
    assert_eq!(m3.tokens, p6);

    let m4 = store
        .find_longest_prefix("fp", &p6, true, false, 0, 0)
        .unwrap();
    assert_eq!(m4.tokens, p4);
}

#[test]
fn ttl_expiry_gc_and_lru_disk_cap_eviction() {
    let tmp = TempDir::new().unwrap();
    let fake_now = Arc::new(AtomicI64::new(1_700_000_000));
    let mut cfg = cfg_with_clock(&tmp, &fake_now);
    cfg.max_disk_bytes = 16384;
    cfg.ttl_seconds = 3600;
    let store = NvmePrefixStore::new(cfg).unwrap();

    let t1 = vec![1, 1, 1, 1];
    let t2 = vec![2, 2, 2, 2];
    let t3 = vec![3, 3, 3, 3];

    store.store_async(
        make_meta("fp", t1.clone(), 4096, true, 1, false, 0, 0),
        Some(make_pattern_slab(4096, 11)),
        4096,
        None,
    );
    store.flush();

    fake_now.fetch_add(100, Ordering::SeqCst);
    store.store_async(
        make_meta("fp", t2.clone(), 4096, true, 2, false, 0, 0),
        Some(make_pattern_slab(4096, 22)),
        4096,
        None,
    );
    store.flush();
    assert_eq!(store.l3_entries(), 2);
    assert_eq!(store.l3_disk_bytes(), 16384);

    fake_now.fetch_add(100, Ordering::SeqCst);
    let m1 = store
        .find_longest_prefix("fp", &t1, false, false, 0, 0)
        .unwrap();
    let mut dst = vec![0u8; 4096];
    store.load_blob(&m1, &mut dst, 4096, None).unwrap();

    fake_now.fetch_add(100, Ordering::SeqCst);
    store.store_async(
        make_meta("fp", t3.clone(), 4096, true, 3, false, 0, 0),
        Some(make_pattern_slab(4096, 33)),
        4096,
        None,
    );
    store.flush();

    assert_eq!(store.l3_entries(), 2);
    assert_eq!(store.l3_disk_bytes(), 16384);
    assert!(store
        .find_longest_prefix("fp", &t1, false, false, 0, 0)
        .is_some());
    assert!(store
        .find_longest_prefix("fp", &t2, false, false, 0, 0)
        .is_none());
    assert!(store
        .find_longest_prefix("fp", &t3, false, false, 0, 0)
        .is_some());

    fake_now.store(1_700_000_000 + 3650, Ordering::SeqCst);
    assert!(store
        .find_longest_prefix("fp", &t1, false, false, 0, 0)
        .is_some());
    assert!(store
        .find_longest_prefix("fp", &t3, false, false, 0, 0)
        .is_some());

    fake_now.store(1_700_000_000 + 3850, Ordering::SeqCst);
    assert!(store
        .find_longest_prefix("fp", &t1, false, false, 0, 0)
        .is_none());
    assert!(store
        .find_longest_prefix("fp", &t3, false, false, 0, 0)
        .is_some());

    assert_eq!(store.gc(), 1);
    assert_eq!(store.l3_entries(), 1);
    assert_eq!(store.l3_disk_bytes(), 8192);
}

#[test]
fn startup_cleans_torn_tmp_and_orphan_xck_files() {
    let tmp = TempDir::new().unwrap();
    let shard_dir = tmp.path().join("blobs").join("ab");
    fs::create_dir_all(&shard_dir).unwrap();

    let torn_index = tmp.path().join("index.bin.tmp");
    let torn_blob = shard_dir.join("abcdef0123456789abcdef0123456789.xck.tmp");
    let orphan_blob = shard_dir.join("abcdef0123456789abcdef0123456789.xck");

    fs::write(&torn_index, b"partial-index").unwrap();
    fs::write(&torn_blob, b"partial-blob").unwrap();
    fs::write(&orphan_blob, b"orphan-blob").unwrap();

    let cfg = NvmePrefixStoreConfig {
        cache_dir: tmp.path().to_path_buf(),
        ..Default::default()
    };
    let store = NvmePrefixStore::new(cfg).unwrap();

    assert!(!torn_index.exists());
    assert!(!torn_blob.exists());
    assert!(!orphan_blob.exists());
    assert_eq!(store.l3_entries(), 0);
    assert_eq!(store.l3_disk_bytes(), 0);
}

#[test]
fn hgdsf_eviction_protects_longer_higher_hit_and_freshly_written_entries() {
    let tmp = TempDir::new().unwrap();
    let fake_now = Arc::new(AtomicI64::new(1_700_000_000));
    let mut cfg = cfg_with_clock(&tmp, &fake_now);
    cfg.max_disk_bytes = 16384;
    cfg.ttl_seconds = 3600;
    let store = NvmePrefixStore::new(cfg).unwrap();

    let long_old: Vec<i32> = (1000..1064).collect();
    let short_newer = vec![1, 2, 3, 4];
    let incoming_medium: Vec<i32> = (2000..2032).collect();

    store.store_async(
        make_meta("fp-hgdsf", long_old.clone(), 4096, true, 1, false, 0, 0),
        Some(make_pattern_slab(4096, 1)),
        4096,
        None,
    );
    store.flush();

    fake_now.fetch_add(50, Ordering::SeqCst);
    store.store_async(
        make_meta("fp-hgdsf", short_newer.clone(), 4096, true, 1, false, 0, 0),
        Some(make_pattern_slab(4096, 2)),
        4096,
        None,
    );
    store.flush();

    fake_now.fetch_add(50, Ordering::SeqCst);
    store.store_async(
        make_meta(
            "fp-hgdsf",
            incoming_medium.clone(),
            4096,
            true,
            1,
            false,
            0,
            0,
        ),
        Some(make_pattern_slab(4096, 3)),
        4096,
        None,
    );
    store.flush();

    assert_eq!(store.l3_entries(), 2);
    assert!(store
        .find_longest_prefix("fp-hgdsf", &long_old, false, false, 0, 0)
        .is_some());
    assert!(store
        .find_longest_prefix("fp-hgdsf", &short_newer, false, false, 0, 0)
        .is_none());
    assert!(store
        .find_longest_prefix("fp-hgdsf", &incoming_medium, false, false, 0, 0)
        .is_some());

    // Self-eviction guard: a freshly written short entry survives even if lowest utility.
    let short_fresh = vec![9, 8, 7, 6];
    fake_now.fetch_add(50, Ordering::SeqCst);
    store.store_async(
        make_meta("fp-hgdsf", short_fresh.clone(), 4096, true, 1, false, 0, 0),
        Some(make_pattern_slab(4096, 4)),
        4096,
        None,
    );
    store.flush();
    assert_eq!(store.l3_entries(), 2);
    assert!(store
        .find_longest_prefix("fp-hgdsf", &short_fresh, false, false, 0, 0)
        .is_some());
}

#[test]
fn load_blob_rejects_mismatched_sizes_and_startup_prunes_truncated_blob() {
    let tmp = TempDir::new().unwrap();
    let state_bytes = 6000usize;
    let aux_elems = 64usize;
    let toks = vec![7, 8, 9, 10, 11, 12];
    let blob_path;

    {
        let store = NvmePrefixStore::new(NvmePrefixStoreConfig {
            cache_dir: tmp.path().to_path_buf(),
            ..Default::default()
        })
        .unwrap();

        store.store_async(
            make_meta(
                "fp-corrupt",
                toks.clone(),
                state_bytes,
                true,
                13,
                true,
                0,
                6,
            ),
            Some(make_pattern_slab(state_bytes, 0x77)),
            state_bytes,
            Some(make_aux_pattern(aux_elems, 0x99)),
        );
        store.flush();

        let hit = store
            .find_longest_prefix("fp-corrupt", &toks, false, false, 0, 0)
            .unwrap();
        let hash = hit.hash.unwrap();
        blob_path = tmp
            .path()
            .join("blobs")
            .join(hash.shard_prefix())
            .join(format!("{hash}.xck"));
        assert!(blob_path.exists());

        let mut dst_slab = vec![0u8; 8192];
        let mut short_aux = vec![0u16; aux_elems - 1];
        assert!(store
            .load_blob(&hit, &mut dst_slab, state_bytes, Some(&mut short_aux))
            .is_err());

        let mut spoofed = hit.clone();
        spoofed.state_bytes = (state_bytes + 64) as u64;
        let mut ok_aux = vec![0u16; aux_elems];
        assert!(store
            .load_blob(
                &spoofed,
                &mut dst_slab,
                spoofed.state_bytes as usize,
                Some(&mut ok_aux)
            )
            .is_err());

        let f = OpenOptions::new().write(true).open(&blob_path).unwrap();
        f.set_len(4096).unwrap();
        assert!(store
            .load_blob(&hit, &mut dst_slab, state_bytes, Some(&mut ok_aux))
            .is_err());
    }

    let reopened = NvmePrefixStore::new(NvmePrefixStoreConfig {
        cache_dir: tmp.path().to_path_buf(),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(reopened.l3_entries(), 0);
    assert_eq!(reopened.l3_disk_bytes(), 0);
    assert!(!blob_path.exists());
}

#[test]
fn stale_non_v4_index_is_discarded_and_recreated_cleanly() {
    let tmp = TempDir::new().unwrap();
    let mut stale_idx = Vec::new();
    stale_idx.extend_from_slice(b"XDKIDX01");
    stale_idx.extend_from_slice(&3u32.to_le_bytes());
    stale_idx.extend_from_slice(&0u32.to_le_bytes());
    stale_idx.extend_from_slice(&fnv1a_64(&[]).to_le_bytes());
    let mut f = File::create(tmp.path().join("index.bin")).unwrap();
    f.write_all(&stale_idx).unwrap();
    drop(f);

    let store = NvmePrefixStore::new(NvmePrefixStoreConfig {
        cache_dir: tmp.path().to_path_buf(),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(store.l3_entries(), 0);

    let toks = vec![200, 201, 202, 203, 204, 205];
    let mut meta = make_meta("fp-v4-fresh", toks.clone(), 4096, true, 613, false, 0, 0);
    meta.hot_expert_sketch = vec![11u16, 22, 33, 0xffff];
    store.store_async(meta, Some(make_pattern_slab(4096, 0x55)), 4096, None);
    store.flush();
    drop(store);

    let reopened = NvmePrefixStore::new(NvmePrefixStoreConfig {
        cache_dir: tmp.path().to_path_buf(),
        ..Default::default()
    })
    .unwrap();
    assert_eq!(reopened.l3_entries(), 1);
    assert_eq!(
        reopened
            .find_longest_prefix("fp-v4-fresh", &toks, false, false, 0, 0)
            .unwrap()
            .hot_expert_sketch,
        vec![11u16, 22, 33, 0xffff]
    );
}

#[test]
fn r58_exact_match_aux_completeness_and_backpressure() {
    let tmp = TempDir::new().unwrap();
    let store = NvmePrefixStore::new(NvmePrefixStoreConfig {
        cache_dir: tmp.path().to_path_buf(),
        ..Default::default()
    })
    .unwrap();

    let p4096: Vec<i32> = (100..4196).collect();
    store.store_async(
        make_meta(
            "fp-exact-ok",
            p4096.clone(),
            4096,
            true,
            777,
            true,
            2048,
            2048,
        ),
        Some(make_pattern_slab(4096, 0x11)),
        4096,
        Some(make_aux_pattern(4096, 0x101)),
    );
    store.store_async(
        make_meta(
            "fp-incomplete-aux",
            p4096.clone(),
            4096,
            true,
            777,
            true,
            3072,
            1024,
        ),
        Some(make_pattern_slab(4096, 0x22)),
        4096,
        Some(make_aux_pattern(2048, 0x202)),
    );
    store.store_async(
        make_meta(
            "fp-no-next-tok",
            p4096.clone(),
            4096,
            false,
            0,
            true,
            2048,
            2048,
        ),
        Some(make_pattern_slab(4096, 0x33)),
        4096,
        Some(make_aux_pattern(4096, 0x303)),
    );
    store.flush();

    let hit = store
        .find_longest_prefix("fp-exact-ok", &p4096, false, true, 512, 128)
        .unwrap();
    assert_eq!(hit.token_count, 4096);
    assert_eq!(hit.next_token, 777);

    assert!(store
        .find_longest_prefix("fp-exact-ok", &p4096, true, true, 512, 128)
        .is_none());
    assert!(store
        .find_longest_prefix("fp-incomplete-aux", &p4096, false, true, 512, 128)
        .is_none());
    assert!(store
        .find_longest_prefix("fp-no-next-tok", &p4096, false, true, 512, 128)
        .is_none());

    // Oversized single job admitted on empty queue.
    let tmp_bp = TempDir::new().unwrap();
    let bp_store = NvmePrefixStore::new(NvmePrefixStoreConfig {
        cache_dir: tmp_bp.path().to_path_buf(),
        max_pending_write_bytes: 4096,
        ..Default::default()
    })
    .unwrap();
    let slab = make_pattern_slab(64 * 1024, 0x42);
    bp_store.store_async(
        make_meta("fp-bp", vec![1, 2, 3, 4], 64 * 1024, true, 1, false, 0, 0),
        Some(Arc::clone(&slab)),
        64 * 1024,
        None,
    );
    bp_store.flush();
    assert_eq!(Arc::strong_count(&slab), 1);
    assert_eq!(bp_store.l3_stores(), 1);
    assert_eq!(bp_store.l3_entries(), 1);
    assert_eq!(
        PrefixHash::compute("fp-bp", &[1, 2, 3, 4]).to_hex().len(),
        32
    );
}

#[test]
fn clean_index_flush_and_gc_skip_redundant_index_rewrites() {
    let tmp = TempDir::new().unwrap();
    let store = NvmePrefixStore::new(NvmePrefixStoreConfig {
        cache_dir: tmp.path().to_path_buf(),
        ..Default::default()
    })
    .unwrap();

    let toks = vec![11, 22, 33, 44];
    store.store_async(
        make_meta("fp-debounce", toks.clone(), 4096, true, 55, false, 0, 0),
        Some(make_pattern_slab(4096, 0x21)),
        4096,
        None,
    );
    store.flush();
    let idx_path = tmp.path().join("index.bin");
    assert!(idx_path.is_file());

    // Remove index.bin after clean flush: a no-op flush/gc must NOT rewrite when index is clean.
    fs::remove_file(&idx_path).unwrap();
    store.flush();
    assert!(!idx_path.exists());
    assert_eq!(store.gc(), 0);
    assert!(!idx_path.exists());

    // Recording a hit marks index dirty; flush persists the updated hit count.
    let hit = store
        .find_longest_prefix("fp-debounce", &toks, false, false, 0, 0)
        .unwrap();
    let mut dst = vec![0u8; 4096];
    store.load_blob(&hit, &mut dst, 4096, None).unwrap();
    store.flush();
    assert!(idx_path.is_file());
    drop(store);

    let reopened = NvmePrefixStore::new(NvmePrefixStoreConfig {
        cache_dir: tmp.path().to_path_buf(),
        ..Default::default()
    })
    .unwrap();
    let reloaded = reopened
        .find_longest_prefix("fp-debounce", &toks, false, false, 0, 0)
        .unwrap();
    assert_eq!(reloaded.hit_count, 2);
}
