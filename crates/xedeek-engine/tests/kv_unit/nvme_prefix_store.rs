//! Integration tests for [`NvmePrefixStore`].

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use tempfile::TempDir;
use xedeek_engine::kv::nvme::{
    block_disk_bytes, fnv1a_64, DiskCheckpointMeta, PrefixHash, BLOCK_HEADER_BYTES,
    DIRECT_IO_ALIGN, KV_BLOCK_DATA_BYTES,
};
use xedeek_engine::kv::{KvError, NvmePrefixStore, NvmePrefixStoreConfig};

fn make_pattern_slab(bytes: usize, seed: u8) -> Arc<Vec<u8>> {
    Arc::new(
        (0..bytes)
            .map(|i| ((i.wrapping_mul(31).wrapping_add(usize::from(seed))) & 0xff) as u8)
            .collect(),
    )
}

fn make_aux_pattern(elems: usize, seed: u16) -> Arc<[u16]> {
    let buf: Vec<u16> = (0..elems)
        .map(|i| ((i.wrapping_mul(17).wrapping_add(usize::from(seed))) & 0xffff) as u16)
        .collect();
    Arc::from(buf)
}

fn make_meta(
    fp: &str,
    tokens: &[i32],
    state_bytes: usize,
    next_token: Option<i32>,
    aux: Option<(i32, u32)>,
) -> DiskCheckpointMeta {
    let mut m = DiskCheckpointMeta::new(fp, tokens.to_vec(), state_bytes as u64);
    if let Some(nt) = next_token {
        m.has_next_token = true;
        m.next_token = nt;
    }
    if let Some((start, rows)) = aux {
        m.has_aux = true;
        m.aux_start_pos = start;
        m.aux_rows = rows;
    }
    m.gdn_conv_bytes = 1024;
    m.gdn_rec_bytes = 2048;
    m.qsa_num_pages = 2;
    m.qsa_k_bytes_per_layer = 512;
    m.qsa_s_bytes_per_layer = 128;
    m.qsa_idx_bytes_per_layer = 64;
    m.ple_hist_bytes = 256;
    m.tok_hist = [101, 202];
    m
}

fn open_store(dir: &TempDir) -> NvmePrefixStore {
    NvmePrefixStore::new(NvmePrefixStoreConfig {
        cache_dir: dir.path().to_path_buf(),
        ..Default::default()
    })
    .unwrap()
}

fn cfg_with_clock(dir: &TempDir, clock: &Arc<AtomicI64>) -> NvmePrefixStoreConfig {
    let c = Arc::clone(clock);
    NvmePrefixStoreConfig {
        cache_dir: dir.path().to_path_buf(),
        clock_epoch_s: Some(Arc::new(move || c.load(Ordering::SeqCst))),
        ..Default::default()
    }
}

fn blk_path(dir: &TempDir, bh: PrefixHash) -> PathBuf {
    dir.path()
        .join("blocks")
        .join(bh.shard_prefix())
        .join(format!("{bh}.blk"))
}

fn put_4k(store: &NvmePrefixStore, fp: &str, toks: &[i32], next: Option<i32>, seed: u8) {
    store.store_async(
        make_meta(fp, toks, 4096, next, None),
        Some(make_pattern_slab(4096, seed)),
        4096,
        None,
    );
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
    let prefix_toks = [10, 20, 30, 40, 50, 60];
    let (state_bytes, aux_elems) = (9000usize, 128usize);
    let expected_slab = make_pattern_slab(state_bytes, 0x3a);
    let expected_aux = make_aux_pattern(aux_elems, 0x1100);

    {
        let store = NvmePrefixStore::new(cfg_with_clock(&tmp, &fake_now)).unwrap();
        let meta = make_meta(
            "q3a-autoround-fp",
            &prefix_toks,
            state_bytes,
            Some(999),
            Some((0, 6)),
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

    let (p4, p6, p8) = ([1, 2, 3, 4], [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7, 8]);
    store.store_async(
        make_meta("fp", &p4, 4096, Some(5), Some((0, 4))),
        Some(make_pattern_slab(4096, 1)),
        4096,
        Some(make_aux_pattern(16, 1)),
    );
    put_4k(&store, "fp", &p6, Some(7), 2);
    put_4k(&store, "fp", &p8, None, 3);
    store.flush();

    assert_eq!(
        store
            .find_longest_prefix("fp", &p8, false, false, 0, 0)
            .unwrap()
            .tokens,
        p6
    );
    assert_eq!(
        store
            .find_longest_prefix("fp", &p8, false, true, 0, 0)
            .unwrap()
            .tokens,
        p4
    );
    assert_eq!(
        store
            .find_longest_prefix("fp", &p6, false, false, 0, 0)
            .unwrap()
            .tokens,
        p6
    );
    assert_eq!(
        store
            .find_longest_prefix("fp", &p6, true, false, 0, 0)
            .unwrap()
            .tokens,
        p4
    );
}

#[test]
fn ttl_expiry_gc_and_lru_disk_cap_eviction() {
    let tmp = TempDir::new().unwrap();
    let fake_now = Arc::new(AtomicI64::new(1_700_000_000));
    let mut cfg = cfg_with_clock(&tmp, &fake_now);
    cfg.max_disk_bytes = 16384;
    cfg.ttl_seconds = 3600;
    let store = NvmePrefixStore::new(cfg).unwrap();

    let (t1, t2, t3) = ([1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]);
    put_4k(&store, "fp", &t1, Some(1), 11);
    store.flush();

    fake_now.fetch_add(100, Ordering::SeqCst);
    put_4k(&store, "fp", &t2, Some(2), 22);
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
    put_4k(&store, "fp", &t3, Some(3), 33);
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
fn startup_cleans_torn_tmp_and_orphan_blk_files() {
    let tmp = TempDir::new().unwrap();
    let shard_dir = tmp.path().join("blocks").join("ab");
    fs::create_dir_all(&shard_dir).unwrap();

    let torn_index = tmp.path().join("index.bin.tmp");
    let torn_block = shard_dir.join("abcdef0123456789abcdef0123456789.blk.tmp");
    let orphan_block = shard_dir.join("abcdef0123456789abcdef0123456789.blk");

    fs::write(&torn_index, b"partial-index").unwrap();
    fs::write(&torn_block, b"partial-block").unwrap();
    fs::write(&orphan_block, b"orphan-block").unwrap();

    let store = open_store(&tmp);
    assert!(!torn_index.exists());
    assert!(!torn_block.exists());
    assert!(!orphan_block.exists());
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
    let short_newer = [1, 2, 3, 4];
    let incoming_medium: Vec<i32> = (2000..2032).collect();

    put_4k(&store, "fp-hgdsf", &long_old, Some(1), 1);
    store.flush();
    fake_now.fetch_add(50, Ordering::SeqCst);
    put_4k(&store, "fp-hgdsf", &short_newer, Some(1), 2);
    store.flush();
    fake_now.fetch_add(50, Ordering::SeqCst);
    put_4k(&store, "fp-hgdsf", &incoming_medium, Some(1), 3);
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

    let short_fresh = [9, 8, 7, 6];
    fake_now.fetch_add(50, Ordering::SeqCst);
    put_4k(&store, "fp-hgdsf", &short_fresh, Some(1), 4);
    store.flush();
    assert_eq!(store.l3_entries(), 2);
    assert!(store
        .find_longest_prefix("fp-hgdsf", &short_fresh, false, false, 0, 0)
        .is_some());
}

#[test]
fn load_blob_rejects_mismatched_sizes_and_startup_prunes_truncated_blob() {
    let tmp = TempDir::new().unwrap();
    let (state_bytes, aux_elems) = (6000usize, 64usize);
    let toks = [7, 8, 9, 10, 11, 12];
    let blob_path;

    {
        let store = open_store(&tmp);
        store.store_async(
            make_meta("fp-corrupt", &toks, state_bytes, Some(13), Some((0, 6))),
            Some(make_pattern_slab(state_bytes, 0x77)),
            state_bytes,
            Some(make_aux_pattern(aux_elems, 0x99)),
        );
        store.flush();

        let hit = store
            .find_longest_prefix("fp-corrupt", &toks, false, false, 0, 0)
            .unwrap();
        blob_path = blk_path(&tmp, hit.block_hashes[0]);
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

        OpenOptions::new()
            .write(true)
            .open(&blob_path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        assert!(store
            .load_blob(&hit, &mut dst_slab, state_bytes, Some(&mut ok_aux))
            .is_err());
    }

    let reopened = open_store(&tmp);
    assert_eq!(reopened.l3_entries(), 0);
    assert_eq!(reopened.l3_disk_bytes(), 0);
    assert!(!blob_path.exists());
}

#[test]
fn stale_non_v5_index_is_discarded_and_recreated_cleanly() {
    let tmp = TempDir::new().unwrap();
    let mut stale_idx = Vec::new();
    stale_idx.extend_from_slice(b"XDKIDX01");
    stale_idx.extend_from_slice(&4u32.to_le_bytes());
    stale_idx.extend_from_slice(&0u32.to_le_bytes());
    stale_idx.extend_from_slice(&fnv1a_64(&[]).to_le_bytes());
    File::create(tmp.path().join("index.bin"))
        .unwrap()
        .write_all(&stale_idx)
        .unwrap();

    let store = open_store(&tmp);
    assert_eq!(store.l3_entries(), 0);

    let toks = [200, 201, 202, 203, 204, 205];
    let mut meta = make_meta("fp-v4-fresh", &toks, 4096, Some(613), None);
    meta.hot_expert_sketch = vec![11u16, 22, 33, 0xffff];
    store.store_async(meta, Some(make_pattern_slab(4096, 0x55)), 4096, None);
    store.flush();
    drop(store);

    let reopened = open_store(&tmp);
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
    let store = open_store(&tmp);

    let p4096: Vec<i32> = (100..4196).collect();
    store.store_async(
        make_meta("fp-exact-ok", &p4096, 4096, Some(777), Some((2048, 2048))),
        Some(make_pattern_slab(4096, 0x11)),
        4096,
        Some(make_aux_pattern(4096, 0x101)),
    );
    store.store_async(
        make_meta(
            "fp-incomplete-aux",
            &p4096,
            4096,
            Some(777),
            Some((3072, 1024)),
        ),
        Some(make_pattern_slab(4096, 0x22)),
        4096,
        Some(make_aux_pattern(2048, 0x202)),
    );
    store.store_async(
        make_meta("fp-no-next-tok", &p4096, 4096, None, Some((2048, 2048))),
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

    let tmp_bp = TempDir::new().unwrap();
    let bp_store = NvmePrefixStore::new(NvmePrefixStoreConfig {
        cache_dir: tmp_bp.path().to_path_buf(),
        max_pending_write_bytes: 4096,
        ..Default::default()
    })
    .unwrap();
    let slab = make_pattern_slab(64 * 1024, 0x42);
    bp_store.store_async(
        make_meta("fp-bp", &[1, 2, 3, 4], 64 * 1024, Some(1), None),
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
    let store = open_store(&tmp);

    let toks = [11, 22, 33, 44];
    put_4k(&store, "fp-debounce", &toks, Some(55), 0x21);
    store.flush();
    let idx_path = tmp.path().join("index.bin");
    assert!(idx_path.is_file());

    fs::remove_file(&idx_path).unwrap();
    store.flush();
    assert!(!idx_path.exists());
    assert_eq!(store.gc(), 0);
    assert!(!idx_path.exists());

    let hit = store
        .find_longest_prefix("fp-debounce", &toks, false, false, 0, 0)
        .unwrap();
    let mut dst = vec![0u8; 4096];
    store.load_blob(&hit, &mut dst, 4096, None).unwrap();
    store.flush();
    assert!(idx_path.is_file());
    drop(store);

    let reopened = open_store(&tmp);
    assert_eq!(
        reopened
            .find_longest_prefix("fp-debounce", &toks, false, false, 0, 0)
            .unwrap()
            .hit_count,
        2
    );
}

#[test]
fn cross_session_prefix_dedup_delta_writes_and_refcounted_eviction() {
    let tmp = TempDir::new().unwrap();
    let fake_now = Arc::new(AtomicI64::new(1_700_000_000));
    let mut cfg = cfg_with_clock(&tmp, &fake_now);
    cfg.ttl_seconds = 1000;
    let store = NvmePrefixStore::new(cfg).unwrap();

    let blk0 = make_pattern_slab(KV_BLOCK_DATA_BYTES, 0x11);
    let blk1 = make_pattern_slab(KV_BLOCK_DATA_BYTES, 0x22);
    let blk2 = make_pattern_slab(KV_BLOCK_DATA_BYTES, 0x33);

    let slab_a = Arc::new([&blk0[..], &blk1[..]].concat());
    let slab_b = Arc::new([&blk0[..], &blk1[..], &blk2[..]].concat());
    let (toks_a, toks_b) = ([10, 20, 30, 40], [10, 20, 30, 40, 50, 60]);
    let one_blk_disk = block_disk_bytes(KV_BLOCK_DATA_BYTES) as u64;

    store.store_async(
        make_meta("fp-dedup", &toks_a, slab_a.len(), Some(50), None),
        Some(Arc::clone(&slab_a)),
        slab_a.len(),
        None,
    );
    store.flush();
    assert_eq!(store.l3_entries(), 1);
    assert_eq!(store.l3_unique_blocks(), 2);
    assert_eq!(store.l3_blocks_written(), 2);
    assert_eq!(store.l3_blocks_deduped(), 0);
    assert_eq!(store.l3_disk_bytes(), 2 * one_blk_disk);

    fake_now.fetch_add(600, Ordering::SeqCst);
    store.store_async(
        make_meta("fp-dedup", &toks_b, slab_b.len(), Some(70), None),
        Some(Arc::clone(&slab_b)),
        slab_b.len(),
        None,
    );
    store.flush();
    assert_eq!(store.l3_entries(), 2);
    assert_eq!(store.l3_unique_blocks(), 3);
    assert_eq!(store.l3_blocks_written(), 3);
    assert_eq!(store.l3_blocks_deduped(), 2);
    assert_eq!(store.l3_disk_bytes(), 3 * one_blk_disk);

    let meta_b = store
        .find_longest_prefix("fp-dedup", &toks_b, false, false, 0, 0)
        .unwrap();
    let (p0, p1, p2) = (
        blk_path(&tmp, meta_b.block_hashes[0]),
        blk_path(&tmp, meta_b.block_hashes[1]),
        blk_path(&tmp, meta_b.block_hashes[2]),
    );

    fake_now.fetch_add(500, Ordering::SeqCst);
    assert_eq!(store.gc(), 1);
    assert_eq!(store.l3_entries(), 1);
    assert_eq!(store.l3_unique_blocks(), 3);
    assert_eq!(store.l3_disk_bytes(), 3 * one_blk_disk);
    assert!(p0.exists());
    assert!(p1.exists());
    assert!(p2.exists());

    let mut loaded_b = vec![0u8; slab_b.len()];
    store
        .load_blob(&meta_b, &mut loaded_b, slab_b.len(), None)
        .unwrap();
    assert_eq!(loaded_b, *slab_b);

    fake_now.fetch_add(1500, Ordering::SeqCst);
    assert_eq!(store.gc(), 1);
    assert_eq!(store.l3_entries(), 0);
    assert_eq!(store.l3_unique_blocks(), 0);
    assert_eq!(store.l3_disk_bytes(), 0);
    assert!(!p0.exists());
    assert!(!p1.exists());
    assert!(!p2.exists());
}

#[test]
fn load_blob_rejects_single_bit_flip_in_persisted_block() {
    let tmp = TempDir::new().unwrap();
    let store = open_store(&tmp);

    let toks = [41, 42, 43, 44];
    let slab = make_pattern_slab(8192, 0x5c);
    store.store_async(
        make_meta("fp-bitflip", &toks, slab.len(), Some(45), None),
        Some(Arc::clone(&slab)),
        slab.len(),
        None,
    );
    store.flush();

    let hit = store
        .find_longest_prefix("fp-bitflip", &toks, false, false, 0, 0)
        .unwrap();
    let p = blk_path(&tmp, hit.block_hashes[0]);
    let mut raw = fs::read(&p).unwrap();
    raw[BLOCK_HEADER_BYTES + 17] ^= 0x01;
    fs::write(&p, &raw).unwrap();

    let mut dst = vec![0u8; slab.len()];
    assert!(matches!(
        store.load_blob(&hit, &mut dst, slab.len(), None),
        Err(KvError::NvmeCorruptBlob(_))
    ));
}

#[test]
fn prefetch_session_blocks_warms_cache_for_bit_exact_hit() {
    let tmp = TempDir::new().unwrap();
    let toks = [71, 72, 73, 74, 75];
    let slab = make_pattern_slab(2 * KV_BLOCK_DATA_BYTES, 0x6b);
    let aux = make_aux_pattern(64, 0x300);

    {
        let store = open_store(&tmp);
        store.store_async(
            make_meta("fp-prefetch", &toks, slab.len(), Some(76), Some((0, 5))),
            Some(Arc::clone(&slab)),
            slab.len(),
            Some(Arc::clone(&aux)),
        );
        store.flush();
    }

    let reopened = open_store(&tmp);
    let hit = reopened
        .find_longest_prefix("fp-prefetch", &toks, false, true, 0, 0)
        .unwrap();
    assert_eq!(hit.block_hashes.len(), 3);
    assert_eq!(reopened.l3_prefetch_hits(), 0);

    reopened.prefetch_session_blocks(&hit);
    reopened.flush();

    let mut dst_state = vec![0u8; slab.len()];
    let mut dst_aux = vec![0u16; aux.len()];
    reopened
        .load_blob(&hit, &mut dst_state, slab.len(), Some(&mut dst_aux))
        .unwrap();
    assert_eq!(reopened.l3_prefetch_hits(), 3);
    assert_eq!(reopened.l3_hits(), 1);
    assert_eq!(dst_state, *slab);
    assert_eq!(dst_aux, *aux);
}
