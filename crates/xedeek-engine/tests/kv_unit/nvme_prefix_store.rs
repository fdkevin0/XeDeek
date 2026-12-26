//! Integration tests for [`NvmePrefixStore`].

use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use tempfile::TempDir;
use xedeek_engine::kv::nvme::{
    block_disk_bytes, fnv1a_64, DiskCheckpointMeta, PrefixHash, BLOCK_HEADER_BYTES,
    DIRECT_IO_ALIGN, KV_BLOCK_DATA_BYTES,
};
use xedeek_engine::kv::{KvError, NvmePrefixStore, NvmePrefixStoreConfig};

const BASE_EPOCH: i64 = 1_700_000_000;

fn slab(bytes: usize, seed: u8) -> Arc<Vec<u8>> {
    let v = (0..bytes)
        .map(|i| ((i.wrapping_mul(31) + usize::from(seed)) & 0xff) as u8)
        .collect();
    Arc::new(v)
}

fn aux(elems: usize, seed: u16) -> Arc<[u16]> {
    let v: Vec<_> = (0..elems)
        .map(|i| ((i.wrapping_mul(17) + usize::from(seed)) & 0xffff) as u16)
        .collect();
    Arc::from(v)
}

fn meta(
    fp: &str,
    toks: &[i32],
    bytes: usize,
    next: Option<i32>,
    win: Option<(i32, u32)>,
) -> DiskCheckpointMeta {
    let mut m = DiskCheckpointMeta::new(fp, toks.to_vec(), bytes as u64);
    if let Some(nt) = next {
        (m.has_next_token, m.next_token) = (true, nt);
    }
    if let Some((s, r)) = win {
        (m.has_aux, m.aux_start_pos, m.aux_rows) = (true, s, r);
    }
    (m.gdn_conv_bytes, m.gdn_rec_bytes, m.qsa_num_pages) = (1024, 2048, 2);
    (m.qsa_k_bytes_per_layer, m.qsa_s_bytes_per_layer) = (512, 128);
    (m.qsa_idx_bytes_per_layer, m.ple_hist_bytes, m.tok_hist) = (64, 256, [101, 202]);
    m
}

fn open_dir(
    dir: &Path,
    now: &Arc<AtomicI64>,
    tune: impl FnOnce(&mut NvmePrefixStoreConfig),
) -> NvmePrefixStore {
    let c = Arc::clone(now);
    let mut cfg = NvmePrefixStoreConfig {
        cache_dir: dir.to_path_buf(),
        clock_epoch_s: Some(Arc::new(move || c.load(Ordering::SeqCst))),
        ..Default::default()
    };
    tune(&mut cfg);
    NvmePrefixStore::new(cfg).unwrap()
}

struct TestStore {
    tmp: TempDir,
    now: Arc<AtomicI64>,
    store: Option<NvmePrefixStore>,
}

impl TestStore {
    fn new() -> Self {
        Self::with_cfg(|_| {})
    }
    fn with_cfg(tune: impl FnOnce(&mut NvmePrefixStoreConfig)) -> Self {
        let tmp = TempDir::new().unwrap();
        let now = Arc::new(AtomicI64::new(BASE_EPOCH));
        let store = Some(open_dir(tmp.path(), &now, tune));
        Self { tmp, now, store }
    }
    fn s(&self) -> &NvmePrefixStore {
        self.store.as_ref().unwrap()
    }
    fn tick(&self, dt: i64) {
        self.now.fetch_add(dt, Ordering::SeqCst);
    }
    fn set_t(&self, dt: i64) {
        self.now.store(BASE_EPOCH + dt, Ordering::SeqCst);
    }
    fn stats(&self) -> (usize, u64) {
        (self.s().entries(), self.s().disk_bytes())
    }
    fn blk_path(&self, bh: PrefixHash) -> PathBuf {
        self.tmp
            .path()
            .join(format!("blocks/{}/{bh}.blk", bh.shard_prefix()))
    }
    fn reopen(&mut self) {
        self.store = None;
        self.store = Some(open_dir(self.tmp.path(), &self.now, |_| {}));
    }
    fn put_async(&self, fp: &str, toks: &[i32], buf: &Arc<Vec<u8>>, next: Option<i32>) {
        let m = meta(fp, toks, buf.len(), next, None);
        self.s()
            .store_async(m, Some(Arc::clone(buf)), buf.len(), None);
    }
    fn put(&self, fp: &str, toks: &[i32], buf: &Arc<Vec<u8>>, next: Option<i32>) {
        self.put_async(fp, toks, buf, next);
        self.s().flush();
    }
    fn put_aux(
        &self,
        fp: &str,
        toks: &[i32],
        buf: &Arc<Vec<u8>>,
        next: Option<i32>,
        win: (i32, u32),
        a: &Arc<[u16]>,
    ) {
        let m = meta(fp, toks, buf.len(), next, Some(win));
        self.s()
            .store_async(m, Some(Arc::clone(buf)), buf.len(), Some(Arc::clone(a)));
    }
    fn put_4k(&self, fp: &str, toks: &[i32], next: Option<i32>, seed: u8) {
        self.put(fp, toks, &slab(4096, seed), next);
    }
    fn find(&self, fp: &str, toks: &[i32]) -> Option<DiskCheckpointMeta> {
        self.find_ex(fp, toks, false, false)
    }
    fn has(&self, fp: &str, toks: &[i32]) -> bool {
        self.find(fp, toks).is_some()
    }
    fn find_ex(&self, fp: &str, toks: &[i32], nl: bool, na: bool) -> Option<DiskCheckpointMeta> {
        self.s().find_longest_prefix(fp, toks, &[], nl, na, 0, 0)
    }
    fn find_r58(&self, fp: &str, toks: &[i32], nl: bool) -> Option<DiskCheckpointMeta> {
        self.s()
            .find_longest_prefix(fp, toks, &[], nl, true, 512, 128)
    }
    fn load_state(&self, m: &DiskCheckpointMeta, len: usize) -> Vec<u8> {
        let mut dst = vec![0u8; len];
        self.s().load_blob(m, &mut dst, len, None).unwrap();
        dst
    }
    fn load_aux(
        &self,
        m: &DiskCheckpointMeta,
        cap: usize,
        slen: usize,
        alen: usize,
    ) -> Result<(Vec<u8>, Vec<u16>), KvError> {
        let (mut dst_s, mut dst_a) = (vec![0u8; cap], vec![0u16; alen]);
        self.s().load_blob(m, &mut dst_s, slen, Some(&mut dst_a))?;
        Ok((dst_s, dst_a))
    }
    fn gc_snap(&self) -> (usize, usize, usize, u64) {
        let s = self.s();
        (s.gc(), s.entries(), s.unique_blocks(), s.disk_bytes())
    }
    fn pool_snap(&self) -> (usize, usize, u64, u64, u64) {
        let s = self.s();
        (
            s.entries(),
            s.unique_blocks(),
            s.blocks_written(),
            s.blocks_deduped(),
            s.disk_bytes(),
        )
    }
}

#[test]
fn compute_prefix_hash_deterministic_and_fingerprint_sensitive() {
    let (a, b) = ([1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 9]);
    let h1 = NvmePrefixStore::compute_prefix_hash("model-rtn-v1", &a).to_hex();
    let h2 = NvmePrefixStore::compute_prefix_hash("model-rtn-v1", &a).to_hex();
    let h3 = NvmePrefixStore::compute_prefix_hash("model-w3a16-v2", &a).to_hex();
    let h4 = NvmePrefixStore::compute_prefix_hash("model-rtn-v1", &b).to_hex();
    assert_eq!((h1.len(), &h1), (32, &h2));
    assert!(h1 != h3 && h1 != h4 && h1.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
}

#[test]
fn async_store_flush_and_full_reload_across_restart() {
    let mut t = TestStore::new();
    let (toks, slen, alen) = ([10, 20, 30, 40, 50, 60], 9000usize, 128usize);
    let (exp_s, exp_a) = (slab(slen, 0x3a), aux(alen, 0x1100));
    t.put_aux("q3a-autoround-fp", &toks, &exp_s, Some(999), (0, 6), &exp_a);
    t.s().flush();
    let d = t.s().disk_bytes();
    assert_eq!((t.s().entries(), t.s().stores()), (1, 1));
    assert!(d > 0 && d.is_multiple_of(DIRECT_IO_ALIGN as u64));

    t.tick(60);
    t.reopen();
    assert!(t.s().entries() == 1 && t.s().disk_bytes() > 0);

    let query = [10, 20, 30, 40, 50, 60, 70, 80];
    let m = t
        .find_ex("q3a-autoround-fp", &query, true, true)
        .expect("prefix match");
    assert_eq!(
        (&m.tokens[..], m.next_token, m.has_next_token),
        (&toks[..], 999, true)
    );
    assert_eq!(
        (m.has_aux, m.aux_start_pos, m.aux_rows, m.tok_hist),
        (true, 0, 6, [101, 202])
    );
    assert_eq!((m.gdn_conv_bytes, m.gdn_rec_bytes), (1024, 2048));

    let (dst_s, dst_a) = t.load_aux(&m, 12288, slen, alen).unwrap();
    assert_eq!(t.s().hits(), 1);
    assert_eq!((&dst_s[..slen], &dst_a[..]), (&exp_s[..], &exp_a[..]));
    assert!(t.find_ex("q3a-w3a16-fp", &query, true, true).is_none());
}

#[test]
fn longest_prefix_matching_respects_need_logits_and_need_aux() {
    let t = TestStore::new();
    let (p4, p6, p8) = ([1, 2, 3, 4], [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7, 8]);
    t.put_aux("fp", &p4, &slab(4096, 1), Some(5), (0, 4), &aux(16, 1));
    t.put_async("fp", &p6, &slab(4096, 2), Some(7));
    t.put_async("fp", &p8, &slab(4096, 3), None);
    t.s().flush();
    assert_eq!(t.find("fp", &p8).unwrap().tokens, p6);
    assert_eq!(t.find_ex("fp", &p8, false, true).unwrap().tokens, p4);
    assert_eq!(t.find("fp", &p6).unwrap().tokens, p6);
    assert_eq!(t.find_ex("fp", &p6, true, false).unwrap().tokens, p4);
}

#[test]
fn ttl_expiry_gc_and_lru_disk_cap_eviction() {
    let t = TestStore::with_cfg(|c| {
        c.max_disk_bytes = 16384;
        c.ttl_seconds = 3600;
    });
    let (t1, t2, t3) = ([1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]);
    t.put_4k("fp", &t1, Some(1), 11);
    t.tick(100);
    t.put_4k("fp", &t2, Some(2), 22);
    assert_eq!(t.stats(), (2, 16384));

    t.tick(100);
    let _ = t.load_state(&t.find("fp", &t1).unwrap(), 4096);
    t.tick(100);
    t.put_4k("fp", &t3, Some(3), 33);
    assert_eq!(t.stats(), (2, 16384));
    assert!(t.has("fp", &t1) && !t.has("fp", &t2) && t.has("fp", &t3));

    t.set_t(3650);
    assert!(t.has("fp", &t1) && t.has("fp", &t3));
    t.set_t(3850);
    assert!(!t.has("fp", &t1) && t.has("fp", &t3));
    assert_eq!((t.s().gc(), t.stats()), (1, (1, 8192)));
}

#[test]
fn startup_cleans_torn_tmp_and_orphan_blk_files() {
    let tmp = TempDir::new().unwrap();
    let shard = tmp.path().join("blocks").join("ab");
    fs::create_dir_all(&shard).unwrap();
    let torn_idx = tmp.path().join("index.bin.tmp");
    let torn_blk = shard.join("abcdef0123456789abcdef0123456789.blk.tmp");
    let orphan_blk = shard.join("abcdef0123456789abcdef0123456789.blk");
    fs::write(&torn_idx, b"partial-index").unwrap();
    fs::write(&torn_blk, b"partial-block").unwrap();
    fs::write(&orphan_blk, b"orphan-block").unwrap();

    let cfg = NvmePrefixStoreConfig {
        cache_dir: tmp.path().to_path_buf(),
        ..Default::default()
    };
    let store = NvmePrefixStore::new(cfg).unwrap();
    assert!(!torn_idx.exists() && !torn_blk.exists() && !orphan_blk.exists());
    assert_eq!((store.entries(), store.disk_bytes()), (0, 0));
}

#[test]
fn hgdsf_eviction_protects_longer_higher_hit_and_freshly_written_entries() {
    let t = TestStore::with_cfg(|c| {
        c.max_disk_bytes = 16384;
        c.ttl_seconds = 3600;
    });
    let (long_old, short_newer, mid): (Vec<i32>, _, Vec<i32>) =
        ((1000..1064).collect(), [1, 2, 3, 4], (2000..2032).collect());
    t.put_4k("fp-hgdsf", &long_old, Some(1), 1);
    t.tick(50);
    t.put_4k("fp-hgdsf", &short_newer, Some(1), 2);
    t.tick(50);
    t.put_4k("fp-hgdsf", &mid, Some(1), 3);
    assert_eq!(t.s().entries(), 2);
    assert!(
        t.has("fp-hgdsf", &long_old) && !t.has("fp-hgdsf", &short_newer) && t.has("fp-hgdsf", &mid)
    );

    let short_fresh = [9, 8, 7, 6];
    t.tick(50);
    t.put_4k("fp-hgdsf", &short_fresh, Some(1), 4);
    assert!(t.s().entries() == 2 && t.has("fp-hgdsf", &short_fresh));
}

#[test]
fn load_blob_rejects_mismatched_sizes_and_startup_prunes_truncated_blob() {
    let mut t = TestStore::new();
    let (slen, alen, toks) = (6000usize, 64usize, [7, 8, 9, 10, 11, 12]);
    t.put_aux(
        "fp-corrupt",
        &toks,
        &slab(slen, 0x77),
        Some(13),
        (0, 6),
        &aux(alen, 0x99),
    );
    t.s().flush();

    let hit = t.find("fp-corrupt", &toks).unwrap();
    let blob_path = t.blk_path(hit.block_hashes[0]);
    assert!(blob_path.exists());
    assert!(t.load_aux(&hit, 8192, slen, alen - 1).is_err());

    let mut spoofed = hit.clone();
    spoofed.state_bytes = (slen + 64) as u64;
    assert!(t.load_aux(&spoofed, 8192, slen + 64, alen).is_err());

    OpenOptions::new()
        .write(true)
        .open(&blob_path)
        .unwrap()
        .set_len(4096)
        .unwrap();
    assert!(t.load_aux(&hit, 8192, slen, alen).is_err());

    t.reopen();
    assert_eq!((t.stats(), blob_path.exists()), ((0, 0), false));
}

#[test]
fn stale_non_v5_index_is_discarded_and_recreated_cleanly() {
    let mut t = TestStore::new();
    t.store = None;
    let stale = [
        &b"XDKIDX01"[..],
        &4u32.to_le_bytes(),
        &0u32.to_le_bytes(),
        &fnv1a_64(&[]).to_le_bytes(),
    ]
    .concat();
    fs::write(t.tmp.path().join("index.bin"), &stale).unwrap();

    t.reopen();
    assert_eq!(t.s().entries(), 0);

    let toks = [200, 201, 202, 203, 204, 205];
    let mut m = meta("fp-v4-fresh", &toks, 4096, Some(613), None);
    m.hot_expert_sketch = vec![11u16, 22, 33, 0xffff];
    t.s().store_async(m, Some(slab(4096, 0x55)), 4096, None);
    t.s().flush();
    t.reopen();
    assert_eq!(t.s().entries(), 1);
    assert_eq!(
        t.find("fp-v4-fresh", &toks).unwrap().hot_expert_sketch,
        [11u16, 22, 33, 0xffff]
    );
}

#[test]
fn r58_exact_match_aux_completeness_and_backpressure() {
    let t = TestStore::new();
    let p: Vec<i32> = (100..4196).collect();
    let (a4k, a2k) = (aux(4096, 0x101), aux(2048, 0x202));
    t.put_aux(
        "fp-exact-ok",
        &p,
        &slab(4096, 0x11),
        Some(777),
        (2048, 2048),
        &a4k,
    );
    t.put_aux(
        "fp-incomplete-aux",
        &p,
        &slab(4096, 0x22),
        Some(777),
        (3072, 1024),
        &a2k,
    );
    t.put_aux(
        "fp-no-next-tok",
        &p,
        &slab(4096, 0x33),
        None,
        (2048, 2048),
        &aux(4096, 0x303),
    );
    t.s().flush();

    let hit = t.find_r58("fp-exact-ok", &p, false).unwrap();
    assert_eq!((hit.token_count, hit.next_token), (4096, 777));
    assert!(t.find_r58("fp-exact-ok", &p, true).is_none());
    assert!(t.find_r58("fp-incomplete-aux", &p, false).is_none());
    assert!(t.find_r58("fp-no-next-tok", &p, false).is_none());

    let bp = TestStore::with_cfg(|c| c.max_pending_write_bytes = 4096);
    let buf = slab(64 * 1024, 0x42);
    bp.put("fp-bp", &[1, 2, 3, 4], &buf, Some(1));
    assert_eq!(
        (Arc::strong_count(&buf), bp.s().stores(), bp.s().entries()),
        (1, 1, 1)
    );
    assert_eq!(
        PrefixHash::compute("fp-bp", &[1, 2, 3, 4]).to_hex().len(),
        32
    );
}

#[test]
fn clean_index_flush_and_gc_skip_redundant_index_rewrites() {
    let mut t = TestStore::new();
    let toks = [11, 22, 33, 44];
    t.put_4k("fp-debounce", &toks, Some(55), 0x21);
    let idx_path = t.tmp.path().join("index.bin");
    assert!(idx_path.is_file());

    fs::remove_file(&idx_path).unwrap();
    t.s().flush();
    assert!(!idx_path.exists());
    assert_eq!((t.s().gc(), idx_path.exists()), (0, false));

    let _ = t.load_state(&t.find("fp-debounce", &toks).unwrap(), 4096);
    t.s().flush();
    assert!(idx_path.is_file());
    t.reopen();
    assert_eq!(t.find("fp-debounce", &toks).unwrap().hit_count, 2);
}

#[test]
fn cross_session_prefix_dedup_delta_writes_and_refcounted_eviction() {
    let t = TestStore::with_cfg(|c| c.ttl_seconds = 1000);
    let (b0, b1, b2) = (
        slab(KV_BLOCK_DATA_BYTES, 0x11),
        slab(KV_BLOCK_DATA_BYTES, 0x22),
        slab(KV_BLOCK_DATA_BYTES, 0x33),
    );
    let slab_a = Arc::new([&b0[..], &b1[..]].concat());
    let slab_b = Arc::new([&b0[..], &b1[..], &b2[..]].concat());
    let (toks_a, toks_b) = ([10, 20, 30, 40], [10, 20, 30, 40, 50, 60]);
    let one = block_disk_bytes(KV_BLOCK_DATA_BYTES) as u64;

    t.put("fp-dedup", &toks_a, &slab_a, Some(50));
    assert_eq!(t.pool_snap(), (1, 2, 2, 0, 2 * one));
    t.tick(600);
    t.put("fp-dedup", &toks_b, &slab_b, Some(70));
    assert_eq!(t.pool_snap(), (2, 3, 3, 2, 3 * one));

    let meta_b = t.find("fp-dedup", &toks_b).unwrap();
    let p0 = t.blk_path(meta_b.block_hashes[0]);
    let p1 = t.blk_path(meta_b.block_hashes[1]);
    let p2 = t.blk_path(meta_b.block_hashes[2]);

    t.tick(500);
    assert_eq!(t.gc_snap(), (1, 1, 3, 3 * one));
    assert!(p0.exists() && p1.exists() && p2.exists());
    assert_eq!(t.load_state(&meta_b, slab_b.len()), *slab_b);

    t.tick(1500);
    assert_eq!(t.gc_snap(), (1, 0, 0, 0));
    assert!(!p0.exists() && !p1.exists() && !p2.exists());
}

#[test]
fn load_blob_rejects_single_bit_flip_in_persisted_block() {
    let t = TestStore::new();
    let (toks, buf) = ([41, 42, 43, 44], slab(8192, 0x5c));
    t.put("fp-bitflip", &toks, &buf, Some(45));
    let hit = t.find("fp-bitflip", &toks).unwrap();
    let p = t.blk_path(hit.block_hashes[0]);
    let mut raw = fs::read(&p).unwrap();
    raw[BLOCK_HEADER_BYTES + 17] ^= 0x01;
    fs::write(&p, &raw).unwrap();
    let mut dst = vec![0u8; buf.len()];
    assert!(matches!(
        t.s().load_blob(&hit, &mut dst, buf.len(), None),
        Err(KvError::NvmeCorruptBlob(_))
    ));
}

#[test]
fn prefetch_session_blocks_warms_cache_for_bit_exact_hit() {
    let mut t = TestStore::new();
    let toks = [71, 72, 73, 74, 75];
    let (buf, a) = (slab(2 * KV_BLOCK_DATA_BYTES, 0x6b), aux(64, 0x300));
    t.put_aux("fp-prefetch", &toks, &buf, Some(76), (0, 5), &a);
    t.s().flush();
    t.reopen();

    let hit = t.find_ex("fp-prefetch", &toks, false, true).unwrap();
    assert_eq!((hit.block_hashes.len(), t.s().prefetch_hits()), (3, 0));
    t.s().prefetch_session_blocks(&hit);
    t.s().flush();

    let (dst_s, dst_a) = t.load_aux(&hit, buf.len(), buf.len(), a.len()).unwrap();
    assert_eq!((t.s().prefetch_hits(), t.s().hits()), (3, 1));
    assert_eq!((dst_s, dst_a), (buf.to_vec(), a.to_vec()));
}

#[test]
fn linearizable_read_through_and_has_exact_before_flush() {
    let t = TestStore::new();
    let toks = [101, 102, 103, 104, 105, 106, 107, 108];
    let buf = slab(64 * 1024, 0x3d);
    let mut meta = DiskCheckpointMeta::new("fp-lin", toks.to_vec(), buf.len() as u64);
    meta.has_next_token = true;
    meta.next_token = 999;

    assert!(!t.s().has_exact("fp-lin", &toks, &[], false, false));
    t.s()
        .store_async(meta, Some(Arc::clone(&buf)), buf.len(), None);

    // Immediately visible via pending write queue even before flush() completes.
    assert!(t.s().has_exact("fp-lin", &toks, &[], true, false));
    assert!(!t.s().has_exact("fp-lin", &toks, &[], true, true));
    let hit = t
        .s()
        .find_longest_prefix("fp-lin", &toks, &[], false, false, 0, 0)
        .expect("pending write must be visible immediately");
    assert_eq!(hit.next_token, 999);
    let mut dst = vec![0u8; buf.len()];
    t.s()
        .load_blob(&hit, &mut dst, buf.len(), None)
        .expect("linearizable load_blob");
    assert_eq!(dst, *buf);

    t.s().flush();
    assert!(t.s().has_exact("fp-lin", &toks, &[], true, false));
}

#[test]
fn multimodal_nvme_rejects_same_res_collisions_and_supports_multi_image_prefix_hit() {
    use xedeek_runtime::api::MultimodalSpanKey;

    let mut t = TestStore::new();
    let toks_t1: Vec<i32> = (10..30).collect();
    let mut toks_t2 = toks_t1.clone();
    toks_t2.extend(30..50);

    let span_a = MultimodalSpanKey {
        token_offset: 4,
        num_tokens: 4,
        grid_thw: [1, 4, 4],
        content_hash: [0xAA; 16],
    };
    let span_b_same_res = MultimodalSpanKey {
        content_hash: [0xBB; 16],
        ..span_a
    };
    let span_c_second = MultimodalSpanKey {
        token_offset: 24,
        num_tokens: 4,
        grid_thw: [1, 4, 4],
        content_hash: [0xCC; 16],
    };

    let buf_a = slab(4096, 0xA1);
    let mut meta_a = DiskCheckpointMeta::new("fp-mm", toks_t1.clone(), buf_a.len() as u64);
    meta_a.has_next_token = true;
    meta_a.next_token = 777;
    meta_a.multimodal_spans = vec![span_a];
    t.s()
        .store_async(meta_a, Some(Arc::clone(&buf_a)), buf_a.len(), None);

    let buf_text = slab(4096, 0x55);
    let mut meta_text = DiskCheckpointMeta::new("fp-mm", toks_t1.clone(), buf_text.len() as u64);
    meta_text.has_next_token = true;
    meta_text.next_token = 555;
    t.s()
        .store_async(meta_text, Some(Arc::clone(&buf_text)), buf_text.len(), None);
    t.s().flush();
    t.reopen();

    // Both entries coexist across disk reload without hash collision.
    assert_eq!(t.s().entries(), 2);
    assert!(t.s().has_exact("fp-mm", &toks_t1, &[span_a], true, false));
    assert!(t.s().has_exact("fp-mm", &toks_t1, &[], true, false));
    assert!(!t
        .s()
        .has_exact("fp-mm", &toks_t1, &[span_b_same_res], false, false));

    // Same-resolution different image B MUST NOT collide with image A or literal text.
    assert!(t
        .s()
        .find_longest_prefix("fp-mm", &toks_t1, &[span_b_same_res], false, false, 0, 0)
        .is_none());
    assert!(t
        .s()
        .find_longest_prefix("fp-mm", &toks_t2, &[span_b_same_res], true, false, 0, 0)
        .is_none());

    // Exact text vs exact image A restore their respective distinct checkpoints.
    let hit_a = t
        .s()
        .find_longest_prefix("fp-mm", &toks_t1, &[span_a], false, false, 0, 0)
        .expect("image A exact hit");
    assert_eq!(hit_a.next_token, 777);
    assert_eq!(t.load_state(&hit_a, buf_a.len()), *buf_a);

    let hit_text = t
        .s()
        .find_longest_prefix("fp-mm", &toks_t1, &[], false, false, 0, 0)
        .expect("literal text exact hit");
    assert_eq!(hit_text.next_token, 555);
    assert_eq!(t.load_state(&hit_text, buf_text.len()), *buf_text);

    // Multi-image `[A] -> [A, C]` hits Turn 1 covering image A so A can be skipped and C encoded.
    let hit_multi = t
        .s()
        .find_longest_prefix(
            "fp-mm",
            &toks_t2,
            &[span_a, span_c_second],
            true,
            false,
            0,
            0,
        )
        .expect("[A, C] hits [A] prefix");
    assert_eq!(hit_multi.token_count as usize, toks_t1.len());
    assert_eq!(hit_multi.multimodal_spans, vec![span_a]);
}
