//! Deterministic offline tests for `NvmePrefixStore` cold session `.blk`/`.box` extents,
//! atomic generation-isolated persistence, incremental extent dedup, and `MountedCheckpointGuard`
//! GC protection.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

use xedeek_engine::kv::{
    ColdBoxDirectory, ColdExtentPayload, DiskCheckpointMeta, NvmePrefixStore,
    NvmePrefixStoreConfig, PrefixHash,
};

fn pool_path(dir: &Path, bh: PrefixHash, ext: &str) -> PathBuf {
    dir.join(format!("blocks/{}/{bh}.{ext}", bh.shard_prefix()))
}

fn open_with_clock(
    dir: &Path,
    max_disk_bytes: u64,
    ttl_seconds: i64,
    clock: Arc<AtomicI64>,
) -> NvmePrefixStore {
    NvmePrefixStore::new(NvmePrefixStoreConfig {
        cache_dir: dir.to_path_buf(),
        max_disk_bytes,
        ttl_seconds,
        clock_epoch_s: Some(Arc::new(move || clock.load(Ordering::Relaxed))),
        ..Default::default()
    })
    .unwrap()
}

fn make_cold_page(tag: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| tag.wrapping_add((i % 251) as u8))
        .collect()
}

fn store_cold_fixture(
    store: &NvmePrefixStore,
    tokens: Vec<i32>,
    hot_tag: u8,
    pages: Vec<Vec<u8>>,
    existing_hashes: Vec<PrefixHash>,
) -> ColdBoxDirectory {
    let total_cold = existing_hashes.len() + pages.len();
    let page_bytes = pages.first().map_or(256, Vec::len) as u32;
    let dir = ColdBoxDirectory {
        num_kv_layers: 1,
        total_pages: (total_cold + 2) as u32,
        hot_sink_pages: 1,
        hot_tail_start_page: (total_cold + 1) as u32,
        hot_tail_pages: 1,
        cold_entries: (0..total_cold).map(|i| (0u16, (i + 1) as u32)).collect(),
        dc_box_summary: vec![hot_tag; 32],
    };
    let mut meta = DiskCheckpointMeta::new("cold-fp", tokens, 64);
    meta.has_next_token = true;
    meta.next_token = 77;
    let extents = ColdExtentPayload {
        box_payload: dir.encode(),
        cold_kv_page_bytes: page_bytes,
        cold_kv_page_count: total_cold as u32,
        existing_cold_kv_hashes: existing_hashes,
        cold_kv_pages: pages,
    };
    store.store_cold_async(meta, Some(Arc::new(vec![hot_tag; 64])), 64, None, extents);
    store.flush();
    dir
}

#[test]
fn cold_session_extents_roundtrip_restart_and_mount_guard_blocks_gc_until_drop() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let clock = Arc::new(AtomicI64::new(1000));
    let store = open_with_clock(dir, u64::MAX, 60, Arc::clone(&clock));
    let tokens: Vec<i32> = (10..42).collect();
    let p0 = make_cold_page(0x11, 256);
    let p1 = make_cold_page(0x22, 256);
    let p2 = make_cold_page(0x33, 256);
    let expected_dir = store_cold_fixture(
        &store,
        tokens.clone(),
        0xA5,
        vec![p0.clone(), p1.clone(), p2.clone()],
        Vec::new(),
    );

    let meta = store
        .find_longest_prefix("cold-fp", &tokens, &[], false, false, 0, 0)
        .unwrap();
    assert!(meta.has_cold_extents());
    assert!(meta.checkpoint_gen >= 1);
    assert_eq!(meta.box_block_hashes.len(), 1);
    assert_eq!(meta.cold_kv_block_hashes.len(), 3);
    let box_file = pool_path(dir, meta.box_block_hashes[0], "box");
    let cold0_file = pool_path(dir, meta.cold_kv_block_hashes[0], "blk");
    assert!(box_file.is_file());
    assert!(cold0_file.is_file());

    // Reopen store from disk: atomic v7 index preserves generation + extents cleanly.
    drop(store);
    let reopened = open_with_clock(dir, u64::MAX, 60, Arc::clone(&clock));
    let meta2 = reopened
        .find_longest_prefix("cold-fp", &tokens, &[], false, false, 0, 0)
        .unwrap();
    assert_eq!(meta2.checkpoint_gen, meta.checkpoint_gen);
    let mut hot_out = [0u8; 64];
    reopened.load_blob(&meta2, &mut hot_out, 64, None).unwrap();
    assert_eq!(hot_out, [0xA5; 64]);

    let guard = reopened.mount_cold_extents(&meta2).unwrap();
    let hash = meta2.hash.unwrap();
    assert!(reopened.is_checkpoint_mounted(hash));
    assert_eq!(reopened.mounted_checkpoint_count(), 1);
    assert_eq!(
        ColdBoxDirectory::decode(&guard.read_box_payload().unwrap()).unwrap(),
        expected_dir
    );
    assert_eq!(guard.read_cold_kv_block(0).unwrap(), p0);
    assert_eq!(guard.read_cold_kv_blocks(&[1, 2]).unwrap(), vec![p1, p2]);

    // Advance deterministic clock past TTL and invoke public `gc()` while mounted: MUST protect!
    clock.store(2000, Ordering::Relaxed);
    assert_eq!(reopened.gc(), 0);
    assert!(box_file.is_file());
    assert!(cold0_file.is_file());
    assert_eq!(guard.read_cold_kv_block(0).unwrap(), p0);

    // Drop the RAII guard and invoke `gc()`: checkpoint is now evicted and .box/.blk unlinked!
    drop(guard);
    assert!(!reopened.is_checkpoint_mounted(hash));
    assert_eq!(reopened.mounted_checkpoint_count(), 0);
    assert_eq!(reopened.gc(), 1);
    assert!(!box_file.exists());
    assert!(!cold0_file.exists());
}

#[test]
fn cold_session_turn2_reuses_existing_cold_extents_without_rewriting_blocks() {
    let tmp = tempfile::tempdir().unwrap();
    let clock = Arc::new(AtomicI64::new(1000));
    let store = open_with_clock(tmp.path(), u64::MAX, 3600, clock);
    let turn1_tokens: Vec<i32> = (1..25).collect();
    let p0 = make_cold_page(0x41, 256);
    let p1 = make_cold_page(0x42, 256);
    let p2 = make_cold_page(0x43, 256);
    store_cold_fixture(
        &store,
        turn1_tokens.clone(),
        0x10,
        vec![p0.clone(), p1.clone()],
        Vec::new(),
    );
    let m1 = store
        .find_longest_prefix("cold-fp", &turn1_tokens, &[], false, false, 0, 0)
        .unwrap();
    let written_after_t1 = store.blocks_written();
    assert_eq!(written_after_t1, 4); // 1 hot .blk + 1 .box + 2 cold .blk

    let guard1 = store.mount_cold_extents(&m1).unwrap();
    let mut turn2_tokens = turn1_tokens;
    turn2_tokens.extend(100..112);
    store_cold_fixture(
        &store,
        turn2_tokens.clone(),
        0x20,
        vec![p2.clone()],
        guard1.cold_kv_block_hashes().to_vec(),
    );
    let m2 = store
        .find_longest_prefix("cold-fp", &turn2_tokens, &[], false, false, 0, 0)
        .unwrap();
    assert!(m2.checkpoint_gen > m1.checkpoint_gen);
    // Only 3 new blocks written (1 hot .blk + 1 .box + 1 new cold .blk); 2 cold .blk deduped!
    assert_eq!(store.blocks_written() - written_after_t1, 3);
    assert_eq!(store.blocks_deduped(), 2);

    let guard2 = store.mount_cold_extents(&m2).unwrap();
    assert_eq!(
        guard2.read_cold_kv_blocks(&[0, 1, 2]).unwrap(),
        vec![p0, p1, p2]
    );
    drop(guard1);
    drop(guard2);
}
