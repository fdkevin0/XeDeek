//! Batched 4 KiB-aligned `O_DIRECT` + `io_uring` block pool I/O and `index.bin` v5 persistence.
//!
//! All raw `O_DIRECT` / `io_uring` unsafe operations stay quarantined inside
//! [`xedeek_cpu_moe::DirectBlockIo`], keeping `xedeek-engine` `#![forbid(unsafe_code)]`.

use crate::kv::error::KvError;
use crate::kv::nvme::format::{
    block_disk_bytes, decode_index, expected_block_payload_lens, fnv1a_64, BlockHeader, PrefixHash,
    BLOCK_HEADER_BYTES,
};
use crate::kv::nvme::index::NvmeIndex;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use xedeek_cpu_moe::{CpuMoeError, DirectBlockIo, DirectBlockRead, DirectBlockWrite};

pub(crate) fn index_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join("index.bin")
}

pub(crate) fn blocks_dir(cache_dir: &Path) -> PathBuf {
    cache_dir.join("blocks")
}

pub(crate) fn block_path_for_hash(cache_dir: &Path, block_hash: PrefixHash) -> PathBuf {
    blocks_dir(cache_dir)
        .join(block_hash.shard_prefix())
        .join(format!("{block_hash}.blk"))
}

pub(crate) fn cleanup_torn_files(cache_dir: &Path) {
    let _ = fs::remove_file(cache_dir.join("index.bin.tmp"));
    remove_matching_files_recursive(&blocks_dir(cache_dir), &|p| {
        p.extension().is_some_and(|e| e == "tmp")
    });
}

fn remove_matching_files_recursive(dir: &Path, pred: &dyn Fn(&Path) -> bool) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            remove_matching_files_recursive(&path, pred);
        } else if path.is_file() && pred(&path) {
            let _ = fs::remove_file(path);
        }
    }
}

pub(crate) fn load_index_from_disk(
    cache_dir: &Path,
    index_mutex: &Mutex<NvmeIndex>,
    persist_mutex: &Mutex<()>,
) {
    let idx_file = index_path(cache_dir);
    let mut pruned = false;

    if let Ok(raw) = fs::read(&idx_file) {
        if let Ok(decoded) = decode_index(&raw) {
            let mut idx = index_mutex.lock().unwrap_or_else(PoisonError::into_inner);
            for mut m in decoded {
                let Some(hash) = m.hash else {
                    pruned = true;
                    continue;
                };
                let Ok(state_bytes) = usize::try_from(m.state_bytes) else {
                    pruned = true;
                    continue;
                };
                let expected_aux_bytes = if m.has_aux {
                    usize::try_from(m.aux_elems)
                        .ok()
                        .and_then(|n| n.checked_mul(2))
                } else {
                    Some(0)
                };
                let Some(aux_bytes) = expected_aux_bytes else {
                    pruned = true;
                    continue;
                };
                let Ok(expected_lens) = expected_block_payload_lens(state_bytes, aux_bytes) else {
                    pruned = true;
                    continue;
                };
                if m.block_hashes.len() != expected_lens.len() {
                    pruned = true;
                    continue;
                }

                let mut block_disk_sizes = Vec::with_capacity(expected_lens.len());
                let mut all_valid = true;
                for (&bh, &payload_len) in m.block_hashes.iter().zip(expected_lens.iter()) {
                    let expected_file_bytes = block_disk_bytes(payload_len) as u64;
                    let bpath = block_path_for_hash(cache_dir, bh);
                    let Ok(fmeta) = fs::metadata(&bpath) else {
                        all_valid = false;
                        break;
                    };
                    if fmeta.len() != expected_file_bytes {
                        all_valid = false;
                        break;
                    }
                    block_disk_sizes.push(expected_file_bytes);
                }
                if !all_valid {
                    pruned = true;
                    continue;
                }

                m.payload_bytes = block_disk_sizes.iter().copied().sum();
                idx.insert_loaded(hash, m, &block_disk_sizes);
            }
        }
    }

    let mut orphans = Vec::new();
    collect_orphan_blocks(&blocks_dir(cache_dir), index_mutex, &mut orphans);
    for orphan in orphans {
        let _ = fs::remove_file(orphan);
    }

    if pruned {
        let _persist_guard = persist_mutex.lock().unwrap_or_else(PoisonError::into_inner);
        let snapshot = {
            let idx = index_mutex.lock().unwrap_or_else(PoisonError::into_inner);
            idx.encode_snapshot()
        };
        if xedeek_core::write_atomic(&idx_file, &snapshot).is_ok() {
            index_mutex
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .mark_clean();
        }
    }
}

fn collect_orphan_blocks(dir: &Path, index_mutex: &Mutex<NvmeIndex>, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_orphan_blocks(&path, index_mutex, out);
        } else if path.is_file() && path.extension().is_some_and(|e| e == "blk") {
            let keep = path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| PrefixHash::from_hex(s).ok())
                .is_some_and(|h| {
                    index_mutex
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .has_block(h)
                });
            if !keep {
                out.push(path);
            }
        }
    }
}

pub(crate) fn encode_block_file(block_hash: PrefixHash, payload: &[u8]) -> Vec<u8> {
    let total_file_bytes = block_disk_bytes(payload.len());
    let hdr = BlockHeader {
        payload_bytes: payload.len() as u32,
        total_file_bytes: total_file_bytes as u32,
        payload_checksum: fnv1a_64(payload),
        hash_bytes: block_hash.to_hex_bytes(),
    };
    let mut buf = vec![0u8; total_file_bytes];
    buf[..BLOCK_HEADER_BYTES].copy_from_slice(&hdr.encode());
    buf[BLOCK_HEADER_BYTES..BLOCK_HEADER_BYTES + payload.len()].copy_from_slice(payload);
    buf
}

pub(crate) fn write_blocks_direct(
    io: &mut DirectBlockIo,
    cache_dir: &Path,
    blocks: &[(PrefixHash, &[u8])],
) -> Result<(), KvError> {
    if blocks.is_empty() {
        return Ok(());
    }
    let mut encoded: Vec<(PathBuf, Vec<u8>)> = Vec::with_capacity(blocks.len());
    let mut dirs_to_sync: HashSet<PathBuf> = HashSet::new();
    for &(bh, payload) in blocks {
        let path = block_path_for_hash(cache_dir, bh);
        if let Some(parent) = path.parent() {
            dirs_to_sync.insert(parent.to_path_buf());
        }
        encoded.push((path, encode_block_file(bh, payload)));
    }

    let writes: Vec<DirectBlockWrite<'_>> = encoded
        .iter()
        .map(|(path, data)| DirectBlockWrite { path, data })
        .collect();
    io.write_blocks_batch(&writes).map_err(map_block_io_err)?;

    for dir in dirs_to_sync {
        fsync_dir_best_effort(&dir);
    }
    Ok(())
}

pub(crate) fn read_and_verify_blocks_direct(
    io: &mut DirectBlockIo,
    cache_dir: &Path,
    model_fingerprint: &str,
    reqs: &[(PrefixHash, usize)],
) -> Result<HashMap<PrefixHash, Vec<u8>>, KvError> {
    if reqs.is_empty() {
        return Ok(HashMap::new());
    }

    let mut seen: HashMap<PrefixHash, usize> = HashMap::with_capacity(reqs.len());
    let mut unique: Vec<(PrefixHash, usize, PathBuf, usize)> = Vec::with_capacity(reqs.len());
    for &(bh, payload_len) in reqs {
        if let Some(&prev_len) = seen.get(&bh) {
            if prev_len != payload_len {
                return Err(KvError::NvmeCorruptBlob(
                    "conflicting expected block payload length",
                ));
            }
            continue;
        }
        seen.insert(bh, payload_len);
        let path = block_path_for_hash(cache_dir, bh);
        let expected_file_bytes = block_disk_bytes(payload_len);
        unique.push((bh, payload_len, path, expected_file_bytes));
    }

    let reads: Vec<DirectBlockRead<'_>> = unique
        .iter()
        .map(|(_, _, path, expected_len)| DirectBlockRead {
            path,
            expected_len: *expected_len,
        })
        .collect();
    let mut raw_bufs: Vec<Vec<u8>> = vec![Vec::new(); reads.len()];
    io.read_blocks_batch(&reads, &mut raw_bufs)
        .map_err(map_block_io_err)?;

    let mut verified = HashMap::with_capacity(unique.len());
    for ((bh, expected_payload_len, _, expected_file_bytes), raw) in
        unique.into_iter().zip(raw_bufs)
    {
        if raw.len() != expected_file_bytes || raw.len() < BLOCK_HEADER_BYTES {
            return Err(KvError::NvmeCorruptBlob("block file size mismatch"));
        }
        let hdr = BlockHeader::decode(&raw[..BLOCK_HEADER_BYTES])?;
        if hdr.hash_bytes != bh.to_hex_bytes() {
            return Err(KvError::NvmeCorruptBlob("block hash header mismatch"));
        }
        if hdr.payload_bytes as usize != expected_payload_len
            || hdr.total_file_bytes as usize != expected_file_bytes
        {
            return Err(KvError::NvmeCorruptBlob("block payload size mismatch"));
        }
        let payload = &raw[BLOCK_HEADER_BYTES..BLOCK_HEADER_BYTES + expected_payload_len];
        if fnv1a_64(payload) != hdr.payload_checksum {
            return Err(KvError::NvmeCorruptBlob("block payload checksum mismatch"));
        }
        if PrefixHash::compute_block(model_fingerprint, payload) != bh {
            return Err(KvError::NvmeCorruptBlob("block content hash mismatch"));
        }
        verified.insert(bh, payload.to_vec());
    }
    Ok(verified)
}

pub(crate) fn map_block_io_err(err: CpuMoeError) -> KvError {
    match err {
        CpuMoeError::Io(io_err) if io_err.kind() == ErrorKind::UnexpectedEof => {
            KvError::NvmeCorruptBlob("truncated block file")
        }
        CpuMoeError::Io(io_err) => KvError::Io(io_err),
        CpuMoeError::InvalidArgument(msg) => KvError::NvmeCorruptBlob(msg),
        other => KvError::Io(std::io::Error::other(other.to_string())),
    }
}

pub(crate) fn fsync_dir_best_effort(dir: &Path) {
    if let Ok(dfd) = File::open(dir) {
        let _ = dfd.sync_all();
    }
}
