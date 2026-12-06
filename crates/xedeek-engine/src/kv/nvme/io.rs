//! Disk I/O helpers for atomic `.xck` and `index.bin` persistence.

use crate::kv::error::KvError;
use crate::kv::nvme::format::{
    checked_align_up_4k, checked_align_up_4k_u64, decode_index, BlobHeader, DiskCheckpointMeta,
    PrefixHash, BLOB_HEADER_BYTES, BOUNCE_CHUNK_BYTES, DIRECT_IO_ALIGN,
};
use crate::kv::nvme::index::NvmeIndex;
#[cfg(target_os = "linux")]
use rustix::fs::{fadvise, Advice};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

pub(crate) fn index_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join("index.bin")
}

pub(crate) fn blobs_dir(cache_dir: &Path) -> PathBuf {
    cache_dir.join("blobs")
}

pub(crate) fn blob_path_for_hash(cache_dir: &Path, hash: PrefixHash) -> PathBuf {
    blobs_dir(cache_dir)
        .join(hash.shard_prefix())
        .join(format!("{hash}.xck"))
}

pub(crate) fn cleanup_torn_files(cache_dir: &Path) {
    let _ = fs::remove_file(cache_dir.join("index.bin.tmp"));
    remove_matching_files_recursive(&blobs_dir(cache_dir), &|p| {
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
                let bpath = blob_path_for_hash(cache_dir, hash);
                let Ok(meta) = fs::metadata(&bpath) else {
                    pruned = true;
                    continue;
                };
                let actual_size = meta.len();
                let expected_aux_bytes = if m.has_aux {
                    m.aux_elems.checked_mul(2)
                } else {
                    Some(0)
                };
                let expected_size = expected_aux_bytes
                    .and_then(|aux| {
                        (BLOB_HEADER_BYTES as u64)
                            .checked_add(m.state_bytes)?
                            .checked_add(aux)
                    })
                    .and_then(checked_align_up_4k_u64);
                if actual_size < BLOB_HEADER_BYTES as u64
                    || !actual_size.is_multiple_of(DIRECT_IO_ALIGN as u64)
                    || expected_size != Some(actual_size)
                {
                    let _ = fs::remove_file(&bpath);
                    pruned = true;
                    continue;
                }
                m.payload_bytes = actual_size;
                idx.insert_loaded(hash, m);
            }
        }
    }

    let mut orphans = Vec::new();
    collect_orphan_blobs(&blobs_dir(cache_dir), index_mutex, &mut orphans);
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

fn collect_orphan_blobs(dir: &Path, index_mutex: &Mutex<NvmeIndex>, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_orphan_blobs(&path, index_mutex, out);
        } else if path.is_file() && path.extension().is_some_and(|e| e == "xck") {
            let keep = path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| PrefixHash::from_hex(s).ok())
                .is_some_and(|h| {
                    index_mutex
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .contains(h)
                });
            if !keep {
                out.push(path);
            }
        }
    }
}

pub(crate) fn write_blob_tmp(
    tmp_path: &Path,
    hash: PrefixHash,
    state_slab: Option<&Arc<Vec<u8>>>,
    state_bytes: usize,
    aux_hidden: Option<&Arc<[u16]>>,
    total_file_bytes: usize,
    aux_bytes: usize,
) -> std::io::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(tmp_path)?;

    let hdr = BlobHeader {
        state_bytes: state_bytes as u64,
        aux_bytes: aux_bytes as u64,
        total_file_bytes: total_file_bytes as u64,
        hash_bytes: hash.to_hex_bytes(),
    };
    file.write_all(&hdr.encode())?;

    let state_slice = state_slab.map_or(&[][..], |s| s.as_slice());
    let avail_state = state_slice.len().min(state_bytes);
    if avail_state > 0 {
        file.write_all(&state_slice[..avail_state])?;
    }
    if avail_state < state_bytes {
        write_zeroes(&mut file, state_bytes - avail_state)?;
    }
    if let Some(aux) = aux_hidden {
        write_u16_le_slice(&mut file, aux)?;
    }

    let used = BLOB_HEADER_BYTES
        .saturating_add(state_bytes)
        .saturating_add(aux_bytes);
    let padding = total_file_bytes.saturating_sub(used);
    if padding > 0 {
        write_zeroes(&mut file, padding)?;
    }
    file.sync_data()?;
    // Drop written `.xck` pages from Linux page cache so L3 writes don't evict resident weight mmaps.
    #[cfg(target_os = "linux")]
    let _ = fadvise(&file, 0, None, Advice::DontNeed);
    Ok(())
}

pub(crate) fn read_blob_from_disk(
    cache_dir: &Path,
    meta: &DiskCheckpointMeta,
    hash: PrefixHash,
    dst_state: &mut [u8],
    state_bytes: usize,
    mut dst_aux: Option<&mut [u16]>,
) -> Result<(), KvError> {
    let path = blob_path_for_hash(cache_dir, hash);
    let mut file = File::open(&path)?;

    let mut hdr_buf = [0u8; BLOB_HEADER_BYTES];
    file.read_exact(&mut hdr_buf)?;
    let hdr = BlobHeader::decode(&hdr_buf)?;
    if hdr.hash_bytes != hash.to_hex_bytes() {
        return Err(KvError::NvmeCorruptBlob("blob hash header mismatch"));
    }

    let file_state_bytes = usize::try_from(hdr.state_bytes)
        .map_err(|_| KvError::NvmeSizeMismatch("blob state_bytes overflows usize"))?;
    let file_aux_bytes = usize::try_from(hdr.aux_bytes)
        .map_err(|_| KvError::NvmeSizeMismatch("blob aux_bytes overflows usize"))?;
    let expected_aux_bytes = if meta.has_aux {
        usize::try_from(meta.aux_elems)
            .ok()
            .and_then(|n| n.checked_mul(2))
            .ok_or(KvError::NvmeSizeMismatch(
                "blob expected aux_bytes overflow",
            ))?
    } else {
        0
    };
    let expected_total_bytes = BLOB_HEADER_BYTES
        .checked_add(file_state_bytes)
        .and_then(|v| v.checked_add(file_aux_bytes))
        .and_then(checked_align_up_4k)
        .ok_or(KvError::NvmeCorruptBlob(
            "blob total size arithmetic overflow",
        ))?;

    let file_len = file.metadata()?.len();
    if hdr.state_bytes != meta.state_bytes
        || file_state_bytes > state_bytes
        || file_state_bytes > dst_state.len()
        || file_aux_bytes != expected_aux_bytes
        || hdr.total_file_bytes != expected_total_bytes as u64
        || file_len < hdr.total_file_bytes
    {
        return Err(KvError::NvmeSizeMismatch(
            "blob payload or file size mismatch",
        ));
    }

    if let Some(aux_slice) = dst_aux.as_ref() {
        if aux_slice.len().saturating_mul(2) != file_aux_bytes {
            return Err(KvError::NvmeSizeMismatch(
                "aux destination slice length mismatch",
            ));
        }
    }

    file.seek(SeekFrom::Start(BLOB_HEADER_BYTES as u64))?;
    if file_state_bytes > 0 {
        file.read_exact(&mut dst_state[..file_state_bytes])?;
    }
    if let Some(aux_slice) = dst_aux.as_mut() {
        if file_aux_bytes > 0 {
            read_u16_le_slice(&mut file, aux_slice)?;
        }
    }
    Ok(())
}

fn write_zeroes(file: &mut File, mut remaining: usize) -> std::io::Result<()> {
    const ZERO_CHUNK: usize = 65_536;
    static ZERO_BUF: [u8; ZERO_CHUNK] = [0u8; ZERO_CHUNK];
    while remaining > 0 {
        let n = remaining.min(ZERO_CHUNK);
        file.write_all(&ZERO_BUF[..n])?;
        remaining -= n;
    }
    Ok(())
}

fn write_u16_le_slice(file: &mut File, data: &[u16]) -> std::io::Result<()> {
    let chunk_elems = BOUNCE_CHUNK_BYTES / 2;
    let mut buf = Vec::with_capacity(data.len().min(chunk_elems) * 2);
    for chunk in data.chunks(chunk_elems) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        file.write_all(&buf)?;
    }
    Ok(())
}

pub(crate) fn read_u16_le_slice(file: &mut File, dst: &mut [u16]) -> std::io::Result<()> {
    let chunk_elems = BOUNCE_CHUNK_BYTES / 2;
    let mut buf = vec![0u8; dst.len().min(chunk_elems) * 2];
    for chunk in dst.chunks_mut(chunk_elems) {
        let byte_len = chunk.len() * 2;
        file.read_exact(&mut buf[..byte_len])?;
        for (out, &bytes) in chunk.iter_mut().zip(buf[..byte_len].as_chunks::<2>().0) {
            *out = u16::from_le_bytes(bytes);
        }
    }
    Ok(())
}

pub(crate) fn fsync_dir_best_effort(dir: &Path) {
    if let Ok(dfd) = File::open(dir) {
        let _ = dfd.sync_all();
    }
}
