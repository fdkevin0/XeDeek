//! Post-link `XZFB` v1 fat-binary ELF trailer for embedding `XZBP` v2 kernel packs.
//!
//! Binary layout:
//! `[stripped ELF (0..trailer_start)][XZBP v2 slice 0..K][TOC: K * 72B entries][64B Footer at EOF]`
//!
//! TOC entry (72 bytes, little-endian, 8-byte aligned `u64` fields, sorted by `(slice_kind, device_arch)`):
//! - `[0..16]` `device_arch: [u8; 16]` (NUL-padded UTF-8)
//! - `[16]` `slice_kind: u8` (`0` = `AotZebin`, `1` = `SpirvIl`)
//! - `[17..24]` reserved zeros (`[0u8; 7]`)
//! - `[24..32]` `slice_offset: u64`
//! - `[32..40]` `slice_len: u64`
//! - `[40..72]` `slice_sha256: [u8; 32]`
//!
//! Fixed 64-byte Footer at EOF (`[file_len - 64..file_len]`):
//! - `[0..4]` magic `b"XZFB"`
//! - `[4..8]` version `u32(1)`
//! - `[8..16]` `toc_offset: u64`
//! - `[16..20]` `toc_len: u32` (`entry_count * 72`)
//! - `[20..24]` `entry_count: u32`
//! - `[24..56]` `abi_sha256: [u8; 32]`
//! - `[56..64]` `trailer_start: u64` (exact original ELF byte length for O(1) `--replace`)

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::{L0Error, L0Result};
use crate::pack::unit::{EXPECTED_KERNEL_ABI_SHA256, EXPECTED_KERNEL_ABI_SHA256_HEX};
use crate::pack::zebin_pack::{
    encode_device_arch, parse_device_arch, read_le_u32, KernelPack, PackPayloadKind, SpirvPack,
    ZebinPack, DEFAULT_DEVICE_ARCH, MAX_UNCOMPRESSED_PAYLOAD_LEN, SPIRV_DEVICE_ARCH,
    ZEBIN_PACK_HEADER_LEN,
};

/// Magic bytes identifying an `XZFB` post-link fat-binary trailer footer at EOF.
pub const FAT_BINARY_MAGIC: [u8; 4] = *b"XZFB";
/// Current `XZFB` trailer format version.
pub const FAT_BINARY_VERSION: u32 = 1;
/// Fixed EOF footer length in bytes.
pub const FAT_BINARY_FOOTER_LEN: usize = 64;
/// Fixed TOC entry length in bytes (8-byte aligned `u64` fields).
pub(crate) const FAT_BINARY_TOC_ENTRY_LEN: usize = 72;

const ELF_MAGIC: [u8; 4] = *b"\x7fELF";
const MAX_FAT_ENTRIES: u32 = 64;

/// One TOC record describing an embedded `XZBP` v2 slice inside an `XZFB` trailer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FatBinaryEntry {
    /// Target GPU architecture tag (e.g. `"acm-g10"`, `"bmg-g21"`, `"spir64"`).
    pub device_arch: String,
    /// Embedded slice payload kind (`AotZebin` or `SpirvIl`).
    pub slice_kind: PackPayloadKind,
    /// Absolute byte offset of the embedded `XZBP` v2 slice from the start of the ELF file.
    pub slice_offset: u64,
    /// Exact byte length of the embedded `XZBP` v2 slice.
    pub slice_len: u64,
    /// SHA-256 digest of the embedded `XZBP` v2 slice bytes.
    pub slice_sha256: [u8; 32],
}

/// Parsed `XZFB` v1 footer and table of contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FatBinaryTrailer {
    /// Trailer version (`1`).
    pub version: u32,
    /// Exact byte offset where the trailer begins (original ELF length).
    pub trailer_start: u64,
    /// Absolute byte offset of the TOC table.
    pub toc_offset: u64,
    /// Compile-time kernel ABI SHA-256 shared by all embedded slices.
    pub abi_sha256: [u8; 32],
    /// Sorted TOC entries.
    pub entries: Vec<FatBinaryEntry>,
}

/// Summary returned after embedding `XZBP` v2 slices into an ELF executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FatBinaryEmbedReport {
    /// Original stripped ELF byte length (`trailer_start`).
    pub base_elf_len: u64,
    /// Final output fat-binary file size in bytes.
    pub total_len: u64,
    /// Embedded TOC entries written and verified.
    pub entries: Vec<FatBinaryEntry>,
    /// Shared kernel ABI SHA-256 stamped in the footer.
    pub abi_sha256: [u8; 32],
}

/// Fast `pread` probe returning `true` iff `path` is a regular file ending with an `XZFB` magic footer.
///
/// Only checks footer magic for Tier 2 discovery routing; full structural, ABI, and SHA-256
/// verification happens fail-closed during [`read_embedded_pack`].
#[must_use]
pub fn has_embedded_trailer(path: &Path) -> bool {
    let Ok((file, file_len)) = open_regular_file(path) else {
        return false;
    };
    if file_len < FAT_BINARY_FOOTER_LEN as u64 {
        return false;
    }
    let mut magic = [0u8; 4];
    let footer_offset = file_len - FAT_BINARY_FOOTER_LEN as u64;
    read_exact_at(&file, &mut magic, footer_offset).is_ok() && magic == FAT_BINARY_MAGIC
}

/// Parse an `XZFB` trailer footer and TOC without enforcing `abi_sha256 == EXPECTED_KERNEL_ABI_SHA256`.
///
/// Returns `Ok(None)` if `path` does not exist, is not a regular file, is shorter than 64 bytes,
/// or does not end with `b"XZFB"`. Returns `Err` if the `b"XZFB"` magic is present but the footer
/// or TOC is truncated, corrupt, or non-canonical.
pub fn inspect_trailer(path: &Path) -> L0Result<Option<FatBinaryTrailer>> {
    read_trailer(path, false)
}

/// Strictly verify an `XZFB` trailer: footer, `EXPECTED_KERNEL_ABI_SHA256`, TOC, every slice's
/// SHA-256, and every `AotZebin` / `SpirvIl` slice's `XZBP` v2 payload integrity and decompression.
pub fn verify_trailer(path: &Path) -> L0Result<FatBinaryTrailer> {
    let Some(trailer) = read_trailer(path, true)? else {
        return Err(L0Error::Zebin(format!(
            "`{}` does not contain an XZFB trailer",
            path.display()
        )));
    };
    let (file, _) = open_regular_file(path)?;
    for entry in &trailer.entries {
        let slice_bytes = read_verified_slice_bytes(&file, entry)?;
        let pack = KernelPack::from_bytes(&slice_bytes)?;
        verify_slice_matches_entry(
            entry,
            pack.device_arch(),
            pack.payload_kind(),
            pack.abi_sha256(),
            &trailer.abi_sha256,
        )?;
    }
    Ok(trailer)
}

/// Read and strictly verify the best matching embedded [`KernelPack`] (`AotZebin` preferred for
/// `expected_arch`, falling back to `SpirvIl` when no matching AOT slice is present) via `pread`.
///
/// Returns `Ok(None)` when `path` is not a regular file or has no `XZFB` footer magic.
/// Returns `Err` fail-closed when the `XZFB` footer magic matches but the trailer is corrupt,
/// ABI-mismatched, hash-tampered, or contains neither a matching AOT slice nor a `SpirvIl` fallback.
pub fn read_embedded_kernel_pack(
    path: &Path,
    expected_arch: Option<&str>,
) -> L0Result<Option<KernelPack>> {
    let Some(trailer) = read_trailer(path, true)? else {
        return Ok(None);
    };
    let aot_match = expected_arch.and_then(|arch| {
        trailer
            .entries
            .iter()
            .find(|e| e.slice_kind == PackPayloadKind::AotZebin && e.device_arch == arch)
    });
    let entry = aot_match
        .or_else(|| {
            trailer
                .entries
                .iter()
                .find(|e| {
                    e.slice_kind == PackPayloadKind::SpirvIl && e.device_arch == SPIRV_DEVICE_ARCH
                })
                .or_else(|| {
                    trailer
                        .entries
                        .iter()
                        .find(|e| e.slice_kind == PackPayloadKind::SpirvIl)
                })
        })
        .ok_or_else(|| {
            let available: Vec<String> = trailer
                .entries
                .iter()
                .map(|e| format!("{}:{}", e.device_arch, e.slice_kind.as_str()))
                .collect();
            L0Error::Zebin(format!(
                "embedded XZFB trailer has no matching AOT slice for arch `{}` and no SPIR-V fallback (available: [{}])",
                expected_arch.unwrap_or("<unknown>"),
                available.join(", ")
            ))
        })?;

    let (file, _) = open_regular_file(path)?;
    let slice_bytes = read_verified_slice_bytes(&file, entry)?;
    let pack = match entry.slice_kind {
        PackPayloadKind::AotZebin => KernelPack::Aot(ZebinPack::from_bytes(&slice_bytes)?),
        PackPayloadKind::SpirvIl => KernelPack::Spirv(SpirvPack::from_bytes(&slice_bytes)?),
    };
    verify_slice_matches_entry(
        entry,
        pack.device_arch(),
        pack.payload_kind(),
        pack.abi_sha256(),
        &trailer.abi_sha256,
    )?;
    Ok(Some(pack))
}

/// Read and strictly verify the embedded `AotZebin` [`ZebinPack`] matching `expected_arch` from
/// `path` via `pread` (zero `unsafe`, read-only filesystem safe).
///
/// Returns `Ok(None)` when `path` is not a regular file or has no `XZFB` footer magic.
/// Returns `Err` fail-closed when the `XZFB` footer magic matches but the trailer is corrupt,
/// ABI-mismatched, hash-tampered, or missing an `AotZebin` slice for the requested architecture.
pub fn read_embedded_pack(path: &Path, expected_arch: Option<&str>) -> L0Result<Option<ZebinPack>> {
    let Some(trailer) = read_trailer(path, true)? else {
        return Ok(None);
    };
    let target_arch = expected_arch.unwrap_or(DEFAULT_DEVICE_ARCH);
    let entry = trailer
        .entries
        .iter()
        .find(|e| e.slice_kind == PackPayloadKind::AotZebin && e.device_arch == target_arch)
        .ok_or_else(|| {
            let available: Vec<&str> = trailer
                .entries
                .iter()
                .filter(|e| e.slice_kind == PackPayloadKind::AotZebin)
                .map(|e| e.device_arch.as_str())
                .collect();
            L0Error::Zebin(format!(
                "embedded XZFB trailer has no AOT slice for arch `{target_arch}` (available: [{}])",
                available.join(", ")
            ))
        })?;

    let (file, _) = open_regular_file(path)?;
    let slice_bytes = read_verified_slice_bytes(&file, entry)?;
    let pack = ZebinPack::from_bytes(&slice_bytes)?;
    verify_slice_matches_entry(
        entry,
        pack.device_arch(),
        pack.payload_kind(),
        pack.abi_sha256(),
        &trailer.abi_sha256,
    )?;
    Ok(Some(pack))
}

/// Atomically embed one or more verified `XZBP` v2 kernel packs as an `XZFB` v1 post-link ELF
/// trailer into `elf_path`, writing the output to `out_path` (which may equal `elf_path`).
///
/// Rejects binaries that already carry an `XZFB` trailer unless `replace == true`, in which case
/// the input is truncated cleanly back to its original `trailer_start` before re-embedding.
pub fn embed_packs(
    elf_path: &Path,
    out_path: &Path,
    pack_paths: &[PathBuf],
    replace: bool,
) -> L0Result<FatBinaryEmbedReport> {
    if pack_paths.is_empty() {
        return Err(L0Error::InvalidArgument(
            "embed requires at least one --pack <path>".into(),
        ));
    }

    let elf_meta = fs::metadata(elf_path)?;
    let elf_bytes = fs::read(elf_path)?;
    if elf_bytes.len() < ELF_MAGIC.len() || elf_bytes[0..4] != ELF_MAGIC {
        return Err(L0Error::Zebin(format!(
            "`{}` is not an ELF binary (missing \\x7fELF header)",
            elf_path.display()
        )));
    }

    let base_elf = resolve_base_elf_slice(elf_path, &elf_bytes, replace)?;
    let sorted_slices = load_and_validate_slices(pack_paths)?;
    let trailer_start = base_elf.len() as u64;

    let mut entries = Vec::with_capacity(sorted_slices.len());
    let mut cursor = trailer_start;
    for (slice_kind, device_arch, bytes, slice_sha256) in &sorted_slices {
        let slice_len = bytes.len() as u64;
        entries.push(FatBinaryEntry {
            device_arch: device_arch.clone(),
            slice_kind: *slice_kind,
            slice_offset: cursor,
            slice_len,
            slice_sha256: *slice_sha256,
        });
        cursor = cursor
            .checked_add(slice_len)
            .ok_or_else(|| L0Error::Zebin("fat binary offset overflow".into()))?;
    }

    let toc_offset = cursor;
    let toc_bytes = encode_toc(&entries)?;
    let footer_bytes = encode_footer(
        toc_offset,
        toc_bytes.len(),
        entries.len(),
        &EXPECTED_KERNEL_ABI_SHA256,
        trailer_start,
    )?;

    let total_len = write_fat_binary_atomic(
        out_path,
        &elf_meta,
        base_elf,
        &sorted_slices,
        &toc_bytes,
        &footer_bytes,
    )?;

    let verified = verify_trailer(out_path)?;
    if verified.entries != entries {
        return Err(L0Error::Zebin(
            "post-embed pread self-verification TOC mismatch".into(),
        ));
    }

    Ok(FatBinaryEmbedReport {
        base_elf_len: trailer_start,
        total_len,
        entries,
        abi_sha256: EXPECTED_KERNEL_ABI_SHA256,
    })
}

fn resolve_base_elf_slice<'a>(
    elf_path: &Path,
    elf_bytes: &'a [u8],
    replace: bool,
) -> L0Result<&'a [u8]> {
    let Some(existing) = inspect_trailer(elf_path)? else {
        return Ok(elf_bytes);
    };
    if !replace {
        return Err(L0Error::Zebin(format!(
            "`{}` already contains an XZFB trailer (pass --replace to overwrite)",
            elf_path.display()
        )));
    }
    let cut = usize::try_from(existing.trailer_start)
        .map_err(|_| L0Error::Zebin("existing trailer_start exceeds usize".into()))?;
    if cut < ELF_MAGIC.len() || cut >= elf_bytes.len() {
        return Err(L0Error::Zebin(format!(
            "invalid existing trailer_start {cut} for file length {}",
            elf_bytes.len()
        )));
    }
    Ok(&elf_bytes[..cut])
}

type ValidatedSlice = (PackPayloadKind, String, Vec<u8>, [u8; 32]);

fn load_and_validate_slices(pack_paths: &[PathBuf]) -> L0Result<Vec<ValidatedSlice>> {
    let mut by_key: BTreeMap<(PackPayloadKind, String), (Vec<u8>, [u8; 32])> = BTreeMap::new();
    for path in pack_paths {
        let raw = fs::read(path)?;
        let pack = KernelPack::from_bytes(&raw)?;
        let key = (pack.payload_kind(), pack.device_arch().to_owned());
        if by_key.contains_key(&key) {
            return Err(L0Error::InvalidArgument(format!(
                "duplicate embedded pack slice for ({}, `{}`)",
                key.0.as_str(),
                key.1
            )));
        }
        let sha256: [u8; 32] = Sha256::digest(&raw).into();
        by_key.insert(key, (raw, sha256));
    }
    Ok(by_key
        .into_iter()
        .map(|((kind, arch), (raw, sha))| (kind, arch, raw, sha))
        .collect())
}

fn write_fat_binary_atomic(
    out_path: &Path,
    src_meta: &fs::Metadata,
    base_elf: &[u8],
    slices: &[ValidatedSlice],
    toc_bytes: &[u8],
    footer_bytes: &[u8; FAT_BINARY_FOOTER_LEN],
) -> L0Result<u64> {
    let parent = match out_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let mut tmp = xedeek_core::AtomicTempFile::new_in(parent, ".xedeek-fb-", ".tmp")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tmp.set_mode(src_meta.permissions().mode() & 0o7777)?;
    }
    #[cfg(not(unix))]
    let _ = src_meta;

    tmp.write_all(base_elf)?;
    let mut total = base_elf.len() as u64;
    for (_, _, bytes, _) in slices {
        tmp.write_all(bytes)?;
        total += bytes.len() as u64;
    }
    tmp.write_all(toc_bytes)?;
    tmp.write_all(footer_bytes)?;
    total += toc_bytes.len() as u64 + footer_bytes.len() as u64;

    tmp.sync_data()?;
    tmp.persist(out_path)?;
    #[cfg(unix)]
    File::open(parent)?.sync_all()?;
    Ok(total)
}

fn encode_toc(entries: &[FatBinaryEntry]) -> L0Result<Vec<u8>> {
    let mut out = Vec::with_capacity(entries.len() * FAT_BINARY_TOC_ENTRY_LEN);
    for entry in entries {
        out.extend_from_slice(&encode_device_arch(&entry.device_arch)?);
        out.push(entry.slice_kind as u8);
        out.extend_from_slice(&[0u8; 7]);
        out.extend_from_slice(&entry.slice_offset.to_le_bytes());
        out.extend_from_slice(&entry.slice_len.to_le_bytes());
        out.extend_from_slice(&entry.slice_sha256);
    }
    Ok(out)
}

fn encode_footer(
    toc_offset: u64,
    toc_len: usize,
    entry_count: usize,
    abi_sha256: &[u8; 32],
    trailer_start: u64,
) -> L0Result<[u8; FAT_BINARY_FOOTER_LEN]> {
    let toc_len_u32 =
        u32::try_from(toc_len).map_err(|_| L0Error::Zebin("XZFB toc_len overflow".into()))?;
    let entry_count_u32 = u32::try_from(entry_count)
        .map_err(|_| L0Error::Zebin("XZFB entry_count overflow".into()))?;
    let mut buf = [0u8; FAT_BINARY_FOOTER_LEN];
    buf[0..4].copy_from_slice(&FAT_BINARY_MAGIC);
    buf[4..8].copy_from_slice(&FAT_BINARY_VERSION.to_le_bytes());
    buf[8..16].copy_from_slice(&toc_offset.to_le_bytes());
    buf[16..20].copy_from_slice(&toc_len_u32.to_le_bytes());
    buf[20..24].copy_from_slice(&entry_count_u32.to_le_bytes());
    buf[24..56].copy_from_slice(abi_sha256);
    buf[56..64].copy_from_slice(&trailer_start.to_le_bytes());
    Ok(buf)
}

fn read_trailer(path: &Path, verify_abi: bool) -> L0Result<Option<FatBinaryTrailer>> {
    let (file, file_len) = match open_regular_file(path) {
        Ok(pair) => pair,
        Err(L0Error::Io(e))
            if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::IsADirectory) =>
        {
            return Ok(None);
        }
        Err(L0Error::Zebin(_)) => return Ok(None),
        Err(err) => return Err(err),
    };
    if file_len < FAT_BINARY_FOOTER_LEN as u64 {
        return Ok(None);
    }

    let footer_offset = file_len - FAT_BINARY_FOOTER_LEN as u64;
    let mut footer = [0u8; FAT_BINARY_FOOTER_LEN];
    read_exact_at(&file, &mut footer, footer_offset)?;
    if footer[0..4] != FAT_BINARY_MAGIC {
        return Ok(None);
    }

    let version = read_le_u32(&footer[4..8]);
    if version != FAT_BINARY_VERSION {
        return Err(L0Error::Zebin(format!(
            "unsupported XZFB trailer version {version} (expected {FAT_BINARY_VERSION})"
        )));
    }
    let toc_offset = read_le_u64(&footer[8..16]);
    let toc_len = read_le_u32(&footer[16..20]);
    let entry_count = read_le_u32(&footer[20..24]);
    let abi_sha256: [u8; 32] = footer[24..56].try_into().expect("32-byte abi_sha256");
    let trailer_start = read_le_u64(&footer[56..64]);

    if entry_count == 0 || entry_count > MAX_FAT_ENTRIES {
        return Err(L0Error::Zebin(format!(
            "invalid XZFB entry_count {entry_count} (expected 1..={MAX_FAT_ENTRIES})"
        )));
    }
    let expected_toc_len = entry_count
        .checked_mul(FAT_BINARY_TOC_ENTRY_LEN as u32)
        .ok_or_else(|| L0Error::Zebin("XZFB toc_len overflow".into()))?;
    if toc_len != expected_toc_len {
        return Err(L0Error::Zebin(format!(
            "corrupt XZFB toc_len {toc_len} (expected {expected_toc_len})"
        )));
    }
    if toc_offset.checked_add(u64::from(toc_len)) != Some(footer_offset) {
        return Err(L0Error::Zebin(format!(
            "corrupt XZFB toc_offset {toc_offset} + toc_len {toc_len} != footer_offset {footer_offset}"
        )));
    }
    if trailer_start < ELF_MAGIC.len() as u64 || trailer_start > toc_offset {
        return Err(L0Error::Zebin(format!(
            "corrupt XZFB trailer_start {trailer_start} (toc_offset={toc_offset})"
        )));
    }
    if verify_abi && abi_sha256 != EXPECTED_KERNEL_ABI_SHA256 {
        return Err(L0Error::Zebin(format!(
            "embedded XZFB kernel ABI SHA-256 mismatch: binary={} expected={}",
            xedeek_core::hex_encode(&abi_sha256[..8]),
            &EXPECTED_KERNEL_ABI_SHA256_HEX[..16],
        )));
    }

    let mut toc_buf = vec![0u8; toc_len as usize];
    read_exact_at(&file, &mut toc_buf, toc_offset)?;
    let entries = parse_toc(&toc_buf, entry_count as usize, trailer_start, toc_offset)?;

    Ok(Some(FatBinaryTrailer {
        version,
        trailer_start,
        toc_offset,
        abi_sha256,
        entries,
    }))
}

fn parse_toc(
    toc_buf: &[u8],
    entry_count: usize,
    trailer_start: u64,
    toc_offset: u64,
) -> L0Result<Vec<FatBinaryEntry>> {
    let mut entries = Vec::with_capacity(entry_count);
    let mut cursor = trailer_start;
    let mut prev_key: Option<(PackPayloadKind, String)> = None;

    for chunk in toc_buf.as_chunks::<FAT_BINARY_TOC_ENTRY_LEN>().0 {
        let device_arch = parse_device_arch(&chunk[0..16])?;
        let slice_kind = PackPayloadKind::from_u8(chunk[16])?;
        if chunk[17..24] != [0u8; 7] {
            return Err(L0Error::Zebin(
                "non-zero reserved bytes in XZFB TOC entry".into(),
            ));
        }
        let slice_offset = read_le_u64(&chunk[24..32]);
        let slice_len = read_le_u64(&chunk[32..40]);
        let slice_sha256: [u8; 32] = chunk[40..72].try_into().expect("32-byte slice_sha256");

        if slice_len < ZEBIN_PACK_HEADER_LEN as u64
            || slice_len > (MAX_UNCOMPRESSED_PAYLOAD_LEN + ZEBIN_PACK_HEADER_LEN) as u64
        {
            return Err(L0Error::Zebin(format!(
                "invalid XZFB slice_len {slice_len} for `{device_arch}`"
            )));
        }
        if slice_offset != cursor {
            return Err(L0Error::Zebin(format!(
                "non-contiguous XZFB slice offset {slice_offset} (expected {cursor})"
            )));
        }
        let slice_end = slice_offset
            .checked_add(slice_len)
            .ok_or_else(|| L0Error::Zebin("XZFB slice offset overflow".into()))?;
        if slice_end > toc_offset {
            return Err(L0Error::Zebin(format!(
                "XZFB slice `{device_arch}` extends past toc_offset ({slice_end} > {toc_offset})"
            )));
        }
        let key = (slice_kind, device_arch.clone());
        if let Some(ref prev) = prev_key {
            if key <= *prev {
                return Err(L0Error::Zebin(
                    "XZFB TOC entries must be strictly sorted and unique".into(),
                ));
            }
        }
        prev_key = Some(key);
        cursor = slice_end;
        entries.push(FatBinaryEntry {
            device_arch,
            slice_kind,
            slice_offset,
            slice_len,
            slice_sha256,
        });
    }

    if cursor != toc_offset {
        return Err(L0Error::Zebin(format!(
            "unexpected gap between XZFB slices and TOC ({cursor} != {toc_offset})"
        )));
    }
    Ok(entries)
}

fn read_verified_slice_bytes(file: &File, entry: &FatBinaryEntry) -> L0Result<Vec<u8>> {
    let len = usize::try_from(entry.slice_len)
        .map_err(|_| L0Error::Zebin("XZFB slice length exceeds usize".into()))?;
    let mut buf = vec![0u8; len];
    read_exact_at(file, &mut buf, entry.slice_offset)?;
    let actual_sha256: [u8; 32] = Sha256::digest(&buf).into();
    if actual_sha256 != entry.slice_sha256 {
        return Err(L0Error::Zebin(format!(
            "XZFB slice SHA-256 mismatch for `{}` (corrupted or tampered binary)",
            entry.device_arch
        )));
    }
    Ok(buf)
}

fn verify_slice_matches_entry(
    entry: &FatBinaryEntry,
    pack_arch: &str,
    pack_kind: PackPayloadKind,
    pack_abi: &[u8; 32],
    footer_abi: &[u8; 32],
) -> L0Result<()> {
    if pack_arch != entry.device_arch || pack_kind != entry.slice_kind {
        return Err(L0Error::Zebin(format!(
            "XZFB TOC metadata mismatch: toc=({}, `{}`) slice=({}, `{pack_arch}`)",
            entry.slice_kind.as_str(),
            entry.device_arch,
            pack_kind.as_str()
        )));
    }
    if pack_abi != footer_abi {
        return Err(L0Error::Zebin(format!(
            "XZFB slice `{}` ABI SHA-256 does not match trailer footer",
            entry.device_arch
        )));
    }
    Ok(())
}

fn open_regular_file(path: &Path) -> L0Result<(File, u64)> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(L0Error::Zebin("path is not a regular file".into()));
    }
    Ok((file, meta.len()))
}

fn read_le_u64(slice: &[u8]) -> u64 {
    u64::from_le_bytes(slice.try_into().expect("8-byte u64 slice"))
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut handle = file.try_clone()?;
    handle.seek(SeekFrom::Start(offset))?;
    handle.read_exact(buf)
}
