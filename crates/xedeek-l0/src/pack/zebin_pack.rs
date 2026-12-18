//! Standalone deterministic `.zebin_pack` (`XZBP` v1) binary bundle format.
//!
//! Format (`XZBP` v1, little-endian):
//! `[0..4]` magic `b"XZBP"`, `[4..8]` version `u32(1)`, `[8..24]` 16-byte NUL-padded UTF-8
//! `device_arch`, `[24..28]` `unit_count`, `[28..32]` flags (`0`), `[32..64]` SHA-256 of `&bytes[64..]`,
//! followed by `unit_count` entries sorted by [`KernelUnit::id`].

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::{L0Error, L0Result};
pub use crate::unit::{
    pack_filename_for_arch, resolve_kernels_path, resolve_kernels_path_for_arch, KernelUnit,
    BMG_G21_PACK_FILENAME, DEFAULT_PACK_FILENAME,
};
use crate::zebin::{ZeExecutionEnv, ZeInfo, ZeKernelInfo, ZePayloadArg, ZebinBlob, ZebinBundle};

/// Magic bytes identifying an `xedeek-l0` `.zebin_pack` archive.
pub const ZEBIN_PACK_MAGIC: [u8; 4] = *b"XZBP";
/// Current `.zebin_pack` binary format version.
pub const ZEBIN_PACK_VERSION: u32 = 1;
/// Default GPU architecture tag embedded in `.zebin_pack` headers (Intel Arc Alchemist).
pub const DEFAULT_DEVICE_ARCH: &str = "acm-g10";
/// GPU architecture tag for Intel Arc Battlemage (`bmg-g21`, e.g. B580 / B570 / Pro B60).
pub const BMG_G21_DEVICE_ARCH: &str = "bmg-g21";

const HEADER_LEN: usize = 64;
const ARCH_FIELD_LEN: usize = 16;

/// One compilation unit entry stored inside a [`ZebinPack`].
#[derive(Debug, Clone)]
pub struct ZebinPackEntry {
    /// Logical compilation unit identifier.
    pub unit: KernelUnit,
    /// Extracted `.zebin` ELF blobs and parsed `.ze_info` metadata for `unit`.
    pub bundle: ZebinBundle,
}

/// Deterministic, SHA-256 integrity-checked `.zebin_pack` (`XZBP` v1) archive.
#[derive(Debug, Clone)]
pub struct ZebinPack {
    version: u32,
    device_arch: String,
    payload_sha256: [u8; 32],
    entries: Vec<ZebinPackEntry>,
}

impl ZebinPack {
    /// Construct a deterministic [`ZebinPack`] from `entries`, sorted by [`KernelUnit::id`].
    pub fn new(device_arch: impl Into<String>, mut entries: Vec<ZebinPackEntry>) -> L0Result<Self> {
        let device_arch = device_arch.into();
        validate_device_arch(&device_arch)?;
        if entries.is_empty() {
            return Err(L0Error::Zebin(
                "zebin_pack must contain at least one unit".into(),
            ));
        }
        let mut seen = HashSet::with_capacity(entries.len());
        for entry in &entries {
            if !seen.insert(entry.unit) {
                return Err(L0Error::Zebin(format!(
                    "duplicate kernel unit {:?}",
                    entry.unit
                )));
            }
            if entry.bundle.blobs.is_empty()
                || entry.bundle.blobs.iter().any(|b| b.bytes.is_empty())
            {
                return Err(L0Error::Zebin(format!(
                    "unit {:?} has missing or empty .zebin blob",
                    entry.unit
                )));
            }
        }
        entries.sort_by_key(|e| e.unit.id());
        let payload = encode_payload(&entries)?;
        let payload_sha256: [u8; 32] = Sha256::digest(&payload).into();
        Ok(Self {
            version: ZEBIN_PACK_VERSION,
            device_arch,
            payload_sha256,
            entries,
        })
    }

    /// Extract every `.o` bundle in [`KernelUnit::ALL`] from `dir` into a [`ZebinPack`].
    pub fn from_kernels_dir(
        dir: impl AsRef<Path>,
        device_arch: impl Into<String>,
    ) -> L0Result<Self> {
        let dir = dir.as_ref();
        let mut entries = Vec::with_capacity(KernelUnit::ALL.len());
        for unit in KernelUnit::ALL {
            entries.push(ZebinPackEntry {
                unit,
                bundle: ZebinBundle::from_object_file(dir.join(unit.file_name()))?,
            });
        }
        Self::new(device_arch, entries)
    }

    /// Format version (`1`).
    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }
    /// Target GPU architecture string (e.g. `"acm-g10"`).
    #[inline]
    pub fn device_arch(&self) -> &str {
        &self.device_arch
    }
    /// SHA-256 digest of the serialized payload section (`&bytes[64..]`).
    #[inline]
    pub fn payload_sha256(&self) -> &[u8; 32] {
        &self.payload_sha256
    }
    /// Number of compilation units stored in this pack.
    #[inline]
    pub fn unit_count(&self) -> usize {
        self.entries.len()
    }
    /// Consume this pack and return its ordered unit entries.
    #[inline]
    pub fn into_entries(self) -> Vec<ZebinPackEntry> {
        self.entries
    }
    /// Look up the extracted [`ZebinBundle`] for `unit`, if present.
    #[inline]
    pub fn bundle_for(&self, unit: KernelUnit) -> Option<&ZebinBundle> {
        self.entries
            .iter()
            .find(|e| e.unit == unit)
            .map(|e| &e.bundle)
    }
    /// Iterate over `(KernelUnit, &ZebinBundle)` pairs in deterministic unit order.
    #[inline]
    pub fn iter_bundles(&self) -> impl Iterator<Item = (KernelUnit, &ZebinBundle)> {
        self.entries.iter().map(|e| (e.unit, &e.bundle))
    }
    /// Total number of `.zebin` ELF blobs across all units.
    pub fn total_blob_count(&self) -> usize {
        self.entries.iter().map(|e| e.bundle.blobs.len()).sum()
    }
    /// Total number of kernel entries across all `.ze_info` records in this pack.
    pub fn total_kernel_count(&self) -> usize {
        self.entries.iter().map(|e| e.bundle.kernel_count()).sum()
    }

    /// Serialize to deterministic `XZBP` v1 binary bytes.
    pub fn to_bytes(&self) -> L0Result<Vec<u8>> {
        validate_device_arch(&self.device_arch)?;
        let payload = encode_payload(&self.entries)?;
        let sha256: [u8; 32] = Sha256::digest(&payload).into();
        let unit_count = u32::try_from(self.entries.len())
            .map_err(|_| L0Error::Zebin("zebin_pack unit count overflow".into()))?;
        let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
        out.extend_from_slice(&ZEBIN_PACK_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        let mut arch_buf = [0u8; ARCH_FIELD_LEN];
        arch_buf[..self.device_arch.len()].copy_from_slice(self.device_arch.as_bytes());
        out.extend_from_slice(&arch_buf);
        out.extend_from_slice(&unit_count.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&sha256);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Serialize and atomically write this pack to `path`, creating parent directories if needed.
    pub fn write_to_file(&self, path: impl AsRef<Path>) -> L0Result<usize> {
        let bytes = self.to_bytes()?;
        xedeek_core::write_atomic(path.as_ref(), &bytes)?;
        Ok(bytes.len())
    }

    /// Parse and SHA-256 verify an `XZBP` v1 `.zebin_pack` byte slice.
    pub fn from_bytes(bytes: &[u8]) -> L0Result<Self> {
        if bytes.len() < HEADER_LEN {
            return Err(L0Error::Zebin(format!(
                "zebin_pack truncated header: {} < {HEADER_LEN}",
                bytes.len()
            )));
        }
        if bytes[0..4] != ZEBIN_PACK_MAGIC {
            return Err(L0Error::Zebin(
                "invalid zebin_pack magic (expected XZBP)".into(),
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4-byte version"));
        if version != ZEBIN_PACK_VERSION {
            return Err(L0Error::Zebin(format!(
                "unsupported zebin_pack version {version}"
            )));
        }
        let device_arch = parse_device_arch(&bytes[8..24])?;
        let unit_count = u32::from_le_bytes(bytes[24..28].try_into().expect("4-byte unit_count"));
        let flags = u32::from_le_bytes(bytes[28..32].try_into().expect("4-byte flags"));
        if flags != 0 || unit_count == 0 {
            return Err(L0Error::Zebin(format!(
                "invalid zebin_pack header (flags=0x{flags:08x}, units={unit_count})"
            )));
        }
        let expected_sha256: [u8; 32] = bytes[32..64].try_into().expect("32-byte sha256");
        let payload = &bytes[HEADER_LEN..];
        let actual_sha256: [u8; 32] = Sha256::digest(payload).into();
        if actual_sha256 != expected_sha256 {
            return Err(L0Error::Zebin(
                "zebin_pack SHA-256 digest mismatch (corrupted or tampered payload)".into(),
            ));
        }
        let entries = decode_payload(payload, unit_count)?;
        Ok(Self {
            version,
            device_arch,
            payload_sha256: expected_sha256,
            entries,
        })
    }

    /// Read and SHA-256 verify an `XZBP` v1 `.zebin_pack` file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> L0Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }
}

/// Resolve whether `path` points directly to a `.zebin_pack` file or contains [`DEFAULT_PACK_FILENAME`].
pub fn resolve_pack_path(path: &Path) -> Option<PathBuf> {
    resolve_pack_path_for_arch(path, None)
}

/// Resolve the `.zebin_pack` path for `expected_arch` (e.g. `Some("bmg-g21")`).
///
/// - When `path` is a directory, prefers `xedeek_<arch>.zebin_pack` if present and falls back to
///   [`DEFAULT_PACK_FILENAME`] (`xedeek_acm_g10.zebin_pack`).
/// - When `path` points to the default `xedeek_acm_g10.zebin_pack` file on a non-default GPU arch
///   and a sibling `xedeek_<arch>.zebin_pack` exists in the same directory, selects the sibling
///   arch-matching pack automatically.
pub fn resolve_pack_path_for_arch(path: &Path, expected_arch: Option<&str>) -> Option<PathBuf> {
    if path.is_file() || path.extension().and_then(|e| e.to_str()) == Some("zebin_pack") {
        if let Some(arch) = expected_arch.filter(|&a| a != DEFAULT_DEVICE_ARCH) {
            if path.file_name().and_then(|n| n.to_str()) == Some(DEFAULT_PACK_FILENAME) {
                if let Some(parent) = path.parent() {
                    let sibling = parent.join(pack_filename_for_arch(arch));
                    if sibling.is_file() {
                        return Some(sibling);
                    }
                }
            }
        }
        return Some(path.to_path_buf());
    }
    if let Some(arch) = expected_arch {
        let arch_candidate = path.join(pack_filename_for_arch(arch));
        if arch_candidate.is_file() {
            return Some(arch_candidate);
        }
    }
    let candidate = path.join(DEFAULT_PACK_FILENAME);
    candidate.is_file().then_some(candidate)
}

fn validate_device_arch(arch: &str) -> L0Result<()> {
    if arch.is_empty() || arch.len() > ARCH_FIELD_LEN || arch.as_bytes().contains(&0) {
        return Err(L0Error::InvalidArgument(format!(
            "device_arch `{arch}` must be 1..={ARCH_FIELD_LEN} non-NUL bytes"
        )));
    }
    Ok(())
}

fn parse_device_arch(raw: &[u8]) -> L0Result<String> {
    let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    if raw[nul..].iter().any(|&b| b != 0) {
        return Err(L0Error::Zebin(
            "non-canonical NUL padding in device_arch".into(),
        ));
    }
    let s = std::str::from_utf8(&raw[..nul])
        .map_err(|e| L0Error::Zebin(format!("invalid UTF-8 device_arch: {e}")))?;
    if s.is_empty() {
        return Err(L0Error::Zebin("empty device_arch in zebin_pack".into()));
    }
    Ok(s.to_owned())
}

fn encode_payload(entries: &[ZebinPackEntry]) -> L0Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut ze_info_buf = Vec::with_capacity(4096);
    for entry in entries {
        out.extend_from_slice(&entry.unit.id().to_le_bytes());
        write_u32_len(&mut out, entry.bundle.blobs.len(), "blob count")?;
        for blob in &entry.bundle.blobs {
            write_u32_len(&mut out, blob.bytes.len(), "zebin ELF size")?;
            out.extend_from_slice(&blob.bytes);
            ze_info_buf.clear();
            encode_ze_info(&mut ze_info_buf, &blob.ze_info)?;
            write_u32_len(&mut out, ze_info_buf.len(), ".ze_info size")?;
            out.extend_from_slice(&ze_info_buf);
        }
    }
    Ok(out)
}

fn decode_payload(payload: &[u8], unit_count: u32) -> L0Result<Vec<ZebinPackEntry>> {
    if (unit_count as usize) > KernelUnit::ALL.len() {
        return Err(L0Error::Zebin(format!(
            "unit_count {unit_count} exceeds maximum known units ({})",
            KernelUnit::ALL.len()
        )));
    }
    let mut cur = Cursor::new(payload);
    let mut entries = Vec::with_capacity(unit_count as usize);
    let mut seen = HashSet::with_capacity(unit_count as usize);
    for _ in 0..unit_count {
        let unit_id = cur.read_u32()?;
        let unit = KernelUnit::from_id(unit_id)
            .ok_or_else(|| L0Error::Zebin(format!("unknown KernelUnit id {unit_id}")))?;
        if !seen.insert(unit) {
            return Err(L0Error::Zebin(format!("duplicate KernelUnit {unit:?}")));
        }
        let blob_count = cur.read_u32()?;
        if blob_count == 0 {
            return Err(L0Error::Zebin(format!("unit {unit:?} has zero blobs")));
        }
        // Each blob requires at least two u32 lengths (8 bytes) plus >=1 byte of zebin data.
        let mut blobs = Vec::with_capacity((blob_count as usize).min(cur.remaining() / 9));
        for _ in 0..blob_count {
            let zebin_len = cur.read_u32()? as usize;
            if zebin_len == 0 {
                return Err(L0Error::Zebin(format!(
                    "unit {unit:?} has empty .zebin blob"
                )));
            }
            let bytes = cur.read_bytes(zebin_len)?.to_vec();
            let ze_info_len = cur.read_u32()? as usize;
            let ze_info = decode_ze_info(cur.read_bytes(ze_info_len)?)?;
            blobs.push(ZebinBlob { bytes, ze_info });
        }
        entries.push(ZebinPackEntry {
            unit,
            bundle: ZebinBundle { blobs },
        });
    }
    if cur.remaining() != 0 {
        return Err(L0Error::Zebin(format!(
            "unexpected {} trailing bytes",
            cur.remaining()
        )));
    }
    Ok(entries)
}

fn encode_ze_info(out: &mut Vec<u8>, info: &ZeInfo) -> L0Result<()> {
    write_str(out, &info.version)?;
    write_u32_len(out, info.kernels.len(), "kernel count")?;
    for k in &info.kernels {
        write_str(out, &k.name)?;
        out.extend_from_slice(&k.execution_env.barrier_count.to_le_bytes());
        out.extend_from_slice(&k.execution_env.grf_count.to_le_bytes());
        out.extend_from_slice(&k.execution_env.simd_size.to_le_bytes());
        out.extend_from_slice(&k.execution_env.slm_size.to_le_bytes());
        write_u32_len(out, k.payload_arguments.len(), "payload_arguments count")?;
        for a in &k.payload_arguments {
            write_str(out, &a.arg_type)?;
            out.extend_from_slice(&a.offset.to_le_bytes());
            out.extend_from_slice(&a.size.to_le_bytes());
            match a.arg_index {
                Some(idx) => {
                    out.push(1);
                    out.extend_from_slice(&idx.to_le_bytes());
                }
                None => out.push(0),
            }
            out.extend_from_slice(&a.source_offset.to_le_bytes());
            out.push(u8::from(a.is_ptr));
            write_opt_str(out, a.addrspace.as_deref())?;
            write_opt_str(out, a.access_type.as_deref())?;
        }
    }
    Ok(())
}

fn decode_ze_info(bytes: &[u8]) -> L0Result<ZeInfo> {
    let mut cur = Cursor::new(bytes);
    let version = cur.read_str()?.to_owned();
    let kcount = cur.read_u32()? as usize;
    // Each encoded kernel requires at least 24 bytes (name len + 4 env u32s + acount).
    let mut kernels = Vec::with_capacity(kcount.min(cur.remaining() / 24));
    for _ in 0..kcount {
        let name = cur.read_str()?.to_owned();
        let execution_env = ZeExecutionEnv {
            barrier_count: cur.read_u32()?,
            grf_count: cur.read_u32()?,
            simd_size: cur.read_u32()?,
            slm_size: cur.read_u32()?,
        };
        let acount = cur.read_u32()? as usize;
        // Each encoded payload arg requires at least 20 bytes.
        let mut payload_arguments = Vec::with_capacity(acount.min(cur.remaining() / 20));
        for _ in 0..acount {
            let arg_type = cur.read_str()?.to_owned();
            let offset = cur.read_u32()?;
            let size = cur.read_u32()?;
            let arg_index = match cur.read_u8()? {
                0 => None,
                1 => Some(cur.read_u32()?),
                tag => return Err(L0Error::Zebin(format!("invalid arg_index tag {tag}"))),
            };
            let source_offset = cur.read_u32()?;
            let is_ptr = match cur.read_u8()? {
                0 => false,
                1 => true,
                tag => return Err(L0Error::Zebin(format!("invalid is_ptr bool {tag}"))),
            };
            let addrspace = cur.read_opt_str()?;
            let access_type = cur.read_opt_str()?;
            payload_arguments.push(ZePayloadArg {
                arg_type,
                offset,
                size,
                arg_index,
                source_offset,
                is_ptr,
                addrspace,
                access_type,
            });
        }
        kernels.push(ZeKernelInfo {
            name,
            execution_env,
            payload_arguments,
        });
    }
    if cur.remaining() != 0 {
        return Err(L0Error::Zebin("trailing bytes in encoded .ze_info".into()));
    }
    Ok(ZeInfo { version, kernels })
}

fn write_u32_len(out: &mut Vec<u8>, len: usize, label: &str) -> L0Result<()> {
    let v = u32::try_from(len).map_err(|_| L0Error::Zebin(format!("{label} overflow")))?;
    out.extend_from_slice(&v.to_le_bytes());
    Ok(())
}

fn write_str(out: &mut Vec<u8>, s: &str) -> L0Result<()> {
    write_u32_len(out, s.len(), "string length")?;
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn write_opt_str(out: &mut Vec<u8>, s: Option<&str>) -> L0Result<()> {
    match s {
        Some(val) => {
            out.push(1);
            write_str(out, val)?;
        }
        None => out.push(0),
    }
    Ok(())
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn read_bytes(&mut self, len: usize) -> L0Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| L0Error::Zebin("offset overflow".into()))?;
        if end > self.buf.len() {
            return Err(L0Error::Zebin("unexpected EOF in zebin_pack".into()));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
    fn read_u8(&mut self) -> L0Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_u32(&mut self) -> L0Result<u32> {
        Ok(u32::from_le_bytes(
            self.read_bytes(4)?.try_into().expect("4-byte slice"),
        ))
    }
    fn read_str(&mut self) -> L0Result<&'a str> {
        let len = self.read_u32()? as usize;
        std::str::from_utf8(self.read_bytes(len)?)
            .map_err(|e| L0Error::Zebin(format!("invalid UTF-8 string: {e}")))
    }
    fn read_opt_str(&mut self) -> L0Result<Option<String>> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_str()?.to_owned())),
            tag => Err(L0Error::Zebin(format!("invalid option tag {tag}"))),
        }
    }
}
