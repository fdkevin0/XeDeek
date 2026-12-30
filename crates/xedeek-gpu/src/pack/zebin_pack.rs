//! Standalone deterministic `.zebin_pack` (`XZBP` v2) binary bundle format.
//!
//! Format (`XZBP` v2, 104-byte little-endian header):
//! - `[0..4]` magic `b"XZBP"`
//! - `[4..8]` version `u32(2)`
//! - `[8..24]` 16-byte NUL-padded UTF-8 `device_arch`
//! - `[24..28]` `unit_count: u32`
//! - `[28]` `compression: u8` (`0` = none, `1` = zstd)
//! - `[29]` `payload_kind: u8` (`0` = `AotZebin`, `1` = `SpirvIl` reserved)
//! - `[30..32]` reserved zeros
//! - `[32..36]` `uncompressed_len: u32` (capped at [`MAX_UNCOMPRESSED_PAYLOAD_LEN`])
//! - `[36..40]` `flags: u32` (`0`)
//! - `[40..72]` `abi_sha256: [u8; 32]` (must equal [`EXPECTED_KERNEL_ABI_SHA256`] on strict loads)
//! - `[72..104]` `payload_sha256: [u8; 32]` (SHA-256 of on-wire `&bytes[104..]`, verified before decompression)

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::HashSet;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::{L0Error, L0Result};
use crate::pack::unit::{
    pack_filename_for_arch, KernelUnit, DEFAULT_PACK_FILENAME, EXPECTED_KERNEL_ABI_SHA256,
    EXPECTED_KERNEL_ABI_SHA256_HEX, SPIRV_PACK_FILENAME,
};
use crate::pack::zebin::{
    validate_spirv_header, SpirvBlob, SpirvBundle, ZeExecutionEnv, ZeInfo, ZeKernelInfo,
    ZePayloadArg, ZebinBlob, ZebinBundle,
};

/// Magic bytes identifying an `xedeek-gpu` `.zebin_pack` archive.
pub const ZEBIN_PACK_MAGIC: [u8; 4] = *b"XZBP";
/// Current `.zebin_pack` binary format version (`XZBP` v2).
pub const ZEBIN_PACK_VERSION: u32 = 2;
/// Fixed little-endian `XZBP` v2 header length in bytes.
pub const ZEBIN_PACK_HEADER_LEN: usize = 104;
/// Maximum allowed uncompressed payload length (`256 MiB`) to prevent decompression bombs.
pub const MAX_UNCOMPRESSED_PAYLOAD_LEN: usize = 256 * 1024 * 1024;
/// Default Zstandard compression level used by the offline packer (`pack-zstd`).
#[cfg(feature = "pack-zstd")]
pub(crate) const DEFAULT_ZSTD_LEVEL: i32 = 19;
/// Default GPU architecture tag embedded in `.zebin_pack` headers (Intel Arc Alchemist).
pub const DEFAULT_DEVICE_ARCH: &str = "acm-g10";
/// GPU architecture tag for Intel Arc Battlemage (`bmg-g21`, e.g. B580 / B570 / Pro B60).
pub const BMG_G21_DEVICE_ARCH: &str = "bmg-g21";
/// Architecture-independent SPIR-V IL target tag for Level Zero JIT fallback.
pub const SPIRV_DEVICE_ARCH: &str = "spir64";

/// Maps Intel PCI `(vendor_id, device_id)` to the expected `ocloc` / `.zebin_pack`
/// AOT architecture tag (`"acm-g10"`, `"acm-g11"`, `"acm-g12"`, `"bmg-g21"`), or
/// `None` for unrecognized GPUs.
#[must_use]
pub const fn intel_gpu_arch(vendor_id: u32, device_id: u32) -> Option<&'static str> {
    if vendor_id != 0x8086 {
        return None;
    }
    match device_id {
        // Intel Arc Alchemist ACM-G10 (A770 / A750 / A580 / A770M / A730M / Flex 170)
        0x5690..=0x5692 | 0x56a0..=0x56a2 | 0x56b2 | 0x56b3 | 0x56c0 => Some(DEFAULT_DEVICE_ARCH),
        // Intel Arc Alchemist ACM-G11 (A380 / A310 / A370M / A350M / Flex 140)
        0x5693..=0x5695 | 0x56a5..=0x56a6 | 0x56b0..=0x56b1 | 0x56c1 => Some("acm-g11"),
        // Intel Arc Alchemist ACM-G12 (A580 / A570M / A530M / Pro A60)
        0x5696..=0x5697 | 0x56a3..=0x56a4 | 0x56ba..=0x56bd | 0x56c2 => Some("acm-g12"),
        // Intel Arc Battlemage BMG-G21 (B580 / B570 / Pro B60 / Pro B50)
        0xe202..=0xe216 => Some(BMG_G21_DEVICE_ARCH),
        _ => None,
    }
}

pub(crate) const ARCH_FIELD_LEN: usize = 16;

/// Wire compression codec recorded in an `XZBP` v2 header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PackCompression {
    /// Uncompressed raw payload bytes.
    None = 0,
    /// RFC 8878 Zstandard compressed payload bytes.
    Zstd = 1,
}

impl PackCompression {
    /// Decode a wire compression tag byte.
    pub(crate) fn from_u8(raw: u8) -> L0Result<Self> {
        match raw {
            0 => Ok(Self::None),
            1 => Ok(Self::Zstd),
            other => Err(L0Error::Zebin(format!(
                "unsupported zebin_pack compression codec {other}"
            ))),
        }
    }

    /// Human-readable codec label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Zstd => "zstd",
        }
    }
}

/// Payload representation stored inside an `XZBP` v2 archive or `XZFB` TOC entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum PackPayloadKind {
    /// Ahead-of-time compiled native `.zebin` ELF blobs with `.ze_info` metadata.
    AotZebin = 0,
    /// Architecture-independent SPIR-V IL modules for Level Zero JIT fallback.
    SpirvIl = 1,
}

impl PackPayloadKind {
    /// Decode a wire payload-kind tag byte.
    pub(crate) fn from_u8(raw: u8) -> L0Result<Self> {
        match raw {
            0 => Ok(Self::AotZebin),
            1 => Ok(Self::SpirvIl),
            other => Err(L0Error::Zebin(format!(
                "unknown zebin_pack payload_kind {other}"
            ))),
        }
    }

    /// Human-readable payload-kind label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AotZebin => "aot-zebin",
            Self::SpirvIl => "spirv-il",
        }
    }
}

/// Parsed 104-byte `XZBP` v2 archive header (for inspection without decompression).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZebinPackHeader {
    /// Archive format version (`2`).
    pub version: u32,
    /// Target GPU architecture tag (e.g. `"acm-g10"`).
    pub device_arch: String,
    /// Number of compilation units stored in the payload.
    pub unit_count: u32,
    /// Wire compression codec.
    pub compression: PackCompression,
    /// Payload kind (`AotZebin` or `SpirvIl`).
    pub payload_kind: PackPayloadKind,
    /// Expected byte length of the uncompressed payload.
    pub uncompressed_len: u32,
    /// Byte length of the wire payload following the 104-byte header.
    pub wire_payload_len: usize,
    /// Compile-time kernel ABI SHA-256 recorded in the header.
    pub abi_sha256: [u8; 32],
    /// SHA-256 of the wire payload bytes (`&bytes[104..]`).
    pub payload_sha256: [u8; 32],
}

/// One compilation unit entry stored inside a [`ZebinPack`].
#[derive(Debug, Clone)]
pub struct ZebinPackEntry {
    /// Logical compilation unit identifier.
    pub unit: KernelUnit,
    /// Extracted `.zebin` ELF blobs and parsed `.ze_info` metadata for `unit`.
    pub bundle: ZebinBundle,
}

/// Deterministic, SHA-256 and kernel-ABI verified `.zebin_pack` (`XZBP` v2) archive.
#[derive(Debug, Clone)]
pub struct ZebinPack {
    version: u32,
    device_arch: String,
    compression: PackCompression,
    payload_kind: PackPayloadKind,
    uncompressed_len: u32,
    abi_sha256: [u8; 32],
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
        let uncompressed_len = checked_uncompressed_len(payload.len())?;
        let payload_sha256: [u8; 32] = Sha256::digest(&payload).into();
        Ok(Self {
            version: ZEBIN_PACK_VERSION,
            device_arch,
            compression: PackCompression::None,
            payload_kind: PackPayloadKind::AotZebin,
            uncompressed_len,
            abi_sha256: EXPECTED_KERNEL_ABI_SHA256,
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

    /// Format version (`2`).
    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }
    /// Target GPU architecture string (e.g. `"acm-g10"`).
    #[inline]
    pub fn device_arch(&self) -> &str {
        &self.device_arch
    }
    /// Wire compression codec of this pack.
    #[inline]
    pub fn compression(&self) -> PackCompression {
        self.compression
    }
    /// Payload representation kind (`AotZebin` in `XZBP` v2 AOT packs).
    #[inline]
    pub fn payload_kind(&self) -> PackPayloadKind {
        self.payload_kind
    }
    /// Exact uncompressed payload length in bytes.
    #[inline]
    pub fn uncompressed_len(&self) -> u32 {
        self.uncompressed_len
    }
    /// Kernel ABI SHA-256 digest recorded in the header.
    #[inline]
    pub fn abi_sha256(&self) -> &[u8; 32] {
        &self.abi_sha256
    }
    /// SHA-256 digest of the on-wire payload section (`&bytes[104..]`).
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

    /// Serialize to deterministic `XZBP` v2 binary bytes using this pack's compression mode.
    pub fn to_bytes(&self) -> L0Result<Vec<u8>> {
        self.to_bytes_with_compression(self.compression)
    }

    /// Serialize to deterministic `XZBP` v2 binary bytes with an explicit [`PackCompression`].
    ///
    /// When `compression == PackCompression::Zstd`, uses `zstd` level 19 if the `pack-zstd`
    /// feature is enabled, otherwise uses pure-Rust `ruzstd` (`CompressionLevel::Fastest`).
    pub fn to_bytes_with_compression(&self, compression: PackCompression) -> L0Result<Vec<u8>> {
        let raw_payload = encode_payload(&self.entries)?;
        encode_xzbp_v2(
            self.version,
            &self.device_arch,
            self.entries.len(),
            compression,
            self.payload_kind,
            &self.abi_sha256,
            raw_payload,
        )
    }

    /// Serialize and atomically write this pack to `path` using this pack's compression mode.
    pub fn write_to_file(&self, path: impl AsRef<Path>) -> L0Result<usize> {
        self.write_to_file_with_compression(path, self.compression)
    }

    /// Serialize with `compression` and atomically write this pack to `path`.
    pub fn write_to_file_with_compression(
        &self,
        path: impl AsRef<Path>,
        compression: PackCompression,
    ) -> L0Result<usize> {
        let bytes = self.to_bytes_with_compression(compression)?;
        xedeek_core::write_atomic(path.as_ref(), &bytes)?;
        Ok(bytes.len())
    }

    /// Parse the 104-byte `XZBP` v2 header without checking `abi_sha256` or decompressing.
    pub fn inspect_header(bytes: &[u8]) -> L0Result<ZebinPackHeader> {
        parse_header(bytes)
    }

    /// Read and inspect the 104-byte `XZBP` v2 header of a file without decompressing its payload.
    pub fn inspect_file(path: impl AsRef<Path>) -> L0Result<ZebinPackHeader> {
        let mut file = std::fs::File::open(path.as_ref())?;
        let file_len = usize::try_from(file.metadata()?.len())
            .map_err(|_| L0Error::Zebin("zebin_pack file size exceeds usize".into()))?;
        if file_len < ZEBIN_PACK_HEADER_LEN {
            return Err(L0Error::Zebin(format!(
                "zebin_pack truncated header: {file_len} < {ZEBIN_PACK_HEADER_LEN}"
            )));
        }
        let mut hdr_bytes = [0u8; ZEBIN_PACK_HEADER_LEN];
        file.read_exact(&mut hdr_bytes)?;
        let mut hdr = parse_header(&hdr_bytes)?;
        hdr.wire_payload_len = file_len - ZEBIN_PACK_HEADER_LEN;
        Ok(hdr)
    }

    /// Parse, ABI-verify, SHA-256 verify, and decompress an `XZBP` v2 `.zebin_pack` byte slice.
    pub fn from_bytes(bytes: &[u8]) -> L0Result<Self> {
        Self::from_bytes_inner(bytes, true)
    }

    /// Parse, SHA-256 verify, and decompress an `XZBP` v2 `.zebin_pack` without enforcing
    /// `abi_sha256 == EXPECTED_KERNEL_ABI_SHA256` (for CLI inspection and negative ABI tests).
    pub fn from_bytes_unverified_abi(bytes: &[u8]) -> L0Result<Self> {
        Self::from_bytes_inner(bytes, false)
    }

    fn from_bytes_inner(bytes: &[u8], verify_abi: bool) -> L0Result<Self> {
        let (hdr, raw_payload) =
            decode_xzbp_v2_wire(bytes, verify_abi, Some(PackPayloadKind::AotZebin))?;
        let entries = decode_payload(&raw_payload, hdr.unit_count)?;
        Ok(Self {
            version: hdr.version,
            device_arch: hdr.device_arch,
            compression: hdr.compression,
            payload_kind: hdr.payload_kind,
            uncompressed_len: hdr.uncompressed_len,
            abi_sha256: hdr.abi_sha256,
            payload_sha256: hdr.payload_sha256,
            entries,
        })
    }

    /// Read, ABI-verify, and SHA-256 verify an `XZBP` v2 `.zebin_pack` file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> L0Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }
}

/// One compilation unit entry stored inside a [`SpirvPack`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvPackEntry {
    /// Logical compilation unit identifier.
    pub unit: KernelUnit,
    /// Extracted SPIR-V IL blobs (`is_esimd` + raw SPIR-V bytes, zero `.ze_info`).
    pub bundle: SpirvBundle,
}

/// Deterministic, SHA-256 and kernel-ABI verified `XZBP` v2 SPIR-V IL archive (`spir64`).
#[derive(Debug, Clone)]
pub struct SpirvPack {
    version: u32,
    device_arch: String,
    compression: PackCompression,
    payload_kind: PackPayloadKind,
    uncompressed_len: u32,
    abi_sha256: [u8; 32],
    payload_sha256: [u8; 32],
    entries: Vec<SpirvPackEntry>,
}

impl SpirvPack {
    /// Construct a deterministic `spir64` [`SpirvPack`] from `entries`, sorted by [`KernelUnit::id`].
    pub fn new(mut entries: Vec<SpirvPackEntry>) -> L0Result<Self> {
        if entries.is_empty() {
            return Err(L0Error::Zebin(
                "spirv pack must contain at least one unit".into(),
            ));
        }
        let mut seen = HashSet::with_capacity(entries.len());
        for entry in &entries {
            if !seen.insert(entry.unit) {
                return Err(L0Error::Zebin(format!(
                    "duplicate SPIR-V kernel unit {:?}",
                    entry.unit
                )));
            }
            if entry.bundle.blobs.is_empty() {
                return Err(L0Error::Zebin(format!(
                    "unit {:?} has zero SPIR-V blobs",
                    entry.unit
                )));
            }
            for blob in &entry.bundle.blobs {
                validate_spirv_header(&blob.bytes)?;
            }
        }
        entries.sort_by_key(|e| e.unit.id());
        let payload = encode_spirv_payload(&entries)?;
        let uncompressed_len = checked_uncompressed_len(payload.len())?;
        let payload_sha256: [u8; 32] = Sha256::digest(&payload).into();
        Ok(Self {
            version: ZEBIN_PACK_VERSION,
            device_arch: SPIRV_DEVICE_ARCH.to_owned(),
            compression: PackCompression::None,
            payload_kind: PackPayloadKind::SpirvIl,
            uncompressed_len,
            abi_sha256: EXPECTED_KERNEL_ABI_SHA256,
            payload_sha256,
            entries,
        })
    }

    /// Extract every `.cpp.so` SPIR-V bundle in [`KernelUnit::ALL`] from `dir` into a [`SpirvPack`].
    pub fn from_kernels_dir(dir: impl AsRef<Path>) -> L0Result<Self> {
        let dir = dir.as_ref();
        let mut entries = Vec::with_capacity(KernelUnit::ALL.len());
        for unit in KernelUnit::ALL {
            entries.push(SpirvPackEntry {
                unit,
                bundle: SpirvBundle::from_shared_object_file(dir.join(unit.spirv_file_name()))?,
            });
        }
        Self::new(entries)
    }

    /// Format version (`2`).
    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }
    /// Target architecture tag (`"spir64"`).
    #[inline]
    pub fn device_arch(&self) -> &str {
        &self.device_arch
    }
    /// Wire compression codec of this pack.
    #[inline]
    pub fn compression(&self) -> PackCompression {
        self.compression
    }
    /// Payload representation kind ([`PackPayloadKind::SpirvIl`]).
    #[inline]
    pub fn payload_kind(&self) -> PackPayloadKind {
        self.payload_kind
    }
    /// Exact uncompressed payload length in bytes.
    #[inline]
    pub fn uncompressed_len(&self) -> u32 {
        self.uncompressed_len
    }
    /// Kernel ABI SHA-256 digest recorded in the header.
    #[inline]
    pub fn abi_sha256(&self) -> &[u8; 32] {
        &self.abi_sha256
    }
    /// SHA-256 digest of the on-wire payload section (`&bytes[104..]`).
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
    pub fn into_entries(self) -> Vec<SpirvPackEntry> {
        self.entries
    }
    /// Look up the [`SpirvBundle`] for `unit`, if present.
    #[inline]
    pub fn bundle_for(&self, unit: KernelUnit) -> Option<&SpirvBundle> {
        self.entries
            .iter()
            .find(|e| e.unit == unit)
            .map(|e| &e.bundle)
    }
    /// Iterate over `(KernelUnit, &SpirvBundle)` pairs in deterministic unit order.
    #[inline]
    pub fn iter_bundles(&self) -> impl Iterator<Item = (KernelUnit, &SpirvBundle)> {
        self.entries.iter().map(|e| (e.unit, &e.bundle))
    }
    /// Total number of SPIR-V blobs across all units.
    pub fn total_blob_count(&self) -> usize {
        self.entries.iter().map(|e| e.bundle.blobs.len()).sum()
    }
    /// Number of ESIMD (`VectorComputeINTEL`) SPIR-V blobs across all units.
    pub fn esimd_blob_count(&self) -> usize {
        self.entries
            .iter()
            .flat_map(|e| e.bundle.blobs.iter())
            .filter(|b| b.is_esimd)
            .count()
    }
    /// Number of regular SYCL (non-ESIMD) SPIR-V blobs across all units.
    pub fn sycl_blob_count(&self) -> usize {
        self.total_blob_count() - self.esimd_blob_count()
    }

    /// Serialize to deterministic `XZBP` v2 binary bytes using this pack's compression mode.
    pub fn to_bytes(&self) -> L0Result<Vec<u8>> {
        self.to_bytes_with_compression(self.compression)
    }

    /// Serialize to deterministic `XZBP` v2 binary bytes with an explicit [`PackCompression`].
    pub fn to_bytes_with_compression(&self, compression: PackCompression) -> L0Result<Vec<u8>> {
        let raw_payload = encode_spirv_payload(&self.entries)?;
        encode_xzbp_v2(
            self.version,
            &self.device_arch,
            self.entries.len(),
            compression,
            self.payload_kind,
            &self.abi_sha256,
            raw_payload,
        )
    }

    /// Serialize with `compression` and atomically write this pack to `path`.
    pub fn write_to_file_with_compression(
        &self,
        path: impl AsRef<Path>,
        compression: PackCompression,
    ) -> L0Result<usize> {
        let bytes = self.to_bytes_with_compression(compression)?;
        xedeek_core::write_atomic(path.as_ref(), &bytes)?;
        Ok(bytes.len())
    }

    /// Parse, ABI-verify, SHA-256 verify, and decompress an `XZBP` v2 `SpirvIl` archive.
    pub fn from_bytes(bytes: &[u8]) -> L0Result<Self> {
        Self::from_bytes_inner(bytes, true)
    }

    /// Parse, SHA-256 verify, and decompress an `XZBP` v2 `SpirvIl` archive without enforcing
    /// `abi_sha256 == EXPECTED_KERNEL_ABI_SHA256`.
    pub fn from_bytes_unverified_abi(bytes: &[u8]) -> L0Result<Self> {
        Self::from_bytes_inner(bytes, false)
    }

    fn from_bytes_inner(bytes: &[u8], verify_abi: bool) -> L0Result<Self> {
        let (hdr, raw_payload) =
            decode_xzbp_v2_wire(bytes, verify_abi, Some(PackPayloadKind::SpirvIl))?;
        let entries = decode_spirv_payload(&raw_payload, hdr.unit_count)?;
        Ok(Self {
            version: hdr.version,
            device_arch: hdr.device_arch,
            compression: hdr.compression,
            payload_kind: hdr.payload_kind,
            uncompressed_len: hdr.uncompressed_len,
            abi_sha256: hdr.abi_sha256,
            payload_sha256: hdr.payload_sha256,
            entries,
        })
    }

    /// Read, ABI-verify, and SHA-256 verify an `XZBP` v2 `SpirvIl` file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> L0Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }
}

/// Parsed `XZBP` v2 archive containing either AOT native `.zebin` bundles or SPIR-V IL modules.
#[derive(Debug, Clone)]
pub enum KernelPack {
    /// Ahead-of-time compiled native `.zebin` pack ([`PackPayloadKind::AotZebin`]).
    Aot(ZebinPack),
    /// Architecture-independent SPIR-V IL pack ([`PackPayloadKind::SpirvIl`]).
    Spirv(SpirvPack),
}

impl KernelPack {
    /// Parse, ABI-verify, SHA-256 verify, and decompress any `XZBP` v2 pack (`AotZebin` or `SpirvIl`).
    pub fn from_bytes(bytes: &[u8]) -> L0Result<Self> {
        let hdr = parse_header(bytes)?;
        match hdr.payload_kind {
            PackPayloadKind::AotZebin => Ok(Self::Aot(ZebinPack::from_bytes(bytes)?)),
            PackPayloadKind::SpirvIl => Ok(Self::Spirv(SpirvPack::from_bytes(bytes)?)),
        }
    }

    /// Read, ABI-verify, and SHA-256 verify any `XZBP` v2 pack file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> L0Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// Target architecture tag (`"acm-g10"`, `"bmg-g21"`, `"spir64"`, ...).
    #[inline]
    pub fn device_arch(&self) -> &str {
        match self {
            Self::Aot(p) => p.device_arch(),
            Self::Spirv(p) => p.device_arch(),
        }
    }

    /// Payload representation kind.
    #[inline]
    pub fn payload_kind(&self) -> PackPayloadKind {
        match self {
            Self::Aot(p) => p.payload_kind(),
            Self::Spirv(p) => p.payload_kind(),
        }
    }

    /// Kernel ABI SHA-256 digest recorded in the header.
    #[inline]
    pub fn abi_sha256(&self) -> &[u8; 32] {
        match self {
            Self::Aot(p) => p.abi_sha256(),
            Self::Spirv(p) => p.abi_sha256(),
        }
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
        if arch != DEFAULT_DEVICE_ARCH {
            let spirv_candidate = path.join(SPIRV_PACK_FILENAME);
            if spirv_candidate.is_file() {
                return Some(spirv_candidate);
            }
        }
    }
    let candidate = path.join(DEFAULT_PACK_FILENAME);
    if candidate.is_file() {
        return Some(candidate);
    }
    let spirv_fallback = path.join(SPIRV_PACK_FILENAME);
    spirv_fallback.is_file().then_some(spirv_fallback)
}

fn encode_xzbp_v2(
    version: u32,
    device_arch: &str,
    unit_count: usize,
    compression: PackCompression,
    payload_kind: PackPayloadKind,
    abi_sha256: &[u8; 32],
    raw_payload: Vec<u8>,
) -> L0Result<Vec<u8>> {
    validate_device_arch(device_arch)?;
    let uncompressed_len = checked_uncompressed_len(raw_payload.len())?;
    let wire_payload = match compression {
        PackCompression::None => raw_payload,
        PackCompression::Zstd => compress_zstd(&raw_payload)?,
    };
    let payload_sha256: [u8; 32] = Sha256::digest(&wire_payload).into();
    let unit_count_u32 = u32::try_from(unit_count)
        .map_err(|_| L0Error::Zebin("zebin_pack unit count overflow".into()))?;

    let mut out = Vec::with_capacity(ZEBIN_PACK_HEADER_LEN + wire_payload.len());
    out.extend_from_slice(&ZEBIN_PACK_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&encode_device_arch(device_arch)?);
    out.extend_from_slice(&unit_count_u32.to_le_bytes());
    out.push(compression as u8);
    out.push(payload_kind as u8);
    out.extend_from_slice(&[0u8; 2]);
    out.extend_from_slice(&uncompressed_len.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(abi_sha256);
    out.extend_from_slice(&payload_sha256);
    out.extend_from_slice(&wire_payload);
    Ok(out)
}

fn decode_xzbp_v2_wire(
    bytes: &[u8],
    verify_abi: bool,
    expected_kind: Option<PackPayloadKind>,
) -> L0Result<(ZebinPackHeader, Cow<'_, [u8]>)> {
    let hdr = parse_header(bytes)?;
    if verify_abi && hdr.abi_sha256 != EXPECTED_KERNEL_ABI_SHA256 {
        return Err(L0Error::Zebin(format!(
            "zebin_pack kernel ABI SHA-256 mismatch: pack={} expected={} \
             (rebuild kernels via scripts/build_zebin_pack.sh)",
            xedeek_core::hex_encode(&hdr.abi_sha256[..8]),
            &EXPECTED_KERNEL_ABI_SHA256_HEX[..16],
        )));
    }
    if let Some(expected) = expected_kind {
        if hdr.payload_kind != expected {
            return Err(L0Error::Zebin(format!(
                "unsupported zebin_pack payload_kind `{}` (expected `{}`)",
                hdr.payload_kind.as_str(),
                expected.as_str()
            )));
        }
    }

    let wire_payload = &bytes[ZEBIN_PACK_HEADER_LEN..];
    let actual_sha256: [u8; 32] = Sha256::digest(wire_payload).into();
    if actual_sha256 != hdr.payload_sha256 {
        return Err(L0Error::Zebin(
            "zebin_pack SHA-256 digest mismatch (corrupted or tampered payload)".into(),
        ));
    }

    let expected_len = hdr.uncompressed_len as usize;
    let raw_payload = match hdr.compression {
        PackCompression::None => {
            if wire_payload.len() != expected_len {
                return Err(L0Error::Zebin(format!(
                    "zebin_pack uncompressed length mismatch: header={expected_len}, actual={}",
                    wire_payload.len()
                )));
            }
            Cow::Borrowed(wire_payload)
        }
        PackCompression::Zstd => Cow::Owned(decompress_zstd(wire_payload, expected_len)?),
    };
    Ok((hdr, raw_payload))
}

fn parse_header(bytes: &[u8]) -> L0Result<ZebinPackHeader> {
    if bytes.len() < ZEBIN_PACK_HEADER_LEN {
        return Err(L0Error::Zebin(format!(
            "zebin_pack truncated header: {} < {ZEBIN_PACK_HEADER_LEN}",
            bytes.len()
        )));
    }
    if bytes[0..4] != ZEBIN_PACK_MAGIC {
        return Err(L0Error::Zebin(
            "invalid zebin_pack magic (expected XZBP)".into(),
        ));
    }
    let version = read_le_u32(&bytes[4..8]);
    if version != ZEBIN_PACK_VERSION {
        return Err(L0Error::Zebin(format!(
            "unsupported zebin_pack version {version} (expected {ZEBIN_PACK_VERSION}; \
             rebuild kernels via scripts/build_zebin_pack.sh)"
        )));
    }
    let device_arch = parse_device_arch(&bytes[8..24])?;
    let unit_count = read_le_u32(&bytes[24..28]);
    let compression = PackCompression::from_u8(bytes[28])?;
    let payload_kind = PackPayloadKind::from_u8(bytes[29])?;
    if bytes[30..32] != [0, 0] {
        return Err(L0Error::Zebin(format!(
            "non-zero reserved header bytes: {:02x?}",
            &bytes[30..32]
        )));
    }
    let uncompressed_len = read_le_u32(&bytes[32..36]);
    let flags = read_le_u32(&bytes[36..40]);
    if flags != 0 || unit_count == 0 {
        return Err(L0Error::Zebin(format!(
            "invalid zebin_pack header (flags=0x{flags:08x}, units={unit_count})"
        )));
    }
    if uncompressed_len == 0 || (uncompressed_len as usize) > MAX_UNCOMPRESSED_PAYLOAD_LEN {
        return Err(L0Error::Zebin(format!(
            "invalid zebin_pack uncompressed_len {uncompressed_len} (max {MAX_UNCOMPRESSED_PAYLOAD_LEN})"
        )));
    }
    let abi_sha256: [u8; 32] = bytes[40..72].try_into().expect("32-byte abi_sha256");
    let payload_sha256: [u8; 32] = bytes[72..104].try_into().expect("32-byte payload_sha256");
    Ok(ZebinPackHeader {
        version,
        device_arch,
        unit_count,
        compression,
        payload_kind,
        uncompressed_len,
        wire_payload_len: bytes.len() - ZEBIN_PACK_HEADER_LEN,
        abi_sha256,
        payload_sha256,
    })
}

fn checked_uncompressed_len(len: usize) -> L0Result<u32> {
    if len == 0 || len > MAX_UNCOMPRESSED_PAYLOAD_LEN {
        return Err(L0Error::Zebin(format!(
            "zebin_pack uncompressed payload size {len} outside 1..={MAX_UNCOMPRESSED_PAYLOAD_LEN}"
        )));
    }
    u32::try_from(len).map_err(|_| L0Error::Zebin("zebin_pack uncompressed_len overflow".into()))
}

#[cfg(feature = "pack-zstd")]
fn compress_zstd(raw: &[u8]) -> L0Result<Vec<u8>> {
    zstd::bulk::compress(raw, DEFAULT_ZSTD_LEVEL)
        .map_err(|e| L0Error::Zebin(format!("zstd compression failed: {e}")))
}

#[cfg(not(feature = "pack-zstd"))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "matches fallible zstd::bulk::compress signature under pack-zstd"
)]
fn compress_zstd(raw: &[u8]) -> L0Result<Vec<u8>> {
    Ok(ruzstd::encoding::compress_to_vec(
        raw,
        ruzstd::encoding::CompressionLevel::Fastest,
    ))
}

fn decompress_zstd(wire: &[u8], expected_len: usize) -> L0Result<Vec<u8>> {
    let mut decoder = ruzstd::decoding::StreamingDecoder::new(wire)
        .map_err(|e| L0Error::Zebin(format!("zstd frame header error: {e}")))?;
    let cap = expected_len.min(MAX_UNCOMPRESSED_PAYLOAD_LEN);
    let mut out = Vec::with_capacity(cap);
    let limit = (expected_len as u64)
        .checked_add(1)
        .ok_or_else(|| L0Error::Zebin("uncompressed length overflow".into()))?;
    (&mut decoder)
        .take(limit)
        .read_to_end(&mut out)
        .map_err(|e| L0Error::Zebin(format!("zstd decompression failed: {e}")))?;
    if out.len() != expected_len {
        return Err(L0Error::Zebin(format!(
            "zstd decompressed length mismatch: expected {expected_len}, got {}",
            out.len()
        )));
    }
    if !decoder.get_ref().is_empty() {
        return Err(L0Error::Zebin(format!(
            "unexpected {} trailing bytes after zstd frame",
            decoder.get_ref().len()
        )));
    }
    Ok(out)
}

pub(crate) fn read_le_u32(slice: &[u8]) -> u32 {
    u32::from_le_bytes(slice.try_into().expect("4-byte u32 slice"))
}

pub(crate) fn validate_device_arch(arch: &str) -> L0Result<()> {
    if arch.is_empty() || arch.len() > ARCH_FIELD_LEN || arch.as_bytes().contains(&0) {
        return Err(L0Error::InvalidArgument(format!(
            "device_arch `{arch}` must be 1..={ARCH_FIELD_LEN} non-NUL bytes"
        )));
    }
    Ok(())
}

pub(crate) fn encode_device_arch(arch: &str) -> L0Result<[u8; ARCH_FIELD_LEN]> {
    validate_device_arch(arch)?;
    let mut buf = [0u8; ARCH_FIELD_LEN];
    buf[..arch.len()].copy_from_slice(arch.as_bytes());
    Ok(buf)
}

pub(crate) fn parse_device_arch(raw: &[u8]) -> L0Result<String> {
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

fn encode_spirv_payload(entries: &[SpirvPackEntry]) -> L0Result<Vec<u8>> {
    let mut out = Vec::new();
    for entry in entries {
        out.extend_from_slice(&entry.unit.id().to_le_bytes());
        write_u32_len(&mut out, entry.bundle.blobs.len(), "SPIR-V blob count")?;
        for blob in &entry.bundle.blobs {
            out.push(u8::from(blob.is_esimd));
            write_u32_len(&mut out, blob.bytes.len(), "SPIR-V blob size")?;
            out.extend_from_slice(&blob.bytes);
        }
    }
    Ok(out)
}

fn decode_spirv_payload(payload: &[u8], unit_count: u32) -> L0Result<Vec<SpirvPackEntry>> {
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
            return Err(L0Error::Zebin(format!(
                "SPIR-V unit {unit:?} has zero blobs"
            )));
        }
        // Each SPIR-V blob requires at least 1 byte is_esimd + 4 byte len + 20 byte SPIR-V header.
        let mut blobs = Vec::with_capacity((blob_count as usize).min(cur.remaining() / 25));
        for _ in 0..blob_count {
            let is_esimd = match cur.read_u8()? {
                0 => false,
                1 => true,
                tag => {
                    return Err(L0Error::Zebin(format!(
                        "invalid SPIR-V is_esimd flag {tag} in unit {unit:?}"
                    )));
                }
            };
            let spirv_len = cur.read_u32()? as usize;
            let bytes = cur.read_bytes(spirv_len)?;
            validate_spirv_header(bytes)?;
            blobs.push(SpirvBlob {
                bytes: bytes.to_vec(),
                is_esimd,
            });
        }
        entries.push(SpirvPackEntry {
            unit,
            bundle: SpirvBundle { blobs },
        });
    }
    if cur.remaining() != 0 {
        return Err(L0Error::Zebin(format!(
            "unexpected {} trailing bytes in SPIR-V pack",
            cur.remaining()
        )));
    }
    Ok(entries)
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
            ..ZeExecutionEnv::default()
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
                ..ZePayloadArg::default()
            });
        }
        kernels.push(ZeKernelInfo {
            name,
            execution_env,
            payload_arguments,
            ..ZeKernelInfo::default()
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
        Ok(read_le_u32(self.read_bytes(4)?))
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
