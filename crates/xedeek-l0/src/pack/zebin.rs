//! Offline `.zebin` (`EM_INTELGT` = `0xcd`) ELF extractor and `.ze_info` YAML parser.
//!
//! Extracts native Intel Arc AOT binaries directly from `icpx -fsycl-targets=spir64_gen`
//! `.o` object files (`__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen_image-unknown-unknown`)
//! so `xedeek-l0` can load them via `zeModuleCreate(ZE_MODULE_FORMAT_NATIVE)` with zero
//! runtime dependency on `libsycl`.

use std::collections::BTreeMap;
use std::path::Path;

use object::{Object, ObjectSection, ObjectSymbol};
use serde::Deserialize;

use crate::error::{L0Error, L0Result};

/// ELF `e_machine` constant for Intel Graphics Technology (`EM_INTELGT`).
pub const EM_INTELGT: u16 = 0x00cd;
/// Section name emitted by `icpx -fsycl-targets=spir64_gen` for AOT GPU images.
pub const SYCL_GEN_OFFLOAD_SECTION: &str =
    "__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen_image-unknown-unknown";
/// Section name emitted by `icpx -shared -fsycl-targets=spir64` for SPIR-V IL images.
pub const SYCL_SPIR64_OFFLOAD_SECTION: &str = "__CLANG_OFFLOAD_BUNDLE__sycl-spir64";
/// Section name inside a `.zebin` ELF containing kernel execution and argument metadata.
pub const ZE_INFO_SECTION: &str = ".ze_info";
/// Little-endian SPIR-V binary magic word (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V `OpCapability` instruction opcode (`17`).
pub const SPIRV_OP_CAPABILITY: u16 = 17;
/// SPIR-V `VectorComputeINTEL` capability operand (`5617`), identifying ESIMD modules.
pub const SPIRV_CAPABILITY_VECTOR_COMPUTE_INTEL: u32 = 5617;
const SPIRV_HEADER_WORDS: usize = 5;
const SPIRV_HEADER_BYTES: usize = SPIRV_HEADER_WORDS * 4;

/// Parsed `.ze_info` YAML metadata embedded inside a `.zebin` ELF.
#[derive(Debug, Clone, Deserialize)]
pub struct ZeInfo {
    /// `.ze_info` schema version (e.g. `"1.74"`).
    #[serde(default)]
    pub version: String,
    /// Kernels compiled into this `.zebin` module.
    #[serde(default)]
    pub kernels: Vec<ZeKernelInfo>,
}

/// Metadata for a single kernel inside `.ze_info`.
#[derive(Debug, Clone, Deserialize)]
pub struct ZeKernelInfo {
    /// Exact mangled kernel symbol name passed to `zeKernelCreate`.
    pub name: String,
    /// Hardware execution environment (GRF count, SIMD width, SLM size, barriers).
    #[serde(default)]
    pub execution_env: ZeExecutionEnv,
    /// Explicit and implicit payload arguments.
    #[serde(default)]
    pub payload_arguments: Vec<ZePayloadArg>,
}

/// Expected Level Zero kernel argument kind derived from `.ze_info`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeArgKind {
    /// 64-bit USM device pointer (`arg_bypointer` with non-local `addrspace`).
    DevicePtr {
        /// Pointer size in bytes reported by `.ze_info` (8 on 64-bit targets).
        byte_size: u32,
    },
    /// Shared local memory allocation (`arg_bypointer` with `addrspace: local`).
    LocalMem,
    /// By-value POD scalar or struct (`arg_byvalue`, including multi-slice structs).
    ByValue {
        /// Total serialized byte size of the by-value argument.
        byte_size: u32,
    },
}

/// Validated argument schema for one explicit 0-based `arg_index` in `.ze_info`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeArgSchema {
    /// Explicit 0-based kernel argument index.
    pub arg_index: u32,
    /// Expected argument kind and byte size.
    pub kind: ZeArgKind,
}

impl ZeKernelInfo {
    /// Return only explicit user-supplied kernel arguments (`arg_index` present),
    /// sorted by `(arg_index, source_offset)`.
    pub fn explicit_args(&self) -> Vec<&ZePayloadArg> {
        let mut args: Vec<&ZePayloadArg> = self
            .payload_arguments
            .iter()
            .filter(|a| a.arg_index.is_some())
            .collect();
        args.sort_by_key(|a| (a.arg_index.unwrap_or(u32::MAX), a.source_offset));
        args
    }

    /// Group explicit `.ze_info` payload slices by `arg_index` into one [`ZeArgSchema`]
    /// per user argument, verifying contiguous `0..N` indices and consistent types.
    pub fn arg_schemas(&self) -> L0Result<Vec<ZeArgSchema>> {
        let explicit = self.explicit_args();
        let mut schemas: Vec<ZeArgSchema> = Vec::new();
        let mut i = 0usize;
        while i < explicit.len() {
            let arg_index = explicit[i].arg_index.expect("filtered for Some");
            let expected_index = schemas.len() as u32;
            if arg_index != expected_index {
                return Err(L0Error::Zebin(format!(
                    "kernel `{}` has non-contiguous arg_index {arg_index} (expected {expected_index})",
                    self.name
                )));
            }

            let mut j = i + 1;
            while j < explicit.len() && explicit[j].arg_index == Some(arg_index) {
                j += 1;
            }
            let group = &explicit[i..j];
            let first = group[0];
            let kind = match first.arg_type.as_str() {
                "arg_bypointer" => {
                    if group.len() != 1 {
                        return Err(L0Error::Zebin(format!(
                            "kernel `{}` arg {arg_index} has {} pointer slices",
                            self.name,
                            group.len()
                        )));
                    }
                    if first.addrspace.as_deref() == Some("local") {
                        ZeArgKind::LocalMem
                    } else {
                        ZeArgKind::DevicePtr {
                            byte_size: first.size,
                        }
                    }
                }
                "arg_byvalue" => {
                    let mut total_size = 0u32;
                    for slice in group {
                        if slice.arg_type != "arg_byvalue" {
                            return Err(L0Error::Zebin(format!(
                                "kernel `{}` arg {arg_index} mixes arg_byvalue and `{}`",
                                self.name, slice.arg_type
                            )));
                        }
                        let end = slice.source_offset.checked_add(slice.size).ok_or_else(|| {
                            L0Error::Zebin(format!(
                                "kernel `{}` arg {arg_index} size overflow",
                                self.name
                            ))
                        })?;
                        total_size = total_size.max(end);
                    }
                    ZeArgKind::ByValue {
                        byte_size: total_size,
                    }
                }
                other => {
                    return Err(L0Error::Zebin(format!(
                        "kernel `{}` arg {arg_index} has unsupported arg_type `{other}`",
                        self.name
                    )));
                }
            };
            schemas.push(ZeArgSchema { arg_index, kind });
            i = j;
        }
        Ok(schemas)
    }
}

/// Kernel execution environment from `.ze_info`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ZeExecutionEnv {
    /// Number of hardware barriers used by the kernel.
    #[serde(default)]
    pub barrier_count: u32,
    /// General-purpose register file (GRF) count per thread.
    #[serde(default)]
    pub grf_count: u32,
    /// Hardware SIMD width (`8`, `16`, or `32`).
    #[serde(default)]
    pub simd_size: u32,
    /// Static shared local memory (SLM) allocation in bytes.
    #[serde(default)]
    pub slm_size: u32,
}

/// Single kernel payload argument entry from `.ze_info`.
#[derive(Debug, Clone, Deserialize)]
pub struct ZePayloadArg {
    /// Argument kind (`arg_bypointer`, `arg_byvalue`, `local_size`, `private_base_stateless`, ...).
    pub arg_type: String,
    /// Byte offset in the cross-thread payload.
    #[serde(default)]
    pub offset: u32,
    /// Argument size in bytes.
    #[serde(default)]
    pub size: u32,
    /// Explicit 0-based kernel argument index (`None` for implicit runtime args).
    pub arg_index: Option<u32>,
    /// Byte offset inside the host argument when a struct is split across payload slots.
    #[serde(default)]
    pub source_offset: u32,
    /// True when a by-value struct slice carries a device/host USM pointer.
    #[serde(default)]
    pub is_ptr: bool,
    /// Address space (`global`, `local`, etc.) for pointer arguments.
    pub addrspace: Option<String>,
    /// Access qualifier (`readwrite`, `readonly`, etc.) for pointer arguments.
    pub access_type: Option<String>,
}

/// Extracted native `EM_INTELGT` `.zebin` ELF binary paired with its parsed `.ze_info`.
#[derive(Debug, Clone)]
pub struct ZebinBlob {
    /// Raw ELF bytes ready to pass directly to `Module::from_native_zebin`.
    pub bytes: Vec<u8>,
    /// Parsed `.ze_info` metadata describing every kernel in `bytes`.
    pub ze_info: ZeInfo,
}

/// Collection of `.zebin` blobs extracted from a single compiled `.o` object file.
#[derive(Debug, Clone)]
pub struct ZebinBundle {
    /// Native `EM_INTELGT` `.zebin` blobs contained in this object file.
    pub blobs: Vec<ZebinBlob>,
}

impl ZebinBundle {
    /// Read a compiled `icpx` `.o` file from disk and extract all embedded `.zebin` blobs.
    pub fn from_object_file(path: impl AsRef<Path>) -> L0Result<Self> {
        let data = std::fs::read(path)?;
        Self::from_object_bytes(&data)
    }

    /// Extract all native `EM_INTELGT` `.zebin` blobs from a host `.o` ELF byte slice.
    pub fn from_object_bytes(obj_bytes: &[u8]) -> L0Result<Self> {
        let elf = object::File::parse(obj_bytes)
            .map_err(|e| L0Error::Zebin(format!("failed to parse host ELF: {e}")))?;

        let offload_section = elf
            .section_by_name(SYCL_GEN_OFFLOAD_SECTION)
            .ok_or_else(|| {
                L0Error::Zebin(format!(
                    "missing offload section `{SYCL_GEN_OFFLOAD_SECTION}`"
                ))
            })?;
        let section_data = offload_section
            .data()
            .map_err(|e| L0Error::Zebin(format!("failed to read offload section data: {e}")))?;

        let blobs = extract_embedded_zebins(section_data)?;
        if blobs.is_empty() {
            return Err(L0Error::Zebin(
                "no EM_INTELGT (0xcd) .zebin ELFs found in offload section".into(),
            ));
        }
        Ok(Self { blobs })
    }

    /// Find the first `.zebin` blob and kernel metadata whose symbol name contains `needle`.
    pub fn find_kernel(&self, needle: &str) -> Option<(&ZebinBlob, &ZeKernelInfo)> {
        for blob in &self.blobs {
            for kernel in &blob.ze_info.kernels {
                if kernel.name.contains(needle) {
                    return Some((blob, kernel));
                }
            }
        }
        None
    }

    /// Total number of kernels across all `.zebin` blobs in this bundle.
    pub fn kernel_count(&self) -> usize {
        self.blobs.iter().map(|b| b.ze_info.kernels.len()).sum()
    }
}

/// Parse a `.ze_info` YAML string into [`ZeInfo`].
///
/// ```
/// use xedeek_l0::parse_ze_info;
///
/// let yaml = r#"
/// version: '1.74'
/// kernels:
///   - name: my_esimd_kernel
///     execution_env:
///       grf_count: 128
///       simd_size: 1
///     payload_arguments:
///       - arg_type: arg_bypointer
///         offset: 8
///         size: 8
///         arg_index: 0
///       - arg_type: local_size
///         offset: 0
///         size: 12
/// "#;
/// let info = parse_ze_info(yaml)?;
/// assert_eq!(info.kernels.len(), 1);
/// assert_eq!(info.kernels[0].explicit_args().len(), 1);
/// # Ok::<(), xedeek_l0::L0Error>(())
/// ```
pub fn parse_ze_info(yaml: &str) -> L0Result<ZeInfo> {
    serde_yaml_ng::from_str(yaml).map_err(|e| L0Error::Zebin(format!("invalid .ze_info YAML: {e}")))
}

/// Extract and parse `.ze_info` YAML metadata from a `.zebin` ELF byte slice without copying bytes.
pub fn parse_ze_info_from_zebin(zebin_bytes: &[u8]) -> L0Result<ZeInfo> {
    let elf = object::File::parse(zebin_bytes)
        .map_err(|e| L0Error::Zebin(format!("failed to parse .zebin ELF: {e}")))?;

    let ze_info_sec = elf
        .section_by_name(ZE_INFO_SECTION)
        .ok_or_else(|| L0Error::Zebin(format!("missing `{ZE_INFO_SECTION}` section in .zebin")))?;
    let raw = ze_info_sec
        .data()
        .map_err(|e| L0Error::Zebin(format!("failed to read `{ZE_INFO_SECTION}` section: {e}")))?;
    let text = std::str::from_utf8(raw)
        .map_err(|e| L0Error::Zebin(format!("non-UTF-8 `{ZE_INFO_SECTION}` section: {e}")))?;

    parse_ze_info(text)
}

/// Extract the `.ze_info` YAML metadata from a standalone `.zebin` ELF byte slice.
pub fn parse_zebin_blob(zebin_bytes: &[u8]) -> L0Result<ZebinBlob> {
    // Copy into a heap-aligned buffer first because `__CLANG_OFFLOAD_BUNDLE__`
    // sections inside `.o` files can start at 4-byte-aligned file offsets.
    let bytes = zebin_bytes.to_vec();
    let ze_info = parse_ze_info_from_zebin(&bytes)?;
    Ok(ZebinBlob { bytes, ze_info })
}

fn extract_embedded_zebins(data: &[u8]) -> L0Result<Vec<ZebinBlob>> {
    let mut blobs = Vec::new();
    let mut pos = 0usize;

    while pos + 64 <= data.len() {
        let Some(rel) = find_elf_magic(&data[pos..]) else {
            break;
        };
        let start = pos + rel;
        if start + 64 > data.len() {
            break;
        }

        let ei_class = data[start + 4];
        let ei_data = data[start + 5];
        let e_machine = u16::from_le_bytes([data[start + 18], data[start + 19]]);

        if ei_class == 2 && ei_data == 1 && e_machine == EM_INTELGT {
            let e_shoff = u64::from_le_bytes(
                data[start + 40..start + 48]
                    .try_into()
                    .expect("8-byte slice"),
            ) as usize;
            let e_shentsize = u16::from_le_bytes([data[start + 58], data[start + 59]]) as usize;
            let e_shnum = u16::from_le_bytes([data[start + 60], data[start + 61]]) as usize;

            let elf_size = e_shoff
                .checked_add(e_shentsize.saturating_mul(e_shnum))
                .ok_or_else(|| L0Error::Zebin("overflow computing .zebin ELF size".into()))?;

            if elf_size >= 64 {
                if let Some(end) = start.checked_add(elf_size).filter(|&end| end <= data.len()) {
                    let blob = parse_zebin_blob(&data[start..end])?;
                    blobs.push(blob);
                    pos = end;
                    continue;
                }
            }
        }
        pos = start + 4;
    }

    Ok(blobs)
}

/// Extracted SPIR-V IL binary paired with its ESIMD (`VectorComputeINTEL`) classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvBlob {
    /// Raw little-endian SPIR-V binary bytes (`0x07230203` magic, 4-byte word aligned).
    pub bytes: Vec<u8>,
    /// `true` iff the SPIR-V module declares `OpCapability VectorComputeINTEL (5617)`.
    pub is_esimd: bool,
}

/// Collection of SPIR-V IL blobs extracted from one `icpx -shared -fsycl-targets=spir64` `.so` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvBundle {
    /// Extracted SPIR-V blobs ordered deterministically by `.sycl_offloading.<N>.data` index.
    pub blobs: Vec<SpirvBlob>,
}

/// Validate SPIR-V binary magic (`0x07230203`), 5-word header, and 4-byte word alignment.
pub fn validate_spirv_header(bytes: &[u8]) -> L0Result<()> {
    if bytes.len() < SPIRV_HEADER_BYTES || !bytes.len().is_multiple_of(4) {
        return Err(L0Error::Zebin(format!(
            "invalid SPIR-V byte length {} (must be >= {SPIRV_HEADER_BYTES} and 4-byte aligned)",
            bytes.len()
        )));
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().expect("4-byte magic"));
    if magic != SPIRV_MAGIC {
        return Err(L0Error::Zebin(format!(
            "invalid SPIR-V magic 0x{magic:08x} (expected 0x{SPIRV_MAGIC:08x})"
        )));
    }
    Ok(())
}

/// Validate a SPIR-V instruction stream and classify whether it declares
/// `OpCapability VectorComputeINTEL (5617)` (ESIMD, requiring `-vc-codegen`).
pub fn classify_spirv_esimd(bytes: &[u8]) -> L0Result<bool> {
    validate_spirv_header(bytes)?;
    let words = bytes.as_chunks::<4>().0;
    let mut is_esimd = false;
    let mut idx = SPIRV_HEADER_WORDS;
    while idx < words.len() {
        let inst = u32::from_le_bytes(words[idx]);
        let word_count = (inst >> 16) as usize;
        let opcode = (inst & 0xFFFF) as u16;
        if word_count == 0
            || idx
                .checked_add(word_count)
                .is_none_or(|end| end > words.len())
        {
            return Err(L0Error::Zebin(format!(
                "corrupt SPIR-V instruction at word {idx}: word_count={word_count}, total_words={}",
                words.len()
            )));
        }
        if opcode == SPIRV_OP_CAPABILITY
            && word_count >= 2
            && u32::from_le_bytes(words[idx + 1]) == SPIRV_CAPABILITY_VECTOR_COMPUTE_INTEL
        {
            is_esimd = true;
        }
        idx += word_count;
    }
    Ok(is_esimd)
}

impl SpirvBundle {
    /// Read a compiled `icpx -shared -fsycl-targets=spir64` `.so` file and extract all SPIR-V blobs.
    pub fn from_shared_object_file(path: impl AsRef<Path>) -> L0Result<Self> {
        let data = std::fs::read(path)?;
        Self::from_shared_object_bytes(&data)
    }

    /// Extract all SPIR-V blobs from `__CLANG_OFFLOAD_BUNDLE__sycl-spir64` via `.sycl_offloading.<N>.data`
    /// symbols in a shared object ELF byte slice.
    pub fn from_shared_object_bytes(so_bytes: &[u8]) -> L0Result<Self> {
        let elf = object::File::parse(so_bytes).map_err(|e| {
            L0Error::Zebin(format!("failed to parse spir64 shared object ELF: {e}"))
        })?;

        let section = elf
            .section_by_name(SYCL_SPIR64_OFFLOAD_SECTION)
            .ok_or_else(|| {
                L0Error::Zebin(format!(
                    "missing offload section `{SYCL_SPIR64_OFFLOAD_SECTION}`"
                ))
            })?;
        let sec_idx = section.index();
        let sec_addr = section.address();
        let sec_data = section.data().map_err(|e| {
            L0Error::Zebin(format!(
                "failed to read `{SYCL_SPIR64_OFFLOAD_SECTION}` section data: {e}"
            ))
        })?;

        let mut indexed: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for sym in elf.symbols() {
            if sym.section_index() != Some(sec_idx) {
                continue;
            }
            let Ok(name) = sym.name() else {
                continue;
            };
            let Some(idx_str) = name
                .strip_prefix(".sycl_offloading.")
                .and_then(|s| s.strip_suffix(".data"))
            else {
                continue;
            };
            let Ok(blob_idx) = idx_str.parse::<usize>() else {
                continue;
            };
            let rel_u64 = sym.address().checked_sub(sec_addr).ok_or_else(|| {
                L0Error::Zebin(format!(
                    "symbol `{name}` address 0x{:x} precedes section address 0x{sec_addr:x}",
                    sym.address()
                ))
            })?;
            let rel = usize::try_from(rel_u64)
                .map_err(|_| L0Error::Zebin(format!("symbol `{name}` offset exceeds usize")))?;
            let size = usize::try_from(sym.size())
                .map_err(|_| L0Error::Zebin(format!("symbol `{name}` size exceeds usize")))?;
            if indexed.insert(blob_idx, (rel, size)).is_some() {
                return Err(L0Error::Zebin(format!(
                    "duplicate SPIR-V offload symbol index {blob_idx}"
                )));
            }
        }

        if indexed.is_empty() {
            return Err(L0Error::Zebin(format!(
                "no `.sycl_offloading.<N>.data` symbols found in `{SYCL_SPIR64_OFFLOAD_SECTION}`"
            )));
        }

        let mut blobs = Vec::with_capacity(indexed.len());
        for (blob_idx, (rel, size)) in indexed {
            let end = rel.checked_add(size).ok_or_else(|| {
                L0Error::Zebin(format!("SPIR-V blob {blob_idx} offset/size overflow"))
            })?;
            let slice = sec_data.get(rel..end).ok_or_else(|| {
                L0Error::Zebin(format!(
                    "SPIR-V blob {blob_idx} range {rel}..{end} out of bounds (section len {})",
                    sec_data.len()
                ))
            })?;
            let is_esimd = classify_spirv_esimd(slice)?;
            blobs.push(SpirvBlob {
                bytes: slice.to_vec(),
                is_esimd,
            });
        }

        Ok(Self { blobs })
    }
}

fn find_elf_magic(haystack: &[u8]) -> Option<usize> {
    haystack.windows(4).position(|w| w == b"\x7fELF")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ze_info_and_filters_explicit_args() {
        let yaml = r"---
version: '1.74'
kernels:
  - name: test_kernel
    execution_env:
      barrier_count: 1
      grf_count: 128
      simd_size: 1
      slm_size: 1024
    payload_arguments:
      - arg_type: arg_byvalue
        offset: 24
        size: 8
        arg_index: 0
      - arg_type: arg_bypointer
        offset: 32
        size: 8
        arg_index: 1
        addrspace: global
        access_type: readwrite
      - arg_type: local_size
        offset: 0
        size: 12
";
        let info = parse_ze_info(yaml).expect("parse");
        assert_eq!(info.version, "1.74");
        assert_eq!(info.kernels.len(), 1);
        let k = &info.kernels[0];
        assert_eq!(k.execution_env.grf_count, 128);
        assert_eq!(k.execution_env.slm_size, 1024);
        let explicit = k.explicit_args();
        assert_eq!(explicit.len(), 2);
        assert_eq!(explicit[0].arg_index, Some(0));
        assert_eq!(explicit[1].arg_index, Some(1));
        assert_eq!(explicit[1].arg_type, "arg_bypointer");
    }

    fn encode_spirv_words(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn classify_spirv_esimd_detects_vector_compute_intel_and_rejects_malformed() {
        let esimd = encode_spirv_words(&[
            SPIRV_MAGIC,
            0x0001_0500,
            0,
            16,
            0,
            (2u32 << 16) | u32::from(SPIRV_OP_CAPABILITY),
            6, // Kernel
            (2u32 << 16) | u32::from(SPIRV_OP_CAPABILITY),
            SPIRV_CAPABILITY_VECTOR_COMPUTE_INTEL,
            (1u32 << 16) | 0x00fd, // OpReturn
        ]);
        assert!(classify_spirv_esimd(&esimd).expect("esimd"));

        let sycl = encode_spirv_words(&[
            SPIRV_MAGIC,
            0x0001_0500,
            0,
            16,
            0,
            (2u32 << 16) | u32::from(SPIRV_OP_CAPABILITY),
            6, // Kernel only
            (2u32 << 16) | u32::from(SPIRV_OP_CAPABILITY),
            4, // Addresses
        ]);
        assert!(!classify_spirv_esimd(&sycl).expect("sycl"));

        // Invalid magic, unaligned length, truncated header, zero word_count, out-of-bounds count.
        let bad_magic = encode_spirv_words(&[0xDEAD_BEEF, 0, 0, 0, 0]);
        assert!(classify_spirv_esimd(&bad_magic).is_err());
        assert!(classify_spirv_esimd(&esimd[..18]).is_err());
        assert!(classify_spirv_esimd(&esimd[..16]).is_err());
        let zero_wc = encode_spirv_words(&[SPIRV_MAGIC, 0, 0, 0, 0, 17]);
        assert!(classify_spirv_esimd(&zero_wc).is_err());
        let oob_wc = encode_spirv_words(&[
            SPIRV_MAGIC,
            0,
            0,
            0,
            0,
            (4u32 << 16) | u32::from(SPIRV_OP_CAPABILITY),
            6,
        ]);
        assert!(classify_spirv_esimd(&oob_wc).is_err());
    }
}
