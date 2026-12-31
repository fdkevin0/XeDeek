//! Offline `.zebin` (`EM_INTELGT` = `0xcd`) ELF extractor and `.ze_info` YAML parser.
//!
//! Extracts native Intel Arc AOT binaries directly from `icpx -fsycl-targets=spir64_gen`
//! `.o` object files (`__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen_image-unknown-unknown`)
//! so `xedeek-gpu` can load them via `zeModuleCreate(ZE_MODULE_FORMAT_NATIVE)` with zero
//! runtime dependency on `libsycl`.

use std::collections::BTreeMap;
use std::path::Path;

use object::{Object, ObjectSection, ObjectSymbol};
use serde::Deserialize;

use crate::error::{L0Error, L0Result};

/// ELF `e_machine` constant for Intel Graphics Technology (`EM_INTELGT`).
pub(crate) const EM_INTELGT: u16 = 0x00cd;
/// Section name emitted by `icpx -fsycl-targets=spir64_gen` for AOT GPU images.
pub(crate) const SYCL_GEN_OFFLOAD_SECTION: &str =
    "__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen_image-unknown-unknown";
/// Section name emitted by `icpx -shared -fsycl-targets=spir64` for SPIR-V IL images.
pub(crate) const SYCL_SPIR64_OFFLOAD_SECTION: &str = "__CLANG_OFFLOAD_BUNDLE__sycl-spir64";
/// Section name inside a `.zebin` ELF containing kernel execution and argument metadata.
pub(crate) const ZE_INFO_SECTION: &str = ".ze_info";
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
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ZeKernelInfo {
    /// Exact mangled kernel symbol name passed to `zeKernelCreate` / `.text.<name>`.
    pub name: String,
    /// Hardware execution environment (GRF count, SIMD width, SLM size, barriers, DPAS, EU fusion).
    #[serde(default)]
    pub execution_env: ZeExecutionEnv,
    /// Explicit and implicit cross-thread payload arguments.
    #[serde(default)]
    pub payload_arguments: Vec<ZePayloadArg>,
    /// Implicit per-thread payload arguments (`packed_local_ids`, `local_id`).
    #[serde(default)]
    pub per_thread_payload_arguments: Vec<ZePerThreadPayloadArg>,
    /// Optional compiler user attributes (`intel_reqd_sub_group_size`, walk order).
    #[serde(default)]
    pub user_attributes: ZeUserAttributes,
}

/// Known implicit runtime argument kinds in `.ze_info` (`payload_arguments` and
/// `per_thread_payload_arguments`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZeImplicitArgKind {
    /// Enqueued work-group local size (`[u32; 3]`, 12 bytes).
    EnqueuedLocalSize,
    /// Global ID offset (`[u32; 3]`, 12 bytes).
    GlobalIdOffset,
    /// Global NDRange size (`[u32; 3]`, 12 bytes).
    GlobalSize,
    /// Per-thread expanded local IDs (`per_thread_payload_arguments`: `local_id`).
    LocalId,
    /// Work-group local size (`[u32; 3]`, 12 bytes).
    LocalSize,
    /// Per-thread packed 16-bit `(x, y, z)` local IDs (`packed_local_ids`, 6 bytes).
    PackedLocalIds,
    /// Stateless per-thread private memory base pointer (8 bytes).
    PrivateBaseStateless,
}

impl ZeImplicitArgKind {
    /// Parse a `.ze_info` implicit `arg_type` string into its typed kind.
    #[must_use]
    pub fn from_arg_type(arg_type: &str) -> Option<Self> {
        match arg_type {
            "enqueued_local_size" => Some(Self::EnqueuedLocalSize),
            "global_id_offset" => Some(Self::GlobalIdOffset),
            "global_size" => Some(Self::GlobalSize),
            "local_id" => Some(Self::LocalId),
            "local_size" => Some(Self::LocalSize),
            "packed_local_ids" => Some(Self::PackedLocalIds),
            "private_base_stateless" => Some(Self::PrivateBaseStateless),
            _ => None,
        }
    }

    /// Canonical `.ze_info` string identifier for this implicit argument kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EnqueuedLocalSize => "enqueued_local_size",
            Self::GlobalIdOffset => "global_id_offset",
            Self::GlobalSize => "global_size",
            Self::LocalId => "local_id",
            Self::LocalSize => "local_size",
            Self::PackedLocalIds => "packed_local_ids",
            Self::PrivateBaseStateless => "private_base_stateless",
        }
    }
}

/// Typed implicit argument slot required by a kernel at dispatch time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeImplicitArg {
    /// Implicit argument kind.
    pub kind: ZeImplicitArgKind,
    /// Byte offset inside the cross-thread or per-thread payload buffer.
    pub offset: u32,
    /// Byte size of the slot.
    pub size: u32,
    /// `true` for `per_thread_payload_arguments`, `false` for cross-thread `payload_arguments`.
    pub per_thread: bool,
}

/// Per-thread payload argument entry from `.ze_info` (`per_thread_payload_arguments`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct ZePerThreadPayloadArg {
    /// Implicit per-thread argument kind (`packed_local_ids` or `local_id`).
    pub arg_type: String,
    /// Byte offset inside the per-thread payload.
    #[serde(default)]
    pub offset: u32,
    /// Byte size of the per-thread argument.
    #[serde(default)]
    pub size: u32,
}

/// Compiler user attributes attached to a kernel in `.ze_info`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct ZeUserAttributes {
    /// Required sub-group SIMD width (`intel_reqd_sub_group_size`).
    #[serde(default)]
    pub intel_reqd_sub_group_size: Option<u32>,
    /// Required work-group walk order (`intel_reqd_workgroup_walk_order`).
    #[serde(default)]
    pub intel_reqd_workgroup_walk_order: Option<[u32; 3]>,
    /// Required work-group dimensions (`reqd_work_group_size`), when present.
    #[serde(default)]
    pub reqd_work_group_size: Option<[u32; 3]>,
}

/// Complete set of `.ze_info` `execution_env` YAML keys parsed by [`ZeExecutionEnv`].
#[cfg(test)]
pub(crate) const KNOWN_EXECUTION_ENV_KEYS: &[&str] = &[
    "barrier_count",
    "disable_mid_thread_preemption",
    "eu_thread_count",
    "grf_count",
    "has_4gb_buffers",
    "has_dpas",
    "has_no_stateless_write",
    "indirect_stateless_count",
    "inline_data_payload_size",
    "offset_to_skip_per_thread_data_load",
    "require_disable_eufusion",
    "simd_size",
    "slm_size",
    "subgroup_independent_forward_progress",
    "work_group_walk_order_dimensions",
];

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
    /// Collect all implicit runtime arguments from both `payload_arguments` (entries
    /// without `arg_index`) and `per_thread_payload_arguments`, rejecting unknown kinds.
    pub fn implicit_args(&self) -> L0Result<Vec<ZeImplicitArg>> {
        collect_implicit_args(self)
    }

    /// Required byte size of the cross-thread constant payload buffer (`max(offset + size)`
    /// across all `payload_arguments`, `0` if empty).
    #[must_use]
    pub fn cross_thread_payload_size(&self) -> u32 {
        self.payload_arguments
            .iter()
            .map(|a| a.offset.saturating_add(a.size))
            .max()
            .unwrap_or(0)
    }

    /// Effective hardware work-group walk order `[dim0, dim1, dim2]`, preferring
    /// `execution_env.work_group_walk_order_dimensions` and falling back to
    /// `user_attributes.intel_reqd_workgroup_walk_order`.
    #[must_use]
    pub fn work_group_walk_order(&self) -> Option<[u32; 3]> {
        resolve_work_group_walk_order(self)
    }
}

fn collect_implicit_args(kernel: &ZeKernelInfo) -> L0Result<Vec<ZeImplicitArg>> {
    let mut out = Vec::new();
    for arg in kernel
        .payload_arguments
        .iter()
        .filter(|a| a.arg_index.is_none())
    {
        let kind = ZeImplicitArgKind::from_arg_type(&arg.arg_type).ok_or_else(|| {
            L0Error::Zebin(format!(
                "kernel `{}` has unknown implicit payload_argument `{}`",
                kernel.name, arg.arg_type
            ))
        })?;
        out.push(ZeImplicitArg {
            kind,
            offset: arg.offset,
            size: arg.size,
            per_thread: false,
        });
    }
    for arg in &kernel.per_thread_payload_arguments {
        let kind = ZeImplicitArgKind::from_arg_type(&arg.arg_type).ok_or_else(|| {
            L0Error::Zebin(format!(
                "kernel `{}` has unknown per_thread_payload_argument `{}`",
                kernel.name, arg.arg_type
            ))
        })?;
        out.push(ZeImplicitArg {
            kind,
            offset: arg.offset,
            size: arg.size,
            per_thread: true,
        });
    }
    Ok(out)
}

fn resolve_work_group_walk_order(kernel: &ZeKernelInfo) -> Option<[u32; 3]> {
    kernel
        .execution_env
        .work_group_walk_order_dimensions
        .or(kernel.user_attributes.intel_reqd_workgroup_walk_order)
}

/// Kernel execution environment from `.ze_info`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "Mirrors Intel IGC .ze_info execution_env hardware flags"
)]
pub struct ZeExecutionEnv {
    /// Number of hardware barriers used by the kernel.
    #[serde(default)]
    pub barrier_count: u32,
    /// General-purpose register file (GRF) count per thread.
    #[serde(default)]
    pub grf_count: u32,
    /// Hardware SIMD width (`1` for ESIMD, `8`/`16`/`32` for SIMT).
    #[serde(default)]
    pub simd_size: u32,
    /// Static shared local memory (SLM) allocation in bytes.
    #[serde(default)]
    pub slm_size: u32,
    /// True when the kernel executes XMX systolic DPAS instructions (`COMPUTE_WALKER` systolic mode).
    #[serde(default)]
    pub has_dpas: bool,
    /// True when fused-EU dispatch must be disabled (`CFE_STATE` `Fused EU Dispatch`).
    #[serde(default)]
    pub require_disable_eufusion: bool,
    /// True when mid-thread preemption must be disabled (`INTERFACE_DESCRIPTOR_DATA`).
    #[serde(default)]
    pub disable_mid_thread_preemption: bool,
    /// True when subgroups require independent forward progress.
    #[serde(default)]
    pub subgroup_independent_forward_progress: bool,
    /// Inline data payload size in bytes passed directly in `COMPUTE_WALKER` inline data (`0` or `32`).
    #[serde(default)]
    pub inline_data_payload_size: u32,
    /// Byte offset into kernel binary to skip per-thread payload load prolog.
    #[serde(default)]
    pub offset_to_skip_per_thread_data_load: u32,
    /// Hardware EU thread count override when specified (`0` if omitted).
    #[serde(default)]
    pub eu_thread_count: u32,
    /// Preferred hardware work-group walk order `[dim0, dim1, dim2]`.
    #[serde(default)]
    pub work_group_walk_order_dimensions: Option<[u32; 3]>,
    /// True when the kernel performs no stateless global writes.
    #[serde(default)]
    pub has_no_stateless_write: bool,
    /// Number of indirect stateless pointer accesses referenced by the kernel.
    #[serde(default)]
    pub indirect_stateless_count: u32,
    /// True when the kernel addresses >4 GiB stateless buffers (`has_4gb_buffers`).
    #[serde(default)]
    pub has_4gb_buffers: bool,
}

/// Single kernel payload argument entry from `.ze_info`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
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
    /// Addressing mode (`stateless`, `bindless`, etc.) for pointer arguments.
    #[serde(default)]
    pub addrmode: Option<String>,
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
/// use xedeek_gpu::parse_ze_info;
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
/// # Ok::<(), xedeek_gpu::L0Error>(())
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

/// Extracted machine-code `.text.<kernel>` section from a `.zebin` ELF.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZebinKernelText<'a> {
    /// Exact mangled kernel name (matching [`ZeKernelInfo::name`]).
    pub name: String,
    /// Raw Intel GEN ISA machine-code bytes from `.text.<name>`.
    pub bytes: &'a [u8],
}

/// Extract all `.text.<kernel>` machine-code sections from a `.zebin` ELF byte slice
/// without copying the ISA bytes.
pub fn extract_zebin_kernel_texts(zebin_bytes: &[u8]) -> L0Result<Vec<ZebinKernelText<'_>>> {
    let elf = object::File::parse(zebin_bytes)
        .map_err(|e| L0Error::Zebin(format!("failed to parse .zebin ELF: {e}")))?;
    let mut texts = Vec::new();
    for section in elf.sections() {
        let Ok(sec_name) = section.name() else {
            continue;
        };
        let Some(kernel_name) = sec_name.strip_prefix(".text.") else {
            continue;
        };
        if kernel_name.is_empty() {
            continue;
        }
        let bytes = section.data().map_err(|e| {
            L0Error::Zebin(format!(
                "failed to read section `{sec_name}` in .zebin: {e}"
            ))
        })?;
        texts.push(ZebinKernelText {
            name: kernel_name.to_owned(),
            bytes,
        });
    }
    Ok(texts)
}

/// Extract the `.ze_info` YAML metadata from a standalone `.zebin` ELF byte slice.
pub(crate) fn parse_zebin_blob(zebin_bytes: &[u8]) -> L0Result<ZebinBlob> {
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
pub(crate) fn validate_spirv_header(bytes: &[u8]) -> L0Result<()> {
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
pub(crate) fn classify_spirv_esimd(bytes: &[u8]) -> L0Result<bool> {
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

    const FULL_ZE_INFO_YAML: &str = r"---
version: '1.74'
kernels:
  - name: full_dpas_kernel
    execution_env:
      barrier_count: 1
      disable_mid_thread_preemption: true
      eu_thread_count: 8
      grf_count: 128
      has_4gb_buffers: true
      has_dpas: true
      has_no_stateless_write: true
      indirect_stateless_count: 12
      inline_data_payload_size: 32
      offset_to_skip_per_thread_data_load: 192
      require_disable_eufusion: true
      simd_size: 16
      slm_size: 4096
      subgroup_independent_forward_progress: true
      work_group_walk_order_dimensions: [ 0, 1, 2 ]
    payload_arguments:
      - arg_type: local_size
        offset: 0
        size: 12
      - arg_type: enqueued_local_size
        offset: 12
        size: 12
      - arg_type: global_id_offset
        offset: 24
        size: 12
      - arg_type: global_size
        offset: 36
        size: 12
      - arg_type: private_base_stateless
        offset: 48
        size: 8
      - arg_type: arg_bypointer
        offset: 64
        size: 8
        arg_index: 0
        addrmode: stateless
        addrspace: global
        access_type: readwrite
    per_thread_payload_arguments:
      - arg_type: packed_local_ids
        offset: 0
        size: 6
      - arg_type: local_id
        offset: 64
        size: 96
    user_attributes:
      intel_reqd_sub_group_size: 16
      intel_reqd_workgroup_walk_order: [ 0, 1, 2 ]
";

    fn implicit_slot(
        kind: ZeImplicitArgKind,
        offset: u32,
        size: u32,
        per_thread: bool,
    ) -> ZeImplicitArg {
        ZeImplicitArg {
            kind,
            offset,
            size,
            per_thread,
        }
    }

    #[test]
    fn parses_all_execution_env_fields_and_all_seven_implicit_arg_kinds() {
        let info = parse_ze_info(FULL_ZE_INFO_YAML).expect("parse full .ze_info");
        let k = &info.kernels[0];
        assert_eq!(
            k.execution_env,
            ZeExecutionEnv {
                barrier_count: 1,
                grf_count: 128,
                simd_size: 16,
                slm_size: 4096,
                has_dpas: true,
                require_disable_eufusion: true,
                disable_mid_thread_preemption: true,
                subgroup_independent_forward_progress: true,
                inline_data_payload_size: 32,
                offset_to_skip_per_thread_data_load: 192,
                eu_thread_count: 8,
                work_group_walk_order_dimensions: Some([0, 1, 2]),
                has_no_stateless_write: true,
                indirect_stateless_count: 12,
                has_4gb_buffers: true,
            }
        );
        assert_eq!(k.explicit_args()[0].addrmode.as_deref(), Some("stateless"));
        assert_eq!(k.cross_thread_payload_size(), 72);
        assert_eq!(k.user_attributes.intel_reqd_sub_group_size, Some(16));
        assert_eq!(
            k.user_attributes.intel_reqd_workgroup_walk_order,
            Some([0, 1, 2])
        );
        assert_eq!(
            k.implicit_args().expect("all 7 implicit kinds"),
            vec![
                implicit_slot(ZeImplicitArgKind::LocalSize, 0, 12, false),
                implicit_slot(ZeImplicitArgKind::EnqueuedLocalSize, 12, 12, false),
                implicit_slot(ZeImplicitArgKind::GlobalIdOffset, 24, 12, false),
                implicit_slot(ZeImplicitArgKind::GlobalSize, 36, 12, false),
                implicit_slot(ZeImplicitArgKind::PrivateBaseStateless, 48, 8, false),
                implicit_slot(ZeImplicitArgKind::PackedLocalIds, 0, 6, true),
                implicit_slot(ZeImplicitArgKind::LocalId, 64, 96, true),
            ]
        );
    }

    #[test]
    fn implicit_args_rejects_unrecognized_arg_type() {
        let yaml = r"---
version: '1.74'
kernels:
  - name: bad_implicit
    payload_arguments:
      - arg_type: mystery_implicit_arg
        offset: 0
        size: 8
";
        let info = parse_ze_info(yaml).expect("parse yaml");
        let err = info.kernels[0].implicit_args().unwrap_err();
        assert!(err.to_string().contains("mystery_implicit_arg"));
    }

    fn locate_real_acm_pack() -> Option<std::path::PathBuf> {
        if let Some(dir) = std::env::var_os("XEDEEK_KERNELS_DIR").filter(|d| !d.is_empty()) {
            let p = std::path::PathBuf::from(dir);
            let candidate = if p.is_file() {
                p
            } else {
                p.join(crate::pack::unit::DEFAULT_PACK_FILENAME)
            };
            return candidate.is_file().then_some(candidate);
        }
        let repo_pack = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../kernels")
            .join(crate::pack::unit::DEFAULT_PACK_FILENAME);
        repo_pack.is_file().then_some(repo_pack)
    }

    fn verify_real_pack_or_offline_fallback() -> (usize, usize, usize) {
        let Some(pack_path) = locate_real_acm_pack() else {
            // Offline fallback when pack is absent (e.g. XEDEEK_KERNELS_DIR=/tmp or clean CI).
            assert_eq!(KNOWN_EXECUTION_ENV_KEYS.len(), 15);
            return (0, 0, 0);
        };
        let pack = crate::pack::zebin_pack::ZebinPack::from_file(&pack_path)
            .expect("load xedeek_acm_g10.zebin_pack");
        let known: std::collections::HashSet<&str> =
            KNOWN_EXECUTION_ENV_KEYS.iter().copied().collect();
        let mut elf_count = 0usize;
        let mut kernel_count = 0usize;
        let mut unrecognized_keys = Vec::new();
        let mut seen_implicit = std::collections::HashSet::new();
        for entry in pack.into_entries() {
            for blob in &entry.bundle.blobs {
                elf_count += 1;
                let elf = object::File::parse(blob.bytes.as_slice()).expect("parse zebin ELF");
                let raw = elf
                    .section_by_name(ZE_INFO_SECTION)
                    .expect(".ze_info")
                    .data()
                    .expect(".ze_info bytes");
                let yaml_text = std::str::from_utf8(raw).expect("utf8 .ze_info");
                let doc: serde_yaml_ng::Value =
                    serde_yaml_ng::from_str(yaml_text).expect("raw yaml");
                if let Some(kernels) = doc
                    .get("kernels")
                    .and_then(serde_yaml_ng::Value::as_sequence)
                {
                    for k in kernels {
                        if let Some(env) = k
                            .get("execution_env")
                            .and_then(serde_yaml_ng::Value::as_mapping)
                        {
                            for key in env.keys() {
                                if let Some(s) = key.as_str() {
                                    if !known.contains(s) {
                                        unrecognized_keys.push(s.to_owned());
                                    }
                                }
                            }
                        }
                    }
                }
                let parsed = parse_ze_info_from_zebin(&blob.bytes).expect("parse full .ze_info");
                let texts =
                    extract_zebin_kernel_texts(&blob.bytes).expect("extract .text.<kernel>");
                let text_names: std::collections::HashSet<&str> =
                    texts.iter().map(|t| t.name.as_str()).collect();
                for k in &parsed.kernels {
                    kernel_count += 1;
                    assert!(
                        text_names.contains(k.name.as_str()),
                        "missing .text.<kernel> for {}",
                        k.name
                    );
                    for imp in k.implicit_args().expect("all implicit args recognized") {
                        seen_implicit.insert(imp.kind);
                    }
                }
            }
        }
        assert!(
            unrecognized_keys.is_empty(),
            "unrecognized execution_env keys: {unrecognized_keys:?}"
        );
        assert_eq!(elf_count, 36);
        assert_eq!(kernel_count, 480);
        assert_eq!(seen_implicit.len(), 7);
        (elf_count, kernel_count, seen_implicit.len())
    }

    #[test]
    fn real_zebin_pack_has_zero_unrecognized_execution_env_or_implicit_args() {
        let (elfs, kernels, implicit_kinds) = verify_real_pack_or_offline_fallback();
        assert!(elfs == 0 || (elfs == 36 && kernels == 480 && implicit_kinds == 7));
    }
}
