//! Streaming per-generation ([`XeGen`]) batch buffer encoder and synchronous CCS/BCS
//! dispatcher built exclusively on `@generated` Mesa `gen125.xml` / `xe2.xml` packet encoders.
//!
//! Packets whose `xe2.xml` definition is inherited verbatim from `gen125.xml`
//! (`STATE_BASE_ADDRESS`, `MI_FLUSH_DW`, `MI_STORE_DATA_IMM`, `MI_BATCH_BUFFER_START/END`)
//! are encoded with `packets_gen` for both generations, as is `PIPE_CONTROL`: every flag used
//! here keeps its bit position, and DW1 bit 5 (`DC Flush Enable` on Gen12.5) is Xe2's
//! `Force Device Coherency`, which Mesa sets for the same data-cache-flush intent.
//!
//! Synchronization uses GPU `MI_STORE_DATA_IMM` + `DRM_IOCTL_XE_WAIT_USER_FENCE` only
//! (never GPU `MI_SEMAPHORE_WAIT` polling CPU memory over PCIe).

use std::sync::atomic::{fence, AtomicU64, Ordering};

use crate::error::{L0Error, L0Result};
use crate::pack::zebin::{ZeImplicitArgKind, ZeKernelInfo};

use super::device::{align_up, XeDevice, XeGen, DEFAULT_WAIT_TIMEOUT_NS};
use super::heap::{InstructionHeap, LoadedKernel};
use super::mem::{XeBuffer, XeBufferPlacement};
use super::packets_gen::{
    pref_slm_allocation_size, CfeState, ComputeWalker, ComputeWalkerBody, InterfaceDescriptorData,
    MiBatchBufferEnd, MiFlushDw, MiStoreDataImm, PipeControl, PipelineSelect, PostsyncData,
    StateBaseAddress, StateComputeMode, XyBlockCopyBlt,
};
use super::packets_gen20 as xe2;
use super::uapi::{DrmXeSync, DRM_XE_UFENCE_WAIT_OP_GTE};

/// Mapped coherent host ring size (`2 MiB`, zero VRAM cost).
const RING_BO_BYTES: usize = 2 * 1024 * 1024;
/// Offset of the Indirect Object Heap (IOH) region inside the ring BO.
const IOH_BASE_OFFSET: usize = 4096;
/// Byte size of the IOH region (`1 MiB - 4 KiB`).
const IOH_LIMIT_OFFSET: usize = 1024 * 1024;
/// Offset of the Command Batch Buffer region inside the ring BO.
const CMD_BASE_OFFSET: usize = 1024 * 1024;
/// Byte offset inside the fence page for GPU-emitted `MI_STORE_DATA_IMM` timeline fence.
const BATCH_FENCE_OFFSET: usize = 0;
/// Byte offset inside the fence page for `xe.ko` `DRM_XE_SYNC_TYPE_USER_FENCE`.
const KMD_FENCE_OFFSET: usize = 8;
/// Dummy resident private/scratch VRAM BO (`64 KiB`) backing `private_base_stateless`.
const PRIVATE_SCRATCH_BYTES: usize = 64 * 1024;
/// Arc A770 maximum hardware threads across 32 Xe-cores (`32 * 16 EUs * 8 threads`).
const DG2_MAX_HARDWARE_THREADS: u32 = 4096;
/// Largest BMG-G21 SKU (B580 / Pro B60) hardware threads (`20 Xe2-cores * 8 XVEs * 8 threads`).
const BMG_G21_MAX_HARDWARE_THREADS: u32 = 1280;
/// 64-byte command / indirect data alignment required by `COMPUTE_WALKER`.
const INDIRECT_DATA_ALIGN: usize = 64;
/// 2D linear copy row width (`4096` pixels × `16 B/pixel` = `64 KiB` rows) for `XY_BPP_128_BIT`.
const BLT_128B_PIXEL_BYTES: usize = 16;
const BLT_128B_ROW_PIXELS: usize = 4096;
const BLT_128B_ROW_BYTES: usize = BLT_128B_ROW_PIXELS * BLT_128B_PIXEL_BYTES;
/// Fallback 8-bit linear row width (`4096 B`) for unaligned addresses or `< 16 B` tails.
const BLT_8B_ROW_BYTES: usize = 4096;
/// Maximum rows per single `XY_BLOCK_COPY_BLT` packet (`14-bit` height field -> `16384`).
const BLT_MAX_ROWS: usize = 16384;

/// 7-bit `MEMORY_OBJECT_CONTROL_STATE` packet field (`index << 1`, bit 0 = encrypted `0`).
const fn mocs_field(index: u32) -> u32 {
    index << 1
}

/// Byte offset of `COMPUTE_WALKER` inline data from the packet start: one header DW plus the
/// `COMPUTE_WALKER_BODY` `Inline Data` group DW (`gen125.xml`: 30, `xe2.xml`: 31).
#[must_use]
pub const fn walker_inline_data_byte_offset(gen: XeGen) -> usize {
    match gen {
        XeGen::Gen125 => 31 * 4,
        XeGen::Xe2 => 32 * 4,
    }
}

/// GRF register width in bytes (one runtime-packed local-ID block per hardware thread).
const fn grf_bytes(gen: XeGen) -> usize {
    match gen {
        XeGen::Gen125 => 32,
        XeGen::Xe2 => 64,
    }
}

/// Explicit user kernel argument supplied to [`XeDispatcher::dispatch_kernel`].
#[derive(Debug, Clone, Copy)]
pub enum XeKernelArg<'a> {
    /// 64-bit GPU virtual address (`arg_bypointer`).
    DevicePtr(u64),
    /// By-value scalar or `#[repr(C)]` POD struct bytes (`arg_byvalue`).
    ByValue(&'a [u8]),
}

impl XeKernelArg<'_> {
    /// Construct a by-value argument from any `Copy` POD value's raw byte representation.
    ///
    /// # Safety
    /// `T` must have no uninitialized padding bytes read by the kernel (standard `#[repr(C)]` POD).
    #[must_use]
    pub fn from_pod<T: Copy>(val: &T) -> XeKernelArg<'_> {
        // SAFETY: Reading the byte representation of a live `Copy` POD reference for kernel upload.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                std::ptr::from_ref(val).cast::<u8>(),
                std::mem::size_of::<T>(),
            )
        };
        XeKernelArg::ByValue(bytes)
    }
}

/// Packed Indirect Object Heap payload + inline data ready for `COMPUTE_WALKER`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedDispatchPayload {
    /// 64-byte-aligned IOH byte buffer (`cross_thread_remainder || per_thread_local_ids`).
    pub ioh_bytes: Vec<u8>,
    /// Optional 32-byte inline parameter block placed directly in `COMPUTE_WALKER`.
    pub inline_data: [u32; 8],
    /// True when `COMPUTE_WALKER` must set `emit_inline_parameter`.
    pub emit_inline_parameter: bool,
    /// True when local IDs were packed into `ioh_bytes` by the runtime (ESIMD `simd_size == 1`).
    pub local_ids_by_runtime: bool,
    /// Number of hardware threads per work-group (`INTERFACE_DESCRIPTOR_DATA`).
    pub threads_per_wg: u32,
}

/// Encode `INTERFACE_DESCRIPTOR_DATA.SharedLocalMemorySize` from SLM bytes (Xe2 extends the
/// Gen12.5 `0K..=64K` encodings with `96K..=384K`).
#[must_use]
pub const fn encode_slm_size(gen: XeGen, slm_bytes: u32) -> u32 {
    if slm_bytes == 0 {
        InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_0K
    } else if slm_bytes <= 1024 {
        InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_1K
    } else if slm_bytes <= 2048 {
        InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_2K
    } else if slm_bytes <= 4096 {
        InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_4K
    } else if slm_bytes <= 8192 {
        InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_8K
    } else if slm_bytes <= 16384 {
        InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_16K
    } else if slm_bytes <= 32768 {
        InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_32K
    } else if matches!(gen, XeGen::Gen125) || slm_bytes <= 65536 {
        InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_64K
    } else if slm_bytes <= 96 * 1024 {
        xe2::InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_96K
    } else if slm_bytes <= 128 * 1024 {
        xe2::InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_128K
    } else if slm_bytes <= 192 * 1024 {
        xe2::InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_192K
    } else if slm_bytes <= 256 * 1024 {
        xe2::InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_256K
    } else {
        xe2::InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_384K
    }
}

/// Encode per-DSS `INTERFACE_DESCRIPTOR_DATA.PreferredSlmAllocationSize`
/// (`PREF_SLM_ALLOCATION_SIZE`, whose values differ between Gen12.5 and Xe2), sizing total
/// SLM across concurrent workgroups per Xe-core matching Intel NEO/Mesa occupancy rules.
#[must_use]
pub const fn encode_preferred_slm_size(gen: XeGen, slm_bytes: u32, threads_per_wg: u32) -> u32 {
    use xe2::pref_slm_allocation_size as x2;
    if slm_bytes == 0 {
        return match gen {
            // DG2 `PREF_SLM_ALLOCATION_SIZE::SLM_ENCODES_0K = 8` explicitly reclaims all 128 KiB
            // per Xe-core for L1 data cache after prior SLM-using kernels (matching Intel NEO).
            XeGen::Gen125 => pref_slm_allocation_size::SLM_ENCODES_0K,
            XeGen::Xe2 => x2::SLM_ENCODES_0K,
        };
    }
    let t = if threads_per_wg == 0 {
        1
    } else {
        threads_per_wg
    };
    let max_threads = match gen {
        XeGen::Gen125 => 128,
        XeGen::Xe2 => 64,
    };
    let raw_wgs = max_threads / t;
    let wgs_per_dss = if raw_wgs < 1 {
        1
    } else if raw_wgs > 16 {
        16
    } else {
        raw_wgs
    };
    let desired = slm_bytes.saturating_mul(wgs_per_dss);
    match gen {
        XeGen::Gen125 => match desired.div_ceil(16 * 1024) {
            0..=1 => pref_slm_allocation_size::SLM_ENCODES_16K,
            2 => pref_slm_allocation_size::SLM_ENCODES_32K,
            3..=4 => pref_slm_allocation_size::SLM_ENCODES_64K,
            5..=6 => pref_slm_allocation_size::SLM_ENCODES_96K,
            _ => pref_slm_allocation_size::SLM_ENCODES_128K,
        },
        XeGen::Xe2 => match desired.div_ceil(16 * 1024) {
            0 => x2::SLM_ENCODES_0K,
            1 => x2::SLM_ENCODES_16K,
            2 => x2::SLM_ENCODES_32K,
            3..=4 => x2::SLM_ENCODES_64K,
            5..=6 => x2::SLM_ENCODES_96K,
            7..=8 => x2::SLM_ENCODES_128K,
            9..=10 => x2::SLM_ENCODES_160K,
            11..=12 => x2::SLM_ENCODES_192K,
            13..=14 => x2::SLM_ENCODES_224K,
            15..=16 => x2::SLM_ENCODES_256K,
            _ => x2::SLM_ENCODES_384K,
        },
    }
}

/// Encode `INTERFACE_DESCRIPTOR_DATA.NumberOfBarriers` (`BARRIER_SIZE_*`).
#[must_use]
pub const fn encode_barrier_count(barriers: u32) -> u32 {
    match barriers {
        0 => InterfaceDescriptorData::BARRIER_SIZE_NONE,
        1 => InterfaceDescriptorData::BARRIER_SIZE_B1,
        2 => InterfaceDescriptorData::BARRIER_SIZE_B2,
        3..=4 => InterfaceDescriptorData::BARRIER_SIZE_B4,
        5..=8 => InterfaceDescriptorData::BARRIER_SIZE_B8,
        9..=16 => InterfaceDescriptorData::BARRIER_SIZE_B16,
        17..=24 => InterfaceDescriptorData::BARRIER_SIZE_B24,
        _ => InterfaceDescriptorData::BARRIER_SIZE_B32,
    }
}

/// Map `.ze_info` `simd_size` (`1 | 8 | 16 | 32`) to `COMPUTE_WALKER` hardware SIMD enum.
///
/// Xe2 `SIMT16` / `SIMT32` share the Gen12.5 `SIMD16` / `SIMD32` values (Xe2 has no SIMD8).
#[must_use]
pub const fn encode_walker_simd(simd_size: u32) -> u32 {
    match simd_size {
        8 => ComputeWalkerBody::SIMD_SIZE_SIMD8,
        16 => ComputeWalkerBody::SIMD_SIZE_SIMD16,
        // Both ESIMD (`simd_size == 1`) and SIMT32 use `SIMD32` per Intel NEO `simd_helper.h`.
        _ => ComputeWalkerBody::SIMD_SIZE_SIMD32,
    }
}

/// Compute `COMPUTE_WALKER.ExecutionMask` matching Intel NEO `EncodeDispatchKernel`.
#[must_use]
pub const fn compute_execution_mask(simd_size: u32, work_group_items: u32) -> u32 {
    if simd_size <= 1 || simd_size >= 32 {
        if simd_size == 1 {
            return u32::MAX;
        }
        let rem = work_group_items & 31;
        return if rem == 0 {
            u32::MAX
        } else {
            (1u32 << rem) - 1
        };
    }
    let rem = work_group_items & (simd_size - 1);
    if rem == 0 {
        (1u32 << simd_size) - 1
    } else {
        (1u32 << rem) - 1
    }
}

/// Compute `COMPUTE_WALKER.WalkOrder` from `.ze_info` `[dim0, dim1, dim2]`.
#[must_use]
pub const fn encode_walk_order(order: Option<[u32; 3]>) -> u32 {
    match order {
        Some([0, 2, 1]) => ComputeWalkerBody::WALK_ORDER_WALK_021,
        Some([1, 0, 2]) => ComputeWalkerBody::WALK_ORDER_WALK_102,
        Some([1, 2, 0]) => ComputeWalkerBody::WALK_ORDER_WALK_120,
        Some([2, 0, 1]) => ComputeWalkerBody::WALK_ORDER_WALK_201,
        Some([2, 1, 0]) => ComputeWalkerBody::WALK_ORDER_WALK_210,
        _ => ComputeWalkerBody::WALK_ORDER_WALK_012,
    }
}

/// Pack explicit arguments, implicit cross-thread arguments, inline data, and ESIMD
/// `packed_local_ids` per-thread payload according to `kernel`'s `.ze_info` metadata.
pub fn pack_kernel_payload(
    gen: XeGen,
    kernel: &LoadedKernel,
    group_size: [u32; 3],
    group_count: [u32; 3],
    args: &[XeKernelArg<'_>],
    private_base_gpu_va: u64,
) -> L0Result<PackedDispatchPayload> {
    if group_size[0] == 0
        || group_size[1] == 0
        || group_size[2] == 0
        || group_count[0] == 0
        || group_count[1] == 0
        || group_count[2] == 0
    {
        return Err(L0Error::InvalidArgument(format!(
            "kernel `{}` grid dimensions must be non-zero (group_size={group_size:?}, \
             group_count={group_count:?})",
            kernel.name
        )));
    }
    if args.len() != kernel.explicit_schemas.len() {
        return Err(L0Error::InvalidArgument(format!(
            "kernel `{}` expects {} explicit args, got {}",
            kernel.name,
            kernel.explicit_schemas.len(),
            args.len()
        )));
    }

    let mut cross_thread = vec![0u8; kernel.cross_thread_size as usize];
    write_explicit_args(&kernel.ze_info, args, &mut cross_thread)?;
    write_implicit_cross_thread_args(
        kernel,
        group_size,
        group_count,
        private_base_gpu_va,
        &mut cross_thread,
    )?;

    let inline_req = kernel.ze_info.execution_env.inline_data_payload_size as usize;
    let (inline_data, emit_inline_parameter, ct_rem) =
        split_inline_payload(&cross_thread, inline_req);

    let wg_items = group_size[0]
        .checked_mul(group_size[1])
        .and_then(|v| v.checked_mul(group_size[2]))
        .ok_or_else(|| L0Error::InvalidArgument("work-group item count overflow".into()))?;
    let simd = kernel.ze_info.execution_env.simd_size.max(1);
    let threads_per_wg = if simd == 1 {
        wg_items
    } else {
        wg_items.div_ceil(simd)
    };

    let has_packed_local_ids = kernel
        .implicit_args
        .iter()
        .any(|a| a.per_thread && a.kind == ZeImplicitArgKind::PackedLocalIds);
    let local_ids_by_runtime = simd == 1 && has_packed_local_ids;

    let mut ioh_bytes = ct_rem.to_vec();
    if local_ids_by_runtime {
        append_simd1_packed_local_ids(
            &mut ioh_bytes,
            grf_bytes(gen),
            group_size,
            kernel.ze_info.work_group_walk_order(),
        )?;
    }

    let aligned_len = align_up(ioh_bytes.len() as u64, INDIRECT_DATA_ALIGN as u64)
        .ok_or_else(|| L0Error::InvalidArgument("IOH payload length overflow".into()))?
        as usize;
    ioh_bytes.resize(aligned_len, 0);

    Ok(PackedDispatchPayload {
        ioh_bytes,
        inline_data,
        emit_inline_parameter,
        local_ids_by_runtime,
        threads_per_wg,
    })
}

fn write_explicit_args(
    info: &ZeKernelInfo,
    args: &[XeKernelArg<'_>],
    cross_thread: &mut [u8],
) -> L0Result<()> {
    let ct_len = cross_thread.len();
    for slice_meta in &info.payload_arguments {
        let Some(arg_idx) = slice_meta.arg_index else {
            continue;
        };
        let arg_idx = arg_idx as usize;
        let dst_start = slice_meta.offset as usize;
        let dst_end = dst_start + slice_meta.size as usize;
        let dst = cross_thread.get_mut(dst_start..dst_end).ok_or_else(|| {
            L0Error::Zebin(format!(
                "kernel `{}` arg {arg_idx} offset {dst_start}..{dst_end} exceeds cross-thread \
                 buffer {ct_len}",
                info.name,
            ))
        })?;
        match (slice_meta.arg_type.as_str(), args[arg_idx]) {
            ("arg_bypointer", XeKernelArg::DevicePtr(va)) => {
                let bytes = va.to_le_bytes();
                let copy_len = dst.len().min(bytes.len());
                dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
            }
            ("arg_byvalue", XeKernelArg::ByValue(src)) => {
                let src_start = slice_meta.source_offset as usize;
                let src_end = src_start + slice_meta.size as usize;
                let part = src.get(src_start..src_end).ok_or_else(|| {
                    L0Error::InvalidArgument(format!(
                        "kernel `{}` arg {arg_idx} by-value buffer len {} too small for \
                         source slice {src_start}..{src_end}",
                        info.name,
                        src.len()
                    ))
                })?;
                dst.copy_from_slice(part);
            }
            (expected, supplied) => {
                return Err(L0Error::InvalidArgument(format!(
                    "kernel `{}` arg {arg_idx} type mismatch: expected `{expected}`, got \
                     {supplied:?}",
                    info.name
                )));
            }
        }
    }
    Ok(())
}

fn write_implicit_cross_thread_args(
    kernel: &LoadedKernel,
    group_size: [u32; 3],
    group_count: [u32; 3],
    private_base_gpu_va: u64,
    cross_thread: &mut [u8],
) -> L0Result<()> {
    let global_size = [
        group_size[0].saturating_mul(group_count[0]),
        group_size[1].saturating_mul(group_count[1]),
        group_size[2].saturating_mul(group_count[2]),
    ];
    for imp in kernel.implicit_args.iter().filter(|a| !a.per_thread) {
        let start = imp.offset as usize;
        let end = start + imp.size as usize;
        let dst = cross_thread.get_mut(start..end).ok_or_else(|| {
            L0Error::Zebin(format!(
                "kernel `{}` implicit {:?} range {start}..{end} out of bounds",
                kernel.name, imp.kind
            ))
        })?;
        match imp.kind {
            ZeImplicitArgKind::LocalSize | ZeImplicitArgKind::EnqueuedLocalSize => {
                write_u32_triple(dst, group_size);
            }
            ZeImplicitArgKind::GlobalSize => write_u32_triple(dst, global_size),
            ZeImplicitArgKind::GlobalIdOffset => write_u32_triple(dst, [0, 0, 0]),
            ZeImplicitArgKind::PrivateBaseStateless => {
                let bytes = private_base_gpu_va.to_le_bytes();
                let n = dst.len().min(bytes.len());
                dst[..n].copy_from_slice(&bytes[..n]);
            }
            ZeImplicitArgKind::LocalId | ZeImplicitArgKind::PackedLocalIds => {}
        }
    }
    Ok(())
}

fn write_u32_triple(dst: &mut [u8], vals: [u32; 3]) {
    let mut tmp = [0u8; 12];
    tmp[0..4].copy_from_slice(&vals[0].to_le_bytes());
    tmp[4..8].copy_from_slice(&vals[1].to_le_bytes());
    tmp[8..12].copy_from_slice(&vals[2].to_le_bytes());
    let n = dst.len().min(tmp.len());
    dst[..n].copy_from_slice(&tmp[..n]);
}

fn split_inline_payload(cross_thread: &[u8], inline_req: usize) -> ([u32; 8], bool, &[u8]) {
    if inline_req == 0 || cross_thread.is_empty() {
        return ([0u32; 8], false, cross_thread);
    }
    let take = inline_req.min(32).min(cross_thread.len());
    let mut raw = [0u8; 32];
    raw[..take].copy_from_slice(&cross_thread[..take]);
    let mut inline = [0u32; 8];
    for (idx, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
        inline[idx] = u32::from_le_bytes(*chunk);
    }
    (inline, true, &cross_thread[take..])
}

/// Emit Intel NEO `generateLocalIDsForSimdOne`: one GRF per thread containing
/// `[local_x: u16, local_y: u16, local_z: u16]` in walk order.
fn append_simd1_packed_local_ids(
    out: &mut Vec<u8>,
    grf_bytes: usize,
    group_size: [u32; 3],
    walk_order: Option<[u32; 3]>,
) -> L0Result<()> {
    let dims = match walk_order {
        Some([d0, d1, d2]) if d0 < 3 && d1 < 3 && d2 < 3 && d0 != d1 && d1 != d2 && d0 != d2 => {
            [d0 as usize, d1 as usize, d2 as usize]
        }
        _ => [0, 1, 2],
    };
    let n0 = group_size[dims[0]];
    let n1 = group_size[dims[1]];
    let n2 = group_size[dims[2]];
    let total = (n0 as usize)
        .checked_mul(n1 as usize)
        .and_then(|v| v.checked_mul(n2 as usize))
        .ok_or_else(|| L0Error::InvalidArgument("local ID grid overflow".into()))?;
    out.reserve(total * grf_bytes);

    for i2 in 0..n2 {
        for i1 in 0..n1 {
            for i0 in 0..n0 {
                let mut coords = [0u16; 3];
                coords[dims[0]] = i0 as u16;
                coords[dims[1]] = i1 as u16;
                coords[dims[2]] = i2 as u16;
                let start = out.len();
                out.resize(start + grf_bytes, 0);
                out[start..start + 2].copy_from_slice(&coords[0].to_le_bytes());
                out[start + 2..start + 4].copy_from_slice(&coords[1].to_le_bytes());
                out[start + 4..start + 6].copy_from_slice(&coords[2].to_le_bytes());
            }
        }
    }
    Ok(())
}

/// Encode BCS linear buffer copy packets (`XY_BLOCK_COPY_BLT` chunks + `MI_FLUSH_DW`).
pub fn encode_bcs_copy_packets(
    gen: XeGen,
    src_gpu_va: u64,
    src_placement: XeBufferPlacement,
    dst_gpu_va: u64,
    dst_placement: XeBufferPlacement,
    byte_len: usize,
    out: &mut Vec<u32>,
) -> L0Result<()> {
    encode_bcs_blits(
        gen,
        src_gpu_va,
        src_placement,
        dst_gpu_va,
        dst_placement,
        byte_len,
        out,
    )?;
    MiFlushDw {
        flush_llc: true,
        ..Default::default()
    }
    .emit(out);
    Ok(())
}

/// Encode `XY_BLOCK_COPY_BLT` chunks for a linear copy without a trailing flush.
///
/// Uses `XY_BPP_128_BIT` (`16 B/pixel`, `64 KiB` linear rows) whenever `src`/`dst` are
/// 16-byte aligned to saturate DG2 BCS/PCIe bandwidth, falling back to `XY_BPP_8_BIT`
/// for arbitrary sub-16-byte tails or unaligned offsets.
pub(crate) fn encode_bcs_blits(
    gen: XeGen,
    src_gpu_va: u64,
    src_placement: XeBufferPlacement,
    dst_gpu_va: u64,
    dst_placement: XeBufferPlacement,
    byte_len: usize,
    out: &mut Vec<u32>,
) -> L0Result<()> {
    if byte_len == 0 {
        return Err(L0Error::InvalidArgument(
            "BCS copy length must be greater than zero".into(),
        ));
    }
    let src_mem = placement_to_blt_mem(src_placement);
    let dst_mem = placement_to_blt_mem(dst_placement);
    let aligned_16 = (src_gpu_va | dst_gpu_va).is_multiple_of(BLT_128B_PIXEL_BYTES as u64);
    let mut offset = 0usize;
    let mut remaining = byte_len;

    while remaining > 0 {
        let (color_depth, width_px, height_rows, pitch_bytes, chunk_bytes) =
            if aligned_16 && remaining >= BLT_128B_ROW_BYTES {
                let rows = (remaining / BLT_128B_ROW_BYTES).min(BLT_MAX_ROWS);
                (
                    XyBlockCopyBlt::XY_BPP_128_BIT,
                    BLT_128B_ROW_PIXELS,
                    rows,
                    BLT_128B_ROW_BYTES,
                    BLT_128B_ROW_BYTES * rows,
                )
            } else if aligned_16 && remaining >= BLT_128B_PIXEL_BYTES {
                let px = (remaining / BLT_128B_PIXEL_BYTES).min(BLT_128B_ROW_PIXELS);
                let bytes = px * BLT_128B_PIXEL_BYTES;
                (XyBlockCopyBlt::XY_BPP_128_BIT, px, 1, bytes, bytes)
            } else if remaining >= BLT_8B_ROW_BYTES {
                let rows = (remaining / BLT_8B_ROW_BYTES).min(BLT_MAX_ROWS);
                (
                    XyBlockCopyBlt::XY_BPP_8_BIT,
                    BLT_8B_ROW_BYTES,
                    rows,
                    BLT_8B_ROW_BYTES,
                    BLT_8B_ROW_BYTES * rows,
                )
            } else {
                (
                    XyBlockCopyBlt::XY_BPP_8_BIT,
                    remaining,
                    1,
                    remaining,
                    remaining,
                )
            };

        let rect = LinearBlt {
            color_depth,
            width_px: width_px as u32,
            height_rows: height_rows as u32,
            pitch_bytes: pitch_bytes as u32,
            src: (src_gpu_va + offset as u64, src_mem),
            dst: (dst_gpu_va + offset as u64, dst_mem),
        };
        rect.emit(gen, out);
        offset += chunk_bytes;
        remaining -= chunk_bytes;
    }
    Ok(())
}

/// One linear 2D `XY_BLOCK_COPY_BLT` rectangle (`(gpu_va, XY_MEM_*)` endpoints; the `XY_BPP_*`
/// and `XY_MEM_*` values are identical in `gen125.xml` and `xe2.xml`).
struct LinearBlt {
    color_depth: u32,
    width_px: u32,
    height_rows: u32,
    pitch_bytes: u32,
    src: (u64, u32),
    dst: (u64, u32),
}

impl LinearBlt {
    fn emit(&self, gen: XeGen, out: &mut Vec<u32>) {
        let (w, h, pitch) = (self.width_px, self.height_rows, self.pitch_bytes - 1);
        match gen {
            XeGen::Gen125 => XyBlockCopyBlt {
                color_depth: self.color_depth,
                destination_pitch: pitch,
                destination_mocs: mocs_field(gen.mocs_blt()),
                destination_x2: w as i32,
                destination_y2: h as i32,
                destination_base_address: self.dst.0,
                destination_target_memory: self.dst.1,
                source_pitch: pitch,
                source_mocs: mocs_field(gen.mocs_blt()),
                source_base_address: self.src.0,
                source_target_memory: self.src.1,
                destination_surface_height: h - 1,
                destination_surface_width: w - 1,
                destination_surface_type: XyBlockCopyBlt::XY_SURFTYPE_2D,
                source_surface_height: h - 1,
                source_surface_width: w - 1,
                source_surface_type: XyBlockCopyBlt::XY_SURFTYPE_2D,
                ..Default::default()
            }
            .emit(out),
            // Xe2 replaces the shifted 7-bit `MOCS` with a raw 4-bit `MOCS index`.
            XeGen::Xe2 => xe2::XyBlockCopyBlt {
                color_depth: self.color_depth,
                destination_pitch: pitch,
                destination_mocs_index: gen.mocs_blt(),
                destination_x2: w as i32,
                destination_y2: h as i32,
                destination_base_address: self.dst.0,
                destination_target_memory: self.dst.1,
                source_pitch: pitch,
                source_mocs_index: gen.mocs_blt(),
                source_base_address: self.src.0,
                source_target_memory: self.src.1,
                destination_surface_height: h - 1,
                destination_surface_width: w - 1,
                destination_surface_type: xe2::XyBlockCopyBlt::XY_SURFTYPE_2D,
                source_surface_height: h - 1,
                source_surface_width: w - 1,
                source_surface_type: xe2::XyBlockCopyBlt::XY_SURFTYPE_2D,
                ..Default::default()
            }
            .emit(out),
        }
    }
}

const fn placement_to_blt_mem(placement: XeBufferPlacement) -> u32 {
    match placement {
        XeBufferPlacement::Vram => XyBlockCopyBlt::XY_MEM_LOCAL,
        XeBufferPlacement::System => XyBlockCopyBlt::XY_MEM_SYSTEM,
    }
}

/// Encode a 64-bit `MI_STORE_DATA_IMM` timeline fence write + `MI_BATCH_BUFFER_END`.
pub fn encode_fence_and_end(fence_gpu_va: u64, seq: u64, out: &mut Vec<u32>) {
    MiStoreDataImm {
        dword_length: 3, // 5 DWords total for 64-bit QWord store
        force_write_completion_check: true,
        store_qword: 1,
        address: fence_gpu_va,
        immediate_data: seq,
        ..Default::default()
    }
    .emit(out);
    MiBatchBufferEnd::default().emit(out);
}

/// CCS compute pipeline mode flags (`PIPELINE_SELECT`, `STATE_COMPUTE_MODE`, `CFE_STATE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CcsMode {
    pub(crate) has_dpas: bool,
    pub(crate) large_grf: bool,
    pub(crate) disable_eu_fusion: bool,
}

impl CcsMode {
    pub(crate) const fn tuple(self) -> (bool, bool, bool) {
        (self.has_dpas, self.large_grf, self.disable_eu_fusion)
    }
}

/// Cache-invalidation policy for [`encode_ccs_batch_preamble`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CcsCachePolicy {
    /// Flush DC, invalidate instruction/constant/texture caches, and reprogram `InstructionBase`.
    InvalidateAll,
    /// Reuse the immutable instruction heap and L3 contents across consecutive CCS batches.
    ReuseInstructionHeap,
}

/// Encode CCS compute pipeline state preamble (`PIPE_CONTROL`, `PIPELINE_SELECT`,
/// `STATE_COMPUTE_MODE`, `STATE_BASE_ADDRESS`, `CFE_STATE`).
pub fn encode_ccs_preamble(
    gen: XeGen,
    instruction_base_va: u64,
    indirect_base_va: u64,
    has_dpas: bool,
    large_grf: bool,
    disable_eu_fusion: bool,
    out: &mut Vec<u32>,
) {
    encode_ccs_batch_preamble(
        gen,
        instruction_base_va,
        indirect_base_va,
        CcsMode {
            has_dpas,
            large_grf,
            disable_eu_fusion,
        },
        CcsCachePolicy::InvalidateAll,
        false,
        out,
    );
}

/// Encode CCS compute pipeline state preamble, optionally skipping instruction/texture/constant
/// cache invalidation on consecutive CCS batches that share the immutable instruction heap,
/// and optionally marking `GeneralState`/`IndirectObject` MOCS uncached so CPU-written WC
/// IOH buffers stay coherent across persistent ring wraps and mutable graph replays.
pub(crate) fn encode_ccs_batch_preamble(
    gen: XeGen,
    instruction_base_va: u64,
    indirect_base_va: u64,
    mode: CcsMode,
    cache_policy: CcsCachePolicy,
    ioh_uncached: bool,
    out: &mut Vec<u32>,
) {
    super::backend::record_stat(|s| &s.ccs_batch_preamble);
    let invalidate_caches = matches!(cache_policy, CcsCachePolicy::InvalidateAll);
    PipeControl {
        command_streamer_stall_enable: true,
        instruction_cache_invalidate_enable: invalidate_caches,
        state_cache_invalidation_enable: true,
        constant_cache_invalidation_enable: invalidate_caches,
        texture_cache_invalidation_enable: invalidate_caches,
        dc_flush_enable: invalidate_caches,
        ..Default::default()
    }
    .emit(out);

    encode_pipeline_select(gen, mode.has_dpas, out);
    encode_state_compute_mode(gen, mode.large_grf, out);

    let mocs_wb = mocs_field(gen.mocs_wb());
    let ioh_mocs = if ioh_uncached {
        mocs_field(gen.mocs_uc())
    } else {
        mocs_wb
    };
    StateBaseAddress {
        // On Gen12.5+ (Xe-HP / DG2 / Xe2), `COMPUTE_WALKER.IndirectDataStartAddress` is an offset
        // from `GeneralStateBaseAddress` (Intel NEO `state_base_address_xehp_and_later.inl`).
        general_state_base_address_modify_enable: true,
        general_state_mocs: ioh_mocs,
        general_state_base_address: indirect_base_va,
        general_state_buffer_size_modify_enable: true,
        general_state_buffer_size: 0x000f_ffff,
        stateless_data_port_access_mocs: mocs_field(gen.mocs_stateless()),
        l1_cache_control: StateBaseAddress::L1CC_WB,
        surface_state_mocs: mocs_wb,
        dynamic_state_mocs: mocs_wb,
        indirect_object_base_address_modify_enable: true,
        indirect_object_mocs: ioh_mocs,
        indirect_object_base_address: indirect_base_va,
        indirect_object_buffer_size_modify_enable: true,
        indirect_object_buffer_size: 0x000f_ffff,
        instruction_base_address_modify_enable: invalidate_caches,
        instruction_mocs: mocs_wb,
        instruction_base_address: instruction_base_va,
        instruction_buffer_size_modify_enable: invalidate_caches,
        instruction_buffer_size: 0x000f_ffff,
        bindless_surface_state_mocs: mocs_wb,
        bindless_sampler_state_mocs: mocs_wb,
        ..Default::default()
    }
    .emit(out);

    encode_cfe_state(gen, mode.disable_eu_fusion, out);
}

/// Encode only the delta CCS mode packets (`PIPELINE_SELECT`, `STATE_COMPUTE_MODE`,
/// `CFE_STATE`) that changed relative to `prev`, without re-emitting `STATE_BASE_ADDRESS`
/// or stalling/invalidating instruction/texture caches mid-batch.
pub fn encode_ccs_mode_switch(
    gen: XeGen,
    prev: Option<(bool, bool, bool)>,
    has_dpas: bool,
    large_grf: bool,
    disable_eu_fusion: bool,
    out: &mut Vec<u32>,
) {
    if prev.is_none_or(|(d, _, _)| d != has_dpas) {
        encode_pipeline_select(gen, has_dpas, out);
    }
    if prev.is_none_or(|(_, g, _)| g != large_grf) {
        encode_state_compute_mode(gen, large_grf, out);
    }
    if prev.is_none_or(|(_, _, e)| e != disable_eu_fusion) {
        encode_cfe_state(gen, disable_eu_fusion, out);
    }
}

fn encode_pipeline_select(gen: XeGen, has_dpas: bool, out: &mut Vec<u32>) {
    match gen {
        XeGen::Gen125 => {
            super::backend::record_stat(|s| &s.pipeline_select);
            PipelineSelect {
                pipeline_selection: PipelineSelect::PIPELINE_SELECTION_GPGPU,
                systolic_mode_enable: has_dpas,
                // Mask bits [15:8] guard bits [7:0]: 0x03 updates pipeline_selection, 0x80 updates systolic_mode.
                mask_bits: 0x83,
                ..Default::default()
            }
            .emit(out);
        }
        // Xe2 `PIPELINE_SELECT` is render-engine only and drops the systolic bit: CCS is always
        // GPGPU and DPAS needs no pipeline mode.
        XeGen::Xe2 => {}
    }
}

fn encode_state_compute_mode(gen: XeGen, large_grf: bool, out: &mut Vec<u32>) {
    super::backend::record_stat(|s| &s.state_compute_mode);
    match gen {
        XeGen::Gen125 => StateComputeMode {
            force_non_coherent_dg2: StateComputeMode::FORCE_NON_COHERENT_DG2_FORCE_GPU_NON_COHERENT,
            force_non_coherent_dg2_mask: 0x3,
            large_grf_mode: large_grf,
            large_grf_mode_mask: true,
            ..Default::default()
        }
        .emit(out),
        XeGen::Xe2 => xe2::StateComputeMode {
            large_grf_mode: large_grf,
            large_grf_mode_mask: true,
            ..Default::default()
        }
        .emit(out),
    }
}

/// Gen12.5 (DG2) DPAS EU-fusion hardware rule (Intel NEO `os_agnostic_product_helper_dg2.inl`):
/// disable EU fusion for DPAS kernels only when local workgroup size is odd (`> 1`), or when
/// `lws == 1` and `group_count[0]` is odd.
#[must_use]
pub(crate) const fn is_fused_eu_disabled_for_dpas(
    gen: XeGen,
    has_dpas: bool,
    group_size: [u32; 3],
    group_count: [u32; 3],
) -> bool {
    if !matches!(gen, XeGen::Gen125) || !has_dpas {
        return false;
    }
    let lws = (group_size[0] as u64) * (group_size[1] as u64) * (group_size[2] as u64);
    if lws > 1 {
        (lws & 1) != 0
    } else {
        (group_count[0] & 1) != 0
    }
}

fn encode_cfe_state(gen: XeGen, disable_eu_fusion: bool, out: &mut Vec<u32>) {
    super::backend::record_stat(|s| &s.cfe_state);
    match gen {
        XeGen::Gen125 => CfeState {
            number_of_walkers: 1,
            // On Gen12.5 (DG2), `Fused EU Dispatch = true` disables EU fusion (Intel NEO preamble_xe_hpg_core.cpp).
            fused_eu_dispatch: disable_eu_fusion,
            over_dispatch_control: CfeState::OVER_DISPATCH_CONTROL_OVER_DISPATCH_NORMAL,
            maximum_number_of_threads: DG2_MAX_HARDWARE_THREADS - 1,
            ..Default::default()
        }
        .emit(out),
        // Xe2 has no EU fusion, so `disable_eu_fusion` has nothing to toggle.
        XeGen::Xe2 => xe2::CfeState {
            over_dispatch_control: xe2::CfeState::OVER_DISPATCH_CONTROL_OVER_DISPATCH_NORMAL,
            maximum_number_of_threads: BMG_G21_MAX_HARDWARE_THREADS - 1,
            ..Default::default()
        }
        .emit(out),
    }
}

/// Encode `COMPUTE_WALKER` + post-dispatch `PIPE_CONTROL` flush for `kernel` (including
/// LLC flush for standalone single-dispatch submissions).
pub fn encode_compute_walker(
    gen: XeGen,
    kernel: &LoadedKernel,
    payload: &PackedDispatchPayload,
    ioh_offset: u32,
    group_size: [u32; 3],
    group_count: [u32; 3],
    out: &mut Vec<u32>,
) {
    encode_compute_walker_with_sync(
        gen,
        kernel,
        payload,
        ioh_offset,
        group_size,
        group_count,
        true,
        out,
    );
}

/// Optional post-sync write folded into the post-walker `PIPE_CONTROL` so timestamp brackets
/// and host-ordered `ev_route` signals avoid a second pipeline stall.
#[derive(Debug, Clone, Copy)]
pub(crate) enum WalkerPostSync {
    None,
    Timestamp(u64),
    HostFence { host_va: u64, value: u64 },
}

/// Encode `COMPUTE_WALKER` + post-dispatch `PIPE_CONTROL`.
///
/// When `flush_llc` is `false` (intra-batch in-order dependencies on the same CCS engine),
/// flushes only L1/HDC/untyped data port + CS stall so activations stay resident in the
/// 16 MiB L3 cache instead of flushing L3 to GDDR6 between every launch.
#[expect(
    clippy::too_many_arguments,
    reason = "Hardware packet encoder grouping generation, walker geometry, and payload"
)]
pub fn encode_compute_walker_with_sync(
    gen: XeGen,
    kernel: &LoadedKernel,
    payload: &PackedDispatchPayload,
    ioh_offset: u32,
    group_size: [u32; 3],
    group_count: [u32; 3],
    flush_llc: bool,
    out: &mut Vec<u32>,
) {
    encode_compute_walker_with_post_sync(
        gen,
        kernel,
        payload,
        ioh_offset,
        group_size,
        group_count,
        WalkerPostSync::None,
        flush_llc,
        out,
    );
}

/// Encode `COMPUTE_WALKER` + post-dispatch `PIPE_CONTROL`, optionally folding a hardware
/// `WriteTimestamp` or host-ordered `WriteImmediateData` fence into the same post-walker
/// `PIPE_CONTROL` (avoiding a second CS stall or LLC flush).
#[expect(
    clippy::too_many_arguments,
    reason = "Hardware packet encoder grouping walker geometry, payload, and post-sync target"
)]
pub(crate) fn encode_compute_walker_with_post_sync(
    gen: XeGen,
    kernel: &LoadedKernel,
    payload: &PackedDispatchPayload,
    ioh_offset: u32,
    group_size: [u32; 3],
    group_count: [u32; 3],
    post_sync: WalkerPostSync,
    flush_llc: bool,
    out: &mut Vec<u32>,
) {
    super::backend::record_stat(|s| &s.compute_walkers);
    let env = &kernel.ze_info.execution_env;
    let kernel_start_pointer = if payload.local_ids_by_runtime {
        kernel.text_offset
    } else {
        kernel.text_offset + env.offset_to_skip_per_thread_data_load
    };
    let tg_dispatch_size = if payload.threads_per_wg == 1 {
        InterfaceDescriptorData::THREAD_GROUP_DISPATCH_SIZE_TG_SIZE_2
    } else {
        InterfaceDescriptorData::THREAD_GROUP_DISPATCH_SIZE_TG_SIZE_1
    };
    let hw_simd = encode_walker_simd(env.simd_size);
    let wg_items = group_size[0] * group_size[1] * group_size[2];
    let hw_local_ids = !payload.local_ids_by_runtime
        && kernel
            .implicit_args
            .iter()
            .any(|a| a.per_thread && a.kind == ZeImplicitArgKind::LocalId);

    let (emit_local, local_x_max, local_y_max, local_z_max) = if hw_local_ids {
        (
            ComputeWalkerBody::EMIT_LOCAL_EMIT_XYZ,
            group_size[0] - 1,
            group_size[1] - 1,
            group_size[2] - 1,
        )
    } else {
        (ComputeWalkerBody::EMIT_LOCAL_EMIT_NONE, 0, 0, 0)
    };

    WalkerFields {
        has_dpas: env.has_dpas,
        indirect_data_length: payload.ioh_bytes.len() as u32,
        indirect_data_start_address: ioh_offset,
        hw_simd,
        walk_order: encode_walk_order(kernel.ze_info.work_group_walk_order()),
        emit_inline_parameter: payload.emit_inline_parameter,
        emit_local,
        generate_local_id: hw_local_ids,
        execution_mask: compute_execution_mask(env.simd_size, wg_items),
        local_max: [local_x_max, local_y_max, local_z_max],
        group_count,
        kernel_start_pointer,
        thread_preemption_disable: u32::from(env.disable_mid_thread_preemption),
        threads_per_wg: payload.threads_per_wg,
        slm_size: encode_slm_size(gen, env.slm_size),
        barrier_count: env.barrier_count,
        tg_dispatch_size,
        preferred_slm: encode_preferred_slm_size(gen, env.slm_size, payload.threads_per_wg),
        mocs_wb: mocs_field(gen.mocs_wb()),
        inline_data: payload.inline_data,
    }
    .emit(gen, out);

    let (post_sync_operation, address, immediate_data, flush_dc_and_pc) = match post_sync {
        WalkerPostSync::None => (PipeControl::POST_SYNC_OPERATION_NO_WRITE, 0, 0, flush_llc),
        WalkerPostSync::Timestamp(va) => (
            PipeControl::POST_SYNC_OPERATION_WRITE_TIMESTAMP,
            va,
            0,
            flush_llc,
        ),
        WalkerPostSync::HostFence { host_va, value } => (
            PipeControl::POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA,
            host_va,
            value,
            true,
        ),
    };
    PipeControl {
        hdc_pipeline_flush_enable: true,
        untyped_data_port_cache_flush_enable: true,
        dc_flush_enable: flush_dc_and_pc,
        pipe_control_flush_enable: flush_dc_and_pc,
        command_streamer_stall_enable: true,
        flush_llc,
        post_sync_operation,
        destination_address_type: PipeControl::DAT_PPGTT,
        address,
        immediate_data,
        ..Default::default()
    }
    .emit(out);
}

/// `COMPUTE_WALKER` field values shared by both generations. TG dispatch size, emit-local,
/// walk-order, SIMD, barrier and `<= 64K` SLM encodings have identical values in `gen125.xml`
/// and `xe2.xml`; only the packet layout differs.
struct WalkerFields {
    has_dpas: bool,
    indirect_data_length: u32,
    indirect_data_start_address: u32,
    hw_simd: u32,
    walk_order: u32,
    emit_inline_parameter: bool,
    emit_local: u32,
    generate_local_id: bool,
    execution_mask: u32,
    local_max: [u32; 3],
    group_count: [u32; 3],
    kernel_start_pointer: u32,
    /// Gen12.5 `Thread Preemption Disable` (Xe2 always disables mid-thread preemption).
    thread_preemption_disable: u32,
    threads_per_wg: u32,
    slm_size: u32,
    barrier_count: u32,
    tg_dispatch_size: u32,
    preferred_slm: u32,
    mocs_wb: u32,
    inline_data: [u32; 8],
}

impl WalkerFields {
    fn emit(&self, gen: XeGen, out: &mut Vec<u32>) {
        match gen {
            XeGen::Gen125 => self.gen125().emit(out),
            XeGen::Xe2 => self.xe2().emit(out),
        }
    }

    fn gen125(&self) -> ComputeWalker {
        ComputeWalker {
            systolic_mode_enable: self.has_dpas,
            body: ComputeWalkerBody {
                indirect_data_length: self.indirect_data_length,
                indirect_data_start_address: self.indirect_data_start_address,
                message_simd: self.hw_simd,
                walk_order: self.walk_order,
                emit_inline_parameter: self.emit_inline_parameter,
                emit_local: self.emit_local,
                generate_local_id: self.generate_local_id,
                simd_size: self.hw_simd,
                execution_mask: self.execution_mask,
                local_x_maximum: self.local_max[0],
                local_y_maximum: self.local_max[1],
                local_z_maximum: self.local_max[2],
                thread_group_id_x_dimension: self.group_count[0],
                thread_group_id_y_dimension: self.group_count[1],
                thread_group_id_z_dimension: self.group_count[2],
                interface_descriptor: InterfaceDescriptorData {
                    kernel_start_pointer: self.kernel_start_pointer,
                    denorm_mode: InterfaceDescriptorData::DENORM_MODE_SETBYKERNEL,
                    thread_preemption_disable: self.thread_preemption_disable,
                    number_of_threads_in_gpgpu_thread_group: self.threads_per_wg,
                    shared_local_memory_size: self.slm_size,
                    barrier_enable: self.barrier_count > 0,
                    rounding_mode: InterfaceDescriptorData::ROUNDING_MODE_RTNE,
                    thread_group_dispatch_size: self.tg_dispatch_size,
                    number_of_barriers: encode_barrier_count(self.barrier_count),
                    preferred_slm_allocation_size: self.preferred_slm,
                    ..Default::default()
                },
                post_sync: PostsyncData {
                    operation: PostsyncData::OPERATION_NO_WRITE,
                    mocs: self.mocs_wb,
                    ..Default::default()
                },
                inline_data: self.inline_data,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn xe2(&self) -> xe2::ComputeWalker {
        xe2::ComputeWalker {
            systolic_mode_enable: self.has_dpas,
            body: xe2::ComputeWalkerBody {
                indirect_data_length: self.indirect_data_length,
                indirect_data_start_address: self.indirect_data_start_address,
                message_simd: self.hw_simd,
                walk_order: self.walk_order,
                emit_inline_parameter: self.emit_inline_parameter,
                emit_local: self.emit_local,
                generate_local_id: self.generate_local_id,
                simd_size: self.hw_simd,
                execution_mask: self.execution_mask,
                local_x_maximum: self.local_max[0],
                local_y_maximum: self.local_max[1],
                local_z_maximum: self.local_max[2],
                thread_group_id_x_dimension: self.group_count[0],
                thread_group_id_y_dimension: self.group_count[1],
                thread_group_id_z_dimension: self.group_count[2],
                interface_descriptor: xe2::InterfaceDescriptorData {
                    kernel_start_pointer: self.kernel_start_pointer,
                    denorm_mode: xe2::InterfaceDescriptorData::DENORM_MODE_SETBYKERNEL,
                    // Mid-thread preemption needs a SIP kernel + preemption buffers this backend
                    // never programs, so Xe2 stays at thread-group preemption granularity.
                    thread_preemption: false,
                    number_of_threads_in_gpgpu_thread_group: self.threads_per_wg,
                    shared_local_memory_size: self.slm_size,
                    rounding_mode: xe2::InterfaceDescriptorData::ROUNDING_MODE_RTNE,
                    thread_group_dispatch_size: self.tg_dispatch_size,
                    number_of_barriers: encode_barrier_count(self.barrier_count),
                    preferred_slm_allocation_size: self.preferred_slm,
                    ..Default::default()
                },
                post_sync: xe2::PostsyncData {
                    operation: xe2::PostsyncData::OPERATION_NO_WRITE,
                    mocs: self.mocs_wb,
                    ..Default::default()
                },
                inline_data: self.inline_data,
                ..Default::default()
            },
            ..Default::default()
        }
    }
}

/// Flush CPU write-combining / store buffers so GPU reads observe prior CPU writes.
#[inline]
pub(crate) fn cpu_wc_store_fence() {
    fence(Ordering::Release);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_sfence` is a baseline SSE2 instruction present on all x86_64 CPUs.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

/// Coherent `4 KiB` host fence page holding both the GPU in-batch `MI_STORE_DATA_IMM`
/// timeline qword (offset `0`) and the `xe.ko` `DRM_XE_SYNC_TYPE_USER_FENCE` qword (offset `8`).
pub(crate) struct XeFencePage {
    bo: XeBuffer,
    seq: u64,
}

impl XeFencePage {
    /// Allocate and zero-initialize a `4 KiB` coherent host fence page.
    pub(crate) fn new(device: &XeDevice) -> L0Result<Self> {
        let mut bo = XeBuffer::alloc_host(device, 4096)?;
        if let Some(slice) = bo.as_mut_slice() {
            slice[..64].fill(0);
        }
        Ok(Self { bo, seq: 0 })
    }

    #[inline]
    pub(crate) fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }

    /// Latest sequence written by a retired batch's in-batch `MI_STORE_DATA_IMM`.
    pub(crate) fn completed_seq(&self) -> u64 {
        self.bo.cpu_ptr().map_or(0, |ptr| {
            // SAFETY: `self.bo` is a live 4 KiB-aligned mapping; offset 0 holds the batch fence qword.
            unsafe { &*ptr.add(BATCH_FENCE_OFFSET).cast::<AtomicU64>() }.load(Ordering::Acquire)
        })
    }

    #[inline]
    pub(crate) const fn batch_fence_gpu_va(&self) -> u64 {
        self.bo.gpu_va() + BATCH_FENCE_OFFSET as u64
    }

    #[inline]
    pub(crate) const fn kmd_fence_gpu_va(&self) -> u64 {
        self.bo.gpu_va() + KMD_FENCE_OFFSET as u64
    }

    /// Submit `batch_gpu_va` to `queue_id` asynchronously, signaling this page's KMD user fence.
    pub(crate) fn submit_async(
        &self,
        device: &XeDevice,
        queue_id: u32,
        batch_gpu_va: u64,
        seq: u64,
    ) -> L0Result<()> {
        cpu_wc_store_fence();
        let sync = DrmXeSync::signal_user_fence(self.kmd_fence_gpu_va(), seq);
        device.exec(queue_id, batch_gpu_va, &[sync])
    }

    /// Block until both `WAIT_USER_FENCE` and the in-batch `MI_STORE_DATA_IMM` reach `seq`.
    pub(crate) fn wait(
        &self,
        device: &XeDevice,
        queue_id: u32,
        seq: u64,
        timeout_ns: i64,
    ) -> L0Result<()> {
        let cpu_ptr = self
            .bo
            .cpu_ptr()
            .ok_or_else(|| L0Error::InvalidArgument("fence BO is not CPU-mapped".into()))?;
        let kmd_fence_cpu = (cpu_ptr as u64) + KMD_FENCE_OFFSET as u64;
        // SAFETY: `self.bo` is live for the duration of `wait` and `KMD_FENCE_OFFSET` is 8-byte aligned.
        unsafe {
            device.wait_user_fence_addr(
                kmd_fence_cpu,
                seq,
                DRM_XE_UFENCE_WAIT_OP_GTE,
                u64::MAX,
                timeout_ns,
                queue_id,
            )?;
        }
        // SAFETY: `cpu_ptr` is 4 KiB-aligned and live; offset 0 holds the 64-bit GPU timeline fence.
        let gpu_fence = unsafe { &*(cpu_ptr.cast::<AtomicU64>()) }.load(Ordering::Acquire);
        if gpu_fence < seq {
            return Err(L0Error::InvalidArgument(format!(
                "in-batch MI_STORE_DATA_IMM fence mismatch: observed {gpu_fence}, expected >= {seq}"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CcsPipelineState {
    instruction_base_va: u64,
    has_dpas: bool,
    large_grf: bool,
    disable_eu_fusion: bool,
}

/// Streaming batch buffer ring & synchronous CCS/BCS dispatcher over [`XeDevice`].
pub struct XeDispatcher {
    device: XeDevice,
    ring_bo: XeBuffer,
    private_bo: XeBuffer,
    ioh_cursor: usize,
    cmd_cursor: usize,
    timeline_seq: u64,
    timeout_ns: i64,
    last_ccs_state: Option<CcsPipelineState>,
    scratch_dwords: Vec<u32>,
}

impl XeDispatcher {
    /// Create a new dispatcher owning a `2 MiB` coherent host ring BO and a `64 KiB` VRAM scratch BO.
    pub fn new(device: &XeDevice) -> L0Result<Self> {
        let mut ring_bo = XeBuffer::alloc_host(device, RING_BO_BYTES)?;
        if let Some(slice) = ring_bo.as_mut_slice() {
            slice[..4096].fill(0);
        }
        let private_bo = XeBuffer::alloc_vram(device, PRIVATE_SCRATCH_BYTES)?;
        Ok(Self {
            device: device.clone(),
            ring_bo,
            private_bo,
            ioh_cursor: IOH_BASE_OFFSET,
            cmd_cursor: CMD_BASE_OFFSET,
            timeline_seq: 0,
            timeout_ns: DEFAULT_WAIT_TIMEOUT_NS,
            last_ccs_state: None,
            scratch_dwords: Vec::with_capacity(256),
        })
    }

    /// Borrow the underlying [`XeDevice`].
    #[must_use]
    pub const fn device(&self) -> &XeDevice {
        &self.device
    }

    /// Return the GPU VA of the resident `64 KiB` private/scratch BO.
    #[must_use]
    pub const fn private_scratch_gpu_va(&self) -> u64 {
        self.private_bo.gpu_va()
    }

    /// Invalidate cached CCS pipeline preamble state (e.g. after running an external batch on the CCS queue).
    pub fn invalidate_ccs_state(&mut self) {
        self.last_ccs_state = None;
    }

    /// Submit a minimal no-op CCS batch (`MI_STORE_DATA_IMM` + `MI_BATCH_BUFFER_END`)
    /// and wait for completion via `DRM_IOCTL_XE_WAIT_USER_FENCE`.
    pub fn submit_noop_ccs(&mut self) -> L0Result<()> {
        let seq = self.next_seq();
        let fence_va = self.batch_fence_gpu_va();
        self.scratch_dwords.clear();
        encode_fence_and_end(fence_va, seq, &mut self.scratch_dwords);
        self.submit_scratch_and_wait(self.device.ccs_queue_id(), seq)
    }

    /// Copy `byte_len` bytes between arbitrary bound GPU VAs (e.g. `USERPTR` host memory to VRAM)
    /// on the hardware Blitter/Copy Engine (`BCS`).
    pub fn copy_va_bcs(
        &mut self,
        src_gpu_va: u64,
        src_placement: XeBufferPlacement,
        dst_gpu_va: u64,
        dst_placement: XeBufferPlacement,
        byte_len: usize,
    ) -> L0Result<()> {
        let bcs_q = self.device.bcs_queue_id();
        if bcs_q == 0 {
            return Err(L0Error::InvalidArgument(
                "device has no BCS copy exec queue".into(),
            ));
        }
        let seq = self.next_seq();
        let fence_va = self.batch_fence_gpu_va();
        self.scratch_dwords.clear();
        encode_bcs_copy_packets(
            self.device.info().gen,
            src_gpu_va,
            src_placement,
            dst_gpu_va,
            dst_placement,
            byte_len,
            &mut self.scratch_dwords,
        )?;
        encode_fence_and_end(fence_va, seq, &mut self.scratch_dwords);
        self.submit_scratch_and_wait(bcs_q, seq)
    }

    /// Copy `byte_len` bytes from `src` to `dst` on the hardware Blitter/Copy Engine (`BCS`)
    /// using `XY_BLOCK_COPY_BLT` + `MI_FLUSH_DW` + `MI_STORE_DATA_IMM` + `WAIT_USER_FENCE`.
    pub fn copy_buffer_bcs(
        &mut self,
        src: &XeBuffer,
        dst: &XeBuffer,
        byte_len: usize,
    ) -> L0Result<()> {
        if byte_len > src.size() || byte_len > dst.size() {
            return Err(L0Error::InvalidArgument(format!(
                "BCS copy length {byte_len} exceeds buffer sizes (src={}, dst={})",
                src.size(),
                dst.size()
            )));
        }
        self.copy_va_bcs(
            src.gpu_va(),
            src.placement(),
            dst.gpu_va(),
            dst.placement(),
            byte_len,
        )
    }

    /// Dispatch a compiled kernel from `heap` on the CCS compute queue and wait for completion.
    pub fn dispatch_kernel(
        &mut self,
        heap: &InstructionHeap,
        kernel: &LoadedKernel,
        group_size: [u32; 3],
        group_count: [u32; 3],
        args: &[XeKernelArg<'_>],
    ) -> L0Result<()> {
        let gen = self.device.info().gen;
        let payload = pack_kernel_payload(
            gen,
            kernel,
            group_size,
            group_count,
            args,
            self.private_bo.gpu_va(),
        )?;
        let ioh_offset = self.stage_ioh_bytes(&payload.ioh_bytes)?;

        let env = &kernel.ze_info.execution_env;
        let desired_state = CcsPipelineState {
            instruction_base_va: heap.gpu_va(),
            has_dpas: env.has_dpas,
            large_grf: env.grf_count > 128,
            disable_eu_fusion: env.require_disable_eufusion,
        };

        let seq = self.next_seq();
        let fence_va = self.batch_fence_gpu_va();
        let ring_gpu_va = self.ring_bo.gpu_va();
        self.scratch_dwords.clear();
        if self.last_ccs_state != Some(desired_state) {
            encode_ccs_preamble(
                gen,
                desired_state.instruction_base_va,
                ring_gpu_va,
                desired_state.has_dpas,
                desired_state.large_grf,
                desired_state.disable_eu_fusion,
                &mut self.scratch_dwords,
            );
        }
        encode_compute_walker(
            gen,
            kernel,
            &payload,
            ioh_offset,
            group_size,
            group_count,
            &mut self.scratch_dwords,
        );
        encode_fence_and_end(fence_va, seq, &mut self.scratch_dwords);

        self.submit_scratch_and_wait(self.device.ccs_queue_id(), seq)?;
        self.last_ccs_state = Some(desired_state);
        Ok(())
    }

    fn next_seq(&mut self) -> u64 {
        self.timeline_seq += 1;
        self.timeline_seq
    }

    fn batch_fence_gpu_va(&self) -> u64 {
        self.ring_bo.gpu_va() + BATCH_FENCE_OFFSET as u64
    }

    fn kmd_fence_gpu_va(&self) -> u64 {
        self.ring_bo.gpu_va() + KMD_FENCE_OFFSET as u64
    }

    fn stage_ioh_bytes(&mut self, bytes: &[u8]) -> L0Result<u32> {
        if bytes.is_empty() {
            return Ok(IOH_BASE_OFFSET as u32);
        }
        let max_ioh = IOH_LIMIT_OFFSET - IOH_BASE_OFFSET;
        if bytes.len() > max_ioh {
            return Err(L0Error::InvalidArgument(format!(
                "kernel indirect payload {} B exceeds IOH ring capacity {max_ioh} B",
                bytes.len()
            )));
        }
        if self.ioh_cursor + bytes.len() > IOH_LIMIT_OFFSET {
            self.ioh_cursor = IOH_BASE_OFFSET;
        }
        let off = self.ioh_cursor;
        self.ring_bo.write_bytes(off, bytes)?;
        self.ioh_cursor = (off + bytes.len()).next_multiple_of(INDIRECT_DATA_ALIGN);
        Ok(off as u32)
    }

    fn submit_scratch_and_wait(&mut self, queue_id: u32, seq: u64) -> L0Result<()> {
        let byte_len = self.scratch_dwords.len() * 4;
        let max_cmd = RING_BO_BYTES - CMD_BASE_OFFSET;
        if byte_len == 0 || byte_len > max_cmd {
            return Err(L0Error::InvalidArgument(format!(
                "batch size {byte_len} B out of range (max {max_cmd} B)"
            )));
        }
        if self.cmd_cursor + byte_len > RING_BO_BYTES {
            self.cmd_cursor = CMD_BASE_OFFSET;
        }
        let cmd_off = self.cmd_cursor;
        let cmd_bytes: Vec<u8> = self
            .scratch_dwords
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        self.ring_bo.write_bytes(cmd_off, &cmd_bytes)?;
        self.cmd_cursor = (cmd_off + byte_len).next_multiple_of(INDIRECT_DATA_ALIGN);

        // Ensure all CPU writes to the WB ring BO are visible before handing the batch to xe.ko.
        fence(Ordering::Release);

        let batch_gpu_va = self.ring_bo.gpu_va() + cmd_off as u64;
        let sync = DrmXeSync::signal_user_fence(self.kmd_fence_gpu_va(), seq);
        self.device.exec(queue_id, batch_gpu_va, &[sync])?;

        let ring_cpu = self
            .ring_bo
            .cpu_ptr()
            .ok_or_else(|| L0Error::InvalidArgument("ring BO is not CPU-mapped".into()))?;
        let kmd_fence_cpu = (ring_cpu as u64) + KMD_FENCE_OFFSET as u64;
        // SAFETY: `ring_bo` is mapped for the lifetime of `self` and `KMD_FENCE_OFFSET` is 8-byte aligned.
        unsafe {
            self.device.wait_user_fence_addr(
                kmd_fence_cpu,
                seq,
                DRM_XE_UFENCE_WAIT_OP_GTE,
                u64::MAX,
                self.timeout_ns,
                queue_id,
            )?;
        }

        // Verify the GPU's in-batch `MI_STORE_DATA_IMM` also landed in coherent host memory.
        // SAFETY: `ring_cpu` is 4 KiB-aligned and live; offset 0 holds the 64-bit GPU timeline fence.
        let gpu_fence = unsafe { &*(ring_cpu.cast::<AtomicU64>()) }.load(Ordering::Acquire);
        if gpu_fence < seq {
            return Err(L0Error::InvalidArgument(format!(
                "in-batch MI_STORE_DATA_IMM fence mismatch: observed {gpu_fence}, expected >= {seq}"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::zebin::{parse_ze_info, ZeKernelInfo};

    fn make_esimd_kernel() -> LoadedKernel {
        let yaml = r"---
version: '1.74'
kernels:
  - name: test_esimd
    execution_env:
      barrier_count: 1
      grf_count: 128
      simd_size: 1
      slm_size: 33792
      has_dpas: true
      require_disable_eufusion: true
      offset_to_skip_per_thread_data_load: 128
    payload_arguments:
      - arg_type: local_size
        offset: 0
        size: 12
      - arg_type: private_base_stateless
        offset: 16
        size: 8
      - arg_type: arg_byvalue
        offset: 24
        size: 8
        arg_index: 0
        source_offset: 0
      - arg_type: arg_bypointer
        offset: 32
        size: 8
        arg_index: 1
        addrspace: global
    per_thread_payload_arguments:
      - arg_type: packed_local_ids
        offset: 0
        size: 6
";
        let ze_info: ZeKernelInfo = parse_ze_info(yaml).expect("yaml").kernels.remove(0);
        let explicit_schemas = ze_info.arg_schemas().expect("schemas");
        let implicit_args = ze_info.implicit_args().expect("implicit");
        LoadedKernel {
            name: ze_info.name.clone(),
            text_offset: 512,
            text_size: 1024,
            ze_info,
            explicit_schemas,
            implicit_args,
            cross_thread_size: 64,
        }
    }

    #[test]
    fn packs_esimd_payload_with_implicit_args_and_packed_local_ids() {
        let k = make_esimd_kernel();
        let count_val: u64 = 0x1122_3344_5566_7788;
        let ptr_val: u64 = 0x0000_0010_0020_0000;
        let scratch_va: u64 = 0x0000_0010_0040_0000;
        let payload = pack_kernel_payload(
            XeGen::Gen125,
            &k,
            [4, 2, 1],
            [16, 1, 1],
            &[
                XeKernelArg::from_pod(&count_val),
                XeKernelArg::DevicePtr(ptr_val),
            ],
            scratch_va,
        )
        .expect("pack");

        assert!(payload.local_ids_by_runtime);
        assert!(!payload.emit_inline_parameter);
        assert_eq!(payload.threads_per_wg, 8);
        assert_eq!(payload.ioh_bytes.len(), 64 + 8 * 32);

        // Verify local_size [4, 2, 1], private_base_stateless, explicit scalar & ptr.
        assert_eq!(
            u32::from_le_bytes(payload.ioh_bytes[0..4].try_into().expect("x")),
            4
        );
        assert_eq!(
            u32::from_le_bytes(payload.ioh_bytes[4..8].try_into().expect("y")),
            2
        );
        assert_eq!(
            u32::from_le_bytes(payload.ioh_bytes[8..12].try_into().expect("z")),
            1
        );
        assert_eq!(
            u64::from_le_bytes(payload.ioh_bytes[16..24].try_into().expect("priv")),
            scratch_va
        );
        assert_eq!(
            u64::from_le_bytes(payload.ioh_bytes[24..32].try_into().expect("scalar")),
            count_val
        );
        assert_eq!(
            u64::from_le_bytes(payload.ioh_bytes[32..40].try_into().expect("ptr")),
            ptr_val
        );
        // Verify thread 5 (x=1, y=1, z=0) packed_local_ids at 64 + 5 * 32.
        let t5 = 64 + 5 * 32;
        assert_eq!(
            u16::from_le_bytes(payload.ioh_bytes[t5..t5 + 2].try_into().expect("lx")),
            1
        );
        assert_eq!(
            u16::from_le_bytes(payload.ioh_bytes[t5 + 2..t5 + 4].try_into().expect("ly")),
            1
        );
        assert_eq!(
            u16::from_le_bytes(payload.ioh_bytes[t5 + 4..t5 + 6].try_into().expect("lz")),
            0
        );
    }

    #[test]
    fn xe2_packs_runtime_local_ids_one_64_byte_grf_per_thread() {
        let payload = pack_kernel_payload(
            XeGen::Xe2,
            &make_esimd_kernel(),
            [4, 2, 1],
            [16, 1, 1],
            &[XeKernelArg::from_pod(&1u64), XeKernelArg::DevicePtr(0x1000)],
            0x2000,
        )
        .expect("pack");
        assert_eq!(payload.ioh_bytes.len(), 64 + 8 * 64);
        // Thread 5 (x=1, y=1, z=0) starts at 64 + 5 * 64.
        assert_eq!(&payload.ioh_bytes[384..390], &[1, 0, 1, 0, 0, 0]);
    }

    #[test]
    fn encodes_ccs_preamble_walker_and_bcs_copy_dwords_offline() {
        let k = make_esimd_kernel();
        let val: u64 = 1;
        let payload = pack_kernel_payload(
            XeGen::Gen125,
            &k,
            [8, 1, 1],
            [2, 1, 1],
            &[XeKernelArg::from_pod(&val), XeKernelArg::DevicePtr(0x1000)],
            0x2000,
        )
        .expect("pack");

        let mut dwords = Vec::new();
        encode_ccs_preamble(
            XeGen::Gen125,
            0x10_0000_0000,
            0x10_0020_0000,
            true,
            false,
            true,
            &mut dwords,
        );
        encode_compute_walker(
            XeGen::Gen125,
            &k,
            &payload,
            4096,
            [8, 1, 1],
            [2, 1, 1],
            &mut dwords,
        );
        encode_fence_and_end(0x10_0020_0000, 99, &mut dwords);

        // PipeControl(6) + PipelineSelect(1) + StateComputeMode(2) + StateBaseAddress(22)
        // + CfeState(6) + ComputeWalker(39) + PipeControl(6) + MiStoreDataImm(5) + MiBatchBufferEnd(1) = 88 DW.
        assert_eq!(dwords.len(), 88);
        // Verify Gen12.5 GeneralStateBaseAddress (SBA DW1..DW2) carries indirect_base_va (0x10_0020_0000).
        let sba_base = 6 + 1 + 2;
        let gen_state_va =
            (u64::from(dwords[sba_base + 1]) & !0xFFF) | (u64::from(dwords[sba_base + 2]) << 32);
        assert_eq!(gen_state_va, 0x10_0020_0000);
        // Verify InstructionBaseAddress (SBA DW10..DW11) carries instruction_base_va (0x10_0000_0000).
        let inst_va =
            (u64::from(dwords[sba_base + 10]) & !0xFFF) | (u64::from(dwords[sba_base + 11]) << 32);
        assert_eq!(inst_va, 0x10_0000_0000);
        // Verify systolic bit on COMPUTE_WALKER header DW0 (bit 14).
        let walker_dw0 = dwords[6 + 1 + 2 + 22 + 6];
        assert_ne!(walker_dw0 & (1 << 14), 0);
        // Verify MI_BATCH_BUFFER_END terminator.
        assert_eq!(dwords[87], MiBatchBufferEnd::default().encode()[0]);

        // Verify BCS 128-bit wide copy + 8-bit tail:
        // 65536 + 8320 + 1 = 73857 bytes -> 1x 64KiB 128b + 1x 8320B 128b + 1x 1B 8b + 1 MI_FLUSH_DW.
        let mut blt = Vec::new();
        encode_bcs_copy_packets(
            XeGen::Gen125,
            0x10_0000_0000,
            XeBufferPlacement::System,
            0x10_0020_0000,
            XeBufferPlacement::Vram,
            65536 + 8321,
            &mut blt,
        )
        .expect("blt");
        assert_eq!(blt.len(), 22 * 3 + 5);
        // Packet 0 uses XY_BPP_128_BIT (5) at DW0 bits 19..=21 and pitch 65535.
        assert_eq!((blt[0] >> 19) & 0x7, XyBlockCopyBlt::XY_BPP_128_BIT);
        assert_eq!(blt[1] & 0x3_FFFF, 65535);
        // Packet 2 (1-byte tail) uses XY_BPP_8_BIT (0) and pitch 0.
        assert_eq!((blt[44] >> 19) & 0x7, XyBlockCopyBlt::XY_BPP_8_BIT);
        assert_eq!(blt[45] & 0x3_FFFF, 0);

        // Verify delta mode switch emits only changed packets (0 DW when unchanged).
        let mut sw_same = Vec::new();
        encode_ccs_mode_switch(
            XeGen::Gen125,
            Some((true, false, true)),
            true,
            false,
            true,
            &mut sw_same,
        );
        assert_eq!(sw_same.len(), 0);
        let mut sw_grf = Vec::new();
        encode_ccs_mode_switch(
            XeGen::Gen125,
            Some((true, false, true)),
            true,
            true,
            true,
            &mut sw_grf,
        );
        assert_eq!(sw_grf.len(), 2);
    }

    #[test]
    fn encodes_hardware_slm_barriers_and_simd_masks() {
        assert_eq!(encode_slm_size(XeGen::Gen125, 0), 0);
        assert_eq!(encode_slm_size(XeGen::Gen125, 2048), 2);
        assert_eq!(encode_slm_size(XeGen::Gen125, 33792), 7);
        assert_eq!(
            encode_preferred_slm_size(XeGen::Gen125, 0, 32),
            pref_slm_allocation_size::SLM_ENCODES_0K
        );
        assert_eq!(
            encode_preferred_slm_size(XeGen::Gen125, 33792, 128),
            pref_slm_allocation_size::SLM_ENCODES_64K
        );
        assert_eq!(
            encode_preferred_slm_size(XeGen::Gen125, 32 * 1024, 32),
            pref_slm_allocation_size::SLM_ENCODES_128K
        );
        assert_eq!(encode_slm_size(XeGen::Gen125, 96 * 1024), 7);
        assert_eq!(encode_slm_size(XeGen::Xe2, 96 * 1024), 10);
        assert_eq!(encode_slm_size(XeGen::Xe2, 33792), 7);
        assert_eq!(encode_preferred_slm_size(XeGen::Xe2, 0, 32), 0);
        assert_eq!(encode_preferred_slm_size(XeGen::Xe2, 33792, 64), 3);
        assert_eq!(encode_preferred_slm_size(XeGen::Xe2, 32 * 1024, 16), 5);
        assert_eq!(encode_preferred_slm_size(XeGen::Xe2, 100 * 1024, 64), 5);
        assert_eq!(encode_barrier_count(0), 0);
        assert_eq!(encode_barrier_count(1), 1);
        assert_eq!(encode_walker_simd(1), ComputeWalkerBody::SIMD_SIZE_SIMD32);
        assert_eq!(encode_walker_simd(16), ComputeWalkerBody::SIMD_SIZE_SIMD16);
        assert_eq!(compute_execution_mask(1, 8), u32::MAX);
        assert_eq!(compute_execution_mask(16, 16), 0xFFFF);
        assert_eq!(compute_execution_mask(16, 5), 0x1F);
    }

    #[test]
    fn batch_preamble_respects_cache_policy_and_programs_cfe_overdispatch_normal() {
        let mode = CcsMode {
            has_dpas: false,
            large_grf: false,
            disable_eu_fusion: false,
        };
        let mut full = Vec::new();
        encode_ccs_batch_preamble(
            XeGen::Gen125,
            0x10_0000_0000,
            0x10_0020_0000,
            mode,
            CcsCachePolicy::InvalidateAll,
            false,
            &mut full,
        );
        let mut reuse = Vec::new();
        encode_ccs_batch_preamble(
            XeGen::Gen125,
            0x10_0000_0000,
            0x10_0020_0000,
            mode,
            CcsCachePolicy::ReuseInstructionHeap,
            false,
            &mut reuse,
        );
        assert_eq!(full.len(), 37);
        assert_eq!(reuse.len(), 37);
        // Full preamble sets DC flush + IC/CC/TC invalidation (DW1 bits 5, 11, 3, 10) and
        // InstructionBaseAddressModifyEnable (SBA DW10 bit 0) + InstructionBufferSizeModifyEnable (SBA DW15 bit 0).
        assert_ne!(full[1] & (1 << 5), 0);
        assert_ne!(full[1] & (1 << 11), 0);
        assert_eq!(reuse[1] & (1 << 5), 0);
        assert_eq!(reuse[1] & (1 << 11), 0);
        let sba_base = 6 + 1 + 2;
        assert_eq!(full[sba_base + 10] & 1, 1);
        assert_eq!(full[sba_base + 15] & 1, 1);
        assert_eq!(reuse[sba_base + 10] & 1, 0);
        assert_eq!(reuse[sba_base + 15] & 1, 0);
        // Both program DG2 CFE_STATE DW3 = (4095 << 16) | (OVER_DISPATCH_NORMAL << 14) | (1 << 3).
        let expected_cfe_dw3 = ((DG2_MAX_HARDWARE_THREADS - 1) << 16)
            | (CfeState::OVER_DISPATCH_CONTROL_OVER_DISPATCH_NORMAL << 14)
            | (1 << 3);
        assert_eq!(full[34], expected_cfe_dw3);
        assert_eq!(reuse[34], expected_cfe_dw3);
    }
}
