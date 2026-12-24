//! CPU-only recording and bounds-checking [`ComputeSink`] for offline kernel dispatch verification.
//!
//! Enables exercising [`crate::KernelCatalog`] and every `xedeek-l0` ops facade
//! (`W4a16Kernels`, `MoeKernels`, `AttnKernels`, `GdnKernels`, `MlaKernels`, `NemoChonkKernels`,
//! `MiscKernels`, `LoopKernels`, etc.) without `libze_loader.so.1` or an Intel Arc GPU.

use std::fmt;

use crate::catalog::ComputeSink;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::memory::typed_buf::SyntheticDeviceRegion;
use crate::memory::{ArenaAlloc, DeviceArena};
use crate::module::{validate_launch_args, GroupCount, GroupSize, Kernel, KernelArg, LaunchArgs};

/// Default base address for synthetic bump allocations made by [`RecordingComputeSink::alloc`].
pub const DEFAULT_MOCK_BASE_ADDR: u64 = 0x0001_0000_0000;

/// Default alignment (256 bytes, matching [`crate::DEFAULT_ARENA_ALIGNMENT`]) for synthetic bump allocations.
pub const DEFAULT_MOCK_ALLOC_ALIGN: u64 = 256;

/// A registered synthetic device USM memory range `[base, base + len)` for offline bounds validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MockMemoryRange {
    /// Human-readable diagnostic label (e.g. `"x_in"`, `"qweight"`, `"kv_cache"`).
    pub label: String,
    /// Non-zero starting 64-bit synthetic device address.
    pub base: u64,
    /// Non-zero byte length of the registered allocation.
    pub len: u64,
    /// Required power-of-two byte alignment for pointers targeting this range (`>= 1`).
    pub min_align: u64,
}

impl MockMemoryRange {
    /// Construct a validated synthetic memory range `[base, base + len)` with 1-byte alignment.
    pub fn new(label: impl Into<String>, base: u64, len: u64) -> L0Result<Self> {
        if base == 0 {
            return Err(L0Error::InvalidArgument(
                "mock memory range base address must be non-zero".into(),
            ));
        }
        if len == 0 {
            return Err(L0Error::InvalidArgument(
                "mock memory range length must be > 0".into(),
            ));
        }
        if base.checked_add(len).is_none() {
            return Err(L0Error::InvalidArgument(format!(
                "mock memory range overflow: base=0x{base:x}, len={len}"
            )));
        }
        Ok(Self {
            label: label.into(),
            base,
            len,
            min_align: 1,
        })
    }

    /// Attach a required power-of-two alignment to this range, checking `base % min_align == 0`.
    pub fn with_align(mut self, min_align: u64) -> L0Result<Self> {
        validate_power_of_two_align("range min_align", min_align)?;
        if !self.base.is_multiple_of(min_align) {
            return Err(L0Error::InvalidArgument(format!(
                "mock memory range `{}` base 0x{:x} is not aligned to {min_align} bytes",
                self.label, self.base
            )));
        }
        self.min_align = min_align;
        Ok(self)
    }

    /// Exclusive end address `base + len`.
    #[inline]
    pub const fn end(&self) -> u64 {
        self.base + self.len
    }

    /// Returns `true` if `addr` falls within `[self.base, self.end())`.
    #[inline]
    pub const fn contains(&self, addr: u64) -> bool {
        addr >= self.base && addr < self.end()
    }

    /// Returns `true` if the byte slice `[addr, addr + bytes)` lies completely within this range.
    #[inline]
    pub const fn contains_slice(&self, addr: u64, bytes: u64) -> bool {
        if bytes == 0 {
            return self.contains(addr);
        }
        match addr.checked_add(bytes) {
            Some(end) => addr >= self.base && end <= self.end(),
            None => false,
        }
    }

    /// Returns `true` if `self` and `other` share at least one byte address.
    #[inline]
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.base < other.end() && other.base < self.end()
    }
}

/// Snapshot of one validated kernel dispatch captured by [`RecordingComputeSink`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedLaunch {
    /// Mangled or synthetic symbol name of the dispatched [`Kernel`].
    pub kernel_name: String,
    /// Work-group dimensions `(x, y, z)`.
    pub group_size: GroupSize,
    /// Dispatch grid dimensions `(x, y, z)`.
    pub group_count: GroupCount,
    /// Ordered arguments passed to the kernel.
    pub args: Vec<KernelArg>,
    /// Whether a signal [`Event`] was supplied.
    pub has_signal_event: bool,
    /// Number of wait [`Event`] dependencies supplied.
    pub wait_event_count: usize,
}

impl RecordedLaunch {
    /// Borrow argument at 0-based `index`.
    #[inline]
    pub fn arg(&self, index: usize) -> Option<&KernelArg> {
        self.args.get(index)
    }

    /// Decode a [`KernelArg::DevicePtr`] at 0-based `index`.
    #[inline]
    pub fn device_ptr(&self, index: usize) -> Option<u64> {
        self.arg(index)?.as_device_ptr()
    }

    /// Decode a 32-bit signed integer scalar at 0-based `index`.
    #[inline]
    pub fn scalar_i32(&self, index: usize) -> Option<i32> {
        self.arg(index)?.as_i32()
    }

    /// Decode a 64-bit unsigned integer scalar at 0-based `index`.
    #[inline]
    pub fn scalar_u64(&self, index: usize) -> Option<u64> {
        self.arg(index)?.as_u64()
    }

    /// Decode a 32-bit IEEE float scalar at 0-based `index`.
    #[inline]
    pub fn scalar_f32(&self, index: usize) -> Option<f32> {
        self.arg(index)?.as_f32()
    }

    /// Decode a 1-byte boolean scalar at 0-based `index`.
    #[inline]
    pub fn scalar_bool(&self, index: usize) -> Option<bool> {
        self.arg(index)?.as_bool()
    }

    /// Decode a dynamic SLM size in bytes at 0-based `index`.
    #[inline]
    pub fn local_mem(&self, index: usize) -> Option<usize> {
        self.arg(index)?.as_local_mem()
    }

    /// Borrow raw by-value POD bytes at 0-based `index`.
    #[inline]
    pub fn pod_bytes(&self, index: usize) -> Option<&[u8]> {
        self.arg(index)?.as_scalar_bytes()
    }

    /// Iterate over `(arg_index, device_addr)` for every [`KernelArg::DevicePtr`] argument.
    pub fn device_ptrs(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        self.args
            .iter()
            .enumerate()
            .filter_map(|(idx, arg)| arg.as_device_ptr().map(|addr| (idx, addr)))
    }
}

#[derive(Debug, Clone)]
struct NonNullRule {
    kernel_pattern: String,
    arg_indices: Vec<usize>,
}

/// CPU-only recording & bounds-checking [`ComputeSink`] for offline kernel dispatch tests.
///
/// # Validation
/// On every [`ComputeSink::launch_kernel`] call, `RecordingComputeSink` validates:
/// 1. Non-zero `group_size` and `group_count` dimensions (matching [`crate::ImmediateList`]).
/// 2. `.ze_info` argument schema parity whenever [`Kernel::has_arg_schema`] is `true` (or rejects
///    unschematized kernels when [`Self::with_require_schema`] is enabled).
/// 3. Non-zero [`KernelArg::LocalMem`] byte counts.
/// 4. Non-null device pointer rules ([`Self::with_reject_null_ptrs`] and
///    [`Self::require_non_null_args`]).
/// 5. Address-range containment and alignment checks against registered [`MockMemoryRange`]s
///    (automatically active whenever at least one range is registered, or unconditionally when
///    constructed via [`Self::strict`] / [`Self::with_strict_bounds`]).
///
/// Launches that fail validation return `Err(L0Error::InvalidArgument(_))` and are **not**
/// recorded.
pub struct RecordingComputeSink {
    launches: Vec<RecordedLaunch>,
    ranges: Vec<MockMemoryRange>,
    non_null_rules: Vec<NonNullRule>,
    strict_bounds: bool,
    reject_null_ptrs: bool,
    require_schema: bool,
    min_ptr_align: u64,
    next_alloc_addr: u64,
}

impl Default for RecordingComputeSink {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for RecordingComputeSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecordingComputeSink")
            .field("launch_count", &self.launches.len())
            .field("range_count", &self.ranges.len())
            .field("strict_bounds", &self.strict_bounds)
            .field("reject_null_ptrs", &self.reject_null_ptrs)
            .field("require_schema", &self.require_schema)
            .field("min_ptr_align", &self.min_ptr_align)
            .finish_non_exhaustive()
    }
}

impl RecordingComputeSink {
    /// Create a recording sink that activates bounds checking as soon as any memory range is registered.
    pub fn new() -> Self {
        Self {
            launches: Vec::new(),
            ranges: Vec::new(),
            non_null_rules: Vec::new(),
            strict_bounds: false,
            reject_null_ptrs: false,
            require_schema: false,
            min_ptr_align: 1,
            next_alloc_addr: DEFAULT_MOCK_BASE_ADDR,
        }
    }

    /// Create a strict recording sink that requires every non-null device pointer to belong to a
    /// registered [`MockMemoryRange`], even before any range has been registered.
    pub fn strict() -> Self {
        Self::new().with_strict_bounds(true)
    }

    /// Require every non-null device pointer to belong to a registered [`MockMemoryRange`] even
    /// when zero ranges have been registered.
    pub fn with_strict_bounds(mut self, strict: bool) -> Self {
        self.strict_bounds = strict;
        self
    }

    /// Reject any null (`0u64`) [`KernelArg::DevicePtr`] argument on every launch.
    pub fn with_reject_null_ptrs(mut self, reject: bool) -> Self {
        self.reject_null_ptrs = reject;
        self
    }

    /// Require every launched kernel to carry an explicit `.ze_info` argument schema.
    pub fn with_require_schema(mut self, require: bool) -> Self {
        self.require_schema = require;
        self
    }

    /// Enforce a global minimum power-of-two byte alignment on all non-null device pointers.
    pub fn with_min_ptr_alignment(mut self, align: u64) -> L0Result<Self> {
        validate_power_of_two_align("min_ptr_alignment", align)?;
        self.min_ptr_align = align;
        Ok(self)
    }

    /// Require that every [`KernelArg::DevicePtr`] at `arg_indices` is non-null (`!= 0`) whenever
    /// a launched kernel's name contains `kernel_pattern` (empty pattern matches all kernels).
    pub fn require_non_null_args(
        &mut self,
        kernel_pattern: impl Into<String>,
        arg_indices: impl IntoIterator<Item = usize>,
    ) -> &mut Self {
        self.non_null_rules.push(NonNullRule {
            kernel_pattern: kernel_pattern.into(),
            arg_indices: arg_indices.into_iter().collect(),
        });
        self
    }

    /// Register a synthetic non-overlapping device memory range `[base, base + len)` with 1-byte alignment.
    pub fn register_range(
        &mut self,
        label: impl Into<String>,
        base: u64,
        len: u64,
    ) -> L0Result<()> {
        let range = MockMemoryRange::new(label, base, len)?;
        self.insert_range(range)
    }

    /// Register a synthetic non-overlapping device memory range `[base, base + len)` enforcing
    /// power-of-two `min_align` on pointers targeting this range.
    pub fn register_aligned_range(
        &mut self,
        label: impl Into<String>,
        base: u64,
        len: u64,
        min_align: u64,
    ) -> L0Result<()> {
        let range = MockMemoryRange::new(label, base, len)?.with_align(min_align)?;
        self.insert_range(range)
    }

    fn insert_range(&mut self, range: MockMemoryRange) -> L0Result<()> {
        for existing in &self.ranges {
            if existing.overlaps(&range) {
                return Err(L0Error::InvalidArgument(format!(
                    "mock memory range `{}` [0x{:x}..0x{:x}) overlaps existing `{}` [0x{:x}..0x{:x})",
                    range.label,
                    range.base,
                    range.end(),
                    existing.label,
                    existing.base,
                    existing.end(),
                )));
            }
        }
        self.ranges.push(range);
        Ok(())
    }

    /// Bump-allocate and register a fresh non-overlapping synthetic memory range of `len` bytes
    /// (aligned to [`DEFAULT_MOCK_ALLOC_ALIGN`], with `min_align = 1`).
    pub fn alloc(&mut self, label: impl Into<String>, len: u64) -> L0Result<u64> {
        self.alloc_aligned(label, len, 1)
    }

    /// Bump-allocate and register a fresh non-overlapping synthetic memory range of `len` bytes
    /// enforcing `min_align` on pointers targeting this allocation.
    pub fn alloc_aligned(
        &mut self,
        label: impl Into<String>,
        len: u64,
        min_align: u64,
    ) -> L0Result<u64> {
        validate_power_of_two_align("alloc min_align", min_align)?;
        if len == 0 {
            return Err(L0Error::InvalidArgument(
                "mock allocation length must be > 0".into(),
            ));
        }
        let step_align = min_align.max(DEFAULT_MOCK_ALLOC_ALIGN);
        let mut candidate = align_up_u64(self.next_alloc_addr, step_align)?;
        loop {
            let end = candidate.checked_add(len).ok_or_else(|| {
                L0Error::InvalidArgument(format!(
                    "mock allocator address overflow for len={len} at 0x{candidate:x}"
                ))
            })?;
            if let Some(conflict) = self
                .ranges
                .iter()
                .find(|r| candidate < r.end() && r.base < end)
            {
                candidate = align_up_u64(conflict.end(), step_align)?;
                continue;
            }
            let range = MockMemoryRange::new(label, candidate, len)?.with_align(min_align)?;
            self.ranges.push(range);
            self.next_alloc_addr = align_up_u64(end, DEFAULT_MOCK_ALLOC_ALIGN).unwrap_or(end);
            return Ok(candidate);
        }
    }

    /// Allocate a non-overlapping synthetic [`SyntheticDeviceRegion`] of `len` bytes aligned to
    /// [`DEFAULT_MOCK_ALLOC_ALIGN`] and register it in this sink's bounds table.
    pub fn alloc_region(
        &mut self,
        label: impl Into<String>,
        len: usize,
    ) -> L0Result<SyntheticDeviceRegion> {
        let len_u64 = u64::try_from(len)
            .map_err(|_| L0Error::InvalidArgument("mock region length exceeds u64".into()))?;
        let base = self.alloc_aligned(label, len_u64, DEFAULT_MOCK_ALLOC_ALIGN)?;
        SyntheticDeviceRegion::new(base, len)
    }

    /// Register an existing [`SyntheticDeviceRegion`] in this sink's bounds table.
    pub fn register_region(
        &mut self,
        label: impl Into<String>,
        region: &SyntheticDeviceRegion,
    ) -> L0Result<()> {
        let len_u64 = u64::try_from(region.len())
            .map_err(|_| L0Error::InvalidArgument("mock region length exceeds u64".into()))?;
        self.register_range(label, region.device_addr(), len_u64)
    }

    /// All currently registered synthetic memory ranges.
    #[inline]
    pub fn ranges(&self) -> &[MockMemoryRange] {
        &self.ranges
    }

    /// Look up the registered synthetic memory range containing `addr`, if any.
    pub fn find_range(&self, addr: u64) -> Option<&MockMemoryRange> {
        self.ranges.iter().find(|r| r.contains(addr))
    }

    /// Remove all registered synthetic memory ranges (retaining recorded launches).
    pub fn clear_ranges(&mut self) {
        self.ranges.clear();
    }

    /// All recorded kernel launches in exact submission order.
    #[inline]
    pub fn launches(&self) -> &[RecordedLaunch] {
        &self.launches
    }

    /// Number of recorded kernel launches.
    #[inline]
    pub fn launch_count(&self) -> usize {
        self.launches.len()
    }

    /// Returns `true` if no launches have been recorded yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.launches.is_empty()
    }

    /// Borrow the most recently recorded launch, if any.
    #[inline]
    pub fn last_launch(&self) -> Option<&RecordedLaunch> {
        self.launches.last()
    }

    /// Collect recorded kernel symbol names in submission order.
    pub fn kernel_names(&self) -> Vec<&str> {
        self.launches
            .iter()
            .map(|l| l.kernel_name.as_str())
            .collect()
    }

    /// Return all recorded launches whose kernel name contains `substring`.
    pub fn launches_matching<'a>(&'a self, substring: &str) -> Vec<&'a RecordedLaunch> {
        self.launches
            .iter()
            .filter(|l| l.kernel_name.contains(substring))
            .collect()
    }

    /// Clear all recorded launches (retaining registered memory ranges and validation config).
    pub fn clear_launches(&mut self) {
        self.launches.clear();
    }

    /// Drain and return all recorded launches in submission order.
    pub fn take_launches(&mut self) -> Vec<RecordedLaunch> {
        std::mem::take(&mut self.launches)
    }

    fn validate_launch(
        &self,
        kernel: &Kernel,
        group_size: GroupSize,
        group_count: GroupCount,
        args: &LaunchArgs,
    ) -> L0Result<()> {
        if group_size.x == 0 || group_size.y == 0 || group_size.z == 0 {
            return Err(L0Error::InvalidArgument(format!(
                "group size dimensions must be > 0, got {group_size:?}"
            )));
        }
        if group_count.x == 0 || group_count.y == 0 || group_count.z == 0 {
            return Err(L0Error::InvalidArgument(format!(
                "group count dimensions must be > 0, got {group_count:?}"
            )));
        }
        if kernel.has_arg_schema() {
            validate_launch_args(kernel.name(), kernel.arg_schemas(), args.args())?;
        } else if self.require_schema {
            return Err(L0Error::InvalidArgument(format!(
                "kernel `{}` lacks an explicit .ze_info argument schema (require_schema enabled)",
                kernel.name()
            )));
        }

        let check_bounds = self.strict_bounds || !self.ranges.is_empty();
        for (idx, arg) in args.args().iter().enumerate() {
            match *arg {
                KernelArg::LocalMem(0) => {
                    return Err(L0Error::InvalidArgument(format!(
                        "kernel `{}` arg[{idx}] local_mem size must be > 0",
                        kernel.name()
                    )));
                }
                KernelArg::DevicePtr(0) => {
                    if self.reject_null_ptrs {
                        return Err(L0Error::InvalidArgument(format!(
                            "kernel `{}` arg[{idx}] is null (reject_null_ptrs enabled)",
                            kernel.name()
                        )));
                    }
                    if self.is_required_non_null(kernel.name(), idx) {
                        return Err(L0Error::InvalidArgument(format!(
                            "kernel `{}` arg[{idx}] is a required non-null device pointer",
                            kernel.name()
                        )));
                    }
                }
                KernelArg::DevicePtr(addr) => {
                    if self.min_ptr_align > 1 && !addr.is_multiple_of(self.min_ptr_align) {
                        return Err(L0Error::InvalidArgument(format!(
                            "kernel `{}` arg[{idx}] device pointer 0x{addr:x} is not aligned to {} bytes",
                            kernel.name(),
                            self.min_ptr_align
                        )));
                    }
                    if check_bounds {
                        let Some(range) = self.find_range(addr) else {
                            return Err(L0Error::InvalidArgument(format!(
                                "kernel `{}` arg[{idx}] device pointer 0x{addr:x} is outside all {} registered memory ranges",
                                kernel.name(),
                                self.ranges.len()
                            )));
                        };
                        if range.min_align > 1 && !addr.is_multiple_of(range.min_align) {
                            return Err(L0Error::InvalidArgument(format!(
                                "kernel `{}` arg[{idx}] device pointer 0x{addr:x} in range `{}` is not aligned to {} bytes",
                                kernel.name(),
                                range.label,
                                range.min_align
                            )));
                        }
                    }
                }
                KernelArg::LocalMem(_) | KernelArg::Scalar(_) => {}
            }
        }
        Ok(())
    }

    fn is_required_non_null(&self, kernel_name: &str, arg_index: usize) -> bool {
        self.non_null_rules.iter().any(|rule| {
            (rule.kernel_pattern.is_empty() || kernel_name.contains(&rule.kernel_pattern))
                && rule.arg_indices.contains(&arg_index)
        })
    }
}

impl ComputeSink for RecordingComputeSink {
    #[inline]
    fn accepts_synthetic_buffers(&self) -> bool {
        true
    }

    fn launch_kernel(
        &mut self,
        kernel: &Kernel,
        group_size: GroupSize,
        group_count: GroupCount,
        args: &LaunchArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.validate_launch(kernel, group_size, group_count, args)?;
        self.launches.push(RecordedLaunch {
            kernel_name: kernel.name().to_owned(),
            group_size,
            group_count,
            args: args.args().to_vec(),
            has_signal_event: signal.is_some(),
            wait_event_count: wait.len(),
        });
        Ok(())
    }

    fn copy_d2d_arena(
        &mut self,
        arena: &mut DeviceArena,
        dst: ArenaAlloc,
        dst_offset: usize,
        src: ArenaAlloc,
        src_offset: usize,
        len: usize,
        _signal: Option<&Event>,
        _wait: &[&Event],
    ) -> L0Result<()> {
        let dst_end = dst_offset
            .checked_add(len)
            .ok_or_else(|| L0Error::InvalidArgument("mock copy_d2d_arena dst overflow".into()))?;
        let src_end = src_offset
            .checked_add(len)
            .ok_or_else(|| L0Error::InvalidArgument("mock copy_d2d_arena src overflow".into()))?;
        if dst_end > dst.size || src_end > src.size {
            return Err(L0Error::InvalidArgument(format!(
                "mock copy_d2d_arena out of slice bounds: dst=[{dst_offset}..{dst_end})/{}, src=[{src_offset}..{src_end})/{}",
                dst.size, src.size
            )));
        }
        if dst.slab_idx == src.slab_idx {
            let d0 = dst.offset.checked_add(dst_offset).ok_or_else(|| {
                L0Error::InvalidArgument("mock copy_d2d_arena dst slab offset overflow".into())
            })?;
            let s0 = src.offset.checked_add(src_offset).ok_or_else(|| {
                L0Error::InvalidArgument("mock copy_d2d_arena src slab offset overflow".into())
            })?;
            if d0 < s0.saturating_add(len) && s0 < d0.saturating_add(len) {
                return Err(L0Error::InvalidArgument(
                    "mock copy_d2d_arena overlapping dst and src ranges".into(),
                ));
            }
        }
        let dst_addr = arena.device_addr(dst)? + dst_offset as u64;
        let src_addr = arena.device_addr(src)? + src_offset as u64;
        if len > 0 && (self.strict_bounds || !self.ranges.is_empty()) {
            let last = (len - 1) as u64;
            for (label, base) in [("dst", dst_addr), ("src", src_addr)] {
                if self.find_range(base).is_none() || self.find_range(base + last).is_none() {
                    return Err(L0Error::InvalidArgument(format!(
                        "mock copy_d2d_arena {label} [0x{base:x}..0x{:x}) outside registered ranges",
                        base + len as u64
                    )));
                }
            }
        }
        Ok(())
    }
}

fn validate_power_of_two_align(label: &str, align: u64) -> L0Result<()> {
    if align == 0 || !align.is_power_of_two() {
        return Err(L0Error::InvalidArgument(format!(
            "{label} must be a power of two, got {align}"
        )));
    }
    Ok(())
}

fn align_up_u64(addr: u64, align: u64) -> L0Result<u64> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    addr.checked_add(mask).map(|v| v & !mask).ok_or_else(|| {
        L0Error::InvalidArgument(format!("address alignment overflow at 0x{addr:x}"))
    })
}

/// Synthesize the non-hot ESIMD kernels in [`crate::KernelUnit::LoopOps`] used by `LoopKernels`
/// and `dspark_ops`.
pub(crate) fn loop_ops_mock_kernels() -> Vec<Kernel> {
    const NAMES: &[&str] = &[
        "_ZTS_mock_launch_inkling_depth_norm_integral_constantIbLb0EEE",
        "_ZTS_mock_launch_inkling_depth_norm_integral_constantIbLb1EEE",
        "_ZTS_mock_launch_inkling_controller_v2_nd_itemILi2EEEE_",
        "_ZTS_mock_launch_controller_v2_tail_2304ILb0EE_nd_itemILi2EEEE_",
        "_ZTS_mock_launch_controller_v2_tail_2304ILb0EE_nd_itemILi2EEEE0_",
        "_ZTS_mock_launch_controller_v2_tail_2304ILb0EE_nd_itemILi2EEEE1_",
        "_ZTS_mock_launch_controller_v2_tail_2304ILb1EE_nd_itemILi2EEEE_",
        "_ZTS_mock_launch_controller_v2_tail_2304ILb1EE_nd_itemILi2EEEE0_",
        "_ZTS_mock_launch_controller_v2_tail_2304ILb1EE_nd_itemILi2EEEE1_",
        "_ZTS_mock_launch_inkling_qrgs_kv_w4a16",
        "_ZTS_mock_launch_inkling_attn_prep_store_q8_implILb0EE",
        "_ZTS_mock_launch_inkling_attn_prep_store_q8_implILb1EE",
        "_ZTS_mock_launch_inkling_o_proj_sconv_res",
        "_ZTS_mock_launch_inkling_moe_router_topk_integral_constantIbLb0EEE",
        "_ZTS_mock_launch_inkling_moe_router_topk_integral_constantIbLb1EEE",
        "_ZTS_mock_launch_inkling_moe_router_topk_nd_itemILi1EEEE0_",
        "_ZTS_mock_launch_inkling_moe_gate_up_swiglu_implILi1EE",
        "_ZTS_mock_launch_inkling_moe_gate_up_swiglu_implILi2EE",
        "_ZTS_mock_launch_inkling_moe_down_sconv_res",
        "_ZTS_mock_launch_inkling_f16_softcap_argmax_nd_itemILi1EEEE_",
        "_ZTS_mock_launch_inkling_f16_softcap_argmax_nd_itemILi1EEEE0_",
        "_ZTS_mock_launch_inkling_sconv_res_batched",
        "_ZTS_mock_launch_inkling_dspark_mix",
        "_ZTS_mock_launch_inkling_dspark_store_ctx_kv",
        "_ZTS_mock_launch_inkling_dspark_init_block",
        "_ZTS_mock_launch_inkling_dspark_block_qk_rope",
        "_ZTS_mock_launch_inkling_dspark_attn",
        "_ZTS_mock_launch_inkling_dspark_swiglu",
        "_ZTS_mock_launch_inkling_dspark_markov_pre",
        "_ZTS_mock_launch_inkling_dspark_topk256_f16",
        "_ZTS_mock_launch_inkling_dspark_markov_step_nd_itemILi1EEEE_",
        "_ZTS_mock_launch_inkling_dspark_markov_step_nd_itemILi1EEEE0_",
        "_ZTS_mock_launch_inkling_dspark_markov_step_nd_itemILi1EEEE1_",
        "_ZTS_mock_launch_inkling_dspark_markov_rerank_argmax_nd_itemILi1EEEE_",
        "_ZTS_mock_launch_inkling_dspark_markov_rerank_argmax_nd_itemILi1EEEE0_",
    ];
    NAMES.iter().copied().map(Kernel::synthetic_esimd).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zebin::{ZeArgKind, ZeArgSchema, ZeExecutionEnv};

    #[test]
    fn memory_range_validates_bounds_overflow_and_alignment() {
        assert!(MockMemoryRange::new("null", 0, 64).is_err());
        assert!(MockMemoryRange::new("empty", 0x1000, 0).is_err());
        assert!(MockMemoryRange::new("overflow", u64::MAX - 8, 16).is_err());

        let r = MockMemoryRange::new("buf", 0x1000, 256)
            .unwrap()
            .with_align(64)
            .unwrap();
        assert_eq!(r.end(), 0x1100);
        assert!(r.contains(0x1000));
        assert!(r.contains(0x10ff));
        assert!(!r.contains(0x0fff));
        assert!(!r.contains(0x1100));
        assert!(r.contains_slice(0x1000, 256));
        assert!(!r.contains_slice(0x1001, 256));
        assert!(!r.contains_slice(u64::MAX, 16));

        assert!(MockMemoryRange::new("bad_align", 0x1000, 64)
            .unwrap()
            .with_align(0)
            .is_err());
        assert!(MockMemoryRange::new("bad_align", 0x1000, 64)
            .unwrap()
            .with_align(3)
            .is_err());
        assert!(MockMemoryRange::new("unaligned_base", 0x1004, 64)
            .unwrap()
            .with_align(16)
            .is_err());
    }

    #[test]
    fn sink_rejects_overlapping_ranges_and_bump_allocator_skips_registered_regions() {
        let mut sink = RecordingComputeSink::strict();
        sink.register_range("manual", DEFAULT_MOCK_BASE_ADDR, 1024)
            .unwrap();
        assert!(sink
            .register_range("overlap", DEFAULT_MOCK_BASE_ADDR + 512, 1024)
            .is_err());

        let a = sink.alloc("a", 512).unwrap();
        let b = sink.alloc_aligned("b", 128, 64).unwrap();
        assert!(a >= DEFAULT_MOCK_BASE_ADDR + 1024);
        assert!(b >= a + 512);
        assert_eq!(b % 64, 0);
        assert_eq!(sink.ranges().len(), 3);
    }

    #[test]
    fn sink_enforces_bounds_alignment_nulls_and_schema_atomically() {
        let schema = vec![
            ZeArgSchema {
                arg_index: 0,
                kind: ZeArgKind::DevicePtr { byte_size: 8 },
            },
            ZeArgSchema {
                arg_index: 1,
                kind: ZeArgKind::DevicePtr { byte_size: 8 },
            },
            ZeArgSchema {
                arg_index: 2,
                kind: ZeArgKind::ByValue { byte_size: 4 },
            },
        ];
        let kernel = Kernel::synthetic_with_schema(
            "test_kernel",
            ZeExecutionEnv {
                simd_size: 1,
                ..ZeExecutionEnv::default()
            },
            schema,
        )
        .unwrap();

        let mut sink = RecordingComputeSink::strict()
            .with_require_schema(true)
            .with_min_ptr_alignment(16)
            .unwrap();
        sink.register_aligned_range("buf", 0x2000, 1024, 32)
            .unwrap();
        sink.require_non_null_args("test_kernel", [0]);

        // Null required arg[0] fails; launch is not recorded.
        let bad_null = LaunchArgs::new().null_ptr().null_ptr().scalar_i32(1);
        assert!(sink.exec_1d(&kernel, 16, 1, &bad_null).is_err());
        assert!(sink.is_empty());

        // Out-of-bounds pointer fails.
        let bad_oob = LaunchArgs::new()
            .device_addr(0x2000 + 1024)
            .null_ptr()
            .scalar_i32(1);
        assert!(sink.exec_1d(&kernel, 16, 1, &bad_oob).is_err());

        // Passes global 16B alignment but fails range 32B alignment.
        let bad_align = LaunchArgs::new()
            .device_addr(0x2010)
            .null_ptr()
            .scalar_i32(1);
        assert!(sink.exec_1d(&kernel, 16, 1, &bad_align).is_err());

        // Schema arg count mismatch fails.
        let bad_schema = LaunchArgs::new().device_addr(0x2000);
        assert!(sink.exec_1d(&kernel, 16, 1, &bad_schema).is_err());

        // Zero group_count fails.
        let ok_args = LaunchArgs::new()
            .device_addr(0x2020)
            .null_ptr()
            .scalar_i32(7);
        assert!(sink.exec_1d(&kernel, 16, 0, &ok_args).is_err());
        assert!(sink.is_empty());

        // Valid launch succeeds and records exact state.
        sink.exec_1d(&kernel, 16, 4, &ok_args).unwrap();
        assert_eq!(sink.launch_count(), 1);
        let rec = sink.last_launch().unwrap();
        assert_eq!(rec.kernel_name, "test_kernel");
        assert_eq!(rec.group_size, GroupSize::d1(16));
        assert_eq!(rec.group_count, GroupCount::d1(4));
        assert_eq!(rec.device_ptr(0), Some(0x2020));
        assert_eq!(rec.device_ptr(1), Some(0));
        assert_eq!(rec.scalar_i32(2), Some(7));
    }
}
