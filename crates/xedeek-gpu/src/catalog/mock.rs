//! CPU-only recording and bounds-checking [`ComputeSink`] for offline kernel dispatch verification.
//!
//! Enables exercising [`crate::KernelCatalog`] and every `xedeek-gpu` ops facade
//! (`W4a16Kernels`, `MoeKernels`, `AttnKernels`, `GdnKernels`, `MlaKernels`, `NemoChonkKernels`,
//! `MiscKernels`, `LoopKernels`, etc.) without `libze_loader.so.1` or an Intel Arc GPU.

use std::fmt;

use crate::catalog::ComputeSink;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hazard::{HazardTracker, MemoryAccess};
use crate::memory::typed_buf::SyntheticDeviceRegion;
use crate::memory::{ArenaAlloc, DeviceArena};
use crate::module::{validate_launch_args, GroupCount, GroupSize, Kernel, KernelArg, LaunchArgs};

/// Default base address for synthetic bump allocations made by [`RecordingComputeSink::alloc`].
pub(crate) const DEFAULT_MOCK_BASE_ADDR: u64 = 0x0001_0000_0000;

/// Default alignment (256 bytes, matching [`crate::DEFAULT_ARENA_ALIGNMENT`]) for synthetic bump allocations.
pub(crate) const DEFAULT_MOCK_ALLOC_ALIGN: u64 = 256;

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
    pub(crate) fn with_align(mut self, min_align: u64) -> L0Result<Self> {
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
    /// Declared read/write VRAM intervals touched by this launch.
    pub accesses: Vec<MemoryAccess>,
    /// Barrier epoch in which this launch was recorded.
    pub barrier_epoch: u64,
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
}

#[derive(Debug, Clone)]
struct NonNullRule {
    kernel_pattern: String,
    arg_indices: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HazardCheck {
    Disabled,
    Enabled,
}

/// CPU-only recording & bounds-checking [`ComputeSink`] for offline kernel dispatch tests.
///
/// # Validation
/// On every [`ComputeSink::launch_kernel`] call, `RecordingComputeSink` validates:
/// 1. Non-zero `group_size` and `group_count` dimensions (matching [`crate::ImmediateList`]).
/// 2. `.ze_info` argument schema parity whenever [`Kernel::has_arg_schema`] is `true` (or rejects
///    unschematized kernels when [`Self::with_require_schema`] is enabled).
/// 3. Non-zero [`KernelArg::LocalMem`] byte counts.
/// 4. Non-null device pointer rules ([`Self::require_non_null_args`]).
/// 5. Address-range containment and alignment checks against registered [`MockMemoryRange`]s
///    (automatically active whenever at least one range is registered, or unconditionally when
///    constructed via [`Self::strict`]).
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
    hazard_check: HazardCheck,
    hazards: HazardTracker,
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
            hazard_check: HazardCheck::Disabled,
            hazards: HazardTracker::default(),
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
    pub(crate) fn with_strict_bounds(mut self, strict: bool) -> Self {
        self.strict_bounds = strict;
        self
    }

    /// Require every launched kernel to carry an explicit `.ze_info` argument schema.
    pub fn with_require_schema(mut self, require: bool) -> Self {
        self.require_schema = require;
        self
    }

    /// Enable or disable offline intra-epoch RAW/WAW/WAR GPU memory hazard verification.
    pub fn with_hazard_check(mut self, enabled: bool) -> Self {
        self.hazard_check = if enabled {
            HazardCheck::Enabled
        } else {
            HazardCheck::Disabled
        };
        self
    }

    /// Current barrier epoch counter incremented by [`ComputeSink::append_barrier`].
    #[inline]
    pub const fn barrier_epoch(&self) -> u64 {
        self.hazards.barrier_epoch()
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
    /// (aligned to `DEFAULT_MOCK_ALLOC_ALIGN`, with `min_align = 1`).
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
    /// `DEFAULT_MOCK_ALLOC_ALIGN` and register it in this sink's bounds table.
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

    /// All currently registered synthetic memory ranges.
    #[inline]
    pub fn ranges(&self) -> &[MockMemoryRange] {
        &self.ranges
    }

    /// Look up the registered synthetic memory range containing `addr`, if any.
    pub(crate) fn find_range(&self, addr: u64) -> Option<&MockMemoryRange> {
        self.ranges.iter().find(|r| r.contains(addr))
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
        self.hazards.reset_epoch();
    }

    /// Drain and return all recorded launches in submission order.
    pub fn take_launches(&mut self) -> Vec<RecordedLaunch> {
        self.hazards.reset_epoch();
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
        let raw_args = args.args();
        if kernel.has_arg_schema() {
            validate_launch_args(kernel.name(), kernel.arg_schemas(), raw_args)?;
        } else if self.require_schema {
            return Err(L0Error::InvalidArgument(format!(
                "kernel `{}` lacks an explicit .ze_info argument schema (require_schema enabled)",
                kernel.name()
            )));
        }

        for (idx, arg) in raw_args.iter().enumerate() {
            match *arg {
                KernelArg::LocalMem(0) => {
                    return Err(L0Error::InvalidArgument(format!(
                        "kernel `{}` arg[{idx}] local_mem size must be > 0",
                        kernel.name()
                    )));
                }
                KernelArg::DevicePtr(addr) => {
                    let req = self.is_required_non_null(kernel.name(), idx);
                    self.validate_ptr(kernel.name(), &format!("arg[{idx}]"), addr, req)?;
                }
                KernelArg::LocalMem(_) | KernelArg::Scalar(_) => {}
            }
        }
        for (i, fields) in args.pod_ptr_fields().into_iter().flatten() {
            if let Some(KernelArg::Scalar(b)) = raw_args.get(i) {
                for &(f, o) in fields {
                    if let Some(raw) = b.get(o..o + 8) {
                        let a = u64::from_le_bytes(raw.try_into().expect("8-byte"));
                        self.validate_ptr(kernel.name(), &format!("arg[{i}].{f}"), a, false)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_ptr(&self, k: &str, lbl: &str, addr: u64, req: bool) -> L0Result<()> {
        if addr == 0 {
            crate::ensure_l0_arg!(
                !(self.reject_null_ptrs || req),
                "kernel `{k}` {lbl} is null"
            );
            return Ok(());
        }
        let ma = self.min_ptr_align;
        crate::ensure_l0_arg!(
            ma <= 1 || addr.is_multiple_of(ma),
            "kernel `{k}` {lbl} ptr 0x{addr:x} unaligned ({ma}B)"
        );
        if self.strict_bounds || !self.ranges.is_empty() {
            let n = self.ranges.len();
            let r = self.find_range(addr).ok_or_else(|| {
                L0Error::InvalidArgument(format!(
                    "kernel `{k}` {lbl} ptr 0x{addr:x} is outside all {n} registered ranges"
                ))
            })?;
            crate::ensure_l0_arg!(
                r.min_align <= 1 || addr.is_multiple_of(r.min_align),
                "kernel `{k}` {lbl} ptr 0x{addr:x} in `{}` unaligned ({}B)",
                r.label,
                r.min_align
            );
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

    fn reserve_mutable_arg_cmd_id(&mut self) -> L0Result<Option<u64>> {
        Ok(Some((self.launches.len() + 1) as u64))
    }

    fn append_barrier(&mut self) -> L0Result<()> {
        self.hazards.append_barrier();
        Ok(())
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
        if self.hazard_check == HazardCheck::Enabled {
            let wait_tokens: Vec<u64> = wait.iter().map(|ev| ev.sync_token()).collect();
            self.hazards.check_and_record(
                kernel.name(),
                args.accesses(),
                signal.map(Event::sync_token),
                &wait_tokens,
            )?;
        }
        self.launches.push(RecordedLaunch {
            kernel_name: kernel.name().to_owned(),
            group_size,
            group_count,
            args: args.args().to_vec(),
            accesses: args.accesses().to_vec(),
            barrier_epoch: self.hazards.barrier_epoch(),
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
        signal: Option<&Event>,
        wait: &[&Event],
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
        if self.hazard_check == HazardCheck::Enabled && len > 0 {
            let accesses = [
                MemoryAccess::read(src_addr, len as u64, "src"),
                MemoryAccess::write(dst_addr, len as u64, "dst"),
            ];
            let wait_tokens: Vec<u64> = wait.iter().map(|ev| ev.sync_token()).collect();
            self.hazards.check_and_record(
                "copy_d2d_arena",
                &accesses,
                signal.map(Event::sync_token),
                &wait_tokens,
            )?;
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

/// Synthesize the non-hot ESIMD kernels in [`crate::KernelUnit::LoopOps`] used by `LoopKernels`.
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

    #[test]
    fn hazard_detector_catches_raw_waw_war_and_clears_on_barrier() {
        let k_a = Kernel::synthetic_esimd("kernel_write_a");
        let k_b = Kernel::synthetic_esimd("kernel_read_b");
        let k_c = Kernel::synthetic_esimd("kernel_write_c");
        let mut sink = RecordingComputeSink::strict().with_hazard_check(true);
        let mut reg_a = sink.alloc_region("a", 512).unwrap();
        let mut reg_b = sink.alloc_region("b", 512).unwrap();

        // RAW: k_a writes reg_a, k_b reads overlapping subslice of reg_a without barrier.
        let a_full = LaunchArgs::new().buf_mut(reg_a.as_typed_mut::<u16>().unwrap());
        let a_mid = LaunchArgs::new()
            .buf_ref(
                reg_a
                    .as_typed_ref::<u16>()
                    .unwrap()
                    .subslice(128, 64)
                    .unwrap(),
            )
            .buf_mut(reg_b.as_typed_mut::<u16>().unwrap());
        sink.exec_1d(&k_a, 16, 1, &a_full).unwrap();
        let raw_err = sink.exec_1d(&k_b, 16, 1, &a_mid).unwrap_err().to_string();
        assert!(raw_err.contains("RAW"), "expected RAW, got: {raw_err}");
        assert!(raw_err.contains("kernel_write_a"));
        assert!(raw_err.contains("kernel_read_b"));
        assert_eq!(sink.launch_count(), 1);

        // WAW: k_c writes reg_a in the same epoch.
        let c_write = LaunchArgs::new().buf_mut(reg_a.as_typed_mut::<u16>().unwrap());
        let waw_err = sink.exec_1d(&k_c, 16, 1, &c_write).unwrap_err().to_string();
        assert!(waw_err.contains("WAW"), "expected WAW, got: {waw_err}");
        assert_eq!(sink.launch_count(), 1);

        // Barrier advances epoch and clears RAW.
        sink.append_barrier().unwrap();
        assert_eq!(sink.barrier_epoch(), 1);
        sink.exec_1d(&k_b, 16, 1, &a_mid).unwrap();
        assert_eq!(sink.last_launch().unwrap().barrier_epoch, 1);

        // WAR: k_c overwrites reg_a read by k_b in epoch 1 without a barrier.
        let war_err = sink.exec_1d(&k_c, 16, 1, &c_write).unwrap_err().to_string();
        assert!(war_err.contains("WAR"), "expected WAR, got: {war_err}");
        assert!(war_err.contains("kernel_read_b"));
        assert!(war_err.contains("kernel_write_c"));

        // Barrier clears WAR.
        sink.append_barrier().unwrap();
        sink.exec_1d(&k_c, 16, 1, &c_write).unwrap();
        assert_eq!(sink.launch_count(), 3);
    }

    #[test]
    fn hazard_detector_honors_event_sync_and_allows_disjoint_slices() {
        let k_prod = Kernel::synthetic_esimd("producer");
        let k_conc = Kernel::synthetic_esimd("concurrent_writer");
        let k_cons = Kernel::synthetic_esimd("consumer");
        let mut sink = RecordingComputeSink::strict().with_hazard_check(true);
        let mut arena_reg = sink.alloc_region("shared_arena", 1024).unwrap();
        let ev_prod = Event::synthetic();
        let ev_other = Event::synthetic();

        // Disjoint halves of the same region can be written concurrently in epoch 0.
        let (left_addr, left_len, right_addr, right_len) = {
            let mut full = arena_reg.as_typed_mut::<u16>().unwrap();
            let (l, r) = full.split_at_mut(256).unwrap();
            (
                l.device_addr(),
                l.byte_len() as u64,
                r.device_addr(),
                r.byte_len() as u64,
            )
        };
        let args_prod = LaunchArgs::new().with_write(left_addr, left_len, "left");
        let args_conc = LaunchArgs::new().with_write(right_addr, right_len, "right");
        sink.launch_1d(&k_prod, 16, 1, &args_prod, Some(&ev_prod), &[])
            .unwrap();
        sink.launch_1d(&k_conc, 16, 1, &args_conc, None, &[])
            .unwrap();

        // Waiting on an unrelated event does NOT clear RAW against producer.
        let args_cons_left = LaunchArgs::new().with_read(left_addr, left_len, "left");
        let err = sink
            .launch_1d(&k_cons, 16, 1, &args_cons_left, None, &[&ev_other])
            .unwrap_err()
            .to_string();
        assert!(err.contains("RAW"));

        // Waiting on ev_prod clears RAW against producer, while STILL catching RAW against k_conc.
        sink.launch_1d(&k_cons, 16, 1, &args_cons_left, None, &[&ev_prod])
            .unwrap();
        let args_cons_right = LaunchArgs::new().with_read(right_addr, right_len, "right");
        let err2 = sink
            .launch_1d(&k_cons, 16, 1, &args_cons_right, None, &[&ev_prod])
            .unwrap_err()
            .to_string();
        assert!(err2.contains("RAW"));
        assert!(err2.contains("concurrent_writer"));
    }

    #[test]
    fn hazard_detector_checks_intra_launch_waw_inplace_rw_and_empty_null_accesses() {
        let k_split = Kernel::synthetic_esimd("planar_split");
        let k_inplace = Kernel::synthetic_esimd("inplace_add");
        let mut sink = RecordingComputeSink::strict().with_hazard_check(true);
        let base = sink.alloc("buf", 512).unwrap();

        // Overlapping intra-launch writes via PlanarSplit3 fail with WAW.
        let bad_split = crate::PlanarSplit3::new(base, 64, base + 64, 64, 0, 0);
        let bad_args = LaunchArgs::new().pod_struct(&bad_split);
        let waw_err = sink
            .exec_1d(&k_split, 16, 1, &bad_args)
            .unwrap_err()
            .to_string();
        assert!(waw_err.contains("WAW"));
        assert!(waw_err.contains("intra-launch"));

        // Disjoint PlanarSplit3 + null/zero-length accesses succeed.
        let ok_split = crate::PlanarSplit3::new(base, 64, base + 128, 64, 0, 0);
        let ok_args = LaunchArgs::new()
            .pod_struct(&ok_split)
            .with_write(0, 64, "null_ptr")
            .with_write(base, 0, "zero_len");
        sink.exec_1d(&k_split, 16, 1, &ok_args).unwrap();

        // Explicit in-place ReadWrite does not self-conflict, but triggers cross-launch RAW without barrier.
        sink.append_barrier().unwrap();
        let rw_args = LaunchArgs::new().with_rw(base, 128, "acc");
        sink.exec_1d(&k_inplace, 16, 1, &rw_args).unwrap();
        let raw_err = sink
            .exec_1d(&k_inplace, 16, 1, &rw_args)
            .unwrap_err()
            .to_string();
        assert!(raw_err.contains("RAW"));
        sink.append_barrier().unwrap();
        sink.exec_1d(&k_inplace, 16, 1, &rw_args).unwrap();
    }
}
