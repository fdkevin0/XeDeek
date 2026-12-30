//! Native `.zebin` `Module`, `Kernel` (with `.ze_info` schema guard + indirect access),
//! and typed `LaunchArgs` builder.

use std::collections::HashMap;
use std::ffi::{c_void, CStr, CString};
use std::fmt;
use std::ptr;
use std::sync::Arc;

use crate::context::{L0Context, ZeContext};
use crate::error::{ze_check, L0Error, L0Result};
use crate::ffi::{
    ze_group_count_t, ze_kernel_desc_t, ze_kernel_handle_t, ze_module_build_log_handle_t,
    ze_module_desc_t, ze_module_format_t, ze_module_handle_t,
    ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE, ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST,
    ZE_MODULE_FORMAT_IL_SPIRV, ZE_MODULE_FORMAT_NATIVE, ZE_RESULT_SUCCESS,
    ZE_STRUCTURE_TYPE_KERNEL_DESC, ZE_STRUCTURE_TYPE_MODULE_DESC,
};
use crate::hazard::{AccessMode, MemoryAccess, PodAccess};
use crate::memory::typed_buf::{DevBufMut, DevBufRef};
use crate::memory::DeviceBuffer;
use crate::xe_direct::backend::XeModuleImage;
use crate::xe_direct::{LoadedKernel, XeKernelArg};
use crate::zebin::{
    parse_ze_info_from_zebin, ZeArgKind, ZeArgSchema, ZeExecutionEnv, ZeInfo, ZeKernelInfo,
    ZebinBlob,
};

macro_rules! define_dim3 {
    ($(#[$doc:meta])* pub struct $name:ident, $item:literal) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $name {
            #[doc = concat!($item, " along the X dimension.")]
            pub x: u32,
            #[doc = concat!($item, " along the Y dimension.")]
            pub y: u32,
            #[doc = concat!($item, " along the Z dimension.")]
            pub z: u32,
        }

        impl $name {
            #[doc = concat!("Create a 3D ", $item, ".")]
            #[inline]
            pub const fn new(x: u32, y: u32, z: u32) -> Self {
                Self { x, y, z }
            }

            #[doc = concat!("Create a 1D ", $item, " `(x, 1, 1)`.")]
            #[inline]
            pub const fn d1(x: u32) -> Self {
                Self { x, y: 1, z: 1 }
            }
        }
    };
}

define_dim3!(
    /// Work-group dimensions `(x, y, z)` passed to `zeKernelSetGroupSize`.
    pub struct GroupSize,
    "Work-items"
);

define_dim3!(
    /// Dispatch grid dimensions `(x, y, z)` passed to `zeCommandListAppendLaunchKernel`.
    pub struct GroupCount,
    "Work-groups"
);

impl GroupCount {
    #[inline]
    pub(crate) const fn to_raw(self) -> ze_group_count_t {
        ze_group_count_t {
            group_count_x: self.x,
            group_count_y: self.y,
            group_count_z: self.z,
        }
    }
}

/// Type-erased kernel argument payload stored inline for `zeKernelSetArgumentValue`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelArg {
    /// 64-bit USM device pointer (`void*`, 8 bytes; `0` for `nullptr`).
    DevicePtr(u64),
    /// Shared local memory (SLM) dynamic argument (`pArgValue == nullptr`, `argSize == bytes`).
    LocalMem(usize),
    /// Arbitrary POD scalar or by-value struct bytes.
    Scalar(Vec<u8>),
}

impl KernelArg {
    /// Return the 64-bit USM device address if this argument is [`Self::DevicePtr`].
    #[inline]
    pub(crate) const fn as_device_ptr(&self) -> Option<u64> {
        match *self {
            Self::DevicePtr(addr) => Some(addr),
            _ => None,
        }
    }

    /// Return the dynamic SLM size in bytes if this argument is [`Self::LocalMem`].
    #[inline]
    pub(crate) const fn as_local_mem(&self) -> Option<usize> {
        match *self {
            Self::LocalMem(bytes) => Some(bytes),
            _ => None,
        }
    }

    /// Return the raw by-value bytes if this argument is [`Self::Scalar`].
    #[inline]
    pub fn as_scalar_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Scalar(bytes) => Some(bytes.as_slice()),
            _ => None,
        }
    }

    /// Decode a native-endian 32-bit signed integer if this is a 4-byte [`Self::Scalar`].
    #[inline]
    pub(crate) fn as_i32(&self) -> Option<i32> {
        let bytes: [u8; 4] = self.as_scalar_bytes()?.try_into().ok()?;
        Some(i32::from_ne_bytes(bytes))
    }

    /// Decode a native-endian 64-bit unsigned integer if this is an 8-byte [`Self::Scalar`].
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        let bytes: [u8; 8] = self.as_scalar_bytes()?.try_into().ok()?;
        Some(u64::from_ne_bytes(bytes))
    }

    /// Decode a native-endian 32-bit IEEE float if this is a 4-byte [`Self::Scalar`].
    #[inline]
    pub(crate) fn as_f32(&self) -> Option<f32> {
        let bytes: [u8; 4] = self.as_scalar_bytes()?.try_into().ok()?;
        Some(f32::from_ne_bytes(bytes))
    }

    /// Decode a boolean scalar if this is a 1-byte [`Self::Scalar`] containing `0` or `1`.
    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self.as_scalar_bytes()? {
            [0] => Some(false),
            [1] => Some(true),
            _ => None,
        }
    }
}

/// Ordered argument list for a Level Zero kernel dispatch.
///
/// Arguments are bound by 0-based `arg_index` matching `.ze_info` `payload_arguments`.
///
/// ```
/// use xedeek_gpu::{LaunchArgs, SyntheticDeviceRegion};
///
/// let input = SyntheticDeviceRegion::new(0x1000_0000, 64).unwrap();
/// let mut output = SyntheticDeviceRegion::new(0x2000_0000, 64).unwrap();
/// let args = LaunchArgs::new()
///     .buf_ref(input.as_typed_ref::<u16>().unwrap())
///     .buf_mut(output.as_typed_mut::<u16>().unwrap())
///     .scalar_f32(1e-6);
/// assert_eq!(args.len(), 3);
/// ```
#[derive(Debug, Default, Clone)]
pub struct LaunchArgs {
    args: Vec<KernelArg>,
    accesses: Vec<MemoryAccess>,
    has_synthetic: bool,
    pod_ptr_fields: [Option<(usize, PodPtrFields)>; 2],
}

type PodPtrFields = &'static [(&'static str, usize)];

macro_rules! impl_scalar_arg {
    ($($(#[$doc:meta])* $fn_name:ident ($ty:ty)),* $(,)?) => {
        $(
            $(#[$doc])*
            #[inline]
            pub fn $fn_name(mut self, v: $ty) -> Self {
                self.args.push(KernelArg::Scalar(v.to_ne_bytes().to_vec()));
                self
            }
        )*
    };
}

impl LaunchArgs {
    /// Create an empty argument list.
    #[inline]
    pub fn new() -> Self {
        Self {
            args: Vec::new(),
            accesses: Vec::new(),
            has_synthetic: false,
            pod_ptr_fields: [None, None],
        }
    }

    /// Declared VRAM read/write intervals touched by this launch (for offline hazard verification).
    #[inline]
    pub fn accesses(&self) -> &[MemoryAccess] {
        &self.accesses
    }

    /// Record an explicit VRAM memory access interval without pushing a new kernel argument.
    #[inline]
    pub fn with_access(mut self, access: MemoryAccess) -> Self {
        if access.is_active() {
            self.accesses.push(access);
        }
        self
    }

    /// Record an explicit read-only VRAM interval `[addr, addr + byte_len)`.
    #[inline]
    pub fn with_read(self, addr: u64, byte_len: u64, label: &'static str) -> Self {
        self.with_access(MemoryAccess::read(addr, byte_len, label))
    }

    /// Record an explicit write-only VRAM interval `[addr, addr + byte_len)`.
    #[inline]
    pub fn with_write(self, addr: u64, byte_len: u64, label: &'static str) -> Self {
        self.with_access(MemoryAccess::write(addr, byte_len, label))
    }

    /// Record an explicit in-place read-modify-write VRAM interval `[addr, addr + byte_len)`.
    #[inline]
    pub fn with_rw(self, addr: u64, byte_len: u64, label: &'static str) -> Self {
        self.with_access(MemoryAccess::read_write(addr, byte_len, label))
    }

    /// Returns `true` if any typed argument in this list came from a synthetic offline buffer.
    #[inline]
    pub const fn has_synthetic(&self) -> bool {
        self.has_synthetic
    }

    /// Append a `DeviceBuffer` base pointer argument.
    #[inline]
    pub fn device_buffer(self, buf: &DeviceBuffer) -> Self {
        self.device_addr(buf.device_addr())
    }

    /// Append a raw device USM address (e.g., an offset slice inside a `DeviceBuffer`).
    #[inline]
    pub(crate) fn device_addr(mut self, addr: u64) -> Self {
        self.args.push(KernelArg::DevicePtr(addr));
        self
    }

    /// Record whether an internal typed-op dispatch includes any synthetic offline buffer.
    #[inline]
    pub(crate) fn with_synthetic(mut self, synthetic: bool) -> Self {
        self.has_synthetic |= synthetic;
        self
    }

    /// Append a typed read-only device buffer view (`DevBufRef`).
    #[inline]
    pub fn buf_ref<T>(mut self, buf: DevBufRef<'_, T>) -> Self {
        self.has_synthetic |= buf.is_synthetic();
        self = self.with_read(buf.device_addr(), buf.byte_len() as u64, "buf_ref");
        self.device_addr(buf.device_addr())
    }

    /// Append a typed exclusive mutable device buffer view (`DevBufMut`).
    #[inline]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "takes non-Copy DevBufMut by value to statically enforce exclusive write access"
    )]
    pub fn buf_mut<T>(mut self, buf: DevBufMut<'_, T>) -> Self {
        self.has_synthetic |= buf.is_synthetic();
        self = self.with_write(buf.device_addr(), buf.byte_len() as u64, "buf_mut");
        self.device_addr(buf.device_addr())
    }

    /// Append an optional typed read-only device buffer view (`None` -> `nullptr`).
    #[inline]
    pub fn opt_buf_ref<T>(mut self, buf: Option<DevBufRef<'_, T>>) -> Self {
        if let Some(b) = buf {
            self.has_synthetic |= b.is_synthetic();
            self = self.with_read(b.device_addr(), b.byte_len() as u64, "opt_buf_ref");
        }
        self.device_addr(buf.map_or(0, |b| b.device_addr()))
    }

    /// Append an optional typed mutable device buffer view (`None` -> `nullptr`).
    #[inline]
    pub fn opt_buf_mut<T>(mut self, buf: Option<DevBufMut<'_, T>>) -> Self {
        let addr = match buf {
            Some(b) => {
                self.has_synthetic |= b.is_synthetic();
                let a = b.device_addr();
                self = self.with_write(a, b.byte_len() as u64, "opt_buf_mut");
                a
            }
            None => 0,
        };
        self.device_addr(addr)
    }

    /// Append a raw device address together with an explicit VRAM access declaration.
    #[inline]
    pub(crate) fn ptr_access(
        self,
        addr: u64,
        byte_len: u64,
        mode: AccessMode,
        label: &'static str,
    ) -> Self {
        self.with_access(MemoryAccess {
            addr,
            byte_len,
            mode,
            label,
        })
        .device_addr(addr)
    }

    /// Append a null device pointer (`nullptr`, `0u64`) for optional pointer arguments.
    #[inline]
    pub fn null_ptr(self) -> Self {
        self.device_addr(0)
    }

    /// Append an arbitrary POD scalar or by-value struct byte slice (e.g., `PlanarSplit3`).
    #[inline]
    pub fn pod_bytes(mut self, bytes: &[u8]) -> Self {
        self.args.push(KernelArg::Scalar(bytes.to_vec()));
        self
    }

    pub(crate) fn pod_struct_raw<P: crate::pack::pod_abi::PodAbi>(mut self, params: &P) -> Self {
        let mut bytes = Vec::new();
        params.write_le_bytes(&mut bytes);
        if let Some(s) = (!P::PTR_FIELDS.is_empty())
            .then(|| self.pod_ptr_fields.iter_mut().find(|s| s.is_none()))
            .flatten()
        {
            *s = Some((self.args.len(), P::PTR_FIELDS));
        }
        self.args.push(KernelArg::Scalar(bytes));
        self
    }

    pub(crate) fn pod_struct<P: crate::pack::pod_abi::PodAbi + PodAccess>(
        mut self,
        params: &P,
    ) -> Self {
        params.push_accesses(&mut self.accesses);
        self.pod_struct_raw(params)
    }
    pub(crate) fn pod_ptr_fields(&self) -> [Option<(usize, PodPtrFields)>; 2] {
        self.pod_ptr_fields
    }

    /// Append a dynamic shared local memory (SLM) buffer size in bytes.
    #[inline]
    pub fn local_mem(mut self, bytes: usize) -> Self {
        self.args.push(KernelArg::LocalMem(bytes));
        self
    }

    impl_scalar_arg!(
        /// Append a 32-bit signed integer scalar argument.
        scalar_i32(i32),
        /// Append a 64-bit unsigned integer (`size_t`) scalar argument.
        scalar_u64(u64),
        /// Append a 32-bit IEEE float scalar argument.
        scalar_f32(f32),
    );

    /// Append a boolean scalar argument (1 byte).
    #[inline]
    pub fn scalar_bool(mut self, v: bool) -> Self {
        self.args.push(KernelArg::Scalar(vec![u8::from(v)]));
        self
    }

    /// Number of bound kernel arguments.
    #[inline]
    pub fn len(&self) -> usize {
        self.args.len()
    }

    /// Returns `true` if no arguments have been added.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.args.is_empty()
    }

    /// Borrow the ordered slice of bound [`KernelArg`] values.
    #[inline]
    pub fn args(&self) -> &[KernelArg] {
        &self.args
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[KernelArg] {
        self.args()
    }

    /// Borrow these arguments as direct `xe.ko` payload arguments.
    pub(crate) fn to_xe_args(&self) -> L0Result<Vec<XeKernelArg<'_>>> {
        self.args
            .iter()
            .map(|arg| match arg {
                KernelArg::DevicePtr(addr) => Ok(XeKernelArg::DevicePtr(*addr)),
                KernelArg::Scalar(bytes) => Ok(XeKernelArg::ByValue(bytes)),
                // No shipped kernel declares a dynamic SLM argument (all use static `slm_size`).
                KernelArg::LocalMem(_) => Err(L0Error::InvalidArgument(
                    "dynamic local_mem kernel arguments are unsupported under xe_direct".into(),
                )),
            })
            .collect()
    }
}

/// Builds a [`LaunchArgs`] list from typed kernel ABI arguments in exact Clang capture order.
///
/// Crate-internal so raw `ptr:`/`opt:` tags cannot escape `xedeek-gpu`.
macro_rules! launch_args {
    (@push $args:ident $(,)?) => {};
    (@push $args:ident, i32: $v:expr $(, $($rest:tt)*)?) => { $args = $args.scalar_i32($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, u64: $v:expr $(, $($rest:tt)*)?) => { $args = $args.scalar_u64($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, f32: $v:expr $(, $($rest:tt)*)?) => { $args = $args.scalar_f32($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, bool: $v:expr $(, $($rest:tt)*)?) => { $args = $args.scalar_bool($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, ptr: $v:expr $(, $($rest:tt)*)?) => { $args = $args.device_addr($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, r_ptr: ($v:expr, $len:expr) $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v, $len, $crate::AccessMode::Read, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, r_ptr: $v:expr $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v, 1, $crate::AccessMode::Read, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, w_ptr: ($v:expr, $len:expr) $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v, $len, $crate::AccessMode::Write, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, w_ptr: $v:expr $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v, 1, $crate::AccessMode::Write, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, rw_ptr: ($v:expr, $len:expr) $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v, $len, $crate::AccessMode::ReadWrite, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, rw_ptr: $v:expr $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v, 1, $crate::AccessMode::ReadWrite, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, r_opt: ($v:expr, $len:expr) $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v.unwrap_or(0), $len, $crate::AccessMode::Read, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, r_opt: $v:expr $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v.unwrap_or(0), 1, $crate::AccessMode::Read, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, w_opt: ($v:expr, $len:expr) $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v.unwrap_or(0), $len, $crate::AccessMode::Write, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, w_opt: $v:expr $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v.unwrap_or(0), 1, $crate::AccessMode::Write, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, rw_opt: ($v:expr, $len:expr) $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v.unwrap_or(0), $len, $crate::AccessMode::ReadWrite, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, rw_opt: $v:expr $(, $($rest:tt)*)?) => { $args = $args.ptr_access($v.unwrap_or(0), 1, $crate::AccessMode::ReadWrite, stringify!($v)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, acc_r: ($v:expr, $len:expr, $lbl:expr) $(, $($rest:tt)*)?) => { $args = $args.with_read($v, $len, $lbl); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, acc_w: ($v:expr, $len:expr, $lbl:expr) $(, $($rest:tt)*)?) => { $args = $args.with_write($v, $len, $lbl); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, acc_rw: ($v:expr, $len:expr, $lbl:expr) $(, $($rest:tt)*)?) => { $args = $args.with_rw($v, $len, $lbl); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, buf_ref: $v:expr $(, $($rest:tt)*)?) => { $args = $args.buf_ref($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, buf_mut: $v:expr $(, $($rest:tt)*)?) => { $args = $args.buf_mut($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, opt_buf_ref: $v:expr $(, $($rest:tt)*)?) => { $args = $args.opt_buf_ref($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, opt_buf_mut: $v:expr $(, $($rest:tt)*)?) => { $args = $args.opt_buf_mut($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, opt: $v:expr $(, $($rest:tt)*)?) => { $args = $args.device_addr($v.unwrap_or(0)); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, pod: $v:expr $(, $($rest:tt)*)?) => { $args = $args.pod_bytes($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, pod_struct: $v:expr $(, $($rest:tt)*)?) => { $args = $args.pod_struct($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, pod_struct_raw: $v:expr $(, $($rest:tt)*)?) => { $args = $args.pod_struct_raw($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, slm: $v:expr $(, $($rest:tt)*)?) => { $args = $args.local_mem($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, synthetic: $v:expr $(, $($rest:tt)*)?) => { $args = $args.with_synthetic($v); $crate::launch_args!(@push $args $(, $($rest)*)?); };
    (@push $args:ident, if $cond:expr => { $($inner:tt)* } $(, $($rest:tt)*)?) => {
        if $cond { $crate::launch_args!(@push $args, $($inner)*); }
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    (@push $args:ident, if let Some($p:ident) = $opt:expr => { $($inner:tt)* } else { $($els:tt)* } $(, $($rest:tt)*)?) => {
        if let Some($p) = $opt { $crate::launch_args!(@push $args, $($inner)*); } else { $crate::launch_args!(@push $args, $($els)*); }
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    ($($tt:tt)*) => {{
        #[allow(unused_mut, reason = "empty launch_args![] does not mutate __args")]
        let mut __args = $crate::LaunchArgs::new();
        $crate::launch_args!(@push __args, $($tt)*);
        __args
    }};
}
pub(crate) use launch_args;

enum ModuleImpl {
    Ze(ze_module_handle_t),
    /// Shared resident ISA image inside the context's instruction window (one image may back
    /// several per-blob `Module` views loaded in bulk).
    Xe(Arc<XeModuleImage>),
}

struct ModuleInner {
    ctx: L0Context,
    imp: ModuleImpl,
    ze_info: ZeInfo,
    kernels_by_name: HashMap<String, ZeKernelInfo>,
}

// SAFETY: Level Zero module handles are opaque driver objects safe to send across threads.
unsafe impl Send for ModuleInner {}
// SAFETY: Level Zero module handles are immutable once created and safe to share across threads.
unsafe impl Sync for ModuleInner {}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        if let (ModuleImpl::Ze(handle), Ok(ze)) = (&self.imp, self.ctx.ze()) {
            // SAFETY: Every `Kernel` holds an `Arc<ModuleInner>`, so the module is
            // destroyed strictly after all kernels created from it.
            unsafe {
                let _ = (ze.lib.ze_module_destroy)(*handle);
            }
        }
    }
}

/// RAII handle for a native `.zebin` module (Level Zero `ZE_MODULE_FORMAT_NATIVE`, or a
/// resident ISA image in the shared instruction window under `XeDirect`).
#[derive(Clone)]
pub struct Module {
    inner: Arc<ModuleInner>,
}

impl fmt::Debug for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Module")
            .field("kernel_count", &self.inner.kernels_by_name.len())
            .finish_non_exhaustive()
    }
}

const SPIRV_ESIMD_BUILD_FLAGS: &CStr = c"-vc-codegen -ze-intel-greater-than-4GB-buffer-required";
const SPIRV_SYCL_BUILD_FLAGS: &CStr = c"-ze-intel-greater-than-4GB-buffer-required";

struct RawModuleGuard<'a> {
    ctx: &'a L0Context,
    handle: ze_module_handle_t,
}

impl RawModuleGuard<'_> {
    fn disarm(mut self) -> ze_module_handle_t {
        let h = self.handle;
        self.handle = ptr::null_mut();
        h
    }
}

impl Drop for RawModuleGuard<'_> {
    fn drop(&mut self) {
        if let (false, Ok(ze)) = (self.handle.is_null(), self.ctx.ze()) {
            // SAFETY: `self.handle` is owned by this guard and was not transferred to `ModuleInner`.
            unsafe {
                let _ = (ze.lib.ze_module_destroy)(self.handle);
            }
        }
    }
}

impl Module {
    /// Load a precompiled native `EM_INTELGT` `.zebin` ELF binary with zero JIT
    /// and parse its `.ze_info` argument schema.
    pub fn from_native_zebin(ctx: &L0Context, zebin_bytes: &[u8]) -> L0Result<Self> {
        let ze_info = parse_ze_info_from_zebin(zebin_bytes)?;
        Self::from_native_zebin_with_info(ctx, zebin_bytes, ze_info)
    }

    /// Load a precompiled [`ZebinBlob`] using its already-parsed `.ze_info` metadata.
    pub(crate) fn from_zebin_blob(ctx: &L0Context, blob: &ZebinBlob) -> L0Result<Self> {
        Self::from_native_zebin_with_info(ctx, &blob.bytes, blob.ze_info.clone())
    }

    /// Load several [`ZebinBlob`]s, returning one `Module` per blob.
    ///
    /// Under `XeDirect` all blobs are parsed in parallel and share one resident VRAM BO inside the
    /// instruction window; Level Zero creates one native module per blob.
    pub(crate) fn from_zebin_blobs(ctx: &L0Context, blobs: &[&ZebinBlob]) -> L0Result<Vec<Self>> {
        let Some(xe) = ctx.xe() else {
            return blobs
                .iter()
                .map(|b| Self::from_zebin_blob(ctx, b))
                .collect();
        };
        let bytes: Vec<&[u8]> = blobs.iter().map(|b| b.bytes.as_slice()).collect();
        let image = xe.load_module_image(&bytes)?;
        Ok(blobs
            .iter()
            .map(|b| Self::from_impl(ctx, ModuleImpl::Xe(Arc::clone(&image)), b.ze_info.clone()))
            .collect())
    }

    /// JIT-compile a SPIR-V IL module via `ZE_MODULE_FORMAT_IL_SPIRV`, extract its driver-compiled
    /// native `.zebin` binary via `zeModuleGetNativeBinary`, and strictly validate `.ze_info`.
    ///
    /// Returns both the live [`Module`] (avoiding a redundant native reload on cache miss) and the
    /// extracted [`ZebinBlob`] ready for derived disk caching. Level Zero only: `XeDirect` has no
    /// SPIR-V compiler and returns an error.
    pub(crate) fn from_spirv(
        ctx: &L0Context,
        spirv_bytes: &[u8],
        is_esimd: bool,
    ) -> L0Result<(Self, ZebinBlob)> {
        if ctx.xe().is_some() {
            return Err(L0Error::InvalidArgument(
                "SPIR-V JIT requires the Level Zero backend; xe_direct loads only AOT .zebin \
                 (set XEDEEK_GPU_BACKEND=level_zero)"
                    .into(),
            ));
        }
        if spirv_bytes.is_empty() {
            return Err(L0Error::InvalidArgument(
                "SPIR-V module bytes must not be empty".into(),
            ));
        }
        // Only ESIMD modules (VectorComputeINTEL capability) take `-vc-codegen`; passing it to
        // regular SYCL modules breaks codegen into an invalid stub.
        let build_flags = if is_esimd {
            SPIRV_ESIMD_BUILD_FLAGS
        } else {
            SPIRV_SYCL_BUILD_FLAGS
        };
        let guard = RawModuleGuard {
            ctx,
            handle: create_raw_module(
                ctx,
                ZE_MODULE_FORMAT_IL_SPIRV,
                spirv_bytes,
                Some(build_flags),
            )?,
        };
        let native_bytes = get_native_binary(ctx, guard.handle)?;
        let ze_info = parse_ze_info_from_zebin(&native_bytes)?;
        if ze_info.kernels.is_empty() {
            return Err(L0Error::Zebin(
                "SPIR-V JIT produced native .zebin with zero kernels in .ze_info".into(),
            ));
        }
        for kinfo in &ze_info.kernels {
            let _ = kinfo.arg_schemas()?;
        }
        let module = Self::from_impl(ctx, ModuleImpl::Ze(guard.disarm()), ze_info.clone());
        let blob = ZebinBlob {
            bytes: native_bytes,
            ze_info,
        };
        Ok((module, blob))
    }

    fn from_native_zebin_with_info(
        ctx: &L0Context,
        zebin_bytes: &[u8],
        ze_info: ZeInfo,
    ) -> L0Result<Self> {
        if zebin_bytes.is_empty() {
            return Err(L0Error::InvalidArgument(
                "zebin module bytes must not be empty".into(),
            ));
        }
        let imp = match ctx.xe() {
            Some(xe) => ModuleImpl::Xe(xe.load_module_image(&[zebin_bytes])?),
            None => ModuleImpl::Ze(create_raw_module(
                ctx,
                ZE_MODULE_FORMAT_NATIVE,
                zebin_bytes,
                None,
            )?),
        };
        Ok(Self::from_impl(ctx, imp, ze_info))
    }

    fn from_impl(ctx: &L0Context, imp: ModuleImpl, ze_info: ZeInfo) -> Self {
        let kernels_by_name = ze_info
            .kernels
            .iter()
            .map(|k| (k.name.clone(), k.clone()))
            .collect();
        Self {
            inner: Arc::new(ModuleInner {
                ctx: ctx.clone(),
                imp,
                ze_info,
                kernels_by_name,
            }),
        }
    }

    /// Parsed `.ze_info` metadata for all kernels in this module.
    #[inline]
    pub fn ze_info(&self) -> &ZeInfo {
        &self.inner.ze_info
    }

    /// Resolve a kernel entry point by its exact symbol name inside this module,
    /// enable `DEVICE | HOST` indirect USM pointer access, and attach its `.ze_info` schema.
    pub fn kernel(&self, name: &str) -> L0Result<Kernel> {
        let kinfo = self.inner.kernels_by_name.get(name).ok_or_else(|| {
            L0Error::Zebin(format!("kernel `{name}` not found in module .ze_info"))
        })?;
        let arg_schemas = kinfo.arg_schemas()?;
        let imp = match &self.inner.imp {
            ModuleImpl::Xe(image) => KernelImpl::Xe {
                loaded: Arc::clone(image.kernel(name).ok_or_else(|| {
                    L0Error::Zebin(format!("kernel `{name}` missing from resident ISA image"))
                })?),
                _image: Arc::clone(image),
            },
            ModuleImpl::Ze(handle) => KernelImpl::Ze {
                handle: ze_create_kernel(&self.inner.ctx, *handle, name)?,
                module: Arc::clone(&self.inner),
            },
        };
        Ok(Kernel {
            imp,
            name: name.to_owned(),
            execution_env: kinfo.execution_env.clone(),
            arg_schemas,
            has_arg_schema: true,
        })
    }
}

/// Create a kernel in `module`, enabling `DEVICE | HOST` indirect USM pointer access.
fn ze_create_kernel(
    ctx: &L0Context,
    module: ze_module_handle_t,
    name: &str,
) -> L0Result<ze_kernel_handle_t> {
    let ze = ctx.ze()?;
    let c_name = CString::new(name).map_err(|_| {
        L0Error::InvalidArgument(format!("kernel name `{name}` contains interior NUL"))
    })?;
    let desc = ze_kernel_desc_t {
        stype: ZE_STRUCTURE_TYPE_KERNEL_DESC,
        p_next: ptr::null(),
        flags: 0,
        p_kernel_name: c_name.as_ptr(),
    };
    let mut handle: ze_kernel_handle_t = ptr::null_mut();
    // SAFETY: `module` is a live module handle and `desc.p_kernel_name` is a valid NUL-terminated string.
    let rc = unsafe { (ze.lib.ze_kernel_create)(module, &raw const desc, &raw mut handle) };
    ze_check("zeKernelCreate", rc)?;

    // Enable indirect access to sub-allocated DeviceArena pointers and host-pinned
    // pointer tables (e.g. GdnReplayLayerPtrs) before any launch.
    // SAFETY: `handle` is a live kernel handle returned by `zeKernelCreate`.
    let indirect_rc = unsafe {
        (ze.lib.ze_kernel_set_indirect_access)(
            handle,
            ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST,
        )
    };
    if let Err(err) = ze_check("zeKernelSetIndirectAccess", indirect_rc) {
        // SAFETY: `handle` is live and not yet wrapped in `Kernel`, so destroy it on error.
        unsafe {
            let _ = (ze.lib.ze_kernel_destroy)(handle);
        }
        return Err(err);
    }
    Ok(handle)
}

fn create_raw_module(
    ctx: &L0Context,
    format: ze_module_format_t,
    input_bytes: &[u8],
    build_flags: Option<&CStr>,
) -> L0Result<ze_module_handle_t> {
    let desc = ze_module_desc_t {
        stype: ZE_STRUCTURE_TYPE_MODULE_DESC,
        p_next: ptr::null(),
        format,
        input_size: input_bytes.len(),
        p_input_module: input_bytes.as_ptr(),
        p_build_flags: build_flags.map_or(ptr::null(), CStr::as_ptr),
        p_constants: ptr::null(),
    };
    let ze = ctx.ze()?;
    let (mut handle, mut build_log): (ze_module_handle_t, ze_module_build_log_handle_t) =
        (ptr::null_mut(), ptr::null_mut());
    // SAFETY: `ze.context` and `ze.device` are live handles; `desc.p_input_module`
    // points to `input_bytes` and `desc.p_build_flags` is either null or a valid NUL-terminated CStr.
    let rc = unsafe {
        (ze.lib.ze_module_create)(
            ze.context,
            ze.device,
            &raw const desc,
            &raw mut handle,
            &raw mut build_log,
        )
    };
    if rc != ZE_RESULT_SUCCESS {
        return Err(L0Error::ModuleBuild {
            code: rc,
            log: read_and_destroy_build_log(ze, build_log),
        });
    }
    if !build_log.is_null() {
        // SAFETY: `build_log` was returned by `zeModuleCreate` and is non-null.
        unsafe {
            let _ = (ze.lib.ze_module_build_log_destroy)(build_log);
        }
    }
    Ok(handle)
}

fn get_native_binary(ctx: &L0Context, handle: ze_module_handle_t) -> L0Result<Vec<u8>> {
    let ze = ctx.ze()?;
    let mut size: usize = 0;
    // SAFETY: `handle` is a live module handle; querying native binary byte length with null buffer.
    let rc =
        unsafe { (ze.lib.ze_module_get_native_binary)(handle, &raw mut size, ptr::null_mut()) };
    ze_check("zeModuleGetNativeBinary(size)", rc)?;
    if size == 0 {
        return Err(L0Error::Zebin(
            "zeModuleGetNativeBinary returned 0-byte native binary".into(),
        ));
    }
    let mut buf = vec![0u8; size];
    // SAFETY: `handle` is live and `buf` has capacity for `size` bytes.
    let rc2 =
        unsafe { (ze.lib.ze_module_get_native_binary)(handle, &raw mut size, buf.as_mut_ptr()) };
    ze_check("zeModuleGetNativeBinary(data)", rc2)?;
    buf.truncate(size);
    Ok(buf)
}

fn read_and_destroy_build_log(ze: &ZeContext, build_log: ze_module_build_log_handle_t) -> String {
    if build_log.is_null() {
        return String::new();
    }
    let mut size: usize = 0;
    // SAFETY: `build_log` is non-null; querying log byte length with null output buffer.
    let rc = unsafe {
        (ze.lib.ze_module_build_log_get_string)(build_log, &raw mut size, ptr::null_mut())
    };
    let text = if rc == ZE_RESULT_SUCCESS && size > 0 {
        let mut buf = vec![0u8; size];
        // SAFETY: `build_log` is valid and `buf` has capacity for `size` bytes.
        let rc2 = unsafe {
            (ze.lib.ze_module_build_log_get_string)(
                build_log,
                &raw mut size,
                buf.as_mut_ptr().cast(),
            )
        };
        if rc2 == ZE_RESULT_SUCCESS {
            CStr::from_bytes_until_nul(&buf).map_or_else(
                |_| String::from_utf8_lossy(&buf).into_owned(),
                |s| s.to_string_lossy().into_owned(),
            )
        } else {
            String::new()
        }
    } else {
        String::new()
    };
    // SAFETY: `build_log` is non-null and owned by this helper; destroy once after reading.
    unsafe {
        let _ = (ze.lib.ze_module_build_log_destroy)(build_log);
    }
    text
}

enum KernelImpl {
    /// Offline synthetic kernel (no GPU backing).
    Synthetic,
    Ze {
        module: Arc<ModuleInner>,
        handle: ze_kernel_handle_t,
    },
    Xe {
        _image: Arc<XeModuleImage>,
        loaded: Arc<LoadedKernel>,
    },
}

/// Backend launch target of a validated [`Kernel`].
pub(crate) enum LaunchTarget<'a> {
    /// Configured Level Zero kernel handle.
    Ze(ze_kernel_handle_t),
    /// Resident ISA + `.ze_info` dispatch metadata under `XeDirect`.
    Xe(&'a Arc<LoadedKernel>),
}

/// RAII handle for a compiled kernel (Level Zero `ze_kernel_handle_t` or a resident `xe.ko`
/// ISA entry), or an offline synthetic kernel created for CPU-only mock dispatch verification.
pub struct Kernel {
    imp: KernelImpl,
    name: String,
    execution_env: ZeExecutionEnv,
    arg_schemas: Vec<ZeArgSchema>,
    has_arg_schema: bool,
}

// SAFETY: Level Zero kernel handles are opaque driver objects safe to send across threads.
// `Kernel` is intentionally `!Sync` because `zeKernelSetGroupSize` / `zeKernelSetArgumentValue`
// mutate driver-side kernel state and must not run concurrently from multiple threads.
unsafe impl Send for Kernel {}

impl fmt::Debug for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Kernel")
            .field("name", &self.name)
            .field("synthetic", &self.is_synthetic())
            .field("execution_env", &self.execution_env)
            .field("arg_count", &self.arg_schemas.len())
            .field("has_arg_schema", &self.has_arg_schema)
            .finish_non_exhaustive()
    }
}

impl Kernel {
    /// Construct an offline synthetic kernel without an explicit `.ze_info` argument schema.
    ///
    /// Synthetic kernels can be dispatched into [`crate::RecordingComputeSink`] for offline
    /// testing and are rejected with [`L0Error::InvalidArgument`] if passed to a live
    /// [`crate::ImmediateList`].
    pub(crate) fn synthetic_untyped(
        name: impl Into<String>,
        execution_env: ZeExecutionEnv,
    ) -> Self {
        Self {
            imp: KernelImpl::Synthetic,
            name: name.into(),
            execution_env,
            arg_schemas: Vec::new(),
            has_arg_schema: false,
        }
    }

    /// Construct an offline synthetic ESIMD (`simd_size == 1`) kernel without an argument schema.
    pub fn synthetic_esimd(name: impl Into<String>) -> Self {
        Self::synthetic_untyped(
            name,
            ZeExecutionEnv {
                simd_size: 1,
                ..ZeExecutionEnv::default()
            },
        )
    }

    /// Construct an offline synthetic kernel carrying an explicit `.ze_info` argument schema.
    ///
    /// Verifies that `arg_schemas` uses contiguous `0..N` `arg_index` values.
    pub fn synthetic_with_schema(
        name: impl Into<String>,
        execution_env: ZeExecutionEnv,
        arg_schemas: Vec<ZeArgSchema>,
    ) -> L0Result<Self> {
        let name = name.into();
        for (expected, schema) in arg_schemas.iter().enumerate() {
            let expected_idx = u32::try_from(expected)
                .map_err(|_| L0Error::InvalidArgument("too many kernel arg schemas".into()))?;
            if schema.arg_index != expected_idx {
                return Err(L0Error::InvalidArgument(format!(
                    "synthetic kernel `{name}` has non-contiguous arg_index {} (expected {expected_idx})",
                    schema.arg_index
                )));
            }
        }
        Ok(Self {
            imp: KernelImpl::Synthetic,
            name,
            execution_env,
            arg_schemas,
            has_arg_schema: true,
        })
    }

    /// Construct an offline synthetic kernel directly from parsed `.ze_info` [`ZeKernelInfo`].
    pub(crate) fn from_ze_kernel_info(info: &ZeKernelInfo) -> L0Result<Self> {
        let arg_schemas = info.arg_schemas()?;
        Ok(Self {
            imp: KernelImpl::Synthetic,
            name: info.name.clone(),
            execution_env: info.execution_env.clone(),
            arg_schemas,
            has_arg_schema: true,
        })
    }

    /// Returns `true` if this kernel is an offline synthetic handle (not backed by a live GPU driver).
    #[inline]
    pub const fn is_synthetic(&self) -> bool {
        matches!(self.imp, KernelImpl::Synthetic)
    }

    /// Returns `true` if this kernel carries an explicit `.ze_info` argument schema to enforce.
    #[inline]
    pub const fn has_arg_schema(&self) -> bool {
        self.has_arg_schema
    }

    /// Kernel symbol name inside the `.zebin` module.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Execution environment metadata (`grf_count`, `simd_size`, `slm_size`, `barrier_count`).
    #[inline]
    pub fn execution_env(&self) -> &ZeExecutionEnv {
        &self.execution_env
    }

    /// Explicit 0-based `.ze_info` argument schema enforced during kernel configuration.
    #[inline]
    pub(crate) fn arg_schemas(&self) -> &[ZeArgSchema] {
        &self.arg_schemas
    }

    /// Validate `group_size` and `args` against `.ze_info`, then bind them (Level Zero) or return
    /// the resident ISA entry (`XeDirect`).
    pub(crate) fn prepare_launch(
        &self,
        group_size: GroupSize,
        args: &LaunchArgs,
    ) -> L0Result<LaunchTarget<'_>> {
        if group_size.x == 0 || group_size.y == 0 || group_size.z == 0 {
            return Err(L0Error::InvalidArgument(format!(
                "group size dimensions must be > 0, got {group_size:?}"
            )));
        }
        let raw_args = args.as_slice();
        let (module, handle) = match &self.imp {
            KernelImpl::Synthetic => {
                return Err(L0Error::InvalidArgument(format!(
                    "cannot launch synthetic kernel `{}` on a live GPU command list",
                    self.name
                )));
            }
            KernelImpl::Xe { loaded, .. } => {
                validate_launch_args(&self.name, &self.arg_schemas, raw_args)?;
                return Ok(LaunchTarget::Xe(loaded));
            }
            KernelImpl::Ze { module, handle } => (module, *handle),
        };
        validate_launch_args(&self.name, &self.arg_schemas, raw_args)?;
        let lib = &module.ctx.ze()?.lib;
        // SAFETY: `handle` is a live kernel handle and `group_size` dimensions are non-zero.
        let rc = unsafe {
            (lib.ze_kernel_set_group_size)(handle, group_size.x, group_size.y, group_size.z)
        };
        ze_check("zeKernelSetGroupSize", rc)?;

        for (idx, arg) in raw_args.iter().enumerate() {
            let arg_index = u32::try_from(idx)
                .map_err(|_| L0Error::InvalidArgument("too many kernel arguments".into()))?;
            let raw_ptr: *const c_void;
            let (api, size, val_ptr) = match arg {
                KernelArg::DevicePtr(addr) => {
                    raw_ptr = *addr as *const c_void;
                    (
                        "zeKernelSetArgumentValue(ptr)",
                        std::mem::size_of::<*const c_void>(),
                        (&raw const raw_ptr).cast::<c_void>(),
                    )
                }
                KernelArg::LocalMem(byte_len) => {
                    ("zeKernelSetArgumentValue(local)", *byte_len, ptr::null())
                }
                KernelArg::Scalar(bytes) => (
                    "zeKernelSetArgumentValue(scalar)",
                    bytes.len(),
                    bytes.as_ptr().cast::<c_void>(),
                ),
            };
            // SAFETY: `arg_index`, `size`, and `val_ptr` match the validated `.ze_info` schema; `raw_ptr`/`bytes` live for this FFI call.
            let rc =
                unsafe { (lib.ze_kernel_set_argument_value)(handle, arg_index, size, val_ptr) };
            ze_check(api, rc)?;
        }
        Ok(LaunchTarget::Ze(handle))
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        if let KernelImpl::Ze { module, handle } = &self.imp {
            if let Ok(ze) = module.ctx.ze() {
                // SAFETY: `module` keeps the parent `Module` alive until after destroy.
                unsafe {
                    let _ = (ze.lib.ze_kernel_destroy)(*handle);
                }
            }
        }
    }
}

pub(crate) fn validate_launch_args(
    kernel_name: &str,
    schemas: &[ZeArgSchema],
    args: &[KernelArg],
) -> L0Result<()> {
    if args.len() != schemas.len() {
        return Err(L0Error::InvalidArgument(format!(
            "kernel `{kernel_name}` expects {} arguments, got {}",
            schemas.len(),
            args.len()
        )));
    }
    let ptr_size = std::mem::size_of::<*const c_void>() as u32;
    for (schema, arg) in schemas.iter().zip(args.iter()) {
        let idx = schema.arg_index;
        match (schema.kind, arg) {
            (ZeArgKind::DevicePtr { byte_size }, KernelArg::DevicePtr(_))
                if byte_size == ptr_size => {}
            (ZeArgKind::DevicePtr { byte_size }, KernelArg::DevicePtr(_)) => {
                return Err(L0Error::InvalidArgument(format!(
                    "kernel `{kernel_name}` arg[{idx}] schema pointer size {byte_size} != host {ptr_size}"
                )));
            }
            (ZeArgKind::LocalMem, KernelArg::LocalMem(bytes)) if *bytes > 0 => {}
            (ZeArgKind::LocalMem, KernelArg::LocalMem(_)) => {
                return Err(L0Error::InvalidArgument(format!(
                    "kernel `{kernel_name}` arg[{idx}] local_mem size must be > 0"
                )));
            }
            (ZeArgKind::ByValue { byte_size }, KernelArg::Scalar(bytes))
                if bytes.len() == byte_size as usize => {}
            (ZeArgKind::ByValue { byte_size }, KernelArg::Scalar(bytes)) => {
                return Err(L0Error::InvalidArgument(format!(
                    "kernel `{kernel_name}` arg[{idx}] expects {byte_size} by-value bytes, got {}",
                    bytes.len()
                )));
            }
            (expected, got) => {
                let got_label = match got {
                    KernelArg::DevicePtr(_) => "DevicePtr",
                    KernelArg::LocalMem(_) => "LocalMem",
                    KernelArg::Scalar(_) => "ByValue",
                };
                return Err(L0Error::InvalidArgument(format!(
                    "kernel `{kernel_name}` arg[{idx}] type mismatch: schema expects {expected:?}, got {got_label}"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_guard_accepts_valid_and_rejects_mismatched_args() {
        let schemas = vec![
            ZeArgSchema {
                arg_index: 0,
                kind: ZeArgKind::ByValue { byte_size: 4 },
            },
            ZeArgSchema {
                arg_index: 1,
                kind: ZeArgKind::DevicePtr { byte_size: 8 },
            },
            ZeArgSchema {
                arg_index: 2,
                kind: ZeArgKind::LocalMem,
            },
            ZeArgSchema {
                arg_index: 3,
                kind: ZeArgKind::ByValue { byte_size: 40 },
            },
        ];

        let ok_args = LaunchArgs::new()
            .scalar_i32(42)
            .null_ptr()
            .local_mem(1024)
            .pod_bytes(&[0u8; 40]);
        assert!(validate_launch_args("test_k", &schemas, ok_args.as_slice()).is_ok());

        // Wrong count
        assert!(validate_launch_args(
            "test_k",
            &schemas,
            LaunchArgs::new().scalar_i32(42).as_slice()
        )
        .is_err());

        // Wrong scalar size (8 instead of 4)
        let bad_sz = LaunchArgs::new()
            .scalar_u64(42)
            .null_ptr()
            .local_mem(1024)
            .pod_bytes(&[0u8; 40]);
        assert!(validate_launch_args("test_k", &schemas, bad_sz.as_slice()).is_err());

        // Wrong arg kind (Scalar instead of DevicePtr)
        let bad_kind = LaunchArgs::new()
            .scalar_i32(42)
            .scalar_u64(0)
            .local_mem(1024)
            .pod_bytes(&[0u8; 40]);
        assert!(validate_launch_args("test_k", &schemas, bad_kind.as_slice()).is_err());

        // Zero local_mem
        let bad_local = LaunchArgs::new()
            .scalar_i32(42)
            .null_ptr()
            .local_mem(0)
            .pod_bytes(&[0u8; 40]);
        assert!(validate_launch_args("test_k", &schemas, bad_local.as_slice()).is_err());
    }

    #[test]
    fn launch_args_macro_typed_tags_preserve_addresses_and_synthetic_flag() {
        use crate::memory::typed_buf::SyntheticDeviceRegion;

        let reg_x = SyntheticDeviceRegion::new(0x1000_0000, 64).unwrap();
        let mut reg_out = SyntheticDeviceRegion::new(0x2000_0000, 64).unwrap();
        let mut reg_toks = SyntheticDeviceRegion::new(0x3000_0000, 16).unwrap();
        let args = launch_args![
            buf_ref: reg_x.as_typed_ref::<u16>().unwrap(),
            buf_mut: reg_out.as_typed_mut::<u16>().unwrap(),
            opt_buf_ref: Option::<DevBufRef<'_, u16>>::None,
            opt_buf_mut: Some(reg_toks.as_typed_mut::<i32>().unwrap()),
        ];
        assert!(args.has_synthetic());
        assert_eq!(args.args()[0].as_device_ptr(), Some(reg_x.device_addr()));
        assert_eq!(args.args()[1].as_device_ptr(), Some(reg_out.device_addr()));
        assert_eq!(args.args()[2].as_device_ptr(), Some(0));
        assert_eq!(args.args()[3].as_device_ptr(), Some(reg_toks.device_addr()));
    }
}
