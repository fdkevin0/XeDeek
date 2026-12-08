//! Native `.zebin` `Module`, `Kernel` (with `.ze_info` schema guard + indirect access),
//! and typed `LaunchArgs` builder.

use std::collections::HashMap;
use std::ffi::{c_void, CStr, CString};
use std::fmt;
use std::ptr;
use std::sync::Arc;

use crate::context::L0Context;
use crate::error::{ze_check, L0Error, L0Result};
use crate::ffi::{
    ze_group_count_t, ze_kernel_desc_t, ze_kernel_handle_t, ze_module_build_log_handle_t,
    ze_module_desc_t, ze_module_handle_t, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE,
    ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST, ZE_MODULE_FORMAT_NATIVE, ZE_RESULT_SUCCESS,
    ZE_STRUCTURE_TYPE_KERNEL_DESC, ZE_STRUCTURE_TYPE_MODULE_DESC,
};
use crate::memory::DeviceBuffer;
use crate::zebin::{
    parse_ze_info_from_zebin, ZeArgKind, ZeArgSchema, ZeExecutionEnv, ZeInfo, ZeKernelInfo,
    ZebinBlob,
};

/// Work-group dimensions `(x, y, z)` passed to `zeKernelSetGroupSize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupSize {
    /// Work-items along the X dimension.
    pub x: u32,
    /// Work-items along the Y dimension.
    pub y: u32,
    /// Work-items along the Z dimension.
    pub z: u32,
}

impl GroupSize {
    /// Create a 3D work-group size.
    #[inline]
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Create a 1D work-group size `(x, 1, 1)`.
    #[inline]
    pub const fn d1(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }
}

/// Dispatch grid dimensions `(x, y, z)` passed to `zeCommandListAppendLaunchKernel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupCount {
    /// Work-groups along the X dimension.
    pub x: u32,
    /// Work-groups along the Y dimension.
    pub y: u32,
    /// Work-groups along the Z dimension.
    pub z: u32,
}

impl GroupCount {
    /// Create a 3D work-group dispatch count.
    #[inline]
    pub const fn new(x: u32, y: u32, z: u32) -> Self {
        Self { x, y, z }
    }

    /// Create a 1D work-group dispatch count `(x, 1, 1)`.
    #[inline]
    pub const fn d1(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }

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
pub(crate) enum KernelArg {
    /// 64-bit USM device pointer (`void*`, 8 bytes; `0` for `nullptr`).
    DevicePtr(u64),
    /// Shared local memory (SLM) dynamic argument (`pArgValue == nullptr`, `argSize == bytes`).
    LocalMem(usize),
    /// Arbitrary POD scalar or by-value struct bytes.
    Scalar(Vec<u8>),
}

/// Ordered argument list for a Level Zero kernel dispatch.
///
/// Arguments are bound by 0-based `arg_index` matching `.ze_info` `payload_arguments`.
///
/// ```
/// use xedeek_l0::LaunchArgs;
///
/// let args = LaunchArgs::new()
///     .scalar_u64(16)
///     .scalar_f32(1e-6);
/// assert_eq!(args.len(), 2);
/// ```
#[derive(Debug, Default, Clone)]
pub struct LaunchArgs {
    args: Vec<KernelArg>,
}

impl LaunchArgs {
    /// Create an empty argument list.
    #[inline]
    pub fn new() -> Self {
        Self { args: Vec::new() }
    }

    /// Append a `DeviceBuffer` base pointer argument.
    #[inline]
    pub fn device_buffer(mut self, buf: &DeviceBuffer) -> Self {
        self.args.push(KernelArg::DevicePtr(buf.device_addr()));
        self
    }

    /// Append a raw device USM address (e.g., an offset slice inside a `DeviceBuffer`).
    #[inline]
    pub fn device_addr(mut self, addr: u64) -> Self {
        self.args.push(KernelArg::DevicePtr(addr));
        self
    }

    /// Append a null device pointer (`nullptr`, `0u64`) for optional pointer arguments.
    #[inline]
    pub fn null_ptr(mut self) -> Self {
        self.args.push(KernelArg::DevicePtr(0));
        self
    }

    /// Append an arbitrary POD scalar or by-value struct byte slice (e.g., `PlanarSplit3`).
    #[inline]
    pub fn pod_bytes(mut self, bytes: &[u8]) -> Self {
        self.args.push(KernelArg::Scalar(bytes.to_vec()));
        self
    }

    /// Append a dynamic shared local memory (SLM) buffer size in bytes.
    #[inline]
    pub fn local_mem(mut self, bytes: usize) -> Self {
        self.args.push(KernelArg::LocalMem(bytes));
        self
    }

    /// Append a 32-bit signed integer scalar argument.
    #[inline]
    pub fn scalar_i32(mut self, v: i32) -> Self {
        self.args.push(KernelArg::Scalar(v.to_ne_bytes().to_vec()));
        self
    }

    /// Append a 64-bit unsigned integer (`size_t`) scalar argument.
    #[inline]
    pub fn scalar_u64(mut self, v: u64) -> Self {
        self.args.push(KernelArg::Scalar(v.to_ne_bytes().to_vec()));
        self
    }

    /// Append a 32-bit IEEE float scalar argument.
    #[inline]
    pub fn scalar_f32(mut self, v: f32) -> Self {
        self.args.push(KernelArg::Scalar(v.to_ne_bytes().to_vec()));
        self
    }

    /// Append a boolean scalar argument (1 byte).
    #[inline]
    pub fn scalar_bool(mut self, v: bool) -> Self {
        self.args.push(KernelArg::Scalar(vec![u8::from(v)]));
        self
    }

    /// Append a `u64` argument matching `schemas[self.len()]` (`DevicePtr` or scalar `u64`).
    #[inline]
    pub fn u64_for_schema(self, schemas: &[ZeArgSchema], v: u64) -> Self {
        match schemas.get(self.args.len()).map(|s| s.kind) {
            Some(ZeArgKind::DevicePtr { .. }) => self.device_addr(v),
            _ => self.scalar_u64(v),
        }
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

    #[inline]
    pub(crate) fn as_slice(&self) -> &[KernelArg] {
        &self.args
    }
}

/// Builds a [`LaunchArgs`] list from typed kernel ABI arguments in exact Clang capture order.
///
/// Supported tags: `i32`, `u64`, `f32`, `bool`, `ptr` (`u64`), `opt` (`Option<u64>` -> `0`),
/// `pod` (`&[u8]` -> `pod_bytes`), `slm` (`usize` -> `local_mem`), `if cond => { ... }`.
#[macro_export]
macro_rules! launch_args {
    (@push $args:ident $(,)?) => {};
    (@push $args:ident, i32: $v:expr $(, $($rest:tt)*)?) => {
        $args = $args.scalar_i32($v);
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    (@push $args:ident, u64: $v:expr $(, $($rest:tt)*)?) => {
        $args = $args.scalar_u64($v);
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    (@push $args:ident, f32: $v:expr $(, $($rest:tt)*)?) => {
        $args = $args.scalar_f32($v);
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    (@push $args:ident, bool: $v:expr $(, $($rest:tt)*)?) => {
        $args = $args.scalar_bool($v);
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    (@push $args:ident, ptr: $v:expr $(, $($rest:tt)*)?) => {
        $args = $args.device_addr($v);
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    (@push $args:ident, opt: $v:expr $(, $($rest:tt)*)?) => {
        $args = $args.device_addr($v.unwrap_or(0));
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    (@push $args:ident, pod: $v:expr $(, $($rest:tt)*)?) => {
        $args = $args.pod_bytes($v);
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    (@push $args:ident, slm: $v:expr $(, $($rest:tt)*)?) => {
        $args = $args.local_mem($v);
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    (@push $args:ident, u64s($schemas:expr): $v:expr $(, $($rest:tt)*)?) => {
        $args = $args.u64_for_schema($schemas, $v);
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    (@push $args:ident, if $cond:expr => { $($inner:tt)* } $(, $($rest:tt)*)?) => {
        if $cond {
            $crate::launch_args!(@push $args, $($inner)*);
        }
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    (@push $args:ident, if let Some($p:ident) = $opt:expr => { $($inner:tt)* } else { $($els:tt)* } $(, $($rest:tt)*)?) => {
        if let Some($p) = $opt {
            $crate::launch_args!(@push $args, $($inner)*);
        } else {
            $crate::launch_args!(@push $args, $($els)*);
        }
        $crate::launch_args!(@push $args $(, $($rest)*)?);
    };
    ($($tt:tt)*) => {{
        #[allow(unused_mut, reason = "empty launch_args![] does not mutate __args")]
        let mut __args = $crate::LaunchArgs::new();
        $crate::launch_args!(@push __args, $($tt)*);
        __args
    }};
}

struct ModuleInner {
    ctx: L0Context,
    handle: ze_module_handle_t,
    ze_info: ZeInfo,
    kernels_by_name: HashMap<String, ZeKernelInfo>,
}

// SAFETY: Level Zero module handles are opaque driver objects safe to send across threads.
unsafe impl Send for ModuleInner {}
// SAFETY: Level Zero module handles are immutable once created and safe to share across threads.
unsafe impl Sync for ModuleInner {}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: Every `Kernel` holds an `Arc<ModuleInner>`, so the module is
            // destroyed strictly after all kernels created from it.
            unsafe {
                let _ = (self.ctx.inner.lib.ze_module_destroy)(self.handle);
            }
        }
    }
}

/// RAII handle for a native `.zebin` Level Zero module (`ZE_MODULE_FORMAT_NATIVE`).
#[derive(Clone)]
pub struct Module {
    inner: Arc<ModuleInner>,
}

impl fmt::Debug for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Module")
            .field("handle", &self.inner.handle)
            .field("kernel_count", &self.inner.kernels_by_name.len())
            .finish_non_exhaustive()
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
    pub fn from_zebin_blob(ctx: &L0Context, blob: &ZebinBlob) -> L0Result<Self> {
        Self::from_native_zebin_with_info(ctx, &blob.bytes, blob.ze_info.clone())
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

        let desc = ze_module_desc_t {
            stype: ZE_STRUCTURE_TYPE_MODULE_DESC,
            p_next: ptr::null(),
            format: ZE_MODULE_FORMAT_NATIVE,
            input_size: zebin_bytes.len(),
            p_input_module: zebin_bytes.as_ptr(),
            p_build_flags: ptr::null(),
            p_constants: ptr::null(),
        };

        let mut handle: ze_module_handle_t = ptr::null_mut();
        let mut build_log: ze_module_build_log_handle_t = ptr::null_mut();
        // SAFETY: `ctx.inner.context` and `ctx.inner.device` are live handles; `desc.p_input_module` points to `zebin_bytes`.
        let rc = unsafe {
            (ctx.inner.lib.ze_module_create)(
                ctx.inner.context,
                ctx.inner.device,
                &raw const desc,
                &raw mut handle,
                &raw mut build_log,
            )
        };

        if rc != ZE_RESULT_SUCCESS {
            let log = read_and_destroy_build_log(ctx, build_log);
            return Err(L0Error::ModuleBuild { code: rc, log });
        }
        if !build_log.is_null() {
            // SAFETY: `build_log` was returned by `zeModuleCreate` and is non-null.
            unsafe {
                let _ = (ctx.inner.lib.ze_module_build_log_destroy)(build_log);
            }
        }

        let mut kernels_by_name = HashMap::with_capacity(ze_info.kernels.len());
        for k in &ze_info.kernels {
            kernels_by_name.insert(k.name.clone(), k.clone());
        }

        Ok(Self {
            inner: Arc::new(ModuleInner {
                ctx: ctx.clone(),
                handle,
                ze_info,
                kernels_by_name,
            }),
        })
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
        // SAFETY: `self.inner.handle` is a live module handle and `desc.p_kernel_name` is a valid NUL-terminated string.
        let rc = unsafe {
            (self.inner.ctx.inner.lib.ze_kernel_create)(
                self.inner.handle,
                &raw const desc,
                &raw mut handle,
            )
        };
        ze_check("zeKernelCreate", rc)?;

        // Enable indirect access to sub-allocated DeviceArena pointers and host-pinned
        // pointer tables (e.g. GdnReplayLayerPtrs) before any launch.
        // SAFETY: `handle` is a live kernel handle returned by `zeKernelCreate`.
        let indirect_rc = unsafe {
            (self.inner.ctx.inner.lib.ze_kernel_set_indirect_access)(
                handle,
                ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE | ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST,
            )
        };
        if let Err(err) = ze_check("zeKernelSetIndirectAccess", indirect_rc) {
            // SAFETY: `handle` is live and not yet wrapped in `Kernel`, so destroy it on error.
            unsafe {
                let _ = (self.inner.ctx.inner.lib.ze_kernel_destroy)(handle);
            }
            return Err(err);
        }

        Ok(Kernel {
            module: Arc::clone(&self.inner),
            handle,
            name: name.to_owned(),
            execution_env: kinfo.execution_env.clone(),
            arg_schemas,
        })
    }
}

fn read_and_destroy_build_log(ctx: &L0Context, build_log: ze_module_build_log_handle_t) -> String {
    if build_log.is_null() {
        return String::new();
    }
    let mut size: usize = 0;
    // SAFETY: `build_log` is non-null; querying log byte length with null output buffer.
    let rc = unsafe {
        (ctx.inner.lib.ze_module_build_log_get_string)(build_log, &raw mut size, ptr::null_mut())
    };
    let text = if rc == ZE_RESULT_SUCCESS && size > 0 {
        let mut buf = vec![0u8; size];
        // SAFETY: `build_log` is valid and `buf` has capacity for `size` bytes.
        let rc2 = unsafe {
            (ctx.inner.lib.ze_module_build_log_get_string)(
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
        let _ = (ctx.inner.lib.ze_module_build_log_destroy)(build_log);
    }
    text
}

/// RAII handle for a compiled Level Zero kernel (`ze_kernel_handle_t`).
pub struct Kernel {
    module: Arc<ModuleInner>,
    handle: ze_kernel_handle_t,
    name: String,
    execution_env: ZeExecutionEnv,
    arg_schemas: Vec<ZeArgSchema>,
}

// SAFETY: Level Zero kernel handles are opaque driver objects safe to send across threads.
// `Kernel` is intentionally `!Sync` because `zeKernelSetGroupSize` / `zeKernelSetArgumentValue`
// mutate driver-side kernel state and must not run concurrently from multiple threads.
unsafe impl Send for Kernel {}

impl fmt::Debug for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Kernel")
            .field("name", &self.name)
            .field("handle", &self.handle)
            .field("execution_env", &self.execution_env)
            .field("arg_count", &self.arg_schemas.len())
            .finish_non_exhaustive()
    }
}

impl Kernel {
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
    pub fn arg_schemas(&self) -> &[ZeArgSchema] {
        &self.arg_schemas
    }

    pub(crate) fn configure(&self, group_size: GroupSize, args: &LaunchArgs) -> L0Result<()> {
        if group_size.x == 0 || group_size.y == 0 || group_size.z == 0 {
            return Err(L0Error::InvalidArgument(format!(
                "group size dimensions must be > 0, got {group_size:?}"
            )));
        }
        validate_launch_args(&self.name, &self.arg_schemas, args.as_slice())?;

        // SAFETY: `self.handle` is a live kernel handle and `group_size` dimensions are non-zero.
        let rc = unsafe {
            (self.module.ctx.inner.lib.ze_kernel_set_group_size)(
                self.handle,
                group_size.x,
                group_size.y,
                group_size.z,
            )
        };
        ze_check("zeKernelSetGroupSize", rc)?;

        for (idx, arg) in args.as_slice().iter().enumerate() {
            let arg_index = u32::try_from(idx)
                .map_err(|_| L0Error::InvalidArgument("too many kernel arguments".into()))?;
            match arg {
                KernelArg::DevicePtr(addr) => {
                    let raw_ptr = *addr as *const c_void;
                    // SAFETY: `arg_index` was validated against `.ze_info`; `raw_ptr` lives for the FFI call.
                    let rc = unsafe {
                        (self.module.ctx.inner.lib.ze_kernel_set_argument_value)(
                            self.handle,
                            arg_index,
                            std::mem::size_of::<*const c_void>(),
                            (&raw const raw_ptr).cast::<c_void>(),
                        )
                    };
                    ze_check("zeKernelSetArgumentValue(ptr)", rc)?;
                }
                KernelArg::LocalMem(byte_len) => {
                    // SAFETY: `arg_index` is a validated SLM parameter; Level Zero takes null value with `byte_len`.
                    let rc = unsafe {
                        (self.module.ctx.inner.lib.ze_kernel_set_argument_value)(
                            self.handle,
                            arg_index,
                            *byte_len,
                            ptr::null(),
                        )
                    };
                    ze_check("zeKernelSetArgumentValue(local)", rc)?;
                }
                KernelArg::Scalar(bytes) => {
                    // SAFETY: `arg_index` and `bytes.len()` match the validated `.ze_info` by-value schema.
                    let rc = unsafe {
                        (self.module.ctx.inner.lib.ze_kernel_set_argument_value)(
                            self.handle,
                            arg_index,
                            bytes.len(),
                            bytes.as_ptr().cast::<c_void>(),
                        )
                    };
                    ze_check("zeKernelSetArgumentValue(scalar)", rc)?;
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn raw(&self) -> ze_kernel_handle_t {
        self.handle
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.module` keeps the parent `Module` alive until after destroy.
            unsafe {
                let _ = (self.module.ctx.inner.lib.ze_kernel_destroy)(self.handle);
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
            (ZeArgKind::DevicePtr { byte_size }, KernelArg::DevicePtr(_)) => {
                if byte_size != ptr_size {
                    return Err(L0Error::InvalidArgument(format!(
                        "kernel `{kernel_name}` arg[{idx}] schema pointer size {byte_size} != host {ptr_size}"
                    )));
                }
            }
            (ZeArgKind::LocalMem, KernelArg::LocalMem(bytes)) => {
                if *bytes == 0 {
                    return Err(L0Error::InvalidArgument(format!(
                        "kernel `{kernel_name}` arg[{idx}] local_mem size must be > 0"
                    )));
                }
            }
            (ZeArgKind::ByValue { byte_size }, KernelArg::Scalar(bytes)) => {
                if bytes.len() != byte_size as usize {
                    return Err(L0Error::InvalidArgument(format!(
                        "kernel `{kernel_name}` arg[{idx}] expects {byte_size} by-value bytes, got {}",
                        bytes.len()
                    )));
                }
            }
            (expected, got) => {
                return Err(L0Error::InvalidArgument(format!(
                    "kernel `{kernel_name}` arg[{idx}] type mismatch: schema expects {expected:?}, got {}",
                    arg_kind_label(got)
                )));
            }
        }
    }
    Ok(())
}

fn arg_kind_label(arg: &KernelArg) -> &'static str {
    match arg {
        KernelArg::DevicePtr(_) => "DevicePtr",
        KernelArg::LocalMem(_) => "LocalMem",
        KernelArg::Scalar(_) => "ByValue",
    }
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
        let short_args = LaunchArgs::new().scalar_i32(42);
        assert!(validate_launch_args("test_k", &schemas, short_args.as_slice()).is_err());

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
}
