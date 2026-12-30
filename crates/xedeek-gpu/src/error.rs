//! Typed error definitions for Level Zero FFI and `.zebin` extraction.

use thiserror::Error;

/// Result alias for all `xedeek-gpu` operations.
pub type L0Result<T> = Result<T, L0Error>;

/// Returns `Err(L0Error::InvalidArgument(...))` if `$cond` is false.
#[macro_export]
macro_rules! ensure_l0_arg {
    ($cond:expr, $($arg:tt)+) => {
        if !($cond) {
            return Err($crate::L0Error::InvalidArgument(format!($($arg)+)));
        }
    };
}

/// Errors returned by `xedeek-gpu`.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum L0Error {
    /// Failed to load `libze_loader.so.1` or resolve a Level Zero symbol.
    #[error("failed to load Level Zero loader `{path}`: {message}")]
    LibraryLoad {
        /// Shared library path or name that failed to load.
        path: String,
        /// Underlying loader or symbol-resolution error message.
        message: String,
    },

    /// A Level Zero C API call returned a non-success `ze_result_t`.
    #[error("Level Zero API `{api}` failed with status 0x{code:08x}")]
    ZeCall {
        /// Level Zero C API function name.
        api: &'static str,
        /// Raw `ze_result_t` status code.
        code: u32,
    },

    /// `zeModuleCreate` failed and produced a build log.
    #[error("Level Zero module build failed (0x{code:08x}): {log}")]
    ModuleBuild {
        /// Raw `ze_result_t` status code returned by `zeModuleCreate`.
        code: u32,
        /// Driver build log text captured before destroying the log handle.
        log: String,
    },

    /// No GPU device was exposed by the Level Zero driver.
    #[error("no Level Zero GPU device found")]
    NoGpuDevice,

    /// No compute-capable command queue group was found on the device.
    #[error("no compute command queue group found on device")]
    NoComputeQueueGroup,

    /// Caller-supplied buffer, alignment, or argument validation failed.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Event pool exhausted its preallocated slot count.
    #[error("event pool exhausted (capacity {capacity})")]
    EventPoolExhausted {
        /// Total capacity configured when the pool was created.
        capacity: u32,
    },

    /// Failed to extract or parse a `.zebin` ELF or its `.ze_info` metadata.
    #[error("zebin parse error: {0}")]
    Zebin(String),

    /// I/O error reading a `.o` or `.zebin` file from disk.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Level Zero success status code (`ZE_RESULT_SUCCESS`).
pub(crate) const ZE_RESULT_SUCCESS: u32 = 0;

/// Convert a `ze_result_t` status code into `L0Result<()>`.
#[inline]
pub(crate) fn ze_check(api: &'static str, code: u32) -> L0Result<()> {
    if code == ZE_RESULT_SUCCESS {
        Ok(())
    } else {
        Err(L0Error::ZeCall { api, code })
    }
}
