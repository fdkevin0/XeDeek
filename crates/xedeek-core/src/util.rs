//! Shared FNV-1a hashing and crash-safe atomic file persistence helpers.

use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::Path;

use serde::Serialize;
use tempfile::NamedTempFile;

use crate::CoreError;

/// 32-bit FNV-1a offset basis.
pub const FNV1A_32_OFFSET_BASIS: u32 = 2_166_136_261;
/// 32-bit FNV-1a prime.
pub const FNV1A_32_PRIME: u32 = 16_777_619;

/// 64-bit FNV-1a offset basis.
pub const FNV1A_64_OFFSET_BASIS: u64 = 14_695_981_039_346_656_037;
/// 64-bit FNV-1a prime.
pub const FNV1A_64_PRIME: u64 = 1_099_511_628_211;

/// Computes the 32-bit FNV-1a hash of `bytes`.
#[must_use]
pub const fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h = FNV1A_32_OFFSET_BASIS;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(FNV1A_32_PRIME);
        i += 1;
    }
    h
}

/// Continues an ongoing 64-bit FNV-1a hash `hash` over `bytes`.
#[must_use]
pub const fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(FNV1A_64_PRIME);
        i += 1;
    }
    hash
}

/// Computes the 64-bit FNV-1a hash of `bytes`.
#[must_use]
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV1A_64_OFFSET_BASIS, bytes)
}

/// Atomically writes `bytes` to `path` via a unique sibling temporary file,
/// `sync_data()`, atomic rename (`persist`), and best-effort parent directory sync.
///
/// # Errors
///
/// Returns any I/O error encountered while creating parent directories, writing, syncing, or
/// persisting the temporary file.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let mut tmp = NamedTempFile::new_in(parent)?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_data()?;
    tmp.persist(path).map_err(|e| e.error)?;
    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}

pub(crate) fn io_err(path: &Path, source: std::io::Error) -> CoreError {
    CoreError::Io {
        path: path.display().to_string(),
        source,
    }
}

pub(crate) fn load_json<T>(
    path: &Path,
    parse: impl FnOnce(&str) -> Result<T, CoreError>,
) -> Result<T, CoreError> {
    let text = fs::read_to_string(path).map_err(|source| io_err(path, source))?;
    parse(&text)
}

pub(crate) fn load_json_or<T>(
    path: &Path,
    default: impl FnOnce() -> T,
    parse: impl FnOnce(&str) -> Result<T, CoreError>,
) -> Result<T, CoreError> {
    match fs::read_to_string(path) {
        Ok(text) => parse(&text),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(default()),
        Err(source) => Err(io_err(path, source)),
    }
}

pub(crate) fn save_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), CoreError> {
    let mut formatted = serde_json::to_string_pretty(value)?;
    formatted.push('\n');
    write_atomic(path, formatted.as_bytes()).map_err(|source| io_err(path, source))
}

pub(crate) fn ensure_valid(cond: bool, msg: &str) -> Result<(), CoreError> {
    if cond {
        Ok(())
    } else {
        Err(CoreError::Validation(msg.into()))
    }
}

macro_rules! impl_btree_store {
    ($store:ident, $field:ident, $doc_name:literal) => {
        impl $store {
            #[doc = concat!("Creates an empty [`", $doc_name, "`].")]
            #[must_use]
            pub fn new() -> Self {
                Self::default()
            }

            #[doc = concat!("Loads and validates a [`", $doc_name, "`] from `path`.")]
            ///
            /// # Errors
            ///
            /// Returns [`CoreError::Io`], [`CoreError::Json`], or [`CoreError::Validation`].
            pub fn load(path: impl AsRef<Path>) -> Result<Self, CoreError> {
                $crate::util::load_json(path.as_ref(), Self::from_json_str)
            }

            #[doc = concat!("Loads `path`, returning an empty [`", $doc_name, "`] when the file does not exist.")]
            ///
            /// # Errors
            ///
            /// Returns [`CoreError::Io`] (for errors other than `NotFound`), [`CoreError::Json`],
            /// or [`CoreError::Validation`].
            pub fn load_or_empty(path: impl AsRef<Path>) -> Result<Self, CoreError> {
                $crate::util::load_json_or(path.as_ref(), Self::new, Self::from_json_str)
            }

            /// Number of stored entries.
            #[must_use]
            pub fn len(&self) -> usize {
                self.$field.len()
            }

            /// Returns `true` when no entries are stored.
            #[must_use]
            pub fn is_empty(&self) -> bool {
                self.$field.is_empty()
            }
        }
    };
}

pub(crate) use impl_btree_store;

#[cfg(test)]
pub(crate) fn eq_path(got: impl AsRef<Path>, want: &str) {
    assert_eq!(got.as_ref(), Path::new(want));
}

#[cfg(test)]
pub(crate) fn env_from<'a>(
    vars: &'a [(&'a str, &'a str)],
) -> impl FnMut(&str) -> Option<std::ffi::OsString> + 'a {
    move |key| {
        vars.iter()
            .find_map(|&(k, v)| (k == key).then(|| std::ffi::OsString::from(v)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_matches_standard_vectors_and_streaming() {
        assert_eq!(fnv1a_32(b""), 0x811c_9dc5);
        assert_eq!(fnv1a_32(b"foobar"), 0xbf9c_f968);
        assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);

        let streamed = fnv1a_64_update(fnv1a_64(b"foo"), b"bar");
        assert_eq!(streamed, fnv1a_64(b"foobar"));
    }

    #[test]
    fn write_atomic_creates_and_replaces_target() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("config.json");
        write_atomic(&path, b"v1").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"v1");
        write_atomic(&path, b"v2-longer").unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"v2-longer");
    }
}
