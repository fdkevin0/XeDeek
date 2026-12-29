//! Shared FNV-1a hashing, lexical path normalization, and crash-safe atomic file persistence helpers.

use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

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

/// Lexically normalizes `.` and `..` components without touching the filesystem.
#[must_use]
pub fn lexically_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !out.has_root() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Encodes `bytes` into `out` as lowercase ASCII hex (`out.len()` must equal `bytes.len() * 2`).
#[must_use]
pub fn hex_encode_to_slice(bytes: &[u8], out: &mut [u8]) -> bool {
    if out.len() != bytes.len() * 2 {
        return false;
    }
    let (chunks, _) = out.as_chunks_mut::<2>();
    for (&b, dst) in bytes.iter().zip(chunks) {
        dst[0] = HEX_LOWER[(b >> 4) as usize];
        dst[1] = HEX_LOWER[(b & 0x0f) as usize];
    }
    true
}

/// Encodes `bytes` as a lowercase hexadecimal [`String`].
#[must_use]
pub fn hex_encode(bytes: &[u8]) -> String {
    let mut out = vec![0u8; bytes.len() * 2];
    let _ = hex_encode_to_slice(bytes, &mut out);
    String::from_utf8(out).unwrap_or_default()
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decodes ASCII hexadecimal string `s` into `out` (`s.len()` must equal `out.len() * 2`).
#[must_use]
pub fn hex_decode_to_slice(s: &str, out: &mut [u8]) -> bool {
    let raw = s.as_bytes();
    if raw.len() != out.len() * 2 {
        return false;
    }
    let (pairs, _) = raw.as_chunks::<2>();
    for (pair, dst) in pairs.iter().zip(out.iter_mut()) {
        let (Some(hi), Some(lo)) = (hex_nibble(pair[0]), hex_nibble(pair[1])) else {
            return false;
        };
        *dst = (hi << 4) | lo;
    }
    true
}

/// Decodes an ASCII hexadecimal string into raw bytes, returning `None` on odd length or invalid hex.
#[must_use]
pub fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    let mut out = vec![0u8; s.len() / 2];
    hex_decode_to_slice(s, &mut out).then_some(out)
}

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII sibling temporary file created atomically with `O_CREAT | O_EXCL` (`0o600` on Unix).
///
/// Automatically unlinks the temporary path on drop unless [`Self::persist`] succeeds.
#[derive(Debug)]
pub struct AtomicTempFile {
    file: Option<File>,
    path: PathBuf,
    persisted: bool,
}

impl AtomicTempFile {
    /// Creates a new uniquely named temporary file inside `dir` with `prefix` and `suffix`.
    pub fn new_in(dir: &Path, prefix: &str, suffix: &str) -> std::io::Result<Self> {
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        for _ in 0..64 {
            let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let token = fnv1a_64_update(fnv1a_64(&pid.to_le_bytes()), &(nanos ^ seq).to_le_bytes());
            let path = dir.join(format!("{prefix}{pid}-{token:016x}{suffix}"));
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            match opts.open(&path) {
                Ok(file) => {
                    return Ok(Self {
                        file: Some(file),
                        path,
                        persisted: false,
                    });
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            ErrorKind::AlreadyExists,
            "failed to allocate unique temporary file",
        ))
    }

    /// Returns the path of the staged temporary file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Flushes OS file data buffers to disk (`File::sync_data`).
    pub fn sync_data(&self) -> std::io::Result<()> {
        self.file
            .as_ref()
            .expect("AtomicTempFile handle alive until persist/drop")
            .sync_data()
    }

    /// Sets Unix permission bits on the staged temporary file (no-op on non-Unix).
    pub fn set_mode(&self, mode: u32) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            self.file
                .as_ref()
                .expect("AtomicTempFile handle alive until persist/drop")
                .set_permissions(fs::Permissions::from_mode(mode))
        }
        #[cfg(not(unix))]
        {
            let _ = mode;
            Ok(())
        }
    }

    /// Closes the temporary file and atomically renames it to `target`.
    pub fn persist(mut self, target: &Path) -> std::io::Result<()> {
        drop(self.file.take());
        fs::rename(&self.path, target)?;
        self.persisted = true;
        Ok(())
    }
}

impl Write for AtomicTempFile {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.file
            .as_mut()
            .expect("AtomicTempFile handle alive until persist/drop")
            .write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file
            .as_mut()
            .expect("AtomicTempFile handle alive until persist/drop")
            .flush()
    }
}

impl Drop for AtomicTempFile {
    fn drop(&mut self) {
        drop(self.file.take());
        if !self.persisted {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Atomically replaces `path` and syncs the parent directory on Unix.
/// A directory sync error can leave the rename visible but not durable.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let mut tmp = AtomicTempFile::new_in(parent, ".xedeek-", ".tmp")?;
    tmp.write_all(bytes)?;
    tmp.sync_data()?;
    tmp.persist(path)?;
    #[cfg(unix)]
    File::open(parent)?.sync_all()?;
    Ok(())
}

/// Wraps an I/O error with its target path as [`CoreError::Io`].
pub fn io_err(path: &Path, source: std::io::Error) -> CoreError {
    CoreError::Io {
        path: path.display().to_string(),
        source,
    }
}

/// Reads UTF-8 text from `path` and parses it via `parse`.
pub fn load_json<T>(
    path: &Path,
    parse: impl FnOnce(&str) -> Result<T, CoreError>,
) -> Result<T, CoreError> {
    let text = fs::read_to_string(path).map_err(|source| io_err(path, source))?;
    parse(&text)
}

/// Reads UTF-8 text from `path` and parses via `parse`, or returns `default()` when missing.
pub fn load_json_or<T>(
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

/// Serializes `value` as pretty-printed JSON with a trailing newline and writes atomically to `path`.
pub fn save_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), CoreError> {
    let mut formatted = serde_json::to_string_pretty(value)?;
    formatted.push('\n');
    write_atomic(path, formatted.as_bytes()).map_err(|source| io_err(path, source))
}

/// Returns `Ok(())` when `cond` holds, or [`CoreError::Validation`] with `msg`.
pub fn ensure_valid(cond: bool, msg: &str) -> Result<(), CoreError> {
    if cond {
        Ok(())
    } else {
        Err(CoreError::Validation(msg.into()))
    }
}

/// Defines a `pub struct` alongside a `Default` impl supporting inline field default expressions.
#[macro_export]
macro_rules! define_config_with_defaults {
    (
        $(#[$struct_meta:meta])*
        pub struct $name:ident {
            $(
                $(#[$field_meta:meta])*
                pub $field:ident : $ty:ty $(= $default:expr)?,
            )*
        }
    ) => {
        $(#[$struct_meta])*
        pub struct $name {
            $(
                $(#[$field_meta])*
                pub $field: $ty,
            )*
        }

        impl Default for $name {
            fn default() -> Self {
                Self {
                    $($field: $crate::define_config_with_defaults!(@val $($default)?),)*
                }
            }
        }
    };
    (@val $default:expr) => { $default };
    (@val) => { Default::default() };
}

pub(crate) use define_config_with_defaults;

/// Implements JSON load/save/CRUD helpers for a `BTreeMap`-backed persistent store.
#[macro_export]
macro_rules! impl_btree_store {
    (@core $store:ident, $field:ident, $doc_name:literal) => {
        impl $store {
            #[doc = concat!("Creates an empty [`", $doc_name, "`].")]
            #[must_use]
            pub fn new() -> Self {
                Self::default()
            }

            #[doc = concat!("Loads and validates a [`", $doc_name, "`] from `path`.")]
            pub fn load(path: impl AsRef<::std::path::Path>) -> Result<Self, $crate::CoreError> {
                $crate::util::load_json(path.as_ref(), Self::from_json_str)
            }

            #[doc = concat!("Loads `path`, returning an empty [`", $doc_name, "`] if missing.")]
            pub fn load_or_empty(path: impl AsRef<::std::path::Path>) -> Result<Self, $crate::CoreError> {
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
    (
        @records $store:ident, $field:ident, $val:ty, $doc_name:literal,
        key: $key_fn:expr,
        valid: $valid_fn:expr,
        invalid_msg: $invalid_msg:literal,
        to_file: $to_file:expr,
        from_file: $from_file:expr $(,)?
    ) => {
        $crate::impl_btree_store!(@core $store, $field, $doc_name);

        impl $store {
            /// Atomically writes this store as pretty-printed JSON to `path`.
            pub fn save(&self, path: impl AsRef<::std::path::Path>) -> Result<(), $crate::CoreError> {
                let to_file = $to_file;
                let file = to_file(self.$field.values().cloned().collect());
                $crate::util::save_json_atomic(path.as_ref(), &file)
            }

            /// Validates and inserts or replaces an entry.
            pub fn upsert(&mut self, item: $val) -> Result<(), $crate::CoreError> {
                let is_valid: fn(&$val) -> bool = $valid_fn;
                $crate::util::ensure_valid(is_valid(&item), $invalid_msg)?;
                let key_of = $key_fn;
                let key = key_of(&item);
                self.$field.insert(key, item);
                Ok(())
            }

            /// Iterates over stored entries in deterministic key order.
            pub fn iter(&self) -> impl Iterator<Item = &$val> {
                self.$field.values()
            }

            fn from_json_str(text: &str) -> Result<Self, $crate::CoreError> {
                let parse: fn(&str) -> Result<Vec<$val>, $crate::CoreError> = $from_file;
                let mut store = Self::new();
                for item in parse(text)? {
                    store.upsert(item)?;
                }
                Ok(store)
            }
        }
    };
    (@map $store:ident, $field:ident, $val:ty, $doc_name:literal) => {
        $crate::impl_btree_store!(@core $store, $field, $doc_name);

        impl $store {
            fn from_json_str(text: &str) -> Result<Self, $crate::CoreError> {
                let store: Self = serde_json::from_str(text)?;
                store.validate()?;
                Ok(store)
            }

            /// Validates and atomically persists this store as pretty-printed JSON to `path`.
            pub fn save(&self, path: impl AsRef<::std::path::Path>) -> Result<(), $crate::CoreError> {
                self.validate()?;
                $crate::util::save_json_atomic(path.as_ref(), self)
            }

            /// Looks up an entry by string key.
            #[must_use]
            pub fn get(&self, key: &str) -> Option<&$val> {
                self.$field.get(key)
            }

            /// Returns `true` if `key` exists in this store.
            #[must_use]
            pub fn contains(&self, key: &str) -> bool {
                self.$field.contains_key(key)
            }

            /// Removes `key` from this store, returning its entry if present.
            pub fn remove(&mut self, key: &str) -> Option<$val> {
                self.$field.remove(key)
            }

            /// Iterates over `(key, value)` pairs in sorted key order.
            pub fn iter(&self) -> impl Iterator<Item = (&str, &$val)> {
                self.$field.iter().map(|(k, v)| (k.as_str(), v))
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
    fn lexically_normalize_preserves_leading_parent_dirs() {
        assert_eq!(
            lexically_normalize(Path::new("../../foo")),
            PathBuf::from("../../foo")
        );
        assert_eq!(
            lexically_normalize(Path::new("a/../../b")),
            PathBuf::from("../b")
        );
        assert_eq!(
            lexically_normalize(Path::new("/../foo/./bar/..")),
            PathBuf::from("/foo")
        );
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

    #[test]
    fn hex_encode_decode_roundtrips_and_rejects_invalid() {
        let raw = [0x00, 0x0f, 0xab, 0xff];
        assert_eq!(hex_encode(&raw), "000fabff");
        assert_eq!(hex_decode("000fABff").as_deref(), Some(raw.as_slice()));
        assert_eq!(hex_decode("abc"), None);
        assert_eq!(hex_decode("zz"), None);

        let mut buf = [0u8; 4];
        assert!(hex_decode_to_slice("000fabff", &mut buf));
        assert_eq!(buf, raw);
        assert!(!hex_decode_to_slice("000f", &mut buf));
    }

    #[test]
    fn atomic_temp_file_unlinks_when_dropped_without_persist() {
        let dir = tempfile::tempdir().unwrap();
        let staged = AtomicTempFile::new_in(dir.path(), ".test-", ".tmp").unwrap();
        let staged_path = staged.path().to_path_buf();
        assert!(staged_path.exists());
        drop(staged);
        assert!(!staged_path.exists());
    }
}
