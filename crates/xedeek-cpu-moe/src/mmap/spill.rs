//! Unlinked disk-backed `O_TMPFILE` memory mapping (`TempFileMmap`) for large cold-expert banks.
//!
//! Creates an anonymous unlinked inode in a real disk directory (e.g. `$XDG_CACHE_HOME/xedeek`,
//! never `tmpfs`), maps it read-write for sequential startup streaming, then seals it read-only
//! with `MADV_RANDOM` and closes the file descriptor. Because the inode has zero directory links,
//! 0 bytes remain on disk on normal exit or crash (`SIGKILL`).

use std::fs::{self, File, OpenOptions};
use std::io;
use std::ops::Deref;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use memmap2::{Advice, Mmap, MmapMut, MmapOptions};

use crate::error::CpuMoeError;

static FALLBACK_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Writable builder for an unlinked disk-backed [`TempFileMmap`].
pub struct TempFileMmapWriter {
    mmap: Option<MmapMut>,
    // Retained only while mapping/writing; dropped on `seal()` while the live VMA keeps the inode alive.
    _file: Option<File>,
}

impl TempFileMmapWriter {
    /// Allocates an unlinked temporary file of `byte_len` bytes inside `dir` and maps it read-write.
    ///
    /// Uses Linux `O_TMPFILE | O_RDWR | O_CLOEXEC` when supported by the backing filesystem,
    /// falling back to `O_CREAT | O_EXCL` followed immediately by `unlink()`.
    ///
    /// # Errors
    ///
    /// Returns [`CpuMoeError::Io`] if directory creation, file allocation, `ftruncate`, or `mmap` fails.
    pub fn create(dir: &Path, byte_len: usize) -> Result<Self, CpuMoeError> {
        if byte_len == 0 {
            return Ok(Self {
                mmap: None,
                _file: None,
            });
        }
        let file = open_unlinked_temp_file(dir)?;
        file.set_len(byte_len as u64)?;
        // SAFETY: We exclusively own this freshly created unlinked file handle; no other process
        // or thread can access, mutate, or truncate it while mapped.
        let mmap = unsafe { MmapOptions::new().len(byte_len).map_mut(&file)? };
        Ok(Self {
            mmap: Some(mmap),
            _file: Some(file),
        })
    }

    /// Returns the writable byte slice covering the entire mapping.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.mmap.as_deref_mut().unwrap_or(&mut [])
    }

    /// Total mapped size in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.mmap.as_deref().map_or(0, <[u8]>::len)
    }

    /// Returns `true` when the mapping has zero length.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Seals the mapping read-only, applies `MADV_RANDOM`, and closes the underlying file descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`CpuMoeError::Io`] if changing memory protection to read-only fails.
    pub fn seal(self) -> Result<TempFileMmap, CpuMoeError> {
        let Some(mut_map) = self.mmap else {
            return Ok(TempFileMmap { mmap: None });
        };
        let ro_map = mut_map.make_read_only()?;
        if let Err(err) = ro_map.advise(Advice::Random) {
            let code = err.raw_os_error();
            if code != Some(libc::EINVAL) && code != Some(libc::ENOSYS) {
                return Err(err.into());
            }
        }
        // Dropping `self._file` closes the fd while the live `Mmap` VMA keeps the unlinked inode
        // alive until `TempFileMmap` is dropped (`munmap`).
        Ok(TempFileMmap { mmap: Some(ro_map) })
    }
}

/// Sealed read-only mapping backed by an anonymous unlinked disk file (`O_TMPFILE`).
///
/// The underlying mapping is page-aligned (`>= 4096` bytes). Dropping this handle unmaps the VMA
/// and immediately releases all backing disk blocks with zero filesystem cleanup needed.
#[derive(Default)]
pub struct TempFileMmap {
    mmap: Option<Mmap>,
}

impl TempFileMmap {
    /// Returns the mapped contents as a byte slice.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        self.mmap.as_deref().unwrap_or(&[])
    }

    /// Total mapped size in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.mmap.as_deref().map_or(0, <[u8]>::len)
    }

    /// Returns `true` when the mapping has zero length.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Deref for TempFileMmap {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_bytes()
    }
}

/// Returns available unprivileged free space in bytes on the filesystem containing `dir`
/// (or its nearest existing ancestor), or `None` if unavailable on this platform.
#[must_use]
pub fn fs_available_bytes(dir: &Path) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let mut probe = dir;
        while !probe.exists() {
            probe = probe.parent()?;
        }
        let c_path = CString::new(probe.as_os_str().as_bytes()).ok()?;
        let mut st = std::mem::MaybeUninit::<libc::statvfs>::uninit();
        // SAFETY: `c_path` is a valid NUL-terminated path and `st` is a valid out-pointer for `statvfs`.
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), st.as_mut_ptr()) };
        if rc != 0 {
            return None;
        }
        // SAFETY: `statvfs` returned 0, so `st` is fully initialized.
        let st = unsafe { st.assume_init() };
        let block_size = if st.f_frsize > 0 {
            st.f_frsize
        } else {
            st.f_bsize
        };
        st.f_bavail.checked_mul(block_size)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = dir;
        None
    }
}

fn open_unlinked_temp_file(dir: &Path) -> io::Result<File> {
    fs::create_dir_all(dir)?;

    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::fd::FromRawFd;
        use std::os::unix::ffi::OsStrExt;

        if let Ok(c_dir) = CString::new(dir.as_os_str().as_bytes()) {
            // SAFETY: `c_dir` is a valid NUL-terminated directory path; `O_TMPFILE | O_RDWR` takes
            // a mode argument (`0o600`) and returns either a fresh owned fd or `-1` with `errno`.
            let fd = unsafe {
                libc::open(
                    c_dir.as_ptr(),
                    libc::O_TMPFILE | libc::O_RDWR | libc::O_CLOEXEC,
                    0o600 as libc::c_uint,
                )
            };
            if fd >= 0 {
                // SAFETY: `fd` is a newly created owned file descriptor returned by `open(2)`.
                return Ok(unsafe { File::from_raw_fd(fd) });
            }
            let err = io::Error::last_os_error();
            let code = err.raw_os_error();
            if !matches!(
                code,
                Some(libc::EOPNOTSUPP | libc::EISDIR | libc::EINVAL | libc::ENOENT)
            ) {
                return Err(err);
            }
        }
    }

    open_and_unlink_fallback(dir)
}

fn open_and_unlink_fallback(dir: &Path) -> io::Result<File> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = FALLBACK_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".xedeek-cold-{pid}-{seq}.tmp"));
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => {
                // Unlink immediately so the inode vanishes on close or crash.
                let _ = fs::remove_file(&candidate);
                return Ok(file);
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "failed to allocate unique unlinked temporary file",
    ))
}

#[cfg(test)]
mod tests {
    use super::{fs_available_bytes, TempFileMmapWriter};

    #[test]
    fn tmpfile_mmap_roundtrips_and_leaves_zero_directory_entries() {
        let dir =
            std::env::temp_dir().join(format!("xedeek-tmpfile-mmap-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let payload: Vec<u8> = (0u32..4096)
            .flat_map(|v| v.wrapping_mul(2_654_435_761).to_le_bytes())
            .collect();
        let mut writer = TempFileMmapWriter::create(&dir, payload.len()).unwrap();
        assert_eq!(writer.len(), payload.len());
        assert!(!writer.is_empty());
        writer.as_mut_slice().copy_from_slice(&payload);

        let sealed = writer.seal().unwrap();
        assert_eq!(sealed.len(), payload.len());
        assert_eq!(sealed.as_bytes(), payload.as_slice());
        assert_eq!(&*sealed, payload.as_slice());
        assert_eq!(sealed.as_bytes().as_ptr() as usize % 64, 0);

        // Zero directory entries while live (unlinked inode).
        let live_entries = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(live_entries, 0);

        drop(sealed);
        // Zero directory entries after drop.
        let post_entries = std::fs::read_dir(&dir).unwrap().count();
        assert_eq!(post_entries, 0);

        let empty = TempFileMmapWriter::create(&dir, 0).unwrap().seal().unwrap();
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.as_bytes(), &[] as &[u8]);

        assert!(fs_available_bytes(&dir).unwrap_or(0) > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
