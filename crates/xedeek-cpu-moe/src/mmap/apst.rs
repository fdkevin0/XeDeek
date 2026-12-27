//! Idle-aware NVMe APST keepalive worker (`O_DIRECT` 4 KiB read probe).
//!
//! Prevents NVMe drives from dropping into deep Autonomous Power State Transition (APST)
//! low-power states during bursty generation pauses while suppressing probes whenever real
//! NVMe I/O has recently occurred on the shared activity tracker.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::direct_io::{open_direct_read, pread_at_least, AlignedDmaPool, DIRECT_IO_ALIGN};
use crate::error::CpuMoeError;

/// Default NVMe APST keepalive probe interval (`500 ms`).
pub const APST_DEFAULT_INTERVAL_MS: u64 = 500;

/// Configuration for [`NvmeApstKeepalive`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApstKeepaliveConfig {
    /// Whether the background keepalive thread is enabled.
    pub enabled: bool,
    /// Idle threshold and probe cadence in milliseconds (`0` disables keepalive).
    pub interval_ms: u64,
}

impl Default for ApstKeepaliveConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            interval_ms: APST_DEFAULT_INTERVAL_MS,
        }
    }
}

/// Returns a positive monotonic millisecond timestamp (`>= 1`) so `0` unambiguously means "no I/O yet".
#[inline]
pub(crate) fn monotonic_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let elapsed = EPOCH.get_or_init(Instant::now).elapsed().as_millis();
    u64::try_from(elapsed).unwrap_or(u64::MAX).saturating_add(1)
}

/// Allocates a shared monotonic-millisecond NVMe I/O activity tracker (`0` = no I/O yet).
#[must_use]
pub fn new_io_activity_tracker() -> Arc<AtomicU64> {
    Arc::new(AtomicU64::new(0))
}

/// Records an NVMe I/O event on `tracker` if attached, keeping the timestamp monotonic.
#[inline]
pub(crate) fn touch_io_activity(tracker: Option<&Arc<AtomicU64>>) {
    if let Some(atom) = tracker {
        atom.fetch_max(monotonic_ms(), Ordering::AcqRel);
    }
}

/// Background NVMe APST keepalive worker issuing 4 KiB `O_DIRECT` reads only when idle.
///
/// Dropping this handle signals the worker's condition variable and joins it deterministically.
pub struct NvmeApstKeepalive {
    stop: Arc<(Mutex<bool>, Condvar)>,
    pings: Arc<AtomicU64>,
    handle: Option<JoinHandle<()>>,
}

impl NvmeApstKeepalive {
    /// Spawns a background APST keepalive thread probing `probe_path` every `cfg.interval_ms`.
    ///
    /// Returns `Ok(None)` without touching `probe_path` when `!cfg.enabled` or `cfg.interval_ms == 0`.
    /// If `probe_path` does not exist yet, creates a 4 KiB zero-filled probe file first; existing
    /// files are opened read-only (`O_DIRECT` with `tmpfs` `EINVAL` fallback) and must be at least
    /// `4096` bytes long.
    pub fn spawn(
        probe_path: &Path,
        cfg: ApstKeepaliveConfig,
        last_io_ms: Arc<AtomicU64>,
    ) -> Result<Option<Self>, CpuMoeError> {
        if !cfg.enabled || cfg.interval_ms == 0 {
            return Ok(None);
        }
        let file = open_or_create_probe_file(probe_path)?;
        let mut bounce = AlignedDmaPool::new(DIRECT_IO_ALIGN)?;
        Self::spawn_with_ping(cfg, last_io_ms, monotonic_ms(), move || {
            pread_at_least(
                &file,
                0,
                bounce.slot_mut(0, DIRECT_IO_ALIGN),
                DIRECT_IO_ALIGN,
            )
        })
    }

    fn spawn_with_ping<F>(
        cfg: ApstKeepaliveConfig,
        last_io_ms: Arc<AtomicU64>,
        initial_last_ping_ms: u64,
        mut ping: F,
    ) -> Result<Option<Self>, CpuMoeError>
    where
        F: FnMut() -> io::Result<()> + Send + 'static,
    {
        if !cfg.enabled || cfg.interval_ms == 0 {
            return Ok(None);
        }
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let pings = Arc::new(AtomicU64::new(0));
        let stop_bg = Arc::clone(&stop);
        let pings_bg = Arc::clone(&pings);
        let interval_ms = cfg.interval_ms;

        let handle = thread::Builder::new()
            .name("xedeek-apst".to_owned())
            .spawn(move || {
                let mut last_ping_ms = initial_last_ping_ms;
                let mut stopped = stop_bg
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                while !*stopped {
                    let now = monotonic_ms();
                    if Self::tick_if_due_at(now, &last_io_ms, &mut last_ping_ms, interval_ms) {
                        drop(stopped);
                        if ping().is_ok() {
                            pings_bg.fetch_add(1, Ordering::AcqRel);
                        }
                        stopped = stop_bg
                            .0
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if *stopped {
                            break;
                        }
                    }
                    let last_activity = last_io_ms.load(Ordering::Acquire).max(last_ping_ms);
                    let elapsed = monotonic_ms().saturating_sub(last_activity);
                    let wait_ms = interval_ms.saturating_sub(elapsed).max(1);
                    let (guard, _) = stop_bg
                        .1
                        .wait_timeout(stopped, Duration::from_millis(wait_ms))
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    stopped = guard;
                }
            })?;

        Ok(Some(Self {
            stop,
            pings,
            handle: Some(handle),
        }))
    }

    /// Pure deterministic due-check for keepalive probing at timestamp `now_ms`.
    ///
    /// Returns `true` and advances `*last_ping_ms = now_ms` only when `interval_ms > 0`,
    /// `now_ms.saturating_sub(last_io) >= interval_ms`, and
    /// `now_ms.saturating_sub(*last_ping_ms) >= interval_ms`.
    #[must_use]
    pub fn tick_if_due_at(
        now_ms: u64,
        last_io_ms: &AtomicU64,
        last_ping_ms: &mut u64,
        interval_ms: u64,
    ) -> bool {
        if interval_ms == 0 {
            return false;
        }
        let last_io = last_io_ms.load(Ordering::Acquire);
        if now_ms.saturating_sub(last_io) < interval_ms {
            return false;
        }
        if now_ms.saturating_sub(*last_ping_ms) < interval_ms {
            return false;
        }
        *last_ping_ms = now_ms;
        true
    }

    /// Total number of successful keepalive probes executed by this worker.
    #[must_use]
    pub fn ping_count(&self) -> u64 {
        self.pings.load(Ordering::Acquire)
    }
}

impl Drop for NvmeApstKeepalive {
    fn drop(&mut self) {
        let mut stopped = self
            .stop
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *stopped = true;
        self.stop.1.notify_all();
        drop(stopped);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn open_or_create_probe_file(probe_path: &Path) -> Result<File, CpuMoeError> {
    if !probe_path.exists() {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(probe_path)
        {
            Ok(mut f) => {
                f.write_all(&[0u8; DIRECT_IO_ALIGN])?;
                f.flush()?;
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err.into()),
        }
    }
    let (file, _) = open_direct_read(probe_path)?;
    let len = file.metadata()?.len();
    if len < DIRECT_IO_ALIGN as u64 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "APST probe file {} shorter than {DIRECT_IO_ALIGN} bytes ({len})",
                probe_path.display()
            ),
        )
        .into());
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> (PathBuf, TempDirGuard) {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "xedeek_apst_test_{tag}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        (dir.clone(), TempDirGuard(dir))
    }

    fn wait_for_signal(signal: &(Mutex<u64>, Condvar), min_count: u64) -> u64 {
        let guard = signal
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (guard, _) = signal
            .1
            .wait_timeout_while(guard, Duration::from_secs(5), |c| *c < min_count)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard
    }

    #[test]
    fn tick_if_due_at_suppresses_on_recent_io_and_fires_when_idle() {
        let last_io = new_io_activity_tracker();
        let mut last_ping = 0u64;

        assert!(!NvmeApstKeepalive::tick_if_due_at(
            100,
            &last_io,
            &mut last_ping,
            0
        ));
        assert!(!NvmeApstKeepalive::tick_if_due_at(
            499,
            &last_io,
            &mut last_ping,
            500
        ));
        assert!(NvmeApstKeepalive::tick_if_due_at(
            500,
            &last_io,
            &mut last_ping,
            500
        ));
        assert_eq!(last_ping, 500);

        // Within interval of the previous ping -> suppressed.
        assert!(!NvmeApstKeepalive::tick_if_due_at(
            999,
            &last_io,
            &mut last_ping,
            500
        ));

        // Real NVMe I/O at t=900 suppresses ping at t=1000..1399, then fires at t=1400.
        last_io.store(900, Ordering::Release);
        assert!(!NvmeApstKeepalive::tick_if_due_at(
            1000,
            &last_io,
            &mut last_ping,
            500
        ));
        assert!(!NvmeApstKeepalive::tick_if_due_at(
            1399,
            &last_io,
            &mut last_ping,
            500
        ));
        assert!(NvmeApstKeepalive::tick_if_due_at(
            1400,
            &last_io,
            &mut last_ping,
            500
        ));
        assert_eq!(last_ping, 1400);

        // Concurrent I/O timestamp ahead of `now_ms` saturates to 0 elapsed -> suppressed.
        last_io.store(2000, Ordering::Release);
        assert!(!NvmeApstKeepalive::tick_if_due_at(
            1950,
            &last_io,
            &mut last_ping,
            500
        ));
    }

    #[test]
    fn background_worker_fires_ping_and_drops_cleanly_without_sleep() {
        let last_io = new_io_activity_tracker();
        let signal = Arc::new((Mutex::new(0u64), Condvar::new()));
        let signal_bg = Arc::clone(&signal);
        let cfg = ApstKeepaliveConfig {
            enabled: true,
            interval_ms: 1,
        };

        // Start `initial_last_ping_ms = 0` after ensuring `monotonic_ms() >= 1` or letting 1ms condvar fire.
        let keepalive = NvmeApstKeepalive::spawn_with_ping(cfg, last_io, 0, move || {
            let mut count = signal_bg
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *count += 1;
            signal_bg.1.notify_all();
            Ok(())
        })
        .expect("spawn_with_ping")
        .expect("enabled keepalive");

        let observed = wait_for_signal(&signal, 1);
        assert!(observed >= 1);
        drop(keepalive);
    }

    #[test]
    fn spawn_handles_disabled_probe_creation_and_short_file_rejection() {
        let (dir, _guard) = make_temp_dir("spawn");
        let tracker = new_io_activity_tracker();
        let probe = dir.join(".xedeek_apst_probe");

        assert!(NvmeApstKeepalive::spawn(
            &probe,
            ApstKeepaliveConfig::default(),
            Arc::clone(&tracker)
        )
        .expect("disabled")
        .is_none());
        assert!(!probe.exists());

        assert!(NvmeApstKeepalive::spawn(
            &probe,
            ApstKeepaliveConfig {
                enabled: true,
                interval_ms: 0,
            },
            Arc::clone(&tracker),
        )
        .expect("zero interval")
        .is_none());

        let active = NvmeApstKeepalive::spawn(
            &probe,
            ApstKeepaliveConfig {
                enabled: true,
                interval_ms: 500,
            },
            Arc::clone(&tracker),
        )
        .expect("spawn probe")
        .expect("active keepalive");
        assert_eq!(fs::metadata(&probe).expect("probe meta").len(), 4096);
        assert_eq!(active.ping_count(), 0);
        drop(active);

        let short = dir.join("short.bin");
        fs::write(&short, [0u8; 512]).expect("write short");
        assert!(NvmeApstKeepalive::spawn(
            &short,
            ApstKeepaliveConfig {
                enabled: true,
                interval_ms: 500,
            },
            tracker,
        )
        .is_err());
    }
}
