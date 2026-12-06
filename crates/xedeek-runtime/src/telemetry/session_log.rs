//! Opt-in asynchronous rotating JSONL session logger (`0700`/`0600` permissions,
//! UTC daily files, bounded 256-line drop-newest queue).

use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use time::format_description::well_known::Rfc3339;
use time::OffsetDateTime;

pub use crate::telemetry::log_rotation::current_utc_date;
use crate::telemetry::log_rotation::{
    set_dir_permissions_0700, write_record_to_disk, ActiveWriter,
};

/// Formats a Unix epoch timestamp (seconds) in UTC RFC-3339 / ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).
#[must_use]
pub fn format_utc_rfc3339(unix_secs: u64) -> String {
    i64::try_from(unix_secs)
        .ok()
        .and_then(|ts| OffsetDateTime::from_unix_timestamp(ts).ok())
        .and_then(|dt| dt.format(&Rfc3339).ok())
        .unwrap_or_else(|| "1970-01-01T00:00:00Z".to_owned())
}

/// Returns current UTC timestamp formatted in RFC-3339 / ISO-8601 (`...Z`).
#[must_use]
pub fn timestamp_iso8601_utc() -> String {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .unwrap_or_else(|_| "1970-01-01T00:00:00Z".to_owned())
}

/// Typed forensic JSONL session log record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRecord {
    /// Completion ID (`chatcmpl-...`).
    pub req_id: String,
    /// UTC RFC-3339 timestamp.
    pub ts: String,
    /// Client IP address or `"-"`.
    pub client_ip: String,
    /// Served model identifier.
    pub model: String,
    /// Whether the request streamed SSE chunks.
    pub stream: bool,
    /// Raw incoming OpenAI request JSON.
    pub request: Value,
    /// Structured assistant response payload.
    pub response: Value,
    /// Prefix cache LCP / splice / checkpoint forensics.
    pub cache_debug: Value,
    /// Request latency and speculative efficiency metrics.
    pub metrics: Value,
}

#[derive(Debug)]
struct WriterQueue {
    lines: VecDeque<String>,
    writing: bool,
    stop: bool,
}

struct SharedLogger {
    dir: PathBuf,
    max_bytes: usize,
    queue: Mutex<WriterQueue>,
    cv_work: Condvar,
    cv_flushed: Condvar,
    dropped: AtomicU64,
    written: AtomicU64,
    rotations: AtomicU64,
}

/// Opt-in asynchronous rotating JSONL session logger.
///
/// Disabled (pure no-op) when `dir` is empty or `max_bytes == 0`. Uses a single
/// background writer thread with a bounded 256-entry queue (drop-newest when full)
/// so HTTP/GPU execution never blocks on disk I/O.
pub struct SessionLogger {
    enabled: bool,
    dir: PathBuf,
    max_bytes: usize,
    shared: Option<Arc<SharedLogger>>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for SessionLogger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionLogger")
            .field("enabled", &self.enabled)
            .field("dir", &self.dir)
            .field("max_bytes", &self.max_bytes)
            .finish_non_exhaustive()
    }
}

impl SessionLogger {
    /// Maximum buffered JSONL lines before drop-newest backpressure engages.
    pub const MAX_QUEUE_SIZE: usize = 256;

    /// Creates a new [`SessionLogger`]. Passing an empty path or `0` disables logging.
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>, max_bytes: usize) -> Self {
        let dir = dir.into();
        if dir.as_os_str().is_empty() || max_bytes == 0 {
            return Self::disabled();
        }
        if let Err(err) = fs::create_dir_all(&dir) {
            tracing::warn!(dir = %dir.display(), error = %err, "failed to create session log directory");
            return Self::disabled();
        }
        set_dir_permissions_0700(&dir);

        let shared = Arc::new(SharedLogger {
            dir: dir.clone(),
            max_bytes,
            queue: Mutex::new(WriterQueue {
                lines: VecDeque::new(),
                writing: false,
                stop: false,
            }),
            cv_work: Condvar::new(),
            cv_flushed: Condvar::new(),
            dropped: AtomicU64::new(0),
            written: AtomicU64::new(0),
            rotations: AtomicU64::new(0),
        });
        let bg = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("xedeek-session-log".into())
            .spawn(move || writer_loop(&bg))
            .ok();

        let enabled = worker.is_some();
        Self {
            enabled,
            dir,
            max_bytes,
            shared: enabled.then_some(shared),
            worker,
        }
    }

    /// Returns a disabled no-op [`SessionLogger`].
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            dir: PathBuf::new(),
            max_bytes: 0,
            shared: None,
            worker: None,
        }
    }

    /// Returns `true` if logging is active.
    #[must_use]
    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    /// Returns the configured log directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Returns the per-file rotation cap in bytes.
    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Number of JSONL records dropped due to queue overflow.
    #[must_use]
    pub fn dropped_count(&self) -> u64 {
        self.shared
            .as_ref()
            .map_or(0, |s| s.dropped.load(Ordering::Relaxed))
    }

    /// Number of JSONL records persisted to disk.
    #[must_use]
    pub fn written_count(&self) -> u64 {
        self.shared
            .as_ref()
            .map_or(0, |s| s.written.load(Ordering::Relaxed))
    }

    /// Number of size-cap file rotations performed.
    #[must_use]
    pub fn rotation_count(&self) -> u64 {
        self.shared
            .as_ref()
            .map_or(0, |s| s.rotations.load(Ordering::Relaxed))
    }

    /// Enqueues a raw JSONL line (appending `'\n'` if missing).
    pub fn enqueue(&self, mut line: String) -> bool {
        let Some(shared) = &self.shared else {
            return false;
        };
        if !line.ends_with('\n') {
            line.push('\n');
        }
        let mut q = shared
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if q.stop || q.lines.len() >= Self::MAX_QUEUE_SIZE {
            shared.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        q.lines.push_back(line);
        shared.cv_work.notify_one();
        true
    }

    /// Serializes and enqueues a [`SessionRecord`] or arbitrary JSON value.
    pub fn log_value(&self, record: &impl Serialize) -> bool {
        if !self.enabled {
            return false;
        }
        match serde_json::to_string(record) {
            Ok(s) => self.enqueue(s),
            Err(err) => {
                tracing::warn!(error = %err, "failed to serialize session log record");
                false
            }
        }
    }

    /// Blocks until all currently queued records are written to disk.
    pub fn flush(&self) {
        let Some(shared) = &self.shared else {
            return;
        };
        let mut q = shared
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !q.lines.is_empty() || q.writing {
            q = shared
                .cv_flushed
                .wait(q)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

impl Drop for SessionLogger {
    fn drop(&mut self) {
        if let Some(shared) = &self.shared {
            {
                let mut q = shared
                    .queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                q.stop = true;
                shared.cv_work.notify_one();
            }
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
        }
    }
}

fn writer_loop(shared: &SharedLogger) {
    let mut writer = ActiveWriter::new();
    loop {
        let line = {
            let mut q = shared
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while q.lines.is_empty() && !q.stop {
                q.writing = false;
                shared.cv_flushed.notify_all();
                q = shared
                    .cv_work
                    .wait(q)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if q.lines.is_empty() && q.stop {
                q.writing = false;
                shared.cv_flushed.notify_all();
                break;
            }
            q.writing = true;
            q.lines.pop_front()
        };

        if let Some(line) = line {
            let outcome = write_record_to_disk(&shared.dir, shared.max_bytes, &mut writer, &line);
            if outcome.rotated {
                shared.rotations.fetch_add(1, Ordering::Relaxed);
            }
            if outcome.written {
                shared.written.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    writer.close();
}
