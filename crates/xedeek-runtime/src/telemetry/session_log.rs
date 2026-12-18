//! Opt-in asynchronous rotating JSONL session logger (`0700`/`0600` permissions,
//! UTC daily files, bounded 256-line drop-newest channel).

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Converts days since Unix epoch (`1970-01-01`) to proleptic Gregorian `(year, month, day)`.
const fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + if m <= 2 { 1 } else { 0 }, m as u32, d as u32)
}

fn unix_now() -> (u64, u32) {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or((0, 0), |d| (d.as_secs(), d.subsec_nanos()))
}

/// Returns current UTC date formatted as `YYYY-MM-DD`.
#[must_use]
pub fn current_utc_date() -> String {
    let (secs, _) = unix_now();
    let (year, month, day) = civil_from_days((secs / 86_400) as i64);
    format!("{year:04}-{month:02}-{day:02}")
}

/// Formats a Unix epoch timestamp (seconds) in UTC RFC-3339 / ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).
#[must_use]
pub fn format_utc_rfc3339(unix_secs: u64) -> String {
    let Ok(days) = i64::try_from(unix_secs / 86_400) else {
        return "1970-01-01T00:00:00Z".to_owned();
    };
    let rem = unix_secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    let (hour, min, sec) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Returns current UTC timestamp formatted in RFC-3339 / ISO-8601 (`...Z`).
#[must_use]
pub fn timestamp_iso8601_utc() -> String {
    let (secs, nanos) = unix_now();
    if nanos == 0 {
        format_utc_rfc3339(secs)
    } else {
        let rem = secs % 86_400;
        let (year, month, day) = civil_from_days((secs / 86_400) as i64);
        let (hour, min, sec) = (rem / 3600, (rem % 3600) / 60, rem % 60);
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{nanos:09}Z")
    }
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

enum LogMsg {
    Line(String),
    Flush(mpsc::SyncSender<()>),
}

#[derive(Default)]
struct LogStats {
    dropped: AtomicU64,
    written: AtomicU64,
    rotations: AtomicU64,
}

/// Opt-in asynchronous rotating JSONL session logger.
///
/// Disabled (pure no-op) when `dir` is empty or `max_bytes == 0`. Uses a single
/// background writer thread with a bounded 256-entry channel (drop-newest when full)
/// so HTTP/GPU execution never blocks on disk I/O.
pub struct SessionLogger {
    dir: PathBuf,
    max_bytes: usize,
    tx: Option<mpsc::SyncSender<LogMsg>>,
    stats: Arc<LogStats>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for SessionLogger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionLogger")
            .field("enabled", &self.enabled())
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
        set_mode(&dir, 0o700);

        let stats = Arc::new(LogStats::default());
        let (tx, rx) = mpsc::sync_channel(Self::MAX_QUEUE_SIZE);
        let (bg_dir, bg_stats) = (dir.clone(), Arc::clone(&stats));
        let worker = thread::Builder::new()
            .name("xedeek-session-log".into())
            .spawn(move || writer_loop(&bg_dir, max_bytes, rx, &bg_stats))
            .ok();
        let enabled = worker.is_some();
        Self {
            dir,
            max_bytes,
            tx: enabled.then_some(tx),
            stats,
            worker,
        }
    }

    /// Returns a disabled no-op [`SessionLogger`].
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            dir: PathBuf::new(),
            max_bytes: 0,
            tx: None,
            stats: Arc::new(LogStats::default()),
            worker: None,
        }
    }

    /// Returns `true` if logging is active.
    #[must_use]
    pub const fn enabled(&self) -> bool {
        self.tx.is_some()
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
        self.stats.dropped.load(Ordering::Relaxed)
    }

    /// Number of JSONL records persisted to disk.
    #[must_use]
    pub fn written_count(&self) -> u64 {
        self.stats.written.load(Ordering::Relaxed)
    }

    /// Number of size-cap file rotations performed.
    #[must_use]
    pub fn rotation_count(&self) -> u64 {
        self.stats.rotations.load(Ordering::Relaxed)
    }

    /// Enqueues a raw JSONL line (appending `'\n'` if missing).
    pub fn enqueue(&self, mut line: String) -> bool {
        let Some(tx) = &self.tx else {
            return false;
        };
        if !line.ends_with('\n') {
            line.push('\n');
        }
        if tx.try_send(LogMsg::Line(line)).is_ok() {
            true
        } else {
            self.stats.dropped.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Serializes and enqueues a [`SessionRecord`] or arbitrary JSON value.
    pub fn log_value(&self, record: &impl Serialize) -> bool {
        if !self.enabled() {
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
        let Some(tx) = &self.tx else {
            return;
        };
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        if tx.send(LogMsg::Flush(ack_tx)).is_ok() {
            let _ = ack_rx.recv();
        }
    }
}

impl Drop for SessionLogger {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Default)]
struct ActiveWriter {
    file: Option<File>,
    date: String,
    size: usize,
}

impl ActiveWriter {
    fn close(&mut self) {
        if let Some(mut f) = self.file.take() {
            let _ = f.flush();
        }
        self.size = 0;
    }

    fn open(&mut self, dir: &Path, date: &str) -> bool {
        self.close();
        let path = dir.join(format!("sessions-{date}.jsonl"));
        let Ok(file) = OpenOptions::new().create(true).append(true).open(&path) else {
            return false;
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
        }
        self.size = file.metadata().map_or(0, |m| m.len() as usize);
        date.clone_into(&mut self.date);
        self.file = Some(file);
        true
    }
}

fn writer_loop(dir: &Path, max_bytes: usize, rx: mpsc::Receiver<LogMsg>, stats: &LogStats) {
    let mut writer = ActiveWriter::default();
    for msg in rx {
        match msg {
            LogMsg::Flush(ack) => {
                let _ = ack.send(());
            }
            LogMsg::Line(line) => {
                let date = current_utc_date();
                if writer.file.is_none() || writer.date != date {
                    if !writer.open(dir, &date) {
                        continue;
                    }
                    prune_rotated_files(dir, &date, max_bytes);
                }
                if writer.size > 0
                    && writer.size.saturating_add(line.len()) > max_bytes
                    && rotate_files(dir, max_bytes, &mut writer, &date)
                {
                    stats.rotations.fetch_add(1, Ordering::Relaxed);
                }
                if let Some(f) = writer.file.as_mut() {
                    if f.write_all(line.as_bytes()).is_ok() && f.flush().is_ok() {
                        writer.size = writer.size.saturating_add(line.len());
                        stats.written.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    }
    writer.close();
}

fn rotate_files(dir: &Path, max_bytes: usize, writer: &mut ActiveWriter, date: &str) -> bool {
    writer.close();
    let base_name = format!("sessions-{date}.jsonl");
    let base_prefix = format!("{base_name}.");
    let base_path = dir.join(&base_name);

    let mut suffixes: Vec<u32> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            e.file_name()
                .to_string_lossy()
                .strip_prefix(&base_prefix)?
                .parse::<u32>()
                .ok()
                .filter(|&n| n > 0)
        })
        .collect();
    suffixes.sort_unstable_by(|a, b| b.cmp(a));
    for k in suffixes {
        let _ = fs::rename(
            dir.join(format!("{base_prefix}{k}")),
            dir.join(format!("{base_prefix}{}", k.saturating_add(1))),
        );
    }
    let rotated =
        base_path.exists() && fs::rename(&base_path, dir.join(format!("{base_prefix}1"))).is_ok();
    prune_rotated_files(dir, date, max_bytes);
    let _ = writer.open(dir, date);
    rotated
}

fn prune_rotated_files(dir: &Path, active_date: &str, max_bytes: usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut rotated: Vec<(PathBuf, String, u32, String, usize)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_file() {
                return None;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let (date, rest) = name.strip_prefix("sessions-")?.split_once(".jsonl")?;
            if date.is_empty() {
                return None;
            }
            let suffix = if rest.is_empty() {
                (date != active_date).then_some(0)?
            } else {
                rest.strip_prefix('.')?
                    .parse::<u32>()
                    .ok()
                    .filter(|&n| n > 0)?
            };
            let size = entry.metadata().map_or(0, |m| m.len() as usize);
            Some((path, date.to_owned(), suffix, name, size))
        })
        .collect();

    rotated.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| b.3.cmp(&a.3))
    });

    let mut kept = 0usize;
    for (path, _, _, _, size) in rotated {
        if kept.saturating_add(size) <= max_bytes {
            kept = kept.saturating_add(size);
        } else {
            let _ = fs::remove_file(path);
        }
    }
}

fn set_mode(path: &Path, mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
    }
    #[cfg(not(unix))]
    let _ = (path, mode);
}
