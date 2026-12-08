//! File rotation and cross-day pruning helpers for [`crate::telemetry::session_log::SessionLogger`].

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use time::OffsetDateTime;

/// Returns current UTC date formatted as `YYYY-MM-DD`.
#[must_use]
pub fn current_utc_date() -> String {
    let d = OffsetDateTime::now_utc().date();
    format!("{:04}-{:02}-{:02}", d.year(), u8::from(d.month()), d.day())
}

#[derive(Default)]
pub(crate) struct ActiveWriter {
    pub(crate) file: Option<File>,
    pub(crate) date: String,
    pub(crate) size: usize,
}

impl ActiveWriter {
    pub(crate) fn close(&mut self) {
        if let Some(mut f) = self.file.take() {
            let _ = f.flush();
        }
        self.size = 0;
    }

    pub(crate) fn open(&mut self, dir: &Path, date: &str) -> bool {
        self.close();
        let path = dir.join(format!("sessions-{date}.jsonl"));
        let Ok(file) = OpenOptions::new().create(true).append(true).open(&path) else {
            return false;
        };
        set_file_permissions_0600(&file);
        self.size = file.metadata().map_or(0, |m| m.len() as usize);
        date.clone_into(&mut self.date);
        self.file = Some(file);
        true
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct WriteOutcome {
    pub(crate) written: bool,
    pub(crate) rotated: bool,
}

pub(crate) fn write_record_to_disk(
    dir: &Path,
    max_bytes: usize,
    writer: &mut ActiveWriter,
    line: &str,
) -> WriteOutcome {
    let date = current_utc_date();
    if writer.file.is_none() || writer.date != date {
        if !writer.open(dir, &date) {
            return WriteOutcome::default();
        }
        prune_rotated_files(dir, &date, max_bytes);
    }

    let rotated = writer.size > 0
        && writer.size.saturating_add(line.len()) > max_bytes
        && rotate_files(dir, max_bytes, writer, &date);

    let mut written = false;
    if let Some(f) = writer.file.as_mut() {
        if f.write_all(line.as_bytes()).is_ok() && f.flush().is_ok() {
            writer.size = writer.size.saturating_add(line.len());
            written = true;
        }
    }
    WriteOutcome { written, rotated }
}

fn rotate_files(dir: &Path, max_bytes: usize, writer: &mut ActiveWriter, date: &str) -> bool {
    writer.close();
    let base_name = format!("sessions-{date}.jsonl");
    let base_prefix = format!("{base_name}.");
    let base_path = dir.join(&base_name);

    let mut suffixes: Vec<u32> = fs::read_dir(dir)
        .ok()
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

pub(crate) fn prune_rotated_files(dir: &Path, active_date: &str, max_bytes: usize) {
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
                if date == active_date {
                    return None;
                }
                0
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

pub(crate) fn set_dir_permissions_0700(dir: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    let _ = dir;
}

fn set_file_permissions_0600(file: &File) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    let _ = file;
}
