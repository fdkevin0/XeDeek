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

pub(crate) struct ActiveWriter {
    pub(crate) file: Option<File>,
    pub(crate) date: String,
    pub(crate) size: usize,
}

impl ActiveWriter {
    pub(crate) fn new() -> Self {
        Self {
            file: None,
            date: String::new(),
            size: 0,
        }
    }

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

    let mut rotated = false;
    if writer.size > 0 && writer.size.saturating_add(line.len()) > max_bytes {
        rotated = rotate_files(dir, max_bytes, writer, &date);
    }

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
            let name = e.file_name().to_string_lossy().into_owned();
            name.strip_prefix(&base_prefix)?
                .parse::<u32>()
                .ok()
                .filter(|&n| n > 0)
        })
        .collect();
    suffixes.sort_unstable_by(|a, b| b.cmp(a));
    for k in suffixes {
        let src = dir.join(format!("{base_prefix}{k}"));
        let dst = dir.join(format!("{base_prefix}{}", k.saturating_add(1)));
        let _ = fs::rename(src, dst);
    }
    let rotated = if base_path.exists() {
        let dst1 = dir.join(format!("{base_prefix}1"));
        fs::rename(&base_path, dst1).is_ok()
    } else {
        false
    };
    prune_rotated_files(dir, date, max_bytes);
    let _ = writer.open(dir, date);
    rotated
}

pub(crate) fn prune_rotated_files(dir: &Path, active_date: &str, max_bytes: usize) {
    struct Rotated {
        path: PathBuf,
        date: String,
        size: usize,
        suffix: u32,
        name: String,
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut rotated = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(after_prefix) = name.strip_prefix("sessions-") else {
            continue;
        };
        let Some((date, rest)) = after_prefix.split_once(".jsonl") else {
            continue;
        };
        if date.is_empty() {
            continue;
        }
        let suffix = if rest.is_empty() {
            if date == active_date {
                continue;
            }
            0
        } else if let Some(num_str) = rest.strip_prefix('.') {
            let Ok(n) = num_str.parse::<u32>() else {
                continue;
            };
            if n == 0 {
                continue;
            }
            n
        } else {
            continue;
        };
        let size = entry.metadata().map_or(0, |m| m.len() as usize);
        rotated.push(Rotated {
            path,
            date: date.to_owned(),
            size,
            suffix,
            name,
        });
    }

    rotated.sort_by(|a, b| {
        b.date
            .cmp(&a.date)
            .then_with(|| a.suffix.cmp(&b.suffix))
            .then_with(|| b.name.cmp(&a.name))
    });

    let mut kept = 0usize;
    for item in rotated {
        if kept.saturating_add(item.size) <= max_bytes {
            kept = kept.saturating_add(item.size);
        } else {
            let _ = fs::remove_file(item.path);
        }
    }
}

#[cfg(unix)]
pub(crate) fn set_dir_permissions_0700(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
}

#[cfg(not(unix))]
pub(crate) fn set_dir_permissions_0700(_dir: &Path) {}

#[cfg(unix)]
fn set_file_permissions_0600(file: &File) {
    use std::os::unix::fs::PermissionsExt;
    let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn set_file_permissions_0600(_file: &File) {}
