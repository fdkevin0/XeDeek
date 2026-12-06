//! Systemd `sd_notify` helpers powered by the pure-Rust `sd-notify` crate.

use std::io;

use sd_notify::NotifyState;

/// Sends `READY=1` to `$NOTIFY_SOCKET` via `sd-notify` (no-op if unset).
pub fn notify_ready() -> io::Result<bool> {
    if std::env::var_os("NOTIFY_SOCKET").is_none() {
        return Ok(false);
    }
    sd_notify::notify(false, &[NotifyState::Ready])?;
    Ok(true)
}

/// Sends `STOPPING=1` to `$NOTIFY_SOCKET` via `sd-notify` (no-op if unset).
pub fn notify_stopping() -> io::Result<bool> {
    if std::env::var_os("NOTIFY_SOCKET").is_none() {
        return Ok(false);
    }
    sd_notify::notify(false, &[NotifyState::Stopping])?;
    Ok(true)
}
