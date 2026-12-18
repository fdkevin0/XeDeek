//! Systemd `sd_notify` helpers over Unix domain datagram sockets (`NOTIFY_SOCKET`).

use std::io;

fn send_notify(payload: &[u8]) -> io::Result<bool> {
    let Some(raw) = std::env::var_os("NOTIFY_SOCKET") else {
        return Ok(false);
    };
    if raw.is_empty() {
        return Ok(false);
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::net::UnixDatagram;

        let sock = UnixDatagram::unbound()?;
        let bytes = raw.as_bytes();
        #[cfg(target_os = "linux")]
        if let Some(name) = bytes.strip_prefix(b"@") {
            use std::os::linux::net::SocketAddrExt;
            let addr = std::os::unix::net::SocketAddr::from_abstract_name(name)?;
            sock.send_to_addr(payload, &addr)?;
            return Ok(true);
        }
        sock.send_to(payload, std::path::Path::new(&raw))?;
        Ok(true)
    }
    #[cfg(not(unix))]
    {
        let _ = payload;
        Ok(false)
    }
}

/// Sends `READY=1` to `$NOTIFY_SOCKET` (no-op if unset).
pub fn notify_ready() -> io::Result<bool> {
    send_notify(b"READY=1")
}

/// Sends `STOPPING=1` to `$NOTIFY_SOCKET` (no-op if unset).
pub fn notify_stopping() -> io::Result<bool> {
    send_notify(b"STOPPING=1")
}
