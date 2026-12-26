//! Daemon lifecycle state machine, per-model sessions, UDS control plane, and internal runner protocol.

pub mod control_routes;
pub mod lifecycle;
pub mod runner_proto;
pub mod session;
pub(crate) mod vision;

pub use control_routes::{UdsHttpClient, UdsNdjsonStream};
