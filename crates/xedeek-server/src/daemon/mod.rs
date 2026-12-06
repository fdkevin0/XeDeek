//! Daemon lifecycle state machine, per-model sessions, UDS control plane, and internal runner protocol.

pub mod control_routes;
pub mod daemon_state;
pub mod lifecycle;
pub mod runner_proto;
pub mod session;
