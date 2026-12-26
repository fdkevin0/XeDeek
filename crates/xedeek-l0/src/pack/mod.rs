//! Offline `.zebin` ELF extraction, kernel unit manifest, `XZBP` v2 archive, `XZFB` fat-binary
//! trailer, and 3-tier deterministic discovery.
//!
//! Strict internal DAG (zero cycles): `unit` <- `zebin_pack` <- `fat_binary` <- `discovery`.

pub mod discovery;
pub mod fat_binary;
pub mod pod_abi;
pub mod unit;
pub mod zebin;
pub mod zebin_pack;
