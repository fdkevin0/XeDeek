//! Offline `.zebin` ELF extraction, kernel unit manifest, `XZBP` v2 archive, `XZFB` fat-binary
//! trailer, and 3-tier deterministic discovery.
//!
//! Strict internal DAG (zero cycles): `unit` <- `zebin_pack` <- `fat_binary` <- `discovery`.

pub(crate) mod arch_spec;
pub(crate) mod device_select;
pub(crate) mod discovery;
pub(crate) mod fat_binary;
pub(crate) mod hazard;
pub(crate) mod pod_abi;
pub(crate) mod unit;
pub(crate) mod zebin;
pub(crate) mod zebin_pack;
