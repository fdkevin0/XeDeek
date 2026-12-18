//! Runtime contracts, deterministic sampling, and observability telemetry for XeDeek.
//!
//! Consolidates three tightly-coupled GPU-agnostic layers under `#![forbid(unsafe_code)]`:
//! - [`api`]: async [`api::InferenceEngine`] trait and request/metric DTOs.
//! - [`sampler`]: NaN-safe deterministic token sampling, penalties, top-k/top-p, JSON-schema
//!   constraints, and Leviathan speculative verification.
//! - [`telemetry`]: lock-free Prometheus metrics, host/GPU sysfs probes, embedded dashboard HTML,
//!   and rotating JSONL session logging.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

pub mod api;
pub mod sampler;
pub mod telemetry;
