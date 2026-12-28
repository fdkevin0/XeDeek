//! Model-family inference runners and shared causal/MoE/NVMe/loader primitives.

pub(crate) mod causal;
pub mod cpu_ref;
#[cfg(test)]
pub(crate) mod offline_harness;

pub mod compiled;
