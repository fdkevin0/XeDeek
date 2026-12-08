//! Model-family inference runners and shared causal/MoE/L2/loader primitives.

pub(crate) mod causal;
pub(crate) mod hybrid_moe_exec;
pub(crate) mod l2_cache;
pub(crate) mod loader;

pub mod gpt_oss;
pub mod hybrid_moe;
pub mod inkling;
pub mod mla_moe;
pub mod qwen38_dense;
pub mod qwen3_dense;
