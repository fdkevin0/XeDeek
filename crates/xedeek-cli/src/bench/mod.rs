//! Direct-engine (`xedeek bench`) and online concurrency (`xedeek bench serve`)
//! benchmarking suite.

pub mod engine_bench;
pub mod format;
pub mod provenance;
pub mod serve;
pub mod stats;

pub use engine_bench::{run_bench, BenchConfig, BENCH_SCHEMA_VERSION};
pub use format::{
    format_bench_markdown, format_bench_serve_markdown, format_bench_serve_table,
    format_bench_table, format_op_profile_summary,
};
pub use provenance::collect_bench_provenance;
pub use serve::{
    run_bench_serve, run_bench_serve_with_memory_probe, BenchServeConfig,
    BENCH_SERVE_SCHEMA_VERSION,
};
pub use stats::{BenchOutputFormat, CacheMode};
