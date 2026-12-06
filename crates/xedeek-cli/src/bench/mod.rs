//! Direct-engine (`xedeek bench`) and online concurrency (`xedeek bench serve`)
//! benchmarking suite.

pub mod engine_bench;
pub mod format;
pub mod provenance;
pub mod serve;
pub mod stats;

pub use engine_bench::{
    compute_decode_rate_and_tpot, run_bench, run_bench_with_memory_probe, BenchConfig, BenchReport,
    DecodeBenchPoint, PerTokenBytes, PrefillBenchPoint, WaterfallMs, BENCH_SCHEMA_VERSION,
};
pub use format::{
    format_bench_markdown, format_bench_serve_markdown, format_bench_serve_table,
    format_bench_table, format_op_profile_summary,
};
pub use provenance::{collect_bench_provenance, BenchProvenance};
pub use serve::{
    build_shared_system_prompt, build_user_prompt, parse_api_metrics_provenance, run_bench_serve,
    run_bench_serve_with_memory_probe, BenchServeConfig, BenchServeReport, BenchServeSummaryConfig,
    ServeProvenance, SpecSummary, BENCH_SERVE_SCHEMA_VERSION,
};
pub use stats::{
    percentile_sorted, salted_prompt_ids, BenchOutputFormat, CacheMode, MetricSummary,
    PeakMemoryMetrics, PeakMemoryMonitor, PeakMemoryTracker,
};
