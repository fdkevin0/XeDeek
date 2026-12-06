//! Human-readable terminal tables and disclosure-ready GitHub Flavored Markdown formatters
//! for `xedeek bench`, `xedeek bench serve`, and `--profile-ops` GPU waterfalls.

use std::fmt::Write as _;

use xedeek_engine::OpProfileReport;
use xedeek_l0::D2dBandwidthReport;

use crate::bench::engine_bench::BenchReport;
use crate::bench::serve::BenchServeReport;

/// Formats a direct-engine [`BenchReport`] as an aligned terminal table.
#[must_use]
pub fn format_bench_table(report: &BenchReport) -> String {
    let mut out = String::with_capacity(1024);
    let prov = &report.provenance;
    let _ = writeln!(
        out,
        "XeDeek Bench (schema v{}) | model={} | cache={} | warmup={} | reps={} | load={:.1} ms",
        report.schema_version,
        report.model,
        report.cache_mode,
        report.warmup,
        report.repetitions,
        report.load_ms,
    );
    let gpu = prov.gpu_name.as_deref().unwrap_or("-");
    let driver = prov.gpu_driver.as_deref().unwrap_or("-");
    let family = prov.model_family.as_deref().unwrap_or("-");
    let _ = writeln!(
        out,
        "Host: CPU={} ({}P/{}L, {}) | RAM={:.1} GiB | GPU={} ({}) | family={} | max_ctx={}",
        prov.cpu_model,
        prov.cpu_physical_cores,
        prov.cpu_logical_cores,
        prov.cpu_isa,
        prov.host_ram_total_gib,
        gpu,
        driver,
        family,
        prov.max_ctx,
    );

    if !report.prefill.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "{:<12} {:>7} {:>7} {:>16} {:>18} {:>9} {:>9}",
            "PREFILL", "PROMPT", "CACHED", "PREFILL_MS", "TOK/S (MEAN±SD)", "P50", "P95"
        );
        let _ = writeln!(out, "{}", "-".repeat(86));
        for p in &report.prefill {
            let ms = format!(
                "{:.2}±{:.2}",
                p.prefill_ms_stats.mean, p.prefill_ms_stats.stddev
            );
            let tps = format!(
                "{:.1}±{:.1}",
                p.prefill_tok_s_stats.mean, p.prefill_tok_s_stats.stddev
            );
            let _ = writeln!(
                out,
                "{:<12} {:>7} {:>7} {:>16} {:>18} {:>9.1} {:>9.1}",
                p.label,
                p.prompt_tokens,
                p.cached_tokens,
                ms,
                tps,
                p.prefill_tok_s_stats.p50,
                p.prefill_tok_s_stats.p95,
            );
        }
    }

    if !report.decode.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "{:<14} {:>6} {:>5} {:>6} {:>9} {:>16} {:>8} {:>8} {:>8} {:>6} {:>6}",
            "DECODE",
            "DEPTH",
            "GEN",
            "CACHE",
            "TTFT_MS",
            "TOK/S (MEAN±SD)",
            "TPOT_MS",
            "ITL_P50",
            "ITL_P95",
            "ALPHA",
            "T/STP"
        );
        let _ = writeln!(out, "{}", "-".repeat(110));
        for d in &report.decode {
            let tps = format!(
                "{:.2}±{:.2}",
                d.decode_tok_s_stats.mean, d.decode_tok_s_stats.stddev
            );
            let _ = writeln!(
                out,
                "{:<14} {:>6} {:>5} {:>6} {:>9.2} {:>16} {:>8.2} {:>8.2} {:>8.2} {:>6.2} {:>6.2}",
                d.label,
                d.depth,
                d.generated_tokens,
                d.cached_tokens,
                d.ttft_ms,
                tps,
                d.tpot_ms,
                d.itl_p50_ms,
                d.itl_p95_ms,
                d.accept_rate,
                d.tokens_per_step,
            );
        }
    }

    if let Some(ref mem) = report.peak_memory {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "Peak Memory ({}): VRAM={:.2} GiB | GTT={:.2} GiB | RSS={:.2} GiB | Total={:.2} GiB (n={})",
            mem.source,
            mem.peak_drm_vram_gib,
            mem.peak_drm_gtt_gib,
            mem.peak_rss_gib,
            mem.peak_total_gib,
            mem.samples,
        );
    }
    out
}

/// Formats a direct-engine [`BenchReport`] as disclosure-ready GitHub Flavored Markdown
/// suitable for pasting directly into `docs/BENCHMARKS.md`.
#[must_use]
pub fn format_bench_markdown(report: &BenchReport) -> String {
    let mut out = String::with_capacity(1024);
    let prov = &report.provenance;
    let _ = writeln!(out, "### XeDeek Engine Benchmark — `{}`", report.model);
    let _ = writeln!(out);

    let gpu = prov.gpu_name.as_deref().unwrap_or("-");
    let driver = prov.gpu_driver.as_deref().unwrap_or("-");
    let family = prov.model_family.as_deref().unwrap_or("-");
    let kv_quant = prov.kv_quant.as_deref().unwrap_or("default");
    let spec = if prov.spec_enabled {
        prov.spec_k
            .map_or_else(|| "enabled".to_owned(), |k| format!("enabled (K={k})"))
    } else {
        "off".to_owned()
    };
    let git = prov
        .git_sha
        .as_deref()
        .map_or_else(String::new, |s| format!(" (`{s}`)"));

    let _ = writeln!(
        out,
        "- **XeDeek**: `v{}`{git} | **Timestamp**: `{}` | **Cache Mode**: `{}` | **Warmup/Reps**: `{}/{}`",
        prov.xedeek_version, prov.timestamp_utc, report.cache_mode, report.warmup, report.repetitions,
    );
    let _ = writeln!(
        out,
        "- **Hardware**: GPU `{gpu}` (driver `{driver}`) | CPU `{}` (`{}P/{}L`, `{}`) | RAM `{:.1} GiB`",
        prov.cpu_model, prov.cpu_physical_cores, prov.cpu_logical_cores, prov.cpu_isa, prov.host_ram_total_gib,
    );
    let _ = writeln!(
        out,
        "- **Model**: family `{family}` | `max_ctx={}` | `kv_quant={kv_quant}` | `spec={spec}` | `load={:.1} ms`",
        prov.max_ctx, report.load_ms,
    );

    if !report.prefill.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Test | Prompt | Cached | Prefill (ms) | Throughput (tok/s) | p50 (tok/s) | p95 (tok/s) |"
        );
        let _ = writeln!(out, "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |");
        for p in &report.prefill {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {:.2} ± {:.2} | {:.1} ± {:.1} | {:.1} | {:.1} |",
                p.label,
                p.prompt_tokens,
                p.cached_tokens,
                p.prefill_ms_stats.mean,
                p.prefill_ms_stats.stddev,
                p.prefill_tok_s_stats.mean,
                p.prefill_tok_s_stats.stddev,
                p.prefill_tok_s_stats.p50,
                p.prefill_tok_s_stats.p95,
            );
        }
    }

    if !report.decode.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Test | Depth | Gen | Cached | TTFT (ms) | Decode (tok/s) | TPOT (ms) | ITL p50/p95 (ms) | Spec alpha | Tok/step |"
        );
        let _ = writeln!(
            out,
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for d in &report.decode {
            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | {:.2} | {:.2} ± {:.2} | {:.2} | {:.2} / {:.2} | {:.2} | {:.2} |",
                d.label,
                d.depth,
                d.generated_tokens,
                d.cached_tokens,
                d.ttft_ms,
                d.decode_tok_s_stats.mean,
                d.decode_tok_s_stats.stddev,
                d.tpot_ms,
                d.itl_p50_ms,
                d.itl_p95_ms,
                d.accept_rate,
                d.tokens_per_step,
            );
        }
    }

    if let Some(ref mem) = report.peak_memory {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "- **Peak Memory (`{}`)**: VRAM `{:.2} GiB` | GTT `{:.2} GiB` | RSS `{:.2} GiB` | Total `{:.2} GiB`",
            mem.source,
            mem.peak_drm_vram_gib,
            mem.peak_drm_gtt_gib,
            mem.peak_rss_gib,
            mem.peak_total_gib,
        );
    }
    out
}

/// Formats an online [`BenchServeReport`] as an aligned terminal table.
#[must_use]
pub fn format_bench_serve_table(report: &BenchServeReport) -> String {
    let mut out = String::with_capacity(1024);
    let cfg = &report.config;
    let _ = writeln!(
        out,
        "XeDeek Serving Bench (schema v{}) | model={} | endpoint={}",
        report.schema_version, report.model, report.base_url,
    );
    let _ = writeln!(
        out,
        "Config : B={} | ISL={} | OSL={} | prompts={} | turns={} | warmup={} | ignore_eos={} | wall={:.2}s",
        cfg.concurrency,
        cfg.isl,
        cfg.osl,
        cfg.prompts,
        cfg.multi_turn,
        cfg.warmup,
        cfg.ignore_eos,
        report.total_wall_s,
    );
    let _ = writeln!(
        out,
        "Results: completed={} | failed={} | in_tok={} | out_tok={} | cached_tok={} ({:.1}%)",
        report.completed_requests,
        report.failed_requests,
        report.total_input_tokens,
        report.total_output_tokens,
        report.total_cached_tokens,
        report.prompt_cache_hit_pct,
    );
    let _ = writeln!(
        out,
        "Thruput: system_out={:.2} tok/s | system_in={:.2} tok/s | per_user={:.2} tok/s (p50={:.2}) | req/s={:.3}",
        report.system_output_tok_s,
        report.system_input_tok_s,
        report.per_user_decode_tok_s.mean,
        report.per_user_decode_tok_s.p50,
        report.request_throughput_req_s,
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:<10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "METRIC", "MEAN", "STDDEV", "P50", "P95", "P99"
    );
    let _ = writeln!(out, "{}", "-".repeat(66));
    for (name, m) in [
        ("TTFT (ms)", &report.ttft_ms),
        ("TPOT (ms)", &report.tpot_ms),
        ("ITL (ms)", &report.itl_ms),
        ("E2E (ms)", &report.e2e_ms),
    ] {
        let _ = writeln!(
            out,
            "{:<10} {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>10.2}",
            name, m.mean, m.stddev, m.p50, m.p95, m.p99,
        );
    }

    if let Some(ref spec) = report.speculative {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "Spec   : alpha={:.3} | avg_k={:.2} | tokens/step={:.2} (n={})",
            spec.accept_rate_mean, spec.avg_k_mean, spec.tokens_per_step_mean, spec.samples,
        );
    }
    if let Some(ref mem) = report.peak_memory {
        let _ = writeln!(
            out,
            "Memory : VRAM={:.2} GiB | GTT={:.2} GiB | RSS={:.2} GiB | Total={:.2} GiB ({})",
            mem.peak_drm_vram_gib,
            mem.peak_drm_gtt_gib,
            mem.peak_rss_gib,
            mem.peak_total_gib,
            mem.source,
        );
    }
    if !report.errors.is_empty() {
        let _ = writeln!(out, "Errors : {}", report.errors.len());
        for err in report.errors.iter().take(5) {
            let _ = writeln!(out, "  - {err}");
        }
    }
    out
}

/// Formats an online [`BenchServeReport`] as disclosure-ready GitHub Flavored Markdown.
#[must_use]
pub fn format_bench_serve_markdown(report: &BenchServeReport) -> String {
    let mut out = String::with_capacity(1024);
    let cfg = &report.config;
    let _ = writeln!(
        out,
        "### XeDeek Online Serving Benchmark — `{}` (B={})",
        report.model, cfg.concurrency
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **XeDeek**: `v{}` | **Timestamp**: `{}` | **Endpoint**: `{}` | **Workload**: `ISL={}`, `OSL={}`, `prompts={}`, `turns={}`, `ignore_eos={}`",
        report.xedeek_version,
        report.timestamp_utc,
        report.base_url,
        cfg.isl,
        cfg.osl,
        cfg.prompts,
        cfg.multi_turn,
        cfg.ignore_eos,
    );
    if let Some(ref prov) = report.server_provenance {
        let quant = prov.moe_quant.as_deref().unwrap_or("-");
        let max_ctx = prov
            .max_ctx
            .map_or_else(|| "-".to_owned(), |c| c.to_string());
        let spec = prov
            .dflash2_enabled
            .map_or("-", |on| if on { "on" } else { "off" });
        let _ = writeln!(
            out,
            "- **Server**: `max_ctx={max_ctx}` | `moe_quant={quant}` | `spec={spec}`",
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "| Metric | Mean | Stddev | p50 | p95 | p99 |");
    let _ = writeln!(out, "| :--- | ---: | ---: | ---: | ---: | ---: |");
    for (name, m) in [
        ("TTFT (ms)", &report.ttft_ms),
        ("TPOT (ms)", &report.tpot_ms),
        ("ITL (ms)", &report.itl_ms),
        ("E2E (ms)", &report.e2e_ms),
        ("Per-User Decode (tok/s)", &report.per_user_decode_tok_s),
    ] {
        let _ = writeln!(
            out,
            "| {name} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
            m.mean, m.stddev, m.p50, m.p95, m.p99,
        );
    }

    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| System Output (tok/s) | System Input (tok/s) | Req/s | Cache Hit (%) | Spec Alpha | Tok/step | Peak VRAM / GTT / RSS (GiB) |"
    );
    let _ = writeln!(out, "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    let (alpha_str, tps_str) = report.speculative.as_ref().map_or_else(
        || ("-".to_owned(), "-".to_owned()),
        |s| {
            (
                format!("{:.3}", s.accept_rate_mean),
                format!("{:.2}", s.tokens_per_step_mean),
            )
        },
    );
    let mem_str = report.peak_memory.as_ref().map_or_else(
        || "-".to_owned(),
        |m| {
            format!(
                "{:.2} / {:.2} / {:.2}",
                m.peak_drm_vram_gib, m.peak_drm_gtt_gib, m.peak_rss_gib
            )
        },
    );
    let _ = writeln!(
        out,
        "| {:.2} | {:.2} | {:.3} | {:.1}% | {} | {} | {} |",
        report.system_output_tok_s,
        report.system_input_tok_s,
        report.request_throughput_req_s,
        report.prompt_cache_hit_pct,
        alpha_str,
        tps_str,
        mem_str,
    );
    out
}

/// Formats a concise human-readable GPU timestamp waterfall table for stderr display.
#[must_use]
pub fn format_op_profile_summary(
    d2d: Option<&D2dBandwidthReport>,
    prof: &OpProfileReport,
) -> String {
    let mut out = String::new();
    if let Some(b) = d2d {
        let _ = writeln!(
            out,
            "\n=== Measured GPU D2D Bandwidth ({:.0} MiB x {} iters) ===",
            (b.copy_bytes as f64) / (1024.0 * 1024.0),
            b.measure_iters
        );
        let _ = writeln!(
            out,
            "Host median: {:.3} ms | Total R+W: {:.1} GB/s | Unidirectional: {:.1} GB/s | GPU-TS: {:.3} ms ({:.1} GB/s) | timer_res={} valid_bits={}",
            b.median_ms,
            b.total_rw_gb_s,
            b.unidirectional_gb_s,
            b.gpu_ts_median_ms,
            b.gpu_ts_total_rw_gb_s,
            b.timer_resolution,
            b.kernel_timestamp_valid_bits,
        );
    }
    let _ = writeln!(
        out,
        "\n=== GPU Hardware Timestamp Waterfall (prompt={}, warmup={}, steps={}) ===",
        prof.prompt_tokens, prof.warmup_steps, prof.measured_steps
    );
    let _ = writeln!(
        out,
        "{:<24} {:>8} {:>9} {:>7} {:>11} {:>9} {:>8}",
        "OP_CLASS", "LAUNCHES", "MS/TOK", "%STEP", "BYTES/TOK", "GB/S", "%BW"
    );
    for op in &prof.ops {
        let _ = writeln!(
            out,
            "{:<24} {:>8.1} {:>9.3} {:>6.1}% {:>11} {:>9.1} {:>7.1}%",
            op.op_class,
            op.launches_per_tok,
            op.ms_per_tok,
            op.pct_of_step,
            op.bytes_per_tok,
            op.achieved_gb_s,
            op.pct_of_measured_bw,
        );
    }
    let _ = writeln!(
        out,
        "{:<24} {:>8} {:>9.3} {:>6.1}%",
        "gpu_inter_kernel_bubbles",
        "-",
        prof.gpu_inter_kernel_bubbles_ms,
        prof.gpu_inter_kernel_bubbles_pct,
    );
    let _ = writeln!(
        out,
        "{:<24} {:>8} {:>9.3} {:>6.1}%",
        "host_and_sync_overhead",
        "-",
        prof.host_and_sync_overhead_ms,
        prof.host_and_sync_overhead_pct,
    );
    let _ = writeln!(
        out,
        "TOTAL: step_wall={:.3} ms ({:.2} tok/s) | gpu_span={:.3} ms | kernel_sum={:.3} ms | launches={:.1} (dropped={}) | bytes={} ({:.1} GB/s)",
        prof.mean_step_wall_ms,
        if prof.mean_step_wall_ms > 0.0 { 1000.0 / prof.mean_step_wall_ms } else { 0.0 },
        prof.mean_gpu_span_ms,
        prof.mean_kernel_sum_ms,
        prof.total_launches_per_tok,
        prof.dropped_launches,
        prof.total_bytes_per_tok,
        prof.effective_step_gb_s,
    );
    out
}

#[cfg(test)]
mod tests {
    use xedeek_runtime::telemetry::HardwareCostMetrics;

    use super::*;
    use crate::bench::engine_bench::{
        DecodeBenchPoint, PerTokenBytes, PrefillBenchPoint, WaterfallMs, BENCH_SCHEMA_VERSION,
    };
    use crate::bench::provenance::BenchProvenance;
    use crate::bench::serve::{
        BenchServeSummaryConfig, ServeProvenance, SpecSummary, BENCH_SERVE_SCHEMA_VERSION,
    };
    use crate::bench::stats::{CacheMode, MetricSummary, PeakMemoryMetrics};

    #[test]
    fn markdown_and_table_formatters_render_disclosure_ready_output() {
        let report = BenchReport {
            schema_version: BENCH_SCHEMA_VERSION,
            model: "qwen4-35b-a3b".into(),
            mock_engine: false,
            load_ms: 1450.2,
            cpu_threads: 8,
            cache_mode: CacheMode::Cold,
            warmup: 1,
            repetitions: 3,
            provenance: BenchProvenance {
                xedeek_version: "0.2.0".into(),
                git_sha: Some("abc1234".into()),
                timestamp_utc: "2026-12-05T15:00:00Z".into(),
                cpu_model: "AMD Ryzen 9 7950X".into(),
                cpu_physical_cores: 16,
                cpu_logical_cores: 32,
                cpu_isa: "AVX-512".into(),
                host_ram_total_gib: 64.0,
                gpu_name: Some("Intel Arc A770".into()),
                gpu_vram_total_gib: Some(16.0),
                gpu_driver: Some("l0-xe-7.0.0".into()),
                kernel_pack: Some("xedeek.zebin_pack (4.2 MiB)".into()),
                model_id: "qwen4-35b-a3b".into(),
                model_path: Some("qwen4-35b-a3b".into()),
                model_family: Some("qwen3.8-moe".into()),
                model_layers: Some(40),
                max_ctx: 65536,
                kv_quant: Some("q8".into()),
                draft_model: Some("qwen4-35b-a3b-draft".into()),
                spec_enabled: true,
                spec_k: Some(4),
                cache_mode: CacheMode::Cold,
            },
            prefill: vec![PrefillBenchPoint {
                label: "pp512".into(),
                prompt_tokens: 512,
                cached_tokens: 0,
                repetitions: 3,
                prefill_ms: 420.0,
                prefill_ms_stats: MetricSummary::from_samples(&[415.0, 420.0, 425.0]),
                prefill_tok_s: 1219.0,
                prefill_tok_s_stats: MetricSummary::from_samples(&[1205.0, 1219.0, 1233.0]),
                wall_ms: 425.0,
                waterfall_ms: WaterfallMs::default(),
                hw: HardwareCostMetrics::default(),
                per_token_bytes: PerTokenBytes::default(),
            }],
            decode: vec![DecodeBenchPoint {
                label: "tg128@d4096".into(),
                depth: 4096,
                prompt_tokens: 4096,
                cached_tokens: 0,
                requested_tokens: 128,
                generated_tokens: 128,
                repetitions: 3,
                ttft_ms: 3500.0,
                ttft_ms_stats: MetricSummary::from_samples(&[3490.0, 3500.0, 3510.0]),
                decode_ms: 4500.0,
                decode_tok_s: 28.22,
                decode_tok_s_stats: MetricSummary::from_samples(&[28.0, 28.22, 28.44]),
                tpot_ms: 35.43,
                tpot_ms_stats: MetricSummary::from_samples(&[35.2, 35.43, 35.7]),
                itl_p50_ms: 34.8,
                itl_p95_ms: 39.2,
                itl_ms_stats: MetricSummary::from_samples(&[34.8, 39.2]),
                accept_rate: 0.72,
                avg_k: 4.0,
                tokens_per_step: 3.16,
                spec_proposed_tokens: 480,
                spec_accepted_tokens: 346,
                verify_rounds: 120,
                wall_ms: 8000.0,
                waterfall_ms: WaterfallMs::default(),
                hw: HardwareCostMetrics::default(),
                per_token_bytes: PerTokenBytes::default(),
            }],
            peak_memory: Some(PeakMemoryMetrics {
                peak_drm_vram_gib: 14.2,
                peak_drm_gtt_gib: 0.15,
                peak_drm_total_gib: 14.35,
                peak_rss_gib: 22.4,
                peak_total_gib: 36.75,
                samples: 12,
                source: "proc_self".into(),
            }),
            golden_tokens: None,
            d2d_bandwidth: None,
            op_profile: None,
        };

        let md = format_bench_markdown(&report);
        assert!(md.contains("| Test | Prompt | Cached | Prefill (ms) | Throughput (tok/s) |"));
        assert!(md.contains("| `pp512` | 512 | 0 |"));
        assert!(md.contains("| `tg128@d4096` | 4096 | 128 | 0 |"));
        assert!(md.contains("Intel Arc A770"));
        assert!(md.contains("VRAM `14.20 GiB`"));

        let tbl = format_bench_table(&report);
        assert!(tbl.contains("PREFILL"));
        assert!(tbl.contains("DECODE"));
        assert!(tbl.contains("tg128@d4096"));
        assert!(tbl.contains("Peak Memory (proc_self)"));

        let serve_report = BenchServeReport {
            schema_version: BENCH_SERVE_SCHEMA_VERSION,
            timestamp_utc: "2026-12-05T15:00:00Z".into(),
            xedeek_version: "0.2.0".into(),
            base_url: "http://127.0.0.1:8080/v1".into(),
            model: "qwen4-35b-a3b".into(),
            config: BenchServeSummaryConfig {
                concurrency: 4,
                isl: 512,
                osl: 128,
                prompts: 8,
                warmup: 1,
                multi_turn: 2,
                ignore_eos: true,
                seed: 42,
            },
            completed_requests: 16,
            failed_requests: 0,
            total_wall_s: 12.5,
            total_input_tokens: 8192,
            total_output_tokens: 2048,
            total_cached_tokens: 4096,
            ttft_ms: MetricSummary::from_samples(&[120.0, 150.0, 180.0]),
            tpot_ms: MetricSummary::from_samples(&[35.0, 38.0, 41.0]),
            itl_ms: MetricSummary::from_samples(&[34.0, 39.0, 44.0]),
            e2e_ms: MetricSummary::from_samples(&[4500.0, 4900.0, 5200.0]),
            per_user_decode_tok_s: MetricSummary::from_samples(&[24.4, 26.3, 28.6]),
            system_output_tok_s: 163.84,
            system_input_tok_s: 655.36,
            request_throughput_req_s: 1.28,
            prompt_cache_hit_pct: 50.0,
            speculative: Some(SpecSummary {
                accept_rate_mean: 0.725,
                avg_k_mean: 4.0,
                tokens_per_step_mean: 3.18,
                samples: 16,
            }),
            peak_memory: report.peak_memory,
            server_provenance: Some(ServeProvenance {
                model_name: Some("qwen4-35b-a3b".into()),
                max_ctx: Some(65536),
                moe_quant: Some("w3_gu_w4_dn".into()),
                dflash2_enabled: Some(true),
                ..ServeProvenance::default()
            }),
            errors: Vec::new(),
        };

        let serve_md = format_bench_serve_markdown(&serve_report);
        assert!(serve_md.contains("### XeDeek Online Serving Benchmark"));
        assert!(serve_md.contains("| TTFT (ms) |"));
        assert!(serve_md.contains("| System Output (tok/s) |"));
        assert!(serve_md.contains("50.0%"));
        assert!(serve_md.contains("0.725"));

        let serve_tbl = format_bench_serve_table(&serve_report);
        assert!(serve_tbl.contains("system_out=163.84 tok/s"));
        assert!(serve_tbl.contains("TTFT (ms)"));
        assert!(serve_tbl.contains("Spec   : alpha=0.725"));
    }
}
