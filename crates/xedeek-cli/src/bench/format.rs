//! Human-readable terminal tables and disclosure-ready GitHub Flavored Markdown formatters
//! for `xedeek bench`, `xedeek bench serve`, and `--profile-ops` GPU waterfalls.

use std::fmt::Write as _;

use xedeek_engine::OpProfileReport;
use xedeek_l0::D2dBandwidthReport;

use crate::bench::engine_bench::BenchReport;
use crate::bench::serve::BenchServeReport;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TableStyle {
    Plain,
    Markdown,
}

/// Renders an aligned plain-text or GFM table; columns `>= right_from` are right-aligned.
fn render_table(
    out: &mut String,
    headers: &[&str],
    right_from: usize,
    rows: &[Vec<String>],
    style: TableStyle,
) {
    if style == TableStyle::Markdown {
        let sep = (0..headers.len())
            .map(|i| if i >= right_from { "---:" } else { ":---" })
            .collect::<Vec<_>>()
            .join(" | ");
        let _ = writeln!(out, "| {} |\n| {sep} |", headers.join(" | "));
        for row in rows {
            let _ = writeln!(out, "| {} |", row.join(" | "));
        }
        return;
    }
    let widths: Vec<usize> = (0..headers.len())
        .map(|i| {
            rows.iter()
                .filter_map(|r| r.get(i))
                .map(|c| c.chars().count())
                .fold(headers[i].chars().count(), usize::max)
        })
        .collect();
    let write_row = |out: &mut String, cells: &[&str]| {
        for (i, (&cell, &w)) in cells.iter().zip(&widths).enumerate() {
            if i > 0 {
                out.push_str("  ");
            }
            let _ = if i >= right_from {
                write!(out, "{cell:>w$}")
            } else {
                write!(out, "{cell:<w$}")
            };
        }
        out.push('\n');
    };
    write_row(out, headers);
    let sep_len = widths.iter().sum::<usize>() + widths.len().saturating_sub(1) * 2;
    let _ = writeln!(out, "{}", "-".repeat(sep_len));
    for row in rows {
        let refs: Vec<&str> = row.iter().map(String::as_str).collect();
        write_row(out, &refs);
    }
}

fn write_bench_header(out: &mut String, r: &BenchReport, md: bool) {
    let p = &r.provenance;
    let (gpu, drv, fam) = (
        p.gpu_name.as_deref().unwrap_or("-"),
        p.gpu_driver.as_deref().unwrap_or("-"),
        p.model_family.as_deref().unwrap_or("-"),
    );
    let precision = p
        .weight_precision
        .map_or_else(String::new, |q| format!(" | weight_precision={q}"));
    if md {
        let kv = p.kv_quant.as_deref().unwrap_or("default");
        let spec = if p.spec_enabled {
            p.spec_k
                .map_or_else(|| "enabled".into(), |k| format!("enabled (K={k})"))
        } else {
            "off".into()
        };
        let git = p
            .git_sha
            .as_deref()
            .map_or_else(String::new, |s| format!(" (`{s}`)"));
        let _ = writeln!(
            out,
            "### XeDeek Engine Benchmark — `{}`\n\n\
             - **XeDeek**: `v{}`{git} | **Timestamp**: `{}` | **Cache Mode**: `{}` | **Warmup/Reps**: `{}/{}`\n\
             - **Hardware**: GPU `{gpu}` (driver `{drv}`) | CPU `{}` (`{}P/{}L`, `{}`) | RAM `{:.1} GiB`\n\
             - **Model**: family `{fam}`{precision} | `max_ctx={}` | `kv_quant={kv}` | `spec={spec}` | `load={:.1} ms`",
            r.model, p.xedeek_version, p.timestamp_utc, r.cache_mode, r.warmup, r.repetitions,
            p.cpu_model, p.cpu_physical_cores, p.cpu_logical_cores, p.cpu_isa, p.host_ram_total_gib,
            p.max_ctx, r.load_ms,
        );
    } else {
        let _ = writeln!(
            out,
            "XeDeek Bench (schema v{}) | model={} | cache={} | warmup={} | reps={} | load={:.1} ms\n\
             Host: CPU={} ({}P/{}L, {}) | RAM={:.1} GiB | GPU={} ({}) | family={}{precision} | max_ctx={}",
            r.schema_version, r.model, r.cache_mode, r.warmup, r.repetitions, r.load_ms,
            p.cpu_model, p.cpu_physical_cores, p.cpu_logical_cores, p.cpu_isa,
            p.host_ram_total_gib, gpu, drv, fam, p.max_ctx,
        );
    }
}

fn write_bench_prefill_table(out: &mut String, r: &BenchReport, style: TableStyle) {
    if r.prefill.is_empty() {
        return;
    }
    let md = style == TableStyle::Markdown;
    let pm = if md { " ± " } else { "±" };
    let lbl = |s: &str| if md { format!("`{s}`") } else { s.into() };
    out.push('\n');
    let hdrs: &[&str] = if md {
        &[
            "Test",
            "Prompt",
            "Cached",
            "Prefill (ms)",
            "Throughput (tok/s)",
            "p50 (tok/s)",
            "p95 (tok/s)",
        ]
    } else {
        &[
            "PREFILL",
            "PROMPT",
            "CACHED",
            "PREFILL_MS",
            "TOK/S (MEAN±SD)",
            "P50",
            "P95",
        ]
    };
    let rows: Vec<_> = r
        .prefill
        .iter()
        .map(|x| {
            vec![
                lbl(&x.label),
                x.prompt_tokens.to_string(),
                x.cached_tokens.to_string(),
                format!(
                    "{:.2}{pm}{:.2}",
                    x.prefill_ms_stats.mean, x.prefill_ms_stats.stddev
                ),
                format!(
                    "{:.1}{pm}{:.1}",
                    x.prefill_tok_s_stats.mean, x.prefill_tok_s_stats.stddev
                ),
                format!("{:.1}", x.prefill_tok_s_stats.p50),
                format!("{:.1}", x.prefill_tok_s_stats.p95),
            ]
        })
        .collect();
    render_table(out, hdrs, 1, &rows, style);
}

fn write_bench_decode_table(out: &mut String, r: &BenchReport, style: TableStyle) {
    if r.decode.is_empty() {
        return;
    }
    let md = style == TableStyle::Markdown;
    let pm = if md { " ± " } else { "±" };
    let lbl = |s: &str| if md { format!("`{s}`") } else { s.into() };
    out.push('\n');
    let hdrs: &[&str] = if md {
        &[
            "Test",
            "Depth",
            "Gen",
            "Cached",
            "TTFT (ms)",
            "Decode (tok/s)",
            "TPOT (ms)",
            "ITL p50/p95 (ms)",
            "Spec alpha",
            "Tok/step",
        ]
    } else {
        &[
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
            "T/STP",
        ]
    };
    let rows: Vec<_> = r
        .decode
        .iter()
        .map(|d| {
            let mut row = vec![
                lbl(&d.label),
                d.depth.to_string(),
                d.generated_tokens.to_string(),
                d.cached_tokens.to_string(),
                format!("{:.2}", d.ttft_ms),
                format!(
                    "{:.2}{pm}{:.2}",
                    d.decode_tok_s_stats.mean, d.decode_tok_s_stats.stddev
                ),
                format!("{:.2}", d.tpot_ms),
            ];
            if md {
                row.push(format!("{:.2} / {:.2}", d.itl_p50_ms, d.itl_p95_ms));
            } else {
                row.push(format!("{:.2}", d.itl_p50_ms));
                row.push(format!("{:.2}", d.itl_p95_ms));
            }
            row.push(format!("{:.2}", d.accept_rate));
            row.push(format!("{:.2}", d.tokens_per_step));
            row
        })
        .collect();
    render_table(out, hdrs, 1, &rows, style);
}

fn format_bench(r: &BenchReport, style: TableStyle) -> String {
    let mut out = String::with_capacity(1024);
    let md = style == TableStyle::Markdown;
    write_bench_header(&mut out, r, md);
    write_bench_prefill_table(&mut out, r, style);
    write_bench_decode_table(&mut out, r, style);

    if let Some(ref m) = r.peak_memory {
        let _ = if md {
            writeln!(
                out,
                "\n- **Peak Memory (`{}`)**: VRAM `{:.2} GiB` | GTT `{:.2} GiB` | RSS `{:.2} GiB` | Total `{:.2} GiB`",
                m.source, m.peak_drm_vram_gib, m.peak_drm_gtt_gib, m.peak_rss_gib, m.peak_total_gib,
            )
        } else {
            writeln!(
                out,
                "\nPeak Memory ({}): VRAM={:.2} GiB | GTT={:.2} GiB | RSS={:.2} GiB | Total={:.2} GiB (n={})",
                m.source, m.peak_drm_vram_gib, m.peak_drm_gtt_gib, m.peak_rss_gib, m.peak_total_gib, m.samples,
            )
        };
    }
    out
}

pub fn format_bench_table(report: &BenchReport) -> String {
    format_bench(report, TableStyle::Plain)
}

pub fn format_bench_markdown(report: &BenchReport) -> String {
    format_bench(report, TableStyle::Markdown)
}

fn write_bench_serve_header(out: &mut String, r: &BenchServeReport, md: bool) {
    let c = &r.config;
    if md {
        let _ = writeln!(
            out,
            "### XeDeek Online Serving Benchmark — `{}` (B={})\n\n\
             - **XeDeek**: `v{}` | **Timestamp**: `{}` | **Endpoint**: `{}` | **Workload**: `ISL={}`, `OSL={}`, `prompts={}`, `turns={}`, `ignore_eos={}`",
            r.model, c.concurrency, r.xedeek_version, r.timestamp_utc, r.base_url,
            c.isl, c.osl, c.prompts, c.multi_turn, c.ignore_eos,
        );
        if let Some(ref p) = r.server_provenance {
            let quant = p.moe_quant.as_deref().unwrap_or("-");
            let ctx = p.max_ctx.map_or_else(|| "-".into(), |v| v.to_string());
            let spec = p
                .dflash2_enabled
                .map_or("-", |on| if on { "on" } else { "off" });
            let _ = writeln!(
                out,
                "- **Server**: `max_ctx={ctx}` | `moe_quant={quant}` | `spec={spec}`"
            );
        }
    } else {
        let _ = writeln!(
            out,
            "XeDeek Serving Bench (schema v{}) | model={} | endpoint={}\n\
             Config : B={} | ISL={} | OSL={} | prompts={} | turns={} | warmup={} | ignore_eos={} | wall={:.2}s\n\
             Results: completed={} | failed={} | in_tok={} | out_tok={} | cached_tok={} ({:.1}%)\n\
             Thruput: system_out={:.2} tok/s | system_in={:.2} tok/s | per_user={:.2} tok/s (p50={:.2}) | req/s={:.3}",
            r.schema_version, r.model, r.base_url,
            c.concurrency, c.isl, c.osl, c.prompts, c.multi_turn, c.warmup, c.ignore_eos, r.total_wall_s,
            r.completed_requests, r.failed_requests, r.total_input_tokens, r.total_output_tokens, r.total_cached_tokens, r.prompt_cache_hit_pct,
            r.system_output_tok_s, r.system_input_tok_s, r.per_user_decode_tok_s.mean, r.per_user_decode_tok_s.p50, r.request_throughput_req_s,
        );
    }
}

fn write_bench_serve_latency_table(out: &mut String, r: &BenchServeReport, style: TableStyle) {
    let md = style == TableStyle::Markdown;
    out.push('\n');
    let mut metrics = vec![
        ("TTFT (ms)", &r.ttft_ms),
        ("TPOT (ms)", &r.tpot_ms),
        ("ITL (ms)", &r.itl_ms),
        ("E2E (ms)", &r.e2e_ms),
    ];
    if md {
        metrics.push(("Per-User Decode (tok/s)", &r.per_user_decode_tok_s));
    }
    let m_hdrs: &[&str] = if md {
        &["Metric", "Mean", "Stddev", "p50", "p95", "p99"]
    } else {
        &["METRIC", "MEAN", "STDDEV", "P50", "P95", "P99"]
    };
    let m_rows: Vec<_> = metrics
        .into_iter()
        .map(|(n, m)| {
            vec![
                n.into(),
                format!("{:.2}", m.mean),
                format!("{:.2}", m.stddev),
                format!("{:.2}", m.p50),
                format!("{:.2}", m.p95),
                format!("{:.2}", m.p99),
            ]
        })
        .collect();
    render_table(out, m_hdrs, 1, &m_rows, style);
}

fn write_bench_serve_footer(out: &mut String, r: &BenchServeReport, md: bool) {
    if md {
        out.push('\n');
        let (alpha, tps) = r.speculative.as_ref().map_or_else(
            || ("-".into(), "-".into()),
            |s| {
                (
                    format!("{:.3}", s.accept_rate_mean),
                    format!("{:.2}", s.tokens_per_step_mean),
                )
            },
        );
        let mem = r.peak_memory.as_ref().map_or_else(
            || "-".into(),
            |m| {
                format!(
                    "{:.2} / {:.2} / {:.2}",
                    m.peak_drm_vram_gib, m.peak_drm_gtt_gib, m.peak_rss_gib
                )
            },
        );
        render_table(
            out,
            &[
                "System Output (tok/s)",
                "System Input (tok/s)",
                "Req/s",
                "Cache Hit (%)",
                "Spec Alpha",
                "Tok/step",
                "Peak VRAM / GTT / RSS (GiB)",
            ],
            0,
            &[vec![
                format!("{:.2}", r.system_output_tok_s),
                format!("{:.2}", r.system_input_tok_s),
                format!("{:.3}", r.request_throughput_req_s),
                format!("{:.1}%", r.prompt_cache_hit_pct),
                alpha,
                tps,
                mem,
            ]],
            TableStyle::Markdown,
        );
    } else {
        if let Some(ref s) = r.speculative {
            let _ = writeln!(
                out,
                "\nSpec   : alpha={:.3} | avg_k={:.2} | tokens/step={:.2} (n={})",
                s.accept_rate_mean, s.avg_k_mean, s.tokens_per_step_mean, s.samples
            );
        }
        if let Some(ref m) = r.peak_memory {
            let _ = writeln!(
                out,
                "Memory : VRAM={:.2} GiB | GTT={:.2} GiB | RSS={:.2} GiB | Total={:.2} GiB ({})",
                m.peak_drm_vram_gib, m.peak_drm_gtt_gib, m.peak_rss_gib, m.peak_total_gib, m.source
            );
        }
        if !r.errors.is_empty() {
            let _ = writeln!(out, "Errors : {}", r.errors.len());
            for err in r.errors.iter().take(5) {
                let _ = writeln!(out, "  - {err}");
            }
        }
    }
}

fn format_bench_serve(r: &BenchServeReport, style: TableStyle) -> String {
    let mut out = String::with_capacity(1024);
    let md = style == TableStyle::Markdown;
    write_bench_serve_header(&mut out, r, md);
    write_bench_serve_latency_table(&mut out, r, style);
    write_bench_serve_footer(&mut out, r, md);
    out
}

pub fn format_bench_serve_table(report: &BenchServeReport) -> String {
    format_bench_serve(report, TableStyle::Plain)
}

/// Formats an online `BenchServeReport` as disclosure-ready GitHub Flavored Markdown.
#[must_use]
pub fn format_bench_serve_markdown(report: &BenchServeReport) -> String {
    format_bench_serve(report, TableStyle::Markdown)
}

pub fn format_op_profile_summary(
    d2d: Option<&D2dBandwidthReport>,
    prof: &OpProfileReport,
) -> String {
    let mut out = String::new();
    if let Some(b) = d2d {
        let _ = writeln!(
            out,
            "\n=== Measured GPU D2D Bandwidth ({:.0} MiB x {} iters) ===\nHost median: {:.3} ms | Total R+W: {:.1} GB/s | Unidirectional: {:.1} GB/s | GPU-TS: {:.3} ms ({:.1} GB/s) | timer_res={} valid_bits={}",
            (b.copy_bytes as f64) / (1024.0 * 1024.0), b.measure_iters, b.median_ms, b.total_rw_gb_s, b.unidirectional_gb_s, b.gpu_ts_median_ms, b.gpu_ts_total_rw_gb_s, b.timer_resolution, b.kernel_timestamp_valid_bits,
        );
    }
    let _ = writeln!(
        out,
        "\n=== GPU Hardware Timestamp Waterfall (prompt={}, warmup={}, steps={}) ===",
        prof.prompt_tokens, prof.warmup_steps, prof.measured_steps
    );
    let mut rows: Vec<_> = prof
        .ops
        .iter()
        .map(|op| {
            vec![
                op.op_class.clone(),
                format!("{:.1}", op.launches_per_tok),
                format!("{:.3}", op.ms_per_tok),
                format!("{:.1}%", op.pct_of_step),
                op.bytes_per_tok.to_string(),
                format!("{:.1}", op.achieved_gb_s),
                format!("{:.1}%", op.pct_of_measured_bw),
            ]
        })
        .collect();
    for (label, ms, pct) in [
        (
            "gpu_inter_kernel_bubbles",
            prof.gpu_inter_kernel_bubbles_ms,
            prof.gpu_inter_kernel_bubbles_pct,
        ),
        (
            "host_and_sync_overhead",
            prof.host_and_sync_overhead_ms,
            prof.host_and_sync_overhead_pct,
        ),
    ] {
        rows.push(vec![
            label.into(),
            "-".into(),
            format!("{ms:.3}"),
            format!("{pct:.1}%"),
            String::new(),
            String::new(),
            String::new(),
        ]);
    }
    render_table(
        &mut out,
        &[
            "OP_CLASS",
            "LAUNCHES",
            "MS/TOK",
            "%STEP",
            "BYTES/TOK",
            "GB/S",
            "%BW",
        ],
        1,
        &rows,
        TableStyle::Plain,
    );
    let _ = writeln!(
        out,
        "TOTAL: step_wall={:.3} ms ({:.2} tok/s) | gpu_span={:.3} ms | kernel_sum={:.3} ms | launches={:.1} (dropped={}) | bytes={} ({:.1} GB/s)",
        prof.mean_step_wall_ms, if prof.mean_step_wall_ms > 0.0 { 1000.0 / prof.mean_step_wall_ms } else { 0.0 },
        prof.mean_gpu_span_ms, prof.mean_kernel_sum_ms, prof.total_launches_per_tok, prof.dropped_launches, prof.total_bytes_per_tok, prof.effective_step_gb_s,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::engine_bench::{DecodeBenchPoint, PrefillBenchPoint, BENCH_SCHEMA_VERSION};
    use crate::bench::provenance::BenchProvenance;
    use crate::bench::serve::{
        BenchServeSummaryConfig, ServeProvenance, SpecSummary, BENCH_SERVE_SCHEMA_VERSION,
    };
    use crate::bench::stats::{CacheMode, MetricSummary, PeakMemoryMetrics};

    fn sample_peak_memory() -> PeakMemoryMetrics {
        PeakMemoryMetrics {
            peak_drm_vram_gib: 14.2,
            peak_drm_gtt_gib: 0.15,
            peak_drm_total_gib: 14.35,
            peak_rss_gib: 22.4,
            peak_total_gib: 36.75,
            samples: 12,
            source: "proc_self".into(),
        }
    }

    fn sample_bench_report(mem: PeakMemoryMetrics) -> BenchReport {
        BenchReport {
            schema_version: BENCH_SCHEMA_VERSION,
            model: "qwen4-35b-a3b".into(),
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
                gpu_driver: Some("l0-xe-7.0.0".into()),
                model_family: Some("qwen3.8-moe".into()),
                max_ctx: 65536,
                kv_quant: Some("q8".into()),
                spec_enabled: true,
                spec_k: Some(4),
                ..BenchProvenance::default()
            },
            prefill: vec![PrefillBenchPoint {
                label: "pp512".into(),
                prompt_tokens: 512,
                repetitions: 3,
                prefill_ms: 420.0,
                prefill_ms_stats: MetricSummary::from_samples(&[415.0, 420.0, 425.0]),
                prefill_tok_s: 1219.0,
                prefill_tok_s_stats: MetricSummary::from_samples(&[1205.0, 1219.0, 1233.0]),
                wall_ms: 425.0,
                ..PrefillBenchPoint::default()
            }],
            decode: vec![DecodeBenchPoint {
                label: "tg128@d4096".into(),
                depth: 4096,
                prompt_tokens: 4096,
                requested_tokens: 128,
                generated_tokens: 128,
                repetitions: 3,
                ttft_ms: 3500.0,
                decode_ms: 4500.0,
                decode_tok_s: 28.22,
                decode_tok_s_stats: MetricSummary::from_samples(&[28.0, 28.22, 28.44]),
                tpot_ms: 35.43,
                itl_p50_ms: 34.8,
                itl_p95_ms: 39.2,
                accept_rate: 0.72,
                avg_k: 4.0,
                tokens_per_step: 3.16,
                ..DecodeBenchPoint::default()
            }],
            peak_memory: Some(mem),
            ..BenchReport::default()
        }
    }

    fn sample_bench_serve_report(mem: PeakMemoryMetrics) -> BenchServeReport {
        BenchServeReport {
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
            peak_memory: Some(mem),
            server_provenance: Some(ServeProvenance {
                model_name: Some("qwen4-35b-a3b".into()),
                max_ctx: Some(65536),
                moe_quant: Some("w3_gu_w4_dn".into()),
                dflash2_enabled: Some(true),
                ..ServeProvenance::default()
            }),
            errors: Vec::new(),
        }
    }

    #[test]
    fn markdown_and_table_formatters_render_disclosure_ready_output() {
        let mem = sample_peak_memory();
        let report = sample_bench_report(mem.clone());

        let md = format_bench_markdown(&report);
        assert!(md.contains("| Test | Prompt | Cached | Prefill (ms) | Throughput (tok/s) |"));
        assert!(
            md.contains("| `pp512` | 512 | 0 |")
                && md.contains("| `tg128@d4096` | 4096 | 128 | 0 |")
        );
        assert!(md.contains("Intel Arc A770") && md.contains("VRAM `14.20 GiB`"));
        let tbl = format_bench_table(&report);
        assert!(
            tbl.contains("PREFILL")
                && tbl.contains("DECODE")
                && tbl.contains("tg128@d4096")
                && tbl.contains("Peak Memory (proc_self)")
        );

        let serve = sample_bench_serve_report(mem);
        let serve_md = format_bench_serve_markdown(&serve);
        assert!(
            serve_md.contains("### XeDeek Online Serving Benchmark")
                && serve_md.contains("| TTFT (ms) |")
                && serve_md.contains("| System Output (tok/s) |")
                && serve_md.contains("50.0%")
                && serve_md.contains("0.725")
        );
        let serve_tbl = format_bench_serve_table(&serve);
        assert!(
            serve_tbl.contains("system_out=163.84 tok/s")
                && serve_tbl.contains("TTFT (ms)")
                && serve_tbl.contains("Spec   : alpha=0.725")
        );
    }
}
