//! Human-readable terminal tables and disclosure-ready GitHub Flavored Markdown formatters
//! for `xedeek bench`, `xedeek bench serve`, and `--profile-ops` GPU waterfalls.

use std::fmt::Write as _;

use xedeek_engine::OpProfileReport;
use xedeek_gpu::D2dBandwidthReport;

use crate::bench::engine_bench::BenchReport;
use crate::bench::serve::BenchServeReport;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TableStyle {
    Plain,
    Markdown,
}

/// Renders an aligned plain-text or GFM table; `headers` is `|`-delimited and columns `>= right_from` are right-aligned.
fn render_table(
    out: &mut String,
    headers: &str,
    right_from: usize,
    rows: &[Vec<String>],
    style: TableStyle,
) {
    let cols: Vec<&str> = headers.split('|').collect();
    if style == TableStyle::Markdown {
        let sep = (0..cols.len())
            .map(|i| if i >= right_from { "---:" } else { ":---" })
            .collect::<Vec<_>>()
            .join(" | ");
        let _ = writeln!(out, "| {} |\n| {sep} |", cols.join(" | "));
        for row in rows {
            let _ = writeln!(out, "| {} |", row.join(" | "));
        }
        return;
    }
    let widths: Vec<usize> = (0..cols.len())
        .map(|i| {
            rows.iter()
                .filter_map(|r| r.get(i))
                .map(|c| c.chars().count())
                .fold(cols[i].chars().count(), usize::max)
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
    write_row(out, &cols);
    let sep_len = widths.iter().sum::<usize>() + widths.len().saturating_sub(1) * 2;
    let _ = writeln!(out, "{}", "-".repeat(sep_len));
    for row in rows {
        let refs: Vec<&str> = row.iter().map(String::as_str).collect();
        write_row(out, &refs);
    }
}

fn render_styled_table(
    out: &mut String,
    style: TableStyle,
    md_headers: &str,
    plain_headers: &str,
    right_from: usize,
    rows: &[Vec<String>],
) {
    out.push('\n');
    render_table(
        out,
        if style == TableStyle::Markdown {
            md_headers
        } else {
            plain_headers
        },
        right_from,
        rows,
        style,
    );
}

fn write_peak_memory(
    out: &mut String,
    m: &crate::bench::stats::PeakMemoryMetrics,
    prefix: &str,
    md: bool,
) {
    let tail = if prefix.contains("Peak Memory") {
        format!("n={}", m.samples)
    } else {
        m.source.clone()
    };
    let _ = if md {
        writeln!(
            out,
            "\n- **Peak Memory (`{}`)**: VRAM `{:.2} GiB` | GTT `{:.2} GiB` | RSS `{:.2} GiB` | Total `{:.2} GiB`",
            m.source, m.peak_drm_vram_gib, m.peak_drm_gtt_gib, m.peak_rss_gib, m.peak_total_gib,
        )
    } else {
        writeln!(
            out,
            "{prefix}VRAM={:.2} GiB | GTT={:.2} GiB | RSS={:.2} GiB | Total={:.2} GiB ({tail})",
            m.peak_drm_vram_gib, m.peak_drm_gtt_gib, m.peak_rss_gib, m.peak_total_gib,
        )
    };
}

fn write_bench_header(out: &mut String, r: &BenchReport, md: bool) {
    let p = &r.provenance;
    let (gpu, drv, fam) = (
        p.gpu_name.as_deref().unwrap_or("-"),
        p.gpu_driver.as_deref().unwrap_or("-"),
        p.model_family.as_deref().unwrap_or("-"),
    );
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
             - **Model**: family `{fam}` | `max_ctx={}` | `kv_quant={kv}` | `spec={spec}` | `load={:.1} ms`",
            r.model, p.xedeek_version, p.timestamp_utc, r.cache_mode, r.warmup, r.repetitions,
            p.cpu_model, p.cpu_physical_cores, p.cpu_logical_cores, p.cpu_isa, p.host_ram_total_gib,
            p.max_ctx, r.load_ms,
        );
    } else {
        let _ = writeln!(
            out,
            "XeDeek Bench (schema v{}) | model={} | cache={} | warmup={} | reps={} | load={:.1} ms\n\
             Host: CPU={} ({}P/{}L, {}) | RAM={:.1} GiB | GPU={} ({}) | family={} | max_ctx={}",
            r.schema_version, r.model, r.cache_mode, r.warmup, r.repetitions, r.load_ms,
            p.cpu_model, p.cpu_physical_cores, p.cpu_logical_cores, p.cpu_isa,
            p.host_ram_total_gib, gpu, drv, fam, p.max_ctx,
        );
    }
}

fn format_bench(r: &BenchReport, style: TableStyle) -> String {
    let mut out = String::with_capacity(1024);
    let md = style == TableStyle::Markdown;
    write_bench_header(&mut out, r, md);
    let pm = if md { " ± " } else { "±" };
    let lbl = |s: &str| if md { format!("`{s}`") } else { s.into() };
    let f2 = |v: f64| format!("{v:.2}");
    if !r.prefill.is_empty() {
        let rows: Vec<_> = r
            .prefill
            .iter()
            .map(|x| {
                let (ms, ts) = (&x.prefill_ms_stats, &x.prefill_tok_s_stats);
                vec![
                    lbl(&x.label),
                    x.prompt_tokens.to_string(),
                    x.cached_tokens.to_string(),
                    format!("{:.2}{pm}{:.2}", ms.mean, ms.stddev),
                    format!("{:.1}{pm}{:.1}", ts.mean, ts.stddev),
                    format!("{:.1}", ts.p50),
                    format!("{:.1}", ts.p95),
                ]
            })
            .collect();
        render_styled_table(
            &mut out,
            style,
            "Test|Prompt|Cached|Prefill (ms)|Throughput (tok/s)|p50 (tok/s)|p95 (tok/s)",
            "PREFILL|PROMPT|CACHED|PREFILL_MS|TOK/S (MEAN±SD)|P50|P95",
            1,
            &rows,
        );
    }
    if !r.decode.is_empty() {
        let rows: Vec<_> = r
            .decode
            .iter()
            .map(|d| {
                let mut row = vec![
                    lbl(&d.label),
                    d.depth.to_string(),
                    d.generated_tokens.to_string(),
                    d.cached_tokens.to_string(),
                    f2(d.ttft_ms),
                    format!(
                        "{:.2}{pm}{:.2}",
                        d.decode_tok_s_stats.mean, d.decode_tok_s_stats.stddev
                    ),
                    f2(d.tpot_ms),
                ];
                if md {
                    row.push(format!("{:.2} / {:.2}", d.itl_p50_ms, d.itl_p95_ms));
                } else {
                    row.extend([f2(d.itl_p50_ms), f2(d.itl_p95_ms)]);
                }
                row.extend([f2(d.accept_rate), f2(d.tokens_per_step)]);
                row
            })
            .collect();
        render_styled_table(
            &mut out,
            style,
            "Test|Depth|Gen|Cached|TTFT (ms)|Decode (tok/s)|TPOT (ms)|ITL p50/p95 (ms)|Spec alpha|Tok/step",
            "DECODE|DEPTH|GEN|CACHE|TTFT_MS|TOK/S (MEAN±SD)|TPOT_MS|ITL_P50|ITL_P95|ALPHA|T/STP",
            1,
            &rows,
        );
    }
    if let Some(ref m) = r.peak_memory {
        write_peak_memory(&mut out, m, &format!("\nPeak Memory ({}): ", m.source), md);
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

fn format_bench_serve(r: &BenchServeReport, style: TableStyle) -> String {
    let mut out = String::with_capacity(1024);
    let md = style == TableStyle::Markdown;
    write_bench_serve_header(&mut out, r, md);
    let mut metrics = vec![
        ("TTFT (ms)", &r.ttft_ms),
        ("TPOT (ms)", &r.tpot_ms),
        ("ITL (ms)", &r.itl_ms),
        ("E2E (ms)", &r.e2e_ms),
    ];
    if md {
        metrics.push(("Per-User Decode (tok/s)", &r.per_user_decode_tok_s));
    }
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
    render_styled_table(
        &mut out,
        style,
        "Metric|Mean|Stddev|p50|p95|p99",
        "METRIC|MEAN|STDDEV|P50|P95|P99",
        1,
        &m_rows,
    );
    if md {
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
        out.push('\n');
        render_table(
            &mut out,
            "System Output (tok/s)|System Input (tok/s)|Req/s|Cache Hit (%)|Spec Alpha|Tok/step|Peak VRAM / GTT / RSS (GiB)",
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
            write_peak_memory(&mut out, m, "Memory : ", false);
        }
        if !r.errors.is_empty() {
            let _ = writeln!(out, "Errors : {}", r.errors.len());
            for err in r.errors.iter().take(5) {
                let _ = writeln!(out, "  - {err}");
            }
        }
    }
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
    verify: &[OpProfileReport],
) -> String {
    let mut out = format_single_op_profile(d2d, prof);
    for vp in verify {
        out.push_str(&format_single_op_profile(None, vp));
    }
    out.push_str(&format_op_profile_comparison(prof, verify));
    out
}

fn format_single_op_profile(d2d: Option<&D2dBandwidthReport>, prof: &OpProfileReport) -> String {
    let mut out = String::new();
    if let Some(b) = d2d {
        let _ = writeln!(
            out,
            "\n=== Measured GPU D2D Bandwidth ({:.0} MiB x {} iters) ===\nHost median: {:.3} ms | Total R+W: {:.1} GB/s | Unidirectional: {:.1} GB/s | GPU-TS: {:.3} ms ({:.1} GB/s) | timer_res={} valid_bits={}",
            (b.copy_bytes as f64) / (1024.0 * 1024.0), b.measure_iters, b.median_ms, b.total_rw_gb_s, b.unidirectional_gb_s, b.gpu_ts_median_ms, b.gpu_ts_total_rw_gb_s, b.timer_resolution, b.kernel_timestamp_valid_bits,
        );
    }
    let m = prof.batch_m.max(1);
    let mode_tag = if m > 1 {
        format!("Verify M={m}, ")
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "\n=== GPU Hardware Timestamp Waterfall ({mode_tag}prompt={}, warmup={}, steps={}) ===",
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
    let headers = if m > 1 {
        "OP_CLASS|LAUNCHES|MS/STEP|%STEP|REF_BYTES|GB/S|%BW"
    } else {
        "OP_CLASS|LAUNCHES|MS/TOK|%STEP|BYTES/TOK|GB/S|%BW"
    };
    render_table(&mut out, headers, 1, &rows, TableStyle::Plain);
    let tok_s = if prof.mean_step_wall_ms > 0.0 {
        (1000.0 * m as f64) / prof.mean_step_wall_ms
    } else {
        0.0
    };
    let _ = writeln!(
        out,
        "TOTAL (M={m}): step_wall={:.3} ms ({:.3} ms/tok, {:.2} tok/s) | gpu_span={:.3} ms | kernel_sum={:.3} ms | host_sync={:.3} ms | launches={:.1} (dropped={}) | bytes={} ({:.1} GB/s)",
        prof.mean_step_wall_ms,
        prof.mean_step_wall_ms / (m as f64),
        tok_s,
        prof.mean_gpu_span_ms,
        prof.mean_kernel_sum_ms,
        prof.host_and_sync_overhead_ms,
        prof.total_launches_per_tok,
        prof.dropped_launches,
        prof.total_bytes_per_tok,
        prof.effective_step_gb_s,
    );
    out
}

pub fn format_op_profile_comparison(m1: &OpProfileReport, verify: &[OpProfileReport]) -> String {
    if verify.is_empty() {
        return String::new();
    }
    let mut out = String::from("\n=== Multi-M Verify vs M=1 OpProfiler Comparison (ms/step) ===\n");
    let mut headers = String::from("OP_CLASS|M=1 (ms)");
    for vp in verify {
        let _ = write!(headers, "|M={} (ms)|M{}/M1", vp.batch_m, vp.batch_m);
    }
    let mut op_names: Vec<&str> = m1.ops.iter().map(|e| e.op_class.as_str()).collect();
    for vp in verify {
        for e in &vp.ops {
            if !op_names.contains(&e.op_class.as_str()) {
                op_names.push(e.op_class.as_str());
            }
        }
    }
    let op_ms = |r: &OpProfileReport, name: &str| {
        r.ops
            .iter()
            .find(|e| e.op_class == name)
            .map_or(0.0, |e| e.ms_per_tok)
    };
    let fmt_ratio = |base: f64, val: f64| {
        if base > 1e-6 {
            format!("{:.2}x", val / base)
        } else {
            "-".into()
        }
    };
    let mut rows: Vec<Vec<String>> = op_names
        .into_iter()
        .map(|name| {
            let b = op_ms(m1, name);
            let mut row = vec![name.to_owned(), format!("{b:.3}")];
            for vp in verify {
                let v = op_ms(vp, name);
                row.push(format!("{v:.3}"));
                row.push(fmt_ratio(b, v));
            }
            row
        })
        .collect();
    for (label, extract) in [
        (
            "gpu_inter_kernel_bubbles",
            (|r: &OpProfileReport| r.gpu_inter_kernel_bubbles_ms) as fn(&OpProfileReport) -> f64,
        ),
        ("host_and_sync_overhead", |r| r.host_and_sync_overhead_ms),
        ("TOTAL_GPU_SPAN", |r| r.mean_gpu_span_ms),
        ("TOTAL_WALL", |r| r.mean_step_wall_ms),
    ] {
        let b = extract(m1);
        let mut row = vec![label.to_owned(), format!("{b:.3}")];
        for vp in verify {
            let v = extract(vp);
            row.push(format!("{v:.3}"));
            row.push(fmt_ratio(b, v));
        }
        rows.push(row);
    }
    render_table(&mut out, &headers, 1, &rows, TableStyle::Plain);
    out
}
