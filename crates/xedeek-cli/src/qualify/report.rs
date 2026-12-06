//! Structured schema-v2 JSON report and human-readable terminal summary formatting
//! for `xedeek qualify`.

use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;
use xedeek_runtime::telemetry::timestamp_iso8601_utc;

use crate::qualify::gates::GateResults;
use crate::qualify::memory::MemorySummary;

/// Canonical qualification JSON report schema version (`schema_version = 2`).
pub const QUALIFY_SCHEMA_VERSION: u32 = 2;

/// Complete qualification report serialized to JSON (`--json` / `--json-out`) and rendered
/// to human-readable terminal output.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct QualifyReport {
    /// Report schema version (`2`).
    pub schema_version: u32,
    /// UTC timestamp in RFC-3339 format (`YYYY-MM-DDTHH:MM:SSZ`).
    pub timestamp_utc: String,
    /// Normalized OpenAI base URL ending in `/v1`.
    pub base_url: String,
    /// Target model identifier qualified.
    pub model: String,
    /// Overall pass/fail verdict (`flags.is_empty()`).
    pub ok: bool,
    /// Machine-readable failure flags (`FAIL_LOAD`, `FAIL_CHAT`, `FAIL_REASONING`, `FAIL_TOOLS`,
    /// `FAIL_NEEDLE`, `MEMORY_CAP_EXCEEDED`).
    pub flags: Vec<String>,
    /// Detailed per-gate results (`load`, `chat`, `reasoning`, `tools`, `needle`).
    pub gates: GateResults,
    /// Optional process DRM VRAM + host RSS peak summary when `--server-pid` / `--pid` is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<MemorySummary>,
    /// Top-level convenience copy of `memory.peak_drm_vram_gib` consumed by `tools/bench.py`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_drm_vram_gib: Option<f64>,
    /// Top-level convenience copy of `memory.peak_rss_gib` consumed by `tools/bench.py`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_rss_gib: Option<f64>,
}

impl QualifyReport {
    /// Builds a schema-v2 [`QualifyReport`] from gate outcomes and optional memory summary.
    #[must_use]
    pub fn build(
        base_url: impl Into<String>,
        model: impl Into<String>,
        gates: GateResults,
        memory: Option<MemorySummary>,
    ) -> Self {
        let mut flags: Vec<String> = gates
            .statuses()
            .into_iter()
            .filter(|&(_, passed)| !passed)
            .map(|(name, _)| format!("FAIL_{}", name.to_uppercase()))
            .collect();
        if memory.as_ref().is_some_and(|m| m.cap_exceeded) {
            flags.push("MEMORY_CAP_EXCEEDED".to_owned());
        }
        let ok = flags.is_empty();
        let peak_drm_vram_gib = memory.as_ref().map(|m| m.peak_drm_vram_gib);
        let peak_rss_gib = memory.as_ref().map(|m| m.peak_rss_gib);

        Self {
            schema_version: QUALIFY_SCHEMA_VERSION,
            timestamp_utc: timestamp_iso8601_utc(),
            base_url: base_url.into(),
            model: model.into(),
            ok,
            flags,
            gates,
            memory,
            peak_drm_vram_gib,
            peak_rss_gib,
        }
    }

    /// Writes this report atomically as pretty-printed JSON to `path`, creating parent directories if needed.
    pub fn write_json(&self, path: &Path) -> Result<()> {
        let rendered = serde_json::to_string_pretty(self)
            .context("failed to serialize QualifyReport to JSON")?;
        xedeek_core::write_atomic(path, format!("{rendered}\n").as_bytes())
            .with_context(|| format!("failed to write qualification report to {}", path.display()))
    }
}

/// Formats a concise human-readable terminal summary table for [`QualifyReport`].
#[must_use]
pub fn format_qualify_summary(report: &QualifyReport) -> String {
    let mut out = String::with_capacity(512);
    let verdict = if report.ok { "PASS" } else { "FAIL" };
    let _ = writeln!(
        out,
        "XeDeek Qualification: {verdict} | model={} | endpoint={}",
        report.model, report.base_url
    );
    let _ = writeln!(out, "{:<12} {:<6} DETAILS", "GATE", "STATUS");
    let _ = writeln!(out, "{}", "-".repeat(72));

    let load_detail = report.gates.load.error.as_deref().map_or_else(
        || {
            let listed = report
                .gates
                .load
                .listed_models
                .as_deref()
                .map_or_else(String::new, |m| m.join(", "));
            format!("models=[{listed}]")
        },
        |e| format!("error={e}"),
    );
    let _ = writeln!(
        out,
        "{:<12} {:<6} {load_detail}",
        "load",
        pass_fail(report.gates.load.passed)
    );

    let chat_detail = report.gates.chat.error.as_deref().map_or_else(
        || {
            format!(
                "finish={} fffd={} looping={} tokens={}",
                report.gates.chat.finish_reason.as_deref().unwrap_or("-"),
                report.gates.chat.fffd_count.unwrap_or(0),
                report.gates.chat.looping.unwrap_or(false),
                report
                    .gates
                    .chat
                    .completion_tokens
                    .map_or_else(|| "-".to_owned(), |n| n.to_string()),
            )
        },
        |e| format!("error={e}"),
    );
    let _ = writeln!(
        out,
        "{:<12} {:<6} {chat_detail}",
        "chat",
        pass_fail(report.gates.chat.passed)
    );

    let reasoning_detail = report.gates.reasoning.error.as_deref().map_or_else(
        || {
            format!(
                "think_sep={} exact_match={} fffd={} looping={}",
                report.gates.reasoning.has_think_separation.unwrap_or(false),
                report.gates.reasoning.exact_match.unwrap_or(false),
                report.gates.reasoning.fffd_count.unwrap_or(0),
                report.gates.reasoning.looping.unwrap_or(false),
            )
        },
        |e| format!("error={e}"),
    );
    let _ = writeln!(
        out,
        "{:<12} {:<6} {reasoning_detail}",
        "reasoning",
        pass_fail(report.gates.reasoning.passed)
    );

    let tools_detail = report.gates.tools.error.as_deref().map_or_else(
        || {
            format!(
                "invoked={} secret_found={} fffd={} looping={}",
                report.gates.tools.tool_invoked.unwrap_or(false),
                report.gates.tools.secret_found.unwrap_or(false),
                report.gates.tools.fffd_count.unwrap_or(0),
                report.gates.tools.looping.unwrap_or(false),
            )
        },
        |e| format!("error={e}"),
    );
    let _ = writeln!(
        out,
        "{:<12} {:<6} {tools_detail}",
        "tools",
        pass_fail(report.gates.tools.passed)
    );

    let needle_detail = report.gates.needle.error.as_deref().map_or_else(
        || {
            format!(
                "ctx={} t1_hit={} t2_hit={} t2_cached={}",
                report.gates.needle.target_ctx,
                report.gates.needle.turn1_passkey_found.unwrap_or(false),
                report.gates.needle.turn2_passkey_found.unwrap_or(false),
                report.gates.needle.turn2_cached_tokens.unwrap_or(0),
            )
        },
        |e| format!("error={e}"),
    );
    let _ = writeln!(
        out,
        "{:<12} {:<6} {needle_detail}",
        "needle",
        pass_fail(report.gates.needle.passed)
    );

    if let Some(ref mem) = report.memory {
        let mem_status = if mem.cap_exceeded { "FAIL" } else { "PASS" };
        let _ = writeln!(
            out,
            "{:<12} {:<6} pid={} samples={} drm={:.3} GiB rss={:.3} GiB total={:.3} GiB",
            "memory",
            mem_status,
            mem.pid,
            mem.samples,
            mem.peak_drm_vram_gib,
            mem.peak_rss_gib,
            mem.peak_total_gib,
        );
    }

    if !report.flags.is_empty() {
        let _ = writeln!(out, "Flags        : {}", report.flags.join(", "));
    }

    out
}

const fn pass_fail(passed: bool) -> &'static str {
    if passed {
        "PASS"
    } else {
        "FAIL"
    }
}
