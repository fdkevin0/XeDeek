//! JSON snapshot serializer for `/api/metrics` and `dashboard.html`.

use serde_json::{json, Value};

use crate::telemetry::hw_cost::round_metric;
use crate::telemetry::metrics_state::{DashboardSnapshot, MetricsState};
use crate::telemetry::metrics_types::{
    cache_tier_name, clamp_pos_finite, CompletedRequestRecord, REDACTED_DAEMON_ERROR,
};

fn opt_round(v: f64, dp: i32) -> Value {
    if v.is_finite() && v >= 0.0 {
        json!(round_metric(v, dp))
    } else {
        Value::Null
    }
}

fn waterfall_json(stages: [f64; 6]) -> Value {
    let total: f64 = stages.iter().sum();
    json!({
        "route_wait": round_metric(stages[0], 2),
        "cpu_cold": round_metric(stages[1], 2),
        "draft": round_metric(stages[2], 2),
        "lm_head": round_metric(stages[3], 2),
        "commit": round_metric(stages[4], 2),
        "submit_gap": round_metric(stages[5], 2),
        "total_step": round_metric(total, 2),
    })
}

fn render_hw_summary_blocks(snap: &DashboardSnapshot, gen_tot: u64) -> (Value, Value) {
    let (c, g) = (&snap.core.c, &snap.core.g);
    let inv_tok = if gen_tot > 0 {
        1.0 / (gen_tot as f64)
    } else {
        0.0
    };
    let pt = |v: f64, dp: i32| round_metric(v * inv_tok, dp);

    let cost_per_token = json!({
        "nvme_read_bytes_per_tok": pt(c.nvme_read_bytes_total as f64, 1),
        "nvme_write_bytes_per_tok": pt(c.nvme_write_bytes_total as f64, 1),
        "majflt_per_tok": pt(c.majflt_total as f64, 5),
        "ddr5_read_bytes_per_tok": pt(c.ddr5_read_bytes_total as f64, 1),
        "pcie_h2d_bytes_per_tok": pt(c.pcie_h2d_bytes_total as f64, 1),
        "pcie_d2h_bytes_per_tok": pt(c.pcie_d2h_bytes_total as f64, 1),
        "vram_read_bytes_per_tok": pt(c.vram_read_bytes_total as f64, 1),
        "gpu_joules_per_tok": pt((c.gpu_joules_uj_total as f64) * 1e-6, 5),
        "cpu_utime_ms_per_tok": pt((c.cpu_utime_us_total as f64) * 1e-3, 3),
        "cpu_stime_ms_per_tok": pt((c.cpu_stime_us_total as f64) * 1e-3, 3),
        "cpu_nivcsw_per_tok": pt(c.cpu_nivcsw_total as f64, 4),
    });

    let physics = json!({
        "cpu_dominated_layers_pct": opt_round(g.cpu_dominated_layers_pct, 2),
        "itl_p95_ms": round_metric(g.itl_p95_ms, 2),
        "max_stall_ms": round_metric(g.max_stall_ms, 2),
        "batch_cold_dedup_ratio": round_metric(g.batch_cold_dedup_ratio, 3),
        "eplb_hits_before_eviction": opt_round(g.eplb_hits_before_eviction, 2),
        "spin_wait_fallback_rate": opt_round(g.spin_wait_fallback_rate, 4),
        "host_ram_gb_s": round_metric(g.host_ram_gb_s, 2),
        "accept_len_hist": snap.core.accept_len_hist,
    });
    (cost_per_token, physics)
}

pub(crate) fn render_dashboard_json(state: &MetricsState) -> Value {
    let snap = state.dashboard_snapshot();
    let core = &snap.core;
    let (c, g, host, info) = (&core.c, &core.g, &core.host, &core.info);

    let req_total = c.req_stop + c.req_tool_calls + c.req_length + c.req_disconnect + c.req_error;
    let prefix_hit_ratio = if c.prompt_tokens_total > 0 {
        ((c.cached_tokens_total as f64) / (c.prompt_tokens_total as f64)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let rounds = c.spec_verify_rounds_total;
    let (spec_avg_k, spec_tok_per_step, inv_r) = if rounds > 0 {
        let rf = rounds as f64;
        (
            (c.spec_proposed_tokens_total as f64) / rf,
            ((c.spec_accepted_tokens_total + rounds) as f64) / rf,
            1e-3 / rf,
        )
    } else {
        (g.avg_k, g.tokens_per_step, 0.0)
    };
    let wf = [
        c.verify_route_wait_us_total,
        c.verify_cpu_cold_us_total,
        c.draft_us_total,
        c.lm_head_us_total,
        c.commit_us_total,
        c.submit_gap_us_total,
    ]
    .map(|us| (us as f64) * inv_r);

    let (last_ms_per_step, wf_last) = snap.recent.last().map_or((0.0, [0.0; 6]), |r| {
        let ms_per_step = if r.ms_per_step.is_finite() && r.ms_per_step > 0.0 {
            r.ms_per_step
        } else if r.spec_verify_rounds > 0 && r.decode_ms.is_finite() && r.decode_ms > 0.0 {
            r.decode_ms / (r.spec_verify_rounds as f64)
        } else {
            0.0
        };
        let stages = if r.spec_verify_rounds > 0 {
            let inv = 1.0 / (r.spec_verify_rounds as f64);
            [
                r.route_wait_ms,
                r.cpu_cold_ms,
                r.draft_ms,
                r.lm_head_ms,
                r.commit_ms,
                r.submit_gap_ms,
            ]
            .map(|v| clamp_pos_finite(v) * inv)
        } else {
            [0.0; 6]
        };
        (ms_per_step, stages)
    });

    let q_block = |q: [f64; 3], dp: i32| {
        json!({
            "p50": round_metric(q[0], dp),
            "p95": round_metric(q[1], dp),
            "p99": round_metric(q[2], dp),
        })
    };
    let headroom = host
        .gpu_vram_resident_bytes
        .filter(|_| info.vram_cap_bytes > 0)
        .map(|res| info.vram_cap_bytes.saturating_sub(res));
    let (cost_per_token, physics) = render_hw_summary_blocks(&snap, c.generated_tokens_total);
    let recent_arr: Vec<Value> = snap.recent.iter().map(recent_record_to_json).collect();

    let us_s = |u: u64| round_metric((u as f64) * 1e-6, 6);
    let opt_m = |o: Option<f64>, dp: i32| o.map(|v| round_metric(v, dp));
    let mut public_daemon = core.daemon.clone();
    if public_daemon.last_error.is_some() {
        public_daemon.last_error = Some(REDACTED_DAEMON_ERROR.to_owned());
    }

    json!({
        "prewarm_complete": core.prewarm_complete,
        "daemon": public_daemon,
        "runtime": {
            "model_name": info.model_name,
            "max_ctx": info.max_ctx,
            "hot_cap": info.hot_cap,
            "num_experts": info.num_experts,
            "moe_quant": info.moe_quant,
            "vram_used_bytes": info.vram_used_bytes,
            "vram_cap_bytes": info.vram_cap_bytes,
            "dflash2_enabled": info.dflash2_enabled,
            "uptime_s": round_metric(snap.uptime_s, 1),
        },
        "active": {
            "active_requests": core.active.requests,
            "queued_requests": core.queued_requests,
            "prompt_tokens": core.active.prompt_tokens,
            "cached_tokens": core.active.cached_tokens,
            "gen_tokens": core.active.gen_tokens,
            "kv_cache_usage_ratio": round_metric(core.kv_cache_usage_ratio, 4),
            "elapsed_s": round_metric(core.active.elapsed_s, 2),
            "live_tok_s": round_metric(core.active.live_tok_s, 2),
        },
        "requests": {
            "total": req_total,
            "stop": c.req_stop,
            "tool_calls": c.req_tool_calls,
            "length": c.req_length,
            "disconnect": c.req_disconnect,
            "error": c.req_error,
        },
        "rejections": {
            "http_400": core.http_rejections[0],
            "http_429": core.http_rejections[1],
            "http_503": core.http_rejections[2],
        },
        "slo": {
            "ttft_ms": q_block(snap.ttft_ms_q, 2),
            "tpot_ms": q_block(snap.tpot_ms_q, 2),
            "itl_ms": q_block(snap.itl_ms_q, 2),
            "duration_s": q_block(snap.duration_s_q, 3),
            "queue_ms": q_block(snap.queue_ms_q, 2),
        },
        "hardware": {
            "gpu_vram_total_bytes": host.gpu_vram_total_bytes,
            "gpu_vram_resident_bytes": host.gpu_vram_resident_bytes,
            "gpu_vram_headroom_bytes": headroom,
            "gpu_gtt_resident_bytes": host.gpu_gtt_resident_bytes,
            "gpu_system_resident_bytes": host.gpu_system_resident_bytes,
            "drm_gtt_spill_mb": opt_m(host.drm_gtt_spill_mb, 3),
            "gpu_ccs_busy_ratio": opt_m(host.gpu_ccs_busy_ratio, 4),
            "gpu_bcs_busy_ratio": opt_m(host.gpu_bcs_busy_ratio, 4),
            "gpu_clock_mhz": host.gpu_clock_mhz,
            "gpu_throttled": host.gpu_throttled,
            "gpu_temp_pkg_c": opt_m(host.gpu_temp_pkg_c, 2),
            "gpu_temp_vram_c": opt_m(host.gpu_temp_vram_c, 2),
            "gpu_energy_joules": opt_m(host.gpu_energy_joules_total, 3),
            "cpu_temp_c": opt_m(host.cpu_temp_c, 2),
        },
        "cost_per_token": cost_per_token,
        "physics": physics,
        "speculative": {
            "proposed_total": c.spec_proposed_tokens_total,
            "accepted_total": c.spec_accepted_tokens_total,
            "verify_rounds_total": rounds,
            "avg_k": round_metric(spec_avg_k, 2),
            "tokens_per_step": round_metric(spec_tok_per_step, 2),
            "rls_slope_ms": round_metric(g.adaptive_k_rls_slope_ms, 4),
            "k_hist": core.spec_draft_k,
        },
        "residency": {
            "dec_hit_rate": opt_round(g.decode_vram_hit_rate, 4),
            "pre_hit_rate": opt_round(g.prefill_vram_hit_rate, 4),
            "swaps_per_round": round_metric(g.eplb_swaps_per_round, 4),
            "prefill_promotions_total": c.prefill_promotions_total,
            "decode_promotions_total": c.decode_promotions_total,
            "eplb_promotions_total": c.eplb_promotions_total,
            "l3_prefetch_recall": opt_round(g.l3_prefetch_recall, 4),
        },
        "last_ms_per_step": round_metric(last_ms_per_step, 2),
        "waterfall_ms": waterfall_json(wf),
        "waterfall_ms_last": waterfall_json(wf_last),
        "cache_tiers": {
            "l1": c.prefix_tier_l1,
            "l2": c.prefix_tier_l2,
            "l3": c.prefix_tier_l3,
            "miss": c.prefix_tier_miss,
        },
        "counters": {
            "prompt_tokens_total": c.prompt_tokens_total,
            "cached_tokens_total": c.cached_tokens_total,
            "generated_tokens_total": c.generated_tokens_total,
            "verify_route_wait_seconds_total": us_s(c.verify_route_wait_us_total),
            "verify_cpu_cold_seconds_total": us_s(c.verify_cpu_cold_us_total),
            "draft_seconds_total": us_s(c.draft_us_total),
            "lm_head_seconds_total": us_s(c.lm_head_us_total),
            "commit_seconds_total": us_s(c.commit_us_total),
            "submit_gap_seconds_total": us_s(c.submit_gap_us_total),
            "session_log_dropped_total": core.session_log_dropped,
            "prefix_cache_hit_ratio": round_metric(prefix_hit_ratio, 4),
            "l3_hits": c.l3_hits,
            "l3_entries": c.l3_entries,
            "l3_disk_bytes": c.l3_disk_bytes,
        },
        "last": {
            "ttft_ms": round_metric(g.ttft_ms, 2),
            "decode_tok_s": round_metric(g.decode_tok_s, 2),
            "accept_rate": round_metric(g.accept_rate, 4),
            "vram_hit_rate": opt_round(g.vram_hit_rate, 4),
            "eplb_swaps_per_round": round_metric(g.eplb_swaps_per_round, 4),
            "adaptive_k_rls_slope_ms": round_metric(g.adaptive_k_rls_slope_ms, 4),
            "l3_prefetch_recall_ratio": opt_round(g.l3_prefetch_recall, 4),
        },
        "host": {
            "mem_total_bytes": host.mem_total_bytes,
            "mem_available_bytes": host.mem_available_bytes,
            "mem_used_bytes": host.mem_total_bytes.saturating_sub(host.mem_available_bytes),
            "page_cache_bytes": host.page_cache_bytes,
            "disk_read_bytes_total": host.disk_read_bytes_total,
            "disk_write_bytes_total": host.disk_write_bytes_total,
            "disk_read_mb_s": round_metric(host.disk_read_mb_s, 2),
        },
        "recent_requests": recent_arr,
    })
}

fn recent_record_to_json(r: &CompletedRequestRecord) -> Value {
    let mut val = json!({
        "timestamp": r.timestamp,
        "client": r.client,
        "stream": r.stream,
        "prompt_tokens": r.prompt_tokens,
        "cached_tokens": r.cached_tokens,
        "gen_tokens": r.gen_tokens,
        "queue_wait_ms": round_metric(r.queue_wait_ms, 2),
        "ttft_ms": round_metric(r.ttft_ms, 2),
        "decode_tok_s": round_metric(r.decode_tok_s, 2),
        "accept_rate": round_metric(r.accept_rate, 4),
        "temperature": round_metric(f64::from(r.temperature), 2),
        "finish_reason": r.finish_reason,
        "wall_s": round_metric(r.wall_s, 3),
        "hw": r.hw.to_json_value(r.gen_tokens),
    });
    let Some(item) = val.as_object_mut() else {
        return val;
    };

    for (k, v, dp) in [
        ("prefill_ms", r.prefill_ms, 2),
        ("avg_k", r.avg_k, 2),
        ("tokens_per_step", r.tokens_per_step, 2),
        ("ms_per_step", r.ms_per_step, 2),
        ("prefix_restore_ms", r.prefix_restore_ms, 2),
        ("route_wait_ms", r.route_wait_ms, 2),
        ("cpu_cold_ms", r.cpu_cold_ms, 2),
        ("draft_ms", r.draft_ms, 2),
        ("lm_head_ms", r.lm_head_ms, 2),
        ("commit_ms", r.commit_ms, 2),
        ("submit_gap_ms", r.submit_gap_ms, 2),
        ("adaptive_k_rls_slope_ms", r.adaptive_k_rls_slope_ms, 3),
        ("host_ram_gb_s", r.host_ram_gb_s, 2),
    ] {
        if v > 0.0 {
            item.insert(k.into(), json!(round_metric(v, dp)));
        }
    }
    for (k, v) in [
        ("vram_hit_rate", r.vram_hit_rate),
        ("decode_vram_hit_rate", r.decode_vram_hit_rate),
        ("prefill_vram_hit_rate", r.prefill_vram_hit_rate),
        ("l3_prefetch_recall", r.l3_prefetch_recall),
    ] {
        if v >= 0.0 {
            item.insert(k.into(), json!(round_metric(v, 4)));
        }
    }
    let tier = cache_tier_name(r.cache_tier);
    if !tier.is_empty() {
        item.insert("cache_tier".into(), json!(tier));
    }
    for (k, v) in [
        ("prefill_promotions", r.prefill_promotions),
        ("decode_promotions", r.decode_promotions),
    ] {
        if v > 0 {
            item.insert(k.into(), json!(v));
        }
    }
    if r.spec_verify_rounds > 0 {
        let spr = round_metric(
            (r.decode_promotions as f64) / (r.spec_verify_rounds as f64),
            3,
        );
        item.insert("swaps_per_round".into(), json!(spr));
    }
    if r.k_hist[1..].iter().any(|&c| c > 0) {
        item.insert("k_hist".into(), json!(r.k_hist));
    }
    val
}
