//! JSON snapshot serializer for `/api/metrics` and `dashboard.html`.

use std::sync::atomic::Ordering;

use serde_json::{json, Map, Value};

use crate::telemetry::histogram::AtomicHistogram;
use crate::telemetry::hw_cost::{round_metric, HardwareCostMetrics};
use crate::telemetry::metrics_state::{
    for_each_hw_u64_counter, for_each_waterfall_stage, MetricsState, ServerMetrics,
};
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

fn quantiles_json<const N: usize>(h: &AtomicHistogram<N>, scale: f64, dp: i32) -> Value {
    let q = |p| round_metric(h.quantile(p) * scale, dp);
    json!({ "p50": q(0.50), "p95": q(0.95), "p99": q(0.99) })
}

fn render_cost_per_token(state: &MetricsState, gen_tot: u64) -> Value {
    let c = &state.counters;
    let mut totals = HardwareCostMetrics {
        gpu_joules: (c.gpu_joules_uj_total.get() as f64) * 1e-6,
        cpu_utime_ms: (c.cpu_utime_us_total.get() as f64) * 1e-3,
        cpu_stime_ms: (c.cpu_stime_us_total.get() as f64) * 1e-3,
        ..HardwareCostMetrics::default()
    };
    macro_rules! fill_hw_totals {
        ($(($counter:ident, $hw_field:ident, $_name:literal, $_help:literal),)*) => {
            $(totals.$hw_field = c.$counter.get();)*
        };
    }
    for_each_hw_u64_counter!(fill_hw_totals);
    let mut out = Map::new();
    if let Some(per_tok) = totals.to_json_value(gen_tot as usize)["per_token"].as_object() {
        for (k, v) in per_tok {
            out.insert(format!("{k}_per_tok"), v.clone());
        }
    }
    let inv_tok = if gen_tot > 0 {
        1.0 / (gen_tot as f64)
    } else {
        0.0
    };
    out.insert(
        "majflt_per_tok".into(),
        json!(round_metric((totals.majflt as f64) * inv_tok, 5)),
    );
    out.insert(
        "cpu_nivcsw_per_tok".into(),
        json!(round_metric((totals.cpu_nivcsw as f64) * inv_tok, 4)),
    );
    Value::Object(out)
}

impl ServerMetrics {
    /// Renders the JSON payload consumed by `dashboard.html` at `/api/metrics`.
    #[must_use]
    pub fn render_json(&self) -> Value {
        render_dashboard_json(&self.state)
    }
}

fn render_dashboard_json(state: &MetricsState) -> Value {
    let uptime_s = state.epoch.elapsed().as_secs_f64();
    let (info, recent) = state.runtime_info_and_recent();
    let host = state.sample_host(false);
    let status = state.runtime_status();
    let mut public_daemon = state.daemon_lifecycle();
    if public_daemon.last_error.is_some() {
        public_daemon.last_error = Some(REDACTED_DAEMON_ERROR.to_owned());
    }
    let active = state.active_summary();
    let kv_usage = state.kv_cache_usage_ratio(&active, info.max_ctx);
    let (c, h) = (&state.counters, &state.hist);

    let (req_stop, req_tool, req_len, req_disc, req_err) = (
        c.req_stop.get(),
        c.req_tool_calls.get(),
        c.req_length.get(),
        c.req_disconnect.get(),
        c.req_error.get(),
    );
    let req_total = req_stop + req_tool + req_len + req_disc + req_err;
    let gen_tot = c.generated_tokens_total.get();
    macro_rules! wf_us_array {
        ($(($counter:ident, $_rec_field:ident, $_name:literal, $_help:literal),)*) => {
            [$(c.$counter.get()),*]
        };
    }
    let wf_us = for_each_waterfall_stage!(wf_us_array);
    let rounds = c.spec_verify_rounds_total.get();
    let inv_r = if rounds > 0 {
        1e-3 / (rounds as f64)
    } else {
        0.0
    };
    let wf = wf_us.map(|us| (us as f64) * inv_r);
    let (last_ms_per_step, wf_last) = last_request_waterfall(&recent);
    let recent_arr: Vec<Value> = recent.iter().map(recent_record_to_json).collect();

    json!({
        "prewarm_complete": status.prewarm_complete,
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
            "uptime_s": round_metric(uptime_s, 1),
        },
        "active": {
            "active_requests": active.requests,
            "queued_requests": state.queued_requests.load(Ordering::Relaxed),
            "prompt_tokens": active.prompt_tokens,
            "cached_tokens": active.cached_tokens,
            "gen_tokens": active.gen_tokens,
            "kv_cache_usage_ratio": round_metric(kv_usage, 4),
            "elapsed_s": round_metric(active.elapsed_s, 2),
            "live_tok_s": round_metric(active.live_tok_s, 2),
        },
        "requests": {
            "total": req_total,
            "stop": req_stop,
            "tool_calls": req_tool,
            "length": req_len,
            "disconnect": req_disc,
            "error": req_err,
        },
        "rejections": {
            "http_400": state.http_rejections[0].get(),
            "http_429": state.http_rejections[1].get(),
            "http_503": state.http_rejections[2].get(),
        },
        "slo": {
            "ttft_ms": quantiles_json(&h.ttft_s, 1000.0, 2),
            "tpot_ms": quantiles_json(&h.tpot_s, 1000.0, 2),
            "itl_ms": quantiles_json(&h.itl_s, 1000.0, 2),
            "duration_s": quantiles_json(&h.duration_s, 1.0, 3),
            "queue_ms": quantiles_json(&h.queue_s, 1000.0, 2),
        },
        "hardware": render_hardware_json(&host, info.vram_cap_bytes),
        "cost_per_token": render_cost_per_token(state, gen_tot),
        "physics": render_physics_json(state),
        "speculative": render_speculative_json(state),
        "residency": render_residency_json(state),
        "last_ms_per_step": round_metric(last_ms_per_step, 2),
        "waterfall_ms": waterfall_json(wf),
        "waterfall_ms_last": waterfall_json(wf_last),
        "cache_tiers": {
            "l1": c.prefix_tier_l1.get(),
            "l2": c.prefix_tier_l2.get(),
            "miss": c.prefix_tier_miss.get(),
        },
        "counters": render_counters_json(state, &wf_us, status.session_log_dropped),
        "last": render_last_json(state),
        "host": render_host_json(&host),
        "recent_requests": recent_arr,
    })
}

fn render_residency_json(state: &MetricsState) -> Value {
    let (c, g) = (&state.counters, &state.gauges);
    json!({
        "dec_hit_rate": opt_round(g.decode_vram_hit_rate.get(), 4),
        "pre_hit_rate": opt_round(g.prefill_vram_hit_rate.get(), 4),
        "swaps_per_round": round_metric(g.eplb_swaps_per_round.get(), 4),
        "prefill_promotions_total": c.prefill_promotions_total.get(),
        "decode_promotions_total": c.decode_promotions_total.get(),
        "eplb_promotions_total": c.eplb_promotions_total.get(),
        "l3_prefetch_recall": opt_round(g.l3_prefetch_recall.get(), 4),
    })
}

fn render_last_json(state: &MetricsState) -> Value {
    let g = &state.gauges;
    json!({
        "ttft_ms": round_metric(g.ttft_ms.get(), 2),
        "decode_tok_s": round_metric(g.decode_tok_s.get(), 2),
        "accept_rate": round_metric(g.accept_rate.get(), 4),
        "vram_hit_rate": opt_round(g.vram_hit_rate.get(), 4),
        "eplb_swaps_per_round": round_metric(g.eplb_swaps_per_round.get(), 4),
        "adaptive_k_rls_slope_ms": round_metric(g.adaptive_k_rls_slope_ms.get(), 4),
        "l3_prefetch_recall_ratio": opt_round(g.l3_prefetch_recall.get(), 4),
    })
}

fn render_host_json(host: &super::HostTelemetry) -> Value {
    json!({
        "mem_total_bytes": host.mem_total_bytes,
        "mem_available_bytes": host.mem_available_bytes,
        "mem_used_bytes": host.mem_total_bytes.saturating_sub(host.mem_available_bytes),
        "page_cache_bytes": host.page_cache_bytes,
        "disk_read_bytes_total": host.disk_read_bytes_total,
        "disk_write_bytes_total": host.disk_write_bytes_total,
        "disk_read_mb_s": round_metric(host.disk_read_mb_s, 2),
    })
}

fn last_request_waterfall(recent: &[CompletedRequestRecord]) -> (f64, [f64; 6]) {
    recent.last().map_or((0.0, [0.0; 6]), |r| {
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
    })
}

fn render_hardware_json(host: &super::HostTelemetry, vram_cap_bytes: u64) -> Value {
    let headroom = host
        .gpu_vram_resident_bytes
        .filter(|_| vram_cap_bytes > 0)
        .map(|res| vram_cap_bytes.saturating_sub(res));
    let opt_m = |o: Option<f64>, dp: i32| o.map(|v| round_metric(v, dp));
    json!({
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
    })
}

fn render_physics_json(state: &MetricsState) -> Value {
    let g = &state.gauges;
    let accept_len_hist: [u64; 9] = std::array::from_fn(|i| state.accept_len_hist_total[i].get());
    json!({
        "cpu_dominated_layers_pct": opt_round(g.cpu_dominated_layers_pct.get(), 2),
        "itl_p95_ms": round_metric(g.itl_p95_ms.get(), 2),
        "max_stall_ms": round_metric(g.max_stall_ms.get(), 2),
        "batch_cold_dedup_ratio": round_metric(g.batch_cold_dedup_ratio.get(), 3),
        "eplb_hits_before_eviction": opt_round(g.eplb_hits_before_eviction.get(), 2),
        "spin_wait_fallback_rate": opt_round(g.spin_wait_fallback_rate.get(), 4),
        "host_ram_gb_s": round_metric(g.host_ram_gb_s.get(), 2),
        "accept_len_hist": accept_len_hist,
    })
}

fn render_speculative_json(state: &MetricsState) -> Value {
    let (c, g) = (&state.counters, &state.gauges);
    let rounds = c.spec_verify_rounds_total.get();
    let proposed = c.spec_proposed_tokens_total.get();
    let accepted = c.spec_accepted_tokens_total.get();
    let (spec_avg_k, spec_tok_per_step) = if rounds > 0 {
        let rf = rounds as f64;
        ((proposed as f64) / rf, ((accepted + rounds) as f64) / rf)
    } else {
        (g.avg_k.get(), g.tokens_per_step.get())
    };
    let k_hist: [u64; 8] = std::array::from_fn(|i| state.spec_draft_k_total[i + 1].get());
    json!({
        "proposed_total": proposed,
        "accepted_total": accepted,
        "verify_rounds_total": rounds,
        "avg_k": round_metric(spec_avg_k, 2),
        "tokens_per_step": round_metric(spec_tok_per_step, 2),
        "rls_slope_ms": round_metric(g.adaptive_k_rls_slope_ms.get(), 4),
        "k_hist": k_hist,
    })
}

fn render_counters_json(state: &MetricsState, wf_us: &[u64; 6], session_log_dropped: u64) -> Value {
    let c = &state.counters;
    let prompt_tot = c.prompt_tokens_total.get();
    let cached_tot = c.cached_tokens_total.get();
    let gen_tot = c.generated_tokens_total.get();
    let prefix_hit_ratio = if prompt_tot > 0 {
        ((cached_tot as f64) / (prompt_tot as f64)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let us_s = |u: u64| round_metric((u as f64) * 1e-6, 6);
    json!({
        "prompt_tokens_total": prompt_tot,
        "cached_tokens_total": cached_tot,
        "generated_tokens_total": gen_tot,
        "verify_route_wait_seconds_total": us_s(wf_us[0]),
        "verify_cpu_cold_seconds_total": us_s(wf_us[1]),
        "draft_seconds_total": us_s(wf_us[2]),
        "lm_head_seconds_total": us_s(wf_us[3]),
        "commit_seconds_total": us_s(wf_us[4]),
        "submit_gap_seconds_total": us_s(wf_us[5]),
        "session_log_dropped_total": session_log_dropped,
        "prefix_cache_hit_ratio": round_metric(prefix_hit_ratio, 4),
        "l2_hits": c.l2_hits.get(),
        "l2_entries": c.l2_entries.get(),
        "l2_disk_bytes": c.l2_disk_bytes.get(),
        "vision_cache_hits": c.vision_cache_hits.get(),
        "vision_cache_misses": c.vision_cache_misses.get(),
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
