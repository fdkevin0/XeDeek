//! JSON snapshot serializer for `/api/metrics` and `dashboard.html`.

use serde_json::{json, Map, Value};

use crate::telemetry::hw_cost::round_metric;
use crate::telemetry::metrics_state::{DashboardSnapshot, MetricsState};
use crate::telemetry::metrics_types::{
    cache_tier_name, CompletedRequestRecord, REDACTED_DAEMON_ERROR,
};

fn render_hw_summary_blocks(snap: &DashboardSnapshot, gen_tot: u64) -> (Value, Value) {
    let core = &snap.core;
    let inv_tok = if gen_tot > 0 {
        1.0 / (gen_tot as f64)
    } else {
        0.0
    };
    let gpu_j = (snap.gpu_joules_uj_total as f64) * 1e-6;
    let cpu_u_ms = (core.cpu_utime_us_total as f64) * 1e-3;
    let cpu_s_ms = (core.cpu_stime_us_total as f64) * 1e-3;

    let cost_per_token = json!({
        "nvme_read_bytes_per_tok": round_metric((core.nvme_read_bytes_total as f64) * inv_tok, 1),
        "nvme_write_bytes_per_tok": round_metric((core.nvme_write_bytes_total as f64) * inv_tok, 1),
        "majflt_per_tok": round_metric((core.majflt_total as f64) * inv_tok, 5),
        "ddr5_read_bytes_per_tok": round_metric((core.ddr5_read_bytes_total as f64) * inv_tok, 1),
        "pcie_h2d_bytes_per_tok": round_metric((core.pcie_h2d_bytes_total as f64) * inv_tok, 1),
        "pcie_d2h_bytes_per_tok": round_metric((core.pcie_d2h_bytes_total as f64) * inv_tok, 1),
        "vram_read_bytes_per_tok": round_metric((core.vram_read_bytes_total as f64) * inv_tok, 1),
        "gpu_joules_per_tok": round_metric(gpu_j * inv_tok, 5),
        "cpu_utime_ms_per_tok": round_metric(cpu_u_ms * inv_tok, 3),
        "cpu_stime_ms_per_tok": round_metric(cpu_s_ms * inv_tok, 3),
        "cpu_nivcsw_per_tok": round_metric((core.cpu_nivcsw_total as f64) * inv_tok, 4),
    });

    let opt = |v: f64, dp: i32| {
        if v.is_finite() && v >= 0.0 {
            json!(round_metric(v, dp))
        } else {
            Value::Null
        }
    };
    let physics = json!({
        "cpu_dominated_layers_pct": opt(core.last_cpu_dominated_layers_pct, 2),
        "itl_p95_ms": round_metric(snap.last_itl_p95_ms, 2),
        "max_stall_ms": round_metric(core.last_max_stall_ms, 2),
        "batch_cold_dedup_ratio": round_metric(core.last_batch_cold_dedup_ratio, 3),
        "eplb_hits_before_eviction": opt(core.last_eplb_hits_before_eviction, 2),
        "spin_wait_fallback_rate": opt(core.last_spin_wait_fallback_rate, 4),
        "host_ram_gb_s": round_metric(core.last_host_ram_gb_s, 2),
        "accept_len_hist": core.accept_len_hist,
    });
    (cost_per_token, physics)
}

pub(crate) fn render_dashboard_json(state: &MetricsState) -> Value {
    let snap = state.dashboard_snapshot();
    let core = &snap.core;
    let host = &core.host;
    let info = &core.info;

    let req_total = core.req_stop
        + core.req_tool_calls
        + core.req_length
        + core.req_disconnect
        + core.req_error;

    let prefix_hit_ratio = if core.prompt_tokens_total > 0 {
        ((core.cached_tokens_total as f64) / (core.prompt_tokens_total as f64)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mem_used = host
        .mem_total_bytes
        .saturating_sub(host.mem_available_bytes);
    let recent_arr: Vec<Value> = snap.recent.iter().map(recent_record_to_json).collect();
    let k_hist_arr = core.spec_draft_k.to_vec();

    let spec_avg_k = if core.spec_verify_rounds_total > 0 {
        (core.spec_proposed_tokens_total as f64) / (core.spec_verify_rounds_total as f64)
    } else {
        snap.last_avg_k
    };
    let spec_tok_per_step = if core.spec_verify_rounds_total > 0 {
        ((core.spec_accepted_tokens_total + core.spec_verify_rounds_total) as f64)
            / (core.spec_verify_rounds_total as f64)
    } else {
        snap.last_tokens_per_step
    };

    let inv_r = if core.spec_verify_rounds_total > 0 {
        1e-3 / (core.spec_verify_rounds_total as f64)
    } else {
        0.0
    };
    let wf_route = (core.verify_route_wait_us_total as f64) * inv_r;
    let wf_cold = (core.verify_cpu_cold_us_total as f64) * inv_r;
    let wf_draft = (core.draft_us_total as f64) * inv_r;
    let wf_lm = (core.lm_head_us_total as f64) * inv_r;
    let wf_commit = (core.commit_us_total as f64) * inv_r;
    let wf_gap = (core.submit_gap_us_total as f64) * inv_r;
    let wf_total = wf_route + wf_cold + wf_draft + wf_lm + wf_commit + wf_gap;

    let (
        last_ms_per_step,
        wf_last_route,
        wf_last_cold,
        wf_last_draft,
        wf_last_lm,
        wf_last_commit,
        wf_last_gap,
    ) = if let Some(r) = snap.recent.last() {
        let ms_per_step = if r.ms_per_step.is_finite() && r.ms_per_step > 0.0 {
            r.ms_per_step
        } else if r.spec_verify_rounds > 0 && r.decode_ms.is_finite() && r.decode_ms > 0.0 {
            r.decode_ms / (r.spec_verify_rounds as f64)
        } else {
            0.0
        };
        let clamp_pos = |v: f64| if v.is_finite() && v > 0.0 { v } else { 0.0 };
        if r.spec_verify_rounds > 0 {
            let inv_last = 1.0 / (r.spec_verify_rounds as f64);
            (
                ms_per_step,
                clamp_pos(r.route_wait_ms) * inv_last,
                clamp_pos(r.cpu_cold_ms) * inv_last,
                clamp_pos(r.draft_ms) * inv_last,
                clamp_pos(r.lm_head_ms) * inv_last,
                clamp_pos(r.commit_ms) * inv_last,
                clamp_pos(r.submit_gap_ms) * inv_last,
            )
        } else {
            (ms_per_step, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        }
    } else {
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };
    let wf_last_total =
        wf_last_route + wf_last_cold + wf_last_draft + wf_last_lm + wf_last_commit + wf_last_gap;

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

    let host_json = json!({
        "mem_total_bytes": host.mem_total_bytes,
        "mem_available_bytes": host.mem_available_bytes,
        "mem_used_bytes": mem_used,
        "page_cache_bytes": host.page_cache_bytes,
        "disk_read_bytes_total": host.disk_read_bytes_total,
        "disk_write_bytes_total": host.disk_write_bytes_total,
        "disk_read_mb_s": round_metric(host.disk_read_mb_s, 2),
    });

    let opt_rate = |v: f64| {
        if v >= 0.0 {
            json!(round_metric(v, 4))
        } else {
            Value::Null
        }
    };
    let (cost_per_token, physics) = render_hw_summary_blocks(&snap, core.generated_tokens_total);
    let counters = json!({
        "prompt_tokens_total": core.prompt_tokens_total,
        "cached_tokens_total": core.cached_tokens_total,
        "generated_tokens_total": core.generated_tokens_total,
        "verify_route_wait_seconds_total": round_metric((core.verify_route_wait_us_total as f64) * 1e-6, 6),
        "verify_cpu_cold_seconds_total": round_metric((core.verify_cpu_cold_us_total as f64) * 1e-6, 6),
        "draft_seconds_total": round_metric((core.draft_us_total as f64) * 1e-6, 6),
        "lm_head_seconds_total": round_metric((core.lm_head_us_total as f64) * 1e-6, 6),
        "commit_seconds_total": round_metric((core.commit_us_total as f64) * 1e-6, 6),
        "submit_gap_seconds_total": round_metric((core.submit_gap_us_total as f64) * 1e-6, 6),
        "session_log_dropped_total": core.session_log_dropped,
        "prefix_cache_hit_ratio": round_metric(prefix_hit_ratio, 4),
        "l3_hits": core.l3_hits,
        "l3_entries": core.l3_entries,
        "l3_disk_bytes": core.l3_disk_bytes,
    });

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
            "active_requests": core.active_requests,
            "queued_requests": core.queued_requests,
            "prompt_tokens": snap.active_prompt_tokens,
            "cached_tokens": snap.active_cached_tokens,
            "gen_tokens": snap.active_gen_tokens,
            "kv_cache_usage_ratio": round_metric(core.kv_cache_usage_ratio, 4),
            "elapsed_s": round_metric(snap.active_elapsed_s, 2),
            "live_tok_s": round_metric(core.active_live_tok_s, 2),
        },
        "requests": {
            "total": req_total,
            "stop": core.req_stop,
            "tool_calls": core.req_tool_calls,
            "length": core.req_length,
            "disconnect": core.req_disconnect,
            "error": core.req_error,
        },
        "rejections": {
            "http_400": core.http_rejections_400,
            "http_429": core.http_rejections_429,
            "http_503": core.http_rejections_503,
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
            "drm_gtt_spill_mb": host.drm_gtt_spill_mb.map(|v| round_metric(v, 3)),
            "gpu_ccs_busy_ratio": host.gpu_ccs_busy_ratio.map(|v| round_metric(v, 4)),
            "gpu_bcs_busy_ratio": host.gpu_bcs_busy_ratio.map(|v| round_metric(v, 4)),
            "gpu_clock_mhz": host.gpu_clock_mhz,
            "gpu_throttled": host.gpu_throttled,
            "gpu_temp_pkg_c": host.gpu_temp_pkg_c.map(|v| round_metric(v, 2)),
            "gpu_temp_vram_c": host.gpu_temp_vram_c.map(|v| round_metric(v, 2)),
            "gpu_energy_joules": host.gpu_energy_joules_total.map(|v| round_metric(v, 3)),
            "cpu_temp_c": host.cpu_temp_c.map(|v| round_metric(v, 2)),
        },
        "cost_per_token": cost_per_token,
        "physics": physics,
        "speculative": {
            "proposed_total": core.spec_proposed_tokens_total,
            "accepted_total": core.spec_accepted_tokens_total,
            "verify_rounds_total": core.spec_verify_rounds_total,
            "avg_k": round_metric(spec_avg_k, 2),
            "tokens_per_step": round_metric(spec_tok_per_step, 2),
            "rls_slope_ms": round_metric(core.last_adaptive_k_rls_slope_ms, 4),
            "k_hist": k_hist_arr,
        },
        "residency": {
            "dec_hit_rate": opt_rate(snap.last_decode_vram_hit_rate),
            "pre_hit_rate": opt_rate(snap.last_prefill_vram_hit_rate),
            "swaps_per_round": round_metric(core.last_eplb_swaps_per_round, 4),
            "prefill_promotions_total": snap.prefill_promotions_total,
            "decode_promotions_total": snap.decode_promotions_total,
            "eplb_promotions_total": core.eplb_promotions_total,
            "l3_prefetch_recall": opt_rate(core.last_l3_prefetch_recall),
        },
        "last_ms_per_step": round_metric(last_ms_per_step, 2),
        "waterfall_ms": {
            "route_wait": round_metric(wf_route, 2),
            "cpu_cold": round_metric(wf_cold, 2),
            "draft": round_metric(wf_draft, 2),
            "lm_head": round_metric(wf_lm, 2),
            "commit": round_metric(wf_commit, 2),
            "submit_gap": round_metric(wf_gap, 2),
            "total_step": round_metric(wf_total, 2),
        },
        "waterfall_ms_last": {
            "route_wait": round_metric(wf_last_route, 2),
            "cpu_cold": round_metric(wf_last_cold, 2),
            "draft": round_metric(wf_last_draft, 2),
            "lm_head": round_metric(wf_last_lm, 2),
            "commit": round_metric(wf_last_commit, 2),
            "submit_gap": round_metric(wf_last_gap, 2),
            "total_step": round_metric(wf_last_total, 2),
        },
        "cache_tiers": {
            "l1": core.prefix_tier_l1,
            "l2": core.prefix_tier_l2,
            "l3": core.prefix_tier_l3,
            "miss": core.prefix_tier_miss,
        },
        "counters": counters,
        "last": {
            "ttft_ms": round_metric(core.last_ttft_ms, 2),
            "decode_tok_s": round_metric(core.last_decode_tok_s, 2),
            "accept_rate": round_metric(core.last_accept_rate, 4),
            "vram_hit_rate": opt_rate(core.last_vram_hit_rate),
            "eplb_swaps_per_round": round_metric(core.last_eplb_swaps_per_round, 4),
            "adaptive_k_rls_slope_ms": round_metric(core.last_adaptive_k_rls_slope_ms, 4),
            "l3_prefetch_recall_ratio": opt_rate(core.last_l3_prefetch_recall),
        },
        "host": host_json,
        "recent_requests": recent_arr,
    })
}

fn recent_record_to_json(r: &CompletedRequestRecord) -> Value {
    let mut item = Map::new();
    item.insert("timestamp".into(), json!(r.timestamp));
    item.insert("client".into(), json!(r.client));
    item.insert("stream".into(), json!(r.stream));
    item.insert("prompt_tokens".into(), json!(r.prompt_tokens));
    item.insert("cached_tokens".into(), json!(r.cached_tokens));
    item.insert("gen_tokens".into(), json!(r.gen_tokens));
    item.insert(
        "queue_wait_ms".into(),
        json!(round_metric(r.queue_wait_ms, 2)),
    );
    item.insert("ttft_ms".into(), json!(round_metric(r.ttft_ms, 2)));
    if r.prefill_ms > 0.0 {
        item.insert("prefill_ms".into(), json!(round_metric(r.prefill_ms, 2)));
    }
    item.insert(
        "decode_tok_s".into(),
        json!(round_metric(r.decode_tok_s, 2)),
    );
    item.insert("accept_rate".into(), json!(round_metric(r.accept_rate, 4)));
    item.insert(
        "temperature".into(),
        json!(round_metric(f64::from(r.temperature), 2)),
    );
    item.insert("finish_reason".into(), json!(r.finish_reason));
    item.insert("wall_s".into(), json!(round_metric(r.wall_s, 3)));
    if r.vram_hit_rate >= 0.0 {
        item.insert(
            "vram_hit_rate".into(),
            json!(round_metric(r.vram_hit_rate, 4)),
        );
    }
    if r.decode_vram_hit_rate >= 0.0 {
        item.insert(
            "decode_vram_hit_rate".into(),
            json!(round_metric(r.decode_vram_hit_rate, 4)),
        );
    }
    if r.prefill_vram_hit_rate >= 0.0 {
        item.insert(
            "prefill_vram_hit_rate".into(),
            json!(round_metric(r.prefill_vram_hit_rate, 4)),
        );
    }
    if r.avg_k > 0.0 {
        item.insert("avg_k".into(), json!(round_metric(r.avg_k, 2)));
    }
    if r.tokens_per_step > 0.0 {
        item.insert(
            "tokens_per_step".into(),
            json!(round_metric(r.tokens_per_step, 2)),
        );
    }
    if r.ms_per_step > 0.0 {
        item.insert("ms_per_step".into(), json!(round_metric(r.ms_per_step, 2)));
    }
    let tier_sv = cache_tier_name(r.cache_tier);
    if !tier_sv.is_empty() {
        item.insert("cache_tier".into(), json!(tier_sv));
    }
    if r.prefix_restore_ms > 0.0 {
        item.insert(
            "prefix_restore_ms".into(),
            json!(round_metric(r.prefix_restore_ms, 2)),
        );
    }
    if r.route_wait_ms > 0.0 {
        item.insert(
            "route_wait_ms".into(),
            json!(round_metric(r.route_wait_ms, 2)),
        );
    }
    if r.cpu_cold_ms > 0.0 {
        item.insert("cpu_cold_ms".into(), json!(round_metric(r.cpu_cold_ms, 2)));
    }
    if r.draft_ms > 0.0 {
        item.insert("draft_ms".into(), json!(round_metric(r.draft_ms, 2)));
    }
    if r.lm_head_ms > 0.0 {
        item.insert("lm_head_ms".into(), json!(round_metric(r.lm_head_ms, 2)));
    }
    if r.commit_ms > 0.0 {
        item.insert("commit_ms".into(), json!(round_metric(r.commit_ms, 2)));
    }
    if r.submit_gap_ms > 0.0 {
        item.insert(
            "submit_gap_ms".into(),
            json!(round_metric(r.submit_gap_ms, 2)),
        );
    }
    if r.prefill_promotions > 0 {
        item.insert("prefill_promotions".into(), json!(r.prefill_promotions));
    }
    if r.decode_promotions > 0 {
        item.insert("decode_promotions".into(), json!(r.decode_promotions));
    }
    if r.spec_verify_rounds > 0 {
        let spr = round_metric(
            (r.decode_promotions as f64) / (r.spec_verify_rounds as f64),
            3,
        );
        item.insert("swaps_per_round".into(), json!(spr));
    }
    if r.adaptive_k_rls_slope_ms > 0.0 {
        item.insert(
            "adaptive_k_rls_slope_ms".into(),
            json!(round_metric(r.adaptive_k_rls_slope_ms, 3)),
        );
    }
    if r.l3_prefetch_recall >= 0.0 {
        item.insert(
            "l3_prefetch_recall".into(),
            json!(round_metric(r.l3_prefetch_recall, 4)),
        );
    }
    if r.k_hist[1..].iter().any(|&c| c > 0) {
        item.insert("k_hist".into(), json!(r.k_hist));
    }
    if r.host_ram_gb_s > 0.0 {
        item.insert(
            "host_ram_gb_s".into(),
            json!(round_metric(r.host_ram_gb_s, 2)),
        );
    }
    item.insert("hw".into(), r.hw.to_json_value(r.gen_tokens));
    Value::Object(item)
}
