//! `prometheus-client` registry and dynamic [`Collector`] for XeDeek metrics.

use std::fmt::Error;
use std::sync::Arc;

use prometheus_client::collector::Collector;
use prometheus_client::encoding::{DescriptorEncoder, EncodeMetric};
use prometheus_client::metrics::counter::ConstCounter;
use prometheus_client::metrics::gauge::ConstGauge;
use prometheus_client::metrics::MetricType;
use prometheus_client::registry::Registry;

use crate::telemetry::host_probe::HostTelemetry;
use crate::telemetry::metrics_state::MetricsState;
use crate::telemetry::metrics_types::{DaemonStateKind, ModelRuntimeInfo};

#[derive(Debug)]
struct XedeekCollector {
    state: Arc<MetricsState>,
}

fn emit_counter(
    enc: &mut DescriptorEncoder<'_>,
    name: &str,
    help: &str,
    val: u64,
) -> Result<(), Error> {
    let m = enc.encode_descriptor(name, help, None, MetricType::Counter)?;
    ConstCounter::new(val).encode(m)
}

fn emit_counter_f64(
    enc: &mut DescriptorEncoder<'_>,
    name: &str,
    help: &str,
    val: f64,
) -> Result<(), Error> {
    let m = enc.encode_descriptor(name, help, None, MetricType::Counter)?;
    ConstCounter::new(val).encode(m)
}

fn emit_gauge_i64(
    enc: &mut DescriptorEncoder<'_>,
    name: &str,
    help: &str,
    val: i64,
) -> Result<(), Error> {
    let m = enc.encode_descriptor(name, help, None, MetricType::Gauge)?;
    ConstGauge::new(val).encode(m)
}

fn emit_gauge_f64(
    enc: &mut DescriptorEncoder<'_>,
    name: &str,
    help: &str,
    val: f64,
) -> Result<(), Error> {
    let m = enc.encode_descriptor(name, help, None, MetricType::Gauge)?;
    ConstGauge::new(val).encode(m)
}

fn emit_model_counter(
    enc: &mut DescriptorEncoder<'_>,
    name: &str,
    help: &str,
    model: &str,
    val: u64,
) -> Result<(), Error> {
    let mut m = enc.encode_descriptor(name, help, None, MetricType::Counter)?;
    let labels = [("model", model)];
    let fam = m.encode_family(&labels)?;
    ConstCounter::new(val).encode(fam)
}

fn emit_model_gauge_i64(
    enc: &mut DescriptorEncoder<'_>,
    name: &str,
    help: &str,
    model: &str,
    val: i64,
) -> Result<(), Error> {
    let mut m = enc.encode_descriptor(name, help, None, MetricType::Gauge)?;
    let labels = [("model", model)];
    let fam = m.encode_family(&labels)?;
    ConstGauge::new(val).encode(fam)
}

fn emit_model_gauge_f64(
    enc: &mut DescriptorEncoder<'_>,
    name: &str,
    help: &str,
    model: &str,
    val: f64,
) -> Result<(), Error> {
    let mut m = enc.encode_descriptor(name, help, None, MetricType::Gauge)?;
    let labels = [("model", model)];
    let fam = m.encode_family(&labels)?;
    ConstGauge::new(val).encode(fam)
}

fn emit_model_histogram<const N: usize>(
    enc: &mut DescriptorEncoder<'_>,
    name: &str,
    help: &str,
    model: &str,
    hist: &crate::telemetry::histogram::AtomicHistogram<N>,
) -> Result<(), Error> {
    let mut m = enc.encode_descriptor(name, help, None, MetricType::Histogram)?;
    let labels = [("model", model)];
    let fam = m.encode_family(&labels)?;
    hist.encode(fam)
}

impl Collector for XedeekCollector {
    fn encode(&self, mut enc: DescriptorEncoder<'_>) -> Result<(), Error> {
        let s = self.state.prometheus_snapshot();
        let h = self.state.histograms();
        let host = &s.host;
        let info = &s.info;
        let model = info.model_name.as_str();

        {
            let mut m = enc.encode_descriptor(
                "xedeek_daemon_state",
                "Current daemon lifecycle state (1 for active state, 0 otherwise).",
                None,
                MetricType::Gauge,
            )?;
            for state in DaemonStateKind::ALL {
                let labels = [("state", state.as_str())];
                let fam = m.encode_family(&labels)?;
                ConstGauge::new(i64::from(s.daemon.state == state)).encode(fam)?;
            }
        }
        emit_gauge_i64(
            &mut enc,
            "xedeek_daemon_gpu_idle",
            "Whether the GPU is currently idle (1=idle, 0=active).",
            i64::from(s.daemon.gpu_idle),
        )?;
        if let Some(rem) = s.daemon.keep_alive_remaining_s {
            emit_gauge_i64(
                &mut enc,
                "xedeek_daemon_keep_alive_remaining_seconds",
                "Remaining idle keep-alive seconds before automatic model unload.",
                rem as i64,
            )?;
        }

        {
            let mut m = enc.encode_descriptor(
                "xedeek_model_info",
                "Static model and runtime metadata.",
                None,
                MetricType::Gauge,
            )?;
            let dflash = if info.dflash2_enabled {
                "true"
            } else {
                "false"
            };
            let labels = [
                ("model", info.model_name.as_str()),
                ("moe_quant", info.moe_quant.as_str()),
                ("dflash2", dflash),
            ];
            let fam = m.encode_family(&labels)?;
            ConstGauge::new(1i64).encode(fam)?;
        }

        {
            let mut m = enc.encode_descriptor(
                "xedeek_requests",
                "Total completed inference requests by finish reason.",
                None,
                MetricType::Counter,
            )?;
            for (reason, cnt) in [
                ("stop", s.req_stop),
                ("tool_calls", s.req_tool_calls),
                ("length", s.req_length),
                ("disconnect", s.req_disconnect),
                ("error", s.req_error),
            ] {
                let labels = [("model", model), ("finish_reason", reason)];
                let fam = m.encode_family(&labels)?;
                ConstCounter::new(cnt).encode(fam)?;
            }
        }

        emit_model_histogram(
            &mut enc,
            "xedeek_time_to_first_token_seconds",
            "User-perceived time to first token from HTTP arrival in seconds.",
            model,
            &h.ttft_s,
        )?;
        emit_model_histogram(
            &mut enc,
            "xedeek_time_per_output_token_seconds",
            "Time per output token in seconds.",
            model,
            &h.tpot_s,
        )?;
        emit_model_histogram(
            &mut enc,
            "xedeek_inter_token_latency_seconds",
            "Post-TTFT inter-batch token emission latency in seconds.",
            model,
            &h.itl_s,
        )?;
        emit_model_histogram(
            &mut enc,
            "xedeek_request_duration_seconds",
            "End-to-end request duration in seconds.",
            model,
            &h.duration_s,
        )?;
        emit_model_histogram(
            &mut enc,
            "xedeek_request_queue_time_seconds",
            "Request queue wait time in seconds.",
            model,
            &h.queue_s,
        )?;
        emit_model_histogram(
            &mut enc,
            "xedeek_request_prefill_time_seconds",
            "Compute prefill time in seconds.",
            model,
            &h.prefill_s,
        )?;
        emit_model_histogram(
            &mut enc,
            "xedeek_request_decode_time_seconds",
            "Compute decode time in seconds.",
            model,
            &h.decode_s,
        )?;
        emit_model_histogram(
            &mut enc,
            "xedeek_request_prompt_tokens",
            "Number of prompt tokens processed per request.",
            model,
            &h.prompt_tokens,
        )?;
        emit_model_histogram(
            &mut enc,
            "xedeek_request_generation_tokens",
            "Number of generation tokens produced per request.",
            model,
            &h.generation_tokens,
        )?;

        {
            let mut m = enc.encode_descriptor(
                "xedeek_http_rejections",
                "Total HTTP requests rejected before inference by status code.",
                None,
                MetricType::Counter,
            )?;
            for (code, cnt) in [
                ("400", s.http_rejections_400),
                ("429", s.http_rejections_429),
                ("503", s.http_rejections_503),
            ] {
                let labels = [("code", code)];
                let fam = m.encode_family(&labels)?;
                ConstCounter::new(cnt).encode(fam)?;
            }
        }

        let prompt_tot = s.prompt_tokens_total;
        let cached_tot = s.cached_tokens_total;
        emit_model_counter(
            &mut enc,
            "xedeek_prompt_tokens",
            "Total prompt tokens processed.",
            model,
            prompt_tot,
        )?;
        emit_model_counter(
            &mut enc,
            "xedeek_cached_tokens",
            "Total prompt tokens served from prefix cache.",
            model,
            cached_tot,
        )?;
        emit_model_counter(
            &mut enc,
            "xedeek_generated_tokens",
            "Total tokens generated.",
            model,
            s.generated_tokens_total,
        )?;
        emit_model_counter(
            &mut enc,
            "xedeek_spec_proposed_tokens",
            "Total speculative draft tokens proposed.",
            model,
            s.spec_proposed_tokens_total,
        )?;
        emit_model_counter(
            &mut enc,
            "xedeek_spec_accepted_tokens",
            "Total speculative draft tokens accepted.",
            model,
            s.spec_accepted_tokens_total,
        )?;
        emit_model_counter(
            &mut enc,
            "xedeek_spec_verify_rounds",
            "Total speculative verification rounds.",
            model,
            s.spec_verify_rounds_total,
        )?;

        {
            let mut m = enc.encode_descriptor(
                "xedeek_spec_draft_k",
                "Total speculative verification rounds by chosen draft length k.",
                None,
                MetricType::Counter,
            )?;
            for (idx, &cnt) in s.spec_draft_k.iter().enumerate() {
                let k_str = (idx + 1).to_string();
                let labels = [("model", model), ("k", k_str.as_str())];
                let fam = m.encode_family(&labels)?;
                ConstCounter::new(cnt).encode(fam)?;
            }
        }

        {
            let mut m = enc.encode_descriptor(
                "xedeek_spec_accept_length",
                "Total speculative verification rounds by accepted draft length (0..=8).",
                None,
                MetricType::Counter,
            )?;
            for (len, &cnt) in s.accept_len_hist.iter().enumerate() {
                let len_str = len.to_string();
                let labels = [("model", model), ("len", len_str.as_str())];
                let fam = m.encode_family(&labels)?;
                ConstCounter::new(cnt).encode(fam)?;
            }
        }

        {
            let mut m = enc.encode_descriptor(
                "xedeek_prefix_cache_tier_hits",
                "Prefix cache outcomes by tier.",
                None,
                MetricType::Counter,
            )?;
            for (tier, cnt) in [
                ("l1", s.prefix_tier_l1),
                ("l2", s.prefix_tier_l2),
                ("l3", s.prefix_tier_l3),
                ("miss", s.prefix_tier_miss),
            ] {
                let labels = [("model", model), ("tier", tier)];
                let fam = m.encode_family(&labels)?;
                ConstCounter::new(cnt).encode(fam)?;
            }
        }

        emit_counter(
            &mut enc,
            "xedeek_eplb_promotions",
            "Total MoE EPLB hot-expert promotions.",
            s.eplb_promotions_total,
        )?;
        emit_gauge_f64(
            &mut enc,
            "xedeek_eplb_swaps_per_round",
            "Most recent request EPLB promotions per round.",
            s.last_eplb_swaps_per_round,
        )?;

        let to_s = |us: u64| (us as f64) * 1e-6;
        emit_counter_f64(
            &mut enc,
            "xedeek_verify_route_wait_seconds",
            "Cumulative router wait seconds.",
            to_s(s.verify_route_wait_us_total),
        )?;
        emit_counter_f64(
            &mut enc,
            "xedeek_verify_cpu_cold_seconds",
            "Cumulative CPU cold MoE seconds.",
            to_s(s.verify_cpu_cold_us_total),
        )?;
        emit_counter_f64(
            &mut enc,
            "xedeek_draft_seconds",
            "Cumulative speculative draft seconds.",
            to_s(s.draft_us_total),
        )?;
        emit_counter_f64(
            &mut enc,
            "xedeek_lm_head_seconds",
            "Cumulative LM head & sampling seconds.",
            to_s(s.lm_head_us_total),
        )?;
        emit_counter_f64(
            &mut enc,
            "xedeek_commit_seconds",
            "Cumulative commit & snapshot seconds.",
            to_s(s.commit_us_total),
        )?;
        emit_counter_f64(
            &mut enc,
            "xedeek_submit_gap_seconds",
            "Cumulative residual decode submit-gap seconds.",
            to_s(s.submit_gap_us_total),
        )?;
        emit_counter(
            &mut enc,
            "xedeek_session_log_dropped",
            "Total dropped session log records.",
            s.session_log_dropped,
        )?;

        emit_model_gauge_i64(
            &mut enc,
            "xedeek_active_requests",
            "Currently in-flight requests.",
            model,
            s.active_requests,
        )?;
        emit_model_gauge_i64(
            &mut enc,
            "xedeek_queued_requests",
            "Queued requests waiting for GPU.",
            model,
            s.queued_requests,
        )?;
        emit_model_gauge_f64(
            &mut enc,
            "xedeek_kv_cache_usage_ratio",
            "Fraction of configured KV cache token capacity occupied by active requests (0..=1).",
            model,
            s.kv_cache_usage_ratio,
        )?;

        let decode_tok_s = if s.active_requests > 0 && s.active_live_tok_s > 0.0 {
            s.active_live_tok_s
        } else {
            s.last_decode_tok_s
        };
        emit_model_gauge_f64(
            &mut enc,
            "xedeek_decode_tokens_per_second",
            "Live or recent decode throughput.",
            model,
            decode_tok_s,
        )?;
        emit_model_gauge_f64(
            &mut enc,
            "xedeek_ttft_milliseconds",
            "Most recent TTFT in milliseconds.",
            model,
            s.last_ttft_ms,
        )?;
        emit_model_gauge_f64(
            &mut enc,
            "xedeek_spec_accept_ratio",
            "Most recent speculative acceptance ratio.",
            model,
            s.last_accept_rate,
        )?;

        let prefix_hit_ratio = if prompt_tot > 0 {
            ((cached_tot as f64) / (prompt_tot as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        emit_model_gauge_f64(
            &mut enc,
            "xedeek_prefix_cache_hit_ratio",
            "Cumulative prefix cache hit ratio.",
            model,
            prefix_hit_ratio,
        )?;
        emit_counter(
            &mut enc,
            "xedeek_l3_hits",
            "Total L3 NVMe prefix cache hits.",
            s.l3_hits,
        )?;
        emit_gauge_i64(
            &mut enc,
            "xedeek_l3_entries",
            "Entries in L3 NVMe prefix cache.",
            s.l3_entries as i64,
        )?;
        emit_gauge_i64(
            &mut enc,
            "xedeek_l3_disk_bytes",
            "Bytes stored in L3 NVMe prefix cache.",
            s.l3_disk_bytes as i64,
        )?;

        if s.last_vram_hit_rate >= 0.0 {
            emit_gauge_f64(
                &mut enc,
                "xedeek_vram_hit_ratio",
                "Most recent MoE VRAM hit ratio.",
                s.last_vram_hit_rate,
            )?;
        }
        emit_gauge_f64(
            &mut enc,
            "xedeek_adaptive_k_rls_slope_ms",
            "Live AdaptiveK RLS slope in ms/tok.",
            s.last_adaptive_k_rls_slope_ms,
        )?;
        if s.last_l3_prefetch_recall >= 0.0 {
            emit_gauge_f64(
                &mut enc,
                "xedeek_l3_prefetch_recall_ratio",
                "Most recent L3 prefetch recall ratio.",
                s.last_l3_prefetch_recall,
            )?;
        }

        emit_counter(
            &mut enc,
            "xedeek_nvme_read_bytes",
            "Cumulative per-request NVMe read bytes.",
            s.nvme_read_bytes_total,
        )?;
        emit_counter(
            &mut enc,
            "xedeek_nvme_write_bytes",
            "Cumulative per-request NVMe write bytes.",
            s.nvme_write_bytes_total,
        )?;
        emit_counter(
            &mut enc,
            "xedeek_majflt",
            "Cumulative per-request major page faults.",
            s.majflt_total,
        )?;
        emit_counter(
            &mut enc,
            "xedeek_ddr5_read_bytes",
            "Cumulative DDR5 host RAM bytes read.",
            s.ddr5_read_bytes_total,
        )?;
        emit_counter(
            &mut enc,
            "xedeek_pcie_h2d_bytes",
            "Cumulative PCIe host-to-device DMA bytes.",
            s.pcie_h2d_bytes_total,
        )?;
        emit_counter(
            &mut enc,
            "xedeek_pcie_d2h_bytes",
            "Cumulative PCIe device-to-host DMA bytes.",
            s.pcie_d2h_bytes_total,
        )?;
        emit_counter(
            &mut enc,
            "xedeek_vram_read_bytes",
            "Cumulative estimated GDDR6 VRAM bytes read.",
            s.vram_read_bytes_total,
        )?;
        emit_counter_f64(
            &mut enc,
            "xedeek_cpu_utime_seconds",
            "Cumulative process user CPU seconds across requests.",
            to_s(s.cpu_utime_us_total),
        )?;
        emit_counter_f64(
            &mut enc,
            "xedeek_cpu_stime_seconds",
            "Cumulative process kernel CPU seconds across requests.",
            to_s(s.cpu_stime_us_total),
        )?;
        emit_counter(
            &mut enc,
            "xedeek_cpu_nivcsw",
            "Cumulative involuntary context switches across requests.",
            s.cpu_nivcsw_total,
        )?;
        emit_gauge_f64(
            &mut enc,
            "xedeek_host_ram_bandwidth_gb_per_second",
            "Most recent cold MoE host RAM bandwidth in GB/s.",
            s.last_host_ram_gb_s,
        )?;
        if s.last_cpu_dominated_layers_pct >= 0.0 {
            emit_gauge_f64(
                &mut enc,
                "xedeek_cpu_dominated_layers_pct",
                "Percentage of cold-miss MoE layers dominated by CPU.",
                s.last_cpu_dominated_layers_pct,
            )?;
        }
        emit_gauge_f64(
            &mut enc,
            "xedeek_max_stall_milliseconds",
            "Most recent max post-TTFT stall in milliseconds.",
            s.last_max_stall_ms,
        )?;
        emit_gauge_f64(
            &mut enc,
            "xedeek_batch_cold_dedup_ratio",
            "Most recent batch cold-expert deduplication ratio.",
            s.last_batch_cold_dedup_ratio,
        )?;
        if s.last_eplb_hits_before_eviction >= 0.0 {
            emit_gauge_f64(
                &mut enc,
                "xedeek_eplb_hits_before_eviction",
                "Mean hot VRAM hits earned by EPLB-promoted slots prior to eviction.",
                s.last_eplb_hits_before_eviction,
            )?;
        }
        if s.last_spin_wait_fallback_rate >= 0.0 {
            emit_gauge_f64(
                &mut enc,
                "xedeek_spin_wait_fallback_ratio",
                "Fraction of bounded-spin event waits falling back to OS futex.",
                s.last_spin_wait_fallback_rate,
            )?;
        }

        encode_host_metrics(&mut enc, info, host)
    }
}

fn encode_host_metrics(
    enc: &mut DescriptorEncoder<'_>,
    info: &ModelRuntimeInfo,
    host: &HostTelemetry,
) -> Result<(), Error> {
    emit_gauge_i64(
        enc,
        "xedeek_vram_used_bytes",
        "GPU VRAM allocated by the runtime.",
        info.vram_used_bytes as i64,
    )?;
    if let Some(res) = host.gpu_vram_resident_bytes {
        emit_gauge_i64(
            enc,
            "xedeek_gpu_vram_resident_bytes",
            "Resident GPU VRAM bytes from DRM fdinfo.",
            res as i64,
        )?;
        if info.vram_cap_bytes > 0 {
            emit_gauge_i64(
                enc,
                "xedeek_gpu_vram_headroom_bytes",
                "Remaining GPU VRAM headroom.",
                info.vram_cap_bytes.saturating_sub(res) as i64,
            )?;
        }
    }
    if let Some(gtt) = host.gpu_gtt_resident_bytes {
        emit_gauge_i64(
            enc,
            "xedeek_gpu_gtt_resident_bytes",
            "Resident GPU GTT bytes from DRM fdinfo.",
            gtt as i64,
        )?;
    }
    if let Some(spill) = host.drm_gtt_spill_mb {
        emit_gauge_f64(
            enc,
            "xedeek_drm_gtt_spill_mb",
            "GDDR6-to-host BO eviction spill in MiB.",
            spill,
        )?;
    }
    if let Some(ccs) = host.gpu_ccs_busy_ratio {
        emit_gauge_f64(
            enc,
            "xedeek_gpu_ccs_busy_ratio",
            "Intel xe CCS compute engine busy ratio.",
            ccs,
        )?;
    }
    if let Some(bcs) = host.gpu_bcs_busy_ratio {
        emit_gauge_f64(
            enc,
            "xedeek_gpu_bcs_busy_ratio",
            "Intel xe BCS blitter/copy engine busy ratio.",
            bcs,
        )?;
    }
    if let Some(clk) = host.gpu_clock_mhz {
        emit_gauge_i64(
            enc,
            "xedeek_gpu_clock_mhz",
            "Actual GPU GT clock frequency in MHz.",
            clk as i64,
        )?;
    }
    if let Some(th) = host.gpu_throttled {
        emit_gauge_i64(
            enc,
            "xedeek_gpu_throttled",
            "GPU frequency throttle status.",
            th as i64,
        )?;
    }
    if host.gpu_temp_pkg_c.is_some() || host.gpu_temp_vram_c.is_some() {
        let mut m = enc.encode_descriptor(
            "xedeek_gpu_temp_celsius",
            "Intel xe GPU temperature in Celsius.",
            None,
            MetricType::Gauge,
        )?;
        if let Some(pkg) = host.gpu_temp_pkg_c {
            let labels = [("sensor", "pkg")];
            let fam = m.encode_family(&labels)?;
            ConstGauge::new(pkg).encode(fam)?;
        }
        if let Some(vram) = host.gpu_temp_vram_c {
            let labels = [("sensor", "vram")];
            let fam = m.encode_family(&labels)?;
            ConstGauge::new(vram).encode(fam)?;
        }
    }
    if let Some(j) = host.gpu_energy_joules_total {
        emit_counter_f64(
            enc,
            "xedeek_gpu_energy_joules",
            "Cumulative GPU package energy in Joules.",
            j,
        )?;
    }
    if let Some(cpu_c) = host.cpu_temp_c {
        emit_gauge_f64(
            enc,
            "xedeek_cpu_temp_celsius",
            "Host CPU temperature in Celsius.",
            cpu_c,
        )?;
    }
    emit_gauge_i64(
        enc,
        "xedeek_host_mem_total_bytes",
        "Total host RAM in bytes.",
        host.mem_total_bytes as i64,
    )?;
    emit_gauge_i64(
        enc,
        "xedeek_host_mem_available_bytes",
        "Available host RAM in bytes.",
        host.mem_available_bytes as i64,
    )?;
    emit_gauge_i64(
        enc,
        "xedeek_host_page_cache_bytes",
        "Linux page cache size in bytes.",
        host.page_cache_bytes as i64,
    )?;
    emit_counter(
        enc,
        "xedeek_disk_read_bytes",
        "Total bytes read from storage by this process.",
        host.disk_read_bytes_total,
    )?;
    emit_counter(
        enc,
        "xedeek_disk_write_bytes",
        "Total bytes written to storage by this process.",
        host.disk_write_bytes_total,
    )?;
    emit_gauge_f64(
        enc,
        "xedeek_disk_read_mb_per_second",
        "Recent process storage read rate in MB/s.",
        host.disk_read_mb_s,
    )?;
    Ok(())
}

pub(crate) fn build_registry(state: Arc<MetricsState>) -> Registry {
    let mut reg = Registry::default();
    reg.register_collector(Box::new(XedeekCollector { state }));
    reg
}
