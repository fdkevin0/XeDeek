//! `prometheus-client` registry and dynamic [`Collector`] for XeDeek metrics.

use std::fmt::Error;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use prometheus_client::collector::Collector;
use prometheus_client::encoding::{DescriptorEncoder, EncodeMetric};
use prometheus_client::metrics::counter::ConstCounter;
use prometheus_client::metrics::gauge::ConstGauge;
use prometheus_client::metrics::MetricType;
use prometheus_client::registry::Registry;

use crate::telemetry::metrics_state::{
    for_each_hw_u64_counter, for_each_waterfall_stage, MetricsState, ServerMetrics,
};
use crate::telemetry::metrics_types::DaemonStateKind;

#[derive(Debug)]
struct XedeekCollector {
    state: Arc<MetricsState>,
}

struct Prom<'a, 'b> {
    enc: &'a mut DescriptorEncoder<'b>,
    model: &'a str,
}

impl Prom<'_, '_> {
    fn emit(
        &mut self,
        name: &str,
        help: &str,
        ty: MetricType,
        labels: &[(&str, &str)],
        m: &impl EncodeMetric,
    ) -> Result<(), Error> {
        let mut d = self.enc.encode_descriptor(name, help, None, ty)?;
        if labels.is_empty() {
            m.encode(d)
        } else {
            m.encode(d.encode_family(&labels)?)
        }
    }

    fn labeled<S: AsRef<str>, M: EncodeMetric>(
        &mut self,
        name: &str,
        help: &str,
        ty: MetricType,
        with_model: bool,
        key: &str,
        entries: impl IntoIterator<Item = (S, M)>,
    ) -> Result<(), Error> {
        let mut d = self.enc.encode_descriptor(name, help, None, ty)?;
        for (val, metric) in entries {
            if with_model {
                metric.encode(d.encode_family(&[("model", self.model), (key, val.as_ref())])?)?;
            } else {
                metric.encode(d.encode_family(&[(key, val.as_ref())])?)?;
            }
        }
        Ok(())
    }
}

macro_rules! emit_prom {
    ($p:expr; $( $kind:ident ($name:literal, $help:literal, $val:expr); )*) => {{
        $( emit_prom!(@one $p, $kind, concat!("xedeek_", $name), $help, $val)?; )*
    }};
    (@one $p:expr, c, $n:expr, $h:expr, $v:expr) => { $p.emit($n, $h, MetricType::Counter, &[], &ConstCounter::new($v)) };
    (@one $p:expr, gi, $n:expr, $h:expr, $v:expr) => { $p.emit($n, $h, MetricType::Gauge, &[], &ConstGauge::new($v as i64)) };
    (@one $p:expr, gf, $n:expr, $h:expr, $v:expr) => { $p.emit($n, $h, MetricType::Gauge, &[], &ConstGauge::new($v)) };
    (@one $p:expr, mc, $n:expr, $h:expr, $v:expr) => { $p.emit($n, $h, MetricType::Counter, &[("model", $p.model)], &ConstCounter::new($v)) };
    (@one $p:expr, mgi, $n:expr, $h:expr, $v:expr) => { $p.emit($n, $h, MetricType::Gauge, &[("model", $p.model)], &ConstGauge::new($v as i64)) };
    (@one $p:expr, mgf, $n:expr, $h:expr, $v:expr) => { $p.emit($n, $h, MetricType::Gauge, &[("model", $p.model)], &ConstGauge::new($v)) };
    (@one $p:expr, mh, $n:expr, $h:expr, $v:expr) => { $p.emit($n, $h, MetricType::Histogram, &[("model", $p.model)], &$v) };
    (@one $p:expr, ngf, $n:expr, $h:expr, $v:expr) => { if $v >= 0.0 { $p.emit($n, $h, MetricType::Gauge, &[], &ConstGauge::new($v)) } else { Ok(()) } };
    (@one $p:expr, ogi, $n:expr, $h:expr, $v:expr) => { $v.map_or(Ok(()), |v| $p.emit($n, $h, MetricType::Gauge, &[], &ConstGauge::new(v as i64))) };
    (@one $p:expr, ogf, $n:expr, $h:expr, $v:expr) => { $v.map_or(Ok(()), |v| $p.emit($n, $h, MetricType::Gauge, &[], &ConstGauge::new(v))) };
    (@one $p:expr, ocf, $n:expr, $h:expr, $v:expr) => { $v.map_or(Ok(()), |v| $p.emit($n, $h, MetricType::Counter, &[], &ConstCounter::new(v))) };
}

impl Collector for XedeekCollector {
    fn encode(&self, mut enc: DescriptorEncoder<'_>) -> Result<(), Error> {
        let s = &self.state;
        let info = s.runtime_info();
        let host = s.sample_host(false);
        let mut p = Prom {
            enc: &mut enc,
            model: info.model_name.as_str(),
        };
        encode_daemon_and_requests(s, &info, &mut p)?;
        encode_tokens_and_spec(s, &mut p)?;
        encode_runtime_and_host(s, &info, &host, &mut p)?;
        Ok(())
    }
}

fn encode_daemon_and_requests(
    s: &MetricsState,
    info: &super::ModelRuntimeInfo,
    p: &mut Prom<'_, '_>,
) -> Result<(), Error> {
    let daemon = s.daemon_lifecycle();
    let (c, h) = (&s.counters, &s.hist);

    p.labeled(
        "xedeek_daemon_state",
        "Current daemon lifecycle state (1 for active state, 0 otherwise).",
        MetricType::Gauge,
        false,
        "state",
        DaemonStateKind::ALL
            .map(|st| (st.as_str(), ConstGauge::new(i64::from(daemon.state == st)))),
    )?;
    emit_prom! { p;
        gi("daemon_gpu_idle", "Whether the GPU is currently idle (1=idle, 0=active).", i64::from(daemon.gpu_idle));
        ogi("daemon_keep_alive_remaining_seconds", "Remaining idle keep-alive seconds before automatic model unload.", daemon.keep_alive_remaining_s);
    }

    p.emit(
        "xedeek_model_info",
        "Static model and runtime metadata.",
        MetricType::Gauge,
        &[
            ("model", info.model_name.as_str()),
            ("moe_quant", info.moe_quant.as_str()),
            (
                "dflash2",
                if info.dflash2_enabled {
                    "true"
                } else {
                    "false"
                },
            ),
        ],
        &ConstGauge::new(1i64),
    )?;

    p.labeled(
        "xedeek_requests",
        "Total completed inference requests by finish reason.",
        MetricType::Counter,
        true,
        "finish_reason",
        [
            ("stop", c.req_stop.get()),
            ("tool_calls", c.req_tool_calls.get()),
            ("length", c.req_length.get()),
            ("disconnect", c.req_disconnect.get()),
            ("error", c.req_error.get()),
        ]
        .map(|(k, v)| (k, ConstCounter::new(v))),
    )?;

    emit_prom! { p;
        mh("time_to_first_token_seconds", "User-perceived time to first token from HTTP arrival in seconds.", h.ttft_s);
        mh("time_per_output_token_seconds", "Time per output token in seconds.", h.tpot_s);
        mh("inter_token_latency_seconds", "Post-TTFT inter-batch token emission latency in seconds.", h.itl_s);
        mh("request_duration_seconds", "End-to-end request duration in seconds.", h.duration_s);
        mh("request_queue_time_seconds", "Request queue wait time in seconds.", h.queue_s);
        mh("request_prefill_time_seconds", "Compute prefill time in seconds.", h.prefill_s);
        mh("request_decode_time_seconds", "Compute decode time in seconds.", h.decode_s);
        mh("request_prompt_tokens", "Number of prompt tokens processed per request.", h.prompt_tokens);
        mh("request_generation_tokens", "Number of generation tokens produced per request.", h.generation_tokens);
    }

    p.labeled(
        "xedeek_http_rejections",
        "Total HTTP requests rejected before inference by status code.",
        MetricType::Counter,
        false,
        "code",
        [
            ("400", s.http_rejections[0].get()),
            ("429", s.http_rejections[1].get()),
            ("503", s.http_rejections[2].get()),
        ]
        .map(|(k, v)| (k, ConstCounter::new(v))),
    )
}

fn encode_tokens_and_spec(s: &MetricsState, p: &mut Prom<'_, '_>) -> Result<(), Error> {
    let c = &s.counters;
    emit_prom! { p;
        mc("prompt_tokens", "Total prompt tokens processed.", c.prompt_tokens_total.get());
        mc("cached_tokens", "Total prompt tokens served from prefix cache.", c.cached_tokens_total.get());
        mc("generated_tokens", "Total tokens generated.", c.generated_tokens_total.get());
        mc("spec_proposed_tokens", "Total speculative draft tokens proposed.", c.spec_proposed_tokens_total.get());
        mc("spec_accepted_tokens", "Total speculative draft tokens accepted.", c.spec_accepted_tokens_total.get());
        mc("spec_verify_rounds", "Total speculative verification rounds.", c.spec_verify_rounds_total.get());
        mc("vision_cache_hits", "Total process-local vision embedding cache hits.", c.vision_cache_hits.get());
        mc("vision_cache_misses", "Total process-local vision embedding cache misses.", c.vision_cache_misses.get());
    }

    p.labeled(
        "xedeek_spec_draft_k",
        "Total speculative verification rounds by chosen draft length k.",
        MetricType::Counter,
        true,
        "k",
        s.spec_draft_k_total[1..]
            .iter()
            .enumerate()
            .map(|(i, cnt)| ((i + 1).to_string(), ConstCounter::new(cnt.get()))),
    )?;
    p.labeled(
        "xedeek_spec_accept_length",
        "Total speculative verification rounds by accepted draft length (0..=8).",
        MetricType::Counter,
        true,
        "len",
        s.accept_len_hist_total
            .iter()
            .enumerate()
            .map(|(i, cnt)| (i.to_string(), ConstCounter::new(cnt.get()))),
    )?;
    p.labeled(
        "xedeek_prefix_cache_tier_hits",
        "Prefix cache outcomes by tier.",
        MetricType::Counter,
        true,
        "tier",
        [
            ("l1", c.prefix_tier_l1.get()),
            ("l2", c.prefix_tier_l2.get()),
            ("miss", c.prefix_tier_miss.get()),
        ]
        .map(|(k, v)| (k, ConstCounter::new(v))),
    )
}

fn encode_runtime_and_host(
    s: &MetricsState,
    info: &super::ModelRuntimeInfo,
    host: &super::HostTelemetry,
    p: &mut Prom<'_, '_>,
) -> Result<(), Error> {
    let status = s.runtime_status();
    let active = s.active_summary();
    let kv_usage = s.kv_cache_usage_ratio(&active, info.max_ctx);
    let (c, g) = (&s.counters, &s.gauges);
    let prompt_tot = c.prompt_tokens_total.get();
    let cached_tot = c.cached_tokens_total.get();
    let to_s = |us: u64| (us as f64) * 1e-6;
    let decode_tok_s = if active.requests > 0 && active.live_tok_s > 0.0 {
        active.live_tok_s
    } else {
        g.decode_tok_s.get()
    };
    let prefix_hit_ratio = if prompt_tot > 0 {
        ((cached_tot as f64) / (prompt_tot as f64)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let vram_headroom = host
        .gpu_vram_resident_bytes
        .filter(|_| info.vram_cap_bytes > 0)
        .map(|res| info.vram_cap_bytes.saturating_sub(res));

    macro_rules! emit_wf_prom {
        ($(($counter:ident, $_rec_field:ident, $name:literal, $help:literal),)*) => {
            emit_prom! { p; $( c($name, $help, to_s(c.$counter.get())); )* }
        };
    }
    emit_prom! { p;
        c("eplb_promotions", "Total MoE EPLB hot-expert promotions.", c.eplb_promotions_total.get());
        gf("eplb_swaps_per_round", "Most recent request EPLB promotions per round.", g.eplb_swaps_per_round.get());
    }
    for_each_waterfall_stage!(emit_wf_prom);
    emit_prom! { p;
        c("session_log_dropped", "Total dropped session log records.", status.session_log_dropped);
        mgi("active_requests", "Currently in-flight requests.", active.requests);
        mgi("queued_requests", "Queued requests waiting for GPU.", s.queued_requests.load(Ordering::Relaxed));
        mgf("kv_cache_usage_ratio", "Fraction of configured KV cache token capacity occupied by active requests (0..=1).", kv_usage);
        mgf("decode_tokens_per_second", "Live or recent decode throughput.", decode_tok_s);
        mgf("ttft_milliseconds", "Most recent TTFT in milliseconds.", g.ttft_ms.get());
        mgf("spec_accept_ratio", "Most recent speculative acceptance ratio.", g.accept_rate.get());
        mgf("prefix_cache_hit_ratio", "Cumulative prefix cache hit ratio.", prefix_hit_ratio);
        c("l2_hits", "Total L2 NVMe prefix cache hits.", c.l2_hits.get());
        gi("l2_entries", "Entries in L2 NVMe prefix cache.", c.l2_entries.get());
        gi("l2_disk_bytes", "Bytes stored in L2 NVMe prefix cache.", c.l2_disk_bytes.get());
        ngf("vram_hit_ratio", "Most recent MoE VRAM hit ratio.", g.vram_hit_rate.get());
        gf("adaptive_k_rls_slope_ms", "Live AdaptiveK RLS slope in ms/tok.", g.adaptive_k_rls_slope_ms.get());
        ngf("l3_prefetch_recall_ratio", "Most recent L3 prefetch recall ratio.", g.l3_prefetch_recall.get());
    }
    macro_rules! emit_hw_u64_prom {
        ($(($counter:ident, $_hw_field:ident, $name:literal, $help:literal),)*) => {
            emit_prom! { p; $( c($name, $help, c.$counter.get()); )* }
        };
    }
    for_each_hw_u64_counter!(emit_hw_u64_prom);
    emit_prom! { p;
        c("cpu_utime_seconds", "Cumulative process user CPU seconds across requests.", to_s(c.cpu_utime_us_total.get()));
        c("cpu_stime_seconds", "Cumulative process kernel CPU seconds across requests.", to_s(c.cpu_stime_us_total.get()));
        gf("host_ram_bandwidth_gb_per_second", "Most recent cold MoE host RAM bandwidth in GB/s.", g.host_ram_gb_s.get());
        ngf("cpu_dominated_layers_pct", "Percentage of cold-miss MoE layers dominated by CPU.", g.cpu_dominated_layers_pct.get());
        gf("max_stall_milliseconds", "Most recent max post-TTFT stall in milliseconds.", g.max_stall_ms.get());
        gf("batch_cold_dedup_ratio", "Most recent batch cold-expert deduplication ratio.", g.batch_cold_dedup_ratio.get());
        ngf("eplb_hits_before_eviction", "Mean hot VRAM hits earned by EPLB-promoted slots prior to eviction.", g.eplb_hits_before_eviction.get());
        ngf("spin_wait_fallback_ratio", "Fraction of bounded-spin event waits falling back to OS futex.", g.spin_wait_fallback_rate.get());
        gi("vram_used_bytes", "GPU VRAM allocated by the runtime.", info.vram_used_bytes);
        ogi("gpu_vram_resident_bytes", "Resident GPU VRAM bytes from DRM fdinfo.", host.gpu_vram_resident_bytes);
        ogi("gpu_vram_headroom_bytes", "Remaining GPU VRAM headroom.", vram_headroom);
        ogi("gpu_gtt_resident_bytes", "Resident GPU GTT bytes from DRM fdinfo.", host.gpu_gtt_resident_bytes);
        ogf("drm_gtt_spill_mb", "GDDR6-to-host BO eviction spill in MiB.", host.drm_gtt_spill_mb);
        ogf("gpu_ccs_busy_ratio", "Intel xe CCS compute engine busy ratio.", host.gpu_ccs_busy_ratio);
        ogf("gpu_bcs_busy_ratio", "Intel xe BCS blitter/copy engine busy ratio.", host.gpu_bcs_busy_ratio);
        ogi("gpu_clock_mhz", "Actual GPU GT clock frequency in MHz.", host.gpu_clock_mhz);
        ogi("gpu_throttled", "GPU frequency throttle status.", host.gpu_throttled);
    }

    if host.gpu_temp_pkg_c.is_some() || host.gpu_temp_vram_c.is_some() {
        p.labeled(
            "xedeek_gpu_temp_celsius",
            "Intel xe GPU temperature in Celsius.",
            MetricType::Gauge,
            false,
            "sensor",
            [("pkg", host.gpu_temp_pkg_c), ("vram", host.gpu_temp_vram_c)]
                .into_iter()
                .filter_map(|(sensor, t)| Some((sensor, ConstGauge::new(t?)))),
        )?;
    }

    emit_prom! { p;
        ocf("gpu_energy_joules", "Cumulative GPU package energy in Joules.", host.gpu_energy_joules_total);
        ogf("cpu_temp_celsius", "Host CPU temperature in Celsius.", host.cpu_temp_c);
        gi("host_mem_total_bytes", "Total host RAM in bytes.", host.mem_total_bytes);
        gi("host_mem_available_bytes", "Available host RAM in bytes.", host.mem_available_bytes);
        gi("host_page_cache_bytes", "Linux page cache size in bytes.", host.page_cache_bytes);
        c("disk_read_bytes", "Total bytes read from storage by this process.", host.disk_read_bytes_total);
        c("disk_write_bytes", "Total bytes written to storage by this process.", host.disk_write_bytes_total);
        gf("disk_read_mb_per_second", "Recent process storage read rate in MB/s.", host.disk_read_mb_s);
    }
    Ok(())
}

impl ServerMetrics {
    /// Renders Prometheus text exposition via `prometheus-client`.
    #[must_use]
    pub fn render_prometheus(&self) -> String {
        let reg = self.registry.get_or_init(|| {
            let mut r = Registry::default();
            r.register_collector(Box::new(XedeekCollector {
                state: Arc::clone(&self.state),
            }));
            r
        });
        let mut out = String::with_capacity(8192);
        let _ = prometheus_client::encoding::text::encode_registry(&mut out, reg);
        out
    }
}
