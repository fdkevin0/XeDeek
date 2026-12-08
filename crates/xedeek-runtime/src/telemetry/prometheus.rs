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

struct Prom<'a, 'b> {
    enc: &'a mut DescriptorEncoder<'b>,
    model: &'a str,
}

impl<'a> Prom<'a, '_> {
    fn plain(
        &mut self,
        n: &str,
        h: &str,
        ty: MetricType,
        m: &impl EncodeMetric,
    ) -> Result<(), Error> {
        m.encode(self.enc.encode_descriptor(n, h, None, ty)?)
    }

    fn model(
        &mut self,
        n: &str,
        h: &str,
        ty: MetricType,
        m: &impl EncodeMetric,
    ) -> Result<(), Error> {
        let mut d = self.enc.encode_descriptor(n, h, None, ty)?;
        m.encode(d.encode_family(&[("model", self.model)])?)
    }

    fn one_label<M: EncodeMetric>(
        &mut self,
        n: &str,
        h: &str,
        ty: MetricType,
        key: &str,
        entries: impl IntoIterator<Item = (&'a str, M)>,
    ) -> Result<(), Error> {
        let mut d = self.enc.encode_descriptor(n, h, None, ty)?;
        for (val, metric) in entries {
            metric.encode(d.encode_family(&[(key, val)])?)?;
        }
        Ok(())
    }

    fn model_counters(
        &mut self,
        n: &str,
        h: &str,
        k: &str,
        entries: &[(&str, u64)],
    ) -> Result<(), Error> {
        let mut d = self
            .enc
            .encode_descriptor(n, h, None, MetricType::Counter)?;
        for &(val, cnt) in entries {
            ConstCounter::new(cnt).encode(d.encode_family(&[("model", self.model), (k, val)])?)?;
        }
        Ok(())
    }

    fn model_indexed(
        &mut self,
        n: &str,
        h: &str,
        k: &str,
        start: usize,
        counts: &[u64],
    ) -> Result<(), Error> {
        let mut d = self
            .enc
            .encode_descriptor(n, h, None, MetricType::Counter)?;
        for (i, &cnt) in counts.iter().enumerate() {
            let idx = (i + start).to_string();
            ConstCounter::new(cnt)
                .encode(d.encode_family(&[("model", self.model), (k, idx.as_str())])?)?;
        }
        Ok(())
    }
}

macro_rules! emit_prom {
    ($p:expr; $( $kind:ident ($name:literal, $help:literal, $val:expr); )*) => {{
        $( emit_prom!(@one $p, $kind, concat!("xedeek_", $name), $help, $val)?; )*
    }};
    (@one $p:expr, c, $n:expr, $h:expr, $v:expr) => { $p.plain($n, $h, MetricType::Counter, &ConstCounter::new($v)) };
    (@one $p:expr, gi, $n:expr, $h:expr, $v:expr) => { $p.plain($n, $h, MetricType::Gauge, &ConstGauge::new($v as i64)) };
    (@one $p:expr, gf, $n:expr, $h:expr, $v:expr) => { $p.plain($n, $h, MetricType::Gauge, &ConstGauge::new($v)) };
    (@one $p:expr, mc, $n:expr, $h:expr, $v:expr) => { $p.model($n, $h, MetricType::Counter, &ConstCounter::new($v)) };
    (@one $p:expr, mgi, $n:expr, $h:expr, $v:expr) => { $p.model($n, $h, MetricType::Gauge, &ConstGauge::new($v as i64)) };
    (@one $p:expr, mgf, $n:expr, $h:expr, $v:expr) => { $p.model($n, $h, MetricType::Gauge, &ConstGauge::new($v)) };
    (@one $p:expr, mh, $n:expr, $h:expr, $v:expr) => { $p.model($n, $h, MetricType::Histogram, &*$v) };
    (@one $p:expr, ngf, $n:expr, $h:expr, $v:expr) => { if $v >= 0.0 { $p.plain($n, $h, MetricType::Gauge, &ConstGauge::new($v)) } else { Ok(()) } };
    (@one $p:expr, ogi, $n:expr, $h:expr, $v:expr) => { $v.map_or(Ok(()), |v| $p.plain($n, $h, MetricType::Gauge, &ConstGauge::new(v as i64))) };
    (@one $p:expr, ogf, $n:expr, $h:expr, $v:expr) => { $v.map_or(Ok(()), |v| $p.plain($n, $h, MetricType::Gauge, &ConstGauge::new(v))) };
    (@one $p:expr, ocf, $n:expr, $h:expr, $v:expr) => { $v.map_or(Ok(()), |v| $p.plain($n, $h, MetricType::Counter, &ConstCounter::new(v))) };
}

impl Collector for XedeekCollector {
    fn encode(&self, mut enc: DescriptorEncoder<'_>) -> Result<(), Error> {
        let s = self.state.prometheus_snapshot();
        let h = self.state.histograms();
        let (c, g, host, info) = (&s.c, &s.g, &s.host, &s.info);
        let mut p = Prom {
            enc: &mut enc,
            model: info.model_name.as_str(),
        };

        p.one_label(
            "xedeek_daemon_state",
            "Current daemon lifecycle state (1 for active state, 0 otherwise).",
            MetricType::Gauge,
            "state",
            DaemonStateKind::ALL.map(|st| {
                (
                    st.as_str(),
                    ConstGauge::new(i64::from(s.daemon.state == st)),
                )
            }),
        )?;
        emit_prom! { p;
            gi("daemon_gpu_idle", "Whether the GPU is currently idle (1=idle, 0=active).", i64::from(s.daemon.gpu_idle));
            ogi("daemon_keep_alive_remaining_seconds", "Remaining idle keep-alive seconds before automatic model unload.", s.daemon.keep_alive_remaining_s);
        }

        let mut mi = p.enc.encode_descriptor(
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
        ConstGauge::new(1i64).encode(mi.encode_family(&[
            ("model", info.model_name.as_str()),
            ("moe_quant", info.moe_quant.as_str()),
            ("dflash2", dflash),
        ])?)?;

        p.model_counters(
            "xedeek_requests",
            "Total completed inference requests by finish reason.",
            "finish_reason",
            &[
                ("stop", c.req_stop),
                ("tool_calls", c.req_tool_calls),
                ("length", c.req_length),
                ("disconnect", c.req_disconnect),
                ("error", c.req_error),
            ],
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

        p.one_label(
            "xedeek_http_rejections",
            "Total HTTP requests rejected before inference by status code.",
            MetricType::Counter,
            "code",
            [
                ("400", s.http_rejections[0]),
                ("429", s.http_rejections[1]),
                ("503", s.http_rejections[2]),
            ]
            .map(|(code, cnt)| (code, ConstCounter::new(cnt))),
        )?;

        emit_prom! { p;
            mc("prompt_tokens", "Total prompt tokens processed.", c.prompt_tokens_total);
            mc("cached_tokens", "Total prompt tokens served from prefix cache.", c.cached_tokens_total);
            mc("generated_tokens", "Total tokens generated.", c.generated_tokens_total);
            mc("spec_proposed_tokens", "Total speculative draft tokens proposed.", c.spec_proposed_tokens_total);
            mc("spec_accepted_tokens", "Total speculative draft tokens accepted.", c.spec_accepted_tokens_total);
            mc("spec_verify_rounds", "Total speculative verification rounds.", c.spec_verify_rounds_total);
        }

        p.model_indexed(
            "xedeek_spec_draft_k",
            "Total speculative verification rounds by chosen draft length k.",
            "k",
            1,
            &s.spec_draft_k,
        )?;
        p.model_indexed(
            "xedeek_spec_accept_length",
            "Total speculative verification rounds by accepted draft length (0..=8).",
            "len",
            0,
            &s.accept_len_hist,
        )?;
        p.model_counters(
            "xedeek_prefix_cache_tier_hits",
            "Prefix cache outcomes by tier.",
            "tier",
            &[
                ("l1", c.prefix_tier_l1),
                ("l2", c.prefix_tier_l2),
                ("l3", c.prefix_tier_l3),
                ("miss", c.prefix_tier_miss),
            ],
        )?;

        let to_s = |us: u64| (us as f64) * 1e-6;
        let decode_tok_s = if s.active.requests > 0 && s.active.live_tok_s > 0.0 {
            s.active.live_tok_s
        } else {
            g.decode_tok_s
        };
        let prefix_hit_ratio = if c.prompt_tokens_total > 0 {
            ((c.cached_tokens_total as f64) / (c.prompt_tokens_total as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        emit_prom! { p;
            c("eplb_promotions", "Total MoE EPLB hot-expert promotions.", c.eplb_promotions_total);
            gf("eplb_swaps_per_round", "Most recent request EPLB promotions per round.", g.eplb_swaps_per_round);
            c("verify_route_wait_seconds", "Cumulative router wait seconds.", to_s(c.verify_route_wait_us_total));
            c("verify_cpu_cold_seconds", "Cumulative CPU cold MoE seconds.", to_s(c.verify_cpu_cold_us_total));
            c("draft_seconds", "Cumulative speculative draft seconds.", to_s(c.draft_us_total));
            c("lm_head_seconds", "Cumulative LM head & sampling seconds.", to_s(c.lm_head_us_total));
            c("commit_seconds", "Cumulative commit & snapshot seconds.", to_s(c.commit_us_total));
            c("submit_gap_seconds", "Cumulative residual decode submit-gap seconds.", to_s(c.submit_gap_us_total));
            c("session_log_dropped", "Total dropped session log records.", s.session_log_dropped);
            mgi("active_requests", "Currently in-flight requests.", s.active.requests);
            mgi("queued_requests", "Queued requests waiting for GPU.", s.queued_requests);
            mgf("kv_cache_usage_ratio", "Fraction of configured KV cache token capacity occupied by active requests (0..=1).", s.kv_cache_usage_ratio);
            mgf("decode_tokens_per_second", "Live or recent decode throughput.", decode_tok_s);
            mgf("ttft_milliseconds", "Most recent TTFT in milliseconds.", g.ttft_ms);
            mgf("spec_accept_ratio", "Most recent speculative acceptance ratio.", g.accept_rate);
            mgf("prefix_cache_hit_ratio", "Cumulative prefix cache hit ratio.", prefix_hit_ratio);
            c("l3_hits", "Total L3 NVMe prefix cache hits.", c.l3_hits);
            gi("l3_entries", "Entries in L3 NVMe prefix cache.", c.l3_entries);
            gi("l3_disk_bytes", "Bytes stored in L3 NVMe prefix cache.", c.l3_disk_bytes);
            ngf("vram_hit_ratio", "Most recent MoE VRAM hit ratio.", g.vram_hit_rate);
            gf("adaptive_k_rls_slope_ms", "Live AdaptiveK RLS slope in ms/tok.", g.adaptive_k_rls_slope_ms);
            ngf("l3_prefetch_recall_ratio", "Most recent L3 prefetch recall ratio.", g.l3_prefetch_recall);
            c("nvme_read_bytes", "Cumulative per-request NVMe read bytes.", c.nvme_read_bytes_total);
            c("nvme_write_bytes", "Cumulative per-request NVMe write bytes.", c.nvme_write_bytes_total);
            c("majflt", "Cumulative per-request major page faults.", c.majflt_total);
            c("ddr5_read_bytes", "Cumulative DDR5 host RAM bytes read.", c.ddr5_read_bytes_total);
            c("pcie_h2d_bytes", "Cumulative PCIe host-to-device DMA bytes.", c.pcie_h2d_bytes_total);
            c("pcie_d2h_bytes", "Cumulative PCIe device-to-host DMA bytes.", c.pcie_d2h_bytes_total);
            c("vram_read_bytes", "Cumulative estimated GDDR6 VRAM bytes read.", c.vram_read_bytes_total);
            c("cpu_utime_seconds", "Cumulative process user CPU seconds across requests.", to_s(c.cpu_utime_us_total));
            c("cpu_stime_seconds", "Cumulative process kernel CPU seconds across requests.", to_s(c.cpu_stime_us_total));
            c("cpu_nivcsw", "Cumulative involuntary context switches across requests.", c.cpu_nivcsw_total);
            gf("host_ram_bandwidth_gb_per_second", "Most recent cold MoE host RAM bandwidth in GB/s.", g.host_ram_gb_s);
            ngf("cpu_dominated_layers_pct", "Percentage of cold-miss MoE layers dominated by CPU.", g.cpu_dominated_layers_pct);
            gf("max_stall_milliseconds", "Most recent max post-TTFT stall in milliseconds.", g.max_stall_ms);
            gf("batch_cold_dedup_ratio", "Most recent batch cold-expert deduplication ratio.", g.batch_cold_dedup_ratio);
            ngf("eplb_hits_before_eviction", "Mean hot VRAM hits earned by EPLB-promoted slots prior to eviction.", g.eplb_hits_before_eviction);
            ngf("spin_wait_fallback_ratio", "Fraction of bounded-spin event waits falling back to OS futex.", g.spin_wait_fallback_rate);
        }

        encode_host_metrics(&mut p, info, host)
    }
}

fn encode_host_metrics(
    p: &mut Prom<'_, '_>,
    info: &ModelRuntimeInfo,
    host: &HostTelemetry,
) -> Result<(), Error> {
    let vram_headroom = host
        .gpu_vram_resident_bytes
        .filter(|_| info.vram_cap_bytes > 0)
        .map(|res| info.vram_cap_bytes.saturating_sub(res));
    emit_prom! { p;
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
        p.one_label(
            "xedeek_gpu_temp_celsius",
            "Intel xe GPU temperature in Celsius.",
            MetricType::Gauge,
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

pub(crate) fn build_registry(state: Arc<MetricsState>) -> Registry {
    let mut reg = Registry::default();
    reg.register_collector(Box::new(XedeekCollector { state }));
    reg
}
