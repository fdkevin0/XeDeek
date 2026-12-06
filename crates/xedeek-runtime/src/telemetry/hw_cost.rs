//! Per-request 5-medium hardware cost and physics diagnostic metrics.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Rounds finite floating-point metrics to `dp` decimal places (`0.0` if non-finite).
#[must_use]
pub fn round_metric(v: f64, dp: i32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let scale = 10.0f64.powi(dp);
    (v * scale).round() / scale
}

const fn neg_one() -> f64 {
    -1.0
}

/// Actual 5-medium (NVMe, DDR5, PCIe, VRAM, CPU) per-request hardware costs
/// and zero-overhead execution-physics diagnostics.
///
/// Sentinel `-1.0` indicates a metric is unavailable or not applicable for the request.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HardwareCostMetrics {
    /// Process storage bytes read during the request (`/proc/self/io` `read_bytes` delta).
    #[serde(default)]
    pub nvme_read_bytes: u64,
    /// Process storage bytes written during the request (`/proc/self/io` `write_bytes` delta).
    #[serde(default)]
    pub nvme_write_bytes: u64,
    /// Major page faults during the request (`/proc/self/stat` `majflt` delta).
    #[serde(default)]
    pub majflt: u64,
    /// Host DDR5 DRAM bytes read (cold MoE experts, PLE misses, embed mmap, L2 KV restore).
    #[serde(default)]
    pub ddr5_read_bytes: u64,
    /// PCIe Host-to-Device DMA bytes copied (`xedeek-l0` H2D delta).
    #[serde(default)]
    pub pcie_h2d_bytes: u64,
    /// PCIe Device-to-Host DMA bytes copied (`xedeek-l0` D2H delta).
    #[serde(default)]
    pub pcie_d2h_bytes: u64,
    /// Intel `xe` Blitter/Copy-Engine busy ratio (`0.0..=1.0`, `-1.0` if N/A).
    #[serde(default = "neg_one")]
    pub gpu_bcs_busy_ratio: f64,
    /// Estimated GDDR6 VRAM bytes read across trunk, hot MoE, KV/GDN, and draft passes.
    #[serde(default)]
    pub vram_read_bytes: u64,
    /// Intel `xe` Compute Command Streamer busy ratio (`0.0..=1.0`, `-1.0` if N/A).
    #[serde(default = "neg_one")]
    pub gpu_ccs_busy_ratio: f64,
    /// GPU package energy consumed during the request in Joules (`xe` hwmon delta).
    #[serde(default)]
    pub gpu_joules: f64,
    /// Process user-mode CPU time in milliseconds (`/proc/self/stat` `utime` delta * 10 ms).
    #[serde(default)]
    pub cpu_utime_ms: f64,
    /// Process kernel-mode CPU time in milliseconds (`/proc/self/stat` `stime` delta * 10 ms).
    #[serde(default)]
    pub cpu_stime_ms: f64,
    /// Involuntary context switches across all threads (`/proc/self/task/*/status` delta).
    #[serde(default)]
    pub cpu_nivcsw: u64,
    /// Percentage (`0..=100`) of cold-miss MoE layers where GPU hot MoE finished before CPU cold MoE (`-1.0` if N/A).
    #[serde(default = "neg_one")]
    pub cpu_dominated_layers_pct: f64,
    /// Post-TTFT 95th-percentile inter-step emission latency in milliseconds.
    #[serde(default)]
    pub itl_p95_ms: f64,
    /// Maximum post-TTFT inter-step emission stall in milliseconds.
    #[serde(default)]
    pub max_stall_ms: f64,
    /// Batch verify cold-expert deduplication ratio (`cold_visits / unique_cold_experts`).
    #[serde(default)]
    pub batch_cold_dedup_ratio: f64,
    /// Histogram of accepted draft tokens per verification round (`0..=8`).
    #[serde(default)]
    pub accept_len_hist: [u64; 9],
    /// Mean hot VRAM hits earned by EPLB-promoted slots prior to eviction (`-1.0` if 0 evictions).
    #[serde(default = "neg_one")]
    pub eplb_hits_before_eviction: f64,
    /// Fraction of `xedeek-l0` event waits falling back from bounded spin to OS futex (`-1.0` if 0 waits).
    #[serde(default = "neg_one")]
    pub spin_wait_fallback_rate: f64,
}

impl Default for HardwareCostMetrics {
    fn default() -> Self {
        Self {
            nvme_read_bytes: 0,
            nvme_write_bytes: 0,
            majflt: 0,
            ddr5_read_bytes: 0,
            pcie_h2d_bytes: 0,
            pcie_d2h_bytes: 0,
            gpu_bcs_busy_ratio: -1.0,
            vram_read_bytes: 0,
            gpu_ccs_busy_ratio: -1.0,
            gpu_joules: 0.0,
            cpu_utime_ms: 0.0,
            cpu_stime_ms: 0.0,
            cpu_nivcsw: 0,
            cpu_dominated_layers_pct: -1.0,
            itl_p95_ms: 0.0,
            max_stall_ms: 0.0,
            batch_cold_dedup_ratio: 0.0,
            accept_len_hist: [0; 9],
            eplb_hits_before_eviction: -1.0,
            spin_wait_fallback_rate: -1.0,
        }
    }
}

impl HardwareCostMetrics {
    /// Serializes hardware costs, derived per-token costs, and physics diagnostics to JSON.
    #[must_use]
    pub fn to_json_value(&self, gen_tokens: usize) -> Value {
        let inv_tok = if gen_tokens > 0 {
            1.0 / (gen_tokens as f64)
        } else {
            0.0
        };
        let opt = |v: f64, dp: i32| {
            if v.is_finite() && v >= 0.0 {
                json!(round_metric(v, dp))
            } else {
                Value::Null
            }
        };
        json!({
            "nvme_read_bytes": self.nvme_read_bytes,
            "nvme_write_bytes": self.nvme_write_bytes,
            "majflt": self.majflt,
            "ddr5_read_bytes": self.ddr5_read_bytes,
            "pcie_h2d_bytes": self.pcie_h2d_bytes,
            "pcie_d2h_bytes": self.pcie_d2h_bytes,
            "gpu_bcs_busy_ratio": opt(self.gpu_bcs_busy_ratio, 4),
            "vram_read_bytes": self.vram_read_bytes,
            "gpu_ccs_busy_ratio": opt(self.gpu_ccs_busy_ratio, 4),
            "gpu_joules": round_metric(self.gpu_joules, 4),
            "cpu_utime_ms": round_metric(self.cpu_utime_ms, 2),
            "cpu_stime_ms": round_metric(self.cpu_stime_ms, 2),
            "cpu_nivcsw": self.cpu_nivcsw,
            "cpu_dominated_layers_pct": opt(self.cpu_dominated_layers_pct, 2),
            "itl_p95_ms": round_metric(self.itl_p95_ms, 2),
            "max_stall_ms": round_metric(self.max_stall_ms, 2),
            "batch_cold_dedup_ratio": round_metric(self.batch_cold_dedup_ratio, 3),
            "accept_len_hist": self.accept_len_hist,
            "eplb_hits_before_eviction": opt(self.eplb_hits_before_eviction, 2),
            "spin_wait_fallback_rate": opt(self.spin_wait_fallback_rate, 4),
            "per_token": {
                "nvme_read_bytes": round_metric((self.nvme_read_bytes as f64) * inv_tok, 1),
                "nvme_write_bytes": round_metric((self.nvme_write_bytes as f64) * inv_tok, 1),
                "ddr5_read_bytes": round_metric((self.ddr5_read_bytes as f64) * inv_tok, 1),
                "pcie_h2d_bytes": round_metric((self.pcie_h2d_bytes as f64) * inv_tok, 1),
                "pcie_d2h_bytes": round_metric((self.pcie_d2h_bytes as f64) * inv_tok, 1),
                "vram_read_bytes": round_metric((self.vram_read_bytes as f64) * inv_tok, 1),
                "gpu_joules": round_metric(self.gpu_joules * inv_tok, 5),
                "cpu_utime_ms": round_metric(self.cpu_utime_ms * inv_tok, 3),
                "cpu_stime_ms": round_metric(self.cpu_stime_ms * inv_tok, 3),
            }
        })
    }
}
