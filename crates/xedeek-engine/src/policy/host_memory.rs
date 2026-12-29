//! Deterministic host memory placement policy for cold MoE experts and Layer-1 PLE tables.

use xedeek_model_io::PleRamQuant;

/// Default number of cache sets in `PleCache` (`16384`, ~45 MiB for `ple_dim = 160`).
pub const PLE_CACHE_SETS: usize = 16384;
/// Associativity (ways per set) in `PleCache` (`8`).
pub const PLE_CACHE_WAYS: usize = 8;

/// Minimum free disk headroom retained beyond the unlinked cold-expert spill size (`4 GiB`).
pub const COLD_EXPERT_SPILL_DISK_HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Auto-mode host RAM threshold (`45%`) when PLE resides in Linux Page Cache (`RamPrewarmMmap`).
pub const COLD_EXPERT_RAM_PCT_WITH_PLE_PAGE_CACHE: u64 = 45;
/// Auto-mode host RAM threshold (`75%`) when PLE bypasses Linux Page Cache (`DirectIoUring` or disabled).
pub const COLD_EXPERT_RAM_PCT_WITHOUT_PLE_PAGE_CACHE: u64 = 75;
/// Minimum host RAM headroom kept free when prewarming PLE shard mmaps (`8 GiB`).
pub const PLE_PREWARM_MIN_HEADROOM_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Minimum host RAM headroom kept free when auto-sizing bounded `DirectIoUring` PLE cache (`12 GiB`).
pub const DIRECT_PLE_CACHE_RAM_FLOOR_BYTES: u64 = 12 * 1024 * 1024 * 1024;
/// Minimum target size for the bounded user-space PLE cache under `DirectIoUring` (`256 MiB`).
pub const DIRECT_PLE_CACHE_MIN_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum target size for the bounded user-space PLE cache under `DirectIoUring` (`6 GiB`).
pub const DIRECT_PLE_CACHE_MAX_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Optional explicit override for cold-expert host backing (e.g. parsed from `XEDEEK_COLD_EXPERT_MMAP`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ColdExpertBackingOverride {
    /// Choose automatically from probed host RAM and spill filesystem headroom.
    #[default]
    Auto,
    /// Force resident heap vectors.
    ForceHeap,
    /// Force unlinked `O_TMPFILE` mmap when sufficient disk headroom is available.
    ForceTmpFileMmap,
}

impl ColdExpertBackingOverride {
    /// Parses `"0"`/`"false"`/`"heap"` vs `"1"`/`"true"`/`"mmap"`/`"tmpfile"` into an override.
    #[must_use]
    pub fn parse_env(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("0" | "false" | "heap") => Self::ForceHeap,
            Some("1" | "true" | "mmap" | "tmpfile") => Self::ForceTmpFileMmap,
            _ => Self::Auto,
        }
    }
}

/// Backing mode selected for `FlashNextMoe` host cold expert weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdExpertBacking {
    /// Resident heap `Vec` storage.
    Heap,
    /// Unlinked `O_TMPFILE` read-only file-backed mmap (`MADV_RANDOM`, 0 B persistent residue).
    TmpFileMmap,
}

impl ColdExpertBacking {
    /// Short telemetry identifier (`"heap"` or `"tmpfile_mmap"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Heap => "heap",
            Self::TmpFileMmap => "tmpfile_mmap",
        }
    }
}

/// Host backing strategy selected for the Layer-1 PLE N-gram table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleHostStrategy {
    /// Model has no PLE table.
    Disabled,
    /// Quantized in-RAM compressed PLE table (`Q8_0` or `W4a16`).
    InRamQuantized,
    /// Read-only direct HF shard mmap prewarmed into Linux Page Cache (`MADV_POPULATE_READ`).
    RamPrewarmMmap,
    /// `O_DIRECT` + `io_uring` shard reads backed by a bounded user-space FP16 LRU cache.
    DirectIoUring,
}

/// Pure deterministic input snapshot for [`HostMemoryPlan::plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemoryInput {
    /// Total byte size of all host cold expert banks across all layers.
    pub total_cold_bytes: u64,
    /// Requested PLE quantization / direct-mmap mode.
    pub ple_quant: PleRamQuant,
    /// Total byte size of HF PLE shards (`0` if the model has no PLE table).
    pub ple_bytes: u64,
    /// PLE embedding dimension (`0` if the model has no PLE table).
    pub ple_dim: usize,
    /// Total PLE N-gram table row count (`0` if the model has no PLE table).
    pub ple_total_rows: u64,
    /// Host `MemAvailable` probed once before loading begins.
    pub avail_ram_bytes: Option<u64>,
    /// Free disk bytes on the cold-expert spill filesystem probed once before loading begins.
    pub avail_disk_bytes: Option<u64>,
    /// Optional explicit cold-expert backing override.
    pub cold_backing_override: ColdExpertBackingOverride,
}

/// Unified, deterministic host memory placement plan for cold MoE experts and Layer-1 PLE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemoryPlan {
    /// Cold-expert backing (`Heap` vs `TmpFileMmap`).
    pub cold_backing: ColdExpertBacking,
    /// Machine-readable reason code for `cold_backing`.
    pub cold_backing_reason: &'static str,
    /// Selected Layer-1 PLE host strategy.
    pub ple_strategy: PleHostStrategy,
    /// Power-of-two set count for the user-space FP16 PLE cache.
    pub ple_cache_sets: usize,
}

impl HostMemoryPlan {
    /// Computes the complete cold-expert and PLE host memory plan from a single upfront probe.
    #[must_use]
    pub fn plan(input: &HostMemoryInput) -> Self {
        let ram_after_cold = input
            .avail_ram_bytes
            .map(|r| r.saturating_sub(input.total_cold_bytes));
        let ple_strategy = if input.ple_bytes == 0 {
            PleHostStrategy::Disabled
        } else if input.ple_quant != PleRamQuant::Bf16Direct {
            PleHostStrategy::InRamQuantized
        } else if should_prewarm_ple_in_ram(input.ple_bytes, ram_after_cold) {
            PleHostStrategy::RamPrewarmMmap
        } else {
            PleHostStrategy::DirectIoUring
        };
        let (cold_backing, cold_backing_reason) = select_cold_expert_backing(
            input.total_cold_bytes,
            input.avail_ram_bytes,
            input.avail_disk_bytes,
            matches!(ple_strategy, PleHostStrategy::RamPrewarmMmap),
            input.cold_backing_override,
        );
        let ple_cache_sets = if matches!(ple_strategy, PleHostStrategy::DirectIoUring) {
            let rem = match cold_backing {
                ColdExpertBacking::Heap => ram_after_cold,
                ColdExpertBacking::TmpFileMmap => input.avail_ram_bytes,
            };
            compute_direct_ple_cache_sets(input.ple_dim, input.ple_total_rows, rem)
        } else {
            PLE_CACHE_SETS
        };
        Self {
            cold_backing,
            cold_backing_reason,
            ple_strategy,
            ple_cache_sets,
        }
    }
}

/// Returns `true` when host `MemAvailable` can hold PLE shards in Linux page cache with headroom.
#[must_use]
pub(crate) fn should_prewarm_ple_in_ram(ple_bytes: u64, mem_available_bytes: Option<u64>) -> bool {
    let need = ple_bytes.saturating_add((ple_bytes / 8).max(PLE_PREWARM_MIN_HEADROOM_BYTES));
    ple_bytes > 0 && mem_available_bytes.is_some_and(|a| a >= need)
}

/// Selects cold-expert host backing (`Heap` vs `TmpFileMmap`) from cold footprint, host RAM,
/// spill disk headroom, whether PLE uses Linux Page Cache, and optional override.
#[must_use]
pub(crate) fn select_cold_expert_backing(
    total_cold_bytes: u64,
    avail_ram_bytes: Option<u64>,
    avail_disk_bytes: Option<u64>,
    ple_uses_page_cache: bool,
    override_mode: ColdExpertBackingOverride,
) -> (ColdExpertBacking, &'static str) {
    if total_cold_bytes == 0 {
        return (ColdExpertBacking::Heap, "empty");
    }
    let need_disk = total_cold_bytes.saturating_add(COLD_EXPERT_SPILL_DISK_HEADROOM_BYTES);
    let enough_disk = avail_disk_bytes.is_none_or(|free| free >= need_disk);
    match override_mode {
        ColdExpertBackingOverride::ForceHeap => (ColdExpertBacking::Heap, "env_override_heap"),
        ColdExpertBackingOverride::ForceTmpFileMmap if enough_disk => {
            (ColdExpertBacking::TmpFileMmap, "env_override_tmpfile_mmap")
        }
        ColdExpertBackingOverride::ForceTmpFileMmap => {
            (ColdExpertBacking::Heap, "env_override_insufficient_disk")
        }
        ColdExpertBackingOverride::Auto => {
            let pct = if ple_uses_page_cache {
                COLD_EXPERT_RAM_PCT_WITH_PLE_PAGE_CACHE
            } else {
                COLD_EXPERT_RAM_PCT_WITHOUT_PLE_PAGE_CACHE
            };
            let exceeds = avail_ram_bytes
                .is_some_and(|r| total_cold_bytes > (r / 100) * pct + ((r % 100) * pct) / 100);
            match (exceeds, enough_disk) {
                (true, true) => (ColdExpertBacking::TmpFileMmap, "ram_threshold_exceeded"),
                (true, false) => (ColdExpertBacking::Heap, "insufficient_disk_fallback"),
                (false, _) => (ColdExpertBacking::Heap, "fits_in_ram"),
            }
        }
    }
}

/// Computes a power-of-two set count for the bounded user-space FP16 PLE cache under `DirectIoUring`.
#[must_use]
pub(crate) fn compute_direct_ple_cache_sets(
    ple_dim: usize,
    total_rows: u64,
    avail_ram_bytes: Option<u64>,
) -> usize {
    if ple_dim == 0 || total_rows == 0 {
        return 1;
    }
    let bps = PLE_CACHE_WAYS.saturating_mul(16 + ple_dim * 2).max(1) as u64;
    let target = avail_ram_bytes.map_or(DIRECT_PLE_CACHE_MIN_BYTES, |a| {
        (a.saturating_sub(DIRECT_PLE_CACHE_RAM_FLOOR_BYTES) / 2)
            .clamp(DIRECT_PLE_CACHE_MIN_BYTES, DIRECT_PLE_CACHE_MAX_BYTES)
    });
    let raw = usize::try_from(target / bps).unwrap_or(usize::MAX);
    let pow2 = if raw == 0 {
        1
    } else {
        1usize << (usize::BITS - 1 - raw.leading_zeros())
    };
    let cap = usize::try_from(total_rows.div_ceil(PLE_CACHE_WAYS as u64))
        .ok()
        .and_then(usize::checked_next_power_of_two)
        .unwrap_or(usize::MAX)
        .max(1);
    pow2.min(cap).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn host_memory_plan_selects_optimal_backing_across_64g_92g_and_192g_hosts() {
        use ColdExpertBacking::{Heap, TmpFileMmap as Tmp};
        use ColdExpertBackingOverride::{Auto, ForceHeap, ForceTmpFileMmap};
        use PleHostStrategy::{DirectIoUring as Dio, RamPrewarmMmap as Pre};

        let base = HostMemoryInput {
            total_cold_bytes: 58 * GIB,
            ple_quant: PleRamQuant::Bf16Direct,
            ple_bytes: (38.15 * GIB as f64) as u64,
            ple_dim: 160,
            ple_total_rows: 320_000_000,
            avail_ram_bytes: None,
            avail_disk_bytes: Some(200 * GIB),
            cold_backing_override: Auto,
        };
        let chk = |ram: u64, disk: u64, ovr, want| {
            let mut inp = base;
            (
                inp.avail_ram_bytes,
                inp.avail_disk_bytes,
                inp.cold_backing_override,
            ) = (Some(ram * GIB), Some(disk * GIB), ovr);
            let p = HostMemoryPlan::plan(&inp);
            assert_eq!(
                (
                    p.cold_backing,
                    p.cold_backing_reason,
                    p.ple_strategy,
                    p.ple_cache_sets
                ),
                want
            );
        };
        chk(
            58,
            200,
            Auto,
            (Tmp, "ram_threshold_exceeded", Dio, 2_097_152),
        );
        chk(85, 200, Auto, (Heap, "fits_in_ram", Dio, 2_097_152));
        chk(184, 200, Auto, (Heap, "fits_in_ram", Pre, PLE_CACHE_SETS));
        chk(
            58,
            50,
            Auto,
            (Heap, "insufficient_disk_fallback", Dio, 65_536),
        );
        chk(58, 200, ForceHeap, (Heap, "env_override_heap", Dio, 65_536));

        assert_eq!(
            ColdExpertBackingOverride::parse_env(Some("heap")),
            ForceHeap
        );
        assert_eq!(
            ColdExpertBackingOverride::parse_env(Some("tmpfile")),
            ForceTmpFileMmap
        );
        assert_eq!(ColdExpertBackingOverride::parse_env(None), Auto);
        assert_eq!(
            compute_direct_ple_cache_sets(160, 320_000_000, None),
            65_536
        );
        assert_eq!(
            compute_direct_ple_cache_sets(160, 320_000_000, Some(10 * GIB)),
            65_536
        );
        assert_eq!(
            compute_direct_ple_cache_sets(160, 320_000_000, Some(20 * GIB)),
            1_048_576
        );
        assert_eq!(compute_direct_ple_cache_sets(160, 16, Some(27 * GIB)), 2);
    }
}
