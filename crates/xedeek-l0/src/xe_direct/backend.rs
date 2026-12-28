//! Context-level direct `xe.ko` state shared by every handle created from one `L0Context`:
//! render-node discovery, full-VRAM device, the shared `64 MiB` instruction VA window, and
//! module images resident inside it.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use crate::error::{L0Error, L0Result};

use super::device::{XeDevice, XeVaWindow};
use super::heap::{stage_zebin_blobs, LoadedKernel};
use super::mem::XeBuffer;
use super::ring::XePersistentRing;

/// Reserved PPGTT instruction window shared by every module of one context (no physical
/// VRAM until modules load), so all kernels share one `STATE_BASE_ADDRESS.InstructionBase`.
pub(crate) const INSTRUCTION_WINDOW_BYTES: u64 = 64 * 1024 * 1024;
/// Resident VRAM BO backing `private_base_stateless` (no shipped kernel uses private memory).
const PRIVATE_SCRATCH_BYTES: usize = 64 * 1024;
/// Zeroed VRAM source chunk replicated by BCS block copies for `fill_zero`.
pub(crate) const ZERO_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Shared slot holding the ESIMD 256B-streaming `CaptureAuxSlice` kernel once `NormsRope` loads,
/// letting `XeStreamQueue` execute aligned D2H/D2D/H2D copies and large `fill_zero` on CCS without
/// a `CCS <-> BCS0` engine switch or full LLC flush.
pub(crate) type CcsCopyKernelSlot = Arc<Mutex<Option<(Weak<XeModuleImage>, Arc<LoadedKernel>)>>>;

/// Shared cross-stream coherence state coordinating persistent CCS rings and BCS copy streams
/// within one `L0Context` (zero overhead on pure single-stream CCS decode).
pub(crate) struct XeCoherenceState {
    ccs_l3_dirty: AtomicBool,
    bcs_write_epoch: AtomicU64,
    ccs_rings: Mutex<Vec<Weak<XePersistentRing>>>,
}

impl XeCoherenceState {
    fn new() -> Self {
        Self {
            ccs_l3_dirty: AtomicBool::new(false),
            bcs_write_epoch: AtomicU64::new(0),
            ccs_rings: Mutex::new(Vec::new()),
        }
    }

    pub(crate) fn register_ccs_ring(&self, ring: &Arc<XePersistentRing>) {
        let mut guard = self
            .ccs_rings
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.retain(|w| w.strong_count() > 0);
        let weak = Arc::downgrade(ring);
        if !guard.iter().any(|w| Weak::ptr_eq(w, &weak)) {
            guard.push(weak);
        }
    }

    #[inline]
    pub(crate) fn mark_ccs_l3_dirty(&self) {
        if !self.ccs_l3_dirty.load(Ordering::Relaxed) {
            self.ccs_l3_dirty.store(true, Ordering::Release);
        }
    }

    #[inline]
    pub(crate) fn note_bcs_write(&self) {
        self.bcs_write_epoch.fetch_add(1, Ordering::Release);
    }

    #[inline]
    pub(crate) fn bcs_write_epoch(&self) -> u64 {
        self.bcs_write_epoch.load(Ordering::Acquire)
    }

    fn live_rings(&self) -> Vec<Arc<XePersistentRing>> {
        let mut guard = self
            .ccs_rings
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.retain(|w| w.strong_count() > 0);
        guard.iter().filter_map(Weak::upgrade).collect()
    }

    /// Flush L3 to GDDR6 and park any idle persistent CCS rings before a BCS stream reads VRAM.
    pub(crate) fn prepare_bcs_read(&self) -> L0Result<()> {
        if !self.ccs_l3_dirty.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        let mut any_still_busy = false;
        for ring in self.live_rings() {
            if !ring.park_if_idle()? {
                any_still_busy = true;
            }
        }
        if any_still_busy {
            self.ccs_l3_dirty.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Park any OTHER idle CCS rings before arming `current` so two CCS queues do not
    /// time-slice spinning `MI_SEMAPHORE_WAIT` loops on CCS0.
    pub(crate) fn park_other_idle_ccs_rings(
        &self,
        current: &Arc<XePersistentRing>,
    ) -> L0Result<()> {
        for ring in self.live_rings() {
            if !Arc::ptr_eq(&ring, current) {
                let _ = ring.park_if_idle()?;
            }
        }
        Ok(())
    }
}

/// Env-gated (`XEDEEK_XE_DIRECT_STATS=1`) hardware packet and persistent-ring attribution
/// counters (zero atomic writes when unset; dumped and reset on [`XeBackend::drop`]).
pub(crate) struct XeDirectStats {
    pub(crate) sysmem_inv_reads_host_svm: AtomicU64,
    pub(crate) sysmem_inv_bcs_write_epoch: AtomicU64,
    pub(crate) sysmem_inv_h2d_sysmem: AtomicU64,
    pub(crate) ccs_full_flush: AtomicU64,
    pub(crate) append_barrier: AtomicU64,
    pub(crate) append_barrier_signal: AtomicU64,
    pub(crate) pipeline_select: AtomicU64,
    pub(crate) state_compute_mode: AtomicU64,
    pub(crate) cfe_state: AtomicU64,
    pub(crate) ccs_batch_preamble: AtomicU64,
    pub(crate) compute_walkers: AtomicU64,
    pub(crate) ring_submits: AtomicU64,
    pub(crate) ring_wraps: AtomicU64,
    pub(crate) ring_parks: AtomicU64,
    pub(crate) ring_rearms: AtomicU64,
    pub(crate) ring_dc_flush_tails: AtomicU64,
    pub(crate) h2d_vram_staged: AtomicU64,
    pub(crate) h2d_inline_sdi: AtomicU64,
    pub(crate) d2h_st_uc: AtomicU64,
    pub(crate) bcs_submits: AtomicU64,
}

impl XeDirectStats {
    const fn new() -> Self {
        Self {
            sysmem_inv_reads_host_svm: AtomicU64::new(0),
            sysmem_inv_bcs_write_epoch: AtomicU64::new(0),
            sysmem_inv_h2d_sysmem: AtomicU64::new(0),
            ccs_full_flush: AtomicU64::new(0),
            append_barrier: AtomicU64::new(0),
            append_barrier_signal: AtomicU64::new(0),
            pipeline_select: AtomicU64::new(0),
            state_compute_mode: AtomicU64::new(0),
            cfe_state: AtomicU64::new(0),
            ccs_batch_preamble: AtomicU64::new(0),
            compute_walkers: AtomicU64::new(0),
            ring_submits: AtomicU64::new(0),
            ring_wraps: AtomicU64::new(0),
            ring_parks: AtomicU64::new(0),
            ring_rearms: AtomicU64::new(0),
            ring_dc_flush_tails: AtomicU64::new(0),
            h2d_vram_staged: AtomicU64::new(0),
            h2d_inline_sdi: AtomicU64::new(0),
            d2h_st_uc: AtomicU64::new(0),
            bcs_submits: AtomicU64::new(0),
        }
    }

    fn take_summary(&self) -> Option<String> {
        let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
        let svm = take(&self.sysmem_inv_reads_host_svm);
        let bcs_ep = take(&self.sysmem_inv_bcs_write_epoch);
        let h2d_sys = take(&self.sysmem_inv_h2d_sysmem);
        let sys_tot = svm + bcs_ep + h2d_sys;
        let full_flush = take(&self.ccs_full_flush);
        let bar = take(&self.append_barrier);
        let bar_sig = take(&self.append_barrier_signal);
        let pipe_sel = take(&self.pipeline_select);
        let scm = take(&self.state_compute_mode);
        let cfe = take(&self.cfe_state);
        let pre = take(&self.ccs_batch_preamble);
        let walkers = take(&self.compute_walkers);
        let r_sub = take(&self.ring_submits);
        let r_wrap = take(&self.ring_wraps);
        let r_park = take(&self.ring_parks);
        let r_rearm = take(&self.ring_rearms);
        let r_dc = take(&self.ring_dc_flush_tails);
        let h2d_stg = take(&self.h2d_vram_staged);
        let h2d_sdi = take(&self.h2d_inline_sdi);
        let d2h_uc = take(&self.d2h_st_uc);
        let bcs_sub = take(&self.bcs_submits);
        let any = sys_tot
            | full_flush
            | bar
            | pipe_sel
            | scm
            | cfe
            | pre
            | walkers
            | r_sub
            | r_wrap
            | r_park
            | r_rearm
            | r_dc
            | h2d_stg
            | h2d_sdi
            | d2h_uc
            | bcs_sub;
        if any == 0 {
            return None;
        }
        Some(format!(
            "=== xe_direct hardware packet stats (XEDEEK_XE_DIRECT_STATS=1; A1_defer_barrier={} A2_ioh_wb={} A3_stage16k={}) ===\n\
             ccs_sysmem_read_invalidate: total={sys_tot} (reads_host_svm={svm}, bcs_write_epoch={bcs_ep}, h2d_sysmem={h2d_sys})\n\
             ccs_full_flush: {full_flush} | append_barrier: {bar} (with_signal={bar_sig}) | compute_walkers: {walkers}\n\
             ccs_mode_packets: preamble={pre}, pipeline_select={pipe_sel}, state_compute_mode={scm}, cfe_state={cfe}\n\
             ring: submits={r_sub}, wraps={r_wrap}, parks={r_park}, rearms={r_rearm}, dc_flush_tails={r_dc}\n\
             transfers: h2d_vram_staged={h2d_stg}, h2d_inline_sdi={h2d_sdi}, d2h_st_uc={d2h_uc}, bcs_submits={bcs_sub}",
            u8::from(ab_defer_barrier_enabled()),
            u8::from(ab_ioh_wb_enabled()),
            u8::from(ab_stage16k_enabled()),
        ))
    }
}

static XE_DIRECT_STATS: XeDirectStats = XeDirectStats::new();

pub(crate) fn parse_stats_enabled(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some(v)
            if v == "1"
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("yes")
    )
}

pub(crate) fn parse_flag_default_on(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("no")
    )
}

#[inline]
pub(crate) fn ab_defer_barrier_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_flag_default_on(std::env::var("XEDEEK_AB_DEFER_BARRIER").ok().as_deref())
    })
}

#[inline]
pub(crate) fn ab_ioh_wb_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_flag_default_on(std::env::var("XEDEEK_AB_IOH_WB").ok().as_deref())
    })
}

#[inline]
pub(crate) fn ab_stage16k_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_flag_default_on(std::env::var("XEDEEK_AB_STAGE16K").ok().as_deref())
    })
}

#[inline]
pub(crate) fn stats_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_stats_enabled(std::env::var("XEDEEK_XE_DIRECT_STATS").ok().as_deref())
    })
}

#[inline]
pub(crate) fn record_stat(counter: fn(&XeDirectStats) -> &AtomicU64) {
    if stats_enabled() {
        counter(&XE_DIRECT_STATS).fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn record_ring_submit(is_wrap: bool, flush_dc: bool) {
    if stats_enabled() {
        XE_DIRECT_STATS.ring_submits.fetch_add(1, Ordering::Relaxed);
        if is_wrap {
            XE_DIRECT_STATS.ring_wraps.fetch_add(1, Ordering::Relaxed);
        }
        if flush_dc {
            XE_DIRECT_STATS
                .ring_dc_flush_tails
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Direct `xe.ko` backend owned by an `L0Context`.
pub(crate) struct XeBackend {
    device: XeDevice,
    instruction_window: Arc<XeVaWindow>,
    private_scratch: XeBuffer,
    zero_chunk: XeBuffer,
    ccs_copy_kernel: CcsCopyKernelSlot,
    ccs_d2h_uc_kernel: CcsCopyKernelSlot,
    coherence: Arc<XeCoherenceState>,
}

impl XeBackend {
    /// Wrap an opened device, reserving the instruction window and shared scratch/zero BOs.
    pub(crate) fn new(device: XeDevice) -> L0Result<Self> {
        let instruction_window = XeVaWindow::reserve(&device, INSTRUCTION_WINDOW_BYTES)?;
        let private_scratch = XeBuffer::alloc_vram(&device, PRIVATE_SCRATCH_BYTES)?;
        let mut zero_chunk = XeBuffer::alloc_vram_mappable(&device, ZERO_CHUNK_BYTES)?;
        zero_chunk
            .as_mut_slice()
            .ok_or_else(|| L0Error::InvalidArgument("zero chunk is not CPU-mapped".into()))?
            .fill(0);
        super::dispatch::cpu_wc_store_fence();
        Ok(Self {
            device,
            instruction_window,
            private_scratch,
            zero_chunk,
            ccs_copy_kernel: Arc::new(Mutex::new(None)),
            ccs_d2h_uc_kernel: Arc::new(Mutex::new(None)),
            coherence: Arc::new(XeCoherenceState::new()),
        })
    }

    pub(crate) fn coherence(&self) -> Arc<XeCoherenceState> {
        Arc::clone(&self.coherence)
    }

    pub(crate) fn ccs_copy_kernel_slot(&self) -> CcsCopyKernelSlot {
        Arc::clone(&self.ccs_copy_kernel)
    }

    pub(crate) fn ccs_d2h_uc_kernel_slot(&self) -> CcsCopyKernelSlot {
        Arc::clone(&self.ccs_d2h_uc_kernel)
    }

    pub(crate) const fn device(&self) -> &XeDevice {
        &self.device
    }

    pub(crate) fn instruction_base_va(&self) -> u64 {
        self.instruction_window.base()
    }

    pub(crate) const fn private_scratch_va(&self) -> u64 {
        self.private_scratch.gpu_va()
    }

    pub(crate) const fn zero_chunk_va(&self) -> u64 {
        self.zero_chunk.gpu_va()
    }

    /// Parse `.zebin` ELFs in parallel and upload all `.text` sections into one CPU-visible
    /// VRAM BO placed inside the shared instruction window.
    pub(crate) fn load_module_image(&self, blobs: &[&[u8]]) -> L0Result<Arc<XeModuleImage>> {
        let staged = stage_zebin_blobs(blobs)?;
        let mut bo = XeBuffer::alloc_vram_mappable_in_window(
            &self.device,
            &self.instruction_window,
            staged.image.len(),
        )?;
        bo.write_bytes(0, &staged.image)?;
        super::dispatch::cpu_wc_store_fence();
        let window_offset = u32::try_from(bo.gpu_va() - self.instruction_base_va())
            .map_err(|_| L0Error::Zebin("module BO outside the instruction window".into()))?;
        let kernels = staged
            .kernels
            .into_iter()
            .map(|mut k| {
                // Rebase so `text_offset` is relative to the shared instruction window base.
                k.text_offset += window_offset;
                (k.name.clone(), Arc::new(k))
            })
            .collect();
        let image = Arc::new(XeModuleImage { _bo: bo, kernels });
        if let Some((_, k)) = image.kernels.iter().find(|(name, _)| {
            name.contains("launch_capture_aux_slice") && name.contains("nd_itemILi2EEEE_")
        }) {
            if let Ok(mut slot) = self.ccs_copy_kernel.lock() {
                *slot = Some((Arc::downgrade(&image), Arc::clone(k)));
            }
        }
        if let Some((_, k)) = image.kernels.iter().find(|(name, _)| {
            name.contains("launch_xe_copy_d2h_uc") && name.contains("nd_itemILi1EEEE_")
        }) {
            if let Ok(mut slot) = self.ccs_d2h_uc_kernel.lock() {
                *slot = Some((Arc::downgrade(&image), Arc::clone(k)));
            }
        }
        Ok(image)
    }
}

impl Drop for XeBackend {
    fn drop(&mut self) {
        if stats_enabled() {
            if let Some(summary) = XE_DIRECT_STATS.take_summary() {
                eprintln!("{summary}");
            }
        }
    }
}

/// Resident ISA image for one or more `.zebin` ELFs inside the instruction window.
///
/// Every [`LoadedKernel::text_offset`] is relative to the context's instruction window base.
pub(crate) struct XeModuleImage {
    _bo: XeBuffer,
    kernels: HashMap<String, Arc<LoadedKernel>>,
}

impl XeModuleImage {
    pub(crate) fn kernel(&self, name: &str) -> Option<&Arc<LoadedKernel>> {
        self.kernels.get(name)
    }
}

/// Short diagnostic reason recorded when `Auto` backend selection falls back to Level Zero.
pub(crate) type FallbackReason = &'static str;

/// Find the first Intel render node bound to `xe.ko` via sysfs (`/sys/class/drm/renderD*`).
pub(crate) fn find_xe_render_node() -> Result<PathBuf, FallbackReason> {
    let mut nodes: Vec<String> = fs::read_dir("/dev/dri")
        .map_err(|_| "no_render_node")?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|name| name.starts_with("renderD"))
        .collect();
    nodes.sort();
    let mut reason = "no_render_node";
    for name in nodes {
        let sys = Path::new("/sys/class/drm").join(&name).join("device");
        let vendor = fs::read_to_string(sys.join("vendor")).unwrap_or_default();
        if vendor.trim() != "0x8086" {
            continue;
        }
        let driver = fs::read_link(sys.join("driver")).ok();
        match driver
            .as_deref()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
        {
            Some("xe") => return Ok(Path::new("/dev/dri").join(name)),
            Some("i915") => reason = "i915",
            _ => {}
        }
    }
    Err(reason)
}

/// Best-effort PCI device ID from `xe.ko` sysfs (`None` if unreadable).
pub(crate) fn sysfs_device_id(render_node: &Path) -> Option<u32> {
    let name = render_node.file_name()?;
    let raw =
        fs::read_to_string(Path::new("/sys/class/drm").join(name).join("device/device")).ok()?;
    u32::from_str_radix(raw.trim().trim_start_matches("0x"), 16).ok()
}

/// Best-effort maximum GT frequency in MHz from `xe.ko` sysfs (`0` if unavailable).
pub(crate) fn sysfs_max_freq_mhz(render_node: &Path) -> u32 {
    render_node
        .file_name()
        .map(|name| {
            Path::new("/sys/class/drm")
                .join(name)
                .join("device/tile0/gt0/freq0/max_freq")
        })
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_toggle_and_summary_reset() {
        assert!(!parse_stats_enabled(None));
        assert!(!parse_stats_enabled(Some("0")));
        assert!(!parse_stats_enabled(Some("false")));
        assert!(parse_stats_enabled(Some("1")));
        assert!(parse_stats_enabled(Some("TRUE")));
        assert!(parse_flag_default_on(None));
        assert!(parse_flag_default_on(Some("1")));
        assert!(!parse_flag_default_on(Some("0")));
        assert!(!parse_flag_default_on(Some("off")));

        let stats = XeDirectStats::new();
        assert!(stats.take_summary().is_none());
        stats.sysmem_inv_reads_host_svm.fetch_add(3, Ordering::Relaxed);
        stats.sysmem_inv_bcs_write_epoch.fetch_add(2, Ordering::Relaxed);
        stats.sysmem_inv_h2d_sysmem.fetch_add(1, Ordering::Relaxed);
        stats.ring_submits.fetch_add(10, Ordering::Relaxed);
        let summary = stats.take_summary().expect("non-zero stats should format");
        assert!(summary.contains("total=6 (reads_host_svm=3, bcs_write_epoch=2, h2d_sysmem=1)"));
        assert!(summary.contains("submits=10"));
        assert!(stats.take_summary().is_none());
    }
}
