//! Context-level direct `xe.ko` state shared by every handle created from one `L0Context`:
//! render-node discovery, full-VRAM device, the shared `64 MiB` instruction VA window, and
//! module images resident inside it.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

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
