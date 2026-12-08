//! Core [`KernelCatalog`] storage, `.zebin_pack` / `.o` loading, and dispatch sink traits.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::cmdlist::{ImmediateList, L0Runtime};
use crate::context::L0Context;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::{build_hot_kernel_table, HotKernel, HOT_KERNEL_COUNT};
use crate::module::{GroupCount, GroupSize, Kernel, LaunchArgs, Module};
use crate::unit::KernelUnit;
use crate::zebin::ZebinBundle;
use crate::zebin_pack::{resolve_pack_path_for_arch, ZebinPack};

const HOT_UNSET: u32 = u32::MAX;

/// Borrow an [`L0Context`] from either [`L0Context`] or [`L0Runtime`].
pub trait AsL0Context {
    /// Return the underlying Level Zero context handle wrapper.
    fn as_l0_context(&self) -> &L0Context;
}

impl AsL0Context for L0Context {
    #[inline]
    fn as_l0_context(&self) -> &L0Context {
        self
    }
}

impl AsL0Context for L0Runtime {
    #[inline]
    fn as_l0_context(&self) -> &L0Context {
        self.context()
    }
}

/// Target command list abstraction for compute kernel launches (implemented by [`ImmediateList`]).
pub trait ComputeSink {
    /// Enqueue a kernel launch on this compute command list.
    fn launch_kernel(
        &mut self,
        kernel: &Kernel,
        group_size: GroupSize,
        group_count: GroupCount,
        args: &LaunchArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()>;

    /// Enqueue a 1D kernel launch (`GroupSize::d1(local)`, `GroupCount::d1(groups)`).
    #[inline]
    fn launch_1d(
        &mut self,
        kernel: &Kernel,
        local: u32,
        groups: u32,
        args: &LaunchArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.launch_kernel(
            kernel,
            GroupSize::d1(local),
            GroupCount::d1(groups),
            args,
            signal,
            wait,
        )
    }

    /// Enqueue a 2D kernel launch (`GroupSize::new(lx, ly, 1)`, `GroupCount::new(gx, gy, 1)`).
    #[inline]
    fn launch_2d(
        &mut self,
        kernel: &Kernel,
        local: (u32, u32),
        groups: (u32, u32),
        args: &LaunchArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.launch_kernel(
            kernel,
            GroupSize::new(local.0, local.1, 1),
            GroupCount::new(groups.0, groups.1, 1),
            args,
            signal,
            wait,
        )
    }

    /// Enqueue an unsignaled 1D kernel launch with no wait events.
    #[inline]
    fn exec_1d(
        &mut self,
        kernel: &Kernel,
        local: u32,
        groups: u32,
        args: &LaunchArgs,
    ) -> L0Result<()> {
        self.launch_1d(kernel, local, groups, args, None, &[])
    }

    /// Enqueue an unsignaled 2D kernel launch with no wait events.
    #[inline]
    fn exec_2d(
        &mut self,
        kernel: &Kernel,
        local: (u32, u32),
        groups: (u32, u32),
        args: &LaunchArgs,
    ) -> L0Result<()> {
        self.launch_2d(kernel, local, groups, args, None, &[])
    }
}

impl ComputeSink for ImmediateList {
    #[inline]
    fn launch_kernel(
        &mut self,
        kernel: &Kernel,
        group_size: GroupSize,
        group_count: GroupCount,
        args: &LaunchArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        self.launch(kernel, group_size, group_count, args, signal, wait)
    }
}

pub(crate) struct UnitEntry {
    pub(crate) _modules: Vec<Module>,
    pub(crate) kernels: Vec<Kernel>,
}

enum LazyCatalogSource {
    Pack(ZebinPack),
    ObjectDir(PathBuf),
}

/// Native `.zebin` catalog over compiled ESIMD/SYCL kernel units.
///
/// Supports both eager full-catalog loading ([`Self::load_from_dir`] / [`Self::load_from_pack`])
/// and selective per-family loading ([`Self::load_units_from_dir`] / [`Self::load_units_from_pack`])
/// where unrequested units initialize lazily on first access.
pub struct KernelCatalog {
    ctx: L0Context,
    source: Option<LazyCatalogSource>,
    pub(crate) units: [OnceLock<UnitEntry>; KernelUnit::ALL.len()],
    unit_locks: [Mutex<()>; KernelUnit::ALL.len()],
    hot_kernels: Box<[AtomicU32]>,
}

impl fmt::Debug for KernelCatalog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let loaded_units = self.units.iter().filter(|u| u.get().is_some()).count();
        f.debug_struct("KernelCatalog")
            .field("loaded_units", &loaded_units)
            .field("total_kernels", &self.total_kernel_count())
            .finish_non_exhaustive()
    }
}

impl KernelCatalog {
    /// Load all units of a [`KernelCatalog`] directly from a standalone `.zebin_pack` (`XZBP` v1)
    /// file with zero dependency on CMake `build/` `.o` objects.
    ///
    /// When the active Level Zero device maps to a known target architecture
    /// ([`DeviceInfo::expected_device_arch`](crate::context::DeviceInfo::expected_device_arch)),
    /// validates that `pack.device_arch()` matches it.
    pub fn load_from_pack<C: AsL0Context + ?Sized>(
        runtime: &C,
        pack_path: impl AsRef<Path>,
    ) -> L0Result<Self> {
        let ctx = runtime.as_l0_context();
        let expected_arch = ctx.device_info().expected_device_arch();
        Self::load_from_pack_for_arch(ctx, pack_path, expected_arch)
    }

    /// Load all units of a [`KernelCatalog`] from a `.zebin_pack` file, enforcing `expected_arch` if `Some`.
    pub fn load_from_pack_for_arch<C: AsL0Context + ?Sized>(
        runtime: &C,
        pack_path: impl AsRef<Path>,
        expected_arch: Option<&str>,
    ) -> L0Result<Self> {
        Self::load_units_from_pack_for_arch(runtime, pack_path, expected_arch, &KernelUnit::ALL)
    }

    /// Load only `initial_units` eagerly from a `.zebin_pack` file while keeping the remaining
    /// units available for lazy on-demand initialization on first access.
    pub fn load_units_from_pack<C: AsL0Context + ?Sized>(
        runtime: &C,
        pack_path: impl AsRef<Path>,
        initial_units: &[KernelUnit],
    ) -> L0Result<Self> {
        let ctx = runtime.as_l0_context();
        let expected_arch = ctx.device_info().expected_device_arch();
        Self::load_units_from_pack_for_arch(ctx, pack_path, expected_arch, initial_units)
    }

    /// Load only `initial_units` eagerly from a `.zebin_pack` file, enforcing `expected_arch` if `Some`.
    pub fn load_units_from_pack_for_arch<C: AsL0Context + ?Sized>(
        runtime: &C,
        pack_path: impl AsRef<Path>,
        expected_arch: Option<&str>,
        initial_units: &[KernelUnit],
    ) -> L0Result<Self> {
        let pack = ZebinPack::from_file(pack_path)?;
        if let Some(expected) = expected_arch {
            if pack.device_arch() != expected {
                return Err(L0Error::Zebin(format!(
                    "zebin_pack arch `{}` does not match detected GPU arch `{expected}`",
                    pack.device_arch()
                )));
            }
        }
        let ctx = runtime.as_l0_context();
        let eager_all = initial_units.len() == KernelUnit::ALL.len();
        let catalog = Self::empty(
            ctx.clone(),
            if eager_all {
                None
            } else {
                Some(LazyCatalogSource::Pack(pack.clone()))
            },
        );
        if eager_all {
            for (unit, bundle) in pack.iter_bundles() {
                catalog.install_unit_from_bundle(unit, bundle)?;
            }
        } else {
            for &unit in initial_units {
                if let Some(bundle) = pack.bundle_for(unit) {
                    catalog.install_unit_from_bundle(unit, bundle)?;
                }
            }
        }
        catalog.rebuild_all_hot_kernels();
        Ok(catalog)
    }

    /// Load all units of a [`KernelCatalog`] from `dir`, preferring a standalone `.zebin_pack`
    /// matching the detected GPU architecture (e.g. `xedeek_bmg_g21.zebin_pack` on Arc Battlemage
    /// or `xedeek_acm_g10.zebin_pack` on Arc Alchemist), and falling back to `.o` object extraction
    /// only when no pack is present.
    pub fn load_from_dir<C: AsL0Context + ?Sized>(
        runtime: &C,
        dir: impl AsRef<Path>,
    ) -> L0Result<Self> {
        Self::load_units_from_dir(runtime, dir, &KernelUnit::ALL)
    }

    /// Load only `initial_units` eagerly from `dir` (preferring an arch-matching `.zebin_pack`),
    /// leaving all other units for lazy on-demand loading if accessed later (e.g. by a drafter).
    pub fn load_units_from_dir<C: AsL0Context + ?Sized>(
        runtime: &C,
        dir: impl AsRef<Path>,
        initial_units: &[KernelUnit],
    ) -> L0Result<Self> {
        let dir = dir.as_ref();
        let expected_arch = runtime.as_l0_context().device_info().expected_device_arch();
        if let Some(pack_path) = resolve_pack_path_for_arch(dir, expected_arch) {
            return Self::load_units_from_pack_for_arch(
                runtime,
                pack_path,
                expected_arch,
                initial_units,
            );
        }
        Self::from_object_files_dir(runtime.as_l0_context(), dir, initial_units)
    }

    fn empty(ctx: L0Context, source: Option<LazyCatalogSource>) -> Self {
        let hot_kernels = (0..HOT_KERNEL_COUNT)
            .map(|_| AtomicU32::new(HOT_UNSET))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            ctx,
            source,
            units: std::array::from_fn(|_| OnceLock::new()),
            unit_locks: std::array::from_fn(|_| Mutex::new(())),
            hot_kernels,
        }
    }

    fn from_object_files_dir(
        ctx: &L0Context,
        dir: &Path,
        initial_units: &[KernelUnit],
    ) -> L0Result<Self> {
        let eager_all = initial_units.len() == KernelUnit::ALL.len();
        let catalog = Self::empty(
            ctx.clone(),
            if eager_all {
                None
            } else {
                Some(LazyCatalogSource::ObjectDir(dir.to_path_buf()))
            },
        );
        if eager_all {
            for unit in KernelUnit::REQUIRED {
                let path = dir.join(unit.file_name());
                let bundle = ZebinBundle::from_object_file(&path)?;
                catalog.install_unit_from_bundle(unit, &bundle)?;
            }
            for unit in [
                KernelUnit::Dflash2,
                KernelUnit::FlashAttn,
                KernelUnit::SwaAttn,
                KernelUnit::LoopOps,
            ] {
                let path = dir.join(unit.file_name());
                if path.exists() {
                    let bundle = ZebinBundle::from_object_file(&path)?;
                    catalog.install_unit_from_bundle(unit, &bundle)?;
                }
            }
        } else {
            for &unit in initial_units {
                let path = dir.join(unit.file_name());
                if path.exists() || KernelUnit::REQUIRED.contains(&unit) {
                    let bundle = ZebinBundle::from_object_file(&path)?;
                    catalog.install_unit_from_bundle(unit, &bundle)?;
                }
            }
        }
        catalog.rebuild_all_hot_kernels();
        Ok(catalog)
    }

    fn build_unit_entry(ctx: &L0Context, bundle: &ZebinBundle) -> L0Result<UnitEntry> {
        let mut modules = Vec::with_capacity(bundle.blobs.len());
        let mut kernels: Vec<Kernel> = Vec::new();
        let mut by_name: HashMap<String, usize> = HashMap::new();

        for blob in &bundle.blobs {
            let module = Module::from_zebin_blob(ctx, blob)?;
            for kinfo in &blob.ze_info.kernels {
                let is_esimd = kinfo.execution_env.simd_size == 1;
                match by_name.get(&kinfo.name).copied() {
                    None => {
                        let kernel = module.kernel(&kinfo.name)?;
                        let idx = kernels.len();
                        kernels.push(kernel);
                        by_name.insert(kinfo.name.clone(), idx);
                    }
                    Some(idx) if kernels[idx].execution_env().simd_size != 1 && is_esimd => {
                        kernels[idx] = module.kernel(&kinfo.name)?;
                    }
                    Some(_) => {}
                }
            }
            modules.push(module);
        }

        Ok(UnitEntry {
            _modules: modules,
            kernels,
        })
    }

    fn install_unit_from_bundle(&self, unit: KernelUnit, bundle: &ZebinBundle) -> L0Result<()> {
        let uid = unit.id() as usize;
        if self.units[uid].get().is_some() {
            return Ok(());
        }
        let entry = Self::build_unit_entry(&self.ctx, bundle)?;
        let _ = self.units[uid].set(entry);
        Ok(())
    }

    fn rebuild_all_hot_kernels(&self) {
        let unit_kernels: [&[Kernel]; KernelUnit::ALL.len()] = std::array::from_fn(|uid| {
            self.units[uid]
                .get()
                .map_or(&[][..], |entry| entry.kernels.as_slice())
        });
        let table = build_hot_kernel_table(&unit_kernels);
        for (idx, slot) in table.into_iter().enumerate() {
            if let Some((u, k)) = slot {
                let packed = (u32::from(u) << 16) | u32::from(k);
                self.hot_kernels[idx].store(packed, Ordering::Release);
            }
        }
    }

    fn populate_hot_kernels_for_unit(&self, unit: KernelUnit) {
        let uid = unit.id() as usize;
        let Some(entry) = self.units[uid].get() else {
            return;
        };
        let mut unit_kernels: [&[Kernel]; KernelUnit::ALL.len()] = [&[]; KernelUnit::ALL.len()];
        unit_kernels[uid] = entry.kernels.as_slice();
        let table = build_hot_kernel_table(&unit_kernels);
        for (idx, slot) in table.into_iter().enumerate() {
            if let Some((u, k)) = slot {
                let packed = (u32::from(u) << 16) | u32::from(k);
                self.hot_kernels[idx].store(packed, Ordering::Release);
            }
        }
    }

    /// Ensures `unit` is loaded in Level Zero, initializing it lazily from the backing pack or
    /// object directory on first access when selective loading was used.
    pub fn ensure_unit(&self, unit: KernelUnit) -> L0Result<()> {
        let _ = self.unit_entry(unit)?;
        Ok(())
    }

    #[inline]
    fn unit_entry(&self, unit: KernelUnit) -> L0Result<&UnitEntry> {
        let uid = unit.id() as usize;
        if let Some(entry) = self.units[uid].get() {
            return Ok(entry);
        }
        self.load_unit_lazy(unit)
    }

    #[cold]
    fn load_unit_lazy(&self, unit: KernelUnit) -> L0Result<&UnitEntry> {
        let uid = unit.id() as usize;
        let _guard = self.unit_locks[uid]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = self.units[uid].get() {
            return Ok(entry);
        }
        let Some(source) = self.source.as_ref() else {
            return Err(L0Error::Zebin(format!("kernel unit {unit:?} not loaded")));
        };
        match source {
            LazyCatalogSource::Pack(pack) => {
                let bundle = pack.bundle_for(unit).ok_or_else(|| {
                    L0Error::Zebin(format!("kernel unit {unit:?} missing from zebin_pack"))
                })?;
                let entry = Self::build_unit_entry(&self.ctx, bundle)?;
                let _ = self.units[uid].set(entry);
            }
            LazyCatalogSource::ObjectDir(dir) => {
                let path = dir.join(unit.file_name());
                if !path.exists() {
                    return Err(L0Error::Zebin(format!("kernel unit {unit:?} not loaded")));
                }
                let bundle = ZebinBundle::from_object_file(&path)?;
                let entry = Self::build_unit_entry(&self.ctx, &bundle)?;
                let _ = self.units[uid].set(entry);
            }
        }
        self.populate_hot_kernels_for_unit(unit);
        self.units[uid]
            .get()
            .ok_or_else(|| L0Error::Zebin(format!("kernel unit {unit:?} not loaded")))
    }

    /// Returns `true` if `unit` is loaded or available for lazy initialization in this catalog.
    #[inline]
    pub fn has_unit(&self, unit: KernelUnit) -> bool {
        if self.units[unit.id() as usize].get().is_some() {
            return true;
        }
        match self.source.as_ref() {
            Some(LazyCatalogSource::Pack(pack)) => pack.bundle_for(unit).is_some(),
            Some(LazyCatalogSource::ObjectDir(dir)) => dir.join(unit.file_name()).exists(),
            None => false,
        }
    }

    /// Total number of unique kernels cached across all currently loaded units.
    pub fn total_kernel_count(&self) -> usize {
        self.units
            .iter()
            .filter_map(OnceLock::get)
            .map(|e| e.kernels.len())
            .sum()
    }

    /// Find the first cached [`Kernel`] in `unit` matching `predicate`.
    pub fn find_kernel<F>(&self, unit: KernelUnit, mut predicate: F) -> L0Result<&Kernel>
    where
        F: FnMut(&Kernel) -> bool,
    {
        let entry = self.unit_entry(unit)?;
        for k in &entry.kernels {
            if predicate(k) {
                return Ok(k);
            }
        }
        Err(L0Error::Zebin(format!(
            "no matching kernel found in {unit:?}"
        )))
    }

    #[inline]
    fn hot_kernel_opt(&self, key: HotKernel) -> Option<&Kernel> {
        let packed = self.hot_kernels.get(key.index())?.load(Ordering::Acquire);
        if packed == HOT_UNSET {
            return None;
        }
        let u = (packed >> 16) as usize;
        let k = (packed & 0xFFFF) as usize;
        self.units[u].get()?.kernels.get(k)
    }

    /// O(1) lookup for a pre-resolved [`HotKernel`], lazily loading `unit` on first access and
    /// falling back to `esimd_kernel` with `make_sub` only on miss.
    #[inline]
    pub fn hot_or_find_esimd<F>(
        &self,
        hot: Option<HotKernel>,
        unit: KernelUnit,
        make_sub: F,
    ) -> L0Result<&Kernel>
    where
        F: FnOnce() -> String,
    {
        if let Some(k) = hot.and_then(|id| self.hot_kernel_opt(id)) {
            return Ok(k);
        }
        let _ = self.unit_entry(unit)?;
        if let Some(k) = hot.and_then(|id| self.hot_kernel_opt(id)) {
            return Ok(k);
        }
        let sym = make_sub();
        self.esimd_kernel(unit, &[&sym])
    }

    /// O(1) lookup for a pre-resolved [`HotKernel`], lazily loading `unit` on first access and
    /// falling back to `find_kernel` only on miss.
    #[inline]
    pub fn hot_or_find<F>(
        &self,
        hot: Option<HotKernel>,
        unit: KernelUnit,
        predicate: F,
    ) -> L0Result<&Kernel>
    where
        F: FnMut(&Kernel) -> bool,
    {
        if let Some(k) = hot.and_then(|id| self.hot_kernel_opt(id)) {
            return Ok(k);
        }
        let _ = self.unit_entry(unit)?;
        if let Some(k) = hot.and_then(|id| self.hot_kernel_opt(id)) {
            return Ok(k);
        }
        self.find_kernel(unit, predicate)
    }

    fn esimd_kernel(&self, unit: KernelUnit, substrings: &[&str]) -> L0Result<&Kernel> {
        self.find_kernel(unit, |k| {
            k.execution_env().simd_size == 1 && substrings.iter().all(|sub| k.name().contains(sub))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_unit_all_covers_all_unique_ids_and_filenames() {
        use std::collections::HashSet;
        assert_eq!(KernelUnit::ALL.len(), 16);
        let mut names = HashSet::new();
        for (idx, &unit) in KernelUnit::ALL.iter().enumerate() {
            assert_eq!(unit.id() as usize, idx);
            assert_eq!(KernelUnit::from_id(unit.id()), Some(unit));
            assert!(names.insert(unit.file_name()));
        }
        assert_eq!(KernelUnit::from_id(KernelUnit::ALL.len() as u32), None);
    }
}
