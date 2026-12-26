//! Core [`KernelCatalog`] storage, `.zebin_pack` / `.o` loading, and dispatch sink traits.

pub mod hot_kernels;
pub mod mock;

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use self::mock::loop_ops_mock_kernels;
use crate::cmdlist::{ImmediateList, L0Runtime};
use crate::context::L0Context;
use crate::discovery::KernelSource;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::fat_binary::read_embedded_pack;
use crate::hot_kernels::{
    build_hot_kernel_table, synthesize_hot_mock_units, HotKernel, HOT_KERNEL_COUNT,
};
use crate::memory::{ArenaAlloc, DeviceArena};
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
    /// Returns `true` only for offline recording/mock sinks that validate synthetic virtual
    /// addresses without touching a real GPU. Live hardware sinks return `false`.
    #[inline]
    fn accepts_synthetic_buffers(&self) -> bool {
        false
    }

    /// Sets the profiling tag attached to subsequent kernel launches (no-op on non-profiling sinks).
    #[inline]
    fn set_profile_tag(&mut self, _tag: u8) {}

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

    /// Enqueue an asynchronous device-to-device copy between two [`ArenaAlloc`] slices.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors ImmediateList::copy_d2d_arena operands"
    )]
    fn copy_d2d_arena(
        &mut self,
        _arena: &mut DeviceArena,
        _dst: ArenaAlloc,
        _dst_offset: usize,
        _src: ArenaAlloc,
        _src_offset: usize,
        _len: usize,
        _signal: Option<&Event>,
        _wait: &[&Event],
    ) -> L0Result<()> {
        Err(L0Error::InvalidArgument(
            "copy_d2d_arena is not supported by this ComputeSink".into(),
        ))
    }
}

impl ComputeSink for ImmediateList {
    #[inline]
    fn set_profile_tag(&mut self, tag: u8) {
        ImmediateList::set_profile_tag(self, tag);
    }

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

    #[inline]
    fn copy_d2d_arena(
        &mut self,
        arena: &mut DeviceArena,
        dst: ArenaAlloc,
        dst_offset: usize,
        src: ArenaAlloc,
        src_offset: usize,
        len: usize,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ImmediateList::copy_d2d_arena(
            self, arena, dst, dst_offset, src, src_offset, len, signal, wait,
        )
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

// Flat and indirect kernels have identical arguments. Any matching variant can win hot lookup.
fn supports_indirect_slots<'a>(family: &str, names: impl IntoIterator<Item = &'a str>) -> bool {
    let mut variants = names
        .into_iter()
        .filter(|name| name.contains(family))
        .peekable();
    variants.peek().is_some() && variants.all(|name| name.contains("moe_slots_v1_abi"))
}

/// Native `.zebin` catalog over compiled ESIMD/SYCL kernel units.
///
/// Supports eager full-catalog loading ([`Self::load_from_dir`] / [`Self::load_from_pack`]),
/// selective per-family loading ([`Self::load_units_from_dir`]) with lazy on-demand init, and
/// offline CPU-only construction ([`Self::mock_all`], [`Self::from_mock_units`],
/// [`Self::from_zebin_pack_offline`]) for testing without `libze_loader.so.1`.
pub struct KernelCatalog {
    ctx: Option<L0Context>,
    source: Option<LazyCatalogSource>,
    pub(crate) units: [OnceLock<UnitEntry>; KernelUnit::ALL.len()],
    unit_locks: [Mutex<()>; KernelUnit::ALL.len()],
    hot_kernels: Box<[AtomicU32]>,
}

impl fmt::Debug for KernelCatalog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let loaded_units = self.units.iter().filter(|u| u.get().is_some()).count();
        f.debug_struct("KernelCatalog")
            .field("offline", &self.is_offline())
            .field("loaded_units", &loaded_units)
            .field("total_kernels", &self.total_kernel_count())
            .finish_non_exhaustive()
    }
}

impl KernelCatalog {
    /// Construct an offline catalog containing synthetic kernels for every [`HotKernel`] slot
    /// across all [`KernelUnit`]s plus the non-hot `LoopOps` ESIMD kernels.
    ///
    /// Intended for CPU-only tests paired with [`crate::RecordingComputeSink`]. Requires no
    /// `libze_loader.so.1` or Intel Arc GPU.
    pub fn mock_all() -> Self {
        let mut synth = synthesize_hot_mock_units();
        synth[KernelUnit::LoopOps.id() as usize].extend(loop_ops_mock_kernels());
        Self::from_mock_units(KernelUnit::ALL.into_iter().zip(synth))
    }

    /// Construct an offline catalog from caller-supplied synthetic [`Kernel`] lists per [`KernelUnit`].
    ///
    /// If the same [`KernelUnit`] appears multiple times in `units`, its kernels are concatenated
    /// in iteration order. Pre-resolved [`HotKernel`] lookup slots are populated immediately.
    pub fn from_mock_units(units: impl IntoIterator<Item = (KernelUnit, Vec<Kernel>)>) -> Self {
        let mut grouped: [Option<Vec<Kernel>>; KernelUnit::ALL.len()] =
            std::array::from_fn(|_| None);
        for (unit, kernels) in units {
            let slot = &mut grouped[unit.id() as usize];
            match slot {
                Some(existing) => existing.extend(kernels),
                None => *slot = Some(kernels),
            }
        }
        let catalog = Self::empty(None, None);
        for (uid, kernels) in grouped.into_iter().enumerate() {
            if let Some(kernels) = kernels {
                let _ = catalog.units[uid].set(UnitEntry {
                    _modules: Vec::new(),
                    kernels,
                });
            }
        }
        catalog.populate_hot_kernels(None);
        catalog
    }

    /// Construct an offline schema-enforced catalog directly from a parsed [`ZebinPack`]
    /// without invoking `libze_loader.so.1` or creating GPU modules.
    ///
    /// Every resulting [`Kernel`] carries its parsed `.ze_info` execution environment and
    /// [`crate::ZeArgSchema`] list so [`crate::RecordingComputeSink`] enforces full ABI parity.
    pub fn from_zebin_pack_offline(pack: &ZebinPack) -> L0Result<Self> {
        let catalog = Self::empty(None, None);
        for (unit, bundle) in pack.iter_bundles() {
            let entry = Self::build_unit_entry_offline(bundle)?;
            let _ = catalog.units[unit.id() as usize].set(entry);
        }
        catalog.populate_hot_kernels(None);
        Ok(catalog)
    }

    /// Construct an offline schema-enforced catalog containing a single [`ZebinBundle`] for `unit`.
    pub fn from_zebin_bundle_offline(unit: KernelUnit, bundle: &ZebinBundle) -> L0Result<Self> {
        let catalog = Self::empty(None, None);
        let entry = Self::build_unit_entry_offline(bundle)?;
        let _ = catalog.units[unit.id() as usize].set(entry);
        catalog.populate_hot_kernels(None);
        Ok(catalog)
    }

    /// Returns `true` if this catalog was constructed offline without a live [`L0Context`].
    #[inline]
    pub fn is_offline(&self) -> bool {
        self.ctx.is_none()
    }

    /// Load all units directly from a standalone `.zebin_pack` (`XZBP` v2) file or an ELF binary
    /// carrying an embedded `XZFB` trailer.
    pub fn load_from_pack<C: AsL0Context + ?Sized>(
        runtime: &C,
        pack_path: impl AsRef<Path>,
    ) -> L0Result<Self> {
        let ctx = runtime.as_l0_context();
        let expected_arch = ctx.device_info().expected_device_arch();
        Self::load_pack(ctx, pack_path.as_ref(), expected_arch, &KernelUnit::ALL)
    }

    /// Load `initial_units` eagerly from a resolved 3-tier [`KernelSource`].
    pub fn load_from_source<C: AsL0Context + ?Sized>(
        runtime: &C,
        source: &KernelSource,
        initial_units: &[KernelUnit],
    ) -> L0Result<Self> {
        let ctx = runtime.as_l0_context();
        let expected_arch = ctx.device_info().expected_device_arch();
        match source {
            KernelSource::EmbeddedSelf(exe) => {
                let pack = read_embedded_pack(exe, expected_arch)?.ok_or_else(|| {
                    L0Error::Zebin(format!(
                        "`{}` does not contain an XZFB trailer",
                        exe.display()
                    ))
                })?;
                Self::from_parsed_pack(ctx, pack, expected_arch, initial_units)
            }
            KernelSource::EnvOverride(path) | KernelSource::DevFallback(path) => {
                Self::load_units_from_dir(runtime, path, initial_units)
            }
        }
    }

    /// Load all units from `dir`, preferring an embedded `XZFB` trailer or arch-matching
    /// `.zebin_pack` over `.o` objects. Object directories may omit units outside
    /// [`KernelUnit::REQUIRED`].
    pub fn load_from_dir<C: AsL0Context + ?Sized>(
        runtime: &C,
        dir: impl AsRef<Path>,
    ) -> L0Result<Self> {
        Self::load_units_from_dir(runtime, dir, &KernelUnit::ALL)
    }

    /// Load `initial_units` eagerly from `dir`, leaving other units for lazy on-demand init.
    ///
    /// Transparently handles ELF binaries carrying an embedded `XZFB` trailer (such as
    /// `/proc/self/exe`), standalone `.zebin_pack` files, directories containing `.zebin_pack`,
    /// and directories of compiled `.o` units.
    pub fn load_units_from_dir<C: AsL0Context + ?Sized>(
        runtime: &C,
        dir: impl AsRef<Path>,
        initial_units: &[KernelUnit],
    ) -> L0Result<Self> {
        let dir = dir.as_ref();
        let ctx = runtime.as_l0_context();
        let expected_arch = ctx.device_info().expected_device_arch();
        if let Some(pack) = read_embedded_pack(dir, expected_arch)? {
            return Self::from_parsed_pack(ctx, pack, expected_arch, initial_units);
        }
        if let Some(pack_path) = resolve_pack_path_for_arch(dir, expected_arch) {
            return Self::load_pack(ctx, &pack_path, expected_arch, initial_units);
        }
        Self::from_object_files_dir(ctx, dir, initial_units)
    }

    fn load_pack(
        ctx: &L0Context,
        pack_path: &Path,
        expected_arch: Option<&str>,
        initial_units: &[KernelUnit],
    ) -> L0Result<Self> {
        let pack = match read_embedded_pack(pack_path, expected_arch)? {
            Some(embedded) => embedded,
            None => ZebinPack::from_file(pack_path)?,
        };
        Self::from_parsed_pack(ctx, pack, expected_arch, initial_units)
    }

    fn from_parsed_pack(
        ctx: &L0Context,
        pack: ZebinPack,
        expected_arch: Option<&str>,
        initial_units: &[KernelUnit],
    ) -> L0Result<Self> {
        if let Some(expected) = expected_arch {
            if pack.device_arch() != expected {
                return Err(L0Error::Zebin(format!(
                    "zebin_pack arch `{}` does not match detected GPU arch `{expected}`",
                    pack.device_arch()
                )));
            }
        }
        let eager_all = initial_units.len() == KernelUnit::ALL.len();
        let mut catalog = Self::empty(Some(ctx.clone()), None);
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
            catalog.source = Some(LazyCatalogSource::Pack(pack));
        }
        catalog.populate_hot_kernels(None);
        Ok(catalog)
    }

    fn empty(ctx: Option<L0Context>, source: Option<LazyCatalogSource>) -> Self {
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
        let source = (initial_units != KernelUnit::ALL)
            .then(|| LazyCatalogSource::ObjectDir(dir.to_path_buf()));
        let catalog = Self::empty(Some(ctx.clone()), source);
        for &unit in initial_units {
            let path = dir.join(unit.file_name());
            if KernelUnit::REQUIRED.contains(&unit) || path.try_exists()? {
                let bundle = ZebinBundle::from_object_file(&path)?;
                catalog.install_unit_from_bundle(unit, &bundle)?;
            }
        }
        catalog.populate_hot_kernels(None);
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

    fn build_unit_entry_offline(bundle: &ZebinBundle) -> L0Result<UnitEntry> {
        let mut kernels: Vec<Kernel> = Vec::new();
        let mut by_name: HashMap<String, usize> = HashMap::new();

        for blob in &bundle.blobs {
            for kinfo in &blob.ze_info.kernels {
                let is_esimd = kinfo.execution_env.simd_size == 1;
                match by_name.get(&kinfo.name).copied() {
                    None => {
                        let kernel = Kernel::from_ze_kernel_info(kinfo)?;
                        let idx = kernels.len();
                        kernels.push(kernel);
                        by_name.insert(kinfo.name.clone(), idx);
                    }
                    Some(idx) if kernels[idx].execution_env().simd_size != 1 && is_esimd => {
                        kernels[idx] = Kernel::from_ze_kernel_info(kinfo)?;
                    }
                    Some(_) => {}
                }
            }
        }

        Ok(UnitEntry {
            _modules: Vec::new(),
            kernels,
        })
    }

    fn install_unit_from_bundle(&self, unit: KernelUnit, bundle: &ZebinBundle) -> L0Result<()> {
        let uid = unit.id() as usize;
        if self.units[uid].get().is_some() {
            return Ok(());
        }
        let ctx = self.ctx.as_ref().ok_or_else(|| {
            L0Error::InvalidArgument(
                "cannot load live Level Zero module in an offline mock catalog".into(),
            )
        })?;
        let entry = Self::build_unit_entry(ctx, bundle)?;
        let _ = self.units[uid].set(entry);
        Ok(())
    }

    fn populate_hot_kernels(&self, only_unit: Option<KernelUnit>) {
        let unit_kernels: [&[Kernel]; KernelUnit::ALL.len()] = std::array::from_fn(|uid| {
            if only_unit.is_some_and(|u| u.id() as usize != uid) {
                return &[][..];
            }
            self.units[uid]
                .get()
                .map_or(&[][..], |entry| entry.kernels.as_slice())
        });
        for (idx, slot) in build_hot_kernel_table(&unit_kernels)
            .into_iter()
            .enumerate()
        {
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

    /// Reject missing or stale W3 gate/up and W4 down kernels before routing indirect slots.
    pub fn require_indirect_moe(&self) -> L0Result<()> {
        for (unit, family) in [
            (KernelUnit::MoeW3a16, "launch_moe_w3a16_gate_up_swiglu_"),
            (KernelUnit::MoeW4a16, "launch_moe_down_accum_"),
            (KernelUnit::MoeW4a16, "launch_moe_w4a16_down_grouped_"),
            (KernelUnit::MoeW4a16, "launch_moe_w4a16_down_mb_"),
        ] {
            let names = self
                .unit_entry(unit)?
                .kernels
                .iter()
                .filter(|k| k.execution_env().simd_size == 1)
                .map(Kernel::name);
            if !supports_indirect_slots(family, names) {
                return Err(L0Error::Zebin(format!(
                    "{unit:?} lacks indirect MoE slot support for {family}*. \
                     Rebuild the .o files or run scripts/build_zebin_pack.sh for a new pack"
                )));
            }
        }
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
        let ctx = self.ctx.as_ref().ok_or_else(|| {
            L0Error::InvalidArgument(
                "cannot lazily load live Level Zero module in an offline mock catalog".into(),
            )
        })?;
        match source {
            LazyCatalogSource::Pack(pack) => {
                let bundle = pack.bundle_for(unit).ok_or_else(|| {
                    L0Error::Zebin(format!("kernel unit {unit:?} missing from zebin_pack"))
                })?;
                let entry = Self::build_unit_entry(ctx, bundle)?;
                let _ = self.units[uid].set(entry);
            }
            LazyCatalogSource::ObjectDir(dir) => {
                let path = dir.join(unit.file_name());
                if !path.exists() {
                    return Err(L0Error::Zebin(format!("kernel unit {unit:?} not loaded")));
                }
                let bundle = ZebinBundle::from_object_file(&path)?;
                let entry = Self::build_unit_entry(ctx, &bundle)?;
                let _ = self.units[uid].set(entry);
            }
        }
        self.populate_hot_kernels(Some(unit));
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

    /// O(1) lookup for a pre-resolved [`HotKernel`], lazily loading `key.unit()` on first access.
    #[inline]
    pub fn hot_kernel(&self, key: HotKernel) -> L0Result<&Kernel> {
        if let Some(k) = self.hot_kernel_opt(key) {
            return Ok(k);
        }
        let unit = key.unit();
        let _ = self.unit_entry(unit)?;
        self.hot_kernel_opt(key)
            .ok_or_else(|| L0Error::Zebin(format!("hot kernel {key:?} not found in {unit:?}")))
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

    /// Find the first ESIMD (`simd_size == 1`) [`Kernel`] in `unit` whose mangled name contains
    /// all `substrings`.
    pub fn esimd_kernel(&self, unit: KernelUnit, substrings: &[&str]) -> L0Result<&Kernel> {
        self.find_kernel(unit, |k| {
            k.execution_env().simd_size == 1 && substrings.iter().all(|sub| k.name().contains(sub))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indirect_slots_require_every_matching_variant_to_be_current() {
        let family = "launch_moe_down_accum_";
        let current = "16moe_slots_v1_abi26launch_moe_down_accum_implILi2EE";
        let stale = "36launch_moe_down_accum_hc_inject_implILi2EE";
        let unrelated = "launch_moe_w4a16_down_reduce_stage2ERN";
        assert!(supports_indirect_slots(family, [current, unrelated]));
        assert!(!supports_indirect_slots(family, [current, stale]));
        assert!(!supports_indirect_slots(family, [stale]));
        assert!(!supports_indirect_slots(family, [unrelated]));
    }

    #[test]
    fn kernel_unit_all_covers_all_unique_ids_and_filenames() {
        use std::collections::HashSet;
        assert_eq!(KernelUnit::ALL.len(), 19);
        let mut names = HashSet::new();
        KernelUnit::ALL.iter().enumerate().for_each(|(idx, &unit)| {
            assert_eq!(unit.id() as usize, idx);
            assert_eq!(KernelUnit::from_id(unit.id()), Some(unit));
            assert!(names.insert(unit.file_name()));
        });
        assert_eq!(KernelUnit::from_id(KernelUnit::ALL.len() as u32), None);
    }
}
