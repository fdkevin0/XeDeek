//! Core [`KernelCatalog`] storage, `.zebin_pack` / `.o` loading, and dispatch sink traits.

pub(crate) mod hot_kernels;
pub(crate) mod mock;
pub(crate) mod spirv_cache;

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use self::mock::loop_ops_mock_kernels;
use self::spirv_cache::{
    derived_cache_arch, derived_cache_path_in_dir, load_derived_cache, persist_derived_cache,
    resolve_derived_cache_path,
};
use crate::arch_spec::{GpuArchSpec, DEFAULT_XE_CORES};
use crate::cmdlist::{ImmediateList, L0Runtime, QueueKind};
use crate::context::L0Context;
use crate::discovery::KernelSource;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::fat_binary::read_embedded_kernel_pack;
use crate::hot_kernels::{
    build_hot_kernel_table, synthesize_hot_mock_units, HotKernel, HOT_KERNEL_COUNT,
};
use crate::memory::{ArenaAlloc, DeviceArena, DeviceBuffer, PinnedHostBuffer};
use crate::module::{GroupCount, GroupSize, Kernel, LaunchArgs, Module};
use crate::unit::{KernelUnit, SPIRV_PACK_FILENAME};
use crate::zebin::{SpirvBundle, ZebinBundle};
use crate::zebin_pack::{resolve_pack_path_for_arch, KernelPack, SpirvPack, ZebinPack};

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

    /// Reserves a mutable-argument command ID for the immediately following kernel launch when
    /// recording into a mutable [`crate::CommandListGraph`] (`Ok(None)` on non-mutable sinks).
    #[inline]
    fn reserve_mutable_arg_cmd_id(&mut self) -> L0Result<Option<u64>> {
        Ok(None)
    }

    /// Mark an execution/memory barrier boundary on this compute sink.
    ///
    /// Hardware sinks ([`ImmediateList`], [`crate::CommandListGraph`]) are strictly `IN_ORDER`,
    /// so an intra-queue barrier is a zero-overhead no-op; [`crate::RecordingComputeSink`]
    /// advances its barrier epoch to clear prior-epoch RAW/WAW/WAR hazard tracking.
    #[inline]
    fn append_barrier(&mut self) -> L0Result<()> {
        Ok(())
    }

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

/// Provenance describing how [`KernelCatalog`] resolved and loaded its GPU kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelLoadOrigin {
    /// Loaded from an explicit `XEDEEK_KERNELS_DIR` override.
    EnvOverride,
    /// Loaded from an embedded `XZFB` AOT `.zebin` slice matching the detected GPU.
    EmbeddedAot,
    /// Loaded from a SPIR-V IL slice or pack via Level Zero JIT compilation.
    EmbeddedSpirvJit,
    /// Loaded from the derived native `.zebin_pack` disk cache populated from SPIR-V IL.
    EmbeddedSpirvCache,
    /// Loaded from the local `./kernels/` development fallback path.
    DevFallback,
}

impl KernelLoadOrigin {
    /// Stable kebab-case label for diagnostics (`xedeek doctor`, startup logs).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EnvOverride => "env-override",
            Self::EmbeddedAot => "embedded-aot",
            Self::EmbeddedSpirvJit => "embedded-spirv-jit",
            Self::EmbeddedSpirvCache => "embedded-spirv-cache",
            Self::DevFallback => "dev-fallback",
        }
    }
}

pub(crate) struct UnitEntry {
    pub(crate) _modules: Vec<Module>,
    pub(crate) kernels: Vec<Kernel>,
}

struct SpirvFallbackState {
    pack: SpirvPack,
    cache_path: Option<PathBuf>,
    cache_arch: String,
    cached_units: Mutex<BTreeMap<KernelUnit, ZebinBundle>>,
}

enum LazyCatalogSource {
    Pack(ZebinPack),
    SpirvFallback(SpirvFallbackState),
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
/// selective per-family loading ([`Self::load_units_from_dir`]) with lazy on-demand init,
/// automatic `spir64` SPIR-V JIT fallback with derived native disk caching, and offline
/// CPU-only construction ([`Self::mock_all`], [`Self::from_mock_units`],
/// [`Self::from_zebin_pack_offline`]) for testing without `libze_loader.so.1`.
pub struct KernelCatalog {
    ctx: Option<L0Context>,
    arch_xe_cores: u32,
    source: Option<LazyCatalogSource>,
    base_origin: Option<KernelLoadOrigin>,
    spirv_jit_units: AtomicUsize,
    spirv_cache_hit_units: AtomicUsize,
    pub(crate) units: [OnceLock<UnitEntry>; KernelUnit::ALL.len()],
    unit_locks: [Mutex<()>; KernelUnit::ALL.len()],
    hot_kernels: Box<[AtomicU32]>,
    lowbit_lut_buf: OnceLock<DeviceBuffer>,
    lowbit_lut_lock: Mutex<()>,
}

impl fmt::Debug for KernelCatalog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let loaded_units = self.units.iter().filter(|u| u.get().is_some()).count();
        f.debug_struct("KernelCatalog")
            .field("offline", &self.is_offline())
            .field("origin", &self.load_origin())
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
        let catalog = Self::empty(None, None, None);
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
        let mut catalog = Self::empty(None, None, None);
        if let Some(spec) = GpuArchSpec::from_target_name(pack.device_arch()) {
            catalog.arch_xe_cores = spec.xe_cores;
        }
        for (unit, bundle) in pack.iter_bundles() {
            let entry = Self::build_unit_entry_offline(bundle)?;
            let _ = catalog.units[unit.id() as usize].set(entry);
        }
        catalog.populate_hot_kernels(None);
        Ok(catalog)
    }

    /// Returns the target GPU's Xe-core count used for occupancy-aware Split-K dispatch thresholds.
    #[inline]
    #[must_use]
    pub const fn xe_cores(&self) -> u32 {
        self.arch_xe_cores
    }

    /// Returns `true` if this catalog was constructed offline without a live [`L0Context`].
    #[inline]
    pub fn is_offline(&self) -> bool {
        self.ctx.is_none()
    }

    /// Provenance describing how this catalog resolved and loaded its GPU kernels.
    ///
    /// Returns `None` for offline mock/synthetic catalogs. When backed by a SPIR-V IL pack,
    /// reports [`KernelLoadOrigin::EmbeddedSpirvJit`] if any unit required Level Zero JIT
    /// compilation, or [`KernelLoadOrigin::EmbeddedSpirvCache`] when every loaded unit hit the
    /// derived native disk cache.
    #[inline]
    pub fn load_origin(&self) -> Option<KernelLoadOrigin> {
        let is_spirv = matches!(self.source, Some(LazyCatalogSource::SpirvFallback(_)))
            || matches!(
                self.base_origin,
                Some(KernelLoadOrigin::EmbeddedSpirvJit | KernelLoadOrigin::EmbeddedSpirvCache)
            );
        if is_spirv {
            if self.spirv_jit_units.load(Ordering::Acquire) > 0 {
                return Some(KernelLoadOrigin::EmbeddedSpirvJit);
            }
            if self.spirv_cache_hit_units.load(Ordering::Acquire) > 0 {
                return Some(KernelLoadOrigin::EmbeddedSpirvCache);
            }
        }
        self.base_origin
    }

    /// Number of compilation units JIT-compiled via `ZE_MODULE_FORMAT_IL_SPIRV` in this catalog.
    #[inline]
    pub fn spirv_jit_unit_count(&self) -> usize {
        self.spirv_jit_units.load(Ordering::Acquire)
    }

    /// Number of compilation units loaded from the derived native `.zebin_pack` disk cache.
    #[inline]
    pub fn spirv_cache_hit_unit_count(&self) -> usize {
        self.spirv_cache_hit_units.load(Ordering::Acquire)
    }

    /// Load all units directly from a standalone `.zebin_pack` (`XZBP` v2, AOT or `spir64` SPIR-V)
    /// file or an ELF binary carrying an embedded `XZFB` trailer.
    pub fn load_from_pack<C: AsL0Context + ?Sized>(
        runtime: &C,
        pack_path: impl AsRef<Path>,
    ) -> L0Result<Self> {
        let ctx = runtime.as_l0_context();
        let expected_arch = ctx.device_info().expected_device_arch();
        Self::load_pack(
            ctx,
            pack_path.as_ref(),
            expected_arch,
            &KernelUnit::ALL,
            KernelLoadOrigin::DevFallback,
            None,
        )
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
                let pack = read_embedded_kernel_pack(exe, expected_arch)?.ok_or_else(|| {
                    L0Error::Zebin(format!(
                        "`{}` does not contain an XZFB trailer",
                        exe.display()
                    ))
                })?;
                Self::from_kernel_pack(
                    ctx,
                    pack,
                    expected_arch,
                    initial_units,
                    KernelLoadOrigin::EmbeddedAot,
                    None,
                )
            }
            KernelSource::EnvOverride(path) => Self::load_units_from_dir_inner(
                ctx,
                path,
                initial_units,
                KernelLoadOrigin::EnvOverride,
                None,
            ),
            KernelSource::DevFallback(path) => Self::load_units_from_dir_inner(
                ctx,
                path,
                initial_units,
                KernelLoadOrigin::DevFallback,
                None,
            ),
        }
    }

    /// Load all units from `dir`, preferring an embedded `XZFB` trailer or arch-matching
    /// `.zebin_pack` over `.o` objects. Object directories may omit units outside
    /// `KernelUnit::REQUIRED`.
    pub fn load_from_dir<C: AsL0Context + ?Sized>(
        runtime: &C,
        dir: impl AsRef<Path>,
    ) -> L0Result<Self> {
        Self::load_units_from_dir(runtime, dir, &KernelUnit::ALL)
    }

    /// Load `initial_units` eagerly from `dir`, leaving other units for lazy on-demand init.
    ///
    /// Transparently handles ELF binaries carrying an embedded `XZFB` trailer (such as
    /// `/proc/self/exe`), standalone AOT or `spir64` `.zebin_pack` files, directories containing
    /// `.zebin_pack`, and directories of compiled `.o` units.
    pub fn load_units_from_dir<C: AsL0Context + ?Sized>(
        runtime: &C,
        dir: impl AsRef<Path>,
        initial_units: &[KernelUnit],
    ) -> L0Result<Self> {
        Self::load_units_from_dir_inner(
            runtime.as_l0_context(),
            dir.as_ref(),
            initial_units,
            KernelLoadOrigin::DevFallback,
            None,
        )
    }

    /// Like [`Self::load_units_from_dir`], but overrides the derived SPIR-V disk cache directory
    /// instead of reading `$XDG_CACHE_HOME` / `$HOME` (useful for isolated tests and tooling).
    pub fn load_units_from_dir_with_cache_dir<C: AsL0Context + ?Sized>(
        runtime: &C,
        dir: impl AsRef<Path>,
        initial_units: &[KernelUnit],
        cache_dir: &Path,
    ) -> L0Result<Self> {
        Self::load_units_from_dir_inner(
            runtime.as_l0_context(),
            dir.as_ref(),
            initial_units,
            KernelLoadOrigin::DevFallback,
            Some(cache_dir),
        )
    }

    fn load_units_from_dir_inner(
        ctx: &L0Context,
        dir: &Path,
        initial_units: &[KernelUnit],
        default_origin: KernelLoadOrigin,
        cache_dir_override: Option<&Path>,
    ) -> L0Result<Self> {
        let expected_arch = ctx.device_info().expected_device_arch();
        if let Some(pack) = read_embedded_kernel_pack(dir, expected_arch)? {
            let aot_origin = if default_origin == KernelLoadOrigin::EnvOverride {
                KernelLoadOrigin::EnvOverride
            } else {
                KernelLoadOrigin::EmbeddedAot
            };
            return Self::from_kernel_pack(
                ctx,
                pack,
                expected_arch,
                initial_units,
                aot_origin,
                cache_dir_override,
            );
        }
        if expected_arch.is_none() && dir.is_dir() {
            let spirv_candidate = dir.join(SPIRV_PACK_FILENAME);
            if spirv_candidate.is_file() {
                return Self::load_pack(
                    ctx,
                    &spirv_candidate,
                    expected_arch,
                    initial_units,
                    default_origin,
                    cache_dir_override,
                );
            }
        }
        if let Some(pack_path) = resolve_pack_path_for_arch(dir, expected_arch) {
            return Self::load_pack(
                ctx,
                &pack_path,
                expected_arch,
                initial_units,
                default_origin,
                cache_dir_override,
            );
        }
        Self::from_object_files_dir(ctx, dir, initial_units, default_origin)
    }

    fn load_pack(
        ctx: &L0Context,
        pack_path: &Path,
        expected_arch: Option<&str>,
        initial_units: &[KernelUnit],
        default_origin: KernelLoadOrigin,
        cache_dir_override: Option<&Path>,
    ) -> L0Result<Self> {
        let (pack, aot_origin) = match read_embedded_kernel_pack(pack_path, expected_arch)? {
            Some(embedded) => (
                embedded,
                if default_origin == KernelLoadOrigin::EnvOverride {
                    KernelLoadOrigin::EnvOverride
                } else {
                    KernelLoadOrigin::EmbeddedAot
                },
            ),
            None => (KernelPack::from_file(pack_path)?, default_origin),
        };
        Self::from_kernel_pack(
            ctx,
            pack,
            expected_arch,
            initial_units,
            aot_origin,
            cache_dir_override,
        )
    }

    fn from_kernel_pack(
        ctx: &L0Context,
        pack: KernelPack,
        expected_arch: Option<&str>,
        initial_units: &[KernelUnit],
        aot_origin: KernelLoadOrigin,
        cache_dir_override: Option<&Path>,
    ) -> L0Result<Self> {
        match pack {
            KernelPack::Aot(aot) => {
                Self::from_parsed_pack(ctx, aot, expected_arch, initial_units, aot_origin)
            }
            KernelPack::Spirv(spirv) => {
                Self::from_spirv_pack(ctx, spirv, initial_units, cache_dir_override)
            }
        }
    }

    fn from_parsed_pack(
        ctx: &L0Context,
        pack: ZebinPack,
        expected_arch: Option<&str>,
        initial_units: &[KernelUnit],
        origin: KernelLoadOrigin,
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
        let mut catalog = Self::empty(Some(ctx.clone()), None, Some(origin));
        if eager_all {
            if ctx.xe().is_some() {
                // Bulk-load every `.zebin` ELF across all units into ONE resident instruction BO
                // (parallel ELF parse + single `VM_BIND`, < 20 ms cold load).
                let unit_bundles: Vec<(KernelUnit, &ZebinBundle)> = pack.iter_bundles().collect();
                let all_blobs: Vec<&crate::zebin::ZebinBlob> = unit_bundles
                    .iter()
                    .flat_map(|(_, b)| b.blobs.iter())
                    .collect();
                let mut modules = Module::from_zebin_blobs(ctx, &all_blobs)?.into_iter();
                for (unit, bundle) in unit_bundles {
                    let unit_mods: Vec<Module> =
                        modules.by_ref().take(bundle.blobs.len()).collect();
                    let entry = Self::build_unit_entry_from_modules(unit_mods)?;
                    let _ = catalog.units[unit.id() as usize].set(entry);
                }
            } else {
                for (unit, bundle) in pack.iter_bundles() {
                    catalog.install_unit_from_bundle(unit, bundle)?;
                }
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

    fn from_spirv_pack(
        ctx: &L0Context,
        pack: SpirvPack,
        initial_units: &[KernelUnit],
        cache_dir_override: Option<&Path>,
    ) -> L0Result<Self> {
        if ctx.xe().is_some() {
            return Err(L0Error::InvalidArgument(
                "SPIR-V kernel packs require the Level Zero backend; xe_direct loads only AOT .zebin \
                 (set XEDEEK_GPU_BACKEND=level_zero)"
                    .into(),
            ));
        }
        let info = ctx.device_info();
        let cache_arch = derived_cache_arch(info);
        let cache_path = match cache_dir_override {
            Some(dir) => Some(derived_cache_path_in_dir(dir, info)),
            None => resolve_derived_cache_path(info),
        };
        let mut cached_units = cache_path
            .as_deref()
            .map_or_else(BTreeMap::new, |p| load_derived_cache(p, &cache_arch));

        let eager_all = initial_units.len() == KernelUnit::ALL.len();
        let mut catalog = Self::empty(
            Some(ctx.clone()),
            None,
            Some(KernelLoadOrigin::EmbeddedSpirvCache),
        );
        let mut dirty = false;
        let units_to_load: Vec<KernelUnit> = if eager_all {
            pack.iter_bundles().map(|(u, _)| u).collect()
        } else {
            initial_units.to_vec()
        };
        for unit in units_to_load {
            let Some(spirv_bundle) = pack.bundle_for(unit) else {
                continue;
            };
            let uid = unit.id() as usize;
            if catalog.units[uid].get().is_some() {
                continue;
            }
            let (entry, was_jit) =
                Self::load_or_jit_spirv_unit(ctx, unit, spirv_bundle, &mut cached_units)?;
            let _ = catalog.units[uid].set(entry);
            if was_jit {
                catalog.spirv_jit_units.fetch_add(1, Ordering::AcqRel);
                dirty = true;
            } else {
                catalog.spirv_cache_hit_units.fetch_add(1, Ordering::AcqRel);
            }
        }
        if dirty {
            if let Some(ref path) = cache_path {
                persist_derived_cache(path, &cache_arch, &cached_units);
            }
        }
        if !eager_all {
            catalog.source = Some(LazyCatalogSource::SpirvFallback(SpirvFallbackState {
                pack,
                cache_path,
                cache_arch,
                cached_units: Mutex::new(cached_units),
            }));
        }
        catalog.populate_hot_kernels(None);
        Ok(catalog)
    }

    fn load_or_jit_spirv_unit(
        ctx: &L0Context,
        unit: KernelUnit,
        spirv_bundle: &SpirvBundle,
        cached_units: &mut BTreeMap<KernelUnit, ZebinBundle>,
    ) -> L0Result<(UnitEntry, bool)> {
        if let Some(cached_bundle) = cached_units.get(&unit) {
            if let Ok(entry) = Self::build_unit_entry_from_cached_bundle(ctx, cached_bundle) {
                return Ok((entry, false));
            }
        }
        let (entry, native_bundle) = Self::build_unit_entry_from_spirv(ctx, spirv_bundle)?;
        cached_units.insert(unit, native_bundle);
        Ok((entry, true))
    }

    fn empty(
        ctx: Option<L0Context>,
        source: Option<LazyCatalogSource>,
        base_origin: Option<KernelLoadOrigin>,
    ) -> Self {
        let hot_kernels = (0..HOT_KERNEL_COUNT)
            .map(|_| AtomicU32::new(HOT_UNSET))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let arch_xe_cores = ctx
            .as_ref()
            .map_or(DEFAULT_XE_CORES, |c| c.device_info().xe_cores());
        Self {
            ctx,
            arch_xe_cores,
            source,
            base_origin,
            spirv_jit_units: AtomicUsize::new(0),
            spirv_cache_hit_units: AtomicUsize::new(0),
            units: std::array::from_fn(|_| OnceLock::new()),
            unit_locks: std::array::from_fn(|_| Mutex::new(())),
            hot_kernels,
            lowbit_lut_buf: OnceLock::new(),
            lowbit_lut_lock: Mutex::new(()),
        }
    }

    fn from_object_files_dir(
        ctx: &L0Context,
        dir: &Path,
        initial_units: &[KernelUnit],
        origin: KernelLoadOrigin,
    ) -> L0Result<Self> {
        let source = (initial_units != KernelUnit::ALL)
            .then(|| LazyCatalogSource::ObjectDir(dir.to_path_buf()));
        let catalog = Self::empty(Some(ctx.clone()), source, Some(origin));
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

    fn build_unit_entry_from_modules(modules: Vec<Module>) -> L0Result<UnitEntry> {
        let mut kernels: Vec<Kernel> = Vec::new();
        let mut by_name: HashMap<String, usize> = HashMap::new();

        for module in &modules {
            for kinfo in &module.ze_info().kernels {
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
        }

        Ok(UnitEntry {
            _modules: modules,
            kernels,
        })
    }

    fn build_unit_entry(ctx: &L0Context, bundle: &ZebinBundle) -> L0Result<UnitEntry> {
        let blobs: Vec<&crate::zebin::ZebinBlob> = bundle.blobs.iter().collect();
        let modules = Module::from_zebin_blobs(ctx, &blobs)?;
        Self::build_unit_entry_from_modules(modules)
    }

    fn build_unit_entry_from_cached_bundle(
        ctx: &L0Context,
        bundle: &ZebinBundle,
    ) -> L0Result<UnitEntry> {
        let mut modules = Vec::with_capacity(bundle.blobs.len());
        for blob in &bundle.blobs {
            modules.push(Module::from_native_zebin(ctx, &blob.bytes)?);
        }
        Self::build_unit_entry_from_modules(modules)
    }

    fn build_unit_entry_from_spirv(
        ctx: &L0Context,
        bundle: &SpirvBundle,
    ) -> L0Result<(UnitEntry, ZebinBundle)> {
        let mut modules = Vec::with_capacity(bundle.blobs.len());
        let mut native_blobs = Vec::with_capacity(bundle.blobs.len());
        for blob in &bundle.blobs {
            let (module, native_blob) = Module::from_spirv(ctx, &blob.bytes, blob.is_esimd)?;
            modules.push(module);
            native_blobs.push(native_blob);
        }
        let entry = Self::build_unit_entry_from_modules(modules)?;
        Ok((
            entry,
            ZebinBundle {
                blobs: native_blobs,
            },
        ))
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
            LazyCatalogSource::SpirvFallback(state) => {
                let spirv_bundle = state.pack.bundle_for(unit).ok_or_else(|| {
                    L0Error::Zebin(format!("kernel unit {unit:?} missing from spir64 pack"))
                })?;
                let cached = state
                    .cached_units
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get(&unit)
                    .cloned();
                let cached_entry = cached
                    .as_ref()
                    .and_then(|b| Self::build_unit_entry_from_cached_bundle(ctx, b).ok());
                if let Some(entry) = cached_entry {
                    let _ = self.units[uid].set(entry);
                    self.spirv_cache_hit_units.fetch_add(1, Ordering::AcqRel);
                } else {
                    let (entry, native_bundle) =
                        Self::build_unit_entry_from_spirv(ctx, spirv_bundle)?;
                    {
                        let mut guard = state
                            .cached_units
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard.insert(unit, native_bundle);
                        if let Some(ref path) = state.cache_path {
                            persist_derived_cache(path, &state.cache_arch, &guard);
                        }
                    }
                    let _ = self.units[uid].set(entry);
                    self.spirv_jit_units.fetch_add(1, Ordering::AcqRel);
                }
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
            Some(LazyCatalogSource::SpirvFallback(state)) => state.pack.bundle_for(unit).is_some(),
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

    /// Returns the device address of the static read-only low-bit codebook LUT buffer at
    /// `byte_offset`, lazily allocating and uploading the 17.5 KiB blob once per catalog.
    ///
    /// On offline mock catalogs (no [`L0Context`]), returns a deterministic synthetic address.
    pub fn lowbit_lut_addr(&self, byte_offset: usize) -> L0Result<u64> {
        use xedeek_core::quant::lowbit_luts::{build_lowbit_lut_blob, LOWBIT_LUT_TOTAL_BYTES};
        if byte_offset >= LOWBIT_LUT_TOTAL_BYTES {
            return Err(L0Error::InvalidArgument(format!(
                "lowbit_lut_addr offset {byte_offset} >= {LOWBIT_LUT_TOTAL_BYTES}"
            )));
        }
        let Some(ctx) = self.ctx.as_ref() else {
            return Ok(0x7FFF_0000_0000u64 + byte_offset as u64);
        };
        if let Some(buf) = self.lowbit_lut_buf.get() {
            return Ok(buf.device_addr() + byte_offset as u64);
        }
        let _guard = self
            .lowbit_lut_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(buf) = self.lowbit_lut_buf.get() {
            return Ok(buf.device_addr() + byte_offset as u64);
        }
        let blob = build_lowbit_lut_blob();
        let mut dev_buf = DeviceBuffer::alloc_aligned(ctx, blob.len())?;
        let mut stage = PinnedHostBuffer::alloc_aligned(ctx, blob.len())?;
        stage.write_bytes(&blob)?;
        let mut list = ImmediateList::new(ctx, QueueKind::Compute)?;
        list.copy_h2d(&mut dev_buf, &stage, blob.len(), None, &[])?;
        list.synchronize()?;
        let base = dev_buf.device_addr();
        let _ = self.lowbit_lut_buf.set(dev_buf);
        Ok(base + byte_offset as u64)
    }

    /// Find the first ESIMD (`simd_size == 1`) [`Kernel`] in `unit` whose mangled name contains
    /// all `substrings`.
    pub(crate) fn esimd_kernel(&self, unit: KernelUnit, substrings: &[&str]) -> L0Result<&Kernel> {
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
        assert_eq!(KernelUnit::ALL.len(), 23);
        let mut names = HashSet::new();
        KernelUnit::ALL.iter().enumerate().for_each(|(idx, &unit)| {
            assert_eq!(unit.id() as usize, idx);
            assert_eq!(KernelUnit::from_id(unit.id()), Some(unit));
            assert!(names.insert(unit.file_name()));
        });
        assert_eq!(KernelUnit::from_id(KernelUnit::ALL.len() as u32), None);
    }
}
