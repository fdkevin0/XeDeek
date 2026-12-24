//! Declarative two-pass [`DeviceArena`] workspace layout planner and macro.
//!
//! Eliminates fragile positional `alloc_arena_vec` / `alloc_arena_slices` array destructuring
//! by binding every buffer's Pass-1 byte size (`Spec`), Pass-1 reservation handle (`Plan`), and
//! Pass-2 materialized [`DevSlice`] (`Self`) to the same compile-time struct field name.
//!
//! # Architecture
//!
//! 1. **Pass 1 (offline, zero driver calls)**: [`ArenaPlanner`] reserves every field declared in
//!    a [`define_arena_workspace!`] layout in deterministic declaration order (`0`-byte fields
//!    produce null [`SliceSlot`]s without consuming slab bytes).
//! 2. **Materialization**: [`ArenaPlanner::materialize`] allocates the backing Level Zero slabs
//!    once via [`DeviceArena::materialize`].
//! 3. **Pass 2 (resolution)**: [`MaterializedArena::resolve_layout`] resolves each named
//!    [`SliceSlot`] directly into the corresponding named [`DevSlice`] field.

use xedeek_l0::{ArenaAlloc, DeviceArena, L0Context, L0Error, DEFAULT_ARENA_ALIGNMENT};

use crate::arena_upload::opt_slice;
use crate::causal_target::{DevSlice, ZERO_ALLOC};
use crate::EngineError;

/// Opaque Pass-1 reservation handle for one slice inside an [`ArenaPlanner`].
///
/// A `0`-byte reservation produces a null slot ([`Self::is_null`]), which resolves to
/// [`DevSlice::null()`] in Pass 2 without consuming bytes in the underlying [`DeviceArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SliceSlot {
    alloc: ArenaAlloc,
}

impl SliceSlot {
    /// Returns the empty `0`-byte placeholder slot.
    #[inline]
    pub(crate) const fn null() -> Self {
        Self { alloc: ZERO_ALLOC }
    }

    /// Returns `true` when this slot represents a `0`-byte skipped reservation.
    #[inline]
    #[cfg(test)]
    pub(crate) const fn is_null(self) -> bool {
        self.alloc.size == 0 && self.alloc.offset == 0 && self.alloc.slab_idx == 0
    }

    /// Returns the underlying [`ArenaAlloc`] handle recorded during Pass 1.
    #[inline]
    #[cfg(test)]
    pub(crate) const fn alloc(self) -> ArenaAlloc {
        self.alloc
    }

    /// Returns the reserved byte size (`0` for null slots).
    #[inline]
    #[cfg(test)]
    pub(crate) const fn size(self) -> usize {
        self.alloc.size
    }

    /// Returns the byte offset within the backing slab (`0` for null slots).
    #[inline]
    #[cfg(test)]
    pub(crate) const fn offset(self) -> usize {
        self.alloc.offset
    }

    /// Returns the backing slab index (`0` for null slots).
    #[inline]
    #[cfg(test)]
    pub(crate) const fn slab_idx(self) -> usize {
        self.alloc.slab_idx
    }
}

/// Pass-2 resolver mapping Pass-1 [`SliceSlot`] handles into materialized [`DevSlice`]s.
///
/// Implemented for [`DeviceArena`] and [`MaterializedArena`] in production, and for synthetic
/// offline resolvers in unit tests so full Pass-1 -> Pass-2 layouts can be verified without a GPU.
pub(crate) trait SliceResolver {
    /// Resolves `slot` into a materialized [`DevSlice`] (`DevSlice::null()` for `0`-byte slots).
    fn resolve_slot(&self, slot: SliceSlot) -> Result<DevSlice, EngineError>;
}

impl SliceResolver for DeviceArena {
    #[inline]
    fn resolve_slot(&self, slot: SliceSlot) -> Result<DevSlice, EngineError> {
        opt_slice(self, slot.alloc)
    }
}

/// Pass-1 declarative [`DeviceArena`] planner.
///
/// Reserves fixed named layouts and dynamic per-layer slice groups offline (with zero Level Zero
/// driver calls), then allocates all backing slabs in a single [`Self::materialize`] call.
pub(crate) struct ArenaPlanner {
    arena: DeviceArena,
}

impl ArenaPlanner {
    /// Wraps an unmaterialized [`DeviceArena`].
    #[inline]
    pub(crate) const fn new(arena: DeviceArena) -> Self {
        Self { arena }
    }

    /// Creates a planner backed by [`DeviceArena::new()`] (`2 GiB` default slab ceiling).
    #[inline]
    pub(crate) fn default_arena() -> Self {
        Self::new(DeviceArena::new())
    }

    /// Creates a planner backed by [`DeviceArena::for_device`].
    #[inline]
    pub(crate) fn for_device(ctx: &L0Context) -> Self {
        Self::new(DeviceArena::for_device(ctx))
    }

    /// Reserves `bytes` with the arena's default `256 B` alignment (`0` yields [`SliceSlot::null`]).
    #[inline]
    pub(crate) fn reserve(&mut self, bytes: usize) -> Result<SliceSlot, EngineError> {
        self.reserve_aligned(bytes, DEFAULT_ARENA_ALIGNMENT)
    }

    /// Reserves `bytes` with `max(align, 256)` alignment (`align` must be a non-zero power of two).
    ///
    /// A `0`-byte reservation still validates `align` and yields [`SliceSlot::null`] without
    /// consuming slab bytes.
    #[inline]
    pub(crate) fn reserve_aligned(
        &mut self,
        bytes: usize,
        align: usize,
    ) -> Result<SliceSlot, EngineError> {
        if !align.is_power_of_two() {
            return Err(EngineError::L0(L0Error::InvalidArgument(format!(
                "alignment ({align}) must be a power of two"
            ))));
        }
        if bytes == 0 {
            return Ok(SliceSlot::null());
        }
        Ok(SliceSlot {
            alloc: self.arena.reserve_aligned(bytes, align)?,
        })
    }

    /// Reserves all fields of declarative layout `L` in deterministic declaration order.
    #[inline]
    pub(crate) fn reserve_layout<L: ArenaLayout>(
        &mut self,
        spec: L::Spec,
    ) -> Result<L::Plan, EngineError> {
        L::plan(self, spec)
    }

    /// Borrows the underlying [`DeviceArena`] (e.g. to inspect reserved slab sizes offline).
    #[inline]
    #[cfg(test)]
    pub(crate) const fn arena(&self) -> &DeviceArena {
        &self.arena
    }

    /// Total bytes reserved across all slabs in Pass 1.
    #[inline]
    #[cfg(test)]
    pub(crate) fn total_reserved_bytes(&self) -> usize {
        self.arena.total_reserved_bytes()
    }

    /// Number of slabs reserved in Pass 1.
    #[inline]
    #[cfg(test)]
    pub(crate) fn slab_count(&self) -> usize {
        self.arena.slab_count()
    }

    /// Pass 2: materializes all reserved slabs in GPU VRAM and returns a [`MaterializedArena`].
    #[inline]
    pub(crate) fn materialize(mut self, ctx: &L0Context) -> Result<MaterializedArena, EngineError> {
        self.arena.materialize(ctx)?;
        Ok(MaterializedArena { arena: self.arena })
    }
}

/// Pass-2 materialized [`DeviceArena`] ready to resolve Pass-1 plans into named [`DevSlice`]s.
pub(crate) struct MaterializedArena {
    arena: DeviceArena,
}

impl MaterializedArena {
    /// Resolves a Pass-1 plan `L::Plan` into its named [`DevSlice`] layout `L`.
    #[inline]
    pub(crate) fn resolve_layout<L: ArenaLayout>(&self, plan: L::Plan) -> Result<L, EngineError> {
        L::resolve(plan, self)
    }

    /// Resolves a `Vec` of Pass-1 plans (e.g. per-layer KV or recurrent states) into `Vec<L>`.
    pub(crate) fn resolve_vec<L: ArenaLayout>(
        &self,
        plans: Vec<L::Plan>,
    ) -> Result<Vec<L>, EngineError> {
        plans.into_iter().map(|p| L::resolve(p, self)).collect()
    }

    /// Consumes the wrapper and returns the owning materialized [`DeviceArena`].
    #[inline]
    pub(crate) fn into_arena(self) -> DeviceArena {
        self.arena
    }
}

impl SliceResolver for MaterializedArena {
    #[inline]
    fn resolve_slot(&self, slot: SliceSlot) -> Result<DevSlice, EngineError> {
        self.arena.resolve_slot(slot)
    }
}

/// Declarative two-pass arena layout binding named byte sizes (`Spec`), Pass-1 reservation
/// tokens (`Plan`), and Pass-2 materialized [`DevSlice`] fields (`Self`).
pub(crate) trait ArenaLayout: Sized {
    /// Named byte-size specification consumed in Pass 1 (intentionally omits `Default` so
    /// every field must be explicitly sized at compile time).
    type Spec;
    /// Named Pass-1 [`SliceSlot`] reservation plan.
    type Plan: Copy;

    /// Pass 1: reserves every field in `planner` in deterministic declaration order.
    fn plan(planner: &mut ArenaPlanner, spec: Self::Spec) -> Result<Self::Plan, EngineError>;

    /// Pass 2: resolves every [`SliceSlot`] in `plan` into its matching [`DevSlice`] field.
    fn resolve(plan: Self::Plan, resolver: &impl SliceResolver) -> Result<Self, EngineError>;

    /// Convenience one-shot helper for standalone single-layout arenas: plans `spec`,
    /// materializes `arena` on `ctx`, and returns `(arena, Self)`.
    fn allocate(
        ctx: &L0Context,
        arena: DeviceArena,
        spec: Self::Spec,
    ) -> Result<(DeviceArena, Self), EngineError> {
        let mut planner = ArenaPlanner::new(arena);
        let plan = Self::plan(&mut planner, spec)?;
        let materialized = planner.materialize(ctx)?;
        let slices = materialized.resolve_layout::<Self>(plan)?;
        Ok((materialized.into_arena(), slices))
    }
}

/// Offline test-only introspection for verifying field sizing, alignment, and non-overlap.
#[cfg(test)]
pub(crate) trait InspectPlan {
    /// Returns every `(field_name, SliceSlot)` pair in exact declaration / reservation order.
    fn named_slots(&self) -> Vec<(&'static str, SliceSlot)>;
}

/// Declares a type-safe two-pass [`DeviceArena`] workspace/state layout.
///
/// Generates three named structs sharing the exact same field list:
/// - `$slices`: Pass-2 materialized struct where every field is a [`DevSlice`].
/// - `$spec`: Pass-1 byte-size struct where every field is a `usize` (no `Default` impl, so
///   omitting any field is a compile error).
/// - `$plan`: Pass-1 reservation struct where every field is a [`SliceSlot`].
///
/// Fields are reserved in exact declaration order using `256 B` default alignment, or an explicit
/// power-of-two alignment via `field @ align(N)`. Zero-byte entries produce null [`SliceSlot`]s
/// that resolve to [`DevSlice::null()`].
macro_rules! define_arena_workspace {
    (@reserve $planner:ident, $bytes:expr) => {
        $planner.reserve($bytes)?
    };
    (@reserve $planner:ident, $bytes:expr, $align:expr) => {
        $planner.reserve_aligned($bytes, $align)?
    };
    (
        $(#[$meta:meta])*
        $vis:vis struct $slices:ident {
            spec: $spec:ident,
            plan: $plan:ident,
            fields: {
                $(
                    $(#[$fmeta:meta])*
                    $field:ident $(@ align($align:expr))?
                ),+ $(,)?
            }
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy)]
        $vis struct $slices {
            $(
                $(#[$fmeta])*
                $vis $field: $crate::causal_target::DevSlice,
            )+
        }

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        $vis struct $spec {
            $(
                $vis $field: usize,
            )+
        }

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        $vis struct $plan {
            $(
                $vis $field: $crate::workspace_layout::SliceSlot,
            )+
        }

        impl $crate::workspace_layout::ArenaLayout for $slices {
            type Spec = $spec;
            type Plan = $plan;

            fn plan(
                planner: &mut $crate::workspace_layout::ArenaPlanner,
                spec: Self::Spec,
            ) -> Result<Self::Plan, $crate::EngineError> {
                Ok($plan {
                    $(
                        $field: $crate::workspace_layout::define_arena_workspace!(
                            @reserve planner, spec.$field $(, $align)?
                        ),
                    )+
                })
            }

            fn resolve(
                plan: Self::Plan,
                resolver: &impl $crate::workspace_layout::SliceResolver,
            ) -> Result<Self, $crate::EngineError> {
                Ok(Self {
                    $(
                        $field: resolver.resolve_slot(plan.$field)?,
                    )+
                })
            }
        }

        #[cfg(test)]
        impl $crate::workspace_layout::InspectPlan for $plan {
            fn named_slots(&self) -> Vec<(&'static str, $crate::workspace_layout::SliceSlot)> {
                vec![
                    $(
                        (stringify!($field), self.$field),
                    )+
                ]
            }
        }
    };
}

pub(crate) use define_arena_workspace;

#[cfg(test)]
pub(crate) mod test_support {
    use std::collections::BTreeMap;

    use xedeek_l0::{L0Error, DEFAULT_ARENA_ALIGNMENT};

    use super::{ArenaPlanner, InspectPlan, SliceResolver, SliceSlot};
    use crate::causal_target::DevSlice;
    use crate::EngineError;

    /// Synthetic offline [`SliceResolver`] assigning deterministic non-overlapping GPU base
    /// addresses (`0x1000_0000` stride per slab) so Pass-2 resolution can be tested without L0.
    pub(crate) struct SyntheticResolver {
        slab_bases: Vec<u64>,
        slab_limit: usize,
    }

    impl SyntheticResolver {
        pub(crate) fn for_planner(planner: &ArenaPlanner, slab_limit: usize) -> Self {
            let count = planner.slab_count();
            let slab_bases = (0..count)
                .map(|i| 0x1_0000_0000u64 + (i as u64) * 0x1_0000_0000u64)
                .collect();
            Self {
                slab_bases,
                slab_limit,
            }
        }
    }

    impl SliceResolver for SyntheticResolver {
        fn resolve_slot(&self, slot: SliceSlot) -> Result<DevSlice, EngineError> {
            if slot.is_null() {
                return Ok(DevSlice::null());
            }
            let base = *self.slab_bases.get(slot.slab_idx()).ok_or_else(|| {
                EngineError::L0(L0Error::InvalidArgument(format!(
                    "slab_idx {} out of range ({})",
                    slot.slab_idx(),
                    self.slab_bases.len()
                )))
            })?;
            let end = slot.offset().checked_add(slot.size()).ok_or_else(|| {
                EngineError::L0(L0Error::InvalidArgument("arena offset overflow".into()))
            })?;
            if end > self.slab_limit {
                return Err(EngineError::L0(L0Error::InvalidArgument(format!(
                    "slice [{}, {end}) exceeds slab limit {}",
                    slot.offset(),
                    self.slab_limit
                ))));
            }
            Ok(DevSlice {
                addr: base + (slot.offset() as u64),
                alloc: slot.alloc(),
                inner_off: 0,
            })
        }
    }

    /// Asserts that all slots in `named_slots`:
    /// 1. Match `expected_sizes` in exact order,
    /// 2. Use null slots for `0`-byte entries and non-null `256 B`-aligned slots for non-zero entries,
    /// 3. Never overlap within any backing slab.
    pub(crate) fn assert_slots_well_formed(
        named_slots: &[(&'static str, SliceSlot)],
        expected_sizes: &[usize],
    ) {
        assert_eq!(
            named_slots.len(),
            expected_sizes.len(),
            "slot count mismatch"
        );
        let mut by_slab: BTreeMap<usize, Vec<(&'static str, usize, usize)>> = BTreeMap::new();
        for (&(name, slot), &expected) in named_slots.iter().zip(expected_sizes.iter()) {
            assert_eq!(slot.size(), expected, "field `{name}` size mismatch");
            if expected == 0 {
                assert!(slot.is_null(), "0-byte field `{name}` must be null");
            } else {
                assert!(!slot.is_null(), "non-zero field `{name}` must not be null");
                assert_eq!(
                    slot.offset() % DEFAULT_ARENA_ALIGNMENT,
                    0,
                    "field `{name}` offset {} is not {DEFAULT_ARENA_ALIGNMENT}B aligned",
                    slot.offset()
                );
                let aligned_end =
                    slot.offset() + expected.next_multiple_of(DEFAULT_ARENA_ALIGNMENT);
                by_slab.entry(slot.slab_idx()).or_default().push((
                    name,
                    slot.offset(),
                    aligned_end,
                ));
            }
        }
        for (slab_idx, mut spans) in by_slab {
            spans.sort_by_key(|&(_, start, _)| start);
            for pair in spans.windows(2) {
                let (n0, _s0, e0) = pair[0];
                let (n1, s1, _e1) = pair[1];
                assert!(
                    e0 <= s1,
                    "slab {slab_idx}: field `{n0}` end ({e0}) overlaps `{n1}` start ({s1})"
                );
            }
        }
    }

    /// Convenience wrapper checking an [`InspectPlan`] against `expected_sizes`.
    pub(crate) fn assert_plan_well_formed(plan: &impl InspectPlan, expected_sizes: &[usize]) {
        assert_slots_well_formed(&plan.named_slots(), expected_sizes);
    }
}

#[cfg(test)]
mod tests {
    use xedeek_l0::{DeviceArena, DEFAULT_ARENA_ALIGNMENT, DEFAULT_MAX_SLAB_BYTES};

    use super::test_support::{
        assert_plan_well_formed, assert_slots_well_formed, SyntheticResolver,
    };
    use super::{ArenaLayout, ArenaPlanner, InspectPlan, SliceResolver, SliceSlot};
    use crate::arena_upload::reserve_many;
    use crate::causal_target::ZERO_ALLOC;

    define_arena_workspace! {
        /// Sample workspace with default alignment, optional zero-byte field, and custom alignment.
        pub(crate) struct SampleSlices {
            spec: SampleSpec,
            plan: SamplePlan,
            fields: {
                d_first,
                d_optional,
                d_aligned @ align(4096),
                d_tail,
            }
        }
    }

    define_arena_workspace! {
        /// Sample per-layer dynamic group.
        pub(crate) struct LayerPairSlices {
            spec: LayerPairSpec,
            plan: LayerPairPlan,
            fields: {
                k_buf,
                v_buf,
            }
        }
    }

    #[test]
    fn declarative_layout_alignment_non_overlap_and_null_handling() {
        let mut planner = ArenaPlanner::default_arena();
        let spec = SampleSpec {
            d_first: 100, // rounds to 256
            d_optional: 0,
            d_aligned: 512, // aligned to 4096
            d_tail: 17,     // rounds to 256
        };
        let plan = planner.reserve_layout::<SampleSlices>(spec).unwrap();

        assert_plan_well_formed(&plan, &[100, 0, 512, 17]);
        assert_eq!(plan.d_first.offset(), 0);
        assert!(plan.d_optional.is_null());
        assert_eq!(plan.d_aligned.offset(), 4096);
        assert_eq!(plan.d_aligned.offset() % 4096, 0);
        assert_eq!(plan.d_tail.offset(), 4096 + 512);
        assert_eq!(
            planner.total_reserved_bytes(),
            4096 + 512 + DEFAULT_ARENA_ALIGNMENT
        );

        let resolver = SyntheticResolver::for_planner(&planner, DEFAULT_MAX_SLAB_BYTES);
        let slices = SampleSlices::resolve(plan, &resolver).unwrap();
        assert_eq!(slices.d_first.addr, 0x1_0000_0000);
        assert_eq!(slices.d_optional.addr, 0);
        assert_eq!(slices.d_optional.alloc, ZERO_ALLOC);
        assert_eq!(slices.d_aligned.addr, 0x1_0000_0000 + 4096);
        assert_eq!(slices.d_tail.addr, 0x1_0000_0000 + 4096 + 512);
    }

    #[test]
    fn matches_legacy_reserve_many_byte_for_byte() {
        define_arena_workspace! {
            pub(crate) struct LegacyParitySlices {
                spec: LegacyParitySpec,
                plan: LegacyParityPlan,
                fields: {
                    a,
                    b,
                    c,
                    d,
                    e,
                }
            }
        }
        let sizes = [1024, 0, 333, 65_536, 48];
        let mut legacy_arena = DeviceArena::new();
        let legacy_allocs = reserve_many(&mut legacy_arena, sizes).unwrap();

        let mut planner = ArenaPlanner::default_arena();
        let plan = planner
            .reserve_layout::<LegacyParitySlices>(LegacyParitySpec {
                a: sizes[0],
                b: sizes[1],
                c: sizes[2],
                d: sizes[3],
                e: sizes[4],
            })
            .unwrap();

        assert_eq!(
            planner.total_reserved_bytes(),
            legacy_arena.total_reserved_bytes()
        );
        assert_eq!(planner.slab_count(), legacy_arena.slab_count());
        let slots = plan.named_slots();
        for ((_, slot), expected_alloc) in slots.iter().zip(legacy_allocs.iter()) {
            assert_eq!(slot.alloc(), *expected_alloc);
        }

        let resolver = SyntheticResolver::for_planner(&planner, DEFAULT_MAX_SLAB_BYTES);
        let resolved = LegacyParitySlices::resolve(plan, &resolver).unwrap();
        assert_ne!(resolved.a.addr, 0);
        assert_eq!(resolved.b.addr, 0);
        assert_eq!(resolved.b.alloc, ZERO_ALLOC);
        assert!(resolved.c.addr > resolved.a.addr);
        assert!(resolved.d.addr > resolved.c.addr);
        assert!(resolved.e.addr > resolved.d.addr);
    }

    #[test]
    fn multi_slab_packing_and_dynamic_groups_never_overlap() {
        // Small 4 KiB slab ceiling forces reservations across multiple slabs.
        let arena = DeviceArena::with_max_slab_bytes(4096).unwrap();
        let mut planner = ArenaPlanner::new(arena);

        let fixed_plan = planner
            .reserve_layout::<SampleSlices>(SampleSpec {
                d_first: 2048,
                d_optional: 0,
                d_aligned: 4096, // forces new slab
                d_tail: 1024,    // forces third slab
            })
            .unwrap();

        let mut layer_plans = Vec::new();
        for _ in 0..3 {
            layer_plans.push(
                planner
                    .reserve_layout::<LayerPairSlices>(LayerPairSpec {
                        k_buf: 1536,
                        v_buf: 1536,
                    })
                    .unwrap(),
            );
        }

        assert!(planner.slab_count() >= 4);

        let mut all_slots = fixed_plan.named_slots();
        let mut expected = vec![2048, 0, 4096, 1024];
        for lp in &layer_plans {
            all_slots.extend(lp.named_slots());
            expected.extend_from_slice(&[1536, 1536]);
        }
        assert_slots_well_formed(&all_slots, &expected);

        let resolver = SyntheticResolver::for_planner(&planner, 4096);
        let fixed = SampleSlices::resolve(fixed_plan, &resolver).unwrap();
        assert_ne!(fixed.d_first.addr, fixed.d_aligned.addr);
        assert_eq!(fixed.d_optional.addr, 0);
        for lp in layer_plans {
            let pair = LayerPairSlices::resolve(lp, &resolver).unwrap();
            assert_ne!(pair.k_buf.addr, 0);
            assert_ne!(pair.v_buf.addr, 0);
            assert_ne!(pair.k_buf.addr, pair.v_buf.addr);
        }
    }

    #[test]
    fn error_handling_invalid_alignment_overflow_and_unmaterialized_resolve() {
        let mut planner = ArenaPlanner::default_arena();
        assert!(planner.reserve_aligned(256, 0).is_err());
        assert!(planner.reserve_aligned(256, 300).is_err());
        assert!(planner.reserve_aligned(0, 300).is_err());
        assert!(planner.reserve_aligned(0, 4096).unwrap().is_null());

        let tiny = DeviceArena::with_max_slab_bytes(1024).unwrap();
        let mut tiny_planner = ArenaPlanner::new(tiny);
        assert!(tiny_planner.reserve(2048).is_err());

        // Resolving a non-null slot against an unmaterialized DeviceArena must error,
        // while resolving a null slot always yields DevSlice::null().
        let slot = tiny_planner.reserve(256).unwrap();
        assert!(tiny_planner.arena().resolve_slot(slot).is_err());
        assert_eq!(
            tiny_planner
                .arena()
                .resolve_slot(SliceSlot::null())
                .unwrap()
                .addr,
            0
        );
    }
}
