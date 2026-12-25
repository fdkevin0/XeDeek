//! Comprehensive offline integration tests for [`DevBufRef`], [`DevBufMut`], [`ArenaId`],
//! [`TypedArenaSlice`], and [`DeviceArena`] typed reservation/resolution without `libze_loader.so.1`.

use xedeek_l0::{
    DevBufMut, DevBufRef, DeviceArena, L0Error, SyntheticDeviceRegion, DEFAULT_ARENA_ALIGNMENT,
};

#[repr(align(64))]
struct Block64 {
    _bytes: [u8; 64],
}

#[repr(align(512))]
struct Block512 {
    _bytes: [u8; 512],
}

struct ZeroSized;

#[test]
fn dev_buf_ref_copy_bounds_offset_subslice_split_and_cast() {
    let region = SyntheticDeviceRegion::new(0x1000_0000, 128).unwrap();
    let view: DevBufRef<'_, f32> = region.as_typed_ref().unwrap();
    let copied = view; // Copy semantics for shared read-only views

    assert_eq!(view, copied);
    assert_eq!(view.len(), 32);
    assert_eq!(view.byte_len(), 128);
    assert!(!view.is_empty());
    assert_eq!(view.arena_id(), region.arena_id());
    assert_eq!(view.device_addr(), 0x1000_0000);
    assert_eq!(view.end_addr(), 0x1000_0080);

    // Subslice and offset arithmetic.
    let mid = view.subslice(8, 12).unwrap();
    assert_eq!(mid.device_addr(), 0x1000_0020);
    assert_eq!(mid.len(), 12);
    assert_eq!(mid.byte_len(), 48);
    assert_eq!(mid.end_addr(), 0x1000_0050);
    assert_eq!(mid.arena_id(), region.arena_id());

    let tail = view.offset(24).unwrap();
    assert_eq!(tail.device_addr(), 0x1000_0060);
    assert_eq!(tail.len(), 8);
    assert_eq!(tail.end_addr(), view.end_addr());

    // Empty tail at exact end is permitted.
    let end_empty = view.offset(32).unwrap();
    assert!(end_empty.is_empty());
    assert_eq!(end_empty.byte_len(), 0);
    assert_eq!(end_empty.device_addr(), view.end_addr());

    // Split and cast_bytes.
    let (left, right) = view.split_at(10).unwrap();
    assert_eq!(left.len(), 10);
    assert_eq!(right.len(), 22);
    assert_eq!(left.end_addr(), right.device_addr());
    assert_eq!(right.end_addr(), view.end_addr());

    let bytes = mid.cast_bytes();
    assert_eq!(bytes.len(), 48);
    assert_eq!(bytes.byte_len(), 48);
    assert_eq!(bytes.device_addr(), mid.device_addr());
    assert_eq!(bytes.arena_id(), mid.arena_id());

    // Bounds & overflow errors.
    assert!(matches!(
        view.subslice(30, 3),
        Err(L0Error::InvalidArgument(_))
    ));
    assert!(matches!(
        view.subslice(usize::MAX, 1),
        Err(L0Error::InvalidArgument(_))
    ));
    assert!(matches!(view.offset(33), Err(L0Error::InvalidArgument(_))));
    assert!(matches!(
        view.split_at(33),
        Err(L0Error::InvalidArgument(_))
    ));
}

#[test]
fn dev_buf_mut_reborrow_as_ref_and_disjoint_split_at_mut() {
    fn consume_mut_view(v: DevBufMut<'_, u32>) -> (u64, usize) {
        let ro = v.into_ref();
        (ro.device_addr(), ro.len())
    }

    let mut region = SyntheticDeviceRegion::new(0x2000_0000, 64).unwrap();
    let expected_id = region.arena_id();
    let mut view = region.as_typed_mut::<u32>().unwrap();
    assert_eq!(view.len(), 16);
    assert_eq!(view.byte_len(), 64);
    assert_eq!(view.arena_id(), expected_id);

    // Sequential launches via reborrow() without moving `view`.
    assert_eq!(consume_mut_view(view.reborrow()), (0x2000_0000, 16));
    assert_eq!(
        consume_mut_view(view.subslice(4, 6).unwrap()),
        (0x2000_0010, 6)
    );
    assert_eq!(consume_mut_view(view.offset(12).unwrap()), (0x2000_0030, 4));

    // Read-only downgrade via as_ref().
    let ro = view.as_ref();
    assert_eq!(ro.device_addr(), 0x2000_0000);
    assert_eq!(ro.len(), 16);

    // Failed split_at_mut leaves `view` intact.
    assert!(view.split_at_mut(17).is_err());
    assert_eq!(view.len(), 16);

    // Disjoint recursive split into 4 quarters covering [0x2000_0000..0x2000_0040).
    {
        let (mut left, mut right) = view.split_at_mut(8).unwrap();
        let (q0, q1) = left.split_at_mut(4).unwrap();
        let (q2, q3) = right.split_at_mut(4).unwrap();

        let quarters = [
            (q0.device_addr(), q0.end_addr()),
            (q1.device_addr(), q1.end_addr()),
            (q2.device_addr(), q2.end_addr()),
            (q3.device_addr(), q3.end_addr()),
        ];
        assert_eq!(
            quarters,
            [
                (0x2000_0000, 0x2000_0010),
                (0x2000_0010, 0x2000_0020),
                (0x2000_0020, 0x2000_0030),
                (0x2000_0030, 0x2000_0040),
            ]
        );
        // Pairwise disjoint check.
        for i in 0..quarters.len() {
            for j in (i + 1)..quarters.len() {
                assert!(quarters[i].1 <= quarters[j].0);
            }
        }
    }

    // Consuming variants preserve full lifetime and check bounds.
    let (a, b) = view.into_split_at_mut(6).unwrap();
    let a_sub = a.into_subslice(2, 3).unwrap();
    let b_tail = b.into_offset(4).unwrap();
    assert_eq!(a_sub.device_addr(), 0x2000_0008);
    assert_eq!(a_sub.len(), 3);
    assert_eq!(b_tail.device_addr(), 0x2000_0028);
    assert_eq!(b_tail.len(), 6);
    assert_eq!(b_tail.into_ref().device_addr(), 0x2000_0028);
}

#[test]
fn alignment_zst_and_overflow_validations() {
    // Region constructor guards.
    assert!(SyntheticDeviceRegion::new(0, 64).is_err());
    assert!(SyntheticDeviceRegion::new(0x1000, 0).is_err());
    assert!(SyntheticDeviceRegion::new(u64::MAX - 8, 16).is_err());

    // ZSTs rejected everywhere.
    let mut region = SyntheticDeviceRegion::new(0x1000_0000, 256).unwrap();
    assert!(region.as_typed_ref::<()>().is_err());
    assert!(region.as_typed_mut::<ZeroSized>().is_err());
    assert!(region.typed_subslice_ref::<()>(0, 4).is_err());
    assert!(region.typed_subslice_mut::<ZeroSized>(0, 4).is_err());

    // Non-multiple region byte length rejected.
    let odd_region = SyntheticDeviceRegion::new(0x1000_0000, 10).unwrap();
    assert!(odd_region.as_typed_ref::<f32>().is_err());
    assert_eq!(odd_region.as_typed_ref::<u16>().unwrap().len(), 5);

    // Misaligned base rejected for stricter alignment types.
    let unaligned_region = SyntheticDeviceRegion::new(0x1000_0004, 128).unwrap();
    assert!(unaligned_region.as_typed_ref::<f32>().is_ok());
    assert!(unaligned_region.as_typed_ref::<u64>().is_err());
    assert!(unaligned_region.as_typed_ref::<Block64>().is_err());

    // Byte-offset subslice checks alignment, bounds, and overflow.
    assert!(region.typed_subslice_ref::<Block64>(64, 2).is_ok());
    assert!(region.typed_subslice_ref::<Block64>(32, 2).is_err()); // misaligned for Block64
    assert!(region.typed_subslice_ref::<Block64>(192, 2).is_err()); // 192 + 128 > 256
    assert!(region.typed_subslice_ref::<u64>(0, usize::MAX).is_err());
    assert!(region.typed_subslice_mut::<u64>(usize::MAX, 1).is_err());
}

#[test]
fn device_arena_typed_reserve_multi_slab_resolve_and_subslice() {
    let mut arena = DeviceArena::with_max_slab_bytes(1024).unwrap();
    assert!(!arena.is_materialized());

    // Invalid reservations rejected cleanly.
    assert!(arena.reserve_typed::<()>(16).is_err());
    assert!(arena.reserve_typed::<ZeroSized>(1).is_err());
    assert!(arena.reserve_typed::<f32>(0).is_err());
    assert!(arena.reserve_typed::<u64>(usize::MAX).is_err());
    assert!(arena.reserve_typed_aligned::<f32>(16, 0).is_err());
    assert!(arena.reserve_typed_aligned::<f32>(16, 48).is_err());

    // Slab 0: 64 f32 (256B @ 0) + 128 u16 (256B @ 256) + 64 u64 (512B @ 512) = 1024B full.
    let s_f32 = arena.reserve_typed::<f32>(64).unwrap();
    let s_u16 = arena.reserve_typed::<u16>(128).unwrap();
    let s_u64 = arena.reserve_typed_aligned::<u64>(64, 512).unwrap();
    // Slab 1: 32 f32 (128B -> padded 256B @ 0).
    let s_slab1 = arena.reserve_typed::<f32>(32).unwrap();

    assert_eq!(arena.slab_count(), 2);
    assert_eq!(s_f32.alloc().slab_idx, 0);
    assert_eq!(s_f32.alloc().offset, 0);
    assert_eq!(s_u16.alloc().slab_idx, 0);
    assert_eq!(s_u16.alloc().offset, 256);
    assert_eq!(s_u64.alloc().slab_idx, 0);
    assert_eq!(s_u64.alloc().offset, 512);
    assert_eq!(s_slab1.alloc().slab_idx, 1);
    assert_eq!(s_slab1.alloc().offset, 0);

    // Resolving before materialization fails.
    assert!(arena.resolve_ref(s_f32).is_err());
    assert!(arena.resolve_mut(s_f32).is_err());

    // Synthetic materialization validates base address alignment and overflow.
    assert!(arena.materialize_synthetic(0).is_err());
    assert!(arena.materialize_synthetic(0x1000_0080).is_err());
    assert!(arena
        .materialize_synthetic(u64::MAX - (DEFAULT_ARENA_ALIGNMENT as u64 - 1))
        .is_err());

    let base = 0x4000_0000u64;
    arena.materialize_synthetic(base).unwrap();
    assert!(arena.is_materialized());
    // Double materialization and post-materialization reservations fail.
    assert!(arena.materialize_synthetic(base).is_err());
    assert!(arena.reserve_typed::<f32>(4).is_err());
    // Synthetic arena never leaks fake DeviceBuffer handles via slab()/slab_mut().
    assert!(arena.slab(0).is_err());
    assert!(arena.slab_mut(0).is_err());
    assert_eq!(arena.total_allocated_bytes(), 0);

    // Resolve immutable and mutable views across both slabs.
    let v_f32 = arena.resolve_ref(s_f32).unwrap();
    let v_u16 = arena.resolve_ref(s_u16).unwrap();
    let v_u64 = arena.resolve_ref(s_u64).unwrap();
    let v_s1 = arena.resolve_ref(s_slab1).unwrap();

    assert_eq!(v_f32.device_addr(), base);
    assert_eq!(v_f32.len(), 64);
    assert_eq!(v_u16.device_addr(), base + 256);
    assert_eq!(v_u16.len(), 128);
    assert_eq!(v_u64.device_addr(), base + 512);
    assert_eq!(v_u64.len(), 64);
    assert_eq!(v_s1.device_addr(), base + 1024);
    assert_eq!(v_s1.len(), 32);

    // TypedArenaSlice::subslice resolves to exact shifted address.
    let sub_slice = s_f32.subslice(16, 20).unwrap();
    assert!(s_f32.subslice(50, 20).is_err());
    let mut sub_mut = arena.resolve_mut(sub_slice).unwrap();
    assert_eq!(sub_mut.device_addr(), base + 64);
    assert_eq!(sub_mut.len(), 20);
    let (l, r) = sub_mut.split_at_mut(5).unwrap();
    assert_eq!(l.device_addr(), base + 64);
    assert_eq!(r.device_addr(), base + 84);
}

#[test]
fn stale_after_reset_and_cross_arena_handles_are_rejected() {
    let mut arena_a = DeviceArena::with_max_slab_bytes(1024).unwrap();
    let mut arena_b = DeviceArena::with_max_slab_bytes(1024).unwrap();
    assert_ne!(arena_a.arena_id(), arena_b.arena_id());

    let id_before_reset = arena_a.arena_id();
    let slice_a = arena_a.reserve_typed::<f32>(32).unwrap();
    let slice_b = arena_b.reserve_typed::<f32>(32).unwrap();

    arena_a.materialize_synthetic(0x5000_0000).unwrap();
    arena_b.materialize_synthetic(0x5000_0000).unwrap();

    // Own arena resolves cleanly.
    assert_eq!(arena_a.resolve_ref(slice_a).unwrap().len(), 32);
    assert_eq!(arena_b.resolve_mut(slice_b).unwrap().len(), 32);

    // Cross-arena handles are rejected even with identical layouts and identical base addresses.
    assert!(matches!(
        arena_a.resolve_ref(slice_b),
        Err(L0Error::InvalidArgument(_))
    ));
    assert!(matches!(
        arena_a.resolve_mut(slice_b),
        Err(L0Error::InvalidArgument(_))
    ));
    assert!(matches!(
        arena_b.resolve_ref(slice_a),
        Err(L0Error::InvalidArgument(_))
    ));
    assert!(matches!(
        arena_b.resolve_mut(slice_a),
        Err(L0Error::InvalidArgument(_))
    ));

    // Reset rotates ArenaId and invalidates pre-reset slices even after identical re-materialization.
    arena_a.reset().unwrap();
    assert!(!arena_a.is_materialized());
    assert!(arena_a.arena_id() > id_before_reset);

    let fresh_slice = arena_a.reserve_typed::<f32>(32).unwrap();
    assert_eq!(fresh_slice.arena_id(), arena_a.arena_id());
    arena_a.materialize_synthetic(0x5000_0000).unwrap();

    assert!(matches!(
        arena_a.resolve_ref(slice_a),
        Err(L0Error::InvalidArgument(_))
    ));
    assert!(matches!(
        arena_a.resolve_mut(slice_a),
        Err(L0Error::InvalidArgument(_))
    ));
    assert_eq!(arena_a.resolve_ref(fresh_slice).unwrap().len(), 32);

    // SyntheticDeviceRegion::reset also rotates ArenaId.
    let mut region = SyntheticDeviceRegion::new(0x6000_0000, 128).unwrap();
    let reg_id_0 = region.arena_id();
    region.reset();
    assert!(region.arena_id() > reg_id_0);
}

#[test]
fn over_aligned_element_type_enforces_alignment_on_resolve() {
    let mut arena = DeviceArena::with_max_slab_bytes(4096).unwrap();
    let _pad = arena.reserve_typed::<u8>(16).unwrap();
    let aligned = arena.reserve_typed::<Block512>(2).unwrap();
    assert_eq!(aligned.alloc().offset, 512);

    // Base aligned to 256B but NOT 512B causes resolve_ref/resolve_mut to reject Block512.
    arena.materialize_synthetic(0x7000_0100).unwrap();
    assert!(matches!(
        arena.resolve_ref(aligned),
        Err(L0Error::InvalidArgument(_))
    ));
    assert!(matches!(
        arena.resolve_mut(aligned),
        Err(L0Error::InvalidArgument(_))
    ));

    // Reset and materialize at a 512B-aligned base -> succeeds.
    arena.reset().unwrap();
    let _pad2 = arena.reserve_typed::<u8>(16).unwrap();
    let aligned2 = arena.reserve_typed::<Block512>(2).unwrap();
    arena.materialize_synthetic(0x7000_0200).unwrap();
    let view = arena.resolve_ref(aligned2).unwrap();
    assert_eq!(view.device_addr(), 0x7000_0400);
    assert_eq!(view.len(), 2);
    assert_eq!(view.byte_len(), 1024);
}

#[test]
fn synthetic_views_propagate_synthetic_flag_into_launch_args() {
    let mut region = SyntheticDeviceRegion::new(0x8000_0000, 128).unwrap();
    let ro = region.as_typed_ref::<f32>().unwrap();
    assert!(ro.is_synthetic());
    assert!(ro.subslice(2, 4).unwrap().is_synthetic());
    assert!(ro.cast_bytes().is_synthetic());

    let args_ro = xedeek_l0::LaunchArgs::new().buf_ref(ro);
    assert!(args_ro.has_synthetic());

    let mut rw = region.as_typed_mut::<f32>().unwrap();
    assert!(rw.is_synthetic());
    assert!(rw.as_ref().is_synthetic());
    let (left, right) = rw.split_at_mut(8).unwrap();
    assert!(left.is_synthetic());
    assert!(right.is_synthetic());

    let args_rw = xedeek_l0::LaunchArgs::new().opt_buf_mut(Some(right));
    assert!(args_rw.has_synthetic());

    let args_none = xedeek_l0::LaunchArgs::new().opt_buf_ref::<f32>(None);
    assert!(!args_none.has_synthetic());
}

#[test]
fn disjoint_scope_allows_non_overlapping_and_shared_reads_and_rejects_mutable_overlap() {
    let mut arena = DeviceArena::with_max_slab_bytes(8192).unwrap();
    let s0 = arena.reserve_typed::<u16>(128).unwrap(); // [0..256)
    let s1 = arena.reserve_typed::<u16>(128).unwrap(); // [256..512)
    let s2 = arena.reserve_typed::<f32>(64).unwrap(); // [512..768)
    let mut extra = Vec::new();
    for _ in 0..18 {
        extra.push(arena.reserve_typed::<u16>(128).unwrap());
    }
    arena.materialize_synthetic(0x9000_0000).unwrap();

    // Disjoint read + read + write succeeds; overlapping read + read also succeeds.
    {
        let mut scope = arena.disjoint_scope();
        let r0a = scope.ref_slice(s0).unwrap();
        let r0b = scope.ref_slice(s0).unwrap();
        let w1 = scope.mut_slice(s1).unwrap();
        let w2 = scope.mut_slice(s2).unwrap();
        assert_eq!(r0a.device_addr(), r0b.device_addr());
        assert_ne!(r0a.device_addr(), w1.device_addr());
        assert_ne!(w1.device_addr(), w2.device_addr());

        // Mutable borrow overlapping an existing shared borrow is rejected.
        assert!(matches!(
            scope.mut_slice(s0),
            Err(L0Error::InvalidArgument(_))
        ));
        // Shared borrow overlapping an existing mutable borrow is rejected.
        assert!(matches!(
            scope.ref_slice(s1),
            Err(L0Error::InvalidArgument(_))
        ));
        // Second mutable borrow overlapping an existing mutable borrow is rejected.
        assert!(matches!(
            scope.mut_slice(s1),
            Err(L0Error::InvalidArgument(_))
        ));
        // Partial byte-range overlap inside the same allocation is rejected.
        assert!(matches!(
            scope.ref_alloc::<u16>(s1.alloc(), 128, 32),
            Err(L0Error::InvalidArgument(_))
        ));
    }

    // Overflow past the 16-entry inline span table still tracks overlaps accurately.
    {
        let mut scope = arena.disjoint_scope();
        for &sl in &extra {
            let _ = scope.mut_slice(sl).unwrap();
        }
        assert!(matches!(
            scope.ref_slice(extra[0]),
            Err(L0Error::InvalidArgument(_))
        ));
        assert!(matches!(
            scope.mut_slice(extra[17]),
            Err(L0Error::InvalidArgument(_))
        ));
    }

    // Wrong ArenaId / post-reset stale handles are rejected by disjoint_scope.
    let mut other = DeviceArena::new();
    let other_s = other.reserve_typed::<u16>(64).unwrap();
    other.materialize_synthetic(0xA000_0000).unwrap();
    {
        let mut scope = arena.disjoint_scope();
        assert!(matches!(
            scope.ref_slice(other_s),
            Err(L0Error::InvalidArgument(_))
        ));
        assert!(matches!(
            scope.mut_alloc_checked::<u16>(other.arena_id(), s0.alloc(), 0, 64),
            Err(L0Error::InvalidArgument(_))
        ));
    }

    let stale_id = arena.arena_id();
    arena.reset().unwrap();
    let fresh = arena.reserve_typed::<u16>(64).unwrap();
    arena.materialize_synthetic(0xB000_0000).unwrap();
    let mut scope = arena.disjoint_scope();
    assert!(matches!(
        scope.ref_slice(s0),
        Err(L0Error::InvalidArgument(_))
    ));
    assert!(matches!(
        scope.ref_alloc_checked::<u16>(stale_id, fresh.alloc(), 0, 64),
        Err(L0Error::InvalidArgument(_))
    ));
    assert!(scope.mut_slice(fresh).is_ok());
}

#[test]
fn typed_inplace_ops_dispatch_disjoint_arena_views_on_recording_sink() {
    let cat = xedeek_l0::KernelCatalog::mock_all();
    let mut sink = xedeek_l0::RecordingComputeSink::strict();

    let mut ws = DeviceArena::new();
    let x_sl = ws.reserve_typed::<u16>(512).unwrap();
    let y_sl = ws.reserve_typed::<u16>(512).unwrap();
    let add_sl = ws.reserve_typed::<u16>(512).unwrap();
    ws.materialize_synthetic(0xC000_0000).unwrap();
    sink.register_range("ws", 0xC000_0000, ws.total_reserved_bytes() as u64)
        .unwrap();

    let mut weights = DeviceArena::new();
    let qw_sl = weights.reserve_typed::<u32>(256 * 32).unwrap();
    let sc_sl = weights.reserve_typed::<u16>(256 * 2).unwrap();
    weights.materialize_synthetic(0xD000_0000).unwrap();
    sink.register_range(
        "weights",
        0xD000_0000,
        weights.total_reserved_bytes() as u64,
    )
    .unwrap();

    // Out-of-place and in-place W4A16 linear from single ws arena via disjoint_scope.
    {
        let mut scope = ws.disjoint_scope();
        let x = scope.ref_slice(x_sl).unwrap();
        let y = scope.mut_slice(y_sl).unwrap();
        let qw = weights.resolve_ref(qw_sl).unwrap();
        let sc = weights.resolve_ref(sc_sl).unwrap();
        xedeek_l0::W4a16Kernels::new(&cat)
            .w4a16_linear(
                &mut sink,
                xedeek_l0::TypedW4a16LinearArgs {
                    x,
                    qweight: qw,
                    scales: sc,
                    y,
                    m: 2,
                    n: 256,
                    k: 256,
                    residual: xedeek_l0::TypedResidual::InPlace,
                },
                None,
                &[],
            )
            .unwrap();
    }

    // In-place residual add (`y += add`) from single ws arena via disjoint_scope.
    {
        let mut scope = ws.disjoint_scope();
        let acc = scope.mut_slice(y_sl).unwrap();
        let addend = scope.ref_slice(add_sl).unwrap();
        xedeek_l0::MiscKernels::new(&cat)
            .residual_add_f16_inplace(&mut sink, acc, addend, 2, 256, None, &[])
            .unwrap();
    }
    assert_eq!(sink.launch_count(), 2);
}
