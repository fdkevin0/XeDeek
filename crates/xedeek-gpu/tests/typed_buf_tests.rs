//! Offline integration tests for [`DevBufRef`], [`DevBufMut`], [`ArenaId`],
//! [`TypedArenaSlice`], and [`DeviceArena`] typed reservation/resolution without `libze_loader.so.1`.

use xedeek_gpu::{
    DevBufRef, DeviceArena, L0Error, LaunchArgs, SyntheticDeviceRegion, DEFAULT_ARENA_ALIGNMENT,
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
fn dev_buf_ref_and_mut_slice_split_cast_alignment_and_synthetic_guards() {
    // DevBufRef: Copy, subslice, offset, split_at, cast_bytes, bounds/overflow errors.
    let mut region = SyntheticDeviceRegion::new(0x1000_0000, 128).unwrap();
    let v: DevBufRef<'_, f32> = region.as_typed_ref().unwrap();
    let copy = v;
    assert_eq!(
        (v, v.len(), v.byte_len(), v.arena_id()),
        (copy, 32, 128, region.arena_id())
    );
    let mid = v.subslice(8, 12).unwrap();
    assert_eq!(
        (mid.device_addr(), mid.end_addr(), mid.cast_bytes().len()),
        (0x1000_0020, 0x1000_0050, 48)
    );
    assert_eq!(
        (
            v.offset(24).unwrap().len(),
            v.offset(32).unwrap().is_empty()
        ),
        (8, true)
    );
    let (l, r) = v.split_at(10).unwrap();
    assert_eq!(
        (l.len(), r.len(), l.end_addr(), r.end_addr()),
        (10, 22, r.device_addr(), v.end_addr())
    );
    assert!(v.subslice(30, 3).is_err() && v.subslice(usize::MAX, 1).is_err());
    assert!(v.offset(33).is_err() && v.split_at(33).is_err());

    // Synthetic flag propagation into LaunchArgs.
    assert!(v.is_synthetic() && mid.cast_bytes().is_synthetic());
    assert!(LaunchArgs::new().buf_ref(v).has_synthetic());
    assert!(!LaunchArgs::new().opt_buf_ref::<f32>(None).has_synthetic());

    // DevBufMut: reborrow, as_ref, recursive split_at_mut, into_* consuming transforms.
    let mut m = region.as_typed_mut::<u32>().unwrap();
    assert_eq!(
        (
            m.reborrow().into_ref().len(),
            m.subslice(4, 6).unwrap().into_ref().device_addr()
        ),
        (32, 0x1000_0010)
    );
    assert_eq!(
        (m.offset(28).unwrap().into_ref().len(), m.as_ref().len()),
        (4, 32)
    );
    assert!(m.split_at_mut(33).is_err());
    let (mut ml, mut mr) = m.split_at_mut(16).unwrap();
    let ((q0, q1), (q2, q3)) = (ml.split_at_mut(8).unwrap(), mr.split_at_mut(8).unwrap());
    assert_eq!(
        [
            (q0.device_addr(), q0.end_addr()),
            (q1.device_addr(), q1.end_addr()),
            (q2.device_addr(), q2.end_addr()),
            (q3.device_addr(), q3.end_addr())
        ],
        [
            (0x1000_0000, 0x1000_0020),
            (0x1000_0020, 0x1000_0040),
            (0x1000_0040, 0x1000_0060),
            (0x1000_0060, 0x1000_0080)
        ]
    );
    let (a, b) = m.into_split_at_mut(6).unwrap();
    let a_sub = a.into_subslice(2, 3).unwrap();
    let b_tail = b.into_offset(4).unwrap();
    assert_eq!(
        (a_sub.device_addr(), a_sub.len(), b_tail.device_addr()),
        (0x1000_0008, 3, 0x1000_0028)
    );
    assert!(LaunchArgs::new().opt_buf_mut(Some(b_tail)).has_synthetic());

    // Alignment, ZST, non-multiple byte length, and overflow guards.
    assert!(
        SyntheticDeviceRegion::new(0, 64).is_err()
            && SyntheticDeviceRegion::new(0x1000, 0).is_err()
    );
    assert!(SyntheticDeviceRegion::new(u64::MAX - 8, 16).is_err());
    let mut big = SyntheticDeviceRegion::new(0x1000_0000, 256).unwrap();
    assert!(big.as_typed_ref::<()>().is_err() && big.as_typed_mut::<ZeroSized>().is_err());
    assert!(
        big.typed_subslice_ref::<()>(0, 4).is_err()
            && big.typed_subslice_mut::<ZeroSized>(0, 4).is_err()
    );
    assert!(big.typed_subslice_ref::<Block64>(64, 2).is_ok());
    assert!(
        big.typed_subslice_ref::<Block64>(32, 2).is_err()
            && big.typed_subslice_ref::<Block64>(192, 2).is_err()
    );
    assert!(
        big.typed_subslice_ref::<u64>(0, usize::MAX).is_err()
            && big.typed_subslice_mut::<u64>(usize::MAX, 1).is_err()
    );
    assert!(SyntheticDeviceRegion::new(0x1000_0000, 10)
        .unwrap()
        .as_typed_ref::<f32>()
        .is_err());
    let unaligned = SyntheticDeviceRegion::new(0x1000_0004, 128).unwrap();
    assert!(
        unaligned.as_typed_ref::<f32>().is_ok()
            && unaligned.as_typed_ref::<u64>().is_err()
            && unaligned.as_typed_ref::<Block64>().is_err()
    );
}

#[test]
fn device_arena_typed_reserve_multi_slab_resolve_stale_and_alignment() {
    let mut arena = DeviceArena::with_max_slab_bytes(1024).unwrap();
    assert!(!arena.is_materialized());
    assert!(arena.reserve_typed::<()>(16).is_err() && arena.reserve_typed::<ZeroSized>(1).is_err());
    assert!(
        arena.reserve_typed::<f32>(0).is_err() && arena.reserve_typed::<u64>(usize::MAX).is_err()
    );
    assert!(
        arena.reserve_typed_aligned::<f32>(16, 0).is_err()
            && arena.reserve_typed_aligned::<f32>(16, 48).is_err()
    );

    let s_f32 = arena.reserve_typed::<f32>(64).unwrap();
    let s_u16 = arena.reserve_typed::<u16>(128).unwrap();
    let s_u64 = arena.reserve_typed_aligned::<u64>(64, 512).unwrap();
    let s_slab1 = arena.reserve_typed::<f32>(32).unwrap();
    assert_eq!(
        (
            arena.slab_count(),
            s_f32.alloc().offset,
            s_u16.alloc().offset,
            s_u64.alloc().offset,
            s_slab1.alloc().slab_idx
        ),
        (2, 0, 256, 512, 1)
    );
    assert!(arena.resolve_ref(s_f32).is_err() && arena.resolve_mut(s_f32).is_err());
    assert!(
        arena.materialize_synthetic(0).is_err()
            && arena.materialize_synthetic(0x1000_0080).is_err()
    );
    assert!(arena
        .materialize_synthetic(u64::MAX - (DEFAULT_ARENA_ALIGNMENT as u64 - 1))
        .is_err());

    let base = 0x4000_0000u64;
    arena.materialize_synthetic(base).unwrap();
    assert!(arena.materialize_synthetic(base).is_err() && arena.reserve_typed::<f32>(4).is_err());
    assert!(
        arena.slab(0).is_err() && arena.slab_mut(0).is_err() && arena.total_allocated_bytes() == 0
    );
    assert_eq!(
        (
            arena.resolve_ref(s_f32).unwrap().device_addr(),
            arena.resolve_ref(s_u16).unwrap().device_addr(),
            arena.resolve_ref(s_u64).unwrap().device_addr(),
            arena.resolve_ref(s_slab1).unwrap().device_addr()
        ),
        (base, base + 256, base + 512, base + 1024)
    );
    assert!(s_f32.subslice(50, 20).is_err());
    let mut sub = arena.resolve_mut(s_f32.subslice(16, 20).unwrap()).unwrap();
    let (l, r) = sub.split_at_mut(5).unwrap();
    assert_eq!((l.device_addr(), r.device_addr()), (base + 64, base + 84));

    // Cross-arena and post-reset stale handles rejected.
    let mut other = DeviceArena::with_max_slab_bytes(1024).unwrap();
    let s_other = other.reserve_typed::<f32>(32).unwrap();
    other.materialize_synthetic(base).unwrap();
    assert!(matches!(
        arena.resolve_ref(s_other),
        Err(L0Error::InvalidArgument(_))
    ));
    assert!(matches!(
        other.resolve_mut(s_f32),
        Err(L0Error::InvalidArgument(_))
    ));

    let old_id = arena.arena_id();
    arena.reset().unwrap();
    assert!(arena.arena_id() > old_id);
    let fresh = arena.reserve_typed::<f32>(32).unwrap();
    arena.materialize_synthetic(base).unwrap();
    assert!(arena.resolve_ref(s_f32).is_err() && arena.resolve_mut(s_f32).is_err());
    assert_eq!(arena.resolve_ref(fresh).unwrap().len(), 32);

    // Over-aligned element type enforced on resolve.
    let mut oa = DeviceArena::with_max_slab_bytes(4096).unwrap();
    let _ = oa.reserve_typed::<u8>(16).unwrap();
    let b512 = oa.reserve_typed::<Block512>(2).unwrap();
    oa.materialize_synthetic(0x7000_0100).unwrap();
    assert!(oa.resolve_ref(b512).is_err() && oa.resolve_mut(b512).is_err());
    oa.reset().unwrap();
    let _ = oa.reserve_typed::<u8>(16).unwrap();
    let b512_ok = oa.reserve_typed::<Block512>(2).unwrap();
    oa.materialize_synthetic(0x7000_0200).unwrap();
    assert_eq!(oa.resolve_ref(b512_ok).unwrap().device_addr(), 0x7000_0400);
}

#[test]
fn disjoint_scope_overlap_guards_and_typed_inplace_dispatch() {
    let mut arena = DeviceArena::with_max_slab_bytes(8192).unwrap();
    let (s0, s1, s2) = (
        arena.reserve_typed::<u16>(128).unwrap(),
        arena.reserve_typed::<u16>(128).unwrap(),
        arena.reserve_typed::<f32>(64).unwrap(),
    );
    let extra: Vec<_> = (0..18)
        .map(|_| arena.reserve_typed::<u16>(128).unwrap())
        .collect();
    arena.materialize_synthetic(0x9000_0000).unwrap();
    {
        let mut sc = arena.disjoint_scope();
        let (r0a, r0b, w1, w2) = (
            sc.ref_slice(s0).unwrap(),
            sc.ref_slice(s0).unwrap(),
            sc.mut_slice(s1).unwrap(),
            sc.mut_slice(s2).unwrap(),
        );
        assert_eq!(r0a.device_addr(), r0b.device_addr());
        assert!(r0a.device_addr() != w1.device_addr() && w1.device_addr() != w2.device_addr());
        assert!(
            sc.mut_slice(s0).is_err() && sc.ref_slice(s1).is_err() && sc.mut_slice(s1).is_err()
        );
        assert!(sc.ref_alloc::<u16>(s1.alloc(), 128, 32).is_err());
    }
    {
        let mut sc = arena.disjoint_scope();
        let _muts: Vec<_> = extra.iter().map(|&sl| sc.mut_slice(sl).unwrap()).collect();
        assert!(sc.ref_slice(extra[0]).is_err() && sc.mut_slice(extra[17]).is_err());
    }
    let stale_id = arena.arena_id();
    arena.reset().unwrap();
    let (x_sl, y_sl, add_sl) = (
        arena.reserve_typed::<u16>(512).unwrap(),
        arena.reserve_typed::<u16>(512).unwrap(),
        arena.reserve_typed::<u16>(512).unwrap(),
    );
    arena.materialize_synthetic(0xC000_0000).unwrap();
    {
        let mut sc = arena.disjoint_scope();
        assert!(
            sc.ref_slice(s0).is_err()
                && sc
                    .ref_alloc_checked::<u16>(stale_id, x_sl.alloc(), 0, 64)
                    .is_err()
        );
    }

    // Typed in-place W4A16 linear + residual_add_f16_inplace via disjoint_scope on strict sink.
    let cat = xedeek_gpu::KernelCatalog::mock_all();
    let mut sink = xedeek_gpu::RecordingComputeSink::strict();
    sink.register_range("ws", 0xC000_0000, arena.total_reserved_bytes() as u64)
        .unwrap();
    let mut weights = DeviceArena::new();
    let (qw_sl, sc_sl) = (
        weights.reserve_typed::<u32>(256 * 32).unwrap(),
        weights.reserve_typed::<u16>(256 * 2).unwrap(),
    );
    weights.materialize_synthetic(0xD000_0000).unwrap();
    sink.register_range(
        "weights",
        0xD000_0000,
        weights.total_reserved_bytes() as u64,
    )
    .unwrap();
    {
        let mut sc = arena.disjoint_scope();
        xedeek_gpu::W4a16Kernels::new(&cat)
            .w4a16_linear(
                &mut sink,
                xedeek_gpu::TypedW4a16LinearArgs {
                    x: sc.ref_slice(x_sl).unwrap(),
                    qweight: weights.resolve_ref(qw_sl).unwrap(),
                    scales: weights.resolve_ref(sc_sl).unwrap(),
                    y: sc.mut_slice(y_sl).unwrap(),
                    m: 2,
                    n: 256,
                    k: 256,
                    residual: xedeek_gpu::TypedResidual::InPlace,
                },
                None,
                &[],
            )
            .unwrap();
    }
    {
        let mut sc = arena.disjoint_scope();
        xedeek_gpu::MiscKernels::new(&cat)
            .residual_add_f16_inplace(
                &mut sink,
                sc.mut_slice(y_sl).unwrap(),
                sc.ref_slice(add_sl).unwrap(),
                2,
                256,
                None,
                &[],
            )
            .unwrap();
    }
    assert_eq!(sink.launch_count(), 2);
}
