//! Unit tests for `DFlash2RingKvLayout`, `DFlash2FactoredRope`, `dequantize_ple_w4a16_row`,
//! and `PromptLookupIndex`.

use half::f16;
use xedeek_engine::policy::{
    dequantize_ple_w4a16_row, DFlash2FactoredRope, DFlash2RingKvLayout, PromptLookupIndex,
};

fn eval_rope(rope: &DFlash2FactoredRope, pos: usize, dim: usize) -> (f32, f32) {
    let (lo_idx, hi_idx, stride) = (pos & 1023, pos >> 10, 2 * rope.half_dim);
    let (lb, hb) = (lo_idx * stride + dim, hi_idx * stride + dim);
    let (c_lo, s_lo) = (rope.lo[lb], rope.lo[lb + rope.half_dim]);
    let (c_hi, s_hi) = (rope.hi[hb], rope.hi[hb + rope.half_dim]);
    (c_hi * c_lo - s_hi * s_lo, s_hi * c_lo + c_hi * s_lo)
}

fn check_rope_points(rope: &DFlash2FactoredRope, head_dim: usize, pts: &[(usize, usize)]) {
    for &(pos, dim) in pts {
        let freq = 1.0 / 1_000_000.0f64.powf((2.0 * dim as f64) / head_dim as f64);
        let ang = (pos as f64) * freq;
        let (c, s) = eval_rope(rope, pos, dim);
        assert!((c - ang.cos() as f32).abs() < 1e-5 && (s - ang.sin() as f32).abs() < 1e-5);
    }
}

fn push_seq(idx: &mut PromptLookupIndex, iter: impl IntoIterator<Item = i32>) {
    for t in iter {
        idx.push(t);
    }
}

#[test]
fn dflash2_ring_kv_layout_caps_vram_cleanly() {
    assert_eq!(
        DFlash2RingKvLayout::create(512, 2048).unwrap().kv_ring_cap,
        512
    );
    assert_eq!(
        DFlash2RingKvLayout::create(262_144, 2048)
            .unwrap()
            .kv_ring_cap,
        2048
    );
    assert_eq!(
        DFlash2RingKvLayout::create(1_048_576, 0)
            .unwrap()
            .kv_ring_cap,
        2048
    );
    assert_eq!(
        DFlash2RingKvLayout::create(4096, 1024).unwrap().kv_ring_cap,
        1024
    );
    assert!(DFlash2RingKvLayout::create(0, 2048).is_err());
}

#[test]
fn dflash2_factored_rope_matches_fp64_reference_up_to_1m() {
    assert_eq!(
        (DFlash2FactoredRope::lo_elems(262_144, 128) + DFlash2FactoredRope::hi_elems(262_144, 128))
            * 4,
        640 * 1024
    );
    assert_eq!(
        (DFlash2FactoredRope::lo_elems(1_048_576, 128)
            + DFlash2FactoredRope::hi_elems(1_048_576, 128))
            * 4,
        1024 * 1024
    );
    let rope = DFlash2FactoredRope::build(1_048_577, 1_000_000.0, 128).unwrap();
    assert_eq!((rope.lo_rows, rope.hi_rows), (1024, 1025));
    check_rope_points(
        &rope,
        128,
        &[
            (0, 0),
            (0, 31),
            (1, 0),
            (2047, 0),
            (2048, 0),
            (262_143, 63),
            (262_144, 32),
            (1_048_575, 1),
            (1_048_576, 0),
        ],
    );
    assert!(DFlash2FactoredRope::build(0, 1_000_000.0, 128).is_err());
    assert!(DFlash2FactoredRope::build(16, 1_000_000.0, 3).is_err());
}

#[test]
fn ple_w4a16_dequant_decodes_nibbles_and_validates_bounds() {
    let scale = f16::from_f32(0.25);
    let mut packed = [0u8; 4];
    // Nibbles: [0 (-8), 15 (+7), 8 (0), 5 (-3)] -> scaled by 0.25 => [-2.0, 1.75, 0.0, -0.75].
    packed[0] = 15u8 << 4;
    packed[1] = 8u8 | (5u8 << 4);
    packed[2..4].copy_from_slice(&scale.to_bits().to_le_bytes());

    let mut dst = [0.0f32; 4];
    dequantize_ple_w4a16_row(&packed, &mut dst, 4, 4).unwrap();
    assert_eq!(dst, [-2.0, 1.75, 0.0, -0.75]);

    assert!(dequantize_ple_w4a16_row(&packed[..3], &mut dst, 4, 4).is_err());
    assert!(dequantize_ple_w4a16_row(&packed, &mut dst[..2], 4, 4).is_err());
    assert!(dequantize_ple_w4a16_row(&packed, &mut dst, 3, 2).is_err());
}

#[test]
fn prompt_lookup_index_matches_repeated_8gram_and_buckets_to_7() {
    let mut idx = PromptLookupIndex::new();
    push_seq(&mut idx, 100..120);
    push_seq(&mut idx, 105..=112);
    let mut out = [0i32; 8];
    assert_eq!(idx.match_draft(4, 16, &mut out), 7);
    assert_eq!(&out[..7], &[113, 114, 115, 116, 117, 118, 119]);
    idx.reset();
    assert_eq!(idx.match_draft(4, 16, &mut out), 0);
}
