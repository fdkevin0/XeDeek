//! Quantization packing, unpacking, and reference GEMM/GEMV layouts for Intel Arc A770.
//!
//! Covers:
//! - [`w4a16`]: `W4A16_G128` symmetric 4-bit weights (ESIMD GEMV / XMX DPAS GEMM).
//! - [`w3a16`]: `W3A16_G64` 2+1 split-plane 3-bit weights (`3.250 bpw`).
//! - [`nvfp4`]: `NVFP4_G16` lossless OCP E2M1 + FP8 E4M3 group-16 layout (`4.50 bpp`).
//! - [`mxfp4`]: `MXFP4_G32` lossless OCP E2M1 + UE8M0 group-32 layout (`4.25 bpp`).
//! - [`q8`]: `Q8_0` group-128 linear weights (`lm_head`) and per-row GDN recurrent snapshots.
//! - [`kv_q4`]: `KV_Q4_G32` asymmetric planar 4-bit KV cache (`80 B/head-tok`).

pub mod kv_q4;
pub mod mxfp4;
pub mod nvfp4;
pub mod q8;
pub mod w3a16;
pub mod w4a16;

use half::f16;

/// Converts an `f32` to IEEE-754 binary16 bits using round-to-nearest-even.
///
/// Matches `sycl::half` and the legacy C++ `f32_to_f16_bits` helper bit-for-bit.
///
/// # Example
///
/// ```
/// use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
///
/// let h = f32_to_f16_bits(-7.5);
/// assert_eq!(f16_bits_to_f32(h), -7.5);
/// ```
#[must_use]
#[inline]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    f16::from_f32(v).to_bits()
}

/// Converts IEEE-754 binary16 bits back to `f32`.
#[must_use]
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    f16::from_bits(h).to_f32()
}
