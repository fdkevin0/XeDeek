//! Safe Rust (`#![forbid(unsafe_code)]`) CPU cold-KV FlashDecoding bridge connecting
//! `xedeek-engine` host-resident paged KV buffers and [`ColdBlockStore`] to
//! [`xedeek_cpu::CpuMoeEngine`] and LogSumExp (`LSE`) attention merge.
//!
//! Enables attending directly to host-RAM and NVMe-spilled cold KV pages (`Q8_0`, `Q4_0`,
//! `K8V4`) on CPU without transferring cold pages back across PCIe to VRAM.

use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_cpu::{merge_flash_lse, CpuMoeEngine, CpuMoeError};

pub use xedeek_cpu::{ColdKvFlashResult, KvPageSelection, PagedKvPagesView};

use crate::kv::cold_store::{
    unpack_quad_payload, ColdBlockKey, ColdBlockRequest, ColdBlockStore, ColdPageGeometry,
    PreIoReadPlan,
};
use crate::kv::paged::{kv_page_plane_byte_strides, KvPageLayout};
use crate::kv::KV_PAGE_TOKENS;
use crate::EngineError;

/// Borrowed host-resident paged quantized KV cache for one attention layer matching
/// [`KvPageLayout`] (`[page][kv_head][slot(0..64)][plane_elems]`) for `Q8_0`, `Q4_0`, or `K8V4`.
#[derive(Debug, Clone, Copy)]
pub struct HostPagedKvLayer<'a> {
    /// KV quantization mode (`Q8_0`, `Q4_0`, or `K8V4`).
    pub kv_quant: KvQuantMode,
    /// Number of KV heads per layer.
    pub num_kv_heads: usize,
    /// Attention head dimension (`64`, `128`, or `256`; `Q4_0`/`K8V4` require `128` or `256`).
    pub head_dim: usize,
    /// Number of backing 64-token physical pages covered by the plane slices.
    pub num_pages: usize,
    /// Quantized K-plane bytes.
    pub k_data: &'a [u8],
    /// FP16 K-plane scale/zero bytes (2-byte aligned for `u16` view).
    pub k_scales: &'a [u8],
    /// Quantized V-plane bytes.
    pub v_data: &'a [u8],
    /// FP16 V-plane scale/zero bytes (2-byte aligned for `u16` view).
    pub v_scales: &'a [u8],
}

impl<'a> HostPagedKvLayer<'a> {
    /// Constructs a host layer view from a [`KvPageLayout`] and 4 raw byte planes
    /// `[k_data, k_scales, v_data, v_scales]`.
    #[must_use]
    pub const fn from_layout(layout: &KvPageLayout, planes: [&'a [u8]; 4]) -> Self {
        Self::from_gqa_planes(
            layout.kv_quant,
            layout.num_kv_heads,
            layout.head_dim,
            layout.max_pages,
            planes,
        )
    }

    /// Constructs a host layer view from a [`KvPageLayout`] with typed `u16` scale slices.
    #[must_use]
    pub fn from_layout_u16_scales(
        layout: &KvPageLayout,
        k_data: &'a [u8],
        k_scales: &'a [u16],
        v_data: &'a [u8],
        v_scales: &'a [u16],
    ) -> Self {
        Self::from_gqa_planes(
            layout.kv_quant,
            layout.num_kv_heads,
            layout.head_dim,
            layout.max_pages,
            [
                k_data,
                bytemuck::cast_slice(k_scales),
                v_data,
                bytemuck::cast_slice(v_scales),
            ],
        )
    }

    /// Constructs a host layer view from explicit GQA geometry and 4 raw byte planes
    /// `[k_data, k_scales, v_data, v_scales]`.
    #[must_use]
    pub const fn from_gqa_planes(
        kv_quant: KvQuantMode,
        num_kv_heads: usize,
        head_dim: usize,
        num_pages: usize,
        planes: [&'a [u8]; 4],
    ) -> Self {
        Self {
            kv_quant,
            num_kv_heads,
            head_dim,
            num_pages,
            k_data: planes[0],
            k_scales: planes[1],
            v_data: planes[2],
            v_scales: planes[3],
        }
    }

    /// Validates alignment and buffer lengths and returns a zero-copy [`PagedKvPagesView`]
    /// suitable for [`CpuMoeEngine::eval_cold_kv_flash_decode`].
    pub fn as_flash_view(&self) -> Result<PagedKvPagesView<'a>, EngineError> {
        validate_gqa_flash_geometry(self.kv_quant, self.num_kv_heads, self.head_dim)?;
        let strides = kv_page_plane_byte_strides(self.kv_quant, self.num_kv_heads, self.head_dim);
        let expected = [
            checked_plane_bytes(strides[0], self.num_pages)?,
            checked_plane_bytes(strides[1], self.num_pages)?,
            checked_plane_bytes(strides[2], self.num_pages)?,
            checked_plane_bytes(strides[3], self.num_pages)?,
        ];
        check_byte_len("k_data", expected[0], self.k_data.len())?;
        check_byte_len("v_data", expected[2], self.v_data.len())?;
        let k_scales = cast_scales_u16(self.k_scales, expected[1], "k_scales")?;
        let v_scales = cast_scales_u16(self.v_scales, expected[3], "v_scales")?;
        let view = PagedKvPagesView {
            kv_quant: self.kv_quant,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            num_pages: self.num_pages,
            k_data: &self.k_data[..expected[0]],
            k_scales,
            v_data: &self.v_data[..expected[2]],
            v_scales,
        };
        view.validate()?;
        Ok(view)
    }

    /// Evaluates CPU cold-KV FlashDecoding over `pages` directly from these host-resident planes.
    pub fn eval_cold_attention(
        &self,
        cpu: &CpuMoeEngine,
        q_f32: &[f32],
        num_q_heads: usize,
        scale: f32,
        pages: &[KvPageSelection],
    ) -> Result<ColdKvFlashResult, EngineError> {
        let view = self.as_flash_view()?;
        Ok(cpu.eval_cold_kv_flash_decode(q_f32, num_q_heads, scale, &view, pages)?)
    }
}

/// Fetches deduplicated cold GQA KV pages from `store`, unpacks all 4 planes into contiguous
/// host scratch memory, and evaluates CPU FlashDecoding via [`CpuMoeEngine::eval_cold_kv_flash_decode`].
///
/// Cold pages are attended directly on CPU without transferring them back to VRAM. When `pages`
/// is empty (or every entry has `valid_tokens == 0`), performs zero disk I/O and returns zeroed
/// outputs with `-inf` LSE per query head for clean hot-only fallback merge.
pub fn eval_cold_block_store_attention(
    store: &mut ColdBlockStore,
    geometry: ColdPageGeometry,
    cpu: &CpuMoeEngine,
    q_f32: &[f32],
    num_q_heads: usize,
    scale: f32,
    pages: &[(ColdBlockKey, usize)],
) -> Result<ColdKvFlashResult, EngineError> {
    let ColdPageGeometry::Gqa {
        kv_quant,
        num_kv_heads,
        head_dim,
    } = geometry
    else {
        return Err(EngineError::InvalidKvPlan(
            "eval_cold_block_store_attention requires ColdPageGeometry::Gqa",
        ));
    };
    validate_gqa_flash_geometry(kv_quant, num_kv_heads, head_dim)?;
    let (expected_payload_bytes, _) = geometry.validate()?;
    if store.payload_bytes() != expected_payload_bytes {
        return Err(EngineError::InvalidKvPlan(
            "ColdBlockStore payload bytes do not match ColdPageGeometry::Gqa",
        ));
    }
    validate_query_and_pages(q_f32, num_q_heads, num_kv_heads, head_dim, scale, pages)?;

    let requests: Vec<ColdBlockRequest> = pages
        .iter()
        .filter(|&&(_, valid)| valid > 0)
        .map(|&(key, _)| store.make_request(0, key))
        .collect();
    if requests.is_empty() {
        let empty = PagedKvPagesView {
            kv_quant,
            num_kv_heads,
            head_dim,
            num_pages: 0,
            k_data: &[],
            k_scales: &[],
            v_data: &[],
            v_scales: &[],
        };
        return Ok(cpu.eval_cold_kv_flash_decode(q_f32, num_q_heads, scale, &empty, &[])?);
    }

    let plan = PreIoReadPlan::build(&requests, |_| false);
    let fetched = store.fetch_plan(&plan)?;
    // Confirm the store itself uses GQA geometry before unpacking into typed flash planes.
    let _ = store.unpack_gqa_planes(&fetched[0])?;

    let strides = kv_page_plane_byte_strides(kv_quant, num_kv_heads, head_dim);
    let unique_pages = fetched.len();
    let mut k_data = vec![0u8; checked_plane_bytes(strides[0], unique_pages)?];
    let mut k_scales = vec![0u16; checked_plane_bytes(strides[1] / 2, unique_pages)?];
    let mut v_data = vec![0u8; checked_plane_bytes(strides[2], unique_pages)?];
    let mut v_scales = vec![0u16; checked_plane_bytes(strides[3] / 2, unique_pages)?];
    {
        let mut dst = [
            k_data.as_mut_slice(),
            bytemuck::cast_slice_mut(&mut k_scales),
            v_data.as_mut_slice(),
            bytemuck::cast_slice_mut(&mut v_scales),
        ];
        for (slot, payload) in fetched.iter().enumerate() {
            if payload.len() != expected_payload_bytes {
                return Err(EngineError::InvalidKvPlan(
                    "fetched cold block payload size mismatch",
                ));
            }
            unpack_quad_payload(payload, strides, slot, &mut dst);
        }
    }

    let slot_indices: Vec<usize> = (0..unique_pages).collect();
    let resolved = plan.resolve_for_requester(0, &slot_indices);
    let selections: Vec<KvPageSelection> = pages
        .iter()
        .filter(|&&(_, valid)| valid > 0)
        .zip(&resolved)
        .map(|(&(_, valid), &(_, slot))| match slot {
            Some(&s) => KvPageSelection::partial(s, valid),
            None => KvPageSelection::partial(0, 0),
        })
        .collect();
    let view = PagedKvPagesView {
        kv_quant,
        num_kv_heads,
        head_dim,
        num_pages: unique_pages,
        k_data: &k_data,
        k_scales: &k_scales,
        v_data: &v_data,
        v_scales: &v_scales,
    };
    Ok(cpu.eval_cold_kv_flash_decode(q_f32, num_q_heads, scale, &view, &selections)?)
}

/// Numerically stable LogSumExp (`LSE`) merge combining GPU hot-KV partial attention
/// `(o_gpu, lse_gpu)` with CPU cold-KV partial attention `(o_cpu, lse_cpu)`.
///
/// Properly handles `-inf` / empty-branch LSE values without NaN or catastrophic cancellation,
/// preserving the non-empty branch when the other branch attended to zero tokens.
pub fn merge_hot_and_cold_attention(
    o_gpu: &[f32],
    lse_gpu: &[f32],
    o_cpu: &[f32],
    lse_cpu: &[f32],
    head_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    let num_heads = lse_gpu.len();
    if lse_cpu.len() != num_heads {
        return Err(EngineError::CpuMoe(CpuMoeError::BufferLengthMismatch {
            what: "lse_cpu",
            expected: num_heads,
            actual: lse_cpu.len(),
        }));
    }
    let o_len = num_heads.checked_mul(head_dim).ok_or(EngineError::CpuMoe(
        CpuMoeError::InvalidArgument("num_heads * head_dim overflow"),
    ))?;
    let mut o_out = vec![0.0f32; o_len];
    let mut lse_out = vec![f32::NEG_INFINITY; num_heads];
    merge_flash_lse(
        o_gpu,
        lse_gpu,
        o_cpu,
        lse_cpu,
        head_dim,
        &mut o_out,
        &mut lse_out,
    )?;
    Ok((o_out, lse_out))
}

fn validate_gqa_flash_geometry(
    kv_quant: KvQuantMode,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<(), EngineError> {
    if num_kv_heads == 0 {
        return Err(EngineError::InvalidKvPlan("num_kv_heads must be > 0"));
    }
    if !matches!(
        head_dim,
        64 | KvQ4G32Spec::HEAD_DIM | KvQ4G32Spec::HEAD_DIM_256
    ) {
        return Err(EngineError::InvalidKvPlan(
            "cold KV FlashDecoding requires head_dim 64, 128, or 256",
        ));
    }
    if kv_quant != KvQuantMode::Q8_0 && head_dim == 64 {
        return Err(EngineError::InvalidKvPlan(
            "KV Q4_0 and K8V4 require head_dim == 128 or 256",
        ));
    }
    Ok(())
}

fn validate_query_and_pages(
    q_f32: &[f32],
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    pages: &[(ColdBlockKey, usize)],
) -> Result<(), EngineError> {
    if num_q_heads == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(EngineError::CpuMoe(CpuMoeError::InvalidShape(
            "num_q_heads must be a positive multiple of num_kv_heads",
        )));
    }
    if !scale.is_finite() {
        return Err(EngineError::CpuMoe(CpuMoeError::InvalidArgument(
            "attention scale must be finite",
        )));
    }
    let q_elems = num_q_heads
        .checked_mul(head_dim)
        .ok_or(EngineError::CpuMoe(CpuMoeError::InvalidArgument(
            "num_q_heads * head_dim overflow",
        )))?;
    check_byte_len("q_f32", q_elems, q_f32.len())?;
    if pages.iter().any(|&(_, valid)| valid > KV_PAGE_TOKENS) {
        return Err(EngineError::CpuMoe(CpuMoeError::InvalidArgument(
            "KvPageSelection::valid_tokens exceeds 64",
        )));
    }
    Ok(())
}

fn checked_plane_bytes(per_page: usize, num_pages: usize) -> Result<usize, EngineError> {
    per_page
        .checked_mul(num_pages)
        .ok_or(EngineError::InvalidKvPlan("KV plane byte count overflow"))
}

fn check_byte_len(what: &'static str, expected: usize, actual: usize) -> Result<(), EngineError> {
    if actual < expected {
        return Err(EngineError::CpuMoe(CpuMoeError::BufferLengthMismatch {
            what,
            expected,
            actual,
        }));
    }
    Ok(())
}

fn cast_scales_u16<'a>(
    bytes: &'a [u8],
    expected_bytes: usize,
    what: &'static str,
) -> Result<&'a [u16], EngineError> {
    check_byte_len(what, expected_bytes, bytes.len())?;
    if expected_bytes == 0 {
        return Ok(&[]);
    }
    bytemuck::try_cast_slice::<u8, u16>(&bytes[..expected_bytes]).map_err(|_| {
        EngineError::InvalidKvPlan("KV scale plane must be 2-byte aligned with even byte length")
    })
}

#[cfg(test)]
mod tests {
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use tempfile::tempdir;
    use xedeek_core::quant::f16_bits_to_f32;
    use xedeek_core::ModelConfig;
    use xedeek_cpu::quantize_kv_head_token;

    use super::*;

    struct OwnedHostKv {
        layout: KvPageLayout,
        k_data: Vec<u8>,
        k_scales: Vec<u16>,
        v_data: Vec<u8>,
        v_scales: Vec<u16>,
        k_deq: Vec<f64>,
        v_deq: Vec<f64>,
    }

    impl OwnedHostKv {
        fn as_u16_layer(&self) -> HostPagedKvLayer<'_> {
            HostPagedKvLayer::from_layout_u16_scales(
                &self.layout,
                &self.k_data,
                &self.k_scales,
                &self.v_data,
                &self.v_scales,
            )
        }

        fn as_byte_layer(&self) -> HostPagedKvLayer<'_> {
            HostPagedKvLayer::from_layout(
                &self.layout,
                [
                    &self.k_data,
                    bytemuck::cast_slice(&self.k_scales),
                    &self.v_data,
                    bytemuck::cast_slice(&self.v_scales),
                ],
            )
        }

        fn page_byte_planes(&self, page_id: usize) -> [&[u8]; 4] {
            let strides = kv_page_plane_byte_strides(
                self.layout.kv_quant,
                self.layout.num_kv_heads,
                self.layout.head_dim,
            );
            let k_s_bytes: &[u8] = bytemuck::cast_slice(&self.k_scales);
            let v_s_bytes: &[u8] = bytemuck::cast_slice(&self.v_scales);
            [
                &self.k_data[page_id * strides[0]..(page_id + 1) * strides[0]],
                &k_s_bytes[page_id * strides[1]..(page_id + 1) * strides[1]],
                &self.v_data[page_id * strides[2]..(page_id + 1) * strides[2]],
                &v_s_bytes[page_id * strides[3]..(page_id + 1) * strides[3]],
            ]
        }
    }

    fn make_layout(
        kv_quant: KvQuantMode,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        num_pages: usize,
    ) -> KvPageLayout {
        let mut cfg = ModelConfig::qwen4_35b_a3b();
        cfg.num_attention_heads = num_q_heads as u32;
        cfg.num_key_value_heads = num_kv_heads as u32;
        cfg.head_dim = head_dim as u32;
        KvPageLayout::plan_with_layers(&cfg, 1, num_pages * KV_PAGE_TOKENS, kv_quant).unwrap()
    }

    fn dequant_head_token_f64(
        is_q4: bool,
        head_dim: usize,
        data: &[u8],
        scales: &[u16],
        dst: &mut [f64],
    ) {
        if !is_q4 {
            let s = f64::from(f16_bits_to_f32(scales[0]));
            for d in 0..head_dim {
                dst[d] = f64::from(data[d] as i8) * s;
            }
            return;
        }
        let blocks = head_dim / KvQ4G32Spec::HEAD_DIM;
        for blk in 0..blocks {
            let bytes = &data[blk * 64..(blk + 1) * 64];
            let sz = &scales[blk * 8..(blk + 1) * 8];
            let s: [f64; 4] = std::array::from_fn(|g| f64::from(f16_bits_to_f32(sz[g])));
            let z: [f64; 4] = std::array::from_fn(|g| f64::from(f16_bits_to_f32(sz[4 + g])));
            let out_b = &mut dst[blk * 128..(blk + 1) * 128];
            for i in 0..32 {
                let (b0, b1) = (bytes[i], bytes[32 + i]);
                out_b[i] = f64::from(b0 & 0x0F).mul_add(s[0], z[0]);
                out_b[32 + i] = f64::from(b1 & 0x0F).mul_add(s[1], z[1]);
                out_b[64 + i] = f64::from(b0 >> 4).mul_add(s[2], z[2]);
                out_b[96 + i] = f64::from(b1 >> 4).mul_add(s[3], z[3]);
            }
        }
    }

    fn build_synthetic_kv(
        kv_quant: KvQuantMode,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        num_pages: usize,
        seed: u64,
    ) -> (OwnedHostKv, Vec<f32>) {
        let layout = make_layout(kv_quant, num_q_heads, num_kv_heads, head_dim, num_pages);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let q: Vec<f32> = (0..num_q_heads * head_dim)
            .map(|_| rng.random_range(-1.25f32..1.25f32))
            .collect();
        let total_ht = num_pages * num_kv_heads * KV_PAGE_TOKENS;
        let mut k_data = vec![0u8; layout.data_bytes_per_layer];
        let mut k_scales = vec![0u16; layout.scale_elems_per_layer];
        let mut v_data = vec![0u8; layout.v_data_bytes_per_layer];
        let mut v_scales = vec![0u16; layout.v_scale_elems_per_layer];
        let mut k_deq = vec![0.0f64; total_ht * head_dim];
        let mut v_deq = vec![0.0f64; total_ht * head_dim];
        let mut tmp_k = vec![0.0f32; head_dim];
        let mut tmp_v = vec![0.0f32; head_dim];

        for ht in 0..total_ht {
            for d in 0..head_dim {
                tmp_k[d] = rng.random_range(-1.5f32..1.5f32);
                tmp_v[d] = rng.random_range(-1.5f32..1.5f32);
            }
            let kd =
                &mut k_data[ht * layout.data_bytes_per_ht..(ht + 1) * layout.data_bytes_per_ht];
            let ks = &mut k_scales
                [ht * layout.scale_halves_per_ht..(ht + 1) * layout.scale_halves_per_ht];
            quantize_kv_head_token(kv_quant.k_is_q4(), &tmp_k, kd, ks).unwrap();
            dequant_head_token_f64(
                kv_quant.k_is_q4(),
                head_dim,
                kd,
                ks,
                &mut k_deq[ht * head_dim..(ht + 1) * head_dim],
            );

            let vd =
                &mut v_data[ht * layout.v_data_bytes_per_ht..(ht + 1) * layout.v_data_bytes_per_ht];
            let vs = &mut v_scales
                [ht * layout.v_scale_halves_per_ht..(ht + 1) * layout.v_scale_halves_per_ht];
            quantize_kv_head_token(kv_quant.v_is_q4(), &tmp_v, vd, vs).unwrap();
            dequant_head_token_f64(
                kv_quant.v_is_q4(),
                head_dim,
                vd,
                vs,
                &mut v_deq[ht * head_dim..(ht + 1) * head_dim],
            );
        }
        (
            OwnedHostKv {
                layout,
                k_data,
                k_scales,
                v_data,
                v_scales,
                k_deq,
                v_deq,
            },
            q,
        )
    }

    fn ref_attention_f64(
        kv: &OwnedHostKv,
        q_f32: &[f32],
        num_q_heads: usize,
        scale: f32,
        pages: &[KvPageSelection],
    ) -> (Vec<f32>, Vec<f32>) {
        let d = kv.layout.head_dim;
        let gqa = num_q_heads / kv.layout.num_kv_heads;
        let mut o_ref = vec![0.0f32; num_q_heads * d];
        let mut lse_ref = vec![f32::NEG_INFINITY; num_q_heads];
        let scale64 = f64::from(scale);

        for qh in 0..num_q_heads {
            let kvh = qh / gqa;
            let qv = &q_f32[qh * d..(qh + 1) * d];
            let mut logits = Vec::new();
            let mut slots = Vec::new();
            for sel in pages {
                for slot in 0..sel.valid_tokens {
                    let ht = kv.layout.head_token_index(sel.page_id, kvh, slot);
                    let kv_row = &kv.k_deq[ht * d..(ht + 1) * d];
                    let dot: f64 = qv.iter().zip(kv_row).map(|(&a, &b)| f64::from(a) * b).sum();
                    logits.push(dot * scale64);
                    slots.push(ht);
                }
            }
            if logits.is_empty() {
                continue;
            }
            let max_s = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = logits.iter().map(|&s| (s - max_s).exp()).collect();
            let denom: f64 = weights.iter().sum();
            lse_ref[qh] = (max_s + denom.ln()) as f32;
            let mut acc = vec![0.0f64; d];
            for (&w, &ht) in weights.iter().zip(&slots) {
                let p = w / denom;
                let vv = &kv.v_deq[ht * d..(ht + 1) * d];
                for i in 0..d {
                    acc[i] = vv[i].mul_add(p, acc[i]);
                }
            }
            for i in 0..d {
                o_ref[qh * d + i] = acc[i] as f32;
            }
        }
        (o_ref, lse_ref)
    }

    fn cos_sim_and_max_abs_err(actual: &[f32], expected: &[f32]) -> (f64, f32) {
        assert_eq!(actual.len(), expected.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        let mut max_err = 0.0f32;
        for (&a, &b) in actual.iter().zip(expected) {
            let (af, bf) = (f64::from(a), f64::from(b));
            dot += af * bf;
            na += af * af;
            nb += bf * bf;
            max_err = max_err.max((a - b).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        (cos, max_err)
    }

    fn write_all_pages_to_store(store: &mut ColdBlockStore, kv: &OwnedHostKv, layer: u16) {
        for p in 0..kv.layout.max_pages {
            let key = ColdBlockKey::new(layer, 0, p as u32);
            store.write_gqa_page(key, kv.page_byte_planes(p)).unwrap();
        }
    }

    fn all_zero_and_neg_inf(res: &ColdKvFlashResult) -> bool {
        res.o_partial.iter().all(|&v| v == 0.0)
            && res
                .lse
                .iter()
                .all(|&v| v.is_infinite() && v.is_sign_negative())
    }

    #[test]
    fn host_paged_kv_k8v4_d128_and_lse_merge_match_fp64_reference() {
        let cpu = CpuMoeEngine::new(2);
        let (kv, q) = build_synthetic_kv(KvQuantMode::K8V4, 8, 2, 128, 5, 0xA11C_E128);
        let scale = 1.0f32 / (128.0f32).sqrt();
        let hot_pages = [KvPageSelection::full(0), KvPageSelection::partial(4, 29)];
        let cold_pages = [
            KvPageSelection::full(1),
            KvPageSelection::full(2),
            KvPageSelection::full(3),
        ];
        let all_pages = [
            hot_pages[0],
            cold_pages[0],
            cold_pages[1],
            cold_pages[2],
            hot_pages[1],
        ];

        let hot = kv
            .as_u16_layer()
            .eval_cold_attention(&cpu, &q, 8, scale, &hot_pages)
            .unwrap();
        let cold = kv
            .as_byte_layer()
            .eval_cold_attention(&cpu, &q, 8, scale, &cold_pages)
            .unwrap();
        let (o_merged, lse_merged) =
            merge_hot_and_cold_attention(&hot.o_partial, &hot.lse, &cold.o_partial, &cold.lse, 128)
                .unwrap();
        let (o_ref, lse_ref) = ref_attention_f64(&kv, &q, 8, scale, &all_pages);

        let (cos_o, max_err_o) = cos_sim_and_max_abs_err(&o_merged, &o_ref);
        let (_, max_err_lse) = cos_sim_and_max_abs_err(&lse_merged, &lse_ref);
        assert!(cos_o >= 0.9999, "K8V4 d=128 cos_sim too low: {cos_o}");
        assert!(
            max_err_o < 2e-3,
            "K8V4 d=128 max_abs_err too high: {max_err_o}"
        );
        assert!(
            max_err_lse < 2e-3,
            "K8V4 d=128 max_lse_err too high: {max_err_lse}"
        );
    }

    #[test]
    fn host_paged_kv_q8_d256_and_lse_merge_match_fp64_reference() {
        let cpu = CpuMoeEngine::new(2);
        let (kv, q) = build_synthetic_kv(KvQuantMode::Q8_0, 16, 2, 256, 4, 0xB0B0_0256);
        let scale = 1.0f32 / (256.0f32).sqrt();
        let hot_pages = [KvPageSelection::full(0), KvPageSelection::partial(3, 19)];
        let cold_pages = [KvPageSelection::full(1), KvPageSelection::full(2)];
        let all_pages = [hot_pages[0], cold_pages[0], cold_pages[1], hot_pages[1]];

        let hot = kv
            .as_byte_layer()
            .eval_cold_attention(&cpu, &q, 16, scale, &hot_pages)
            .unwrap();
        let cold = kv
            .as_u16_layer()
            .eval_cold_attention(&cpu, &q, 16, scale, &cold_pages)
            .unwrap();
        let (o_merged, lse_merged) =
            merge_hot_and_cold_attention(&hot.o_partial, &hot.lse, &cold.o_partial, &cold.lse, 256)
                .unwrap();
        let (o_ref, lse_ref) = ref_attention_f64(&kv, &q, 16, scale, &all_pages);

        let (cos_o, max_err_o) = cos_sim_and_max_abs_err(&o_merged, &o_ref);
        let (_, max_err_lse) = cos_sim_and_max_abs_err(&lse_merged, &lse_ref);
        assert!(cos_o >= 0.9999, "Q8_0 d=256 cos_sim too low: {cos_o}");
        assert!(
            max_err_o < 2e-3,
            "Q8_0 d=256 max_abs_err too high: {max_err_o}"
        );
        assert!(
            max_err_lse < 2e-3,
            "Q8_0 d=256 max_lse_err too high: {max_err_lse}"
        );
    }

    #[test]
    fn host_paged_kv_q4_d128_matches_fp64_reference() {
        let cpu = CpuMoeEngine::new(2);
        let (kv, q) = build_synthetic_kv(KvQuantMode::Q4_0, 4, 2, 128, 3, 0xC412_8000);
        let scale = 1.0f32 / (128.0f32).sqrt();
        let pages = [
            KvPageSelection::full(0),
            KvPageSelection::full(1),
            KvPageSelection::partial(2, 41),
        ];

        let res = kv
            .as_byte_layer()
            .eval_cold_attention(&cpu, &q, 4, scale, &pages)
            .unwrap();
        let (o_ref, lse_ref) = ref_attention_f64(&kv, &q, 4, scale, &pages);

        let (cos_o, max_err_o) = cos_sim_and_max_abs_err(&res.o_partial, &o_ref);
        let (_, max_err_lse) = cos_sim_and_max_abs_err(&res.lse, &lse_ref);
        assert!(cos_o >= 0.9999, "Q4_0 d=128 cos_sim too low: {cos_o}");
        assert!(
            max_err_o < 2e-3,
            "Q4_0 d=128 max_abs_err too high: {max_err_o}"
        );
        assert!(
            max_err_lse < 2e-3,
            "Q4_0 d=128 max_lse_err too high: {max_err_lse}"
        );
    }

    #[test]
    fn cold_block_store_attention_matches_direct_host_and_empty_fallback() {
        let cpu = CpuMoeEngine::new(2);
        let dir = tempdir().unwrap();
        let geom = ColdPageGeometry::Gqa {
            kv_quant: KvQuantMode::K8V4,
            num_kv_heads: 2,
            head_dim: 128,
        };
        let mut store = ColdBlockStore::new_temp(dir.path(), geom, 8).unwrap();
        let (kv, q) = build_synthetic_kv(KvQuantMode::K8V4, 8, 2, 128, 4, 0xD05E_C01D);
        write_all_pages_to_store(&mut store, &kv, 3);
        let scale = 1.0f32 / (128.0f32).sqrt();

        // Include a duplicate block key plus a partial tail page to verify PreIoReadPlan dedup.
        let cold_keys = [
            (ColdBlockKey::new(3, 0, 2), KV_PAGE_TOKENS),
            (ColdBlockKey::new(3, 0, 0), 37),
            (ColdBlockKey::new(3, 0, 2), KV_PAGE_TOKENS),
        ];
        let direct_pages = [
            KvPageSelection::full(2),
            KvPageSelection::partial(0, 37),
            KvPageSelection::full(2),
        ];
        let from_store =
            eval_cold_block_store_attention(&mut store, geom, &cpu, &q, 8, scale, &cold_keys)
                .unwrap();
        let direct = kv
            .as_u16_layer()
            .eval_cold_attention(&cpu, &q, 8, scale, &direct_pages)
            .unwrap();

        assert_eq!(store.stats().dedup_saved, 1);
        assert_eq!(store.stats().pages_read, 2);
        let (_, max_o_diff) = cos_sim_and_max_abs_err(&from_store.o_partial, &direct.o_partial);
        let (_, max_lse_diff) = cos_sim_and_max_abs_err(&from_store.lse, &direct.lse);
        assert!(max_o_diff < 1e-6, "store vs direct O diff: {max_o_diff}");
        assert!(
            max_lse_diff < 1e-6,
            "store vs direct LSE diff: {max_lse_diff}"
        );

        // Empty selection must perform zero disk reads, emit -inf LSE, and preserve hot-only merge.
        let empty =
            eval_cold_block_store_attention(&mut store, geom, &cpu, &q, 8, scale, &[]).unwrap();
        assert_eq!(store.stats().pages_read, 2);
        assert!(all_zero_and_neg_inf(&empty));

        let hot = kv
            .as_u16_layer()
            .eval_cold_attention(&cpu, &q, 8, scale, &[KvPageSelection::full(1)])
            .unwrap();
        let (o_fallback, lse_fallback) = merge_hot_and_cold_attention(
            &hot.o_partial,
            &hot.lse,
            &empty.o_partial,
            &empty.lse,
            128,
        )
        .unwrap();
        assert_eq!(o_fallback, hot.o_partial);
        assert_eq!(lse_fallback, hot.lse);
    }

    #[test]
    fn cpu_flash_rejects_misaligned_scales_invalid_geometry_and_mismatched_lse() {
        let layout = make_layout(KvQuantMode::K8V4, 8, 2, 128, 1);
        let k_data = vec![0u8; layout.data_bytes_per_layer];
        let v_data = vec![0u8; layout.v_data_bytes_per_layer];
        let k_scales_padded = vec![0u8; layout.scale_elems_per_layer * 2 + 2];
        let v_scales = vec![0u16; layout.v_scale_elems_per_layer];

        let misaligned = HostPagedKvLayer::from_layout(
            &layout,
            [
                &k_data,
                &k_scales_padded[1..=(layout.scale_elems_per_layer * 2)],
                &v_data,
                bytemuck::cast_slice(&v_scales),
            ],
        );
        assert!(misaligned.as_flash_view().is_err());

        let truncated = HostPagedKvLayer::from_layout(
            &layout,
            [
                &k_data[..layout.data_bytes_per_layer - 1],
                &k_scales_padded[..layout.scale_elems_per_layer * 2],
                &v_data,
                bytemuck::cast_slice(&v_scales),
            ],
        );
        assert!(truncated.as_flash_view().is_err());

        let cpu = CpuMoeEngine::new(1);
        let dir = tempdir().unwrap();
        let mut mla_store =
            ColdBlockStore::new_temp(dir.path(), ColdPageGeometry::MlaAbsorbed, 4).unwrap();
        let q = vec![0.0f32; 8 * 128];
        assert!(eval_cold_block_store_attention(
            &mut mla_store,
            ColdPageGeometry::MlaAbsorbed,
            &cpu,
            &q,
            8,
            0.1,
            &[],
        )
        .is_err());

        assert!(merge_hot_and_cold_attention(&[0.0; 4], &[0.0; 2], &[0.0; 2], &[0.0], 2).is_err());
    }
}
