//! Head-dim=256 GQA/QSA and dense FlashAttention launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hazard::bytes_2d_i32;
use crate::hot_kernels::{HotKernel, GQA256_SPLITS};
use crate::launch_args;
use crate::module::LaunchArgs;
use crate::ops_common::{
    ceil_div, check_gqa_dims, check_grid_u32, check_non_null_ptrs, resolve_gate, SplitKPolicy,
};
use crate::pack::pod_abi::{
    FusedQknormRopeKvwriteParams, Gqa256Params, GqaFlashDecodeParams, GqaSparseDecode256Params,
    GqaUsmSparseDecode256Params, GqaXmxPrefill128Params, QknormPropeKvwriteWithIdxParams,
    QkvBiasRopeKvwrite64Params, QsaIndexerPrepQkParams, QsaIndexerScoreTopkParams, QsaStepBuffer,
};
use crate::{define_args, define_kernel_facade, dispatch_kernel, dispatch_pod, ensure_l0_arg};

/// Paged KV cache quantization mode re-exported from [`xedeek_core::quant::kv_q4::KvQuantMode`].
pub use xedeek_core::quant::kv_q4::KvQuantMode;
/// Attention/GDN output gate activation re-exported from [`xedeek_core::AttnGateType`].
pub use xedeek_core::AttnGateType;

define_args! {
    /// Paged quantized KV cache device pointers shared by attention launchers.
    pub struct PagedKvBufs {
        "Device address of K cache pages." k_pages: u64,
        "Device address of K page quantization scales." k_scales: u64,
        "Device address of V cache pages." v_pages: u64,
        "Device address of V page quantization scales." v_scales: u64,
        "Device address of logical-to-physical page table." page_table: u64,
    }
}

fn indexer_blocks(
    compress: i32,
    budget: i32,
    max_blocks: i32,
    n_toks: i32,
) -> L0Result<(i32, i32)> {
    ensure_l0_arg!(compress > 0 && budget > 0, "qsa_indexer invalid params");
    let n_bid = ceil_div(n_toks, compress);
    Ok((n_bid, if max_blocks > 0 { max_blocks } else { n_bid }))
}

#[inline]
fn opt_ptr(addr: u64) -> Option<u64> {
    (addr != 0).then_some(addr)
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for GQA/QSA and dense FlashAttention kernels.
    AttnKernels
);

impl QkvBiasRopeKvwrite64Params {
    /// Populates derived head/dimension fields at `pos_start` matching `launch_qkv_bias_rope_kvwrite_64`.
    #[inline]
    #[must_use]
    pub const fn finalized_at_pos(&self, pos_start: i32) -> Self {
        let (q_dim, total_heads) = (self.n_heads * 64, self.n_heads + 2 * self.n_kv);
        Self {
            pos_start,
            total_heads,
            qkv_dim: q_dim + 2 * self.n_kv * 64,
            q_dim,
            pad: 0,
            ..*self
        }
    }
}

impl GqaFlashDecodeParams {
    /// Populates derived `M = 1`, `head_dim = 64` decode fields at `pos_start` and returns `(params, split_k)`.
    #[inline]
    #[must_use]
    pub const fn finalized_hd64_decode_at_pos(&self, pos_start: i32) -> (Self, i32) {
        let raw_seq = pos_start + 1;
        let seq_len = if self.kv_cap > 0 && raw_seq > self.kv_cap {
            self.kv_cap
        } else {
            raw_seq
        };
        let win_len = if self.swa_window > 0 && seq_len > self.swa_window {
            self.swa_window
        } else {
            seq_len
        };
        let p = Self {
            m: 1,
            pos_start_imm: pos_start,
            gqa_ratio: self.n_heads / self.n_kv_heads,
            q_dim: self.n_heads * 64,
            inv_sqrt_d: 0.125f32,
            ..*self
        };
        (p, SplitKPolicy::attn_window_sk(win_len))
    }
}

macro_rules! check_kvwrite_params {
    ($op:literal, $p:expr) => {{
        let ok = ($p.q_norm != 0) == ($p.k_norm != 0)
            && ($p.pos_start_dev != 0 || $p.pos_start_imm >= 0);
        ensure_l0_arg!(ok, concat!($op, ": bad qk_norm pair or pos_start"));
        check_non_null_ptrs(
            $op,
            &[$p.qkv, $p.rope_cos, $p.rope_sin, $p.q_out, $p.page_table],
        )?;
        check_non_null_ptrs($op, &[$p.k_pages, $p.k_scales, $p.v_pages, $p.v_scales])?;
    }};
}

impl AttnKernels<'_> {
    /// Launch head_dim=256 Q/K RMSNorm + 25% Partial RoPE + Quantized Paged KV write (`Q8_0`/`Q4_0`/`K8V4`).
    pub fn qknorm_prope_kvwrite<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &FusedQknormRopeKvwriteParams,
        m: i32,
        kv_quant: KvQuantMode,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && p.n_heads > 0 && p.n_kv_heads > 0,
            "qknorm_prope_kvwrite invalid dims: m={m}, n_heads={}, n_kv_heads={}",
            p.n_heads,
            p.n_kv_heads
        );
        check_kvwrite_params!("qknorm_prope_kvwrite", p);
        let has_qk_norm = p.q_norm != 0 && p.k_norm != 0;
        let (total_heads, q_dim, kv_dim) = (
            p.n_heads + 2 * p.n_kv_heads,
            p.n_heads * 256,
            p.n_kv_heads * 256,
        );
        let mut params = *p;
        if !has_qk_norm {
            params.q_norm = 0;
            params.k_norm = 0;
            params.eps = 0.0;
        }
        params.total_heads = total_heads;
        params.qkv_dim = q_dim + 2 * kv_dim;
        params.q_dim = q_dim;
        params.kv_dim = kv_dim;
        params.flags = kv_quant.index() as u32;
        params.pad = 0;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::PropeKvwrite,
            2d((8, 1), (ceil_div(total_heads, 8) as u32, m as u32)), &params, signal, wait
        )
    }

    /// Launch heterogeneous-WG fused `qknorm_prope_kvwrite` + `qsa_indexer_prep_qk` (`4Q x 128`).
    pub fn qknorm_prope_kvwrite_with_idx<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &QknormPropeKvwriteWithIdxParams,
        kv_quant: KvQuantMode,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.n_heads > 0 && p.n_kv_heads > 0 && p.idx_compress > 0 && p.idx_qk_f16 != 0,
            "qknorm_prope_kvwrite_with_idx invalid params: m={}, n_heads={}, n_kv_heads={}, idx_compress={}",
            p.m, p.n_heads, p.n_kv_heads, p.idx_compress
        );
        check_kvwrite_params!("qknorm_prope_kvwrite_with_idx", p);
        let has_qk_norm = p.q_norm != 0 && p.k_norm != 0;
        let (total_heads, q_dim, kv_dim) = (
            p.n_heads + 2 * p.n_kv_heads,
            p.n_heads * 256,
            p.n_kv_heads * 256,
        );
        let head_wgs = ceil_div(total_heads, 8);
        let qkv_wgs = p.m * head_wgs;
        let mut params = *p;
        if !has_qk_norm {
            params.q_norm = 0;
            params.k_norm = 0;
        }
        params.total_heads = total_heads;
        params.qkv_dim = q_dim + 2 * kv_dim;
        params.q_dim = q_dim;
        params.kv_dim = kv_dim;
        params.head_wgs = head_wgs;
        params.qkv_wgs = qkv_wgs;
        params.inv_compress = 1.0f32 / (p.idx_compress as f32);
        params.flags = kv_quant.index() as u32;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::PropeKvwriteWithIdx,
            1d(8, (qkv_wgs + 1) as u32), &params, signal, wait
        )
    }

    /// Launch head_dim=256 GQA FlashDecoding (`SPLIT_KV=32` SLM merge + optional output gate).
    pub fn gqa_decode_256<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Gqa256Params,
        gate_type: AttnGateType,
        kv_quant: KvQuantMode,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_decode_256", p.m, p.n_heads, p.n_kv_heads)?;
        let (has_gate, gate_flags) = resolve_gate(opt_ptr(p.attn_gate), gate_type);
        let mut params = *p;
        if !has_gate {
            params.attn_gate = 0;
        }
        params.gqa_ratio = p.n_heads / p.n_kv_heads;
        params.q_dim = p.n_heads * 256;
        params.q_wg_tiles = 0;
        params.flags = gate_flags;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::Gqa256Decode { kv_idx: kv_quant.index() },
            1d(GQA256_SPLITS, (p.m * p.n_heads) as u32), &params, signal, wait
        )
    }

    /// Required FP32 scratch buffer size (in bytes) for [`Self::gqa_decode_256_split`].
    #[inline]
    pub const fn gqa_decode_256_split_scratch_bytes(m: usize, n_heads: usize) -> usize {
        m * n_heads * 16 * (256 + 2) * std::mem::size_of::<f32>()
    }

    #[inline]
    const fn gqa_split_sub_splits(gqa_ratio: i32, m: i32) -> u32 {
        if gqa_ratio <= 8 && m == 1 {
            8
        } else {
            4
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal shared 2-stage split launcher"
    )]
    fn launch_split_s1_s2<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        hot_s1: HotKernel,
        args_s1: &LaunchArgs,
        split_scratch: u64,
        attn_gate: Option<u64>,
        attn_out: u64,
        gate_type: AttnGateType,
        s1_signal: Option<&Event>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        let gqa_ratio = n_heads / n_kv_heads;
        let sub_splits = Self::gqa_split_sub_splits(gqa_ratio, m);
        let k_s1 = self.0.hot_kernel(hot_s1)?;
        sink.launch_1d(
            k_s1,
            gqa_ratio as u32 * sub_splits,
            (m * n_kv_heads) as u32 * 16,
            args_s1,
            s1_signal,
            wait,
        )?;
        sink.append_barrier()?;
        let (has_gate, gate_flags) = resolve_gate(attn_gate, gate_type);
        let q_bytes = bytes_2d_i32(m, n_heads * 256, 2);
        let sc_bytes =
            Self::gqa_decode_256_split_scratch_bytes(m as usize, n_heads as usize) as u64;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Gqa256DecodeSplitS2,
            1d(8, (m * n_heads * 4) as u32),
            [
                i32: n_heads, i32: m, r_ptr: (split_scratch, sc_bytes), i32: n_heads * 256,
                i32: gate_flags as i32, r_opt: (if has_gate { attn_gate } else { None }, q_bytes),
                w_ptr: (attn_out, q_bytes),
            ],
            signal, &[]
        )
    }

    /// Launch 2-Stage GQA-Grouped Split-KV `head_dim=256` FlashDecoding.
    #[expect(
        clippy::too_many_arguments,
        reason = "split launcher takes params, gate_type, kv_quant, scratch buffer, and dual event sync"
    )]
    pub fn gqa_decode_256_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Gqa256Params,
        gate_type: AttnGateType,
        kv_quant: KvQuantMode,
        split_scratch: u64,
        s1_signal: Option<&Event>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_decode_256_split", p.m, p.n_heads, p.n_kv_heads)?;
        let gqa_ratio = p.n_heads / p.n_kv_heads;
        if gqa_ratio > 16 {
            return self.gqa_decode_256(sink, p, gate_type, kv_quant, signal, wait);
        }
        let sub_splits = Self::gqa_split_sub_splits(gqa_ratio, p.m);
        let mut params_s1 = *p;
        params_s1.attn_gate = 0;
        params_s1.out = split_scratch;
        params_s1.gqa_ratio = gqa_ratio;
        params_s1.q_dim = p.n_heads * 256;
        params_s1.q_wg_tiles = 0;
        params_s1.flags = sub_splits;
        let args_s1 = launch_args![pod_struct: &params_s1];
        self.launch_split_s1_s2(
            sink,
            p.m,
            p.n_heads,
            p.n_kv_heads,
            HotKernel::Gqa256DecodeSplitS1 {
                kv_idx: kv_quant.index(),
            },
            &args_s1,
            split_scratch,
            opt_ptr(p.attn_gate),
            p.out,
            gate_type,
            s1_signal,
            signal,
            wait,
        )
    }

    /// Launch 2-Stage GQA-Grouped Split-KV Sparse `head_dim=256` FlashDecoding.
    #[expect(
        clippy::too_many_arguments,
        reason = "split launcher takes params, gate_type, kv_quant, scratch buffer, and event sync"
    )]
    pub fn gqa_sparse_decode_256_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaSparseDecode256Params,
        gate_type: AttnGateType,
        kv_quant: KvQuantMode,
        split_scratch: u64,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_sparse_decode_256_split", p.m, p.n_heads, p.n_kv_heads)?;
        ensure_l0_arg!(
            p.row_slot_stride > 0,
            "gqa_sparse_decode_256_split invalid stride={}",
            p.row_slot_stride
        );
        let gqa_ratio = p.n_heads / p.n_kv_heads;
        if gqa_ratio > 16 {
            return self.gqa_sparse_decode_256(sink, p, gate_type, kv_quant, signal, wait);
        }
        let sub_splits = Self::gqa_split_sub_splits(gqa_ratio, p.m);
        let mut params_s1 = *p;
        params_s1.attn_gate = 0;
        params_s1.out = split_scratch;
        params_s1.gqa_ratio = gqa_ratio;
        params_s1.q_dim = p.n_heads * 256;
        params_s1.flags = sub_splits;
        params_s1.pad = 0;
        let args_s1 = launch_args![pod_struct: &params_s1];
        self.launch_split_s1_s2(
            sink,
            p.m,
            p.n_heads,
            p.n_kv_heads,
            HotKernel::Gqa256SparseDecodeSplitS1 {
                kv_idx: kv_quant.index(),
            },
            &args_s1,
            split_scratch,
            opt_ptr(p.attn_gate),
            p.out,
            gate_type,
            None,
            signal,
            wait,
        )
    }

    /// Launch 2-Stage GQA-Grouped Split-KV Dual-Source (VRAM + Host USM) Sparse `head_dim=256` FlashDecoding.
    #[expect(
        clippy::too_many_arguments,
        reason = "split launcher takes params, gate_type, kv_quant, scratch buffer, and event sync"
    )]
    pub fn gqa_usm_sparse_decode_256_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaUsmSparseDecode256Params,
        gate_type: AttnGateType,
        kv_quant: KvQuantMode,
        split_scratch: u64,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims(
            "gqa_usm_sparse_decode_256_split",
            p.m,
            p.n_heads,
            p.n_kv_heads,
        )?;
        ensure_l0_arg!(
            p.row_slot_stride > 0 && p.vram_cap_tokens >= 0,
            "gqa_usm_sparse_decode_256_split invalid stride={}, vram_cap={}",
            p.row_slot_stride,
            p.vram_cap_tokens
        );
        let gqa_ratio = p.n_heads / p.n_kv_heads;
        if gqa_ratio > 16 {
            return self.gqa_usm_sparse_decode_256(sink, p, gate_type, kv_quant, signal, wait);
        }
        let sub_splits = Self::gqa_split_sub_splits(gqa_ratio, p.m);
        let mut params_s1 = *p;
        params_s1.attn_gate = 0;
        params_s1.out = split_scratch;
        params_s1.gqa_ratio = gqa_ratio;
        params_s1.q_dim = p.n_heads * 256;
        params_s1.flags = sub_splits;
        let args_s1 = launch_args![pod_struct: &params_s1];
        self.launch_split_s1_s2(
            sink,
            p.m,
            p.n_heads,
            p.n_kv_heads,
            HotKernel::Gqa256UsmSparseDecodeSplitS1 {
                kv_idx: kv_quant.index(),
            },
            &args_s1,
            split_scratch,
            opt_ptr(p.attn_gate),
            p.out,
            gate_type,
            None,
            signal,
            wait,
        )
    }

    /// Launch gather-free indirect Sparse head_dim=256 GQA FlashDecoding.
    pub fn gqa_sparse_decode_256<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaSparseDecode256Params,
        gate_type: AttnGateType,
        kv_quant: KvQuantMode,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_sparse_decode_256", p.m, p.n_heads, p.n_kv_heads)?;
        ensure_l0_arg!(
            p.row_slot_stride > 0,
            "gqa_sparse_decode_256 invalid stride={}",
            p.row_slot_stride
        );
        let (has_gate, gate_flags) = resolve_gate(opt_ptr(p.attn_gate), gate_type);
        let mut params = *p;
        if !has_gate {
            params.attn_gate = 0;
        }
        params.gqa_ratio = p.n_heads / p.n_kv_heads;
        params.q_dim = p.n_heads * 256;
        params.flags = gate_flags;
        params.pad = 0;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::Gqa256SparseDecode { kv_idx: kv_quant.index() },
            1d(GQA256_SPLITS, (p.m * p.n_heads) as u32), &params, signal, wait
        )
    }

    /// Launch gather-free dual-source (VRAM + Host USM) indirect Sparse head_dim=256 GQA FlashDecoding.
    pub fn gqa_usm_sparse_decode_256<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaUsmSparseDecode256Params,
        gate_type: AttnGateType,
        kv_quant: KvQuantMode,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_usm_sparse_decode_256", p.m, p.n_heads, p.n_kv_heads)?;
        ensure_l0_arg!(
            p.row_slot_stride > 0 && p.vram_cap_tokens >= 0,
            "gqa_usm_sparse_decode_256 invalid stride={}, vram_cap={}",
            p.row_slot_stride,
            p.vram_cap_tokens
        );
        let (has_gate, gate_flags) = resolve_gate(opt_ptr(p.attn_gate), gate_type);
        let mut params = *p;
        if !has_gate {
            params.attn_gate = 0;
        }
        params.gqa_ratio = p.n_heads / p.n_kv_heads;
        params.q_dim = p.n_heads * 256;
        params.flags = gate_flags;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::Gqa256UsmSparseDecode { kv_idx: kv_quant.index() },
            1d(GQA256_SPLITS, (p.m * p.n_heads) as u32), &params, signal, wait
        )
    }

    /// Scratch bytes required by [`AttnKernels::gqa_decode_128_split`] (`32` splits × `(2 + 128) * 4 B`).
    #[must_use]
    pub const fn gqa_decode_128_split_scratch_bytes(m: usize, n_heads: usize) -> usize {
        m * n_heads * 32 * (2 + 128) * 4
    }

    /// Launch 2-stage GQA-grouped 32-split `head_dim=128` FlashDecoding (`M == 1` long-context).
    pub fn gqa_decode_128_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaFlashDecodeParams,
        split_scratch: u64,
        kv_quant: KvQuantMode,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_decode_128_split", p.m, p.n_heads, p.n_kv_heads)?;
        let gqa_ratio = p.n_heads / p.n_kv_heads;
        ensure_l0_arg!(
            split_scratch != 0 && (1..=32).contains(&gqa_ratio),
            "gqa_decode_128_split invalid scratch or gqa_ratio={gqa_ratio}"
        );
        let mut s1 = *p;
        s1.attn_out = split_scratch;
        s1.gqa_ratio = gqa_ratio;
        s1.q_dim = p.n_heads * 128;
        s1.inv_sqrt_d = 1.0f32 / (128.0f32).sqrt();
        dispatch_pod!(
            self.0, sink, hot: HotKernel::Gqa128DecodeSplitS1 { kv_idx: kv_quant.index() },
            1d(gqa_ratio as u32, (p.m * p.n_kv_heads * 32) as u32), &s1, None, wait
        )?;
        sink.append_barrier()?;
        let sb = Self::gqa_decode_128_split_scratch_bytes(p.m as usize, p.n_heads as usize) as u64;
        let ob = bytes_2d_i32(p.m, p.n_heads * 128, 2);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Gqa128DecodeSplitS2,
            1d(8, (p.m * p.n_heads * 2) as u32),
            [r_ptr: (split_scratch, sb), w_ptr: (p.attn_out, ob), i32: p.m, i32: p.n_heads],
            signal, &[]
        )
    }

    /// Launch fused QKV bias + full head-dim=64 RoPE + Q8_0 paged/SWA-ring KV cache write.
    pub fn qkv_bias_rope_kvwrite_64<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &QkvBiasRopeKvwrite64Params,
        m: i32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("qkv_bias_rope_kvwrite_64", m, p.n_heads, p.n_kv)?;
        ensure_l0_arg!(
            p.pos_start >= 0,
            "qkv_bias_rope_kvwrite_64 invalid pos_start={}",
            p.pos_start
        );
        let params = p.finalized_at_pos(p.pos_start);
        dispatch_pod!(
            self.0, sink, hot: HotKernel::QkvBiasRopeKvwrite64,
            2d((16, 1), (ceil_div(params.total_heads, 16) as u32, m as u32)),
            &params, signal, wait
        )
    }

    /// Launch `head_dim ∈ {64, 128}` GQA FlashDecoding over paged/ring KV with optional learned sinks.
    ///
    /// Selects `head_dim = 64` (Q8_0 with optional SWA window/ring) when `p.q_dim == p.n_heads * 64`;
    /// otherwise selects `head_dim = 128` (`Q8_0`, `Q4_0`, or `K8V4`).
    pub fn gqa_flash_decoding<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaFlashDecodeParams,
        kv_quant: KvQuantMode,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_flash_decoding", p.m, p.n_heads, p.n_kv_heads)?;
        let is_hd64 = p.q_dim == p.n_heads * 64;
        ensure_l0_arg!(
            !is_hd64 || kv_quant == KvQuantMode::Q8_0,
            "gqa_flash_decoding head_dim=64 requires Q8_0 KV quant (got {kv_quant:?})"
        );
        let head_dim = if is_hd64 { 64 } else { 128 };
        let (gqa_ratio, q_dim, inv_sqrt_d) = (
            p.n_heads / p.n_kv_heads,
            p.n_heads * head_dim,
            1.0f32 / (head_dim as f32).sqrt(),
        );
        // `launch_gqa_flash_decoding_slm<16>` and `launch_gqa_group_flash_decoding<*, 8>` merge
        // across `kMergeThreads = 8` threads (`s = 0..7`). In the precompiled DG2 `.zebin_pack`,
        // IGC omits SWSB RAW dependencies on the short `kv_begin >= kv_end` inactive edge into
        // `attn_out` address formation; when any token has `seq_len <= 28` (`total_blks < 8`),
        // merge threads `s in total_blks..7` take that edge and can store through stale register
        // bits (CCS CAT error). Keep any batch with `min_seq <= 28` (or `hd64` window `< 64`) on `SPLIT_KV = 1`.
        let use_split1 = p.pos_start_dev == 0 && {
            let min_raw = p.pos_start_imm + 1;
            let eff_seq = if p.kv_cap > 0 {
                min_raw.min(p.kv_cap)
            } else {
                min_raw
            };
            if is_hd64 {
                let win_len = if p.swa_window > 0 && eff_seq > p.swa_window {
                    p.swa_window
                } else {
                    eff_seq
                };
                SplitKPolicy::attn_window_sk(win_len) == 1
            } else {
                eff_seq <= 28
            }
        };
        let use_group = !is_hd64
            && !use_split1
            && p.m > 1
            && p.m * p.n_kv_heads >= 32
            && matches!(gqa_ratio, 2 | 4 | 5);
        let total_items = (p.m as u64) * (p.n_heads as u64);
        let kv_idx = kv_quant.index();

        let (key, local, groups) = if use_split1 {
            (
                HotKernel::GqaFlashDecodingSlm {
                    sk16: false,
                    kv_idx,
                },
                16u32,
                check_grid_u32("gqa_flash_decoding", total_items.div_ceil(16))?,
            )
        } else if use_group {
            let gqa_idx = match gqa_ratio {
                2 => 0,
                4 => 1,
                _ => 2,
            };
            (
                HotKernel::GqaGroupFlashDecoding { gqa_idx, kv_idx },
                (gqa_ratio * 8) as u32,
                (p.m * p.n_kv_heads) as u32,
            )
        } else {
            (
                HotKernel::GqaFlashDecodingSlm { sk16: true, kv_idx },
                16u32,
                (p.m * p.n_heads) as u32,
            )
        };
        let mut params = *p;
        params.gqa_ratio = gqa_ratio;
        params.q_dim = q_dim;
        params.inv_sqrt_d = inv_sqrt_d;
        dispatch_pod!(self.0, sink, hot: key, 1d(local, groups), &params, signal, wait)
    }

    /// Launch 64-query SLM-tiled XMX `dpas<8,4>` causal GQA prefill (`head_dim ∈ {64, 128}`, `Q8_0`/`Q4_0`/`K8V4`,
    /// optional SWA window/ring, and optional learned softmax sinks).
    pub fn gqa_xmx_prefill_128<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaXmxPrefill128Params,
        kv_quant: KvQuantMode,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_xmx_prefill_128", p.m, p.n_heads, p.n_kv_heads)?;
        let is_hd64 = p.q_dim == p.n_heads * 64;
        ensure_l0_arg!(
            !is_hd64 || kv_quant == KvQuantMode::Q8_0,
            "gqa_xmx_prefill_128 head_dim=64 requires Q8_0 KV quant (got {kv_quant:?})"
        );
        let head_dim = if is_hd64 { 64 } else { 128 };
        let q_wg_tiles = ceil_div(p.m, 64);
        let mut params = *p;
        params.gqa_ratio = p.n_heads / p.n_kv_heads;
        params.q_dim = p.n_heads * head_dim;
        params.q_wg_tiles = q_wg_tiles;
        params.inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        dispatch_pod!(
            self.0, sink, hot: HotKernel::GqaXmxPrefill128 { kv_idx: kv_quant.index() },
            1d(16, (p.n_heads * q_wg_tiles) as u32), &params, signal, wait
        )
    }

    /// Launch `head_dim == 256` XMX causal GQA FlashAttention prefill (`m > 8`, `Q8_0`/`Q4_0`/`K8V4`).
    pub fn gqa_prefill_256<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &Gqa256Params,
        gate_type: AttnGateType,
        kv_quant: KvQuantMode,
    ) -> L0Result<()> {
        check_gqa_dims("gqa_prefill_256", p.m, p.n_heads, p.n_kv_heads)?;
        let (has_gate, gate_flags) = resolve_gate(opt_ptr(p.attn_gate), gate_type);
        let q_wg_tiles = ceil_div(p.m, 32);
        let mut params = *p;
        if !has_gate {
            params.attn_gate = 0;
        }
        params.pos_start_dev = 0;
        params.gqa_ratio = p.n_heads / p.n_kv_heads;
        params.q_dim = p.n_heads * 256;
        params.q_wg_tiles = q_wg_tiles;
        params.flags = gate_flags;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::Gqa256Prefill { kv_idx: kv_quant.index() },
            1d(16, p.n_heads * q_wg_tiles), &params
        )
    }

    /// Launch `head_dim == 128` fused Q/K RMSNorm + RoPE + paged KV write (`Q8_0`/`Q4_0`/`K8V4`).
    pub fn fused_qknorm_rope_kvwrite<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &FusedQknormRopeKvwriteParams,
        m: i32,
        kv_quant: KvQuantMode,
    ) -> L0Result<()> {
        check_gqa_dims("fused_qknorm_rope_kvwrite", m, p.n_heads, p.n_kv_heads)?;
        check_kvwrite_params!("fused_qknorm_rope_kvwrite", p);
        let has_qk_norm = p.q_norm != 0 && p.k_norm != 0;
        let (total_heads, q_dim, kv_dim) = (
            p.n_heads + 2 * p.n_kv_heads,
            p.n_heads * 128,
            p.n_kv_heads * 128,
        );
        let mut params = *p;
        if !has_qk_norm {
            params.q_norm = 0;
            params.k_norm = 0;
            params.eps = 0.0;
        }
        params.total_heads = total_heads;
        params.qkv_dim = q_dim + 2 * kv_dim;
        params.q_dim = q_dim;
        params.kv_dim = kv_dim;
        params.flags = kv_quant.index() as u32;
        params.pad = 0;
        dispatch_pod!(
            self.0, sink, hot: HotKernel::FusedQknormRopeKvwrite,
            2d((8, 1), (ceil_div(total_heads, 8) as u32, m as u32)), &params
        )
    }

    /// Normalize QSA indexer Q/K and update compressed key cache (`4Q x 128`).
    pub fn qsa_indexer_prep_qk<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &QsaIndexerPrepQkParams,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.compress > 0,
            "qsa_indexer_prep_qk invalid dims: m={}, compress={}",
            p.m,
            p.compress
        );
        let mut params = *p;
        params.k_idx_causal_out = 0;
        params.row_stride = 5 * 128;
        params.inv_compress = 1.0 / (p.compress as f32);
        params.inv_hd = 1.0 / 128.0;
        params.pad = 0;
        dispatch_pod!(self.0, sink, hot: HotKernel::QsaIndexerPrepQk, 1d(5, 1), &params)
    }

    /// Batched `m`-row QSA indexer Q/K normalization + compressed K-cache update (`4Q x 128`).
    pub fn qsa_indexer_prep_qk_batched<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &QsaIndexerPrepQkParams,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.compress > 0,
            "qsa_indexer_prep_qk_batched invalid dims: m={}, compress={}",
            p.m,
            p.compress
        );
        let mut params = *p;
        params.row_stride = 5 * 128;
        params.inv_compress = 1.0 / (p.compress as f32);
        params.inv_hd = 1.0 / 128.0;
        params.pad = 0;
        dispatch_pod!(self.0, sink, hot: HotKernel::QsaIndexerPrepQkBatched, 1d(5, 1), &params)
    }

    /// Score compressed indexer blocks and run 4-pass radix Top-K block selection.
    pub fn qsa_indexer_score_topk<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &QsaIndexerScoreTopkParams,
        max_blocks: i32,
    ) -> L0Result<()> {
        let (n_bid, launch_blocks) =
            indexer_blocks(p.compress, p.budget, max_blocks, p.kv_len_imm)?;
        ensure_l0_arg!(
            launch_blocks > 0 || p.step_buf != 0,
            "qsa_indexer_score_topk: kv_len <= 0"
        );
        let mut params = *p;
        params.k_idx_causal = 0;
        params.pos_start_dev = 0;
        params.m = 1;
        params.pos_start_imm = 0;
        params.n_bid_imm = n_bid;
        params.score_stride = 0;
        params.out_stride = 0;
        params.use_relu = u32::from(p.use_relu != 0);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QsaIndexerScoreTopkStage1, 1d(16, ceil_div(launch_blocks, 16)),
            [pod_struct_raw: &params,
             acc_r: (params.q_idx, 1, "q_idx"), acc_r: (params.k_idx, 1, "k_idx"),
             acc_r: (params.head_weights, 1, "head_weights"),
             acc_r: (params.step_buf, QsaStepBuffer::BYTE_SIZE as u64, "step_buf"),
             acc_w: (params.scores_scratch, 1, "scores_scratch")]
        )?;
        sink.append_barrier()?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QsaIndexerScoreTopkStage2, 1d(32, 1),
            [pod_struct_raw: &params,
             acc_r: (params.scores_scratch, 1, "scores_scratch"),
             acc_rw: (params.step_buf, QsaStepBuffer::BYTE_SIZE as u64, "step_buf"),
             acc_w: (params.out_indices, 1, "out_indices"),
             acc_w: (params.out_count, 4, "out_count")]
        )
    }

    /// Batched `m`-row causal QSA indexer scoring + 4-pass radix Top-K selection.
    pub fn qsa_indexer_score_topk_batched<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &QsaIndexerScoreTopkParams,
        max_blocks: i32,
    ) -> L0Result<()> {
        let (_, lb) = indexer_blocks(p.compress, p.budget, max_blocks, p.pos_start_imm + p.m)?;
        ensure_l0_arg!(
            p.m > 0 && p.out_stride >= p.budget && lb > 0 && p.score_stride >= lb,
            "qsa_indexer_score_topk_batched invalid params"
        );
        let mut params = *p;
        params.step_buf = 0;
        params.kv_len_imm = 0;
        params.n_bid_imm = 0;
        params.use_relu = u32::from(p.use_relu != 0);
        let sc_bytes = bytes_2d_i32(p.m, p.score_stride, 4);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QsaIndexerScoreTopkBatchedStage1, 1d(16, ceil_div(lb, 16)),
            [pod_struct_raw: &params,
             acc_r: (params.q_idx, 1, "q_idx"), acc_r: (params.k_idx, 1, "k_idx"),
             acc_r: (params.k_idx_causal, 1, "k_idx_causal"), acc_r: (params.head_weights, 1, "head_weights"),
             acc_r: (params.pos_start_dev, 4, "pos_start_dev"),
             acc_w: (params.scores_scratch, sc_bytes, "scores_scratch")]
        )?;
        sink.append_barrier()?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QsaIndexerScoreTopkBatchedStage2, 1d(32, p.m),
            [pod_struct_raw: &params,
             acc_r: (params.scores_scratch, sc_bytes, "scores_scratch"),
             acc_r: (params.pos_start_dev, 4, "pos_start_dev"),
             acc_w: (params.out_indices, bytes_2d_i32(p.m, p.out_stride, 4), "out_indices"),
             acc_w: (params.out_count, bytes_2d_i32(p.m, 1, 4), "out_count")]
        )
    }
}
