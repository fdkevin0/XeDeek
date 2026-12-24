//! Head-dim=256 GQA/QSA and dense FlashAttention launchers.

use crate::catalog::ComputeSink;
use crate::error::L0Result;
use crate::event::Event;
use crate::hot_kernels::{HotKernel, GQA256_SPLITS};
use crate::launch_args;
use crate::module::LaunchArgs;
use crate::ops_common::{ceil_div, check_gqa_dims, check_grid_u32, resolve_gate};
use crate::pack::pod_abi::{
    GqaFlashDecodeParams, GqaSparseDecode256Params, QsaIndexerScoreTopkParams,
};
use crate::{define_args, define_kernel_facade, dispatch_kernel, ensure_l0_arg};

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

    /// Typed arguments for [`AttnKernels::qknorm_prope_kvwrite`].
    pub struct QknormPropeKvwriteArgs {
        "Packed QKV input `[m, q_dim + 2 * kv_dim]` FP16." qkv: u64,
        "Optional Q RMSNorm weight `[256]` FP16." q_norm: Option<u64>,
        "Optional K RMSNorm weight `[256]` FP16." k_norm: Option<u64>,
        "RoPE cosine table." rope_cos: u64,
        "RoPE sine table." rope_sin: u64,
        "Rotated Q output `[m, n_heads * 256]` FP16." q_out: u64,
        "Paged KV cache buffers." kv: PagedKvBufs,
        "Batch token count (`m > 0`)." m: i32,
        "Immediate starting token position." pos_start_imm: i32,
        "Optional device-side starting position override." pos_start_dev: Option<u64>,
        "Query head count." n_heads: i32,
        "KV head count." n_kv_heads: i32,
        "RMSNorm epsilon." eps: f32,
    }

    /// Extra QSA indexer prep arguments for [`AttnKernels::qknorm_prope_kvwrite_with_idx`].
    pub struct QsaIdxPrepArgs {
        "Input indexer QK FP16 buffer." idx_qk_f16: u64,
        "Optional indexer Q RMSNorm weight." idx_q_norm: Option<u64>,
        "Optional indexer K RMSNorm weight." idx_k_norm: Option<u64>,
        "Optional indexer Q output buffer." q_idx_out: Option<u64>,
        "Optional indexer K cache buffer." k_idx_cache: Option<u64>,
        "Indexer compression factor (`> 0`)." idx_compress: i32,
    }

    /// Typed arguments for [`AttnKernels::gqa_decode_256`] and [`AttnKernels::gqa_decode_256_split`].
    pub struct GqaDecode256Args {
        "Rotated Q input `[m, n_heads * 256]` FP16." q_rot: u64,
        "Optional attention output gate tensor." attn_gate: Option<u64>,
        "Paged KV cache buffers." kv: PagedKvBufs,
        "Attention output `[m, n_heads * 256]` FP16." attn_out: u64,
        "Token count (`m > 0`)." m: i32,
        "Immediate starting position." pos_start_imm: i32,
        "Optional device-side starting position override." pos_start_dev: Option<u64>,
        "Query head count." n_heads: i32,
        "KV head count." n_kv_heads: i32,
        "Output gate activation type." gate_type: AttnGateType,
    }

    /// Typed arguments for [`AttnKernels::gqa_sparse_decode_256`] and [`AttnKernels::gqa_sparse_decode_256_split`].
    pub struct GqaSparseDecode256Args {
        "Rotated Q input `[m, n_heads * 256]` FP16." q_rot: u64,
        "Optional attention output gate tensor." attn_gate: Option<u64>,
        "Paged KV cache buffers." kv: PagedKvBufs,
        "Selected sparse token slot table." row_slots: u64,
        "Per-row active sparse slot counts." row_counts: u64,
        "Row stride in `row_slots` (`> 0`)." row_slot_stride: i32,
        "Attention output `[m, n_heads * 256]` FP16." attn_out: u64,
        "Token count (`m > 0`)." m: i32,
        "Query head count." n_heads: i32,
        "KV head count." n_kv_heads: i32,
        "Output gate activation type." gate_type: AttnGateType,
    }

    /// Typed arguments for [`AttnKernels::gqa_usm_sparse_decode_256`] and [`AttnKernels::gqa_usm_sparse_decode_256_split`].
    pub struct GqaUsmSparseDecode256Args {
        "Rotated Q input `[m, n_heads * 256]` FP16." q_rot: u64,
        "Optional attention output gate tensor." attn_gate: Option<u64>,
        "VRAM-resident paged KV cache buffers." kv_vram: PagedKvBufs,
        "Token capacity of the VRAM KV tier (`>= 0`)." vram_cap_tokens: i32,
        "Host USM paged KV cache buffers." kv_host: PagedKvBufs,
        "Selected sparse token slot table." row_slots: u64,
        "Per-row active sparse slot counts." row_counts: u64,
        "Row stride in `row_slots` (`> 0`)." row_slot_stride: i32,
        "Attention output `[m, n_heads * 256]` FP16." attn_out: u64,
        "Token count (`m > 0`)." m: i32,
        "Query head count." n_heads: i32,
        "KV head count." n_kv_heads: i32,
        "Output gate activation type." gate_type: AttnGateType,
    }

    /// Typed arguments for [`AttnKernels::gqa_flash_decoding`].
    pub struct GqaFlashDecodeArgs {
        "Rotated Q input `[m, n_heads * 128]` FP16." q_rot: u64,
        "Paged KV cache buffers." kv: PagedKvBufs,
        "Attention output `[m, n_heads * 128]` FP16." attn_out: u64,
        "Token count (`m > 0`)." m: i32,
        "Immediate starting position." pos_start_imm: i32,
        "Optional device-side starting position override." pos_start_dev: Option<u64>,
        "Query head count." n_heads: i32,
        "KV head count." n_kv_heads: i32,
        "KV cache capacity cap (`0` = unbounded)." kv_cap: i32,
        "`true` for `Q4_0` KV cache, `false` for `Q8_0`." is_q4: bool,
    }

    /// Typed arguments for [`AttnKernels::gqa_xmx_prefill_128`].
    pub struct GqaXmxPrefill128Args {
        "Rotated Q input `[m, n_heads * 128]` FP16." q_rot: u64,
        "Paged KV cache buffers." kv: PagedKvBufs,
        "Attention output `[m, n_heads * 128]` FP16." attn_out: u64,
        "Query token count (`m > 0`)." m: i32,
        "Starting token position." pos_start: i32,
        "Query head count." n_heads: i32,
        "KV head count." n_kv_heads: i32,
        "`true` for `Q4_0` KV cache, `false` for `Q8_0`." is_q4: bool,
    }
}

/// Parameters for [`AttnKernels::qsa_indexer_score_topk`] matching C++ `QsaIndexerParams`.
#[derive(Debug, Clone, Copy)]
pub struct QsaIndexerLaunchParams {
    /// Number of indexer query heads (must be `4`).
    pub num_q_heads: i32,
    /// Indexer head dimension (must be `128`).
    pub head_dim: i32,
    /// Compressed indexer block size in tokens (typically `4` or `16`).
    pub compress: i32,
    /// Sparse KV selection token budget (e.g. `2048`).
    pub budget: i32,
    /// Active KV token count (overridden by `step_buf->n_kv` when non-zero).
    pub kv_len: i32,
    /// Launch upper bound in compressed blocks (`0` uses `ceil(kv_len / compress)`).
    pub max_blocks: i32,
    /// Attention score scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
    /// Apply ReLU before weighted head reduction.
    pub use_relu: bool,
}

impl Default for QsaIndexerLaunchParams {
    fn default() -> Self {
        Self {
            num_q_heads: 4,
            head_dim: 128,
            compress: 4,
            budget: 2048,
            kv_len: 0,
            max_blocks: 0,
            scale: 1.0 / (128.0_f32).sqrt(),
            use_relu: true,
        }
    }
}

impl GqaUsmSparseDecode256Args {
    #[inline]
    fn to_pod_params(
        self,
        attn_gate: u64,
        out: u64,
    ) -> crate::pack::pod_abi::GqaUsmSparseDecode256Params {
        crate::pack::pod_abi::GqaUsmSparseDecode256Params {
            q_rot: self.q_rot,
            attn_gate,
            k_pages_v: self.kv_vram.k_pages,
            k_scales_v: self.kv_vram.k_scales,
            v_pages_v: self.kv_vram.v_pages,
            v_scales_v: self.kv_vram.v_scales,
            page_table_v: self.kv_vram.page_table,
            k_pages_h: self.kv_host.k_pages,
            k_scales_h: self.kv_host.k_scales,
            v_pages_h: self.kv_host.v_pages,
            v_scales_h: self.kv_host.v_scales,
            page_table_h: self.kv_host.page_table,
            row_slots: self.row_slots,
            row_counts: self.row_counts,
            out,
            m: self.m,
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            gqa_ratio: self.n_heads / self.n_kv_heads,
            q_dim: self.n_heads * 256,
            row_slot_stride: self.row_slot_stride,
            vram_cap_tokens: self.vram_cap_tokens,
            pad: 0,
        }
    }
}

fn indexer_blocks(p: QsaIndexerLaunchParams, n_toks: i32) -> L0Result<(i32, i32)> {
    ensure_l0_arg!(
        p.num_q_heads == 4 && p.head_dim == 128 && p.compress > 0 && p.budget > 0,
        "qsa_indexer invalid params"
    );
    let n_bid = ceil_div(n_toks, p.compress);
    Ok((
        n_bid,
        if p.max_blocks > 0 {
            p.max_blocks
        } else {
            n_bid
        },
    ))
}

define_kernel_facade!(
    /// Zero-cost borrowed facade for GQA/QSA and dense FlashAttention kernels.
    AttnKernels
);

impl AttnKernels<'_> {
    /// Launch head_dim=256 Q/K RMSNorm + 25% Partial RoPE + INT8 Paged KV write.
    pub fn qknorm_prope_kvwrite<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &QknormPropeKvwriteArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.n_heads > 0 && p.n_kv_heads > 0,
            "qknorm_prope_kvwrite invalid dims: m={}, n_heads={}, n_kv_heads={}",
            p.m,
            p.n_heads,
            p.n_kv_heads
        );
        let has_qk_norm = p.q_norm.is_some() && p.k_norm.is_some();
        let (total_heads, q_dim, kv_dim) = (
            p.n_heads + 2 * p.n_kv_heads,
            p.n_heads * 256,
            p.n_kv_heads * 256,
        );
        let params = crate::pack::pod_abi::QknormPropeKvwriteParams {
            qkv: p.qkv,
            q_norm: if has_qk_norm {
                p.q_norm.unwrap_or(0)
            } else {
                0
            },
            k_norm: if has_qk_norm {
                p.k_norm.unwrap_or(0)
            } else {
                0
            },
            rope_cos: p.rope_cos,
            rope_sin: p.rope_sin,
            q_out: p.q_out,
            k_pages: p.kv.k_pages,
            k_scales: p.kv.k_scales,
            v_pages: p.kv.v_pages,
            v_scales: p.kv.v_scales,
            page_table: p.kv.page_table,
            pos_start_dev: p.pos_start_dev.unwrap_or(0),
            total_heads,
            pos_start_imm: p.pos_start_imm,
            qkv_dim: q_dim + 2 * kv_dim,
            n_heads: p.n_heads,
            q_dim,
            n_kv_heads: p.n_kv_heads,
            kv_dim,
            eps: if has_qk_norm { p.eps } else { 0.0 },
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::PropeKvwrite { has_qk_norm },
            2d((8, 1), (ceil_div(total_heads, 8) as u32, p.m as u32)),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch heterogeneous-WG fused `qknorm_prope_kvwrite` + `qsa_indexer_prep_qk` (`4Q x 128`).
    pub fn qknorm_prope_kvwrite_with_idx<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &QknormPropeKvwriteArgs,
        idx: &QsaIdxPrepArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            p.m > 0 && p.n_heads > 0 && p.n_kv_heads > 0 && idx.idx_compress > 0,
            "qknorm_prope_kvwrite_with_idx invalid dims: m={}, n_heads={}, n_kv_heads={}, idx_compress={}",
            p.m, p.n_heads, p.n_kv_heads, idx.idx_compress
        );
        let has_qk_norm = p.q_norm.is_some() && p.k_norm.is_some();
        let (total_heads, q_dim, kv_dim) = (
            p.n_heads + 2 * p.n_kv_heads,
            p.n_heads * 256,
            p.n_kv_heads * 256,
        );
        let head_wgs = ceil_div(total_heads, 8);
        let qkv_wgs = p.m * head_wgs;
        let params = crate::pack::pod_abi::QknormPropeKvwriteWithIdxParams {
            qkv: p.qkv,
            q_norm: if has_qk_norm {
                p.q_norm.unwrap_or(0)
            } else {
                0
            },
            k_norm: if has_qk_norm {
                p.k_norm.unwrap_or(0)
            } else {
                0
            },
            rope_cos: p.rope_cos,
            rope_sin: p.rope_sin,
            q_out: p.q_out,
            k_pages: p.kv.k_pages,
            k_scales: p.kv.k_scales,
            v_pages: p.kv.v_pages,
            v_scales: p.kv.v_scales,
            page_table: p.kv.page_table,
            pos_start_dev: p.pos_start_dev.unwrap_or(0),
            idx_qk_f16: idx.idx_qk_f16,
            idx_q_norm: idx.idx_q_norm.unwrap_or(0),
            idx_k_norm: idx.idx_k_norm.unwrap_or(0),
            q_idx_out: idx.q_idx_out.unwrap_or(0),
            k_idx_cache: idx.k_idx_cache.unwrap_or(0),
            total_heads,
            pos_start_imm: p.pos_start_imm,
            qkv_dim: q_dim + 2 * kv_dim,
            n_heads: p.n_heads,
            q_dim,
            n_kv_heads: p.n_kv_heads,
            kv_dim,
            head_wgs,
            qkv_wgs,
            m: p.m,
            idx_compress: idx.idx_compress,
            inv_compress: 1.0f32 / (idx.idx_compress as f32),
            eps: p.eps,
            pad: 0,
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::PropeKvwriteWithIdx { has_qk_norm },
            1d(8, (qkv_wgs + 1) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch head_dim=256 GQA FlashDecoding (`SPLIT_KV=32` SLM merge + optional output gate).
    pub fn gqa_decode_256<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaDecode256Args,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_decode_256", p.m, p.n_heads, p.n_kv_heads)?;
        let (has_gate, gate_idx) = resolve_gate(p.attn_gate, p.gate_type);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Gqa256Decode { gate_idx },
            1d(GQA256_SPLITS, (p.m * p.n_heads) as u32),
            [
                i32: p.n_heads, i32: p.n_heads / p.n_kv_heads, opt: p.pos_start_dev, i32: p.pos_start_imm,
                ptr: p.q_rot, i32: p.n_heads * 256, ptr: p.kv.page_table, i32: p.n_kv_heads,
                ptr: p.kv.k_scales, ptr: p.kv.v_scales, ptr: p.kv.k_pages, ptr: p.kv.v_pages,
                if has_gate => { opt: p.attn_gate }, ptr: p.attn_out,
            ],
            signal, wait
        )
    }

    /// Required FP32 scratch buffer size (in bytes) for [`Self::gqa_decode_256_split`].
    #[inline]
    pub const fn gqa_decode_256_split_scratch_bytes(m: usize, n_heads: usize) -> usize {
        m * n_heads * 16 * (256 + 2) * std::mem::size_of::<f32>()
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
        s1_keys: (HotKernel, HotKernel),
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
        let (sub_splits, hot_s1) = if gqa_ratio <= 8 {
            (8u32, s1_keys.0)
        } else {
            (4u32, s1_keys.1)
        };
        let k_s1 = self.0.hot_kernel(hot_s1)?;
        sink.launch_1d(
            k_s1,
            gqa_ratio as u32 * sub_splits,
            (m * n_kv_heads) as u32 * 16,
            args_s1,
            s1_signal,
            wait,
        )?;
        let (has_gate, gate_idx) = resolve_gate(attn_gate, gate_type);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Gqa256DecodeSplitS2 { gate_idx },
            1d(8, (m * n_heads * 4) as u32),
            [
                i32: n_heads, i32: m, ptr: split_scratch, i32: n_heads * 256,
                if has_gate => { opt: attn_gate }, ptr: attn_out,
            ],
            signal, &[]
        )
    }

    /// Launch 2-Stage GQA-Grouped Split-KV `head_dim=256` FlashDecoding.
    pub fn gqa_decode_256_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaDecode256Args,
        split_scratch: u64,
        s1_signal: Option<&Event>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_decode_256_split", p.m, p.n_heads, p.n_kv_heads)?;
        let gqa_ratio = p.n_heads / p.n_kv_heads;
        if gqa_ratio > 16 {
            return self.gqa_decode_256(sink, p, signal, wait);
        }
        let args_s1 = launch_args![
            i32: gqa_ratio, i32: p.n_kv_heads, opt: p.pos_start_dev, i32: p.pos_start_imm,
            ptr: p.q_rot, i32: p.n_heads * 256, ptr: p.kv.page_table, ptr: p.kv.k_scales,
            ptr: p.kv.v_scales, ptr: p.kv.k_pages, ptr: p.kv.v_pages, i32: p.m, i32: p.n_heads,
            ptr: split_scratch,
        ];
        self.launch_split_s1_s2(
            sink,
            p.m,
            p.n_heads,
            p.n_kv_heads,
            (
                HotKernel::Gqa256DecodeSplitS1,
                HotKernel::Gqa256DecodeSplitS1Sub4,
            ),
            &args_s1,
            split_scratch,
            p.attn_gate,
            p.attn_out,
            p.gate_type,
            s1_signal,
            signal,
            wait,
        )
    }

    /// Launch 2-Stage GQA-Grouped Split-KV Sparse `head_dim=256` FlashDecoding.
    pub fn gqa_sparse_decode_256_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaSparseDecode256Args,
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
            return self.gqa_sparse_decode_256(sink, p, signal, wait);
        }
        let params_s1 = GqaSparseDecode256Params {
            q_rot: p.q_rot,
            attn_gate: 0,
            k_pages: p.kv.k_pages,
            k_scales: p.kv.k_scales,
            v_pages: p.kv.v_pages,
            v_scales: p.kv.v_scales,
            page_table: p.kv.page_table,
            row_slots: p.row_slots,
            row_counts: p.row_counts,
            out: split_scratch,
            m: p.m,
            n_heads: p.n_heads,
            n_kv_heads: p.n_kv_heads,
            gqa_ratio,
            q_dim: p.n_heads * 256,
            row_slot_stride: p.row_slot_stride,
        };
        let args_s1 = launch_args![pod: &params_s1.to_le_bytes()];
        self.launch_split_s1_s2(
            sink,
            p.m,
            p.n_heads,
            p.n_kv_heads,
            (
                HotKernel::Gqa256SparseDecodeSplitS1,
                HotKernel::Gqa256SparseDecodeSplitS1Sub4,
            ),
            &args_s1,
            split_scratch,
            p.attn_gate,
            p.attn_out,
            p.gate_type,
            None,
            signal,
            wait,
        )
    }

    /// Launch 2-Stage GQA-Grouped Split-KV Dual-Source (VRAM + Host USM) Sparse `head_dim=256` FlashDecoding.
    pub fn gqa_usm_sparse_decode_256_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaUsmSparseDecode256Args,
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
            return self.gqa_usm_sparse_decode_256(sink, p, signal, wait);
        }
        let params_s1 = p.to_pod_params(0, split_scratch);
        let args_s1 = launch_args![pod: &params_s1.to_le_bytes()];
        self.launch_split_s1_s2(
            sink,
            p.m,
            p.n_heads,
            p.n_kv_heads,
            (
                HotKernel::Gqa256UsmSparseDecodeSplitS1,
                HotKernel::Gqa256UsmSparseDecodeSplitS1Sub4,
            ),
            &args_s1,
            split_scratch,
            p.attn_gate,
            p.attn_out,
            p.gate_type,
            None,
            signal,
            wait,
        )
    }

    /// Launch gather-free indirect Sparse head_dim=256 GQA FlashDecoding.
    pub fn gqa_sparse_decode_256<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaSparseDecode256Args,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_sparse_decode_256", p.m, p.n_heads, p.n_kv_heads)?;
        ensure_l0_arg!(
            p.row_slot_stride > 0,
            "gqa_sparse_decode_256 invalid stride={}",
            p.row_slot_stride
        );
        let (has_gate, gate_idx) = resolve_gate(p.attn_gate, p.gate_type);
        let params = GqaSparseDecode256Params {
            q_rot: p.q_rot,
            attn_gate: if has_gate {
                p.attn_gate.unwrap_or(0)
            } else {
                0
            },
            k_pages: p.kv.k_pages,
            k_scales: p.kv.k_scales,
            v_pages: p.kv.v_pages,
            v_scales: p.kv.v_scales,
            page_table: p.kv.page_table,
            row_slots: p.row_slots,
            row_counts: p.row_counts,
            out: p.attn_out,
            m: p.m,
            n_heads: p.n_heads,
            n_kv_heads: p.n_kv_heads,
            gqa_ratio: p.n_heads / p.n_kv_heads,
            q_dim: p.n_heads * 256,
            row_slot_stride: p.row_slot_stride,
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Gqa256SparseDecode { gate_idx },
            1d(GQA256_SPLITS, (p.m * p.n_heads) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch gather-free dual-source (VRAM + Host USM) indirect Sparse head_dim=256 GQA FlashDecoding.
    pub fn gqa_usm_sparse_decode_256<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaUsmSparseDecode256Args,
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
        let (has_gate, gate_idx) = resolve_gate(p.attn_gate, p.gate_type);
        let params = p.to_pod_params(
            if has_gate {
                p.attn_gate.unwrap_or(0)
            } else {
                0
            },
            p.attn_out,
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Gqa256UsmSparseDecode { gate_idx },
            1d(GQA256_SPLITS, (p.m * p.n_heads) as u32),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch `head_dim=128` GQA FlashDecoding over `Q8_0` (`is_q4=false`) or `Q4_0` (`is_q4=true`) paged KV.
    pub fn gqa_flash_decoding<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaFlashDecodeArgs,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_flash_decoding", p.m, p.n_heads, p.n_kv_heads)?;
        let (gqa_ratio, q_dim, inv_sqrt_d) = (
            p.n_heads / p.n_kv_heads,
            p.n_heads * 128,
            1.0f32 / (128.0f32).sqrt(),
        );
        let use_split1 = p.pos_start_dev.is_none() && {
            let raw = p.pos_start_imm + p.m;
            (if p.kv_cap > 0 { raw.min(p.kv_cap) } else { raw }) <= 16
        };
        let use_group =
            !use_split1 && p.m > 1 && p.m * p.n_kv_heads >= 32 && matches!(gqa_ratio, 2 | 4 | 5);
        let split_kv = if p.m == 1 { 16 } else { 8 };
        let total_items = (p.m as u64) * (p.n_heads as u64);

        let (key, local, groups) = if use_split1 {
            (
                HotKernel::GqaFlashDecodingSlm {
                    sk_idx: 0,
                    is_q4: p.is_q4,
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
                HotKernel::GqaGroupFlashDecoding {
                    gqa_idx,
                    is_q4: p.is_q4,
                },
                (gqa_ratio * 8) as u32,
                (p.m * p.n_kv_heads) as u32,
            )
        } else {
            (
                HotKernel::GqaFlashDecodingSlm {
                    sk_idx: if split_kv == 8 { 1 } else { 2 },
                    is_q4: p.is_q4,
                },
                split_kv as u32,
                (p.m * p.n_heads) as u32,
            )
        };
        let params = GqaFlashDecodeParams {
            q_rot: p.q_rot,
            k_pages: p.kv.k_pages,
            k_scales: p.kv.k_scales,
            v_pages: p.kv.v_pages,
            v_scales: p.kv.v_scales,
            page_table: p.kv.page_table,
            attn_out: p.attn_out,
            pos_start_dev: p.pos_start_dev.unwrap_or(0),
            total_items,
            m: p.m,
            pos_start_imm: p.pos_start_imm,
            n_heads: p.n_heads,
            n_kv_heads: p.n_kv_heads,
            gqa_ratio,
            q_dim,
            kv_cap: p.kv_cap,
            inv_sqrt_d,
        };
        dispatch_kernel!(
            self.0, sink, hot: key, 1d(local, groups),
            [pod: &params.to_le_bytes()],
            signal, wait
        )
    }

    /// Launch 64-query SLM-tiled XMX `dpas<8,4>` causal GQA prefill (`head_dim=128`, `Q8_0` or `Q4_0`).
    pub fn gqa_xmx_prefill_128<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        p: &GqaXmxPrefill128Args,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        check_gqa_dims("gqa_xmx_prefill_128", p.m, p.n_heads, p.n_kv_heads)?;
        let q_wg_tiles = ceil_div(p.m, 64);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::GqaXmxPrefill128 { is_q4: p.is_q4 },
            1d(16, (p.n_heads * q_wg_tiles) as u32),
            [
                i32: q_wg_tiles, i32: p.n_heads / p.n_kv_heads, i32: p.m, i32: p.pos_start,
                ptr: p.q_rot, i32: p.n_heads * 128, ptr: p.kv.page_table, i32: p.n_kv_heads,
                ptr: p.kv.k_pages, ptr: p.kv.k_scales, f32: 1.0f32 / (128.0f32).sqrt(),
                ptr: p.kv.v_pages, ptr: p.kv.v_scales, ptr: p.attn_out,
            ],
            signal, wait
        )
    }

    /// Launch `head_dim == 256` XMX causal GQA FlashAttention prefill (`m > 8`).
    #[expect(
        clippy::too_many_arguments,
        reason = "thin Level Zero kernel dispatch wrapper mirroring device ABI operands"
    )]
    pub fn gqa_prefill_256<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_rot: u64,
        attn_gate: Option<u64>,
        k_pages: u64,
        k_scales: u64,
        v_pages: u64,
        v_scales: u64,
        page_table: u64,
        attn_out: u64,
        m: i32,
        pos_start: i32,
        n_heads: i32,
        n_kv_heads: i32,
        gate_type: AttnGateType,
    ) -> L0Result<()> {
        check_gqa_dims("gqa_prefill_256", m, n_heads, n_kv_heads)?;
        let (has_gate, gate_idx) = resolve_gate(attn_gate, gate_type);
        let q_wg_tiles = ceil_div(m, 32);
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::Gqa256Prefill { gate_idx },
            1d(16, n_heads * q_wg_tiles),
            [i32: q_wg_tiles, i32: n_heads / n_kv_heads, i32: m, i32: pos_start, ptr: q_rot,
             i32: n_heads * 256, ptr: page_table, i32: n_kv_heads, ptr: k_scales, ptr: k_pages,
             ptr: v_pages, ptr: v_scales, if has_gate => { opt: attn_gate }, ptr: attn_out]
        )
    }

    /// Launch `head_dim == 128` fused Q/K RMSNorm + RoPE + paged KV write (`Q8_0` or `Q4_0`).
    #[expect(
        clippy::too_many_arguments,
        reason = "thin Level Zero kernel dispatch wrapper mirroring fused QK-norm/RoPE/KV-write ABI"
    )]
    pub fn fused_qknorm_rope_kvwrite<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        qkv: u64,
        q_norm: Option<u64>,
        k_norm: Option<u64>,
        rope_cos: u64,
        rope_sin: u64,
        q_out: u64,
        k_pages: u64,
        k_scales: u64,
        v_pages: u64,
        v_scales: u64,
        page_table: u64,
        m: i32,
        pos_start_imm: i32,
        pos_start_dev: Option<u64>,
        n_heads: i32,
        n_kv_heads: i32,
        eps: f32,
        is_q4: bool,
    ) -> L0Result<()> {
        check_gqa_dims("fused_qknorm_rope_kvwrite", m, n_heads, n_kv_heads)?;
        let has_qk_norm = q_norm.is_some() && k_norm.is_some();
        let (total_heads, q_dim, kv_dim) =
            (n_heads + 2 * n_kv_heads, n_heads * 128, n_kv_heads * 128);
        let params = crate::pack::pod_abi::FusedQknormRopeKvwriteParams {
            qkv,
            q_norm: if has_qk_norm { q_norm.unwrap_or(0) } else { 0 },
            k_norm: if has_qk_norm { k_norm.unwrap_or(0) } else { 0 },
            rope_cos,
            rope_sin,
            q_out,
            page_table,
            k_pages,
            k_scales,
            v_pages,
            v_scales,
            pos_start_dev: pos_start_dev.unwrap_or(0),
            total_heads,
            pos_start_imm,
            qkv_dim: q_dim + 2 * kv_dim,
            n_heads,
            q_dim,
            n_kv_heads,
            kv_dim,
            eps: if has_qk_norm { eps } else { 0.0 },
        };
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::FusedQknormRopeKvwrite { has_qk_norm, is_q4 },
            2d((8, 1), (ceil_div(total_heads, 8) as u32, m as u32)),
            [pod: &params.to_le_bytes()]
        )
    }

    /// Normalize QSA indexer Q/K and update compressed key cache (`4Q x 128`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat QSA indexer Q/K prep kernel launch operands"
    )]
    pub fn qsa_indexer_prep_qk<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        qk_f16: u64,
        q_norm: Option<u64>,
        k_norm: Option<u64>,
        q_idx_out: Option<u64>,
        k_idx_cache: Option<u64>,
        m: i32,
        pos_start_imm: i32,
        pos_start_dev: Option<u64>,
        compress: i32,
        eps: f32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && compress > 0,
            "qsa_indexer_prep_qk invalid dims: m={m}, compress={compress}"
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QsaIndexerPrepQk, 1d(5, 1),
            [opt: q_idx_out, ptr: qk_f16, i32: m, i32: 5 * 128, opt: q_norm, f32: 1.0 / 128.0, f32: eps,
             opt: k_idx_cache, opt: pos_start_dev, i32: pos_start_imm, i32: compress, opt: k_norm,
             f32: 1.0 / (compress as f32)]
        )
    }

    /// Batched `m`-row QSA indexer Q/K normalization + compressed K-cache update (`4Q x 128`).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat batched QSA indexer Q/K prep kernel launch operands"
    )]
    pub fn qsa_indexer_prep_qk_batched<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        qk_f16: u64,
        q_norm: Option<u64>,
        k_norm: Option<u64>,
        q_idx_out: Option<u64>,
        k_idx_cache: Option<u64>,
        k_idx_causal_out: Option<u64>,
        m: i32,
        pos_start_imm: i32,
        pos_start_dev: Option<u64>,
        compress: i32,
        eps: f32,
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && compress > 0,
            "qsa_indexer_prep_qk_batched invalid dims: m={m}, compress={compress}"
        );
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QsaIndexerPrepQkBatched, 1d(5, 1),
            [opt: q_idx_out, opt: q_norm, i32: m, ptr: qk_f16, i32: 5 * 128, f32: 1.0 / 128.0, f32: eps,
             opt: k_idx_cache, opt: k_norm, opt: pos_start_dev, i32: pos_start_imm, i32: compress,
             f32: 1.0 / (compress as f32), opt: k_idx_causal_out]
        )
    }

    /// Score compressed indexer blocks and run 4-pass radix Top-K block selection.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat QSA indexer score+topk kernel launch operands"
    )]
    pub fn qsa_indexer_score_topk<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_idx: u64,
        k_idx: u64,
        head_weights: Option<u64>,
        scores_scratch: u64,
        out_indices: u64,
        out_count: Option<u64>,
        params: QsaIndexerLaunchParams,
        step_buf: Option<u64>,
    ) -> L0Result<()> {
        let (n_bid, launch_blocks) = indexer_blocks(params, params.kv_len)?;
        ensure_l0_arg!(
            launch_blocks > 0 || step_buf.is_some(),
            "qsa_indexer_score_topk: kv_len <= 0"
        );
        let pod_params = QsaIndexerScoreTopkParams {
            q_idx,
            k_idx,
            head_weights: head_weights.unwrap_or(0),
            scores_scratch,
            out_indices,
            out_count: out_count.unwrap_or(0),
            step_buf: step_buf.unwrap_or(0),
            m: 1,
            kv_len_imm: params.kv_len,
            n_bid_imm: n_bid,
            compress: params.compress,
            budget: params.budget,
            use_relu: u32::from(params.use_relu),
            scale: params.scale,
            ..Default::default()
        };
        let pod = pod_params.to_le_bytes();
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QsaIndexerScoreTopkStage1, 1d(16, ceil_div(launch_blocks, 16)),
            [pod: &pod]
        )?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QsaIndexerScoreTopkStage2, 1d(32, 1),
            [pod: &pod]
        )
    }

    /// Batched `m`-row causal QSA indexer scoring + 4-pass radix Top-K selection.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat batched QSA indexer score+topk kernel launch operands"
    )]
    pub fn qsa_indexer_score_topk_batched<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_idx: u64,
        k_idx: u64,
        k_idx_causal: Option<u64>,
        head_weights: Option<u64>,
        scores_scratch: u64,
        out_indices: u64,
        out_count: u64,
        m: i32,
        score_stride: i32,
        out_stride: i32,
        pos_start_imm: i32,
        pos_start_dev: Option<u64>,
        params: QsaIndexerLaunchParams,
    ) -> L0Result<()> {
        let (_, lb) = indexer_blocks(params, pos_start_imm + m)?;
        ensure_l0_arg!(
            m > 0 && out_stride >= params.budget && lb > 0 && score_stride >= lb,
            "qsa_indexer_score_topk_batched invalid params"
        );
        let pod_params = QsaIndexerScoreTopkParams {
            q_idx,
            k_idx,
            k_idx_causal: k_idx_causal.unwrap_or(0),
            head_weights: head_weights.unwrap_or(0),
            scores_scratch,
            out_indices,
            out_count,
            pos_start_dev: pos_start_dev.unwrap_or(0),
            m,
            pos_start_imm,
            compress: params.compress,
            budget: params.budget,
            score_stride,
            out_stride,
            use_relu: u32::from(params.use_relu),
            scale: params.scale,
            ..Default::default()
        };
        let pod = pod_params.to_le_bytes();
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QsaIndexerScoreTopkBatchedStage1, 1d(16, ceil_div(lb, 16)),
            [pod: &pod]
        )?;
        dispatch_kernel!(
            self.0, sink, hot: HotKernel::QsaIndexerScoreTopkBatchedStage2, 1d(32, m),
            [pod: &pod]
        )
    }
}
