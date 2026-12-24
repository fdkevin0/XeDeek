//! Generated `#[repr(C)]` host-device kernel POD ABI structs.
//!
//! `@generated` by `scripts/gen_kernel_pod_abi.py` from `src/kernels/pod_abi.toml`.
//! Do not edit by hand; run `python3 scripts/gen_kernel_pod_abi.py`.

/// 40-byte by-value 3-way planar split output descriptor for W4A16_G128 linear kernels.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PlanarSplit3 {
    /// Base USM device address for split output 0.
    pub y0_addr: u64,
    /// Base USM device address for split output 1 (0 if unused).
    pub y1_addr: u64,
    /// Base USM device address for split output 2 (0 if unused).
    pub y2_addr: u64,
    /// Output columns written to `y0`.
    pub n0: i32,
    /// Output columns written to `y1`.
    pub n1: i32,
    /// Output columns written to `y2`.
    pub n2: i32,
    /// Explicit trailing alignment padding (must be 0).
    pub pad: u32,
}

impl PlanarSplit3 {
    /// Exact C++ ABI byte size of `PlanarSplit3`.
    pub const BYTE_SIZE: usize = 40;

    /// Serializes `PlanarSplit3` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..8].copy_from_slice(&self.y0_addr.to_le_bytes());
        out[8..16].copy_from_slice(&self.y1_addr.to_le_bytes());
        out[16..24].copy_from_slice(&self.y2_addr.to_le_bytes());
        out[24..28].copy_from_slice(&self.n0.to_le_bytes());
        out[28..32].copy_from_slice(&self.n1.to_le_bytes());
        out[32..36].copy_from_slice(&self.n2.to_le_bytes());
        out[36..40].copy_from_slice(&self.pad.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<PlanarSplit3>() == 40);
    assert!(core::mem::align_of::<PlanarSplit3>() == 8);
    assert!(core::mem::offset_of!(PlanarSplit3, y0_addr) == 0);
    assert!(core::mem::offset_of!(PlanarSplit3, y1_addr) == 8);
    assert!(core::mem::offset_of!(PlanarSplit3, y2_addr) == 16);
    assert!(core::mem::offset_of!(PlanarSplit3, n0) == 24);
    assert!(core::mem::offset_of!(PlanarSplit3, n1) == 28);
    assert!(core::mem::offset_of!(PlanarSplit3, n2) == 32);
    assert!(core::mem::offset_of!(PlanarSplit3, pad) == 36);
};

/// Byte size of C++ `DeviceHotBatchMeta` (13,860-byte device-side POD metadata for M=1..8 grouped hot-expert MoE dispatch.)
pub const DEVICE_HOT_BATCH_META_BYTES: usize = 13860;

/// 24-byte per-layer device pointer table entry for fused multi-layer GDN replay.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GdnReplayLayerPtrs {
    /// Device pointer to `[4, channels]` FP32 conv weights.
    pub conv_w: u64,
    /// Device pointer to `[num_v_heads]` FP32 log-decay.
    pub a_log: u64,
    /// Device pointer to `[num_v_heads]` FP32 dt bias.
    pub dt_bias: u64,
}

impl GdnReplayLayerPtrs {
    /// Exact C++ ABI byte size of `GdnReplayLayerPtrs`.
    pub const BYTE_SIZE: usize = 24;

    /// Serializes `GdnReplayLayerPtrs` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0..8].copy_from_slice(&self.conv_w.to_le_bytes());
        out[8..16].copy_from_slice(&self.a_log.to_le_bytes());
        out[16..24].copy_from_slice(&self.dt_bias.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<GdnReplayLayerPtrs>() == 24);
    assert!(core::mem::align_of::<GdnReplayLayerPtrs>() == 8);
    assert!(core::mem::offset_of!(GdnReplayLayerPtrs, conv_w) == 0);
    assert!(core::mem::offset_of!(GdnReplayLayerPtrs, a_log) == 8);
    assert!(core::mem::offset_of!(GdnReplayLayerPtrs, dt_bias) == 16);
};

/// 16-byte device step buffer for QSA graph-captured indexer & sparse gather attention.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QsaStepBuffer {
    /// Current token position (0-based).
    pub pos: i32,
    /// Total KV tokens available (`pos + 1`).
    pub n_kv: i32,
    /// Compressed indexer blocks (`ceil(n_kv / compress)`).
    pub n_bid: i32,
    /// Selected sparse KV token count written by indexer (`<= budget`).
    pub width: i32,
}

impl QsaStepBuffer {
    /// Exact C++ ABI byte size of `QsaStepBuffer`.
    pub const BYTE_SIZE: usize = 16;

    /// Serializes `QsaStepBuffer` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.pos.to_le_bytes());
        out[4..8].copy_from_slice(&self.n_kv.to_le_bytes());
        out[8..12].copy_from_slice(&self.n_bid.to_le_bytes());
        out[12..16].copy_from_slice(&self.width.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<QsaStepBuffer>() == 16);
    assert!(core::mem::align_of::<QsaStepBuffer>() == 4);
    assert!(core::mem::offset_of!(QsaStepBuffer, pos) == 0);
    assert!(core::mem::offset_of!(QsaStepBuffer, n_kv) == 4);
    assert!(core::mem::offset_of!(QsaStepBuffer, n_bid) == 8);
    assert!(core::mem::offset_of!(QsaStepBuffer, width) == 12);
};

/// 128-byte by-value parameter block for `launch_fused_qknorm_rope_kvwrite_impl` (all 4 QK-norm/Q4 variants).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FusedQknormRopeKvwriteParams {
    /// Input FP16 packed QKV buffer `[m, qkv_dim]`.
    pub qkv: u64,
    /// Optional FP32 Q RMSNorm weights `[head_dim]` (0 if disabled).
    pub q_norm: u64,
    /// Optional FP32 K RMSNorm weights `[head_dim]` (0 if disabled).
    pub k_norm: u64,
    /// FP32 RoPE cosine table `[max_ctx, half_dim]`.
    pub rope_cos: u64,
    /// FP32 RoPE sine table `[max_ctx, half_dim]`.
    pub rope_sin: u64,
    /// Output FP16 rotated/normalized Q buffer `[m, q_dim]`.
    pub q_out: u64,
    /// Logical-to-physical KV page table (`int32_t[]`).
    pub page_table: u64,
    /// Quantized K paged cache storage (`int8_t[]`).
    pub k_pages: u64,
    /// FP16 K per-head quantization scales.
    pub k_scales: u64,
    /// Quantized V paged cache storage (`int8_t[]`).
    pub v_pages: u64,
    /// FP16 V per-head quantization scales.
    pub v_scales: u64,
    /// Optional device pointer holding `pos_start` (`0` uses `pos_start_imm`).
    pub pos_start_dev: u64,
    /// Total heads processed per token (`n_heads + 2 * n_kv_heads`).
    pub total_heads: i32,
    /// Immediate starting token position when `pos_start_dev == 0`.
    pub pos_start_imm: i32,
    /// Packed QKV row stride in FP16 elements (`q_dim + 2 * kv_dim`).
    pub qkv_dim: i32,
    /// Number of query attention heads.
    pub n_heads: i32,
    /// Query output row stride in FP16 elements (`n_heads * 128`).
    pub q_dim: i32,
    /// Number of KV attention heads.
    pub n_kv_heads: i32,
    /// KV slice width in FP16 elements (`n_kv_heads * 128`).
    pub kv_dim: i32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

impl FusedQknormRopeKvwriteParams {
    /// Exact C++ ABI byte size of `FusedQknormRopeKvwriteParams`.
    pub const BYTE_SIZE: usize = 128;

    /// Serializes `FusedQknormRopeKvwriteParams` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 128] {
        let mut out = [0u8; 128];
        out[0..8].copy_from_slice(&self.qkv.to_le_bytes());
        out[8..16].copy_from_slice(&self.q_norm.to_le_bytes());
        out[16..24].copy_from_slice(&self.k_norm.to_le_bytes());
        out[24..32].copy_from_slice(&self.rope_cos.to_le_bytes());
        out[32..40].copy_from_slice(&self.rope_sin.to_le_bytes());
        out[40..48].copy_from_slice(&self.q_out.to_le_bytes());
        out[48..56].copy_from_slice(&self.page_table.to_le_bytes());
        out[56..64].copy_from_slice(&self.k_pages.to_le_bytes());
        out[64..72].copy_from_slice(&self.k_scales.to_le_bytes());
        out[72..80].copy_from_slice(&self.v_pages.to_le_bytes());
        out[80..88].copy_from_slice(&self.v_scales.to_le_bytes());
        out[88..96].copy_from_slice(&self.pos_start_dev.to_le_bytes());
        out[96..100].copy_from_slice(&self.total_heads.to_le_bytes());
        out[100..104].copy_from_slice(&self.pos_start_imm.to_le_bytes());
        out[104..108].copy_from_slice(&self.qkv_dim.to_le_bytes());
        out[108..112].copy_from_slice(&self.n_heads.to_le_bytes());
        out[112..116].copy_from_slice(&self.q_dim.to_le_bytes());
        out[116..120].copy_from_slice(&self.n_kv_heads.to_le_bytes());
        out[120..124].copy_from_slice(&self.kv_dim.to_le_bytes());
        out[124..128].copy_from_slice(&self.eps.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<FusedQknormRopeKvwriteParams>() == 128);
    assert!(core::mem::align_of::<FusedQknormRopeKvwriteParams>() == 8);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, qkv) == 0);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, q_norm) == 8);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, k_norm) == 16);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, rope_cos) == 24);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, rope_sin) == 32);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, q_out) == 40);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, page_table) == 48);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, k_pages) == 56);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, k_scales) == 64);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, v_pages) == 72);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, v_scales) == 80);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, pos_start_dev) == 88);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, total_heads) == 96);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, pos_start_imm) == 100);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, qkv_dim) == 104);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, n_heads) == 108);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, q_dim) == 112);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, n_kv_heads) == 116);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, kv_dim) == 120);
    assert!(core::mem::offset_of!(FusedQknormRopeKvwriteParams, eps) == 124);
};

/// 72-byte by-value parameter block for `launch_eagle3_dual_rmsnorm_concat` (fast & generic variants).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Eagle3DualRmsnormConcatParams {
    /// Input FP16 target hidden state `[m, hidden]`.
    pub h_state: u64,
    /// Input FP16 token embedding `[m, hidden]`.
    pub embed: u64,
    /// FP32 hidden-state RMSNorm weights `[hidden]`.
    pub hidden_ln_w: u64,
    /// FP32 embedding RMSNorm weights `[hidden]`.
    pub input_ln_w: u64,
    /// Output FP16 concatenated buffer `[m, 2 * hidden]`.
    pub qkv_in_2h: u64,
    /// Optional FP16 residual output `[m, hidden]` (0 if unused).
    pub residual_out: u64,
    /// Hidden dimension per stream.
    pub hidden: i32,
    /// Vectorized chunks per row (`hidden / 64` fast or `hidden / 32` generic).
    pub chunks: i32,
    /// Precomputed `1.0f / hidden`.
    pub inv_hidden: f32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Non-zero to write post-norm hidden into `residual_out`.
    pub norm_before_residual: u32,
    /// Explicit trailing alignment padding (must be 0).
    pub pad: u32,
}

impl Eagle3DualRmsnormConcatParams {
    /// Exact C++ ABI byte size of `Eagle3DualRmsnormConcatParams`.
    pub const BYTE_SIZE: usize = 72;

    /// Serializes `Eagle3DualRmsnormConcatParams` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 72] {
        let mut out = [0u8; 72];
        out[0..8].copy_from_slice(&self.h_state.to_le_bytes());
        out[8..16].copy_from_slice(&self.embed.to_le_bytes());
        out[16..24].copy_from_slice(&self.hidden_ln_w.to_le_bytes());
        out[24..32].copy_from_slice(&self.input_ln_w.to_le_bytes());
        out[32..40].copy_from_slice(&self.qkv_in_2h.to_le_bytes());
        out[40..48].copy_from_slice(&self.residual_out.to_le_bytes());
        out[48..52].copy_from_slice(&self.hidden.to_le_bytes());
        out[52..56].copy_from_slice(&self.chunks.to_le_bytes());
        out[56..60].copy_from_slice(&self.inv_hidden.to_le_bytes());
        out[60..64].copy_from_slice(&self.eps.to_le_bytes());
        out[64..68].copy_from_slice(&self.norm_before_residual.to_le_bytes());
        out[68..72].copy_from_slice(&self.pad.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<Eagle3DualRmsnormConcatParams>() == 72);
    assert!(core::mem::align_of::<Eagle3DualRmsnormConcatParams>() == 8);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, h_state) == 0);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, embed) == 8);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, hidden_ln_w) == 16);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, input_ln_w) == 24);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, qkv_in_2h) == 32);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, residual_out) == 40);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, hidden) == 48);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, chunks) == 52);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, inv_hidden) == 56);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, eps) == 60);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, norm_before_residual) == 64);
    assert!(core::mem::offset_of!(Eagle3DualRmsnormConcatParams, pad) == 68);
};

/// 104-byte by-value parameter block for Layer-1 `launch_real_ple_gate_conv_add`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RealPleGateConvAddParams {
    /// Input FP16 PLE key tensor `[4, hidden]`.
    pub ple_key: u64,
    /// Input FP16 PLE value tensor `[4, hidden]`.
    pub ple_val: u64,
    /// In-place FP16 4-stream HC tensor `[4, hidden]`.
    pub x_hc_inout: u64,
    /// FP32 key RMSNorm weights `[4, hidden]`.
    pub norm_key_w: u64,
    /// FP32 query RMSNorm weights `[4, hidden]`.
    pub norm_query_w: u64,
    /// FP32 conv RMSNorm weights `[4, hidden]`.
    pub norm_conv_w: u64,
    /// FP32 dilated-3 Conv1D weights `[4, 4 * hidden]`.
    pub conv_w: u64,
    /// FP32 10-slot conv history ring `[10, 4 * hidden]`.
    pub conv_hist: u64,
    /// Total HC elements per ring slot (`4 * hidden`).
    pub hc_h: u64,
    /// Per-stream hidden size.
    pub hidden: i32,
    /// Current ring slot (`pos % 10`).
    pub slot_cur: i32,
    /// Delayed ring slot `pos - 3` (`-1` if `< 0`).
    pub slot_m3: i32,
    /// Delayed ring slot `pos - 6` (`-1` if `< 0`).
    pub slot_m6: i32,
    /// Delayed ring slot `pos - 9` (`-1` if `< 0`).
    pub slot_m9: i32,
    /// Precomputed `1.0f / hidden`.
    pub inv_h: f32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Explicit trailing alignment padding (must be 0).
    pub pad: u32,
}

impl RealPleGateConvAddParams {
    /// Exact C++ ABI byte size of `RealPleGateConvAddParams`.
    pub const BYTE_SIZE: usize = 104;

    /// Serializes `RealPleGateConvAddParams` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 104] {
        let mut out = [0u8; 104];
        out[0..8].copy_from_slice(&self.ple_key.to_le_bytes());
        out[8..16].copy_from_slice(&self.ple_val.to_le_bytes());
        out[16..24].copy_from_slice(&self.x_hc_inout.to_le_bytes());
        out[24..32].copy_from_slice(&self.norm_key_w.to_le_bytes());
        out[32..40].copy_from_slice(&self.norm_query_w.to_le_bytes());
        out[40..48].copy_from_slice(&self.norm_conv_w.to_le_bytes());
        out[48..56].copy_from_slice(&self.conv_w.to_le_bytes());
        out[56..64].copy_from_slice(&self.conv_hist.to_le_bytes());
        out[64..72].copy_from_slice(&self.hc_h.to_le_bytes());
        out[72..76].copy_from_slice(&self.hidden.to_le_bytes());
        out[76..80].copy_from_slice(&self.slot_cur.to_le_bytes());
        out[80..84].copy_from_slice(&self.slot_m3.to_le_bytes());
        out[84..88].copy_from_slice(&self.slot_m6.to_le_bytes());
        out[88..92].copy_from_slice(&self.slot_m9.to_le_bytes());
        out[92..96].copy_from_slice(&self.inv_h.to_le_bytes());
        out[96..100].copy_from_slice(&self.eps.to_le_bytes());
        out[100..104].copy_from_slice(&self.pad.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<RealPleGateConvAddParams>() == 104);
    assert!(core::mem::align_of::<RealPleGateConvAddParams>() == 8);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, ple_key) == 0);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, ple_val) == 8);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, x_hc_inout) == 16);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, norm_key_w) == 24);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, norm_query_w) == 32);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, norm_conv_w) == 40);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, conv_w) == 48);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, conv_hist) == 56);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, hc_h) == 64);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, hidden) == 72);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, slot_cur) == 76);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, slot_m3) == 80);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, slot_m6) == 84);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, slot_m9) == 88);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, inv_h) == 92);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, eps) == 96);
    assert!(core::mem::offset_of!(RealPleGateConvAddParams, pad) == 100);
};

/// 184-byte by-value parameter block for `launch_inkling_attn_decode{_q8}_impl` (FP16/Q8, proj/direct, SK=1/4/8/16).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SwaAttnDecodeParams {
    /// Query FP16 input `[num_heads, 128]`.
    pub q_in: u64,
    /// Optional relative-position query FP16 input.
    pub r_in: u64,
    /// Optional FP16 attention output gate.
    pub gate_in: u64,
    /// K cache (FP16 or INT8 when Q8).
    pub k_cache: u64,
    /// V cache (FP16 or INT8 when Q8).
    pub v_cache: u64,
    /// FP32 K per-head scales (0 for FP16 KV).
    pub k_scales: u64,
    /// FP32 V per-head scales (0 for FP16 KV).
    pub v_scales: u64,
    /// Optional FP16 query clip scale.
    pub q_clip_scale: u64,
    /// Optional FP16 projected relative logits.
    pub rel_logits_proj: u64,
    /// Optional FP16 relative clip scale.
    pub rel_clip_scale: u64,
    /// Optional FP16 attention sink logits.
    pub sinks: u64,
    /// Attention FP16 output `[num_heads, 128]`.
    pub out: u64,
    /// Optional device pointer holding `pos` (0 uses `pos_imm`).
    pub pos_dev: u64,
    /// KV cache element stride per token slot (`num_kv_heads * 128`).
    pub slot_stride: u64,
    /// Q8 scale stride per token slot (`num_kv_heads`, 0 for FP16).
    pub scale_slot_stride: u64,
    /// `num_heads / num_kv_heads`.
    pub gqa_ratio: i32,
    /// Immediate current token position.
    pub pos_imm: i32,
    /// Immediate active attention window length.
    pub win_len_imm: i32,
    /// Immediate window start token index.
    pub start_t_imm: i32,
    /// Sliding window size (`0` if unbounded).
    pub swa_window: i32,
    /// Relative-position projection dimension.
    pub d_rel: i32,
    /// Ring-buffer KV slot capacity.
    pub max_kv_slots: i32,
    /// Effective relative position extent.
    pub rel_ext: i32,
    /// Number of relative-position buckets.
    pub num_buckets: i32,
    /// Non-zero for sliding-window local attention.
    pub is_local: u32,
    /// Non-zero for global full-context attention.
    pub is_global: u32,
    /// Immediate log-scaled attention factor.
    pub attn_scale_imm: f32,
    /// Inverse log floor for dynamic length scaling.
    pub inv_log_floor: f32,
    /// `1.0f / sqrt(128.0f)`.
    pub inv_sqrt_d: f32,
    /// Optional QK logit clip threshold.
    pub qk_clip: f32,
    /// Optional relative-bias clip threshold.
    pub rel_clip: f32,
}

impl SwaAttnDecodeParams {
    /// Exact C++ ABI byte size of `SwaAttnDecodeParams`.
    pub const BYTE_SIZE: usize = 184;

    /// Serializes `SwaAttnDecodeParams` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 184] {
        let mut out = [0u8; 184];
        out[0..8].copy_from_slice(&self.q_in.to_le_bytes());
        out[8..16].copy_from_slice(&self.r_in.to_le_bytes());
        out[16..24].copy_from_slice(&self.gate_in.to_le_bytes());
        out[24..32].copy_from_slice(&self.k_cache.to_le_bytes());
        out[32..40].copy_from_slice(&self.v_cache.to_le_bytes());
        out[40..48].copy_from_slice(&self.k_scales.to_le_bytes());
        out[48..56].copy_from_slice(&self.v_scales.to_le_bytes());
        out[56..64].copy_from_slice(&self.q_clip_scale.to_le_bytes());
        out[64..72].copy_from_slice(&self.rel_logits_proj.to_le_bytes());
        out[72..80].copy_from_slice(&self.rel_clip_scale.to_le_bytes());
        out[80..88].copy_from_slice(&self.sinks.to_le_bytes());
        out[88..96].copy_from_slice(&self.out.to_le_bytes());
        out[96..104].copy_from_slice(&self.pos_dev.to_le_bytes());
        out[104..112].copy_from_slice(&self.slot_stride.to_le_bytes());
        out[112..120].copy_from_slice(&self.scale_slot_stride.to_le_bytes());
        out[120..124].copy_from_slice(&self.gqa_ratio.to_le_bytes());
        out[124..128].copy_from_slice(&self.pos_imm.to_le_bytes());
        out[128..132].copy_from_slice(&self.win_len_imm.to_le_bytes());
        out[132..136].copy_from_slice(&self.start_t_imm.to_le_bytes());
        out[136..140].copy_from_slice(&self.swa_window.to_le_bytes());
        out[140..144].copy_from_slice(&self.d_rel.to_le_bytes());
        out[144..148].copy_from_slice(&self.max_kv_slots.to_le_bytes());
        out[148..152].copy_from_slice(&self.rel_ext.to_le_bytes());
        out[152..156].copy_from_slice(&self.num_buckets.to_le_bytes());
        out[156..160].copy_from_slice(&self.is_local.to_le_bytes());
        out[160..164].copy_from_slice(&self.is_global.to_le_bytes());
        out[164..168].copy_from_slice(&self.attn_scale_imm.to_le_bytes());
        out[168..172].copy_from_slice(&self.inv_log_floor.to_le_bytes());
        out[172..176].copy_from_slice(&self.inv_sqrt_d.to_le_bytes());
        out[176..180].copy_from_slice(&self.qk_clip.to_le_bytes());
        out[180..184].copy_from_slice(&self.rel_clip.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<SwaAttnDecodeParams>() == 184);
    assert!(core::mem::align_of::<SwaAttnDecodeParams>() == 8);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, q_in) == 0);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, r_in) == 8);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, gate_in) == 16);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, k_cache) == 24);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, v_cache) == 32);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, k_scales) == 40);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, v_scales) == 48);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, q_clip_scale) == 56);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, rel_logits_proj) == 64);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, rel_clip_scale) == 72);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, sinks) == 80);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, out) == 88);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, pos_dev) == 96);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, slot_stride) == 104);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, scale_slot_stride) == 112);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, gqa_ratio) == 120);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, pos_imm) == 124);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, win_len_imm) == 128);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, start_t_imm) == 132);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, swa_window) == 136);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, d_rel) == 140);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, max_kv_slots) == 144);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, rel_ext) == 148);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, num_buckets) == 152);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, is_local) == 156);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, is_global) == 160);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, attn_scale_imm) == 164);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, inv_log_floor) == 168);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, inv_sqrt_d) == 172);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, qk_clip) == 176);
    assert!(core::mem::offset_of!(SwaAttnDecodeParams, rel_clip) == 180);
};

/// 192-byte by-value parameter block for `launch_inkling_attn_verify{_q8}_impl` (FP16/Q8, proj/direct, SK=1/4/8/16).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SwaAttnVerifyParams {
    /// Batched FP16 queries `[m, q_stride]`.
    pub q_in: u64,
    /// Optional batched FP16 relative queries.
    pub r_in: u64,
    /// Optional batched FP16 attention output gate.
    pub gate_in: u64,
    /// K cache (FP16 or INT8 when Q8).
    pub k_cache: u64,
    /// V cache (FP16 or INT8 when Q8).
    pub v_cache: u64,
    /// FP32 K per-head scales (0 for FP16 KV).
    pub k_scales: u64,
    /// FP32 V per-head scales (0 for FP16 KV).
    pub v_scales: u64,
    /// Optional FP16 query clip scale.
    pub q_clip_scale: u64,
    /// Optional FP16 projected relative logits.
    pub rel_logits_proj: u64,
    /// Optional FP16 relative clip scale.
    pub rel_clip_scale: u64,
    /// Optional batched FP16 attention sink logits.
    pub sinks: u64,
    /// Batched FP16 attention output `[m, num_heads * 128]`.
    pub out: u64,
    /// KV cache element stride per token slot (`num_kv_heads * 128`).
    pub slot_stride: u64,
    /// Q8 scale stride per token slot (`num_kv_heads`, 0 for FP16).
    pub scale_slot_stride: u64,
    /// Output FP16 element stride per token (`num_heads * 128`).
    pub out_tok_stride: u64,
    /// Number of query heads.
    pub num_heads: i32,
    /// `num_heads / num_kv_heads`.
    pub gqa_ratio: i32,
    /// Starting token position for batch row 0.
    pub pos_start: i32,
    /// Sliding window size (`0` if unbounded).
    pub swa_window: i32,
    /// FP16 row stride of `q_in`.
    pub q_stride: i32,
    /// FP16 row stride of `r_in`.
    pub r_stride: i32,
    /// FP16 row stride of `gate_in`.
    pub gate_stride: i32,
    /// FP16 row stride of `sinks`.
    pub sinks_stride: i32,
    /// Relative-position projection dimension.
    pub d_rel: i32,
    /// Ring-buffer KV slot capacity.
    pub max_kv_slots: i32,
    /// Effective relative position extent.
    pub rel_ext: i32,
    /// Number of relative-position buckets.
    pub num_buckets: i32,
    /// Non-zero for sliding-window local attention.
    pub is_local: u32,
    /// Non-zero for global full-context attention.
    pub is_global: u32,
    /// Inverse log floor for dynamic length scaling.
    pub inv_log_floor: f32,
    /// `1.0f / sqrt(128.0f)`.
    pub inv_sqrt_d: f32,
    /// Optional QK logit clip threshold.
    pub qk_clip: f32,
    /// Optional relative-bias clip threshold.
    pub rel_clip: f32,
}

impl SwaAttnVerifyParams {
    /// Exact C++ ABI byte size of `SwaAttnVerifyParams`.
    pub const BYTE_SIZE: usize = 192;

    /// Serializes `SwaAttnVerifyParams` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 192] {
        let mut out = [0u8; 192];
        out[0..8].copy_from_slice(&self.q_in.to_le_bytes());
        out[8..16].copy_from_slice(&self.r_in.to_le_bytes());
        out[16..24].copy_from_slice(&self.gate_in.to_le_bytes());
        out[24..32].copy_from_slice(&self.k_cache.to_le_bytes());
        out[32..40].copy_from_slice(&self.v_cache.to_le_bytes());
        out[40..48].copy_from_slice(&self.k_scales.to_le_bytes());
        out[48..56].copy_from_slice(&self.v_scales.to_le_bytes());
        out[56..64].copy_from_slice(&self.q_clip_scale.to_le_bytes());
        out[64..72].copy_from_slice(&self.rel_logits_proj.to_le_bytes());
        out[72..80].copy_from_slice(&self.rel_clip_scale.to_le_bytes());
        out[80..88].copy_from_slice(&self.sinks.to_le_bytes());
        out[88..96].copy_from_slice(&self.out.to_le_bytes());
        out[96..104].copy_from_slice(&self.slot_stride.to_le_bytes());
        out[104..112].copy_from_slice(&self.scale_slot_stride.to_le_bytes());
        out[112..120].copy_from_slice(&self.out_tok_stride.to_le_bytes());
        out[120..124].copy_from_slice(&self.num_heads.to_le_bytes());
        out[124..128].copy_from_slice(&self.gqa_ratio.to_le_bytes());
        out[128..132].copy_from_slice(&self.pos_start.to_le_bytes());
        out[132..136].copy_from_slice(&self.swa_window.to_le_bytes());
        out[136..140].copy_from_slice(&self.q_stride.to_le_bytes());
        out[140..144].copy_from_slice(&self.r_stride.to_le_bytes());
        out[144..148].copy_from_slice(&self.gate_stride.to_le_bytes());
        out[148..152].copy_from_slice(&self.sinks_stride.to_le_bytes());
        out[152..156].copy_from_slice(&self.d_rel.to_le_bytes());
        out[156..160].copy_from_slice(&self.max_kv_slots.to_le_bytes());
        out[160..164].copy_from_slice(&self.rel_ext.to_le_bytes());
        out[164..168].copy_from_slice(&self.num_buckets.to_le_bytes());
        out[168..172].copy_from_slice(&self.is_local.to_le_bytes());
        out[172..176].copy_from_slice(&self.is_global.to_le_bytes());
        out[176..180].copy_from_slice(&self.inv_log_floor.to_le_bytes());
        out[180..184].copy_from_slice(&self.inv_sqrt_d.to_le_bytes());
        out[184..188].copy_from_slice(&self.qk_clip.to_le_bytes());
        out[188..192].copy_from_slice(&self.rel_clip.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<SwaAttnVerifyParams>() == 192);
    assert!(core::mem::align_of::<SwaAttnVerifyParams>() == 8);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, q_in) == 0);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, r_in) == 8);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, gate_in) == 16);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, k_cache) == 24);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, v_cache) == 32);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, k_scales) == 40);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, v_scales) == 48);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, q_clip_scale) == 56);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, rel_logits_proj) == 64);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, rel_clip_scale) == 72);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, sinks) == 80);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, out) == 88);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, slot_stride) == 96);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, scale_slot_stride) == 104);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, out_tok_stride) == 112);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, num_heads) == 120);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, gqa_ratio) == 124);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, pos_start) == 128);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, swa_window) == 132);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, q_stride) == 136);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, r_stride) == 140);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, gate_stride) == 144);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, sinks_stride) == 148);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, d_rel) == 152);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, max_kv_slots) == 156);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, rel_ext) == 160);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, num_buckets) == 164);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, is_local) == 168);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, is_global) == 172);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, inv_log_floor) == 176);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, inv_sqrt_d) == 180);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, qk_clip) == 184);
    assert!(core::mem::offset_of!(SwaAttnVerifyParams, rel_clip) == 188);
};

/// 128-byte by-value parameter block for head_dim=256 `launch_qwen38_qknorm_prope_kvwrite_impl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QknormPropeKvwriteParams {
    /// Input FP16 packed QKV buffer `[m, qkv_dim]`.
    pub qkv: u64,
    /// Optional FP32 Q RMSNorm weights `[256]`.
    pub q_norm: u64,
    /// Optional FP32 K RMSNorm weights `[256]`.
    pub k_norm: u64,
    /// FP32 partial-RoPE cosine table.
    pub rope_cos: u64,
    /// FP32 partial-RoPE sine table.
    pub rope_sin: u64,
    /// Output FP16 rotated Q buffer `[m, q_dim]`.
    pub q_out: u64,
    /// INT8 paged K cache storage.
    pub k_pages: u64,
    /// FP16 paged K per-head quantization scales.
    pub k_scales: u64,
    /// INT8 paged V cache storage.
    pub v_pages: u64,
    /// FP16 paged V per-head quantization scales.
    pub v_scales: u64,
    /// Logical-to-physical KV page table.
    pub page_table: u64,
    /// Optional device pointer holding `pos_start` (0 uses `pos_start_imm`).
    pub pos_start_dev: u64,
    /// `n_heads + 2 * n_kv_heads`.
    pub total_heads: i32,
    /// Immediate starting token position.
    pub pos_start_imm: i32,
    /// Packed QKV row stride (`q_dim + 2 * kv_dim`).
    pub qkv_dim: i32,
    /// Number of query heads.
    pub n_heads: i32,
    /// `n_heads * 256`.
    pub q_dim: i32,
    /// Number of KV heads.
    pub n_kv_heads: i32,
    /// `n_kv_heads * 256`.
    pub kv_dim: i32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

impl QknormPropeKvwriteParams {
    /// Exact C++ ABI byte size of `QknormPropeKvwriteParams`.
    pub const BYTE_SIZE: usize = 128;

    /// Serializes `QknormPropeKvwriteParams` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 128] {
        let mut out = [0u8; 128];
        out[0..8].copy_from_slice(&self.qkv.to_le_bytes());
        out[8..16].copy_from_slice(&self.q_norm.to_le_bytes());
        out[16..24].copy_from_slice(&self.k_norm.to_le_bytes());
        out[24..32].copy_from_slice(&self.rope_cos.to_le_bytes());
        out[32..40].copy_from_slice(&self.rope_sin.to_le_bytes());
        out[40..48].copy_from_slice(&self.q_out.to_le_bytes());
        out[48..56].copy_from_slice(&self.k_pages.to_le_bytes());
        out[56..64].copy_from_slice(&self.k_scales.to_le_bytes());
        out[64..72].copy_from_slice(&self.v_pages.to_le_bytes());
        out[72..80].copy_from_slice(&self.v_scales.to_le_bytes());
        out[80..88].copy_from_slice(&self.page_table.to_le_bytes());
        out[88..96].copy_from_slice(&self.pos_start_dev.to_le_bytes());
        out[96..100].copy_from_slice(&self.total_heads.to_le_bytes());
        out[100..104].copy_from_slice(&self.pos_start_imm.to_le_bytes());
        out[104..108].copy_from_slice(&self.qkv_dim.to_le_bytes());
        out[108..112].copy_from_slice(&self.n_heads.to_le_bytes());
        out[112..116].copy_from_slice(&self.q_dim.to_le_bytes());
        out[116..120].copy_from_slice(&self.n_kv_heads.to_le_bytes());
        out[120..124].copy_from_slice(&self.kv_dim.to_le_bytes());
        out[124..128].copy_from_slice(&self.eps.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<QknormPropeKvwriteParams>() == 128);
    assert!(core::mem::align_of::<QknormPropeKvwriteParams>() == 8);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, qkv) == 0);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, q_norm) == 8);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, k_norm) == 16);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, rope_cos) == 24);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, rope_sin) == 32);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, q_out) == 40);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, k_pages) == 48);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, k_scales) == 56);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, v_pages) == 64);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, v_scales) == 72);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, page_table) == 80);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, pos_start_dev) == 88);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, total_heads) == 96);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, pos_start_imm) == 100);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, qkv_dim) == 104);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, n_heads) == 108);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, q_dim) == 112);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, n_kv_heads) == 116);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, kv_dim) == 120);
    assert!(core::mem::offset_of!(QknormPropeKvwriteParams, eps) == 124);
};

/// 192-byte by-value parameter block for fused `launch_qwen38_qknorm_prope_kvwrite_with_idx_impl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QknormPropeKvwriteWithIdxParams {
    /// Input FP16 packed QKV buffer `[m, qkv_dim]`.
    pub qkv: u64,
    /// Optional FP32 Q RMSNorm weights `[256]`.
    pub q_norm: u64,
    /// Optional FP32 K RMSNorm weights `[256]`.
    pub k_norm: u64,
    /// FP32 partial-RoPE cosine table.
    pub rope_cos: u64,
    /// FP32 partial-RoPE sine table.
    pub rope_sin: u64,
    /// Output FP16 rotated Q buffer `[m, q_dim]`.
    pub q_out: u64,
    /// INT8 paged K cache storage.
    pub k_pages: u64,
    /// FP16 paged K per-head quantization scales.
    pub k_scales: u64,
    /// INT8 paged V cache storage.
    pub v_pages: u64,
    /// FP16 paged V per-head quantization scales.
    pub v_scales: u64,
    /// Logical-to-physical KV page table.
    pub page_table: u64,
    /// Optional device pointer holding `pos_start`.
    pub pos_start_dev: u64,
    /// Input QSA indexer QK FP16 buffer.
    pub idx_qk_f16: u64,
    /// Optional FP32 indexer Q RMSNorm weights.
    pub idx_q_norm: u64,
    /// Optional FP32 indexer K RMSNorm weights.
    pub idx_k_norm: u64,
    /// Optional FP32 indexer Q output buffer.
    pub q_idx_out: u64,
    /// Optional FP32 indexer K compressed cache buffer.
    pub k_idx_cache: u64,
    /// `n_heads + 2 * n_kv_heads`.
    pub total_heads: i32,
    /// Immediate starting token position.
    pub pos_start_imm: i32,
    /// Packed QKV row stride (`q_dim + 2 * kv_dim`).
    pub qkv_dim: i32,
    /// Number of query heads.
    pub n_heads: i32,
    /// `n_heads * 256`.
    pub q_dim: i32,
    /// Number of KV heads.
    pub n_kv_heads: i32,
    /// `n_kv_heads * 256`.
    pub kv_dim: i32,
    /// `ceil(total_heads / 8)`.
    pub head_wgs: i32,
    /// `m * head_wgs`.
    pub qkv_wgs: i32,
    /// Batch token count.
    pub m: i32,
    /// Indexer block compression factor.
    pub idx_compress: i32,
    /// `1.0f / idx_compress`.
    pub inv_compress: f32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Explicit trailing alignment padding (must be 0).
    pub pad: u32,
}

impl QknormPropeKvwriteWithIdxParams {
    /// Exact C++ ABI byte size of `QknormPropeKvwriteWithIdxParams`.
    pub const BYTE_SIZE: usize = 192;

    /// Serializes `QknormPropeKvwriteWithIdxParams` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 192] {
        let mut out = [0u8; 192];
        out[0..8].copy_from_slice(&self.qkv.to_le_bytes());
        out[8..16].copy_from_slice(&self.q_norm.to_le_bytes());
        out[16..24].copy_from_slice(&self.k_norm.to_le_bytes());
        out[24..32].copy_from_slice(&self.rope_cos.to_le_bytes());
        out[32..40].copy_from_slice(&self.rope_sin.to_le_bytes());
        out[40..48].copy_from_slice(&self.q_out.to_le_bytes());
        out[48..56].copy_from_slice(&self.k_pages.to_le_bytes());
        out[56..64].copy_from_slice(&self.k_scales.to_le_bytes());
        out[64..72].copy_from_slice(&self.v_pages.to_le_bytes());
        out[72..80].copy_from_slice(&self.v_scales.to_le_bytes());
        out[80..88].copy_from_slice(&self.page_table.to_le_bytes());
        out[88..96].copy_from_slice(&self.pos_start_dev.to_le_bytes());
        out[96..104].copy_from_slice(&self.idx_qk_f16.to_le_bytes());
        out[104..112].copy_from_slice(&self.idx_q_norm.to_le_bytes());
        out[112..120].copy_from_slice(&self.idx_k_norm.to_le_bytes());
        out[120..128].copy_from_slice(&self.q_idx_out.to_le_bytes());
        out[128..136].copy_from_slice(&self.k_idx_cache.to_le_bytes());
        out[136..140].copy_from_slice(&self.total_heads.to_le_bytes());
        out[140..144].copy_from_slice(&self.pos_start_imm.to_le_bytes());
        out[144..148].copy_from_slice(&self.qkv_dim.to_le_bytes());
        out[148..152].copy_from_slice(&self.n_heads.to_le_bytes());
        out[152..156].copy_from_slice(&self.q_dim.to_le_bytes());
        out[156..160].copy_from_slice(&self.n_kv_heads.to_le_bytes());
        out[160..164].copy_from_slice(&self.kv_dim.to_le_bytes());
        out[164..168].copy_from_slice(&self.head_wgs.to_le_bytes());
        out[168..172].copy_from_slice(&self.qkv_wgs.to_le_bytes());
        out[172..176].copy_from_slice(&self.m.to_le_bytes());
        out[176..180].copy_from_slice(&self.idx_compress.to_le_bytes());
        out[180..184].copy_from_slice(&self.inv_compress.to_le_bytes());
        out[184..188].copy_from_slice(&self.eps.to_le_bytes());
        out[188..192].copy_from_slice(&self.pad.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<QknormPropeKvwriteWithIdxParams>() == 192);
    assert!(core::mem::align_of::<QknormPropeKvwriteWithIdxParams>() == 8);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, qkv) == 0);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, q_norm) == 8);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, k_norm) == 16);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, rope_cos) == 24);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, rope_sin) == 32);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, q_out) == 40);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, k_pages) == 48);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, k_scales) == 56);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, v_pages) == 64);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, v_scales) == 72);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, page_table) == 80);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, pos_start_dev) == 88);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, idx_qk_f16) == 96);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, idx_q_norm) == 104);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, idx_k_norm) == 112);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, q_idx_out) == 120);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, k_idx_cache) == 128);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, total_heads) == 136);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, pos_start_imm) == 140);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, qkv_dim) == 144);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, n_heads) == 148);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, q_dim) == 152);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, n_kv_heads) == 156);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, kv_dim) == 160);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, head_wgs) == 164);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, qkv_wgs) == 168);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, m) == 172);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, idx_compress) == 176);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, inv_compress) == 180);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, eps) == 184);
    assert!(core::mem::offset_of!(QknormPropeKvwriteWithIdxParams, pad) == 188);
};

/// 152-byte by-value parameter block for dual-source USM sparse head_dim=256 GQA decode and split-KV Stage 1.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GqaUsmSparseDecode256Params {
    /// Rotated FP16 queries `[m, q_dim]`.
    pub q_rot: u64,
    /// Optional FP16 attention output gate (unused in split-S1).
    pub attn_gate: u64,
    /// VRAM tier INT8 K pages.
    pub k_pages_v: u64,
    /// VRAM tier FP16 K scales.
    pub k_scales_v: u64,
    /// VRAM tier INT8 V pages.
    pub v_pages_v: u64,
    /// VRAM tier FP16 V scales.
    pub v_scales_v: u64,
    /// VRAM tier logical-to-physical page table.
    pub page_table_v: u64,
    /// Host USM tier INT8 K pages.
    pub k_pages_h: u64,
    /// Host USM tier FP16 K scales.
    pub k_scales_h: u64,
    /// Host USM tier INT8 V pages.
    pub v_pages_h: u64,
    /// Host USM tier FP16 V scales.
    pub v_scales_h: u64,
    /// Host USM tier logical-to-physical page table.
    pub page_table_h: u64,
    /// Selected sparse token slots per row.
    pub row_slots: u64,
    /// Active sparse slot counts per row.
    pub row_counts: u64,
    /// Output buffer (`attn_out` FP16 for 1-stage, `split_scratch` FP32 for split-S1).
    pub out: u64,
    /// Batch token count.
    pub m: i32,
    /// Number of query heads.
    pub n_heads: i32,
    /// Number of KV heads.
    pub n_kv_heads: i32,
    /// `n_heads / n_kv_heads`.
    pub gqa_ratio: i32,
    /// `n_heads * 256`.
    pub q_dim: i32,
    /// Row stride in `row_slots`.
    pub row_slot_stride: i32,
    /// Token capacity of the VRAM KV tier.
    pub vram_cap_tokens: i32,
    /// Explicit trailing alignment padding (must be 0).
    pub pad: u32,
}

impl GqaUsmSparseDecode256Params {
    /// Exact C++ ABI byte size of `GqaUsmSparseDecode256Params`.
    pub const BYTE_SIZE: usize = 152;

    /// Serializes `GqaUsmSparseDecode256Params` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 152] {
        let mut out = [0u8; 152];
        out[0..8].copy_from_slice(&self.q_rot.to_le_bytes());
        out[8..16].copy_from_slice(&self.attn_gate.to_le_bytes());
        out[16..24].copy_from_slice(&self.k_pages_v.to_le_bytes());
        out[24..32].copy_from_slice(&self.k_scales_v.to_le_bytes());
        out[32..40].copy_from_slice(&self.v_pages_v.to_le_bytes());
        out[40..48].copy_from_slice(&self.v_scales_v.to_le_bytes());
        out[48..56].copy_from_slice(&self.page_table_v.to_le_bytes());
        out[56..64].copy_from_slice(&self.k_pages_h.to_le_bytes());
        out[64..72].copy_from_slice(&self.k_scales_h.to_le_bytes());
        out[72..80].copy_from_slice(&self.v_pages_h.to_le_bytes());
        out[80..88].copy_from_slice(&self.v_scales_h.to_le_bytes());
        out[88..96].copy_from_slice(&self.page_table_h.to_le_bytes());
        out[96..104].copy_from_slice(&self.row_slots.to_le_bytes());
        out[104..112].copy_from_slice(&self.row_counts.to_le_bytes());
        out[112..120].copy_from_slice(&self.out.to_le_bytes());
        out[120..124].copy_from_slice(&self.m.to_le_bytes());
        out[124..128].copy_from_slice(&self.n_heads.to_le_bytes());
        out[128..132].copy_from_slice(&self.n_kv_heads.to_le_bytes());
        out[132..136].copy_from_slice(&self.gqa_ratio.to_le_bytes());
        out[136..140].copy_from_slice(&self.q_dim.to_le_bytes());
        out[140..144].copy_from_slice(&self.row_slot_stride.to_le_bytes());
        out[144..148].copy_from_slice(&self.vram_cap_tokens.to_le_bytes());
        out[148..152].copy_from_slice(&self.pad.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<GqaUsmSparseDecode256Params>() == 152);
    assert!(core::mem::align_of::<GqaUsmSparseDecode256Params>() == 8);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, q_rot) == 0);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, attn_gate) == 8);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, k_pages_v) == 16);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, k_scales_v) == 24);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, v_pages_v) == 32);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, v_scales_v) == 40);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, page_table_v) == 48);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, k_pages_h) == 56);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, k_scales_h) == 64);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, v_pages_h) == 72);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, v_scales_h) == 80);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, page_table_h) == 88);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, row_slots) == 96);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, row_counts) == 104);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, out) == 112);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, m) == 120);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, n_heads) == 124);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, n_kv_heads) == 128);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, gqa_ratio) == 132);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, q_dim) == 136);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, row_slot_stride) == 140);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, vram_cap_tokens) == 144);
    assert!(core::mem::offset_of!(GqaUsmSparseDecode256Params, pad) == 148);
};

/// 128-byte by-value parameter block for MoE router Stage-2 Top-K + hot-pack (`M=1` fast 256/512 & batched `M=1..8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MoeRouter512Stage2Params {
    /// Input FP16 activations `[m, hidden]`.
    pub x: u64,
    /// Stage-1 router FP32 logits `[m, num_experts]`.
    pub logits_scratch: u64,
    /// Output selected expert IDs `[m, top_k]`.
    pub out_ids: u64,
    /// Output routing weights `[m, top_k]`.
    pub out_wts: u64,
    /// Optional output effective-K buffer `[m]`.
    pub out_k_eff: u64,
    /// Optional FP16 shared-expert gate weight `[hidden]`.
    pub shared_gate_w: u64,
    /// Optional FP32 MLP HC post weights.
    pub mlp_hc_post: u64,
    /// Optional FP32 scaled shared-expert HC post output.
    pub out_shared_hc_post: u64,
    /// Optional per-layer hot expert slot table `[num_experts]`.
    pub slot_table_layer: u64,
    /// Optional packed hot VRAM slot IDs `[m, top_k]`.
    pub out_hot_slots: u64,
    /// Optional packed hot VRAM routing weights `[m, top_k]`.
    pub out_hot_wts: u64,
    /// Total routed expert count.
    pub num_experts: i32,
    /// Hidden dimension.
    pub hidden: i32,
    /// `hidden / 32`.
    pub num_c32: i32,
    /// Top-K experts selected per token.
    pub top_k: i32,
    /// Minimum experts kept under top-p truncation.
    pub moe_min_k: i32,
    /// Non-zero for sigmoid routing instead of softmax.
    pub use_sigmoid: u32,
    /// Non-zero to renormalize selected top-K probabilities.
    pub norm_topk_prob: u32,
    /// Non-zero to broadcast row-0 `mlp_hc_post` across batch rows.
    pub broadcast_mlp_post: u32,
    /// Post-normalization routing weight scale.
    pub route_scale: f32,
    /// Optional cumulative probability cutoff (`<= 0` disabled).
    pub moe_top_p: f32,
}

impl MoeRouter512Stage2Params {
    /// Exact C++ ABI byte size of `MoeRouter512Stage2Params`.
    pub const BYTE_SIZE: usize = 128;

    /// Serializes `MoeRouter512Stage2Params` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 128] {
        let mut out = [0u8; 128];
        out[0..8].copy_from_slice(&self.x.to_le_bytes());
        out[8..16].copy_from_slice(&self.logits_scratch.to_le_bytes());
        out[16..24].copy_from_slice(&self.out_ids.to_le_bytes());
        out[24..32].copy_from_slice(&self.out_wts.to_le_bytes());
        out[32..40].copy_from_slice(&self.out_k_eff.to_le_bytes());
        out[40..48].copy_from_slice(&self.shared_gate_w.to_le_bytes());
        out[48..56].copy_from_slice(&self.mlp_hc_post.to_le_bytes());
        out[56..64].copy_from_slice(&self.out_shared_hc_post.to_le_bytes());
        out[64..72].copy_from_slice(&self.slot_table_layer.to_le_bytes());
        out[72..80].copy_from_slice(&self.out_hot_slots.to_le_bytes());
        out[80..88].copy_from_slice(&self.out_hot_wts.to_le_bytes());
        out[88..92].copy_from_slice(&self.num_experts.to_le_bytes());
        out[92..96].copy_from_slice(&self.hidden.to_le_bytes());
        out[96..100].copy_from_slice(&self.num_c32.to_le_bytes());
        out[100..104].copy_from_slice(&self.top_k.to_le_bytes());
        out[104..108].copy_from_slice(&self.moe_min_k.to_le_bytes());
        out[108..112].copy_from_slice(&self.use_sigmoid.to_le_bytes());
        out[112..116].copy_from_slice(&self.norm_topk_prob.to_le_bytes());
        out[116..120].copy_from_slice(&self.broadcast_mlp_post.to_le_bytes());
        out[120..124].copy_from_slice(&self.route_scale.to_le_bytes());
        out[124..128].copy_from_slice(&self.moe_top_p.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<MoeRouter512Stage2Params>() == 128);
    assert!(core::mem::align_of::<MoeRouter512Stage2Params>() == 8);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, x) == 0);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, logits_scratch) == 8);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, out_ids) == 16);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, out_wts) == 24);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, out_k_eff) == 32);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, shared_gate_w) == 40);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, mlp_hc_post) == 48);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, out_shared_hc_post) == 56);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, slot_table_layer) == 64);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, out_hot_slots) == 72);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, out_hot_wts) == 80);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, num_experts) == 88);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, hidden) == 92);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, num_c32) == 96);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, top_k) == 100);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, moe_min_k) == 104);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, use_sigmoid) == 108);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, norm_topk_prob) == 112);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, broadcast_mlp_post) == 116);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, route_scale) == 120);
    assert!(core::mem::offset_of!(MoeRouter512Stage2Params, moe_top_p) == 124);
};

/// 120-byte by-value parameter block for `M=2..4` MoE router Stage-2 Top-K + `DeviceHotBatchMeta` builder.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MoeRouter512Stage2MetaParams {
    /// Input FP16 activations `[m, hidden]`.
    pub x: u64,
    /// Stage-1 router FP32 logits `[m, num_experts]`.
    pub logits_scratch: u64,
    /// Output selected expert IDs `[m, top_k]`.
    pub out_ids: u64,
    /// Output routing weights `[m, top_k]`.
    pub out_wts: u64,
    /// Optional output effective-K buffer `[m]`.
    pub out_k_eff: u64,
    /// Optional FP16 shared-expert gate weight `[hidden]`.
    pub shared_gate_w: u64,
    /// Optional FP32 MLP HC post weights.
    pub mlp_hc_post: u64,
    /// Optional FP32 scaled shared-expert HC post output.
    pub out_shared_hc_post: u64,
    /// Per-layer hot expert slot table `[num_experts]`.
    pub slot_table_layer: u64,
    /// Output `DeviceHotBatchMeta` buffer.
    pub out_batch_meta: u64,
    /// Total routed expert count.
    pub num_experts: i32,
    /// Hidden dimension.
    pub hidden: i32,
    /// Top-K experts selected per token.
    pub top_k: i32,
    /// Minimum experts kept under top-p truncation.
    pub moe_min_k: i32,
    /// Non-zero for sigmoid routing instead of softmax.
    pub use_sigmoid: u32,
    /// Non-zero to renormalize selected top-K probabilities.
    pub norm_topk_prob: u32,
    /// Non-zero to broadcast row-0 `mlp_hc_post` across batch rows.
    pub broadcast_mlp_post: u32,
    /// Post-normalization routing weight scale.
    pub route_scale: f32,
    /// Optional cumulative probability cutoff (`<= 0` disabled).
    pub moe_top_p: f32,
    /// Explicit trailing alignment padding (must be 0).
    pub pad: u32,
}

impl MoeRouter512Stage2MetaParams {
    /// Exact C++ ABI byte size of `MoeRouter512Stage2MetaParams`.
    pub const BYTE_SIZE: usize = 120;

    /// Serializes `MoeRouter512Stage2MetaParams` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 120] {
        let mut out = [0u8; 120];
        out[0..8].copy_from_slice(&self.x.to_le_bytes());
        out[8..16].copy_from_slice(&self.logits_scratch.to_le_bytes());
        out[16..24].copy_from_slice(&self.out_ids.to_le_bytes());
        out[24..32].copy_from_slice(&self.out_wts.to_le_bytes());
        out[32..40].copy_from_slice(&self.out_k_eff.to_le_bytes());
        out[40..48].copy_from_slice(&self.shared_gate_w.to_le_bytes());
        out[48..56].copy_from_slice(&self.mlp_hc_post.to_le_bytes());
        out[56..64].copy_from_slice(&self.out_shared_hc_post.to_le_bytes());
        out[64..72].copy_from_slice(&self.slot_table_layer.to_le_bytes());
        out[72..80].copy_from_slice(&self.out_batch_meta.to_le_bytes());
        out[80..84].copy_from_slice(&self.num_experts.to_le_bytes());
        out[84..88].copy_from_slice(&self.hidden.to_le_bytes());
        out[88..92].copy_from_slice(&self.top_k.to_le_bytes());
        out[92..96].copy_from_slice(&self.moe_min_k.to_le_bytes());
        out[96..100].copy_from_slice(&self.use_sigmoid.to_le_bytes());
        out[100..104].copy_from_slice(&self.norm_topk_prob.to_le_bytes());
        out[104..108].copy_from_slice(&self.broadcast_mlp_post.to_le_bytes());
        out[108..112].copy_from_slice(&self.route_scale.to_le_bytes());
        out[112..116].copy_from_slice(&self.moe_top_p.to_le_bytes());
        out[116..120].copy_from_slice(&self.pad.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<MoeRouter512Stage2MetaParams>() == 120);
    assert!(core::mem::align_of::<MoeRouter512Stage2MetaParams>() == 8);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, x) == 0);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, logits_scratch) == 8);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, out_ids) == 16);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, out_wts) == 24);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, out_k_eff) == 32);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, shared_gate_w) == 40);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, mlp_hc_post) == 48);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, out_shared_hc_post) == 56);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, slot_table_layer) == 64);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, out_batch_meta) == 72);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, num_experts) == 80);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, hidden) == 84);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, top_k) == 88);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, moe_min_k) == 92);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, use_sigmoid) == 96);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, norm_topk_prob) == 100);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, broadcast_mlp_post) == 104);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, route_scale) == 108);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, moe_top_p) == 112);
    assert!(core::mem::offset_of!(MoeRouter512Stage2MetaParams, pad) == 116);
};

/// 168-byte by-value parameter block for 1-stage `M=2..4` `launch_moe_w4a16_down_mb_hc_inject_ordered`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MoeW4a16DownMbHcInjectParams {
    /// Input FP16 routed expert intermediate activations.
    pub x_mid: u64,
    /// Hot-bank packed `W4A16_G128` down weights.
    pub experts_qw: u64,
    /// Hot-bank FP16 down quantization scales.
    pub experts_sc: u64,
    /// Hot-bank slot index per active group.
    pub group_slots: u64,
    /// Active token count per group.
    pub group_tok_cnt: u64,
    /// Active hot expert count per token.
    pub tok_hot_cnt: u64,
    /// Flattened `(token, topk)` pair IDs.
    pub group_pair_ids: u64,
    /// Flattened routing weights.
    pub group_tok_wts: u64,
    /// In-place 4-stream FP16 HC tensor.
    pub x_hc: u64,
    /// FP32 MLP HC post weights.
    pub mlp_post: u64,
    /// Optional precomputed FP16 shared-expert output.
    pub shared_out: u64,
    /// Optional FP32 shared-expert HC post weights.
    pub sh_post: u64,
    /// Optional folded FP16 shared-expert intermediate.
    pub shared_mid: u64,
    /// Optional folded `W4A16_G128` shared down weights.
    pub shared_dn_qw: u64,
    /// Optional folded FP16 shared down scales.
    pub shared_dn_sc: u64,
    /// Per-expert `u32` word stride in `experts_qw`.
    pub expert_qw_stride: u64,
    /// Per-expert FP16 element stride in `experts_sc`.
    pub expert_sc_stride: u64,
    /// `inter / 128`.
    pub num_k_groups: i32,
    /// `hidden / 16`.
    pub num_n_tiles: i32,
    /// Active expert group count.
    pub num_groups: i32,
    /// Expert intermediate width.
    pub inter: i32,
    /// Hidden dimension.
    pub hidden: i32,
    /// Row stride of `mlp_post` (`0` broadcast or `4`).
    pub mlp_post_stride: i32,
    /// Row stride of `sh_post` (`0` broadcast or `4`).
    pub sh_post_stride: i32,
    /// Explicit trailing alignment padding (must be 0).
    pub pad: u32,
}

impl MoeW4a16DownMbHcInjectParams {
    /// Exact C++ ABI byte size of `MoeW4a16DownMbHcInjectParams`.
    pub const BYTE_SIZE: usize = 168;

    /// Serializes `MoeW4a16DownMbHcInjectParams` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 168] {
        let mut out = [0u8; 168];
        out[0..8].copy_from_slice(&self.x_mid.to_le_bytes());
        out[8..16].copy_from_slice(&self.experts_qw.to_le_bytes());
        out[16..24].copy_from_slice(&self.experts_sc.to_le_bytes());
        out[24..32].copy_from_slice(&self.group_slots.to_le_bytes());
        out[32..40].copy_from_slice(&self.group_tok_cnt.to_le_bytes());
        out[40..48].copy_from_slice(&self.tok_hot_cnt.to_le_bytes());
        out[48..56].copy_from_slice(&self.group_pair_ids.to_le_bytes());
        out[56..64].copy_from_slice(&self.group_tok_wts.to_le_bytes());
        out[64..72].copy_from_slice(&self.x_hc.to_le_bytes());
        out[72..80].copy_from_slice(&self.mlp_post.to_le_bytes());
        out[80..88].copy_from_slice(&self.shared_out.to_le_bytes());
        out[88..96].copy_from_slice(&self.sh_post.to_le_bytes());
        out[96..104].copy_from_slice(&self.shared_mid.to_le_bytes());
        out[104..112].copy_from_slice(&self.shared_dn_qw.to_le_bytes());
        out[112..120].copy_from_slice(&self.shared_dn_sc.to_le_bytes());
        out[120..128].copy_from_slice(&self.expert_qw_stride.to_le_bytes());
        out[128..136].copy_from_slice(&self.expert_sc_stride.to_le_bytes());
        out[136..140].copy_from_slice(&self.num_k_groups.to_le_bytes());
        out[140..144].copy_from_slice(&self.num_n_tiles.to_le_bytes());
        out[144..148].copy_from_slice(&self.num_groups.to_le_bytes());
        out[148..152].copy_from_slice(&self.inter.to_le_bytes());
        out[152..156].copy_from_slice(&self.hidden.to_le_bytes());
        out[156..160].copy_from_slice(&self.mlp_post_stride.to_le_bytes());
        out[160..164].copy_from_slice(&self.sh_post_stride.to_le_bytes());
        out[164..168].copy_from_slice(&self.pad.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<MoeW4a16DownMbHcInjectParams>() == 168);
    assert!(core::mem::align_of::<MoeW4a16DownMbHcInjectParams>() == 8);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, x_mid) == 0);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, experts_qw) == 8);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, experts_sc) == 16);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, group_slots) == 24);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, group_tok_cnt) == 32);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, tok_hot_cnt) == 40);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, group_pair_ids) == 48);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, group_tok_wts) == 56);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, x_hc) == 64);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, mlp_post) == 72);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, shared_out) == 80);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, sh_post) == 88);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, shared_mid) == 96);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, shared_dn_qw) == 104);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, shared_dn_sc) == 112);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, expert_qw_stride) == 120);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, expert_sc_stride) == 128);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, num_k_groups) == 136);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, num_n_tiles) == 140);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, num_groups) == 144);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, inter) == 148);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, hidden) == 152);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, mlp_post_stride) == 156);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, sh_post_stride) == 160);
    assert!(core::mem::offset_of!(MoeW4a16DownMbHcInjectParams, pad) == 164);
};

/// 136-byte by-value parameter block for `launch_dhc4_{q8_}fused_norm_down_silu_rows`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Dhc4NormDownSiluParams {
    /// Input 4-stream FP16 HC tensor `[m, 4, hidden]`.
    pub x_hc: u64,
    /// FP32 RMSNorm weights `[4, hidden]`.
    pub hc_norm_w: u64,
    /// Optional FP16 post-injection projection weights.
    pub inject_w_f16: u64,
    /// Packed `W4A16_G128` or `Q8_0_G128` down weights.
    pub down_w: u64,
    /// FP16 group scales for `down_w`.
    pub down_s: u64,
    /// Output FP16 normalized 4-stream tensor.
    pub out_normed: u64,
    /// Output FP16 SiLU-activated padded low-rank activations.
    pub out_mid_pad: u64,
    /// Optional FP32 HC post-injection weights output.
    pub out_post: u64,
    /// Optional previous block FP16 output for fused inject.
    pub prev_block_out: u64,
    /// Optional previous block FP32 HC post weights.
    pub prev_h_post: u64,
    /// Optional FP16 injected HC writeback buffer.
    pub x_hc_injected_out: u64,
    /// Per-stream hidden dimension.
    pub hidden: i32,
    /// `lowrank / 16`.
    pub num_down_tiles: i32,
    /// Padded low-rank stride.
    pub up_k_pad: i32,
    /// Unpadded low-rank dimension.
    pub lowrank: i32,
    /// `4 * hidden`.
    pub hc_h: i32,
    /// `hc_h / 128`.
    pub num_k_groups: i32,
    /// Non-zero when `prev_block_out` and `prev_h_post` are active.
    pub has_prev: u32,
    /// Non-zero to write injected HC tensor to `x_hc_injected_out`.
    pub write_prev: u32,
    /// Non-zero when `inject_w_f16` and `out_post` are active.
    pub do_inject: u32,
    /// `1.0f / hidden`.
    pub inv_h: f32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Explicit trailing alignment padding (must be 0).
    pub pad: u32,
}

impl Dhc4NormDownSiluParams {
    /// Exact C++ ABI byte size of `Dhc4NormDownSiluParams`.
    pub const BYTE_SIZE: usize = 136;

    /// Serializes `Dhc4NormDownSiluParams` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 136] {
        let mut out = [0u8; 136];
        out[0..8].copy_from_slice(&self.x_hc.to_le_bytes());
        out[8..16].copy_from_slice(&self.hc_norm_w.to_le_bytes());
        out[16..24].copy_from_slice(&self.inject_w_f16.to_le_bytes());
        out[24..32].copy_from_slice(&self.down_w.to_le_bytes());
        out[32..40].copy_from_slice(&self.down_s.to_le_bytes());
        out[40..48].copy_from_slice(&self.out_normed.to_le_bytes());
        out[48..56].copy_from_slice(&self.out_mid_pad.to_le_bytes());
        out[56..64].copy_from_slice(&self.out_post.to_le_bytes());
        out[64..72].copy_from_slice(&self.prev_block_out.to_le_bytes());
        out[72..80].copy_from_slice(&self.prev_h_post.to_le_bytes());
        out[80..88].copy_from_slice(&self.x_hc_injected_out.to_le_bytes());
        out[88..92].copy_from_slice(&self.hidden.to_le_bytes());
        out[92..96].copy_from_slice(&self.num_down_tiles.to_le_bytes());
        out[96..100].copy_from_slice(&self.up_k_pad.to_le_bytes());
        out[100..104].copy_from_slice(&self.lowrank.to_le_bytes());
        out[104..108].copy_from_slice(&self.hc_h.to_le_bytes());
        out[108..112].copy_from_slice(&self.num_k_groups.to_le_bytes());
        out[112..116].copy_from_slice(&self.has_prev.to_le_bytes());
        out[116..120].copy_from_slice(&self.write_prev.to_le_bytes());
        out[120..124].copy_from_slice(&self.do_inject.to_le_bytes());
        out[124..128].copy_from_slice(&self.inv_h.to_le_bytes());
        out[128..132].copy_from_slice(&self.eps.to_le_bytes());
        out[132..136].copy_from_slice(&self.pad.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<Dhc4NormDownSiluParams>() == 136);
    assert!(core::mem::align_of::<Dhc4NormDownSiluParams>() == 8);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, x_hc) == 0);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, hc_norm_w) == 8);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, inject_w_f16) == 16);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, down_w) == 24);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, down_s) == 32);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, out_normed) == 40);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, out_mid_pad) == 48);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, out_post) == 56);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, prev_block_out) == 64);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, prev_h_post) == 72);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, x_hc_injected_out) == 80);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, hidden) == 88);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, num_down_tiles) == 92);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, up_k_pad) == 96);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, lowrank) == 100);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, hc_h) == 104);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, num_k_groups) == 108);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, has_prev) == 112);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, write_prev) == 116);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, do_inject) == 120);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, inv_h) == 124);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, eps) == 128);
    assert!(core::mem::offset_of!(Dhc4NormDownSiluParams, pad) == 132);
};

/// 128-byte by-value parameter block for `launch_gdn_recurrent_batched` and `launch_gdn_recurrent_batched_pingpong`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GdnRecurrentBatchedParams {
    /// Input FP16 Conv1D+SiLU QKV activations `[m, qkv_stride]`.
    pub qkv_conv: u64,
    /// Optional FP16 output gate tensor `[m, v_dim]`.
    pub z: u64,
    /// Input FP16 decay-gate `a` projections `[m, num_v_heads]`.
    pub a: u64,
    /// Input FP16 update-gate `b` projections `[m, num_v_heads]`.
    pub b: u64,
    /// FP32 per-head log-decay parameters `[num_v_heads]`.
    pub a_log: u64,
    /// FP32 per-head dt bias `[num_v_heads]`.
    pub dt_bias: u64,
    /// FP32 per-V-head RMSNorm weights `[128]`.
    pub norm_w: u64,
    /// Input FP32 recurrent state `[num_v_heads, 128, 128]`.
    pub rec_src: u64,
    /// Output FP32 recurrent state (equals `rec_src` for in-place, `rec_spec` for ping-pong).
    pub rec_dst: u64,
    /// Output FP16 gated RMSNorm activations `[m, v_dim]`.
    pub out: u64,
    /// `num_k_heads * 128`.
    pub q_dim: u64,
    /// `num_v_heads * 128`.
    pub v_dim: u64,
    /// `2 * q_dim + v_dim`.
    pub qkv_stride: u64,
    /// `num_v_heads / num_k_heads`.
    pub kv_ratio: i32,
    /// Batch token count (`1..=8`).
    pub m: i32,
    /// Number of value heads.
    pub num_v_heads: i32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Query inverse-sqrt scaling factor.
    pub q_scale: f32,
    /// Explicit trailing alignment padding (must be 0).
    pub pad: u32,
}

impl GdnRecurrentBatchedParams {
    /// Exact C++ ABI byte size of `GdnRecurrentBatchedParams`.
    pub const BYTE_SIZE: usize = 128;

    /// Serializes `GdnRecurrentBatchedParams` into little-endian bytes for `LaunchArgs::pod_bytes`.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; 128] {
        let mut out = [0u8; 128];
        out[0..8].copy_from_slice(&self.qkv_conv.to_le_bytes());
        out[8..16].copy_from_slice(&self.z.to_le_bytes());
        out[16..24].copy_from_slice(&self.a.to_le_bytes());
        out[24..32].copy_from_slice(&self.b.to_le_bytes());
        out[32..40].copy_from_slice(&self.a_log.to_le_bytes());
        out[40..48].copy_from_slice(&self.dt_bias.to_le_bytes());
        out[48..56].copy_from_slice(&self.norm_w.to_le_bytes());
        out[56..64].copy_from_slice(&self.rec_src.to_le_bytes());
        out[64..72].copy_from_slice(&self.rec_dst.to_le_bytes());
        out[72..80].copy_from_slice(&self.out.to_le_bytes());
        out[80..88].copy_from_slice(&self.q_dim.to_le_bytes());
        out[88..96].copy_from_slice(&self.v_dim.to_le_bytes());
        out[96..104].copy_from_slice(&self.qkv_stride.to_le_bytes());
        out[104..108].copy_from_slice(&self.kv_ratio.to_le_bytes());
        out[108..112].copy_from_slice(&self.m.to_le_bytes());
        out[112..116].copy_from_slice(&self.num_v_heads.to_le_bytes());
        out[116..120].copy_from_slice(&self.eps.to_le_bytes());
        out[120..124].copy_from_slice(&self.q_scale.to_le_bytes());
        out[124..128].copy_from_slice(&self.pad.to_le_bytes());
        out
    }
}

const _: () = {
    assert!(core::mem::size_of::<GdnRecurrentBatchedParams>() == 128);
    assert!(core::mem::align_of::<GdnRecurrentBatchedParams>() == 8);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, qkv_conv) == 0);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, z) == 8);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, a) == 16);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, b) == 24);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, a_log) == 32);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, dt_bias) == 40);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, norm_w) == 48);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, rec_src) == 56);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, rec_dst) == 64);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, out) == 72);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, q_dim) == 80);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, v_dim) == 88);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, qkv_stride) == 96);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, kv_ratio) == 104);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, m) == 108);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, num_v_heads) == 112);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, eps) == 116);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, q_scale) == 120);
    assert!(core::mem::offset_of!(GdnRecurrentBatchedParams, pad) == 124);
};
