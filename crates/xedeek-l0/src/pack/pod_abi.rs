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
