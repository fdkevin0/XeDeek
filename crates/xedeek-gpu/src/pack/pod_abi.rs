//! Generated `#[repr(C)]` host-device kernel POD ABI structs.
//!
//! `@generated` by `scripts/gen_kernel_pod_abi.py` from `src/kernels/pod_abi.toml`.
//! Do not edit by hand; run `python3 scripts/gen_kernel_pod_abi.py`.

#![allow(
    dead_code,
    clippy::wrong_self_convention,
    reason = "Generated host-device kernel POD ABI structs from src/kernels/pod_abi.toml"
)]

/// Crate-internal reflection metadata for generated POD kernel parameter structs.
pub(crate) trait PodAbi {
    /// `(field_name, byte_offset)` pairs for every device-pointer field in this struct.
    const PTR_FIELDS: &'static [(&'static str, usize)];
    /// Appends little-endian ABI bytes for `LaunchArgs::pod_struct`.
    fn write_le_bytes(&self, out: &mut Vec<u8>);
}

macro_rules! pod_abi_struct {
    (
        $(#[$meta:meta])*
        pub struct $name:ident (size = $size:literal, align = $align:literal, ptrs = [$(($pname:literal, $poff:literal)),* $(,)?]) {
            $($off:literal..$end:literal => $(#[$fmeta:meta])* $field:ident: $ty:ty),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[repr(C)]
        #[derive(Debug, Clone, Copy, Default, PartialEq)]
        pub struct $name {
            $(
                $(#[$fmeta])*
                pub $field: $ty,
            )*
        }

        impl $name {
            /// Exact C++ ABI byte size.
            pub const BYTE_SIZE: usize = $size;

            /// Serializes into little-endian bytes for `LaunchArgs::pod_bytes`.
            #[must_use]
            pub fn to_le_bytes(&self) -> [u8; $size] {
                let mut out = [0u8; $size];
                $(out[$off..$end].copy_from_slice(&self.$field.to_le_bytes());)*
                out
            }
        }

        impl PodAbi for $name {
            const PTR_FIELDS: &'static [(&'static str, usize)] = &[$(($pname, $poff)),*];

            #[inline]
            fn write_le_bytes(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
        }

        const _: () = {
            assert!(core::mem::size_of::<$name>() == $size);
            assert!(core::mem::align_of::<$name>() == $align);
            $(assert!(core::mem::offset_of!($name, $field) == $off);)*
        };
    };
}

pod_abi_struct! {
    /// 40-byte by-value 3-way planar split output descriptor for W4A16_G128 linear kernels.
    pub struct PlanarSplit3 (size = 40, align = 8, ptrs = [("y0_addr", 0), ("y1_addr", 8), ("y2_addr", 16)]) {
        0..8 => #[doc = "Base USM device address for split output 0."] y0_addr: u64,
        8..16 => #[doc = "Base USM device address for split output 1 (0 if unused)."] y1_addr: u64,
        16..24 => #[doc = "Base USM device address for split output 2 (0 if unused)."] y2_addr: u64,
        24..28 => #[doc = "Output columns written to `y0`."] n0: i32,
        28..32 => #[doc = "Output columns written to `y1`."] n1: i32,
        32..36 => #[doc = "Output columns written to `y2`."] n2: i32,
        36..40 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

/// Byte size of C++ `DeviceHotBatchMeta` (13,860-byte device-side POD metadata for M=1..8 grouped hot-expert MoE dispatch.)
pub const DEVICE_HOT_BATCH_META_BYTES: usize = 13860;

pod_abi_struct! {
    /// 24-byte per-layer device pointer table entry for fused multi-layer GDN replay.
    pub struct GdnReplayLayerPtrs (size = 24, align = 8, ptrs = [("conv_w", 0), ("a_log", 8), ("dt_bias", 16)]) {
        0..8 => #[doc = "Device pointer to `[4, channels]` FP32 conv weights."] conv_w: u64,
        8..16 => #[doc = "Device pointer to `[num_v_heads]` FP32 log-decay."] a_log: u64,
        16..24 => #[doc = "Device pointer to `[num_v_heads]` FP32 dt bias."] dt_bias: u64,
    }
}

pod_abi_struct! {
    /// 16-byte device step buffer for QSA graph-captured indexer & sparse gather attention.
    pub struct QsaStepBuffer (size = 16, align = 4, ptrs = []) {
        0..4 => #[doc = "Current token position (0-based)."] pos: i32,
        4..8 => #[doc = "Total KV tokens available (`pos + 1`)."] n_kv: i32,
        8..12 => #[doc = "Compressed indexer blocks (`ceil(n_kv / compress)`)."] n_bid: i32,
        12..16 => #[doc = "Selected sparse KV token count written by indexer (`<= budget`)."] width: i32,
    }
}

pod_abi_struct! {
    /// 136-byte by-value parameter block shared by head_dim=128 `launch_fused_qknorm_rope_kvwrite_impl` and head_dim=256 `launch_qwen38_qknorm_prope_kvwrite_impl` (runtime QK-norm & `KvQuantMode`).
    pub struct FusedQknormRopeKvwriteParams (size = 136, align = 8, ptrs = [("qkv", 0), ("q_norm", 8), ("k_norm", 16), ("rope_cos", 24), ("rope_sin", 32), ("q_out", 40), ("page_table", 48), ("k_pages", 56), ("k_scales", 64), ("v_pages", 72), ("v_scales", 80), ("pos_start_dev", 88)]) {
        0..8 => #[doc = "Input FP16 packed QKV buffer `[m, qkv_dim]`."] qkv: u64,
        8..16 => #[doc = "Optional FP32 Q RMSNorm weights `[head_dim]` (0 if disabled)."] q_norm: u64,
        16..24 => #[doc = "Optional FP32 K RMSNorm weights `[head_dim]` (0 if disabled)."] k_norm: u64,
        24..32 => #[doc = "FP32 RoPE cosine table `[max_ctx, half_rot]`."] rope_cos: u64,
        32..40 => #[doc = "FP32 RoPE sine table `[max_ctx, half_rot]`."] rope_sin: u64,
        40..48 => #[doc = "Output FP16 rotated/normalized Q buffer `[m, q_dim]`."] q_out: u64,
        48..56 => #[doc = "Logical-to-physical KV page table (`int32_t[]`)."] page_table: u64,
        56..64 => #[doc = "Quantized K paged cache storage (`int8_t[]`)."] k_pages: u64,
        64..72 => #[doc = "FP16 K per-head quantization scales."] k_scales: u64,
        72..80 => #[doc = "Quantized V paged cache storage (`int8_t[]`)."] v_pages: u64,
        80..88 => #[doc = "FP16 V per-head quantization scales."] v_scales: u64,
        88..96 => #[doc = "Optional device pointer holding `pos_start` (`0` uses `pos_start_imm`)."] pos_start_dev: u64,
        96..100 => #[doc = "Total heads processed per token (`n_heads + 2 * n_kv_heads`)."] total_heads: i32,
        100..104 => #[doc = "Immediate starting token position when `pos_start_dev == 0`."] pos_start_imm: i32,
        104..108 => #[doc = "Packed QKV row stride in FP16 elements (`q_dim + 2 * kv_dim`)."] qkv_dim: i32,
        108..112 => #[doc = "Number of query attention heads."] n_heads: i32,
        112..116 => #[doc = "Query output row stride in FP16 elements (`n_heads * head_dim`)."] q_dim: i32,
        116..120 => #[doc = "Number of KV attention heads."] n_kv_heads: i32,
        120..124 => #[doc = "KV slice width in FP16 elements (`n_kv_heads * head_dim`)."] kv_dim: i32,
        124..128 => #[doc = "RMSNorm epsilon."] eps: f32,
        128..132 => #[doc = "Runtime flags: bits `[1:0]` = `KvQuantMode`."] flags: u32,
        132..136 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 72-byte by-value parameter block for `launch_eagle3_dual_rmsnorm_concat` (fast & generic variants).
    pub struct Eagle3DualRmsnormConcatParams (size = 72, align = 8, ptrs = [("h_state", 0), ("embed", 8), ("hidden_ln_w", 16), ("input_ln_w", 24), ("qkv_in_2h", 32), ("residual_out", 40)]) {
        0..8 => #[doc = "Input FP16 target hidden state `[m, hidden]`."] h_state: u64,
        8..16 => #[doc = "Input FP16 token embedding `[m, hidden]`."] embed: u64,
        16..24 => #[doc = "FP32 hidden-state RMSNorm weights `[hidden]`."] hidden_ln_w: u64,
        24..32 => #[doc = "FP32 embedding RMSNorm weights `[hidden]`."] input_ln_w: u64,
        32..40 => #[doc = "Output FP16 concatenated buffer `[m, 2 * hidden]`."] qkv_in_2h: u64,
        40..48 => #[doc = "Optional FP16 residual output `[m, hidden]` (0 if unused)."] residual_out: u64,
        48..52 => #[doc = "Hidden dimension per stream."] hidden: i32,
        52..56 => #[doc = "Vectorized chunks per row (`hidden / 64` fast or `hidden / 32` generic)."] chunks: i32,
        56..60 => #[doc = "Precomputed `1.0f / hidden`."] inv_hidden: f32,
        60..64 => #[doc = "RMSNorm epsilon."] eps: f32,
        64..68 => #[doc = "Non-zero to write post-norm hidden into `residual_out`."] norm_before_residual: u32,
        68..72 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 104-byte by-value parameter block for Layer-1 `launch_real_ple_gate_conv_add`.
    pub struct RealPleGateConvAddParams (size = 104, align = 8, ptrs = [("ple_key", 0), ("ple_val", 8), ("x_hc_inout", 16), ("norm_key_w", 24), ("norm_query_w", 32), ("norm_conv_w", 40), ("conv_w", 48), ("conv_hist", 56)]) {
        0..8 => #[doc = "Input FP16 PLE key tensor `[4, hidden]`."] ple_key: u64,
        8..16 => #[doc = "Input FP16 PLE value tensor `[4, hidden]`."] ple_val: u64,
        16..24 => #[doc = "In-place FP16 4-stream HC tensor `[4, hidden]`."] x_hc_inout: u64,
        24..32 => #[doc = "FP32 key RMSNorm weights `[4, hidden]`."] norm_key_w: u64,
        32..40 => #[doc = "FP32 query RMSNorm weights `[4, hidden]`."] norm_query_w: u64,
        40..48 => #[doc = "FP32 conv RMSNorm weights `[4, hidden]`."] norm_conv_w: u64,
        48..56 => #[doc = "FP32 dilated-3 Conv1D weights `[4, 4 * hidden]`."] conv_w: u64,
        56..64 => #[doc = "FP32 10-slot conv history ring `[10, 4 * hidden]`."] conv_hist: u64,
        64..72 => #[doc = "Total HC elements per ring slot (`4 * hidden`)."] hc_h: u64,
        72..76 => #[doc = "Per-stream hidden size."] hidden: i32,
        76..80 => #[doc = "Current ring slot (`pos % 10`)."] slot_cur: i32,
        80..84 => #[doc = "Delayed ring slot `pos - 3` (`-1` if `< 0`)."] slot_m3: i32,
        84..88 => #[doc = "Delayed ring slot `pos - 6` (`-1` if `< 0`)."] slot_m6: i32,
        88..92 => #[doc = "Delayed ring slot `pos - 9` (`-1` if `< 0`)."] slot_m9: i32,
        92..96 => #[doc = "Precomputed `1.0f / hidden`."] inv_h: f32,
        96..100 => #[doc = "RMSNorm epsilon."] eps: f32,
        100..104 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 184-byte by-value parameter block for `launch_inkling_attn_decode{_q8}_impl` (FP16/Q8, proj/direct, SK=1/4/8/16).
    pub struct SwaAttnDecodeParams (size = 184, align = 8, ptrs = [("q_in", 0), ("r_in", 8), ("gate_in", 16), ("k_cache", 24), ("v_cache", 32), ("k_scales", 40), ("v_scales", 48), ("q_clip_scale", 56), ("rel_logits_proj", 64), ("rel_clip_scale", 72), ("sinks", 80), ("out", 88), ("pos_dev", 96)]) {
        0..8 => #[doc = "Query FP16 input `[num_heads, 128]`."] q_in: u64,
        8..16 => #[doc = "Optional relative-position query FP16 input."] r_in: u64,
        16..24 => #[doc = "Optional FP16 attention output gate."] gate_in: u64,
        24..32 => #[doc = "K cache (FP16 or INT8 when Q8)."] k_cache: u64,
        32..40 => #[doc = "V cache (FP16 or INT8 when Q8)."] v_cache: u64,
        40..48 => #[doc = "FP32 K per-head scales (0 for FP16 KV)."] k_scales: u64,
        48..56 => #[doc = "FP32 V per-head scales (0 for FP16 KV)."] v_scales: u64,
        56..64 => #[doc = "Optional FP16 query clip scale."] q_clip_scale: u64,
        64..72 => #[doc = "Optional FP16 projected relative logits."] rel_logits_proj: u64,
        72..80 => #[doc = "Optional FP16 relative clip scale."] rel_clip_scale: u64,
        80..88 => #[doc = "Optional FP16 attention sink logits."] sinks: u64,
        88..96 => #[doc = "Attention FP16 output `[num_heads, 128]`."] out: u64,
        96..104 => #[doc = "Optional device pointer holding `pos` (0 uses `pos_imm`)."] pos_dev: u64,
        104..112 => #[doc = "KV cache element stride per token slot (`num_kv_heads * 128`)."] slot_stride: u64,
        112..120 => #[doc = "Q8 scale stride per token slot (`num_kv_heads`, 0 for FP16)."] scale_slot_stride: u64,
        120..124 => #[doc = "`num_heads / num_kv_heads`."] gqa_ratio: i32,
        124..128 => #[doc = "Immediate current token position."] pos_imm: i32,
        128..132 => #[doc = "Immediate active attention window length."] win_len_imm: i32,
        132..136 => #[doc = "Immediate window start token index."] start_t_imm: i32,
        136..140 => #[doc = "Sliding window size (`0` if unbounded)."] swa_window: i32,
        140..144 => #[doc = "Relative-position projection dimension."] d_rel: i32,
        144..148 => #[doc = "Ring-buffer KV slot capacity."] max_kv_slots: i32,
        148..152 => #[doc = "Effective relative position extent."] rel_ext: i32,
        152..156 => #[doc = "Number of relative-position buckets."] num_buckets: i32,
        156..160 => #[doc = "Non-zero for sliding-window local attention."] is_local: u32,
        160..164 => #[doc = "Non-zero for global full-context attention."] is_global: u32,
        164..168 => #[doc = "Immediate log-scaled attention factor."] attn_scale_imm: f32,
        168..172 => #[doc = "Inverse log floor for dynamic length scaling."] inv_log_floor: f32,
        172..176 => #[doc = "`1.0f / sqrt(128.0f)`."] inv_sqrt_d: f32,
        176..180 => #[doc = "Optional QK logit clip threshold."] qk_clip: f32,
        180..184 => #[doc = "Optional relative-bias clip threshold."] rel_clip: f32,
    }
}

pod_abi_struct! {
    /// 192-byte by-value parameter block for `launch_inkling_attn_verify{_q8}_impl` (FP16/Q8, proj/direct, SK=1/4/8/16).
    pub struct SwaAttnVerifyParams (size = 192, align = 8, ptrs = [("q_in", 0), ("r_in", 8), ("gate_in", 16), ("k_cache", 24), ("v_cache", 32), ("k_scales", 40), ("v_scales", 48), ("q_clip_scale", 56), ("rel_logits_proj", 64), ("rel_clip_scale", 72), ("sinks", 80), ("out", 88)]) {
        0..8 => #[doc = "Batched FP16 queries `[m, q_stride]`."] q_in: u64,
        8..16 => #[doc = "Optional batched FP16 relative queries."] r_in: u64,
        16..24 => #[doc = "Optional batched FP16 attention output gate."] gate_in: u64,
        24..32 => #[doc = "K cache (FP16 or INT8 when Q8)."] k_cache: u64,
        32..40 => #[doc = "V cache (FP16 or INT8 when Q8)."] v_cache: u64,
        40..48 => #[doc = "FP32 K per-head scales (0 for FP16 KV)."] k_scales: u64,
        48..56 => #[doc = "FP32 V per-head scales (0 for FP16 KV)."] v_scales: u64,
        56..64 => #[doc = "Optional FP16 query clip scale."] q_clip_scale: u64,
        64..72 => #[doc = "Optional FP16 projected relative logits."] rel_logits_proj: u64,
        72..80 => #[doc = "Optional FP16 relative clip scale."] rel_clip_scale: u64,
        80..88 => #[doc = "Optional batched FP16 attention sink logits."] sinks: u64,
        88..96 => #[doc = "Batched FP16 attention output `[m, num_heads * 128]`."] out: u64,
        96..104 => #[doc = "KV cache element stride per token slot (`num_kv_heads * 128`)."] slot_stride: u64,
        104..112 => #[doc = "Q8 scale stride per token slot (`num_kv_heads`, 0 for FP16)."] scale_slot_stride: u64,
        112..120 => #[doc = "Output FP16 element stride per token (`num_heads * 128`)."] out_tok_stride: u64,
        120..124 => #[doc = "Number of query heads."] num_heads: i32,
        124..128 => #[doc = "`num_heads / num_kv_heads`."] gqa_ratio: i32,
        128..132 => #[doc = "Starting token position for batch row 0."] pos_start: i32,
        132..136 => #[doc = "Sliding window size (`0` if unbounded)."] swa_window: i32,
        136..140 => #[doc = "FP16 row stride of `q_in`."] q_stride: i32,
        140..144 => #[doc = "FP16 row stride of `r_in`."] r_stride: i32,
        144..148 => #[doc = "FP16 row stride of `gate_in`."] gate_stride: i32,
        148..152 => #[doc = "FP16 row stride of `sinks`."] sinks_stride: i32,
        152..156 => #[doc = "Relative-position projection dimension."] d_rel: i32,
        156..160 => #[doc = "Ring-buffer KV slot capacity."] max_kv_slots: i32,
        160..164 => #[doc = "Effective relative position extent."] rel_ext: i32,
        164..168 => #[doc = "Number of relative-position buckets."] num_buckets: i32,
        168..172 => #[doc = "Non-zero for sliding-window local attention."] is_local: u32,
        172..176 => #[doc = "Non-zero for global full-context attention."] is_global: u32,
        176..180 => #[doc = "Inverse log floor for dynamic length scaling."] inv_log_floor: f32,
        180..184 => #[doc = "`1.0f / sqrt(128.0f)`."] inv_sqrt_d: f32,
        184..188 => #[doc = "Optional QK logit clip threshold."] qk_clip: f32,
        188..192 => #[doc = "Optional relative-bias clip threshold."] rel_clip: f32,
    }
}

pod_abi_struct! {
    /// 192-byte by-value parameter block for fused `launch_qwen38_qknorm_prope_kvwrite_with_idx_impl` (runtime QK-norm & `KvQuantMode`).
    pub struct QknormPropeKvwriteWithIdxParams (size = 192, align = 8, ptrs = [("qkv", 0), ("q_norm", 8), ("k_norm", 16), ("rope_cos", 24), ("rope_sin", 32), ("q_out", 40), ("k_pages", 48), ("k_scales", 56), ("v_pages", 64), ("v_scales", 72), ("page_table", 80), ("pos_start_dev", 88), ("idx_qk_f16", 96), ("idx_q_norm", 104), ("idx_k_norm", 112), ("q_idx_out", 120), ("k_idx_cache", 128)]) {
        0..8 => #[doc = "Input FP16 packed QKV buffer `[m, qkv_dim]`."] qkv: u64,
        8..16 => #[doc = "Optional FP32 Q RMSNorm weights `[256]`."] q_norm: u64,
        16..24 => #[doc = "Optional FP32 K RMSNorm weights `[256]`."] k_norm: u64,
        24..32 => #[doc = "FP32 partial-RoPE cosine table."] rope_cos: u64,
        32..40 => #[doc = "FP32 partial-RoPE sine table."] rope_sin: u64,
        40..48 => #[doc = "Output FP16 rotated Q buffer `[m, q_dim]`."] q_out: u64,
        48..56 => #[doc = "INT8 paged K cache storage."] k_pages: u64,
        56..64 => #[doc = "FP16 paged K per-head quantization scales."] k_scales: u64,
        64..72 => #[doc = "INT8 paged V cache storage."] v_pages: u64,
        72..80 => #[doc = "FP16 paged V per-head quantization scales."] v_scales: u64,
        80..88 => #[doc = "Logical-to-physical KV page table."] page_table: u64,
        88..96 => #[doc = "Optional device pointer holding `pos_start`."] pos_start_dev: u64,
        96..104 => #[doc = "Input QSA indexer QK FP16 buffer."] idx_qk_f16: u64,
        104..112 => #[doc = "Optional FP32 indexer Q RMSNorm weights."] idx_q_norm: u64,
        112..120 => #[doc = "Optional FP32 indexer K RMSNorm weights."] idx_k_norm: u64,
        120..128 => #[doc = "Optional FP32 indexer Q output buffer."] q_idx_out: u64,
        128..136 => #[doc = "Optional FP32 indexer K compressed cache buffer."] k_idx_cache: u64,
        136..140 => #[doc = "`n_heads + 2 * n_kv_heads`."] total_heads: i32,
        140..144 => #[doc = "Immediate starting token position."] pos_start_imm: i32,
        144..148 => #[doc = "Packed QKV row stride (`q_dim + 2 * kv_dim`)."] qkv_dim: i32,
        148..152 => #[doc = "Number of query heads."] n_heads: i32,
        152..156 => #[doc = "`n_heads * 256`."] q_dim: i32,
        156..160 => #[doc = "Number of KV heads."] n_kv_heads: i32,
        160..164 => #[doc = "`n_kv_heads * 256`."] kv_dim: i32,
        164..168 => #[doc = "`ceil(total_heads / 8)`."] head_wgs: i32,
        168..172 => #[doc = "`m * head_wgs`."] qkv_wgs: i32,
        172..176 => #[doc = "Batch token count."] m: i32,
        176..180 => #[doc = "Indexer block compression factor."] idx_compress: i32,
        180..184 => #[doc = "`1.0f / idx_compress`."] inv_compress: f32,
        184..188 => #[doc = "RMSNorm epsilon."] eps: f32,
        188..192 => #[doc = "Runtime flags: bits `[1:0]` = `KvQuantMode`."] flags: u32,
    }
}

pod_abi_struct! {
    /// 152-byte by-value parameter block for dual-source USM sparse head_dim=256 GQA decode and split-KV Stage 1 (`Q8_0`/`Q4_0`/`K8V4`).
    pub struct GqaUsmSparseDecode256Params (size = 152, align = 8, ptrs = [("q_rot", 0), ("attn_gate", 8), ("k_pages_v", 16), ("k_scales_v", 24), ("v_pages_v", 32), ("v_scales_v", 40), ("page_table_v", 48), ("k_pages_h", 56), ("k_scales_h", 64), ("v_pages_h", 72), ("v_scales_h", 80), ("page_table_h", 88), ("row_slots", 96), ("row_counts", 104), ("out", 112)]) {
        0..8 => #[doc = "Rotated FP16 queries `[m, q_dim]`."] q_rot: u64,
        8..16 => #[doc = "Optional FP16 attention output gate (unused in split-S1)."] attn_gate: u64,
        16..24 => #[doc = "VRAM tier INT8 K pages."] k_pages_v: u64,
        24..32 => #[doc = "VRAM tier FP16 K scales."] k_scales_v: u64,
        32..40 => #[doc = "VRAM tier INT8 V pages."] v_pages_v: u64,
        40..48 => #[doc = "VRAM tier FP16 V scales."] v_scales_v: u64,
        48..56 => #[doc = "VRAM tier logical-to-physical page table."] page_table_v: u64,
        56..64 => #[doc = "Host USM tier INT8 K pages."] k_pages_h: u64,
        64..72 => #[doc = "Host USM tier FP16 K scales."] k_scales_h: u64,
        72..80 => #[doc = "Host USM tier INT8 V pages."] v_pages_h: u64,
        80..88 => #[doc = "Host USM tier FP16 V scales."] v_scales_h: u64,
        88..96 => #[doc = "Host USM tier logical-to-physical page table."] page_table_h: u64,
        96..104 => #[doc = "Selected sparse token slots per row."] row_slots: u64,
        104..112 => #[doc = "Active sparse slot counts per row."] row_counts: u64,
        112..120 => #[doc = "Output buffer (`attn_out` FP16 for 1-stage, `split_scratch` FP32 for split-S1)."] out: u64,
        120..124 => #[doc = "Batch token count."] m: i32,
        124..128 => #[doc = "Number of query heads."] n_heads: i32,
        128..132 => #[doc = "Number of KV heads."] n_kv_heads: i32,
        132..136 => #[doc = "`n_heads / n_kv_heads`."] gqa_ratio: i32,
        136..140 => #[doc = "`n_heads * 256`."] q_dim: i32,
        140..144 => #[doc = "Row stride in `row_slots`."] row_slot_stride: i32,
        144..148 => #[doc = "Token capacity of the VRAM KV tier."] vram_cap_tokens: i32,
        148..152 => #[doc = "Runtime flags: bits `[1:0]` = `AttnGateType`."] flags: u32,
    }
}

pod_abi_struct! {
    /// 144-byte by-value parameter block shared by MoE router Stage-2 Top-K (`M=1` fast, batched, `DeviceHotBatchMeta`, & prefill).
    pub struct MoeRouter512Stage2Params (size = 144, align = 8, ptrs = [("x", 0), ("logits_scratch", 8), ("out_ids", 16), ("out_wts", 24), ("out_k_eff", 32), ("shared_gate_w", 40), ("mlp_hc_post", 48), ("out_shared_hc_post", 56), ("slot_table_layer", 64), ("out_hot_slots", 72), ("out_hot_wts", 80), ("out_batch_meta", 88)]) {
        0..8 => #[doc = "Input FP16 activations `[m, hidden]`."] x: u64,
        8..16 => #[doc = "Stage-1 router FP32 logits `[m, num_experts]`."] logits_scratch: u64,
        16..24 => #[doc = "Output selected expert IDs `[m, top_k]`."] out_ids: u64,
        24..32 => #[doc = "Output routing weights `[m, top_k]`."] out_wts: u64,
        32..40 => #[doc = "Optional output effective-K buffer `[m]`."] out_k_eff: u64,
        40..48 => #[doc = "Optional FP16 shared-expert gate weight `[hidden]`."] shared_gate_w: u64,
        48..56 => #[doc = "Optional FP32 MLP HC post weights."] mlp_hc_post: u64,
        56..64 => #[doc = "Optional FP32 scaled shared-expert HC post output."] out_shared_hc_post: u64,
        64..72 => #[doc = "Optional per-layer hot expert slot table `[num_experts]`."] slot_table_layer: u64,
        72..80 => #[doc = "Optional packed hot VRAM slot IDs `[m, top_k]`."] out_hot_slots: u64,
        80..88 => #[doc = "Optional packed hot VRAM routing weights `[m, top_k]`."] out_hot_wts: u64,
        88..96 => #[doc = "Optional output `DeviceHotBatchMeta` buffer."] out_batch_meta: u64,
        96..100 => #[doc = "Batch/prefill token count (`>= 1`)."] m: i32,
        100..104 => #[doc = "Total routed expert count."] num_experts: i32,
        104..108 => #[doc = "Hidden dimension."] hidden: i32,
        108..112 => #[doc = "`hidden / 32`."] num_c32: i32,
        112..116 => #[doc = "Top-K experts selected per token."] top_k: i32,
        116..120 => #[doc = "Minimum experts kept under top-p truncation."] moe_min_k: i32,
        120..124 => #[doc = "Non-zero for sigmoid routing instead of softmax."] use_sigmoid: u32,
        124..128 => #[doc = "Non-zero to renormalize selected top-K probabilities."] norm_topk_prob: u32,
        128..132 => #[doc = "Non-zero to broadcast row-0 `mlp_hc_post` across batch rows."] broadcast_mlp_post: u32,
        132..136 => #[doc = "Post-normalization routing weight scale."] route_scale: f32,
        136..140 => #[doc = "Optional cumulative probability cutoff (`<= 0` disabled)."] moe_top_p: f32,
        140..144 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 168-byte by-value parameter block for 1-stage `M=2..4` `launch_moe_w4a16_down_mb_hc_inject_ordered`.
    pub struct MoeW4a16DownMbHcInjectParams (size = 168, align = 8, ptrs = [("x_mid", 0), ("experts_qw", 8), ("experts_sc", 16), ("group_slots", 24), ("group_tok_cnt", 32), ("tok_hot_cnt", 40), ("group_pair_ids", 48), ("group_tok_wts", 56), ("x_hc", 64), ("mlp_post", 72), ("shared_out", 80), ("sh_post", 88), ("shared_mid", 96), ("shared_dn_qw", 104), ("shared_dn_sc", 112)]) {
        0..8 => #[doc = "Input FP16 routed expert intermediate activations."] x_mid: u64,
        8..16 => #[doc = "Hot-bank packed `W4A16_G128` down weights."] experts_qw: u64,
        16..24 => #[doc = "Hot-bank FP16 down quantization scales."] experts_sc: u64,
        24..32 => #[doc = "Hot-bank slot index per active group."] group_slots: u64,
        32..40 => #[doc = "Active token count per group."] group_tok_cnt: u64,
        40..48 => #[doc = "Active hot expert count per token."] tok_hot_cnt: u64,
        48..56 => #[doc = "Flattened `(token, topk)` pair IDs."] group_pair_ids: u64,
        56..64 => #[doc = "Flattened routing weights."] group_tok_wts: u64,
        64..72 => #[doc = "In-place 4-stream FP16 HC tensor."] x_hc: u64,
        72..80 => #[doc = "FP32 MLP HC post weights."] mlp_post: u64,
        80..88 => #[doc = "Optional precomputed FP16 shared-expert output."] shared_out: u64,
        88..96 => #[doc = "Optional FP32 shared-expert HC post weights."] sh_post: u64,
        96..104 => #[doc = "Optional folded FP16 shared-expert intermediate."] shared_mid: u64,
        104..112 => #[doc = "Optional folded `W4A16_G128` shared down weights."] shared_dn_qw: u64,
        112..120 => #[doc = "Optional folded FP16 shared down scales."] shared_dn_sc: u64,
        120..128 => #[doc = "Per-expert `u32` word stride in `experts_qw`."] expert_qw_stride: u64,
        128..136 => #[doc = "Per-expert FP16 element stride in `experts_sc`."] expert_sc_stride: u64,
        136..140 => #[doc = "`inter / 128`."] num_k_groups: i32,
        140..144 => #[doc = "`hidden / 16`."] num_n_tiles: i32,
        144..148 => #[doc = "Active expert group count."] num_groups: i32,
        148..152 => #[doc = "Expert intermediate width."] inter: i32,
        152..156 => #[doc = "Hidden dimension."] hidden: i32,
        156..160 => #[doc = "Row stride of `mlp_post` (`0` broadcast or `4`)."] mlp_post_stride: i32,
        160..164 => #[doc = "Row stride of `sh_post` (`0` broadcast or `4`)."] sh_post_stride: i32,
        164..168 => #[doc = "Actual batch token count (`2..=4`)."] m: i32,
    }
}

pod_abi_struct! {
    /// 136-byte by-value parameter block for `launch_dhc4_{q8_}fused_norm_down_silu_rows`.
    pub struct Dhc4NormDownSiluParams (size = 136, align = 8, ptrs = [("x_hc", 0), ("hc_norm_w", 8), ("inject_w_f16", 16), ("down_w", 24), ("down_s", 32), ("out_normed", 40), ("out_mid_pad", 48), ("out_post", 56), ("prev_block_out", 64), ("prev_h_post", 72), ("x_hc_injected_out", 80)]) {
        0..8 => #[doc = "Input 4-stream FP16 HC tensor `[m, 4, hidden]`."] x_hc: u64,
        8..16 => #[doc = "FP32 RMSNorm weights `[4, hidden]`."] hc_norm_w: u64,
        16..24 => #[doc = "Optional FP16 post-injection projection weights."] inject_w_f16: u64,
        24..32 => #[doc = "Packed `W4A16_G128` or `Q8_0_G128` down weights."] down_w: u64,
        32..40 => #[doc = "FP16 group scales for `down_w`."] down_s: u64,
        40..48 => #[doc = "Output FP16 normalized 4-stream tensor."] out_normed: u64,
        48..56 => #[doc = "Output FP16 SiLU-activated padded low-rank activations."] out_mid_pad: u64,
        56..64 => #[doc = "Optional FP32 HC post-injection weights output."] out_post: u64,
        64..72 => #[doc = "Optional previous block FP16 output for fused inject."] prev_block_out: u64,
        72..80 => #[doc = "Optional previous block FP32 HC post weights."] prev_h_post: u64,
        80..88 => #[doc = "Optional FP16 injected HC writeback buffer."] x_hc_injected_out: u64,
        88..92 => #[doc = "Per-stream hidden dimension."] hidden: i32,
        92..96 => #[doc = "`lowrank / 16`."] num_down_tiles: i32,
        96..100 => #[doc = "Padded low-rank stride."] up_k_pad: i32,
        100..104 => #[doc = "Unpadded low-rank dimension."] lowrank: i32,
        104..108 => #[doc = "`4 * hidden`."] hc_h: i32,
        108..112 => #[doc = "`hc_h / 128`."] num_k_groups: i32,
        112..116 => #[doc = "Non-zero when `prev_block_out` and `prev_h_post` are active."] has_prev: u32,
        116..120 => #[doc = "Non-zero to write injected HC tensor to `x_hc_injected_out`."] write_prev: u32,
        120..124 => #[doc = "Non-zero when `inject_w_f16` and `out_post` are active."] do_inject: u32,
        124..128 => #[doc = "`1.0f / hidden`."] inv_h: f32,
        128..132 => #[doc = "RMSNorm epsilon."] eps: f32,
        132..136 => #[doc = "Actual batch token count (`1..=8`)."] m: i32,
    }
}

pod_abi_struct! {
    /// 128-byte by-value parameter block shared by `launch_gdn_recurrent_{m1,m2_pingpong,batched,batched_pingpong}` and `launch_gdn_chunked_prefill_impl`.
    pub struct GdnRecurrentBatchedParams (size = 128, align = 8, ptrs = [("qkv_conv", 0), ("z", 8), ("a", 16), ("b", 24), ("a_log", 32), ("dt_bias", 40), ("norm_w", 48), ("rec_src", 56), ("rec_dst", 64), ("out", 72)]) {
        0..8 => #[doc = "Input FP16 Conv1D+SiLU QKV activations `[m, qkv_stride]`."] qkv_conv: u64,
        8..16 => #[doc = "Optional FP16 output gate tensor `[m, v_dim]`."] z: u64,
        16..24 => #[doc = "Input FP16 decay-gate `a` projections `[m, num_v_heads]`."] a: u64,
        24..32 => #[doc = "Input FP16 update-gate `b` projections `[m, num_v_heads]`."] b: u64,
        32..40 => #[doc = "FP32 per-head log-decay parameters `[num_v_heads]`."] a_log: u64,
        40..48 => #[doc = "FP32 per-head dt bias `[num_v_heads]`."] dt_bias: u64,
        48..56 => #[doc = "FP32 per-V-head RMSNorm weights `[128]`."] norm_w: u64,
        56..64 => #[doc = "Input FP32 recurrent state `[num_v_heads, 128, 128]`."] rec_src: u64,
        64..72 => #[doc = "Output FP32 recurrent state (equals `rec_src` for in-place / chunked prefill)."] rec_dst: u64,
        72..80 => #[doc = "Output FP16 gated RMSNorm activations `[m, v_dim]`."] out: u64,
        80..88 => #[doc = "`num_k_heads * 128`."] q_dim: u64,
        88..96 => #[doc = "`num_v_heads * 128`."] v_dim: u64,
        96..104 => #[doc = "`2 * q_dim + v_dim`."] qkv_stride: u64,
        104..108 => #[doc = "`num_v_heads / num_k_heads`."] kv_ratio: i32,
        108..112 => #[doc = "Batch or prefill token count (`>= 1`)."] m: i32,
        112..116 => #[doc = "Number of value heads."] num_v_heads: i32,
        116..120 => #[doc = "L2 / RMSNorm epsilon."] eps: f32,
        120..124 => #[doc = "Query inverse-sqrt scaling factor."] q_scale: f32,
        124..128 => #[doc = "Runtime flags: bits `[1:0]` = `AttnGateType`."] flags: u32,
    }
}

pod_abi_struct! {
    /// 200-byte by-value parameter block for `launch_inkling_attn_prep_store_q8_impl` (local & global variants).
    pub struct InklingAttnPrepStoreQ8Params (size = 200, align = 8, ptrs = [("qrgs", 0), ("k_proj", 8), ("v_proj", 16), ("in_k", 24), ("in_v", 32), ("k_sconv_w", 40), ("v_sconv_w", 48), ("k_sconv_proj", 56), ("v_sconv_proj", 64), ("k_ring", 72), ("v_ring", 80), ("q_clip_scale", 88), ("rel_clip_scale", 96), ("k_cache", 104), ("k_scales", 112), ("v_cache", 120), ("v_scales", 128), ("pos_dev", 136)]) {
        0..8 => #[doc = "Combined Q/R/G/S FP16 projection buffer (updated in-place)."] qrgs: u64,
        8..16 => #[doc = "Projected FP16 K tensor."] k_proj: u64,
        16..24 => #[doc = "Projected FP16 V tensor."] v_proj: u64,
        24..32 => #[doc = "Optional pre-projection FP16 K input for global dynamic sconv (0 if local)."] in_k: u64,
        32..40 => #[doc = "Optional pre-projection FP16 V input for global dynamic sconv (0 if local)."] in_v: u64,
        40..48 => #[doc = "FP32 K static 4-tap sconv weights."] k_sconv_w: u64,
        48..56 => #[doc = "FP32 V static 4-tap sconv weights."] v_sconv_w: u64,
        56..64 => #[doc = "Optional FP16 K dynamic sconv projection weights (0 if local)."] k_sconv_proj: u64,
        64..72 => #[doc = "Optional FP16 V dynamic sconv projection weights (0 if local)."] v_sconv_proj: u64,
        72..80 => #[doc = "FP16 K 16-slot sconv ring buffer."] k_ring: u64,
        80..88 => #[doc = "FP16 V 16-slot sconv ring buffer."] v_ring: u64,
        88..96 => #[doc = "FP32 QK-clip scale vector."] q_clip_scale: u64,
        96..104 => #[doc = "FP32 relative-bias clip scale vector."] rel_clip_scale: u64,
        104..112 => #[doc = "Target INT8 `Q8_0` K cache storage."] k_cache: u64,
        112..120 => #[doc = "Target FP32 `Q8_0` K per-head scales."] k_scales: u64,
        120..128 => #[doc = "Target INT8 `Q8_0` V cache storage."] v_cache: u64,
        128..136 => #[doc = "Target FP32 `Q8_0` V per-head scales."] v_scales: u64,
        136..144 => #[doc = "Optional device pointer holding `pos` (0 uses `pos_imm`)."] pos_dev: u64,
        144..148 => #[doc = "Number of query attention heads."] num_heads: i32,
        148..152 => #[doc = "Number of KV attention heads."] num_kv_heads: i32,
        152..156 => #[doc = "Per-head dimension."] head_dim: i32,
        156..160 => #[doc = "Relative position projection dimension."] d_rel: i32,
        160..164 => #[doc = "Relative-query workgroups (`ceil(num_heads / 4)`)."] r_wgs: i32,
        164..168 => #[doc = "`num_heads * head_dim`."] q_dim: i32,
        168..172 => #[doc = "`num_kv_heads * head_dim`."] kv_dim: i32,
        172..176 => #[doc = "Model hidden dimension (used by global dynamic sconv)."] hidden: i32,
        176..180 => #[doc = "Ring-buffer KV slot capacity."] max_kv_slots: i32,
        180..184 => #[doc = "Immediate token position when `pos_dev == 0`."] pos_imm: i32,
        184..188 => #[doc = "QK L2-clip threshold."] qk_clip: f32,
        188..192 => #[doc = "Relative-bias L2-clip threshold."] rel_clip: f32,
        192..196 => #[doc = "RMSNorm epsilon."] eps: f32,
        196..200 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 152-byte unified by-value parameter block for grouped MoE Gate+Up+SwiGLU & Up+ReLU2 kernels across W3A16, W4A16, W4A16_G32_ASYM, NVFP4, and MXFP4.
    pub struct MoeGroupedGateUpParams (size = 152, align = 8, ptrs = [("x", 0), ("experts_qw", 8), ("experts_sc", 16), ("experts_global_scales", 24), ("experts_bias", 32), ("group_slots", 40), ("group_tok_cnt", 48), ("group_tok_ids", 56), ("group_pair_ids", 64), ("out_mid", 72)]) {
        0..8 => #[doc = "Input FP16 activations `[m, hidden]`."] x: u64,
        8..16 => #[doc = "Packed quantized expert gate+up (or up) weights."] experts_qw: u64,
        16..24 => #[doc = "Expert quantization scales (FP16 for W3/W4/W4G32, uint8 for NVFP4/MXFP4)."] experts_sc: u64,
        24..32 => #[doc = "Optional per-expert FP32 global scales (NVFP4; 0 otherwise)."] experts_global_scales: u64,
        32..40 => #[doc = "Optional per-expert FP16 gate+up bias (MXFP4; 0 otherwise)."] experts_bias: u64,
        40..48 => #[doc = "Hot-bank expert slot index per active group."] group_slots: u64,
        48..56 => #[doc = "Active token count per group."] group_tok_cnt: u64,
        56..64 => #[doc = "Flattened input token IDs `[group, local_idx]`."] group_tok_ids: u64,
        64..72 => #[doc = "Flattened output `(token, topk)` pair IDs `[group, local_idx]`."] group_pair_ids: u64,
        72..80 => #[doc = "Output FP16 intermediate activations."] out_mid: u64,
        80..88 => #[doc = "Per-expert `u32` word stride in `experts_qw`."] expert_qw_stride: u64,
        88..96 => #[doc = "Per-expert scale element stride in `experts_sc`."] expert_sc_stride: u64,
        96..104 => #[doc = "Per-expert FP16 element stride in `experts_bias` (0 if unused)."] expert_bias_stride: u64,
        104..108 => #[doc = "Workgroups per expert group (or per XMX bundle)."] wgs_per_group: i32,
        108..112 => #[doc = "XMX M-tile chunks per bundle (`1` for non-bundled kernels)."] m_chunks: i32,
        112..116 => #[doc = "XMX slot-bundle merge factor (`0` for non-bundled kernels)."] k_merge: i32,
        116..120 => #[doc = "Active expert group count."] num_groups: i32,
        120..124 => #[doc = "Group token/pair list stride (`8` for W3/W4 non-XMX)."] group_stride: i32,
        124..128 => #[doc = "Output N-tile count (`inter / 16`)."] num_tiles: i32,
        128..132 => #[doc = "Active K-group or K-block count."] num_k_groups: i32,
        132..136 => #[doc = "Padded K-group stride (W4A16_G32_ASYM; `0` otherwise)."] padded_k_groups: i32,
        136..140 => #[doc = "Expert intermediate width."] inter: i32,
        140..144 => #[doc = "Input hidden dimension."] hidden: i32,
        144..148 => #[doc = "Primary activation parameter (`gate_cap`, MXFP4 `alpha`, or ReLU2 `clamp_scale`)."] act_p0: f32,
        148..152 => #[doc = "Secondary activation parameter (`up_cap`, MXFP4 `limit`, or `0.0`)."] act_p1: f32,
    }
}

pod_abi_struct! {
    /// 136-byte unified by-value parameter block for grouped MoE Down Stage-1 kernels across W3A16, W4A16, W4A16_G32_ASYM, NVFP4, and MXFP4.
    pub struct MoeGroupedDownStage1Params (size = 136, align = 8, ptrs = [("x_mid", 0), ("experts_qw", 8), ("experts_sc", 16), ("experts_global_scales", 24), ("experts_bias", 32), ("group_slots", 40), ("group_tok_cnt", 48), ("group_pair_ids", 56), ("group_tok_wts", 64), ("pair_out_half", 72)]) {
        0..8 => #[doc = "Input FP16 intermediate activations."] x_mid: u64,
        8..16 => #[doc = "Packed quantized expert down weights."] experts_qw: u64,
        16..24 => #[doc = "Expert quantization scales (FP16 for W3/W4/W4G32, uint8 for NVFP4/MXFP4)."] experts_sc: u64,
        24..32 => #[doc = "Optional per-expert FP32 global scales (NVFP4; 0 otherwise)."] experts_global_scales: u64,
        32..40 => #[doc = "Optional per-expert FP16 down bias (MXFP4; 0 otherwise)."] experts_bias: u64,
        40..48 => #[doc = "Hot-bank expert slot index per active group."] group_slots: u64,
        48..56 => #[doc = "Active token count per group."] group_tok_cnt: u64,
        56..64 => #[doc = "Flattened `(token, topk)` pair IDs `[group, local_idx]`."] group_pair_ids: u64,
        64..72 => #[doc = "Flattened FP32 routing weights `[group, local_idx]`."] group_tok_wts: u64,
        72..80 => #[doc = "Output FP16 per-pair weighted partial buffer."] pair_out_half: u64,
        80..88 => #[doc = "Per-expert `u32` word stride in `experts_qw`."] expert_qw_stride: u64,
        88..96 => #[doc = "Per-expert scale element stride in `experts_sc`."] expert_sc_stride: u64,
        96..100 => #[doc = "Workgroups per expert group (or per XMX bundle)."] wgs_per_group: i32,
        100..104 => #[doc = "XMX M-tile chunks per bundle (`1` for non-bundled kernels)."] m_chunks: i32,
        104..108 => #[doc = "XMX slot-bundle merge factor (`0` for non-bundled kernels)."] k_merge: i32,
        108..112 => #[doc = "Active expert group count."] num_groups: i32,
        112..116 => #[doc = "Group pair/weight list stride (`8` for W3/W4 non-XMX)."] group_stride: i32,
        116..120 => #[doc = "Output N-tile count (`hidden / 16`)."] num_n_tiles: i32,
        120..124 => #[doc = "Active K-group or K-block count."] num_k_groups: i32,
        124..128 => #[doc = "Padded K-group stride (W4A16_G32_ASYM; `0` otherwise)."] padded_k_groups: i32,
        128..132 => #[doc = "Output hidden dimension."] hidden: i32,
        132..136 => #[doc = "Expert intermediate width."] inter: i32,
    }
}

pod_abi_struct! {
    /// 128-byte by-value parameter block for `launch_dflash2_fused_qkv_bidir_attn_dev`.
    pub struct Dflash2FusedQkvBidirAttnParams (size = 128, align = 8, ptrs = [("qkv", 0), ("q_norm", 8), ("k_norm", 16), ("rope_lo", 24), ("rope_hi", 32), ("k_ctx", 40), ("v_ctx", 48), ("attn_out", 56), ("pos_ctx_dev", 64)]) {
        0..8 => #[doc = "Interleaved FP16 block QKV buffer `[block_size, qkv_dim]`."] qkv: u64,
        8..16 => #[doc = "Optional FP32 per-head Q RMSNorm weights `[128]`."] q_norm: u64,
        16..24 => #[doc = "Optional FP32 per-head K RMSNorm weights `[128]`."] k_norm: u64,
        24..32 => #[doc = "Optional FP32 2D factored RoPE low-frequency table."] rope_lo: u64,
        32..40 => #[doc = "Optional FP32 2D factored RoPE high-frequency table."] rope_hi: u64,
        40..48 => #[doc = "Optional FP16 cached context K ring buffer."] k_ctx: u64,
        48..56 => #[doc = "Optional FP16 cached context V ring buffer."] v_ctx: u64,
        56..64 => #[doc = "Output FP16 attention tensor `[block_size, q_dim]`."] attn_out: u64,
        64..72 => #[doc = "Device `[pos_start, ctx_len]` control buffer."] pos_ctx_dev: u64,
        72..76 => #[doc = "Draft block size (`1..=16`)."] block_size: i32,
        76..80 => #[doc = "Number of query attention heads."] n_heads: i32,
        80..84 => #[doc = "Number of KV attention heads."] n_kv_heads: i32,
        84..88 => #[doc = "`n_heads / n_kv_heads`."] gqa_ratio: i32,
        88..92 => #[doc = "`n_heads * 128`."] q_dim: i32,
        92..96 => #[doc = "`n_kv_heads * 128`."] kv_dim: i32,
        96..100 => #[doc = "`q_dim + 2 * kv_dim`."] qkv_dim: i32,
        100..104 => #[doc = "Effective sliding window length (`<= 0` unbounded)."] eff_window: i32,
        104..108 => #[doc = "Circular KV ring capacity (`0` linear)."] kv_ring_cap: i32,
        108..112 => #[doc = "Power-of-two ring mask (`kv_ring_cap - 1`, or `0`)."] ring_mask: i32,
        112..116 => #[doc = "Non-zero for causal intra-block attention."] causal_block: u32,
        116..120 => #[doc = "RMSNorm epsilon."] rms_eps: f32,
        120..124 => #[doc = "`1.0f / sqrt(128.0f)`."] inv_sqrt_d: f32,
        124..128 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 136-byte by-value parameter block for `M=1` `launch_moe_down_accum_hc_inject_impl`.
    pub struct MoeW4a16DownAccumHcInjectParams (size = 136, align = 8, ptrs = [("x_mid", 0), ("experts_qw", 8), ("experts_sc", 16), ("active_expert_ids", 24), ("active_expert_weights", 32), ("x_hc", 40), ("mlp_post", 48), ("shared_out", 56), ("sh_post", 64), ("shared_mid", 72), ("shared_dn_qw", 80), ("shared_dn_sc", 88)]) {
        0..8 => #[doc = "Input FP16 routed expert intermediate activations `[num_active, inter]`."] x_mid: u64,
        8..16 => #[doc = "Hot-bank packed `W4A16_G128` down weights."] experts_qw: u64,
        16..24 => #[doc = "Hot-bank FP16 down quantization scales."] experts_sc: u64,
        24..32 => #[doc = "Active hot-bank expert slot IDs `[num_active]`."] active_expert_ids: u64,
        32..40 => #[doc = "Active routing weights `[num_active]` FP32."] active_expert_weights: u64,
        40..48 => #[doc = "In-place 4-stream FP16 HC tensor `[4, hidden]`."] x_hc: u64,
        48..56 => #[doc = "FP32 routed MLP HC post weights `[4]`."] mlp_post: u64,
        56..64 => #[doc = "Optional precomputed FP16 shared-expert output `[hidden]`."] shared_out: u64,
        64..72 => #[doc = "Optional FP32 shared-expert HC post weights `[4]`."] sh_post: u64,
        72..80 => #[doc = "Optional folded FP16 shared-expert intermediate `[inter]`."] shared_mid: u64,
        80..88 => #[doc = "Optional folded `W4A16_G128` shared down weights."] shared_dn_qw: u64,
        88..96 => #[doc = "Optional folded FP16 shared down scales."] shared_dn_sc: u64,
        96..104 => #[doc = "Per-expert `u32` word stride in `experts_qw`."] expert_qw_stride: u64,
        104..112 => #[doc = "Per-expert FP16 element stride in `experts_sc`."] expert_sc_stride: u64,
        112..116 => #[doc = "`inter / 128`."] num_k_groups: i32,
        116..120 => #[doc = "`hidden / 16`."] num_n_tiles: i32,
        120..124 => #[doc = "Active expert count."] num_active: i32,
        124..128 => #[doc = "Expert intermediate width."] inter: i32,
        128..132 => #[doc = "Hidden dimension."] hidden: i32,
        132..136 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 112-byte by-value parameter block shared by `launch_moe_w4a16_down_reduce_stage2_hc_inject_impl` and `_shared_dn_impl`.
    pub struct MoeDownReduceHcInjectParams (size = 112, align = 8, ptrs = [("pair_out_half", 0), ("tok_hot_cnt", 8), ("tok_hot_pair_ids", 16), ("x_hc", 24), ("mlp_post", 32), ("shared_out", 40), ("sh_post", 48), ("shared_mid", 56), ("shared_dn_qw", 64), ("shared_dn_sc", 72)]) {
        0..8 => #[doc = "Stage-1 per-pair FP16 partial outputs."] pair_out_half: u64,
        8..16 => #[doc = "Active hot pair count per token `[m]`."] tok_hot_cnt: u64,
        16..24 => #[doc = "Hot pair IDs per token `[m, top_k]`."] tok_hot_pair_ids: u64,
        24..32 => #[doc = "In-place 4-stream FP16 HC tensor `[m, 4, hidden]`."] x_hc: u64,
        32..40 => #[doc = "FP32 routed MLP HC post weights."] mlp_post: u64,
        40..48 => #[doc = "Optional precomputed FP16 shared-expert output (0 for `_shared_dn`)."] shared_out: u64,
        48..56 => #[doc = "Optional FP32 shared-expert HC post weights."] sh_post: u64,
        56..64 => #[doc = "Optional folded FP16 shared-expert intermediate (`_shared_dn` only)."] shared_mid: u64,
        64..72 => #[doc = "Optional folded `W4A16_G128` shared down weights (`_shared_dn` only)."] shared_dn_qw: u64,
        72..80 => #[doc = "Optional folded FP16 shared down scales (`_shared_dn` only)."] shared_dn_sc: u64,
        80..84 => #[doc = "Vector tile count (`hidden / VEC_W` or `hidden / 16`)."] num_tiles: i32,
        84..88 => #[doc = "`inter / 128` (`0` for non-`shared_dn`)."] num_k_groups: i32,
        88..92 => #[doc = "Batch token count."] m: i32,
        92..96 => #[doc = "Maximum active experts per token."] top_k: i32,
        96..100 => #[doc = "Hidden dimension."] hidden: i32,
        100..104 => #[doc = "Shared-expert intermediate width (`0` for non-`shared_dn`)."] inter: i32,
        104..108 => #[doc = "Row stride of `mlp_post` (`0` broadcast or `4`)."] mlp_post_stride: i32,
        108..112 => #[doc = "Row stride of `sh_post` (`0` broadcast or `4`)."] sh_post_stride: i32,
    }
}

pod_abi_struct! {
    /// 128-byte by-value parameter block shared by `launch_moe_nvfp4_down_sconv_res_impl` and `launch_inkling_moe_down_sconv_res`.
    pub struct MoeDownSconvResParams (size = 128, align = 8, ptrs = [("x_mid", 0), ("experts_qw", 8), ("experts_sc", 16), ("experts_global_scales", 24), ("active_expert_ids", 32), ("active_expert_weights", 40), ("w_static", 48), ("ring", 56), ("res_in", 64), ("out", 72), ("pos_dev", 80)]) {
        0..8 => #[doc = "Input FP16 intermediate activations `[num_active, inter]`."] x_mid: u64,
        8..16 => #[doc = "Packed expert down weights."] experts_qw: u64,
        16..24 => #[doc = "Expert quantization scales (uint8 for NVFP4, FP16 for Inkling W4A16)."] experts_sc: u64,
        24..32 => #[doc = "Optional per-expert FP32 global scales (NVFP4; 0 for Inkling W4A16)."] experts_global_scales: u64,
        32..40 => #[doc = "Active expert slot IDs `[num_active]`."] active_expert_ids: u64,
        40..48 => #[doc = "Active routing weights `[num_active]` FP32."] active_expert_weights: u64,
        48..56 => #[doc = "FP32 static 4-tap sconv weights `[4, hidden]`."] w_static: u64,
        56..64 => #[doc = "FP16 16-slot static sconv ring buffer."] ring: u64,
        64..72 => #[doc = "Optional FP16 residual input `[hidden]`."] res_in: u64,
        72..80 => #[doc = "Output FP16 hidden states `[hidden]`."] out: u64,
        80..88 => #[doc = "Optional device pointer holding `pos` (0 uses `pos_imm`)."] pos_dev: u64,
        88..96 => #[doc = "Per-expert `u32` word stride in `experts_qw`."] expert_qw_stride: u64,
        96..104 => #[doc = "Per-expert scale element stride in `experts_sc`."] expert_sc_stride: u64,
        104..108 => #[doc = "`inter / 64` (NVFP4) or `inter / 128` (Inkling W4A16)."] num_k_groups: i32,
        108..112 => #[doc = "`hidden / 16`."] num_n_tiles: i32,
        112..116 => #[doc = "Active expert count."] num_active: i32,
        116..120 => #[doc = "Hidden dimension."] hidden: i32,
        120..124 => #[doc = "Expert intermediate width."] inter: i32,
        124..128 => #[doc = "Immediate ring position when `pos_dev == 0`."] pos_imm: i32,
    }
}

pod_abi_struct! {
    /// 120-byte by-value parameter block for `launch_inkling_depth_norm` (fast single/batched & generic variants).
    pub struct InklingDepthNormParams (size = 120, align = 8, ptrs = [("x", 0), ("blocks", 8), ("queries", 16), ("norm0", 24), ("norm1", 32), ("norm2", 40), ("out0", 48), ("out1", 56), ("out2", 64), ("partial_out", 72)]) {
        0..8 => #[doc = "Input FP16 hidden states `[batch_m, hidden]`."] x: u64,
        8..16 => #[doc = "Optional FP16 AttnRes block history `[n_blocks, batch_m, hidden]`."] blocks: u64,
        16..24 => #[doc = "Optional FP32 depth-attention query weights `[n_out, hidden]`."] queries: u64,
        24..32 => #[doc = "Optional stream-0 FP32 RMSNorm weights `[hidden]`."] norm0: u64,
        32..40 => #[doc = "Optional stream-1 FP32 RMSNorm weights `[hidden]`."] norm1: u64,
        40..48 => #[doc = "Optional stream-2 FP32 RMSNorm weights `[hidden]`."] norm2: u64,
        48..56 => #[doc = "Stream-0 FP16 output buffer."] out0: u64,
        56..64 => #[doc = "Optional stream-1 FP16 output buffer."] out1: u64,
        64..72 => #[doc = "Optional stream-2 FP16 output buffer."] out2: u64,
        72..80 => #[doc = "Optional FP16 partial-block snapshot output."] partial_out: u64,
        80..88 => #[doc = "FP16 element stride between history blocks (`batch_m * hidden`)."] blk_stride: u64,
        88..92 => #[doc = "Number of active history blocks (`0..=4`)."] n_blocks: i32,
        92..96 => #[doc = "Number of output streams (`1..=3`)."] n_out: i32,
        96..100 => #[doc = "Hidden dimension."] hidden: i32,
        100..104 => #[doc = "32-element chunks per row (`hidden / 32`, generic path)."] chunks: i32,
        104..108 => #[doc = "`1.0f / hidden`."] inv_hidden: f32,
        108..112 => #[doc = "`1.0f / sqrt(hidden)`."] inv_sqrt_hidden: f32,
        112..116 => #[doc = "RMSNorm epsilon."] eps: f32,
        116..120 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 192-byte by-value parameter block shared by all 4 stages of `launch_inkling_controller_v2`.
    pub struct InklingControllerV2Params (size = 192, align = 8, ptrs = [("x0", 0), ("x1", 8), ("x2", 16), ("saved", 24), ("prior_last", 32), ("cp_q0", 40), ("cp_q1", 48), ("cp_q2", 56), ("w_down", 64), ("w_up_forget", 72), ("w_up_gain", 80), ("norm0", 88), ("norm1", 96), ("norm2", 104), ("out0", 112), ("out1", 120), ("out2", 128), ("msg_scratch", 136), ("cat_scratch", 144), ("d_scratch", 152)]) {
        0..8 => #[doc = "Stream-0 FP16 current hidden state."] x0: u64,
        8..16 => #[doc = "Optional stream-1 FP16 current hidden state."] x1: u64,
        16..24 => #[doc = "Optional stream-2 FP16 current hidden state."] x2: u64,
        24..32 => #[doc = "FP16 saved prior-pass hidden state."] saved: u64,
        32..40 => #[doc = "FP16 prior-pass final hidden state."] prior_last: u64,
        40..48 => #[doc = "Stream-0 FP32 cross-pass query."] cp_q0: u64,
        48..56 => #[doc = "Optional stream-1 FP32 cross-pass query."] cp_q1: u64,
        56..64 => #[doc = "Optional stream-2 FP32 cross-pass query."] cp_q2: u64,
        64..72 => #[doc = "FP16 controller down-projection weights."] w_down: u64,
        72..80 => #[doc = "FP16 controller forget-gate up-projection weights."] w_up_forget: u64,
        80..88 => #[doc = "FP16 controller gain-gate up-projection weights."] w_up_gain: u64,
        88..96 => #[doc = "Optional stream-0 FP32 post-controller RMSNorm weights."] norm0: u64,
        96..104 => #[doc = "Optional stream-1 FP32 post-controller RMSNorm weights."] norm1: u64,
        104..112 => #[doc = "Optional stream-2 FP32 post-controller RMSNorm weights."] norm2: u64,
        112..120 => #[doc = "Stream-0 FP16 output buffer."] out0: u64,
        120..128 => #[doc = "Optional stream-1 FP16 output buffer."] out1: u64,
        128..136 => #[doc = "Optional stream-2 FP16 output buffer."] out2: u64,
        136..144 => #[doc = "FP16 message scratch buffer."] msg_scratch: u64,
        144..152 => #[doc = "FP16 concatenated `[x; msg]` scratch buffer."] cat_scratch: u64,
        152..160 => #[doc = "FP32 bottleneck activation scratch buffer."] d_scratch: u64,
        160..164 => #[doc = "Active stream count (`1..=3`)."] n_streams: i32,
        164..168 => #[doc = "Hidden dimension."] hidden: i32,
        168..172 => #[doc = "`2 * hidden`."] cat_dim: i32,
        172..176 => #[doc = "`cat_dim / 8` (Split-K=8 down-projection slice)."] k_slice: i32,
        176..180 => #[doc = "`hidden / 32` (generic path)."] chunks: i32,
        180..184 => #[doc = "`1.0f / hidden`."] inv_hidden: f32,
        184..188 => #[doc = "`1.0f / sqrt(hidden)`."] inv_sqrt_hidden: f32,
        188..192 => #[doc = "RMSNorm epsilon."] eps: f32,
    }
}

pod_abi_struct! {
    /// 112-byte by-value parameter block for `launch_inkling_qrgs_kv_w4a16`.
    pub struct InklingQrgsKvW4a16Params (size = 112, align = 8, ptrs = [("in_q", 0), ("in_k", 8), ("in_v", 16), ("qrgs_w", 24), ("qrgs_s", 32), ("wk_w", 40), ("wk_s", 48), ("wv_w", 56), ("wv_s", 64), ("qrgs_out", 72), ("k_out", 80), ("v_out", 88)]) {
        0..8 => #[doc = "Query stream FP16 input `[hidden]`."] in_q: u64,
        8..16 => #[doc = "Key stream FP16 input `[hidden]`."] in_k: u64,
        16..24 => #[doc = "Value stream FP16 input `[hidden]`."] in_v: u64,
        24..32 => #[doc = "Combined QRGS `W4A16_G128` weights."] qrgs_w: u64,
        32..40 => #[doc = "Combined QRGS FP16 group scales."] qrgs_s: u64,
        40..48 => #[doc = "Key projection `W4A16_G128` weights."] wk_w: u64,
        48..56 => #[doc = "Key projection FP16 group scales."] wk_s: u64,
        56..64 => #[doc = "Value projection `W4A16_G128` weights."] wv_w: u64,
        64..72 => #[doc = "Value projection FP16 group scales."] wv_s: u64,
        72..80 => #[doc = "Combined QRGS FP16 output buffer."] qrgs_out: u64,
        80..88 => #[doc = "Projected K FP16 output buffer."] k_out: u64,
        88..96 => #[doc = "Projected V FP16 output buffer."] v_out: u64,
        96..100 => #[doc = "`qrgs_rows / 16`."] qrgs_tiles: i32,
        100..104 => #[doc = "`kv_dim / 16`."] kv_tiles: i32,
        104..108 => #[doc = "`qrgs_tiles + 2 * kv_tiles`."] total_tiles: i32,
        108..112 => #[doc = "`hidden / 128`."] num_k_groups: i32,
    }
}

pod_abi_struct! {
    /// 112-byte unified by-value parameter block for `M=1` active-expert MoE Gate+Up+SwiGLU & Up+ReLU2 kernels across W3A16, W4A16, W4A16_G32_ASYM, NVFP4, and MXFP4.
    pub struct MoeM1GateUpParams (size = 112, align = 8, ptrs = [("x", 0), ("experts_qw", 8), ("experts_sc", 16), ("experts_global_scales", 24), ("experts_bias", 32), ("active_expert_ids", 40), ("out_mid", 48)]) {
        0..8 => #[doc = "Input FP16 activation vector `[hidden]`."] x: u64,
        8..16 => #[doc = "Packed quantized expert gate+up (or up) weights."] experts_qw: u64,
        16..24 => #[doc = "Expert quantization scales (FP16 for W3/W4/W4G32, uint8 for NVFP4/MXFP4)."] experts_sc: u64,
        24..32 => #[doc = "Optional per-expert FP32 global scales (NVFP4; 0 otherwise)."] experts_global_scales: u64,
        32..40 => #[doc = "Optional per-expert FP16 gate+up bias (MXFP4; 0 otherwise)."] experts_bias: u64,
        40..48 => #[doc = "Active hot-bank expert slot IDs `[num_active]`."] active_expert_ids: u64,
        48..56 => #[doc = "Output FP16 intermediate activations `[num_active, inter]`."] out_mid: u64,
        56..64 => #[doc = "Per-expert `u32` word stride in `experts_qw`."] expert_qw_stride: u64,
        64..72 => #[doc = "Per-expert scale element stride in `experts_sc`."] expert_sc_stride: u64,
        72..80 => #[doc = "Per-expert FP16 element stride in `experts_bias` (0 if unused)."] expert_bias_stride: u64,
        80..84 => #[doc = "Output N-tile count (`inter / 16`)."] num_tiles: i32,
        84..88 => #[doc = "Total active tiles (`num_active * num_tiles`)."] total_tiles: i32,
        88..92 => #[doc = "Active K-group or K-block count."] num_k_groups: i32,
        92..96 => #[doc = "Padded K-group stride (W4A16_G32_ASYM; `0` otherwise)."] padded_k_groups: i32,
        96..100 => #[doc = "Expert intermediate width."] inter: i32,
        100..104 => #[doc = "Primary activation parameter (`gate_cap`, MXFP4 `alpha`, or ReLU2 `clamp_scale`)."] act_p0: f32,
        104..108 => #[doc = "Secondary activation parameter (`up_cap`, MXFP4 `limit`, or `0.0`)."] act_p1: f32,
        108..112 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 112-byte unified by-value parameter block for `M=1` active-expert MoE Down+Accum kernels across W3A16, W4A16, W4A16_G32_ASYM, NVFP4, and MXFP4.
    pub struct MoeM1DownAccumParams (size = 112, align = 8, ptrs = [("x_mid", 0), ("experts_qw", 8), ("experts_sc", 16), ("experts_global_scales", 24), ("experts_bias", 32), ("active_expert_ids", 40), ("active_expert_weights", 48), ("residual_add", 56), ("y", 64)]) {
        0..8 => #[doc = "Input FP16 intermediate activations `[num_active, inter]`."] x_mid: u64,
        8..16 => #[doc = "Packed quantized expert down weights."] experts_qw: u64,
        16..24 => #[doc = "Expert quantization scales (FP16 for W3/W4/W4G32, uint8 for NVFP4/MXFP4)."] experts_sc: u64,
        24..32 => #[doc = "Optional per-expert FP32 global scales (NVFP4; 0 otherwise)."] experts_global_scales: u64,
        32..40 => #[doc = "Optional per-expert FP16 down bias (MXFP4; 0 otherwise)."] experts_bias: u64,
        40..48 => #[doc = "Active hot-bank expert slot IDs `[num_active]`."] active_expert_ids: u64,
        48..56 => #[doc = "Active FP32 routing weights `[num_active]`."] active_expert_weights: u64,
        56..64 => #[doc = "Optional FP16 residual vector `[hidden]` (0 if unused)."] residual_add: u64,
        64..72 => #[doc = "Output FP16 hidden vector `[hidden]`."] y: u64,
        72..80 => #[doc = "Per-expert `u32` word stride in `experts_qw`."] expert_qw_stride: u64,
        80..88 => #[doc = "Per-expert scale element stride in `experts_sc`."] expert_sc_stride: u64,
        88..92 => #[doc = "Active K-group or K-block count."] num_k_groups: i32,
        92..96 => #[doc = "Padded K-group stride (W4A16_G32_ASYM; `0` otherwise)."] padded_k_groups: i32,
        96..100 => #[doc = "Output N-tile count (`hidden / 16`)."] num_n_tiles: i32,
        100..104 => #[doc = "Active expert count."] num_active: i32,
        104..108 => #[doc = "Output hidden dimension."] hidden: i32,
        108..112 => #[doc = "Expert intermediate width."] inter: i32,
    }
}

pod_abi_struct! {
    /// 88-byte by-value parameter block for `launch_mla_rope_kv_write`.
    pub struct MlaRopeKvWriteParams (size = 88, align = 8, ptrs = [("kv_a", 0), ("kv_a_norm_w", 8), ("q_b", 16), ("rope_cos", 24), ("rope_sin", 32), ("c_kv_i8", 40), ("c_kv_sc", 48), ("k_pe_f16", 56)]) {
        0..8 => #[doc = "Input FP16 packed `[c_kv(512), k_pe(64)]` projection `[m, 576]`."] kv_a: u64,
        8..16 => #[doc = "FP16 RMSNorm weights `[512]` for `c_kv`."] kv_a_norm_w: u64,
        16..24 => #[doc = "In-place FP16 query buffer `[m, n_heads, d_nope + 64]`."] q_b: u64,
        24..32 => #[doc = "FP16 RoPE cosine table `[max_ctx, 32]`."] rope_cos: u64,
        32..40 => #[doc = "FP16 RoPE sine table `[max_ctx, 32]`."] rope_sin: u64,
        40..48 => #[doc = "Output INT8 `Q8_0_G32` latent cache `[max_ctx, 512]`."] c_kv_i8: u64,
        48..56 => #[doc = "Output FP16 `Q8_0_G32` latent scales `[max_ctx, 16]`."] c_kv_sc: u64,
        56..64 => #[doc = "Output FP16 rotated `k_pe` cache `[max_ctx, 64]`."] k_pe_f16: u64,
        64..68 => #[doc = "Starting token position."] pos_start: i32,
        68..72 => #[doc = "Number of query attention heads."] n_heads: i32,
        72..76 => #[doc = "Per-head Q width (`d_nope + 64`)."] d_qk: i32,
        76..80 => #[doc = "Non-RoPE query dimension."] d_nope: i32,
        80..84 => #[doc = "Non-zero for interleaved RoPE layout."] rope_interleave: i32,
        84..88 => #[doc = "RMSNorm epsilon."] eps: f32,
    }
}

pod_abi_struct! {
    /// 104-byte by-value parameter block for `launch_mla_absorbed_decode_impl` (single-split and multi-split).
    pub struct MlaAbsorbedDecodeParams (size = 104, align = 8, ptrs = [("q_abs", 0), ("q_b", 8), ("c_kv_i8", 16), ("c_kv_sc", 24), ("k_pe_f16", 32), ("o_latent", 40), ("part_o", 48), ("part_m", 56), ("part_l", 64)]) {
        0..8 => #[doc = "Absorbed FP16 query `[m, n_heads, 512]`."] q_abs: u64,
        8..16 => #[doc = "Query buffer providing rotated `q_pe` tail `[m, n_heads, d_qk]`."] q_b: u64,
        16..24 => #[doc = "Compressed INT8 latent KV cache `[max_ctx, 512]`."] c_kv_i8: u64,
        24..32 => #[doc = "Compressed FP16 latent KV scales `[max_ctx, 16]`."] c_kv_sc: u64,
        32..40 => #[doc = "Rotated FP16 `k_pe` cache `[max_ctx, 64]`."] k_pe_f16: u64,
        40..48 => #[doc = "Single-split FP16 latent output `[m, n_heads, 512]` (`0` if multi-split)."] o_latent: u64,
        48..56 => #[doc = "Multi-split FP32 partial O buffer (`0` if single-split)."] part_o: u64,
        56..64 => #[doc = "Multi-split FP32 partial max buffer (`0` if single-split)."] part_m: u64,
        64..72 => #[doc = "Multi-split FP32 partial sum buffer (`0` if single-split)."] part_l: u64,
        72..76 => #[doc = "Head workgroup blocks (`ceil(n_heads / wg_h)`)."] num_h_wgs: i32,
        76..80 => #[doc = "Heads per workgroup."] wg_h: i32,
        80..84 => #[doc = "Number of query attention heads."] n_heads: i32,
        84..88 => #[doc = "Starting token position."] pos_start: i32,
        88..92 => #[doc = "Split-KV split count."] num_splits: i32,
        92..96 => #[doc = "Per-head Q stride (`d_nope + 64`)."] d_qk: i32,
        96..100 => #[doc = "Non-RoPE query dimension."] d_nope: i32,
        100..104 => #[doc = "Attention logit scale."] softmax_scale: f32,
    }
}

pod_abi_struct! {
    /// 120-byte by-value parameter block shared by `launch_mla_flash_prefill` and `launch_mla_unabsorbed_flash_prefill_slab_impl`.
    pub struct MlaFlashPrefillParams (size = 120, align = 8, ptrs = [("q_abs", 0), ("q_b", 8), ("kv_b", 16), ("c_kv_i8", 24), ("c_kv_sc", 32), ("k_pe_f16", 40), ("state_o", 48), ("state_m", 56), ("state_l", 64), ("out", 72)]) {
        0..8 => #[doc = "Absorbed FP16 query (`0` for unabsorbed slab)."] q_abs: u64,
        8..16 => #[doc = "Full or PE FP16 query buffer `[m, n_heads, d_qk]`."] q_b: u64,
        16..24 => #[doc = "Expanded FP16 KV slab (`0` for absorbed)."] kv_b: u64,
        24..32 => #[doc = "Compressed INT8 latent KV cache (`0` for unabsorbed)."] c_kv_i8: u64,
        32..40 => #[doc = "Compressed FP16 latent KV scales (`0` for unabsorbed)."] c_kv_sc: u64,
        40..48 => #[doc = "Rotated FP16 `k_pe` cache `[max_ctx, 64]`."] k_pe_f16: u64,
        48..56 => #[doc = "Unabsorbed slab FP32 running O accumulator (`0` for absorbed)."] state_o: u64,
        56..64 => #[doc = "Unabsorbed slab FP32 running row max (`0` for absorbed)."] state_m: u64,
        64..72 => #[doc = "Unabsorbed slab FP32 running row sum (`0` for absorbed)."] state_l: u64,
        72..80 => #[doc = "Output FP16 buffer (`o_latent` for absorbed, `o_h` for unabsorbed)."] out: u64,
        80..84 => #[doc = "Query token count."] m: i32,
        84..88 => #[doc = "Starting query position."] pos_start: i32,
        88..92 => #[doc = "Number of query attention heads."] n_heads: i32,
        92..96 => #[doc = "Per-head Q stride (`d_nope + 64`, `0` for unabsorbed)."] d_qk: i32,
        96..100 => #[doc = "Non-RoPE query dimension (`0` for unabsorbed)."] d_nope: i32,
        100..104 => #[doc = "Starting KV token index of this slab (`0` for absorbed)."] kv_slab_start: i32,
        104..108 => #[doc = "Token length of this KV slab (`0` for absorbed)."] slab_len: i32,
        108..112 => #[doc = "Non-zero on final KV slab (`0` for absorbed)."] is_last_slab: i32,
        112..116 => #[doc = "Attention logit scale."] softmax_scale: f32,
        116..120 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 104-byte by-value parameter block for `launch_moe_build_prefill_hot_meta_dev`.
    pub struct MoeBuildPrefillHotMetaParams (size = 104, align = 8, ptrs = [("d_routed_ids", 0), ("d_routed_wts", 8), ("d_k_eff", 16), ("d_slot_table_layer", 24), ("group_slots", 32), ("group_tok_cnt", 40), ("group_tok_ids", 48), ("group_pair_ids", 56), ("group_tok_wts", 64), ("tok_hot_cnt", 72), ("tok_hot_pair_ids", 80)]) {
        0..8 => #[doc = "Routed expert IDs `[m, top_k]`."] d_routed_ids: u64,
        8..16 => #[doc = "Routed FP32 weights `[m, top_k]`."] d_routed_wts: u64,
        16..24 => #[doc = "Optional effective-K counts `[m]`."] d_k_eff: u64,
        24..32 => #[doc = "Per-layer hot-bank slot table `[num_experts]`."] d_slot_table_layer: u64,
        32..40 => #[doc = "Output hot-bank slot index per group."] group_slots: u64,
        40..48 => #[doc = "Output active token count per group."] group_tok_cnt: u64,
        48..56 => #[doc = "Output flattened token IDs `[group, 8]`."] group_tok_ids: u64,
        56..64 => #[doc = "Output flattened pair IDs `[group, 8]`."] group_pair_ids: u64,
        64..72 => #[doc = "Output flattened FP32 routing weights `[group, 8]`."] group_tok_wts: u64,
        72..80 => #[doc = "Output hot expert count per token `[m]`."] tok_hot_cnt: u64,
        80..88 => #[doc = "Output hot pair IDs per token `[m, 16]`."] tok_hot_pair_ids: u64,
        88..92 => #[doc = "Prefill token count."] m: i32,
        92..96 => #[doc = "Total routed expert count."] num_experts: i32,
        96..100 => #[doc = "Top-K experts per token."] top_k: i32,
        100..104 => #[doc = "Upper bound on output groups to initialize."] max_groups_bound: i32,
    }
}

pod_abi_struct! {
    /// 88-byte by-value parameter block shared by both stages of `launch_inkling_moe_router_topk`.
    pub struct InklingMoeRouterTopkParams (size = 88, align = 8, ptrs = [("x", 0), ("router_weight", 8), ("router_bias", 16), ("logits_scratch", 24), ("out_expert_ids", 32), ("out_expert_weights", 40), ("k_eff_accum", 48)]) {
        0..8 => #[doc = "Input FP16 activations `[batch_m, hidden]`."] x: u64,
        8..16 => #[doc = "FP16 router weights `[num_experts, hidden]`."] router_weight: u64,
        16..24 => #[doc = "Optional FP32 router bias `[num_experts]`."] router_bias: u64,
        24..32 => #[doc = "Intermediate FP32 logits `[batch_m, num_experts]`."] logits_scratch: u64,
        32..40 => #[doc = "Output selected expert IDs `[batch_m, top_k]`."] out_expert_ids: u64,
        40..48 => #[doc = "Output FP32 routing weights `[batch_m, top_k]`."] out_expert_weights: u64,
        48..56 => #[doc = "Optional FP32/INT32 effective-K accumulator."] k_eff_accum: u64,
        56..60 => #[doc = "Stage-1 expert workgroups (`ceil(num_experts / 4)`)."] num_wgs: i32,
        60..64 => #[doc = "Total routed expert count."] num_experts: i32,
        64..68 => #[doc = "Hidden dimension."] hidden: i32,
        68..72 => #[doc = "Split-K slice (`hidden / 4`)."] k_slice: i32,
        72..76 => #[doc = "Top-K experts per token."] top_k: i32,
        76..80 => #[doc = "Minimum experts kept under top-p truncation."] min_k: i32,
        80..84 => #[doc = "Dynamic top-p probability threshold."] top_p: f32,
        84..88 => #[doc = "Post-normalization routing weight scale."] route_scale: f32,
    }
}

pod_abi_struct! {
    /// 128-byte by-value parameter block for `launch_gdn_restore_and_replay_36l_impl`.
    pub struct GdnRestoreReplay36lParams (size = 128, align = 8, ptrs = [("d_layer_weights", 0), ("conv_snap", 8), ("conv_base", 16), ("rec_snap", 24), ("rec_base", 32), ("replay_qkv", 40), ("replay_a", 48), ("replay_b", 56)]) {
        0..8 => #[doc = "Device pointer table of `GdnReplayLayerPtrs[num_layers]`."] d_layer_weights: u64,
        8..16 => #[doc = "Snapshot FP16 4-slot conv1d ring across layers."] conv_snap: u64,
        16..24 => #[doc = "Active FP16 4-slot conv1d ring across layers."] conv_base: u64,
        24..32 => #[doc = "Snapshot FP32 recurrent state across layers."] rec_snap: u64,
        32..40 => #[doc = "Active FP32 recurrent state across layers."] rec_base: u64,
        40..48 => #[doc = "Replay pre-conv FP16 QKV projections across layers."] replay_qkv: u64,
        48..56 => #[doc = "Replay FP16 decay-gate `a` projections across layers."] replay_a: u64,
        56..64 => #[doc = "Replay FP16 update-gate `b` projections across layers."] replay_b: u64,
        64..72 => #[doc = "Total conv1d channels (`2 * q_dim + v_dim`)."] channels: u64,
        72..80 => #[doc = "`num_k_heads * 128`."] q_dim: u64,
        80..84 => #[doc = "Number of value heads per layer."] num_v_heads: i32,
        84..88 => #[doc = "`num_v_heads / num_k_heads`."] kv_ratio: i32,
        88..92 => #[doc = "Allocated replay token stride per layer."] replay_max_m: i32,
        92..96 => #[doc = "Number of accepted tokens to replay (`1..=8`)."] n_valid: i32,
        96..100 => #[doc = "`channels / 64`."] num_conv_chunks: i32,
        100..104 => #[doc = "Starting conv1d ring position."] pos_start: i32,
        104..108 => #[doc = "Replay token index populating ring slot 0 (`-1` = snapshot)."] slot_src0: i32,
        108..112 => #[doc = "Replay token index populating ring slot 1 (`-1` = snapshot)."] slot_src1: i32,
        112..116 => #[doc = "Replay token index populating ring slot 2 (`-1` = snapshot)."] slot_src2: i32,
        116..120 => #[doc = "Replay token index populating ring slot 3 (`-1` = snapshot)."] slot_src3: i32,
        120..124 => #[doc = "L2 normalization epsilon."] eps: f32,
        124..128 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 112-byte by-value parameter block for `launch_gdn_ab_conv1d_silu_fused_impl`.
    pub struct GdnAbConv1dSiluParams (size = 112, align = 8, ptrs = [("x", 0), ("wa", 8), ("wb", 16), ("out_a", 24), ("out_b", 32), ("qkv_in", 40), ("conv_w", 48), ("conv_bias", 56), ("conv_state", 64), ("qkv_out", 72), ("ring_pos_dev", 80)]) {
        0..8 => #[doc = "Input FP16 hidden states `[m, hidden]`."] x: u64,
        8..16 => #[doc = "FP16 `a` projection weights `[num_v_heads, hidden]`."] wa: u64,
        16..24 => #[doc = "FP16 `b` projection weights `[num_v_heads, hidden]`."] wb: u64,
        24..32 => #[doc = "Output FP16 `a` projections `[m, num_v_heads]`."] out_a: u64,
        32..40 => #[doc = "Output FP16 `b` projections `[m, num_v_heads]`."] out_b: u64,
        40..48 => #[doc = "Input FP16 pre-conv QKV buffer `[m, channels]`."] qkv_in: u64,
        48..56 => #[doc = "FP32 4-tap Conv1D weights `[4, channels]`."] conv_w: u64,
        56..64 => #[doc = "Optional FP32 Conv1D bias `[channels]`."] conv_bias: u64,
        64..72 => #[doc = "In-place FP16 4-slot Conv1D ring `[4, channels]`."] conv_state: u64,
        72..80 => #[doc = "Output FP16 Conv1D+SiLU QKV buffer `[m, channels]`."] qkv_out: u64,
        80..88 => #[doc = "Optional device pointer holding ring position (`0` uses `ring_pos_imm`)."] ring_pos_dev: u64,
        88..92 => #[doc = "Number of value heads."] num_v_heads: i32,
        92..96 => #[doc = "Hidden dimension."] hidden: i32,
        96..100 => #[doc = "`channels / 64`."] num_chunks: i32,
        100..104 => #[doc = "Total Conv1D channel width."] channels: i32,
        104..108 => #[doc = "Immediate Conv1D ring position when `ring_pos_dev == 0`."] ring_pos_imm: i32,
        108..112 => #[doc = "Actual batch token count (`1..=4`)."] m: i32,
    }
}

pod_abi_struct! {
    /// 104-byte by-value parameter block shared by `launch_gqa_flash_decoding_slm` and `launch_gqa_group_flash_decoding` (`Q8_0`, `Q4_0`, & `K8V4`).
    pub struct GqaFlashDecodeParams (size = 104, align = 8, ptrs = [("q_rot", 0), ("k_pages", 8), ("k_scales", 16), ("v_pages", 24), ("v_scales", 32), ("page_table", 40), ("attn_out", 48), ("pos_start_dev", 56)]) {
        0..8 => #[doc = "Rotated FP16 queries `[m, q_dim]`."] q_rot: u64,
        8..16 => #[doc = "Quantized paged K cache storage."] k_pages: u64,
        16..24 => #[doc = "FP16 paged K per-head scales."] k_scales: u64,
        24..32 => #[doc = "Quantized paged V cache storage."] v_pages: u64,
        32..40 => #[doc = "FP16 paged V per-head scales."] v_scales: u64,
        40..48 => #[doc = "Logical-to-physical KV page table."] page_table: u64,
        48..56 => #[doc = "Output FP16 attention tensor `[m, q_dim]`."] attn_out: u64,
        56..64 => #[doc = "Optional device pointer holding `pos_start` (`0` uses `pos_start_imm`)."] pos_start_dev: u64,
        64..72 => #[doc = "`m * n_heads` (used by `SPLIT_KV == 1`)."] total_items: u64,
        72..76 => #[doc = "Batch token count."] m: i32,
        76..80 => #[doc = "Immediate starting token position."] pos_start_imm: i32,
        80..84 => #[doc = "Number of query heads."] n_heads: i32,
        84..88 => #[doc = "Number of KV heads."] n_kv_heads: i32,
        88..92 => #[doc = "`n_heads / n_kv_heads`."] gqa_ratio: i32,
        92..96 => #[doc = "`n_heads * 128`."] q_dim: i32,
        96..100 => #[doc = "Optional ring KV capacity (`0` = unbounded)."] kv_cap: i32,
        100..104 => #[doc = "`1.0f / sqrt(128.0f)`."] inv_sqrt_d: f32,
    }
}

pod_abi_struct! {
    /// 104-byte by-value parameter block for single-tier sparse head_dim=256 GQA decode and split-KV Stage 1 (`Q8_0`/`Q4_0`/`K8V4`).
    pub struct GqaSparseDecode256Params (size = 112, align = 8, ptrs = [("q_rot", 0), ("attn_gate", 8), ("k_pages", 16), ("k_scales", 24), ("v_pages", 32), ("v_scales", 40), ("page_table", 48), ("row_slots", 56), ("row_counts", 64), ("out", 72)]) {
        0..8 => #[doc = "Rotated FP16 queries `[m, q_dim]`."] q_rot: u64,
        8..16 => #[doc = "Optional FP16 attention output gate (`0` if unused or split-S1)."] attn_gate: u64,
        16..24 => #[doc = "INT8 paged K cache storage."] k_pages: u64,
        24..32 => #[doc = "FP16 paged K per-head scales."] k_scales: u64,
        32..40 => #[doc = "INT8 paged V cache storage."] v_pages: u64,
        40..48 => #[doc = "FP16 paged V per-head scales."] v_scales: u64,
        48..56 => #[doc = "Logical-to-physical KV page table."] page_table: u64,
        56..64 => #[doc = "Selected sparse token slots per row."] row_slots: u64,
        64..72 => #[doc = "Active sparse slot counts per row."] row_counts: u64,
        72..80 => #[doc = "Output buffer (`attn_out` FP16 for 1-stage, `split_scratch` FP32 for split-S1)."] out: u64,
        80..84 => #[doc = "Batch token count."] m: i32,
        84..88 => #[doc = "Number of query heads."] n_heads: i32,
        88..92 => #[doc = "Number of KV heads."] n_kv_heads: i32,
        92..96 => #[doc = "`n_heads / n_kv_heads`."] gqa_ratio: i32,
        96..100 => #[doc = "`n_heads * 256`."] q_dim: i32,
        100..104 => #[doc = "Row stride in `row_slots`."] row_slot_stride: i32,
        104..108 => #[doc = "Runtime flags: bits `[1:0]` = `AttnGateType`."] flags: u32,
        108..112 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 112-byte by-value parameter block shared by single-row and batched QSA indexer score + radix Top-K stages.
    pub struct QsaIndexerScoreTopkParams (size = 112, align = 8, ptrs = [("q_idx", 0), ("k_idx", 8), ("k_idx_causal", 16), ("head_weights", 24), ("scores_scratch", 32), ("out_indices", 40), ("out_count", 48), ("step_buf", 56), ("pos_start_dev", 64)]) {
        0..8 => #[doc = "FP32 indexer queries `[m, 4, 128]`."] q_idx: u64,
        8..16 => #[doc = "FP32 compressed indexer keys `[n_bid, 128]`."] k_idx: u64,
        16..24 => #[doc = "Optional batched FP32 causal partial-block keys `[m, 128]`."] k_idx_causal: u64,
        24..32 => #[doc = "Optional FP32 4-head weights."] head_weights: u64,
        32..40 => #[doc = "FP32 block scores scratch `[m, score_stride]`."] scores_scratch: u64,
        40..48 => #[doc = "Output INT32 selected token indices `[m, out_stride]`."] out_indices: u64,
        48..56 => #[doc = "Optional output INT32 selected token counts `[m]`."] out_count: u64,
        56..64 => #[doc = "Optional single-row `QsaStepBuffer*` (`0` if unused or batched)."] step_buf: u64,
        64..72 => #[doc = "Optional batched device pointer holding `pos_start`."] pos_start_dev: u64,
        72..76 => #[doc = "Batch row count (`1` for single-row)."] m: i32,
        76..80 => #[doc = "Immediate batched starting token position."] pos_start_imm: i32,
        80..84 => #[doc = "Immediate single-row KV length."] kv_len_imm: i32,
        84..88 => #[doc = "Immediate single-row compressed block count."] n_bid_imm: i32,
        88..92 => #[doc = "Indexer block compression factor."] compress: i32,
        92..96 => #[doc = "Sparse KV token selection budget."] budget: i32,
        96..100 => #[doc = "Batched row stride in `scores_scratch`."] score_stride: i32,
        100..104 => #[doc = "Batched row stride in `out_indices`."] out_stride: i32,
        104..108 => #[doc = "Non-zero to apply ReLU to block scores."] use_relu: u32,
        108..112 => #[doc = "Score scaling factor."] scale: f32,
    }
}

pod_abi_struct! {
    /// 112-byte by-value parameter block for `launch_qkv_bias_rope_kvwrite_64`.
    pub struct QkvBiasRopeKvwrite64Params (size = 112, align = 8, ptrs = [("qkv", 0), ("qkv_bias", 8), ("rope_cos", 16), ("rope_sin", 24), ("q_out", 32), ("k_pages", 40), ("k_scales", 48), ("v_pages", 56), ("v_scales", 64), ("page_table", 72)]) {
        0..8 => #[doc = "Packed FP16 QKV input `[m, qkv_dim]`."] qkv: u64,
        8..16 => #[doc = "Optional FP16 QKV bias `[qkv_dim]`."] qkv_bias: u64,
        16..24 => #[doc = "FP16 RoPE cosine table."] rope_cos: u64,
        24..32 => #[doc = "FP16 RoPE sine table."] rope_sin: u64,
        32..40 => #[doc = "Rotated FP16 Q output `[m, q_dim]`."] q_out: u64,
        40..48 => #[doc = "INT8 paged/ring K cache storage."] k_pages: u64,
        48..56 => #[doc = "FP16 paged/ring K scales."] k_scales: u64,
        56..64 => #[doc = "INT8 paged/ring V cache storage."] v_pages: u64,
        64..72 => #[doc = "FP16 paged/ring V scales."] v_scales: u64,
        72..80 => #[doc = "Logical-to-physical KV page table."] page_table: u64,
        80..84 => #[doc = "`n_heads + 2 * n_kv`."] total_heads: i32,
        84..88 => #[doc = "Starting token position."] pos_start: i32,
        88..92 => #[doc = "`q_dim + 2 * n_kv * 64`."] qkv_dim: i32,
        92..96 => #[doc = "Number of query heads."] n_heads: i32,
        96..100 => #[doc = "`n_heads * 64`."] q_dim: i32,
        100..104 => #[doc = "Number of KV heads."] n_kv: i32,
        104..108 => #[doc = "SWA ring capacity (`0` = linear paged)."] swa_ring_cap: i32,
        108..112 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 112-byte by-value parameter block shared by `launch_gqa64_sink_decode_impl` and `launch_gqa64_sink_prefill`.
    pub struct Gqa64SinkParams (size = 112, align = 8, ptrs = [("q_rot", 0), ("k_pages", 8), ("k_scales", 16), ("v_pages", 24), ("v_scales", 32), ("page_table", 40), ("sinks", 48), ("out", 56)]) {
        0..8 => #[doc = "Rotated FP16 queries `[m, q_dim]`."] q_rot: u64,
        8..16 => #[doc = "INT8 paged/ring K cache storage."] k_pages: u64,
        16..24 => #[doc = "FP16 paged/ring K scales."] k_scales: u64,
        24..32 => #[doc = "INT8 paged/ring V cache storage."] v_pages: u64,
        32..40 => #[doc = "FP16 paged/ring V scales."] v_scales: u64,
        40..48 => #[doc = "Logical-to-physical KV page table."] page_table: u64,
        48..56 => #[doc = "Optional FP32 learned softmax sink logits `[n_heads]`."] sinks: u64,
        56..64 => #[doc = "Output FP16 attention tensor `[m, q_dim]`."] out: u64,
        64..68 => #[doc = "Query token count (`1` for decode)."] m: i32,
        68..72 => #[doc = "Starting token position (`pos` for decode)."] pos_start: i32,
        72..76 => #[doc = "Number of query heads."] n_heads: i32,
        76..80 => #[doc = "Number of KV heads."] n_kv: i32,
        80..84 => #[doc = "`n_heads / n_kv`."] gqa_ratio: i32,
        84..88 => #[doc = "`n_heads * 64`."] q_dim: i32,
        88..92 => #[doc = "Prefill query WG tiles `ceil(m / 64)` (`0` for decode)."] q_wg_tiles: i32,
        92..96 => #[doc = "Decode window start token index (`0` for prefill)."] kv_start: i32,
        96..100 => #[doc = "Decode active KV length `pos + 1` (`0` for prefill)."] kv_len: i32,
        100..104 => #[doc = "Decode active window length `kv_len - kv_start` (`0` for prefill)."] win_len: i32,
        104..108 => #[doc = "Sliding window span (`0` = full causal)."] swa_window: i32,
        108..112 => #[doc = "SWA ring capacity (`0` = linear paged)."] swa_ring_cap: i32,
    }
}

pod_abi_struct! {
    /// 40-byte by-value parameter block for `launch_dflash2_rmsnorm_f32_to_f16_fast`.
    pub struct Dflash2RmsnormF32ToF16Params (size = 40, align = 8, ptrs = [("x_f32", 0), ("weight", 8), ("out_f16", 16)]) {
        0..8 => #[doc = "Input FP32 residual tensor `[m, hidden]`."] x_f32: u64,
        8..16 => #[doc = "FP32 RMSNorm weights `[hidden]`."] weight: u64,
        16..24 => #[doc = "Output FP16 normalized tensor `[m, hidden]`."] out_f16: u64,
        24..28 => #[doc = "Hidden dimension."] hidden: i32,
        28..32 => #[doc = "`hidden / 64`."] chunks: i32,
        32..36 => #[doc = "`1.0f / hidden`."] inv_hidden: f32,
        36..40 => #[doc = "RMSNorm epsilon."] eps: f32,
    }
}

pod_abi_struct! {
    /// 96-byte by-value parameter block for `launch_dflash2_fused_rmsnorm_conv_prep_impl`.
    pub struct Dflash2FusedRmsnormConvPrepParams (size = 104, align = 8, ptrs = [("residual_f32", 0), ("norm_w", 8), ("conv_base", 16), ("conv_proj_w", 24), ("conv_proj_s", 32), ("out_delta_kernels", 40), ("out_conv_f16", 48), ("out_norm_f16", 56)]) {
        0..8 => #[doc = "Input FP32 residual tensor `[block_size, hidden]`."] residual_f32: u64,
        8..16 => #[doc = "FP32 RMSNorm weights `[hidden]`."] norm_w: u64,
        16..24 => #[doc = "FP16 base 2-tap conv weights."] conv_base: u64,
        24..32 => #[doc = "Packed `W4A16_G128` dynamic conv projection weights."] conv_proj_w: u64,
        32..40 => #[doc = "FP16 dynamic conv projection group scales."] conv_proj_s: u64,
        40..48 => #[doc = "Output FP16 dynamic conv delta kernels."] out_delta_kernels: u64,
        48..56 => #[doc = "Output FP16 prepared causal conv activations."] out_conv_f16: u64,
        56..64 => #[doc = "Optional FP16 RMSNorm writeback buffer (`0` if unused)."] out_norm_f16: u64,
        64..68 => #[doc = "`num_groups / 16`."] ng_tiles: i32,
        68..72 => #[doc = "Hidden dimension."] hidden: i32,
        72..76 => #[doc = "`hidden / 64`."] chunks64: i32,
        76..80 => #[doc = "`hidden / 128`."] num_k_groups: i32,
        80..84 => #[doc = "`hidden / 16`."] num_groups: i32,
        84..88 => #[doc = "Non-zero to write post-norm FP16 activations to `out_norm_f16`."] write_norm: u32,
        88..92 => #[doc = "`1.0f / hidden`."] inv_hidden: f32,
        92..96 => #[doc = "RMSNorm epsilon."] eps: f32,
        96..100 => #[doc = "Actual draft block size (`1..=8`)."] block_size: i32,
        100..104 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 104-byte by-value parameter block shared by head_dim=256 dense GQA decode, split-KV Stage 1, and XMX prefill (`Q8_0`/`Q4_0`/`K8V4`).
    pub struct Gqa256Params (size = 104, align = 8, ptrs = [("q_rot", 0), ("attn_gate", 8), ("k_pages", 16), ("k_scales", 24), ("v_pages", 32), ("v_scales", 40), ("page_table", 48), ("pos_start_dev", 56), ("out", 64)]) {
        0..8 => #[doc = "Rotated FP16 queries `[m, n_heads * 256]`."] q_rot: u64,
        8..16 => #[doc = "Optional FP16 attention output gate (`0` if unused or split-S1)."] attn_gate: u64,
        16..24 => #[doc = "INT8 paged K cache storage."] k_pages: u64,
        24..32 => #[doc = "FP16 paged K per-head scales."] k_scales: u64,
        32..40 => #[doc = "INT8 paged V cache storage."] v_pages: u64,
        40..48 => #[doc = "FP16 paged V per-head scales."] v_scales: u64,
        48..56 => #[doc = "Logical-to-physical KV page table."] page_table: u64,
        56..64 => #[doc = "Optional device pointer holding `pos_start` (`0` uses `pos_start_imm`)."] pos_start_dev: u64,
        64..72 => #[doc = "Output buffer (`attn_out` FP16 for decode/prefill, `split_scratch` FP32 for split-S1)."] out: u64,
        72..76 => #[doc = "Batch token count."] m: i32,
        76..80 => #[doc = "Immediate starting token position (`pos_start` for prefill)."] pos_start_imm: i32,
        80..84 => #[doc = "Number of query attention heads."] n_heads: i32,
        84..88 => #[doc = "Number of KV attention heads."] n_kv_heads: i32,
        88..92 => #[doc = "`n_heads / n_kv_heads`."] gqa_ratio: i32,
        92..96 => #[doc = "`n_heads * 256`."] q_dim: i32,
        96..100 => #[doc = "Prefill query WG tiles `ceil(m / 32)` (`0` for decode)."] q_wg_tiles: i32,
        100..104 => #[doc = "Runtime flags: bits `[1:0]` = `AttnGateType`."] flags: u32,
    }
}

pod_abi_struct! {
    /// 88-byte by-value parameter block for head_dim=128 XMX causal GQA prefill (`Q8_0`, `Q4_0`, or `K8V4`).
    pub struct GqaXmxPrefill128Params (size = 88, align = 8, ptrs = [("q_rot", 0), ("k_pages", 8), ("k_scales", 16), ("v_pages", 24), ("v_scales", 32), ("page_table", 40), ("attn_out", 48)]) {
        0..8 => #[doc = "Rotated FP16 queries `[m, n_heads * 128]`."] q_rot: u64,
        8..16 => #[doc = "Quantized paged K cache storage."] k_pages: u64,
        16..24 => #[doc = "FP16 paged K quantization scales."] k_scales: u64,
        24..32 => #[doc = "Quantized paged V cache storage."] v_pages: u64,
        32..40 => #[doc = "FP16 paged V quantization scales."] v_scales: u64,
        40..48 => #[doc = "Logical-to-physical KV page table."] page_table: u64,
        48..56 => #[doc = "Output FP16 attention tensor `[m, n_heads * 128]`."] attn_out: u64,
        56..60 => #[doc = "Query token count."] m: i32,
        60..64 => #[doc = "Starting token position."] pos_start: i32,
        64..68 => #[doc = "Number of query attention heads."] n_heads: i32,
        68..72 => #[doc = "Number of KV attention heads."] n_kv_heads: i32,
        72..76 => #[doc = "`n_heads / n_kv_heads`."] gqa_ratio: i32,
        76..80 => #[doc = "`n_heads * 128`."] q_dim: i32,
        80..84 => #[doc = "`ceil(m / 64)`."] q_wg_tiles: i32,
        84..88 => #[doc = "`1.0f / sqrt(128.0f)`."] inv_sqrt_d: f32,
    }
}

pod_abi_struct! {
    /// 88-byte by-value parameter block shared by single-row and batched QSA indexer Q/K prep kernels.
    pub struct QsaIndexerPrepQkParams (size = 88, align = 8, ptrs = [("qk_f16", 0), ("q_norm", 8), ("k_norm", 16), ("q_idx_out", 24), ("k_idx_cache", 32), ("k_idx_causal_out", 40), ("pos_start_dev", 48)]) {
        0..8 => #[doc = "Input FP16 packed indexer Q/K tensor `[m, 5 * 128]`."] qk_f16: u64,
        8..16 => #[doc = "Optional FP32 Q RMSNorm weights `[128]`."] q_norm: u64,
        16..24 => #[doc = "Optional FP32 K RMSNorm weights `[128]`."] k_norm: u64,
        24..32 => #[doc = "Optional FP32 normalized indexer Q output `[m, 4, 128]`."] q_idx_out: u64,
        32..40 => #[doc = "Optional FP32 compressed indexer K cache."] k_idx_cache: u64,
        40..48 => #[doc = "Optional batched FP32 causal partial-block K output (`0` for single-row)."] k_idx_causal_out: u64,
        48..56 => #[doc = "Optional device pointer holding `pos_start` (`0` uses `pos_start_imm`)."] pos_start_dev: u64,
        56..60 => #[doc = "Batch token count."] m: i32,
        60..64 => #[doc = "Immediate starting token position."] pos_start_imm: i32,
        64..68 => #[doc = "FP16 row stride of `qk_f16` (`5 * 128`)."] row_stride: i32,
        68..72 => #[doc = "Indexer block compression factor."] compress: i32,
        72..76 => #[doc = "`1.0f / compress`."] inv_compress: f32,
        76..80 => #[doc = "`1.0f / 128.0f`."] inv_hd: f32,
        80..84 => #[doc = "RMSNorm epsilon."] eps: f32,
        84..88 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 80-byte by-value parameter block for `launch_dflash2_kv_append`.
    pub struct Dflash2KvAppendParams (size = 80, align = 8, ptrs = [("kv_in", 0), ("k_norm", 8), ("rope_lo", 16), ("rope_hi", 24), ("k_ctx", 32), ("v_ctx", 40)]) {
        0..8 => #[doc = "Projected FP16 context K/V input buffer `[m, 2 * n_kv_heads * 128]`."] kv_in: u64,
        8..16 => #[doc = "Optional FP32 per-head K RMSNorm weight `[128]`."] k_norm: u64,
        16..24 => #[doc = "Optional FP32 2D factored RoPE low-frequency table."] rope_lo: u64,
        24..32 => #[doc = "Optional FP32 2D factored RoPE high-frequency table."] rope_hi: u64,
        32..40 => #[doc = "Destination circular FP16 K context cache."] k_ctx: u64,
        40..48 => #[doc = "Destination circular FP16 V context cache."] v_ctx: u64,
        48..52 => #[doc = "Token count to append."] m: i32,
        52..56 => #[doc = "Starting sequence position."] pos_start: i32,
        56..60 => #[doc = "Number of KV heads."] n_kv_heads: i32,
        60..64 => #[doc = "`n_kv_heads * 128`."] kv_dim: i32,
        64..68 => #[doc = "Circular KV ring capacity (`0` = linear)."] kv_ring_cap: i32,
        68..72 => #[doc = "Power-of-two ring mask (`kv_ring_cap - 1` or `0`)."] ring_mask: i32,
        72..76 => #[doc = "RMSNorm epsilon."] rms_eps: f32,
        76..80 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 80-byte by-value parameter block for `launch_dflash2_fused_conv_finish_rmsnorm_fast`.
    pub struct Dflash2FusedConvFinishRmsnormParams (size = 80, align = 8, ptrs = [("x_in", 0), ("base_kernel_finish", 8), ("delta_kernels", 16), ("residual_f32", 24), ("norm_w", 32), ("out_norm_f16", 40)]) {
        0..8 => #[doc = "Sublayer FP16 output buffer `[block_size, hidden]`."] x_in: u64,
        8..16 => #[doc = "Optional finish-side base conv kernel weights (`0` if no conv)."] base_kernel_finish: u64,
        16..24 => #[doc = "Optional delta conv kernels from prep stage (`0` if no conv)."] delta_kernels: u64,
        24..32 => #[doc = "In-place FP32 residual buffer `[block_size, hidden]`."] residual_f32: u64,
        32..40 => #[doc = "Next-layer FP32 RMSNorm weight vector `[hidden]`."] norm_w: u64,
        40..48 => #[doc = "Output FP16 normalized activations."] out_norm_f16: u64,
        48..52 => #[doc = "Block size (`1..=16`)."] block_size: i32,
        52..56 => #[doc = "Hidden width (`64..=8192`, `% 64 == 0`)."] hidden: i32,
        56..60 => #[doc = "`hidden / 16`."] num_groups: i32,
        60..64 => #[doc = "`hidden / 64`."] chunks64: i32,
        64..68 => #[doc = "First row offset to normalize."] norm_row_offset: i32,
        68..72 => #[doc = "Number of rows to normalize (`< 0` = `block_size - norm_row_offset`)."] norm_rows: i32,
        72..76 => #[doc = "`1.0f / hidden`."] inv_hidden: f32,
        76..80 => #[doc = "RMSNorm epsilon."] eps: f32,
    }
}

pod_abi_struct! {
    /// 88-byte by-value parameter block shared by `launch_mla_router_noaux_tc` and `launch_mla_router_select_m1`.
    pub struct MlaRouterNoAuxTcParams (size = 88, align = 8, ptrs = [("x", 0), ("gate_w", 8), ("logits", 16), ("e_bias", 24), ("out_ids", 32), ("out_wts", 40), ("out_keff", 48)]) {
        0..8 => #[doc = "Input FP16 normalized hidden states `[m, hidden]` (`0` for `select_m1`)."] x: u64,
        8..16 => #[doc = "FP16 router weights `[num_experts, hidden]` (`0` for `select_m1`)."] gate_w: u64,
        16..24 => #[doc = "Stage-1 FP32 logits (`0` for 1-stage `router_noaux_tc`)."] logits: u64,
        24..32 => #[doc = "Optional FP32 `e_score_correction_bias[num_experts]`."] e_bias: u64,
        32..40 => #[doc = "Output INT32 selected expert IDs `[m, top_k]`."] out_ids: u64,
        40..48 => #[doc = "Output FP32 scaled routing weights `[m, top_k]`."] out_wts: u64,
        48..56 => #[doc = "Optional output INT32 effective `k_eff[m]`."] out_keff: u64,
        56..60 => #[doc = "Token count (`>= 1`)."] m: i32,
        60..64 => #[doc = "Hidden dimension (`% 64 == 0`)."] hidden: i32,
        64..68 => #[doc = "Total routed experts (`1..=256`)."] num_experts: i32,
        68..72 => #[doc = "Active experts per token (`1..=16`)."] top_k: i32,
        72..76 => #[doc = "Router expert group count (`1..=16`)."] n_group: i32,
        76..80 => #[doc = "Active expert groups retained (`1..=n_group`)."] topk_group: i32,
        80..84 => #[doc = "Non-zero to renormalize selected top-k probabilities."] norm_topk_prob: u32,
        84..88 => #[doc = "Multiplicative scaling factor applied to selected routing weights."] routed_scaling_factor: f32,
    }
}

pod_abi_struct! {
    /// 88-byte by-value parameter block shared by `launch_moe_router_stage1_with_shared_gu_impl` and `launch_moe_router_stage1_shared_gu_gate_m1`.
    pub struct MoeRouterStage1SharedGuParams (size = 88, align = 8, ptrs = [("x", 0), ("router_w", 8), ("router_bias", 16), ("logits_scratch", 24), ("shared_gu_qw", 32), ("shared_gu_sc", 40), ("shared_mid", 48)]) {
        0..8 => #[doc = "Input FP16 activations `[m, hidden]`."] x: u64,
        8..16 => #[doc = "FP16 router weights `[num_experts, hidden]`."] router_w: u64,
        16..24 => #[doc = "Optional FP32 router bias `[num_experts]`."] router_bias: u64,
        24..32 => #[doc = "Output Stage-1 FP32 logits `[m, num_experts]`."] logits_scratch: u64,
        32..40 => #[doc = "Interleaved `W4A16_G128` shared-expert gate+up packed weights."] shared_gu_qw: u64,
        40..48 => #[doc = "Interleaved FP16 shared-expert gate+up scales."] shared_gu_sc: u64,
        48..56 => #[doc = "Output FP16 shared-expert intermediate activations `[m, sh_inter]`."] shared_mid: u64,
        56..60 => #[doc = "Router expert workgroups (`ceil(num_experts / 4)` or `/ 8`)."] router_wgs: i32,
        60..64 => #[doc = "`hidden / 32`."] num_c32: i32,
        64..68 => #[doc = "Total routed expert count (`1..=512`)."] num_experts: i32,
        68..72 => #[doc = "Hidden dimension (`% 128 == 0`)."] hidden: i32,
        72..76 => #[doc = "`hidden / 128`."] num_k_groups: i32,
        76..80 => #[doc = "`sh_inter / 16`."] num_sh_tiles: i32,
        80..84 => #[doc = "Shared-expert intermediate width (`% 16 == 0`)."] sh_inter: i32,
        84..88 => #[doc = "Actual batch token count (`1..=4`)."] m: i32,
    }
}

pod_abi_struct! {
    /// 72-byte by-value parameter block for `launch_nemochonk_router_topk`.
    pub struct NemoChonkRouterParams (size = 72, align = 8, ptrs = [("x", 0), ("router_w", 8), ("router_bias", 16), ("out_ids", 24), ("out_wts", 32)]) {
        0..8 => #[doc = "Normalized shortcut FP16 hidden states `[m, hidden]`."] x: u64,
        8..16 => #[doc = "FP16 router weights `[num_experts, hidden]`."] router_w: u64,
        16..24 => #[doc = "Optional FP32 load-balancing router biases `[num_experts]`."] router_bias: u64,
        24..32 => #[doc = "Output INT32 selected expert IDs `[m, top_k]`."] out_ids: u64,
        32..40 => #[doc = "Output FP32 renormalized routing weights `[m, top_k]`."] out_wts: u64,
        40..44 => #[doc = "Total routed experts (`1..=512`)."] num_experts: i32,
        44..48 => #[doc = "Hidden width (`% 32 == 0`)."] hidden: i32,
        48..52 => #[doc = "`hidden / 32`."] num_c32: i32,
        52..56 => #[doc = "Active experts per token (`1..=16`)."] top_k: i32,
        56..60 => #[doc = "Routing weight multiplier."] routed_scale: f32,
        60..64 => #[doc = "Non-zero for score-space bias (`sigmoid(z) + b`)."] bias_in_score_space: u32,
        64..68 => #[doc = "Batch token count."] m: i32,
        68..72 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 88-byte by-value parameter block for `launch_gdp_step`.
    pub struct NemoChonkGdpStepParams (size = 88, align = 8, ptrs = [("qkv_in", 0), ("dbg_in", 8), ("a_log", 16), ("dt_bias", 24), ("o_norm_w", 32), ("state", 40), ("out", 48), ("state_snaps", 56)]) {
        0..8 => #[doc = "Fused post-conv1d+SiLU FP16 `[m, n_heads * 704]`."] qkv_in: u64,
        8..16 => #[doc = "Fused FP16 `[m, n_heads * 68]` (`decay, beta, gate`)."] dbg_in: u64,
        16..24 => #[doc = "Per-head FP32 log-decay scale `[n_heads]`."] a_log: u64,
        24..32 => #[doc = "Per-head FP32 decay bias `[n_heads]`."] dt_bias: u64,
        32..40 => #[doc = "Gated RMSNorm FP32 weight `[n_heads * 64]`."] o_norm_w: u64,
        40..48 => #[doc = "In-place FP32 recurrent state `[n_heads, 64, 128]`."] state: u64,
        48..56 => #[doc = "Output FP16 `[m, n_heads * 64]`."] out: u64,
        56..64 => #[doc = "Optional per-step FP32 state snapshots `[m - 1, n_heads, 64, 128]`."] state_snaps: u64,
        64..68 => #[doc = "Batch token count."] m: i32,
        68..72 => #[doc = "Number of GDP heads."] n_heads: i32,
        72..76 => #[doc = "`n_heads * 704`."] qkv_stride: i32,
        76..80 => #[doc = "`n_heads * 68`."] dbg_stride: i32,
        80..84 => #[doc = "RMSNorm epsilon."] norm_eps: f32,
        84..88 => #[doc = "Optional decay log lower bound (`-1e30` when disabled)."] decay_lb: f32,
    }
}

pod_abi_struct! {
    /// 88-byte by-value parameter block for `launch_dsa_mqa256_fwd`.
    pub struct DsaMqa256FwdParams (size = 88, align = 8, ptrs = [("q_in", 0), ("k_cache", 8), ("v_cache", 16), ("topk_ids", 24), ("out", 32), ("partial_o", 40), ("partial_ml", 48)]) {
        0..8 => #[doc = "Query FP16 activations `[q_len, q_stride]`."] q_in: u64,
        8..16 => #[doc = "Planar MQA-1 FP16 K cache `[max_kv, 256]`."] k_cache: u64,
        16..24 => #[doc = "Planar MQA-1 FP16 V cache `[max_kv, 256]`."] v_cache: u64,
        24..32 => #[doc = "Optional sparse INT32 top-K indices `[q_len, topk]`."] topk_ids: u64,
        32..40 => #[doc = "Direct FP16 output `[q_len, n_heads * 256]` (`num_splits == 1`)."] out: u64,
        40..48 => #[doc = "Split-KV FP32 partial output (`num_splits > 1`)."] partial_o: u64,
        48..56 => #[doc = "Split-KV FP32 partial `(m, l)` (`num_splits > 1`)."] partial_ml: u64,
        56..60 => #[doc = "Query token count."] q_len: i32,
        60..64 => #[doc = "Starting sequence position."] start_pos: i32,
        64..68 => #[doc = "DSA top-K budget."] topk: i32,
        68..72 => #[doc = "Row stride of `q_in` (`>= n_heads * 256`)."] q_stride: i32,
        72..76 => #[doc = "Query head count (`1..=16`)."] n_heads: i32,
        76..80 => #[doc = "KV split factor (`>= 1`)."] num_splits: i32,
        80..84 => #[doc = "Attention softmax scale."] scale: f32,
        84..88 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 64-byte by-value parameter block for `launch_nvfp4_dpas_prefill`.
    pub struct Nvfp4DpasPrefillParams (size = 64, align = 8, ptrs = [("x", 0), ("qweight", 8), ("scales", 16), ("residual_add", 24), ("y", 32)]) {
        0..8 => #[doc = "Input FP16 activations `[m, k]`."] x: u64,
        8..16 => #[doc = "Packed `NVFP4_G16` weights."] qweight: u64,
        16..24 => #[doc = "FP8 E4M3 (`uint8_t`) group scales."] scales: u64,
        24..32 => #[doc = "Optional FP16 residual tensor `[m, n]`."] residual_add: u64,
        32..40 => #[doc = "Output FP16 tensor `[m, n]`."] y: u64,
        40..44 => #[doc = "Batch token count."] m: i32,
        44..48 => #[doc = "Output width (`% 16 == 0`)."] n: i32,
        48..52 => #[doc = "Input width (`% 64 == 0`)."] k: i32,
        52..56 => #[doc = "`n / 16`."] num_n_tiles: i32,
        56..60 => #[doc = "`k / 64`."] num_k_blocks: i32,
        60..64 => #[doc = "FP32 per-tensor global scale."] global_scale: f32,
    }
}

pod_abi_struct! {
    /// 64-byte by-value parameter block shared by `launch_fused_gate_up_silu_prefill_slm` and `launch_w4a16_g32_asym_gate_up_silu_prefill_slm`.
    pub struct FusedGateUpSiluPrefillSlmParams (size = 64, align = 8, ptrs = [("x", 0), ("qw_interleaved", 8), ("sc_interleaved", 16), ("out_mid", 24)]) {
        0..8 => #[doc = "Input FP16 activations `[m, hidden]`."] x: u64,
        8..16 => #[doc = "Tile-interleaved packed quantized gate+up weights."] qw_interleaved: u64,
        16..24 => #[doc = "Tile-interleaved FP16 group scales (`scale_min` for G32 asym)."] sc_interleaved: u64,
        24..32 => #[doc = "Output FP16 SwiGLU intermediate `[m, inter]`."] out_mid: u64,
        32..36 => #[doc = "Batch token count."] m: i32,
        36..40 => #[doc = "Intermediate width (`% 16 == 0`)."] inter: i32,
        40..44 => #[doc = "Hidden dimension."] hidden: i32,
        44..48 => #[doc = "`inter / 16`."] num_tiles: i32,
        48..52 => #[doc = "Active K-group count (`hidden / 128` or `hidden / 32`)."] num_k_groups: i32,
        52..56 => #[doc = "Padded K-group stride (G32 asym; `0` for W4A16_G128)."] padded_k_groups: i32,
        56..60 => #[doc = "`ceil(m / 64)`."] num_m_wgs: i32,
        60..64 => #[doc = "`ceil(num_tiles / 4)`."] num_n_wgs: i32,
    }
}

pod_abi_struct! {
    /// 72-byte by-value parameter block for `launch_q8_g128_gate_up_silu_f16_slm`.
    pub struct Q8GateUpSiluParams (size = 72, align = 8, ptrs = [("x", 0), ("gate_qw", 8), ("gate_sc", 16), ("up_qw", 24), ("up_sc", 32), ("out", 40)]) {
        0..8 => #[doc = "Input FP16 activations `[m, in_features]`."] x: u64,
        8..16 => #[doc = "Gate packed `Q8_0_G128` weights."] gate_qw: u64,
        16..24 => #[doc = "Gate FP16 group scales."] gate_sc: u64,
        24..32 => #[doc = "Up packed `Q8_0_G128` weights."] up_qw: u64,
        32..40 => #[doc = "Up FP16 group scales."] up_sc: u64,
        40..48 => #[doc = "Output FP16 `[m, inter_features]`."] out: u64,
        48..52 => #[doc = "Batch token count."] m: i32,
        52..56 => #[doc = "Intermediate width (`% 16 == 0`)."] inter_features: i32,
        56..60 => #[doc = "Input width (`% 128 == 0`)."] in_features: i32,
        60..64 => #[doc = "`inter_features / 16`."] num_n_tiles: i32,
        64..68 => #[doc = "`in_features / 128`."] num_k_groups: i32,
        68..72 => #[doc = "`ceil(num_k_groups / split_k)`."] kg_per_split: i32,
    }
}

pod_abi_struct! {
    /// 80-byte by-value parameter block shared by `launch_q8_g128_{linear_f16,linear_f16_verify,dpas_prefill}_slm`.
    pub struct Q8G128LinearParams (size = 80, align = 8, ptrs = [("x", 0), ("qweight", 8), ("scales", 16), ("bias", 24), ("residual_add", 32), ("out", 40)]) {
        0..8 => #[doc = "Input FP16 activations `[m, in_features]`."] x: u64,
        8..16 => #[doc = "Packed `Q8_0_G128` weights."] qweight: u64,
        16..24 => #[doc = "FP16 group scales."] scales: u64,
        24..32 => #[doc = "Optional FP16 bias `[out_features]`."] bias: u64,
        32..40 => #[doc = "Optional FP16 residual `[m, out_features]`."] residual_add: u64,
        40..48 => #[doc = "Output FP16 `[m, out_features]`."] out: u64,
        48..52 => #[doc = "Batch token count."] m: i32,
        52..56 => #[doc = "Output width (`% 16 == 0`)."] out_features: i32,
        56..60 => #[doc = "Input width (`% 128 == 0`)."] in_features: i32,
        60..64 => #[doc = "`out_features / 16`."] num_n_tiles: i32,
        64..68 => #[doc = "`in_features / 128`."] num_k_groups: i32,
        68..72 => #[doc = "`ceil(num_k_groups / split_k)` (`0` for prefill)."] kg_per_split: i32,
        72..76 => #[doc = "Prefill M workgroups `ceil(m / 128)` (`0` for GEMV/verify)."] num_m_wgs: i32,
        76..80 => #[doc = "Prefill N workgroups `ceil(num_n_tiles / 8)` (`0` for GEMV/verify)."] num_n_wgs: i32,
    }
}

pod_abi_struct! {
    /// 72-byte by-value parameter block shared by `launch_w4a16_g32_asym_dpas_prefill_{slm,small}`.
    pub struct W4a16G32AsymLinearParams (size = 72, align = 8, ptrs = [("x", 0), ("qweight", 8), ("scale_min", 16), ("residual_add", 24), ("y", 32)]) {
        0..8 => #[doc = "Input FP16 activations `[m, k]`."] x: u64,
        8..16 => #[doc = "Packed `W4A16_G32_ASYM` weights."] qweight: u64,
        16..24 => #[doc = "Interleaved FP16 `(scale, min)` group descriptors."] scale_min: u64,
        24..32 => #[doc = "Optional FP16 residual `[m, n]`."] residual_add: u64,
        32..40 => #[doc = "Output FP16 `[m, n]`."] y: u64,
        40..44 => #[doc = "Batch token count."] m: i32,
        44..48 => #[doc = "Output width (`% 16 == 0`)."] n: i32,
        48..52 => #[doc = "Input width (`% 32 == 0`)."] k: i32,
        52..56 => #[doc = "`n / 16`."] num_n_tiles: i32,
        56..60 => #[doc = "`k / 32`."] active_kg: i32,
        60..64 => #[doc = "`ceil(k / 64) * 2`."] padded_kg: i32,
        64..68 => #[doc = "SLM prefill M workgroups `ceil(m / 128)` (`0` for small)."] num_m_wgs: i32,
        68..72 => #[doc = "SLM prefill N workgroups `ceil(num_n_tiles / 8)` (`0` for small)."] num_n_wgs: i32,
    }
}

pod_abi_struct! {
    /// 72-byte by-value parameter block for `launch_w4a16_dpas_prefill_slm` (paired with `PlanarSplit3` when `SPLIT_OUT=true`).
    pub struct W4a16DpasPrefillSlmParams (size = 72, align = 8, ptrs = [("x", 0), ("qweight", 8), ("scales", 16), ("residual_add", 24), ("y", 32)]) {
        0..8 => #[doc = "Input FP16 activations `[m, k]`."] x: u64,
        8..16 => #[doc = "Packed `W4A16_G128` weights."] qweight: u64,
        16..24 => #[doc = "FP16 group scales."] scales: u64,
        24..32 => #[doc = "Optional FP16 residual `[m, n]` (`0` when split)."] residual_add: u64,
        32..40 => #[doc = "Output FP16 `[m, n]` (`0` when split)."] y: u64,
        40..44 => #[doc = "Batch token count."] m: i32,
        44..48 => #[doc = "Output width (`% 16 == 0`)."] n: i32,
        48..52 => #[doc = "Input width (`% 128 == 0`)."] k: i32,
        52..56 => #[doc = "`n / 16`."] num_n_tiles: i32,
        56..60 => #[doc = "`k / 128`."] num_k_groups: i32,
        60..64 => #[doc = "`num_k_groups * 4`."] total_chunks: i32,
        64..68 => #[doc = "`ceil(m / 128)`."] num_m_wgs: i32,
        68..72 => #[doc = "`ceil(num_n_tiles / 8)`."] num_n_wgs: i32,
    }
}

pod_abi_struct! {
    /// 88-byte by-value parameter block for `launch_inkling_o_proj_sconv_res`.
    pub struct InklingOProjSconvResParams (size = 88, align = 8, ptrs = [("x", 0), ("o_w", 8), ("o_s", 16), ("w_static", 24), ("ring", 32), ("res_in", 40), ("out", 48), ("pos_dev", 56)]) {
        0..8 => #[doc = "Input FP16 attention output `[q_dim]`."] x: u64,
        8..16 => #[doc = "Packed `W4A16_G128` O-projection weights."] o_w: u64,
        16..24 => #[doc = "FP16 O-projection group scales."] o_s: u64,
        24..32 => #[doc = "FP32 static 4-tap sconv weights."] w_static: u64,
        32..40 => #[doc = "FP16 16-slot sconv history ring."] ring: u64,
        40..48 => #[doc = "Optional FP16 residual input `[hidden]`."] res_in: u64,
        48..56 => #[doc = "Output FP16 `[hidden]`."] out: u64,
        56..64 => #[doc = "Optional device pointer holding token position (`0` uses `pos_imm`)."] pos_dev: u64,
        64..68 => #[doc = "Hidden dimension (`% 16 == 0`)."] hidden: i32,
        68..72 => #[doc = "Attention input width (`% 128 == 0`)."] q_dim: i32,
        72..76 => #[doc = "Immediate token position when `pos_dev == 0`."] pos_imm: i32,
        76..80 => #[doc = "`hidden / 16`."] num_n_tiles: i32,
        80..84 => #[doc = "`q_dim / 128`."] num_k_groups: i32,
        84..88 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 16-byte per-row output record written by 32-WG 2-stage `launch_gpu_argmax_top1_prob_f32_stage2`.
    pub struct ArgmaxTop1ProbResult (size = 16, align = 4, ptrs = []) {
        0..4 => #[doc = "Winning argmax vocabulary index (deterministic lowest-index tie-break)."] argmax_id: u32,
        4..8 => #[doc = "Exact top-1 softmax probability `1.0f / sum_j exp(logit_j - max_logit)`."] top1_prob: f32,
        8..12 => #[doc = "Maximum logit value across the row."] max_logit: f32,
        12..16 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 48-byte by-value parameter block shared by 32-WG Stage-1 and Stage-2 `launch_gpu_argmax_top1_prob_f32_stage{1,2}`.
    pub struct GpuArgmaxTop1ProbParams (size = 48, align = 8, ptrs = [("logits", 0), ("scratch_vals", 8), ("scratch_idxs", 16), ("scratch_sums", 24), ("out_results", 32)]) {
        0..8 => #[doc = "Input FP32 logits `[m, vocab]` (64B-aligned; `vocab % 16 == 0` when `m > 1`)."] logits: u64,
        8..16 => #[doc = "Stage-1/2 per-WG max logit scratch `[m, 32]` FP32 (64B-aligned)."] scratch_vals: u64,
        16..24 => #[doc = "Stage-1/2 per-WG argmax index scratch `[m, 32]` I32 (64B-aligned)."] scratch_idxs: u64,
        24..32 => #[doc = "Stage-1/2 per-WG online exp-sum scratch `[m, 32]` FP32 (64B-aligned)."] scratch_sums: u64,
        32..40 => #[doc = "Output `[m]` `ArgmaxTop1ProbResult` records (16B each, 16B-aligned)."] out_results: u64,
        40..44 => #[doc = "Batch row count (`1..=16`)."] m: i32,
        44..48 => #[doc = "Vocabulary size (`>= 1`)."] vocab: i32,
    }
}

pod_abi_struct! {
    /// 88-byte unified by-value parameter block for native MXFP8_G32, Q6_K, and Q5_K dense linear, lm_head, and fused Gate+Up+SwiGLU kernels.
    pub struct DenseQuantLinearParams (size = 88, align = 8, ptrs = [("x", 0), ("qweight", 8), ("scales", 16), ("up_qweight", 24), ("up_scales", 32), ("bias", 40), ("residual_add", 48), ("y", 56)]) {
        0..8 => #[doc = "Input FP16 activations `[m, k]`."] x: u64,
        8..16 => #[doc = "Packed `TILE_N = 16` primary/gate quantized weights."] qweight: u64,
        16..24 => #[doc = "Packed `TILE_N = 16` primary/gate byte scales."] scales: u64,
        24..32 => #[doc = "Optional packed `TILE_N = 16` up quantized weights (Gate+Up+SwiGLU; 0 otherwise)."] up_qweight: u64,
        32..40 => #[doc = "Optional packed `TILE_N = 16` up byte scales (Gate+Up+SwiGLU; 0 otherwise)."] up_scales: u64,
        40..48 => #[doc = "Optional FP16 per-output-channel bias `[n]` (0 if unused)."] bias: u64,
        48..56 => #[doc = "Optional FP16 residual tensor `[m, n]` added before FP16 store (0 if unused)."] residual_add: u64,
        56..64 => #[doc = "Output buffer (`half[m, n]` when `flags & 1 == 0`, `float[m, n]` when `flags & 1 != 0`)."] y: u64,
        64..68 => #[doc = "Batch token count (`>= 1`)."] m: i32,
        68..72 => #[doc = "Output columns (`inter` for Gate+Up+SwiGLU; multiple of 16)."] n: i32,
        72..76 => #[doc = "Reduction dimension (`% 32 == 0` MXFP8, `% 256 == 0` Q6_K/Q5_K)."] k: i32,
        76..80 => #[doc = "`n / 16`."] num_n_tiles: i32,
        80..84 => #[doc = "`k / GROUP_SIZE`."] num_k_groups: i32,
        84..88 => #[doc = "Runtime epilogue flags: bit 0 (`0x1`) writes FP32 logits to `y` instead of FP16."] flags: u32,
    }
}

pod_abi_struct! {
    /// 96-byte unified by-value parameter block for native low-bit dense linear, gate_up_silu, & lm_head kernels (`IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`).
    pub struct LowBitLinearParams (size = 96, align = 8, ptrs = [("x", 0), ("qweight", 8), ("scales", 16), ("up_qweight", 24), ("up_scales", 32), ("lut", 40), ("bias", 48), ("residual_add", 56), ("y", 64)]) {
        0..8 => #[doc = "Input FP16 activations `[m, k]`."] x: u64,
        8..16 => #[doc = "Packed `TILE_N = 16, K_BLK = 256` quantized weights (or gate weights)."] qweight: u64,
        16..24 => #[doc = "Packed `TILE_N = 16` byte scales (or gate scales)."] scales: u64,
        24..32 => #[doc = "Optional up-projection packed weights for `gate_up_silu` (0 otherwise)."] up_qweight: u64,
        32..40 => #[doc = "Optional up-projection byte scales for `gate_up_silu` (0 otherwise)."] up_scales: u64,
        40..48 => #[doc = "Read-only device codebook LUT sub-table (0 for LUT-free `Q3_K`)."] lut: u64,
        48..56 => #[doc = "Optional FP16 per-output-channel bias `[n]` (0 if unused)."] bias: u64,
        56..64 => #[doc = "Optional FP16 residual tensor `[m, n]` (0 if unused)."] residual_add: u64,
        64..72 => #[doc = "Output buffer (`half[m, n]` when `flags & 1 == 0`, `float[m, n]` when `flags & 1 != 0`)."] y: u64,
        72..76 => #[doc = "Batch token count (`>= 1`)."] m: i32,
        76..80 => #[doc = "Output columns (`% 16 == 0`)."] n: i32,
        80..84 => #[doc = "Reduction dimension (`% 256 == 0`)."] k: i32,
        84..88 => #[doc = "`n / 16`."] num_n_tiles: i32,
        88..92 => #[doc = "`k / 256`."] num_k_groups: i32,
        92..96 => #[doc = "Runtime flags: bit 0 (`0x1`) writes FP32 logits to `y`."] flags: u32,
    }
}

pod_abi_struct! {
    /// 120-byte by-value parameter block shared by M=1 low-bit MoE Gate+Up+SwiGLU and Down+Accum kernels.
    pub struct MoeLowBitM1Params (size = 120, align = 8, ptrs = [("x", 0), ("experts_qw", 8), ("experts_sc", 16), ("lut", 24), ("active_expert_ids", 32), ("active_expert_weights", 40), ("residual_add", 48), ("y", 56)]) {
        0..8 => #[doc = "Input FP16 activations (`[hidden]` for GU, `[num_active, inter]` for Down)."] x: u64,
        8..16 => #[doc = "Hot-bank packed `TILE_N = 16, K_BLK = 256` expert weights."] experts_qw: u64,
        16..24 => #[doc = "Hot-bank packed byte scales."] experts_sc: u64,
        24..32 => #[doc = "Read-only device codebook LUT sub-table (0 for LUT-free formats)."] lut: u64,
        32..40 => #[doc = "Active hot-bank expert slot IDs `[num_active]`."] active_expert_ids: u64,
        40..48 => #[doc = "Active FP32 routing weights `[num_active]` (Down only; 0 for GU)."] active_expert_weights: u64,
        48..56 => #[doc = "Optional FP16 residual `[hidden]` (Down only; 0 otherwise)."] residual_add: u64,
        56..64 => #[doc = "Output FP16 buffer (`[num_active, inter]` for GU, `[hidden]` for Down)."] y: u64,
        64..72 => #[doc = "Per-expert `u32` word stride in `experts_qw`."] expert_qw_stride: u64,
        72..80 => #[doc = "Per-expert byte stride in `experts_sc`."] expert_sc_stride: u64,
        80..84 => #[doc = "`inter / 16` (GU) or `hidden / 16` (Down)."] num_n_tiles: i32,
        84..88 => #[doc = "`num_active * num_n_tiles` (GU) or `0` (Down)."] total_tiles: i32,
        88..92 => #[doc = "`k_dim / 256`."] num_k_groups: i32,
        92..96 => #[doc = "Active routed expert count."] num_active: i32,
        96..100 => #[doc = "`inter` (GU) or `hidden` (Down)."] n_dim: i32,
        100..104 => #[doc = "`hidden` (GU) or `inter` (Down)."] k_dim: i32,
        104..108 => #[doc = "Optional SwiGLU gate softcap (`0.0` disabled)."] gate_cap: f32,
        108..112 => #[doc = "Optional SwiGLU up softcap (`0.0` disabled)."] up_cap: f32,
        112..116 => #[doc = "Format sub-mode flags (`Q2`: bit 0 = `Q2_0`; `IQ2`: `0=XXS, 1=XS, 2=S`)."] flags: u32,
        116..120 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 136-byte by-value parameter block shared by Grouped XMX low-bit MoE Gate+Up+SwiGLU and Down Stage-1 kernels.
    pub struct MoeLowBitGroupedParams (size = 136, align = 8, ptrs = [("x", 0), ("experts_qw", 8), ("experts_sc", 16), ("lut", 24), ("group_slots", 32), ("group_tok_cnt", 40), ("group_in_ids", 48), ("group_pair_ids", 56), ("group_tok_wts", 64), ("y", 72)]) {
        0..8 => #[doc = "Input FP16 activations (`[m, hidden]` for GU, `[pairs, inter]` for Down)."] x: u64,
        8..16 => #[doc = "Hot-bank packed `TILE_N = 16, K_BLK = 256` expert weights."] experts_qw: u64,
        16..24 => #[doc = "Hot-bank packed byte scales."] experts_sc: u64,
        24..32 => #[doc = "Read-only device codebook LUT sub-table (0 for LUT-free formats)."] lut: u64,
        32..40 => #[doc = "Hot-bank expert slot index per active group."] group_slots: u64,
        40..48 => #[doc = "Active token count per group."] group_tok_cnt: u64,
        48..56 => #[doc = "Flattened input row IDs (`group_tok_ids` for GU, `group_pair_ids` for Down)."] group_in_ids: u64,
        56..64 => #[doc = "Flattened output `(token, topk)` pair IDs."] group_pair_ids: u64,
        64..72 => #[doc = "Flattened FP32 routing weights (Down only; 0 for GU)."] group_tok_wts: u64,
        72..80 => #[doc = "Output FP16 buffer (`out_mid` for GU, `pair_out_half` for Down S1)."] y: u64,
        80..88 => #[doc = "Per-expert `u32` word stride in `experts_qw`."] expert_qw_stride: u64,
        88..96 => #[doc = "Per-expert byte stride in `experts_sc`."] expert_sc_stride: u64,
        96..100 => #[doc = "Workgroups per expert group (`ceil(num_tiles / 16)`)."] wgs_per_group: i32,
        100..104 => #[doc = "Active expert group count."] num_groups: i32,
        104..108 => #[doc = "Row stride in `group_in_ids`/`group_pair_ids`/`group_tok_wts`."] group_stride: i32,
        108..112 => #[doc = "`out_dim / 16`."] num_tiles: i32,
        112..116 => #[doc = "`k_dim / 256`."] num_k_groups: i32,
        116..120 => #[doc = "`inter` (GU) or `hidden` (Down)."] out_dim: i32,
        120..124 => #[doc = "`hidden` (GU) or `inter` (Down)."] k_dim: i32,
        124..128 => #[doc = "Optional SwiGLU gate softcap (`0.0` disabled)."] gate_cap: f32,
        128..132 => #[doc = "Optional SwiGLU up softcap (`0.0` disabled)."] up_cap: f32,
        132..136 => #[doc = "Format sub-mode flags (`Q2`: bit 0 = `Q2_0`; `IQ2`: `0=XXS, 1=XS, 2=S`)."] flags: u32,
    }
}

pod_abi_struct! {
    /// 72-byte by-value parameter block for strided Mamba-2 causal depthwise conv1d (`k=4`) + SiLU + 4-slot ring update.
    pub struct Mamba2Conv1dParams (size = 72, align = 8, ptrs = [("zxbc_in", 0), ("conv_w", 8), ("conv_bias", 16), ("conv_state", 24), ("xbc_out", 32), ("ring_pos_dev", 40)]) {
        0..8 => #[doc = "Strided `in_proj` output `[m, in_stride]` FP16."] zxbc_in: u64,
        8..16 => #[doc = "Transposed depthwise conv1d weights `[4, conv_dim]` FP32."] conv_w: u64,
        16..24 => #[doc = "Optional conv1d bias `[conv_dim]` FP32 (0 when absent)."] conv_bias: u64,
        24..32 => #[doc = "4-slot conv1d ring state `[4, conv_dim]` FP16."] conv_state: u64,
        32..40 => #[doc = "Contiguous post-conv1d+SiLU `[m, conv_dim]` FP16 output."] xbc_out: u64,
        40..48 => #[doc = "Optional device-side ring position override (0 to use `ring_pos_imm`)."] ring_pos_dev: u64,
        48..52 => #[doc = "Token count (`m > 0`)."] m: i32,
        52..56 => #[doc = "Conv1d channel width `d_inner + 2 * n_groups * d_state` (`% 64 == 0`)."] conv_dim: i32,
        56..60 => #[doc = "Row stride in FP16 elements of `zxbc_in` (`in_proj_dim`)."] in_stride: i32,
        60..64 => #[doc = "Column offset in FP16 elements of `xBC` inside each `zxbc_in` row (`d_inner`)."] in_offset: i32,
        64..68 => #[doc = "`conv_dim / 64`."] num_chunks: i32,
        68..72 => #[doc = "Immediate ring write slot base position."] ring_pos_imm: i32,
    }
}

pod_abi_struct! {
    /// 96-byte by-value parameter block for Mamba-2 selective state-space scan (`M=1` decode and `M>1` prefill).
    pub struct Mamba2SsdScanParams (size = 96, align = 8, ptrs = [("zxbc_in", 0), ("xbc_conv", 8), ("a_neg", 16), ("d_skip", 24), ("dt_bias", 32), ("ssm_state", 40), ("y_out", 48)]) {
        0..8 => #[doc = "Strided `in_proj` output `[m, in_stride]` FP16 (supplies `dt_raw` at `dt_offset`)."] zxbc_in: u64,
        8..16 => #[doc = "Contiguous post-conv1d+SiLU `[m, d_inner + 2 * n_groups * ssm_state_size]` FP16."] xbc_conv: u64,
        16..24 => #[doc = "Negative decay rates `A = -exp(A_log)` `[n_heads]` FP32."] a_neg: u64,
        24..32 => #[doc = "Skip connection weights `D` `[n_heads]` FP32."] d_skip: u64,
        32..40 => #[doc = "Discretization bias `dt_bias` `[n_heads]` FP32."] dt_bias: u64,
        40..48 => #[doc = "Recurrent SSM state `[n_heads, head_dim, ssm_state_size]` FP32."] ssm_state: u64,
        48..56 => #[doc = "Pre-norm SSM output `[m, n_heads * head_dim]` FP32."] y_out: u64,
        56..60 => #[doc = "Token count (`m > 0`)."] m: i32,
        60..64 => #[doc = "Number of Mamba-2 heads (e.g. `64`)."] n_heads: i32,
        64..68 => #[doc = "Per-head dimension (e.g. `64`, `% 16 == 0`)."] head_dim: i32,
        68..72 => #[doc = "SSM state width (`128`)."] ssm_state_size: i32,
        72..76 => #[doc = "Number of B/C groups (`n_heads % n_groups == 0`, e.g. `8`)."] n_groups: i32,
        76..80 => #[doc = "Row stride in FP16 elements of `zxbc_in` (`in_proj_dim`)."] in_stride: i32,
        80..84 => #[doc = "Column offset of `dt_raw` inside each `zxbc_in` row (`d_inner + conv_dim`)."] dt_offset: i32,
        84..88 => #[doc = "Optional lower clamp on `dt` (applied when `dt_max > 0.0`)."] dt_min: f32,
        88..92 => #[doc = "Optional upper clamp on `dt` (`0.0` disables clamping)."] dt_max: f32,
        92..96 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}

pod_abi_struct! {
    /// 56-byte by-value parameter block for Mamba-2 `norm_before_gate=false` gated group-wise RMSNorm.
    pub struct Mamba2GatedGroupRmsNormParams (size = 56, align = 8, ptrs = [("y_in", 0), ("z_in", 8), ("norm_w", 16), ("out", 24)]) {
        0..8 => #[doc = "Pre-norm SSM output `[m, d_inner]` FP32."] y_in: u64,
        8..16 => #[doc = "Strided gate input `[m, z_stride]` FP16 (reads `0..d_inner` per row)."] z_in: u64,
        16..24 => #[doc = "RMSNorm weights `[d_inner]` FP32."] norm_w: u64,
        24..32 => #[doc = "Normalized output `[m, d_inner]` FP16."] out: u64,
        32..36 => #[doc = "Token count (`m > 0`)."] m: i32,
        36..40 => #[doc = "Inner width `n_heads * head_dim` (`% 64 == 0`)."] d_inner: i32,
        40..44 => #[doc = "Number of RMSNorm groups (`(d_inner / n_groups) % 16 == 0`)."] n_groups: i32,
        44..48 => #[doc = "Row stride in FP16 elements of `z_in` (`in_proj_dim`)."] z_stride: i32,
        48..52 => #[doc = "RMSNorm epsilon (e.g. `1e-5`)."] eps: f32,
        52..56 => #[doc = "Explicit trailing alignment padding (must be 0)."] pad: u32,
    }
}
