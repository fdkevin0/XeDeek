//! Type-driven offline RAW/WAW/WAR GPU memory hazard detector and POD pointer access declarations.

use std::collections::HashMap;
use std::fmt;

use crate::error::{L0Error, L0Result};
use crate::pack::pod_abi::{
    ArgmaxTop1ProbResult, DenseQuantLinearParams, Dflash2FusedConvFinishRmsnormParams,
    Dflash2FusedQkvBidirAttnParams, Dflash2FusedRmsnormConvPrepParams, Dflash2KvAppendParams,
    Dflash2RmsnormF32ToF16Params, Dhc4NormDownSiluParams, DsaMqa256FwdParams,
    Eagle3DualRmsnormConcatParams, FusedGateUpSiluPrefillSlmParams, FusedQknormRopeKvwriteParams,
    GdnAbConv1dSiluParams, GdnRecurrentBatchedParams, GdnReplayLayerPtrs,
    GdnRestoreReplay36lParams, GpuArgmaxTop1ProbParams, Gqa256Params, Gqa64SinkParams,
    GqaFlashDecodeParams, GqaSparseDecode256Params, GqaUsmSparseDecode256Params,
    GqaXmxPrefill128Params, InklingAttnPrepStoreQ8Params, InklingControllerV2Params,
    InklingDepthNormParams, InklingMoeRouterTopkParams, InklingOProjSconvResParams,
    InklingQrgsKvW4a16Params, LowBitLinearParams, Mamba2Conv1dParams,
    Mamba2GatedGroupRmsNormParams, Mamba2SsdScanParams, MlaAbsorbedDecodeParams,
    MlaFlashPrefillParams, MlaRopeKvWriteParams, MlaRouterNoAuxTcParams,
    MoeBuildPrefillHotMetaParams, MoeDownReduceHcInjectParams, MoeDownSconvResParams,
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeLowBitGroupedParams, MoeLowBitM1Params,
    MoeM1DownAccumParams, MoeM1GateUpParams, MoeRouter512Stage2Params,
    MoeRouterStage1SharedGuParams, MoeW4a16DownAccumHcInjectParams, MoeW4a16DownMbHcInjectParams,
    NemoChonkGdpStepParams, NemoChonkRouterParams, Nvfp4DpasPrefillParams, PlanarSplit3,
    Q8G128LinearParams, Q8GateUpSiluParams, QknormPropeKvwriteWithIdxParams,
    QkvBiasRopeKvwrite64Params, QsaIndexerPrepQkParams, QsaIndexerScoreTopkParams, QsaStepBuffer,
    RealPleGateConvAddParams, SwaAttnDecodeParams, SwaAttnVerifyParams, W4a16DpasPrefillSlmParams,
    W4a16G32AsymLinearParams, DEVICE_HOT_BATCH_META_BYTES,
};

/// Memory access mode for a device pointer interval touched by a GPU command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessMode {
    /// Read-only device memory access (e.g. [`crate::DevBufRef`]).
    Read,
    /// Write-only device memory access (e.g. [`crate::DevBufMut`]).
    Write,
    /// Explicit in-place read-modify-write device memory access.
    ReadWrite,
}

impl AccessMode {
    /// Returns `true` if this access reads device memory.
    #[inline]
    pub const fn is_read(self) -> bool {
        matches!(self, Self::Read | Self::ReadWrite)
    }

    /// Returns `true` if this access writes device memory.
    #[inline]
    pub const fn is_write(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }
}

/// Half-open VRAM byte interval `[addr, addr + byte_len)` accessed by a GPU command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryAccess {
    /// Starting 64-bit device address (non-zero for active accesses).
    pub addr: u64,
    /// Byte length of the accessed slice (`> 0` for active accesses).
    pub byte_len: u64,
    /// Read, Write, or explicit in-place ReadWrite mode.
    pub mode: AccessMode,
    /// Diagnostic label naming the operand or POD field.
    pub label: &'static str,
}

impl MemoryAccess {
    /// Construct a read-only access interval `[addr, addr + byte_len)`.
    #[inline]
    pub const fn read(addr: u64, byte_len: u64, label: &'static str) -> Self {
        Self {
            addr,
            byte_len,
            mode: AccessMode::Read,
            label,
        }
    }

    /// Construct a write-only access interval `[addr, addr + byte_len)`.
    #[inline]
    pub const fn write(addr: u64, byte_len: u64, label: &'static str) -> Self {
        Self {
            addr,
            byte_len,
            mode: AccessMode::Write,
            label,
        }
    }

    /// Construct an explicit in-place read-modify-write interval `[addr, addr + byte_len)`.
    #[inline]
    pub const fn read_write(addr: u64, byte_len: u64, label: &'static str) -> Self {
        Self {
            addr,
            byte_len,
            mode: AccessMode::ReadWrite,
            label,
        }
    }

    /// Returns `true` if this access covers a non-null, non-empty address range.
    #[inline]
    pub const fn is_active(&self) -> bool {
        self.addr != 0 && self.byte_len > 0
    }

    /// Exclusive end address (saturating on overflow).
    #[inline]
    pub const fn end(&self) -> u64 {
        self.addr.saturating_add(self.byte_len)
    }

    /// Returns the half-open intersection `[lo, hi)` if `self` and `other` share at least one byte.
    #[inline]
    pub const fn overlap(&self, other: &Self) -> Option<(u64, u64)> {
        if !self.is_active() || !other.is_active() {
            return None;
        }
        let lo = if self.addr >= other.addr {
            self.addr
        } else {
            other.addr
        };
        let s_end = self.end();
        let o_end = other.end();
        let hi = if s_end <= o_end { s_end } else { o_end };
        if lo < hi {
            Some((lo, hi))
        } else {
            None
        }
    }
}

/// GPU memory dependency hazard class detected within an unsynchronized barrier epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HazardKind {
    /// Read-After-Write: an earlier launch wrote `[lo..hi)` and a later launch reads it.
    Raw,
    /// Write-After-Write: two launches (or two outputs in one launch) write overlapping `[lo..hi)`.
    Waw,
    /// Write-After-Read: an earlier launch read `[lo..hi)` and a later launch overwrites it.
    War,
}

impl fmt::Display for HazardKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Raw => "RAW",
            Self::Waw => "WAW",
            Self::War => "WAR",
        })
    }
}

#[derive(Debug, Clone)]
struct EpochOp {
    kernel_name: String,
    accesses: Vec<MemoryAccess>,
    /// Sorted list of prior `EpochOp` indices in this epoch that transitively happen-before this op.
    deps: Vec<usize>,
}

/// Tracks unsynchronized VRAM accesses per barrier epoch and detects RAW/WAW/WAR hazards.
#[derive(Debug, Default)]
pub(crate) struct HazardTracker {
    barrier_epoch: u64,
    epoch_ops: Vec<EpochOp>,
    event_signaled: HashMap<u64, usize>,
}

impl HazardTracker {
    #[inline]
    pub(crate) const fn barrier_epoch(&self) -> u64 {
        self.barrier_epoch
    }

    /// Advance the barrier epoch, clearing all prior unsynchronized launches and pending events.
    pub(crate) fn append_barrier(&mut self) {
        self.barrier_epoch = self.barrier_epoch.saturating_add(1);
        self.epoch_ops.clear();
        self.event_signaled.clear();
    }

    /// Clear recorded epoch ops (e.g. on `RecordingComputeSink::clear_launches`).
    pub(crate) fn reset_epoch(&mut self) {
        self.epoch_ops.clear();
        self.event_signaled.clear();
    }

    /// Validate intra-launch WAW and cross-launch RAW/WAW/WAR against all concurrent ops in the
    /// current barrier epoch, recording the launch atomically only when hazard-free.
    pub(crate) fn check_and_record(
        &mut self,
        kernel_name: &str,
        accesses: &[MemoryAccess],
        signal_token: Option<u64>,
        wait_tokens: &[u64],
    ) -> L0Result<()> {
        let active: Vec<MemoryAccess> = accesses
            .iter()
            .copied()
            .filter(MemoryAccess::is_active)
            .collect();

        // 1. Intra-launch WAW: two overlapping write intervals in the same launch.
        for (i, a) in active.iter().enumerate() {
            if !a.mode.is_write() {
                continue;
            }
            for b in &active[i + 1..] {
                if !b.mode.is_write() {
                    continue;
                }
                if let Some((lo, hi)) = a.overlap(b) {
                    return Err(L0Error::InvalidArgument(format!(
                        "GPU {} hazard (intra-launch) in barrier epoch {}: `{kernel_name}` ({} [0x{:x}..0x{:x})) vs `{kernel_name}` ({} [0x{:x}..0x{:x})) overlap [0x{lo:x}..0x{hi:x})",
                        HazardKind::Waw,
                        self.barrier_epoch,
                        a.label,
                        a.addr,
                        a.end(),
                        b.label,
                        b.addr,
                        b.end(),
                    )));
                }
            }
        }

        // 2. Transitive event happens-before predecessors within this barrier epoch.
        let mut deps = Vec::new();
        for &tok in wait_tokens {
            if let Some(&producer_id) = self.event_signaled.get(&tok) {
                deps.push(producer_id);
                deps.extend_from_slice(&self.epoch_ops[producer_id].deps);
            }
        }
        deps.sort_unstable();
        deps.dedup();

        // 3. Cross-launch RAW / WAW / WAR against every unsynchronized prior launch in this epoch.
        for (prev_id, prev) in self.epoch_ops.iter().enumerate() {
            if deps.binary_search(&prev_id).is_ok() {
                continue;
            }
            for p_acc in &prev.accesses {
                for c_acc in &active {
                    let Some(kind) = classify_cross_hazard(p_acc.mode, c_acc.mode) else {
                        continue;
                    };
                    if let Some((lo, hi)) = p_acc.overlap(c_acc) {
                        return Err(L0Error::InvalidArgument(format!(
                            "GPU {kind} hazard in barrier epoch {}: `{}` ({} [0x{:x}..0x{:x})) vs `{kernel_name}` ({} [0x{:x}..0x{:x})) overlap [0x{lo:x}..0x{hi:x})",
                            self.barrier_epoch,
                            prev.kernel_name,
                            p_acc.label,
                            p_acc.addr,
                            p_acc.end(),
                            c_acc.label,
                            c_acc.addr,
                            c_acc.end(),
                        )));
                    }
                }
            }
        }

        let op_id = self.epoch_ops.len();
        self.epoch_ops.push(EpochOp {
            kernel_name: kernel_name.to_owned(),
            accesses: active,
            deps,
        });
        if let Some(tok) = signal_token {
            self.event_signaled.insert(tok, op_id);
        }
        Ok(())
    }
}

#[inline]
const fn classify_cross_hazard(prev: AccessMode, cur: AccessMode) -> Option<HazardKind> {
    if prev.is_write() && cur.is_read() {
        Some(HazardKind::Raw)
    } else if prev.is_write() && cur.is_write() {
        Some(HazardKind::Waw)
    } else if prev.is_read() && cur.is_write() {
        Some(HazardKind::War)
    } else {
        None
    }
}

/// Crate-internal read/write VRAM interval declarations for POD kernel parameter structs.
pub(crate) trait PodAccess {
    /// Push all non-null, non-empty read/write VRAM intervals touched by this POD parameter block.
    fn push_accesses(&self, out: &mut Vec<MemoryAccess>);
}

#[inline]
pub(crate) fn bytes_i32(n: i32, elem_bytes: u64) -> u64 {
    if n <= 0 {
        1
    } else {
        (n as u64).saturating_mul(elem_bytes).max(1)
    }
}

#[inline]
pub(crate) fn bytes_2d_i32(rows: i32, cols: i32, elem_bytes: u64) -> u64 {
    if rows <= 0 || cols <= 0 {
        1
    } else {
        (rows as u64)
            .saturating_mul(cols as u64)
            .saturating_mul(elem_bytes)
            .max(1)
    }
}

#[inline]
pub(crate) fn push_acc(
    out: &mut Vec<MemoryAccess>,
    addr: u64,
    byte_len: u64,
    mode: AccessMode,
    label: &'static str,
) {
    if addr != 0 && byte_len > 0 {
        out.push(MemoryAccess {
            addr,
            byte_len,
            mode,
            label,
        });
    }
}

#[inline]
pub(crate) fn push_res_and_out(
    out: &mut Vec<MemoryAccess>,
    res_addr: u64,
    out_addr: u64,
    byte_len: u64,
    res_label: &'static str,
    out_label: &'static str,
) {
    if res_addr != 0 && res_addr == out_addr {
        push_acc(out, out_addr, byte_len, AccessMode::ReadWrite, out_label);
    } else {
        push_acc(out, res_addr, byte_len, AccessMode::Read, res_label);
        push_acc(out, out_addr, byte_len, AccessMode::Write, out_label);
    }
}

macro_rules! push_pod_fields {
    ($self:ident, $out:ident, $mode:expr; $($field:ident => $len:expr),* $(,)?) => {
        $(push_acc($out, $self.$field, $len, $mode, stringify!($field));)*
    };
}

macro_rules! impl_pod_access {
    (
        $(
            $ty:ty => |$s:ident, $o:ident| { $($body:tt)* }
        )*
    ) => {
        $(
            impl PodAccess for $ty {
                fn push_accesses(&self, $o: &mut Vec<MemoryAccess>) {
                    let $s = self;
                    $($body)*
                }
            }
        )*
    };
}

impl_pod_access! {
    PlanarSplit3 => |p, o| {
        push_pod_fields!(p, o, AccessMode::Write;
            y0_addr => bytes_i32(p.n0, 2),
            y1_addr => bytes_i32(p.n1, 2),
            y2_addr => bytes_i32(p.n2, 2),
        );
    }
    GdnReplayLayerPtrs => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; conv_w => 1, a_log => 1, dt_bias => 1);
    }
    QsaStepBuffer => |_p, _o| {}
    ArgmaxTop1ProbResult => |_p, _o| {}
    FusedQknormRopeKvwriteParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            qkv => bytes_i32(p.qkv_dim, 2), q_norm => 512, k_norm => 512,
            rope_cos => 1, rope_sin => 1, page_table => 1, pos_start_dev => 4,
        );
        push_pod_fields!(p, o, AccessMode::Write;
            q_out => bytes_i32(p.q_dim, 2), k_pages => 1, k_scales => 1, v_pages => 1, v_scales => 1,
        );
    }
    Eagle3DualRmsnormConcatParams => |p, o| {
        let h2 = bytes_i32(p.hidden, 2);
        let h4 = bytes_i32(p.hidden, 4);
        push_pod_fields!(p, o, AccessMode::Read; h_state => h2, embed => h2, hidden_ln_w => h4, input_ln_w => h4);
        push_pod_fields!(p, o, AccessMode::Write; qkv_in_2h => h4, residual_out => h2);
    }
    RealPleGateConvAddParams => |p, o| {
        let hc2 = bytes_i32(p.hidden, 8);
        let hc4 = bytes_i32(p.hidden, 16);
        push_pod_fields!(p, o, AccessMode::Read;
            ple_key => hc2, ple_val => hc2, norm_key_w => hc4, norm_query_w => hc4, norm_conv_w => hc4, conv_w => hc4.saturating_mul(4),
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; x_hc_inout => hc2, conv_hist => hc4.saturating_mul(10));
    }
    SwaAttnDecodeParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            q_in => 1, r_in => 1, gate_in => 1, k_cache => 1, v_cache => 1, k_scales => 1, v_scales => 1,
            q_clip_scale => 1, rel_logits_proj => 1, rel_clip_scale => 1, sinks => 1, pos_dev => 4,
        );
        push_pod_fields!(p, o, AccessMode::Write; out => 256);
    }
    SwaAttnVerifyParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            q_in => 1, r_in => 1, gate_in => 1, k_cache => 1, v_cache => 1, k_scales => 1, v_scales => 1,
            q_clip_scale => 1, rel_logits_proj => 1, rel_clip_scale => 1, sinks => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write; out => p.out_tok_stride.saturating_mul(2).max(1));
    }
    QknormPropeKvwriteWithIdxParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            qkv => bytes_2d_i32(p.m, p.qkv_dim, 2), q_norm => 1024, k_norm => 1024,
            rope_cos => 1, rope_sin => 1, page_table => 1, pos_start_dev => 4,
            idx_qk_f16 => bytes_2d_i32(p.m, 5 * 128, 2), idx_q_norm => 512, idx_k_norm => 512,
        );
        push_pod_fields!(p, o, AccessMode::Write;
            q_out => bytes_2d_i32(p.m, p.q_dim, 2), k_pages => 1, k_scales => 1, v_pages => 1, v_scales => 1,
            q_idx_out => bytes_2d_i32(p.m, 4 * 128, 2), k_idx_cache => 1,
        );
    }
    GqaUsmSparseDecode256Params => |p, o| {
        let q_bytes = bytes_2d_i32(p.m, p.q_dim, 2);
        push_pod_fields!(p, o, AccessMode::Read;
            q_rot => q_bytes, attn_gate => q_bytes,
            k_pages_v => 1, k_scales_v => 1, v_pages_v => 1, v_scales_v => 1, page_table_v => 1,
            k_pages_h => 1, k_scales_h => 1, v_pages_h => 1, v_scales_h => 1, page_table_h => 1,
            row_slots => bytes_2d_i32(p.m, p.row_slot_stride, 4), row_counts => bytes_i32(p.m, 4),
        );
        push_pod_fields!(p, o, AccessMode::Write; out => q_bytes);
    }
    MoeRouter512Stage2Params => |p, o| {
        let m = p.m.max(1);
        push_pod_fields!(p, o, AccessMode::Read;
            x => bytes_2d_i32(m, p.hidden, 2), logits_scratch => bytes_2d_i32(m, p.num_experts, 4),
            shared_gate_w => bytes_i32(p.hidden, 2), mlp_hc_post => 16, slot_table_layer => bytes_i32(p.num_experts, 2),
        );
        push_pod_fields!(p, o, AccessMode::Write;
            out_ids => bytes_2d_i32(m, p.top_k, 4), out_wts => bytes_2d_i32(m, p.top_k, 4),
            out_k_eff => bytes_i32(m, 4), out_shared_hc_post => bytes_i32(m, 16),
            out_hot_slots => bytes_i32(p.top_k, 4), out_hot_wts => bytes_i32(p.top_k, 4),
            out_batch_meta => DEVICE_HOT_BATCH_META_BYTES as u64,
        );
    }
    MoeW4a16DownMbHcInjectParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            x_mid => 1, experts_qw => 1, experts_sc => 1, group_slots => 1, group_tok_cnt => 1,
            tok_hot_cnt => 1, group_pair_ids => 1, group_tok_wts => 1, mlp_post => 1,
            shared_out => 1, sh_post => 1, shared_mid => 1, shared_dn_qw => 1, shared_dn_sc => 1,
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; x_hc => bytes_i32(p.hidden, 8));
    }
    Dhc4NormDownSiluParams => |p, o| {
        let hc2 = bytes_i32(p.hidden, 8);
        push_pod_fields!(p, o, AccessMode::Read;
            hc_norm_w => bytes_i32(p.hidden, 16), inject_w_f16 => 1, down_w => 1, down_s => 1,
            prev_block_out => bytes_i32(p.hidden, 2), prev_h_post => 16,
        );
        push_res_and_out(o, p.x_hc, p.x_hc_injected_out, hc2, "x_hc", "x_hc_injected_out");
        push_pod_fields!(p, o, AccessMode::Write;
            out_normed => hc2, out_mid_pad => bytes_i32(p.up_k_pad, 2), out_post => 16,
        );
    }
    GdnRecurrentBatchedParams => |p, o| {
        let rec_bytes = bytes_i32(p.num_v_heads, 128 * 128 * 4);
        let v_bytes = (p.m.max(1) as u64).saturating_mul(p.v_dim.max(1)).saturating_mul(2);
        let qkv_bytes = (p.m.max(1) as u64).saturating_mul(p.qkv_stride.max(1)).saturating_mul(2);
        push_pod_fields!(p, o, AccessMode::Read;
            qkv_conv => qkv_bytes, z => v_bytes,
            a => bytes_2d_i32(p.m, p.num_v_heads, 2), b => bytes_2d_i32(p.m, p.num_v_heads, 2),
            a_log => bytes_i32(p.num_v_heads, 4), dt_bias => bytes_i32(p.num_v_heads, 4), norm_w => 512,
        );
        push_res_and_out(o, p.rec_src, p.rec_dst, rec_bytes, "rec_src", "rec_dst");
        push_pod_fields!(p, o, AccessMode::Write; out => v_bytes);
    }
    InklingAttnPrepStoreQ8Params => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            k_proj => 1, v_proj => 1, in_k => 1, in_v => 1, k_sconv_w => 1, v_sconv_w => 1,
            k_sconv_proj => 1, v_sconv_proj => 1, q_clip_scale => 1, rel_clip_scale => 1, pos_dev => 4,
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; qrgs => 1, k_ring => 1, v_ring => 1);
        push_pod_fields!(p, o, AccessMode::Write; k_cache => 1, k_scales => 1, v_cache => 1, v_scales => 1);
    }
    MoeGroupedGateUpParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            x => 1, experts_qw => 1, experts_sc => 1, experts_global_scales => 1, experts_bias => 1,
            group_slots => 1, group_tok_cnt => 1, group_tok_ids => 1, group_pair_ids => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write; out_mid => 1);
    }
    MoeGroupedDownStage1Params => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            x_mid => 1, experts_qw => 1, experts_sc => 1, experts_global_scales => 1, experts_bias => 1,
            group_slots => 1, group_tok_cnt => 1, group_pair_ids => 1, group_tok_wts => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write; pair_out_half => 1);
    }
    Dflash2FusedQkvBidirAttnParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            qkv => bytes_2d_i32(p.block_size, p.qkv_dim, 2), q_norm => 512, k_norm => 512,
            rope_lo => 1, rope_hi => 1, k_ctx => 1, v_ctx => 1, pos_ctx_dev => 4,
        );
        push_pod_fields!(p, o, AccessMode::Write; attn_out => bytes_2d_i32(p.block_size, p.q_dim, 2));
    }
    MoeW4a16DownAccumHcInjectParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            x_mid => bytes_2d_i32(p.num_active, p.inter, 2), experts_qw => 1, experts_sc => 1,
            active_expert_ids => bytes_i32(p.num_active, 4), active_expert_weights => bytes_i32(p.num_active, 4),
            mlp_post => 16, shared_out => bytes_i32(p.hidden, 2), sh_post => 16,
            shared_mid => 1, shared_dn_qw => 1, shared_dn_sc => 1,
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; x_hc => bytes_i32(p.hidden, 8));
    }
    MoeDownReduceHcInjectParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            pair_out_half => 1, tok_hot_cnt => bytes_i32(p.m, 4), tok_hot_pair_ids => bytes_2d_i32(p.m, p.top_k, 4),
            mlp_post => 1, shared_out => bytes_2d_i32(p.m, p.hidden, 2), sh_post => 1,
            shared_mid => 1, shared_dn_qw => 1, shared_dn_sc => 1,
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; x_hc => bytes_2d_i32(p.m, 4 * p.hidden, 2));
    }
    MoeDownSconvResParams => |p, o| {
        let h2 = bytes_i32(p.hidden, 2);
        push_pod_fields!(p, o, AccessMode::Read;
            x_mid => bytes_2d_i32(p.num_active, p.inter, 2), experts_qw => 1, experts_sc => 1,
            experts_global_scales => 1, active_expert_ids => bytes_i32(p.num_active, 4),
            active_expert_weights => bytes_i32(p.num_active, 4), w_static => 1, pos_dev => 4,
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; ring => 1);
        push_res_and_out(o, p.res_in, p.out, h2, "res_in", "out");
    }
    InklingDepthNormParams => |p, o| {
        let h2 = bytes_i32(p.hidden, 2);
        push_pod_fields!(p, o, AccessMode::Read; x => h2, blocks => 1, queries => 1, norm0 => 1, norm1 => 1, norm2 => 1);
        push_pod_fields!(p, o, AccessMode::Write; out0 => h2, out1 => h2, out2 => h2, partial_out => h2);
    }
    InklingControllerV2Params => |p, o| {
        let h2 = bytes_i32(p.hidden, 2);
        push_pod_fields!(p, o, AccessMode::Read;
            x0 => h2, x1 => h2, x2 => h2, prior_last => 1, cp_q0 => 1, cp_q1 => 1, cp_q2 => 1,
            w_down => 1, w_up_forget => 1, w_up_gain => 1, norm0 => 1, norm1 => 1, norm2 => 1,
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; saved => 1, msg_scratch => 1, cat_scratch => 1, d_scratch => 1);
        push_pod_fields!(p, o, AccessMode::Write; out0 => h2, out1 => h2, out2 => h2);
    }
    InklingQrgsKvW4a16Params => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            in_q => 1, in_k => 1, in_v => 1, qrgs_w => 1, qrgs_s => 1, wk_w => 1, wk_s => 1, wv_w => 1, wv_s => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write;
            qrgs_out => bytes_i32(p.qrgs_tiles, 32), k_out => bytes_i32(p.kv_tiles, 32), v_out => bytes_i32(p.kv_tiles, 32),
        );
    }
    MoeM1GateUpParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            x => 1, experts_qw => 1, experts_sc => 1, experts_global_scales => 1, experts_bias => 1, active_expert_ids => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write; out_mid => bytes_i32(p.total_tiles, 32));
    }
    MoeM1DownAccumParams => |p, o| {
        let h2 = bytes_i32(p.hidden, 2);
        push_pod_fields!(p, o, AccessMode::Read;
            x_mid => bytes_2d_i32(p.num_active, p.inter, 2), experts_qw => 1, experts_sc => 1,
            experts_global_scales => 1, experts_bias => 1,
            active_expert_ids => bytes_i32(p.num_active, 4), active_expert_weights => bytes_i32(p.num_active, 4),
        );
        push_res_and_out(o, p.residual_add, p.y, h2, "residual_add", "y");
    }
    MlaRopeKvWriteParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; kv_a => 1, kv_a_norm_w => 1, rope_cos => 1, rope_sin => 1);
        push_pod_fields!(p, o, AccessMode::ReadWrite; q_b => bytes_2d_i32(p.n_heads, p.d_qk, 2));
        push_pod_fields!(p, o, AccessMode::Write; c_kv_i8 => 1, c_kv_sc => 1, k_pe_f16 => 1);
    }
    MlaAbsorbedDecodeParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; q_abs => 1, q_b => 1, c_kv_i8 => 1, c_kv_sc => 1, k_pe_f16 => 1);
        push_pod_fields!(p, o, AccessMode::Write; o_latent => bytes_i32(p.n_heads, 512 * 2), part_o => 1, part_m => 1, part_l => 1);
    }
    MlaFlashPrefillParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; q_abs => 1, q_b => 1, kv_b => 1, c_kv_i8 => 1, c_kv_sc => 1, k_pe_f16 => 1);
        push_pod_fields!(p, o, AccessMode::ReadWrite; state_o => 1, state_m => 1, state_l => 1);
        push_pod_fields!(p, o, AccessMode::Write; out => 1);
    }
    MoeBuildPrefillHotMetaParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            d_routed_ids => bytes_2d_i32(p.m, p.top_k, 4), d_routed_wts => bytes_2d_i32(p.m, p.top_k, 4),
            d_k_eff => bytes_i32(p.m, 4), d_slot_table_layer => bytes_i32(p.num_experts, 2),
        );
        push_pod_fields!(p, o, AccessMode::Write;
            group_slots => 1, group_tok_cnt => 1, group_tok_ids => 1, group_pair_ids => 1,
            group_tok_wts => 1, tok_hot_cnt => bytes_i32(p.m, 4), tok_hot_pair_ids => bytes_2d_i32(p.m, p.top_k, 4),
        );
    }
    InklingMoeRouterTopkParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; x => bytes_i32(p.hidden, 2), router_weight => 1, router_bias => 1);
        push_pod_fields!(p, o, AccessMode::ReadWrite; logits_scratch => bytes_i32(p.num_experts, 4), k_eff_accum => 4);
        push_pod_fields!(p, o, AccessMode::Write;
            out_expert_ids => bytes_i32(p.top_k, 4), out_expert_weights => bytes_i32(p.top_k, 4),
        );
    }
    GdnRestoreReplay36lParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            d_layer_weights => 1, conv_snap => 1, rec_snap => 1, replay_qkv => 1, replay_a => 1, replay_b => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write; conv_base => 1, rec_base => 1);
    }
    GdnAbConv1dSiluParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            x => bytes_i32(p.hidden, 2), wa => 1, wb => 1, qkv_in => bytes_i32(p.channels, 2),
            conv_w => 1, conv_bias => 1, ring_pos_dev => 4,
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; conv_state => bytes_i32(p.channels, 8));
        push_pod_fields!(p, o, AccessMode::Write;
            out_a => bytes_i32(p.num_v_heads, 2), out_b => bytes_i32(p.num_v_heads, 2), qkv_out => bytes_i32(p.channels, 2),
        );
    }
    Mamba2Conv1dParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            zxbc_in => bytes_2d_i32(p.m, p.in_stride, 2), conv_w => bytes_i32(p.conv_dim, 16),
            conv_bias => bytes_i32(p.conv_dim, 4), ring_pos_dev => 4,
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; conv_state => bytes_i32(p.conv_dim, 8));
        push_pod_fields!(p, o, AccessMode::Write; xbc_out => bytes_2d_i32(p.m, p.conv_dim, 2));
    }
    Mamba2SsdScanParams => |p, o| {
        let d_inner = p.n_heads.saturating_mul(p.head_dim);
        let conv_dim = d_inner.saturating_add(2 * p.n_groups.saturating_mul(p.ssm_state_size));
        let state_b = (d_inner.max(0) as u64)
            .saturating_mul(p.ssm_state_size.max(0) as u64)
            .saturating_mul(4);
        push_pod_fields!(p, o, AccessMode::Read;
            zxbc_in => bytes_2d_i32(p.m, p.in_stride, 2),
            xbc_conv => bytes_2d_i32(p.m, conv_dim, 2),
            a_neg => bytes_i32(p.n_heads, 4),
            d_skip => bytes_i32(p.n_heads, 4),
            dt_bias => bytes_i32(p.n_heads, 4),
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; ssm_state => state_b);
        push_pod_fields!(p, o, AccessMode::Write; y_out => bytes_2d_i32(p.m, d_inner, 4));
    }
    Mamba2GatedGroupRmsNormParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            y_in => bytes_2d_i32(p.m, p.d_inner, 4),
            z_in => bytes_2d_i32(p.m, p.z_stride, 2),
            norm_w => bytes_i32(p.d_inner, 4),
        );
        push_pod_fields!(p, o, AccessMode::Write; out => bytes_2d_i32(p.m, p.d_inner, 2));
    }
    GqaFlashDecodeParams => |p, o| {
        let qb = bytes_2d_i32(p.m, p.q_dim, 2);
        push_pod_fields!(p, o, AccessMode::Read;
            q_rot => qb, k_pages => 1, k_scales => 1, v_pages => 1, v_scales => 1, page_table => 1, pos_start_dev => 4,
        );
        push_pod_fields!(p, o, AccessMode::Write; attn_out => qb);
    }
    GqaSparseDecode256Params => |p, o| {
        let qb = bytes_2d_i32(p.m, p.q_dim, 2);
        push_pod_fields!(p, o, AccessMode::Read;
            q_rot => qb, attn_gate => qb, k_pages => 1, k_scales => 1, v_pages => 1, v_scales => 1,
            page_table => 1, row_slots => bytes_2d_i32(p.m, p.row_slot_stride, 4), row_counts => bytes_i32(p.m, 4),
        );
        push_pod_fields!(p, o, AccessMode::Write; out => qb);
    }
    QsaIndexerScoreTopkParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; q_idx => 1, k_idx => 1, k_idx_causal => 1, head_weights => 1, pos_start_dev => 4);
        push_pod_fields!(p, o, AccessMode::ReadWrite; scores_scratch => 1, step_buf => QsaStepBuffer::BYTE_SIZE as u64);
        push_pod_fields!(p, o, AccessMode::Write; out_indices => 1, out_count => 4);
    }
    QkvBiasRopeKvwrite64Params => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            qkv => bytes_i32(p.qkv_dim, 2), qkv_bias => bytes_i32(p.qkv_dim, 2),
            rope_cos => 1, rope_sin => 1, page_table => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write;
            q_out => bytes_i32(p.q_dim, 2), k_pages => 1, k_scales => 1, v_pages => 1, v_scales => 1,
        );
    }
    Gqa64SinkParams => |p, o| {
        let qb = bytes_2d_i32(p.m, p.q_dim, 2);
        push_pod_fields!(p, o, AccessMode::Read;
            q_rot => qb, k_pages => 1, k_scales => 1, v_pages => 1, v_scales => 1, page_table => 1, sinks => bytes_i32(p.n_heads, 2),
        );
        push_pod_fields!(p, o, AccessMode::Write; out => qb);
    }
    Dflash2RmsnormF32ToF16Params => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; x_f32 => bytes_i32(p.hidden, 4), weight => bytes_i32(p.hidden, 4));
        push_pod_fields!(p, o, AccessMode::Write; out_f16 => bytes_i32(p.hidden, 2));
    }
    Dflash2FusedRmsnormConvPrepParams => |p, o| {
        let h2 = bytes_i32(p.hidden, 2);
        push_pod_fields!(p, o, AccessMode::Read;
            residual_f32 => bytes_i32(p.hidden, 4), norm_w => bytes_i32(p.hidden, 4),
            conv_base => 1, conv_proj_w => 1, conv_proj_s => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write; out_delta_kernels => 1, out_conv_f16 => h2);
        if p.out_norm_f16 != p.out_conv_f16 {
            push_acc(o, p.out_norm_f16, h2, AccessMode::Write, "out_norm_f16");
        }
    }
    Gqa256Params => |p, o| {
        let qb = bytes_2d_i32(p.m, p.q_dim, 2);
        push_pod_fields!(p, o, AccessMode::Read;
            q_rot => qb, attn_gate => qb, k_pages => 1, k_scales => 1, v_pages => 1, v_scales => 1,
            page_table => 1, pos_start_dev => 4,
        );
        push_pod_fields!(p, o, AccessMode::Write; out => qb);
    }
    GqaXmxPrefill128Params => |p, o| {
        let qb = bytes_2d_i32(p.m, p.q_dim, 2);
        push_pod_fields!(p, o, AccessMode::Read;
            q_rot => qb, k_pages => 1, k_scales => 1, v_pages => 1, v_scales => 1, page_table => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write; attn_out => qb);
    }
    QsaIndexerPrepQkParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            qk_f16 => bytes_2d_i32(p.m, p.row_stride, 2), q_norm => 512, k_norm => 512, pos_start_dev => 4,
        );
        push_pod_fields!(p, o, AccessMode::Write; q_idx_out => bytes_2d_i32(p.m, 4 * 128, 2), k_idx_cache => 1, k_idx_causal_out => 1);
    }
    Dflash2KvAppendParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            kv_in => bytes_2d_i32(p.m, 2 * p.kv_dim, 2), k_norm => 512, rope_lo => 1, rope_hi => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write; k_ctx => 1, v_ctx => 1);
    }
    Dflash2FusedConvFinishRmsnormParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            x_in => bytes_2d_i32(p.block_size, p.hidden, 2), base_kernel_finish => 1, delta_kernels => 1, norm_w => bytes_i32(p.hidden, 4),
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; residual_f32 => bytes_2d_i32(p.block_size, p.hidden, 4));
        push_pod_fields!(p, o, AccessMode::Write; out_norm_f16 => bytes_2d_i32(p.norm_rows.max(1), p.hidden, 2));
    }
    MlaRouterNoAuxTcParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            x => bytes_2d_i32(p.m, p.hidden, 2), gate_w => 1, logits => bytes_2d_i32(p.m, p.num_experts, 4), e_bias => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write;
            out_ids => bytes_2d_i32(p.m, p.top_k, 4), out_wts => bytes_2d_i32(p.m, p.top_k, 4), out_keff => bytes_i32(p.m, 4),
        );
    }
    MoeRouterStage1SharedGuParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            x => bytes_i32(p.hidden, 2), router_w => 1, router_bias => 1, shared_gu_qw => 1, shared_gu_sc => 1,
        );
        push_pod_fields!(p, o, AccessMode::Write;
            logits_scratch => bytes_i32(p.num_experts, 4), shared_mid => bytes_i32(p.sh_inter, 2),
        );
    }
    NemoChonkRouterParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; x => bytes_2d_i32(p.m, p.hidden, 2), router_w => 1, router_bias => 1);
        push_pod_fields!(p, o, AccessMode::Write;
            out_ids => bytes_2d_i32(p.m, p.top_k, 4), out_wts => bytes_2d_i32(p.m, p.top_k, 4),
        );
    }
    NemoChonkGdpStepParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            qkv_in => bytes_2d_i32(p.m, p.qkv_stride, 2), dbg_in => bytes_2d_i32(p.m, p.dbg_stride, 2),
            a_log => bytes_i32(p.n_heads, 4), dt_bias => bytes_i32(p.n_heads, 4), o_norm_w => 256,
        );
        push_pod_fields!(p, o, AccessMode::ReadWrite; state => bytes_i32(p.n_heads, 64 * 128 * 4));
        push_pod_fields!(p, o, AccessMode::Write; out => bytes_2d_i32(p.m, p.n_heads * 64, 2), state_snaps => 1);
    }
    DsaMqa256FwdParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            q_in => bytes_2d_i32(p.q_len, p.q_stride, 2), k_cache => 1, v_cache => 1, topk_ids => bytes_2d_i32(p.q_len, p.topk, 4),
        );
        push_pod_fields!(p, o, AccessMode::Write;
            out => bytes_2d_i32(p.q_len, p.n_heads * 256, 2), partial_o => 1, partial_ml => 1,
        );
    }
    Nvfp4DpasPrefillParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; x => bytes_2d_i32(p.m, p.k, 2), qweight => 1, scales => 1);
        push_res_and_out(o, p.residual_add, p.y, bytes_2d_i32(p.m, p.n, 2), "residual_add", "y");
    }
    FusedGateUpSiluPrefillSlmParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; x => bytes_2d_i32(p.m, p.hidden, 2), qw_interleaved => 1, sc_interleaved => 1);
        push_pod_fields!(p, o, AccessMode::Write; out_mid => bytes_2d_i32(p.m, p.inter, 2));
    }
    Q8GateUpSiluParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; x => bytes_2d_i32(p.m, p.in_features, 2), gate_qw => 1, gate_sc => 1, up_qw => 1, up_sc => 1);
        push_pod_fields!(p, o, AccessMode::Write; out => bytes_2d_i32(p.m, p.inter_features, 2));
    }
    Q8G128LinearParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            x => bytes_2d_i32(p.m, p.in_features, 2), qweight => 1, scales => 1, bias => bytes_i32(p.out_features, 2),
        );
        push_res_and_out(o, p.residual_add, p.out, bytes_2d_i32(p.m, p.out_features, 2), "residual_add", "out");
    }
    W4a16G32AsymLinearParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; x => bytes_2d_i32(p.m, p.k, 2), qweight => 1, scale_min => 1);
        push_res_and_out(o, p.residual_add, p.y, bytes_2d_i32(p.m, p.n, 2), "residual_add", "y");
    }
    W4a16DpasPrefillSlmParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; x => bytes_2d_i32(p.m, p.k, 2), qweight => 1, scales => 1);
        push_res_and_out(o, p.residual_add, p.y, bytes_2d_i32(p.m, p.n, 2), "residual_add", "y");
    }
    InklingOProjSconvResParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read; x => bytes_i32(p.q_dim, 2), o_w => 1, o_s => 1, w_static => 1, pos_dev => 4);
        push_pod_fields!(p, o, AccessMode::ReadWrite; ring => 1);
        push_res_and_out(o, p.res_in, p.out, bytes_i32(p.hidden, 2), "res_in", "out");
    }
    GpuArgmaxTop1ProbParams => |p, o| {
        let sc = bytes_2d_i32(p.m, 32, 4);
        push_pod_fields!(p, o, AccessMode::Read; logits => bytes_2d_i32(p.m, p.vocab, 4));
        push_pod_fields!(p, o, AccessMode::ReadWrite; scratch_vals => sc, scratch_idxs => sc, scratch_sums => sc);
        push_pod_fields!(p, o, AccessMode::Write; out_results => bytes_i32(p.m, ArgmaxTop1ProbResult::BYTE_SIZE as u64));
    }
    DenseQuantLinearParams => |p, o| {
        let out_elem = if (p.flags & 1) != 0 { 4 } else { 2 };
        push_pod_fields!(p, o, AccessMode::Read;
            x => bytes_2d_i32(p.m, p.k, 2), qweight => 1, scales => 1,
            up_qweight => 1, up_scales => 1, bias => bytes_i32(p.n, 2),
        );
        push_res_and_out(o, p.residual_add, p.y, bytes_2d_i32(p.m, p.n, out_elem), "residual_add", "y");
    }
    LowBitLinearParams => |p, o| {
        let out_elem = if (p.flags & 1) != 0 { 4 } else { 2 };
        push_pod_fields!(p, o, AccessMode::Read;
            x => bytes_2d_i32(p.m, p.k, 2), qweight => 1, scales => 1,
            up_qweight => 1, up_scales => 1, lut => 1, bias => bytes_i32(p.n, 2),
        );
        push_res_and_out(o, p.residual_add, p.y, bytes_2d_i32(p.m, p.n, out_elem), "residual_add", "y");
    }
    MoeLowBitM1Params => |p, o| {
        let is_down = p.active_expert_weights != 0;
        let x_b = if is_down { bytes_2d_i32(p.num_active, p.k_dim, 2) } else { bytes_i32(p.k_dim, 2) };
        let y_b = if is_down { bytes_i32(p.n_dim, 2) } else { bytes_2d_i32(p.num_active, p.n_dim, 2) };
        push_pod_fields!(p, o, AccessMode::Read;
            x => x_b, experts_qw => 1, experts_sc => 1, lut => 1,
            active_expert_ids => bytes_i32(p.num_active, 4),
            active_expert_weights => bytes_i32(p.num_active, 4),
        );
        push_res_and_out(o, p.residual_add, p.y, y_b, "residual_add", "y");
    }
    MoeLowBitGroupedParams => |p, o| {
        push_pod_fields!(p, o, AccessMode::Read;
            x => 1, experts_qw => 1, experts_sc => 1, lut => 1,
            group_slots => bytes_i32(p.num_groups, 4),
            group_tok_cnt => bytes_i32(p.num_groups, 4),
            group_in_ids => bytes_2d_i32(p.num_groups, p.group_stride, 4),
            group_pair_ids => bytes_2d_i32(p.num_groups, p.group_stride, 4),
            group_tok_wts => bytes_2d_i32(p.num_groups, p.group_stride, 4),
        );
        push_pod_fields!(p, o, AccessMode::Write; y => 1);
    }
}
