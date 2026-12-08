//! Head-dim=256 GQA/QSA and dense FlashAttention launchers.

use crate::catalog::{ComputeSink, KernelCatalog};
use crate::ensure_l0_arg;
use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::module::LaunchArgs;
use crate::unit::KernelUnit;

/// Attention/GDN output gate activation re-exported from [`xedeek_core::AttnGateType`].
pub use xedeek_core::AttnGateType;

#[inline]
fn resolve_gate(attn_gate: Option<u64>, gate_type: AttnGateType) -> (bool, u32, usize) {
    let has_gate = attn_gate.is_some() && gate_type != AttnGateType::None;
    let eff = if has_gate {
        gate_type
    } else {
        AttnGateType::None
    } as u32;
    (has_gate, eff, eff as usize)
}

/// Zero-cost borrowed facade for GQA/QSA and dense FlashAttention kernels.
#[derive(Clone, Copy)]
pub struct AttnKernels<'a>(&'a KernelCatalog);

impl<'a> AttnKernels<'a> {
    /// Borrow the attention kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }

    /// Launch head_dim=256 Q/K RMSNorm + 25% Partial RoPE + INT8 Paged KV write.
    pub fn qknorm_prope_kvwrite<S: ComputeSink + ?Sized>(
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
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && n_kv_heads > 0,
            "qknorm_prope_kvwrite invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
        );
        let has_qk_norm = q_norm.is_some() && k_norm.is_some();
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::PropeKvwrite { has_qk_norm }),
            KernelUnit::GqaRope,
            || {
                format!(
                    "launch_qwen38_qknorm_prope_kvwrite_implILb{}EE",
                    usize::from(has_qk_norm)
                )
            },
        )?;
        let (total_heads, q_dim, kv_dim) =
            (n_heads + 2 * n_kv_heads, n_heads * 256, n_kv_heads * 256);
        let head_wgs = (total_heads + 7) / 8;
        let args = launch_args![
            i32: total_heads, opt: pos_start_dev, i32: pos_start_imm, ptr: qkv,
            i32: q_dim + 2 * kv_dim, i32: n_heads,
            if has_qk_norm => { f32: eps, opt: q_norm },
            ptr: rope_cos, ptr: rope_sin, ptr: q_out, i32: q_dim, i32: n_kv_heads,
            if has_qk_norm => { opt: k_norm },
            ptr: k_pages, ptr: k_scales, ptr: page_table, i32: kv_dim, ptr: v_pages, ptr: v_scales,
        ];
        sink.launch_2d(
            kernel,
            (8, 1),
            (head_wgs as u32, m as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch heterogeneous-WG fused `qknorm_prope_kvwrite` + `qsa_indexer_prep_qk` (`4Q x 128`).
    pub fn qknorm_prope_kvwrite_with_idx<S: ComputeSink + ?Sized>(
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
        idx_qk_f16: u64,
        idx_q_norm: Option<u64>,
        idx_k_norm: Option<u64>,
        q_idx_out: Option<u64>,
        k_idx_cache: Option<u64>,
        idx_compress: i32,
        m: i32,
        pos_start_imm: i32,
        pos_start_dev: Option<u64>,
        n_heads: i32,
        n_kv_heads: i32,
        eps: f32,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && n_kv_heads > 0 && idx_compress > 0,
            "qknorm_prope_kvwrite_with_idx invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, idx_compress={idx_compress}"
        );
        let has_qk_norm = q_norm.is_some() && k_norm.is_some();
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::PropeKvwriteWithIdx { has_qk_norm }),
            KernelUnit::GqaRope,
            || {
                format!(
                    "launch_qwen38_qknorm_prope_kvwrite_with_idx_implILb{}EE",
                    usize::from(has_qk_norm)
                )
            },
        )?;
        let (total_heads, q_dim, kv_dim) =
            (n_heads + 2 * n_kv_heads, n_heads * 256, n_kv_heads * 256);
        let head_wgs = (total_heads + 7) / 8;
        let qkv_wgs = m * head_wgs;
        let args = launch_args![
            opt: pos_start_dev, i32: pos_start_imm, i32: qkv_wgs, opt: q_idx_out, ptr: idx_qk_f16,
            i32: m, opt: idx_q_norm, f32: eps, opt: k_idx_cache, i32: idx_compress, opt: idx_k_norm,
            f32: 1.0f32 / (idx_compress as f32), i32: head_wgs, i32: total_heads, ptr: qkv,
            i32: q_dim + 2 * kv_dim, i32: n_heads,
            if has_qk_norm => { opt: q_norm },
            ptr: rope_cos, ptr: rope_sin, ptr: q_out, i32: q_dim, i32: n_kv_heads,
            if has_qk_norm => { opt: k_norm },
            ptr: k_pages, ptr: k_scales, ptr: page_table, i32: kv_dim, ptr: v_pages, ptr: v_scales,
        ];
        sink.launch_1d(kernel, 8, (qkv_wgs + 1) as u32, &args, signal, wait)
    }

    /// Launch head_dim=256 GQA FlashDecoding (`SPLIT_KV=32` SLM merge + optional output gate).
    pub fn gqa_decode_256<S: ComputeSink + ?Sized>(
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
        pos_start_imm: i32,
        pos_start_dev: Option<u64>,
        n_heads: i32,
        n_kv_heads: i32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0,
            "gqa_decode_256 invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
        );
        let (has_gate, eff_gate, gate_idx) = resolve_gate(attn_gate, gate_type);
        let kernel = self.0.hot_or_find_esimd(
            (gate_idx < 3).then_some(HotKernel::Gqa256Decode { gate_idx }),
            KernelUnit::GqaRope,
            || {
                format!(
                    "launch_qwen38_gqa_decode_256_implILNS_12AttnGateTypeE{eff_gate}ELb{}EE",
                    usize::from(has_gate)
                )
            },
        )?;
        let args = launch_args![
            i32: n_heads, i32: n_heads / n_kv_heads, opt: pos_start_dev, i32: pos_start_imm,
            ptr: q_rot, i32: n_heads * 256, ptr: page_table, i32: n_kv_heads,
            ptr: k_scales, ptr: v_scales, ptr: k_pages, ptr: v_pages,
            if has_gate => { opt: attn_gate }, ptr: attn_out,
        ];
        sink.launch_1d(kernel, 32, (m * n_heads) as u32, &args, signal, wait)
    }

    /// Required FP32 scratch buffer size (in bytes) for [`Self::gqa_decode_256_split`].
    #[inline]
    pub const fn gqa_decode_256_split_scratch_bytes(m: usize, n_heads: usize) -> usize {
        m * n_heads * 16 * (256 + 2) * std::mem::size_of::<f32>()
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal shared 2-stage split launcher"
    )]
    fn launch_split_s1_s2<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        s1_sub8: (HotKernel, &'static str),
        s1_sub4: (HotKernel, &'static str),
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
        let (sub_splits, hot_s1, name_s1) = if gqa_ratio <= 8 {
            (8u32, s1_sub8.0, s1_sub8.1)
        } else {
            (4u32, s1_sub4.0, s1_sub4.1)
        };
        let k_s1 = self
            .0
            .hot_or_find_esimd(Some(hot_s1), KernelUnit::GqaRope, || name_s1.to_owned())?;
        sink.launch_1d(
            k_s1,
            gqa_ratio as u32 * sub_splits,
            (m * n_kv_heads) as u32 * 16,
            args_s1,
            s1_signal,
            wait,
        )?;
        let (has_gate, eff_gate, gate_idx) = resolve_gate(attn_gate, gate_type);
        let k_s2 = self.0.hot_or_find_esimd(
            (gate_idx < 3).then_some(HotKernel::Gqa256DecodeSplitS2 { gate_idx }),
            KernelUnit::GqaRope,
            || format!("launch_qwen38_gqa_decode_256_split_s2_implILNS_12AttnGateTypeE{eff_gate}ELb{}ELi16EE", usize::from(has_gate)),
        )?;
        let args_s2 = launch_args![
            i32: n_heads, i32: m, ptr: split_scratch, i32: n_heads * 256,
            if has_gate => { opt: attn_gate }, ptr: attn_out,
        ];
        sink.launch_1d(k_s2, 8, (m * n_heads * 4) as u32, &args_s2, signal, &[])
    }

    /// Launch 2-Stage GQA-Grouped Split-KV `head_dim=256` FlashDecoding (`P=16` WGs/KV-head x `8` sub-splits).
    pub fn gqa_decode_256_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_rot: u64,
        attn_gate: Option<u64>,
        k_pages: u64,
        k_scales: u64,
        v_pages: u64,
        v_scales: u64,
        page_table: u64,
        split_scratch: u64,
        attn_out: u64,
        m: i32,
        pos_start_imm: i32,
        pos_start_dev: Option<u64>,
        n_heads: i32,
        n_kv_heads: i32,
        gate_type: AttnGateType,
        s1_signal: Option<&Event>,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0,
            "gqa_decode_256_split invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
        );
        let gqa_ratio = n_heads / n_kv_heads;
        if gqa_ratio > 16 {
            return self.gqa_decode_256(
                sink,
                q_rot,
                attn_gate,
                k_pages,
                k_scales,
                v_pages,
                v_scales,
                page_table,
                attn_out,
                m,
                pos_start_imm,
                pos_start_dev,
                n_heads,
                n_kv_heads,
                gate_type,
                signal,
                wait,
            );
        }
        let args_s1 = launch_args![
            i32: gqa_ratio, i32: n_kv_heads, opt: pos_start_dev, i32: pos_start_imm,
            ptr: q_rot, i32: n_heads * 256, ptr: page_table, ptr: k_scales, ptr: v_scales,
            ptr: k_pages, ptr: v_pages, i32: m, i32: n_heads, ptr: split_scratch,
        ];
        self.launch_split_s1_s2(
            sink,
            m,
            n_heads,
            n_kv_heads,
            (
                HotKernel::Gqa256DecodeSplitS1,
                "launch_qwen38_gqa_decode_256_split_s1_implILi16ELi8EE",
            ),
            (
                HotKernel::Gqa256DecodeSplitS1Sub4,
                "launch_qwen38_gqa_decode_256_split_s1_implILi16ELi4EE",
            ),
            &args_s1,
            split_scratch,
            attn_gate,
            attn_out,
            gate_type,
            s1_signal,
            signal,
            wait,
        )
    }

    /// Launch 2-Stage GQA-Grouped Split-KV Sparse `head_dim=256` FlashDecoding.
    pub fn gqa_sparse_decode_256_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_rot: u64,
        attn_gate: Option<u64>,
        k_pages: u64,
        k_scales: u64,
        v_pages: u64,
        v_scales: u64,
        page_table: u64,
        row_slots: u64,
        row_counts: u64,
        row_slot_stride: i32,
        split_scratch: u64,
        attn_out: u64,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0 && row_slot_stride > 0,
            "gqa_sparse_decode_256_split invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, row_slot_stride={row_slot_stride}"
        );
        let gqa_ratio = n_heads / n_kv_heads;
        if gqa_ratio > 16 {
            return self.gqa_sparse_decode_256(
                sink,
                q_rot,
                attn_gate,
                k_pages,
                k_scales,
                v_pages,
                v_scales,
                page_table,
                row_slots,
                row_counts,
                row_slot_stride,
                attn_out,
                m,
                n_heads,
                n_kv_heads,
                gate_type,
                signal,
                wait,
            );
        }
        let args_s1 = launch_args![
            i32: gqa_ratio, i32: n_kv_heads, ptr: row_counts, ptr: q_rot, i32: n_heads * 256,
            ptr: row_slots, i32: row_slot_stride, ptr: page_table, ptr: k_scales, ptr: v_scales,
            ptr: k_pages, ptr: v_pages, i32: m, i32: n_heads, ptr: split_scratch,
        ];
        self.launch_split_s1_s2(
            sink,
            m,
            n_heads,
            n_kv_heads,
            (
                HotKernel::Gqa256SparseDecodeSplitS1,
                "launch_qwen38_gqa_sparse_decode_256_split_s1_implILi16ELi8EE",
            ),
            (
                HotKernel::Gqa256SparseDecodeSplitS1Sub4,
                "launch_qwen38_gqa_sparse_decode_256_split_s1_implILi16ELi4EE",
            ),
            &args_s1,
            split_scratch,
            attn_gate,
            attn_out,
            gate_type,
            None,
            signal,
            wait,
        )
    }

    /// Launch 2-Stage GQA-Grouped Split-KV Dual-Source (VRAM + Host USM) Sparse `head_dim=256` FlashDecoding.
    pub fn gqa_usm_sparse_decode_256_split<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_rot: u64,
        attn_gate: Option<u64>,
        k_pages_v: u64,
        k_scales_v: u64,
        v_pages_v: u64,
        v_scales_v: u64,
        page_table_v: u64,
        vram_cap_tokens: i32,
        k_pages_h: u64,
        k_scales_h: u64,
        v_pages_h: u64,
        v_scales_h: u64,
        page_table_h: u64,
        row_slots: u64,
        row_counts: u64,
        row_slot_stride: i32,
        split_scratch: u64,
        attn_out: u64,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0 && row_slot_stride > 0 && vram_cap_tokens >= 0,
            "gqa_usm_sparse_decode_256_split invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, row_slot_stride={row_slot_stride}, vram_cap_tokens={vram_cap_tokens}"
        );
        let gqa_ratio = n_heads / n_kv_heads;
        if gqa_ratio > 16 {
            return self.gqa_usm_sparse_decode_256(
                sink,
                q_rot,
                attn_gate,
                k_pages_v,
                k_scales_v,
                v_pages_v,
                v_scales_v,
                page_table_v,
                vram_cap_tokens,
                k_pages_h,
                k_scales_h,
                v_pages_h,
                v_scales_h,
                page_table_h,
                row_slots,
                row_counts,
                row_slot_stride,
                attn_out,
                m,
                n_heads,
                n_kv_heads,
                gate_type,
                signal,
                wait,
            );
        }
        let args_s1 = launch_args![
            i32: gqa_ratio, i32: n_kv_heads, ptr: row_counts, ptr: q_rot, i32: n_heads * 256,
            ptr: row_slots, i32: row_slot_stride, i32: vram_cap_tokens,
            ptr: page_table_v, ptr: page_table_h, ptr: k_pages_v, ptr: k_pages_h,
            ptr: k_scales_v, ptr: k_scales_h, ptr: v_pages_v, ptr: v_pages_h,
            ptr: v_scales_v, ptr: v_scales_h, i32: m, i32: n_heads, ptr: split_scratch,
        ];
        self.launch_split_s1_s2(
            sink,
            m,
            n_heads,
            n_kv_heads,
            (
                HotKernel::Gqa256UsmSparseDecodeSplitS1,
                "launch_qwen38_gqa_usm_sparse_decode_256_split_s1_implILi16ELi8EE",
            ),
            (
                HotKernel::Gqa256UsmSparseDecodeSplitS1Sub4,
                "launch_qwen38_gqa_usm_sparse_decode_256_split_s1_implILi16ELi4EE",
            ),
            &args_s1,
            split_scratch,
            attn_gate,
            attn_out,
            gate_type,
            None,
            signal,
            wait,
        )
    }

    /// Launch gather-free indirect Sparse head_dim=256 GQA FlashDecoding (`SPLIT_KV=16` SLM merge + optional output gate).
    pub fn gqa_sparse_decode_256<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_rot: u64,
        attn_gate: Option<u64>,
        k_pages: u64,
        k_scales: u64,
        v_pages: u64,
        v_scales: u64,
        page_table: u64,
        row_slots: u64,
        row_counts: u64,
        row_slot_stride: i32,
        attn_out: u64,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0 && row_slot_stride > 0,
            "gqa_sparse_decode_256 invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, row_slot_stride={row_slot_stride}"
        );
        let (has_gate, eff_gate, gate_idx) = resolve_gate(attn_gate, gate_type);
        let kernel = self.0.hot_or_find_esimd(
            (gate_idx < 3).then_some(HotKernel::Gqa256SparseDecode { gate_idx }),
            KernelUnit::GqaRope,
            || {
                format!(
                    "launch_qwen38_gqa_sparse_decode_256_implILNS_12AttnGateTypeE{eff_gate}ELb{}EE",
                    usize::from(has_gate)
                )
            },
        )?;
        let args = launch_args![
            i32: n_heads, i32: n_heads / n_kv_heads, ptr: row_counts, ptr: q_rot, i32: n_heads * 256,
            ptr: row_slots, i32: row_slot_stride, i32: n_kv_heads, ptr: page_table,
            ptr: k_scales, ptr: v_scales, ptr: k_pages, ptr: v_pages,
            if has_gate => { opt: attn_gate }, ptr: attn_out,
        ];
        sink.launch_1d(kernel, 16, (m * n_heads) as u32, &args, signal, wait)
    }

    /// Launch gather-free dual-source (VRAM + Host USM) indirect Sparse head_dim=256 GQA FlashDecoding.
    pub fn gqa_usm_sparse_decode_256<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_rot: u64,
        attn_gate: Option<u64>,
        k_pages_v: u64,
        k_scales_v: u64,
        v_pages_v: u64,
        v_scales_v: u64,
        page_table_v: u64,
        vram_cap_tokens: i32,
        k_pages_h: u64,
        k_scales_h: u64,
        v_pages_h: u64,
        v_scales_h: u64,
        page_table_h: u64,
        row_slots: u64,
        row_counts: u64,
        row_slot_stride: i32,
        attn_out: u64,
        m: i32,
        n_heads: i32,
        n_kv_heads: i32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0 && row_slot_stride > 0 && vram_cap_tokens >= 0,
            "gqa_usm_sparse_decode_256 invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, row_slot_stride={row_slot_stride}, vram_cap_tokens={vram_cap_tokens}"
        );
        let (has_gate, eff_gate, gate_idx) = resolve_gate(attn_gate, gate_type);
        let kernel = self.0.hot_or_find_esimd(
            (gate_idx < 3).then_some(HotKernel::Gqa256UsmSparseDecode { gate_idx }),
            KernelUnit::GqaRope,
            || format!("launch_qwen38_gqa_usm_sparse_decode_256_implILNS_12AttnGateTypeE{eff_gate}ELb{}EE", usize::from(has_gate)),
        )?;
        let args = launch_args![
            i32: n_heads, i32: n_heads / n_kv_heads, ptr: row_counts, ptr: q_rot, i32: n_heads * 256,
            ptr: row_slots, i32: row_slot_stride, i32: n_kv_heads, i32: vram_cap_tokens,
            ptr: page_table_v, ptr: k_pages_v, ptr: k_scales_v, ptr: v_pages_v, ptr: v_scales_v,
            ptr: page_table_h, ptr: k_pages_h, ptr: k_scales_h, ptr: v_pages_h, ptr: v_scales_h,
            if has_gate => { opt: attn_gate }, ptr: attn_out,
        ];
        sink.launch_1d(kernel, 16, (m * n_heads) as u32, &args, signal, wait)
    }

    /// Launch `head_dim=128` GQA FlashDecoding over `Q8_0` (`is_q4=false`) or `Q4_0` (`is_q4=true`) paged KV.
    pub fn gqa_flash_decoding<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_rot: u64,
        k_pages: u64,
        k_scales: u64,
        v_pages: u64,
        v_scales: u64,
        page_table: u64,
        attn_out: u64,
        m: i32,
        pos_start_imm: i32,
        pos_start_dev: Option<u64>,
        n_heads: i32,
        n_kv_heads: i32,
        kv_cap: i32,
        is_q4: bool,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0,
            "gqa_flash_decoding invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
        );
        let (gqa_ratio, q_dim, inv_sqrt_d, q4_flag) = (
            n_heads / n_kv_heads,
            n_heads * 128,
            1.0f32 / (128.0f32).sqrt(),
            usize::from(is_q4),
        );
        let use_split1 = pos_start_dev.is_none() && {
            let raw = pos_start_imm + m;
            (if kv_cap > 0 { raw.min(kv_cap) } else { raw }) <= 16
        };
        let use_group =
            !use_split1 && m > 1 && m * n_kv_heads >= 32 && matches!(gqa_ratio, 2 | 4 | 5);
        let split_kv = if m == 1 { 16 } else { 8 };
        let total_items = (m as u64) * (n_heads as u64);

        let (kernel, local, groups) = if use_split1 {
            let k = self.0.hot_or_find_esimd(
                Some(HotKernel::GqaFlashDecodingSlm { sk_idx: 0, is_q4 }),
                KernelUnit::FlashAttn,
                || format!("launch_gqa_flash_decoding_slmILi1ELb{q4_flag}EE"),
            )?;
            let wgs = u32::try_from(total_items.div_ceil(16))
                .map_err(|_| L0Error::InvalidArgument("gqa_flash_decoding grid overflow".into()))?;
            (k, 16u32, wgs)
        } else if use_group {
            let gqa_idx = match gqa_ratio {
                2 => 0,
                4 => 1,
                _ => 2,
            };
            let k = self.0.hot_or_find_esimd(
                Some(HotKernel::GqaGroupFlashDecoding { gqa_idx, is_q4 }),
                KernelUnit::FlashAttn,
                || format!("launch_gqa_group_flash_decodingILi{gqa_ratio}ELi8ELb{q4_flag}EE"),
            )?;
            (k, (gqa_ratio * 8) as u32, (m * n_kv_heads) as u32)
        } else {
            let sk_idx = if split_kv == 8 { 1 } else { 2 };
            let k = self.0.hot_or_find_esimd(
                Some(HotKernel::GqaFlashDecodingSlm { sk_idx, is_q4 }),
                KernelUnit::FlashAttn,
                || format!("launch_gqa_flash_decoding_slmILi{split_kv}ELb{q4_flag}EE"),
            )?;
            (k, split_kv as u32, (m * n_heads) as u32)
        };
        let args = launch_args![
            if use_split1 => { u64: total_items, i32: m, i32: gqa_ratio },
            if use_group => { i32: m },
            if !use_split1 && !use_group => { i32: n_heads, i32: gqa_ratio },
            opt: pos_start_dev, i32: pos_start_imm, i32: kv_cap, ptr: q_rot, i32: q_dim,
            f32: inv_sqrt_d, ptr: k_pages, ptr: k_scales, ptr: v_pages, ptr: v_scales,
            ptr: page_table, i32: n_kv_heads, ptr: attn_out,
        ];
        sink.launch_1d(kernel, local, groups, &args, signal, wait)
    }

    /// Launch 64-query SLM-tiled XMX `dpas<8,4>` causal GQA prefill (`head_dim=128`, `Q8_0` or `Q4_0`).
    pub fn gqa_xmx_prefill_128<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        q_rot: u64,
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
        is_q4: bool,
        signal: Option<&Event>,
        wait: &[&Event],
    ) -> L0Result<()> {
        ensure_l0_arg!(
            m > 0 && n_heads > 0 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0,
            "gqa_xmx_prefill_128 invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
        );
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::GqaXmxPrefill128 { is_q4 }),
            KernelUnit::FlashAttn,
            || format!("xmx_prefill_forward_implILb{}EE", usize::from(is_q4)),
        )?;
        let q_wg_tiles = (m + 63) / 64;
        let args = launch_args![
            i32: q_wg_tiles, i32: n_heads / n_kv_heads, i32: m, i32: pos_start,
            ptr: q_rot, i32: n_heads * 128, ptr: page_table, i32: n_kv_heads,
            ptr: k_pages, ptr: k_scales, f32: 1.0f32 / (128.0f32).sqrt(),
            ptr: v_pages, ptr: v_scales, ptr: attn_out,
        ];
        sink.launch_1d(
            kernel,
            16,
            (n_heads * q_wg_tiles) as u32,
            &args,
            signal,
            wait,
        )
    }
}
