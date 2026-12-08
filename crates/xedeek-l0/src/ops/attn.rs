//! Head-dim=256 GQA/QSA and dense FlashAttention launchers.

use crate::error::{L0Error, L0Result};
use crate::event::Event;
use crate::hot_kernels::HotKernel;
use crate::module::{GroupCount, GroupSize, LaunchArgs};
use crate::unit::KernelUnit;

use crate::catalog::{ComputeSink, KernelCatalog};

/// Attention/GDN output gate activation re-exported from [`xedeek_core::AttnGateType`].
pub use xedeek_core::AttnGateType;

/// Zero-cost borrowed facade for GQA/QSA and dense FlashAttention kernels.
#[derive(Clone, Copy)]
pub struct AttnKernels<'a>(&'a KernelCatalog);

impl<'a> AttnKernels<'a> {
    /// Borrow the attention kernel facade over `catalog`.
    #[inline]
    pub const fn new(catalog: &'a KernelCatalog) -> Self {
        Self(catalog)
    }
    // -----------------------------------------------------------------------
    // 5. Head-dim=256 GQA + Partial-RoPE Attention (`esimd_gqa_rope.cpp.o`)
    // -----------------------------------------------------------------------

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
        if m <= 0 || n_heads <= 0 || n_kv_heads <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "qknorm_prope_kvwrite invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            )));
        }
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

        const HEAD_DIM: i32 = 256;
        const LOCAL: i32 = 8;
        let total_heads = n_heads + 2 * n_kv_heads;
        let q_dim = n_heads * HEAD_DIM;
        let kv_dim = n_kv_heads * HEAD_DIM;
        let qkv_dim = q_dim + 2 * kv_dim;
        let head_wgs = (total_heads + LOCAL - 1) / LOCAL;

        // SYCL nd_range<2>((m, head_wgs * 8), (1, 8)) -> L0 (X=head_wgs*8, Y=m)
        let mut args = LaunchArgs::new()
            .scalar_i32(total_heads)
            .device_addr(pos_start_dev.unwrap_or(0))
            .scalar_i32(pos_start_imm)
            .device_addr(qkv)
            .scalar_i32(qkv_dim)
            .scalar_i32(n_heads);
        if has_qk_norm {
            args = args.scalar_f32(eps).device_addr(q_norm.unwrap_or(0));
        }
        args = args
            .device_addr(rope_cos)
            .device_addr(rope_sin)
            .device_addr(q_out)
            .scalar_i32(q_dim)
            .scalar_i32(n_kv_heads);
        if has_qk_norm {
            args = args.device_addr(k_norm.unwrap_or(0));
        }
        args = args
            .device_addr(k_pages)
            .device_addr(k_scales)
            .device_addr(page_table)
            .scalar_i32(kv_dim)
            .device_addr(v_pages)
            .device_addr(v_scales);

        sink.launch_kernel(
            kernel,
            GroupSize::new(LOCAL as u32, 1, 1),
            GroupCount::new(head_wgs as u32, m as u32, 1),
            &args,
            signal,
            wait,
        )
    }

    /// Launch heterogeneous-WG fused `qknorm_prope_kvwrite` + `qsa_indexer_prep_qk` (`4Q x 128`).
    ///
    /// Dispatches `m * ceil(total_heads / 8) + 1` workgroups of 8 ESIMD threads each:
    /// WGs `0..m*head_wgs` run Q/K RMSNorm + 25% Partial-RoPE + INT8 Paged KV write, and
    /// WG `m*head_wgs` runs QSA indexer Q/K RMSNorm + compressed FP32 `k_idx_cache` update.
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
        if m <= 0 || n_heads <= 0 || n_kv_heads <= 0 || idx_compress <= 0 {
            return Err(L0Error::InvalidArgument(format!(
                "qknorm_prope_kvwrite_with_idx invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, idx_compress={idx_compress}"
            )));
        }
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

        const HEAD_DIM: i32 = 256;
        const LOCAL: i32 = 8;
        let total_heads = n_heads + 2 * n_kv_heads;
        let q_dim = n_heads * HEAD_DIM;
        let kv_dim = n_kv_heads * HEAD_DIM;
        let qkv_dim = q_dim + 2 * kv_dim;
        let head_wgs = (total_heads + LOCAL - 1) / LOCAL;
        let qkv_wgs = m * head_wgs;
        let inv_compress = 1.0f32 / (idx_compress as f32);

        let mut args = LaunchArgs::new()
            .device_addr(pos_start_dev.unwrap_or(0))
            .scalar_i32(pos_start_imm)
            .scalar_i32(qkv_wgs)
            .device_addr(q_idx_out.unwrap_or(0))
            .device_addr(idx_qk_f16)
            .scalar_i32(m)
            .device_addr(idx_q_norm.unwrap_or(0))
            .scalar_f32(eps)
            .device_addr(k_idx_cache.unwrap_or(0))
            .scalar_i32(idx_compress)
            .device_addr(idx_k_norm.unwrap_or(0))
            .scalar_f32(inv_compress)
            .scalar_i32(head_wgs)
            .scalar_i32(total_heads)
            .device_addr(qkv)
            .scalar_i32(qkv_dim)
            .scalar_i32(n_heads);
        if has_qk_norm {
            args = args.device_addr(q_norm.unwrap_or(0));
        }
        args = args
            .device_addr(rope_cos)
            .device_addr(rope_sin)
            .device_addr(q_out)
            .scalar_i32(q_dim)
            .scalar_i32(n_kv_heads);
        if has_qk_norm {
            args = args.device_addr(k_norm.unwrap_or(0));
        }
        args = args
            .device_addr(k_pages)
            .device_addr(k_scales)
            .device_addr(page_table)
            .scalar_i32(kv_dim)
            .device_addr(v_pages)
            .device_addr(v_scales);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(LOCAL as u32),
            GroupCount::d1((qkv_wgs + 1) as u32),
            &args,
            signal,
            wait,
        )
    }

    /// Launch head_dim=256 GQA FlashDecoding (`SPLIT_KV=16` SLM merge + optional output gate).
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
        if m <= 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "gqa_decode_256 invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            )));
        }
        let has_gate = attn_gate.is_some() && gate_type != AttnGateType::None;
        let eff_gate = if has_gate {
            gate_type as u32
        } else {
            AttnGateType::None as u32
        };
        let gate_flag = usize::from(has_gate);
        let gate_idx = eff_gate as usize;
        let hot = (gate_idx < 3).then_some(HotKernel::Gqa256Decode { gate_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::GqaRope, || {
            format!(
                "launch_qwen38_gqa_decode_256_implILNS_12AttnGateTypeE{eff_gate}ELb{gate_flag}EE"
            )
        })?;

        const SPLIT_KV: u32 = 32;
        let gqa_ratio = n_heads / n_kv_heads;
        let q_dim = n_heads * 256;
        let num_wgs = (m * n_heads) as u32;

        let mut args = LaunchArgs::new()
            .scalar_i32(n_heads)
            .scalar_i32(gqa_ratio)
            .device_addr(pos_start_dev.unwrap_or(0))
            .scalar_i32(pos_start_imm)
            .device_addr(q_rot)
            .scalar_i32(q_dim)
            .device_addr(page_table)
            .scalar_i32(n_kv_heads)
            .device_addr(k_scales)
            .device_addr(v_scales)
            .device_addr(k_pages)
            .device_addr(v_pages);
        if has_gate {
            args = args.device_addr(attn_gate.unwrap_or(0));
        }
        args = args.device_addr(attn_out);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(SPLIT_KV),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

    /// Required FP32 scratch buffer size (in bytes) for [`Self::gqa_decode_256_split`].
    #[inline]
    pub const fn gqa_decode_256_split_scratch_bytes(m: usize, n_heads: usize) -> usize {
        m * n_heads * 16 * (256 + 2) * std::mem::size_of::<f32>()
    }

    /// Launch 2-Stage GQA-Grouped Split-KV `head_dim=256` FlashDecoding (`P=16` WGs/KV-head x `8` sub-splits).
    ///
    /// Stage 1 groups all `gqa_ratio` Q-heads sharing 1 KV-head inside one WG (L1-shared KV,
    /// `gqa_ratio * 8` threads/WG -> 2048 HW threads on ACM-G10, 2-pass 128-dim SLM merge).
    /// Stage 2 merges the 16 L2-resident splits across `m * n_heads * 4` WGs with branchless
    /// 4-deep pipelined loads and fused output gating.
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
        if m <= 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "gqa_decode_256_split invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            )));
        }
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

        const SPLIT_KV: u32 = 16;
        let (sub_splits, hot_s1, name_s1) = if gqa_ratio <= 8 {
            (
                8u32,
                HotKernel::Gqa256DecodeSplitS1,
                "launch_qwen38_gqa_decode_256_split_s1_implILi16ELi8EE",
            )
        } else {
            (
                4u32,
                HotKernel::Gqa256DecodeSplitS1Sub4,
                "launch_qwen38_gqa_decode_256_split_s1_implILi16ELi4EE",
            )
        };
        let q_dim = n_heads * 256;

        let k_s1 = self
            .0
            .hot_or_find_esimd(Some(hot_s1), KernelUnit::GqaRope, || name_s1.to_owned())?;
        let args_s1 = LaunchArgs::new()
            .scalar_i32(gqa_ratio)
            .scalar_i32(n_kv_heads)
            .device_addr(pos_start_dev.unwrap_or(0))
            .scalar_i32(pos_start_imm)
            .device_addr(q_rot)
            .scalar_i32(q_dim)
            .device_addr(page_table)
            .device_addr(k_scales)
            .device_addr(v_scales)
            .device_addr(k_pages)
            .device_addr(v_pages)
            .scalar_i32(m)
            .scalar_i32(n_heads)
            .device_addr(split_scratch);
        let num_wgs_s1 = (m * n_kv_heads) as u32 * SPLIT_KV;
        sink.launch_kernel(
            k_s1,
            GroupSize::d1(gqa_ratio as u32 * sub_splits),
            GroupCount::d1(num_wgs_s1),
            &args_s1,
            s1_signal,
            wait,
        )?;

        self.launch_gqa_decode_256_split_s2(
            sink,
            split_scratch,
            attn_gate,
            attn_out,
            m,
            n_heads,
            gate_type,
            signal,
        )
    }

    fn launch_gqa_decode_256_split_s2<S: ComputeSink + ?Sized>(
        self,
        sink: &mut S,
        split_scratch: u64,
        attn_gate: Option<u64>,
        attn_out: u64,
        m: i32,
        n_heads: i32,
        gate_type: AttnGateType,
        signal: Option<&Event>,
    ) -> L0Result<()> {
        let q_dim = n_heads * 256;
        let has_gate = attn_gate.is_some() && gate_type != AttnGateType::None;
        let eff_gate = if has_gate {
            gate_type as u32
        } else {
            AttnGateType::None as u32
        };
        let gate_flag = usize::from(has_gate);
        let gate_idx = eff_gate as usize;
        let hot_s2 = (gate_idx < 3).then_some(HotKernel::Gqa256DecodeSplitS2 { gate_idx });
        let k_s2 = self.0.hot_or_find_esimd(hot_s2, KernelUnit::GqaRope, || {
            format!("launch_qwen38_gqa_decode_256_split_s2_implILNS_12AttnGateTypeE{eff_gate}ELb{gate_flag}ELi16EE")
        })?;
        let mut args_s2 = LaunchArgs::new()
            .scalar_i32(n_heads)
            .scalar_i32(m)
            .device_addr(split_scratch)
            .scalar_i32(q_dim);
        if has_gate {
            args_s2 = args_s2.device_addr(attn_gate.unwrap_or(0));
        }
        args_s2 = args_s2.device_addr(attn_out);
        let num_wgs_s2 = (m * n_heads * 4) as u32;
        sink.launch_kernel(
            k_s2,
            GroupSize::d1(8),
            GroupCount::d1(num_wgs_s2),
            &args_s2,
            signal,
            &[],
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
        if m <= 0
            || n_heads <= 0
            || n_kv_heads <= 0
            || (n_heads % n_kv_heads) != 0
            || row_slot_stride <= 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "gqa_sparse_decode_256_split invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, row_slot_stride={row_slot_stride}"
            )));
        }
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

        const SPLIT_KV: u32 = 16;
        let (sub_splits, hot_s1, name_s1) = if gqa_ratio <= 8 {
            (
                8u32,
                HotKernel::Gqa256SparseDecodeSplitS1,
                "launch_qwen38_gqa_sparse_decode_256_split_s1_implILi16ELi8EE",
            )
        } else {
            (
                4u32,
                HotKernel::Gqa256SparseDecodeSplitS1Sub4,
                "launch_qwen38_gqa_sparse_decode_256_split_s1_implILi16ELi4EE",
            )
        };
        let q_dim = n_heads * 256;
        let k_s1 = self
            .0
            .hot_or_find_esimd(Some(hot_s1), KernelUnit::GqaRope, || name_s1.to_owned())?;
        let args_s1 = LaunchArgs::new()
            .scalar_i32(gqa_ratio)
            .scalar_i32(n_kv_heads)
            .device_addr(row_counts)
            .device_addr(q_rot)
            .scalar_i32(q_dim)
            .device_addr(row_slots)
            .scalar_i32(row_slot_stride)
            .device_addr(page_table)
            .device_addr(k_scales)
            .device_addr(v_scales)
            .device_addr(k_pages)
            .device_addr(v_pages)
            .scalar_i32(m)
            .scalar_i32(n_heads)
            .device_addr(split_scratch);
        let num_wgs_s1 = (m * n_kv_heads) as u32 * SPLIT_KV;
        sink.launch_kernel(
            k_s1,
            GroupSize::d1(gqa_ratio as u32 * sub_splits),
            GroupCount::d1(num_wgs_s1),
            &args_s1,
            None,
            wait,
        )?;

        self.launch_gqa_decode_256_split_s2(
            sink,
            split_scratch,
            attn_gate,
            attn_out,
            m,
            n_heads,
            gate_type,
            signal,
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
        if m <= 0
            || n_heads <= 0
            || n_kv_heads <= 0
            || (n_heads % n_kv_heads) != 0
            || row_slot_stride <= 0
            || vram_cap_tokens < 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "gqa_usm_sparse_decode_256_split invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, row_slot_stride={row_slot_stride}, vram_cap_tokens={vram_cap_tokens}"
            )));
        }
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

        const SPLIT_KV: u32 = 16;
        let (sub_splits, hot_s1, name_s1) = if gqa_ratio <= 8 {
            (
                8u32,
                HotKernel::Gqa256UsmSparseDecodeSplitS1,
                "launch_qwen38_gqa_usm_sparse_decode_256_split_s1_implILi16ELi8EE",
            )
        } else {
            (
                4u32,
                HotKernel::Gqa256UsmSparseDecodeSplitS1Sub4,
                "launch_qwen38_gqa_usm_sparse_decode_256_split_s1_implILi16ELi4EE",
            )
        };
        let q_dim = n_heads * 256;
        let k_s1 = self
            .0
            .hot_or_find_esimd(Some(hot_s1), KernelUnit::GqaRope, || name_s1.to_owned())?;
        let args_s1 = LaunchArgs::new()
            .scalar_i32(gqa_ratio)
            .scalar_i32(n_kv_heads)
            .device_addr(row_counts)
            .device_addr(q_rot)
            .scalar_i32(q_dim)
            .device_addr(row_slots)
            .scalar_i32(row_slot_stride)
            .scalar_i32(vram_cap_tokens)
            .device_addr(page_table_v)
            .device_addr(page_table_h)
            .device_addr(k_pages_v)
            .device_addr(k_pages_h)
            .device_addr(k_scales_v)
            .device_addr(k_scales_h)
            .device_addr(v_pages_v)
            .device_addr(v_pages_h)
            .device_addr(v_scales_v)
            .device_addr(v_scales_h)
            .scalar_i32(m)
            .scalar_i32(n_heads)
            .device_addr(split_scratch);
        let num_wgs_s1 = (m * n_kv_heads) as u32 * SPLIT_KV;
        sink.launch_kernel(
            k_s1,
            GroupSize::d1(gqa_ratio as u32 * sub_splits),
            GroupCount::d1(num_wgs_s1),
            &args_s1,
            None,
            wait,
        )?;

        self.launch_gqa_decode_256_split_s2(
            sink,
            split_scratch,
            attn_gate,
            attn_out,
            m,
            n_heads,
            gate_type,
            signal,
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
        if m <= 0
            || n_heads <= 0
            || n_kv_heads <= 0
            || (n_heads % n_kv_heads) != 0
            || row_slot_stride <= 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "gqa_sparse_decode_256 invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, row_slot_stride={row_slot_stride}"
            )));
        }
        let has_gate = attn_gate.is_some() && gate_type != AttnGateType::None;
        let eff_gate = if has_gate {
            gate_type as u32
        } else {
            AttnGateType::None as u32
        };
        let gate_flag = usize::from(has_gate);
        let gate_idx = eff_gate as usize;
        let hot = (gate_idx < 3).then_some(HotKernel::Gqa256SparseDecode { gate_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::GqaRope, || {
            format!("launch_qwen38_gqa_sparse_decode_256_implILNS_12AttnGateTypeE{eff_gate}ELb{gate_flag}EE")
        })?;

        const SPLIT_KV: u32 = 16;
        let gqa_ratio = n_heads / n_kv_heads;
        let q_dim = n_heads * 256;
        let num_wgs = (m * n_heads) as u32;

        let mut args = LaunchArgs::new()
            .scalar_i32(n_heads)
            .scalar_i32(gqa_ratio)
            .device_addr(row_counts)
            .device_addr(q_rot)
            .scalar_i32(q_dim)
            .device_addr(row_slots)
            .scalar_i32(row_slot_stride)
            .scalar_i32(n_kv_heads)
            .device_addr(page_table)
            .device_addr(k_scales)
            .device_addr(v_scales)
            .device_addr(k_pages)
            .device_addr(v_pages);
        if has_gate {
            args = args.device_addr(attn_gate.unwrap_or(0));
        }
        args = args.device_addr(attn_out);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(SPLIT_KV),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

    /// Launch gather-free dual-source (VRAM + Host USM) indirect Sparse head_dim=256 GQA FlashDecoding.
    ///
    /// Tokens with `pos < vram_cap_tokens` read directly from GDDR6 VRAM (`*_v`, `page_table_v`);
    /// tokens with `pos >= vram_cap_tokens` read directly from GPU-mapped Host USM (`*_h`, `page_table_h`).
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
        if m <= 0
            || n_heads <= 0
            || n_kv_heads <= 0
            || (n_heads % n_kv_heads) != 0
            || row_slot_stride <= 0
            || vram_cap_tokens < 0
        {
            return Err(L0Error::InvalidArgument(format!(
                "gqa_usm_sparse_decode_256 invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}, row_slot_stride={row_slot_stride}, vram_cap_tokens={vram_cap_tokens}"
            )));
        }
        let has_gate = attn_gate.is_some() && gate_type != AttnGateType::None;
        let eff_gate = if has_gate {
            gate_type as u32
        } else {
            AttnGateType::None as u32
        };
        let gate_flag = usize::from(has_gate);
        let gate_idx = eff_gate as usize;
        let hot = (gate_idx < 3).then_some(HotKernel::Gqa256UsmSparseDecode { gate_idx });
        let kernel = self.0.hot_or_find_esimd(hot, KernelUnit::GqaRope, || {
            format!("launch_qwen38_gqa_usm_sparse_decode_256_implILNS_12AttnGateTypeE{eff_gate}ELb{gate_flag}EE")
        })?;

        const SPLIT_KV: u32 = 16;
        let gqa_ratio = n_heads / n_kv_heads;
        let q_dim = n_heads * 256;
        let num_wgs = (m * n_heads) as u32;

        let mut args = LaunchArgs::new()
            .scalar_i32(n_heads)
            .scalar_i32(gqa_ratio)
            .device_addr(row_counts)
            .device_addr(q_rot)
            .scalar_i32(q_dim)
            .device_addr(row_slots)
            .scalar_i32(row_slot_stride)
            .scalar_i32(n_kv_heads)
            .scalar_i32(vram_cap_tokens)
            .device_addr(page_table_v)
            .device_addr(k_pages_v)
            .device_addr(k_scales_v)
            .device_addr(v_pages_v)
            .device_addr(v_scales_v)
            .device_addr(page_table_h)
            .device_addr(k_pages_h)
            .device_addr(k_scales_h)
            .device_addr(v_pages_h)
            .device_addr(v_scales_h);
        if has_gate {
            args = args.device_addr(attn_gate.unwrap_or(0));
        }
        args = args.device_addr(attn_out);

        sink.launch_kernel(
            kernel,
            GroupSize::d1(SPLIT_KV),
            GroupCount::d1(num_wgs),
            &args,
            signal,
            wait,
        )
    }

    // -----------------------------------------------------------------------
    // 7. Dense FlashAttention (`esimd_flash_attn.cpp.o`, head_dim=128)
    // -----------------------------------------------------------------------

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
        if m <= 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "gqa_flash_decoding invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            )));
        }
        let gqa_ratio = n_heads / n_kv_heads;
        let q_dim = n_heads * 128;
        let inv_sqrt_d = 1.0f32 / (128.0f32).sqrt();
        let q4_flag = usize::from(is_q4);
        let pos_dev = pos_start_dev.unwrap_or(0);

        let use_split1 = if pos_start_dev.is_none() {
            let raw_seq = pos_start_imm + m;
            let max_seq = if kv_cap > 0 && raw_seq > kv_cap {
                kv_cap
            } else {
                raw_seq
            };
            max_seq <= 16
        } else {
            false
        };

        if use_split1 {
            let kernel = self.0.hot_or_find_esimd(
                Some(HotKernel::GqaFlashDecodingSlm { sk_idx: 0, is_q4 }),
                KernelUnit::FlashAttn,
                || format!("launch_gqa_flash_decoding_slmILi1ELb{q4_flag}EE"),
            )?;
            let total_items = (m as u64) * (n_heads as u64);
            let num_wgs = u32::try_from(total_items.div_ceil(16))
                .map_err(|_| L0Error::InvalidArgument("gqa_flash_decoding grid overflow".into()))?;
            let args = LaunchArgs::new()
                .scalar_u64(total_items)
                .scalar_i32(m)
                .scalar_i32(gqa_ratio)
                .device_addr(pos_dev)
                .scalar_i32(pos_start_imm)
                .scalar_i32(kv_cap)
                .device_addr(q_rot)
                .scalar_i32(q_dim)
                .scalar_f32(inv_sqrt_d)
                .device_addr(k_pages)
                .device_addr(k_scales)
                .device_addr(v_pages)
                .device_addr(v_scales)
                .device_addr(page_table)
                .scalar_i32(n_kv_heads)
                .device_addr(attn_out);
            return sink.launch_kernel(
                kernel,
                GroupSize::d1(16),
                GroupCount::d1(num_wgs),
                &args,
                signal,
                wait,
            );
        }

        if m > 1 && m * n_kv_heads >= 32 && matches!(gqa_ratio, 2 | 4 | 5) {
            let gqa_idx = match gqa_ratio {
                2 => 0,
                4 => 1,
                _ => 2,
            };
            let kernel = self.0.hot_or_find_esimd(
                Some(HotKernel::GqaGroupFlashDecoding { gqa_idx, is_q4 }),
                KernelUnit::FlashAttn,
                || format!("launch_gqa_group_flash_decodingILi{gqa_ratio}ELi8ELb{q4_flag}EE"),
            )?;
            let args = LaunchArgs::new()
                .scalar_i32(m)
                .device_addr(pos_dev)
                .scalar_i32(pos_start_imm)
                .scalar_i32(kv_cap)
                .device_addr(q_rot)
                .scalar_i32(q_dim)
                .scalar_f32(inv_sqrt_d)
                .device_addr(k_pages)
                .device_addr(k_scales)
                .device_addr(v_pages)
                .device_addr(v_scales)
                .device_addr(page_table)
                .scalar_i32(n_kv_heads)
                .device_addr(attn_out);
            return sink.launch_kernel(
                kernel,
                GroupSize::d1((gqa_ratio * 8) as u32),
                GroupCount::d1((m * n_kv_heads) as u32),
                &args,
                signal,
                wait,
            );
        }

        let split_kv = if m == 1 { 16 } else { 8 };
        let sk_idx = if split_kv == 8 { 1 } else { 2 };
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::GqaFlashDecodingSlm { sk_idx, is_q4 }),
            KernelUnit::FlashAttn,
            || format!("launch_gqa_flash_decoding_slmILi{split_kv}ELb{q4_flag}EE"),
        )?;
        let args = LaunchArgs::new()
            .scalar_i32(n_heads)
            .scalar_i32(gqa_ratio)
            .device_addr(pos_dev)
            .scalar_i32(pos_start_imm)
            .scalar_i32(kv_cap)
            .device_addr(q_rot)
            .scalar_i32(q_dim)
            .scalar_f32(inv_sqrt_d)
            .device_addr(k_pages)
            .device_addr(k_scales)
            .device_addr(v_pages)
            .device_addr(v_scales)
            .device_addr(page_table)
            .scalar_i32(n_kv_heads)
            .device_addr(attn_out);
        sink.launch_kernel(
            kernel,
            GroupSize::d1(split_kv as u32),
            GroupCount::d1((m * n_heads) as u32),
            &args,
            signal,
            wait,
        )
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
        if m <= 0 || n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 {
            return Err(L0Error::InvalidArgument(format!(
                "gqa_xmx_prefill_128 invalid dims: m={m}, n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            )));
        }
        let kernel = self.0.hot_or_find_esimd(
            Some(HotKernel::GqaXmxPrefill128 { is_q4 }),
            KernelUnit::FlashAttn,
            || format!("xmx_prefill_forward_implILb{}EE", usize::from(is_q4)),
        )?;
        let q_wg_tiles = (m + 63) / 64;
        let gqa_ratio = n_heads / n_kv_heads;
        let q_dim = n_heads * 128;
        let inv_sqrt_d = 1.0f32 / (128.0f32).sqrt();
        let args = LaunchArgs::new()
            .scalar_i32(q_wg_tiles)
            .scalar_i32(gqa_ratio)
            .scalar_i32(m)
            .scalar_i32(pos_start)
            .device_addr(q_rot)
            .scalar_i32(q_dim)
            .device_addr(page_table)
            .scalar_i32(n_kv_heads)
            .device_addr(k_pages)
            .device_addr(k_scales)
            .scalar_f32(inv_sqrt_d)
            .device_addr(v_pages)
            .device_addr(v_scales)
            .device_addr(attn_out);
        sink.launch_kernel(
            kernel,
            GroupSize::d1(16),
            GroupCount::d1((n_heads * q_wg_tiles) as u32),
            &args,
            signal,
            wait,
        )
    }
}
