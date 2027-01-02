//! Named GPU scratch workspace layout (`CompiledWsSlices`), per-family spec builders,
//! and WideResidual (`NemoChonk`) dimension helpers for [`super::CompiledEngine`].

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{
    build_rope_cos_sin_f32, AttnGateType, MemoryClass, ModelConfig, NemoChonkFfnKind,
    NemoChonkMixerKind,
};
use xedeek_gpu::{
    AttnKernels, DeviceArena, ImmediateList, L0Context, PinnedHostBuffer,
    INKLING_ATTNRES_MAX_BLOCKS, INKLING_CROSS_PASS_RANK,
};

use crate::arena_upload::{define_arena_workspace, ArenaLayout};
use crate::causal_target::{
    align64, upload_bytes_arena, with_upload_ring, DevSlice, ExpertByteLens, ExpertQuant,
    MAX_VERIFY_M,
};
use crate::kv::nvme_cache::checked_segment_total;
use crate::kv::paged::kv_page_plane_byte_strides;
use crate::kv::tiered::host_sparse::host_sparse_kv_vram_cap_for_layers;
use crate::kv::KV_PAGE_TOKENS;
use crate::model_loader::flash_budget::{BaseWsSlices, WorkspaceAllocConfig};
use crate::moe::{
    moe_meta_bytes, resident_prefill_max_groups, MoeDeviceScratch, PackedMoeIo, SplitMoeScratch,
    DEV_HOT_META_SIZE_BYTES, PREFILL_CHUNK_M,
};
use crate::EngineError;

use super::{
    args, pod, WsSlot, MLA_MAX_SPLITS, MLA_ROPE_DIM, NEMOCHONK_MAX_TOPK, NEMOCHONK_PREFILL_CHUNK_M,
    WIDE_VERIFY_MAX_K,
};

pub(crate) const NEMOCHONK_PFX_HEADER_BYTES: usize = 48;

/// Host Top-K staging scratch shared by batched `M = B` decode and `M = 2..=8` verify.
pub(crate) struct BatchDecodeScratch {
    pub(crate) h_topk_vals: PinnedHostBuffer,
    pub(crate) h_topk_ids: PinnedHostBuffer,
}

impl BatchDecodeScratch {
    pub(crate) fn alloc(ctx: &L0Context, topk_bytes: usize) -> Result<Self, EngineError> {
        Ok(Self {
            h_topk_vals: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
            h_topk_ids: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
        })
    }
}
/// Fixed per-query KV tile width for `d_idx_scores` at max prefill chunk (`128 * 8192 * 4 = 4 MiB`).
///
/// Keeps `d_idx_scores` strictly `O(1)` across all `max_ctx` (`16K`..`1M+`), while `m == 1` decode
/// reuses the full `1,048,576`-float buffer as a single GPU tile up to `1M` tokens.
pub(crate) const DSA_SCORE_TILE_TOKENS: usize = 8_192;
/// Identity NoPE `(cos=1, sin=0)` table positions for `qknorm_prope_kvwrite` (`64 + 128 < 256`).
pub(crate) const DSA_IDENTITY_ROPE_POSITIONS: usize = 256;
/// Half-rotary width of `head_dim=256` 25% partial RoPE (`64 / 2 = 32` floats per position).
pub(crate) const DSA_IDENTITY_ROPE_HALF_ROT: usize = 32;

define_arena_workspace! {
    /// Named GPU scratch slices for [`super::CompiledEngine`] (unused family slices reserve `0 B`).
    #[derive(Default)]
    pub(crate) struct CompiledWsSlices {
        spec: CompiledWsSpec,
        plan: CompiledWsPlan,
        fields: {
            d_residual, d_norm, d_norm_pad, d_norm_pad_m1,
            d_qkv, d_qkv_planar, d_attn_gate, d_attn_gate_pad, d_attn_out_pad, d_q_rot, d_attn_out, d_mlp_out,
            d_gdn_qkv, d_gdn_qkv_conv, d_gdn_z, d_gdn_a, d_gdn_b, d_gdn_out,
            d_mamba_zxbc, d_mamba_xbc_conv, d_mamba_y_f32, d_mamba_out,
            d_router_ids, d_router_wts, d_router_keff, d_hot_slots, d_hot_wts, d_hot_cnt,
            d_moe_mid, d_pair_out, d_y_cpu, d_moe_meta,
            d_mla_q_a, d_mla_q_a_norm, d_mla_q_b, d_mla_kv_a, d_mla_q_abs, d_mla_o_latent,
            d_mla_mlp_up, d_mla_part_o, d_mla_part_m, d_mla_part_l,
            d_tokens, d_h_pool, d_kv_proj, d_ctrl, d_router_logits, d_logits, d_logits_f16, d_misc,
            d_streams, d_wide_in, d_shortcut_in, d_shared_out, d_latent_in, d_latent_out,
            d_idx_q_norm, d_idx_q, d_idx_k_raw, d_idx_w, d_idx_scores, d_idx_topk,
            d_mtp_x, d_mtp_res, d_mtp_h_a, d_mtp_h_b, d_gdp_snap_conv, d_gdp_snap_rec,
            d_xhc, d_x_in, d_hc_post, d_rope_cos, d_rope_sin, d_gqa_split_scratch,
            d_qsa_q_idx, d_qsa_k_idx_causal, d_qsa_scores, d_qsa_indices, d_qsa_count,
            d_qsa_idx_qk_f16, d_shared_mid, d_shared_hc_post, d_moe_out, d_routed_pack, d_hot_pack,
            d_out_token, d_argmax_vals, d_argmax_idxs, d_pcie_gu_qw, d_pcie_gu_sc, d_pcie_gu_gs,
            d_pcie_dn_qw, d_pcie_dn_sc, d_pcie_dn_gs, d_ple_emb, d_ple_key, d_ple_val,
            d_hc_normed, d_hc_mid, d_hc_mid_pad, d_hc_gate
        }
    }
}

pub(crate) const MISC_KEFF: usize = 4;
pub(crate) const MISC_ARGMAX_V: usize = 64;
pub(crate) const MISC_ARGMAX_I: usize = 320;
pub(crate) const MISC_BATCH_META: usize = 576;

#[inline]
pub(crate) const fn ws_slot(ws: &CompiledWsSlices, s: WsSlot) -> DevSlice {
    match s {
        WsSlot::Residual => ws.d_residual,
        WsSlot::Norm => ws.d_norm,
        WsSlot::NormPad => ws.d_norm_pad,
        WsSlot::NormPadM1 => ws.d_norm_pad_m1,
        WsSlot::Qkv => ws.d_qkv,
        WsSlot::QRot => ws.d_q_rot,
        WsSlot::AttnOut => ws.d_attn_out,
        WsSlot::MlpOut => ws.d_mlp_out,
        WsSlot::WideIn => ws.d_wide_in,
        WsSlot::ShortcutIn => ws.d_shortcut_in,
        WsSlot::SharedOut => ws.d_shared_out,
        WsSlot::Xhc => ws.d_xhc,
        WsSlot::HcPost => ws.d_hc_post,
    }
}

fn phase_slices<const N: usize>(base: DevSlice, sizes: [usize; N]) -> [DevSlice; N] {
    let (mut out, mut off) = ([base; N], 0usize);
    for (dst, sz) in out.iter_mut().zip(sizes) {
        *dst = base.offset_bytes(off);
        off += align64(sz);
    }
    out
}

/// Aliases non-overlapping DHC/GDN/QSA/PLE/logits phases over `base.moe_pair_out` (`0 B` extra VRAM).
pub(crate) fn alias_dhc_workspace_phases(
    base: &BaseWsSlices,
    dims: [usize; 10],
) -> CompiledWsSlices {
    let [h_b, hc_b, m_lr, m_upk, gqkv_b, gv_b, gvh_b, qkv_b, q_b, lf32] = dims;
    let p = base.moe_pair_out;
    let [ple_emb, ple_key, ple_val] = phase_slices(p, [h_b, hc_b, 0]);
    let [hc_normed, hc_mid, hc_mid_pad, hc_gate] = phase_slices(p, [hc_b, m_lr, m_upk, 0]);
    let [attn_proj, gdn_qkv, gdn_qkv_conv, gdn_z, gdn_a, gdn_b, gdn_out] =
        phase_slices(p, [h_b, gqkv_b, gqkv_b, gv_b, gvh_b, gvh_b, 0]);
    let [_, qkv, q_rot, attn_gate, attn_out, qsa_idx_qk_f16] =
        phase_slices(p, [h_b, qkv_b, q_b, q_b, q_b, 0]);
    let [logits_f32, logits_f16] = phase_slices(p, [lf32, 0]);
    pod!(CompiledWsSlices;
        d_residual = base.x_hc, d_xhc = base.x_hc, d_x_in = base.x_in, d_norm = base.norm,
        d_hc_post = base.hc_post, d_rope_cos = base.rope_cos, d_rope_sin = base.rope_sin,
        d_qkv = qkv, d_qkv_planar = base.qkv_planar, d_attn_gate = attn_gate, d_q_rot = q_rot,
        d_attn_out = attn_out, d_mlp_out = attn_proj, d_gdn_qkv = gdn_qkv,
        d_gdn_qkv_conv = gdn_qkv_conv, d_gdn_z = gdn_z, d_gdn_a = gdn_a, d_gdn_b = gdn_b,
        d_gdn_out = gdn_out, d_moe_mid = base.moe_mid, d_pair_out = base.moe_pair_out,
        d_moe_out = base.moe_out, d_y_cpu = base.y_cpu, d_router_logits = base.router_logits,
        d_logits = logits_f32, d_logits_f16 = logits_f16, d_shared_out = base.shared_out,
        d_shared_mid = base.shared_mid, d_shared_hc_post = base.shared_hc_post,
        d_gqa_split_scratch = base.gqa_split_scratch, d_qsa_q_idx = base.qsa_q_idx,
        d_qsa_k_idx_causal = base.qsa_k_idx_causal, d_qsa_scores = base.qsa_scores,
        d_qsa_indices = base.qsa_indices, d_qsa_count = base.qsa_count,
        d_qsa_idx_qk_f16 = qsa_idx_qk_f16, d_routed_pack = base.routed_pack,
        d_hot_pack = base.hot_pack, d_out_token = base.out_token,
        d_argmax_vals = base.argmax_vals, d_argmax_idxs = base.argmax_idxs,
        d_pcie_gu_qw = base.pcie_gu_qw, d_pcie_gu_sc = base.pcie_gu_sc,
        d_pcie_gu_gs = base.pcie_gu_gs, d_pcie_dn_qw = base.pcie_dn_qw,
        d_pcie_dn_sc = base.pcie_dn_sc, d_pcie_dn_gs = base.pcie_dn_gs,
        d_ple_emb = ple_emb, d_ple_key = ple_key, d_ple_val = ple_val,
        d_hc_normed = hc_normed, d_hc_mid = hc_mid, d_hc_mid_pad = hc_mid_pad, d_hc_gate = hc_gate)
}

/// Allocates and populates the aliased DHC-4 scratch arena (including Partial RoPE tables).
pub(crate) fn alloc_dhc_workspace(
    cfg: &ModelConfig,
    ctx: &L0Context,
    list: &mut ImmediateList,
    ws_cfg: WorkspaceAllocConfig,
) -> Result<(DeviceArena, CompiledWsSlices), EngineError> {
    let half_rot = if cfg.mixer.partial_rotary_dim > 0 {
        cfg.mixer.partial_rotary_dim as usize
    } else {
        cfg.head_dim as usize
    } / 2;
    let (spec, dims) = ws_cfg.ws_spec(cfg, PREFILL_CHUNK_M);
    let init = DeviceArena::for_device_with_class(ctx, MemoryClass::L3ResidentScratch);
    let (mut a, base) = BaseWsSlices::allocate(ctx, init, spec)?;
    let (cos_b, sin_b) = build_rope_cos_sin_f32(ws_cfg.max_ctx, half_rot * 2, cfg.rope_theta, None);
    with_upload_ring(ctx, list, |ring, list| {
        upload_bytes_arena(&mut a, list, ring, base.rope_cos, &cos_b)?;
        upload_bytes_arena(&mut a, list, ring, base.rope_sin, &sin_b)
    })?;
    Ok((a, alias_dhc_workspace_phases(&base, dims)))
}

#[inline]
pub(crate) const fn compiled_packed_moe_io(ws: &CompiledWsSlices) -> PackedMoeIo {
    PackedMoeIo {
        norm: ws.d_norm,
        moe_mid: ws.d_moe_mid,
        moe_pair_out: ws.d_pair_out,
        moe_out: ws.d_moe_out,
        y_cpu: ws.d_y_cpu,
        routed_pack: ws.d_routed_pack,
        hot_pack: ws.d_hot_pack,
        shared_mid: ws.d_shared_mid,
        shared_out: ws.d_shared_out,
        shared_hc_post: ws.d_shared_hc_post,
        pcie_dsts: [
            ws.d_pcie_gu_qw,
            ws.d_pcie_gu_sc,
            ws.d_pcie_gu_gs,
            ws.d_pcie_dn_qw,
            ws.d_pcie_dn_gs,
            ws.d_pcie_dn_sc,
        ],
        x_hc: ws.d_xhc,
    }
}

pub(crate) fn compiled_moe_scratch(ws: &CompiledWsSlices) -> MoeDeviceScratch {
    args!(MoeDeviceScratch; d_moe_mid: ws.d_moe_mid, d_moe_pair_out: ws.d_pair_out, d_y_cpu: ws.d_y_cpu,
        d_router_ids: ws.d_router_ids, d_router_wts: ws.d_router_wts, d_router_keff: ws.d_router_keff,
        d_hot_slots: ws.d_hot_slots, d_hot_wts: ws.d_hot_wts, d_hot_cnt: ws.d_hot_cnt)
}

#[inline]
pub(crate) const fn split_moe_meta_layout(
    mg: usize,
    m: usize,
    top_k: usize,
) -> ([usize; 7], usize) {
    let lens = [
        mg * 4,
        mg * 4,
        mg * m * 4,
        mg * m * 4,
        mg * m * 4,
        m * 4,
        m * top_k * 4,
    ];
    let (mut offs, mut cur, mut i) = ([0usize; 7], 0usize, 0usize);
    while i < 7 {
        offs[i] = cur;
        cur += lens[i].next_multiple_of(64);
        i += 1;
    }
    (offs, cur)
}

#[inline]
pub(crate) fn split_moe_max_groups(m: usize, top_k: usize, num_experts: usize) -> usize {
    (m * top_k).min(num_experts).max(1)
}

pub(crate) fn compiled_split_moe_scratch(
    ws: &CompiledWsSlices,
    cfg: &ModelConfig,
    prefill_chunk_m: usize,
) -> SplitMoeScratch {
    let (tk, ne) = (
        cfg.moe.num_experts_per_tok as usize,
        cfg.moe.num_experts as usize,
    );
    let (offs, _) = split_moe_meta_layout(
        split_moe_max_groups(prefill_chunk_m, tk, ne),
        prefill_chunk_m,
        tk,
    );
    args!(SplitMoeScratch; d_x: ws.d_latent_in, d_out: ws.d_latent_out, d_y_cpu: ws.d_y_cpu,
        d_router_ids: ws.d_router_ids, d_router_wts: ws.d_router_wts, d_hot_ids: ws.d_hot_slots,
        d_hot_wts: ws.d_hot_wts, d_moe_mid: ws.d_moe_mid, d_moe_pair_out: ws.d_pair_out,
        d_grp: offs.map(|o| ws.d_moe_meta.offset_bytes(o)))
}

pub(crate) fn compiled_max_groups(cfg: &ModelConfig, prefill_chunk_m: usize) -> usize {
    resident_prefill_max_groups(
        prefill_chunk_m,
        cfg.moe.num_experts_per_tok as usize,
        cfg.moe.num_experts as usize,
    )
    .max(1)
}

/// Derived architectural dimensions for WideResidual (`NemoChonk`) loading, workspace, and prefix state.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NemoChonkDims {
    pub(crate) dim: usize,
    pub(crate) dense_inter: usize,
    pub(crate) moe_inter: usize,
    pub(crate) latent: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) gdp_heads: usize,
    pub(crate) idx_heads: usize,
    pub(crate) idx_dim: usize,
    pub(crate) dsa_topk: usize,
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) num_blocks: usize,
    pub(crate) num_dsa: usize,
    pub(crate) num_gdp: usize,
    pub(crate) num_moe: usize,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) has_mtp: bool,
    pub(crate) wide_residual_max_forget: f32,
    pub(crate) kv_quant: KvQuantMode,
}

impl Default for NemoChonkDims {
    fn default() -> Self {
        Self {
            dim: 0,
            dense_inter: 0,
            moe_inter: 0,
            latent: 0,
            n_heads: 0,
            head_dim: 0,
            gdp_heads: 0,
            idx_heads: 0,
            idx_dim: 0,
            dsa_topk: 0,
            num_experts: 0,
            top_k: 0,
            num_blocks: 0,
            num_dsa: 0,
            num_gdp: 0,
            num_moe: 0,
            max_ctx: 0,
            prefill_chunk_m: 0,
            has_mtp: false,
            wide_residual_max_forget: 0.0,
            kv_quant: KvQuantMode::Q8_0,
        }
    }
}

impl NemoChonkDims {
    pub(crate) fn from_config(
        cfg: &ModelConfig,
        max_ctx: usize,
        prefill_chunk_m: usize,
        has_mtp: bool,
    ) -> Self {
        Self::from_config_with_kv(cfg, max_ctx, prefill_chunk_m, has_mtp, KvQuantMode::Q8_0)
    }

    pub(crate) fn from_config_with_kv(
        cfg: &ModelConfig,
        max_ctx: usize,
        prefill_chunk_m: usize,
        has_mtp: bool,
        kv_quant: KvQuantMode,
    ) -> Self {
        let (nc, nb) = (cfg.nemochonk, cfg.nemochonk.num_blocks as usize);
        let active = &nc.blocks[..nb];
        let num_dsa = active
            .iter()
            .filter(|b| matches!(b.mixer, NemoChonkMixerKind::Dsa))
            .count();
        let num_moe = active
            .iter()
            .filter(|b| matches!(b.ffn, NemoChonkFfnKind::Moe))
            .count();
        args!(Self; dim: cfg.hidden_size as usize, dense_inter: cfg.intermediate_size as usize,
            moe_inter: cfg.moe.moe_intermediate_size as usize, latent: nc.moe_latent_dim as usize,
            n_heads: cfg.num_attention_heads as usize, head_dim: cfg.head_dim as usize,
            gdp_heads: nc.gdp_num_heads as usize, idx_heads: nc.dsa_idx_heads as usize,
            idx_dim: nc.dsa_idx_head_dim as usize, dsa_topk: nc.dsa_topk as usize,
            num_experts: cfg.moe.num_experts as usize, top_k: cfg.moe.num_experts_per_tok as usize,
            num_blocks: nb, num_dsa: num_dsa, num_gdp: nb.saturating_sub(num_dsa), num_moe: num_moe,
            max_ctx: max_ctx.clamp(16, cfg.max_position_embeddings as usize),
            prefill_chunk_m: prefill_chunk_m.clamp(1, NEMOCHONK_PREFILL_CHUNK_M),
            has_mtp: has_mtp, wide_residual_max_forget: nc.wide_residual_max_forget,
            kv_quant: kv_quant)
    }

    pub(crate) const fn total_dsa_layers(&self) -> usize {
        self.num_dsa + if self.has_mtp { 1 } else { 0 }
    }

    pub(crate) const fn dsa_vram_cap_tokens(&self) -> usize {
        let floor = host_sparse_kv_vram_cap_for_layers(self.total_dsa_layers());
        let cap = if self.dsa_topk > floor {
            self.dsa_topk
        } else {
            floor
        };
        if self.max_ctx < cap {
            self.max_ctx
        } else {
            cap
        }
    }

    pub(crate) const fn dsa_page_plane_strides(&self) -> [usize; 4] {
        kv_page_plane_byte_strides(self.kv_quant, 1, self.head_dim)
    }

    pub(crate) const fn dsa_kv_plane_bytes_n(&self, n: usize) -> [usize; 4] {
        let pages = n.div_ceil(KV_PAGE_TOKENS);
        let [kd, ks, vd, vs] = self.dsa_page_plane_strides();
        [pages * kd, pages * ks, pages * vd, pages * vs]
    }

    pub(crate) const fn gdp_conv_bytes(&self) -> usize {
        4 * self.gdp_heads * 704 * 2
    }
    pub(crate) const fn gdp_rec_bytes(&self) -> usize {
        self.gdp_heads * 64 * 128 * 4
    }
    pub(crate) const fn gdp_total_bytes(&self) -> usize {
        self.num_gdp * (self.gdp_conv_bytes() + self.gdp_rec_bytes())
    }
    pub(crate) const fn dsa_kv_bytes(&self) -> usize {
        let [kd, _, vd, _] = self.dsa_kv_plane_bytes_n(self.max_ctx);
        if kd >= vd {
            kd
        } else {
            vd
        }
    }
    pub(crate) const fn dsa_ik_bytes(&self) -> usize {
        self.dsa_ik_bytes_n(self.max_ctx)
    }
    pub(crate) const fn dsa_ik_bytes_n(&self, n: usize) -> usize {
        n * self.idx_dim * 2
    }
    pub(crate) const fn mtp_kv_len(&self, p: usize) -> usize {
        if self.has_mtp {
            p.saturating_sub(1)
        } else {
            0
        }
    }
    pub(crate) const fn mtp_h_last_bytes(&self) -> usize {
        if self.has_mtp {
            self.dim * 2
        } else {
            0
        }
    }
    pub(crate) const fn mtp_total_bytes(&self, p: usize) -> usize {
        if !self.has_mtp {
            return 0;
        }
        let m = self.mtp_kv_len(p);
        let [kd, ks, vd, vs] = self.dsa_kv_plane_bytes_n(m);
        kd + ks + vd + vs + self.dsa_ik_bytes_n(m) + self.mtp_h_last_bytes()
    }
    pub(crate) fn prefix_dims_u32(&self) -> [u32; 6] {
        [
            self.num_gdp,
            self.num_dsa,
            self.gdp_heads,
            self.head_dim,
            self.idx_dim,
            self.dim,
        ]
        .map(|v| v as u32)
    }
    pub(crate) fn segment_lens(&self, p: usize) -> Option<Vec<usize>> {
        if p == 0 {
            return None;
        }
        let mut lens = Vec::with_capacity(2 + self.num_dsa * 5 + usize::from(self.has_mtp) * 6);
        lens.extend_from_slice(&[NEMOCHONK_PFX_HEADER_BYTES, self.gdp_total_bytes()]);
        let ([kd, ks, vd, vs], ik_b) = (self.dsa_kv_plane_bytes_n(p), self.dsa_ik_bytes_n(p));
        for _ in 0..self.num_dsa {
            lens.extend_from_slice(&[kd, ks, vd, vs, ik_b]);
        }
        if self.has_mtp {
            let m = self.mtp_kv_len(p);
            let [mkd, mks, mvd, mvs] = self.dsa_kv_plane_bytes_n(m);
            lens.extend_from_slice(&[
                mkd,
                mks,
                mvd,
                mvs,
                self.dsa_ik_bytes_n(m),
                self.mtp_h_last_bytes(),
            ]);
        }
        checked_segment_total(&lens)?;
        Some(lens)
    }
    pub(crate) fn max_qkv_dim(&self) -> usize {
        (self.gdp_heads * 704).max((self.n_heads + 2) * self.head_dim)
    }
    pub(crate) fn max_mixer_mid(&self) -> usize {
        (self.gdp_heads * 64).max(self.n_heads * self.head_dim)
    }
    pub(crate) fn max_groups(&self) -> usize {
        split_moe_max_groups(self.prefill_chunk_m, self.top_k, self.num_experts)
    }
    pub(crate) fn expert_lens(&self) -> ExpertByteLens {
        ExpertByteLens::compute_non_gated(
            ExpertQuant::Mxfp4G32,
            ExpertQuant::Mxfp4G32,
            self.latent,
            self.moe_inter,
        )
    }
}

pub(crate) fn compiled_ws_spec_wide_res(
    cfg: &ModelConfig,
    max_ctx: usize,
    chunk_m: usize,
    has_mtp: bool,
) -> CompiledWsSpec {
    let d = NemoChonkDims::from_config(cfg, max_ctx, chunk_m, has_mtp);
    let (m, dim, mg) = (d.prefill_chunk_m, d.dim, d.max_groups());
    let ((_, meta_b), snap_m, mtp_m) = (
        split_moe_meta_layout(mg, m, d.top_k),
        usize::from(has_mtp && d.num_gdp > 0),
        usize::from(has_mtp),
    );
    let rope_b = DSA_IDENTITY_ROPE_POSITIONS * DSA_IDENTITY_ROPE_HALF_ROT * 4;
    let gqa_split_b =
        AttnKernels::gqa_decode_256_split_scratch_bytes(m.min(MAX_VERIFY_M), d.n_heads);
    pod!(CompiledWsSpec;
        d_residual = m * dim * 2, d_norm = m * dim * 2, d_qkv = m * d.max_qkv_dim() * 2,
        d_q_rot = m * d.n_heads * d.head_dim * 2,
        d_attn_out = m * d.max_mixer_mid() * 2, d_mlp_out = m * dim * 2,
        d_gdn_qkv_conv = m * d.gdp_heads * 704 * 2, d_gdn_z = m * d.gdp_heads * 68 * 2,
        d_router_logits = m * d.num_experts * 4,
        d_router_ids = m * d.top_k * 4, d_router_wts = m * d.top_k * 4,
        d_hot_slots = d.top_k.max(NEMOCHONK_MAX_TOPK) * 4, d_hot_wts = d.top_k.max(NEMOCHONK_MAX_TOPK) * 4,
        d_moe_mid = (m * d.top_k * d.moe_inter).max(m * d.dense_inter) * 2,
        d_pair_out = m * d.top_k * d.latent * 2, d_y_cpu = m * d.latent * 2, d_moe_meta = meta_b,
        d_gqa_split_scratch = gqa_split_b,
        d_rope_cos = rope_b, d_rope_sin = rope_b,
        d_qsa_count = m * 4, d_misc = m * 4,
        d_streams = m * 3 * dim * 4, d_wide_in = m * dim * 2, d_shortcut_in = m * dim * 2,
        d_shared_out = m * dim * 2, d_latent_in = m * d.latent * 2, d_latent_out = m * d.latent * 2,
        d_idx_q_norm = m * dim * 2, d_idx_q = m * d.idx_heads * d.idx_dim * 2,
        d_idx_k_raw = m * d.idx_dim * 2, d_idx_w = m * d.idx_heads.next_multiple_of(16) * 2,
        d_idx_scores = m * DSA_SCORE_TILE_TOKENS * 4, d_idx_topk = m * d.dsa_topk * 4,
        d_mtp_x = mtp_m * m * dim * 2, d_mtp_res = mtp_m * m * dim * 2,
        d_mtp_h_a = mtp_m * m * dim * 2, d_mtp_h_b = mtp_m * dim * 2,
        d_gdp_snap_conv = snap_m * 2 * d.num_gdp * d.gdp_conv_bytes(),
        d_gdp_snap_rec = snap_m * d.num_gdp * WIDE_VERIFY_MAX_K * d.gdp_rec_bytes())
}

pub(crate) const WS_MLP_UP: u8 = 1 << 0;
pub(crate) const WS_QKV_PLANAR: u8 = 1 << 1;
pub(crate) const WS_GQA256_GATE: u8 = 1 << 2;
pub(crate) const WS_GDN: u8 = 1 << 3;
pub(crate) const WS_MOE: u8 = 1 << 4;
pub(crate) const WS_ROUTER512: u8 = 1 << 5;
pub(crate) const WS_ATTNRES: u8 = 1 << 6;
pub(crate) const WS_GQA128_GATE: u8 = 1 << 7;

pub(crate) fn compiled_ws_spec_full(
    cfg: &ModelConfig,
    pad_k: usize,
    max_m: usize,
    qkv_rows: usize,
    is_ar: bool,
) -> CompiledWsSpec {
    let mut fl = (u8::from(is_ar) * WS_ATTNRES) | (u8::from(cfg.has_gdn()) * WS_GDN);
    if cfg.moe.num_experts > 0 {
        fl |= WS_MOE
            | (u8::from(
                !cfg.has_mla()
                    && !is_ar
                    && !super::cfg_uses_bias_router(cfg)
                    && !cfg.moe.router_use_sigmoid,
            ) * WS_ROUTER512);
    }
    if cfg.moe.shared_inter > 0 {
        fl |= WS_MLP_UP;
    }
    if cfg.mixer.attn_gate_type != AttnGateType::None {
        if cfg.head_dim == 256 {
            fl |= WS_GQA256_GATE;
        } else if cfg.head_dim == 128 {
            fl |= WS_GQA128_GATE;
        }
    }
    compiled_ws_spec_with_flags(cfg, pad_k, max_m, qkv_rows, fl)
}

pub(crate) fn compiled_ws_spec_with_flags(
    cfg: &ModelConfig,
    pad_k: usize,
    max_m: usize,
    qkv_rows: usize,
    fl: u8,
) -> CompiledWsSpec {
    let has = |bit: u8| usize::from(fl & bit != 0);
    let (h, mla, ar, moe, gdn) = (
        cfg.hidden_size as usize,
        usize::from(cfg.has_mla()),
        has(WS_ATTNRES),
        has(WS_MOE),
        has(WS_GDN),
    );
    let (nh, q_l, kv_l) = (
        cfg.num_attention_heads as usize,
        cfg.mixer.q_lora_rank as usize,
        cfg.mixer.kv_lora_rank as usize,
    );
    let (d_qk, d_v) = (
        cfg.mixer.qk_nope_head_dim as usize + MLA_ROPE_DIM,
        cfg.mixer.v_head_dim as usize,
    );
    let (tk, moe_i, ne) = (
        moe * cfg.moe.num_experts_per_tok.max(1) as usize,
        moe * cfg.moe.moe_intermediate_size as usize,
        moe * cfg.moe.num_experts as usize,
    );
    let inter = moe_i
        .max(cfg.intermediate_size as usize)
        .max(cfg.moe.shared_inter as usize);
    let (q_dim, kv, pairs, pad_b, mh2) = (
        cfg.q_dim() as usize,
        cfg.kv_dim() as usize,
        max_m * tk,
        pad_k * 2,
        max_m * h * 2,
    );
    let (gq, gv, gvh) = (
        gdn * cfg.gdn_qkv_dim() as usize,
        gdn * cfg.gdn_v_dim() as usize,
        gdn * cfg.mixer.gdn_num_v_heads as usize,
    );
    let m2_on = usize::from(cfg.has_mamba2());
    let (m2_in, m2_conv, m2_inner) = (
        m2_on * cfg.mixer.mamba2.in_proj_dim() as usize,
        m2_on * cfg.mixer.mamba2.conv_dim() as usize,
        m2_on * cfg.mixer.mamba2.d_inner() as usize,
    );
    let (attn_c, need_hybrid) = (
        if mla > 0 { nh * d_v } else { q_dim },
        usize::from(
            mla > 0
                || fl & WS_ROUTER512 != 0
                || (moe > 0 && ar == 0 && !super::cfg_uses_bias_router(cfg)),
        ),
    );
    let need_hybrid_scratch = usize::from(need_hybrid > 0 || (ar > 0 && moe > 0));
    let has_gate = usize::from(fl & (WS_GQA256_GATE | WS_GQA128_GATE) != 0);
    let gqa128_pad = has(WS_GQA128_GATE) * max_m * 4 * q_dim * 2;
    pod!(CompiledWsSpec;
        d_residual = mh2, d_norm = mh2, d_norm_pad = max_m * pad_b, d_norm_pad_m1 = pad_b,
        d_qkv = max_m * qkv_rows * 2, d_qkv_planar = has(WS_QKV_PLANAR) * max_m * qkv_rows * 2,
        d_attn_gate = has_gate * max_m * q_dim * 2, d_attn_gate_pad = gqa128_pad,
        d_attn_out_pad = gqa128_pad, d_q_rot = usize::from(mla == 0 && ar == 0) * max_m * q_dim * 2,
        d_attn_out = max_m * attn_c * 2, d_mlp_out = mh2, d_gdn_qkv = max_m * gq * 2,
        d_gdn_qkv_conv = max_m * gq * 2, d_gdn_z = max_m * gv * 2, d_gdn_a = max_m * gvh * 2,
        d_gdn_b = max_m * gvh * 2, d_gdn_out = max_m * gv * 2,
        d_mamba_zxbc = max_m * m2_in * 2, d_mamba_xbc_conv = max_m * m2_conv * 2,
        d_mamba_y_f32 = max_m * m2_inner * 4, d_mamba_out = max_m * m2_inner * 2,
        d_router_ids = pairs * 4,
        d_router_wts = pairs * 4, d_router_keff = need_hybrid * max_m * 4,
        d_hot_slots = need_hybrid_scratch * tk.max(16) * 4, d_hot_wts = need_hybrid_scratch * tk.max(16) * 4,
        d_hot_cnt = need_hybrid_scratch * 16, d_moe_mid = (pairs * moe_i).max(max_m * inter) * 2,
        d_pair_out = pairs * h * 2, d_y_cpu = need_hybrid_scratch * mh2,
        d_moe_meta = moe * moe_meta_bytes(compiled_max_groups(cfg, max_m), max_m),
        d_mla_q_a = mla * max_m * q_l * 2, d_mla_q_a_norm = mla * max_m * q_l * 2,
        d_mla_q_b = mla * max_m * nh * d_qk * 2, d_mla_kv_a = mla * max_m * (kv_l + MLA_ROPE_DIM) * 2,
        d_mla_q_abs = mla * max_m * nh * kv_l * 2, d_mla_o_latent = mla * max_m * nh * kv_l * 2,
        d_mla_mlp_up = usize::from(mla > 0 || fl & WS_MLP_UP != 0) * max_m * inter * 2,
        d_mla_part_o = mla * nh * MLA_MAX_SPLITS * kv_l * 4, d_mla_part_m = mla * nh * MLA_MAX_SPLITS * 4,
        d_mla_part_l = mla * nh * MLA_MAX_SPLITS * 4, d_tokens = ar * max_m * 4,
        d_h_pool = ar * (7 + INKLING_ATTNRES_MAX_BLOCKS) * mh2, d_kv_proj = ar * 2 * max_m * kv * 2,
        d_ctrl = ar * (9 * mh2 + max_m * 3 * (INKLING_CROSS_PASS_RANK as usize) * 4),
        d_router_logits = usize::from(ar > 0 || fl & WS_ROUTER512 != 0) * max_m * ne * 4,
        d_logits = ar * (cfg.active_lm_head_vocab as usize) * 4,
        d_logits_f16 = ar * (cfg.active_lm_head_vocab as usize) * 2,
        d_misc = ar * (MISC_BATCH_META + DEV_HOT_META_SIZE_BYTES))
}
