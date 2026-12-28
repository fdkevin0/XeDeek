//! Named GPU scratch workspace layout (`CompiledWsSlices`), per-family spec builders,
//! and WideResidual (`NemoChonk`) dimension helpers for [`super::CompiledEngine`].

use xedeek_core::{AttnGateType, ModelConfig, NemoChonkFfnKind, NemoChonkMixerKind};
use xedeek_l0::{INKLING_ATTNRES_MAX_BLOCKS, INKLING_CROSS_PASS_RANK};

use crate::arena_upload::define_arena_workspace;
use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant};
use crate::kv::nvme_cache::checked_segment_total;
use crate::moe::{
    moe_meta_bytes, resident_prefill_max_groups, MoeDeviceScratch, SplitMoeScratch,
    DEV_HOT_META_SIZE_BYTES,
};

use super::{
    args, pod, WsSlot, MLA_MAX_SPLITS, MLA_ROPE_DIM, NEMOCHONK_DSA_MAX_SPLITS, NEMOCHONK_MAX_TOPK,
    NEMOCHONK_MTP_MAX_K, NEMOCHONK_PREFILL_CHUNK_M,
};

pub(crate) const NEMOCHONK_PFX_HEADER_BYTES: usize = 48;

define_arena_workspace! {
    /// Named GPU scratch slices for [`super::CompiledEngine`] (unused family slices reserve `0 B`).
    pub(crate) struct CompiledWsSlices {
        spec: CompiledWsSpec,
        plan: CompiledWsPlan,
        fields: {
            d_residual, d_norm, d_norm_pad, d_norm_pad_m1,
            d_qkv, d_qkv_planar, d_attn_gate, d_q_rot, d_attn_out, d_mlp_out,
            d_gdn_qkv, d_gdn_qkv_conv, d_gdn_z, d_gdn_a, d_gdn_b, d_gdn_out,
            d_router_ids, d_router_wts, d_router_keff, d_hot_slots, d_hot_wts, d_hot_cnt,
            d_moe_mid, d_pair_out, d_y_cpu, d_moe_meta,
            d_mla_q_a, d_mla_q_a_norm, d_mla_q_b, d_mla_kv_a, d_mla_q_abs, d_mla_o_latent,
            d_mla_mlp_up, d_mla_part_o, d_mla_part_m, d_mla_part_l,
            d_tokens, d_h_pool, d_kv_proj, d_ctrl, d_router_logits, d_logits, d_logits_f16, d_misc,
            d_streams, d_wide_in, d_shortcut_in, d_shared_out, d_latent_in, d_latent_out,
            d_idx_q_norm, d_idx_q, d_idx_k_raw, d_idx_w, d_idx_scores, d_idx_topk,
            d_mtp_x, d_mtp_res, d_mtp_h_a, d_mtp_h_b, d_gdp_snap_conv, d_gdp_snap_rec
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
#[derive(Debug, Clone, Copy, Default)]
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
}

impl NemoChonkDims {
    pub(crate) fn from_config(
        cfg: &ModelConfig,
        max_ctx: usize,
        prefill_chunk_m: usize,
        has_mtp: bool,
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
            has_mtp: has_mtp, wide_residual_max_forget: nc.wide_residual_max_forget)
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
        self.dsa_kv_bytes_n(self.max_ctx)
    }
    pub(crate) const fn dsa_ik_bytes(&self) -> usize {
        self.dsa_ik_bytes_n(self.max_ctx)
    }
    pub(crate) const fn dsa_kv_bytes_n(&self, n: usize) -> usize {
        n * self.head_dim * 2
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
        2 * self.dsa_kv_bytes_n(m) + self.dsa_ik_bytes_n(m) + self.mtp_h_last_bytes()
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
        let mut lens = Vec::with_capacity(2 + self.num_dsa * 3 + usize::from(self.has_mtp) * 4);
        lens.extend_from_slice(&[NEMOCHONK_PFX_HEADER_BYTES, self.gdp_total_bytes()]);
        let (kv_b, ik_b) = (self.dsa_kv_bytes_n(p), self.dsa_ik_bytes_n(p));
        for _ in 0..self.num_dsa {
            lens.extend_from_slice(&[kv_b, kv_b, ik_b]);
        }
        if self.has_mtp {
            let m = self.mtp_kv_len(p);
            lens.extend_from_slice(&[
                self.dsa_kv_bytes_n(m),
                self.dsa_kv_bytes_n(m),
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
    pod!(CompiledWsSpec;
        d_residual = m * dim * 2, d_norm = m * dim * 2, d_qkv = m * d.max_qkv_dim() * 2,
        d_attn_out = m * d.max_mixer_mid() * 2, d_mlp_out = m * dim * 2,
        d_gdn_qkv_conv = m * d.gdp_heads * 704 * 2, d_gdn_z = m * d.gdp_heads * 68 * 2,
        d_router_ids = m * d.top_k * 4, d_router_wts = m * d.top_k * 4,
        d_hot_slots = d.top_k.max(NEMOCHONK_MAX_TOPK) * 4, d_hot_wts = d.top_k.max(NEMOCHONK_MAX_TOPK) * 4,
        d_moe_mid = (m * d.top_k * d.moe_inter).max(m * d.dense_inter) * 2,
        d_pair_out = m * d.top_k * d.latent * 2, d_y_cpu = m * d.latent * 2, d_moe_meta = meta_b,
        d_mla_part_o = NEMOCHONK_DSA_MAX_SPLITS * d.n_heads * d.head_dim * 4,
        d_mla_part_m = NEMOCHONK_DSA_MAX_SPLITS * d.n_heads * 2 * 4,
        d_streams = m * 3 * dim * 4, d_wide_in = m * dim * 2, d_shortcut_in = m * dim * 2,
        d_shared_out = m * dim * 2, d_latent_in = m * d.latent * 2, d_latent_out = m * d.latent * 2,
        d_idx_q_norm = m * dim * 2, d_idx_q = m * d.idx_heads * d.idx_dim * 2,
        d_idx_k_raw = m * d.idx_dim * 2, d_idx_w = m * d.idx_heads.next_multiple_of(16) * 2,
        d_idx_scores = m * d.max_ctx * 4, d_idx_topk = m * d.dsa_topk * 4,
        d_mtp_x = mtp_m * m * dim * 2, d_mtp_res = mtp_m * m * dim * 2,
        d_mtp_h_a = mtp_m * m * dim * 2, d_mtp_h_b = mtp_m * dim * 2,
        d_gdp_snap_conv = snap_m * d.num_gdp * d.gdp_conv_bytes(),
        d_gdp_snap_rec = snap_m * d.num_gdp * NEMOCHONK_MTP_MAX_K * d.gdp_rec_bytes())
}

pub(crate) const WS_MLP_UP: u8 = 1 << 0;
pub(crate) const WS_QKV_PLANAR: u8 = 1 << 1;
pub(crate) const WS_GQA256_GATE: u8 = 1 << 2;
pub(crate) const WS_GDN: u8 = 1 << 3;
pub(crate) const WS_MOE: u8 = 1 << 4;
pub(crate) const WS_ROUTER512: u8 = 1 << 5;
pub(crate) const WS_ATTNRES: u8 = 1 << 6;

pub(crate) fn compiled_ws_spec_full(
    cfg: &ModelConfig,
    pad_k: usize,
    max_m: usize,
    qkv_rows: usize,
    is_ar: bool,
) -> CompiledWsSpec {
    let mut fl = (u8::from(is_ar) * WS_ATTNRES) | (u8::from(cfg.has_gdn()) * WS_GDN);
    if cfg.moe.num_experts > 0 {
        fl |= WS_MOE | (u8::from(!cfg.has_mla() && !is_ar && cfg.head_dim != 64) * WS_ROUTER512);
    }
    if cfg.head_dim == 256 && cfg.mixer.attn_gate_type != AttnGateType::None {
        fl |= WS_GQA256_GATE;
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
    let (attn_c, need_hybrid) = (
        if mla > 0 { nh * d_v } else { q_dim },
        usize::from(mla > 0 || fl & WS_ROUTER512 != 0),
    );
    pod!(CompiledWsSpec;
        d_residual = mh2, d_norm = mh2, d_norm_pad = max_m * pad_b, d_norm_pad_m1 = pad_b,
        d_qkv = max_m * qkv_rows * 2, d_qkv_planar = has(WS_QKV_PLANAR) * max_m * qkv_rows * 2,
        d_attn_gate = has(WS_GQA256_GATE) * max_m * q_dim * 2, d_q_rot = usize::from(mla == 0 && ar == 0) * max_m * q_dim * 2,
        d_attn_out = max_m * attn_c * 2, d_mlp_out = mh2, d_gdn_qkv = max_m * gq * 2,
        d_gdn_qkv_conv = max_m * gq * 2, d_gdn_z = max_m * gv * 2, d_gdn_a = max_m * gvh * 2,
        d_gdn_b = max_m * gvh * 2, d_gdn_out = max_m * gv * 2, d_router_ids = pairs * 4,
        d_router_wts = pairs * 4, d_router_keff = need_hybrid * max_m * 4,
        d_hot_slots = need_hybrid * tk.max(16) * 4, d_hot_wts = need_hybrid * tk.max(16) * 4,
        d_hot_cnt = need_hybrid * 16, d_moe_mid = (pairs * moe_i).max(max_m * inter) * 2,
        d_pair_out = pairs * h * 2, d_y_cpu = need_hybrid * mh2,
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
