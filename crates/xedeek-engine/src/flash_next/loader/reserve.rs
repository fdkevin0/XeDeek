//! Pass-1 metadata-only `DeviceArena` reservation helpers for direct HF Safetensors loading.

use xedeek_core::TensorDType;
use xedeek_hf::{
    probe_gate_up_dtype, probe_linear_dtype, probe_qkv_dtype, HfDirManifest, SafetensorsLoader,
};
use xedeek_l0::{ArenaAlloc, DeviceArena};

use crate::flash_next::loader::ple::{reserve_dhc, DhcAllocs};
use crate::flash_next::model_types::ZERO_ALLOC;
use crate::lm_head::WeightQuant;
use crate::EngineError;

pub(crate) struct LayerReserve {
    pub(crate) attn_norm: ArenaAlloc,
    pub(crate) mlp_norm: ArenaAlloc,
    pub(crate) attn_hc: ArenaAlloc,
    pub(crate) mlp_hc: ArenaAlloc,
    pub(crate) attn_dhc: DhcAllocs,
    pub(crate) mlp_dhc: DhcAllocs,
    pub(crate) gdn_qkv_w: ArenaAlloc,
    pub(crate) gdn_qkv_s: ArenaAlloc,
    pub(crate) gdn_qkv_w_bytes: usize,
    pub(crate) gdn_qkv_s_bytes: usize,
    pub(crate) gdn_z_w_bytes: usize,
    pub(crate) gdn_z_s_bytes: usize,
    pub(crate) gdn_a_w: ArenaAlloc,
    pub(crate) gdn_b_w: ArenaAlloc,
    pub(crate) gdn_conv_w: ArenaAlloc,
    pub(crate) gdn_a_log: ArenaAlloc,
    pub(crate) gdn_dt_bias: ArenaAlloc,
    pub(crate) gdn_norm_w: ArenaAlloc,
    pub(crate) gdn_out_w: ArenaAlloc,
    pub(crate) gdn_out_s: ArenaAlloc,
    pub(crate) qkv_w: ArenaAlloc,
    pub(crate) qkv_s: ArenaAlloc,
    pub(crate) qkv_w_bytes: usize,
    pub(crate) qkv_s_bytes: usize,
    pub(crate) qsa_gate_concat: bool,
    pub(crate) qsa_idx_concat: bool,
    pub(crate) has_attn_gate: bool,
    pub(crate) has_qsa_idx: bool,
    pub(crate) gate_w: ArenaAlloc,
    pub(crate) gate_s: ArenaAlloc,
    pub(crate) gate_w_bytes: usize,
    pub(crate) gate_s_bytes: usize,
    pub(crate) has_q_norm: bool,
    pub(crate) has_k_norm: bool,
    pub(crate) q_norm: ArenaAlloc,
    pub(crate) k_norm: ArenaAlloc,
    pub(crate) o_w: ArenaAlloc,
    pub(crate) o_s: ArenaAlloc,
    pub(crate) idx_qk_w: ArenaAlloc,
    pub(crate) idx_qk_s: ArenaAlloc,
    pub(crate) idx_qk_w_bytes: usize,
    pub(crate) idx_qk_s_bytes: usize,
    pub(crate) idx_q_norm: ArenaAlloc,
    pub(crate) idx_k_norm: ArenaAlloc,
    pub(crate) idx_wt: ArenaAlloc,
    pub(crate) sh_gu_w: ArenaAlloc,
    pub(crate) sh_gu_s: ArenaAlloc,
    pub(crate) sh_gu_gs: ArenaAlloc,
    pub(crate) sh_dn_w: ArenaAlloc,
    pub(crate) sh_dn_s: ArenaAlloc,
    pub(crate) sh_gate_w: ArenaAlloc,
    pub(crate) has_shared: bool,
    pub(crate) has_shared_gate: bool,
    pub(crate) router_w: ArenaAlloc,
    pub(crate) router_bias: ArenaAlloc,
    pub(crate) has_router_bias: bool,
    pub(crate) hot_gu_qw: ArenaAlloc,
    pub(crate) hot_gu_sc: ArenaAlloc,
    pub(crate) hot_gu_gs: ArenaAlloc,
    pub(crate) hot_dn_qw: ArenaAlloc,
    pub(crate) hot_dn_sc: ArenaAlloc,
    pub(crate) hot_dn_gs: ArenaAlloc,
}

#[inline]
fn has_proj(loader: &SafetensorsLoader, prefix: &str) -> bool {
    loader.has(&format!("{prefix}.weight"))
        || loader.has(&format!("{prefix}.qweight"))
        || loader.has(&format!("{prefix}.weight_packed"))
}

#[expect(
    clippy::too_many_arguments,
    reason = "pass-1 weight arena reservation takes per-layer manifest geometry and expert payload sizes"
)]
pub(crate) fn reserve_layer(
    weight_arena: &mut DeviceArena,
    manifest: &HfDirManifest,
    loader: &SafetensorsLoader,
    l: usize,
    lcap: usize,
    gu_qw_b: usize,
    gu_sc_b: usize,
    dn_qw_b: usize,
    dn_sc_b: usize,
    gu_is_nvfp4: bool,
    dn_is_nvfp4: bool,
) -> Result<LayerReserve, EngineError> {
    let cfg = &manifest.config;
    let hidden = cfg.hidden_size as usize;
    let is_gdn = cfg.is_gdn_layer(l as u32);
    let lp = format!("{}{l}", manifest.layer_prefix);

    let dhc_meta = manifest.layer_dhc.get(l).copied().flatten();
    let norm_len = if dhc_meta.is_some() {
        4 * hidden
    } else {
        hidden
    };
    let attn_norm = weight_arena.reserve(norm_len * 4)?;
    let mlp_norm = weight_arena.reserve(norm_len * 4)?;
    let attn_hc = weight_arena.reserve(24 * 4)?;
    let mlp_hc = weight_arena.reserve(24 * 4)?;
    let (attn_dhc, mlp_dhc) = if let Some(dm) = dhc_meta {
        (
            reserve_dhc(weight_arena, dm, hidden)?,
            reserve_dhc(weight_arena, dm, hidden)?,
        )
    } else {
        (DhcAllocs::default(), DhcAllocs::default())
    };

    let z = ZERO_ALLOC;
    let mut r = LayerReserve {
        attn_norm,
        mlp_norm,
        attn_hc,
        mlp_hc,
        attn_dhc,
        mlp_dhc,
        gdn_qkv_w: z,
        gdn_qkv_s: z,
        gdn_qkv_w_bytes: 0,
        gdn_qkv_s_bytes: 0,
        gdn_z_w_bytes: 0,
        gdn_z_s_bytes: 0,
        gdn_a_w: z,
        gdn_b_w: z,
        gdn_conv_w: z,
        gdn_a_log: z,
        gdn_dt_bias: z,
        gdn_norm_w: z,
        gdn_out_w: z,
        gdn_out_s: z,
        qkv_w: z,
        qkv_s: z,
        qkv_w_bytes: 0,
        qkv_s_bytes: 0,
        qsa_gate_concat: false,
        qsa_idx_concat: false,
        has_attn_gate: false,
        has_qsa_idx: false,
        gate_w: z,
        gate_s: z,
        gate_w_bytes: 0,
        gate_s_bytes: 0,
        has_q_norm: false,
        has_k_norm: false,
        q_norm: z,
        k_norm: z,
        o_w: z,
        o_s: z,
        idx_qk_w: z,
        idx_qk_s: z,
        idx_qk_w_bytes: 0,
        idx_qk_s_bytes: 0,
        idx_q_norm: z,
        idx_k_norm: z,
        idx_wt: z,
        sh_gu_w: z,
        sh_gu_s: z,
        sh_gu_gs: z,
        sh_dn_w: z,
        sh_dn_s: z,
        sh_gate_w: z,
        has_shared: false,
        has_shared_gate: false,
        router_w: z,
        router_bias: z,
        has_router_bias: false,
        hot_gu_qw: z,
        hot_gu_sc: z,
        hot_gu_gs: z,
        hot_dn_qw: z,
        hot_dn_sc: z,
        hot_dn_gs: z,
    };

    if is_gdn {
        let gdn_qkv_dim = cfg.gdn_qkv_dim() as usize;
        let gdn_v_dim = cfg.gdn_v_dim() as usize;
        let gdn_vh = cfg.gdn_num_v_heads as usize;
        let gdn_hd = cfg.gdn_head_dim as usize;
        let gdn_conv_k = cfg.gdn_conv_k as usize;

        let qkv_p = format!("{lp}.linear_attn.in_proj_qkv");
        let qkv_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(
            loader,
            &qkv_p,
            TensorDType::W4A16G128,
        ))?;
        r.gdn_qkv_w_bytes = qkv_q.qweight_bytes(gdn_qkv_dim, hidden);
        r.gdn_qkv_s_bytes = qkv_q.scale_bytes(gdn_qkv_dim, hidden);

        let z_p = format!("{lp}.linear_attn.in_proj_z");
        if has_proj(loader, &z_p) {
            let z_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                loader,
                &z_p,
                TensorDType::W4A16G128,
            ))?;
            r.gdn_z_w_bytes = z_q.qweight_bytes(gdn_v_dim, hidden);
            r.gdn_z_s_bytes = z_q.scale_bytes(gdn_v_dim, hidden);
        }
        r.gdn_qkv_w = weight_arena.reserve(r.gdn_qkv_w_bytes + r.gdn_z_w_bytes)?;
        r.gdn_qkv_s = weight_arena.reserve(r.gdn_qkv_s_bytes + r.gdn_z_s_bytes)?;
        r.gdn_a_w = weight_arena.reserve(gdn_vh * hidden * 2)?;
        r.gdn_b_w = weight_arena.reserve(gdn_vh * hidden * 2)?;
        r.gdn_conv_w = weight_arena.reserve(gdn_conv_k * gdn_qkv_dim * 4)?;
        r.gdn_a_log = weight_arena.reserve(gdn_vh * 4)?;
        r.gdn_dt_bias = weight_arena.reserve(gdn_vh * 4)?;
        r.gdn_norm_w = weight_arena.reserve(gdn_hd * 4)?;

        let out_p = format!("{lp}.linear_attn.out_proj");
        let out_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(
            loader,
            &out_p,
            TensorDType::W4A16G128,
        ))?;
        r.gdn_out_w = weight_arena.reserve(out_q.qweight_bytes(hidden, gdn_v_dim))?;
        r.gdn_out_s = weight_arena.reserve(out_q.scale_bytes(hidden, gdn_v_dim))?;
    } else {
        let q_dim = (cfg.num_attention_heads * cfg.head_dim) as usize;
        let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as usize;
        let qkv_dim = q_dim + 2 * kv_dim;
        let q_p = format!("{lp}.self_attn.q_proj");
        let k_p = format!("{lp}.self_attn.k_proj");
        let v_p = format!("{lp}.self_attn.v_proj");
        let qkv_dt = probe_qkv_dtype(loader, &q_p, &k_p, &v_p, TensorDType::W4A16G128);
        let qkv_q = WeightQuant::from_tensor_dtype(qkv_dt)?;
        let qkv_is_w4 = qkv_dt == TensorDType::W4A16G128;
        r.qkv_w_bytes = qkv_q.qweight_bytes(qkv_dim, hidden);
        r.qkv_s_bytes = qkv_q.scale_bytes(qkv_dim, hidden);
        let (mut cw, mut cs) = (r.qkv_w_bytes, r.qkv_s_bytes);

        r.has_attn_gate = cfg.attn_gate_type != xedeek_core::AttnGateType::None;
        if r.has_attn_gate {
            let gate_dt = probe_linear_dtype(loader, &q_p, TensorDType::W4A16G128);
            let gate_q = WeightQuant::from_tensor_dtype(gate_dt)?;
            r.gate_w_bytes = gate_q.qweight_bytes(q_dim, hidden);
            r.gate_s_bytes = gate_q.scale_bytes(q_dim, hidden);
            if qkv_is_w4 && gate_dt == qkv_dt {
                r.qsa_gate_concat = true;
                cw += r.gate_w_bytes;
                cs += r.gate_s_bytes;
            } else {
                r.gate_w = weight_arena.reserve(r.gate_w_bytes)?;
                r.gate_s = weight_arena.reserve(r.gate_s_bytes)?;
            }
        }

        let idx_p = format!("{lp}.self_attn.indexer.index_qk_proj");
        if cfg.qsa_indexer_heads > 0 && has_proj(loader, &idx_p) {
            r.has_qsa_idx = true;
            let idx_rows =
                ((cfg.qsa_indexer_heads as usize) + 1) * (cfg.qsa_indexer_head_dim as usize);
            let idx_dt = probe_linear_dtype(loader, &idx_p, TensorDType::W4A16G128);
            let idx_q = WeightQuant::from_tensor_dtype(idx_dt)?;
            r.idx_qk_w_bytes = idx_q.qweight_bytes(idx_rows, hidden);
            r.idx_qk_s_bytes = idx_q.scale_bytes(idx_rows, hidden);
            if qkv_is_w4 && idx_dt == qkv_dt && (!r.has_attn_gate || r.qsa_gate_concat) {
                r.qsa_idx_concat = true;
                cw += r.idx_qk_w_bytes;
                cs += r.idx_qk_s_bytes;
            } else {
                r.idx_qk_w = weight_arena.reserve(r.idx_qk_w_bytes)?;
                r.idx_qk_s = weight_arena.reserve(r.idx_qk_s_bytes)?;
            }
            let ihd = cfg.qsa_indexer_head_dim as usize;
            r.idx_q_norm = weight_arena.reserve(ihd * 4)?;
            r.idx_k_norm = weight_arena.reserve(ihd * 4)?;
            r.idx_wt = weight_arena.reserve((cfg.qsa_indexer_heads as usize) * 4)?;
        }
        r.qkv_w = weight_arena.reserve(cw)?;
        r.qkv_s = weight_arena.reserve(cs)?;

        if loader.has(&format!("{lp}.self_attn.q_norm.weight")) {
            r.has_q_norm = true;
            r.q_norm = weight_arena.reserve((cfg.head_dim as usize) * 4)?;
        }
        if loader.has(&format!("{lp}.self_attn.k_norm.weight")) {
            r.has_k_norm = true;
            r.k_norm = weight_arena.reserve((cfg.head_dim as usize) * 4)?;
        }
        let o_p = format!("{lp}.self_attn.o_proj");
        let o_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(
            loader,
            &o_p,
            TensorDType::W4A16G128,
        ))?;
        r.o_w = weight_arena.reserve(o_q.qweight_bytes(hidden, q_dim))?;
        r.o_s = weight_arena.reserve(o_q.scale_bytes(hidden, q_dim))?;
    }

    let sh_g_p = format!("{lp}.mlp.shared_expert.gate_proj");
    let sh_u_p = format!("{lp}.mlp.shared_expert.up_proj");
    let sh_d_p = format!("{lp}.mlp.shared_expert.down_proj");
    if has_proj(loader, &sh_g_p) && has_proj(loader, &sh_u_p) {
        let sh_inter = cfg.shared_inter.max(128) as usize;
        r.has_shared = true;
        let gu_dt = probe_gate_up_dtype(loader, &sh_g_p, &sh_u_p, TensorDType::W4A16G128);
        let gu_q = WeightQuant::from_tensor_dtype(gu_dt)?;
        r.sh_gu_w = weight_arena.reserve(gu_q.qweight_bytes(2 * sh_inter, hidden))?;
        r.sh_gu_s = weight_arena.reserve(gu_q.scale_bytes(2 * sh_inter, hidden))?;
        if gu_dt == TensorDType::Nvfp4G16 {
            r.sh_gu_gs = weight_arena.reserve(8)?;
        }
        let dn_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(
            loader,
            &sh_d_p,
            TensorDType::W4A16G128,
        ))?;
        r.sh_dn_w = weight_arena.reserve(dn_q.qweight_bytes(hidden, sh_inter))?;
        r.sh_dn_s = weight_arena.reserve(dn_q.scale_bytes(hidden, sh_inter))?;
        if loader.has(&format!("{lp}.mlp.shared_expert_gate.weight")) {
            r.has_shared_gate = true;
            r.sh_gate_w = weight_arena.reserve(hidden * 2)?;
        }
    }

    r.router_w = weight_arena.reserve((cfg.num_experts as usize) * hidden * 2)?;
    if loader.has(&format!("{lp}.mlp.gate.e_score_correction_bias")) {
        r.has_router_bias = true;
        r.router_bias = weight_arena.reserve((cfg.num_experts as usize) * 4)?;
    }

    if lcap > 0 {
        r.hot_gu_qw = weight_arena.reserve(lcap * gu_qw_b)?;
        r.hot_gu_sc = weight_arena.reserve(lcap * gu_sc_b)?;
        if gu_is_nvfp4 {
            r.hot_gu_gs = weight_arena.reserve(lcap * 8)?;
        }
        r.hot_dn_qw = weight_arena.reserve(lcap * dn_qw_b)?;
        r.hot_dn_sc = weight_arena.reserve(lcap * dn_sc_b)?;
        if dn_is_nvfp4 {
            r.hot_dn_gs = weight_arena.reserve(lcap * 4)?;
        }
    }
    Ok(r)
}
