//! Parallel Safetensors MoE expert bank loaders and contiguous bank assemblers.

use rayon::prelude::*;
use xedeek_core::quant::nvfp4::{interleave_nvfp4_gate_up, Nvfp4G16Spec};
use xedeek_core::TensorDType;

use crate::load_types::PackedExpertBank;
use crate::mone::{resolve_mone_safetensors_expert_indices, MoneLayerMap};
use crate::prequant::{
    load_nvfp4_matrix, load_prequant_matrix, loader_has_nvfp4, loader_has_prequant, MoeQuantMode,
};
use crate::quant_ext::{interleave_w3a16_gate_up, interleave_w4a16_gate_up};
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

pub(crate) fn par_collect_experts<T: Send>(
    num_experts: usize,
    f: impl Fn(usize) -> Result<T, HfError> + Sync + Send,
) -> Result<Vec<T>, HfError> {
    (0..num_experts).into_par_iter().map(f).collect()
}

/// Loads and repacks all `num_experts` pre-quantized routed MoE experts for one layer in parallel via `rayon`.
#[expect(
    clippy::too_many_arguments,
    reason = "public MoE expert loader signature used by downstream engine loaders"
)]
pub fn load_moe_experts_layer(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    moe_quant: MoeQuantMode,
    fp8_block: (usize, usize),
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    load_moe_experts_layer_with_mone(
        loader,
        layer_prefix,
        layer,
        num_experts,
        moe_inter,
        hidden,
        moe_quant,
        fp8_block,
        None,
    )
}

/// Loads and repacks all retained routed MoE experts for one layer (honoring optional `MoNE`
/// sparse retained-expert mapping for both compact left-shifted `0..R` and original-indexed layouts).
#[expect(
    clippy::too_many_arguments,
    reason = "public MoNE-aware MoE expert loader signature matching load_moe_experts_layer"
)]
pub fn load_moe_experts_layer_with_mone(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    moe_quant: MoeQuantMode,
    _fp8_block: (usize, usize),
    mone: Option<&MoneLayerMap>,
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let base = format!("{layer_prefix}{layer}.mlp.experts");
    let unsupported = |prefix: &str| {
        HfError::UnsupportedDtype(format!(
            "Safetensors MoE expert {prefix} requires pre-quantized NVFP4, AutoRound, or compressed-tensors weights; online lossy W4/W3 quantization is not supported"
        ))
    };
    let st_indices = resolve_mone_safetensors_expert_indices(loader, &base, num_experts, mone);
    let bank_e = st_indices.len();
    let first_e = st_indices.first().copied().unwrap_or(0);

    let gu_bank = if loader_has_nvfp4(loader, &format!("{base}.{first_e}.gate_proj")) {
        let parts = par_collect_experts(bank_e, |c| {
            let e = st_indices[c];
            let g = load_nvfp4_matrix(loader, &format!("{base}.{e}.gate_proj"))?;
            let u = load_nvfp4_matrix(loader, &format!("{base}.{e}.up_proj"))?;
            let (qw, sc) = interleave_nvfp4_gate_up(&g.qw, &g.sc, &u.qw, &u.sc, moe_inter, hidden)?;
            Ok((qw, sc, vec![g.global_scale, u.global_scale]))
        })?;
        assemble_expert_bank_nvfp4(parts, bank_e, 2 * moe_inter, hidden)
    } else {
        let gu_dt = moe_quant.gate_up_dtype();
        let parts = par_collect_experts(bank_e, |c| {
            let e = st_indices[c];
            let (gp, up) = (
                format!("{base}.{e}.gate_proj"),
                format!("{base}.{e}.up_proj"),
            );
            if !loader_has_prequant(loader, &gp) || !loader_has_prequant(loader, &up) {
                return Err(unsupported(&gp));
            }
            let (gm, um) = (
                load_prequant_matrix(loader, &gp, gu_dt)?,
                load_prequant_matrix(loader, &up, gu_dt)?,
            );
            match gu_dt {
                TensorDType::W4A16G128 => {
                    interleave_w4a16_gate_up(&gm.qw, &gm.sc, &um.qw, &um.sc, moe_inter, hidden)
                }
                TensorDType::W3A16G64 => {
                    interleave_w3a16_gate_up(&gm.qw, &gm.sc, &um.qw, &um.sc, moe_inter, hidden)
                }
                other => Err(HfError::UnsupportedDtype(format!(
                    "unsupported MoE gate_up dtype {other:?}"
                ))),
            }
        })?;
        assemble_expert_bank_w4_or_w3(parts, bank_e, 2 * moe_inter, hidden, gu_dt)
    };

    let dn_bank = load_single_moe_proj_bank(
        loader,
        &base,
        "down_proj",
        &st_indices,
        hidden,
        moe_inter,
        moe_quant.down_dtype(),
    )?;

    Ok((gu_bank, dn_bank))
}

fn load_single_moe_proj_bank(
    loader: &SafetensorsLoader,
    base: &str,
    proj_name: &str,
    st_indices: &[usize],
    rows_per_expert: usize,
    cols: usize,
    prequant_dtype: TensorDType,
) -> Result<PackedExpertBank, HfError> {
    let bank_e = st_indices.len();
    let first_e = st_indices.first().copied().unwrap_or(0);
    if loader_has_nvfp4(loader, &format!("{base}.{first_e}.{proj_name}")) {
        let parts = par_collect_experts(bank_e, |c| {
            let e = st_indices[c];
            let m = load_nvfp4_matrix(loader, &format!("{base}.{e}.{proj_name}"))?;
            Ok((m.qw, m.sc, vec![m.global_scale]))
        })?;
        Ok(assemble_expert_bank_nvfp4(
            parts,
            bank_e,
            rows_per_expert,
            cols,
        ))
    } else {
        let parts = par_collect_experts(bank_e, |c| {
            let e = st_indices[c];
            let p = format!("{base}.{e}.{proj_name}");
            if !loader_has_prequant(loader, &p) {
                return Err(HfError::UnsupportedDtype(format!(
                    "Safetensors MoE expert {p} requires pre-quantized NVFP4, AutoRound, or compressed-tensors weights; online lossy W4/W3 quantization is not supported"
                )));
            }
            let m = load_prequant_matrix(loader, &p, prequant_dtype)?;
            Ok((m.qw, m.sc))
        })?;
        Ok(assemble_expert_bank_w4_or_w3(
            parts,
            bank_e,
            rows_per_expert,
            cols,
            prequant_dtype,
        ))
    }
}

/// Loads single-projection `ReLU^2` MoE routed experts (`up_proj` + `down_proj`, NO `gate_proj`)
/// for one `nemotron_h` Safetensors layer into `(up_bank, down_bank)`.
#[expect(
    clippy::too_many_arguments,
    reason = "public single-projection ReLU^2 MoE loader matching load_moe_experts_layer"
)]
pub fn load_relu2_moe_experts_layer(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    moe_quant: MoeQuantMode,
    _fp8_block: (usize, usize),
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let mixer_base = format!("{layer_prefix}{layer}.mixer.experts");
    let base = if loader_has_nvfp4(loader, &format!("{mixer_base}.0.up_proj"))
        || loader_has_prequant(loader, &format!("{mixer_base}.0.up_proj"))
    {
        mixer_base
    } else {
        format!("{layer_prefix}{layer}.mlp.experts")
    };
    let st_indices: Vec<usize> = (0..num_experts).collect();
    let up_bank = load_single_moe_proj_bank(
        loader,
        &base,
        "up_proj",
        &st_indices,
        moe_inter,
        hidden,
        moe_quant.gate_up_dtype(),
    )?;
    let dn_bank = load_single_moe_proj_bank(
        loader,
        &base,
        "down_proj",
        &st_indices,
        hidden,
        moe_inter,
        moe_quant.down_dtype(),
    )?;
    Ok((up_bank, dn_bank))
}

pub(crate) fn assemble_expert_bank_nvfp4(
    parts: Vec<(Vec<u32>, Vec<u8>, Vec<f32>)>,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
) -> PackedExpertBank {
    let mut qw =
        Vec::with_capacity(num_experts * Nvfp4G16Spec::qweight_u32_count(rows_per_expert, cols));
    let mut sc =
        Vec::with_capacity(num_experts * Nvfp4G16Spec::scale_u8_count(rows_per_expert, cols));
    let mut global_scales = Vec::with_capacity(parts.iter().map(|(_, _, g)| g.len()).sum());
    for (q, s, g) in parts {
        qw.extend_from_slice(&q);
        sc.extend_from_slice(&s);
        global_scales.extend_from_slice(&g);
    }
    PackedExpertBank::Nvfp4 {
        num_experts,
        rows_per_expert,
        cols,
        qw,
        sc,
        global_scales,
    }
}

pub(crate) fn concat_u32_and<S: Copy>(parts: Vec<(Vec<u32>, Vec<S>)>) -> (Vec<u32>, Vec<S>) {
    let mut qw = Vec::with_capacity(parts.iter().map(|(q, _)| q.len()).sum());
    let mut sc = Vec::with_capacity(parts.iter().map(|(_, s)| s.len()).sum());
    for (q, s) in parts {
        qw.extend_from_slice(&q);
        sc.extend_from_slice(&s);
    }
    (qw, sc)
}

fn assemble_expert_bank_w4_or_w3(
    parts: Vec<(Vec<u32>, Vec<u16>)>,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    dtype: TensorDType,
) -> PackedExpertBank {
    let (qw, sc) = concat_u32_and(parts);
    match dtype {
        TensorDType::W3A16G64 => PackedExpertBank::W3a16 {
            num_experts,
            rows_per_expert,
            cols,
            qw,
            sc,
        },
        _ => PackedExpertBank::W4a16 {
            num_experts,
            rows_per_expert,
            cols,
            qw,
            sc,
        },
    }
}
