//! CPU `SpinPool` cold-expert evaluation for `M=2..8` speculative target verification.

use xedeek_cpu_moe::{CpuExpertBatchGroup, CpuExpertView, CpuMoeEngine, MoeWeightFormat};

use crate::causal_target::{eval_cold_nvfp4_experts_f16, ExpertQuant, Nvfp4ColdExpertGroup};
use crate::flash_next::model_types::{HostLayerColdExperts, LoadedModel};
use crate::flash_next::moe_packs::MAX_ROUTED_EXPERTS_CAP;
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::EngineError;

pub(crate) const MAX_COLD_GROUPS: usize = MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP;

const EMPTY_BATCH_GROUP: CpuExpertBatchGroup<'static> = CpuExpertBatchGroup {
    expert: CpuExpertView {
        gate_up_qw: &[],
        gate_up_sc: &[],
        down_qw: &[],
        down_sc: &[],
    },
    num_tokens: 0,
    token_indices: [0; 8],
    route_weights: [0.0; 8],
};

/// Evaluates cold experts in `cold_eids[..n_cold]` on the CPU `SpinPool` into `model.h_y_cpu`.
pub(crate) fn run_cold_verify_assisted(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    cold_eids: &[usize],
    cold_cnts: &[usize],
) -> Result<(), EngineError> {
    let (hidden, inter) = (
        model.config.hidden_size as usize,
        model.config.moe_intermediate_size as usize,
    );
    let x_u16: &[u16] = bytemuck::cast_slice(&model.h_x_norm.as_bytes()[..m * hidden * 2]);
    let y_u16: &mut [u16] =
        bytemuck::cast_slice_mut(&mut model.h_y_cpu.as_bytes_mut()[..m * hidden * 2]);
    if model.gu_quant == ExpertQuant::Nvfp4G16 && model.dn_quant == ExpertQuant::Nvfp4G16 {
        let gu_gs = &model.layer_experts_gu_gs[layer];
        let dn_gs = &model.layer_experts_dn_gs[layer];
        let mut groups = Vec::with_capacity(cold_eids.len());
        for (i, &eu) in cold_eids.iter().enumerate() {
            let cnt = cold_cnts[i];
            let expert = model.host_layers[layer].view_nvfp4(
                eu,
                model.gu_qw_u32,
                model.gu_sc_bytes,
                model.dn_qw_u32,
                model.dn_sc_bytes,
                gu_gs[2 * eu],
                gu_gs[2 * eu + 1],
                dn_gs[eu],
            )?;
            groups.push(Nvfp4ColdExpertGroup {
                expert,
                token_indices: &model.moe_scratch.cold_tok_ids[i * 8..i * 8 + cnt],
                route_weights: &model.moe_scratch.cold_wts[i * 8..i * 8 + cnt],
            });
        }
        return eval_cold_nvfp4_experts_f16(
            x_u16,
            m,
            &groups,
            hidden,
            inter,
            model.config.swiglu_gate_cap,
            model.config.swiglu_up_cap,
            y_u16,
        );
    }
    let (Some(gu_fmt), Some(dn_fmt)) = (
        crate::causal_target::expert_quant_cpu_moe_fmt(model.gu_quant),
        crate::causal_target::expert_quant_cpu_moe_fmt(model.dn_quant),
    ) else {
        return Err(EngineError::Runtime(format!(
            "unsupported mixed NVFP4/non-NVFP4 CPU cold expert formats ({:?}, {:?})",
            model.gu_quant, model.dn_quant
        )));
    };
    let lens = (
        model.gu_qw_u32,
        model.gu_sc_bytes / 2,
        model.dn_qw_u32,
        model.dn_sc_bytes / 2,
    );
    eval_cold_positions(
        &model.host_layers[layer],
        &model.cpu_engine,
        gu_fmt,
        dn_fmt,
        lens,
        &model.moe_scratch.cold_tok_ids,
        &model.moe_scratch.cold_wts,
        cold_eids,
        cold_cnts,
        m,
        hidden,
        inter,
        x_u16,
        y_u16,
    )
}

fn eval_cold_positions(
    hl: &HostLayerColdExperts,
    eng: &CpuMoeEngine,
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    lens: (usize, usize, usize, usize),
    ctoks: &[usize],
    cwts: &[f32],
    cold_eids: &[usize],
    cold_cnts: &[usize],
    m: usize,
    hidden: usize,
    inter: usize,
    x_u16: &[u16],
    y_u16: &mut [u16],
) -> Result<(), EngineError> {
    if cold_eids.len() <= 24 {
        eval_cold_cap::<24>(
            hl, eng, gu_fmt, dn_fmt, lens, ctoks, cwts, cold_eids, cold_cnts, m, hidden, inter,
            x_u16, y_u16,
        )
    } else if cold_eids.len() <= 64 {
        eval_cold_cap::<64>(
            hl, eng, gu_fmt, dn_fmt, lens, ctoks, cwts, cold_eids, cold_cnts, m, hidden, inter,
            x_u16, y_u16,
        )
    } else {
        eval_cold_cap::<MAX_COLD_GROUPS>(
            hl, eng, gu_fmt, dn_fmt, lens, ctoks, cwts, cold_eids, cold_cnts, m, hidden, inter,
            x_u16, y_u16,
        )
    }
}

fn eval_cold_cap<const CAP: usize>(
    hl: &HostLayerColdExperts,
    eng: &CpuMoeEngine,
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    lens: (usize, usize, usize, usize),
    ctoks: &[usize],
    cwts: &[f32],
    cold_eids: &[usize],
    cold_cnts: &[usize],
    m: usize,
    hidden: usize,
    inter: usize,
    x_u16: &[u16],
    y_u16: &mut [u16],
) -> Result<(), EngineError> {
    let n_cpu = cold_eids.len();
    let mut groups = [EMPTY_BATCH_GROUP; CAP];
    for i in 0..n_cpu {
        let cnt = cold_cnts[i];
        let (mut token_indices, mut route_weights) = ([0usize; 8], [0.0f32; 8]);
        token_indices[..cnt].copy_from_slice(&ctoks[i * 8..i * 8 + cnt]);
        route_weights[..cnt].copy_from_slice(&cwts[i * 8..i * 8 + cnt]);
        groups[i] = CpuExpertBatchGroup {
            expert: hl.view(cold_eids[i], lens.0, lens.1, lens.2, lens.3)?,
            num_tokens: cnt,
            token_indices,
            route_weights,
        };
    }
    eng.eval_cold_experts_batch_f16(
        gu_fmt,
        dn_fmt,
        x_u16,
        m,
        &groups[..n_cpu],
        hidden,
        inter,
        y_u16,
    )?;
    Ok(())
}
