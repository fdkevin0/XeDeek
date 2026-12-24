//! Flash-Next QSA input-projection dispatch helpers.

use xedeek_l0::{ComputeSink, DeviceArena, ImmediateList, KernelCatalog, L0Result, W4a16Kernels};

use crate::causal_target::DevSlice;
use crate::flash_next::model_types::QsaLayerDeviceWeights;
use crate::linear_dispatch::{
    dispatch_linear_f16, dispatch_qkv_nvfp4, dispatch_qkv_nvfp4_arena, WeightQuant,
};

fn dispatch_qsa_tail<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    qsa: &QsaLayerDeviceWeights,
    x: u64,
    [yg, yi]: [u64; 2],
    [hg, hi]: [bool; 2],
    [m, qd, id, h]: [i32; 4],
) -> L0Result<()> {
    if hg && !qsa.gate_concat {
        dispatch_linear_f16(
            cat,
            sink,
            qsa.gate_quant,
            x,
            qsa.gate_w.addr,
            qsa.gate_s.addr,
            qsa.gate_gs.0,
            yg,
            m,
            qd,
            h,
        )?;
    }
    if hi && !qsa.idx_concat {
        dispatch_linear_f16(
            cat,
            sink,
            qsa.idx_qk_quant,
            x,
            qsa.idx_qk_w.addr,
            qsa.idx_qk_s.addr,
            qsa.idx_qk_gs.0,
            yi,
            m,
            id,
            h,
        )?;
    }
    Ok(())
}

/// Dispatches Flash-Next QSA input projections (`qkv`, optional `attn_gate`, optional `idx_qk`).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat Flash-Next QSA input projection operands"
)]
pub(crate) fn dispatch_qsa_qkv_gate_idx<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    qsa: &QsaLayerDeviceWeights,
    x: u64,
    y_qkv: u64,
    y_gate: u64,
    y_idx: u64,
    has_gate: bool,
    has_idx: bool,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    idx_dim: i32,
    h: i32,
) -> L0Result<()> {
    let qkv_dim = q_dim + 2 * kv_dim;
    match qsa.qkv_quant {
        WeightQuant::W4A16G128 => {
            let (y1, n1) = if qsa.gate_concat && has_gate {
                (y_gate, q_dim)
            } else {
                (0, 0)
            };
            let (y2, n2) = if qsa.idx_concat && has_idx {
                (y_idx, idx_dim)
            } else {
                (0, 0)
            };
            W4a16Kernels::new(cat).w4a16_linear_split(
                sink,
                &xedeek_l0::W4a16LinearSplitArgs {
                    x,
                    qweight: qsa.qkv_w.addr,
                    scales: qsa.qkv_s.addr,
                    y0: y_qkv,
                    n0: qkv_dim,
                    y1,
                    n1,
                    y2,
                    n2,
                    m,
                    k: h,
                },
                None,
                &[],
            )?;
        }
        WeightQuant::Nvfp4G16 => {
            let gs = qsa.qkv_gs.map(|g| g.0);
            dispatch_qkv_nvfp4(
                cat,
                sink,
                x,
                qsa.qkv_w.addr,
                qsa.qkv_s.addr,
                gs,
                y_qkv,
                m,
                q_dim,
                kv_dim,
                h,
            )?;
        }
        WeightQuant::F16 | WeightQuant::Q8G128 | WeightQuant::W4A16G32Asym => {
            dispatch_linear_f16(
                cat,
                sink,
                qsa.qkv_quant,
                x,
                qsa.qkv_w.addr,
                qsa.qkv_s.addr,
                qsa.qkv_gs[0].0,
                y_qkv,
                m,
                qkv_dim,
                h,
            )?;
        }
    }
    dispatch_qsa_tail(
        cat,
        sink,
        qsa,
        x,
        [y_gate, y_idx],
        [has_gate, has_idx],
        [m, q_dim, idx_dim, h],
    )
}

/// Arena-aware prefill variant of [`dispatch_qsa_qkv_gate_idx`].
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat Flash-Next QSA prefill input projection operands"
)]
pub(crate) fn dispatch_qsa_qkv_gate_idx_arena(
    cat: &KernelCatalog,
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    qsa: &QsaLayerDeviceWeights,
    x: u64,
    d_qkv: DevSlice,
    planar: Option<DevSlice>,
    y_gate: u64,
    y_idx: u64,
    has_gate: bool,
    has_idx: bool,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    idx_dim: i32,
    h: i32,
) -> L0Result<()> {
    if qsa.qkv_quant == WeightQuant::Nvfp4G16 {
        let gs = qsa.qkv_gs.map(|g| g.0);
        dispatch_qkv_nvfp4_arena(
            cat,
            arena,
            list,
            x,
            qsa.qkv_w.addr,
            qsa.qkv_s.addr,
            gs,
            d_qkv,
            planar,
            m,
            q_dim,
            kv_dim,
            h,
        )?;
        return dispatch_qsa_tail(
            cat,
            list,
            qsa,
            x,
            [y_gate, y_idx],
            [has_gate, has_idx],
            [m, q_dim, idx_dim, h],
        );
    }
    dispatch_qsa_qkv_gate_idx(
        cat, list, qsa, x, d_qkv.addr, y_gate, y_idx, has_gate, has_idx, m, q_dim, kv_dim, idx_dim,
        h,
    )
}

#[cfg(test)]
mod tests {
    use crate::causal_target::qkv_scales_equal;
    use crate::flash_next::model_types::{
        GdnLayerDeviceWeights, GlobalScale, LayerDeviceWeights, QsaLayerDeviceWeights,
        SharedExpertWeights,
    };
    use crate::linear_dispatch::WeightQuant;

    #[test]
    fn mixed_layer_quant_defaults_and_selection() {
        let gdn = GdnLayerDeviceWeights::default();
        let qsa = QsaLayerDeviceWeights::default();
        let shared = SharedExpertWeights::default();
        let one = 1.0f32.to_bits();
        assert_eq!(gdn.qkv.quant, WeightQuant::W4A16G128);
        assert_eq!(gdn.qkv.global_scale.to_bits(), one);
        assert!(gdn.z.is_none());
        assert_eq!(gdn.out.global_scale.to_bits(), one);
        assert_eq!(qsa.qkv_quant, WeightQuant::W4A16G128);
        assert_eq!(qsa.qkv_gs.map(|g| g.0), [1.0, 1.0, 1.0]);
        assert_eq!(qsa.gate_quant, WeightQuant::W4A16G128);
        assert_eq!(qsa.gate_gs.0.to_bits(), one);
        assert_eq!(qsa.o_proj.global_scale.to_bits(), one);
        assert_eq!(shared.gu_quant, WeightQuant::W4A16G128);
        assert_eq!(shared.dn.global_scale.to_bits(), one);

        let nv_qsa = QsaLayerDeviceWeights {
            qkv_quant: WeightQuant::Nvfp4G16,
            qkv_gs: [0.25, 0.5, 0.75].map(GlobalScale),
            ..QsaLayerDeviceWeights::default()
        };
        let nv_shared = SharedExpertWeights {
            gu_quant: WeightQuant::Nvfp4G16,
            ..SharedExpertWeights::default()
        };
        let mut nv = LayerDeviceWeights::new_qsa(nv_qsa);
        nv.shared_expert = Some(nv_shared);
        assert!(nv.gdn().is_none());
        let nv_q = nv.qsa().expect("QSA variant");
        assert_ne!(nv_q.qkv_quant, qsa.qkv_quant);
        assert!(!qkv_scales_equal(nv_q.qkv_gs.map(|g| g.0)));
        assert_eq!(
            nv.shared_expert.as_ref().map(|s| s.gu_quant),
            Some(WeightQuant::Nvfp4G16)
        );
    }
}
