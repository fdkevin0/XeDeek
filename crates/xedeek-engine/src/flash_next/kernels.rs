//! Flash-Next QSA input-projection dispatch helpers.

use xedeek_l0::{
    ComputeSink, DevBufMut, DevBufRef, DeviceArena, ImmediateList, KernelCatalog, L0Result,
    TypedResidual, W4a16Kernels,
};

use crate::causal_target::DevSlice;
use crate::flash_next::model_types::QsaLayerDeviceWeights;
use crate::linear_dispatch::{
    dispatch_qkv_nvfp4, dispatch_qkv_nvfp4_arena, LinearWeightRef, WeightQuant,
};

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors optional Flash-Next QSA gate and indexer tail projections"
)]
fn dispatch_qsa_tail<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    weight_arena: &DeviceArena,
    qsa: &QsaLayerDeviceWeights,
    x: DevBufRef<'_, u16>,
    y_gate: Option<DevBufMut<'_, u16>>,
    y_idx: Option<DevBufMut<'_, u16>>,
    [m, qd, id, h]: [i32; 4],
) -> L0Result<()> {
    if !qsa.gate_concat {
        if let Some(yg) = y_gate {
            LinearWeightRef::from_slices(
                qsa.gate_quant,
                weight_arena,
                qsa.gate_w,
                qsa.gate_s,
                qsa.gate_gs.0,
                qd,
                h,
            )?
            .dispatch(cat, sink, x, yg, TypedResidual::None, m)?;
        }
    }
    if !qsa.idx_concat {
        if let Some(yi) = y_idx {
            LinearWeightRef::from_slices(
                qsa.idx_qk_quant,
                weight_arena,
                qsa.idx_qk_w,
                qsa.idx_qk_s,
                qsa.idx_qk_gs.0,
                id,
                h,
            )?
            .dispatch(cat, sink, x, yi, TypedResidual::None, m)?;
        }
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
    weight_arena: &DeviceArena,
    qsa: &QsaLayerDeviceWeights,
    x: DevBufRef<'_, u16>,
    y_qkv: DevBufMut<'_, u16>,
    y_gate: Option<DevBufMut<'_, u16>>,
    y_idx: Option<DevBufMut<'_, u16>>,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    idx_dim: i32,
    h: i32,
) -> L0Result<()> {
    let qkv_dim = q_dim + 2 * kv_dim;
    match qsa.qkv_quant {
        WeightQuant::W4A16G128 => {
            let (y1, n1) = match (qsa.gate_concat, y_gate.as_ref()) {
                (true, Some(yg)) => (yg.device_addr(), q_dim),
                _ => (0, 0),
            };
            let (y2, n2) = match (qsa.idx_concat, y_idx.as_ref()) {
                (true, Some(yi)) => (yi.device_addr(), idx_dim),
                _ => (0, 0),
            };
            W4a16Kernels::new(cat).w4a16_linear_split(
                sink,
                &xedeek_l0::W4a16LinearSplitArgs {
                    x: x.device_addr(),
                    qweight: qsa.qkv_w.addr,
                    scales: qsa.qkv_s.addr,
                    y0: y_qkv.device_addr(),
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
                x.device_addr(),
                qsa.qkv_w.addr,
                qsa.qkv_s.addr,
                gs,
                y_qkv.device_addr(),
                m,
                q_dim,
                kv_dim,
                h,
            )?;
        }
        WeightQuant::F16 | WeightQuant::Q8G128 | WeightQuant::W4A16G32Asym => {
            LinearWeightRef::from_slices(
                qsa.qkv_quant,
                weight_arena,
                qsa.qkv_w,
                qsa.qkv_s,
                qsa.qkv_gs[0].0,
                qkv_dim,
                h,
            )?
            .dispatch(cat, sink, x, y_qkv, TypedResidual::None, m)?;
        }
    }
    dispatch_qsa_tail(
        cat,
        sink,
        weight_arena,
        qsa,
        x,
        y_gate,
        y_idx,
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
    weight_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
    list: &mut ImmediateList,
    qsa: &QsaLayerDeviceWeights,
    d_x: DevSlice,
    d_qkv: DevSlice,
    planar: Option<DevSlice>,
    d_gate: Option<DevSlice>,
    d_idx: Option<DevSlice>,
    m: i32,
    q_dim: i32,
    kv_dim: i32,
    idx_dim: i32,
    h: i32,
) -> L0Result<()> {
    let (m_u, qkv_u, q_u, id_u, h_u) = (
        m as usize,
        (q_dim + 2 * kv_dim) as usize,
        q_dim as usize,
        idx_dim as usize,
        h as usize,
    );
    if qsa.qkv_quant == WeightQuant::Nvfp4G16 {
        let gs = qsa.qkv_gs.map(|g| g.0);
        dispatch_qkv_nvfp4_arena(
            cat,
            ws_arena,
            list,
            d_x.addr,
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
        let mut scope = ws_arena.disjoint_scope();
        let x = d_x.borrow_ref::<u16>(&mut scope, m_u * h_u)?;
        let y_gate = d_gate
            .map(|s| s.borrow_mut::<u16>(&mut scope, m_u * q_u))
            .transpose()?;
        let y_idx = d_idx
            .map(|s| s.borrow_mut::<u16>(&mut scope, m_u * id_u))
            .transpose()?;
        return dispatch_qsa_tail(
            cat,
            list,
            weight_arena,
            qsa,
            x,
            y_gate,
            y_idx,
            [m, q_dim, idx_dim, h],
        );
    }
    let mut scope = ws_arena.disjoint_scope();
    let x = d_x.borrow_ref::<u16>(&mut scope, m_u * h_u)?;
    let y_qkv = d_qkv.borrow_mut::<u16>(&mut scope, m_u * qkv_u)?;
    let y_gate = d_gate
        .map(|s| s.borrow_mut::<u16>(&mut scope, m_u * q_u))
        .transpose()?;
    let y_idx = d_idx
        .map(|s| s.borrow_mut::<u16>(&mut scope, m_u * id_u))
        .transpose()?;
    dispatch_qsa_qkv_gate_idx(
        cat,
        list,
        weight_arena,
        qsa,
        x,
        y_qkv,
        y_gate,
        y_idx,
        m,
        q_dim,
        kv_dim,
        idx_dim,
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
