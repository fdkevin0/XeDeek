//! Shared MoE cold-expert host storage, format-agnostic [`ExpertBlobLayout`], PCIe swap staging,
//! and CPU/NVFP4/MXFP4 cold-expert evaluation helpers shared across all MoE runners.

mod cpu_eval;
mod storage;
mod swap;

use std::time::{Duration, Instant};

use bytemuck::{cast_slice, cast_slice_mut};
use xedeek_cpu::CpuMoeEngine;
use xedeek_gpu::{DeviceArena, Event, ImmediateList, PinnedHostBuffer};

use crate::causal_target::DevSlice;
use crate::moe::packs::MAX_ROUTED_EXPERTS_CAP;
use crate::moe::plan::ColdCpuWorkItem;
use crate::EngineError;

pub(crate) use cpu_eval::{
    eval_cold_experts_batch, eval_cold_experts_m1, ColdExpertSource, ColdMoeSpec,
    PreparedColdPrefill,
};
pub use storage::HostLayerColdExperts;
pub(crate) use storage::{ExpertBlobLayout, HostColdLayerSource, MoneLayerCold};
pub(crate) use swap::{
    populate_slot_table, stage_and_copy_expert_swap, ExpertSwapBuffers, ExpertSwapPayload,
    HotExpertSlices, INDIRECT_SLOT,
};

/// Work descriptor for unified cold-expert CPU evaluation and H2D upload.
#[derive(Clone, Copy)]
pub(crate) enum ColdEvalWork<'a> {
    M1(&'a [ColdCpuWorkItem]),
    Batch {
        m: usize,
        items: &'a [ColdCpuWorkItem],
    },
    Prefill {
        m: usize,
        items: &'a [ColdCpuWorkItem],
    },
}

/// Evaluates `work` on CPU/NVFP4/MXFP4 from `h_x` into `h_y` and enqueues H2D copy into `d_dst`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared cold-expert CPU evaluation and H2D upload primitive"
)]
pub(crate) fn run_cold_eval_upload<'a, S: ColdExpertSource<'a>>(
    cpu: &CpuMoeEngine,
    h_x: &PinnedHostBuffer,
    h_y: &mut PinnedHostBuffer,
    check_hot: Option<&Event>,
    (ws, list, d_dst): (&mut DeviceArena, &mut ImmediateList, DevSlice),
    src: &S,
    spec: ColdMoeSpec,
    work: ColdEvalWork<'a>,
) -> Result<(Duration, bool), EngineError> {
    let m = match &work {
        ColdEvalWork::M1(_) => 1,
        ColdEvalWork::Batch { m, .. } | ColdEvalWork::Prefill { m, .. } => *m,
    };
    let bytes = m * spec.hidden * 2;
    let (x, y) = (
        cast_slice(&h_x.as_bytes()[..bytes]),
        cast_slice_mut(&mut h_y.as_bytes_mut()[..bytes]),
    );
    let t0 = Instant::now();
    match work {
        ColdEvalWork::M1(items) => {
            if items.len() <= MAX_ROUTED_EXPERTS_CAP {
                let (mut eids, mut wts) = (
                    [0usize; MAX_ROUTED_EXPERTS_CAP],
                    [0.0f32; MAX_ROUTED_EXPERTS_CAP],
                );
                for (i, it) in items.iter().enumerate() {
                    eids[i] = it.expert_id;
                    wts[i] = it.route_weights[0];
                }
                eval_cold_experts_m1(
                    cpu,
                    src,
                    spec,
                    &eids[..items.len()],
                    &wts[..items.len()],
                    x,
                    y,
                )?;
            } else {
                let eids: Vec<usize> = items.iter().map(|it| it.expert_id).collect();
                let wts: Vec<f32> = items.iter().map(|it| it.route_weights[0]).collect();
                eval_cold_experts_m1(cpu, src, spec, &eids, &wts, x, y)?;
            }
        }
        ColdEvalWork::Batch { m, items } => {
            let routes = items.iter().map(|it| {
                (
                    it.expert_id,
                    it.token_indices.as_slice(),
                    it.route_weights.as_slice(),
                )
            });
            eval_cold_experts_batch(cpu, src, spec, m, routes, x, y)?;
        }
        ColdEvalWork::Prefill { m, items } => {
            let routes = items.iter().map(|it| {
                (
                    it.expert_id,
                    it.token_indices.as_slice(),
                    it.route_weights.as_slice(),
                )
            });
            if let Some(prepared) = PreparedColdPrefill::build(src, spec, routes)? {
                prepared.eval(cpu, spec, m, x, y)?;
            }
        }
    }
    let elapsed = t0.elapsed();
    let cpu_dom = check_hot
        .map(Event::is_complete)
        .transpose()?
        .unwrap_or(false);
    d_dst.copy_h2d(ws, list, h_y, 0, bytes, None, &[])?;
    Ok((elapsed, cpu_dom))
}

#[cfg(test)]
mod tests {
    use super::{
        eval_cold_experts_batch, eval_cold_experts_m1, ColdExpertSource, ColdMoeSpec,
        ExpertSwapPayload, HostColdLayerSource, HostLayerColdExperts,
    };
    use crate::causal_target::{ExpertByteLens, ExpertQuant};
    use crate::moe::plan::MAX_COLD_GROUPS;
    use crate::EngineError;
    use xedeek_cpu::{CpuExpertView, CpuIsa, CpuMoeEngine};

    struct TestCpuSource {
        gu_qw: Vec<u32>,
        gu_sc: Vec<u16>,
        dn_qw: Vec<u32>,
        dn_sc: Vec<u16>,
        lens: ExpertByteLens,
    }

    impl<'a> ColdExpertSource<'a> for &'a TestCpuSource {
        fn cpu_view(&self, eid: usize) -> Result<CpuExpertView<'a>, EngineError> {
            let (gq, gs, dq, ds) = (
                self.lens.gu_qw_u32(),
                self.lens.gu_sc_f16(),
                self.lens.dn_qw_u32(),
                self.lens.dn_sc_f16(),
            );
            Ok(CpuExpertView {
                gate_up_qw: &self.gu_qw[eid * gq..(eid + 1) * gq],
                gate_up_sc: &self.gu_sc[eid * gs..(eid + 1) * gs],
                down_qw: &self.dn_qw[eid * dq..(eid + 1) * dq],
                down_sc: &self.dn_sc[eid * ds..(eid + 1) * ds],
            })
        }
    }

    #[test]
    fn last_of_128_cold_groups_contributes_to_the_last_token() {
        let engine = CpuMoeEngine::with_isa(1, CpuIsa::Scalar);
        let q = ExpertQuant::W4A16G128;
        let lens = ExpertByteLens::compute(q, q, 128, 128);
        let spec = ColdMoeSpec {
            gu_quant: q,
            dn_quant: q,
            hidden: 128,
            inter: 128,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 0.0,
                up_cap: 0.0,
            },
        };
        // Gate/up project ones to one. Only expert 127 has a nonzero down projection.
        let mut dn_qw = vec![0x8888_8888; 128 * 2048];
        dn_qw[127 * 2048..].fill(0x9999_9999);
        let host = TestCpuSource {
            gu_qw: vec![0x9999_9999; 128 * 4096],
            gu_sc: vec![0x2000; 128 * 256],
            dn_qw,
            dn_sc: vec![0x2000; 128 * 128],
            lens,
        };
        let source = &host;
        let tokens = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut y = [0x7e00; 1024];
        eval_cold_experts_batch(
            &engine,
            &source,
            spec,
            8,
            (0..MAX_COLD_GROUPS).map(|i| (i, &tokens[i / 16..=i / 16], &[1.0][..])),
            &[0x3c00; 1024],
            &mut y,
        )
        .unwrap();
        assert_eq!(y[..896], [0; 896]);
        assert_eq!(y[896..], [0x39d9; 128]); // SiLU(1) rounded to FP16
    }

    #[test]
    fn cold_offload_runs_w4a16_g32_asym_and_nvfp4_end_to_end_zero_transpose() {
        use xedeek_core::quant::nvfp4::{interleave_nvfp4_gate_up, quantize_pack_nvfp4_g16};
        use xedeek_core::quant::w4a16_g32_asym::quantize_pack_w4a16_g32_asym;
        use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};

        let engine = CpuMoeEngine::new(2);
        let (h, i) = (64usize, 64usize);
        let x = vec![f32_to_f16_bits(0.25); h];

        // 1) W4A16_G32_ASYM (GGUF asymmetric zero-transpose cold expert path)
        let gu_src: Vec<f32> = (0..(2 * i * h))
            .map(|k| ((k % 17) as f32 - 8.0) * 0.02)
            .collect();
        let dn_src: Vec<f32> = (0..(h * i))
            .map(|k| ((k % 13) as f32 - 6.0) * 0.02)
            .collect();
        let (gu_qw, gu_sc) = quantize_pack_w4a16_g32_asym(&gu_src, 2 * i, h).unwrap();
        let (dn_qw, dn_sc) = quantize_pack_w4a16_g32_asym(&dn_src, h, i).unwrap();
        let g32_cold =
            HostLayerColdExperts::from_heap(gu_qw, gu_sc, Vec::new(), dn_qw, dn_sc, Vec::new());
        let g32_lens =
            ExpertByteLens::compute(ExpertQuant::W4A16G32Asym, ExpertQuant::W4A16G32Asym, h, i);
        let g32_src = HostColdLayerSource::new(&g32_cold, g32_lens, &[], &[]);
        let g32_spec = ColdMoeSpec {
            gu_quant: ExpertQuant::W4A16G32Asym,
            dn_quant: ExpertQuant::W4A16G32Asym,
            hidden: h,
            inter: i,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 0.0,
                up_cap: 0.0,
            },
        };
        let mut y_g32 = vec![0u16; h];
        eval_cold_experts_m1(&engine, &g32_src, g32_spec, &[0], &[1.0], &x, &mut y_g32).unwrap();
        assert!(y_g32.iter().all(|&b| f16_bits_to_f32(b).is_finite()));
        assert!(y_g32.iter().any(|&b| f16_bits_to_f32(b).abs() > 1e-4));

        // 2) NVFP4_G16 routed through CpuMoeEngine SIMD backend (zero-transpose)
        let (g_qw, g_sc, g_s2) = quantize_pack_nvfp4_g16(&gu_src[..i * h], i, h).unwrap();
        let (u_qw, u_sc, u_s2) = quantize_pack_nvfp4_g16(&gu_src[i * h..], i, h).unwrap();
        let (nv_gu_qw, nv_gu_sc) =
            interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, i, h).unwrap();
        let (nv_dn_qw, nv_dn_sc, d_s2) = quantize_pack_nvfp4_g16(&dn_src, h, i).unwrap();
        let nv_cold = HostLayerColdExperts::from_heap(
            nv_gu_qw,
            Vec::new(),
            nv_gu_sc,
            nv_dn_qw,
            Vec::new(),
            nv_dn_sc,
        );
        let nv_lens = ExpertByteLens::compute(ExpertQuant::Nvfp4G16, ExpertQuant::Nvfp4G16, h, i);
        let gu_gs = [g_s2, u_s2];
        let dn_gs = [d_s2];
        let nv_src = HostColdLayerSource::new(&nv_cold, nv_lens, &gu_gs, &dn_gs);
        let nv_spec = ColdMoeSpec {
            gu_quant: ExpertQuant::Nvfp4G16,
            dn_quant: ExpertQuant::Nvfp4G16,
            hidden: h,
            inter: i,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 7.0,
                up_cap: 7.0,
            },
        };
        let mut y_nv = vec![0u16; h];
        eval_cold_experts_m1(&engine, &nv_src, nv_spec, &[0], &[1.0], &x, &mut y_nv).unwrap();
        assert!(y_nv.iter().all(|&b| f16_bits_to_f32(b).is_finite()));
        assert!(y_nv.iter().any(|&b| f16_bits_to_f32(b).abs() > 1e-4));
    }

    #[test]
    fn stage_wave_bytes_nvfp4_relu2_1float_stride_stages_last_expert_without_oob() {
        let lens =
            ExpertByteLens::compute_non_gated(ExpertQuant::Nvfp4G16, ExpertQuant::Nvfp4G16, 64, 64);
        let num_experts = 4usize;
        let host = HostLayerColdExperts::from_heap(
            vec![0x11u32; num_experts * lens.gu_qw_u32()],
            Vec::new(),
            vec![0x22u8; num_experts * lens.gu_sc],
            vec![0x33u32; num_experts * lens.dn_qw_u32()],
            Vec::new(),
            vec![0x44u8; num_experts * lens.dn_sc],
        );
        let gu_gs = [1.25f32, 2.5, 3.75, 4.5];
        let dn_gs = [0.5f32, 0.75, 1.0, 1.25];
        let gu_gs_b =
            crate::moe::MoeActivation::ClampedRelu2 { clamp_scale: 0.0 }.nvfp4_gu_gs_bytes();
        assert_eq!(gu_gs_b, 4);
        let eb = super::ExpertBlobLayout::from_lens(lens, gu_gs_b, 4).wave_plane_sizes();
        let bank_exp = 2usize;
        let stride: usize = eb.iter().sum();
        let mut stage = vec![0u8; 2 * bank_exp * stride];
        let wave = [
            crate::moe::plan::WaveExpertPlan {
                expert_id: 1,
                wave_slot: 0,
                token_indices: Vec::new(),
                route_weights: Vec::new(),
            },
            crate::moe::plan::WaveExpertPlan {
                expert_id: num_experts - 1,
                wave_slot: 1,
                token_indices: Vec::new(),
                route_weights: Vec::new(),
            },
        ];
        let offs = super::super::waves::stage_wave_bytes(
            &mut stage,
            &host,
            None,
            lens,
            (&gu_gs, &dn_gs),
            &wave,
            (bank_exp, eb, 0),
        )
        .unwrap();
        assert_eq!(&stage[offs[2]..offs[2] + 4], &gu_gs[1].to_le_bytes());
        assert_eq!(&stage[offs[2] + 4..offs[2] + 8], &gu_gs[3].to_le_bytes());
        assert_eq!(&stage[offs[4]..offs[4] + 4], &dn_gs[1].to_le_bytes());
        assert_eq!(&stage[offs[4] + 4..offs[4] + 8], &dn_gs[3].to_le_bytes());
        // Verify swap_payload uses explicit stride even when dn_gs is empty (mixed NVFP4-up + non-NVFP4-down).
        let src = HostColdLayerSource::new(&host, lens, &gu_gs, &[]);
        let payload = src.swap_payload(num_experts - 1, 1, false).unwrap();
        assert!(matches!(
            payload,
            ExpertSwapPayload::Packed {
                gu_gs: Some(&[4.5]),
                dn_gs: None,
                ..
            }
        ));
    }

    #[test]
    fn cold_moe_spec_backend_resolution_and_empty_batch_group() {
        use super::cpu_eval::{ColdMoeBackend, EMPTY_BATCH_GROUP};
        use xedeek_cpu::MoeWeightFormat;

        assert_eq!(EMPTY_BATCH_GROUP.num_tokens, 0);
        assert_eq!(EMPTY_BATCH_GROUP.expert.gate_up_qw, [0u32; 0]);

        let cpu = ColdMoeSpec {
            gu_quant: ExpertQuant::W3A16G64,
            dn_quant: ExpertQuant::W4A16G128,
            hidden: 2560,
            inter: 640,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 0.0,
                up_cap: 0.0,
            },
        };
        assert_eq!(
            cpu.backend().unwrap(),
            ColdMoeBackend::Cpu(MoeWeightFormat::W3A16G64, MoeWeightFormat::W4A16G128)
        );

        let nvfp4 = ColdMoeSpec {
            gu_quant: ExpertQuant::Nvfp4G16,
            dn_quant: ExpertQuant::Nvfp4G16,
            hidden: 2560,
            inter: 640,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 7.0,
                up_cap: 7.0,
            },
        };
        assert_eq!(
            nvfp4.backend().unwrap(),
            ColdMoeBackend::Nvfp4 {
                gate_cap: 7.0,
                up_cap: 7.0,
            }
        );

        let mxfp4 = ColdMoeSpec {
            gu_quant: ExpertQuant::Mxfp4G32,
            dn_quant: ExpertQuant::Mxfp4G32,
            hidden: 1024,
            inter: 1536,
            activation: crate::moe::MoeActivation::ClampedRelu2 { clamp_scale: 16.0 },
        };
        assert_eq!(
            mxfp4.backend().unwrap(),
            ColdMoeBackend::Mxfp4Relu2 { clamp_scale: 16.0 }
        );

        let mixed = ColdMoeSpec {
            gu_quant: ExpertQuant::Nvfp4G16,
            dn_quant: ExpertQuant::W4A16G128,
            hidden: 2560,
            inter: 640,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 0.0,
                up_cap: 0.0,
            },
        };
        assert!(mixed.backend().is_err());
    }
}
