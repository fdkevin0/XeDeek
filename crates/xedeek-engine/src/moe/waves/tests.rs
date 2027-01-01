use std::collections::BTreeMap;

use bytemuck::cast_slice;
use half::f16;
use xedeek_cpu::{CpuIsa, CpuMoeEngine, Mxfp4Relu2ExpertView, Mxfp4Relu2Group};
use xedeek_gpu::{
    resolve_kernels_path, resolve_pack_path, KernelCatalog, RecordingComputeSink, ZebinPack,
};

use super::runner::{execute_gpu_cold_waves, ColdWaveOps};
use super::staging::{split_prefill_uses_waves, ColdWaveGeom, SPLIT_WAVE_MIN_M};
use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
use crate::moe::cold::{
    ColdMoeSpec, HostColdLayerSource, HostLayerColdExperts, PreparedColdPrefill,
};
use crate::moe::kernels::{
    dispatch_grouped_moe_pair, GroupedMoeDispatch, HotExpertAddrs, MoeActivation,
};
use crate::moe::packs::{moe_meta_bytes, MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE};
use crate::moe::plan::{plan_pcie_waves, ColdCpuWorkItem, WavePlanConfig};
use crate::EngineError;

#[derive(Debug, Clone, PartialEq, Eq)]
enum WaveTrace {
    WaitBank(usize),
    Dma(usize, usize),
    Dispatch(usize, Option<usize>, bool, usize),
    EmptySync(Option<usize>, bool),
    SignalBank(usize),
}

struct MockMxfp4WaveOps {
    catalog: KernelCatalog,
    sink: RecordingComputeSink,
    has_real_pack: bool,
    spec: ColdMoeSpec,
    eb: [usize; 6],
    bank_exp: usize,
    mcfg: (usize, usize, usize),
    weights: HotExpertAddrs,
    d_x: u64,
    d_mid: u64,
    d_pair: u64,
    d_y: u64,
    d_meta: u64,
    stage: Vec<u8>,
    h_meta: [Vec<u8>; 2],
    vram_planes: [Vec<u8>; 6],
    x_f16: Vec<u16>,
    vram_y: Vec<u16>,
    bank_busy: [bool; 2],
    trace: Vec<WaveTrace>,
    cpu: CpuMoeEngine,
}

impl MockMxfp4WaveOps {
    fn open(
        spec: ColdMoeSpec,
        lens: ExpertByteLens,
        (m, max_pairs, pcie_cap, wave_max_groups): (usize, usize, usize, usize),
        x_f16: Vec<u16>,
        init_y: Vec<u16>,
    ) -> Self {
        let (catalog, mut sink, has_real_pack) =
            if let Some(p) = resolve_pack_path(&resolve_kernels_path()).filter(|p| p.is_file()) {
                let pack = ZebinPack::from_file(&p).expect("load .zebin_pack");
                (
                    KernelCatalog::from_zebin_pack_offline(&pack).expect("offline catalog"),
                    RecordingComputeSink::strict().with_require_schema(true),
                    true,
                )
            } else {
                (
                    KernelCatalog::mock_all(),
                    RecordingComputeSink::strict(),
                    false,
                )
            };
        let pb = lens.as_bytes_array();
        let eb = [pb[0], pb[1], 0, pb[2], 0, pb[3]];
        let stride: usize = eb.iter().sum();
        let bank_exp = (pcie_cap / 2).max(1);
        let meta_bytes = moe_meta_bytes(wave_max_groups, m);
        let d_x = sink.alloc("x", (m * spec.hidden * 2) as u64).unwrap();
        let d_mid = sink
            .alloc("mid", (max_pairs * spec.inter * 2) as u64)
            .unwrap();
        let d_pair = sink
            .alloc("pair", (max_pairs * spec.hidden * 2) as u64)
            .unwrap();
        let d_y = sink.alloc("y", (m * spec.hidden * 2) as u64).unwrap();
        let d_meta = sink.alloc("meta", meta_bytes as u64).unwrap();
        let p_addrs: [u64; 6] = std::array::from_fn(|p| {
            if eb[p] > 0 {
                sink.alloc("pcie_bank", (pcie_cap * eb[p]) as u64).unwrap()
            } else {
                0
            }
        });
        let weights = HotExpertAddrs {
            gu_qw: p_addrs[0],
            gu_sc: p_addrs[1],
            gu_gs: p_addrs[2],
            dn_qw: p_addrs[3],
            dn_sc: p_addrs[5],
            dn_gs: p_addrs[4],
        };
        let vram_planes = std::array::from_fn(|p| vec![0u8; pcie_cap * eb[p]]);
        Self {
            catalog,
            sink,
            has_real_pack,
            spec,
            eb,
            bank_exp,
            mcfg: (wave_max_groups, m, meta_bytes),
            weights,
            d_x,
            d_mid,
            d_pair,
            d_y,
            d_meta,
            stage: vec![0u8; pcie_cap * stride],
            h_meta: [vec![0u8; meta_bytes], vec![0u8; meta_bytes]],
            vram_planes,
            x_f16,
            vram_y: init_y,
            bank_busy: [false, false],
            trace: Vec::new(),
            cpu: CpuMoeEngine::with_isa(1, CpuIsa::Scalar),
        }
    }

    fn geom(&self, m: usize, prior_init: bool) -> ColdWaveGeom {
        ColdWaveGeom {
            total_m: m,
            prior_init,
            mcfg: self.mcfg,
            io_addrs: [self.d_x, self.d_pair, self.d_y],
            moe_mid_addr: self.d_mid,
            io: [DevSlice::null(); 3],
        }
    }

    fn eval_dispatched_subchunk(&mut self, mbk: usize, dispatch: &GroupedMoeDispatch) {
        let (max_g, _max_m, _) = self.mcfg;
        let b = &self.h_meta[mbk];
        let g4 = max_g * 4;
        let g8 = max_g * PREFILL_META_GROUP_STRIDE * 4;
        let slots: &[i32] = cast_slice(&b[0..g4]);
        let cnts: &[i32] = cast_slice(&b[g4..2 * g4]);
        let tids: &[i32] = cast_slice(&b[2 * g4..2 * g4 + g8]);
        let wts: &[f32] = cast_slice(&b[2 * g4 + 2 * g8..2 * g4 + 3 * g8]);
        let sub_m = dispatch.m as usize;
        let tok_lo = ((dispatch.io.x - self.d_x) as usize) / (self.spec.hidden * 2);
        let mut by_slot: BTreeMap<usize, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        for g in 0..(dispatch.meta.num_groups as usize) {
            let (slot, cnt) = (slots[g] as usize, cnts[g] as usize);
            let e = by_slot.entry(slot).or_default();
            for r in 0..cnt {
                let k = g * PREFILL_META_GROUP_STRIDE + r;
                e.0.push(tids[k] as usize);
                e.1.push(wts[k]);
            }
        }
        let clamp_scale = match self.spec.activation {
            MoeActivation::ClampedRelu2 { clamp_scale } => clamp_scale,
            _ => 0.0,
        };
        let w1_qw_all: &[u32] = cast_slice(&self.vram_planes[0]);
        let w1_sc_all: &[u8] = &self.vram_planes[1];
        let w2_qw_all: &[u32] = cast_slice(&self.vram_planes[3]);
        let w2_sc_all: &[u8] = &self.vram_planes[5];
        let (q1, s1, q2, s2) = (self.eb[0] / 4, self.eb[1], self.eb[3] / 4, self.eb[5]);
        let groups: Vec<Mxfp4Relu2Group<'_>> = by_slot
            .iter()
            .map(|(&slot, (t, w))| Mxfp4Relu2Group {
                expert: Mxfp4Relu2ExpertView {
                    w1_qw: &w1_qw_all[slot * q1..(slot + 1) * q1],
                    w1_sc: &w1_sc_all[slot * s1..(slot + 1) * s1],
                    w2_qw: &w2_qw_all[slot * q2..(slot + 1) * q2],
                    w2_sc: &w2_sc_all[slot * s2..(slot + 1) * s2],
                },
                token_indices: t,
                route_weights: w,
            })
            .collect();
        let h = self.spec.hidden;
        let mut sub_y = vec![0u16; sub_m * h];
        self.cpu
            .eval_mxfp4_relu2_grouped_f16(
                &self.x_f16[tok_lo * h..(tok_lo + sub_m) * h],
                sub_m,
                &groups,
                h,
                self.spec.inter,
                clamp_scale,
                &mut sub_y,
            )
            .unwrap();
        let dst = &mut self.vram_y[tok_lo * h..(tok_lo + sub_m) * h];
        if dispatch.io.residual_add.is_some() {
            for (d, &s) in dst.iter_mut().zip(&sub_y) {
                let sum = f16::from_bits(*d).to_f32() + f16::from_bits(s).to_f32();
                *d = f16::from_f32(sum).to_bits();
            }
        } else {
            dst.copy_from_slice(&sub_y);
        }
    }
}

impl ColdWaveOps for MockMxfp4WaveOps {
    fn weights(&self) -> HotExpertAddrs {
        self.weights
    }
    fn plane_bytes(&self) -> [usize; 6] {
        self.eb
    }
    fn bank_exp(&self) -> usize {
        self.bank_exp
    }
    fn meta_base_addr(&self) -> u64 {
        self.d_meta
    }
    fn initial_bank_busy(&self) -> [bool; 2] {
        self.bank_busy
    }
    fn stage_buf_mut(&mut self) -> &mut [u8] {
        &mut self.stage
    }
    fn meta_buf_mut(&mut self, mbk: usize) -> &mut [u8] {
        &mut self.h_meta[mbk]
    }
    fn wait_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError> {
        assert!(self.bank_busy[pbk], "waited on idle bank {pbk}");
        self.bank_busy[pbk] = false;
        self.trace.push(WaveTrace::WaitBank(pbk));
        Ok(())
    }
    fn wait_meta_copy(&mut self, _mbk: usize) -> Result<(), EngineError> {
        Ok(())
    }
    fn dma_wave_planes(
        &mut self,
        pbk: usize,
        sbase: usize,
        wave_len: usize,
        eb: [usize; 6],
        offs: [usize; 6],
    ) -> Result<(), EngineError> {
        assert_eq!(sbase, pbk * self.bank_exp);
        assert!(wave_len <= self.bank_exp);
        let stride: usize = eb.iter().sum();
        let bank_stage_lo = pbk * self.bank_exp * stride;
        let bank_stage_hi = (pbk + 1) * self.bank_exp * stride;
        for p in (0..6).filter(|&p| eb[p] > 0) {
            let len = wave_len * eb[p];
            let dst_lo = sbase * eb[p];
            let bank_dst_lo = pbk * self.bank_exp * eb[p];
            let bank_dst_hi = (pbk + 1) * self.bank_exp * eb[p];
            assert!(offs[p] >= bank_stage_lo && offs[p] + len <= bank_stage_hi);
            assert!(dst_lo >= bank_dst_lo && dst_lo + len <= bank_dst_hi);
            self.vram_planes[p][dst_lo..dst_lo + len]
                .copy_from_slice(&self.stage[offs[p]..offs[p] + len]);
        }
        self.trace.push(WaveTrace::Dma(pbk, wave_len));
        Ok(())
    }
    fn empty_subchunk_sync(
        &mut self,
        wait_dma_bank: Option<usize>,
        zero_y_range: Option<(usize, usize)>,
    ) -> Result<(), EngineError> {
        if let Some((off_b, len_b)) = zero_y_range {
            let lo = off_b / 2;
            self.vram_y[lo..lo + len_b / 2].fill(0);
        }
        self.trace
            .push(WaveTrace::EmptySync(wait_dma_bank, zero_y_range.is_some()));
        Ok(())
    }
    fn upload_meta_and_dispatch(
        &mut self,
        mbk: usize,
        meta_len: usize,
        wait_dma_bank: Option<usize>,
        dispatch: &GroupedMoeDispatch,
    ) -> Result<(), EngineError> {
        assert_eq!(meta_len, self.mcfg.2);
        dispatch_grouped_moe_pair(&self.catalog, &mut self.sink, dispatch, None)?;
        self.eval_dispatched_subchunk(mbk, dispatch);
        self.trace.push(WaveTrace::Dispatch(
            mbk,
            wait_dma_bank,
            dispatch.io.residual_add.is_some(),
            dispatch.m as usize,
        ));
        Ok(())
    }
    fn signal_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError> {
        self.bank_busy[pbk] = true;
        self.trace.push(WaveTrace::SignalBank(pbk));
        Ok(())
    }
    fn finish_waves(
        &mut self,
        pcie_used: [bool; 2],
        _meta_used: [bool; 2],
    ) -> Result<(), EngineError> {
        self.bank_busy = pcie_used;
        Ok(())
    }
}

fn make_mxfp4_fixture(
    num_e: usize,
    hidden: usize,
    inter: usize,
) -> (ColdMoeSpec, ExpertByteLens, HostLayerColdExperts) {
    let spec = ColdMoeSpec {
        gu_quant: ExpertQuant::Mxfp4G32,
        dn_quant: ExpertQuant::Mxfp4G32,
        hidden,
        inter,
        activation: MoeActivation::ClampedRelu2 { clamp_scale: 16.0 },
    };
    let lens = ExpertByteLens::compute_non_gated(
        ExpertQuant::Mxfp4G32,
        ExpertQuant::Mxfp4G32,
        hidden,
        inter,
    );
    let (q1, s1, q2, s2) = (lens.gu_qw_u32(), lens.gu_sc, lens.dn_qw_u32(), lens.dn_sc);
    let mut w1_qw = vec![0u32; num_e * q1];
    let mut w1_sc = vec![0u8; num_e * s1];
    let mut w2_qw = vec![0u32; num_e * q2];
    let mut w2_sc = vec![0u8; num_e * s2];
    // Distinct per-expert FP4 patterns (0x2222_2222 -> +1.0, 0x1111_1111 -> +0.5, etc.)
    // with small UE8M0 exponents (122..125 -> 2^-5..2^-2) to avoid FP16 overflow.
    let nibs = [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x1212_1212];
    for e in 0..num_e {
        w1_qw[e * q1..(e + 1) * q1].fill(nibs[e % nibs.len()]);
        w1_sc[e * s1..(e + 1) * s1].fill(122 + (e % 3) as u8);
        w2_qw[e * q2..(e + 1) * q2].fill(nibs[(e + 1) % nibs.len()]);
        w2_sc[e * s2..(e + 1) * s2].fill(121 + (e % 3) as u8);
    }
    (
        spec,
        lens,
        HostLayerColdExperts::from_mxfp4(w1_qw, w1_sc, w2_qw, w2_sc),
    )
}

fn make_x_f16(m: usize, hidden: usize) -> Vec<u16> {
    (0..m * hidden)
        .map(|i| {
            let v = (((i % 7) as f32) - 2.5) * 0.125;
            f16::from_f32(v).to_bits()
        })
        .collect()
}

fn build_cold_routes(
    m: usize,
    cold_eids: &[usize],
    hits_per_tok: usize,
) -> BTreeMap<usize, (Vec<usize>, Vec<f32>)> {
    let mut map: BTreeMap<usize, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    if cold_eids.is_empty() {
        return map;
    }
    let k = hits_per_tok.min(cold_eids.len());
    for tok in 0..m {
        for r in 0..k {
            let eid = cold_eids[(tok + r * 3) % cold_eids.len()];
            let wt = 0.25 + 0.05 * ((tok + r) % 4) as f32;
            let entry = map.entry(eid).or_default();
            entry.0.push(tok);
            entry.1.push(wt);
        }
    }
    map
}

fn eval_cpu_reference(
    host: &HostLayerColdExperts,
    lens: ExpertByteLens,
    spec: ColdMoeSpec,
    m: usize,
    cold_map: &BTreeMap<usize, (Vec<usize>, Vec<f32>)>,
    x_f16: &[u16],
    prior_y: Option<&[u16]>,
) -> Vec<u16> {
    let cpu = CpuMoeEngine::with_isa(1, CpuIsa::Scalar);
    let src = HostColdLayerSource::new(host, lens, &[], &[]);
    let mut y = vec![0u16; m * spec.hidden];
    if let Some(p) = PreparedColdPrefill::build(
        &src,
        spec,
        cold_map
            .iter()
            .map(|(&e, (t, w))| (e, t.as_slice(), w.as_slice())),
    )
    .unwrap()
    {
        p.eval(&cpu, spec, m, x_f16, &mut y).unwrap();
    }
    if let Some(prev) = prior_y {
        for (d, &p) in y.iter_mut().zip(prev) {
            let sum = f16::from_bits(*d).to_f32() + f16::from_bits(p).to_f32();
            *d = f16::from_f32(sum).to_bits();
        }
    }
    y
}

fn max_abs_diff_f16(a: &[u16], b: &[u16]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs())
        .fold(0.0f32, f32::max)
}

struct WaveCaseResult {
    trace: Vec<WaveTrace>,
    launch_names: Vec<String>,
    has_real_pack: bool,
    gpu_experts: usize,
    cpu_experts: usize,
    max_err: f32,
}

fn cold_map_to_items(cold_map: &BTreeMap<usize, (Vec<usize>, Vec<f32>)>) -> Vec<ColdCpuWorkItem> {
    cold_map
        .iter()
        .map(|(&expert_id, (t, w))| ColdCpuWorkItem {
            expert_id,
            token_indices: t.clone(),
            route_weights: w.clone(),
        })
        .collect()
}

fn run_mxfp4_wave_case(
    (num_e, m, pcie_cap, wave_max_groups): (usize, usize, usize, usize),
    cold_eids: &[usize],
    (hits_per_tok, prior_init, override_min_toks): (usize, bool, i32),
) -> WaveCaseResult {
    let (spec, lens, host) = make_mxfp4_fixture(num_e, 128, 128);
    let x_f16 = make_x_f16(m, spec.hidden);
    let init_y = if prior_init {
        make_x_f16(m, spec.hidden)
    } else {
        vec![0x7E00u16; m * spec.hidden] // NaN poison ensures wave 0 overwrites cleanly
    };
    let cold_map = build_cold_routes(m, cold_eids, hits_per_tok);
    let max_pairs = (m * hits_per_tok.max(1)).min(m * MAX_ROUTED_EXPERTS_CAP);
    let (schedule, cpu_tail) = plan_pcie_waves(
        cold_map_to_items(&cold_map),
        m,
        prior_init,
        WavePlanConfig {
            expert_bytes: lens.total_bytes(),
            pcie_miss_cap: pcie_cap,
            can_stream: true,
            ready_gpu_us: Some(0.0),
            min_gpu_experts: 1,
            override_min_toks,
            wave_max_pairs: max_pairs,
            wave_max_groups,
            wave_tok_step: m,
        },
        &[],
    )
    .unwrap();
    let mut ops = MockMxfp4WaveOps::open(
        spec,
        lens,
        (m, max_pairs, pcie_cap, wave_max_groups),
        x_f16.clone(),
        init_y.clone(),
    );
    let geom = ops.geom(m, prior_init);
    if !schedule.is_empty() {
        execute_gpu_cold_waves(
            &mut ops,
            (&host, None, (&[], &[])),
            &schedule,
            (lens, spec, &geom),
        )
        .unwrap();
    }
    let cpu = CpuMoeEngine::with_isa(1, CpuIsa::Scalar);
    let src = HostColdLayerSource::new(&host, lens, &[], &[]);
    let cpu_groups: Vec<_> = cpu_tail
        .iter()
        .map(|it| {
            (
                it.expert_id,
                it.token_indices.as_slice(),
                it.route_weights.as_slice(),
            )
        })
        .collect();
    let cpu_experts = cpu_groups.len();
    let mut final_y = if schedule.is_empty() && !prior_init {
        vec![0u16; m * spec.hidden]
    } else {
        ops.vram_y.clone()
    };
    if let Some(prep) = PreparedColdPrefill::build(&src, spec, cpu_groups).unwrap() {
        let mut y_cpu = vec![0u16; m * spec.hidden];
        prep.eval(&cpu, spec, m, &x_f16, &mut y_cpu).unwrap();
        for (d, &v) in final_y.iter_mut().zip(&y_cpu) {
            let sum = f16::from_bits(*d).to_f32() + f16::from_bits(v).to_f32();
            *d = f16::from_f32(sum).to_bits();
        }
    }
    let ref_y = eval_cpu_reference(
        &host,
        lens,
        spec,
        m,
        &cold_map,
        &x_f16,
        prior_init.then_some(init_y.as_slice()),
    );
    WaveCaseResult {
        trace: ops.trace,
        launch_names: ops
            .sink
            .launches()
            .iter()
            .map(|l| l.kernel_name.clone())
            .collect(),
        has_real_pack: ops.has_real_pack,
        gpu_experts: schedule.total_gpu_experts(),
        cpu_experts,
        max_err: max_abs_diff_f16(&final_y, &ref_y),
    }
}

fn run_back_to_back_bank_busy_case() -> (Vec<WaveTrace>, f32) {
    let (num_e, m, pcie_cap, wave_max_groups) = (8, 16, 4, 16);
    let (spec, lens, host) = make_mxfp4_fixture(num_e, 128, 128);
    let x_f16 = make_x_f16(m, spec.hidden);
    let cold_map = build_cold_routes(m, &[0, 1, 2, 3], 4);
    let (schedule, _) = plan_pcie_waves(
        cold_map_to_items(&cold_map),
        m,
        false,
        WavePlanConfig {
            expert_bytes: lens.total_bytes(),
            pcie_miss_cap: pcie_cap,
            can_stream: true,
            ready_gpu_us: Some(0.0),
            min_gpu_experts: 1,
            override_min_toks: 1,
            wave_max_pairs: m * 4,
            wave_max_groups,
            wave_tok_step: m,
        },
        &[],
    )
    .unwrap();
    let mut ops = MockMxfp4WaveOps::open(
        spec,
        lens,
        (m, m * 4, pcie_cap, wave_max_groups),
        x_f16.clone(),
        vec![0x7E00u16; m * spec.hidden],
    );
    let geom = ops.geom(m, false);
    execute_gpu_cold_waves(
        &mut ops,
        (&host, None, (&[], &[])),
        &schedule,
        (lens, spec, &geom),
    )
    .unwrap();
    let second_start = ops.trace.len();
    execute_gpu_cold_waves(
        &mut ops,
        (&host, None, (&[], &[])),
        &schedule,
        (lens, spec, &geom),
    )
    .unwrap();
    let ref_y = eval_cpu_reference(&host, lens, spec, m, &cold_map, &x_f16, None);
    (
        ops.trace[second_start..].to_vec(),
        max_abs_diff_f16(&ops.vram_y, &ref_y),
    )
}

#[test]
fn split_prefill_waves_keep_small_m_decode_on_cpu_and_enable_prefill_chunks() {
    assert_eq!(SPLIT_WAVE_MIN_M, MAX_VERIFY_M + 1);
    assert!(!split_prefill_uses_waves(1, true, true));
    assert!(!split_prefill_uses_waves(2, true, true));
    assert!(!split_prefill_uses_waves(4, true, true));
    assert!(!split_prefill_uses_waves(MAX_VERIFY_M, true, true));
    assert!(split_prefill_uses_waves(SPLIT_WAVE_MIN_M, true, true));
    assert!(split_prefill_uses_waves(16, true, true));
    assert!(split_prefill_uses_waves(128, true, true));
    assert!(!split_prefill_uses_waves(128, false, true));
    assert!(!split_prefill_uses_waves(128, true, false));
}

#[test]
fn mxfp4_waves_strict_ze_info_ping_pong_and_zero_oob() {
    let cold_eids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    // pcie_cap = 4 -> bank_exp = 2 -> 5 waves: [2, 2, 2, 2, 2] alternating bank 0/1/0/1/0.
    let r = run_mxfp4_wave_case((16, 16, 4, 16), &cold_eids, (4, false, 1));
    let on_disk = resolve_pack_path(&resolve_kernels_path()).is_some_and(|p| p.is_file());
    assert_eq!(r.has_real_pack, on_disk);
    assert_eq!(
        (r.gpu_experts, r.cpu_experts, r.launch_names.len()),
        (10, 0, 15)
    );
    assert!(r.max_err <= 2e-2, "multi-wave max_err={}", r.max_err);
    assert!(r
        .launch_names
        .iter()
        .any(|n| n.contains("moe_mxfp4_up_relu2_grouped")));
    assert!(r
        .launch_names
        .iter()
        .any(|n| n.contains("moe_mxfp4_down_grouped")));
    assert!(r
        .launch_names
        .iter()
        .any(|n| n.contains("moe_w4a16_down_reduce_stage2")));
    assert_eq!(
        r.trace,
        vec![
            WaveTrace::Dma(0, 2),
            WaveTrace::Dispatch(0, Some(0), false, 16),
            WaveTrace::SignalBank(0),
            WaveTrace::Dma(1, 2),
            WaveTrace::Dispatch(1, Some(1), true, 16),
            WaveTrace::SignalBank(1),
            WaveTrace::WaitBank(0),
            WaveTrace::Dma(0, 2),
            WaveTrace::Dispatch(0, Some(0), true, 16),
            WaveTrace::SignalBank(0),
            WaveTrace::WaitBank(1),
            WaveTrace::Dma(1, 2),
            WaveTrace::Dispatch(1, Some(1), true, 16),
            WaveTrace::SignalBank(1),
            WaveTrace::WaitBank(0),
            WaveTrace::Dma(0, 2),
            WaveTrace::Dispatch(0, Some(0), true, 16),
            WaveTrace::SignalBank(0),
        ]
    );
}

#[test]
fn mxfp4_waves_parity_across_zero_one_partial_and_multi_wave_sets() {
    let zero = run_mxfp4_wave_case((16, 16, 8, 16), &[], (4, false, 1));
    assert_eq!(
        (zero.gpu_experts, zero.cpu_experts, zero.launch_names.len()),
        (0, 0, 0)
    );
    assert_eq!(zero.max_err, 0.0);

    let one = run_mxfp4_wave_case((16, 16, 8, 16), &[3], (1, false, 1));
    assert_eq!(
        (one.gpu_experts, one.cpu_experts, one.launch_names.len()),
        (1, 0, 3)
    );
    assert_eq!((one.max_err, &one.trace[0]), (0.0, &WaveTrace::Dma(0, 1)));

    let partial = run_mxfp4_wave_case((16, 16, 8, 16), &[1, 4, 7], (2, false, 1));
    assert_eq!(
        (
            partial.gpu_experts,
            partial.cpu_experts,
            partial.launch_names.len()
        ),
        (3, 0, 3)
    );
    assert!(
        partial.max_err <= 1e-2,
        "partial max_err={}",
        partial.max_err
    );
    assert_eq!(partial.trace[0], WaveTrace::Dma(0, 3));

    // Partial tail wave across bank boundary (5 experts, bank_exp = 2 -> waves 2, 2, 1).
    let tail = run_mxfp4_wave_case((16, 16, 4, 16), &[0, 2, 5, 9, 11], (3, true, 1));
    assert_eq!(
        (tail.gpu_experts, tail.cpu_experts, tail.launch_names.len()),
        (5, 0, 9)
    );
    assert!(tail.max_err <= 2e-2, "tail max_err={}", tail.max_err);
    assert_eq!(tail.trace[7], WaveTrace::Dma(0, 1));
    assert_eq!(tail.trace[1], WaveTrace::Dispatch(0, Some(0), true, 16));
}

#[test]
fn mxfp4_waves_makespan_hybrid_split_subchunking_and_cpu_fallback_parity() {
    let cold_eids: Vec<usize> = (0..24).collect();
    // Makespan planner (-1) splits heavy/sparse cold experts across GPU waves + CPU tail.
    let hybrid = run_mxfp4_wave_case((32, 64, 8, 32), &cold_eids, (6, true, -1));
    assert!(hybrid.gpu_experts > 0 && hybrid.cpu_experts > 0);
    assert_eq!(hybrid.gpu_experts + hybrid.cpu_experts, 24);
    assert!(hybrid.max_err <= 3e-2, "hybrid max_err={}", hybrid.max_err);

    // Explicit CPU fallback (override = 0) emits zero GPU launches with exact parity.
    let cpu_only = run_mxfp4_wave_case((32, 32, 8, 32), &cold_eids[..8], (4, false, 0));
    assert_eq!(
        (
            cpu_only.gpu_experts,
            cpu_only.cpu_experts,
            cpu_only.launch_names.len()
        ),
        (0, 8, 0)
    );
    assert_eq!(cpu_only.max_err, 0.0);

    // Tight wave_max_groups = 4 forces multi-subchunk token splitting on M = 24.
    let split = run_mxfp4_wave_case((16, 24, 4, 4), &[0, 1, 2, 3], (4, false, 1));
    assert_eq!(split.gpu_experts, 4);
    assert!(split.launch_names.len() > 6);
    assert!(split.max_err <= 2e-2, "subchunk max_err={}", split.max_err);

    // Missing staging capability (`can_stream = false`) falls back cleanly to CPU.
    let (no_stream_sched, no_stream_cpu) = plan_pcie_waves(
        cold_map_to_items(&build_cold_routes(16, &[0, 1, 2, 3], 4)),
        16,
        false,
        WavePlanConfig {
            expert_bytes: 1_671_168,
            pcie_miss_cap: 16,
            can_stream: false,
            ready_gpu_us: Some(0.0),
            min_gpu_experts: 1,
            override_min_toks: -1,
            wave_max_pairs: 64,
            wave_max_groups: 16,
            wave_tok_step: 16,
        },
        &[],
    )
    .unwrap();
    assert!(no_stream_sched.is_empty());
    assert_eq!(no_stream_cpu.len(), 4);

    // Cross-call bank_busy persistence waits on bank 0 and bank 1 before reuse.
    let (second_trace, second_err) = run_back_to_back_bank_busy_case();
    assert_eq!(second_trace[0], WaveTrace::WaitBank(0));
    assert_eq!(second_trace[4], WaveTrace::WaitBank(1));
    assert!(second_err <= 2e-2, "second_err={second_err}");
}
