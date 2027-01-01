//! Native lossless `MXFP8_G32` MoE expert host storage, LRU VRAM slot cache, and staged
//! [`DenseQuantKernels`] GPU dispatcher for mixed-precision `AttnRes` (`Inkling-2-Mini`) layers.

use std::ops::Range;

use bytemuck::{cast_slice, cast_slice_mut};
use xedeek_core::quant::mxfp8::Mxfp8G32Spec;
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_gpu::{
    DenseQuantFormat, DenseQuantKernels, DenseQuantLinearArgs, DeviceBuffer, ImmediateList,
    L0Context, PinnedHostBuffer,
};
use xedeek_model_io::PackedExpertBank;

use crate::causal_target::align64;
use crate::telemetry::op_profiler::{OP_TAG_MOE_W3_GU, OP_TAG_MOE_W4_DN};
use crate::EngineError;

use super::CompiledDispatchCtx;

const MAX_MXFP8_CACHE_SLOTS: usize = 256;
const MXFP8_VRAM_SAFETY_BYTES: u64 = 256 * 1024 * 1024;

/// 64-byte-aligned per-expert byte layout packing `(w13_qw, w13_sc, w2_qw, w2_sc)` contiguously.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mxfp8ExpertLayout {
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    pub(crate) gu_qw_off: usize,
    pub(crate) gu_qw_bytes: usize,
    pub(crate) gu_sc_off: usize,
    pub(crate) gu_sc_bytes: usize,
    pub(crate) dn_qw_off: usize,
    pub(crate) dn_qw_bytes: usize,
    pub(crate) dn_sc_off: usize,
    pub(crate) dn_sc_bytes: usize,
    pub(crate) expert_stride: usize,
}

impl Mxfp8ExpertLayout {
    pub(crate) fn new(hidden: usize, inter: usize) -> Result<Self, EngineError> {
        let two_inter = inter
            .checked_mul(2)
            .ok_or_else(|| EngineError::Runtime("MXFP8 MoE 2*inter overflow".into()))?;
        if hidden == 0
            || inter == 0
            || !two_inter.is_multiple_of(Mxfp8G32Spec::TILE_N)
            || !hidden.is_multiple_of(Mxfp8G32Spec::GROUP_SIZE)
            || !hidden.is_multiple_of(Mxfp8G32Spec::TILE_N)
            || !inter.is_multiple_of(Mxfp8G32Spec::GROUP_SIZE)
        {
            return Err(EngineError::Runtime(format!(
                "MXFP8_G32 MoE requires hidden={hidden}, inter={inter} > 0, N % 16 == 0, K % 32 == 0"
            )));
        }
        let gu_qw_bytes = Mxfp8G32Spec::qweight_u32_count(two_inter, hidden) * 4;
        let gu_sc_bytes = Mxfp8G32Spec::scale_u8_count(two_inter, hidden);
        let dn_qw_bytes = Mxfp8G32Spec::qweight_u32_count(hidden, inter) * 4;
        let dn_sc_bytes = Mxfp8G32Spec::scale_u8_count(hidden, inter);
        let gu_qw_off = 0;
        let gu_sc_off = align64(gu_qw_off + gu_qw_bytes);
        let dn_qw_off = align64(gu_sc_off + gu_sc_bytes);
        let dn_sc_off = align64(dn_qw_off + dn_qw_bytes);
        let expert_stride = align64(dn_sc_off + dn_sc_bytes);
        Ok(Self {
            hidden,
            inter,
            gu_qw_off,
            gu_qw_bytes,
            gu_sc_off,
            gu_sc_bytes,
            dn_qw_off,
            dn_qw_bytes,
            dn_sc_off,
            dn_sc_bytes,
            expert_stride,
        })
    }

    #[inline]
    const fn slot_addrs(self, base: u64, slot: usize) -> (u64, u64, u64, u64) {
        let s = base + (slot * self.expert_stride) as u64;
        (
            s + self.gu_qw_off as u64,
            s + self.gu_sc_off as u64,
            s + self.dn_qw_off as u64,
            s + self.dn_sc_off as u64,
        )
    }
}

/// Host-RAM bank of native `MXFP8_G32` experts for one `AttnRes` layer (`0 B` VRAM / `0 B` GTT).
pub(crate) struct AttnResMxfp8Layer {
    num_experts: usize,
    layout: Mxfp8ExpertLayout,
    blobs: Vec<u8>,
}

impl AttnResMxfp8Layer {
    pub(crate) fn from_banks(
        gu: PackedExpertBank,
        dn: PackedExpertBank,
        hidden: usize,
        inter: usize,
    ) -> Result<Self, EngineError> {
        let (
            PackedExpertBank::Mxfp8 {
                num_experts: gu_e,
                rows_per_expert: gu_r,
                cols: gu_c,
                qw: gu_qw,
                sc: gu_sc,
            },
            PackedExpertBank::Mxfp8 {
                num_experts: dn_e,
                rows_per_expert: dn_r,
                cols: dn_c,
                qw: dn_qw,
                sc: dn_sc,
            },
        ) = (gu, dn)
        else {
            return Err(EngineError::Runtime(
                "AttnResMxfp8Layer requires PackedExpertBank::Mxfp8".into(),
            ));
        };
        if gu_e != dn_e || gu_r != 2 * inter || gu_c != hidden || dn_r != hidden || dn_c != inter {
            return Err(EngineError::Runtime(format!(
                "MXFP8 expert bank dims mismatch: gu=({gu_e},{gu_r},{gu_c}), dn=({dn_e},{dn_r},{dn_c}), expected ({gu_e},{},{hidden})/({gu_e},{hidden},{inter})",
                2 * inter
            )));
        }
        let layout = Mxfp8ExpertLayout::new(hidden, inter)?;
        let gu_qw_b: &[u8] = cast_slice(&gu_qw);
        let dn_qw_b: &[u8] = cast_slice(&dn_qw);
        let mut blobs = vec![0u8; gu_e * layout.expert_stride];
        for e in 0..gu_e {
            let dst = &mut blobs[e * layout.expert_stride..(e + 1) * layout.expert_stride];
            dst[layout.gu_qw_off..layout.gu_qw_off + layout.gu_qw_bytes]
                .copy_from_slice(&gu_qw_b[e * layout.gu_qw_bytes..(e + 1) * layout.gu_qw_bytes]);
            dst[layout.gu_sc_off..layout.gu_sc_off + layout.gu_sc_bytes]
                .copy_from_slice(&gu_sc[e * layout.gu_sc_bytes..(e + 1) * layout.gu_sc_bytes]);
            dst[layout.dn_qw_off..layout.dn_qw_off + layout.dn_qw_bytes]
                .copy_from_slice(&dn_qw_b[e * layout.dn_qw_bytes..(e + 1) * layout.dn_qw_bytes]);
            dst[layout.dn_sc_off..layout.dn_sc_off + layout.dn_sc_bytes]
                .copy_from_slice(&dn_sc[e * layout.dn_sc_bytes..(e + 1) * layout.dn_sc_bytes]);
        }
        Ok(Self {
            num_experts: gu_e,
            layout,
            blobs,
        })
    }

    #[inline]
    pub(crate) fn num_experts(&self) -> usize {
        self.num_experts
    }

    #[inline]
    pub(crate) fn expert_blob(&self, e: usize) -> &[u8] {
        let off = e * self.layout.expert_stride;
        &self.blobs[off..off + self.layout.expert_stride]
    }
}

/// Resolved GPU slot assignment for one active expert in a staged wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WaveSlot {
    pub(crate) expert: usize,
    pub(crate) slot: usize,
    pub(crate) upload: bool,
}

/// Exact LRU GPU slot cache shared across all `MXFP8_G32` layers with wave-pinning safety.
#[derive(Debug, Clone)]
pub(crate) struct Mxfp8SlotCache {
    tags: Vec<Option<(usize, usize)>>,
    last_used: Vec<u64>,
    tick: u64,
}

impl Mxfp8SlotCache {
    pub(crate) fn new(slot_cap: usize) -> Self {
        Self {
            tags: vec![None; slot_cap],
            last_used: vec![0; slot_cap],
            tick: 0,
        }
    }

    pub(crate) const fn slot_cap(&self) -> usize {
        self.tags.len()
    }

    /// Resolves [`WaveSlot`] assignments for every distinct expert in one wave.
    ///
    /// Guarantees no slot assigned to any expert in `experts` is evicted by another miss in the
    /// same wave. Requires `experts.len() <= self.slot_cap()`.
    pub(crate) fn prepare_wave(
        &mut self,
        layer: usize,
        experts: &[usize],
    ) -> Result<Vec<WaveSlot>, EngineError> {
        let cap = self.tags.len();
        if experts.len() > cap {
            return Err(EngineError::Runtime(format!(
                "MXFP8 wave size {} exceeds GPU cache capacity {cap}",
                experts.len()
            )));
        }
        let mut pinned = vec![false; cap];
        let mut out = Vec::with_capacity(experts.len());
        let mut misses = Vec::new();
        for (i, &e) in experts.iter().enumerate() {
            if let Some(slot) = self.tags.iter().position(|&t| t == Some((layer, e))) {
                self.tick = self.tick.wrapping_add(1);
                self.last_used[slot] = self.tick;
                pinned[slot] = true;
                out.push(WaveSlot {
                    expert: e,
                    slot,
                    upload: false,
                });
            } else {
                out.push(WaveSlot {
                    expert: e,
                    slot: usize::MAX,
                    upload: true,
                });
                misses.push((i, e));
            }
        }
        for (out_idx, e) in misses {
            let victim = (0..cap)
                .filter(|&s| !pinned[s])
                .min_by_key(|&s| (usize::from(self.tags[s].is_some()), self.last_used[s]))
                .ok_or_else(|| EngineError::Runtime("MXFP8 slot cache exhausted".into()))?;
            self.tick = self.tick.wrapping_add(1);
            self.tags[victim] = Some((layer, e));
            self.last_used[victim] = self.tick;
            pinned[victim] = true;
            out[out_idx].slot = victim;
        }
        Ok(out)
    }
}

/// Computes bounded GPU LRU cache slot count from remaining VRAM budget.
#[must_use]
pub(crate) fn choose_mxfp8_cache_slots(
    vram_cap: u64,
    fixed_vram: u64,
    expert_stride: usize,
    k_stage: usize,
    total_mxfp8_experts: usize,
) -> usize {
    let min_slots = k_stage.max(1);
    let max_slots = total_mxfp8_experts.clamp(min_slots, MAX_MXFP8_CACHE_SLOTS);
    let avail = vram_cap.saturating_sub(fixed_vram.saturating_add(MXFP8_VRAM_SAFETY_BYTES));
    let fit = (avail / (expert_stride.max(1) as u64)) as usize;
    fit.clamp(min_slots, max_slots)
}

/// One active expert and the token indices + routing weights assigned to it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Mxfp8ExpertGroup {
    pub(crate) expert: usize,
    pub(crate) tok_indices: Vec<usize>,
    pub(crate) weights: Vec<f32>,
}

/// Groups routed `(ids, wts)` `[m, top_k]` by expert ID ascending, skipping inactive `-1`/zero slots.
#[must_use]
pub(crate) fn group_routed_tokens(
    ids: &[i32],
    wts: &[f32],
    m: usize,
    top_k: usize,
    num_experts: usize,
) -> Vec<Mxfp8ExpertGroup> {
    let mut buckets: Vec<(Vec<usize>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); num_experts];
    for tok in 0..m {
        for k in 0..top_k {
            let idx = tok * top_k + k;
            let eid = ids[idx];
            let wt = wts[idx];
            if eid >= 0 && (eid as usize) < num_experts && wt != 0.0 {
                let b = &mut buckets[eid as usize];
                b.0.push(tok);
                b.1.push(wt);
            }
        }
    }
    buckets
        .into_iter()
        .enumerate()
        .filter(|(_, (ts, _))| !ts.is_empty())
        .map(|(expert, (tok_indices, weights))| Mxfp8ExpertGroup {
            expert,
            tok_indices,
            weights,
        })
        .collect()
}

/// Partitions active expert groups into waves bounded by `max_experts` and `max_pairs`.
#[must_use]
pub(crate) fn plan_mxfp8_waves(
    groups: &[Mxfp8ExpertGroup],
    max_experts: usize,
    max_pairs: usize,
) -> Vec<Range<usize>> {
    let mut waves = Vec::new();
    let (mut start, n) = (0usize, groups.len());
    let (exp_lim, pair_lim) = (max_experts.max(1), max_pairs.max(1));
    while start < n {
        let mut end = start;
        let mut pairs = 0usize;
        while end < n && (end - start) < exp_lim {
            let gp = groups[end].tok_indices.len();
            if end > start && pairs + gp > pair_lim {
                break;
            }
            pairs += gp;
            end += 1;
        }
        waves.push(start..end);
        start = end;
    }
    waves
}

/// Applies Inkling softcapped SwiGLU to interleaved `w13` FP16 rows (`even = gate, odd = up`).
pub(crate) fn apply_w13_softcap_swiglu_f16(
    gu_f16: &[u16],
    mid_f16: &mut [u16],
    num_rows: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
) {
    let two_inter = 2 * inter;
    for row in 0..num_rows {
        let src = &gu_f16[row * two_inter..(row + 1) * two_inter];
        let dst = &mut mid_f16[row * inter..(row + 1) * inter];
        for r in 0..inter {
            let mut g = f16_bits_to_f32(src[2 * r]);
            let mut u = f16_bits_to_f32(src[2 * r + 1]);
            if gate_cap > 0.0 {
                g = (g / gate_cap).tanh() * gate_cap;
            }
            if up_cap > 0.0 {
                u = (u / up_cap).tanh() * up_cap;
            }
            let silu = g / (1.0 + (-g).exp());
            dst[r] = f32_to_f16_bits(silu * u);
        }
    }
}

/// Accumulates FP16 down-projection rows scaled by per-pair routing weights into FP32 `y_acc`.
pub(crate) fn accumulate_weighted_rows_f16(
    dn_f16: &[u16],
    tok_indices: &[usize],
    weights: &[f32],
    hidden: usize,
    y_acc: &mut [f32],
) {
    for (row_idx, (&tok, &wt)) in tok_indices.iter().zip(weights).enumerate() {
        let src = &dn_f16[row_idx * hidden..(row_idx + 1) * hidden];
        let dst = &mut y_acc[tok * hidden..(tok + 1) * hidden];
        for c in 0..hidden {
            dst[c] = f16_bits_to_f32(src[c]).mul_add(wt, dst[c]);
        }
    }
}

/// Host-RAM `MXFP8_G32` expert layers + shared LRU VRAM slot cache + staging buffers.
pub(crate) struct AttnResMxfp8State {
    layers: Vec<Option<AttnResMxfp8Layer>>,
    layout: Mxfp8ExpertLayout,
    top_k: usize,
    k_stage: usize,
    max_wave_pairs: usize,
    cache: Mxfp8SlotCache,
    d_weights: DeviceBuffer,
    h_weights: PinnedHostBuffer,
    d_in: DeviceBuffer,
    d_out: DeviceBuffer,
    h_io: PinnedHostBuffer,
    x_host: Vec<u16>,
    mid_host: Vec<u16>,
    y_acc: Vec<f32>,
}

impl AttnResMxfp8State {
    /// Allocates the shared LRU VRAM cache and pinned host staging ring for all MXFP8 layers.
    #[expect(
        clippy::too_many_arguments,
        reason = "initializes MXFP8 staging ring from VRAM budget and model geometry"
    )]
    pub(crate) fn new(
        ctx: &L0Context,
        layers: Vec<Option<AttnResMxfp8Layer>>,
        hidden: usize,
        inter: usize,
        top_k: usize,
        chunk_m: usize,
        vram_cap: u64,
        fixed_vram: u64,
    ) -> Result<Self, EngineError> {
        let layout = Mxfp8ExpertLayout::new(hidden, inter)?;
        let k_stage = top_k.clamp(1, 8);
        let max_wave_pairs = (chunk_m.max(8) * 2).max(k_stage);
        let d_in_bytes = align64(max_wave_pairs * hidden.max(inter) * 2);
        let d_out_bytes = align64(max_wave_pairs * (2 * inter).max(hidden) * 2);
        let route_d2h_bytes = align64(chunk_m * top_k * 4) * 2 + align64(chunk_m * hidden * 2);
        let h_io_bytes = d_in_bytes.max(d_out_bytes).max(route_d2h_bytes);
        let total_mxfp8_experts: usize = layers
            .iter()
            .filter_map(Option::as_ref)
            .map(AttnResMxfp8Layer::num_experts)
            .sum();
        let slot_cap = choose_mxfp8_cache_slots(
            vram_cap,
            fixed_vram.saturating_add((d_in_bytes + d_out_bytes) as u64),
            layout.expert_stride,
            k_stage,
            total_mxfp8_experts,
        );
        let d_weights = DeviceBuffer::alloc_aligned(ctx, slot_cap * layout.expert_stride)?;
        let h_weights = PinnedHostBuffer::alloc_aligned(ctx, k_stage * layout.expert_stride)?;
        let d_in = DeviceBuffer::alloc_aligned(ctx, d_in_bytes)?;
        let d_out = DeviceBuffer::alloc_aligned(ctx, d_out_bytes)?;
        let h_io = PinnedHostBuffer::alloc_aligned(ctx, h_io_bytes)?;
        Ok(Self {
            layers,
            layout,
            top_k,
            k_stage,
            max_wave_pairs,
            cache: Mxfp8SlotCache::new(slot_cap),
            d_weights,
            h_weights,
            d_in,
            d_out,
            h_io,
            x_host: vec![0u16; chunk_m * hidden],
            mid_host: vec![0u16; max_wave_pairs * inter],
            y_acc: vec![0.0f32; chunk_m * hidden],
        })
    }

    #[inline]
    pub(crate) fn has_layer(&self, layer: usize) -> bool {
        self.layers.get(layer).is_some_and(Option::is_some)
    }

    #[inline]
    pub(crate) fn vram_bytes(&self) -> u64 {
        (self.d_weights.len() + self.d_in.len() + self.d_out.len()) as u64
    }

    #[inline]
    pub(crate) const fn cache_slot_cap(&self) -> usize {
        self.cache.slot_cap()
    }

    /// Executes native lossless `MXFP8_G32` routed experts for layer `l`, writing FP16 output
    /// `[m, hidden]` into `ctx.ws.d_mlp_out`.
    pub(crate) fn exec_layer(
        &mut self,
        ctx: &mut CompiledDispatchCtx<'_>,
        list: &mut ImmediateList,
        layer: usize,
        m: usize,
        caps: (f32, f32),
    ) -> Result<(), EngineError> {
        let Some(exp_layer) = self.layers.get(layer).and_then(Option::as_ref) else {
            return Err(EngineError::Runtime(format!(
                "missing MXFP8 expert layer {layer}"
            )));
        };
        let (h, tk, num_experts) = (self.layout.hidden, self.top_k, exp_layer.num_experts());
        let ids_bytes = m * tk * 4;
        let wts_off = align64(ids_bytes);
        let x_off = wts_off + align64(ids_bytes);
        ctx.ws.d_router_ids.copy_d2h(
            ctx.ws_arena,
            list,
            &mut self.h_io,
            0,
            ids_bytes,
            None,
            &[],
        )?;
        ctx.ws.d_router_wts.copy_d2h(
            ctx.ws_arena,
            list,
            &mut self.h_io,
            wts_off,
            ids_bytes,
            None,
            &[],
        )?;
        if m > 1 {
            ctx.ws.d_norm.copy_d2h(
                ctx.ws_arena,
                list,
                &mut self.h_io,
                x_off,
                m * h * 2,
                None,
                &[],
            )?;
        }
        list.synchronize()?;

        let groups = {
            let b = self.h_io.as_bytes();
            let ids: &[i32] = cast_slice(&b[..ids_bytes]);
            let wts: &[f32] = cast_slice(&b[wts_off..wts_off + ids_bytes]);
            if m > 1 {
                let x_src: &[u16] = cast_slice(&b[x_off..x_off + m * h * 2]);
                if self.x_host.len() < m * h {
                    self.x_host.resize(m * h, 0);
                }
                self.x_host[..m * h].copy_from_slice(x_src);
            }
            group_routed_tokens(ids, wts, m, tk, num_experts)
        };
        if groups.is_empty() {
            ctx.ws.d_mlp_out.fill_zero(ctx.ws_arena, list, m * h * 2)?;
            list.barrier(None, &[])?;
            return Ok(());
        }
        if self.y_acc.len() < m * h {
            self.y_acc.resize(m * h, 0.0);
        }
        self.y_acc[..m * h].fill(0.0);

        let waves = plan_mxfp8_waves(&groups, self.k_stage, self.max_wave_pairs);
        let x_m1_addr = ctx.ws.d_norm.addr();
        for range in waves {
            self.exec_wave(
                ctx.catalog,
                list,
                layer,
                &groups[range],
                (m, x_m1_addr, caps),
            )?;
        }

        let y_dst: &mut [u16] = cast_slice_mut(&mut self.h_io.as_bytes_mut()[..m * h * 2]);
        for (dst, &v) in y_dst.iter_mut().zip(&self.y_acc[..m * h]) {
            *dst = f32_to_f16_bits(v);
        }
        ctx.ws
            .d_mlp_out
            .copy_h2d(ctx.ws_arena, list, &self.h_io, 0, m * h * 2, None, &[])?;
        list.barrier(None, &[])?;
        Ok(())
    }

    fn stage_wave_weights_and_inputs(
        &mut self,
        list: &mut ImmediateList,
        layer: usize,
        wave_groups: &[Mxfp8ExpertGroup],
        m: usize,
    ) -> Result<(Vec<WaveSlot>, usize), EngineError> {
        let (h, stride) = (self.layout.hidden, self.layout.expert_stride);
        let wave_eids: Vec<usize> = wave_groups.iter().map(|g| g.expert).collect();
        let slots = self.cache.prepare_wave(layer, &wave_eids)?;
        let mut need_barrier = false;
        let mut miss_idx = 0usize;
        for &ws in &slots {
            if ws.upload {
                let Some(exp_layer) = self.layers[layer].as_ref() else {
                    return Err(EngineError::Runtime("missing MXFP8 layer".into()));
                };
                let src_off = miss_idx * stride;
                self.h_weights.as_bytes_mut()[src_off..src_off + stride]
                    .copy_from_slice(exp_layer.expert_blob(ws.expert));
                list.copy_h2d_at(
                    &mut self.d_weights,
                    ws.slot * stride,
                    &self.h_weights,
                    src_off,
                    stride,
                    None,
                    &[],
                )?;
                miss_idx += 1;
                need_barrier = true;
            }
        }
        let wave_pairs: usize = wave_groups.iter().map(|g| g.tok_indices.len()).sum();
        if m > 1 {
            let x_dst: &mut [u16] =
                cast_slice_mut(&mut self.h_io.as_bytes_mut()[..wave_pairs * h * 2]);
            let mut row = 0usize;
            for g in wave_groups {
                for &tok in &g.tok_indices {
                    x_dst[row * h..(row + 1) * h]
                        .copy_from_slice(&self.x_host[tok * h..(tok + 1) * h]);
                    row += 1;
                }
            }
            list.copy_h2d(&mut self.d_in, &self.h_io, wave_pairs * h * 2, None, &[])?;
            need_barrier = true;
        }
        if need_barrier {
            list.barrier(None, &[])?;
        }
        Ok((slots, wave_pairs))
    }

    fn exec_wave(
        &mut self,
        catalog: &xedeek_gpu::KernelCatalog,
        list: &mut ImmediateList,
        layer: usize,
        wave_groups: &[Mxfp8ExpertGroup],
        (m, x_m1_addr, (gate_cap, up_cap)): (usize, u64, (f32, f32)),
    ) -> Result<(), EngineError> {
        let (h, inter) = (self.layout.hidden, self.layout.inter);
        let two_inter = 2 * inter;
        let (slots, wave_pairs) =
            self.stage_wave_weights_and_inputs(list, layer, wave_groups, m)?;
        let dq = DenseQuantKernels::new(catalog);
        let (w_base, in_base, out_base) = (
            self.d_weights.device_addr(),
            self.d_in.device_addr(),
            self.d_out.device_addr(),
        );

        // Stage 1: native MXFP8_G32 fused w13 (even=gate, odd=up) linear projections.
        list.set_profile_tag(OP_TAG_MOE_W3_GU);
        let mut row_off = 0usize;
        for (g, &ws) in wave_groups.iter().zip(&slots) {
            let gm = g.tok_indices.len();
            let (gu_qw, gu_sc, _, _) = self.layout.slot_addrs(w_base, ws.slot);
            let args = DenseQuantLinearArgs {
                x: if m == 1 {
                    x_m1_addr
                } else {
                    in_base + (row_off * h * 2) as u64
                },
                qweight: gu_qw,
                scales: gu_sc,
                bias: None,
                residual_add: None,
                y: out_base + (row_off * two_inter * 2) as u64,
                m: gm as i32,
                n: two_inter as i32,
                k: h as i32,
                fp32_out: false,
            };
            dq.linear(list, DenseQuantFormat::Mxfp8G32, &args, None, &[])?;
            row_off += gm;
        }
        list.barrier(None, &[])?;
        let gu_bytes = wave_pairs * two_inter * 2;
        list.copy_d2h(&mut self.h_io, &self.d_out, gu_bytes, None, &[])?;
        list.synchronize()?;

        // Stage 2: exact softcapped SwiGLU on host (`even = gate, odd = up`).
        let mid_bytes = wave_pairs * inter * 2;
        apply_w13_softcap_swiglu_f16(
            cast_slice(&self.h_io.as_bytes()[..gu_bytes]),
            &mut self.mid_host[..wave_pairs * inter],
            wave_pairs,
            inter,
            gate_cap,
            up_cap,
        );
        self.h_io.as_bytes_mut()[..mid_bytes]
            .copy_from_slice(cast_slice(&self.mid_host[..wave_pairs * inter]));
        list.copy_h2d(&mut self.d_in, &self.h_io, mid_bytes, None, &[])?;
        list.barrier(None, &[])?;

        // Stage 3: native MXFP8_G32 down projections (`w2`).
        list.set_profile_tag(OP_TAG_MOE_W4_DN);
        row_off = 0;
        for (g, &ws) in wave_groups.iter().zip(&slots) {
            let gm = g.tok_indices.len();
            let (_, _, dn_qw, dn_sc) = self.layout.slot_addrs(w_base, ws.slot);
            let args = DenseQuantLinearArgs {
                x: in_base + (row_off * inter * 2) as u64,
                qweight: dn_qw,
                scales: dn_sc,
                bias: None,
                residual_add: None,
                y: out_base + (row_off * h * 2) as u64,
                m: gm as i32,
                n: h as i32,
                k: inter as i32,
                fp32_out: false,
            };
            dq.linear(list, DenseQuantFormat::Mxfp8G32, &args, None, &[])?;
            row_off += gm;
        }
        list.barrier(None, &[])?;
        let dn_bytes = wave_pairs * h * 2;
        list.copy_d2h(&mut self.h_io, &self.d_out, dn_bytes, None, &[])?;
        list.synchronize()?;

        // Stage 4: exact FP32 weighted token reduction.
        let dn_f16: &[u16] = cast_slice(&self.h_io.as_bytes()[..dn_bytes]);
        row_off = 0;
        for g in wave_groups {
            let gm = g.tok_indices.len();
            accumulate_weighted_rows_f16(
                &dn_f16[row_off * h..(row_off + gm) * h],
                &g.tok_indices,
                &g.weights,
                h,
                &mut self.y_acc,
            );
            row_off += gm;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_core::quant::mxfp8::{
        dequantize_unpack_mxfp8_g32, pack_mxfp8_g32_from_raw, ref_gemm_mxfp8_g32,
    };

    fn make_mxfp8_expert_pair(
        num_experts: usize,
        inter: usize,
        hidden: usize,
    ) -> (PackedExpertBank, PackedExpertBank) {
        let mut gu_qw = Vec::new();
        let mut gu_sc = Vec::new();
        let mut dn_qw = Vec::new();
        let mut dn_sc = Vec::new();
        let codes = [0x38u8, 0xB8, 0x3C, 0xBC, 0x34, 0xB4, 0x40, 0xC0];
        for e in 0..num_experts {
            let raw_w13: Vec<u8> = (0..(2 * inter * hidden))
                .map(|i| codes[(i + e * 3) % codes.len()])
                .collect();
            let raw_s13: Vec<u8> = (0..(2 * inter * (hidden / 32)))
                .map(|i| 123 + ((i + e) % 4) as u8)
                .collect();
            let (q13, s13) =
                pack_mxfp8_g32_from_raw(&raw_w13, &raw_s13, 2 * inter, hidden).expect("pack w13");
            gu_qw.extend_from_slice(&q13);
            gu_sc.extend_from_slice(&s13);

            let raw_w2: Vec<u8> = (0..(hidden * inter))
                .map(|i| codes[(i * 5 + e * 7) % codes.len()])
                .collect();
            let raw_s2: Vec<u8> = (0..(hidden * (inter / 32)))
                .map(|i| 122 + ((i + e * 2) % 4) as u8)
                .collect();
            let (q2, s2) =
                pack_mxfp8_g32_from_raw(&raw_w2, &raw_s2, hidden, inter).expect("pack w2");
            dn_qw.extend_from_slice(&q2);
            dn_sc.extend_from_slice(&s2);
        }
        (
            PackedExpertBank::Mxfp8 {
                num_experts,
                rows_per_expert: 2 * inter,
                cols: hidden,
                qw: gu_qw,
                sc: gu_sc,
            },
            PackedExpertBank::Mxfp8 {
                num_experts,
                rows_per_expert: hidden,
                cols: inter,
                qw: dn_qw,
                sc: dn_sc,
            },
        )
    }

    fn simulate_staged_mxfp8_moe(
        layer: &AttnResMxfp8Layer,
        x_f16: &[u16],
        ids: &[i32],
        wts: &[f32],
        (m, top_k, gate_cap, up_cap): (usize, usize, f32, f32),
    ) -> Vec<f32> {
        let (h, inter) = (layer.layout.hidden, layer.layout.inter);
        let groups = group_routed_tokens(ids, wts, m, top_k, layer.num_experts());
        let mut y_acc = vec![0.0f32; m * h];
        for g in &groups {
            let gm = g.tok_indices.len();
            let mut x_grp = Vec::with_capacity(gm * h);
            for &tok in &g.tok_indices {
                x_grp.extend_from_slice(&x_f16[tok * h..(tok + 1) * h]);
            }
            let blob = layer.expert_blob(g.expert);
            let l = layer.layout;
            let gu_qw: &[u32] = cast_slice(&blob[l.gu_qw_off..l.gu_qw_off + l.gu_qw_bytes]);
            let gu_sc = &blob[l.gu_sc_off..l.gu_sc_off + l.gu_sc_bytes];
            let gu_f32 = ref_gemm_mxfp8_g32(&x_grp, gu_qw, gu_sc, gm, 2 * inter, h).expect("w13");
            let gu_f16: Vec<u16> = gu_f32.into_iter().map(f32_to_f16_bits).collect();
            let mut mid_f16 = vec![0u16; gm * inter];
            apply_w13_softcap_swiglu_f16(&gu_f16, &mut mid_f16, gm, inter, gate_cap, up_cap);
            let dn_qw: &[u32] = cast_slice(&blob[l.dn_qw_off..l.dn_qw_off + l.dn_qw_bytes]);
            let dn_sc = &blob[l.dn_sc_off..l.dn_sc_off + l.dn_sc_bytes];
            let dn_f32 = ref_gemm_mxfp8_g32(&mid_f16, dn_qw, dn_sc, gm, h, inter).expect("w2");
            let dn_f16: Vec<u16> = dn_f32.into_iter().map(f32_to_f16_bits).collect();
            accumulate_weighted_rows_f16(&dn_f16, &g.tok_indices, &g.weights, h, &mut y_acc);
        }
        y_acc
    }

    fn naive_fp64_mxfp8_moe_ref(
        layer: &AttnResMxfp8Layer,
        x_f16: &[u16],
        ids: &[i32],
        wts: &[f32],
        (m, top_k, gate_cap, up_cap): (usize, usize, f32, f32),
    ) -> Vec<f32> {
        let (h, inter, l) = (layer.layout.hidden, layer.layout.inter, layer.layout);
        let mut out = vec![0.0f64; m * h];
        for tok in 0..m {
            let xr: Vec<f64> = x_f16[tok * h..(tok + 1) * h]
                .iter()
                .map(|&b| f64::from(f16_bits_to_f32(b)))
                .collect();
            for k in 0..top_k {
                let eid = ids[tok * top_k + k];
                let wt = f64::from(wts[tok * top_k + k]);
                if eid < 0 || (eid as usize) >= layer.num_experts() || wt == 0.0 {
                    continue;
                }
                let blob = layer.expert_blob(eid as usize);
                let w13 = dequantize_unpack_mxfp8_g32(
                    cast_slice(&blob[l.gu_qw_off..l.gu_qw_off + l.gu_qw_bytes]),
                    &blob[l.gu_sc_off..l.gu_sc_off + l.gu_sc_bytes],
                    2 * inter,
                    h,
                )
                .expect("dequant w13");
                let w2 = dequantize_unpack_mxfp8_g32(
                    cast_slice(&blob[l.dn_qw_off..l.dn_qw_off + l.dn_qw_bytes]),
                    &blob[l.dn_sc_off..l.dn_sc_off + l.dn_sc_bytes],
                    h,
                    inter,
                )
                .expect("dequant w2");
                let mut mid = vec![0.0f64; inter];
                for r in 0..inter {
                    let g_row = &w13[(2 * r) * h..(2 * r + 1) * h];
                    let u_row = &w13[(2 * r + 1) * h..(2 * r + 2) * h];
                    let mut g: f64 = xr.iter().zip(g_row).map(|(&x, &w)| x * f64::from(w)).sum();
                    let mut u: f64 = xr.iter().zip(u_row).map(|(&x, &w)| x * f64::from(w)).sum();
                    if gate_cap > 0.0 {
                        let c = f64::from(gate_cap);
                        g = (g / c).tanh() * c;
                    }
                    if up_cap > 0.0 {
                        let c = f64::from(up_cap);
                        u = (u / c).tanh() * c;
                    }
                    mid[r] = (g / (1.0 + (-g).exp())) * u;
                }
                for c in 0..h {
                    let d_row = &w2[c * inter..(c + 1) * inter];
                    let dot: f64 = mid.iter().zip(d_row).map(|(&a, &w)| a * f64::from(w)).sum();
                    out[tok * h + c] += wt * dot;
                }
            }
        }
        out.into_iter().map(|v| v as f32).collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn mxfp8_slot_cache_lru_hits_eviction_and_wave_pinning() {
        let ws = |expert, slot, upload| WaveSlot {
            expert,
            slot,
            upload,
        };
        let mut cache = Mxfp8SlotCache::new(4);
        assert_eq!(
            cache.prepare_wave(20, &[1, 3]).unwrap(),
            vec![ws(1, 0, true), ws(3, 1, true)]
        );
        // Re-requesting expert 1 hits slot 0 (no upload) and refreshes its recency over expert 3.
        assert_eq!(
            cache.prepare_wave(20, &[1, 5, 7]).unwrap(),
            vec![ws(1, 0, false), ws(5, 2, true), ws(7, 3, true)]
        );
        // Cache full ([20:1, 20:3, 20:5, 20:7]); least recently used is slot 1 (20:3).
        assert_eq!(
            cache.prepare_wave(21, &[2, 9]).unwrap(),
            vec![ws(2, 1, true), ws(9, 0, true)]
        );
        // Oversized wave is rejected cleanly.
        assert!(cache.prepare_wave(21, &[0, 1, 2, 3, 4]).is_err());
    }

    #[test]
    fn mxfp8_vram_budget_and_wave_planner_bounds() {
        let layout = Mxfp8ExpertLayout::new(2304, 1152).unwrap();
        assert_eq!(layout.expert_stride, 8_211_456);
        let cap_15g = 15_375 * 1024 * 1024;
        assert_eq!(
            choose_mxfp8_cache_slots(cap_15g, 11_800 * 1024 * 1024, layout.expert_stride, 8, 512),
            256
        );
        assert_eq!(
            choose_mxfp8_cache_slots(cap_15g, 15_100 * 1024 * 1024, layout.expert_stride, 8, 512),
            8
        );

        let ids = [0, 2, 1, -1, 2, 0, 3, 1];
        let wts = [0.6, 0.4, 0.8, 0.0, 0.5, 0.5, 0.3, 0.7];
        let groups = group_routed_tokens(&ids, &wts, 4, 2, 4);
        assert_eq!(groups.len(), 4);
        assert_eq!(groups[0].tok_indices, vec![0, 2]);
        assert_eq!(groups[1].tok_indices, vec![1, 3]);
        assert_eq!(groups[2].tok_indices, vec![0, 2]);
        assert_eq!(groups[3].tok_indices, vec![3]);
        assert_eq!(plan_mxfp8_waves(&groups, 2, 3), vec![0..1, 1..2, 2..4]);
    }

    #[test]
    fn mxfp8_staged_moe_matches_fp64_reference_for_m1_and_batched_softcap() {
        let (h, inter, ne) = (64usize, 32usize, 4usize);
        let (gu_bank, dn_bank) = make_mxfp8_expert_pair(ne, inter, h);
        let layer = AttnResMxfp8Layer::from_banks(gu_bank, dn_bank, h, inter).unwrap();
        let x_f16: Vec<u16> = (0..(3 * h))
            .map(|i| f32_to_f16_bits(((i as f32) * 0.13).sin() * 0.5))
            .collect();

        // M=1 decode parity with softcap (4.0, 25.0).
        let got_m1 = simulate_staged_mxfp8_moe(
            &layer,
            &x_f16[..h],
            &[2, 0, -1],
            &[0.75, 0.25, 0.0],
            (1, 3, 4.0, 25.0),
        );
        let ref_m1 = naive_fp64_mxfp8_moe_ref(
            &layer,
            &x_f16[..h],
            &[2, 0, -1],
            &[0.75, 0.25, 0.0],
            (1, 3, 4.0, 25.0),
        );
        assert!(max_abs_diff(&got_m1, &ref_m1) < 1e-2);

        // M=3 batched prefill parity with top_p `-1` truncation.
        let ids_m3 = [0, 3, 1, -1, 3, 2];
        let wts_m3 = [0.6, 0.4, 1.0, 0.0, 0.3, 0.7];
        let got_m3 = simulate_staged_mxfp8_moe(&layer, &x_f16, &ids_m3, &wts_m3, (3, 2, 4.0, 25.0));
        let ref_m3 = naive_fp64_mxfp8_moe_ref(&layer, &x_f16, &ids_m3, &wts_m3, (3, 2, 4.0, 25.0));
        assert!(max_abs_diff(&got_m3, &ref_m3) < 1e-2);
    }
}
