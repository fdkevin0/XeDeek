//! Zero-`Box<dyn>` static [`FusedOp`] interpreter, continuous-batching `B > 1` decode,
//! speculative verify/commit, WideResidual GDP snapshot/rollback & probing, and live Level Zero
//! mutable [`CommandListGraph`] recording/replay for [`CompiledEngine`].

use bytemuck::{cast_slice, from_bytes};
use xedeek_gpu::{
    CommandListGraph, CommandQueue, ComputeSink, DeviceBuffer, GraphArenaBindings, MiscKernels,
    MutableKernelArgUpdate,
};

use crate::causal_target::{DevSlice, MAX_VERIFY_M};
use crate::gdn::dispatch_gdn_restore_and_replay;
use crate::lm_head::LM_VERIFY_TOPK;
use crate::model_loader::stage_embed_to_dev;
use crate::models::causal::update_l1_cached_tokens;
use crate::moe::MoePass;
use crate::EngineError;

use super::ops::{
    dispatch_attnres_lm_row, dispatch_fused_op, dispatch_snapshot_gdn_slot0, CompiledBackend,
    GdnSpecRollback, MutableDecodePatch, WideProbeCapture,
};
use super::{
    args, dispatch_ctx, ChannelMixerWeights, CompiledDispatchCtx, CompiledEngine, CompiledKvStore,
    CompiledLmMode, CompiledStaticAddrs, ExecBatch, FusedOp, NemoChonkBlockProbe,
    NemoChonkProbeOutput, SparseOverrideSource, ATTNRES_IO_OUT_OFF, INKLING_UNPADDED_VOCAB,
    WIDE_VERIFY_MAX_K,
};

/// Policy for Level Zero mutable [`CommandListGraph`] replay on `M == 1` pure-GPU decode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GraphReplayPolicy {
    /// Always submit directly to `ImmediateList`.
    Disabled,
    /// Select the empirically fastest safe transport (direct `ImmediateList` on Arc A770).
    #[default]
    Auto,
    /// Force live `MutableCmdListExp` record -> POD arg patch -> replay on eligible `M == 1` steps.
    Force,
}

impl GraphReplayPolicy {
    /// Returns `true` when `forward_chunk_slot` should actively use mutable graph replay.
    #[inline]
    #[must_use]
    pub const fn should_replay_live(self) -> bool {
        matches!(self, Self::Force)
    }
}

/// Level Zero [`CommandListGraph`] decode-step recording and replay manager for [`CompiledEngine`].
#[derive(Default)]
pub struct CompiledGraphReplay {
    policy: GraphReplayPolicy,
    pub(crate) graph: Option<CommandListGraph>,
    pub(crate) fallback_queue: Option<CommandQueue>,
    pub(crate) recorded_key: Option<(usize, usize)>,
    pub(crate) recorded_slot_lm: Option<(usize, CompiledLmMode)>,
    pub(crate) patches: Vec<MutableDecodePatch>,
}

impl CompiledGraphReplay {
    /// Creates an empty, unrecorded [`CompiledGraphReplay`] state (`0 B` overhead until used).
    #[must_use]
    pub const fn new() -> Self {
        Self::with_policy(GraphReplayPolicy::Auto)
    }
    /// Creates an empty [`CompiledGraphReplay`] state with explicit [`GraphReplayPolicy`].
    #[must_use]
    pub const fn with_policy(policy: GraphReplayPolicy) -> Self {
        args!(Self; policy: policy, graph: None, fallback_queue: None, recorded_key: None,
            recorded_slot_lm: None, patches: Vec::new())
    }
    /// Active [`GraphReplayPolicy`].
    #[must_use]
    pub const fn policy(&self) -> GraphReplayPolicy {
        self.policy
    }
    /// Updates [`GraphReplayPolicy`] and invalidates any cached graph if disabled.
    pub fn set_policy(&mut self, policy: GraphReplayPolicy) {
        self.policy = policy;
        if !policy.should_replay_live() {
            self.invalidate();
        }
    }
    /// Returns the currently recorded `(slot, pos)` key if a closed graph is cached.
    #[must_use]
    pub const fn recorded_key(&self) -> Option<(usize, usize)> {
        self.recorded_key
    }
    /// Number of kernel launches recorded inside the cached graph (`0` if unrecorded).
    #[must_use]
    pub fn launch_count(&self) -> usize {
        self.graph
            .as_ref()
            .map_or(0, CommandListGraph::launch_count)
    }
    /// Invalidates any cached recorded graph key and mutable patch descriptors.
    pub fn invalidate(&mut self) {
        (self.recorded_key, self.recorded_slot_lm) = (None, None);
        self.patches.clear();
    }
}

/// Level Zero graph replay transport actually executed by [`CompiledEngine::replay_decode_step_graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayPath {
    /// Replayed via `zeCommandListImmediateAppendCommandListsExp` on the immediate list.
    ImmediateExp,
    /// Replayed via `zeCommandQueueExecuteCommandLists` fallback queue.
    CommandQueue,
}

/// Executes a pre-compiled static `&[FusedOp]` tape directly onto any [`ComputeSink`].
pub(crate) fn execute_program<S: ComputeSink + ?Sized>(
    ops: &[FusedOp],
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
) -> Result<(), EngineError> {
    for (i, &op) in ops.iter().enumerate() {
        if i > 0 {
            sink.append_barrier()?;
        }
        dispatch_fused_op(op, ctx, &mut CompiledBackend::Sink(sink, None))?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn execute_program_with_moe<S: ComputeSink + ?Sized>(
    ops: &[FusedOp],
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    moe_fn: &dyn Fn(
        &CompiledDispatchCtx<'_>,
        &mut S,
        &crate::moe::RoutedStep<'_>,
    ) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    for (i, &op) in ops.iter().enumerate() {
        if i > 0 {
            sink.append_barrier()?;
        }
        dispatch_fused_op(op, ctx, &mut CompiledBackend::Sink(sink, Some(moe_fn)))?;
    }
    Ok(())
}

pub(crate) fn record_decode_step_into_sink<S: ComputeSink + ?Sized>(
    ops: &[FusedOp],
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
) -> Result<GraphArenaBindings, EngineError> {
    let mut b = GraphArenaBindings::new();
    for id in [
        ctx.weight_arena.arena_id(),
        ctx.state_arena.arena_id(),
        ctx.ws_arena.arena_id(),
    ] {
        b.bind(id);
    }
    execute_program(ops, ctx, sink)?;
    Ok(b)
}

impl CompiledEngine {
    fn static_addrs(&self) -> CompiledStaticAddrs {
        let base_cos = self
            .static_bufs
            .first()
            .map_or(0, DeviceBuffer::device_addr);
        let base_sin = self.static_bufs.get(1).map_or(0, DeviceBuffer::device_addr);
        let mut rope_addrs_per_slot = [(base_cos, base_sin); MAX_VERIFY_M];
        for (dst, mm) in rope_addrs_per_slot.iter_mut().zip(&self.slot_multimodal) {
            if let Some(m) = mm.as_ref() {
                *dst = m.rope_addrs();
            }
        }
        args!(CompiledStaticAddrs; rope_addrs_per_slot: rope_addrs_per_slot,
            page_table: self.static_bufs.get(2).map_or(0, DeviceBuffer::device_addr),
            slot_table: self.moe.exec.as_ref().map_or(0, crate::moe::MoeExecutor::d_slot_table_addr))
    }

    fn live_arena_ids(&self) -> [xedeek_gpu::ArenaId; 3] {
        [
            self.weight_arena.arena_id(),
            self.state_arena.arena_id(),
            self.ws_arena.arena_id(),
        ]
    }

    fn gdp_state_sizes(&self) -> (usize, usize, usize) {
        let gh = self.cfg.nemochonk.gdp_num_heads as usize;
        (4 * gh * 704 * 2, gh * 64 * 128 * 4, gh * 704 * 2)
    }

    fn stage_tokens_embed(
        &mut self,
        slot: usize,
        pos_start: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        let (h, m, list) = (
            self.cfg.hidden_size as usize,
            tokens.len(),
            self.runtime.compute()?,
        );
        if let Some(ar) = self.attn_res.as_ref() {
            self.h_embed_stage.as_bytes_mut()[..m * 4].copy_from_slice(cast_slice(tokens));
            self.ws.d_tokens.copy_h2d(
                &mut self.ws_arena,
                list,
                &self.h_embed_stage,
                0,
                m * 4,
                None,
                &[],
            )?;
            let er = ar.h_embed_tokens.as_typed_ref::<u16>()?;
            let mut sc = self.ws_arena.disjoint_scope();
            let (ti, out) = (
                self.ws.d_tokens.borrow_ref::<i32>(&mut sc, m)?,
                self.ws.d_norm.borrow_mut::<u16>(&mut sc, m * h)?,
            );
            return Ok(MiscKernels::new(&self.catalog).embed_lookup(
                list,
                er,
                ti,
                out,
                m as i32,
                h as i32,
                None,
                &[],
            )?);
        }
        if pos_start != usize::MAX {
            if let Some(mm) = self.slot_multimodal.get(slot).and_then(Option::as_ref) {
                return mm.stage_1stream_to_dev(
                    &self.embed_tokens_f16,
                    self.cfg.vocab_size,
                    h,
                    tokens,
                    pos_start,
                    &mut self.h_embed_stage,
                    &mut self.ws_arena,
                    list,
                    self.ws.d_residual,
                );
            }
        }
        stage_embed_to_dev(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            h,
            tokens,
            &mut self.h_embed_stage,
            &mut self.ws_arena,
            list,
            self.ws.d_residual,
        )
    }

    fn run_on_compute(
        &mut self,
        batch: ExecBatch<'_>,
        lm: CompiledLmMode,
        pass: MoePass,
        (capture_aux, record_replay, record_gdp_snaps): (bool, bool, bool),
        probe_blocks: &[usize],
        probes_out: Option<&mut Vec<NemoChonkBlockProbe>>,
    ) -> Result<(), EngineError> {
        let is_wide = self.program.is_wide_res();
        if is_wide {
            let (slot, pos_start) = batch.slot_pos_at(0);
            self.ensure_tiered_kv_backing_slot(slot, pos_start, batch.m())?;
        }
        let mut wide_tkv = if is_wide && matches!(self.kv_store, CompiledKvStore::Tiered(_)) {
            match std::mem::replace(&mut self.kv_store, CompiledKvStore::empty_arena()) {
                CompiledKvStore::Tiered(tkv) => Some(tkv),
                other => {
                    self.kv_store = other;
                    None
                }
            }
        } else {
            None
        };
        let (addrs, ops) = (self.static_addrs(), self.program.ops_for_m(batch.m()));
        let res = {
            let mut dctx = dispatch_ctx!(
                self,
                addrs,
                batch,
                lm,
                pass,
                capture_aux,
                record_replay,
                record_gdp_snaps,
                probe_blocks,
                None
            );
            let probe_cap = probes_out.map(|probes| args!(WideProbeCapture; stage: &mut self.h_embed_stage, probes: probes, last_moe_probe: None));
            let mut backend: CompiledBackend<'_> = CompiledBackend::Live(
                &mut self.runtime,
                self.moe.exec.as_mut(),
                &mut self.spec.aux,
                &mut self.moe.total_layer_tokens,
                probe_cap,
                wide_tkv.as_deref_mut(),
            );
            ops.iter()
                .try_for_each(|&op| dispatch_fused_op(op, &mut dctx, &mut backend))
        };
        if let Some(tkv) = wide_tkv {
            self.kv_store = CompiledKvStore::Tiered(tkv);
        }
        res?;
        if let Some(mx) = self.moe.exec.as_mut() {
            if !is_wide && !matches!(self.kv_store, CompiledKvStore::Paged(_)) {
                mx.flush_and_save(None)?;
            }
        }
        Ok(())
    }

    fn record_m1_graph_inner(
        &mut self,
        slot: usize,
        pos: usize,
        lm: CompiledLmMode,
        mutable: bool,
    ) -> Result<usize, EngineError> {
        let (addrs, ctx) = (self.static_addrs(), self.runtime.context().clone());
        let graph = match self.graph_replay.graph.as_mut() {
            Some(g) if g.is_mutable() == mutable => {
                g.reset()?;
                g
            }
            _ => self.graph_replay.graph.insert(if mutable {
                CommandListGraph::new_mutable_in_order(&ctx)?
            } else {
                CommandListGraph::new_in_order(&ctx)?
            }),
        };
        let (mut patches, batch) = (
            Vec::new(),
            ExecBatch::Single {
                slot,
                m: 1,
                pos_start: pos,
            },
        );
        let mut dctx = dispatch_ctx!(
            self,
            addrs,
            batch,
            lm,
            MoePass::Decode,
            false,
            false,
            false,
            &[],
            mutable.then_some(&mut patches)
        );
        let bindings = record_decode_step_into_sink(self.program.ops_for_m(1), &mut dctx, graph)?;
        for &id in bindings.bound_ids() {
            graph.bind_arena_id(id);
        }
        graph.close()?;
        let launches = graph.launch_count();
        (
            self.graph_replay.patches,
            self.graph_replay.recorded_slot_lm,
            self.graph_replay.recorded_key,
        ) = (patches, mutable.then_some((slot, lm)), Some((slot, pos)));
        Ok(launches)
    }

    fn try_run_mutable_graph_m1(
        &mut self,
        slot: usize,
        pos: usize,
        lm: CompiledLmMode,
    ) -> Result<bool, EngineError> {
        if !self.graph_replay.policy().should_replay_live()
            || self.attn_res.is_some()
            || self.program.is_wide_res()
            || self.cache.dc_box.is_some()
            || !super::cfg_supports_mutable_m1_graph(&self.cfg)
            || matches!(self.kv_store, CompiledKvStore::Paged(_))
            || self
                .moe
                .exec
                .as_ref()
                .is_some_and(|m| m.runtime_meta().0 < self.cfg.moe.num_experts as usize)
            || self
                .program
                .ops_for_m(1)
                .iter()
                .any(|o| matches!(o, FusedOp::MlaAttention { .. }))
        {
            return Ok(false);
        }
        let (live, gr) = (self.live_arena_ids(), &mut self.graph_replay);
        let blobs: Option<Vec<[u8; 112]>> = (gr.recorded_slot_lm == Some((slot, lm))
            && !gr.patches.is_empty()
            && gr.graph.as_ref().is_some_and(|g| {
                g.is_mutable() && g.is_closed() && g.verify_arena_ids(&live).is_ok()
            }))
        .then(|| {
            gr.patches
                .iter()
                .map(|p| p.pod_bytes_if_compatible(pos as i32))
                .collect()
        })
        .flatten();
        if let Some(blobs) = blobs {
            let upds: Vec<_> = gr.patches.iter().zip(blobs.iter())
                .map(|(p, b)| args!(MutableKernelArgUpdate; command_id: p.cmd_id(), arg_index: 0, value_bytes: b.as_slice()))
                .collect();
            if let Some(g) = gr.graph.as_mut() {
                g.update_mutable_kernel_args(&upds)?;
            }
            gr.recorded_key = Some((slot, pos));
        } else {
            if !self.runtime.supports_mutable_command_list_exp()? {
                return Ok(false);
            }
            let _ = self.record_m1_graph_inner(slot, pos, lm, true)?;
        }
        if !self
            .graph_replay
            .graph
            .as_ref()
            .is_some_and(CommandListGraph::supports_immediate_replay)
        {
            self.runtime.compute()?.synchronize()?;
        }
        let _ = self.replay_decode_step_graph()?;
        Ok(true)
    }

    fn bump_keff(&mut self, m: usize) {
        if let Some(ar) = self.attn_res.as_mut() {
            if ar.moe_top_p < 1.0 && ar.moe_min_k < self.cfg.moe.num_experts_per_tok as usize {
                ar.moe_k_eff_calls += (m * self.program.num_visits()) as u64;
            }
        }
    }

    fn read_attnres_output(
        &mut self,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let av = self.cfg.active_lm_head_vocab as usize;
        let ar = self
            .attn_res
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing AttnRes".into()))?;
        let list = self.runtime.compute()?;
        self.ws.d_misc.copy_d2h(
            &self.ws_arena,
            list,
            &mut self.h_embed_stage,
            ATTNRES_IO_OUT_OFF,
            4,
            None,
            &[],
        )?;
        if want_logits {
            self.ws.d_logits.copy_d2h(
                &self.ws_arena,
                list,
                &mut ar.h_logits_f32,
                0,
                av * 4,
                None,
                &[],
            )?;
        }
        list.synchronize()?;
        let tok = *from_bytes::<i32>(
            &self.h_embed_stage.as_bytes()[ATTNRES_IO_OUT_OFF..ATTNRES_IO_OUT_OFF + 4],
        );
        let logits = want_logits
            .then(|| cast_slice::<u8, f32>(&ar.h_logits_f32.as_bytes()[..av * 4]).to_vec());
        Ok((tok, logits))
    }

    fn finish_attnres_batch_topk64_masked(
        &mut self,
        b: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.finish_attnres_batch_topk64_masked_at(0, b, prepare_mask, out_vals, out_ids)
    }

    fn finish_attnres_batch_topk64_masked_at(
        &mut self,
        base_row: usize,
        b: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let (h, av) = (
            self.cfg.hidden_size as usize,
            (self.cfg.active_lm_head_vocab as usize).min(INKLING_UNPADDED_VOCAB),
        );
        let mut host_mask_words = Vec::new();
        let host_mask_stride = prepare_mask(&mut host_mask_words);
        let ar = self
            .attn_res
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing AttnRes".into()))?;
        let list = self.runtime.compute()?;
        for row in 0..b {
            let r_in = self.ws.d_norm.offset_bytes((base_row + row) * h * 2);
            dispatch_attnres_lm_row(
                &self.catalog,
                list,
                &self.weight_arena,
                &mut self.ws_arena,
                &self.ws,
                &ar.globals.lm_head,
                (r_in, &self.cfg, true),
            )?;
            self.ws.d_logits.copy_d2h(
                &self.ws_arena,
                list,
                &mut ar.h_logits_f32,
                0,
                av * 4,
                None,
                &[],
            )?;
            list.synchronize()?;
            let row_mask =
                host_mask_stride.and_then(|st| host_mask_words.get(row * st..(row + 1) * st));
            let mut ps: Vec<_> = cast_slice::<u8, f32>(&ar.h_logits_f32.as_bytes()[..av * 4])
                .iter()
                .enumerate()
                .filter(|&(i, _)| {
                    row_mask.is_none_or(|rm| {
                        rm.get(i >> 5).is_some_and(|&w| ((w >> (i & 31)) & 1) != 0)
                    })
                })
                .map(|(i, &v)| (v, i as i32))
                .collect();
            let k = LM_VERIFY_TOPK.min(ps.len());
            let cmp = |a: &(f32, i32), b: &(f32, i32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
            if k > 0 {
                ps.select_nth_unstable_by(k - 1, cmp);
                ps[..k].sort_unstable_by(cmp);
            }
            for j in 0..LM_VERIFY_TOPK {
                (
                    out_vals[row * LM_VERIFY_TOPK + j],
                    out_ids[row * LM_VERIFY_TOPK + j],
                ) = ps.get(j).copied().unwrap_or((f32::NEG_INFINITY, -1));
            }
        }
        Ok(())
    }

    /// Records a single-slot `M == 1` [`super::CompiledProgram`] decode step into a Level Zero [`CommandListGraph`].
    pub fn record_decode_step_graph(
        &mut self,
        slot: usize,
        pos: usize,
    ) -> Result<usize, EngineError> {
        if slot >= self.max_slots || pos >= self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "record_decode_step_graph invalid slot={slot} pos={pos}"
            )));
        }
        self.record_m1_graph_inner(
            slot,
            pos,
            CompiledLmMode::LastOnly {
                write_logits_f32: false,
            },
            false,
        )
    }

    /// Replays the recorded [`CommandListGraph`] via `ImmediateExp` or `CommandQueue` fallback.
    pub fn replay_decode_step_graph(&mut self) -> Result<ReplayPath, EngineError> {
        let live = self.live_arena_ids();
        let graph = self
            .graph_replay
            .graph
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("no CommandListGraph recorded".into()))?;
        graph.verify_arena_ids(&live)?;
        if graph.supports_immediate_replay() {
            graph.replay_on_immediate(self.runtime.compute()?, None, &[])?;
            return Ok(ReplayPath::ImmediateExp);
        }
        let ctx = self.runtime.context().clone();
        let q = match self.graph_replay.fallback_queue.as_mut() {
            Some(q) => q,
            None => self
                .graph_replay
                .fallback_queue
                .insert(CommandQueue::new_compute(&ctx)?),
        };
        graph.replay_on_queue(q)?;
        q.synchronize()?;
        Ok(ReplayPath::CommandQueue)
    }

    fn std_lm_slice(&self, rows: usize) -> DevSlice {
        if self.pad_k <= self.cfg.hidden_size as usize {
            self.ws.d_norm
        } else if rows == 1 {
            self.ws.d_norm_pad_m1
        } else {
            self.ws.d_norm_pad
        }
    }

    fn std_lm_row_elems(&self) -> usize {
        self.pad_k.max(self.cfg.hidden_size as usize)
    }

    pub(crate) fn forward_chunk_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        pos_start: usize,
        (compute_last, want_logits, capture_aux): (bool, bool, bool),
        pass: MoePass,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if self.program.is_dhc() {
            return if pass == MoePass::Prefill {
                self.prefill_dhc_chunk_slot(slot, tokens, pos_start, compute_last, want_logits)
            } else {
                self.forward_dhc_single_token_slot(
                    slot,
                    tokens[0],
                    pos_start,
                    super::ops::dhc_exec::SingleTokenDecodeOpts {
                        readout: super::ops::dhc_exec::LogitReadout::from_flags(
                            compute_last,
                            want_logits,
                        ),
                        phase: super::ops::dhc_exec::SingleTokenPhase::Decode,
                        allow_eplb: pass != MoePass::DecodeNoEplb,
                    },
                )
            };
        }
        let m = tokens.len();
        if m == 0
            || m > self.prefill_chunk_m
            || slot >= self.max_slots
            || pos_start + m > self.max_ctx
        {
            return Err(EngineError::Runtime(format!(
                "forward_chunk_slot invalid slot={slot} m={m} pos={pos_start}"
            )));
        }
        self.ensure_mrope_pos_slot(slot, pos_start + m)?;
        if let CompiledKvStore::Paged(kv) = &mut self.kv_store {
            kv.ensure_tokens_slot(slot, self.runtime.compute()?, pos_start + m)?;
        }
        if self.attn_res.is_some() && pos_start == 0 {
            self.reset_slot_sconv_rings(slot)?;
        }
        self.stage_tokens_embed(slot, pos_start, tokens)?;
        let lm = if compute_last {
            CompiledLmMode::LastOnly {
                write_logits_f32: want_logits,
            }
        } else {
            CompiledLmMode::Skip
        };
        if m != 1 || capture_aux || !self.try_run_mutable_graph_m1(slot, pos_start, lm)? {
            self.run_on_compute(
                ExecBatch::Single { slot, m, pos_start },
                lm,
                pass,
                (capture_aux, false, false),
                &[],
                None,
            )?;
        }
        let st = &mut self.cache.slots[slot];
        if pos_start == 0 {
            st.kv_high_water = 0;
        }
        update_l1_cached_tokens(&mut st.cached_tokens, pos_start, tokens);
        st.kv_high_water = if self.program.is_wide_res() {
            pos_start + m
        } else {
            st.kv_high_water.max(pos_start + m)
        };
        self.bump_keff(m);
        if !compute_last {
            self.runtime.compute()?.synchronize()?;
            if let Some(ar) = self.attn_res.as_mut() {
                ar.l1_slots[slot].0.record_prefill(pos_start, tokens, None);
            }
            self.cache.last_slot_argmax[slot] = None;
            return Ok((0, None));
        }
        if pass == MoePass::Prefill
            && self.attn_res.is_some()
            && self
                .moe
                .exec
                .as_ref()
                .is_some_and(|mx| !mx.all_layers_resident())
        {
            self.apply_prompt_hot_fill(false, pos_start + m)?;
        }
        let out = if self.attn_res.is_some() {
            let out = self.read_attnres_output(want_logits)?;
            if let Some(ar) = self.attn_res.as_mut() {
                let l1 = &mut ar.l1_slots[slot].0;
                if m == 1 {
                    l1.record_decode(pos_start, tokens[0], out.0);
                } else {
                    l1.record_prefill(pos_start, tokens, Some(out.0));
                }
            }
            out
        } else {
            self.lm_last_token(self.std_lm_slice(1), self.std_lm_row_elems(), want_logits)?
        };
        self.cache.last_slot_argmax[slot] = Some((pos_start + m, out.0));
        Ok(out)
    }

    pub(crate) fn forward_chunk_slot_masked_topk64(
        &mut self,
        slot: usize,
        tokens: &[i32],
        pos_start: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        if self.program.is_dhc() {
            return self.prefill_dhc_chunk_slot_masked_topk64(
                slot,
                tokens,
                pos_start,
                prepare_mask,
                out_vals,
                out_ids,
            );
        }
        let m = tokens.len();
        if m == 0
            || m > self.prefill_chunk_m
            || slot >= self.max_slots
            || pos_start + m > self.max_ctx
        {
            return Err(EngineError::Runtime(format!(
                "forward_chunk_slot_masked_topk64 invalid slot={slot} m={m} pos={pos_start}"
            )));
        }
        if self.program.is_wide_res() {
            let dim = self.cfg.hidden_size as usize;
            let _ = self.run_wide_trunk_and_readout(tokens, pos_start, true, false, &[])?;
            self.cache.last_slot_argmax[slot] = None;
            return self.lm_topk64_masked(
                self.ws.d_norm.offset_bytes((m - 1) * dim * 2),
                1,
                dim,
                prepare_mask,
                out_vals,
                out_ids,
            );
        }
        self.ensure_mrope_pos_slot(slot, pos_start + m)?;
        if let CompiledKvStore::Paged(kv) = &mut self.kv_store {
            kv.ensure_tokens_slot(slot, self.runtime.compute()?, pos_start + m)?;
        }
        if self.attn_res.is_some() && pos_start == 0 {
            self.reset_slot_sconv_rings(slot)?;
        }
        self.stage_tokens_embed(slot, pos_start, tokens)?;
        let lm = if self.attn_res.is_some() {
            CompiledLmMode::AllRows
        } else {
            CompiledLmMode::LastOnly {
                write_logits_f32: false,
            }
        };
        let pass = if m == 1 {
            MoePass::Decode
        } else {
            MoePass::Prefill
        };
        self.run_on_compute(
            ExecBatch::Single { slot, m, pos_start },
            lm,
            pass,
            (false, false, false),
            &[],
            None,
        )?;
        let st = &mut self.cache.slots[slot];
        if pos_start == 0 {
            st.kv_high_water = 0;
        }
        update_l1_cached_tokens(&mut st.cached_tokens, pos_start, tokens);
        st.kv_high_water = st.kv_high_water.max(pos_start + m);
        self.cache.last_slot_argmax[slot] = None;
        self.bump_keff(m);
        if self.attn_res.is_some() {
            return self.finish_attnres_batch_topk64_masked_at(
                m - 1,
                1,
                prepare_mask,
                out_vals,
                out_ids,
            );
        }
        self.lm_topk64_masked(
            self.std_lm_slice(1),
            1,
            self.std_lm_row_elems(),
            prepare_mask,
            out_vals,
            out_ids,
        )
    }

    pub(crate) fn lm_head_mut(&mut self) -> Result<&mut crate::lm_head::LmHeadDevice, EngineError> {
        self.lm_head
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing LmHead".into()))
    }

    pub(crate) fn lm_last_token(
        &mut self,
        slice: DevSlice,
        row_elems: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let lm_in = slice.as_typed_ref::<u16>(&self.ws_arena, row_elems)?;
        let list = self.runtime.compute()?;
        self.lm_head
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing LmHead".into()))?
            .forward_last_token(&self.catalog, list, lm_in, want_logits)
    }

    pub(crate) fn lm_topk64_masked(
        &mut self,
        slice: DevSlice,
        m: usize,
        row_elems: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        vals: &mut [f32],
        ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let lm_in = slice.as_typed_ref::<u16>(&self.ws_arena, m * row_elems)?;
        let list = self.runtime.compute()?;
        self.lm_head
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing LmHead".into()))?
            .forward_verify_topk64_masked(&self.catalog, list, lm_in, m, prepare_mask, vals, ids)
    }

    fn lm_topk64(
        &mut self,
        slice: DevSlice,
        m: usize,
        row_elems: usize,
        vals: &mut [f32],
        ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.lm_topk64_masked(slice, m, row_elems, &mut |_| None, vals, ids)
    }

    pub(crate) fn copy_last_h_slice_d2h(
        &mut self,
        tok_off: usize,
        count: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let dim = self.cfg.hidden_size as usize;
        let bytes = count * dim * 2;
        let list = self.runtime.compute()?;
        self.ws.d_norm.offset_bytes(tok_off * dim * 2).copy_d2h(
            &self.ws_arena,
            list,
            &mut self.h_embed_stage,
            0,
            bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        Ok(self.h_embed_stage.as_bytes()[..bytes].to_vec())
    }

    /// Runs WideResidual trunk prefill/decode with optional per-block diagnostic probes.
    pub fn forward_with_probes(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        want_logits: bool,
        probe_blocks: &[usize],
    ) -> Result<NemoChonkProbeOutput, EngineError> {
        let (m, dim) = (tokens.len(), self.cfg.hidden_size as usize);
        let probes =
            self.run_wide_trunk_and_readout(tokens, pos_start, true, false, probe_blocks)?;
        let hidden_f16 = if probe_blocks.is_empty() {
            Vec::new()
        } else {
            self.copy_last_h_slice_d2h(0, m)?
        };
        let (next_token, logits) = self.lm_last_token(
            self.ws.d_norm.offset_bytes((m - 1) * dim * 2),
            dim,
            want_logits,
        )?;
        Ok(
            args!(NemoChonkProbeOutput; next_token: next_token, logits: logits, hidden_f16: hidden_f16, probes: probes),
        )
    }

    pub(crate) fn run_wide_trunk_and_readout(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_readout: bool,
        record_gdp_snaps: bool,
        probe_blocks: &[usize],
    ) -> Result<Vec<NemoChonkBlockProbe>, EngineError> {
        let m = tokens.len();
        if m == 0 || m > self.prefill_chunk_m || pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "run_wide_trunk_and_readout invalid m={m} pos={pos_start}"
            )));
        }
        self.stage_tokens_embed(0, pos_start, tokens)?;
        let mut probes = Vec::new();
        let (lm, pass) = (
            if compute_readout {
                CompiledLmMode::AllRows
            } else {
                CompiledLmMode::Skip
            },
            if m == 1 {
                MoePass::Decode
            } else {
                MoePass::Prefill
            },
        );
        self.run_on_compute(
            ExecBatch::Single {
                slot: 0,
                m,
                pos_start,
            },
            lm,
            pass,
            (false, false, record_gdp_snaps),
            probe_blocks,
            (!probe_blocks.is_empty()).then_some(&mut probes),
        )?;
        let st = &mut self.cache.slots[0];
        st.kv_high_water = pos_start + m;
        update_l1_cached_tokens(&mut st.cached_tokens, pos_start, tokens);
        Ok(probes)
    }

    pub(crate) fn reset_wide_state(&mut self) -> Result<(), EngineError> {
        if let Some(mx) = self.moe.exec.as_mut() {
            mx.wait_pending_promo()?;
        }
        self.state_arena.zero_all_slabs(self.runtime.compute()?)?;
        if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            tkv.kv_alloc.reset();
            if let Some(hsk) = tkv.host_sparse_kv.first_mut().and_then(Option::as_mut) {
                hsk.reset(self.max_ctx, false);
            }
        }
        if let Some(mtp) = self.spec.mtp.as_mut() {
            mtp.seq_pos = 0;
        }
        self.cache.slots[0].cached_tokens.clear();
        (
            self.cache.slots[0].kv_high_water,
            self.cache.gdp_ckpt_len,
            self.cache.mtp_ckpt_len,
        ) = (0, 0, 0);
        self.cache.nvme_cache.flush();
        Ok(())
    }

    pub(crate) fn snapshot_gdp_conv_pre(&mut self, chunk_slot: usize) -> Result<(), EngineError> {
        let ((conv_b, _, _), list) = (self.gdp_state_sizes(), self.runtime.compute()?);
        let n_gdp = self.planes.gdp.len();
        let base_off = chunk_slot * n_gdp * conv_b;
        for (i, &[conv_id, _]) in self.planes.gdp.iter().enumerate() {
            self.state_arena.copy_plane_to_arena(
                (conv_id, 0),
                (
                    &mut self.ws_arena,
                    self.ws.d_gdp_snap_conv.offset_bytes(base_off + i * conv_b),
                ),
                list,
                conv_b,
            )?;
        }
        Ok(())
    }

    fn snapshot_gdp_rec_slot(&mut self, snap_idx: usize) -> Result<(), EngineError> {
        let ((_, rec_b, _), list) = (self.gdp_state_sizes(), self.runtime.compute()?);
        for (i, &[_, rec_id]) in self.planes.gdp.iter().enumerate() {
            self.state_arena.copy_plane_to_arena(
                (rec_id, 0),
                (
                    &mut self.ws_arena,
                    self.ws
                        .d_gdp_snap_rec
                        .offset_bytes((i * WIDE_VERIFY_MAX_K + snap_idx) * rec_b),
                ),
                list,
                rec_b,
            )?;
        }
        Ok(())
    }

    pub(crate) fn rollback_gdp_after_verify(
        &mut self,
        pos_start: usize,
        accepted: usize,
        k: usize,
    ) -> Result<(), EngineError> {
        if accepted >= k {
            return Ok(());
        }
        let ((conv_b, rec_b, tap_b), list) = (self.gdp_state_sizes(), self.runtime.compute()?);
        let n_gdp = self.planes.gdp.len();
        let two_chunks = k >= 4;
        for (i, &[conv_id, rec_id]) in self.planes.gdp.iter().enumerate() {
            let snap_rec = self
                .ws
                .d_gdp_snap_rec
                .offset_bytes((i * WIDE_VERIFY_MAX_K + accepted) * rec_b);
            self.state_arena.copy_from_arena_to_plane(
                (rec_id, 0, 0),
                (&self.ws_arena, snap_rec),
                list,
                rec_b,
            )?;
            let snap_conv0 = self.ws.d_gdp_snap_conv.offset_bytes(i * conv_b);
            let snap_conv1 = self.ws.d_gdp_snap_conv.offset_bytes((n_gdp + i) * conv_b);
            if two_chunks && accepted < 4 {
                // Chunk 1 overwrote conv ring taps; restore post-chunk-0 ring first, then roll
                // back taps `(accepted + 1)..=3` to pre-chunk-0 (`snap_conv0`).
                self.state_arena.copy_from_arena_to_plane(
                    (conv_id, 0, 0),
                    (&self.ws_arena, snap_conv1),
                    list,
                    conv_b,
                )?;
                for j in (accepted + 1)..=3 {
                    let s = ((pos_start + j) % 4) * tap_b;
                    self.state_arena.copy_from_arena_to_plane(
                        (conv_id, 0, s),
                        (&self.ws_arena, snap_conv0.offset_bytes(s)),
                        list,
                        tap_b,
                    )?;
                }
            } else {
                let base_snap = if two_chunks { snap_conv1 } else { snap_conv0 };
                for j in (accepted + 1)..=k {
                    let s = ((pos_start + j) % 4) * tap_b;
                    self.state_arena.copy_from_arena_to_plane(
                        (conv_id, 0, s),
                        (&self.ws_arena, base_snap.offset_bytes(s)),
                        list,
                        tap_b,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn transfer_gdp_checkpoint(&mut self, save: bool) -> Result<(), EngineError> {
        let (conv_b, rec_b, _) = self.gdp_state_sizes();
        if save {
            self.cache
                .gdp_ckpt_bytes
                .resize(self.planes.gdp.len() * (conv_b + rec_b), 0);
        }
        if self.cache.h_gdp_ckpt_stage.is_none() {
            self.cache.h_gdp_ckpt_stage = Some(
                self.runtime
                    .alloc_pinned_aligned(rec_b.max(conv_b).max(256))?,
            );
        }
        let stage = self
            .cache
            .h_gdp_ckpt_stage
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing stage".into()))?;
        let (list, mut off) = (self.runtime.compute()?, 0usize);
        for &[conv_id, rec_id] in &self.planes.gdp {
            for (id, len) in [(conv_id, conv_b), (rec_id, rec_b)] {
                if save {
                    self.state_arena
                        .copy_plane_slot_d2h(list, stage, id, 0, len)?;
                    self.cache.gdp_ckpt_bytes[off..off + len]
                        .copy_from_slice(&stage.as_bytes()[..len]);
                } else {
                    self.state_arena.copy_plane_slot_h2d(
                        list,
                        stage,
                        id,
                        0,
                        &self.cache.gdp_ckpt_bytes[off..off + len],
                    )?;
                }
                off += len;
            }
        }
        Ok(())
    }

    pub(crate) fn forward_wide_verify_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.forward_wide_verify_topk64_masked(
            tokens,
            pos_start,
            0,
            &mut |_| None,
            out_vals,
            out_ids,
        )
    }

    pub(crate) fn forward_wide_verify_topk64_masked(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        skip_lm_rows: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        if let Some(mx) = self.moe.exec.as_mut() {
            mx.wait_pending_promo()?;
        }
        let m = tokens.len();
        let lm_rows = m
            .checked_sub(skip_lm_rows)
            .filter(|&n| n > 0 && m <= MAX_VERIFY_M)
            .ok_or_else(|| {
                EngineError::Runtime(format!(
                    "forward_wide_verify_topk64_masked invalid m={m} skip={skip_lm_rows}"
                ))
            })?;
        let dim = self.cfg.hidden_size as usize;
        let dim_b = dim * 2;
        if m <= 4 {
            if m > 1 {
                self.snapshot_gdp_conv_pre(0)?;
            }
            let _ = self.run_wide_trunk_and_readout(tokens, pos_start, true, m > 1, &[])?;
        } else {
            // Split `m = 5..=8` into two <=4 chunks so the 4-tap GDP conv ring has lossless
            // pre-chunk-0 and pre-chunk-1 snapshots while assembling contiguous `ws.d_norm[0..m]`.
            self.snapshot_gdp_conv_pre(0)?;
            let _ = self.run_wide_trunk_and_readout(&tokens[..4], pos_start, true, true, &[])?;
            {
                let list = self.runtime.compute()?;
                self.ws.d_norm.copy_d2d_same_arena(
                    &mut self.ws_arena,
                    self.ws.d_mtp_x,
                    list,
                    4 * dim_b,
                    None,
                    &[],
                )?;
            }
            self.snapshot_gdp_conv_pre(1)?;
            self.snapshot_gdp_rec_slot(3)?;
            let (_, rec_b, _) = self.gdp_state_sizes();
            let orig_snap_rec = self.ws.d_gdp_snap_rec;
            if !orig_snap_rec.is_null() {
                self.ws.d_gdp_snap_rec = orig_snap_rec.offset_bytes(4 * rec_b);
            }
            let chunk1_res =
                self.run_wide_trunk_and_readout(&tokens[4..], pos_start + 4, true, true, &[]);
            self.ws.d_gdp_snap_rec = orig_snap_rec;
            chunk1_res?;
            let list = self.runtime.compute()?;
            self.ws.d_norm.copy_d2d_same_arena(
                &mut self.ws_arena,
                self.ws.d_mtp_x.offset_bytes(4 * dim_b),
                list,
                (m - 4) * dim_b,
                None,
                &[],
            )?;
            self.ws.d_mtp_x.copy_d2d_same_arena(
                &mut self.ws_arena,
                self.ws.d_norm,
                list,
                m * dim_b,
                None,
                &[],
            )?;
        }
        self.lm_topk64_masked(
            self.ws.d_norm.offset_bytes(skip_lm_rows * dim_b),
            lm_rows,
            dim,
            prepare_mask,
            out_vals,
            out_ids,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared Top-64 prefill_aux and verify_batch execution path"
    )]
    pub(crate) fn forward_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        pass: MoePass,
        aux_layer_ids: &[u32],
        capture_aux: bool,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        let m = tokens.len();
        if !(1..=MAX_VERIFY_M).contains(&m) || pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "CompiledEngine verify_batch invalid m={m}, pos={pos_start}"
            )));
        }
        self.ensure_mrope_pos_slot(0, pos_start + m)?;
        let do_aux = capture_aux && !aux_layer_ids.is_empty();
        if do_aux {
            let ctx = self.runtime.context().clone();
            self.spec.aux.ensure_allocated(
                &ctx,
                MAX_VERIFY_M,
                aux_layer_ids,
                self.cfg.hidden_size as usize,
                self.layers.len() + 1,
            )?;
        }
        let record_replay = pass == MoePass::Verify && self.num_gdn_layers > 0;
        if record_replay {
            if self.spec.gdn_rollback.is_none() {
                let ctx = self.runtime.context().clone();
                self.spec.gdn_rollback = Some(GdnSpecRollback::allocate(
                    &ctx,
                    self.runtime.compute()?,
                    &self.cfg,
                    &self.layers,
                    self.num_gdn_layers,
                )?);
            }
            self.snapshot_gdn_slot0()?;
        }
        if pass == MoePass::Verify && self.planes.mamba2.is_some() {
            self.snapshot_mamba2_slot0(tokens)?;
        }
        if let CompiledKvStore::Paged(kv) = &mut self.kv_store {
            kv.ensure_tokens_slot(0, self.runtime.compute()?, pos_start + m)?;
        }
        self.stage_tokens_embed(0, pos_start, tokens)?;
        self.run_on_compute(
            ExecBatch::Single {
                slot: 0,
                m,
                pos_start,
            },
            CompiledLmMode::AllRows,
            pass,
            (do_aux, record_replay, false),
            &[],
            None,
        )?;
        self.lm_topk64(
            self.std_lm_slice(m),
            m,
            self.std_lm_row_elems(),
            out_vals,
            out_ids,
        )?;
        if pass == MoePass::Verify {
            (self.spec.last_verify_pos_start, self.spec.last_verify_m) = (pos_start, m);
        }
        self.cache.last_slot_argmax[0] = out_ids
            .get((m - 1) * LM_VERIFY_TOPK)
            .copied()
            .map(|tok| (pos_start + m, tok));
        Ok(self.spec.aux.addr())
    }

    fn gdn_slot0_addrs(&self) -> Result<(u64, u64), EngineError> {
        let [c_id, r_id] = self
            .planes
            .gdn
            .ok_or_else(|| EngineError::Runtime("missing GDN planes".into()))?;
        let oob = || EngineError::Runtime("missing GDN slot 0".into());
        Ok((
            self.state_arena.slice(c_id, 0).ok_or_else(oob)?.addr(),
            self.state_arena.slice(r_id, 0).ok_or_else(oob)?.addr(),
        ))
    }

    fn snapshot_gdn_slot0(&mut self) -> Result<(), EngineError> {
        let Some(rb) = self
            .spec
            .gdn_rollback
            .as_ref()
            .filter(|_| self.planes.gdn.is_some())
        else {
            return Ok(());
        };
        let (dst, src) = (
            (rb.d_conv_snap.device_addr(), rb.d_rec_snap.device_addr()),
            self.gdn_slot0_addrs()?,
        );
        dispatch_snapshot_gdn_slot0(
            &self.catalog,
            self.runtime.compute()?,
            &self.cfg,
            self.num_gdn_layers,
            src,
            dst,
        )
    }

    fn replay_gdn_slot0(&mut self, n_valid: usize) -> Result<(), EngineError> {
        let (conv0, rec0) = self.gdn_slot0_addrs()?;
        let rb = self
            .spec
            .gdn_rollback
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("missing GdnSpecRollback".into()))?;
        let states = (
            rb.d_conv_snap.device_addr(),
            rb.d_rec_snap.device_addr(),
            conv0,
            rec0,
        );
        let replay = (
            rb.d_replay_qkv.device_addr(),
            rb.d_replay_a.device_addr(),
            rb.d_replay_b.device_addr(),
            rb.d_layer_ptrs.device_addr(),
        );
        dispatch_gdn_restore_and_replay(
            &self.catalog,
            self.runtime.compute()?,
            &self.cfg,
            self.num_gdn_layers,
            states,
            replay,
            (n_valid, self.spec.last_verify_pos_start),
        )
    }

    pub(crate) fn commit_verify(&mut self, n_valid: usize) -> Result<(), EngineError> {
        let prev_m = self.spec.last_verify_m;
        if n_valid > prev_m {
            return Err(EngineError::Runtime(format!(
                "commit_verify n_valid={n_valid} > last_verify_m={prev_m}"
            )));
        }
        let end = self.spec.last_verify_pos_start + n_valid;
        if let CompiledKvStore::Paged(kv) = &mut self.kv_store {
            kv.truncate_to_tokens(end);
        }
        if let Some(dc) = self.cache.dc_box.as_mut() {
            dc.truncate_and_clear(end);
        }
        self.spec.last_verify_m = n_valid;
        if n_valid < prev_m && self.num_gdn_layers > 0 {
            self.replay_gdn_slot0(n_valid)?;
        }
        if let Some(moe_exec) = self.moe.exec.as_mut() {
            let (layers, moe_indices) = (&self.layers, &self.moe.layer_indices);
            moe_exec.commit_verify_routes(
                n_valid,
                &mut self.weight_arena,
                &mut self.runtime,
                |i| match layers[moe_indices[i]].channel_mixer {
                    ChannelMixerWeights::Moe(ref m) => m.experts,
                    ChannelMixerWeights::LatentMoe(ref m) => m.hot,
                    _ => unreachable!("moe_layer_indices invariant"),
                },
            )?;
        }
        if let Some(mamba2_planes) = self.planes.mamba2 {
            self.rollback_mamba2_slot0(mamba2_planes, prev_m, n_valid)?;
        }
        Ok(())
    }

    fn snapshot_mamba2_slot0(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        let Some(mamba2_planes) = self.planes.mamba2 else {
            return Ok(());
        };
        if self.spec.mamba2_rollback.is_none() {
            let ctx = self.runtime.context().clone();
            self.spec.mamba2_rollback = Some(super::ops::mamba2::Mamba2SpecRollback::allocate(
                &ctx,
                &self.state_arena,
                mamba2_planes,
            )?);
        }
        if let Some(rb) = self.spec.mamba2_rollback.as_mut() {
            rb.snapshot_slot0(
                &self.state_arena,
                mamba2_planes,
                self.runtime.compute()?,
                tokens,
            )?;
        }
        Ok(())
    }

    fn rollback_mamba2_slot0(
        &mut self,
        mamba2_planes: [usize; 2],
        prev_m: usize,
        n_valid: usize,
    ) -> Result<(), EngineError> {
        use super::ops::mamba2::{plan_mamba2_commit, Mamba2CommitAction};
        let action = plan_mamba2_commit(prev_m, n_valid, self.spec.last_verify_pos_start);
        if matches!(action, Mamba2CommitAction::NoOp) {
            return Ok(());
        }
        let mut replay_toks = [0i32; MAX_VERIFY_M];
        {
            let rb = self
                .spec
                .mamba2_rollback
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("missing Mamba2SpecRollback".into()))?;
            rb.restore_slot0(
                &mut self.state_arena,
                mamba2_planes,
                self.runtime.compute()?,
            )?;
            replay_toks[..n_valid].copy_from_slice(&rb.verify_tokens()[..n_valid]);
        }
        self.cache.last_slot_argmax[0] = None;
        if let Mamba2CommitAction::RestoreAndReplay { pos_start, n_valid } = action {
            if let CompiledKvStore::Paged(kv) = &mut self.kv_store {
                kv.truncate_to_tokens(pos_start);
                kv.ensure_tokens_slot(0, self.runtime.compute()?, pos_start + n_valid)?;
            }
            if let Some(dc) = self.cache.dc_box.as_mut() {
                dc.truncate_and_clear(pos_start);
            }
            self.stage_tokens_embed(0, pos_start, &replay_toks[..n_valid])?;
            let pass = if n_valid == 1 {
                MoePass::Decode
            } else {
                MoePass::Prefill
            };
            self.run_on_compute(
                ExecBatch::Single {
                    slot: 0,
                    m: n_valid,
                    pos_start,
                },
                CompiledLmMode::Skip,
                pass,
                (false, false, false),
                &[],
                None,
            )?;
        }
        Ok(())
    }

    pub(crate) fn forward_single_decode_masked_topk64(
        &mut self,
        tok: i32,
        pos: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        if self.program.is_dhc() {
            return self.forward_dhc_batch_decode_masked(
                &[0],
                &[tok],
                &[pos],
                prepare_mask,
                out_vals,
                out_ids,
            );
        }
        if self.program.is_wide_res() {
            let _ = self.run_wide_trunk_and_readout(&[tok], pos, true, false, &[])?;
            self.cache.last_slot_argmax[0] = None;
            return self.lm_topk64_masked(
                self.ws.d_norm,
                1,
                self.cfg.hidden_size as usize,
                prepare_mask,
                out_vals,
                out_ids,
            );
        }
        self.forward_batch_decode_masked(&[0], &[tok], &[pos], prepare_mask, out_vals, out_ids)
    }

    pub(crate) fn forward_batch_decode_masked(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        if self.program.is_dhc() {
            return self.forward_dhc_batch_decode_masked(
                slots,
                tokens,
                positions,
                prepare_mask,
                out_vals,
                out_ids,
            );
        }
        let b = slots.len();
        if b == 0
            || b > self.max_slots
            || tokens.len() != b
            || positions.len() != b
            || slots.iter().any(|&s| s >= self.max_slots)
            || positions.iter().any(|&p| p >= self.max_ctx)
        {
            return Err(EngineError::Runtime(format!(
                "CompiledEngine batch_decode invalid b={b}"
            )));
        }
        for (&slot, &pos) in slots.iter().zip(positions) {
            self.ensure_mrope_pos_slot(slot, pos + 1)?;
        }
        if let CompiledKvStore::Paged(kv) = &mut self.kv_store {
            let list = self.runtime.compute()?;
            for i in 0..b {
                kv.ensure_tokens_slot(slots[i], list, positions[i] + 1)?;
            }
        }
        let batch = if b == 1 {
            self.stage_tokens_embed(slots[0], positions[0], tokens)?;
            ExecBatch::Single {
                slot: slots[0],
                m: 1,
                pos_start: positions[0],
            }
        } else {
            self.stage_tokens_embed(0, usize::MAX, tokens)?;
            ExecBatch::Multi { slots, positions }
        };
        self.run_on_compute(
            batch,
            CompiledLmMode::AllRows,
            MoePass::Decode,
            (false, false, false),
            &[],
            None,
        )?;
        for i in 0..b {
            let st = &mut self.cache.slots[slots[i]];
            update_l1_cached_tokens(&mut st.cached_tokens, positions[i], &tokens[i..=i]);
            st.kv_high_water = st.kv_high_water.max(positions[i] + 1);
            self.cache.last_slot_argmax[slots[i]] = None;
        }
        self.bump_keff(b);
        if self.attn_res.is_some() {
            return self.finish_attnres_batch_topk64_masked(b, prepare_mask, out_vals, out_ids);
        }
        self.lm_topk64_masked(
            self.std_lm_slice(b),
            b,
            self.std_lm_row_elems(),
            prepare_mask,
            out_vals,
            out_ids,
        )
    }

    pub(crate) fn forward_batch_decode(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.forward_batch_decode_masked(slots, tokens, positions, &mut |_| None, out_vals, out_ids)
    }

    pub(crate) fn prefix_cache_meta(&self) -> crate::prefix_cache::store::HostCacheMeta {
        use crate::prefix_cache::store::{tiered_external_kv_kind, ExternalKvKind, HostCacheMeta};
        let (vram_kv_cap_tokens, external_kv) = match &self.kv_store {
            CompiledKvStore::Arena { .. } => (self.vram_kv_tokens, ExternalKvKind::None),
            CompiledKvStore::Paged(kv) => (
                self.max_ctx,
                ExternalKvKind::Paged {
                    bytes_per_page: kv.bytes_per_page(),
                },
            ),
            CompiledKvStore::Tiered(tkv) => (
                tkv.qsa_vram_cap_tokens,
                tiered_external_kv_kind(&self.cfg, tkv.kv_quant, tkv.kv_layers.len()),
            ),
        };
        args!(HostCacheMeta; max_ctx: self.max_ctx, vram_kv_cap_tokens: vram_kv_cap_tokens,
            prefill_plan: self.prefill_plan,
            can_rewind_default: self.state_arena.can_rewind_in_place(1, 2) && self.ple.is_none(),
            external_kv: external_kv)
    }

    pub(crate) fn prefix_model_fingerprint(&self, hf_dir: &std::path::Path) -> String {
        use crate::linear_dispatch::WeightQuant;
        use crate::prefix_cache::store::{
            compute_precision_digest, format_moe_pruning_fingerprint, prefill_arith_tag,
        };
        let dir_fp = if self.hf_fingerprint.is_empty() {
            xedeek_model_io::compute_hf_dir_fingerprint(hf_dir)
                .unwrap_or_else(|_| hf_dir.to_string_lossy().into_owned())
        } else {
            self.hf_fingerprint.clone()
        };
        let (ple_tag, ple_q) = self.ple.as_deref().map_or(("none", None), |s| {
            (
                s.backing.mode_name(),
                Some((s.key_proj.quant, s.val_proj.quant)),
            )
        });
        let lm_q = if self.is_dhc() {
            self.dhc_final.lm_head.quant
        } else if let Some(lm) = self.lm_head.as_ref() {
            WeightQuant::from_tensor_dtype(lm.dtype()).unwrap_or(WeightQuant::F16)
        } else {
            self.attn_res
                .as_ref()
                .map_or(WeightQuant::F16, |a| a.globals.lm_head.quant)
        };
        let prec = compute_precision_digest(
            lm_q,
            (
                self.dhc_final.final_dhc.active,
                self.dhc_final.final_dhc.quant,
            ),
            ple_q,
            self.dhc_hc
                .iter()
                .map(|[a, m]| ((a.dhc.active, a.dhc.quant), (m.dhc.active, m.dhc.quant))),
        );
        let moe_p = format_moe_pruning_fingerprint(self.moe.top_p, self.moe.min_k);
        let (kv_q, vcap, mf_tag) = match &self.kv_store {
            CompiledKvStore::Arena { kv_quant, .. } => {
                (*kv_quant, self.vram_kv_tokens, String::new())
            }
            CompiledKvStore::Paged(kv) => (kv.view().kv_quant(), self.max_ctx, String::new()),
            CompiledKvStore::Tiered(tkv) => (
                tkv.kv_quant,
                tkv.qsa_vram_cap_tokens,
                tkv.mflashkv_overlay.as_deref().map_or_default(|o| {
                    format!("|mflashkv={}x{}", o.lookahead_layers, o.total_bytes())
                }),
            ),
        };
        let (ind, gu_dn) = self.moe.exec.as_ref().map_or((false, None), |m| {
            (m.has_indirect_experts(), Some(m.quants()))
        });
        let (arith, sd) = (
            prefill_arith_tag(self.prefill_plan, ind),
            self.state_arena.descriptor_count(),
        );
        let (a, m, e) = (
            self.max_ctx,
            self.cfg.num_hidden_layers,
            self.cfg.hidden_size,
        );
        format!("xedeek-compiled-sa2|dir={dir_fp}|moe={gu_dn:?}|kv={kv_q:?}|ple={ple_tag}|prec={prec:016x}{moe_p}{mf_tag}|ctx={a}|vcap={vcap}|l={m}|h={e}|sd={sd}|arith={arith}")
    }

    pub(crate) fn reset_internal_states(&mut self) -> Result<(), EngineError> {
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.await_pending_snapshot()?;
        }
        if self.is_wide_res() {
            return self.reset_wide_state();
        }
        if let Some(mx) = self.moe.exec.as_mut() {
            mx.reset(true)?;
        }
        if let Some(dc) = self.cache.dc_box.as_mut() {
            dc.reset();
        }
        for slot in 0..self.max_slots {
            self.reset_slot_local(slot)?;
        }
        self.gdn_rec_swapped = false;
        self.reset_moe_k_eff_stats()?;
        self.graph_replay.invalidate();
        (self.spec.last_verify_m, self.spec.last_verify_pos_start) = (0, 0);
        Ok(())
    }

    fn reset_slot_local(&mut self, slot: usize) -> Result<(), EngineError> {
        match &mut self.kv_store {
            CompiledKvStore::Arena { .. } => {}
            CompiledKvStore::Paged(kv) => kv.reset_slot(slot),
            CompiledKvStore::Tiered(tkv) => {
                if let Some(pool) = tkv.kv_pool.as_mut() {
                    pool.pool.reset_slot(slot);
                }
                if slot == 0 {
                    tkv.kv_alloc.reset();
                    self.gdn_rec_swapped = false;
                }
                if let Some(hsk) = tkv.host_sparse_kv[slot].as_mut() {
                    hsk.reset(self.max_ctx, false);
                }
            }
        }
        self.state_arena
            .zero_slot_recurrent(self.runtime.compute()?, slot)?;
        if let Some(ar) = self.attn_res.as_mut() {
            let _ = ar.l1_slots[slot].0.clear_all();
            ar.l1_slots[slot].1.clear();
        }
        self.slot_tok_hist[slot] = [0, 0];
        (
            self.cache.slots[slot],
            self.cache.last_slot_argmax[slot],
            self.slot_multimodal[slot],
        ) = (super::CompiledSlotState::default(), None, None);
        if let Some(dc) = self.cache.dc_box.as_mut() {
            dc.clear_slot(slot);
        }
        self.state_arena.clear_slot_draft_policy(slot);
        Ok(())
    }

    pub(crate) fn reset_internal_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.max_slots {
            return Err(EngineError::Runtime(format!(
                "reset_slot {slot} out of bounds"
            )));
        }
        if let Some(pc) = self.prefix_cache.as_mut() {
            pc.await_pending_snapshot_for_slot(slot)?;
        }
        if self.is_wide_res() {
            return self.reset_wide_state();
        }
        match &self.kv_store {
            CompiledKvStore::Paged(_) => {
                if let Some(mx) = self.moe.exec.as_mut() {
                    if slot == 0 {
                        mx.reset(false)?;
                        (self.spec.last_verify_m, self.spec.last_verify_pos_start) = (0, 0);
                    } else {
                        mx.flush_and_save(None)?;
                    }
                }
            }
            CompiledKvStore::Tiered(_) => {
                if let Some(mx) = self.moe.exec.as_mut() {
                    mx.wait_pending_promo()?;
                    mx.reset_prefill_window(0);
                }
            }
            CompiledKvStore::Arena { .. } => {}
        }
        self.reset_slot_local(slot)?;
        if self
            .graph_replay
            .recorded_key()
            .is_some_and(|(s, _)| s == slot)
        {
            self.graph_replay.invalidate();
        }
        Ok(())
    }
}
