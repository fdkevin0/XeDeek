//! Zero-`Box<dyn>` static [`FusedOp`] interpreter, continuous-batching `B > 1` decode, and
//! live Level Zero mutable [`CommandListGraph`] recording/replay for [`CompiledEngine`].

use bytemuck::{cast_slice, from_bytes};
use xedeek_l0::{
    CommandListGraph, CommandQueue, ComputeSink, DeviceBuffer, GraphArenaBindings, MiscKernels,
    MutableKernelArgUpdate,
};

use crate::causal_target::DevSlice;
use crate::lm_head::LM_VERIFY_TOPK;
use crate::model_loader::stage_embed_to_dev;
use crate::models::causal::{update_l1_cached_tokens, validate_batch_decode};
use crate::EngineError;

use super::ops::{dispatch_attnres_lm_row, dispatch_fused_op, CompiledBackend};
use super::{
    args, CompiledDispatchCtx, CompiledEngine, CompiledLmMode, CompiledStaticAddrs, ExecBatch,
    FusedOp, SparseOverrideSource, ATTNRES_IO_OUT_OFF, INKLING_UNPADDED_VOCAB,
};

/// Level Zero graph replay transport actually executed by [`CompiledEngine::replay_decode_step_graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayPath {
    /// Replayed via `zeCommandListImmediateAppendCommandListsExp` on the immediate list.
    ImmediateExp,
    /// Replayed via `zeCommandQueueExecuteCommandLists` fallback queue.
    CommandQueue,
}

macro_rules! dispatch_ctx {
    ($s:expr, $addrs:expr, $batch:expr, $lm:expr, $patches:expr) => {
        args!(CompiledDispatchCtx; catalog: &$s.catalog, cfg: &$s.cfg, weight_arena: &mut $s.weight_arena,
            state_arena: &$s.state_arena, ws_arena: &mut $s.ws_arena, norm_weights: &$s.norm_weights,
            layers: &$s.layers, kv_planes: &$s.kv_planes, ws: &$s.ws, addrs: $addrs,
            sparse_overrides: $s.dc_box.as_ref().map_or(SparseOverrideSource::None, SparseOverrideSource::DcBox),
            pad_k: $s.pad_k, prefill_chunk_m: $s.prefill_chunk_m, batch: $batch, lm_mode: $lm,
            attn_res: $s.attn_res.as_ref().map(super::AttnResRuntime::exec_ctx), mutable_patches: $patches)
    };
}

/// Executes a pre-compiled static `&[FusedOp]` tape directly onto any [`ComputeSink`].
pub(crate) fn execute_program<S: ComputeSink + ?Sized>(
    ops: &[FusedOp],
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
) -> Result<(), EngineError> {
    let mut b = CompiledBackend::Sink(sink);
    ops.iter()
        .try_for_each(|&op| dispatch_fused_op(op, ctx, &mut b))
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
        args!(CompiledStaticAddrs;
            rope_cos: self.static_bufs.first().map_or(0, DeviceBuffer::device_addr),
            rope_sin: self.static_bufs.get(1).map_or(0, DeviceBuffer::device_addr),
            page_table: self.static_bufs.get(2).map_or(0, DeviceBuffer::device_addr),
            slot_table: self.moe_exec.d_slot_table_addr())
    }

    fn live_arena_ids(&self) -> [xedeek_l0::ArenaId; 3] {
        [
            self.weight_arena.arena_id(),
            self.state_arena.arena_id(),
            self.ws_arena.arena_id(),
        ]
    }

    fn stage_tokens_embed(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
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
            let ti = self.ws.d_tokens.borrow_ref::<i32>(&mut sc, m)?;
            let out = self.ws.d_norm.borrow_mut::<u16>(&mut sc, m * h)?;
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
    ) -> Result<(), EngineError> {
        let (addrs, ops) = (self.static_addrs(), self.program.ops_for_m(batch.m()));
        let mut dctx = dispatch_ctx!(self, addrs, batch, lm, None);
        let mut backend: CompiledBackend<'_> =
            CompiledBackend::Live(&mut self.runtime, &mut self.moe_exec);
        ops.iter()
            .try_for_each(|&op| dispatch_fused_op(op, &mut dctx, &mut backend))?;
        self.moe_exec.flush_and_save(None)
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
        let mut dctx = dispatch_ctx!(self, addrs, batch, lm, mutable.then_some(&mut patches));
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
            || self.dc_box.is_some()
            || self.moe_exec.runtime_meta().0 < self.cfg.moe.num_experts as usize
            || self
                .program
                .ops_for_m(1)
                .iter()
                .any(|o| matches!(o, FusedOp::MlaAttention { .. }))
        {
            return Ok(false);
        }
        let live = self.live_arena_ids();
        let gr = &mut self.graph_replay;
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
            let upds: Vec<_> = gr.patches.iter().zip(blobs.iter()).map(|(p, b)| {
                args!(MutableKernelArgUpdate; command_id: p.cmd_id(), arg_index: 0, value_bytes: b.as_slice())
            }).collect();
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

    fn finish_attnres_batch_topk64(
        &mut self,
        b: usize,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let (h, av) = (
            self.cfg.hidden_size as usize,
            (self.cfg.active_lm_head_vocab as usize).min(INKLING_UNPADDED_VOCAB),
        );
        let ar = self
            .attn_res
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing AttnRes".into()))?;
        let list = self.runtime.compute()?;
        for row in 0..b {
            let r_in = self.ws.d_norm.offset_bytes(row * h * 2);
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
            let mut ps: Vec<_> = cast_slice::<u8, f32>(&ar.h_logits_f32.as_bytes()[..av * 4])
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i as i32))
                .collect();
            let (k, cmp) = (
                LM_VERIFY_TOPK.min(ps.len()),
                |a: &(f32, i32), b: &(f32, i32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)),
            );
            ps.select_nth_unstable_by(k.saturating_sub(1), cmp);
            ps[..k].sort_unstable_by(cmp);
            for (j, &(v, id)) in ps[..k].iter().enumerate() {
                (
                    out_vals[row * LM_VERIFY_TOPK + j],
                    out_ids[row * LM_VERIFY_TOPK + j],
                ) = (v, id);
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

    pub(crate) fn forward_chunk_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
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
        if self.attn_res.is_some() && pos_start == 0 {
            self.reset_slot_sconv_rings(slot)?;
        }
        self.stage_tokens_embed(tokens)?;
        let lm = if compute_last {
            CompiledLmMode::LastOnly {
                write_logits_f32: want_logits,
            }
        } else {
            CompiledLmMode::Skip
        };
        if m != 1 || !self.try_run_mutable_graph_m1(slot, pos_start, lm)? {
            self.run_on_compute(ExecBatch::Single { slot, m, pos_start }, lm)?;
        }
        let st = &mut self.slots[slot];
        if pos_start == 0 {
            st.kv_high_water = 0;
        }
        update_l1_cached_tokens(&mut st.cached_tokens, pos_start, tokens);
        st.kv_high_water = st.kv_high_water.max(pos_start + m);
        self.bump_keff(m);
        if !compute_last {
            self.runtime.compute()?.synchronize()?;
            if let Some(ar) = self.attn_res.as_mut() {
                ar.l1_slots[slot].0.record_prefill(pos_start, tokens, None);
            }
            return Ok((0, None));
        }
        if self.attn_res.is_some() {
            let out = self.read_attnres_output(want_logits)?;
            if let Some(ar) = self.attn_res.as_mut() {
                let l1 = &mut ar.l1_slots[slot].0;
                if m == 1 {
                    l1.record_decode(pos_start, tokens[0], out.0);
                } else {
                    l1.record_prefill(pos_start, tokens, Some(out.0));
                }
            }
            return Ok(out);
        }
        let lm_in = self
            .std_lm_slice(1)
            .as_typed_ref::<u16>(&self.ws_arena, self.pad_k)?;
        let list = self.runtime.compute()?;
        let lmh = self
            .lm_head
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing LmHead".into()))?;
        lmh.forward_last_token(&self.catalog, list, lm_in, want_logits)
    }

    pub(crate) fn forward_batch_decode(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let b = validate_batch_decode(
            "CompiledEngine",
            slots,
            tokens,
            positions,
            self.max_slots,
            self.max_ctx,
        )?;
        self.stage_tokens_embed(tokens)?;
        self.run_on_compute(
            ExecBatch::Multi { slots, positions },
            CompiledLmMode::AllRows,
        )?;
        for i in 0..b {
            let st = &mut self.slots[slots[i]];
            update_l1_cached_tokens(&mut st.cached_tokens, positions[i], &tokens[i..=i]);
            st.kv_high_water = st.kv_high_water.max(positions[i] + 1);
        }
        if self.attn_res.is_some() {
            self.bump_keff(b);
            self.finish_attnres_batch_topk64(b, out_vals, out_ids)?;
            if let Some(ar) = self.attn_res.as_mut() {
                for i in 0..b {
                    ar.l1_slots[slots[i]].0.record_decode(
                        positions[i],
                        tokens[i],
                        out_ids[i * LM_VERIFY_TOPK],
                    );
                }
            }
            return Ok(());
        }
        let lm_in = self
            .std_lm_slice(b)
            .as_typed_ref::<u16>(&self.ws_arena, b * self.pad_k)?;
        let list = self.runtime.compute()?;
        let lmh = self
            .lm_head
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing LmHead".into()))?;
        lmh.forward_verify_topk64(&self.catalog, list, lm_in, b, out_vals, out_ids)
    }
}
