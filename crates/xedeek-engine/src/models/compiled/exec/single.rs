//! Unified single-token decode, chunked prefill, WideResidual probe driver, and Level Zero
//! mutable [`CommandListGraph`] recording/replay across all [`ResidualAdapter`] topologies.

use std::time::Instant;

use bytemuck::{cast_slice, from_bytes};
use xedeek_gpu::{CommandListGraph, CommandQueue, DeviceBuffer, MutableKernelArgUpdate};

use crate::causal_target::DevSlice;
use crate::moe::MoePass;
use crate::ple::runtime::PleTarget;
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

use super::super::{
    args, dispatch_ctx, CompiledDispatchCtx, CompiledEngine, CompiledKvStore, CompiledLmMode,
    ExecBatch, FusedOp, LogitReadout, NemoChonkBlockProbe, NemoChonkProbeOutput, ReplayPath,
    SingleTokenDecodeOpts, SingleTokenPhase, SparseOverrideSource, ATTNRES_IO_OUT_OFF,
};
use super::{dhc_lm_ctx, record_decode_step_into_sink, ResidualAdapter};

impl CompiledEngine {
    fn arena_ids(&self) -> [xedeek_gpu::ArenaId; 3] {
        let (w, s, a) = (&self.weight_arena, &self.state_arena, &self.ws_arena);
        [w.arena_id(), s.arena_id(), a.arena_id()]
    }

    fn record_m1_graph_inner(
        &mut self,
        slot: usize,
        pos: usize,
        lm: CompiledLmMode,
        mut_: bool,
    ) -> Result<usize, EngineError> {
        let (addrs, ctx) = (self.static_addrs(), self.runtime.context().clone());
        let g = match self.graph_replay.graph.as_mut() {
            Some(g) if g.is_mutable() == mut_ => {
                g.reset()?;
                g
            }
            _ => self.graph_replay.graph.insert(if mut_ {
                CommandListGraph::new_mutable_in_order(&ctx)?
            } else {
                CommandListGraph::new_in_order(&ctx)?
            }),
        };
        let mut ps = Vec::new();
        let batch = ExecBatch::Single {
            slot,
            m: 1,
            pos_start: pos,
        };
        let po = mut_.then_some(&mut ps);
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
            po
        );
        let b = record_decode_step_into_sink(self.program.ops_for_m(1), &mut dctx, g)?;
        b.bound_ids().iter().for_each(|&id| g.bind_arena_id(id));
        g.close()?;
        let (n, gr) = (g.launch_count(), &mut self.graph_replay);
        (gr.patches, gr.recorded_slot_lm, gr.recorded_key) =
            (ps, mut_.then_some((slot, lm)), Some((slot, pos)));
        Ok(n)
    }

    fn try_run_mutable_graph_m1(
        &mut self,
        slot: usize,
        pos: usize,
        lm: CompiledLmMode,
    ) -> Result<bool, EngineError> {
        let ne = self.cfg.moe.num_experts as usize;
        let has_mla = self
            .program
            .ops_for_m(1)
            .iter()
            .any(|o| matches!(o, FusedOp::MlaAttention { .. }));
        let partial = self
            .moe
            .exec
            .as_ref()
            .is_some_and(|m| m.runtime_meta().0 < ne);
        let ok = self.graph_replay.policy().should_replay_live()
            && self.residual_adapter() == ResidualAdapter::Standard
            && self.cache.dc_box.is_none()
            && super::super::cfg_supports_mutable_m1_graph(&self.cfg)
            && !matches!(self.kv_store, CompiledKvStore::Paged(_))
            && !partial
            && !has_mla;
        if !ok {
            return Ok(false);
        }
        let (live, gr) = (self.arena_ids(), &mut self.graph_replay);
        let reuse = gr.recorded_slot_lm == Some((slot, lm))
            && !gr.patches.is_empty()
            && gr.graph.as_ref().is_some_and(|g| {
                g.is_mutable() && g.is_closed() && g.verify_arena_ids(&live).is_ok()
            });
        let blobs: Option<Vec<[u8; 112]>> = reuse
            .then(|| {
                gr.patches
                    .iter()
                    .map(|p| p.pod_bytes_if_compatible(pos as i32))
                    .collect()
            })
            .flatten();
        if let Some(blobs) = blobs {
            let upds: Vec<_> = gr.patches.iter().zip(&blobs)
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

    /// Records a single-slot `M == 1` [`super::super::CompiledProgram`] decode step into a Level Zero [`CommandListGraph`].
    pub fn record_decode_step_graph(
        &mut self,
        slot: usize,
        pos: usize,
    ) -> Result<usize, EngineError> {
        if slot >= self.max_slots || pos >= self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "record_graph invalid slot={slot} pos={pos}"
            )));
        }
        let lm = CompiledLmMode::LastOnly {
            write_logits_f32: false,
        };
        self.record_m1_graph_inner(slot, pos, lm, false)
    }

    /// Replays the recorded [`CommandListGraph`] via `ImmediateExp` or `CommandQueue` fallback.
    pub fn replay_decode_step_graph(&mut self) -> Result<ReplayPath, EngineError> {
        let live = self.arena_ids();
        let g = self
            .graph_replay
            .graph
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("no graph".into()))?;
        g.verify_arena_ids(&live)?;
        if g.supports_immediate_replay() {
            g.replay_on_immediate(self.runtime.compute()?, None, &[])?;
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
        g.replay_on_queue(q)?;
        q.synchronize()?;
        Ok(ReplayPath::CommandQueue)
    }

    fn read_attnres_output(&mut self, wl: bool) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let av = self.cfg.active_lm_head_vocab as usize;
        let ar = self
            .attn_res
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("no AR".into()))?;
        let (cl, a, ws, o) = (
            self.runtime.compute()?,
            &self.ws_arena,
            self.ws,
            ATTNRES_IO_OUT_OFF,
        );
        ws.d_misc
            .copy_d2h(a, cl, &mut self.h_embed_stage, o, 4, None, &[])?;
        if wl {
            ws.d_logits
                .copy_d2h(a, cl, &mut ar.h_logits_f32, 0, av * 4, None, &[])?;
        }
        cl.synchronize()?;
        let tok = *from_bytes::<i32>(&self.h_embed_stage.as_bytes()[o..o + 4]);
        let lg = wl.then(|| cast_slice::<u8, f32>(&ar.h_logits_f32.as_bytes()[..av * 4]).to_vec());
        Ok((tok, lg))
    }

    pub(crate) fn lm_last_token(
        &mut self,
        s: DevSlice,
        row: usize,
        wl: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (lm_in, cl) = (
            s.as_typed_ref::<u16>(&self.ws_arena, row)?,
            self.runtime.compute()?,
        );
        let lm = self
            .lm_head
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing LmHead".into()))?;
        lm.forward_last_token(&self.catalog, cl, lm_in, wl)
    }

    pub(super) fn dhc_last_token_lm_head(
        &mut self,
        x: DevSlice,
        wl: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.run_dhc_final_collapse_rows(x, 1)?;
        let vocab = self.cfg.active_lm_head_vocab as usize;
        let (Some(ho), Some(hl)) = (self.h_out_tok.as_mut(), self.h_logits.as_mut()) else {
            return Err(EngineError::Runtime(
                "DHC LM host staging unallocated".into(),
            ));
        };
        dhc_lm_ctx!(self).readout_last_token((ho, hl), vocab, wl)
    }

    fn prepare_chunk<'a>(
        &mut self,
        tag: &str,
        a: ResidualAdapter,
        (slot, pos): (usize, usize),
        toks: &'a [i32],
        pass: MoePass,
    ) -> Result<(&'a [i32], usize), EngineError> {
        let m = toks.len();
        let max_m = if a == ResidualAdapter::Dhc4 {
            self.prefill_plan.chunk_size()
        } else {
            self.prefill_chunk_m
        };
        if m == 0
            || m > max_m
            || slot >= self.max_slots
            || (a != ResidualAdapter::Dhc4 && pos + m > self.max_ctx)
        {
            return Err(EngineError::Runtime(format!(
                "{tag} invalid slot={slot} m={m} pos={pos}"
            )));
        }
        let mut off = 0;
        if a == ResidualAdapter::Dhc4 {
            while toks.len() - off > 1 {
                let Some(k) = self.vram_cap_split(slot, pos + off, toks.len() - off) else {
                    break;
                };
                let sub = &toks[off..off + k];
                self.forward_chunk_slot(slot, sub, pos + off, (false, false, false), pass)?;
                off += k;
            }
        }
        Ok((&toks[off..], pos + off))
    }

    fn run_single_trunk(
        &mut self,
        a: ResidualAdapter,
        (slot, pos): (usize, usize),
        toks: &[i32],
        (lm, pass, aux, clr, graph): (CompiledLmMode, MoePass, bool, bool, bool),
    ) -> Result<(), EngineError> {
        let (m, is_dhc) = (toks.len(), a == ResidualAdapter::Dhc4);
        self.prepare_slot_backing(a, (slot, pos, m))?;
        let clamped = if is_dhc {
            self.clamp_tokens(toks)
        } else {
            Vec::new()
        };
        let run = if is_dhc { clamped.as_slice() } else { toks };
        self.stage_embeddings(a, (slot, pos), run)?;
        let batch = ExecBatch::Single {
            slot,
            m,
            pos_start: pos,
        };
        if is_dhc {
            if m == 1 {
                if let Some(sb) = self.step_bytes.as_ref() {
                    self.step_tracker.record(StepEvent::GpuPass(sb, pos));
                }
            }
            let tt = self.prefill_plan.is_target_tile(m);
            let raw = if m == 1 {
                [true, true, false, false, true, false, false]
            } else {
                [tt, tt, !tt, !tt, tt, tt, tt]
            };
            let fl = self.dhc_flags(raw, None);
            self.run_dhc_program_live(batch, PleTarget::Slot(slot, run, pos), m > 1, pass, fl)?;
        } else if !graph || m != 1 || aux || !self.try_run_mutable_graph_m1(slot, pos, lm)? {
            self.run_on_compute(batch, (lm, pass), (aux, false, false), &[], None)?;
        }
        self.record_slot_progress(a, (slot, pos), run, clr);
        Ok(())
    }

    /// Executes a single-token (`M=1`) forward pass on `slot` for DHC-4 models.
    pub fn forward_dhc_single_token_slot(
        &mut self,
        slot: usize,
        tok_id: i32,
        pos: usize,
        opts: SingleTokenDecodeOpts,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let pass = match (opts.phase, opts.allow_eplb) {
            (SingleTokenPhase::Prefill, _) => MoePass::Prefill,
            (SingleTokenPhase::Decode, true) => MoePass::Decode,
            (SingleTokenPhase::Decode, false) => MoePass::DecodeNoEplb,
        };
        let (comp, wl) = match opts.readout {
            LogitReadout::Skip => (false, false),
            LogitReadout::ArgmaxOnly => (true, false),
            LogitReadout::FullLogits => (true, true),
        };
        self.forward_chunk_slot(slot, &[tok_id], pos, (comp, wl, false), pass)
    }

    pub(crate) fn forward_chunk_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        pos_start: usize,
        (comp, wl, aux): (bool, bool, bool),
        pass: MoePass,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let a = self.residual_adapter();
        let (toks, pos) =
            self.prepare_chunk("forward_chunk_slot", a, (slot, pos_start), tokens, pass)?;
        let m = toks.len();
        let lm = if comp {
            CompiledLmMode::LastOnly {
                write_logits_f32: wl,
            }
        } else {
            CompiledLmMode::Skip
        };
        self.run_single_trunk(a, (slot, pos), toks, (lm, pass, aux, false, true))?;
        if !comp {
            self.runtime.compute()?.synchronize()?;
            if let Some(ar) = self.attn_res.as_mut() {
                ar.l1_slots[slot].0.record_prefill(pos, toks, None);
            }
            if a != ResidualAdapter::Dhc4 {
                self.cache.last_slot_argmax[slot] = None;
            }
            return Ok((0, None));
        }
        let ar_hot = pass == MoePass::Prefill
            && a == ResidualAdapter::AttnRes
            && self
                .moe
                .exec
                .as_ref()
                .is_some_and(|mx| !mx.all_layers_resident());
        if ar_hot {
            self.apply_prompt_hot_fill(false, pos + m)?;
        }
        let out = match a {
            ResidualAdapter::Dhc4 => {
                let t = Instant::now();
                let out = self.dhc_last_token_lm_head(self.dhc_xhc_row_slice(m - 1), wl);
                if m == 1 && pass != MoePass::Prefill {
                    self.step_tracker.record(StepEvent::LmHead(t.elapsed()));
                }
                return out;
            }
            ResidualAdapter::AttnRes => {
                let out = self.read_attnres_output(wl)?;
                if let Some(ar) = self.attn_res.as_mut() {
                    let l1 = &mut ar.l1_slots[slot].0;
                    if m == 1 {
                        l1.record_decode(pos, toks[0], out.0);
                    } else {
                        l1.record_prefill(pos, toks, Some(out.0));
                    }
                }
                out
            }
            ResidualAdapter::Standard | ResidualAdapter::WideRes => {
                let (sl, re) = self.std_lm_in(1);
                self.lm_last_token(sl, re, wl)?
            }
        };
        self.cache.last_slot_argmax[slot] = Some((pos + m, out.0));
        Ok(out)
    }

    pub(crate) fn forward_chunk_slot_masked_topk64(
        &mut self,
        slot: usize,
        tokens: &[i32],
        pos_start: usize,
        prep: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        vals: &mut [f32],
        ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let a = self.residual_adapter();
        let (toks, pos) = self.prepare_chunk(
            "chunk_masked",
            a,
            (slot, pos_start),
            tokens,
            MoePass::Prefill,
        )?;
        let m = toks.len();
        if a == ResidualAdapter::Dhc4 && m == 1 {
            return self.forward_batch_decode_masked(&[slot], toks, &[pos], prep, vals, ids);
        }
        let lm = match a {
            ResidualAdapter::AttnRes | ResidualAdapter::WideRes => CompiledLmMode::AllRows,
            _ => CompiledLmMode::LastOnly {
                write_logits_f32: false,
            },
        };
        let pass = if m == 1 && a != ResidualAdapter::Dhc4 {
            MoePass::Decode
        } else {
            MoePass::Prefill
        };
        self.run_single_trunk(a, (slot, pos), toks, (lm, pass, false, true, false))?;
        self.readout_topk64_masked(a, (m - 1, 1), prep, vals, ids)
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
        let h16 = if probe_blocks.is_empty() {
            Vec::new()
        } else {
            self.copy_last_h_slice_d2h(0, m)?
        };
        let sl = self.ws.d_norm.offset_bytes((m - 1) * dim * 2);
        let (nt, lg) = self.lm_last_token(sl, dim, want_logits)?;
        Ok(args!(NemoChonkProbeOutput; next_token: nt, logits: lg, hidden_f16: h16, probes: probes))
    }

    pub(crate) fn run_wide_trunk_and_readout(
        &mut self,
        tokens: &[i32],
        pos: usize,
        readout: bool,
        gdp_snaps: bool,
        probes_at: &[usize],
    ) -> Result<Vec<NemoChonkBlockProbe>, EngineError> {
        let (m, a) = (tokens.len(), ResidualAdapter::WideRes);
        if m == 0 || m > self.prefill_chunk_m || pos + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "run_wide_trunk invalid m={m} pos={pos}"
            )));
        }
        self.stage_embeddings(a, (0, pos), tokens)?;
        let mut probes = Vec::new();
        let lm = if readout {
            CompiledLmMode::AllRows
        } else {
            CompiledLmMode::Skip
        };
        let pass = if m == 1 {
            MoePass::Decode
        } else {
            MoePass::Prefill
        };
        let batch = ExecBatch::Single {
            slot: 0,
            m,
            pos_start: pos,
        };
        let pout = (!probes_at.is_empty()).then_some(&mut probes);
        self.run_on_compute(
            batch,
            (lm, pass),
            (false, false, gdp_snaps),
            probes_at,
            pout,
        )?;
        self.record_slot_progress(a, (0, pos), tokens, false);
        Ok(probes)
    }
}
