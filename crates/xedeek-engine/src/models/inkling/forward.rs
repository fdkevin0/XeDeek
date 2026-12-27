//! Unified `M=1` decode, chunked prefill (`M<=256`), and dynamic MoE top-p telemetry for
//! `Inkling-2-Mini`.

use std::time::Instant;

use xedeek_core::ModelConfig;
use xedeek_l0::{
    ComputeSink, DeviceArena, InklingAttnPrepStoreQ8Params, InklingControllerV2Params,
    InklingDepthNormParams, InklingF16SoftcapArgmaxArgs, InklingMoeRouterTopkParams,
    InklingOProjSconvResParams, InklingQrgsKvW4a16Params, InklingSconvResBatchedArgs,
    KernelCatalog, LoopKernels, MiscKernels, MoeDownSconvResParams, MoeM1GateUpParams,
    Nvfp4Kernels, SwaAttnDecodeParams, SwaAttnVerifyParams, INKLING_CROSS_PASS_RANK,
    INKLING_SCONV_RING_SLOTS,
};

use crate::causal_target::{DevSlice, ExpertQuant, PrefixRestore, MAX_VERIFY_M};
use crate::kv::nvme_cache::{copy_dev_slice_d2h_chunked, copy_dev_slice_h2d_chunked};
use crate::linear_dispatch::WeightQuant;
use crate::models::causal::{rmsnorm_f16_typed, run_prefill_chunks};
use crate::moe::{
    build_batch_hot_meta_dev, build_prefill_hot_meta_dev, dispatch_grouped_moe_pair,
    resident_prefill_max_groups, GroupedMoeDispatch, GroupedMoeIo, MoeActivation, MoeMetaTarget,
};
use crate::prefix_cache::inkling_l1::LoopedL1RestorePlan;
use crate::telemetry::op_profiler::{
    OP_TAG_ATTN_GQA, OP_TAG_LM_HEAD_ARGMAX, OP_TAG_LOOP_ATTN_RES, OP_TAG_MOE_ROUTER_PACK,
    OP_TAG_MOE_W3_GU, OP_TAG_MOE_W4_DN, OP_TAG_SCONV,
};
use crate::EngineError;

use super::{
    inkling_kv_spec, inkling_ring_spec, InklingGlobals, InklingL1Snapshot, InklingLayerWeights,
    InklingRunner, InklingVisit, InklingWorkspace, INKLING_BATCH_M, INKLING_MAX_MOE_GROUPS,
    INKLING_UNPADDED_VOCAB,
};

const L1_STAGE_BYTES: usize = 4 * 1024 * 1024;

const IO_OUT_OFF: usize = INKLING_BATCH_M * 4;
const IO_KEFF_OFF: usize = (INKLING_BATCH_M + 1) * 4;

/// Output mode for [`dispatch_inkling_forward`] and [`InklingRunner::run_forward`].
#[derive(Clone, Copy)]
pub(crate) enum BatchLmMode {
    /// Intermediate prefill chunk: skip LM head and argmax.
    Skip,
    /// Single-token decode or final prefill chunk: LM head + argmax on last token (`d_out_tokens[0]`).
    LastOnly { write_logits_f32: bool },
}

/// Borrowed execution context shared by live [`InklingRunner`] and offline [`xedeek_l0::RecordingComputeSink`] tests.
pub(crate) struct InklingForwardCtx<'a> {
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) attnres_block_size: usize,
    pub(crate) weight_arena: &'a DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) globals: InklingGlobals,
    pub(crate) layers: &'a [InklingLayerWeights],
    pub(crate) ws: &'a InklingWorkspace,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: usize,
}

#[inline]
const fn opt_addr(cond: bool, addr: u64) -> u64 {
    if cond {
        addr
    } else {
        0
    }
}

impl InklingRunner {
    /// Resets all 48-visit SConv rings and MoE tracking.
    pub fn reset_state(&mut self) -> Result<(), EngineError> {
        let (ring_bytes, kv_ring_bytes) = (
            INKLING_SCONV_RING_SLOTS * self.cfg.hidden_size as usize * 2,
            INKLING_SCONV_RING_SLOTS * self.cfg.kv_dim() as usize * 2,
        );
        let list = self.runtime.compute()?;
        for v in &self.visits {
            for (sl, len) in [
                (v.rings.sconv_ring, ring_bytes),
                (v.rings.mlp_sconv_ring, ring_bytes),
                (v.rings.k_sconv_ring, kv_ring_bytes),
                (v.rings.v_sconv_ring, kv_ring_bytes),
            ] {
                sl.fill_zero(&mut self.workspace_arena, list, len)?;
            }
        }
        self.ws
            .d_moe_k_eff_accum
            .fill_zero(&mut self.workspace_arena, list, 4)?;
        self.moe_k_eff_calls = 0;
        list.synchronize()?;
        let _ = self.l1_index.clear_all();
        self.l1_snapshots.clear();
        Ok(())
    }

    /// Configures dynamic top-p MoE truncation (`top_p = 1.0, min_k = 8` is fixed top-8).
    pub fn set_moe_top_p(&mut self, top_p: f32, min_k: usize) {
        self.moe_top_p = top_p.clamp(0.01, 1.0);
        self.moe_min_k = min_k.clamp(1, self.cfg.moe.num_experts_per_tok as usize);
        let fp = self.current_l1_fingerprint();
        for id in self.l1_index.sync_fingerprint(fp) {
            self.l1_snapshots.remove(&id);
        }
    }

    /// Clears all Inkling L1 prefix tracking and retained ring/SWA snapshots.
    pub fn clear_l1_prefix_cache(&mut self) {
        let _ = self.l1_index.clear_all();
        self.l1_snapshots.clear();
    }

    /// Attempts L1 prefix reuse for `prompt_ids` (0-ms live append/rewind or ring+SWA snapshot).
    pub(crate) fn try_restore_l1_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let fp = self.current_l1_fingerprint();
        let plan = self
            .l1_index
            .plan_restore(prompt_ids, max_restore_tokens, need_logits, fp);
        match plan {
            LoopedL1RestorePlan::ExactGreedy {
                cached_tokens,
                next_token,
            } => {
                let _ = self.l1_index.commit_restore(plan);
                Ok(PrefixRestore {
                    cache_tier: 1,
                    cached_tokens,
                    restore_ms: 0.0,
                    exact_next_token: Some(next_token),
                })
            }
            LoopedL1RestorePlan::LiveAppend { cached_tokens }
            | LoopedL1RestorePlan::LiveRewind {
                keep_tokens: cached_tokens,
                ..
            } => {
                for id in self.l1_index.commit_restore(plan) {
                    self.l1_snapshots.remove(&id);
                }
                Ok(PrefixRestore {
                    cache_tier: 1,
                    cached_tokens,
                    restore_ms: 0.0,
                    exact_next_token: None,
                })
            }
            LoopedL1RestorePlan::SnapshotRestore { id, cached_tokens } => {
                let Some(snap) = self.l1_snapshots.get(&id).cloned() else {
                    return Ok(PrefixRestore::default());
                };
                let t0 = Instant::now();
                self.restore_l1_snapshot(&snap)?;
                for evicted in self.l1_index.commit_restore(plan) {
                    self.l1_snapshots.remove(&evicted);
                }
                Ok(PrefixRestore {
                    cache_tier: 1,
                    cached_tokens,
                    restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    exact_next_token: None,
                })
            }
            LoopedL1RestorePlan::Miss => Ok(PrefixRestore::default()),
        }
    }

    /// Captures a lightweight host snapshot of Inkling's SConv rings + local SWA KV for `tokens`.
    pub(crate) fn save_l1_checkpoint(
        &mut self,
        tokens: &[i32],
        pin_as_root: bool,
    ) -> Result<(), EngineError> {
        let fp = self.current_l1_fingerprint();
        for id in self.l1_index.sync_fingerprint(fp) {
            self.l1_snapshots.remove(&id);
        }
        let Some((new_id, evicted)) = self.l1_index.reserve_snapshot(tokens, pin_as_root) else {
            return Ok(());
        };
        for id in evicted {
            self.l1_snapshots.remove(&id);
        }
        let snap = self.capture_l1_snapshot()?;
        self.l1_snapshots.insert(new_id, snap);
        Ok(())
    }

    fn capture_l1_snapshot(&mut self) -> Result<InklingL1Snapshot, EngineError> {
        if self.h_l1_stage.is_none() {
            self.h_l1_stage = Some(self.runtime.alloc_pinned_aligned(L1_STAGE_BYTES)?);
        }
        let stage = self
            .h_l1_stage
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("Inkling L1 stage buffer missing".into()))?;
        let list = self.runtime.compute()?;
        let rspec = inkling_ring_spec(&self.cfg);
        let ring_visit_bytes =
            rspec.sconv_ring + rspec.mlp_sconv_ring + rspec.k_sconv_ring + rspec.v_sconv_ring;
        let mut rings_bytes = Vec::with_capacity(self.visits.len() * ring_visit_bytes);
        let mut local_kv_bytes = Vec::new();
        for v in &self.visits {
            for (sl, len) in [
                (v.rings.sconv_ring, rspec.sconv_ring),
                (v.rings.mlp_sconv_ring, rspec.mlp_sconv_ring),
                (v.rings.k_sconv_ring, rspec.k_sconv_ring),
                (v.rings.v_sconv_ring, rspec.v_sconv_ring),
            ] {
                copy_dev_slice_d2h_chunked(
                    &self.workspace_arena,
                    list,
                    sl,
                    len,
                    stage,
                    &mut rings_bytes,
                )?;
            }
            if !v.is_global {
                let kspec = inkling_kv_spec(&self.cfg, v.max_kv_slots);
                for (sl, len) in [
                    (v.kv.k_cache, kspec.k_cache),
                    (v.kv.k_scales, kspec.k_scales),
                    (v.kv.v_cache, kspec.v_cache),
                    (v.kv.v_scales, kspec.v_scales),
                ] {
                    copy_dev_slice_d2h_chunked(
                        &self.kv_arena,
                        list,
                        sl,
                        len,
                        stage,
                        &mut local_kv_bytes,
                    )?;
                }
            }
        }
        Ok(InklingL1Snapshot {
            rings_bytes,
            local_kv_bytes,
        })
    }

    fn restore_l1_snapshot(&mut self, snap: &InklingL1Snapshot) -> Result<(), EngineError> {
        if self.h_l1_stage.is_none() {
            self.h_l1_stage = Some(self.runtime.alloc_pinned_aligned(L1_STAGE_BYTES)?);
        }
        let stage = self
            .h_l1_stage
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("Inkling L1 stage buffer missing".into()))?;
        let list = self.runtime.compute()?;
        let rspec = inkling_ring_spec(&self.cfg);
        let (mut r_off, mut kv_off) = (0usize, 0usize);
        for v in &self.visits {
            for (sl, len) in [
                (v.rings.sconv_ring, rspec.sconv_ring),
                (v.rings.mlp_sconv_ring, rspec.mlp_sconv_ring),
                (v.rings.k_sconv_ring, rspec.k_sconv_ring),
                (v.rings.v_sconv_ring, rspec.v_sconv_ring),
            ] {
                let src = snap.rings_bytes.get(r_off..r_off + len).ok_or_else(|| {
                    EngineError::Runtime("Inkling L1 ring snapshot truncated".into())
                })?;
                copy_dev_slice_h2d_chunked(&mut self.workspace_arena, list, sl, src, stage)?;
                r_off += len;
            }
            if !v.is_global {
                let kspec = inkling_kv_spec(&self.cfg, v.max_kv_slots);
                for (sl, len) in [
                    (v.kv.k_cache, kspec.k_cache),
                    (v.kv.k_scales, kspec.k_scales),
                    (v.kv.v_cache, kspec.v_cache),
                    (v.kv.v_scales, kspec.v_scales),
                ] {
                    let src = snap
                        .local_kv_bytes
                        .get(kv_off..kv_off + len)
                        .ok_or_else(|| {
                            EngineError::Runtime("Inkling L1 local KV snapshot truncated".into())
                        })?;
                    copy_dev_slice_h2d_chunked(&mut self.kv_arena, list, sl, src, stage)?;
                    kv_off += len;
                }
            }
        }
        Ok(())
    }

    /// Resets the device dynamic-k accumulator and call counter.
    pub fn reset_moe_k_eff_stats(&mut self) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        self.ws
            .d_moe_k_eff_accum
            .fill_zero(&mut self.workspace_arena, list, 4)?;
        list.synchronize()?;
        self.moe_k_eff_calls = 0;
        Ok(())
    }

    /// Returns the mean effective active experts per MoE call since last reset.
    pub fn read_mean_moe_k_eff(&mut self) -> Result<f64, EngineError> {
        let top_k = self.cfg.moe.num_experts_per_tok as usize;
        if self.moe_top_p >= 1.0 || self.moe_min_k >= top_k || self.moe_k_eff_calls == 0 {
            return Ok(top_k as f64);
        }
        let list = self.runtime.compute()?;
        self.ws.d_moe_k_eff_accum.copy_d2h(
            &self.workspace_arena,
            list,
            &mut self.h_io_buf,
            IO_KEFF_OFF,
            4,
            None,
            &[],
        )?;
        list.synchronize()?;
        let total = i32::from_le_bytes(
            self.h_io_buf.as_bytes()[IO_KEFF_OFF..IO_KEFF_OFF + 4]
                .try_into()
                .map_err(|_| EngineError::Runtime("bad k_eff bytes".into()))?,
        );
        Ok(f64::from(total) / (self.moe_k_eff_calls as f64))
    }

    /// Decodes a single token at `pos`, returning `(argmax_id, optional_logits)`.
    pub fn decode_one_token(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.run_forward(
            &[token_id],
            pos,
            BatchLmMode::LastOnly {
                write_logits_f32: want_logits,
            },
        )?;
        let out = self.read_step_output(want_logits)?;
        self.l1_index.record_decode(pos, token_id, out.0);
        Ok(out)
    }

    /// Processes `prompt_ids` via chunked batched prefill (`M <= 256`) starting at `pos_start`,
    /// skipping the LM head on all prompt tokens except the final token.
    pub fn prefill_tokens(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if pos_start == 0 && !prompt_ids.is_empty() {
            self.reset_state()?;
        }
        let out = run_prefill_chunks(
            "InklingRunner",
            prompt_ids,
            pos_start,
            (self.max_ctx, INKLING_BATCH_M),
            compute_last,
            want_logits,
            |chunk, pos, do_last, do_logits| {
                let mode = if do_last {
                    BatchLmMode::LastOnly {
                        write_logits_f32: do_logits,
                    }
                } else {
                    BatchLmMode::Skip
                };
                self.run_forward(chunk, pos, mode)?;
                if do_last {
                    self.read_step_output(do_logits)
                } else {
                    self.runtime.compute()?.synchronize()?;
                    Ok((0, None))
                }
            },
        )?;
        self.l1_index
            .record_prefill(pos_start, prompt_ids, compute_last.then_some(out.0));
        Ok(out)
    }

    pub(crate) fn run_forward(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        lm_mode: BatchLmMode,
    ) -> Result<(), EngineError> {
        let m = tokens.len();
        if !(1..=INKLING_BATCH_M).contains(&m) || pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "InklingRunner::run_forward invalid m={m}, pos_start={pos_start}"
            )));
        }
        let hidden = self.cfg.hidden_size as usize;
        for (i, &tok) in tokens.iter().enumerate() {
            self.h_io_buf.as_bytes_mut()[i * 4..(i + 1) * 4].copy_from_slice(&tok.to_le_bytes());
        }
        let list = self.runtime.compute()?;
        self.ws.d_tokens.copy_h2d(
            &mut self.workspace_arena,
            list,
            &self.h_io_buf,
            0,
            m * 4,
            None,
            &[],
        )?;
        {
            let embed_ref = self.h_embed_tokens.as_typed_ref::<u16>()?;
            let mut scope = self.workspace_arena.disjoint_scope();
            let ids_ref = self.ws.d_tokens.borrow_ref::<i32>(&mut scope, m)?;
            let norm_out = self.ws.d_norm.borrow_mut::<u16>(&mut scope, m * hidden)?;
            MiscKernels::new(&self.catalog).embed_lookup(
                list,
                embed_ref,
                ids_ref,
                norm_out,
                m as i32,
                hidden as i32,
                None,
                &[],
            )?;
        }
        let mut ctx = InklingForwardCtx {
            catalog: &self.catalog,
            cfg: &self.cfg,
            attnres_block_size: self.attnres_block_size,
            weight_arena: &self.weight_arena,
            ws_arena: &mut self.workspace_arena,
            globals: self.globals,
            layers: &self.layers,
            ws: &self.ws,
            moe_top_p: self.moe_top_p,
            moe_min_k: self.moe_min_k,
        };
        dispatch_inkling_forward(&self.visits, &mut ctx, list, (m, pos_start), lm_mode)?;
        if self.moe_top_p < 1.0 && self.moe_min_k < self.cfg.moe.num_experts_per_tok as usize {
            self.moe_k_eff_calls += (m * self.visits.len()) as u64;
        }
        Ok(())
    }

    pub(crate) fn read_step_output(
        &mut self,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let list = self.runtime.compute()?;
        self.ws.d_out_tokens.copy_d2h(
            &self.workspace_arena,
            list,
            &mut self.h_io_buf,
            IO_OUT_OFF,
            4,
            None,
            &[],
        )?;
        let active_vocab = self.cfg.active_lm_head_vocab as usize;
        if want_logits {
            self.ws.d_logits.copy_d2h(
                &self.workspace_arena,
                list,
                &mut self.h_logits_f32,
                0,
                active_vocab * 4,
                None,
                &[],
            )?;
        }
        list.synchronize()?;
        let tok = i32::from_le_bytes(
            self.h_io_buf.as_bytes()[IO_OUT_OFF..IO_OUT_OFF + 4]
                .try_into()
                .map_err(|_| EngineError::Runtime("bad out_token".into()))?,
        );
        let logits = want_logits.then(|| {
            self.h_logits_f32.as_bytes()[..active_vocab * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        });
        Ok((tok, logits))
    }
}

/// Dispatches the complete `Inkling-2-Mini` forward pass (embed RMSNorm, all looped visits, and
/// optional final LM head + argmax) onto any [`ComputeSink`].
pub(crate) fn dispatch_inkling_forward<S: ComputeSink + ?Sized>(
    visits: &[InklingVisit],
    ctx: &mut InklingForwardCtx<'_>,
    sink: &mut S,
    (m, pos_start): (usize, usize),
    lm_mode: BatchLmMode,
) -> Result<(), EngineError> {
    let hidden = ctx.cfg.hidden_size as usize;
    let track_keff =
        ctx.moe_top_p < 1.0 && ctx.moe_min_k < ctx.cfg.moe.num_experts_per_tok as usize;
    rmsnorm_f16_typed(
        ctx.catalog,
        sink,
        ctx.ws_arena,
        ctx.weight_arena,
        ctx.ws.d_norm,
        ctx.globals.d_embed_norm,
        ctx.ws.d_residual,
        m as i32,
        hidden as i32,
        ctx.cfg.rms_norm_eps,
    )?;

    let (mut block_count, mut has_prior) = (0usize, false);
    for visit in visits {
        let (use_prior, is_boundary) =
            dispatch_visit_pre_attn(ctx, sink, visit, m, &mut block_count, &mut has_prior)?;
        dispatch_visit_qkv_prep(
            ctx,
            sink,
            visit,
            (m, pos_start),
            visit.is_global || use_prior,
        )?;
        dispatch_visit_swa(ctx, sink, visit, (m, pos_start))?;
        if is_boundary {
            block_count += 1;
        }
        dispatch_visit_o_proj(ctx, sink, visit, (m, pos_start), is_boundary)?;
        dispatch_visit_moe_prep(ctx, sink, visit, m, block_count, use_prior, track_keff)?;
        if m == 1 {
            dispatch_visit_moe_m1(ctx, sink, visit, pos_start)?;
        } else {
            dispatch_visit_moe_batched(ctx, sink, visit, (m, pos_start))?;
        }
    }

    let BatchLmMode::LastOnly { write_logits_f32 } = lm_mode else {
        return Ok(());
    };
    dispatch_final_lm_head(ctx, sink, m, block_count, write_logits_f32)
}

impl InklingForwardCtx<'_> {
    fn depth_norm<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        m: usize,
        p: InklingDepthNormParams,
    ) -> Result<(), EngineError> {
        LoopKernels::new(self.catalog).inkling_depth_norm(
            sink,
            &InklingDepthNormParams {
                hidden: self.cfg.hidden_size as i32,
                eps: self.cfg.rms_norm_eps,
                ..p
            },
            m as i32,
        )?;
        Ok(())
    }

    fn controller_v2<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        [x, cp_q, ctrl, norms, out]: [[u64; 3]; 5],
        (n_streams, m): (i32, i32),
    ) -> Result<(), EngineError> {
        let ws = self.ws;
        LoopKernels::new(self.catalog).inkling_controller_v2(
            sink,
            &InklingControllerV2Params {
                x0: x[0],
                x1: x[1],
                x2: x[2],
                saved: ws.d_saved.addr(),
                prior_last: ws.d_prior_last.addr(),
                cp_q0: cp_q[0],
                cp_q1: cp_q[1],
                cp_q2: cp_q[2],
                w_down: ctrl[0],
                w_up_forget: ctrl[1],
                w_up_gain: ctrl[2],
                norm0: norms[0],
                norm1: norms[1],
                norm2: norms[2],
                out0: out[0],
                out1: out[1],
                out2: out[2],
                msg_scratch: ws.d_ctrl_msg.addr(),
                cat_scratch: ws.d_ctrl_cat.addr(),
                d_scratch: ws.d_ctrl_d.addr(),
                n_streams,
                hidden: self.cfg.hidden_size as i32,
                eps: self.cfg.rms_norm_eps,
                ..Default::default()
            },
            m,
        )?;
        Ok(())
    }

    fn sconv_batched<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        (cur_in, w_static, ring, res_in, out): (u64, u64, u64, Option<u64>, u64),
        (m, pos_start): (usize, usize),
    ) -> Result<(), EngineError> {
        LoopKernels::new(self.catalog).inkling_sconv_res_batched(
            sink,
            &InklingSconvResBatchedArgs {
                cur_in,
                w_static,
                ring,
                res_in,
                out,
                hidden: self.cfg.hidden_size as i32,
                batch_m: m as i32,
                pos_imm: pos_start as i32,
                pos_dev: None,
            },
        )?;
        Ok(())
    }
}

fn dispatch_loop_pass_prep<S: ComputeSink + ?Sized>(
    ctx: &mut InklingForwardCtx<'_>,
    sink: &mut S,
    pass_idx: usize,
    m: usize,
    block_count: &mut usize,
    has_prior: &mut bool,
) -> Result<(), EngineError> {
    let hidden = ctx.cfg.hidden_size as usize;
    let m_hidden_bytes = m * hidden * 2;
    let ws = ctx.ws;
    if pass_idx == 0 {
        ws.d_residual.copy_d2d_same_arena(
            ctx.ws_arena,
            ws.d_prelude,
            sink,
            m_hidden_bytes,
            None,
            &[],
        )?;
        return Ok(());
    }
    ws.d_block_states
        .offset_bytes(2 * m_hidden_bytes)
        .copy_d2d_same_arena(ctx.ws_arena, ws.d_saved, sink, m_hidden_bytes, None, &[])?;
    ctx.depth_norm(
        sink,
        m,
        InklingDepthNormParams {
            x: ws.d_residual.addr(),
            out0: ws.d_prior_last.addr(),
            n_out: 1,
            ..Default::default()
        },
    )?;
    ws.d_prelude.copy_d2d_same_arena(
        ctx.ws_arena,
        ws.d_residual,
        sink,
        m_hidden_bytes,
        None,
        &[],
    )?;
    *block_count = 1;
    *has_prior = true;
    Ok(())
}

fn dispatch_visit_pre_attn<S: ComputeSink + ?Sized>(
    ctx: &mut InklingForwardCtx<'_>,
    sink: &mut S,
    visit: &InklingVisit,
    m: usize,
    block_count: &mut usize,
    has_prior: &mut bool,
) -> Result<(bool, bool), EngineError> {
    let (hidden, m_i32) = (ctx.cfg.hidden_size as usize, m as i32);
    let (loop_start, loop_end) = (
        ctx.cfg.residual.loop_start_layer as usize,
        ctx.cfg.residual.loop_end_layer as usize,
    );
    let (phys_l, is_global) = (visit.phys_layer, visit.is_global);
    let is_loop = phys_l >= loop_start && phys_l < loop_end;
    if is_loop && phys_l == loop_start {
        dispatch_loop_pass_prep(ctx, sink, visit.pass_idx, m, block_count, has_prior)?;
    }

    let use_prior = is_loop && *has_prior;
    let is_boundary = phys_l.is_multiple_of(ctx.attnres_block_size.max(1));
    let lw = &ctx.layers[phys_l];
    let ws = ctx.ws;
    let partial_out = opt_addr(
        is_boundary,
        ws.d_block_states
            .offset_bytes(*block_count * m * hidden * 2)
            .addr(),
    );
    sink.set_profile_tag(OP_TAG_LOOP_ATTN_RES);
    ctx.depth_norm(
        sink,
        m,
        InklingDepthNormParams {
            x: ws.d_residual.addr(),
            blocks: ws.d_block_states.addr(),
            n_blocks: *block_count as i32,
            queries: opt_addr(phys_l > 0, lw.attnres_q.addr()),
            norm0: opt_addr(!use_prior, lw.in_norms[0].addr()),
            norm1: opt_addr(!use_prior && is_global, lw.in_norms[1].addr()),
            norm2: opt_addr(!use_prior && is_global, lw.in_norms[2].addr()),
            out0: if !is_global && use_prior {
                ws.d_conv_out.addr()
            } else {
                ws.d_attn_in_0.addr()
            },
            out1: opt_addr(is_global, ws.d_attn_in_1.addr()),
            out2: opt_addr(is_global, ws.d_attn_in_2.addr()),
            partial_out,
            n_out: if is_global { 3 } else { 1 },
            ..Default::default()
        },
    )?;

    if use_prior {
        let loc = phys_l - loop_start;
        let x = if is_global {
            [
                ws.d_attn_in_0.addr(),
                ws.d_attn_in_1.addr(),
                ws.d_attn_in_2.addr(),
            ]
        } else {
            [ws.d_conv_out.addr(); 3]
        };
        let cp_q = [
            ctx.globals
                .d_cross_pass_q
                .offset_bytes(2 * loc * hidden * 4)
                .addr(),
            ctx.globals
                .d_cross_pass_kv_q
                .offset_bytes(2 * loc * hidden * 4)
                .addr(),
            ctx.globals
                .d_cross_pass_kv_q
                .offset_bytes((2 * loc + 1) * hidden * 4)
                .addr(),
        ];
        let norms = if is_global {
            lw.in_norms.map(DevSlice::addr)
        } else {
            [lw.in_norms[0].addr(); 3]
        };
        ctx.controller_v2(
            sink,
            [
                x,
                cp_q,
                lw.ctrl.map(DevSlice::addr),
                norms,
                [
                    ws.d_attn_in_0.addr(),
                    ws.d_attn_in_1.addr(),
                    ws.d_attn_in_2.addr(),
                ],
            ],
            (3, m_i32),
        )?;
    }
    Ok((use_prior, is_boundary))
}

fn dispatch_visit_qkv_prep<S: ComputeSink + ?Sized>(
    ctx: &mut InklingForwardCtx<'_>,
    sink: &mut S,
    visit: &InklingVisit,
    (m, pos_start): (usize, usize),
    distinct_inputs: bool,
) -> Result<(), EngineError> {
    let (hidden, kv_dim) = (ctx.cfg.hidden_size as usize, ctx.cfg.kv_dim() as usize);
    let lw = &ctx.layers[visit.phys_layer];
    let ws = ctx.ws;
    let loop_k = LoopKernels::new(ctx.catalog);
    let in_q = ws.d_attn_in_0;
    let (in_k, in_v) = if distinct_inputs {
        (ws.d_attn_in_1, ws.d_attn_in_2)
    } else {
        (in_q, in_q)
    };
    let qrgs_rows = lw.qkv.out_features;
    sink.set_profile_tag(OP_TAG_ATTN_GQA);
    if m == 1
        && [lw.qkv.quant, lw.wk.quant, lw.wv.quant]
            .into_iter()
            .all(|q| q == WeightQuant::W4A16G128)
    {
        loop_k.inkling_qrgs_kv_w4a16(
            sink,
            &InklingQrgsKvW4a16Params {
                in_q: in_q.addr(),
                in_k: in_k.addr(),
                in_v: in_v.addr(),
                qrgs_w: lw.qkv.w.addr(),
                qrgs_s: lw.qkv.s.addr(),
                wk_w: lw.wk.w.addr(),
                wk_s: lw.wk.s.addr(),
                wv_w: lw.wv.w.addr(),
                wv_s: lw.wv.s.addr(),
                qrgs_out: ws.d_qrgs.addr(),
                k_out: ws.d_k_proj.addr(),
                v_out: ws.d_v_proj.addr(),
                ..Default::default()
            },
            qrgs_rows,
            kv_dim as i32,
            hidden as i32,
        )?;
    } else {
        for (w, io) in [
            (&lw.qkv, (in_q, ws.d_qrgs)),
            (&lw.wk, (in_k, ws.d_k_proj)),
            (&lw.wv, (in_v, ws.d_v_proj)),
        ] {
            w.linear_f16(
                ctx.catalog,
                sink,
                ctx.weight_arena,
                ctx.ws_arena,
                io,
                m as i32,
            )?;
        }
    }

    let d_rel = if lw.d_rel_proj > 0 { lw.d_rel_proj } else { 16 };
    for i in 0..m {
        loop_k.inkling_attn_prep_store_q8(
            sink,
            &InklingAttnPrepStoreQ8Params {
                qrgs: ws.d_qrgs.offset_bytes(i * qrgs_rows as usize * 2).addr(),
                k_proj: ws.d_k_proj.offset_bytes(i * kv_dim * 2).addr(),
                v_proj: ws.d_v_proj.offset_bytes(i * kv_dim * 2).addr(),
                in_k: opt_addr(visit.is_global, in_k.addr() + (i * hidden * 2) as u64),
                in_v: opt_addr(visit.is_global, in_v.addr() + (i * hidden * 2) as u64),
                k_sconv_w: lw.sconv[1].addr(),
                v_sconv_w: lw.sconv[2].addr(),
                k_sconv_proj: opt_addr(visit.is_global, lw.sconv[3].addr()),
                v_sconv_proj: opt_addr(visit.is_global, lw.sconv[4].addr()),
                k_ring: visit.rings.k_sconv_ring.addr(),
                v_ring: visit.rings.v_sconv_ring.addr(),
                q_clip_scale: lw.q_clip_scale.addr(),
                rel_clip_scale: lw.rel_clip_scale.addr(),
                k_cache: visit.kv.k_cache.addr(),
                k_scales: visit.kv.k_scales.addr(),
                v_cache: visit.kv.v_cache.addr(),
                v_scales: visit.kv.v_scales.addr(),
                num_heads: ctx.cfg.num_attention_heads as i32,
                num_kv_heads: ctx.cfg.num_key_value_heads as i32,
                head_dim: ctx.cfg.head_dim as i32,
                d_rel,
                hidden: hidden as i32,
                max_kv_slots: visit.max_kv_slots as i32,
                pos_imm: (pos_start + i) as i32,
                qk_clip: ctx.cfg.mixer.qk_clip,
                rel_clip: ctx.cfg.mixer.rel_pos_clip,
                eps: ctx.cfg.rms_norm_eps,
                ..Default::default()
            },
            visit.is_global,
        )?;
    }
    Ok(())
}

fn dispatch_visit_swa<S: ComputeSink + ?Sized>(
    ctx: &InklingForwardCtx<'_>,
    sink: &mut S,
    visit: &InklingVisit,
    (m, pos_start): (usize, usize),
) -> Result<(), EngineError> {
    let (q_dim, n_heads, n_kv) = (
        ctx.cfg.q_dim() as i32,
        ctx.cfg.num_attention_heads as i32,
        ctx.cfg.num_key_value_heads as i32,
    );
    let lw = &ctx.layers[visit.phys_layer];
    let loop_k = LoopKernels::new(ctx.catalog);
    let qrgs_rows = lw.qkv.out_features;
    let d_rel = if lw.d_rel_proj > 0 { lw.d_rel_proj } else { 16 };
    let r_dim = n_heads * d_rel;
    let qrgs_a = ctx.ws.d_qrgs.addr();
    let (r_in, gate_in, sinks) = (
        qrgs_a + (q_dim * 2) as u64,
        qrgs_a + ((q_dim + r_dim) * 2) as u64,
        qrgs_a + ((q_dim + r_dim + q_dim) * 2) as u64,
    );
    let eff_swa = if visit.is_global {
        0
    } else {
        ctx.cfg.mixer.swa_window_size as i32
    };
    if m == 1 {
        loop_k.swa_attn_decode(
            sink,
            &SwaAttnDecodeParams {
                q_in: qrgs_a,
                r_in,
                gate_in,
                k_cache: visit.kv.k_cache.addr(),
                v_cache: visit.kv.v_cache.addr(),
                k_scales: visit.kv.k_scales.addr(),
                v_scales: visit.kv.v_scales.addr(),
                rel_logits_proj: lw.rel_bias.addr(),
                sinks,
                out: ctx.ws.d_attn_out.addr(),
                pos_imm: pos_start as i32,
                swa_window: eff_swa,
                d_rel,
                max_kv_slots: visit.max_kv_slots as i32,
                rel_ext: lw.rel_buckets,
                is_global: u32::from(visit.is_global),
                ..Default::default()
            },
            (n_heads, n_kv),
            0,
            None,
            &[],
        )?;
    } else {
        loop_k.swa_attn_verify(
            sink,
            &SwaAttnVerifyParams {
                q_in: qrgs_a,
                r_in,
                gate_in,
                k_cache: visit.kv.k_cache.addr(),
                v_cache: visit.kv.v_cache.addr(),
                k_scales: visit.kv.k_scales.addr(),
                v_scales: visit.kv.v_scales.addr(),
                rel_logits_proj: lw.rel_bias.addr(),
                sinks,
                out: ctx.ws.d_attn_out.addr(),
                num_heads: n_heads,
                pos_start: pos_start as i32,
                swa_window: eff_swa,
                q_stride: qrgs_rows,
                r_stride: qrgs_rows,
                gate_stride: qrgs_rows,
                sinks_stride: qrgs_rows,
                d_rel,
                max_kv_slots: visit.max_kv_slots as i32,
                rel_ext: lw.rel_buckets,
                is_global: u32::from(visit.is_global),
                ..Default::default()
            },
            (m as i32, n_kv),
            0,
            None,
            &[],
        )?;
    }
    Ok(())
}

fn dispatch_visit_o_proj<S: ComputeSink + ?Sized>(
    ctx: &mut InklingForwardCtx<'_>,
    sink: &mut S,
    visit: &InklingVisit,
    (m, pos_start): (usize, usize),
    is_boundary: bool,
) -> Result<(), EngineError> {
    let lw = &ctx.layers[visit.phys_layer];
    let ws = ctx.ws;
    let res_addr = (!is_boundary).then_some(ws.d_residual.addr());
    sink.set_profile_tag(OP_TAG_ATTN_GQA);
    if m == 1 && lw.o_proj.quant == WeightQuant::W4A16G128 {
        LoopKernels::new(ctx.catalog).inkling_o_proj_sconv_res(
            sink,
            &InklingOProjSconvResParams {
                x: ws.d_attn_out.addr(),
                o_w: lw.o_proj.w.addr(),
                o_s: lw.o_proj.s.addr(),
                w_static: lw.sconv[0].addr(),
                ring: visit.rings.sconv_ring.addr(),
                res_in: res_addr.unwrap_or(0),
                out: ws.d_res_post_attn.addr(),
                hidden: ctx.cfg.hidden_size as i32,
                q_dim: ctx.cfg.q_dim() as i32,
                pos_imm: pos_start as i32,
                ..Default::default()
            },
        )?;
    } else {
        lw.o_proj.linear_f16(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            (ws.d_attn_out, ws.d_conv_out),
            m as i32,
        )?;
        sink.set_profile_tag(OP_TAG_SCONV);
        ctx.sconv_batched(
            sink,
            (
                ws.d_conv_out.addr(),
                lw.sconv[0].addr(),
                visit.rings.sconv_ring.addr(),
                res_addr,
                ws.d_res_post_attn.addr(),
            ),
            (m, pos_start),
        )?;
    }
    Ok(())
}

fn dispatch_visit_moe_prep<S: ComputeSink + ?Sized>(
    ctx: &InklingForwardCtx<'_>,
    sink: &mut S,
    visit: &InklingVisit,
    m: usize,
    block_count: usize,
    use_prior: bool,
    track_keff: bool,
) -> Result<(), EngineError> {
    let (hidden, m_i32, rank) = (
        ctx.cfg.hidden_size as usize,
        m as i32,
        INKLING_CROSS_PASS_RANK as usize,
    );
    let lw = &ctx.layers[visit.phys_layer];
    let ws = ctx.ws;
    let loop_k = LoopKernels::new(ctx.catalog);

    sink.set_profile_tag(OP_TAG_LOOP_ATTN_RES);
    ctx.depth_norm(
        sink,
        m,
        InklingDepthNormParams {
            x: ws.d_res_post_attn.addr(),
            blocks: ws.d_block_states.addr(),
            n_blocks: block_count as i32,
            queries: lw.mlp_query.addr(),
            norm0: opt_addr(!use_prior, lw.mlp_norm.addr()),
            out0: if use_prior {
                ws.d_conv_out.addr()
            } else {
                ws.d_norm.addr()
            },
            n_out: 1,
            ..Default::default()
        },
    )?;
    if use_prior {
        let loc = visit.phys_layer - (ctx.cfg.residual.loop_start_layer as usize);
        ctx.controller_v2(
            sink,
            [
                [ws.d_conv_out.addr(), 0, 0],
                [
                    ctx.globals
                        .d_cross_pass_q
                        .offset_bytes((2 * loc + 1) * hidden * 4)
                        .addr(),
                    0,
                    0,
                ],
                [
                    lw.ctrl[0].offset_bytes(3 * rank * (2 * hidden) * 2).addr(),
                    lw.ctrl[1].offset_bytes(3 * rank * hidden * 2).addr(),
                    lw.ctrl[2].offset_bytes(3 * rank * hidden * 2).addr(),
                ],
                [lw.mlp_norm.addr(), 0, 0],
                [ws.d_norm.addr(), 0, 0],
            ],
            (1, m_i32),
        )?;
    }

    sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    loop_k.inkling_moe_router_topk(
        sink,
        &InklingMoeRouterTopkParams {
            x: ws.d_norm.addr(),
            router_weight: lw.router_w.addr(),
            router_bias: lw.router_bias.addr(),
            logits_scratch: ws.d_router_logits.addr(),
            out_expert_ids: ws.d_expert_ids.addr(),
            out_expert_weights: ws.d_expert_weights.addr(),
            k_eff_accum: opt_addr(track_keff, ws.d_moe_k_eff_accum.addr()),
            num_experts: ctx.cfg.moe.num_experts as i32,
            hidden: hidden as i32,
            top_k: ctx.cfg.moe.num_experts_per_tok as i32,
            min_k: ctx.moe_min_k as i32,
            top_p: ctx.moe_top_p,
            route_scale: ctx.cfg.moe.route_scale,
            ..Default::default()
        },
        m_i32,
    )?;
    Ok(())
}

fn dispatch_visit_moe_m1<S: ComputeSink + ?Sized>(
    ctx: &InklingForwardCtx<'_>,
    sink: &mut S,
    visit: &InklingVisit,
    pos_start: usize,
) -> Result<(), EngineError> {
    let (h_i32, top_k, moe_inter) = (
        ctx.cfg.hidden_size as i32,
        ctx.cfg.moe.num_experts_per_tok as i32,
        ctx.cfg.moe.moe_intermediate_size as i32,
    );
    let lw = &ctx.layers[visit.phys_layer];
    let ws = ctx.ws;
    let gu_p = MoeM1GateUpParams {
        x: ws.d_norm.addr(),
        experts_qw: lw.experts.gu_qw.addr(),
        experts_sc: lw.experts.gu_sc.addr(),
        experts_global_scales: lw.experts.gu_gs.addr(),
        active_expert_ids: ws.d_expert_ids.addr(),
        out_mid: ws.d_moe_mid.addr(),
        inter: moe_inter,
        act_p0: ctx.cfg.moe.swiglu_gate_cap,
        act_p1: ctx.cfg.moe.swiglu_up_cap,
        ..Default::default()
    };
    let dn_p = MoeDownSconvResParams {
        x_mid: ws.d_moe_mid.addr(),
        experts_qw: lw.experts.dn_qw.addr(),
        experts_sc: lw.experts.dn_sc.addr(),
        experts_global_scales: lw.experts.dn_gs.addr(),
        active_expert_ids: ws.d_expert_ids.addr(),
        active_expert_weights: ws.d_expert_weights.addr(),
        w_static: lw.sconv[5].addr(),
        ring: visit.rings.mlp_sconv_ring.addr(),
        res_in: ws.d_res_post_attn.addr(),
        out: ws.d_residual.addr(),
        num_active: top_k,
        hidden: h_i32,
        inter: moe_inter,
        pos_imm: pos_start as i32,
        ..Default::default()
    };
    if lw.experts_quant == ExpertQuant::Nvfp4G16 {
        let nv = Nvfp4Kernels::new(ctx.catalog);
        sink.set_profile_tag(OP_TAG_MOE_W3_GU);
        nv.moe_nvfp4_gate_up_swiglu(sink, &gu_p, (top_k, h_i32), 0, None, &[])?;
        sink.set_profile_tag(OP_TAG_MOE_W4_DN);
        nv.moe_nvfp4_down_sconv_res(sink, &dn_p, 0, None, &[])?;
    } else {
        let loop_k = LoopKernels::new(ctx.catalog);
        sink.set_profile_tag(OP_TAG_MOE_W3_GU);
        loop_k.inkling_moe_gate_up_swiglu(sink, &gu_p, top_k, h_i32)?;
        sink.set_profile_tag(OP_TAG_MOE_W4_DN);
        loop_k.inkling_moe_down_sconv_res(sink, &dn_p)?;
    }
    Ok(())
}

fn dispatch_visit_moe_batched<S: ComputeSink + ?Sized>(
    ctx: &InklingForwardCtx<'_>,
    sink: &mut S,
    visit: &InklingVisit,
    (m, pos_start): (usize, usize),
) -> Result<(), EngineError> {
    let (num_experts, top_k) = (
        ctx.cfg.moe.num_experts as usize,
        ctx.cfg.moe.num_experts_per_tok as usize,
    );
    let lw = &ctx.layers[visit.phys_layer];
    let ws = ctx.ws;
    let meta = if m <= MAX_VERIFY_M {
        build_batch_hot_meta_dev(
            ctx.catalog,
            sink,
            (ws.d_expert_ids.addr(), ws.d_expert_weights.addr(), None),
            ws.d_slot_table_id.addr(),
            ws.d_dev_hot_batch_meta.addr(),
            (m, top_k),
        )?
    } else {
        let max_groups =
            resident_prefill_max_groups(m, top_k, num_experts).min(INKLING_MAX_MOE_GROUPS);
        build_prefill_hot_meta_dev(
            ctx.catalog,
            sink,
            (ws.d_expert_ids.addr(), ws.d_expert_weights.addr(), None),
            ws.d_slot_table_id.addr(),
            MoeMetaTarget::Flat {
                base: ws.d_prefill_moe_meta.addr(),
                max_groups: INKLING_MAX_MOE_GROUPS,
                max_m: INKLING_BATCH_M,
            },
            (m, num_experts, top_k, max_groups),
        )?
    };
    dispatch_grouped_moe_pair(
        ctx.catalog,
        sink,
        &GroupedMoeDispatch {
            quants: (lw.experts_quant, lw.experts_quant),
            activation: MoeActivation::SwiGlu {
                gate_cap: ctx.cfg.moe.swiglu_gate_cap,
                up_cap: ctx.cfg.moe.swiglu_up_cap,
            },
            weights: lw.experts.addrs(),
            meta,
            io: GroupedMoeIo {
                x: ws.d_norm.addr(),
                mid: ws.d_moe_mid.addr(),
                pair_out: ws.d_moe_pair_out.addr(),
                y: ws.d_conv_out.addr(),
                ..Default::default()
            },
            m: m as i32,
            hidden: ctx.cfg.hidden_size as i32,
            inter: ctx.cfg.moe.moe_intermediate_size as i32,
            ..Default::default()
        },
        None,
    )?;
    ctx.sconv_batched(
        sink,
        (
            ws.d_conv_out.addr(),
            lw.sconv[5].addr(),
            visit.rings.mlp_sconv_ring.addr(),
            Some(ws.d_res_post_attn.addr()),
            ws.d_residual.addr(),
        ),
        (m, pos_start),
    )
}

fn dispatch_final_lm_head<S: ComputeSink + ?Sized>(
    ctx: &mut InklingForwardCtx<'_>,
    sink: &mut S,
    m: usize,
    block_count: usize,
    write_logits_f32: bool,
) -> Result<(), EngineError> {
    let hidden = ctx.cfg.hidden_size as usize;
    let active_vocab = ctx.cfg.active_lm_head_vocab as i32;
    let argmax_vocab = active_vocab.min(INKLING_UNPADDED_VOCAB as i32);
    let loop_k = LoopKernels::new(ctx.catalog);
    sink.set_profile_tag(OP_TAG_LOOP_ATTN_RES);
    ctx.depth_norm(
        sink,
        m,
        InklingDepthNormParams {
            x: ctx.ws.d_residual.addr(),
            blocks: ctx.ws.d_block_states.addr(),
            n_blocks: block_count as i32,
            queries: ctx.globals.d_output_query.addr(),
            norm0: ctx.globals.d_final_norm.addr(),
            out0: ctx.ws.d_norm.addr(),
            n_out: 1,
            ..Default::default()
        },
    )?;
    let lm_in = ctx.ws.d_norm.offset_bytes((m - 1) * hidden * 2);
    sink.set_profile_tag(OP_TAG_LM_HEAD_ARGMAX);
    ctx.globals.lm_head.linear_f16(
        ctx.catalog,
        sink,
        ctx.weight_arena,
        ctx.ws_arena,
        (lm_in, ctx.ws.d_logits_f16),
        1,
    )?;
    loop_k.inkling_f16_softcap_argmax(
        sink,
        &InklingF16SoftcapArgmaxArgs {
            logits_f16: ctx.ws.d_logits_f16.addr(),
            logits_f32_out: write_logits_f32.then_some(ctx.ws.d_logits.addr()),
            out_token: ctx.ws.d_out_tokens.addr(),
            draft_vocab_map: None,
            argmax_vals: ctx.ws.d_argmax_vals.addr(),
            argmax_idxs: ctx.ws.d_argmax_idxs.addr(),
            active_vocab,
            argmax_vocab,
            softcap: ctx.cfg.residual.final_logit_softcap,
        },
    )?;
    Ok(())
}
