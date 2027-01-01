//! Async BCS EPLB expert swap submission, promotion synchronization, verify-route commit,
//! and prompt hot-fill residency updates for [`MoeExecutor`].

use std::path::Path;

use xedeek_gpu::{DeviceArena, L0Runtime};

use crate::moe::cold::{stage_and_copy_expert_swap, ExpertSwapBuffers, HotExpertSlices};
use crate::moe::loader::SwapExecMode;
use crate::policy::hot_order::save_persisted_hot_order;
use crate::policy::residency::prompt_fill_swap_budget;
use crate::policy::SwapDecision;
use crate::EngineError;

use super::MoeExecutor;

impl MoeExecutor {
    pub(super) fn submit_swaps(
        &mut self,
        swaps: &[SwapDecision],
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        mut mode_for: impl FnMut(usize) -> SwapExecMode,
        hot_for_layer: impl Fn(usize) -> HotExpertSlices,
    ) -> Result<(), EngineError> {
        for (i, &dec) in swaps.iter().enumerate() {
            let hot = hot_for_layer(dec.layer_idx as usize);
            self.submit_swap(dec, &hot, weight_arena, runtime, mode_for(i))?;
        }
        Ok(())
    }

    pub(crate) fn commit_verify_routes(
        &mut self,
        n_valid: usize,
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        hot_for_layer: impl Fn(usize) -> HotExpertSlices,
    ) -> Result<(), EngineError> {
        let is_packed = self.packed.is_some();
        if !is_packed && self.all_layers_resident() {
            self.verify_routes.clear_pending();
            return Ok(());
        }
        let any_hot = (0..self.cfg.num_moe_layers).any(|l| self.layer_hot_cap(l) > 0);
        let enable_eplb = self.cfg.enable_eplb && (is_packed || any_hot);
        let swaps = self
            .verify_routes
            .commit_and_plan(
                &mut self.residency,
                self.cfg.num_moe_layers,
                self.cfg.top_k,
                n_valid,
                enable_eplb,
            )?
            .to_vec();
        if n_valid > 0 {
            for l in 0..self.cfg.num_moe_layers {
                self.eplb_pacing.record_decode_step(l);
            }
        }
        let mode = if is_packed {
            SwapExecMode::VerifyCopy
        } else {
            SwapExecMode::DeferredCopy {
                wait_hot_moe: false,
                emit_barrier: false,
            }
        };
        self.submit_swaps(&swaps, weight_arena, runtime, |_| mode, hot_for_layer)
    }

    pub(super) fn sync_promo_barrier(
        &mut self,
        runtime: &mut L0Runtime,
    ) -> Result<(), EngineError> {
        if std::mem::take(&mut self.promo_ev_pending) {
            runtime.compute()?.barrier(None, &[&self.ev_promo])?;
        }
        Ok(())
    }

    pub(crate) fn wait_pending_promo(&mut self) -> Result<(), EngineError> {
        self.finish_pending_promotion(None)?;
        if std::mem::take(&mut self.promo_ev_pending) {
            self.ev_promo.wait()?;
        }
        if let Some(sw) = self.split_wave.as_mut() {
            sw.wait_banks_idle()?;
        }
        Ok(())
    }

    pub(crate) fn flush_and_save(&mut self, path: Option<&Path>) -> Result<(), EngineError> {
        self.finish_pending_promotion(None)?;
        if let Some(p) = path {
            let _ = save_persisted_hot_order(p, &self.residency);
        }
        Ok(())
    }

    pub(crate) fn reset(&mut self, clear_prefill_window: bool) -> Result<(), EngineError> {
        self.finish_pending_promotion(None)?;
        if clear_prefill_window {
            self.residency.reset_prefill_window(0);
        }
        self.verify_routes.clear_pending();
        Ok(())
    }

    pub(crate) fn apply_prompt_hot_fill(
        &mut self,
        from_sketch: bool,
        prompt_tokens: usize,
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        hot_for_layer: impl Fn(usize) -> HotExpertSlices,
    ) -> Result<(), EngineError> {
        if !self.cfg.enable_eplb || !self.residency.has_prompt_hot_fill_candidates(from_sketch) {
            return Ok(());
        }
        let is_cold = !from_sketch && self.residency.is_cold_warmup();
        let mut swaps = Vec::new();
        for l in 0..self.cfg.num_moe_layers {
            let lcap = self.layer_hot_cap(l);
            let max_sw = if lcap == 0 || lcap >= self.cfg.num_experts {
                0
            } else {
                prompt_fill_swap_budget(lcap, prompt_tokens, is_cold)
            };
            if max_sw > 0 {
                self.residency
                    .plan_prompt_hot_fill(l as u32, max_sw, &mut swaps, from_sketch)?;
                if !swaps.is_empty() {
                    self.eplb_pacing.mark_rebalanced(l);
                    self.submit_swaps(
                        &swaps,
                        weight_arena,
                        runtime,
                        |_| SwapExecMode::PromptFill,
                        &hot_for_layer,
                    )?;
                }
            }
        }
        self.wait_pending_promo()
    }

    pub(super) fn finish_pending_promotion(
        &mut self,
        next_layer: Option<usize>,
    ) -> Result<(), EngineError> {
        let Some(sw) = self.pending_promo else {
            return Ok(());
        };
        if next_layer.is_none_or(|l| l == sw.layer_idx as usize) {
            self.ev_promo.wait()?;
        } else if !self.ev_promo.is_complete()? {
            return Ok(());
        }
        self.residency.finish_swap(&sw)?;
        self.pending_promo = None;
        Ok(())
    }

    /// Executes one EPLB expert swap across `Hybrid` or `Direct` cold banks on compute or copy queue.
    pub(crate) fn submit_swap(
        &mut self,
        dec: SwapDecision,
        hot: &HotExpertSlices,
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        mode: SwapExecMode,
    ) -> Result<(), EngineError> {
        self.wait_pending_promo()?;
        let (moe_idx, eid) = (dec.layer_idx as usize, dec.promote_expert as usize);
        let hot_slots = self.layer_hot_cap(moe_idx);
        let (gq, dq) = self.layer_quants(moe_idx);
        let nvfp4 = self.cfg.swap_nvfp4_flags(gq, dq);
        let layer_lens = self.layer_lens(moe_idx);
        let bank = self
            .cold_layers
            .get_mut(moe_idx)
            .ok_or_else(|| EngineError::Runtime(format!("cold layer {moe_idx} OOB")))?;
        let (phys_hot, payload) = bank.swap_target(hot, eid, hot_slots, layer_lens, nvfp4)?;
        let (use_copy, wait_hot_moe, emit_barrier) = match mode {
            SwapExecMode::PromptFill | SwapExecMode::DecodeCompute => (false, false, false),
            SwapExecMode::VerifyCopy => (true, false, false),
            SwapExecMode::DeferredCopy {
                wait_hot_moe,
                emit_barrier,
            } => (true, wait_hot_moe, emit_barrier),
        };
        if emit_barrier {
            self.ev_hot_moe.reset()?;
            runtime.compute()?.barrier(Some(&self.ev_hot_moe), &[])?;
        }
        let wait_ev = [&self.ev_hot_moe];
        let mut bufs = ExpertSwapBuffers {
            weight_arena,
            list: if use_copy {
                runtime.copy()?
            } else {
                runtime.compute()?
            },
            h_promo_stage: &mut self.h_promo_stage,
            slot_table: self
                .d_slot_table
                .as_mut()
                .map(|d| (self.h_slot_table.as_mut_slice(), d)),
            ev_promo: &self.ev_promo,
        };
        let swap = self.residency.prepare_swap(&dec)?;
        stage_and_copy_expert_swap(
            &swap,
            &phys_hot,
            payload,
            &mut bufs,
            if wait_hot_moe { &wait_ev } else { &[] },
        )?;
        match mode {
            SwapExecMode::PromptFill => {
                swap.commit(true);
                self.promo_ev_pending = true;
            }
            SwapExecMode::DecodeCompute | SwapExecMode::VerifyCopy => {
                swap.begin();
                self.residency.finish_swap(&dec)?;
                self.promo_ev_pending = true;
            }
            SwapExecMode::DeferredCopy { .. } => {
                swap.begin();
                self.pending_promo = Some(dec);
            }
        }
        self.eplb_pacing.record_swap(dec);
        Ok(())
    }
}
