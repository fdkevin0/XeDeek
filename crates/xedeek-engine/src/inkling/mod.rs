//! Looped `Inkling-2-Mini` runner and built-in 3L `DSparkMtpDrafter`.

pub(crate) mod dspark;
pub(crate) mod forward;
pub(crate) mod kernels;
pub(crate) mod kernels_dspark;
pub(crate) mod kernels_moe;
pub(crate) mod loader;
pub(crate) mod state;
pub(crate) mod verify;

use std::time::Instant;

use crate::policy::PromptLookupIndex;
use xedeek_core::ModelConfig;
use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_target::{CausalTarget, CustomSpecOutput, SpeculativeStats, MAX_VERIFY_M};
use crate::EngineError;

use state::INKLING_BATCH_M;
pub use state::{InklingLoadOptions, InklingRunner};

impl InklingRunner {
    /// Model configuration parsed from HuggingFace `config.json`.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Maximum supported sequence length.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Returns `true` when the built-in 3L DSpark MTP drafter is loaded.
    #[must_use]
    pub const fn has_dspark_mtp(&self) -> bool {
        self.dspark.is_some()
    }

    /// Target weight + KV + workspace VRAM in bytes.
    #[must_use]
    pub const fn target_vram_bytes(&self) -> u64 {
        self.weight_vram_bytes + self.kv_vram_bytes + self.workspace_vram_bytes
    }

    /// Total DSpark drafter VRAM in bytes (`0` if not loaded).
    #[must_use]
    pub fn dspark_vram_bytes(&self) -> u64 {
        self.dspark.as_ref().map_or(0, |d| {
            d.weight_vram_bytes + d.kv_vram_bytes + d.ws_vram_bytes
        })
    }

    /// Lossless greedy speculative decoding using built-in 3L DSpark MTP + `PromptLookupIndex`.
    pub fn generate_spec_dspark(
        &mut self,
        prompt_ids: &[i32],
        max_new_tokens: usize,
        draft_k: usize,
        use_prompt_lookup: bool,
        eos_id: i32,
        mut on_batch: impl FnMut(&[i32]) -> bool,
    ) -> Result<(Vec<i32>, SpeculativeStats), EngineError> {
        if !self.has_dspark_mtp() {
            return Err(EngineError::Runtime(
                "DSpark MTP drafter is not loaded".into(),
            ));
        }
        if prompt_ids.is_empty() || max_new_tokens == 0 {
            return Err(EngineError::Runtime(
                "generate_spec_dspark requires non-empty prompt and max_new_tokens > 0".into(),
            ));
        }
        let clamped_k = draft_k.clamp(1, MAX_VERIFY_M - 1);
        let mut stats = SpeculativeStats::default();

        if let Some(ds) = self.dspark.as_mut() {
            ds.capture_taps = true;
        }
        let res = self.run_dspark_loop(
            prompt_ids,
            max_new_tokens,
            clamped_k,
            use_prompt_lookup,
            eos_id,
            &mut stats,
            &mut on_batch,
        );
        if let Some(ds) = self.dspark.as_mut() {
            ds.capture_taps = false;
        }
        let _ = self.runtime.compute().and_then(|l| l.synchronize());
        res.map(|gen| (gen, stats))
    }

    fn run_dspark_loop(
        &mut self,
        prompt_ids: &[i32],
        max_new_tokens: usize,
        clamped_k: usize,
        use_prompt_lookup: bool,
        eos_id: i32,
        stats: &mut SpeculativeStats,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Vec<i32>, EngineError> {
        let t_pre0 = Instant::now();
        let (mut next_tok, _) = self.prefill_tokens(prompt_ids, 0, true, false)?;
        stats.prefill_ms = t_pre0.elapsed().as_secs_f64() * 1000.0;

        let mut lookup = PromptLookupIndex::new();
        if use_prompt_lookup {
            for &t in prompt_ids {
                lookup.push(t);
            }
            lookup.push(next_tok);
        }

        let mut generated = Vec::with_capacity(max_new_tokens);
        generated.push(next_tok);
        if !on_batch(&[next_tok]) {
            stats.cancelled = true;
            return Ok(generated);
        }

        let mut cur_pos = prompt_ids.len();
        let t_dec0 = Instant::now();
        let (mut draft_buf, mut verify_in, mut verify_out) = (
            [0i32; MAX_VERIFY_M],
            [0i32; MAX_VERIFY_M],
            [0i32; MAX_VERIFY_M],
        );

        while generated.len() < max_new_tokens && cur_pos < self.max_ctx {
            if eos_id >= 0 && next_tok == eos_id {
                break;
            }
            let remaining = max_new_tokens - generated.len();
            let max_k = (MAX_VERIFY_M - 1)
                .min(remaining.saturating_sub(1))
                .min(self.max_ctx.saturating_sub(cur_pos + 1));
            if max_k < 1 {
                if let Some(ds) = self.dspark.as_mut() {
                    ds.capture_taps = false;
                }
                let (tok, _) = self.decode_one_token(next_tok, cur_pos, false)?;
                generated.push(tok);
                stats.total_emitted += 1;
                if !on_batch(&[tok]) {
                    stats.cancelled = true;
                }
                break;
            }

            let td0 = Instant::now();
            let mut k = if use_prompt_lookup {
                lookup.match_draft(clamped_k.min(max_k), max_k, &mut draft_buf)
            } else {
                0
            };
            let from_lookup = k > 0;
            if k == 0 {
                k = clamped_k.min(max_k);
                self.draft_dspark_block(next_tok, cur_pos, k, &mut draft_buf)?;
            }
            stats.draft_ms += td0.elapsed().as_secs_f64() * 1000.0;

            let m = k + 1;
            verify_in[0] = next_tok;
            verify_in[1..m].copy_from_slice(&draft_buf[..k]);

            let tv0 = Instant::now();
            self.verify_batch(&verify_in[..m], cur_pos, &mut verify_out[..m])?;
            let mut accepted = 0usize;
            while accepted < k && verify_out[accepted] == draft_buf[accepted] {
                accepted += 1;
            }
            if accepted < k {
                self.restore_swa_kv(cur_pos + accepted + 1, k - accepted)?;
            }
            self.commit_dspark_ctx(accepted + 1, INKLING_BATCH_M, cur_pos)?;
            stats.verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;

            stats.verify_rounds += 1;
            if from_lookup {
                stats.lookup_rounds += 1;
                stats.lookup_accepted += accepted;
            }
            stats.total_draft_proposed += k;
            stats.total_draft_accepted += accepted;

            let emit_start = generated.len();
            let mut hit_eos = false;
            for &tok in &verify_out[..=accepted] {
                generated.push(tok);
                if use_prompt_lookup {
                    lookup.push(tok);
                }
                next_tok = tok;
                cur_pos += 1;
                stats.total_emitted += 1;
                if (eos_id >= 0 && tok == eos_id)
                    || generated.len() >= max_new_tokens
                    || cur_pos >= self.max_ctx
                {
                    hit_eos = eos_id >= 0 && tok == eos_id;
                    break;
                }
            }
            if !on_batch(&generated[emit_start..]) {
                stats.cancelled = true;
                break;
            }
            if hit_eos {
                break;
            }
        }
        stats.decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        Ok(generated)
    }
}

impl CausalTarget for InklingRunner {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let vram_used_bytes = self.target_vram_bytes() + self.dspark_vram_bytes();
        let has_nvfp4 = self.layers.iter().any(|lw| {
            lw.experts_gu_quant == xedeek_core::TensorDType::Nvfp4G16
                || lw.experts_dn_quant == xedeek_core::TensorDType::Nvfp4G16
        });
        let has_w4a16 = self.layers.iter().any(|lw| {
            lw.experts_gu_quant == xedeek_core::TensorDType::W4A16G128
                || lw.experts_dn_quant == xedeek_core::TensorDType::W4A16G128
        });
        let moe_quant = match (has_nvfp4, has_w4a16) {
            (true, true) => "mixed_nvfp4_w4a16",
            (true, false) => "nvfp4_g16",
            _ => "w4a16_g128",
        };
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: self.cfg.num_experts as i32,
            num_experts: self.cfg.num_experts as i32,
            moe_quant: moe_quant.into(),
            vram_used_bytes,
            vram_cap_bytes: vram_used_bytes,
            dflash2_enabled: self.has_dspark_mtp(),
        }
    }

    fn load_ms(&self) -> f64 {
        self.load_ms
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.runtime.enter_idle().map_err(EngineError::from)
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        InklingRunner::reset_state(self)
    }

    fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.prefill_tokens(prompt_ids, pos_start, compute_last, want_logits)
    }

    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.decode_one_token(token_id, pos, want_logits)
    }

    fn has_custom_speculative(&self) -> bool {
        self.has_dspark_mtp()
    }

    fn generate_custom_speculative(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<CustomSpecOutput>, EngineError> {
        if !self.has_dspark_mtp() || !req.sampling.is_pure_greedy() || max_gen <= 1 {
            return Ok(None);
        }
        let (generated, stats) =
            self.generate_spec_dspark(&req.prompt_ids, max_gen, 7, true, req.eos_id, on_batch)?;
        Ok(Some(CustomSpecOutput {
            generated,
            stats,
            cache_tier: 0,
            cached_tokens: 0,
            restore_ms: 0.0,
        }))
    }
}
