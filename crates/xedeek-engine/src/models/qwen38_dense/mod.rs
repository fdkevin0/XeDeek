//! Qwen3.8 dense target runner (`27B` hybrid `48` GDN + `16` Full-Attn `head_dim=256`,
//! 25% Partial-RoPE, Swish/Sigmoid gates) with lazy GDN snapshot/replay rollback and `DFlash2`.

mod forward;
mod loader;

use std::path::Path;

use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, DFlashTargetRef, SpecDecodeConfig};
use crate::linear_dispatch::WeightQuant;
use crate::models::causal::make_dflash_target_ref;
use crate::models::loader::dense_weight_label;
use crate::EngineError;

use loader::GdnSpecRollback;
pub use loader::{
    gdn_slot_state_bytes, Qwen38DenseOptions, Qwen38DenseTarget, MAX_QWEN38_DENSE_BATCH_SIZE,
};

impl CausalTarget for Qwen38DenseTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let spec_vram = self
            .spec_rollback
            .as_ref()
            .map_or(0, GdnSpecRollback::vram_bytes);
        let head =
            WeightQuant::from_tensor_dtype(self.lm_head.dtype()).unwrap_or(WeightQuant::W4A16G128);
        let moe_quant = dense_weight_label(
            head,
            self.layers.iter().flat_map(|lw| {
                let [p0, p1, p2] = lw.mixer.projection_quants();
                let [gu, dn] = lw.mlp.formats();
                [p0, p1, p2, gu, dn]
            }),
        );
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: 0,
            num_experts: 0,
            moe_quant: moe_quant.into(),
            vram_used_bytes: self.vram_used_bytes + self.aux.vram_bytes() + spec_vram,
            vram_cap_bytes: 0,
            dflash2_enabled: false,
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        reset_state(self => self.reset_all_state());
        prefill(self, ids, pos, cl, wl => self.prefill_tokens(ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => self.forward_chunk_slot(0, &[tok], pos, true, wl));
        verify_batch_topk64(self, t, p, a, c, v, i => self.verify_batch_impl(t, p, a, c, v, i));
        commit_verify(self, n => self.commit_verify_impl(n));
        reset_slot(self, slot => self.reset_single_slot(slot));
        slot0_prefix_forward;
        try_restore_prefix_slot(self, slot, ids, max_t, nl => self.try_restore_nvme_slot(slot, ids, max_t, nl));
        save_prefix_checkpoint_slot(self, slot, ids => self.save_nvme_slot(slot, ids));
        prefill_chunk_slot(self, slot, ids, pos, cl, wl => self.forward_chunk_slot(slot, ids, pos, cl, wl));
        decode_batch_topk64(self, sl, t, p, v, i => self.forward_batch_decode(sl, t, p, v, i));
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.runtime.enter_idle().map_err(EngineError::from)
    }

    fn max_batch_size(&self) -> usize {
        self.kv.max_slots()
    }

    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        slot < self.kv.max_slots() && self.kv.can_fit_tokens_slot(slot, total_tokens)
    }

    fn clear_prefix_cache(&mut self) {
        self.nvme_cache.flush();
    }

    fn dflash_target_ref(&mut self) -> Option<DFlashTargetRef<'_>> {
        Some(make_dflash_target_ref(
            &mut self.runtime,
            &self.catalog,
            &self.embed_tokens_f16,
            &self.lm_head,
            &self.cfg,
        ))
    }
}

/// High-level Safe Rust runner for `Qwen3.8-27B` dense hybrid GDN + Full-Attn.
pub type Qwen38DenseRunner = ManagedCausalEngine<Qwen38DenseTarget>;

impl Qwen38DenseRunner {
    /// Loads a `Qwen3.8-27B` HuggingFace Safetensors directory without speculative decoding.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &Qwen38DenseOptions) -> Result<Self, EngineError> {
        Ok(Self::new(Qwen38DenseTarget::load(hf_dir.as_ref(), opts)?))
    }

    /// Loads `Qwen3.8-27B` paired with a `DFlash2` drafter HF directory.
    pub fn load_with_dflash2(
        hf_dir: impl AsRef<Path>,
        draft_dir: impl AsRef<Path>,
        opts: &Qwen38DenseOptions,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        let mut target = Qwen38DenseTarget::load(hf_dir.as_ref(), opts)?;
        let dflash2 = target.load_dflash2(draft_dir.as_ref(), hf_dir.as_ref())?;
        Self::with_dflash2(target, dflash2, spec_cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen38_dense_batch_options_and_gdn_slot_state_sizing() {
        let opts = Qwen38DenseOptions::default();
        assert_eq!(opts.max_batch_size, 1);
        assert_eq!(MAX_QWEN38_DENSE_BATCH_SIZE, 4);

        let (conv_b, rec_b) = gdn_slot_state_bytes(48, 10_240, 48, 128);
        assert_eq!(conv_b, 48 * 4 * 10_240 * 2);
        assert_eq!(rec_b, 48 * 48 * 128 * 128 * 4);
        assert_eq!(conv_b * MAX_QWEN38_DENSE_BATCH_SIZE, 15_728_640);
        assert_eq!(rec_b * MAX_QWEN38_DENSE_BATCH_SIZE, 603_979_776);
    }

    #[test]
    fn qwen38_token_mixer_enum_quants_and_replay_table_encode() {
        use loader::{
            encode_gdn_replay_layer_ptrs, Q38FullAttnLayerWeights, Q38GdnLayerWeights,
            Q38LayerWeights, Q38TokenMixer,
        };
        use xedeek_l0::GdnReplayLayerPtrs;

        use crate::causal_target::DevSlice;
        use crate::linear_dispatch::LinearWeight;
        use crate::models::loader::{DenseMlpWeights, QkvWeight};

        let make_lin = |quant| LinearWeight {
            quant,
            ..LinearWeight::default()
        };
        let gdn_layer = Q38LayerWeights {
            attn_norm: DevSlice::null(),
            mlp_norm: DevSlice::null(),
            mlp: DenseMlpWeights::default(),
            mixer: Q38TokenMixer::Gdn(Q38GdnLayerWeights {
                gdn_layer_idx: 0,
                qkv: make_lin(WeightQuant::W4A16G128),
                z: make_lin(WeightQuant::W4A16G128),
                a_w: DevSlice::null(),
                b_w: DevSlice::null(),
                conv_w: DevSlice {
                    addr: 0x1111_0000,
                    ..DevSlice::null()
                },
                a_log: DevSlice {
                    addr: 0x2222_0000,
                    ..DevSlice::null()
                },
                dt_bias: DevSlice {
                    addr: 0x3333_0000,
                    ..DevSlice::null()
                },
                norm_w: DevSlice::null(),
                out: make_lin(WeightQuant::Nvfp4G16),
            }),
        };
        let full_layer = Q38LayerWeights {
            attn_norm: DevSlice::null(),
            mlp_norm: DevSlice::null(),
            mlp: DenseMlpWeights::default(),
            mixer: Q38TokenMixer::FullAttn(Q38FullAttnLayerWeights {
                kv_layer_idx: 0,
                qkv: QkvWeight {
                    quant: WeightQuant::F16,
                    ..QkvWeight::default()
                },
                attn_gate: make_lin(WeightQuant::W4A16G128),
                q_norm: DevSlice::null(),
                k_norm: DevSlice::null(),
                o_proj: make_lin(WeightQuant::W4A16G128),
            }),
        };

        assert_eq!(
            gdn_layer.mixer.projection_quants(),
            [
                WeightQuant::W4A16G128,
                WeightQuant::W4A16G128,
                WeightQuant::Nvfp4G16,
            ]
        );
        assert_eq!(
            full_layer.mixer.projection_quants(),
            [
                WeightQuant::F16,
                WeightQuant::W4A16G128,
                WeightQuant::W4A16G128,
            ]
        );

        let encoded = encode_gdn_replay_layer_ptrs(&[gdn_layer, full_layer], 1);
        let expected = GdnReplayLayerPtrs {
            conv_w: 0x1111_0000,
            a_log: 0x2222_0000,
            dt_bias: 0x3333_0000,
        }
        .to_le_bytes();
        assert_eq!(encoded.as_slice(), expected.as_slice());
    }
}
