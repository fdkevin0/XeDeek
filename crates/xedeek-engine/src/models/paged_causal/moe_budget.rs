//! VRAM hot-expert capacity planner and shared paged-KV pool sizing for HybridMoE layers.

use xedeek_core::{ModelConfig, TensorDType, WeightQuant};

use crate::flash_next::prep::budget::compute_auto_vram_cap_bytes;
use crate::kv::paged::PagedKvConfig;
use crate::EngineError;

use super::types::{PagedCausalOptions, MAX_PAGED_CAUSAL_BATCH_SIZE};

const WORKSPACE_BUDGET_MARGIN_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MoeBudgetPlan {
    pub(crate) vram_cap_bytes: u64,
    pub(crate) hot_cap: usize,
    pub(crate) shared_kv_pages: usize,
}

pub(crate) fn projection_bytes(
    cfg: &ModelConfig,
    lm_rows: usize,
    lm_dtype: TensorDType,
    layers: impl IntoIterator<Item = (TensorDType, TensorDType)>,
) -> Result<usize, EngineError> {
    let hidden = cfg.hidden_size as usize;
    let mut bytes = WeightQuant::from_tensor_dtype(lm_dtype)?.total_weight_bytes(lm_rows, hidden);
    for (qkv, out) in layers {
        bytes += WeightQuant::from_tensor_dtype(qkv)?
            .total_weight_bytes(cfg.qkv_dim() as usize, hidden)
            + WeightQuant::from_tensor_dtype(out)?.total_weight_bytes(hidden, cfg.q_dim() as usize);
    }
    Ok(bytes)
}

pub(crate) fn resolve_vram_budget(
    cfg: &ModelConfig,
    opts: &PagedCausalOptions,
    projection_bytes: usize,
    expert_bytes: usize,
    max_ctx: usize,
    device_total_vram_bytes: u64,
) -> Result<MoeBudgetPlan, EngineError> {
    let total_vram = usize::try_from(device_total_vram_bytes).unwrap_or(usize::MAX);
    let explicit_cap = opts
        .vram_cap_bytes
        .map_or(0, |b| usize::try_from(b).unwrap_or(usize::MAX));
    let eff_cap = compute_auto_vram_cap_bytes(
        total_vram,
        total_vram,
        opts.vram_headroom_bytes,
        explicit_cap,
        usize::try_from(opts.vram_extra_reserve_bytes).unwrap_or(usize::MAX),
    ) as u64;
    let eff_cap_usize = eff_cap as usize;
    let (total_e, n_layers, hidden) = (
        cfg.num_experts as usize,
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
    );
    let per_layer_non_exp = total_e * hidden * 2 + (2 * hidden + 2 * (cfg.head_dim as usize)) * 4;
    let max_slots = opts.max_batch_size.clamp(1, MAX_PAGED_CAUSAL_BATCH_SIZE);
    let (per_slot_pages, pd, ps) =
        PagedKvConfig::from_qwen3_config(cfg, max_ctx, opts.kv_quant)?.validate()?;
    let (min_shared_pages, max_shared_pages) =
        (per_slot_pages, per_slot_pages.saturating_mul(max_slots));
    let page_bytes = n_layers * 2 * (pd + ps);
    let non_kv_fixed = projection_bytes
        .saturating_add(n_layers * per_layer_non_exp)
        .saturating_add(max_slots * per_slot_pages * 4)
        .saturating_add(WORKSPACE_BUDGET_MARGIN_BYTES);
    let slot_all = n_layers * expert_bytes;
    let hot_cap = if let Some(explicit) = opts.hot_experts_per_layer {
        explicit.min(total_e)
    } else {
        let base_fixed = non_kv_fixed.saturating_add(min_shared_pages.saturating_mul(page_bytes));
        if eff_cap_usize > base_fixed && slot_all > 0 {
            ((eff_cap_usize - base_fixed) / slot_all).min(total_e)
        } else {
            0
        }
    };
    let avail_for_kv =
        eff_cap_usize.saturating_sub(non_kv_fixed.saturating_add(hot_cap.saturating_mul(slot_all)));
    let shared_kv_pages = avail_for_kv
        .checked_div(page_bytes)
        .map_or(min_shared_pages, |pages| {
            pages.clamp(min_shared_pages, max_shared_pages)
        });
    Ok(MoeBudgetPlan {
        vram_cap_bytes: eff_cap,
        hot_cap,
        shared_kv_pages,
    })
}

#[cfg(test)]
mod tests {
    use xedeek_core::{ModelConfig, ModelFamily, TensorDType};

    use super::*;

    const DEV_16G: u64 = 16 * 1024 * 1024 * 1024;

    fn moe_cfg(vocab_size: u32) -> ModelConfig {
        let cfg = ModelConfig {
            num_hidden_layers: 48,
            hidden_size: 2048,
            intermediate_size: 768,
            num_attention_heads: 32,
            num_key_value_heads: 4,
            head_dim: 128,
            vocab_size,
            active_lm_head_vocab: vocab_size,
            family: ModelFamily::HybridMoe,
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 768,
            ..Default::default()
        };
        cfg.validate().unwrap();
        cfg
    }

    #[test]
    fn resolve_hot_capacity_fits_128_pure_gpu_and_drops_with_350mib_reserve() {
        let cfg = moe_cfg(151_936);
        let opts_full = PagedCausalOptions {
            max_ctx: 2048,
            vram_cap_bytes: Some(15_930_000_000),
            ..Default::default()
        };
        let proj = |lm, qkv, o| {
            projection_bytes(&cfg, cfg.vocab_size as usize, lm, [(qkv, o); 48]).unwrap()
        };
        let projections = proj(
            TensorDType::Q8_0,
            TensorDType::W4A16G128,
            TensorDType::W4A16G128,
        );
        let full =
            resolve_vram_budget(&cfg, &opts_full, projections, 2_433_024, 2048, DEV_16G).unwrap();
        assert_eq!((full.hot_cap, full.shared_kv_pages), (128, 32));

        let mixed = proj(TensorDType::F16, TensorDType::F16, TensorDType::W4A16G128);
        assert_eq!(mixed, 1_836_580_864);
        assert!(
            resolve_vram_budget(&cfg, &opts_full, mixed, 2_433_024, 2048, DEV_16G)
                .unwrap()
                .hot_cap
                < full.hot_cap
        );

        let opts_draft = PagedCausalOptions {
            vram_extra_reserve_bytes: 350 * 1024 * 1024,
            ..opts_full
        };
        let draft =
            resolve_vram_budget(&cfg, &opts_draft, projections, 2_433_024, 2048, DEV_16G).unwrap();
        assert!((120..128).contains(&draft.hot_cap));
    }

    #[test]
    fn resolve_vram_budget_uses_shared_kv_pool_preserving_hot_residency() {
        let cfg = moe_cfg(151_936);
        let opts_b1 = PagedCausalOptions {
            max_ctx: 8192,
            max_batch_size: 1,
            vram_cap_bytes: Some(16_514_146_304),
            ..Default::default()
        };
        let opts_b4 = PagedCausalOptions {
            max_batch_size: 4,
            ..opts_b1.clone()
        };
        let projections = projection_bytes(
            &cfg,
            cfg.vocab_size as usize,
            TensorDType::W4A16G128,
            [(TensorDType::W4A16G128, TensorDType::W4A16G128); 48],
        )
        .unwrap();
        let b1 =
            resolve_vram_budget(&cfg, &opts_b1, projections, 2_433_024, 8192, DEV_16G).unwrap();
        let b4 =
            resolve_vram_budget(&cfg, &opts_b4, projections, 2_433_024, 8192, DEV_16G).unwrap();
        assert_eq!((b1.hot_cap, b4.hot_cap), (128, 128));
        assert!((128..=512).contains(&b4.shared_kv_pages));
    }

    #[test]
    fn resolve_vram_budget_accounts_for_gguf_w4a16_g32_asym_and_q8_non_expert_weights() {
        let cfg = moe_cfg(151_901);
        let under_est = projection_bytes(
            &cfg,
            cfg.vocab_size as usize,
            TensorDType::W4A16G32Asym,
            [(TensorDType::W4A16G128, TensorDType::W4A16G128); 48],
        )
        .unwrap();
        let exact_q8 = projection_bytes(
            &cfg,
            (cfg.vocab_size as usize).next_multiple_of(64),
            TensorDType::Q8_0,
            [(TensorDType::Q8_0, TensorDType::Q8_0); 48],
        )
        .unwrap();
        assert!(exact_q8 > under_est + 300 * 1024 * 1024);

        let opts = PagedCausalOptions {
            max_ctx: 4096,
            vram_cap_bytes: Some(15_932_313_600),
            ..Default::default()
        };
        let old = resolve_vram_budget(&cfg, &opts, under_est, 2_949_120, 4096, DEV_16G).unwrap();
        let exact = resolve_vram_budget(&cfg, &opts, exact_q8, 2_949_120, 4096, DEV_16G).unwrap();
        assert!(exact.hot_cap < old.hot_cap);
        let kv_bytes = exact.shared_kv_pages * 48 * 2 * (4 * 64 * 128 + 4 * 64 * 2);
        assert!(
            ((exact_q8 + exact.hot_cap * 48 * 2_949_120 + kv_bytes + 32 * 1024 * 1024) as u64)
                <= exact.vram_cap_bytes
        );
    }
}
