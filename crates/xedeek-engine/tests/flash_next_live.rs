//! Live integration test inspecting a real Flash-Next HF Safetensors directory.

mod common;

use std::time::Instant;

use common::require_hf_model;
use xedeek_core::ModelFamily;
use xedeek_engine::{
    estimate_vram_budget, plan_nonuniform_hot_caps, summarize_manifest_dhc, VramBudgetParams,
    WeightQuant,
};
use xedeek_model_io::inspect_hf_dir;

#[test]
#[ignore = "requires live Intel Arc A770 GPU / local model weights"]
fn real_r60_hf_dir_manifest_and_budget_under_50ms() {
    let Some(hf_dir) = require_hf_model("qwen3.8-flash-next") else {
        return;
    };
    let t0 = Instant::now();
    let manifest = inspect_hf_dir(&hf_dir).expect("inspect real R60 HF dir");
    let cfg = manifest.config;
    assert_eq!(manifest.family, ModelFamily::FlashNextMoe);
    assert_eq!(cfg.family, ModelFamily::FlashNextMoe);
    assert_eq!(
        (cfg.num_hidden_layers, cfg.moe.num_experts, cfg.hidden_size),
        (48, 512, 2560)
    );

    let lm_head_quant = WeightQuant::from_tensor_dtype(manifest.lm_head_dtype).unwrap();
    let dhc = summarize_manifest_dhc(&manifest).expect("DHC summary");
    assert!(dhc.has_dynamic_hc);
    let ple = manifest.ple_meta.as_ref().expect("real PLE metadata");
    let ple_proj_quant = WeightQuant::from_tensor_dtype(ple.proj_dtype).unwrap();
    assert!(ple.total_rows > 0 && !ple.shards.is_empty());

    let est = estimate_vram_budget(
        &cfg,
        &VramBudgetParams {
            max_ctx: 262_144,
            lm_head_quant,
            has_dynamic_hc: dhc.has_dynamic_hc,
            dhc_quant: dhc.representative_quant,
            dhc_lowrank: dhc.max_lowrank,
            dhc_up_k_pad: dhc.max_up_k_pad,
            ple_mode: true,
            ple_proj_quant,
            host_sparse_kv: true,
            effective_vram_cap_bytes: (14.83 * 1024.0 * 1024.0 * 1024.0) as usize,
            dhc_weights_bytes_override: Some(dhc.total_weight_bytes),
            gu_dtype: manifest.gu_dtype,
            dn_dtype: manifest.dn_dtype,
        },
    )
    .unwrap();

    let caps = plan_nonuniform_hot_caps(&cfg, est.recommended_hot_cap, true, None).unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "[R60_LIVE] elapsed={elapsed_ms:.2}ms dhc=({},{}) ple_rows={} fixed={:.2}GiB total={:.2}GiB slot_all={:.2}MiB hot_cap={} caps_sum={}",
        dhc.max_lowrank,
        dhc.max_up_k_pad,
        ple.total_rows,
        gib(est.fixed_vram_bytes),
        gib(est.fixed_vram_bytes + est.recommended_hot_cap * est.expert_slot_bytes_all_layers),
        est.expert_slot_bytes_all_layers as f64 / (1024.0 * 1024.0),
        est.recommended_hot_cap, caps.iter().sum::<u32>(),
    );
    assert_eq!(caps.len(), 48);
    assert_eq!(
        caps.iter().sum::<u32>(),
        48 * est.recommended_hot_cap as u32
    );
    assert!(
        elapsed_ms < 50.0,
        "R60 HF Pass-1 inspect + budget probe took {elapsed_ms:.2} ms (limit 50 ms)"
    );
}
