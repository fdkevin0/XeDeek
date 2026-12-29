//! Focused dual-source sniffer tests covering canonical architectures, unseen models, and `sniff_dir`.

use std::collections::BTreeMap;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::json;
use xedeek_core::arch::{
    AttnWindow, ChannelMixerSpec, EngineRoute, ResidualSpec, ScheduleSpec, TokenMixerSpec,
};
use xedeek_core::{TensorDType, WeightQuant};
use xedeek_model_io::sniffer::{ModelSniffer, SniffTensorMeta};
use xedeek_model_io::{write_safetensors, SafetensorsOutputTensor};

type TMap = BTreeMap<String, SniffTensorMeta>;

fn base(root: &str, vocab: usize, hidden: usize, tied: bool) -> TMap {
    let dot = if root.is_empty() {
        String::new()
    } else {
        format!("{root}.")
    };
    let mut t = TMap::new();
    t.insert(
        format!("{dot}embed_tokens.weight"),
        SniffTensorMeta::new("BF16", vec![vocab, hidden]),
    );
    t.insert(
        format!("{dot}norm.weight"),
        SniffTensorMeta::new("BF16", vec![hidden]),
    );
    if !tied {
        t.insert(
            "lm_head.weight".into(),
            SniffTensorMeta::new("BF16", vec![vocab, hidden]),
        );
    }
    t
}

fn add_gqa(t: &mut TMap, lp: &str, h: usize, nh: usize, nkv: usize, hd: usize, qkn: bool) {
    t.insert(
        format!("{lp}self_attn.q_proj.weight"),
        SniffTensorMeta::new("BF16", vec![nh * hd, h]),
    );
    t.insert(
        format!("{lp}self_attn.k_proj.weight"),
        SniffTensorMeta::new("BF16", vec![nkv * hd, h]),
    );
    t.insert(
        format!("{lp}self_attn.o_proj.weight"),
        SniffTensorMeta::new("BF16", vec![h, nh * hd]),
    );
    if qkn {
        t.insert(
            format!("{lp}self_attn.q_norm.weight"),
            SniffTensorMeta::new("BF16", vec![hd]),
        );
        t.insert(
            format!("{lp}self_attn.k_norm.weight"),
            SniffTensorMeta::new("BF16", vec![hd]),
        );
    }
}

fn add_dense(t: &mut TMap, lp: &str, h: usize, inter: usize) {
    t.insert(
        format!("{lp}mlp.gate_proj.weight"),
        SniffTensorMeta::new("BF16", vec![inter, h]),
    );
    t.insert(
        format!("{lp}mlp.down_proj.weight"),
        SniffTensorMeta::new("BF16", vec![h, inter]),
    );
}

fn add_moe(t: &mut TMap, lp: &str, h: usize, ne: usize, inter: usize) {
    t.insert(
        format!("{lp}mlp.gate.weight"),
        SniffTensorMeta::new("BF16", vec![ne, h]),
    );
    t.insert(
        format!("{lp}mlp.experts.gate_up_proj"),
        SniffTensorMeta::new("BF16", vec![ne, 2 * inter, h]),
    );
    t.insert(
        format!("{lp}mlp.experts.down_proj"),
        SniffTensorMeta::new("BF16", vec![ne, h, inter]),
    );
}

#[test]
fn sniffs_unseen_dense_gqa_and_hybrid_layers() {
    let mut t = base("model", 128_256, 4096, true);
    add_gqa(&mut t, "model.layers.0.", 4096, 32, 8, 128, false);
    add_dense(&mut t, "model.layers.0.", 4096, 14336);
    add_gqa(&mut t, "model.layers.1.", 4096, 32, 8, 128, true);
    add_dense(&mut t, "model.layers.1.", 4096, 16384);

    let cfg = json!({
        "architectures": ["UnseenCustomForCausalLM"],
        "model_type": "unseen_custom_v9",
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "sliding_window": 4096,
        "use_sliding_window": true
    });
    let plan = ModelSniffer::sniff_from_metadata(&cfg, &t).unwrap().plan;
    assert_eq!(plan.route(), EngineRoute::Compiled);
    assert_eq!(plan.dims.hidden_size, 4096);
    assert!(plan.dims.tie_word_embeddings && plan.tensor_map.lm_head_key.is_none());
    assert!(matches!(
        plan.layers[0].token_mixer,
        TokenMixerSpec::Gqa {
            head_dim: 128,
            qk_norm: false,
            window: AttnWindow::Sliding(4096),
            ..
        }
    ));
    assert!(matches!(
        plan.layers[1].channel_mixer,
        ChannelMixerSpec::DenseMlp {
            intermediate_size: 16384,
            ..
        }
    ));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn sniffs_specialized_routes_flashnext_inkling_mla_gptoss() {
    // FlashNext (GDN + QSA-256 + DHC-4 + SparseMoE + PLE)
    let mut fn_t = base("model.language_model", 248_320, 2048, false);
    let lp0 = "model.language_model.layers.0.";
    let lp1 = "model.language_model.layers.1.";
    fn_t.insert(
        format!("{lp0}linear_attn.in_proj_qkv.weight"),
        SniffTensorMeta::new("BF16", vec![4096, 2048]),
    );
    fn_t.insert(
        format!("{lp0}linear_attn.out_proj.weight"),
        SniffTensorMeta::new("BF16", vec![2048, 4096]),
    );
    fn_t.insert(
        format!("{lp0}attn_hyper_connection.input_mix_weight_down.weight"),
        SniffTensorMeta::new("BF16", vec![64, 8192]),
    );
    fn_t.insert(
        format!("{lp0}ple.key_proj.weight"),
        SniffTensorMeta::new("BF16", vec![2048, 2048]),
    );
    add_moe(&mut fn_t, lp0, 2048, 256, 512);
    add_gqa(&mut fn_t, lp1, 2048, 16, 2, 256, true);
    fn_t.insert(
        format!("{lp1}self_attn.indexer.index_qk_proj.weight"),
        SniffTensorMeta::new("BF16", vec![128, 2048]),
    );
    add_moe(&mut fn_t, lp1, 2048, 256, 512);
    let fn_cfg = json!({"num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "hc_count": 4, "num_experts": 256, "num_experts_per_tok": 8});
    let fn_plan = ModelSniffer::sniff_from_metadata(&fn_cfg, &fn_t)
        .unwrap()
        .plan;
    assert_eq!(fn_plan.route(), EngineRoute::Compiled);
    assert_eq!(fn_plan.ple_layers, vec![0]);

    // Inkling (Looped + AttnRes + SparseMoE)
    let mut ink_t = base("model", 151_936, 2048, false);
    add_gqa(&mut ink_t, "model.layers.0.", 2048, 16, 4, 128, true);
    add_moe(&mut ink_t, "model.layers.0.", 2048, 64, 512);
    ink_t.insert(
        "model.layers.0.attn_res_proj.weight".into(),
        SniffTensorMeta::new("BF16", vec![2048]),
    );
    let ink_cfg = json!({"num_attention_heads": 16, "num_key_value_heads": 4, "loop_start_layer": 0, "loop_end_layer": 1, "loop_repeats": 3, "n_layers_per_attn_res_block": 2});
    let ink_plan = ModelSniffer::sniff_from_metadata(&ink_cfg, &ink_t)
        .unwrap()
        .plan;
    assert_eq!(ink_plan.route(), EngineRoute::Compiled);
    assert!(matches!(
        ink_plan.schedule,
        ScheduleSpec::Looped {
            start: 0,
            end: 1,
            repeats: 3
        }
    ));
    assert!(matches!(
        ink_plan.residual,
        ResidualSpec::AttnRes { block_size: 2 }
    ));

    // MLA
    let mut mla_t = base("model", 154_880, 2048, false);
    mla_t.insert(
        "model.layers.0.self_attn.q_a_proj.weight".into(),
        SniffTensorMeta::new("BF16", vec![768, 2048]),
    );
    mla_t.insert(
        "model.layers.0.self_attn.kv_a_layernorm.weight".into(),
        SniffTensorMeta::new("BF16", vec![512]),
    );
    add_moe(&mut mla_t, "model.layers.0.", 2048, 64, 1024);
    let mla_cfg = json!({"num_attention_heads": 20, "q_lora_rank": 768, "kv_lora_rank": 512});
    assert_eq!(
        ModelSniffer::sniff_from_metadata(&mla_cfg, &mla_t)
            .unwrap()
            .plan
            .route(),
        EngineRoute::Compiled
    );

    // GPT-OSS (Sinks + MXFP4)
    let mut oss_t = base("model", 201_088, 2880, false);
    add_gqa(&mut oss_t, "model.layers.0.", 2880, 64, 8, 64, false);
    oss_t.insert(
        "model.layers.0.self_attn.sinks".into(),
        SniffTensorMeta::new("BF16", vec![64]),
    );
    oss_t.insert(
        "model.layers.0.mlp.router.weight".into(),
        SniffTensorMeta::new("BF16", vec![32, 2880]),
    );
    oss_t.insert(
        "model.layers.0.mlp.experts.gate_up_proj_blocks".into(),
        SniffTensorMeta::new("U8", vec![32, 5760, 90, 16]),
    );
    oss_t.insert(
        "model.layers.0.mlp.experts.gate_up_proj_scales".into(),
        SniffTensorMeta::new("U8", vec![32, 5760, 90]),
    );
    oss_t.insert(
        "model.layers.0.mlp.experts.down_proj_blocks".into(),
        SniffTensorMeta::new("U8", vec![32, 2880, 90, 16]),
    );
    oss_t.insert(
        "model.layers.0.mlp.experts.down_proj_scales".into(),
        SniffTensorMeta::new("U8", vec![32, 2880, 90]),
    );
    let oss_cfg = json!({"num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 64, "num_local_experts": 32, "num_experts_per_tok": 4});
    let oss_plan = ModelSniffer::sniff_from_metadata(&oss_cfg, &oss_t)
        .unwrap()
        .plan;
    assert_eq!(oss_plan.route(), EngineRoute::Compiled);
    assert!(oss_plan.quant.prequant);
}

#[test]
fn sniffs_prequant_and_real_directory_safetensors() {
    let mut pq = base("model", 32_000, 1024, false);
    pq.insert(
        "model.layers.0.self_attn.q_proj.weight".into(),
        SniffTensorMeta::new("U8", vec![1024, 512]),
    );
    pq.insert(
        "model.layers.0.self_attn.q_proj.weight_scale".into(),
        SniffTensorMeta::new("U8", vec![1024, 64]),
    );
    pq.insert(
        "model.layers.0.self_attn.q_proj.weight_scale_2".into(),
        SniffTensorMeta::new("F32", vec![1]),
    );
    pq.insert(
        "model.layers.0.self_attn.k_proj.weight".into(),
        SniffTensorMeta::new("U8", vec![512, 512]),
    );
    pq.insert(
        "model.layers.0.self_attn.k_proj.weight_scale".into(),
        SniffTensorMeta::new("U8", vec![512, 64]),
    );
    pq.insert(
        "model.layers.0.self_attn.k_proj.weight_scale_2".into(),
        SniffTensorMeta::new("F32", vec![1]),
    );
    pq.insert(
        "model.layers.0.self_attn.o_proj.weight".into(),
        SniffTensorMeta::new("U8", vec![1024, 512]),
    );
    pq.insert(
        "model.layers.0.self_attn.o_proj.weight_scale".into(),
        SniffTensorMeta::new("U8", vec![1024, 64]),
    );
    pq.insert(
        "model.layers.0.self_attn.o_proj.weight_scale_2".into(),
        SniffTensorMeta::new("F32", vec![1]),
    );
    add_dense(&mut pq, "model.layers.0.", 1024, 2048);
    let pq_plan = ModelSniffer::sniff_from_metadata(
        &json!({"num_attention_heads": 8, "num_key_value_heads": 4}),
        &pq,
    )
    .unwrap()
    .plan;
    assert!(pq_plan.quant.prequant && pq_plan.quant.default_linear == WeightQuant::Nvfp4G16);

    // End-to-end sniff_dir on a real temp directory with safetensors header.
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("xedeek_sniffer_{ts}"));
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{"model_type":"unseen_dir","num_attention_heads":4,"num_key_value_heads":2,"head_dim":128}"#,
    )
    .unwrap();
    let zeros_h = vec![0u8; 512 * 2];
    let zeros_embed = vec![0u8; 64 * 512 * 2];
    let zeros_q = vec![0u8; 512 * 512 * 2];
    let zeros_k = vec![0u8; 256 * 512 * 2];
    let zeros_mlp = vec![0u8; 1024 * 512 * 2];
    fn f16(shape: Vec<usize>, data: &[u8]) -> SafetensorsOutputTensor<'_> {
        SafetensorsOutputTensor {
            dtype: "F16",
            shape,
            data,
        }
    }
    let st = BTreeMap::from([
        (
            "model.embed_tokens.weight".into(),
            f16(vec![64, 512], &zeros_embed),
        ),
        ("model.norm.weight".into(), f16(vec![512], &zeros_h)),
        (
            "model.layers.0.self_attn.q_proj.weight".into(),
            f16(vec![512, 512], &zeros_q),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".into(),
            f16(vec![256, 512], &zeros_k),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".into(),
            f16(vec![512, 512], &zeros_q),
        ),
        (
            "model.layers.0.mlp.down_proj.weight".into(),
            f16(vec![512, 1024], &zeros_mlp),
        ),
    ]);
    write_safetensors(dir.join("model.safetensors"), &st, None).unwrap();
    let sniffed = ModelSniffer::sniff_dir(&dir).unwrap();
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(sniffed.plan.dims.hidden_size, 512);
    assert_eq!(sniffed.plan.quant.lm_head, TensorDType::Q8_0);
    assert!(sniffed
        .fingerprint
        .as_deref()
        .is_some_and(|s| s.len() == 64));
}
