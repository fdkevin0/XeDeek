//! Stage 6 PR 2 tests: `qwen4exp`/`qwen4moe` GGUF metadata, DHC-4 + QSA-256 + GDN + PLE tensor
//! resolution, 3-bit `W3A16_G64` MoE expert selection, and external `ngram`/`engram` PLE shard
//! discovery.

use half::f16;
use xedeek_core::{AttnGateType, ModelFamily, TensorDType};
use xedeek_model_io::gguf::{GgmlType, GgufArray, GgufValue};
use xedeek_model_io::{
    inspect_model_path, CheckpointSource, HfPleDtype, PackedExpertBank, PackedLinear,
};

use super::GgufBuilder;

fn add_qwen4_base_kvs(b: GgufBuilder, n_layers_with_mtp: u32) -> GgufBuilder {
    b.kv_str("general.architecture", "qwen4exp")
        .kv("qwen4exp.block_count", GgufValue::U32(n_layers_with_mtp))
        .kv("qwen4exp.nextn_predict_layers", GgufValue::U32(1))
        .kv("qwen4exp.context_length", GgufValue::U32(1_048_576))
        .kv("qwen4exp.embedding_length", GgufValue::U32(256))
        .kv("qwen4exp.attention.head_count", GgufValue::U32(4))
        .kv("qwen4exp.attention.head_count_kv", GgufValue::U32(2))
        .kv("qwen4exp.attention.key_length", GgufValue::U32(256))
        .kv("qwen4exp.attention.value_length", GgufValue::U32(256))
        .kv("qwen4exp.rope.dimension_count", GgufValue::U32(64))
        .kv("qwen4exp.rope.freq_base", GgufValue::F32(10_000_000.0))
        .kv(
            "qwen4exp.rope.dimension_sections",
            GgufValue::Array(GgufArray::I32(vec![11, 11, 10, 0])),
        )
        .kv(
            "qwen4exp.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        )
        .kv("qwen4exp.full_attention_interval", GgufValue::U32(4))
        .kv(
            "qwen4exp.attention.recurrent_layers",
            GgufValue::Array(GgufArray::Bool(vec![true, true, true, false, false])),
        )
        .kv(
            "qwen4exp.attention.compress_ratios",
            GgufValue::Array(GgufArray::U32(vec![0, 0, 0, 4, 4])),
        )
        .kv("qwen4exp.ssm.conv_kernel", GgufValue::U32(4))
        .kv("qwen4exp.ssm.state_size", GgufValue::U32(128))
        .kv("qwen4exp.ssm.group_count", GgufValue::U32(2))
        .kv("qwen4exp.ssm.time_step_rank", GgufValue::U32(4))
        .kv("qwen4exp.ssm.inner_size", GgufValue::U32(512))
        .kv_str("qwen4exp.gdn_gate_type", "Sigmoid")
        .kv_str("qwen4exp.attn_gate_type", "Sigmoid")
        .kv("qwen4exp.hyper_connection.count", GgufValue::U32(4))
        .kv("qwen4exp.hyper_connection.low_rank", GgufValue::U32(256))
        .kv("qwen4exp.attention.indexer.head_count", GgufValue::U32(4))
        .kv("qwen4exp.attention.indexer.key_length", GgufValue::U32(128))
        .kv("qwen4exp.attention.indexer.top_k", GgufValue::U32(2048))
        .kv("qwen4exp.expert_count", GgufValue::U32(2))
        .kv("qwen4exp.expert_used_count", GgufValue::U32(2))
        .kv("qwen4exp.expert_feed_forward_length", GgufValue::U32(256))
        .kv(
            "qwen4exp.expert_shared_feed_forward_length",
            GgufValue::U32(256),
        )
        .kv(
            "qwen4exp.embedding_length_per_layer_input",
            GgufValue::U32(128),
        )
        .kv(
            "qwen4exp.ple.layers",
            GgufValue::Array(GgufArray::I32(vec![1])),
        )
        .kv("qwen4exp.ple.conv_kernel", GgufValue::U32(4))
        .kv("qwen4exp.ple.eos_token_id", GgufValue::I32(248_044))
        .kv(
            "qwen4exp.ple.layer_multipliers",
            GgufValue::Array(GgufArray::I64(vec![3, 5, 7])),
        )
        .kv(
            "qwen4exp.ple.head_vocab_sizes",
            GgufValue::Array(GgufArray::I64(vec![8; 16])),
        )
        .kv(
            "qwen4exp.ple.head_offsets",
            GgufValue::Array(GgufArray::I64((0..16).map(|i| i * 8).collect())),
        )
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect()
}

fn add_qwen4_gdn_tensors(b: GgufBuilder, l: usize, h: u64) -> GgufBuilder {
    let mut ba = vec![0.0f32; 8 * 256];
    for r in 0..4 {
        ba[r * 256] = 10.0 + r as f32;
        ba[(r + 4) * 256] = 20.0 + r as f32;
    }
    b.zero_tensor(
        format!("blk.{l}.attn_qkv_gate.weight"),
        vec![h, 1536],
        GgmlType::Q4_K,
    )
    .tensor(
        format!("blk.{l}.ssm_beta_alpha.weight"),
        vec![h, 8],
        GgmlType::F16,
        f16_bytes(&ba),
    )
    .zero_tensor(
        format!("blk.{l}.ssm_conv1d.weight"),
        vec![4, 1024],
        GgmlType::F32,
    )
    .tensor(
        format!("blk.{l}.ssm_a"),
        vec![4],
        GgmlType::F32,
        f32_bytes(&[-1.0, -2.0, -3.0, -4.0]),
    )
    .zero_tensor(format!("blk.{l}.ssm_dt.bias"), vec![4], GgmlType::F32)
    .zero_tensor(format!("blk.{l}.ssm_norm.weight"), vec![128], GgmlType::F32)
    .zero_tensor(
        format!("blk.{l}.ssm_out.weight"),
        vec![512, h],
        GgmlType::Q8_0,
    )
}

fn add_qwen4_qsa_tensors(b: GgufBuilder, l: usize, h: u64) -> GgufBuilder {
    b.zero_tensor(
        format!("blk.{l}.attn_q.weight"),
        vec![h, 2048],
        GgmlType::Q8_0,
    )
    .zero_tensor(
        format!("blk.{l}.attn_k.weight"),
        vec![h, 512],
        GgmlType::BF16,
    )
    .zero_tensor(
        format!("blk.{l}.attn_v.weight"),
        vec![h, 512],
        GgmlType::BF16,
    )
    .zero_tensor(
        format!("blk.{l}.attn_output.weight"),
        vec![1024, h],
        GgmlType::Q8_0,
    )
    .zero_tensor(
        format!("blk.{l}.attn_q_norm.weight"),
        vec![256],
        GgmlType::F32,
    )
    .zero_tensor(
        format!("blk.{l}.attn_k_norm.weight"),
        vec![256],
        GgmlType::F32,
    )
    .zero_tensor(
        format!("blk.{l}.indexer.q_proj.weight"),
        vec![h, 512],
        GgmlType::Q8_0,
    )
    .zero_tensor(
        format!("blk.{l}.indexer.k_proj.weight"),
        vec![h, 128],
        GgmlType::BF16,
    )
    .zero_tensor(
        format!("blk.{l}.indexer.q_norm.weight"),
        vec![128],
        GgmlType::F32,
    )
    .zero_tensor(
        format!("blk.{l}.indexer.k_norm.weight"),
        vec![128],
        GgmlType::F32,
    )
}

fn add_qwen4_ple_tensors(b: GgufBuilder, h: u64, hc_h: u64) -> GgufBuilder {
    let mut ple_conv = vec![0.0f32; 4 * 1024];
    for c in 0..1024 {
        ple_conv[c * 4] = c as f32;
    }
    b.zero_tensor("blk.1.ple_key.weight", vec![h, hc_h], GgmlType::Q8_0)
        .zero_tensor("blk.1.ple_value.weight", vec![h, h], GgmlType::Q8_0)
        .zero_tensor("blk.1.ple_norm_key.weight", vec![hc_h], GgmlType::F32)
        .zero_tensor("blk.1.ple_norm_query.weight", vec![hc_h], GgmlType::F32)
        .zero_tensor("blk.1.ple_norm_conv.weight", vec![hc_h], GgmlType::F32)
        .tensor(
            "blk.1.ple_conv1d.weight",
            vec![4, hc_h],
            GgmlType::F32,
            f32_bytes(&ple_conv),
        )
}

fn add_qwen4_layer(mut b: GgufBuilder, l: usize, is_gdn: bool, exp_dt: GgmlType) -> GgufBuilder {
    let (h, hc_h, lr) = (256u64, 1024u64, 256u64);
    b = b
        .zero_tensor(
            format!("blk.{l}.hc_attn_norm.weight"),
            vec![hc_h],
            GgmlType::F32,
        )
        .zero_tensor(
            format!("blk.{l}.hc_attn_down_inject.weight"),
            vec![hc_h, lr + 4],
            GgmlType::BF16,
        )
        .zero_tensor(
            format!("blk.{l}.hc_attn_up.weight"),
            vec![lr, hc_h],
            GgmlType::BF16,
        )
        .zero_tensor(
            format!("blk.{l}.hc_ffn_norm.weight"),
            vec![hc_h],
            GgmlType::F32,
        )
        .zero_tensor(
            format!("blk.{l}.hc_ffn_down_inject.weight"),
            vec![hc_h, lr + 4],
            GgmlType::Q8_0,
        )
        .zero_tensor(
            format!("blk.{l}.hc_ffn_up.weight"),
            vec![lr, hc_h],
            GgmlType::Q8_0,
        )
        .zero_tensor(
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![h, 2],
            GgmlType::BF16,
        )
        .zero_tensor(
            format!("blk.{l}.ffn_gate_exps.weight"),
            vec![h, 256, 2],
            exp_dt,
        )
        .zero_tensor(
            format!("blk.{l}.ffn_up_exps.weight"),
            vec![h, 256, 2],
            exp_dt,
        )
        .zero_tensor(
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![256, h, 2],
            exp_dt,
        )
        .zero_tensor(
            format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            vec![h],
            GgmlType::F32,
        )
        .zero_tensor(
            format!("blk.{l}.ffn_gate_shexp.weight"),
            vec![h, 256],
            GgmlType::Q8_0,
        )
        .zero_tensor(
            format!("blk.{l}.ffn_up_shexp.weight"),
            vec![h, 256],
            GgmlType::Q8_0,
        )
        .zero_tensor(
            format!("blk.{l}.ffn_down_shexp.weight"),
            vec![256, h],
            GgmlType::Q8_0,
        );
    b = if is_gdn {
        add_qwen4_gdn_tensors(b, l, h)
    } else {
        add_qwen4_qsa_tensors(b, l, h)
    };
    if l == 1 {
        b = add_qwen4_ple_tensors(b, h, hc_h);
    }
    b
}

fn build_synthetic_qwen4_gguf_vocab(exp_dt: GgmlType, vocab: u64) -> GgufBuilder {
    let mut b = add_qwen4_base_kvs(GgufBuilder::v3(), 5)
        .zero_tensor("token_embd.weight", vec![256, vocab], GgmlType::Q8_0)
        .zero_tensor("output.weight", vec![256, vocab], GgmlType::Q5_K)
        .zero_tensor("output_hc_norm.weight", vec![1024], GgmlType::F32)
        .zero_tensor("output_hc_down.weight", vec![1024, 256], GgmlType::BF16)
        .zero_tensor("output_hc_up.weight", vec![256, 1024], GgmlType::BF16)
        .zero_tensor("blk.4.nextn.eh_proj.weight", vec![512, 256], GgmlType::Q4_K)
        .zero_tensor("blk.4.nextn.enorm.weight", vec![256], GgmlType::F32)
        .zero_tensor("blk.4.nextn.hnorm.weight", vec![1024], GgmlType::F32)
        .zero_tensor("blk.4.nextn.hc_head_norm.weight", vec![1024], GgmlType::F32)
        .zero_tensor(
            "blk.4.nextn.hc_head_down.weight",
            vec![1024, 256],
            GgmlType::Q4_K,
        )
        .zero_tensor(
            "blk.4.nextn.hc_head_up.weight",
            vec![256, 1024],
            GgmlType::Q4_K,
        );
    for l in 0..4 {
        b = add_qwen4_layer(b, l, l < 3, exp_dt);
    }
    b = add_qwen4_layer(b, 4, false, exp_dt);
    b
}

fn build_synthetic_qwen4_gguf(exp_dt: GgmlType) -> GgufBuilder {
    build_synthetic_qwen4_gguf_vocab(exp_dt, 64)
}

fn ggml_ple(gt: GgmlType) -> HfPleDtype {
    HfPleDtype::Ggml {
        type_id: gt as u32,
        block_elems: gt.block_elems() as u16,
        block_bytes: gt.block_bytes() as u16,
    }
}

fn write_ngram_shard(dir: &std::path::Path) {
    let ngram_dir = dir.join("ngram");
    std::fs::create_dir_all(&ngram_dir).unwrap();
    GgufBuilder::v3()
        .kv("split.no", GgufValue::U16(1))
        .kv("split.count", GgufValue::U16(2))
        .kv("split.tensors.count", GgufValue::I32(100))
        .zero_tensor(
            "per_layer_token_embd.weight",
            vec![128, 128],
            GgmlType::Q8_0,
        )
        .write_to(&ngram_dir.join("Qwen4-35B-A3B-ngram-Q8_0.gguf"));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Qwen4 GGUF metadata, DHC, PLE, and native low-bit MoE integration check"
)]
fn qwen4exp_gguf_metadata_merged_tensors_and_w3_moe() {
    let dir = tempfile::tempdir().unwrap();
    let main_path = dir.path().join("Qwen4-35B-A3B-Q3_K_XXS.gguf");
    build_synthetic_qwen4_gguf(GgmlType::Q3_K).write_to(&main_path);
    write_ngram_shard(dir.path());

    let man = inspect_model_path(&main_path).unwrap();
    assert_eq!(man.family, ModelFamily::FlashNextMoe);
    assert_eq!(man.config.num_hidden_layers, 4);
    assert_eq!(man.config.mixer.attn_gate_type, AttnGateType::Sigmoid);
    assert_eq!(man.config.mixer.mrope_section, [11, 11, 10]);
    assert_eq!(man.config.mixer.qsa_indexer_heads, 4);
    assert_eq!(
        (man.config.residual.ple_layer, man.config.residual.ple_dim),
        (1, 128)
    );
    assert_eq!(
        (man.gu_dtype, man.dn_dtype),
        (TensorDType::Q3K, TensorDType::Q3K)
    );
    assert_eq!(
        man.moe_layer_dtypes(0),
        (TensorDType::Q3K, TensorDType::Q3K)
    );
    assert!(man.has_embedded_mtp);
    assert!(xedeek_model_io::dir_has_embedded_mtp(&main_path));
    assert!(xedeek_model_io::has_available_draft(&main_path, None));
    assert!(man.draft_reserve_bytes > 0);
    assert_eq!(man.layer_dhc[0].unwrap().dtype, TensorDType::F16);
    assert_eq!(man.layer_mlp_dhc[0].unwrap().dtype, TensorDType::Q8_0);
    assert_eq!(man.final_dhc.unwrap().dtype, TensorDType::F16);
    let ple = man.ple_meta.as_ref().unwrap();
    assert_eq!(
        (ple.ple_dim, ple.total_rows, ple.proj_dtype),
        (128, 128, TensorDType::Q8_0)
    );
    assert_eq!(ple.shards[0].dtype, ggml_ple(GgmlType::Q8_0));

    let src = CheckpointSource::open(&main_path).unwrap();
    let (_, b_f16) = src
        .load_tensor_f16_bytes("model.layers.0.linear_attn.in_proj_b.weight")
        .unwrap();
    let (_, a_f16) = src
        .load_tensor_f16_bytes("model.layers.0.linear_attn.in_proj_a.weight")
        .unwrap();
    assert_eq!(f16::from_le_bytes([b_f16[0], b_f16[1]]).to_f32(), 10.0);
    assert_eq!(f16::from_le_bytes([a_f16[0], a_f16[1]]).to_f32(), 20.0);
    assert_eq!(f16::from_le_bytes([b_f16[512], b_f16[513]]).to_f32(), 12.0);
    assert_eq!(f16::from_le_bytes([a_f16[512], a_f16[513]]).to_f32(), 22.0);

    let qkv_dt = src
        .probe_qkv_dtype(
            "model.layers.3.self_attn.q_proj",
            "model.layers.3.self_attn.k_proj",
            "model.layers.3.self_attn.v_proj",
            TensorDType::Q8_0,
        )
        .unwrap();
    assert_eq!(qkv_dt, TensorDType::F16);
    assert!(src.has("model.layers.3.self_attn.indexer.index_qk_proj.weight"));
    let idx = src
        .load_linear(
            "model.layers.3.self_attn.indexer.index_qk_proj",
            TensorDType::Q8_0,
            (128, 128),
        )
        .unwrap();
    assert!(matches!(
        idx,
        PackedLinear::F16 {
            rows: 640,
            cols: 256,
            ..
        }
    ));

    let dhc = src
        .load_dynamic_hc(
            "model.layers.0.attn_hyper_connection",
            TensorDType::F16,
            true,
        )
        .unwrap();
    assert_eq!(
        (dhc.lowrank, dhc.up_k_pad, dhc.inject_f16.is_some()),
        (256, 256, true)
    );
    let ple_blob = src.load_ple_meta("model.layers.", 1, 248_044).unwrap();
    assert_eq!((ple_blob.conv_w[1], ple_blob.conv_w[512]), (1.0, 512.0));
    let (gu_b, dn_b) = src
        .load_moe_experts_layer("model.layers.", 0, 2, 256, 256, man.moe_quant, (128, 128))
        .unwrap();
    assert!(matches!(
        gu_b,
        PackedExpertBank::LowBit {
            dtype: TensorDType::Q3K,
            num_experts: 2,
            ..
        }
    ));
    assert!(matches!(
        dn_b,
        PackedExpertBank::LowBit {
            dtype: TensorDType::Q3K,
            num_experts: 2,
            ..
        }
    ));
}

#[test]
fn qwen4exp_gguf_engram_discovery() {
    let dir = tempfile::tempdir().unwrap();
    let u_path = dir.path().join("Qwen4-35B-A3B-UD-IQ3_XXS.gguf");
    build_synthetic_qwen4_gguf(GgmlType::IQ3_XXS).write_to(&u_path);
    let engram_dir = dir.path().join("engram");
    std::fs::create_dir_all(&engram_dir).unwrap();
    GgufBuilder::v3()
        .kv("split.no", GgufValue::U16(0))
        .kv("split.count", GgufValue::U16(1))
        .kv("split.tensors.count", GgufValue::I32(882))
        .zero_tensor(
            "per_layer_token_embd.weight",
            vec![128, 64],
            GgmlType::IQ4_NL,
        )
        .write_to(&engram_dir.join("Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"));

    let u_man = inspect_model_path(&u_path).unwrap();
    assert_eq!(
        u_man.ple_meta.unwrap().shards[0].dtype,
        ggml_ple(GgmlType::IQ4_NL)
    );
}

#[test]
fn qwen4exp_gguf_embedded_mtp_manifest_and_bilingual_vocab_pruning() {
    let dir = tempfile::tempdir().unwrap();
    let gguf_path = dir.path().join("qwen4_embedded_mtp.gguf");
    let mut tokens: Vec<String> = (0..512).map(|i| format!("tok_{i}")).collect();
    tokens[1] = "hello".into();
    tokens[400] = "中文".into();
    tokens[500] = "привет".into();
    tokens[4] = "fn main()".into();
    build_synthetic_qwen4_gguf_vocab(GgmlType::Q3_K, 512)
        .kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(GgufArray::String(tokens)),
        )
        .write_to(&gguf_path);

    let mtp_man = xedeek_model_io::load_embedded_mtp_manifest_and_vocab(
        &gguf_path, &gguf_path, 512, 320, 0.25,
    )
    .unwrap();
    assert_eq!(mtp_man.config.num_hidden_layers, 1);
    assert_eq!(mtp_man.vocab_map.len(), 320);
    assert_eq!(mtp_man.config.active_lm_head_vocab, 320);
    assert_eq!(mtp_man.config.vocab_size, 512);
    assert!(mtp_man.vocab_map.contains(&1));
    assert!(mtp_man.vocab_map.contains(&400));
    assert!(!mtp_man.vocab_map.contains(&500));

    let src = CheckpointSource::open(&gguf_path).unwrap();
    let man = inspect_model_path(&gguf_path).unwrap();
    let fc_emb = src
        .load_linear("mtp.fc_embedding", TensorDType::Q8_0, (128, 128))
        .unwrap();
    let fc_hid = src
        .load_linear("mtp.fc_hidden", TensorDType::Q8_0, (128, 128))
        .unwrap();
    assert_eq!(
        (fc_emb.rows(), fc_emb.cols(), fc_emb.dtype()),
        (256, 256, TensorDType::W4A16G32Asym)
    );
    assert_eq!(
        (fc_hid.rows(), fc_hid.cols(), fc_hid.dtype()),
        (256, 256, TensorDType::W4A16G32Asym)
    );
    let (mtp_gu, mtp_dn) = src
        .load_moe_experts_layer("mtp.layers.", 0, 2, 256, 256, man.moe_quant, (128, 128))
        .unwrap();
    assert_eq!(
        (mtp_gu.dtype(), mtp_dn.dtype()),
        (TensorDType::Q3K, TensorDType::Q3K)
    );
    let pruned_lm = xedeek_model_io::extract_pruned_lm_head_from_hf(
        &gguf_path,
        &mtp_man.vocab_map[..32],
        (128, 128),
    )
    .unwrap();
    assert_eq!(
        (pruned_lm.rows(), pruned_lm.cols(), pruned_lm.dtype()),
        (32, 256, TensorDType::Q5K)
    );
}
