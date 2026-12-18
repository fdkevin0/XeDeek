//! Deterministic loopback HTTP integration tests for `xedeek pull <repo_id>` and
//! direct HuggingFace Safetensors directory inspection via `xedeek ls`.

mod common;

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::http::{bytes_response, json_response, LoopbackHttpServer};
use common::{assert_json_subset, isolated_cmd};
use hyper::StatusCode;
use serde_json::{json, Value};
use tempfile::tempdir;
use xedeek_core::ModelRegistry;
use xedeek_hf::{inspect_hf_dir, write_safetensors, SafetensorsOutputTensor};

const AUTOGPTQ_SYM_QZEROS_WORD: u32 = 0x7777_7777;

fn det_matrix(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.5
        })
        .collect()
}

fn build_synthetic_qwen3_gptq_files(work_dir: &Path) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (hidden, inter, vocab, n_heads, n_kv, head_dim) = (128, 256, 64, 2, 2, 64);

    let config_bytes = serde_json::to_vec_pretty(&json!({
        "model_type": "qwen3", "num_hidden_layers": 1, "hidden_size": hidden,
        "intermediate_size": inter, "num_attention_heads": n_heads, "num_key_value_heads": n_kv,
        "head_dim": head_dim, "vocab_size": vocab, "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0, "tie_word_embeddings": false,
        "quantization_config": { "quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": false }
    }))
    .unwrap();

    let tokenizer_bytes = serde_json::to_vec_pretty(&json!({
        "model": { "type": "BPE", "vocab": { "a": 0, "b": 1, "<|endoftext|>": 2 }, "merges": [] },
        "added_tokens": [{ "id": 2, "content": "<|endoftext|>", "special": true }]
    }))
    .unwrap();

    let mut owned: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let f32_b = |n, seed| {
        det_matrix(n, seed)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect()
    };
    let bf16_b = |n, seed| {
        det_matrix(n, seed)
            .into_iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    };

    for (name, dtype, shape, bytes) in [
        (
            "model.embed_tokens.weight",
            "BF16",
            vec![vocab, hidden],
            bf16_b(vocab * hidden, 1),
        ),
        ("model.norm.weight", "F32", vec![hidden], f32_b(hidden, 2)),
        (
            "lm_head.weight",
            "BF16",
            vec![vocab, hidden],
            bf16_b(vocab * hidden, 3),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            "F32",
            vec![hidden],
            f32_b(hidden, 4),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "F32",
            vec![hidden],
            f32_b(hidden, 5),
        ),
        (
            "model.layers.0.self_attn.q_norm.weight",
            "F32",
            vec![head_dim],
            f32_b(head_dim, 6),
        ),
        (
            "model.layers.0.self_attn.k_norm.weight",
            "F32",
            vec![head_dim],
            f32_b(head_dim, 7),
        ),
    ] {
        owned.insert(name.to_owned(), (dtype, shape, bytes));
    }

    for (prefix, n, k) in [
        (
            "model.layers.0.self_attn.q_proj",
            n_heads * head_dim,
            hidden,
        ),
        ("model.layers.0.self_attn.k_proj", n_kv * head_dim, hidden),
        ("model.layers.0.self_attn.v_proj", n_kv * head_dim, hidden),
        (
            "model.layers.0.self_attn.o_proj",
            hidden,
            n_heads * head_dim,
        ),
        ("model.layers.0.mlp.gate_proj", inter, hidden),
        ("model.layers.0.mlp.up_proj", inter, hidden),
        ("model.layers.0.mlp.down_proj", hidden, inter),
    ] {
        let qw = vec![0x8888_8888u32; (k / 8) * n]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let sc = vec![0x3C00u16; (k / 128) * n]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let qz = vec![AUTOGPTQ_SYM_QZEROS_WORD; (k / 128) * (n / 8)]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        owned.insert(format!("{prefix}.qweight"), ("I32", vec![k / 8, n], qw));
        owned.insert(format!("{prefix}.scales"), ("F16", vec![k / 128, n], sc));
        owned.insert(
            format!("{prefix}.qzeros"),
            ("I32", vec![k / 128, n / 8], qz),
        );
    }

    let st_path = work_dir.join("fixture.safetensors");
    let map: BTreeMap<String, SafetensorsOutputTensor<'_>> = owned
        .iter()
        .map(|(k, (dtype, shape, data))| {
            (
                k.clone(),
                SafetensorsOutputTensor {
                    dtype,
                    shape: shape.clone(),
                    data,
                },
            )
        })
        .collect();
    write_safetensors(&st_path, &map, None).unwrap();
    (config_bytes, tokenizer_bytes, fs::read(&st_path).unwrap())
}

async fn start_mock_hf(repo_id: &str, files: HashMap<String, Vec<u8>>) -> LoopbackHttpServer {
    let siblings: Vec<Value> = files
        .iter()
        .map(|(name, data)| json!({ "rfilename": name, "size": data.len() }))
        .chain(std::iter::once(
            json!({ "rfilename": "notes.txt", "size": 12 }),
        ))
        .collect();
    let meta = Arc::new(json!({ "siblings": siblings }));
    let meta_path = Arc::new(format!("/api/models/{repo_id}?blobs=true"));
    let file_prefix = Arc::new(format!("/{repo_id}/resolve/main/"));
    let files = Arc::new(files);

    LoopbackHttpServer::start(move |req| {
        let (meta, mp, fp, fs) = (
            Arc::clone(&meta),
            Arc::clone(&meta_path),
            Arc::clone(&file_prefix),
            Arc::clone(&files),
        );
        async move {
            let path = req.uri().path_and_query().map_or("", |pq| pq.as_str());
            if path == mp.as_str() {
                Ok(json_response(StatusCode::OK, &meta))
            } else if let Some(b) = path.strip_prefix(fp.as_str()).and_then(|rel| fs.get(rel)) {
                Ok(bytes_response(
                    StatusCode::OK,
                    "application/octet-stream",
                    b.clone(),
                ))
            } else {
                Ok(bytes_response(
                    StatusCode::NOT_FOUND,
                    "text/plain",
                    b"not found".as_slice(),
                ))
            }
        }
    })
    .await
}

fn run_pull_json_ok(
    root: &Path,
    models_root: &Path,
    args: &str,
) -> impl std::future::Future<Output = Value> {
    let (root, models_root) = (root.to_path_buf(), models_root.to_path_buf());
    let argv: Vec<String> = args.split_whitespace().map(str::to_owned).collect();
    async move {
        let out = tokio::task::spawn_blocking(move || {
            isolated_cmd(&root)
                .env("XEDEEK_MODELS_DIR", &models_root)
                .args(&argv)
                .output()
                .unwrap()
        })
        .await
        .unwrap();
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
}

#[tokio::test]
async fn binary_pull_downloads_registers_skips_existing_and_inspects_hf_dir() {
    let dir = tempdir().unwrap();
    let fixture_dir = dir.path().join("fixture");
    fs::create_dir_all(&fixture_dir).unwrap();
    let (cfg_bytes, tok_bytes, st_bytes) = build_synthetic_qwen3_gptq_files(&fixture_dir);

    let files = HashMap::from([
        ("config.json".to_owned(), cfg_bytes),
        ("tokenizer.json".to_owned(), tok_bytes),
        ("model.safetensors".to_owned(), st_bytes),
    ]);
    let server = start_mock_hf("TestOrg/Qwen3-Demo", files).await;
    let url = server.base_url();
    let models_root = dir.path().join("custom-models");

    let pull_cmd = format!("--json pull TestOrg/Qwen3-Demo --hf-endpoint {url}");
    let rep1 = run_pull_json_ok(dir.path(), &models_root, &pull_cmd).await;
    assert_json_subset(
        &rep1,
        &json!({"repo_id": "TestOrg/Qwen3-Demo", "model_name": "qwen3-demo", "registered": true}),
    );
    assert_eq!(rep1["files_downloaded"].as_array().map(Vec::len), Some(3));
    assert_eq!(rep1["files_skipped"].as_array().map(Vec::len), Some(0));
    assert!(rep1.get("compiled").is_none());

    let dest = models_root.join("qwen3-demo");
    assert!(dest.join("config.json").is_file() && dest.join("tokenizer.json").is_file());
    assert!(dest.join("model.safetensors").is_file() && !dest.join("notes.txt").exists());

    let reg_path = dir.path().join("config/xedeek/models.json");
    let reg = ModelRegistry::load_or_empty(&reg_path).unwrap();
    let entry = reg.get("qwen3-demo").expect("qwen3-demo registered");
    assert_eq!(entry.model, PathBuf::from("qwen3-demo"));
    assert_eq!(
        entry.tokenizer,
        Some(PathBuf::from("qwen3-demo/tokenizer.json"))
    );

    let rep2 = run_pull_json_ok(dir.path(), &models_root, &pull_cmd).await;
    assert_eq!(rep2["files_downloaded"].as_array().map(Vec::len), Some(0));
    assert_eq!(rep2["files_skipped"].as_array().map(Vec::len), Some(3));
    assert_eq!(inspect_hf_dir(&dest).unwrap().config.num_hidden_layers, 1);

    let rows = run_pull_json_ok(dir.path(), &models_root, "--json ls").await;
    assert_json_subset(
        &rows,
        &json!([{"id": "qwen3-demo", "arch": "qwen3-dense (1L)"}]),
    );
    assert!(rows[0]["size_gib"].as_f64().is_some_and(|s| s > 0.0));

    let rep3 = run_pull_json_ok(
        dir.path(),
        &models_root,
        &format!("--json pull TestOrg/Qwen3-Demo --name custom-alias --hf-endpoint {url} --force --no-register"),
    )
    .await;
    assert_json_subset(
        &rep3,
        &json!({"model_name": "custom-alias", "registered": false}),
    );
    assert_eq!(rep3["files_downloaded"].as_array().map(Vec::len), Some(3));
    assert!(models_root.join("custom-alias/model.safetensors").is_file());

    let reg_after = ModelRegistry::load_or_empty(&reg_path).unwrap();
    assert!(reg_after.get("custom-alias").is_none() && reg_after.get("qwen3-demo").is_some());

    let help = isolated_cmd(dir.path())
        .args(["bench", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success() && String::from_utf8_lossy(&help.stdout).contains("--ple-quant"));

    let legacy = isolated_cmd(dir.path())
        .args(["convert", "--help"])
        .output()
        .unwrap();
    assert!(!legacy.status.success());
}
