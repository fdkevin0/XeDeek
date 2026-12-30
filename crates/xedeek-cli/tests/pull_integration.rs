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
use xedeek_core::{ModelRegistry, ModelSpec};
use xedeek_model_io::{
    hf_repo_cache_dir, inspect_hf_dir, inspect_model_path, link_snapshot_file, read_hf_ref,
    sha256_file, write_hf_ref, write_safetensors, GgmlType, SafetensorsOutputTensor,
    DEFAULT_HF_REVISION,
};

const AUTOGPTQ_SYM_QZEROS_WORD: u32 = 0x7777_7777;

fn build_synthetic_qwen3_gptq_files(work_dir: &Path) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let config_bytes = serde_json::to_vec_pretty(&json!({
        "model_type": "qwen3", "num_hidden_layers": 1, "hidden_size": 128,
        "intermediate_size": 256, "num_attention_heads": 2, "num_key_value_heads": 2,
        "head_dim": 64, "vocab_size": 64, "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0, "tie_word_embeddings": false,
        "quantization_config": { "quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": false }
    }))
    .unwrap();
    let tokenizer_bytes = serde_json::to_vec_pretty(&json!({
        "model": { "type": "BPE", "vocab": { "a": 0, "b": 1, "<|endoftext|>": 2 }, "merges": [] },
        "added_tokens": [{ "id": 2, "content": "<|endoftext|>", "special": true }]
    }))
    .unwrap();

    let emb = vec![0u8; 64 * 128 * 2];
    let qw: Vec<u8> = vec![0x8888_8888u32; 16 * 128]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let sc: Vec<u8> = vec![0x3C00u16; 128]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let qz: Vec<u8> = vec![AUTOGPTQ_SYM_QZEROS_WORD; 16]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let map = BTreeMap::from([
        (
            "model.embed_tokens.weight".to_owned(),
            SafetensorsOutputTensor {
                dtype: "BF16",
                shape: vec![64, 128],
                data: &emb,
            },
        ),
        (
            "model.layers.0.self_attn.q_proj.qweight".to_owned(),
            SafetensorsOutputTensor {
                dtype: "I32",
                shape: vec![16, 128],
                data: &qw,
            },
        ),
        (
            "model.layers.0.self_attn.q_proj.scales".to_owned(),
            SafetensorsOutputTensor {
                dtype: "F16",
                shape: vec![1, 128],
                data: &sc,
            },
        ),
        (
            "model.layers.0.self_attn.q_proj.qzeros".to_owned(),
            SafetensorsOutputTensor {
                dtype: "I32",
                shape: vec![1, 16],
                data: &qz,
            },
        ),
    ]);
    let st_path = work_dir.join("fixture.safetensors");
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

fn assert_relative_blob_symlink(path: &Path, expected_prefix: &str) {
    let target = fs::read_link(path).expect("snapshot entry must be a symlink");
    let target_s = target.to_string_lossy();
    assert!(
        target_s.starts_with(expected_prefix),
        "expected symlink {} to start with {expected_prefix:?}, got {target_s:?}",
        path.display()
    );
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
    let hf_cache_root = dir.path().join("cache/huggingface/hub");

    let pull_cmd = format!("--json pull TestOrg/Qwen3-Demo --hf-endpoint {url}");
    let rep1 = run_pull_json_ok(dir.path(), &models_root, &pull_cmd).await;
    assert_json_subset(
        &rep1,
        &json!({"repo_id": "TestOrg/Qwen3-Demo", "model_name": "qwen3-demo", "registered": true}),
    );
    assert_eq!(rep1["files_downloaded"].as_array().map(Vec::len), Some(3));
    assert_eq!(rep1["files_skipped"].as_array().map(Vec::len), Some(0));
    assert!(rep1.get("compiled").is_none());

    let repo_dir = hf_repo_cache_dir(&hf_cache_root, "TestOrg/Qwen3-Demo").unwrap();
    let commit = read_hf_ref(&repo_dir, DEFAULT_HF_REVISION)
        .unwrap()
        .expect("refs/main written");
    let dest = repo_dir.join("snapshots").join(&commit);
    assert_eq!(PathBuf::from(rep1["dest_dir"].as_str().unwrap()), dest);
    assert!(dest.join("config.json").is_file() && dest.join("tokenizer.json").is_file());
    assert!(dest.join("model.safetensors").is_file() && !dest.join("notes.txt").exists());
    assert_relative_blob_symlink(&dest.join("config.json"), "../../blobs/");
    assert_relative_blob_symlink(&dest.join("model.safetensors"), "../../blobs/");

    let reg_path = dir.path().join("config/xedeek/models.json");
    let reg = ModelRegistry::load_or_empty(&reg_path).unwrap();
    let entry = reg.get("qwen3-demo").expect("qwen3-demo registered");
    assert_eq!(entry.model, dest);
    assert_eq!(entry.tokenizer, Some(dest.join("tokenizer.json")));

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
    assert_eq!(PathBuf::from(rep3["dest_dir"].as_str().unwrap()), dest);

    let reg_after = ModelRegistry::load_or_empty(&reg_path).unwrap();
    assert!(reg_after.get("custom-alias").is_none() && reg_after.get("qwen3-demo").is_some());
}

fn gguf_push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn gguf_push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    gguf_push_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    gguf_push_str(buf, v);
}

fn gguf_push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    gguf_push_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn gguf_push_kv_u16(buf: &mut Vec<u8>, k: &str, v: u16) {
    gguf_push_str(buf, k);
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn build_synthetic_gguf_shard(
    dense_type: GgmlType,
    split: Option<(u16, u16, u32)>,
    tensors: &[(&str, &[u64], GgmlType)],
) -> Vec<u8> {
    let kv_count = 7u64 + if split.is_some() { 3 } else { 0 };
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&kv_count.to_le_bytes());

    gguf_push_kv_str(&mut buf, "general.architecture", "qwen3");
    gguf_push_kv_u32(&mut buf, "qwen3.block_count", 1);
    gguf_push_kv_u32(&mut buf, "qwen3.embedding_length", 256);
    gguf_push_kv_u32(&mut buf, "qwen3.feed_forward_length", 256);
    gguf_push_kv_u32(&mut buf, "qwen3.attention.head_count", 2);
    gguf_push_kv_u32(&mut buf, "qwen3.attention.head_count_kv", 2);
    gguf_push_kv_u32(&mut buf, "qwen3.attention.key_length", 128);
    if let Some((no, count, total_tensors)) = split {
        gguf_push_kv_u16(&mut buf, "split.no", no);
        gguf_push_kv_u16(&mut buf, "split.count", count);
        gguf_push_kv_u32(&mut buf, "split.tensors.count", total_tensors);
    }

    let _ = dense_type;
    let align = 32usize;
    let mut running_off = 0usize;
    for &(name, dims, dt) in tensors {
        running_off = running_off.div_ceil(align) * align;
        let row_b = dt.row_bytes(dims[0], name).unwrap();
        let rows: u64 = dims[1..].iter().product();
        let byte_len = usize::try_from(row_b * rows).unwrap();
        gguf_push_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(dt as u32).to_le_bytes());
        buf.extend_from_slice(&(running_off as u64).to_le_bytes());
        running_off += byte_len;
    }
    let data_base = buf.len().div_ceil(align) * align;
    buf.resize(data_base + running_off, 0u8);
    buf
}

fn build_single_dense_gguf(dt: GgmlType) -> Vec<u8> {
    let tensors: [(&str, &[u64], GgmlType); 9] = [
        ("token_embd.weight", &[256, 64], dt),
        ("output_norm.weight", &[256], GgmlType::F32),
        ("blk.0.attn_norm.weight", &[256], GgmlType::F32),
        ("blk.0.attn_q.weight", &[256, 256], dt),
        ("blk.0.attn_k.weight", &[256, 256], dt),
        ("blk.0.attn_v.weight", &[256, 256], dt),
        ("blk.0.attn_output.weight", &[256, 256], dt),
        ("blk.0.ffn_norm.weight", &[256], GgmlType::F32),
        ("blk.0.ffn_gate_up.weight", &[256, 512], dt),
    ];
    let mut full = tensors.to_vec();
    full.push(("blk.0.ffn_down.weight", &[256, 256], dt));
    build_synthetic_gguf_shard(dt, None, &full)
}

async fn setup_mock_gguf_hub() -> (tempfile::TempDir, PathBuf, LoopbackHttpServer) {
    let dir = tempdir().unwrap();
    let models_root = dir.path().join("gguf-models");
    let q4_bytes = build_single_dense_gguf(GgmlType::Q4_K);
    let q8_bytes = build_single_dense_gguf(GgmlType::Q8_0);
    let s1 = build_synthetic_gguf_shard(
        GgmlType::Q4_K,
        Some((0, 3, 10)),
        &[
            ("token_embd.weight", &[256, 64], GgmlType::Q4_K),
            ("output_norm.weight", &[256], GgmlType::F32),
            ("blk.0.attn_norm.weight", &[256], GgmlType::F32),
        ],
    );
    let s2 = build_synthetic_gguf_shard(
        GgmlType::Q4_K,
        Some((1, 3, 10)),
        &[
            ("blk.0.attn_q.weight", &[256, 256], GgmlType::Q4_K),
            ("blk.0.attn_k.weight", &[256, 256], GgmlType::Q4_K),
            ("blk.0.attn_v.weight", &[256, 256], GgmlType::Q4_K),
            ("blk.0.attn_output.weight", &[256, 256], GgmlType::Q4_K),
        ],
    );
    let s3 = build_synthetic_gguf_shard(
        GgmlType::Q4_K,
        Some((2, 3, 10)),
        &[
            ("blk.0.ffn_norm.weight", &[256], GgmlType::F32),
            ("blk.0.ffn_gate_up.weight", &[256, 512], GgmlType::Q4_K),
            ("blk.0.ffn_down.weight", &[256, 256], GgmlType::Q4_K),
        ],
    );

    let ngram_bytes = build_synthetic_gguf_shard(
        GgmlType::Q8_0,
        None,
        &[("per_layer_token_embd.weight", &[256, 4], GgmlType::Q8_0)],
    );

    let files = HashMap::from([
        ("Qwen3-0.6B-Q4_K_M.gguf".to_owned(), q4_bytes),
        ("Qwen3-0.6B-Q8_0.gguf".to_owned(), q8_bytes),
        ("mmproj-F16.gguf".to_owned(), vec![0u8; 64]),
        ("ngram/Qwen3-0.6B-ngram-Q8_0.gguf".to_owned(), ngram_bytes),
        ("split/Qwen3-0.6B-IQ4_XS-00001-of-00003.gguf".to_owned(), s1),
        ("split/Qwen3-0.6B-IQ4_XS-00002-of-00003.gguf".to_owned(), s2),
        ("split/Qwen3-0.6B-IQ4_XS-00003-of-00003.gguf".to_owned(), s3),
    ]);
    let server = start_mock_hf("TestOrg/Qwen3-0.6B-GGUF", files).await;
    (dir, models_root, server)
}

#[tokio::test]
async fn binary_pull_gguf_rejects_ambiguous_multi_quant_and_isolates_aliases() {
    let (dir, models_root, server) = setup_mock_gguf_hub().await;
    let url = server.base_url();
    let hf_cache_root = dir.path().join("cache/huggingface/hub");

    let root_c = dir.path().to_path_buf();
    let models_c = models_root.clone();
    let url_c = url.clone();
    let multi_out = tokio::task::spawn_blocking(move || {
        isolated_cmd(&root_c)
            .env("XEDEEK_MODELS_DIR", &models_c)
            .args([
                "--json",
                "pull",
                "TestOrg/Qwen3-0.6B-GGUF",
                "--hf-endpoint",
                &url_c,
            ])
            .output()
            .unwrap()
    })
    .await
    .unwrap();
    assert!(!multi_out.status.success());
    let multi_json: Value = serde_json::from_slice(&multi_out.stdout).unwrap();
    assert_eq!(multi_json["error"], "multiple_gguf_quantizations");
    assert_eq!(
        multi_json["available_quants"].as_array().map(Vec::len),
        Some(3)
    );

    let rep_q4 = run_pull_json_ok(
        dir.path(),
        &models_root,
        &format!("--json pull TestOrg/Qwen3-0.6B-GGUF:Q4_K_M --hf-endpoint {url}"),
    )
    .await;
    assert_json_subset(
        &rep_q4,
        &json!({"model_name": "qwen3-0.6b-gguf-q4-k-m", "registered": true}),
    );
    assert_eq!(
        rep_q4["files_downloaded"],
        json!(["Qwen3-0.6B-Q4_K_M.gguf", "ngram/Qwen3-0.6B-ngram-Q8_0.gguf"])
    );

    let rep_q8 = run_pull_json_ok(
        dir.path(),
        &models_root,
        &format!("--json pull TestOrg/Qwen3-0.6B-GGUF --quant Q8_0 --hf-endpoint {url}"),
    )
    .await;
    assert_json_subset(
        &rep_q8,
        &json!({"model_name": "qwen3-0.6b-gguf-q8-0", "registered": true}),
    );
    assert_eq!(rep_q8["files_downloaded"], json!(["Qwen3-0.6B-Q8_0.gguf"]));
    assert_eq!(
        rep_q8["files_skipped"],
        json!(["ngram/Qwen3-0.6B-ngram-Q8_0.gguf"])
    );

    let repo_dir = hf_repo_cache_dir(&hf_cache_root, "TestOrg/Qwen3-0.6B-GGUF").unwrap();
    let commit = read_hf_ref(&repo_dir, DEFAULT_HF_REVISION)
        .unwrap()
        .expect("refs/main present");
    let snap = repo_dir.join("snapshots").join(&commit);
    assert_eq!(PathBuf::from(rep_q4["dest_dir"].as_str().unwrap()), snap);
    assert_eq!(PathBuf::from(rep_q8["dest_dir"].as_str().unwrap()), snap);
    assert_relative_blob_symlink(&snap.join("Qwen3-0.6B-Q4_K_M.gguf"), "../../blobs/");
    assert_relative_blob_symlink(
        &snap.join("ngram/Qwen3-0.6B-ngram-Q8_0.gguf"),
        "../../../blobs/",
    );

    let reg = ModelRegistry::load_or_empty(dir.path().join("config/xedeek/models.json")).unwrap();
    let e_q4 = reg.get("qwen3-0.6b-gguf-q4-k-m").unwrap();
    let e_q8 = reg.get("qwen3-0.6b-gguf-q8-0").unwrap();
    assert_eq!(e_q4.model, snap.join("Qwen3-0.6B-Q4_K_M.gguf"));
    assert_eq!(e_q4.tokenizer, None);
    assert_eq!(e_q8.model, snap.join("Qwen3-0.6B-Q8_0.gguf"));
    assert_eq!(e_q8.tokenizer, None);
}

#[tokio::test]
async fn binary_pull_gguf_downloads_three_shard_split_and_lists_models() {
    let (dir, models_root, server) = setup_mock_gguf_hub().await;
    let url = server.base_url();
    let hf_cache_root = dir.path().join("cache/huggingface/hub");

    run_pull_json_ok(
        dir.path(),
        &models_root,
        &format!("--json pull TestOrg/Qwen3-0.6B-GGUF:Q4_K_M --hf-endpoint {url}"),
    )
    .await;
    run_pull_json_ok(
        dir.path(),
        &models_root,
        &format!("--json pull TestOrg/Qwen3-0.6B-GGUF --quant Q8_0 --hf-endpoint {url}"),
    )
    .await;

    let rep_split = run_pull_json_ok(
        dir.path(),
        &models_root,
        &format!("--json pull TestOrg/Qwen3-0.6B-GGUF:IQ4_XS --hf-endpoint {url}"),
    )
    .await;
    assert_json_subset(
        &rep_split,
        &json!({"model_name": "qwen3-0.6b-gguf-iq4-xs", "registered": true}),
    );
    assert_eq!(
        rep_split["files_downloaded"].as_array().map(Vec::len),
        Some(3)
    );
    assert_eq!(
        rep_split["files_skipped"],
        json!(["ngram/Qwen3-0.6B-ngram-Q8_0.gguf"])
    );

    let repo_dir = hf_repo_cache_dir(&hf_cache_root, "TestOrg/Qwen3-0.6B-GGUF").unwrap();
    let commit = read_hf_ref(&repo_dir, DEFAULT_HF_REVISION)
        .unwrap()
        .expect("refs/main present");
    let snap = repo_dir.join("snapshots").join(&commit);
    assert_relative_blob_symlink(
        &snap.join("split/Qwen3-0.6B-IQ4_XS-00001-of-00003.gguf"),
        "../../../blobs/",
    );

    let reg = ModelRegistry::load_or_empty(dir.path().join("config/xedeek/models.json")).unwrap();
    let e_sp = reg.get("qwen3-0.6b-gguf-iq4-xs").unwrap();
    assert_eq!(
        e_sp.model,
        snap.join("split/Qwen3-0.6B-IQ4_XS-00001-of-00003.gguf")
    );
    assert_eq!(
        inspect_model_path(&e_sp.model)
            .unwrap()
            .config
            .num_hidden_layers,
        1
    );

    let ls_rows = run_pull_json_ok(dir.path(), &models_root, "--json ls").await;
    assert_eq!(ls_rows.as_array().map(Vec::len), Some(3));
    assert_json_subset(
        &ls_rows,
        &json!([
            {"id": "qwen3-0.6b-gguf-iq4-xs", "arch": "qwen3-dense (1L)"},
            {"id": "qwen3-0.6b-gguf-q4-k-m", "arch": "qwen3-dense (1L)"},
            {"id": "qwen3-0.6b-gguf-q8-0", "arch": "qwen3-dense (1L)"}
        ]),
    );
    assert!(ls_rows[0]["size_gib"].as_f64().is_some_and(|s| s > 0.0));
}

fn seed_preexisting_hf_snapshot(
    hf_cache_root: &Path,
    repo_id: &str,
    commit: &str,
    files: &[(&str, &[u8])],
) -> PathBuf {
    let repo_dir = hf_repo_cache_dir(hf_cache_root, repo_id).unwrap();
    let blobs = repo_dir.join("blobs");
    fs::create_dir_all(&blobs).unwrap();
    for (idx, (rfilename, bytes)) in files.iter().enumerate() {
        let tmp_blob = blobs.join(format!("seed-{idx}"));
        fs::write(&tmp_blob, bytes).unwrap();
        let digest = sha256_file(&tmp_blob).unwrap();
        fs::rename(&tmp_blob, blobs.join(&digest)).unwrap();
        link_snapshot_file(&repo_dir, commit, rfilename, &digest).unwrap();
    }
    write_hf_ref(&repo_dir, DEFAULT_HF_REVISION, commit).unwrap();
    repo_dir.join("snapshots").join(commit)
}

#[tokio::test]
async fn binary_read_through_preexisting_hf_cache_and_legacy_models_compat() {
    let dir = tempdir().unwrap();
    let fixture_dir = dir.path().join("fixture");
    fs::create_dir_all(&fixture_dir).unwrap();
    let (cfg_bytes, tok_bytes, st_bytes) = build_synthetic_qwen3_gptq_files(&fixture_dir);

    let custom_hub = dir.path().join("shared-hf-hub");
    let commit = "fedcba9876543210fedcba9876543210fedcba98";
    let expected_snap = seed_preexisting_hf_snapshot(
        &custom_hub,
        "PreCached/Qwen3-Demo",
        commit,
        &[
            ("config.json", &cfg_bytes),
            ("tokenizer.json", &tok_bytes),
            ("model.safetensors", &st_bytes),
        ],
    );

    let legacy_dir = dir.path().join("data/xedeek/models/legacy-qwen3");
    fs::create_dir_all(&legacy_dir).unwrap();
    fs::write(legacy_dir.join("config.json"), &cfg_bytes).unwrap();
    fs::write(legacy_dir.join("tokenizer.json"), &tok_bytes).unwrap();
    fs::write(legacy_dir.join("model.safetensors"), &st_bytes).unwrap();
    let reg_path = dir.path().join("config/xedeek/models.json");
    let mut reg = ModelRegistry::new();
    reg.insert("legacy-qwen3", ModelSpec::new("legacy-qwen3"))
        .unwrap();
    reg.save(&reg_path).unwrap();

    let root_c = dir.path().to_path_buf();
    let hub_c = custom_hub.clone();
    let pull_out = tokio::task::spawn_blocking(move || {
        isolated_cmd(&root_c)
            .env("HUGGINGFACE_HUB_CACHE", &hub_c)
            .args(["--json", "pull", "PreCached/Qwen3-Demo"])
            .output()
            .unwrap()
    })
    .await
    .unwrap();
    assert!(
        pull_out.status.success(),
        "offline read-through pull must succeed without network; stderr: {}",
        String::from_utf8_lossy(&pull_out.stderr)
    );
    let rep: Value = serde_json::from_slice(&pull_out.stdout).unwrap();
    assert_eq!(rep["files_downloaded"].as_array().map(Vec::len), Some(0));
    assert_eq!(rep["files_skipped"].as_array().map(Vec::len), Some(3));
    assert_eq!(
        PathBuf::from(rep["dest_dir"].as_str().unwrap()),
        expected_snap
    );

    let root_ls = dir.path().to_path_buf();
    let ls_out = tokio::task::spawn_blocking(move || {
        isolated_cmd(&root_ls)
            .args(["--json", "ls"])
            .output()
            .unwrap()
    })
    .await
    .unwrap();
    assert!(ls_out.status.success());
    let rows: Value = serde_json::from_slice(&ls_out.stdout).unwrap();
    assert_json_subset(
        &rows,
        &json!([
            {"id": "legacy-qwen3", "arch": "qwen3-dense (1L)"},
            {"id": "qwen3-demo", "arch": "qwen3-dense (1L)"}
        ]),
    );
    assert!(rows[0]["size_gib"].as_f64().is_some_and(|s| s > 0.0));
    assert!(rows[1]["size_gib"].as_f64().is_some_and(|s| s > 0.0));
}

#[tokio::test]
async fn binary_bench_unsupported_gguf_short_circuits_sniffer() {
    let dir = tempdir().unwrap();
    let bad_gguf = dir.path().join("unsupported_iq1s.gguf");
    fs::write(&bad_gguf, build_single_dense_gguf(GgmlType::IQ1_S)).unwrap();
    let bench_err = isolated_cmd(dir.path())
        .args(["bench", bad_gguf.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bench_err.status.success());
    let stderr = String::from_utf8_lossy(&bench_err.stderr);
    assert!(stderr.contains("IQ1_S"), "stderr: {stderr}");
    assert!(
        !stderr.to_ascii_lowercase().contains("safetensors"),
        "stderr: {stderr}"
    );
}
