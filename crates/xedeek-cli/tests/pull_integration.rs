//! Deterministic loopback HTTP integration tests for `xedeek pull <repo_id>` and
//! direct HuggingFace Safetensors directory inspection via `xedeek ls`.

mod common;

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

use common::isolated_cmd;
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

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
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
    .expect("serialize config.json");

    let tokenizer_bytes = serde_json::to_vec_pretty(&json!({
        "model": { "type": "BPE", "vocab": { "a": 0, "b": 1, "<|endoftext|>": 2 }, "merges": [] },
        "added_tokens": [{ "id": 2, "content": "<|endoftext|>", "special": true }]
    }))
    .expect("serialize tokenizer.json");

    let mut owned: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
    let mut put = |name: &str, dtype: &'static str, shape: Vec<usize>, bytes: Vec<u8>| {
        owned.insert(name.to_owned(), (dtype, shape, bytes));
    };
    put(
        "model.embed_tokens.weight",
        "BF16",
        vec![vocab, hidden],
        bf16_bytes(&det_matrix(vocab * hidden, 1)),
    );
    put(
        "model.norm.weight",
        "F32",
        vec![hidden],
        f32_bytes(&det_matrix(hidden, 2)),
    );
    put(
        "lm_head.weight",
        "BF16",
        vec![vocab, hidden],
        bf16_bytes(&det_matrix(vocab * hidden, 3)),
    );
    put(
        "model.layers.0.input_layernorm.weight",
        "F32",
        vec![hidden],
        f32_bytes(&det_matrix(hidden, 4)),
    );
    put(
        "model.layers.0.post_attention_layernorm.weight",
        "F32",
        vec![hidden],
        f32_bytes(&det_matrix(hidden, 5)),
    );
    put(
        "model.layers.0.self_attn.q_norm.weight",
        "F32",
        vec![head_dim],
        f32_bytes(&det_matrix(head_dim, 6)),
    );
    put(
        "model.layers.0.self_attn.k_norm.weight",
        "F32",
        vec![head_dim],
        f32_bytes(&det_matrix(head_dim, 7)),
    );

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
        put(&format!("{prefix}.qweight"), "I32", vec![k / 8, n], qw);
        put(&format!("{prefix}.scales"), "F16", vec![k / 128, n], sc);
        put(&format!("{prefix}.qzeros"), "I32", vec![k / 128, n / 8], qz);
    }

    let st_path = work_dir.join("fixture.safetensors");
    let map: BTreeMap<String, SafetensorsOutputTensor<'_>> = owned
        .iter()
        .map(|(k, (dtype, shape, bytes))| {
            (
                k.clone(),
                SafetensorsOutputTensor {
                    dtype,
                    shape: shape.clone(),
                    data: bytes,
                },
            )
        })
        .collect();
    write_safetensors(&st_path, &map, None).expect("write fixture safetensors");
    let st_bytes = fs::read(&st_path).expect("read fixture safetensors");
    (config_bytes, tokenizer_bytes, st_bytes)
}

struct MockHfServer {
    base_url: String,
    stop: Arc<AtomicBool>,
    addr: std::net::SocketAddr,
    thread: Option<thread::JoinHandle<()>>,
}

impl MockHfServer {
    fn start(repo_id: &str, files: HashMap<String, Vec<u8>>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local_addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let siblings: Vec<Value> = files
            .iter()
            .map(|(name, data)| json!({ "rfilename": name, "size": data.len() }))
            .chain(std::iter::once(
                json!({ "rfilename": "notes.txt", "size": 12 }),
            ))
            .collect();
        let meta_body = serde_json::to_vec(&json!({ "siblings": siblings })).expect("meta json");
        let meta_path = format!("/api/models/{repo_id}?blobs=true");
        let file_prefix = format!("/{repo_id}/resolve/main/");

        let handle = thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut stream) = stream else { continue };
                let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
                    continue;
                }
                let mut header_line = String::new();
                while reader.read_line(&mut header_line).is_ok() {
                    if header_line == "\r\n" || header_line == "\n" || header_line.is_empty() {
                        break;
                    }
                    header_line.clear();
                }
                let path = req_line.split_whitespace().nth(1).unwrap_or("");
                let (status, ct, body): (&str, &str, &[u8]) = if path == meta_path {
                    ("200 OK", "application/json", &meta_body)
                } else if let Some(rel) = path.strip_prefix(&file_prefix) {
                    match files.get(rel) {
                        Some(bytes) => ("200 OK", "application/octet-stream", bytes.as_slice()),
                        None => ("404 Not Found", "text/plain", b"not found"),
                    }
                } else {
                    ("404 Not Found", "text/plain", b"not found")
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(body);
                let _ = stream.flush();
            }
        });

        Self {
            base_url: format!("http://{addr}"),
            stop,
            addr,
            thread: Some(handle),
        }
    }
}

impl Drop for MockHfServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(self.addr);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

fn run_json_ok(root: &Path, models_root: &Path, args: &[&str]) -> Value {
    let out = isolated_cmd(root)
        .env("XEDEEK_MODELS_DIR", models_root)
        .args(args)
        .output()
        .expect("run xedeek");
    assert!(
        out.status.success(),
        "xedeek {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("parse JSON stdout")
}

#[test]
fn binary_pull_downloads_registers_skips_existing_and_inspects_hf_dir() {
    let dir = tempdir().expect("tempdir");
    let fixture_dir = dir.path().join("fixture");
    fs::create_dir_all(&fixture_dir).expect("mkdir fixture");
    let (cfg_bytes, tok_bytes, st_bytes) = build_synthetic_qwen3_gptq_files(&fixture_dir);

    let files = HashMap::from([
        ("config.json".to_owned(), cfg_bytes),
        ("tokenizer.json".to_owned(), tok_bytes),
        ("model.safetensors".to_owned(), st_bytes),
    ]);
    let server = MockHfServer::start("TestOrg/Qwen3-Demo", files);
    let models_root = dir.path().join("custom-models");

    let rep1 = run_json_ok(
        dir.path(),
        &models_root,
        &[
            "--json",
            "pull",
            "TestOrg/Qwen3-Demo",
            "--hf-endpoint",
            &server.base_url,
        ],
    );
    assert_eq!(rep1["repo_id"], "TestOrg/Qwen3-Demo");
    assert_eq!(rep1["model_name"], "qwen3-demo");
    assert_eq!(rep1["registered"], true);
    assert_eq!(rep1["files_downloaded"].as_array().map(Vec::len), Some(3));
    assert_eq!(rep1["files_skipped"].as_array().map(Vec::len), Some(0));
    assert!(rep1.get("compiled").is_none());

    let dest_dir = models_root.join("qwen3-demo");
    assert!(dest_dir.join("config.json").is_file());
    assert!(dest_dir.join("tokenizer.json").is_file());
    assert!(dest_dir.join("model.safetensors").is_file());
    assert!(!dest_dir.join("notes.txt").exists());

    let reg_path = dir.path().join("config/xedeek/models.json");
    let reg = ModelRegistry::load_or_empty(&reg_path).expect("load models.json");
    let entry = reg.get("qwen3-demo").expect("qwen3-demo registered");
    assert_eq!(entry.model, std::path::PathBuf::from("qwen3-demo"));
    assert_eq!(
        entry.tokenizer,
        Some(std::path::PathBuf::from("qwen3-demo/tokenizer.json"))
    );

    let rep2 = run_json_ok(
        dir.path(),
        &models_root,
        &[
            "--json",
            "pull",
            "TestOrg/Qwen3-Demo",
            "--hf-endpoint",
            &server.base_url,
        ],
    );
    assert_eq!(rep2["files_downloaded"].as_array().map(Vec::len), Some(0));
    assert_eq!(rep2["files_skipped"].as_array().map(Vec::len), Some(3));
    assert_eq!(
        inspect_hf_dir(&dest_dir)
            .expect("inspect HF dir")
            .config
            .num_hidden_layers,
        1
    );

    let rows = run_json_ok(dir.path(), &models_root, &["--json", "ls"]);
    assert_eq!(rows[0]["id"], "qwen3-demo");
    assert_eq!(rows[0]["arch"], "qwen3-dense (1L)");
    assert!(rows[0]["size_gib"].as_f64().is_some_and(|s| s > 0.0));

    let rep3 = run_json_ok(
        dir.path(),
        &models_root,
        &[
            "--json",
            "pull",
            "TestOrg/Qwen3-Demo",
            "--name",
            "custom-alias",
            "--hf-endpoint",
            &server.base_url,
            "--force",
            "--no-register",
        ],
    );
    assert_eq!(rep3["model_name"], "custom-alias");
    assert_eq!(rep3["registered"], false);
    assert_eq!(rep3["files_downloaded"].as_array().map(Vec::len), Some(3));
    assert!(models_root.join("custom-alias/model.safetensors").is_file());

    let reg_after = ModelRegistry::load_or_empty(&reg_path).expect("reload models.json");
    assert!(reg_after.get("custom-alias").is_none());
    assert!(reg_after.get("qwen3-demo").is_some());

    let help = isolated_cmd(dir.path())
        .args(["bench", "--help"])
        .output()
        .expect("run bench --help");
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("--ple-quant"));

    let legacy = isolated_cmd(dir.path())
        .args(["convert", "--help"])
        .output()
        .expect("run legacy convert");
    assert!(!legacy.status.success());
}
