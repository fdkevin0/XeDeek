//! Deterministic loopback HTTP integration tests for `xedeek pull <repo_id>` and
//! direct HuggingFace Safetensors directory inspection via `xedeek ls`.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::Command as StdCommand;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

use serde_json::{json, Value};
use tempfile::tempdir;
use xedeek_core::ModelRegistry;
use xedeek_hf::{inspect_hf_dir, write_safetensors, SafetensorsOutputTensor};

const AUTOGPTQ_SYM_QZEROS_WORD: u32 = 0x7777_7777;

fn xedeek_bin() -> &'static str {
    env!("CARGO_BIN_EXE_xedeek")
}

fn isolated_cmd(root: &Path) -> StdCommand {
    let mut cmd = StdCommand::new(xedeek_bin());
    cmd.env_clear()
        .env("HOME", root.join("home"))
        .env("XDG_CONFIG_HOME", root.join("config"))
        .env("XDG_STATE_HOME", root.join("state"))
        .env("XDG_CACHE_HOME", root.join("cache"))
        .env("XDG_DATA_HOME", root.join("data"))
        .env("XDG_RUNTIME_DIR", root.join("run"))
        .env("TMPDIR", root.join("tmp"));
    fs::create_dir_all(root.join("tmp")).expect("create tmpdir");
    cmd
}

struct OwnedTensor {
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn det_matrix(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * 0.5);
    }
    out
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let bits = (v.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn build_synthetic_qwen3_gptq_files(work_dir: &Path) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let hidden = 128usize;
    let inter = 256usize;
    let vocab = 64usize;
    let n_heads = 2usize;
    let n_kv = 2usize;
    let head_dim = 64usize;

    let config_bytes = serde_json::to_vec_pretty(&json!({
        "model_type": "qwen3",
        "num_hidden_layers": 1,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": false,
        "quantization_config": {
            "quant_method": "gptq",
            "bits": 4,
            "group_size": 128,
            "sym": true,
            "desc_act": false
        }
    }))
    .expect("serialize config.json");

    let tokenizer_bytes = serde_json::to_vec_pretty(&json!({
        "model": {
            "type": "BPE",
            "vocab": { "a": 0, "b": 1, "<|endoftext|>": 2 },
            "merges": []
        },
        "added_tokens": [
            { "id": 2, "content": "<|endoftext|>", "special": true }
        ]
    }))
    .expect("serialize tokenizer.json");

    let mut owned = BTreeMap::new();
    let insert_gptq =
        |map: &mut BTreeMap<String, OwnedTensor>, prefix: &str, n: usize, k: usize| {
            let qw_words = vec![0x8888_8888u32; (k / 8) * n];
            let mut qw_bytes = Vec::with_capacity(qw_words.len() * 4);
            for w in &qw_words {
                qw_bytes.extend_from_slice(&w.to_le_bytes());
            }
            let sc_bits = vec![0x3C00u16; (k / 128) * n];
            let mut sc_bytes = Vec::with_capacity(sc_bits.len() * 2);
            for s in &sc_bits {
                sc_bytes.extend_from_slice(&s.to_le_bytes());
            }
            let qz_words = vec![AUTOGPTQ_SYM_QZEROS_WORD; (k / 128) * (n / 8)];
            let mut qz_bytes = Vec::with_capacity(qz_words.len() * 4);
            for z in &qz_words {
                qz_bytes.extend_from_slice(&z.to_le_bytes());
            }
            map.insert(
                format!("{prefix}.qweight"),
                OwnedTensor {
                    dtype: "I32",
                    shape: vec![k / 8, n],
                    bytes: qw_bytes,
                },
            );
            map.insert(
                format!("{prefix}.scales"),
                OwnedTensor {
                    dtype: "F16",
                    shape: vec![k / 128, n],
                    bytes: sc_bytes,
                },
            );
            map.insert(
                format!("{prefix}.qzeros"),
                OwnedTensor {
                    dtype: "I32",
                    shape: vec![k / 128, n / 8],
                    bytes: qz_bytes,
                },
            );
        };

    owned.insert(
        "model.embed_tokens.weight".to_owned(),
        OwnedTensor {
            dtype: "BF16",
            shape: vec![vocab, hidden],
            bytes: f32_to_bf16_le_bytes(&det_matrix(vocab * hidden, 1)),
        },
    );
    owned.insert(
        "model.norm.weight".to_owned(),
        OwnedTensor {
            dtype: "F32",
            shape: vec![hidden],
            bytes: f32_to_le_bytes(&det_matrix(hidden, 2)),
        },
    );
    owned.insert(
        "lm_head.weight".to_owned(),
        OwnedTensor {
            dtype: "BF16",
            shape: vec![vocab, hidden],
            bytes: f32_to_bf16_le_bytes(&det_matrix(vocab * hidden, 3)),
        },
    );
    owned.insert(
        "model.layers.0.input_layernorm.weight".to_owned(),
        OwnedTensor {
            dtype: "F32",
            shape: vec![hidden],
            bytes: f32_to_le_bytes(&det_matrix(hidden, 4)),
        },
    );
    owned.insert(
        "model.layers.0.post_attention_layernorm.weight".to_owned(),
        OwnedTensor {
            dtype: "F32",
            shape: vec![hidden],
            bytes: f32_to_le_bytes(&det_matrix(hidden, 5)),
        },
    );
    owned.insert(
        "model.layers.0.self_attn.q_norm.weight".to_owned(),
        OwnedTensor {
            dtype: "F32",
            shape: vec![head_dim],
            bytes: f32_to_le_bytes(&det_matrix(head_dim, 6)),
        },
    );
    owned.insert(
        "model.layers.0.self_attn.k_norm.weight".to_owned(),
        OwnedTensor {
            dtype: "F32",
            shape: vec![head_dim],
            bytes: f32_to_le_bytes(&det_matrix(head_dim, 7)),
        },
    );
    insert_gptq(
        &mut owned,
        "model.layers.0.self_attn.q_proj",
        n_heads * head_dim,
        hidden,
    );
    insert_gptq(
        &mut owned,
        "model.layers.0.self_attn.k_proj",
        n_kv * head_dim,
        hidden,
    );
    insert_gptq(
        &mut owned,
        "model.layers.0.self_attn.v_proj",
        n_kv * head_dim,
        hidden,
    );
    insert_gptq(
        &mut owned,
        "model.layers.0.self_attn.o_proj",
        hidden,
        n_heads * head_dim,
    );
    insert_gptq(&mut owned, "model.layers.0.mlp.gate_proj", inter, hidden);
    insert_gptq(&mut owned, "model.layers.0.mlp.up_proj", inter, hidden);
    insert_gptq(&mut owned, "model.layers.0.mlp.down_proj", hidden, inter);

    let st_path = work_dir.join("fixture.safetensors");
    let map: BTreeMap<String, SafetensorsOutputTensor<'_>> = owned
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                SafetensorsOutputTensor {
                    dtype: v.dtype,
                    shape: v.shape.clone(),
                    data: &v.bytes,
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
                let Ok(mut stream) = stream else {
                    continue;
                };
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
                let (status, content_type, body): (&str, &str, &[u8]) = if path == meta_path {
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
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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

#[test]
fn binary_pull_downloads_registers_skips_existing_and_inspects_hf_dir() {
    let dir = tempdir().expect("tempdir");
    let fixture_dir = dir.path().join("fixture");
    fs::create_dir_all(&fixture_dir).expect("mkdir fixture");
    let (cfg_bytes, tok_bytes, st_bytes) = build_synthetic_qwen3_gptq_files(&fixture_dir);

    let mut files = HashMap::new();
    files.insert("config.json".to_owned(), cfg_bytes);
    files.insert("tokenizer.json".to_owned(), tok_bytes);
    files.insert("model.safetensors".to_owned(), st_bytes);
    let server = MockHfServer::start("TestOrg/Qwen3-Demo", files);

    let models_root = dir.path().join("custom-models");

    // 1. Initial pull downloads matching files (excluding notes.txt) and auto-registers relative paths.
    let pull1 = isolated_cmd(dir.path())
        .env("XEDEEK_MODELS_DIR", &models_root)
        .args([
            "--json",
            "pull",
            "TestOrg/Qwen3-Demo",
            "--hf-endpoint",
            &server.base_url,
        ])
        .output()
        .expect("run xedeek pull");
    assert!(
        pull1.status.success(),
        "xedeek pull failed: {}",
        String::from_utf8_lossy(&pull1.stderr)
    );
    let rep1: Value = serde_json::from_slice(&pull1.stdout).expect("pull1 json");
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

    // 2. Repeat pull skips all existing files cleanly, and `xedeek --json ls` inspects the HF dir.
    let pull2 = isolated_cmd(dir.path())
        .env("XEDEEK_MODELS_DIR", &models_root)
        .args([
            "--json",
            "pull",
            "TestOrg/Qwen3-Demo",
            "--hf-endpoint",
            &server.base_url,
        ])
        .output()
        .expect("run repeat xedeek pull");
    assert!(
        pull2.status.success(),
        "repeat xedeek pull failed: {}",
        String::from_utf8_lossy(&pull2.stderr)
    );
    let rep2: Value = serde_json::from_slice(&pull2.stdout).expect("pull2 json");
    assert_eq!(rep2["files_downloaded"].as_array().map(Vec::len), Some(0));
    assert_eq!(rep2["files_skipped"].as_array().map(Vec::len), Some(3));

    let manifest = inspect_hf_dir(&dest_dir).expect("inspect pulled HF dir");
    assert_eq!(manifest.config.num_hidden_layers, 1);

    let ls_out = isolated_cmd(dir.path())
        .env("XEDEEK_MODELS_DIR", &models_root)
        .args(["--json", "ls"])
        .output()
        .expect("run xedeek --json ls");
    assert!(
        ls_out.status.success(),
        "xedeek ls failed: {}",
        String::from_utf8_lossy(&ls_out.stderr)
    );
    let rows: Value = serde_json::from_slice(&ls_out.stdout).expect("ls json");
    assert_eq!(rows[0]["id"], "qwen3-demo");
    assert_eq!(rows[0]["arch"], "qwen3-dense (1L)");
    assert!(rows[0]["size_gib"].as_f64().is_some_and(|s| s > 0.0));

    // 3. `--force --no-register --name custom-alias` re-downloads without touching `models.json`.
    let pull3 = isolated_cmd(dir.path())
        .env("XEDEEK_MODELS_DIR", &models_root)
        .args([
            "--json",
            "pull",
            "TestOrg/Qwen3-Demo",
            "--name",
            "custom-alias",
            "--hf-endpoint",
            &server.base_url,
            "--force",
            "--no-register",
        ])
        .output()
        .expect("run xedeek pull --force --no-register");
    assert!(
        pull3.status.success(),
        "xedeek pull --force --no-register failed: {}",
        String::from_utf8_lossy(&pull3.stderr)
    );
    let rep3: Value = serde_json::from_slice(&pull3.stdout).expect("pull3 json");
    assert_eq!(rep3["model_name"], "custom-alias");
    assert_eq!(rep3["registered"], false);
    assert_eq!(rep3["files_downloaded"].as_array().map(Vec::len), Some(3));
    assert!(models_root.join("custom-alias/model.safetensors").is_file());

    let reg_after = ModelRegistry::load_or_empty(&reg_path).expect("reload models.json");
    assert!(reg_after.get("custom-alias").is_none());
    assert!(reg_after.get("qwen3-demo").is_some());

    // 4. Verify `--ple-quant` is exposed on `xedeek bench --help` and legacy `convert` is gone.
    let help = isolated_cmd(dir.path())
        .args(["bench", "--help"])
        .output()
        .expect("run bench --help");
    assert!(help.status.success());
    let help_str = String::from_utf8_lossy(&help.stdout);
    assert!(help_str.contains("--ple-quant"));
    let legacy_convert = isolated_cmd(dir.path())
        .args(["convert", "--help"])
        .output()
        .expect("run legacy convert");
    assert!(!legacy_convert.status.success());
}
