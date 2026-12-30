//! Offline Tier-1 unit tests for the standard HuggingFace Hub cache layout (`blobs/`, `refs/`,
//! `snapshots/`), relative symlink depth, `SafetensorsLoader` symlink traversal, complete vs
//! incomplete snapshot discovery, and atomic `.incomplete -> rename` + HTTP Range resume.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use tempfile::tempdir;
use xedeek_model_io::{
    discover_cached_hf_model, hf_repo_cache_dir, inspect_hf_dir, is_complete_safetensors_snapshot,
    link_snapshot_file, read_hf_ref, relative_blob_target, sha256_file, write_hf_ref,
    write_safetensors, SafetensorsLoader, SafetensorsOutputTensor, DEFAULT_HF_REVISION,
};

fn build_sharded_safetensors_blobs(
    repo_dir: &Path,
    commit: &str,
) -> (std::path::PathBuf, String, String, String) {
    let blobs = repo_dir.join("blobs");
    fs::create_dir_all(&blobs).unwrap();

    let cfg_bytes = serde_json::to_vec(&serde_json::json!({
        "model_type": "qwen3",
        "num_hidden_layers": 1,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 16,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0
    }))
    .unwrap();
    let vals: [f32; 4] = [1.25, -2.5, 3.75, 4.0];
    let shard_tmp = repo_dir.join("tmp.safetensors");
    let map = BTreeMap::from([(
        "model.embed_tokens.weight".to_owned(),
        SafetensorsOutputTensor {
            dtype: "F32",
            shape: vec![2, 2],
            data: bytemuck::cast_slice(&vals),
        },
    )]);
    write_safetensors(&shard_tmp, &map, None).unwrap();
    let shard_bytes = fs::read(&shard_tmp).unwrap();
    fs::remove_file(&shard_tmp).unwrap();

    let idx_bytes = serde_json::to_vec(&serde_json::json!({
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00001.safetensors"
        }
    }))
    .unwrap();

    let cfg_blob = blobs.join("cfg_sha");
    let idx_blob = blobs.join("idx_sha");
    let shard_blob = blobs.join("shard_sha");
    fs::write(&cfg_blob, &cfg_bytes).unwrap();
    fs::write(&idx_blob, &idx_bytes).unwrap();
    fs::write(&shard_blob, &shard_bytes).unwrap();

    let cfg_id = sha256_file(&cfg_blob).unwrap();
    let idx_id = sha256_file(&idx_blob).unwrap();
    let shard_id = sha256_file(&shard_blob).unwrap();
    fs::rename(&cfg_blob, blobs.join(&cfg_id)).unwrap();
    fs::rename(&idx_blob, blobs.join(&idx_id)).unwrap();
    fs::rename(&shard_blob, blobs.join(&shard_id)).unwrap();

    link_snapshot_file(repo_dir, commit, "config.json", &cfg_id).unwrap();
    link_snapshot_file(repo_dir, commit, "model.safetensors.index.json", &idx_id).unwrap();
    link_snapshot_file(
        repo_dir,
        commit,
        "model-00001-of-00001.safetensors",
        &shard_id,
    )
    .unwrap();
    write_hf_ref(repo_dir, DEFAULT_HF_REVISION, commit).unwrap();

    (
        repo_dir.join("snapshots").join(commit),
        cfg_id,
        idx_id,
        shard_id,
    )
}

#[test]
fn relative_symlink_depth_safetensors_loader_and_snapshot_discovery() {
    let tmp = tempdir().unwrap();
    let cache_root = tmp.path().join("hf_hub");
    let repo_dir = hf_repo_cache_dir(&cache_root, "TestOrg/Sharded-Demo").unwrap();
    let commit = "0123456789abcdef0123456789abcdef01234567";

    let (snap_dir, cfg_id, _idx_id, shard_id) = build_sharded_safetensors_blobs(&repo_dir, commit);
    let nested_link =
        link_snapshot_file(&repo_dir, commit, "nested/sub/weights.bin", &cfg_id).unwrap();

    assert_eq!(
        relative_blob_target("config.json", &cfg_id).unwrap(),
        Path::new(&format!("../../blobs/{cfg_id}"))
    );
    assert_eq!(
        relative_blob_target("nested/sub/weights.bin", &cfg_id).unwrap(),
        Path::new(&format!("../../../../blobs/{cfg_id}"))
    );
    assert_eq!(
        fs::read_link(snap_dir.join("config.json")).unwrap(),
        Path::new(&format!("../../blobs/{cfg_id}"))
    );
    assert_eq!(
        fs::read_link(&nested_link).unwrap(),
        Path::new(&format!("../../../../blobs/{cfg_id}"))
    );
    assert_eq!(
        read_hf_ref(&repo_dir, DEFAULT_HF_REVISION)
            .unwrap()
            .as_deref(),
        Some(commit)
    );

    let loader = SafetensorsLoader::open(&snap_dir).unwrap();
    let (shape, values) = loader.load_f32("model.embed_tokens.weight").unwrap();
    assert_eq!(shape, vec![2, 2]);
    assert_eq!(values, vec![1.25, -2.5, 3.75, 4.0]);

    let manifest = inspect_hf_dir(&snap_dir).unwrap();
    let blob_len = fs::metadata(repo_dir.join("blobs").join(&shard_id))
        .unwrap()
        .len();
    assert_eq!(manifest.total_safetensors_bytes, blob_len);
    assert!(is_complete_safetensors_snapshot(&snap_dir));

    let cached = discover_cached_hf_model(
        &cache_root,
        "TestOrg/Sharded-Demo",
        None,
        DEFAULT_HF_REVISION,
    )
    .unwrap()
    .expect("complete snapshot discovered");
    assert_eq!(cached.snapshot_dir, snap_dir);
    assert_eq!(cached.model_path, snap_dir);
    assert!(!cached.is_gguf);

    fs::remove_file(snap_dir.join("model-00001-of-00001.safetensors")).unwrap();
    assert!(!is_complete_safetensors_snapshot(&snap_dir));
    assert!(discover_cached_hf_model(
        &cache_root,
        "TestOrg/Sharded-Demo",
        None,
        DEFAULT_HF_REVISION
    )
    .unwrap()
    .is_none());
}

#[cfg(feature = "hub")]
mod range_resume_tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    use sha2::{Digest, Sha256};
    use tempfile::tempdir;
    use xedeek_model_io::{
        hf_repo_cache_dir, read_hf_ref, HfClient, RepoDownloadOptions, DEFAULT_HF_REVISION,
    };

    struct MockRangeServer {
        url: String,
        stop: Arc<AtomicBool>,
        seen_ranges: Arc<Mutex<Vec<String>>>,
        file_hits: Arc<AtomicUsize>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl Drop for MockRangeServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            let _ = std::net::TcpStream::connect(self.url.trim_start_matches("http://"));
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn sha256_hex(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        xedeek_core::hex_encode(&h.finalize())
    }

    struct ServerCtx {
        meta_path: String,
        meta_body: Vec<u8>,
        file_prefix: String,
        commit: String,
        files: Vec<(String, Vec<u8>)>,
        seen_ranges: Arc<Mutex<Vec<String>>>,
        file_hits: Arc<AtomicUsize>,
    }

    fn handle_range_connection(mut stream: std::net::TcpStream, ctx: &ServerCtx) {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
            return;
        }
        let target = req_line.split_whitespace().nth(1).unwrap_or("");
        let mut range_hdr: Option<String> = None;
        let mut line = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                if k.eq_ignore_ascii_case("range") {
                    range_hdr = Some(v.trim().to_owned());
                }
            }
        }
        if target == ctx.meta_path {
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                ctx.meta_body.len()
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(&ctx.meta_body);
            return;
        }
        let Some(payload) = target
            .strip_prefix(&ctx.file_prefix)
            .and_then(|rel| ctx.files.iter().find(|(n, _)| n == rel))
            .map(|(_, b)| b)
        else {
            let _ = stream.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return;
        };
        ctx.file_hits.fetch_add(1, Ordering::SeqCst);
        let digest = sha256_hex(payload);
        let start = range_hdr
            .as_deref()
            .and_then(|r| r.strip_prefix("bytes="))
            .and_then(|r| r.strip_suffix('-'))
            .and_then(|n| n.parse::<usize>().ok());
        if let Some(off) = start {
            ctx.seen_ranges
                .lock()
                .unwrap()
                .push(format!("bytes={off}-"));
            let tail = &payload[off..];
            let end = payload.len().saturating_sub(1);
            let hdr = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {off}-{end}/{}\r\nX-Repo-Commit: {}\r\nX-Linked-Etag: \"{digest}\"\r\nConnection: close\r\n\r\n",
                tail.len(),
                payload.len(),
                ctx.commit
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(tail);
        } else {
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nX-Repo-Commit: {}\r\nX-Linked-Etag: \"{digest}\"\r\nConnection: close\r\n\r\n",
                payload.len(),
                ctx.commit
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(payload);
        }
    }

    fn start_range_server(
        repo_id: &str,
        commit: &str,
        files: Vec<(String, Vec<u8>)>,
    ) -> MockRangeServer {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let url = format!("http://{addr}");
        let stop = Arc::new(AtomicBool::new(false));
        let seen_ranges = Arc::new(Mutex::new(Vec::new()));
        let file_hits = Arc::new(AtomicUsize::new(0));

        let siblings: Vec<serde_json::Value> = files
            .iter()
            .map(|(name, bytes)| {
                let digest = sha256_hex(bytes);
                serde_json::json!({
                    "rfilename": name,
                    "size": bytes.len(),
                    "lfs": { "sha256": digest, "size": bytes.len() }
                })
            })
            .collect();
        let ctx = ServerCtx {
            meta_path: format!("/api/models/{repo_id}?blobs=true"),
            meta_body: serde_json::to_vec(&serde_json::json!({
                "sha": commit,
                "siblings": siblings
            }))
            .unwrap(),
            file_prefix: format!("/{repo_id}/resolve/main/"),
            commit: commit.to_owned(),
            files,
            seen_ranges: Arc::clone(&seen_ranges),
            file_hits: Arc::clone(&file_hits),
        };

        let stop_c = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_c.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(stream) = stream {
                    handle_range_connection(stream, &ctx);
                }
            }
        });

        MockRangeServer {
            url,
            stop,
            seen_ranges,
            file_hits,
            handle: Some(handle),
        }
    }

    #[test]
    fn hf_cache_atomic_incomplete_range_resume_and_zero_redownload_reuse() {
        let tmp = tempdir().unwrap();
        let cache_root = tmp.path().join("hub");
        let commit = "abcdef0123456789abcdef0123456789abcdef01";
        let payload: Vec<u8> = (0..8192u32).map(|i| (i % 251) as u8).collect();
        let nested_payload = b"nested-tokenizer-payload".to_vec();
        let payload_sha = sha256_hex(&payload);
        let nested_sha = sha256_hex(&nested_payload);

        let server = start_range_server(
            "TestOrg/ResumeDemo",
            commit,
            vec![
                ("model.safetensors".to_owned(), payload.clone()),
                (
                    "tokenizer-compat/tokenizer.json".to_owned(),
                    nested_payload.clone(),
                ),
            ],
        );

        let repo_dir = hf_repo_cache_dir(&cache_root, "TestOrg/ResumeDemo").unwrap();
        let blobs_dir = repo_dir.join("blobs");
        std::fs::create_dir_all(&blobs_dir).unwrap();
        let incomplete_path = blobs_dir.join(format!("{payload_sha}.incomplete"));
        std::fs::write(&incomplete_path, &payload[..3000]).unwrap();

        let client = HfClient::with_config("xedeek-test/0", Duration::from_secs(10), None, 2);
        let opts = RepoDownloadOptions {
            hf_endpoint: Some(server.url.clone()),
            ..RepoDownloadOptions::default()
        };

        let rep1 = client
            .download_repo_to_hf_cache(
                "TestOrg/ResumeDemo",
                DEFAULT_HF_REVISION,
                &cache_root,
                &opts,
            )
            .unwrap();
        assert_eq!(rep1.files_downloaded.len(), 2);
        assert_eq!(rep1.files_skipped.len(), 0);
        assert!(!incomplete_path.exists());
        assert_eq!(
            server.seen_ranges.lock().unwrap().as_slice(),
            &["bytes=3000-".to_owned()]
        );
        assert_eq!(
            read_hf_ref(&repo_dir, DEFAULT_HF_REVISION)
                .unwrap()
                .as_deref(),
            Some(commit)
        );
        assert_eq!(
            std::fs::read(rep1.dest_dir.join("model.safetensors")).unwrap(),
            payload
        );
        assert_eq!(
            std::fs::read_link(rep1.dest_dir.join("model.safetensors")).unwrap(),
            std::path::Path::new(&format!("../../blobs/{payload_sha}"))
        );
        assert_eq!(
            std::fs::read_link(rep1.dest_dir.join("tokenizer-compat/tokenizer.json")).unwrap(),
            std::path::Path::new(&format!("../../../blobs/{nested_sha}"))
        );

        let hits_before = server.file_hits.load(Ordering::SeqCst);
        let rep2 = client
            .download_repo_to_hf_cache(
                "TestOrg/ResumeDemo",
                DEFAULT_HF_REVISION,
                &cache_root,
                &opts,
            )
            .unwrap();
        assert_eq!(rep2.files_downloaded.len(), 0);
        assert_eq!(rep2.files_skipped.len(), 2);
        assert_eq!(server.file_hits.load(Ordering::SeqCst), hits_before);
    }
}
