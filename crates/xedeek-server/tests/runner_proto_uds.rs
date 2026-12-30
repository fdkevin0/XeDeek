//! Tier 1 integration tests for the internal runner UDS protocol:
//! `UdsRunnerClient` <-> `serve_internal_runner_uds` round-trip including
//! `/internal/ready`, `/internal/generate` streaming, `/internal/enter-idle`,
//! `/internal/shutdown`, and deterministic mid-stream cancellation propagation.

mod common;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::{mpsc, oneshot, Notify};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::sampler::SamplingParams;
use xedeek_runtime::telemetry::ModelRuntimeInfo;
use xedeek_server::{
    serve_internal_runner_uds, GenMetrics, GenerateRequest, InferenceEngine, InternalRunnerState,
    PromptCachePlan, RunnerReadyInfo, SessionConfig, TokenBatch, UdsRunnerClient,
};

use common::stub::StubEngine;

fn greedy_req(prompt_ids: Vec<i32>, max_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        prompt_ids,
        cache_plan: PromptCachePlan::default(),
        max_tokens,
        eos_id: -1,
        stop_token_ids: Vec::new(),
        sampling: SamplingParams::greedy(),
        multimodal_inputs: Vec::new(),
    }
}

async fn spawn_uds_runner(
    name: &str,
    state: Arc<InternalRunnerState>,
) -> (
    tempfile::TempDir,
    PathBuf,
    Arc<UdsRunnerClient>,
    RunnerReadyInfo,
    tokio::task::JoinHandle<std::io::Result<()>>,
) {
    let dir = tempfile::tempdir().expect("create tempdir");
    let sock_path = dir.path().join(name);
    let srv_sock = sock_path.clone();
    let task = tokio::spawn(async move { serve_internal_runner_uds(&srv_sock, state).await });
    let client = Arc::new(UdsRunnerClient::new(&sock_path));
    let ready = loop {
        if let Ok(info) = client.ready().await {
            break info;
        }
        tokio::task::yield_now().await;
    };
    (dir, sock_path, client, ready, task)
}

async fn collect_batches(mut rx: mpsc::Receiver<TokenBatch>) -> Vec<Vec<i32>> {
    let mut out = Vec::new();
    while let Some(batch) = rx.recv().await {
        out.push(batch.tokens);
    }
    out
}

#[tokio::test]
async fn uds_runner_round_trip_ready_generate_idle_and_shutdown() {
    let idle_calls = Arc::new(AtomicUsize::new(0));
    let idle_hook = Arc::clone(&idle_calls);
    let runtime_info = ModelRuntimeInfo {
        model_name: "qwen3.8-test".into(),
        max_ctx: 8192,
        hot_cap: 16,
        num_experts: 64,
        moe_quant: "w3a16_g64".into(),
        weight_precision: "native (W3A16/W4A16)".into(),
        kv_precision: "Q8_0".into(),
        vram_used_bytes: 2_000_000,
        vram_cap_bytes: 16_000_000,
        dflash2_enabled: true,
    };
    let engine = StubEngine::batches("qwen3.8-test", vec![vec![10, 11], vec![12, 13, 14]])
        .with(|e| {
            e.info = runtime_info.clone();
            e.metrics = GenMetrics {
                cached_tokens: 12,
                prefill_ms: 8.5,
                decode_ms: 19.25,
                tok_s: 155.0,
                verify_rounds: 2,
                ..Default::default()
            };
        })
        .build();
    let cfg = SessionConfig {
        max_ctx: 8192,
        default_max_tokens: 256,
        eos_id: 302,
        max_batch_size: 2,
        max_queued_requests: 8,
        queue_wait_timeout_ms: 0,
        fail_fast_on_full: false,
    };
    let state = Arc::new(
        InternalRunnerState::new("qwen3.8-test", engine, cfg.clone()).with_enter_idle(move || {
            idle_hook.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }),
    );
    let (_dir, sock_path, client, ready, server_task) =
        spawn_uds_runner("runner.sock", state).await;
    assert_eq!(ready.model_id, "qwen3.8-test");
    assert_eq!(ready.runtime_info, runtime_info);
    assert_eq!(ready.session_cfg, cfg);
    assert!(ready.prewarm_complete && client.is_prewarm_complete());
    assert_eq!(client.runtime_info(), runtime_info);

    let (tx, rx) = mpsc::channel(16);
    let mut req = greedy_req(vec![1, 2, 3], 32);
    req.eos_id = 302;
    req.cache_plan = PromptCachePlan {
        sys_prefix_len: 1,
        turn_prefix_len: 2,
        explicit_breakpoints: vec![64],
        has_cache_key: true,
        allow_nvme_spill: false,
    };
    let metrics = client
        .generate(req, tx, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        collect_batches(rx).await,
        vec![vec![10, 11], vec![12, 13, 14]]
    );
    assert_eq!(metrics.generated, vec![10, 11, 12, 13, 14]);
    assert_eq!(
        (
            metrics.cached_tokens,
            metrics.verify_rounds,
            metrics.cancelled
        ),
        (12, 2, false)
    );

    client.enter_idle().await.unwrap();
    assert_eq!(idle_calls.load(Ordering::Relaxed), 1);

    client.shutdown(false).await.unwrap();
    server_task.await.unwrap().unwrap();
    assert!(!sock_path.exists());
}

#[tokio::test]
async fn uds_runner_cancels_engine_on_mid_stream_client_disconnect() {
    let first_sent = Arc::new(Notify::new());
    let cancelled = Arc::new(Notify::new());
    let saw_cancel = Arc::new(AtomicBool::new(false));
    let engine = StubEngine::empty("cancel-test")
        .with(|e| e.info.max_ctx = 2048)
        .split_gate(
            vec![42, 43],
            first_sent,
            None,
            Some((Arc::clone(&saw_cancel), Arc::clone(&cancelled))),
        )
        .build();
    let state = Arc::new(InternalRunnerState::new(
        "cancel-test",
        engine,
        SessionConfig::default(),
    ));
    let (_dir, _sock, client, _ready, server_task) =
        spawn_uds_runner("runner-cancel.sock", Arc::clone(&state)).await;

    let cancel = CancellationToken::new();
    let (tx, mut rx) = mpsc::channel(16);
    let (done_tx, done_rx) = oneshot::channel();
    let (gen_client, gen_cancel) = (Arc::clone(&client), cancel.clone());
    tokio::spawn(async move {
        let _ = done_tx.send(
            gen_client
                .generate(greedy_req(vec![5, 6], 16), tx, gen_cancel)
                .await,
        );
    });

    assert_eq!(rx.recv().await.unwrap().tokens, vec![42, 43]);
    cancel.cancel();
    cancelled.notified().await;
    assert!(saw_cancel.load(Ordering::Acquire));

    let metrics = done_rx.await.unwrap().unwrap();
    assert!(metrics.cancelled && metrics.generated == vec![42, 43]);

    state.trigger_shutdown();
    server_task.await.unwrap().unwrap();
}

#[tokio::test]
async fn uds_runner_graceful_shutdown_drains_inflight_generation_and_rejects_new_ones() {
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let engine = StubEngine::batches("drain-test", vec![vec![8]])
        .with(|e| e.info.max_ctx = 2048)
        .split_gate(
            vec![7],
            Arc::clone(&started),
            Some(Arc::clone(&release)),
            None,
        )
        .build();
    let state = Arc::new(InternalRunnerState::new(
        "drain-test",
        engine,
        SessionConfig::default(),
    ));
    let (_dir, sock_path, client, _ready, server_task) =
        spawn_uds_runner("runner-drain.sock", state).await;

    let (tx1, mut rx1) = mpsc::channel(16);
    let gen_client = Arc::clone(&client);
    let gen_task = tokio::spawn(async move {
        gen_client
            .generate(greedy_req(vec![1, 2], 16), tx1, CancellationToken::new())
            .await
    });

    started.notified().await;
    assert_eq!(rx1.recv().await.unwrap().tokens, vec![7]);

    client.shutdown(false).await.unwrap();
    let (tx2, _rx2) = mpsc::channel(4);
    let err = client
        .generate(greedy_req(vec![1], 4), tx2, CancellationToken::new())
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("503"),
        "expected HTTP 503, got: {err}"
    );

    release.notify_one();
    assert_eq!(rx1.recv().await.unwrap().tokens, vec![8]);
    let metrics = gen_task.await.unwrap().unwrap();
    assert!(!metrics.cancelled && metrics.generated == vec![7, 8]);

    server_task.await.unwrap().unwrap();
    assert!(!sock_path.exists());
}

#[cfg(unix)]
#[tokio::test]
async fn bind_control_uds_refuses_active_socket_and_sets_owner_only_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("create tempdir");
    let sock_path = dir.path().join("active.sock");
    let listener = xedeek_server::bind_control_uds(&sock_path).expect("initial bind");
    assert_eq!(
        std::fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777,
        0o600
    );

    let err = xedeek_server::bind_control_uds(&sock_path).expect_err("active socket must fail");
    assert_eq!(err.kind(), std::io::ErrorKind::AddrInUse);

    drop(listener);
    let _rebound = xedeek_server::bind_control_uds(&sock_path).expect("stale socket rebound");
}
