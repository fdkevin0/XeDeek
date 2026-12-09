//! Tier 1 integration tests for the internal runner UDS protocol:
//! `UdsRunnerClient` <-> `serve_internal_runner_uds` round-trip including
//! `/internal/ready`, `/internal/generate` streaming, `/internal/enter-idle`,
//! `/internal/shutdown`, and deterministic mid-stream cancellation propagation.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::{mpsc, oneshot, Notify};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::sampler::SamplingParams;
use xedeek_runtime::telemetry::ModelRuntimeInfo;
use xedeek_server::{
    serve_internal_runner_uds, GenMetrics, GenerateRequest, InferenceEngine, InferenceError,
    InternalRunnerState, PromptCachePlan, SessionConfig, TokenBatch, UdsRunnerClient,
};

struct StreamingMockEngine {
    info: ModelRuntimeInfo,
    batches: Vec<Vec<i32>>,
    prewarm_done: bool,
}

#[async_trait]
impl InferenceEngine for StreamingMockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        self.info.clone()
    }

    fn is_prewarm_complete(&self) -> bool {
        self.prewarm_done
    }

    async fn generate(
        &self,
        _req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let mut all = Vec::new();
        for batch in &self.batches {
            all.extend_from_slice(batch);
            let _ = tx.send(TokenBatch::from_tokens(batch.clone())).await;
        }
        Ok(GenMetrics {
            generated: all,
            cached_tokens: 12,
            prefill_ms: 8.5,
            decode_ms: 19.25,
            tok_s: 155.0,
            verify_rounds: 2,
            ..Default::default()
        })
    }
}

struct GatedEngine {
    model_name: &'static str,
    first_tokens: Vec<i32>,
    second_tokens: Option<Vec<i32>>,
    started: Arc<Notify>,
    release: Option<Arc<Notify>>,
    cancelled_notify: Option<Arc<Notify>>,
    saw_cancel: Option<Arc<AtomicBool>>,
}

#[async_trait]
impl InferenceEngine for GatedEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: self.model_name.into(),
            max_ctx: 2048,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        _req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let _ = tx
            .send(TokenBatch::from_tokens(self.first_tokens.clone()))
            .await;
        self.started.notify_one();
        let on_cancel = || {
            if let Some(flag) = &self.saw_cancel {
                flag.store(true, Ordering::Release);
            }
            if let Some(n) = &self.cancelled_notify {
                n.notify_one();
            }
            Ok(GenMetrics {
                generated: self.first_tokens.clone(),
                cancelled: true,
                ..Default::default()
            })
        };
        let Some(release) = &self.release else {
            cancel.cancelled().await;
            return on_cancel();
        };
        tokio::select! {
            biased;
            () = cancel.cancelled() => on_cancel(),
            () = release.notified() => {
                let mut generated = self.first_tokens.clone();
                if let Some(second) = &self.second_tokens {
                    let _ = tx.send(TokenBatch::from_tokens(second.clone())).await;
                    generated.extend_from_slice(second);
                }
                Ok(GenMetrics { generated, cancelled: false, ..Default::default() })
            }
        }
    }
}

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

async fn connect_when_ready(client: &UdsRunnerClient) -> xedeek_server::RunnerReadyInfo {
    loop {
        if let Ok(info) = client.ready().await {
            return info;
        }
        tokio::task::yield_now().await;
    }
}

async fn spawn_uds_runner(
    name: &str,
    state: Arc<InternalRunnerState>,
) -> (
    tempfile::TempDir,
    PathBuf,
    Arc<UdsRunnerClient>,
    xedeek_server::RunnerReadyInfo,
    tokio::task::JoinHandle<std::io::Result<()>>,
) {
    let dir = tempfile::tempdir().expect("create tempdir");
    let sock_path = dir.path().join(name);
    let srv_sock = sock_path.clone();
    let task = tokio::spawn(async move { serve_internal_runner_uds(&srv_sock, state).await });
    let client = Arc::new(UdsRunnerClient::new(&sock_path));
    let ready = connect_when_ready(&client).await;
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
    let idle_calls_hook = Arc::clone(&idle_calls);
    let runtime_info = ModelRuntimeInfo {
        model_name: "qwen3.8-test".into(),
        max_ctx: 8192,
        hot_cap: 16,
        num_experts: 64,
        moe_quant: "w3a16_g64".into(),
        vram_used_bytes: 2_000_000,
        vram_cap_bytes: 16_000_000,
        dflash2_enabled: true,
    };
    let engine = Arc::new(StreamingMockEngine {
        info: runtime_info.clone(),
        batches: vec![vec![10, 11], vec![12, 13, 14]],
        prewarm_done: true,
    });
    let session_cfg = SessionConfig {
        max_ctx: 8192,
        default_max_tokens: 256,
        eos_id: 302,
        max_batch_size: 2,
        max_queued_requests: 8,
        fail_fast_on_full: false,
    };
    let state = Arc::new(
        InternalRunnerState::new("qwen3.8-test", engine, session_cfg.clone()).with_enter_idle(
            move || {
                idle_calls_hook.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        ),
    );
    let (_dir, sock_path, client, ready, server_task) =
        spawn_uds_runner("runner.sock", state).await;
    assert_eq!(
        (
            ready.model_id.as_str(),
            &ready.runtime_info,
            &ready.session_cfg
        ),
        ("qwen3.8-test", &runtime_info, &session_cfg)
    );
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
        .expect("generate succeeds over UDS");
    assert_eq!(
        collect_batches(rx).await,
        vec![vec![10, 11], vec![12, 13, 14]]
    );
    assert_eq!(
        (
            &metrics.generated,
            metrics.cached_tokens,
            metrics.verify_rounds,
            metrics.cancelled
        ),
        (&vec![10, 11, 12, 13, 14], 12, 2, false)
    );

    client.enter_idle().await.expect("enter_idle succeeds");
    assert_eq!(idle_calls.load(Ordering::Relaxed), 1);

    client.shutdown(false).await.expect("shutdown succeeds");
    server_task
        .await
        .expect("server task joins")
        .expect("server exits cleanly");
    assert!(!sock_path.exists());
}

#[tokio::test]
async fn uds_runner_cancels_engine_on_mid_stream_client_disconnect() {
    let first_batch_sent = Arc::new(Notify::new());
    let engine_cancelled = Arc::new(Notify::new());
    let saw_cancel = Arc::new(AtomicBool::new(false));
    let engine = Arc::new(GatedEngine {
        model_name: "cancel-test",
        first_tokens: vec![42, 43],
        second_tokens: None,
        started: Arc::clone(&first_batch_sent),
        release: None,
        cancelled_notify: Some(Arc::clone(&engine_cancelled)),
        saw_cancel: Some(Arc::clone(&saw_cancel)),
    });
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

    assert_eq!(
        rx.recv().await.expect("receive first token batch").tokens,
        vec![42, 43]
    );
    cancel.cancel();
    engine_cancelled.notified().await;
    assert!(saw_cancel.load(Ordering::Acquire));

    let metrics = done_rx
        .await
        .expect("client reports result")
        .expect("cancelled generate returns Ok");
    assert!(metrics.cancelled);
    assert_eq!(metrics.generated, vec![42, 43]);

    state.trigger_shutdown();
    server_task
        .await
        .expect("server task joins")
        .expect("server exits cleanly");
}

#[tokio::test]
async fn uds_runner_graceful_shutdown_drains_inflight_generation_and_rejects_new_ones() {
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let engine = Arc::new(GatedEngine {
        model_name: "drain-test",
        first_tokens: vec![7],
        second_tokens: Some(vec![8]),
        started: Arc::clone(&started),
        release: Some(Arc::clone(&release)),
        cancelled_notify: None,
        saw_cancel: None,
    });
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
    assert_eq!(rx1.recv().await.expect("first token batch").tokens, vec![7]);

    client
        .shutdown(false)
        .await
        .expect("graceful shutdown accepted");
    let (tx2, _rx2) = mpsc::channel(4);
    let err = client
        .generate(greedy_req(vec![1], 4), tx2, CancellationToken::new())
        .await
        .expect_err("new request must be rejected while draining");
    assert!(
        err.to_string().contains("503"),
        "expected HTTP 503, got: {err}"
    );

    release.notify_one();
    assert_eq!(
        rx1.recv().await.expect("second token batch").tokens,
        vec![8]
    );
    let metrics = gen_task
        .await
        .expect("gen task joins")
        .expect("in-flight generation completes cleanly");
    assert!(!metrics.cancelled);
    assert_eq!(metrics.generated, vec![7, 8]);

    server_task
        .await
        .expect("server task joins")
        .expect("server exits cleanly after drain");
    assert!(!sock_path.exists());
}

#[cfg(unix)]
#[tokio::test]
async fn bind_control_uds_refuses_active_socket_and_sets_owner_only_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("create tempdir");
    let sock_path = dir.path().join("active.sock");
    let listener = xedeek_server::bind_control_uds(&sock_path).expect("initial bind succeeds");
    let mode = std::fs::metadata(&sock_path)
        .expect("socket metadata")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600);

    let err = xedeek_server::bind_control_uds(&sock_path)
        .expect_err("binding over an active listener must fail");
    assert_eq!(err.kind(), std::io::ErrorKind::AddrInUse);

    drop(listener);
    let _rebound = xedeek_server::bind_control_uds(&sock_path).expect("stale socket rebound");
}
