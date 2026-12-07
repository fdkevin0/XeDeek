//! Tier 1 integration tests for the internal runner UDS protocol:
//! `UdsRunnerClient` <-> `serve_internal_runner_uds` round-trip including
//! `/internal/ready`, `/internal/generate` streaming, `/internal/enter-idle`,
//! `/internal/shutdown`, and deterministic mid-stream cancellation propagation.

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

struct BlockingCancelEngine {
    first_batch_sent: Arc<Notify>,
    engine_cancelled: Arc<Notify>,
    saw_cancel: Arc<AtomicBool>,
}

#[async_trait]
impl InferenceEngine for BlockingCancelEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "cancel-test".into(),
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
        let _ = tx.send(TokenBatch::from_tokens(vec![42, 43])).await;
        self.first_batch_sent.notify_one();
        cancel.cancelled().await;
        self.saw_cancel.store(true, Ordering::Release);
        self.engine_cancelled.notify_one();
        Ok(GenMetrics {
            generated: vec![42, 43],
            cancelled: true,
            ..Default::default()
        })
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

async fn collect_batches(mut rx: mpsc::Receiver<TokenBatch>) -> Vec<Vec<i32>> {
    let mut out = Vec::new();
    while let Some(batch) = rx.recv().await {
        out.push(batch.tokens);
    }
    out
}

#[tokio::test]
async fn uds_runner_round_trip_ready_generate_idle_and_shutdown() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let sock_path = dir.path().join("runner.sock");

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

    let srv_sock = sock_path.clone();
    let srv_state = Arc::clone(&state);
    let server_task =
        tokio::spawn(async move { serve_internal_runner_uds(&srv_sock, srv_state).await });

    let client = UdsRunnerClient::new(&sock_path);
    let ready = connect_when_ready(&client).await;
    assert_eq!(ready.model_id, "qwen3.8-test");
    assert_eq!(ready.runtime_info, runtime_info);
    assert_eq!(ready.session_cfg, session_cfg);
    assert!(ready.prewarm_complete);
    assert_eq!(client.runtime_info(), runtime_info);
    assert!(client.is_prewarm_complete());

    let (tx, rx) = mpsc::channel(16);
    let req = GenerateRequest {
        prompt_ids: vec![1, 2, 3],
        cache_plan: PromptCachePlan {
            sys_prefix_len: 1,
            turn_prefix_len: 2,
            explicit_breakpoints: vec![64],
            has_cache_key: true,
            allow_l3_spill: false,
        },
        max_tokens: 32,
        eos_id: 302,
        stop_token_ids: Vec::new(),
        sampling: SamplingParams::greedy(),
        multimodal_inputs: Vec::new(),
    };
    let metrics = client
        .generate(req, tx, CancellationToken::new())
        .await
        .expect("generate succeeds over UDS");
    let received = collect_batches(rx).await;

    assert_eq!(received, vec![vec![10, 11], vec![12, 13, 14]]);
    assert_eq!(metrics.generated, vec![10, 11, 12, 13, 14]);
    assert_eq!(metrics.cached_tokens, 12);
    assert_eq!(metrics.verify_rounds, 2);
    assert!(!metrics.cancelled);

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
    let dir = tempfile::tempdir().expect("create tempdir");
    let sock_path = dir.path().join("runner-cancel.sock");

    let first_batch_sent = Arc::new(Notify::new());
    let engine_cancelled = Arc::new(Notify::new());
    let saw_cancel = Arc::new(AtomicBool::new(false));
    let engine = Arc::new(BlockingCancelEngine {
        first_batch_sent: Arc::clone(&first_batch_sent),
        engine_cancelled: Arc::clone(&engine_cancelled),
        saw_cancel: Arc::clone(&saw_cancel),
    });
    let state = Arc::new(InternalRunnerState::new(
        "cancel-test",
        engine,
        SessionConfig::default(),
    ));

    let srv_sock = sock_path.clone();
    let srv_state = Arc::clone(&state);
    let server_task =
        tokio::spawn(async move { serve_internal_runner_uds(&srv_sock, srv_state).await });

    let client = Arc::new(UdsRunnerClient::new(&sock_path));
    let _ready = connect_when_ready(&client).await;

    let cancel = CancellationToken::new();
    let (tx, mut rx) = mpsc::channel(16);
    let (done_tx, done_rx) = oneshot::channel();
    let gen_client = Arc::clone(&client);
    let gen_cancel = cancel.clone();
    tokio::spawn(async move {
        let req = GenerateRequest {
            prompt_ids: vec![5, 6],
            cache_plan: PromptCachePlan::default(),
            max_tokens: 16,
            eos_id: -1,
            stop_token_ids: Vec::new(),
            sampling: SamplingParams::greedy(),
            multimodal_inputs: Vec::new(),
        };
        let res = gen_client.generate(req, tx, gen_cancel).await;
        let _ = done_tx.send(res);
    });

    let first = rx.recv().await.expect("receive first token batch");
    assert_eq!(first.tokens, vec![42, 43]);

    // Cancel from client side -> drops UDS stream -> runner cancels engine token immediately.
    cancel.cancel();
    engine_cancelled.notified().await;
    assert!(saw_cancel.load(Ordering::Acquire));

    let metrics = done_rx
        .await
        .expect("client task reports result")
        .expect("cancelled generate returns Ok(GenMetrics)");
    assert!(metrics.cancelled);
    assert_eq!(metrics.generated, vec![42, 43]);

    state.trigger_shutdown();
    server_task
        .await
        .expect("server task joins")
        .expect("server exits cleanly");
}

struct GatedDrainEngine {
    started: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait]
impl InferenceEngine for GatedDrainEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "drain-test".into(),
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
        let _ = tx.send(TokenBatch::from_tokens(vec![7])).await;
        self.started.notify_one();
        tokio::select! {
            biased;
            () = cancel.cancelled() => Ok(GenMetrics {
                generated: vec![7],
                cancelled: true,
                ..Default::default()
            }),
            () = self.release.notified() => {
                let _ = tx.send(TokenBatch::from_tokens(vec![8])).await;
                Ok(GenMetrics {
                    generated: vec![7, 8],
                    cancelled: false,
                    ..Default::default()
                })
            }
        }
    }
}

#[tokio::test]
async fn uds_runner_graceful_shutdown_drains_inflight_generation_and_rejects_new_ones() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let sock_path = dir.path().join("runner-drain.sock");

    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let engine = Arc::new(GatedDrainEngine {
        started: Arc::clone(&started),
        release: Arc::clone(&release),
    });
    let state = Arc::new(InternalRunnerState::new(
        "drain-test",
        engine,
        SessionConfig::default(),
    ));

    let srv_sock = sock_path.clone();
    let srv_state = Arc::clone(&state);
    let server_task =
        tokio::spawn(async move { serve_internal_runner_uds(&srv_sock, srv_state).await });

    let client = Arc::new(UdsRunnerClient::new(&sock_path));
    let _ready = connect_when_ready(&client).await;

    let (tx1, mut rx1) = mpsc::channel(16);
    let gen_client = Arc::clone(&client);
    let gen_task = tokio::spawn(async move {
        gen_client
            .generate(
                GenerateRequest {
                    prompt_ids: vec![1, 2],
                    cache_plan: PromptCachePlan::default(),
                    max_tokens: 16,
                    eos_id: -1,
                    stop_token_ids: Vec::new(),
                    sampling: SamplingParams::greedy(),
                    multimodal_inputs: Vec::new(),
                },
                tx1,
                CancellationToken::new(),
            )
            .await
    });

    started.notified().await;
    let first_batch = rx1.recv().await.expect("first token batch");
    assert_eq!(first_batch.tokens, vec![7]);

    // Graceful shutdown (force=false) must NOT abort in-flight generation.
    client
        .shutdown(false)
        .await
        .expect("graceful shutdown accepted");

    // New generation requests during drain must be rejected (HTTP 503).
    let (tx2, _rx2) = mpsc::channel(4);
    let err = client
        .generate(
            GenerateRequest {
                prompt_ids: vec![1],
                cache_plan: PromptCachePlan::default(),
                max_tokens: 4,
                eos_id: -1,
                stop_token_ids: Vec::new(),
                sampling: SamplingParams::greedy(),
                multimodal_inputs: Vec::new(),
            },
            tx2,
            CancellationToken::new(),
        )
        .await
        .expect_err("new request must be rejected while draining");
    assert!(
        err.to_string().contains("503"),
        "expected HTTP 503, got: {err}"
    );

    // Release the in-flight generation; it completes cleanly and then the server exits.
    release.notify_one();
    let second_batch = rx1.recv().await.expect("second token batch");
    assert_eq!(second_batch.tokens, vec![8]);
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
    // Once listener is closed, the stale socket file can be cleanly rebound.
    let _rebound = xedeek_server::bind_control_uds(&sock_path).expect("stale socket rebound");
}
