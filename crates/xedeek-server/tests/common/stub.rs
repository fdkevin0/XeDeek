//! Configurable `StubEngine`, `StubControl`, `ScriptedBackend`, and `LoadedTestServer`.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, Notify};
use tokio_util::sync::CancellationToken;
use xedeek_core::{ModelRegistry, ModelSpec};
use xedeek_frontend::tokenizer::ModelTokenizer;
use xedeek_runtime::telemetry::ModelRuntimeInfo;
use xedeek_server::DaemonConfig;
use xedeek_server::{
    build_daemon_router_with_auth, CorsPolicy, DaemonState, GenMetrics, GenerateRequest,
    InferenceEngine, InferenceError, LifecycleProgressEvent, ResponseFormatMode, RunnerBackend,
    RunnerControl, RunnerExit, RunnerSpawnRequest, SessionConfig, SpawnedRunner, TokenBatch,
    VisionBackend,
};

use super::{http_tcp, load_req, start_daemon, HttpReply, ParsedSse};

enum StubMode {
    Text {
        tok: Arc<ModelTokenizer>,
        reply: String,
        fixed_eos: Option<i32>,
        chunk: usize,
    },
    Batches(Vec<Vec<i32>>),
    Fail(String),
    FormatLogprobs(Arc<ModelTokenizer>),
    Empty,
}

struct StubGate {
    first: Vec<i32>,
    entered: Option<(mpsc::Sender<usize>, AtomicUsize)>,
    started: Option<Arc<Notify>>,
    release: Option<Arc<Notify>>,
    cancelled: Option<(Arc<AtomicBool>, Arc<Notify>)>,
}

pub struct StubEngine {
    pub info: ModelRuntimeInfo,
    pub prewarm: bool,
    pub metrics: GenMetrics,
    mode: StubMode,
    gate: Option<StubGate>,
    pub recorded: Mutex<Vec<GenerateRequest>>,
}

impl StubEngine {
    fn base(model: &str, mode: StubMode) -> Self {
        let info = ModelRuntimeInfo {
            model_name: model.into(),
            max_ctx: 4096,
            ..Default::default()
        };
        let metrics = GenMetrics {
            prefill_ms: 1.0,
            decode_ms: 5.0,
            ..Default::default()
        };
        Self {
            info,
            prewarm: true,
            metrics,
            mode,
            gate: None,
            recorded: Mutex::new(Vec::new()),
        }
    }

    pub fn text(tok: Arc<ModelTokenizer>, model: &str, reply: &str) -> Self {
        Self::base(
            model,
            StubMode::Text {
                tok,
                reply: reply.into(),
                fixed_eos: None,
                chunk: 1,
            },
        )
    }

    pub fn batches(model: &str, batches: Vec<Vec<i32>>) -> Self {
        Self::base(model, StubMode::Batches(batches))
    }

    pub fn failing(model: &str, err: &str) -> Self {
        Self::base(model, StubMode::Fail(err.into()))
    }

    pub fn format_logprobs(tok: Arc<ModelTokenizer>, model: &str) -> Self {
        Self::base(model, StubMode::FormatLogprobs(tok)).with(|s| {
            s.info.max_ctx = 2048;
            s.metrics = GenMetrics {
                prefill_ms: 4.0,
                decode_ms: 6.0,
                tok_s: 200.0,
                ..Default::default()
            };
        })
    }

    pub fn empty(model: &str) -> Self {
        Self::base(model, StubMode::Empty).with(|s| s.metrics = GenMetrics::default())
    }

    pub fn with(mut self, f: impl FnOnce(&mut Self)) -> Self {
        f(&mut self);
        self
    }

    pub fn text_opts(mut self, fixed_eos: Option<i32>, chunk: usize) -> Self {
        if let StubMode::Text {
            fixed_eos: fe,
            chunk: c,
            ..
        } = &mut self.mode
        {
            (*fe, *c) = (fixed_eos, chunk);
        }
        self
    }

    pub fn barrier(mut self, entered: mpsc::Sender<usize>, release: Arc<Notify>) -> Self {
        self.gate = Some(StubGate {
            first: Vec::new(),
            entered: Some((entered, AtomicUsize::new(0))),
            started: None,
            release: Some(release),
            cancelled: None,
        });
        self
    }

    pub fn split_gate(
        mut self,
        first: Vec<i32>,
        started: Arc<Notify>,
        release: Option<Arc<Notify>>,
        cancelled: Option<(Arc<AtomicBool>, Arc<Notify>)>,
    ) -> Self {
        self.gate = Some(StubGate {
            first,
            entered: None,
            started: Some(started),
            release,
            cancelled,
        });
        self
    }

    pub fn build(self) -> Arc<Self> {
        Arc::new(self)
    }

    pub fn requests(&self) -> Vec<GenerateRequest> {
        self.recorded.lock().unwrap().clone()
    }
}

async fn run_gate(
    gate: &StubGate,
    tx: &mpsc::Sender<TokenBatch>,
    cancel: &CancellationToken,
    emitted: &mut Vec<i32>,
) -> bool {
    if !gate.first.is_empty() {
        let _ = tx.send(TokenBatch::from_tokens(gate.first.clone())).await;
        emitted.extend_from_slice(&gate.first);
    }
    if let Some((etx, idx)) = &gate.entered {
        let _ = etx.send(idx.fetch_add(1, Ordering::SeqCst)).await;
    }
    if let Some(s) = &gate.started {
        s.notify_one();
    }
    let on_cancel = || {
        if let Some((f, n)) = &gate.cancelled {
            f.store(true, Ordering::Release);
            n.notify_one();
        }
        true
    };
    let Some(rel) = &gate.release else {
        cancel.cancelled().await;
        return on_cancel();
    };
    tokio::select! {
        biased;
        () = cancel.cancelled() => on_cancel(),
        () = rel.notified() => false,
    }
}

#[async_trait]
impl InferenceEngine for StubEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        self.info.clone()
    }

    fn is_prewarm_complete(&self) -> bool {
        self.prewarm
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        self.recorded.lock().unwrap().push(req.clone());
        if let StubMode::Fail(msg) = &self.mode {
            return Err(InferenceError::Execution(msg.clone()));
        }
        let mut emitted = Vec::new();
        if let Some(g) = &self.gate {
            if run_gate(g, &tx, &cancel, &mut emitted).await {
                return Ok(GenMetrics {
                    generated: emitted,
                    cancelled: true,
                    ..Default::default()
                });
            }
        }
        match &self.mode {
            StubMode::Fail(_) => unreachable!(),
            StubMode::Empty => {}
            StubMode::Batches(batches) => {
                for b in batches {
                    emitted.extend_from_slice(b);
                    let _ = tx.send(TokenBatch::from_tokens(b.clone())).await;
                }
            }
            StubMode::Text {
                tok,
                reply,
                fixed_eos,
                chunk,
            } => {
                let mut ids = tok
                    .bpe()
                    .encode(reply)
                    .map_err(|e| InferenceError::Execution(e.to_string()))?;
                if let Some(eos) = fixed_eos.or((req.eos_id >= 0).then_some(req.eos_id)) {
                    ids.push(eos);
                }
                if req.max_tokens > 0 {
                    ids.truncate(ids.len().min(req.max_tokens));
                }
                let step = (*chunk).max(1);
                for part in ids.chunks(step) {
                    if cancel.is_cancelled() {
                        return Ok(GenMetrics {
                            generated: emitted,
                            cancelled: true,
                            ..Default::default()
                        });
                    }
                    emitted.extend_from_slice(part);
                    let _ = tx.send(TokenBatch::from_tokens(part.to_vec())).await;
                    if step > 1 {
                        tokio::task::yield_now().await;
                    }
                }
            }
            StubMode::FormatLogprobs(tok) => {
                let reply = match req.sampling.response_format.inner_format() {
                    ResponseFormatMode::JsonObject => r#"{"ok":true}"#,
                    ResponseFormatMode::JsonSchema(_) => r#"{"answer":42,"ok":true}"#,
                    ResponseFormatMode::LarkGrammar(_)
                    | ResponseFormatMode::Text
                    | ResponseFormatMode::AfterThink { .. } => "Hi",
                };
                let ids = tok
                    .bpe()
                    .encode(reply)
                    .map_err(|e| InferenceError::Execution(e.to_string()))?;
                let top_k = req.sampling.logprobs.map(usize::from);
                for &tid in &ids {
                    let mut logits = vec![-2.0f32; 256];
                    (
                        logits[tid as usize],
                        logits[b'?' as usize],
                        logits[b'!' as usize],
                    ) = (4.0, 1.0, 0.0);
                    let logprobs = top_k.map_or_else(Vec::new, |k| {
                        vec![xedeek_runtime::sampler::compute_token_logprob(
                            &logits, tid as u32, k,
                        )]
                    });
                    emitted.push(tid);
                    let _ = tx
                        .send(TokenBatch {
                            tokens: vec![tid],
                            logprobs,
                        })
                        .await;
                    tokio::task::yield_now().await;
                }
                if req.eos_id >= 0 {
                    emitted.push(req.eos_id);
                    let _ = tx.send(TokenBatch::from_tokens(vec![req.eos_id])).await;
                }
            }
        }
        Ok(GenMetrics {
            generated: emitted,
            ..self.metrics.clone()
        })
    }
}

pub struct StubControl {
    pub idle_calls: AtomicUsize,
    pub shutdown_calls: AtomicUsize,
    pub last_force: AtomicBool,
    pub idle_notified: Arc<Notify>,
    pub shutdown_entered: Arc<Notify>,
    gate: Option<Arc<Notify>>,
    exit_tx: Mutex<Option<oneshot::Sender<RunnerExit>>>,
}

impl StubControl {
    async fn wait_for_gate(&self) {
        if let Some(g) = &self.gate {
            g.notified().await;
        }
    }

    pub fn new() -> Arc<Self> {
        Self::with(None, None)
    }

    pub fn exits_on_shutdown() -> (Arc<Self>, oneshot::Receiver<RunnerExit>) {
        let (tx, rx) = oneshot::channel();
        (Self::with(None, Some(tx)), rx)
    }

    pub fn with(
        gate: Option<Arc<Notify>>,
        exit_tx: Option<oneshot::Sender<RunnerExit>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            idle_calls: AtomicUsize::new(0),
            shutdown_calls: AtomicUsize::new(0),
            last_force: AtomicBool::new(false),
            idle_notified: Arc::new(Notify::new()),
            shutdown_entered: Arc::new(Notify::new()),
            gate,
            exit_tx: Mutex::new(exit_tx),
        })
    }
}

#[async_trait]
impl RunnerControl for StubControl {
    async fn enter_idle(&self) -> Result<(), InferenceError> {
        self.idle_calls.fetch_add(1, Ordering::Relaxed);
        self.idle_notified.notify_one();
        self.wait_for_gate().await;
        Ok(())
    }

    async fn shutdown(&self, force: bool) -> Result<(), InferenceError> {
        self.shutdown_calls.fetch_add(1, Ordering::Relaxed);
        self.last_force.store(force, Ordering::Release);
        self.shutdown_entered.notify_one();
        self.wait_for_gate().await;
        let _ = self.exit_tx.lock().unwrap().take().map(|tx| {
            tx.send(RunnerExit {
                exit_code: Some(0),
                message: "runner exited".into(),
            })
        });
        Ok(())
    }
}

pub enum SpawnPlan {
    Succeed {
        pid: Option<u32>,
        engine: Arc<dyn InferenceEngine>,
        control: Arc<StubControl>,
        exit_rx: oneshot::Receiver<RunnerExit>,
        gate: Option<(Arc<Notify>, Arc<Notify>)>,
    },
    Fail(String),
}

impl SpawnPlan {
    pub fn ok(
        pid: u32,
        engine: Arc<dyn InferenceEngine>,
        control: Arc<StubControl>,
        exit_rx: oneshot::Receiver<RunnerExit>,
    ) -> Self {
        Self::Succeed {
            pid: Some(pid),
            engine,
            control,
            exit_rx,
            gate: None,
        }
    }
}

type PlanFn = Box<dyn Fn(&RunnerSpawnRequest) -> SpawnPlan + Send + Sync>;

pub struct ScriptedBackend {
    tok: Arc<ModelTokenizer>,
    cfg: SessionConfig,
    plans: Option<Mutex<VecDeque<SpawnPlan>>>,
    factory: Option<PlanFn>,
    vision: Option<Arc<dyn VisionBackend>>,
    pub spawns: Mutex<Vec<RunnerSpawnRequest>>,
}

impl ScriptedBackend {
    pub fn queued(tok: Arc<ModelTokenizer>, plans: Vec<SpawnPlan>) -> Arc<Self> {
        let cfg = SessionConfig {
            default_max_tokens: 64,
            eos_id: 302,
            ..SessionConfig::default()
        };
        Arc::new(Self {
            tok,
            cfg,
            plans: Some(Mutex::new(VecDeque::from(plans))),
            factory: None,
            vision: None,
            spawns: Mutex::new(Vec::new()),
        })
    }

    pub fn dynamic(
        tok: Arc<ModelTokenizer>,
        cfg: SessionConfig,
        f: impl Fn(&RunnerSpawnRequest) -> SpawnPlan + Send + Sync + 'static,
    ) -> Arc<Self> {
        Self::dynamic_with_vision(tok, cfg, None, f)
    }

    pub fn dynamic_with_vision(
        tok: Arc<ModelTokenizer>,
        cfg: SessionConfig,
        vision: Option<Arc<dyn VisionBackend>>,
        f: impl Fn(&RunnerSpawnRequest) -> SpawnPlan + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            tok,
            cfg,
            plans: None,
            factory: Some(Box::new(f)),
            vision,
            spawns: Mutex::new(Vec::new()),
        })
    }
}

#[async_trait]
impl RunnerBackend for ScriptedBackend {
    async fn spawn_runner(
        &self,
        req: RunnerSpawnRequest,
        progress_tx: mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<SpawnedRunner, InferenceError> {
        let plan = if let Some(q) = &self.plans {
            q.lock()
                .unwrap()
                .pop_front()
                .expect("unexpected spawn_runner")
        } else {
            (self.factory.as_ref().unwrap())(&req)
        };
        let model_id = req.model_id.clone();
        self.spawns.lock().unwrap().push(req);
        match plan {
            SpawnPlan::Succeed {
                pid,
                engine,
                control,
                exit_rx,
                gate,
            } => {
                let _ = progress_tx
                    .send(LifecycleProgressEvent::loading(
                        model_id,
                        "loading weights",
                        pid,
                    ))
                    .await;
                if let Some((entered, release)) = gate {
                    entered.notify_one();
                    release.notified().await;
                }
                Ok(SpawnedRunner {
                    runner_pid: pid,
                    runtime_info: engine.runtime_info(),
                    engine,
                    tokenizer: Arc::clone(&self.tok),
                    session_cfg: self.cfg.clone(),
                    load_ms: 1.0,
                    exit_rx,
                    control,
                })
            }
            SpawnPlan::Fail(msg) => Err(InferenceError::Execution(msg)),
        }
    }

    fn vision_backend(&self, _model_id: &str) -> Option<Arc<dyn VisionBackend>> {
        self.vision.clone()
    }
}

pub struct LoadedTestServer {
    pub addr: SocketAddr,
    pub state: Arc<DaemonState>,
    server: tokio::task::JoinHandle<std::io::Result<()>>,
    actor: tokio::task::JoinHandle<()>,
}

impl LoadedTestServer {
    pub async fn start(
        model_id: &str,
        engine: Arc<dyn InferenceEngine>,
        tok: Arc<ModelTokenizer>,
        cfg: SessionConfig,
    ) -> Self {
        Self::start_with_vision(model_id, engine, tok, cfg, None).await
    }

    pub async fn start_with_vision(
        model_id: &str,
        engine: Arc<dyn InferenceEngine>,
        tok: Arc<ModelTokenizer>,
        cfg: SessionConfig,
        vision: Option<Arc<dyn VisionBackend>>,
    ) -> Self {
        Self::start_with_options(model_id, engine, tok, cfg, vision, None).await
    }

    pub async fn start_with_api_key(
        model_id: &str,
        engine: Arc<dyn InferenceEngine>,
        tok: Arc<ModelTokenizer>,
        cfg: SessionConfig,
        api_key: Option<&str>,
    ) -> Self {
        Self::start_with_options(model_id, engine, tok, cfg, None, api_key).await
    }

    async fn start_with_options(
        model_id: &str,
        engine: Arc<dyn InferenceEngine>,
        tok: Arc<ModelTokenizer>,
        cfg: SessionConfig,
        vision: Option<Arc<dyn VisionBackend>>,
        api_key: Option<&str>,
    ) -> Self {
        let daemon_cfg = DaemonConfig {
            host: "127.0.0.1".into(),
            port: 0,
            max_batch_size: cfg.max_batch_size,
            queue_wait_timeout_ms: cfg.queue_wait_timeout_ms,
            fail_fast_on_full: cfg.fail_fast_on_full,
            ..DaemonConfig::default()
        };
        let mut reg = ModelRegistry::new();
        reg.insert(model_id, ModelSpec::new("mock-model")).unwrap();
        let backend = ScriptedBackend::dynamic_with_vision(tok, cfg, vision, move |_| {
            let (tx, rx) = oneshot::channel();
            SpawnPlan::Succeed {
                pid: None,
                engine: Arc::clone(&engine),
                control: StubControl::with(None, Some(tx)),
                exit_rx: rx,
                gate: None,
            }
        });
        let (state, actor) = start_daemon(daemon_cfg, reg, backend);
        let (tx, _rx) = mpsc::channel(8);
        state
            .lifecycle()
            .load(load_req(model_id), tx)
            .await
            .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_state = Arc::clone(&state);
        let app = build_daemon_router_with_auth(Arc::clone(&state), CorsPolicy::AllowAll, api_key)
            .into_make_service_with_connect_info::<SocketAddr>();
        let server = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    srv_state.wait_for_shutdown().await;
                })
                .await
        });
        Self {
            addr,
            state,
            server,
            actor,
        }
    }

    pub async fn start_text(
        tok: Arc<ModelTokenizer>,
        model_id: &str,
        max_ctx: usize,
        reply: &str,
    ) -> Self {
        let engine = StubEngine::text(Arc::clone(&tok), model_id, reply)
            .with(|e| e.info.max_ctx = max_ctx as i32)
            .build();
        Self::start(
            model_id,
            engine,
            tok,
            SessionConfig {
                max_ctx,
                ..Default::default()
            },
        )
        .await
    }

    pub async fn get(&self, path: &str) -> HttpReply {
        http_tcp(self.addr, "GET", path, None).await
    }

    pub async fn post_chat(&self, body: &str) -> HttpReply {
        http_tcp(self.addr, "POST", "/v1/chat/completions", Some(body)).await
    }

    pub async fn post_cmpl(&self, body: &str) -> HttpReply {
        http_tcp(self.addr, "POST", "/v1/completions", Some(body)).await
    }

    pub async fn post_chat_sse(&self, body: &str) -> ParsedSse {
        let r = self.post_chat(body).await;
        assert_eq!(r.status, 200, "body: {}", r.body);
        assert!(r
            .header("content-type")
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("text/event-stream"));
        ParsedSse::parse(&r.body)
    }

    pub async fn assert_chat_400s(&self, cases: &[(&str, Option<&str>)]) {
        for &(extra, code) in cases {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],{extra}}}"#);
            let r = self.post_chat(&body).await;
            assert_eq!(r.status, 400, "{body}");
            if let Some(c) = code {
                assert_eq!(r.json()["error"]["code"], c, "{body}");
            }
        }
    }

    pub async fn assert_cmpl_400s(&self, cases: &[(&str, Option<&str>)]) {
        for &(body, code) in cases {
            let r = self.post_cmpl(body).await;
            assert_eq!(r.status, 400, "{body}");
            if let Some(c) = code {
                assert_eq!(r.json()["error"]["code"], c, "{body}");
            }
        }
    }

    pub async fn shutdown(self) {
        self.state.trigger_shutdown();
        self.server.await.unwrap().unwrap();
        self.actor.await.unwrap();
    }
}
