use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use async_trait::async_trait;
use base64::Engine as _;
use serde_json::json;
use xedeek_frontend::tokenizer::{build_byte_level_vocab, ChatStreamParser};
use xedeek_frontend::vision::{VisionConfig, VisionEmbedding};
use xedeek_runtime::sampler::{ResponseFormatMode, StructuredOutputFactory};
use xedeek_runtime::telemetry::TelemetryProbePaths;

use super::*;
use crate::control_routes::bind_control_uds;
use crate::engine_trait::MultimodalSpanKey;
use crate::runner_proto::{serve_internal_runner_listener, InternalRunnerState, UdsRunnerClient};

fn png_chunk(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
    let mut crc_in = [&kind[..], data].concat();
    let mut crc = 0xFFFF_FFFFu32;
    for &b in &crc_in {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    let mut out = (data.len() as u32).to_be_bytes().to_vec();
    out.append(&mut crc_in);
    out.extend_from_slice(&(!crc).to_be_bytes());
    out
}

fn synthetic_png_data_url(width: u32, height: u32, tag: &[u8]) -> String {
    let ihdr = [
        &width.to_be_bytes()[..],
        &height.to_be_bytes(),
        &[8, 2, 0, 0, 0],
    ]
    .concat();
    let text = [b"tag\0".as_slice(), tag].concat();
    let bytes = [
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A][..],
        &png_chunk(*b"IHDR", &ihdr),
        &png_chunk(*b"tEXt", &text),
        &png_chunk(
            *b"IDAT",
            &[
                0x78, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01,
            ],
        ),
        &png_chunk(*b"IEND", &[]),
    ]
    .concat();
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn session_vision_tokenizer() -> Arc<ModelTokenizer> {
    let added: Vec<Value> = [
        ("<|im_start|>", 301u32),
        ("<|im_end|>", 302),
        ("<think>", 303),
        ("</think>", 304),
        ("<tool_call>", 305),
        ("</tool_call>", 306),
        ("<|vision_start|>", 307),
        ("<|image_pad|>", 308),
        ("<|vision_end|>", 309),
    ]
    .into_iter()
    .map(|(c, id)| json!({"id": id, "content": c, "special": true}))
    .collect();
    Arc::new(
        ModelTokenizer::with_metadata(
            json!({"version": "2.0", "model": {"type": "BPE", "byte_level": true, "vocab": build_byte_level_vocab(), "merges": []}, "added_tokens": added}),
            &json!({"tokenizer_class": "Qwen4Tokenizer", "eos_token": "<|im_end|>"}),
            None,
        )
        .expect("vision tokenizer"),
    )
}

fn mistral5_session_tokenizer() -> Arc<ModelTokenizer> {
    let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
    let mut vocab: Vec<Value> = (0u8..=255)
        .map(|b| json!({"rank": b, "token_bytes": b64(&[b])}))
        .collect();
    vocab.push(json!({"rank": 256, "token_bytes": b64(b"\"ok\"")}));
    let specials: Vec<Value> = [
        (0, "<unk>"),
        (1, "<s>"),
        (2, "</s>"),
        (3, "[INST]"),
        (4, "[/INST]"),
        (9, "[TOOL_CALLS]"),
        (10, "[ARGS]"),
        (34, "[THINK]"),
        (35, "[/THINK]"),
        (36, "[MODEL_SETTINGS]"),
        (37, "[/MODEL_SETTINGS]"),
    ]
    .into_iter()
    .map(|(r, s)| json!({"rank": r, "token_str": s, "is_control": true}))
    .collect();
    Arc::new(
        ModelTokenizer::from_json_value(json!({
            "config": {"version": "v15", "pattern": "\\S+|\\s+", "default_vocab_size": 1257, "default_num_special_tokens": 1000},
            "vocab": vocab, "special_tokens": specials,
        }))
        .expect("mistral5 tokenizer"),
    )
}

fn test_services() -> DaemonServices {
    DaemonServices {
        metrics: Arc::new(ServerMetrics::new(
            ModelRuntimeInfo::default(),
            TelemetryProbePaths::default(),
        )),
        session_logger: Arc::new(SessionLogger::disabled()),
        activity: Arc::new(ActivityTracker::new()),
    }
}

fn vision_cache_counters(services: &DaemonServices) -> (u64, u64) {
    let c = &services.metrics.render_json()["counters"];
    (
        c["vision_cache_hits"].as_u64().unwrap(),
        c["vision_cache_misses"].as_u64().unwrap(),
    )
}

fn encoded_payload_arc(payload: &MultimodalPayload) -> Arc<[u16]> {
    match payload {
        MultimodalPayload::Encoded(arc) => Arc::clone(arc),
        MultimodalPayload::CachedPrefixSkip => panic!("expected Encoded payload"),
    }
}

struct TestVisionBackend {
    cfg: VisionConfig,
    invocations: AtomicUsize,
    images_encoded: AtomicUsize,
    gate: Option<(mpsc::Sender<usize>, Arc<Notify>)>,
}

impl TestVisionBackend {
    fn new() -> Self {
        let mut cfg = VisionConfig::default_standard_vit();
        cfg.min_pixels = 32 * 32;
        Self::with_config(cfg)
    }
    fn with_config(cfg: VisionConfig) -> Self {
        Self {
            cfg,
            invocations: AtomicUsize::new(0),
            images_encoded: AtomicUsize::new(0),
            gate: None,
        }
    }
    fn gated(entered: mpsc::Sender<usize>, release: Arc<Notify>) -> Self {
        let mut s = Self::new();
        s.gate = Some((entered, release));
        s
    }
    fn encoded_images(&self) -> usize {
        self.images_encoded.load(Ordering::Acquire)
    }
    fn invocations(&self) -> usize {
        self.invocations.load(Ordering::Acquire)
    }
}

#[async_trait]
impl VisionBackend for TestVisionBackend {
    async fn vision_config(&self) -> Result<VisionConfig, VisionBackendError> {
        Ok(self.cfg.clone())
    }
    async fn encode_images(
        &self,
        images: Vec<Vec<u8>>,
        cancel: CancellationToken,
    ) -> Result<Vec<VisionEmbedding>, VisionBackendError> {
        let call_idx = self.invocations.fetch_add(1, Ordering::AcqRel);
        if let Some((ref tx, ref release)) = self.gate {
            let _ = tx.send(call_idx).await;
            let cancelled = tokio::select! {
                biased;
                () = cancel.cancelled() => true,
                () = release.notified() => false,
            };
            if cancelled {
                return Err(VisionBackendError::Cancelled);
            }
        }
        self.images_encoded
            .fetch_add(images.len(), Ordering::AcqRel);
        images
            .iter()
            .map(|raw| {
                let meta = inspect_image_header(raw, &self.cfg)?;
                Ok(VisionEmbedding {
                    embeddings_f16: Arc::from(vec![0x3C00; meta.num_tokens * 4]),
                    num_tokens: meta.num_tokens,
                    grid_thw: meta.grid_thw,
                    encode_ms: 0.1,
                })
            })
            .collect()
    }
}

struct PrefixTrackingEngine {
    cached: Mutex<Option<(Vec<i32>, Vec<MultimodalSpanKey>)>>,
    evict_once: AtomicBool,
    generate_calls: AtomicUsize,
}

impl PrefixTrackingEngine {
    fn new(evict_once: bool) -> Self {
        Self {
            cached: Mutex::new(None),
            evict_once: AtomicBool::new(evict_once),
            generate_calls: AtomicUsize::new(0),
        }
    }
    fn cache_prefix(&self, tokens: Vec<i32>, spans: Vec<MultimodalSpanKey>) {
        *lock_unpoison(&self.cached) = Some((tokens, spans));
    }
    fn cache_prepared(&self, p: &PreparedGeneration) -> Vec<MultimodalSpanKey> {
        let spans: Vec<_> = p
            .gen_req
            .multimodal_inputs
            .iter()
            .map(MultimodalEmbedding::span_key)
            .collect();
        self.cache_prefix(p.gen_req.prompt_ids.clone(), spans.clone());
        spans
    }
    fn generate_calls(&self) -> usize {
        self.generate_calls.load(Ordering::Acquire)
    }
}

#[async_trait]
impl InferenceEngine for PrefixTrackingEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo::default()
    }
    async fn prefix_cache_match_len(
        &self,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        _need_logits: bool,
    ) -> usize {
        let guard = lock_unpoison(&self.cached);
        let Some((ref toks, ref spans)) = *guard else {
            return 0;
        };
        let prefix_spans: Vec<_> = multimodal_spans
            .iter()
            .copied()
            .filter(|s| s.token_offset < toks.len())
            .collect();
        if prompt_ids.starts_with(toks) && prefix_spans == *spans {
            toks.len()
        } else {
            0
        }
    }
    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        self.generate_calls.fetch_add(1, Ordering::AcqRel);
        let has_skip = req
            .multimodal_inputs
            .iter()
            .any(|m| matches!(m.payload, MultimodalPayload::CachedPrefixSkip));
        if has_skip && self.evict_once.swap(false, Ordering::AcqRel) {
            return Err(InferenceError::MultimodalPrefixEvicted {
                required: req.prompt_ids.len(),
                actual: 0,
            });
        }
        let spans: Vec<_> = req
            .multimodal_inputs
            .iter()
            .map(MultimodalEmbedding::span_key)
            .collect();
        self.cache_prefix(req.prompt_ids, spans);
        let _ = tx.send(TokenBatch::from_tokens(vec![42])).await;
        Ok(GenMetrics {
            generated: vec![42],
            ..Default::default()
        })
    }
}

fn build_session_with_cache(
    model_id: &str,
    engine: Arc<dyn InferenceEngine>,
    vision: Arc<TestVisionBackend>,
    vision_cache: Arc<VisionEmbeddingCache>,
) -> Arc<ModelSession> {
    Arc::new(
        ModelSession::new(
            1,
            model_id,
            SessionConfig {
                max_ctx: 4096,
                ..SessionConfig::default()
            },
            engine,
            session_vision_tokenizer(),
            CancellationToken::new(),
            ModelRuntimeInfo::default(),
        )
        .with_vision_backend(vision)
        .with_vision_cache(vision_cache),
    )
}

fn build_session(
    engine: Arc<dyn InferenceEngine>,
    vision: Arc<TestVisionBackend>,
) -> Arc<ModelSession> {
    build_session_with_cache(
        "qwen4-vl-test",
        engine,
        vision,
        Arc::new(VisionEmbeddingCache::default()),
    )
}

fn build_text_session(tok: Arc<ModelTokenizer>) -> Arc<ModelSession> {
    Arc::new(ModelSession::new(
        1,
        "test-structured",
        SessionConfig {
            max_ctx: 4096,
            ..SessionConfig::default()
        },
        Arc::new(PrefixTrackingEngine::new(false)),
        tok,
        CancellationToken::new(),
        ModelRuntimeInfo::default(),
    ))
}

fn test_vit_coordinator(max_concurrent: usize, max_queued: usize) -> Arc<VisionEncodeCoordinator> {
    let plan = xedeek_sys::VitCorePlan {
        cpus: vec![0],
        num_threads: 1,
        tier: xedeek_sys::VitCoreIsolationTier::SharedFallback,
    };
    Arc::new(VisionEncodeCoordinator::with_plan_and_limits(
        plan,
        vec![0],
        max_concurrent,
        max_queued,
    ))
}

fn build_gated_session(
    vision: Arc<TestVisionBackend>,
    coord: Arc<VisionEncodeCoordinator>,
) -> Arc<ModelSession> {
    Arc::new(
        ModelSession::new(
            1,
            "qwen4-vl-gated",
            SessionConfig {
                max_ctx: 4096,
                ..SessionConfig::default()
            },
            Arc::new(PrefixTrackingEngine::new(false)),
            session_vision_tokenizer(),
            CancellationToken::new(),
            ModelRuntimeInfo::default(),
        )
        .with_vision_coordinator(coord)
        .with_vision_backend(vision),
    )
}

async fn wait_for_admission_permits(coord: &VisionEncodeCoordinator, expected: usize) {
    while coord.available_admission_permits() != expected {
        tokio::task::yield_now().await;
    }
}

async fn prepare_chat_ok(
    session: &Arc<ModelSession>,
    services: &DaemonServices,
    body: Value,
) -> PreparedGeneration {
    let parsed = ValidatedChatRequest::parse(&serde_json::to_vec(&body).unwrap()).unwrap();
    match session
        .prepare_request(
            services,
            PrepareInput::Chat(parsed),
            "cmpl-test".into(),
            "127.0.0.1".into(),
            Instant::now(),
        )
        .await
    {
        Ok(p) => p,
        Err(resp) => {
            let status = resp.status();
            let bytes = axum::body::to_bytes(resp.into_body(), 16_384)
                .await
                .unwrap_or_default();
            panic!(
                "prepare_request must succeed: status={status} body={}",
                String::from_utf8_lossy(&bytes)
            );
        }
    }
}

async fn prepare_chat_err(
    session: &Arc<ModelSession>,
    services: &DaemonServices,
    body: Value,
) -> (StatusCode, Option<String>, Value) {
    let parsed = ValidatedChatRequest::parse(&serde_json::to_vec(&body).unwrap()).unwrap();
    let resp = session
        .prepare_request(
            services,
            PrepareInput::Chat(parsed),
            "cmpl-err".into(),
            "127.0.0.1".into(),
            Instant::now(),
        )
        .await
        .err()
        .expect("expected error response");
    let status = resp.status();
    let retry_after = resp
        .headers()
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let bytes = axum::body::to_bytes(resp.into_body(), 16_384)
        .await
        .unwrap();
    (
        status,
        retry_after,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

fn chat_with_system_and_image(system: &str, img_url: &str, text: &str) -> Value {
    json!({"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": text}]}
    ]})
}

fn user_img_chat(img_url: &str, text: &str) -> Value {
    json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_url}}, {"type": "text", "text": text}]}]})
}

fn spawn_prepare(
    session: &Arc<ModelSession>,
    services: &DaemonServices,
    body: Value,
) -> tokio::task::JoinHandle<PreparedGeneration> {
    let (s, svc) = (Arc::clone(session), services.clone());
    tokio::spawn(async move { prepare_chat_ok(&s, &svc, body).await })
}

async fn run_prepared_expect_42(
    session: &Arc<ModelSession>,
    services: &DaemonServices,
    prep: PreparedGeneration,
) {
    let admitted = session.admit_request(services).expect("admit slot");
    let (mut rx, task, _cancel) = session.spawn_generation(
        services,
        prep.req.cmpl_id,
        prep.req.prompt_len,
        prep.gen_req,
        prep.skipped_images,
        admitted,
    );
    let (_ms, res, guard) = await_engine_task(task, Instant::now()).await;
    drop(guard);
    assert_eq!(res.expect("generation must succeed").generated, vec![42]);
    assert_eq!(rx.recv().await.unwrap().tokens, vec![42]);
}

fn mistral5_schema_req(schema: &Value, enable_thinking: Option<bool>) -> Value {
    let mut body = json!({
        "model": "nemochonk", "messages": [{"role": "user", "content": "Return status ok"}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "status_out", "strict": true, "schema": schema}}
    });
    if let Some(flag) = enable_thinking {
        body["chat_template_kwargs"] = json!({"enable_thinking": flag});
    }
    body
}

fn encode_u32(tok: &ModelTokenizer, text: &str) -> Vec<u32> {
    tok.bpe()
        .encode(text)
        .unwrap()
        .into_iter()
        .map(|i| i as u32)
        .collect()
}

fn assert_after_think_lark(fmt: &ResponseFormatMode, expected_budget: Option<usize>) {
    match fmt {
        ResponseFormatMode::AfterThink { fence, format } => {
            assert_eq!(fence.budget_tokens, expected_budget);
            assert!(matches!(
                format.as_ref(),
                ResponseFormatMode::LarkGrammar(_)
            ));
        }
        other => panic!("expected AfterThink wrapping LarkGrammar, got {other:?}"),
    }
}

#[test]
fn cancelled_waiter_releases_queue_capacity_while_gpu_is_busy() {
    let metrics = Arc::new(ServerMetrics::new(
        ModelRuntimeInfo::default(),
        TelemetryProbePaths::default(),
    ));
    let sem = Arc::new(Semaphore::new(1));
    let _busy = sem.try_acquire().unwrap();
    metrics.inc_queued_requests();
    let ticket = AdmittedSlot::Queued(Arc::clone(&sem), QueueSlot(Arc::clone(&metrics)));
    let cancel = CancellationToken::new();
    let mut wait = pin!(ticket.acquire(&cancel));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(wait.as_mut().poll(&mut cx).is_pending() && metrics.queued_requests() == 1);
    cancel.cancel();
    assert!(
        matches!(wait.as_mut().poll(&mut cx), Poll::Ready(None)) && metrics.queued_requests() == 0
    );
}

#[tokio::test]
async fn multimodal_same_image_skips_vit_while_different_same_res_encodes() {
    let services = test_services();
    let engine = Arc::new(PrefixTrackingEngine::new(false));
    let vision = Arc::new(TestVisionBackend::new());
    let session = build_session(
        Arc::clone(&engine) as Arc<dyn InferenceEngine>,
        Arc::clone(&vision),
    );
    let (img_a, img_b) = (
        synthetic_png_data_url(64, 64, b"image-A"),
        synthetic_png_data_url(64, 64, b"image-B"),
    );

    let p1 = prepare_chat_ok(
        &session,
        &services,
        chat_with_system_and_image(
            "You are a helpful vision assistant.",
            &img_a,
            "Describe this image in detail.",
        ),
    )
    .await;
    assert_eq!((vision.encoded_images(), p1.skipped_images.len()), (1, 0));
    assert!(matches!(
        p1.gen_req.multimodal_inputs[0].payload,
        MultimodalPayload::Encoded(_)
    ));
    let spans1 = engine.cache_prepared(&p1);
    let img_a_end = spans1[0].token_offset + spans1[0].num_tokens;

    let t2 = json!({"messages": [
        {"role": "system", "content": "You are a helpful vision assistant."},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_a}}, {"type": "text", "text": "Describe this image in detail."}]},
        {"role": "assistant", "content": "It is a test square."},
        {"role": "user", "content": "What color is it?"}
    ]});
    let p2 = prepare_chat_ok(&session, &services, t2).await;
    assert_eq!((vision.encoded_images(), p2.skipped_images.len()), (1, 1));
    assert!(matches!(
        p2.gen_req.multimodal_inputs[0].payload,
        MultimodalPayload::CachedPrefixSkip
    ));
    assert!(
        p2.gen_req.cache_plan.sys_prefix_len > 0
            && p2.gen_req.cache_plan.turn_prefix_len > img_a_end
    );

    let p3 = prepare_chat_ok(
        &session,
        &services,
        chat_with_system_and_image(
            "You are a helpful vision assistant.",
            &img_b,
            "Describe this image in detail.",
        ),
    )
    .await;
    assert_eq!((vision.encoded_images(), p3.skipped_images.len()), (2, 0));
    assert!(matches!(
        p3.gen_req.multimodal_inputs[0].payload,
        MultimodalPayload::Encoded(_)
    ));
}

#[tokio::test]
async fn multimodal_selective_multi_image_and_bad_oversized_400_rejection() {
    let services = test_services();
    let engine = Arc::new(PrefixTrackingEngine::new(false));
    let vision = Arc::new(TestVisionBackend::new());
    let session = build_session(
        Arc::clone(&engine) as Arc<dyn InferenceEngine>,
        Arc::clone(&vision),
    );
    let (img_a, img_b) = (
        synthetic_png_data_url(64, 64, b"multi-A"),
        synthetic_png_data_url(64, 64, b"multi-B"),
    );

    assert_eq!(
        prepare_chat_err(
            &session,
            &services,
            user_img_chat("data:image/png;base64,AQIDBA==", "corrupt")
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        prepare_chat_err(
            &session,
            &services,
            user_img_chat(&synthetic_png_data_url(9000, 9000, b"big"), "oversized")
        )
        .await
        .0,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(vision.encoded_images(), 0);

    let t1 = prepare_chat_ok(&session, &services, user_img_chat(&img_a, "First image")).await;
    assert_eq!(vision.encoded_images(), 1);
    engine.cache_prepared(&t1);

    let t2 = prepare_chat_ok(&session, &services, json!({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_a}}, {"type": "text", "text": "First image"}]},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_b}}, {"type": "text", "text": "Compare with second"}]}
    ]})).await;
    assert_eq!(
        (
            vision.encoded_images(),
            t2.skipped_images.len(),
            t2.gen_req.multimodal_inputs.len()
        ),
        (2, 1, 2)
    );
    assert!(matches!(
        t2.gen_req.multimodal_inputs[0].payload,
        MultimodalPayload::CachedPrefixSkip
    ));
    assert!(matches!(
        t2.gen_req.multimodal_inputs[1].payload,
        MultimodalPayload::Encoded(_)
    ));
}

#[tokio::test]
async fn multimodal_prefix_evicted_over_uds_retries_once_transparently() {
    let dir = tempfile::tempdir().expect("tempdir");
    let sock = dir.path().join("mm-evict-retry.sock");
    let backing = Arc::new(PrefixTrackingEngine::new(true));
    let state = Arc::new(InternalRunnerState::new(
        "qwen4-vl-uds",
        Arc::clone(&backing) as Arc<dyn InferenceEngine>,
        SessionConfig::default(),
    ));
    let listener = bind_control_uds(&sock).expect("bind runner UDS");
    let srv_sock = sock.clone();
    let server_task =
        tokio::spawn(
            async move { serve_internal_runner_listener(listener, &srv_sock, state).await },
        );
    let client = Arc::new(UdsRunnerClient::new(&sock));
    assert_eq!(client.ready().await.unwrap().model_id, "qwen4-vl-uds");

    let services = test_services();
    let vision = Arc::new(TestVisionBackend::new());
    let session = build_session(
        Arc::clone(&client) as Arc<dyn InferenceEngine>,
        Arc::clone(&vision),
    );
    let req_body = user_img_chat(
        &synthetic_png_data_url(64, 64, b"evict-A"),
        "Will evict before exec",
    );

    let seed = prepare_chat_ok(&session, &services, req_body.clone()).await;
    assert_eq!(
        (vision.encoded_images(), vision_cache_counters(&services)),
        (1, (0, 1))
    );
    backing.cache_prepared(&seed);

    // Retry with warm VisionEmbeddingCache -> 0 redundant ViT encodes.
    let prepared = prepare_chat_ok(&session, &services, req_body.clone()).await;
    assert_eq!(
        (vision.encoded_images(), prepared.skipped_images.len()),
        (1, 1)
    );
    run_prepared_expect_42(&session, &services, prepared).await;
    assert_eq!(
        (
            vision.encoded_images(),
            vision_cache_counters(&services),
            backing.generate_calls()
        ),
        (1, (1, 1), 2)
    );

    // Clear VisionEmbeddingCache & re-arm eviction -> retry misses LRU and runs CPU ViT.
    session.vision_cache().clear();
    backing.evict_once.store(true, Ordering::Release);
    let prepared2 = prepare_chat_ok(&session, &services, req_body).await;
    assert_eq!(prepared2.skipped_images.len(), 1);
    run_prepared_expect_42(&session, &services, prepared2).await;
    assert_eq!(
        (
            vision.encoded_images(),
            vision_cache_counters(&services),
            backing.generate_calls()
        ),
        (2, (1, 2), 4)
    );

    client.shutdown(true).await.unwrap();
    server_task.await.unwrap().unwrap();
}

#[tokio::test]
async fn vision_cache_reuses_embeddings_across_prompts_sessions_and_duplicate_images() {
    let services = test_services();
    let shared_cache = Arc::new(VisionEmbeddingCache::default());
    let vision = Arc::new(TestVisionBackend::new());
    let session_a = build_session_with_cache(
        "qwen4-vl-shared",
        Arc::new(PrefixTrackingEngine::new(false)),
        Arc::clone(&vision),
        Arc::clone(&shared_cache),
    );
    let img_a = synthetic_png_data_url(64, 64, b"shared-A");

    let p1 = prepare_chat_ok(
        &session_a,
        &services,
        chat_with_system_and_image("System prompt ALPHA.", &img_a, "Q1."),
    )
    .await;
    assert_eq!(
        (vision.encoded_images(), vision_cache_counters(&services)),
        (1, (0, 1))
    );
    let arc1 = encoded_payload_arc(&p1.gen_req.multimodal_inputs[0].payload);

    let p2 = prepare_chat_ok(
        &session_a,
        &services,
        chat_with_system_and_image("System prompt BETA.", &img_a, "Q2."),
    )
    .await;
    assert_eq!(
        (
            vision.encoded_images(),
            vision_cache_counters(&services),
            p2.skipped_images.len()
        ),
        (1, (1, 1), 0)
    );
    assert!(Arc::ptr_eq(
        &arc1,
        &encoded_payload_arc(&p2.gen_req.multimodal_inputs[0].payload)
    ));

    let session_b = build_session_with_cache(
        "qwen4-vl-shared",
        Arc::new(PrefixTrackingEngine::new(false)),
        Arc::clone(&vision),
        Arc::clone(&shared_cache),
    );
    let p3 = prepare_chat_ok(
        &session_b,
        &services,
        chat_with_system_and_image("System prompt GAMMA.", &img_a, "Cross-session."),
    )
    .await;
    assert_eq!(
        (vision.encoded_images(), vision_cache_counters(&services)),
        (1, (2, 1))
    );
    assert!(Arc::ptr_eq(
        &arc1,
        &encoded_payload_arc(&p3.gen_req.multimodal_inputs[0].payload)
    ));

    let img_dup = synthetic_png_data_url(64, 64, b"dup-within-req");
    let p_dup = prepare_chat_ok(
        &session_b,
        &services,
        json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_dup}},
            {"type": "image_url", "image_url": {"url": img_dup}},
            {"type": "text", "text": "Compare identical images"}
        ]}]}),
    )
    .await;
    assert_eq!(
        (vision.encoded_images(), vision_cache_counters(&services)),
        (2, (3, 2))
    );
    assert!(Arc::ptr_eq(
        &encoded_payload_arc(&p_dup.gen_req.multimodal_inputs[0].payload),
        &encoded_payload_arc(&p_dup.gen_req.multimodal_inputs[1].payload)
    ));
}

#[tokio::test]
async fn vision_cache_isolates_config_fingerprint_and_model_id() {
    let services = test_services();
    let shared_cache = Arc::new(VisionEmbeddingCache::default());
    let img = synthetic_png_data_url(64, 64, b"iso-img");
    let mut cfg_a = VisionConfig::default_standard_vit();
    (cfg_a.min_pixels, cfg_a.max_pixels) = (32 * 32, 512 * 512);
    let mut cfg_b = cfg_a.clone();
    cfg_b.max_pixels = 256 * 256;
    assert_ne!(cfg_a.fingerprint(), cfg_b.fingerprint());

    let (va, vb, vc) = (
        Arc::new(TestVisionBackend::with_config(cfg_a.clone())),
        Arc::new(TestVisionBackend::with_config(cfg_b)),
        Arc::new(TestVisionBackend::with_config(cfg_a)),
    );
    let sa = build_session_with_cache(
        "model-a",
        Arc::new(PrefixTrackingEngine::new(false)),
        Arc::clone(&va),
        Arc::clone(&shared_cache),
    );
    let sb = build_session_with_cache(
        "model-a",
        Arc::new(PrefixTrackingEngine::new(false)),
        Arc::clone(&vb),
        Arc::clone(&shared_cache),
    );
    let sc = build_session_with_cache(
        "model-b",
        Arc::new(PrefixTrackingEngine::new(false)),
        Arc::clone(&vc),
        Arc::clone(&shared_cache),
    );

    let body = chat_with_system_and_image("System.", &img, "Inspect.");
    let (pa, pb, pc) = (
        prepare_chat_ok(&sa, &services, body.clone()).await,
        prepare_chat_ok(&sb, &services, body.clone()).await,
        prepare_chat_ok(&sc, &services, body).await,
    );
    assert_eq!(
        (
            va.encoded_images(),
            vb.encoded_images(),
            vc.encoded_images(),
            vision_cache_counters(&services)
        ),
        (1, 1, 1, (0, 3))
    );
    let aa = encoded_payload_arc(&pa.gen_req.multimodal_inputs[0].payload);
    assert!(!Arc::ptr_eq(
        &aa,
        &encoded_payload_arc(&pb.gen_req.multimodal_inputs[0].payload)
    ));
    assert!(!Arc::ptr_eq(
        &aa,
        &encoded_payload_arc(&pc.gen_req.multimodal_inputs[0].payload)
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vision_queued_job_aborts_immediately_on_drop_without_invoking_backend() {
    let services = test_services();
    let (entered_tx, mut entered_rx) = mpsc::channel(4);
    let release = Arc::new(Notify::new());
    let vision = Arc::new(TestVisionBackend::gated(entered_tx, Arc::clone(&release)));
    let coord = test_vit_coordinator(1, 1);
    let session = build_gated_session(Arc::clone(&vision), Arc::clone(&coord));

    let job1 = spawn_prepare(
        &session,
        &services,
        chat_with_system_and_image("sys", &synthetic_png_data_url(64, 64, b"c1"), "job 1"),
    );
    assert_eq!(entered_rx.recv().await, Some(0));
    assert_eq!(
        (
            coord.available_active_permits(),
            coord.available_admission_permits()
        ),
        (0, 1)
    );

    let job2 = spawn_prepare(
        &session,
        &services,
        chat_with_system_and_image("sys", &synthetic_png_data_url(64, 64, b"c2"), "job 2"),
    );
    wait_for_admission_permits(&coord, 0).await;
    job2.abort();
    assert!(job2.await.err().unwrap().is_cancelled());
    assert_eq!(coord.available_admission_permits(), 1);

    release.notify_one();
    job1.await.unwrap();
    assert_eq!(
        (
            vision.invocations(),
            coord.available_active_permits(),
            coord.available_admission_permits()
        ),
        (1, 1, 2)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vision_bounded_queue_rejects_overflow_503_and_completes_valid_jobs_without_starvation() {
    let services = test_services();
    let (entered_tx, mut entered_rx) = mpsc::channel(4);
    let release = Arc::new(Notify::new());
    let vision = Arc::new(TestVisionBackend::gated(entered_tx, Arc::clone(&release)));
    let coord = test_vit_coordinator(1, 1);
    let session = build_gated_session(Arc::clone(&vision), Arc::clone(&coord));
    let body3 = chat_with_system_and_image("sys", &synthetic_png_data_url(64, 64, b"q3"), "job 3");

    let job1 = spawn_prepare(
        &session,
        &services,
        chat_with_system_and_image("sys", &synthetic_png_data_url(64, 64, b"q1"), "job 1"),
    );
    assert_eq!(entered_rx.recv().await, Some(0));
    let job2 = spawn_prepare(
        &session,
        &services,
        chat_with_system_and_image("sys", &synthetic_png_data_url(64, 64, b"q2"), "job 2"),
    );
    wait_for_admission_permits(&coord, 0).await;

    let (status, retry_after, err_json) =
        prepare_chat_err(&session, &services, body3.clone()).await;
    assert_eq!(
        (status, retry_after.as_deref()),
        (StatusCode::SERVICE_UNAVAILABLE, Some("1"))
    );
    assert_eq!(err_json["error"]["code"], "vision_busy");

    release.notify_one();
    job1.await.unwrap();
    assert_eq!(entered_rx.recv().await, Some(1));
    release.notify_one();
    job2.await.unwrap();
    assert_eq!(
        (vision.invocations(), coord.available_admission_permits()),
        (2, 2)
    );

    let job3 = spawn_prepare(&session, &services, body3);
    assert_eq!(entered_rx.recv().await, Some(2));
    release.notify_one();
    job3.await.unwrap();
    assert_eq!(
        (vision.invocations(), coord.available_admission_permits()),
        (3, 2)
    );
}

#[tokio::test]
async fn prepare_request_attaches_think_fence_for_mistral5_and_qwen4_structured_outputs() {
    let services = test_services();
    let schema = json!({"type": "object", "properties": {"status": {"type": "string", "enum": ["ok"]}}, "required": ["status"], "additionalProperties": false});

    let m5_tok = mistral5_session_tokenizer();
    let m5_session = build_text_session(Arc::clone(&m5_tok));
    let default_prep =
        prepare_chat_ok(&m5_session, &services, mistral5_schema_req(&schema, None)).await;
    let disabled_prep = prepare_chat_ok(
        &m5_session,
        &services,
        mistral5_schema_req(&schema, Some(false)),
    )
    .await;
    assert_eq!(
        default_prep.gen_req.sampling.response_format,
        ResponseFormatMode::JsonSchema(schema.clone())
    );
    assert_eq!(
        disabled_prep.gen_req.sampling.response_format,
        ResponseFormatMode::JsonSchema(schema.clone())
    );
    let factory = StructuredOutputFactory::new(&m5_tok.vocab_pieces(), Some(2)).unwrap();
    assert!(!factory
        .create_mask(&disabled_prep.gen_req.sampling.response_format)
        .unwrap()
        .unwrap()
        .advance_token(34));

    let prep = prepare_chat_ok(
        &m5_session,
        &services,
        mistral5_schema_req(&schema, Some(true)),
    )
    .await;
    assert_eq!(
        prep.gen_req.sampling.response_format,
        ResponseFormatMode::JsonSchema(schema).with_think_fence(ThinkFence::optional(34, 35))
    );
    let mut mask = factory
        .create_mask(&prep.gen_req.sampling.response_format)
        .unwrap()
        .unwrap();
    let gen_ids: Vec<u32> = [
        &[34u32][..],
        &encode_u32(&m5_tok, "plan"),
        &[35],
        &encode_u32(&m5_tok, "{\"status\":\"ok\"}"),
    ]
    .concat();
    assert!(
        gen_ids.iter().all(|&id| mask.advance_token(id))
            && mask.is_complete()
            && mask.advance_token(2)
    );

    let decoded = m5_tok
        .decode_output(
            &gen_ids.iter().map(|&id| id as i32).collect::<Vec<_>>(),
            true,
        )
        .unwrap();
    let mut parser = ChatStreamParser::new(ChatProtocol::Mistral5, false, false);
    let (out, tail) = (parser.push(&decoded), parser.flush());
    assert_eq!(format!("{}{}", out.reasoning, tail.reasoning), "plan");
    assert_eq!(
        format!("{}{}", out.content, tail.content),
        "{\"status\":\"ok\"}"
    );
}

#[tokio::test]
async fn prepare_request_attaches_think_fence_for_qwen4_structured_and_budget_only_chat() {
    let services = test_services();
    let q4_session = build_text_session(session_vision_tokenizer());

    let think = prepare_chat_ok(&q4_session, &services, json!({"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": true}, "response_format": {"type": "json_object"}})).await;
    assert_eq!(
        think.gen_req.sampling.response_format,
        ResponseFormatMode::JsonObject.with_think_fence(ThinkFence::inside(Some(303), 304))
    );

    let plain = prepare_chat_ok(&q4_session, &services, json!({"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": false}, "response_format": {"type": "json_object"}})).await;
    assert_eq!(
        plain.gen_req.sampling.response_format,
        ResponseFormatMode::JsonObject
    );

    let budget = prepare_chat_ok(&q4_session, &services, json!({"model": "qwen4", "messages": [{"role": "user", "content": "Explain rust"}], "max_tokens": 50, "thinking_budget": 12})).await;
    assert_eq!(
        budget.gen_req.sampling.response_format,
        ResponseFormatMode::Text
            .with_think_fence(ThinkFence::inside(Some(303), 304).with_budget(12))
    );
}

#[tokio::test]
async fn prepare_request_builds_protocol_tool_choice_grammar_and_clamps_thinking_budget() {
    let services = test_services();
    let m5_tok = mistral5_session_tokenizer();
    let m5_session = build_text_session(Arc::clone(&m5_tok));
    let m5_req = json!({
        "model": "nemochonk", "messages": [{"role": "user", "content": "Check weather"}],
        "max_tokens": 12, "thinking_budget": 100,
        "tools": [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}}}],
        "tool_choice": {"type": "function", "function": {"name": "weather"}}
    });
    let m5_prep = prepare_chat_ok(&m5_session, &services, m5_req).await;
    // Budget 100 is clamped to max_tokens - 2 (= 10) so [/THINK] + output fit inside max_tokens.
    assert_after_think_lark(&m5_prep.gen_req.sampling.response_format, Some(10));

    let factory = StructuredOutputFactory::new(&m5_tok.vocab_pieces(), Some(2)).unwrap();
    let mut mask = factory
        .create_mask(&m5_prep.gen_req.sampling.response_format)
        .unwrap()
        .unwrap();
    let seq: Vec<u32> = [
        &[34u32][..],
        &encode_u32(&m5_tok, "ok"),
        &[35, 9],
        &encode_u32(&m5_tok, "weather"),
        &[10],
        &encode_u32(&m5_tok, "{\"city\":\"NYC\"}"),
    ]
    .concat();
    assert!(
        seq.iter().all(|&id| mask.advance_token(id)) && mask.is_complete() && mask.advance_token(2)
    );

    let decoded = m5_tok
        .decode_output(&seq.iter().map(|&id| id as i32).collect::<Vec<_>>(), true)
        .unwrap();
    let mut parser = ChatStreamParser::new(ChatProtocol::Mistral5, false, true);
    let (a, b) = (parser.push(&decoded), parser.flush());
    assert_eq!(format!("{}{}", a.reasoning, b.reasoning), "ok");
    let calls: Vec<_> = a.tool_calls.into_iter().chain(b.tool_calls).collect();
    assert_eq!(
        (
            calls.len(),
            calls[0].name.as_str(),
            calls[0].arguments.as_str()
        ),
        (1, "weather", "{\"city\":\"NYC\"}")
    );
}

#[tokio::test(start_paused = true)]
async fn queue_wait_timeout_rejects_with_503_retry_after_and_releases_queue_counter() {
    let services = test_services();
    let cfg = SessionConfig {
        max_batch_size: 1,
        max_queued_requests: 4,
        queue_wait_timeout_ms: 50,
        fail_fast_on_full: false,
        ..SessionConfig::default()
    };
    let session = Arc::new(ModelSession::new(
        1,
        "test-qwait",
        cfg,
        Arc::new(PrefixTrackingEngine::new(false)),
        session_vision_tokenizer(),
        CancellationToken::new(),
        ModelRuntimeInfo::default(),
    ));

    let slot1 = session.admit_request(&services).unwrap();
    let acquired1 = session.wait_for_slot(&services, slot1).await.unwrap();
    assert_eq!(services.metrics.queued_requests(), 0);

    let slot2 = session.admit_request(&services).unwrap();
    assert_eq!(services.metrics.queued_requests(), 1);
    let (s, svc) = (Arc::clone(&session), services.clone());
    let wait_task = tokio::spawn(async move { s.wait_for_slot(&svc, slot2).await });
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_millis(60)).await;
    let resp = *wait_task
        .await
        .unwrap()
        .err()
        .expect("queued request must time out");
    assert_eq!(
        (
            resp.status(),
            resp.headers()
                .get(header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
        ),
        (StatusCode::SERVICE_UNAVAILABLE, Some("1"))
    );
    assert_eq!(services.metrics.queued_requests(), 0);

    let slot3 = session.admit_request(&services).unwrap();
    let (s, svc) = (Arc::clone(&session), services.clone());
    let wait_task3 = tokio::spawn(async move { s.wait_for_slot(&svc, slot3).await });
    tokio::task::yield_now().await;
    drop(acquired1);
    assert!(wait_task3.await.unwrap().is_ok() && services.metrics.queued_requests() == 0);
}
