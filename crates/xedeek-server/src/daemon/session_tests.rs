use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use async_trait::async_trait;
use base64::Engine as _;
use serde_json::json;
use xedeek_frontend::tokenizer::build_byte_level_vocab;
use xedeek_frontend::vision::{VisionConfig, VisionEmbedding};
use xedeek_runtime::telemetry::TelemetryProbePaths;

use super::*;
use crate::control_routes::bind_control_uds;
use crate::engine_trait::MultimodalSpanKey;
use crate::runner_proto::{serve_internal_runner_listener, InternalRunnerState, UdsRunnerClient};

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn png_chunk(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
    let mut crc_in = Vec::with_capacity(4 + data.len());
    crc_in.extend_from_slice(&kind);
    crc_in.extend_from_slice(data);
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&crc_in);
    out.extend_from_slice(&crc32_ieee(&crc_in).to_be_bytes());
    out
}

fn synthetic_png_data_url(width: u32, height: u32, tag: &[u8]) -> String {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut text = Vec::with_capacity(4 + tag.len());
    text.extend_from_slice(b"tag\0");
    text.extend_from_slice(tag);
    let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    bytes.extend_from_slice(&png_chunk(*b"IHDR", &ihdr));
    bytes.extend_from_slice(&png_chunk(*b"tEXt", &text));
    bytes.extend_from_slice(&png_chunk(
        *b"IDAT",
        &[
            0x78, 0x01, 0x01, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x01,
        ],
    ));
    bytes.extend_from_slice(&png_chunk(*b"IEND", &[]));
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
    format!("data:image/png;base64,{b64}")
}

fn session_vision_tokenizer() -> Arc<ModelTokenizer> {
    let specs = [
        ("<|im_start|>", 301u32),
        ("<|im_end|>", 302),
        ("<think>", 303),
        ("</think>", 304),
        ("<tool_call>", 305),
        ("</tool_call>", 306),
        ("<|vision_start|>", 307),
        ("<|image_pad|>", 308),
        ("<|vision_end|>", 309),
    ];
    let added: Vec<Value> = specs
        .iter()
        .map(|&(c, id)| json!({"id": id, "content": c, "special": true}))
        .collect();
    Arc::new(
        ModelTokenizer::with_metadata(
            json!({
                "version": "2.0",
                "model": { "type": "BPE", "byte_level": true, "vocab": build_byte_level_vocab(), "merges": [] },
                "added_tokens": added
            }),
            &json!({"tokenizer_class": "Qwen4Tokenizer", "eos_token": "<|im_end|>"}),
            None,
        )
        .expect("vision tokenizer"),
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
    let js = services.metrics.render_json();
    let hits = js["counters"]["vision_cache_hits"].as_u64().unwrap();
    let misses = js["counters"]["vision_cache_misses"].as_u64().unwrap();
    (hits, misses)
}

fn encoded_payload_arc(payload: &MultimodalPayload) -> Arc<[u16]> {
    match payload {
        MultimodalPayload::Encoded(arc) => Arc::clone(arc),
        MultimodalPayload::CachedPrefixSkip => panic!("expected Encoded payload"),
    }
}

struct CountingVisionBackend {
    cfg: VisionConfig,
    encode_calls: AtomicUsize,
    images_encoded: AtomicUsize,
}

impl CountingVisionBackend {
    fn new() -> Self {
        let mut cfg = VisionConfig::default_standard_vit();
        cfg.min_pixels = 32 * 32;
        Self::with_config(cfg)
    }

    fn with_config(cfg: VisionConfig) -> Self {
        Self {
            cfg,
            encode_calls: AtomicUsize::new(0),
            images_encoded: AtomicUsize::new(0),
        }
    }

    fn encoded_images(&self) -> usize {
        self.images_encoded.load(Ordering::Acquire)
    }
}

#[async_trait]
impl VisionBackend for CountingVisionBackend {
    async fn vision_config(&self) -> Result<VisionConfig, VisionBackendError> {
        Ok(self.cfg.clone())
    }

    async fn encode_images(
        &self,
        images: Vec<Vec<u8>>,
        _cancel: CancellationToken,
    ) -> Result<Vec<VisionEmbedding>, VisionBackendError> {
        self.encode_calls.fetch_add(1, Ordering::AcqRel);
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

    fn generate_calls(&self) -> usize {
        self.generate_calls.load(Ordering::Acquire)
    }
}

fn spans_prefix_eq(
    query: &[MultimodalSpanKey],
    prefix_len: usize,
    cached: &[MultimodalSpanKey],
) -> bool {
    let q: Vec<_> = query
        .iter()
        .copied()
        .filter(|s| s.token_offset < prefix_len)
        .collect();
    q == cached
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
        if prompt_ids.starts_with(toks) && spans_prefix_eq(multimodal_spans, toks.len(), spans) {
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

fn build_session(
    engine: Arc<dyn InferenceEngine>,
    vision: Arc<CountingVisionBackend>,
) -> Arc<ModelSession> {
    build_session_with_cache(
        "qwen4-vl-test",
        engine,
        vision,
        Arc::new(VisionEmbeddingCache::default()),
    )
}

fn build_session_with_cache(
    model_id: &str,
    engine: Arc<dyn InferenceEngine>,
    vision: Arc<CountingVisionBackend>,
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

async fn prepare_chat_ok(
    session: &Arc<ModelSession>,
    services: &DaemonServices,
    body: Value,
) -> PreparedGeneration {
    let raw = serde_json::to_vec(&body).expect("serialize chat body");
    let parsed = ValidatedChatRequest::parse(&raw).expect("valid chat request");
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

async fn prepare_chat_err_status(
    session: &Arc<ModelSession>,
    services: &DaemonServices,
    body: Value,
) -> StatusCode {
    let raw = serde_json::to_vec(&body).expect("serialize chat body");
    let parsed = ValidatedChatRequest::parse(&raw).expect("valid chat request");
    session
        .prepare_request(
            services,
            PrepareInput::Chat(parsed),
            "cmpl-err".into(),
            "127.0.0.1".into(),
            Instant::now(),
        )
        .await
        .err()
        .expect("expected error response")
        .status()
}

fn chat_with_system_and_image(system: &str, img_url: &str, text: &str) -> Value {
    json!({"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_url}},
            {"type": "text", "text": text}
        ]}
    ]})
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
    assert!(wait.as_mut().poll(&mut cx).is_pending());
    assert_eq!(metrics.queued_requests(), 1);
    cancel.cancel();
    assert!(matches!(wait.as_mut().poll(&mut cx), Poll::Ready(None)));
    assert_eq!(metrics.queued_requests(), 0);
}

#[tokio::test]
async fn multimodal_same_image_skips_vit_while_different_same_res_encodes() {
    let services = test_services();
    let engine = Arc::new(PrefixTrackingEngine::new(false));
    let vision = Arc::new(CountingVisionBackend::new());
    let session = build_session(
        Arc::clone(&engine) as Arc<dyn InferenceEngine>,
        Arc::clone(&vision),
    );

    let img_a = synthetic_png_data_url(64, 64, b"image-A");
    let img_b_same_res = synthetic_png_data_url(64, 64, b"image-B");

    // Turn 1: cold miss -> encodes image A once and caches prefix.
    let t1_body = chat_with_system_and_image(
        "You are a helpful vision assistant.",
        &img_a,
        "Describe this image in detail.",
    );
    let p1 = prepare_chat_ok(&session, &services, t1_body).await;
    assert_eq!(vision.encoded_images(), 1);
    assert_eq!(p1.skipped_images.len(), 0);
    assert!(matches!(
        p1.gen_req.multimodal_inputs[0].payload,
        MultimodalPayload::Encoded(_)
    ));
    let spans1: Vec<_> = p1
        .gen_req
        .multimodal_inputs
        .iter()
        .map(MultimodalEmbedding::span_key)
        .collect();
    let img_a_end = spans1[0].token_offset + spans1[0].num_tokens;
    engine.cache_prefix(p1.gen_req.prompt_ids.clone(), spans1);

    // Turn 2 (same image A, follow-up turn): pre-query hits -> 0 new ViT encodes!
    let t2_body = json!({"messages": [
        {"role": "system", "content": "You are a helpful vision assistant."},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_a}},
            {"type": "text", "text": "Describe this image in detail."}
        ]},
        {"role": "assistant", "content": "It is a test square."},
        {"role": "user", "content": "What color is it?"}
    ]});
    let p2 = prepare_chat_ok(&session, &services, t2_body).await;
    assert_eq!(vision.encoded_images(), 1);
    assert_eq!(p2.skipped_images.len(), 1);
    assert!(matches!(
        p2.gen_req.multimodal_inputs[0].payload,
        MultimodalPayload::CachedPrefixSkip
    ));
    assert!(p2.gen_req.cache_plan.sys_prefix_len > 0);
    assert!(p2.gen_req.cache_plan.turn_prefix_len > img_a_end);

    // Same-resolution DIFFERENT image B: MUST miss prefix cache and encode (count -> 2).
    let diff_body = chat_with_system_and_image(
        "You are a helpful vision assistant.",
        &img_b_same_res,
        "Describe this image in detail.",
    );
    let p3 = prepare_chat_ok(&session, &services, diff_body).await;
    assert_eq!(vision.encoded_images(), 2);
    assert_eq!(p3.skipped_images.len(), 0);
    assert!(matches!(
        p3.gen_req.multimodal_inputs[0].payload,
        MultimodalPayload::Encoded(_)
    ));
}

#[tokio::test]
async fn multimodal_selective_multi_image_and_bad_oversized_400_rejection() {
    let services = test_services();
    let engine = Arc::new(PrefixTrackingEngine::new(false));
    let vision = Arc::new(CountingVisionBackend::new());
    let session = build_session(
        Arc::clone(&engine) as Arc<dyn InferenceEngine>,
        Arc::clone(&vision),
    );

    let img_a = synthetic_png_data_url(64, 64, b"multi-A");
    let img_b = synthetic_png_data_url(64, 64, b"multi-B");

    // Bad / corrupt and oversized 9000x9000 images fail with HTTP 400 and 0 ViT calls.
    let corrupt = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQIDBA=="}},
        {"type": "text", "text": "corrupt"}
    ]}]});
    let oversized = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": synthetic_png_data_url(9000, 9000, b"big")}},
        {"type": "text", "text": "oversized"}
    ]}]});
    assert_eq!(
        prepare_chat_err_status(&session, &services, corrupt).await,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(
        prepare_chat_err_status(&session, &services, oversized).await,
        StatusCode::BAD_REQUEST
    );
    assert_eq!(vision.encoded_images(), 0);

    // Cache Turn 1 with [A], then send Turn 2 with [A, B]: skips A, encodes ONLY B.
    let t1 = prepare_chat_ok(
        &session,
        &services,
        json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": img_a}},
            {"type": "text", "text": "First image"}
        ]}]}),
    )
    .await;
    assert_eq!(vision.encoded_images(), 1);
    let spans1: Vec<_> = t1
        .gen_req
        .multimodal_inputs
        .iter()
        .map(MultimodalEmbedding::span_key)
        .collect();
    engine.cache_prefix(t1.gen_req.prompt_ids, spans1);

    let t2 = prepare_chat_ok(
        &session,
        &services,
        json!({"messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_a}},
                {"type": "text", "text": "First image"}
            ]},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img_b}},
                {"type": "text", "text": "Compare with second"}
            ]}
        ]}),
    )
    .await;
    assert_eq!(vision.encoded_images(), 2);
    assert_eq!(t2.skipped_images.len(), 1);
    assert_eq!(t2.gen_req.multimodal_inputs.len(), 2);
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
    let sock_path = dir.path().join("mm-evict-retry.sock");
    let backing = Arc::new(PrefixTrackingEngine::new(true));
    let runner_state = Arc::new(InternalRunnerState::new(
        "qwen4-vl-uds",
        Arc::clone(&backing) as Arc<dyn InferenceEngine>,
        SessionConfig::default(),
    ));
    let srv_sock = sock_path.clone();
    let srv_state = Arc::clone(&runner_state);
    let listener = bind_control_uds(&sock_path).expect("bind runner UDS");
    let server_task = tokio::spawn(async move {
        serve_internal_runner_listener(listener, &srv_sock, srv_state).await
    });
    let client = Arc::new(UdsRunnerClient::new(&sock_path));
    assert_eq!(
        client.ready().await.expect("runner ready").model_id,
        "qwen4-vl-uds"
    );

    let services = test_services();
    let vision = Arc::new(CountingVisionBackend::new());
    let session = build_session(
        Arc::clone(&client) as Arc<dyn InferenceEngine>,
        Arc::clone(&vision),
    );
    let img_a = synthetic_png_data_url(64, 64, b"evict-A");
    let req_body = json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": img_a}},
        {"type": "text", "text": "Will evict before exec"}
    ]}]});

    // Pre-seed prefix cache; seed also warms VisionEmbeddingCache (misses=1, hits=0).
    let seed = prepare_chat_ok(&session, &services, req_body.clone()).await;
    assert_eq!(vision.encoded_images(), 1);
    assert_eq!(vision_cache_counters(&services), (0, 1));
    let seed_spans: Vec<_> = seed
        .gen_req
        .multimodal_inputs
        .iter()
        .map(MultimodalEmbedding::span_key)
        .collect();
    backing.cache_prefix(seed.gen_req.prompt_ids, seed_spans);

    // Retry with warm VisionEmbeddingCache: hits LRU cache -> 0 redundant ViT encodes!
    let prepared = prepare_chat_ok(&session, &services, req_body.clone()).await;
    assert_eq!(vision.encoded_images(), 1);
    assert_eq!(prepared.skipped_images.len(), 1);
    let admitted = session.admit_request(&services).expect("admit slot");
    let (mut token_rx, engine_task, _cancel) = session.spawn_generation(
        &services,
        prepared.req.cmpl_id,
        prepared.req.prompt_len,
        prepared.gen_req,
        prepared.skipped_images,
        admitted,
    );
    let (_wait_ms, gen_res, guard) = await_engine_task(engine_task, Instant::now()).await;
    drop(guard);
    let metrics = gen_res.expect("eviction retry via vision cache must succeed");
    assert_eq!(metrics.generated, vec![42]);
    assert_eq!(token_rx.recv().await.unwrap().tokens, vec![42]);
    assert_eq!(vision.encoded_images(), 1);
    assert_eq!(vision_cache_counters(&services), (1, 1));
    assert_eq!(backing.generate_calls(), 2);

    // Clear VisionEmbeddingCache & arm eviction again: retry misses LRU and runs CPU ViT (count -> 2).
    session.vision_cache().clear();
    backing.evict_once.store(true, Ordering::Release);
    let prepared2 = prepare_chat_ok(&session, &services, req_body).await;
    assert_eq!(prepared2.skipped_images.len(), 1);
    let admitted2 = session.admit_request(&services).expect("admit slot 2");
    let (mut token_rx2, engine_task2, _cancel2) = session.spawn_generation(
        &services,
        prepared2.req.cmpl_id,
        prepared2.req.prompt_len,
        prepared2.gen_req,
        prepared2.skipped_images,
        admitted2,
    );
    let (_wait_ms2, gen_res2, _guard2) = await_engine_task(engine_task2, Instant::now()).await;
    assert_eq!(
        gen_res2
            .expect("cold eviction retry must succeed")
            .generated,
        vec![42]
    );
    assert_eq!(token_rx2.recv().await.unwrap().tokens, vec![42]);
    assert_eq!(vision.encoded_images(), 2);
    assert_eq!(vision_cache_counters(&services), (1, 2));
    assert_eq!(backing.generate_calls(), 4);

    client.shutdown(true).await.expect("shutdown");
    server_task.await.expect("join").expect("serve");
}

#[tokio::test]
async fn vision_cache_reuses_embeddings_across_prompts_sessions_and_duplicate_images() {
    let services = test_services();
    let shared_cache = Arc::new(VisionEmbeddingCache::default());
    let engine = Arc::new(PrefixTrackingEngine::new(false));
    let vision = Arc::new(CountingVisionBackend::new());
    let session_a = build_session_with_cache(
        "qwen4-vl-shared",
        Arc::clone(&engine) as Arc<dyn InferenceEngine>,
        Arc::clone(&vision),
        Arc::clone(&shared_cache),
    );
    let img_a = synthetic_png_data_url(64, 64, b"shared-A");

    // Request 1: cold KV prefix miss + cold VisionEmbeddingCache miss -> 1 ViT encode.
    let p1 = prepare_chat_ok(
        &session_a,
        &services,
        chat_with_system_and_image("System prompt ALPHA.", &img_a, "Question one."),
    )
    .await;
    assert_eq!(vision.encoded_images(), 1);
    assert_eq!(vision_cache_counters(&services), (0, 1));
    let arc1 = encoded_payload_arc(&p1.gen_req.multimodal_inputs[0].payload);

    // Request 2: DIFFERENT system prompt (KV prefix miss!) with SAME image -> VisionEmbeddingCache HIT!
    let p2 = prepare_chat_ok(
        &session_a,
        &services,
        chat_with_system_and_image("System prompt BETA (different).", &img_a, "Question two."),
    )
    .await;
    assert_eq!(vision.encoded_images(), 1);
    assert_eq!(vision_cache_counters(&services), (1, 1));
    assert_eq!(p2.skipped_images.len(), 0);
    let arc2 = encoded_payload_arc(&p2.gen_req.multimodal_inputs[0].payload);
    assert!(Arc::ptr_eq(&arc1, &arc2));

    // Request 3: new ModelSession sharing the daemon VisionEmbeddingCache -> HIT with 0 ViT calls.
    let session_b = build_session_with_cache(
        "qwen4-vl-shared",
        Arc::new(PrefixTrackingEngine::new(false)),
        Arc::clone(&vision),
        Arc::clone(&shared_cache),
    );
    let p3 = prepare_chat_ok(
        &session_b,
        &services,
        chat_with_system_and_image("System prompt GAMMA.", &img_a, "Cross-session reuse."),
    )
    .await;
    assert_eq!(vision.encoded_images(), 1);
    assert_eq!(vision_cache_counters(&services), (2, 1));
    assert!(Arc::ptr_eq(
        &arc1,
        &encoded_payload_arc(&p3.gen_req.multimodal_inputs[0].payload)
    ));

    // Duplicate same image within a single cold request deduplicates to 1 ViT call (1 miss + 1 hit).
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
    assert_eq!(vision.encoded_images(), 2);
    assert_eq!(vision_cache_counters(&services), (3, 2));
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
    cfg_a.min_pixels = 32 * 32;
    cfg_a.max_pixels = 512 * 512;
    let mut cfg_b = cfg_a.clone();
    cfg_b.max_pixels = 256 * 256;
    assert_ne!(cfg_a.fingerprint(), cfg_b.fingerprint());

    let vision_a = Arc::new(CountingVisionBackend::with_config(cfg_a.clone()));
    let vision_b = Arc::new(CountingVisionBackend::with_config(cfg_b));
    let vision_c = Arc::new(CountingVisionBackend::with_config(cfg_a));

    let session_a = build_session_with_cache(
        "model-a",
        Arc::new(PrefixTrackingEngine::new(false)),
        Arc::clone(&vision_a),
        Arc::clone(&shared_cache),
    );
    let session_diff_cfg = build_session_with_cache(
        "model-a",
        Arc::new(PrefixTrackingEngine::new(false)),
        Arc::clone(&vision_b),
        Arc::clone(&shared_cache),
    );
    let session_diff_model = build_session_with_cache(
        "model-b",
        Arc::new(PrefixTrackingEngine::new(false)),
        Arc::clone(&vision_c),
        Arc::clone(&shared_cache),
    );

    let body = chat_with_system_and_image("System.", &img, "Inspect.");
    let p_a = prepare_chat_ok(&session_a, &services, body.clone()).await;
    let p_cfg = prepare_chat_ok(&session_diff_cfg, &services, body.clone()).await;
    let p_model = prepare_chat_ok(&session_diff_model, &services, body).await;

    assert_eq!(vision_a.encoded_images(), 1);
    assert_eq!(vision_b.encoded_images(), 1);
    assert_eq!(vision_c.encoded_images(), 1);
    assert_eq!(vision_cache_counters(&services), (0, 3));
    assert!(!Arc::ptr_eq(
        &encoded_payload_arc(&p_a.gen_req.multimodal_inputs[0].payload),
        &encoded_payload_arc(&p_cfg.gen_req.multimodal_inputs[0].payload)
    ));
    assert!(!Arc::ptr_eq(
        &encoded_payload_arc(&p_a.gen_req.multimodal_inputs[0].payload),
        &encoded_payload_arc(&p_model.gen_req.multimodal_inputs[0].payload)
    ));
}

struct GatedVisionBackend {
    cfg: VisionConfig,
    entered: mpsc::Sender<usize>,
    release: Arc<Notify>,
    invocations: AtomicUsize,
}

impl GatedVisionBackend {
    fn new(entered: mpsc::Sender<usize>, release: Arc<Notify>) -> Self {
        let mut cfg = VisionConfig::default_standard_vit();
        cfg.min_pixels = 32 * 32;
        Self {
            cfg,
            entered,
            release,
            invocations: AtomicUsize::new(0),
        }
    }

    fn invocations(&self) -> usize {
        self.invocations.load(Ordering::Acquire)
    }
}

#[async_trait]
impl VisionBackend for GatedVisionBackend {
    async fn vision_config(&self) -> Result<VisionConfig, VisionBackendError> {
        Ok(self.cfg.clone())
    }

    async fn encode_images(
        &self,
        images: Vec<Vec<u8>>,
        cancel: CancellationToken,
    ) -> Result<Vec<VisionEmbedding>, VisionBackendError> {
        let call_idx = self.invocations.fetch_add(1, Ordering::AcqRel);
        let _ = self.entered.send(call_idx).await;
        let cancelled = tokio::select! {
            biased;
            () = cancel.cancelled() => true,
            () = self.release.notified() => false,
        };
        if cancelled {
            return Err(VisionBackendError::Cancelled);
        }
        images
            .iter()
            .map(|raw| {
                let meta = inspect_image_header(raw, &self.cfg)?;
                Ok(VisionEmbedding {
                    embeddings_f16: Arc::from(vec![0x3C00; meta.num_tokens * 4]),
                    num_tokens: meta.num_tokens,
                    grid_thw: meta.grid_thw,
                    encode_ms: 0.2,
                })
            })
            .collect()
    }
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
    vision: Arc<GatedVisionBackend>,
    coordinator: Arc<VisionEncodeCoordinator>,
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
        .with_vision_coordinator(coordinator)
        .with_vision_backend(vision),
    )
}

async fn wait_for_admission_permits(coord: &VisionEncodeCoordinator, expected: usize) {
    while coord.available_admission_permits() != expected {
        tokio::task::yield_now().await;
    }
}

async fn prepare_chat_err_response(
    session: &Arc<ModelSession>,
    services: &DaemonServices,
    body: Value,
) -> (StatusCode, Option<String>, Value) {
    let raw = serde_json::to_vec(&body).expect("serialize chat body");
    let parsed = ValidatedChatRequest::parse(&raw).expect("valid chat request");
    let resp = session
        .prepare_request(
            services,
            PrepareInput::Chat(parsed),
            "cmpl-busy".into(),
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
        .expect("read error body");
    let json: Value = serde_json::from_slice(&bytes).expect("parse error json");
    (status, retry_after, json)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vision_queued_job_aborts_immediately_on_drop_without_invoking_backend() {
    let services = test_services();
    let (entered_tx, mut entered_rx) = mpsc::channel(4);
    let release = Arc::new(Notify::new());
    let vision = Arc::new(GatedVisionBackend::new(entered_tx, Arc::clone(&release)));
    let coord = test_vit_coordinator(1, 1);
    let session = build_gated_session(Arc::clone(&vision), Arc::clone(&coord));

    let img1 = synthetic_png_data_url(64, 64, b"cancel-job-1");
    let img2 = synthetic_png_data_url(64, 64, b"cancel-job-2");
    let body1 = chat_with_system_and_image("sys", &img1, "job 1");
    let body2 = chat_with_system_and_image("sys", &img2, "job 2");

    let s1 = Arc::clone(&session);
    let svc1 = services.clone();
    let job1 = tokio::spawn(async move { prepare_chat_ok(&s1, &svc1, body1).await });
    assert_eq!(entered_rx.recv().await, Some(0));
    assert_eq!(coord.available_active_permits(), 0);
    assert_eq!(coord.available_admission_permits(), 1);

    let s2 = Arc::clone(&session);
    let svc2 = services.clone();
    let job2 = tokio::spawn(async move { prepare_chat_ok(&s2, &svc2, body2).await });
    wait_for_admission_permits(&coord, 0).await;

    // Simulate HTTP client disconnect by aborting/dropping the queued handler future.
    job2.abort();
    assert!(job2.await.err().expect("job2 aborted").is_cancelled());
    assert_eq!(coord.available_admission_permits(), 1);

    release.notify_one();
    let _p1 = job1.await.expect("job1 completes");
    assert_eq!(vision.invocations(), 1);
    assert_eq!(coord.available_active_permits(), 1);
    assert_eq!(coord.available_admission_permits(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vision_bounded_queue_rejects_overflow_503_and_completes_valid_jobs_without_starvation() {
    let services = test_services();
    let (entered_tx, mut entered_rx) = mpsc::channel(4);
    let release = Arc::new(Notify::new());
    let vision = Arc::new(GatedVisionBackend::new(entered_tx, Arc::clone(&release)));
    let coord = test_vit_coordinator(1, 1);
    let session = build_gated_session(Arc::clone(&vision), Arc::clone(&coord));

    let img1 = synthetic_png_data_url(64, 64, b"queue-job-1");
    let img2 = synthetic_png_data_url(64, 64, b"queue-job-2");
    let img3 = synthetic_png_data_url(64, 64, b"queue-job-3");
    let body1 = chat_with_system_and_image("sys", &img1, "job 1");
    let body2 = chat_with_system_and_image("sys", &img2, "job 2");
    let body3 = chat_with_system_and_image("sys", &img3, "job 3");

    let s1 = Arc::clone(&session);
    let svc1 = services.clone();
    let job1 = tokio::spawn(async move { prepare_chat_ok(&s1, &svc1, body1).await });
    assert_eq!(entered_rx.recv().await, Some(0));

    let s2 = Arc::clone(&session);
    let svc2 = services.clone();
    let job2 = tokio::spawn(async move { prepare_chat_ok(&s2, &svc2, body2).await });
    wait_for_admission_permits(&coord, 0).await;

    // 3rd concurrent multimodal request exceeds active(1) + queued(1) -> fast-fail 503 + Retry-After: 1.
    let (status, retry_after, err_json) =
        prepare_chat_err_response(&session, &services, body3.clone()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(retry_after.as_deref(), Some("1"));
    assert_eq!(err_json["error"]["code"], "vision_busy");

    // Release 1st -> 1st finishes and 2nd promotes & completes cleanly without starvation.
    release.notify_one();
    let _p1 = job1.await.expect("job1 completes");
    assert_eq!(entered_rx.recv().await, Some(1));
    release.notify_one();
    let _p2 = job2.await.expect("job2 completes");
    assert_eq!(vision.invocations(), 2);
    assert_eq!(coord.available_admission_permits(), 2);

    // Once drained, a subsequent request for img3 succeeds cleanly.
    let s3 = Arc::clone(&session);
    let svc3 = services.clone();
    let job3 = tokio::spawn(async move { prepare_chat_ok(&s3, &svc3, body3).await });
    assert_eq!(entered_rx.recv().await, Some(2));
    release.notify_one();
    let _p3 = job3.await.expect("job3 completes");
    assert_eq!(vision.invocations(), 3);
    assert_eq!(coord.available_admission_permits(), 2);
}

fn mistral5_session_tokenizer() -> Arc<ModelTokenizer> {
    let mut vocab: Vec<Value> = (0u8..=255)
        .map(|b| json!({"rank": b, "token_bytes": base64::engine::general_purpose::STANDARD.encode([b])}))
        .collect();
    vocab.push(json!({"rank": 256, "token_bytes": base64::engine::general_purpose::STANDARD.encode(b"\"ok\"") }));
    let tekken = json!({
        "config": {
            "version": "v15",
            "pattern": "\\S+|\\s+",
            "default_vocab_size": 1257,
            "default_num_special_tokens": 1000
        },
        "vocab": vocab,
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": true},
            {"rank": 1, "token_str": "<s>", "is_control": true},
            {"rank": 2, "token_str": "</s>", "is_control": true},
            {"rank": 3, "token_str": "[INST]", "is_control": true},
            {"rank": 4, "token_str": "[/INST]", "is_control": true},
            {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
            {"rank": 10, "token_str": "[ARGS]", "is_control": true},
            {"rank": 34, "token_str": "[THINK]", "is_control": true},
            {"rank": 35, "token_str": "[/THINK]", "is_control": true},
            {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
            {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}
        ]
    });
    Arc::new(ModelTokenizer::from_json_value(tekken).expect("mistral5 tokenizer"))
}

fn build_text_session(tok: Arc<ModelTokenizer>) -> Arc<ModelSession> {
    let engine = Arc::new(PrefixTrackingEngine::new(false));
    Arc::new(ModelSession::new(
        1,
        "test-structured",
        SessionConfig {
            max_ctx: 4096,
            ..SessionConfig::default()
        },
        engine,
        tok,
        CancellationToken::new(),
        ModelRuntimeInfo::default(),
    ))
}

fn mistral5_schema_req(schema: &Value, enable_thinking: Option<bool>) -> Value {
    let mut body = json!({
        "model": "nemochonk",
        "messages": [{"role": "user", "content": "Return status ok"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "status_out", "strict": true, "schema": schema}
        }
    });
    if let Some(flag) = enable_thinking {
        body["chat_template_kwargs"] = json!({"enable_thinking": flag});
    }
    body
}

#[tokio::test]
async fn prepare_request_attaches_think_fence_for_mistral5_and_qwen4_structured_outputs() {
    use xedeek_frontend::tokenizer::ChatStreamParser;
    use xedeek_runtime::sampler::{ResponseFormatMode, StructuredOutputFactory};

    let services = test_services();
    let schema = json!({
        "type": "object",
        "properties": {"status": {"type": "string", "enum": ["ok"]}},
        "required": ["status"],
        "additionalProperties": false
    });

    // 1a. Mistral 5 keeps immediate JsonSchema (masking [THINK]) unless enable_thinking=true.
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
    let factory = StructuredOutputFactory::new(&m5_tok.vocab_pieces(), Some(2)).expect("factory");
    let mut immediate_mask = factory
        .create_mask(&disabled_prep.gen_req.sampling.response_format)
        .expect("immediate mask")
        .expect("non-text");
    assert!(!immediate_mask.advance_token(34));

    // 1b. Mistral 5 with enable_thinking=true attaches optional [THINK](34)/[/THINK](35) fence.
    let prep = prepare_chat_ok(
        &m5_session,
        &services,
        mistral5_schema_req(&schema, Some(true)),
    )
    .await;
    assert_eq!(
        prep.gen_req.sampling.response_format,
        ResponseFormatMode::JsonSchema(schema.clone())
            .with_think_fence(ThinkFence::optional(34, 35))
    );
    let mut mask = factory
        .create_mask(&prep.gen_req.sampling.response_format)
        .expect("mask")
        .expect("non-text");
    let mut gen_ids = vec![34u32];
    gen_ids.extend(
        m5_tok
            .bpe()
            .encode("plan")
            .unwrap()
            .into_iter()
            .map(|i| i as u32),
    );
    gen_ids.push(35);
    gen_ids.extend(
        m5_tok
            .bpe()
            .encode("{\"status\":\"ok\"}")
            .unwrap()
            .into_iter()
            .map(|i| i as u32),
    );
    assert!(gen_ids.iter().all(|&id| mask.advance_token(id)));
    assert!(mask.is_complete());
    assert!(mask.advance_token(2));

    let decoded = m5_tok
        .decode_output(
            &gen_ids.iter().map(|&id| id as i32).collect::<Vec<_>>(),
            true,
        )
        .unwrap();
    let mut parser = ChatStreamParser::new(ChatProtocol::Mistral5, false, false);
    let out = parser.push(&decoded);
    let tail = parser.flush();
    assert_eq!(format!("{}{}", out.reasoning, tail.reasoning), "plan");
    assert_eq!(
        format!("{}{}", out.content, tail.content),
        "{\"status\":\"ok\"}"
    );
}

#[tokio::test]
async fn prepare_request_attaches_think_fence_for_qwen4_structured_outputs() {
    use xedeek_runtime::sampler::ResponseFormatMode;

    let services = test_services();
    let q4_session = build_text_session(session_vision_tokenizer());
    let q4_think = json!({
        "model": "qwen4",
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"enable_thinking": true},
        "response_format": {"type": "json_object"}
    });
    let q4_think_prep = prepare_chat_ok(&q4_session, &services, q4_think).await;
    assert_eq!(
        q4_think_prep.gen_req.sampling.response_format,
        ResponseFormatMode::JsonObject.with_think_fence(ThinkFence::inside(Some(303), 304))
    );

    let q4_plain = json!({
        "model": "qwen4",
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"enable_thinking": false},
        "response_format": {"type": "json_object"}
    });
    let q4_plain_prep = prepare_chat_ok(&q4_session, &services, q4_plain).await;
    assert_eq!(
        q4_plain_prep.gen_req.sampling.response_format,
        ResponseFormatMode::JsonObject
    );
}

#[tokio::test]
async fn prepare_request_builds_protocol_tool_choice_grammar_and_clamps_thinking_budget() {
    use xedeek_frontend::tokenizer::ChatStreamParser;
    use xedeek_runtime::sampler::{ResponseFormatMode, StructuredOutputFactory};

    let services = test_services();
    let m5_tok = mistral5_session_tokenizer();
    let m5_session = build_text_session(Arc::clone(&m5_tok));
    let m5_req = json!({
        "model": "nemochonk",
        "messages": [{"role": "user", "content": "Check weather"}],
        "max_tokens": 12,
        "thinking_budget": 100,
        "tools": [{
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        }],
        "tool_choice": {"type": "function", "function": {"name": "weather"}}
    });
    let m5_prep = prepare_chat_ok(&m5_session, &services, m5_req).await;
    let ResponseFormatMode::AfterThink { fence, format } =
        &m5_prep.gen_req.sampling.response_format
    else {
        panic!("expected AfterThink wrapping LarkGrammar");
    };
    // Budget 100 is clamped to max_tokens - 2 (= 10) so [/THINK] + output fit inside max_tokens.
    assert_eq!(fence.budget_tokens, Some(10));
    assert!(matches!(
        format.as_ref(),
        ResponseFormatMode::LarkGrammar(_)
    ));

    let factory = StructuredOutputFactory::new(&m5_tok.vocab_pieces(), Some(2)).expect("factory");
    let mut mask = factory
        .create_mask(&m5_prep.gen_req.sampling.response_format)
        .expect("tool mask")
        .expect("constrained");
    // Emit [THINK], 1 token, [/THINK], then [TOOL_CALLS]weather[ARGS]{"city":"NYC"}.
    let mut seq = vec![34u32];
    seq.extend(
        m5_tok
            .bpe()
            .encode("ok")
            .unwrap()
            .into_iter()
            .map(|i| i as u32),
    );
    seq.push(35);
    seq.push(9); // [TOOL_CALLS]
    seq.extend(
        m5_tok
            .bpe()
            .encode("weather")
            .unwrap()
            .into_iter()
            .map(|i| i as u32),
    );
    seq.push(10); // [ARGS]
    seq.extend(
        m5_tok
            .bpe()
            .encode("{\"city\":\"NYC\"}")
            .unwrap()
            .into_iter()
            .map(|i| i as u32),
    );
    assert!(seq.iter().all(|&id| mask.advance_token(id)));
    assert!(mask.is_complete() && mask.advance_token(2));

    let decoded = m5_tok
        .decode_output(&seq.iter().map(|&id| id as i32).collect::<Vec<_>>(), true)
        .unwrap();
    let mut parser = ChatStreamParser::new(ChatProtocol::Mistral5, false, true);
    let (a, b) = (parser.push(&decoded), parser.flush());
    assert_eq!(format!("{}{}", a.reasoning, b.reasoning), "ok");
    let mut calls = a.tool_calls;
    calls.extend(b.tool_calls);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "weather");
    assert_eq!(calls[0].arguments, "{\"city\":\"NYC\"}");
}

#[tokio::test]
async fn prepare_request_attaches_budget_only_think_fence_for_unconstrained_chat() {
    use xedeek_runtime::sampler::ResponseFormatMode;

    let services = test_services();
    let q4_session = build_text_session(session_vision_tokenizer());
    let req = json!({
        "model": "qwen4",
        "messages": [{"role": "user", "content": "Explain rust"}],
        "max_tokens": 50,
        "thinking_budget": 12
    });
    let prep = prepare_chat_ok(&q4_session, &services, req).await;
    assert_eq!(
        prep.gen_req.sampling.response_format,
        ResponseFormatMode::Text
            .with_think_fence(ThinkFence::inside(Some(303), 304).with_budget(12))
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

    // Occupy the single GPU batch slot.
    let slot1 = session.admit_request(&services).expect("admit 1");
    let acquired1 = session
        .wait_for_slot(&services, slot1)
        .await
        .expect("slot 1 acquires immediately");
    assert_eq!(services.metrics.queued_requests(), 0);

    // Queue a second request; advance paused virtual time past 50 ms timeout.
    let slot2 = session.admit_request(&services).expect("admit 2");
    assert_eq!(services.metrics.queued_requests(), 1);
    let wait_task = {
        let s = Arc::clone(&session);
        let svc = services.clone();
        tokio::spawn(async move { s.wait_for_slot(&svc, slot2).await })
    };
    tokio::task::yield_now().await;
    tokio::time::advance(Duration::from_millis(60)).await;
    let resp = *wait_task
        .await
        .unwrap()
        .err()
        .expect("queued request must time out");
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        resp.headers()
            .get(header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );
    assert_eq!(services.metrics.queued_requests(), 0);

    // Releasing slot 1 lets a third queued request succeed before timeout.
    let slot3 = session.admit_request(&services).expect("admit 3");
    let wait_task3 = {
        let s = Arc::clone(&session);
        let svc = services.clone();
        tokio::spawn(async move { s.wait_for_slot(&svc, slot3).await })
    };
    tokio::task::yield_now().await;
    drop(acquired1);
    assert!(wait_task3.await.unwrap().is_ok());
    assert_eq!(services.metrics.queued_requests(), 0);
}
