use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Mutex};

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenerateRequest, InferenceEngine, InferenceError, PromptCachePlan, ResponseFormatMode,
    TokenBatch,
};
use xedeek_runtime::sampler::SamplingParams;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use super::causal_engine::{InFlightGuard, ManagedCausalEngine};
use crate::causal_target::{send_stream_event, CausalTarget};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::telemetry::op_profiler::OpProfileReport;
use crate::EngineError;

type LifecycleLog = Arc<Mutex<Vec<(&'static str, std::thread::ThreadId, Option<String>)>>>;
type Gate = (std_mpsc::SyncSender<()>, std_mpsc::Receiver<()>);

fn test_req(prompt_ids: Vec<i32>, max_tokens: usize, eos_id: i32) -> GenerateRequest {
    GenerateRequest {
        prompt_ids,
        cache_plan: PromptCachePlan::default(),
        max_tokens,
        eos_id,
        stop_token_ids: Vec::new(),
        sampling: SamplingParams::greedy(),
        multimodal_inputs: Vec::new(),
    }
}

fn test_rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

fn argmax_id(logits: &[f32]) -> i32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as i32)
}

struct MockTarget {
    load_ms: f64,
    max_batch: usize,
    idle_calls: usize,
    reset_calls: usize,
    step: usize,
    events: Option<LifecycleLog>,
    gate: Option<Gate>,
    max_batch_observed: Option<Arc<AtomicUsize>>,
    decline_spec_once: Option<bool>,
    prefill_logits: Option<Vec<f32>>,
    decode_script: Vec<Vec<f32>>,
}

impl MockTarget {
    fn simple() -> Self {
        Self {
            load_ms: 12.5,
            max_batch: 1,
            idle_calls: 0,
            reset_calls: 0,
            step: 0,
            events: None,
            gate: None,
            max_batch_observed: None,
            decline_spec_once: None,
            prefill_logits: Some(vec![0.0; 16]),
            decode_script: Vec::new(),
        }
    }
    fn record(&self, op: &'static str) {
        if let Some(ev) = &self.events {
            let cur = std::thread::current();
            ev.lock()
                .unwrap()
                .push((op, cur.id(), cur.name().map(str::to_owned)));
        }
    }
}

impl Drop for MockTarget {
    fn drop(&mut self) {
        self.record("drop");
    }
}

impl CausalTarget for MockTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock".into(),
            max_ctx: 64,
            ..Default::default()
        }
    }
    fn load_ms(&self) -> f64 {
        self.load_ms
    }
    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.idle_calls += 1;
        self.record("enter_idle");
        Ok(())
    }
    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.reset_calls += 1;
        self.step = 0;
        self.record("reset_state");
        Ok(())
    }
    fn prefill(
        &mut self,
        prompt: &[i32],
        _: usize,
        _: bool,
        want: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.step = 0;
        self.record("prefill");
        if let Some((entered, release)) = self.gate.take() {
            let _ = entered.send(());
            let _ = release.recv();
        }
        if let Some(ref logits) = self.prefill_logits {
            let id = if self.decode_script.is_empty() {
                prompt.last().copied().unwrap_or(0) + 1
            } else {
                argmax_id(logits)
            };
            return Ok((id, want.then(|| logits.clone())));
        }
        Ok((prompt.last().copied().unwrap_or(0) + 1, None))
    }
    fn decode_one(
        &mut self,
        tok: i32,
        _: usize,
        want: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.record("decode_one");
        if !self.decode_script.is_empty() {
            let idx = self.step.min(self.decode_script.len() - 1);
            self.step += 1;
            let logits = self.decode_script[idx].clone();
            return Ok((argmax_id(&logits), want.then_some(logits)));
        }
        Ok((tok + 1, None))
    }
    fn has_custom_speculative(&self) -> bool {
        self.decline_spec_once.is_some()
    }
    fn generate_custom_speculative(
        &mut self,
        _: &GenerateRequest,
        _: usize,
        _: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<crate::causal_target::CustomSpecOutput>, EngineError> {
        assert_eq!(
            self.decline_spec_once.replace(false),
            Some(true),
            "retried declined speculation"
        );
        Ok(None)
    }
    fn max_batch_size(&self) -> usize {
        self.max_batch
    }
    fn reset_slot(&mut self, _: usize) -> Result<(), EngineError> {
        Ok(())
    }
    fn prefill_chunk_slot(
        &mut self,
        _: usize,
        chunk: &[i32],
        pos: usize,
        c: bool,
        w: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.prefill(chunk, pos, c, w)
    }
    fn decode_batch_topk64(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        _: &[usize],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        if let Some(ref obs) = self.max_batch_observed {
            obs.fetch_max(slots.len(), Ordering::AcqRel);
        }
        for i in 0..slots.len() {
            out_vals[i * LM_VERIFY_TOPK] = 1.0;
            out_ids[i * LM_VERIFY_TOPK] = tokens[i] + 1;
        }
        Ok(())
    }
    fn profile_decode_ops(
        &mut self,
        prompt_ids: &[i32],
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
    ) -> Result<Option<OpProfileReport>, EngineError> {
        self.record("profile_decode_ops");
        let mut bytes = [0u64; crate::telemetry::op_profiler::NUM_OP_CLASSES];
        bytes[crate::telemetry::op_profiler::OpClass::AttnGqa as usize] = 64_000_000;
        let ts = xedeek_gpu::StepGpuTimestamps {
            records: vec![xedeek_gpu::KernelTimestampRecord {
                tag: crate::telemetry::op_profiler::OP_TAG_ATTN_GQA,
                kernel_name: "gqa_flash_decoding".into(),
                start_tick: 10,
                end_tick: 110,
                duration_ns: 1_000_000.0,
            }],
            gpu_span_ns: 1_000_000.0,
            kernel_sum_ns: 1_000_000.0,
            gpu_bubbles_ns: 0.0,
            dropped_launches: 0,
            timer_resolution: 19_200_000,
            valid_bits: 32,
        };
        Ok(Some(crate::telemetry::op_profiler::aggregate_op_profile(
            &[(1_200_000.0, ts)],
            &bytes,
            warmup_steps,
            prompt_ids.len() + measure_steps.saturating_sub(measure_steps),
            measured_d2d_bw_gb_s,
        )))
    }
}

#[test]
fn managed_causal_engine_drives_parity_streaming_and_idle() {
    let eng = ManagedCausalEngine::new(MockTarget::simple());
    assert_eq!(eng.load_ms(), 12.5);
    let p = eng.forward_greedy_parity(&[10, 20], 3).unwrap();
    assert_eq!(
        (p.generated_ids, p.prefill_last_logits.len()),
        (vec![21, 22, 23], 16)
    );

    let (tx, mut rx) = mpsc::channel(8);
    let m = test_rt()
        .block_on(eng.generate(test_req(vec![5, 6], 4, 9), tx, CancellationToken::new()))
        .unwrap();
    assert_eq!(m.generated, vec![7, 8, 9]);
    let streamed: Vec<i32> = std::iter::from_fn(|| rx.try_recv().ok())
        .flat_map(|b| b.tokens)
        .collect();
    assert_eq!(streamed, vec![7, 8, 9]);
    eng.enter_idle().unwrap();
    eng.with_target_mut(|t| {
        assert_eq!((t.idle_calls, t.reset_calls, t.max_ctx()), (2, 2, 64));
        Ok(())
    })
    .unwrap();
}

#[test]
fn xedeek_gpu_thread_lifecycle_generate_idle_and_drop() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let ((entered_tx, entered_rx), (release_tx, release_rx)) =
        (std_mpsc::sync_channel(1), std_mpsc::sync_channel(1));
    let mut target = MockTarget::simple();
    target.events = Some(Arc::clone(&events));
    target.gate = Some((entered_tx, release_rx));
    let eng = Arc::new(ManagedCausalEngine::new(target));

    let (tx, _rx) = mpsc::channel(8);
    let eng_bg = Arc::clone(&eng);
    let gen_handle = std::thread::spawn(move || {
        test_rt()
            .block_on(eng_bg.generate(test_req(vec![1, 2], 2, -1), tx, CancellationToken::new()))
            .unwrap()
    });
    entered_rx.recv().unwrap();
    eng.enter_idle().unwrap();
    assert_eq!(
        events
            .lock()
            .unwrap()
            .iter()
            .filter(|e| e.0 == "enter_idle")
            .count(),
        0
    );
    release_tx.send(()).unwrap();
    assert_eq!(gen_handle.join().unwrap().generated, vec![3, 4]);
    eng.enter_idle().unwrap();
    drop(eng);

    let log = events.lock().unwrap();
    let gpu_tid = log[0].1;
    assert_ne!(gpu_tid, std::thread::current().id());
    assert!(log
        .iter()
        .all(|(_, tid, name)| *tid == gpu_tid && name.as_deref() == Some("xedeek-gpu")));
    let ops: Vec<&str> = log.iter().map(|(op, ..)| *op).collect();
    assert_eq!(
        ops,
        vec!["reset_state", "prefill", "decode_one", "enter_idle", "drop"]
    );
}

#[test]
fn saturated_stream_does_not_block_or_cancel_a_sibling_request() {
    let max_batch = Arc::new(AtomicUsize::new(0));
    let (entered_tx, entered_rx) = std_mpsc::sync_channel(1);
    let (release_tx, release_rx) = std_mpsc::sync_channel(1);
    let mut target = MockTarget::simple();
    target.max_batch = 2;
    target.gate = Some((entered_tx, release_rx));
    target.max_batch_observed = Some(Arc::clone(&max_batch));
    let engine = ManagedCausalEngine::new(target);
    let parent = CancellationToken::new();
    let (slow_tx, mut slow_rx) = mpsc::channel(2);
    let (fast_tx, _fast_rx) = mpsc::channel(3);
    let (slow, fast, ()) = test_rt().block_on(async {
        let first = engine.generate(test_req(vec![2], 4, -1), slow_tx, parent.clone());
        let second = async {
            entered_rx.recv().unwrap();
            engine
                .generate(test_req(vec![6], 3, -1), fast_tx, parent.clone())
                .await
        };
        tokio::join!(biased; first, second, async { release_tx.send(()).unwrap() })
    });
    assert_eq!(max_batch.load(Ordering::Acquire), 2);
    assert!(slow
        .unwrap_err()
        .to_string()
        .contains("token stream capacity exceeded"));
    assert_eq!(slow_rx.try_recv().unwrap().tokens, [3]);
    assert_eq!(slow_rx.try_recv().unwrap().tokens, [4]);
    assert_eq!(fast.unwrap().generated, [7, 8, 9]);
    assert!(!parent.is_cancelled());
}

#[test]
fn managed_causal_engine_batches_concurrent_requests_on_xedeek_gpu_thread() {
    let max_batch = Arc::new(AtomicUsize::new(0));
    let ((entered_tx, entered_rx), (release_tx, release_rx)) =
        (std_mpsc::sync_channel(1), std_mpsc::sync_channel(1));
    let mut target = MockTarget::simple();
    target.max_batch = 2;
    target.max_batch_observed = Some(Arc::clone(&max_batch));
    target.gate = Some((entered_tx, release_rx));
    let eng = Arc::new(ManagedCausalEngine::new(target));

    let (m1, m2, ()) = test_rt().block_on(async {
        let ((tx1, _rx1), (tx2, _rx2)) = (mpsc::channel(8), mpsc::channel(8));
        let f1 = eng.generate(test_req(vec![10, 11], 4, -1), tx1, CancellationToken::new());
        let f2 = eng.generate(
            test_req(vec![100, 101], 4, -1),
            tx2,
            CancellationToken::new(),
        );
        let releaser = async {
            entered_rx.recv().unwrap();
            release_tx.send(()).unwrap();
        };
        tokio::join!(f1, f2, releaser)
    });
    assert_eq!(m1.unwrap().generated, vec![12, 13, 14, 15]);
    assert_eq!(m2.unwrap().generated, vec![102, 103, 104, 105]);
    assert_eq!(max_batch.load(Ordering::Acquire), 2);
}

#[test]
fn declined_speculation_runs_one_token_without_a_second_arrival() {
    let mut target = MockTarget::simple();
    target.max_batch = 2;
    target.decline_spec_once = Some(true);
    let engine = ManagedCausalEngine::new(target);
    let (tx, mut rx) = mpsc::channel(1);
    let metrics = test_rt()
        .block_on(engine.generate(test_req(vec![7], 1, -1), tx, CancellationToken::new()))
        .unwrap();
    assert_eq!(metrics.generated, [8]);
    assert_eq!(rx.try_recv().unwrap().tokens, [8]);
}

#[test]
fn logprobs_queued_during_prefill_run_with_full_logits() {
    let (entered_tx, entered_rx) = std_mpsc::sync_channel(1);
    let (release_tx, release_rx) = std_mpsc::sync_channel(1);
    let mut target = MockTarget::simple();
    target.max_batch = 2;
    target.gate = Some((entered_tx, release_rx));
    target.prefill_logits = Some(vec![0.0, 8.0, 1.0]);
    let engine = ManagedCausalEngine::new(target);
    let mut req = test_req(vec![1], 1, -1);
    req.sampling.logprobs = Some(1);
    let (tx, _rx) = mpsc::channel(4);
    let (lp_tx, mut lp_rx) = mpsc::channel(1);
    let (ordinary, exclusive) = test_rt().block_on(async {
        let first = engine.generate(test_req(vec![4], 4, -1), tx, CancellationToken::new());
        let second = async {
            entered_rx.recv().unwrap();
            engine.generate(req, lp_tx, CancellationToken::new()).await
        };
        let (a, b, ()) =
            tokio::join!(biased; first, second, async { release_tx.send(()).unwrap() });
        (a, b)
    });
    assert_eq!(ordinary.unwrap().generated, [5, 6, 7, 8]);
    assert_eq!(exclusive.unwrap().generated, [1]);
    assert_eq!(lp_rx.try_recv().unwrap().logprobs[0].token_id, 1);
}

#[test]
fn send_stream_event_and_invalid_input_error_mapping() {
    let (tx, mut rx) = mpsc::channel(1);
    let cancel = CancellationToken::new();
    assert!(send_stream_event(
        &tx,
        TokenBatch::from_tokens(vec![1]),
        &cancel
    ));
    assert_eq!(rx.try_recv().unwrap().tokens, vec![1]);
    assert!(send_stream_event(
        &tx,
        TokenBatch::from_tokens(vec![2]),
        &cancel
    ));
    cancel.cancel();
    assert!(!send_stream_event(
        &tx,
        TokenBatch::from_tokens(vec![3]),
        &cancel
    ));

    let (tx2, rx2) = mpsc::channel(1);
    drop(rx2);
    assert!(!send_stream_event(
        &tx2,
        TokenBatch::from_tokens(vec![4]),
        &CancellationToken::new()
    ));
    let srv_err = EngineError::InvalidInput("bad draft_k".into()).into_server_error();
    let InferenceError::InvalidRequest(msg) = srv_err else {
        panic!("expected InvalidRequest, got {srv_err:?}");
    };
    assert_eq!(msg, "bad draft_k");
}

#[test]
fn managed_causal_engine_emits_logprobs_and_enforces_json_object_mask() {
    let mut target = MockTarget::simple();
    target.prefill_logits = Some(vec![4.0, 1.0, 2.0, 0.5, 0.2, 9.0, -1.0]);
    target.decode_script = vec![
        vec![0.0, 0.1, 5.0, 0.2, 0.0, 9.0, -1.0],
        vec![0.0, 0.1, 0.2, 5.0, 0.0, 9.0, -1.0],
        vec![0.0, 0.1, 0.2, 0.0, 5.0, 9.0, -1.0],
        vec![0.0, 5.0, 0.1, 0.0, 0.0, 9.0, 2.0],
    ];
    let eng = ManagedCausalEngine::new(target);
    let vocab = Arc::new(vec![
        b"{".to_vec(),
        b"}".to_vec(),
        b"\"a\"".to_vec(),
        b":".to_vec(),
        b"1".to_vec(),
        b"JUNK".to_vec(),
        Vec::new(),
    ]);
    eng.set_vocab_pieces(Arc::clone(&vocab)).unwrap();

    let (tx, mut rx) = mpsc::channel(16);
    let mut req = test_req(vec![1, 2], 8, 6);
    req.sampling.logprobs = Some(2);
    req.sampling.response_format = ResponseFormatMode::JsonObject;
    let metrics = test_rt()
        .block_on(eng.generate(req, tx, CancellationToken::new()))
        .unwrap();
    assert_eq!(metrics.generated, vec![0, 2, 3, 4, 1, 6]);

    let batches: Vec<TokenBatch> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
    assert_eq!(
        (batches.len(), &batches[0].tokens, batches[0].logprobs.len()),
        (6, &vec![0], 1)
    );
    assert_eq!(
        (
            batches[0].logprobs[0].token_id,
            batches[0].logprobs[0].top_logprobs.len()
        ),
        (0, 1)
    );
    assert!(batches[0].logprobs[0].logprob <= 0.0);

    let json_bytes: Vec<u8> = metrics
        .generated
        .iter()
        .copied()
        .filter(|&id| id != 6)
        .flat_map(|id| vocab[id as usize].iter().copied())
        .collect();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&json_bytes).unwrap(),
        serde_json::json!({ "a": 1 })
    );
}

#[test]
fn managed_causal_engine_enforces_json_schema_required_fields_and_enum() {
    let mut target = MockTarget::simple();
    target.prefill_logits = Some(vec![
        3.0, 1.0, 2.0, 2.0, 8.0, 0.5, 0.5, 1.0, 8.0, 0.5, 9.0, -1.0,
    ]);
    target.decode_script = vec![vec![
        0.5, 4.0, 3.0, 2.5, 8.0, 3.0, 3.0, 2.0, 8.0, 2.0, 9.0, 1.0,
    ]];
    let eng = ManagedCausalEngine::new(target);
    let vocab = Arc::new(vec![
        b"{".to_vec(),
        b"}".to_vec(),
        b"\"status\"".to_vec(),
        b"\"code\"".to_vec(),
        b"\"extra\"".to_vec(),
        b":".to_vec(),
        b",".to_vec(),
        b"\"ok\"".to_vec(),
        b"\"bad\"".to_vec(),
        b"1".to_vec(),
        b"JUNK".to_vec(),
        Vec::new(),
    ]);
    eng.set_vocab_pieces(Arc::clone(&vocab)).unwrap();

    let schema = serde_json::json!({
        "type": "object",
        "properties": { "status": { "type": "string", "enum": ["ok"] }, "code": { "type": "integer" } },
        "required": ["status", "code"],
        "additionalProperties": false
    });
    let make_req = || {
        let mut req = test_req(vec![1, 2], 16, 11);
        req.sampling.response_format = ResponseFormatMode::JsonSchema(schema.clone());
        req
    };
    let decode_json = |generated: &[i32]| -> serde_json::Value {
        let bytes: Vec<u8> = generated
            .iter()
            .copied()
            .filter(|&id| id != 11)
            .flat_map(|id| vocab[id as usize].iter().copied())
            .collect();
        serde_json::from_slice(&bytes).unwrap()
    };
    let rt = test_rt();
    let run_once = || {
        let (tx, _rx) = mpsc::channel(32);
        let m = rt
            .block_on(eng.generate(make_req(), tx, CancellationToken::new()))
            .unwrap();
        assert_eq!(
            decode_json(&m.generated),
            serde_json::json!({ "status": "ok", "code": 1 })
        );
    };
    run_once();
    run_once();
}

#[test]
fn in_flight_guard_tracks_concurrent_acquire_and_drop() {
    let counter = Arc::new(AtomicUsize::new(0));
    assert_eq!(counter.load(Ordering::Acquire), 0);
    let g1 = InFlightGuard::acquire(&counter);
    assert_eq!(counter.load(Ordering::Acquire), 1);
    let g2 = InFlightGuard::acquire(&counter);
    assert_eq!(counter.load(Ordering::Acquire), 2);
    drop(g1);
    assert_eq!(counter.load(Ordering::Acquire), 1);
    drop(g2);
    assert_eq!(counter.load(Ordering::Acquire), 0);
}

#[test]
fn managed_causal_engine_routes_profile_decode_ops_on_gpu_thread() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut target = MockTarget::simple();
    target.events = Some(Arc::clone(&events));
    let eng = ManagedCausalEngine::new(target);

    assert!(eng.profile_decode_ops(&[], 2, 4, 400.0).is_err());
    let report = eng
        .profile_decode_ops(&[10, 20, 30], 2, 8, 400.0)
        .expect("profile rpc")
        .expect("some report");
    assert_eq!((report.warmup_steps, report.prompt_tokens), (2, 3));
    assert_eq!(report.ops.len(), 1);
    assert_eq!(report.ops[0].op_class, "attn_gqa");
    assert!((report.ops[0].achieved_gb_s - 64.0).abs() < 1e-6);
    let log = events.lock().unwrap();
    assert_eq!(
        log.iter().map(|(op, ..)| *op).collect::<Vec<_>>(),
        vec!["profile_decode_ops", "enter_idle"]
    );
    assert_eq!(log[0].2.as_deref(), Some("xedeek-gpu"));
}

mod step_metrics_slot_pool_tests {
    use std::collections::VecDeque;
    use std::time::Duration;

    use xedeek_core::{quant::kv_q4::KvQuantMode, ModelConfig};
    use xedeek_gpu::L0Counters;
    use xedeek_runtime::api::{GenMetrics, MultimodalSpanKey, PromptCachePlan};
    use xedeek_runtime::telemetry::RequestResourceSnapshot;

    use crate::causal_actor::slot_pool::test_support::{make_pending_req, FakeBatchBackend};
    use crate::causal_actor::slot_pool::{BatchSlotBackend, DecodeBatchItem, SlotPool};
    use crate::causal_target::PrefixRestore;
    use crate::models::compiled::MAX_COMPILED_BATCH_SIZE;
    use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker, SwapDecision};
    use crate::telemetry::step_metrics::{
        EngineStepTracker, PleCacheStats, PrecomputedStepBytes, StepDelta, StepEvent,
        StepResourceSnapshot,
    };
    use crate::EngineError;

    fn test_step_fixture(hot_cap: u32) -> (PrecomputedStepBytes, ExpertResidencyTracker) {
        let mut bytes = PrecomputedStepBytes::compute(
            &ModelConfig::qwen38_flash_next(),
            KvQuantMode::Q8_0,
            10_000_000_000,
            72_000_000,
            16_384,
            &[hot_cap; 48],
            2_000_000,
            34,
        );
        bytes.n_layers = 1;
        let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 1,
            num_experts: 8,
            hot_capacity: 2,
            cooldown_steps: 0,
            ..Default::default()
        })
        .unwrap();
        residency.init_hot_order(0, &[0, 1]).unwrap();
        (bytes, residency)
    }

    fn swap_dec(
        promote_expert: u32,
        evict_expert: u32,
        vram_slot: i16,
        promote_freq: u16,
        evict_freq: u16,
    ) -> SwapDecision {
        SwapDecision {
            layer_idx: 0,
            promote_expert,
            evict_expert,
            vram_slot,
            promote_freq,
            evict_freq,
        }
    }

    enum StepTestMode {
        B2WithProc,
        B8InProcess,
    }

    struct MetricsTestBackend {
        mode: StepTestMode,
        inner: FakeBatchBackend,
        bytes: PrecomputedStepBytes,
        residency: ExpertResidencyTracker,
        l0: L0Counters,
        proc_now: RequestResourceSnapshot,
        batch_proc_cursor: Option<RequestResourceSnapshot>,
        proc_snapshot_calls: usize,
        decode_proc_snapshot_calls: usize,
        step_tracker: EngineStepTracker,
        slot_trackers: [Option<EngineStepTracker>; MAX_COMPILED_BATCH_SIZE],
        total_ddr5_bytes: u64,
        total_decode_promos: u64,
        total_pcie_h2d: u64,
        total_majflt: u64,
    }

    impl MetricsTestBackend {
        fn new(mode: StepTestMode, max_pages: usize, max_slots: usize) -> Self {
            let (bytes, residency) = test_step_fixture(2);
            let proc_now = match mode {
                StepTestMode::B2WithProc => RequestResourceSnapshot::default(),
                StepTestMode::B8InProcess => RequestResourceSnapshot {
                    io_read_bytes: 500,
                    ccs_cycles: Some(1_000),
                    ccs_total_cycles: Some(2_000),
                    gpu_energy_joules: Some(10.0),
                    ..Default::default()
                },
            };
            Self {
                mode,
                inner: FakeBatchBackend::new(max_pages, 8, max_slots),
                bytes,
                residency,
                l0: L0Counters::default(),
                proc_now,
                batch_proc_cursor: None,
                proc_snapshot_calls: 0,
                decode_proc_snapshot_calls: 0,
                step_tracker: EngineStepTracker::default(),
                slot_trackers: std::array::from_fn(|_| None),
                total_ddr5_bytes: 0,
                total_decode_promos: 0,
                total_pcie_h2d: 0,
                total_majflt: 0,
            }
        }

        fn snap(&self) -> StepResourceSnapshot {
            let res = crate::telemetry::step_metrics::capture_residency(&self.residency, 1);
            match self.mode {
                StepTestMode::B2WithProc => StepResourceSnapshot::capture_with_proc(
                    res,
                    self.l0,
                    PleCacheStats::default(),
                    self.proc_now,
                ),
                StepTestMode::B8InProcess => StepResourceSnapshot::capture_with_proc(
                    res,
                    self.l0,
                    PleCacheStats::default(),
                    RequestResourceSnapshot::default(),
                ),
            }
        }

        fn flush_batch_proc_across_active(&mut self) {
            self.proc_snapshot_calls += 1;
            let now = self.proc_now;
            if let Some(prev) = self.batch_proc_cursor.replace(now) {
                let active: Vec<usize> = self
                    .slot_trackers
                    .iter()
                    .enumerate()
                    .filter_map(|(i, tr)| tr.is_some().then_some(i))
                    .collect();
                let n = active.len();
                for (bi, s) in active.into_iter().enumerate() {
                    if let Some(tr) = self.slot_trackers[s].as_mut() {
                        tr.record(StepEvent::ProcDelta(&prev, &now, bi, n));
                    }
                }
            }
        }
    }

    impl BatchSlotBackend for MetricsTestBackend {
        fn max_ctx(&self) -> usize {
            self.inner.max_ctx()
        }
        fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
            self.inner.can_fit_slot(slot, total_tokens)
        }
        fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
            self.inner.reset_slot(slot)
        }
        fn try_restore_prefix_slot(
            &mut self,
            slot: usize,
            prompt_ids: &[i32],
            multimodal_spans: &[MultimodalSpanKey],
            need_logits: bool,
            allow_l1: bool,
        ) -> Result<PrefixRestore, EngineError> {
            self.inner.try_restore_prefix_slot(
                slot,
                prompt_ids,
                multimodal_spans,
                need_logits,
                allow_l1,
            )
        }
        fn save_prefix_checkpoint_slot(
            &mut self,
            slot: usize,
            prompt_ids: &[i32],
            multimodal_spans: &[MultimodalSpanKey],
            next_tok: Option<i32>,
            cache_plan: &PromptCachePlan,
        ) -> Result<(), EngineError> {
            self.inner.save_prefix_checkpoint_slot(
                slot,
                prompt_ids,
                multimodal_spans,
                next_tok,
                cache_plan,
            )
        }
        fn prefill_chunk_slot(
            &mut self,
            slot: usize,
            toks: &[i32],
            pos_start: usize,
            compute_logits: bool,
            want_logits: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            let before = self.snap();
            let _ = self.step_tracker.take_step_counters();
            let res =
                self.inner
                    .prefill_chunk_slot(slot, toks, pos_start, compute_logits, want_logits);
            if matches!(self.mode, StepTestMode::B2WithProc) {
                if slot == 0 {
                    self.residency.record_prefill_token(0, &[0, 1], 2)?;
                    self.step_tracker.record(StepEvent::Moe(
                        false,
                        false,
                        [2, 0, 0],
                        self.bytes.expert_bytes,
                    ));
                } else {
                    self.residency.record_prefill_token(0, &[2, 3], 2)?;
                    self.residency
                        .commit_swap(&swap_dec(2, 1, 1, 10, 1), true)?;
                    self.step_tracker.record(StepEvent::Moe(
                        false,
                        false,
                        [0, 2, 2],
                        self.bytes.expert_bytes,
                    ));
                    self.total_ddr5_bytes += 2 * self.bytes.expert_bytes;
                }
                let embed_b = (toks.len() as u64) * self.bytes.embed_bytes_per_tok;
                self.step_tracker.record(StepEvent::EmbedRead(embed_b));
                self.total_ddr5_bytes += embed_b;
            }
            self.step_tracker
                .record(StepEvent::GpuPass(&self.bytes, pos_start + toks.len() - 1));
            let delta = StepDelta::between(
                &before,
                &self.snap(),
                None,
                self.step_tracker.take_step_counters(),
            );
            if let Some(tr) = self.slot_trackers[slot].as_mut() {
                tr.record_step_delta(&delta, &self.bytes, 0, 0, 1, true, toks.len());
            }
            res
        }
        fn decode_batch_slots(
            &mut self,
            inputs: &[DecodeBatchItem],
            out_topk_vals: &mut [f32],
            out_topk_ids: &mut [i32],
        ) -> Result<(), EngineError> {
            let before = self.snap();
            let _ = self.step_tracker.take_step_counters();
            self.inner
                .decode_batch_slots(inputs, out_topk_vals, out_topk_ids)?;
            let b = inputs.len();
            match self.mode {
                StepTestMode::B2WithProc => {
                    let ids: Vec<i32> = (0..b).map(|i| if i % 2 == 0 { 0 } else { 4 }).collect();
                    self.residency.record_decode_round(0, &ids, b, 1)?;
                    for (p, e, pf, ef) in [(5, 0, 12, 2), (0, 5, 14, 3)] {
                        self.residency
                            .commit_swap(&swap_dec(p, e, 0, pf, ef), false)?;
                    }
                    self.total_decode_promos += 2;
                    self.l0.h2d_bytes += 1001;
                    self.total_pcie_h2d += 1001;
                    self.proc_now.majflt += 3;
                    self.total_majflt += 3;
                    for ev in [
                        StepEvent::GpuPass(&self.bytes, 16),
                        StepEvent::RouteWait(Duration::from_millis(2)),
                        StepEvent::CpuCold(Duration::from_millis(4)),
                        StepEvent::LmHead(Duration::from_millis(1)),
                        StepEvent::Moe(true, true, [1, 1, b as u64], self.bytes.expert_bytes),
                    ] {
                        self.step_tracker.record(ev);
                    }
                    self.total_ddr5_bytes += self.bytes.expert_bytes;
                }
                StepTestMode::B8InProcess => {
                    let ids: Vec<i32> = std::iter::repeat_n([0, 0, 0, 4], b).flatten().collect();
                    self.residency.record_decode_round(0, &ids, b, 4)?;
                    for ev in [
                        StepEvent::GpuPass(&self.bytes, 32),
                        StepEvent::RouteWait(Duration::from_millis(3)),
                        StepEvent::CpuCold(Duration::from_millis(5)),
                        StepEvent::LmHead(Duration::from_millis(1)),
                        StepEvent::Moe(
                            true,
                            true,
                            [1, 2, (b / 4).max(1) as u64],
                            self.bytes.expert_bytes,
                        ),
                    ] {
                        self.step_tracker.record(ev);
                    }
                    self.proc_now.io_read_bytes += 1003;
                    self.proc_now.ccs_cycles = Some(self.proc_now.ccs_cycles.unwrap_or(0) + 750);
                    self.proc_now.ccs_total_cycles =
                        Some(self.proc_now.ccs_total_cycles.unwrap_or(0) + 1000);
                    self.proc_now.gpu_energy_joules =
                        Some(self.proc_now.gpu_energy_joules.unwrap_or(0.0) + 0.5);
                }
            }
            let delta = StepDelta::between(
                &before,
                &self.snap(),
                None,
                self.step_tracker.take_step_counters(),
            );
            for (bi, inp) in inputs.iter().enumerate() {
                if let Some(tr) = self.slot_trackers[inp.slot_id].as_mut() {
                    tr.record_step_delta(&delta, &self.bytes, 0, bi, b, false, 0);
                }
            }
            Ok(())
        }
        fn begin_slot_metrics(&mut self, slot: usize) {
            if matches!(self.mode, StepTestMode::B8InProcess) && self.batch_proc_cursor.is_none() {
                self.proc_snapshot_calls += 1;
                self.batch_proc_cursor = Some(self.proc_now);
            }
            self.slot_trackers[slot] = Some(EngineStepTracker::default());
        }
        fn mark_slot_first_token(&mut self, slot: usize, cached_tokens: usize, new_tokens: usize) {
            if let Some(tr) = self.slot_trackers[slot].as_mut() {
                tr.record(StepEvent::PrefillUntracked(
                    &self.bytes,
                    cached_tokens,
                    new_tokens,
                ));
                tr.record(StepEvent::FirstToken);
            }
        }
        fn mark_slot_step_emitted(&mut self, slot: usize) {
            if let Some(tr) = self.slot_trackers[slot].as_mut() {
                tr.record(StepEvent::StepEmitted);
            }
        }
        fn finish_slot_metrics(
            &mut self,
            slot: usize,
            metrics: &mut GenMetrics,
            prompt_new_tokens: usize,
        ) {
            if matches!(self.mode, StepTestMode::B8InProcess) {
                let active_cnt = self.slot_trackers.iter().filter(|t| t.is_some()).count();
                if self.slot_trackers[slot]
                    .as_ref()
                    .is_some_and(|tr| !tr.has_proc_sample() || active_cnt == 1)
                {
                    self.flush_batch_proc_across_active();
                }
            }
            if let Some(mut tr) = self.slot_trackers[slot].take() {
                tr.finish_into_metrics(
                    metrics,
                    &self.bytes,
                    crate::telemetry::step_metrics::capture_residency(&self.residency, 1),
                    self.l0,
                    PleCacheStats::default(),
                    0,
                    prompt_new_tokens,
                    0.0,
                );
            }
            if matches!(self.mode, StepTestMode::B8InProcess)
                && self.slot_trackers.iter().all(Option::is_none)
            {
                self.batch_proc_cursor = None;
            }
        }
        fn discard_slot_metrics(&mut self, slot: usize) {
            self.slot_trackers[slot] = None;
            if self.slot_trackers.iter().all(Option::is_none) {
                self.batch_proc_cursor = None;
            }
        }
    }

    #[test]
    fn flash_slot_pool_populates_step_metrics_on_completed_b2_slots() {
        let mut backend = MetricsTestBackend::new(StepTestMode::B2WithProc, 16, 4);
        let mut pool = SlotPool::new(4).with_prefill_chunk_m(8);
        let mut pending = VecDeque::new();
        let (req0, _rx0, _c0, mut rep0) = make_pending_req(vec![1, 2, 3], 3);
        let (req1, _rx1, _c1, mut rep1) = make_pending_req(vec![4, 5, 6], 3);
        pending.extend([req0, req1]);
        pool.admit_from_pending(&mut backend, &mut pending);
        pool.step_once(&mut backend);
        pool.step_once(&mut backend);
        pool.step_once(&mut backend);
        assert_eq!(pool.active_count(), 0);
        let (m0, m1) = (
            rep0.try_recv().unwrap().unwrap(),
            rep1.try_recv().unwrap().unwrap(),
        );
        let check_common = |m: &GenMetrics| {
            assert_eq!((m.verify_rounds, m.k_hist[0]), (2, 2));
            assert!(m.ms_per_step > 0.0);
            assert!((m.tokens_per_step - 1.0).abs() < 1e-6);
            assert!((m.route_wait_ms - 4.0).abs() < 1e-6);
            assert!((m.cpu_cold_ms - 8.0).abs() < 1e-6);
            assert!((m.lm_head_ms - 2.0).abs() < 1e-6);
            assert!((m.host_ram_gb_s - 0.5).abs() < 1e-6);
            assert!((m.mean_active_experts - 1.0).abs() < 1e-6);
        };
        check_common(&m0);
        check_common(&m1);
        assert!((m0.prefill_vram_hit_rate - 1.0).abs() < 1e-6 && m0.prefill_promotions == 0);
        assert!((m1.prefill_vram_hit_rate - 0.0).abs() < 1e-6 && m1.prefill_promotions == 1);
        assert_eq!(
            m0.hw.ddr5_read_bytes + m1.hw.ddr5_read_bytes,
            backend.total_ddr5_bytes
        );
        assert_eq!(
            m0.decode_promotions + m1.decode_promotions,
            backend.total_decode_promos
        );
        assert_eq!(
            m0.hw.pcie_h2d_bytes + m1.hw.pcie_h2d_bytes,
            backend.total_pcie_h2d
        );
        assert_eq!(m0.hw.majflt + m1.hw.majflt, backend.total_majflt);
    }

    #[test]
    fn flash_slot_pool_supports_b8_and_zero_proc_storm_decode_metrics() {
        let mut backend = MetricsTestBackend::new(StepTestMode::B8InProcess, 64, 8);
        let mut pool = SlotPool::new(8).with_prefill_chunk_m(8);
        let (mut pending, mut rxs, mut replies) = (VecDeque::new(), Vec::new(), Vec::new());
        (1..=8).for_each(|i| {
            let (req, rx, _c, rep) = make_pending_req(vec![i, i + 1], 10);
            pending.push_back(req);
            rxs.push(rx);
            replies.push(rep);
        });
        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(
            (
                pool.active_count(),
                pending.is_empty(),
                backend.proc_snapshot_calls
            ),
            (8, true, 1)
        );
        std::iter::repeat_with(|| pool.step_once(&mut backend))
            .take(16)
            .for_each(drop);
        assert_eq!(backend.inner.decode_batches[7].len(), 8);
        assert_eq!(
            (
                pool.active_count(),
                backend.batch_proc_cursor.is_none(),
                backend.decode_proc_snapshot_calls,
                backend.proc_snapshot_calls
            ),
            (0, true, 0, 3)
        );

        let all_metrics: Vec<GenMetrics> = replies
            .into_iter()
            .map(|mut r| r.try_recv().unwrap().unwrap())
            .collect();
        let m7 = &all_metrics[7];
        assert_eq!(m7.verify_rounds, 9);
        assert!((m7.route_wait_ms - 27.0).abs() < 1e-6 && (m7.cpu_cold_ms - 45.0).abs() < 1e-6);
        assert!((m7.lm_head_ms - 9.0).abs() < 1e-6 && (m7.host_ram_gb_s - 0.8).abs() < 1e-6);
        assert!((m7.decode_vram_hit_rate - 0.75).abs() < 1e-6);
        assert!((all_metrics.iter().map(|m| m.hw.gpu_joules).sum::<f64>() - 8.0).abs() < 1e-9);
        assert_eq!(
            all_metrics
                .iter()
                .map(|m| m.hw.nvme_read_bytes)
                .sum::<u64>(),
            16 * 1003
        );
        assert!(all_metrics
            .iter()
            .all(|m| (m.hw.gpu_ccs_busy_ratio - 0.75).abs() < 1e-6));
        drop(rxs);
    }

    #[test]
    fn step_tracker_deltas_residency_eplb_and_computes_hw_cost() {
        let (b, mut tracker) = test_step_fixture(96);
        assert_eq!(b.trunk_pass_bytes, 10_000_000_000 - 48 * 96 * 2_000_000);
        let mut st = EngineStepTracker::default();
        st.start_live_window(
            crate::telemetry::step_metrics::capture_residency(&tracker, 1),
            L0Counters::default(),
            PleCacheStats::default(),
            None,
        );
        tracker
            .commit_swap(&swap_dec(2, 1, 1, 10, 1), false)
            .unwrap();
        tracker.record_decode_round(0, &[2], 1, 1).unwrap();
        let mut m1 = GenMetrics {
            decode_ms: 10.0,
            draft_ms: 2.0,
            generated: vec![1, 2],
            ..Default::default()
        };
        st.record(StepEvent::GpuPass(&b, 16));
        st.record(StepEvent::RouteWait(Duration::from_millis(1)));
        st.record(StepEvent::CpuCold(Duration::from_millis(2)));
        st.record(StepEvent::LmHead(Duration::from_millis(1)));
        st.record(StepEvent::Moe(true, true, [1, 2, 4], b.expert_bytes));
        st.record(StepEvent::CpuDominance(true));
        st.record(StepEvent::CpuDominance(false));
        st.record(StepEvent::AcceptLen(3));
        let c1 = L0Counters {
            h2d_bytes: 1024,
            d2h_bytes: 512,
            event_waits: 10,
            event_futex_fallbacks: 1,
            ..Default::default()
        };
        let ple1 = PleCacheStats {
            lookups: 10,
            hits: 7,
        };
        st.finish_into_metrics(
            &mut m1,
            &b,
            crate::telemetry::step_metrics::capture_residency(&tracker, 1),
            c1,
            ple1,
            0,
            4,
            0.25,
        );
        assert_eq!(
            (
                m1.decode_promotions,
                m1.hw.pcie_h2d_bytes,
                m1.hw.ddr5_read_bytes
            ),
            (1, 1024, 2 * b.expert_bytes + 3 * 34)
        );
        assert!((m1.host_ram_gb_s - 2.0).abs() < 1e-6 && (m1.submit_gap_ms - 4.0).abs() < 1e-6);
        assert!((m1.hw.cpu_dominated_layers_pct - 50.0).abs() < 1e-6);
        assert!(
            (m1.hw.batch_cold_dedup_ratio - 2.0).abs() < 1e-6
                && (m1.hw.spin_wait_fallback_rate - 0.1).abs() < 1e-6
        );

        let c2 = L0Counters {
            h2d_bytes: 1024,
            d2h_bytes: 512,
            ..Default::default()
        };
        st.start_live_window(
            crate::telemetry::step_metrics::capture_residency(&tracker, 1),
            c2,
            ple1,
            None,
        );
        tracker.record_decode_round(0, &[0], 1, 1).unwrap();
        let mut m2 = GenMetrics {
            decode_ms: 5.0,
            generated: vec![1, 2],
            ..Default::default()
        };
        st.finish_into_metrics(
            &mut m2,
            &b,
            crate::telemetry::step_metrics::capture_residency(&tracker, 1),
            c2,
            ple1,
            0,
            0,
            0.0,
        );
        assert_eq!((m2.decode_promotions, m2.hw.pcie_h2d_bytes), (0, 0));
    }
}
