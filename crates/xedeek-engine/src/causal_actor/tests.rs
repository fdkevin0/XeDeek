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
    masked_topk_enabled: bool,
    force_empty_topk_at: Option<usize>,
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
            masked_topk_enabled: false,
            force_empty_topk_at: None,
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
        pos_start: usize,
        _: bool,
        want: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if pos_start > 0 && !self.decode_script.is_empty() {
            self.record("prefill_jump_forward");
            let idx =
                (self.step + prompt.len().saturating_sub(1)).min(self.decode_script.len() - 1);
            self.step += prompt.len();
            let logits = self.decode_script[idx].clone();
            return Ok((argmax_id(&logits), want.then_some(logits)));
        }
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
    fn decode_one_masked_topk64(
        &mut self,
        _tok: i32,
        _pos: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        if !self.masked_topk_enabled {
            return Ok(false);
        }
        self.record("decode_one_masked_topk64");
        out_vals[..LM_VERIFY_TOPK].fill(f32::NEG_INFINITY);
        out_ids[..LM_VERIFY_TOPK].fill(-1);
        let mut mask_words = Vec::new();
        let stride = prepare_mask(&mut mask_words);
        let step = self.step;
        self.step += 1;
        if self.force_empty_topk_at == Some(step) {
            return Ok(true);
        }
        let logits = &self.decode_script[step.min(self.decode_script.len() - 1)];
        let mut cands: Vec<(f32, i32)> = logits
            .iter()
            .enumerate()
            .filter(|&(i, _)| stride.is_none_or(|_| ((mask_words[i >> 5] >> (i & 31)) & 1) != 0))
            .map(|(i, &v)| (v, i as i32))
            .collect();
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for (k, &(v, id)) in cands.iter().take(LM_VERIFY_TOPK).enumerate() {
            out_vals[k] = v;
            out_ids[k] = id;
        }
        Ok(true)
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
    fn prefill_chunk_slot_masked_topk64(
        &mut self,
        _: usize,
        chunk: &[i32],
        _pos: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        if !self.masked_topk_enabled {
            return Ok(false);
        }
        self.record("prefill_chunk_slot_masked_topk64");
        out_vals[..LM_VERIFY_TOPK].fill(f32::NEG_INFINITY);
        out_ids[..LM_VERIFY_TOPK].fill(-1);
        let mut mask_words = Vec::new();
        let stride = prepare_mask(&mut mask_words);
        let step = self.step + chunk.len().saturating_sub(1);
        self.step += chunk.len();
        if self.force_empty_topk_at == Some(step) {
            return Ok(true);
        }
        let logits = &self.decode_script[step.min(self.decode_script.len() - 1)];
        let mut cands: Vec<(f32, i32)> = logits
            .iter()
            .enumerate()
            .filter(|&(i, _)| stride.is_none_or(|_| ((mask_words[i >> 5] >> (i & 31)) & 1) != 0))
            .map(|(i, &v)| (v, i as i32))
            .collect();
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for (k, &(v, id)) in cands.iter().take(LM_VERIFY_TOPK).enumerate() {
            out_vals[k] = v;
            out_ids[k] = id;
        }
        Ok(true)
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
        batch_m: usize,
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
            [
                batch_m,
                warmup_steps,
                prompt_ids.len() + measure_steps.saturating_sub(measure_steps),
            ],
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

    assert!(eng.profile_decode_ops(&[], 1, 2, 4, 400.0).is_err());
    assert!(eng.profile_decode_ops(&[10, 20], 0, 2, 4, 400.0).is_err());
    assert!(eng.profile_decode_ops(&[10, 20], 9, 2, 4, 400.0).is_err());
    let report = eng
        .profile_decode_ops(&[10, 20, 30], 1, 2, 8, 400.0)
        .expect("profile rpc")
        .expect("some report");
    assert_eq!(
        (report.batch_m, report.warmup_steps, report.prompt_tokens),
        (1, 2, 3)
    );
    let verify = eng
        .profile_decode_ops(&[10, 20, 30], 4, 2, 8, 400.0)
        .expect("verify profile rpc")
        .expect("some verify report");
    assert_eq!(verify.batch_m, 4);
    assert_eq!(report.ops.len(), 1);
    assert_eq!(report.ops[0].op_class, "attn_gqa");
    assert!((report.ops[0].achieved_gb_s - 64.0).abs() < 1e-6);
    let log = events.lock().unwrap();
    assert_eq!(
        log.iter().map(|(op, ..)| *op).collect::<Vec<_>>(),
        vec![
            "profile_decode_ops",
            "enter_idle",
            "profile_decode_ops",
            "enter_idle"
        ]
    );
    assert_eq!(log[0].2.as_deref(), Some("xedeek-gpu"));
}

mod step_metrics_tests {
    use std::time::Duration;

    use xedeek_core::{quant::kv_q4::KvQuantMode, ModelConfig};
    use xedeek_gpu::L0Counters;
    use xedeek_runtime::api::GenMetrics;

    use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker, SwapDecision};
    use crate::telemetry::step_metrics::{
        capture_residency, EngineStepTracker, PleCacheStats, PrecomputedStepBytes, StepEvent,
    };

    fn sample_tracker_fixture() -> (PrecomputedStepBytes, ExpertResidencyTracker) {
        let mut b = PrecomputedStepBytes::compute(
            &ModelConfig::qwen38_flash_next(),
            KvQuantMode::Q8_0,
            10_000_000_000,
            72_000_000,
            16_384,
            &[96; 48],
            2_000_000,
            34,
        );
        b.n_layers = 1;
        let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 1,
            num_experts: 8,
            hot_capacity: 2,
            cooldown_steps: 0,
            ..Default::default()
        })
        .unwrap();
        tracker.init_hot_order(0, &[0, 1]).unwrap();
        (b, tracker)
    }

    #[test]
    fn step_tracker_deltas_residency_eplb_and_computes_hw_cost() {
        let (b, mut tracker) = sample_tracker_fixture();
        assert_eq!(b.trunk_pass_bytes, 10_000_000_000 - 48 * 96 * 2_000_000);
        let mut st = EngineStepTracker::default();
        st.start_live_window(
            capture_residency(&tracker, 1),
            L0Counters::default(),
            PleCacheStats::default(),
            None,
        );
        let swap = SwapDecision {
            layer_idx: 0,
            promote_expert: 2,
            evict_expert: 1,
            vram_slot: 1,
            promote_freq: 10,
            evict_freq: 1,
        };
        tracker.commit_swap(&swap, false).unwrap();
        tracker.record_decode_round(0, &[2], 1, 1).unwrap();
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
        let mut m1 = GenMetrics {
            decode_ms: 10.0,
            draft_ms: 2.0,
            generated: vec![1, 2],
            ..Default::default()
        };
        let snap1 = capture_residency(&tracker, 1);
        st.finish_into_metrics(&mut m1, &b, snap1, c1, ple1, 0, 4, 0.25);
        assert_eq!(
            (
                m1.decode_promotions,
                m1.hw.pcie_h2d_bytes,
                m1.hw.ddr5_read_bytes
            ),
            (1, 1024, 2 * b.expert_bytes + 3 * 34)
        );
        assert!((m1.host_ram_gb_s - 2.0).abs() < 1e-6 && (m1.submit_gap_ms - 4.0).abs() < 1e-6);
        assert!(
            (m1.hw.cpu_dominated_layers_pct - 50.0).abs() < 1e-6
                && (m1.hw.batch_cold_dedup_ratio - 2.0).abs() < 1e-6
                && (m1.hw.spin_wait_fallback_rate - 0.1).abs() < 1e-6
        );
        let c2 = L0Counters {
            h2d_bytes: 1024,
            d2h_bytes: 512,
            ..Default::default()
        };
        st.start_live_window(capture_residency(&tracker, 1), c2, ple1, None);
        tracker.record_decode_round(0, &[0], 1, 1).unwrap();
        let mut m2 = GenMetrics {
            decode_ms: 5.0,
            generated: vec![1, 2],
            ..Default::default()
        };
        let snap2 = capture_residency(&tracker, 1);
        st.finish_into_metrics(&mut m2, &b, snap2, c2, ple1, 0, 0, 0.0);
        assert_eq!((m2.decode_promotions, m2.hw.pcie_h2d_bytes), (0, 0));
    }
}

#[test]
fn requires_full_logits_lifts_constrained_format_but_keeps_logprobs_and_bias() {
    use crate::causal_target::requires_full_logits;
    use xedeek_runtime::sampler::ThinkFence;

    assert!(!requires_full_logits(&SamplingParams::default()));
    assert!(!requires_full_logits(&SamplingParams {
        response_format: ResponseFormatMode::JsonObject,
        ..SamplingParams::greedy()
    }));
    assert!(!requires_full_logits(&SamplingParams {
        response_format: ResponseFormatMode::JsonSchema(serde_json::json!({"type": "object"})),
        ..SamplingParams::greedy()
    }));
    assert!(!requires_full_logits(&SamplingParams {
        response_format: ResponseFormatMode::LarkGrammar("start: \"ok\"".into()),
        ..SamplingParams::greedy()
    }));
    assert!(!requires_full_logits(&SamplingParams {
        response_format: ResponseFormatMode::JsonObject
            .with_think_fence(ThinkFence::inside(Some(1), 2).with_budget(4)),
        ..SamplingParams::greedy()
    }));
    assert!(requires_full_logits(&SamplingParams {
        logprobs: Some(0),
        ..SamplingParams::greedy()
    }));
    let mut biased = SamplingParams::greedy();
    biased.logit_bias.insert(42, 1.5);
    assert!(requires_full_logits(&biased));
}

#[test]
fn managed_causal_engine_runs_constrained_json_via_masked_topk64_with_penalties_and_fallback() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut target = MockTarget::simple();
    target.events = Some(Arc::clone(&events));
    target.masked_topk_enabled = true;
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

    let (tx, _rx) = mpsc::channel(16);
    let mut req = test_req(vec![1, 2], 8, 6);
    req.sampling = SamplingParams {
        temperature: 0.0,
        repetition_penalty: 1.2,
        presence_penalty: 0.1,
        frequency_penalty: 0.1,
        top_p: 0.9,
        min_p: 0.05,
        response_format: ResponseFormatMode::JsonObject,
        ..SamplingParams::greedy()
    };
    let metrics = test_rt()
        .block_on(eng.generate(req, tx, CancellationToken::new()))
        .unwrap();
    assert_eq!(metrics.generated, vec![0, 2, 3, 4, 1, 6]);
    let ops: Vec<&str> = events.lock().unwrap().iter().map(|(op, ..)| *op).collect();
    assert!(!ops.contains(&"decode_one"));
    assert!(ops.contains(&"decode_one_masked_topk64"));

    // All `-1` Top-64 fallback safely selects first allowed token (EOS=6) when grammar is complete.
    let mut fallback_target = MockTarget::simple();
    fallback_target.masked_topk_enabled = true;
    fallback_target.force_empty_topk_at = Some(1);
    fallback_target.prefill_logits = Some(vec![4.0, 1.0, 2.0, 0.5, 0.2, 9.0, -1.0]);
    fallback_target.decode_script = vec![vec![0.0, 5.0, 0.0, 0.0, 0.0, 9.0, 2.0]];
    let eng_fb = ManagedCausalEngine::new(fallback_target);
    eng_fb.set_vocab_pieces(vocab).unwrap();
    let (tx2, _rx2) = mpsc::channel(16);
    let mut req2 = test_req(vec![1, 2], 4, 6);
    req2.sampling.response_format = ResponseFormatMode::JsonObject;
    let m2 = test_rt()
        .block_on(eng_fb.generate(req2, tx2, CancellationToken::new()))
        .unwrap();
    assert_eq!(m2.generated, vec![0, 1, 6]);
}

#[test]
fn standalone_jump_forward_skips_decode_one_on_forced_span_in_standard_decode() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let mut target = MockTarget::simple();
    target.events = Some(Arc::clone(&events));
    target.masked_topk_enabled = true;
    target.prefill_logits = Some(vec![5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, -1.0]);
    target.decode_script = vec![vec![0.0, 2.0, 1.0, 1.0, 1.0, 1.0, 4.0, 5.0, 9.0, 0.5]];
    let eng = ManagedCausalEngine::new(target);
    let vocab = Arc::new(vec![
        b"{".to_vec(),
        b"}".to_vec(),
        b"\"status\"".to_vec(),
        b":".to_vec(),
        b"\"ok\"".to_vec(),
        b",\"val\":".to_vec(),
        b"1".to_vec(),
        b"2".to_vec(),
        b"JUNK".to_vec(),
        Vec::new(), // 9: EOS
    ]);
    eng.set_vocab_pieces(Arc::clone(&vocab)).unwrap();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "status": { "type": "string", "enum": ["ok"] },
            "val": { "type": "integer", "enum": [1, 2] }
        },
        "required": ["status", "val"],
        "additionalProperties": false
    });
    let (tx, _rx) = mpsc::channel(16);
    let mut req = test_req(vec![1, 2], 16, 9);
    req.sampling.response_format = ResponseFormatMode::JsonSchema(schema);
    let metrics = test_rt()
        .block_on(eng.generate(req, tx, CancellationToken::new()))
        .unwrap();
    let bytes: Vec<u8> = metrics
        .generated
        .iter()
        .copied()
        .filter(|&id| id != 9)
        .flat_map(|id| vocab[id as usize].iter().copied())
        .collect();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&bytes).unwrap(),
        serde_json::json!({ "status": "ok", "val": 2 })
    );
    let ops: Vec<&str> = events.lock().unwrap().iter().map(|(op, ..)| *op).collect();
    assert!(ops.contains(&"prefill_chunk_slot_masked_topk64"));
    assert!(!ops.contains(&"decode_one"));
    assert!(
        ops.iter()
            .filter(
                |&&op| op == "decode_one_masked_topk64" || op == "prefill_chunk_slot_masked_topk64"
            )
            .count()
            < metrics.generated.len()
    );
}

struct MockConstrainedSpecRunner {
    supported: bool,
    saw_mask: Arc<AtomicUsize>,
}

impl crate::causal_target::CustomSpecRunner<MockTarget> for MockConstrainedSpecRunner {
    fn vram_bytes(&self) -> u64 {
        0
    }
    fn supports_structured_output(&self) -> bool {
        self.supported
    }
    fn run_interruptible(
        &mut self,
        _: &mut MockTarget,
        _: &GenerateRequest,
        _: usize,
        _: &mut dyn FnMut(&[i32]) -> bool,
        _: &mut dyn FnMut() -> bool,
    ) -> Result<crate::causal_target::CustomSpecRunOutcome, EngineError> {
        panic!("unconstrained runner must not be called for constrained requests");
    }
    fn run_interruptible_constrained(
        &mut self,
        _: &mut MockTarget,
        _: &GenerateRequest,
        _: usize,
        mask: Option<xedeek_runtime::sampler::StructuredOutputMask>,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
        _: &mut dyn FnMut() -> bool,
    ) -> Result<crate::causal_target::CustomSpecRunOutcome, EngineError> {
        assert!(mask.is_some());
        self.saw_mask.fetch_add(1, Ordering::AcqRel);
        let _ = on_batch(&[0, 1, 3]);
        Ok(crate::causal_target::CustomSpecRunOutcome::Finished(
            crate::causal_target::CustomSpecOutput {
                generated: vec![0, 1, 3],
                ..Default::default()
            },
        ))
    }
}

#[test]
fn constrained_custom_speculative_routes_to_mtp_when_supported_and_blocks_unsupported() {
    let vocab = Arc::new(vec![
        b"{".to_vec(),
        b"}".to_vec(),
        b"JUNK".to_vec(),
        Vec::new(),
    ]);
    let saw_supported = Arc::new(AtomicUsize::new(0));
    let saw_supported_cl = Arc::clone(&saw_supported);
    let eng_ok = ManagedCausalEngine::spawn_with_init(move || {
        Ok((
            MockTarget::simple(),
            Some(super::causal_engine::AttachedSpec::resumable(Box::new(
                MockConstrainedSpecRunner {
                    supported: true,
                    saw_mask: saw_supported_cl,
                },
            ))),
        ))
    })
    .unwrap();
    eng_ok.set_vocab_pieces(Arc::clone(&vocab)).unwrap();
    let mut req = test_req(vec![1, 2], 4, 3);
    req.sampling.response_format = ResponseFormatMode::JsonObject;
    let (tx, _rx) = mpsc::channel(8);
    let m_ok = test_rt()
        .block_on(eng_ok.generate(req.clone(), tx, CancellationToken::new()))
        .unwrap();
    assert_eq!(
        (m_ok.generated, saw_supported.load(Ordering::Acquire)),
        (vec![0, 1, 3], 1)
    );

    // Unsupported external drafter (supports_structured_output == false) falls back to standard decode.
    let saw_blocked = Arc::new(AtomicUsize::new(0));
    let saw_blocked_cl = Arc::clone(&saw_blocked);
    let eng_no = ManagedCausalEngine::spawn_with_init(move || {
        let mut t = MockTarget::simple();
        t.prefill_logits = Some(vec![4.0, 1.0, 9.0, 0.0]);
        t.decode_script = vec![vec![0.0, 5.0, 9.0, 1.0]];
        Ok((
            t,
            Some(super::causal_engine::AttachedSpec::external(Box::new(
                MockConstrainedSpecRunner {
                    supported: false,
                    saw_mask: saw_blocked_cl,
                },
            ))),
        ))
    })
    .unwrap();
    eng_no.set_vocab_pieces(vocab).unwrap();
    let (tx2, _rx2) = mpsc::channel(8);
    let m_no = test_rt()
        .block_on(eng_no.generate(req, tx2, CancellationToken::new()))
        .unwrap();
    assert_eq!(
        (m_no.generated, saw_blocked.load(Ordering::Acquire)),
        (vec![0, 1, 3], 0)
    );
}
