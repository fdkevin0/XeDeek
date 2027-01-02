//! Unit tests for [`super::SlotPool`] scheduling, chunked prefill, speculative verification,
//! cancellation reclamation, and multimodal slot lifecycle.

use std::collections::VecDeque;

use xedeek_runtime::api::{InferenceError, MultimodalEmbedding};

use super::test_support::{make_pending_req, FakeBatchBackend};
use super::{DraftPolicy, SlotPool};

#[test]
fn slot_pool_interleaves_chunked_prefill_batches_decode_and_reclaims_cancelled() {
    let mut backend = FakeBatchBackend::new(6, 3, 2);
    let mut pool = SlotPool::new(2).with_prefill_chunk_m(2);
    let mut pending = VecDeque::new();

    let (p0, _rx0, _c0, mut r0) = make_pending_req(vec![10, 11, 12, 13], 3);
    let (p1, _rx1, _c1, mut r1) = make_pending_req(vec![100, 101], 3);
    pending.push_back(p0);
    pending.push_back(p1);

    pool.admit_from_pending(&mut backend, &mut pending);
    assert_eq!(pool.active_count(), 2);
    assert_eq!(backend.allow_l1_calls, vec![(0, false), (1, false)]);
    assert!(backend.l1_invalidations >= 2);

    let b1 = pool.step_once(&mut backend);
    assert_eq!(b1.prefill_tokens(), 2);
    assert_eq!(backend.prefill_chunks, vec![(0, 0, 2)]);
    assert_eq!(backend.decode_batches.len(), 0);

    let b2 = pool.step_once(&mut backend);
    assert_eq!((b2.prefill_tokens(), b2.decode_tokens()), (2, 1));
    assert_eq!(backend.prefill_chunks, vec![(0, 0, 2), (0, 2, 2)]);
    assert_eq!(backend.decode_batches.len(), 1);
    assert_eq!(backend.decode_batches[0].len(), 1);

    pool.step_once(&mut backend);
    assert_eq!(backend.prefill_chunks.len(), 3);
    assert_eq!(backend.decode_batches[1].len(), 2);
    assert_eq!(
        r0.try_recv().unwrap().unwrap().generated,
        vec![100, 101, 102]
    );
    assert_eq!(pool.active_count(), 1);

    pool.step_once(&mut backend);
    assert_eq!(
        r1.try_recv().unwrap().unwrap().generated,
        vec![101, 102, 103]
    );
    assert_eq!(pool.active_count(), 0);
    assert_eq!(backend.kv.free_pages(), 6);

    let (p2, _rx2, cancel, mut r2) = make_pending_req(vec![50, 51], 5);
    pending.push_back(p2);
    pool.admit_from_pending(&mut backend, &mut pending);
    pool.step_once(&mut backend);
    assert_eq!(pool.active_count(), 1);
    assert_eq!(backend.kv.free_pages(), 5);

    cancel.cancel();
    assert_eq!(pool.reap_cancelled(&mut backend), 1);
    assert_eq!(pool.active_count(), 0);
    assert_eq!(backend.kv.free_pages(), 6);
    assert!(r2.try_recv().unwrap().unwrap().cancelled);
}

#[test]
fn unified_step_batch_coexists_multi_slot_spec_decode_and_prefill_within_budget() {
    let mut backend = FakeBatchBackend::new(32, 16, 4);
    backend.slot_policies = vec![
        DraftPolicy::Neural { max_draft_k: 3 },
        DraftPolicy::Neural { max_draft_k: 2 },
        DraftPolicy::None,
        DraftPolicy::None,
    ];
    backend.drafter_wrong_after = Some(1);
    let mut pool = SlotPool::new(4).with_token_budget(16);
    let mut pending = VecDeque::new();

    let (r0, _rx0, _c0, mut rep0) = make_pending_req(vec![1, 2], 8);
    let (r1, _rx1, _c1, mut rep1) = make_pending_req(vec![3, 4], 7);
    let (r2, _rx2, _c2, mut rep2) = make_pending_req(vec![5, 6], 4);
    let (r3, _rx3, _c3, mut rep3) = make_pending_req(vec![7; 20], 2);
    pending.extend([r0, r1, r2, r3]);

    pool.admit_from_pending(&mut backend, &mut pending);
    assert_eq!(pool.active_count(), 4);
    assert_eq!(
        pool.slot_draft_policy(0),
        DraftPolicy::Neural { max_draft_k: 3 }
    );
    assert_eq!(
        pool.slot_draft_policy(1),
        DraftPolicy::Neural { max_draft_k: 2 }
    );
    assert_eq!(pool.slot_draft_policy(2), DraftPolicy::None);

    // Step 1: Slot 0 prefills (2 toks) -> emits 100 -> immediately runs SpecVerify (1+3=4 toks).
    let b1 = pool.step_once(&mut backend);
    assert!(b1.total_tokens <= b1.token_budget);
    assert_eq!((b1.prefill_tokens(), b1.spec_verify_slots()), (2, 1));

    // Step 2: Slot 1 prefills (2 toks) -> Slot 0 + Slot 1 BOTH run SpecVerify concurrently!
    let b2 = pool.step_once(&mut backend);
    assert!(b2.total_tokens <= b2.token_budget);
    assert_eq!(b2.spec_verify_slots(), 2);

    // Step 3: Slot 2 prefills (2 toks) -> Slot 0 + Slot 1 SpecVerify + Slot 2 Decode coexist!
    let b3 = pool.step_once(&mut backend);
    assert!(b3.total_tokens <= b3.token_budget);
    assert_eq!((b3.decode_tokens(), b3.spec_verify_slots()), (1, 2));

    // Step 4+: Slot 3 prefills bounded by budget alongside active slots until all complete.
    let b4 = pool.step_once(&mut backend);
    assert!(b4.total_tokens <= b4.token_budget);
    let b5 = pool.step_once(&mut backend);
    assert!(b5.total_tokens <= b5.token_budget);
    let b6 = pool.step_once(&mut backend);
    assert!(b6.total_tokens <= b6.token_budget);
    assert_eq!(pool.active_count(), 0);
    assert_eq!(backend.kv.free_pages(), 32);

    let m0 = rep0.try_recv().unwrap().unwrap();
    let m1 = rep1.try_recv().unwrap().unwrap();
    let m2 = rep2.try_recv().unwrap().unwrap();
    let m3 = rep3.try_recv().unwrap().unwrap();
    assert_eq!(m0.generated, vec![100, 101, 102, 103, 104, 105, 106, 107]);
    assert_eq!(m1.generated, vec![101, 102, 103, 104, 105, 106, 107]);
    assert_eq!(m2.generated, vec![102, 103, 104, 105]);
    assert_eq!(m3.generated, vec![103, 104]);
    assert!(m0.spec_proposed_tokens > 0 && m0.spec_accepted_tokens > 0);
    assert!(m1.spec_proposed_tokens > 0 && m1.spec_accepted_tokens > 0);
}

#[test]
fn prompt_lookup_slot_drafter_rolls_back_rejected_kv_pages_losslessly() {
    let mut backend = FakeBatchBackend::new(8, 4, 2);
    backend.slot_policies = vec![
        DraftPolicy::PromptLookup { max_draft_k: 3 },
        DraftPolicy::None,
    ];
    let mut pool = SlotPool::new(2).with_token_budget(64);
    let mut pending = VecDeque::new();

    // Repeated 8-token suffix `[1..=7, 100]` followed by `[101, 999, 103]` exercises match + rollback.
    let prompt = vec![1, 2, 3, 4, 5, 6, 7, 100, 101, 999, 103, 1, 2, 3, 4, 5, 6, 7];
    let (r0, _rx0, _c0, mut rep0) = make_pending_req(prompt, 5);
    pending.push_back(r0);
    pool.admit_from_pending(&mut backend, &mut pending);

    let b1 = pool.step_once(&mut backend);
    assert_eq!(b1.spec_verify_slots(), 1);
    let b2 = pool.step_once(&mut backend);
    let b3 = pool.step_once(&mut backend);
    assert!(b2.total_tokens <= b2.token_budget && b3.total_tokens <= b3.token_budget);
    let m0 = rep0.try_recv().unwrap().unwrap();
    assert_eq!(m0.generated, vec![100, 101, 102, 103, 104]);
    assert_eq!((m0.spec_proposed_tokens, m0.spec_accepted_tokens), (3, 1));
    assert_eq!(pool.active_count(), 0);
    assert_eq!(backend.kv.free_pages(), 8);
}

#[test]
fn slot_pool_uses_full_chunk_when_idle_and_256_when_decoding() {
    let mut backend = FakeBatchBackend::new(32, 16, 4);
    let mut pool = SlotPool::new(4).with_idle_prefill_chunk_m(512);
    let mut pending = VecDeque::new();

    let (req0, _rx0, _c0, _rep0) = make_pending_req(vec![1; 512], 5);
    pending.push_back(req0);
    pool.admit_from_pending(&mut backend, &mut pending);
    assert_eq!(pool.active_count(), 1);
    assert_eq!(backend.allow_l1_calls, vec![(0, true)]);

    pool.step_once(&mut backend);
    assert_eq!(backend.prefill_chunks, vec![(0, 0, 512)]);
    assert_eq!(backend.decode_batches, vec![vec![(0, 100, 512)]]);

    let (req1, _rx1, _c1, _rep1) = make_pending_req(vec![2; 512], 3);
    pending.push_back(req1);
    pool.admit_from_pending(&mut backend, &mut pending);
    assert_eq!(pool.active_count(), 2);
    assert!(backend.l1_invalidations >= 1);

    pool.step_once(&mut backend);
    assert_eq!(backend.prefill_chunks, vec![(0, 0, 512), (1, 0, 256)]);
    assert_eq!(
        backend.decode_batches,
        vec![vec![(0, 100, 512)], vec![(0, 101, 513)]]
    );

    pool.step_once(&mut backend);
    assert_eq!(
        backend.prefill_chunks,
        vec![(0, 0, 512), (1, 0, 256), (1, 256, 256)]
    );
    assert_eq!(
        backend.decode_batches,
        vec![
            vec![(0, 100, 512)],
            vec![(0, 101, 513)],
            vec![(0, 102, 514), (1, 101, 512)],
        ]
    );
}

#[test]
fn logprobs_and_logit_bias_wait_while_grammar_batches_concurrently() {
    let mut backend = FakeBatchBackend::new(16, 8, 2);
    backend.slot_policies = vec![
        DraftPolicy::None,
        DraftPolicy::PromptLookup { max_draft_k: 2 },
    ];
    let vocab = vec![
        b"{".to_vec(),
        b"}".to_vec(),
        b"JUNK".to_vec(),
        Vec::new(), // 3: EOS
    ];
    // Raw logit favors JUNK (2) over `{` (0), `}` (1), and EOS (3).
    backend.set_vocab(vocab, vec![2.0, 3.0, 9.0, 1.0]);
    let mut pool = SlotPool::new(2);

    let (text, _rx0, _, mut rep0) = make_pending_req(vec![1], 3);
    let (mut grammar, _rx1, _, mut rep1) = make_pending_req(vec![2], 4);
    grammar.req.eos_id = 3;
    grammar.req.sampling.response_format = xedeek_runtime::api::ResponseFormatMode::JsonObject;
    let (mut logprobs_req, _rx2, _, _rep2) = make_pending_req(vec![3], 2);
    logprobs_req.req.sampling.logprobs = Some(1);
    let (mut bias_req, _rx3, _, _rep3) = make_pending_req(vec![4], 2);
    bias_req.req.sampling.logit_bias.insert(1, 0.5);

    assert!(!grammar.requires_exclusive_slot());
    assert!(logprobs_req.requires_exclusive_slot());
    assert!(bias_req.requires_exclusive_slot());

    let mut pending = VecDeque::from([text, grammar, logprobs_req, bias_req]);
    pool.admit_from_pending(&mut backend, &mut pending);
    assert_eq!(pool.active_count(), 2);
    assert_eq!(pending.front().unwrap().req.prompt_ids, [3]);

    // Step 1: slot 0 prefills -> decodes; Step 2: slot 1 prefills `{` -> mixed batch decode!
    pool.step_once(&mut backend);
    pool.step_once(&mut backend);
    pool.step_once(&mut backend);
    assert_eq!(pool.active_count(), 0);
    assert_eq!(backend.verify_calls.len(), 0);
    assert_ne!(backend.masked_batches.len(), 0);
    // First mixed batch has slot 0 unconstrained (all-1s) and slot 1 constrained (bitmask for `}`).
    assert_eq!(backend.masked_batches[0].0, 1);
    assert_eq!(backend.masked_batches[0].1[0], u32::MAX);
    assert_eq!(
        rep0.try_recv().unwrap().unwrap().generated,
        vec![100, 101, 102]
    );
    assert_eq!(rep1.try_recv().unwrap().unwrap().generated, vec![0, 1, 3]);
}

#[test]
fn admit_from_pending_batches_concurrent_multimodal_slots_and_clears_independently() {
    let mut backend = FakeBatchBackend::new(16, 8, 4);
    let mut pool = SlotPool::new(4).with_prefill_chunk_m(8);
    let mut pending = VecDeque::new();

    let mk_mm = |offset: usize, hash: u8| MultimodalEmbedding {
        token_offset: offset,
        grid_thw: [1, 2, 2],
        content_hash: [hash; 16],
        payload: xedeek_runtime::api::MultimodalPayload::Encoded(std::sync::Arc::from([0u16; 4])),
    };

    let (mut mm0, _rx0, _c0, mut rep0) = make_pending_req(vec![10, 11, 12, 13], 2);
    mm0.req.multimodal_inputs.push(mk_mm(1, 0x11));
    let (mut mm1, _rx1, _c1, mut rep1) = make_pending_req(vec![20, 21, 22, 23], 3);
    mm1.req.multimodal_inputs.push(mk_mm(2, 0x22));
    let (text2, _rx2, _c2, mut rep2) = make_pending_req(vec![30, 31], 2);
    pending.push_back(mm0);
    pending.push_back(mm1);
    pending.push_back(text2);

    pool.admit_from_pending(&mut backend, &mut pending);
    assert_eq!((pool.active_count(), pending.len()), (3, 0));
    assert_eq!(
        backend.active_multimodal,
        vec![Some(1), Some(1), None, None]
    );

    // Step 1: prefill slot 0 + decode slot 0 (reaches max_gen=2 -> finishes & clears slot 0 only).
    pool.step_once(&mut backend);
    assert_eq!(rep0.try_recv().unwrap().unwrap().generated, vec![100, 101]);
    assert_eq!(backend.active_multimodal, vec![None, Some(1), None, None]);

    // Step 2: prefill slot 1 + decode slot 1 (2/3 tokens).
    pool.step_once(&mut backend);
    assert_eq!(backend.active_multimodal, vec![None, Some(1), None, None]);

    // Step 3: prefill slot 2 + batched decode slots 1 and 2 (both finish & clear).
    pool.step_once(&mut backend);
    assert_eq!(
        rep1.try_recv().unwrap().unwrap().generated,
        vec![101, 102, 103]
    );
    assert_eq!(rep2.try_recv().unwrap().unwrap().generated, vec![102, 103]);
    assert_eq!(pool.active_count(), 0);
    assert_eq!(backend.active_multimodal, vec![None, None, None, None]);

    // CachedPrefixSkip without restored prefix fails cleanly with MultimodalPrefixEvicted.
    let (mut skip_req, _rx3, _c3, mut rep3) = make_pending_req(vec![40, 41, 42], 2);
    skip_req.req.multimodal_inputs.push(MultimodalEmbedding {
        token_offset: 1,
        grid_thw: [1, 2, 2],
        content_hash: [0x33; 16],
        payload: xedeek_runtime::api::MultimodalPayload::CachedPrefixSkip,
    });
    pending.push_back(skip_req);
    pool.admit_from_pending(&mut backend, &mut pending);
    assert_eq!(pool.active_count(), 0);
    assert!(matches!(
        rep3.try_recv().unwrap(),
        Err(InferenceError::MultimodalPrefixEvicted {
            required: 2,
            actual: 0
        })
    ));
}

#[test]
fn slot_pool_standalone_jump_forward_ingests_forced_span_in_single_chunk() {
    let mut backend = FakeBatchBackend::new(32, 16, 2);
    let vocab = vec![
        b"{".to_vec(),
        b"}".to_vec(),
        b"\"k\"".to_vec(),
        b":".to_vec(),
        b"\"v\"".to_vec(),
        b",\"n\":".to_vec(),
        b"1".to_vec(),
        b"2".to_vec(),
        b"JUNK".to_vec(),
        Vec::new(), // 9: EOS
    ];
    backend.set_vocab(
        vocab.clone(),
        vec![3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 4.0, 5.0, 9.0, 0.5],
    );
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "k": { "type": "string", "enum": ["v"] },
            "n": { "type": "integer", "enum": [1, 2] }
        },
        "required": ["k", "n"],
        "additionalProperties": false
    });
    let mut pool = SlotPool::new(2);
    let (mut req, _rx, _, mut rep) = make_pending_req(vec![1, 2], 16);
    req.req.eos_id = 9;
    req.req.sampling.response_format = xedeek_runtime::api::ResponseFormatMode::JsonSchema(schema);
    let mut pending = VecDeque::from([req]);
    pool.admit_from_pending(&mut backend, &mut pending);

    // Step 1: prefill emits `{`, then Step 2 jumps forward across `"k":"v","n":` and samples `2`!
    pool.step_once(&mut backend);
    pool.step_once(&mut backend);
    pool.step_once(&mut backend);
    assert_eq!(pool.active_count(), 0);
    assert_ne!(backend.masked_prefill_chunks.len(), 0);
    assert!(backend.masked_prefill_chunks[0].2 >= 4);
    let metrics = rep.try_recv().unwrap().unwrap();
    let bytes: Vec<u8> = metrics
        .generated
        .iter()
        .copied()
        .filter(|&id| id != 9)
        .flat_map(|id| vocab[id as usize].iter().copied())
        .collect();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&bytes).unwrap(),
        serde_json::json!({ "k": "v", "n": 2 })
    );
}

fn step_until_idle(pool: &mut SlotPool<()>, backend: &mut FakeBatchBackend, max_steps: usize) {
    for _ in 0..max_steps {
        if pool.active_count() == 0 {
            break;
        }
        pool.step_once(backend);
        backend.radix.check_invariants(&backend.kv).unwrap();
    }
}

fn mk_mm_embed(offset: usize, hash: u8) -> MultimodalEmbedding {
    MultimodalEmbedding {
        token_offset: offset,
        grid_thw: [1, 2, 2],
        content_hash: [hash; 16],
        payload: xedeek_runtime::api::MultimodalPayload::Encoded(std::sync::Arc::from([0u16; 4])),
    }
}

#[test]
fn slot_pool_radix_zero_copy_shares_concurrent_prefix_and_cows_divergent_tail() {
    // 6 physical pages total: cannot hold 2 independent 175-token (3-page) slots + radix without sharing.
    let mut backend = FakeBatchBackend::new(6, 4, 2);
    backend.enable_radix_sharing(false);
    let mut pool = SlotPool::new(2).with_idle_prefill_chunk_m(256);
    let mut pending = VecDeque::new();

    let shared: Vec<i32> = (1..=150).collect(); // 2 full pages (128) + 22 partial tail tokens.
    let p0_toks = [shared.as_slice(), &(201..=220).collect::<Vec<_>>()].concat();
    let p1_toks = [shared.as_slice(), &(301..=325).collect::<Vec<_>>()].concat();
    let (r0, _rx0, _c0, mut rep0) = make_pending_req(p0_toks.clone(), 4);
    let (r1, _rx1, _c1, mut rep1) = make_pending_req(p1_toks.clone(), 4);
    pending.extend([r0, r1]);

    pool.admit_from_pending(&mut backend, &mut pending);
    assert_eq!(pool.active_count(), 2);

    // Step 1: Slot 0 prefills [0..150) (peer-LCP split) and saves Radix checkpoint (2 full + 1 tail).
    pool.step_once(&mut backend);
    // Step 2: Slot 0 finishes [150..170) -> triggers single-page COW on page 2, enters decode.
    pool.step_once(&mut backend);
    // Step 3: Slot 1 zero-copy shares [0..150) from Radix, COWs ONLY tail page 2 for [150..175).
    pool.step_once(&mut backend);

    let pt0 = backend.kv.page_table(0).to_vec();
    let pt1 = backend.kv.page_table(1).to_vec();
    // Full prefix pages 0 and 1 are identical physical IDs (refcount >= 3: slot0 + slot1 + radix).
    assert_eq!(&pt0[..2], &pt1[..2]);
    assert_ne!(pt0[2], pt1[2]);
    assert!(backend.kv.page_refcount(pt0[0]) >= 3);
    assert!(backend.kv.page_refcount(pt0[1]) >= 3);
    assert!(backend.kv.stats().cow_forks >= 2);
    assert_eq!(backend.radix_hits, vec![(1, 150)]);
    // Both slots' materialized KV prefix tokens match their divergent prompts 100% cleanly.
    assert_eq!(
        &backend.materialize_slot_kv_tokens(0)[..p0_toks.len()],
        p0_toks.as_slice()
    );
    assert_eq!(
        &backend.materialize_slot_kv_tokens(1)[..p1_toks.len()],
        p1_toks.as_slice()
    );
    backend.radix.check_invariants(&backend.kv).unwrap();

    step_until_idle(&mut pool, &mut backend, 16);
    assert_eq!(pool.active_count(), 0);
    let m0 = rep0.try_recv().unwrap().unwrap();
    let m1 = rep1.try_recv().unwrap().unwrap();
    assert_eq!(
        (m0.cached_tokens, m1.cached_tokens, m1.cache_tier),
        (0, 150, 1)
    );
    assert_eq!(m0.generated, vec![100, 101, 102, 103]);
    assert_eq!(m1.generated, vec![101, 102, 103, 104]);

    let _ = backend.radix.clear(&mut backend.kv);
    assert_eq!(backend.kv.free_pages(), 6);
    backend.radix.check_invariants(&backend.kv).unwrap();
}

#[test]
fn slot_pool_radix_early_cancellation_and_l1_eviction_vs_active_slot_pin() {
    let mut backend = FakeBatchBackend::new(8, 4, 2);
    backend.enable_radix_sharing(false);
    let mut pool = SlotPool::new(2).with_idle_prefill_chunk_m(256);
    let mut pending = VecDeque::new();

    let shared: Vec<i32> = (10..138).collect(); // 128 tokens (2 full pages).
    let p0_toks = [shared.as_slice(), &(401..=410).collect::<Vec<_>>()].concat();
    let p1_toks = [shared.as_slice(), &(501..=510).collect::<Vec<_>>()].concat();
    let (r0, _rx0, cancel0, mut rep0) = make_pending_req(p0_toks, 6);
    let (r1, _rx1, _c1, mut rep1) = make_pending_req(p1_toks.clone(), 5);
    pending.extend([r0, r1]);

    pool.admit_from_pending(&mut backend, &mut pending);
    pool.step_once(&mut backend);
    pool.step_once(&mut backend);
    pool.step_once(&mut backend);
    let shared_p0 = backend.kv.page_table(1)[0];
    let shared_p1 = backend.kv.page_table(1)[1];
    assert_eq!(
        (
            backend.kv.page_refcount(shared_p0),
            backend.kv.page_refcount(shared_p1),
        ),
        (3, 3)
    );

    // Cancel slot 0 early: releases slot 0's refs only; slot 1 keeps valid shared pages.
    cancel0.cancel();
    assert_eq!(pool.reap_cancelled(&mut backend), 1);
    assert!(rep0.try_recv().unwrap().unwrap().cancelled);
    assert_eq!(
        (
            backend.kv.page_refcount(shared_p0),
            backend.kv.page_refcount(shared_p1),
        ),
        (2, 2)
    );

    // Evict all L1 Radix entries while slot 1 is STILL active:
    // unpinned tail checkpoints free immediately, while active-slot-pinned shared pages stay alive!
    let (evicted, freed) = backend.radix.evict_lru_entries(&mut backend.kv, 16);
    assert_eq!((evicted, freed), (4, 2));
    assert_eq!(
        (
            backend.kv.page_refcount(shared_p0),
            backend.kv.page_refcount(shared_p1),
        ),
        (1, 1)
    );
    assert_eq!(
        &backend.materialize_slot_kv_tokens(1)[..p1_toks.len()],
        p1_toks.as_slice()
    );

    // Finish slot 1: slot 1's exclusive tail page frees immediately; clearing Radix frees all remaining.
    step_until_idle(&mut pool, &mut backend, 16);
    let m1 = rep1.try_recv().unwrap().unwrap();
    assert_eq!(m1.generated, vec![101, 102, 103, 104, 105]);
    assert_eq!(backend.kv.free_pages() + backend.radix.cached_pages(), 8);
    assert_eq!(backend.kv.shared_pages(), 0);
    let _ = backend.radix.clear(&mut backend.kv);
    assert_eq!((backend.kv.free_pages(), backend.kv.shared_pages()), (8, 0));
    backend.radix.check_invariants(&backend.kv).unwrap();
}

#[test]
fn slot_pool_radix_hybrid_recurrent_isolation_and_multimodal_no_collision() {
    let mut backend = FakeBatchBackend::new(12, 6, 3);
    backend.enable_radix_sharing(true);
    let mut pool = SlotPool::new(3).with_idle_prefill_chunk_m(256);
    let mut pending = VecDeque::new();

    let shared: Vec<i32> = (1..=150).collect();
    let p0_toks = [shared.as_slice(), &(601..=615).collect::<Vec<_>>()].concat();
    let p1_toks = [shared.as_slice(), &(701..=715).collect::<Vec<_>>()].concat();
    let p2_toks = [shared.as_slice(), &(801..=815).collect::<Vec<_>>()].concat();

    let (mut r0, _rx0, _c0, mut rep0) = make_pending_req(p0_toks.clone(), 4);
    r0.req.multimodal_inputs.push(mk_mm_embed(4, 0xAA));
    let (mut r1, _rx1, _c1, mut rep1) = make_pending_req(p1_toks.clone(), 4);
    r1.req.multimodal_inputs.push(mk_mm_embed(4, 0xAA));
    // Identical tokens and image resolution, DIFFERENT image hash -> MUST NOT share KV!
    let (mut r2, _rx2, _c2, mut rep2) = make_pending_req(p2_toks.clone(), 4);
    r2.req.multimodal_inputs.push(mk_mm_embed(4, 0xBB));
    pending.extend([r0, r1, r2]);

    pool.admit_from_pending(&mut backend, &mut pending);
    assert_eq!(pool.active_count(), 3);
    step_until_idle(&mut pool, &mut backend, 24);

    let m0 = rep0.try_recv().unwrap().unwrap();
    let m1 = rep1.try_recv().unwrap().unwrap();
    let m2 = rep2.try_recv().unwrap().unwrap();
    assert_eq!(
        (m0.cached_tokens, m1.cached_tokens, m2.cached_tokens),
        (0, 150, 0)
    );
    assert_eq!((m1.cache_tier, m2.cache_tier), (1, 0));
    assert_eq!(backend.radix.stats().zero_copy_hits, 1);

    let _ = backend.radix.clear(&mut backend.kv);
    assert_eq!(backend.kv.free_pages(), 12);
    backend.radix.check_invariants(&backend.kv).unwrap();
}
