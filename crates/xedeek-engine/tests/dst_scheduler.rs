//! Lightweight 64-bit seed Deterministic Simulation Test (DST) driving the real unified
//! token-budget scheduler (`SlotPool` + `StepBatch`), `MultiSlotPagePool`, `StateArena`,
//! `ColdBlockStore`, and `RewindKeepConfig` prefix-hash invariants.

use std::collections::{BTreeMap, HashSet, VecDeque};

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use tempfile::TempDir;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_core::fnv1a_64;
use xedeek_engine::kv::cold_store::{
    ColdBlockKey, ColdBlockStore, ColdPageGeometry, PreIoReadPlan,
};
use xedeek_engine::kv::{MultiSlotPagePool, KV_PAGE_TOKENS};
use xedeek_engine::scheduler::{
    finish_pending, BatchSlotBackend, DecodeBatchItem, DraftPolicy, DraftProposal, PendingRequest,
    PromptLookupSlotDrafter, SlotDrafter, SlotPool,
};
use xedeek_engine::state::{RingGeom, RollbackKind, StateArena, StateKind, StateLayout};
use xedeek_engine::{EngineError, PrefixRestore, RewindKeepConfig};
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceError, MultimodalSpanKey, PromptCachePlan, TokenBatch,
};
use xedeek_runtime::sampler::{SamplingParams, TokenSampler};

const MAX_SLOTS: usize = 4;
const TOTAL_PAGES: usize = 24;
const PER_SLOT_PAGES: usize = 10;
const TOPK: usize = 64;

fn ok(cond: bool, seed: u64, step: usize, msg: &str) {
    assert!(
        cond,
        "DST fail (seed = 0x{seed:016x}, step = {step}): {msg}"
    );
}

fn oracle_next(prev: i32, pos: usize) -> i32 {
    let mut b = [0u8; 12];
    b[..4].copy_from_slice(&prev.to_le_bytes());
    b[4..12].copy_from_slice(&(pos as u64).to_le_bytes());
    ((fnv1a_64(&b) % 4096) as i32) + 1
}

fn oracle_seq(prompt: &[i32], count: usize) -> Vec<i32> {
    let mut tok = oracle_next(prompt[prompt.len() - 1], prompt.len() - 1);
    (0..count)
        .map(|s| {
            if s > 0 {
                tok = oracle_next(tok, prompt.len() + s - 1);
            }
            tok
        })
        .collect()
}

fn prefix_hash(tokens: &[i32]) -> u64 {
    let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    fnv1a_64(&bytes)
}

fn mix(acc: u64, val: u64) -> u64 {
    acc.wrapping_mul(0x100_0000_01B3).wrapping_add(val)
}

struct DstNeuralDrafter {
    max_k: usize,
    rng: ChaCha8Rng,
    reject_pct: u8,
}

impl SlotDrafter for DstNeuralDrafter {
    fn policy(&self) -> DraftPolicy {
        DraftPolicy::Neural {
            max_draft_k: self.max_k,
        }
    }

    fn propose(
        &mut self,
        _: usize,
        cur_tok: i32,
        pos: usize,
        max_k: usize,
        _: &[i32],
        _: Option<&mut TokenSampler>,
    ) -> Result<Option<DraftProposal>, EngineError> {
        let k = self.max_k.min(max_k);
        if k == 0 {
            return Ok(None);
        }
        let roll: u8 = self.rng.random_range(0..100);
        let acc = if roll < self.reject_pct {
            0
        } else if roll < self.reject_pct.saturating_add(35) {
            self.rng.random_range(0..k)
        } else {
            k
        };
        let mut tokens = Vec::with_capacity(1 + k);
        let mut prev = cur_tok;
        tokens.push(cur_tok);
        for step in 0..k {
            let truth = oracle_next(prev, pos + step);
            prev = if step < acc {
                truth
            } else {
                truth + 10_000 + step as i32
            };
            tokens.push(prev);
        }
        Ok(Some(DraftProposal {
            tokens,
            draft_dists: Vec::new(),
            used_lookup: false,
        }))
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct DstSummary {
    /// `[completed, cancelled]`
    reqs: [usize; 2],
    /// `[max_slots, coexistent_spec_steps, rewinds]`
    sched: [usize; 3],
    /// `[verify_rounds, accepted, rejected, kv_rollbacks]`
    spec: [usize; 4],
    /// `[cold_w_ok, cold_w_err, cold_r_ok, cold_r_err]`
    cold: [usize; 4],
    digest: u64,
}

struct DstBackend {
    seed: u64,
    kv: MultiSlotPagePool,
    arena: StateArena,
    layout: StateLayout,
    cold: ColdBlockStore,
    _dir: TempDir,
    cold_map: BTreeMap<u32, (ColdBlockKey, Vec<u8>, bool)>,
    next_cold: u32,
    l1: (Vec<i32>, Vec<u64>),
    slot_toks: Vec<Vec<i32>>,
    policies: VecDeque<DraftPolicy>,
    d_seed: u64,
    reject_pct: u8,
    st: DstSummary,
}

impl DstBackend {
    fn new(seed: u64, reject_pct: u8) -> Self {
        let kv = MultiSlotPagePool::new(TOTAL_PAGES, PER_SLOT_PAGES, MAX_SLOTS).unwrap();
        let mut layout = StateLayout::new(PER_SLOT_PAGES * KV_PAGE_TOKENS, MAX_SLOTS).unwrap();
        let paged = StateKind::AppendOnlyPaged {
            page_tokens: KV_PAGE_TOKENS,
            bytes_per_tok: 256,
            ring_cap: None,
            window: None,
            token_bias: 0,
        };
        let ring = StateKind::RecurrentFixed {
            byte_len: 1024,
            ring: Some(RingGeom {
                slots: 128,
                taps: 4,
            }),
            rollback: RollbackKind::RingCursor,
        };
        layout.push("kv.paged", paged, true, Some(0));
        layout.push("sconv.ring", ring, true, Some(0));
        let arena = layout.materialize_synthetic(0x1000_0000).unwrap();
        let dir = TempDir::new().unwrap();
        let geom = ColdPageGeometry::RawQuad {
            plane_bytes: [64; 4],
        };
        let cold = ColdBlockStore::new_temp(dir.path(), geom, 1024).unwrap();
        Self {
            seed,
            kv,
            arena,
            layout,
            cold,
            _dir: dir,
            cold_map: BTreeMap::new(),
            next_cold: 0,
            l1: (Vec::new(), Vec::new()),
            slot_toks: vec![Vec::new(); MAX_SLOTS],
            policies: VecDeque::new(),
            d_seed: seed ^ 0xA5A5_5A5A_1234_5678,
            reject_pct,
            st: DstSummary {
                digest: seed,
                ..Default::default()
            },
        }
    }

    fn exercise_cold(&mut self, write: bool, fault_roll: u8, step: usize) {
        if write {
            let pid = self.next_cold;
            self.next_cold = pid.wrapping_add(1);
            if fault_roll < 2 {
                self.st.cold[1] += 1;
                return;
            }
            let key = ColdBlockKey::new(0, 0, pid);
            let base = (u64::from(pid) << 16) ^ self.seed ^ (step as u64);
            let payload: Vec<u8> = (0..32u64)
                .flat_map(|i| base.wrapping_add(i.wrapping_mul(0x9E37_79B9)).to_le_bytes())
                .collect();
            let wrote = self.cold.write_pages(&[(key, payload.as_slice())]).is_ok();
            ok(wrote, self.seed, step, "cold write");
            self.st.cold[0] += 1;
            let corrupt = fault_roll < 4;
            if corrupt {
                let p = self.cold.block_path(key);
                let mut raw = std::fs::read(&p).unwrap();
                raw[40] ^= 0xFF;
                std::fs::write(&p, &raw).unwrap();
            }
            self.cold_map.insert(pid, (key, payload, corrupt));
            if self.cold_map.len() > 24 {
                if let Some((_, (k, _, _))) = self.cold_map.pop_first() {
                    self.cold.remove_block(k);
                }
            }
            return;
        }
        let Some((_, (key, expected, corrupt))) = self.cold_map.pop_first() else {
            return;
        };
        let reqs = [
            self.cold.make_request(0, key),
            self.cold.make_request(1, key),
        ];
        let plan = PreIoReadPlan::build(&reqs, |_| false);
        ok(plan.dedup_saved == 1, self.seed, step, "PreIoReadPlan");
        if let Ok(data) = self.cold.fetch_plan(&plan) {
            ok(!corrupt && data[0] == expected, self.seed, step, "cksum");
            self.st.cold[2] += 1;
        } else {
            ok(corrupt, self.seed, step, "healthy cold read failed");
            self.st.cold[3] += 1;
        }
        self.cold.remove_block(key);
    }

    fn check_invariants<G>(&self, pool: &SlotPool<G>, step: usize) {
        let (mut used, mut seen) = (0usize, HashSet::new());
        for s in 0..MAX_SLOTS {
            let (pt, toks) = (self.kv.page_table(s), self.kv.allocated_tokens(s));
            if !pool.is_slot_active(s) {
                let idle = pt.is_empty()
                    && toks == 0
                    && self.arena.slot_draft_policy(s) == DraftPolicy::None;
                ok(idle, self.seed, step, "dangling KV or DraftPolicy");
                continue;
            }
            let eq_p = pt.len() == toks.div_ceil(KV_PAGE_TOKENS);
            ok(eq_p, self.seed, step, "page count");
            for &p in pt {
                let good = p >= 0 && (p as usize) < TOTAL_PAGES && seen.insert(p);
                ok(good, self.seed, step, "invalid/aliased physical page");
            }
            let sl = self.arena.slice(0, s).is_some_and(|sl| !sl.is_null());
            ok(sl, self.seed, step, "null StateArena slice");
            used += pt.len();
        }
        let conserved = self.kv.free_pages() + used == TOTAL_PAGES;
        ok(conserved, self.seed, step, "KV page leak");
    }
}

impl BatchSlotBackend for DstBackend {
    fn max_ctx(&self) -> usize {
        PER_SLOT_PAGES * KV_PAGE_TOKENS
    }
    fn can_fit_slot(&self, slot: usize, n: usize) -> bool {
        self.kv.can_fit_tokens(slot, n)
    }
    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.kv.reset_slot(slot);
        self.arena.clear_slot_draft_policy(slot);
        if slot == 0 && self.slot_toks[0].len() >= 16 {
            let toks = self.slot_toks[0].clone();
            let hashes = (0..=toks.len()).map(|n| prefix_hash(&toks[..n])).collect();
            self.l1 = (toks, hashes);
        }
        self.slot_toks[slot].clear();
        Ok(())
    }
    fn attach_slot_drafter(
        &mut self,
        slot: usize,
        _: &GenerateRequest,
    ) -> Option<Box<dyn SlotDrafter>> {
        let pol = self.policies.pop_front().unwrap_or(DraftPolicy::None);
        self.arena.set_slot_draft_policy(slot, pol).unwrap();
        match pol {
            DraftPolicy::None => None,
            DraftPolicy::PromptLookup { max_draft_k } => {
                Some(Box::new(PromptLookupSlotDrafter::new(max_draft_k)))
            }
            DraftPolicy::Neural { max_draft_k } => {
                let ds = self.d_seed;
                self.d_seed = ds.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let rng = ChaCha8Rng::seed_from_u64(ds);
                let reject_pct = self.reject_pct;
                Some(Box::new(DstNeuralDrafter {
                    max_k: max_draft_k,
                    rng,
                    reject_pct,
                }))
            }
        }
    }
    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt: &[i32],
        _: &[MultimodalSpanKey],
        _: bool,
        allow_l1: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.kv.reset_slot(slot);
        self.slot_toks[slot].clear();
        if !allow_l1 || slot != 0 || self.l1.0.len() < 16 {
            return Ok(PrefixRestore::default());
        }
        let lcp = self
            .l1
            .0
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let (hw, keep) = (self.l1.0.len(), lcp.min(prompt.len().saturating_sub(1)));
        let cfg = RewindKeepConfig {
            min_keep_tokens: 16,
            max_discard_tokens: 96,
            min_keep_ratio: 0.50,
        };
        let restored = if lcp == hw && lcp < prompt.len() {
            self.kv.ensure_tokens(slot, lcp)?;
            lcp
        } else if cfg.allows_state_rewind(&self.layout, hw, keep) {
            self.kv.ensure_tokens(slot, hw)?;
            self.kv.truncate_to_tokens(slot, keep);
            keep
        } else {
            return Ok(PrefixRestore::default());
        };
        self.slot_toks[slot].extend_from_slice(&prompt[..restored]);
        let eq = prefix_hash(&self.slot_toks[slot]) == self.l1.1[restored];
        ok(eq, self.seed, restored, "prefix hash mismatch");
        self.st.sched[2] += 1;
        Ok(PrefixRestore {
            cache_tier: 1,
            cached_tokens: restored,
            ..Default::default()
        })
    }
    fn save_prefix_checkpoint_slot(
        &mut self,
        _: usize,
        _: &[i32],
        _: &[MultimodalSpanKey],
        _: Option<i32>,
        _: &PromptCachePlan,
    ) -> Result<(), EngineError> {
        Ok(())
    }
    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos: usize,
        _: bool,
        _: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.kv.ensure_tokens(slot, pos + toks.len())?;
        self.slot_toks[slot].extend_from_slice(toks);
        let p = &self.slot_toks[slot];
        Ok((oracle_next(p[p.len() - 1], p.len() - 1), None))
    }
    fn decode_batch_slots(
        &mut self,
        inputs: &[DecodeBatchItem],
        vals: &mut [f32],
        ids: &mut [i32],
    ) -> Result<(), EngineError> {
        for (bi, inp) in inputs.iter().enumerate() {
            self.kv.ensure_tokens(inp.slot_id, inp.pos + 1)?;
            self.slot_toks[inp.slot_id].push(inp.tok_id);
            (vals[bi * TOPK], ids[bi * TOPK]) = (10.0, oracle_next(inp.tok_id, inp.pos));
        }
        Ok(())
    }
    fn verify_slot_spec(
        &mut self,
        slot: usize,
        tokens: &[i32],
        pos: usize,
        _: bool,
        vals: &mut [f32],
        ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.kv.ensure_tokens(slot, pos + tokens.len())?;
        for (i, &tok) in tokens.iter().enumerate() {
            (vals[i * TOPK], ids[i * TOPK]) = (10.0, oracle_next(tok, pos + i));
        }
        self.st.spec[0] += 1;
        Ok(())
    }
    fn commit_slot_spec(
        &mut self,
        slot: usize,
        pos_before: usize,
        emitted: &[i32],
        k: usize,
        _: bool,
    ) -> Result<(), EngineError> {
        let acc = emitted.len().saturating_sub(1).min(k);
        self.st.spec[1] += acc;
        self.st.spec[2] += k.saturating_sub(acc);
        let new_len = pos_before + emitted.len();
        self.st.spec[3] += usize::from(self.kv.allocated_tokens(slot) > new_len);
        self.kv.truncate_to_tokens(slot, new_len);
        self.slot_toks[slot].truncate(pos_before);
        self.slot_toks[slot].extend_from_slice(emitted);
        Ok(())
    }
    fn invalidate_l1(&mut self) {
        self.l1.0.clear();
        self.l1.1.clear();
    }
}

type Tracked = (
    Vec<i32>,
    CancellationToken,
    mpsc::Receiver<TokenBatch>,
    oneshot::Receiver<Result<GenMetrics, InferenceError>>,
);

fn build_prompt(rng: &mut ChaCha8Rng, shared: &[i32], rw: bool) -> Vec<i32> {
    if rw {
        let mut p = shared[..rng.random_range(56..=shared.len())].to_vec();
        p.extend((0..rng.random_range(8..=20)).map(|_| rng.random_range(1..2048)));
        p
    } else if rng.random_range(0..100) < 40 {
        let pat: Vec<i32> = (0..12).map(|_| rng.random_range(1..64)).collect();
        pat.into_iter()
            .cycle()
            .take(rng.random_range(24..=64))
            .collect()
    } else {
        (0..rng.random_range(16..=220))
            .map(|_| rng.random_range(1..2048))
            .collect()
    }
}

fn enqueue_req(
    rng: &mut ChaCha8Rng,
    shared: &[i32],
    rw: bool,
    b: &mut DstBackend,
    pend: &mut VecDeque<PendingRequest<()>>,
    tr: &mut Vec<Tracked>,
) {
    let prompt = build_prompt(rng, shared, rw);
    let k = rng.random_range(1..=4);
    let pol = [
        DraftPolicy::None,
        DraftPolicy::PromptLookup { max_draft_k: k },
        DraftPolicy::Neural { max_draft_k: k },
        DraftPolicy::Neural { max_draft_k: k },
    ][rng.random_range(0..4)];
    let (tx, rx) = mpsc::channel(64);
    let (rtx, rrx) = oneshot::channel();
    let cancel = CancellationToken::new();
    let req = GenerateRequest {
        prompt_ids: prompt.clone(),
        max_tokens: rng.random_range(if rw { 3..=6 } else { 4..=28 }),
        eos_id: -1,
        stop_token_ids: Vec::new(),
        sampling: SamplingParams::greedy(),
        cache_plan: PromptCachePlan::default(),
        multimodal_inputs: Vec::new(),
    };
    b.policies.push_back(pol);
    pend.push_back(PendingRequest {
        req,
        tx,
        cancel: cancel.clone(),
        reply: rtx,
        guard: (),
    });
    tr.push((prompt, cancel, rx, rrx));
}

fn drain_replies(seed: u64, step: usize, tr: &mut Vec<Tracked>, st: &mut DstSummary) {
    let mut i = 0;
    while i < tr.len() {
        match tr[i].3.try_recv() {
            Ok(Ok(m)) => {
                let (prompt, ..) = tr.swap_remove(i);
                if m.cancelled {
                    st.reqs[1] += 1;
                } else {
                    let eq = m.generated == oracle_seq(&prompt, m.generated.len());
                    ok(eq, seed, step, "lossless token mismatch");
                    st.reqs[0] += 1;
                }
                st.digest = mix(st.digest, prefix_hash(&m.generated));
            }
            Ok(Err(_)) => ok(false, seed, step, "unexpected request error"),
            Err(oneshot::error::TryRecvError::Empty) => i += 1,
            Err(oneshot::error::TryRecvError::Closed) => ok(false, seed, step, "dropped reply"),
        }
    }
}

fn run_dst_seed(seed: u64, steps: usize, budget: usize, reject_pct: u8) -> DstSummary {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut b = DstBackend::new(seed, reject_pct);
    let mut pool = SlotPool::new(MAX_SLOTS)
        .with_idle_prefill_chunk_m(128)
        .with_prefill_chunk_m(64)
        .with_token_budget(budget);
    let (mut pend, mut tr) = (VecDeque::new(), Vec::new());
    let shared: Vec<i32> = (0..80).map(|_| rng.random_range(1..2048)).collect();

    for step in 0..steps {
        let quiet = step % 140 >= 100;
        if quiet && pool.active_count() == 0 && pend.is_empty() {
            enqueue_req(&mut rng, &shared, true, &mut b, &mut pend, &mut tr);
        } else if !quiet && rng.random_range(0..100) < 45 && pend.len() < 6 {
            for _ in 0..rng.random_range(1..=3) {
                enqueue_req(&mut rng, &shared, false, &mut b, &mut pend, &mut tr);
            }
        }
        if !quiet && !tr.is_empty() && rng.random_range(0..100) < 6 {
            tr[rng.random_range(0..tr.len())].1.cancel();
        }
        pool.admit_from_pending(&mut b, &mut pend);
        b.st.sched[0] = b.st.sched[0].max(pool.active_count());
        let batch = pool.step_once(&mut b);
        let within = batch.total_tokens <= batch.token_budget;
        ok(within, seed, step, "StepBatch exceeded token budget");
        b.st.sched[1] += usize::from(pool.active_count() > 1 && batch.spec_verify_slots() >= 1);
        b.st.digest = mix(b.st.digest, batch.total_tokens as u64);
        if step % 23 == 0 || b.kv.free_pages() <= 6 {
            b.exercise_cold(true, rng.random_range(0..10), step);
        }
        if step % 29 == 0 {
            b.exercise_cold(false, 0, step);
        }
        b.check_invariants(&pool, step);
        drain_replies(seed, step, &mut tr, &mut b.st);
    }

    pool.cancel_all(&mut b);
    for item in pend {
        let cancelled = GenMetrics {
            cancelled: true,
            ..Default::default()
        };
        finish_pending(item, Ok(cancelled));
    }
    drain_replies(seed, steps, &mut tr, &mut b.st);
    let empty = pool.active_count() == 0 && tr.is_empty();
    ok(empty, seed, steps, "drain leak");
    b.check_invariants(&pool, steps);
    b.st
}

fn assert_seed_coverage(seed: u64, steps: usize) -> DstSummary {
    let s = run_dst_seed(seed, steps, 256, 40);
    let cov = s.reqs.iter().all(|&c| c > 0)
        && s.sched[0] >= 2
        && s.sched[1] > 0
        && s.sched[2] > 0
        && s.spec.iter().all(|&c| c > 0)
        && s.cold[0] > 0
        && s.cold[2] > 0
        && s.cold[3] > 0;
    assert!(cov, "seed = 0x{seed:016x}: incomplete DST coverage: {s:?}");
    s
}

#[test]
fn dst_scheduler_multi_seed_invariants() {
    let s1 = assert_seed_coverage(0xD570_0001_0000_0001, 1_500);
    let s2 = assert_seed_coverage(0xD570_0002_CAFE_BABE, 1_500);
    let s3 = assert_seed_coverage(0xD570_0003_DEAD_BEEF, 1_500);
    assert!(s1.cold[1] + s2.cold[1] + s3.cold[1] > 0);
}

#[test]
fn dst_scheduler_seed_reproducibility() {
    let a = run_dst_seed(0xD570_0004_1234_5678, 800, 128, 55);
    let b = run_dst_seed(0xD570_0004_1234_5678, 800, 128, 55);
    assert_eq!(a, b);
    assert!(a.spec[2] > 0 && a.sched[1] > 0 && a.sched[2] > 0);
}

#[test]
fn dst_scheduler_concurrent_b4_spec_coexistence() {
    let s = run_dst_seed(0xD570_0005_B4B4_0004, 1_200, 512, 60);
    assert_eq!(s.sched[0], MAX_SLOTS);
    assert!(s.sched[1] > 50 && s.spec[2] > 50 && s.spec[1] > 0 && s.spec[3] > 0);
}
