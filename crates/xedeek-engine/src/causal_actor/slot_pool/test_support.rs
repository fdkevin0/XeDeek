//! In-memory fake backend and request builders for offline `SlotPool` unit tests.

use std::sync::Arc;

use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceError, MultimodalEmbedding, MultimodalSpanKey,
    PromptCachePlan, TokenBatch,
};
use xedeek_runtime::sampler::{
    ResponseFormatMode, SamplingParams, StructuredOutputMask, TokenSampler,
};

use crate::causal_target::{PrefixRestore, StructuredOutputCache};
use crate::kv::paged::{CowPageCopy, MultiSlotPagePool};
use crate::kv::{KV_PAGE_TOKENS, MIN_EXACT_PREFIX_LEN};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::prefix_cache::radix::{
    RadixInsertOpts, RadixPrefixTree, RadixQuery, RecurrentCheckpoint,
};
use crate::EngineError;

use super::types::{
    BatchSlotBackend, DecodeBatchItem, DraftPolicy, DraftProposal, PendingRequest,
    PromptLookupSlotDrafter, SlotDrafter,
};

pub(crate) struct FakeBatchBackend {
    pub(crate) max_ctx: usize,
    pub(crate) kv: MultiSlotPagePool,
    pub(crate) l1_invalidations: usize,
    pub(crate) allow_l1_calls: Vec<(usize, bool)>,
    pub(crate) prefill_chunks: Vec<(usize, usize, usize)>,
    pub(crate) masked_prefill_chunks: Vec<(usize, usize, usize)>,
    pub(crate) decode_batches: Vec<Vec<(usize, i32, usize)>>,
    pub(crate) verify_calls: Vec<(usize, usize, Vec<i32>)>,
    pub(crate) active_multimodal: Vec<Option<usize>>,
    pub(crate) slot_policies: Vec<DraftPolicy>,
    pub(crate) drafter_wrong_after: Option<usize>,
    pub(crate) structured_cache: StructuredOutputCache,
    pub(crate) masked_batches: Vec<(usize, Vec<u32>)>,
    pub(crate) scripted_logits: Vec<f32>,
    pub(crate) enable_radix: bool,
    pub(crate) require_recurrent: bool,
    pub(crate) radix: RadixPrefixTree,
    pub(crate) page_store: Vec<[i32; KV_PAGE_TOKENS]>,
    pub(crate) slot_tokens: Vec<Vec<i32>>,
    pub(crate) slot_spans: Vec<Vec<MultimodalSpanKey>>,
    pub(crate) slot_recurrent: Vec<Vec<u8>>,
    pub(crate) cow_copies: Vec<(usize, CowPageCopy)>,
    pub(crate) radix_hits: Vec<(usize, usize)>,
}

impl FakeBatchBackend {
    pub(crate) fn new(max_pages: usize, per_slot_pages: usize, max_slots: usize) -> Self {
        Self {
            max_ctx: per_slot_pages * 64,
            kv: MultiSlotPagePool::new(max_pages, per_slot_pages, max_slots).unwrap(),
            l1_invalidations: 0,
            allow_l1_calls: Vec::new(),
            prefill_chunks: Vec::new(),
            masked_prefill_chunks: Vec::new(),
            decode_batches: Vec::new(),
            verify_calls: Vec::new(),
            active_multimodal: vec![None; max_slots],
            slot_policies: vec![DraftPolicy::None; max_slots],
            drafter_wrong_after: None,
            structured_cache: StructuredOutputCache::new(),
            masked_batches: Vec::new(),
            scripted_logits: Vec::new(),
            enable_radix: false,
            require_recurrent: false,
            radix: RadixPrefixTree::new(0xFA4E_CAFE),
            page_store: vec![[-1; KV_PAGE_TOKENS]; max_pages],
            slot_tokens: vec![Vec::new(); max_slots],
            slot_spans: vec![Vec::new(); max_slots],
            slot_recurrent: vec![Vec::new(); max_slots],
            cow_copies: Vec::new(),
            radix_hits: Vec::new(),
        }
    }

    pub(crate) fn enable_radix_sharing(&mut self, require_recurrent: bool) {
        self.enable_radix = true;
        self.require_recurrent = require_recurrent;
    }

    fn recurrent_digest(tokens: &[i32], spans: &[MultimodalSpanKey]) -> Vec<u8> {
        let mut h = xedeek_core::fnv1a_64(&[0x52, 0x45, 0x43]);
        for &t in tokens {
            h = xedeek_core::fnv1a_64_update(h, &t.to_le_bytes());
        }
        for s in spans {
            if s.token_offset < tokens.len() {
                h = xedeek_core::fnv1a_64_update(h, &(s.token_offset as u64).to_le_bytes());
                h = xedeek_core::fnv1a_64_update(h, &s.content_hash);
            }
        }
        h.to_le_bytes().to_vec()
    }

    fn write_slot_kv_tokens(
        &mut self,
        slot: usize,
        pos_start: usize,
        toks: &[i32],
    ) -> Result<(), EngineError> {
        let end = pos_start + toks.len();
        if self.enable_radix {
            let need = self.kv.required_pages_for_write(slot, pos_start, end)?;
            if self.kv.free_pages() < need {
                self.radix.evict_lru_unpinned(&mut self.kv, need);
            }
            let copies = self.kv.prepare_write_tokens(slot, pos_start, end)?;
            for c in copies {
                assert!(self.kv.page_refcount(c.src_phys) >= 1);
                assert_eq!(self.kv.page_refcount(c.dst_phys), 1);
                self.page_store[c.dst_phys as usize] = self.page_store[c.src_phys as usize];
                self.cow_copies.push((slot, c));
            }
            let pt = self.kv.page_table(slot);
            for (i, &tok) in toks.iter().enumerate() {
                let p = pos_start + i;
                let phys = pt[p / KV_PAGE_TOKENS];
                assert_eq!(
                    self.kv.page_refcount(phys),
                    1,
                    "write to shared page refcount > 1"
                );
                self.page_store[phys as usize][p % KV_PAGE_TOKENS] = tok;
            }
            self.slot_tokens[slot].truncate(pos_start);
            self.slot_tokens[slot].extend_from_slice(toks);
            if self.require_recurrent {
                self.slot_recurrent[slot] =
                    Self::recurrent_digest(&self.slot_tokens[slot], &self.slot_spans[slot]);
            } else if self.slot_tokens[slot].len() >= KV_PAGE_TOKENS {
                let pt_owned = self.kv.page_table(slot).to_vec();
                let _ = self.radix.insert_prefix(
                    &mut self.kv,
                    &self.slot_tokens[slot],
                    &self.slot_spans[slot],
                    &pt_owned,
                    RadixInsertOpts::default(),
                );
            }
        } else {
            self.kv.ensure_tokens(slot, end)?;
        }
        Ok(())
    }

    pub(crate) fn materialize_slot_kv_tokens(&self, slot: usize) -> Vec<i32> {
        let n = self.kv.allocated_tokens(slot);
        let pt = self.kv.page_table(slot);
        (0..n)
            .map(|p| self.page_store[pt[p / KV_PAGE_TOKENS] as usize][p % KV_PAGE_TOKENS])
            .collect()
    }

    fn try_radix_attach(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        if !self.enable_radix || self.radix.cached_pages() == 0 {
            return Ok(PrefixRestore::default());
        }
        let Some(matched) = self.radix.lookup_and_touch(RadixQuery {
            prompt_ids,
            spans: multimodal_spans,
            max_restore_tokens: prompt_ids.len(),
            need_logits,
            allow_partial_tail: true,
            require_recurrent: self.require_recurrent,
            min_match_tokens: MIN_EXACT_PREFIX_LEN,
        }) else {
            return Ok(PrefixRestore::default());
        };
        self.kv
            .attach_shared_prefix(slot, &matched.phys_pages, matched.matched_tokens)?;
        self.slot_tokens[slot] = prompt_ids[..matched.matched_tokens].to_vec();
        self.slot_spans[slot] = multimodal_spans.to_vec();
        if let Some(rec) = matched.recurrent {
            self.slot_recurrent[slot] = rec.state_bytes;
        }
        self.radix_hits.push((slot, matched.matched_tokens));
        Ok(PrefixRestore {
            cache_tier: 1,
            cached_tokens: matched.matched_tokens,
            restore_ms: 0.0,
            exact_next_token: matched.exact_next_token,
        })
    }

    pub(crate) fn set_vocab(&mut self, vocab: Vec<Vec<u8>>, logits: Vec<f32>) {
        self.structured_cache
            .set_vocab_with_encoder(Arc::new(vocab), None);
        self.scripted_logits = logits;
    }

    fn fill_masked_row(&self, row_mask: Option<&[u32]>, out_vals: &mut [f32], out_ids: &mut [i32]) {
        out_vals[..LM_VERIFY_TOPK].fill(f32::NEG_INFINITY);
        out_ids[..LM_VERIFY_TOPK].fill(-1);
        let mut cands: Vec<(f32, i32)> = self
            .scripted_logits
            .iter()
            .enumerate()
            .filter(|&(i, _)| {
                row_mask
                    .is_none_or(|rm| rm.get(i >> 5).is_some_and(|&w| ((w >> (i & 31)) & 1) != 0))
            })
            .map(|(i, &v)| (v, i as i32))
            .collect();
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for (k, &(v, id)) in cands.iter().take(LM_VERIFY_TOPK).enumerate() {
            out_vals[k] = v;
            out_ids[k] = id;
        }
    }
}

struct FixedOffsetDrafter {
    max_draft_k: usize,
    wrong_after: Option<usize>,
}

impl SlotDrafter for FixedOffsetDrafter {
    fn policy(&self) -> DraftPolicy {
        DraftPolicy::Neural {
            max_draft_k: self.max_draft_k,
        }
    }

    fn propose(
        &mut self,
        _slot_id: usize,
        cur_tok: i32,
        _pos: usize,
        max_draft_k: usize,
        _recent: &[i32],
        _sampler: Option<&mut TokenSampler>,
    ) -> Result<Option<DraftProposal>, EngineError> {
        let k = self.max_draft_k.min(max_draft_k);
        if k == 0 {
            return Ok(None);
        }
        let mut tokens = Vec::with_capacity(1 + k);
        tokens.push(cur_tok);
        for i in 1..=k {
            let wrong = self.wrong_after.is_some_and(|w| i > w);
            tokens.push(if wrong { 9999 } else { cur_tok + i as i32 });
        }
        Ok(Some(DraftProposal {
            tokens,
            draft_dists: Vec::new(),
            used_lookup: false,
        }))
    }
}

impl BatchSlotBackend for FakeBatchBackend {
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        let reclaimable = if self.enable_radix {
            self.radix.reclaimable_pages(&self.kv)
        } else {
            0
        };
        self.kv.can_fit_write(
            slot,
            self.kv.allocated_tokens(slot),
            total_tokens,
            reclaimable,
        )
    }
    fn can_fit_request_slot(
        &self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
    ) -> bool {
        if !self.enable_radix || self.kv.allocated_tokens(slot) > 0 {
            return self.can_fit_slot(slot, prompt_ids.len());
        }
        let total_pages = prompt_ids.len().div_ceil(KV_PAGE_TOKENS);
        if total_pages > self.kv.per_slot_max_pages() {
            return false;
        }
        let shared_full = self
            .radix
            .peek_match(RadixQuery {
                prompt_ids,
                spans: multimodal_spans,
                max_restore_tokens: prompt_ids.len(),
                need_logits: true,
                allow_partial_tail: true,
                require_recurrent: self.require_recurrent,
                min_match_tokens: MIN_EXACT_PREFIX_LEN,
            })
            .map_or(0, |m| m.matched_tokens / KV_PAGE_TOKENS);
        total_pages.saturating_sub(shared_full)
            <= self.kv.free_pages() + self.radix.reclaimable_pages(&self.kv)
    }
    fn try_share_radix_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.try_radix_attach(slot, prompt_ids, multimodal_spans, need_logits)
    }
    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.kv.reset_slot(slot);
        self.slot_tokens[slot].clear();
        self.slot_spans[slot].clear();
        self.slot_recurrent[slot].clear();
        if let Some(m) = self.active_multimodal.get_mut(slot) {
            *m = None;
        }
        Ok(())
    }
    fn attach_slot_drafter(
        &mut self,
        slot: usize,
        _req: &GenerateRequest,
    ) -> Option<Box<dyn SlotDrafter>> {
        match self.slot_policies.get(slot).copied().unwrap_or_default() {
            DraftPolicy::None => None,
            DraftPolicy::PromptLookup { max_draft_k } => {
                Some(Box::new(PromptLookupSlotDrafter::new(max_draft_k)))
            }
            DraftPolicy::Neural { max_draft_k } => Some(Box::new(FixedOffsetDrafter {
                max_draft_k,
                wrong_after: self.drafter_wrong_after,
            })),
        }
    }
    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.allow_l1_calls.push((slot, allow_l1));
        self.kv.reset_slot(slot);
        self.slot_tokens[slot].clear();
        self.slot_spans[slot] = multimodal_spans.to_vec();
        self.slot_recurrent[slot].clear();
        self.try_radix_attach(slot, prompt_ids, multimodal_spans, need_logits)
    }
    fn set_multimodal_inputs_slot(
        &mut self,
        slot: usize,
        _prompt_len: usize,
        _max_gen: usize,
        inputs: Vec<MultimodalEmbedding>,
    ) -> Result<(), EngineError> {
        self.active_multimodal[slot] = (!inputs.is_empty()).then_some(inputs.len());
        Ok(())
    }
    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        next_tok: Option<i32>,
        _cache_plan: &PromptCachePlan,
    ) -> Result<(), EngineError> {
        if !self.enable_radix || prompt_ids.len() < MIN_EXACT_PREFIX_LEN {
            return Ok(());
        }
        let pt = self.kv.page_table(slot).to_vec();
        let recurrent = self.require_recurrent.then(|| RecurrentCheckpoint {
            state_bytes: self.slot_recurrent[slot].clone(),
            tok_hist: [0, 0],
        });
        let include_partial_tail =
            !prompt_ids.len().is_multiple_of(KV_PAGE_TOKENS) && self.kv.free_pages() >= 1;
        let _ = self.radix.insert_prefix(
            &mut self.kv,
            prompt_ids,
            multimodal_spans,
            &pt,
            RadixInsertOpts {
                include_partial_tail,
                next_argmax: next_tok,
                recurrent,
            },
        )?;
        Ok(())
    }
    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        _compute_logits: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.write_slot_kv_tokens(slot, pos_start, toks)?;
        self.prefill_chunks.push((slot, pos_start, toks.len()));
        let logits =
            (want_logits && !self.scripted_logits.is_empty()).then(|| self.scripted_logits.clone());
        Ok((100 + slot as i32, logits))
    }
    fn prefill_chunk_slot_masked_topk64(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        if self.scripted_logits.is_empty() {
            return Ok(false);
        }
        self.kv.ensure_tokens(slot, pos_start + toks.len())?;
        self.masked_prefill_chunks
            .push((slot, pos_start, toks.len()));
        let mut mask_buf = Vec::new();
        let stride = prepare_mask(&mut mask_buf);
        self.fill_masked_row(stride.map(|s| &mask_buf[..s]), out_topk_vals, out_topk_ids);
        Ok(true)
    }
    fn create_structured_mask(
        &mut self,
        mode: &ResponseFormatMode,
        eos_id: i32,
    ) -> Result<Option<StructuredOutputMask>, EngineError> {
        self.structured_cache.create_mask(mode, eos_id)
    }
    fn decode_batch_slots(
        &mut self,
        inputs: &[DecodeBatchItem],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let mut rec = Vec::with_capacity(inputs.len());
        for (bi, inp) in inputs.iter().enumerate() {
            self.write_slot_kv_tokens(inp.slot_id, inp.pos, &[inp.tok_id])?;
            rec.push((inp.slot_id, inp.tok_id, inp.pos));
            out_topk_vals[bi * LM_VERIFY_TOPK] = 10.0;
            out_topk_ids[bi * LM_VERIFY_TOPK] = inp.tok_id + 1;
        }
        self.decode_batches.push(rec);
        Ok(())
    }
    fn decode_batch_slots_masked(
        &mut self,
        inputs: &[DecodeBatchItem],
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let mut mask_buf = Vec::new();
        let Some(stride) = prepare_mask(&mut mask_buf) else {
            return self.decode_batch_slots(inputs, out_topk_vals, out_topk_ids);
        };
        self.masked_batches.push((stride, mask_buf.clone()));
        let mut rec = Vec::with_capacity(inputs.len());
        for (bi, inp) in inputs.iter().enumerate() {
            self.kv.ensure_tokens(inp.slot_id, inp.pos + 1)?;
            rec.push((inp.slot_id, inp.tok_id, inp.pos));
            let base = bi * LM_VERIFY_TOPK;
            out_topk_vals[base..base + LM_VERIFY_TOPK].fill(f32::NEG_INFINITY);
            out_topk_ids[base..base + LM_VERIFY_TOPK].fill(-1);
            let row_mask = &mask_buf[bi * stride..(bi + 1) * stride];
            if row_mask.iter().all(|&w| w == u32::MAX) || self.scripted_logits.is_empty() {
                out_topk_vals[base] = 10.0;
                out_topk_ids[base] = inp.tok_id + 1;
                continue;
            }
            self.fill_masked_row(
                Some(row_mask),
                &mut out_topk_vals[base..base + LM_VERIFY_TOPK],
                &mut out_topk_ids[base..base + LM_VERIFY_TOPK],
            );
        }
        self.decode_batches.push(rec);
        Ok(())
    }
    fn verify_slot_spec(
        &mut self,
        slot: usize,
        tokens: &[i32],
        pos_start: usize,
        _greedy: bool,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.kv.ensure_tokens(slot, pos_start + tokens.len())?;
        self.verify_calls.push((slot, pos_start, tokens.to_vec()));
        for (i, &tok) in tokens.iter().enumerate() {
            out_topk_vals[i * LM_VERIFY_TOPK] = 10.0;
            out_topk_ids[i * LM_VERIFY_TOPK] = tok + 1;
        }
        Ok(())
    }
    fn commit_slot_spec(
        &mut self,
        slot: usize,
        pos_before: usize,
        emitted_tokens: &[i32],
        _proposed_k: usize,
        _used_lookup: bool,
    ) -> Result<(), EngineError> {
        self.kv
            .truncate_to_tokens(slot, pos_before + emitted_tokens.len());
        Ok(())
    }
    fn invalidate_l1(&mut self) {
        self.l1_invalidations += 1;
    }
}

pub(crate) type TestReqTuple = (
    PendingRequest<()>,
    mpsc::Receiver<TokenBatch>,
    CancellationToken,
    oneshot::Receiver<Result<GenMetrics, InferenceError>>,
);

pub(crate) fn make_pending_req(prompt_ids: Vec<i32>, max_tokens: usize) -> TestReqTuple {
    let (tx, rx) = mpsc::channel(32);
    let cancel = CancellationToken::new();
    let (reply_tx, reply_rx) = oneshot::channel();
    let pending = PendingRequest {
        req: GenerateRequest {
            prompt_ids,
            max_tokens,
            eos_id: -1,
            stop_token_ids: Vec::new(),
            sampling: SamplingParams::greedy(),
            cache_plan: PromptCachePlan::default(),
            multimodal_inputs: Vec::new(),
        },
        tx,
        cancel: cancel.clone(),
        reply: reply_tx,
        guard: (),
    };
    (pending, rx, cancel, reply_rx)
}
