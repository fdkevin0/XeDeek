//! Lock-fast read-only prefix-cache probe shared between [`super::PrefixCacheManager`]
//! and [`crate::CompiledRunner`] without blocking on the `xedeek-gpu` actor thread.

use std::sync::{Mutex, PoisonError};

use xedeek_runtime::api::MultimodalSpanKey;

use super::rewind::{eval_l1_rewind_decision, L1ResidentView, RewindKeepConfig};
use super::store::{match_nvme_meta, MIN_EXACT_PREFIX_LEN};
use crate::kv::nvme_cache::NvmeStateCache;
use crate::kv::PrefillPlan;

#[derive(Default)]
struct L1ProbeState {
    tokens: Vec<i32>,
    spans: Vec<MultimodalSpanKey>,
    prompt_len: usize,
    next_argmax: Option<i32>,
    can_rewind: bool,
    rewind_cfg: RewindKeepConfig,
}

/// Non-blocking, read-only view of L1 VRAM residency + L2 NVMe index for pre-querying
/// prefix match lengths before running CPU ViT encoding.
pub struct PrefixCacheProbe {
    l1: Mutex<L1ProbeState>,
    nvme: NvmeStateCache,
    plan: PrefillPlan,
    max_ctx: usize,
}

impl PrefixCacheProbe {
    pub(crate) fn new(
        nvme: NvmeStateCache,
        plan: PrefillPlan,
        max_ctx: usize,
        can_rewind: bool,
    ) -> Self {
        Self {
            l1: Mutex::new(L1ProbeState {
                can_rewind,
                rewind_cfg: RewindKeepConfig::default(),
                ..L1ProbeState::default()
            }),
            nvme,
            plan,
            max_ctx,
        }
    }

    pub(crate) fn update_l1(
        &self,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
        prompt_len: usize,
        next_argmax: Option<i32>,
    ) {
        let mut st = self.l1.lock().unwrap_or_else(PoisonError::into_inner);
        st.tokens.clear();
        st.tokens.extend_from_slice(tokens);
        st.spans.clear();
        st.spans.extend_from_slice(spans);
        st.prompt_len = prompt_len;
        st.next_argmax = next_argmax;
    }

    pub(crate) fn clear_l1(&self) {
        let mut st = self.l1.lock().unwrap_or_else(PoisonError::into_inner);
        st.tokens.clear();
        st.spans.clear();
        st.prompt_len = 0;
        st.next_argmax = None;
    }

    /// Returns the longest cached prefix length (in tokens) matching `(prompt_ids, multimodal_spans)`
    /// across L1 VRAM and L2 NVMe without mutating L1 state or hit counters.
    #[must_use]
    pub(crate) fn match_len(
        &self,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> usize {
        if prompt_ids.len() < MIN_EXACT_PREFIX_LEN {
            return 0;
        }
        let l1_len = {
            let st = self.l1.lock().unwrap_or_else(PoisonError::into_inner);
            let view = L1ResidentView {
                tokens: &st.tokens,
                spans: &st.spans,
                prompt_len: st.prompt_len,
                next_argmax: st.next_argmax,
            };
            eval_l1_rewind_decision(
                &view,
                (prompt_ids, multimodal_spans),
                self.plan,
                st.rewind_cfg,
                need_logits,
                true,
                |_, _| st.can_rewind,
            )
            .cached_tokens()
        };
        let mut best = l1_len;
        let cap = prompt_ids.len().min(self.max_ctx);
        if cap > best {
            if let Some(meta) = match_nvme_meta(
                &self.nvme,
                self.plan,
                &prompt_ids[..cap],
                multimodal_spans,
                need_logits,
                best,
            ) {
                let n = meta.token_count as usize;
                if n <= self.max_ctx {
                    best = best.max(n);
                }
            }
        }
        best
    }
}

impl crate::causal_target::PrefixMatchProbe for PrefixCacheProbe {
    fn match_len(
        &self,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
    ) -> usize {
        Self::match_len(self, prompt_ids, multimodal_spans, need_logits)
    }
}
