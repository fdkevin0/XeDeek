//! L1 prefix cache indexing, root pinning, and architecture/loop-state fingerprint validation
//! for looped Attention-Residual (`ScheduleSpec::Looped` + `ResidualSpec::AttnRes`) models
//! such as `Inkling-2-Mini`.

use xedeek_core::arch::{ModelPlan, ResidualSpec, ScheduleSpec};
use xedeek_core::{fnv1a_64, ModelConfig};

use super::rewind::RewindKeepConfig;
use super::store::MIN_EXACT_PREFIX_LEN;

/// Default maximum number of lightweight ring+SWA L1 snapshots retained in host RAM.
pub const DEFAULT_LOOPED_L1_SNAPSHOT_CAP: usize = 4;

/// Architecture, loop-schedule, Attention-Residual, SWA/SConv, and dynamic MoE fingerprint
/// guarding L1 prefix reuse for looped models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LoopedAttnResFingerprint {
    pub(crate) model_digest: u64,
    pub(crate) schedule: ScheduleSpec,
    pub(crate) residual: ResidualSpec,
    pub(crate) num_hidden_layers: u32,
    pub(crate) num_visits: usize,
    pub(crate) hidden_size: u32,
    pub(crate) num_attention_heads: u32,
    pub(crate) num_key_value_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) swa_window_size: u32,
    pub(crate) global_attn_stride: u32,
    pub(crate) max_ctx: usize,
    pub(crate) sconv_ring_slots: usize,
    pub(crate) moe_top_p_bits: u32,
    pub(crate) moe_min_k: usize,
}

impl LoopedAttnResFingerprint {
    /// Builds a deterministic fingerprint from model architecture, loop/AttnRes plan, and MoE routing.
    #[must_use]
    pub(crate) fn new(
        model_name: &str,
        schedule: ScheduleSpec,
        residual: ResidualSpec,
        cfg: &ModelConfig,
        (max_ctx, num_visits, sconv_ring_slots): (usize, usize, usize),
        (moe_top_p, moe_min_k): (f32, usize),
    ) -> Self {
        let top_k = cfg.moe.num_experts_per_tok.max(1) as usize;
        let norm_min_k = moe_min_k.clamp(1, top_k);
        let norm_top_p = if !moe_top_p.is_finite() || moe_top_p >= 1.0 || norm_min_k >= top_k {
            1.0f32.to_bits()
        } else {
            moe_top_p.clamp(0.01, 1.0).to_bits()
        };
        Self {
            model_digest: fnv1a_64(model_name.as_bytes()),
            schedule,
            residual,
            num_hidden_layers: cfg.num_hidden_layers,
            num_visits,
            hidden_size: cfg.hidden_size,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            swa_window_size: cfg.mixer.swa_window_size,
            global_attn_stride: cfg.mixer.global_attn_stride,
            max_ctx,
            sconv_ring_slots,
            moe_top_p_bits: norm_top_p,
            moe_min_k: norm_min_k,
        }
    }

    /// Convenience constructor deriving `schedule` and `residual` directly from [`ModelPlan`].
    #[must_use]
    pub(crate) fn from_plan(
        model_name: &str,
        plan: &ModelPlan,
        cfg: &ModelConfig,
        (max_ctx, num_visits, sconv_ring_slots): (usize, usize, usize),
        (moe_top_p, moe_min_k): (f32, usize),
    ) -> Self {
        Self::new(
            model_name,
            plan.schedule,
            plan.residual,
            cfg,
            (max_ctx, num_visits, sconv_ring_slots),
            (moe_top_p, moe_min_k),
        )
    }
}

/// Returns `true` when the 3 causal short-convolution history taps `(keep_len - 3..keep_len)`
/// in a power-of-two `ring_slots` ring buffer have not been overwritten by `[keep_len..high_water)`.
#[must_use]
pub(crate) const fn sconv_ring_intact(
    keep_len: usize,
    high_water: usize,
    ring_slots: usize,
) -> bool {
    if keep_len > high_water {
        return false;
    }
    if keep_len == high_water || high_water == 0 {
        return true;
    }
    high_water <= keep_len.saturating_sub(3).saturating_add(ring_slots)
}

/// Returns `true` when all local SWA KV ring entries needed at position `keep_len`
/// (`[keep_len.saturating_sub(swa_window - 1)..keep_len)`) have not been overwritten
/// by `[keep_len..high_water)`.
#[must_use]
pub(crate) const fn swa_ring_intact(keep_len: usize, high_water: usize, swa_window: usize) -> bool {
    if keep_len > high_water {
        return false;
    }
    if swa_window == 0 || keep_len == high_water || high_water == 0 {
        return true;
    }
    high_water
        <= keep_len
            .saturating_sub(swa_window.saturating_sub(1))
            .saturating_add(swa_window)
}

/// Outcome of querying [`LoopedL1PrefixIndex::plan_restore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoopedL1RestorePlan {
    /// Exact greedy prompt match with cached unmodified target argmax (`0 ms`).
    ExactGreedy {
        cached_tokens: usize,
        next_token: i32,
    },
    /// Sequential multi-turn append (`lcp == live_len`, `0 ms`, zero copies).
    LiveAppend { cached_tokens: usize },
    /// In-place `rewind_keep` within intact SConv & SWA ring windows (`0 ms`, zero copies).
    LiveRewind {
        keep_tokens: usize,
        discarded_tokens: usize,
    },
    /// Branched / `<think>`-stripped turn whose live rings wrapped, matched against a saved
    /// lightweight SConv-ring + local-SWA snapshot while keeping Global KV intact in VRAM.
    SnapshotRestore { id: u64, cached_tokens: usize },
    /// No valid L1 reuse (cold miss or fingerprint mismatch).
    Miss,
}

#[derive(Debug, Clone)]
struct SnapshotEntry {
    id: u64,
    tokens: Vec<i32>,
    last_used_seq: u64,
    pinned: bool,
}

/// Pure Safe Rust L1 prefix index for looped `AttnRes` models combining:
/// - Architecture/loop-state/MoE-routing fingerprint validation
/// - 0-ms sequential append & intact-ring `rewind_keep` in-place rewind
/// - Root-pinned bounded-LRU ring+SWA snapshot index for arbitrary multi-turn branches.
#[derive(Debug, Clone)]
pub(crate) struct LoopedL1PrefixIndex {
    fingerprint: LoopedAttnResFingerprint,
    live_tokens: Vec<i32>,
    kv_high_water: usize,
    last_next_argmax: Option<i32>,
    rewind_cfg: RewindKeepConfig,
    snapshots: Vec<SnapshotEntry>,
    max_snapshots: usize,
    next_id: u64,
    access_clock: u64,
    pinned_root_id: Option<u64>,
    l1_hits: u64,
    l1_rewinds: u64,
    l1_snapshot_hits: u64,
}

impl LoopedL1PrefixIndex {
    /// Creates an empty index bound to `fingerprint`.
    #[must_use]
    pub(crate) fn new(fingerprint: LoopedAttnResFingerprint) -> Self {
        Self::with_limits(
            fingerprint,
            RewindKeepConfig::default(),
            DEFAULT_LOOPED_L1_SNAPSHOT_CAP,
        )
    }

    /// Creates an empty index with explicit `rewind_cfg` and `max_snapshots` cap.
    #[must_use]
    pub(crate) fn with_limits(
        fingerprint: LoopedAttnResFingerprint,
        rewind_cfg: RewindKeepConfig,
        max_snapshots: usize,
    ) -> Self {
        Self {
            fingerprint,
            live_tokens: Vec::new(),
            kv_high_water: 0,
            last_next_argmax: None,
            rewind_cfg,
            snapshots: Vec::new(),
            max_snapshots: max_snapshots.max(1),
            next_id: 1,
            access_clock: 0,
            pinned_root_id: None,
            l1_hits: 0,
            l1_rewinds: 0,
            l1_snapshot_hits: 0,
        }
    }

    /// Token length of the pinned root snapshot (`0` if unpinned).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn pinned_root_tokens(&self) -> usize {
        self.pinned_root_id
            .and_then(|pid| self.snapshots.iter().find(|e| e.id == pid))
            .map_or(0, |e| e.tokens.len())
    }

    /// Resets live state and invalidates all snapshots (returning evicted snapshot IDs).
    ///
    /// Called on cold `reset_state()` / `clear_prefix_cache()` or fingerprint change because a
    /// subsequent `pos_start = 0` prefill overwrites Global KV from slot 0.
    pub(crate) fn clear_all(&mut self) -> Vec<u64> {
        self.live_tokens.clear();
        self.kv_high_water = 0;
        self.last_next_argmax = None;
        self.pinned_root_id = None;
        self.snapshots.drain(..).map(|e| e.id).collect()
    }

    /// Validates `current_fp`; if it diverged (e.g. `moe_top_p` changed), updates the fingerprint
    /// and clears all live/snapshot state, returning evicted snapshot IDs.
    pub(crate) fn sync_fingerprint(&mut self, current_fp: LoopedAttnResFingerprint) -> Vec<u64> {
        if self.fingerprint == current_fp {
            Vec::new()
        } else {
            self.fingerprint = current_fp;
            self.clear_all()
        }
    }

    /// Records a committed prefill chunk `tokens` starting at `pos_start`.
    pub(crate) fn record_prefill(
        &mut self,
        pos_start: usize,
        tokens: &[i32],
        next_argmax: Option<i32>,
    ) {
        if tokens.is_empty() {
            return;
        }
        if pos_start > self.live_tokens.len() {
            self.live_tokens.clear();
            self.kv_high_water = 0;
            self.last_next_argmax = None;
            return;
        }
        if pos_start < self.live_tokens.len() {
            self.live_tokens.truncate(pos_start);
        }
        self.live_tokens.extend_from_slice(tokens);
        self.kv_high_water = self.kv_high_water.max(self.live_tokens.len());
        self.last_next_argmax = next_argmax;
    }

    /// Records a committed single-token decode step `(pos, token_id)` and its unmodified `next_argmax`.
    pub(crate) fn record_decode(&mut self, pos: usize, token_id: i32, next_argmax: i32) {
        if pos != self.live_tokens.len() {
            self.live_tokens.clear();
            self.kv_high_water = 0;
            self.last_next_argmax = None;
            return;
        }
        self.live_tokens.push(token_id);
        self.kv_high_water = self.kv_high_water.max(self.live_tokens.len());
        self.last_next_argmax = Some(next_argmax);
    }

    /// Evaluates the best L1 reuse plan for `prompt_ids` under `current_fp` without mutating state.
    #[must_use]
    pub(crate) fn plan_restore(
        &self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
        current_fp: LoopedAttnResFingerprint,
    ) -> LoopedL1RestorePlan {
        if current_fp != self.fingerprint || prompt_ids.is_empty() || self.live_tokens.is_empty() {
            return LoopedL1RestorePlan::Miss;
        }
        let lcp = self
            .live_tokens
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if lcp == 0 {
            return LoopedL1RestorePlan::Miss;
        }

        // Exact greedy hit when the full prompt matches resident KV at `kv_high_water`.
        if !need_logits
            && lcp == prompt_ids.len()
            && lcp == self.live_tokens.len()
            && lcp == self.kv_high_water
            && lcp <= max_restore_tokens
        {
            if let Some(next_token) = self.last_next_argmax {
                return LoopedL1RestorePlan::ExactGreedy {
                    cached_tokens: lcp,
                    next_token,
                };
            }
        }

        let max_keep = lcp
            .min(max_restore_tokens)
            .min(prompt_ids.len().saturating_sub(1));
        if max_keep == 0 {
            return LoopedL1RestorePlan::Miss;
        }

        // 0-ms live append when all resident tokens are a prefix of `prompt_ids`.
        if max_keep == self.live_tokens.len() && max_keep == self.kv_high_water {
            return LoopedL1RestorePlan::LiveAppend {
                cached_tokens: max_keep,
            };
        }

        // 0-ms in-place rewind when both SConv and local SWA rings are still intact.
        let rings_ok = sconv_ring_intact(
            max_keep,
            self.kv_high_water,
            self.fingerprint.sconv_ring_slots,
        ) && swa_ring_intact(
            max_keep,
            self.kv_high_water,
            self.fingerprint.swa_window_size as usize,
        );
        if rings_ok && self.rewind_cfg.allows_rewind(self.kv_high_water, max_keep) {
            return LoopedL1RestorePlan::LiveRewind {
                keep_tokens: max_keep,
                discarded_tokens: self.kv_high_water - max_keep,
            };
        }

        // Fallback to the longest saved ring+SWA snapshot matching a prefix <= max_keep.
        let best_snap = self
            .snapshots
            .iter()
            .filter(|e| e.tokens.len() <= max_keep && prompt_ids.starts_with(&e.tokens))
            .max_by_key(|e| e.tokens.len());
        if let Some(snap) = best_snap {
            return LoopedL1RestorePlan::SnapshotRestore {
                id: snap.id,
                cached_tokens: snap.tokens.len(),
            };
        }

        LoopedL1RestorePlan::Miss
    }

    /// Commits a chosen [`LoopedL1RestorePlan`] into the index, pruning any snapshots strictly
    /// longer than the restored prefix (since subsequent prefill will overwrite Global KV past it).
    /// Returns the IDs of any pruned snapshots.
    pub(crate) fn commit_restore(&mut self, plan: LoopedL1RestorePlan) -> Vec<u64> {
        match plan {
            LoopedL1RestorePlan::ExactGreedy { cached_tokens, .. } => {
                self.l1_hits += 1;
                self.live_tokens.truncate(cached_tokens);
                Vec::new()
            }
            LoopedL1RestorePlan::LiveAppend { cached_tokens } => {
                self.l1_hits += 1;
                self.live_tokens.truncate(cached_tokens);
                self.last_next_argmax = None;
                Vec::new()
            }
            LoopedL1RestorePlan::LiveRewind { keep_tokens, .. } => {
                self.l1_hits += 1;
                self.l1_rewinds += 1;
                self.live_tokens.truncate(keep_tokens);
                self.last_next_argmax = None;
                self.prune_snapshots_beyond(keep_tokens)
            }
            LoopedL1RestorePlan::SnapshotRestore { id, cached_tokens } => {
                self.l1_hits += 1;
                self.l1_snapshot_hits += 1;
                self.access_clock = self.access_clock.wrapping_add(1);
                if let Some(e) = self.snapshots.iter_mut().find(|e| e.id == id) {
                    e.last_used_seq = self.access_clock;
                }
                self.live_tokens.truncate(cached_tokens);
                self.kv_high_water = cached_tokens;
                self.last_next_argmax = None;
                self.prune_snapshots_beyond(cached_tokens)
            }
            LoopedL1RestorePlan::Miss => Vec::new(),
        }
    }

    fn prune_snapshots_beyond(&mut self, keep_tokens: usize) -> Vec<u64> {
        let mut evicted = Vec::new();
        self.snapshots.retain(|e| {
            if e.tokens.len() > keep_tokens {
                if self.pinned_root_id == Some(e.id) {
                    self.pinned_root_id = None;
                }
                evicted.push(e.id);
                false
            } else {
                true
            }
        });
        evicted
    }

    /// Registers a newly captured ring+SWA snapshot for `tokens` (which must match the current live
    /// sequence). Pins the root checkpoint when `pin_as_root` is `true` (or when no root is pinned
    /// yet and this is the first checkpoint of the conversation).
    ///
    /// Returns `Some((new_id, evicted_ids))` if a new snapshot should be captured, or `None` if
    /// `tokens` is ineligible or already indexed.
    pub(crate) fn reserve_snapshot(
        &mut self,
        tokens: &[i32],
        pin_as_root: bool,
    ) -> Option<(u64, Vec<u64>)> {
        if tokens.len() < MIN_EXACT_PREFIX_LEN
            || tokens.len() != self.live_tokens.len()
            || self.live_tokens.as_slice() != tokens
        {
            return None;
        }
        if let Some(existing) = self.snapshots.iter_mut().find(|e| e.tokens == tokens) {
            self.access_clock = self.access_clock.wrapping_add(1);
            existing.last_used_seq = self.access_clock;
            if pin_as_root {
                let id = existing.id;
                self.set_pinned_id(Some(id));
            }
            return None;
        }
        let mut evicted = Vec::new();
        while self.snapshots.len() >= self.max_snapshots {
            let victim_idx = self
                .snapshots
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_used_seq)
                .map(|(idx, _)| idx);
            let Some(idx) = victim_idx else {
                // Only pinned root remains and `max_snapshots == 1`; skip leaf to preserve root.
                return None;
            };
            evicted.push(self.snapshots.swap_remove(idx).id);
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        self.access_clock = self.access_clock.wrapping_add(1);
        let auto_pin = pin_as_root || self.pinned_root_id.is_none();
        self.snapshots.push(SnapshotEntry {
            id,
            tokens: tokens.to_vec(),
            last_used_seq: self.access_clock,
            pinned: false,
        });
        if auto_pin {
            self.set_pinned_id(Some(id));
        }
        Some((id, evicted))
    }

    /// Unpins any currently pinned root snapshot so it becomes eligible for normal LRU eviction.
    #[cfg(test)]
    pub(crate) fn unpin_root(&mut self) {
        self.set_pinned_id(None);
    }

    fn set_pinned_id(&mut self, target: Option<u64>) {
        self.pinned_root_id = target;
        for e in &mut self.snapshots {
            e.pinned = target == Some(e.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_fp(moe_top_p: f32, loop_repeats: u32, block_size: u32) -> LoopedAttnResFingerprint {
        let mut cfg = ModelConfig {
            num_hidden_layers: 24,
            hidden_size: 2304,
            num_attention_heads: 18,
            num_key_value_heads: 2,
            head_dim: 128,
            ..ModelConfig::default()
        };
        cfg.mixer.swa_window_size = 64;
        cfg.mixer.global_attn_stride = 6;
        cfg.moe.num_experts_per_tok = 8;
        LoopedAttnResFingerprint::new(
            "inkling-2-mini",
            ScheduleSpec::Looped {
                start: 6,
                end: 18,
                repeats: loop_repeats,
            },
            ResidualSpec::AttnRes { block_size },
            &cfg,
            (4096, 48, 16),
            (moe_top_p, 4),
        )
    }

    fn seq(start: i32, len: usize) -> Vec<i32> {
        (start..start + len as i32).collect()
    }

    #[test]
    fn ring_intactness_enforces_exact_sconv_and_swa_wrap_bounds() {
        assert!(sconv_ring_intact(100, 100, 16));
        assert!(sconv_ring_intact(100, 113, 16));
        assert!(!sconv_ring_intact(100, 114, 16));
        assert!(sconv_ring_intact(2, 16, 16));
        assert!(!sconv_ring_intact(2, 17, 16));

        assert!(swa_ring_intact(100, 100, 64));
        assert!(swa_ring_intact(100, 101, 64));
        assert!(!swa_ring_intact(100, 102, 64));
        assert!(swa_ring_intact(40, 60, 64));
        assert!(swa_ring_intact(40, 64, 64));
        assert!(!swa_ring_intact(40, 65, 64));
    }

    #[test]
    fn looped_l1_index_supports_append_exact_rewind_root_pin_and_fp_invalidation() {
        let fp = test_fp(1.0, 3, 6);
        let mut idx = LoopedL1PrefixIndex::with_limits(fp, RewindKeepConfig::default(), 2);

        // Turn 1: prefill system root (32 tokens) -> snapshot pinned as root.
        let sys = seq(1, 32);
        idx.record_prefill(0, &sys, None);
        let (root_id, ev0) = idx.reserve_snapshot(&sys, true).unwrap();
        assert_eq!(ev0, Vec::<u64>::new());
        assert_eq!(idx.pinned_root_tokens(), 32);

        // Extend Turn 1 with user1 (20 tokens) -> snapshot leaf 1, then decode 4 tokens.
        let u1 = seq(100, 20);
        idx.record_prefill(32, &u1, Some(500));
        let mut turn1_prompt = sys.clone();
        turn1_prompt.extend_from_slice(&u1);
        let (leaf1_id, ev1) = idx.reserve_snapshot(&turn1_prompt, false).unwrap();
        assert_eq!(ev1, Vec::<u64>::new());
        idx.record_decode(52, 500, 501);
        idx.record_decode(53, 501, 502);

        // Exact greedy hit on the live resident prefix (54 tokens).
        let mut exact_q = turn1_prompt.clone();
        exact_q.extend([500, 501]);
        assert_eq!(
            idx.plan_restore(&exact_q, exact_q.len(), false, fp),
            LoopedL1RestorePlan::ExactGreedy {
                cached_tokens: 54,
                next_token: 502,
            }
        );

        // Turn 2 sequential append: 0-ms live append for all 54 tokens.
        let mut turn2 = exact_q.clone();
        turn2.extend([502, 600, 601]);
        let p_append = idx.plan_restore(&turn2, turn2.len(), false, fp);
        assert_eq!(
            p_append,
            LoopedL1RestorePlan::LiveAppend { cached_tokens: 54 }
        );
        assert_eq!(idx.commit_restore(p_append), Vec::<u64>::new());
        idx.record_prefill(54, &turn2[54..], Some(700));

        // Saving leaf 2 with cap=2 must evict unpinned leaf1, NEVER the pinned root!
        let (_leaf2_id, ev2) = idx.reserve_snapshot(&turn2, false).unwrap();
        assert_eq!(ev2, vec![leaf1_id]);
        assert_eq!(idx.pinned_root_tokens(), 32);

        // Turn 3 branches from system root after 40 extra tokens wrapped the 16-slot SConv ring:
        // must hit the pinned root snapshot and prune leaf2 (> 32).
        idx.record_prefill(57, &seq(800, 40), Some(999));
        let mut branch_q = sys.clone();
        branch_q.extend(seq(2000, 12));
        let p_snap = idx.plan_restore(&branch_q, branch_q.len(), false, fp);
        assert_eq!(
            p_snap,
            LoopedL1RestorePlan::SnapshotRestore {
                id: root_id,
                cached_tokens: 32,
            }
        );
        let pruned = idx.commit_restore(p_snap);
        assert_eq!(pruned.len(), 1);
        assert_eq!(idx.pinned_root_tokens(), 32);

        // Changing moe_top_p, loop_repeats, or AttnRes block_size must invalidate L1 reuse.
        assert_eq!(
            idx.plan_restore(&branch_q, branch_q.len(), false, test_fp(0.85, 3, 6)),
            LoopedL1RestorePlan::Miss
        );
        assert_eq!(
            idx.plan_restore(&branch_q, branch_q.len(), false, test_fp(1.0, 2, 6)),
            LoopedL1RestorePlan::Miss
        );
        assert_eq!(
            idx.plan_restore(&branch_q, branch_q.len(), false, test_fp(1.0, 3, 4)),
            LoopedL1RestorePlan::Miss
        );

        // Unpin + clear_all cleanly resets pin and returns remaining snapshot IDs.
        idx.unpin_root();
        assert_eq!(idx.pinned_root_tokens(), 0);
        assert_eq!(idx.clear_all(), vec![root_id]);
    }
}
