//! Generic L1 prefix cache index, root pinning, and `StateArena` snapshot policy for
//! recurrent, sliding-window, and looped/Attention-Residual models.

use std::collections::HashMap;

use xedeek_core::arch::{ModelPlan, ResidualSpec, ScheduleSpec};
use xedeek_core::{fnv1a_64, ModelConfig};

use super::rewind::RewindKeepConfig;
use super::store::MIN_EXACT_PREFIX_LEN;
use crate::state::RingGeom;

/// Default maximum number of lightweight wrapping-state L1 snapshots retained in host RAM.
pub const DEFAULT_STATE_L1_SNAPSHOT_CAP: usize = 4;

/// Architecture, schedule, residual, ring-geometry, and routing fingerprint guarding L1 reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateArenaFingerprint {
    digest: u64,
    rings: [Option<RingGeom>; 2],
}

impl StateArenaFingerprint {
    #[must_use]
    pub(crate) fn new(
        model_name: &str,
        schedule: ScheduleSpec,
        residual: ResidualSpec,
        cfg: &ModelConfig,
        (max_ctx, num_visits, conv_ring_slots): (usize, usize, usize),
        (moe_top_p, moe_min_k): (f32, usize),
    ) -> Self {
        let top_k = cfg.moe.num_experts_per_tok.max(1) as usize;
        let norm_min_k = moe_min_k.clamp(1, top_k);
        let norm_top_p = if !moe_top_p.is_finite() || moe_top_p >= 1.0 || norm_min_k >= top_k {
            1.0f32.to_bits()
        } else {
            moe_top_p.clamp(0.01, 1.0).to_bits()
        };
        let (s_tag, s0, s1, s2) = match schedule {
            ScheduleSpec::Linear => (0u64, 0, 0, 0),
            ScheduleSpec::Looped {
                start,
                end,
                repeats,
            } => (1, u64::from(start), u64::from(end), u64::from(repeats)),
        };
        let (r_tag, r0, r1) = match residual {
            ResidualSpec::Standard => (0u64, 0, 0),
            ResidualSpec::AttnRes { block_size } => (1, u64::from(block_size), 0),
            ResidualSpec::DynamicHc {
                streams,
                lowrank,
                has_final_mixer,
            } => (
                2,
                (u64::from(streams) << 1) | u64::from(has_final_mixer),
                u64::from(lowrank),
            ),
            ResidualSpec::WideResidual { streams } => (3, u64::from(streams), 0),
        };
        let words = [
            s_tag,
            s0,
            s1,
            s2,
            r_tag,
            r0,
            r1,
            u64::from(cfg.num_hidden_layers),
            num_visits as u64,
            u64::from(cfg.hidden_size),
            u64::from(cfg.num_attention_heads),
            u64::from(cfg.num_key_value_heads),
            u64::from(cfg.head_dim),
            u64::from(cfg.mixer.swa_window_size),
            u64::from(cfg.mixer.global_attn_stride),
            max_ctx as u64,
            conv_ring_slots as u64,
            u64::from(norm_top_p),
            norm_min_k as u64,
        ];
        let mut buf = Vec::with_capacity(model_name.len() + 1 + words.len() * 8);
        buf.extend_from_slice(model_name.as_bytes());
        buf.push(0);
        for w in words {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        let swa = cfg.mixer.swa_window_size as usize;
        Self {
            digest: fnv1a_64(&buf),
            rings: [
                (conv_ring_slots > 0).then_some(RingGeom {
                    slots: conv_ring_slots,
                    taps: 4,
                }),
                (swa > 0).then_some(RingGeom {
                    slots: swa,
                    taps: swa,
                }),
            ],
        }
    }

    #[must_use]
    pub(crate) fn from_plan(
        model_name: &str,
        plan: &ModelPlan,
        cfg: &ModelConfig,
        dims: (usize, usize, usize),
        routing: (f32, usize),
    ) -> Self {
        Self::new(model_name, plan.schedule, plan.residual, cfg, dims, routing)
    }

    #[must_use]
    pub(crate) fn rings_intact(&self, keep_len: usize, high_water: usize) -> bool {
        self.rings
            .iter()
            .flatten()
            .all(|r| r.is_intact(keep_len, high_water))
    }
}

/// Outcome of querying [`StateArenaL1Cache::plan_restore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StateL1RestorePlan {
    ExactGreedy {
        cached_tokens: usize,
        next_token: i32,
    },
    LiveAppend {
        cached_tokens: usize,
    },
    LiveRewind {
        keep_tokens: usize,
        discarded_tokens: usize,
    },
    SnapshotRestore {
        id: u64,
        cached_tokens: usize,
    },
    Miss,
}

#[derive(Debug, Clone)]
struct SnapshotEntry {
    id: u64,
    tokens: Vec<i32>,
    last_used_seq: u64,
    pinned: bool,
}

/// Generic L1 prefix + root-pinned bounded-LRU `StateArena` snapshot index.
#[derive(Debug, Clone)]
pub(crate) struct StateArenaL1Cache {
    fingerprint: StateArenaFingerprint,
    live_tokens: Vec<i32>,
    kv_high_water: usize,
    last_next_argmax: Option<i32>,
    rewind_cfg: RewindKeepConfig,
    snapshots: Vec<SnapshotEntry>,
    max_snapshots: usize,
    next_id: u64,
    access_clock: u64,
    pinned_root_id: Option<u64>,
}

impl StateArenaL1Cache {
    #[must_use]
    pub(crate) fn new(fingerprint: StateArenaFingerprint) -> Self {
        Self::with_limits(
            fingerprint,
            RewindKeepConfig::default(),
            DEFAULT_STATE_L1_SNAPSHOT_CAP,
        )
    }

    #[must_use]
    pub(crate) fn with_limits(
        fingerprint: StateArenaFingerprint,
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
        }
    }

    pub(crate) fn evict_payloads(snaps: &mut HashMap<u64, Vec<u8>>, ids: Vec<u64>) {
        for id in ids {
            snaps.remove(&id);
        }
    }

    fn reset_live(&mut self) {
        self.live_tokens.clear();
        (self.kv_high_water, self.last_next_argmax) = (0, None);
    }

    pub(crate) fn clear_all(&mut self) -> Vec<u64> {
        self.reset_live();
        self.pinned_root_id = None;
        self.snapshots.drain(..).map(|e| e.id).collect()
    }

    pub(crate) fn sync_fingerprint(&mut self, current_fp: StateArenaFingerprint) -> Vec<u64> {
        if self.fingerprint == current_fp {
            Vec::new()
        } else {
            self.fingerprint = current_fp;
            self.clear_all()
        }
    }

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
            return self.reset_live();
        }
        self.live_tokens.truncate(pos_start);
        self.live_tokens.extend_from_slice(tokens);
        self.kv_high_water = self.kv_high_water.max(self.live_tokens.len());
        self.last_next_argmax = next_argmax;
    }

    pub(crate) fn record_decode(&mut self, pos: usize, token_id: i32, next_argmax: i32) {
        if pos != self.live_tokens.len() {
            return self.reset_live();
        }
        self.live_tokens.push(token_id);
        self.kv_high_water = self.kv_high_water.max(self.live_tokens.len());
        self.last_next_argmax = Some(next_argmax);
    }

    #[must_use]
    pub(crate) fn plan_restore(
        &self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
        current_fp: StateArenaFingerprint,
    ) -> StateL1RestorePlan {
        if current_fp != self.fingerprint || prompt_ids.is_empty() || self.live_tokens.is_empty() {
            return StateL1RestorePlan::Miss;
        }
        let lcp = self
            .live_tokens
            .iter()
            .zip(prompt_ids)
            .take_while(|(a, b)| a == b)
            .count();
        if lcp == 0 {
            return StateL1RestorePlan::Miss;
        }
        if !need_logits
            && lcp == prompt_ids.len()
            && lcp == self.live_tokens.len()
            && lcp == self.kv_high_water
            && lcp <= max_restore_tokens
        {
            if let Some(next_token) = self.last_next_argmax {
                return StateL1RestorePlan::ExactGreedy {
                    cached_tokens: lcp,
                    next_token,
                };
            }
        }
        let max_keep = lcp
            .min(max_restore_tokens)
            .min(prompt_ids.len().saturating_sub(1));
        if max_keep == 0 {
            return StateL1RestorePlan::Miss;
        }
        if max_keep == self.live_tokens.len() && max_keep == self.kv_high_water {
            return StateL1RestorePlan::LiveAppend {
                cached_tokens: max_keep,
            };
        }
        if self.fingerprint.rings_intact(max_keep, self.kv_high_water)
            && self.rewind_cfg.allows_rewind(self.kv_high_water, max_keep)
        {
            return StateL1RestorePlan::LiveRewind {
                keep_tokens: max_keep,
                discarded_tokens: self.kv_high_water - max_keep,
            };
        }
        self.snapshots
            .iter()
            .filter(|e| e.tokens.len() <= max_keep && prompt_ids.starts_with(&e.tokens))
            .max_by_key(|e| e.tokens.len())
            .map_or(StateL1RestorePlan::Miss, |s| {
                StateL1RestorePlan::SnapshotRestore {
                    id: s.id,
                    cached_tokens: s.tokens.len(),
                }
            })
    }

    pub(crate) fn commit_restore(&mut self, plan: StateL1RestorePlan) -> Vec<u64> {
        let (keep, prune) = match plan {
            StateL1RestorePlan::ExactGreedy { cached_tokens, .. } => {
                self.live_tokens.truncate(cached_tokens);
                return Vec::new();
            }
            StateL1RestorePlan::LiveAppend { cached_tokens } => (cached_tokens, false),
            StateL1RestorePlan::LiveRewind { keep_tokens, .. } => (keep_tokens, true),
            StateL1RestorePlan::SnapshotRestore { id, cached_tokens } => {
                self.access_clock = self.access_clock.wrapping_add(1);
                if let Some(e) = self.snapshots.iter_mut().find(|e| e.id == id) {
                    e.last_used_seq = self.access_clock;
                }
                self.kv_high_water = cached_tokens;
                (cached_tokens, true)
            }
            StateL1RestorePlan::Miss => return Vec::new(),
        };
        self.live_tokens.truncate(keep);
        self.last_next_argmax = None;
        if !prune {
            return Vec::new();
        }
        let mut evicted = Vec::new();
        self.snapshots.retain(|e| {
            let drop = e.tokens.len() > keep;
            if drop {
                if self.pinned_root_id == Some(e.id) {
                    self.pinned_root_id = None;
                }
                evicted.push(e.id);
            }
            !drop
        });
        evicted
    }

    pub(crate) fn reserve_snapshot(
        &mut self,
        tokens: &[i32],
        pin_as_root: bool,
    ) -> Option<(u64, Vec<u64>)> {
        if tokens.len() < MIN_EXACT_PREFIX_LEN || self.live_tokens.as_slice() != tokens {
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
            let victim = self
                .snapshots
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_used_seq)
                .map(|(i, _)| i)?;
            evicted.push(self.snapshots.swap_remove(victim).id);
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

    fn test_fp(moe_top_p: f32, loop_repeats: u32, block_size: u32) -> StateArenaFingerprint {
        let mut cfg = ModelConfig {
            num_hidden_layers: 24,
            hidden_size: 2304,
            num_attention_heads: 18,
            num_key_value_heads: 2,
            head_dim: 128,
            ..ModelConfig::default()
        };
        (
            cfg.mixer.swa_window_size,
            cfg.mixer.global_attn_stride,
            cfg.moe.num_experts_per_tok,
        ) = (64, 6, 8);
        StateArenaFingerprint::new(
            "looped-test-model",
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

    #[test]
    fn state_l1_cache_supports_append_exact_rewind_root_pin_and_fp_invalidation() {
        let fp = test_fp(1.0, 3, 6);
        let mut cache = StateArenaL1Cache::with_limits(fp, RewindKeepConfig::default(), 2);
        let sys: Vec<i32> = (1..33).collect();
        cache.record_prefill(0, &sys, None);
        let (root_id, ev0) = cache.reserve_snapshot(&sys, true).unwrap();
        assert_eq!(ev0, Vec::<u64>::new());

        let u1: Vec<i32> = (100..120).collect();
        cache.record_prefill(32, &u1, Some(500));
        let turn1 = [sys.as_slice(), &u1].concat();
        let (leaf1_id, _) = cache.reserve_snapshot(&turn1, false).unwrap();
        cache.record_decode(52, 500, 501);
        cache.record_decode(53, 501, 502);

        let exact_q = [turn1.as_slice(), &[500, 501]].concat();
        assert_eq!(
            cache.plan_restore(&exact_q, exact_q.len(), false, fp),
            StateL1RestorePlan::ExactGreedy {
                cached_tokens: 54,
                next_token: 502
            }
        );

        let turn2 = [exact_q.as_slice(), &[502, 600, 601]].concat();
        let p_append = cache.plan_restore(&turn2, turn2.len(), false, fp);
        assert_eq!(
            p_append,
            StateL1RestorePlan::LiveAppend { cached_tokens: 54 }
        );
        assert_eq!(cache.commit_restore(p_append), Vec::<u64>::new());
        cache.record_prefill(54, &turn2[54..], Some(700));
        assert_eq!(
            cache.reserve_snapshot(&turn2, false).unwrap().1,
            vec![leaf1_id]
        );

        let extra: Vec<i32> = (800..840).collect();
        cache.record_prefill(57, &extra, Some(999));
        let branch_q = [sys.as_slice(), &(2000..2012).collect::<Vec<_>>()].concat();
        let p_snap = cache.plan_restore(&branch_q, branch_q.len(), false, fp);
        assert_eq!(
            p_snap,
            StateL1RestorePlan::SnapshotRestore {
                id: root_id,
                cached_tokens: 32
            }
        );
        assert_eq!(cache.commit_restore(p_snap).len(), 1);

        assert_eq!(
            cache.plan_restore(&branch_q, branch_q.len(), false, test_fp(0.85, 3, 6)),
            StateL1RestorePlan::Miss
        );
        assert_eq!(
            cache.plan_restore(&branch_q, branch_q.len(), false, test_fp(1.0, 2, 6)),
            StateL1RestorePlan::Miss
        );
        assert_eq!(
            cache.plan_restore(&branch_q, branch_q.len(), false, test_fp(1.0, 3, 4)),
            StateL1RestorePlan::Miss
        );
        assert_eq!(cache.clear_all(), vec![root_id]);
    }
}
