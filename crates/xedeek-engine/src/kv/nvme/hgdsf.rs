//! Value-weighted H-GDSF utility scoring and sliding-TTL expiry policy.

use crate::kv::nvme::format::{DiskCheckpointMeta, PrefixHash};

/// Half-life (6 hours) for hit-count decay so stale high-hit entries do not
/// starve fresh sessions across a 72-hour TTL window.
const HGDSF_HALF_LIFE_SECS: f64 = 21_600.0;

const fn ref_epoch_s(meta: &DiskCheckpointMeta) -> i64 {
    if meta.last_access_epoch_s != 0 {
        meta.last_access_epoch_s
    } else {
        meta.created_epoch_s
    }
}

/// Returns `true` if `meta` has exceeded `ttl_seconds` since its last access (or creation).
pub const fn is_expired(meta: &DiskCheckpointMeta, now_s: i64, ttl_seconds: i64) -> bool {
    ttl_seconds > 0 && now_s.saturating_sub(ref_epoch_s(meta)) > ttl_seconds
}

/// Computes the aged H-GDSF utility score `U(e) = (effective_hits * tokens) / bytes`.
pub fn hgdsf_utility(meta: &DiskCheckpointMeta, now_s: i64) -> f64 {
    let age_s = now_s.saturating_sub(ref_epoch_s(meta)).max(0) as f64;
    let eff = 1.0 + f64::from(meta.hit_count) * (-age_s / HGDSF_HALF_LIFE_SECS).exp2();
    (eff * f64::from(meta.token_count.max(1))) / (meta.payload_bytes.max(1) as f64)
}

/// Selects the lowest-utility eviction victim, skipping `protected_hash`.
///
/// Breaks ties by oldest `last_access_epoch_s`, `created_epoch_s`, then smallest [`PrefixHash`].
pub fn select_eviction_victim<'a>(
    entries: impl Iterator<Item = (&'a PrefixHash, &'a DiskCheckpointMeta)>,
    now_s: i64,
    protected_hash: Option<PrefixHash>,
) -> Option<PrefixHash> {
    entries
        .filter(|&(&h, _)| protected_hash != Some(h))
        .map(|(&h, m)| {
            (
                hgdsf_utility(m, now_s),
                (m.last_access_epoch_s, m.created_epoch_s, h),
            )
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
        .map(|(_, (_, _, h))| h)
}
