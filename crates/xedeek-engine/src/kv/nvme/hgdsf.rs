//! Value-weighted H-GDSF utility scoring and sliding-TTL expiry policy.

use crate::kv::nvme::format::{DiskCheckpointMeta, PrefixHash};

/// Half-life (6 hours) for hit-count decay so stale high-hit entries do not
/// starve fresh sessions across a 72-hour TTL window.
const HGDSF_HALF_LIFE_SECS: f64 = 21_600.0;

/// Returns `true` if `meta` has exceeded `ttl_seconds` since its last access
/// (or creation if `last_access_epoch_s == 0`).
#[must_use]
pub const fn is_expired(meta: &DiskCheckpointMeta, now_s: i64, ttl_seconds: i64) -> bool {
    if ttl_seconds <= 0 {
        return false;
    }
    let ref_s = if meta.last_access_epoch_s != 0 {
        meta.last_access_epoch_s
    } else {
        meta.created_epoch_s
    };
    now_s.saturating_sub(ref_s) > ttl_seconds
}

/// Computes the aged H-GDSF utility score `U(e) = (effective_hits * tokens) / bytes`.
#[must_use]
pub fn hgdsf_utility(meta: &DiskCheckpointMeta, now_s: i64) -> f64 {
    let ref_s = if meta.last_access_epoch_s != 0 {
        meta.last_access_epoch_s
    } else {
        meta.created_epoch_s
    };
    let age_s = now_s.saturating_sub(ref_s).max(0) as f64;
    let effective_hits = 1.0 + f64::from(meta.hit_count) * (-age_s / HGDSF_HALF_LIFE_SECS).exp2();
    let tokens = f64::from(meta.token_count.max(1));
    let bytes = (meta.payload_bytes.max(1)) as f64;
    (effective_hits * tokens) / bytes
}

/// Selects the lowest-utility eviction victim, skipping `protected_hash`.
///
/// Breaks ties by oldest `last_access_epoch_s`, then oldest `created_epoch_s`,
/// then lexicographically smallest [`PrefixHash`].
#[must_use]
pub fn select_eviction_victim<'a>(
    entries: impl Iterator<Item = (&'a PrefixHash, &'a DiskCheckpointMeta)>,
    now_s: i64,
    protected_hash: Option<PrefixHash>,
) -> Option<PrefixHash> {
    let mut best: Option<(PrefixHash, f64, &DiskCheckpointMeta)> = None;

    for (&hash, meta) in entries {
        if protected_hash == Some(hash) {
            continue;
        }
        let u = hgdsf_utility(meta, now_s);
        let replace = match best {
            None => true,
            Some((best_hash, best_u, best_meta)) => {
                let cmp = u.total_cmp(&best_u);
                cmp.is_lt()
                    || (cmp.is_eq()
                        && (meta.last_access_epoch_s < best_meta.last_access_epoch_s
                            || (meta.last_access_epoch_s == best_meta.last_access_epoch_s
                                && (meta.created_epoch_s < best_meta.created_epoch_s
                                    || (meta.created_epoch_s == best_meta.created_epoch_s
                                        && hash < best_hash)))))
            }
        };
        if replace {
            best = Some((hash, u, meta));
        }
    }
    best.map(|(h, _, _)| h)
}
