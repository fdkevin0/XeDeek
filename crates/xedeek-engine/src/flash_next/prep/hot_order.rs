//! Persistent expert hotness rankings and lifetime counts (`XDHOT01`/`XDHOT02`).

use std::fs;
use std::path::Path;

use crate::policy::ExpertResidencyTracker;

use crate::EngineError;

const HOT_ORDER_MAGIC_V1: [u8; 8] = *b"XDHOT01\0";
const HOT_ORDER_MAGIC_V2: [u8; 8] = *b"XDHOT02\0";

/// Loaded persisted expert hotness order (`[num_layers, num_experts]`) and optional lifetime counts.
pub(crate) struct PersistedHotOrder {
    pub(crate) orders: Vec<u32>,
    pub(crate) counts_by_eid: Option<Vec<u64>>,
}

/// Parses and validates an `XDHOT01` or `XDHOT02` payload for `(num_layers, num_experts)`.
pub(crate) fn parse_persisted_hot_order(
    raw: &[u8],
    num_layers: usize,
    num_experts: usize,
) -> Option<PersistedHotOrder> {
    let total = num_layers.checked_mul(num_experts)?;
    let v1_len = 16usize.checked_add(total.checked_mul(4)?)?;
    let v2_len = v1_len.checked_add(total.checked_mul(8)?)?;
    if raw.len() < v1_len {
        return None;
    }
    let magic: [u8; 8] = raw[..8].try_into().ok()?;
    let is_v1 = magic == HOT_ORDER_MAGIC_V1;
    let is_v2 = magic == HOT_ORDER_MAGIC_V2;
    if !is_v1 && !is_v2 {
        return None;
    }
    let hl = u32::from_le_bytes(raw[8..12].try_into().ok()?) as usize;
    let he = u32::from_le_bytes(raw[12..16].try_into().ok()?) as usize;
    if hl != num_layers || he != num_experts {
        return None;
    }
    if is_v2 && raw.len() != v2_len {
        return None;
    }
    let mut orders = vec![0u32; total];
    let mut seen = vec![0usize; num_experts];
    for (i, dst) in orders.iter_mut().enumerate() {
        let eid = u32::from_le_bytes(raw[16 + i * 4..20 + i * 4].try_into().ok()?);
        let l_tag = (i / num_experts) + 1;
        if (eid as usize) >= num_experts || seen[eid as usize] == l_tag {
            return None;
        }
        seen[eid as usize] = l_tag;
        *dst = eid;
    }
    let counts_by_eid = if is_v2 {
        let mut counts = vec![0u64; total];
        for (i, &eid) in orders.iter().enumerate() {
            let off = v1_len + i * 8;
            let cnt = u64::from_le_bytes(raw[off..off + 8].try_into().ok()?);
            let l = i / num_experts;
            counts[l * num_experts + (eid as usize)] = cnt;
        }
        Some(counts)
    } else {
        None
    };
    Some(PersistedHotOrder {
        orders,
        counts_by_eid,
    })
}

/// Attempts to load and validate a persisted `XDHOT01` or `XDHOT02` file.
pub(crate) fn try_load_persisted_hot_order(
    path: &Path,
    num_layers: usize,
    num_experts: usize,
) -> Option<PersistedHotOrder> {
    let raw = fs::read(path).ok()?;
    parse_persisted_hot_order(&raw, num_layers, num_experts)
}

/// Atomically persists expert rank order and lifetime hit counts (`XDHOT02`).
pub(crate) fn save_persisted_hot_order(
    path: &Path,
    residency: &ExpertResidencyTracker,
) -> Result<(), EngineError> {
    let num_layers = residency.num_layers();
    let num_experts = residency.num_experts();
    let n_layers = num_layers as usize;
    let ne = num_experts as usize;
    let total = n_layers * ne;
    let mut buf = Vec::with_capacity(16 + total * 12);
    buf.extend_from_slice(&HOT_ORDER_MAGIC_V2);
    buf.extend_from_slice(&num_layers.to_le_bytes());
    buf.extend_from_slice(&num_experts.to_le_bytes());

    let mut layer_orders = Vec::with_capacity(total);
    let mut layer_counts = Vec::with_capacity(total);
    let mut rank: Vec<u32> = Vec::with_capacity(ne);
    for l in 0..num_layers {
        rank.clear();
        rank.extend(0..num_experts);
        rank.sort_unstable_by(|&a, &b| {
            let la = residency.lifetime_expert_hits(l, a);
            let lb = residency.lifetime_expert_hits(l, b);
            let ha = residency.slot_of(l, a).is_ok_and(|s| s >= 0);
            let hb = residency.slot_of(l, b).is_ok_and(|s| s >= 0);
            let fa = residency.freq(l, a).unwrap_or(0);
            let fb = residency.freq(l, b).unwrap_or(0);
            lb.cmp(&la)
                .then_with(|| hb.cmp(&ha))
                .then_with(|| fb.cmp(&fa))
                .then_with(|| a.cmp(&b))
        });
        for &eid in &rank {
            layer_orders.push(eid);
            layer_counts.push(residency.lifetime_expert_hits(l, eid));
        }
    }
    for eid in layer_orders {
        buf.extend_from_slice(&eid.to_le_bytes());
    }
    for cnt in layer_counts {
        buf.extend_from_slice(&cnt.to_le_bytes());
    }

    xedeek_core::write_atomic(path, &buf)?;
    Ok(())
}

/// Resolves a persisted hot-expert rank permutation for `global_layer`, returning `None` if unseeded.
pub(crate) fn resolve_persisted_layer_order(
    global_layer: usize,
    num_experts: usize,
    persisted: Option<&PersistedHotOrder>,
) -> Option<Vec<u32>> {
    let p = persisted?;
    let start = global_layer.checked_mul(num_experts)?;
    let end = start.checked_add(num_experts)?;
    if let Some(counts) = p.counts_by_eid.as_ref().and_then(|c| c.get(start..end)) {
        if counts.iter().any(|&v| v > 0) {
            let mut rank_hint = vec![usize::MAX; num_experts];
            if let Some(ord) = p.orders.get(start..end) {
                for (pos, &eid) in ord.iter().enumerate() {
                    if (eid as usize) < num_experts {
                        rank_hint[eid as usize] = pos;
                    }
                }
            }
            let mut order: Vec<u32> = (0..num_experts as u32).collect();
            order.sort_unstable_by(|&a, &b| {
                counts[b as usize]
                    .cmp(&counts[a as usize])
                    .then_with(|| rank_hint[a as usize].cmp(&rank_hint[b as usize]))
                    .then_with(|| a.cmp(&b))
            });
            return Some(order);
        }
        // All-zero counts in XDHOT02: honor `orders` only when it is a non-identity ranking.
        let slice = p.orders.get(start..end)?;
        if slice.iter().enumerate().any(|(i, &e)| e as usize != i) {
            return Some(slice.to_vec());
        }
        return None;
    }
    p.orders.get(start..end).map(<[u32]>::to_vec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::ExpertResidencyConfig;

    #[test]
    fn persisted_counts_roundtrip_and_seed_hot_order() {
        let dir =
            std::env::temp_dir().join(format!("xedeek_fn_hot_order_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("hot_order.bin");

        let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 2,
            num_experts: 4,
            hot_capacity: 2,
            ..Default::default()
        })
        .unwrap();
        tracker.init_hot_order(0, &[0, 1, 2, 3]).unwrap();
        tracker.init_hot_order(1, &[0, 1, 2, 3]).unwrap();
        tracker.record_decode_round(0, &[3, 3, 2], 1, 3).unwrap();
        tracker.record_decode_round(1, &[2, 2, 1], 1, 3).unwrap();
        save_persisted_hot_order(&path, &tracker).unwrap();

        let loaded = try_load_persisted_hot_order(&path, 2, 4).expect("load 2-layer XDHOT02");
        assert_eq!(
            resolve_persisted_layer_order(0, 4, Some(&loaded)).unwrap()[..2],
            [3, 2]
        );
        assert_eq!(
            resolve_persisted_layer_order(1, 4, Some(&loaded)).unwrap()[..2],
            [2, 1]
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
