//! Persistent expert hotness rankings and lifetime counts (`XDHOT01`/`XDHOT02`).

use std::fs;
use std::path::{Path, PathBuf};

use half::f16;

use crate::policy::ExpertResidencyTracker;
use crate::EngineError;

const HOT_ORDER_MAGIC_V1: [u8; 8] = *b"XDHOT01\0";
const HOT_ORDER_MAGIC_V2: [u8; 8] = *b"XDHOT02\0";

/// Computes the deterministic `<cache_dir>/hot_order_<hex>.bin` path keyed on `manifest.fingerprint`.
#[must_use]
pub(crate) fn hot_order_cache_path(cache_dir: &Path, fingerprint: &str) -> PathBuf {
    cache_dir.join(format!("hot_order_{fingerprint}.bin"))
}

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
    let is_v2 = match &raw[..8] {
        m if m == HOT_ORDER_MAGIC_V1 => false,
        m if m == HOT_ORDER_MAGIC_V2 => true,
        _ => return None,
    };
    let hl = u32::from_le_bytes(raw[8..12].try_into().ok()?) as usize;
    let he = u32::from_le_bytes(raw[12..16].try_into().ok()?) as usize;
    if hl != num_layers || he != num_experts || (is_v2 && raw.len() != v2_len) {
        return None;
    }
    let (mut orders, mut seen) = (vec![0u32; total], vec![0usize; num_experts]);
    for (i, (dst, &chunk)) in orders
        .iter_mut()
        .zip(raw[16..v1_len].as_chunks::<4>().0)
        .enumerate()
    {
        let (eid, l_tag) = (u32::from_le_bytes(chunk), (i / num_experts) + 1);
        if (eid as usize) >= num_experts || seen[eid as usize] == l_tag {
            return None;
        }
        seen[eid as usize] = l_tag;
        *dst = eid;
    }
    let counts_by_eid = is_v2.then(|| {
        let mut counts = vec![0u64; total];
        for (i, (&eid, &chunk)) in orders
            .iter()
            .zip(raw[v1_len..v2_len].as_chunks::<8>().0)
            .enumerate()
        {
            counts[(i / num_experts) * num_experts + (eid as usize)] = u64::from_le_bytes(chunk);
        }
        counts
    });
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
    parse_persisted_hot_order(&fs::read(path).ok()?, num_layers, num_experts)
}

/// Atomically persists expert rank order and lifetime hit counts (`XDHOT02`).
pub(crate) fn save_persisted_hot_order(
    path: &Path,
    residency: &ExpertResidencyTracker,
) -> Result<(), EngineError> {
    let (nl, ne) = (residency.num_layers(), residency.num_experts());
    let total = (nl as usize) * (ne as usize);
    let mut buf = Vec::with_capacity(16 + total * 12);
    buf.extend_from_slice(&HOT_ORDER_MAGIC_V2);
    buf.extend_from_slice(&nl.to_le_bytes());
    buf.extend_from_slice(&ne.to_le_bytes());

    let (mut counts, mut rank) = (
        Vec::with_capacity(total * 8),
        Vec::with_capacity(ne as usize),
    );
    for l in 0..nl {
        rank.clear();
        rank.extend(0..ne);
        rank.sort_unstable_by_key(|&e| {
            (
                std::cmp::Reverse(residency.lifetime_expert_hits(l, e)),
                std::cmp::Reverse(residency.slot_of(l, e).is_ok_and(|s| s >= 0)),
                std::cmp::Reverse(residency.freq(l, e).unwrap_or(0)),
                e,
            )
        });
        for &eid in &rank {
            buf.extend_from_slice(&eid.to_le_bytes());
            counts.extend_from_slice(&residency.lifetime_expert_hits(l, eid).to_le_bytes());
        }
    }
    buf.extend_from_slice(&counts);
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
    let ord = p.orders.get(start..start.checked_add(num_experts)?)?;
    if let Some(counts) = p
        .counts_by_eid
        .as_ref()
        .and_then(|c| c.get(start..start + num_experts))
    {
        if counts.iter().any(|&v| v > 0) {
            let mut rank_hint = vec![usize::MAX; num_experts];
            for (pos, &eid) in ord.iter().enumerate() {
                if let Some(slot) = rank_hint.get_mut(eid as usize) {
                    *slot = pos;
                }
            }
            let mut order: Vec<u32> = (0..num_experts as u32).collect();
            order.sort_unstable_by_key(|&e| {
                (
                    std::cmp::Reverse(counts[e as usize]),
                    rank_hint[e as usize],
                    e,
                )
            });
            return Some(order);
        }
        return ord
            .iter()
            .enumerate()
            .any(|(i, &e)| e as usize != i)
            .then(|| ord.to_vec());
    }
    Some(ord.to_vec())
}

/// Seeds `residency` hot order for `layer` from persisted `XDHOT01`/`XDHOT02` data, or falls back
/// to descending router bias / router weight L2 norm.
pub(crate) fn seed_layer_hot_order(
    residency: &mut ExpertResidencyTracker,
    layer: usize,
    num_experts: usize,
    hidden: usize,
    rw_f16_bytes: &[u8],
    rb_f32: Option<&[f32]>,
    persisted: Option<&PersistedHotOrder>,
) -> Result<(), EngineError> {
    let partition_promotable = |order: &mut Vec<u32>| {
        if !residency.non_promotable_slice(layer as u32).is_empty() {
            let (mut keep, mut cold): (Vec<u32>, Vec<u32>) = order
                .iter()
                .copied()
                .partition(|&e| !residency.is_non_promotable(layer as u32, e as usize));
            keep.append(&mut cold);
            *order = keep;
        }
    };
    if let Some(mut order) = resolve_persisted_layer_order(layer, num_experts, persisted) {
        partition_promotable(&mut order);
        residency.init_hot_order(layer as u32, &order)?;
        return Ok(());
    }
    let scores: Vec<f32> = if let Some(rb) = rb_f32.filter(|b| b.len() >= num_experts) {
        rb[..num_experts].to_vec()
    } else {
        (0..num_experts)
            .map(|e| {
                let row = &rw_f16_bytes[e * hidden * 2..(e + 1) * hidden * 2];
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16::from_bits(u16::from_le_bytes(*c)).to_f32().powi(2))
                    .sum()
            })
            .collect()
    };
    let mut order: Vec<u32> = (0..num_experts as u32).collect();
    order.sort_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    partition_promotable(&mut order);
    residency.init_heuristic_hot_order(layer as u32, &order)?;
    Ok(())
}

/// Loads any persisted hot-order cache under `kv_cache_dir`, initializes [`ExpertResidencyTracker`],
/// and seeds lifetime counts when persisted counts exist.
pub(crate) fn init_eplb_residency(
    kv_cache_dir: Option<&Path>,
    fingerprint: &str,
    num_layers: usize,
    num_experts: usize,
    cfg: super::residency::ExpertResidencyConfig,
) -> Result<
    (
        Option<PathBuf>,
        Option<PersistedHotOrder>,
        ExpertResidencyTracker,
    ),
    EngineError,
> {
    let path = kv_cache_dir.map(|d| hot_order_cache_path(d, fingerprint));
    let persisted = path
        .as_deref()
        .and_then(|p| try_load_persisted_hot_order(p, num_layers, num_experts));
    let mut residency = ExpertResidencyTracker::new(cfg)?;
    if let Some(counts) = persisted.as_ref().and_then(|p| p.counts_by_eid.as_deref()) {
        residency.seed_lifetime_counts(counts, 10_000_000);
    }
    Ok((path, persisted, residency))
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
