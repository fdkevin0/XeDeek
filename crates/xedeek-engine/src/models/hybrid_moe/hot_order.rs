//! Persistent `hot_order_<fingerprint>.bin` (`XDHOT01`/`XDHOT02`) load/save and initial
//! router-norm seeding.

use std::path::{Path, PathBuf};

use crate::policy::ExpertResidencyTracker;
use half::f16;

pub(crate) use crate::flash_next::prep::hot_order::{
    resolve_persisted_layer_order, try_load_persisted_hot_order, PersistedHotOrder,
};
use crate::EngineError;

/// Computes the deterministic `<cache_dir>/hot_order_<hex>.bin` path keyed on `manifest.fingerprint`.
#[must_use]
pub(crate) fn hot_order_cache_path(cache_dir: &Path, fingerprint: &str) -> PathBuf {
    cache_dir.join(format!("hot_order_{fingerprint}.bin"))
}

/// Seeds `residency` hot order using: (1) persisted `hot_order_<hex>.bin`, or
/// (2) descending router bias / router weight L2 norm.
pub(crate) fn seed_layer_hot_order(
    residency: &mut ExpertResidencyTracker,
    layer: usize,
    num_experts: usize,
    hidden: usize,
    rw_f16_bytes: &[u8],
    rb_f32: Option<&[f32]>,
    persisted: Option<&PersistedHotOrder>,
) -> Result<(), EngineError> {
    if let Some(order) = resolve_persisted_layer_order(layer, num_experts, persisted) {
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
                    .map(|c| {
                        let v = f16::from_bits(u16::from_le_bytes(*c)).to_f32();
                        v * v
                    })
                    .sum::<f32>()
            })
            .collect()
    };
    let mut order: Vec<u32> = (0..num_experts as u32).collect();
    order.sort_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(a.cmp(&b))
    });
    residency.init_heuristic_hot_order(layer as u32, &order)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::prep::hot_order::save_persisted_hot_order;
    use crate::policy::ExpertResidencyConfig;
    use std::fs;

    #[test]
    fn persisted_hot_order_v2_roundtrips_and_validates() {
        let cfg = ExpertResidencyConfig {
            num_layers: 2,
            num_experts: 4,
            hot_capacity: 2,
            ..Default::default()
        };
        let mut tracker = ExpertResidencyTracker::new(cfg).unwrap();
        tracker.init_hot_order(0, &[3, 1, 2, 0]).unwrap();
        tracker.init_hot_order(1, &[2, 0, 1, 3]).unwrap();
        tracker.record_decode_round(0, &[3, 3, 1], 1, 3).unwrap();
        tracker.record_decode_round(1, &[2, 0, 0, 0], 1, 4).unwrap();

        let dir =
            std::env::temp_dir().join(format!("xedeek_hot_order_test_{}", std::process::id()));
        let path = hot_order_cache_path(&dir, "deadbeef");
        save_persisted_hot_order(&path, &tracker).unwrap();

        let loaded = try_load_persisted_hot_order(&path, 2, 4).expect("load saved v2");
        assert_eq!(&loaded.orders[0..4], &[3, 1, 0, 2]);
        assert_eq!(&loaded.orders[4..8], &[0, 2, 1, 3]);
        let counts = loaded.counts_by_eid.expect("v2 counts");
        assert_eq!(counts[3], 2);
        assert_eq!(counts[1], 1);
        assert_eq!(counts[4], 3);
        assert_eq!(counts[4 + 2], 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
