//! Persistent `hot_order_<fingerprint>.bin` (`XDHOT01`/`XDHOT02`) load/save and initial
//! router-norm seeding.

use std::path::{Path, PathBuf};

pub(crate) use crate::flash_next::prep::hot_order::{
    seed_layer_hot_order, try_load_persisted_hot_order,
};

/// Computes the deterministic `<cache_dir>/hot_order_<hex>.bin` path keyed on `manifest.fingerprint`.
#[must_use]
pub(crate) fn hot_order_cache_path(cache_dir: &Path, fingerprint: &str) -> PathBuf {
    cache_dir.join(format!("hot_order_{fingerprint}.bin"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::prep::hot_order::save_persisted_hot_order;
    use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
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
