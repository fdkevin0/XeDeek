//! VRAM calibration record persistence and device/driver fingerprint matching.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::util::impl_btree_store;
use crate::CoreError;

/// Persisted VRAM headroom calibration record stored in [`CalibrationStore`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct VramCalibrationRecord {
    /// GPU device name string (e.g. `"Intel(R) Arc(TM) A770 Graphics"`).
    pub device: String,
    /// Driver version fingerprint (e.g. `"1.6.37020"`).
    pub driver: String,
    /// Peak allocation observed without host eviction, in MiB.
    pub peak_no_evict_mb: usize,
    /// Recommended safe VRAM cap, in MiB.
    pub safe_cap_mb: usize,
}

impl VramCalibrationRecord {
    /// Returns `true` when device, driver, and `safe_cap_mb` are all populated.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        !self.device.is_empty() && !self.driver.is_empty() && self.safe_cap_mb > 0
    }

    /// Returns `true` if this record is valid and matches `cur_device` and `cur_driver`.
    #[must_use]
    pub fn matches(&self, cur_device: &str, cur_driver: &str) -> bool {
        self.is_valid() && self.device == cur_device && self.driver == cur_driver
    }
}

/// Outcome of matching a persisted [`VramCalibrationRecord`] against the active GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VramCalibrationLookupStatus {
    /// No valid calibration record was present.
    #[default]
    NotPresent,
    /// Calibration record matched the current device and driver.
    Matched,
    /// Calibration record was present but targeted a different device or driver.
    Mismatched,
}

/// Result of [`lookup_vram_calibration`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VramCalibrationLookupResult {
    /// Match status.
    pub status: VramCalibrationLookupStatus,
    /// Safe VRAM cap in bytes (`0` unless `status == Matched`).
    pub safe_cap_bytes: u64,
    /// Copy of the parsed calibration record, if present.
    pub record: VramCalibrationRecord,
}

/// Matches an optional calibration record against the active device and driver strings.
#[must_use]
pub fn lookup_vram_calibration(
    rec: Option<&VramCalibrationRecord>,
    cur_device: &str,
    cur_driver: &str,
) -> VramCalibrationLookupResult {
    let Some(r) = rec.filter(|r| r.is_valid()) else {
        return VramCalibrationLookupResult::default();
    };
    let (status, safe_cap_bytes) = if r.matches(cur_device, cur_driver) {
        (
            VramCalibrationLookupStatus::Matched,
            (r.safe_cap_mb as u64).saturating_mul(1024 * 1024),
        )
    } else {
        (VramCalibrationLookupStatus::Mismatched, 0)
    };
    VramCalibrationLookupResult {
        status,
        safe_cap_bytes,
        record: r.clone(),
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CalibrationStoreFile {
    records: Vec<VramCalibrationRecord>,
}

/// Persistent v2 VRAM calibration store (`$XDG_STATE_HOME/xedeek/calibration.json`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CalibrationStore {
    records: BTreeMap<(String, String), VramCalibrationRecord>,
}

impl_btree_store!(
    @records CalibrationStore, records, VramCalibrationRecord,
    "CalibrationStore",
    key: |r: &VramCalibrationRecord| (r.device.clone(), r.driver.clone()),
    valid: VramCalibrationRecord::is_valid,
    invalid_msg: "calibration record requires non-empty device, driver, and safe_cap_mb > 0",
    to_file: |records| CalibrationStoreFile { records },
    from_file: |text| Ok(serde_json::from_str::<CalibrationStoreFile>(text)?.records),
);

impl CalibrationStore {
    /// Returns the stored record matching `(device, driver)`, if any.
    #[must_use]
    pub fn get(&self, device: &str, driver: &str) -> Option<&VramCalibrationRecord> {
        self.records.get(&(device.to_owned(), driver.to_owned()))
    }

    /// Matches `(device, driver)` against stored records.
    #[must_use]
    pub fn lookup(&self, device: &str, driver: &str) -> VramCalibrationLookupResult {
        if let Some(rec) = self.get(device, driver) {
            return lookup_vram_calibration(Some(rec), device, driver);
        }
        let fallback = self
            .records
            .values()
            .find(|r| r.device == device)
            .or_else(|| self.records.values().next());
        lookup_vram_calibration(fallback, device, driver)
    }

    /// Removes the record for `(device, driver)`, returning it if present.
    pub fn remove(&mut self, device: &str, driver: &str) -> Option<VramCalibrationRecord> {
        self.records.remove(&(device.to_owned(), driver.to_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(device: &str, driver: &str, safe_cap_mb: usize) -> VramCalibrationRecord {
        VramCalibrationRecord {
            device: device.into(),
            driver: driver.into(),
            peak_no_evict_mb: safe_cap_mb + 256,
            safe_cap_mb,
        }
    }

    #[test]
    fn calibration_store_round_trips_and_looks_up_by_device_and_driver() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("calibration.json");

        let empty = CalibrationStore::load_or_empty(&path).unwrap();
        assert!(empty.is_empty());
        assert_eq!(
            empty.lookup("Arc A770", "1.6.37020").status,
            VramCalibrationLookupStatus::NotPresent
        );

        let mut store = CalibrationStore::new();
        let rec_old = sample_record("Arc A770", "1.6.36000", 15200);
        let rec_new = sample_record("Arc A770", "1.6.37020", 15552);
        let rec_other = sample_record("Arc B580", "1.6.37020", 11264);

        store.upsert(rec_old.clone()).unwrap();
        store.upsert(rec_new.clone()).unwrap();
        store.upsert(rec_other.clone()).unwrap();
        assert_eq!(store.len(), 3);

        store.save(&path).unwrap();
        let loaded = CalibrationStore::load(&path).unwrap();
        assert_eq!(loaded, store);
        assert_eq!(loaded.get("Arc A770", "1.6.37020"), Some(&rec_new));

        let matched = loaded.lookup("Arc A770", "1.6.37020");
        assert_eq!(matched.status, VramCalibrationLookupStatus::Matched);
        assert_eq!(matched.safe_cap_bytes, 15552 * 1024 * 1024);

        let mismatched = loaded.lookup("Arc A770", "1.6.99999");
        assert_eq!(mismatched.status, VramCalibrationLookupStatus::Mismatched);
        assert_eq!(mismatched.safe_cap_bytes, 0);
        assert_eq!(mismatched.record.device, "Arc A770");
    }

    #[test]
    fn calibration_store_rejects_invalid_records_and_supports_overwrite_and_remove() {
        let mut store = CalibrationStore::new();
        assert!(store.upsert(sample_record("", "1.0", 1024)).is_err());
        assert!(store.upsert(sample_record("Arc A770", "", 1024)).is_err());
        assert!(store.upsert(sample_record("Arc A770", "1.0", 0)).is_err());

        store
            .upsert(sample_record("Arc A770", "1.0", 15000))
            .unwrap();
        store
            .upsert(sample_record("Arc A770", "1.0", 15400))
            .unwrap();
        assert_eq!(store.len(), 1);
        assert_eq!(store.get("Arc A770", "1.0").unwrap().safe_cap_mb, 15400);
        assert_eq!(store.remove("Arc A770", "1.0").unwrap().safe_cap_mb, 15400);
        assert!(store.is_empty());
    }
}
