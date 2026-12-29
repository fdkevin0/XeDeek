//! Standalone speculative drafter runtimes (`DFlash2` and `EAGLE-3`).

pub(crate) mod dflash2;
pub(crate) mod eagle3;
pub(crate) mod eagle3_spec {
    pub(crate) use super::eagle3::{Eagle3PrefillResult, Eagle3Target};
}
