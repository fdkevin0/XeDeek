//! Live Intel Arc A770 integration tests proving zero-SYCL `.zebin` ESIMD execution.
//!
//! Run on an A770 host with:
//! `XEDEEK_KERNELS_DIR=$PWD/kernels cargo test -p xedeek-gpu --test a770_live_zebin -- --ignored`

#[path = "../common/mod.rs"]
mod common;
mod core_ops;
mod dense_quant;
mod dhc_gdn_gqa;
mod harness;
mod lowbit;
mod moe_hc_router;
mod nvfp4_swa_mla;
mod refs;
mod w4a16_g32_asym;
mod wide_hybrid;
