//! Thin 2-bank ping-pong PCIe cold-expert wave executor overlapped concurrently with
//! Zen 4 AVX-512 sparse tail execution for both `M <= 512` and `LBL`, driven by
//! [`super::plan::PcieWaveSchedule`].

mod lbl;
mod runner;
mod staging;
#[cfg(test)]
mod tests;

pub(crate) use lbl::lbl_phase_b;
pub(super) use runner::run_chunk_cold_waves;
pub(crate) use runner::run_cold_waves;
#[cfg(test)]
pub(super) use staging::stage_wave_bytes;
pub(crate) use staging::{max_lbl_window_tokens, ColdWaveEnv, ColdWaveMode, LblHostWorkspace};
pub(super) use staging::{
    packed_can_stream, read_prefill_gpu_min_toks_env, split_prefill_uses_waves, PcieDsts,
    SplitWaveStaging, WaveStagingRef, SPLIT_WAVE_MIN_M,
};
