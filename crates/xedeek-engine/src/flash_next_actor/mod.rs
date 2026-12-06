//! `FlashNextRunner` GPU actor and continuous-batching scheduler.
//!
//! Strictly L4: depends downward on `common_exec` (L0), `dflash2` (L1),
//! `flash_next` (L2b), and `prefix_cache` (L3).

pub(crate) mod runner;
pub(crate) mod scheduler;

use xedeek_runtime::api::GenMetrics;

use crate::prefix_cache::spec_runner::SpecRunOutput;

pub use runner::FlashNextRunner;

/// Copies speculative execution stats into `GenMetrics`.
pub(crate) fn fill_spec_metrics(metrics: &mut GenMetrics, out: SpecRunOutput) {
    metrics.generated = out.generated;
    metrics.cache_tier = out.cache_tier;
    metrics.cached_tokens = out.cached_tokens as i32;
    metrics.prefix_restore_ms = out.restore_ms;
    metrics.prefill_ms = out.stats.prefill_ms;
    metrics.decode_ms = out.stats.decode_ms;
    metrics.draft_ms = out.stats.draft_ms;
    metrics.k_hist = out.stats.k_choice_counts;
    metrics.cancelled = out.stats.cancelled;
    metrics.verify_rounds = out.stats.verify_rounds;
    metrics.spec_proposed_tokens = out.stats.total_draft_proposed as u64;
    metrics.spec_accepted_tokens = out.stats.total_draft_accepted as u64;
    if out.stats.total_draft_proposed > 0 {
        metrics.accept_rate =
            (out.stats.total_draft_accepted as f64) / (out.stats.total_draft_proposed as f64);
    }
    if out.stats.verify_rounds > 0 {
        let r = out.stats.verify_rounds as f64;
        metrics.avg_k = (out.stats.total_draft_proposed as f64) / r;
        metrics.tokens_per_step = (out.stats.total_emitted as f64) / r;
        metrics.ms_per_step = out.stats.decode_ms / r;
    }
    metrics.tok_s = crate::compute_decode_tok_s(metrics.generated.len(), out.stats.decode_ms);
}
