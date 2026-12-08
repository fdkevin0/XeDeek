//! Deterministic Sink + Sliding Window KV address mapper for Draft models.
//!
//! Keeps Draft KV bounded to `sink_tokens + window_tokens` slots regardless of Target length.

use crate::kv::error::KvError;

/// Alignment granularity required for Draft KV sink and window token counts.
pub const DRAFT_KV_ALIGN_TOKENS: usize = 64;

/// Deterministic Sink + Sliding Window KV address mapper.
///
/// # Example
///
/// ```
/// use xedeek_engine::kv::DraftKvWindow;
///
/// let win = DraftKvWindow::default();
/// win.validate().unwrap();
/// assert_eq!(win.capacity(), 4352);
/// assert_eq!(win.physical_slot(0), 0);
/// assert_eq!(win.physical_slot(4352), 256);
/// assert_eq!(win.active_kv_len(32768), 4352);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftKvWindow {
    /// Number of attention-sink tokens pinned at the start of the sequence.
    pub sink_tokens: usize,
    /// Number of sliding-window tokens after the sink region.
    pub window_tokens: usize,
}

impl Default for DraftKvWindow {
    fn default() -> Self {
        Self {
            sink_tokens: 256,
            window_tokens: 4096,
        }
    }
}

impl DraftKvWindow {
    /// Creates a new `DraftKvWindow` and validates its invariants.
    pub fn new(sink_tokens: usize, window_tokens: usize) -> Result<Self, KvError> {
        let win = Self {
            sink_tokens,
            window_tokens,
        };
        win.validate()?;
        Ok(win)
    }

    /// Total physical KV slots (`sink_tokens + window_tokens`).
    pub const fn capacity(&self) -> usize {
        self.sink_tokens + self.window_tokens
    }

    /// Validates that `window_tokens > 0` and both fields are multiples of 64.
    pub fn validate(&self) -> Result<(), KvError> {
        let (sink_tokens, window_tokens) = (self.sink_tokens, self.window_tokens);
        if window_tokens == 0
            || !sink_tokens.is_multiple_of(DRAFT_KV_ALIGN_TOKENS)
            || !window_tokens.is_multiple_of(DRAFT_KV_ALIGN_TOKENS)
        {
            return Err(KvError::DraftWindowInvalid {
                sink_tokens,
                window_tokens,
            });
        }
        Ok(())
    }

    /// Maps a logical sequence position `pos` to its physical KV slot in `[0, capacity())`.
    pub const fn physical_slot(&self, pos: usize) -> usize {
        if pos < self.sink_tokens {
            pos
        } else {
            self.sink_tokens + ((pos - self.sink_tokens) % self.window_tokens)
        }
    }

    /// Effective number of valid KV entries visible to attention at logical length `seq_len`.
    pub const fn active_kv_len(&self, seq_len: usize) -> usize {
        let cap = self.capacity();
        if seq_len < cap {
            seq_len
        } else {
            cap
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sink_preservation_and_ring_wrap() {
        let w = DraftKvWindow::new(256, 4096).unwrap();
        assert_eq!(w.capacity(), 4352);
        assert_eq!(
            (
                w.physical_slot(0),
                w.physical_slot(255),
                w.physical_slot(256)
            ),
            (0, 255, 256)
        );
        assert_eq!((w.physical_slot(4351), w.physical_slot(4352)), (4351, 256));
        assert_eq!(w.physical_slot(32768), 256 + ((32768 - 256) % 4096));
        assert_eq!(
            (w.active_kv_len(1000), w.active_kv_len(32768)),
            (1000, 4352)
        );
    }

    #[test]
    fn rejects_non_64_aligned_or_zero_window() {
        assert!(matches!(
            DraftKvWindow::new(100, 4096),
            Err(KvError::DraftWindowInvalid { .. })
        ));
        assert!(matches!(
            DraftKvWindow::new(256, 0),
            Err(KvError::DraftWindowInvalid { .. })
        ));
        assert!(DraftKvWindow::new(0, 64).is_ok());
    }
}
