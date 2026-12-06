//! Deterministic Sink + Sliding Window KV address mapper for Draft models.
//!
//! Keeps Draft KV bounded to `sink_tokens + window_tokens` slots regardless of
//! Target context length (e.g. `256 + 4096 = 4352` tokens), preventing Draft KV
//! from saturating VRAM or decode bandwidth at long contexts while the Target
//! verifies losslessly against full context.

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
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.sink_tokens + self.window_tokens
    }

    /// Validates that `window_tokens > 0` and both fields are multiples of 64.
    pub fn validate(&self) -> Result<(), KvError> {
        if self.window_tokens == 0
            || !self.sink_tokens.is_multiple_of(DRAFT_KV_ALIGN_TOKENS)
            || !self.window_tokens.is_multiple_of(DRAFT_KV_ALIGN_TOKENS)
        {
            return Err(KvError::DraftWindowInvalid {
                sink_tokens: self.sink_tokens,
                window_tokens: self.window_tokens,
            });
        }
        Ok(())
    }

    /// Maps a logical sequence position `pos` to its physical KV slot in `[0, capacity())`.
    #[must_use]
    pub const fn physical_slot(&self, pos: usize) -> usize {
        if pos < self.sink_tokens {
            pos
        } else {
            self.sink_tokens + ((pos - self.sink_tokens) % self.window_tokens)
        }
    }

    /// Effective number of valid KV entries visible to attention at logical length `seq_len`.
    #[must_use]
    pub const fn active_kv_len(&self, seq_len: usize) -> usize {
        if seq_len < self.capacity() {
            seq_len
        } else {
            self.capacity()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sink_preservation_and_ring_wrap() {
        let win = DraftKvWindow {
            sink_tokens: 256,
            window_tokens: 4096,
        };
        win.validate().unwrap();
        assert_eq!(win.capacity(), 4352);
        assert_eq!(win.physical_slot(0), 0);
        assert_eq!(win.physical_slot(255), 255);
        assert_eq!(win.physical_slot(256), 256);
        assert_eq!(win.physical_slot(4351), 4351);
        assert_eq!(win.physical_slot(4352), 256);
        assert_eq!(win.physical_slot(32768), 256 + ((32768 - 256) % 4096));
        assert_eq!(win.active_kv_len(1000), 1000);
        assert_eq!(win.active_kv_len(32768), 4352);
    }

    #[test]
    fn rejects_non_64_aligned_or_zero_window() {
        assert!(matches!(
            DraftKvWindow {
                sink_tokens: 100,
                window_tokens: 4096
            }
            .validate(),
            Err(KvError::DraftWindowInvalid { .. })
        ));
        assert!(matches!(
            DraftKvWindow {
                sink_tokens: 256,
                window_tokens: 0
            }
            .validate(),
            Err(KvError::DraftWindowInvalid { .. })
        ));
        assert!(matches!(
            DraftKvWindow {
                sink_tokens: 0,
                window_tokens: 64
            }
            .validate(),
            Ok(())
        ));
    }
}
