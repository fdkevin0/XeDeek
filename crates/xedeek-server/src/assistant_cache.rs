//! Multi-turn assistant-turn token LRU cache and stop-sequence stream holdback.

use std::collections::VecDeque;

use xedeek_frontend::tokenizer::{trim_ws, AssistantTokenEntry};

#[derive(Debug, Clone)]
struct CacheEntry {
    prev_turn_fnv1a: u64,
    reasoning: String,
    segment: AssistantTokenEntry,
}

/// Per-session LRU of validated assistant text segments for native chat protocols.
#[derive(Debug, Default)]
pub struct AssistantTokenCache {
    entries: VecDeque<CacheEntry>,
}

impl AssistantTokenCache {
    /// Maximum cached assistant turns retained.
    pub const MAX_ENTRIES: usize = 32;

    /// Creates an empty assistant cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a segment already verified against the session tokenizer.
    pub fn put(&mut self, prev_turn_fnv1a: u64, reasoning: &str, segment: AssistantTokenEntry) {
        let reasoning = trim_ws(reasoning).to_owned();
        self.entries.retain(|e| {
            e.prev_turn_fnv1a != prev_turn_fnv1a
                || e.segment.text() != segment.text()
                || e.reasoning != reasoning
        });
        self.entries.push_front(CacheEntry {
            prev_turn_fnv1a,
            reasoning,
            segment,
        });
        self.entries.truncate(Self::MAX_ENTRIES);
    }

    /// Look up a segment with an exact text match.
    pub fn find(
        &mut self,
        prev_turn_fnv1a: u64,
        content: &str,
        reasoning: &str,
    ) -> Option<AssistantTokenEntry> {
        let pos = self.entries.iter().position(|e| {
            e.prev_turn_fnv1a == prev_turn_fnv1a
                && e.segment.text() == content
                && e.reasoning == reasoning
        })?;
        let entry = self.entries.remove(pos)?;
        let out = entry.segment.clone();
        self.entries.push_front(entry);
        Some(out)
    }
}

/// Finds the earliest byte offset of any non-empty stop sequence in `text`.
#[must_use]
pub fn find_earliest_stop(text: &str, stops: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for st in stops {
        if st.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(st) {
            best = Some(best.map_or(pos, |cur| cur.min(pos)));
        }
    }
    best
}

/// Buffers at most `max_stop_len - 1` trailing bytes across streamed deltas so
/// multi-token stop sequences are never partially emitted before detection.
#[derive(Debug, Clone)]
pub struct StopHoldback {
    stops: Vec<String>,
    max_stop_len: usize,
    pending: String,
    hit: bool,
}

impl StopHoldback {
    /// Creates a new [`StopHoldback`] for `stops`.
    #[must_use]
    pub fn new(stops: Vec<String>) -> Self {
        let max_stop_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            pending: String::new(),
            hit: false,
        }
    }

    /// Returns `true` if a stop sequence has been matched.
    #[must_use]
    pub const fn hit_stop(&self) -> bool {
        self.hit
    }

    /// Pushes decoded delta text and returns the safe prefix ready for emission.
    pub fn push(&mut self, delta: &str) -> String {
        if self.hit || delta.is_empty() {
            return String::new();
        }
        if self.stops.is_empty() {
            return delta.to_owned();
        }
        self.pending.push_str(delta);
        if let Some(stop_pos) = find_earliest_stop(&self.pending, &self.stops) {
            let safe = self.pending[..stop_pos].to_owned();
            self.pending.clear();
            self.hit = true;
            return safe;
        }
        let hold = self.max_stop_len.saturating_sub(1);
        if self.pending.len() > hold {
            let mut emit_len = self.pending.len() - hold;
            while emit_len > 0 && !self.pending.is_char_boundary(emit_len) {
                emit_len -= 1;
            }
            if emit_len > 0 {
                let safe = self.pending[..emit_len].to_owned();
                self.pending.drain(..emit_len);
                return safe;
            }
        }
        String::new()
    }

    /// Flushes any remaining buffered text at end-of-stream, truncating at any stop sequence.
    pub fn finish(&mut self, trailing: &str) -> String {
        if self.hit {
            return String::new();
        }
        if !trailing.is_empty() {
            self.pending.push_str(trailing);
        }
        if !self.stops.is_empty() {
            if let Some(stop_pos) = find_earliest_stop(&self.pending, &self.stops) {
                self.pending.truncate(stop_pos);
                self.hit = true;
            }
        }
        std::mem::take(&mut self.pending)
    }
}
