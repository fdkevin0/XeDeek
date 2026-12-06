//! Multi-turn assistant-turn token LRU cache and stop-sequence stream holdback.

use std::collections::VecDeque;

use xedeek_hf::tokenizer::{trim_ws, AssistantTokenEntry};

#[derive(Debug, Clone)]
struct CacheEntry {
    prev_turn_fnv1a: u64,
    content: String,
    reasoning: String,
    tokens: Vec<i32>,
    had_open_think_prefix: bool,
}

/// 32-entry LRU cache mapping `(prev_turn_fnv1a, norm_content, norm_reasoning)` of
/// clean EOS-terminated assistant turns to their exact generated token IDs.
///
/// Prevents BPE round-trip re-merge or leading-newline trimming from invalidating
/// multi-turn KV/GDN prefix cache hits on Turn 2+.
///
/// # Example
///
/// ```
/// use xedeek_server::AssistantTokenCache;
///
/// let mut cache = AssistantTokenCache::new();
/// cache.put(42, " hello ", "", &[10, 20, 30], false);
/// let hit = cache.find(42, "hello", "").unwrap();
/// assert_eq!(hit.tokens, vec![10, 20, 30]);
/// ```
#[derive(Debug, Default)]
pub struct AssistantTokenCache {
    entries: VecDeque<CacheEntry>,
}

impl AssistantTokenCache {
    /// Maximum cached assistant turns retained.
    pub const MAX_ENTRIES: usize = 32;

    /// Creates an empty [`AssistantTokenCache`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or refreshes an EOS-terminated assistant turn entry.
    pub fn put(
        &mut self,
        prev_turn_fnv1a: u64,
        content: &str,
        reasoning: &str,
        tokens: &[i32],
        had_open_think_prefix: bool,
    ) {
        let norm_c = trim_ws(content);
        let norm_r = trim_ws(reasoning);
        if (norm_c.is_empty() && norm_r.is_empty()) || tokens.is_empty() {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|e| {
            e.prev_turn_fnv1a == prev_turn_fnv1a && e.content == norm_c && e.reasoning == norm_r
        }) {
            let mut entry = self.entries.remove(pos).expect("valid index");
            entry.tokens = tokens.to_vec();
            entry.had_open_think_prefix = had_open_think_prefix;
            self.entries.push_front(entry);
            return;
        }
        if self.entries.len() >= Self::MAX_ENTRIES {
            self.entries.pop_back();
        }
        self.entries.push_front(CacheEntry {
            prev_turn_fnv1a,
            content: norm_c.to_owned(),
            reasoning: norm_r.to_owned(),
            tokens: tokens.to_vec(),
            had_open_think_prefix,
        });
    }

    /// Looks up exact tokens for a normalized `(prev_turn_fnv1a, norm_content, norm_reasoning)` key.
    #[must_use]
    pub fn find(
        &mut self,
        prev_turn_fnv1a: u64,
        norm_content: &str,
        norm_reasoning: &str,
    ) -> Option<AssistantTokenEntry> {
        if norm_content.is_empty() && norm_reasoning.is_empty() {
            return None;
        }
        let pos = self.entries.iter().position(|e| {
            e.prev_turn_fnv1a == prev_turn_fnv1a
                && e.content == norm_content
                && e.reasoning == norm_reasoning
        })?;
        let entry = self.entries.remove(pos)?;
        let out = AssistantTokenEntry {
            tokens: entry.tokens.clone(),
            had_open_think_prefix: entry.had_open_think_prefix,
        };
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
