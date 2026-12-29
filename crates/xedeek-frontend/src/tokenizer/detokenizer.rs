use super::{BpeTokenizer, TokenizerError};

/// Sliding-window BPE detokenizer that holds back incomplete trailing UTF-8 sequences
/// (`U+FFFD`) in $O(1)$ amortized work per token so multi-byte CJK or emoji tokens never
/// split mid-stream.
#[derive(Debug)]
pub struct IncrementalDetokenizer<'a> {
    tok: &'a BpeTokenizer,
    skip: Option<&'a [i32]>,
    all_ids: Vec<i32>,
    window_start: usize,
    window_emitted: String,
}

impl<'a> IncrementalDetokenizer<'a> {
    /// Window length at which we attempt to advance `window_start`.
    const WINDOW_SLIDE_THRESHOLD: usize = 16;
    /// Trailing context tokens preserved across window slides for decoder parity.
    const WINDOW_CONTEXT_TOKENS: usize = 4;
    /// Hard cap bounding decode work even on adversarial invalid UTF-8 byte streams.
    const WINDOW_HARD_CAP: usize = 64;

    /// Creates a new [`IncrementalDetokenizer`] bound to `tok`.
    #[must_use]
    pub const fn new(tok: &'a BpeTokenizer) -> Self {
        Self {
            tok,
            skip: None,
            all_ids: Vec::new(),
            window_start: 0,
            window_emitted: String::new(),
        }
    }

    pub(super) fn for_chat(tok: &'a BpeTokenizer, skip: &'a [i32]) -> Self {
        Self {
            skip: Some(skip),
            ..Self::new(tok)
        }
    }

    pub(super) fn token_id(&self, text: &str) -> Option<i32> {
        self.tok.token_to_id(text)
    }

    // A native control token ends the current UTF-8 span and cannot merge with the next one.
    pub(super) fn control_boundary(&mut self, id: i32) -> Result<String, TokenizerError> {
        let tail = self.flush()?;
        self.all_ids.push(id);
        self.window_start = self.all_ids.len();
        self.window_emitted.clear();
        Ok(tail)
    }

    /// Appends newly generated token IDs and returns the newly valid UTF-8 delta.
    pub fn push(&mut self, ids: &[i32]) -> Result<String, TokenizerError> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        self.all_ids.extend(
            ids.iter()
                .copied()
                .filter(|id| !self.skip.is_some_and(|skip| skip.contains(id))),
        );
        self.diff(false)
    }

    /// Flushes any trailing bytes at end-of-stream (including incomplete UTF-8).
    pub fn flush(&mut self) -> Result<String, TokenizerError> {
        self.diff(true)
    }

    /// Returns all token IDs pushed so far.
    #[must_use]
    pub fn token_ids(&self) -> &[i32] {
        &self.all_ids
    }

    fn diff(&mut self, is_final: bool) -> Result<String, TokenizerError> {
        if self.all_ids.len() <= self.window_start {
            return Ok(String::new());
        }
        let mut safe = self
            .tok
            .decode(&self.all_ids[self.window_start..], self.skip.is_none())?;
        let stripped_incomplete = !is_final && strip_trailing_fffd(&mut safe);
        let delta = if let Some(rest) = safe.strip_prefix(&self.window_emitted) {
            rest.to_owned()
        } else {
            let mut lcp = self
                .window_emitted
                .bytes()
                .zip(safe.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            while lcp > 0 && !safe.is_char_boundary(lcp) {
                lcp -= 1;
            }
            safe[lcp..].to_owned()
        };
        self.window_emitted = safe;
        if !is_final {
            self.maybe_slide_window(stripped_incomplete)?;
        }
        Ok(delta)
    }

    fn maybe_slide_window(&mut self, stripped_incomplete: bool) -> Result<(), TokenizerError> {
        let win_len = self.all_ids.len() - self.window_start;
        if win_len < Self::WINDOW_SLIDE_THRESHOLD
            || (stripped_incomplete && win_len < Self::WINDOW_HARD_CAP)
        {
            return Ok(());
        }
        let target = self
            .all_ids
            .len()
            .saturating_sub(Self::WINDOW_CONTEXT_TOKENS);
        let min_probe = (self.window_start + 1).max(target.saturating_sub(4));
        for candidate in (min_probe..=target).rev() {
            let head = self.tok.decode(
                &self.all_ids[self.window_start..candidate],
                self.skip.is_none(),
            )?;
            let mut tail = self
                .tok
                .decode(&self.all_ids[candidate..], self.skip.is_none())?;
            if stripped_incomplete {
                strip_trailing_fffd(&mut tail);
            }
            if head.len() + tail.len() == self.window_emitted.len()
                && self.window_emitted.starts_with(&head)
                && self.window_emitted.ends_with(&tail)
            {
                self.window_start = candidate;
                self.window_emitted = tail;
                return Ok(());
            }
        }
        if win_len >= Self::WINDOW_HARD_CAP {
            let forced = self.all_ids.len() - Self::WINDOW_CONTEXT_TOKENS;
            let mut tail = self
                .tok
                .decode(&self.all_ids[forced..], self.skip.is_none())?;
            strip_trailing_fffd(&mut tail);
            self.window_start = forced;
            self.window_emitted = tail;
        }
        Ok(())
    }
}

fn strip_trailing_fffd(s: &mut String) -> bool {
    let orig = s.len();
    while s.ends_with('\u{FFFD}') {
        s.truncate(s.len() - '\u{FFFD}'.len_utf8());
    }
    s.len() != orig
}
