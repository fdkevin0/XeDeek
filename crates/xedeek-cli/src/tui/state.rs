//! Pure TEA state machine (`AppState::update(TuiEvent) -> Vec<TuiEffect>`) for `xedeek tui`.

use std::collections::VecDeque;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

pub(super) const MAX_LOG_LINES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ChatRole {
    User,
    Assistant,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct TurnStats {
    pub(super) ttft_ms: Option<f64>,
    pub(super) decode_tok_s: Option<f64>,
    pub(super) completion_tokens: u64,
    pub(super) cached_tokens: u64,
    pub(super) cancelled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ChatTurn {
    pub(super) role: ChatRole,
    pub(super) content: String,
    pub(super) reasoning: String,
    pub(super) stats: Option<TurnStats>,
    pub(super) streaming: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct TelemetrySnapshot {
    pub(super) connected: bool,
    pub(super) daemon_state: String,
    pub(super) active_model: Option<String>,
    pub(super) vram_used_bytes: u64,
    pub(super) vram_cap_bytes: u64,
    pub(super) spec_enabled: bool,
    pub(super) live_tok_s: Option<f64>,
    pub(super) last_ttft_ms: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ChatSubmitPayload {
    pub(super) model: String,
    pub(super) messages: Vec<(ChatRole, String)>,
    pub(super) enable_thinking: bool,
}

#[derive(Debug, Clone)]
pub(super) enum TuiEvent {
    Key(KeyEvent),
    Paste(String),
    Telemetry(TelemetrySnapshot),
    StreamReasoning(String),
    StreamContent(String),
    StreamFinished(TurnStats),
    StreamFailed(String),
    LogLine(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TuiEffect {
    SendChat(ChatSubmitPayload),
    CancelStream,
    RefreshNow,
}

#[derive(Debug, Clone, Default)]
pub(super) struct InputBuffer {
    text: String,
    cursor: usize,
    history: Vec<String>,
    history_idx: Option<usize>,
    draft_stash: String,
}

impl InputBuffer {
    pub(super) fn text(&self) -> &str {
        &self.text
    }

    pub(super) fn cursor_row_and_prefix(&self) -> (usize, &str) {
        let prefix = &self.text[..self.cursor.min(self.text.len())];
        let row = prefix.bytes().filter(|&b| b == b'\n').count();
        let line_start = prefix.rfind('\n').map_or(0, |i| i + 1);
        (row, &self.text[line_start..self.cursor])
    }

    pub(super) fn insert_newline(&mut self) {
        self.text.insert(self.cursor, '\n');
        self.cursor += 1;
        self.history_idx = None;
    }

    pub(super) fn insert_paste(&mut self, s: &str) {
        let normalized = s.replace("\r\n", "\n").replace('\r', "\n");
        self.text.insert_str(self.cursor, &normalized);
        self.cursor += normalized.len();
        self.history_idx = None;
    }

    pub(super) fn handle_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Backspace => {
                if let Some((prev, _)) = self.text[..self.cursor].char_indices().next_back() {
                    self.text.drain(prev..self.cursor);
                    self.cursor = prev;
                    self.history_idx = None;
                }
            }
            KeyCode::Delete => {
                if let Some(ch) = self.text[self.cursor..].chars().next() {
                    self.text.drain(self.cursor..self.cursor + ch.len_utf8());
                    self.history_idx = None;
                }
            }
            KeyCode::Left => {
                if let Some((prev, _)) = self.text[..self.cursor].char_indices().next_back() {
                    self.cursor = prev;
                }
            }
            KeyCode::Right => {
                if let Some(ch) = self.text[self.cursor..].chars().next() {
                    self.cursor += ch.len_utf8();
                }
            }
            KeyCode::Home => {
                self.cursor = self.text[..self.cursor].rfind('\n').map_or(0, |i| i + 1);
            }
            KeyCode::End => {
                self.cursor = self.text[self.cursor..]
                    .find('\n')
                    .map_or(self.text.len(), |rel| self.cursor + rel);
            }
            KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.text.insert(self.cursor, ch);
                self.cursor += ch.len_utf8();
                self.history_idx = None;
            }
            _ => {}
        }
    }

    pub(super) fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next = match self.history_idx {
            None => {
                self.draft_stash.clone_from(&self.text);
                self.history.len() - 1
            }
            Some(i) => i.saturating_sub(1),
        };
        self.history_idx = Some(next);
        self.text.clone_from(&self.history[next]);
        self.cursor = self.text.len();
    }

    pub(super) fn history_next(&mut self) {
        let Some(cur) = self.history_idx else { return };
        if cur + 1 < self.history.len() {
            self.history_idx = Some(cur + 1);
            self.text.clone_from(&self.history[cur + 1]);
        } else {
            self.history_idx = None;
            self.text.clone_from(&self.draft_stash);
        }
        self.cursor = self.text.len();
    }

    fn take_submit(&mut self) -> String {
        let submitted = self.text.trim().to_owned();
        if !submitted.is_empty() && self.history.last().map(String::as_str) != Some(&submitted) {
            self.history.push(submitted.clone());
        }
        self.text.clear();
        self.cursor = 0;
        self.history_idx = None;
        self.draft_stash.clear();
        submitted
    }
}

#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "TUI state tracks independent UI toggles (auto_scroll, streaming, enable_thinking, show_logs, should_quit)"
)]
pub(super) struct AppState {
    pub(super) base_url: String,
    pub(super) model_override: Option<String>,
    pub(super) telemetry: TelemetrySnapshot,
    pub(super) turns: Vec<ChatTurn>,
    pub(super) input: InputBuffer,
    pub(super) scroll_offset: usize,
    pub(super) max_scroll: usize,
    pub(super) auto_scroll: bool,
    pub(super) streaming: bool,
    pub(super) enable_thinking: bool,
    pub(super) show_logs: bool,
    pub(super) logs: VecDeque<String>,
    pub(super) status: Option<String>,
    should_quit: bool,
}

impl AppState {
    pub(super) fn new(base_url: String, model_override: Option<String>) -> Self {
        Self {
            base_url,
            model_override,
            telemetry: TelemetrySnapshot::default(),
            turns: Vec::new(),
            input: InputBuffer::default(),
            scroll_offset: 0,
            max_scroll: 0,
            auto_scroll: true,
            streaming: false,
            enable_thinking: true,
            show_logs: false,
            logs: VecDeque::with_capacity(MAX_LOG_LINES),
            status: None,
            should_quit: false,
        }
    }

    pub(super) fn should_quit(&self) -> bool {
        self.should_quit
    }

    pub(super) fn active_model_label(&self) -> &str {
        self.model_override
            .as_deref()
            .or(self.telemetry.active_model.as_deref())
            .unwrap_or("default")
    }

    pub(super) fn sync_scroll_bounds(&mut self, total_lines: usize, viewport_height: usize) {
        self.max_scroll = total_lines.saturating_sub(viewport_height);
        if self.auto_scroll {
            self.scroll_offset = self.max_scroll;
        } else {
            self.scroll_offset = self.scroll_offset.min(self.max_scroll);
        }
    }

    pub(super) fn update(&mut self, event: TuiEvent) -> Vec<TuiEffect> {
        match event {
            TuiEvent::Key(key) => self.handle_key(key),
            TuiEvent::Paste(text) => {
                self.input.insert_paste(&text);
                Vec::new()
            }
            TuiEvent::Telemetry(snap) => {
                self.telemetry = snap;
                Vec::new()
            }
            TuiEvent::StreamReasoning(delta) => {
                if let Some(last) = self.turns.last_mut() {
                    last.reasoning.push_str(&delta);
                }
                Vec::new()
            }
            TuiEvent::StreamContent(delta) => {
                if let Some(last) = self.turns.last_mut() {
                    last.content.push_str(&delta);
                }
                Vec::new()
            }
            TuiEvent::StreamFinished(stats) => {
                self.streaming = false;
                if let Some(last) = self.turns.last_mut() {
                    last.streaming = false;
                    last.stats = Some(stats);
                }
                vec![TuiEffect::RefreshNow]
            }
            TuiEvent::StreamFailed(err) => {
                self.streaming = false;
                if let Some(last) = self.turns.last_mut() {
                    last.streaming = false;
                    if last.content.is_empty() {
                        last.content = format!("[error: {err}]");
                    }
                }
                self.status = Some(err);
                Vec::new()
            }
            TuiEvent::LogLine(line) => {
                if self.logs.len() >= MAX_LOG_LINES {
                    self.logs.pop_front();
                }
                self.logs.push_back(line);
                Vec::new()
            }
        }
    }

    fn handle_key(&mut self, key: KeyEvent) -> Vec<TuiEffect> {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        match key.code {
            KeyCode::Char('c' | 'q') if ctrl => {
                self.should_quit = true;
                if self.streaming {
                    vec![TuiEffect::CancelStream]
                } else {
                    Vec::new()
                }
            }
            KeyCode::Char('l') if ctrl => {
                self.show_logs = !self.show_logs;
                Vec::new()
            }
            KeyCode::Esc => {
                if self.show_logs {
                    self.show_logs = false;
                    Vec::new()
                } else if self.streaming {
                    self.status = Some("Cancelling stream…".to_owned());
                    vec![TuiEffect::CancelStream]
                } else {
                    Vec::new()
                }
            }
            KeyCode::PageUp => {
                self.auto_scroll = false;
                self.scroll_offset = self.scroll_offset.saturating_sub(10);
                Vec::new()
            }
            KeyCode::PageDown => {
                self.scroll_offset = (self.scroll_offset + 10).min(self.max_scroll);
                self.auto_scroll = self.scroll_offset >= self.max_scroll;
                Vec::new()
            }
            KeyCode::Up if !self.input.text().contains('\n') => {
                self.input.history_prev();
                Vec::new()
            }
            KeyCode::Down if !self.input.text().contains('\n') => {
                self.input.history_next();
                Vec::new()
            }
            KeyCode::Enter
                if key
                    .modifiers
                    .intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) =>
            {
                self.input.insert_newline();
                Vec::new()
            }
            KeyCode::Enter => self.submit_input(),
            _ => {
                self.input.handle_key(key);
                Vec::new()
            }
        }
    }

    fn submit_input(&mut self) -> Vec<TuiEffect> {
        let text = self.input.take_submit();
        if text.is_empty() {
            return Vec::new();
        }
        if let Some(cmd) = text.strip_prefix('/') {
            return self.handle_slash_command(cmd.trim());
        }
        if self.streaming {
            self.status = Some("Stream in progress — press Esc to cancel".to_owned());
            return Vec::new();
        }
        self.status = None;
        self.turns.push(ChatTurn {
            role: ChatRole::User,
            content: text,
            reasoning: String::new(),
            stats: None,
            streaming: false,
        });
        let messages = self
            .turns
            .iter()
            .map(|t| (t.role, t.content.clone()))
            .collect();
        self.turns.push(ChatTurn {
            role: ChatRole::Assistant,
            content: String::new(),
            reasoning: String::new(),
            stats: None,
            streaming: true,
        });
        self.streaming = true;
        self.auto_scroll = true;
        vec![TuiEffect::SendChat(ChatSubmitPayload {
            model: self.active_model_label().to_owned(),
            messages,
            enable_thinking: self.enable_thinking,
        })]
    }

    fn handle_slash_command(&mut self, cmd: &str) -> Vec<TuiEffect> {
        let mut parts = cmd.split_whitespace();
        match parts.next().unwrap_or("") {
            "clear" => {
                self.turns.clear();
                self.scroll_offset = 0;
                self.auto_scroll = true;
                self.status = Some("Cleared conversation".to_owned());
            }
            "think" => match parts.next() {
                Some("on") => self.enable_thinking = true,
                Some("off") => self.enable_thinking = false,
                _ => self.enable_thinking = !self.enable_thinking,
            },
            "model" => {
                self.model_override = parts.next().map(str::to_owned);
                self.status = Some(format!("Target model: {}", self.active_model_label()));
            }
            "quit" | "exit" => self.should_quit = true,
            other => self.status = Some(format!("Unknown command: /{other}")),
        }
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> TuiEvent {
        TuiEvent::Key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    #[test]
    fn slash_commands_scroll_lock_and_esc_cancel() {
        let mut app = AppState::new("http://127.0.0.1:8080".to_owned(), None);
        let _ = app.update(TuiEvent::Telemetry(TelemetrySnapshot {
            connected: true,
            daemon_state: "ready".to_owned(),
            active_model: Some("qwen4-35b-a3b".to_owned()),
            ..TelemetrySnapshot::default()
        }));

        let _ = app.update(TuiEvent::Paste("/think off".to_owned()));
        assert_eq!(app.update(key(KeyCode::Enter)), Vec::new());
        assert!(!app.enable_thinking);

        app.sync_scroll_bounds(100, 20);
        assert!(app.auto_scroll && app.scroll_offset == 80);
        let _ = app.update(key(KeyCode::PageUp));
        assert!(!app.auto_scroll && app.scroll_offset == 70);
        let _ = app.update(key(KeyCode::PageDown));
        assert!(app.auto_scroll && app.scroll_offset == 80);

        let _ = app.update(TuiEvent::Paste("你好 world".to_owned()));
        let effects = app.update(key(KeyCode::Enter));
        let [TuiEffect::SendChat(p)] = effects.as_slice() else {
            panic!("expected SendChat, got {effects:?}");
        };
        assert_eq!(
            (p.model.as_str(), p.enable_thinking),
            ("qwen4-35b-a3b", false)
        );
        assert!(app.streaming);
        assert!(matches!(
            app.update(key(KeyCode::Esc)).as_slice(),
            [TuiEffect::CancelStream]
        ));
    }
}
