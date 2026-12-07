//! Pure TEA state machine (`AppState::update(TuiEvent) -> Vec<TuiEffect>`) for `xedeek tui`.
//!
//! Keeps all UI transitions, sampling/engine parameter lifecycles, slash commands, multi-line
//! editing, and modal interactions synchronous and offline-testable.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use xedeek_core::{ModelFamily, ModelSpec};

use super::params::{
    apply_param_text, format_param_display, is_engine_field_dirty, raw_param_edit_value,
    step_param_value, visible_param_fields,
};
pub(super) use super::params::{ParamField, SamplingConfig};

/// Maximum number of in-memory log lines retained for the `L` log overlay.
pub(super) const MAX_LOG_LINES: usize = 256;

/// Active focus pane inside the TUI layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FocusPane {
    /// Bottom multi-line chat prompt composer.
    ChatInput,
    /// Scrollable chat transcript viewport.
    ChatHistory,
    /// Right collapsible inspector (`[1] Params` / `[2] Models`).
    Inspector,
}

/// Active tab inside the right collapsible inspector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InspectorTab {
    /// `[1] Params`: instant sampling knobs + persisted engine knobs.
    Params,
    /// `[2] Models`: registered models, switch, set default, pull, unregister.
    Models,
}

/// Role of a single turn in the chat transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ChatRole {
    User,
    Assistant,
    System,
}

/// Performance counters attached to a completed assistant turn.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct TurnStats {
    pub(super) ttft_ms: Option<f64>,
    pub(super) decode_tok_s: Option<f64>,
    pub(super) completion_tokens: u64,
    pub(super) cached_tokens: u64,
    pub(super) cancelled: bool,
}

/// One message in the interactive conversation history.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ChatTurn {
    pub(super) role: ChatRole,
    pub(super) content: String,
    pub(super) reasoning: String,
    pub(super) stats: Option<TurnStats>,
    pub(super) streaming: bool,
}

/// Registry model entry displayed in `[2] Models`.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ModelRow {
    pub(super) id: String,
    pub(super) spec: ModelSpec,
    pub(super) active: bool,
    pub(super) is_default: bool,
    pub(super) local_ready: bool,
    pub(super) family: Option<ModelFamily>,
    pub(super) arch_label: String,
}

/// Snapshot refreshed every 1 Hz from daemon UDS / HTTP `/api/metrics`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct TelemetrySnapshot {
    pub(super) connected: bool,
    pub(super) daemon_state: String,
    pub(super) active_model: Option<String>,
    pub(super) vram_used_bytes: u64,
    pub(super) vram_cap_bytes: u64,
    pub(super) spec_enabled: bool,
    pub(super) max_ctx: usize,
    pub(super) available_slots: usize,
    pub(super) max_batch_size: usize,
    pub(super) live_tok_s: Option<f64>,
    pub(super) last_ttft_ms: Option<f64>,
    pub(super) loading_message: Option<String>,
    pub(super) default_model: Option<String>,
}

/// Active modal dialog overlay, if any.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ModalState {
    None,
    EditParam {
        field: ParamField,
        value: String,
        cursor: usize,
    },
    PullModel {
        repo_id: String,
        alias: String,
        /// `0` = `repo_id`, `1` = `alias`.
        active_field: usize,
    },
    ConfirmRemove {
        model_id: String,
    },
    Logs {
        scroll: usize,
    },
    Help,
}

/// Multi-line UTF-8 text input buffer with prompt history.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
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

    pub(super) fn insert_char(&mut self, ch: char) {
        self.text.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
        self.history_idx = None;
    }

    pub(super) fn insert_str(&mut self, s: &str) {
        let normalized = s.replace("\r\n", "\n").replace('\r', "\n");
        self.text.insert_str(self.cursor, &normalized);
        self.cursor += normalized.len();
        self.history_idx = None;
    }

    pub(super) fn backspace(&mut self) {
        if let Some((prev_idx, _)) = self.text[..self.cursor].char_indices().next_back() {
            self.text.drain(prev_idx..self.cursor);
            self.cursor = prev_idx;
            self.history_idx = None;
        }
    }

    pub(super) fn delete(&mut self) {
        if let Some(ch) = self.text[self.cursor..].chars().next() {
            self.text.drain(self.cursor..self.cursor + ch.len_utf8());
            self.history_idx = None;
        }
    }

    pub(super) fn move_left(&mut self) {
        if let Some((prev_idx, _)) = self.text[..self.cursor].char_indices().next_back() {
            self.cursor = prev_idx;
        }
    }

    pub(super) fn move_right(&mut self) {
        if let Some(ch) = self.text[self.cursor..].chars().next() {
            self.cursor += ch.len_utf8();
        }
    }

    pub(super) fn move_home(&mut self) {
        self.cursor = self.text[..self.cursor]
            .rfind('\n')
            .map_or(0, |idx| idx + 1);
    }

    pub(super) fn move_end(&mut self) {
        self.cursor = self.text[self.cursor..]
            .find('\n')
            .map_or(self.text.len(), |rel| self.cursor + rel);
    }

    pub(super) fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next_idx = match self.history_idx {
            None => {
                self.draft_stash.clone_from(&self.text);
                self.history.len() - 1
            }
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next_idx);
        self.text.clone_from(&self.history[next_idx]);
        self.cursor = self.text.len();
    }

    pub(super) fn history_next(&mut self) {
        let Some(cur_idx) = self.history_idx else {
            return;
        };
        if cur_idx + 1 < self.history.len() {
            let next_idx = cur_idx + 1;
            self.history_idx = Some(next_idx);
            self.text.clone_from(&self.history[next_idx]);
            self.cursor = self.text.len();
        } else {
            self.history_idx = None;
            self.text.clone_from(&self.draft_stash);
            self.cursor = self.text.len();
        }
    }

    pub(super) fn submit(&mut self) -> Option<String> {
        let trimmed = self.text.trim().to_owned();
        if trimmed.is_empty() {
            return None;
        }
        if self.history.last().map(String::as_str) != Some(trimmed.as_str()) {
            self.history.push(trimmed.clone());
        }
        self.text.clear();
        self.cursor = 0;
        self.history_idx = None;
        self.draft_stash.clear();
        Some(trimmed)
    }

    pub(super) fn cursor_row_and_prefix(&self) -> (usize, &str) {
        let prefix = &self.text[..self.cursor];
        let row = prefix.bytes().filter(|&b| b == b'\n').count();
        let line_start = prefix.rfind('\n').map_or(0, |idx| idx + 1);
        (row, &self.text[line_start..self.cursor])
    }
}

/// Request payload passed to the async streaming chat effect.
#[derive(Debug, Clone)]
pub(super) struct ChatSubmitPayload {
    pub(super) model: String,
    pub(super) messages: Vec<(ChatRole, String)>,
    pub(super) sampling: SamplingConfig,
}

/// Outbound side-effects emitted by [`AppState::update`].
#[derive(Debug, Clone)]
pub(super) enum TuiEffect {
    SendChat(ChatSubmitPayload),
    CancelStream,
    SaveModelSpec {
        model_id: String,
        spec: Box<ModelSpec>,
        reload: bool,
    },
    SwitchModel {
        model_id: String,
    },
    SetDefaultModel {
        model_id: String,
    },
    UnregisterModel {
        model_id: String,
    },
    PullModel {
        repo_id: String,
        alias: Option<String>,
    },
    SaveTranscript {
        path: Option<PathBuf>,
        markdown: String,
    },
    RefreshNow,
}

/// Inbound events handled by [`AppState::update`].
#[derive(Debug, Clone)]
pub(super) enum TuiEvent {
    Key(KeyEvent),
    Paste(String),
    Telemetry {
        snapshot: TelemetrySnapshot,
        models: Vec<ModelRow>,
    },
    StreamReasoning(String),
    StreamContent(String),
    StreamFinished {
        stats: TurnStats,
    },
    StreamFailed(String),
    LoadProgress(String),
    LoadFinished {
        model_id: String,
        result: Result<String, String>,
    },
    SpecSaved {
        model_id: String,
        spec: Box<ModelSpec>,
        result: Result<String, String>,
    },
    RegistryActionDone(Result<String, String>),
    PullProgress(String),
    PullFinished(Result<String, String>),
    TranscriptSaved(Result<PathBuf, String>),
    LogLine(String),
}

/// Pure read-only view snapshot projected from [`AppState`] for [`super::view::draw_ui`].
pub(super) struct ViewSnapshot<'a> {
    pub(super) base_url: &'a str,
    pub(super) focus: FocusPane,
    pub(super) inspector_open: bool,
    pub(super) inspector_tab: InspectorTab,
    pub(super) param_selected: usize,
    pub(super) model_selected: usize,
    pub(super) modal: &'a ModalState,
    pub(super) turns: &'a [ChatTurn],
    pub(super) input_text: &'a str,
    pub(super) input_cursor: (usize, &'a str),
    pub(super) show_thinking: bool,
    pub(super) streaming: bool,
    pub(super) busy_status: Option<&'a str>,
    pub(super) auto_scroll: bool,
    pub(super) scroll_offset: usize,
    pub(super) telemetry: &'a TelemetrySnapshot,
    pub(super) models: &'a [ModelRow],
    pub(super) status_message: Option<&'a str>,
    pub(super) logs: &'a VecDeque<String>,
    pub(super) engine_dirty: bool,
    pub(super) model_family: Option<ModelFamily>,
    pub(super) params: Vec<(ParamField, String, bool)>,
}

/// Complete pure UI state for `xedeek tui` (all fields encapsulated).
#[derive(Debug, Clone)]
pub(super) struct AppState {
    base_url: String,
    preferred_model: Option<String>,
    focus: FocusPane,
    inspector_open: bool,
    inspector_tab: InspectorTab,
    param_selected: usize,
    model_selected: usize,
    modal: ModalState,
    sampling: SamplingConfig,
    saved_spec_model: Option<String>,
    saved_spec: Option<ModelSpec>,
    editing_spec: Option<ModelSpec>,
    turns: Vec<ChatTurn>,
    input: InputBuffer,
    show_thinking: bool,
    streaming: bool,
    busy_status: Option<String>,
    auto_scroll: bool,
    scroll_offset: usize,
    last_max_scroll: usize,
    telemetry: TelemetrySnapshot,
    models: Vec<ModelRow>,
    status_message: Option<String>,
    logs: VecDeque<String>,
    should_quit: bool,
}

impl AppState {
    pub(super) fn new(base_url: String, preferred_model: Option<String>) -> Self {
        Self {
            base_url,
            preferred_model,
            focus: FocusPane::ChatInput,
            inspector_open: true,
            inspector_tab: InspectorTab::Params,
            param_selected: 0,
            model_selected: 0,
            modal: ModalState::None,
            sampling: SamplingConfig::default(),
            saved_spec_model: None,
            saved_spec: None,
            editing_spec: None,
            turns: Vec::new(),
            input: InputBuffer::default(),
            show_thinking: false,
            streaming: false,
            busy_status: None,
            auto_scroll: true,
            scroll_offset: 0,
            last_max_scroll: 0,
            telemetry: TelemetrySnapshot::default(),
            models: Vec::new(),
            status_message: Some(
                "Ready · Tab inspector · Ctrl+P collapse · Ctrl+M models · /help".to_owned(),
            ),
            logs: VecDeque::with_capacity(MAX_LOG_LINES),
            should_quit: false,
        }
    }

    pub(super) const fn should_quit(&self) -> bool {
        self.should_quit
    }

    pub(super) fn view_snapshot(&self) -> ViewSnapshot<'_> {
        let model_family = self.current_model_family();
        let params = visible_param_fields(model_family)
            .into_iter()
            .map(|field| {
                (
                    field,
                    self.format_param_value(field),
                    self.is_param_dirty(field),
                )
            })
            .collect();
        ViewSnapshot {
            base_url: &self.base_url,
            focus: self.focus,
            inspector_open: self.inspector_open,
            inspector_tab: self.inspector_tab,
            param_selected: self.param_selected,
            model_selected: self.model_selected,
            modal: &self.modal,
            turns: &self.turns,
            input_text: self.input.text(),
            input_cursor: self.input.cursor_row_and_prefix(),
            show_thinking: self.show_thinking,
            streaming: self.streaming,
            busy_status: self.busy_status.as_deref(),
            auto_scroll: self.auto_scroll,
            scroll_offset: self.scroll_offset,
            telemetry: &self.telemetry,
            models: &self.models,
            status_message: self.status_message.as_deref(),
            logs: &self.logs,
            engine_dirty: self.is_engine_dirty(),
            model_family,
            params,
        }
    }

    fn push_log(&mut self, line: String) {
        if self.logs.len() >= MAX_LOG_LINES {
            self.logs.pop_front();
        }
        self.logs.push_back(line);
    }

    pub(super) fn current_model_id(&self) -> Option<&str> {
        self.telemetry
            .active_model
            .as_deref()
            .or(self.preferred_model.as_deref())
            .or_else(|| self.models.iter().find(|m| m.active).map(|m| m.id.as_str()))
            .or_else(|| self.models.first().map(|m| m.id.as_str()))
    }

    pub(super) fn current_model_family(&self) -> Option<ModelFamily> {
        let id = self.current_model_id()?;
        self.models
            .iter()
            .find(|m| m.id == id)
            .and_then(|m| m.family)
    }

    pub(super) fn visible_params(&self) -> Vec<ParamField> {
        visible_param_fields(self.current_model_family())
    }

    pub(super) fn is_engine_dirty(&self) -> bool {
        match (&self.saved_spec, &self.editing_spec) {
            (Some(a), Some(b)) => a != b,
            _ => false,
        }
    }

    pub(super) fn is_param_dirty(&self, field: ParamField) -> bool {
        if !field.is_engine() {
            return false;
        }
        match (&self.saved_spec, &self.editing_spec) {
            (Some(saved), Some(edit)) => is_engine_field_dirty(field, saved, edit),
            _ => false,
        }
    }

    pub(super) fn format_param_value(&self, field: ParamField) -> String {
        format_param_display(field, &self.sampling, self.editing_spec.as_ref())
    }

    /// Pure TEA state transition handler.
    pub(super) fn update(&mut self, event: TuiEvent) -> Vec<TuiEffect> {
        match event {
            TuiEvent::Key(key) => self.handle_key(key),
            TuiEvent::Paste(text) => self.handle_paste(&text),
            TuiEvent::Telemetry { snapshot, models } => {
                self.apply_telemetry(snapshot, models);
                Vec::new()
            }
            TuiEvent::StreamReasoning(delta) => {
                if let Some(last) = self.turns.last_mut() {
                    if last.role == ChatRole::Assistant && last.streaming {
                        last.reasoning.push_str(&delta);
                    }
                }
                Vec::new()
            }
            TuiEvent::StreamContent(delta) => {
                if let Some(last) = self.turns.last_mut() {
                    if last.role == ChatRole::Assistant && last.streaming {
                        last.content.push_str(&delta);
                    }
                }
                Vec::new()
            }
            TuiEvent::StreamFinished { stats } => {
                self.streaming = false;
                if let Some(tok_s) = stats.decode_tok_s {
                    self.telemetry.live_tok_s = Some(tok_s);
                }
                if let Some(ttft) = stats.ttft_ms {
                    self.telemetry.last_ttft_ms = Some(ttft);
                }
                let cancelled = stats.cancelled;
                if let Some(last) = self.turns.last_mut() {
                    if last.role == ChatRole::Assistant && last.streaming {
                        last.streaming = false;
                        last.stats = Some(stats);
                    }
                }
                self.status_message = Some(if cancelled {
                    "Generation cancelled (Esc)".to_owned()
                } else {
                    "Turn complete".to_owned()
                });
                Vec::new()
            }
            TuiEvent::StreamFailed(err) => {
                self.streaming = false;
                if let Some(last) = self.turns.last_mut() {
                    if last.role == ChatRole::Assistant && last.streaming {
                        last.streaming = false;
                        if last.content.is_empty() && last.reasoning.is_empty() {
                            last.content = format!("[error: {err}]");
                        }
                    }
                }
                self.status_message = Some(format!("Stream error: {err}"));
                self.push_log(format!("ERROR stream: {err}"));
                Vec::new()
            }
            TuiEvent::LoadProgress(msg) => {
                self.telemetry.loading_message = Some(msg.clone());
                self.busy_status = Some(msg.clone());
                self.push_log(format!("LOAD {msg}"));
                Vec::new()
            }
            TuiEvent::LoadFinished { model_id, result } => {
                self.telemetry.loading_message = None;
                self.busy_status = None;
                match result {
                    Ok(msg) => {
                        self.telemetry.active_model = Some(model_id);
                        self.status_message = Some(msg.clone());
                        self.push_log(format!("INFO {msg}"));
                    }
                    Err(err) => {
                        self.status_message = Some(format!("Load failed: {err}"));
                        self.push_log(format!("ERROR load: {err}"));
                    }
                }
                vec![TuiEffect::RefreshNow]
            }
            TuiEvent::SpecSaved {
                model_id,
                spec,
                result,
            } => {
                match result {
                    Ok(msg) => {
                        if self.saved_spec_model.as_deref() == Some(model_id.as_str()) {
                            let spec_val = *spec;
                            self.saved_spec = Some(spec_val.clone());
                            self.editing_spec = Some(spec_val);
                        }
                        self.status_message = Some(msg.clone());
                        self.push_log(format!("INFO {msg}"));
                    }
                    Err(err) => {
                        self.status_message = Some(format!("Save failed: {err}"));
                        self.push_log(format!("ERROR save: {err}"));
                    }
                }
                vec![TuiEffect::RefreshNow]
            }
            TuiEvent::RegistryActionDone(res) => {
                match res {
                    Ok(msg) => {
                        self.status_message = Some(msg.clone());
                        self.push_log(format!("INFO {msg}"));
                    }
                    Err(err) => {
                        self.status_message = Some(format!("Registry error: {err}"));
                        self.push_log(format!("ERROR registry: {err}"));
                    }
                }
                vec![TuiEffect::RefreshNow]
            }
            TuiEvent::PullProgress(msg) => {
                self.busy_status = Some(msg.clone());
                self.status_message = Some(msg.clone());
                self.push_log(format!("PULL {msg}"));
                Vec::new()
            }
            TuiEvent::PullFinished(res) => {
                self.busy_status = None;
                match res {
                    Ok(msg) => {
                        self.status_message = Some(msg.clone());
                        self.push_log(format!("INFO {msg}"));
                    }
                    Err(err) => {
                        self.status_message = Some(format!("Pull failed: {err}"));
                        self.push_log(format!("ERROR pull: {err}"));
                    }
                }
                vec![TuiEffect::RefreshNow]
            }
            TuiEvent::TranscriptSaved(res) => {
                match res {
                    Ok(path) => {
                        let msg = format!("Saved transcript -> {}", path.display());
                        self.status_message = Some(msg.clone());
                        self.push_log(format!("INFO {msg}"));
                    }
                    Err(err) => {
                        self.status_message = Some(format!("Save transcript failed: {err}"));
                        self.push_log(format!("ERROR save transcript: {err}"));
                    }
                }
                Vec::new()
            }
            TuiEvent::LogLine(line) => {
                self.push_log(line);
                Vec::new()
            }
        }
    }

    fn apply_telemetry(&mut self, mut snapshot: TelemetrySnapshot, models: Vec<ModelRow>) {
        if snapshot.loading_message.is_none() {
            snapshot
                .loading_message
                .clone_from(&self.telemetry.loading_message);
        }
        if snapshot.live_tok_s.is_none() {
            snapshot.live_tok_s = self.telemetry.live_tok_s;
        }
        if snapshot.last_ttft_ms.is_none() {
            snapshot.last_ttft_ms = self.telemetry.last_ttft_ms;
        }
        self.telemetry = snapshot;
        self.models = models;
        if self.models.is_empty() {
            self.model_selected = 0;
        } else {
            self.model_selected = self.model_selected.min(self.models.len() - 1);
        }

        let cur_id = self.current_model_id().map(str::to_owned);
        if let Some(ref model_id) = cur_id {
            if let Some(row) = self.models.iter().find(|m| m.id == *model_id) {
                let model_changed = self.saved_spec_model.as_deref() != Some(model_id.as_str());
                if model_changed || !self.is_engine_dirty() {
                    self.saved_spec_model = Some(model_id.clone());
                    self.saved_spec = Some(row.spec.clone());
                    self.editing_spec = Some(row.spec.clone());
                }
            }
        }
        let max_param = self.visible_params().len().saturating_sub(1);
        self.param_selected = self.param_selected.min(max_param);
    }

    fn handle_paste(&mut self, text: &str) -> Vec<TuiEffect> {
        match &mut self.modal {
            ModalState::EditParam { value, cursor, .. } => {
                let cleaned = text.replace(['\r', '\n'], " ");
                value.insert_str(*cursor, &cleaned);
                *cursor += cleaned.len();
            }
            ModalState::PullModel {
                repo_id,
                alias,
                active_field,
            } => {
                let cleaned = text.replace(['\r', '\n'], "");
                if *active_field == 0 {
                    repo_id.push_str(&cleaned);
                } else {
                    alias.push_str(&cleaned);
                }
            }
            ModalState::None => {
                self.focus = FocusPane::ChatInput;
                self.input.insert_str(text);
            }
            ModalState::ConfirmRemove { .. } | ModalState::Logs { .. } | ModalState::Help => {}
        }
        Vec::new()
    }

    fn handle_key(&mut self, key: KeyEvent) -> Vec<TuiEffect> {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c' | 'q'))
        {
            self.should_quit = true;
            return Vec::new();
        }
        if self.modal != ModalState::None {
            return self.handle_modal_key(key);
        }
        if key.modifiers.contains(KeyModifiers::CONTROL) {
            match key.code {
                KeyCode::Char('p') => {
                    self.inspector_open = !self.inspector_open;
                    if !self.inspector_open && self.focus == FocusPane::Inspector {
                        self.focus = FocusPane::ChatInput;
                    }
                    return Vec::new();
                }
                KeyCode::Char('m') => {
                    self.inspector_open = true;
                    self.inspector_tab = InspectorTab::Models;
                    self.focus = FocusPane::Inspector;
                    return Vec::new();
                }
                KeyCode::Char('t') => {
                    self.show_thinking = !self.show_thinking;
                    self.status_message = Some(format!(
                        "Reasoning blocks: {}",
                        if self.show_thinking {
                            "expanded"
                        } else {
                            "collapsed"
                        }
                    ));
                    return Vec::new();
                }
                KeyCode::Char('l') => {
                    self.modal = ModalState::Logs { scroll: 0 };
                    return Vec::new();
                }
                _ => {}
            }
        }

        match key.code {
            KeyCode::Esc => {
                if self.streaming {
                    self.status_message = Some("Cancelling stream...".to_owned());
                    return vec![TuiEffect::CancelStream];
                }
                if self.focus != FocusPane::ChatInput {
                    self.focus = FocusPane::ChatInput;
                }
                return Vec::new();
            }
            KeyCode::Tab => {
                self.focus = match self.focus {
                    FocusPane::ChatInput => {
                        if self.inspector_open {
                            FocusPane::Inspector
                        } else {
                            FocusPane::ChatHistory
                        }
                    }
                    FocusPane::Inspector => FocusPane::ChatHistory,
                    FocusPane::ChatHistory => FocusPane::ChatInput,
                };
                return Vec::new();
            }
            KeyCode::BackTab => {
                self.focus = match self.focus {
                    FocusPane::ChatInput => FocusPane::ChatHistory,
                    FocusPane::ChatHistory => {
                        if self.inspector_open {
                            FocusPane::Inspector
                        } else {
                            FocusPane::ChatInput
                        }
                    }
                    FocusPane::Inspector => FocusPane::ChatInput,
                };
                return Vec::new();
            }
            KeyCode::PageUp => {
                self.scroll_up(10);
                return Vec::new();
            }
            KeyCode::PageDown => {
                self.scroll_down(10);
                return Vec::new();
            }
            _ => {}
        }

        match self.focus {
            FocusPane::ChatInput => self.handle_chat_input_key(key),
            FocusPane::ChatHistory => self.handle_chat_history_key(key),
            FocusPane::Inspector => self.handle_inspector_key(key),
        }
    }

    fn handle_chat_input_key(&mut self, key: KeyEvent) -> Vec<TuiEffect> {
        match key.code {
            KeyCode::Enter
                if key
                    .modifiers
                    .intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) =>
            {
                self.input.insert_char('\n');
                Vec::new()
            }
            KeyCode::Enter => self.submit_input(),
            KeyCode::Backspace => {
                self.input.backspace();
                Vec::new()
            }
            KeyCode::Delete => {
                self.input.delete();
                Vec::new()
            }
            KeyCode::Left => {
                self.input.move_left();
                Vec::new()
            }
            KeyCode::Right => {
                self.input.move_right();
                Vec::new()
            }
            KeyCode::Home => {
                self.input.move_home();
                Vec::new()
            }
            KeyCode::End => {
                self.input.move_end();
                Vec::new()
            }
            KeyCode::Up => {
                self.input.history_prev();
                Vec::new()
            }
            KeyCode::Down => {
                self.input.history_next();
                Vec::new()
            }
            KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.input.insert_char(ch);
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn handle_chat_history_key(&mut self, key: KeyEvent) -> Vec<TuiEffect> {
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => self.scroll_up(1),
            KeyCode::Down | KeyCode::Char('j') => self.scroll_down(1),
            KeyCode::Char('g') => {
                self.auto_scroll = false;
                self.scroll_offset = 0;
            }
            KeyCode::Char('G') => {
                self.auto_scroll = true;
                self.scroll_offset = self.last_max_scroll;
            }
            KeyCode::Char('t') => self.show_thinking = !self.show_thinking,
            KeyCode::Char('L') => self.modal = ModalState::Logs { scroll: 0 },
            KeyCode::Char('?') => self.modal = ModalState::Help,
            _ => {}
        }
        Vec::new()
    }

    fn handle_inspector_key(&mut self, key: KeyEvent) -> Vec<TuiEffect> {
        match key.code {
            KeyCode::Char('1') => {
                self.inspector_tab = InspectorTab::Params;
                return Vec::new();
            }
            KeyCode::Char('2') => {
                self.inspector_tab = InspectorTab::Models;
                return Vec::new();
            }
            KeyCode::Char('t') => {
                self.show_thinking = !self.show_thinking;
                return Vec::new();
            }
            KeyCode::Char('L') => {
                self.modal = ModalState::Logs { scroll: 0 };
                return Vec::new();
            }
            KeyCode::Char('?') => {
                self.modal = ModalState::Help;
                return Vec::new();
            }
            _ => {}
        }

        match self.inspector_tab {
            InspectorTab::Params => self.handle_params_tab_key(key),
            InspectorTab::Models => self.handle_models_tab_key(key),
        }
    }

    fn handle_params_tab_key(&mut self, key: KeyEvent) -> Vec<TuiEffect> {
        let fields = self.visible_params();
        if fields.is_empty() {
            return Vec::new();
        }
        let max_idx = fields.len() - 1;
        let family = self.current_model_family();
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                self.param_selected = self.param_selected.saturating_sub(1);
                Vec::new()
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.param_selected = (self.param_selected + 1).min(max_idx);
                Vec::new()
            }
            KeyCode::Left | KeyCode::Char('-') => {
                let field = fields[self.param_selected.min(max_idx)];
                step_param_value(
                    field,
                    -1,
                    family,
                    &mut self.sampling,
                    self.editing_spec.as_mut(),
                );
                Vec::new()
            }
            KeyCode::Right | KeyCode::Char('+' | '=') => {
                let field = fields[self.param_selected.min(max_idx)];
                step_param_value(
                    field,
                    1,
                    family,
                    &mut self.sampling,
                    self.editing_spec.as_mut(),
                );
                Vec::new()
            }
            KeyCode::Enter => {
                let field = fields[self.param_selected.min(max_idx)];
                if field.is_engine() && self.editing_spec.is_none() {
                    self.status_message = Some(
                        "No local registered model spec to edit (select a model in [2] Models)"
                            .to_owned(),
                    );
                    return Vec::new();
                }
                let value = raw_param_edit_value(field, &self.sampling, self.editing_spec.as_ref());
                let cursor = value.len();
                self.modal = ModalState::EditParam {
                    field,
                    value,
                    cursor,
                };
                Vec::new()
            }
            KeyCode::Char('s') => self.emit_save_spec(false),
            KeyCode::Char('r') => self.emit_save_spec(true),
            _ => Vec::new(),
        }
    }

    fn handle_models_tab_key(&mut self, key: KeyEvent) -> Vec<TuiEffect> {
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                self.model_selected = self.model_selected.saturating_sub(1);
                Vec::new()
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if !self.models.is_empty() {
                    self.model_selected = (self.model_selected + 1).min(self.models.len() - 1);
                }
                Vec::new()
            }
            KeyCode::Enter => {
                let Some(row) = self.models.get(self.model_selected) else {
                    return Vec::new();
                };
                let model_id = row.id.clone();
                self.status_message = Some(format!("Switching to '{model_id}'..."));
                vec![TuiEffect::SwitchModel { model_id }]
            }
            KeyCode::Char('d') => {
                let Some(row) = self.models.get(self.model_selected) else {
                    return Vec::new();
                };
                vec![TuiEffect::SetDefaultModel {
                    model_id: row.id.clone(),
                }]
            }
            KeyCode::Char('p') => {
                self.modal = ModalState::PullModel {
                    repo_id: String::new(),
                    alias: String::new(),
                    active_field: 0,
                };
                Vec::new()
            }
            KeyCode::Char('x') => {
                let Some(row) = self.models.get(self.model_selected) else {
                    return Vec::new();
                };
                self.modal = ModalState::ConfirmRemove {
                    model_id: row.id.clone(),
                };
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    fn handle_modal_key(&mut self, key: KeyEvent) -> Vec<TuiEffect> {
        let modal = self.modal.clone();
        match modal {
            ModalState::None => Vec::new(),
            ModalState::Help => {
                if matches!(
                    key.code,
                    KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q' | '?')
                ) {
                    self.modal = ModalState::None;
                }
                Vec::new()
            }
            ModalState::Logs { scroll } => {
                match key.code {
                    KeyCode::Esc | KeyCode::Char('q' | 'L') => self.modal = ModalState::None,
                    KeyCode::Up | KeyCode::Char('k') => {
                        self.modal = ModalState::Logs {
                            scroll: scroll.saturating_add(1),
                        };
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        self.modal = ModalState::Logs {
                            scroll: scroll.saturating_sub(1),
                        };
                    }
                    _ => {}
                }
                Vec::new()
            }
            ModalState::ConfirmRemove { model_id } => match key.code {
                KeyCode::Char('y' | 'Y') => {
                    self.modal = ModalState::None;
                    vec![TuiEffect::UnregisterModel { model_id }]
                }
                KeyCode::Char('n' | 'N') | KeyCode::Esc => {
                    self.modal = ModalState::None;
                    self.status_message = Some("Cancelled unregister".to_owned());
                    Vec::new()
                }
                _ => Vec::new(),
            },
            ModalState::EditParam {
                field,
                mut value,
                mut cursor,
            } => match key.code {
                KeyCode::Esc => {
                    self.modal = ModalState::None;
                    Vec::new()
                }
                KeyCode::Enter => {
                    match apply_param_text(
                        field,
                        &value,
                        &mut self.sampling,
                        self.editing_spec.as_mut(),
                    ) {
                        Ok(()) => {
                            self.modal = ModalState::None;
                            self.status_message = Some(format!(
                                "Updated {} = {}",
                                field.label(),
                                self.format_param_value(field)
                            ));
                        }
                        Err(msg) => self.status_message = Some(msg),
                    }
                    Vec::new()
                }
                KeyCode::Backspace => {
                    if let Some((prev, _)) = value[..cursor].char_indices().next_back() {
                        value.drain(prev..cursor);
                        cursor = prev;
                    }
                    self.modal = ModalState::EditParam {
                        field,
                        value,
                        cursor,
                    };
                    Vec::new()
                }
                KeyCode::Left => {
                    if let Some((prev, _)) = value[..cursor].char_indices().next_back() {
                        cursor = prev;
                    }
                    self.modal = ModalState::EditParam {
                        field,
                        value,
                        cursor,
                    };
                    Vec::new()
                }
                KeyCode::Right => {
                    if let Some(ch) = value[cursor..].chars().next() {
                        cursor += ch.len_utf8();
                    }
                    self.modal = ModalState::EditParam {
                        field,
                        value,
                        cursor,
                    };
                    Vec::new()
                }
                KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    value.insert(cursor, ch);
                    cursor += ch.len_utf8();
                    self.modal = ModalState::EditParam {
                        field,
                        value,
                        cursor,
                    };
                    Vec::new()
                }
                _ => Vec::new(),
            },
            ModalState::PullModel {
                mut repo_id,
                mut alias,
                mut active_field,
            } => match key.code {
                KeyCode::Esc => {
                    self.modal = ModalState::None;
                    Vec::new()
                }
                KeyCode::Tab | KeyCode::Up | KeyCode::Down => {
                    active_field = usize::from(active_field == 0);
                    self.modal = ModalState::PullModel {
                        repo_id,
                        alias,
                        active_field,
                    };
                    Vec::new()
                }
                KeyCode::Enter => {
                    let repo = repo_id.trim().to_owned();
                    if repo.is_empty() {
                        self.status_message = Some("Enter a HuggingFace repo_id first".to_owned());
                        return Vec::new();
                    }
                    let opt_alias = (!alias.trim().is_empty()).then(|| alias.trim().to_owned());
                    self.modal = ModalState::None;
                    self.busy_status = Some(format!("Pulling {repo}..."));
                    vec![TuiEffect::PullModel {
                        repo_id: repo,
                        alias: opt_alias,
                    }]
                }
                KeyCode::Backspace => {
                    if active_field == 0 {
                        repo_id.pop();
                    } else {
                        alias.pop();
                    }
                    self.modal = ModalState::PullModel {
                        repo_id,
                        alias,
                        active_field,
                    };
                    Vec::new()
                }
                KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    if active_field == 0 {
                        repo_id.push(ch);
                    } else {
                        alias.push(ch);
                    }
                    self.modal = ModalState::PullModel {
                        repo_id,
                        alias,
                        active_field,
                    };
                    Vec::new()
                }
                _ => Vec::new(),
            },
        }
    }

    fn submit_input(&mut self) -> Vec<TuiEffect> {
        let Some(prompt) = self.input.submit() else {
            return Vec::new();
        };
        if prompt.starts_with('/') {
            return self.execute_slash_command(&prompt);
        }
        if self.streaming {
            self.status_message = Some("Already streaming — press Esc to cancel first".to_owned());
            return Vec::new();
        }
        let model = self.current_model_id().unwrap_or("default").to_owned();
        self.turns.push(ChatTurn {
            role: ChatRole::User,
            content: prompt,
            reasoning: String::new(),
            stats: None,
            streaming: false,
        });
        let mut messages = Vec::with_capacity(self.turns.len() + 1);
        if !self.sampling.system_prompt.trim().is_empty() {
            messages.push((
                ChatRole::System,
                self.sampling.system_prompt.trim().to_owned(),
            ));
        }
        for turn in &self.turns {
            if matches!(turn.role, ChatRole::User | ChatRole::Assistant) {
                messages.push((turn.role, turn.content.clone()));
            }
        }
        self.turns.push(ChatTurn {
            role: ChatRole::Assistant,
            content: String::new(),
            reasoning: String::new(),
            stats: None,
            streaming: true,
        });
        self.streaming = true;
        self.auto_scroll = true;
        self.status_message = Some(format!("Streaming from {model}... (Esc to cancel)"));
        vec![TuiEffect::SendChat(ChatSubmitPayload {
            model,
            messages,
            sampling: self.sampling.clone(),
        })]
    }

    fn execute_slash_command(&mut self, raw: &str) -> Vec<TuiEffect> {
        let mut parts = raw.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("");
        let arg = parts.next().map_or("", str::trim);

        match cmd {
            "/help" => {
                self.modal = ModalState::Help;
                Vec::new()
            }
            "/clear" => {
                if self.streaming {
                    self.status_message =
                        Some("Cancel active stream (Esc) before /clear".to_owned());
                } else {
                    self.turns.clear();
                    self.scroll_offset = 0;
                    self.auto_scroll = true;
                    self.status_message = Some("Cleared conversation".to_owned());
                }
                Vec::new()
            }
            "/logs" => {
                self.modal = ModalState::Logs { scroll: 0 };
                Vec::new()
            }
            "/model" => {
                if arg.is_empty() {
                    self.status_message = Some("Usage: /model <name>".to_owned());
                    Vec::new()
                } else {
                    self.status_message = Some(format!("Switching to '{arg}'..."));
                    vec![TuiEffect::SwitchModel {
                        model_id: arg.to_owned(),
                    }]
                }
            }
            "/temp" => match arg.parse::<f64>() {
                Ok(v) if v.is_finite() && v >= 0.0 => {
                    self.sampling.temperature = v;
                    self.status_message = Some(format!("temperature = {v:.2}"));
                    Vec::new()
                }
                _ => {
                    self.status_message = Some("Usage: /temp <float >= 0.0>".to_owned());
                    Vec::new()
                }
            },
            "/top_p" => match arg.parse::<f64>() {
                Ok(v) if v.is_finite() && v > 0.0 && v <= 1.0 => {
                    self.sampling.top_p = v;
                    self.status_message = Some(format!("top_p = {v:.2}"));
                    Vec::new()
                }
                _ => {
                    self.status_message = Some("Usage: /top_p <(0.0, 1.0]>".to_owned());
                    Vec::new()
                }
            },
            "/max_tokens" => match arg.parse::<usize>() {
                Ok(n) if n >= 1 => {
                    self.sampling.max_tokens = n;
                    self.status_message = Some(format!("max_tokens = {n}"));
                    Vec::new()
                }
                _ => {
                    self.status_message = Some("Usage: /max_tokens <int >= 1>".to_owned());
                    Vec::new()
                }
            },
            "/think" => match arg.to_ascii_lowercase().as_str() {
                "on" | "true" | "1" => {
                    self.sampling.enable_thinking = true;
                    self.status_message = Some("enable_thinking = on".to_owned());
                    Vec::new()
                }
                "off" | "false" | "0" => {
                    self.sampling.enable_thinking = false;
                    self.status_message = Some("enable_thinking = off".to_owned());
                    Vec::new()
                }
                _ => {
                    self.status_message = Some("Usage: /think on|off".to_owned());
                    Vec::new()
                }
            },
            "/save" => {
                let path = (!arg.is_empty()).then(|| PathBuf::from(arg));
                let markdown = self.export_transcript_markdown();
                vec![TuiEffect::SaveTranscript { path, markdown }]
            }
            "/reload" => {
                if self.is_engine_dirty() {
                    self.emit_save_spec(true)
                } else if let Some(model_id) = self.current_model_id().map(str::to_owned) {
                    self.status_message = Some(format!("Reloading '{model_id}'..."));
                    vec![TuiEffect::SwitchModel { model_id }]
                } else {
                    self.status_message = Some("No active model to reload".to_owned());
                    Vec::new()
                }
            }
            _ => {
                self.status_message = Some(format!("Unknown command '{cmd}' — try /help"));
                Vec::new()
            }
        }
    }

    fn emit_save_spec(&mut self, reload: bool) -> Vec<TuiEffect> {
        let (Some(model_id), Some(spec)) =
            (self.saved_spec_model.clone(), self.editing_spec.clone())
        else {
            self.status_message =
                Some("No registered model selected to save to models.json".to_owned());
            return Vec::new();
        };
        self.status_message = Some(if reload {
            format!("Saving '{model_id}' to models.json and reloading...")
        } else {
            format!("Saving '{model_id}' to models.json...")
        });
        vec![TuiEffect::SaveModelSpec {
            model_id,
            spec: Box::new(spec),
            reload,
        }]
    }

    pub(super) fn scroll_up(&mut self, lines: usize) {
        if self.auto_scroll {
            self.scroll_offset = self.last_max_scroll;
        }
        self.scroll_offset = self.scroll_offset.saturating_sub(lines);
        if self.scroll_offset < self.last_max_scroll {
            self.auto_scroll = false;
        }
    }

    pub(super) fn scroll_down(&mut self, lines: usize) {
        self.scroll_offset = self
            .scroll_offset
            .saturating_add(lines)
            .min(self.last_max_scroll);
        if self.scroll_offset >= self.last_max_scroll {
            self.auto_scroll = true;
        }
    }

    pub(super) fn sync_scroll_bounds(&mut self, total_lines: usize, viewport_height: usize) {
        let max_scroll = total_lines.saturating_sub(viewport_height);
        self.last_max_scroll = max_scroll;
        if self.auto_scroll {
            self.scroll_offset = max_scroll;
        } else {
            self.scroll_offset = self.scroll_offset.min(max_scroll);
            if self.scroll_offset == max_scroll {
                self.auto_scroll = true;
            }
        }
    }

    pub(super) fn export_transcript_markdown(&self) -> String {
        let mut out = String::new();
        let model = self.current_model_id().unwrap_or("unknown");
        let _ = write!(out, "# XeDeek TUI Transcript ({model})\n\n");
        for turn in &self.turns {
            let role = match turn.role {
                ChatRole::User => "User",
                ChatRole::Assistant => "Assistant",
                ChatRole::System => "System",
            };
            let _ = write!(out, "## {role}\n\n");
            if !turn.reasoning.trim().is_empty() {
                out.push_str("<think>\n");
                out.push_str(turn.reasoning.trim());
                out.push_str("\n</think>\n\n");
            }
            out.push_str(turn.content.trim());
            out.push_str("\n\n");
        }
        out
    }

    #[cfg(test)]
    pub(super) fn push_turn_for_test(&mut self, turn: ChatTurn) {
        self.turns.push(turn);
    }

    #[cfg(test)]
    pub(super) fn set_tab_for_test(&mut self, tab: InspectorTab) {
        self.inspector_tab = tab;
    }

    #[cfg(test)]
    pub(super) fn set_modal_for_test(&mut self, modal: ModalState) {
        self.modal = modal;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(code: KeyCode) -> TuiEvent {
        TuiEvent::Key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    fn ctrl_key(ch: char) -> TuiEvent {
        TuiEvent::Key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::CONTROL))
    }

    #[test]
    fn tea_editing_dirty_save_reload_and_slash_commands() {
        let mut app = AppState::new("http://127.0.0.1:8080".to_owned(), None);
        let mut spec = ModelSpec::new("qwen4-35b-a3b");
        spec.max_ctx = Some(16_384);
        let model_row = ModelRow {
            id: "qwen4-35b-a3b".to_owned(),
            spec,
            active: true,
            is_default: true,
            local_ready: true,
            family: Some(ModelFamily::FlashNextMoe),
            arch_label: "flash-next-moe (40L)".to_owned(),
        };
        let snap = TelemetrySnapshot {
            connected: true,
            daemon_state: "ready".to_owned(),
            active_model: Some("qwen4-35b-a3b".to_owned()),
            ..TelemetrySnapshot::default()
        };
        let _ = app.update(TuiEvent::Telemetry {
            snapshot: snap,
            models: vec![model_row],
        });
        assert!(!app.is_engine_dirty());

        let _ = app.update(TuiEvent::Paste("/temp 0.25".to_owned()));
        let effects = app.update(key(KeyCode::Enter));
        assert!(effects.is_empty());
        assert!((app.sampling.temperature - 0.25).abs() < 1e-9);

        let _ = app.update(TuiEvent::Paste("/think off".to_owned()));
        let _ = app.update(key(KeyCode::Enter));
        assert!(!app.sampling.enable_thinking);

        let _ = app.update(key(KeyCode::Tab));
        assert_eq!(app.focus, FocusPane::Inspector);
        app.param_selected = 7;
        let _ = app.update(key(KeyCode::Right));
        assert!(app.is_param_dirty(ParamField::MaxCtx));
        assert!(app.is_engine_dirty());

        let save_effects = app.update(key(KeyCode::Char('s')));
        assert!(matches!(
            save_effects.as_slice(),
            [TuiEffect::SaveModelSpec { reload: false, .. }]
        ));

        let reload_effects = app.update(key(KeyCode::Char('r')));
        assert!(matches!(
            reload_effects.as_slice(),
            [TuiEffect::SaveModelSpec { reload: true, .. }]
        ));
    }

    #[test]
    fn tea_models_tab_switch_confirm_remove_scroll_lock_and_esc_cancel() {
        let mut app = AppState::new("http://127.0.0.1:8080".to_owned(), None);
        let model_row = ModelRow {
            id: "qwen3-8b".to_owned(),
            spec: ModelSpec::new("qwen3-8b"),
            active: false,
            is_default: false,
            local_ready: true,
            family: Some(ModelFamily::Qwen3Dense),
            arch_label: "qwen3-dense (36L)".to_owned(),
        };
        let _ = app.update(TuiEvent::Telemetry {
            snapshot: TelemetrySnapshot::default(),
            models: vec![model_row],
        });

        let _ = app.update(ctrl_key('m'));
        assert_eq!(app.focus, FocusPane::Inspector);
        assert_eq!(app.inspector_tab, InspectorTab::Models);
        let switch_eff = app.update(key(KeyCode::Enter));
        assert!(matches!(
            switch_eff.as_slice(),
            [TuiEffect::SwitchModel { model_id }] if model_id == "qwen3-8b"
        ));

        let _ = app.update(key(KeyCode::Char('x')));
        assert_eq!(
            app.modal,
            ModalState::ConfirmRemove {
                model_id: "qwen3-8b".to_owned()
            }
        );
        let cancel_eff = app.update(key(KeyCode::Char('n')));
        assert!(cancel_eff.is_empty());
        assert_eq!(app.modal, ModalState::None);

        let _ = app.update(key(KeyCode::Char('x')));
        let confirm_eff = app.update(key(KeyCode::Char('y')));
        assert!(matches!(
            confirm_eff.as_slice(),
            [TuiEffect::UnregisterModel { model_id }] if model_id == "qwen3-8b"
        ));

        app.sync_scroll_bounds(100, 20);
        assert!(app.auto_scroll);
        assert_eq!(app.scroll_offset, 80);
        let _ = app.update(key(KeyCode::PageUp));
        assert!(!app.auto_scroll);
        assert_eq!(app.scroll_offset, 70);
        let _ = app.update(key(KeyCode::PageDown));
        assert!(app.auto_scroll);
        assert_eq!(app.scroll_offset, 80);

        app.focus = FocusPane::ChatInput;
        let _ = app.update(TuiEvent::Paste("你好 world".to_owned()));
        let send_eff = app.update(key(KeyCode::Enter));
        assert!(app.streaming);
        assert!(matches!(send_eff.as_slice(), [TuiEffect::SendChat(_)]));
        let esc_eff = app.update(key(KeyCode::Esc));
        assert!(matches!(esc_eff.as_slice(), [TuiEffect::CancelStream]));
    }
}
