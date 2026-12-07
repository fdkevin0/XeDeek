//! Streaming `<tool_call>...</tool_call>` parser and batch extractor (XML & JSON).

use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value};

use crate::tokenizer::chat_template::trim_ws;
use crate::tokenizer::stream_parsers::partial_tag_suffix_len;

const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

/// Default maximum buffered bytes for an unclosed `<tool_call>` block (`1 MiB`).
pub const DEFAULT_MAX_TOOL_CALL_BYTES: usize = 1024 * 1024;

static TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_default_tool_call_id() -> String {
    let seq = TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    format!("call_{seq}")
}

/// Parsed OpenAI-compatible function tool call extracted from `<tool_call>` tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    /// Generated unique call identifier (default `call_<seq>`).
    pub id: String,
    /// Target function name.
    pub name: String,
    /// JSON-serialized arguments string.
    pub arguments: String,
}

fn try_parse_tool_call_xml(
    inner: &str,
    next_id: &mut dyn FnMut() -> String,
) -> Option<ParsedToolCall> {
    const FN_PREFIX: &str = "<function=";
    const FN_CLOSE: &str = "</function>";
    const PARAM_PREFIX: &str = "<parameter=";
    const PARAM_CLOSE: &str = "</parameter>";

    let fn_start = inner.find(FN_PREFIX)?;
    let name_start = fn_start + FN_PREFIX.len();
    let fn_gt = name_start + inner[name_start..].find('>')?;
    let fn_name = trim_ws(&inner[name_start..fn_gt]);
    if fn_name.is_empty() {
        return None;
    }

    let body_start = fn_gt + 1;
    let body_end = inner[body_start..]
        .find(FN_CLOSE)
        .map_or(inner.len(), |rel| body_start + rel);
    let body = &inner[body_start..body_end];

    let mut args = Map::new();
    let mut pos = 0;
    while pos < body.len() {
        let Some(rel_p) = body[pos..].find(PARAM_PREFIX) else {
            break;
        };
        let key_start = pos + rel_p + PARAM_PREFIX.len();
        let Some(rel_gt) = body[key_start..].find('>') else {
            break;
        };
        let p_gt = key_start + rel_gt;
        let key = trim_ws(&body[key_start..p_gt]);
        let val_start = p_gt + 1;
        let Some(rel_end) = body[val_start..].find(PARAM_CLOSE) else {
            break;
        };
        let p_end = val_start + rel_end;
        let mut val_sv = &body[val_start..p_end];
        if let Some(rest) = val_sv.strip_prefix("\r\n") {
            val_sv = rest;
        } else if let Some(rest) = val_sv.strip_prefix('\n') {
            val_sv = rest;
        }
        if let Some(rest) = val_sv.strip_suffix("\r\n") {
            val_sv = rest;
        } else if let Some(rest) = val_sv.strip_suffix('\n') {
            val_sv = rest;
        }

        if !key.is_empty() {
            let parsed = serde_json::from_str::<Value>(val_sv);
            let json_val = match parsed {
                Ok(v) if !v.is_string() => v,
                _ => Value::String(val_sv.to_owned()),
            };
            args.insert(key.to_owned(), json_val);
        }
        pos = p_end + PARAM_CLOSE.len();
    }

    Some(ParsedToolCall {
        id: next_id(),
        name: fn_name.to_owned(),
        arguments: Value::Object(args).to_string(),
    })
}

fn try_parse_tool_call_json(
    inner: &str,
    next_id: &mut dyn FnMut() -> String,
) -> Option<ParsedToolCall> {
    let obj = serde_json::from_str::<Value>(inner).ok()?;
    let name = obj.get("name")?.as_str()?.to_owned();
    let arguments = match obj.get("arguments") {
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => "{}".to_owned(),
    };
    Some(ParsedToolCall {
        id: next_id(),
        name,
        arguments,
    })
}

fn try_parse_tool_call_glm4(
    inner: &str,
    next_id: &mut dyn FnMut() -> String,
) -> Option<ParsedToolCall> {
    const KEY_OPEN: &str = "<arg_key>";
    const KEY_CLOSE: &str = "</arg_key>";
    const VAL_OPEN: &str = "<arg_value>";
    const VAL_CLOSE: &str = "</arg_value>";

    let first_key = inner.find(KEY_OPEN);
    let trimmed_all = trim_ws(inner);
    if trimmed_all.is_empty() || trimmed_all.starts_with('{') || trimmed_all.starts_with('<') {
        return None;
    }
    let fn_name = if let Some(pos) = first_key {
        trim_ws(&inner[..pos])
    } else {
        // Parameterless GLM-4 tool call: `<tool_call>get_time</tool_call>`
        if trimmed_all.contains(char::is_whitespace) {
            return None;
        }
        trimmed_all
    };
    if fn_name.is_empty() {
        return None;
    }

    let mut args = Map::new();
    let mut pos = first_key.unwrap_or(inner.len());
    while pos < inner.len() {
        let Some(rel_ko) = inner[pos..].find(KEY_OPEN) else {
            break;
        };
        let ks = pos + rel_ko + KEY_OPEN.len();
        let Some(rel_kc) = inner[ks..].find(KEY_CLOSE) else {
            break;
        };
        let key = trim_ws(&inner[ks..ks + rel_kc]);
        let after_kc = ks + rel_kc + KEY_CLOSE.len();
        let Some(rel_vo) = inner[after_kc..].find(VAL_OPEN) else {
            break;
        };
        let vs = after_kc + rel_vo + VAL_OPEN.len();
        let Some(rel_vc) = inner[vs..].find(VAL_CLOSE) else {
            break;
        };
        let val_sv = trim_ws(&inner[vs..vs + rel_vc]);
        if !key.is_empty() {
            let parsed = serde_json::from_str::<Value>(val_sv);
            let json_val = match parsed {
                Ok(v) if !v.is_string() => v,
                _ => Value::String(val_sv.to_owned()),
            };
            args.insert(key.to_owned(), json_val);
        }
        pos = vs + rel_vc + VAL_CLOSE.len();
    }

    Some(ParsedToolCall {
        id: next_id(),
        name: fn_name.to_owned(),
        arguments: Value::Object(args).to_string(),
    })
}

fn try_parse_tool_call(inner: &str, next_id: &mut dyn FnMut() -> String) -> Option<ParsedToolCall> {
    try_parse_tool_call_xml(inner, next_id)
        .or_else(|| try_parse_tool_call_json(inner, next_id))
        .or_else(|| try_parse_tool_call_glm4(inner, next_id))
}

/// Extracts `<tool_call>...</tool_call>` blocks (both Qwen3.8 XML and Qwen3 JSON)
/// from `text`, removing matched blocks and trimming surrounding whitespace when
/// at least one call is extracted.
pub fn extract_tool_calls(text: &mut String) -> Vec<ParsedToolCall> {
    extract_tool_calls_with_id_gen(text, next_default_tool_call_id)
}

/// Extracts `<tool_call>...</tool_call>` blocks using an explicit call-ID generator seam.
pub fn extract_tool_calls_with_id_gen<F>(text: &mut String, mut next_id: F) -> Vec<ParsedToolCall>
where
    F: FnMut() -> String,
{
    let mut calls = Vec::new();
    let mut cleaned = String::with_capacity(text.len());
    let mut pos = 0;

    while pos < text.len() {
        let Some(rel_open) = text[pos..].find(TOOL_OPEN) else {
            cleaned.push_str(&text[pos..]);
            break;
        };
        let open_pos = pos + rel_open;
        let body_start = open_pos + TOOL_OPEN.len();
        let Some(rel_close) = text[body_start..].find(TOOL_CLOSE) else {
            cleaned.push_str(&text[pos..]);
            break;
        };
        let close_pos = body_start + rel_close;
        if let Some(call) = try_parse_tool_call(&text[body_start..close_pos], &mut next_id) {
            cleaned.push_str(&text[pos..open_pos]);
            calls.push(call);
        } else {
            cleaned.push_str(&text[pos..close_pos + TOOL_CLOSE.len()]);
        }
        pos = close_pos + TOOL_CLOSE.len();
    }

    if !calls.is_empty() {
        *text = trim_ws(&cleaned).to_owned();
    }
    calls
}

/// Output chunk produced by [`ToolCallStreamParser`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCallOutput {
    /// Non-tool-call content ready to emit.
    pub content: String,
    /// Completed tool calls parsed from `<tool_call>...</tool_call>` blocks.
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Streaming parser for `<tool_call>...</tool_call>` blocks (XML and JSON)
/// with bounded buffering on unclosed `<tool_call>` tags.
#[derive(Debug, Clone)]
pub struct ToolCallStreamParser {
    in_call: bool,
    buf: String,
    max_buffer_bytes: usize,
    id_prefix: Option<String>,
    local_seq: u64,
}

impl Default for ToolCallStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolCallStreamParser {
    /// Creates a new [`ToolCallStreamParser`] with [`DEFAULT_MAX_TOOL_CALL_BYTES`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            in_call: false,
            buf: String::new(),
            max_buffer_bytes: DEFAULT_MAX_TOOL_CALL_BYTES,
            id_prefix: None,
            local_seq: 0,
        }
    }

    /// Configures the maximum buffered byte length for an unclosed `<tool_call>` block.
    ///
    /// When exceeded before `</tool_call>` arrives, the parser aborts the unclosed block and
    /// emits `<tool_call>` plus buffered bytes as ordinary content.
    #[must_use]
    pub const fn with_max_buffer_bytes(mut self, max_buffer_bytes: usize) -> Self {
        self.max_buffer_bytes = max_buffer_bytes;
        self
    }

    /// Configures a deterministic per-parser call-ID prefix (`<prefix>_1`, `<prefix>_2`, ...).
    #[must_use]
    pub fn with_id_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.id_prefix = Some(prefix.into());
        self.local_seq = 0;
        self
    }

    fn next_call_id(&mut self) -> String {
        if let Some(ref prefix) = self.id_prefix {
            self.local_seq += 1;
            format!("{prefix}_{}", self.local_seq)
        } else {
            next_default_tool_call_id()
        }
    }

    /// Feeds incremental content text into the parser.
    #[must_use]
    pub fn push(&mut self, text: &str) -> ToolCallOutput {
        let mut out = ToolCallOutput::default();
        self.buf.push_str(text);
        self.drain(&mut out, false);
        out
    }

    /// Flushes any remaining buffered text at end-of-stream.
    #[must_use]
    pub fn flush(&mut self) -> ToolCallOutput {
        let mut out = ToolCallOutput::default();
        self.drain(&mut out, true);
        out
    }

    fn drain(&mut self, out: &mut ToolCallOutput, flush: bool) {
        while !self.buf.is_empty() {
            if !self.in_call {
                if let Some(pos) = self.buf.find(TOOL_OPEN) {
                    if pos > 0 {
                        out.content.push_str(&self.buf[..pos]);
                    }
                    self.buf.drain(..pos + TOOL_OPEN.len());
                    self.in_call = true;
                    continue;
                }
                if flush {
                    out.content.push_str(&self.buf);
                    self.buf.clear();
                    break;
                }
                let hold = partial_tag_suffix_len(&self.buf, TOOL_OPEN);
                let safe = self.buf.len() - hold;
                if safe > 0 {
                    out.content.push_str(&self.buf[..safe]);
                    self.buf.drain(..safe);
                }
                break;
            }

            if let Some(close_pos) = self.buf.find(TOOL_CLOSE) {
                let inner = self.buf[..close_pos].to_owned();
                let mut next_id = || self.next_call_id();
                if let Some(call) = try_parse_tool_call(&inner, &mut next_id) {
                    out.tool_calls.push(call);
                } else {
                    out.content.push_str(TOOL_OPEN);
                    out.content.push_str(&inner);
                    out.content.push_str(TOOL_CLOSE);
                }
                self.buf.drain(..close_pos + TOOL_CLOSE.len());
                self.in_call = false;
                continue;
            }
            if flush || self.buf.len() > self.max_buffer_bytes {
                out.content.push_str(TOOL_OPEN);
                out.content.push_str(&self.buf);
                self.buf.clear();
                self.in_call = false;
            }
            break;
        }
    }
}
