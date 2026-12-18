//! Tool-call payload parsers (XML, JSON, GLM-4) and deterministic call-ID generator.

use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value};

use crate::tokenizer::chat_template::trim_ws;

/// Default maximum buffered bytes for an unclosed tool-call block (`1 MiB`).
pub(crate) const DEFAULT_MAX_TOOL_CALL_BYTES: usize = 1024 * 1024;

static TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_default_tool_call_id() -> String {
    format!("call_{}", TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed) + 1)
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CallIdGen {
    prefix: Option<String>,
    local_seq: u64,
}

impl CallIdGen {
    pub(crate) const fn new() -> Self {
        Self {
            prefix: None,
            local_seq: 0,
        }
    }

    pub(crate) fn set_prefix(&mut self, prefix: String) {
        self.prefix = Some(prefix);
        self.local_seq = 0;
    }

    pub(crate) fn next(&mut self) -> String {
        if let Some(ref prefix) = self.prefix {
            self.local_seq += 1;
            format!("{prefix}_{}", self.local_seq)
        } else {
            next_default_tool_call_id()
        }
    }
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

fn parse_param_value(raw: &str) -> Value {
    match serde_json::from_str::<Value>(raw) {
        Ok(v) if !v.is_string() => v,
        _ => Value::String(raw.to_owned()),
    }
}

fn try_parse_tool_call_xml(
    inner: &str,
    next_id: &mut dyn FnMut() -> String,
) -> Option<ParsedToolCall> {
    const FN_PREFIX: &str = "<function=";
    const PARAM_PREFIX: &str = "<parameter=";
    const PARAM_CLOSE: &str = "</parameter>";

    let name_start = inner.find(FN_PREFIX)? + FN_PREFIX.len();
    let fn_gt = name_start + inner[name_start..].find('>')?;
    let fn_name = trim_ws(&inner[name_start..fn_gt]);
    if fn_name.is_empty() {
        return None;
    }

    let body_start = fn_gt + 1;
    let body_end = inner[body_start..]
        .find("</function>")
        .map_or(inner.len(), |rel| body_start + rel);
    let body = &inner[body_start..body_end];

    let mut args = Map::new();
    let mut pos = 0;
    while let Some(rel_p) = body[pos..].find(PARAM_PREFIX) {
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
        let val_sv = body[val_start..p_end]
            .strip_prefix("\r\n")
            .or_else(|| body[val_start..p_end].strip_prefix('\n'))
            .unwrap_or(&body[val_start..p_end]);
        let val_sv = val_sv
            .strip_suffix("\r\n")
            .or_else(|| val_sv.strip_suffix('\n'))
            .unwrap_or(val_sv);
        if !key.is_empty() {
            args.insert(key.to_owned(), parse_param_value(val_sv));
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

    let trimmed_all = trim_ws(inner);
    if trimmed_all.is_empty() || trimmed_all.starts_with(['{', '<']) {
        return None;
    }
    let first_key = inner.find(KEY_OPEN);
    let fn_name = match first_key {
        Some(pos) => trim_ws(&inner[..pos]),
        None if !trimmed_all.contains(char::is_whitespace) => trimmed_all,
        None => return None,
    };
    if fn_name.is_empty() {
        return None;
    }

    let mut args = Map::new();
    let mut pos = first_key.unwrap_or(inner.len());
    while let Some(rel_ko) = inner[pos..].find(KEY_OPEN) {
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
        if !key.is_empty() {
            args.insert(
                key.to_owned(),
                parse_param_value(trim_ws(&inner[vs..vs + rel_vc])),
            );
        }
        pos = vs + rel_vc + VAL_CLOSE.len();
    }

    Some(ParsedToolCall {
        id: next_id(),
        name: fn_name.to_owned(),
        arguments: Value::Object(args).to_string(),
    })
}

pub(crate) fn try_parse_tool_call(
    inner: &str,
    next_id: &mut dyn FnMut() -> String,
) -> Option<ParsedToolCall> {
    try_parse_tool_call_xml(inner, next_id)
        .or_else(|| try_parse_tool_call_json(inner, next_id))
        .or_else(|| try_parse_tool_call_glm4(inner, next_id))
}
