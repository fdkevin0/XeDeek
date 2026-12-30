//! Tool-call payload parsers (XML, JSON, GLM-4) and deterministic call-ID generator.

use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value};

use super::message::trim_ws;

/// Default maximum buffered bytes for an unclosed tool-call block (`1 MiB`).
pub(crate) const DEFAULT_MAX_TOOL_CALL_BYTES: usize = 1024 * 1024;

static TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Default)]
pub(super) struct ToolCallParser {
    prefix: Option<String>,
    local_seq: u64,
}

impl ToolCallParser {
    pub(super) fn set_prefix(&mut self, prefix: String) {
        self.prefix = Some(prefix);
        self.local_seq = 0;
    }

    fn call(&mut self, name: &str, arguments: String) -> ParsedToolCall {
        let id = if let Some(ref prefix) = self.prefix {
            self.local_seq += 1;
            format!("{prefix}_{}", self.local_seq)
        } else {
            format!("call_{}", TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed) + 1)
        };
        ParsedToolCall {
            id,
            name: name.to_owned(),
            arguments,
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

// The model's parameter syntax is not XML. Preserve raw text between the delimiters.
fn take_field<'a>(rest: &mut &'a str, open: &str, close: &str) -> Option<&'a str> {
    let (_, field) = rest.split_once(open)?;
    let (value, next) = field.split_once(close)?;
    *rest = next;
    Some(value)
}

impl ToolCallParser {
    pub(super) fn xml_call(&mut self, mut body: &str) -> Option<ParsedToolCall> {
        let name = trim_ws(take_field(&mut body, "<function=", ">")?);
        if name.is_empty() {
            return None;
        }
        let mut rest = body.split_once("</function>").map_or(body, |(s, _)| s);
        let mut args = Map::new();
        while let Some(key) = take_field(&mut rest, "<parameter=", ">") {
            let Some((value, next)) = rest.split_once("</parameter>") else {
                break;
            };
            rest = next;
            let key = trim_ws(key);
            if !key.is_empty() {
                // Only the single framing newline on each side belongs to the protocol.
                let value = value
                    .strip_prefix("\r\n")
                    .or_else(|| value.strip_prefix('\n'))
                    .unwrap_or(value);
                let value = value
                    .strip_suffix("\r\n")
                    .or_else(|| value.strip_suffix('\n'))
                    .unwrap_or(value);
                args.insert(key.to_owned(), parse_param_value(value));
            }
        }
        Some(self.call(name, Value::Object(args).to_string()))
    }

    pub(super) fn json_call(&mut self, body: &str, keys: &[&str]) -> Option<ParsedToolCall> {
        let obj: Value = serde_json::from_str(body).ok()?;
        let name = obj["name"].as_str()?;
        let args = match keys.iter().find_map(|&k| obj.get(k)) {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => "{}".to_owned(),
        };
        Some(self.call(name, args))
    }

    fn glm_call(&mut self, body: &str) -> Option<ParsedToolCall> {
        let text = trim_ws(body);
        if text.starts_with(['{', '<']) {
            return None;
        }
        let name = match body.split_once("<arg_key>") {
            Some((name, _)) => trim_ws(name),
            None if !text.contains(char::is_whitespace) => text,
            None => return None,
        };
        if name.is_empty() {
            return None;
        }
        let mut rest = body;
        let mut args = Map::new();
        while let Some(key) = take_field(&mut rest, "<arg_key>", "</arg_key>") {
            let Some(value) = take_field(&mut rest, "<arg_value>", "</arg_value>") else {
                break;
            };
            let key = trim_ws(key);
            if !key.is_empty() {
                args.insert(key.to_owned(), parse_param_value(trim_ws(value)));
            }
        }
        Some(self.call(name, Value::Object(args).to_string()))
    }

    /// Parses attribute-based XML tool calls (`<function name="fn"><param name="k">v</param></function>`),
    /// unwrapping optional `<![CDATA[...]]>` blocks as emitted by MiniCPM5's chat template.
    pub(super) fn attr_xml_call(&mut self, body: &str) -> Option<ParsedToolCall> {
        let after_open = body.trim_start().strip_prefix("<function ").unwrap_or(body);
        let (mut attrs, mut rest) = after_open.split_once('>')?;
        let name = trim_ws(take_field(&mut attrs, "name=\"", "\"")?);
        if name.is_empty() {
            return None;
        }
        rest = rest.split_once("</function>").map_or(rest, |(s, _)| s);
        let mut args = Map::new();
        while let Some(mut pattrs) = take_field(&mut rest, "<param ", ">") {
            let Some((raw_val, next)) = rest.split_once("</param>") else {
                break;
            };
            rest = next;
            let Some(key) = take_field(&mut pattrs, "name=\"", "\"") else {
                continue;
            };
            let key = trim_ws(key);
            if !key.is_empty() {
                let value = raw_val
                    .strip_prefix("<![CDATA[")
                    .and_then(|s| s.strip_suffix("]]>"))
                    .unwrap_or(raw_val);
                args.insert(key.to_owned(), parse_param_value(value));
            }
        }
        Some(self.call(name, Value::Object(args).to_string()))
    }

    pub(super) fn chatml_call(&mut self, body: &str) -> Option<ParsedToolCall> {
        self.xml_call(body)
            .or_else(|| self.attr_xml_call(body))
            .or_else(|| self.json_call(body, &["arguments"]))
            .or_else(|| self.glm_call(body))
    }

    pub(super) fn named_call(&mut self, name: &str, raw: &str) -> ParsedToolCall {
        let text = raw.trim();
        let arguments = if text.is_empty() {
            "{}".to_owned()
        } else {
            serde_json::from_str::<Value>(text).map_or_else(|_| text.to_owned(), |v| v.to_string())
        };
        self.call(name, arguments)
    }

    /// Strict parser for delimited `[TOOL_CALLS]name[ARGS]{...}` payloads: requires a
    /// whitespace-free function name and either empty arguments or a complete RFC 8259 JSON
    /// object, returning `None` on truncated, malformed, or non-object payloads.
    pub(super) fn mistral_call(&mut self, name: &str, raw: &str) -> Option<ParsedToolCall> {
        let name = trim_ws(name);
        if name.is_empty() || name.chars().any(char::is_whitespace) {
            return None;
        }
        let text = trim_ws(raw);
        let arguments = if text.is_empty() {
            "{}".to_owned()
        } else {
            let val: Value = serde_json::from_str(text).ok()?;
            if !val.is_object() {
                return None;
            }
            val.to_string()
        };
        Some(self.call(name, arguments))
    }
}
