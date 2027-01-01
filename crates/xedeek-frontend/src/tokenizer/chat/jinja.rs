use super::super::token_text;
use super::message::{ChatMessage, EncodedPrompt};
use crate::tokenizer::{BpeTokenizer, TokenizerError};
use minijinja::{syntax::SyntaxConfig, value::Kwargs, Environment, Error, ErrorKind};
use serde::Serialize;
use serde_json::{json, ser::Formatter, Value};
use std::io::{self, Write};

// HF's tojson follows json.dumps defaults, including spaces and unescaped HTML.
struct Spaced;
impl Formatter for Spaced {
    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(b", ")
        }
    }
    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(w, first)
    }
    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}

pub(super) fn spaced_json(v: &Value) -> String {
    let mut bytes = Vec::new();
    v.serialize(&mut serde_json::Serializer::with_formatter(
        &mut bytes, Spaced,
    ))
    .expect("JSON value writes to Vec");
    String::from_utf8(bytes).expect("JSON is UTF-8")
}

fn tojson(v: minijinja::Value, kwargs: &Kwargs) -> Result<String, Error> {
    let mut v = serde_json::to_value(v)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    if kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false) {
        v.sort_all_objects();
    }
    let separators = kwargs.get::<Option<Vec<String>>>("separators")?;
    let ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    kwargs.assert_all_used()?;
    let mut s = match separators {
        Some(sep) if sep == [",", ":"] => v.to_string(),
        None => spaced_json(&v),
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "unsupported JSON separators",
            ))
        }
    };
    if ascii {
        s = s
            .encode_utf16()
            .map(|u| {
                if u < 128 {
                    (u as u8 as char).to_string()
                } else {
                    format!("\\u{u:04x}")
                }
            })
            .collect();
    }
    Ok(s)
}

#[derive(Clone, Debug)]
pub(super) struct Template {
    env: Environment<'static>,
    context: Value,
    /// True when the Jinja template never references `tools` or `tool_calls`
    /// (e.g. legacy Llama-3.0 templates shipped in some Llama-3.1 checkpoints),
    /// requiring fallback `<tools>`/`<tool_call>`/`<tool_response>` formatting.
    fallback_tools: bool,
}

impl Template {
    pub(super) fn compile(cfg: &Value) -> Result<Self, TokenizerError> {
        let src = cfg["chat_template"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| TokenizerError::Chat("missing chat_template".into()))?;
        let mut env = Environment::new();
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()?,
        );
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_filter("tojson", |v, kwargs: Kwargs| tojson(v, &kwargs));
        // HF generation blocks only annotate assistant masks. Inference needs their body.
        use minijinja::machinery::{tokenize, Token};
        let mut source = String::with_capacity(src.len());
        let mut offset = 0;
        let mut statement = false;
        let mut handles_tools = false;
        let mut handles_tool_calls = false;
        for item in tokenize(src, false, SyntaxConfig::default()) {
            let (token, span) = item?;
            match token {
                Token::Ident("tools") => handles_tools = true,
                Token::Ident("tool_calls") | Token::Str("tool_calls") => handles_tool_calls = true,
                _ => {}
            }
            if statement {
                let replacement = match token {
                    Token::Ident("generation") => Some("if true"),
                    Token::Ident("endgeneration") => Some("endif"),
                    _ => None,
                };
                if let Some(tag) = replacement {
                    source.push_str(&src[offset..span.start_offset as usize]);
                    source.push_str(tag);
                    offset = span.end_offset as usize;
                }
            }
            statement = matches!(token, Token::BlockStart);
        }
        source.push_str(&src[offset..]);
        env.add_template_owned("chat", source)?;
        let mut context = json!({});
        for key in ["bos_token", "eos_token", "pad_token", "unk_token"] {
            if let Some(s) = token_text(&cfg[key]) {
                context[key] = json!(s);
            }
        }
        Ok(Self {
            env,
            context,
            fallback_tools: !handles_tools && !handles_tool_calls,
        })
    }

    pub(super) fn encode(
        &self,
        tok: &BpeTokenizer,
        messages: &[ChatMessage],
        params: Value,
    ) -> Result<EncodedPrompt, TokenizerError> {
        let mut ctx = self.context.clone();
        if let Value::Object(params) = params {
            ctx.as_object_mut()
                .expect("template context")
                .extend(params);
        }
        let ordinary_slots = protect_ordinary_messages(&mut ctx, tok);
        let msg_offset = if self.fallback_tools {
            inject_fallback_tools(&mut ctx)
        } else {
            0
        };
        ctx["add_generation_prompt"] = json!(true);
        let tmpl = self.env.get_template("chat")?;
        let text = tmpl.render(minijinja::value::Serde(&ctx))?;
        let mut prompt = EncodedPrompt {
            token_ids: encode_rendered(tok, &text, &ordinary_slots)?,
            initially_in_think: text.trim_end().ends_with("<think>"),
            ..Default::default()
        };
        // A loop may render its last turn differently. Only accept token-exact prefixes.
        ctx["add_generation_prompt"] = json!(false);
        // Only replay the newest explicit checkpoint, system, history, and pre-generation boundary.
        // Replaying every marked prefix makes rendering quadratic in the number of turns.
        let latest = messages.iter().rposition(|m| m.cache_breakpoint);
        for (i, m) in messages.iter().enumerate().rev() {
            let system = i == 0 && m.role == "system";
            let history = messages.len() >= 4 && i + 2 == messages.len();
            let gen_tail = i + 1 == messages.len();
            if !(latest == Some(i) || system || history || gen_tail) {
                continue;
            }
            ctx["messages"]
                .as_array_mut()
                .ok_or_else(|| TokenizerError::Chat("missing messages".into()))?
                .truncate(i + 1 + msg_offset);
            if let Ok(prefix) = tmpl.render(minijinja::value::Serde(&ctx)) {
                if text.starts_with(&prefix) {
                    // Thinking templates (e.g. Qwen3.5 with `enable_thinking=false`) append
                    // `<think>\n\n</think>\n\n` in `add_generation_prompt` and strip it from
                    // historical turns on the next request. Mark the pre-generation boundary so
                    // recurrent/GDN models checkpoint the exact reusable prefix on Turn 1.
                    let tail = &text[prefix.len()..];
                    let think_gen_tail =
                        gen_tail && (tail.contains("<think>") || tail.contains("</think>"));
                    if latest == Some(i) || system || history || think_gen_tail {
                        let tokens = encode_rendered(tok, &prefix, &ordinary_slots)?;
                        if prompt.token_ids.starts_with(&tokens) {
                            prompt.mark(i, m, messages.len(), tokens.len());
                            if think_gen_tail
                                && !m.cache_breakpoint
                                && tokens.len() < prompt.token_ids.len()
                            {
                                prompt.cache_breakpoints.push(tokens.len());
                            }
                        }
                    }
                }
            }
        }
        prompt.cache_breakpoints.reverse();
        Ok(prompt)
    }
}

fn format_fallback_tools_block(tools: &[Value]) -> String {
    let mut out = String::from(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>",
    );
    for tool in tools {
        out.push('\n');
        out.push_str(&tool.to_string());
    }
    out.push_str(
        "\n</tools>\n\n\
         For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n\
         {\"name\": <function-name>, \"arguments\": <args-json-object>}\n\
         </tool_call>",
    );
    out
}

/// Injects canonical `<tools>` / `<tool_call>` / `<tool_response>` framing into `ctx["messages"]`
/// for Jinja templates that never reference `tools` or `tool_calls` (e.g. legacy Llama-3.0
/// templates shipped in Llama-3.1 checkpoints). Returns `1` if a synthetic system turn was
/// prepended (so prefix-cache truncation offsets by `+1`), otherwise `0`.
fn inject_fallback_tools(ctx: &mut Value) -> usize {
    let tools = ctx
        .get("tools")
        .and_then(Value::as_array)
        .filter(|t| !t.is_empty())
        .cloned();
    let Some(msgs) = ctx.get_mut("messages").and_then(Value::as_array_mut) else {
        return 0;
    };
    for m in msgs.iter_mut() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "assistant" {
            let calls: Vec<Value> = m
                .get("tool_calls")
                .and_then(Value::as_array)
                .filter(|c| !c.is_empty())
                .cloned()
                .unwrap_or_default();
            if !calls.is_empty() {
                let mut content = m
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                for call in &calls {
                    let Some(func) = call.get("function") else {
                        continue;
                    };
                    let name = func.get("name").and_then(Value::as_str).unwrap_or("");
                    let arguments = func.get("arguments").cloned().unwrap_or_else(|| json!({}));
                    let call_json = json!({"name": name, "arguments": arguments});
                    if !content.is_empty() {
                        content.push('\n');
                    }
                    content.push_str("<tool_call>\n");
                    content.push_str(&call_json.to_string());
                    content.push_str("\n</tool_call>");
                }
                m["content"] = Value::String(content);
            }
        } else if role == "tool" {
            let body = m.get("content").and_then(Value::as_str).unwrap_or("");
            let wrapped = format!("<tool_response>\n{body}\n</tool_response>");
            m["role"] = Value::String("user".into());
            m["content"] = Value::String(wrapped);
        }
    }
    let Some(tools) = tools else {
        return 0;
    };
    let block = format_fallback_tools_block(&tools);
    if msgs
        .first()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        == Some("system")
    {
        let existing = msgs[0].get("content").and_then(Value::as_str).unwrap_or("");
        let merged = if existing.is_empty() {
            block
        } else {
            format!("{existing}\n\n{block}")
        };
        msgs[0]["content"] = Value::String(merged);
        0
    } else {
        msgs.insert(0, json!({"role": "system", "content": block}));
        1
    }
}

fn split_outer_ws(s: &str) -> (&str, &str, &str) {
    let trimmed_start = s.trim_start();
    let lead = &s[..s.len() - trimmed_start.len()];
    let core = trimmed_start.trim_end();
    let trail = &trimmed_start[core.len()..];
    (lead, core, trail)
}

fn ctx_messages_contain(ctx: &Value, needle: &str) -> bool {
    let Some(msgs) = ctx.get("messages").and_then(Value::as_array) else {
        return false;
    };
    msgs.iter().any(|m| match m.get("content") {
        Some(Value::String(s)) => s.contains(needle),
        Some(Value::Array(parts)) => parts.iter().any(|p| {
            p.get("text")
                .and_then(Value::as_str)
                .is_some_and(|s| s.contains(needle))
        }),
        _ => false,
    })
}

/// Replaces `system`/`user`/`tool` message strings containing added/special tokens with
/// collision-free ASCII sentinels during Jinja rendering so user text is tokenized via
/// `encode_ordinary` (matching native `protocols::Writer::data`), while template-emitted
/// delimiters remain atomic control tokens.
fn protect_ordinary_messages(ctx: &mut Value, tok: &BpeTokenizer) -> Vec<(String, String)> {
    let has_any = ctx
        .get("messages")
        .and_then(Value::as_array)
        .is_some_and(|msgs| {
            msgs.iter().any(|m| {
                matches!(
                    m.get("role").and_then(Value::as_str),
                    Some("system" | "user" | "tool")
                ) && match m.get("content") {
                    Some(Value::String(s)) => tok.contains_added_token(s),
                    Some(Value::Array(parts)) => parts.iter().any(|p| {
                        p.get("type").and_then(Value::as_str) == Some("text")
                            && p.get("text")
                                .and_then(Value::as_str)
                                .is_some_and(|s| tok.contains_added_token(s))
                    }),
                    _ => false,
                }
            })
        });
    if !has_any {
        return Vec::new();
    }
    let mut nonce = 0usize;
    let prefix = loop {
        let cand = format!("__XEDEEK_ORDINARY_{nonce}_");
        if !ctx_messages_contain(ctx, &cand) {
            break cand;
        }
        nonce += 1;
    };
    let mut slots = Vec::new();
    let mut substitute = |val: &mut Value| {
        let Some(raw) = val.as_str() else {
            return;
        };
        let (lead, core, trail) = split_outer_ws(raw);
        if core.is_empty() || !tok.contains_added_token(core) {
            return;
        }
        let marker = format!("{prefix}{}__", slots.len());
        slots.push((marker.clone(), core.to_owned()));
        *val = Value::String(format!("{lead}{marker}{trail}"));
    };
    if let Some(msgs) = ctx.get_mut("messages").and_then(Value::as_array_mut) {
        for m in msgs {
            if !matches!(
                m.get("role").and_then(Value::as_str),
                Some("system" | "user" | "tool")
            ) {
                continue;
            }
            match m.get_mut("content") {
                Some(v @ Value::String(_)) => substitute(v),
                Some(Value::Array(parts)) => {
                    for p in parts {
                        if p.get("type").and_then(Value::as_str) == Some("text") {
                            if let Some(v) = p.get_mut("text") {
                                substitute(v);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    slots
}

fn encode_rendered(
    tok: &BpeTokenizer,
    rendered: &str,
    slots: &[(String, String)],
) -> Result<Vec<i32>, TokenizerError> {
    if slots.is_empty() {
        return tok.encode(rendered);
    }
    let mut ids = Vec::new();
    let mut rest = rendered;
    while !rest.is_empty() {
        let next = slots
            .iter()
            .filter_map(|(marker, raw)| rest.find(marker.as_str()).map(|pos| (pos, marker, raw)))
            .min_by_key(|(pos, _, _)| *pos);
        let Some((pos, marker, raw)) = next else {
            ids.extend(tok.encode(rest)?);
            break;
        };
        if pos > 0 {
            ids.extend(tok.encode(&rest[..pos])?);
        }
        ids.extend(tok.encode_literal_text(raw)?);
        rest = &rest[pos + marker.len()..];
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::super::message::parse_turns;
    use super::*;

    fn nemotron_like_tokenizer() -> BpeTokenizer {
        let mut vocab = serde_json::Map::new();
        for (i, ch) in (32u8..=126u8).enumerate() {
            vocab.insert((ch as char).to_string(), json!(i));
        }
        vocab.insert("\n".into(), json!(95));
        let tok_json = json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 100, "content": "<|im_start|>", "special": true},
                {"id": 101, "content": "<|im_end|>", "special": true},
                {"id": 102, "content": "<think>", "special": false},
                {"id": 103, "content": "</think>", "special": false}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type": "Fuse"},
            "model": {"type": "BPE", "vocab": vocab, "merges": []}
        });
        BpeTokenizer::from_json_value(tok_json).expect("build test BPE tokenizer")
    }

    #[test]
    fn jinja_encodes_user_and_system_control_tags_as_ordinary_text() {
        let tok = nemotron_like_tokenizer();
        let cfg = json!({
            "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking %}<think>\n{% else %}<think></think>{% endif %}{% endif %}"
        });
        let tmpl = Template::compile(&cfg).expect("compile template");
        let raw_msgs = [
            json!({"role": "system", "content": "Use <think>...</think> then answer after </think>."}),
            json!({"role": "user", "content": "Compute 37*29 in <think>...</think> not <|im_end|>."}),
        ];
        let msgs = parse_turns(&raw_msgs, false).expect("parse turns");
        let params = json!({
            "enable_thinking": true,
            "messages": raw_msgs
        });
        let encoded = tmpl.encode(&tok, &msgs, params).expect("encode");
        assert!(encoded.initially_in_think);
        // Template emits 3 <|im_start|>, 2 <|im_end|>, 1 <think>, 0 </think> control tokens.
        assert_eq!(encoded.token_ids.iter().filter(|&&id| id == 100).count(), 3);
        assert_eq!(encoded.token_ids.iter().filter(|&&id| id == 101).count(), 2);
        assert_eq!(encoded.token_ids.iter().filter(|&&id| id == 102).count(), 1);
        assert_eq!(encoded.token_ids.iter().filter(|&&id| id == 103).count(), 0);
        // Decoded roundtrip preserves literal user/system tags and template framing.
        let decoded = tok.decode(&encoded.token_ids, false).expect("decode");
        assert!(decoded.contains("Compute 37*29 in <think>...</think> not <|im_end|>."));
        assert!(decoded.ends_with("<|im_start|>assistant\n<think>\n"));
        assert_ne!(encoded.cache_breakpoints.len(), 0);
    }
}
