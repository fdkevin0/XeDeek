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
        for item in tokenize(src, false, SyntaxConfig::default()) {
            let (token, span) = item?;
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
        Ok(Self { env, context })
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
        ctx["add_generation_prompt"] = json!(true);
        let tmpl = self.env.get_template("chat")?;
        let text = tmpl.render(minijinja::value::Serde(&ctx))?;
        let mut prompt = EncodedPrompt {
            token_ids: tok.encode(&text)?,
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
                .truncate(i + 1);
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
                        let tokens = tok.encode(&prefix)?;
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
