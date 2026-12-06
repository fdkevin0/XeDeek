//! SSE event emitter state machines for `/v1/chat/completions` and `/v1/completions` streaming.

use axum::response::sse::Event;
use serde_json::{json, Map, Value};
use xedeek_hf::tokenizer::{ChatStreamOutput, ChatStreamParser, ChatTemplateStyle, ParsedToolCall};

use crate::engine_trait::TokenLogprob;
use crate::forensics::{ChatCompletionParams, ResponseFormat};
use crate::openai::{
    format_chat_logprob_entries, format_text_logprobs, make_sse_chunk,
    make_sse_chunk_with_logprobs, make_text_sse_chunk, make_text_sse_chunk_with_logprobs,
    unix_epoch_sec,
};

pub(crate) enum SseEmitter {
    Chat(ChatSseEmitter),
    Text(TextSseEmitter),
}

impl SseEmitter {
    pub(crate) fn new(params: &ChatCompletionParams, model_name: String) -> Self {
        match params.format {
            ResponseFormat::Chat(style) => {
                Self::Chat(ChatSseEmitter::new(style, params, model_name))
            }
            ResponseFormat::TextCompletion => Self::Text(TextSseEmitter::new(params, model_name)),
        }
    }

    pub(crate) fn emitted_tool_calls(&self) -> bool {
        match self {
            Self::Chat(e) => e.emitted_tool_calls,
            Self::Text(_) => false,
        }
    }

    pub(crate) fn cached_chat_texts(&self) -> Option<(&str, &str)> {
        match self {
            Self::Chat(e) => Some((&e.cached_content, &e.cached_reasoning)),
            Self::Text(_) => None,
        }
    }

    pub(crate) fn into_log_parts(self) -> (String, String, Vec<Value>) {
        match self {
            Self::Chat(e) => (e.logged_content, e.cached_reasoning, e.logged_tool_calls),
            Self::Text(e) => (e.logged_content, String::new(), Vec::new()),
        }
    }

    pub(crate) fn emit_batch(
        &mut self,
        text: &str,
        batch_logprobs: &[TokenLogprob],
        decode_token: impl FnMut(u32) -> String,
        log_enabled: bool,
        out: &mut Vec<Event>,
    ) {
        match self {
            Self::Chat(e) => e.emit_batch(text, batch_logprobs, decode_token, log_enabled, out),
            Self::Text(e) => e.emit_batch(text, batch_logprobs, decode_token, log_enabled, out),
        }
    }

    pub(crate) fn emit_text(&mut self, text: &str, log_enabled: bool, out: &mut Vec<Event>) {
        match self {
            Self::Chat(e) => e.emit_text(text, log_enabled, out),
            Self::Text(e) => e.emit_text_with_decoder(text, |_| String::new(), log_enabled, out),
        }
    }

    pub(crate) fn flush_think_tail(&mut self, log_enabled: bool, out: &mut Vec<Event>) {
        if let Self::Chat(e) = self {
            e.flush_think_tail(log_enabled, out);
        }
    }

    pub(crate) fn finish_stream(
        &mut self,
        decode_token: impl FnMut(u32) -> String,
        log_enabled: bool,
        out: &mut Vec<Event>,
    ) {
        match self {
            Self::Chat(e) => e.finish_stream(log_enabled, out),
            Self::Text(e) => e.finish_stream(decode_token, out),
        }
    }

    pub(crate) fn push_final_chunks(
        &self,
        finish_reason: &str,
        usage: Option<Value>,
        timings: Value,
        out: &mut Vec<Event>,
    ) {
        let (cmpl_id, created, model_name, object, mut final_chunk) = match self {
            Self::Chat(e) => (
                e.cmpl_id.as_str(),
                e.created,
                e.model_name.as_str(),
                "chat.completion.chunk",
                make_sse_chunk(
                    &e.cmpl_id,
                    e.created,
                    &e.model_name,
                    json!({}),
                    Some(finish_reason),
                ),
            ),
            Self::Text(e) => (
                e.cmpl_id.as_str(),
                e.created,
                e.model_name.as_str(),
                "text_completion",
                make_text_sse_chunk(
                    &e.cmpl_id,
                    e.created,
                    &e.model_name,
                    "",
                    Some(finish_reason),
                ),
            ),
        };

        if let Some(usage) = usage {
            out.push(Event::default().data(final_chunk.to_string()));
            let usage_chunk = json!({
                "id": cmpl_id,
                "object": object,
                "created": created,
                "model": model_name,
                "choices": [],
                "usage": usage,
                "timings": timings,
            });
            out.push(Event::default().data(usage_chunk.to_string()));
        } else {
            final_chunk["timings"] = timings;
            out.push(Event::default().data(final_chunk.to_string()));
        }
        out.push(Event::default().data("[DONE]"));
    }
}

pub(crate) struct TextSseEmitter {
    cmpl_id: String,
    created: i64,
    model_name: String,
    logprobs_enabled: bool,
    text_offset: usize,
    pending_logprobs: Vec<TokenLogprob>,
    logged_content: String,
}

impl TextSseEmitter {
    fn new(params: &ChatCompletionParams, model_name: String) -> Self {
        Self {
            cmpl_id: params.cmpl_id.clone(),
            created: unix_epoch_sec(),
            model_name,
            logprobs_enabled: params.logprobs_enabled,
            text_offset: 0,
            pending_logprobs: Vec::new(),
            logged_content: String::new(),
        }
    }

    fn emit_batch(
        &mut self,
        text: &str,
        batch_logprobs: &[TokenLogprob],
        decode_token: impl FnMut(u32) -> String,
        log_enabled: bool,
        out: &mut Vec<Event>,
    ) {
        if self.logprobs_enabled && !batch_logprobs.is_empty() {
            self.pending_logprobs.extend_from_slice(batch_logprobs);
        }
        self.emit_text_with_decoder(text, decode_token, log_enabled, out);
    }

    fn emit_text_with_decoder(
        &mut self,
        text: &str,
        decode_token: impl FnMut(u32) -> String,
        log_enabled: bool,
        out: &mut Vec<Event>,
    ) {
        if text.is_empty() {
            return;
        }
        if log_enabled {
            self.logged_content.push_str(text);
        }
        let logprobs_val = if self.logprobs_enabled && !self.pending_logprobs.is_empty() {
            let drained = std::mem::take(&mut self.pending_logprobs);
            format_text_logprobs(&drained, &mut self.text_offset, decode_token)
        } else {
            Value::Null
        };
        let chunk = make_text_sse_chunk_with_logprobs(
            &self.cmpl_id,
            self.created,
            &self.model_name,
            text,
            logprobs_val,
            None,
        );
        out.push(Event::default().data(chunk.to_string()));
    }

    fn finish_stream(&mut self, decode_token: impl FnMut(u32) -> String, out: &mut Vec<Event>) {
        if self.logprobs_enabled && !self.pending_logprobs.is_empty() {
            let drained = std::mem::take(&mut self.pending_logprobs);
            let logprobs_val = format_text_logprobs(&drained, &mut self.text_offset, decode_token);
            let chunk = make_text_sse_chunk_with_logprobs(
                &self.cmpl_id,
                self.created,
                &self.model_name,
                "",
                logprobs_val,
                None,
            );
            out.push(Event::default().data(chunk.to_string()));
        }
    }
}

pub(crate) struct ChatSseEmitter {
    cmpl_id: String,
    created: i64,
    model_name: String,
    logprobs_enabled: bool,
    sent_role: bool,
    emitted_tool_calls: bool,
    tool_call_index: usize,
    pending_logprobs: Vec<Value>,
    cached_reasoning: String,
    cached_content: String,
    logged_content: String,
    logged_tool_calls: Vec<Value>,
    parser: ChatStreamParser,
}

impl ChatSseEmitter {
    fn new(style: ChatTemplateStyle, params: &ChatCompletionParams, model_name: String) -> Self {
        Self {
            cmpl_id: params.cmpl_id.clone(),
            created: unix_epoch_sec(),
            model_name,
            logprobs_enabled: params.logprobs_enabled,
            sent_role: false,
            emitted_tool_calls: false,
            tool_call_index: 0,
            pending_logprobs: Vec::new(),
            cached_reasoning: String::new(),
            cached_content: String::new(),
            logged_content: String::new(),
            logged_tool_calls: Vec::new(),
            parser: ChatStreamParser::new(style, params.initially_in_think, params.has_tools),
        }
    }

    fn emit_batch(
        &mut self,
        text: &str,
        batch_logprobs: &[TokenLogprob],
        decode_token: impl FnMut(u32) -> String,
        log_enabled: bool,
        out: &mut Vec<Event>,
    ) {
        if self.logprobs_enabled && !batch_logprobs.is_empty() {
            self.pending_logprobs
                .extend(format_chat_logprob_entries(batch_logprobs, decode_token));
        }
        self.emit_text(text, log_enabled, out);
    }

    fn emit_parsed(&mut self, parsed: &ChatStreamOutput, log_enabled: bool, out: &mut Vec<Event>) {
        self.cached_reasoning.push_str(&parsed.reasoning);
        self.cached_content.push_str(&parsed.raw_content);
        self.emit_reasoning(&parsed.reasoning, out);
        self.emit_content(&parsed.content, log_enabled, out);
        self.emit_tool_calls(&parsed.tool_calls, log_enabled, out);
    }

    fn flush_think_tail(&mut self, log_enabled: bool, out: &mut Vec<Event>) {
        let rem = self.parser.flush();
        self.emit_parsed(&rem, log_enabled, out);
    }

    fn finish_stream(&mut self, _log_enabled: bool, out: &mut Vec<Event>) {
        if !self.sent_role {
            let mut delta = Map::new();
            delta.insert("content".into(), json!(""));
            self.emit_delta(delta, out);
        } else if self.logprobs_enabled && !self.pending_logprobs.is_empty() {
            self.emit_delta(Map::new(), out);
        }
    }

    fn emit_delta(&mut self, mut delta: Map<String, Value>, out: &mut Vec<Event>) {
        if !self.sent_role {
            delta.insert("role".into(), json!("assistant"));
            self.sent_role = true;
        }
        let logprobs_val = if self.logprobs_enabled && !self.pending_logprobs.is_empty() {
            let drained = std::mem::take(&mut self.pending_logprobs);
            json!({ "content": drained })
        } else {
            Value::Null
        };
        let chunk = make_sse_chunk_with_logprobs(
            &self.cmpl_id,
            self.created,
            &self.model_name,
            Value::Object(delta),
            logprobs_val,
            None,
        );
        out.push(Event::default().data(chunk.to_string()));
    }

    fn emit_reasoning(&mut self, text: &str, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        let mut delta = Map::new();
        delta.insert("reasoning_content".into(), json!(text));
        self.emit_delta(delta, out);
    }

    fn emit_content(&mut self, text: &str, log_enabled: bool, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        if log_enabled {
            self.logged_content.push_str(text);
        }
        let mut delta = Map::new();
        delta.insert("content".into(), json!(text));
        self.emit_delta(delta, out);
    }

    fn emit_tool_calls(
        &mut self,
        calls: &[ParsedToolCall],
        log_enabled: bool,
        out: &mut Vec<Event>,
    ) {
        for tc in calls {
            let tc_json = json!({
                "id": tc.id,
                "type": "function",
                "function": { "name": tc.name, "arguments": tc.arguments },
            });
            if log_enabled {
                self.logged_tool_calls.push(tc_json);
            }
            let idx = self.tool_call_index;
            self.tool_call_index += 1;
            let mut delta = Map::new();
            delta.insert(
                "tool_calls".into(),
                json!([{
                    "index": idx,
                    "id": tc.id,
                    "type": "function",
                    "function": { "name": tc.name, "arguments": tc.arguments },
                }]),
            );
            self.emit_delta(delta, out);
            self.emitted_tool_calls = true;
        }
    }

    fn emit_text(&mut self, text: &str, log_enabled: bool, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        let parsed = self.parser.push(text);
        self.emit_parsed(&parsed, log_enabled, out);
    }
}
