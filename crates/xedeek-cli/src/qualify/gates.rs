//! Functional correctness gates (`load`, `chat`, `reasoning`, `tools`, `needle`) for
//! `xedeek qualify`.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::qualify::client::{ChatCompletionRequest, ChatCompletionResponse, OpenAiQualifyClient};
use crate::qualify::prompts::{
    contains_isolated_answer, count_replacement_chars, detect_looping, parse_reasoning_output,
    truncate_chars, PanelMessage, PromptPanel,
};

/// Result of Gate 1 (`load`): `GET /v1/models` lists the target model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LoadGateResult {
    /// Whether the target model was listed by `/v1/models`.
    pub passed: bool,
    /// Target model identifier expected to be loaded.
    pub target_model: String,
    /// Models returned by `/v1/models`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub listed_models: Option<Vec<String>>,
    /// Error message when the HTTP or JSON call failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Result of Gate 2 (`chat`): short answer with `finish_reason == "stop"`, zero `U+FFFD`, non-looping.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ChatGateResult {
    /// Whether the chat gate passed all criteria.
    pub passed: bool,
    /// Completion `finish_reason` reported by the server.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// Number of Unicode replacement characters (`U+FFFD`) in the response.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fffd_count: Option<usize>,
    /// Whether degenerate repetition/looping was detected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub looping: Option<bool>,
    /// Completion token count reported in `usage.completion_tokens`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    /// Truncated response preview (at most 160 characters).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
    /// Error message when the request or panel lookup failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Result of Gate 3 (`reasoning`): `<think>...</think>` separation + isolated exact answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReasoningGateResult {
    /// Whether reasoning separation, exact answer, UTF-8 integrity, and non-looping all passed.
    pub passed: bool,
    /// Whether non-empty thinking trace and non-empty final answer were separated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_think_separation: Option<bool>,
    /// Expected answer string from the prompt panel.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_answer: Option<String>,
    /// Whether `expected_answer` appeared isolated (not embedded in a larger number).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exact_match: Option<bool>,
    /// Number of `U+FFFD` replacement characters across thinking + answer text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fffd_count: Option<usize>,
    /// Whether degenerate repetition/looping was detected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub looping: Option<bool>,
    /// Truncated final answer preview (at most 120 characters).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer_preview: Option<String>,
    /// Error message when the request or panel lookup failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Result of Gate 4 (`tools`): multi-turn tool call invocation and verbatim secret extraction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ToolsGateResult {
    /// Whether tool invocation, secret extraction, UTF-8 integrity, and non-looping all passed.
    pub passed: bool,
    /// Whether the expected tool was invoked on Turn 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_invoked: Option<bool>,
    /// Expected tool function name (populated when Turn 1 fails to invoke the tool).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_tool: Option<String>,
    /// Tool call identifier sent back in Turn 2.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    /// Secret passcode returned by the simulated tool.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_secret: Option<String>,
    /// Whether Turn 2 quoted `expected_secret` verbatim.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secret_found: Option<bool>,
    /// Number of `U+FFFD` replacement characters in Turn 2 output.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fffd_count: Option<usize>,
    /// Whether degenerate looping was detected in Turn 2 output.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub looping: Option<bool>,
    /// Truncated Turn 1 content preview when tool invocation failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn1_preview: Option<String>,
    /// Truncated Turn 2 content preview (at most 160 characters).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn2_preview: Option<String>,
    /// Error message when the request or panel lookup failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Result of Gate 5 (`needle`): long-context retrieval + Turn-2 warm prefix-cache hit.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NeedleGateResult {
    /// Whether Turn 1 retrieval, Turn 2 retrieval, warm prefix cache hit, and UTF-8 integrity passed.
    pub passed: bool,
    /// Target haystack context length in approximate tokens.
    pub target_ctx: usize,
    /// Prompt tokens reported on Turn 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_turn1: Option<u64>,
    /// Prompt tokens reported on Turn 2.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_turn2: Option<u64>,
    /// Fractional depth of the deepest Turn-1 needle.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_depth: Option<f64>,
    /// Expected passkey for the deepest Turn-1 needle.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_passkey: Option<String>,
    /// Whether Turn 1 found the deep needle passkey.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn1_passkey_found: Option<bool>,
    /// Whether Turn 2 found the shallow needle passkey.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn2_passkey_found: Option<bool>,
    /// Prefix-cached prompt tokens reported on Turn 1.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn1_cached_tokens: Option<u64>,
    /// Prefix-cached prompt tokens reported on Turn 2 (must be `> 0` to pass).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn2_cached_tokens: Option<u64>,
    /// Turn 1 wall-clock latency in seconds (rounded to 3 decimal places).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn1_wall_s: Option<f64>,
    /// Turn 2 wall-clock latency in seconds (rounded to 3 decimal places).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn2_wall_s: Option<f64>,
    /// Error message when haystack generation or HTTP requests failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Complete set of 5 functional gate results with canonical schema-v2 JSON key names.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GateResults {
    /// Gate 1 (`load`): `/v1/models` check.
    pub load: LoadGateResult,
    /// Gate 2 (`chat`): basic chat coherence & stop check.
    pub chat: ChatGateResult,
    /// Gate 3 (`reasoning`): `<think>...</think>` separation & exact math answer check.
    pub reasoning: ReasoningGateResult,
    /// Gate 4 (`tools`): multi-turn tool-calling round-trip check.
    pub tools: ToolsGateResult,
    /// Gate 5 (`needle`): long-context retrieval & warm prefix cache check.
    pub needle: NeedleGateResult,
}

impl GateResults {
    /// Returns the ordered `(name, passed)` summary across all 5 gates.
    #[must_use]
    pub const fn statuses(&self) -> [(&'static str, bool); 5] {
        [
            ("load", self.load.passed),
            ("chat", self.chat.passed),
            ("reasoning", self.reasoning.passed),
            ("tools", self.tools.passed),
            ("needle", self.needle.passed),
        ]
    }
}

fn messages_to_json(messages: &[PanelMessage]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| json!({ "role": m.role, "content": m.content }))
        .collect()
}

fn round_3(val: f64) -> f64 {
    (val * 1_000.0).round() / 1_000.0
}

/// Extracted tool call details from an assistant Turn 1 response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedToolCall {
    /// Tool call identifier (`tool_calls[0].id` or fallback `"call_qualify_1"` / `"call_qualify_inline_1"`).
    pub call_id: String,
    /// Parsed JSON argument map (empty on malformed JSON).
    pub arguments: Map<String, Value>,
}

/// Extracts an expected tool call from either OpenAI structured `tool_calls` or inline
/// `<tool_call>{...}</tool_call>` markup.
#[must_use]
pub fn extract_tool_call(
    response: &ChatCompletionResponse,
    expected_tool: &str,
) -> Option<ExtractedToolCall> {
    if let Some(tc) = response.tool_calls.first() {
        let fn_obj = tc.get("function");
        let name = fn_obj.and_then(|f| f.get("name")).and_then(Value::as_str);
        if name == Some(expected_tool) {
            let call_id = tc
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("call_qualify_1")
                .to_owned();
            let args = match fn_obj.and_then(|f| f.get("arguments")) {
                Some(Value::String(raw)) => serde_json::from_str::<Value>(raw)
                    .ok()
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default(),
                Some(Value::Object(map)) => map.clone(),
                _ => Map::new(),
            };
            return Some(ExtractedToolCall {
                call_id,
                arguments: args,
            });
        }
    }

    if let Some(open_idx) = response.content.find("<tool_call>") {
        let after_open = &response.content[open_idx + "<tool_call>".len()..];
        if let Some(close_rel) = after_open.find("</tool_call>") {
            let inner = after_open[..close_rel].trim();
            if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(inner) {
                if obj.get("name").and_then(Value::as_str) == Some(expected_tool) {
                    let args = obj
                        .get("arguments")
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default();
                    return Some(ExtractedToolCall {
                        call_id: "call_qualify_inline_1".to_owned(),
                        arguments: args,
                    });
                }
            }
        }
    }

    None
}

/// Runs Gate 1 (`load`): checks that `GET /v1/models` lists `client.model()`.
pub async fn gate_load(client: &OpenAiQualifyClient) -> LoadGateResult {
    match client.list_models().await {
        Ok(model_ids) => {
            let passed = model_ids.iter().any(|id| id == client.model());
            LoadGateResult {
                passed,
                target_model: client.model().to_owned(),
                listed_models: Some(model_ids),
                error: None,
            }
        }
        Err(err) => LoadGateResult {
            passed: false,
            target_model: client.model().to_owned(),
            listed_models: None,
            error: Some(format!("{err:#}")),
        },
    }
}

/// Runs Gate 2 (`chat`): short completion with `finish_reason == "stop"`, zero `U+FFFD`, non-looping.
pub async fn gate_chat(client: &OpenAiQualifyClient, panel: &PromptPanel) -> ChatGateResult {
    let spec = match panel.prompt_by_id("en_chat") {
        Ok(s) => s,
        Err(err) => {
            return ChatGateResult {
                passed: false,
                finish_reason: None,
                fffd_count: None,
                looping: None,
                completion_tokens: None,
                preview: None,
                error: Some(format!("{err:#}")),
            };
        }
    };

    let req = ChatCompletionRequest {
        messages: messages_to_json(&spec.messages),
        max_tokens: spec.max_tokens.unwrap_or(512),
        temperature: spec.temperature.unwrap_or(0.0),
        tools: None,
        extra_body: None,
    };

    match client.chat(&req).await {
        Ok(resp) => {
            let fffd = count_replacement_chars(&resp.content);
            let looping = detect_looping(&resp.content);
            let trimmed = resp.content.trim();
            let passed = resp.finish_reason.as_deref() == Some("stop")
                && !trimmed.is_empty()
                && fffd == 0
                && !looping;
            ChatGateResult {
                passed,
                finish_reason: resp.finish_reason,
                fffd_count: Some(fffd),
                looping: Some(looping),
                completion_tokens: resp.completion_tokens,
                preview: Some(truncate_chars(trimmed, 160)),
                error: None,
            }
        }
        Err(err) => ChatGateResult {
            passed: false,
            finish_reason: None,
            fffd_count: None,
            looping: None,
            completion_tokens: None,
            preview: None,
            error: Some(format!("{err:#}")),
        },
    }
}

/// Runs Gate 3 (`reasoning`): `<think>...</think>` separation (`enable_thinking=true`) + exact answer.
pub async fn gate_reasoning(
    client: &OpenAiQualifyClient,
    panel: &PromptPanel,
) -> ReasoningGateResult {
    let spec = match panel.prompt_by_id("reasoning_math") {
        Ok(s) => s,
        Err(err) => {
            return ReasoningGateResult {
                passed: false,
                has_think_separation: None,
                expected_answer: None,
                exact_match: None,
                fffd_count: None,
                looping: None,
                answer_preview: None,
                error: Some(format!("{err:#}")),
            };
        }
    };

    let Some(expected_raw) = spec.expected_answer.as_deref() else {
        return ReasoningGateResult {
            passed: false,
            has_think_separation: None,
            expected_answer: None,
            exact_match: None,
            fffd_count: None,
            looping: None,
            answer_preview: None,
            error: Some("prompt 'reasoning_math' is missing expected_answer".to_owned()),
        };
    };
    let expected = expected_raw.trim().to_owned();

    let mut extra = Map::new();
    extra.insert(
        "chat_template_kwargs".to_owned(),
        json!({ "enable_thinking": true }),
    );
    let req = ChatCompletionRequest {
        messages: messages_to_json(&spec.messages),
        max_tokens: spec.max_tokens.unwrap_or(1024),
        temperature: spec.temperature.unwrap_or(0.0),
        tools: None,
        extra_body: Some(extra),
    };

    match client.chat(&req).await {
        Ok(resp) => {
            let parsed = parse_reasoning_output(&resp.content, &resp.reasoning_content);
            let combined = format!("{}\n{}", parsed.think_text, parsed.answer_text);
            let fffd = count_replacement_chars(&combined);
            let looping = detect_looping(&combined);
            let exact_match = contains_isolated_answer(&parsed.answer_text, &expected);
            let passed = parsed.has_separation && exact_match && fffd == 0 && !looping;
            ReasoningGateResult {
                passed,
                has_think_separation: Some(parsed.has_separation),
                expected_answer: Some(expected),
                exact_match: Some(exact_match),
                fffd_count: Some(fffd),
                looping: Some(looping),
                answer_preview: Some(truncate_chars(&parsed.answer_text, 120)),
                error: None,
            }
        }
        Err(err) => ReasoningGateResult {
            passed: false,
            has_think_separation: None,
            expected_answer: Some(expected),
            exact_match: None,
            fffd_count: None,
            looping: None,
            answer_preview: None,
            error: Some(format!("{err:#}")),
        },
    }
}

/// Runs Gate 4 (`tools`): two-turn tool-calling round-trip with verbatim secret code verification.
pub async fn gate_tools(client: &OpenAiQualifyClient, panel: &PromptPanel) -> ToolsGateResult {
    let err_result = |msg: String| ToolsGateResult {
        passed: false,
        tool_invoked: None,
        expected_tool: None,
        call_id: None,
        expected_secret: None,
        secret_found: None,
        fffd_count: None,
        looping: None,
        turn1_preview: None,
        turn2_preview: None,
        error: Some(msg),
    };

    let spec = match panel.prompt_by_id("tool_roundtrip") {
        Ok(s) => s,
        Err(err) => return err_result(format!("{err:#}")),
    };
    let (Some(tool_name), Some(arg_key), Some(arg_value), Some(secret_code), Some(tools)) = (
        spec.tool_name.as_deref(),
        spec.tool_arg_key.as_deref(),
        spec.tool_arg_value.as_deref(),
        spec.tool_secret_code.as_deref(),
        spec.tools.as_ref(),
    ) else {
        return err_result("prompt 'tool_roundtrip' is missing required tool fields".to_owned());
    };

    let base_messages = messages_to_json(&spec.messages);
    let max_tokens = spec.max_tokens.unwrap_or(256);
    let temperature = spec.temperature.unwrap_or(0.0);

    let turn1_req = ChatCompletionRequest {
        messages: base_messages.clone(),
        max_tokens,
        temperature,
        tools: Some(tools.clone()),
        extra_body: None,
    };

    let turn1 = match client.chat(&turn1_req).await {
        Ok(resp) => resp,
        Err(err) => return err_result(format!("{err:#}")),
    };

    let Some(extracted) = extract_tool_call(&turn1, tool_name) else {
        return ToolsGateResult {
            passed: false,
            tool_invoked: Some(false),
            expected_tool: Some(tool_name.to_owned()),
            call_id: None,
            expected_secret: None,
            secret_found: None,
            fffd_count: None,
            looping: None,
            turn1_preview: Some(truncate_chars(&turn1.content, 160)),
            turn2_preview: None,
            error: None,
        };
    };

    let mut assistant_msg = Map::new();
    assistant_msg.insert("role".to_owned(), Value::String("assistant".to_owned()));
    assistant_msg.insert("content".to_owned(), Value::String(turn1.content.clone()));
    if !turn1.tool_calls.is_empty() {
        assistant_msg.insert(
            "tool_calls".to_owned(),
            Value::Array(turn1.tool_calls.clone()),
        );
    }

    let arg_val = extracted
        .arguments
        .get(arg_key)
        .cloned()
        .unwrap_or_else(|| Value::String(arg_value.to_owned()));
    let mut tool_payload = Map::new();
    tool_payload.insert(arg_key.to_owned(), arg_val);
    tool_payload.insert("passcode".to_owned(), Value::String(secret_code.to_owned()));
    let tool_result_str = Value::Object(tool_payload).to_string();

    let mut turn2_messages = base_messages;
    turn2_messages.push(Value::Object(assistant_msg));
    turn2_messages.push(json!({
        "role": "tool",
        "tool_call_id": extracted.call_id,
        "name": tool_name,
        "content": tool_result_str,
    }));

    let turn2_req = ChatCompletionRequest {
        messages: turn2_messages,
        max_tokens,
        temperature,
        tools: Some(tools.clone()),
        extra_body: None,
    };

    match client.chat(&turn2_req).await {
        Ok(turn2) => {
            let fffd = count_replacement_chars(&turn2.content);
            let looping = detect_looping(&turn2.content);
            let secret_found = turn2.content.contains(secret_code);
            let passed = secret_found && fffd == 0 && !looping;
            ToolsGateResult {
                passed,
                tool_invoked: Some(true),
                expected_tool: None,
                call_id: Some(extracted.call_id),
                expected_secret: Some(secret_code.to_owned()),
                secret_found: Some(secret_found),
                fffd_count: Some(fffd),
                looping: Some(looping),
                turn1_preview: None,
                turn2_preview: Some(truncate_chars(turn2.content.trim(), 160)),
                error: None,
            }
        }
        Err(err) => err_result(format!("{err:#}")),
    }
}

/// Runs Gate 5 (`needle`): long-context needle retrieval (~85% depth) + Turn-2 warm prefix cache hit.
pub async fn gate_needle(
    client: &OpenAiQualifyClient,
    panel: &PromptPanel,
    needle_ctx: usize,
) -> NeedleGateResult {
    let err_result = |msg: String| NeedleGateResult {
        passed: false,
        target_ctx: needle_ctx,
        prompt_tokens_turn1: None,
        prompt_tokens_turn2: None,
        target_depth: None,
        target_passkey: None,
        turn1_passkey_found: None,
        turn2_passkey_found: None,
        turn1_cached_tokens: None,
        turn2_cached_tokens: None,
        turn1_wall_s: None,
        turn2_wall_s: None,
        error: Some(msg),
    };

    let run_tag = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
        .to_string();

    let (doc, needles) = match panel.build_needle_haystack(needle_ctx, &run_tag) {
        Ok(res) => res,
        Err(err) => return err_result(format!("{err:#}")),
    };

    let Some(target_needle) = needles.iter().max_by(|a, b| a.depth.total_cmp(&b.depth)) else {
        return err_result("needle haystack produced no target needles".to_owned());
    };
    let Some(shallow_needle) = needles.iter().min_by(|a, b| a.depth.total_cmp(&b.depth)) else {
        return err_result("needle haystack produced no shallow needles".to_owned());
    };

    let sys_msg = json!({
        "role": "system",
        "content": "You are a precise document retrieval assistant. \
    Answer strictly from the provided document with ONLY the exact passkey code."
    });
    let turn1_user = json!({
        "role": "user",
        "content": format!(
            "{doc}\n\nQuestion: What is the exact passkey code for AUDIT RECORD #{}? Reply with ONLY the passkey code.",
            target_needle.index
        )
    });

    let turn1_req = ChatCompletionRequest {
        messages: vec![sys_msg.clone(), turn1_user.clone()],
        max_tokens: 512,
        temperature: 0.0,
        tools: None,
        extra_body: None,
    };

    let turn1 = match client.chat(&turn1_req).await {
        Ok(r) => r,
        Err(err) => return err_result(format!("{err:#}")),
    };
    let t1_hit = turn1.content.contains(&target_needle.passkey);
    let t1_fffd = count_replacement_chars(&turn1.content);

    let turn2_req = ChatCompletionRequest {
        messages: vec![
            sys_msg,
            turn1_user,
            json!({ "role": "assistant", "content": turn1.content }),
            json!({
                "role": "user",
                "content": format!(
                    "Question: What is the exact passkey code for AUDIT RECORD #{}? Reply with ONLY the passkey code.",
                    shallow_needle.index
                )
            }),
        ],
        max_tokens: 512,
        temperature: 0.0,
        tools: None,
        extra_body: None,
    };

    let turn2 = match client.chat(&turn2_req).await {
        Ok(r) => r,
        Err(err) => return err_result(format!("{err:#}")),
    };
    let t2_hit = turn2.content.contains(&shallow_needle.passkey);
    let t2_cached = turn2.cached_tokens;
    let t2_fffd = count_replacement_chars(&turn2.content);

    NeedleGateResult {
        passed: t1_hit && t2_hit && t2_cached > 0 && t1_fffd == 0 && t2_fffd == 0,
        target_ctx: needle_ctx,
        prompt_tokens_turn1: turn1.prompt_tokens,
        prompt_tokens_turn2: turn2.prompt_tokens,
        target_depth: Some(target_needle.depth),
        target_passkey: Some(target_needle.passkey.clone()),
        turn1_passkey_found: Some(t1_hit),
        turn2_passkey_found: Some(t2_hit),
        turn1_cached_tokens: Some(turn1.cached_tokens),
        turn2_cached_tokens: Some(t2_cached),
        turn1_wall_s: Some(round_3(turn1.wall_s)),
        turn2_wall_s: Some(round_3(turn2.wall_s)),
        error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_tool_call_supports_structured_and_inline_markup() {
        let structured = ChatCompletionResponse {
            tool_calls: vec![json!({
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_vault_passcode",
                    "arguments": "{\"vault_id\":\"ARC-770-VAULT\"}"
                }
            })],
            ..ChatCompletionResponse::default()
        };
        let ext = extract_tool_call(&structured, "get_vault_passcode").expect("structured call");
        assert_eq!(ext.call_id, "call_1");
        assert_eq!(
            ext.arguments.get("vault_id").and_then(Value::as_str),
            Some("ARC-770-VAULT")
        );

        let inline = ChatCompletionResponse {
            content: "Sure:\n<tool_call>\n{\"name\":\"get_vault_passcode\",\"arguments\":{\"vault_id\":\"ARC-770-VAULT\"}}\n</tool_call>".to_owned(),
            ..ChatCompletionResponse::default()
        };
        let ext_inline = extract_tool_call(&inline, "get_vault_passcode").expect("inline call");
        assert_eq!(ext_inline.call_id, "call_qualify_inline_1");
        assert_eq!(
            ext_inline.arguments.get("vault_id").and_then(Value::as_str),
            Some("ARC-770-VAULT")
        );

        assert!(extract_tool_call(&inline, "wrong_tool").is_none());
    }
}
