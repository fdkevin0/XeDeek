//! Functional correctness gates (`load`, `chat`, `reasoning`, `tools`, `needle`) for
//! `xedeek qualify`.

use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::client::{
    ChatCompletionRequest, ChatCompletionResponse, HttpDaemonClient, ResponseMode,
};
use crate::qualify::prompts::{
    contains_isolated_answer, count_replacement_chars, detect_looping, parse_reasoning_output,
    truncate_chars, PanelMessage, PromptPanel,
};

/// Result of a single qualification gate, serialized with canonical flat schema-v2 JSON keys.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct GateResult {
    /// Whether the gate passed all criteria.
    pub passed: bool,
    /// Error message when the HTTP/JSON call or panel lookup failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Gate-specific flat JSON metrics/diagnostics.
    #[serde(flatten)]
    pub details: Map<String, Value>,
}

impl GateResult {
    fn err(msg: impl Into<String>, details: Map<String, Value>) -> Self {
        Self {
            passed: false,
            error: Some(msg.into()),
            details,
        }
    }

    fn with_details(
        passed: bool,
        entries: impl IntoIterator<Item = (&'static str, Value)>,
    ) -> Self {
        let mut details = Map::new();
        for (k, v) in entries {
            if !v.is_null() {
                details.insert(k.to_owned(), v);
            }
        }
        Self {
            passed,
            error: None,
            details,
        }
    }

    /// Reads an optional boolean field from [`Self::details`].
    #[must_use]
    pub fn detail_bool(&self, key: &str) -> Option<bool> {
        self.details.get(key).and_then(Value::as_bool)
    }

    /// Reads an optional unsigned integer field from [`Self::details`].
    #[must_use]
    pub fn detail_u64(&self, key: &str) -> Option<u64> {
        self.details.get(key).and_then(Value::as_u64)
    }

    /// Reads an optional string field from [`Self::details`].
    #[must_use]
    pub fn detail_str(&self, key: &str) -> Option<&str> {
        self.details.get(key).and_then(Value::as_str)
    }
}

/// Complete set of 5 functional gate results with canonical schema-v2 JSON key names.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GateResults {
    /// Gate 1 (`load`): `/v1/models` check.
    pub load: GateResult,
    /// Gate 2 (`chat`): basic chat coherence & stop check.
    pub chat: GateResult,
    /// Gate 3 (`reasoning`): `<think>...</think>` separation & exact math answer check.
    pub reasoning: GateResult,
    /// Gate 4 (`tools`): multi-turn tool-calling round-trip check.
    pub tools: GateResult,
    /// Gate 5 (`needle`): long-context retrieval & warm prefix cache check.
    pub needle: GateResult,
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
        if tc["function"]["name"].as_str() == Some(expected_tool) {
            let call_id = tc["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .unwrap_or("call_qualify_1")
                .to_owned();
            let arguments = match tc.pointer("/function/arguments") {
                Some(Value::String(raw)) => serde_json::from_str::<Value>(raw)
                    .ok()
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default(),
                Some(Value::Object(map)) => map.clone(),
                _ => Map::new(),
            };
            return Some(ExtractedToolCall { call_id, arguments });
        }
    }
    let after = response.content.split_once("<tool_call>")?.1;
    let inner = after.split_once("</tool_call>")?.0.trim();
    let Value::Object(obj) = serde_json::from_str::<Value>(inner).ok()? else {
        return None;
    };
    (obj.get("name").and_then(Value::as_str) == Some(expected_tool)).then(|| ExtractedToolCall {
        call_id: "call_qualify_inline_1".to_owned(),
        arguments: obj
            .get("arguments")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default(),
    })
}

/// Runs Gate 1 (`load`): checks that `GET /v1/models` lists `model`.
pub async fn gate_load(client: &HttpDaemonClient, model: &str) -> GateResult {
    match client.list_models().await {
        Ok(ids) => GateResult::with_details(
            ids.iter().any(|id| id == model),
            [
                ("target_model", json!(model)),
                ("listed_models", json!(ids)),
            ],
        ),
        Err(err) => GateResult::err(
            format!("{err:#}"),
            Map::from_iter([("target_model".into(), json!(model))]),
        ),
    }
}

fn chat_req(
    messages: Vec<Value>,
    max_tokens: usize,
    temperature: f64,
    tools: Option<Vec<Value>>,
    extra_body: Option<Map<String, Value>>,
) -> ChatCompletionRequest {
    ChatCompletionRequest {
        messages,
        max_tokens,
        temperature,
        tools,
        extra_body,
    }
}

fn text_quality(text: &str) -> (usize, bool) {
    (count_replacement_chars(text), detect_looping(text))
}

fn gate_result(res: anyhow::Result<GateResult>) -> GateResult {
    res.unwrap_or_else(|err| GateResult::err(format!("{err:#}"), Map::new()))
}

/// Runs Gate 2 (`chat`) on a completed, non-empty answer without corruption or loops.
pub async fn gate_chat(
    client: &HttpDaemonClient,
    model: &str,
    mode: ResponseMode,
    panel: &PromptPanel,
) -> GateResult {
    gate_result(
        async {
            let spec = panel.prompt_by_id("en_chat")?;
            let req = chat_req(
                messages_to_json(&spec.messages),
                spec.max_tokens.unwrap_or(512),
                spec.temperature.unwrap_or(0.0),
                None,
                None,
            );
            let resp = client.chat_completion(model, mode, &req).await?;
            let (fffd, looping) = text_quality(&resp.content);
            let trimmed = resp.content.trim();
            // Short runs of bare reasoning delimiters evade the n-gram loop detector.
            let has_answer = trimmed.rsplit("</think>").next().is_some_and(|tail| {
                !tail.trim().is_empty() && !tail.trim_start().starts_with("<think>")
            });
            let passed = resp.finish_reason.as_deref() == Some("stop")
                && has_answer
                && fffd == 0
                && !looping;
            Ok(GateResult::with_details(
                passed,
                [
                    ("has_answer", json!(has_answer)),
                    ("finish_reason", json!(resp.finish_reason)),
                    ("fffd_count", json!(fffd)),
                    ("looping", json!(looping)),
                    ("completion_tokens", json!(resp.completion_tokens)),
                    ("wall_s", json!(round_3(resp.wall_s))),
                    ("preview", json!(truncate_chars(trimmed, 160))),
                ],
            ))
        }
        .await,
    )
}

/// Runs Gate 3 (`reasoning`): `<think>...</think>` separation (`enable_thinking=true`) + exact answer.
pub async fn gate_reasoning(
    client: &HttpDaemonClient,
    model: &str,
    mode: ResponseMode,
    panel: &PromptPanel,
) -> GateResult {
    let spec = match panel.prompt_by_id("reasoning_math") {
        Ok(s) => s,
        Err(err) => return GateResult::err(format!("{err:#}"), Map::new()),
    };
    let Some(expected) = spec.expected_answer.as_deref().map(|s| s.trim().to_owned()) else {
        return GateResult::err(
            "prompt 'reasoning_math' is missing expected_answer",
            Map::new(),
        );
    };
    let req = chat_req(
        messages_to_json(&spec.messages),
        spec.max_tokens.unwrap_or(1024),
        spec.temperature.unwrap_or(0.0),
        None,
        Some(Map::from_iter([(
            "chat_template_kwargs".to_owned(),
            json!({ "enable_thinking": true }),
        )])),
    );
    match client.chat_completion(model, mode, &req).await {
        Ok(resp) => {
            let parsed = parse_reasoning_output(&resp.content, &resp.reasoning_content);
            let combined = format!("{}\n{}", parsed.think_text, parsed.answer_text);
            let (fffd, looping) = text_quality(&combined);
            let exact = contains_isolated_answer(&parsed.answer_text, &expected);
            GateResult::with_details(
                parsed.has_separation && exact && fffd == 0 && !looping,
                [
                    ("finish_reason", json!(resp.finish_reason)),
                    ("completion_tokens", json!(resp.completion_tokens)),
                    ("wall_s", json!(round_3(resp.wall_s))),
                    (
                        "decode_tok_s",
                        json!(resp.timings.as_ref().and_then(|t| t.get("decode_tok_s"))),
                    ),
                    ("has_think_separation", json!(parsed.has_separation)),
                    ("expected_answer", json!(expected)),
                    ("exact_match", json!(exact)),
                    ("fffd_count", json!(fffd)),
                    ("looping", json!(looping)),
                    (
                        "answer_preview",
                        json!(truncate_chars(&parsed.answer_text, 120)),
                    ),
                ],
            )
        }
        Err(err) => GateResult::err(
            format!("{err:#}"),
            Map::from_iter([("expected_answer".into(), json!(expected))]),
        ),
    }
}

/// Runs Gate 4 (`tools`): two-turn tool-calling round-trip with verbatim secret code verification.
pub async fn gate_tools(
    client: &HttpDaemonClient,
    model: &str,
    mode: ResponseMode,
    panel: &PromptPanel,
) -> GateResult {
    gate_result(async {
        let spec = panel.prompt_by_id("tool_roundtrip")?;
        let (Some(tool_name), Some(arg_key), Some(arg_value), Some(secret_code), Some(tools)) = (
            spec.tool_name.as_deref(),
            spec.tool_arg_key.as_deref(),
            spec.tool_arg_value.as_deref(),
            spec.tool_secret_code.as_deref(),
            spec.tools.as_ref(),
        ) else {
            anyhow::bail!("prompt 'tool_roundtrip' is missing required tool fields");
        };

        let (base_messages, max_tokens, temperature) = (
            messages_to_json(&spec.messages),
            spec.max_tokens.unwrap_or(256),
            spec.temperature.unwrap_or(0.0),
        );
        let mk = |msgs| chat_req(msgs, max_tokens, temperature, Some(tools.clone()), None);
        let turn1 = client
            .chat_completion(model, mode, &mk(base_messages.clone()))
            .await?;
        let Some(extracted) = extract_tool_call(&turn1, tool_name) else {
            return Ok(GateResult::with_details(
                false,
                [
                    ("tool_invoked", json!(false)),
                    ("expected_tool", json!(tool_name)),
                    ("turn1_preview", json!(truncate_chars(&turn1.content, 160))),
                ],
            ));
        };

        let mut assistant_msg = Map::from_iter([
            ("role".into(), json!("assistant")),
            ("content".into(), json!(turn1.content)),
        ]);
        if !turn1.tool_calls.is_empty() {
            assistant_msg.insert("tool_calls".into(), Value::Array(turn1.tool_calls));
        }
        let arg_val = extracted
            .arguments
            .get(arg_key)
            .cloned()
            .unwrap_or_else(|| json!(arg_value));
        let tool_payload = Map::from_iter([
            (arg_key.to_owned(), arg_val),
            ("passcode".into(), json!(secret_code)),
        ]);
        let mut turn2_messages = base_messages;
        turn2_messages.push(Value::Object(assistant_msg));
        turn2_messages.push(json!({
            "role": "tool",
            "tool_call_id": extracted.call_id,
            "name": tool_name,
            "content": Value::Object(tool_payload).to_string(),
        }));

        let turn2 = client
            .chat_completion(model, mode, &mk(turn2_messages))
            .await?;
        let (fffd, looping) = text_quality(&turn2.content);
        let found = turn2.content.contains(secret_code);
        Ok(GateResult::with_details(
            found && fffd == 0 && !looping,
            [
                ("tool_invoked", json!(true)),
                ("call_id", json!(extracted.call_id)),
                ("expected_secret", json!(secret_code)),
                ("secret_found", json!(found)),
                ("fffd_count", json!(fffd)),
                ("looping", json!(looping)),
                (
                    "turn2_preview",
                    json!(truncate_chars(turn2.content.trim(), 160)),
                ),
            ],
        ))
    }
    .await)
}

/// Runs Gate 5 (`needle`): long-context needle retrieval (~85% depth) + Turn-2 warm prefix cache hit.
pub async fn gate_needle(
    client: &HttpDaemonClient,
    model: &str,
    mode: ResponseMode,
    panel: &PromptPanel,
    needle_ctx: usize,
) -> GateResult {
    let ctx_err = |msg: String| {
        GateResult::err(
            msg,
            Map::from_iter([("target_ctx".into(), json!(needle_ctx))]),
        )
    };
    let run_tag = panel.needle_run_tag();
    let (doc, needles) = match panel.build_needle_haystack(needle_ctx, &run_tag) {
        Ok(res) => res,
        Err(err) => return ctx_err(format!("{err:#}")),
    };
    let (Some(target), Some(shallow)) = (
        needles.iter().max_by(|a, b| a.depth.total_cmp(&b.depth)),
        needles.iter().min_by(|a, b| a.depth.total_cmp(&b.depth)),
    ) else {
        return ctx_err("needle haystack produced no target needles".to_owned());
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
            target.index
        )
    });
    let mk = |messages| ChatCompletionRequest {
        messages,
        max_tokens: 512,
        temperature: 0.0,
        tools: None,
        extra_body: None,
    };

    let turn1 = match client
        .chat_completion(model, mode, &mk(vec![sys_msg.clone(), turn1_user.clone()]))
        .await
    {
        Ok(r) => r,
        Err(err) => return ctx_err(format!("{err:#}")),
    };
    let turn2 = match client
        .chat_completion(
            model,
            mode,
            &mk(vec![
                sys_msg,
                turn1_user,
                json!({ "role": "assistant", "content": turn1.content }),
                json!({
                    "role": "user",
                    "content": format!(
                        "Question: What is the exact passkey code for AUDIT RECORD #{}? Reply with ONLY the passkey code.",
                        shallow.index
                    )
                }),
            ]),
        )
        .await
    {
        Ok(r) => r,
        Err(err) => return ctx_err(format!("{err:#}")),
    };

    let (t1_hit, t2_hit) = (
        turn1.content.contains(&target.passkey),
        turn2.content.contains(&shallow.passkey),
    );
    let passed = t1_hit
        && t2_hit
        && turn2.cached_tokens > 0
        && count_replacement_chars(&turn1.content) == 0
        && count_replacement_chars(&turn2.content) == 0;
    GateResult::with_details(
        passed,
        [
            ("target_ctx", json!(needle_ctx)),
            ("run_id", json!(run_tag)),
            ("turn2_passkey", json!(shallow.passkey)),
            ("turn1_completion_tokens", json!(turn1.completion_tokens)),
            ("turn2_completion_tokens", json!(turn2.completion_tokens)),
            ("prompt_tokens_turn1", json!(turn1.prompt_tokens)),
            ("prompt_tokens_turn2", json!(turn2.prompt_tokens)),
            ("target_depth", json!(target.depth)),
            ("target_passkey", json!(target.passkey)),
            ("turn1_passkey_found", json!(t1_hit)),
            ("turn2_passkey_found", json!(t2_hit)),
            ("turn1_cached_tokens", json!(turn1.cached_tokens)),
            ("turn2_cached_tokens", json!(turn2.cached_tokens)),
            ("turn1_wall_s", json!(round_3(turn1.wall_s))),
            ("turn2_wall_s", json!(round_3(turn2.wall_s))),
        ],
    )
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
        assert_eq!(ext.arguments["vault_id"], "ARC-770-VAULT");

        let inline = ChatCompletionResponse {
            content: "Sure:\n<tool_call>\n{\"name\":\"get_vault_passcode\",\"arguments\":{\"vault_id\":\"ARC-770-VAULT\"}}\n</tool_call>".to_owned(),
            ..ChatCompletionResponse::default()
        };
        let ext_inline = extract_tool_call(&inline, "get_vault_passcode").expect("inline call");
        assert_eq!(ext_inline.call_id, "call_qualify_inline_1");
        assert_eq!(ext_inline.arguments["vault_id"], "ARC-770-VAULT");
        assert!(extract_tool_call(&inline, "wrong_tool").is_none());
    }
}
