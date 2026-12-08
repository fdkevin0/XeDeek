//! End-to-end HTTP + SSE verification for OpenAI Harmony (`gpt-oss`) chat protocol
//! (`<|start|>`, `<|channel|>`, `<|message|>`, `<|end|>`, `<|call|>`, `<|return|>`).

mod common;
#[path = "common/loaded.rs"]
mod loaded;

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::json;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_hf::tokenizer::BpeTokenizer;
use xedeek_runtime::telemetry::ModelRuntimeInfo;
use xedeek_server::{
    GenMetrics, GenerateRequest, InferenceEngine, InferenceError, SessionConfig, TokenBatch,
};

use common::{http_tcp, make_test_tokenizer};
use loaded::{LoadedTestServer, ParsedSse};

struct HarmonyMockEngine {
    tok: Arc<BpeTokenizer>,
    reply_text: String,
}

#[async_trait]
impl InferenceEngine for HarmonyMockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "gpt-oss-20b".into(),
            max_ctx: 16_384,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let mut ids = self
            .tok
            .encode(&self.reply_text)
            .map_err(|e| InferenceError::Execution(e.to_string()))?;
        if req.eos_id >= 0 {
            ids.push(req.eos_id);
        }
        for &id in &ids {
            let _ = tx.send(TokenBatch::from_tokens(vec![id])).await;
        }
        Ok(GenMetrics {
            generated: ids,
            prefill_ms: 1.0,
            decode_ms: 5.0,
            ..Default::default()
        })
    }
}

async fn start_harmony_server(reply_text: &str) -> LoadedTestServer {
    let tok = make_test_tokenizer("harmony");
    let engine = Arc::new(HarmonyMockEngine {
        tok: Arc::clone(&tok),
        reply_text: reply_text.to_owned(),
    });
    LoadedTestServer::start(
        "gpt-oss-20b",
        engine,
        tok,
        SessionConfig {
            max_ctx: 16_384,
            ..Default::default()
        },
    )
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn harmony_chat_reasoning_and_tool_calls_http_and_sse() {
    // 1. Reasoning + final answer (non-streaming and SSE).
    let srv1 = start_harmony_server(
        "<|channel|>analysis<|message|>Plan step.<|end|><|start|>assistant<|channel|>final<|message|>Hello!",
    )
    .await;
    let req_body = json!({"model": "gpt-oss-20b", "messages": [{"role": "user", "content": "Say hi"}], "stream": false}).to_string();
    let r = http_tcp(srv1.addr, "POST", "/v1/chat/completions", Some(&req_body)).await;
    assert_eq!(r.status, 200);
    let v = r.json();
    assert_eq!(
        v["choices"][0]["message"]["reasoning_content"],
        "Plan step."
    );
    assert_eq!(v["choices"][0]["message"]["content"], "Hello!");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");

    let sse_req = json!({"model": "gpt-oss-20b", "messages": [{"role": "user", "content": "Say hi"}], "stream": true}).to_string();
    let rs = http_tcp(srv1.addr, "POST", "/v1/chat/completions", Some(&sse_req)).await;
    assert_eq!(rs.status, 200);
    assert!(rs
        .header("content-type")
        .unwrap_or("")
        .contains("text/event-stream"));
    let sse = ParsedSse::parse(&rs.body);
    assert!(sse.saw_done);
    let (sr, sc, stc, sfr) = sse.collect_chat_deltas();
    assert_eq!(
        (sr.as_str(), sc.as_str(), stc.len(), sfr.as_deref()),
        ("Plan step.", "Hello!", 0, Some("stop"))
    );
    srv1.shutdown().await;

    // 2. Reasoning + tool call stopped automatically by `<|call|>` -> finish_reason == "tool_calls".
    let srv2 = start_harmony_server(
        "<|channel|>analysis<|message|>Check weather.<|end|><|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{\"city\":\"Tokyo\"}<|call|>TRAILING",
    )
    .await;
    let tools = json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }
    }]);
    let tool_req = json!({"model": "gpt-oss-20b", "messages": [{"role": "user", "content": "Weather in Tokyo?"}], "tools": tools, "stream": false}).to_string();
    let rt = http_tcp(srv2.addr, "POST", "/v1/chat/completions", Some(&tool_req)).await;
    assert_eq!(rt.status, 200);
    let tv = rt.json();
    assert_eq!(tv["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        tv["choices"][0]["message"]["reasoning_content"],
        "Check weather."
    );
    assert_eq!(
        tv["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(
        tv["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"city\":\"Tokyo\"}"
    );

    let tool_sse_req = json!({"model": "gpt-oss-20b", "messages": [{"role": "user", "content": "Weather in Tokyo?"}], "tools": tools, "stream": true}).to_string();
    let rts = http_tcp(
        srv2.addr,
        "POST",
        "/v1/chat/completions",
        Some(&tool_sse_req),
    )
    .await;
    assert_eq!(rts.status, 200);
    let (tsr, _, tstc, tsfr) = ParsedSse::parse(&rts.body).collect_chat_deltas();
    assert_eq!(tsr, "Check weather.");
    assert_eq!(tsfr.as_deref(), Some("tool_calls"));
    assert_eq!(tstc.len(), 1);
    assert_eq!(tstc[0]["function"]["name"], "get_weather");
    assert_eq!(tstc[0]["function"]["arguments"], "{\"city\":\"Tokyo\"}");
    srv2.shutdown().await;
}
