//! Token-for-token comparisons against reference encoders. See docs/WORKFLOWS.md.
#![cfg(feature = "tokenizer")]
mod common;
use common::{encode_chat, render};
use serde_json::{json, Value};
use std::path::PathBuf;
use xedeek_frontend::tokenizer::ModelTokenizer;

fn model_root() -> PathBuf {
    PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("set XEDEEK_TEST_MODEL_DIR"))
}

fn cases() -> [Value; 4] {
    serde_json::from_str(include_str!("fixtures/chat/cases.json")).unwrap()
}

fn check(model: &ModelTokenizer, expected: &str) {
    let [user, history, tools, _] = cases();
    let [off, on, multi, tool_ids]: [Vec<i32>; 4] = serde_json::from_str(expected).unwrap();
    assert_eq!(encode_chat(model, user.clone(), false).token_ids, off);
    assert_eq!(encode_chat(model, user, true).token_ids, on);
    assert_eq!(encode_chat(model, history, false).token_ids, multi);
    assert_eq!(encode_chat(model, tools, true).token_ids, tool_ids);
}

fn check_result(model: &ModelTokenizer, expected: &str) {
    let [_, _, _, result] = cases();
    let ids: Vec<i32> = serde_json::from_str(expected).unwrap();
    assert_eq!(encode_chat(model, result, false).token_ids, ids);
}

macro_rules! reference_tests {
    ($file:literal; $($name:ident => $key:literal $(, $extra:ident)? $(, $result:literal)?;)+) => {
        $(
            #[test]
            #[ignore = "requires local tokenizer files"]
            fn $name() {
                let model = ModelTokenizer::from_file(model_root().join($key).join($file)).unwrap();
                check(&model, include_str!(concat!("fixtures/chat/", $key, ".json")));
                $($extra(&model);)?
                $(check_result(&model, include_str!(concat!("fixtures/chat/", $key, $result)));)?
            }
        )+
    };
}

reference_tests! {
    "tokenizer.json";
    qwen4_35b_a3b => "qwen4-35b-a3b", check_split, "-result.json";
    qwen3_8_flash_next => "qwen3.8-flash-next", check_reasoning;
    qwen3_8_flash_next_w3guw4dn => "qwen3.8-flash-next-w3guw4dn";
    qwen3_5_35b_a3b => "qwen3.5-35b-a3b";
    qwen3_coder_30b_a3b => "qwen3-coder-30b-a3b";
    meta_llama_3_1_8b => "meta-llama-3.1-8b";
    qwen3_30b_a3b => "qwen3-30b-a3b";
    qwen3_5_27b => "qwen3.5-27b";
    qwen3_8b => "qwen3-8b";
    inkling_2_mini => "inkling-2-mini", check_effort;
    gpt_oss_20b => "gpt-oss-20b", "-result.json";
    glm_4_7_flash => "glm-4.7-flash";
}

reference_tests! {
    "tekken.json";
    nemochonk_nano => "nemochonk-nano", "-result.json";
}

fn check_split(model: &ModelTokenizer) {
    let body = json!({"messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":[{"type":"text","text":"he"},{"type":"text","text":"llo"}]},
        {"role":"user","content":"next"}
    ]});
    let split = encode_chat(model, body, false);
    assert!(split
        .token_ids
        .windows(5)
        .any(|w| w == [248069, 377, 75, 379, 248046]));
}

fn check_reasoning(model: &ModelTokenizer) {
    let body = json!({"messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":"ok","reasoning":"REASON_SENTINEL"},
        {"role":"user","content":"again"}
    ]});
    assert!(render(model, body, false).contains("REASON_SENTINEL"));
}

fn check_effort(model: &ModelTokenizer) {
    let body = json!({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"medium"});
    assert!(render(model, body, false).contains("Thinking effort level: 0.7"));
}

#[test]
#[ignore = "requires DeepSeek-V3 tokenizer files under deepseek/"]
fn deepseek_v3_tool_history_preserves_argument_json() {
    let root = model_root().join("deepseek");
    let model = ModelTokenizer::from_checkpoint(
        &root.join("tokenizer.json"),
        &root,
        Some(xedeek_frontend::tokenizer::ChatProtocol::DeepseekV3),
    )
    .unwrap();
    let args = r#"{"city": "London"}"#;
    let mut body = json!({"messages":[
        {"role":"user","content":"time?"},
        {"role":"assistant","content":null,"tool_calls":[{
            "id":"abc123456","type":"function","function":{"name":"time","arguments":args}
        }]},
        {"role":"tool","tool_call_id":"abc123456","content":"noon"}
    ]});
    let text = render(&model, body.clone(), false);
    body["messages"][1]["content"] = json!("");
    assert_eq!(render(&model, body, false), text);
    assert!(text.contains("<｜tool▁call▁begin｜>function<｜tool▁sep｜>time"));
    assert!(text.contains(args));
    assert!(text.contains("noon"));
}

#[test]
#[ignore = "requires local tokenizer files"]
fn qwen4_rejects_qwen38_override() {
    let root = model_root();
    let err = ModelTokenizer::from_checkpoint(
        &root.join("qwen3.8-flash-next/tokenizer.json"),
        &root.join("qwen4-35b-a3b"),
        None,
    )
    .unwrap_err();
    assert!(err.to_string().contains("distinct control token"));
}
