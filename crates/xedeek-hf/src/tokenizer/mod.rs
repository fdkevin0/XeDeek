//! Safe Rust BPE tokenizer, Qwen3/Qwen3.8/Inkling chat templates,
//! and streaming `<think>` / `<tool_call>` parsers for XeDeek.
//!
//! Wraps HuggingFace [`tokenizers`] (pure-Rust `fancy-regex`, zero C/C++
//! dependencies) while preserving exact parity with chat formatting,
//! assistant-turn token splicing, and SSE stream parsers.
//!
//! # Example
//!
//! ```
//! use xedeek_hf::tokenizer::{ChatMessage, ChatStreamParser, ChatTemplateStyle, apply_chat_template};
//!
//! let msgs = vec![
//!     ChatMessage::new("system", "Be concise."),
//!     ChatMessage::new("user", "Hi"),
//! ];
//! let prompt = apply_chat_template(&msgs, ChatTemplateStyle::Qwen3, false);
//! assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
//!
//! let mut parser = ChatStreamParser::new(ChatTemplateStyle::Qwen3, false, false);
//! let out = parser.push("<think>\nplan\n</think>\n\nHello");
//! assert_eq!(out.reasoning, "plan\n");
//! assert_eq!(out.content, "Hello");
//! ```

pub mod bpe;
mod bpe_json;
pub mod chat_stream_parser;
pub mod chat_template;
pub mod openai_messages;
mod stream_parsers;
mod tekken;
mod tool_call_parser;

pub use bpe::{
    BpeTokenizer, ChatTemplateSpec, ChatTemplateStyle, IncrementalDetokenizer, TokenizerError,
};
pub use chat_stream_parser::{ChatStreamOutput, ChatStreamParser};
pub use chat_template::{
    apply_chat_template, encode_chat_messages, hash_chat_turn_fnv1a, trim_ws, AssistantTokenEntry,
    AssistantTokenLookup, ChatMessage,
};
pub use openai_messages::parse_chat_messages;
pub use tool_call_parser::ParsedToolCall;
