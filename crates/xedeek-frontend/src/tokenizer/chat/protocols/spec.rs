//! Declarative per-protocol specification table for chat encoding and stream parsing.

use xedeek_core::model_registry::ChatProtocol;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TemplateKind {
    Text,
    MultimodalParts,
    DeepseekV3,
    InklingNoThink,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NativeEncoder {
    Qwen4,
    Mistral5,
    Harmony,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EncodingSpec {
    Template(TemplateKind),
    Native(NativeEncoder, &'static str, &'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DelimitedStream {
    pub think: (&'static str, &'static str),
    pub tool: (&'static str, &'static str),
    pub alt_tool: Option<(&'static str, &'static str)>,
    pub trim_newlines_after_think: bool,
    pub tool_reopens_next: bool,
    pub args_sep: Option<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FramedKind {
    Inkling,
    Harmony,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StreamKind {
    Delimited(DelimitedStream),
    TokenAnchoredXml,
    Framed(FramedKind),
}

pub(in crate::tokenizer::chat) struct ChatProtocolSpec {
    pub required_controls: &'static [&'static str],
    pub strict_distinct_controls: bool,
    pub stop_tokens: &'static [&'static str],
    pub stop_sequences: &'static [&'static str],
    pub preserved_tokens: &'static [&'static str],
    pub reorder_tool_results: bool,
    pub accepts_image_parts: bool,
    pub(super) encoding: EncodingSpec,
    pub(super) stream: StreamKind,
}

impl ChatProtocolSpec {
    pub(in crate::tokenizer::chat) const fn uses_template(&self) -> bool {
        matches!(self.encoding, EncodingSpec::Template(_))
    }
}

const CHATML_PRESERVED: &[&str] = &[
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<function",
    "</function>",
    "<param",
    "</param>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁sep｜>",
];

// Single source of truth for framed protocol markers:
// Inkling: [..7] = preserved_tokens, [..8] = stream open tags, [6] = end_message, [7..] = stop.
pub(super) const INKLING_TAGS: &[&str] = &[
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_tool_error|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
];
// Harmony: [..6] = preserved_tokens, [1..] = required_controls, [4..] = stream end tags.
pub(super) const HARMONY_TAGS: &[&str] = &[
    "<|constrain|>",
    "<|start|>",
    "<|channel|>",
    "<|message|>",
    "<|end|>",
    "<|call|>",
    "<|return|>",
];

const HARMONY_STOPS: &[&str] = &["<|return|>", "<|call|>", "<|endoftext|>"];

const JINJA_SPEC: ChatProtocolSpec = ChatProtocolSpec {
    required_controls: &[],
    strict_distinct_controls: false,
    stop_tokens: &[],
    stop_sequences: &[],
    preserved_tokens: CHATML_PRESERVED,
    reorder_tool_results: false,
    accepts_image_parts: false,
    encoding: EncodingSpec::Template(TemplateKind::Text),
    stream: StreamKind::Delimited(DelimitedStream {
        think: ("<think>", "</think>"),
        tool: ("<tool_call>", "</tool_call>"),
        alt_tool: Some(("<function ", "</function>")),
        trim_newlines_after_think: true,
        tool_reopens_next: false,
        args_sep: None,
    }),
};

const JINJA_PARTS_SPEC: ChatProtocolSpec = ChatProtocolSpec {
    accepts_image_parts: true,
    encoding: EncodingSpec::Template(TemplateKind::MultimodalParts),
    ..JINJA_SPEC
};
const DEEPSEEK_V3_SPEC: ChatProtocolSpec = ChatProtocolSpec {
    encoding: EncodingSpec::Template(TemplateKind::DeepseekV3),
    ..JINJA_SPEC
};
const INKLING_SPEC: ChatProtocolSpec = ChatProtocolSpec {
    required_controls: &[INKLING_TAGS[0], INKLING_TAGS[7]],
    stop_tokens: INKLING_TAGS.split_at(7).1,
    preserved_tokens: INKLING_TAGS.split_at(7).0,
    encoding: EncodingSpec::Template(TemplateKind::InklingNoThink),
    stream: StreamKind::Framed(FramedKind::Inkling),
    ..JINJA_SPEC
};
const QWEN4_SPEC: ChatProtocolSpec = ChatProtocolSpec {
    required_controls: &[
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ],
    strict_distinct_controls: true,
    stop_tokens: &["<|im_end|>"],
    reorder_tool_results: true,
    accepts_image_parts: true,
    encoding: EncodingSpec::Native(NativeEncoder::Qwen4, "off", "high"),
    stream: StreamKind::TokenAnchoredXml,
    ..JINJA_SPEC
};
const MISTRAL5_SPEC: ChatProtocolSpec = ChatProtocolSpec {
    required_controls: &[
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
    ],
    stop_tokens: &["</s>"],
    preserved_tokens: &["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"],
    reorder_tool_results: true,
    encoding: EncodingSpec::Native(NativeEncoder::Mistral5, "low", "high"),
    stream: StreamKind::Delimited(DelimitedStream {
        think: ("[THINK]", "[/THINK]"),
        tool: ("[TOOL_CALLS]", "[TOOL_CALLS]"),
        alt_tool: None,
        trim_newlines_after_think: false,
        tool_reopens_next: true,
        args_sep: Some("[ARGS]"),
    }),
    ..JINJA_SPEC
};
const HARMONY_SPEC: ChatProtocolSpec = ChatProtocolSpec {
    required_controls: HARMONY_TAGS.split_at(1).1,
    stop_tokens: HARMONY_STOPS,
    stop_sequences: HARMONY_STOPS.split_at(1).1,
    preserved_tokens: HARMONY_TAGS.split_at(6).0,
    encoding: EncodingSpec::Native(NativeEncoder::Harmony, "low", "medium"),
    stream: StreamKind::Framed(FramedKind::Harmony),
    ..JINJA_SPEC
};

pub(in crate::tokenizer::chat) const fn spec(protocol: ChatProtocol) -> &'static ChatProtocolSpec {
    match protocol {
        ChatProtocol::Jinja => &JINJA_SPEC,
        ChatProtocol::JinjaParts => &JINJA_PARTS_SPEC,
        ChatProtocol::DeepseekV3 => &DEEPSEEK_V3_SPEC,
        ChatProtocol::Inkling => &INKLING_SPEC,
        ChatProtocol::Qwen4 => &QWEN4_SPEC,
        ChatProtocol::Mistral5 => &MISTRAL5_SPEC,
        ChatProtocol::Harmony => &HARMONY_SPEC,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_spec_table_preserves_key_invariants() {
        let qwen4 = spec(ChatProtocol::Qwen4);
        assert!(qwen4.strict_distinct_controls && qwen4.reorder_tool_results);
        assert!(qwen4.accepts_image_parts && !qwen4.uses_template());
        assert_eq!(qwen4.stream, StreamKind::TokenAnchoredXml);

        let harmony = spec(ChatProtocol::Harmony);
        assert!(!harmony.stop_tokens.contains(&"<|end|>"));
        assert!(!harmony.stop_sequences.contains(&"<|end|>"));
        assert_eq!(harmony.stop_sequences, &["<|call|>", "<|endoftext|>"]);

        let mistral5 = spec(ChatProtocol::Mistral5);
        assert!(matches!(
            mistral5.stream,
            StreamKind::Delimited(DelimitedStream {
                tool_reopens_next: true,
                args_sep: Some("[ARGS]"),
                ..
            })
        ));
    }
}
