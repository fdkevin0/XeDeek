use super::{
    token_text, BpeTokenizer, ChatEncoder, ChatProtocol, GenerationPolicy, IncrementalDetokenizer,
    TokenizerError,
};
use serde_json::Value;
use std::path::Path;

/// Assets resolved once when the model is loaded.
#[derive(Clone, Debug)]
pub struct ModelTokenizer {
    /// Immutable checkpoint vocabulary and tokenizer pipeline.
    tokenizer: BpeTokenizer,
    /// Generation defaults, independent of any chat request.
    generation: GenerationPolicy,
    /// Missing for completion-only models.
    chat: Option<ChatEncoder>,
    hidden: Vec<i32>,
}

fn read(path: &Path) -> Result<Option<String>, TokenizerError> {
    match std::fs::read_to_string(path) {
        Ok(s) => Ok(Some(s)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(TokenizerError::Io {
            path: path.display().to_string(),
            source,
        }),
    }
}

fn template_emits_think_in_generation_prompt(template: &str) -> bool {
    match template.rfind("add_generation_prompt") {
        Some(pos) => template[pos..].contains("<think>"),
        None => template.contains("<think>"),
    }
}

fn should_strip_unused_think(tekken: bool, cfg: &Value) -> bool {
    if tekken || cfg["tokenizer_class"] == "Qwen4Tokenizer" {
        return false;
    }
    let Some(template) = cfg["chat_template"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
    else {
        return false;
    };
    template.contains("add_generation_prompt")
        && !template.contains("enable_thinking")
        && !template_emits_think_in_generation_prompt(template)
}

impl ModelTokenizer {
    /// The checkpoint's vocabulary and tokenizer pipeline.
    #[must_use]
    pub fn bpe(&self) -> &BpeTokenizer {
        &self.tokenizer
    }
    /// Generation defaults shared by text and chat requests.
    #[must_use]
    pub fn generation(&self) -> &GenerationPolicy {
        &self.generation
    }
    /// The validated encoder, absent for completion-only checkpoints.
    #[must_use]
    pub fn chat(&self) -> Option<&ChatEncoder> {
        self.chat.as_ref()
    }

    /// Load a checkpoint using metadata adjacent to the tokenizer.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let p = path.as_ref();
        Self::from_checkpoint(p, p.parent().unwrap_or(p), None)
    }

    /// Resolve generation and chat metadata relative to the model, including tokenizer overrides.
    pub fn from_checkpoint(
        path: &Path,
        dir: &Path,
        protocol: Option<ChatProtocol>,
    ) -> Result<Self, TokenizerError> {
        let bytes = std::fs::read(path).map_err(|source| TokenizerError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let spec = serde_json::from_slice(&bytes)?;
        drop(bytes);
        let metadata = |file: &str| -> Result<Value, TokenizerError> {
            Ok(read(&dir.join(file))?
                .map(|s| serde_json::from_str(&s))
                .transpose()?
                .unwrap_or(Value::Null))
        };
        let mut cfg = metadata("tokenizer_config.json")?;
        if !cfg.is_null() && !cfg.is_object() {
            return Err(TokenizerError::Chat(
                "expected tokenizer_config.json object".into(),
            ));
        }
        if let Some(src) = read(&dir.join("chat_template.jinja"))? {
            cfg["chat_template"] = Value::String(src);
        } else if cfg["chat_template"].is_null() {
            if let Some(src) = read(&dir.join("tokenizer-compat/chat_template.jinja"))? {
                cfg["chat_template"] = Value::String(src);
            }
        }
        Self::load(
            spec,
            &cfg,
            &metadata("generation_config.json")?,
            &metadata("config.json")?,
            protocol,
        )
    }

    /// Load an in-memory tokenizer without assuming a chat protocol.
    pub fn from_json_value(spec: Value) -> Result<Self, TokenizerError> {
        Self::with_metadata(spec, &Value::Null, None)
    }

    /// Load an in-memory tokenizer with explicit tokenizer metadata.
    pub fn with_metadata(
        spec: Value,
        cfg: &Value,
        protocol: Option<ChatProtocol>,
    ) -> Result<Self, TokenizerError> {
        Self::load(spec, cfg, &Value::Null, &Value::Null, protocol)
    }

    /// Builds a [`ModelTokenizer`] directly from embedded GGUF `tokenizer.ggml.*` and
    /// `tokenizer.chat_template` KV metadata (zero JSON files on disk).
    pub fn from_gguf(
        gguf: &xedeek_model_io::gguf::GgufLoader,
        protocol_override: Option<ChatProtocol>,
    ) -> Result<Self, TokenizerError> {
        let (spec, cfg, generation, protocol) =
            super::gguf::build_gguf_tokenizer_parts(gguf, protocol_override)?;
        Self::load(spec, &cfg, &generation, &Value::Null, protocol)
    }

    fn load(
        spec: Value,
        cfg: &Value,
        generation: &Value,
        config: &Value,
        protocol: Option<ChatProtocol>,
    ) -> Result<Self, TokenizerError> {
        let tekken = super::tekken::is_tekken_json(&spec) && spec["config"]["version"] == "v15";
        let tokenizer = BpeTokenizer::from_json_value_with_policy(
            spec,
            should_strip_unused_think(tekken, cfg),
        )?;
        let eos = token_text(&cfg["eos_token"]);
        let generation = GenerationPolicy::load(
            &tokenizer,
            generation,
            config,
            if tekken { Some("</s>") } else { eos },
        )?;
        let declared = protocol.or_else(|| {
            if tekken {
                Some(ChatProtocol::Mistral5)
            } else if cfg["tokenizer_class"] == "Qwen4Tokenizer" {
                Some(ChatProtocol::Qwen4)
            } else {
                match eos {
                    Some("<|return|>") => Some(ChatProtocol::Harmony),
                    Some("<|content_model_end_sampling|>") => Some(ChatProtocol::Inkling),
                    _ => cfg["chat_template"].as_str().map(|_| {
                        if cfg["processor_class"] == "Qwen3VLProcessor" {
                            ChatProtocol::JinjaParts
                        } else {
                            ChatProtocol::Jinja
                        }
                    }),
                }
            }
        });
        let chat = declared
            .map(|kind| ChatEncoder::load(kind, &tokenizer, cfg))
            .transpose()?;
        let hidden = chat
            .as_ref()
            .map_or_else(Vec::new, |enc| tokenizer.special_ids(enc.preserved()));
        Ok(Self {
            tokenizer,
            generation,
            chat,
            hidden,
        })
    }

    /// Encode a completion prompt or a control marker as written.
    pub fn encode_text(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        self.tokenizer.encode(text)
    }

    /// Encode text applying the checkpoint's configured post-processor special tokens
    /// (e.g. trailing `<|endoftext|>` for `Qwen3-Embedding` Safetensors and GGUF checkpoints).
    pub fn encode_with_special_tokens(&self, text: &str) -> Result<Vec<i32>, TokenizerError> {
        self.tokenizer.encode_with_special_tokens(text)
    }

    /// Look up the exact token ID for a single vocabulary entry or special token.
    #[must_use]
    pub fn token_to_id(&self, token: &str) -> Option<i32> {
        self.tokenizer.token_to_id(token)
    }

    /// Returns the effective vocabulary size (`max_id + 1`).
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    /// Extracts per-token raw byte pieces (`vocab_pieces[token_id]`) for grammar-constrained sampling.
    #[must_use]
    pub fn vocab_pieces(&self) -> Vec<Vec<u8>> {
        self.tokenizer.vocab_pieces()
    }

    /// Preserve control markers when presenting individual token log probabilities.
    #[must_use]
    pub fn token_label(&self, id: u32) -> Option<String> {
        self.tokenizer
            .decode(&[i32::try_from(id).ok()?], false)
            .ok()
    }

    /// Resolve chat admission before spending resources on images.
    #[must_use]
    pub fn chat_protocol(&self) -> Option<ChatProtocol> {
        self.chat.as_ref().map(ChatEncoder::protocol)
    }

    /// Sort tool results before extracting images and attach the checkpoint's default stops.
    pub fn prepare_chat(
        &self,
        body: &mut Value,
        stops: &mut Vec<String>,
        ignore_eos: bool,
    ) -> Result<super::ChatRequest, TokenizerError> {
        let chat = self.require_chat()?;
        if !ignore_eos {
            for &stop in chat.stop_sequences() {
                if !stops.iter().any(|s| s == stop) {
                    stops.push(stop.to_owned());
                }
            }
        }
        chat.parse_messages(body)
    }

    fn require_chat(&self) -> Result<&ChatEncoder, TokenizerError> {
        self.chat
            .as_ref()
            .ok_or_else(|| TokenizerError::Chat("missing chat protocol".into()))
    }

    /// Encode normalized messages with the vocabulary bound to this checkpoint.
    pub fn encode_chat(
        &self,
        request: &super::ChatRequest,
        thinking: bool,
        lookup: Option<super::AssistantTokenLookup<'_>>,
    ) -> Result<super::EncodedPrompt, TokenizerError> {
        self.require_chat()?
            .encode(&self.tokenizer, request, thinking, lookup)
    }

    /// Resolve model defaults together with protocol-specific generation stops.
    #[must_use]
    pub fn stops(&self, configured: i32, ignore: bool, chat: bool) -> (i32, Vec<i32>) {
        let ids = self
            .chat
            .as_ref()
            .filter(|_| chat)
            .map_or(&[][..], ChatEncoder::stop_ids);
        self.generation.resolve(configured, ignore, ids)
    }

    /// Reuse only canonical spans for protocols with ordinary-text boundaries.
    #[must_use]
    pub fn assistant_segment(
        &self,
        text: &str,
        generated: &[i32],
    ) -> Option<super::AssistantTokenEntry> {
        self.chat.as_ref().filter(|c| c.can_splice())?;
        super::AssistantTokenEntry::from_generated(&self.tokenizer, text, generated)
    }

    /// Decode model output without changing the tokenizer's special token flags.
    pub fn decode_output(&self, ids: &[i32], chat: bool) -> Result<String, TokenizerError> {
        if !chat || self.chat.is_none() {
            return self.tokenizer.decode(ids, true);
        }
        let filtered: Vec<_> = ids
            .iter()
            .copied()
            .filter(|id| !self.hidden.contains(id))
            .collect();
        self.tokenizer.decode(&filtered, false)
    }

    /// Construct the streaming counterpart of `decode_output`.
    #[must_use]
    pub fn detokenizer(&self, chat: bool) -> IncrementalDetokenizer<'_> {
        if chat && self.chat.is_some() {
            IncrementalDetokenizer::for_chat(&self.tokenizer, &self.hidden)
        } else {
            IncrementalDetokenizer::new(&self.tokenizer)
        }
    }
}
