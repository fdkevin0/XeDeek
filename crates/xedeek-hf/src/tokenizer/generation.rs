use super::{BpeTokenizer, TokenizerError};
use serde_json::Value;

/// Checkpoint EOS defaults. Protocol-specific stops apply only to chat requests.
#[derive(Clone, Debug)]
pub struct GenerationPolicy {
    /// Primary EOS first, then additional generation stops.
    pub eos_token_ids: Vec<i32>,
}

impl GenerationPolicy {
    pub(super) fn load(
        tok: &BpeTokenizer,
        generation: &Value,
        config: &Value,
        eos: Option<&str>,
    ) -> Result<Self, TokenizerError> {
        let mut ids = Vec::new();
        let mut add = |id| {
            if !ids.contains(&id) {
                ids.push(id);
            }
        };
        for value in [
            &generation["eos_token_id"],
            &generation["text_config"]["eos_token_id"],
            &config["eos_token_id"],
            &config["text_config"]["eos_token_id"],
        ] {
            if value.is_null() {
                continue;
            }
            for id in value
                .as_array()
                .map_or(std::slice::from_ref(value), Vec::as_slice)
            {
                add(serde_json::from_value::<i32>(id.clone())?);
            }
        }
        if let Some(id) = eos.and_then(|s| tok.token_to_id(s)) {
            add(id);
        }
        if let Some(id) = tok.role_eos() {
            add(id);
        }
        Ok(Self { eos_token_ids: ids })
    }

    /// Primary EOS or the engine's disabled sentinel.
    #[must_use]
    pub fn primary(&self) -> i32 {
        self.eos_token_ids.first().copied().unwrap_or(-1)
    }

    /// Resolve the engine's primary EOS and additional stop IDs once per request.
    #[must_use]
    pub fn resolve(&self, configured: i32, ignore: bool, chat_stops: &[i32]) -> (i32, Vec<i32>) {
        if ignore {
            return (-1, Vec::new());
        }
        let primary = if configured >= 0 {
            configured
        } else {
            self.primary()
        };
        let mut extra = Vec::new();
        for &id in self.eos_token_ids.iter().chain(chat_stops) {
            if id >= 0 && id != primary && !extra.contains(&id) {
                extra.push(id);
            }
        }
        (primary, extra)
    }
}
