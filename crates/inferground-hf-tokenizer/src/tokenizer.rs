//! A checkpoint's HF tokenizer: `tokenizer.json` through the `tokenizers`
//! crate, plus the `tokenizer_config.json` fields a server reads.
//!
//! Encoding and decoding match `transformers`' fast tokenizer, which wraps the
//! same Rust library: `encode(text, add_special_tokens)` and
//! `decode(ids, skip_special_tokens)` with `clean_up_tokenization_spaces`.

use std::path::Path;

use serde_json::Value;
use tokenizers::{AddedVocabulary, Tokenizer};

/// A tokenizer or chat template error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfError(pub String);

impl std::fmt::Display for HfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for HfError {}

impl From<String> for HfError {
    fn from(message: String) -> Self {
        Self(message)
    }
}

impl From<&str> for HfError {
    fn from(message: &str) -> Self {
        Self(message.to_owned())
    }
}

pub type HfResult<T> = std::result::Result<T, HfError>;

/// The `tokenizer_config.json` fields the server uses.
#[derive(Debug, Clone, Default)]
pub struct TokenizerConfig {
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub pad_token: Option<String>,
    /// The template string, when the config carries one (a named-template
    /// list keeps its `default` entry).
    pub chat_template: Option<String>,
    pub clean_up_tokenization_spaces: bool,
    /// The whole file, for fields read elsewhere.
    pub raw: Value,
}

impl TokenizerConfig {
    pub fn from_json(text: &str) -> HfResult<Self> {
        let raw: Value = serde_json::from_str(text)
            .map_err(|e| HfError(format!("invalid tokenizer_config.json: {e}")))?;
        let token = |key: &str| match &raw[key] {
            Value::String(s) => Some(s.clone()),
            Value::Object(o) => o.get("content").and_then(Value::as_str).map(str::to_owned),
            _ => None,
        };
        let chat_template = match &raw["chat_template"] {
            Value::String(s) => Some(s.clone()),
            Value::Array(items) => items
                .iter()
                .find(|item| item["name"] == "default")
                .and_then(|item| item["template"].as_str())
                .map(str::to_owned),
            _ => None,
        };
        Ok(Self {
            bos_token: token("bos_token"),
            eos_token: token("eos_token"),
            pad_token: token("pad_token"),
            chat_template,
            clean_up_tokenization_spaces: raw["clean_up_tokenization_spaces"].as_bool().unwrap_or(false),
            raw,
        })
    }
}

/// A checkpoint tokenizer.
#[derive(Clone)]
pub struct HfTokenizer {
    full: Tokenizer,
    /// The same model without the added vocabulary: special-token spellings in
    /// plain text encode as their characters.
    plain: Tokenizer,
    config: TokenizerConfig,
    /// `chat_template.jinja`, which takes precedence over the config's template.
    chat_template_file: Option<String>,
}

impl std::fmt::Debug for HfTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfTokenizer")
            .field("vocab_size", &self.vocab_size())
            .finish()
    }
}

impl HfTokenizer {
    /// From a checkpoint directory: `tokenizer.json`, and if present
    /// `tokenizer_config.json` and `chat_template.jinja`.
    pub fn from_dir(dir: impl AsRef<Path>) -> HfResult<Self> {
        let dir = dir.as_ref();
        let read = |name: &str| std::fs::read_to_string(dir.join(name));
        let tokenizer_json = read("tokenizer.json")
            .map_err(|e| HfError(format!("{}: {e}", dir.join("tokenizer.json").display())))?;
        let config = read("tokenizer_config.json").ok();
        let mut tokenizer = Self::from_json(&tokenizer_json, config.as_deref())?;
        tokenizer.chat_template_file = read("chat_template.jinja").ok();
        Ok(tokenizer)
    }

    /// From the `tokenizer.json` and optional `tokenizer_config.json` texts.
    pub fn from_json(tokenizer_json: &str, tokenizer_config: Option<&str>) -> HfResult<Self> {
        let full = Tokenizer::from_bytes(tokenizer_json.as_bytes())
            .map_err(|e| HfError(format!("invalid tokenizer.json: {e}")))?;
        let mut plain = full.clone();
        plain.with_added_vocabulary(AddedVocabulary::new());
        // A slice of a prompt is never padded or truncated on its own.
        plain.with_padding(None);
        plain.with_truncation(None).map_err(|e| HfError(format!("invalid tokenizer.json: {e}")))?;
        let config = match tokenizer_config {
            Some(text) => TokenizerConfig::from_json(text)?,
            None => TokenizerConfig::default(),
        };
        Ok(Self {
            full,
            plain,
            config,
            chat_template_file: None,
        })
    }

    /// The underlying `tokenizers` tokenizer (with the added vocabulary).
    pub fn inner(&self) -> &Tokenizer {
        &self.full
    }

    pub fn config(&self) -> &TokenizerConfig {
        &self.config
    }

    /// The checkpoint's chat template: `chat_template.jinja` first, then the
    /// `tokenizer_config.json` entry, as `transformers` 5 resolves it.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template_file
            .as_deref()
            .or(self.config.chat_template.as_deref())
    }

    /// Vocabulary size including added tokens.
    pub fn vocab_size(&self) -> usize {
        self.full.get_vocab_size(true)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.full.token_to_id(token)
    }

    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.full.id_to_token(id)
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.token_to_id(self.config.bos_token.as_deref()?)
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.token_to_id(self.config.eos_token.as_deref()?)
    }

    /// Ids of the added tokens marked special (what `skip_special_tokens` drops).
    pub fn special_token_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .full
            .get_added_tokens_decoder()
            .into_iter()
            .filter(|(_, token)| token.special)
            .map(|(id, _)| id)
            .collect();
        ids.sort_unstable();
        ids
    }

    /// `tokenizer.encode(text, add_special_tokens=...)`.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> HfResult<Vec<u32>> {
        self.full
            .encode_fast(text, add_special_tokens)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|e| HfError(format!("encode failed: {e}")))
    }

    /// Encode without the added vocabulary: special-token spellings in `text`
    /// become the ids of their characters.
    pub fn encode_plain(&self, text: &str) -> HfResult<Vec<u32>> {
        self.plain
            .encode_fast(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|e| HfError(format!("encode failed: {e}")))
    }

    /// `tokenizer.decode(ids, skip_special_tokens=...)`.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> HfResult<String> {
        let text = self
            .full
            .decode(ids, skip_special_tokens)
            .map_err(|e| HfError(format!("decode failed: {e}")))?;
        Ok(if self.config.clean_up_tokenization_spaces {
            clean_up_tokenization(&text)
        } else {
            text
        })
    }
}

/// `PreTrainedTokenizerBase.clean_up_tokenization`.
pub fn clean_up_tokenization(text: &str) -> String {
    text.replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" ,", ",")
        .replace(" ' ", "'")
        .replace(" n't", "n't")
        .replace(" 'm", "'m")
        .replace(" 's", "'s")
        .replace(" 've", "'ve")
        .replace(" 're", "'re")
}
