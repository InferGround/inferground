//! Chat requests to prompt token ids, as SGLang's `serving_chat.py` renders
//! them: the checkpoint's Jinja template, or DeepSeek's own encoders for the
//! checkpoints that ship none.
//!
//! The request is the OpenAI Chat Completions body as JSON (`messages`, `tools`,
//! `tool_choice`, `chat_template_kwargs`, `reasoning_effort`,
//! `continue_final_message`, `response_format`, ...), so this layer stays free
//! of the HTTP layer's types.

mod deepseek;
mod jinja_request;
mod pydantic;
mod request_reasoning;
mod schema_normalize;

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;

use crate::jinja::JinjaTemplate;
use crate::parse::reasoning::{self, ReasoningDefault, TagConfig};
use crate::tokenizer::{HfError, HfResult, HfTokenizer};

pub use deepseek::EffortProfile;
pub use request_reasoning::{requested_effort, requested_thinking};

/// The prompt-rendering family of a checkpoint (SGLang's chat encoding spec).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    /// The checkpoint's HF Jinja chat template.
    Jinja,
    /// Hy4's Jinja chat template with SGLang 74c6c8e's request handling
    /// (`jinja_request::Flavor::Hy4`) and its `hunyuan` reasoning effort.
    Hy4,
    /// DeepSeek-V4's encoder (SGLang spec `dsv4`, tool parser `deepseekv4`).
    DeepSeekV4,
    /// DeepSeek-V4.1's encoder (SGLang spec `dsv41`, tool parser `deepseekv41`).
    DeepSeekV41,
}

impl ChatFormat {
    /// SGLang's `resolve_chat_encoding_spec` from `config.json`.
    pub fn from_model_config(config: &Value) -> Self {
        let arch = config["architectures"][0].as_str().unwrap_or_default();
        let model_type = config["model_type"].as_str().unwrap_or_default();
        if arch.starts_with("HYV4") {
            ChatFormat::Hy4
        } else if model_type == "deepseek_v41" || arch.contains("DeepseekV41") {
            ChatFormat::DeepSeekV41
        } else if arch.contains("DeepseekV4") {
            ChatFormat::DeepSeekV4
        } else {
            ChatFormat::Jinja
        }
    }
}

/// A rendered chat prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPrompt {
    /// The prompt text (special tokens spelled out), including the
    /// continuation prefix.
    pub text: String,
    /// The prompt token ids.
    pub token_ids: Vec<u32>,
    /// Whether the model starts its answer inside a reasoning block, which the
    /// reasoning parser takes as `force_reasoning`.
    pub force_reasoning: bool,
    /// Image URLs in the order their image tokens appear (V4.1 and Hy4).
    pub images: Vec<String>,
}

/// The V4.1-Flash-1214 encoder's `tokenize_prompt` (and deepseek-recipe's
/// token-first encode, for V4): the template's control tokens by id, the text
/// between them without the added vocabulary, so a special-token spelling in
/// that text encodes as ordinary text.
fn tokenize_controlled(tokenizer: &HfTokenizer, prompt: &deepseek::Prompt) -> HfResult<Vec<u32>> {
    let mut ids = Vec::new();
    for (piece, control) in prompt.pieces() {
        if control {
            let id = tokenizer
                .token_to_id(piece)
                .ok_or_else(|| HfError(format!("the tokenizer does not define the control token {piece:?}")))?;
            ids.push(id);
        } else {
            ids.extend(tokenizer.encode_plain(piece)?);
        }
    }
    Ok(ids)
}

/// Tokenizes rendered prompts in place of the tokenizer, for example from a
/// cache. Every method must return exactly the ids the uncached computation
/// returns.
pub trait PromptEncoder: Send + Sync {
    /// The same ids as `tokenizer.encode(text, false)`.
    fn encode_text(&self, tokenizer: &HfTokenizer, text: &str) -> HfResult<Vec<u32>>;
    /// The same ids as tokenizing `pieces` in order: a control piece as its
    /// token's id, a text piece with `encode_plain`. `pieces` are a rendered
    /// prompt's pieces as the encoder produced them: text pieces are never
    /// empty, and the order is the prompt's.
    fn encode_pieces(&self, tokenizer: &HfTokenizer, pieces: &[(&str, bool)]) -> HfResult<Vec<u32>>;
}

/// Renders chat requests for one checkpoint.
pub struct ChatFormatter {
    format: ChatFormat,
    template: Option<JinjaTemplate>,
    always_reasons: bool,
    reasoning: Option<TagConfig>,
    effort_profile: EffortProfile,
    image_token: Option<String>,
    /// The `mimo` reasoning parser's reference is SGLang 0.5.23
    /// (`jinja_request::Flavor::Sglang523`).
    sglang523: bool,
    /// Tokenizes the rendered prompt instead of the tokenizer, when set.
    encoder: Option<Arc<dyn PromptEncoder>>,
}

impl std::fmt::Debug for ChatFormatter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatFormatter").field("format", &self.format).finish()
    }
}

impl ChatFormatter {
    /// `reasoning_parser` is the SGLang `--reasoning-parser` name the server
    /// runs with, if any; it decides `force_reasoning` for templates without a
    /// reasoning toggle SGLang recognizes.
    pub fn new(format: ChatFormat, tokenizer: &HfTokenizer, reasoning_parser: Option<&str>) -> HfResult<Self> {
        let (template, always_reasons) = match format {
            ChatFormat::Jinja | ChatFormat::Hy4 => {
                let source = tokenizer
                    .chat_template()
                    .ok_or("the checkpoint has no chat template")?;
                let template = JinjaTemplate::new(source)
                    .map_err(|e| HfError(format!("invalid chat template: {e:#}")))?;
                (Some(template), jinja_request::is_effort_header_template(source))
            }
            ChatFormat::DeepSeekV4 | ChatFormat::DeepSeekV41 => (None, false),
        };
        Ok(Self {
            format,
            template,
            always_reasons,
            reasoning: reasoning_parser.and_then(reasoning::reasoning_config),
            effort_profile: EffortProfile::Preview,
            image_token: None,
            sglang523: reasoning_parser == Some("mimo"),
            encoder: None,
        })
    }

    /// DeepSeek-V4's effort prompt set; [`EffortProfile::detect`] reads it from
    /// the checkpoint directory as SGLang does. Defaults to `Preview`.
    pub fn set_effort_profile(&mut self, profile: EffortProfile) {
        self.effort_profile = profile;
    }

    /// The model's image token, for checkpoints that take images (V4.1, and
    /// Jinja-template models with an image processor): image parts render as
    /// this token. Without it they are rejected (Hy4 takes them either way).
    pub fn set_image_token(&mut self, token: Option<String>) {
        self.image_token = token;
    }

    /// Tokenize rendered prompts with `encoder` (None: with the tokenizer).
    /// The continuation prefix is always tokenized by the tokenizer.
    pub fn set_prompt_encoder(&mut self, encoder: Option<Arc<dyn PromptEncoder>>) {
        self.encoder = encoder;
    }

    pub fn format(&self) -> ChatFormat {
        self.format
    }

    /// Render and tokenize a request. `defaults` are the server's default chat
    /// template kwargs, which apply after the request's own.
    pub fn render(
        &self,
        tokenizer: &HfTokenizer,
        request: &Value,
        defaults: &HashMap<String, Value>,
    ) -> HfResult<RenderedPrompt> {
        match self.format {
            ChatFormat::Jinja | ChatFormat::Hy4 => {
                let template = self.template.as_ref().expect("Jinja format has a template");
                let flavor = if self.format == ChatFormat::Hy4 {
                    jinja_request::Flavor::Hy4
                } else if self.sglang523 {
                    jinja_request::Flavor::Sglang523
                } else {
                    jinja_request::Flavor::Sglang
                };
                let (prompt, prefix, images) = jinja_request::render_with_images(
                    template,
                    tokenizer.config(),
                    request,
                    defaults,
                    flavor,
                    self.image_token.is_some(),
                )?;
                let mut token_ids = match &self.encoder {
                    Some(e) => e.encode_text(tokenizer, &prompt)?,
                    None => tokenizer.encode(&prompt, false)?,
                };
                if !prefix.is_empty() {
                    // `_append_assistant_prefix_to_prompt_ids`.
                    let suffix = tokenizer.encode(&prefix, true)?;
                    let skip = usize::from(!suffix.is_empty() && suffix.first().copied() == tokenizer.bos_token_id());
                    token_ids.extend_from_slice(&suffix[skip..]);
                }
                let force_reasoning = match flavor {
                    // `_get_reasoning_from_request` for `hunyuan_effort`.
                    jinja_request::Flavor::Hy4 => jinja_request::hunyuan_effort(request, defaults)? != "no_think",
                    jinja_request::Flavor::Sglang | jinja_request::Flavor::Sglang523 => {
                        self.force_reasoning(request, defaults)?
                    }
                };
                Ok(RenderedPrompt {
                    text: prompt + &prefix,
                    token_ids,
                    force_reasoning,
                    images,
                })
            }
            ChatFormat::DeepSeekV4 | ChatFormat::DeepSeekV41 => {
                let variant = deepseek::Variant {
                    v41: self.format == ChatFormat::DeepSeekV41,
                    profile: self.effort_profile,
                };
                let rendered = deepseek::render(variant, request, defaults, self.image_token.as_deref())?;
                // `tokenize_prompt`; the continuation prefix is assistant
                // content, where only the grounding markers are control tokens
                // (deepseek-recipe's `dsv4` encodes a continued message so too).
                let mut token_ids = match &self.encoder {
                    Some(e) => e.encode_pieces(tokenizer, &rendered.prompt.pieces())?,
                    None => tokenize_controlled(tokenizer, &rendered.prompt)?,
                };
                if !rendered.prefix.is_empty() {
                    token_ids.extend(tokenize_controlled(tokenizer, &deepseek::Prompt::assistant_text(&rendered.prefix))?);
                }
                Ok(RenderedPrompt {
                    text: rendered.prompt.text + &rendered.prefix,
                    token_ids,
                    force_reasoning: rendered.thinking,
                    images: rendered.images,
                })
            }
        }
    }

    /// `_get_reasoning_from_request` for the Jinja path: always for templates
    /// SGLang detects as always reasoning, else the parser's default toggle.
    fn force_reasoning(&self, request: &Value, defaults: &HashMap<String, Value>) -> HfResult<bool> {
        let Some(config) = self.reasoning else {
            return Ok(false);
        };
        if self.always_reasons {
            return Ok(true);
        }
        let args = jinja_request::template_args(request, defaults)?;
        let kwargs: serde_json::Map<String, Value> = args.into_iter().collect();
        let default: ReasoningDefault = config.reasoning_default;
        Ok(default.resolve(Some(&kwargs)))
    }
}
