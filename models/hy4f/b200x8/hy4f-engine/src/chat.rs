//! Chat-template rendering and the decode-side output split.
//!
//! # The authority
//!
//! A checkpoint ships its own template at `<weights>/chat_template.jinja`. Hy4f's (the Hy4f-FP8
//! checkpoint: 17235 bytes, sha256
//! `11b12531403da5726b7e1f6003f479043b05999e6746d39af949cbcdfd715c35`) is a checkpoint
//! artifact under the checkpoint's licence, the Tencent Hy License, Version 1.0 (the
//! checkpoint's `LICENSE` and the `license_name` of its model card), and is **not**
//! committed. The hy4f service takes it from the weights directory through the shared front
//! end's profile (`inferground_backend::profile::tokenizer_files`), not through this module.
//!
//! This module does not port that template. It is a hand-ported **subset** of the template
//! of the GLM-5.3 checkpoint the engine was derived from (10734 bytes, sha256
//! `3740abcea51c45830cb3ca562084ad5fb2ef53589376f73332e9886f93ade41c`, the `[gMASK]<sop>`
//! format below), kept for the engine's own chat entrance (`Lifecycle::render_chat`) and
//! `ig-cli-hy4f`. That file -- not this module -- is the contract of what it renders: the
//! design pins which template constructs are implemented, and every one that is not is
//! refused by name. The runtime reads the template from the weights directory, and the
//! golden gate in `tests/e6_chat.rs` verifies the file it reads is the revision the goldens
//! were rendered against (Hy4f's template is not).
//!
//! # What the port implements, with the template lines it comes from
//!
//! * `[gMASK]<sop>` and the always-on effort system turn: template lines 1-3. The
//!   template computes `effective_reasoning_effort = reasoning_effort` when that value is
//!   one of `low`/`high`, otherwise `max`, and then emits
//!   `<|system|>Reasoning Effort: <capitalized>` because the fallback is never `none`.
//!   So `low`, `high`, `max`, an invalid string, and an absent value all render, and the
//!   last three render as `Max`.
//! * `clear_thinking`, defaulting to `false`: template line 4 and the keep test on line
//!   143, `(not clear_thinking or loop.index0 > ns.last_user_index)`, where
//!   `ns.last_user_index` is the last `user` index over the whole conversation (lines
//!   126-131) or `-1` when there is none.
//! * the message loop: `user`/`system` on lines 133 and 249-250, `assistant` on lines
//!   134-158. An assistant turn is `<|assistant|>` then `<think>reasoning</think>` (or a
//!   bare `<think></think>` when the reasoning is dropped or never defined), then the
//!   trimmed visible content when it is non-empty.
//! * the assistant content fallback on lines 137-142: when `reasoning_content` is not a
//!   string but the content contains `</think>`, the reasoning is
//!   `content.split('</think>')[0].split('<think>')[-1]` and the visible content is
//!   everything after the **last** `</think>`.
//! * `add_generation_prompt` (lines 253-254): the prompt ends `<|assistant|><think>` with
//!   the `<think>` deliberately left unclosed.
//! * the wire entry [`render_request`] also accepts `chat_template_kwargs` as the serving
//!   layer passes it, with the nested keys overriding the top-level ones.
//!
//! # What the port refuses (fail-fast, not a silent drop)
//!
//! The template also implements function/tool calling (lines 5-50, 69-88, 151-158),
//! the `tool`/`observation` turn with its result sorting and de-duplication (lines
//! 159-248), and list-of-parts content with the multi-modal reminder placeholder (lines
//! 54-64). The judged surface is the text + reasoning subset, so all of those are
//! **errors that name the construct**, never a mis-render.
//!
//! # Decode-side split
//!
//! [`split_generated`] is the other direction: generated text comes back as one string
//! and has to become `message.reasoning_content` plus `message.content`. It applies the
//! same split rule as the template's lines 137-142 so a render/split round trip is
//! stable: reasoning is the text before the **first** `</think>` with everything up to
//! and including the last `<think>` removed, and content is the text after the **last**
//! `</think>`.

use serde_json::Value;

use crate::{Error, Result};

/// The literal prefix every render starts with (template line 1).
pub const GMASK_SOP_PREFIX: &str = "[gMASK]<sop>";

/// The always-emitted effort system turn (template lines 2-3).
pub const REASONING_EFFORT_MARKER: &str = "<|system|>Reasoning Effort: ";

/// The `add_generation_prompt` tail (template lines 253-254).
pub const GENERATION_PROMPT_SUFFIX: &str = "<|assistant|><think>";

/// The reasoning markers, exactly as the template spells them.
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";

/// One chat message of the supported text + reasoning subset.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ChatMessage {
    /// One of `system`, `user`, `assistant`; anything else is refused.
    pub role: String,
    /// The visible text. `None` is the template's "no content" case (`null` or absent).
    pub content: Option<String>,
    /// The reasoning text, when it is carried as its own field.
    pub reasoning_content: Option<String>,
}

/// The template variables that survive the chat scope rule.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ChatParams {
    /// `reasoning_effort`; only `low` and `high` are distinct, everything else is `Max`.
    pub reasoning_effort: Option<String>,
    /// `clear_thinking`, defaulting to `false` when absent.
    pub clear_thinking: Option<bool>,
    /// Append the unclosed `<|assistant|><think>` generation prompt.
    pub add_generation_prompt: bool,
}

/// The capitalize step of template line 3 plus the line-2 fallback.
///
/// `Some("low") -> "Low"`, `Some("high") -> "High"`, and `max` / any invalid value /
/// `None` all collapse to `"Max"`.
pub fn effective_reasoning_effort(effort: Option<&str>) -> &'static str {
    match effort {
        Some("low") => "Low",
        Some("high") => "High",
        _ => "Max",
    }
}

/// Reject every role the text subset does not render, naming the construct.
fn check_role(role: &str) -> Result<()> {
    match role {
        "system" | "user" | "assistant" => Ok(()),
        "tool" => Err(Error::new(
            "chat: role 'tool' (the template's <|observation|> turn) is not supported by the \
             text subset; refusing rather than mis-rendering a tool result",
        )),
        "observation" => Err(Error::new(
            "chat: role 'observation' is not supported by the text subset; the checkpoint \
             template renders it as <|observation|> and the port has no tool-result path",
        )),
        other => Err(Error::new(format!(
            "chat: role {other:?} is not supported by the text subset \
             (supported roles: system, user, assistant)"
        ))),
    }
}

/// The assistant split of template lines 136-142: `(reasoning, visible_text)`.
///
/// When `reasoning_content` is present it wins and the content is left untouched (the
/// template's `elif` is not reached). Otherwise, when the content contains `</think>`,
/// the reasoning is the text before the first `</think>` after the last `<think>`, and
/// the visible content is everything after the last `</think>`.
fn assistant_parts(message: &ChatMessage) -> (Option<String>, String) {
    let visible = message.content.clone().unwrap_or_default();
    if let Some(reasoning) = &message.reasoning_content {
        return (Some(reasoning.clone()), visible);
    }
    if let Some(first_close) = visible.find(THINK_CLOSE) {
        let before = &visible[..first_close];
        let inner = match before.rfind(THINK_OPEN) {
            Some(open) => &before[open + THINK_OPEN.len()..],
            None => before,
        };
        let after = match visible.rfind(THINK_CLOSE) {
            Some(last) => &visible[last + THINK_CLOSE.len()..],
            None => "",
        };
        return (Some(inner.to_string()), after.to_string());
    }
    (None, visible)
}

/// Render the supported subset. See the module comment for the template lines.
pub fn render(messages: &[ChatMessage], params: &ChatParams) -> Result<String> {
    let last_user_index = messages.iter().rposition(|m| m.role == "user");
    let mut out = String::with_capacity(64 + messages.len() * 32);
    out.push_str(GMASK_SOP_PREFIX);
    out.push_str(REASONING_EFFORT_MARKER);
    out.push_str(effective_reasoning_effort(params.reasoning_effort.as_deref()));

    for (index, message) in messages.iter().enumerate() {
        check_role(&message.role)?;
        let text = message.content.as_deref().unwrap_or("");
        match message.role.as_str() {
            "system" => {
                out.push_str("<|system|>");
                out.push_str(text);
            }
            "user" => {
                out.push_str("<|user|>");
                out.push_str(text);
            }
            "assistant" => {
                out.push_str("<|assistant|>");
                let (reasoning, visible) = assistant_parts(message);
                // Template line 143. An absent `clear_thinking` is `false`, so the
                // default keeps every reasoning turn.
                let keep = !params.clear_thinking.unwrap_or(false)
                    || last_user_index.is_none_or(|last_user| index > last_user);
                match (keep, reasoning) {
                    (true, Some(reasoning)) => {
                        out.push_str(THINK_OPEN);
                        out.push_str(&reasoning);
                        out.push_str(THINK_CLOSE);
                    }
                    _ => out.push_str("<think></think>"),
                }
                let trimmed = visible.trim();
                if !trimmed.is_empty() {
                    out.push_str(trimmed);
                }
            }
            _ => unreachable!("check_role rejected every other role"),
        }
    }

    if params.add_generation_prompt {
        out.push_str(GENERATION_PROMPT_SUFFIX);
    }
    Ok(out)
}

/// Render from the wire form, which is where every unsupported construct is named.
///
/// The request is the flat object the corpus and the Python golden generator share:
/// `messages`, optional `tools`, `reasoning_effort`, `clear_thinking`,
/// `add_generation_prompt`, and optional `chat_template_kwargs` (nested keys win, which
/// is how the serving layer forwards template kwargs).
///
/// Refused here, by name: a non-empty `tools` list, `tool_calls` on any message, the
/// `tool`/`observation` roles, list-of-parts content, and any non-string content or
/// reasoning field.
pub fn render_request(request: &Value) -> Result<String> {
    let object = request
        .as_object()
        .ok_or_else(|| Error::new("chat: request must be a JSON object"))?;
    let kwargs = match object.get("chat_template_kwargs") {
        None | Some(Value::Null) => None,
        Some(value) => Some(value.as_object().ok_or_else(|| {
            Error::new("chat: chat_template_kwargs must be a JSON object when present")
        })?),
    };
    // Nested `chat_template_kwargs` overrides the top level, matching how transformers
    // forwards `**chat_template_kwargs` into `template.render`.
    let pick = |key: &str| -> Option<&Value> {
        kwargs
            .and_then(|k| k.get(key))
            .or_else(|| object.get(key))
    };

    // Template line 5, `{%- if tools -%}`: an absent, null or empty `tools` is falsy and
    // produces no tool block; anything else takes the unsupported branch.
    if let Some(tools) = pick("tools") {
        let empty = match tools {
            Value::Null => true,
            Value::Array(items) => items.is_empty(),
            Value::Object(map) => map.is_empty(),
            _ => false,
        };
        if !empty {
            return Err(Error::new(format!(
                "chat: a non-empty 'tools' list (function/tool calling; template lines 5-50) \
                 is not supported by the text subset, and the fail-fast rule forbids dropping \
                 the tool schemas silently (tools={tools})"
            )));
        }
    }

    let messages = object
        .get("messages")
        .ok_or_else(|| Error::new("chat: request is missing 'messages'"))?
        .as_array()
        .ok_or_else(|| Error::new("chat: 'messages' must be a JSON array"))?;

    let mut parsed = Vec::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        let message = message.as_object().ok_or_else(|| {
            Error::new(format!("chat: messages[{index}] must be a JSON object"))
        })?;
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                Error::new(format!(
                    "chat: messages[{index}].role is missing or not a string"
                ))
            })?;
        check_role(role)?;
        if let Some(tool_calls) = message.get("tool_calls") {
            if !tool_calls.is_null() {
                return Err(Error::new(format!(
                    "chat: messages[{index}].tool_calls (template lines 151-158) is not \
                     supported by the text subset: {tool_calls}"
                )));
            }
        }
        let content = match message.get("content") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(Value::Array(parts)) => {
                return Err(Error::new(format!(
                    "chat: messages[{index}].content is a list of {} part(s) \
                     (multi-modal / tool_reference content, template lines 54-64); the \
                     text subset refuses it rather than emitting a media placeholder",
                    parts.len()
                )))
            }
            Some(other) => {
                return Err(Error::new(format!(
                    "chat: messages[{index}].content is {}, only a string or null is supported",
                    json_kind(other)
                )))
            }
        };
        let reasoning_content = match message.get("reasoning_content") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(other) => {
                return Err(Error::new(format!(
                    "chat: messages[{index}].reasoning_content is {}, only a string is \
                     supported (template line 137 tests `is string`)",
                    json_kind(other)
                )))
            }
        };
        parsed.push(ChatMessage {
            role: role.to_string(),
            content,
            reasoning_content,
        });
    }

    let params = ChatParams {
        reasoning_effort: match pick("reasoning_effort") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(text.clone()),
            Some(other) => {
                return Err(Error::new(format!(
                    "chat: reasoning_effort is {}, only a string is supported",
                    json_kind(other)
                )))
            }
        },
        clear_thinking: match pick("clear_thinking") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(flag)) => Some(*flag),
            Some(other) => {
                return Err(Error::new(format!(
                    "chat: clear_thinking is {}, only a boolean is supported",
                    json_kind(other)
                )))
            }
        },
        add_generation_prompt: match pick("add_generation_prompt") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(flag)) => *flag,
            Some(other) => {
                return Err(Error::new(format!(
                    "chat: add_generation_prompt is {}, only a boolean is supported",
                    json_kind(other)
                )))
            }
        },
    };

    render(&parsed, &params)
}

/// The JSON type of a value, for error messages.
fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// The decode-side split: generated text into `reasoning_content` and `content`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedSplit {
    /// `None` when there is no reasoning text (including the empty case).
    pub reasoning_content: Option<String>,
    /// The visible answer; empty while the model is still inside `<think>`.
    pub content: String,
}

/// Split generated text the way the template's lines 137-142 split an embedded block.
///
/// A leading `<|assistant|>` (the tail of the generation prompt) is dropped when present.
/// While no `</think>` has been produced the whole text is reasoning and the content is
/// empty -- the model is still thinking. With one or more `</think>` markers the rule is
/// exactly the template's: reasoning is the text before the **first** marker after the
/// last `<think>`, and content is the text after the **last** marker. Both sides are
/// trimmed; an empty reasoning side becomes `None`.
pub fn split_generated(text: &str) -> GeneratedSplit {
    let text = text.strip_prefix("<|assistant|>").unwrap_or(text);
    let (reasoning_source, content_source) = match text.find(THINK_CLOSE) {
        Some(first_close) => {
            let before = &text[..first_close];
            let after = match text.rfind(THINK_CLOSE) {
                Some(last_close) => &text[last_close + THINK_CLOSE.len()..],
                None => "",
            };
            (before, after)
        }
        None => (text, ""),
    };
    let inner = match reasoning_source.rfind(THINK_OPEN) {
        Some(open) => &reasoning_source[open + THINK_OPEN.len()..],
        None => reasoning_source,
    };
    let reasoning = inner.trim();
    GeneratedSplit {
        reasoning_content: if reasoning.is_empty() {
            None
        } else {
            Some(reasoning.to_string())
        },
        content: content_source.trim().to_string(),
    }
}
