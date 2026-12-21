//! DeepSeek-V4 and V4.1 prompts, as SGLang 0.5.22 renders them for checkpoints
//! without a Jinja template: the request glue of `serving_chat.py` (the
//! `dsv4` / `dsv41` chat-encoding branch) and the encoders
//! `entrypoints/openai/encoding_dsv4.py` and `encoding_dsv41.py`, themselves
//! adapted from DeepSeek's release reference implementations (Apache-2.0).
//!
//! Messages are handled as the Python dicts are: `serde_json` maps with the
//! same keys, so each function below follows its Python counterpart line by
//! line.
//!
//! The rendered [`Prompt`] keeps the byte ranges of the control tokens the
//! template itself writes, as the encoder of HF
//! deepseek-ai/DeepSeek-V4.1-Flash-1214 does (`_Prompt`, `_special`,
//! `_assistant_content`). Prompts are tokenized from those ranges
//! (`tokenize_prompt`): the control tokens by id, everything between them as
//! ordinary text, so a special-token spelling a client writes stays text. V4
//! follows the token-first encoder of SGLang's deepseek-recipe (spec `dsv4`),
//! which keeps the grounding markers as text in tool-call arguments.

use std::collections::HashMap;

use serde_json::{json, Map, Value};

use super::pydantic::{function_dump, normalize_tools, pydantic_bool};
use super::schema_normalize::normalize_json_schema_types;
use crate::py::python_json;

pub(crate) const BOS: &str = "<\u{ff5c}begin▁of▁sentence\u{ff5c}>";
const EOS: &str = "<\u{ff5c}end▁of▁sentence\u{ff5c}>";
const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const DSML: &str = "\u{ff5c}DSML\u{ff5c}";
const USER: &str = "<\u{ff5c}User\u{ff5c}>";
const ASSISTANT: &str = "<\u{ff5c}Assistant\u{ff5c}>";
const SYSTEM: &str = "<\u{ff5c}System\u{ff5c}>";
const LATEST_REMINDER: &str = "<\u{ff5c}latest_reminder\u{ff5c}>";
/// The V4.1 encoder's image placeholder.
pub(crate) const IMAGE_PLACEHOLDER: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";

/// `_GROUNDING_TOKENS`: the markers the assistant writes and gets back, which
/// keep their ids in assistant content, reasoning and tool-call arguments.
const GROUNDING: [&str; 8] = [
    "<\u{ff5c}/polygon\u{ff5c}>",
    "<\u{ff5c}polygon\u{ff5c}>",
    "<\u{ff5c}/point\u{ff5c}>",
    "<\u{ff5c}point\u{ff5c}>",
    "<\u{ff5c}/box\u{ff5c}>",
    "<\u{ff5c}box\u{ff5c}>",
    "<\u{ff5c}/ref\u{ff5c}>",
    "<\u{ff5c}ref\u{ff5c}>",
];

/// Prompt text with the byte ranges of its control tokens, in order (the
/// V4.1-Flash-1214 encoder's `_Prompt`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Prompt {
    pub text: String,
    pub controls: Vec<std::ops::Range<usize>>,
}

impl Prompt {
    /// `_special`: a control token the template writes.
    fn control(&mut self, token: &str) {
        if !token.is_empty() {
            let start = self.text.len();
            self.text.push_str(token);
            self.controls.push(start..self.text.len());
        }
    }

    /// Ordinary text.
    fn text(&mut self, text: &str) {
        self.text.push_str(text);
    }

    fn append(&mut self, other: Prompt) {
        let base = self.text.len();
        self.text.push_str(&other.text);
        self.controls.extend(other.controls.into_iter().map(|r| r.start + base..r.end + base));
    }

    /// Message content: text in which every image placeholder is a real
    /// image. Clients cannot write one there: a placeholder in `content`,
    /// `reasoning_content` or a text block is rejected before rendering, so
    /// the placeholders left are those image blocks became.
    fn content(&mut self, text: &str) {
        let base = self.text.len();
        self.text.push_str(text);
        self.controls
            .extend(text.match_indices(IMAGE_PLACEHOLDER).map(|(at, m)| base + at..base + at + m.len()));
    }

    /// `_assistant_content`: assistant text (content, reasoning, tool-call
    /// arguments) in which the grounding markers are control tokens too.
    fn assistant(&mut self, text: Prompt) {
        let base = self.text.len();
        let mut found: Vec<std::ops::Range<usize>> = text.controls.iter().map(|r| r.start + base..r.end + base).collect();
        let mut at = 0;
        while at < text.text.len() {
            match GROUNDING.iter().find(|m| text.text[at..].starts_with(*m)) {
                Some(marker) => {
                    found.push(base + at..base + at + marker.len());
                    at += marker.len();
                }
                None => at += text.text[at..].chars().next().map_or(1, char::len_utf8),
            }
        }
        found.sort_by_key(|r| r.start);
        found.dedup();
        self.text.push_str(&text.text);
        self.controls.extend(found);
    }

    /// A prompt of assistant text alone.
    pub(crate) fn assistant_text(text: &str) -> Prompt {
        let mut prompt = Prompt::default();
        let mut inner = Prompt::default();
        inner.text(text);
        prompt.assistant(inner);
        prompt
    }

    /// The prompt with the control tokens equal to `token` made ordinary text.
    fn without_control(mut self, token: &str) -> Prompt {
        let text = &self.text;
        self.controls.retain(|range| &text[range.clone()] != token);
        self
    }

    /// The prompt with the control tokens equal to `from` written as `to`;
    /// the same spelling outside a control token stays as it is.
    fn replace_control(self, from: &str, to: &str) -> Prompt {
        let mut out = Prompt::default();
        let mut at = 0;
        for range in &self.controls {
            out.text(&self.text[at..range.start]);
            let token = &self.text[range.clone()];
            out.control(if token == from { to } else { token });
            at = range.end;
        }
        out.text(&self.text[at..]);
        out
    }

    /// The text and control tokens in order: `(text, false)` for a run of
    /// ordinary text (never empty), `(token, true)` for a control token.
    pub(crate) fn pieces(&self) -> Vec<(&str, bool)> {
        let mut out = Vec::new();
        let mut at = 0;
        for range in &self.controls {
            if range.start > at {
                out.push((&self.text[at..range.start], false));
            }
            out.push((&self.text[range.clone()], true));
            at = range.end;
        }
        if at < self.text.len() {
            out.push((&self.text[at..], false));
        }
        out
    }
}

const TASKS: [(&str, &str); 6] = [
    ("action", "<\u{ff5c}action\u{ff5c}>"),
    ("query", "<\u{ff5c}query\u{ff5c}>"),
    ("authority", "<\u{ff5c}authority\u{ff5c}>"),
    ("domain", "<\u{ff5c}domain\u{ff5c}>"),
    ("title", "<\u{ff5c}title\u{ff5c}>"),
    ("read_url", "<\u{ff5c}read_url\u{ff5c}>"),
];

const REASONING_EFFORT_PREVIEW_MAX: &str = "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n\
You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n\
Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";

const REASONING_EFFORT_OFFICIAL_MAX: &str = "Reasoning Effort: Beyond maximum \u{2014} exhaustive, relentless, and uncompromising.\n\
You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n\
Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n";

/// `REASONING_EFFORT_MAPPINGS` of the V4.1 encoder.
const V41_EFFORTS: [(&str, u32); 4] = [("low", 50), ("high", 75), ("xhigh", 75), ("max", 100)];

/// DeepSeek-V4's reasoning-effort prompt set (`REASONING_EFFORT_PROFILES`),
/// which SGLang picks from the checkpoint's own `encoding/encoding_dsv4.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortProfile {
    Preview,
    Official,
}

impl EffortProfile {
    /// `chat_encoding._detect_dsv4_reasoning_effort_profile` on a checkpoint
    /// directory: `official` when its encoder defaults to `"low"` with
    /// low/high/max prompts, else `preview` (also when there is no encoder).
    pub fn detect(dir: &std::path::Path) -> Self {
        let Ok(source) = std::fs::read_to_string(dir.join("encoding/encoding_dsv4.py")) else {
            return EffortProfile::Preview;
        };
        let default_low = source.lines().any(|line| {
            let line = line.trim();
            line.starts_with("DEFAULT_REASONING_EFFORT")
                && line.split('=').nth(1).is_some_and(|v| matches!(v.trim(), "\"low\"" | "'low'"))
        });
        let prompts = source
            .lines()
            .any(|line| line.trim_start().starts_with("REASONING_EFFORT_PROMPTS"));
        if default_low && prompts {
            EffortProfile::Official
        } else {
            EffortProfile::Preview
        }
    }

    fn prompt(self, effort: &str) -> Option<&'static str> {
        match (self, effort) {
            (EffortProfile::Preview, "high") => Some(""),
            (EffortProfile::Preview, "max") => Some(REASONING_EFFORT_PREVIEW_MAX),
            (EffortProfile::Official, "low") => Some(""),
            (EffortProfile::Official, "high") => Some(REASONING_EFFORT_PREVIEW_MAX),
            (EffortProfile::Official, "max") => Some(REASONING_EFFORT_OFFICIAL_MAX),
            _ => None,
        }
    }

    fn default_effort(self) -> &'static str {
        match self {
            EffortProfile::Preview => "high",
            EffortProfile::Official => "low",
        }
    }
}

/// The two encoders' differences.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Variant {
    pub v41: bool,
    pub profile: EffortProfile,
}

impl Variant {
    fn block(&self) -> &'static str {
        if self.v41 {
            " calls"
        } else {
            "tool_calls"
        }
    }
    fn invoke(&self) -> &'static str {
        if self.v41 {
            " invoke"
        } else {
            "invoke"
        }
    }
    fn parameter(&self) -> &'static str {
        if self.v41 {
            " parameter"
        } else {
            "parameter"
        }
    }
}

/// The encoders' reasoning effort argument.
#[derive(Debug, Clone, PartialEq)]
enum Effort {
    /// V4: a profile tier, or none (the profile default).
    V4(Option<String>),
    /// V4.1: a tier name or an integer budget.
    V41Tier(String),
    V41Budget(u32),
}

/// The rendered prompt and what SGLang tokenizes and parses with it.
#[derive(Debug, Clone)]
pub(crate) struct Rendered {
    pub prompt: Prompt,
    /// `continue_final_message` prefix, tokenized separately.
    pub prefix: String,
    pub thinking: bool,
    /// Image URLs in placeholder order (V4.1 only).
    pub images: Vec<String>,
}

/// Python truthiness of a JSON value.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `to_json`: `json.dumps(value, ensure_ascii=False)`.
fn to_json(value: &Value) -> String {
    python_json(value, false)
}

/// Python's `str()` of a value substituted into a format string.
fn py_str(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.into(),
        Some(other) => to_json(other),
    }
}

/// `content or ""`.
fn content_or_empty(value: Option<&Value>) -> String {
    if truthy(value) {
        py_str(value)
    } else {
        String::new()
    }
}

fn role(message: &Map<String, Value>) -> &str {
    message.get("role").and_then(Value::as_str).unwrap_or("")
}

fn render_tools(tools: &[Value], v: &Variant) -> Prompt {
    let schemas: Vec<String> = tools.iter().map(to_json).collect();
    let (block, invoke, parameter) = (v.block(), v.invoke(), v.parameter());
    // `{D}`, `{S}` and `{E}` mark where the DSML token and the thinking start
    // and end tokens go, as control tokens.
    let template = format!(
        "## Tools\n\n\
You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{{D}}{block}>\" block like the following:\n\n\
<{{D}}{block}>\n\
<{{D}}{invoke} name=\"$TOOL_NAME\">\n\
<{{D}}{parameter} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{{D}}{parameter}>\n\
...\n\
</{{D}}{invoke}>\n\
<{{D}}{invoke} name=\"$TOOL_NAME2\">\n\
...\n\
</{{D}}{invoke}>\n\
</{{D}}{block}>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by {{S}}), you MUST output your complete reasoning inside {{S}}...{{E}} BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after {{E}} with tool calls or final response.\n\n\
### Available Tool Schemas\n\n\
{{T}}\n\n\
You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
    );
    let mut prompt = Prompt::default();
    let mut rest = template.as_str();
    while let Some(at) = rest.find('{') {
        prompt.text(&rest[..at]);
        match &rest[at..at + 3] {
            "{D}" => prompt.control(DSML),
            "{S}" => prompt.control(THINK_START),
            "{E}" => prompt.control(THINK_END),
            "{T}" => prompt.text(&schemas.join("\n")),
            other => unreachable!("template field {other}"),
        }
        rest = &rest[at + 3..];
    }
    prompt.text(rest);
    prompt
}

/// The V4 system text for `response_format: {"type": "json_object"}` (the
/// Pro reference, SGLang 297e54fd deepseek-recipe); V4.1 renders the format
/// object through the schema template instead.
const V4_JSON_OBJECT_PROMPT: &str =
    "You are a helpful assistant designed to output JSON.\n## Response Format:\n\nReply with JSON object ONLY.";

/// The `response_format` value a json_object request puts on the leading
/// system message.
fn json_object_format() -> Value {
    serde_json::json!({"type": "json_object"})
}

fn response_format_prompt(response_format: &Value, v: &Variant) -> String {
    if !v.v41 && *response_format == json_object_format() {
        return V4_JSON_OBJECT_PROMPT.to_owned();
    }
    format!(
        "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
        to_json(response_format)
    )
}

/// `encode_arguments_to_dsml`.
fn encode_arguments_to_dsml(arguments: &Value, v: &Variant) -> Result<Prompt, String> {
    let parsed;
    let arguments = match arguments {
        Value::String(text) => {
            parsed = serde_json::from_str::<Value>(text).map_err(|e| format!("invalid tool call arguments: {e}"))?;
            &parsed
        }
        other => other,
    };
    let Value::Object(arguments) = arguments else {
        return Err("Assistant tool call function.arguments must be a JSON object.".into());
    };
    let parameter = v.parameter();
    let mut prompt = Prompt::default();
    for (i, (key, value)) in arguments.iter().enumerate() {
        let (is_str, text) = match value {
            Value::String(s) => ("true", s.clone()),
            other => ("false", to_json(other)),
        };
        if i > 0 {
            prompt.text("\n");
        }
        prompt.text("<");
        prompt.control(DSML);
        prompt.text(&format!("{parameter} name=\""));
        // The -1214 encoder keeps the grounding markers in tool-call
        // arguments; deepseek-recipe's `dsv4` encodes them as text.
        let argument = |prompt: &mut Prompt, text: &str| {
            if v.v41 {
                prompt.assistant(Prompt { text: text.to_owned(), controls: Vec::new() });
            } else {
                prompt.text(text);
            }
        };
        argument(&mut prompt, key);
        prompt.text(&format!("\" string=\"{is_str}\">"));
        argument(&mut prompt, &text);
        prompt.text("</");
        prompt.control(DSML);
        prompt.text(&format!("{parameter}>"));
    }
    Ok(prompt)
}

/// `find_last_user_index`; V4.1 also counts a mid-conversation system message,
/// and (encoder of the DeepSeek-V4.1-Flash-1017 checkpoint) does not count a
/// user message that holds only tool results.
fn find_last_user_index(messages: &[Map<String, Value>], v: &Variant) -> isize {
    for idx in (0..messages.len()).rev() {
        let r = role(&messages[idx]);
        if v.v41 && r == "user" && only_tool_results(&messages[idx]) {
            continue;
        }
        if r == "user" || r == "developer" || (v.v41 && r == "system" && idx > 0) {
            return idx as isize;
        }
    }
    -1
}

/// A V4.1 user message whose `content_blocks` are non-empty and hold no text
/// or image block: merged tool results, which do not start a new turn.
fn only_tool_results(message: &Map<String, Value>) -> bool {
    match message.get("content_blocks") {
        Some(Value::Array(blocks)) if !blocks.is_empty() => !blocks
            .iter()
            .any(|b| matches!(b.get("type").and_then(Value::as_str), Some("text" | "image" | "image_url"))),
        _ => false,
    }
}

/// V4.1 `render_reasoning_effort`.
fn v41_effort_prompt(index: usize, thinking: bool, effort: &Effort) -> String {
    let budget = match effort {
        Effort::V41Budget(budget) => *budget,
        Effort::V41Tier(tier) => V41_EFFORTS
            .iter()
            .find(|(name, _)| name == tier)
            .map_or(75, |(_, budget)| *budget),
        Effort::V4(_) => 75,
    };
    if index == 0 && thinking {
        format!(
            "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        )
    } else {
        String::new()
    }
}

fn user_blocks(message: &Map<String, Value>) -> Option<Prompt> {
    let blocks = message.get("content_blocks").and_then(Value::as_array).filter(|b| !b.is_empty())?;
    let mut prompt = Prompt::default();
    for (i, block) in blocks.iter().enumerate() {
        if i > 0 {
            prompt.text("\n\n");
        }
        match block.get("type").and_then(Value::as_str) {
            Some("text") => prompt.content(&block.get("text").map_or(String::new(), |t| py_str(Some(t)))),
            Some("tool_result") => {
                prompt.text("<tool_result>");
                match block.get("content") {
                    Some(Value::Array(items)) => {
                        for (j, b) in items.iter().enumerate() {
                            if j > 0 {
                                prompt.text("\n\n");
                            }
                            match b.get("type").and_then(Value::as_str) {
                                Some("text") => prompt.content(&b.get("text").map_or(String::new(), |t| py_str(Some(t)))),
                                other => prompt.text(&format!("[Unsupported {}]", other.unwrap_or("None"))),
                            }
                        }
                    }
                    // A string result is never checked for image placeholders:
                    // one in it stays text.
                    other => prompt.text(&other.map_or(String::new(), |c| py_str(Some(c)))),
                }
                prompt.text("</tool_result>");
            }
            other => prompt.text(&format!("[Unsupported {}]", other.unwrap_or("None"))),
        }
    }
    Some(prompt)
}

/// `render_message`.
fn render_message(
    index: usize,
    messages: &[Map<String, Value>],
    thinking: bool,
    drop_thinking: bool,
    effort: &Effort,
    v: &Variant,
) -> Result<Prompt, String> {
    let msg = &messages[index];
    let last_user_idx = find_last_user_index(messages, v);
    let r = role(msg);
    let content = msg.get("content");
    let tools: Option<Vec<Value>> = msg
        .get("tools")
        .filter(|tools| truthy(Some(tools)))
        .and_then(Value::as_array)
        .map(|tools| tools.iter().map(|tool| tool["function"].clone()).collect());
    let response_format = msg.get("response_format").filter(|f| truthy(Some(f)));
    let tool_calls = msg.get("tool_calls").filter(|c| truthy(Some(c))).and_then(Value::as_array);
    let reasoning_content = msg.get("reasoning_content");
    let wo_eos = truthy(msg.get("wo_eos"));

    let mut prompt = Prompt::default();
    if v.v41 {
        let effort_prompt = v41_effort_prompt(index, thinking, effort);
        if index == 0 && (!effort_prompt.is_empty() || r == "system") {
            prompt.control(SYSTEM);
        }
        prompt.text(&effort_prompt);
    } else {
        let tier = match effort {
            Effort::V4(Some(tier)) => tier.as_str(),
            _ => v.profile.default_effort(),
        };
        let effort_prompt = v
            .profile
            .prompt(tier)
            .ok_or_else(|| format!("Invalid reasoning effort {tier:?}"))?;
        if index == 0 && thinking {
            prompt.text(effort_prompt);
        }
    }

    match r {
        "system" => {
            if v.v41 && index > 0 {
                prompt.control(SYSTEM);
            }
            prompt.content(&content_or_empty(content));
            if let Some(tools) = &tools {
                prompt.text("\n\n");
                prompt.append(render_tools(tools, v));
            }
            if let Some(format) = response_format {
                prompt.text("\n\n");
                prompt.text(&response_format_prompt(format, v));
            }
        }
        "developer" => {
            if !truthy(content) {
                return Err("Invalid message for role `developer`: empty content".into());
            }
            prompt.control(USER);
            prompt.content(&py_str(content));
            if let Some(tools) = &tools {
                prompt.text("\n\n");
                prompt.append(render_tools(tools, v));
            }
            if let Some(format) = response_format {
                prompt.text("\n\n");
                prompt.text(&response_format_prompt(format, v));
            }
        }
        "user" => {
            prompt.control(USER);
            match user_blocks(msg) {
                Some(blocks) => prompt.append(blocks),
                None => prompt.content(&content_or_empty(content)),
            }
        }
        "latest_reminder" => {
            prompt.control(LATEST_REMINDER);
            prompt.content(&py_str(content));
        }
        "tool" => return Err("tool messages must be merged into user messages".into()),
        "assistant" => {
            let mut tc_content = Prompt::default();
            if let Some(calls) = tool_calls {
                let invoke = v.invoke();
                let block = v.block();
                tc_content.text("\n\n<");
                tc_content.control(DSML);
                tc_content.text(&format!("{block}>\n"));
                for (i, call) in calls.iter().enumerate() {
                    let name = py_str(call["function"].get("name"));
                    let arguments = encode_arguments_to_dsml(&call["function"]["arguments"], v)?;
                    if i > 0 {
                        tc_content.text("\n");
                    }
                    tc_content.text("<");
                    tc_content.control(DSML);
                    tc_content.text(&format!("{invoke} name=\"{name}\">\n"));
                    tc_content.append(arguments);
                    tc_content.text("\n</");
                    tc_content.control(DSML);
                    tc_content.text(&format!("{invoke}>"));
                }
                tc_content.text("\n</");
                tc_content.control(DSML);
                tc_content.text(&format!("{block}>"));
            }
            let mut summary = Prompt::default();
            summary.content(&content_or_empty(content));
            let mut rc = Prompt::default();
            rc.text(&content_or_empty(reasoning_content));
            let prev_has_task = index >= 1 && messages[index - 1].get("task").is_some_and(|t| !t.is_null());
            if thinking && !prev_has_task && (!drop_thinking || index as isize > last_user_idx) {
                prompt.assistant(rc);
                prompt.control(THINK_END);
            }
            prompt.assistant(summary);
            prompt.append(tc_content);
            if !wo_eos {
                prompt.control(EOS);
            }
        }
        other => return Err(format!("Unknown role: {other}")),
    }

    if index + 1 < messages.len() && !matches!(role(&messages[index + 1]), "assistant" | "latest_reminder") {
        return Ok(prompt);
    }
    let task = msg.get("task").filter(|t| !t.is_null());
    if let Some(task) = task {
        let task = task.as_str().unwrap_or_default();
        let token = TASKS
            .iter()
            .find(|(name, _)| *name == task)
            .map(|(_, token)| *token)
            .ok_or_else(|| format!("Invalid task: '{task}'"))?;
        if task != "action" {
            prompt.control(token);
        } else {
            prompt.control(ASSISTANT);
            prompt.control(if thinking { THINK_START } else { THINK_END });
            prompt.control(token);
        }
    } else if r == "user" || r == "developer" || (v.v41 && r == "system" && index > 0) {
        prompt.control(ASSISTANT);
        if (!drop_thinking && thinking) || (drop_thinking && thinking && index as isize >= last_user_idx) {
            prompt.control(THINK_START);
        } else {
            prompt.control(THINK_END);
        }
    }
    Ok(prompt)
}

/// `merge_tool_messages`: tool results become `tool_result` blocks of a user
/// message.
fn merge_tool_messages(messages: Vec<Map<String, Value>>, v: &Variant) -> Vec<Map<String, Value>> {
    let mut merged: Vec<Map<String, Value>> = Vec::new();
    for mut msg in messages {
        let r = role(&msg).to_owned();
        let prev_user_blocks = |merged: &Vec<Map<String, Value>>| {
            merged
                .last()
                .is_some_and(|last| role(last) == "user" && last.contains_key("content_blocks"))
        };
        if r == "tool" {
            // `msg.get("content", "")`, but the check sees a missing
            // `content` as not a string.
            let mut content = msg.get("content").cloned().unwrap_or_else(|| "".into());
            if v.v41 && truthy(msg.get("content_blocks")) && !msg.get("content").is_some_and(Value::is_string) {
                content = msg.get("content_blocks").cloned().expect("checked");
            }
            let block = json!({
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id").cloned().unwrap_or_else(|| "".into()),
                "content": content,
            });
            if prev_user_blocks(&merged) {
                if let Some(Value::Array(blocks)) = merged.last_mut().and_then(|m| m.get_mut("content_blocks")) {
                    blocks.push(block);
                }
            } else {
                let mut new_msg = Map::new();
                new_msg.insert("role".into(), "user".into());
                new_msg.insert("content_blocks".into(), Value::Array(vec![block]));
                merged.push(new_msg);
            }
        } else if r == "user" {
            let blocks: Vec<Value> = if v.v41 {
                match msg.get("content_blocks") {
                    Some(Value::Array(blocks)) => blocks.clone(),
                    Some(other) if !other.is_null() => vec![other.clone()],
                    _ => match msg.get("content") {
                        Some(Value::Array(content)) => content.clone(),
                        content => vec![json!({"type": "text", "text": content.cloned().unwrap_or_else(|| "".into())})],
                    },
                }
            } else {
                vec![json!({"type": "text", "text": msg.get("content").cloned().unwrap_or_else(|| "".into())})]
            };
            let prev_task_none = merged
                .last()
                .is_some_and(|last| last.get("task").is_none_or(Value::is_null));
            if prev_user_blocks(&merged) && prev_task_none {
                if let Some(Value::Array(existing)) = merged.last_mut().and_then(|m| m.get_mut("content_blocks")) {
                    existing.extend(blocks);
                }
            } else if v.v41 {
                msg.insert("content_blocks".into(), Value::Array(blocks));
                merged.push(msg);
            } else {
                let mut new_msg = Map::new();
                new_msg.insert("role".into(), "user".into());
                new_msg.insert("content".into(), msg.get("content").cloned().unwrap_or_else(|| "".into()));
                new_msg.insert("content_blocks".into(), Value::Array(blocks));
                for key in ["task", "wo_eos", "mask"] {
                    if let Some(value) = msg.get(key) {
                        new_msg.insert(key.into(), value.clone());
                    }
                }
                merged.push(new_msg);
            }
        } else {
            merged.push(msg);
        }
    }
    merged
}

/// `sort_tool_results_by_call_order`.
fn sort_tool_results_by_call_order(messages: &mut [Map<String, Value>]) {
    let mut order: HashMap<String, usize> = HashMap::new();
    for msg in messages.iter_mut() {
        let r = role(msg).to_owned();
        if r == "assistant" && truthy(msg.get("tool_calls")) {
            order.clear();
            if let Some(Value::Array(calls)) = msg.get("tool_calls") {
                for (idx, call) in calls.iter().enumerate() {
                    let id = call
                        .get("id")
                        .filter(|id| truthy(Some(id)))
                        .or_else(|| call.get("function").and_then(|f| f.get("id")))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if !id.is_empty() {
                        order.insert(id.to_owned(), idx);
                    }
                }
            }
        } else if r == "user" && truthy(msg.get("content_blocks")) {
            let Some(Value::Array(blocks)) = msg.get_mut("content_blocks") else {
                continue;
            };
            let tool_blocks: Vec<Value> = blocks
                .iter()
                .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                .cloned()
                .collect();
            if tool_blocks.len() > 1 && !order.is_empty() {
                let mut sorted = tool_blocks;
                sorted.sort_by_key(|b| {
                    b.get("tool_use_id")
                        .and_then(Value::as_str)
                        .and_then(|id| order.get(id))
                        .copied()
                        .unwrap_or(0)
                });
                let mut next = sorted.into_iter();
                for block in blocks.iter_mut() {
                    if block.get("type").and_then(Value::as_str) == Some("tool_result") {
                        *block = next.next().expect("same count");
                    }
                }
            }
        }
    }
}

/// `_drop_thinking_messages`.
fn drop_thinking_messages(messages: Vec<Map<String, Value>>, v: &Variant) -> Vec<Map<String, Value>> {
    let last_user_idx = find_last_user_index(&messages, v);
    let keep = ["user", "system", "tool", "latest_reminder", "direct_search_results"];
    let mut result = Vec::new();
    for (idx, mut msg) in messages.into_iter().enumerate() {
        let r = role(&msg).to_owned();
        if keep.contains(&r.as_str()) || idx as isize >= last_user_idx {
            result.push(msg);
        } else if r == "assistant" {
            msg.remove("reasoning_content");
            result.push(msg);
        }
    }
    result
}

/// `encode_messages` without context: tool messages merged, results sorted.
fn encode_messages(messages: Vec<Map<String, Value>>, thinking: bool, effort: &Effort, v: &Variant) -> Result<Prompt, String> {
    let mut messages = merge_tool_messages(messages, v);
    sort_tool_results_by_call_order(&mut messages);
    encode_merged(messages, thinking, effort, v)
}

/// V4.1 `encode_messages` (encoder of the DeepSeek-V4.1-Flash-1017
/// checkpoint): validate, merge tool messages and sort their results, and only
/// then collect images, so the image list follows the prompt's order.
fn encode_v41(messages: Vec<Map<String, Value>>, thinking: bool, effort: &Effort, v: &Variant) -> Result<(Prompt, Vec<String>), String> {
    for msg in &messages {
        validate_no_image_token(msg)?;
    }
    let mut messages = merge_tool_messages(messages, v);
    sort_tool_results_by_call_order(&mut messages);
    let (processed, images) = process_image_messages(messages)?;
    Ok((encode_merged(processed, thinking, effort, v)?, images))
}

/// `_encode_messages_text`: render messages already merged and sorted.
fn encode_merged(messages: Vec<Map<String, Value>>, thinking: bool, effort: &Effort, v: &Variant) -> Result<Prompt, String> {
    let mut prompt = Prompt::default();
    prompt.control(BOS);
    let drop_thinking = !messages.iter().any(|m| truthy(m.get("tools")));
    let full = if thinking && drop_thinking {
        drop_thinking_messages(messages, v)
    } else {
        messages
    };
    for idx in 0..full.len() {
        prompt.append(render_message(idx, &full, thinking, drop_thinking, effort, v)?);
    }
    Ok(prompt)
}

/// V4.1 `process_image_messages`: image blocks become placeholders; content
/// lists become `content_blocks` with their text joined into `content`.
/// Messages with their image URLs.
type WithImages = (Vec<Map<String, Value>>, Vec<String>);

fn process_image_messages(messages: Vec<Map<String, Value>>) -> Result<WithImages, String> {
    fn blocks(items: Vec<Value>, images: &mut Vec<String>) -> Result<Vec<Value>, String> {
        let mut out = Vec::new();
        for mut block in items {
            let kind = block.get("type").and_then(Value::as_str).unwrap_or("").to_owned();
            match kind.as_str() {
                "image_url" => {
                    // The block is dropped here, so its URL (as large as the image, for a
                    // data URL) moves into `images` instead of being copied.
                    let url = match block["image_url"].take() {
                        Value::String(url) => url,
                        mut other => match other.get_mut("url") {
                            Some(Value::String(url)) => std::mem::take(url),
                            _ => String::new(),
                        },
                    };
                    if url.is_empty() {
                        return Err("Image block does not contain a valid source".into());
                    }
                    images.push(url);
                    out.push(json!({"type": "text", "text": IMAGE_PLACEHOLDER}));
                }
                "tool_result" if block.get("content").is_some_and(Value::is_array) => {
                    let content = block["content"].take();
                    let Value::Array(content) = content else { unreachable!() };
                    block["content"] = Value::Array(blocks(content, images)?);
                    out.push(block);
                }
                "text" => {
                    let text = block.get("text").and_then(Value::as_str).unwrap_or("");
                    if text.contains(IMAGE_PLACEHOLDER) {
                        return Err("Text block contains the image placeholder; images should be separate content blocks.".into());
                    }
                    out.push(block);
                }
                _ => out.push(block),
            }
        }
        Ok(out)
    }
    let mut images = Vec::new();
    let mut processed = Vec::new();
    for mut msg in messages {
        validate_no_image_token(&msg)?;
        if msg.get("content").is_some_and(Value::is_array) && !msg.contains_key("content_blocks") {
            let content = msg.remove("content").expect("checked");
            msg.insert("content_blocks".into(), content);
        }
        if truthy(msg.get("content_blocks")) {
            let items = match msg.remove("content_blocks") {
                Some(Value::Array(items)) => items,
                Some(other) => vec![other],
                None => Vec::new(),
            };
            let items = blocks(items, &mut images)?;
            if !msg.get("content").is_some_and(Value::is_string) {
                let texts: Vec<String> = items
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                    .map(|b| b.get("text").and_then(Value::as_str).unwrap_or("").to_owned())
                    .collect();
                msg.insert("content".into(), texts.join("\n\n").into());
            }
            msg.insert("content_blocks".into(), Value::Array(items));
        }
        processed.push(msg);
    }
    Ok((processed, images))
}

/// `_validate_no_image_sp_tokens`: no image placeholder in textual fields.
fn validate_no_image_token(msg: &Map<String, Value>) -> Result<(), String> {
    for key in ["content", "reasoning_content"] {
        if msg.get(key).and_then(Value::as_str).is_some_and(|text| text.contains(IMAGE_PLACEHOLDER)) {
            return Err(format!("Message {key} contains the image special token {IMAGE_PLACEHOLDER}"));
        }
    }
    Ok(())
}

/// `ChatCompletionMessage*Param.model_dump()` plus SGLang's in-place fixes:
/// `normalize_assistant_tool_call_arguments(strict=True)` and null content as "".
fn message_dump(message: &Value) -> Result<Map<String, Value>, String> {
    let Value::Object(fields) = message else {
        return Err("each message must be an object".into());
    };
    let r = fields
        .get("role")
        .and_then(Value::as_str)
        .ok_or("message role must be a string")?
        .to_lowercase();
    let mut out = Map::new();
    out.insert("role".into(), r.clone().into());
    out.insert("content".into(), fields.get("content").cloned().unwrap_or(Value::Null));
    if r != "user" {
        for key in ["tool_call_id", "name", "phase", "reasoning_content"] {
            out.insert(key.into(), fields.get(key).cloned().unwrap_or(Value::Null));
        }
        let calls = match fields.get("tool_calls") {
            Some(Value::Array(calls)) => {
                let mut dumped = Vec::new();
                for call in calls {
                    let mut arguments = call["function"].get("arguments").cloned().unwrap_or(Value::Null);
                    if r == "assistant" {
                        if let Value::String(text) = &arguments {
                            arguments = serde_json::from_str::<Value>(text)
                                .map_err(|_| "Assistant tool call function.arguments must be valid JSON.".to_owned())?;
                            if !arguments.is_object() {
                                return Err("Assistant tool call function.arguments must be a JSON object.".into());
                            }
                        }
                    }
                    dumped.push(json!({
                        "id": call.get("id").cloned().unwrap_or(Value::Null),
                        "index": call.get("index").cloned().unwrap_or(Value::Null),
                        "type": "function",
                        "function": {"name": call["function"].get("name").cloned().unwrap_or(Value::Null), "arguments": arguments},
                    }));
                }
                Value::Array(dumped)
            }
            _ => Value::Null,
        };
        out.insert("tool_calls".into(), calls);
        let tools = match fields.get("tools") {
            Some(Value::Array(tools)) => Value::Array(normalize_tools(tools)?),
            _ => Value::Null,
        };
        out.insert("tools".into(), tools);
    }
    if out["content"].is_null() {
        out.insert("content".into(), "".into());
    }
    Ok(out)
}

/// `chat_encoding.dsv41_tool_payload`: the fields the client sent, the
/// function's in OpenAI order (`name`, `description`, `parameters`, then the rest).
fn v41_tool_payload(tool: &Value) -> Result<Value, String> {
    let sent = tool["function"].as_object().cloned().unwrap_or_default();
    let dumped = function_dump(tool)?;
    let mut function = Map::new();
    for key in ["name", "description", "parameters", "strict", "defer_loading"] {
        let was_sent = sent.get(key).is_some_and(|v| !v.is_null())
            || (key == "defer_loading" && tool.get("defer_loading").is_some_and(|v| !v.is_null()));
        if let Some(value) = dumped.get(key).filter(|value| was_sent && !value.is_null()) {
            function.insert(key.into(), value.clone());
        }
    }
    Ok(json!({"function": function}))
}

/// A request's reasoning effort after pydantic: a tier name or a float.
fn request_effort(value: &Value) -> Result<Option<Value>, String> {
    const TIERS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
    match value {
        Value::Null => Ok(None),
        Value::Bool(_) => Err("reasoning_effort must not be a boolean".into()),
        Value::String(tier) if TIERS.contains(&tier.as_str()) => Ok(Some(value.clone())),
        Value::String(text) => text
            .trim()
            .parse::<f64>()
            .map(|f| Some(json!(f)))
            .map_err(|_| format!("invalid reasoning effort: {text:?}")),
        Value::Number(n) => Ok(Some(json!(n.as_f64().unwrap_or(0.0)))),
        _ => Err(format!("invalid reasoning effort: {value}")),
    }
}

/// Python's `round` (ties to even) of a non-negative value.
fn round_half_even(x: f64) -> f64 {
    let floor = x.floor();
    let diff = x - floor;
    if diff > 0.5 || (diff == 0.5 && floor % 2.0 != 0.0) {
        floor + 1.0
    } else {
        floor
    }
}

/// `_resolve_dsv41_reasoning_effort` (`parse_dsv41_reasoning_effort`, default "high").
fn v41_effort(value: Option<&Value>) -> Effort {
    match value {
        Some(Value::String(tier)) if V41_EFFORTS.iter().any(|(name, _)| name == tier) => Effort::V41Tier(tier.clone()),
        Some(Value::Number(n)) => match n.as_f64() {
            Some(f) if n.is_f64() && (0.0..=0.99).contains(&f) => {
                Effort::V41Budget((round_half_even(f * 100.0) as u32).max(1))
            }
            Some(_) if !n.is_f64() => match n.as_u64() {
                Some(i) if (1..=100).contains(&i) => Effort::V41Budget(i as u32),
                _ => Effort::V41Tier("high".into()),
            },
            _ => Effort::V41Tier("high".into()),
        },
        _ => Effort::V41Tier("high".into()),
    }
}

/// Render a chat request body (SGLang 0.5.22 `serving_chat.py`, the
/// `chat_encoding_spec` branch of `_apply_jinja_template`).
pub(crate) fn render(
    v: Variant,
    request: &Value,
    defaults: &HashMap<String, Value>,
    image_token: Option<&str>,
) -> Result<Rendered, String> {
    // `normalize_reasoning_inputs` and `_convert_to_internal_request`.
    let mut kwargs: Map<String, Value> = match &request["chat_template_kwargs"] {
        Value::Null => Map::new(),
        Value::Object(kwargs) => kwargs.clone(),
        _ => return Err("chat_template_kwargs must be an object".into()),
    };
    let mut effort = request_effort(&super::request_reasoning::requested_effort(request).cloned().unwrap_or(Value::Null))?;
    let thinking_from_effort = match (&effort, super::request_reasoning::requested_thinking(request)) {
        (Some(e), _) => Some(e != "none"),
        (None, t) => t,
    };
    if let Some(thinking) = thinking_from_effort {
        kwargs.entry("thinking").or_insert(thinking.into());
        kwargs.entry("enable_thinking").or_insert(thinking.into());
    }
    // Assigning `request.reasoning_effort` re-validates it (ints become floats).
    if let Some(kwarg_effort) = kwargs.remove("reasoning_effort").filter(|e| !e.is_null()) {
        effort = request_effort(&kwarg_effort)?;
    }
    // `_process_messages`: the server defaults fill the kwargs.
    for (key, value) in defaults {
        kwargs.entry(key.clone()).or_insert_with(|| value.clone());
    }
    if effort.is_none() {
        if let Some(default_effort) = kwargs.get("reasoning_effort").filter(|e| !e.is_null()) {
            effort = request_effort(default_effort)?;
        }
    }
    let thinking = truthy(kwargs.get("thinking"));

    let Some(Value::Array(raw_messages)) = request.get("messages") else {
        return Err("messages must be an array".into());
    };
    if raw_messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    let mut messages: Vec<Map<String, Value>> = raw_messages.iter().map(message_dump).collect::<Result<_, _>>()?;
    if !v.v41 {
        // `process_content_for_template_format(msg, "string")`.
        for msg in &mut messages {
            if let Some(Value::Array(parts)) = msg.get("content") {
                let texts: Vec<String> = parts
                    .iter()
                    .filter(|p| matches!(p.get("type").and_then(Value::as_str), Some("text" | "input_text")))
                    .map(|p| p.get("text").map_or(String::new(), |t| py_str(Some(t))))
                    .collect();
                msg.insert("content".into(), texts.join(" ").into());
            }
        }
    }

    // `_handle_last_assistant_message`.
    let continuing = match request.get("continue_final_message") {
        Some(value) if !value.is_null() => pydantic_bool(value)?,
        _ => false,
    };
    let mut prefix = String::new();
    let last_assistant_text = messages
        .last()
        .filter(|m| role(m) == "assistant")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    let json_object = request
        .get("response_format")
        .and_then(|f| f.get("type"))
        .and_then(Value::as_str)
        == Some("json_object");
    if let Some(content) = last_assistant_text {
        if continuing {
            if json_object {
                return Err("response_format json_object should not be used with prefix".into());
            }
            messages.pop();
            prefix = content;
        } else {
            let mut user = Map::new();
            user.insert("role".into(), "user".into());
            user.insert("content".into(), content.into());
            *messages.last_mut().expect("non-empty") = user;
        }
    }
    if messages.is_empty() {
        return Err("no messages to render".into());
    }

    // `_process_messages`: tools reach the prompt unless tool_choice is "none".
    let request_tools: Vec<Value> = request["tools"].as_array().cloned().unwrap_or_default();
    let choice = &request["tool_choice"];
    let tools_active = !request_tools.is_empty()
        && choice != "none"
        && match choice {
            Value::Object(_) => request_tools
                .iter()
                .any(|t| t["function"]["name"] == choice["function"]["name"]),
            _ => true,
        };
    // A json_schema response_format puts its schema in the leading system
    // message (the encoder's `response_format_template`), as the Pro
    // reference (SGLang 297e54fd, deepseek-recipe) does; 0.5.22 leaves it out.
    // json_object does too: V4 with its own instruction text, V4.1 with
    // `{"type": "json_object"}` in the schema template.
    let response_schema = match request.get("response_format") {
        Some(format) if format.get("type").and_then(Value::as_str) == Some("json_schema") => {
            format.get("json_schema").and_then(|j| j.get("schema")).filter(|s| !s.is_null()).cloned()
        }
        _ if json_object => Some(json_object_format()),
        _ => None,
    };
    if role(&messages[0]) != "system" && (tools_active || response_schema.is_some() || !v.v41) {
        let mut system = Map::new();
        system.insert("role".into(), "system".into());
        system.insert("content".into(), "".into());
        messages.insert(0, system);
    }
    if tools_active {
        let dumps = if v.v41 {
            request_tools.iter().map(v41_tool_payload).collect::<Result<Vec<_>, _>>()?
        } else {
            let mut tools = request_tools.clone();
            for tool in &mut tools {
                if let Some(parameters) = tool.get_mut("function").and_then(|f| f.get_mut("parameters")) {
                    normalize_json_schema_types(parameters);
                }
            }
            normalize_tools(&tools)?
        };
        messages[0].insert("tools".into(), Value::Array(dumps));
    }
    if let Some(schema) = response_schema {
        messages[0].insert("response_format".into(), schema);
    }
    if let Some(task) = request.get("task").filter(|t| !t.is_null()) {
        let idx = find_last_user_index(&messages, &v);
        if idx < 0 {
            return Err("`task` requires at least one message with role='user' or 'developer'.".into());
        }
        messages[idx as usize].insert("task".into(), task.clone());
    }

    let (prompt, images) = if v.v41 {
        let effort = v41_effort(effort.as_ref());
        let (mut prompt, images) = encode_v41(messages, thinking, &effort, &v)?;
        if !images.is_empty() {
            let token = image_token.ok_or("image input is not supported for this model")?;
            prompt = prompt.replace_control(IMAGE_PLACEHOLDER, token);
        }
        (prompt, images)
    } else {
        let tier = effort
            .as_ref()
            .and_then(Value::as_str)
            .filter(|tier| v.profile.prompt(tier).is_some())
            .map(str::to_owned);
        // V4 has no image input (nor the image token): a placeholder
        // spelling in content is text.
        let prompt = encode_messages(messages, thinking, &Effort::V4(tier), &v)?.without_control(IMAGE_PLACEHOLDER);
        (prompt, Vec::new())
    };
    Ok(Rendered {
        prompt,
        prefix,
        thinking,
        images,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The golden cases DeepSeek ships with the V4.1 encoder
    /// (`encoding/tests/test_{input,output}_N` of the HF release), rendered at
    /// the encoder level as its `encode_case(case, thinking_mode="chat")` does.
    /// The checkpoint directory comes from `IG_PARITY_DEEPSEEK_V41_DIR`; the
    /// test is skipped when that is unset or holds no `encoding/tests`.
    #[test]
    fn v41_official_golden_cases() {
        let Ok(dir) = std::env::var("IG_PARITY_DEEPSEEK_V41_DIR") else {
            eprintln!("SKIP: IG_PARITY_DEEPSEEK_V41_DIR is unset");
            return;
        };
        let tests = std::path::Path::new(&dir).join("encoding/tests");
        if !tests.is_dir() {
            eprintln!("SKIP: no {}", tests.display());
            return;
        }
        let v = Variant {
            v41: true,
            profile: EffortProfile::Preview,
        };
        let tokenizer = crate::HfTokenizer::from_dir(&dir).expect("tokenizer loads");
        let mut failures = Vec::new();
        let mut total = 0;
        for i in 1.. {
            let Ok(input) = std::fs::read_to_string(tests.join(format!("test_input_{i}.json"))) else {
                break;
            };
            let want = std::fs::read_to_string(tests.join(format!("test_output_{i}.txt"))).expect("golden output");
            total += 1;
            // `load_cases`: a message list, a case object, or a list of cases.
            let data: Value = serde_json::from_str(&input).expect("JSON case");
            let case = match &data {
                Value::Array(items) if items.first().is_some_and(|m| m.get("role").is_some()) => {
                    json!({"messages": data})
                }
                Value::Array(items) => items[0].clone(),
                other => other.clone(),
            };
            let mut messages: Vec<Map<String, Value>> = case["messages"]
                .as_array()
                .expect("messages")
                .iter()
                .map(|m| m.as_object().cloned().expect("message object"))
                .collect();
            if let Some(tools) = case.get("tools") {
                messages[0].insert("tools".into(), tools.clone());
            }
            let thinking = case["thinking_mode"].as_str().unwrap_or("chat") == "thinking";
            let effort = match &case["reasoning_effort"] {
                Value::String(tier) => Effort::V41Tier(tier.clone()),
                Value::Number(n) => Effort::V41Budget(n.as_u64().expect("integer budget") as u32),
                _ => Effort::V41Tier("high".into()),
            };
            match encode_v41(messages, thinking, &effort, &v) {
                // Their tokens are unchanged by `tokenize_prompt`, as on the
                // -1214 encoder: no special-token spelling outside the template's.
                Ok((prompt, _)) if prompt.text == want => {
                    let split = super::super::tokenize_controlled(&tokenizer, &prompt).expect("tokenizes");
                    let whole = tokenizer.encode(&prompt.text, false).expect("tokenizes");
                    if split != whole {
                        failures.push(format!("case {i}: tokens differ from the whole-text encode"));
                    }
                }
                Ok((prompt, _)) => {
                    let got = prompt.text;
                    let at = got.chars().zip(want.chars()).position(|(a, b)| a != b).unwrap_or(0);
                    let tail = |s: &str| s.chars().skip(at.saturating_sub(30)).take(90).collect::<String>();
                    failures.push(format!("case {i} at char {at}:\n    got  {:?}\n    want {:?}", tail(&got), tail(&want)));
                }
                Err(error) => failures.push(format!("case {i}: {error}")),
            }
        }
        eprintln!("V4.1 official goldens: {} of {total} match", total - failures.len());
        for failure in &failures {
            eprintln!("  MISMATCH {failure}");
        }
        assert!(total > 0 && failures.is_empty());
    }
}

#[cfg(test)]
mod official_1214_tests {
    use super::*;
    use sha2::{Digest, Sha256};

    /// The fixtures' digest of token ids: SHA-256 of the little-endian u32s.
    fn ids_sha256(ids: &[u32]) -> String {
        let mut hasher = Sha256::new();
        for id in ids {
            hasher.update(id.to_le_bytes());
        }
        hasher.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The `encode_messages` calls of the -1214 encoder's `test_encoding.py`
    /// (`gen_encoder_official_v41_1214.py`): prompt text and `tokenize_prompt`
    /// ids, or a rejection. Needs the tokenizer under
    /// `IG_PARITY_DEEPSEEK_V41_DIR`; skipped when that is unset. The encoder's
    /// own effort check is left out: the serving layer resolves the effort
    /// before the encoder sees it.
    #[test]
    fn v41_1214_test_encoding_calls() {
        let Ok(dir) = std::env::var("IG_PARITY_DEEPSEEK_V41_DIR") else {
            eprintln!("SKIP: IG_PARITY_DEEPSEEK_V41_DIR is unset");
            return;
        };
        let tokenizer = crate::HfTokenizer::from_dir(&dir).expect("tokenizer loads");
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/parity/fixtures/encoder_official_deepseek_v41_1214.json");
        let fixture: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("JSON");
        let v = Variant { v41: true, profile: EffortProfile::Preview };
        let (mut checked, mut failures) = (0, Vec::new());
        for case in fixture["cases"].as_array().expect("cases") {
            let name = case["name"].as_str().unwrap();
            if case["error"].as_str().is_some_and(|e| e.contains("reasoning effort")) {
                continue;
            }
            checked += 1;
            let messages: Vec<Map<String, Value>> =
                case["messages"].as_array().unwrap().iter().map(|m| m.as_object().cloned().unwrap()).collect();
            let effort = match &case["reasoning_effort"] {
                Value::String(tier) => Effort::V41Tier(tier.clone()),
                Value::Number(n) => Effort::V41Budget(n.as_u64().unwrap() as u32),
                _ => Effort::V41Tier("high".into()),
            };
            let thinking = case["thinking"].as_bool().unwrap();
            match (encode_v41(messages, thinking, &effort, &v), case.get("error")) {
                (Err(_), Some(_)) => {}
                (Ok(_), Some(error)) => failures.push(format!("{name}: the encoder rejects it ({error})")),
                (Err(error), None) => failures.push(format!("{name}: {error}")),
                (Ok((prompt, _)), None) => {
                    let ids = super::super::tokenize_controlled(&tokenizer, &prompt).expect("tokenizes");
                    if prompt.text != case["prompt"].as_str().unwrap() {
                        failures.push(format!("{name}: text\n    got  {:?}\n    want {:?}", prompt.text, case["prompt"]));
                    } else if ids.len() as u64 != case["token_count"].as_u64().unwrap()
                        || ids_sha256(&ids) != case["token_sha256"].as_str().unwrap()
                    {
                        failures.push(format!("{name}: token ids differ"));
                    }
                }
            }
        }
        eprintln!("V4.1-1214 test_encoding calls: {} of {checked} match", checked - failures.len());
        for failure in &failures {
            eprintln!("  MISMATCH {failure}");
        }
        assert!(checked > 0 && failures.is_empty());
    }
}

#[cfg(test)]
mod image_move_tests {
    use super::*;

    fn cases() -> Vec<Value> {
        vec![
            json!({"messages": [{"role": "user", "content": [
                {"type": "text", "text": "a"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "image_url", "image_url": "data:image/png;base64,BBBB"},
                {"type": "text", "text": "b"},
            ]}]}),
            json!({"messages": [
                {"role": "user", "content": "look"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": [
                    {"type": "text", "text": "r"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,CCCC"}},
                ]},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,DDDD"}}]},
            ]}),
            json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]}),
            json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": 5}}]}]}),
            json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "x <\u{ff5c}deepseek_image\u{ff5c}> y"}]}]}),
        ]
    }

    fn rendered() -> String {
        let v = Variant { v41: true, profile: EffortProfile::Preview };
        let mut out = String::new();
        for request in cases() {
            let line = match render(v, &request, &HashMap::new(), Some("<img>")) {
                Ok(r) => format!("ok {} | {} | {} | {}", r.prompt.text, r.prefix, r.thinking, r.images.join(" ")),
                Err(e) => format!("err {e}"),
            };
            out.push_str(&line);
            out.push('\n');
        }
        out
    }

    /// Image URLs move out of their blocks instead of being cloned; prompts,
    /// URLs and errors are those of the cloning code, byte for byte (GOLDEN
    /// was printed by it).
    #[test]
    fn v41_rendering_with_images_is_unchanged() {
        let got = rendered();
        if std::env::var_os("IG_PRINT_GOLDEN").is_some() {
            println!("GOLDEN-BEGIN\n{got}GOLDEN-END");
        }
        assert_eq!(got, GOLDEN);
    }

    const GOLDEN: &str = "\
        ok <\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}User\u{ff5c}>a\n\
        \n\
        <img>\n\
        \n\
        <img>\n\
        \n\
        b<\u{ff5c}Assistant\u{ff5c}></think> |  | false | data:image/png;base64,AAAA data:image/png;base64,BBBB\n\
        ok <\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}User\u{ff5c}>look<\u{ff5c}Assistant\u{ff5c}></think>\n\
        \n\
        <\u{ff5c}DSML\u{ff5c} calls>\n\
        <\u{ff5c}DSML\u{ff5c} invoke name=\"f\">\n\
        \n\
        </\u{ff5c}DSML\u{ff5c} invoke>\n\
        </\u{ff5c}DSML\u{ff5c} calls><\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}><\u{ff5c}User\u{ff5c}><tool_result>r\n\
        \n\
        <img></tool_result>\n\
        \n\
        <img><\u{ff5c}Assistant\u{ff5c}></think> |  | false | data:image/jpeg;base64,CCCC data:image/png;base64,DDDD\n\
        err Image block does not contain a valid source\n\
        err Image block does not contain a valid source\n\
        err Text block contains the image placeholder; images should be separate content blocks.\n\
    ";
}
