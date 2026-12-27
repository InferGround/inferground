//! Requests through the checkpoint's Jinja chat template, as SGLang's
//! `serving_chat.py` (`_process_messages`, `_apply_jinja_template`) prepares
//! the template context.
//!
//! Ported from sgl-project/sglang `rust/sglang-processor/src/render/models/glm53.rs`
//! at commit 297e54fd105e974cdf401e5b4d20253a22c16f90 (Apache-2.0), which mirrors
//! the Python path for the checkpoints SGLang ships a Rust renderer for. Changes:
//! rendered with this crate's HF-compatible minijinja environment instead of
//! Dynamo's, text parts are left for the template to join, and media parts
//! are rejected (the text-only path).

use std::collections::HashMap;

use serde_json::{json, Map, Value};

use super::pydantic::{continues_final_message, engine_message, normalize_tools, split_continuation};
use super::request_reasoning::{requested_effort, requested_thinking};
use crate::jinja::JinjaTemplate;
use crate::tokenizer::TokenizerConfig;

/// Which SGLang's request handling the Jinja path follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flavor {
    /// SGLang 0.5.22 / 297e54fd (GLM).
    Sglang,
    /// SGLang 74c6c8e on Hy4 (parsers `hunyuan`, reasoning config
    /// `hunyuan_effort`): tool schemas keep the client's key order, the
    /// effort is normalized for the template, image parts render as the
    /// template's own image tokens, and unknown roles are rejected.
    Hy4,
    /// SGLang 0.5.23 (the `mimo` parsers' reference): tool schemas keep the
    /// client's key order as on Hy4, but the tool's own `defer_loading` stays
    /// in the dump; unknown roles are rejected.
    Sglang523,
}

/// `apply_chat_template` arguments SGLang passes itself.
const RESERVED_KWARGS: &[&str] = &[
    "add_generation_prompt",
    "chat_template",
    "continue_final_message",
    "conversation",
    "messages",
    "return_assistant_tokens_mask",
    "return_dict",
    "tokenize",
    "tools",
];

/// `template_detection._is_glm53`: GLM-4.5's prompt and tool-call format with a
/// `Reasoning Effort:` header in place of the `enable_thinking` toggle; SGLang
/// treats it as always reasoning.
pub(crate) fn is_effort_header_template(template: &str) -> bool {
    [
        "[gMASK]<sop>",
        "Reasoning Effort:",
        "<tool_call>",
        "<arg_key>",
        "<arg_value>",
    ]
    .iter()
    .all(|text| template.contains(text))
        && !template.contains("enable_thinking")
}

/// The rendered template text and the `continue_final_message` prefix, which
/// SGLang tokenizes separately, for a model without an image token.
#[cfg(test)]
pub(crate) fn render(
    template: &JinjaTemplate,
    config: &TokenizerConfig,
    request: &Value,
    defaults: &HashMap<String, Value>,
    flavor: Flavor,
) -> Result<(String, String, Vec<String>), String> {
    render_with_images(template, config, request, defaults, flavor, false)
}

/// The rendered template text and the `continue_final_message` prefix for a
/// model that may take images: with `allow_images` (the model has an image
/// token), image parts reach the template as `{"type": "image"}` and their URLs
/// are returned in message order, as for Hy4. Hy4 takes them whatever
/// `allow_images` says.
pub(crate) fn render_with_images(
    template: &JinjaTemplate,
    config: &TokenizerConfig,
    request: &Value,
    defaults: &HashMap<String, Value>,
    flavor: Flavor,
    allow_images: bool,
) -> Result<(String, String, Vec<String>), String> {
    let mut args = template_args(request, defaults)?;
    if flavor == Flavor::Hy4 {
        args.insert("reasoning_effort".into(), hunyuan_effort(request, defaults)?.into());
    }
    let tools = template_tools(request, flavor)?;
    let Some(Value::Array(messages)) = request.get("messages").cloned() else {
        return Err("messages must be an array".into());
    };
    let mut images = Vec::new();
    let mut messages = messages
        .into_iter()
        .map(|message| template_message(message, flavor, allow_images, &mut images))
        .collect::<Result<Vec<_>, _>>()?;
    let prefix = split_continuation(&mut messages, continues_final_message(request)?);
    if messages.is_empty() {
        return Err("no messages to render".into());
    }
    let mut context = Map::new();
    // `render_jinja_template` passes the tokenizer's special tokens.
    for (key, value) in [
        ("bos_token", &config.bos_token),
        ("eos_token", &config.eos_token),
        ("pad_token", &config.pad_token),
    ] {
        if let Some(value) = value {
            context.insert(key.into(), value.clone().into());
        }
    }
    for (key, value) in args {
        context.insert(key, value);
    }
    context.insert("messages".into(), Value::Array(messages));
    context.insert("tools".into(), tools.map_or(Value::Null, Value::Array));
    context.insert("add_generation_prompt".into(), true.into());
    let prompt = template
        .render(minijinja::Value::from_serialize(Value::Object(context)))
        .map_err(|error| format!("chat template error: {error:#}"))?;
    Ok((prompt, prefix, images))
}

/// SGLang 74c6c8e `normalize_hunyuan_reasoning_effort`: the request's effort,
/// else the kwargs' (the server defaults fill the kwargs first), mapped onto
/// the template's levels. The template itself accepts only `no_think` and
/// `high`, so `minimal` and `low` (mapped to `low`) fail in the template.
pub(crate) fn hunyuan_effort(request: &Value, defaults: &HashMap<String, Value>) -> Result<&'static str, String> {
    let kwargs = &request["chat_template_kwargs"];
    let effort = requested_effort(request)
        .or_else(|| kwargs.get("reasoning_effort").filter(|e| !e.is_null()))
        .or_else(|| defaults.get("reasoning_effort").filter(|e| !e.is_null()));
    let Some(effort) = effort else { return Ok("high") };
    match effort.as_str() {
        Some("none" | "no_think") => Ok("no_think"),
        Some("minimal" | "low") => Ok("low"),
        Some("medium" | "high" | "xhigh" | "max") => Ok("high"),
        _ => Err("Hunyuan reasoning_effort must be one of none, minimal, low, medium, high, xhigh, or max".into()),
    }
}

/// The kwargs SGLang renders with: the request's, over its effort, filled in
/// by the server's defaults.
pub(crate) fn template_args(
    request: &Value,
    defaults: &HashMap<String, Value>,
) -> Result<HashMap<String, Value>, String> {
    let mut kwargs: HashMap<String, Value> = match &request["chat_template_kwargs"] {
        Value::Null => HashMap::new(),
        Value::Object(kwargs) => kwargs.clone().into_iter().collect(),
        _ => return Err("chat_template_kwargs must be an object".into()),
    };
    // `normalize_reasoning_inputs`.
    if let Some(thinking) = requested_thinking(request) {
        kwargs.entry("thinking".into()).or_insert(thinking.into());
        kwargs
            .entry("enable_thinking".into())
            .or_insert(thinking.into());
    }
    // `_convert_to_internal_request`: the kwargs effort replaces the request's.
    let effort = kwargs
        .remove("reasoning_effort")
        .filter(|effort| !effort.is_null())
        .or_else(|| requested_effort(request).cloned());
    for (key, value) in defaults {
        kwargs.entry(key.clone()).or_insert_with(|| value.clone());
    }
    if let Some(key) = RESERVED_KWARGS.iter().find(|key| kwargs.contains_key(**key)) {
        return Err(format!("chat_template_kwargs.{key} is not allowed"));
    }
    if !valid_documents(kwargs.get("documents").unwrap_or(&Value::Null)) {
        return Err("chat_template_kwargs.documents must iterate as objects".into());
    }
    let effort = effort.or_else(|| {
        kwargs
            .get("reasoning_effort")
            .filter(|effort| !effort.is_null())
            .cloned()
    });
    let mut args: HashMap<String, Value> = effort
        .map(|effort| ("reasoning_effort".to_owned(), effort))
        .into_iter()
        .collect();
    args.extend(kwargs);
    Ok(args)
}

/// `_process_messages`: the request tools, pydantic-dumped; only the named
/// tool for a named `tool_choice`, and none for `"none"`.
fn template_tools(request: &Value, flavor: Flavor) -> Result<Option<Vec<Value>>, String> {
    let choice = &request["tool_choice"];
    let Some(tools) = request["tools"].as_array().filter(|tools| !tools.is_empty()) else {
        return Ok(None);
    };
    if choice == "none" {
        return Ok(None);
    }
    let mut tools = match flavor {
        Flavor::Sglang => normalize_tools(tools)?,
        Flavor::Hy4 => hy4_tools(tools, false)?,
        Flavor::Sglang523 => hy4_tools(tools, true)?,
    };
    if choice.is_object() {
        tools.retain(|tool| tool["function"]["name"] == choice["function"]["name"]);
    }
    Ok((!tools.is_empty()).then_some(tools))
}

/// The message SGLang's Jinja path hands the template: the pydantic dump
/// without null fields, string tool arguments parsed, and the content parts
/// `process_content_for_template_format` keeps.
fn template_message(
    message: Value,
    flavor: Flavor,
    allow_images: bool,
    images: &mut Vec<String>,
) -> Result<Value, String> {
    if matches!(flavor, Flavor::Hy4 | Flavor::Sglang523) {
        let role = message["role"].as_str().unwrap_or_default().to_lowercase();
        if !HY4_ROLES.contains(&role.as_str()) {
            return Err(format!(
                "'role' must be one of 'user', 'system', 'assistant', 'tool', 'function', 'developer', 'latest_reminder', 'root' (case-insensitive), got {:?}",
                message["role"]
            ));
        }
    }
    let mut message = engine_message(message);
    if let Some(fields) = message.as_object_mut() {
        fields.remove("tools");
    }
    if message["role"] == "assistant" {
        parse_tool_arguments(&mut message)?;
    }
    // The content is taken out of the message (it is replaced below in every case), so
    // an image URL moves into `images` instead of being copied: a data URL is as large
    // as the image.
    if let Some(Value::Array(parts)) = message.get_mut("content").filter(|c| c.is_array()).map(Value::take) {
        let parts = parts
            .into_iter()
            .filter(|part| !matches!(part["type"].as_str(), Some("thinking" | "reasoning")))
            .map(|mut part| match part["type"].as_str() {
                Some("text") => Ok(json!({"type": "text", "text": part["text"]})),
                Some("tool_reference") => Ok(json!({"type": "tool_reference", "name": part["name"]})),
                // `process_content_for_template_format` in the `openai` format.
                Some("image_url" | "input_image") if allow_images || flavor == Flavor::Hy4 => {
                    let url = match part["image_url"].take() {
                        Value::String(url) => Some(url),
                        mut other => match other.get_mut("url") {
                            Some(Value::String(url)) => Some(std::mem::take(url)),
                            _ => None,
                        },
                    };
                    images.push(url.ok_or("image_url needs a url")?);
                    Ok(json!({"type": "image"}))
                }
                _ => Err("image, video and audio input is not supported for this model".to_owned()),
            })
            .collect::<Result<Vec<_>, _>>()?;
        // `normalize_tool_content`: a tool result's text parts join with spaces.
        message["content"] = if message["role"] == "tool" && parts.iter().all(|p| p["type"] == "text") {
            let texts: Vec<_> = parts.iter().filter_map(|part| part["text"].as_str()).collect();
            texts.join(" ").into()
        } else {
            parts.into()
        };
    }
    Ok(message)
}

/// The roles SGLang 74c6c8e's (and 0.5.23's) request model accepts.
const HY4_ROLES: &[&str] = &["user", "system", "assistant", "tool", "function", "developer", "latest_reminder", "root"];

/// SGLang 74c6c8e `Tool.model_dump()`: the function's fields in the order the
/// client sent them, then the declared ones it left out (`description`,
/// `name`, `parameters`); `strict` and `defer_loading` only when set.
fn hy4_tools(tools: &[Value], keep_defer_loading: bool) -> Result<Vec<Value>, String> {
    let dumped = normalize_tools(tools)?;
    Ok(tools
        .iter()
        .zip(dumped)
        .map(|(tool, mut dump)| {
            let function = dump["function"].as_object().cloned().unwrap_or_default();
            let client = &tool["function"];
            let sent_strict = client.get("strict").is_some_and(|v| !v.is_null());
            let mut fields: Map<String, Value> = function
                .into_iter()
                .filter(|(key, _)| key != "strict" || sent_strict)
                .collect();
            let order: Vec<String> = client.as_object().map(|f| f.keys().cloned().collect()).unwrap_or_default();
            let mut ordered = Map::new();
            for key in order.iter().chain(fields.keys().cloned().collect::<Vec<_>>().iter()) {
                if let Some(value) = fields.remove(key) {
                    ordered.insert(key.clone(), value);
                }
            }
            dump["function"] = Value::Object(ordered);
            if dump["defer_loading"].is_null() && !keep_defer_loading {
                dump.as_object_mut().expect("object").remove("defer_loading");
            }
            dump
        })
        .collect())
}

/// `normalize_assistant_tool_call_arguments(strict=True)`: string arguments must
/// parse to a JSON object.
fn parse_tool_arguments(message: &mut Value) -> Result<(), String> {
    let calls = message.get_mut("tool_calls").and_then(Value::as_array_mut);
    for arguments in calls
        .into_iter()
        .flatten()
        .filter_map(|call| call.get_mut("function")?.get_mut("arguments"))
    {
        if let Some(text) = arguments.as_str() {
            *arguments = serde_json::from_str::<Value>(text)
                .ok()
                .filter(Value::is_object)
                .ok_or("assistant tool arguments must be a JSON object")?;
        }
    }
    Ok(())
}

/// `render_jinja_template`: `documents` must iterate as objects.
fn valid_documents(documents: &Value) -> bool {
    match documents {
        Value::Null => true,
        Value::Array(items) => items.iter().all(Value::is_object),
        Value::String(text) => text.is_empty(),
        Value::Object(fields) => fields.is_empty(),
        Value::Bool(_) | Value::Number(_) => false,
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;

    /// Renders each part as the template of an image model does: image parts
    /// as start + pad + end markers.
    const TEMPLATE: &str = "{%- for m in messages -%}[{{ m.role }}]\
        {%- if m.content is string -%}{{ m.content }}\
        {%- else -%}{%- for p in m.content -%}\
        {%- if p.type == 'image' -%}<s><pad><e>{%- else -%}{{ p.text }}{%- endif -%}\
        {%- endfor -%}{%- endif -%}{%- endfor -%}";

    fn request() -> Value {
        json!({"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "a"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "b"},
                {"type": "image_url", "image_url": "data:image/png;base64,BBBB"},
            ]},
        ]})
    }

    /// Models on the plain Jinja path (GLM) keep the refusal word for word.
    #[test]
    fn image_parts_are_refused_on_the_sglang_flavor() {
        let t = JinjaTemplate::new(TEMPLATE).unwrap();
        let err = render(&t, &TokenizerConfig::default(), &request(), &HashMap::new(), Flavor::Sglang).unwrap_err();
        assert_eq!(err, "image, video and audio input is not supported for this model");
    }

    /// Hy4: image parts reach the template as `{"type": "image"}` and their
    /// URLs follow message order, as the image preprocessor pairs them.
    #[test]
    fn hy4_image_parts_reach_the_template_and_urls_follow_message_order() {
        let t = JinjaTemplate::new(TEMPLATE).unwrap();
        let (prompt, prefix, images) =
            render(&t, &TokenizerConfig::default(), &request(), &HashMap::new(), Flavor::Hy4).unwrap();
        assert_eq!(prompt, "[user]a<s><pad><e>b<s><pad><e>");
        assert_eq!(prefix, "");
        assert_eq!(images, ["data:image/png;base64,AAAA", "data:image/png;base64,BBBB"]);
        let video = json!({"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}]});
        let err = render(&t, &TokenizerConfig::default(), &video, &HashMap::new(), Flavor::Hy4).unwrap_err();
        assert_eq!(err, "image, video and audio input is not supported for this model");
    }

    /// A Jinja model without an image token still refuses image parts, word for
    /// word, on either SGLang flavor.
    #[test]
    fn jinja_models_without_an_image_token_refuse_image_parts() {
        let t = JinjaTemplate::new(TEMPLATE).unwrap();
        for flavor in [Flavor::Sglang, Flavor::Sglang523] {
            let err = render_with_images(&t, &TokenizerConfig::default(), &request(), &HashMap::new(), flavor, false)
                .unwrap_err();
            assert_eq!(err, "image, video and audio input is not supported for this model");
        }
    }

    /// A Jinja model with an image token takes image parts as Hy4 does: the same
    /// prompt, URLs in message order, and video still refused.
    #[test]
    fn jinja_models_with_an_image_token_take_image_parts_as_hy4_does() {
        let t = JinjaTemplate::new(TEMPLATE).unwrap();
        let cfg = TokenizerConfig::default();
        let hy4 = render(&t, &cfg, &request(), &HashMap::new(), Flavor::Hy4).unwrap();
        for flavor in [Flavor::Sglang, Flavor::Sglang523] {
            let got = render_with_images(&t, &cfg, &request(), &HashMap::new(), flavor, true).unwrap();
            assert_eq!(got, hy4);
        }
        let video = json!({"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}]});
        let err = render_with_images(&t, &cfg, &video, &HashMap::new(), Flavor::Sglang, true).unwrap_err();
        assert_eq!(err, "image, video and audio input is not supported for this model");
    }
}

#[cfg(test)]
mod image_move_tests {
    use super::*;

    /// The whole message list as the template sees it.
    const DUMP: &str = "{{ messages | tojson }}";

    fn cases() -> Vec<(Flavor, Value)> {
        let hy4 = |messages: Value| (Flavor::Hy4, json!({"messages": messages}));
        vec![
            hy4(json!([{"role": "user", "content": [
                {"type": "text", "text": "a"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA", "detail": "high"}},
                {"type": "text", "text": "b"},
                {"type": "image_url", "image_url": "data:image/png;base64,BBBB"},
            ]}])),
            hy4(json!([
                {"role": "system", "content": "s"},
                {"role": "user", "content": [
                    {"type": "thinking", "thinking": "t"},
                    {"type": "input_image", "image_url": {"url": "data:image/jpeg;base64,CCCC"}},
                ]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/webp;base64,DDDD"}}, {"type": "text", "text": "and this"}]},
            ])),
            hy4(json!([{"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}]}])),
            hy4(json!([{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}])),
            hy4(json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": 5}}]}])),
            hy4(json!([{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "v"}}]}])),
            (Flavor::Hy4, json!({"continue_final_message": true, "add_generation_prompt": false, "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,EEEE"}}]},
                {"role": "assistant", "content": "partial"},
            ]})),
            (Flavor::Sglang, json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,FFFF"}}]}]})),
        ]
    }

    fn rendered() -> String {
        let t = JinjaTemplate::new(DUMP).unwrap();
        let mut out = String::new();
        for (flavor, request) in cases() {
            let line = match render(&t, &TokenizerConfig::default(), &request, &HashMap::new(), flavor) {
                Ok((prompt, prefix, images)) => format!("ok {prompt} | {prefix} | {}", images.join(" ")),
                Err(e) => format!("err {e}"),
            };
            out.push_str(&line);
            out.push('\n');
        }
        out
    }

    /// Image URLs move out of the request copy instead of being cloned; the
    /// rendered text, prefix, URLs and errors are those of the cloning code,
    /// byte for byte (GOLDEN was printed by it).
    #[test]
    fn rendering_with_images_is_unchanged() {
        let got = rendered();
        if std::env::var_os("IG_PRINT_GOLDEN").is_some() {
            println!("GOLDEN-BEGIN\n{got}GOLDEN-END");
        }
        assert_eq!(got, GOLDEN);
    }

    /// Hy4 renders the same with and without an image token, case by case
    /// (the server sets one only for models with an image processor).
    #[test]
    fn hy4_is_the_same_with_or_without_an_image_token() {
        let t = JinjaTemplate::new(DUMP).unwrap();
        for (flavor, request) in cases().into_iter().filter(|(f, _)| *f == Flavor::Hy4) {
            let cfg = TokenizerConfig::default();
            let plain = render(&t, &cfg, &request, &HashMap::new(), flavor);
            for allow in [false, true] {
                assert_eq!(render_with_images(&t, &cfg, &request, &HashMap::new(), flavor, allow), plain);
            }
        }
    }

    const GOLDEN: &str = "\
        ok [{\"content\": [{\"type\": \"text\", \"text\": \"a\"}, {\"type\": \"image\"}, {\"type\": \"text\", \"text\": \"b\"}, {\"type\": \"image\"}], \"role\": \"user\"}] |  | data:image/png;base64,AAAA data:image/png;base64,BBBB\n\
        ok [{\"content\": \"s\", \"role\": \"system\"}, {\"content\": [{\"type\": \"image\"}], \"role\": \"user\"}, {\"content\": \"ok\", \"role\": \"assistant\"}, {\"content\": [{\"type\": \"image\"}, {\"type\": \"text\", \"text\": \"and this\"}], \"role\": \"user\"}] |  | data:image/jpeg;base64,CCCC data:image/webp;base64,DDDD\n\
        ok [{\"tool_call_id\": \"c1\", \"content\": \"x y\", \"role\": \"tool\"}] |  | \n\
        err image_url needs a url\n\
        err image_url needs a url\n\
        err image, video and audio input is not supported for this model\n\
        ok [{\"content\": [{\"type\": \"image\"}], \"role\": \"user\"}] | partial | data:image/png;base64,EEEE\n\
        err image, video and audio input is not supported for this model\n\
    ";
}
