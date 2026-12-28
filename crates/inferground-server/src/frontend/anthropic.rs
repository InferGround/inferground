//! Anthropic `/v1/messages` (and `/v1/messages/count_tokens`), streaming and
//! non-streaming, with thinking and tool_use content blocks.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::Event as SseEvent;
use axum::response::{IntoResponse, Response};
use inferground_backend::{ModelBackend, Usage};
use openai_protocol::messages::{
    CreateMessageRequest, ImageSource, InputContent, InputContentBlock, Role, SystemContent, ThinkingConfig, ToolChoice,
    ToolResultContent, ToolResultContentBlock,
};
use serde_json::{json, Value};

use super::gen::{reject_status, FinishOut, Generation, Step};
use super::openai::{bad, build_params, next_or_gone, sse_from_task, ApiErr, Knobs, Shaped, Shaper};
use super::parse::{ParseCtx, ToolCallChunk};
use super::App;

pub(crate) fn anthropic_error(status: u16, message: impl Into<String>) -> Response {
    let kind = match status {
        400 => "invalid_request_error",
        401 => "authentication_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        _ => "api_error",
    };
    let code = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (code, axum::Json(json!({"type": "error", "error": {"type": kind, "message": message.into()}}))).into_response()
}

struct Prepared {
    /// The equivalent OpenAI chat request, rendered by the format layer.
    request: Value,
    tools: Vec<Value>,
    thinking: bool,
    /// tool_choice `any` or a named tool.
    forced: bool,
    /// Tool-call constraint (Anthropic requests carry no response_format).
    constraint: Option<super::Constraint>,
}

fn convert<B: ModelBackend>(app: &App<B>, req: &CreateMessageRequest) -> Result<Prepared, ApiErr> {
    let vision = app.backend.capabilities().vision;
    let mut msgs: Vec<Value> = Vec::new();
    match &req.system {
        None => {}
        Some(SystemContent::String(s)) => msgs.push(json!({"role": "system", "content": s})),
        Some(SystemContent::Blocks(b)) => {
            let text: Vec<&str> = b.iter().map(|t| t.text.as_str()).collect();
            msgs.push(json!({"role": "system", "content": text.join("\n")}));
        }
    }
    for m in &req.messages {
        let role = match m.role {
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        let blocks = match &m.content {
            InputContent::String(s) => {
                msgs.push(json!({"role": role, "content": s}));
                continue;
            }
            InputContent::Blocks(b) => b,
        };
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        // With images the content becomes OpenAI parts in block order, so the
        // chat format places each image placeholder where the image was.
        let mut parts: Vec<Value> = Vec::new();
        for b in blocks {
            match b {
                InputContentBlock::Text(t) => {
                    text.push_str(&t.text);
                    parts.push(json!({"type": "text", "text": t.text}));
                }
                InputContentBlock::Image(img) if vision => {
                    let url = match &img.source {
                        ImageSource::Base64 { media_type, data } => format!("data:{media_type};base64,{data}"),
                        ImageSource::Url { .. } => {
                            return Err(bad("image blocks must carry base64 data; URL sources are not fetched"));
                        }
                    };
                    parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                }
                InputContentBlock::Thinking(t) => reasoning.push_str(&t.thinking),
                InputContentBlock::RedactedThinking(_) => {}
                InputContentBlock::ToolUse(t) => calls.push(json!({"id": t.id, "type": "function",
                    "function": {"name": t.name, "arguments": t.input.to_string()}})),
                InputContentBlock::ToolResult(r) => {
                    let content = match &r.content {
                        None => String::new(),
                        Some(ToolResultContent::String(s)) => s.clone(),
                        Some(ToolResultContent::Blocks(bs)) => bs
                            .iter()
                            .filter_map(|x| match x {
                                ToolResultContentBlock::Text(t) => Some(t.text.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n"),
                    };
                    msgs.push(json!({"role": "tool", "content": content, "tool_call_id": r.tool_use_id}));
                }
                InputContentBlock::Image(_) | InputContentBlock::Document(_) if !vision => {
                    return Err(bad("this model does not accept image or document input"));
                }
                _ => {}
            }
        }
        let has_image = parts.iter().any(|p| p["type"] == "image_url");
        if !text.is_empty() || !calls.is_empty() || !reasoning.is_empty() || has_image {
            let content = if has_image { Value::Array(parts) } else { json!(text) };
            let mut v = json!({"role": role, "content": content});
            if !calls.is_empty() {
                v["tool_calls"] = Value::Array(calls);
            }
            if !reasoning.is_empty() {
                v["reasoning_content"] = json!(reasoning);
            }
            msgs.push(v);
        }
    }
    let tools_off = matches!(req.tool_choice, Some(ToolChoice::None));
    let tools: Vec<Value> = if tools_off {
        Vec::new()
    } else {
        req.tools
            .iter()
            .flatten()
            .filter_map(|t| {
                let v = serde_json::to_value(t).ok()?;
                Some(json!({"type": "function", "function": {
                    "name": v.get("name")?.clone(),
                    "description": v.get("description").cloned().unwrap_or(Value::Null),
                    "parameters": v.get("input_schema").cloned().unwrap_or(json!({"type": "object"})),
                }}))
            })
            .collect()
    };
    let thinking = matches!(req.thinking, Some(ThinkingConfig::Enabled { .. }));
    let (tool_choice, named, parallel) = match &req.tool_choice {
        None => (json!("auto"), None, true),
        Some(ToolChoice::Auto { disable_parallel_tool_use }) => (json!("auto"), None, !disable_parallel_tool_use.unwrap_or(false)),
        Some(ToolChoice::Any { disable_parallel_tool_use }) => (json!("required"), None, !disable_parallel_tool_use.unwrap_or(false)),
        Some(ToolChoice::Tool { name, disable_parallel_tool_use }) => {
            (json!({"type": "function", "function": {"name": name}}), Some(name.clone()), !disable_parallel_tool_use.unwrap_or(false))
        }
        Some(ToolChoice::None) => (json!("none"), None, true),
    };
    let forced = !tools.is_empty() && (named.is_some() || matches!(req.tool_choice, Some(ToolChoice::Any { .. })));
    // GLM templates read `enable_thinking`, the DeepSeek encoders `thinking`.
    let mut request = json!({"messages": msgs, "chat_template_kwargs": {"enable_thinking": thinking, "thinking": thinking}});
    hunyuan_thinking(app.profile.reasoning_parser.as_deref(), req.thinking.as_ref(), &mut request);
    mimo_thinking(app.profile.reasoning_parser.as_deref(), req.thinking.as_ref(), &mut request);
    if !tools.is_empty() {
        request["tools"] = Value::Array(tools.clone());
        request["tool_choice"] = tool_choice;
    }
    let constraint = super::openai::tool_constraint(app, &tools, forced, named.as_deref(), parallel, thinking)?;
    Ok(Prepared { request, tools, thinking, forced, constraint })
}

/// Hy4 (reasoning parser `hunyuan`): its template reads `reasoning_effort`,
/// not the `enable_thinking` / `thinking` kwargs. SGLang 74c6c8e's
/// `/v1/messages` (`apply_reasoning_enabled` with the `hunyuan_effort`
/// toggle) sets it to `high` for thinking enabled and `no_think` for
/// disabled, and leaves it unset without a `thinking` block (the template
/// default, `high`). Every other parser keeps the request as it is.
fn hunyuan_thinking(reasoning_parser: Option<&str>, thinking: Option<&ThinkingConfig>, request: &mut Value) {
    if reasoning_parser != Some("hunyuan") {
        return;
    }
    if let Some(thinking) = thinking {
        let effort = match thinking {
            ThinkingConfig::Enabled { .. } => "high",
            ThinkingConfig::Disabled => "no_think",
        };
        request["reasoning_effort"] = json!(effort);
    }
}

/// Tool calls assembled from streamed fragments, in call order.
#[derive(Default)]
struct Calls(Vec<ToolCallChunk>);

impl Calls {
    fn absorb(&mut self, chunks: Vec<ToolCallChunk>) {
        for c in chunks {
            match self.0.iter_mut().find(|x| x.index == c.index) {
                Some(x) => {
                    x.arguments.push_str(&c.arguments);
                    if x.name.is_none() {
                        x.name = c.name;
                        x.id = x.id.take().or(c.id);
                    }
                }
                None => self.0.push(c),
            }
        }
    }
}

fn usage_json(u: &Usage) -> Value {
    json!({"input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens,
           "cache_read_input_tokens": u.cached_tokens, "cache_creation_input_tokens": 0})
}

fn stop_reason(f: &FinishOut, tool_use: bool) -> (&'static str, Value) {
    match f {
        FinishOut::Stop(Some(Value::String(s))) => ("stop_sequence", json!(s)),
        FinishOut::Stop(_) if tool_use => ("tool_use", Value::Null),
        FinishOut::Length => ("max_tokens", Value::Null),
        _ => ("end_turn", Value::Null),
    }
}

fn tool_input(c: &ToolCallChunk) -> Value {
    serde_json::from_str(&c.arguments).unwrap_or_else(|_| json!({}))
}

pub(crate) async fn count_tokens<B: ModelBackend>(State(app): State<Arc<App<B>>>, body: Bytes) -> Response {
    let r: Result<Response, ApiErr> = (|| {
        let mut v: Value = serde_json::from_slice(&body).map_err(|e| bad(format!("invalid request body: {e}")))?;
        if v.get("max_tokens").is_none() {
            v["max_tokens"] = json!(1);
        }
        let req: CreateMessageRequest = serde_json::from_value(v).map_err(|e| bad(format!("invalid request body: {e}")))?;
        let p = convert(&app, &req)?;
        let n = app.format.codec.render_chat(&p.request).map_err(|e| bad(format!("chat template: {e:#}")))?.token_ids.len();
        Ok(axum::Json(json!({"input_tokens": n})).into_response())
    })();
    r.unwrap_or_else(|(s, m)| anthropic_error(s, m))
}

pub(crate) async fn messages<B: ModelBackend>(State(app): State<Arc<App<B>>>, body: Bytes) -> Response {
    let r = messages_inner(&app, body).await;
    app.metrics.request("messages", r.as_ref().map(|_| 200).unwrap_or_else(|e| e.0));
    r.unwrap_or_else(|(s, m)| app.retry_after(anthropic_error(s, m)))
}

async fn messages_inner<B: ModelBackend>(app: &Arc<App<B>>, body: Bytes) -> Result<Response, ApiErr> {
    app.admit_early()?;
    let mut req: CreateMessageRequest = serde_json::from_slice(&body).map_err(|e| bad(format!("invalid request body: {e}")))?;
    let mut p = convert(app, &req)?;
    let (_, rendered) = super::codec::render_chat_blocking(&app.format.codec, std::mem::take(&mut p.request)).await;
    let rendered = rendered.map_err(|e| bad(format!("chat template: {e:#}")))?;
    // The messages (in `req`, the converted request and the body) hold an image
    // request's data; they go before image preprocessing.
    req.messages = Vec::new();
    p.request = Value::Null;
    let salt = super::openai::cache_salt(&body);
    drop(body);
    let cx = ParseCtx {
        tools: p.tools.clone(),
        thinking: p.thinking,
        force_reasoning: rendered.force_reasoning,
        forced: p.forced,
        stream: req.stream.unwrap_or(false),
    };
    let (input_ids, mm) = super::openai::expand_images(app, rendered.token_ids, rendered.images).await?;
    let knobs = Knobs {
        temperature: req.temperature.map(|t| t as f32),
        top_p: req.top_p.map(|t| t as f32),
        top_k: req.top_k.map(|k| k as i32),
        max_tokens: Some(req.max_tokens),
        stop: req.stop_sequences.clone().unwrap_or_default(),
        // SGLang 0.5.22: keep special tokens when tools are offered.
        skip_special_tokens: p.tools.is_empty(),
        cache_salt: salt,
        constraint: p.constraint.clone(),
        force_reasoning: rendered.force_reasoning,
        ..Default::default()
    };
    let mut params = build_params(app, input_ids, knobs)?;
    params.mm = mm;
    let id = app.new_id("msg_");
    let mut g = Generation::start(app, id.clone(), params).map_err(|r| reject_status(&r))?;
    let mut shaper = Shaper::new(app, &cx, true);
    let model = app.opts.served_model_name.clone();

    if !req.stream.unwrap_or(false) {
        let mut thinking = String::new();
        let mut text = String::new();
        let mut calls = Calls::default();
        let mut absorb = |s: Shaped| {
            thinking.push_str(&s.reasoning);
            text.push_str(&s.content);
            calls.absorb(s.calls);
        };
        loop {
            match g.next().await {
                Some(Step::Text { delta, .. }) => {
                    absorb(shaper.feed(&delta));
                    g.check_constraint(shaper.answering);
                }
                Some(Step::Done { tail, finish, usage, .. }) => {
                    absorb(shaper.finish(&tail));
                    g.check_constraint(shaper.answering);
                    let calls = calls.0;
                    if let FinishOut::Error(e) = &finish {
                        return Err(super::openai::failed(e));
                    }
                    let mut content = Vec::new();
                    if !thinking.is_empty() {
                        content.push(json!({"type": "thinking", "thinking": thinking, "signature": ""}));
                    }
                    if !text.is_empty() || calls.is_empty() {
                        content.push(json!({"type": "text", "text": text}));
                    }
                    for c in &calls {
                        content.push(json!({"type": "tool_use", "id": c.id.clone().unwrap_or_else(|| format!("toolu_{}", c.index)),
                                            "name": c.name.clone().unwrap_or_default(), "input": tool_input(c)}));
                    }
                    let (reason, seq) = stop_reason(&finish, !calls.is_empty());
                    let v = json!({"id": id, "type": "message", "role": "assistant", "model": model, "content": content,
                                   "stop_reason": reason, "stop_sequence": seq, "usage": usage_json(&usage)});
                    return Ok(axum::Json(v).into_response());
                }
                None => return Err((500, "generation ended without a result".into())),
            }
        }
    }

    let prompt_tokens = g.prompt_tokens;
    Ok(sse_from_task(move |tx| {
        Box::pin(async move {
            let ev = |kind: &str, v: Value| SseEvent::default().event(kind).data(v.to_string());
            // Open block: (block index, kind) where kind is "thinking", "text"
            // or "tool:<call index>".
            let mut open: Option<(u32, String)> = None;
            let mut next_index = 0u32;
            let mut any_call = false;
            let start = json!({"type": "message_start", "message": {"id": id, "type": "message", "role": "assistant",
                "model": model, "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": prompt_tokens, "output_tokens": 0}}});
            if tx.send(ev("message_start", start)).await.is_err() {
                return;
            }
            let _ = tx.send(ev("ping", json!({"type": "ping"}))).await;
            let mut out: Vec<SseEvent> = Vec::new();
            let push = |s: Shaped, out: &mut Vec<SseEvent>, open: &mut Option<(u32, String)>, next_index: &mut u32, any_call: &mut bool| {
                // Reuse the open block of this kind, or close it and start one.
                let ensure = |kind: &str, block: Value, out: &mut Vec<SseEvent>, open: &mut Option<(u32, String)>, next_index: &mut u32| -> u32 {
                    if let Some((i, k)) = open.as_ref() {
                        if k == kind {
                            return *i;
                        }
                        out.push(ev("content_block_stop", json!({"type": "content_block_stop", "index": i})));
                    }
                    let i = *next_index;
                    *next_index += 1;
                    out.push(ev("content_block_start", json!({"type": "content_block_start", "index": i, "content_block": block})));
                    *open = Some((i, kind.to_string()));
                    i
                };
                if !s.reasoning.is_empty() {
                    let i = ensure("thinking", json!({"type": "thinking", "thinking": "", "signature": ""}), out, open, next_index);
                    out.push(ev("content_block_delta", json!({"type": "content_block_delta", "index": i,
                        "delta": {"type": "thinking_delta", "thinking": s.reasoning}})));
                }
                if !s.content.is_empty() {
                    let i = ensure("text", json!({"type": "text", "text": ""}), out, open, next_index);
                    out.push(ev("content_block_delta", json!({"type": "content_block_delta", "index": i,
                        "delta": {"type": "text_delta", "text": s.content}})));
                }
                for c in &s.calls {
                    *any_call = true;
                    // A named fragment opens the call's tool_use block; later
                    // fragments of the same call stream into it.
                    let kind = format!("tool:{}", c.index);
                    let id = c.id.clone().unwrap_or_else(|| format!("toolu_{}", c.index));
                    let block = json!({"type": "tool_use", "id": id, "name": c.name.clone().unwrap_or_default(), "input": {}});
                    let i = ensure(&kind, block, out, open, next_index);
                    if !c.arguments.is_empty() {
                        out.push(ev("content_block_delta", json!({"type": "content_block_delta", "index": i,
                            "delta": {"type": "input_json_delta", "partial_json": c.arguments}})));
                    }
                }
            };
            loop {
                let Some(step) = next_or_gone(&mut g, &tx).await else { return };
                match step {
                    Step::Text { delta, .. } => {
                        push(shaper.feed(&delta), &mut out, &mut open, &mut next_index, &mut any_call);
                        g.check_constraint(shaper.answering);
                        for e in out.drain(..) {
                            if tx.send(e).await.is_err() {
                                return;
                            }
                        }
                    }
                    Step::Done { tail, finish, usage, .. } => {
                        push(shaper.finish(&tail), &mut out, &mut open, &mut next_index, &mut any_call);
                        g.check_constraint(shaper.answering);
                        if let Some((i, _)) = open.take() {
                            out.push(ev("content_block_stop", json!({"type": "content_block_stop", "index": i})));
                        }
                        if let FinishOut::Error(e) = &finish {
                            let kind = if super::openai::failed(e).0 == 400 { "invalid_request_error" } else { "api_error" };
                            out.push(ev("error", json!({"type": "error", "error": {"type": kind, "message": e}})));
                        } else {
                            let (reason, seq) = stop_reason(&finish, any_call);
                            out.push(ev("message_delta", json!({"type": "message_delta",
                                "delta": {"stop_reason": reason, "stop_sequence": seq},
                                "usage": {"output_tokens": usage.completion_tokens, "input_tokens": usage.prompt_tokens,
                                          "cache_read_input_tokens": usage.cached_tokens}})));
                            out.push(ev("message_stop", json!({"type": "message_stop"})));
                        }
                        for e in out.drain(..) {
                            let _ = tx.send(e).await;
                        }
                        return;
                    }
                }
            }
        })
    }))
}

/// MiMo (reasoning parser `mimo`, `explicit_enable_thinking`): SGLang 0.5.23's
/// `apply_reasoning_enabled` writes only the `enable_thinking` kwarg, `true`
/// for any thinking type but disabled, and nothing without a `thinking`
/// block, where the template's own default (thinking) applies. Every other
/// parser keeps the request as it is.
fn mimo_thinking(reasoning_parser: Option<&str>, thinking: Option<&ThinkingConfig>, request: &mut Value) {
    if reasoning_parser != Some("mimo") {
        return;
    }
    match thinking {
        Some(thinking) => {
            let enabled = !matches!(thinking, ThinkingConfig::Disabled);
            request["chat_template_kwargs"] = json!({"enable_thinking": enabled});
        }
        None => {
            if let Some(request) = request.as_object_mut() {
                request.remove("chat_template_kwargs");
            }
        }
    }
}

#[cfg(test)]
mod hunyuan_thinking_tests {
    use super::*;

    fn base() -> Value {
        json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": false, "thinking": false}})
    }

    /// GLM, DeepSeek-V4-Pro and V4.1-Flash requests stay byte for byte as before.
    #[test]
    fn other_parsers_keep_the_request() {
        let configs = [None, Some(ThinkingConfig::Disabled), Some(ThinkingConfig::Enabled { budget_tokens: 2048 })];
        for parser in [None, Some("glm45"), Some("deepseek-v4"), Some("deepseek-v41"), Some("think-tags")] {
            for config in &configs {
                let mut request = base();
                hunyuan_thinking(parser, config.as_ref(), &mut request);
                mimo_thinking(parser, config.as_ref(), &mut request);
                assert_eq!(request.to_string(), base().to_string(), "{parser:?} {config:?}");
            }
        }
    }

    /// Hy4 follows SGLang 74c6c8e: enabled is `high`, disabled `no_think`, absent unset.
    #[test]
    fn hunyuan_sets_the_effort_the_template_reads() {
        for (config, want) in [
            (Some(ThinkingConfig::Enabled { budget_tokens: 1024 }), Some("high")),
            (Some(ThinkingConfig::Disabled), Some("no_think")),
            (None, None),
        ] {
            let mut request = base();
            hunyuan_thinking(Some("hunyuan"), config.as_ref(), &mut request);
            assert_eq!(request.get("reasoning_effort").and_then(Value::as_str), want, "{config:?}");
            assert_eq!(request["chat_template_kwargs"], base()["chat_template_kwargs"]);
        }
    }

    /// MiMo follows SGLang 0.5.23: only `enable_thinking`, and nothing without a block.
    #[test]
    fn mimo_writes_only_enable_thinking() {
        for (config, want) in [
            (Some(ThinkingConfig::Enabled { budget_tokens: 1024 }), Some(json!({"enable_thinking": true}))),
            (Some(ThinkingConfig::Disabled), Some(json!({"enable_thinking": false}))),
            (None, None),
        ] {
            let mut request = base();
            mimo_thinking(Some("mimo"), config.as_ref(), &mut request);
            assert_eq!(request.get("chat_template_kwargs").cloned(), want, "{config:?}");
            assert_eq!(request.get("reasoning_effort"), None);
        }
    }
}
