//! OpenAI `/v1/chat/completions` and `/v1/completions`.
//!
//! Requests are parsed and validated with the `openai-protocol` types of the
//! SGLang model gateway (lightseekorg/smg, Apache-2.0); responses are written
//! as JSON directly so the usage block can carry `prompt_tokens_details`.

use std::convert::Infallible;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use inferground_backend::{ModelBackend, Sampling, Usage};
use openai_protocol::chat::{ChatCompletionRequest, ChatMessage, MessageContent};
use openai_protocol::common::{ContentPart, ResponseFormat, StringOrArray, ToolChoice, ToolChoiceValue};
use serde_json::{json, Map, Value};
use validator::Validate;

use super::gen::{reject_status, FinishOut, GenParams, Generation, LpEntry, Step};
use super::parse::{ParseCtx, ReasoningParser, ToolCallChunk, ToolParser};
use super::{error_response, App, Constraint};

/// A request-level error: (HTTP status, message).
pub(crate) type ApiErr = (u16, String);

pub(crate) fn bad(msg: impl Into<String>) -> ApiErr {
    (400, msg.into())
}

/// The answer to a generation that ended with an error: 400 when the backend refused the request
/// ([`inferground_backend::REFUSED_PREFIX`]), else 500.
pub(crate) fn failed(e: &str) -> ApiErr {
    if e.starts_with(inferground_backend::REFUSED_PREFIX) {
        return bad(e);
    }
    (500, format!("generation failed: {e}"))
}

/// Sampling and length knobs common to every generation API.
#[derive(Default)]
pub(crate) struct Knobs {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    /// `logit_bias` entries in request order, duplicates included ([`logit_bias`]).
    pub logit_bias: Option<Vec<(String, f64)>>,
    pub seed: Option<u64>,
    pub max_tokens: Option<u32>,
    pub min_tokens: Option<u32>,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub top_logprobs: Option<u32>,
    pub skip_special_tokens: bool,
    pub no_stop_trim: bool,
    pub constraint: Option<Constraint>,
    pub cache_salt: Option<String>,
    /// SGLang `routed_dp_rank`: run on this DP rank instead of the router's pick.
    pub routed_dp_rank: Option<i64>,
    /// The rendered prompt opened a reasoning block (reasoning gate).
    pub force_reasoning: bool,
}

/// Most `stop_token_ids` of a request, duplicates included.
pub(crate) const MAX_STOP_TOKEN_IDS: usize = 1024;

/// Longest `cache_salt` in bytes (the salt only names a cache namespace).
pub(crate) const MAX_CACHE_SALT_BYTES: usize = 4096;

pub(crate) fn stop_list(s: &Option<StringOrArray>) -> Vec<String> {
    match s {
        None => Vec::new(),
        Some(StringOrArray::String(x)) => vec![x.clone()],
        Some(StringOrArray::Array(v)) => v.clone(),
    }
}

/// Turn knobs into backend parameters, validating against the limits.
pub(crate) fn build_params<B: ModelBackend>(app: &App<B>, input_ids: Vec<u32>, k: Knobs) -> Result<GenParams, ApiErr> {
    let caps = app.backend.capabilities();
    let max_len = app.opts.max_model_len.min(caps.max_model_len);
    let n = input_ids.len() as u32;
    if n == 0 {
        return Err(bad("the prompt is empty"));
    }
    if n >= max_len {
        return Err(bad(format!(
            "This model's maximum context length is {max_len} tokens, but the prompt has {n} tokens"
        )));
    }
    let routed_dp_rank = match k.routed_dp_rank {
        None => None,
        Some(r) => match u16::try_from(r).ok().filter(|&r| r < caps.dp_ranks) {
            Some(r) => Some(r),
            None => {
                return Err(bad(format!(
                    "routed_dp_rank {r} is out of range; this server has {} DP ranks",
                    caps.dp_ranks
                )))
            }
        },
    };
    let room = max_len - n;
    let max_new = match k.max_tokens {
        Some(0) => return Err(bad("max_tokens must be at least 1")),
        Some(m) if m > room => {
            return Err(bad(format!(
                "This model's maximum context length is {max_len} tokens. However, you requested {} tokens ({n} in the prompt, {m} for the completion)",
                n as u64 + m as u64
            )))
        }
        Some(m) => m.min(caps.max_new_tokens_cap),
        None => room.min(caps.max_new_tokens_cap),
    };
    let d = &app.profile.default_sampling;
    let vocab = app.format.codec.vocab_size();
    if k.stop_token_ids.len() > MAX_STOP_TOKEN_IDS {
        return Err(bad(format!("stop_token_ids takes at most {MAX_STOP_TOKEN_IDS} ids")));
    }
    if let Some(t) = k.stop_token_ids.iter().find(|&&t| t >= vocab) {
        return Err(bad(format!("stop_token_ids token {t} is out of the vocabulary")));
    }
    if k.cache_salt.as_ref().is_some_and(|s| s.len() > MAX_CACHE_SALT_BYTES) {
        return Err(bad(format!("cache_salt must be at most {MAX_CACHE_SALT_BYTES} bytes")));
    }
    let logit_bias = logit_bias_ids(k.logit_bias.unwrap_or_default(), vocab)?;
    let sampling = Sampling {
        temperature: k.temperature.or(d.temperature).unwrap_or(1.0),
        top_p: k.top_p.or(d.top_p).unwrap_or(1.0),
        top_k: k.top_k.or(d.top_k).unwrap_or(-1),
        min_p: k.min_p.or(d.min_p).unwrap_or(0.0),
        presence_penalty: k.presence_penalty.unwrap_or(0.0),
        frequency_penalty: k.frequency_penalty.unwrap_or(0.0),
        repetition_penalty: k.repetition_penalty.or(d.repetition_penalty).unwrap_or(1.0),
        logit_bias,
        seed: k.seed,
    };
    if !(0.0..=2.0).contains(&sampling.temperature) || sampling.temperature.is_nan() {
        return Err(bad("temperature must be in [0, 2]"));
    }
    if !(sampling.top_p > 0.0 && sampling.top_p <= 1.0) {
        return Err(bad("top_p must be in (0, 1]"));
    }
    if sampling.top_k == 0 || sampling.top_k < -1 {
        return Err(bad("top_k must be -1 (disabled) or positive"));
    }
    if !(0.0..=1.0).contains(&sampling.min_p) {
        return Err(bad("min_p must be in [0, 1]"));
    }
    if !(-2.0..=2.0).contains(&sampling.presence_penalty) || !(-2.0..=2.0).contains(&sampling.frequency_penalty) {
        return Err(bad("presence_penalty and frequency_penalty must be in [-2, 2]"));
    }
    if !(sampling.repetition_penalty > 0.0 && sampling.repetition_penalty <= 2.0) {
        return Err(bad("repetition_penalty must be in (0, 2]"));
    }
    let logprobs = match k.top_logprobs {
        None => None,
        Some(t) if t > caps.max_top_logprobs as u32 => {
            return Err(bad(format!("top_logprobs must be at most {}", caps.max_top_logprobs)))
        }
        Some(t) => Some(t as u8),
    };
    let grammar = match k.constraint {
        None => None,
        Some(c) => match &app.format.grammar {
            None => return Err(bad("structured output is not available in this build")),
            Some(g) => g.compile(&c, k.force_reasoning, k.ignore_eos).map_err(|e| bad(format!("invalid constraint: {e:#}")))?,
        },
    };
    let mut stop_ids = k.stop_token_ids;
    // A grammar allows EOS only where it may end, and that EOS ends the request
    // with `ignore_eos` too, as SGLang ends one whose grammar terminated.
    if !k.ignore_eos || grammar.is_some() {
        stop_ids.extend(app.profile.eos_token_ids.iter().copied());
    }
    stop_ids.sort_unstable();
    stop_ids.dedup();
    Ok(GenParams {
        input_ids,
        max_new_tokens: max_new,
        min_new_tokens: k.min_tokens.unwrap_or(0).min(max_new),
        stop_token_ids: stop_ids,
        stop_strings: k.stop,
        sampling,
        logprobs,
        grammar,
        skip_special_tokens: k.skip_special_tokens,
        no_stop_trim: k.no_stop_trim,
        cache_salt: k.cache_salt.filter(|s| !s.is_empty()),
        routed_dp_rank,
        mm: Vec::new(),
    })
}

pub(crate) fn usage_json(u: &Usage) -> Value {
    json!({
        "prompt_tokens": u.prompt_tokens,
        "completion_tokens": u.completion_tokens,
        "total_tokens": u.prompt_tokens + u.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": u.cached_tokens},
    })
}

fn chat_logprobs(lps: &[LpEntry]) -> Value {
    let item = |t: &str, p: f32| json!({"token": t, "logprob": p, "bytes": t.as_bytes()});
    let content: Vec<Value> = lps
        .iter()
        .map(|l| {
            let mut v = item(&l.token, l.logprob);
            v["top_logprobs"] = Value::Array(l.top.iter().map(|(t, p)| item(t, *p)).collect());
            v
        })
        .collect();
    json!({ "content": content })
}

/// Reasoning + tool-call shaping of the text stream.
pub(crate) struct Shaper {
    reasoning: Option<Box<dyn ReasoningParser>>,
    tools: Option<Box<dyn ToolParser>>,
    pub any_call: bool,
    /// The reasoning parser has ended the reasoning and handed out text.
    pub answering: bool,
}

#[derive(Default)]
pub(crate) struct Shaped {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<ToolCallChunk>,
}

impl Shaper {
    pub fn new<B: ModelBackend>(app: &App<B>, cx: &ParseCtx, separate_reasoning: bool) -> Self {
        let reasoning = if separate_reasoning { app.format.parsers.reasoning.as_ref().and_then(|f| f(cx)) } else { None };
        let tools = if cx.tools.is_empty() { None } else { app.format.parsers.tools.as_ref().and_then(|f| f(cx)) };
        Self { reasoning, tools, any_call: false, answering: false }
    }

    fn run(&mut self, text: &str, end: bool) -> Shaped {
        let split = match &mut self.reasoning {
            Some(r) => {
                let mut s = r.feed(text);
                if end {
                    let f = r.finish();
                    s.reasoning.push_str(&f.reasoning);
                    s.content.push_str(&f.content);
                }
                s
            }
            None => super::parse::Split { reasoning: String::new(), content: text.to_string() },
        };
        self.answering |= self.reasoning.is_some() && !split.content.is_empty();
        let (content, calls) = match &mut self.tools {
            Some(t) => {
                let mut o = t.feed(&split.content);
                if end {
                    let f = t.finish();
                    o.text.push_str(&f.text);
                    o.calls.extend(f.calls);
                }
                (o.text, o.calls)
            }
            None => (split.content, Vec::new()),
        };
        self.any_call |= !calls.is_empty();
        Shaped { reasoning: split.reasoning, content, calls }
    }

    pub fn feed(&mut self, text: &str) -> Shaped {
        self.run(text, false)
    }

    pub fn finish(&mut self, text: &str) -> Shaped {
        self.run(text, true)
    }
}

fn tool_call_delta(c: &ToolCallChunk) -> Value {
    let mut f = Map::new();
    if let Some(n) = &c.name {
        f.insert("name".into(), json!(n));
    }
    f.insert("arguments".into(), json!(c.arguments));
    let mut v = json!({"index": c.index, "function": f});
    if let Some(id) = &c.id {
        v["id"] = json!(id);
        v["type"] = json!("function");
    }
    v
}

/// Convert chat messages to the HF template layout.
pub(crate) fn template_messages(msgs: &[ChatMessage], vision: bool) -> Result<Vec<Value>, ApiErr> {
    let text = |c: &MessageContent| -> Result<String, ApiErr> {
        if let MessageContent::Parts(parts) = c {
            if !vision && parts.iter().any(|p| !matches!(p, ContentPart::Text { .. })) {
                return Err(bad("this model does not accept image or video input"));
            }
        }
        Ok(c.to_simple_string())
    };
    let mut out = Vec::with_capacity(msgs.len());
    for m in msgs {
        out.push(match m {
            ChatMessage::System { content, .. } | ChatMessage::Developer { content, .. } => {
                json!({"role": "system", "content": text(content)?})
            }
            ChatMessage::User { content, .. } => json!({"role": "user", "content": text(content)?}),
            ChatMessage::Assistant { content, tool_calls, reasoning_content, .. } => {
                let mut v = json!({"role": "assistant", "content": match content { Some(c) => text(c)?, None => String::new() }});
                if let Some(calls) = tool_calls {
                    v["tool_calls"] = Value::Array(
                        calls
                            .iter()
                            .map(|c| {
                                let args = c.function.arguments.as_deref().unwrap_or("{}");
                                let parsed = serde_json::from_str::<Value>(args).unwrap_or_else(|_| json!(args));
                                json!({"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": parsed}})
                            })
                            .collect(),
                    );
                }
                if let Some(r) = reasoning_content {
                    v["reasoning_content"] = json!(r);
                }
                v
            }
            ChatMessage::Tool { content, tool_call_id } => {
                json!({"role": "tool", "content": text(content)?, "tool_call_id": tool_call_id})
            }
            ChatMessage::Function { content, name } => json!({"role": "function", "content": content, "name": name}),
        });
    }
    Ok(out)
}

/// Thinking switch of a chat request, as SGLang 0.5.22's
/// `normalize_reasoning_inputs` derives it: `chat_template_kwargs`
/// `enable_thinking` / `thinking` when given, else the request's reasoning
/// effort (`reasoning_effort`, `reasoning.effort`: off only for "none") or
/// `reasoning.enabled`, else on. The same rule the format layer renders the
/// template with, so the reasoning parser and the prompt agree.
pub(crate) fn thinking_enabled(kw: &Map<String, Value>, raw: &Value) -> bool {
    for k in ["enable_thinking", "thinking"] {
        if let Some(b) = kw.get(k).and_then(|v| v.as_bool()) {
            return b;
        }
    }
    inferground_hf_tokenizer::chat::requested_thinking(raw).unwrap_or(true)
}

/// The tool-call constraint of a request offering `tools` (OpenAI function
/// format). Forced tool calls need a grammar compiler; without one (mock)
/// tools are parse-only.
pub(crate) fn tool_constraint<B: ModelBackend>(
    app: &App<B>,
    tools: &[Value],
    forced: bool,
    named: Option<&str>,
    parallel: bool,
    enable_thinking: bool,
) -> Result<Option<Constraint>, ApiErr> {
    if tools.is_empty() {
        return Ok(None);
    }
    if app.format.grammar.is_none() {
        return if forced { Err(bad("tool_choice \"required\" and named tool_choice need structured output, which this build lacks")) } else { Ok(None) };
    }
    let mut functions: Vec<super::ToolFunction> = tools
        .iter()
        .filter_map(|t| {
            let f = t.get("function")?;
            Some(super::ToolFunction {
                name: f.get("name")?.as_str()?.to_string(),
                // Absent and `null` alike: SGLang's `None`.
                parameters: f.get("parameters").cloned().unwrap_or(Value::Null),
                // Request parsing already refused a non-boolean `strict` (400).
                strict: f.get("strict").and_then(Value::as_bool),
            })
        })
        .collect();
    let any_strict = functions.iter().any(|f| f.strict == Some(true));
    if let Some(n) = named {
        functions.retain(|f| f.name == n);
        if functions.is_empty() {
            return Err(bad(format!("tool_choice names `{n}`, which is not among the request's tools")));
        }
    }
    Ok(Some(Constraint::Tools(super::ToolConstraint {
        functions,
        any_strict,
        required: forced,
        named: named.is_some(),
        parallel,
        enable_thinking,
        block_eos_in_reasoning: forced && app.opts.forced_tool_block_eos_in_reasoning,
    })))
}

/// SGLang 0.5.22 conflict rule: a required or named tool_choice cannot be
/// combined with response_format / regex / ebnf; with tool_choice auto an
/// explicit constraint wins over the tool constraint.
pub(crate) fn pick_constraint(explicit: Option<Constraint>, tools: Option<Constraint>, forced: bool) -> Result<Option<Constraint>, ApiErr> {
    match (explicit, tools) {
        (Some(_), Some(_)) if forced => Err(bad("tool_choice \"required\" or a named tool cannot be combined with response_format, regex or ebnf")),
        (Some(e), _) => Ok(Some(e)),
        (None, t) => Ok(t),
    }
}

/// Decode, lay out and resize the request's images and expand their
/// placeholders (off the async runtime: decode and resize are CPU work).
pub(crate) async fn expand_images<B: ModelBackend>(
    app: &Arc<App<B>>,
    ids: Vec<u32>,
    urls: Vec<String>,
) -> Result<(Vec<u32>, Vec<inferground_backend::MmInput>), ApiErr> {
    if let Some(hook) = app.format.image_hook.clone() {
        // A placeholder without an image (spelled out in the text, say) must
        // reach the preprocessor too, which refuses it.
        let placeholder = app.profile.vision.as_ref().map(|v| v.image_token_id);
        if urls.is_empty() && !placeholder.is_some_and(|p| ids.contains(&p)) {
            return Ok((ids, Vec::new()));
        }
        if !urls.is_empty() && !app.backend.capabilities().vision {
            return Err(bad("this model does not accept image input"));
        }
        let images = urls.iter().map(|u| super::vision::fetch_image(u)).collect::<Result<Vec<_>, _>>().map_err(bad)?;
        return tokio::task::spawn_blocking(move || hook.expand(ids, images))
            .await
            .map_err(|e| (500, format!("image preprocessing: {e}")))?
            .map_err(|r| bad(super::vision::client_message(&r)));
    }
    if urls.is_empty() {
        return Ok((ids, Vec::new()));
    }
    let Some(v) = app.format.vision.clone().filter(|_| app.backend.capabilities().vision) else {
        return Err(bad("this model does not accept image input"));
    };
    tokio::task::spawn_blocking(move || v.process(&ids, &urls))
        .await
        .map_err(|e| (500, format!("image preprocessing: {e}")))?
        .map_err(bad)
}

/// `logit_bias` as sent: (key, bias) in request order, a repeated key once per
/// occurrence. The protocol types hold it in a `HashMap`, which loses the
/// order that decides between keys naming the same token ("1" and "01").
#[derive(Default)]
struct OrderedBias(Vec<(String, f64)>);

impl<'de> serde::Deserialize<'de> for OrderedBias {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = OrderedBias;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a map from token id to bias")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut m: A) -> Result<OrderedBias, A::Error> {
                let mut v = Vec::new();
                while let Some(e) = m.next_entry::<String, f64>()? {
                    v.push(e);
                }
                Ok(OrderedBias(v))
            }
        }
        d.deserialize_map(V)
    }
}

/// `logit_bias` of a chat or completions body in request order (`None` when
/// absent or null).
pub(crate) fn logit_bias(body: &Bytes) -> Result<Option<Vec<(String, f64)>>, ApiErr> {
    #[derive(serde::Deserialize)]
    struct Body {
        logit_bias: Option<OrderedBias>,
    }
    let b: Body = serde_json::from_slice(body).map_err(|e| bad(format!("invalid request body: {e}")))?;
    Ok(b.logit_bias.map(|b| b.0))
}

/// Validate `logit_bias` entries and resolve them to sorted (token id, bias)
/// pairs. As OpenAI, a bias outside [-100, 100] is a 400 (not clamped); as
/// SGLang (`int(key)`), keys are parsed as integers before deduplication, so
/// "1" and "01" are the same token and the later entry wins. A key that is
/// not a non-negative integer, or names a token outside the vocabulary, is a 400.
pub(crate) fn logit_bias_ids(entries: Vec<(String, f64)>, vocab: u32) -> Result<Vec<(u32, f32)>, ApiErr> {
    let mut out = std::collections::BTreeMap::new();
    for (key, b) in entries {
        let id: i64 = key.parse().map_err(|_| bad(format!("logit_bias key `{key}` is not an integer token id")))?;
        if id < 0 {
            return Err(bad(format!("logit_bias key `{key}` is negative")));
        }
        if id >= vocab as i64 {
            return Err(bad(format!("logit_bias token {id} is out of the vocabulary")));
        }
        if !(-100.0..=100.0).contains(&b) {
            return Err(bad(format!("logit_bias value {b} for token {id} is outside [-100, 100]")));
        }
        out.insert(id as u32, b as f32);
    }
    Ok(out.into_iter().collect())
}

/// `routed_dp_rank` (SGLang extension) is not modelled by the protocol types.
/// A value that is not an integer is a 400.
pub(crate) fn routed_dp_rank(body: &Bytes) -> Result<Option<i64>, ApiErr> {
    #[derive(serde::Deserialize)]
    struct Rank {
        #[serde(default)]
        routed_dp_rank: Option<Value>,
    }
    let v = serde_json::from_slice::<Rank>(body).ok().and_then(|r| r.routed_dp_rank);
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) if n.as_i64().is_some() => Ok(n.as_i64()),
        Some(other) => Err(bad(format!("routed_dp_rank must be an integer, got {other}"))),
    }
}

/// `cache_salt` (vLLM extension) is not modelled by the protocol types.
pub(crate) fn cache_salt(body: &Bytes) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Salt {
        cache_salt: Option<String>,
    }
    serde_json::from_slice::<Salt>(body).ok().and_then(|s| s.cache_salt)
}

fn parse_body<T: serde::de::DeserializeOwned>(body: &Bytes) -> Result<T, ApiErr> {
    serde_json::from_slice(body).map_err(|e| bad(format!("invalid request body: {e}")))
}

/// The chat request. A function tool may leave out `parameters` (optional in
/// the OpenAI API; `Function.parameters: Optional[object] = None` in SGLang
/// 0.5.23 `protocol.py`), which the request type requires: such a tool reads
/// as `"parameters": null`, the value SGLang holds for it, and the body is
/// served or refused as it would be with the key written out (the refusal
/// names no line and column then). Bodies that parse as they are, and bodies
/// with no key to fill, take the direct path and keep its error.
fn parse_chat_request(body: &Bytes) -> Result<ChatCompletionRequest, ApiErr> {
    let err = match serde_json::from_slice(body) {
        Ok(req) => return Ok(req),
        Err(e) => e,
    };
    let refuse = |e: &dyn std::fmt::Display| bad(format!("invalid request body: {e}"));
    let Ok(mut raw) = serde_json::from_slice::<Value>(body) else { return Err(refuse(&err)) };
    if !fill_missing_parameters(&mut raw) {
        return Err(refuse(&err));
    }
    serde_json::from_value(raw).map_err(|e| refuse(&e))
}

/// Sets `"parameters": null` on each function tool (of the request, and of
/// its messages) that leaves the key out; true when it set any.
pub(crate) fn fill_missing_parameters(raw: &mut Value) -> bool {
    let mut filled = false;
    let mut fill = |tools: Option<&mut Value>| {
        for tool in tools.and_then(Value::as_array_mut).into_iter().flatten() {
            if let Some(f) = tool.get_mut("function").and_then(Value::as_object_mut) {
                if !f.contains_key("parameters") {
                    f.insert("parameters".into(), Value::Null);
                    filled = true;
                }
            }
        }
    };
    fill(raw.get_mut("tools"));
    for message in raw.get_mut("messages").and_then(Value::as_array_mut).into_iter().flatten() {
        fill(message.get_mut("tools"));
    }
    filled
}

fn check_model<B: ModelBackend>(app: &App<B>, model: &str) -> Result<(), ApiErr> {
    if model.is_empty() || model == app.opts.served_model_name || model == "default" {
        Ok(())
    } else {
        Err((404, format!("The model `{model}` does not exist; this server serves `{}`", app.opts.served_model_name)))
    }
}

fn now_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// SSE response fed by a task that owns the generation. The task stops (and
/// the generation is cancelled by its drop) as soon as the client is gone.
///
/// No keep-alive comments, as SGLang: clients that parse every non-empty SSE
/// line as JSON (SGLang's `bench_serving`) fail a request on a `:` comment
/// line; a keep-alive sent while a long prefill ran failed such requests.
pub(crate) fn sse_from_task<F>(f: F) -> Response
where
    F: FnOnce(tokio::sync::mpsc::Sender<SseEvent>) -> futures_util::future::BoxFuture<'static, ()> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel::<SseEvent>(64);
    tokio::spawn(f(tx));
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|e| (Ok::<_, Infallible>(e), rx))
    });
    Sse::new(stream).into_response()
}

/// Wait for the next generation step unless the client went away.
pub(crate) async fn next_or_gone<B: ModelBackend>(
    g: &mut Generation<B>,
    tx: &tokio::sync::mpsc::Sender<SseEvent>,
) -> Option<Step> {
    tokio::select! {
        s = g.next() => s,
        _ = tx.closed() => None,
    }
}

fn log_done<B: ModelBackend>(app: &App<B>, route: &str, g: &Generation<B>, fin: &FinishOut) {
    if app.opts.log_requests {
        let ttft = g.first_token.map(|t| t.duration_since(g.started).as_secs_f64() * 1e3);
        eprintln!(
            "{}",
            json!({"event": "request_done", "id": g.id, "route": route, "prompt_tokens": g.prompt_tokens,
                   "completion_tokens": g.completion_tokens, "cached_tokens": g.cached_tokens,
                   "routed_rank": g.routed_rank, "finish": fin.openai(), "ttft_ms": ttft, "e2e_ms": g.started.elapsed().as_secs_f64() * 1e3})
        );
    }
    app.metrics.cached_tokens.add(g.cached_tokens as u64);
}

// ---------------------------------------------------------------------------
// /v1/chat/completions
// ---------------------------------------------------------------------------

pub(crate) async fn chat<B: ModelBackend>(State(app): State<Arc<App<B>>>, body: Bytes) -> Response {
    let r = chat_inner(&app, body).await;
    let status = match &r {
        Ok(_) => 200,
        Err((s, _)) => *s,
    };
    app.metrics.request("chat", status);
    match r {
        Ok(resp) => resp,
        Err((s, m)) => app.retry_after(error_response(s, m)),
    }
}

async fn chat_inner<B: ModelBackend>(app: &Arc<App<B>>, body: Bytes) -> Result<Response, ApiErr> {
    app.admit_early()?;
    let mut req = parse_chat_request(&body)?;
    req.validate().map_err(|e| bad(format!("invalid request: {e}")))?;
    check_model(app, &req.model)?;
    if req.n.unwrap_or(1) != 1 {
        return Err(bad("n > 1 is not supported"));
    }
    let caps = app.backend.capabilities();
    // Rejects image/video parts on text-only models.
    template_messages(&req.messages, caps.vision)?;
    // The messages are rendered from `raw` below; an image request's
    // messages hold its data URLs, so they go now.
    req.messages = Vec::new();
    let tools_off = matches!(req.tool_choice, Some(ToolChoice::Value(ToolChoiceValue::None)));
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    if has_tools && matches!(req.tool_choice, Some(ToolChoice::AllowedTools { .. })) {
        return Err(bad("tool_choice allowed_tools is not supported"));
    }
    let named_tool = match &req.tool_choice {
        Some(ToolChoice::Function { function, .. }) => Some(function.name.clone()),
        _ => None,
    };
    let forced = has_tools && (named_tool.is_some() || matches!(req.tool_choice, Some(ToolChoice::Value(ToolChoiceValue::Required))));
    let tools: Vec<Value> = if tools_off {
        Vec::new()
    } else {
        req.tools.iter().flatten().map(|t| serde_json::to_value(t).unwrap_or(Value::Null)).collect()
    };
    let kwargs: Map<String, Value> = req.chat_template_kwargs.clone().unwrap_or_default().into_iter().collect();
    // The format layer renders the request itself (SGLang 0.5.22 rules for
    // tool serialization, tool_choice and reasoning switches).
    let raw: Value = parse_body(&body)?;
    let (raw, rendered) = super::codec::render_chat_blocking(&app.format.codec, raw).await;
    let rendered = rendered.map_err(|e| bad(format!("chat template: {e:#}")))?;
    let thinking = thinking_enabled(&kwargs, &raw);
    // The last reads of the body; with `raw` it is dropped before image
    // preprocessing, so the copies of a request's data URLs do not outlive
    // the rendering. Errors are still reported where they were.
    let bias = logit_bias(&body);
    let salt = cache_salt(&body);
    let pinned = routed_dp_rank(&body);
    drop(raw);
    drop(body);
    let cx = ParseCtx { tools: tools.clone(), thinking, force_reasoning: rendered.force_reasoning, forced, stream: req.stream };
    let (input_ids, mm) = expand_images(app, rendered.token_ids, rendered.images).await?;
    // SGLang 0.5.22: requests with tools keep special tokens in the output so
    // the tool parser sees its markers.
    let skip_special_tokens = req.skip_special_tokens && tools.is_empty();

    let explicit = if let Some(rx) = &req.regex {
        Some(Constraint::Regex(rx.clone()))
    } else if let Some(e) = &req.ebnf {
        Some(Constraint::Ebnf(e.clone()))
    } else {
        match &req.response_format {
            None | Some(ResponseFormat::Text) => None,
            Some(ResponseFormat::JsonObject) => Some(Constraint::JsonObject),
            Some(ResponseFormat::JsonSchema { json_schema }) => Some(Constraint::JsonSchema(json_schema.schema.clone())),
        }
    };
    let tool_constraint = tool_constraint(
        app,
        &tools,
        forced,
        named_tool.as_deref(),
        req.parallel_tool_calls.unwrap_or(true),
        thinking,
    )?;
    let constraint = pick_constraint(explicit, tool_constraint, forced)?;
    // Legacy `seed` / `max_tokens` are still accepted, as by SGLang and vLLM.
    #[allow(deprecated)]
    let knobs = Knobs {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        repetition_penalty: req.repetition_penalty,
        logit_bias: bias?,
        seed: req.sampling_seed.or(req.seed.map(|s| s as u64)),
        max_tokens: req.max_completion_tokens.or(req.max_tokens),
        min_tokens: req.min_tokens,
        stop: stop_list(&req.stop),
        stop_token_ids: req.stop_token_ids.clone().unwrap_or_default(),
        ignore_eos: req.ignore_eos,
        top_logprobs: req.logprobs.then(|| req.top_logprobs.unwrap_or(0)),
        skip_special_tokens,
        no_stop_trim: req.no_stop_trim,
        constraint,
        cache_salt: salt,
        routed_dp_rank: pinned?,
        force_reasoning: rendered.force_reasoning,
    };
    let mut params = build_params(app, input_ids, knobs)?;
    params.mm = mm;
    let id = app.new_id("chatcmpl-");
    let mut g = Generation::start(app, id.clone(), params).map_err(|r| reject_status(&r))?;
    let shaper = Shaper::new(app, &cx, req.separate_reasoning);
    let model = app.opts.served_model_name.clone();
    let created = now_unix();
    let include_usage = req.stream_options.as_ref().and_then(|o| o.include_usage).unwrap_or(false);

    if !req.stream {
        return chat_collect(app, g, shaper, &model, created, req.logprobs).await;
    }
    let app = app.clone();
    Ok(sse_from_task(move |tx| {
        Box::pin(async move {
            let mut shaper = shaper;
            let chunk = |delta: Value, finish: Option<&str>, matched: Option<Value>, lp: Option<Value>| {
                let mut c = json!({"index": 0, "delta": delta, "logprobs": lp, "finish_reason": finish});
                if let Some(m) = matched {
                    c["matched_stop"] = m;
                }
                let v = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [c]});
                SseEvent::default().data(v.to_string())
            };
            let emit = |s: Shaped, lp: Option<Value>| -> Option<SseEvent> {
                let mut d = Map::new();
                if !s.reasoning.is_empty() {
                    d.insert("reasoning_content".into(), json!(s.reasoning));
                }
                if !s.content.is_empty() {
                    d.insert("content".into(), json!(s.content));
                }
                if !s.calls.is_empty() {
                    d.insert("tool_calls".into(), Value::Array(s.calls.iter().map(tool_call_delta).collect()));
                }
                (!d.is_empty() || lp.is_some()).then(|| chunk(Value::Object(d), None, None, lp))
            };
            if tx.send(chunk(json!({"role": "assistant", "content": ""}), None, None, None)).await.is_err() {
                return;
            }
            loop {
                let Some(step) = next_or_gone(&mut g, &tx).await else { return };
                match step {
                    Step::Text { delta, logprobs } => {
                        let lp = (!logprobs.is_empty()).then(|| chat_logprobs(&logprobs));
                        let shaped = shaper.feed(&delta);
                        g.check_constraint(shaper.answering);
                        if let Some(ev) = emit(shaped, lp) {
                            if tx.send(ev).await.is_err() {
                                return;
                            }
                        }
                    }
                    Step::Done { tail, logprobs, finish, usage } => {
                        let lp = (!logprobs.is_empty()).then(|| chat_logprobs(&logprobs));
                        let shaped = shaper.finish(&tail);
                        g.check_constraint(shaper.answering);
                        if let Some(ev) = emit(shaped, lp) {
                            let _ = tx.send(ev).await;
                        }
                        log_done(&app, "chat", &g, &finish);
                        let reason = match (&finish, shaper.any_call) {
                            (FinishOut::Stop(_), true) => "tool_calls",
                            (f, _) => f.openai(),
                        };
                        let matched = match &finish {
                            FinishOut::Stop(m) => m.clone(),
                            _ => None,
                        };
                        let mut last = chunk(json!({}), Some(reason), matched, None);
                        if let FinishOut::Error(e) = &finish {
                            let code = failed(e).0;
                            let kind = if code == 400 { "invalid_request_error" } else { "server_error" };
                            let v = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                                "choices": [{"index": 0, "delta": {}, "logprobs": null, "finish_reason": "error"}],
                                "error": {"message": e, "type": kind, "code": code}});
                            last = SseEvent::default().data(v.to_string());
                        }
                        let _ = tx.send(last).await;
                        if include_usage {
                            let v = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                                "choices": [], "usage": usage_json(&usage)});
                            let _ = tx.send(SseEvent::default().data(v.to_string())).await;
                        }
                        let _ = tx.send(SseEvent::default().data("[DONE]")).await;
                        return;
                    }
                }
            }
        })
    }))
}

async fn chat_collect<B: ModelBackend>(
    app: &Arc<App<B>>,
    mut g: Generation<B>,
    mut shaper: Shaper,
    model: &str,
    created: u64,
    want_lp: bool,
) -> Result<Response, ApiErr> {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls: Vec<ToolCallChunk> = Vec::new();
    let mut lps = Vec::new();
    let mut absorb = |s: Shaped, reasoning: &mut String, content: &mut String| {
        reasoning.push_str(&s.reasoning);
        content.push_str(&s.content);
        for c in s.calls {
            match calls.iter_mut().find(|x| x.index == c.index) {
                Some(x) => x.arguments.push_str(&c.arguments),
                None => calls.push(c),
            }
        }
    };
    loop {
        match g.next().await {
            Some(Step::Text { delta, logprobs }) => {
                lps.extend(logprobs);
                absorb(shaper.feed(&delta), &mut reasoning, &mut content);
                g.check_constraint(shaper.answering);
            }
            Some(Step::Done { tail, logprobs, finish, usage }) => {
                absorb(shaper.finish(&tail), &mut reasoning, &mut content);
                g.check_constraint(shaper.answering);
                lps.extend(logprobs);
                log_done(app, "chat", &g, &finish);
                if let FinishOut::Error(e) = &finish {
                    return Err(failed(e));
                }
                let reason = match (&finish, calls.is_empty()) {
                    (FinishOut::Stop(_), false) => "tool_calls",
                    (f, _) => f.openai(),
                };
                let tool_calls: Vec<Value> = calls
                    .iter()
                    .map(|c| {
                        json!({"id": c.id.clone().unwrap_or_else(|| format!("call_{}", c.index)), "type": "function",
                               "function": {"name": c.name.clone().unwrap_or_default(), "arguments": c.arguments}})
                    })
                    .collect();
                let mut msg = json!({"role": "assistant",
                    "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(content) },
                    "reasoning_content": if reasoning.is_empty() { Value::Null } else { json!(reasoning) }});
                if !tool_calls.is_empty() {
                    msg["tool_calls"] = Value::Array(tool_calls);
                }
                let mut choice = json!({"index": 0, "message": msg, "finish_reason": reason,
                    "logprobs": if want_lp { chat_logprobs(&lps) } else { Value::Null }});
                if let FinishOut::Stop(Some(m)) = &finish {
                    choice["matched_stop"] = m.clone();
                }
                let v = json!({"id": g.id, "object": "chat.completion", "created": created, "model": model,
                               "choices": [choice], "usage": usage_json(&usage)});
                return Ok(axum::Json(v).into_response());
            }
            None => return Err((500, "generation ended without a result".into())),
        }
    }
}

// ---------------------------------------------------------------------------
// /v1/completions
// ---------------------------------------------------------------------------

pub(crate) async fn completions<B: ModelBackend>(State(app): State<Arc<App<B>>>, body: Bytes) -> Response {
    let r = completions_inner(&app, body).await;
    app.metrics.request("completions", r.as_ref().map(|_| 200).unwrap_or_else(|e| e.0));
    match r {
        Ok(resp) => resp,
        Err((s, m)) => app.retry_after(error_response(s, m)),
    }
}

/// `prompt` may be a string, `[string]`, token ids or `[[token ids]]`; the
/// protocol type only models strings, so token-id prompts are taken out
/// before deserialization.
pub(crate) fn take_prompt(v: &mut Value) -> Result<Option<Vec<u32>>, ApiErr> {
    let ids = |a: &Vec<Value>| -> Option<Vec<u32>> { a.iter().map(|x| x.as_u64().map(|n| n as u32)).collect() };
    let Some(p) = v.get_mut("prompt") else { return Err(bad("`prompt` is required")) };
    let out = match p {
        Value::Array(a) if !a.is_empty() && a.iter().all(|x| x.is_number()) => {
            Some(ids(a).ok_or_else(|| bad("prompt token ids must be non-negative integers"))?)
        }
        Value::Array(a) if a.len() == 1 && a[0].is_array() => {
            Some(ids(a[0].as_array().expect("checked")).ok_or_else(|| bad("prompt token ids must be non-negative integers"))?)
        }
        Value::Array(a) if a.len() > 1 => return Err(bad("batched prompts are not supported; send one prompt per request")),
        _ => None,
    };
    if out.is_some() {
        *p = json!("");
    }
    Ok(out)
}

/// One `top_logprobs` object of the completions API: `{text: logprob}` with the keys in rank
/// order, most likely first, as vLLM and SGLang write it (clients read the first key as the
/// top-1). Candidates that decode to the same text keep the first, highest-ranked one; later
/// ones are skipped, so the top-1 is always the first key with its own value. The key order
/// relies on serde_json's `preserve_order`, which inferground-hf-tokenizer and
/// inferground-grammar turn on for every build (the tests below fail without it).
fn ranked_top(top: &[(String, f32)]) -> Value {
    let mut m = Map::with_capacity(top.len());
    for (t, p) in top {
        if !m.contains_key(t) {
            m.insert(t.clone(), json!(p));
        }
    }
    Value::Object(m)
}

/// `text_offset` counts characters (Unicode code points), as vLLM's does; `offset0` is the
/// offset of the first token.
fn completion_logprobs(lps: &[LpEntry], offset0: usize) -> Value {
    let mut off = offset0;
    let mut offsets = Vec::new();
    for l in lps {
        offsets.push(off);
        off += l.token.chars().count();
    }
    json!({
        "tokens": lps.iter().map(|l| l.token.clone()).collect::<Vec<_>>(),
        "token_logprobs": lps.iter().map(|l| l.logprob).collect::<Vec<_>>(),
        "top_logprobs": lps.iter().map(|l| ranked_top(&l.top)).collect::<Vec<_>>(),
        "text_offset": offsets,
    })
}

async fn completions_inner<B: ModelBackend>(app: &Arc<App<B>>, body: Bytes) -> Result<Response, ApiErr> {
    app.admit_early()?;
    let mut raw: Value = parse_body(&body)?;
    let ids = take_prompt(&mut raw)?;
    let req: openai_protocol::completion::CompletionRequest =
        serde_json::from_value(raw).map_err(|e| bad(format!("invalid request body: {e}")))?;
    check_model(app, &req.model)?;
    if req.n.unwrap_or(1) != 1 || req.best_of.unwrap_or(1) != 1 {
        return Err(bad("n > 1 and best_of > 1 are not supported"));
    }
    let prompt_text = match &req.prompt {
        StringOrArray::String(s) => s.clone(),
        StringOrArray::Array(a) => a.first().cloned().unwrap_or_default(),
    };
    let input_ids = match ids {
        Some(ids) => {
            let v = app.format.codec.vocab_size();
            if let Some(t) = ids.iter().find(|&&t| t >= v) {
                return Err(bad(format!("prompt token id {t} is out of the vocabulary")));
            }
            ids
        }
        None => app.format.codec.encode(&prompt_text, true).map_err(|e| (500, format!("tokenize: {e:#}")))?,
    };
    let echo_text = if req.echo { app.format.codec.decode(&input_ids, req.skip_special_tokens).unwrap_or_default() } else { String::new() };
    let constraint = if let Some(rx) = &req.regex {
        Some(Constraint::Regex(rx.clone()))
    } else if let Some(e) = &req.ebnf {
        Some(Constraint::Ebnf(e.clone()))
    } else if let Some(s) = &req.json_schema {
        Some(Constraint::JsonSchema(serde_json::from_str(s).map_err(|e| bad(format!("json_schema: {e}")))?))
    } else {
        None
    };
    let knobs = Knobs {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        repetition_penalty: req.repetition_penalty,
        logit_bias: logit_bias(&body)?,
        seed: req.seed.map(|s| s as u64),
        max_tokens: Some(req.max_tokens.unwrap_or(16)),
        min_tokens: req.min_tokens,
        stop: stop_list(&req.stop),
        stop_token_ids: req.stop_token_ids.clone().unwrap_or_default(),
        ignore_eos: req.ignore_eos,
        top_logprobs: req.logprobs,
        skip_special_tokens: req.skip_special_tokens,
        no_stop_trim: req.no_stop_trim,
        constraint,
        cache_salt: cache_salt(&body),
        routed_dp_rank: routed_dp_rank(&body)?,
        // Raw prompts open no reasoning block.
        force_reasoning: false,
    };
    let params = build_params(app, input_ids, knobs)?;
    let id = app.new_id("cmpl-");
    let mut g = Generation::start(app, id.clone(), params).map_err(|r| reject_status(&r))?;
    let model = app.opts.served_model_name.clone();
    let created = now_unix();
    let want_lp = req.logprobs.is_some();

    if !req.stream {
        let mut text = echo_text.clone();
        let mut lps = Vec::new();
        loop {
            match g.next().await {
                Some(Step::Text { delta, logprobs }) => {
                    text.push_str(&delta);
                    lps.extend(logprobs);
                }
                Some(Step::Done { tail, logprobs, finish, usage }) => {
                    text.push_str(&tail);
                    lps.extend(logprobs);
                    log_done(app, "completions", &g, &finish);
                    if let FinishOut::Error(e) = &finish {
                        return Err(failed(e));
                    }
                    let mut choice = json!({"index": 0, "text": text, "finish_reason": finish.openai(),
                        "logprobs": if want_lp { completion_logprobs(&lps, echo_text.chars().count()) } else { Value::Null }});
                    if let FinishOut::Stop(Some(m)) = &finish {
                        choice["matched_stop"] = m.clone();
                    }
                    let v = json!({"id": id, "object": "text_completion", "created": created, "model": model,
                                   "choices": [choice], "usage": usage_json(&usage)});
                    return Ok(axum::Json(v).into_response());
                }
                None => return Err((500, "generation ended without a result".into())),
            }
        }
    }
    let include_usage = req.stream_options.as_ref().and_then(|o| o.include_usage).unwrap_or(false);
    let app = app.clone();
    Ok(sse_from_task(move |tx| {
        Box::pin(async move {
            let chunk = |text: &str, finish: Option<&str>, lp: Option<Value>| {
                let v = json!({"id": id, "object": "text_completion", "created": created, "model": model,
                    "choices": [{"index": 0, "text": text, "logprobs": lp, "finish_reason": finish}]});
                SseEvent::default().data(v.to_string())
            };
            let mut offset = 0usize;
            if !echo_text.is_empty() {
                offset = echo_text.chars().count();
                if tx.send(chunk(&echo_text, None, None)).await.is_err() {
                    return;
                }
            }
            loop {
                let Some(step) = next_or_gone(&mut g, &tx).await else { return };
                match step {
                    Step::Text { delta, logprobs } => {
                        let lp = want_lp.then(|| completion_logprobs(&logprobs, offset));
                        offset += delta.chars().count();
                        if tx.send(chunk(&delta, None, lp)).await.is_err() {
                            return;
                        }
                    }
                    Step::Done { tail, logprobs, finish, usage } => {
                        // The entries of a stop-string end belong to the tail's text, the
                        // stop token's follows it.
                        let mut lp = (!logprobs.is_empty()).then(|| completion_logprobs(&logprobs, offset));
                        if !tail.is_empty() {
                            let with_tail = matches!(&finish, FinishOut::Stop(Some(Value::String(_))));
                            let tail_lp = if with_tail { lp.take() } else { None };
                            let _ = tx.send(chunk(&tail, None, tail_lp)).await;
                            offset += tail.len();
                            lp = lp.map(|_| completion_logprobs(&logprobs, offset));
                        }
                        log_done(&app, "completions", &g, &finish);
                        let _ = tx.send(chunk("", Some(finish.openai()), lp)).await;
                        if include_usage {
                            let v = json!({"id": id, "object": "text_completion", "created": created, "model": model,
                                "choices": [], "usage": usage_json(&usage)});
                            let _ = tx.send(SseEvent::default().data(v.to_string())).await;
                        }
                        let _ = tx.send(SseEvent::default().data("[DONE]")).await;
                        return;
                    }
                }
            }
        })
    }))
}

#[cfg(test)]
mod logprobs_tests {
    use super::{chat_logprobs, completion_logprobs, LpEntry};

    fn entry(top: &[(&str, f32)]) -> LpEntry {
        LpEntry { token: top[0].0.into(), logprob: top[0].1, top: top.iter().map(|(t, p)| (t.to_string(), *p)).collect() }
    }

    /// The keys of `top_logprobs[0]` in the order the serialized JSON writes them.
    fn written_keys(lps: &[LpEntry]) -> (Vec<String>, String) {
        let text = serde_json::to_string(&completion_logprobs(lps, 0)["top_logprobs"][0]).unwrap();
        let back: Vec<(String, f32)> = text
            .trim_matches(|c| c == '{' || c == '}')
            .split(',')
            .map(|kv| {
                let (k, v) = kv.rsplit_once(':').unwrap();
                (serde_json::from_str(k).unwrap(), v.parse().unwrap())
            })
            .collect();
        (back.into_iter().map(|(k, _)| k).collect(), text)
    }

    #[test]
    fn completion_top_logprobs_keys_follow_rank_not_alphabet() {
        // Rank order differs from alphabetical order on purpose.
        let lp = entry(&[("zeta", -0.1), ("alpha", -0.9), ("mu", -1.5), ("beta", -2.0), (" ", -3.0)]);
        let (keys, text) = written_keys(&[lp]);
        assert_eq!(keys, ["zeta", "alpha", "mu", "beta", " "], "{text}");
    }

    #[test]
    fn completion_top_logprobs_same_text_keeps_the_highest_rank() {
        // Two candidates decode to the same text: the first (higher-ranked, larger) one is
        // kept at its rank position; the later one is skipped, not written over it.
        let lp = entry(&[("\u{fffd}", -0.2), ("b", -0.7), ("\u{fffd}", -1.1), ("a", -1.4)]);
        let v = completion_logprobs(std::slice::from_ref(&lp), 0);
        let top = v["top_logprobs"][0].as_object().unwrap();
        assert_eq!(top.len(), 3);
        assert_eq!(top["\u{fffd}"].as_f64().unwrap() as f32, -0.2);
        let (keys, text) = written_keys(&[lp]);
        assert_eq!(keys, ["\u{fffd}", "b", "a"], "{text}");
    }

    #[test]
    fn completion_text_offset_counts_characters() {
        let lps: Vec<LpEntry> = ["\u{4f60}\u{597d}", "\u{ff0c}", "a", "\u{1f600}", "\u{4e16}\u{754c}"].iter().map(|t| entry(&[(t, -0.5)])).collect();
        assert_eq!(completion_logprobs(&lps, 2)["text_offset"], serde_json::json!([2, 4, 5, 6, 7]));
    }

    #[test]
    fn chat_top_logprobs_is_a_list_in_rank_order_with_every_candidate() {
        let lp = entry(&[("zeta", -0.1), ("\u{fffd}", -0.6), ("alpha", -0.9), ("\u{fffd}", -1.2)]);
        let v = chat_logprobs(&[lp]);
        let top = v["content"][0]["top_logprobs"].as_array().unwrap();
        let got: Vec<(&str, f32)> =
            top.iter().map(|x| (x["token"].as_str().unwrap(), x["logprob"].as_f64().unwrap() as f32)).collect();
        assert_eq!(got, [("zeta", -0.1), ("\u{fffd}", -0.6), ("alpha", -0.9), ("\u{fffd}", -1.2)]);
    }
}
