//! Wire format of the capacity service: request validation as `request_fields` /
//! `request_id` in `scripts/mimo26f/capacity_scheduler.py`, and SSE events as
//! `Channel.event_bytes` in `scripts/mimo26f/capacity-service.py` (batched and per-token
//! modes write the same bytes). Non-streaming requests (SGLang's `stream` false) are
//! answered once, with SGLang's output logprobs when asked (`return_logprob`).
//!
//! JSON text is assembled by hand: the key order is part of the bytes, and strings are
//! escaped like Python's `json.dumps(..., ensure_ascii=True)`.
use crate::serve_scheduler::SamplingExtras;
use serde_json::Value;

pub const VOCAB: u32 = 152_576;
pub const MODEL_CONTEXT: u64 = 1_048_576;
pub const RANKS: u8 = 8;
pub const DONE: &[u8] = b"data: [DONE]\n\n";

/// Device sampling of a request, SGLang's `sampling_params` semantics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub temperature: f32,
    /// (0, 1]; 1: no nucleus cut.
    pub top_p: f32,
    /// -1: no top-k, else at least 1.
    pub top_k: i32,
    /// [0, 1]; 0: no min-p.
    pub min_p: f32,
    /// SGLang's `sampling_seed`; `None`: the front end draws one.
    pub seed: Option<u64>,
}

/// SGLang's `_SAMPLING_EPS`: a smaller temperature decodes greedily.
pub const SAMPLING_EPS: f64 = 1e-6;

/// A validated `/generate` body.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerateRequest {
    pub input_ids: Vec<u32>,
    pub max_new_tokens: u32,
    pub routed_dp_rank: Option<u8>,
    pub rid: Option<String>,
    /// SGLang's `ignore_eos` (default false): the model's EOS ids do not end the request.
    pub ignore_eos: bool,
    /// SGLang's `stop_token_ids`: further ids that end the request.
    pub stop_token_ids: Vec<u32>,
    /// SGLang's `min_new_tokens`: tokens before a stop id may end the request.
    pub min_new_tokens: u32,
    /// `None`: greedy (temperature below [`SAMPLING_EPS`]).
    pub sampling: Option<Sample>,
    /// Penalties and logit bias (`None`: all neutral).
    pub extras: Option<SamplingExtras>,
    /// SGLang's `stream`: false answers once with the whole output.
    pub stream: bool,
    /// SGLang's `return_logprob` with `top_logprobs_num`: the output tokens' logprobs and that
    /// many alternatives each (non-streaming requests, output tokens only).
    pub top_logprobs: Option<u8>,
    /// SGLang's `cache_salt`: the prefix-cache namespace of the request (empty: none).
    pub cache_salt: Option<String>,
}

/// Sampling items the device path does not apply yet.
pub const SAMPLING_REFUSED: &str =
    "Streaming logprobs, prompt logprobs, stop strings and constrained decoding are not available yet";

/// Most alternatives per output token (`top_logprobs_num`).
pub const MAX_TOP_LOGPROBS_NUM: i128 = 20;

/// The service's order: the optional `rid` check first, then `request_fields`, with
/// Python's messages. Unlike the Python service it accepts variable-length requests (EOS
/// and `stop_token_ids` end a request, after `min_new_tokens`) and non-streaming ones.
pub fn parse_generate(body: &Value) -> Result<GenerateRequest, &'static str> {
    let rid = match body.as_object().and_then(|object| object.get("rid")) {
        None => None,
        Some(value) => Some(parse_rid(value)?.to_owned()),
    };
    let object = body.as_object().ok_or("A request object is required")?;
    let ids = object.get("input_ids");
    let sample = object.get("sampling_params");
    let rank = object.get("routed_dp_rank");
    let streaming = match object.get("stream") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Bool(true)) => true,
        Some(_) => return Err("stream must be a boolean"),
    };
    let ids = match ids {
        Some(Value::Array(ids)) if !ids.is_empty() => ids,
        _ => return Err("Nonempty input_ids are required"),
    };
    let mut input_ids = Vec::with_capacity(ids.len());
    for token in ids {
        match exact_int(token) {
            Some(t) if (0..i128::from(VOCAB)).contains(&t) => input_ids.push(t as u32),
            _ => return Err("Input token is outside the vocabulary"),
        }
    }
    let sample = match sample {
        Some(Value::Object(sample)) => sample,
        _ => return Err("sampling_params must be an object"),
    };
    let (sampling, extras) = parse_sample(sample)?;
    let ignore_eos = match sample.get("ignore_eos") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("ignore_eos must be a boolean"),
    };
    let stop_token_ids = match sample.get("stop_token_ids") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(ids)) => ids
            .iter()
            .map(|t| match exact_int(t) {
                Some(t) if (0..i128::from(VOCAB)).contains(&t) => Ok(t as u32),
                _ => Err("Stop token is outside the vocabulary"),
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err("stop_token_ids must be a list"),
    };
    let count = sample.get("max_new_tokens").and_then(exact_int);
    let max_new_tokens = match count {
        Some(c) if c >= 1 && input_ids.len() as i128 + c <= i128::from(MODEL_CONTEXT) => c as u32,
        _ => return Err("Input plus output exceeds the model context"),
    };
    let min_new_tokens = match sample.get("min_new_tokens") {
        None | Some(Value::Null) => 0,
        Some(value) => match exact_int(value) {
            Some(m) if (0..=i128::from(max_new_tokens)).contains(&m) => m as u32,
            _ => return Err("min_new_tokens must be between 0 and max_new_tokens"),
        },
    };
    let routed_dp_rank = match rank {
        None | Some(Value::Null) => None,
        Some(value) => match exact_int(value) {
            Some(r) if (0..i128::from(RANKS)).contains(&r) => Some(r as u8),
            _ => return Err("Invalid routed_dp_rank"),
        },
    };
    let return_logprob = match object.get("return_logprob") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Bool(true)) => true,
        Some(_) => return Err("return_logprob must be a boolean"),
    };
    if object.get("token_ids_logprob").is_some_and(|v| !v.is_null()) {
        return Err(SAMPLING_REFUSED);
    }
    let top_logprobs = if return_logprob {
        if streaming {
            return Err(SAMPLING_REFUSED);
        }
        // SGLang's default -1: output logprobs only.
        match object.get("logprob_start_len") {
            None | Some(Value::Null) => {}
            Some(v) if exact_int(v) == Some(-1) => {}
            Some(_) => return Err(SAMPLING_REFUSED),
        }
        match object.get("top_logprobs_num") {
            None | Some(Value::Null) => Some(0),
            Some(v) => match exact_int(v) {
                Some(n) if (0..=MAX_TOP_LOGPROBS_NUM).contains(&n) => Some(n as u8),
                _ => return Err("top_logprobs_num must be between 0 and 20"),
            },
        }
    } else {
        None
    };
    let cache_salt = match object.get("cache_salt") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()).filter(|s| !s.is_empty()),
        Some(_) => return Err("cache_salt must be a string"),
    };
    Ok(GenerateRequest {
        input_ids,
        max_new_tokens,
        routed_dp_rank,
        rid,
        ignore_eos,
        stop_token_ids,
        min_new_tokens,
        sampling,
        extras,
        stream: streaming,
        top_logprobs,
        cache_salt,
    })
}

/// The device-sampling fields of `sampling_params`, with SGLang's ranges; items not
/// applied yet are refused unless they hold their no-op value.
fn parse_sample(sample: &serde_json::Map<String, Value>) -> Result<(Option<Sample>, Option<SamplingExtras>), &'static str> {
    let number = |name: &str, default: f64| -> Result<f64, &'static str> {
        match sample.get(name) {
            None | Some(Value::Null) => Ok(default),
            // Python booleans are the integers 0 and 1.
            Some(Value::Bool(b)) => Ok(f64::from(u8::from(*b))),
            Some(Value::Number(n)) => n.as_f64().ok_or("sampling parameter is not a number"),
            Some(_) => Err("sampling parameter is not a number"),
        }
    };
    let temperature = number("temperature", 1.0)?;
    if !(temperature >= 0.0 && temperature.is_finite()) {
        return Err("temperature must be non-negative");
    }
    let top_p = number("top_p", 1.0)?;
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err("top_p must be in (0, 1]");
    }
    let top_k = match sample.get("top_k") {
        None | Some(Value::Null) => -1,
        Some(value) => match exact_int(value) {
            Some(-1) => -1,
            Some(k) if k >= 1 => k.min(i128::from(i32::MAX)) as i32,
            _ => return Err("top_k must be -1 (disable), or at least 1"),
        },
    };
    let min_p = number("min_p", 0.0)?;
    if !(0.0..=1.0).contains(&min_p) {
        return Err("min_p must be in [0, 1]");
    }
    let frequency_penalty = number("frequency_penalty", 0.0)?;
    let presence_penalty = number("presence_penalty", 0.0)?;
    let repetition_penalty = number("repetition_penalty", 1.0)?;
    if !(-2.0..=2.0).contains(&frequency_penalty) || !(-2.0..=2.0).contains(&presence_penalty) {
        return Err("frequency_penalty and presence_penalty must be in [-2, 2]");
    }
    if !(repetition_penalty > 0.0 && repetition_penalty <= 2.0) {
        return Err("repetition_penalty must be in (0, 2]");
    }
    // SGLang's `logit_bias`: an object from token id strings to biases.
    let mut logit_bias = Vec::new();
    match sample.get("logit_bias") {
        None | Some(Value::Null) => {}
        Some(Value::Object(bias)) => {
            for (token, value) in bias {
                let token = token.parse::<u32>().ok().filter(|&t| t < VOCAB).ok_or("logit_bias token is outside the vocabulary")?;
                let value = value.as_f64().filter(|v| v.is_finite()).ok_or("logit_bias values must be numbers")?;
                logit_bias.push((token, value as f32));
            }
            logit_bias.sort_by_key(|&(t, _)| t);
        }
        Some(_) => return Err("logit_bias must be an object"),
    }
    let extras = SamplingExtras {
        frequency_penalty: frequency_penalty as f32,
        presence_penalty: presence_penalty as f32,
        repetition_penalty: repetition_penalty as f32,
        logit_bias,
        logprobs: None,
    };
    let extras = (extras != SamplingExtras::default()).then_some(extras);
    for name in ["json_schema", "regex", "ebnf", "structural_tag", "stop"] {
        if sample.get(name).is_some_and(|v| !v.is_null()) {
            return Err(SAMPLING_REFUSED);
        }
    }
    let seed = match sample.get("sampling_seed") {
        None | Some(Value::Null) => None,
        Some(value) => match exact_int(value) {
            Some(s) if (0..=i128::from(u64::MAX)).contains(&s) => Some(s as u64),
            _ => return Err("sampling_seed must be a non-negative integer"),
        },
    };
    if temperature < SAMPLING_EPS {
        return Ok((None, extras));
    }
    Ok((Some(Sample { temperature: temperature as f32, top_p: top_p as f32, top_k, min_p: min_p as f32, seed }), extras))
}

/// `request_id`: a string of 1 to 128 code points (Python `len` counts code points).
pub fn parse_rid(value: &Value) -> Result<&str, &'static str> {
    match value {
        Value::String(s) if (1..=128).contains(&s.chars().count()) => Ok(s),
        _ => Err("Request id must contain 1 to 128 characters"),
    }
}

/// Python `type(x) is int`: an integral JSON number written without fraction or exponent
/// (serde_json keeps those as i64 / u64); booleans are not integers here.
fn exact_int(value: &Value) -> Option<i128> {
    match value {
        Value::Number(n) => n
            .as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from)),
        _ => None,
    }
}

/// `json.dumps(s)` with `ensure_ascii=True`: escape `"` and `\`, the short escapes for
/// \b \f \n \r \t, and every other character outside printable ASCII as lowercase
/// `\uXXXX` (UTF-16 surrogate pairs above U+FFFF).
pub fn python_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

/// One streaming response: the cumulative `output_ids` text and token count, exactly as
/// `Channel` keeps them.
pub struct Channel {
    rid: Option<String>,
    prompt_tokens: usize,
    ids: String,
    count: u32,
}

impl Channel {
    pub fn new(rid: Option<String>, prompt_tokens: usize) -> Self {
        Self { rid, prompt_tokens, ids: String::new(), count: 0 }
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    /// A generated token; `done` appends `[DONE]` in the same write.
    pub fn token(&mut self, dp_rank: u8, token: u32, done: bool) -> Vec<u8> {
        if self.count != 0 {
            self.ids.push(',');
        }
        self.ids.push_str(&token.to_string());
        self.count += 1;
        let mut text = String::with_capacity(self.ids.len() + 128);
        text.push_str("{\"output_ids\":[");
        text.push_str(&self.ids);
        text.push_str(&format!(
            "],\"meta_info\":{{\"dp_rank\":{dp_rank},\"completion_tokens\":{},\"prompt_tokens\":{}",
            self.count, self.prompt_tokens
        ));
        if let Some(rid) = &self.rid {
            text.push_str(",\"id\":");
            python_json_string(rid, &mut text);
        }
        text.push_str("}}");
        let mut bytes = sse(&text);
        if done {
            bytes.extend_from_slice(DONE);
        }
        bytes
    }

    /// The request ended at stop token `token` (not output): the tokens so far with
    /// SGLang's `finish_reason` `{"type":"stop","matched":token}`, then `[DONE]`.
    pub fn stop(&self, dp_rank: u8, token: u32) -> Vec<u8> {
        let mut text = String::with_capacity(self.ids.len() + 192);
        text.push_str("{\"output_ids\":[");
        text.push_str(&self.ids);
        text.push_str(&format!(
            "],\"meta_info\":{{\"dp_rank\":{dp_rank},\"finish_reason\":{{\"type\":\"stop\",\"matched\":{token}}},\"completion_tokens\":{},\"prompt_tokens\":{}",
            self.count, self.prompt_tokens
        ));
        if let Some(rid) = &self.rid {
            text.push_str(",\"id\":");
            python_json_string(rid, &mut text);
        }
        text.push_str("}}");
        let mut bytes = sse(&text);
        bytes.extend_from_slice(DONE);
        bytes
    }

    /// Cancellation: the tokens so far, `finish_reason` abort, then `[DONE]`.
    pub fn abort(&self) -> Vec<u8> {
        let mut text = String::with_capacity(self.ids.len() + 160);
        text.push_str("{\"output_ids\":[");
        text.push_str(&self.ids);
        text.push_str("],\"meta_info\":{\"id\":");
        match &self.rid {
            Some(rid) => python_json_string(rid, &mut text),
            None => text.push_str("null"),
        }
        text.push_str(&format!(
            ",\"finish_reason\":{{\"type\":\"abort\"}},\"completion_tokens\":{},\"prompt_tokens\":{}}}}}",
            self.count, self.prompt_tokens
        ));
        let mut bytes = sse(&text);
        bytes.extend_from_slice(DONE);
        bytes
    }
}

/// Service failure: `{"error": message}` and no `[DONE]`; the response then ends.
pub fn error_event(message: &str) -> Vec<u8> {
    let mut text = String::from("{\"error\":");
    python_json_string(message, &mut text);
    text.push('}');
    sse(&text)
}

fn sse(text: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(text.len() + 8);
    bytes.extend_from_slice(b"data: ");
    bytes.extend_from_slice(text.as_bytes());
    bytes.extend_from_slice(b"\n\n");
    bytes
}

#[cfg(test)]
mod golden;
#[cfg(test)]
mod tests;
