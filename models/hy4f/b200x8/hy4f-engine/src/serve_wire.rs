//! Wire format of the GLM-5.3 capacity service, byte-identical to the Python
//! service it replaces: request validation as `request_fields` / `request_id` in
//! the internal Python scheduler, and SSE events as `Channel.event_bytes` in
//! the internal Python service (batched and per-token modes write the same bytes).
//!
//! JSON text is assembled by hand: the key order is part of the bytes, and strings are
//! escaped like Python's `json.dumps(..., ensure_ascii=True)` (floats written like Python's
//! `repr`).
//!
//! Logprobs follow SGLang's `/generate`: `return_logprob` (with `top_logprobs_num`, at most 20
//! here) adds to every event's `meta_info`, cumulatively like `output_ids`,
//! `"input_token_logprobs":[]` (input logprobs are not computed: SGLang's default start, output
//! tokens only), `"output_token_logprobs":[[logprob, token_id, null], ..]` (one per generated
//! token) and `"output_token_logprobs_length"`, and with `top_logprobs_num` > 0
//! `"input_top_logprobs":[]` and `"output_top_logprobs":[[[logprob, token_id, null], ..], ..]`
//! (per generated token its most likely tokens, most likely first). The values are the worker's
//! (`SamplingExtras::logprobs`, as for the OpenAI front).
use crate::serve_scheduler::{SamplingExtras, TokenLogprob};
use serde_json::Value;

pub const VOCAB: u32 = crate::hy4f_contract::VOCAB as u32;
/// Longest `cache_salt` a worker takes (the salt only seeds the page keys).
pub const MAX_CACHE_SALT_BYTES: usize = 4096;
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
    /// Penalties, logit bias and logprobs (`None`: all neutral).
    pub extras: Option<SamplingExtras>,
    /// SGLang's `return_logprob`: `Some(top_logprobs_num)`, else `None`.
    pub logprobs: Option<u8>,
}

/// Sampling items the device path does not apply yet.
pub const SAMPLING_REFUSED: &str = "Input logprobs, stop strings and constrained decoding are not available yet";

/// Most alternatives per generated token (`top_logprobs_num`), as the OpenAI front's `top_logprobs`.
pub const MAX_TOP_LOGPROBS: u8 = crate::serve_front::MAX_TOP_LOGPROBS;

/// The service's order: the optional `rid` check first, then `request_fields`, with
/// Python's messages. Unlike the Python service it accepts variable-length requests: EOS
/// and `stop_token_ids` end a request, after `min_new_tokens`.
pub fn parse_generate(body: &Value) -> Result<GenerateRequest, &'static str> {
    let rid = match body.as_object().and_then(|object| object.get("rid")) {
        None => None,
        Some(value) => Some(parse_rid(value)?.to_owned()),
    };
    let object = body.as_object().ok_or("A request object is required")?;
    let ids = object.get("input_ids");
    let sample = object.get("sampling_params");
    let rank = object.get("routed_dp_rank");
    let streaming = matches!(object.get("stream"), Some(Value::Bool(true)));
    let ids = match ids {
        Some(Value::Array(ids)) if streaming && !ids.is_empty() => ids,
        _ => return Err("Nonempty streaming input_ids are required"),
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
    let logprobs = parse_logprobs(object)?;
    // The worker computes the logprobs with the sampling extras (device path).
    let extras = match logprobs {
        Some(k) => Some(SamplingExtras { logprobs: Some(k), ..extras.unwrap_or_default() }),
        None => extras,
    };
    Ok(GenerateRequest { input_ids, max_new_tokens, routed_dp_rank, rid, ignore_eos, stop_token_ids, min_new_tokens, sampling, extras, logprobs })
}

/// SGLang's logprob fields: `return_logprob` (a boolean, default false) and, only with it,
/// `top_logprobs_num` (0 to [`MAX_TOP_LOGPROBS`], default 0; SGLang ignores it without
/// `return_logprob`, and so does this). Input logprobs are refused: `logprob_start_len` other than
/// SGLang's default (-1), `token_ids_logprob`, and text in the logprobs (this service has no
/// tokenizer).
fn parse_logprobs(object: &serde_json::Map<String, Value>) -> Result<Option<u8>, &'static str> {
    if object.get("token_ids_logprob").is_some_and(|v| !v.is_null())
        || object.get("return_text_in_logprobs").is_some_and(|v| !matches!(v, Value::Null | Value::Bool(false)))
    {
        return Err(SAMPLING_REFUSED);
    }
    match object.get("return_logprob") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => return Ok(None),
        Some(Value::Bool(true)) => {}
        Some(_) => return Err("return_logprob must be a boolean"),
    }
    if object.get("logprob_start_len").is_some_and(|v| !v.is_null() && exact_int(v) != Some(-1)) {
        return Err(SAMPLING_REFUSED);
    }
    match object.get("top_logprobs_num") {
        None | Some(Value::Null) => Ok(Some(0)),
        Some(value) => match exact_int(value) {
            Some(k) if (0..=i128::from(MAX_TOP_LOGPROBS)).contains(&k) => Ok(Some(k as u8)),
            _ => Err("top_logprobs_num must be an integer in [0, 20]"),
        },
    }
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

/// A float as Python's `json.dumps` writes it (`repr`): the shortest digits that round-trip, in
/// fixed notation for decimal exponents from -4 to 15 (with a ".0" when integral), otherwise in
/// scientific notation with a sign and at least two exponent digits. Non-finite values, which
/// JSON lacks, are written as null.
pub fn python_json_float(x: f64, out: &mut String) {
    if !x.is_finite() {
        out.push_str("null");
        return;
    }
    if x == 0.0 {
        out.push_str(if x.is_sign_negative() { "-0.0" } else { "0.0" });
        return;
    }
    let scientific = format!("{:e}", x.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("scientific notation");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let exponent: i32 = exponent.parse().expect("decimal exponent");
    if x < 0.0 {
        out.push('-');
    }
    if (-4..16).contains(&exponent) {
        if exponent < 0 {
            out.push_str("0.");
            out.extend(std::iter::repeat_n('0', (-exponent - 1) as usize));
            out.push_str(&digits);
        } else {
            let whole = exponent as usize + 1;
            if digits.len() <= whole {
                out.push_str(&digits);
                out.extend(std::iter::repeat_n('0', whole - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..whole]);
                out.push('.');
                out.push_str(&digits[whole..]);
            }
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push_str(&format!("e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.unsigned_abs()));
    }
}

/// The cumulative logprob lists of a `return_logprob` stream (SGLang's `meta_info` fields).
struct Logprobs {
    /// `top_logprobs_num`: with 0 the top lists are not reported.
    top: u8,
    /// `[logprob,token_id,null]` entries, comma-separated (the compact separators of the rest).
    tokens: String,
    /// Per generated token its `[[logprob,token_id,null],..]`, comma-separated.
    tops: String,
}

impl Logprobs {
    /// One generated token; `None` (the worker sent no logprob for it) is written as nulls.
    fn push(&mut self, token: u32, logprob: Option<&TokenLogprob>) {
        let entry = |out: &mut String, value: Option<f32>, id: u32| {
            out.push('[');
            match value {
                Some(value) => python_json_float(f64::from(value), out),
                None => out.push_str("null"),
            }
            out.push_str(&format!(",{id},null]"));
        };
        if !self.tokens.is_empty() {
            self.tokens.push(',');
            self.tops.push(',');
        }
        entry(&mut self.tokens, logprob.map(|lp| lp.logprob), token);
        match logprob {
            Some(lp) => {
                self.tops.push('[');
                for (i, &(id, value)) in lp.top.iter().take(usize::from(self.top)).enumerate() {
                    if i != 0 {
                        self.tops.push(',');
                    }
                    entry(&mut self.tops, Some(value), id);
                }
                self.tops.push(']');
            }
            None => self.tops.push_str("null"),
        }
    }

    /// The `meta_info` fields after the others, in SGLang's order.
    fn meta(&self, count: u32, text: &mut String) {
        text.push_str(",\"input_token_logprobs\":[],\"output_token_logprobs\":[");
        text.push_str(&self.tokens);
        text.push_str(&format!("],\"output_token_logprobs_length\":{count}"));
        if self.top > 0 {
            text.push_str(",\"input_top_logprobs\":[],\"output_top_logprobs\":[");
            text.push_str(&self.tops);
            text.push(']');
        }
    }
}

/// One streaming response: the cumulative `output_ids` text and token count, exactly as
/// `Channel` keeps them, and with `return_logprob` the cumulative logprob lists.
pub struct Channel {
    rid: Option<String>,
    prompt_tokens: usize,
    ids: String,
    count: u32,
    logprobs: Option<Logprobs>,
}

impl Channel {
    pub fn new(rid: Option<String>, prompt_tokens: usize) -> Self {
        Self::with_logprobs(rid, prompt_tokens, None)
    }

    /// A response of a request with `return_logprob` (`Some(top_logprobs_num)`).
    pub fn with_logprobs(rid: Option<String>, prompt_tokens: usize, logprobs: Option<u8>) -> Self {
        let logprobs = logprobs.map(|top| Logprobs { top, tokens: String::new(), tops: String::new() });
        Self { rid, prompt_tokens, ids: String::new(), count: 0, logprobs }
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    /// A generated token; `done` appends `[DONE]` in the same write.
    pub fn token(&mut self, dp_rank: u8, token: u32, done: bool) -> Vec<u8> {
        self.token_with_logprob(dp_rank, token, None, done)
    }

    /// [`Self::token`] with the worker's logprob of the token (only read with `return_logprob`).
    pub fn token_with_logprob(&mut self, dp_rank: u8, token: u32, logprob: Option<&TokenLogprob>, done: bool) -> Vec<u8> {
        if self.count != 0 {
            self.ids.push(',');
        }
        self.ids.push_str(&token.to_string());
        self.count += 1;
        if let Some(logprobs) = &mut self.logprobs {
            logprobs.push(token, logprob);
        }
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
        if let Some(logprobs) = &self.logprobs {
            logprobs.meta(self.count, &mut text);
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
        if let Some(logprobs) = &self.logprobs {
            logprobs.meta(self.count, &mut text);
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
            ",\"finish_reason\":{{\"type\":\"abort\"}},\"completion_tokens\":{},\"prompt_tokens\":{}",
            self.count, self.prompt_tokens
        ));
        if let Some(logprobs) = &self.logprobs {
            logprobs.meta(self.count, &mut text);
        }
        text.push_str("}}");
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
