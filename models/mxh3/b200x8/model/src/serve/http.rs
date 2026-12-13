//! The server's HTTP/1.1 layer, CUDA-free: requests with headers (keep-alive, `Expect: 100-continue`,
//! chunked bodies), responses with a streamed file body, SGLang 0.5.23's multipart form surface of
//! `POST /v1/videos` turned into the JSON body the admission reads, and the Prometheus registry behind
//! `/metrics`. English-only code.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::Mutex;

/// The largest request body (JSON with inline `data:` media, or a multipart form).
pub const MAX_BODY: usize = 64 << 20;
const MAX_HEAD: usize = 1 << 20;

pub struct Request {
    pub method: String,
    /// path with the query string
    pub path: String,
    pub http11: bool,
    /// header names lower-cased, in arrival order
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
    /// HTTP/1.1 keeps the connection unless `Connection: close`; HTTP/1.0 only with `keep-alive`.
    pub fn keep_alive(&self) -> bool {
        let c = self.header("connection").map(|v| v.to_ascii_lowercase()).unwrap_or_default();
        let has = |t: &str| c.split(',').any(|x| x.trim() == t);
        if self.http11 { !has("close") } else { has("keep-alive") }
    }
    pub fn content_type(&self) -> String {
        self.header("content-type").unwrap_or("").to_ascii_lowercase()
    }
}

/// Why a request could not be read; `status` is the response to send (0: just close).
#[derive(Debug)]
pub struct ReadError {
    pub status: u16,
    pub detail: String,
}

fn rerr(status: u16, detail: impl Into<String>) -> ReadError {
    ReadError { status, detail: detail.into() }
}

/// Reads one request from a connection that may carry several. `carry` holds bytes already read past the
/// previous request. Ok(None): the peer closed (or went idle) between requests.
pub fn read_request<S: Read + Write>(stream: &mut S, carry: &mut Vec<u8>) -> Result<Option<Request>, ReadError> {
    let mut tmp = [0u8; 16384];
    let head_end = loop {
        if let Some(i) = carry.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        if carry.len() > MAX_HEAD {
            return Err(rerr(431, "request head too large"));
        }
        let n = match stream.read(&mut tmp) {
            Ok(n) => n,
            Err(e) if carry.is_empty() && matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                return Ok(None);
            }
            Err(e) => return Err(rerr(0, format!("read: {e}"))),
        };
        if n == 0 {
            return if carry.is_empty() { Ok(None) } else { Err(rerr(0, "connection closed in the request head")) };
        }
        carry.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&carry[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let first: Vec<&str> = lines.next().unwrap_or("").split(' ').collect();
    if first.len() != 3 || !first[2].starts_with("HTTP/1.") {
        return Err(rerr(400, "bad request line"));
    }
    let http11 = first[2] != "HTTP/1.0";
    let mut headers = Vec::new();
    for l in lines.filter(|l| !l.is_empty()) {
        let Some((k, v)) = l.split_once(':') else {
            return Err(rerr(400, "bad header line"));
        };
        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
    }
    let mut req = Request { method: first[0].to_string(), path: first[1].to_string(), http11, headers, body: Vec::new() };
    carry.drain(..head_end);
    let chunked = req.header("transfer-encoding").is_some_and(|t| t.to_ascii_lowercase().contains("chunked"));
    let len = match req.header("content-length") {
        Some(v) if !chunked => v.parse::<usize>().map_err(|_| rerr(400, "bad content-length"))?,
        _ => 0,
    };
    if len > MAX_BODY {
        return Err(rerr(413, format!("request body exceeds {MAX_BODY} bytes")));
    }
    if (len > 0 || chunked) && req.header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) && carry.is_empty() {
        stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").map_err(|e| rerr(0, format!("write: {e}")))?;
    }
    let mut fill = |carry: &mut Vec<u8>, want: usize| -> Result<(), ReadError> {
        while carry.len() < want {
            let n = stream.read(&mut tmp).map_err(|e| rerr(0, format!("read: {e}")))?;
            if n == 0 {
                return Err(rerr(0, "connection closed in the request body"));
            }
            carry.extend_from_slice(&tmp[..n]);
        }
        Ok(())
    };
    if chunked {
        loop {
            let line_end = loop {
                if let Some(i) = carry.windows(2).position(|w| w == b"\r\n") {
                    break i;
                }
                if carry.len() > 4096 {
                    return Err(rerr(400, "bad chunk header"));
                }
                let have = carry.len();
                fill(carry, have + 1)?;
            };
            let size_txt = String::from_utf8_lossy(&carry[..line_end]).into_owned();
            let size = usize::from_str_radix(size_txt.split(';').next().unwrap_or("").trim(), 16)
                .map_err(|_| rerr(400, "bad chunk size"))?;
            carry.drain(..line_end + 2);
            if size == 0 {
                // trailers until the empty line
                loop {
                    let have = carry.len();
                    if let Some(i) = carry.windows(2).position(|w| w == b"\r\n") {
                        carry.drain(..i + 2);
                        if i == 0 {
                            break;
                        }
                    } else {
                        fill(carry, have + 1)?;
                    }
                }
                break;
            }
            if req.body.len() + size > MAX_BODY {
                return Err(rerr(413, format!("request body exceeds {MAX_BODY} bytes")));
            }
            fill(carry, size + 2)?;
            req.body.extend_from_slice(&carry[..size]);
            carry.drain(..size + 2);
        }
    } else {
        fill(carry, len)?;
        req.body = carry.drain(..len).collect();
    }
    Ok(Some(req))
}

pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

pub enum Body {
    Bytes(Vec<u8>),
    /// a file streamed from disk, with its length
    File(std::fs::File, u64),
}

/// Writes a response; `keep` says whether the connection stays open (else `Connection: close`).
pub fn write_response(stream: &mut impl Write, status: u16, ctype: &str, extra: &[(&str, String)], body: Body,
                      keep: bool) -> std::io::Result<()> {
    let len = match &body {
        Body::Bytes(b) => b.len() as u64,
        Body::File(_, n) => *n,
    };
    let mut head = format!("HTTP/1.1 {status} {}\r\n", reason(status));
    if !ctype.is_empty() {
        head.push_str(&format!("content-type: {ctype}\r\n"));
    }
    head.push_str(&format!("content-length: {len}\r\n"));
    for (k, v) in extra {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str(if keep { "connection: keep-alive\r\n\r\n" } else { "connection: close\r\n\r\n" });
    stream.write_all(head.as_bytes())?;
    match body {
        Body::Bytes(b) => stream.write_all(&b)?,
        Body::File(f, n) => {
            let copied = std::io::copy(&mut f.take(n), stream)?;
            if copied != n {
                return Err(std::io::Error::other("file shorter than its length"));
            }
        }
    }
    stream.flush()
}

/// `{"detail": "<text>"}` (FastAPI's HTTPException body).
pub fn detail(msg: &str) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({ "detail": msg })).unwrap()
}

/// Starlette's `FileResponse` header for a download.
pub fn content_disposition(file_name: &str) -> String {
    if file_name.bytes().all(|b| b.is_ascii_graphic() && b != b'"' && b != b'\\') {
        format!("attachment; filename=\"{file_name}\"")
    } else {
        let enc: String = file_name.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            (b as char).to_string()
        } else {
            format!("%{b:02X}")
        }).collect();
        format!("attachment; filename*=utf-8''{enc}")
    }
}

// ---------------------------------------------------------------- multipart

pub struct Part {
    pub name: String,
    pub filename: Option<String>,
    pub data: Vec<u8>,
}

fn boundary_of(content_type: &str) -> Option<String> {
    content_type.split(';').map(str::trim).find_map(|p| {
        let (k, v) = p.split_once('=')?;
        k.trim().eq_ignore_ascii_case("boundary").then(|| v.trim().trim_matches('"').to_string())
    })
}

fn param(disposition: &str, key: &str) -> Option<String> {
    disposition.split(';').map(str::trim).find_map(|p| {
        let (k, v) = p.split_once('=')?;
        (k.trim() == key).then(|| v.trim().trim_matches('"').to_string())
    })
}

/// Parses a multipart/form-data body (RFC 7578).
pub fn parse_multipart(content_type: &str, body: &[u8]) -> Result<Vec<Part>, String> {
    let b = boundary_of(content_type).ok_or("multipart body without a boundary")?;
    let delim = format!("--{b}").into_bytes();
    let find = |hay: &[u8], from: usize, needle: &[u8]| -> Option<usize> {
        hay.get(from..)?.windows(needle.len()).position(|w| w == needle).map(|i| i + from)
    };
    let mut at = find(body, 0, &delim).ok_or("multipart body without its first boundary")? + delim.len();
    let mut parts = Vec::new();
    loop {
        if body.get(at..at + 2) == Some(b"--") {
            return Ok(parts);
        }
        if body.get(at..at + 2) != Some(b"\r\n") {
            return Err("malformed multipart boundary line".into());
        }
        at += 2;
        let head_end = find(body, at, b"\r\n\r\n").ok_or("multipart part without headers")?;
        let head = String::from_utf8_lossy(&body[at..head_end]).into_owned();
        let mut name = None;
        let mut filename = None;
        for l in head.split("\r\n") {
            if let Some((k, v)) = l.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-disposition") {
                    name = param(v, "name");
                    filename = param(v, "filename");
                }
            }
        }
        let start = head_end + 4;
        let mut close = b"\r\n".to_vec();
        close.extend_from_slice(&delim);
        let end = find(body, start, &close).ok_or("multipart part without its closing boundary")?;
        parts.push(Part { name: name.ok_or("multipart part without a name")?, filename, data: body[start..end].to_vec() });
        at = end + close.len();
    }
}

/// How a multipart field is typed in SGLang's `create_video` signature.
#[derive(Clone, Copy, PartialEq, Debug)]
enum FormType {
    Int,
    Float,
    Bool,
    /// taken as text, never JSON-decoded (prompt, task_type, negative_prompt)
    Text,
    /// JSON-decoded when it parses, else the string
    Value,
}

/// The `Form(...)` text fields of `create_video` (SGLang 0.5.23 `video_api.py`), in its order.
const FORM_FIELDS: &[(&str, FormType)] = &[
    ("prompt", FormType::Text), ("enhance_prompt", FormType::Bool), ("reference_url", FormType::Value),
    ("video_url", FormType::Value), ("video_path", FormType::Value), ("model", FormType::Value),
    ("task_type", FormType::Text), ("n", FormType::Int), ("num_outputs_per_prompt", FormType::Int),
    ("seconds", FormType::Int), ("size", FormType::Value), ("fps", FormType::Int), ("num_frames", FormType::Int),
    ("width", FormType::Int), ("height", FormType::Int), ("seed", FormType::Int), ("generator_device", FormType::Value),
    ("negative_prompt", FormType::Text), ("guidance_scale", FormType::Float), ("guidance_scale_2", FormType::Float),
    ("true_cfg_scale", FormType::Float), ("num_inference_steps", FormType::Int), ("max_sequence_length", FormType::Int),
    ("flow_shift", FormType::Float), ("enable_teacache", FormType::Bool), ("enable_frame_interpolation", FormType::Bool),
    ("frame_interpolation_exp", FormType::Int), ("frame_interpolation_scale", FormType::Float),
    ("frame_interpolation_model_path", FormType::Value), ("enable_upscaling", FormType::Bool),
    ("upscaling_model_path", FormType::Value), ("upscaling_scale", FormType::Int), ("output_quality", FormType::Value),
    ("output_compression", FormType::Int), ("x264_preset", FormType::Value), ("output_path", FormType::Value),
    ("perf_dump_path", FormType::Value),
];

/// `VideoGenerationsRequest.model_fields` (SGLang 0.5.23 protocol.py).
const REQUEST_FIELDS: &[&str] = &[
    "prompt", "enhance_prompt", "input_reference", "reference_url", "video_path", "video_url", "task_type", "model", "n",
    "num_outputs_per_prompt", "seconds", "size", "fps", "num_frames", "seed", "generator_device", "width", "height",
    "num_inference_steps", "guidance_scale", "guidance_scale_2", "true_cfg_scale", "negative_prompt",
    "max_sequence_length", "flow_shift", "enable_teacache", "enable_frame_interpolation", "frame_interpolation_exp",
    "frame_interpolation_scale", "frame_interpolation_model_path", "enable_upscaling", "upscaling_model_path",
    "upscaling_scale", "output_quality", "output_compression", "x264_preset", "output_path", "diffusers_kwargs",
    "perf_dump_path", "profile", "num_profiled_timesteps", "profile_all_stages",
];

/// `_MULTIPART_EXTRA_FORM_FIELDS` plus the MiniMax H3 sampling params' declared request extras.
const EXTRA_FIELDS: &[&str] = &[
    "attention_backend_override", "cache_dit_params", "cfg_gate_step", "enable_cache_dit", "quality",
    "skip_softmax_params", "task", "conditions", "target", "audio_flow_shift", "audio_guidance_scale", "output_mode",
    "imgvid_cond_noise_aug_for_inference", "audio_cond_noise_aug_for_inference", "reference_resize_mode",
];

/// A multipart POST that cannot become a request.
#[derive(Debug, PartialEq)]
pub enum FormError {
    /// 400 `{"detail": ...}`
    Bad(String),
    /// 422 with FastAPI's validation body
    Unprocessable(Vec<u8>),
}

fn json_or_text(s: &str) -> serde_json::Value {
    serde_json::from_str(s).unwrap_or_else(|_| serde_json::Value::String(s.to_string()))
}

/// pydantic's lax str -> int / float / bool, as FastAPI applies it to a `Form` field.
fn coerce(name: &str, t: FormType, raw: &str) -> Result<serde_json::Value, serde_json::Value> {
    let s = raw.trim();
    let fail = |ty: &str, msg: &str| serde_json::json!({ "type": ty, "loc": ["body", name], "msg": msg, "input": raw });
    match t {
        FormType::Int => {
            if let Ok(v) = s.parse::<i64>() {
                return Ok(v.into());
            }
            match s.parse::<f64>() {
                Ok(f) if f.is_finite() && f.fract() == 0.0 && f.abs() < 9.2e18 => Ok((f as i64).into()),
                Ok(f) if f.is_finite() => Err(fail("int_from_float",
                    "Input should be a valid integer, got a number with a fractional part")),
                _ => Err(fail("int_parsing", "Input should be a valid integer, unable to parse string as an integer")),
            }
        }
        FormType::Float => s.parse::<f64>().ok().and_then(|f| serde_json::Number::from_f64(f).map(Into::into))
            .ok_or_else(|| fail("float_parsing", "Input should be a valid number, unable to parse string as a number")),
        FormType::Bool => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "t" | "true" | "y" | "yes" => Ok(true.into()),
            "0" | "off" | "f" | "false" | "n" | "no" => Ok(false.into()),
            _ => Err(fail("bool_parsing", "Input should be a valid boolean, unable to interpret input")),
        },
        FormType::Text => Ok(raw.into()),
        FormType::Value => Ok(json_or_text(raw)),
    }
}

/// SGLang's `promote extra_params`: a nested `extra_params` object fills absent top-level keys.
fn flatten_extra_params(mut v: serde_json::Map<String, serde_json::Value>) -> serde_json::Map<String, serde_json::Value> {
    let ep = match v.remove("extra_params") {
        Some(serde_json::Value::String(s)) => serde_json::from_str(&s).ok(),
        other => other,
    };
    if let Some(serde_json::Value::Object(ep)) = ep {
        for (k, val) in ep {
            v.entry(k).or_insert(val);
        }
    }
    v
}

/// SGLang 0.5.23's multipart `POST /v1/videos` as the JSON body of the same request: its typed form fields
/// (422 on a bad int / float / bool), `extra_body` / `extra_params` (400 on bad JSON), the declared extra fields
/// JSON-decoded when they parse, undeclared fields dropped. Uploaded files are not read (the MiniMax H3 stages take
/// media only from `conditions[i].uri`), so `input_reference` stays null.
pub fn form_to_json(parts: &[Part]) -> Result<Vec<u8>, FormError> {
    let text = |name: &str| -> Option<String> {
        parts.iter().rev().find(|p| p.name == name && p.filename.is_none())
            .map(|p| String::from_utf8_lossy(&p.data).into_owned())
            // FastAPI treats an empty form value as absent
            .filter(|s| !s.is_empty())
    };
    if text("prompt").is_none() {
        return Err(FormError::Bad("prompt is required".into()));
    }
    let mut extra = serde_json::Map::new();
    if let Some(eb) = text("extra_body") {
        match serde_json::from_str::<serde_json::Value>(&eb) {
            Ok(serde_json::Value::Object(m)) => extra = flatten_extra_params(m),
            Ok(_) => {}
            Err(_) => return Err(FormError::Bad("extra_body is not valid JSON".into())),
        }
    }
    if let Some(ep) = text("extra_params") {
        match serde_json::from_str::<serde_json::Value>(&ep) {
            Ok(v) => {
                let mut m = serde_json::Map::new();
                m.insert("extra_params".into(), v);
                extra.extend(flatten_extra_params(m));
            }
            Err(_) => return Err(FormError::Bad("extra_params is not valid JSON".into())),
        }
    }
    for key in REQUEST_FIELDS.iter().chain(EXTRA_FIELDS) {
        if let Some(v) = text(key) {
            extra.insert(key.to_string(), json_or_text(&v));
        }
    }
    let declared = |k: &str| REQUEST_FIELDS.contains(&k) || EXTRA_FIELDS.contains(&k);
    extra.retain(|k, _| declared(k));

    let mut errors = Vec::new();
    let mut typed = BTreeMap::new();
    for (name, t) in FORM_FIELDS {
        if let Some(raw) = text(name) {
            match coerce(name, *t, &raw) {
                Ok(v) => {
                    typed.insert(*name, v);
                }
                Err(e) => errors.push(e),
            }
        }
    }
    if !errors.is_empty() {
        return Err(FormError::Unprocessable(serde_json::to_vec(&serde_json::json!({ "detail": errors })).unwrap()));
    }
    let pick = |name: &str| -> serde_json::Value {
        typed.get(name).cloned().or_else(|| extra.get(name).cloned()).unwrap_or(serde_json::Value::Null)
    };
    let mut out = serde_json::Map::new();
    out.insert("prompt".into(), typed["prompt"].clone());
    out.insert("enhance_prompt".into(), match pick("enhance_prompt") {
        serde_json::Value::Null | serde_json::Value::Bool(false) => false.into(),
        v => v,
    });
    out.insert("input_reference".into(), serde_json::Value::Null);
    for name in ["video_path", "video_url", "model", "task_type", "num_outputs_per_prompt", "size", "fps", "num_frames",
                 "width", "height", "seed", "negative_prompt", "num_inference_steps", "guidance_scale",
                 "guidance_scale_2", "true_cfg_scale", "max_sequence_length", "flow_shift", "enable_teacache",
                 "enable_frame_interpolation", "frame_interpolation_exp", "frame_interpolation_scale",
                 "frame_interpolation_model_path", "enable_upscaling", "upscaling_model_path", "upscaling_scale",
                 "output_compression", "x264_preset", "output_quality", "output_path", "perf_dump_path", "diffusers_kwargs"] {
        out.insert(name.into(), pick(name));
    }
    // Form defaults: n=1, generator_device="cuda"; `seconds or 4`
    out.insert("n".into(), typed.get("n").cloned().unwrap_or(1.into()));
    out.insert("generator_device".into(), typed.get("generator_device").cloned().unwrap_or("cuda".into()));
    out.insert("seconds".into(), match pick("seconds") {
        serde_json::Value::Null => 4.into(),
        v if v == serde_json::json!(0) => 4.into(),
        v => v,
    });
    for (k, v) in extra {
        if !REQUEST_FIELDS.contains(&k.as_str()) {
            out.insert(k, v);
        }
    }
    Ok(serde_json::to_vec(&serde_json::Value::Object(out)).unwrap())
}

// ---------------------------------------------------------------- metrics

/// Latency buckets in seconds (SGLang's request-latency range, 10 ms .. 20 min).
pub const BUCKETS: &[f64] = &[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0,
                              600.0, 1200.0];

#[derive(Default)]
struct Hist {
    counts: Vec<u64>,
    sum: f64,
    n: u64,
}

#[derive(Default)]
struct Inner {
    counters: BTreeMap<(String, String), f64>,
    gauges: BTreeMap<(String, String), f64>,
    hists: BTreeMap<(String, String), Hist>,
    help: BTreeMap<String, (&'static str, String)>,
}

/// A small Prometheus registry: counters, gauges and fixed-bucket histograms keyed by name + label set.
#[derive(Default)]
pub struct Metrics {
    inner: Mutex<Inner>,
}

fn label_text(labels: &[(&str, &str)]) -> String {
    labels.iter().map(|(k, v)| format!("{k}=\"{}\"", v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")))
        .collect::<Vec<_>>().join(",")
}

impl Metrics {
    pub fn describe(&self, name: &str, kind: &'static str, help: &str) {
        self.inner.lock().unwrap().help.insert(name.into(), (kind, help.into()));
    }
    pub fn inc(&self, name: &str, labels: &[(&str, &str)], by: f64) {
        *self.inner.lock().unwrap().counters.entry((name.into(), label_text(labels))).or_default() += by;
    }
    pub fn set(&self, name: &str, labels: &[(&str, &str)], v: f64) {
        self.inner.lock().unwrap().gauges.insert((name.into(), label_text(labels)), v);
    }
    pub fn observe(&self, name: &str, labels: &[(&str, &str)], v: f64) {
        let mut g = self.inner.lock().unwrap();
        let h = g.hists.entry((name.into(), label_text(labels))).or_default();
        if h.counts.is_empty() {
            h.counts = vec![0; BUCKETS.len()];
        }
        for (i, b) in BUCKETS.iter().enumerate() {
            if v <= *b {
                h.counts[i] += 1;
            }
        }
        h.sum += v;
        h.n += 1;
    }
    /// The text exposition format (version 0.0.4).
    pub fn render(&self) -> String {
        let g = self.inner.lock().unwrap();
        let mut out = String::new();
        let mut names: Vec<&String> = g.help.keys().collect();
        names.sort();
        let join = |l: &str, more: &str| match (l.is_empty(), more.is_empty()) {
            (true, true) => String::new(),
            (true, false) => format!("{{{more}}}"),
            (false, true) => format!("{{{l}}}"),
            (false, false) => format!("{{{l},{more}}}"),
        };
        for name in names {
            let (kind, help) = &g.help[name];
            out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n"));
            let src = match *kind {
                "counter" => &g.counters,
                "gauge" => &g.gauges,
                _ => {
                    for ((n, l), h) in g.hists.iter().filter(|((n, _), _)| n == name) {
                        for (i, b) in BUCKETS.iter().enumerate() {
                            out.push_str(&format!("{n}_bucket{} {}\n", join(l, &format!("le=\"{b}\"")), h.counts[i]));
                        }
                        out.push_str(&format!("{n}_bucket{} {}\n", join(l, "le=\"+Inf\""), h.n));
                        out.push_str(&format!("{n}_sum{} {}\n{n}_count{} {}\n", join(l, ""), h.sum, join(l, ""), h.n));
                    }
                    continue;
                }
            };
            for ((n, l), v) in src.iter().filter(|((n, _), _)| n == name) {
                out.push_str(&format!("{n}{} {v}\n", join(l, "")));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A duplex test stream: reads from `input`, collects writes.
    struct Duplex {
        input: Cursor<Vec<u8>>,
        out: Vec<u8>,
    }
    impl Read for Duplex {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            self.input.read(b)
        }
    }
    impl Write for Duplex {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.out.extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    fn duplex(s: &[u8]) -> Duplex {
        Duplex { input: Cursor::new(s.to_vec()), out: Vec::new() }
    }

    #[test]
    fn keep_alive_pipelined_and_chunked() {
        let mut d = duplex(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\nPOST /v1/videos HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\
                             Connection: close\r\n\r\n3\r\nabc\r\n2;x=1\r\nde\r\n0\r\n\r\n");
        let mut carry = Vec::new();
        let a = read_request(&mut d, &mut carry).unwrap().unwrap();
        assert_eq!((a.method.as_str(), a.path.as_str(), a.keep_alive()), ("GET", "/health", true));
        let b = read_request(&mut d, &mut carry).unwrap().unwrap();
        assert_eq!((b.body.as_slice(), b.keep_alive()), (&b"abcde"[..], false));
        assert!(read_request(&mut d, &mut carry).unwrap().is_none());
    }

    #[test]
    fn expect_continue_and_limits() {
        let mut d = duplex(b"POST /v1/videos HTTP/1.1\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\nhi");
        let mut carry = Vec::new();
        // the body is already buffered here, so no 100 goes out; a bare head gets one
        assert_eq!(read_request(&mut d, &mut carry).unwrap().unwrap().body, b"hi");
        let mut d = duplex(b"POST /v1/videos HTTP/1.0\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\n");
        let mut carry = Vec::new();
        assert!(read_request(&mut d, &mut carry).is_err(), "closed in the body");
        assert!(d.out.starts_with(b"HTTP/1.1 100 Continue"));
        let big = format!("POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n", MAX_BODY + 1);
        assert_eq!(read_request(&mut duplex(big.as_bytes()), &mut Vec::new()).err().unwrap().status, 413);
        assert_eq!(read_request(&mut duplex(b"GARBAGE\r\n\r\n"), &mut Vec::new()).err().unwrap().status, 400);
    }

    #[test]
    fn response_streams_a_file() {
        let p = std::env::temp_dir().join(format!("mxh3-http-{}.bin", std::process::id()));
        std::fs::write(&p, b"0123456789").unwrap();
        let mut out = Vec::new();
        write_response(&mut out, 200, "video/mp4", &[("content-disposition", content_disposition("a.mp4"))],
                       Body::File(std::fs::File::open(&p).unwrap(), 10), true).unwrap();
        let s = String::from_utf8(out).unwrap();
        assert!(s.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(s.contains("content-length: 10\r\n") && s.contains("attachment; filename=\"a.mp4\""));
        assert!(s.ends_with("\r\n\r\n0123456789"));
        assert_eq!(content_disposition("é.mp4"), "attachment; filename*=utf-8''%C3%A9.mp4");
        let _ = std::fs::remove_file(&p);
    }

    fn form(fields: &[(&str, &str)]) -> (String, Vec<u8>) {
        let mut b = Vec::new();
        for (k, v) in fields {
            b.extend_from_slice(format!("--XyZ\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
        }
        b.extend_from_slice(b"--XyZ\r\nContent-Disposition: form-data; name=\"input_reference\"; filename=\"a.png\"\r\n\
                             Content-Type: image/png\r\n\r\n\x89PNG\r\n--XyZ--\r\n");
        ("multipart/form-data; boundary=XyZ".into(), b)
    }

    #[test]
    fn multipart_becomes_the_json_request() {
        let (ct, body) = form(&[("prompt", "{\"not\": \"decoded\"}"), ("task", "t2va"), ("n", " 2 "),
            ("target", "{\"short_edge\": 768, \"aspect_ratio\": \"16:9\", \"duration_seconds\": 5}"),
            ("conditions", "[]"), ("seconds", ""), ("undeclared", "x"), ("extra_body", "{\"seed\": 7, \"quality\": \"exact\"}")]);
        let parts = parse_multipart(&ct, &body).unwrap();
        assert_eq!(parts.len(), 9);
        assert_eq!(parts[8].filename.as_deref(), Some("a.png"));
        let v: serde_json::Value = serde_json::from_slice(&form_to_json(&parts).unwrap()).unwrap();
        assert_eq!(v["prompt"], "{\"not\": \"decoded\"}");
        assert_eq!(v["task"], "t2va");
        assert_eq!(v["n"], 2);
        assert_eq!(v["seconds"], 4);
        assert_eq!(v["seed"], 7);
        assert_eq!(v["quality"], "exact");
        assert_eq!(v["target"]["duration_seconds"], 5);
        assert_eq!(v["generator_device"], "cuda");
        assert_eq!(v["input_reference"], serde_json::Value::Null);
        assert!(v.get("undeclared").is_none());
    }

    #[test]
    fn multipart_errors_follow_fastapi() {
        let (ct, body) = form(&[("task", "t2va")]);
        assert_eq!(form_to_json(&parse_multipart(&ct, &body).unwrap()), Err(FormError::Bad("prompt is required".into())));
        let (ct, body) = form(&[("prompt", "a"), ("extra_body", "{")]);
        assert_eq!(form_to_json(&parse_multipart(&ct, &body).unwrap()),
                   Err(FormError::Bad("extra_body is not valid JSON".into())));
        let (ct, body) = form(&[("prompt", "a"), ("n", "two"), ("seed", "1.5"), ("enable_teacache", "maybe")]);
        let Err(FormError::Unprocessable(b)) = form_to_json(&parse_multipart(&ct, &body).unwrap()) else { panic!() };
        let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
        let types: Vec<&str> = v["detail"].as_array().unwrap().iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(types, ["int_parsing", "int_from_float", "bool_parsing"]);
        assert_eq!(v["detail"][0]["loc"], serde_json::json!(["body", "n"]));
        assert!(parse_multipart("multipart/form-data", b"").is_err());
    }

    #[test]
    fn metrics_text_format() {
        let m = Metrics::default();
        m.describe("x_total", "counter", "things");
        m.describe("x_seconds", "histogram", "time");
        m.describe("x_queue", "gauge", "depth");
        m.inc("x_total", &[("phase", "queue")], 1.0);
        m.inc("x_total", &[("phase", "queue")], 1.0);
        m.set("x_queue", &[], 3.0);
        m.observe("x_seconds", &[("stage", "loop")], 0.3);
        let t = m.render();
        assert!(t.contains("# TYPE x_total counter\nx_total{phase=\"queue\"} 2\n"));
        assert!(t.contains("x_queue 3\n"));
        assert!(t.contains("x_seconds_bucket{stage=\"loop\",le=\"0.25\"} 0\n"));
        assert!(t.contains("x_seconds_bucket{stage=\"loop\",le=\"0.5\"} 1\n"));
        assert!(t.contains("x_seconds_bucket{stage=\"loop\",le=\"+Inf\"} 1\nx_seconds_sum{stage=\"loop\"} 0.3\n"));
    }
}
