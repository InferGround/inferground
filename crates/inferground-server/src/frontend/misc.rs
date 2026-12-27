//! Query endpoints: models, tokenize/detokenize, health, metrics, server
//! info, abort.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use inferground_backend::{Health, ModelBackend, Sampling};
use serde_json::{json, Value};

use super::gen::{GenParams, Generation, Step};
use super::{error_response, App};

fn model_card<B: ModelBackend>(app: &App<B>) -> Value {
    json!({"id": app.opts.served_model_name, "object": "model", "created": app.created_unix,
           "owned_by": "inferground", "root": app.opts.served_model_name, "max_model_len": app.opts.max_model_len})
}

pub(crate) async fn models<B: ModelBackend>(State(app): State<Arc<App<B>>>) -> Response {
    axum::Json(json!({"object": "list", "data": [model_card(&app)]})).into_response()
}

pub(crate) async fn model<B: ModelBackend>(State(app): State<Arc<App<B>>>, Path(id): Path<String>) -> Response {
    if id == app.opts.served_model_name {
        axum::Json(model_card(&app)).into_response()
    } else {
        error_response(404, format!("The model `{id}` does not exist"))
    }
}

/// `/tokenize`: `{"prompt": str | [str], "add_special_tokens": bool}` or
/// `{"messages": [...]}` (chat template applied).
pub(crate) async fn tokenize<B: ModelBackend>(State(app): State<Arc<App<B>>>, body: Bytes) -> Response {
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return error_response(400, format!("invalid request body: {e}")),
    };
    let codec = &app.format.codec;
    let add_special = v.get("add_special_tokens").and_then(|b| b.as_bool());
    let enc = |text: &str, special: bool| codec.encode(text, special).map_err(|e| e.to_string());
    let tokens: Result<Value, String> = if v.get("messages").is_some_and(|m| m.is_array()) {
        // Rendered exactly like a chat request (tools, kwargs, generation prompt).
        super::codec::render_chat_blocking(codec, v.clone()).await.1.map_err(|e| e.to_string()).map(|r| json!(r.token_ids))
    } else {
        match v.get("prompt") {
            Some(Value::String(s)) => enc(s, add_special.unwrap_or(true)).map(|t| json!(t)),
            Some(Value::Array(a)) => a
                .iter()
                .map(|x| x.as_str().ok_or_else(|| "prompt array must hold strings".to_string()).and_then(|s| enc(s, add_special.unwrap_or(true))))
                .collect::<Result<Vec<_>, _>>()
                .map(|t| json!(t)),
            _ => Err("`prompt` or `messages` is required".into()),
        }
    };
    match tokens {
        Ok(t) => {
            let count = match &t {
                Value::Array(a) if a.first().is_some_and(|x| x.is_array()) => {
                    json!(a.iter().map(|x| x.as_array().map(|y| y.len()).unwrap_or(0)).collect::<Vec<_>>())
                }
                Value::Array(a) => json!(a.len()),
                _ => json!(0),
            };
            axum::Json(json!({"tokens": t, "count": count, "max_model_len": app.opts.max_model_len})).into_response()
        }
        Err(e) => error_response(400, e),
    }
}

/// `/detokenize`: `{"tokens": [ids]}` -> `{"text": ...}`.
pub(crate) async fn detokenize<B: ModelBackend>(State(app): State<Arc<App<B>>>, body: Bytes) -> Response {
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return error_response(400, format!("invalid request body: {e}")),
    };
    let Some(ids) = v.get("tokens").and_then(|t| t.as_array()) else {
        return error_response(400, "`tokens` is required");
    };
    let ids: Option<Vec<u32>> = ids.iter().map(|x| x.as_u64().map(|n| n as u32)).collect();
    let Some(ids) = ids else { return error_response(400, "`tokens` must be non-negative integers") };
    let skip = v.get("skip_special_tokens").and_then(|b| b.as_bool()).unwrap_or(false);
    match app.format.codec.decode(&ids, skip) {
        Ok(text) => axum::Json(json!({"text": text})).into_response(),
        Err(e) => error_response(400, e.to_string()),
    }
}

pub(crate) async fn health<B: ModelBackend>(State(app): State<Arc<App<B>>>) -> Response {
    if !app.warm.load(Ordering::SeqCst) && matches!(app.backend.health(), Health::Ready) {
        return (StatusCode::SERVICE_UNAVAILABLE, "warming up").into_response();
    }
    match app.backend.health() {
        Health::Ready if !app.draining.load(Ordering::SeqCst) => StatusCode::OK.into_response(),
        Health::Ready => (StatusCode::SERVICE_UNAVAILABLE, "draining").into_response(),
        Health::Starting => (StatusCode::SERVICE_UNAVAILABLE, "starting").into_response(),
        Health::Failed(why) => (StatusCode::SERVICE_UNAVAILABLE, format!("failed: {why}")).into_response(),
    }
}

/// Parameters of a short greedy probe (`/health_generate`, warmup).
pub(crate) fn probe_params<B: ModelBackend>(app: &App<B>, text: &str, max_new_tokens: u32) -> GenParams {
    let mut ids = match app.format.codec.encode(text, true) {
        Ok(ids) if !ids.is_empty() => ids,
        _ => vec![0],
    };
    // Backends that do not yet take every prompt length name one they do
    // accept; repeat the probe text up to it.
    let max_len = app.backend.capabilities().max_model_len;
    if let Some(n) = app.backend.warmup_input_len().filter(|&n| n > 0 && n < max_len) {
        let base = ids.clone();
        ids = base.iter().copied().cycle().take(n as usize).collect();
    }
    let max_new_tokens = max_new_tokens.min(max_len.saturating_sub(ids.len() as u32)).max(1);
    GenParams {
        input_ids: ids,
        max_new_tokens,
        min_new_tokens: 0,
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
        sampling: Sampling::GREEDY,
        logprobs: None,
        grammar: None,
        skip_special_tokens: true,
        no_stop_trim: false,
        cache_salt: None,
        routed_dp_rank: None,
        mm: Vec::new(),
    }
}

/// Why a probe did not complete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ProbeError {
    /// The backend refused the request itself at admission (`Invalid` or
    /// `TooLong`, e.g. a prompt length it does not take yet): nothing ran.
    /// `Busy` is not a rejection of the request and counts as `Failed`.
    Rejected(String),
    /// The request was admitted and then failed or timed out.
    Failed(String),
}

impl std::fmt::Display for ProbeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProbeError::Rejected(m) => write!(f, "rejected: {m}"),
            ProbeError::Failed(m) => write!(f, "{m}"),
        }
    }
}

/// Run a probe to completion.
pub(crate) async fn run_probe<B: ModelBackend>(app: &Arc<App<B>>, id_prefix: &str, p: GenParams, timeout: Duration) -> Result<(), ProbeError> {
    let id = app.new_id(id_prefix);
    let mut g = Generation::start(app, id, p).map_err(|r| match r {
        inferground_backend::Reject::Busy => ProbeError::Failed(r.to_string()),
        other => ProbeError::Rejected(other.to_string()),
    })?;
    let r = tokio::time::timeout(timeout, async {
        loop {
            match g.next().await {
                Some(Step::Done { finish: super::gen::FinishOut::Error(e), .. }) => return Err(ProbeError::Failed(e)),
                Some(Step::Done { .. }) => return Ok(()),
                Some(_) => {}
                None => return Err(ProbeError::Failed("generation ended without a result".to_string())),
            }
        }
    })
    .await;
    r.unwrap_or_else(|_| Err(ProbeError::Failed(format!("timed out after {timeout:?}"))))
}

/// Outcome of the startup warmup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Warmup {
    /// The probe ran end to end.
    Done,
    /// The backend refused the probe (interim length limits): warmup is
    /// skipped and the server still serves.
    Skipped(String),
    /// The probe was admitted and failed: the backend is broken.
    Failed(String),
}

/// SGLang `_wait_and_warmup`: one short greedy generation through the whole
/// stack. A rejection at admission only skips it.
pub(crate) async fn run_warmup<B: ModelBackend>(app: &Arc<App<B>>) -> Warmup {
    let p = probe_params(app, "The capital city of France is", 8);
    match run_probe(app, "warmup-", p, Duration::from_secs(600)).await {
        Ok(()) => Warmup::Done,
        Err(ProbeError::Rejected(m)) => Warmup::Skipped(m),
        Err(ProbeError::Failed(m)) => Warmup::Failed(m),
    }
}

/// `/health_generate`: run one greedy token end to end.
pub(crate) async fn health_generate<B: ModelBackend>(State(app): State<Arc<App<B>>>) -> Response {
    if !matches!(app.backend.health(), Health::Ready) || app.draining.load(Ordering::SeqCst) {
        return (StatusCode::SERVICE_UNAVAILABLE, "not ready").into_response();
    }
    // Same readiness as /health: a one-token probe can finish while the
    // warmup generation is still running, and clients polling this endpoint
    // must not see "ready" before /health does.
    if !app.warm.load(Ordering::SeqCst) {
        return (StatusCode::SERVICE_UNAVAILABLE, "warming up").into_response();
    }
    let p = probe_params(&app, "hi", 1);
    match run_probe(&app, "health-", p, Duration::from_secs(30)).await {
        Ok(()) => StatusCode::OK.into_response(),
        Err(e) => (StatusCode::SERVICE_UNAVAILABLE, format!("generation failed: {e}")).into_response(),
    }
}

pub(crate) async fn metrics<B: ModelBackend>(State(app): State<Arc<App<B>>>) -> Response {
    if !app.opts.enable_metrics {
        return error_response(404, "metrics are disabled (--enable-metrics false)");
    }
    let mut backend = app.backend.metrics();
    if let Some(cache) = app.format.codec.tokenize_cache() {
        let st = cache.stats();
        let sample = |name, help, kind, value: u64| inferground_backend::MetricSample { name, help, kind, labels: Vec::new(), value: value as f64 };
        use inferground_backend::MetricKind::{Counter, Gauge};
        backend.samples.extend([
            sample("tokenize_cache_hit_tokens_total", "Chat prompt tokens taken from the tokenize cache.", Counter, st.hit_tokens),
            sample("tokenize_cache_miss_tokens_total", "Chat prompt tokens tokenized while the cache was on.", Counter, st.miss_tokens),
            sample(
                "tokenize_cache_mismatch_total",
                "Sampled full tokenizations that differed from the cached result (each turns the cache off).",
                Counter,
                st.mismatches,
            ),
            sample("tokenize_cache_bytes", "Bytes the tokenize cache holds.", Gauge, st.bytes),
            sample("tokenize_cache_active", "1 while the tokenize cache serves requests.", Gauge, u64::from(st.active)),
        ]);
    }
    if let Some(router) = &app.router {
        backend.samples.extend(router.in_flight().into_iter().enumerate().map(|(rank, n)| inferground_backend::MetricSample {
            name: "router_in_flight",
            help: "Requests the front-end DP router has assigned to each rank and that are not finished.",
            kind: inferground_backend::MetricKind::Gauge,
            labels: vec![("rank", rank.to_string())],
            value: n as f64,
        }));
    }
    let cache = app.backend.cache_stats();
    let body = app.metrics.render(
        &app.opts.served_model_name,
        &app.backend.load(),
        &backend,
        cache.as_deref(),
        app.opts.metrics_compat,
    );
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")], body).into_response()
}

pub(crate) async fn server_info<B: ModelBackend>(State(app): State<Arc<App<B>>>) -> Response {
    let mut v = app.opts.server_info.clone();
    let caps = serde_json::to_value(app.backend.capabilities()).unwrap_or(Value::Null);
    v["capabilities"] = caps;
    v["load"] = serde_json::to_value(app.backend.load()).unwrap_or(Value::Null);
    v["health"] = json!(format!("{:?}", app.backend.health()));
    v["draining"] = json!(app.draining.load(Ordering::SeqCst));
    v["uptime_s"] = json!(app.started.elapsed().as_secs());
    v["tool_parser"] = json!(app.profile.tool_parser);
    v["reasoning_parser"] = json!(app.profile.reasoning_parser);
    v["eos_token_ids"] = json!(app.profile.eos_token_ids);
    v["structured_output"] = json!(app.format.grammar.is_some());
    let running = app.running_capacity() as u64;
    v["max_running_requests"] = json!(running);
    // The real admission limit, running and waiting together. When the
    // backend states it, `max_queued_requests` is what it leaves for
    // waiting, so the two add up to it (the configured value may not be
    // what the backend enforces).
    match app.backend.max_in_flight_requests() {
        Some(limit) => {
            v["max_in_flight_requests"] = json!(limit);
            v["max_queued_requests"] = json!((limit as u64).saturating_sub(running));
        }
        None => v["max_in_flight_requests"] = Value::Null,
    }
    axum::Json(v).into_response()
}

pub(crate) async fn model_info<B: ModelBackend>(State(app): State<Arc<App<B>>>) -> Response {
    axum::Json(json!({"model_path": app.opts.server_info.get("model_path"), "served_model_name": app.opts.served_model_name,
                      "is_generation": true, "max_model_len": app.opts.max_model_len}))
    .into_response()
}

/// `/abort_request`: `{"rid": "<response id>"}` or `{"abort_all": true}`.
pub(crate) async fn abort<B: ModelBackend>(State(app): State<Arc<App<B>>>, body: Bytes) -> Response {
    let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let all = v.get("abort_all").and_then(|b| b.as_bool()).unwrap_or(false);
    let rid = v.get("rid").and_then(|r| r.as_str()).map(str::to_string);
    let handles: Vec<_> = {
        let m = app.inflight.lock().unwrap_or_else(|e| e.into_inner());
        if all {
            m.values().copied().collect()
        } else if let Some(r) = &rid {
            m.get(r).copied().into_iter().collect()
        } else {
            return error_response(400, "`rid` or `abort_all` is required");
        }
    };
    let n = handles.len();
    for h in handles {
        app.backend.cancel(h);
    }
    axum::Json(json!({"aborted": n})).into_response()
}

/// Query of `/flush_cache`.
#[derive(serde::Deserialize)]
pub(crate) struct FlushQuery {
    tier: Option<String>,
    /// Seconds to wait for the backend to become idle (SGLang `timeout`, default 0).
    timeout: Option<f64>,
}

/// `POST /flush_cache?tier=device|host|storage|all&timeout=S` (default all, 0 s). As
/// SGLang: a backend that refuses with `busy: ..` (requests in flight) is asked again
/// until it is idle or `timeout` has passed; then 400.
pub(crate) async fn flush_cache<B: ModelBackend>(
    State(app): State<Arc<App<B>>>,
    axum::extract::Query(q): axum::extract::Query<FlushQuery>,
) -> Response {
    use inferground_backend::CacheTier;
    let tier = match q.tier.as_deref().unwrap_or("all") {
        "device" => CacheTier::Device,
        "host" => CacheTier::Host,
        "storage" => CacheTier::Storage,
        "all" => CacheTier::All,
        other => return error_response(400, format!("unknown tier `{other}` (device, host, storage or all)")),
    };
    let timeout = q.timeout.unwrap_or(0.0);
    if !timeout.is_finite() || timeout < 0.0 {
        return error_response(400, "timeout must be a non-negative number of seconds");
    }
    let deadline = Instant::now() + Duration::from_secs_f64(timeout.min(3600.0));
    loop {
        let app2 = app.clone();
        match tokio::task::spawn_blocking(move || app2.backend.flush_cache(tier)).await {
            Ok(Ok(())) => return axum::Json(json!({"flushed": tier})).into_response(),
            Ok(Err(e)) if e.starts_with(inferground_backend::FLUSH_BUSY_PREFIX) && Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Ok(Err(e)) => return error_response(400, e),
            Err(e) => return error_response(500, e.to_string()),
        }
    }
}
