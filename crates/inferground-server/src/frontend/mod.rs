//! The serving frontend (model-agnostic): HTTP, tokenization, chat
//! templates, tool/reasoning parsing, stop strings, metrics, lifecycle.
//!
//! Generic over `B: ModelBackend` and statically dispatched; the binary picks
//! the backend at compile time. Real per-token streaming: every backend
//! `Tokens` event becomes an SSE chunk as soon as it is decoded.
//!
//! Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/messages`
//! (+ `/v1/messages/count_tokens`), `/v1/models`, `/tokenize`, `/detokenize`,
//! `/health`, `/health_generate`, `/metrics`, `/get_server_info`,
//! `/abort_request`.
//!
//! Lifecycle: overload returns 503; a client disconnect
//! cancels the request; SIGTERM/SIGINT stop admission and drain for at most
//! `shutdown_timeout`; a failed backend ends every in-flight request with an
//! error and makes `serve` return [`ExitReason::BackendFailed`].

pub mod codec;
pub mod hf;
pub mod parse;
pub mod router_keys;

mod admission;
mod anthropic;
mod gen;
mod metrics;
mod misc;
mod openai;
mod stop;
pub mod tokcache;
mod vision;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use inferground_backend::{GrammarHandle, Health, ModelBackend, ModelProfile, ReqHandle};

pub use codec::{ByteCodec, IncrementalDecoder, Rendered, TextCodec, TokenDecoder, MOCK_TOKENIZER_MARKER};
pub use metrics::MetricsCompat;
pub use parse::{Parsers, ParseCtx};

/// Structured-output constraint requested by a client.
#[derive(Debug, Clone, PartialEq)]
pub enum Constraint {
    /// `response_format: json_schema` / `json_schema`.
    JsonSchema(serde_json::Value),
    /// `response_format: json_object`.
    JsonObject,
    /// `regex`.
    Regex(String),
    /// `ebnf`.
    Ebnf(String),
    /// The tool-call constraint of a request that offers tools (SGLang
    /// 0.5.22: without a strict tool, GLM constrains the whole turn whenever
    /// tools are offered and DSML models only for a required or named
    /// tool_choice; with one, both use the model-native tag with the strict
    /// tools' schemas, for tool_choice auto too). DSML follows the Pro
    /// reference, SGLang 297e54fd, on an absent `strict`: strict.
    Tools(ToolConstraint),
}

/// One callable tool of a request.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolFunction {
    /// `function.name`.
    pub name: String,
    /// The `parameters` schema (`null` when absent, SGLang's `None`).
    pub parameters: serde_json::Value,
    /// `function.strict` as written (`None` when absent). GLM constrains the
    /// parameters of `Some(true)` tools only; the DSML tag of every tool but
    /// `Some(false)` (the Pro reference, SGLang 297e54fd, through xgrammar's
    /// tag, which reads an absent `strict` as true).
    pub strict: Option<bool>,
}

/// Tool-call constraint inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolConstraint {
    /// The callable tools (only the named one for a named tool_choice).
    pub functions: Vec<ToolFunction>,
    /// Some offered tool says `strict: true`. SGLang decides on every offered
    /// tool, also when tool_choice names a non-strict one.
    pub any_strict: bool,
    /// tool_choice is `required` or names a tool.
    pub required: bool,
    /// tool_choice names a tool.
    pub named: bool,
    /// `parallel_tool_calls` (default true).
    pub parallel: bool,
    /// `chat_template_kwargs.enable_thinking` (default true).
    pub enable_thinking: bool,
    /// Refuse EOS while reasoning ([`FORCED_TOOL_BLOCK_EOS_KEY`]): set only
    /// for a required or named tool_choice when the server turned it on.
    pub block_eos_in_reasoning: bool,
}

/// `[scheduler]` key (front end only, default false): with a required or
/// named tool_choice, refuse EOS while the answer is still reasoning, so that
/// it cannot end inside the reasoning block without the forced tool call.
/// SGLang and vLLM allow EOS there; this is a deliberate, opt-in departure.
pub const FORCED_TOOL_BLOCK_EOS_KEY: &str = "forced_tool_block_eos_in_reasoning";

/// Compiles constraints into per-request matchers (llguidance, oss-format).
pub trait GrammarCompiler: Send + Sync {
    /// Compile one constraint for one request; `None` when the model applies
    /// no constraint for it (e.g. a DSML model with tool_choice auto).
    /// `force_reasoning` says the answer starts inside a reasoning block, for
    /// constraints that only apply after it (the reasoning gate).
    /// `ignore_eos` says EOS must not end the reasoning block: a constrained
    /// request ends at the EOS that ends its grammar, and the backend cannot
    /// tell that one from an EOS before the grammar applies.
    fn compile(&self, c: &Constraint, force_reasoning: bool, ignore_eos: bool) -> Result<Option<GrammarHandle>>;
}

/// The format layer of the served model.
#[derive(Clone)]
pub struct Format {
    /// Tokenizer and chat template.
    pub codec: Arc<dyn TextCodec>,
    /// Reasoning and tool parsers.
    pub parsers: Parsers,
    /// Structured output; `None` = not available in this build.
    pub grammar: Option<Arc<dyn GrammarCompiler>>,
    /// Built-in image preprocessing; `None` for text-only models and for
    /// models with an `image_hook`.
    pub vision: Option<Arc<vision::VisionPipeline>>,
    /// The model's own image preprocessor ([`ModelBackend::image_preprocessor`]);
    /// when set, the built-in pipeline is never built.
    pub image_hook: Option<Arc<dyn inferground_backend::ImagePreprocessor>>,
}

/// Load the format layer described by a profile.
///
/// The mock tokenizer marker selects [`ByteCodec`]; every other checkpoint
/// goes through the HF format layer ([`hf::load`]).
pub fn load_format(profile: &ModelProfile) -> Result<Format> {
    load_format_with(profile, None)
}

/// [`load_format`] for backend `B`: with the model's image preprocessor when
/// it has one. A preprocessor that fails to build fails startup; it never
/// falls back to the built-in pipeline.
pub fn load_format_for<B: ModelBackend>(profile: &ModelProfile, weights: &inferground_backend::WeightsInfo) -> Result<Format> {
    let hook = B::image_preprocessor(profile, weights).transpose().context("image preprocessor")?;
    load_format_with(profile, hook)
}

fn load_format_with(profile: &ModelProfile, image_hook: Option<Arc<dyn inferground_backend::ImagePreprocessor>>) -> Result<Format> {
    if image_hook.is_some() && profile.vision.is_none() {
        bail!("the model has an image preprocessor but its profile declares no vision (no image token)");
    }
    let tj = &profile.tokenizer.tokenizer_json;
    let text = std::fs::read_to_string(tj).with_context(|| format!("read {}", tj.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("parse {}", tj.display()))?;
    if v.get(MOCK_TOKENIZER_MARKER).and_then(|m| m.as_str()) == Some("bytes") {
        return Ok(Format {
            codec: Arc::new(ByteCodec),
            parsers: Parsers::builtin(profile.reasoning_parser.as_deref(), profile.tool_parser.as_deref()),
            grammar: None,
            vision: None,
            image_hook,
        });
    }
    hf::load(profile, image_hook)
}

/// Frontend options (already resolved by the binary).
#[derive(Debug, Clone)]
pub struct ServeOptions {
    /// Model name reported by the API.
    pub served_model_name: String,
    /// Required bearer key, if any.
    pub api_key: Option<String>,
    /// Effective context limit.
    pub max_model_len: u32,
    /// Serve `/metrics`.
    pub enable_metrics: bool,
    /// One log line per request.
    pub log_requests: bool,
    /// SIGTERM drain budget.
    pub shutdown_timeout: Duration,
    /// Static part of `/get_server_info`.
    pub server_info: serde_json::Value,
    /// Run a short greedy generation before reporting healthy (SGLang
    /// `_wait_and_warmup`); a failure stops the server.
    pub warmup: bool,
    /// [`FORCED_TOOL_BLOCK_EOS_KEY`].
    pub forced_tool_block_eos_in_reasoning: bool,
    /// DP router parameters ([`router_keys`]); used with more than one rank.
    pub router: router_keys::RouterConfig,
    /// Other servers' metric names `/metrics` repeats ours under.
    pub metrics_compat: MetricsCompat,
    /// Bytes the prompt tokenize cache may hold (0: off).
    pub tokenize_cache_bytes: u64,
}

/// Why `serve` returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExitReason {
    /// Graceful shutdown after a signal.
    Shutdown,
    /// The backend failed (e.g. a worker died); exit non-zero.
    BackendFailed(String),
}

/// Exit bookkeeping shared by the warmup, signal and health-watch tasks.
#[derive(Default)]
pub(crate) struct ExitState {
    reason: Mutex<Option<ExitReason>>,
    /// Set right before the drain calls `backend.shutdown`. The trait leaves the
    /// backend's health unspecified from then on (a backend may well report
    /// `Failed("stopping")`), so it no longer counts as a failure.
    backend_stopping: AtomicBool,
}

impl ExitState {
    /// A signal asked for a graceful shutdown; keeps an earlier failure.
    pub(crate) fn request_shutdown(&self) {
        self.lock().get_or_insert(ExitReason::Shutdown);
    }

    /// The drain is about to call `backend.shutdown`.
    pub(crate) fn backend_stopping(&self) {
        self.backend_stopping.store(true, Ordering::SeqCst);
    }

    /// A failure of the frontend's own making (warmup); always counts.
    pub(crate) fn fail(&self, why: String) {
        *self.lock() = Some(ExitReason::BackendFailed(why));
    }

    /// The backend reported `Health::Failed`. Returns false, leaving the
    /// exit reason as it is, once `backend.shutdown` has been called.
    pub(crate) fn backend_failed(&self, why: String) -> bool {
        let mut r = self.lock();
        if self.backend_stopping.load(Ordering::SeqCst) {
            return false;
        }
        *r = Some(ExitReason::BackendFailed(why));
        true
    }

    /// The reason `serve` returns.
    pub(crate) fn reason(&self) -> ExitReason {
        self.lock().clone().unwrap_or(ExitReason::Shutdown)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<ExitReason>> {
        self.reason.lock().unwrap_or_else(|e| e.into_inner())
    }
}

pub(crate) struct App<B: ModelBackend> {
    pub backend: B,
    pub profile: ModelProfile,
    pub format: Format,
    pub opts: ServeOptions,
    pub metrics: metrics::FrontendMetrics,
    pub next_rid: AtomicU64,
    pub inflight: Mutex<HashMap<String, ReqHandle>>,
    pub draining: AtomicBool,
    /// The backend failure the health watch acted on. Requests that end as
    /// `Abort` from then on (the frontend's own shutdown cancelling them)
    /// report an error: a server failure is not a client abort.
    pub backend_failure: std::sync::OnceLock<String>,
    /// Warmup finished (or skipped); `/health` is 503 before.
    pub warm: AtomicBool,
    pub active: AtomicUsize,
    pub started: Instant,
    pub created_unix: u64,
    /// Cache-aware DP router (SGLang `cache_aware.rs` port); `None` with one rank.
    pub router: Option<inferground_cache::router::CacheAwareRouter>,
    /// Refusal ahead of tokenization once the backend is full.
    pub admission: admission::Admission,
}

impl<B: ModelBackend> App<B> {
    /// DP rank for a prompt, as a lease on the router's per-rank in-flight
    /// count (SGLang `WorkerLoadGuard`): the router counts the request from
    /// the moment it picks the rank, so concurrent requests see each other,
    /// and the count drops when the lease does. `None` (backend chooses)
    /// with one rank. A request that names its rank (`routed_dp_rank`, in
    /// range) is counted there and the router does not pick (SGLang: the
    /// rank the request names wins over the load balancer).
    pub fn route(
        &self,
        input_ids: &[u32],
        cache_salt: Option<&str>,
        pinned: Option<u16>,
    ) -> Option<inferground_cache::router::RankLease> {
        use inferground_cache::router::RouteKey;
        let router = self.router.as_ref()?;
        if let Some(rank) = pinned.filter(|&r| r < self.backend.capabilities().dp_ranks) {
            return Some(router.lease(rank));
        }
        let healthy = vec![true; self.backend.capabilities().dp_ranks as usize];
        // Read only when the router uses it (`router_prefill_backlog`).
        let backlog: Option<Vec<inferground_cache::router::Backlog>> =
            router.config().backlog_balance.then(|| self.backend.prefill_backlog()).flatten().map(|ranks| {
                ranks.iter().map(|b| inferground_cache::router::Backlog { tokens: b.tokens, epoch: b.epoch }).collect()
            });
        router.select_rank_with_backlog(RouteKey::Tokens(input_ids), cache_salt, &healthy, backlog.as_deref())
    }

    /// Move a routed request's count, and its prefix when the router tracks
    /// affinity, to the rank the backend actually runs it on (`EventSink::set_rank`).
    /// `input_ids` and `cache_salt` are the ones [`route`](Self::route) got. A rank
    /// outside the router's range keeps the lease where it is.
    pub fn reassign(
        &self,
        lease: inferground_cache::router::RankLease,
        input_ids: &[u32],
        cache_salt: Option<&str>,
        to: u16,
    ) -> inferground_cache::router::RankLease {
        use inferground_cache::router::RouteKey;
        match self.router.as_ref() {
            Some(router) if to < self.backend.capabilities().dp_ranks => {
                router.reassign(lease, RouteKey::Tokens(input_ids), cache_salt, to)
            }
            _ => lease,
        }
    }

    /// Refuse a generation request with 503 before its body is parsed or
    /// tokenized: draining, or the backend already holds as many requests as
    /// it takes ([`admission`]).
    pub(crate) fn admit_early(&self) -> Result<(), openai::ApiErr> {
        let full = self.draining.load(Ordering::SeqCst)
            || self.admission.full(self.active.load(Ordering::SeqCst), self.backend.max_in_flight_requests());
        if full {
            return Err(gen::reject_status(&inferground_backend::Reject::Busy));
        }
        Ok(())
    }

    /// Requests the backend runs at once over all ranks.
    pub(crate) fn running_capacity(&self) -> usize {
        let caps = self.backend.capabilities();
        caps.dp_ranks as usize * caps.max_running_per_rank as usize
    }

    /// Add `Retry-After` to a 503 response.
    pub(crate) fn retry_after(&self, res: Response) -> Response {
        let secs = admission::retry_after_secs(self.active.load(Ordering::SeqCst), self.running_capacity());
        admission::with_retry_after(res, secs)
    }

    pub fn new_id(&self, prefix: &str) -> String {
        let n = self.next_rid.fetch_add(1, Ordering::Relaxed);
        let t = self.started.elapsed().as_nanos() as u64;
        format!("{prefix}{:016x}{:08x}", t ^ (self.created_unix << 20), n as u32)
    }
}

/// The DP router for a backend with these capabilities; `None` with one rank.
/// The backend's running limit is each rank's capacity: a prefix match does
/// not push a rank past it while another rank has room (upstream's router
/// knows no capacity, so a repeated prompt there piles onto one worker).
/// `router_capacity_divert = false` turns that off (the capacity is still
/// set; the router ignores it).
pub(crate) fn dp_router(
    caps: &inferground_backend::Capabilities,
    cfg: inferground_cache::router::CacheAwareConfig,
) -> Option<inferground_cache::router::CacheAwareRouter> {
    (caps.dp_ranks > 1).then(|| {
        inferground_cache::router::CacheAwareRouter::new(caps.dp_ranks, cfg).with_rank_capacity(caps.max_running_per_rank as usize)
    })
}

/// Listen backlog. `std::net::TcpListener::bind` listens with 128, which a
/// burst of a few hundred simultaneous connections overflows: the kernel then
/// drops the handshake's final ACK and those clients stall for the ~1 s
/// SYN-ACK retransmit or see the connection reset. uvicorn (SGLang, vLLM)
/// uses 2048 and tokio 1024; the kernel caps the value at `net.core.somaxconn`.
pub const LISTEN_BACKLOG: i32 = 4096;

/// Bind the listening socket (done before prepare/launch so a busy port
/// fails fast).
pub fn bind(host: &str, port: u16) -> Result<std::net::TcpListener> {
    use std::net::ToSocketAddrs;
    let addr = (host, port)
        .to_socket_addrs()
        .with_context(|| format!("resolve {host}:{port}"))?
        .next()
        .with_context(|| format!("{host}:{port} resolves to no address"))?;
    let socket = socket2::Socket::new(socket2::Domain::for_address(addr), socket2::Type::STREAM, Some(socket2::Protocol::TCP))?;
    socket.set_reuse_address(true)?;
    socket.bind(&addr.into()).with_context(|| format!("bind {host}:{port}"))?;
    socket.listen(LISTEN_BACKLOG).with_context(|| format!("listen on {host}:{port}"))?;
    socket.set_nonblocking(true)?;
    Ok(socket.into())
}

/// JSON error response in the OpenAI shape.
pub(crate) fn error_response(status: u16, message: impl Into<String>) -> Response {
    let code = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let kind = match status {
        400 => "invalid_request_error",
        401 => "authentication_error",
        404 => "not_found_error",
        413 => "invalid_request_error",
        503 => "service_unavailable",
        _ => "server_error",
    };
    let body = serde_json::json!({"error": {"message": message.into(), "type": kind, "param": null, "code": status}});
    (code, axum::Json(body)).into_response()
}

/// Run the HTTP server until shutdown. Blocks the calling (main) thread.
pub fn serve<B: ModelBackend>(
    backend: B,
    profile: ModelProfile,
    format: Format,
    listener: std::net::TcpListener,
    opts: ServeOptions,
) -> Result<ExitReason> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("inferground-http")
        .build()
        .context("start the HTTP runtime")?;
    let router = dp_router(backend.capabilities(), opts.router.clone());
    if let Some(cache) = format.codec.tokenize_cache() {
        cache.set_capacity(opts.tokenize_cache_bytes);
        if let (true, Some(why)) = (opts.tokenize_cache_bytes > 0, cache.text_unsupported()) {
            eprintln!("inferground: tokenize cache: template prompts are tokenized in full ({why})");
        }
    }
    let app = Arc::new(App {
        router,
        backend,
        profile,
        format,
        opts,
        metrics: metrics::FrontendMetrics::new(),
        next_rid: AtomicU64::new(1),
        inflight: Mutex::new(HashMap::new()),
        draining: AtomicBool::new(false),
        backend_failure: std::sync::OnceLock::new(),
        warm: AtomicBool::new(false),
        active: AtomicUsize::new(0),
        admission: Default::default(),
        started: Instant::now(),
        created_unix: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    });
    let reason = rt.block_on(run(app.clone(), listener))?;
    // Stop the backend (idempotent if the drain already did).
    let a2 = app.clone();
    let drain = match &reason {
        ExitReason::Shutdown => Duration::ZERO,
        ExitReason::BackendFailed(_) => Duration::ZERO,
    };
    rt.block_on(async move { tokio::task::spawn_blocking(move || a2.backend.shutdown(drain)).await })?;
    rt.shutdown_timeout(Duration::from_secs(5));
    Ok(reason)
}

async fn run<B: ModelBackend>(app: Arc<App<B>>, listener: std::net::TcpListener) -> Result<ExitReason> {
    let listener = tokio::net::TcpListener::from_std(listener)?;
    let router = router(app.clone());
    let stop = Arc::new(tokio::sync::Notify::new());
    let exit = Arc::new(ExitState::default());

    // Warmup (SGLang `_wait_and_warmup`): one short greedy generation through
    // the whole stack before /health turns 200.
    if app.opts.warmup {
        let (app, stop, exit) = (app.clone(), stop.clone(), exit.clone());
        tokio::spawn(async move {
            let t0 = Instant::now();
            match misc::run_warmup(&app).await {
                misc::Warmup::Done => {
                    app.warm.store(true, Ordering::SeqCst);
                    eprintln!("inferground: warmup done in {} ms; ready", t0.elapsed().as_millis());
                }
                misc::Warmup::Skipped(why) => {
                    app.warm.store(true, Ordering::SeqCst);
                    eprintln!("inferground: warning: warmup skipped, the backend refused the probe ({why}); ready");
                }
                misc::Warmup::Failed(e) => {
                    eprintln!("inferground: warmup failed: {e}");
                    app.draining.store(true, Ordering::SeqCst);
                    exit.fail(format!("warmup failed: {e}"));
                    stop.notify_waiters();
                    stop.notify_one();
                }
            }
        });
    } else {
        app.warm.store(true, Ordering::SeqCst);
    }

    // Signals: first SIGTERM/SIGINT drains, a second one exits at once.
    {
        let (app, stop, exit) = (app.clone(), stop.clone(), exit.clone());
        tokio::spawn(async move {
            wait_signal().await;
            eprintln!("inferground: shutdown requested; draining up to {:?}", app.opts.shutdown_timeout);
            app.draining.store(true, Ordering::SeqCst);
            exit.request_shutdown();
            let deadline = Instant::now() + app.opts.shutdown_timeout;
            let app2 = app.clone();
            let drainer = tokio::spawn(async move {
                while app2.active.load(Ordering::SeqCst) > 0 && Instant::now() < deadline {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                let rest = deadline.saturating_duration_since(Instant::now());
                exit.backend_stopping();
                let app3 = app2.clone();
                let _ = tokio::task::spawn_blocking(move || app3.backend.shutdown(rest)).await;
            });
            tokio::select! {
                _ = drainer => {}
                _ = wait_signal() => {
                    eprintln!("inferground: second signal; exiting now");
                    std::process::exit(130);
                }
            }
            stop.notify_waiters();
            stop.notify_one();
        });
    }

    // Backend failure watch.
    {
        let (app, stop, exit) = (app.clone(), stop.clone(), exit.clone());
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(100)).await;
                if let Health::Failed(why) = app.backend.health() {
                    if !exit.backend_failed(why.clone()) {
                        // Shutdown is under way: the backend's health is no
                        // longer meaningful, and the drain finishes the exit.
                        eprintln!("inferground: backend reports `{why}` after shutdown; not a failure");
                        return;
                    }
                    eprintln!("inferground: backend failed: {why}");
                    let _ = app.backend_failure.set(why);
                    app.draining.store(true, Ordering::SeqCst);
                    // Let in-flight responses deliver their error ending.
                    let t0 = Instant::now();
                    while app.active.load(Ordering::SeqCst) > 0 && t0.elapsed() < Duration::from_secs(3) {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                    }
                    stop.notify_waiters();
                    stop.notify_one();
                    return;
                }
            }
        });
    }

    let stop2 = stop.clone();
    let server = axum::serve(listener, router).with_graceful_shutdown(async move { stop2.notified().await });
    // Graceful shutdown waits for open connections; bound it.
    let app2 = app.clone();
    let bounded = async move {
        let mut server = std::pin::pin!(std::future::IntoFuture::into_future(server));
        tokio::select! {
            r = &mut server => r.map_err(anyhow::Error::from),
            _ = async {
                stop.notified().await;
                tokio::time::sleep(Duration::from_secs(10) + app2.opts.shutdown_timeout).await;
            } => Ok(()),
        }
    };
    bounded.await?;
    Ok(exit.reason())
}

async fn wait_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate()).expect("install SIGTERM handler");
        let mut int = signal(SignalKind::interrupt()).expect("install SIGINT handler");
        tokio::select! {
            _ = term.recv() => {}
            _ = int.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Request-body limit: room for a token-id prompt of `max_model_len` tokens
/// (at most 16 bytes per token as JSON) plus 16 MiB for everything else
/// (messages markup, tools, images). An over-long prompt therefore reaches
/// the length check and gets the 400 SGLang returns (uvicorn has no body
/// limit); a body beyond this is refused with 413.
pub(crate) fn body_limit(max_model_len: u32) -> usize {
    (max_model_len as usize).saturating_mul(16).saturating_add(16 << 20)
}

/// A 413 from the body limit carries an error body in the endpoint's format
/// (axum's rejection is plain text).
async fn json_payload_too_large<B: ModelBackend>(State(app): State<Arc<App<B>>>, req: Request, next: Next) -> Response {
    let anthropic = req.uri().path().starts_with("/v1/messages");
    let res = next.run(req).await;
    let is_json = res
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("application/json"));
    if res.status() != StatusCode::PAYLOAD_TOO_LARGE || is_json {
        return res;
    }
    let msg = format!("request body exceeds the limit of {} bytes", body_limit(app.opts.max_model_len));
    if anthropic {
        anthropic::anthropic_error(413, msg)
    } else {
        error_response(413, msg)
    }
}

fn router<B: ModelBackend>(app: Arc<App<B>>) -> Router {
    let limit = body_limit(app.opts.max_model_len);
    Router::new()
        .route("/v1/chat/completions", post(openai::chat::<B>))
        .route("/v1/completions", post(openai::completions::<B>))
        .route("/v1/messages", post(anthropic::messages::<B>))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens::<B>))
        .route("/v1/models", get(misc::models::<B>))
        .route("/v1/models/{id}", get(misc::model::<B>))
        .route("/tokenize", post(misc::tokenize::<B>))
        .route("/detokenize", post(misc::detokenize::<B>))
        .route("/health", get(misc::health::<B>))
        .route("/health_generate", get(misc::health_generate::<B>))
        .route("/metrics", get(misc::metrics::<B>))
        .route("/get_server_info", get(misc::server_info::<B>))
        .route("/get_model_info", get(misc::model_info::<B>))
        .route("/abort_request", post(misc::abort::<B>))
        .route("/flush_cache", post(misc::flush_cache::<B>))
        .layer(axum::extract::DefaultBodyLimit::max(limit))
        .layer(axum::middleware::from_fn_with_state(app.clone(), json_payload_too_large::<B>))
        .layer(axum::middleware::from_fn_with_state(app.clone(), auth::<B>))
        .with_state(app)
}

/// `--api-key`: `Authorization: Bearer <key>` or `x-api-key: <key>` on every
/// route except the health and metrics probes.
async fn auth<B: ModelBackend>(State(app): State<Arc<App<B>>>, req: Request, next: Next) -> Response {
    if let Some(key) = &app.opts.api_key {
        let path = req.uri().path();
        let exempt = matches!(path, "/health" | "/health_generate" | "/metrics");
        if !exempt && !key_ok(req.headers(), key) {
            return error_response(401, "invalid or missing API key");
        }
    }
    next.run(req).await
}

fn key_ok(h: &HeaderMap, key: &str) -> bool {
    let bearer = h
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::trim);
    let x = h.get("x-api-key").and_then(|v| v.to_str().ok()).map(str::trim);
    let eq = |a: &str| a.len() == key.len() && a.bytes().zip(key.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0;
    bearer.is_some_and(eq) || x.is_some_and(eq)
}
