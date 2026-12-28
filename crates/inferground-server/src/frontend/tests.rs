//! Frontend unit tests over an in-process `MockBackend` (no workers, no HTTP).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use inferground_backend::mock::MockBackend;
use inferground_backend::{ConfigTable, LaunchSpec, ModelBackend, ModelProfile, SamplingDefaults, WeightsInfo};
use serde_json::json;

use super::codec::{ByteCodec, TextCodec};
use super::gen::{FinishOut, Generation, Step};
use super::openai::{build_params, Knobs};
use super::parse::Parsers;
use super::{metrics, App, Format, ServeOptions};

fn profile(max_len: u32) -> ModelProfile {
    ModelProfile {
        served_name: "mock".into(),
        tokenizer: Default::default(),
        eos_token_ids: vec![1, 3],
        default_sampling: SamplingDefaults { temperature: Some(0.6), ..Default::default() },
        tool_parser: None,
        reasoning_parser: None,
        vision: None,
        max_model_len: max_len,
        sched_defaults: ConfigTable::new(),
        default_max_queued_requests: 8,
        default_kv_host_cache_bytes: 0,
    }
}

fn app(latency_ms: u64) -> Arc<App<MockBackend>> {
    app_cfg(latency_ms, 64, &[])
}

/// A mock app with a given context length and extra mock settings.
fn app_cfg(latency_ms: u64, max_len: u32, extra: &[(&str, serde_json::Value)]) -> Arc<App<MockBackend>> {
    app_cfg_queue(latency_ms, max_len, 8, extra)
}

/// [`app_cfg`] with an explicit backend queue limit (`max_queued_requests`).
fn app_cfg_queue(latency_ms: u64, max_len: u32, max_queued: u32, extra: &[(&str, serde_json::Value)]) -> Arc<App<MockBackend>> {
    app_codec(latency_ms, max_len, max_queued, extra, Arc::new(ByteCodec))
}

/// [`app_cfg_queue`] with a given tokenizer.
fn app_codec(
    latency_ms: u64,
    max_len: u32,
    max_queued: u32,
    extra: &[(&str, serde_json::Value)],
    codec: Arc<dyn TextCodec>,
) -> Arc<App<MockBackend>> {
    app_backend(latency_ms, max_len, max_queued, extra, codec, |b| b)
}

/// [`app_codec`] serving `wrap` of the mock backend.
fn app_backend<B: ModelBackend>(
    latency_ms: u64,
    max_len: u32,
    max_queued: u32,
    extra: &[(&str, serde_json::Value)],
    codec: Arc<dyn TextCodec>,
    wrap: impl FnOnce(MockBackend) -> B,
) -> Arc<App<B>> {
    let mut sched = ConfigTable::new();
    sched.insert("workers".into(), 0.into());
    sched.insert("token_latency_ms".into(), latency_ms.into());
    for (k, v) in extra {
        sched.insert((*k).into(), v.clone());
    }
    let spec = LaunchSpec {
        weights: WeightsInfo {
            path: PathBuf::from("/nonexistent"),
            config: json!({"vocab_size": 260}),
            generation_config: None,
            manifest_sha256: "0".repeat(64),
            files: 0,
        },
        profile: profile(max_len),
        artifacts_dir: PathBuf::new(),
        sched,
        max_model_len: max_len,
        max_queued_requests: max_queued,
        cache: Default::default(),
        worker_exe: PathBuf::from("/bin/false"),
    };
    let backend = wrap(MockBackend::launch(spec).expect("mock launch"));
    Arc::new(App {
        router: super::dp_router(backend.capabilities(), Default::default()),
        backend,
        profile: profile(max_len),
        format: Format { codec, parsers: Parsers::default(), grammar: None, vision: None, image_hook: None },
        opts: ServeOptions {
            served_model_name: "mock".into(),
            api_key: None,
            max_model_len: max_len,
            enable_metrics: true,
            log_requests: false,
            shutdown_timeout: Duration::from_secs(1),
            server_info: json!({}),
            warmup: false,
            forced_tool_block_eos_in_reasoning: false,
            router: Default::default(),
            metrics_compat: Default::default(),
            tokenize_cache_bytes: 0,
        },
        metrics: metrics::FrontendMetrics::new(),
        next_rid: AtomicU64::new(1),
        inflight: Mutex::new(HashMap::new()),
        draining: AtomicBool::new(false),
        backend_failure: std::sync::OnceLock::new(),
        warm: AtomicBool::new(true),
        active: AtomicUsize::new(0),
        admission: Default::default(),
        started: Instant::now(),
        created_unix: 0,
    })
}

fn ids(text: &str) -> Vec<u32> {
    ByteCodec.encode(text, false).unwrap()
}

fn knobs() -> Knobs {
    Knobs { temperature: Some(0.0), skip_special_tokens: true, ..Default::default() }
}

#[test]
fn params_defaults_eos_and_limits() {
    let a = app(1);
    let p = build_params(&a, ids("abc"), Knobs::default()).unwrap();
    assert_eq!(p.max_new_tokens, 64 - 3, "default max_tokens fills the context");
    assert_eq!(p.sampling.temperature, 0.6, "profile default temperature applies");
    assert_eq!(p.stop_token_ids, vec![1, 3], "EOS merged");

    let p = build_params(&a, ids("abc"), Knobs { ignore_eos: true, stop_token_ids: vec![9, 9], ..knobs() }).unwrap();
    assert_eq!(p.stop_token_ids, vec![9], "ignore_eos drops EOS, ids deduplicated");

    let p = build_params(&a, ids("abc"), Knobs { min_tokens: Some(100), max_tokens: Some(5), ..knobs() }).unwrap();
    assert_eq!(p.min_new_tokens, 5, "min_tokens clamped to max_tokens");
}

#[test]
fn params_rejections() {
    let a = app(1);
    let bad = |input: Vec<u32>, k: Knobs| build_params(&a, input, k).err().map(|e| e.0);
    assert_eq!(bad(vec![], knobs()), Some(400), "empty prompt");
    assert_eq!(bad(vec![10; 64], knobs()), Some(400), "prompt fills the context");
    assert_eq!(bad(ids("abc"), Knobs { max_tokens: Some(62), ..knobs() }), Some(400), "prompt + max_tokens > context");
    assert_eq!(bad(ids("abc"), Knobs { max_tokens: Some(0), ..knobs() }), Some(400));
    assert_eq!(bad(ids("abc"), Knobs { temperature: Some(3.0), ..knobs() }), Some(400));
    assert_eq!(bad(ids("abc"), Knobs { top_p: Some(0.0), ..knobs() }), Some(400));
    assert_eq!(bad(ids("abc"), Knobs { top_k: Some(0), ..knobs() }), Some(400));
    assert_eq!(bad(ids("abc"), Knobs { top_logprobs: Some(21), ..knobs() }), Some(400));
    let lb = |k: &str| Knobs { logit_bias: Some(vec![(k.to_string(), 1.0)]), ..knobs() };
    assert_eq!(bad(ids("abc"), lb("x")), Some(400), "non-numeric logit_bias key");
    assert_eq!(bad(ids("abc"), lb("999")), Some(400), "logit_bias token out of vocabulary");
    assert!(build_params(&a, ids("abc"), lb("7")).is_ok());
    let lbv = |b: f64| Knobs { logit_bias: Some(vec![("7".into(), b)]), ..knobs() };
    assert_eq!(bad(ids("abc"), lbv(100.5)), Some(400), "logit_bias above 100 is rejected, not clamped");
    assert_eq!(bad(ids("abc"), lbv(-101.0)), Some(400), "logit_bias below -100 is rejected, not clamped");
    let p = build_params(&a, ids("abc"), lbv(-100.0)).unwrap();
    assert_eq!(p.sampling.logit_bias, vec![(7, -100.0)], "the bounds themselves are allowed");
    assert_eq!(
        bad(ids("abc"), Knobs { constraint: Some(super::Constraint::JsonObject), ..knobs() }),
        Some(400),
        "structured output without a grammar compiler"
    );
}

/// A request its worker refused is the client's error; any other failure is the server's.
#[test]
fn a_refused_request_answers_400_and_a_failed_one_500() {
    use super::openai::failed;
    let refused = format!("{}stop token outside the vocabulary", inferground_backend::REFUSED_PREFIX);
    assert_eq!(failed(&refused), (400, refused.clone()));
    assert_eq!(failed("worker rank 0 exited"), (500, "generation failed: worker rank 0 exited".into()));
}

/// A stop id outside the vocabulary, more stop ids than the limit and an over-long `cache_salt`
/// are 400s on every route that takes them; the bounds themselves are served. (A worker ends at
/// a request it cannot read, so these must not reach one.)
#[tokio::test]
async fn stop_ids_and_cache_salt_are_bounded_on_every_route() {
    use super::openai::{MAX_CACHE_SALT_BYTES, MAX_STOP_TOKEN_IDS};
    let a = app(1);
    let chat = json!({"model": "mock", "max_tokens": 2, "messages": [{"role": "user", "content": "hi"}]});
    let text = json!({"model": "mock", "max_tokens": 2, "prompt": "hi"});
    let routes = [("/v1/chat/completions", &chat, true), ("/v1/completions", &text, true), ("/v1/messages", &chat, false)];
    let salt = |n: usize| ("cache_salt", json!("s".repeat(n)));
    let stops = |ids: Vec<u32>| ("stop_token_ids", json!(ids));
    let cases = [
        (salt(MAX_CACHE_SALT_BYTES), 200, "cache_salt"),
        (salt(MAX_CACHE_SALT_BYTES + 1), 400, "cache_salt"),
        (stops(vec![259]), 200, "stop_token_ids"),
        (stops(vec![5, 260]), 400, "stop_token_ids"),
        (stops(vec![u32::MAX]), 400, "stop_token_ids"),
        (stops(vec![259; MAX_STOP_TOKEN_IDS]), 200, "stop_token_ids"),
        (stops(vec![259; MAX_STOP_TOKEN_IDS + 1]), 400, "stop_token_ids"),
    ];
    for (path, base, takes_stop_ids) in routes {
        for ((field, value), want, names) in &cases {
            if *field == "stop_token_ids" && !takes_stop_ids {
                continue;
            }
            for stream in [false, true] {
                let mut body = base.clone();
                body[*field] = value.clone();
                body["stream"] = json!(stream);
                let (st, text) = post_text(&a, path, body).await;
                let shown: String = text.chars().take(200).collect();
                assert_eq!(st, *want, "{path} {field} stream {stream}: {shown}");
                assert!(*want == 200 || text.contains(names), "{path} {field}: {shown}");
            }
        }
    }
}

#[test]
fn prompt_forms() {
    use super::openai::take_prompt;
    let mut v = json!({"prompt": [5, 6, 7]});
    assert_eq!(take_prompt(&mut v).unwrap(), Some(vec![5, 6, 7]));
    assert_eq!(v["prompt"], json!(""));
    let mut v = json!({"prompt": [[8, 9]]});
    assert_eq!(take_prompt(&mut v).unwrap(), Some(vec![8, 9]));
    let mut v = json!({"prompt": "text"});
    assert_eq!(take_prompt(&mut v).unwrap(), None);
    assert!(take_prompt(&mut json!({"prompt": ["a", "b"]})).is_err(), "batched prompts");
    assert!(take_prompt(&mut json!({"prompt": [1, -2]})).is_err(), "negative id");
    assert!(take_prompt(&mut json!({})).is_err(), "missing prompt");
}

#[test]
fn api_key_matching() {
    use axum::http::HeaderMap;
    let h = |k: &str, v: &str| {
        let mut m = HeaderMap::new();
        m.insert(axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(), v.parse().unwrap());
        m
    };
    assert!(super::key_ok(&h("authorization", "Bearer sekret"), "sekret"));
    assert!(super::key_ok(&h("x-api-key", "sekret"), "sekret"));
    assert!(!super::key_ok(&h("authorization", "Bearer sekre"), "sekret"));
    assert!(!super::key_ok(&h("authorization", "sekret"), "sekret"), "missing Bearer prefix");
    assert!(!super::key_ok(&HeaderMap::new(), "sekret"));
}

async fn collect(g: &mut Generation<MockBackend>) -> (String, FinishOut, inferground_backend::Usage) {
    let mut text = String::new();
    loop {
        match g.next().await.expect("step") {
            Step::Text { delta, .. } => text.push_str(&delta),
            Step::Done { tail, finish, usage, .. } => {
                text.push_str(&tail);
                return (text, finish, usage);
            }
        }
    }
}

#[tokio::test]
async fn generation_end_to_end() {
    let a = app(1);
    let p = build_params(&a, ids("hello"), Knobs { max_tokens: Some(5), ignore_eos: true, ..knobs() }).unwrap();
    let mut g = Generation::start(&a, "t1".into(), p).unwrap();
    let (text, fin, usage) = collect(&mut g).await;
    assert_eq!((text.as_str(), &fin), ("hello", &FinishOut::Length));
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (5, 5));
    assert!(g.next().await.is_none(), "nothing after Done");
    drop(g);
    assert_eq!(a.active.load(Ordering::SeqCst), 0);
    assert!(a.inflight.lock().unwrap().is_empty());

    // EOS ends with the stop id as matched_stop.
    let p = build_params(&a, ids("hi"), Knobs { max_tokens: Some(10), stop_token_ids: vec![3], ..knobs() }).unwrap();
    let mut g = Generation::start(&a, "t2".into(), p).unwrap();
    let (text, fin, _) = collect(&mut g).await;
    assert_eq!(text, "hi");
    assert!(matches!(fin, FinishOut::Stop(Some(ref v)) if v.is_u64()), "{fin:?}");
}

#[tokio::test]
async fn stop_string_cancels_and_drop_cancels() {
    let a = app(2);
    let p = build_params(
        &a,
        ids("abcSTOPdef"),
        Knobs { max_tokens: Some(50), ignore_eos: true, stop: vec!["STOP".into()], ..knobs() },
    )
    .unwrap();
    let mut g = Generation::start(&a, "t3".into(), p).unwrap();
    let (text, fin, _) = collect(&mut g).await;
    assert_eq!(text, "abc");
    assert_eq!(fin, FinishOut::Stop(Some(json!("STOP"))));
    // Release the finished generation: rebinding `g` below would only shadow
    // it, keeping it alive (and counted as active) until the end of the test.
    drop(g);
    assert_eq!(a.active.load(Ordering::SeqCst), 0);

    // Dropping an unfinished generation (client gone) cancels it.
    let p = build_params(&a, ids("zz"), Knobs { max_tokens: Some(50), ignore_eos: true, ..knobs() }).unwrap();
    let mut g = Generation::start(&a, "t4".into(), p).unwrap();
    assert!(matches!(g.next().await, Some(Step::Text { .. })));
    drop(g);
    let t0 = Instant::now();
    while a.backend.load().running() + a.backend.load().queued() > 0 {
        assert!(t0.elapsed() < Duration::from_secs(5), "cancel on drop did not free the backend");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(a.metrics.disconnected.get(), 1);
    assert_eq!(a.active.load(Ordering::SeqCst), 0);
}

/// A request the frontend aborts by shutting the backend down after a
/// backend failure reports an error; the same abort without a failure stays
/// `Abort` (a graceful shutdown past its drain deadline).
#[tokio::test]
async fn abort_after_a_backend_failure_reports_an_error() {
    for failed in [false, true] {
        let a = app(2);
        let p = build_params(&a, ids("zz"), Knobs { max_tokens: Some(50), ignore_eos: true, ..knobs() }).unwrap();
        let mut g = Generation::start(&a, "t-fail".into(), p).unwrap();
        assert!(matches!(g.next().await, Some(Step::Text { .. })));
        if failed {
            a.backend_failure.set("worker rank 0 exited".into()).unwrap();
        }
        a.backend.shutdown(Duration::ZERO);
        let (_, fin, _) = collect(&mut g).await;
        if failed {
            assert!(matches!(&fin, FinishOut::Error(e) if e.contains("worker rank 0 exited")), "{fin:?}");
        } else {
            assert_eq!(fin, FinishOut::Abort);
        }
    }
}

#[tokio::test]
async fn draining_rejects_new_work() {
    let a = app(1);
    a.draining.store(true, Ordering::SeqCst);
    let p = build_params(&a, ids("x"), knobs()).unwrap();
    assert!(matches!(Generation::start(&a, "t5".into(), p), Err(inferground_backend::Reject::Busy)));
}

#[test]
fn single_rank_is_not_routed() {
    let a = app(1);
    assert!(a.route(&ids("abc"), None, None).is_none());
}

#[test]
fn metrics_text_has_the_families() {
    let a = app(1);
    a.metrics.request("chat", 200);
    a.metrics.ttft.observe(0.02);
    let text = a.metrics.render("mock", &a.backend.load(), &a.backend.metrics(), None, a.opts.metrics_compat);
    for family in [
        "inferground:requests_total{model_name=\"mock\",route=\"chat\",status=\"200\"} 1",
        "# TYPE inferground:time_to_first_token_seconds histogram",
        "inferground:time_to_first_token_seconds_count{model_name=\"mock\"} 1",
        "inferground:num_running_reqs{model_name=\"mock\"} 0",
        "# TYPE inferground:mock_steps_total counter",
    ] {
        assert!(text.contains(family), "missing `{family}` in\n{text}");
    }
}

#[tokio::test]
async fn health_endpoints_agree_during_warmup() {
    use axum::extract::State;
    use axum::http::StatusCode;
    let a = app(1);
    a.warm.store(false, Ordering::SeqCst);
    assert_eq!(super::misc::health(State(a.clone())).await.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        super::misc::health_generate(State(a.clone())).await.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "/health_generate must not report ready before warmup finished"
    );
    a.warm.store(true, Ordering::SeqCst);
    assert_eq!(super::misc::health(State(a.clone())).await.status(), StatusCode::OK);
    assert_eq!(super::misc::health_generate(State(a.clone())).await.status(), StatusCode::OK);
    a.draining.store(true, Ordering::SeqCst);
    assert_eq!(super::misc::health(State(a.clone())).await.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(super::misc::health_generate(State(a)).await.status(), StatusCode::SERVICE_UNAVAILABLE);
}

/// Records what it was asked to compile; constrains nothing.
struct RecordingCompiler(Mutex<Vec<(super::Constraint, bool, bool)>>);

impl super::GrammarCompiler for RecordingCompiler {
    fn compile(
        &self,
        c: &super::Constraint,
        force_reasoning: bool,
        ignore_eos: bool,
    ) -> anyhow::Result<Option<inferground_backend::GrammarHandle>> {
        self.0.lock().unwrap().push((c.clone(), force_reasoning, ignore_eos));
        Ok(None)
    }
}

#[test]
fn tool_choice_constraints_and_conflicts() {
    use super::openai::{pick_constraint, tool_constraint};
    use super::{Constraint, ToolConstraint};
    let tools = vec![
        json!({"type": "function", "function": {"name": "a", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}}),
        json!({"type": "function", "function": {"name": "b"}}),
    ];

    // No grammar compiler (mock): auto is parse-only, forced is refused.
    let a = app(1);
    assert_eq!(tool_constraint(&a, &tools, false, None, true, true).unwrap(), None);
    assert_eq!(tool_constraint(&a, &tools, true, None, true, true).unwrap_err().0, 400);

    // With a compiler: every tool for required, only the named one for named.
    let mut with_grammar = app(1);
    let rec = Arc::new(RecordingCompiler(Mutex::new(Vec::new())));
    Arc::get_mut(&mut with_grammar).unwrap().format.grammar = Some(rec.clone());
    let req = tool_constraint(&with_grammar, &tools, true, None, false, true).unwrap().unwrap();
    let Constraint::Tools(ToolConstraint { functions, any_strict, required, named, parallel, enable_thinking, block_eos_in_reasoning }) =
        req.clone()
    else {
        panic!()
    };
    assert!(!block_eos_in_reasoning, "off unless the server turns it on");
    assert_eq!(functions.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
    assert_eq!(functions[1].parameters, serde_json::Value::Null, "missing parameters stay null (SGLang's None)");
    assert!(functions.iter().all(|f| f.strict.is_none()) && !any_strict, "strict as written: absent");
    assert!(required && !named && !parallel && enable_thinking);
    let Some(Constraint::Tools(t)) = tool_constraint(&with_grammar, &tools, true, Some("b"), true, false).unwrap() else { panic!() };
    assert_eq!((t.functions.len(), t.functions[0].name.as_str(), t.named, t.enable_thinking), (1, "b", true, false));

    // `strict` per tool; any_strict looks at every offered tool, also when
    // tool_choice names a non-strict one (SGLang decides on all of them).
    let strict_tools = vec![tools[0].clone(), json!({"type": "function", "function": {"name": "b", "strict": true}})];
    let Some(Constraint::Tools(t)) = tool_constraint(&with_grammar, &strict_tools, false, None, true, true).unwrap() else { panic!() };
    assert_eq!(t.functions.iter().map(|f| f.strict).collect::<Vec<_>>(), [None, Some(true)]);
    assert!(t.any_strict && !t.required, "auto with a strict tool");
    let Some(Constraint::Tools(t)) = tool_constraint(&with_grammar, &strict_tools, true, Some("a"), true, true).unwrap() else { panic!() };
    assert!(t.any_strict && t.functions[0].strict.is_none() && t.functions.len() == 1);

    // forced_tool_block_eos_in_reasoning: only a forced tool_choice gets it.
    let mut blocking = app(1);
    Arc::get_mut(&mut blocking).unwrap().format.grammar = Some(rec.clone());
    Arc::get_mut(&mut blocking).unwrap().opts.forced_tool_block_eos_in_reasoning = true;
    for (forced, named) in [(true, None), (true, Some("a"))] {
        let Some(Constraint::Tools(t)) = tool_constraint(&blocking, &tools, forced, named, true, true).unwrap() else { panic!() };
        assert!(t.block_eos_in_reasoning, "forced={forced} named={named:?}");
    }
    let Some(Constraint::Tools(t)) = tool_constraint(&blocking, &tools, false, None, true, true).unwrap() else { panic!() };
    assert!(!t.block_eos_in_reasoning, "tool_choice auto never blocks EOS");
    assert_eq!(tool_constraint(&with_grammar, &tools, true, Some("zz"), true, true).unwrap_err().0, 400, "unknown named tool");

    // SGLang 0.5.22 conflict rule.
    let explicit = Some(Constraint::JsonObject);
    assert_eq!(pick_constraint(explicit.clone(), Some(req.clone()), true).unwrap_err().0, 400, "forced + response_format");
    assert_eq!(pick_constraint(explicit.clone(), Some(req.clone()), false).unwrap(), explicit, "auto: response_format wins");
    assert_eq!(pick_constraint(None, Some(req.clone()), false).unwrap(), Some(req.clone()));
    assert_eq!(pick_constraint(None, None, false).unwrap(), None);

    // build_params hands the constraint, force_reasoning and ignore_eos to the compiler; a
    // constraint the model does not apply leaves ignore_eos as it is.
    for ignore_eos in [false, true] {
        let k = Knobs { constraint: Some(req.clone()), force_reasoning: true, ignore_eos, ..knobs() };
        let p = build_params(&with_grammar, ids("hi"), k).unwrap();
        assert!(p.grammar.is_none());
        assert_eq!(p.stop_token_ids.is_empty(), ignore_eos);
        assert!(matches!(rec.0.lock().unwrap().last(), Some((Constraint::Tools(_), true, i)) if *i == ignore_eos));
    }
}

/// A non-boolean `function.strict` fails request parsing (400) before any
/// other check; the same body with a boolean or null `strict` is served, so
/// the 400 comes from `strict` alone.
#[tokio::test]
async fn function_strict_must_be_a_boolean() {
    // Room for the rendered tool definitions (app(1) has a 64-token context).
    let a = app_cfg(1, 4096, &[]);
    let body = |strict: serde_json::Value| {
        serde_json::to_vec(&json!({
            "model": "mock",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}, "strict": strict}}],
        }))
        .unwrap()
    };
    for bad in [json!("yes"), json!(1), json!({"on": true})] {
        let (status, out) = post_raw(&a, "/v1/chat/completions", body(bad.clone())).await;
        assert_eq!(status, 400, "strict = {bad}: {out}");
        let message = out["error"]["message"].as_str().unwrap_or_default();
        assert!(message.starts_with("invalid request body") && message.contains("boolean"), "strict = {bad}: {message}");
    }
    for ok in [json!(true), json!(false), serde_json::Value::Null] {
        let (status, out) = post_raw(&a, "/v1/chat/completions", body(ok.clone())).await;
        assert_eq!(status, 200, "strict = {ok}: {out}");
    }
}

/// `function.parameters` is optional, as in the OpenAI API and SGLang: a tool
/// without it is served (it reads as `"parameters": null`), also forced; a
/// body that is invalid for another reason keeps its own 400.
#[tokio::test]
async fn function_parameters_are_optional() {
    use super::openai::fill_missing_parameters;
    let a = app_cfg(1, 4096, &[]);
    let body = |function: serde_json::Value, extra: serde_json::Value| {
        let mut b = json!({
            "model": "mock",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 2,
            "tools": [{"type": "function", "function": function}],
        });
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        serde_json::to_vec(&b).unwrap()
    };
    for f in [json!({"name": "f"}), json!({"name": "f", "parameters": null}), json!({"name": "f", "description": "d", "strict": true})] {
        for extra in [json!({}), json!({"tool_choice": "none"}), json!({"stream": true})] {
            let (status, out) = post_raw(&a, "/v1/chat/completions", body(f.clone(), extra.clone())).await;
            assert_eq!(status, 200, "{f} {extra}: {out}");
        }
    }
    // A body is refused with the request type's error for it: the body as
    // sent when it has no key to fill; when it has, the same body with
    // `"parameters": null` written out (the message without its line and
    // column, which depend on where a client would write the key).
    let parse_error = |b: &[u8]| {
        let e = serde_json::from_slice::<openai_protocol::chat::ChatCompletionRequest>(b).unwrap_err();
        (e.to_string(), format!("invalid request body: {e}"))
    };
    let without_position = |m: &str| m.split(" at line ").next().unwrap().to_owned();
    let refused = |out: &serde_json::Value| out["error"]["message"].as_str().unwrap_or_default().to_owned();
    // No missing key: the error is unchanged, position included.
    for bad in [
        body(json!({"name": "f", "parameters": {}, "strict": "yes"}), json!({})),
        body(json!({"parameters": {}}), json!({})),
        body(json!({"name": "f", "parameters": null}), json!({"top_p": "high"})),
        b"{\"model\": 1}".to_vec(),
        b"{\"messages\": [".to_vec(),
    ] {
        let (status, out) = post_raw(&a, "/v1/chat/completions", bad.clone()).await;
        assert_eq!((status, refused(&out)), (400, parse_error(&bad).1), "{}", String::from_utf8_lossy(&bad));
    }
    // A missing key and another problem: the explicit-null body's error,
    // never the missing key. In the last two the body as sent would fail on
    // the missing key first.
    let raw_body = |tools: &str, rest: &str| {
        format!(r#"{{"model": "mock", "messages": [{{"role": "user", "content": "hi"}}], "tools": [{tools}]{rest}}}"#).into_bytes()
    };
    let g_bad = r#"{"type": "function", "function": {"name": "g", "strict": "yes"}}"#;
    let cases: Vec<(Vec<u8>, Vec<u8>)> = vec![
        (body(json!({"name": "f", "strict": "yes"}), json!({})), body(json!({"name": "f", "parameters": null, "strict": "yes"}), json!({}))),
        (body(json!({"name": "f"}), json!({"max_tokens": "two"})), body(json!({"name": "f", "parameters": null}), json!({"max_tokens": "two"}))),
        (body(json!({"name": "f"}), json!({"messages": [{"role": "user"}]})), body(json!({"name": "f", "parameters": null}), json!({"messages": [{"role": "user"}]}))),
        (body(json!({"description": "d"}), json!({})), body(json!({"description": "d", "parameters": null}), json!({}))),
        (
            raw_body(r#"{"type": "function", "function": {"name": "f"}}"#, r#", "top_p": "high""#),
            raw_body(r#"{"type": "function", "function": {"name": "f", "parameters": null}}"#, r#", "top_p": "high""#),
        ),
        (
            raw_body(&format!(r#"{{"type": "function", "function": {{"name": "f"}}}}, {g_bad}"#), ""),
            raw_body(&format!(r#"{{"type": "function", "function": {{"name": "f", "parameters": null}}}}, {g_bad}"#), ""),
        ),
    ];
    for (i, (missing, null)) in cases.iter().enumerate() {
        let want = format!("invalid request body: {}", without_position(&parse_error(null).0));
        let (status, out) = post_raw(&a, "/v1/chat/completions", missing.clone()).await;
        assert_eq!((status, refused(&out)), (400, want), "{}", String::from_utf8_lossy(missing));
        assert!(!refused(&out).contains("parameters"), "{out}");
        if i >= 4 {
            assert!(parse_error(missing).0.contains("missing field `parameters`"), "case {i} must fail on the key as sent");
        }
    }
    // The success side of the same rule: with the key missing or null, the
    // same bodies without the other problem are served.
    for b in [raw_body(r#"{"type": "function", "function": {"name": "f"}}"#, ""), raw_body(r#"{"type": "function", "function": {"name": "f", "parameters": null}}"#, "")] {
        let (status, out) = post_raw(&a, "/v1/chat/completions", b).await;
        assert_eq!(status, 200, "{out}");
    }

    // The fill touches only function tools without the key, of the request
    // and of its messages.
    let mut raw = json!({
        "tools": [{"type": "function", "function": {"name": "a"}}, {"type": "function", "function": {"name": "b", "parameters": {"type": "object"}}}],
        "messages": [{"role": "system", "content": "", "tools": [{"type": "function", "function": {"name": "c"}}]}, {"role": "user", "content": "x"}],
    });
    assert!(fill_missing_parameters(&mut raw));
    assert_eq!(raw["tools"][0]["function"], json!({"name": "a", "parameters": null}));
    assert_eq!(raw["tools"][1]["function"]["parameters"], json!({"type": "object"}));
    assert_eq!(raw["messages"][0]["tools"][0]["function"], json!({"name": "c", "parameters": null}));
    assert!(!fill_missing_parameters(&mut raw), "nothing left to fill");
}

#[tokio::test]
async fn warmup_follows_the_backend_length_hint_and_skips_on_rejection() {
    use super::misc::{probe_params, run_warmup, Warmup};
    // A backend that only takes 8192-token prompts and says so: the probe is
    // built at that length and the warmup runs end to end.
    let only_8192 = [("accepted_prompt_lens", json!([8192]))];
    let a = app_cfg(0, 9000, &only_8192);
    assert_eq!(probe_params(&a, "The capital city of France is", 8).input_ids.len(), 8192);
    assert_eq!(run_warmup(&a).await, Warmup::Done);

    // The same backend without the hint rejects the natural short probe:
    // the warmup is skipped (a warning), not a startup failure.
    let a = app_cfg(0, 9000, &[("accepted_prompt_lens", json!([8192])), ("report_warmup_len", json!(false))]);
    assert!(matches!(run_warmup(&a).await, Warmup::Skipped(m) if m.contains("8192")));

    // A backend that is not serving (Busy) fails the warmup: only a refusal
    // of the request itself (Invalid / TooLong) skips it.
    let a = app_cfg(0, 64, &[]);
    a.backend.shutdown(Duration::from_millis(0));
    assert!(matches!(run_warmup(&a).await, Warmup::Failed(_)));
}

#[test]
fn health_failure_after_backend_shutdown_keeps_the_graceful_exit() {
    use super::{ExitReason, ExitState};
    // Signal, drain, then `backend.shutdown`: a backend that reports
    // `Failed("stopping")` from then on does not turn the exit into a failure.
    let e = ExitState::default();
    e.request_shutdown();
    e.backend_stopping();
    assert!(!e.backend_failed("stopping".into()));
    assert_eq!(e.reason(), ExitReason::Shutdown);

    // A real failure during the drain, before `backend.shutdown`, still counts.
    let e = ExitState::default();
    e.request_shutdown();
    assert!(e.backend_failed("rank 3 died".into()));
    assert_eq!(e.reason(), ExitReason::BackendFailed("rank 3 died".into()));

    // A failure before the signal is kept by the later shutdown request.
    let e = ExitState::default();
    assert!(e.backend_failed("rank 0 died".into()));
    e.request_shutdown();
    e.backend_stopping();
    assert_eq!(e.reason(), ExitReason::BackendFailed("rank 0 died".into()));

    // Warmup failures always count; no failure at all is a graceful exit.
    let e = ExitState::default();
    e.backend_stopping();
    e.fail("warmup failed: x".into());
    assert_eq!(e.reason(), ExitReason::BackendFailed("warmup failed: x".into()));
    assert_eq!(ExitState::default().reason(), ExitReason::Shutdown);
}

async fn post_raw<B: ModelBackend>(a: &Arc<App<B>>, path: &str, body: Vec<u8>) -> (u16, serde_json::Value) {
    use tower::ServiceExt as _;
    let req = axum::http::Request::post(path)
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body))
        .unwrap();
    let res = super::router(a.clone()).oneshot(req).await.unwrap();
    let status = res.status().as_u16();
    let bytes = axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null))
}

/// The body limit follows max_model_len: a token-id prompt longer than the
/// context (here 3.6 MB of JSON, past axum's old 2 MiB default)
/// reaches the length check and gets 400, as with SGLang; a body past the
/// limit gets 413 with an error body in the endpoint's format.
#[tokio::test]
async fn body_limit_follows_max_model_len_and_413_is_json() {
    let a = app(1);
    assert_eq!(super::body_limit(64), 64 * 16 + (16 << 20));
    assert_eq!(super::body_limit(1 << 20), 32 << 20, "1M context: 32 MiB, below a 64 MiB abuse probe");

    let prompt: Vec<u32> = vec![10; 1_200_000];
    let body = serde_json::to_vec(&json!({"model": "mock", "prompt": prompt, "max_tokens": 1})).unwrap();
    assert!(body.len() > 2 << 20, "past axum's default limit: {} bytes", body.len());
    let (st, err) = post_raw(&a, "/v1/completions", body).await;
    assert_eq!(st, 400, "{err}");
    assert!(err["error"]["message"].is_string(), "{err}");

    let big = vec![b' '; super::body_limit(64) + 1];
    let (st, err) = post_raw(&a, "/v1/chat/completions", big.clone()).await;
    assert_eq!(st, 413);
    assert_eq!(err["error"]["code"], 413, "{err}");
    let (st, err) = post_raw(&a, "/v1/messages", big).await;
    assert_eq!(st, 413);
    assert_eq!((err["type"].as_str(), err["error"]["type"].as_str()), (Some("error"), Some("request_too_large")), "{err}");
}

/// The JSON parser refuses its own marker key inside itself, and the request gets a 400.
#[tokio::test]
async fn nested_parser_markers_are_a_bad_request() {
    let a = app(1);
    let marker = |inner: &str| json!({"$serde_json::private::RawValue": inner}).to_string();
    let nested = marker(&marker("1"));
    let path = "/v1/chat/completions";
    let fields = r#""model":"mock","max_tokens":2,"messages":[{"role":"user","content":"hi"}]"#;
    let (st, v) = post_raw(&a, path, format!(r#"{{{fields},"unknown":{nested}}}"#).into_bytes()).await;
    assert_eq!(st, 400, "{v}");
    let (st, v) = post_raw(&a, path, format!(r#"{{{fields},"unknown":1}}"#).into_bytes()).await;
    assert_eq!(st, 200, "{v}");
}

/// `text_offset` counts characters after an echoed Chinese prompt, streaming and not.
#[tokio::test]
async fn completion_text_offsets_count_characters_after_echo() {
    use tower::ServiceExt as _;
    let a = app(1);
    let body = |stream: bool| {
        json!({"model": "mock", "prompt": "\u{4f60}\u{597d}", "echo": true, "logprobs": 1, "max_tokens": 6, "ignore_eos": true, "stream": stream})
    };
    let (st, v) = post_raw(&a, "/v1/completions", serde_json::to_vec(&body(false)).unwrap()).await;
    assert_eq!(st, 200, "{v}");
    let choice = &v["choices"][0];
    assert!(choice["text"].as_str().unwrap().starts_with("\u{4f60}\u{597d}"), "{v}");
    let check = |lp: &serde_json::Value, mut want: u64| {
        let tokens = lp["tokens"].as_array().unwrap();
        for (token, offset) in tokens.iter().zip(lp["text_offset"].as_array().unwrap()) {
            assert_eq!(offset.as_u64(), Some(want), "{lp}");
            want += token.as_str().unwrap().chars().count() as u64;
        }
        tokens.len()
    };
    assert!(check(&choice["logprobs"], 2) > 0, "{v}");

    let req = axum::http::Request::post("/v1/completions")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body(true).to_string()))
        .unwrap();
    let res = super::router(a.clone()).oneshot(req).await.unwrap();
    let sse = String::from_utf8(axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap();
    let (mut text, mut tokens) = (String::new(), 0);
    for data in sse.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]") {
        let v: serde_json::Value = serde_json::from_str(data).unwrap();
        let choice = &v["choices"][0];
        if choice["logprobs"].is_object() {
            tokens += check(&choice["logprobs"], text.chars().count() as u64);
        }
        text.push_str(choice["text"].as_str().unwrap_or(""));
    }
    assert!(text.starts_with("\u{4f60}\u{597d}") && tokens > 0, "{sse}");
}

/// The thinking switch the reasoning parser uses follows SGLang's
/// `normalize_reasoning_inputs`: explicit kwargs, then the reasoning effort
/// ("none" turns it off), then `reasoning.enabled`, then on.
#[test]
fn thinking_switch_follows_reasoning_effort() {
    use super::openai::thinking_enabled;
    let kw = |v: serde_json::Value| v.as_object().cloned().unwrap_or_default();
    let none = json!({});
    assert!(thinking_enabled(&kw(json!({})), &none));
    assert!(!thinking_enabled(&kw(json!({})), &json!({"reasoning_effort": "none"})));
    assert!(thinking_enabled(&kw(json!({})), &json!({"reasoning_effort": "low"})));
    assert!(!thinking_enabled(&kw(json!({})), &json!({"reasoning": {"effort": "none"}})));
    assert!(thinking_enabled(&kw(json!({"enable_thinking": true})), &json!({"reasoning_effort": "none"})), "kwargs win");
    assert!(!thinking_enabled(&kw(json!({"thinking": false})), &json!({"reasoning_effort": "high"})), "kwargs win");
}

/// A mock app with `dp` ranks (and the front-end router over them). The queue
/// limit is far above any burst a test submits, so a synchronous burst never
/// depends on the mock scheduler draining the queue in time.
fn app_dp(dp: u64, latency_ms: u64) -> Arc<App<MockBackend>> {
    app_cfg_queue(latency_ms, 1024, 1024, &[("dp_ranks", json!(dp)), ("max_running", json!(256))])
}

/// Cold prompts with no shared prefix (distinct first byte), so the router
/// balances them by load alone.
fn cold_prompt(i: usize) -> Vec<u32> {
    ids(&format!("{}{i:04}", (b'0' + i as u8) as char))
}

fn in_flight(a: &App<MockBackend>) -> Vec<usize> {
    a.router.as_ref().expect("a router").in_flight()
}

/// Concurrent requests see each other: the router counts a request from the
/// moment it picks the rank (SGLang WorkerLoadGuard), so a burst spreads
/// evenly instead of piling onto the rank the stale load snapshot favours,
/// and every way a request ends gives its unit back.
#[tokio::test]
async fn dp_routing_spreads_a_burst_and_every_end_releases() {
    let a = app_dp(8, 20);
    let long = || Knobs { max_tokens: Some(200), ignore_eos: true, ..knobs() };
    let mut gens: Vec<Generation<MockBackend>> = (0..64)
        .map(|i| Generation::start(&a, format!("b{i}"), build_params(&a, cold_prompt(i), long()).unwrap()).unwrap())
        .collect();
    let counts = in_flight(&a);
    assert_eq!(counts.iter().sum::<usize>(), 64, "{counts:?}");
    let (lo, hi) = (counts.iter().min().unwrap(), counts.iter().max().unwrap());
    assert!(hi - lo <= 1, "burst spread {counts:?}");
    // The backend saw them per rank (the mock keeps routed ranks apart). Its
    // scheduler steps running requests outside the state lock, so a snapshot
    // taken mid-step can miss some: retry briefly instead of relying on timing.
    let per_rank = |a: &App<MockBackend>| a.backend.load().ranks.iter().map(|r| r.running + r.queued).collect::<Vec<u32>>();
    let t0 = Instant::now();
    while per_rank(&a).iter().sum::<u32>() != 64 && t0.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(per_rank(&a).iter().sum::<u32>(), 64, "{:?}", per_rank(&a));

    // Cancelled through the backend (as /abort_request does): released at the end.
    for g in gens.iter().take(8) {
        a.backend.cancel(g.handle());
    }
    for g in gens.iter_mut().take(8) {
        let (_, fin, _) = collect(g).await;
        assert_eq!(fin, FinishOut::Abort);
    }
    assert_eq!(in_flight(&a).iter().sum::<usize>(), 56, "released at Done, before the drop");
    gens.drain(..8);
    // Client gone: dropping the rest releases them.
    gens.clear();
    assert_eq!(in_flight(&a), vec![0; 8]);
}

/// The routed rank stays on the generation after its lease is released (the
/// request log reports it), and a repeated prompt goes back to that rank.
#[tokio::test]
async fn routed_rank_outlives_the_lease_and_repeats_return_to_it() {
    let a = app_dp(8, 1);
    let p = ids(&"shared context ".repeat(40));
    let mut g = Generation::start(&a, "r0".into(), build_params(&a, p.clone(), knobs()).unwrap()).unwrap();
    let first = g.routed_rank.expect("a routed rank with 8 ranks");
    collect(&mut g).await;
    assert_eq!(in_flight(&a), vec![0; 8]);
    assert_eq!(g.routed_rank, Some(first));
    for i in 1..9 {
        let mut g = Generation::start(&a, format!("r{i}"), build_params(&a, p.clone(), knobs()).unwrap()).unwrap();
        assert_eq!(g.routed_rank, Some(first), "repeat {i}");
        collect(&mut g).await;
    }
}

/// A repeated prompt (a warmup burst) fills its rank up to the backend's
/// running limit and spills to the other rank instead of queueing there.
#[tokio::test]
async fn a_repeated_prompt_spills_once_its_rank_is_at_the_running_limit() {
    let a = app_cfg_queue(20, 1024, 1024, &[("dp_ranks", json!(2)), ("max_running", json!(32))]);
    let p = ids(&"warmup prompt ".repeat(40));
    let long = || Knobs { max_tokens: Some(200), ignore_eos: true, ..knobs() };
    let gens: Vec<Generation<MockBackend>> = (0..64)
        .map(|i| Generation::start(&a, format!("w{i}"), build_params(&a, p.clone(), long()).unwrap()).unwrap())
        .collect();
    assert_eq!(in_flight(&a), vec![32, 32]);
    drop(gens);
    assert_eq!(in_flight(&a), vec![0, 0]);
}

/// A submit the backend refuses never holds a unit.
#[tokio::test]
async fn dp_routing_releases_on_a_refused_submit() {
    let a = app_cfg(1, 1024, &[("dp_ranks", json!(4)), ("accepted_prompt_lens", json!([9999]))]);
    let p = build_params(&a, cold_prompt(1), knobs()).unwrap();
    assert!(Generation::start(&a, "r".into(), p).is_err());
    assert_eq!(in_flight(&a), vec![0; 4]);
    // Completed requests too.
    let a = app_dp(4, 1);
    let p = build_params(&a, cold_prompt(2), Knobs { max_tokens: Some(3), ignore_eos: true, ..knobs() }).unwrap();
    let mut g = Generation::start(&a, "ok".into(), p).unwrap();
    assert_eq!(in_flight(&a).iter().sum::<usize>(), 1);
    let (_, fin, _) = collect(&mut g).await;
    assert_eq!(fin, FinishOut::Length);
    assert_eq!(in_flight(&a), vec![0; 4], "released at Done");
    // The router's count is in /metrics.
    let text = {
        use axum::extract::State;
        let res = super::misc::metrics(State(a.clone())).await;
        let bytes = axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    };
    assert!(text.contains("inferground:router_in_flight{"), "{text}");
}

/// `/flush_cache` follows SGLang: a busy backend refuses, `timeout=0` (the
/// default) answers 400 at once, a longer timeout waits for idle; a bad
/// timeout is a 400.
#[tokio::test]
async fn flush_cache_waits_for_idle_up_to_its_timeout() {
    let a = app(5);
    let p = build_params(&a, ids("abc"), Knobs { max_tokens: Some(40), ignore_eos: true, ..knobs() }).unwrap();
    let g = Generation::start(&a, "f".into(), p).unwrap();
    let (st, err) = post_raw(&a, "/flush_cache?timeout=0", vec![]).await;
    assert_eq!(st, 400, "{err}");
    assert!(err["error"]["message"].as_str().is_some_and(|m| m.starts_with(inferground_backend::FLUSH_BUSY_PREFIX)), "{err}");
    // The request finishes in the background (~200 ms); a 5 s timeout waits for it.
    let t0 = Instant::now();
    let (st, body) = post_raw(&a, "/flush_cache?timeout=5", vec![]).await;
    assert_eq!(st, 200, "{body}");
    assert!(t0.elapsed() < Duration::from_secs(5));
    drop(g);
    for bad in ["-1", "NaN", "inf"] {
        let (st, _) = post_raw(&a, &format!("/flush_cache?timeout={bad}"), vec![]).await;
        assert_eq!(st, 400, "timeout={bad}");
    }
}

/// The mock backend without its own `flush_cache`: a backend whose prefix
/// cache is off or absent.
struct NoCache(MockBackend);

/// A backend that does not override `served_max_model_len` serves the length as resolved.
#[test]
fn served_max_model_len_defaults_to_the_resolved_length() {
    let sched = inferground_backend::ConfigTable::new();
    for len in [1, 4096, 917_110] {
        assert_eq!(NoCache::served_max_model_len(&sched, len), len);
    }
}

impl ModelBackend for NoCache {
    fn build_info() -> inferground_backend::BuildInfo {
        MockBackend::build_info()
    }
    fn profile(weights: &WeightsInfo) -> anyhow::Result<ModelProfile> {
        MockBackend::profile(weights)
    }
    fn launch(spec: LaunchSpec) -> anyhow::Result<Self> {
        MockBackend::launch(spec).map(NoCache)
    }
    fn worker_main(args: inferground_backend::WorkerArgs) -> ! {
        MockBackend::worker_main(args)
    }
    fn capabilities(&self) -> &inferground_backend::Capabilities {
        self.0.capabilities()
    }
    fn submit(
        &self,
        req: inferground_backend::GenRequest,
        sink: inferground_backend::EventSink,
    ) -> Result<inferground_backend::ReqHandle, inferground_backend::Reject> {
        self.0.submit(req, sink)
    }
    fn cancel(&self, h: inferground_backend::ReqHandle) {
        self.0.cancel(h)
    }
    fn load(&self) -> inferground_backend::LoadSnapshot {
        self.0.load()
    }
    fn health(&self) -> inferground_backend::Health {
        self.0.health()
    }
    fn metrics(&self) -> inferground_backend::BackendMetrics {
        self.0.metrics()
    }
    fn shutdown(&self, drain: Duration) {
        self.0.shutdown(drain)
    }
}

/// A backend on the default `flush_cache` (prefix cache off or absent)
/// answers `/flush_cache` with 200, as SGLang with `--disable-radix-cache`:
/// nothing is cached, nothing to clear.
#[tokio::test]
async fn flush_cache_without_a_prefix_cache_succeeds() {
    let a = app_backend(1, 64, 8, &[], Arc::new(ByteCodec), NoCache);
    for path in ["/flush_cache", "/flush_cache?tier=device", "/flush_cache?tier=all&timeout=0"] {
        let (st, body) = post_raw(&a, path, vec![]).await;
        assert_eq!(st, 200, "{path}: {body}");
        assert!(body["flushed"].is_string(), "{path}: {body}");
    }
}

/// `logit_bias` (OpenAI semantics, SGLang key handling): keys are integer token
/// ids, deduplicated after parsing with the later entry winning; values
/// outside [-100, 100], negative or non-integer keys and ids past the
/// vocabulary are 400s.
#[test]
fn logit_bias_keys_and_values() {
    use super::openai::{logit_bias, logit_bias_ids};
    let parse = |body: &str| {
        let entries = logit_bias(&axum::body::Bytes::from(body.to_string())).unwrap().unwrap_or_default();
        logit_bias_ids(entries, 260)
    };
    // "1" and "01" are one token; request order decides, not hash order.
    assert_eq!(parse(r#"{"logit_bias": {"1": 5, "01": -5}}"#).unwrap(), vec![(1, -5.0)]);
    assert_eq!(parse(r#"{"logit_bias": {"01": -5, "1": 5}}"#).unwrap(), vec![(1, 5.0)]);
    // A key repeated verbatim: the last occurrence wins (as json.loads).
    assert_eq!(parse(r#"{"logit_bias": {"7": 1, "7": 2}}"#).unwrap(), vec![(7, 2.0)]);
    // Sorted by token id; the bounds are allowed.
    assert_eq!(parse(r#"{"logit_bias": {"9": 100, "+3": -100}}"#).unwrap(), vec![(3, -100.0), (9, 100.0)]);
    assert_eq!(parse(r#"{"logit_bias": null}"#).unwrap(), vec![]);
    assert_eq!(parse(r#"{}"#).unwrap(), vec![]);
    for (body, why) in [
        (r#"{"logit_bias": {"7": 100.01}}"#, "above 100"),
        (r#"{"logit_bias": {"7": -1e9}}"#, "below -100"),
        (r#"{"logit_bias": {"7": 1, "7": 101}}"#, "an overridden entry is still checked"),
        (r#"{"logit_bias": {"-1": 1}}"#, "negative key"),
        (r#"{"logit_bias": {"x": 1}}"#, "non-integer key"),
        (r#"{"logit_bias": {"1.5": 1}}"#, "fractional key"),
        (r#"{"logit_bias": {"": 1}}"#, "empty key"),
        (r#"{"logit_bias": {"260": 1}}"#, "past the vocabulary"),
        (r#"{"logit_bias": {"99999999999999999999999": 1}}"#, "past i64"),
    ] {
        assert_eq!(parse(body).err().map(|e| e.0), Some(400), "{why}: {body}");
    }
}

/// Both OpenAI routes reject an out-of-range `logit_bias` with a 400 error
/// body and accept one inside the bounds.
#[tokio::test]
async fn logit_bias_out_of_range_is_400_on_both_routes() {
    let a = app(1);
    let chat = |bias: serde_json::Value| {
        json!({"model": "mock", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "logit_bias": bias})
    };
    let comp = |bias: serde_json::Value| json!({"model": "mock", "prompt": "hi", "max_tokens": 2, "logit_bias": bias});
    for (path, body) in [
        ("/v1/chat/completions", chat(json!({"7": 150}))),
        ("/v1/completions", comp(json!({"7": -150}))),
        ("/v1/chat/completions", chat(json!({"-7": 1}))),
        ("/v1/completions", comp(json!({"seven": 1}))),
    ] {
        let (st, err) = post_raw(&a, path, serde_json::to_vec(&body).unwrap()).await;
        assert_eq!(st, 400, "{path} {body}: {err}");
        assert!(err["error"]["message"].as_str().is_some_and(|m| m.contains("logit_bias")), "{err}");
    }
    for (path, body) in [("/v1/chat/completions", chat(json!({"7": 100, "07": -3}))), ("/v1/completions", comp(json!({"7": -100})))] {
        let (st, res) = post_raw(&a, path, serde_json::to_vec(&body).unwrap()).await;
        assert_eq!(st, 200, "{path} {body}: {res}");
    }
}

/// [`ByteCodec`] that takes `cost` per tokenization (encode or chat render)
/// and counts the calls, standing in for a real tokenizer on a long prompt.
struct SlowCodec {
    cost: Duration,
    calls: AtomicUsize,
}

impl SlowCodec {
    fn new(cost: Duration) -> Arc<Self> {
        Arc::new(Self { cost, calls: AtomicUsize::new(0) })
    }

    fn work(&self) {
        self.calls.fetch_add(1, Ordering::SeqCst);
        std::thread::sleep(self.cost);
    }
}

impl TextCodec for SlowCodec {
    fn encode(&self, text: &str, add_special_tokens: bool) -> anyhow::Result<Vec<u32>> {
        self.work();
        ByteCodec.encode(text, add_special_tokens)
    }
    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String> {
        ByteCodec.decode(ids, skip_special_tokens)
    }
    fn render_chat(&self, request: &serde_json::Value) -> anyhow::Result<super::codec::Rendered> {
        self.work();
        ByteCodec.render_chat(request)
    }
    fn decoder(&self, prompt_ids: &[u32], skip_special_tokens: bool) -> Box<dyn super::codec::TokenDecoder> {
        ByteCodec.decoder(prompt_ids, skip_special_tokens)
    }
    fn vocab_size(&self) -> u32 {
        ByteCodec.vocab_size()
    }
}

/// POST through the router; returns status, `Retry-After` and the body.
async fn post_full(a: &Arc<App<MockBackend>>, path: &str, body: &serde_json::Value) -> (u16, Option<u64>, serde_json::Value) {
    use tower::ServiceExt as _;
    let req = axum::http::Request::post(path)
        .header("content-type", "application/json")
        .body(axum::body::Body::from(serde_json::to_vec(body).unwrap()))
        .unwrap();
    let res = super::router(a.clone()).oneshot(req).await.unwrap();
    let status = res.status().as_u16();
    let retry = res
        .headers()
        .get(axum::http::header::RETRY_AFTER)
        .map(|v| v.to_str().unwrap().parse::<u64>().expect("Retry-After is whole seconds"));
    let bytes = axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap();
    (status, retry, serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null))
}

/// Hold `n` requests in the backend (long outputs). The mock moves waiting
/// requests into its running set only at a scheduling step, so a submit can
/// see the queue full until the next step: retry until it is taken.
fn fill(a: &Arc<App<MockBackend>>, n: usize) -> Vec<Generation<MockBackend>> {
    let deadline = Instant::now() + Duration::from_secs(10);
    (0..n)
        .map(|i| loop {
            let p = build_params(a, ids("abc"), Knobs { max_tokens: Some(1000), ignore_eos: true, ..knobs() }).unwrap();
            match Generation::start(a, format!("fill{i}"), p) {
                Ok(g) => break g,
                Err(inferground_backend::Reject::Busy) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5))
                }
                Err(e) => panic!("room in the backend: {e}"),
            }
        })
        .collect()
}

/// A long-document request per generation route (60,000 characters).
fn long_bodies() -> Vec<(&'static str, serde_json::Value)> {
    let doc = "x".repeat(60_000);
    vec![
        ("/v1/chat/completions", json!({"model": "mock", "max_tokens": 4, "messages": [{"role": "user", "content": doc}]})),
        ("/v1/completions", json!({"model": "mock", "max_tokens": 4, "prompt": doc})),
        ("/v1/messages", json!({"model": "mock", "max_tokens": 4, "messages": [{"role": "user", "content": doc}]})),
    ]
}

/// The soak failure: with the backend full, a storm of retries must be
/// refused without tokenizing any of them, every 503 carrying `Retry-After`,
/// while the backend's own admission checks still run for requests that pass.
/// The property is checked by counting codec calls, not by timing: a
/// wall-clock bound on the refusals flips when the suite runs on a loaded host.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn full_backend_refuses_before_tokenizing_with_retry_after() {
    let cost = Duration::from_millis(20);
    let codec = SlowCodec::new(cost);
    let extra = [("max_running", json!(2)), ("dp_ranks", json!(1))];
    let a = app_codec(50, 1 << 20, 2, &extra, codec.clone());
    assert_eq!(a.backend.max_in_flight_requests(), Some(4), "mock: max_running + max_queued_requests");

    let (_, info) = super::misc::server_info(axum::extract::State(a.clone())).await.into_parts();
    let info: serde_json::Value = serde_json::from_slice(&axum::body::to_bytes(info, usize::MAX).await.unwrap()).unwrap();
    assert_eq!(info["max_running_requests"], 2);
    assert_eq!(info["max_in_flight_requests"], 4);
    assert_eq!(info["max_queued_requests"], 2, "the in-flight limit less the running capacity");

    let held = fill(&a, 4);
    let storm = 300;
    let mut tasks = Vec::new();
    for i in 0..storm {
        let (a, (path, body)) = (a.clone(), long_bodies().swap_remove(i % 3));
        tasks.push(tokio::spawn(async move {
            (path, post_full(&a, path, &body).await)
        }));
    }
    for t in tasks {
        let (path, (status, retry, body)) = t.await.unwrap();
        assert_eq!(status, 503, "{path}: {body}");
        let secs = retry.unwrap_or_else(|| panic!("{path}: 503 without Retry-After"));
        assert!((1..=super::admission::MAX_RETRY_AFTER_S).contains(&secs), "{path}: Retry-After {secs}");
    }
    assert_eq!(codec.calls.load(Ordering::SeqCst), 0, "no refused request was tokenized");

    // Room again: the request is tokenized and admitted as before.
    drop(held);
    let deadline = Instant::now() + Duration::from_secs(10);
    let (status, _, body) = loop {
        let r = post_full(&a, "/v1/completions", &json!({"model": "mock", "max_tokens": 1, "prompt": "hello"})).await;
        if r.0 != 503 || Instant::now() > deadline {
            break r;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    assert_eq!(status, 200, "{body}");
    assert!(codec.calls.load(Ordering::SeqCst) >= 1);
}

/// A backend that states no limit: the first refusal is tokenized and
/// answered `Busy` by the backend; the frontend then refuses at that live
/// count without tokenizing until the hold runs out, and again after the
/// next `Busy`. A free slot ends the early refusal at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unstated_limit_is_learned_from_busy() {
    let codec = SlowCodec::new(Duration::from_millis(1));
    let extra = [("max_running", json!(1)), ("dp_ranks", json!(1)), ("report_in_flight_limit", json!(false))];
    let a = app_codec(50, 1 << 20, 1, &extra, codec.clone());
    assert_eq!(a.backend.max_in_flight_requests(), None);
    let (_, info) = super::misc::server_info(axum::extract::State(a.clone())).await.into_parts();
    let info: serde_json::Value = serde_json::from_slice(&axum::body::to_bytes(info, usize::MAX).await.unwrap()).unwrap();
    assert!(info["max_in_flight_requests"].is_null());

    let mut held = fill(&a, 2);
    let body = json!({"model": "mock", "max_tokens": 4, "prompt": "x".repeat(1000)});
    let (status, retry, _) = post_full(&a, "/v1/completions", &body).await;
    assert_eq!((status, retry.is_some()), (503, true), "the backend's own Busy carries Retry-After too");
    assert_eq!(codec.calls.load(Ordering::SeqCst), 1, "the first refusal was tokenized");
    for _ in 0..50 {
        assert_eq!(post_full(&a, "/v1/completions", &body).await.0, 503);
    }
    assert_eq!(codec.calls.load(Ordering::SeqCst), 1, "later refusals at the same count were not");

    tokio::time::sleep(super::admission::BUSY_HOLD + Duration::from_millis(50)).await;
    assert_eq!(post_full(&a, "/v1/completions", &body).await.0, 503);
    assert_eq!(codec.calls.load(Ordering::SeqCst), 2, "after the hold one request reaches the backend again");
    assert_eq!(post_full(&a, "/v1/completions", &body).await.0, 503);
    assert_eq!(codec.calls.load(Ordering::SeqCst), 2, "and its Busy renews the hold");

    held.pop();
    assert!(!a.admission.full(a.active.load(Ordering::SeqCst), None), "a free slot ends the early refusal");
}

#[test]
fn retry_after_follows_queue_depth() {
    use super::admission::{retry_after_secs, MAX_RETRY_AFTER_S};
    assert_eq!(retry_after_secs(0, 8), 1);
    assert_eq!(retry_after_secs(8, 8), 1, "full but nothing waiting");
    assert_eq!(retry_after_secs(16, 8), 2, "one round waiting");
    assert_eq!(retry_after_secs(40, 8), 5);
    assert_eq!(retry_after_secs(10_000, 8), MAX_RETRY_AFTER_S, "capped");
    assert_eq!(retry_after_secs(5, 0), 6, "no running capacity reported: one per waiting request");
}

/// Draining refuses before tokenizing, with Retry-After.
#[tokio::test]
async fn draining_refuses_before_tokenizing() {
    let codec = SlowCodec::new(Duration::from_millis(1));
    let a = app_codec(1, 64, 8, &[], codec.clone());
    a.draining.store(true, Ordering::SeqCst);
    for (path, body) in long_bodies() {
        let (status, retry, _) = post_full(&a, path, &body).await;
        assert_eq!((status, retry.is_some()), (503, true), "{path}");
    }
    assert_eq!(codec.calls.load(Ordering::SeqCst), 0);
}

// ---- A model's own image preprocessor (`ModelBackend::image_preprocessor`) ----

/// The placeholder of the image tests: `@` under [`ByteCodec`].
const IMG: u32 = b'@' as u32 + 4;

/// A preprocessor that expands each placeholder to three, allows one image,
/// refuses the bytes `bad` with a long message carrying control characters;
/// counts its calls.
#[derive(Default)]
struct TestHook(AtomicUsize);

impl inferground_backend::ImagePreprocessor for TestHook {
    fn expand(
        &self,
        input_ids: Vec<u32>,
        images: Vec<inferground_backend::ImageBytes>,
    ) -> Result<(Vec<u32>, Vec<inferground_backend::MmInput>), inferground_backend::MmReject> {
        use inferground_backend::{MmDtype, MmInput, MmReject};
        self.0.fetch_add(1, Ordering::Relaxed);
        if images.len() > 1 {
            return Err(MmReject::TooMany { modality: "image".into(), max: 1 });
        }
        let n = input_ids.iter().filter(|&&t| t == IMG).count();
        if n != images.len() {
            return Err(MmReject::Mismatch(format!("the prompt has {n} image placeholders for {} images", images.len())));
        }
        if images.first().is_some_and(|i| i.bytes == b"bad") {
            return Err(MmReject::BadImage { index: 0, message: format!("x\n\u{1b}{}", "y".repeat(2000)) });
        }
        let mut out = Vec::new();
        let mut mm = Vec::new();
        for t in input_ids {
            if t != IMG {
                out.push(t);
                continue;
            }
            let start = out.len() as u32;
            out.extend([IMG; 3]);
            let img = &images[0];
            assert_eq!(img.media_type.as_deref(), Some("image/png"));
            mm.push(MmInput {
                shape: vec![1, 1, 3],
                dtype: MmDtype::U8,
                data: Arc::new(img.bytes.clone()),
                token_range: start..start + 3,
                orig_size: [1, 1],
                hash: "0".repeat(64),
            });
        }
        Ok((out, mm))
    }
}

/// Renders a chat as `role:text`, image parts as the placeholder, and
/// collects their URLs (what the Jinja path does for an image model).
struct ImageCodec;

impl TextCodec for ImageCodec {
    fn encode(&self, text: &str, add_special_tokens: bool) -> anyhow::Result<Vec<u32>> {
        ByteCodec.encode(text, add_special_tokens)
    }
    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String> {
        ByteCodec.decode(ids, skip_special_tokens)
    }
    fn render_chat(&self, request: &serde_json::Value) -> anyhow::Result<super::codec::Rendered> {
        let mut s = String::new();
        let mut images = Vec::new();
        for m in request["messages"].as_array().into_iter().flatten() {
            s.push_str(m["role"].as_str().unwrap_or("user"));
            s.push(':');
            match &m["content"] {
                serde_json::Value::String(t) => s.push_str(t),
                serde_json::Value::Array(parts) => {
                    for p in parts {
                        if p["type"] == "image_url" {
                            images.push(p["image_url"]["url"].as_str().unwrap_or("").to_owned());
                            s.push('@');
                        } else {
                            s.push_str(p["text"].as_str().unwrap_or(""));
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(super::codec::Rendered { token_ids: self.encode(&s, false)?, force_reasoning: false, images })
    }
    fn decoder(&self, prompt_ids: &[u32], skip_special_tokens: bool) -> Box<dyn super::codec::TokenDecoder> {
        ByteCodec.decoder(prompt_ids, skip_special_tokens)
    }
    fn vocab_size(&self) -> u32 {
        ByteCodec.vocab_size()
    }
}

/// The mock backend serving images (`VISION`) with [`TestHook`], or with a
/// preprocessor that fails to build (`BROKEN`); counts submits.
struct HookMock<const VISION: bool, const BROKEN: bool>(MockBackend, inferground_backend::Capabilities, Arc<AtomicUsize>);

impl<const VISION: bool, const BROKEN: bool> ModelBackend for HookMock<VISION, BROKEN> {
    fn build_info() -> inferground_backend::BuildInfo {
        MockBackend::build_info()
    }
    fn profile(weights: &WeightsInfo) -> anyhow::Result<ModelProfile> {
        MockBackend::profile(weights)
    }
    fn image_preprocessor(
        _profile: &ModelProfile,
        _weights: &WeightsInfo,
    ) -> Option<anyhow::Result<Arc<dyn inferground_backend::ImagePreprocessor>>> {
        Some(if BROKEN { Err(anyhow::anyhow!("processor_config.json: missing patch_size")) } else { Ok(Arc::new(TestHook::default())) })
    }
    fn launch(spec: LaunchSpec) -> anyhow::Result<Self> {
        let b = MockBackend::launch(spec)?;
        let caps = inferground_backend::Capabilities { vision: VISION, ..b.capabilities().clone() };
        Ok(Self(b, caps, Arc::default()))
    }
    fn worker_main(args: inferground_backend::WorkerArgs) -> ! {
        MockBackend::worker_main(args)
    }
    fn capabilities(&self) -> &inferground_backend::Capabilities {
        &self.1
    }
    fn submit(
        &self,
        req: inferground_backend::GenRequest,
        sink: inferground_backend::EventSink,
    ) -> Result<inferground_backend::ReqHandle, inferground_backend::Reject> {
        self.2.fetch_add(1, Ordering::Relaxed);
        self.0.submit(req, sink)
    }
    fn cancel(&self, h: inferground_backend::ReqHandle) {
        self.0.cancel(h)
    }
    fn load(&self) -> inferground_backend::LoadSnapshot {
        self.0.load()
    }
    fn health(&self) -> inferground_backend::Health {
        self.0.health()
    }
    fn metrics(&self) -> inferground_backend::BackendMetrics {
        self.0.metrics()
    }
    fn shutdown(&self, drain: Duration) {
        self.0.shutdown(drain)
    }
}

fn vision_profile(p: &mut ModelProfile) {
    p.vision = Some(inferground_backend::VisionSpec {
        processor: "test".into(),
        image_token_id: IMG,
        params: json!({"hook-owned": true}),
    });
}

/// A mock app on [`ImageCodec`] with [`TestHook`] as the image preprocessor.
fn hook_app<const VISION: bool>() -> Arc<App<HookMock<VISION, false>>> {
    hook_app_counted::<VISION>().0
}

/// [`hook_app`] and its preprocessor (which counts its calls).
fn hook_app_counted<const VISION: bool>() -> (Arc<App<HookMock<VISION, false>>>, Arc<TestHook>) {
    let mut a = app_backend(0, 256, 8, &[], Arc::new(ImageCodec), |b| {
        let caps = inferground_backend::Capabilities { vision: VISION, ..b.capabilities().clone() };
        HookMock(b, caps, Arc::default())
    });
    let hook = Arc::new(TestHook::default());
    let app = Arc::get_mut(&mut a).expect("unique");
    vision_profile(&mut app.profile);
    app.format.image_hook = Some(hook.clone());
    (a, hook)
}

fn png_url(bytes: &[u8]) -> String {
    use base64::Engine as _;
    format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes))
}

fn chat_body(parts: serde_json::Value) -> Vec<u8> {
    serde_json::to_vec(&json!({"model": "mock", "max_tokens": 2, "temperature": 0, "messages": [{"role": "user", "content": parts}]}))
        .unwrap()
}

fn image_part(url: &str) -> serde_json::Value {
    json!({"type": "image_url", "image_url": {"url": url}})
}

/// With a preprocessor the frontend hands it the decoded data-URL bytes and
/// serves the expanded prompt: one image becomes three placeholder tokens.
#[tokio::test]
async fn image_hook_expands_the_prompt_before_the_length_check() {
    let a = hook_app::<true>();
    let (st, body) = post_raw(&a, "/v1/chat/completions", chat_body(json!([{"type": "text", "text": "hi"}, image_part(&png_url(b"img"))]))).await;
    assert_eq!(st, 200, "{body}");
    // "user:hi@" is 8 tokens; the hook makes the one placeholder three.
    assert_eq!(body["usage"]["prompt_tokens"], 10, "{body}");
}

/// Every refusal of the preprocessor is a 400 with its message, cut to the
/// limit and without control characters; a placeholder spelled out in the
/// text reaches the preprocessor even without an image.
#[tokio::test]
async fn image_hook_refusals_are_400_with_a_safe_message() {
    let a = hook_app::<true>();
    let msg = |b: &serde_json::Value| b["error"]["message"].as_str().unwrap_or_default().to_owned();
    let (st, b) = post_raw(&a, "/v1/chat/completions", chat_body(json!([{"type": "text", "text": "inject @"}]))).await;
    assert_eq!((st, msg(&b).as_str()), (400, "the prompt has 1 image placeholders for 0 images"), "{b}");
    let two = json!([image_part(&png_url(b"a")), image_part(&png_url(b"b"))]);
    let (st, b) = post_raw(&a, "/v1/chat/completions", chat_body(two)).await;
    assert_eq!((st, msg(&b).as_str()), (400, "At most 1 image(s) may be provided in one prompt."), "{b}");
    let (st, b) = post_raw(&a, "/v1/chat/completions", chat_body(json!([image_part(&png_url(b"bad"))]))).await;
    assert_eq!(st, 400, "{b}");
    let m = msg(&b);
    assert!(m.starts_with("image 1: xy"), "{m:.40}");
    assert_eq!(m.len(), inferground_backend::MM_REJECT_MESSAGE_MAX);
    assert!(!m.chars().any(char::is_control));
}

/// With a preprocessor only data URLs are accepted: a remote image is a 400
/// before anything else happens. The frontend has no HTTP client (the
/// image path is `vision::fetch`, base64 only), the request is neither
/// shortened to its text nor submitted, and the preprocessor never sees it.
#[tokio::test]
async fn image_hook_refuses_remote_images_without_fetching_or_submitting() {
    let (a, hook) = hook_app_counted::<true>();
    for url in ["https://example.com/a.png", "http://127.0.0.1:9/a.png", "file:///etc/passwd"] {
        let parts = json!([{"type": "text", "text": "hi"}, image_part(url)]);
        let (st, b) = post_raw(&a, "/v1/chat/completions", chat_body(parts)).await;
        assert_eq!(st, 400, "{url}: {b}");
        assert_eq!(b["error"]["message"], "only data URLs (data:image/...;base64,...) are accepted for images", "{url}: {b}");
    }
    assert_eq!(hook.0.load(Ordering::Relaxed), 0, "the preprocessor saw a remote image");
    assert_eq!(a.backend.2.load(Ordering::Relaxed), 0, "a request with a remote image was submitted");
    // The same app serves a data URL: the counters do count.
    let (st, b) = post_raw(&a, "/v1/chat/completions", chat_body(json!([image_part(&png_url(b"img"))]))).await;
    assert_eq!(st, 200, "{b}");
    assert_eq!((hook.0.load(Ordering::Relaxed), a.backend.2.load(Ordering::Relaxed)), (1, 1));
}

/// Images on a launch without vision are refused before the preprocessor.
#[tokio::test]
async fn image_hook_is_not_called_when_the_launch_has_no_vision() {
    let a = hook_app::<false>();
    let (st, b) = post_raw(&a, "/v1/chat/completions", chat_body(json!([image_part(&png_url(b"img"))]))).await;
    assert_eq!(st, 400, "{b}");
    assert!(b["error"]["message"].as_str().unwrap().contains("does not accept image"), "{b}");
}

/// Without a preprocessor nothing changes: a text-only model passes a
/// placeholder-looking byte through as text.
#[tokio::test]
async fn without_an_image_hook_prompts_are_unchanged() {
    let a = app_codec(0, 256, 8, &[], Arc::new(ImageCodec));
    let ids_in = ids("user:inject @");
    let (out, mm) = super::openai::expand_images(&a, ids_in.clone(), Vec::new()).await.unwrap();
    assert_eq!((out, mm.len()), (ids_in, 0));
    let (st, b) = post_raw(&a, "/v1/chat/completions", chat_body(json!([{"type": "text", "text": "inject @"}]))).await;
    assert_eq!((st, b["usage"]["prompt_tokens"].clone()), (200, json!(13)), "{b}");
}

/// A preprocessor that fails to build fails startup; it never falls back to
/// the built-in pipeline. A preprocessor needs the profile's image token.
#[test]
fn image_hook_construction_failures_fail_load() {
    let w = WeightsInfo {
        path: PathBuf::from("/nonexistent"),
        config: json!({}),
        generation_config: None,
        manifest_sha256: "0".repeat(64),
        files: 0,
    };
    let mut p = profile(64);
    vision_profile(&mut p);
    let e = super::load_format_for::<HookMock<true, true>>(&p, &w).err().expect("must fail");
    assert!(format!("{e:#}").contains("missing patch_size"), "{e:#}");
    let e = super::load_format_for::<HookMock<true, false>>(&profile(64), &w).err().expect("must fail");
    assert!(format!("{e:#}").contains("declares no vision"), "{e:#}");
}

/// `MmReject` as the client reads it.
#[test]
fn mm_reject_messages() {
    use inferground_backend::MmReject;
    let m = |r: MmReject| super::vision::client_message(&r);
    assert_eq!(m(MmReject::BadImage { index: 2, message: "corrupt".into() }), "image 3: corrupt");
    assert_eq!(m(MmReject::TooMany { modality: "image".into(), max: 1 }), "At most 1 image(s) may be provided in one prompt.");
    assert_eq!(m(MmReject::Mismatch("é".repeat(400))).len(), 512);
}

/// The Anthropic endpoint reaches the same preprocessor.
#[tokio::test]
async fn image_hook_serves_anthropic_image_blocks() {
    use base64::Engine as _;
    let a = hook_app::<true>();
    let data = base64::engine::general_purpose::STANDARD.encode(b"img");
    let body = json!({"model": "mock", "max_tokens": 2, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
    ]}]});
    let (st, b) = post_raw(&a, "/v1/messages", serde_json::to_vec(&body).unwrap()).await;
    assert_eq!(st, 200, "{b}");
    assert_eq!(b["usage"]["input_tokens"], 10, "{b}");
}

/// A backend that runs every request on its routed rank never moves the
/// router's count: the lease stays where the router put it.
#[tokio::test]
async fn a_request_on_its_routed_rank_is_not_reassigned() {
    let a = app_cfg_queue(20, 1024, 1024, &[("dp_ranks", json!(8)), ("max_running", json!(256))]);
    let long = Knobs { max_tokens: Some(50), ignore_eos: true, ..knobs() };
    let mut g = Generation::start(&a, "s0".into(), build_params(&a, cold_prompt(3), long).unwrap()).unwrap();
    let routed = g.routed_rank.expect("a routed rank") as usize;
    assert!(matches!(g.next().await, Some(Step::Text { .. })));
    assert_eq!(g.counted_rank, g.routed_rank);
    let mut want = vec![0; 8];
    want[routed] = 1;
    assert_eq!(in_flight(&a), want);
    collect(&mut g).await;
    assert_eq!(in_flight(&a), vec![0; 8]);
}

/// A backend that moved a request (late binding, `EventSink::set_rank`) has the
/// router re-key it once, at the first tokens: the count follows the request to
/// the rank that runs it, the end releases it there, and a repeat of the prompt
/// is routed to that rank.
#[tokio::test]
async fn a_moved_request_is_reassigned_once_at_its_first_tokens() {
    let a = app_cfg_queue(
        20,
        1024,
        1024,
        &[("dp_ranks", json!(8)), ("max_running", json!(256)), ("late_bind_shift", json!(3))],
    );
    let p = ids(&"shared context ".repeat(40));
    let long = || Knobs { max_tokens: Some(50), ignore_eos: true, ..knobs() };
    let mut g = Generation::start(&a, "m0".into(), build_params(&a, p.clone(), long()).unwrap()).unwrap();
    let routed = g.routed_rank.expect("a routed rank");
    let moved = (routed + 3) % 8;
    let mut want = vec![0; 8];
    want[routed as usize] = 1;
    assert_eq!(in_flight(&a), want, "counted on the routed rank until the first tokens");
    assert!(matches!(g.next().await, Some(Step::Text { .. })));
    assert_eq!(g.counted_rank, Some(moved));
    assert_eq!(g.routed_rank, Some(routed), "the router's pick is still reported");
    want = vec![0; 8];
    want[moved as usize] = 1;
    assert_eq!(in_flight(&a), want, "the count followed the request");
    // Later tokens do not move it again.
    assert!(matches!(g.next().await, Some(Step::Text { .. })));
    assert_eq!(in_flight(&a), want);
    collect(&mut g).await;
    assert_eq!(in_flight(&a), vec![0; 8], "released on the rank it moved to");
    let g = Generation::start(&a, "m1".into(), build_params(&a, p, long()).unwrap()).unwrap();
    assert_eq!(g.routed_rank, Some(moved), "the prefix is recorded on the rank that ran it");
}

/// `routed_dp_rank` (SGLang): a request that names a rank in range runs there,
/// counted on that rank, even when the router's prefix affinity would pick
/// another; a request without it is routed as before.
#[tokio::test]
async fn a_request_naming_its_dp_rank_runs_there_and_one_without_is_routed() {
    let a = app_cfg_queue(20, 1024, 1024, &[("dp_ranks", json!(8)), ("max_running", json!(256))]);
    let p = ids(&"shared context ".repeat(40));
    let long = |rank: Option<i64>| Knobs { max_tokens: Some(50), ignore_eos: true, routed_dp_rank: rank, ..knobs() };
    let g0 = Generation::start(&a, "r0".into(), build_params(&a, p.clone(), long(None)).unwrap()).unwrap();
    let routed = g0.routed_rank.expect("a routed rank");
    let pinned = (routed + 5) % 8;
    let g1 = Generation::start(&a, "r1".into(), build_params(&a, p.clone(), long(Some(pinned.into()))).unwrap()).unwrap();
    assert_eq!(g1.routed_rank, Some(pinned), "the named rank wins over the prefix affinity");
    let mut want = vec![0; 8];
    want[routed as usize] += 1;
    want[pinned as usize] += 1;
    assert_eq!(in_flight(&a), want, "each request counted on its own rank");
    let g2 = Generation::start(&a, "r2".into(), build_params(&a, p, long(None)).unwrap()).unwrap();
    assert!(g2.routed_rank.is_some(), "without the field the router picks");
    drop((g0, g1, g2));
    assert_eq!(in_flight(&a), vec![0; 8]);
}

/// A `routed_dp_rank` outside the rank range, or not an integer, is a 400;
/// one in range is served.
#[tokio::test]
async fn routed_dp_rank_out_of_range_is_a_400() {
    let a = app_cfg_queue(0, 1024, 1024, &[("dp_ranks", json!(8)), ("max_running", json!(256))]);
    for bad_rank in [8, -1, 70000] {
        let err = build_params(&a, ids("hello"), Knobs { routed_dp_rank: Some(bad_rank), ..knobs() }).err().expect("refused");
        assert_eq!(err.0, 400, "rank {bad_rank}");
    }
    let body = |rank: serde_json::Value| json!({"model": "mock", "max_tokens": 1, "prompt": "hello", "routed_dp_rank": rank});
    assert_eq!(post_full(&a, "/v1/completions", &body(json!(8))).await.0, 400);
    assert_eq!(post_full(&a, "/v1/completions", &body(json!("2"))).await.0, 400);
    assert_eq!(post_full(&a, "/v1/completions", &body(json!(2))).await.0, 200);
    assert_eq!(post_full(&a, "/v1/completions", &body(json!(null))).await.0, 200);
    let chat = json!({"model": "mock", "max_tokens": 1, "messages": [{"role": "user", "content": "hi"}], "routed_dp_rank": 9});
    assert_eq!(post_full(&a, "/v1/chat/completions", &chat).await.0, 400);
}

/// Status and body text of a POST.
async fn post_text<B: ModelBackend>(a: &Arc<App<B>>, path: &str, body: serde_json::Value) -> (u16, String) {
    use tower::ServiceExt as _;
    let req = axum::http::Request::post(path)
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap();
    let res = super::router(a.clone()).oneshot(req).await.unwrap();
    let status = res.status().as_u16();
    let bytes = axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

/// The JSON events of an SSE body (`[DONE]` left out).
fn sse_events(body: &str) -> Vec<serde_json::Value> {
    body.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect()
}

/// What a client sees of one completion: text, the tokens of its logprobs, `completion_tokens`,
/// finish reason and matched stop.
type Seen = (String, Vec<String>, u64, String, serde_json::Value);

/// `body` through a route, streamed or not, reduced to what the client sees.
async fn seen<B: ModelBackend>(a: &Arc<App<B>>, chat: bool, stream: bool, mut body: serde_json::Value) -> Seen {
    let path = if chat { "/v1/chat/completions" } else { "/v1/completions" };
    let prompt = body.as_object_mut().unwrap().remove("text").unwrap();
    if chat {
        body["messages"] = json!([{"role": "user", "content": prompt}]);
    } else {
        body["prompt"] = prompt;
    }
    body["model"] = json!("mock");
    body["temperature"] = json!(0);
    if stream {
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
    }
    let (status, text) = post_text(a, path, body).await;
    assert_eq!(status, 200, "{text}");
    let events = if stream { sse_events(&text) } else { vec![serde_json::from_str(&text).unwrap()] };
    let mut out: Seen = Default::default();
    for e in &events {
        if let Some(u) = e.get("usage") {
            out.2 = u["completion_tokens"].as_u64().unwrap();
            assert_eq!(u["total_tokens"].as_u64().unwrap(), u["prompt_tokens"].as_u64().unwrap() + out.2);
        }
        let Some(c) = e["choices"].get(0) else { continue };
        let piece = match (chat, stream) {
            (true, true) => &c["delta"]["content"],
            (true, false) => &c["message"]["content"],
            _ => &c["text"],
        };
        out.0.push_str(piece.as_str().unwrap_or_default());
        let list = |v: &serde_json::Value| v.as_array().cloned().unwrap_or_default();
        if chat {
            for l in list(&c["logprobs"]["content"]) {
                assert_eq!(l["top_logprobs"].as_array().unwrap().len(), 2, "{l}");
                out.1.push(l["token"].as_str().unwrap().to_string());
            }
        } else {
            let lp = &c["logprobs"];
            assert_eq!(list(&lp["tokens"]).len(), list(&lp["top_logprobs"]).len());
            assert_eq!(list(&lp["tokens"]).len(), list(&lp["token_logprobs"]).len());
            assert_eq!(list(&lp["tokens"]).len(), list(&lp["text_offset"]).len());
            out.1.extend(list(&lp["tokens"]).iter().map(|t| t.as_str().unwrap().to_string()));
        }
        if let Some(f) = c["finish_reason"].as_str() {
            out.3 = f.to_string();
        }
        if let Some(m) = c.get("matched_stop") {
            out.4 = m.clone();
        }
    }
    out
}

fn counting(extra: &[(&str, serde_json::Value)]) -> Arc<App<MockBackend>> {
    let mut extra = extra.to_vec();
    extra.push(("counts_stop_token", json!(true)));
    app_cfg(1, 256, &extra)
}

/// A backend that counts the stop token: `completion_tokens` and the logprobs have one more
/// entry for an end on EOS or a stop id, on both routes, streamed or not; the text is the same.
/// Length and stop-string ends, and `ignore_eos`, change nothing. Without it, nothing changes.
#[tokio::test]
async fn counted_stop_token_is_in_usage_and_logprobs() {
    for per_step in [1, 4] {
        let step = [("tokens_per_step", json!(per_step))];
        let off = app_cfg(1, 256, &step);
        let on = counting(&step);
        for chat in [true, false] {
            let lp = if chat { json!({"logprobs": true, "top_logprobs": 2}) } else { json!({"logprobs": 2}) };
            let with_lp = |v: serde_json::Value| {
                let mut v = v;
                v.as_object_mut().unwrap().extend(lp.as_object().unwrap().clone());
                v
            };
            // (request, counted): the mock echoes the prompt, then samples the first stop id.
            let cases = [
                (json!({"text": "hello", "max_tokens": 50}), true),
                (json!({"text": "hello", "max_tokens": 50, "stop_token_ids": [2], "ignore_eos": true}), true),
                // The stop token is the last one the length allows.
                (json!({"text": "hello", "max_tokens": if chat { 6 } else { 7 }}), true),
                (json!({"text": "hello", "max_tokens": 3}), false),
                (json!({"text": "hello", "max_tokens": 9, "ignore_eos": true}), false),
                (json!({"text": "hello", "max_tokens": 50, "stop": ["ll"]}), false),
                // A prefix of the stop string is still held back when the stop token ends it.
                (json!({"text": "hello", "max_tokens": 50, "stop": ["lox"]}), true),
                (json!({"text": "hello", "max_tokens": 50, "min_tokens": 9}), true),
            ];
            for (req, counted) in cases {
                let mut modes = Vec::new();
                for stream in [false, true] {
                    let what = format!("chat={chat} stream={stream} per_step={per_step} {req}");
                    let a = seen(&off, chat, stream, with_lp(req.clone())).await;
                    let b = seen(&on, chat, stream, with_lp(req.clone())).await;
                    assert_eq!((&a.0, &a.3, &a.4), (&b.0, &b.3, &b.4), "{what}");
                    assert_eq!(b.2, a.2 + u64::from(counted), "{what}");
                    assert!(!b.0.contains("<|"), "the stop token is not shown: {what} {b:?}");
                    assert_eq!(a.1.len() as u64, a.2, "{what}");
                    assert_eq!(b.1.len() as u64, b.2, "one logprob entry per counted token: {what}");
                    if counted {
                        assert_eq!(b.1[..b.1.len() - 1], a.1[..], "{what}");
                        assert!(b.1.last().unwrap().starts_with("<|"), "{what} {b:?}");
                        assert_eq!(b.3, "stop", "{what}");
                    } else {
                        assert_eq!(b.1, a.1, "{what}");
                    }
                    // Without logprobs the count is the same and no entry appears.
                    let c = seen(&on, chat, stream, req.clone()).await;
                    assert_eq!((c.2, c.1.len()), (b.2, 0), "{what}");
                    modes.push((b.0, b.1, b.2));
                }
                assert_eq!(modes[0], modes[1], "streamed and not: chat={chat} {req}");
                // Up to the second "l", however many tokens a step yields (a completion's echo
                // starts with the prompt's `<|bos|>`).
                if req.get("stop") == Some(&json!(["ll"])) {
                    let want = if chat { &["h", "e", "l", "l"][..] } else { &["<|bos|>", "h", "e", "l", "l"] };
                    assert_eq!(modes[0], (String::from("he"), want.iter().map(|t| t.to_string()).collect(), want.len() as u64));
                }
            }
        }
    }
}

/// A backend that does not count the stop token (the default) answers exactly as before: every
/// field of the four OpenAI answer shapes for a request that ends on EOS.
#[tokio::test]
async fn uncounted_stop_token_answers_are_unchanged() {
    let a = app(1);
    assert!(!a.backend.counts_stop_token());
    let norm = |mut v: serde_json::Value| {
        v["id"] = json!("id");
        v["created"] = json!(0);
        v.to_string()
    };
    let ask = |chat: bool, stream: bool| {
        let mut b = json!({"model": "mock", "temperature": 0, "max_tokens": 9});
        if chat {
            b["messages"] = json!([{"role": "user", "content": "h"}]);
            b["logprobs"] = json!(true);
        } else {
            b["prompt"] = json!([108]);
            b["logprobs"] = json!(0);
        }
        if stream {
            b["stream"] = json!(true);
            b["stream_options"] = json!({"include_usage": true});
        }
        post_text(&a, if chat { "/v1/chat/completions" } else { "/v1/completions" }, b)
    };
    let mut got = String::new();
    for (chat, stream) in [(true, false), (true, true), (false, false), (false, true)] {
        let (st, body) = ask(chat, stream).await;
        assert_eq!(st, 200, "{body}");
        if stream {
            for d in body.lines().filter_map(|l| l.strip_prefix("data: ")) {
                got += &serde_json::from_str(d).map(norm).unwrap_or_else(|_| d.to_string());
                got += "\n";
            }
        } else {
            got += &norm(serde_json::from_str(&body).unwrap());
            got += "\n";
        }
    }
    assert_eq!(got, UNCOUNTED_STOP_ANSWERS);
}

const UNCOUNTED_STOP_ANSWERS: &str = r#"{"id":"id","object":"chat.completion","created":0,"model":"mock","choices":[{"index":0,"message":{"role":"assistant","content":"h","reasoning_content":null},"finish_reason":"stop","logprobs":{"content":[{"token":"h","logprob":-0.009999999776482582,"bytes":[104],"top_logprobs":[]}]},"matched_stop":1}],"usage":{"prompt_tokens":20,"completion_tokens":1,"total_tokens":21,"prompt_tokens_details":{"cached_tokens":0}}}
{"id":"id","object":"chat.completion.chunk","created":0,"model":"mock","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}]}
{"id":"id","object":"chat.completion.chunk","created":0,"model":"mock","choices":[{"index":0,"delta":{"content":"h"},"logprobs":{"content":[{"token":"h","logprob":-0.009999999776482582,"bytes":[104],"top_logprobs":[]}]},"finish_reason":null}]}
{"id":"id","object":"chat.completion.chunk","created":0,"model":"mock","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop","matched_stop":1}]}
{"id":"id","object":"chat.completion.chunk","created":0,"model":"mock","choices":[],"usage":{"prompt_tokens":20,"completion_tokens":1,"total_tokens":21,"prompt_tokens_details":{"cached_tokens":0}}}
[DONE]
{"id":"id","object":"text_completion","created":0,"model":"mock","choices":[{"index":0,"text":"h","finish_reason":"stop","logprobs":{"tokens":["h"],"token_logprobs":[-0.009999999776482582],"top_logprobs":[{}],"text_offset":[0]},"matched_stop":1}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}}
{"id":"id","object":"text_completion","created":0,"model":"mock","choices":[{"index":0,"text":"h","logprobs":{"tokens":["h"],"token_logprobs":[-0.009999999776482582],"top_logprobs":[{}],"text_offset":[0]},"finish_reason":null}]}
{"id":"id","object":"text_completion","created":0,"model":"mock","choices":[{"index":0,"text":"","logprobs":null,"finish_reason":"stop"}]}
{"id":"id","object":"text_completion","created":0,"model":"mock","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}}
[DONE]
"#;

/// A request whose first token is the stop token: one counted token, its TTFT and the
/// generation counter included.
#[tokio::test]
async fn counted_stop_token_as_the_first_token() {
    for (count, want) in [(false, 0), (true, 1)] {
        let a = app_cfg(1, 64, &[("counts_stop_token", json!(count)), ("dp_ranks", json!(4)), ("late_bind_shift", json!(1))]);
        // Only stop ids in the prompt: the mock's echo is the prompt, its first token a stop id.
        let p = build_params(&a, vec![3], Knobs { top_logprobs: Some(1), ..knobs() }).unwrap();
        let mut g = Generation::start(&a, "s".into(), p).unwrap();
        let routed = g.routed_rank.unwrap();
        let Some(Step::Done { tail, logprobs, finish, usage }) = g.next().await else { panic!("no end") };
        assert_eq!((tail.as_str(), finish), ("", FinishOut::Stop(Some(json!(3)))));
        assert_eq!((usage.completion_tokens, logprobs.len()), (want, want as usize));
        assert_eq!(g.first_token.is_some(), count);
        assert_eq!(g.counted_rank, Some(if count { (routed + 1) % 4 } else { routed }));
        if count {
            assert_eq!((logprobs[0].token.as_str(), logprobs[0].top.len()), ("<|im_end|>", 1));
        }
    }
}

/// `/v1/messages` reports the counted stop token in `output_tokens`, streamed or not.
#[tokio::test]
async fn counted_stop_token_in_anthropic_usage() {
    for (a, want) in [(app_cfg(1, 256, &[]), 5), (counting(&[]), 6)] {
        let mut body = json!({"model": "mock", "max_tokens": 50, "temperature": 0.0,
            "messages": [{"role": "user", "content": "hello"}]});
        let (st, text) = post_text(&a, "/v1/messages", body.clone()).await;
        assert_eq!(st, 200, "{text}");
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!((v["usage"]["output_tokens"].as_u64(), v["content"][0]["text"].as_str()), (Some(want), Some("hello")));
        assert_eq!(v["stop_reason"], "end_turn");
        body["stream"] = json!(true);
        let (_, text) = post_text(&a, "/v1/messages", body).await;
        let d = sse_events(&text).into_iter().find(|e| e["type"] == "message_delta").unwrap();
        assert_eq!(d["usage"]["output_tokens"], want);
    }
}

/// A matcher for the bytes of `text`, then EOS (id 1), then EOS for ever, as a finished grammar
/// whose request went on. It never says it ended: the model backends go by the stop ids alone.
struct TextThenEos {
    text: Vec<u32>,
    pos: usize,
}

impl inferground_backend::GrammarMatcher for TextThenEos {
    fn fill_mask(&mut self, bitmap: &mut [u32]) {
        bitmap.fill(0);
        let t = self.text.get(self.pos).copied().unwrap_or(1);
        bitmap[t as usize / 32] |= 1 << (t % 32);
    }
    fn accept(&mut self, tokens: &[u32]) -> bool {
        self.pos += tokens.len();
        true
    }
    fn valid_prefix(&mut self, _draft: &[u32]) -> usize {
        0
    }
    fn rollback(&mut self, n: usize) {
        self.pos -= n;
    }
    fn is_terminated(&self) -> bool {
        false
    }
    fn vocab_words(&self) -> usize {
        9
    }
}

struct TextThenEosCompiler;

impl super::GrammarCompiler for TextThenEosCompiler {
    fn compile(&self, _: &super::Constraint, _: bool, _: bool) -> anyhow::Result<Option<inferground_backend::GrammarHandle>> {
        Ok(Some(inferground_backend::GrammarHandle::new(TextThenEos { text: ids("ok"), pos: 0 })))
    }
}

/// `ignore_eos` does not outlive a grammar: the EOS that ends the constrained text ends the
/// request with `stop`, as SGLang ends a request whose grammar terminated. Without a constraint
/// `ignore_eos` still runs to the length.
#[tokio::test]
async fn the_grammar_end_stops_a_request_with_ignore_eos() {
    let mut a = counting(&[]);
    Arc::get_mut(&mut a).unwrap().format.grammar = Some(Arc::new(TextThenEosCompiler));
    for ignore_eos in [false, true] {
        for stream in [false, true] {
            let body = json!({"text": "hello", "max_tokens": 20, "regex": "ok", "ignore_eos": ignore_eos,
                "stop_token_ids": [2]});
            let got = seen(&a, true, stream, body).await;
            assert_eq!((got.0.as_str(), got.2, got.3.as_str(), got.4), ("ok", 3, "stop", json!(1)), "{ignore_eos} {stream}");
        }
    }
    let got = seen(&a, true, false, json!({"text": "hello", "max_tokens": 20, "ignore_eos": true})).await;
    assert_eq!((got.2, got.3.as_str()), (20, "length"));
}

/// A mock that reports a fixed prefill backlog and counts how often it is read.
struct Backlogged(MockBackend, Vec<inferground_backend::PrefillBacklog>, AtomicUsize);

impl ModelBackend for Backlogged {
    fn build_info() -> inferground_backend::BuildInfo {
        MockBackend::build_info()
    }
    fn profile(weights: &WeightsInfo) -> anyhow::Result<ModelProfile> {
        MockBackend::profile(weights)
    }
    fn launch(spec: LaunchSpec) -> anyhow::Result<Self> {
        MockBackend::launch(spec).map(|b| Backlogged(b, Vec::new(), AtomicUsize::new(0)))
    }
    fn worker_main(args: inferground_backend::WorkerArgs) -> ! {
        MockBackend::worker_main(args)
    }
    fn capabilities(&self) -> &inferground_backend::Capabilities {
        self.0.capabilities()
    }
    fn submit(
        &self,
        req: inferground_backend::GenRequest,
        sink: inferground_backend::EventSink,
    ) -> Result<inferground_backend::ReqHandle, inferground_backend::Reject> {
        self.0.submit(req, sink)
    }
    fn cancel(&self, h: inferground_backend::ReqHandle) {
        self.0.cancel(h)
    }
    fn load(&self) -> inferground_backend::LoadSnapshot {
        self.0.load()
    }
    fn prefill_backlog(&self) -> Option<Vec<inferground_backend::PrefillBacklog>> {
        self.2.fetch_add(1, Ordering::Relaxed);
        Some(self.1.clone())
    }
    fn health(&self) -> inferground_backend::Health {
        self.0.health()
    }
    fn metrics(&self) -> inferground_backend::BackendMetrics {
        self.0.metrics()
    }
    fn shutdown(&self, drain: Duration) {
        self.0.shutdown(drain)
    }
}

/// Two ranks, rank 0 owing 40k tokens of prefill and rank 1 none, rank 1
/// holding three requests; the router built with `router_prefill_backlog`.
fn backlogged_app(prefill_backlog: bool) -> (Arc<App<Backlogged>>, Vec<inferground_cache::router::RankLease>) {
    let backlog = vec![
        inferground_backend::PrefillBacklog { tokens: 40_000, epoch: 1 },
        inferground_backend::PrefillBacklog { tokens: 0, epoch: 1 },
    ];
    let mut a = app_backend(0, 64, 8, &[("dp_ranks", json!(2))], Arc::new(ByteCodec), |b| {
        Backlogged(b, backlog, AtomicUsize::new(0))
    });
    let cfg = inferground_cache::router::CacheAwareConfig { backlog_balance: prefill_backlog, ..Default::default() };
    let app = Arc::get_mut(&mut a).expect("sole owner");
    app.router = super::dp_router(app.backend.capabilities(), cfg);
    let held = (0..3).map(|_| a.route(&ids("held"), None, Some(1)).unwrap()).collect();
    (a, held)
}

#[test]
fn routing_reads_no_backlog_with_the_switch_off() {
    let (a, _held) = backlogged_app(false);
    let lease = a.route(&ids("a new prompt"), None, None).unwrap();
    assert_eq!(lease.rank(), 0, "fewest in flight, as without a backlog");
    assert_eq!(a.backend.2.load(Ordering::Relaxed), 0, "not read when off");
}

#[test]
fn routing_goes_by_the_backend_backlog_with_the_switch_on() {
    let (a, _held) = backlogged_app(true);
    let lease = a.route(&ids("a new prompt"), None, None).unwrap();
    assert_eq!(lease.rank(), 1, "least prefill owed, despite more in flight");
    assert_eq!(a.backend.2.load(Ordering::Relaxed), 1);
}

/// A constraint that allows everything and reports whether it started.
struct Waiting(Option<Arc<AtomicBool>>);

impl inferground_backend::GrammarMatcher for Waiting {
    fn fill_mask(&mut self, bitmap: &mut [u32]) {
        bitmap.fill(u32::MAX);
    }
    fn accept(&mut self, _: &[u32]) -> bool {
        true
    }
    fn valid_prefix(&mut self, draft: &[u32]) -> usize {
        draft.len()
    }
    fn rollback(&mut self, _: usize) {}
    fn is_terminated(&self) -> bool {
        false
    }
    fn vocab_words(&self) -> usize {
        9
    }
    fn started(&self) -> Option<Arc<AtomicBool>> {
        self.0.clone()
    }
}

struct WaitingCompiler(Option<bool>);

impl super::GrammarCompiler for WaitingCompiler {
    fn compile(&self, _: &super::Constraint, _: bool, _: bool) -> anyhow::Result<Option<inferground_backend::GrammarHandle>> {
        let started = self.0.map(|on| Arc::new(AtomicBool::new(on)));
        Ok(Some(inferground_backend::GrammarHandle::new(Waiting(started))))
    }
}

/// An answer that goes on after the reasoning while its constraint has not
/// started is counted, on every route and streamed or not; one whose
/// constraint started or has nothing to wait for, a short one and one still
/// in the reasoning are not.
#[tokio::test]
async fn a_constraint_that_never_starts_is_counted() {
    let long = "x".repeat(60);
    let cases = [
        (Some(false), format!("<think>plan</think>{long}"), 1),
        (Some(true), format!("<think>plan</think>{long}"), 0),
        (None, format!("<think>plan</think>{long}"), 0),
        (Some(false), "<think>plan</think>short".to_owned(), 0),
        (Some(false), format!("<think>{long}"), 0),
    ];
    for (started, text, want) in cases {
        for stream in [false, true] {
            let mut a = app_cfg(1, 512, &[]);
            let format = &mut Arc::get_mut(&mut a).unwrap().format;
            format.grammar = Some(Arc::new(WaitingCompiler(started)));
            format.parsers = super::parse::Parsers::builtin(Some("think-tags"), None);
            let body = json!({"model": "mock", "max_tokens": 200, "temperature": 0.0, "regex": "x", "stream": stream,
                "messages": [{"role": "user", "content": text}]});
            let (st, out) = post_text(&a, "/v1/chat/completions", body).await;
            assert_eq!(st, 200, "{out}");
            assert_eq!(a.metrics.constraint_not_started.get(), want, "{started:?} {text} stream {stream}: {out}");
        }
    }
}
