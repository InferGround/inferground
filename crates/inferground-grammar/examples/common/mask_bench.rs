//! Shared body of the `mask_bench` examples: the CPU cost of one decode step's
//! grammar work at full batch, on real vocabularies.
//!
//! Per step and per constrained row: the draft-chain masks (`K + 1` rows,
//! the verify step's work) and then accepting the step's tokens. Two thread
//! models:
//!
//! - `scope`: the handles live on the calling (scheduler) thread;
//!   `fill_draft_rows_par` lends them to scoped threads for the masks, and the
//!   scheduler thread accepts the tokens itself. This is the current code path.
//! - `pinned`: each handle is created, advanced and filled on one resident
//!   worker for its whole life, so its memory stays in that worker's
//!   allocator arena and no thread is started per step.
//!
//! Variants of `pinned` (opt-in with `--arms`):
//!
//! - `pinned-shuffled`: rows are dealt to workers after a fixed shuffle, so the
//!   copies of one start position do not all land on the same worker;
//! - `pinned-moved`: handles are compiled and advanced on the calling thread,
//!   as the front end does, and moved to their workers unchanged (shuffled);
//! - `pinned-cloned`: as `pinned-moved`, but each worker replaces the handle
//!   with a `deep_clone` on receipt (shuffled).
//!
//! The allocator is the third axis: the `mask_bench` binary uses the system
//! allocator, `mask_bench_mimalloc` installs mimalloc as the global allocator.
//!
//! Rows start at 64 positions spread over a realistic output and advance every
//! step, so no mask comes from a cached state. Checkpoint directories come
//! from `IG_PARITY_GLM_DIR`, `IG_PARITY_DEEPSEEK_V4_DIR` and
//! `IG_PARITY_DEEPSEEK_V41_DIR`; a family whose variable is unset is skipped.
//!
//! Options (all optional):
//!   --families glm,deepseek_v4,deepseek_v41
//!   --constraints json_schema,json_object,regex,tool
//!   --threads 1,2,4,8,16    --drafts 3,5    --rows 256
//!   --steps 8               --accept 1      --arms scope,pinned (see above for more)
//!   --out FILE              (JSON lines, one per measurement)

use std::io::Write;
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Instant;

use inferground_grammar::dsml_tool_grammar::{dsml_tool_lark, DsmlDialect};
use inferground_grammar::glm_tool_grammar::glm47_assistant_lark;
use inferground_grammar::{fill_draft_rows_par, DraftRows, GrammarCompiler, GrammarHandle, GrammarSpec, MaskSource};
use serde_json::{json, Value};

const DSML: &str = "\u{ff5c}DSML\u{ff5c}";

struct Options {
    families: Vec<String>,
    constraints: Vec<String>,
    threads: Vec<usize>,
    drafts: Vec<usize>,
    rows: usize,
    steps: usize,
    accept: usize,
    arms: Vec<String>,
    out: Option<String>,
}

fn list(v: &str) -> Vec<String> {
    v.split(',').filter(|s| !s.is_empty()).map(str::to_owned).collect()
}

fn numbers(v: &str) -> Vec<usize> {
    list(v).iter().map(|s| s.parse().unwrap_or_else(|_| panic!("not a number: {s}"))).collect()
}

fn options() -> Options {
    let mut o = Options {
        families: list("glm,deepseek_v4,deepseek_v41"),
        constraints: list("json_schema,json_object,regex,tool"),
        threads: vec![1, 2, 4, 8, 16],
        drafts: vec![3, 5],
        rows: 256,
        steps: 8,
        accept: 1,
        arms: list("scope,pinned"),
        out: None,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1).cloned().unwrap_or_else(|| panic!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--families" => o.families = list(&value),
            "--constraints" => o.constraints = list(&value),
            "--threads" => o.threads = numbers(&value),
            "--drafts" => o.drafts = numbers(&value),
            "--rows" => o.rows = value.parse().expect("--rows"),
            "--steps" => o.steps = value.parse().expect("--steps"),
            "--accept" => o.accept = value.parse().expect("--accept"),
            "--arms" => o.arms = list(&value),
            "--out" => o.out = Some(value),
            other => panic!("unknown option {other}"),
        }
        i += 2;
    }
    o
}

fn family_var(family: &str) -> &'static str {
    match family {
        "glm" => "IG_PARITY_GLM_DIR",
        "deepseek_v4" => "IG_PARITY_DEEPSEEK_V4_DIR",
        "deepseek_v41" => "IG_PARITY_DEEPSEEK_V41_DIR",
        other => panic!("unknown family {other}"),
    }
}

/// `vocab_size` and the EOS ids from `config.json` (top level or `text_config`).
fn vocab_and_eos(config: &Value) -> (usize, Vec<u32>) {
    let pick = |key: &str| config.get(key).or_else(|| config.get("text_config").and_then(|t| t.get(key))).cloned();
    let n_vocab = pick("vocab_size").and_then(|v| v.as_u64()).expect("config.json has no vocab_size") as usize;
    let eos = match pick("eos_token_id").expect("config.json has no eos_token_id") {
        Value::Array(ids) => ids.iter().map(|v| v.as_u64().expect("eos id") as u32).collect(),
        v => vec![v.as_u64().expect("eos id") as u32],
    };
    (n_vocab, eos)
}

fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "items": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "integer"}, "note": {"type": "string"}}, "required": ["id"]}},
        },
        "required": ["name", "age"],
    })
}

fn json_output() -> String {
    let items: Vec<Value> = (0..8).map(|i| json!({"id": i, "note": format!("note number {i} with some words")})).collect();
    let v = json!({
        "name": "Zhang San \u{5f20}\u{4e09}",
        "age": 30,
        "tags": ["alpha", "beta", "\u{6d4b}\u{8bd5}", "gamma"],
        "items": items,
    });
    serde_json::to_string_pretty(&v).unwrap()
}

/// The request tools of the GLM whole-turn constraint, as `(name, parameters)`.
fn glm_functions() -> Vec<(String, Value)> {
    vec![
        ("get_weather".into(), json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"type": "string", "enum": ["c", "f"]}, "detail": {"type": "boolean"}}, "required": ["city"]})),
        ("search".into(), json!({"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "number"}, "filters": {"type": "object"}, "tags": {"type": "array", "items": {"type": "string"}}}})),
        ("shape".into(), json!({"anyOf": [{"type": "object", "properties": {"kind": {"const": "circle"}, "size": {"type": "number"}}}, {"type": "object", "properties": {"kind": {"const": "label"}, "size": {"type": "string"}}}]})),
        ("ping".into(), json!({"type": "object", "properties": {}})),
    ]
}

/// `(name, spec, text)` per requested constraint for one family.
fn constraints(family: &str, wanted: &[String], compiler: &GrammarCompiler) -> Vec<(String, GrammarSpec, String)> {
    let mut out = Vec::new();
    for name in wanted {
        match name.as_str() {
            "json_schema" => out.push((name.clone(), GrammarSpec::JsonSchema(schema().to_string()), json_output())),
            "json_object" => out.push((name.clone(), GrammarSpec::JsonObject, json_output())),
            "regex" => {
                let text: String = (100..140).map(|i| format!("{i:03}-{:04}\n", i * 7 % 10000)).collect();
                out.push((name.clone(), GrammarSpec::Regex(r"(\d{3}-\d{4}\n){1,40}".into()), text));
            }
            "tool" if family == "glm" => {
                let lark = glm47_assistant_lark(true, &glm_functions(), false, true, |m| compiler.special_token(m).is_some())
                    .expect("GLM tool grammar");
                let text = "Let me think about which tool fits. ".repeat(12)
                    + "</think>\u{597d}\u{7684}\u{3002}<tool_call>get_weather<arg_key>city</arg_key><arg_value>\u{5317}\u{4eac}</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
                out.push(("glm_tool_turn".into(), GrammarSpec::Lark(lark), text));
            }
            "tool" => {
                let v41 = family == "deepseek_v41";
                let (dialect, block, invoke, param) =
                    if v41 { (DsmlDialect::V41, " calls", " invoke", " parameter") } else { (DsmlDialect::V4, "tool_calls", "invoke", "parameter") };
                let p = |k: &str, s: &str, v: &str| format!("<{DSML}{param} name=\"{k}\" string=\"{s}\">{v}</{DSML}{param}>");
                let mut text = format!("\n\n<{DSML}{block}>\n");
                for d in 0..3 {
                    text += &format!(
                        "<{DSML}{invoke} name=\"get_weather\">\n{}\n{}\n</{DSML}{invoke}>\n",
                        p("city", "true", &"Beijing and nearby cities ".repeat(3)),
                        p("days", "false", &d.to_string())
                    );
                }
                text += &format!("</{DSML}{block}>");
                let lark = dsml_tool_lark(dialect, &["get_weather".into(), "search".into()], false, true);
                out.push(("dsml_required".into(), GrammarSpec::Lark(lark), text));
            }
            other => panic!("unknown constraint {other}"),
        }
    }
    out
}

/// Per-step wall times of one configuration, in milliseconds.
#[derive(Default)]
struct Times {
    fill: Vec<f64>,
    accept: Vec<f64>,
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Shared setup of one configuration: where each row starts.
struct Plan {
    ids: Arc<Vec<u32>>,
    starts: Vec<usize>,
    k: usize,
    steps: usize,
    accept: usize,
}

impl Plan {
    fn new(ids: Vec<u32>, rows: usize, k: usize, steps: usize, accept: usize) -> Option<Self> {
        // One untimed warm-up step plus the timed ones, then room for a draft.
        let need = (steps + 1) * accept + k + 1;
        let span = ids.len().checked_sub(need)?;
        let starts = (0..rows).map(|r| span * (r % 64) / 64).collect();
        Some(Self { ids: Arc::new(ids), starts, k, steps, accept })
    }
}

fn arm_scope(compiler: &GrammarCompiler, spec: &GrammarSpec, plan: &Plan, threads: usize) -> Times {
    let words = compiler.words();
    let ids = &plan.ids;
    let mut handles: Vec<GrammarHandle> = plan
        .starts
        .iter()
        .map(|&p| {
            let h = compiler.compile(spec).expect("compile");
            h.accept_tokens(&ids[..p]).expect("prefix");
            h
        })
        .collect();
    let rows = handles.len();
    let mut bitmap = vec![u32::MAX; rows * (plan.k + 1) * words];
    let mut times = Times::default();
    for step in 0..=plan.steps {
        let at: Vec<usize> = plan.starts.iter().map(|&p| p + step * plan.accept).collect();
        let t = Instant::now();
        {
            let mut entries: Vec<DraftRows<'_>> = handles
                .iter_mut()
                .zip(&at)
                .enumerate()
                .map(|(i, (h, &q))| DraftRows { source: h as &mut dyn MaskSource, base_row: i * (plan.k + 1), draft: &ids[q..q + plan.k] })
                .collect();
            fill_draft_rows_par(&mut entries, &mut bitmap, words, threads).expect("draft masks");
        }
        let fill = ms(t);
        let t = Instant::now();
        for (h, &q) in handles.iter().zip(&at) {
            h.accept_tokens(&ids[q..q + plan.accept]).expect("accept");
        }
        let accept = ms(t);
        if step > 0 {
            times.fill.push(fill);
            times.accept.push(accept);
        }
    }
    times
}

enum Command {
    Fill(usize),
    Accept(usize),
    Stop,
}

/// Where a pinned worker's handles come from.
#[derive(Clone, Copy, PartialEq)]
enum Origin {
    /// Compiled and advanced to its start on the worker itself.
    Worker,
    /// Compiled and advanced on the calling thread (as the front end does),
    /// then moved to the worker unchanged.
    Moved,
    /// As `Moved`, but the worker replaces it with a `deep_clone` on receipt,
    /// so its state is reallocated in the worker's own arena.
    Cloned,
}

/// Which worker owns each row: `w, w + threads, ...`, or the same after a
/// fixed shuffle of the rows (spreads repeated start positions over workers).
fn owners(rows: usize, threads: usize, shuffled: bool) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..rows).collect();
    if shuffled {
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        for i in (1..rows).rev() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            order.swap(i, (x % (i as u64 + 1)) as usize);
        }
    }
    (0..threads).map(|w| order.iter().copied().skip(w).step_by(threads).collect()).collect()
}

/// Resident workers; each owns a fixed set of rows for their whole life.
fn arm_pinned(compiler: &Arc<GrammarCompiler>, spec: &GrammarSpec, plan: &Plan, threads: usize, origin: Origin, shuffled: bool) -> Times {
    let rows = plan.starts.len();
    let threads = threads.clamp(1, rows);
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let mut senders = Vec::new();
    let mut workers = Vec::new();
    for owned in owners(rows, threads, shuffled) {
        let (tx, rx) = mpsc::channel::<Command>();
        senders.push(tx);
        let compiler = Arc::clone(compiler);
        let spec = spec.clone();
        let ids = Arc::clone(&plan.ids);
        let mine: Vec<usize> = owned.iter().map(|&r| plan.starts[r]).collect();
        // Handles made here, on the calling thread, for the Moved / Cloned origins.
        let made: Vec<GrammarHandle> = if origin == Origin::Worker {
            Vec::new()
        } else {
            mine.iter()
                .map(|&p| {
                    let h = compiler.compile(&spec).expect("compile");
                    h.accept_tokens(&ids[..p]).expect("prefix");
                    h
                })
                .collect()
        };
        let (k, accept) = (plan.k, plan.accept);
        let done = done_tx.clone();
        workers.push(std::thread::spawn(move || {
            let words = compiler.words();
            let mut handles: Vec<GrammarHandle> = match origin {
                Origin::Worker => mine
                    .iter()
                    .map(|&p| {
                        let h = compiler.compile(&spec).expect("compile");
                        h.accept_tokens(&ids[..p]).expect("prefix");
                        h
                    })
                    .collect(),
                Origin::Moved => made,
                Origin::Cloned => made.iter().map(GrammarHandle::deep_clone).collect(),
            };
            let mut bitmap = vec![u32::MAX; handles.len() * (k + 1) * words];
            done.send(()).unwrap();
            while let Ok(cmd) = rx.recv() {
                match cmd {
                    Command::Fill(step) => {
                        for (i, (h, &p)) in handles.iter_mut().zip(&mine).enumerate() {
                            let q = p + step * accept;
                            let rows = &mut bitmap[i * (k + 1) * words..(i + 1) * (k + 1) * words];
                            h.fill_draft_rows(&ids[q..q + k], rows).expect("draft masks");
                        }
                    }
                    Command::Accept(step) => {
                        for (h, &p) in handles.iter().zip(&mine) {
                            let q = p + step * accept;
                            h.accept_tokens(&ids[q..q + accept]).expect("accept");
                        }
                    }
                    Command::Stop => break,
                }
                done.send(()).unwrap();
            }
        }));
    }
    let wait_all = || (0..threads).for_each(|_| done_rx.recv().expect("worker died"));
    wait_all(); // handles created
    let mut times = Times::default();
    for step in 0..=plan.steps {
        let t = Instant::now();
        senders.iter().for_each(|s| s.send(Command::Fill(step)).unwrap());
        wait_all();
        let fill = ms(t);
        let t = Instant::now();
        senders.iter().for_each(|s| s.send(Command::Accept(step)).unwrap());
        wait_all();
        let accept = ms(t);
        if step > 0 {
            times.fill.push(fill);
            times.accept.push(accept);
        }
    }
    senders.iter().for_each(|s| s.send(Command::Stop).unwrap());
    workers.into_iter().for_each(|w| w.join().expect("worker panicked"));
    times
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn max(v: &[f64]) -> f64 {
    v.iter().copied().fold(0.0, f64::max)
}

pub fn main(allocator: &str) {
    let o = options();
    let mut out = o.out.as_ref().map(|p| std::fs::File::create(p).unwrap_or_else(|e| panic!("{p}: {e}")));
    println!(
        "allocator={allocator} rows={} steps={} accept={} threads={:?} drafts={:?} arms={:?}",
        o.rows, o.steps, o.accept, o.threads, o.drafts, o.arms
    );
    for family in &o.families {
        let var = family_var(family);
        let Some(dir) = std::env::var_os(var).map(std::path::PathBuf::from) else {
            println!("SKIP {family}: {var} is unset");
            continue;
        };
        let tok_json = std::fs::read_to_string(dir.join("tokenizer.json")).expect("tokenizer.json");
        let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).expect("config.json")).unwrap();
        let (n_vocab, eos) = vocab_and_eos(&config);
        let t = Instant::now();
        let compiler = Arc::new(GrammarCompiler::from_tokenizer_json(&tok_json, Some(n_vocab), &eos).expect("compiler"));
        let trie_ms = ms(t);
        let tokenizer = tokenizers::Tokenizer::from_bytes(tok_json.as_bytes()).expect("tokenizer");
        println!("{family}: vocab={n_vocab} eos={eos:?} token trie {trie_ms:.0} ms");
        for (name, spec, text) in constraints(family, &o.constraints, &compiler) {
            let ids = tokenizer.encode(text.as_str(), false).expect("encode").get_ids().to_vec();
            {
                let h = compiler.compile(&spec).expect("compile");
                h.accept_tokens(&ids).unwrap_or_else(|e| panic!("{family} {name}: the grammar rejects its own text: {e}"));
            }
            for &k in &o.drafts {
                let Some(plan) = Plan::new(ids.clone(), o.rows, k, o.steps, o.accept) else {
                    println!("SKIP {family} {name}: {} tokens are too few", ids.len());
                    continue;
                };
                for arm in &o.arms {
                    for &threads in &o.threads {
                        let times = match arm.as_str() {
                            "scope" => arm_scope(&compiler, &spec, &plan, threads),
                            "pinned" => arm_pinned(&compiler, &spec, &plan, threads, Origin::Worker, false),
                            "pinned-shuffled" => arm_pinned(&compiler, &spec, &plan, threads, Origin::Worker, true),
                            "pinned-moved" => arm_pinned(&compiler, &spec, &plan, threads, Origin::Moved, true),
                            "pinned-cloned" => arm_pinned(&compiler, &spec, &plan, threads, Origin::Cloned, true),
                            other => panic!("unknown arm {other}"),
                        };
                        let total: Vec<f64> = times.fill.iter().zip(&times.accept).map(|(a, b)| a + b).collect();
                        println!(
                            "{family:13} {name:14} K={k} {arm:6} {allocator:8} t={threads:2} | fill {:6.2} ({:6.2}) accept {:6.2} ({:6.2}) total {:6.2} ({:6.2}) ms",
                            mean(&times.fill), max(&times.fill), mean(&times.accept), max(&times.accept), mean(&total), max(&total)
                        );
                        if let Some(f) = out.as_mut() {
                            let line = json!({
                                "family": family, "constraint": name, "tokens": ids.len(), "rows": o.rows, "k": k,
                                "accept": o.accept, "arm": arm, "allocator": allocator, "threads": threads,
                                "fill_ms": times.fill, "accept_ms": times.accept,
                                "fill_mean_ms": mean(&times.fill), "accept_mean_ms": mean(&times.accept), "total_mean_ms": mean(&total),
                            });
                            writeln!(f, "{line}").unwrap();
                        }
                    }
                }
            }
        }
    }
}
