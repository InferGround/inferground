//! Rust control plane for the native DSV4-Pro C256 service (R2 A1).
//!
//! `ig-pro-serve --spec SPEC.json` replaces the Python coordinator of the d5 live graph
//! service (scripts/dsv4/pro-continuous-slots.py + pro-http-server.py) while the eight
//! `ig-pro-runtime` workers and the `--plan-slots` planner keep their NDJSON protocols.
//! The Python launcher (scripts/dsv4/r2/r2_pro_serve_launch.py) still prepares assets and
//! the compiler fence; the two sides hand over through files in the spec's root:
//!
//!   r2-workers.json  (Rust)   worker pids, right after spawn
//!   r2-ready.json    (Rust)   the eight `ready` packets, or r2-failed.json
//!   r2-go.json       (Python) mode, port, graph assets, observation switches
//!   r2-serving.json  (Rust)   after enable/begin/prime and planner start
//!   r2-quit.json     (Rust)   collective quit replies and worker exit codes
//!
//! SIGTERM/SIGINT stop the service: HTTP stops accepting, the scheduler drains to its
//! loop top (as `ContinuousBatcher.close`), the planner is closed and all eight workers
//! must answer `quit` and exit 0.
/// R2 D-3e (feature `mimalloc`): the per-step JSON allocates and frees
/// thousands of small values; mimalloc keeps those off glibc's arena locks.
#[cfg(all(target_os = "linux", feature = "mimalloc"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

// The serving modules live in the library (`ig_engine::pro_host::serve`)
// so that `dsv4pro-serve` drives the same batcher.
#[allow(unused_imports)]
use ig_engine::pro_host::serve::{batcher, cpu_pin, http, slot_planner, spin_lines, wire, workers};

use batcher::{native_request, Batcher, Config, Observe, ReplayEvent, Shared, Sink, Source, Submission};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};
use wire::{DECODE_GRAPH_BUCKETS, R, SLOTS};
use workers::{ProcessSpec, WorkerGroup};

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

fn install_signals() {
    // SAFETY: the handler only stores to an atomic, which is async-signal-safe.
    unsafe {
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
    }
}

struct Spec {
    root: PathBuf,
    workers: Vec<ProcessSpec>,
    planner: ProcessSpec,
    ready_timeout: Duration,
    go_timeout: Duration,
    epoch: u64,
    max_context: u64,
    prefill_rows: usize,
}

impl Spec {
    fn load(path: &Path) -> R<Self> {
        let value: Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
            .map_err(|e| format!("spec: {e}"))?;
        if value["schema"] != 1 {
            return Err("ig-pro-serve spec schema differs".into());
        }
        let workers = value["workers"].as_array().ok_or("spec workers absent")?
            .iter().map(ProcessSpec::parse).collect::<R<Vec<_>>>()?;
        let seconds = |key: &str| value[key].as_f64().filter(|s| *s > 0.0).map(Duration::from_secs_f64)
            .ok_or(format!("spec {key} absent"));
        Ok(Self {
            root: PathBuf::from(value["root"].as_str().ok_or("spec root absent")?),
            workers,
            planner: ProcessSpec::parse(&value["planner"])?,
            ready_timeout: seconds("ready_timeout_s")?,
            go_timeout: seconds("go_timeout_s")?,
            epoch: value["epoch"].as_u64().ok_or("spec epoch absent")?,
            max_context: value["max_context"].as_u64().ok_or("spec max_context absent")?,
            prefill_rows: value["prefill_rows"].as_u64().ok_or("spec prefill_rows absent")? as usize,
        })
    }
}

/// Write `name` atomically (temporary file + rename) so the other side never reads half.
fn publish(root: &Path, name: &str, value: &Value) -> R<()> {
    let target = root.join(name);
    let temporary = root.join(format!(".{name}.tmp"));
    std::fs::write(&temporary, format!("{value}\n")).map_err(|e| format!("{}: {e}", temporary.display()))?;
    std::fs::rename(&temporary, &target).map_err(|e| format!("{}: {e}", target.display()))
}

fn optional_writer(go: &Value, key: &str) -> R<Option<BufWriter<File>>> {
    match go[key].as_str() {
        None => Ok(None),
        Some(path) => File::create(path).map(|f| Some(BufWriter::with_capacity(1 << 20, f)))
            .map_err(|e| format!("{path}: {e}")),
    }
}

fn wait_go(spec: &Spec) -> R<Option<Value>> {
    let path = spec.root.join("r2-go.json");
    let deadline = Instant::now() + spec.go_timeout;
    loop {
        if STOP.load(Ordering::SeqCst) {
            return Ok(None);
        }
        if path.exists() {
            let bytes = std::fs::read(&path).map_err(|e| format!("go file: {e}"))?;
            return serde_json::from_slice(&bytes).map(Some).map_err(|e| format!("go file: {e}"));
        }
        if Instant::now() >= deadline {
            return Err("the launcher did not release the service".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Load a recording: plan calls and forecast-gate observations in order, plus prompt ids.
fn load_replay(go: &Value, prefill_rows: usize) -> R<VecDeque<ReplayEvent>> {
    let ids_path = go["replay_ids"].as_str().ok_or("replay_ids absent")?;
    let mut prompts: HashMap<String, Arc<Vec<i64>>> = HashMap::new();
    for line in BufReader::new(File::open(ids_path).map_err(|e| format!("{ids_path}: {e}"))?).lines() {
        let row: Value = serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let ids: Vec<i64> = row["ids"].as_array().ok_or("replay ids row lacks ids")?
            .iter().map(|v| v.as_i64().ok_or("replay id is not an integer")).collect::<Result<_, _>>()?;
        let key = row["key"].as_str().ok_or("replay ids row lacks key")?.to_string();
        if wire::input_key(&ids) != key || ids.len() != prefill_rows {
            return Err(format!("replay prompt {key} differs from its key or length"));
        }
        prompts.insert(key, Arc::new(ids));
    }
    let path = go["replay"].as_str().ok_or("replay absent")?;
    let mut events = VecDeque::new();
    for line in BufReader::new(File::open(path).map_err(|e| format!("{path}: {e}"))?).lines() {
        let row: Value = serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        match row["t"].as_str() {
            Some("qe") => events.push_back(ReplayEvent::QueueEmpty(row["v"].as_bool().ok_or("qe value")?)),
            Some("plan") => {
                let mut submissions = Vec::new();
                for sub in row["subs"].as_array().ok_or("plan subs")? {
                    let key = sub["key"].as_str().ok_or("sub key")?.to_string();
                    let ids = prompts.get(&key).ok_or(format!("replay prompt {key} absent"))?.clone();
                    let owner = sub["owner"].as_u64().ok_or("sub owner")? as usize;
                    let request = native_request(owner, &ids, sub["max_tokens"].as_u64().ok_or("sub max_tokens")?,
                                                 sub["eos"].as_i64());
                    submissions.push(Submission {
                        request, sink: Sink::Discard, cancelled: Arc::new(AtomicBool::new(false)),
                        rid: String::new(), key, ids, tokens: Vec::new(),
                    });
                }
                let cancel = row["cancel"].as_array().ok_or("plan cancel")?.iter()
                    .map(|pair| match (pair[0].as_u64(), pair[1].as_u64()) {
                        (Some(epoch), Some(ordinal)) => Ok((epoch, ordinal)),
                        _ => Err("cancel identity".to_string()),
                    }).collect::<R<Vec<_>>>()?;
                events.push_back(ReplayEvent::Plan { submissions, cancel });
            }
            _ => return Err(format!("replay row kind differs: {row}")),
        }
    }
    Ok(events)
}

/// The probe's single submission batch: the first `count` prompts of `ids` (a
/// record-ids file), owner = index % 8, `max_tokens` each, no EOS.
fn probe_batch(go: &Value, prefill_rows: usize) -> R<Vec<Submission>> {
    let probe = &go["probe"];
    let path = probe["ids"].as_str().ok_or("probe ids absent")?;
    let count = probe["count"].as_u64().ok_or("probe count absent")? as usize;
    let max_tokens = probe["max_tokens"].as_u64().ok_or("probe max_tokens absent")?;
    let mut batch = Vec::new();
    for line in BufReader::new(File::open(path).map_err(|e| format!("{path}: {e}"))?).lines() {
        if batch.len() == count {
            break;
        }
        let row: Value = serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let ids: Vec<i64> = row["ids"].as_array().ok_or("probe ids row")?
            .iter().map(|v| v.as_i64().ok_or("probe id")).collect::<Result<_, _>>()?;
        if ids.len() != prefill_rows {
            continue;
        }
        let key = row["key"].as_str().ok_or("probe key")?.to_string();
        let owner = batch.len() % wire::OWNERS;
        let ids = Arc::new(ids);
        batch.push(Submission {
            request: native_request(owner, &ids, max_tokens, None), sink: Sink::Discard,
            cancelled: Arc::new(AtomicBool::new(false)), rid: String::new(), key, ids, tokens: Vec::new(),
        });
    }
    if batch.len() != count {
        return Err(format!("probe found {} of {count} full prompts", batch.len()));
    }
    Ok(batch)
}

enum Outcome {
    Clean(Batcher),
    Failed(String, Option<Batcher>),
}

fn serve(spec: &Spec, go: &Value, ready: &[Value], mut workers: WorkerGroup) -> (Outcome, Value) {
    let mut summary = json!({});
    let fail = |error: String, workers: Option<WorkerGroup>| {
        if let Some(mut workers) = workers {
            workers.terminate();
        }
        Outcome::Failed(error, None)
    };
    workers.log = match optional_writer(go, "command_log") {
        Ok(log) => log,
        Err(error) => return (fail(error, Some(workers)), summary),
    };
    let assets = go["assets"].clone();
    let padded = go["padded_live"] == true;
    // R2 D-3: the MTP verify graph is one 32-row-lane graph (no lower buckets).
    let verify_graph = std::env::var("IG_PRO_VERIFY_GRAPH").as_deref() == Ok("1");
    let physical_buckets = if padded && assets.get("lower").is_some() && !verify_graph {
        DECODE_GRAPH_BUCKETS.to_vec()
    } else {
        vec![SLOTS]
    };
    let cfg = Config {
        max_context: spec.max_context, prefill_rows: spec.prefill_rows, padded_live: padded,
        overlap_decode: go["overlap_decode"] == true && !verify_graph
            && std::env::var("IG_PRO_DECODE_OVERLAP").as_deref() != Ok("0"), assets, physical_buckets,
    };
    let replay = go["mode"] == "replay";
    let probe = go["mode"] == "probe";
    let observe = (|| -> R<Observe> {
        Ok(Observe {
            step_trace: optional_writer(go, "step_trace")?,
            record: optional_writer(go, "record")?,
            record_ids: optional_writer(go, "record_ids")?,
            identity_tokens: optional_writer(go, "identity_tokens")?,
            prefill_timing: match optional_writer(go, "prefill_timing")? {
                None => None,
                Some(out) => Some((out, go["prefill_timing_skip"].as_u64().unwrap_or(4),
                                   go["prefill_timing_count"].as_u64().unwrap_or(6))),
            },
            ..Observe::default()
        })
    })();
    let observe = match observe {
        Ok(observe) => observe,
        Err(error) => return (fail(error, Some(workers)), summary),
    };
    let shared = Arc::new(Shared::default());
    let probe_passes: Vec<bool> = go["probe"]["overlap"].as_array().map(|items| items.iter()
        .map(|item| item.as_bool().unwrap_or(true)).collect()).unwrap_or_default();
    let source = if probe {
        match probe_batch(go, spec.prefill_rows) {
            Ok(batch) => Source::Probe(VecDeque::from([batch])),
            Err(error) => return (fail(error, Some(workers)), summary),
        }
    } else if replay {
        match load_replay(go, spec.prefill_rows) {
            Ok(events) => Source::Replay(events),
            Err(error) => return (fail(error, Some(workers)), summary),
        }
    } else {
        Source::Live(shared.clone())
    };
    // Batcher::new runs enable_b32_graph_live -> begin_slots -> prime_b32_slot_graph and
    // starts the planner; on failure it has consumed the worker group, so the pids are
    // killed through the summary path below.
    let pids = workers.pids();
    let mut batcher = match Batcher::new(workers, cfg, source, observe, &spec.planner, spec.epoch) {
        Ok(batcher) => batcher,
        Err(error) => {
            kill_pids(&pids);
            return (Outcome::Failed(error, None), summary);
        }
    };
    summary["startup"] = Value::Object(batcher.stats.clone());
    let port = go["port"].as_u64().unwrap_or(0) as u16;
    if let Err(error) = publish(&spec.root, "r2-serving.json", &json!({"port": port, "mode": go["mode"], "startup": summary["startup"]})) {
        return (Outcome::Failed(error, Some(batcher)), summary);
    }
    if probe {
        let mut walls = Vec::new();
        for (pass, overlap) in probe_passes.iter().copied().enumerate() {
            // R2 D-3: the MTP verify graph has no decode future.
            let overlap = overlap && !verify_graph;
            let started = Instant::now();
            let ready = if pass == 0 {
                batcher.next_pass(Source::Probe(match probe_batch(go, spec.prefill_rows) {
                    Ok(batch) => VecDeque::from([batch]),
                    Err(error) => return (Outcome::Failed(error, Some(batcher)), summary),
                }), overlap, 0)
            } else {
                match probe_batch(go, spec.prefill_rows) {
                    Ok(batch) => batcher.next_pass(Source::Probe(VecDeque::from([batch])), overlap, pass as u64),
                    Err(error) => Err(error),
                }
            };
            let result = ready.and_then(|()| batcher.run());
            walls.push(json!({"pass": pass, "overlap": overlap, "wall_s": started.elapsed().as_secs_f64(),
                              "counters": batcher.counters()}));
            if let Err(error) = result {
                summary["probe"] = json!(walls);
                return (Outcome::Failed(error, Some(batcher)), summary);
            }
        }
        batcher.observe.flush();
        summary["probe"] = json!(walls);
        summary["counters"] = batcher.counters();
        return (Outcome::Clean(batcher), summary);
    }
    if replay {
        let started = Instant::now();
        let result = batcher.run();
        summary["replay_s"] = json!(started.elapsed().as_secs_f64());
        batcher.observe.flush();
        summary["counters"] = batcher.counters();
        return match result {
            Ok(()) => (Outcome::Clean(batcher), summary),
            Err(error) => (Outcome::Failed(error, Some(batcher)), summary),
        };
    }
    let listener = match http::listen(port) {
        Ok(listener) => listener,
        Err(error) => return (Outcome::Failed(error, Some(batcher)), summary),
    };
    let token_log = match optional_writer(go, "token_log") {
        Ok(log) => log.map(Mutex::new),
        Err(error) => return (Outcome::Failed(error, Some(batcher)), summary),
    };
    let keyed = token_log.is_some() || go["record"].is_string();
    let ready_models: Vec<Value> = ready.iter().map(|packet| packet["model"].clone()).collect();
    let front = Arc::new(http::Front {
        shared: shared.clone(),
        ready_models: Value::Array(ready_models),
        checkpoint: go["checkpoint"].as_str().unwrap_or("verified-pro").to_string(),
        max_context: spec.max_context,
        prefill_rows: spec.prefill_rows,
        idle_timeout: Duration::from_secs_f64(go["idle_timeout_s"].as_f64().unwrap_or(900.0)),
        token_log,
        keyed,
    });
    let (done_tx, done_rx) = mpsc::channel();
    let scheduler = std::thread::Builder::new().name("pro-continuous".into()).spawn(move || {
        let result = batcher.run();
        if let Err(error) = &result {
            batcher.fail_all(error);
        }
        let _ = done_tx.send(());
        (result, batcher)
    }).expect("scheduler thread");
    let http_stop = Arc::new(AtomicBool::new(false));
    let http_thread = {
        let front = front.clone();
        let stop = http_stop.clone();
        std::thread::Builder::new().name("pro-serve-accept".into())
            .spawn(move || front.serve(listener, &stop)).expect("accept thread")
    };
    println!("R2_PRO_SERVE_SERVING port={port}");
    let _ = std::io::stdout().flush();
    let mut scheduler_done = false;
    while !STOP.load(Ordering::SeqCst) {
        match done_rx.recv_timeout(Duration::from_millis(200)) {
            Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                scheduler_done = true;
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
    http_stop.store(true, Ordering::SeqCst);
    let _ = http_thread.join();
    shared.close();
    if !scheduler_done && done_rx.recv_timeout(Duration::from_secs(30)).is_err() {
        // The scheduler is inside a step and does not reach its loop top: force the
        // workers down (Python `runtime.close(force=True)`); the step then fails.
        kill_pids(&pids);
    }
    let (result, mut batcher) = scheduler.join().expect("scheduler thread joins");
    batcher.observe.flush();
    if let Some(log) = &front.token_log {
        let _ = log.lock().unwrap().flush();
    }
    summary["counters"] = batcher.counters();
    match result {
        Ok(()) => (Outcome::Clean(batcher), summary),
        Err(error) => (Outcome::Failed(error, Some(batcher)), summary),
    }
}

fn kill_pids(pids: &[u32]) {
    for &pid in pids {
        // SAFETY: SIGKILL to our own direct children.
        unsafe { libc::kill(pid as i32, libc::SIGKILL) };
    }
}

fn run() -> i32 {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 || args[1] != "--spec" {
        eprintln!("usage: ig-pro-serve --spec SPEC.json");
        return 2;
    }
    install_signals();
    let spec = match Spec::load(Path::new(&args[2])) {
        Ok(spec) => spec,
        Err(error) => {
            eprintln!("ig-pro-serve: {error}");
            return 2;
        }
    };
    let failed = |error: &str| {
        eprintln!("ig-pro-serve: {error}");
        let _ = publish(&spec.root, "r2-failed.json", &json!({"error": error}));
        1
    };
    let mut workers = match WorkerGroup::spawn(&spec.workers) {
        Ok(workers) => workers,
        Err(error) => return failed(&error),
    };
    let pids = workers.pids();
    if let Err(error) = publish(&spec.root, "r2-workers.json", &json!({"pids": pids, "serve_pid": std::process::id()})) {
        workers.terminate();
        return failed(&error);
    }
    let all: Vec<usize> = (0..wire::OWNERS).collect();
    let ready = match workers.receive("ready", None, spec.ready_timeout, &all) {
        Ok(ready) => ready,
        Err(error) => {
            workers.terminate();
            return failed(&error);
        }
    };
    if let Err(error) = publish(&spec.root, "r2-ready.json", &json!({"ready": ready})) {
        workers.terminate();
        return failed(&error);
    }
    let go = match wait_go(&spec) {
        Ok(Some(go)) => go,
        Ok(None) => {
            let quit = workers.quit(Duration::from_secs(60));
            let _ = publish(&spec.root, "r2-quit.json",
                            &json!({"before_go": true, "quit": quit.as_ref().ok(), "exit": workers.exits}));
            if quit.is_err() {
                workers.terminate();
                return 1;
            }
            return 0;
        }
        Err(error) => {
            workers.terminate();
            return failed(&error);
        }
    };
    let (outcome, summary) = serve(&spec, &go, &ready, workers);
    let _ = publish(&spec.root, "r2-serve-summary.json", &summary);
    match outcome {
        Outcome::Clean(batcher) => {
            let mut workers = batcher.into_workers();
            match workers.quit(Duration::from_secs(60)) {
                Ok(replies) => {
                    let _ = publish(&spec.root, "r2-quit.json", &json!({"quit": replies, "exit": workers.exits}));
                    0
                }
                Err(error) => {
                    workers.terminate();
                    failed(&format!("collective quit: {error}"))
                }
            }
        }
        Outcome::Failed(error, batcher) => {
            if let Some(batcher) = batcher {
                batcher.into_workers().terminate();
            } else {
                kill_pids(&pids);
            }
            failed(&error)
        }
    }
}

fn main() {
    // R2 D-3e: keep every serve thread (HTTP, readers, publisher) and the
    // workers it spawns off the reserved control CPUs.
    if std::env::var("R2_PRO_RESERVED_CPUS").is_ok() {
        if let Some(cpus) = cpu_pin::online() {
            if let Err(error) = cpu_pin::pin_current_thread(&cpu_pin::without_reserved(cpus)) {
                eprintln!("ig-pro-serve: {error}");
                std::process::exit(2);
            }
        }
    }
    // R2 D-3e (`R2_PRO_DISCARD=1`): before any thread is pinned. Off by
    // default: with glibc malloc the cross-thread frees contend for the
    // scheduling thread's arena.
    if std::env::var("R2_PRO_DISCARD").as_deref() == Ok("1") {
        if let Err(error) = wire::start_discard() {
            eprintln!("ig-pro-serve: {error}");
            std::process::exit(2);
        }
    }
    std::process::exit(run());
}

#[cfg(test)]
mod tests {
    use super::batcher::padded_decode_bucket;
    use serde_json::json;

    fn decode_plan(rows: &[usize]) -> serde_json::Value {
        let mut offsets = vec![0usize];
        let ranks: Vec<_> = rows.iter().enumerate().map(|(owner, &n)| {
            offsets.push(offsets.last().unwrap() + n);
            json!({"tokens": vec![1; n], "sequences": (0..n).map(|lane| json!({
                "slot": {"owner": owner, "index": lane, "generation": 1},
                "tokens": {"start": lane, "end": lane + 1},
                "positions": {"start": 8192 + lane, "end": 8193 + lane},
                "sample": true,
                "request": {"epoch": 1, "ordinal": owner * 32 + lane}})).collect::<Vec<_>>()})
        }).collect();
        let modes: Vec<_> = rows.iter().map(|&n| if n > 0 { json!("decode") } else { json!(null) }).collect();
        json!({"id": {"epoch": 1, "ordinal": 7}, "mode": "decode", "ranks": ranks,
               "global_token_offsets": offsets, "rank_modes": modes})
    }

    #[test]
    fn padded_bucket_covers_the_widest_owner() {
        assert_eq!(padded_decode_bucket(&decode_plan(&[32; 8]), 9472), Some(32));
        assert_eq!(padded_decode_bucket(&decode_plan(&[3, 0, 1, 2, 2, 1, 0, 1]), 9472), Some(4));
        assert_eq!(padded_decode_bucket(&decode_plan(&[13, 1, 1, 1, 1, 1, 1, 1]), 9472), Some(16));
        assert_eq!(padded_decode_bucket(&decode_plan(&[0; 8]), 9472), None);
        let mut prefill = decode_plan(&[32; 8]);
        prefill["mode"] = json!("mixed");
        assert_eq!(padded_decode_bucket(&prefill, 9472), None);
        let mut stale = decode_plan(&[2; 8]);
        stale["ranks"][0]["sequences"][1]["slot"]["index"] = json!(0);
        assert_eq!(padded_decode_bucket(&stale, 9472), None);
    }
}
