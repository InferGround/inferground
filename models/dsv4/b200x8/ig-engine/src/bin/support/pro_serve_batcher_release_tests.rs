//! The batcher against eight scripted workers that keep the owners' prefix-match bookkeeping: a
//! request is matched once, and again only after its match was released or its slot retired (the
//! cache refuses a second match and the rank exits), and inside a live decode episode a worker
//! takes only the episode's own packets. The planner is the real one, in this process.
//!
//! The batcher's switches are read once per process, so each scenario runs the batcher in a child
//! process of its own, and that child runs the eight workers as children over their pipes.
use super::*;
use ig_engine::pro_token_wire::{some_tokens, OwnerPrompts};
use std::collections::BTreeSet;
use std::io::BufRead;
use std::process::{Child, Command, Stdio};

const ROLE: &str = "IG_PRO_RELEASE_TEST_ROLE";
const EPOCH: u64 = 11;
/// The marker of the first token of the prompt a worker refuses once ([`Scenario::Refusal`]).
const REFUSED_TOKEN: i64 = 7;

/// How the long region runs short.
#[derive(Clone, Copy, PartialEq)]
enum Scenario {
    /// A decoding request outgrows it: the planner retracts with a step's completion.
    Completion,
    /// An owner refuses a prepared step: the planner retracts, and the next pass plans afresh.
    Refusal,
}

impl Scenario {
    fn name(self) -> &'static str {
        match self {
            Self::Completion => "completion",
            Self::Refusal => "refusal",
        }
    }
}

/// This test binary again, as the child `role`.
fn child(role: &str) -> Command {
    let mut command = Command::new(std::env::current_exe().unwrap());
    let name = format!("{}::child_role", module_path!().split_once("::").unwrap().1);
    command.args(["--exact", &name, "--ignored", "--nocapture"]).env(ROLE, role);
    command
}

#[test]
#[ignore = "child of the tests below"]
fn child_role() {
    let Ok(role) = std::env::var(ROLE) else { return };
    match role.split_once(' ') {
        Some(("worker", rest)) => {
            let (rank, scenario) = rest.split_once(' ').unwrap();
            Worker::new(rank.parse().unwrap(), scenario == Scenario::Refusal.name()).serve();
        }
        _ if role == "completion" => drive(Scenario::Completion),
        _ if role == "refusal" => drive(Scenario::Refusal),
        _ => panic!("no role {role}"),
    }
}

/// One request of a lookup or a match, as the native worker reads it.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    owner: usize,
    request: ig_engine::pro_schedule::RequestId,
    #[serde(default, deserialize_with = "some_tokens")]
    prompt: Option<Vec<u32>>,
    #[serde(default)]
    cache_salt: Option<String>,
}

/// The prompts of these tests: at least 9,600 copies of one token.
fn whole(tokens: &[u32]) -> bool {
    tokens.len() >= 9600 && tokens.iter().all(|token| *token == tokens[0])
}

/// One owner's worker: every reply the batcher checks, no device. A step's argmax is a constant.
struct Worker {
    rank: usize,
    /// Refuse the first step holding a chunk of the marked prompt.
    refuses: bool,
    matched: BTreeSet<u64>,
    /// The prompts of its requests, each sent once.
    prompts: OwnerPrompts,
    prepared: Option<(Value, Value)>,
    /// The last completed step's plan and digest.
    completed: Option<(Value, Value)>,
    /// The live episode's replays.
    episode: Option<u64>,
    physical: Value,
}

impl Worker {
    fn new(rank: usize, refuses: bool) -> Self {
        Self { rank, refuses, matched: BTreeSet::new(), prompts: OwnerPrompts::default(), prepared: None, completed: None, episode: None, physical: Value::Null }
    }

    fn serve(mut self) {
        let mut out = std::io::stdout();
        // The test harness may have begun a line of its own.
        writeln!(out).unwrap();
        for line in std::io::stdin().lock().lines() {
            let packet: Value = serde_json::from_str(&line.unwrap()).unwrap();
            let mut reply = match self.answer(&packet) {
                Ok(reply) => reply,
                Err(error) => {
                    eprintln!("rank {}: {}: {error}", self.rank, packet["op"]);
                    std::process::exit(1);
                }
            };
            for (key, value) in [("id", packet["id"].clone()), ("rank", json!(self.rank)), ("owner", json!(self.rank))] {
                reply[key] = value;
            }
            writeln!(out, "{reply}").unwrap();
            out.flush().unwrap();
            if packet["op"] == "quit" {
                return;
            }
        }
    }

    fn answer(&mut self, packet: &Value) -> Result<Value, String> {
        let op = packet["op"].as_str().unwrap();
        let episode_packet = ["prepare_rank_local_slots", "replay_b32_graph_epoch", "commit_slots", "commit_prepare_replay",
                              "retire_slots", "finish_b32_graph_live_epoch"].contains(&op);
        if self.episode.is_some() && !episode_packet {
            return Err("not an episode packet".into());
        }
        let capture_step = json!({"epoch": EPOCH, "ordinal": 0});
        Ok(match op {
            "enable_b32_graph_live" => json!({"type": op, "max_replays": 1280}),
            "begin_slots" => json!({"type": "slots_begun", "epoch": EPOCH, "slots_per_owner": SLOTS, "max_context": 9472,
                                    "attention_backend": "packed_flashmla_v4_eager", "kv_pages": 1189}),
            "prime_b32_slot_graph" => json!({"type": op, "rows": SLOTS, "captures": DECODE_GRAPH_BUCKETS.len(),
                                             "capture_step": capture_step, "physical_buckets": DECODE_GRAPH_BUCKETS}),
            "match_prefix" => {
                for request in packet["requests"].as_array().unwrap() {
                    if !self.matched.insert(identity(&request["request"])?.1) {
                        return Err(format!("{} is admitted to the cache twice", request["request"]));
                    }
                    let query: Query = serde_json::from_value(request.clone()).map_err(|error| error.to_string())?;
                    let key = (query.request.epoch, query.request.ordinal);
                    if query.owner != self.rank || !whole(&self.prompts.match_request(key, query.cache_salt, query.prompt)?.tokens) {
                        return Err(format!("{key:?} is matched on another prompt or owner"));
                    }
                }
                json!({"type": "prefix_matched", "hits": [], "cache_stats": {}})
            }
            "release_prefix_matches" => {
                for request in packet["requests"].as_array().unwrap() {
                    self.release(request)?;
                }
                json!({"type": "prefix_matches_released", "requests": packet["requests"], "cache_stats": {}})
            }
            "prepare_rank_local_slots" => {
                let plan = &packet["plan"];
                let marked = plan["ranks"][self.rank]["tokens"].as_array().unwrap().contains(&json!(REFUSED_TOKEN));
                self.prepared = Some((plan.clone(), packet["plan_sha256"].clone()));
                let mut reply = json!({"type": "slots_prepared", "step": plan["id"], "plan_sha256": packet["plan_sha256"],
                                       "full_decode_b32_vote": null, "capture_step": capture_step});
                if marked && std::mem::take(&mut self.refuses) {
                    reply["long_short"] = json!({"pages": 1});
                }
                let long = plan_long(plan);
                let context = if long { ig_engine::pro_geometry::LONG_MAX_CONTEXT as u64 } else { 9472 };
                if let Some(rows) = padded_decode_bucket(plan, context) {
                    reply["full_decode_b32_vote"] = expected_vote(rows, &json!("w4a8"), long);
                    self.physical = json!(rows);
                }
                reply
            }
            "discard_prepared_slots" => {
                self.prepared = None;
                json!({"type": "slots_discarded", "step": packet["step"], "plan_sha256": packet["plan_sha256"]})
            }
            "launch_slots" => self.done()?,
            "start_b32_graph_live_epoch" => {
                self.episode = Some(0);
                self.replay(capture_step)?
            }
            "replay_b32_graph_epoch" => self.replay(capture_step)?,
            "commit_slots" => {
                json!({"type": "slots_committed", "step": packet["step"], "plan_sha256": packet["plan_sha256"]})
            }
            "commit_prepare_replay" => {
                self.prepared = Some((packet["plan"].clone(), packet["next_plan_sha256"].clone()));
                self.replay(capture_step)?
            }
            "finish_b32_graph_live_epoch" => {
                let replays = self.episode.take().ok_or("no episode to finish")?;
                json!({"type": "b32_graph_live_epoch_finished", "step": packet["step"], "plan_sha256": packet["plan_sha256"],
                       "captures": 0, "replays": replays, "capture_step": capture_step, "physical_rows": self.physical})
            }
            "retire_slots" => {
                let (plan, _) = self.completed.as_ref().ok_or("no committed step")?;
                let spans = plan["ranks"][self.rank]["sequences"].as_array().unwrap();
                for item in packet["slots"].as_array().unwrap() {
                    let in_step = spans.iter().any(|span| span["request"] == item["request"] && span["slot"] == item["slot"]);
                    if self.episode.is_some() && !in_step {
                        return Err(format!("{} is not a span of the episode's step", item["request"]));
                    }
                }
                for item in packet["slots"].as_array().unwrap() {
                    let held = self.release(&item["request"])?;
                    if let Some(finished) = item.get("finished") {
                        let finished: FinishedTokens = serde_json::from_value(finished.clone()).map_err(|error| error.to_string())?;
                        let (tokens, prompt, _) = finished.join(Some(held))?;
                        // Every output token but the last was fed: 300 each.
                        if !whole(&tokens[..prompt]) || tokens.len() == prompt || tokens[prompt..].iter().any(|&token| token != 300) {
                            return Err(format!("{} finished with other tokens", item["request"]));
                        }
                    }
                }
                json!({"type": "slots_retired", "step": packet["step"], "slots": packet["slots"]})
            }
            "quit" => json!({"type": "quit"}),
            _ => return Err("no such packet".into()),
        })
    }

    fn release(&mut self, request: &Value) -> Result<ig_engine::pro_token_wire::Prompt, String> {
        if !self.matched.remove(&identity(request)?.1) {
            return Err(format!("{request} holds no match"));
        }
        self.prompts.leave(identity(request)?).ok_or_else(|| format!("{request} has no prompt"))
    }

    /// The prepared step runs: this owner's completion.
    fn done(&mut self) -> Result<Value, String> {
        let (plan, digest) = self.prepared.take().ok_or("no prepared step")?;
        let sequences: Vec<Value> = plan["ranks"][self.rank]["sequences"].as_array().unwrap().iter()
            .map(|span| json!({"request": span["request"], "slot": span["slot"], "positions": span["positions"],
                               "sampled_token": span["sample"].as_bool().unwrap().then_some(300)}))
            .collect();
        let reply = json!({"type": "slots_done", "plan_sha256": digest, "kv_used": 10 + self.rank,
                           "completion": {"step": plan["id"], "owner": self.rank, "sequences": sequences}});
        self.completed = Some((plan, digest));
        Ok(reply)
    }

    fn replay(&mut self, capture_step: Value) -> Result<Value, String> {
        let mut reply = self.done()?;
        *self.episode.as_mut().ok_or("no live episode")? += 1;
        reply["decode_graph"] = json!({"layers": 61, "rows": self.physical, "replays": 1, "padded_routes_checked": true,
                                       "real_rows": reply["completion"]["sequences"].as_array().unwrap().len()});
        reply["capture_step"] = capture_step;
        Ok(reply)
    }
}

fn submission(owner: usize, tokens: Vec<i64>, output: u64) -> (Submission, std::sync::mpsc::Receiver<Event>) {
    let (sender, events) = std::sync::mpsc::channel();
    let ids = Arc::new(tokens);
    (Submission {
        request: native_request(owner, output, None), sink: Sink::Channel(sender), cancelled: Arc::new(AtomicBool::new(false)),
        rid: String::new(), key: String::new(), ids, tokens: Vec::new(),
    }, events)
}

/// The child of one scenario: an owner's long region runs short before the first chunk of one of
/// the prompts it admitted ran, and every request still gets its whole output.
fn drive(scenario: Scenario) {
    let workers: Vec<Child> = (0..OWNERS).map(|rank| {
        child(&format!("worker {rank} {}", scenario.name())).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap()
    }).collect();
    let cfg = Config { max_context: 9472, prefill_rows: 8192, padded_live: true, overlap_decode: false, assets: json!({}),
                       physical_buckets: DECODE_GRAPH_BUCKETS.to_vec() };
    let epoch = EPOCH.to_string();
    let planner = ProcessSpec {
        argv: ["planner", "--plan-slots", "--epoch", &epoch, "--max-context", "9472", "--prefill-rows", "8192",
               "--variable-full-prefill"].map(str::to_string).to_vec(),
        env: BTreeMap::from([("R2_PRO_PLANNER_IN_PROCESS".to_string(), "1".to_string())]),
        stderr: String::new(),
    };
    let mut batcher = Batcher::new(WorkerGroup::from_children(workers).unwrap(), cfg, Source::Probe(VecDeque::new()),
                                   Observe::default(), &planner, EPOCH).unwrap();
    // Two long prompts for an owner's 5-page long region. In the completion scenario a request
    // that holds three of the pages decodes there when they come and grows by one page before
    // the second prompt's turn to prefill. In the refusal scenario every owner gets the two,
    // which keeps the planner from holding new prefill back for the other owners.
    let (late, owners) = match scenario {
        Scenario::Completion => (60, 1),
        Scenario::Refusal => (0, OWNERS),
    };
    let mut requests = VecDeque::from([(late, 6, 9700, 16), (late, REFUSED_TOKEN, 9600, 16)]);
    if scenario == Scenario::Completion {
        requests.push_front((0, 5, 9800, 445));
    }
    let mut streams = Vec::new();
    let mut prompts = [0u64; OWNERS];
    for pass in 0..4000 {
        let mut arriving = Vec::new();
        while requests.front().is_some_and(|(at, ..)| *at == pass) {
            let (_, token, prompt, output) = requests.pop_front().unwrap();
            for (owner, prompts) in prompts.iter_mut().enumerate().take(owners) {
                let (request, events) = submission(owner, vec![token; prompt], output);
                arriving.push(request);
                *prompts += prompt as u64;
                streams.push((events, output));
            }
        }
        batcher.pass(arriving, Vec::new(), monotonic_ns()).unwrap();
        if requests.is_empty() && batcher.live_count() == 0 {
            break;
        }
    }
    assert_eq!(batcher.live_count(), 0, "every request ends");
    batcher.drain_end().unwrap();
    let count = |key: &str| batcher.counters()[key].as_u64().unwrap_or(0);
    assert!(count("prefix_unstarted_releases") > 0, "a resident left its slot before its first chunk");
    // Each request is looked up once for `/metrics`, though one was matched again after its release.
    for (owner, cache) in batcher.owner_caches().into_iter().enumerate() {
        assert_eq!(cache, OwnerCache { kv_pages: 1189, kv_used: 10 + owner as u64, queried_tokens: prompts[owner], hit_tokens: 0 });
    }
    assert!(count("graph_episodes") > 0, "the decode steps ran in live episodes");
    for (events, output) in &streams {
        let tokens = events.try_iter().filter(|event| matches!(event, Event::Token { .. })).count();
        assert_eq!(tokens as u64, *output, "every output token once");
    }
    batcher.into_workers().quit(Duration::from_secs(60)).unwrap();
}

fn run(scenario: Scenario, fused: &str) {
    let mut command = child(scenario.name());
    for (key, value) in [
        ("IG_PRO_PREFIX_CACHE", "1"), ("IG_PRO_LONG_PREFIX_CACHE", "1"), ("IG_PRO_LONG_POOL_PAGES", "5"),
        ("IG_PRO_VARIABLE_PREFILL_ROWS", "2048"), ("IG_PRO_VARLEN_PREFILL", "1"), ("IG_PRO_VARIABLE_WHOLE_SPANS", "1"),
        ("IG_PRO_NO_MIXED_STEPS", "1"), ("IG_PRO_LONG_PREFILL_8192", "0"),
        ("R2_PRO_LONG_PREFILL_INTERVAL", "100"), ("R2_PRO_EPISODE_RETIRE", "1"),
        ("R2_PRO_FUSED_STEP", fused), ("R2_PRO_COMMIT_RECEIPT_ONLY", "1"),
    ] {
        command.env(key, value);
    }
    let output = command.output().unwrap();
    assert!(output.status.success(), "{}{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
}

/// The planner takes a resident whose first prefill chunk has not run out of its slot with the
/// completion of a decode step (the long region ran short) and puts it back in its queue. Its
/// owner releases the match then, after the running episode ended (SGLang's `retract_decode`
/// releases before the request is queued again), so the pass that admits it again can match it.
/// Before, only the events of a plan released a match: the owner refused the second one and the
/// server went down.
#[test]
fn a_resident_requeued_at_a_completion_is_matched_again() {
    run(Scenario::Completion, "0");
    run(Scenario::Completion, "1");
}

/// An owner refuses a prepared step for its long region, the planner retracts the request whose
/// first chunk the step held, and the next pass both reports the retraction and admits the
/// request again: its release goes to the owner before its new match.
#[test]
fn a_retraction_is_released_before_the_same_pass_matches_it_again() {
    run(Scenario::Refusal, "0");
    run(Scenario::Refusal, "1");
}
