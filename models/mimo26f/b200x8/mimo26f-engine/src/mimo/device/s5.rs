//! The oracle's prompts at concurrency 64 on one rank of the competitor's serving layout: SGLang 0.5.23's
//! scheduler per DP rank, the ranks in lockstep, batched prefill, the decode CUDA graphs of batch sizes 1,
//! 2, 4 and 8, the greedy sampler on every batch.
//!
//! What the reference server does (`chunked_prefill_size` 2048, `max_prefill_tokens` 16384, fcfs, page 128,
//! overlap scheduler, mixed chunk off, DP 8 attention, decode graph batch sizes 1, 2, 4, 8, ...):
//! - per rank, prefill first (`get_next_batch_to_run`): while the rank holds a chunked request or waiting
//!   requests it runs an extend batch, else its running requests decode. The extend batch is the
//!   `PrefillAdder`'s: the chunked request's next piece first (`min(remaining, budget)`), then waiting
//!   requests in arrival order, each charged its length rounded up to a page; the first one that does not
//!   fit is cut to the budget rounded down to a page and becomes the chunked request, which ends the batch;
//! - the 8 ranks step together: when any rank extends, every rank runs eagerly (a decoding rank its raw
//!   rows, an idle rank no rows) and the DP gather and the EP combine take each rank's own row count; when
//!   none extends and some decode, every rank replays the decode graph of the smallest batch size not below
//!   the largest rank's rows, its own rows first and the rest padded (token 0, position 0, KV slot 0, one
//!   key, the page-table row zeroed), and every rank gathers `[key] * 8` rows;
//! - an extend batch gives one logits row per request (its last row, the unfinished chunked one included,
//!   whose token is dropped); a decode batch one per row; the sampler runs on those rows as one
//!   `[rows, vocab]` tensor;
//! - the overlap scheduler schedules a step before the previous step's tokens are read back: a request
//!   whose last token was a stop id is still decoded in the rank's next step when that step is a decode
//!   (its token dropped); one that reached its output cap is not (`_reqs_finishing_inflight`).
//!
//! The ranks agree on each step through a shared step block (a memory-mapped file of the rendezvous
//! directory): every rank publishes its batch's header (mode, rows) and reads the others'. The block
//! carries no value the forward reads.
//!
//! The KV layout: each request owns a contiguous range of pages, in both pools, for its prompt and its
//! output cap (`base * 128 + position`); the reserved page 0 holds the padded rows' slot 0. Every kernel
//! reads the pools through the page table and `seqused_k`, so the placement changes no value.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::OpenOptions;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::backend::{fa4_combine_args, fa4_fwd_args, kv_store_args, rope_args, rope_scale_store_args, DeviceAct, DeviceLayer0, Fa4Call, Launch, PAGE};
use super::fa4::{plan_full_attention, plan_sliding_window};
use super::rdv::Rendezvous;
use super::s2::{moe_tactic, Arms, MoeTrace, S2Rank, WORLD};
use super::s3::{site_op, Collected, RecKind, Recorder, CONTROL_PAD_TOKEN, DECODE_PAGE_TABLE_WIDTH, PAD_TOKEN, TRACE_OPS};
use super::s4::{control_step, PromptOut, S4Inputs, CHUNK, MAX_NEW_TOKENS};
use super::{BlasOut, BlasPath, Comm, DevPtr, Device, Entry, Sampled, TOP_LOGPROBS};
use crate::mimo::layer0::{AttnShape, Layer0Ops, Norm, HIDDEN, Q_HEADS, QK_DIM, VOCAB, V_DIM};
use crate::{Error, Result};

mod draft_graph;
mod mtp_serve;
mod verify;

pub use verify::{timing_summary, verify_keys, KvRows, CAPTURE_BYTES_PER_ROW, VerifyInputs, VerifyOut, VerifyReq, VerifyRequestIn, VerifyStepIn, DRAFT_TOKENS, VERIFY_REQUESTS, VERIFY_ROWS};

/// SGLang's `max_prefill_tokens` of the reference server (the input budget of one extend batch).
pub const MAX_PREFILL_TOKENS: usize = 16384;
/// The decode graph batch sizes the reference server captures without speculative decoding
/// (`generate_decode_cuda_graph_batch_sizes`: 1, 2, 4, 8, 12, then every 8 from 16) up to its 32 running
/// requests per rank (`--max-running-requests 256` over 8 DP ranks). The harness's workloads use 1 to 8.
pub const GRAPH_KEYS: [usize; 8] = [1, 2, 4, 8, 12, 16, 24, 32];
/// The most requests of one rank (the static decode buffers' rows).
pub const MAX_ROWS: usize = 32;
/// The most requests of one rank in the harness's workloads.
pub const HARNESS_ROWS: usize = 8;

fn err(m: impl Into<String>) -> Error {
    Error::new(format!("s5: {}", m.into()))
}

fn ceil_page(n: usize) -> usize {
    n.div_ceil(PAGE) * PAGE
}

/// The graph key of a decode step whose largest rank decodes `bs` rows.
pub fn graph_key(bs: usize) -> Result<usize> {
    GRAPH_KEYS.iter().copied().find(|&k| k >= bs.max(1)).ok_or_else(|| err(format!("no decode graph for {bs} rows")))
}

// ------------------------------------------------------------------------------------------------ workloads

/// One workload of the S5 inputs (`p3-s5-inputs.py`): prompts (indices into the S4 inputs, in arrival
/// order) with their output caps, queued at their arrival step (concurrent) or each queued when the
/// previous one has left every rank (serial).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Workload {
    pub name: String,
    pub serial: bool,
    pub prompts: Vec<usize>,
    /// The most output tokens of each prompt (256, the requests' `max_new_tokens`, or a smaller cap).
    pub max_out: Vec<usize>,
    /// The rank that serves each prompt: the workload's own list, else the S4 inputs' placement.
    pub owner: Vec<usize>,
    /// The step before whose batch each prompt is queued (concurrent workloads; 0 unless listed).
    pub arrive: Vec<usize>,
    /// The cuBLAS (op, M) pairs the workload's eager steps and graphs may need (the inputs script's
    /// enumeration over every stop pattern).
    pub need_eager: Vec<(String, usize)>,
    pub need_graph: Vec<(String, usize)>,
}

/// The S5 workloads file.
#[derive(Clone, Debug)]
pub struct S5Workloads {
    pub prompts_sha256: String,
    pub workloads: Vec<Workload>,
}

impl S5Workloads {
    pub fn parse(v: &Value, inputs: &S4Inputs) -> Result<S5Workloads> {
        if v.get("kind").and_then(Value::as_str) != Some("MIMO26F_S5_WORKLOADS") {
            return Err(err("workloads: kind is not MIMO26F_S5_WORKLOADS"));
        }
        let prompts_sha256 = v.get("prompts_sha256").and_then(Value::as_str).unwrap_or("").to_string();
        if prompts_sha256 != inputs.prompts_sha256 {
            return Err(err(format!("workloads: made for prompts {prompts_sha256}, the inputs hold {}", inputs.prompts_sha256)));
        }
        let mut workloads = Vec::new();
        for w in v.get("workloads").and_then(Value::as_array).ok_or_else(|| err("workloads: no list"))? {
            let name = w.get("name").and_then(Value::as_str).ok_or_else(|| err("workloads: a workload without a name"))?.to_string();
            let serial = match w.get("mode").and_then(Value::as_str) {
                Some("serial") => true,
                Some("concurrent") => false,
                m => return Err(err(format!("workloads: {name} mode {m:?}"))),
            };
            let ints = |k: &str| -> Result<Vec<usize>> {
                w.get(k)
                    .and_then(Value::as_array)
                    .ok_or_else(|| err(format!("workloads: {name} has no {k}")))?
                    .iter()
                    .map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| err(format!("workloads: {name} {k} holds a non-integer"))))
                    .collect()
            };
            let (prompts, max_out) = (ints("prompts")?, ints("max_out")?);
            let need = |which: &str| -> Result<Vec<(String, usize)>> {
                let table = w
                    .get("arms_need")
                    .and_then(|n| n.get(which))
                    .and_then(Value::as_object)
                    .ok_or_else(|| err(format!("workloads: {name} has no arms_need.{which}")))?;
                let mut out = Vec::new();
                for (op, ms) in table {
                    if !super::s2::BLAS_OPS.contains(&op.as_str()) {
                        return Err(err(format!("workloads: {name} arms_need.{which} names {op}")));
                    }
                    for m in ms.as_array().ok_or_else(|| err(format!("workloads: {name} arms_need.{which}.{op} is not a list")))? {
                        let m = m.as_u64().filter(|&m| m > 0).ok_or_else(|| err(format!("workloads: {name} arms_need.{which}.{op} holds a bad M")))?;
                        out.push((op.clone(), m as usize));
                    }
                }
                Ok(out)
            };
            let (need_eager, need_graph) = (need("eager")?, need("graph")?);
            if prompts.is_empty() || prompts.len() != max_out.len() {
                return Err(err(format!("workloads: {name} lists {} prompts and {} caps", prompts.len(), max_out.len())));
            }
            if prompts.iter().any(|&p| p >= inputs.prompts.len()) || max_out.iter().any(|&m| m == 0 || m > MAX_NEW_TOKENS) {
                return Err(err(format!("workloads: {name} names a prompt outside the inputs or a cap outside 1..={MAX_NEW_TOKENS}")));
            }
            let owner = match w.get("owner") {
                Some(_) => ints("owner")?,
                None => prompts.iter().map(|&p| inputs.prompts[p].owner).collect(),
            };
            let arrive = match w.get("arrive") {
                Some(_) if serial => return Err(err(format!("workloads: {name} is serial and lists arrival steps"))),
                Some(_) => ints("arrive")?,
                None => vec![0; prompts.len()],
            };
            if owner.len() != prompts.len() || arrive.len() != prompts.len() || owner.iter().any(|&o| o >= WORLD) {
                return Err(err(format!("workloads: {name} lists {} owners and {} arrival steps for {} prompts (owners below {WORLD})",
                                       owner.len(), arrive.len(), prompts.len())));
            }
            let mut seen = prompts.clone();
            seen.sort_unstable();
            seen.dedup();
            if seen.len() != prompts.len() {
                return Err(err(format!("workloads: {name} names a prompt twice")));
            }
            for r in 0..WORLD {
                let n = owner.iter().filter(|&&o| o == r).count();
                if n > HARNESS_ROWS {
                    return Err(err(format!("workloads: {name} puts {n} prompts on rank {r}; the harness serves {HARNESS_ROWS}")));
                }
            }
            workloads.push(Workload { name, serial, prompts, max_out, owner, arrive, need_eager, need_graph });
        }
        if workloads.is_empty() {
            return Err(err("workloads: none"));
        }
        Ok(S5Workloads { prompts_sha256, workloads })
    }

    /// The workloads named in `only` (all when empty), in file order.
    pub fn select(&self, only: &[String]) -> Result<Vec<&Workload>> {
        let v: Vec<&Workload> = self.workloads.iter().filter(|w| only.is_empty() || only.contains(&w.name)).collect();
        if v.is_empty() || (!only.is_empty() && v.len() != only.len()) {
            return Err(err(format!("workloads: the selection {only:?} names {} workloads", v.len())));
        }
        Ok(v)
    }
}

// ------------------------------------------------------------------------------------------------ scheduler

/// One piece of an extend batch: `len` prompt tokens of request `req` (its index in the workload) from
/// position `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seq {
    pub req: usize,
    pub start: usize,
    pub len: usize,
}

/// A rank's batch of one step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Plan {
    Idle,
    Extend(Vec<Seq>),
    /// The requests decoded, in the running batch's order (lagging finished ones included).
    Decode(Vec<usize>),
}

impl Plan {
    /// The header the rank publishes: (mode, rows, decode rows, sequences).
    pub fn header(&self) -> (u64, usize, usize, usize) {
        match self {
            Plan::Idle => (MODE_IDLE, 0, 0, 0),
            Plan::Extend(s) => (MODE_EXTEND, s.iter().map(|x| x.len).sum(), 0, s.len()),
            Plan::Decode(r) => (MODE_DECODE, r.len(), r.len(), r.len()),
        }
    }
}

pub const MODE_IDLE: u64 = 0;
pub const MODE_EXTEND: u64 = 1;
pub const MODE_DECODE: u64 = 2;

/// How a request ended, and at which step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// A stop id sampled.
    Stop(usize),
    /// Its output cap reached.
    Length(usize),
}

/// One request of a rank's scheduler.
#[derive(Clone, Debug)]
pub struct SchedReq {
    pub prompt: usize,
    pub n: usize,
    pub max_out: usize,
    /// Prompt tokens prefilled so far.
    pub done: usize,
    /// Output tokens kept so far.
    pub out: usize,
    pub finish: Option<Finish>,
    /// The first page of its KV range.
    pub base_page: usize,
    /// The rank that serves it.
    pub owner: usize,
}

/// The scheduler of one rank over one workload: the waiting queue, the chunked request, the running batch.
#[derive(Clone, Debug)]
pub struct RankSched {
    pub rank: usize,
    pub reqs: Vec<SchedReq>,
    queue: VecDeque<usize>,
    chunked: Option<usize>,
    running: Vec<usize>,
    /// Pages handed out so far (page 0 is reserved).
    pub pages_used: usize,
}

impl RankSched {
    /// The rank's requests of `wl` (indices kept as the workload's), pages allocated in workload order.
    pub fn new(rank: usize, wl: &Workload, inputs: &S4Inputs) -> RankSched {
        let mut pages = 1usize;
        let reqs = wl
            .prompts
            .iter()
            .zip(&wl.max_out)
            .zip(&wl.owner)
            .map(|((&p, &m), &owner)| {
                let n = inputs.prompts[p].ids.len();
                let mine = owner == rank;
                let base_page = if mine { pages } else { 0 };
                if mine {
                    pages += (n + m).div_ceil(PAGE);
                }
                SchedReq { prompt: p, n, max_out: m, done: 0, out: 0, finish: None, base_page, owner }
            })
            .collect();
        RankSched { rank, reqs, queue: VecDeque::new(), chunked: None, running: Vec::new(), pages_used: pages }
    }

    /// Queues request `i` of the workload when this rank serves it.
    pub fn arrive(&mut self, i: usize) {
        if self.reqs[i].owner == self.rank {
            self.queue.push_back(i);
        }
    }

    /// True while the rank still has work (queued, chunked, or running requests not yet finished).
    pub fn busy(&self) -> bool {
        self.chunked.is_some() || !self.queue.is_empty() || self.running.iter().any(|&r| self.reqs[r].finish.is_none())
    }

    /// The batch of step `step`, committed (prefill progress is advanced; the caller runs it).
    pub fn next(&mut self, step: usize) -> Plan {
        if self.chunked.is_some() || !self.queue.is_empty() {
            let mut rem = CHUNK;
            let mut input_rem = MAX_PREFILL_TOKENS;
            let mut seqs = Vec::new();
            if let Some(c) = self.chunked {
                let r = &mut self.reqs[c];
                let left = r.n - r.done;
                let take = left.min(rem);
                seqs.push(Seq { req: c, start: r.done, len: take });
                r.done += take;
                rem = rem.saturating_sub(ceil_page(take));
                input_rem = input_rem.saturating_sub(ceil_page(take));
                if take < left {
                    return Plan::Extend(seqs);
                }
                self.chunked = None;
                self.running.push(c);
            }
            while rem > 0 && input_rem > 0 {
                let Some(&q) = self.queue.front() else { break };
                let n = self.reqs[q].n;
                if ceil_page(n) <= rem {
                    seqs.push(Seq { req: q, start: 0, len: n });
                    self.reqs[q].done = n;
                    rem -= ceil_page(n);
                    input_rem = input_rem.saturating_sub(ceil_page(n));
                    self.queue.pop_front();
                    self.running.push(q);
                } else {
                    let ext = rem / PAGE * PAGE;
                    if ext == 0 {
                        break;
                    }
                    seqs.push(Seq { req: q, start: 0, len: ext });
                    self.reqs[q].done = ext;
                    self.queue.pop_front();
                    self.chunked = Some(q);
                    break;
                }
            }
            return Plan::Extend(seqs);
        }
        // The running batch, filtered: a request that sampled a stop id at step t stays for step t + 1 only;
        // one that reached its cap leaves at once.
        let reqs = &self.reqs;
        self.running.retain(|&r| match reqs[r].finish {
            None => true,
            Some(Finish::Stop(t)) => step == t + 1,
            Some(Finish::Length(_)) => false,
        });
        if self.running.is_empty() {
            Plan::Idle
        } else {
            Plan::Decode(self.running.clone())
        }
    }

    /// Applies the tokens sampled at `step` (one per logits row of `plan`, in order); returns, per row,
    /// whether the token was kept. `stop` tells a stop id.
    pub fn apply(&mut self, step: usize, plan: &Plan, tokens: &[i64], stop: &dyn Fn(i64) -> bool) -> Result<Vec<bool>> {
        let rows: Vec<(usize, bool)> = match plan {
            Plan::Idle => Vec::new(),
            Plan::Extend(s) => s.iter().map(|x| (x.req, x.start + x.len == self.reqs[x.req].n)).collect(),
            Plan::Decode(r) => r.iter().map(|&x| (x, self.reqs[x].finish.is_none())).collect(),
        };
        if rows.len() != tokens.len() {
            return Err(err(format!("step {step}: {} tokens for {} logits rows", tokens.len(), rows.len())));
        }
        let mut kept = Vec::with_capacity(rows.len());
        for ((r, keep), &t) in rows.into_iter().zip(tokens) {
            if keep {
                let q = &mut self.reqs[r];
                q.out += 1;
                if stop(t) {
                    q.finish = Some(Finish::Stop(step));
                } else if q.out >= q.max_out {
                    q.finish = Some(Finish::Length(step));
                }
            }
            kept.push(keep);
        }
        Ok(kept)
    }
}

/// When the requests of a workload are queued: a serial workload's one at a time, each once every rank is
/// idle; a concurrent workload's at their arrival steps, the steps jumping to the next arrival when every
/// rank is idle before it.
#[derive(Clone, Debug)]
pub struct Arrivals {
    serial: bool,
    arrive: Vec<usize>,
    queued: Vec<bool>,
    next_serial: usize,
}

impl Arrivals {
    pub fn new(wl: &Workload) -> Arrivals {
        Arrivals { serial: wl.serial, arrive: wl.arrive.clone(), queued: vec![false; wl.prompts.len()], next_serial: 1 }
    }

    /// The requests due by `step` and not yet queued, in workload order (they are marked queued).
    pub fn due(&mut self, step: usize) -> Vec<usize> {
        let n = if self.serial { self.next_serial.min(self.queued.len()) } else { self.queued.len() };
        let mut out = Vec::new();
        for i in 0..n {
            if !self.queued[i] && (self.serial || self.arrive[i] <= step) {
                self.queued[i] = true;
                out.push(i);
            }
        }
        out
    }

    /// Every rank is idle at `step`: the step at which the next requests come, or None when all have come.
    pub fn on_idle(&mut self, step: usize) -> Option<usize> {
        if self.serial {
            if self.next_serial < self.queued.len() {
                self.next_serial += 1;
                return Some(step);
            }
            return None;
        }
        (0..self.queued.len()).filter(|&i| !self.queued[i]).map(|i| self.arrive[i]).min().map(|a| a.max(step))
    }
}

/// The plan of a workload with no stop id sampled (every request runs to its cap): the per-step headers of
/// every rank and each rank's extend batches. The extend batches do not depend on the tokens (prefill
/// comes first on a rank, and no rank decodes before its prefill is done), so the engine's must be these.
pub fn simulate(wl: &Workload, inputs: &S4Inputs) -> Result<Value> {
    let mut ranks: Vec<RankSched> = (0..WORLD).map(|r| RankSched::new(r, wl, inputs)).collect();
    let mut arrivals = Arrivals::new(wl);
    let mut steps = Vec::new();
    let mut extends: Vec<Vec<Value>> = vec![Vec::new(); WORLD];
    let mut step = 0usize;
    loop {
        for i in arrivals.due(step) {
            ranks.iter_mut().for_each(|s| s.arrive(i));
        }
        let plans: Vec<Plan> = ranks.iter_mut().map(|s| s.next(step)).collect();
        let heads: Vec<(u64, usize, usize, usize)> = plans.iter().map(Plan::header).collect();
        if heads.iter().all(|h| h.0 == MODE_IDLE) {
            if let Some(next) = arrivals.on_idle(step) {
                step = next;
                continue;
            }
            break;
        }
        let eager = heads.iter().any(|h| h.0 == MODE_EXTEND);
        let key = if eager { None } else { Some(graph_key(heads.iter().map(|h| h.2).max().unwrap_or(0))?) };
        for (r, p) in plans.iter().enumerate() {
            if let Plan::Extend(seqs) = p {
                extends[r].push(json!({"step": step, "seqs": seqs.iter().map(|s| json!([wl.prompts[s.req], s.start, s.len])).collect::<Vec<_>>()}));
            }
            let tokens: Vec<i64> = match p {
                Plan::Idle => Vec::new(),
                Plan::Extend(s) => vec![0; s.len()],
                Plan::Decode(x) => vec![0; x.len()],
            };
            ranks[r].apply(step, p, &tokens, &|_| false)?;
        }
        steps.push(json!({"step": step, "rows": heads.iter().map(|h| h.1).collect::<Vec<_>>(),
                          "modes": heads.iter().map(|h| h.0).collect::<Vec<_>>(), "graph_key": key}));
        step += 1;
        if step > 1_000_000 {
            return Err(err("the simulation does not end"));
        }
    }
    Ok(json!({"workload": wl.name, "steps": steps, "extends": extends,
              "pages_used": ranks.iter().map(|s| s.pages_used).collect::<Vec<_>>()}))
}

// ------------------------------------------------------------------------------------------- step exchange

const STEP_BYTES: usize = 4096;
const LANE_SLOTS: u64 = 4;
const LANE_WORDS: usize = 8;
const _: () = assert!(8 * WORLD * LANE_SLOTS as usize * LANE_WORDS <= STEP_BYTES);
/// The step block's file in the rendezvous directory.
pub const STEPS_FILE: &str = "s5-steps.bin";

unsafe extern "C" {
    fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

/// One rank's header of one exchange round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub workload: u64,
    pub step: u64,
    pub mode: u64,
    pub rows: u64,
    pub bs: u64,
    pub seqs: u64,
    /// The serving worker's count of `release` lines received (0 in the harness). Unlike the other fields
    /// the ranks may disagree on it.
    pub released: u64,
}

/// The shared step block: per rank a lane of `LANE_SLOTS` slots of `LANE_WORDS` u64 words
/// `[round, workload, step, mode, rows, bs, seqs, released]`. A rank writes round `s` into its slot
/// `s % LANE_SLOTS` (the fields, then the round number with release) and reads every lane's slot of that
/// round (acquire). No rank writes round `s + 1` before every rank has written round `s`, so none can be a
/// ring ahead of a reader; a reader that finds a newer round fails.
pub struct Exchange {
    base: *mut u8,
    round: u64,
    rank: usize,
    rdv: Rendezvous,
    deadline: Duration,
    pub longest_wait: Duration,
}

impl Exchange {
    /// Rank 0 creates the block (zeroed); every rank maps it after the barrier.
    pub fn open(rdv: &Rendezvous, deadline: Duration) -> Result<Exchange> {
        let path = rdv.dir().join(STEPS_FILE);
        if rdv.rank == 0 {
            let f = OpenOptions::new().read(true).write(true).create_new(true).open(&path).map_err(|e| err(format!("create {}: {e}", path.display())))?;
            f.set_len(STEP_BYTES as u64).map_err(|e| err(format!("size the step block: {e}")))?;
        }
        rdv.barrier("s5steps")?;
        let f = OpenOptions::new().read(true).write(true).open(&path).map_err(|e| err(format!("open {}: {e}", path.display())))?;
        use std::os::fd::AsRawFd;
        let p = unsafe { mmap(std::ptr::null_mut(), STEP_BYTES, 3, 1, f.as_raw_fd(), 0) };
        if p as isize == -1 || p.is_null() {
            return Err(err(format!("mmap the step block: {}", std::io::Error::last_os_error())));
        }
        Ok(Exchange { base: p as *mut u8, round: 0, rank: rdv.rank, rdv: rdv.clone(), deadline, longest_wait: Duration::ZERO })
    }

    fn word(&self, rank: usize, slot: u64, w: usize) -> &AtomicU64 {
        let i = (rank * LANE_SLOTS as usize + slot as usize) * LANE_WORDS + w;
        // The mapping is page aligned and STEP_BYTES long; AtomicU64 has the layout of u64.
        unsafe { &*(self.base.add(8 * i) as *const AtomicU64) }
    }

    /// Publishes this rank's header and returns every rank's, in rank order.
    pub fn exchange(&mut self, h: Header) -> Result<Vec<Header>> {
        let round = self.round + 1;
        let slot = round % LANE_SLOTS;
        let fields = [h.workload, h.step, h.mode, h.rows, h.bs, h.seqs, h.released];
        for (i, &x) in fields.iter().enumerate() {
            self.word(self.rank, slot, 1 + i).store(x, Ordering::Relaxed);
        }
        self.word(self.rank, slot, 0).store(round, Ordering::Release);
        let start = Instant::now();
        let mut out = Vec::with_capacity(WORLD);
        for r in 0..WORLD {
            let mut spins = 0u64;
            loop {
                let s = self.word(r, slot, 0).load(Ordering::Acquire);
                if s > round {
                    return Err(err(format!("rank {r} is at round {s}, ahead of this rank's {round}")));
                }
                if s == round {
                    break;
                }
                spins += 1;
                if spins < 20_000 {
                    std::hint::spin_loop();
                } else if spins.is_multiple_of(256) {
                    let gone = self.rdv.aborted();
                    if !gone.is_empty() {
                        return Err(err(format!("waiting for round {round}: rank(s) {gone:?} aborted")));
                    }
                    if start.elapsed() > self.deadline {
                        return Err(err(format!("round {round} of rank {r} not published after {:?}", self.deadline)));
                    }
                    std::thread::sleep(Duration::from_micros(50));
                } else {
                    std::thread::yield_now();
                }
            }
            let w = |i: usize| self.word(r, slot, 1 + i).load(Ordering::Relaxed);
            out.push(Header { workload: w(0), step: w(1), mode: w(2), rows: w(3), bs: w(4), seqs: w(5), released: w(6) });
        }
        self.longest_wait = self.longest_wait.max(start.elapsed());
        self.round = round;
        if out.iter().any(|x| (x.workload, x.step) != (h.workload, h.step)) {
            return Err(err(format!("round {round}: the ranks disagree on the workload or step: {out:?}")));
        }
        Ok(out)
    }

    pub fn rounds(&self) -> u64 {
        self.round
    }

    pub fn rank(&self) -> usize {
        self.rank
    }
}

impl Drop for Exchange {
    fn drop(&mut self) {
        unsafe { munmap(self.base as *mut std::ffi::c_void, STEP_BYTES) };
    }
}

// ------------------------------------------------------------------------------------------------- device

/// The device inputs of one batched attention call (extend or decode).
#[derive(Clone, Copy, Debug)]
pub(super) struct AttnIn {
    pub(super) batch: usize,
    pub(super) max_q: usize,
    pub(super) pos: DevPtr,
    pub(super) slots: DevPtr,
    pub(super) cu: DevPtr,
    pub(super) seqused: DevPtr,
    pub(super) table: DevPtr,
    pub(super) width: usize,
    /// The sliding-window layers' own (slots, page table) when their pool is placed apart from the
    /// full-attention pool; None: both pools use `slots` and `table`.
    pub(super) swa: Option<(DevPtr, DevPtr)>,
    /// The competitor's TARGET_VERIFY preparation: one fused `bf16_rope_scale_store` call in place of the
    /// RoPE, the value scale, the KV store and the query copy.
    pub(super) fused: bool,
}

/// The host side of a batch's attention inputs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostMeta {
    pub positions: Vec<i64>,
    pub slots: Vec<i64>,
    pub cu: Vec<i32>,
    pub seqused: Vec<i32>,
    /// Row-major `[batch, width]`.
    pub table: Vec<i32>,
    pub width: usize,
    pub max_q: usize,
    /// The sliding-window pool's own (slots, row-major page table of the same width), when placed apart.
    pub swa: Option<(Vec<i64>, Vec<i32>)>,
}

/// The attention inputs of a batch of `(base page, first position, rows)` pieces, the page table `width`
/// wide (0: as wide as the longest request needs, the backend's eager tables).
pub fn host_meta(pieces: &[(usize, usize, usize)], width: usize) -> Result<HostMeta> {
    let mut m = HostMeta { cu: vec![0], ..HostMeta::default() };
    let longest = pieces.iter().map(|&(_, s, n)| s + n).max().unwrap_or(0);
    m.width = if width == 0 { longest.div_ceil(PAGE).max(1) } else { width };
    for &(base, start, n) in pieces {
        if n == 0 {
            return Err(err("an empty piece"));
        }
        let used = start + n;
        if used.div_ceil(PAGE) > m.width {
            return Err(err(format!("{used} keys do not fit a page-table row of {} pages", m.width)));
        }
        m.positions.extend((start..used).map(|p| p as i64));
        m.slots.extend((start..used).map(|p| (base * PAGE + p) as i64));
        m.cu.push(m.cu.last().copied().unwrap_or(0) + n as i32);
        m.seqused.push(used as i32);
        let mut row = vec![0i32; m.width];
        for (i, t) in row.iter_mut().take(used.div_ceil(PAGE)).enumerate() {
            *t = (base + i) as i32;
        }
        m.table.extend(row);
        m.max_q = m.max_q.max(n);
    }
    Ok(m)
}

/// The KV pages of a rank's requests when the pools are placed apart, page by page (the serving worker).
pub trait Placement {
    /// The pages of `req` by logical page in the (full-attention, sliding-window) pool; 0 in the second is
    /// a page the window cannot read any more.
    fn pages(&self, req: usize) -> (&[usize], &[usize]);
}

/// No request has a page (padded rows only).
struct Unplaced;

impl Placement for Unplaced {
    fn pages(&self, _req: usize) -> (&[usize], &[usize]) {
        (&[], &[])
    }
}

/// One pool's (slots, row-major page table of `width`) of `(request, first position, rows)` pieces.
fn paged<'p>(pieces: &[(usize, usize, usize)], width: usize, pages: impl Fn(usize) -> &'p [usize], pool: &str) -> Result<(Vec<i64>, Vec<i32>)> {
    let (mut slots, mut table) = (Vec::new(), Vec::with_capacity(pieces.len() * width));
    for &(req, start, n) in pieces {
        let own = pages(req);
        for p in start..start + n {
            match own.get(p / PAGE) {
                Some(&page) if page != 0 => slots.push((page * PAGE + p % PAGE) as i64),
                _ => return Err(err(format!("position {p} of request {req} has no {pool} page"))),
            }
        }
        let at = table.len();
        table.resize(at + width, 0);
        for (t, &page) in table[at..].iter_mut().zip(own.iter().take((start + n).div_ceil(PAGE))) {
            *t = page as i32;
        }
    }
    Ok((slots, table))
}

/// [`host_meta`] of `(request, first position, rows)` pieces placed by `place`.
pub fn host_meta_paged(pieces: &[(usize, usize, usize)], width: usize, place: &dyn Placement) -> Result<HostMeta> {
    let mut m = host_meta(&pieces.iter().map(|&(_, s, n)| (0, s, n)).collect::<Vec<_>>(), width)?;
    (m.slots, m.table) = paged(pieces, m.width, |r| place.pages(r).0, "full-attention")?;
    m.swa = Some(paged(pieces, m.width, |r| place.pages(r).1, "sliding-window")?);
    Ok(m)
}

/// Decode settings of a rank.
#[derive(Clone, Debug)]
pub struct S5Config {
    /// The cuBLAS paths logged without capture: the prefill shapes, the eager decode shapes, the graphs'
    /// warm-up shapes.
    pub arms_eager: Arms,
    /// The cuBLAS paths logged under capture: gate at 8 x key, lm_head at key.
    pub arms_graph: Arms,
    /// Download every sampled logits row and count its non-finite values. Without it the non-finite rows are
    /// counted from what the greedy sampler, which takes every row, returns ([`nonfinite_rows`]).
    pub check_logits: bool,
    /// The sliding-window pool is placed apart from the full-attention pool (the serving worker); false:
    /// both pools use each request's base page (the harness).
    pub swa_apart: bool,
    /// Run the padded-row control replays of the decode graphs (they compare the graphs' dumps).
    pub graph_controls: bool,
    /// The decode graphs copy every layer's inputs and MoE tensors to their dump buffers (the harness);
    /// false: the logits alone (the service).
    pub graph_dump: bool,
    /// The most rows a rank decodes at once: graph slots (and their dump buffers) exist for the keys up to
    /// the one that holds this many rows.
    pub max_rows: usize,
}

/// The static inputs of the decode graphs (`MAX_ROWS` rows; graph key k reads the first k).
#[derive(Clone, Copy, Debug)]
struct GraphBufs {
    emb: DevPtr,
    pos: DevPtr,
    slots: DevPtr,
    seqused: DevPtr,
    cu: DevPtr,
    table: DevPtr,
    /// The sliding-window pool's slots and page table (read by the graphs only when it is placed apart).
    swa_slots: DevPtr,
    swa_table: DevPtr,
}

/// A decode graph of one key.
struct Graph {
    rec: Recorder,
    captured: bool,
    replays: usize,
    controls: Vec<Value>,
    capture: Value,
}

/// One row the graph step feeds: a request's token at its position, or a padded row.
#[derive(Clone, Copy, Debug)]
pub(super) struct Row {
    pub(super) token: i64,
    pub(super) position: usize,
    pub(super) base_page: usize,
    pub(super) real: bool,
    /// The request (whose pages [`Placement`] gives when the pools are placed apart).
    pub(super) req: usize,
}

/// Bytes of the dump buffer of graph key `k`: the logits and, with `dump`, the oracle sites and the traces of
/// every MoE layer.
fn dump_capacity(last_layer: usize, k: usize, dump: bool) -> usize {
    if !dump {
        return k * VOCAB * 2 + 256;
    }
    let site = k * HIDDEN * 2 + 256;
    let sites = 7 + 4 * last_layer + 3;
    let trace: usize = TRACE_OPS.iter().map(|(_, kind, c)| WORLD * k * c * kind.size() + 256).sum::<usize>() + site;
    sites * site + k * VOCAB * 2 + 256 + last_layer * trace
}

/// What one rank produced over one workload.
pub struct WorkloadOut {
    pub report: Value,
    /// The rank's requests: (workload index, prompt index, outputs, finish).
    pub outputs: Vec<(usize, usize, PromptOut, Option<Finish>)>,
}

/// One rank of the S5 run: the S2 rank (weights, per-layer pools) plus the decode graphs.
pub struct S5Rank<'a, D: Device + Comm> {
    pub s2: S2Rank<'a, D>,
    pub cfg: S5Config,
    bufs: GraphBufs,
    graphs: BTreeMap<usize, Graph>,
    pub kv_bytes: usize,
    /// Calls counted over the run: (class, count).
    pub counts: BTreeMap<String, usize>,
    /// The largest gathered row count seen.
    pub max_gathered: usize,
    /// The cuBLAS calls made: (arm, op, M), the arm "eager" or "graph".
    pub blas_used: BTreeSet<(String, String, usize)>,
    /// The rows of the next step's logits the row sampler takes over (set by the serving loop before the
    /// step, taken by the step's sampler), and the sampler's decisions for them once the step ran.
    pub row_requests: Vec<crate::mimo::sampler::RowRequest>,
    pub row_decisions: Vec<crate::mimo::sampler::RowDecision>,
    /// Where a step's wall time goes (off unless the worker asks).
    pub clock: StepClock,
    /// The MTP verify path ([`S5Rank::verify_setup`]), None until set up.
    verify: Option<Box<verify::VerifyState>>,
    /// The serving worker's MTP path ([`S5Rank::mtp_setup`]), None until set up.
    mtp: Option<Box<mtp_serve::MtpServe>>,
}

/// The wall time of a step's parts, in the order they end. Off, it does nothing.
#[derive(Clone, Debug, Default)]
pub struct StepClock {
    last: Option<std::time::Instant>,
    parts: Vec<(&'static str, f64)>,
}

impl StepClock {
    /// Starts a step.
    pub fn start(&mut self) {
        self.last = Some(std::time::Instant::now());
        self.parts.clear();
    }

    pub fn on(&self) -> bool {
        self.last.is_some()
    }

    /// Ends the part `name` here: the time since the part before it ended is its own.
    pub fn lap(&mut self, name: &'static str) {
        if let Some(t) = self.last {
            let now = std::time::Instant::now();
            let ms = (now - t).as_secs_f64() * 1000.0;
            match self.parts.iter_mut().find(|(n, _)| *n == name) {
                Some((_, sum)) => *sum += ms,
                None => self.parts.push((name, ms)),
            }
            self.last = Some(now);
        }
    }

    /// The step's parts in milliseconds; the clock stops.
    pub fn finish(&mut self) -> serde_json::Map<String, Value> {
        self.last = None;
        self.parts.drain(..).map(|(n, ms)| (n.to_string(), json!((ms * 1000.0).round() / 1000.0))).collect()
    }
}

/// The rows of a greedy sampler's result whose logits are not all finite. The sampler takes the log-softmax of
/// every row whether or not the request asked for logprobs, and the chosen token's value is NaN exactly when
/// the row holds a NaN or a +inf, or nothing but -inf: each makes the row's sum of exponentials NaN.
pub fn nonfinite_rows(rows: &[Sampled]) -> usize {
    rows.iter().filter(|s| !f32::from_bits(s.chosen_bits).is_finite()).count()
}

/// The KV pool an attention call stores into and reads, with the layer kind's RoPE table and sink.
#[derive(Clone, Copy, Debug)]
pub(super) struct AttnPool {
    pub(super) k: DevPtr,
    pub(super) v: DevPtr,
    pub(super) pages: usize,
    /// The sliding-window layers' sink bias (bf16 `[64]`); None on full attention.
    pub(super) sink: Option<DevPtr>,
    pub(super) rope: DevPtr,
    pub(super) rope_rows: usize,
}

/// One attention call of a layer of `shape` over a batch: RoPE (the pool's table), `v * 0.707`, the KV store
/// into `pool` at `slots`, `q.contiguous()` (or, with `a.fused`, the one fused call that does all four, as the
/// competitor's TARGET_VERIFY forward), FA4 over `a.batch` requests reading `pool` through `table` (+
/// combine). Returns the output `[rows, 64 * 128]` and the call's count label.
pub(super) fn attention_on<D: Device>(l0: &mut DeviceLayer0<'_, D>, qkv: &DeviceAct, a: &AttnIn, shape: &AttnShape, pool: AttnPool, slots: DevPtr, table: DevPtr) -> Result<(DeviceAct, String)> {
    let swa = shape.window_keys.is_some();
    let kv_heads = shape.kv_heads;
    let pitch = shape.qkv_rows();
    let t = qkv.rows;
    if qkv.cols != pitch || t == 0 {
        return Err(err("qkv columns or rows"));
    }
    if swa != pool.sink.is_some() {
        return Err(err("a sliding-window call needs its sink and only it"));
    }
    let (store, plan) = if swa {
        let p = plan_sliding_window(a.batch as i64, a.max_q as i64, pool.pages as i64).ok_or_else(|| err("no sliding-window plan"))?;
        (Entry::KvStoreSwa, p)
    } else {
        (Entry::KvStore, plan_full_attention(a.batch as i64, a.max_q as i64, pool.pages as i64))
    };
    let q = l0.act(t, Q_HEADS * QK_DIM)?;
    if a.fused {
        let args = rope_scale_store_args(qkv.ptr, t, kv_heads, q.ptr, pool.k, pool.v, pool.pages * PAGE, pool.rope, pool.rope_rows, a.pos, slots);
        l0.call("rope_scale_store", Entry::RopeScaleStore, args)?;
    } else {
        l0.call("rope", Entry::Rope, rope_args(a.pos, qkv.ptr, t, kv_heads, pool.rope, pool.rope_rows))?;
        let v_off = ((Q_HEADS * QK_DIM + kv_heads * QK_DIM) * 2) as u64;
        let v = l0.act(t, kv_heads * V_DIM)?;
        l0.launches.push(Launch { op: "v_scale", detail: "mimo26f_v_scale".into() });
        l0.dev.v_scale(qkv.ptr + v_off, pitch, v.ptr, t, kv_heads * V_DIM)?;
        l0.call("kv_store", store, kv_store_args(qkv.ptr, t, kv_heads, v.ptr, pool.k, pool.v, pool.pages * PAGE, slots))?;
        l0.dev.copy_2d(q.ptr, Q_HEADS * QK_DIM * 2, qkv.ptr, pitch * 2, Q_HEADS * QK_DIM * 2, t)?;
        l0.launches.push(Launch { op: "q_contiguous", detail: "copy".into() });
    }
    let out = l0.act(t, Q_HEADS * V_DIM)?;
    let lse = l0.dev.alloc(Q_HEADS * t * 4)?;
    let splits = plan.splits as usize;
    let (o_part, lse_part) = if splits > 1 {
        (l0.dev.alloc(splits * t * Q_HEADS * V_DIM * 4)?, l0.dev.alloc(splits * Q_HEADS * t * 4)?)
    } else {
        (out.ptr, lse)
    };
    let call = Fa4Call {
        batch: a.batch,
        q: q.ptr,
        k_cache: pool.k,
        v_cache: pool.v,
        pool_pages: pool.pages,
        kv_heads,
        rows: t,
        cu_seqlens_q: a.cu,
        seqused_k: a.seqused,
        page_table: table,
        page_table_width: a.width,
        out: o_part,
        lse: lse_part,
        splits,
        window: swa.then_some(l0.cfg.swa_window()),
        sink: pool.sink,
    };
    l0.call("attention", Entry::Fa4Fwd(plan.fwd), fa4_fwd_args(&call))?;
    if let Some(c) = plan.combine {
        l0.call("attention_combine", Entry::Fa4Combine(c), fa4_combine_args(&call, out.ptr, lse))?;
    }
    let fused = if a.fused { " fused" } else { "" };
    let label = format!("fa4 {} {} b{} q{} s{}{fused}", if swa { "swa" } else { "ga" }, &plan.fwd.file()[..8], a.batch, a.max_q, splits);
    Ok((out, label))
}

impl<'a, D: Device + Comm> S5Rank<'a, D> {
    /// Gives every layer its own KV pool and allocates the static decode buffers and one dump buffer per
    /// graph key (before the weights).
    pub fn new(mut s2: S2Rank<'a, D>, cfg: S5Config) -> Result<Self> {
        if cfg.graph_controls && !cfg.graph_dump {
            return Err(err("the graphs' control replays compare their dumps"));
        }
        let kv_bytes = s2.own_kv_pools()?;
        let last = s2.cfg.last_layer;
        let dev = &mut s2.l0.dev;
        let bufs = GraphBufs {
            emb: dev.alloc(MAX_ROWS * HIDDEN * 2)?,
            pos: dev.alloc(MAX_ROWS * 8)?,
            slots: dev.alloc(MAX_ROWS * 8)?,
            seqused: dev.alloc(MAX_ROWS * 4)?,
            cu: dev.alloc((MAX_ROWS + 1) * 4)?,
            table: dev.alloc(MAX_ROWS * DECODE_PAGE_TABLE_WIDTH * 4)?,
            swa_slots: dev.alloc(MAX_ROWS * 8)?,
            swa_table: dev.alloc(MAX_ROWS * DECODE_PAGE_TABLE_WIDTH * 4)?,
        };
        let cu: Vec<u8> = (0..=MAX_ROWS as i32).flat_map(|x| x.to_le_bytes()).collect();
        dev.upload(bufs.cu, &cu)?;
        let top = graph_key(cfg.max_rows.min(MAX_ROWS))?;
        let mut graphs = BTreeMap::new();
        for k in GRAPH_KEYS.into_iter().filter(|&k| k <= top) {
            let capacity = dump_capacity(last, k, cfg.graph_dump);
            let base = dev.alloc(capacity)?;
            graphs.insert(k, Graph { rec: Recorder::new(base, capacity), captured: false, replays: 0, controls: Vec::new(), capture: Value::Null });
        }
        Ok(Self {
            s2,
            cfg,
            bufs,
            graphs,
            kv_bytes,
            counts: BTreeMap::new(),
            max_gathered: 0,
            blas_used: BTreeSet::new(),
            row_requests: Vec::new(),
            row_decisions: Vec::new(),
            clock: StepClock::default(),
            verify: None,
            mtp: None,
        })
    }

    /// Notes the cuBLAS calls of the launches made since the last drain under `arm`, then drops the
    /// launch and cuBLAS records.
    pub(super) fn drain(&mut self, arm: &str) {
        for l in &self.s2.l0.launches {
            if super::s2::BLAS_OPS.contains(&l.op) && l.detail.starts_with("cublas ") {
                if let Some(m) = l.detail.rsplit(' ').next().and_then(|m| m.parse::<usize>().ok()) {
                    self.blas_used.insert((arm.to_string(), l.op.to_string(), m));
                }
            }
        }
        self.s2.l0.launches.clear();
        self.s2.l0.blas.clear();
    }

    /// The cuBLAS calls made, `{"eager": {"gate": [M, ..], ..}, "graph": {..}}`.
    pub fn blas_used_json(&self) -> Value {
        let mut out = json!({"eager": {}, "graph": {}});
        for (arm, op, m) in &self.blas_used {
            let list = out[arm.as_str()].as_object_mut().expect("object").entry(op.clone()).or_insert_with(|| json!([]));
            list.as_array_mut().expect("array").push(json!(m));
        }
        out
    }

    /// The KV pools the prefix cache's host tier copies pages of ([`super::host_tier::HostRegions`]): every layer's
    /// own pool and, with the MTP path, every draft head's (indexed by the sliding-window pages).
    pub fn host_regions(&self) -> Result<super::host_tier::HostRegions> {
        let heads = match self.mtp.as_deref() {
            Some(m) => (0..super::mtp::MTP_HEADS).map(|k| m.heads.pool(k)).collect::<Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        super::host_tier::HostRegions::new(&self.s2.layer_kv, self.s2.l0.cfg.pool_pages, self.s2.cfg.swa_pool_pages, &heads).map_err(err)
    }

    fn count(&mut self, class: &str) {
        *self.counts.entry(class.into()).or_default() += 1;
    }

    fn upload_meta(&mut self, m: &HostMeta) -> Result<AttnIn> {
        let l0 = &mut self.s2.l0;
        Ok(AttnIn {
            batch: m.seqused.len(),
            max_q: m.max_q,
            pos: l0.upload_i64(&m.positions)?,
            slots: l0.upload_i64(&m.slots)?,
            cu: l0.upload_i32(&m.cu)?,
            seqused: l0.upload_i32(&m.seqused)?,
            table: l0.upload_i32(&m.table)?,
            width: m.width,
            swa: match &m.swa {
                Some((slots, table)) => Some((l0.upload_i64(slots)?, l0.upload_i32(table)?)),
                None => None,
            },
            fused: false,
        })
    }

    fn record(&mut self, rec: &mut Option<&mut Recorder>, site: &str, slot: &str, kind: RecKind, ptr: DevPtr, rows: usize, cols: usize) -> Result<()> {
        if let Some(r) = rec.as_mut() {
            let off = r.place(site, slot, kind, rows, cols)?;
            let w = cols * kind.size();
            self.s2.l0.dev.copy_2d(r.base + off as u64, w, ptr, w, w, rows)?;
        }
        Ok(())
    }

    fn record_act(&mut self, rec: &mut Option<&mut Recorder>, site: &str, slot: &str, x: &DeviceAct) -> Result<()> {
        self.record(rec, site, slot, RecKind::Bf16, x.ptr, x.rows, x.cols)
    }

    fn record_trace(&mut self, rec: &mut Option<&mut Recorder>, l: usize, t: &MoeTrace) -> Result<()> {
        let site = format!("trace.{l}");
        let ptrs = [t.gathered, t.scores, t.ids, t.weights, t.q, t.sf, t.out];
        for ((slot, kind, cols), ptr) in TRACE_OPS.into_iter().zip(ptrs) {
            self.record(rec, &site, slot, kind, ptr, t.m, cols)?;
        }
        Ok(())
    }

    /// The attention of layer `l` over a batch: RoPE (the layer's table), `v * 0.707`, the KV store into the
    /// layer's pool, `q.contiguous()`, FA4 over `a.batch` requests (+ combine).
    fn attention(&mut self, l: usize, qkv: &DeviceAct, a: &AttnIn) -> Result<DeviceAct> {
        let shape = AttnShape::of_layer(l);
        let swa = shape.window_keys.is_some();
        let (k, v) = *self.s2.layer_kv.get(l).ok_or_else(|| err("the per-layer KV pools are missing"))?;
        let pool = if swa {
            let sink = self.s2.layers[l - 1].sink.ok_or_else(|| err("a sliding-window layer without its sink"))?;
            AttnPool { k, v, pages: self.s2.cfg.swa_pool_pages, sink: Some(sink), rope: self.s2.swa_rope, rope_rows: self.s2.swa_rope_rows }
        } else {
            AttnPool { k, v, pages: self.s2.l0.cfg.pool_pages, sink: None, rope: self.s2.l0.rope, rope_rows: self.s2.l0.rope_rows }
        };
        let (slots, table) = if swa { a.swa.unwrap_or((a.slots, a.table)) } else { (a.slots, a.table) };
        let (out, label) = attention_on(&mut self.s2.l0, qkv, a, &shape, pool, slots, table)?;
        *self.counts.entry(label).or_default() += 1;
        Ok(out)
    }

    fn oproj_path(&self, rows: usize) -> Result<BlasPath> {
        if rows <= 16 {
            Ok(BlasPath::GemmEx)
        } else {
            self.s2.cfg.arms.get("o_proj", rows)
        }
    }

    /// Every layer of one forward with the cuBLAS paths currently in `s2.cfg.arms`: this rank's rows (`own`:
    /// the embedding rows and the attention inputs; None on a rank with no rows) and every rank's MoE part
    /// over `sizes`. Returns the rank's rows after the final norm.
    fn layers(&mut self, own: Option<(DeviceAct, AttnIn)>, sizes: &[usize; WORLD], mut rec: Option<&mut Recorder>) -> Result<Option<DeviceAct>> {
        if self.s2.layers.len() != self.s2.cfg.last_layer || self.s2.lm_head == 0 {
            return Err(err("weights not loaded"));
        }
        let me = self.s2.cfg.rank;
        let n: usize = sizes.iter().sum();
        self.max_gathered = self.max_gathered.max(n);
        let algo = super::backend::custom_all_reduce_algo(n * HIDDEN * 2);
        if algo.is_none() {
            *self.counts.entry("nccl_all_reduce".into()).or_default() += self.s2.cfg.last_layer;
        }
        // Per gathered row count, the gather's algorithm and the fused MoE tactic (the judge checks both
        // against the competitor's choice for that size).
        *self.counts.entry(format!("gather {n} {}", algo.unwrap_or("nccl_all_reduce"))).or_default() += 1;
        let tactic = moe_tactic(n)?;
        *self.counts.entry(format!("moe {n} {} {}", tactic[0], tactic[1])).or_default() += 1;
        let mut notes = Vec::new();
        let mut state = None;
        let mut attn_in = None;
        let mark = self.s2.l0.dev.alloc_mark();
        if let Some((emb, a)) = own {
            if emb.rows != sizes[me] {
                return Err(err("the rank's rows disagree with the forward's sizes"));
            }
            self.record_act(&mut rec, "attn_in.0", "x", &emb)?;
            let normed = self.s2.l0.rmsnorm(&emb, Norm::Input)?;
            let qkv_w = self.s2.l0.qkv;
            let qkv = self.s2.l0.fp8_linear_on(&normed, qkv_w)?;
            let attn = self.attention(0, &qkv, &a)?;
            let (o_w, path) = (self.s2.l0.o_proj, self.oproj_path(emb.rows)?);
            let x = self.s2.l0.oproj_on(&attn, o_w, path)?;
            let residual = self.s2.l0.copy(&emb)?;
            self.record_act(&mut rec, "ffn_in.0", "x", &x)?;
            self.record_act(&mut rec, "ffn_in.0", "residual", &residual)?;
            let post = self.s2.l0.post_ln;
            self.s2.l0.fused_add_rmsnorm_on(&x, &residual, post)?;
            self.record_act(&mut rec, "mlp0", "in", &x)?;
            let (gate_up, down) = (self.s2.l0.gate_up, self.s2.l0.down);
            let gu = self.s2.l0.fp8_linear_on(&x, gate_up)?;
            let act = self.s2.l0.silu_and_mul(&gu)?;
            let out = self.s2.l0.fp8_linear_on(&act, down)?;
            self.record_act(&mut rec, "mlp0", "out", &out)?;
            self.record_act(&mut rec, "attn_in.1", "x", &out)?;
            self.record_act(&mut rec, "attn_in.1", "residual", &residual)?;
            state = Some((out, residual));
            attn_in = Some(a);
        }
        for l in 1..=self.s2.cfg.last_layer {
            let mut moe_in = None;
            if let (Some((x, residual)), Some(a)) = (state.take(), attn_in.as_ref()) {
                if l >= 2 {
                    self.record_act(&mut rec, &format!("attn_in.{l}"), "x", &x)?;
                    self.record_act(&mut rec, &format!("attn_in.{l}"), "residual", &residual)?;
                }
                let lw = &self.s2.layers[l - 1];
                let (input_ln, post_ln, qkv_w, o_w) = (lw.input_ln, lw.post_ln, lw.qkv, lw.o_proj);
                self.s2.l0.fused_add_rmsnorm_on(&x, &residual, input_ln)?;
                let qkv = self.s2.l0.fp8_linear_on(&x, qkv_w)?;
                let attn = self.attention(l, &qkv, a)?;
                let path = self.oproj_path(x.rows)?;
                let o = self.s2.l0.oproj_on(&attn, o_w, path)?;
                self.record_act(&mut rec, &format!("ffn_in.{l}"), "x", &o)?;
                self.record_act(&mut rec, &format!("ffn_in.{l}"), "residual", &residual)?;
                self.s2.l0.fused_add_rmsnorm_on(&o, &residual, post_ln)?;
                moe_in = Some((o, residual));
            }
            let (combined, trace) = self.s2.moe(l, moe_in.as_ref().map(|(o, _)| o), sizes, &mut notes)?;
            self.record_trace(&mut rec, l, &trace)?;
            if let Some((_, residual)) = moe_in {
                state = Some((combined.ok_or_else(|| err(format!("rank {me} received no combined rows")))?, residual));
            }
            // The next layer reads its input rows and the residual; everything else of this forward is done with.
            let keep: Vec<DevPtr> = state.iter().flat_map(|(x, residual)| [x.ptr, residual.ptr]).collect();
            self.s2.l0.dev.recycle(mark, &keep)?;
        }
        let Some((x, residual)) = state else { return Ok(None) };
        self.record_act(&mut rec, "final", "x", &x)?;
        self.record_act(&mut rec, "final", "residual", &residual)?;
        let final_ln = self.s2.final_ln;
        self.s2.l0.fused_add_rmsnorm_on(&x, &residual, final_ln)?;
        self.record_act(&mut rec, "final", "out", &x)?;
        Ok(Some(x))
    }

    /// The LM head over `rows` contiguous rows at `x` (bf16 `[rows, VOCAB]`, new memory).
    fn lm_head(&mut self, x: DevPtr, rows: usize) -> Result<DevPtr> {
        let path = self.s2.cfg.arms.get("lm_head", rows)?;
        let lm_head = self.s2.lm_head;
        self.s2.l0.blas_linear("lm_head", x, rows, HIDDEN, lm_head, VOCAB, path, BlasOut::Bf16)
    }

    /// With the clock on: ends the launches' part, waits for them and ends the wait's.
    fn lap_gpu(&mut self) -> Result<()> {
        if self.clock.on() {
            self.clock.lap("launch");
            self.s2.l0.dev.sync()?;
            self.clock.lap("gpu");
        }
        Ok(())
    }

    /// The sampler on the first `rows` logits rows at `logits`, with the non-finite count when checked. The
    /// greedy sampler takes every row; then the row sampler takes [`S5Rank::row_requests`] (its decisions go
    /// to [`S5Rank::row_decisions`], the caller puts them in place of the greedy rows).
    fn sample(&mut self, logits: DevPtr, rows: usize) -> Result<(Vec<Sampled>, usize)> {
        self.lap_gpu()?;
        let s = self.s2.l0.dev.sample_greedy_rows(logits, rows, VOCAB)?;
        if s.len() != rows || s.iter().any(|x| x.top.len() != TOP_LOGPROBS) {
            return Err(err("the sampler returned the wrong number of rows or top logprobs"));
        }
        let requests = std::mem::take(&mut self.row_requests);
        if !requests.is_empty() {
            let d = self.s2.l0.dev.sample_rows(logits, rows, &requests)?;
            if d.len() != requests.len() {
                return Err(err("the row sampler returned the wrong number of decisions"));
            }
            self.row_decisions = d;
        }
        self.clock.lap("sample");
        let mut bad = nonfinite_rows(&s);
        if self.cfg.check_logits {
            let mut bytes = vec![0u8; rows * VOCAB * 2];
            self.s2.l0.dev.download(logits, &mut bytes)?;
            bad = bytes.chunks_exact(2).filter(|c| (u16::from_le_bytes([c[0], c[1]]) & 0x7f80) == 0x7f80).count();
        }
        self.clock.lap("check");
        Ok((s, bad))
    }

    fn with_arms<T>(&mut self, arms: &Arms, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let saved = std::mem::replace(&mut self.s2.cfg.arms, arms.clone());
        let r = f(self);
        self.s2.cfg.arms = saved;
        r
    }

    /// An eager step of a rank that extends `pieces` (`(ids, base page, first position)` per sequence).
    pub(super) fn extend_step(&mut self, ids: &[i64], meta: &HostMeta, sizes: &[usize; WORLD]) -> Result<(Vec<Sampled>, usize)> {
        let arms = self.cfg.arms_eager.clone();
        self.with_arms(&arms, |me| {
            let a = me.upload_meta(meta)?;
            me.clock.lap("inputs");
            let emb = me.s2.l0.embed(ids)?;
            me.clock.lap("embed");
            let x = me.layers(Some((emb, a)), sizes, None)?.ok_or_else(|| err("an extending rank without rows"))?;
            // Every row's hidden state goes to the draft heads (with the MTP path).
            me.mtp_stage(None, x.ptr, x.rows)?;
            // One row per sequence: `hidden_states[last_index]`, a new contiguous tensor.
            let nseq = meta.seqused.len();
            let last = me.s2.l0.act(nseq, HIDDEN)?;
            for (i, w) in meta.cu.windows(2).enumerate() {
                let row = (w[1] - 1) as usize;
                me.s2.l0.dev.copy_2d(last.ptr + (i * HIDDEN * 2) as u64, HIDDEN * 2, x.ptr + (row * HIDDEN * 2) as u64, HIDDEN * 2, HIDDEN * 2, 1)?;
            }
            let logits = me.lm_head(last.ptr, nseq)?;
            me.count(&format!("extend b{nseq}"));
            me.sample(logits, nseq)
        })
    }

    /// An eager step of a rank that decodes `rows` while another rank extends.
    pub(super) fn eager_decode_step(&mut self, rows: &[Row], sizes: &[usize; WORLD], place: Option<&dyn Placement>) -> Result<(Vec<Sampled>, usize)> {
        let meta = match (self.cfg.swa_apart, place) {
            (false, _) => host_meta(&rows.iter().map(|r| (r.base_page, r.position, 1)).collect::<Vec<_>>(), 0)?,
            (true, Some(p)) => host_meta_paged(&rows.iter().map(|r| (r.req, r.position, 1)).collect::<Vec<_>>(), 0, p)?,
            (true, None) => return Err(err("a decode step without the pages' placement")),
        };
        let ids: Vec<i64> = rows.iter().map(|r| r.token).collect();
        let arms = self.cfg.arms_eager.clone();
        self.with_arms(&arms, |me| {
            let a = me.upload_meta(&meta)?;
            me.clock.lap("inputs");
            let emb = me.s2.l0.embed(&ids)?;
            me.clock.lap("embed");
            let x = me.layers(Some((emb, a)), sizes, None)?.ok_or_else(|| err("a decoding rank without rows"))?;
            let logits = me.lm_head(x.ptr, rows.len())?;
            me.count(&format!("eager decode b{}", rows.len()));
            me.sample(logits, rows.len())
        })
    }

    /// An eager step of a rank with no rows: the MoE layers over the others' rows.
    pub(super) fn idle_step(&mut self, sizes: &[usize; WORLD]) -> Result<()> {
        let arms = self.cfg.arms_eager.clone();
        self.with_arms(&arms, |me| me.layers(None, sizes, None).map(|_| ()))?;
        self.count("idle eager");
        self.lap_gpu()
    }

    /// Writes the graph inputs of `rows` (key rows: the rank's own first, padded after) with padded rows on
    /// token `pad`.
    fn feed(&mut self, rows: &[Row], key: usize, pad: i64, place: Option<&dyn Placement>) -> Result<()> {
        if rows.len() > key || key > MAX_ROWS {
            return Err(err(format!("{} rows for graph key {key}", rows.len())));
        }
        let apart = match (self.cfg.swa_apart, place) {
            (false, _) => None,
            (true, Some(p)) => Some(p),
            (true, None) => return Err(err("a graph step without the pages' placement")),
        };
        let (mut swa_slots, mut swa_table) = (Vec::new(), vec![0i32; key * DECODE_PAGE_TABLE_WIDTH]);
        let (ga_pages, swa_pages) = (self.s2.l0.cfg.pool_pages, self.s2.cfg.swa_pool_pages);
        let (ga_rope, swa_rope) = (self.s2.l0.rope_rows, self.s2.swa_rope_rows);
        let mut emb = Vec::with_capacity(key * HIDDEN * 2);
        let (mut pos, mut slots, mut used, mut table) = (Vec::new(), Vec::new(), Vec::new(), vec![0i32; key * DECODE_PAGE_TABLE_WIDTH]);
        for i in 0..key {
            let r = rows.get(i).copied().unwrap_or(Row { token: pad, position: 0, base_page: 0, real: false, req: usize::MAX });
            if r.token < 0 || r.token as usize >= VOCAB {
                return Err(err(format!("token id {} outside the vocabulary", r.token)));
            }
            self.s2.l0.embedding_row(r.token, &mut emb)?;
            if r.real {
                let p = r.position;
                let pages = (p + 1).div_ceil(PAGE);
                let ga_limit = if apart.is_some() { ga_pages } else { ga_pages.min(swa_pages) };
                let placed = apart.map(|place| place.pages(r.req));
                let ga: Vec<usize> = match placed {
                    Some((ga, _)) => ga.iter().take(pages).copied().collect(),
                    None => (r.base_page..r.base_page + pages).collect(),
                };
                if ga.len() < pages || ga.iter().any(|&g| g == 0 || g >= ga_limit) || pages > DECODE_PAGE_TABLE_WIDTH || p >= ga_rope || p >= swa_rope {
                    return Err(err(format!("position {p} of request {} does not fit the pools or the RoPE tables", r.req)));
                }
                pos.push(p as i64);
                slots.push((ga[pages - 1] * PAGE + p % PAGE) as i64);
                used.push((p + 1) as i32);
                for (t, &g) in table[i * DECODE_PAGE_TABLE_WIDTH..].iter_mut().zip(&ga) {
                    *t = g as i32;
                }
                if let Some((_, swa)) = placed {
                    let last = swa.get(p / PAGE).copied().unwrap_or(0);
                    if last == 0 || last >= swa_pages {
                        return Err(err(format!("position {p} of request {} has no sliding-window page", r.req)));
                    }
                    swa_slots.push((last * PAGE + p % PAGE) as i64);
                    for (t, &s) in swa_table[i * DECODE_PAGE_TABLE_WIDTH..].iter_mut().zip(swa.iter().take(pages)) {
                        *t = s as i32;
                    }
                }
            } else {
                pos.push(0);
                slots.push(0);
                used.push(1);
                swa_slots.push(0);
            }
        }
        let b = self.bufs;
        let dev = &mut self.s2.l0.dev;
        dev.upload(b.emb, &emb)?;
        dev.upload(b.pos, &pos.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        dev.upload(b.slots, &slots.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        dev.upload(b.seqused, &used.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        dev.upload(b.table, &table.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        if apart.is_some() {
            dev.upload(b.swa_slots, &swa_slots.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            dev.upload(b.swa_table, &swa_table.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        Ok(())
    }

    /// The decode body of graph key `key` on the static inputs, recording into the key's dump buffer, with
    /// the cuBLAS paths of `arms`.
    fn graph_body(&mut self, key: usize, arms: &Arms) -> Result<()> {
        let b = self.bufs;
        let swa = self.cfg.swa_apart.then_some((b.swa_slots, b.swa_table));
        let a = AttnIn { batch: key, max_q: 1, pos: b.pos, slots: b.slots, cu: b.cu, seqused: b.seqused, table: b.table, width: DECODE_PAGE_TABLE_WIDTH, swa, fused: false };
        let emb = DeviceAct { ptr: b.emb, rows: key, cols: HIDDEN };
        let mut g = self.graphs.remove(&key).ok_or_else(|| err(format!("no graph slot for key {key}")))?;
        g.rec.start();
        let arms = arms.clone();
        let r = self.with_arms(&arms, |me| {
            let dump = me.cfg.graph_dump;
            let mut rec = Some(&mut g.rec);
            let x = me.layers(Some((emb, a)), &[key; WORLD], rec.as_deref_mut().filter(|_| dump))?.ok_or_else(|| err("the graph body has no rows"))?;
            let logits = me.lm_head(x.ptr, key)?;
            me.record(&mut rec, "logits", "next", RecKind::Bf16, logits, key, VOCAB)
        });
        let r = r.and_then(|_| g.rec.finish());
        self.graphs.insert(key, g);
        r
    }

    fn collect(&mut self, key: usize) -> Result<Collected> {
        self.s2.l0.dev.sync()?;
        let g = self.graphs.get(&key).ok_or_else(|| err("no graph"))?;
        let (base, used, recs) = (g.rec.base, g.rec.used, g.rec.recs.clone());
        let mut bytes = vec![0u8; used];
        self.s2.l0.dev.download(base, &mut bytes)?;
        Ok(Collected { recs, bytes })
    }

    fn logits_ptr(&self, key: usize) -> Result<DevPtr> {
        let g = self.graphs.get(&key).ok_or_else(|| err("no graph"))?;
        let r = g.rec.recs.iter().find(|r| r.site == "logits").ok_or_else(|| err("no decode body has run"))?;
        Ok(g.rec.base + r.offset as u64)
    }

    /// Captures the graph of `key` unless it is captured: the eager warm-up body on `rows` (padded after),
    /// then the capture. `at` names when ("start" before the service is ready, "first use" in a step). Every
    /// rank captures the same key in the same step (the bodies gather across the ranks).
    fn ensure_captured(&mut self, rows: &[Row], key: usize, place: Option<&dyn Placement>, at: &str) -> Result<()> {
        self.s2.l0.dev.select_graph(key)?;
        if self.graphs.get(&key).is_some_and(|g| g.captured) {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let m = self.s2.l0.dev.alloc_mark();
        self.feed(rows, key, PAD_TOKEN, place)?;
        let eager = self.cfg.arms_eager.clone();
        self.graph_body(key, &eager)?;
        self.drain("eager");
        self.s2.l0.dev.sync()?;
        let graph = self.cfg.arms_graph.clone();
        self.s2.l0.dev.begin_capture()?;
        let r = self.graph_body(key, &graph);
        let end = self.s2.l0.dev.end_capture();
        r?;
        end?;
        let launches = self.s2.l0.launches.len();
        self.drain("graph");
        self.s2.l0.dev.release_to(m)?;
        self.s2.l0.dev.sync()?;
        let g = self.graphs.get_mut(&key).ok_or_else(|| err(format!("no graph slot for key {key}")))?;
        g.captured = true;
        g.capture = json!({"graph_launches": launches, "at": at, "seconds": (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0});
        Ok(())
    }

    /// Captures the graph of every key this rank has a slot for (up to the key of `max_rows`), smallest
    /// first, on padded rows only (their KV goes to the reserved slot 0): the service's decode steps then
    /// only replay. Every rank, configured with the same `max_rows`, calls this before the service is ready.
    /// Returns per key the capture's launches, when and seconds.
    pub fn capture_keys(&mut self) -> Result<Value> {
        let keys: Vec<usize> = self.graphs.keys().copied().collect();
        let mut out = serde_json::Map::new();
        for key in keys {
            self.ensure_captured(&[], key, Some(&Unplaced), "start")?;
            out.insert(key.to_string(), self.graphs[&key].capture.clone());
        }
        Ok(Value::Object(out))
    }

    /// A graph step: every rank replays the graph of `key` with its `rows` first (none on an idle rank);
    /// `raw` is every rank's row count. A key not captured yet runs the eager warm-up body and the capture
    /// first; sampled steps run the control replay first (padded rows on the other pad token).
    pub(super) fn graph_step(&mut self, rows: &[Row], key: usize, raw: &[usize; WORLD], place: Option<&dyn Placement>) -> Result<(Vec<Sampled>, usize)> {
        self.ensure_captured(rows, key, place, "first use")?;
        let replay_no = self.graphs.get(&key).map_or(0, |g| g.replays) + 1;
        let control = if self.cfg.graph_controls && control_step(replay_no) {
            self.feed(rows, key, CONTROL_PAD_TOKEN, place)?;
            self.s2.l0.dev.replay()?;
            Some(self.collect(key)?)
        } else {
            None
        };
        self.feed(rows, key, PAD_TOKEN, place)?;
        self.clock.lap("inputs");
        self.s2.l0.dev.replay()?;
        self.count(&format!("graph b{key}"));
        let out = if rows.is_empty() {
            self.lap_gpu()?;
            (Vec::new(), 0)
        } else {
            self.sample(self.logits_ptr(key)?, rows.len())?
        };
        if let Some(control) = control {
            let gated = self.collect(key)?;
            let trace_rows: Vec<(usize, usize)> = (0..WORLD).map(|r| (r * key, r * key + raw[r])).collect();
            let d = first_difference_rows(&gated, &control, rows.len(), &trace_rows)?;
            let g = self.graphs.get_mut(&key).expect("slot");
            g.controls.push(json!({"replay": replay_no, "raw": raw, "idle_row_dependence": d}));
        }
        if let Some(g) = self.graphs.get_mut(&key) {
            g.replays += 1;
        }
        Ok(out)
    }

    /// The graphs' report: per key, captured, replays, the capture and the control comparisons.
    pub fn graphs_report(&self) -> Value {
        let per: serde_json::Map<String, Value> = self
            .graphs
            .iter()
            .map(|(k, g)| (k.to_string(), json!({"captured": g.captured, "replays": g.replays, "capture": g.capture, "controls": g.controls})))
            .collect();
        Value::Object(per)
    }

    /// The control comparisons that found a difference.
    pub fn control_failures(&self) -> usize {
        self.graphs.values().flat_map(|g| g.controls.iter()).filter(|c| !c["idle_row_dependence"].is_null()).count()
    }

    /// Runs workload `wl` (index `wi`) to its end on this rank.
    pub fn run_workload(&mut self, ex: &mut Exchange, inputs: &S4Inputs, wl: &Workload, wi: usize) -> Result<WorkloadOut> {
        let me = self.s2.cfg.rank;
        let mut sched = RankSched::new(me, wl, inputs);
        let pool = self.s2.l0.cfg.pool_pages.min(self.s2.cfg.swa_pool_pages);
        if sched.pages_used > pool {
            return Err(err(format!("{}: this rank's requests need {} pages, the pools hold {pool}", wl.name, sched.pages_used)));
        }
        let mut arrivals = Arrivals::new(wl);
        let mut outs: BTreeMap<usize, PromptOut> = BTreeMap::new();
        let mut plan_log = Vec::new();
        let mut timeline = Vec::new();
        let mut nonfinite = 0usize;
        let mut step = 0usize;
        let t0 = Instant::now();
        let stop = |t: i64| inputs.stop_ids.contains(&t);
        loop {
            for i in arrivals.due(step) {
                sched.arrive(i);
            }
            let plan = sched.next(step);
            let (mode, rows, bs, seqs) = plan.header();
            let h = Header { workload: wi as u64, step: step as u64, mode, rows: rows as u64, bs: bs as u64, seqs: seqs as u64, released: 0 };
            let all = ex.exchange(h)?;
            let any_extend = all.iter().any(|x| x.mode == MODE_EXTEND);
            let any_decode = all.iter().any(|x| x.mode == MODE_DECODE);
            if !any_extend && !any_decode {
                if let Some(next) = arrivals.on_idle(step) {
                    step = next;
                    continue;
                }
                break;
            }
            let mark = self.s2.l0.dev.alloc_mark();
            let sizes: [usize; WORLD] = std::array::from_fn(|r| all[r].rows as usize);
            let decode_rows = |s: &RankSched, reqs: &[usize], outs: &BTreeMap<usize, PromptOut>| -> Result<Vec<Row>> {
                reqs.iter()
                    .map(|&r| {
                        let q = &s.reqs[r];
                        let last = outs.get(&r).and_then(|o| o.output_ids.last().copied()).ok_or_else(|| err("a decoding request without a token"))?;
                        Ok(Row { token: last, position: q.n + outs[&r].output_ids.len() - 1, base_page: q.base_page, real: true, req: r })
                    })
                    .collect()
            };
            let key = if any_extend { None } else { Some(graph_key(all.iter().map(|x| x.bs as usize).max().unwrap_or(0))?) };
            let (sampled, bad) = match (&plan, key) {
                (Plan::Extend(s), None) => {
                    let mut ids = Vec::new();
                    let mut pieces = Vec::new();
                    for x in s {
                        let p = &inputs.prompts[wl.prompts[x.req]];
                        ids.extend_from_slice(&p.ids[x.start..x.start + x.len]);
                        pieces.push((sched.reqs[x.req].base_page, x.start, x.len));
                    }
                    let meta = host_meta(&pieces, 0)?;
                    self.extend_step(&ids, &meta, &sizes)?
                }
                (Plan::Decode(r), None) => {
                    let rows = decode_rows(&sched, r, &outs)?;
                    self.eager_decode_step(&rows, &sizes, None)?
                }
                (Plan::Idle, None) => {
                    self.idle_step(&sizes)?;
                    (Vec::new(), 0)
                }
                (Plan::Decode(r), Some(k)) => {
                    let rows = decode_rows(&sched, r, &outs)?;
                    let raw: [usize; WORLD] = std::array::from_fn(|i| all[i].bs as usize);
                    self.graph_step(&rows, k, &raw, None)?
                }
                (Plan::Idle, Some(k)) => {
                    let raw: [usize; WORLD] = std::array::from_fn(|i| all[i].bs as usize);
                    self.graph_step(&[], k, &raw, None)?
                }
                (Plan::Extend(_), Some(_)) => return Err(err("an extending rank in a graph step")),
            };
            nonfinite += bad;
            let tokens: Vec<i64> = sampled.iter().map(|s| s.id).collect();
            let rows_of: Vec<usize> = match &plan {
                Plan::Idle => Vec::new(),
                Plan::Extend(s) => s.iter().map(|x| x.req).collect(),
                Plan::Decode(r) => r.clone(),
            };
            let kept = sched.apply(step, &plan, &tokens, &stop)?;
            for ((r, keep), s) in rows_of.iter().zip(&kept).zip(&sampled) {
                if *keep {
                    let o = outs.entry(*r).or_default();
                    if s.top.len() != TOP_LOGPROBS {
                        return Err(err("the sampler gave the wrong number of top logprobs"));
                    }
                    o.output_ids.push(s.id);
                    o.chosen_bits.push(s.chosen_bits);
                    o.top.push(s.top.clone());
                }
            }
            let entry = match &plan {
                Plan::Idle => json!({"step": step, "mode": "idle"}),
                Plan::Extend(s) => json!({"step": step, "mode": "extend",
                                          "seqs": s.iter().map(|x| json!([wl.prompts[x.req], x.start, x.len])).collect::<Vec<_>>()}),
                Plan::Decode(r) => json!({"step": step, "mode": "decode", "prompts": r.iter().map(|&x| wl.prompts[x]).collect::<Vec<_>>(),
                                          "kept": kept}),
            };
            plan_log.push(entry);
            if me == 0 {
                timeline.push(json!({"step": step, "graph_key": key, "rows": sizes, "modes": all.iter().map(|x| x.mode).collect::<Vec<_>>()}));
            }
            self.drain("eager");
            self.s2.l0.dev.release_to(mark)?;
            step += 1;
        }
        let outputs = sched
            .reqs
            .iter()
            .enumerate()
            .filter(|(_, q)| q.owner == me)
            .map(|(i, q)| (i, q.prompt, outs.remove(&i).unwrap_or_default(), q.finish))
            .collect::<Vec<_>>();
        if outputs.iter().any(|(_, _, o, f)| o.output_ids.is_empty() || f.is_none()) {
            return Err(err(format!("{}: a request of this rank ended without output or finish", wl.name)));
        }
        let report = json!({"workload": wl.name, "serial": wl.serial, "steps": step, "rounds": ex.rounds(),
                            "seconds": (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0, "plan": plan_log,
                            "timeline": timeline, "nonfinite_logits": nonfinite, "pages_used": sched.pages_used});
        Ok(WorkloadOut { report, outputs })
    }
}

/// The first record, in forward order, whose bytes differ between two collections of the same layout, on
/// the real rows only: the first `site_rows` rows of the sites and logits (this rank's own requests), the
/// row ranges `trace_rows` of the gathered traces (every rank's own requests).
pub fn first_difference_rows(a: &Collected, b: &Collected, site_rows: usize, trace_rows: &[(usize, usize)]) -> Result<Option<Value>> {
    if a.recs != b.recs || a.bytes.len() != b.bytes.len() {
        return Err(err("the two collections have different layouts"));
    }
    for r in &a.recs {
        let w = r.cols * r.kind.size();
        let ranges: Vec<(usize, usize)> = if r.is_oracle_site() { vec![(0, site_rows)] } else { trace_rows.to_vec() };
        let (x, y) = (a.get(r), b.get(r));
        for (lo, hi) in ranges {
            if hi > r.rows || lo > hi {
                return Err(err(format!("rows {lo}..{hi} outside {}.{} of {} rows", r.site, r.slot, r.rows)));
            }
            let (p, q) = (&x[lo * w..hi * w], &y[lo * w..hi * w]);
            if p != q {
                let first = p.iter().zip(q).position(|(u, v)| u != v).unwrap_or(0);
                return Ok(Some(json!({"site": r.site, "slot": r.slot, "op": site_op(&r.site, &r.slot), "row": lo + first / w,
                                      "bytes_differing": p.iter().zip(q).filter(|(u, v)| u != v).count()})));
            }
        }
    }
    Ok(None)
}

/// The record of one request (the judge and the record converter read it): ids, the chosen and the top-20
/// logprobs as f32 bit patterns, and how it finished.
pub fn request_record(wl: &Workload, i: usize, prompt: usize, inputs: &S4Inputs, out: &PromptOut, finish: Option<Finish>) -> Value {
    let p = &inputs.prompts[prompt];
    let finish = match finish {
        Some(Finish::Stop(_)) => json!({"type": "stop", "matched": out.output_ids.last()}),
        Some(Finish::Length(_)) if wl.max_out[i] >= MAX_NEW_TOKENS => json!({"type": "length", "length": out.output_ids.len()}),
        Some(Finish::Length(_)) => json!({"type": "cap", "length": out.output_ids.len()}),
        None => Value::Null,
    };
    json!({"kind": "MIMO26F_S5_OUTPUT", "workload": wl.name, "id": p.id, "index": prompt, "owner": wl.owner[i],
           "prompt_tokens": p.ids.len(), "max_out": wl.max_out[i],
           "output_ids": out.output_ids, "chosen_bits": out.chosen_bits,
           "top_ids": out.top.iter().map(|r| r.iter().map(|x| x.0).collect::<Vec<_>>()).collect::<Vec<_>>(),
           "top_bits": out.top.iter().map(|r| r.iter().map(|x| x.1).collect::<Vec<_>>()).collect::<Vec<_>>(),
           "finish": finish})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mimo::device::s4::Prompt;

    /// A NaN or a +inf anywhere in a row, or a row of -inf, shows in the greedy sampler's own logprob; a
    /// finite row and one with a few -inf do not.
    #[test]
    fn the_greedy_logprob_shows_a_row_that_is_not_finite() {
        use crate::mimo::device::fake::sample_host;
        let (nan, inf, ninf) = (0x7fc0u16, 0x7f80u16, 0xff80u16);
        let plain: Vec<u16> = (0..64u16).map(|i| 0x3f80 + (i * 37) % 64).collect();
        let with = |at: usize, v: u16| {
            let mut r = plain.clone();
            r[at] = v;
            sample_host(&r)
        };
        for at in [0, 1, 31, 63] {
            for v in [nan, 0xffff, inf] {
                assert_eq!(nonfinite_rows(&[with(at, v)]), 1, "{v:#x} at {at}");
            }
            assert_eq!(nonfinite_rows(&[with(at, ninf)]), 0, "-inf at {at}");
        }
        assert_eq!(nonfinite_rows(&[sample_host(&vec![ninf; 64])]), 1);
        assert_eq!(nonfinite_rows(&[sample_host(&plain), with(3, nan), sample_host(&plain), with(9, inf)]), 2);
        assert_eq!(nonfinite_rows(&[]), 0);
    }

    #[test]
    fn the_step_clock_sums_parts_and_is_silent_when_off() {
        let mut c = StepClock::default();
        c.lap("launch");
        assert!(!c.on() && c.finish().is_empty());
        c.start();
        for part in ["inputs", "launch", "inputs"] {
            std::thread::sleep(Duration::from_millis(2));
            c.lap(part);
        }
        let parts = c.finish();
        assert_eq!(parts.len(), 2);
        assert!(parts["inputs"].as_f64().unwrap() >= 4.0 && parts["launch"].as_f64().unwrap() >= 2.0);
        assert!(!c.on());
    }

    fn inputs(lens: &[(usize, usize)]) -> S4Inputs {
        S4Inputs {
            prompts: lens.iter().enumerate().map(|(i, &(owner, n))| Prompt { id: format!("p{i}"), owner, ids: vec![1; n] }).collect(),
            stop_ids: vec![7],
            chunk: CHUNK,
            max_new_tokens: MAX_NEW_TOKENS,
            prompts_sha256: "x".into(),
        }
    }

    fn wl(n: usize, serial: bool, max_out: usize, inp: &S4Inputs) -> Workload {
        Workload {
            name: "w".into(),
            serial,
            prompts: (0..n).collect(),
            max_out: vec![max_out; n],
            owner: (0..n).map(|p| inp.prompts[p].owner).collect(),
            arrive: vec![0; n],
            need_eager: Vec::new(),
            need_graph: Vec::new(),
        }
    }

    #[test]
    fn the_prefill_adder_packs_pages_and_cuts_at_the_budget() {
        // Rank 0: 42 + 72 + 224 + 900 tokens (pages 128 + 128 + 256 + 1024 = 1536), then 4901 cut at 512.
        let inp = inputs(&[(0, 42), (0, 72), (0, 224), (0, 900), (0, 4901), (0, 47)]);
        let w = wl(6, false, 4, &inp);
        let mut s = RankSched::new(0, &w, &inp);
        (0..6).for_each(|i| s.arrive(i));
        let p0 = s.next(0);
        assert_eq!(
            p0,
            Plan::Extend(vec![
                Seq { req: 0, start: 0, len: 42 },
                Seq { req: 1, start: 0, len: 72 },
                Seq { req: 2, start: 0, len: 224 },
                Seq { req: 3, start: 0, len: 900 },
                Seq { req: 4, start: 0, len: 512 }
            ])
        );
        assert_eq!(s.next(1), Plan::Extend(vec![Seq { req: 4, start: 512, len: 2048 }]));
        assert_eq!(s.next(2), Plan::Extend(vec![Seq { req: 4, start: 2560, len: 2048 }]));
        // 293 left (charged 384), then the 47-token request whole.
        assert_eq!(s.next(3), Plan::Extend(vec![Seq { req: 4, start: 4608, len: 293 }, Seq { req: 5, start: 0, len: 47 }]));
        assert!(matches!(s.next(4), Plan::Decode(ref r) if r == &vec![0, 1, 2, 3, 4, 5]));
    }

    #[test]
    fn a_stop_lags_one_decode_step_and_a_cap_does_not() {
        let inp = inputs(&[(0, 10), (0, 10), (0, 10)]);
        let w = wl(3, false, 3, &inp);
        let mut s = RankSched::new(0, &w, &inp);
        (0..3).for_each(|i| s.arrive(i));
        let p = s.next(0);
        // Request 1's first token is the stop id.
        assert_eq!(s.apply(0, &p, &[1, 7, 1], &|t| t == 7).unwrap(), vec![true, true, true]);
        let p = s.next(1);
        assert_eq!(p, Plan::Decode(vec![0, 1, 2]), "the stopped request lags one step");
        assert_eq!(s.apply(1, &p, &[1, 1, 1], &|t| t == 7).unwrap(), vec![true, false, true]);
        let p = s.next(2);
        assert_eq!(p, Plan::Decode(vec![0, 2]));
        // Both reach their cap of 3 tokens: they leave at once.
        s.apply(2, &p, &[1, 1], &|t| t == 7).unwrap();
        assert_eq!(s.next(3), Plan::Idle);
        assert!(!s.busy());
    }

    #[test]
    fn a_stop_during_the_ranks_prefill_does_not_lag_into_a_later_decode() {
        let inp = inputs(&[(0, 10), (0, 3000)]);
        let w = wl(2, false, 4, &inp);
        let mut s = RankSched::new(0, &w, &inp);
        (0..2).for_each(|i| s.arrive(i));
        let p = s.next(0);
        assert_eq!(p, Plan::Extend(vec![Seq { req: 0, start: 0, len: 10 }, Seq { req: 1, start: 0, len: 1920 }]));
        s.apply(0, &p, &[7, 1], &|t| t == 7).unwrap();
        let p = s.next(1);
        assert_eq!(p, Plan::Extend(vec![Seq { req: 1, start: 1920, len: 1080 }]));
        s.apply(1, &p, &[1], &|t| t == 7).unwrap();
        assert_eq!(s.next(2), Plan::Decode(vec![1]), "request 0 stopped at step 0; step 1 was a prefill");
    }

    #[test]
    fn pages_are_contiguous_per_request_from_page_one() {
        let inp = inputs(&[(0, 100), (1, 50), (0, 300)]);
        let w = wl(3, false, 256, &inp);
        let s = RankSched::new(0, &w, &inp);
        assert_eq!((s.reqs[0].base_page, s.reqs[2].base_page, s.pages_used), (1, 1 + 3, 1 + 3 + 5));
        let m = host_meta(&[(1, 0, 100), (4, 0, 300)], 0).unwrap();
        assert_eq!((m.width, m.max_q, m.cu.clone(), m.seqused.clone()), (3, 300, vec![0, 100, 400], vec![100, 300]));
        assert_eq!(&m.table[..3], &[1, 0, 0]);
        assert_eq!(&m.table[3..], &[4, 5, 6]);
        assert_eq!((m.slots[0], m.slots[100]), (128, 512));
        let d = host_meta(&[(4, 299, 1)], 8192).unwrap();
        assert_eq!((d.positions.clone(), d.slots.clone(), d.seqused.clone(), d.table.len()), (vec![299], vec![4 * 128 + 299], vec![300], 8192));
    }

    #[test]
    fn placed_pages_are_found_by_logical_page() {
        struct Pages;
        impl Placement for Pages {
            fn pages(&self, req: usize) -> (&[usize], &[usize]) {
                match req {
                    0 => (&[9, 4, 7], &[0, 5, 2]),
                    _ => (&[3], &[0]),
                }
            }
        }
        // Positions 250..260 of a request on full-attention pages 9, 4, 7 and sliding-window pages -, 5, 2.
        let m = host_meta_paged(&[(0, 250, 10)], 0, &Pages).unwrap();
        assert_eq!((m.width, m.positions[0], m.seqused.clone(), m.cu.clone()), (3, 250, vec![260], vec![0, 10]));
        assert_eq!((m.table.clone(), m.slots[0], m.slots[6]), (vec![9, 4, 7], 4 * 128 + 122, 7 * 128));
        assert_eq!(m.swa.as_ref().map(|(s, t)| (s[0], s[6], t.clone())), Some((5 * 128 + 122, 2 * 128, vec![0, 5, 2])));
        // A wider table is padded; pages past the last position stay out of it.
        let m = host_meta_paged(&[(0, 200, 1)], 5, &Pages).unwrap();
        assert_eq!((m.table.clone(), m.swa.unwrap().1), (vec![9, 4, 0, 0, 0], vec![0, 5, 0, 0, 0]));
        assert!(host_meta_paged(&[(0, 100, 1)], 0, &Pages).is_err(), "a freed sliding-window page");
        assert!(host_meta_paged(&[(1, 128, 1)], 0, &Pages).is_err(), "past its pages");
    }

    #[test]
    fn graph_keys_pad_to_the_capture_list() {
        assert_eq!([0, 1, 2, 3, 4, 5, 8].map(|b| graph_key(b).unwrap()), [1, 1, 2, 4, 4, 8, 8]);
        assert_eq!([9, 12, 13, 16, 17, 24, 25, 32].map(|b| graph_key(b).unwrap()), [12, 12, 16, 16, 24, 24, 32, 32]);
        assert!(graph_key(33).is_err());
        assert_eq!(graph_key(MAX_ROWS).unwrap(), MAX_ROWS);
    }

    #[test]
    fn the_simulation_runs_serial_workloads_one_request_at_a_time() {
        let inp = inputs(&[(5, 72), (5, 5000)]);
        let w = Workload { name: "c1".into(), serial: true, ..wl(2, true, 3, &inp) };
        let v = simulate(&w, &inp).unwrap();
        let ext = v["extends"][5].as_array().unwrap();
        assert_eq!(ext.len(), 1 + 3);
        assert_eq!(ext[0]["seqs"], json!([[0, 0, 72]]));
        assert_eq!(ext[1]["step"], json!(3), "two decode steps of the first request come before the second arrives");
        assert_eq!(ext[3]["seqs"], json!([[1, 4096, 904]]));
        let steps = v["steps"].as_array().unwrap();
        assert_eq!(steps.len(), 1 + 2 + 3 + 2);
        assert_eq!(steps[1]["graph_key"], json!(1));
    }

    #[test]
    fn a_listed_owner_and_arrival_step_place_and_queue_a_request() {
        // Prompt 0 (S4 owner 5) served by rank 2 and queued at step 0; prompts 1 and 2 (owner 5) queued at
        // step 1 behind it; prompt 3 (owner 6) queued at step 5, after every rank went idle: the steps jump.
        let inp = inputs(&[(5, 64), (5, 72), (5, 3000), (6, 40)]);
        let w = Workload { owner: vec![2, 5, 5, 6], arrive: vec![0, 1, 1, 5], ..wl(4, false, 1, &inp) };
        let v = simulate(&w, &inp).unwrap();
        assert_eq!(v["extends"][2], json!([{"step": 0, "seqs": [[0, 0, 64]]}]));
        assert_eq!(v["extends"][5], json!([{"step": 1, "seqs": [[1, 0, 72], [2, 0, 1920]]}, {"step": 2, "seqs": [[2, 1920, 1080]]}]));
        assert_eq!(v["extends"][6], json!([{"step": 5, "seqs": [[3, 0, 40]]}]));
        let steps: Vec<u64> = v["steps"].as_array().unwrap().iter().map(|s| s["step"].as_u64().unwrap()).collect();
        assert_eq!(steps, vec![0, 1, 2, 5], "with cap 1 nothing decodes; the idle steps 3 and 4 are skipped");
        let s = RankSched::new(2, &w, &inp);
        assert_eq!((s.reqs[0].base_page, s.pages_used), (1, 2), "rank 2 holds prompt 0's pages");
        let mut a = Arrivals::new(&w);
        assert_eq!((a.due(0), a.due(0), a.due(4)), (vec![0], vec![], vec![1, 2]));
        assert_eq!((a.on_idle(4), a.due(5), a.on_idle(6)), (Some(5), vec![3], None));
    }

    #[test]
    fn the_workloads_file_takes_owners_and_arrival_steps_only_when_well_formed() {
        let inp = inputs(&[(5, 10), (6, 10)]);
        let need = json!({"eager": {}, "graph": {}});
        let file = |extra: Value| {
            let mut w = json!({"name": "r", "mode": "concurrent", "prompts": [0, 1], "max_out": [2, 2], "arms_need": need});
            w.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            json!({"kind": "MIMO26F_S5_WORKLOADS", "prompts_sha256": "x", "workloads": [w]})
        };
        let ok = S5Workloads::parse(&file(json!({})), &inp).unwrap();
        assert_eq!((ok.workloads[0].owner.clone(), ok.workloads[0].arrive.clone()), (vec![5, 6], vec![0, 0]));
        let ok = S5Workloads::parse(&file(json!({"owner": [1, 1], "arrive": [0, 3]})), &inp).unwrap();
        assert_eq!((ok.workloads[0].owner.clone(), ok.workloads[0].arrive.clone()), (vec![1, 1], vec![0, 3]));
        assert!(S5Workloads::parse(&file(json!({"owner": [1]})), &inp).is_err());
        assert!(S5Workloads::parse(&file(json!({"owner": [1, 8]})), &inp).is_err());
        assert!(S5Workloads::parse(&file(json!({"arrive": [0]})), &inp).is_err());
        assert!(S5Workloads::parse(&file(json!({"mode": "serial", "arrive": [0, 0]})), &inp).is_err());
    }
}
