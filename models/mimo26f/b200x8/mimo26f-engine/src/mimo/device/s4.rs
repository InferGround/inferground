//! The oracle's prompts end to end on one rank of the competitor's serving layout: concurrency 1, file
//! order, greedy.
//!
//! What SGLang 0.5.23 runs per prompt with DP 8 attention (`chunked_prefill_size` 2048, decode CUDA graph,
//! the greedy sampler with `return_logprob` and `top_logprobs_num` 20):
//! - the prefill as `ceil(n / 2048)` extend forwards on the serving rank, each attending to the chunks
//!   before it (the other ranks run the MoE layers on the gathered rows); only the last chunk's last row
//!   reaches the sampler;
//! - then one decode step per output token, replayed from the decode graph of batch size 1 (the S3 graph:
//!   the other ranks replay it on a padded row), until a stop id is sampled or 256 tokens are out;
//! - the sampler on the serving rank after each forward that produces a token: the bf16 logits row widened
//!   to fp32, `argmax`, `log_softmax`, the clamp, `topk(20)` and the chosen token's logprob.
//!
//! Every rank needs to know, after each token, whether the prompt goes on: the serving rank publishes the
//! decision in a shared control block (a memory-mapped file of the rendezvous directory) and the others
//! wait on it. The competitor's ranks agree through its DP scheduler; the block carries no value the
//! forward reads.
//!
//! A sample of the decode steps (the first four of each prompt and every 32nd) runs the control replay
//! first: the same feed on the serving rank, the other pad token on the idle ranks; the gated replay
//! follows, so its keys and values are the ones that stay. The two are compared as in S3.

use std::fs::OpenOptions;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::rdv::Rendezvous;
use super::s2::{S2Request, WORLD};
use super::s3::{first_difference, Feed, S3Rank, CONTROL_PAD_TOKEN, PAD_TOKEN};
use super::{Comm, Device, Sampled, TOP_LOGPROBS};
use crate::mimo::layer0::VOCAB;
use crate::{Error, Result};

/// SGLang's `chunked_prefill_size` of the reference server.
pub const CHUNK: usize = 2048;
/// The requests' `max_new_tokens`.
pub const MAX_NEW_TOKENS: usize = 256;

fn err(m: impl Into<String>) -> Error {
    Error::new(format!("s4: {}", m.into()))
}

/// One prompt of the inputs.
#[derive(Clone, Debug)]
pub struct Prompt {
    pub id: String,
    /// The DP rank that serves it.
    pub owner: usize,
    pub ids: Vec<i64>,
}

/// The S4 inputs (`p3-s4-inputs.py`): the prompts in file order with their serving ranks, the stop ids,
/// the chunk size and the output cap.
#[derive(Clone, Debug)]
pub struct S4Inputs {
    pub prompts: Vec<Prompt>,
    pub stop_ids: Vec<i64>,
    pub chunk: usize,
    pub max_new_tokens: usize,
    pub prompts_sha256: String,
}

impl S4Inputs {
    pub fn parse(v: &Value) -> Result<S4Inputs> {
        if v.get("kind").and_then(Value::as_str) != Some("MIMO26F_S4_INPUTS") {
            return Err(err("inputs: kind is not MIMO26F_S4_INPUTS"));
        }
        let int = |k: &str| v.get(k).and_then(Value::as_u64).ok_or_else(|| err(format!("inputs: no {k}")));
        let (chunk, max_new_tokens) = (int("chunk")? as usize, int("max_new_tokens")? as usize);
        if chunk != CHUNK || max_new_tokens != MAX_NEW_TOKENS {
            return Err(err(format!("inputs: chunk {chunk} and max_new_tokens {max_new_tokens}, the reference ran {CHUNK} and {MAX_NEW_TOKENS}")));
        }
        let stop_ids: Vec<i64> = v
            .get("stop_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| err("inputs: no stop_ids"))?
            .iter()
            .map(|x| x.as_i64().ok_or_else(|| err("inputs: a stop id is not an integer")))
            .collect::<Result<_>>()?;
        if stop_ids.is_empty() || stop_ids.iter().any(|&t| t < 0 || t as usize >= VOCAB) {
            return Err(err("inputs: stop ids outside the vocabulary"));
        }
        let mut prompts = Vec::new();
        for p in v.get("prompts").and_then(Value::as_array).ok_or_else(|| err("inputs: no prompts"))? {
            let id = p.get("id").and_then(Value::as_str).ok_or_else(|| err("inputs: a prompt without id"))?.to_string();
            let owner = p.get("owner").and_then(Value::as_u64).ok_or_else(|| err(format!("inputs: {id} has no owner")))? as usize;
            let ids: Vec<i64> = p
                .get("input_ids")
                .and_then(Value::as_array)
                .ok_or_else(|| err(format!("inputs: {id} has no input_ids")))?
                .iter()
                .map(|x| x.as_i64().filter(|&t| t >= 0 && (t as usize) < VOCAB).ok_or_else(|| err(format!("inputs: {id} holds a bad token id"))))
                .collect::<Result<_>>()?;
            if owner >= WORLD || ids.is_empty() {
                return Err(err(format!("inputs: {id} served on rank {owner} with {} tokens", ids.len())));
            }
            prompts.push(Prompt { id, owner, ids });
        }
        if prompts.is_empty() {
            return Err(err("inputs: no prompts"));
        }
        let prompts_sha256 = v.get("prompts_sha256").and_then(Value::as_str).unwrap_or("").to_string();
        Ok(S4Inputs { prompts, stop_ids, chunk, max_new_tokens, prompts_sha256 })
    }

    /// The prompts whose id is in `only` (all when empty), in file order, with their file index.
    pub fn select(&self, only: &[String]) -> Result<Vec<(usize, &Prompt)>> {
        let v: Vec<(usize, &Prompt)> = self.prompts.iter().enumerate().filter(|(_, p)| only.is_empty() || only.contains(&p.id)).collect();
        if v.is_empty() || (!only.is_empty() && v.len() != only.len()) {
            return Err(err(format!("inputs: the selection {only:?} names {} prompts", v.len())));
        }
        Ok(v)
    }
}

/// The prefill chunks of a prompt of `n` tokens: (first position, rows).
pub fn chunks(n: usize, chunk: usize) -> Vec<(usize, usize)> {
    (0..n.div_ceil(chunk)).map(|c| (c * chunk, chunk.min(n - c * chunk))).collect()
}

/// True for the decode steps (1-based) that run the control replay.
pub fn control_step(k: usize) -> bool {
    k <= 4 || k.is_multiple_of(32)
}

/// The serving rank's decision after a token: go on with `token`, or the prompt ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub prompt: u64,
    pub step: u64,
    pub token: i64,
    pub end: bool,
}

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_SHARED: i32 = 1;
/// Bytes of the control block file (the sequence word and the ring).
const CONTROL_BYTES: usize = 4096;
const _: () = assert!(8 * (1 + 4 * CONTROL_SLOTS as usize) <= CONTROL_BYTES);
/// The control block's file in the rendezvous directory.
pub const CONTROL_FILE: &str = "s4-control.bin";

unsafe extern "C" {
    fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

/// Decision slots of the control block (a ring: decision `s` sits in slot `s % CONTROL_SLOTS`).
const CONTROL_SLOTS: u64 = 100;

/// The shared control block: the sequence number (u64 word 0), then a ring of decision slots of four u64
/// words `[prompt, step, token, end]`. The writer stores decision `s` into its slot, then the sequence number
/// `s` (release); a reader waits for the sequence number it expects (acquire) and reads that slot. Each
/// decision is followed by collectives every rank takes part in, so no writer runs a ring ahead of a reader;
/// a reader that finds itself overrun fails.
pub struct Control {
    base: *mut u8,
    seq: u64,
    rdv: Rendezvous,
    deadline: Duration,
    /// Decisions waited for, and the longest wait.
    pub waits: u64,
    pub longest_wait: Duration,
}

impl Control {
    /// Rank 0 creates the block (zeroed); every rank maps it after the barrier.
    pub fn open(rdv: &Rendezvous, deadline: Duration) -> Result<Control> {
        let path = rdv.dir().join(CONTROL_FILE);
        if rdv.rank == 0 {
            let f = OpenOptions::new().read(true).write(true).create_new(true).open(&path).map_err(|e| err(format!("create {}: {e}", path.display())))?;
            f.set_len(CONTROL_BYTES as u64).map_err(|e| err(format!("size the control block: {e}")))?;
        }
        rdv.barrier("s4control")?;
        let f = OpenOptions::new().read(true).write(true).open(&path).map_err(|e| err(format!("open {}: {e}", path.display())))?;
        use std::os::fd::AsRawFd;
        let p = unsafe { mmap(std::ptr::null_mut(), CONTROL_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, f.as_raw_fd(), 0) };
        if p as isize == -1 || p.is_null() {
            return Err(err(format!("mmap the control block: {}", std::io::Error::last_os_error())));
        }
        Ok(Control { base: p as *mut u8, seq: 0, rdv: rdv.clone(), deadline, waits: 0, longest_wait: Duration::ZERO })
    }

    fn word(&self, i: usize) -> &AtomicU64 {
        // The mapping is page aligned and CONTROL_BYTES long; AtomicU64 has the layout of u64.
        unsafe { &*(self.base.add(8 * i) as *const AtomicU64) }
    }

    /// Publishes the next decision (the serving rank).
    pub fn publish(&mut self, d: Decision) -> Result<()> {
        let seq = self.seq + 1;
        if self.word(0).load(Ordering::Acquire) != self.seq {
            return Err(err("the control block moved under its writer"));
        }
        let at = 1 + 4 * (seq % CONTROL_SLOTS) as usize;
        self.word(at).store(d.prompt, Ordering::Relaxed);
        self.word(at + 1).store(d.step, Ordering::Relaxed);
        self.word(at + 2).store(d.token as u64, Ordering::Relaxed);
        self.word(at + 3).store(d.end as u64, Ordering::Relaxed);
        self.word(0).store(seq, Ordering::Release);
        self.seq = seq;
        Ok(())
    }

    /// Waits for the next decision (the other ranks).
    pub fn wait(&mut self) -> Result<Decision> {
        let want = self.seq + 1;
        let start = Instant::now();
        let mut spins = 0u64;
        loop {
            let s = self.word(0).load(Ordering::Acquire);
            if s >= want + CONTROL_SLOTS {
                return Err(err(format!("the control block is at {s}, a ring ahead of this rank's {want}")));
            }
            if s >= want {
                break;
            }
            spins += 1;
            if spins < 20_000 {
                std::hint::spin_loop();
            } else if spins.is_multiple_of(256) {
                let gone = self.rdv.aborted();
                if !gone.is_empty() {
                    return Err(err(format!("waiting for decision {want}: rank(s) {gone:?} aborted")));
                }
                if start.elapsed() > self.deadline {
                    return Err(err(format!("decision {want} not published after {:?}", self.deadline)));
                }
                std::thread::sleep(Duration::from_micros(50));
            } else {
                std::thread::yield_now();
            }
        }
        let at = 1 + 4 * (want % CONTROL_SLOTS) as usize;
        let d = Decision {
            prompt: self.word(at).load(Ordering::Relaxed),
            step: self.word(at + 1).load(Ordering::Relaxed),
            token: self.word(at + 2).load(Ordering::Relaxed) as i64,
            end: self.word(at + 3).load(Ordering::Relaxed) != 0,
        };
        self.seq = want;
        self.waits += 1;
        self.longest_wait = self.longest_wait.max(start.elapsed());
        Ok(d)
    }

    /// Decisions published or read so far.
    pub fn seq(&self) -> u64 {
        self.seq
    }
}

impl Drop for Control {
    fn drop(&mut self) {
        unsafe { munmap(self.base as *mut std::ffi::c_void, CONTROL_BYTES) };
    }
}

/// What the serving rank produced for one prompt.
#[derive(Clone, Debug, Default)]
pub struct PromptOut {
    pub output_ids: Vec<i64>,
    pub chosen_bits: Vec<u32>,
    pub top: Vec<Vec<(i64, u32)>>,
}

impl PromptOut {
    fn push(&mut self, s: &Sampled) -> Result<()> {
        if s.top.len() != TOP_LOGPROBS {
            return Err(err(format!("the sampler gave {} top logprobs", s.top.len())));
        }
        self.output_ids.push(s.id);
        self.chosen_bits.push(s.chosen_bits);
        self.top.push(s.top.clone());
        Ok(())
    }
}

/// Settings of the loop.
#[derive(Clone, Debug)]
pub struct S4Run {
    /// Decode steps run at most per prompt (rehearsals and the smoke; the gate runs to the stop).
    pub decode_cap: usize,
}

/// Runs prompt `index` (file order) on this rank: the prefill chunks, the sampler, the decode steps.
/// Returns the rank's report of the prompt and, on the serving rank, its outputs.
pub fn run_prompt<D: Device + Comm>(
    s3: &mut S3Rank<'_, D>,
    ctl: &mut Control,
    inputs: &S4Inputs,
    index: usize,
    p: &Prompt,
    run: &S4Run,
) -> Result<(Value, Option<PromptOut>)> {
    let me = s3.s2.cfg.rank;
    let owner = p.owner == me;
    let n = p.ids.len();
    let positions: Vec<i64> = (0..n as i64).collect();
    let t0 = Instant::now();
    let mark = s3.s2.l0.dev.alloc_mark();
    let parts = chunks(n, inputs.chunk);
    let mut chunk_notes = Vec::new();
    for (c, &(start, rows)) in parts.iter().enumerate() {
        let req = S2Request { rid: &p.id, owner: p.owner, ids: &p.ids[start..start + rows], positions: &positions[start..start + rows] };
        let note = s3.s2.forward(&req, &mut |_, _, _| Ok(()))?;
        chunk_notes.push(json!({"start": start, "rows": rows, "notes": note["notes"], "launches": note["launches"]}));
        if c + 1 < parts.len() {
            s3.s2.l0.dev.release_to(mark)?;
        }
    }
    let prefill_s = t0.elapsed().as_secs_f64();
    let mut out = owner.then(PromptOut::default);
    let mut controls = Vec::new();
    let mut capture = Value::Null;
    // The first token, from the last chunk's logits.
    let first = if owner { Some(s3.s2.l0.dev.sample_greedy(s3.s2.last_logits, VOCAB)?) } else { None };
    s3.s2.l0.dev.release_to(mark)?;
    let mut decision = decide(ctl, inputs, index, 0, first.as_ref(), out.as_mut(), run)?;
    let t1 = Instant::now();
    let mut k = 0usize;
    while !decision.end {
        k += 1;
        let position = (n + k - 1) as i64;
        let feed = if owner { Feed::serving(decision.token, position) } else { Feed::idle(PAD_TOKEN) };
        if !s3.captured() {
            // The first decode step of the run: one eager body (loads every module, fixes the record
            // layout), then the capture; the eager body's scratch is released, the graph's arena stays.
            let m = s3.s2.l0.dev.alloc_mark();
            s3.feed(&feed)?;
            let eager = s3.eager_step()?;
            capture = json!({"prompt": p.id, "step": k, "eager_launches": eager["launches"], "graph": s3.capture()?});
            s3.s2.l0.dev.release_to(m)?;
        }
        let check = control_step(k);
        let control = if check {
            let cf = if owner { feed } else { Feed::idle(CONTROL_PAD_TOKEN) };
            s3.feed(&cf)?;
            s3.replay()?;
            Some(s3.collect()?)
        } else {
            None
        };
        s3.feed(&feed)?;
        s3.replay()?;
        let sampled = if owner { Some(s3.s2.l0.dev.sample_greedy(s3.logits_ptr()?, VOCAB)?) } else { None };
        if let Some(control) = control {
            let graph = s3.collect()?;
            let d = first_difference(&graph, &control, p.owner, owner)?;
            controls.push(json!({"step": k, "idle_row_dependence": d}));
        }
        decision = decide(ctl, inputs, index, k, sampled.as_ref(), out.as_mut(), run)?;
    }
    let report = json!({"id": p.id, "index": index, "owner": p.owner, "serving": owner, "prompt_tokens": n,
                        "chunks": chunk_notes, "decode_steps": k, "controls": controls, "capture": capture,
                        "prefill_s": (prefill_s * 1000.0).round() / 1000.0,
                        "decode_s": (t1.elapsed().as_secs_f64() * 1000.0).round() / 1000.0});
    Ok((report, out))
}

/// After a token: the serving rank records it, decides and publishes; the others read the decision. The
/// decision must name this prompt and step.
fn decide(ctl: &mut Control, inputs: &S4Inputs, index: usize, step: usize, sampled: Option<&Sampled>, out: Option<&mut PromptOut>, run: &S4Run) -> Result<Decision> {
    let d = match (sampled, out) {
        (Some(s), Some(out)) => {
            out.push(s)?;
            let end = inputs.stop_ids.contains(&s.id) || out.output_ids.len() >= inputs.max_new_tokens || step >= run.decode_cap;
            let d = Decision { prompt: index as u64, step: step as u64, token: s.id, end };
            ctl.publish(d)?;
            d
        }
        (None, None) => ctl.wait()?,
        _ => return Err(err("a serving rank without its sample")),
    };
    if d.prompt != index as u64 || d.step != step as u64 {
        return Err(err(format!("decision for prompt {} step {}, this rank is at prompt {index} step {step}", d.prompt, d.step)));
    }
    Ok(d)
}

/// The serving rank's record of one prompt (the judge reads it): ids, the chosen logprobs and the top 20
/// as f32 bit patterns, and how it finished.
pub fn prompt_record(p: &Prompt, index: usize, out: &PromptOut, inputs: &S4Inputs) -> Value {
    let last = out.output_ids.last().copied();
    let finish = match last {
        Some(t) if inputs.stop_ids.contains(&t) => json!({"type": "stop", "matched": t}),
        _ if out.output_ids.len() >= inputs.max_new_tokens => json!({"type": "length", "length": out.output_ids.len()}),
        _ => json!({"type": "cap", "length": out.output_ids.len()}),
    };
    json!({"kind": "MIMO26F_S4_OUTPUT", "id": p.id, "index": index, "owner": p.owner, "prompt_tokens": p.ids.len(),
           "output_ids": out.output_ids, "chosen_bits": out.chosen_bits,
           "top_ids": out.top.iter().map(|r| r.iter().map(|x| x.0).collect::<Vec<_>>()).collect::<Vec<_>>(),
           "top_bits": out.top.iter().map(|r| r.iter().map(|x| x.1).collect::<Vec<_>>()).collect::<Vec<_>>(),
           "finish": finish})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_follow_the_chunked_prefill() {
        assert_eq!(chunks(72, 2048), vec![(0, 72)]);
        assert_eq!(chunks(2048, 2048), vec![(0, 2048)]);
        assert_eq!(chunks(4133, 2048), vec![(0, 2048), (2048, 2048), (4096, 37)]);
        let c = chunks(32677, 2048);
        assert_eq!((c.len(), c.last().copied()), (16, Some((30720, 1957))));
    }

    #[test]
    fn control_steps_are_the_first_four_and_every_32nd() {
        let s: Vec<usize> = (1..=100).filter(|&k| control_step(k)).collect();
        assert_eq!(s, vec![1, 2, 3, 4, 32, 64, 96]);
    }

    #[test]
    fn inputs_parse_and_refuse_other_settings() {
        let good = json!({"kind": "MIMO26F_S4_INPUTS", "chunk": 2048, "max_new_tokens": 256, "stop_ids": [151643, 151645],
                          "prompts_sha256": "x", "prompts": [{"id": "a", "owner": 5, "input_ids": [1, 2]}, {"id": "b", "owner": 6, "input_ids": [3]}]});
        let i = S4Inputs::parse(&good).unwrap();
        assert_eq!((i.prompts.len(), i.prompts[1].owner), (2, 6));
        assert_eq!(i.select(&["b".into()]).unwrap()[0].0, 1);
        assert!(i.select(&["c".into()]).is_err());
        let mut bad = good.clone();
        bad["chunk"] = json!(4096);
        assert!(S4Inputs::parse(&bad).is_err());
        let mut bad = good.clone();
        bad["prompts"][0]["owner"] = json!(8);
        assert!(S4Inputs::parse(&bad).is_err());
        let mut bad = good;
        bad["prompts"][0]["input_ids"] = json!([200000]);
        assert!(S4Inputs::parse(&bad).is_err());
    }

    #[test]
    fn the_control_block_carries_decisions_in_order() {
        let dir = std::env::temp_dir().join(format!("mimo26f-s4-ctl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let r0 = Rendezvous::new(&dir, 0, 2, Duration::from_secs(10)).unwrap();
        let r1 = Rendezvous::new(&dir, 1, 2, Duration::from_secs(10)).unwrap();
        let t = std::thread::spawn(move || {
            let mut c = Control::open(&r1, Duration::from_secs(10)).unwrap();
            (0..3).map(|_| c.wait().unwrap()).collect::<Vec<_>>()
        });
        let mut c = Control::open(&r0, Duration::from_secs(10)).unwrap();
        let sent: Vec<Decision> = (0..3).map(|i| Decision { prompt: 7, step: i, token: 100 + i as i64, end: i == 2 }).collect();
        for d in &sent {
            c.publish(*d).unwrap();
        }
        assert_eq!(t.join().unwrap(), sent);
        assert_eq!(c.seq(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_record_names_the_finish() {
        let inputs = S4Inputs { prompts: Vec::new(), stop_ids: vec![151645], chunk: CHUNK, max_new_tokens: 2, prompts_sha256: String::new() };
        let p = Prompt { id: "a".into(), owner: 1, ids: vec![1] };
        let s = |id| Sampled { id, chosen_bits: 0, top: vec![(id, 0); TOP_LOGPROBS] };
        let mut o = PromptOut::default();
        o.push(&s(5)).unwrap();
        o.push(&s(151645)).unwrap();
        assert_eq!(prompt_record(&p, 0, &o, &inputs)["finish"], json!({"type": "stop", "matched": 151645}));
        o.output_ids.pop();
        o.push(&s(6)).unwrap();
        assert_eq!(prompt_record(&p, 0, &o, &inputs)["finish"]["type"], json!("length"));
    }
}
