//! A resident pool of mask workers with matcher affinity.
//!
//! Every constrained request's matcher is admitted to one worker and stays
//! there until it is released: accepting committed tokens, computing the
//! draft-chain masks of a verify step and the rollback inside it all run on
//! that worker. Measured on the serving vocabularies, this is about 2.5x
//! faster at full batch than lending the matchers to fresh scoped threads
//! every step while the scheduler thread accepts tokens itself (see
//! `crates/inferground-hf-tokenizer/docs/HF-FRONTEND.md`).
//!
//! The affinity is enforced by the types: [`MaskWorkerPool::admit`] takes the
//! matcher by value and returns a [`MaskSlot`], which exposes no access to it;
//! the slot is not `Clone`, and [`MaskWorkerPool::release`] consumes it.
//!
//! ```compile_fail
//! # use inferground_grammar::pool::{MaskWorkerPool, StepRow};
//! # fn f(pool: &mut MaskWorkerPool, m: inferground_backend::GrammarHandle) {
//! let slot = pool.admit(m);
//! pool.release(slot);
//! // A released slot cannot be used again: `slot` was moved.
//! let _ = pool.step(&[StepRow { slot: &slot, accept: &[], draft: &[], row: 0 }], &mut [], 1);
//! # }
//! ```
//!
//! A matcher that panics on its worker poisons only its own slot (see
//! [`StepOutcome::poisoned`]); the worker keeps serving its other slots. This
//! relies on `panic = "unwind"`.
//!
//! Workers write their rows straight into the caller's bitmap (for example a
//! pinned host buffer). That needs raw pointers across threads, the only
//! unsafe code of this crate; the invariants are stated where it is used.

#![allow(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread::JoinHandle;

use anyhow::{anyhow, Result};
use inferground_backend::GrammarHandle;

use crate::batch::split_rows;

static NEXT_POOL: AtomicU64 = AtomicU64::new(1);

/// A request's place in a [`MaskWorkerPool`]. Not `Clone`: there is exactly
/// one per admitted matcher, and [`MaskWorkerPool::release`] consumes it.
#[derive(Debug)]
pub struct MaskSlot {
    pool: u64,
    id: u64,
    worker: usize,
}

/// One constrained row group of a step.
pub struct StepRow<'a> {
    pub slot: &'a MaskSlot,
    /// Tokens committed for this request since the last step (may be empty).
    pub accept: &'a [u32],
    /// The draft tokens of this verify step; empty without speculation.
    pub draft: &'a [u32],
    /// First bitmap row: masks go to rows `row ..= row + draft.len()`.
    pub row: usize,
}

/// What a step did for one [`StepRow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepOutcome {
    /// The matcher accepted `accept`. When false the request should end with
    /// an error; unless `poisoned`, its rows were not written.
    pub accepted: bool,
    /// The matcher panicked, in this step or an earlier one. It was dropped on
    /// its worker; the slot only answers with this outcome until released.
    /// Rows of the step in which it panicked may be partly written.
    pub poisoned: bool,
    /// After accepting: the grammar reached a state that allows only stop tokens.
    pub terminated: bool,
    /// How many draft tokens the grammar allows (0 when `accepted` is false).
    pub legal_draft: usize,
}

/// A raw view of rows of the caller's bitmap, handed to one worker.
struct Rows {
    ptr: *mut u32,
    len: usize,
}

// SAFETY: a `Rows` is created by `MaskWorkerPool::submit` from one of the
// disjoint, in-bounds slices `split_rows` cut from the caller's `&mut [u32]`,
// and only the worker it is sent to dereferences it. The caller's exclusive
// borrow of the bitmap outlives every use: `submit` is only called from
// `step_with`, which waits for every worker's reply (also when unwinding)
// before the borrow ends, and a worker drops its `Rows` before replying.
unsafe impl Send for Rows {}

struct Job {
    index: usize,
    id: u64,
    accept: Vec<u32>,
    draft: Vec<u32>,
    rows: Rows,
}

enum Command {
    Admit(u64, GrammarHandle),
    Step(Vec<Job>, Sender<Vec<(usize, Result<StepOutcome>)>>),
    Release(u64),
}

/// A fixed set of resident mask workers; see the module docs.
pub struct MaskWorkerPool {
    pool: u64,
    next_id: u64,
    senders: Vec<Sender<Command>>,
    threads: Vec<JoinHandle<()>>,
    /// Matchers owned per worker, for least-loaded admission.
    load: Vec<usize>,
    /// Rotates ties between equally loaded workers.
    cursor: usize,
}

impl MaskWorkerPool {
    /// Starts `threads` workers (at least one); pass
    /// `LaunchSpec::grammar_mask_threads()`.
    pub fn new(threads: usize) -> Self {
        let threads = threads.max(1);
        let mut senders = Vec::with_capacity(threads);
        let mut handles = Vec::with_capacity(threads);
        for w in 0..threads {
            let (tx, rx) = channel::<Command>();
            senders.push(tx);
            let handle = std::thread::Builder::new()
                .name(format!("grammar-mask-{w}"))
                .spawn(move || worker(rx))
                .expect("spawn a grammar mask worker");
            handles.push(handle);
        }
        Self {
            pool: NEXT_POOL.fetch_add(1, Ordering::Relaxed),
            next_id: 0,
            senders,
            threads: handles,
            load: vec![0; threads],
            cursor: 0,
        }
    }

    /// Number of workers.
    pub fn threads(&self) -> usize {
        self.senders.len()
    }

    /// Matchers currently admitted.
    pub fn admitted(&self) -> usize {
        self.load.iter().sum()
    }

    /// Moves `matcher` to the least-loaded worker for the rest of its life.
    pub fn admit(&mut self, matcher: GrammarHandle) -> MaskSlot {
        let n = self.load.len();
        let worker = (0..n)
            .map(|i| (self.cursor + i) % n)
            .min_by_key(|&w| self.load[w])
            .expect("at least one worker");
        self.cursor = (worker + 1) % n;
        let id = self.next_id;
        self.next_id += 1;
        self.load[worker] += 1;
        // A worker only exits when the pool is dropped or after a matcher
        // panicked; a lost admission then surfaces as an error on the next step.
        let _ = self.senders[worker].send(Command::Admit(id, matcher));
        MaskSlot {
            pool: self.pool,
            id,
            worker,
        }
    }

    /// Drops the slot's matcher on its worker.
    pub fn release(&mut self, slot: MaskSlot) {
        if slot.pool != self.pool {
            return;
        }
        self.load[slot.worker] = self.load[slot.worker].saturating_sub(1);
        let _ = self.senders[slot.worker].send(Command::Release(slot.id));
    }

    /// One step for `rows` (`words` words per bitmap row), blocking until every
    /// worker is done. Per row: accept `accept`, then write the draft-chain
    /// masks of `draft` into rows `row ..= row + draft.len()`. Rows past the
    /// first illegal draft token keep the value the caller wrote (set them
    /// all-allow beforehand). Fails without writing anything when a slot is
    /// from another pool or the row ranges overlap or leave the bitmap.
    pub fn step(&mut self, rows: &[StepRow<'_>], bitmap: &mut [u32], words: usize) -> Result<Vec<StepOutcome>> {
        self.step_with(rows, bitmap, words, || ()).map(|(outcomes, ())| outcomes)
    }

    /// As [`step`](Self::step), running `during` on the calling thread while
    /// the workers compute (for example to launch device work). Returns after
    /// both `during` and every worker are done; if `during` panics, the panic
    /// propagates only after the workers are done with the bitmap.
    pub fn step_with<R>(
        &mut self,
        rows: &[StepRow<'_>],
        bitmap: &mut [u32],
        words: usize,
        during: impl FnOnce() -> R,
    ) -> Result<(Vec<StepOutcome>, R)> {
        let pending = self.submit(rows, bitmap, words)?;
        let result = during();
        let outcomes = pending.wait()?;
        Ok((outcomes, result))
    }

    /// Hands the step to the workers. The returned [`Pending`] must be waited
    /// for (its `Drop` waits too) before `bitmap` is touched again; it is
    /// private so that no caller can leak it.
    fn submit(&mut self, rows: &[StepRow<'_>], bitmap: &mut [u32], words: usize) -> Result<Pending> {
        for r in rows {
            if r.slot.pool != self.pool {
                return Err(anyhow!("mask slot {} belongs to another pool", r.slot.id));
            }
        }
        let ranges: Vec<(usize, usize)> = rows.iter().map(|r| (r.row, r.draft.len() + 1)).collect();
        let slices = split_rows(bitmap, words, &ranges)?;
        let mut jobs: Vec<Vec<Job>> = (0..self.senders.len()).map(|_| Vec::new()).collect();
        for (index, (r, slice)) in rows.iter().zip(slices).enumerate() {
            jobs[r.slot.worker].push(Job {
                index,
                id: r.slot.id,
                accept: r.accept.to_vec(),
                draft: r.draft.to_vec(),
                rows: Rows {
                    ptr: slice.as_mut_ptr(),
                    len: slice.len(),
                },
            });
        }
        let (reply_tx, reply) = channel();
        let mut waiting = 0;
        let mut lost = false;
        for (w, worker_jobs) in jobs.into_iter().enumerate() {
            if worker_jobs.is_empty() {
                continue;
            }
            // A failed send returns the jobs (and their row pointers) unused.
            if self.senders[w].send(Command::Step(worker_jobs, reply_tx.clone())).is_ok() {
                waiting += 1;
            } else {
                lost = true;
            }
        }
        Ok(Pending {
            reply,
            waiting,
            lost,
            outcomes: vec![None; rows.len()],
        })
    }
}

/// Replies still owed by the workers of one step.
struct Pending {
    reply: Receiver<Vec<(usize, Result<StepOutcome>)>>,
    waiting: usize,
    lost: bool,
    outcomes: Vec<Option<Result<StepOutcome, String>>>,
}

impl Pending {
    fn drain(&mut self) {
        while self.waiting > 0 {
            match self.reply.recv() {
                Ok(results) => {
                    for (index, r) in results {
                        self.outcomes[index] = Some(r.map_err(|e| e.to_string()));
                    }
                }
                // Every sender is gone: the remaining workers died, and a dead
                // worker no longer holds row pointers.
                Err(_) => self.lost = true,
            }
            self.waiting -= 1;
        }
    }

    fn wait(mut self) -> Result<Vec<StepOutcome>> {
        self.drain();
        if self.lost {
            return Err(anyhow!("a grammar mask worker is gone (a matcher panicked)"));
        }
        std::mem::take(&mut self.outcomes)
            .into_iter()
            .map(|o| match o {
                Some(Ok(outcome)) => Ok(outcome),
                Some(Err(e)) => Err(anyhow!(e)),
                None => Err(anyhow!("a grammar mask worker returned no result for a row")),
            })
            .collect()
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        self.drain();
    }
}

/// Dropping the pool closes every worker's queue; each worker drops the
/// matchers it still owns (slots never released included) and exits, and the
/// pool joins them all.
impl Drop for MaskWorkerPool {
    fn drop(&mut self) {
        self.senders.clear();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

const POISONED: StepOutcome = StepOutcome {
    accepted: false,
    poisoned: true,
    terminated: false,
    legal_draft: 0,
};

/// Drops a matcher, containing a panic in its `Drop`.
fn drop_contained(m: GrammarHandle) {
    let _ = catch_unwind(AssertUnwindSafe(move || drop(m)));
}

fn worker(rx: Receiver<Command>) {
    let mut owned: HashMap<u64, GrammarHandle> = HashMap::new();
    // Slots whose matcher panicked; they answer `POISONED` until released.
    let mut poisoned: HashSet<u64> = HashSet::new();
    while let Ok(cmd) = rx.recv() {
        match cmd {
            Command::Admit(id, matcher) => {
                owned.insert(id, matcher);
            }
            Command::Release(id) => {
                poisoned.remove(&id);
                if let Some(m) = owned.remove(&id) {
                    drop_contained(m);
                }
            }
            Command::Step(jobs, reply) => {
                let mut results = Vec::with_capacity(jobs.len());
                for job in jobs {
                    let Job { index, id, accept, draft, rows } = job;
                    if poisoned.contains(&id) {
                        results.push((index, Ok(POISONED)));
                        continue;
                    }
                    let Some(m) = owned.get_mut(&id) else {
                        results.push((index, Err(anyhow!("mask slot {id} is not admitted on this worker"))));
                        continue;
                    };
                    // A panic inside the matcher (an internal assertion, say)
                    // must cost only this slot: catch it, drop the matcher and
                    // keep serving the worker's other slots.
                    let run = catch_unwind(AssertUnwindSafe(|| {
                        if !m.accept(&accept) {
                            return StepOutcome { accepted: false, poisoned: false, terminated: m.is_terminated(), legal_draft: 0 };
                        }
                        // SAFETY: see `unsafe impl Send for Rows`: these rows
                        // are disjoint from every other job's, in bounds of
                        // the caller's bitmap, and the caller does not touch
                        // the bitmap until this worker replies.
                        let out = unsafe { std::slice::from_raw_parts_mut(rows.ptr, rows.len) };
                        let legal_draft = m.fill_draft_masks(&draft, out);
                        StepOutcome { accepted: true, poisoned: false, terminated: m.is_terminated(), legal_draft }
                    }));
                    match run {
                        Ok(outcome) => results.push((index, Ok(outcome))),
                        Err(_) => {
                            if let Some(m) = owned.remove(&id) {
                                drop_contained(m);
                            }
                            poisoned.insert(id);
                            results.push((index, Ok(POISONED)));
                        }
                    }
                }
                let _ = reply.send(results);
            }
        }
    }
    for (_, m) in owned.drain() {
        drop_contained(m);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GrammarCompiler, GrammarSpec, VocabTokenEnv};

    /// Tokens: 0 "a", 1 "b", 2 "ab", 3 "c", 4 eos.
    fn compiler() -> GrammarCompiler {
        let vocab: Vec<Vec<u8>> = ["a", "b", "ab", "c", "\u{0}eos"].iter().map(|t| t.as_bytes().to_vec()).collect();
        GrammarCompiler::from_tok_env(VocabTokenEnv::from_vocab(vocab, 4).unwrap(), vec![4]).unwrap()
    }

    /// Per request and step: (accept, draft).
    type Script = Vec<Vec<(Vec<u32>, Vec<u32>)>>;

    fn script() -> Script {
        let s = |a: &[u32], d: &[u32]| (a.to_vec(), d.to_vec());
        vec![
            vec![s(&[], &[0, 1, 2]), s(&[0, 1], &[2, 3]), s(&[2], &[3])],
            vec![s(&[], &[2, 3]), s(&[2], &[0, 0]), s(&[0], &[1, 3])],
            vec![s(&[], &[]), s(&[0], &[1]), s(&[1, 3], &[4])],
            vec![s(&[], &[3]), s(&[1], &[0]), s(&[], &[])],
            vec![s(&[], &[0, 0, 1]), s(&[2, 2], &[3, 4]), s(&[3], &[])],
        ]
    }

    /// Rows of each step, laid out request after request.
    fn layout(step: &[(Vec<u32>, Vec<u32>)]) -> (Vec<usize>, usize) {
        let mut first = Vec::new();
        let mut next = 0;
        for (_, draft) in step {
            first.push(next);
            next += draft.len() + 1;
        }
        (first, next)
    }

    /// The reference: each request's own handle, called directly.
    fn direct(c: &GrammarCompiler, spec: &GrammarSpec, script: &Script) -> Vec<(Vec<u32>, Vec<StepOutcome>)> {
        let words = c.words();
        let handles: Vec<_> = script.iter().map(|_| c.compile(spec).unwrap()).collect();
        let mut alive = vec![true; script.len()];
        (0..script[0].len())
            .map(|s| {
                let step: Vec<_> = script.iter().map(|r| r[s].clone()).collect();
                let (first, total) = layout(&step);
                let mut bitmap = vec![u32::MAX; total * words];
                let outcomes = step
                    .iter()
                    .zip(&handles)
                    .enumerate()
                    .map(|(i, ((accept, draft), h))| {
                        if !alive[i] || h.accept_tokens(accept).is_err() {
                            alive[i] = false;
                            return StepOutcome { accepted: false, poisoned: false, terminated: h.is_terminated() || h.is_stopped(), legal_draft: 0 };
                        }
                        let legal_draft = h.fill_draft_masks(first[i], draft, &mut bitmap).unwrap();
                        StepOutcome { accepted: true, poisoned: false, terminated: h.is_terminated() || h.is_stopped(), legal_draft }
                    })
                    .collect();
                (bitmap, outcomes)
            })
            .collect()
    }

    fn pooled(c: &GrammarCompiler, spec: &GrammarSpec, script: &Script, threads: usize) -> Vec<(Vec<u32>, Vec<StepOutcome>)> {
        let words = c.words();
        let mut pool = MaskWorkerPool::new(threads);
        let slots: Vec<MaskSlot> = script.iter().map(|_| pool.admit(GrammarHandle::new(c.compile(spec).unwrap()))).collect();
        let mut alive = vec![true; script.len()];
        let mut out = Vec::new();
        for s in 0..script[0].len() {
            let step: Vec<_> = script.iter().map(|r| r[s].clone()).collect();
            let (first, total) = layout(&step);
            let mut bitmap = vec![u32::MAX; total * words];
            let rows: Vec<StepRow<'_>> = step
                .iter()
                .zip(&slots)
                .zip(&first)
                .enumerate()
                .filter(|(i, _)| alive[*i])
                .map(|(_, (((accept, draft), slot), &row))| StepRow { slot, accept, draft, row })
                .collect();
            let got = pool.step(&rows, &mut bitmap, words).unwrap();
            // Re-expand to one outcome per request (rejected requests left the step).
            let mut it = got.into_iter();
            let mut outcomes = Vec::new();
            for live in alive.iter_mut() {
                if *live {
                    let o = it.next().unwrap();
                    *live = o.accepted;
                    outcomes.push(o);
                } else {
                    outcomes.push(StepOutcome { accepted: false, poisoned: false, terminated: false, legal_draft: 0 });
                }
            }
            out.push((bitmap, outcomes));
        }
        for slot in slots {
            pool.release(slot);
        }
        assert_eq!(pool.admitted(), 0);
        out
    }

    #[test]
    fn pool_matches_direct_calls_on_any_thread_count() {
        let c = compiler();
        let spec = GrammarSpec::Regex("(ab)+c".into());
        let script = script();
        let want = direct(&c, &spec, &script);
        for threads in [1, 3, 8] {
            let got = pooled(&c, &spec, &script, threads);
            for (s, ((gb, go), (wb, wo))) in got.iter().zip(&want).enumerate() {
                assert_eq!(gb, wb, "threads={threads} step={s}: bitmap");
                for (i, (g, w)) in go.iter().zip(wo).enumerate() {
                    if w.accepted {
                        assert_eq!(g, w, "threads={threads} step={s} request={i}");
                    } else {
                        assert!(!g.accepted, "threads={threads} step={s} request={i}: should be rejected");
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_foreign_slots_and_overlapping_rows_without_writing() {
        let c = compiler();
        let spec = GrammarSpec::Regex("(ab)+c".into());
        let words = c.words();
        let mut a = MaskWorkerPool::new(2);
        let mut b = MaskWorkerPool::new(2);
        let sa = a.admit(GrammarHandle::new(c.compile(&spec).unwrap()));
        let sb = b.admit(GrammarHandle::new(c.compile(&spec).unwrap()));
        let mut bitmap = vec![u32::MAX; 4 * words];
        let foreign = [StepRow { slot: &sb, accept: &[], draft: &[], row: 0 }];
        assert!(a.step(&foreign, &mut bitmap, words).is_err());
        let sa2 = a.admit(GrammarHandle::new(c.compile(&spec).unwrap()));
        let overlap = [
            StepRow { slot: &sa, accept: &[], draft: &[0, 1], row: 0 },
            StepRow { slot: &sa2, accept: &[], draft: &[], row: 2 },
        ];
        assert!(a.step(&overlap, &mut bitmap, words).is_err());
        let past = [StepRow { slot: &sa, accept: &[], draft: &[0, 1, 2, 3], row: 0 }];
        assert!(a.step(&past, &mut bitmap, words).is_err());
        assert!(bitmap.iter().all(|&w| w == u32::MAX), "nothing written");
        // A foreign slot is ignored by release.
        a.release(sb);
        assert_eq!(a.admitted(), 2);
        a.release(sa);
        a.release(sa2);
        assert_eq!(a.admitted(), 0);
    }

    #[test]
    fn rejected_accept_leaves_rows_untouched() {
        let c = compiler();
        let words = c.words();
        let mut pool = MaskWorkerPool::new(3);
        let slot = pool.admit(GrammarHandle::new(c.compile(&GrammarSpec::Regex("(ab)+c".into())).unwrap()));
        let mut bitmap = vec![u32::MAX; 2 * words];
        // "b" cannot start the output.
        let rows = [StepRow { slot: &slot, accept: &[1], draft: &[0], row: 0 }];
        let got = pool.step(&rows, &mut bitmap, words).unwrap();
        assert!(!got[0].accepted);
        assert_eq!(got[0].legal_draft, 0);
        assert!(bitmap.iter().all(|&w| w == u32::MAX));
        pool.release(slot);
    }

    #[test]
    fn step_with_runs_the_callback_while_the_workers_compute() {
        let c = compiler();
        let words = c.words();
        let mut pool = MaskWorkerPool::new(2);
        let slot = pool.admit(GrammarHandle::new(c.compile(&GrammarSpec::Regex("(ab)+c".into())).unwrap()));
        let mut bitmap = vec![u32::MAX; 2 * words];
        let rows = [StepRow { slot: &slot, accept: &[], draft: &[2], row: 0 }];
        let (got, value) = pool.step_with(&rows, &mut bitmap, words, || 7).unwrap();
        assert_eq!(value, 7);
        assert_eq!(got[0], StepOutcome { accepted: true, poisoned: false, terminated: false, legal_draft: 1 });
        pool.release(slot);
    }

    #[test]
    fn least_loaded_admission_spreads_and_refills() {
        let c = compiler();
        let spec = GrammarSpec::Regex("(ab)+c".into());
        let mut pool = MaskWorkerPool::new(3);
        let slots: Vec<MaskSlot> = (0..6).map(|_| pool.admit(GrammarHandle::new(c.compile(&spec).unwrap()))).collect();
        let mut per = [0; 3];
        slots.iter().for_each(|s| per[s.worker] += 1);
        assert_eq!(per, [2, 2, 2]);
        let mut slots = slots.into_iter();
        let first = slots.next().unwrap();
        let freed = first.worker;
        pool.release(first);
        let again = pool.admit(GrammarHandle::new(c.compile(&spec).unwrap()));
        assert_eq!(again.worker, freed, "the freed worker is the least loaded");
        pool.release(again);
        slots.for_each(|s| pool.release(s));
        assert_eq!(pool.admitted(), 0);
    }

    /// A matcher that panics when it is asked to accept token 99, and counts
    /// its drops.
    struct Bomb {
        drops: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl inferground_backend::GrammarMatcher for Bomb {
        fn fill_mask(&mut self, bitmap: &mut [u32]) {
            bitmap.fill(1);
        }
        fn accept(&mut self, tokens: &[u32]) -> bool {
            assert!(!tokens.contains(&99), "injected matcher panic");
            true
        }
        fn valid_prefix(&mut self, draft: &[u32]) -> usize {
            draft.len()
        }
        fn rollback(&mut self, _n: usize) {}
        fn is_terminated(&self) -> bool {
            false
        }
        fn vocab_words(&self) -> usize {
            1
        }
    }

    impl Drop for Bomb {
        fn drop(&mut self) {
            self.drops.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[test]
    fn a_panicking_matcher_poisons_only_its_slot() {
        let c = compiler();
        let spec = GrammarSpec::Regex("(ab)+c".into());
        let words = c.words();
        let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        // One worker: the bomb shares it with both real matchers.
        let mut pool = MaskWorkerPool::new(1);
        let good1 = pool.admit(GrammarHandle::new(c.compile(&spec).unwrap()));
        let bomb = pool.admit(GrammarHandle::new(Bomb { drops: drops.clone() }));
        let good2 = pool.admit(GrammarHandle::new(c.compile(&spec).unwrap()));
        let ref1 = c.compile(&spec).unwrap();
        let ref2 = c.compile(&spec).unwrap();
        // The regex forces the bytes "ab" first, and llguidance then allows
        // only their canonical token, so drafts and accepts use token 2 ("ab")
        // rather than "a" "b". After "ab" the grammar may repeat or take "c".
        // Step 1: the bomb panics between two healthy rows.
        let mut bitmap = vec![u32::MAX; 5 * words];
        let rows = [
            StepRow { slot: &good1, accept: &[], draft: &[2, 3], row: 0 },
            StepRow { slot: &bomb, accept: &[99], draft: &[], row: 3 },
            StepRow { slot: &good2, accept: &[], draft: &[], row: 4 },
        ];
        let got = pool.step(&rows, &mut bitmap, words).unwrap();
        let mut want = vec![u32::MAX; 5 * words];
        let legal1 = ref1.fill_draft_masks(0, &[2, 3], &mut want).unwrap();
        assert!(legal1 >= 1, "the reference accepts at least the forced token");
        ref2.fill_mask(4, &mut want).unwrap();
        let healthy = |legal_draft| StepOutcome { accepted: true, poisoned: false, terminated: false, legal_draft };
        assert_eq!(got[0], healthy(legal1));
        assert_eq!(got[1], POISONED);
        assert_eq!(got[2], healthy(0));
        assert_eq!(&bitmap[..3 * words], &want[..3 * words]);
        assert_eq!(&bitmap[4 * words..], &want[4 * words..]);
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 1, "the panicked matcher was dropped");
        // Step 2: the worker still serves the healthy slots; the bomb stays poisoned.
        let mut bitmap = vec![u32::MAX; 4 * words];
        let rows = [
            StepRow { slot: &good1, accept: &[2], draft: &[3], row: 0 },
            StepRow { slot: &bomb, accept: &[], draft: &[], row: 2 },
            StepRow { slot: &good2, accept: &[2], draft: &[], row: 3 },
        ];
        let got = pool.step(&rows, &mut bitmap, words).unwrap();
        let mut want = vec![u32::MAX; 4 * words];
        ref1.accept_tokens(&[2]).unwrap();
        let legal1 = ref1.fill_draft_masks(0, &[3], &mut want).unwrap();
        ref2.accept_tokens(&[2]).unwrap();
        ref2.fill_mask(3, &mut want).unwrap();
        assert_eq!(got[0], StepOutcome { accepted: true, poisoned: false, terminated: ref1.is_terminated() || ref1.is_stopped(), legal_draft: legal1 });
        assert_eq!(got[1], POISONED);
        assert_eq!(got[2], StepOutcome { accepted: true, poisoned: false, terminated: ref2.is_terminated() || ref2.is_stopped(), legal_draft: 0 });
        assert_eq!(bitmap, want, "the poisoned slot wrote nothing");
        pool.release(bomb);
        pool.release(good1);
        pool.release(good2);
        assert_eq!(pool.admitted(), 0);
        // The pool keeps working after the release of a poisoned slot.
        let again = pool.admit(GrammarHandle::new(c.compile(&spec).unwrap()));
        let mut bitmap = vec![u32::MAX; words];
        let got = pool.step(&[StepRow { slot: &again, accept: &[], draft: &[], row: 0 }], &mut bitmap, words).unwrap();
        assert!(got[0].accepted);
        pool.release(again);
    }

    #[test]
    fn dropping_the_pool_joins_workers_and_drops_unreleased_matchers() {
        let drops = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (tx, rx) = channel();
        let counter = drops.clone();
        std::thread::spawn(move || {
            let mut pool = MaskWorkerPool::new(4);
            let slots: Vec<MaskSlot> = (0..10).map(|_| pool.admit(GrammarHandle::new(Bomb { drops: counter.clone() }))).collect();
            let mut bitmap = vec![0u32; 10];
            let rows: Vec<StepRow<'_>> = slots.iter().enumerate().map(|(i, slot)| StepRow { slot, accept: &[], draft: &[], row: i }).collect();
            assert_eq!(pool.step(&rows, &mut bitmap, 1).unwrap().len(), 10);
            // Release three, leave seven admitted, then drop the pool.
            let mut slots = slots.into_iter();
            slots.by_ref().take(3).for_each(|s| pool.release(s));
            drop(pool);
            tx.send(()).unwrap();
        });
        rx.recv_timeout(std::time::Duration::from_secs(30)).expect("pool drop returned");
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 10, "every matcher dropped, released or not");
    }

    /// xorshift64*.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Random layouts, drafts and accepts against direct calls, with sentinel
    /// words in every row no request owns. Rejected requests are released and
    /// replaced, so admission and release churn too. 300 steps per thread count
    /// by default (about 20 s in a debug build); `IG_POOL_STRESS_STEPS` raises it.
    #[test]
    fn stress_random_layouts_match_direct_calls() {
        const SENTINEL: u32 = 0xdead_beef;
        // Tokens: 0 "a", 1 "b", 2 "c", 3 "ab", 4 "bc", 5 "cb", 6 eos.
        let vocab: Vec<Vec<u8>> = ["a", "b", "c", "ab", "bc", "cb", "\u{0}eos"].iter().map(|t| t.as_bytes().to_vec()).collect();
        let c = GrammarCompiler::from_tok_env(VocabTokenEnv::from_vocab(vocab, 6).unwrap(), vec![6]).unwrap();
        let spec = GrammarSpec::Regex("(a|bc)+".into());
        let words = c.words();
        let steps: usize = std::env::var("IG_POOL_STRESS_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
        for threads in [1usize, 3, 8, 16] {
            let mut rng = Rng(0x5eed_0000 + threads as u64);
            let mut pool = MaskWorkerPool::new(threads);
            let n = 12;
            let mut reqs: Vec<(MaskSlot, crate::GrammarHandle)> =
                (0..n).map(|_| (pool.admit(GrammarHandle::new(c.compile(&spec).unwrap())), c.compile(&spec).unwrap())).collect();
            for step in 0..steps {
                // Inputs: a random accept and draft per request.
                let inputs: Vec<(Vec<u32>, Vec<u32>)> = (0..n)
                    .map(|_| {
                        // Mostly legal continuations ("a", "bc"), sometimes any token.
                        let mut accept: Vec<u32> = Vec::new();
                        for _ in 0..rng.below(3) {
                            accept.push([0u32, 4][rng.below(2)]);
                        }
                        if rng.below(8) == 0 {
                            accept.push(rng.below(7) as u32);
                        }
                        let mut draft: Vec<u32> = Vec::new();
                        for _ in 0..rng.below(6) {
                            draft.push(rng.below(7) as u32);
                        }
                        (accept, draft)
                    })
                    .collect();
                // Layout: requests in random order, random gaps between them.
                let mut order: Vec<usize> = (0..n).collect();
                for i in (1..n).rev() {
                    order.swap(i, rng.below(i + 1));
                }
                let mut first = vec![0; n];
                let mut owned_rows = Vec::new();
                let mut next = rng.below(3);
                for &i in &order {
                    first[i] = next;
                    owned_rows.extend(next..next + inputs[i].1.len() + 1);
                    next += inputs[i].1.len() + 1 + rng.below(3);
                }
                let total = next + rng.below(3);
                let mut fresh = vec![SENTINEL; total * words];
                for &r in &owned_rows {
                    fresh[r * words..(r + 1) * words].fill(u32::MAX);
                }
                let mut want = fresh.clone();
                let mut got = fresh.clone();
                let expected: Vec<Option<(usize, bool)>> = (0..n)
                    .map(|i| {
                        let h = &reqs[i].1;
                        if h.accept_tokens(&inputs[i].0).is_err() {
                            return None;
                        }
                        let legal = h.fill_draft_masks(first[i], &inputs[i].1, &mut want).unwrap();
                        Some((legal, h.is_terminated() || h.is_stopped()))
                    })
                    .collect();
                let rows: Vec<StepRow<'_>> =
                    (0..n).map(|i| StepRow { slot: &reqs[i].0, accept: &inputs[i].0, draft: &inputs[i].1, row: first[i] }).collect();
                let outcomes = pool.step(&rows, &mut got, words).unwrap();
                drop(rows);
                for (i, o) in outcomes.iter().enumerate() {
                    assert!(!o.poisoned);
                    match expected[i] {
                        Some((legal, terminated)) => {
                            assert!(o.accepted, "threads={threads} step={step} request={i}");
                            assert_eq!((o.legal_draft, o.terminated), (legal, terminated), "threads={threads} step={step} request={i}");
                        }
                        None => assert!(!o.accepted, "threads={threads} step={step} request={i}: should be rejected"),
                    }
                }
                assert_eq!(got, want, "threads={threads} step={step}: bitmap");
                for r in 0..total {
                    if !owned_rows.contains(&r) {
                        assert!(got[r * words..(r + 1) * words].iter().all(|&w| w == SENTINEL), "threads={threads} step={step}: row {r} owned by no request was written");
                    }
                }
                // Replace rejected requests, and now and then a healthy one.
                for (i, o) in outcomes.iter().enumerate() {
                    if !o.accepted || rng.below(20) == 0 {
                        let fresh = (pool.admit(GrammarHandle::new(c.compile(&spec).unwrap())), c.compile(&spec).unwrap());
                        let (old, _) = std::mem::replace(&mut reqs[i], fresh);
                        pool.release(old);
                    }
                }
                assert_eq!(pool.admitted(), n);
            }
            for (slot, _) in reqs {
                pool.release(slot);
            }
            assert_eq!(pool.admitted(), 0);
        }
    }
}
