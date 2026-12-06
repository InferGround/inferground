//! Frontend side of structured output (json_schema, regex, EBNF).
//!
//! A request's matcher (`GrammarHandle`) cannot leave the frontend process,
//! so it stays here, admitted into the shared `MaskWorkerPool` for its whole
//! life. One coordinator thread owns the pool, the per-request state and the
//! writable view of the shared mask buffer, and is fed in order by:
//!
//! - `submit`: `Admit` (before the worker sees the request);
//! - each rank's event reader: `Accept` for the ids of every `Tokens` frame
//!   of a constrained request, `Drafts` for a step, `Release` on `End`.
//!
//! `Tokens` of step `t - 1` and `Drafts` of step `t` come over the same
//! stream, so `Accept` is always queued before the `Drafts` that needs it.
//! Every `Drafts` already queued when the coordinator wakes joins one
//! `MaskWorkerPool::step`: the eight ranks step in lockstep, so the whole DP8
//! batch is masked together. A step first accepts the request's pending
//! tokens, then writes the draft-chain masks into the rank's rows and answers
//! with a `Mask` frame carrying only metadata.

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Weak;

use inferground_backend::{GrammarHandle, RequestId};
use inferground_grammar::pool::{MaskSlot, MaskWorkerPool, StepOutcome, StepRow};

use crate::ipc::MaskRow;
use crate::mask_buffer::{FrontendMasks, MaskLayout, ROWS_PER_REQUEST};

/// Input of the coordinator thread.
pub enum GrammarMsg {
    Admit { rid: RequestId, rank: u16, matcher: GrammarHandle },
    /// Tokens committed for a request (from its `Tokens` frames).
    Accept { rid: RequestId, ids: Vec<u32> },
    Drafts { rank: u16, step: u64, rows: Vec<(RequestId, Vec<u32>)> },
    Release { rid: RequestId },
}

/// Where the coordinator's results go (the backend's shared state).
pub trait GrammarOutlet: Send + Sync + 'static {
    /// Send `ToWorker::Mask { step, rows }` to `rank`.
    fn send_mask(&self, rank: u16, step: u64, rows: Vec<MaskRow>);
    /// End the request with `Finish::Error(reason)` and cancel it on its worker.
    fn fail_request(&self, rid: RequestId, reason: String);
}

struct State {
    slot: MaskSlot,
    rank: u16,
    /// Committed since the last step; accepted at the start of the next one.
    pending: Vec<u32>,
}

/// Start the coordinator. It exits when every sender is gone or the outlet
/// was dropped; the pool (and every matcher still admitted) goes with it.
pub fn spawn<O: GrammarOutlet>(
    rx: Receiver<GrammarMsg>,
    outlet: Weak<O>,
    pool: MaskWorkerPool,
    masks: FrontendMasks,
) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("dsv41f-grammar".into())
        .spawn(move || Coordinator { pool, masks, states: HashMap::new() }.run(&rx, &outlet))
}

/// A channel for [`spawn`].
pub fn channel() -> (Sender<GrammarMsg>, Receiver<GrammarMsg>) {
    std::sync::mpsc::channel()
}

struct Coordinator {
    pool: MaskWorkerPool,
    masks: FrontendMasks,
    states: HashMap<RequestId, State>,
}

/// The answer for one row of a `Drafts` frame; failed when `error` is set.
struct Answer {
    row: MaskRow,
    error: Option<String>,
}

/// One rank's `Drafts` frame.
struct RankDrafts {
    rank: u16,
    step: u64,
    rows: Vec<(RequestId, Vec<u32>)>,
}

impl Coordinator {
    fn run<O: GrammarOutlet>(mut self, rx: &Receiver<GrammarMsg>, outlet: &Weak<O>) {
        while let Ok(first) = rx.recv() {
            let mut batch = Vec::new();
            let mut releases = Vec::new();
            let mut next = Some(first);
            while let Some(message) = next {
                match message {
                    GrammarMsg::Admit { rid, rank, matcher } => {
                        let slot = self.pool.admit(matcher);
                        if let Some(old) = self.states.insert(rid, State { slot, rank, pending: Vec::new() }) {
                            self.pool.release(old.slot);
                        }
                    }
                    GrammarMsg::Accept { rid, ids } => {
                        if let Some(state) = self.states.get_mut(&rid) {
                            state.pending.extend(ids);
                        }
                    }
                    GrammarMsg::Drafts { rank, step, rows } => batch.push(RankDrafts { rank, step, rows }),
                    // A rank waiting for its masks sends nothing else, so a
                    // release can wait until the step is done.
                    GrammarMsg::Release { rid } => releases.push(rid),
                }
                // Join every step already queued into this pool step.
                next = if batch.is_empty() { None } else { rx.try_recv().ok() };
            }
            if !batch.is_empty() {
                let Some(outlet) = outlet.upgrade() else { return };
                self.step(&batch, &*outlet);
            }
            for rid in releases {
                if let Some(state) = self.states.remove(&rid) {
                    self.pool.release(state.slot);
                }
            }
        }
    }

    fn step<O: GrammarOutlet>(&mut self, batch: &[RankDrafts], outlet: &O) {
        let layout: MaskLayout = self.masks.layout();
        let words = layout.words;
        // Per rank of the batch: its answer rows.
        let mut answers: Vec<Vec<Answer>> = Vec::with_capacity(batch.len());
        // (batch index, row index) of every pool row.
        let mut placed = Vec::new();
        let mut rows = Vec::new();
        let bitmap = self.masks.bitmap_mut();
        for (b, drafts) in batch.iter().enumerate() {
            let mut answer = Vec::with_capacity(drafts.rows.len());
            if drafts.rank >= layout.ranks {
                for (rid, _) in &drafts.rows {
                    let error = Some(format!("grammar masks: rank {} has no mask region", drafts.rank));
                    answer.push(Answer { row: MaskRow { rid: *rid, row: 0, legal_draft: 0, accepted: false, terminated: false }, error });
                }
                answers.push(answer);
                continue;
            }
            let base = layout.first_row(drafts.rank);
            let mut cursor = 0usize;
            for (rid, draft) in &drafts.rows {
                let need = draft.len() + 1;
                let error = match self.states.get(rid) {
                    None => Some("grammar masks: the request is not admitted".to_string()),
                    Some(state) if state.rank != drafts.rank => {
                        Some(format!("grammar masks: the request runs on rank {}", state.rank))
                    }
                    Some(_) if need > ROWS_PER_REQUEST || cursor + need > layout.rows_per_rank => {
                        Some(format!("grammar masks: draft of {} tokens does not fit the mask rows", draft.len()))
                    }
                    Some(state) => {
                        let start = (base + cursor) * words;
                        // Rows past the first illegal draft token stay all-allow.
                        bitmap[start..start + need * words].fill(u32::MAX);
                        rows.push(StepRow { slot: &state.slot, accept: &state.pending, draft, row: base + cursor });
                        placed.push((b, answer.len()));
                        None
                    }
                };
                let row = MaskRow { rid: *rid, row: cursor as u32, legal_draft: 0, accepted: false, terminated: false };
                if error.is_none() {
                    cursor += need;
                }
                answer.push(Answer { row, error });
            }
            answers.push(answer);
        }
        let outcomes: Result<Vec<StepOutcome>, String> =
            if rows.is_empty() { Ok(Vec::new()) } else { self.pool.step(&rows, bitmap, words).map_err(|e| format!("{e:#}")) };
        drop(rows);
        match outcomes {
            Ok(outcomes) => {
                for ((b, i), outcome) in placed.into_iter().zip(outcomes) {
                    let answer = &mut answers[b][i];
                    if outcome.accepted && !outcome.poisoned {
                        answer.row.accepted = true;
                        answer.row.terminated = outcome.terminated;
                        answer.row.legal_draft = outcome.legal_draft as u32;
                    } else if outcome.poisoned {
                        answer.error = Some("grammar matcher failed (panicked)".into());
                    } else {
                        answer.error = Some("grammar rejected a generated token".into());
                    }
                }
            }
            Err(reason) => {
                for (b, i) in placed {
                    answers[b][i].error = Some(format!("grammar masks: {reason}"));
                }
            }
        }
        for (drafts, answer) in batch.iter().zip(answers) {
            let mut mask_rows = Vec::with_capacity(answer.len());
            for Answer { row, error } in answer {
                let rid = row.rid;
                match error {
                    None => {
                        if let Some(state) = self.states.get_mut(&rid) {
                            state.pending.clear();
                        }
                        mask_rows.push(row);
                    }
                    Some(reason) => {
                        if let Some(state) = self.states.remove(&rid) {
                            self.pool.release(state.slot);
                        }
                        outlet.fail_request(rid, reason);
                        mask_rows.push(MaskRow { rid, row: 0, legal_draft: 0, accepted: false, terminated: false });
                    }
                }
            }
            outlet.send_mask(drafts.rank, drafts.step, mask_rows);
        }
    }
}

/// Toy matchers for the tests of this crate.
#[cfg(test)]
pub(crate) mod testing {
    use inferground_backend::GrammarMatcher;

    /// Vocabulary of 64 tokens. Allows `token` repeated `len` times, then only
    /// token 1 (terminated). `reject_at`: refuses to accept at that position.
    pub struct Repeat {
        pub token: u32,
        pub len: usize,
        pub pos: usize,
        pub reject_at: Option<usize>,
    }

    impl GrammarMatcher for Repeat {
        fn fill_mask(&mut self, bitmap: &mut [u32]) {
            bitmap.fill(0);
            let t = if self.pos < self.len { self.token } else { 1 };
            bitmap[(t / 32) as usize] |= 1 << (t % 32);
        }
        fn accept(&mut self, tokens: &[u32]) -> bool {
            for &t in tokens {
                if Some(self.pos) == self.reject_at || self.pos >= self.len || t != self.token {
                    return false;
                }
                self.pos += 1;
            }
            true
        }
        fn valid_prefix(&mut self, draft: &[u32]) -> usize {
            draft.iter().take(self.len.saturating_sub(self.pos)).take_while(|&&t| t == self.token).count()
        }
        fn rollback(&mut self, n: usize) {
            self.pos -= n;
        }
        fn is_terminated(&self) -> bool {
            self.pos >= self.len
        }
        fn vocab_words(&self) -> usize {
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::testing::Repeat;
    use crate::mask_buffer::{MaskFile, WorkerMasks};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    #[derive(Default)]
    struct Outlet {
        masks: Mutex<Vec<(u16, u64, Vec<MaskRow>)>>,
        failed: Mutex<Vec<(RequestId, String)>>,
    }

    impl GrammarOutlet for Outlet {
        fn send_mask(&self, rank: u16, step: u64, rows: Vec<MaskRow>) {
            self.masks.lock().unwrap().push((rank, step, rows));
        }
        fn fail_request(&self, rid: RequestId, reason: String) {
            self.failed.lock().unwrap().push((rid, reason));
        }
    }

    fn wait_masks(outlet: &Outlet, count: usize) -> Vec<(u16, u64, Vec<MaskRow>)> {
        for _ in 0..1000 {
            if outlet.masks.lock().unwrap().len() >= count {
                return std::mem::take(&mut *outlet.masks.lock().unwrap());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        panic!("no masks");
    }

    #[test]
    fn steps_accept_mask_along_drafts_and_fail_rejected_requests() {
        let layout = MaskLayout { ranks: 2, rows_per_rank: 12, words: 2 };
        let dir = std::env::temp_dir().join(format!("dsv41f-grammar-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(crate::mask_buffer::FILE_NAME);
        let front = FrontendMasks::create(&path, layout).unwrap();
        let file = MaskFile { path: path.clone(), layout };
        let views = [WorkerMasks::open(&file, 0).unwrap(), WorkerMasks::open(&file, 1).unwrap()];
        let outlet = Arc::new(Outlet::default());
        let (tx, rx) = channel();
        let thread = spawn(rx, Arc::downgrade(&outlet), MaskWorkerPool::new(2), front).unwrap();
        let matcher = |len, reject_at| GrammarHandle::new(Repeat { token: 20, len, pos: 0, reject_at });
        tx.send(GrammarMsg::Admit { rid: RequestId(1), rank: 0, matcher: matcher(4, None) }).unwrap();
        tx.send(GrammarMsg::Admit { rid: RequestId(2), rank: 1, matcher: matcher(9, Some(1)) }).unwrap();
        tx.send(GrammarMsg::Admit { rid: RequestId(3), rank: 1, matcher: matcher(9, None) }).unwrap();
        // Step 1: prefill rows (no draft) on both ranks, plus an unknown rid.
        tx.send(GrammarMsg::Drafts { rank: 0, step: 1, rows: vec![(RequestId(1), vec![])] }).unwrap();
        tx.send(GrammarMsg::Drafts { rank: 1, step: 1, rows: vec![(RequestId(2), vec![]), (RequestId(9), vec![]), (RequestId(3), vec![])] })
            .unwrap();
        let mut got = wait_masks(&outlet, 2);
        got.sort_by_key(|m| m.0);
        let allowed = |view: &WorkerMasks, row: u32| -> Vec<u32> {
            let words = view.words();
            let bits = &view.region()[row as usize * words..(row as usize + 1) * words];
            (0..64).filter(|&t| bits[t as usize / 32] & (1 << (t % 32)) != 0).collect()
        };
        assert_eq!(got[0].2, vec![MaskRow { rid: RequestId(1), row: 0, legal_draft: 0, accepted: true, terminated: false }]);
        assert_eq!(allowed(&views[0], 0), vec![20]);
        assert_eq!(got[1].2[0], MaskRow { rid: RequestId(2), row: 0, legal_draft: 0, accepted: true, terminated: false });
        assert!(!got[1].2[1].accepted, "an unknown request gets no rows");
        assert_eq!(got[1].2[2], MaskRow { rid: RequestId(3), row: 1, legal_draft: 0, accepted: true, terminated: false });
        assert_eq!(allowed(&views[1], 1), vec![20]);
        assert_eq!(outlet.failed.lock().unwrap().len(), 1);
        // Step 2: rid 1 committed one token and drafts five; the grammar
        // allows three more (length 4), then only the stop token.
        tx.send(GrammarMsg::Accept { rid: RequestId(1), ids: vec![20] }).unwrap();
        tx.send(GrammarMsg::Accept { rid: RequestId(2), ids: vec![20, 20] }).unwrap();
        tx.send(GrammarMsg::Drafts { rank: 0, step: 2, rows: vec![(RequestId(1), vec![20; 5])] }).unwrap();
        tx.send(GrammarMsg::Drafts { rank: 1, step: 2, rows: vec![(RequestId(2), vec![20])] }).unwrap();
        let mut got = wait_masks(&outlet, 2);
        got.sort_by_key(|m| m.0);
        assert_eq!(got[0].2, vec![MaskRow { rid: RequestId(1), row: 0, legal_draft: 3, accepted: true, terminated: false }]);
        for row in 0..3 {
            assert_eq!(allowed(&views[0], row), vec![20], "row {row}");
        }
        assert_eq!(allowed(&views[0], 3), vec![1], "after three drafts only the stop token");
        assert_eq!(allowed(&views[0], 4).len(), 64, "rows past the first illegal draft allow all");
        assert!(!got[1].2[0].accepted, "rid 2 refuses its second token");
        let failed = outlet.failed.lock().unwrap().clone();
        assert_eq!(failed.len(), 2);
        assert_eq!(failed[1].0, RequestId(2));
        assert!(failed[1].1.contains("rejected"), "{}", failed[1].1);
        // Step 3: rid 1 committed all four tokens: terminated.
        tx.send(GrammarMsg::Accept { rid: RequestId(1), ids: vec![20, 20, 20] }).unwrap();
        tx.send(GrammarMsg::Drafts { rank: 0, step: 3, rows: vec![(RequestId(1), vec![20; 5])] }).unwrap();
        let got = wait_masks(&outlet, 1);
        assert_eq!(got[0], (0, 3, vec![MaskRow { rid: RequestId(1), row: 0, legal_draft: 0, accepted: true, terminated: true }]));
        tx.send(GrammarMsg::Release { rid: RequestId(1) }).unwrap();
        tx.send(GrammarMsg::Release { rid: RequestId(3) }).unwrap();
        drop(tx);
        thread.join().unwrap();
        drop(views);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
