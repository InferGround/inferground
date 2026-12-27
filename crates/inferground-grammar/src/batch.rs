//! Batch mask filling for a decode step: one row per constrained request, or
//! one row per draft position (K draft tokens give K + 1 rows), computed on a
//! fixed number of threads.
//!
//! The thread count is explicit (default [`DEFAULT_MASK_THREADS`]): on the
//! serving hosts the GPU workers' launch threads are pinned and sensitive to
//! CPU contention, so the mask pool must not grow with the machine's core
//! count. Measurements and the per-step budget are in
//! `crates/inferground-hf-tokenizer/docs/HF-FRONTEND.md`.

use anyhow::{anyhow, Result};

use crate::gate::ReasoningGate;
use crate::handle::GrammarHandle;

/// Threads a step's mask fill uses unless told otherwise.
pub const DEFAULT_MASK_THREADS: usize = 8;

/// Anything that writes mask rows: this crate's [`GrammarHandle`] and
/// [`ReasoningGate`], and the backend-side `inferground_backend::GrammarHandle`
/// (any boxed `GrammarMatcher`).
///
/// The batch functions take each source by `&mut` and give it to one thread
/// at a time, so a source only needs to be `Send`. Which threads run the work
/// is the caller's choice: these functions use scoped threads, and a resident
/// worker pool can call the same methods on the sources it owns.
pub trait MaskSource: Send {
    /// `u32` words per row.
    fn mask_words(&self) -> usize;
    /// Write the next-token mask into `row` (one row of `mask_words` words).
    fn fill_row(&mut self, row: &mut [u32]) -> Result<()>;
    /// Write the masks of a draft chain into `rows` (`draft.len() + 1` rows,
    /// rows after the first illegal draft token left as they are) and return
    /// how many draft tokens the grammar accepts. The state is unchanged on
    /// return.
    fn fill_draft_rows(&mut self, draft: &[u32], rows: &mut [u32]) -> Result<usize>;
}

impl MaskSource for GrammarHandle {
    fn mask_words(&self) -> usize {
        self.words()
    }
    fn fill_row(&mut self, row: &mut [u32]) -> Result<()> {
        self.fill_mask(0, row)
    }
    fn fill_draft_rows(&mut self, draft: &[u32], rows: &mut [u32]) -> Result<usize> {
        self.fill_draft_masks(0, draft, rows)
    }
}

impl MaskSource for ReasoningGate {
    fn mask_words(&self) -> usize {
        self.words()
    }
    fn fill_row(&mut self, row: &mut [u32]) -> Result<()> {
        ReasoningGate::fill_mask(self, 0, row)
    }
    fn fill_draft_rows(&mut self, draft: &[u32], rows: &mut [u32]) -> Result<usize> {
        ReasoningGate::fill_draft_masks(self, 0, draft, rows)
    }
}

/// The backend's request-owned matcher. `GrammarMatcher` reports no errors:
/// a matcher in error writes its fallback mask (EOS only for this crate's
/// matchers).
impl MaskSource for inferground_backend::GrammarHandle {
    fn mask_words(&self) -> usize {
        self.vocab_words()
    }
    fn fill_row(&mut self, row: &mut [u32]) -> Result<()> {
        self.fill_mask(row);
        Ok(())
    }
    fn fill_draft_rows(&mut self, draft: &[u32], rows: &mut [u32]) -> Result<usize> {
        Ok(self.fill_draft_masks(draft, rows))
    }
}

/// One request's draft chain in a batch: masks go to rows
/// `base_row ..= base_row + draft.len()`.
pub struct DraftRows<'a> {
    pub source: &'a mut dyn MaskSource,
    pub base_row: usize,
    pub draft: &'a [u32],
}

/// Split `bitmap` into the disjoint row ranges `(start_row, rows)`, in the
/// order given. Errors when a range is out of bounds or overlaps another.
pub(crate) fn split_rows<'b>(bitmap: &'b mut [u32], words: usize, ranges: &[(usize, usize)]) -> Result<Vec<&'b mut [u32]>> {
    let mut order: Vec<usize> = (0..ranges.len()).collect();
    order.sort_by_key(|&i| ranges[i].0);
    let mut slots: Vec<Option<&'b mut [u32]>> = (0..ranges.len()).map(|_| None).collect();
    let mut rest = bitmap;
    let mut consumed_rows = 0usize;
    for i in order {
        let (start, rows) = ranges[i];
        if start < consumed_rows {
            return Err(anyhow!("mask rows {start}..{} overlap another request", start + rows));
        }
        let skip = (start - consumed_rows) * words;
        let take = rows * words;
        if skip + take > rest.len() {
            return Err(anyhow!("mask rows {start}..{} are past the bitmap", start + rows));
        }
        let (_, tail) = std::mem::take(&mut rest).split_at_mut(skip);
        let (mine, tail) = tail.split_at_mut(take);
        slots[i] = Some(mine);
        rest = tail;
        consumed_rows = start + rows;
    }
    Ok(slots.into_iter().map(|s| s.expect("every range assigned")).collect())
}

/// Run `job(item)` over the items on at most `threads` scoped threads, each
/// item on exactly one thread; returns the results in item order.
fn run_par<I: Send, T: Send>(mut items: Vec<I>, threads: usize, job: impl Fn(&mut I) -> T + Sync) -> Vec<T> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let threads = threads.clamp(1, n);
    if threads == 1 {
        return items.iter_mut().map(&job).collect();
    }
    let per_thread = n.div_ceil(threads);
    let job = &job;
    std::thread::scope(|scope| {
        let workers: Vec<_> = items
            .chunks_mut(per_thread)
            .map(|chunk| scope.spawn(move || chunk.iter_mut().map(job).collect::<Vec<_>>()))
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("mask worker panicked"))
            .collect()
    })
}

/// One mask row per entry `(source, row)` of `bitmap` (`words` per row), on
/// `threads` threads. Every row is written; returns the first error.
pub fn fill_rows_par(entries: &mut [(&mut dyn MaskSource, usize)], bitmap: &mut [u32], words: usize, threads: usize) -> Result<()> {
    let ranges: Vec<(usize, usize)> = entries.iter().map(|(_, row)| (*row, 1)).collect();
    let slices = split_rows(bitmap, words, &ranges)?;
    let items: Vec<(&mut dyn MaskSource, &mut [u32])> =
        entries.iter_mut().zip(slices).map(|((source, _), row)| (&mut **source, row)).collect();
    run_par(items, threads, |(source, row)| source.fill_row(row))
        .into_iter()
        .collect::<Result<Vec<()>>>()
        .map(|_| ())
}

/// The draft-chain masks of every entry (SGLang's
/// `fill_next_token_bitmask_par_with_draft_tokens`) on `threads` threads.
/// Returns, per entry, how many of its draft tokens the grammar accepts.
pub fn fill_draft_rows_par(entries: &mut [DraftRows<'_>], bitmap: &mut [u32], words: usize, threads: usize) -> Result<Vec<usize>> {
    let ranges: Vec<(usize, usize)> = entries.iter().map(|e| (e.base_row, e.draft.len() + 1)).collect();
    let slices = split_rows(bitmap, words, &ranges)?;
    let items: Vec<(&mut dyn MaskSource, &[u32], &mut [u32])> =
        entries.iter_mut().zip(slices).map(|(e, rows)| (&mut *e.source, e.draft, rows)).collect();
    run_par(items, threads, |(source, draft, rows)| source.fill_draft_rows(draft, rows))
        .into_iter()
        .collect()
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

    #[test]
    fn draft_rows_match_direct_calls_for_every_source_kind() {
        let c = compiler();
        let spec = GrammarSpec::Regex("(ab)+c".into());
        let words = c.words();
        let drafts: [&[u32]; 3] = [&[0, 1, 2], &[2, 3], &[0, 0, 1]];
        // Each draft takes len + 1 rows: 4 + 3 + 4 = 11, starting at rows 0, 4, 7.
        let total_rows: usize = drafts.iter().map(|d| d.len() + 1).sum();
        // Direct: one handle per draft, rows filled one call at a time.
        let mut want = vec![u32::MAX; total_rows * words];
        let mut base = 0;
        let mut want_n = Vec::new();
        for d in drafts {
            let h = c.compile(&spec).unwrap();
            want_n.push(h.fill_draft_masks(base, d, &mut want).unwrap());
            base += d.len() + 1;
        }
        for threads in [1, 3] {
            let mut handle = c.compile(&spec).unwrap();
            let mut gate = ReasoningGate::new(c.compile(&spec).unwrap(), std::sync::Arc::new(c.reasoning_markers("", None)), false);
            let mut boxed = inferground_backend::GrammarHandle::new(c.compile(&spec).unwrap());
            let mut entries = [
                DraftRows { source: &mut handle, base_row: 0, draft: drafts[0] },
                DraftRows { source: &mut gate, base_row: 4, draft: drafts[1] },
                DraftRows { source: &mut boxed, base_row: 7, draft: drafts[2] },
            ];
            let mut got = vec![u32::MAX; total_rows * words];
            let n = fill_draft_rows_par(&mut entries, &mut got, words, threads).unwrap();
            assert_eq!(n, want_n, "threads={threads}");
            assert_eq!(got, want, "threads={threads}");
        }
    }

    #[test]
    fn split_rows_rejects_overlaps() {
        let mut bitmap = vec![0u32; 8];
        assert!(split_rows(&mut bitmap, 2, &[(0, 2), (1, 1)]).is_err());
        assert!(split_rows(&mut bitmap, 2, &[(3, 2)]).is_err());
        let slices = split_rows(&mut bitmap, 2, &[(2, 2), (0, 1)]).unwrap();
        assert_eq!((slices[0].len(), slices[1].len()), (4, 2));
    }
}
