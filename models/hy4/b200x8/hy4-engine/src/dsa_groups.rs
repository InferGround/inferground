//! Sequence groups of a step's sparse-attention calls. The qualified gather and exact-selection
//! launchers take at most [`MAX_DSA_SEQUENCES_PER_STEP`] sequences a call; a pooled prefill step
//! may hold more on a rank ([`crate::cp_plan::CP_MAX_SEQUENCES`]), so its calls run per group of
//! consecutive sequences, each with its own rebased offsets and its slice of the page tables. The
//! groups' outputs land where one call's would: the gather writes each sequence's keys at its own
//! key offset, the selection writes each row's indices at its own row.
//!
//! A step of at most [`MAX_DSA_SEQUENCES_PER_STEP`] sequences is one group whose rebased arrays
//! equal the originals; the runtime then passes the original buffers and launches exactly as
//! without grouping.
use std::ops::Range;

use crate::serving_dsa::MAX_DSA_SEQUENCES_PER_STEP;

/// Consecutive blocks of at most [`MAX_DSA_SEQUENCES_PER_STEP`] of `n` sequences (none for 0).
pub fn groups(n: usize) -> Vec<Range<usize>> {
    (0..n).step_by(MAX_DSA_SEQUENCES_PER_STEP).map(|s| s..(s + MAX_DSA_SEQUENCES_PER_STEP).min(n)).collect()
}

/// The group of sequence `s`: its index and first sequence.
pub fn group_of(s: usize) -> (usize, usize) {
    let g = s / MAX_DSA_SEQUENCES_PER_STEP;
    (g, g * MAX_DSA_SEQUENCES_PER_STEP)
}

/// Each group's key offsets rebased to its first sequence, one group after another: group `g`
/// covering sequences `a..b` takes `b - a + 1` entries starting at [`rebased_cu_start`]`(a, g)`.
pub fn rebased_cu(cu: &[i32]) -> Vec<i32> {
    let n = cu.len().saturating_sub(1);
    let mut out = Vec::with_capacity(n + n.div_ceil(MAX_DSA_SEQUENCES_PER_STEP));
    for g in groups(n) {
        let base = cu[g.start];
        out.extend(cu[g.start..=g.end].iter().map(|&k| k - base));
    }
    out
}

/// Where group `g` (first sequence `first`) starts in [`rebased_cu`]'s output.
pub fn rebased_cu_start(first: usize, g: usize) -> usize {
    first + g
}

/// Each row's sequence index within its group.
pub fn local_sequence_of_row(sequence_of_row: &[i32]) -> Vec<i32> {
    sequence_of_row.iter().map(|&s| s % MAX_DSA_SEQUENCES_PER_STEP as i32).collect()
}

/// A run of rows of one selection call: the rows (absolute in the rank's rows) and the group of
/// their sequences.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowRun {
    pub rows: Range<usize>,
    pub group: usize,
    pub first_sequence: usize,
    pub sequences: usize,
}

/// The rows of `chunk` split where their sequences change group (a request's rows are contiguous,
/// so each group's rows are one run). `total` is the rank's sequence count.
pub fn row_runs(chunk: Range<usize>, sequence_of_row: &[i32], total: usize) -> Vec<RowRun> {
    let mut runs: Vec<RowRun> = Vec::new();
    for row in chunk {
        let (group, first) = group_of(sequence_of_row[row] as usize);
        match runs.last_mut() {
            Some(run) if run.group == group && run.rows.end == row => run.rows.end = row + 1,
            _ => runs.push(RowRun {
                rows: row..row + 1,
                group,
                first_sequence: first,
                sequences: (total - first).min(MAX_DSA_SEQUENCES_PER_STEP),
            }),
        }
    }
    runs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn up_to_the_limit_is_one_group_equal_to_the_originals() {
        assert!(groups(0).is_empty());
        assert_eq!(groups(32), vec![0..32]);
        let cu: Vec<i32> = (0..=32).map(|k| k * 100).collect();
        assert_eq!(rebased_cu(&cu), cu);
        let rows: Vec<i32> = (0..32).flat_map(|s| [s, s]).collect();
        assert_eq!(local_sequence_of_row(&rows), rows);
        assert_eq!(row_runs(0..64, &rows, 32), vec![RowRun { rows: 0..64, group: 0, first_sequence: 0, sequences: 32 }]);
    }

    #[test]
    fn forty_sequences_are_two_groups_with_rebased_offsets() {
        assert_eq!(groups(40), vec![0..32, 32..40]);
        let cu: Vec<i32> = (0..=40).map(|k| k * 10).collect();
        let r = rebased_cu(&cu);
        assert_eq!(r.len(), 33 + 9);
        assert_eq!(&r[..33], &cu[..33]);
        let second = rebased_cu_start(32, 1);
        assert_eq!(&r[second..], &(0..=8).map(|k| k * 10).collect::<Vec<_>>()[..]);
        // The second group's keys land at its first sequence's offset: cu[32] + rebased == cu.
        assert!((0..=8).all(|k| cu[32] + r[second + k] == cu[32 + k]));
    }

    #[test]
    fn a_chunk_splits_where_the_group_changes() {
        // 40 sequences of 3 rows each; a chunk of rows 90..110 crosses sequence 32 at row 96.
        let rows: Vec<i32> = (0..40).flat_map(|s| [s, s, s]).collect();
        let runs = row_runs(90..110, &rows, 40);
        assert_eq!(
            runs,
            vec![
                RowRun { rows: 90..96, group: 0, first_sequence: 0, sequences: 32 },
                RowRun { rows: 96..110, group: 1, first_sequence: 32, sequences: 8 },
            ]
        );
        let local = local_sequence_of_row(&rows);
        assert_eq!((local[95], local[96], local[119]), (31, 0, 7));
    }
}
