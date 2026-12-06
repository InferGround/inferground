//! Host-only witness for the trtllm-prefill sequence slot-parity collapse
//! (`IG_PREFILL_SEQ_WITNESS=1`, default off).
//!
//! Evidence: the round-1 trtllm-prefill sequence-misalignment analysis ("the
//! slot-parity analysis" in the commit message and in the gate comments). In
//! the D arm (trtllm prefill + trtllm
//! decode) every one of the eight sequences takes the ODD slot's prefill state
//! -- `D_a` is bit-identical to `C_b`/`C_d` over 32 tokens while C splits 4/4 by
//! slot parity -- and the row arithmetic itself is proven self-consistent (the
//! route_map roundtrip closes at rows 8/512/1024 and three injected defects
//! fail). The remaining candidates are the three places where a whole
//! sequence's state can be swapped, and all three are HOST structures:
//! `kv_slots[ns]` (the stable PAGED_KV slot per sequence), `rts[ns]` (the
//! per-sequence recursive state) and the per-sequence logits gather.
//!
//! Two lines of host data decide between them at zero GPU cost:
//!   * one line at the end of every prefill-shaped forward (the state the decode
//!     step will read: slots, KV lengths, positions, and the seq -> row
//!     assignment the prefill block used);
//!   * the same line once, before the first decode step of the process.
//!
//! Reading the pair: if the prefill line shows slot X holding length L for
//! sequence S and the decode line shows the same (S, X, L), the slot table is
//! right and the swap must be in the state the slot points at (`rts[ns]`) or in
//! the logits gather; if the slot numbers or the lengths differ between the two
//! lines, `kv_slots` itself was reassigned. Nothing here touches a device
//! buffer, an allocator or a kernel: it reads host vectors the forward already
//! owns and prints one `eprintln!`.
//!
//! The same module also owns the block's seq -> row assignment for the numeric
//! gate's per-run line ([`note_block_runs`] / [`block_runs`]): the gate lives
//! in `moe_trtllm` and never sees the row plan, and the per-run aggregation
//! must name exactly the runs the prefill block actually handed the expert
//! chain.
//!
//! Default off: unset / empty / `0` keeps every forward byte for byte and adds
//! one cached atomic load per forward. A value outside 0/1 is
//! refused by name and never read as "off".
//!
//! English-only code (gate: scripts/check-code-english.sh).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// The switch.
pub const PREFILL_SEQ_WITNESS_SWITCH: &str = "IG_PREFILL_SEQ_WITNESS";
/// The tag every witness line carries (one grep for the whole witness).
pub const PREFILL_SEQ_WITNESS_LINE: &str = "PREFLOW_SEQ";
/// The named refusal of an out-of-contract switch value.
pub const PREFILL_SEQ_WITNESS_REFUSED: &str = "PREFILL_SEQ_WITNESS_REFUSED";

/// One segment of a block's row plan: `(seq, row_start, row_end)` over the
/// block's rows. Identical in shape to the engine's own run table
/// (`dsv4.rs` block prologue) so the two can never drift in meaning.
pub type RowRun = (u32, u32, u32);

/// Pure value contract of `IG_PREFILL_SEQ_WITNESS` (unit-testable, no device).
/// `Ok(true)` = armed, `Ok(false)` = off, `Err` = outside the contract (never
/// clamped, never silently off).
pub fn prefill_seq_witness_parse(value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(s) => Err(format!(
            "{PREFILL_SEQ_WITNESS_REFUSED}: {PREFILL_SEQ_WITNESS_SWITCH}={s} is not one of 0/1 \
             (1 prints one host-only PREFLOW_SEQ line at the end of every prefill forward and once \
             before the first decode step; it changes no device call and no result)"
        )),
    }
}

fn raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(PREFILL_SEQ_WITNESS_SWITCH).ok())
        .clone()
}

/// Cached latch: `true` only when the switch is armed. A typo is returned as
/// the named refusal (the caller propagates it) instead of reading as "off".
pub fn on() -> Result<bool, String> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    V.get_or_init(|| prefill_seq_witness_parse(raw().as_deref()))
        .clone()
}

/// Whether the block's row runs need to be recorded at all: the witness prints
/// them, and the prefill gate's per-run line segments by them. One cached bool,
/// so an unarmed process pays a single atomic load per block.
pub fn collect_runs() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| on().unwrap_or(false) || super::moe_trtllm::gate_on().unwrap_or(false))
}

/// The forward's shape from its per-sequence token counts. `prefill` = every
/// live sequence carries more than one token (the merged first chunk),
/// `decode` = one token each (the decode step), `mixed` = both (the driver
/// can stage a decode row next to a prefill chunk), `empty` = no sequence.
pub fn phase_of(ntok: &[u32]) -> &'static str {
    if ntok.is_empty() {
        "empty"
    } else if ntok.iter().all(|&n| n == 1) {
        "decode"
    } else if ntok.iter().all(|&n| n > 1) {
        "prefill"
    } else {
        "mixed"
    }
}

/// The block's seq -> row assignment, from the per-sequence token counts. The
/// row plan is built seq-contiguous (`dsv4.rs` phase prologue), so the counts
/// are the whole assignment; the engine's own run table is built from the plan
/// with the same rule.
pub fn runs_from_ntok(ntok: &[u32]) -> Vec<RowRun> {
    let mut runs = Vec::with_capacity(ntok.len());
    let mut r0 = 0u32;
    for (seq, &n) in ntok.iter().enumerate() {
        let r1 = r0.saturating_add(n);
        runs.push((seq as u32, r0, r1));
        r0 = r1;
    }
    runs
}

fn list(v: &[u32]) -> String {
    let body: Vec<String> = v.iter().map(u32::to_string).collect();
    format!("[{}]", body.join(","))
}

fn runs_list(runs: &[RowRun]) -> String {
    let body: Vec<String> = runs
        .iter()
        .map(|&(seq, r0, r1)| format!("({seq},{r0},{r1})"))
        .collect();
    format!("[{}]", body.join(","))
}

/// One witness line. Pure formatting, so the exact field set is pinned by a unit
/// test instead of by a lease.
///
/// `kv_lens` is the PAGED_KV pool's dense length of each sequence's slot
/// (`Dsv4PagedKv::dense_len`), i.e. the length the next read starts at;
/// `fmha=0` marks the legacy attention lane, where the pool (and therefore the
/// slot and length columns) is not in play.
pub fn format_line(
    step: u64,
    phase: &str,
    fmha: bool,
    kv_slots: &[u32],
    kv_lens: &[u32],
    pos0: &[u32],
    ntok: &[u32],
) -> String {
    let runs = runs_from_ntok(ntok);
    format!(
        "ds: {PREFILL_SEQ_WITNESS_LINE} step={step} phase={phase} fmha={} ns={} \
         kv_slots={} kv_lens={} pos0={} ntok={} rows={} (host-only: the slot/length/position \
         table of this forward and the seq->row assignment its prefill block used, in row order; \
         a swap between the slot table and the per-sequence recursive state shows as a slot or a \
         length that differs between the prefill_done line and the decode_first line of the run)",
        fmha as i32,
        kv_slots.len(),
        list(kv_slots),
        list(kv_lens),
        list(pos0),
        list(ntok),
        runs_list(&runs)
    )
}

/// Print one witness line (host only). The caller has already checked `on`;
/// the first call also prints the arming line, so a lease can tell an armed run
/// from a run that never reached a forward.
pub fn report(
    phase: &str,
    fmha: bool,
    kv_slots: &[u32],
    kv_lens: &[u32],
    pos0: &[u32],
    ntok: &[u32],
) {
    static STEP: AtomicU64 = AtomicU64::new(0);
    static ARMED: std::sync::Once = std::sync::Once::new();
    ARMED.call_once(|| {
        eprintln!(
            "ds: {PREFILL_SEQ_WITNESS_LINE} arm=1 switch={PREFILL_SEQ_WITNESS_SWITCH}=1 (host-only \
             witness: one line per prefill forward at completion and one before the first decode \
             step; no device call, no readback, no allocation)"
        );
    });
    let step = STEP.fetch_add(1, Ordering::Relaxed) + 1;
    eprintln!(
        "{}",
        format_line(step, phase, fmha, kv_slots, kv_lens, pos0, ntok)
    );
}

/// True exactly once per process: the first decode-shaped forward, i.e. the
/// moment "before the first decode step". One atomic swap; the second decode
/// step and everything after it prints nothing.
pub fn first_decode_step() -> bool {
    static SEEN: AtomicBool = AtomicBool::new(false);
    !SEEN.swap(true, Ordering::Relaxed)
}

// ===========================================================================
// The block's seq -> row assignment (read by the numeric gate's per-run line)
// ===========================================================================

/// `(block_rows, runs)` of the block the expert chain was last handed.
static BLOCK_RUNS: Mutex<Option<(u32, Vec<RowRun>)>> = Mutex::new(None);

/// Record the block's row runs. Called from the block prologue, where the
/// engine builds its own run table; a no-op (one cached bool) while neither the
/// witness nor the numeric gate is armed, so the shipped path pays nothing.
pub fn note_block_runs(rows: u32, runs: &[(usize, usize, usize)]) {
    if !collect_runs() {
        return;
    }
    store_runs(rows, runs);
}

fn store_runs(rows: u32, runs: &[(usize, usize, usize)]) {
    let mapped: Vec<RowRun> = runs
        .iter()
        .map(|&(seq, r0, r1)| (seq as u32, r0 as u32, r1 as u32))
        .collect();
    if let Ok(mut g) = BLOCK_RUNS.lock() {
        *g = Some((rows, mapped));
    }
}

/// The block's `(rows, runs)` when the switch that needs them was armed.
pub fn block_runs() -> Option<(u32, Vec<RowRun>)> {
    BLOCK_RUNS.lock().ok().and_then(|g| g.clone())
}

/// Drop the recorded assignment (tests, and an explicit re-arm).
pub fn forget_block_runs() {
    if let Ok(mut g) = BLOCK_RUNS.lock() {
        *g = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_by_default_and_refuses_everything_else() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert!(
                !prefill_seq_witness_parse(off).unwrap(),
                "{off:?} must be off"
            );
        }
        for on in [Some("1"), Some(" 1 ")] {
            assert!(
                prefill_seq_witness_parse(on).unwrap(),
                "{on:?} must be armed"
            );
        }
        for bad in ["2", "true", "on", "yes", "1.0", "-1", "01"] {
            let e = prefill_seq_witness_parse(Some(bad)).expect_err(bad);
            assert!(
                e.starts_with(PREFILL_SEQ_WITNESS_REFUSED),
                "{bad}: the refusal must be named, got {e}"
            );
        }
    }

    #[test]
    fn the_phase_is_decided_by_the_per_sequence_token_counts() {
        assert_eq!(phase_of(&[]), "empty");
        assert_eq!(phase_of(&[1, 1, 1, 1, 1, 1, 1, 1]), "decode");
        assert_eq!(phase_of(&[64, 64, 1, 1]), "mixed");
        assert_eq!(phase_of(&[128; 8]), "prefill");
        assert_eq!(phase_of(&[2]), "prefill");
        assert_eq!(phase_of(&[1]), "decode");
    }

    #[test]
    fn the_row_assignment_is_the_seq_contiguous_run_table() {
        // Eight sequences x 64 rows: the S512 merged block.
        let ntok = [64u32; 8];
        let runs = runs_from_ntok(&ntok);
        assert_eq!(runs.len(), 8);
        assert_eq!(runs[0], (0, 0, 64));
        assert_eq!(runs[7], (7, 448, 512));
        // The rows tile [0, sum) with no gap and no overlap.
        let mut next = 0u32;
        for &(seq, r0, r1) in &runs {
            assert_eq!(r0, next);
            assert!(r1 >= r0);
            assert_eq!(r1 - r0, ntok[seq as usize]);
            next = r1;
        }
        assert_eq!(next, 512);
        // A decode step: one row per sequence.
        assert_eq!(
            runs_from_ntok(&[1, 1, 1]),
            vec![(0, 0, 1), (1, 1, 2), (2, 2, 3)]
        );
        // A mixed batch keeps its own widths.
        assert_eq!(runs_from_ntok(&[2, 1]), vec![(0, 0, 2), (1, 2, 3)]);
        assert!(runs_from_ntok(&[]).is_empty());
    }

    #[test]
    fn the_witness_line_names_every_field_the_two_readings_need() {
        let line = format_line(
            1,
            "prefill_done",
            true,
            &[1, 0, 3, 2],
            &[128; 4],
            &[0; 4],
            &[128; 4],
        );
        // The nine fields both readings compare, in one stable order.
        for field in [
            "step=1",
            "phase=prefill_done",
            "fmha=1",
            "ns=4",
            "kv_slots=[1,0,3,2]",
            "kv_lens=[128,128,128,128]",
            "pos0=[0,0,0,0]",
            "ntok=[128,128,128,128]",
            "rows=[(0,0,128),(1,128,256),(2,256,384),(3,384,512)]",
        ] {
            assert!(line.contains(field), "missing {field} in {line}");
        }
        assert!(line.starts_with("ds: PREFLOW_SEQ "), "{line}");
        // The decode hand-off line carries the same fields one step later.
        let dec = format_line(
            2,
            "decode_first",
            true,
            &[1, 0, 3, 2],
            &[128; 4],
            &[128; 4],
            &[1; 4],
        );
        assert!(dec.contains("step=2 phase=decode_first"));
        assert!(dec.contains("pos0=[128,128,128,128]"));
        assert!(dec.contains("rows=[(0,0,1),(1,1,2),(2,2,3),(3,3,4)]"));
        // The legacy attention lane says so instead of printing a fake pool table.
        let legacy = format_line(
            3,
            "prefill_done",
            false,
            &[u32::MAX; 2],
            &[0, 0],
            &[0, 0],
            &[8, 8],
        );
        assert!(legacy.contains("fmha=0"));
        assert!(legacy.contains("kv_slots=[4294967295,4294967295]"));
    }

    #[test]
    fn the_first_decode_step_fires_once() {
        // The latch is process-global by design (one decode hand-off per
        // process); this test owns it, so it runs the first fire here.
        assert!(first_decode_step());
        assert!(!first_decode_step());
        assert!(!first_decode_step());
    }

    #[test]
    fn the_block_runs_roundtrip_is_the_engine_run_table() {
        forget_block_runs();
        assert!(block_runs().is_none());
        // Blocks are recorded as (seq, r0, r1) usize triples by the engine.
        store_runs(512, &[(0, 0, 64), (1, 64, 128), (7, 448, 512)]);
        let (rows, runs) = block_runs().expect("stored");
        assert_eq!(rows, 512);
        assert_eq!(runs, vec![(0, 0, 64), (1, 64, 128), (7, 448, 512)]);
        forget_block_runs();
        assert!(block_runs().is_none());
    }
}
