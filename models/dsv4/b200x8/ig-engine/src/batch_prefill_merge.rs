//! Stage-2 P1 (default off, `IG_BATCH_PREFILL_MERGE=1`): let ONE per-rank batch
//! call carry several sequences **with more than one token each**, so the first
//! prefill chunk of every live sequence reaches the batch forward as a single
//! call instead of one call per sequence.
//!
//! Why this exists. The continuous-batch lane filled each sequence's KV slot by
//! driving `forward_dp_batch_states(rank, &mut live[i..i + 1], ...)` once per
//! sequence (ig-ep-cli `run_dp_batch_n`), and the batch entry refused anything
//! else for more than one sequence: `DP_BATCH_NOT_DECODE` (multi-sequence calls
//! admitted exactly one token per sequence). The nsys component table of the
//! batch cell prices
//! that: of the 6.47 s device busy, expert 47.4 % and combine 29.7 % (eight
//! independent ReduceScatters per layer), attention only 1.0 %. One merged call
//! makes the block-level MoE hook see `n_tok = sum(tokens)` rows, so every layer
//! pays ONE dispatch and ONE combine instead of `n_seq` of each.
//!
//! What this module owns:
//!   * the value contract of the switch ([`batch_prefill_merge_parse`]) and its
//!     once-per-process latch ([`batch_prefill_merge_startup`], [`on`]);
//!   * the pure shape decision every per-rank batch call goes through
//!     ([`admit`]), so the refusal (switch off) and the admission (switch on) are
//!     one testable rule instead of a branch buried in a 2000-line forward;
//!   * the one-line witnesses (`BATCH_PREFILL_MERGE_ADMITTED` / `_EAGER`),
//!     printed once per process, so a lease can tell an armed run from a run that
//!     quietly did nothing.
//!
//! Default off: unset / empty / `0` / `false` keeps the shipped per-sequence
//! prefill bit for bit, including the exact `DP_BATCH_NOT_DECODE` refusal text.
//! A value outside `{unset,"",0,false,1,true}` is refused loudly and never read
//! as "off".
//!
//! Bounded scope (P1): the switch moves the CALL granularity of the first chunk
//! only. Attention still runs the block's per-sequence runs inside that one
//! forward (the block row plan already supports multi-row runs), the per-sequence
//! logits tail still emits one last-row logits vector per sequence, and the
//! decode step / CUDA-graph lane are untouched. Nothing here writes a kernel.

use std::sync::OnceLock;

/// The switch.
pub const BATCH_PREFILL_MERGE_SWITCH: &str = "IG_BATCH_PREFILL_MERGE";
/// One line per process when a merged call was admitted.
pub const BATCH_PREFILL_MERGE_ADMITTED_LINE: &str = "BATCH_PREFILL_MERGE_ADMITTED";
/// One line per process when an explicit `0`/`false` was seen.
pub const BATCH_PREFILL_MERGE_OFF_LINE: &str = "BATCH_PREFILL_MERGE_OFF";
/// One line per process when a merged call was routed to the eager body because
/// the whole-step graph lane owns the decode bucket only.
pub const BATCH_PREFILL_MERGE_EAGER_LINE: &str = "BATCH_PREFILL_MERGE_EAGER";
/// Named refusal of an out-of-contract switch value.
pub const BATCH_PREFILL_MERGE_REFUSED: &str = "IG_BATCH_PREFILL_MERGE_REFUSED";
/// Named refusal of a merged shape the batch surface cannot serve as ONE block.
pub const BATCH_PREFILL_TOO_WIDE: &str = "DP_BATCH_PREFILL_TOO_WIDE";

/// The shape of one per-rank batch call, after the switch is applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchShape {
    /// More than one sequence, exactly one token each: the decode step.
    Decode,
    /// Exactly one sequence, any width: the shipped single-sequence prefill
    /// chunk (also the R=1 control arm's batch-entry call).
    SingleSequence,
    /// More than one sequence with at least one multi-token item: a merged
    /// prefill, legal only with the switch on and only as ONE block.
    MergedPrefill,
}

/// Pure value contract of `IG_BATCH_PREFILL_MERGE` (unit-testable without a
/// device). `Ok(None)` = off, `Ok(Some(()))` = armed, `Err` = outside the
/// contract (never clamped, never silently off).
pub fn batch_prefill_merge_parse(value: Option<&str>) -> Result<Option<()>, String> {
    let token = value.map(str::trim).unwrap_or("");
    if token.is_empty() || token == "0" || token.eq_ignore_ascii_case("false") {
        return Ok(None);
    }
    if token == "1" || token.eq_ignore_ascii_case("true") {
        return Ok(Some(()));
    }
    Err(format!(
        "{BATCH_PREFILL_MERGE_REFUSED}: {BATCH_PREFILL_MERGE_SWITCH}={token} is not in \
         {{unset,\"\",0,false,1,true}} (0/false = the shipped per-sequence prefill, 1/true = one \
         merged batch forward for the first chunk of every live sequence; no clamping, no silent \
         fallback)"
    ))
}

fn raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(BATCH_PREFILL_MERGE_SWITCH).ok())
        .clone()
}

/// Validate the switch once, before any model or device work (a typo must be
/// discovered at startup, never inside a captured graph).
pub fn batch_prefill_merge_startup() -> Result<(), String> {
    static CHECKED: OnceLock<()> = OnceLock::new();
    if CHECKED.get().is_none() {
        let parsed = batch_prefill_merge_parse(raw().as_deref())?;
        match parsed {
            Some(()) => eprintln!(
                "{BATCH_PREFILL_MERGE_ADMITTED_LINE} state=armed switch={BATCH_PREFILL_MERGE_SWITCH}=1 \
                 scope=first_chunk_of_every_live_sequence attention=per_sequence_in_one_forward \
                 moe=one_block_union logits=per_sequence_last_row decode=unchanged"
            ),
            None => {
                if raw().is_some() {
                    eprintln!(
                        "ds: {BATCH_PREFILL_MERGE_OFF_LINE} switch={BATCH_PREFILL_MERGE_SWITCH}=0 \
                         (explicitly off: the batch lane keeps the per-sequence prefill)"
                    );
                }
            }
        }
        let _ = CHECKED.set(());
    }
    Ok(())
}

/// Cached latch: `true` only when the switch is armed (validated at startup, so
/// a typo can never read as "off").
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        batch_prefill_merge_parse(raw().as_deref())
            .expect("IG_BATCH_PREFILL_MERGE is validated by batch_prefill_merge_startup")
            .is_some()
    })
}

/// Pure shape admission of one per-rank batch call.
///
/// `toks` is the per-sequence token count of the call (caller order) and
/// `block_cap` is the block row limit (`batch_max()`). The rules, in order:
///   * no items -> refused;
///   * one sequence -> `SingleSequence` (a prefill chunk of any width; this is
///     the shipped path and the R=1 control arm's shape);
///   * several sequences, one token each -> `Decode` (unchanged);
///   * several sequences with any multi-token item:
///       - switch off -> the shipped `DP_BATCH_NOT_DECODE` refusal, byte for
///         byte the pre-switch message;
///       - switch on, an empty item -> refused (a sequence that contributes no
///         chunk would silently get no logits);
///       - switch on, the union wider than one block -> refused by name: a
///         merged call must land in ONE block, because that is what makes the
///         block-level MoE hook see `n_tok = sum(tokens)` (one dispatch and one
///         combine per layer). Splitting the union across blocks would keep the
///         old per-block cost while looking merged, so it is refused instead.
pub fn admit(merge_on: bool, toks: &[usize], block_cap: usize) -> Result<BatchShape, String> {
    let n = toks.len();
    if n == 0 {
        return Err("DP_BATCH_LEN: no items for the per-rank batch surface".to_string());
    }
    if n == 1 {
        return Ok(BatchShape::SingleSequence);
    }
    if toks.iter().all(|&t| t == 1) {
        return Ok(BatchShape::Decode);
    }
    if !merge_on {
        return Err(format!(
            "DP_BATCH_NOT_DECODE: a {n}-sequence per-rank call must be a decode step (one token per sequence); prefill of several sequences in one call is not part of the batch surface"
        ));
    }
    if toks.contains(&0) {
        return Err(format!(
            "{BATCH_PREFILL_TOO_WIDE}: reason=empty_chunk a {n}-sequence merged prefill carries a \
             zero-token item (toks={toks:?}); every live sequence must contribute the chunk it is \
             prefilling (no padding, no silent drop)"
        ));
    }
    let rows: usize = toks.iter().sum();
    if rows > block_cap {
        return Err(format!(
            "{BATCH_PREFILL_TOO_WIDE}: reason=block_cap rows={rows} block_cap={block_cap} \
             toks={toks:?}; a merged prefill must land in ONE block so the block-level MoE hook \
             sees n_tok = sum(tokens) -- that is where one dispatch and one combine per layer come \
             from; raise IG_BATCH_MAX to >= {rows} or send fewer rows, refusing instead of \
             silently splitting the union across blocks"
        ));
    }
    Ok(BatchShape::MergedPrefill)
}

/// One-line capacity witness of an armed merged run, printed by the
/// continuous-batch driver before the first forward.
///
/// It deliberately does NOT contain the refusal token. This line appears on
/// every armed run, so a lease gate that greps for `DP_BATCH_PREFILL_TOO_WIDE`
/// must see that token only when `admit` actually refused. The old field
/// `block_cap_refused_by=DP_BATCH_PREFILL_TOO_WIDE` made the token appear even
/// when the shape was admitted; the merge payload then judged the run
/// `MERGE_REFUSED` on its own witness line (a measured run).
///
/// `bound_r` and `recv_rows` are the quantities Step 1 greps: the union must
/// reach `bound_r=merged_rows` and the caller scratch must be
/// `recv_rows=world*max(step, decode, merged_rows)`. The admission cap itself
/// is printed separately by [`admitted_line`] as `block_cap=<IG_BATCH_MAX>`.
#[allow(clippy::too_many_arguments)]
pub fn bound_line(
    rank: u32,
    world: u32,
    seqs: usize,
    first_len: &[usize],
    merged_rows: usize,
    recv_rows: usize,
    dispatch_rows_cap: usize,
    prefill_alloc_rows: usize,
) -> String {
    format!(
        "ig-ep: rank {rank}/{world} BATCH_PREFILL_MERGE ON: seqs={seqs} first_chunk_rows={first_len:?} merged_rows={merged_rows} bound_r={merged_rows} recv_rows={recv_rows} dispatch_rows_cap={dispatch_rows_cap} prefill_alloc_rows={prefill_alloc_rows}"
    )
}

/// The one-line witness of an admitted merged call (format pinned by a unit
/// test; `block_cap` is printed so a lease can prove the union fit one block).
pub fn admitted_line(n_seq: usize, rows: usize, block_cap: usize) -> String {
    format!(
        "{BATCH_PREFILL_MERGE_ADMITTED_LINE} seqs={n_seq} rows={rows} block_cap={block_cap} \
         blocks=1 switch={BATCH_PREFILL_MERGE_SWITCH}=1 moe=union_ntok combine_per_layer=1"
    )
}

/// The one-line witness of the eager routing of a merged call.
pub fn eager_line(reason: &str) -> String {
    format!(
        "{BATCH_PREFILL_MERGE_EAGER_LINE} reason={reason} switch={BATCH_PREFILL_MERGE_SWITCH}=1 \
         (the merged prefill runs the eager batch body; the whole-step graph lane owns the \
         one-token-per-sequence decode bucket only)"
    )
}

/// Print [`admitted_line`] once per process.
pub fn note_admitted(n_seq: usize, rows: usize, block_cap: usize) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| eprintln!("{}", admitted_line(n_seq, rows, block_cap)));
}

/// Print [`eager_line`] once per process.
pub fn note_eager(reason: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| eprintln!("{}", eager_line(reason)));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value contract: unset/empty/0/false = off (the shipped path),
    /// 1/true = armed, everything else refused by name (never read as "off").
    #[test]
    fn switch_value_contract_is_exact() {
        for off in [None, Some(""), Some("   "), Some("0"), Some(" 0 "), Some("false"), Some("FALSE")] {
            assert!(batch_prefill_merge_parse(off).unwrap().is_none(), "{off:?} must be off");
        }
        for armed in [Some("1"), Some(" 1 "), Some("true"), Some("True")] {
            assert!(
                batch_prefill_merge_parse(armed).unwrap().is_some(),
                "{armed:?} must arm the switch"
            );
        }
        for bad in ["2", "on", "yes", "01", "pre", "trueish", "-1"] {
            let e = batch_prefill_merge_parse(Some(bad)).unwrap_err();
            assert!(e.contains(BATCH_PREFILL_MERGE_REFUSED), "{bad}: {e}");
            assert!(e.contains(BATCH_PREFILL_MERGE_SWITCH), "{bad}: {e}");
        }
    }

    /// The admission rule that the engine entry calls: the shipped decode and
    /// single-sequence shapes are untouched, the switch-off refusal keeps the
    /// pre-switch wording, the switch-on merged shape is admitted when the union
    /// fits one block, and every other shape is refused by name.
    #[test]
    fn admission_is_the_shipped_rule_until_the_switch_is_on() {
        // Shipped shapes: independent of the switch.
        for merge_on in [false, true] {
            assert_eq!(admit(merge_on, &[1], 64).unwrap(), BatchShape::SingleSequence);
            assert_eq!(admit(merge_on, &[128], 64).unwrap(), BatchShape::SingleSequence);
            assert_eq!(admit(merge_on, &[1, 1, 1, 1], 64).unwrap(), BatchShape::Decode);
            let e = admit(merge_on, &[], 64).unwrap_err();
            assert!(e.contains("DP_BATCH_LEN"), "{e}");
        }

        // Switch off: a multi-sequence multi-token call is the shipped refusal,
        // byte for byte the pre-switch message.
        let e = admit(false, &[128, 128, 128, 128, 128, 128, 128, 128], 1024).unwrap_err();
        assert_eq!(
            e,
            "DP_BATCH_NOT_DECODE: a 8-sequence per-rank call must be a decode step (one token per \
             sequence); prefill of several sequences in one call is not part of the batch surface"
        );

        // Switch on: the same call is admitted when the union fits ONE block.
        assert_eq!(
            admit(true, &[128, 128, 128, 128, 128, 128, 128, 128], 1024).unwrap(),
            BatchShape::MergedPrefill
        );
        // Boundary: exactly the block cap fits, one row more does not.
        assert_eq!(admit(true, &[128, 128], 256).unwrap(), BatchShape::MergedPrefill);
        let e = admit(true, &[128, 129], 256).unwrap_err();
        assert!(e.contains(BATCH_PREFILL_TOO_WIDE), "{e}");
        assert!(e.contains("reason=block_cap"), "{e}");
    }

    /// Merged shapes the switch does not cover stay loud: the union wider than
    /// one block (a silent split would keep the per-block cost) and a
    /// zero-token item (a sequence that would get no logits).
    #[test]
    fn merged_refusals_are_named_and_actionable() {
        let e = admit(true, &[512, 512, 512], 1024).unwrap_err();
        assert!(e.contains(BATCH_PREFILL_TOO_WIDE), "{e}");
        assert!(e.contains("rows=1536"), "{e}");
        assert!(e.contains("block_cap=1024"), "{e}");
        assert!(e.contains("IG_BATCH_MAX"), "{e}");

        let e = admit(true, &[128, 0, 128], 1024).unwrap_err();
        assert!(e.contains(BATCH_PREFILL_TOO_WIDE), "{e}");
        assert!(e.contains("reason=empty_chunk"), "{e}");
        assert!(e.contains("[128, 0, 128]"), "{e}");

        // A ragged batch (different chunk widths) is legal while the union fits.
        assert_eq!(
            admit(true, &[128, 50, 1], 256).unwrap(),
            BatchShape::MergedPrefill
        );
    }

    /// The armed-run capacity witness must never carry the refusal token: the
    /// payload greps for that token and would mark an admitted run refused
    /// (a measured run). `bound_r` is the Step 1 quantity.
    #[test]
    fn bound_witness_carries_no_refusal_token() {
        let toks = [128usize; 8];
        let line = bound_line(0, 8, 8, &toks, 1024, 8192, 1024, 512);
        assert!(
            line.starts_with("ig-ep: rank 0/8 BATCH_PREFILL_MERGE ON:"),
            "{line}"
        );
        assert!(line.contains("merged_rows=1024"), "{line}");
        assert!(line.contains("bound_r=1024"), "{line}");
        assert!(line.contains("recv_rows=8192"), "{line}");
        assert!(line.contains("dispatch_rows_cap=1024"), "{line}");
        assert!(line.contains("prefill_alloc_rows=512"), "{line}");
        assert!(!line.contains(BATCH_PREFILL_TOO_WIDE), "{line}");
        assert!(!line.contains("block_cap_refused_by"), "{line}");
    }

    /// The witnesses are one-per-process lines with a pinned field order, so a
    /// lease gate can match them instead of guessing.
    #[test]
    fn witness_lines_have_a_pinned_field_order() {
        assert_eq!(
            admitted_line(8, 1024, 1024),
            "BATCH_PREFILL_MERGE_ADMITTED seqs=8 rows=1024 block_cap=1024 blocks=1 \
             switch=IG_BATCH_PREFILL_MERGE=1 moe=union_ntok combine_per_layer=1"
        );
        let line = eager_line("graph_lane_decode_only");
        assert!(line.starts_with("BATCH_PREFILL_MERGE_EAGER reason=graph_lane_decode_only "), "{line}");
        assert!(line.contains("IG_BATCH_PREFILL_MERGE=1"), "{line}");
    }
}
