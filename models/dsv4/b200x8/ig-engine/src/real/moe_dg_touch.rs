//! Stage-2 round-6 step 0 (`IG_DG_TOUCH_OVERRIDE=<n>`, MEASUREMENT ONLY,
//! default off): force the DG masked expert chain's per-group CSR `masked_m`
//! row to a chosen number of touched groups, so one lease can measure the
//! masked GEMM's cost against the number of non-empty groups instead of
//! against the fixed `n_local` capacity.
//!
//! Why this exists. Round-6 established that the DG masked chain is handed all
//! `n_local` (32) groups of every chain, with empty groups carried as
//! `masked_m = 0`, and that the geometry probe's `reads_upper = chains *
//! n_local` is an UPPER BOUND, not measured traffic. Two readings of the same
//! ~7.5 ms/step are still possible and they imply opposite C-1 designs:
//!
//!   (A) the masked kernel DOES skip `masked_m == 0` groups, so the real
//!       traffic is the ~4.4 touched experts/layer and the chain is simply
//!       inefficient (~0.32 TB/s); compaction would change nothing and C-1
//!       must first fix occupancy/scheduling.
//!   (B) the kernel does NOT skip them, so the traffic really is ~18.4 GB/step
//!       at 2.45 TB/s and compaction (fewer groups) is the fix.
//!
//! The isolation bench `w0-dg-masked-bench` hints at (A) (`real2` 27.8 us vs
//! `all32` 102 us, 3.7x for 16x the experts), but the engine's own chain is
//! slower than the bench's 32-expert chain, so the bench alone cannot settle
//! the engine path. This switch is the missing controlled variable: with it
//! armed, exactly `n` groups per CSR row are left non-empty (each at
//! `masked_m = 1`, i.e. the smaller of the original count and 1) and every
//! other group is zeroed. Sweeping n = 1, 4, 8, 32 under `IG_DG_SPLIT=1` and
//! `IG_MOE_GEOM_PROBE=1` then yields time-vs-touched-experts on the real lane.
//!
//! What is overridden, and what is not. Only the `counts` row -- the tensor
//! DeepGEMM consumes as `masked_m` -- is rewritten. The dispatch table
//! (`bounds` / `ids` / `src_row`) and the router weights are untouched, so the
//! recv gather+quant still writes exactly the rows the routing produced; the
//! masked GEMMs simply see a smaller M for most groups. The chosen groups are
//! the FIRST `n` non-empty ones in expert-id order (a device scan of the row,
//! no host readback), which is why a layer with fewer than `n` non-empty
//! groups keeps fewer than `n`: the row cannot be made to reference rows the
//! dispatch table does not carry. `MOE_GEOM_PROBE`'s `distinct` is then the
//! measured per-layer count of touched groups, and the ARMED line's
//! `effective_nonempty_groups` is the per-row cap `min(requested, n_local)`.
//!
//! Non-perturbation contract (default off):
//!   - unset / "" : no kernel, no launch, no line; every call site pays one
//!     cached load and the CSR `counts` bytes are the ones the CSR build wrote,
//!     byte for byte;
//!   - "0".."4294967295": armed. n = 0 zeros every group; n > n_local is
//!     clamped to n_local (never refused, never overruns). One tiny kernel per
//!     CSR row (one launch per chain on the merged arm, one launch covering all
//!     k rows on the per-slot arm), recorded inside the captured region like
//!     every other CSR follow-up;
//!   - anything else: refused by name (`DG_TOUCH_OVERRIDE_REFUSED`) before any
//!     model or device work; never a silent zero line.
//!
//! Lane scope. This instrument is wired to the shared DG masked scratch lane
//! (`run_routed_moe_dg_scratch`, i.e. `leg=r1_lane` and `leg=batch_scratch`),
//! which is the lane the C-1 decision is measured on. The P2w State dev-in
//! masked lane (`dsv4_moe_fp8_dev_csr`) runs each slot's chain on its own side
//! stream; the override is not interleaved there and that lane prints one
//! named `DG_TOUCH_OVERRIDE_SKIP` line instead of silently doing nothing.
//!
//! English-only code (gate: scripts/check-code-english.sh).

#[cfg(ig_fp8_gemm)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The switch. Unset / "" keeps the historical lane byte for byte.
pub const DG_TOUCH_SWITCH: &str = "IG_DG_TOUCH_OVERRIDE";

/// Strict value contract of `IG_DG_TOUCH_OVERRIDE` (unit-testable without a
/// device).
///
/// `Ok(None)` = off (unset / ""), `Ok(Some(n))` = armed with `n` requested
/// groups, `Err` = a value that is not a plain non-negative decimal integer.
/// `n` itself is clamped at use time (`min(n, n_local)`); no sign, no `0x`, no
/// fractional value and no suffix is ever accepted.
pub fn dg_touch_parse(value: Option<&str>) -> Res<Option<u32>> {
    match value.map(str::trim) {
        None | Some("") => Ok(None),
        Some(s) => {
            if !s.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "DG_TOUCH_OVERRIDE_REFUSED: {DG_TOUCH_SWITCH}={s} is not a plain non-negative \
                     decimal integer (measurement only: n groups per CSR masked_m row are kept at \
                     1, the rest at 0; unset keeps the lane byte-identical; no clamping of the \
                     spelling, no silent fallback)"
                )
                .into());
            }
            s.parse::<u32>().map(Some).map_err(|e| {
                format!(
                    "DG_TOUCH_OVERRIDE_REFUSED: {DG_TOUCH_SWITCH}={s} is outside the u32 range \
                     ({e}); the value is the number of non-empty groups kept per CSR row"
                )
                .into()
            })
        }
    }
}

/// The pure row transform the device kernel implements verbatim: keep the first
/// `requested` non-empty groups at `1` (`min(original, 1)`), zero the rest.
///
/// `None` is the unset switch: the row is returned untouched, which is the
/// byte-identical off path. `Some(n)` clamps at the row length, so `n >
/// n_local` can only ever touch the groups the row actually has. The count of
/// entries set to `1` is `min(n, non-empty groups)`.
pub fn dg_touch_row(counts: &[i32], requested: Option<u32>) -> Vec<i32> {
    let Some(requested) = requested else {
        return counts.to_vec();
    };
    let mut left = requested as usize;
    counts
        .iter()
        .map(|&c| {
            if c > 0 && left > 0 {
                left -= 1;
                1
            } else {
                0
            }
        })
        .collect()
}

/// Cached `IG_DG_TOUCH_OVERRIDE` read. Latched once at process start.
fn dg_touch_raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(DG_TOUCH_SWITCH).ok())
        .clone()
}

fn spec() -> Res<Option<u32>> {
    static SPEC: OnceLock<Result<Option<u32>, String>> = OnceLock::new();
    SPEC.get_or_init(|| dg_touch_parse(dg_touch_raw().as_deref()).map_err(|e| e.to_string()))
        .clone()
        .map_err(|e| e.into())
}

/// Fast path for every call site: true only when the switch is armed.
///
/// The first call parses the value; a bad value fails loud there (the same
/// discipline as `IG_MOE_GEOM_PROBE`), never inside a captured graph.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match spec() {
        Ok(v) => v.is_some(),
        Err(e) => panic!("{e}"),
    })
}

/// Startup validation: parse the value before any model or device work so a
/// typo cannot be discovered only on the first DG layer. Returns `Ok(())` when
/// the switch is off or a valid `n` was latched.
pub fn validate() -> Res<()> {
    spec().map(|_| ())
}

/// `Option<u32>` view of the latched switch for tests and call sites.
pub fn requested() -> Res<Option<u32>> {
    spec()
}

/// Lazily filled "the ARMED line was printed" latch (armed path only).
#[cfg(ig_fp8_gemm)]
static PRINTED: AtomicBool = AtomicBool::new(false);

#[cfg(ig_fp8_gemm)]
fn rank_text() -> String {
    std::env::var("IG_EP_RANK").unwrap_or_else(|_| "-".to_string())
}

/// Apply the override to `n_rows` consecutive `masked_m` rows and print the
/// one-per-process `DG_TOUCH_OVERRIDE_ARMED` line on the first application.
///
/// The caller passes a view whose first byte is the first row's first group.
/// `n_rows * n_local * 4` bytes must be addressable. Off: returns immediately
/// without touching the device, so the produced counts stay byte-identical.
///
/// Gated on the FP8 build: the DG masked chain only exists there, so on any
/// other build the switch can never be applied and the call sites are compiled
/// out. `on()` / `validate()` stay available so a lease still gets the strict
/// parse error.
#[cfg(ig_fp8_gemm)]
pub fn apply(counts: &mut ig_kernels::DeviceBuf, n_rows: usize, n_local: usize) -> Res<()> {
    let Some(requested) = spec()? else {
        return Ok(());
    };
    if n_rows == 0 || n_local == 0 {
        return Err(format!(
            "DG_TOUCH_OVERRIDE_REFUSED: {DG_TOUCH_SWITCH}={requested} needs rows and n_local both \
             > 0 (got rows={n_rows} n_local={n_local}); the CSR rows were not built, so there is \
             nothing to override"
        )
        .into());
    }
    let keep = requested.min(n_local as u32);
    ig_kernels::deepgemm_abi::touch_override_counts(counts, n_rows, n_local, keep).map_err(
        |e| {
            format!(
                "DG_TOUCH_OVERRIDE_REFUSED: {DG_TOUCH_SWITCH}={requested} rows={n_rows} \
             n_local={n_local} keep={keep}: {e}"
            )
        },
    )?;
    if !PRINTED.swap(true, Ordering::AcqRel) {
        eprintln!(
            "ds: DG_TOUCH_OVERRIDE_ARMED rank={} requested={requested} effective_nonempty_groups={keep} \
             (pure measurement: every CSR masked_m row keeps its first {keep} non-empty groups at \
             1 and zeroes the rest; dispatch bounds/ids/src_row are untouched, so a layer with \
             fewer non-empty groups keeps fewer and MOE_GEOM_PROBE distinct is the measured count; \
             unset keeps the CSR bytes byte-identical)",
            rank_text()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_off_and_values() {
        assert!(dg_touch_parse(None).unwrap().is_none());
        assert!(dg_touch_parse(Some("")).unwrap().is_none());
        assert!(dg_touch_parse(Some("   ")).unwrap().is_none());
        assert_eq!(dg_touch_parse(Some("0")).unwrap(), Some(0));
        assert_eq!(dg_touch_parse(Some("1")).unwrap(), Some(1));
        assert_eq!(dg_touch_parse(Some(" 32 ")).unwrap(), Some(32));
        assert_eq!(dg_touch_parse(Some("4294967295")).unwrap(), Some(u32::MAX));
    }

    #[test]
    fn parse_refuses_by_name() {
        for bad in ["-1", "+1", "1.0", "1e3", "0x10", "1k", "abc", "1 2", "1_0"] {
            let e = dg_touch_parse(Some(bad)).unwrap_err().to_string();
            assert!(
                e.starts_with("DG_TOUCH_OVERRIDE_REFUSED"),
                "value {bad:?} did not refuse by name: {e}"
            );
            assert!(e.contains(DG_TOUCH_SWITCH), "value {bad:?}: {e}");
        }
        let e = dg_touch_parse(Some("4294967296")).unwrap_err().to_string();
        assert!(e.starts_with("DG_TOUCH_OVERRIDE_REFUSED"), "{e}");
    }

    #[test]
    fn row_unset_is_untouched() {
        let counts = [3, 0, 2, 0, 5];
        assert_eq!(dg_touch_row(&counts, None), counts.to_vec());
    }

    #[test]
    fn row_zero_is_all_zero() {
        assert_eq!(dg_touch_row(&[3, 0, 2, 0, 5], Some(0)), vec![0, 0, 0, 0, 0]);
    }

    #[test]
    fn row_keeps_first_n_non_empty_at_one() {
        let counts = [3, 0, 2, 0, 5];
        assert_eq!(
            dg_touch_row(&counts, Some(1)),
            vec![1, 0, 0, 0, 0],
            "the first non-empty group (expert 0) is the only one kept"
        );
        assert_eq!(dg_touch_row(&counts, Some(2)), vec![1, 0, 1, 0, 0]);
        assert_eq!(dg_touch_row(&counts, Some(3)), vec![1, 0, 1, 0, 1]);
    }

    #[test]
    fn row_n_above_n_local_is_clamped() {
        // More requested groups than the row has: every non-empty group is kept
        // at exactly 1 and nothing is fabricated.
        assert_eq!(dg_touch_row(&[2, 7, 1, 4], Some(9)), vec![1, 1, 1, 1]);
        assert_eq!(
            dg_touch_row(&[2, 0, 0, 0, 4], Some(32)),
            vec![1, 0, 0, 0, 1]
        );
        // An all-empty row stays all-empty at any n.
        assert_eq!(dg_touch_row(&[0, 0, 0], Some(32)), vec![0, 0, 0]);
        // The transform is idempotent: a captured replay rewrites the same row
        // exactly once per step and a second application cannot move a value.
        let once = dg_touch_row(&[5, 0, 3, 1], Some(2));
        assert_eq!(dg_touch_row(&once, Some(2)), once);
    }
}
