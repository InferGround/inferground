//! Stage-2 round-2 A1 (default off, `IG_BATCH_UPLOAD_BATCH=1`): coalesce the
//! per-layer small-table uploads of ONE prefill chunk into one pinned staging
//! arena, issue them as stream-ordered asynchronous H2Ds, and drain the stream
//! ONCE per chunk instead of once per upload.
//!
//! Why this exists. The T1 gap census of the batch cell (8 sequences x 128
//! tokens, a measured run) prices the prefill idle: 7 445 ms of
//! the 13 746 ms window is idle, 96.9 % of it behind `cudaStreamSynchronize`,
//! and the busiest activity pair is `[H2D memcpy] -> [H2D memcpy]` (5 128 gaps,
//! 1.25 ms each, 6 399 ms = 85.9 % of the idle). The signature is a per-upload
//! stream drain: every table is copied and then the host waits for the copy to
//! retire, so the device has nothing queued while the host builds the next
//! table.
//!
//! What this module owns (all of it pure, so it is unit-testable without a
//! device; the arena itself lives in `real/owner_ctx.rs` next to the other
//! per-owner stores):
//!   * the value contract of the switch ([`batch_upload_parse`]) and its
//!     once-per-process latch ([`on`]);
//!   * the pure upload-plan decision ([`plan_upload`]), so "staged" versus "the
//!     shipped single copy" is one testable rule instead of a branch buried in
//!     the forward;
//!   * the pure page-table signature the FMHA elision compares
//!     ([`meta_signature`]) and the elision decision itself ([`meta_elide`]);
//!   * the witnesses and the counters the next census reads back.
//!
//! The arena is a single pinned allocation per owner. Staging one upload at a
//! monotonic offset is what makes "no drain per upload" sound: the shipped path
//! reuses ONE pinned stage (`f3.pin`, `DEC_STAGE`, `md.stage`) and therefore
//! must drain before the next upload overwrites it. With a disjoint region per
//! upload the copies may still be in flight while the host stages the next
//! table, and the single drain at the chunk boundary retires all of them.
//!
//! Default off: unset / empty / `0` / `false` keeps every call site on the
//! shipped synchronous `DeviceBuf::write` bit for bit. A value outside
//! `{unset,"",0,false,1,true}` is refused loudly and never read as "off".
//!
//! Scope: prefill upload path only, no kernel is written, the decode lane and
//! the numeric path are untouched (the same bytes reach the same device
//! offsets; only the number of stream drains changes).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The switch.
pub const BATCH_UPLOAD_SWITCH: &str = "IG_BATCH_UPLOAD_BATCH";
/// One line per process when the switch armed.
pub const BATCH_UPLOAD_ARMED_LINE: &str = "BATCH_UPLOAD_BATCH_ARMED";
/// One line per process when an explicit `0`/`false` was seen.
pub const BATCH_UPLOAD_OFF_LINE: &str = "BATCH_UPLOAD_BATCH_OFF";
/// Named refusal of an out-of-contract switch value.
pub const BATCH_UPLOAD_REFUSED: &str = "IG_BATCH_UPLOAD_BATCH_REFUSED";
/// One line per process when the FMHA page-table elision skipped a re-upload.
pub const BATCH_UPLOAD_ELIDE_LINE: &str = "BATCH_UPLOAD_BATCH_ELIDE";

/// Pinned arena capacity per owner. One 64-row prefill page table is
/// `64 x sparse_topk x 4` bytes (~160 KiB at topk 640), so this holds the page
/// table of every distinct compress ratio of one chunk (DSV4 has two nonzero
/// ratios) with room for the chunk's scalar tables; an upload that does not fit
/// falls back to the shipped single copy instead of failing.
pub const ARENA_BYTES: usize = 4 << 20;

/// Pure value contract of `IG_BATCH_UPLOAD_BATCH` (unit-testable without a
/// device). `Ok(None)` = off, `Ok(Some(()))` = armed, `Err` = outside the
/// contract (never clamped, never silently off).
pub fn batch_upload_parse(value: Option<&str>) -> Result<Option<()>, String> {
    let token = value.map(str::trim).unwrap_or("");
    if token.is_empty() || token == "0" || token.eq_ignore_ascii_case("false") {
        return Ok(None);
    }
    if token == "1" || token.eq_ignore_ascii_case("true") {
        return Ok(Some(()));
    }
    Err(format!(
        "{BATCH_UPLOAD_REFUSED}: {BATCH_UPLOAD_SWITCH}={token} is not in \
         {{unset,\"\",0,false,1,true}} (0/false = the shipped per-upload upload + drain, \
         1/true = one pinned arena + one drain per chunk); refusing instead of guessing, \
         because a silently different upload discipline moves the stream ordering the \
         numeric gate is measured against"
    ))
}

/// Read the switch once per process; a refused value panics by name at startup
/// (the house rule for a switch that changes a transfer discipline).
pub fn batch_upload_startup() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        let raw = std::env::var(BATCH_UPLOAD_SWITCH).ok();
        match batch_upload_parse(raw.as_deref()) {
            Ok(Some(())) => {
                eprintln!(
                    "{BATCH_UPLOAD_ARMED_LINE}: one pinned arena ({ARENA_BYTES} B) + one stream \
                     drain per prefill chunk instead of one drain per upload"
                );
                true
            }
            Ok(None) => {
                if raw.is_some() {
                    eprintln!("{BATCH_UPLOAD_OFF_LINE}: {BATCH_UPLOAD_SWITCH} is off");
                }
                false
            }
            Err(e) => panic!("{e}"),
        }
    })
}

/// The armed latch every call site reads (one cached `bool`).
pub fn on() -> bool {
    batch_upload_startup()
}

/// One upload's disposition. The decision is pure so the switch-off path can be
/// pinned by a unit test without a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UploadPlan {
    /// The shipped path: one `DeviceBuf::write` (pageable source, drains the
    /// stream).
    Direct,
    /// Stage into the arena at `off` and queue one asynchronous H2D; the chunk
    /// boundary drains.
    Staged { off: usize },
}

/// Pure planning rule. `Direct` unless the switch is armed AND the upload fits
/// in the arena's remaining room; an oversized upload keeps the shipped path so
/// a shape this arena does not cover can never fail the run.
pub fn plan_upload(armed: bool, len: usize, used: usize, cap: usize) -> UploadPlan {
    if !armed || len == 0 || len > cap || used > cap || used + len > cap {
        return UploadPlan::Direct;
    }
    UploadPlan::Staged { off: used }
}

/// Pure FNV-1a over the page-table inputs. Two calls with the same sequence
/// slots, positions, visible dense selections and geometry must produce the same
/// bytes, and that is exactly what an equal signature claims; any changed input
/// changes the hash (the unit test pins both directions).
pub fn meta_signature(
    b: usize,
    topk: usize,
    ring_cap: u32,
    seq: &[u32],
    pos: &[u32],
    dense_sel: &[&[u32]],
) -> u64 {
    const PRIME: u64 = 0x100_0000_01b3;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(PRIME);
    };
    mix(b as u64);
    mix(topk as u64);
    mix(ring_cap as u64);
    for i in 0..b {
        mix(seq.get(i).copied().unwrap_or(u32::MAX) as u64);
        mix(pos.get(i).copied().unwrap_or(u32::MAX) as u64);
        let d: &[u32] = dense_sel.get(i).copied().unwrap_or(&[]);
        mix(d.len() as u64);
        for &x in d {
            mix(x as u64);
        }
    }
    h
}

/// Pure elision decision: re-upload only when the switch is armed, the device
/// buffers are provably holding the last uploaded meta (`resident != 0`) and
/// that meta has the same signature and geometry. `resident == 0` is the
/// invalidated state, which every other writer of the four buffers sets.
pub fn meta_elide(armed: bool, resident: u64, sig: u64, resident_b: usize, b: usize) -> bool {
    armed && resident != 0 && resident == sig && resident_b == b
}

/* ---- witnesses and counters (process-wide; the next census reads them) ---- */

static STAGED: AtomicU64 = AtomicU64::new(0);
static DRAINS: AtomicU64 = AtomicU64::new(0);
static ELIDED: AtomicU64 = AtomicU64::new(0);

pub fn note_staged() {
    STAGED.fetch_add(1, Ordering::Relaxed);
}

pub fn note_drain() {
    DRAINS.fetch_add(1, Ordering::Relaxed);
}

/// `(staged uploads, chunk drains, elided re-uploads)`.
pub fn stats() -> (u64, u64, u64) {
    (
        STAGED.load(Ordering::Relaxed),
        DRAINS.load(Ordering::Relaxed),
        ELIDED.load(Ordering::Relaxed),
    )
}

/// Zero the upload census (measurement hygiene, `IG_PREFILL_HYGIENE`): the
/// counters are process-global and the line is printed once per rank, so the
/// driver zeroes them after its warm pass and the printed pair covers exactly
/// the measured forward(s).
pub fn reset_census() {
    STAGED.store(0, Ordering::Relaxed);
    DRAINS.store(0, Ordering::Relaxed);
    ELIDED.store(0, Ordering::Relaxed);
}

/// One line per process, so a lease can tell an armed run from a run that
/// quietly did nothing.
pub fn note_elided_once() {
    static ONCE: OnceLock<()> = OnceLock::new();
    if ONCE.set(()).is_ok() {
        eprintln!(
            "{BATCH_UPLOAD_ELIDE_LINE}: the chunk's FMHA page table is layer-invariant, so the \
             per-layer rebuild + re-upload was skipped (same bytes already resident)"
        );
    }
}

pub fn note_elided() {
    ELIDED.fetch_add(1, Ordering::Relaxed);
    note_elided_once();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value contract: unset/empty/0/false = off (the shipped path),
    /// 1/true = armed, everything else refused by name (never read as "off").
    #[test]
    fn switch_value_contract_is_exact() {
        for off in [
            None,
            Some(""),
            Some("   "),
            Some("0"),
            Some(" 0 "),
            Some("false"),
            Some("FALSE"),
            Some("False"),
        ] {
            assert!(batch_upload_parse(off).unwrap().is_none(), "{off:?} must be off");
        }
        for armed in [Some("1"), Some(" 1 "), Some("true"), Some("True"), Some("TRUE")] {
            assert!(
                batch_upload_parse(armed).unwrap().is_some(),
                "{armed:?} must arm the switch"
            );
        }
        for bad in ["2", "on", "yes", "01", "pre", "trueish", "-1", "batch"] {
            let e = batch_upload_parse(Some(bad)).unwrap_err();
            assert!(e.contains(BATCH_UPLOAD_REFUSED), "{bad}: {e}");
            assert!(e.contains(BATCH_UPLOAD_SWITCH), "{bad}: {e}");
        }
    }

    /// The switch-off path must be the shipped single copy: `plan_upload` says
    /// `Direct` for every geometry while the switch is off, so no call site can
    /// stage anything by accident and the off path stays byte for byte.
    #[test]
    fn switch_off_is_always_the_shipped_single_copy() {
        for (len, used, cap) in [
            (0usize, 0usize, ARENA_BYTES),
            (256, 0, ARENA_BYTES),
            (1 << 20, 0, ARENA_BYTES),
            (ARENA_BYTES, 0, ARENA_BYTES),
            (1 << 20, 3 << 20, ARENA_BYTES),
            (1, usize::MAX, ARENA_BYTES),
        ] {
            assert_eq!(
                plan_upload(false, len, used, cap),
                UploadPlan::Direct,
                "{len}/{used}/{cap}"
            );
        }
    }

    /// The armed plan: stage while the arena has room, fall back to the shipped
    /// copy (never an error, never a corrupt copy) when it does not, and never
    /// stage a zero-length table.
    #[test]
    fn armed_plan_respects_the_arena_bounds() {
        assert_eq!(plan_upload(true, 256, 0, 4096), UploadPlan::Staged { off: 0 });
        assert_eq!(plan_upload(true, 256, 1024, 4096), UploadPlan::Staged { off: 1024 });
        // Exact fit is allowed.
        assert_eq!(plan_upload(true, 1024, 3072, 4096), UploadPlan::Staged { off: 3072 });
        // One byte over falls back instead of overrunning the arena.
        assert_eq!(plan_upload(true, 1025, 3072, 4096), UploadPlan::Direct);
        // Oversized single upload keeps the shipped path.
        assert_eq!(plan_upload(true, 8192, 0, 4096), UploadPlan::Direct);
        // Nothing to stage.
        assert_eq!(plan_upload(true, 0, 0, 4096), UploadPlan::Direct);
        // A used counter past the capacity can never stage.
        assert_eq!(plan_upload(true, 16, 4096, 4096), UploadPlan::Direct);
    }

    /// The elision key must be a function of the page-table content: identical
    /// inputs hash equal, any changed input changes the hash. This is the anchor
    /// that makes "same signature = same bytes" (and therefore a skipped
    /// re-upload) a checkable claim rather than an assumption.
    #[test]
    fn meta_signature_is_content_addressed() {
        let seq = [3u32, 3];
        let pos = [17u32, 18];
        let d0 = [11u32, 12];
        let d1 = [11u32, 12];
        let sel: [&[u32]; 2] = [&d0, &d1];
        let base = meta_signature(2, 640, 128, &seq, &pos, &sel);
        assert_eq!(base, meta_signature(2, 640, 128, &seq, &pos, &sel), "identical inputs");
        assert_ne!(base, meta_signature(2, 641, 128, &seq, &pos, &sel), "topk");
        assert_ne!(base, meta_signature(2, 640, 127, &seq, &pos, &sel), "ring cap");
        assert_ne!(base, meta_signature(1, 640, 128, &seq, &pos, &sel), "row count");
        assert_ne!(base, meta_signature(2, 640, 128, &[3, 4], &pos, &sel), "sequence slots");
        assert_ne!(base, meta_signature(2, 640, 128, &seq, &[17, 19], &sel), "positions");
        let d2 = [11u32, 13];
        let sel2: [&[u32]; 2] = [&d2, &d1];
        assert_ne!(base, meta_signature(2, 640, 128, &seq, &pos, &sel2), "dense selection");
        let d3 = [11u32];
        let sel3: [&[u32]; 2] = [&d3, &d1];
        assert_ne!(base, meta_signature(2, 640, 128, &seq, &pos, &sel3), "dense width");
        // A short input slice must not alias a longer one with the same prefix.
        assert_ne!(
            meta_signature(1, 640, 128, &seq, &pos, &sel),
            meta_signature(2, 640, 128, &seq, &pos, &sel3)
        );
    }

    /// The elision only fires on the switch, only with a resident meta, and only
    /// for the same signature AND the same row count: an invalidated buffer
    /// (`resident == 0`) always re-uploads.
    #[test]
    fn meta_elision_needs_the_switch_and_a_resident_match() {
        let sig = 0xdead_beef_u64;
        assert!(meta_elide(true, sig, sig, 64, 64));
        assert!(!meta_elide(false, sig, sig, 64, 64), "switch off must re-upload");
        assert!(!meta_elide(true, 0, sig, 64, 64), "invalidated buffer");
        assert!(!meta_elide(true, sig, sig ^ 1, 64, 64), "different table");
        assert!(!meta_elide(true, sig, sig, 32, 64), "different row count");
    }

    /// The arena must cover one chunk's whole staged list, including the largest
    /// FMHA page table: otherwise the "one drain per chunk" contract silently
    /// degrades into the fallback on every layer and the arm measures nothing.
    #[test]
    fn arena_covers_one_chunk_of_staged_tables() {
        // 64-row prefill page table at topk 640 (SWA 128 + dense half), the
        // scalar tables of the chunk, and the per-layer comp counter.
        let page = 64 * 640 * 4;
        let mut used = 0usize;
        for len in [256usize, 256, 256, 256, page, 260, 256] {
            match plan_upload(true, len, used, ARENA_BYTES) {
                UploadPlan::Staged { off } => used = off + len,
                UploadPlan::Direct => panic!("a {len} B table does not fit the arena"),
            }
        }
        assert!(used <= ARENA_BYTES, "one chunk needs {used} B");
        // The widest page table the merged-prefill shape can produce (1024 rows)
        // must fit as a single staged upload as well.
        let widest = 1024 * 640 * 4;
        assert_eq!(
            plan_upload(true, widest, 0, ARENA_BYTES),
            UploadPlan::Staged { off: 0 }
        );
        assert!(widest < ARENA_BYTES);
    }

    /// Staging is a transfer discipline, not a data transform: the plan carries
    /// only where in the arena the bytes go.
    #[test]
    fn staged_plan_is_only_an_offset() {
        match plan_upload(true, 64, 128, 4096) {
            UploadPlan::Staged { off } => assert_eq!(off, 128),
            UploadPlan::Direct => panic!("must stage"),
        }
    }
}
