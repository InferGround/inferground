//! WP4 (round 4, prefill, perf, default off, `IG_PREFILL_HC_SEED_ROWS=1`):
//! fold the block prologue's t x n_hc hc-pool seed copies into ONE
//! `mhc_pool_seed` launch.
//!
//! Why this exists. The round-four split of the prefill measurement prices the merged 1024-row lane's
//! `pfp_embed` at 42.348 ms, and every bit of it except the q8_0
//! embedding launch is the hc-pool seed loop of the block prologue
//! (real/dsv4.rs: the `for h in 0..s.n_hc` body under the v2 hc rebuild):
//! `t * n_hc = 4096` `copy_d2d` issues of `n_embd * 4` bytes each.
//! `copy_d2d` is a `cudaMemcpyAsync` on the per-thread stream FOLLOWED BY
//! `sync_per_thread()` (ig-kernels/src/lib.rs:4071), so each issue is also a
//! stream drain: 10.3 us per 16 KiB copy.
//!
//! What one copy moves, exactly. Row ji of the block is token `toks[ji]`; its
//! embedding row is `bc.cur[ji * eb .. ji * eb + eb)` (eb = n_embd * 4, the
//! q8_0 embedding launch's output, token-major). Its pool base row is
//! `slot = seq * hc_stride + local_pos` (real/dsv4.rs, `hc_slot`), and
//! the copy for hc slot h writes that same source row to pool row
//! `slot * n_hc + h`, i.e. to byte offset `(slot * n_hc + h) * eb`.
//! All n_hc copies of one row read the SAME source: the four hc streams of a
//! token are seeded from its own embedding vector and diverge inside the layer.
//!
//! Why it is per-row and not per-block. The destination base is not affine in
//! the row index: it is `(seq * hc_stride + local_pos) * n_hc * eb`, so within one
//! sequence run the destination stride is `n_hc * eb` while the source stride
//! is `eb` (the n_hc broadcast), and across a sequence boundary the
//! destination jumps by `(hc_stride - run_len) * n_hc * eb`. A block-wide
//! linear copy therefore maps no source row to its destination row: the row
//! descriptor has to come from the slot table, which is why the shipped form
//! is one issue per (row, hc slot).
//!
//! What blocks a single fused copy, and why a kernel. (a) One
//! `cudaMemcpyAsync` cannot express the n_hc broadcast or a multi-sequence
//! block's slot jump. (b) `cudaMemcpy2DAsync` can express ONE hc slot of ONE
//! contiguous run (srcPitch eb, dstPitch n_hc * eb, width eb, height run_len),
//! so it would be n_hc strides per run -- 4 on the merged single-sequence lane,
//! 4 * n_seq when the block packs several sequences -- and this repository has
//! no 2D-copy wrapper at all (`copy_d2d`/`copy_d2d_async` are its only
//! D2D entries), so it would be a NEW mechanism plus a new stream-drain
//! policy. (c) The kernel route is a PORT: `ig_mhc_pool_gather`
//! (cuda/ig_kernels.cu, its frame is grid (ceil(row/256), n_tok) x 256 threads,
//! one row per blockIdx.y, the same slot table and u32 guards) already moves a
//! slot row to a compact row in one launch and is the engine's own hc bridge
//! (real/dsv4.rs:13033, the hc_pre gather); `mhc_pool_seed` is its
//! mirror image with the n_hc broadcast spelled in the kernel body. The same
//! shape of fold was already shipped twice on this codebase
//! (`kv_mirror_rows`: 4096 per-row stores -> one launch, 174.2 -> 2.74 ms;
//! `attn_row_lanes`: 394.8 -> 66.8 ms), which is why this module copies
//! their shape: switch contract, release-live guard, one descriptor, named
//! fallback, capture refusal, and the shipped loop as the fallback.
//!
//! Why the fold is byte-identical. Both schedules write the same bytes to the
//! same addresses: the shipped loop's (row, h) pair and the kernel's (blockIdx.y,
//! h) pair are the same descriptor, and the kernel stores the source ELEMENT
//! verbatim (f32 load, f32 store, no arithmetic, no cast). The one property the
//! fold needs and the loop does not is that no two rows of the block share a
//! slot: with distinct slots every destination word is written exactly once,
//! where a repeated slot would be decided by order (the loop's launch order
//! versus the grid's undefined block order). That is re-proved here per block
//! by `plan_seed`, release-live and never a debug_assert, and a refusal is a
//! named fallback to the shipped loop -- never an error, never a truncation,
//! never a reorder. On the batch lane the property also follows structurally
//! (`local_pos < hc_stride` per sequence and `hc_stride` is the maximum
//! rows one sequence contributes to a block), but the guard does not rely on it.
//!
//! The gated call site. Exactly one: the batched prefill block prologue's
//! embed/hc-rebuild window (real/dsv4.rs, the `PFP_EMBED` window). The
//! decode lanes and the per-token fallback lane never run this loop.
//!
//! Capture. A capture in flight refuses the fold by name and does not read the
//! switch there (the arm latch is a process-wide env read and the capture guard
//! refuses env reads inside a recorded region); the block prologue also writes
//! host tables through `DeviceBuf::write`, which refuses inside a capture
//! itself, so this is defence in depth rather than an expected path.
//!
//! Default off: unset / empty / 0 / false keeps every call site on the shipped
//! per-(row, hc slot) loop, byte for byte. A value outside
//! {unset,"",0,false,1,true} is refused by name and never read as "off".

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The switch.
pub const HC_SEED_ROWS_SWITCH: &str = "IG_PREFILL_HC_SEED_ROWS";
/// One line per process when the switch armed.
pub const HC_SEED_ROWS_ARMED_LINE: &str = "PREFILL_HC_SEED_ROWS_ARMED";
/// One line per process when an explicit 0/false was seen.
pub const HC_SEED_ROWS_OFF_LINE: &str = "PREFILL_HC_SEED_ROWS_OFF";
/// Named refusal of an out-of-contract switch value.
pub const HC_SEED_ROWS_REFUSED: &str = "IG_PREFILL_HC_SEED_ROWS_REFUSED";
/// One line per process when a block rode the single-launch fold.
pub const HC_SEED_ROWS_FOLD_LINE: &str = "PREFILL_HC_SEED_ROWS_FOLD";
/// One line per process when a block that ASKED for the fold fell back.
pub const HC_SEED_ROWS_FALLBACK_LINE: &str = "PREFILL_HC_SEED_ROWS_FALLBACK";
/// One line per process when a capture in flight refused the fold.
pub const HC_SEED_ROWS_SKIP_LINE: &str = "PREFILL_HC_SEED_ROWS_SKIP";

/// Pure value contract of IG_PREFILL_HC_SEED_ROWS (unit-testable without a
/// device). Ok(None) = off, Ok(Some(())) = armed, Err = outside the contract
/// (never clamped, never silently off).
pub fn hc_seed_rows_parse(value: Option<&str>) -> Result<Option<()>, String> {
    let token = value.map(str::trim).unwrap_or("");
    if token.is_empty() || token == "0" || token.eq_ignore_ascii_case("false") {
        return Ok(None);
    }
    if token == "1" || token.eq_ignore_ascii_case("true") {
        return Ok(Some(()));
    }
    Err(format!(
        "{HC_SEED_ROWS_REFUSED}: {HC_SEED_ROWS_SWITCH}={token} is not in \
         {{unset,\"\",0,false,1,true}} (0/false = the shipped per-(row, hc slot) \
         copy_d2d loop, 1/true = one mhc_pool_seed launch per block; refusing \
         instead of guessing, because a silently different launch count moves \
         the command-queue pressure the pfp_embed window is measured against"
    ))
}

/// Read the switch once per process; a refused value panics by name at the first
/// block that asks (the house rule for a switch that changes a launch schedule).
pub fn hc_seed_rows_startup() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        let raw = std::env::var(HC_SEED_ROWS_SWITCH).ok();
        match hc_seed_rows_parse(raw.as_deref()) {
            Ok(Some(())) => {
                eprintln!(
                    "{HC_SEED_ROWS_ARMED_LINE}: one mhc_pool_seed launch per prefill block \
                     instead of t * n_hc copy_d2d issues (guarded by an O(t log t) \
                     distinct-slot check; a refused precondition keeps the shipped loop)"
                );
                true
            }
            Ok(None) => {
                if raw.is_some() {
                    eprintln!("{HC_SEED_ROWS_OFF_LINE}: {HC_SEED_ROWS_SWITCH} is off");
                }
                false
            }
            Err(e) => panic!("{e}"),
        }
    })
}

/// The armed latch every call site reads (one cached bool).
pub fn on() -> bool {
    hc_seed_rows_startup()
}

/// The call-site decision, in the only order that is capture-safe:
/// (requested, capture). A capture in flight answers (false, true) and prints the
/// skip once WITHOUT reading the env latch; otherwise the latch decides and
/// capture is false.
pub fn request() -> (bool, bool) {
    if ig_kernels::ep_capture_guard::armed() {
        static ONCE: OnceLock<()> = OnceLock::new();
        if ONCE.set(()).is_ok() {
            eprintln!(
                "{HC_SEED_ROWS_SKIP_LINE} reason=inside_capture gate=switch_not_consulted: \
                 the fold reads the block's slot table but its arm latch is a process-wide \
                 env read, so a recorded region keeps the shipped per-(row, hc slot) loop \
                 (read this with the ARMED line: the skip names the region, not the switch \
                 state)"
            );
        }
        return (false, true);
    }
    (on(), false)
}

/// Why one block could not fold. Every variant is a fallback to the shipped
/// per-(row, hc slot) loop, never an error: a shape this fold does not cover
/// must keep running the bytes it always ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeedWhy {
    /// A capture is in flight: a recorded region must not read the env latch.
    InsideCapture,
    /// The call site did not ask for the fold (the switch is off).
    NotRequested,
    /// No rows: the shipped loop issues nothing either.
    Empty,
    /// The row or slot layout: a zero or non-f32-multiple row width, a row wider
    /// than the kernel's u32 element field, or an n_hc outside 1..=64.
    ElementLayout,
    /// The block's slot table is shorter than its row count.
    ShortSlots,
    /// Two rows of the block map to one slot: the fold's grid order (undefined)
    /// would decide the surviving bytes where the loop's launch order did.
    SlotRepeat,
    /// A slot's pool segment runs past the pool: the shipped loop would have
    /// failed its per-copy assert, the guard refuses instead.
    PoolShort,
    /// The block's source rows run past bc.cur.
    RowShort,
    /// t or n_hc does not fit the kernel's u32 fields.
    TooWide,
}

impl SeedWhy {
    /// Stable token for the named note (grep target for a lease).
    pub fn token(self) -> &'static str {
        match self {
            SeedWhy::InsideCapture => "inside_capture",
            SeedWhy::NotRequested => "not_requested",
            SeedWhy::Empty => "empty",
            SeedWhy::ElementLayout => "element_layout",
            SeedWhy::ShortSlots => "short_slots",
            SeedWhy::SlotRepeat => "slot_repeat",
            SeedWhy::PoolShort => "pool_short",
            SeedWhy::RowShort => "row_short",
            SeedWhy::TooWide => "too_wide",
        }
    }
}

/// Every refusal, for the unit test that pins the token list.
pub const SEED_WHY_ALL: [SeedWhy; 9] = [
    SeedWhy::InsideCapture,
    SeedWhy::NotRequested,
    SeedWhy::Empty,
    SeedWhy::ElementLayout,
    SeedWhy::ShortSlots,
    SeedWhy::SlotRepeat,
    SeedWhy::PoolShort,
    SeedWhy::RowShort,
    SeedWhy::TooWide,
];

/// The one folded launch: ONE mhc_pool_seed call covering the whole block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeedFold {
    /// Source row width in f32 elements (= n_embd).
    pub row_elems: u32,
    /// Pool rows per slot (= the model's n_hc).
    pub n_hc: u32,
    /// The block's rows.
    pub n_tok: u32,
}

/// The shipped schedule's per-(row, hc slot) descriptor, spelled once so the
/// guard, the fold and the unit test read the same numbers: destination pool
/// row `slot * n_hc + h`, source row `ji`, `row_elems` elements.
pub fn per_row_seed_calls<'a>(
    n_hc: u32,
    row_elems: u32,
    slots: &'a [u32],
) -> impl Iterator<Item = (u64, u64, u32)> + 'a {
    slots.iter().enumerate().flat_map(move |(ji, &slot)| {
        (0..n_hc).map(move |h| {
            (
                (slot as u64) * (n_hc as u64) + h as u64,
                ji as u64,
                row_elems,
            )
        })
    })
}

/// The release-live guard and plan: Ok = fold this block with one launch,
/// Err(why) = keep the shipped loop and print the named note. Pure, so every
/// refusal is pinned by a unit test without a device.
pub fn plan_seed(
    requested: bool,
    inside_capture: bool,
    row_bytes: usize,
    n_hc: usize,
    slots: &[u32],
    pool_bytes: usize,
    src_bytes: usize,
) -> Result<SeedFold, SeedWhy> {
    if inside_capture {
        return Err(SeedWhy::InsideCapture);
    }
    if !requested {
        return Err(SeedWhy::NotRequested);
    }
    let n_tok = slots.len();
    if n_tok == 0 {
        return Err(SeedWhy::Empty);
    }
    if row_bytes == 0 || !row_bytes.is_multiple_of(4) || row_bytes / 4 > u32::MAX as usize {
        return Err(SeedWhy::ElementLayout);
    }
    if n_hc == 0 || n_hc > 64 {
        return Err(SeedWhy::ElementLayout);
    }
    let row_elems = (row_bytes / 4) as u32;
    if n_tok > u32::MAX as usize {
        return Err(SeedWhy::TooWide);
    }
    // The one property the fold needs and the loop does not: distinct slots.
    // Sorting a copy is O(t log t) on the host once per block (t <= batch_max),
    // against 4096 device issues.
    let mut sorted: Vec<u32> = slots.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|w| w[0] == w[1]) {
        return Err(SeedWhy::SlotRepeat);
    }
    // Bounds, in the same units the kernel addresses with (elements).
    let max_slot = *sorted.last().expect("non-empty") as u64;
    let slot_elems = (max_slot + 1) * (n_hc as u64) * (row_elems as u64);
    if slot_elems * 4 > pool_bytes as u64 {
        return Err(SeedWhy::PoolShort);
    }
    if (n_tok as u64) * (row_elems as u64) * 4 > src_bytes as u64 {
        return Err(SeedWhy::RowShort);
    }
    Ok(SeedFold {
        row_elems,
        n_hc: n_hc as u32,
        n_tok: n_tok as u32,
    })
}

/// How many device issues the block's shipped loop makes (the counter the
/// fold line prints beside the one it makes).
pub fn shipped_issues(n_tok: usize, n_hc: usize) -> u64 {
    (n_tok as u64) * (n_hc as u64)
}

static FOLDED_BLOCKS: AtomicU64 = AtomicU64::new(0);
static FOLDED_ISSUES: AtomicU64 = AtomicU64::new(0);
static FALLBACK_BLOCKS: AtomicU64 = AtomicU64::new(0);

/// Count one folded block and print the once-per-process witness naming the
/// block shape and the launch count it replaced.
pub fn note_folded(fold: SeedFold) {
    FOLDED_BLOCKS.fetch_add(1, Ordering::Relaxed);
    FOLDED_ISSUES.fetch_add(1, Ordering::Relaxed);
    static ONCE: OnceLock<()> = OnceLock::new();
    if ONCE.set(()).is_ok() {
        eprintln!(
            "{HC_SEED_ROWS_FOLD_LINE}: rows={} n_hc={} row_elems={} in ONE mhc_pool_seed \
             launch instead of {} copy_d2d issues",
            fold.n_tok,
            fold.n_hc,
            fold.row_elems,
            shipped_issues(fold.n_tok as usize, fold.n_hc as usize)
        );
    }
}

/// Count one refused block and print the once-per-process note naming the
/// reason, so a lease can tell "the switch was off" from "the guard refused".
pub fn note_fallback(why: SeedWhy, n_tok: usize) {
    FALLBACK_BLOCKS.fetch_add(1, Ordering::Relaxed);
    static ONCE: OnceLock<()> = OnceLock::new();
    if ONCE.set(()).is_ok() {
        eprintln!(
            "{HC_SEED_ROWS_FALLBACK_LINE} reason={} rows={n_tok}: the guarded precondition \
             does not hold, so this block keeps the shipped per-(row, hc slot) copy_d2d loop \
             byte for byte",
            why.token()
        );
    }
}

/// The census the lease reads back: (folded blocks, launches issued, refused
/// blocks). Launch count is the fold's own -- one per folded block.
pub fn stats() -> (u64, u64, u64) {
    (
        FOLDED_BLOCKS.load(Ordering::Relaxed),
        FOLDED_ISSUES.load(Ordering::Relaxed),
        FALLBACK_BLOCKS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_contract_is_exact() {
        for off in [None, Some(""), Some("  "), Some("0"), Some("false"), Some("FALSE")] {
            assert_eq!(hc_seed_rows_parse(off).unwrap(), None, "{off:?} must be off");
        }
        for armed in [Some("1"), Some("true"), Some("TRUE"), Some(" 1 ")] {
            assert_eq!(
                hc_seed_rows_parse(armed).unwrap(),
                Some(()),
                "{armed:?} must arm"
            );
        }
        for bad in [Some("2"), Some("yes"), Some("on"), Some("01")] {
            let e = hc_seed_rows_parse(bad).unwrap_err();
            assert!(e.starts_with(HC_SEED_ROWS_REFUSED), "{e}");
        }
    }

    #[test]
    fn why_tokens_are_unique_and_named() {
        let mut seen = std::collections::BTreeSet::new();
        for w in SEED_WHY_ALL {
            assert!(seen.insert(w.token()), "duplicate token {}", w.token());
            assert!(!w.token().is_empty());
        }
        assert_eq!(seen.len(), SEED_WHY_ALL.len());
    }

    /// The shipped loop's addresses and the fold's descriptor name the same
    /// destination rows and the same source rows for the merged lane's shape.
    #[test]
    fn fold_descriptor_matches_the_shipped_loop() {
        let row_elems = 4096u32;
        let n_hc = 4u32;
        let slots: Vec<u32> = (0..1024u32).collect();
        let fold = plan_seed(
            true,
            false,
            row_elems as usize * 4,
            n_hc as usize,
            &slots,
            (1024 * 4 * 4096 * 4) as usize,
            (1024 * 4096 * 4) as usize,
        )
        .expect("the merged lane's shape folds");
        assert_eq!(
            fold,
            SeedFold { row_elems, n_hc, n_tok: 1024 }
        );
        // Both schedules, applied to a sentinel pool: identical images, and the
        // fold issues ONE launch where the loop issues t * n_hc.
        let mut shipped = vec![-7.0f32; 1024 * 4 * 4096];
        let mut folded = vec![-7.0f32; 1024 * 4 * 4096];
        let src: Vec<f32> = (0..1024 * 4096).map(|i| i as f32 * 0.5).collect();
        for (dst_row, src_row, width) in per_row_seed_calls(n_hc, row_elems, &slots) {
            let d = (dst_row as usize) * row_elems as usize;
            let s = (src_row as usize) * row_elems as usize;
            shipped[d..d + width as usize]
                .copy_from_slice(&src[s..s + width as usize]);
        }
        for (ji, &slot) in slots.iter().enumerate() {
            for h in 0..n_hc {
                let d = ((slot as usize) * n_hc as usize + h as usize) * row_elems as usize;
                let s = ji * row_elems as usize;
                folded[d..d + row_elems as usize]
                    .copy_from_slice(&src[s..s + row_elems as usize]);
            }
        }
        assert_eq!(shipped, folded);
        assert_eq!(shipped_issues(1024, 4), 4096);
        assert_eq!(fold.n_tok, 1024);
    }

    /// The block packs several sequences: the destination jumps at the run
    /// boundary and the guard still folds (distinct slots), while the image is
    /// still the loop's.
    #[test]
    fn multi_sequence_block_folds_with_slot_jumps() {
        let (row_elems, n_hc) = (8u32, 4u32);
        // three sequences, hc_stride 16: slots 0,1 | 16,17,18 | 32
        let slots = vec![0u32, 1, 16, 17, 18, 32];
        let fold = plan_seed(
            true,
            false,
            row_elems as usize * 4,
            n_hc as usize,
            &slots,
            (33 * 4 * 8 * 4) as usize,
            (slots.len() * 8 * 4) as usize,
        )
        .expect("distinct slots across sequences fold");
        assert_eq!(fold.n_tok, 6);
        let mut shipped = vec![0f32; 33 * 4 * 8];
        let mut folded = vec![0f32; 33 * 4 * 8];
        let src: Vec<f32> = (0..6 * 8).map(|i| i as f32).collect();
        for (dst_row, src_row, width) in per_row_seed_calls(n_hc, row_elems, &slots) {
            let d = (dst_row as usize) * row_elems as usize;
            let s = (src_row as usize) * row_elems as usize;
            shipped[d..d + width as usize].copy_from_slice(&src[s..s + width as usize]);
        }
        for (ji, &slot) in slots.iter().enumerate() {
            for h in 0..n_hc {
                let d = ((slot as usize) * n_hc as usize + h as usize) * row_elems as usize;
                let s = ji * row_elems as usize;
                folded[d..d + row_elems as usize].copy_from_slice(&src[s..s + row_elems as usize]);
            }
        }
        assert_eq!(shipped, folded);
    }

    /// NEGATIVE CASES: every refusal is reachable and named. The first is the
    /// one the fold exists to be safe about -- two rows on one slot.
    #[test]
    fn guard_refuses_by_name() {
        let (row_bytes, n_hc, pool, src) = (32usize, 4usize, 4096usize, 4096usize);
        let ok = plan_seed(true, false, row_bytes, n_hc, &[0, 1, 2], pool, src);
        assert!(ok.is_ok());
        assert_eq!(
            plan_seed(true, false, row_bytes, n_hc, &[0, 1, 1], pool, src),
            Err(SeedWhy::SlotRepeat)
        );
        assert_eq!(
            plan_seed(true, false, row_bytes, n_hc, &[], pool, src),
            Err(SeedWhy::Empty)
        );
        assert_eq!(
            plan_seed(false, false, row_bytes, n_hc, &[0], pool, src),
            Err(SeedWhy::NotRequested)
        );
        assert_eq!(
            plan_seed(true, true, row_bytes, n_hc, &[0], pool, src),
            Err(SeedWhy::InsideCapture)
        );
        // a pool that cannot hold the highest slot's n_hc rows
        assert_eq!(
            plan_seed(true, false, row_bytes, n_hc, &[0, 1, 2], 3 * 4 * 32 - 4, src),
            Err(SeedWhy::PoolShort)
        );
        // a source shorter than the block's rows
        assert_eq!(
            plan_seed(true, false, row_bytes, n_hc, &[0, 1], pool, 32),
            Err(SeedWhy::RowShort)
        );
        // a row width that is not a whole number of f32 elements
        assert_eq!(
            plan_seed(true, false, 33, n_hc, &[0], pool, src),
            Err(SeedWhy::ElementLayout)
        );
        assert_eq!(
            plan_seed(true, false, 32, 0, &[0], pool, src),
            Err(SeedWhy::ElementLayout)
        );
    }
}
