//! Stage-2 round-2 Step 3 (perf, default off, `IG_PREFILL_ATTN_ROW_LANES=1`):
//! fold the two per-row dtype-conversion loops of ONE `fmha_attend_batch` call
//! into ONE `pack_bf16_at` launch and ONE `unpack_bf16_at` launch.
//!
//! Why this exists. The Q1 host census of the batch cell prices the attention
//! half of every prefill layer: `fmha_attend_batch` issues `2b + 1` launches per
//! call (b per-row Q packs, b per-row O unpacks, one FMHA), which is 129
//! launches at b = 64 and 88 752 launches per prefill (688 calls, 43 layers x 2
//! runs x 8 forwards). The attention device window reads 56.9 ms per forward and
//! ~95 % of it is the fixed cost of those tiny row kernels: one 32 768-element
//! pack is ~0.15 us of bandwidth but ~5 us of launch plus single-wave execution.
//!
//! Why the fold is byte-identical. `pack_bf16_kernel` and `unpack_bf16_kernel`
//! (`ig_kernels.cu:10051-10059`) are pure per-element maps - `out[i] = f(in[i])`
//! for `i < n`, 256 threads, no row or tile structure at all - so a per-row loop
//! over `b` calls of `q_elems` elements covers exactly the element index space
//! `i * q_elems + k`, which is the space ONE call with `n = b * q_elems` covers,
//! provided the row offsets are contiguous in the byte sense:
//!
//! ```text
//! pack   dst: row i lands at i * q_row, q_row = q_elems * 2 (bf16), so the
//!             destination is 0-based contiguous by construction;
//!        src: q_off[i]     == q_off[0]     + i * q_elems * 4   (f32, 4 B/elem)
//! unpack src: row i is read at i * q_row, contiguous by construction;
//!        dst: heads_off[i] == heads_off[0] + i * q_elems * 4   (f32, 4 B/elem)
//! ```
//!
//! Same kernel, same per-element round-to-nearest-even, same element order: the
//! bytes are identical, not merely close. The prefill `pfb` lane satisfies both
//! equations (`q_off_v[i] = li * qd4` or `(li - r0) * qd4`, `heads_off_v[i] =
//! li * qd4`, `qd4 = n_head * head_dim * 4`, `dsv4.rs:25419-25424`), which is why
//! the fold is offered there and only there.
//!
//! THE GUARD. Contiguity is a property of the CALLER's offsets, not of the
//! callee's contract, so it is checked at run time - release-live, an O(b) scan,
//! never a `debug_assert` - and the failure path is THE SHIPPED PER-ROW LOOP plus
//! one named note ([`note_fallback`]). Non-contiguous rows therefore cost exactly
//! what they cost today: they never fail, never truncate and never reorder.
//!
//! THE GATED CALL SITES. Exactly one call site asks for the fold: the eager
//! batched prefill (`pfb`) lane in `real/dsv4.rs`, which passes [`on`]. The
//! decode-batch lane and the deferred-batch (`IG_PREFILL_MASK_BATCH`) lane pass
//! `false` and keep their shipped per-row launches byte for byte - the guard
//! cannot even look at them, because [`plan_row_lanes`] answers
//! [`RowLaneWhy::NotRequested`] before it reads an offset.
//!
//! Default off: unset / empty / `0` / `false` keeps every call site on the
//! shipped per-row loop. A value outside `{unset,"",0,false,1,true}` is refused
//! loudly by name and never read as "off".

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The switch.
pub const ATTN_ROW_LANES_SWITCH: &str = "IG_PREFILL_ATTN_ROW_LANES";
/// One line per process when the switch armed.
pub const ATTN_ROW_LANES_ARMED_LINE: &str = "PREFILL_ATTN_ROW_LANES_ARMED";
/// One line per process when an explicit `0`/`false` was seen.
pub const ATTN_ROW_LANES_OFF_LINE: &str = "PREFILL_ATTN_ROW_LANES_OFF";
/// Named refusal of an out-of-contract switch value.
pub const ATTN_ROW_LANES_REFUSED: &str = "IG_PREFILL_ATTN_ROW_LANES_REFUSED";
/// One line per process when a call rode the single-launch fold.
pub const ATTN_ROW_LANES_FOLD_LINE: &str = "PREFILL_ATTN_ROW_LANES_FOLD";
/// One line per process when a call that ASKED for the fold fell back.
pub const ATTN_ROW_LANES_FALLBACK_LINE: &str = "PREFILL_ATTN_ROW_LANES_FALLBACK";

/// Pure value contract of `IG_PREFILL_ATTN_ROW_LANES` (unit-testable without a
/// device). `Ok(None)` = off, `Ok(Some(()))` = armed, `Err` = outside the
/// contract (never clamped, never silently off).
pub fn attn_row_lanes_parse(value: Option<&str>) -> Result<Option<()>, String> {
    let token = value.map(str::trim).unwrap_or("");
    if token.is_empty() || token == "0" || token.eq_ignore_ascii_case("false") {
        return Ok(None);
    }
    if token == "1" || token.eq_ignore_ascii_case("true") {
        return Ok(Some(()));
    }
    Err(format!(
        "{ATTN_ROW_LANES_REFUSED}: {ATTN_ROW_LANES_SWITCH}={token} is not in \
         {{unset,\"\",0,false,1,true}} (0/false = the shipped per-row pack/unpack loop, \
         1/true = one folded pack launch + one folded unpack launch per attention call); \
         refusing instead of guessing, because a silently different launch schedule moves \
         the command-queue pressure the attention window is measured against"
    ))
}

/// Read the switch once per process; a refused value panics by name at the first
/// attention call (the house rule for a switch that changes a launch schedule).
pub fn attn_row_lanes_startup() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        let raw = std::env::var(ATTN_ROW_LANES_SWITCH).ok();
        match attn_row_lanes_parse(raw.as_deref()) {
            Ok(Some(())) => {
                eprintln!(
                    "{ATTN_ROW_LANES_ARMED_LINE}: one pack_bf16_at + one unpack_bf16_at per \
                     attention call instead of one launch per query row (guarded by an O(b) \
                     contiguity check; a non-contiguous caller keeps the per-row loop)"
                );
                true
            }
            Ok(None) => {
                if raw.is_some() {
                    eprintln!("{ATTN_ROW_LANES_OFF_LINE}: {ATTN_ROW_LANES_SWITCH} is off");
                }
                false
            }
            Err(e) => panic!("{e}"),
        }
    })
}

/// The armed latch every call site reads (one cached `bool`).
pub fn on() -> bool {
    attn_row_lanes_startup()
}

/// Why one call could not fold. Every variant is a fallback to the shipped
/// per-row loop, never an error: a shape this fold does not cover must keep
/// running the bytes it always ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowLaneWhy {
    /// The call site did not ask for the fold: the switch is off, or the lane is
    /// one of the two that must keep the shipped trail (the decode-batch lane,
    /// the deferred-batch lane).
    NotRequested,
    /// No query rows: the per-row loop issues nothing either.
    Empty,
    /// The row element layout is not the one the fold assumes: a zero-width row,
    /// or a destination row stride that is not q_elems * 2 bytes (a padded row
    /// would make the folded element index space differ from the per-row one).
    ElementLayout,
    /// q_off or heads_off is shorter than the row count.
    ShortOffsets,
    /// b * q_elems does not fit the kernel's u32 element count.
    TooWide,
    /// q_off[i] != q_off[0] + i * q_elems * 4: the Q source rows are strided.
    SourceNotContiguous,
    /// heads_off[i] != heads_off[0] + i * q_elems * 4: the attention output rows
    /// are strided.
    TargetNotContiguous,
}

impl RowLaneWhy {
    /// Stable token for the named note (grep target for a lease).
    pub fn token(self) -> &'static str {
        match self {
            RowLaneWhy::NotRequested => "not_requested",
            RowLaneWhy::Empty => "empty",
            RowLaneWhy::ElementLayout => "element_layout",
            RowLaneWhy::ShortOffsets => "short_offsets",
            RowLaneWhy::TooWide => "too_wide",
            RowLaneWhy::SourceNotContiguous => "source_not_contiguous",
            RowLaneWhy::TargetNotContiguous => "target_not_contiguous",
        }
    }
}

/// What one `fmha_attend_batch` call does for its Q pack and O unpack rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowLanes {
    /// One `pack_bf16_at(n = b * q_elems)` and one `unpack_bf16_at(n = b *
    /// q_elems)`: the byte-identical row-major image of the per-row loop.
    Folded,
    /// The shipped per-row loop. `why` is the guard's reason and is what the
    /// fallback note carries.
    PerRow(RowLaneWhy),
}

/// One `pack_bf16_at` / `unpack_bf16_at` call: destination byte offset, source
/// byte offset, element count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowCall {
    pub dst_off: usize,
    pub src_off: usize,
    pub n: u32,
}

/// The Q pack schedule of the shipped per-row loop (`paged_kv.rs`,
/// `fmha_attend_batch` step 1): row `i` is written at `i * q_row` and read from
/// `q_off[i]`, one `q_elems`-element launch per row. Shared with the fold so the
/// two schedules cannot drift, and so the unit test pins the very formula the
/// hot path issues.
pub fn per_row_pack<'a>(
    b: usize,
    q_row: usize,
    q_elems: usize,
    q_off: &'a [usize],
) -> impl Iterator<Item = RowCall> + 'a {
    (0..b).map(move |i| RowCall {
        dst_off: i * q_row,
        src_off: q_off[i],
        n: q_elems as u32,
    })
}

/// The O unpack schedule of the shipped per-row loop (step 5): row `i` is read
/// from `i * q_row` and written at `heads_off[i]`.
pub fn per_row_unpack<'a>(
    b: usize,
    q_row: usize,
    q_elems: usize,
    heads_off: &'a [usize],
) -> impl Iterator<Item = RowCall> + 'a {
    (0..b).map(move |i| RowCall {
        dst_off: heads_off[i],
        src_off: i * q_row,
        n: q_elems as u32,
    })
}

/// The folded Q pack: ONE launch covering every row, destination 0-based (row 0
/// is at byte 0 by construction), source based at the first row.
pub fn folded_pack(b: usize, q_elems: usize, q_off: &[usize]) -> RowCall {
    RowCall {
        dst_off: 0,
        src_off: q_off[0],
        n: folded_elems(b, q_elems),
    }
}

/// The folded O unpack: ONE launch covering every row.
pub fn folded_unpack(b: usize, q_elems: usize, heads_off: &[usize]) -> RowCall {
    RowCall {
        dst_off: heads_off[0],
        src_off: 0,
        n: folded_elems(b, q_elems),
    }
}

/// `b * q_elems` as the kernel's `u32` count. The plan already refused anything
/// that does not fit, so a caller reaching this with an oversized count is a
/// programming error, not a shape the run can meet.
fn folded_elems(b: usize, q_elems: usize) -> u32 {
    b.checked_mul(q_elems)
        .and_then(|n| u32::try_from(n).ok())
        .expect("plan_row_lanes bounds the folded element count to u32")
}

/// The pure, release-live guard and plan. `requested` is the call site's answer
/// (the `pfb` lane passes [`on`], every other lane passes `false`); the offsets
/// are the caller's byte offsets. Every refusal is a reason token, never an
/// error: the caller keeps its shipped per-row loop.
///
/// The scan is O(b) and only runs for a call site that asked for the fold, so the
/// default-off path and the two ungated lanes pay one comparison.
pub fn plan_row_lanes(
    requested: bool,
    b: usize,
    q_elems: usize,
    q_row: usize,
    q_off: &[usize],
    heads_off: &[usize],
) -> RowLanes {
    if !requested {
        return RowLanes::PerRow(RowLaneWhy::NotRequested);
    }
    if b == 0 {
        return RowLanes::PerRow(RowLaneWhy::Empty);
    }
    // The element layout: a row is q_elems wide and the packed destination row is
    // exactly q_elems bf16 values. A padded or zero-width row would make the
    // folded index space differ from the per-row one.
    if q_elems == 0 || q_elems.checked_mul(2) != Some(q_row) {
        return RowLanes::PerRow(RowLaneWhy::ElementLayout);
    }
    if q_off.len() < b || heads_off.len() < b {
        return RowLanes::PerRow(RowLaneWhy::ShortOffsets);
    }
    let Some(elems) = b.checked_mul(q_elems) else {
        return RowLanes::PerRow(RowLaneWhy::TooWide);
    };
    if elems > u32::MAX as usize {
        return RowLanes::PerRow(RowLaneWhy::TooWide);
    }
    let stride = q_elems * 4;
    // Row i must sit exactly i full rows past row 0; both offset vectors are
    // already known to hold at least b entries.
    let q_base = q_off[0];
    for (i, &off) in q_off[1..b].iter().enumerate() {
        if off != q_base + (i + 1) * stride {
            return RowLanes::PerRow(RowLaneWhy::SourceNotContiguous);
        }
    }
    let h_base = heads_off[0];
    for (i, &off) in heads_off[1..b].iter().enumerate() {
        if off != h_base + (i + 1) * stride {
            return RowLanes::PerRow(RowLaneWhy::TargetNotContiguous);
        }
    }
    RowLanes::Folded
}

/* ---- witnesses and counters (process-wide; a lease reads them back) ---- */

static FOLDED_CALLS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static FOLDED_ROWS: AtomicU64 = AtomicU64::new(0);

/// Count one folded call and print the once-per-process witness (rows and the
/// folded element count of the first call, which is the shape the lease sees).
pub fn note_folded(b: usize, n: u32) {
    FOLDED_CALLS.fetch_add(1, Ordering::Relaxed);
    FOLDED_ROWS.fetch_add(b as u64, Ordering::Relaxed);
    static ONCE: OnceLock<()> = OnceLock::new();
    if ONCE.set(()).is_ok() {
        eprintln!(
            "{ATTN_ROW_LANES_FOLD_LINE}: rows={b} elems={n} per call, one pack launch + one \
             unpack launch instead of {b} each"
        );
    }
}

/// Count one refused precondition and print the once-per-process named note. Only
/// a call site that ASKED for the fold can reach this; the ungated lanes stay
/// silent by construction.
pub fn note_fallback(why: RowLaneWhy, b: usize) {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
    static ONCE: OnceLock<()> = OnceLock::new();
    if ONCE.set(()).is_ok() {
        eprintln!(
            "{ATTN_ROW_LANES_FALLBACK_LINE} reason={} rows={b}: the guarded precondition does \
             not hold, so this call keeps the shipped per-row pack/unpack loop byte for byte",
            why.token()
        );
    }
}

/// `(folded calls, fallbacks, query rows covered by folded calls)`.
pub fn stats() -> (u64, u64, u64) {
    (
        FOLDED_CALLS.load(Ordering::Relaxed),
        FALLBACKS.load(Ordering::Relaxed),
        FOLDED_ROWS.load(Ordering::Relaxed),
    )
}

/// Zero the census counters (measurement hygiene, `IG_PREFILL_HYGIENE`).
///
/// The counters are process-global and the census line is printed once per rank
/// after the prefill section, so a WARM prefill forward would double every
/// reading. The driver calls this after the warm pass, which makes the printed
/// census cover exactly the measured forward(s) -- i.e. the same numbers the
/// shipped one-forward process prints. It is never called with the switch off, so
/// the shipped path's counters are untouched; the once-per-process witness lines
/// are latches and stay as they are.
pub fn reset_census() {
    FOLDED_CALLS.store(0, Ordering::Relaxed);
    FALLBACKS.store(0, Ordering::Relaxed);
    FOLDED_ROWS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    /* ---- the kernels this schedule feeds, on the host ----
     * pack_bf16_kernel is out[i] = f32_to_bf16_rne(in[i]) for i < n
     * (ig_kernels.cu:10051-10054) and unpack_bf16_kernel is
     * out[i] = f32::from_bits(in[i] << 16) (:10056-10059). The two helpers below
     * are those kernels element for element, so "same bytes" here means the same
     * bytes on the device, including the rounding and the NaN rule. */

    /// The kernel's conversion (ig_kernels.cu:10044-10049): NaN keeps a payload
    /// bit, everything else is round-to-nearest-even.
    fn f32_to_bf16_rne(f: f32) -> u16 {
        let x = f.to_bits();
        if (x & 0x7fff_ffff) > 0x7f80_0000 {
            return ((x >> 16) | 0x0040) as u16;
        }
        let lsb = (x >> 16) & 1;
        (x.wrapping_add(0x7fff).wrapping_add(lsb) >> 16) as u16
    }

    /// ig_pack_bf16(dst + dst_off, src + src_off, n).
    fn pack_sim(dst: &mut [u16], dst_off: usize, src: &[f32], src_off: usize, n: usize) {
        assert_eq!(dst_off % 2, 0, "bf16 destination offsets are element aligned");
        assert_eq!(src_off % 4, 0, "f32 source offsets are element aligned");
        let d0 = dst_off / 2;
        let s0 = src_off / 4;
        for i in 0..n {
            dst[d0 + i] = f32_to_bf16_rne(src[s0 + i]);
        }
    }

    /// ig_unpack_bf16(dst + dst_off, src + src_off, n).
    fn unpack_sim(dst: &mut [f32], dst_off: usize, src: &[u16], src_off: usize, n: usize) {
        assert_eq!(dst_off % 4, 0, "f32 destination offsets are element aligned");
        assert_eq!(src_off % 2, 0, "bf16 source offsets are element aligned");
        let d0 = dst_off / 4;
        let s0 = src_off / 2;
        for i in 0..n {
            dst[d0 + i] = f32::from_bits((src[s0 + i] as u32) << 16);
        }
    }

    /// Source values that separate the two schedules if the element mapping is
    /// wrong in any way: the rounding ties the kernel distinguishes, the two
    /// zeros, subnormals, the extremes and a NaN.
    const PROBE: [f32; 15] = [
        1.0,
        -1.0,
        0.0,
        -0.0,
        1.003_906_2,
        f32::MIN_POSITIVE,
        1.0e-40,
        f32::MAX,
        f32::NEG_INFINITY,
        f32::NAN,
        3.5,
        -7.25,
        1.0e30,
        12_345.678,
        -0.5,
    ];

    /// The value contract: unset/empty/0/false = off (the shipped per-row loop),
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
            assert!(attn_row_lanes_parse(off).unwrap().is_none(), "{off:?} must be off");
        }
        for armed in [Some("1"), Some(" 1 "), Some("true"), Some("True"), Some("TRUE")] {
            assert!(
                attn_row_lanes_parse(armed).unwrap().is_some(),
                "{armed:?} must arm the switch"
            );
        }
        for bad in ["2", "on", "yes", "01", "pre", "trueish", "-1", "rows"] {
            let e = attn_row_lanes_parse(Some(bad)).unwrap_err();
            assert!(e.contains(ATTN_ROW_LANES_REFUSED), "{bad}: {e}");
            assert!(e.contains(ATTN_ROW_LANES_SWITCH), "{bad}: {e}");
        }
    }

    /// THE BYTE-IDENTITY PROOF. The shipped per-row loop and the folded single
    /// launch are run through the kernel's own element semantics over the same
    /// source rows, and every destination element must be equal - both for the Q
    /// pack and for the O unpack. q_off[0]/heads_off[0] are nonzero so the fold's
    /// base offset is exercised, not only the offset-zero case.
    #[test]
    fn folded_schedule_is_byte_identical_to_the_per_row_loop() {
        const Q_ELEMS: usize = PROBE.len();
        const Q_ROW: usize = Q_ELEMS * 2;
        const B: usize = 3;
        const Q_BASE: usize = 8; // bytes: one f32 of slack before row 0
        const H_BASE: usize = 1024;

        // The Q source slab: rows 0..B at Q_BASE + i * q_elems * 4. Row i holds
        // the probe values scaled by (i + 1), so a row mix-up in either schedule
        // is a byte difference and not hidden aliasing.
        let mut q_src = vec![0.0f32; Q_BASE / 4 + B * Q_ELEMS];
        let mut rows: Vec<f32> = Vec::with_capacity(B * Q_ELEMS);
        for i in 0..B {
            for (k, &v) in PROBE.iter().enumerate() {
                let scaled = v * (i as f32 + 1.0);
                rows.push(scaled);
                q_src[Q_BASE / 4 + i * Q_ELEMS + k] = scaled;
            }
        }
        let q_off: Vec<usize> = (0..B).map(|i| Q_BASE + i * Q_ELEMS * 4).collect();
        let heads_off: Vec<usize> = (0..B).map(|i| H_BASE + i * Q_ELEMS * 4).collect();

        assert_eq!(
            plan_row_lanes(true, B, Q_ELEMS, Q_ROW, &q_off, &heads_off),
            RowLanes::Folded,
            "the prefill lane's contiguous rows must fold"
        );

        // 1. Q pack: the per-row loop vs the fold.
        let mut pack_per_row = vec![0u16; B * Q_ELEMS];
        let mut pack_calls = 0usize;
        for c in per_row_pack(B, Q_ROW, Q_ELEMS, &q_off) {
            pack_sim(&mut pack_per_row, c.dst_off, &q_src, c.src_off, c.n as usize);
            pack_calls += 1;
        }
        assert_eq!(pack_calls, B, "the shipped loop issues one pack per row");
        let mut pack_folded = vec![0u16; B * Q_ELEMS];
        let c = folded_pack(B, Q_ELEMS, &q_off);
        assert_eq!(c.dst_off, 0, "row 0 is the destination base");
        assert_eq!(c.src_off, Q_BASE, "the fold starts at the first row");
        assert_eq!(c.n as usize, B * Q_ELEMS, "one launch covers every row");
        pack_sim(&mut pack_folded, c.dst_off, &q_src, c.src_off, c.n as usize);
        for i in 0..B * Q_ELEMS {
            assert_eq!(
                pack_per_row[i], pack_folded[i],
                "Q pack element {i} (row {}, column {}) differs",
                i / Q_ELEMS,
                i % Q_ELEMS
            );
        }

        // 2. O unpack: the per-row loop vs the fold, over the bytes the pack wrote.
        let mut heads_per_row = vec![0.0f32; (H_BASE + B * Q_ELEMS * 4) / 4];
        let mut unpack_calls = 0usize;
        for c in per_row_unpack(B, Q_ROW, Q_ELEMS, &heads_off) {
            unpack_sim(&mut heads_per_row, c.dst_off, &pack_folded, c.src_off, c.n as usize);
            unpack_calls += 1;
        }
        assert_eq!(unpack_calls, B, "the shipped loop issues one unpack per row");
        let mut heads_folded = vec![0.0f32; (H_BASE + B * Q_ELEMS * 4) / 4];
        let c = folded_unpack(B, Q_ELEMS, &heads_off);
        assert_eq!(c.dst_off, H_BASE, "the fold starts at the first row's target");
        assert_eq!(c.src_off, 0, "row 0 is the source base");
        assert_eq!(c.n as usize, B * Q_ELEMS, "one launch covers every row");
        unpack_sim(&mut heads_folded, c.dst_off, &pack_folded, c.src_off, c.n as usize);
        for (i, (a, b)) in heads_per_row.iter().zip(heads_folded.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "O unpack element {i} differs");
        }

        // 3. The fold is one row-major image: the element at (row i, column k) is
        // the packed value of source element i * q_elems + k, the index space the
        // per-row loop visited in that order.
        for i in 0..B {
            for k in 0..Q_ELEMS {
                let want = f32_to_bf16_rne(rows[i * Q_ELEMS + k]);
                assert_eq!(pack_folded[i * Q_ELEMS + k], want, "({i},{k})");
            }
        }
    }

    /// The negative control that makes the guard load-bearing: with one padded row
    /// the per-row loop and the naive fold really do produce different bytes, and
    /// the plan refuses to fold. Without the guard the last row would silently
    /// read the wrong source rows.
    #[test]
    fn a_strided_row_is_refused_and_the_naive_fold_would_differ() {
        const Q_ELEMS: usize = 5;
        const Q_ROW: usize = Q_ELEMS * 2;
        const B: usize = 3;
        // Row 2 starts one row late (a padded slab, a parked row, a strided batch).
        let q_off: Vec<usize> = vec![0, Q_ELEMS * 4, 3 * Q_ELEMS * 4];
        let heads_off: Vec<usize> = (0..B).map(|i| i * Q_ELEMS * 4).collect();
        assert_eq!(
            plan_row_lanes(true, B, Q_ELEMS, Q_ROW, &q_off, &heads_off),
            RowLanes::PerRow(RowLaneWhy::SourceNotContiguous),
            "a gap in the Q row offsets must fall back"
        );

        // Distinct values so the mismatch is a value difference, not a shape one.
        let q_src: Vec<f32> = (0..4 * Q_ELEMS).map(|i| i as f32 + 0.5).collect();
        let mut per_row = vec![0u16; B * Q_ELEMS];
        for c in per_row_pack(B, Q_ROW, Q_ELEMS, &q_off) {
            pack_sim(&mut per_row, c.dst_off, &q_src, c.src_off, c.n as usize);
        }
        let mut naive = vec![0u16; B * Q_ELEMS];
        let c = folded_pack(B, Q_ELEMS, &q_off);
        pack_sim(&mut naive, c.dst_off, &q_src, c.src_off, c.n as usize);
        assert_ne!(
            per_row[2 * Q_ELEMS..3 * Q_ELEMS],
            naive[2 * Q_ELEMS..3 * Q_ELEMS],
            "the guard is the only thing keeping row 2's bytes"
        );

        // The symmetric case: contiguous Q rows, a gap in the output rows.
        let q_ok: Vec<usize> = (0..B).map(|i| i * Q_ELEMS * 4).collect();
        let h_gap: Vec<usize> = vec![0, Q_ELEMS * 4, 3 * Q_ELEMS * 4];
        assert_eq!(
            plan_row_lanes(true, B, Q_ELEMS, Q_ROW, &q_ok, &h_gap),
            RowLanes::PerRow(RowLaneWhy::TargetNotContiguous),
            "a gap in the output row offsets must fall back"
        );
    }

    /// The two ungated lanes: they pass false, so a perfectly contiguous row set
    /// still answers NotRequested and the shipped per-row loop runs. This is the
    /// proof that the decode-batch and the deferred-batch lanes cannot be touched
    /// by the fold, switch or no switch.
    #[test]
    fn lanes_that_do_not_ask_never_fold() {
        let q_off = vec![0usize, 32, 64];
        let heads_off = vec![0usize, 32, 64];
        assert_eq!(
            plan_row_lanes(false, 3, 8, 16, &q_off, &heads_off),
            RowLanes::PerRow(RowLaneWhy::NotRequested)
        );
        // Also with the decode-batch lane's geometry (one token per sequence,
        // rows exactly one q_elems apart) and with a single row.
        assert_eq!(
            plan_row_lanes(false, 8, 8, 16, &[0usize; 8], &[0usize; 8]),
            RowLanes::PerRow(RowLaneWhy::NotRequested)
        );
        assert_eq!(
            plan_row_lanes(false, 1, 8, 16, &q_off[..1], &heads_off[..1]),
            RowLanes::PerRow(RowLaneWhy::NotRequested)
        );
    }

    /// Every other precondition is refused by name and never folded, so an
    /// uncovered shape keeps the shipped bytes instead of failing the run.
    #[test]
    fn guard_refuses_every_layout_it_cannot_fold() {
        let q_off = vec![0usize, 32, 64];
        let heads_off = vec![0usize, 32, 64];
        // A padded destination row (stride != q_elems * 2) changes the element
        // index space, so the fold would write the wrong rows.
        assert_eq!(
            plan_row_lanes(true, 3, 8, 20, &q_off, &heads_off),
            RowLanes::PerRow(RowLaneWhy::ElementLayout)
        );
        // Zero-width rows: nothing to fold, and the contiguity scan would be
        // vacuous.
        assert_eq!(
            plan_row_lanes(true, 3, 0, 0, &q_off, &heads_off),
            RowLanes::PerRow(RowLaneWhy::ElementLayout)
        );
        // No rows: the per-row loop is empty too.
        assert_eq!(
            plan_row_lanes(true, 0, 8, 16, &q_off, &heads_off),
            RowLanes::PerRow(RowLaneWhy::Empty)
        );
        // A short offset vector is the caller's bug; the shipped loop is what runs
        // (and what panics there, exactly as it does today).
        assert_eq!(
            plan_row_lanes(true, 3, 8, 16, &q_off[..2], &heads_off),
            RowLanes::PerRow(RowLaneWhy::ShortOffsets)
        );
        assert_eq!(
            plan_row_lanes(true, 3, 8, 16, &q_off, &heads_off[..1]),
            RowLanes::PerRow(RowLaneWhy::ShortOffsets)
        );
        // b * q_elems must fit the kernel's u32 element count.
        let wide = vec![0usize; 5];
        assert_eq!(
            plan_row_lanes(true, 5, 1 << 30, 1 << 31, &wide, &wide),
            RowLanes::PerRow(RowLaneWhy::TooWide)
        );
    }

    /// The single-row case is the fold's degenerate case and must be the very same
    /// call the per-row loop makes there (one row, the same offsets, the same
    /// count), so b = 1 cannot regress.
    #[test]
    fn one_row_folds_into_the_call_the_loop_already_made() {
        let q_off = [4096usize];
        let heads_off = [64usize];
        assert_eq!(plan_row_lanes(true, 1, 8, 16, &q_off, &heads_off), RowLanes::Folded);
        let per_row = per_row_pack(1, 16, 8, &q_off).next().unwrap();
        let folded = folded_pack(1, 8, &q_off);
        assert_eq!(per_row, folded);
        let per_row = per_row_unpack(1, 16, 8, &heads_off).next().unwrap();
        let folded = folded_unpack(1, 8, &heads_off);
        assert_eq!(per_row, folded);
    }

    /// The reason tokens are the lease's grep targets: they must stay stable and
    /// unique, and no two preconditions may share one.
    #[test]
    fn reason_tokens_are_stable_and_unique() {
        let all = [
            RowLaneWhy::NotRequested,
            RowLaneWhy::Empty,
            RowLaneWhy::ElementLayout,
            RowLaneWhy::ShortOffsets,
            RowLaneWhy::TooWide,
            RowLaneWhy::SourceNotContiguous,
            RowLaneWhy::TargetNotContiguous,
        ];
        let mut seen: Vec<&'static str> = Vec::new();
        for w in all {
            let t = w.token();
            assert!(!t.is_empty());
            assert!(t.chars().all(|c| c.is_ascii_lowercase() || c == '_'), "{t}");
            assert!(!seen.contains(&t), "duplicate token {t}");
            seen.push(t);
        }
        assert_eq!(RowLaneWhy::SourceNotContiguous.token(), "source_not_contiguous");
        assert_eq!(RowLaneWhy::TargetNotContiguous.token(), "target_not_contiguous");
    }
}
