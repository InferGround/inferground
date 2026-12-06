//! Stage-2 round-2 Step 4 (perf, default off, IG_PREFILL_KV_MIRROR_ROWS=1):
//! fold the per-row bf16 page-row mirror loop of the batched prefill lane into
//! ONE paged_kv_store_bf16_rows launch per run.
//!
//! Why this exists. A profile splits the batch prefill's kv append window:
//! per forward kv reads 28.5 ms, of which
//! kv_mirror is 22.1 ms (77.5 percent), and the mirror is one
//! paged_kv_store_bf16 launch per row (real/dsv4.rs:25957-25970): 344 runs x 128
//! rows = 44 032 launches per prefill, 5 504 per forward (43 layers x 1 run of
//! 128 rows; the stage summary averages 8 forwards). One 128-row store is ~1 KiB
//! of bf16 writes but ~4 us of launch plus single-wave execution, which is the
//! same fixed cost the Step 3 fold removed from fmha_attend_batch (attention
//! window 56.9 -> 5.9 ms per forward, IG_PREFILL_ATTN_ROW_LANES).
//!
//! THE BATCH ENTRY ALREADY EXISTS, and this fold uses it instead of a new kernel.
//! ig_kernels::paged_kv_store_bf16_rows (ig-kernels/src/lib.rs:6725, kernel
//! cuda/dsv4_kernels.inc:2057-2081) is the S2a decode-batch form of the store:
//! row r writes the bf16 cast of src[src_off + r*head_dim ..) into pool row
//! seq_arr[r] * n_swa + pos_arr[pos_idx0 + r] % n_swa -- the single-row kernel's
//! body (:2000-2008, row = seq*n_swa + pos_arr[pos_idx] % n_swa, 256 threads,
//! one block) verbatim, once per grid block. The other batch entry,
//! paged_kv_store_bf16_block (lib.rs:6746, kernel :2010-2017), writes a LINEAR
//! destination (dst_off + r*head_dim) and cannot address a paged ring slot, so
//! it is not usable for the mirror.
//!
//! Why the fold is byte-identical. Both schedules run the same per-row body over
//! the same row set; the only thing the fold changes is which host statement
//! computes the row descriptor. The run must therefore satisfy, for every row
//! li in [r0, r1) of one layer:
//!
//!   source   row li of the f32 V slab at byte offset li * hd4, hd4 =
//!            head_dim * 4 -- bc.v is one flat [batch_max][head_dim] f32 buffer
//!            (real/dsv4.rs:23089), so the rows are packed and the fold's
//!            src_off + r*head_dim (r = li - r0) is exactly row li;
//!   slot     ONE pool slot for the whole run: seq = kv_slots[ns]. A run is one
//!            sequence by construction (real/dsv4.rs:28581-28589 splits at seq
//!            changes), and the block prologue writes that slot into every one of
//!            the run's rows of the device seq array (row_seq[li] = kv_slots[ns],
//!            real/dsv4.rs:28641), which is what the rows kernel reads;
//!   position same device pos array, indexed by the absolute row: the fold passes
//!            pos_idx0 = r0, the kernel reads pos_arr[pos_idx0 + r], the per-row
//!            loop read pos_arr[li] -- the same entry;
//!   dtype    bf16 destination row of head_dim values, __float2bfloat16 on both
//!            paths (round-to-nearest-even), head_dim <= 512 (the entry's bound);
//!   slots    n_rows <= n_swa, so the run's ring slots are pairwise distinct
//!            (positions inside a run are consecutive). That is what makes the
//!            batched kernel's per-block order (undefined) irrelevant: no two rows
//!            of ONE launch can write the same slot. A run longer than the window
//!            wraps the ring, so two of its rows DO share a slot; the per-row loop
//!            settles that by launch order (the later launch wins), one launch of b
//!            blocks cannot (the grid's block order is undefined). WP2-1 folds such
//!            a run in window-sized chunks issued in row order -- see THE
//!            ROW-AGNOSTIC FOLD below -- so the schedule never depends on it.
//!
//! THE GUARD. Contiguity and the row-base coupling are properties of the CALLER's
//! offsets, not of the callee's contract, so they are re-proved at run time:
//! plan_mirror_rows is O(b), release-live, never a debug_assert, and every refusal
//! is a named MirrorWhy. ANY refusal runs the shipped per-row loop and prints ONE
//! named note (note_fallback) -- never an error, never a truncation, never a
//! reorder.
//!
//! THE ROW-AGNOSTIC FOLD (WP2-1, round 3). The round-two guard refused b > n_swa
//! outright, which disabled the fold on the merged wide forward (1024 rows on a
//! 128-slot ring) and gave back
//! the round-two win. That refusal was never a kernel bound:
//! paged_kv_store_bf16_rows_kernel (cuda/dsv4_kernels.inc:2057-2067) has no row
//! bound (grid = n_rows, one block per row) and carries the single-row kernel's
//! u32 row arithmetic verbatim, and the page layout is the same ring row per
//! (seq, pos % n_swa) for every row. What the refusal protected is a property of
//! the SCHEDULE: two rows of the same run land on one ring slot only when the run
//! is longer than the window, and a colliding pair inside ONE launch is decided by
//! the grid's undefined block order, where the per-row loop settles it by launch
//! order (the later launch wins, i.e. the later row's bytes).
//!
//! Keep every launch inside one window and no launch contains a collision; keep
//! the launches in row order on the same stream and a slot shared by two launches
//! keeps the later launch's bytes, which are the later row's. So a run of b rows is
//! issued as ceil(b / chunk_rows) launches with chunk_rows = n_swa (the largest
//! chunk whose positions are pairwise-distinct residues modulo the window): chunk
//! c covers rows [c*chunk_rows, min((c+1)*chunk_rows, b)), and chunk c+1 is issued
//! after chunk c on the same stream. Byte identity to the shipped loop therefore
//! holds for ANY b, not only b <= n_swa -- the device-free test below walks
//! n_rows 1, 8, 127, 128, 129, 256 and 1024 across the old boundary and simulates
//! every launch's blocks in REVERSE order to show the schedule does not depend on
//! the block order it must not depend on.
//!
//! THE NAMED FALLBACK. IG_PREFILL_KV_MIRROR_ROWS_CHUNKS=0 restores the round-two
//! single-launch-only fold: a run longer than the window then refuses with
//! MirrorWhy::WindowExceeded and keeps the shipped loop, which is the paired A/B
//! arm that isolates the chunking change from the fold itself. Both fold paths and
//! every refusal are counted, and the census line prints path=single|chunked|
//! mixed|refused|none, chunk_launches=<launches the chunked runs issued> and
//! reason=<the first refusal token> beside the round-two folded/fallbacks/rows
//! fields.
//!
//! THE GATED CALL SITE. Exactly one place asks for the fold: the batched prefill
//! run lane (real/dsv4.rs:25863, the else arm of the block-level dec_batch
//! dispatch). The decode-batch lane keeps its own S2a switch
//! (IG_BATCH_FUSE_KVSTORE, real/dsv4.rs:25695-25730), and the per-token fallback
//! lane's mirror (real/dsv4.rs:26418) is one store interleaved between that row's
//! compressor step and that row's attention, not a loop: neither is touched here.
//!
//! CAPTURE. A capture in flight refuses the fold by name (MirrorWhy::InsideCapture)
//! and the request does not even read the switch there: the arm latch is a
//! process-wide std::env read, and reading the environment inside a recorded
//! region is exactly what ig_kernels::ep_capture_guard refuses. The refusal prints
//! one PREFILL_KV_MIRROR_ROWS_SKIP reason=inside_capture gate=switch_not_consulted
//! line. Read it together with the ARMED line: the skip says a recorded region
//! held a batched prefill run, and only PRESENCE of ARMED says the switch would
//! have folded it (no ARMED line anywhere in the process = the latch was never
//! armed outside a region).
//!
//! Default off: unset / empty / 0 / false keeps every call site on the shipped
//! per-row loop. A value outside {unset,"",0,false,1,true} is refused by name and
//! never read as "off".

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The switch.
pub const KV_MIRROR_ROWS_SWITCH: &str = "IG_PREFILL_KV_MIRROR_ROWS";
/// One line per process when the switch armed.
pub const KV_MIRROR_ROWS_ARMED_LINE: &str = "PREFILL_KV_MIRROR_ROWS_ARMED";
/// One line per process when an explicit 0/false was seen.
pub const KV_MIRROR_ROWS_OFF_LINE: &str = "PREFILL_KV_MIRROR_ROWS_OFF";
/// Named refusal of an out-of-contract switch value.
pub const KV_MIRROR_ROWS_REFUSED: &str = "IG_PREFILL_KV_MIRROR_ROWS_REFUSED";
/// One line per process when a run rode the single-launch fold.
pub const KV_MIRROR_ROWS_FOLD_LINE: &str = "PREFILL_KV_MIRROR_ROWS_FOLD";
/// One line per process when a run that ASKED for the fold fell back.
pub const KV_MIRROR_ROWS_FALLBACK_LINE: &str = "PREFILL_KV_MIRROR_ROWS_FALLBACK";
/// One line per process when a capture in flight refused the fold.
pub const KV_MIRROR_ROWS_SKIP_LINE: &str = "PREFILL_KV_MIRROR_ROWS_SKIP";
/// WP2-1: the chunking sub-switch, consulted only while the fold is armed above.
/// 1/true/unset (default) = row-agnostic (a run above the window is folded in
/// window-sized chunks, in row order); 0/false = the round-two single launch only,
/// whose path above the window is the named WindowExceeded fallback.
pub const KV_MIRROR_ROWS_CHUNKS_SWITCH: &str = "IG_PREFILL_KV_MIRROR_ROWS_CHUNKS";
/// Named refusal of an out-of-contract chunking value.
pub const KV_MIRROR_ROWS_CHUNKS_REFUSED: &str =
    "IG_PREFILL_KV_MIRROR_ROWS_CHUNKS_REFUSED";
/// One line per process when an explicit 0/false restored the round-two guard.
pub const KV_MIRROR_ROWS_CHUNKS_OFF_LINE: &str =
    "PREFILL_KV_MIRROR_ROWS_CHUNKS_OFF";
/// One line per process when a run rode the row-agnostic chunked fold.
pub const KV_MIRROR_ROWS_CHUNKED_LINE: &str = "PREFILL_KV_MIRROR_ROWS_CHUNKED";

/// Pure value contract of IG_PREFILL_KV_MIRROR_ROWS (unit-testable without a
/// device). Ok(None) = off, Ok(Some(())) = armed, Err = outside the contract
/// (never clamped, never silently off).
pub fn kv_mirror_rows_parse(value: Option<&str>) -> Result<Option<()>, String> {
    let token = value.map(str::trim).unwrap_or("");
    if token.is_empty() || token == "0" || token.eq_ignore_ascii_case("false") {
        return Ok(None);
    }
    if token == "1" || token.eq_ignore_ascii_case("true") {
        return Ok(Some(()));
    }
    Err(format!(
        "{KV_MIRROR_ROWS_REFUSED}: {KV_MIRROR_ROWS_SWITCH}={token} is not in \
         {{unset,\"\",0,false,1,true}} (0/false = the shipped per-row \
         paged_kv_store_bf16 loop, 1/true = the row-agnostic fold: one launch per \
         run at or below the ring window and one per window-sized chunk above \
         it; refusing instead of guessing, because a silently different launch \
         schedule moves the command-queue pressure the kv window is measured against"
    ))
}

/// Read the switch once per process; a refused value panics by name at the first
/// store of a batched prefill run (the house rule for a switch that changes a
/// launch schedule).
pub fn kv_mirror_rows_startup() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        let raw = std::env::var(KV_MIRROR_ROWS_SWITCH).ok();
        match kv_mirror_rows_parse(raw.as_deref()) {
            Ok(Some(())) => {
                eprintln!(
                    "{KV_MIRROR_ROWS_ARMED_LINE}: one paged_kv_store_bf16_rows launch per \
                     window-sized chunk (one per run at or below the ring window) \
                     instead of one paged_kv_store_bf16 per row (guarded by an O(b) \
                     contiguity check; a refused precondition keeps the per-row loop; \
                     IG_PREFILL_KV_MIRROR_ROWS_CHUNKS=0 restores the round-two guard)"
                );
                true
            }
            Ok(None) => {
                if raw.is_some() {
                    eprintln!("{KV_MIRROR_ROWS_OFF_LINE}: {KV_MIRROR_ROWS_SWITCH} is off");
                }
                false
            }
            Err(e) => panic!("{e}"),
        }
    })
}

/// The armed latch every call site reads (one cached bool).
pub fn on() -> bool {
    kv_mirror_rows_startup()
}

/// Pure value contract of IG_PREFILL_KV_MIRROR_ROWS_CHUNKS (unit-testable without
/// a device). Ok(true) = row-agnostic chunks (the default, and what an unset
/// variable means), Ok(false) = the round-two single launch only, Err = outside
/// the contract (never clamped, never silently the other path).
pub fn kv_mirror_rows_chunks_parse(value: Option<&str>) -> Result<bool, String> {
    let token = value.map(str::trim).unwrap_or("");
    if token.is_empty() || token == "1" || token.eq_ignore_ascii_case("true") {
        return Ok(true);
    }
    if token == "0" || token.eq_ignore_ascii_case("false") {
        return Ok(false);
    }
    Err(format!(
        "{KV_MIRROR_ROWS_CHUNKS_REFUSED}: {KV_MIRROR_ROWS_CHUNKS_SWITCH}={token} is not \
         in {{unset,\"\",0,false,1,true}} (unset/1/true = fold a run above the ring \
         window in window-sized chunks issued in row order, 0/false = keep the \
         round-two single launch only and refuse such a run by name); refusing \
         instead of guessing, because a silently different launch count moves the \
         command-queue pressure the kv window is measured against"
    ))
}

/// Read the chunking switch once per process. Only reached when the fold itself is
/// armed and no capture is in flight (the call site asks after request() answered
/// fold_wanted), so this env read never lands inside a recorded region. A refused
/// value panics by name, the house rule for a switch that changes a launch count.
pub fn chunking() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        let raw = std::env::var(KV_MIRROR_ROWS_CHUNKS_SWITCH).ok();
        match kv_mirror_rows_chunks_parse(raw.as_deref()) {
            Ok(true) => true,
            Ok(false) => {
                eprintln!(
                    "{KV_MIRROR_ROWS_CHUNKS_OFF_LINE}: {KV_MIRROR_ROWS_CHUNKS_SWITCH} is \
                     off, so a run longer than the ring window keeps the shipped \
                     per-row loop and the fold reports reason=window_exceeded (this is \
                     the round-two guard, kept as the named A/B fallback)"
                );
                false
            }
            Err(e) => panic!("{e}"),
        }
    })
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
                "{KV_MIRROR_ROWS_SKIP_LINE} reason=inside_capture gate=switch_not_consulted: \
                 the batched page-row store reads its seq/pos from device buffers written \
                 outside the region, but the arm latch is a process-wide env read, so a recorded \
                 region keeps the shipped per-row loop (read this with the ARMED line: the skip \
                 names the region, not the switch state)"
            );
        }
        return (false, true);
    }
    (on(), false)
}

/// Why one run could not fold. Every variant is a fallback to the shipped
/// per-row loop, never an error: a shape this fold does not cover must keep
/// running the bytes it always ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorWhy {
    /// A capture is in flight: a recorded region must not read the env latch, and
    /// the lease must be able to see that the switch was not consulted.
    InsideCapture,
    /// The call site did not ask for the fold: the switch is off, or the lane is
    /// one that must keep the shipped trail.
    NotRequested,
    /// No rows: the per-row loop issues nothing either.
    Empty,
    /// The store's element layout: a zero-width row, a head_dim past the entry's
    /// 512 bound, or a zero ring window. The shipped loop would fail or write
    /// nothing; the fold refuses instead of guessing.
    ElementLayout,
    /// src_off or pos_idx is shorter than the row count.
    ShortRows,
    /// The device seq array is shorter than seq_off + b (the fold would read a row
    /// of the seq array that the block prologue never wrote).
    SeqShort,
    /// b > n_swa AND the row-agnostic chunking path is disarmed
    /// (IG_PREFILL_KV_MIRROR_ROWS_CHUNKS=0): one launch of b blocks would let two
    /// of the run's rows map to the same ring slot, and the grid's block order
    /// (undefined) would decide the surviving bytes where the per-row loop's
    /// launch order does. This is the round-two guard, kept as the named A/B
    /// fallback (WP2-1: with chunking armed such a run folds in chunks instead).
    WindowExceeded,
    /// The kernel's u32 row/index fields cannot hold seq_off + b or pos_idx0 + b.
    TooWide,
    /// The three per-row descriptors do not name the same first row: the source
    /// base is not seq_off * head_dim * 4, or pos_idx0 is not seq_off.
    RowBaseMismatch,
    /// src_off[i] != src_off[0] + i * head_dim * 4: the source rows are strided
    /// (a padded V slab, a parked row, a split batch).
    SourceNotContiguous,
    /// pos_idx[i] != pos_idx[0] + i: the position indices are not the run's
    /// consecutive rows, so the fold would read a different position per row.
    PosIndexNotConsecutive,
}

impl MirrorWhy {
    /// Stable token for the named note (grep target for a lease).
    pub fn token(self) -> &'static str {
        match self {
            MirrorWhy::InsideCapture => "inside_capture",
            MirrorWhy::NotRequested => "not_requested",
            MirrorWhy::Empty => "empty",
            MirrorWhy::ElementLayout => "element_layout",
            MirrorWhy::ShortRows => "short_rows",
            MirrorWhy::SeqShort => "seq_short",
            MirrorWhy::WindowExceeded => "window_exceeded",
            MirrorWhy::TooWide => "too_wide",
            MirrorWhy::RowBaseMismatch => "row_base_mismatch",
            MirrorWhy::SourceNotContiguous => "source_not_contiguous",
            MirrorWhy::PosIndexNotConsecutive => "pos_index_not_consecutive",
        }
    }
}

/// The one folded launch: ONE paged_kv_store_bf16_rows call covering n_rows
/// consecutive rows of one run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirrorFold {
    /// Byte offset of the run's first f32 source row in bc.v.
    pub src_off: usize,
    /// Element index of the run's first position in the device pos array.
    pub pos_idx0: u32,
    /// Element index of the run's first row in the device seq array.
    pub seq_off: usize,
    pub n_rows: u32,
    pub head_dim: u32,
    pub n_swa: u32,
}

/// The row-agnostic fold's plan (WP2-1): one run of more than n_swa rows covered by
/// ceil(n_rows / chunk_rows) launches in row order. chunk_rows == n_swa, the
/// largest chunk whose positions are pairwise-distinct residues modulo the ring
/// window, so no launch contains a slot collision; the launches are issued in row
/// order on the same stream, so a slot shared by two chunks keeps the later
/// chunk's bytes -- the later row's, exactly what the per-row loop's launch order
/// leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirrorChunks {
    /// Byte offset of the run's first f32 source row in bc.v.
    pub src_off: usize,
    /// Element index of the run's first position in the device pos array.
    pub pos_idx0: u32,
    /// Element index of the run's first row in the device seq array.
    pub seq_off: usize,
    /// The run's rows (always > chunk_rows by construction).
    pub n_rows: u32,
    /// Rows per launch; the window, and every chunk is at most this wide.
    pub chunk_rows: u32,
    pub head_dim: u32,
    pub n_swa: u32,
}

impl MirrorChunks {
    /// How many paged_kv_store_bf16_rows launches this run issues.
    pub fn n_chunks(&self) -> u32 {
        self.n_rows.div_ceil(self.chunk_rows)
    }

    /// Chunk c as the single-launch descriptor of the existing entry: its source
    /// row base, its position base, its seq-array base and its row count.
    pub fn chunk(&self, c: u32) -> MirrorFold {
        assert!(c < self.n_chunks(), "chunk {c} of {}", self.n_chunks());
        let start = c * self.chunk_rows;
        let rows = (self.n_rows - start).min(self.chunk_rows);
        MirrorFold {
            src_off: self.src_off + start as usize * self.head_dim as usize * 4,
            pos_idx0: self.pos_idx0 + start,
            seq_off: self.seq_off + start as usize,
            n_rows: rows,
            head_dim: self.head_dim,
            n_swa: self.n_swa,
        }
    }

    /// The chunks in issue order (the order the per-row loop's rows had).
    pub fn chunks(&self) -> impl Iterator<Item = MirrorFold> + '_ {
        (0..self.n_chunks()).map(|c| self.chunk(c))
    }
}

/// What one batched prefill run does for its page-row mirror.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorRows {
    /// One paged_kv_store_bf16_rows launch (b <= n_swa): the byte-identical image
    /// of the per-row loop.
    Folded(MirrorFold),
    /// ceil(b / n_swa) paged_kv_store_bf16_rows launches in row order (b > n_swa):
    /// the byte-identical image of the per-row loop, at the same launch count as
    /// the loop's window-wrapped slots require (WP2-1).
    Chunked(MirrorChunks),
    /// The shipped per-row loop. why is the guard's reason and is what the
    /// fallback note carries.
    PerRow(MirrorWhy),
}

impl MirrorRows {
    /// Which schedule this run takes, as the census line's per-run token: single,
    /// chunked or the shipped loop (the per-run view; the process-wide path token
    /// is MirrorStats::path).
    pub fn path(self) -> &'static str {
        match self {
            MirrorRows::Folded(_) => "single",
            MirrorRows::Chunked(_) => "chunked",
            MirrorRows::PerRow(_) => "per_row",
        }
    }
}

/// One paged_kv_store_bf16 call: the shipped loop's per-row descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirrorRowCall {
    /// Byte offset into bc.v (the f32 source row).
    pub src_off: usize,
    /// Element index into the device pos array (the row's own entry).
    pub pos_idx: u32,
    pub head_dim: u32,
    /// The run's single pool slot.
    pub seq: u32,
    pub n_swa: u32,
}

/// The shipped per-row schedule (real/dsv4.rs:25957-25970, whose loop passes
/// src_off = li * hd4, pos_idx = li): spelled once here so the guard, the fold and
/// the unit test read the same numbers instead of three hand-copies of them.
pub fn per_row_mirror<'a>(
    b: usize,
    head_dim: u32,
    seq: u32,
    n_swa: u32,
    src_off: &'a [usize],
    pos_idx: &'a [u32],
) -> impl Iterator<Item = MirrorRowCall> + 'a {
    (0..b).map(move |i| MirrorRowCall {
        src_off: src_off[i],
        pos_idx: pos_idx[i],
        head_dim,
        seq,
        n_swa,
    })
}

/// The folded schedule: ONE launch based at the run's first row, its seq array
/// read at seq_off, its positions read from pos_idx0, n_rows grid blocks.
pub fn folded_mirror(
    b: usize,
    head_dim: u32,
    n_swa: u32,
    seq_off: usize,
    src_off: &[usize],
    pos_idx: &[u32],
) -> MirrorFold {
    MirrorFold {
        src_off: src_off[0],
        pos_idx0: pos_idx[0],
        seq_off,
        n_rows: b as u32,
        head_dim,
        n_swa,
    }
}

/// The row-agnostic schedule's plan (WP2-1): the fold's run-based descriptors plus
/// the chunk width, which is the ring window -- the widest chunk whose positions
/// are pairwise-distinct residues and therefore the fewest launches that keep every
/// launch collision-free.
pub fn chunked_mirror(
    b: usize,
    head_dim: u32,
    n_swa: u32,
    seq_off: usize,
    src_off: &[usize],
    pos_idx: &[u32],
) -> MirrorChunks {
    MirrorChunks {
        src_off: src_off[0],
        pos_idx0: pos_idx[0],
        seq_off,
        n_rows: b as u32,
        chunk_rows: n_swa,
        head_dim,
        n_swa,
    }
}

/// The pure, release-live guard and plan. requested is the call site's answer
/// (request().0), capture its capture half, chunking the row-agnostic path's latch
/// (chunking()); rows_cap is the number of u32 entries in the device seq array;
/// src_off/pos_idx are the per-row descriptors the shipped loop would issue. Every
/// refusal is a reason token, never an error: the caller keeps its shipped per-row
/// loop. Pure: it reads no environment and no device state, so a lease's A/B is a
/// matter of the two arguments its caller latched outside any capture.
///
/// The scan is O(b) and only runs for a run that could fold (a capture or a
/// disarmed switch returns before it reads an offset).
#[allow(clippy::too_many_arguments)] // mirrors the kernel's launch geometry
pub fn plan_mirror_rows(
    requested: bool,
    capture: bool,
    chunking: bool,
    b: usize,
    head_dim: u32,
    n_swa: u32,
    seq_off: usize,
    rows_cap: usize,
    src_off: &[usize],
    pos_idx: &[u32],
) -> MirrorRows {
    if capture {
        return MirrorRows::PerRow(MirrorWhy::InsideCapture);
    }
    if !requested {
        return MirrorRows::PerRow(MirrorWhy::NotRequested);
    }
    if b == 0 {
        return MirrorRows::PerRow(MirrorWhy::Empty);
    }
    // The store's element layout: the entry's own bounds (cuda/dsv4_kernels.inc:2023
    // and :2073 -- head_dim in 1..=512, n_swa > 0).
    if head_dim == 0 || head_dim > 512 || n_swa == 0 {
        return MirrorRows::PerRow(MirrorWhy::ElementLayout);
    }
    if src_off.len() < b || pos_idx.len() < b {
        return MirrorRows::PerRow(MirrorWhy::ShortRows);
    }
    if seq_off.checked_add(b).is_none_or(|end| end > rows_cap) {
        return MirrorRows::PerRow(MirrorWhy::SeqShort);
    }
    // WP2-1: a run longer than the ring window wraps the ring, so two of its rows
    // map to one slot and one launch of b blocks would let the grid's undefined
    // block order pick the survivor. With chunking armed the plan below covers it
    // (window-sized chunks, in row order); with chunking disarmed this is the
    // round-two guard, kept in its old place in the gate order so that arm reports
    // exactly the round-two reasons.
    if b > n_swa as usize && !chunking {
        return MirrorRows::PerRow(MirrorWhy::WindowExceeded);
    }
    let pos0 = pos_idx[0] as usize;
    if u32::try_from(pos0.saturating_add(b)).is_err() {
        return MirrorRows::PerRow(MirrorWhy::TooWide);
    }
    let row_bytes = head_dim as usize * 4;
    // The three descriptors of row 0 (source byte offset, pos index, seq index)
    // must name the SAME row. A caller that built the source base relative to the
    // run (the (li - r0) * hd4 shape the attention fold has to allow) lands here
    // instead of silently reading another sequence's rows.
    if pos0 != seq_off || src_off[0] != seq_off * row_bytes {
        return MirrorRows::PerRow(MirrorWhy::RowBaseMismatch);
    }
    // Row i must sit exactly i full rows past row 0.
    let base = src_off[0];
    for (i, &off) in src_off[1..b].iter().enumerate() {
        if off != base + (i + 1) * row_bytes {
            return MirrorRows::PerRow(MirrorWhy::SourceNotContiguous);
        }
    }
    // The kernel reads pos_arr[pos_idx0 + r], so the run's pos indices must be the
    // consecutive rows the per-row loop used.
    for (i, &idx) in pos_idx[1..b].iter().enumerate() {
        if idx as usize != pos0 + i + 1 {
            return MirrorRows::PerRow(MirrorWhy::PosIndexNotConsecutive);
        }
    }
    // Every descriptor check above is over the WHOLE run and therefore over every
    // chunk: chunk c starts at row c*chunk_rows, its source base is row 0's plus
    // c*chunk_rows full rows (contiguity), its position base is pos0 plus the same
    // row count (consecutive pos indices) and its seq base is seq_off plus the same
    // row count (the seq array holds the run). So a chunk needs no re-proof.
    if b > n_swa as usize {
        return MirrorRows::Chunked(chunked_mirror(
            b, head_dim, n_swa, seq_off, src_off, pos_idx,
        ));
    }
    MirrorRows::Folded(folded_mirror(b, head_dim, n_swa, seq_off, src_off, pos_idx))
}

/* ---- witnesses and counters (process-wide; a lease reads them back) ---- */

/// Every refusal, in the order the process-wide first-refusal latch indexes them.
/// The `reason_tokens_are_stable_and_unique` test walks this array, so a new
/// variant must be appended here (appending moves no earlier latch code).
pub const MIRROR_WHY_ALL: [MirrorWhy; 11] = [
    MirrorWhy::InsideCapture,
    MirrorWhy::NotRequested,
    MirrorWhy::Empty,
    MirrorWhy::ElementLayout,
    MirrorWhy::ShortRows,
    MirrorWhy::SeqShort,
    MirrorWhy::WindowExceeded,
    MirrorWhy::TooWide,
    MirrorWhy::RowBaseMismatch,
    MirrorWhy::SourceNotContiguous,
    MirrorWhy::PosIndexNotConsecutive,
];

/// The latch code of one refusal: its 1-based position in MIRROR_WHY_ALL. 0 = not
/// in the array, which only loses the name in the census and never fails a run.
fn why_latch_code(why: MirrorWhy) -> u64 {
    MIRROR_WHY_ALL
        .iter()
        .position(|&w| w == why)
        .map_or(0, |i| i as u64 + 1)
}

/// The inverse of why_latch_code (0 and out-of-range answer None).
fn why_from_latch(code: u64) -> Option<MirrorWhy> {
    usize::try_from(code.checked_sub(1)?)
        .ok()
        .and_then(|i| MIRROR_WHY_ALL.get(i).copied())
}

static SINGLE_CALLS: AtomicU64 = AtomicU64::new(0);
static CHUNKED_CALLS: AtomicU64 = AtomicU64::new(0);
static CHUNK_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static FOLDED_ROWS: AtomicU64 = AtomicU64::new(0);
static FIRST_FALLBACK: AtomicU64 = AtomicU64::new(0);

/// Count one single-launch folded run and print the once-per-process witness (the
/// row count of the first folded run, which is the shape the lease sees).
pub fn note_folded(b: usize) {
    SINGLE_CALLS.fetch_add(1, Ordering::Relaxed);
    FOLDED_ROWS.fetch_add(b as u64, Ordering::Relaxed);
    static ONCE: OnceLock<()> = OnceLock::new();
    if ONCE.set(()).is_ok() {
        eprintln!(
            "{KV_MIRROR_ROWS_FOLD_LINE}: rows={b} per run, one paged_kv_store_bf16_rows launch \
             instead of {b} paged_kv_store_bf16 launches"
        );
    }
}

/// Count one chunked folded run: its rows, the launches it issued, and the
/// once-per-process witness that names the chunk width and the launch count (the
/// merged wide forward's shape: rows=1024, chunk_rows=128, chunks=8).
pub fn note_chunked(b: usize, chunk_rows: u32, n_chunks: u32) {
    CHUNKED_CALLS.fetch_add(1, Ordering::Relaxed);
    CHUNK_LAUNCHES.fetch_add(n_chunks as u64, Ordering::Relaxed);
    FOLDED_ROWS.fetch_add(b as u64, Ordering::Relaxed);
    static ONCE: OnceLock<()> = OnceLock::new();
    if ONCE.set(()).is_ok() {
        eprintln!(
            "{KV_MIRROR_ROWS_CHUNKED_LINE}: rows={b} per run in {n_chunks} launches of at most \
             {chunk_rows} rows (issued in row order on the same stream) instead of {b} \
             paged_kv_store_bf16 launches"
        );
    }
}

/// Count one refused precondition, record the first reason for the census, and
/// print the once-per-process named note. Only a run that ASKED for the fold can
/// reach this; the disarmed path stays silent by construction.
pub fn note_fallback(why: MirrorWhy, b: usize) {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
    let _ = FIRST_FALLBACK.compare_exchange(
        0,
        why_latch_code(why),
        Ordering::Relaxed,
        Ordering::Relaxed,
    );
    static ONCE: OnceLock<()> = OnceLock::new();
    if ONCE.set(()).is_ok() {
        eprintln!(
            "{KV_MIRROR_ROWS_FALLBACK_LINE} reason={} rows={b}: the guarded precondition does \
             not hold, so this run keeps the shipped per-row page-row store byte for byte",
            why.token()
        );
    }
}

/// The fold's census: which path the process took and what it cost in launches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MirrorStats {
    /// Runs that rode exactly ONE paged_kv_store_bf16_rows launch (b <= n_swa).
    pub single: u64,
    /// Runs that rode the row-agnostic chunked fold (b > n_swa).
    pub chunked: u64,
    /// The paged_kv_store_bf16_rows launches those chunked runs issued.
    pub chunk_launches: u64,
    /// Runs that ASKED for the fold and were refused by name.
    pub fallbacks: u64,
    /// Query rows covered by folded and chunked runs together.
    pub rows: u64,
    /// The first refusal seen (None = no run was refused).
    pub fallback_why: Option<MirrorWhy>,
}

impl MirrorStats {
    /// Folded runs, single-launch plus chunked: the round-two `folded=` reading.
    pub fn folded(&self) -> u64 {
        self.single + self.chunked
    }

    /// Which path the process took, as the census line's path token: single |
    /// chunked | mixed | refused | none.
    pub fn path(&self) -> &'static str {
        match (self.single, self.chunked, self.fallbacks) {
            (0, 0, 0) => "none",
            (0, 0, _) => "refused",
            (_, 0, _) => "single",
            (0, _, _) => "chunked",
            _ => "mixed",
        }
    }

    /// The first refusal's token, or "none".
    pub fn reason(&self) -> &'static str {
        self.fallback_why.map_or("none", MirrorWhy::token)
    }
}

/// Zero the census counters (measurement hygiene, `IG_PREFILL_HYGIENE`).
///
/// Same contract as `attn_row_lanes::reset_census`: the counters are
/// process-global and printed once per rank, so the warm forward would double
/// every reading. The first-refusal latch and the `path`/`reason` tokens are
/// derived from these counters, so they are recomputed from the measured
/// forward's own runs -- which is exactly what the shipped process reports.
pub fn reset_census() {
    SINGLE_CALLS.store(0, Ordering::Relaxed);
    CHUNKED_CALLS.store(0, Ordering::Relaxed);
    CHUNK_LAUNCHES.store(0, Ordering::Relaxed);
    FALLBACKS.store(0, Ordering::Relaxed);
    FOLDED_ROWS.store(0, Ordering::Relaxed);
    FIRST_FALLBACK.store(0, Ordering::Relaxed);
}

/// The census, read back once per rank after the prefill drain.
pub fn stats() -> MirrorStats {
    MirrorStats {
        single: SINGLE_CALLS.load(Ordering::Relaxed),
        chunked: CHUNKED_CALLS.load(Ordering::Relaxed),
        chunk_launches: CHUNK_LAUNCHES.load(Ordering::Relaxed),
        fallbacks: FALLBACKS.load(Ordering::Relaxed),
        rows: FOLDED_ROWS.load(Ordering::Relaxed),
        fallback_why: why_from_latch(FIRST_FALLBACK.load(Ordering::Relaxed)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /* ---- the kernels this schedule feeds, on the host ----
     * paged_kv_store_bf16_kernel (cuda/dsv4_kernels.inc:2000-2008) writes
     *   row = seq * n_swa + pos_arr[pos_idx] % n_swa
     *   dst[row * head_dim + d] = __float2bfloat16(src[d])   for d < head_dim
     * and paged_kv_store_bf16_rows_kernel (:2057-2067) writes the same body for
     * row r of the grid with seq_arr[r], pos_arr[pos_idx0 + r] and
     * src + r * head_dim. The helpers below are those kernels element for
     * element, so "same bytes" here means the same bytes on the device. */

    /// The kernels' conversion: round-to-nearest-even, NaN keeps a payload bit
    /// (the same helper the Step 3 fold's proof uses).
    fn f32_to_bf16_rne(f: f32) -> u16 {
        let x = f.to_bits();
        if (x & 0x7fff_ffff) > 0x7f80_0000 {
            return ((x >> 16) | 0x0040) as u16;
        }
        let lsb = (x >> 16) & 1;
        (x.wrapping_add(0x7fff).wrapping_add(lsb) >> 16) as u16
    }

    fn slot_row(seq: u32, pos: u32, n_swa: u32) -> usize {
        (seq * n_swa + pos % n_swa) as usize
    }

    /// ig_paged_kv_store_bf16(dst, src + src_off, head_dim, seq, pos, pos_idx, n_swa).
    #[allow(clippy::too_many_arguments)]
    fn store_one(
        pool: &mut [u16],
        seq: u32,
        pos: &[u32],
        pos_idx: u32,
        n_swa: u32,
        src: &[f32],
        src_off: usize,
        head_dim: u32,
    ) {
        let row = slot_row(seq, pos[pos_idx as usize], n_swa);
        let dst = row * head_dim as usize;
        let s = src_off / 4;
        for d in 0..head_dim as usize {
            pool[dst + d] = f32_to_bf16_rne(src[s + d]);
        }
    }

    /// ig_paged_kv_store_bf16_rows(..., seq + seq_off, pos + pos_idx0, n_rows).
    /// The batched kernel's grid blocks run concurrently; row_order is the order
    /// in which this simulation applies them (row order = the benign one, reverse
    /// = the other legal one).
    #[allow(clippy::too_many_arguments)]
    fn store_rows(
        pool: &mut [u16],
        seq: &[u32],
        seq_off: usize,
        pos: &[u32],
        pos_idx0: u32,
        n_swa: u32,
        src: &[f32],
        src_off: usize,
        head_dim: u32,
        n_rows: u32,
        row_order: &[usize],
    ) {
        // The kernel launches exactly n_rows blocks; the simulated order is a
        // permutation of them, so a short order would hide a row.
        assert_eq!(row_order.len(), n_rows as usize);
        for &r in row_order {
            let row = slot_row(seq[seq_off + r], pos[pos_idx0 as usize + r], n_swa);
            let dst = row * head_dim as usize;
            let s = src_off / 4 + r * head_dim as usize;
            for d in 0..head_dim as usize {
                pool[dst + d] = f32_to_bf16_rne(src[s + d]);
            }
        }
    }

    /// Source values that separate the two schedules if the row mapping is wrong
    /// in any way: the rounding ties the kernel distinguishes, both zeros,
    /// subnormals, the extremes and a NaN.
    const PROBE: [f32; 12] = [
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
    ];

    /// THE BYTE-IDENTITY PROOF. The shipped per-row loop and the folded single
    /// launch are run through the kernels' own host semantics over the same
    /// source rows and the same pool, and every pool element must be equal. The
    /// run starts at a nonzero row (seq_off = 3, src_off[0] = 3 * row_bytes) so
    /// the fold's base offsets are exercised, and every row carries distinct
    /// values so a row mix-up is a byte difference.
    #[test]
    fn folded_schedule_is_byte_identical_to_the_per_row_loop() {
        const HEAD_DIM: u32 = PROBE.len() as u32;
        const ROW_BYTES: usize = PROBE.len() * 4;
        const N_SWA: u32 = 128;
        const SEQ: u32 = 1;
        const B: usize = 3;
        const SEQ_OFF: usize = 3;
        const POOL_ROWS: usize = 2 * N_SWA as usize;

        // The f32 V slab: rows 3..6 at 3 * row_bytes, each scaled so the rows are
        // distinguishable.
        let mut src = vec![0.0f32; (SEQ_OFF + B + 1) * PROBE.len()];
        for li in 0..SEQ_OFF + B + 1 {
            for (k, &v) in PROBE.iter().enumerate() {
                src[li * PROBE.len() + k] = v * (li as f32 + 1.0);
            }
        }
        let src_off: Vec<usize> = (0..B).map(|i| (SEQ_OFF + i) * ROW_BYTES).collect();
        let pos_idx: Vec<u32> = (0..B).map(|i| (SEQ_OFF + i) as u32).collect();
        // The device pos/seq arrays are block-indexed: entries before the run
        // belong to earlier rows, so an off-by-one base would read them.
        let mut pos = vec![0u32; SEQ_OFF + B];
        for i in 0..B {
            pos[SEQ_OFF + i] = 130 + i as u32;
        }
        let mut seq = vec![0u32; SEQ_OFF + B];
        for i in 0..B {
            seq[SEQ_OFF + i] = SEQ;
        }

        assert_eq!(
            plan_mirror_rows(
                true, false, true, B, HEAD_DIM, N_SWA, SEQ_OFF, seq.len(), &src_off, &pos_idx
            ),
            MirrorRows::Folded(MirrorFold {
                src_off: SEQ_OFF * ROW_BYTES,
                pos_idx0: SEQ_OFF as u32,
                seq_off: SEQ_OFF,
                n_rows: B as u32,
                head_dim: HEAD_DIM,
                n_swa: N_SWA,
            }),
            "the prefill run's contiguous rows must fold"
        );

        // 1. The shipped loop: one store per row.
        let mut per_row = vec![0xABCDu16; POOL_ROWS * HEAD_DIM as usize];
        let mut calls = 0usize;
        for c in per_row_mirror(B, HEAD_DIM, SEQ, N_SWA, &src_off, &pos_idx) {
            store_one(
                &mut per_row,
                c.seq,
                &pos,
                c.pos_idx,
                c.n_swa,
                &src,
                c.src_off,
                c.head_dim,
            );
            calls += 1;
        }
        assert_eq!(calls, B, "the shipped loop issues one store per row");

        // 2. The fold: one launch.
        let f = folded_mirror(B, HEAD_DIM, N_SWA, SEQ_OFF, &src_off, &pos_idx);
        let order: Vec<usize> = (0..B).collect();
        let mut folded = vec![0xABCDu16; POOL_ROWS * HEAD_DIM as usize];
        store_rows(
            &mut folded, &seq, f.seq_off, &pos, f.pos_idx0, f.n_swa, &src, f.src_off,
            f.head_dim, f.n_rows, &order,
        );
        for (i, (a, b)) in per_row.iter().zip(folded.iter()).enumerate() {
            assert_eq!(
                a, b,
                "pool element {i} (slot {}, column {}) differs",
                i / HEAD_DIM as usize,
                i % HEAD_DIM as usize
            );
        }

        // 3. The fold is exactly the row-major image of the source rows: row i
        // lands in its own slot with the bf16 cast of source row i.
        for i in 0..B {
            let slot = slot_row(SEQ, pos[SEQ_OFF + i], N_SWA);
            for k in 0..HEAD_DIM as usize {
                let want = f32_to_bf16_rne(src[(SEQ_OFF + i) * PROBE.len() + k]);
                assert_eq!(folded[slot * HEAD_DIM as usize + k], want, "row {i} column {k}");
            }
        }
    }

    /// THE ROW-AGNOSTIC EQUIVALENCE PROOF (WP2-1). For every shape the fold must
    /// cover -- the old guard's 128/129 boundary and the merged wide forward's 1024
    /// rows included -- the plan is built, the REFERENCE per-row loop and the planned
    /// schedule are run through the kernels' host semantics, and every pool element
    /// must be equal. Each batched launch is simulated with its blocks in REVERSE
    /// order, the other order the CUDA model permits, so a schedule that silently
    /// depended on the block order inside a launch would differ here.
    ///
    /// Shapes: 1 (the degenerate single row), 8, 127, 128 (the last single launch),
    /// 129 (the first chunked run: 128 + 1), 256 and 1024 (the merged wide forward,
    /// eight launches). The run starts at row 3 (seq_off = 3) so the fold's bases are
    /// exercised, and positions 130.. wrap the 128-slot ring, which is exactly the
    /// collision the chunking has to resolve in row order.
    #[test]
    fn the_row_agnostic_fold_is_byte_identical_at_every_shape() {
        const HEAD_DIM: u32 = PROBE.len() as u32;
        const ROW_BYTES: usize = PROBE.len() * 4;
        const N_SWA: u32 = 128;
        const SEQ: u32 = 1;
        const SEQ_OFF: usize = 3;
        const POOL_ROWS: usize = 2 * N_SWA as usize;
        for &b in &[1usize, 8, 127, 128, 129, 256, 1024] {
            let rows = SEQ_OFF + b;
            // Distinct values per row, so a row mix-up is a byte difference.
            let src: Vec<f32> = (0..rows * PROBE.len() + PROBE.len())
                .map(|i| PROBE[i % PROBE.len()] * ((i / PROBE.len()) as f32 + 1.0))
                .collect();
            let src_off: Vec<usize> = (0..b).map(|i| (SEQ_OFF + i) * ROW_BYTES).collect();
            let pos_idx: Vec<u32> = (0..b).map(|i| (SEQ_OFF + i) as u32).collect();
            let mut pos = vec![0u32; rows];
            let mut seq = vec![0u32; rows];
            for i in 0..b {
                pos[SEQ_OFF + i] = 130 + i as u32;
                seq[SEQ_OFF + i] = SEQ;
            }

            let plan = plan_mirror_rows(
                true, false, true, b, HEAD_DIM, N_SWA, SEQ_OFF, seq.len(), &src_off, &pos_idx,
            );
            // The plan's path is exactly the boundary rule: ONE launch at or below
            // the window, ceil(b / n_swa) launches above it.
            let launches = match plan {
                MirrorRows::Folded(f) => {
                    assert!(b <= N_SWA as usize, "b={b} must not ride one launch");
                    assert_eq!(plan.path(), "single");
                    assert_eq!(f.n_rows as usize, b);
                    assert_eq!(f.src_off, SEQ_OFF * ROW_BYTES);
                    assert_eq!(f.pos_idx0, SEQ_OFF as u32);
                    assert_eq!(f.seq_off, SEQ_OFF);
                    1usize
                }
                MirrorRows::Chunked(c) => {
                    assert!(b > N_SWA as usize, "b={b} must ride chunks");
                    assert_eq!(plan.path(), "chunked");
                    assert_eq!(c.n_rows as usize, b);
                    assert_eq!(c.chunk_rows, N_SWA, "the chunk width is the ring window");
                    assert_eq!(c.n_chunks() as usize, b.div_ceil(N_SWA as usize));
                    // Every chunk is the per-row loop's own descriptor for that row:
                    // the same source base, position base and seq base, and no chunk
                    // ever exceeds the window.
                    for (k, f) in c.chunks().enumerate() {
                        let start = k * N_SWA as usize;
                        assert_eq!(f.src_off, src_off[start], "chunk {k} source base");
                        assert_eq!(f.pos_idx0, pos_idx[start], "chunk {k} position base");
                        assert_eq!(f.seq_off, SEQ_OFF + start, "chunk {k} seq base");
                        assert!(f.n_rows as usize >= 1 && f.n_rows <= N_SWA);
                    }
                    c.n_chunks() as usize
                }
                MirrorRows::PerRow(why) => panic!("b={b} must fold, refused {why:?}"),
            };
            if b == 1024 {
                // The merged wide forward: eight launches of at most 128 rows.
                assert_eq!(launches, 8, "1024 rows at the 128-slot window is eight launches");
            }

            // 1. The reference: the shipped per-row loop, one store per row.
            let mut per_row = vec![0xABCDu16; POOL_ROWS * HEAD_DIM as usize];
            for c in per_row_mirror(b, HEAD_DIM, SEQ, N_SWA, &src_off, &pos_idx) {
                store_one(
                    &mut per_row, c.seq, &pos, c.pos_idx, c.n_swa, &src, c.src_off, c.head_dim,
                );
            }

            // 2. The planned schedule, every launch's blocks in reverse order.
            let mut folded = vec![0xABCDu16; POOL_ROWS * HEAD_DIM as usize];
            match plan {
                MirrorRows::Folded(f) => {
                    let order: Vec<usize> = (0..f.n_rows as usize).rev().collect();
                    store_rows(
                        &mut folded, &seq, f.seq_off, &pos, f.pos_idx0, f.n_swa, &src, f.src_off,
                        f.head_dim, f.n_rows, &order,
                    );
                }
                MirrorRows::Chunked(c) => {
                    for f in c.chunks() {
                        let order: Vec<usize> = (0..f.n_rows as usize).rev().collect();
                        store_rows(
                            &mut folded, &seq, f.seq_off, &pos, f.pos_idx0, f.n_swa, &src,
                            f.src_off, f.head_dim, f.n_rows, &order,
                        );
                    }
                }
                MirrorRows::PerRow(_) => unreachable!(),
            }
            for (i, (got, want)) in folded.iter().zip(per_row.iter()).enumerate() {
                assert_eq!(
                    got,
                    want,
                    "b={b} pool element {i} (slot {}, column {}) differs",
                    i / HEAD_DIM as usize,
                    i % HEAD_DIM as usize
                );
            }
        }
    }

    /// The chunk plan's arithmetic and the per-run path token, at the shapes the
    /// census is read at: 1, 8, 127, 128 -> ONE launch; 129 -> 2; 256 -> 2; 1024 -> 8.
    #[test]
    fn the_chunk_plan_splits_at_the_window_and_names_its_path() {
        const HEAD_DIM: u32 = 512;
        const ROW_BYTES: usize = 512 * 4;
        const N_SWA: u32 = 128;
        let src_off: Vec<usize> = (0..1024).map(|i| i * ROW_BYTES).collect();
        let pos_idx: Vec<u32> = (0..1024).map(|i| i as u32).collect();
        for &(b, want) in &[(1usize, 1u32), (8, 1), (127, 1), (128, 1), (129, 2), (256, 2), (1024, 8)] {
            let plan = plan_mirror_rows(
                true, false, true, b, HEAD_DIM, N_SWA, 0, b, &src_off[..b], &pos_idx[..b],
            );
            let launches = match plan {
                MirrorRows::Folded(f) => {
                    assert_eq!(f.n_rows as usize, b);
                    assert_eq!(plan.path(), "single");
                    1
                }
                MirrorRows::Chunked(c) => {
                    assert_eq!(c.n_chunks(), want);
                    assert_eq!(plan.path(), "chunked");
                    c.n_chunks()
                }
                MirrorRows::PerRow(why) => panic!("b={b} must fold, refused {why:?}"),
            };
            assert_eq!(launches, want, "launch count at b={b}");
        }
        // The disarmed arm keeps the round-two refusal for the same shapes.
        for &b in &[129usize, 256, 1024] {
            assert_eq!(
                plan_mirror_rows(
                    true, false, false, b, HEAD_DIM, N_SWA, 0, b, &src_off[..b], &pos_idx[..b]
                ),
                MirrorRows::PerRow(MirrorWhy::WindowExceeded),
                "b={b} must keep the named fallback when chunking is disarmed"
            );
        }
    }

    /// The row-agnostic path's value contract: unset/empty/1/true = chunks (the
    /// default), 0/false = the round-two guard, everything else refused by name.
    #[test]
    fn chunking_switch_value_contract_is_exact() {
        for on in [
            None,
            Some(""),
            Some("   "),
            Some("1"),
            Some(" 1 "),
            Some("true"),
            Some("TRUE"),
        ] {
            assert!(kv_mirror_rows_chunks_parse(on).unwrap(), "{on:?} must chunk");
        }
        for off in [Some("0"), Some(" 0 "), Some("false"), Some("False")] {
            assert!(
                !kv_mirror_rows_chunks_parse(off).unwrap(),
                "{off:?} must keep the round-two guard"
            );
        }
        for bad in ["2", "on", "yes", "01", "rows", "trueish", "-1"] {
            let e = kv_mirror_rows_chunks_parse(Some(bad)).unwrap_err();
            assert!(e.contains(KV_MIRROR_ROWS_CHUNKS_REFUSED), "{bad}: {e}");
            assert!(e.contains(KV_MIRROR_ROWS_CHUNKS_SWITCH), "{bad}: {e}");
        }
    }

    /// The census names the path it took: only single launches, only chunks, both,
    /// only refusals, or nothing. The token is a lease's grep target, so it must be
    /// exact, and the first refusal must survive the latch round trip.
    #[test]
    fn the_census_names_the_path_and_the_first_refusal() {
        let base = MirrorStats::default();
        assert_eq!(base.path(), "none");
        assert_eq!(base.reason(), "none");
        assert_eq!(MirrorStats { single: 344, ..base }.path(), "single");
        assert_eq!(
            MirrorStats { chunked: 43, chunk_launches: 344, ..base }.path(),
            "chunked"
        );
        assert_eq!(MirrorStats { single: 1, chunked: 1, ..base }.path(), "mixed");
        let refused = MirrorStats {
            fallbacks: 1,
            fallback_why: Some(MirrorWhy::WindowExceeded),
            ..base
        };
        assert_eq!(refused.path(), "refused");
        assert_eq!(refused.reason(), "window_exceeded");
        assert_eq!(MirrorStats { single: 43, ..base }.folded(), 43);
        assert_eq!(MirrorStats { chunked: 43, ..base }.folded(), 43);

        assert_eq!(why_from_latch(0), None);
        assert_eq!(why_from_latch(MIRROR_WHY_ALL.len() as u64 + 1), None);
        for (i, w) in MIRROR_WHY_ALL.iter().enumerate() {
            assert_eq!(why_latch_code(*w), i as u64 + 1);
            assert_eq!(why_from_latch(i as u64 + 1), Some(*w));
            assert_eq!(
                MirrorStats { fallback_why: Some(*w), ..base }.reason(),
                w.token(),
                "the census must report {w:?} by name"
            );
        }
    }

    /// The negative control that makes the guard load-bearing: with one padded
    /// source row the per-row loop and the naive fold really do produce different
    /// bytes, and the plan refuses to fold. Without the guard the last row would
    /// silently read the next row's f32 values.
    #[test]
    fn a_padded_row_is_refused_and_the_naive_fold_would_differ() {
        const HEAD_DIM: u32 = 4;
        const ROW_BYTES: usize = 16;
        const N_SWA: u32 = 128;
        const B: usize = 3;
        let src: Vec<f32> = (0..5 * HEAD_DIM as usize).map(|i| i as f32 + 0.5).collect();
        // Row 2 starts one row late: the slab was padded, a row was parked.
        let src_off: Vec<usize> = vec![0, ROW_BYTES, 3 * ROW_BYTES];
        let pos_idx: Vec<u32> = vec![0, 1, 2];
        let pos: Vec<u32> = vec![7, 8, 9, 10];
        let seq: Vec<u32> = vec![1; 4];
        assert_eq!(
            plan_mirror_rows(true, false, true, B, HEAD_DIM, N_SWA, 0, seq.len(), &src_off, &pos_idx),
            MirrorRows::PerRow(MirrorWhy::SourceNotContiguous),
            "a gap in the source row offsets must fall back"
        );

        let mut per_row = vec![0u16; 2 * N_SWA as usize * HEAD_DIM as usize];
        for c in per_row_mirror(B, HEAD_DIM, 1, N_SWA, &src_off, &pos_idx) {
            store_one(
                &mut per_row, c.seq, &pos, c.pos_idx, c.n_swa, &src, c.src_off, c.head_dim,
            );
        }
        let f = folded_mirror(B, HEAD_DIM, N_SWA, 0, &src_off, &pos_idx);
        let mut naive = vec![0u16; 2 * N_SWA as usize * HEAD_DIM as usize];
        store_rows(
            &mut naive, &seq, f.seq_off, &pos, f.pos_idx0, f.n_swa, &src, f.src_off,
            f.head_dim, f.n_rows, &[0, 1, 2],
        );
        let slot = slot_row(1, pos[2], N_SWA);
        assert_ne!(
            &per_row[slot * HEAD_DIM as usize..(slot + 1) * HEAD_DIM as usize],
            &naive[slot * HEAD_DIM as usize..(slot + 1) * HEAD_DIM as usize],
            "the guard is the only thing keeping row 2's bytes"
        );
    }

    /// A run whose position indices skip a row: the fold would read the wrong
    /// position for every row after the gap, so the plan refuses and the naive
    /// fold is shown to write a different slot.
    #[test]
    fn a_skipped_position_index_is_refused_and_would_write_another_slot() {
        const HEAD_DIM: u32 = 4;
        const ROW_BYTES: usize = 16;
        const N_SWA: u32 = 128;
        const B: usize = 3;
        let src: Vec<f32> = (0..3 * HEAD_DIM as usize).map(|i| i as f32 + 0.5).collect();
        let src_off: Vec<usize> = vec![0, ROW_BYTES, 2 * ROW_BYTES];
        // Row 2's position entry is 3, not 2: the fold would read pos[2].
        let pos_idx: Vec<u32> = vec![0, 1, 3];
        let pos: Vec<u32> = vec![10, 11, 12, 13];
        let seq: Vec<u32> = vec![1; 4];
        assert_eq!(
            plan_mirror_rows(true, false, true, B, HEAD_DIM, N_SWA, 0, seq.len(), &src_off, &pos_idx),
            MirrorRows::PerRow(MirrorWhy::PosIndexNotConsecutive)
        );
        let f = folded_mirror(B, HEAD_DIM, N_SWA, 0, &src_off, &pos_idx);
        let mut naive = vec![0u16; 2 * N_SWA as usize * HEAD_DIM as usize];
        store_rows(
            &mut naive, &seq, f.seq_off, &pos, f.pos_idx0, f.n_swa, &src, f.src_off,
            f.head_dim, f.n_rows, &[0, 1, 2],
        );
        let wanted = slot_row(1, pos[3], N_SWA);
        let written = slot_row(1, pos[2], N_SWA);
        assert_ne!(wanted, written, "the two schedules disagree on row 2's slot");
        assert!(
            naive[wanted * HEAD_DIM as usize..(wanted + 1) * HEAD_DIM as usize]
                .iter()
                .all(|&v| v == 0),
            "the naive fold never writes row 2's slot"
        );
        assert!(
            naive[written * HEAD_DIM as usize..(written + 1) * HEAD_DIM as usize]
                .iter()
                .any(|&v| v != 0),
            "it writes the neighbour's slot instead"
        );
    }

    /// The window boundary in miniature (n_swa = 4, b = 5: rows 0 and 4 collide on
    /// one ring slot). (a) With chunking disarmed the plan names the round-two
    /// refusal, and the simulation shows why that refusal exists: the two legal
    /// block orders of ONE launch leave different bytes. (b) With chunking armed the
    /// same run is two chunks (4 + 1) issued in row order and the result is
    /// byte-identical to the shipped loop, the colliding slot included (the later
    /// chunk owns it, exactly as the later launch does).
    #[test]
    fn a_run_longer_than_the_window_is_chunked_or_refused_by_name() {
        const HEAD_DIM: u32 = 2;
        const N_SWA: u32 = 4;
        const B: usize = 5;
        let src: Vec<f32> = (0..B * HEAD_DIM as usize).map(|i| i as f32 + 0.5).collect();
        let src_off: Vec<usize> = (0..B).map(|i| i * HEAD_DIM as usize * 4).collect();
        let pos_idx: Vec<u32> = (0..B).map(|i| i as u32).collect();
        // Consecutive positions wrapping a 4-slot ring: rows 0 and 4 collide.
        let pos: Vec<u32> = (0..B as u32).map(|i| 100 + i).collect();
        let seq: Vec<u32> = vec![1; B];

        // The per-row loop's order is the launch order: row 4 wins the slot.
        let mut per_row = vec![0u16; 2 * N_SWA as usize * HEAD_DIM as usize];
        for c in per_row_mirror(B, HEAD_DIM, 1, N_SWA, &src_off, &pos_idx) {
            store_one(
                &mut per_row, c.seq, &pos, c.pos_idx, c.n_swa, &src, c.src_off, c.head_dim,
            );
        }

        // (a) chunking disarmed: the round-two guard, named, with the one-launch
        // nondeterminism that motivates it.
        assert_eq!(
            plan_mirror_rows(
                true, false, false, B, HEAD_DIM, N_SWA, 0, seq.len(), &src_off, &pos_idx
            ),
            MirrorRows::PerRow(MirrorWhy::WindowExceeded),
            "with the row-agnostic path disarmed a run past the window must fall back"
        );
        let f = folded_mirror(B, HEAD_DIM, N_SWA, 0, &src_off, &pos_idx);
        let mut forward = vec![0u16; per_row.len()];
        store_rows(
            &mut forward, &seq, f.seq_off, &pos, f.pos_idx0, f.n_swa, &src, f.src_off,
            f.head_dim, f.n_rows, &[0, 1, 2, 3, 4],
        );
        let mut reverse = vec![0u16; per_row.len()];
        store_rows(
            &mut reverse, &seq, f.seq_off, &pos, f.pos_idx0, f.n_swa, &src, f.src_off,
            f.head_dim, f.n_rows, &[4, 3, 2, 1, 0],
        );
        let slot = slot_row(1, pos[0], N_SWA);
        let lo = slot * HEAD_DIM as usize;
        let hi = lo + HEAD_DIM as usize;
        assert_eq!(&per_row[lo..hi], &forward[lo..hi], "row order keeps the later row");
        assert_ne!(
            &forward[lo..hi],
            &reverse[lo..hi],
            "reverse block order keeps the earlier row: one launch is not well defined"
        );

        // (b) chunking armed: two launches, then the same bytes as the loop.
        let chunks = match plan_mirror_rows(
            true, false, true, B, HEAD_DIM, N_SWA, 0, seq.len(), &src_off, &pos_idx,
        ) {
            MirrorRows::Chunked(c) => c,
            other => panic!("a 5-row run on a 4-slot ring must chunk, got {other:?}"),
        };
        assert_eq!(chunks.chunk_rows, N_SWA, "the chunk width is the ring window");
        assert_eq!(chunks.n_chunks(), 2, "5 rows at 4 per launch is two launches");
        assert_eq!(chunks.chunk(0).n_rows, 4);
        assert_eq!(chunks.chunk(1).n_rows, 1);
        // Every launch's blocks are simulated in REVERSE order: the chunked schedule
        // must not depend on the block order inside a launch.
        let mut chunked = vec![0u16; per_row.len()];
        for f in chunks.chunks() {
            let order: Vec<usize> = (0..f.n_rows as usize).rev().collect();
            store_rows(
                &mut chunked, &seq, f.seq_off, &pos, f.pos_idx0, f.n_swa, &src, f.src_off,
                f.head_dim, f.n_rows, &order,
            );
        }
        assert_eq!(chunked, per_row, "the chunked fold must be the shipped loop's bytes");
    }

    /// The capture refusal: a recorded region must not read the arm latch, so
    /// request answers (false, true) without consulting the switch, and the plan
    /// names the refusal before it looks at any offset.
    #[test]
    fn the_capture_refusal_is_named_and_never_reads_the_switch() {
        assert!(!ig_kernels::ep_capture_guard::armed());
        ig_kernels::ep_capture_guard::arm();
        let (requested, capture) = request();
        assert!(!requested, "a capture in flight never folds");
        assert!(capture, "the call site must see that a capture is in flight");
        let src_off = vec![0usize, 16];
        let pos_idx = vec![0u32, 1];
        assert_eq!(
            plan_mirror_rows(requested, capture, true, 2, 4, 128, 0, 8, &src_off, &pos_idx),
            MirrorRows::PerRow(MirrorWhy::InsideCapture),
            "a perfectly contiguous run inside a capture must still refuse"
        );
        ig_kernels::ep_capture_guard::disarm();
        assert!(!ig_kernels::ep_capture_guard::armed());
    }

    /// The disarmed path: a run with perfectly contiguous rows still answers
    /// NotRequested and never reaches the fold, which is the proof that the
    /// shipped per-row loop is what runs when the switch is off.
    #[test]
    fn the_disarmed_path_never_folds() {
        let src_off: Vec<usize> = (0..4).map(|i| i * 16).collect();
        let pos_idx: Vec<u32> = (0..4).collect();
        assert_eq!(
            plan_mirror_rows(false, false, true, 4, 4, 128, 0, 8, &src_off, &pos_idx),
            MirrorRows::PerRow(MirrorWhy::NotRequested)
        );
        // Also for a one-row run (the decode-shaped degenerate case).
        assert_eq!(
            plan_mirror_rows(false, false, true, 1, 4, 128, 0, 8, &src_off[..1], &pos_idx[..1]),
            MirrorRows::PerRow(MirrorWhy::NotRequested)
        );
    }

    /// Every other precondition is refused by name and never folded, so an
    /// uncovered shape keeps the shipped bytes instead of failing the run.
    #[test]
    fn guard_refuses_every_precondition_it_cannot_fold() {
        let src_off: Vec<usize> = (0..3).map(|i| i * 16).collect();
        let pos_idx: Vec<u32> = (0..3).collect();
        // No rows: the per-row loop issues nothing either.
        assert_eq!(
            plan_mirror_rows(true, false, true, 0, 4, 128, 0, 8, &src_off, &pos_idx),
            MirrorRows::PerRow(MirrorWhy::Empty)
        );
        // Zero-width rows.
        assert_eq!(
            plan_mirror_rows(true, false, true, 3, 0, 128, 0, 8, &src_off, &pos_idx),
            MirrorRows::PerRow(MirrorWhy::ElementLayout)
        );
        // The entry's head_dim bound.
        assert_eq!(
            plan_mirror_rows(true, false, true, 3, 513, 128, 0, 8, &src_off, &pos_idx),
            MirrorRows::PerRow(MirrorWhy::ElementLayout)
        );
        // A zero ring window (the entry refuses n_swa == 0).
        assert_eq!(
            plan_mirror_rows(true, false, true, 3, 4, 0, 0, 8, &src_off, &pos_idx),
            MirrorRows::PerRow(MirrorWhy::ElementLayout)
        );
        // Short offset vectors are the caller's bug; the shipped loop is what runs.
        assert_eq!(
            plan_mirror_rows(true, false, true, 3, 4, 128, 0, 8, &src_off[..2], &pos_idx),
            MirrorRows::PerRow(MirrorWhy::ShortRows)
        );
        assert_eq!(
            plan_mirror_rows(true, false, true, 3, 4, 128, 0, 8, &src_off, &pos_idx[..1]),
            MirrorRows::PerRow(MirrorWhy::ShortRows)
        );
        // The device seq array must hold the whole run.
        assert_eq!(
            plan_mirror_rows(true, false, true, 3, 4, 128, 2, 4, &src_off, &pos_idx),
            MirrorRows::PerRow(MirrorWhy::SeqShort)
        );
        // The three descriptors must name the same first row: seq_off = 2 with a
        // source base built from row 0.
        assert_eq!(
            plan_mirror_rows(true, false, true, 3, 4, 128, 2, 8, &src_off, &[2, 3, 4]),
            MirrorRows::PerRow(MirrorWhy::RowBaseMismatch)
        );
        // pos_idx0 must be seq_off even when the source base agrees.
        assert_eq!(
            plan_mirror_rows(true, false, true, 3, 4, 128, 0, 8, &src_off, &[1, 2, 3]),
            MirrorRows::PerRow(MirrorWhy::RowBaseMismatch)
        );
        // pos_idx0 + b must fit the kernel's u32 index.
        let seq_off = u32::MAX as usize - 1;
        let row_bytes = 16usize;
        let wide_src = vec![seq_off * row_bytes, seq_off * row_bytes + row_bytes];
        let wide_pos = vec![u32::MAX - 1, u32::MAX];
        assert_eq!(
            plan_mirror_rows(
                true, false, true, 2, 4, 128, seq_off, 1usize << 40, &wide_src, &wide_pos
            ),
            MirrorRows::PerRow(MirrorWhy::TooWide)
        );
    }

    /// The single-row case is the fold's degenerate case and must be the very same
    /// store the per-row loop makes there (one row, the same offsets), so b = 1
    /// cannot regress.
    #[test]
    fn one_row_folds_into_the_store_the_loop_already_made() {
        assert_eq!(
            plan_mirror_rows(true, false, true, 1, 4, 128, 0, 8, &[0], &[0]),
            MirrorRows::Folded(MirrorFold {
                src_off: 0,
                pos_idx0: 0,
                seq_off: 0,
                n_rows: 1,
                head_dim: 4,
                n_swa: 128,
            })
        );
        // A run that starts at row 7: the fold's bases are row 7's, which is what
        // the loop's single call passed as (src_off, pos_idx).
        assert_eq!(
            plan_mirror_rows(true, false, true, 1, 4, 128, 7, 8, &[7 * 16], &[7]),
            MirrorRows::Folded(MirrorFold {
                src_off: 112,
                pos_idx0: 7,
                seq_off: 7,
                n_rows: 1,
                head_dim: 4,
                n_swa: 128,
            })
        );
        let call = per_row_mirror(1, 4, 3, 128, &[112], &[7]).next().unwrap();
        assert_eq!(call.src_off, 112);
        assert_eq!(call.pos_idx, 7);
    }

    /// The engine's loop is src_off = li * hd4, pos_idx = li: the shared schedule
    /// must produce exactly those pairs, so the guard checks the numbers the hot
    /// path actually passes.
    #[test]
    fn per_row_mirror_is_the_engines_loop_expressions() {
        const HD4: usize = 512 * 4;
        let r0 = 11usize;
        let r1 = 15usize;
        let src_off: Vec<usize> = (r0..r1).map(|li| li * HD4).collect();
        let pos_idx: Vec<u32> = (r0..r1).map(|li| li as u32).collect();
        let calls: Vec<MirrorRowCall> =
            per_row_mirror(r1 - r0, 512, 3, 128, &src_off, &pos_idx).collect();
        assert_eq!(calls.len(), 4);
        for (i, c) in calls.iter().enumerate() {
            assert_eq!(c.src_off, (r0 + i) * HD4);
            assert_eq!(c.pos_idx, (r0 + i) as u32);
            assert_eq!(c.seq, 3);
            assert_eq!(c.n_swa, 128);
        }
    }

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
            assert!(kv_mirror_rows_parse(off).unwrap().is_none(), "{off:?} must be off");
        }
        for armed in [Some("1"), Some(" 1 "), Some("true"), Some("True"), Some("TRUE")] {
            assert!(
                kv_mirror_rows_parse(armed).unwrap().is_some(),
                "{armed:?} must arm the switch"
            );
        }
        for bad in ["2", "on", "yes", "01", "rows", "trueish", "-1"] {
            let e = kv_mirror_rows_parse(Some(bad)).unwrap_err();
            assert!(e.contains(KV_MIRROR_ROWS_REFUSED), "{bad}: {e}");
            assert!(e.contains(KV_MIRROR_ROWS_SWITCH), "{bad}: {e}");
        }
    }

    /// The reason tokens are the lease's grep targets: they must stay stable and
    /// unique, and no two preconditions may share one.
    #[test]
    fn reason_tokens_are_stable_and_unique() {
        // The latch's index order is this array's order: a new refusal is APPENDED,
        // never inserted, so the census a lease reads keeps its meaning.
        let all = MIRROR_WHY_ALL;
        assert_eq!(all.len(), 11, "append a new refusal here, never insert one");
        let mut seen: Vec<&'static str> = Vec::new();
        for w in all {
            let t = w.token();
            assert!(!t.is_empty());
            assert!(t.chars().all(|c| c.is_ascii_lowercase() || c == '_'), "{t}");
            assert!(!seen.contains(&t), "duplicate token {t}");
            seen.push(t);
        }
        assert_eq!(MirrorWhy::InsideCapture.token(), "inside_capture");
        assert_eq!(MirrorWhy::SourceNotContiguous.token(), "source_not_contiguous");
        assert_eq!(
            MirrorWhy::PosIndexNotConsecutive.token(),
            "pos_index_not_consecutive"
        );
    }
}
