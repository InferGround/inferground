//! Varlen prefill (`[scheduler] varlen_prefill`, `IG_PRO_VARLEN_PREFILL=1`, on by
//! default; needs `paged_compressor_state`): a rank's prefill spans of one step run as a
//! single packed row block, the way SGLang runs an extend batch. The spans' rows are
//! concatenated in plan order and padded once, at the end, to the smallest row bucket
//! that covers them. The per-row and per-span metadata (`cu_seqlens`, positions, each
//! row's span, each span's slot, start and real length) is built here once per step
//! and uploaded as one blob, so the layer loop needs no per-span host work.
//!
//! The official one-request M8192 prefill keeps its own path; [`VarlenLayout::new`]
//! refuses that shape so a caller cannot route it here by accident.

// The layer loop takes these over in the following changes.
#![allow(dead_code)]

use crate::pro_schedule::{SequenceSpan, MAX_PLANNER_SLOTS_PER_OWNER};
use std::ops::Range;

/// Row buckets of the packed block: the dense operators' AOT shapes.
pub(crate) const VARLEN_ROWS: [usize; 9] = [8, 64, 128, 256, 512, 1024, 2048, 4096, 8192];

/// Largest packed block (the M8192 arena's rows).
pub(crate) const VARLEN_MAX_ROWS: usize = 8192;

/// Whether the switch is on (installed serving table first, then the environment).
pub(crate) fn varlen_prefill() -> bool {
    crate::pro_host::settings::on("IG_PRO_VARLEN_PREFILL")
}

/// Rows a varlen block may have until the dense operators' 2048 / 4096 / 8192
/// row artifacts are in.
pub(crate) const VARLEN_ADMITTED_ROWS: usize = crate::pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS;

/// Varlen 2048 (`[scheduler] variable_prefill_rows = 2048`, `IG_PRO_VARIABLE_PREFILL_ROWS=2048`):
/// a rank's block of whole spans takes up to 2048 rows a step. The operators that admit at
/// most the 1024-row block (the FP8 activation quantization and DeepGEMM projections, WoA,
/// the output RoPE, the mHC pre plan, the routing) run over the block in 1024-row pieces
/// ([`varlen_pieces`]), each piece the same launch a 1024-row block runs; the row-tiled
/// ones (FlashMLA, the C4 score and combine, the norms, the mHC post) take the block whole.
pub(crate) const BIG_VARLEN_ROWS: usize = crate::pro_schedule::BIG_VARLEN_PREFILL_ROWS;

/// Long prefill blocks (`IG_PRO_LONG_PREFILL_8192`): the long instance's varlen block of an owner
/// step that prefills a long request past the short context takes up to 8192 rows (the 4096 /
/// 8192 buckets). It runs exactly as the 2048-row block does: the operators that admit at most
/// the 1024-row block over its 1024-row pieces, the row-tiled ones over the whole block.
pub(crate) const LONG_VARLEN_ROWS: usize = crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS;

/// Rows of one piece of a block above [`VARLEN_ADMITTED_ROWS`] rows.
pub(crate) const VARLEN_PIECE_ROWS: usize = VARLEN_ADMITTED_ROWS;

/// Whether `rows` is a varlen bucket above the 1024-row block: 2048 (varlen 2048), or 4096 /
/// 8192 (long prefill blocks). Each is whole 1024-row pieces.
pub(crate) const fn big_varlen_rows(rows: usize) -> bool {
    matches!(rows, BIG_VARLEN_ROWS | 4096 | LONG_VARLEN_ROWS)
}

/// The row pieces a varlen block's 1024-row operators run over, in order and tiling
/// `0..rows`: the block itself up to 1024 rows, a 2048 / 4096 / 8192-row block as 2 / 4 / 8
/// 1024-row pieces. `None` for an empty block or one no piece split covers (a varlen block above
/// 1024 rows is one of those buckets).
pub(crate) fn varlen_pieces(rows: usize) -> Option<Vec<Range<usize>>> {
    match rows {
        0 => None,
        rows if rows <= VARLEN_PIECE_ROWS => Some(vec![0..rows]),
        rows if big_varlen_rows(rows) => {
            Some((0..rows).step_by(VARLEN_PIECE_ROWS).map(|start| start..start + VARLEN_PIECE_ROWS).collect())
        }
        _ => None,
    }
}

/// [`varlen_pieces`] of a block above 1024 rows (the callers' big-block branch), as an error
/// for any other row count.
pub(crate) fn big_varlen_pieces(rows: usize) -> crate::real::Result<Vec<Range<usize>>> {
    varlen_pieces(rows).filter(|_| rows > VARLEN_PIECE_ROWS)
        .ok_or_else(|| format!("Pro varlen block of {rows} rows has no 1024-row pieces").into())
}

/// The largest varlen block of this process: 1024 rows, 2048 once the variable prefill
/// workspace takes 2048 rows, or 8192 when the long instance's workspace takes the long prefill
/// blocks ([`set_block_capacity`]). It sizes the step metadata that stays resident or sits in
/// fixed device buffers (cache writer rows, fused C4 K plan, C4 device score and combine), so the
/// 1024- and 2048-row configurations keep their layouts byte for byte; the short instance's own
/// workspace still bounds its blocks at its query rows.
static BLOCK_CAPACITY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(VARLEN_ADMITTED_ROWS);

pub(crate) fn block_capacity() -> usize {
    BLOCK_CAPACITY.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set once at startup by the 2048-row variable prefill workspace (8192 with the long prefill
/// blocks), before any resident slot or C4 device buffer is sized (the worker reserves them next).
pub(crate) fn set_block_capacity(rows: usize) -> Result<(), String> {
    if !matches!(rows, VARLEN_ADMITTED_ROWS | BIG_VARLEN_ROWS | LONG_VARLEN_ROWS) {
        return Err(format!("Pro varlen block capacity {rows}: expected {VARLEN_ADMITTED_ROWS}, {BIG_VARLEN_ROWS} \
                            or {LONG_VARLEN_ROWS}"));
    }
    if RESIDENT.with(|cell| !cell.borrow().is_empty()) {
        return Err("Pro varlen block capacity changes after the resident metadata was sized".into());
    }
    BLOCK_CAPACITY.store(rows, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// The startup rules: varlen prefill reads and writes the compressors' paged
/// state, and the planner's variable rows per owner step (`variable_rows`) fit
/// the admitted block (1024 rows, or the 2048-row block, which only varlen prefill
/// runs), so no planned step can reach the runtime refusal.
pub(crate) fn check_varlen_switches(varlen: bool, paged_compressor_state: bool, variable_rows: usize) -> Result<(), String> {
    if varlen && !paged_compressor_state {
        return Err("IG_PRO_VARLEN_PREFILL (varlen_prefill) needs IG_PRO_PAGED_COMPRESSOR_STATE \
                    (paged_compressor_state)".into());
    }
    if variable_rows == BIG_VARLEN_ROWS && !varlen {
        return Err(format!("IG_PRO_VARIABLE_PREFILL_ROWS={BIG_VARLEN_ROWS} (variable_prefill_rows) needs \
                            IG_PRO_VARLEN_PREFILL (varlen_prefill)"));
    }
    if varlen && variable_rows > VARLEN_ADMITTED_ROWS && variable_rows != BIG_VARLEN_ROWS {
        return Err(format!("IG_PRO_VARLEN_PREFILL (varlen_prefill) admits at most {VARLEN_ADMITTED_ROWS} \
                            (or {BIG_VARLEN_ROWS}) variable rows per step, not {variable_rows}"));
    }
    Ok(())
}

/// The smallest bucket covering `rows` (1..=8192).
pub(crate) fn varlen_bucket(rows: usize) -> Option<usize> {
    (rows > 0).then(|| VARLEN_ROWS.into_iter().find(|&bucket| bucket >= rows)).flatten()
}

/// The mHC plans of the varlen row buckets (SGLang's split-K prenorm and fused
/// pre + norm per bucket) and each layer's learned attention / FFN norm, as the
/// official M8192 plan binds them. A block whose rows have no plan keeps the
/// generic HC operators.
pub(crate) struct VarlenMhc {
    plans: Vec<crate::real::pro_mhc_m8192::ProMhcM8192>,
    /// Per layer: [attention norm, FFN norm] (BF16, 7168).
    norms: Vec<[ig_kernels::DeviceBuf; 2]>,
}

impl VarlenMhc {
    pub(crate) fn new(
        plans: Vec<crate::real::pro_mhc_m8192::ProMhcM8192>, norms: Vec<[ig_kernels::DeviceBuf; 2]>,
    ) -> Result<Self, String> {
        let mut rows: Vec<usize> = plans.iter().map(|plan| plan.rows()).collect();
        rows.sort_unstable();
        rows.dedup();
        if rows.len() != plans.len() || norms.is_empty() {
            return Err("Pro varlen mHC needs one plan per row bucket and the layers' norms".into());
        }
        Ok(Self { plans, norms })
    }

    /// The plan for a block of `rows` rows and layer `layer`'s norm for `ffn` (else
    /// attention), if the block's rows have a plan.
    pub(crate) fn plan(
        &mut self, rows: usize, layer: usize, ffn: bool,
    ) -> Option<(&mut crate::real::pro_mhc_m8192::ProMhcM8192, &ig_kernels::DeviceBuf)> {
        let norm = &self.norms.get(layer)?[usize::from(ffn)];
        let plan = self.plans.iter_mut().find(|plan| plan.rows() == rows)?;
        Some((plan, norm))
    }
}

std::thread_local! {
    /// The rank worker's varlen mHC plans: the bridge binds each plan to its
    /// opening thread and the rank's per-thread stream, so they live with the thread.
    static VARLEN_MHC: std::cell::RefCell<Option<VarlenMhc>> = const { std::cell::RefCell::new(None) };
}

/// Install this rank thread's varlen mHC plans (once, at startup).
pub(crate) fn install_varlen_mhc(mhc: VarlenMhc) -> Result<(), String> {
    VARLEN_MHC.with(|cell| {
        let mut cell = cell.borrow_mut();
        if cell.is_some() {
            return Err("Pro varlen mHC plans are already installed".to_string());
        }
        *cell = Some(mhc);
        Ok(())
    })
}

/// The varlen mHC pre of a packed block (`residual`: rows x 4 x 7168 BF16) of
/// layer `layer`'s attention or FFN: SGLang's split-K prenorm, then the fused
/// HC pre and learned norm. Returns (normed hidden, post gates, comb gates), or
/// `None` when the switch is off or the block's rows have no plan (the caller
/// keeps the generic HC operators). Queued under `DS_PRO_R3_PREFILL_NO_DRAIN=1`, drained otherwise.
///
/// Varlen 2048: a 2048-row block runs the 1024-row bucket's plan over each 1024-row piece
/// (rows are independent: the split-K prenorm splits each row's own reduction), so each
/// row's gates and normed hidden row are the ones a 1024-row block computes.
pub(crate) fn varlen_mhc_pre(
    hc: &crate::real::ProHcContext, residual: &crate::real::ProBf16Activation, layer: usize, ffn: bool,
) -> Option<crate::real::Result<(crate::real::ProBf16Activation, ig_kernels::DeviceBuf, ig_kernels::DeviceBuf)>> {
    if !varlen_prefill() {
        return None;
    }
    let pieces = varlen_pieces(residual.rows)?;
    VARLEN_MHC.with(|cell| {
        let mut cell = cell.borrow_mut();
        let (plan, norm) = cell.as_mut()?.plan(pieces[0].len(), layer, ffn)?;
        Some((|| {
            let rows = residual.rows;
            residual.owner.budget((rows * ((4 + 16) * 4 + 7168 * 2)) as u64)?;
            let mut post = ig_kernels::DeviceBuf::alloc(rows * 4 * 4)?;
            let mut comb = ig_kernels::DeviceBuf::alloc(rows * 16 * 4)?;
            let mut hidden = crate::real::ProBf16Activation {
                data: ig_kernels::DeviceBuf::alloc(rows * 7168 * 2)?, rows, cols: 7168, owner: residual.owner.child(),
            };
            let queued = if pieces.len() == 1 {
                let destinations = crate::real::pro_mhc_m8192::Destinations { post: &mut post, comb: &mut comb, hidden: &mut hidden };
                // SAFETY: the outputs go to the caller and the residual and weights outlive the
                // step; every later use is on this per-thread stream, after the queued pre.
                unsafe { plan.pre(&crate::real::pro_mhc_m8192::Weights::bind(hc, norm), residual, destinations) }
            } else {
                pieces.iter().try_for_each(|piece| -> crate::real::Result<()> {
                    let input = residual.row_view(piece.clone())?;
                    let mut piece_post = row_bytes_view(&post, piece, 4 * 4);
                    let mut piece_comb = row_bytes_view(&comb, piece, 16 * 4);
                    let mut piece_hidden = hidden.row_view(piece.clone())?;
                    let destinations = crate::real::pro_mhc_m8192::Destinations {
                        post: &mut piece_post, comb: &mut piece_comb, hidden: &mut piece_hidden,
                    };
                    // SAFETY: as above; each piece's views lie inside the caller's residual and
                    // the outputs allocated here, and the pieces queue in order on this stream
                    // (the plan's split-K workspace is rewritten only behind the previous piece).
                    unsafe { plan.pre(&crate::real::pro_mhc_m8192::Weights::bind(hc, norm), &input, destinations) }
                })
            };
            // As the M8192 plan's mHC pre (R3 9.33, `DS_PRO_R3_PREFILL_NO_DRAIN=1`): the pre
            // stays queued behind the layer; it drains without that switch or after a failure.
            if !crate::real::pro_ops::prefill_no_drain() || queued.is_err() {
                ig_kernels::sync_per_thread()?;
            }
            queued?;
            Ok((hidden, post, comb))
        })())
    })
}

/// A non-owning view of rows `rows` of a buffer of `row_bytes`-byte rows (the caller keeps
/// the buffer alive and the range inside it).
pub(crate) fn row_bytes_view(buffer: &ig_kernels::DeviceBuf, rows: &Range<usize>, row_bytes: usize) -> ig_kernels::DeviceBuf {
    debug_assert!(rows.end * row_bytes <= buffer.bytes());
    ig_kernels::DeviceBuf::from_dev_ptr(buffer.ptr_at(rows.start * row_bytes).cast_mut(), rows.len() * row_bytes)
}

// Item H2a: inside a varlen prefill step's layer loop (`QueuedLayers`, entered by the
// step under its relaxed scope), the drains that only keep the owners of queued work
// alive stay queued, as SGLang queues its extend layers. Each owner they guarded is a
// block of the step's stream-ordered device pool (dropped mid-step it goes back to the
// cache and only later work on this per-thread stream reuses it), a block from outside
// the pool (its `cudaFree` waits for the device), or a persistent step buffer whose next
// writer is queued behind its readers on this stream; none is pinned host memory, and
// neither the host nor another stream reads one inside the step. Drains that guard a
// host read or a cross-stream / cross-rank reader are not routed here.
thread_local! {
    static QUEUED_LAYERS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Marks this thread's varlen prefill layer loop for [`layer_drain`] while alive.
pub(crate) struct QueuedLayers {
    // Thread-local depth: the marker stays on its thread.
    _thread: std::marker::PhantomData<*const ()>,
}

impl QueuedLayers {
    pub(crate) fn enter() -> Self {
        QUEUED_LAYERS.with(|depth| depth.set(depth.get() + 1));
        Self { _thread: std::marker::PhantomData }
    }
}

impl Drop for QueuedLayers {
    fn drop(&mut self) {
        QUEUED_LAYERS.with(|depth| depth.set(depth.get() - 1));
    }
}

/// Whether a varlen prefill step queues its layer loop: `DS_PRO_R3_PREFILL_NO_DRAIN=1`
/// (always on in the release) with varlen prefill, unless `IG_PRO_VARLEN_QUEUED_LAYERS=0`
/// (same-binary A/B and diagnosis: every drain back).
pub(crate) fn queued_layers_requested() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| std::env::var("IG_PRO_VARLEN_QUEUED_LAYERS").as_deref() == Ok("0"));
    queued_layers_wanted(crate::real::pro_ops::prefill_no_drain(), varlen_prefill(), off)
}

fn queued_layers_wanted(no_drain: bool, varlen: bool, switch_off: bool) -> bool {
    no_drain && varlen && !switch_off
}

/// The step rule for [`QueuedLayers`]: a rank-local prefill step whose layers all take the
/// packed varlen path (packed pages, the BF16 sparse prefill workspace, MegaMoE), under
/// the step's relaxed scope, and `requested` ([`queued_layers_requested`]). The official
/// M8192 full prefill and the decode / B32 / verify layer paths never queue here.
pub(crate) fn queues_layers(
    relaxed_scope: bool, local_prefill: bool, full_prefill: bool, b32_or_verify: bool, packed_varlen: bool,
    requested: bool,
) -> bool {
    relaxed_scope && local_prefill && !full_prefill && !b32_or_verify && packed_varlen && requested
}

/// A drain is skipped only inside a queued layer loop, under a relaxed scope, after a
/// complete enqueue.
fn layer_drain_skipped(queued: bool, relaxed: bool, enqueue_failed: bool) -> bool {
    queued && relaxed && !enqueue_failed
}

/// The drain after a layer-loop enqueue whose only job was to keep its owners alive
/// (H2a): skipped inside a [`QueuedLayers`] loop under a relaxed scope
/// (`device_pool::relaxed`); a drain everywhere else (decode, mixed and B32 steps,
/// tests, `IG_PRO_PREFILL_RELAXED=0`), and always after a failed or partial enqueue,
/// before its owners can drop. Launch statuses still come back from each enqueue; an
/// asynchronous fault surfaces at the layer's remaining drains (the validation flag
/// reads, the MegaMoE boundary) or at the scope's final drain (`RelaxedScope::finish`),
/// before the step's results are read.
#[track_caller]
pub(crate) fn layer_drain(enqueue_failed: bool) -> ig_kernels::Result {
    let queued = QUEUED_LAYERS.with(|depth| depth.get() > 0);
    if layer_drain_skipped(queued, ig_kernels::device_pool::is_relaxed(), enqueue_failed) {
        return Ok(());
    }
    ig_kernels::sync_per_thread()
}

/// The switch for the drains still left inside a queued varlen layer: the routing kernel's
/// invalid-input flag read, the MegaMoE boundary and the multi-span row join. They guard only
/// owners of queued work and that flag. With `IG_PRO_VARLEN_LAYER_NO_SYNC=1` (off when unset;
/// `inferground serve` sets it from `[scheduler] varlen_layer_no_sync`, on by default)
/// they follow the [`layer_drain`] rule too: the boundary and the join go through
/// [`layer_drain`], and the routing flag moves to the relaxed scope's deferred flags, which
/// `RelaxedScope::finish` checks once before the step's results are read. The kernels and
/// their order on the stream do not change; only the host stops waiting for the device.
pub(crate) fn layer_no_sync_requested() -> ig_kernels::Result<bool> {
    static SWITCH: std::sync::OnceLock<Result<bool, &'static str>> = std::sync::OnceLock::new();
    let parsed = SWITCH.get_or_init(|| {
        let parsed = parse_layer_no_sync(std::env::var("IG_PRO_VARLEN_LAYER_NO_SYNC").ok().as_deref());
        if parsed == Ok(true) {
            // One line per process, so a run can confirm the switch reached every worker.
            eprintln!("PRO_VARLEN_LAYER_NO_SYNC on");
        }
        parsed
    });
    parsed.map_err(ig_kernels::Error)
}

fn parse_layer_no_sync(value: Option<&str>) -> Result<bool, &'static str> {
    match value {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(_) => Err("IG_PRO_VARLEN_LAYER_NO_SYNC must be 0 or 1"),
    }
}

/// Whether this enqueue may leave its routing flag to the scope's final check: the switch is
/// on, and the layer runs inside a [`QueuedLayers`] loop under a relaxed scope.
pub(crate) fn routing_flag_deferred() -> ig_kernels::Result<bool> {
    let queued = QUEUED_LAYERS.with(|depth| depth.get() > 0);
    Ok(layer_no_sync_requested()? && queued && ig_kernels::device_pool::is_relaxed())
}

/// The drain at a layer's MegaMoE boundary or after its multi-span row join: [`layer_drain`]
/// under the switch, the unconditional drain otherwise.
#[track_caller]
pub(crate) fn boundary_drain(enqueue_failed: bool) -> ig_kernels::Result {
    match layer_no_sync_requested() {
        Ok(true) => layer_drain(enqueue_failed),
        Ok(false) => ig_kernels::sync_per_thread(),
        Err(error) => {
            // The queued work still owns its buffers: drain before reporting the bad switch.
            let _ = ig_kernels::sync_per_thread();
            Err(error)
        }
    }
}

/// Why a step's spans do not form a varlen block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum VarlenRefusal {
    NoSpans,
    /// More spans than the planner puts on one owner per step
    /// (`MAX_PLANNER_SLOTS_PER_OWNER`).
    TooManySpans(usize),
    /// Span `index` does not start where the previous one ended.
    Gap(usize),
    /// Span `index` has no rows, no real rows, or more real rows than rows.
    Extent(usize),
    /// Span `index` reuses an earlier span's slot.
    SlotReused(usize),
    TooManyRows(usize),
    /// The official one-request M8192 prefill (its own path).
    Official,
}

impl std::fmt::Display for VarlenRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSpans => write!(f, "varlen prefill has no spans"),
            Self::TooManySpans(n) => write!(f, "varlen prefill has {n} spans (at most {MAX_PLANNER_SLOTS_PER_OWNER})"),
            Self::Gap(i) => write!(f, "varlen prefill span {i} does not continue the previous span's rows"),
            Self::Extent(i) => write!(f, "varlen prefill span {i} has an empty or inconsistent extent"),
            Self::SlotReused(i) => write!(f, "varlen prefill span {i} reuses a slot"),
            Self::TooManyRows(n) => write!(f, "varlen prefill has {n} rows (at most {VARLEN_MAX_ROWS})"),
            Self::Official => write!(f, "the one-request 8192-row prefill keeps the official path"),
        }
    }
}

/// One span's rows in the packed block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VarlenSpan {
    /// First packed row (the span's first row in the plan's flat token array).
    pub(crate) offset: usize,
    /// Rows, the planner's padding included.
    pub(crate) width: usize,
    /// The span's first position.
    pub(crate) start: usize,
    /// Real (prompt) rows; the rest pad.
    pub(crate) real: usize,
    /// The span's slot index on this owner.
    pub(crate) slot: usize,
    /// Whether the span samples (on its last real row).
    pub(crate) sample: bool,
}

impl VarlenSpan {
    /// Packed rows of the span's real rows.
    pub(crate) fn real_rows(&self) -> Range<usize> {
        self.offset..self.offset + self.real
    }

    /// Positions of the span's real rows.
    pub(crate) fn positions(&self) -> Range<usize> {
        self.start..self.start + self.real
    }
}

/// A rank's prefill spans of one step as one packed row block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VarlenLayout {
    rows: usize,
    spans: Vec<VarlenSpan>,
}

impl VarlenLayout {
    /// From the step's spans, in plan order. They must tile the flat token rows from
    /// row 0, each with 1..=width real rows, on distinct slots, within 8192 rows.
    pub(crate) fn new(spans: &[SequenceSpan]) -> Result<Self, VarlenRefusal> {
        Self::from_parts(spans.iter().map(|span| (span.tokens.clone(), span.positions.clone(), span.slot.index, span.sample)))
    }

    /// From each span's (flat token rows, positions, slot index, sample).
    pub(crate) fn from_parts(
        spans: impl IntoIterator<Item = (Range<usize>, Range<usize>, usize, bool)>,
    ) -> Result<Self, VarlenRefusal> {
        let mut next = 0;
        let mut out: Vec<VarlenSpan> = Vec::new();
        for (index, (tokens, positions, slot, sample)) in spans.into_iter().enumerate() {
            if index >= MAX_PLANNER_SLOTS_PER_OWNER {
                return Err(VarlenRefusal::TooManySpans(index + 1));
            }
            if tokens.start != next {
                return Err(VarlenRefusal::Gap(index));
            }
            let (width, real) = (tokens.len(), positions.len());
            if width == 0 || real == 0 || real > width {
                return Err(VarlenRefusal::Extent(index));
            }
            if out.iter().any(|span| span.slot == slot) {
                return Err(VarlenRefusal::SlotReused(index));
            }
            out.push(VarlenSpan { offset: next, width, start: positions.start, real, slot, sample });
            next = tokens.end;
        }
        if out.is_empty() {
            return Err(VarlenRefusal::NoSpans);
        }
        if let [span] = out.as_slice() {
            if span.start == 0 && span.real == VARLEN_MAX_ROWS && span.sample {
                return Err(VarlenRefusal::Official);
            }
        }
        let rows = varlen_bucket(next).ok_or(VarlenRefusal::TooManyRows(next))?;
        Ok(Self { rows, spans: out })
    }

    /// Packed rows (the bucket).
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// The spans' rows (planner padding included, the bucket's tail excluded).
    pub(crate) fn total(&self) -> usize {
        self.spans.last().map_or(0, |span| span.offset + span.width)
    }

    pub(crate) fn spans(&self) -> &[VarlenSpan] {
        &self.spans
    }

    /// Each span's first packed row, then the spans' total (`spans + 1` entries).
    pub(crate) fn cu_seqlens(&self) -> Vec<i32> {
        std::iter::once(0).chain(self.spans.iter().map(|span| (span.offset + span.width) as i32)).collect()
    }

    /// Each packed row's position: a span's rows continue from its start (its padding
    /// rows too, as the span alone runs them); the bucket's tail rows take position 0.
    pub(crate) fn positions(&self) -> Vec<i32> {
        let mut positions = Vec::with_capacity(self.rows);
        for span in &self.spans {
            positions.extend((span.start..span.start + span.width).map(|p| p as i32));
        }
        positions.resize(self.rows, 0);
        positions
    }

    /// Each packed row's span index; -1 for the bucket's tail rows.
    pub(crate) fn row_spans(&self) -> Vec<i32> {
        let mut rows = Vec::with_capacity(self.rows);
        for (index, span) in self.spans.iter().enumerate() {
            rows.extend(std::iter::repeat_n(index as i32, span.width));
        }
        rows.resize(self.rows, -1);
        rows
    }

    /// Rows whose attention output enters the output projection as zero: each span's
    /// padding rows and the bucket's tail.
    pub(crate) fn zero_rows(&self) -> Vec<Range<usize>> {
        let total = self.total();
        self.spans.iter()
            .filter(|span| span.real < span.width)
            .map(|span| span.offset + span.real..span.offset + span.width)
            .chain((total < self.rows).then_some(total..self.rows))
            .collect()
    }

    /// (span index, packed row) of every sampling span's last real row, in span order.
    pub(crate) fn sample_rows(&self) -> Vec<(usize, usize)> {
        self.spans.iter().enumerate()
            .filter(|(_, span)| span.sample)
            .map(|(index, span)| (index, span.offset + span.real - 1))
            .collect()
    }

    /// The step's metadata as one upload (see [`VarlenMetadata`]).
    pub(crate) fn metadata(&self) -> VarlenMetadata {
        VarlenMetadata::new(self)
    }
}

/// The per-step varlen metadata in one little-endian i32 blob, uploaded once:
/// `cu_seqlens[spans + 1] | slots[spans] | starts[spans] | reals[spans] |
/// positions[rows] | row_spans[rows]`. Each section starts on a 16-byte boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VarlenMetadata {
    pub(crate) words: Vec<i32>,
    pub(crate) cu_seqlens: Range<usize>,
    pub(crate) slots: Range<usize>,
    pub(crate) starts: Range<usize>,
    pub(crate) reals: Range<usize>,
    pub(crate) positions: Range<usize>,
    pub(crate) row_spans: Range<usize>,
}

impl VarlenMetadata {
    fn new(layout: &VarlenLayout) -> Self {
        let mut words = Vec::new();
        let mut section = |values: Vec<i32>| {
            let start = words.len();
            words.extend(values);
            let end = words.len();
            words.resize(end.next_multiple_of(4), 0);
            start..end
        };
        let spans = layout.spans();
        let cu_seqlens = section(layout.cu_seqlens());
        let slots = section(spans.iter().map(|span| span.slot as i32).collect());
        let starts = section(spans.iter().map(|span| span.start as i32).collect());
        let reals = section(spans.iter().map(|span| span.real as i32).collect());
        let positions = section(layout.positions());
        let row_spans = section(layout.row_spans());
        Self { words, cu_seqlens, slots, starts, reals, positions, row_spans }
    }

    /// The blob's bytes.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    /// Byte offset of a section (for device views into the uploaded blob).
    pub(crate) fn byte_offset(section: &Range<usize>) -> usize {
        section.start * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real::pro_block_attention::PackedSpanLayout;

    fn layout(spans: &[(usize, usize, usize)]) -> Result<VarlenLayout, VarlenRefusal> {
        // (width, start, real); slots in order, every span samples.
        let mut next = 0;
        VarlenLayout::from_parts(spans.iter().enumerate().map(|(slot, &(width, start, real))| {
            let tokens = next..next + width;
            next += width;
            (tokens, start..start + real, slot, true)
        }))
    }

    #[test]
    fn buckets_take_the_smallest_cover_up_to_8192() {
        assert_eq!(varlen_bucket(0), None);
        assert_eq!(varlen_bucket(1), Some(8));
        assert_eq!(varlen_bucket(9), Some(64));
        assert_eq!(varlen_bucket(1024), Some(1024));
        assert_eq!(varlen_bucket(1025), Some(2048));
        assert_eq!(varlen_bucket(4097), Some(8192));
        assert_eq!(varlen_bucket(8193), None);
        for pair in VARLEN_ROWS.windows(2) {
            assert!((pair[0] + 1..=pair[1]).all(|rows| varlen_bucket(rows) == Some(pair[1])));
        }
    }

    #[test]
    fn the_block_pads_once_at_the_end() {
        // Mixed lengths across pages and blocks: 300 rows from 0, 1024 rows mid-prompt,
        // a one-token tail padded by the planner to 8 rows.
        let block = layout(&[(300, 0, 300), (1024, 1024, 1024), (8, 4000, 1)]).unwrap();
        assert_eq!(block.total(), 1332);
        assert_eq!(block.rows(), 2048);
        assert_eq!(block.cu_seqlens(), vec![0, 300, 1324, 1332]);
        assert_eq!(block.zero_rows(), vec![1325..1332, 1332..2048]);
        let positions = block.positions();
        assert_eq!(positions.len(), 2048);
        assert_eq!(&positions[..3], &[0, 1, 2]);
        assert_eq!(positions[299], 299);
        assert_eq!(positions[300], 1024);
        assert_eq!(positions[1323], 2047);
        assert_eq!(&positions[1324..1332], &[4000, 4001, 4002, 4003, 4004, 4005, 4006, 4007]);
        assert!(positions[1332..].iter().all(|&p| p == 0));
        let spans = block.row_spans();
        assert_eq!((spans[0], spans[299], spans[300], spans[1323], spans[1324], spans[1331]), (0, 0, 1, 1, 2, 2));
        assert!(spans[1332..].iter().all(|&s| s == -1));
        assert_eq!(block.sample_rows(), vec![(0, 299), (1, 1323), (2, 1324)]);
    }

    #[test]
    fn exact_buckets_have_no_tail() {
        let block = layout(&[(512, 0, 512), (512, 512, 512)]).unwrap();
        assert_eq!((block.rows(), block.total()), (1024, 1024));
        assert!(block.zero_rows().is_empty());
        let long = layout(&[(4096, 0, 4096), (4096, 4096, 4096)]).unwrap();
        assert_eq!(long.rows(), 8192);
    }

    #[test]
    fn refusals_name_the_span() {
        assert_eq!(layout(&[]), Err(VarlenRefusal::NoSpans));
        assert_eq!(layout(&[(8, 0, 0)]), Err(VarlenRefusal::Extent(0)));
        assert_eq!(layout(&[(64, 0, 64), (8, 64, 9)]), Err(VarlenRefusal::Extent(1)));
        assert_eq!(layout(&[(4096, 0, 4096), (4097, 0, 4097)]), Err(VarlenRefusal::TooManyRows(8193)));
        assert_eq!(layout(&[(8192, 0, 8192)]), Err(VarlenRefusal::Official));
        // A mid-prompt 8192-row chunk and a non-sampling one are not the official shape.
        assert!(layout(&[(8192, 8192, 8192)]).is_ok());
        let gap = VarlenLayout::from_parts([(0..8, 0..8, 0, true), (9..17, 0..8, 1, true)]);
        assert_eq!(gap, Err(VarlenRefusal::Gap(1)));
        let reused = VarlenLayout::from_parts([(0..8, 0..8, 3, true), (8..16, 0..8, 3, true)]);
        assert_eq!(reused, Err(VarlenRefusal::SlotReused(1)));
        let many = layout(&[(8, 0, 1); MAX_PLANNER_SLOTS_PER_OWNER + 1]);
        assert_eq!(many, Err(VarlenRefusal::TooManySpans(MAX_PLANNER_SLOTS_PER_OWNER + 1)));
        assert!(layout(&[(8, 0, 1); MAX_PLANNER_SLOTS_PER_OWNER]).is_ok());
    }

    #[test]
    fn rows_match_the_packed_aggregate_where_both_apply() {
        // Up to 1024 rows the block is the dense-chain aggregate the per-span path packs:
        // same bucket, same positions, same zeroed rows.
        let cases: &[&[(usize, usize, usize)]] = &[
            &[(128, 0, 128), (128, 128, 128), (128, 256, 128), (128, 384, 128), (8, 512, 1)],
            &[(256, 0, 200), (64, 900, 64)],
            &[(512, 2048, 512)],
            &[(64, 0, 40), (8, 77, 3), (8, 0, 8)],
        ];
        for spans in cases {
            let block = layout(spans).unwrap();
            let mut next = 0;
            let aggregate = PackedSpanLayout::new(spans.iter().map(|&(width, start, real)| {
                let tokens = next..next + width;
                next += width;
                (tokens, start..start + real)
            })).unwrap();
            assert_eq!(block.rows(), aggregate.rows());
            assert_eq!(block.total(), aggregate.total());
            assert_eq!(block.positions(), aggregate.positions().into_iter().map(|p| p as i32).collect::<Vec<_>>());
            assert_eq!(block.zero_rows(), aggregate.zero_rows());
        }
    }

    #[test]
    fn metadata_sections_are_aligned_and_round_trip() {
        let block = layout(&[(300, 0, 300), (1024, 1024, 1000), (8, 4000, 1)]).unwrap();
        let meta = block.metadata();
        for section in [&meta.cu_seqlens, &meta.slots, &meta.starts, &meta.reals, &meta.positions, &meta.row_spans] {
            assert_eq!(VarlenMetadata::byte_offset(section) % 16, 0);
        }
        assert_eq!(&meta.words[meta.cu_seqlens.clone()], block.cu_seqlens().as_slice());
        assert_eq!(&meta.words[meta.slots.clone()], &[0, 1, 2]);
        assert_eq!(&meta.words[meta.starts.clone()], &[0, 1024, 4000]);
        assert_eq!(&meta.words[meta.reals.clone()], &[300, 1000, 1]);
        assert_eq!(&meta.words[meta.positions.clone()], block.positions().as_slice());
        assert_eq!(&meta.words[meta.row_spans.clone()], block.row_spans().as_slice());
        assert_eq!(meta.bytes().len(), meta.words.len() * 4);
        assert_eq!(meta.words.len() % 4, 0);
    }

    #[test]
    fn switch_needs_the_paged_compressor_state_and_admitted_rows() {
        assert!(check_varlen_switches(false, false, 1024).is_ok());
        assert!(check_varlen_switches(false, true, 8192).is_ok());
        assert!(check_varlen_switches(true, true, 128).is_ok());
        assert!(check_varlen_switches(true, true, 1024).is_ok());
        assert!(check_varlen_switches(true, false, 1024).unwrap_err().contains("paged_compressor_state"));
        // Varlen 2048: the 2048-row block, through varlen prefill only; nothing else above 1024.
        assert!(check_varlen_switches(true, true, 2048).is_ok());
        assert!(check_varlen_switches(false, true, 2048).unwrap_err().contains("needs IG_PRO_VARLEN_PREFILL"));
        for rows in [1025, 1536, 4096, 8192] {
            assert!(check_varlen_switches(true, true, rows).unwrap_err().contains("at most 1024"), "{rows}");
        }
    }

    #[test]
    fn big_blocks_split_into_whole_1024_row_pieces() {
        // Up to 1024 rows the block is its own piece (the operators run it as before).
        for rows in [1, 8, 64, 128, 256, 300, 512, 1000, 1024] {
            assert_eq!(varlen_pieces(rows), Some(vec![0..rows]), "{rows}");
            assert!(big_varlen_pieces(rows).is_err(), "{rows}");
        }
        // The 2048 bucket: two 1024-row pieces covering it exactly, in order.
        let pieces = varlen_pieces(2048).unwrap();
        assert_eq!(pieces, vec![0..1024, 1024..2048]);
        assert_eq!(big_varlen_pieces(2048).unwrap(), pieces);
        // Long prefill blocks: the 4096 / 8192 buckets as four / eight 1024-row pieces.
        assert_eq!(varlen_pieces(4096).unwrap(), vec![0..1024, 1024..2048, 2048..3072, 3072..4096]);
        assert_eq!(big_varlen_pieces(8192).unwrap().len(), 8);
        for rows in [1024, 2048, 4096, 8192] {
            let pieces = varlen_pieces(rows).unwrap();
            assert_eq!(pieces.first().map(|piece| piece.start), Some(0));
            assert_eq!(pieces.last().map(|piece| piece.end), Some(rows));
            assert!(pieces.windows(2).all(|pair| pair[0].end == pair[1].start));
            assert!(pieces.iter().all(|piece| (1..=VARLEN_PIECE_ROWS).contains(&piece.len())));
            assert_eq!(pieces.iter().map(Range::len).sum::<usize>(), rows);
            assert_eq!(big_varlen_rows(rows), rows > VARLEN_PIECE_ROWS);
        }
        // No split: empty, between the buckets, above 8192.
        for rows in [0, 1025, 1536, 2047, 2049, 3072, 4095, 4097, 6144, 8191, 8193, 16384] {
            assert_eq!(varlen_pieces(rows), None, "{rows}");
            assert!(big_varlen_pieces(rows).is_err(), "{rows}");
            assert!(!big_varlen_rows(rows), "{rows}");
        }
        // Every varlen block of more than 1024 rows takes the 2048, 4096 or 8192 bucket, which
        // splits.
        for (total, bucket) in [(1025, 2048), (1500, 2048), (2047, 2048), (2048, 2048), (2049, 4096), (4096, 4096),
                                (4097, 8192), (8192, 8192)] {
            let block = layout(&[(total, 2048, total)]).unwrap();
            assert_eq!(block.rows(), bucket);
            assert!(varlen_pieces(block.rows()).is_some());
        }
    }

    #[test]
    fn block_capacity_sizes_the_writer_rows_and_defaults_to_1024() {
        assert_eq!(block_capacity(), VARLEN_ADMITTED_ROWS);
        assert_eq!(resident_writer_parts(), [1024 * 8, 1024 * 4, 1024 * 4]);
        assert_eq!(resident_writer_parts_for(2048), [2048 * 8, 2048 * 4, 2048 * 4]);
        assert_eq!(resident_writer_parts_for(LONG_VARLEN_ROWS), [8192 * 8, 8192 * 4, 8192 * 4]);
        assert!(set_block_capacity(4096).is_err());
        assert!(set_block_capacity(1536).is_err());
        assert!(set_block_capacity(16384).is_err());
    }
}

/// Item B4 (`IG_PRO_VARLEN_RESIDENT_META=1`, with varlen prefill and
/// `DS_PRO_R3_PREFILL_NO_DRAIN=1`; default off): a step's layer metadata (the cache
/// writers' rows, the gather ids and, for C128 and SWA-only layers, the sparse indices)
/// is the same for every layer of one compression, as in SGLang's per-chunk cache. It
/// stays resident on the device: a layer uploads only when its bytes differ from the
/// resident copy, through a pinned bank whose previous copy has retired, so the layer
/// loop needs no drain for its metadata.
pub(crate) fn resident_meta() -> bool {
    varlen_prefill()
        && crate::real::pro_ops::prefill_no_drain()
        && crate::pro_host::settings::on("IG_PRO_VARLEN_RESIDENT_META")
}

/// Whether `kind` stays resident: `resident_meta()` and, for the diagnosis,
/// `IG_PRO_VARLEN_RESIDENT_KINDS` (a comma list of writer, gather, fusedk, c4score,
/// gatherids; unset: all).
pub(crate) fn resident_kind(kind: ResidentKind) -> bool {
    static KINDS: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    resident_meta() && KINDS.get_or_init(|| std::env::var("IG_PRO_VARLEN_RESIDENT_KINDS").ok()
        .map(|list| list.split(',').map(|kind| kind.trim().to_ascii_lowercase()).collect()))
        .as_ref().is_none_or(|kinds| kinds.iter().any(|name| name == kind.name()))
}

/// `IG_PRO_VARLEN_RESIDENT_CHECK=1` (diagnosis; it drains): each upload is read back and
/// compared, and a reused copy is read back and compared before it is handed out again.
fn resident_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_VARLEN_RESIDENT_CHECK").as_deref() == Ok("1"))
}

/// One device copy at a fixed address, staged through two pinned banks. The device copy
/// is zeroed when it is created. Two ways to stage it:
/// - [`Self::stage`] (the writer rows, the fused C4 K plan, the C4 score metadata): one
///   blob; its bytes are kept on the host to tell a repeat from a change.
/// - [`Self::stage_parts`] (the gather blobs): each part at its fixed offset, only its
///   used bytes copied and uploaded; a caller's [`ResidentKey`] tells a repeat. Bytes past
///   a part's used range keep what an earlier stage left there: every reader of these
///   parts reads only the ranges it is given (counts and lengths of the same plan).
pub(in crate::real) struct ResidentMeta {
    kind: ResidentKind,
    ratio: usize,
    device: ig_kernels::DeviceBuf,
    banks: [ResidentBank; 2],
    next: usize,
    bytes: Option<Vec<u8>>,
    parts: PartsMemo,
    /// [`Self::stage_keyed`]: the key of the whole-blob bytes on the device (`None` after any
    /// other stage, or before the first keyed one).
    blob_key: Option<ResidentKey>,
}

/// What the staged bytes of a parts-mode stage are a function of (for a gather blob: the
/// page book, the step, the compression and the spans, with no per-layer selection). Two
/// stages of one slot with equal keys and equal part lengths carry equal bytes, so the
/// second skips its upload; `IG_PRO_VARLEN_RESIDENT_CHECK=1` reads the reused copy back
/// and compares it with the second stage's own bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::real) struct ResidentKey(Vec<u64>);

impl ResidentKey {
    pub(in crate::real) fn new(words: impl IntoIterator<Item = u64>) -> Self {
        Self(words.into_iter().collect())
    }

    /// Whether both keys start with the same `words` words (e.g. the same page book and step).
    pub(in crate::real) fn same_prefix(&self, other: &Self, words: usize) -> bool {
        self.0.len() >= words && other.0.len() >= words && self.0[..words] == other.0[..words]
    }
}

/// The parts mode's record of the device copy: the key and part lengths of the last
/// upload (`None`: nothing a later stage may reuse).
#[derive(Default)]
struct PartsMemo {
    last: Option<(ResidentKey, Vec<usize>)>,
}

impl PartsMemo {
    /// Whether `parts` under `key` repeat the last upload (a stage without a key never does).
    fn repeats(&self, key: Option<&ResidentKey>, parts: &[&[u8]]) -> bool {
        match (key, &self.last) {
            (Some(key), Some((last, used))) => key == last && used.iter().copied().eq(parts.iter().map(|part| part.len())),
            _ => false,
        }
    }

    /// The parts mode's decision: each part's fixed offset for `capacities`, and whether
    /// `upload(offsets)` ran (it does unless `key` repeats the last upload). Until `upload`
    /// succeeds nothing on the device is reusable.
    fn stage<const N: usize>(
        &mut self, capacities: &[usize; N], parts: &[&[u8]; N], key: Option<ResidentKey>,
        upload: impl FnOnce(&[usize; N]) -> crate::real::Result<()>,
    ) -> crate::real::Result<([usize; N], bool)> {
        let offsets = resident_part_offsets(capacities, parts)?;
        if self.repeats(key.as_ref(), parts) {
            return Ok((offsets, false));
        }
        self.last = None;
        upload(&offsets)?;
        self.last = key.map(|key| (key, parts.iter().map(|part| part.len()).collect()));
        Ok((offsets, true))
    }
}

/// Each part's fixed offset for these capacities (as [`pack_resident_fixed`] lays them
/// out), refusing a part longer than its capacity.
pub(in crate::real) fn resident_part_offsets<const N: usize>(
    capacities: &[usize; N], parts: &[&[u8]; N],
) -> crate::real::Result<[usize; N]> {
    let mut offsets = [0; N];
    let mut offset = 0;
    for ((capacity, part), at) in capacities.iter().zip(parts).zip(&mut offsets) {
        if part.len() > *capacity {
            return Err("Pro varlen resident part exceeds its capacity".into());
        }
        *at = offset;
        offset += capacity.div_ceil(RESIDENT_ALIGN) * RESIDENT_ALIGN;
    }
    Ok(offsets)
}

/// Hand each non-empty part's used bytes to `copy(offset, bytes)` at its fixed offset.
fn copy_parts(
    offsets: &[usize], parts: &[&[u8]], mut copy: impl FnMut(usize, &[u8]) -> crate::real::Result<()>,
) -> crate::real::Result<()> {
    for (part, &offset) in parts.iter().zip(offsets) {
        if !part.is_empty() {
            copy(offset, part)?;
        }
    }
    Ok(())
}

/// The first (part, byte) whose resident copy differs from `parts`, reading each part's
/// used range with `read(offset, out)` (the check mode).
fn first_part_difference(
    offsets: &[usize], parts: &[&[u8]], mut read: impl FnMut(usize, &mut [u8]) -> crate::real::Result<()>,
) -> crate::real::Result<Option<(usize, usize)>> {
    for (index, (part, &offset)) in parts.iter().zip(offsets).enumerate() {
        if part.is_empty() {
            continue;
        }
        let mut copy = vec![0u8; part.len()];
        read(offset, &mut copy)?;
        if let Some(at) = copy.iter().zip(part.iter()).position(|(device, host)| device != host) {
            return Ok(Some((index, at)));
        }
    }
    Ok(None)
}

struct ResidentBank {
    host: ig_kernels::DeviceBuf,
    copied: Option<ig_kernels::XEvent>,
}

impl ResidentMeta {
    pub(in crate::real) fn new(
        owner: &crate::real::pro_ops::ProOperatorOwner, kind: ResidentKind, ratio: usize, capacity: usize,
    ) -> crate::real::Result<Self> {
        owner.budget(capacity as u64)?;
        let bank = || -> crate::real::Result<ResidentBank> {
            Ok(ResidentBank { host: ig_kernels::DeviceBuf::alloc_pinned(capacity)?, copied: None })
        };
        let mut device = ig_kernels::DeviceBuf::alloc(capacity)?;
        ig_kernels::zero_async(&mut device, capacity)?;
        ig_kernels::sync_per_thread()?;
        Ok(Self { kind, ratio, device, banks: [bank()?, bank()?], next: 0, bytes: None, parts: PartsMemo::default(), blob_key: None })
    }

    fn compare_parts(&self, offsets: &[usize], parts: &[&[u8]], when: &str) -> crate::real::Result<()> {
        ig_kernels::sync_per_thread()?;
        if let Some((part, at)) = first_part_difference(offsets, parts, |offset, out| Ok(self.device.read(offset, out)?))? {
            return Err(format!("Pro varlen resident {:?} (ratio {}) part {part} differs on the device {when} at byte {at} of {}",
                               self.kind, self.ratio, parts[part].len()).into());
        }
        Ok(())
    }

    /// Stage `parts` at their fixed offsets for `capacities` and return the device address
    /// and the offsets. Only each part's used bytes go through the pinned bank and up (one
    /// copy per non-empty part); nothing goes up when `key` repeats the last upload's key
    /// with the same part lengths. Ordering, banks and the capture refusal as [`Self::stage`].
    pub(in crate::real) fn stage_parts<const N: usize>(
        &mut self, capacities: &[usize; N], parts: &[&[u8]; N], key: Option<ResidentKey>,
    ) -> crate::real::Result<(*const std::ffi::c_void, [usize; N])> {
        if ig_kernels::capture_status() != 0 {
            return Err(format!("Pro varlen resident {:?} metadata staged inside a graph capture", self.kind).into());
        }
        if resident_capacity(capacities) > self.device.bytes() {
            return Err("Pro varlen resident metadata exceeds its capacity".into());
        }
        let Self { device, banks, next, bytes: blob, parts: memo, blob_key, .. } = self;
        let (offsets, uploaded) = memo.stage(capacities, parts, key, |offsets| {
            // The blob record no longer names the device copy either.
            *blob = None;
            *blob_key = None;
            let bank = &mut banks[*next];
            if let Some(event) = &bank.copied {
                event.sync()?;
            }
            let host = &bank.host;
            copy_parts(offsets, parts, |offset, bytes| Ok(ig_kernels::h2d_async(device, offset, bytes, host, offset)?))?;
            let event = match bank.copied.take() {
                Some(event) => event,
                None => ig_kernels::XEvent::new()?,
            };
            event.record()?;
            bank.copied = Some(event);
            *next = 1 - *next;
            Ok(())
        })?;
        if resident_check() {
            self.compare_parts(&offsets, parts, if uploaded { "after its upload" } else { "before its reuse" })?;
        }
        Ok((self.device.ptr(), offsets))
    }

    fn compare(&self, bytes: &[u8], when: &str) -> crate::real::Result<()> {
        ig_kernels::sync_per_thread()?;
        let mut read = vec![0u8; bytes.len()];
        self.device.read(0, &mut read)?;
        if let Some(at) = read.iter().zip(bytes).position(|(device, host)| device != host) {
            return Err(format!("Pro varlen resident {:?} (ratio {}) differs on the device {when} at byte {at} of {}",
                               self.kind, self.ratio, bytes.len()).into());
        }
        Ok(())
    }

    /// The device address of `bytes`' resident copy (fixed for this slot), uploaded on
    /// this per-thread stream only when it differs from the current one. The upload is
    /// ordered after every earlier reader on the same stream; it stages through the
    /// pinned bank whose previous copy has retired. Never inside a graph capture: a
    /// captured reader would keep this address and read a later step's bytes on replay.
    pub(in crate::real) fn stage(&mut self, bytes: &[u8]) -> crate::real::Result<*const std::ffi::c_void> {
        if ig_kernels::capture_status() != 0 {
            return Err(format!("Pro varlen resident {:?} metadata staged inside a graph capture", self.kind).into());
        }
        if self.bytes.as_deref() == Some(bytes) {
            if resident_check() {
                self.compare(bytes, "before its reuse")?;
            }
            return Ok(self.device.ptr());
        }
        if bytes.len() > self.device.bytes() {
            return Err("Pro varlen resident metadata exceeds its capacity".into());
        }
        self.parts = PartsMemo::default();
        self.blob_key = None;
        let bank = &mut self.banks[self.next];
        if let Some(event) = &bank.copied {
            event.sync()?;
        }
        if !bytes.is_empty() {
            ig_kernels::h2d_async(&mut self.device, 0, bytes, &bank.host, 0)?;
        }
        let event = match bank.copied.take() {
            Some(event) => event,
            None => ig_kernels::XEvent::new()?,
        };
        event.record()?;
        bank.copied = Some(event);
        self.next = 1 - self.next;
        let kept = self.bytes.get_or_insert_with(Vec::new);
        kept.clear();
        kept.extend_from_slice(bytes);
        if resident_check() {
            self.compare(bytes, "after its upload")?;
        }
        Ok(self.device.ptr())
    }

    /// [`Self::stage`] for a whole blob that is a function of `key` (long geometry: the C4 score
    /// metadata of a step, the same for each of its C4 layers): when `key` names the bytes on
    /// the device, `build` does not run and nothing goes up; otherwise `build`'s bytes go up
    /// as `stage` uploads them, without a host copy kept for comparison. With
    /// `IG_PRO_VARLEN_RESIDENT_CHECK=1` a reuse builds the bytes and reads the device copy back.
    pub(in crate::real) fn stage_keyed(
        &mut self, key: ResidentKey, build: impl FnOnce() -> crate::real::Result<Vec<u8>>,
    ) -> crate::real::Result<*const std::ffi::c_void> {
        if ig_kernels::capture_status() != 0 {
            return Err(format!("Pro varlen resident {:?} metadata staged inside a graph capture", self.kind).into());
        }
        if self.blob_key.as_ref() == Some(&key) {
            if resident_check() {
                self.compare(&build()?, "before its reuse")?;
            }
            return Ok(self.device.ptr());
        }
        let bytes = build()?;
        if bytes.len() > self.device.bytes() {
            return Err("Pro varlen resident metadata exceeds its capacity".into());
        }
        self.parts = PartsMemo::default();
        self.bytes = None;
        self.blob_key = None;
        let bank = &mut self.banks[self.next];
        if let Some(event) = &bank.copied {
            event.sync()?;
        }
        if !bytes.is_empty() {
            ig_kernels::h2d_async(&mut self.device, 0, &bytes, &bank.host, 0)?;
        }
        let event = match bank.copied.take() {
            Some(event) => event,
            None => ig_kernels::XEvent::new()?,
        };
        event.record()?;
        bank.copied = Some(event);
        self.next = 1 - self.next;
        self.blob_key = Some(key);
        if resident_check() {
            self.compare(&bytes, "after its upload")?;
        }
        Ok(self.device.ptr())
    }

    /// [`Self::stage_keyed`] for a blob of which a reader uses only some byte ranges: `build`
    /// gives `(offset, bytes)` ranges (ascending, disjoint, inside the slot) and only those go
    /// through the pinned bank and up, one copy each; the bytes between them keep whatever the
    /// slot held before, which no reader of this key reads. Same key reuse, bank ordering,
    /// capture refusal and `IG_PRO_VARLEN_RESIDENT_CHECK=1` comparison (of the ranges).
    pub(in crate::real) fn stage_keyed_ranges(
        &mut self, key: ResidentKey, build: impl FnOnce() -> crate::real::Result<Vec<(usize, Vec<u8>)>>,
    ) -> crate::real::Result<*const std::ffi::c_void> {
        if ig_kernels::capture_status() != 0 {
            return Err(format!("Pro varlen resident {:?} metadata staged inside a graph capture", self.kind).into());
        }
        let compare = |meta: &Self, ranges: &[(usize, Vec<u8>)], when: &str| -> crate::real::Result<()> {
            let offsets: Vec<usize> = ranges.iter().map(|(offset, _)| *offset).collect();
            let parts: Vec<&[u8]> = ranges.iter().map(|(_, bytes)| bytes.as_slice()).collect();
            meta.compare_parts(&offsets, &parts, when)
        };
        if self.blob_key.as_ref() == Some(&key) {
            if resident_check() {
                compare(self, &build()?, "before its reuse")?;
            }
            return Ok(self.device.ptr());
        }
        let ranges = build()?;
        check_ranges(&ranges, self.device.bytes())?;
        self.parts = PartsMemo::default();
        self.bytes = None;
        self.blob_key = None;
        let bank = &mut self.banks[self.next];
        if let Some(event) = &bank.copied {
            event.sync()?;
        }
        for (offset, bytes) in &ranges {
            if !bytes.is_empty() {
                ig_kernels::h2d_async(&mut self.device, *offset, bytes, &bank.host, *offset)?;
            }
        }
        let event = match bank.copied.take() {
            Some(event) => event,
            None => ig_kernels::XEvent::new()?,
        };
        event.record()?;
        bank.copied = Some(event);
        self.next = 1 - self.next;
        self.blob_key = Some(key);
        if resident_check() {
            compare(self, &ranges, "after its upload")?;
        }
        Ok(self.device.ptr())
    }
}

/// Ranges staged by [`ResidentMeta::stage_keyed_ranges`]: ascending, disjoint and inside a
/// slot of `capacity` bytes.
fn check_ranges(ranges: &[(usize, Vec<u8>)], capacity: usize) -> crate::real::Result<()> {
    let mut end = 0;
    for (offset, bytes) in ranges {
        let last = offset.checked_add(bytes.len()).ok_or("Pro varlen resident range overflows")?;
        if *offset < end || last > capacity {
            return Err("Pro varlen resident ranges overlap, go backwards or exceed the slot".into());
        }
        end = last;
    }
    Ok(())
}

/// What a resident slot holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::real) enum ResidentKind {
    /// Cache writer rows: positions, SWA slots, compressed slots.
    Writer,
    /// The BF16 sparse prefill's gather ids, indices and lengths.
    Gather,
    /// The fused C4 K store's slots and plan.
    FusedK,
    /// A step's C4 score metadata and combine inputs (device selection).
    C4Score,
    /// A device-selected C4 layer's gather ids (SWA and compressed rows).
    GatherIds,
}

impl ResidentKind {
    fn name(self) -> &'static str {
        match self {
            Self::Writer => "writer",
            Self::Gather => "gather",
            Self::FusedK => "fusedk",
            Self::C4Score => "c4score",
            Self::GatherIds => "gatherids",
        }
    }
}

/// Writer rows: up to the block capacity's rows (1024, or 2048 with the 2048-row variable
/// prefill) of an i64 position and two i32 slots, each part at its full capacity.
pub(in crate::real) fn resident_writer_parts() -> [usize; 3] {
    resident_writer_parts_for(block_capacity())
}

pub(in crate::real) fn resident_writer_parts_for(rows: usize) -> [usize; 3] {
    [rows * 8, rows * 4, rows * 4]
}

std::thread_local! {
    /// This rank thread's resident slots, by (kind, compression ratio).
    static RESIDENT: std::cell::RefCell<Vec<((ResidentKind, usize), ResidentMeta)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Create this thread's (kind, ratio) slot with `capacity` bytes unless it exists with at least
/// that many. `IG_PRO_VARLEN_RESIDENT_PREALLOC` (default on) has the worker do it at startup,
/// before any graph capture, so no slot takes device memory a captured graph still names. The
/// short and the long instance's workspaces share each slot, so it takes the larger of their
/// capacities (the long workspace's 8192 query rows with the long prefill blocks): a smaller slot
/// is replaced, outside any capture and after this thread's stream drains.
pub(in crate::real) fn reserve_resident(
    owner: &crate::real::pro_ops::ProOperatorOwner, kind: ResidentKind, ratio: usize, capacity: usize,
) -> crate::real::Result<()> {
    RESIDENT.with(|cell| {
        let mut slots = cell.borrow_mut();
        match slots.iter().position(|(key, _)| *key == (kind, ratio)) {
            Some(index) if slots[index].1.device.bytes() >= capacity => {}
            Some(index) => {
                if ig_kernels::capture_status() != 0 {
                    return Err(format!("Pro varlen resident {kind:?} slot grows inside a graph capture").into());
                }
                ig_kernels::sync_per_thread()?;
                slots[index].1 = ResidentMeta::new(owner, kind, ratio, capacity)?;
            }
            None => slots.push(((kind, ratio), ResidentMeta::new(owner, kind, ratio, capacity)?)),
        }
        Ok(())
    })
}

pub(crate) fn resident_prealloc() -> bool {
    std::env::var("IG_PRO_VARLEN_RESIDENT_PREALLOC").as_deref() != Ok("0")
}

/// [`ResidentMeta::stage_parts`] in this thread's (kind, ratio) slot (created on first
/// use with the parts' capacities if the worker did not reserve it).
pub(in crate::real) fn stage_resident_parts<const N: usize>(
    owner: &crate::real::pro_ops::ProOperatorOwner, kind: ResidentKind, ratio: usize,
    capacities: &[usize; N], parts: &[&[u8]; N], key: Option<ResidentKey>,
) -> crate::real::Result<(*const std::ffi::c_void, [usize; N])> {
    reserve_resident(owner, kind, ratio, resident_capacity(capacities))?;
    RESIDENT.with(|cell| {
        let mut slots = cell.borrow_mut();
        let index = slots.iter().position(|(key, _)| *key == (kind, ratio)).expect("reserved above");
        slots[index].1.stage_parts(capacities, parts, key)
    })
}

/// Stage `bytes` in this thread's (kind, ratio) slot (created on first use with
/// `capacity` bytes if the worker did not reserve it) and return its device address.
pub(in crate::real) fn stage_resident(
    owner: &crate::real::pro_ops::ProOperatorOwner, kind: ResidentKind, ratio: usize, capacity: usize, bytes: &[u8],
) -> crate::real::Result<*const std::ffi::c_void> {
    reserve_resident(owner, kind, ratio, capacity)?;
    RESIDENT.with(|cell| {
        let mut slots = cell.borrow_mut();
        let index = slots.iter().position(|(key, _)| *key == (kind, ratio)).expect("reserved above");
        slots[index].1.stage(bytes)
    })
}

/// [`ResidentMeta::stage_keyed`] in this thread's (kind, ratio) slot (created on first use
/// with `capacity` bytes if the worker did not reserve it).
pub(in crate::real) fn stage_resident_keyed(
    owner: &crate::real::pro_ops::ProOperatorOwner, kind: ResidentKind, ratio: usize, capacity: usize,
    key: ResidentKey, build: impl FnOnce() -> crate::real::Result<Vec<u8>>,
) -> crate::real::Result<*const std::ffi::c_void> {
    reserve_resident(owner, kind, ratio, capacity)?;
    RESIDENT.with(|cell| {
        let mut slots = cell.borrow_mut();
        let index = slots.iter().position(|(key, _)| *key == (kind, ratio)).expect("reserved above");
        slots[index].1.stage_keyed(key, build)
    })
}

/// [`stage_resident_keyed`] staging only `build`'s byte ranges ([`ResidentMeta::stage_keyed_ranges`]).
pub(in crate::real) fn stage_resident_keyed_ranges(
    owner: &crate::real::pro_ops::ProOperatorOwner, kind: ResidentKind, ratio: usize, capacity: usize,
    key: ResidentKey, build: impl FnOnce() -> crate::real::Result<Vec<(usize, Vec<u8>)>>,
) -> crate::real::Result<*const std::ffi::c_void> {
    reserve_resident(owner, kind, ratio, capacity)?;
    RESIDENT.with(|cell| {
        let mut slots = cell.borrow_mut();
        let index = slots.iter().position(|(key, _)| *key == (kind, ratio)).expect("reserved above");
        slots[index].1.stage_keyed_ranges(key, build)
    })
}

/// Section alignment inside a resident blob: what a separate allocation would give,
/// so every consumer's pointer alignment rule holds (e.g. the fused K plan's).
pub(in crate::real) const RESIDENT_ALIGN: usize = 256;

/// The blob bytes a set of parts with these capacities needs.
pub(in crate::real) fn resident_capacity(capacities: &[usize]) -> usize {
    capacities.iter().map(|capacity| capacity.div_ceil(RESIDENT_ALIGN) * RESIDENT_ALIGN).sum()
}

/// `parts` (bytes, capacity) laid out at fixed offsets: each part starts where the
/// previous part's full capacity ends ([`RESIDENT_ALIGN`]-aligned), as separate
/// allocations of those capacities would be; the bytes between a part's end and its
/// capacity are zero. Returns the blob (up to the last part's end) and the offsets.
pub(in crate::real) fn pack_resident_fixed(parts: &[(&[u8], usize)]) -> crate::real::Result<(Vec<u8>, Vec<usize>)> {
    let mut offsets = Vec::with_capacity(parts.len());
    let mut offset = 0;
    for (part, capacity) in parts {
        if part.len() > *capacity {
            return Err("Pro varlen resident part exceeds its capacity".into());
        }
        offsets.push(offset);
        offset += capacity.div_ceil(RESIDENT_ALIGN) * RESIDENT_ALIGN;
    }
    let end = parts.last().zip(offsets.last()).map_or(0, |((part, _), at)| at + part.len());
    let mut bytes = vec![0u8; end];
    for ((part, _), at) in parts.iter().zip(&offsets) {
        bytes[*at..*at + part.len()].copy_from_slice(part);
    }
    Ok((bytes, offsets))
}

/// A non-owning device view of `bytes` bytes at `offset` past `base`.
pub(in crate::real) fn resident_view(base: *const std::ffi::c_void, offset: usize, bytes: usize) -> ig_kernels::DeviceBuf {
    // SAFETY: in bounds of a resident bank, which lives with this thread.
    let ptr = unsafe { base.cast::<u8>().add(offset) };
    ig_kernels::DeviceBuf::from_dev_ptr(ptr.cast_mut().cast(), bytes)
}

#[cfg(test)]
mod resident_parts_tests {
    use super::*;

    const UNTOUCHED: u8 = 0xEE;

    /// Ranged staging takes ascending, disjoint ranges inside the slot (adjacent ranges and empty
    /// ones are fine) and refuses overlapping, backward or overflowing ones.
    #[test]
    fn ranged_staging_takes_only_ascending_disjoint_ranges_inside_the_slot() {
        let range = |offset: usize, bytes: usize| (offset, vec![0u8; bytes]);
        assert!(check_ranges(&[], 64).is_ok());
        assert!(check_ranges(&[range(0, 16), range(16, 16), range(48, 0), range(48, 16)], 64).is_ok());
        assert!(check_ranges(&[range(0, 16), range(8, 16)], 64).is_err());
        assert!(check_ranges(&[range(32, 16), range(0, 16)], 64).is_err());
        assert!(check_ranges(&[range(56, 16)], 64).is_err());
        assert!(check_ranges(&[range(usize::MAX, 1)], 64).is_err());
    }

    /// A host stand-in for a slot's device copy: the bytes, and each copy made into it.
    struct Device {
        bytes: Vec<u8>,
        copies: Vec<(usize, usize)>,
    }

    impl Device {
        fn new(capacities: &[usize]) -> Self {
            Self { bytes: vec![UNTOUCHED; resident_capacity(capacities)], copies: Vec::new() }
        }

        /// One stage of the parts mode against this device copy; whether it uploaded.
        fn stage<const N: usize>(
            &mut self, memo: &mut PartsMemo, capacities: &[usize; N], parts: &[&[u8]; N], key: Option<ResidentKey>,
        ) -> ([usize; N], bool) {
            memo.stage(capacities, parts, key, |offsets| {
                copy_parts(offsets, parts, |offset, bytes| {
                    self.bytes[offset..offset + bytes.len()].copy_from_slice(bytes);
                    self.copies.push((offset, bytes.len()));
                    Ok(())
                })
            }).unwrap()
        }
    }

    fn key(step: u64) -> Option<ResidentKey> {
        Some(ResidentKey::new([0x1000, step, 128]))
    }

    /// Each part keeps the fixed offset the full-capacity layout gives it, and a stage
    /// copies only each non-empty part's used bytes there: nothing between a part's end
    /// and the next part's offset is written (no zero-padded blob).
    #[test]
    fn parts_keep_their_fixed_offsets_and_only_used_bytes_go_up() {
        let capacities = [1000, 40, 600, 300];
        let (indices, lengths, swa, extra) = ([1u8; 96], [2u8; 8], [3u8; 0], [4u8; 20]);
        let parts: [&[u8]; 4] = [&indices, &lengths, &swa, &extra];
        let (fixed, packed) = pack_resident_fixed(&[(&indices, 1000), (&lengths, 40), (&swa, 600), (&extra, 300)]).unwrap();
        let mut device = Device::new(&capacities);
        let mut memo = PartsMemo::default();
        let (offsets, uploaded) = device.stage(&mut memo, &capacities, &parts, None);
        assert!(uploaded);
        assert_eq!(offsets.to_vec(), packed);
        assert_eq!(offsets, [0, 4 * RESIDENT_ALIGN, 5 * RESIDENT_ALIGN, 8 * RESIDENT_ALIGN]);
        assert!(offsets.iter().all(|offset| offset % RESIDENT_ALIGN == 0));
        // One copy per non-empty part (the empty SWA part has none), each its used bytes.
        assert_eq!(device.copies, [(offsets[0], 96), (offsets[1], 8), (offsets[3], 20)]);
        for (part, &offset) in parts.iter().zip(&offsets) {
            assert_eq!(&device.bytes[offset..offset + part.len()], *part);
        }
        // The bytes the full-capacity blob zeroed stay as they were.
        let written: usize = parts.iter().map(|part| part.len()).sum();
        assert_eq!(device.bytes.iter().filter(|&&byte| byte == UNTOUCHED).count(), device.bytes.len() - written);
        // The same offsets the zero-padded blob used: the used bytes agree with it.
        for (part, &offset) in parts.iter().zip(&offsets) {
            assert_eq!(&fixed[offset..offset + part.len()], *part);
        }
        // A part longer than its capacity is refused before anything is copied.
        let long = [0u8; 41];
        let mut refused = Device::new(&capacities);
        assert!(PartsMemo::default().stage(&capacities, &[&indices, &long, &swa, &extra], None, |_| {
            refused.copies.push((0, 0));
            Ok(())
        }).is_err());
        assert!(refused.copies.is_empty());
    }

    /// A repeat of the last upload's key with the same part lengths uploads nothing; a
    /// changed key, changed part lengths or no key upload; a failed upload leaves nothing
    /// a later stage may reuse.
    #[test]
    fn a_repeated_key_skips_the_upload_and_a_changed_key_uploads() {
        let capacities = [512, 64];
        let (first, second) = ([5u8; 40], [6u8; 12]);
        let mut device = Device::new(&capacities);
        let mut memo = PartsMemo::default();
        assert!(device.stage(&mut memo, &capacities, &[&first, &second], key(7)).1);
        assert_eq!(device.copies.len(), 2);
        // The step's later layers of this compression: same key, nothing goes up.
        for _ in 0..3 {
            let (offsets, uploaded) = device.stage(&mut memo, &capacities, &[&first, &second], key(7));
            assert!(!uploaded);
            assert_eq!(offsets, [0, 2 * RESIDENT_ALIGN]);
        }
        assert_eq!(device.copies.len(), 2);
        // The next step: a new key uploads (only the used bytes again).
        let (next_first, next_second) = ([8u8; 24], [9u8; 4]);
        assert!(device.stage(&mut memo, &capacities, &[&next_first, &next_second], key(8)).1);
        assert_eq!(&device.copies[2..], [(0, 24), (2 * RESIDENT_ALIGN, 4)]);
        assert_eq!(&device.bytes[..24], &next_first);
        assert_eq!(&device.bytes[24..40], &first[24..], "past the used range the earlier bytes stay");
        // The same key with other part lengths is not a repeat.
        assert!(device.stage(&mut memo, &capacities, &[&next_first[..20], &next_second], key(8)).1);
        // No key (a host-selected C4 layer): every stage uploads, and a keyed stage after it too.
        assert!(device.stage(&mut memo, &capacities, &[&first, &second], None).1);
        assert!(device.stage(&mut memo, &capacities, &[&first, &second], None).1);
        assert!(device.stage(&mut memo, &capacities, &[&first, &second], key(7)).1);
        assert!(!device.stage(&mut memo, &capacities, &[&first, &second], key(7)).1);
        // A failed upload: the next stage with the same key uploads again.
        assert!(memo.stage(&capacities, &[&first, &second], key(9), |_| Err("copy failed".into())).is_err());
        assert!(device.stage(&mut memo, &capacities, &[&first, &second], key(9)).1);
        assert!(device.stage(&mut memo, &capacities, &[&first, &second], key(7)).1, "key 7's copy was overwritten");
    }

    /// The check mode reads back each part's used range at its offset and names the first
    /// part and byte that differ; bytes past the used ranges are not compared.
    #[test]
    fn the_check_compares_each_parts_used_range() {
        let capacities = [512, 64, 256];
        let (a, b, c) = ([1u8; 300], [2u8; 10], [3u8; 0]);
        let parts: [&[u8]; 3] = [&a, &b, &c];
        let mut device = Device::new(&capacities);
        let mut memo = PartsMemo::default();
        let (offsets, _) = device.stage(&mut memo, &capacities, &parts, key(1));
        let reads = std::cell::RefCell::new(Vec::new());
        let read = |bytes: &[u8], offset: usize, out: &mut [u8]| {
            reads.borrow_mut().push((offset, out.len()));
            out.copy_from_slice(&bytes[offset..offset + out.len()]);
            Ok(())
        };
        assert_eq!(first_part_difference(&offsets, &parts, |offset, out| read(&device.bytes, offset, out)).unwrap(), None);
        assert_eq!(*reads.borrow(), [(offsets[0], 300), (offsets[1], 10)]);
        // Junk past a used range does not count.
        device.bytes[offsets[0] + 300] = 0x55;
        device.bytes[offsets[1] + 10] = 0x55;
        assert_eq!(first_part_difference(&offsets, &parts, |offset, out| read(&device.bytes, offset, out)).unwrap(), None);
        // A wrong byte inside a used range is found (part 1, byte 7).
        device.bytes[offsets[1] + 7] = 0;
        assert_eq!(first_part_difference(&offsets, &parts, |offset, out| read(&device.bytes, offset, out)).unwrap(), Some((1, 7)));
        // A reused copy is compared with the reusing stage's own bytes.
        let other = [2u8; 10];
        let mut changed = other;
        changed[3] = 9;
        assert_eq!(first_part_difference(&offsets, &[&a, &changed, &c], |offset, out| read(&device.bytes, offset, out)).unwrap(),
                   Some((1, 3)));
    }
}

#[cfg(test)]
mod queued_layer_tests {
    use super::*;

    #[test]
    fn the_layer_loop_queues_only_with_no_drain_varlen_and_the_switch_on() {
        assert!(queued_layers_wanted(true, true, false));
        for (no_drain, varlen, off) in [(false, true, false), (true, false, false), (true, true, true), (false, false, true)] {
            assert!(!queued_layers_wanted(no_drain, varlen, off), "{no_drain} {varlen} {off}");
        }
    }

    #[test]
    fn only_a_relaxed_local_varlen_prefill_step_queues_its_layers() {
        assert!(queues_layers(true, true, false, false, true, true));
        // Each condition alone keeps the drains: no relaxed scope (IG_PRO_PREFILL_RELAXED=0),
        // a decode / mixed step, the M8192 full prefill, B32 or verify rows, a layer path
        // without packed varlen attention + MegaMoE, the request off.
        for flip in 0..6 {
            let mut args = [true, true, false, false, true, true];
            args[flip] = !args[flip];
            let [relaxed, local, full, b32, packed, requested] = args;
            assert!(!queues_layers(relaxed, local, full, b32, packed, requested), "condition {flip}");
        }
    }

    #[test]
    fn a_drain_is_skipped_only_queued_relaxed_and_after_a_complete_enqueue() {
        for queued in [false, true] {
            for relaxed in [false, true] {
                for failed in [false, true] {
                    assert_eq!(layer_drain_skipped(queued, relaxed, failed), queued && relaxed && !failed);
                }
            }
        }
    }

    #[test]
    fn the_layer_no_sync_switch_is_off_unless_one_and_rejects_other_values() {
        for off in [None, Some(""), Some("0")] {
            assert_eq!(parse_layer_no_sync(off), Ok(false), "{off:?}");
        }
        assert_eq!(parse_layer_no_sync(Some("1")), Ok(true));
        for bad in ["2", "true", "on", " 1", "1 ", "01"] {
            assert!(parse_layer_no_sync(Some(bad)).is_err(), "{bad}");
        }
    }

    /// Outside a queued layer the routing flag stays eager whatever the switch says.
    #[test]
    fn the_routing_flag_is_never_deferred_outside_a_queued_layer() {
        if layer_no_sync_requested().is_ok() {
            assert_eq!(routing_flag_deferred().ok(), Some(false));
        }
    }

    /// In the declarations-only build (`IG_NO_CUDA`) every real drain fails at the host
    /// stub of `cudaStreamSynchronize`, so `layer_drain`'s result tells a drain from a skip.
    #[test]
    fn layer_drain_drains_outside_a_queued_relaxed_loop_and_after_a_failed_enqueue() {
        if !ig_kernels::BUILD_CAPS.contains(&("cuda", "false")) {
            // A real drain succeeds: the decision tests above cover a CUDA build.
            return;
        }
        let drained = |failed| layer_drain(failed).is_err();
        // An eager step without a relaxed scope drains.
        assert!(drained(false));
        // A relaxed scope alone (decode, mixed, B32 and verify steps) still drains.
        let relaxed = ig_kernels::device_pool::relaxed();
        assert!(drained(false));
        // The varlen layer loop under the relaxed scope skips, except after a failed enqueue.
        let queued = QueuedLayers::enter();
        assert!(!drained(false));
        assert!(drained(true));
        // A nested marker leaves the loop queued when it drops.
        drop(QueuedLayers::enter());
        assert!(!drained(false));
        // The relaxed scope's end (here its error-path drop) brings the drain back.
        drop(relaxed);
        assert!(drained(false));
        drop(queued);
        assert!(drained(false));
        assert_eq!(QUEUED_LAYERS.with(std::cell::Cell::get), 0);
        // A marker without a relaxed scope drains.
        let queued = QueuedLayers::enter();
        assert!(drained(false));
        drop(queued);
    }
}
