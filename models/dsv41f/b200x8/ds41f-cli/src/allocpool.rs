//! A fixed device-buffer pool, and the census that says what it carries.
//!
//! Why this module exists. The port allocates every activation operand with a
//! fresh `cudaMalloc` and releases it with `cudaFree` when the step drops the
//! handle. Measured on the device, one decode step made 6,334 such calls and the
//! host blocked **125.7 ms** inside them out of a 404.4 ms step, while the
//! device was busy for 11.572 ms: the class the attribution called "kernel" was
//! almost entirely a host block in the driver. The prefill path pays the same
//! cost, 8,006 calls and 1,408.3 ms in a 10,689.9 ms forward.
//!
//! The reference does not do this, and it has two mechanisms where the port has
//! none:
//!
//! * a **caching allocator** under every forward-time `torch.empty`. The port's
//!   own prefill alignment map says it in one line: the other forward-time `torch.empty` calls go
//!   through the torch caching allocator, so after warm-up they no longer enter
//!   the driver.
//!   Torch rounds a request to a size class and reuses a block it already owns,
//!   so the driver is entered during warm-up and not during the timed passes.
//!   That is the mechanism this module ports: the same size-class rounding, the
//!   same free-list reuse, the same process lifetime.
//! * a **graph memory pool** for the captured tensors
//!   (`deepinfer/worker/cuda_graph_runner.py:78,125,139`), which is what keeps a
//!   captured graph's addresses fixed. That one only means anything once capture
//!   exists (decode-step graph capture); what capture needs from this module is
//!   that the addresses a step hands to an entry **do not move between steps**,
//!   and [`Census::stability`] is the measurement that says so.
//!
//! The pool changes one thing: where a device buffer's bytes come from. A
//! `Buffer`'s shape, dtype, strides and rank are untouched, and a block is only
//! handed out after its previous owner dropped the handle, so two live buffers
//! never share bytes. Ordering is preserved without `cudaFree`'s implicit
//! device synchronisation because every entry runs on the legacy default stream:
//! a write into a reused block is queued after the kernel that read it, and the
//! step brackets add a device synchronisation of their own. The decode digest is
//! the empirical check of that argument, which is why it is the first acceptance
//! item.
//!
//! # The position table (a slot per position, not a block per request)
//!
//! The size-class reuse above cannot give a 40-layer forward a fixed address
//! surface, and the census measured exactly that: 6 of 26 prefill step names kept
//! their pointer sequence across layers. A per-step free list carries history -
//! two steps that allocate the same size get the same address only if their
//! allocation histories match, and in a 40-layer forward they do not, because
//! what ran before differs. The reference does not solve it with a better free
//! list: its user buffer is a fixed set of slots allocated once, a slot per
//! **role** rather than a block per request (`userbuffer.py:183-225`).
//!
//! So the pool has a second allocator in front of its free lists, and it is the
//! one capture needs: a **slot per position**, where a position is
//! `(step name, call site, hit index inside that step)`. The slot is one device
//! block, created the first time that position allocates, held for the process's
//! life, and handed to the same position in every later layer. The same step at a
//! different layer therefore writes the same pointers; [`Census::stability`] is
//! the counter that says so, and `slots_json` is what was created.
//!
//! Three rules make it sound, and each one is a measurement or a comment at the
//! code that implements it:
//!
//! * **Never freed.** `free` on a slot pointer is a no-op, so a handle that
//!   outlives its step (a `Scratch` entry, the layer-boundary buffers) cannot
//!   release bytes the next layer is using. The block stays live, so the peak
//!   carries it.
//! * **Cleared before it is handed out again**, over the requested span, for the
//!   same reason the pool clears a reused block: several layouts address padding
//!   by stride and the padding must read as zero.
//! * **The clear is reported, not repeated.** A hand-out says how many bytes of
//!   the span it already zeroed ([`Handout`]), because the constructor that asked
//!   for the block is often about to write those same bytes zero a second time.
//!   A decode step's memsets cost a fixed per-call overhead of about 1.1 us, so
//!   two calls where one would do is one call of pure waste: `Buffer::zeros`
//!   skips its own clear when the report covers the span, and the constructors
//!   whose writer covers every byte ask for the clear to be skipped at the source
//!   ([`without_clear`]). Neither shortcut changes a byte the entries read.
//! * **Capacity is fixed and generous**: twice the first request, rounded through
//!   the pool's size class, because the layer types ask for the same role at
//!   different row counts (a ratio-2 consumer reads 256 compressed rows, a
//!   ratio-1 one 512). A later request that still does not fit is a *growth*: it
//!   is counted, reported, and moves the address, which the counter then shows.
//!   A manifest with `grew` above zero is a manifest whose capture would need
//!   that position fixed by a warm-up pass.
//!
//! The step scope is entered by the prefill driver's two loops and, behind
//! [`DECODE_SLOTS_ENV`], by the decode walk's per-step dispatch. The decode half
//! exists because a capture's pinned upload destinations are the decode step's
//! own buffers: a destination that comes from the size-class free list depends on
//! the history before it, so one warm-up pass cannot enumerate the next step's.
//!
//! Four switches:
//!
//! * `DS41F_ALLOC_SLOTS=0` serves a step's allocations from the pool instead of
//!   the position table: the A/B control for the prefill item, in one binary.
//! * `DS41F_DECODE_SLOTS=0` leaves the decode walk on the pool: the A/B control
//!   for the decode upload surface, also in one binary. On by default.
//! * `DS41F_ALLOC_POOL=0` sends every call to the driver: the A/B control for
//!   the class.
//! * `DS41F_ALLOC_CENSUS=1` records what was requested, how large, for how many
//!   steps, and which pointer sequence each step saw. Off by default because it
//!   is bookkeeping inside the measured region; it measured under 1 ms per
//!   prefill forward and 0.6 ms per decode step.
//!
//! Unit tests run with the pool **off** unless they ask for it, so the existing
//! tests that count driver calls keep counting them.

use core::ffi::c_void;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// The pool switch: unset reads the environment, and `0` disables the pool.
pub const ENV: &str = "DS41F_ALLOC_POOL";
/// The position-table switch: `0` serves a step's allocations from the pool.
pub const SLOTS_ENV: &str = "DS41F_ALLOC_SLOTS";
/// The decode walk's switch: `0` leaves its steps on the pool, the pre-item path
/// and the A/B control for this item. On by default, because the upload
/// destinations a capture has to bind are the decode step's own buffers: an
/// address that comes from the pool's free list is a page the warm-up plan can
/// miss.
pub const DECODE_SLOTS_ENV: &str = "DS41F_DECODE_SLOTS";
/// The census switch: `1` records the per-request census.
pub const CENSUS_ENV: &str = "DS41F_ALLOC_CENSUS";
/// The retained-bytes ceiling in MiB. Blocks that do not fit are returned to the
/// driver, so the pool can raise the peak by at most this much.
pub const CAP_ENV: &str = "DS41F_ALLOC_POOL_MB";

/// Default ceiling on retained (free-list) bytes: 8 GiB of a 178 GiB card and far
/// above what the measured steady state retains. A ceiling rather than no
/// ceiling because the pool lives as long as the process, and a peak that keeps
/// growing for a class nothing reuses is the failure mode this bounds.
const DEFAULT_CAP_MIB: usize = 8 * 1024;

/// Requests at or below this size round up to [`SMALL_GRANULARITY`]; above it
/// they round up to [`LARGE_GRANULARITY`].
///
/// Two granularities rather than powers of two: a size class costs at most one
/// granularity of slack, and the shapes this model allocates are a few hundred
/// KiB to a few MiB, so powers of two would waste up to 100% of a block while
/// 64 KiB wastes under 2% of one.
const SMALL_LIMIT: usize = 1 << 20;
const SMALL_GRANULARITY: usize = 512;
const LARGE_GRANULARITY: usize = 64 << 10;

/// Lifetime buckets: how many step boundaries a block survived. The last bucket
/// is "seven or more, or still alive when the region ended".
const LIFE_BUCKETS: usize = 8;

const UNSET: u8 = 0xff;
const OFF: u8 = 0;
const ON: u8 = 1;

static ENABLED: AtomicU8 = AtomicU8::new(UNSET);
static CENSUS_ON: AtomicU8 = AtomicU8::new(UNSET);
static CAP_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The size class a request of `bytes` is served from.
pub fn class_of(bytes: usize) -> usize {
    class_for(bytes, geometric_enabled().then(geometric_limit))
}

/// `class_of` with the geometric classes above `geometric` bytes (`None`: off).
fn class_for(bytes: usize, geometric: Option<usize>) -> usize {
    let bytes = bytes.max(1);
    if geometric.is_some_and(|limit| bytes > limit) {
        return geometric_class(bytes);
    }
    let granularity = if bytes <= SMALL_LIMIT { SMALL_GRANULARITY } else { LARGE_GRANULARITY };
    bytes.div_ceil(granularity) * granularity
}

/// Above this size `DS41F_ALLOC_POOL_GEOMETRIC=1` rounds a request up to a
/// quarter-octave class, so packed prefill dispatches of different row counts (8 x 8048 and
/// 7 x 8048 rows, say) reuse one retained working set instead of one per row count.
const GEOMETRIC_LIMIT: usize = 64 << 20;

fn geometric_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_ALLOC_POOL_GEOMETRIC").as_deref() == Ok("1"))
}

/// Mixed loads (`DS41F_ALLOC_POOL_GEOMETRIC_MIN_MB=<MiB>`, 1..=64, default 64; with
/// `DS41F_ALLOC_POOL_GEOMETRIC=1`): where the geometric classes start. Variable-length prefill
/// buffers are mostly 1-64 MiB ([rows, 5120] bf16 is 10 MB at 1,000 rows); at 64 KiB
/// granularity nearly every row count is a class of its own, so the retained set fills the
/// cap and each new size costs a cudaMalloc and evictions (cudaFree, an implicit sync) inside
/// the dispatch. Quarter-octave classes (at most 25% slack) let the steps reuse blocks.
fn geometric_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| match std::env::var("DS41F_ALLOC_POOL_GEOMETRIC_MIN_MB") {
        Err(_) => GEOMETRIC_LIMIT,
        Ok(text) => match text.trim().parse::<usize>() {
            Ok(mib) if (1..=64).contains(&mib) => mib << 20,
            _ => panic!("DS41F_ALLOC_POOL_GEOMETRIC_MIN_MB must be 1..=64 (MiB)"),
        },
    })
}

/// The smallest of `2^k * {4, 5, 6, 7} / 4` that holds `bytes` (at most 25% above it).
fn geometric_class(bytes: usize) -> usize {
    let base = 1usize << (usize::BITS - 1 - bytes.leading_zeros());
    for quarters in 4..=8 {
        let class = base / 4 * quarters;
        if class >= bytes {
            return class;
        }
    }
    base * 2
}

/// True when the pool serves allocations.
pub fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = test_switch() {
        return on;
    }
    locked_flag(&ENABLED, ENV)
}

static SLOTS: AtomicU8 = AtomicU8::new(UNSET);

/// True when a step's allocations are served from the position table.
pub fn slots_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = test_slots_switch() {
        return on;
    }
    locked_flag(&SLOTS, SLOTS_ENV)
}

static DECODE_SLOTS: AtomicU8 = AtomicU8::new(UNSET);

/// True when the decode walk's steps are served from the position table.
///
/// This is a second switch rather than a use of [`slots_enabled`] because the
/// prefill and the decode are different questions: the prefill's position table
/// arrived with its own, earlier goal, while the decode's exists for the capture's upload
/// surface. Keeping them separable is what makes the decode A/B one binary and
/// one variable, with the prefill arm identical on both sides.
pub fn decode_slots_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = test_decode_slots_switch() {
        return on;
    }
    locked_flag(&DECODE_SLOTS, DECODE_SLOTS_ENV)
}

/// The capacity a slot is created with: **twice** the request, rounded through
/// the pool's size class.
///
/// Twice rather than exactly, because the same role is asked for at different
/// row counts by different layer types: the compressed-KV operand is 256 rows on
/// a ratio-2 consumer and 512 on a ratio-1 one, so an exactly-sized slot would
/// move the address the first time the wider layer ran. The arithmetic is a
/// capacity, not a shape: the buffer the caller receives keeps its own shape and
/// addresses only its own span.
fn slot_capacity(bytes: usize) -> usize {
    class_of(bytes.saturating_mul(2))
}

/// One position in one step: the call site and how many times that site has
/// allocated in this run of the step.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SiteKey {
    workspace: u64,
    step: &'static str,
    file: &'static str,
    line: u32,
    column: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SlotKey {
    site: SiteKey,
    hit: u16,
}

/// One device block owned by one position, for the process's life.
#[derive(Clone, Copy)]
struct Slot {
    ptr: usize,
    /// The block's capacity: `slot_capacity` of the request that created it, or
    /// of the request that last grew it.
    class: usize,
    /// Hand-outs, creations and growths included.
    requests: u64,
    /// The smallest and largest *requested* class this position asked for. When
    /// they differ the position's shape varies by layer type and the slot is
    /// what absorbed it.
    smallest: usize,
    largest: usize,
    /// Hand-outs still outstanding: a slot handed out again while this is above
    /// zero is the `Scratch` case (the previous handle is logically dead but the
    /// owner has not dropped it), counted as a retake.
    live: i32,
    grew: u32,
    retakes: u64,
}

/// One slot growth: a later layer asked for more than the slot's capacity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrowthRow {
    pub step: &'static str,
    /// `file:line`, the position's call site.
    pub site: &'static str,
    pub hit: u16,
    pub from_class: usize,
    pub to_class: usize,
}

/// The position table's counters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlotStats {
    pub enabled: bool,
    /// Distinct positions served.
    pub positions: usize,
    /// Sum of the slots' capacities.
    pub bytes: usize,
    /// Hand-outs, creations and growths included.
    pub requests: u64,
    /// Positions that reached the driver (the first hand-out of a slot).
    pub created: u64,
    /// Hand-outs that did not fit the slot and moved its address.
    pub grew: u64,
    /// Hand-outs of a slot whose previous handle was still alive.
    pub retakes: u64,
    /// `free` calls on a slot pointer (each one a no-op by contract).
    pub releases: u64,
    /// Positions whose requested class varied across layers.
    pub shape_varying: usize,
}

/// One step name's share of the position table, for the manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlotNameRow {
    pub step: &'static str,
    pub positions: usize,
    pub bytes: usize,
    pub requests: u64,
    pub created: u64,
    pub grew: u64,
    pub retakes: u64,
    pub shape_varying: usize,
}

/// True when the per-request census is recorded.
pub fn census_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = test_census_switch() {
        return on;
    }
    locked_flag(&CENSUS_ON, CENSUS_ENV)
}

/// Reads a tri-state switch once and caches it. `0` disables, `1` enables;
/// anything else names the variable rather than guessing.
fn locked_flag(cell: &AtomicU8, name: &str) -> bool {
    let value = cell.load(Ordering::Relaxed);
    if value != UNSET {
        return value == ON;
    }
    let on = match std::env::var(name).ok().as_deref() {
        None | Some("") => true,
        Some("0") | Some("off") | Some("false") => false,
        Some("1") | Some("on") | Some("true") => true,
        Some(other) => panic!("{name} must be 0 or 1, got {other:?}"),
    };
    cell.store(if on { ON } else { OFF }, Ordering::Relaxed);
    on
}

/// The retained-bytes ceiling, from [`CAP_ENV`] or the default.
pub fn cap_bytes() -> usize {
    let cached = CAP_BYTES.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    let mib = match std::env::var(CAP_ENV).ok().as_deref() {
        None | Some("") => DEFAULT_CAP_MIB,
        Some(text) => text
            .parse::<usize>()
            .unwrap_or_else(|_| panic!("{CAP_ENV} must be a whole number of MiB, got {text:?}")),
    };
    let bytes = mib.saturating_mul(1 << 20);
    CAP_BYTES.store(bytes, Ordering::Relaxed);
    bytes
}

#[cfg(test)]
thread_local! {
    /// Test seam: the pool is off inside a `#[cfg(test)]` build unless a test
    /// asks for it, so the tests that count driver calls keep their counts.
    static TEST_POOL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(Some(false)) };
    static TEST_CENSUS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(Some(false)) };
    /// The position table, off in tests unless a test asks for it: the tests
    /// that pin the pool's free-list behaviour must keep seeing it.
    static TEST_SLOTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(Some(false)) };
    /// The decode walk's switch, unset by default so the tests that do not name
    /// it see the delivered default.
    static TEST_DECODE_SLOTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn test_switch() -> Option<bool> {
    TEST_POOL.with(|cell| cell.get())
}

#[cfg(test)]
fn test_census_switch() -> Option<bool> {
    TEST_CENSUS.with(|cell| cell.get())
}

#[cfg(test)]
fn test_slots_switch() -> Option<bool> {
    TEST_SLOTS.with(|cell| cell.get())
}

#[cfg(test)]
fn test_decode_slots_switch() -> Option<bool> {
    TEST_DECODE_SLOTS.with(|cell| cell.get())
}

/// Turns the pool on or off for the calling thread (tests only).
#[cfg(test)]
pub fn set_test_pool(on: Option<bool>) {
    TEST_POOL.with(|cell| cell.set(on));
}

/// Turns the census on or off for the calling thread (tests only).
#[cfg(test)]
pub fn set_test_census(on: Option<bool>) {
    TEST_CENSUS.with(|cell| cell.set(on));
}

/// Turns the position table on or off for the calling thread (tests only).
#[cfg(test)]
pub fn set_test_slots(on: Option<bool>) {
    TEST_SLOTS.with(|cell| cell.set(on));
}

/// Turns the decode walk's position table on or off for the calling thread
/// (tests only).
#[cfg(test)]
pub fn set_test_decode_slots(on: Option<bool>) {
    TEST_DECODE_SLOTS.with(|cell| cell.set(on));
}

/// The two driver calls the pool stands in front of.
///
/// Passed in rather than imported so `cudamem` keeps ownership of the backend
/// table and of the timing that makes the allocation wait a measured class.
pub type RawAlloc = fn(usize) -> Result<*mut c_void, String>;
pub type RawFree = fn(*mut c_void) -> Result<(), String>;

/// The backend's fill operation, used to clear a block before it is handed out
/// again. Passed in for the same reason the allocator and the release are.
///
/// The last argument is the **requesting** source position, not the fill's own
/// caller: `#[track_caller]` does not cross a function pointer, so a fill that
/// asked for its own caller would file every pooled clear under the fill
/// primitive's definition line in the stream audit. The pool already holds the
/// line that asked for the bytes - it is the position table's key - so it passes
/// that line down and the audit keeps the requesting site.
pub type RawFill =
    fn(*mut c_void, u8, usize, &'static core::panic::Location<'static>) -> Result<(), String>;

/// Clears a reused block. See the call site for why a reused block is cleared at
/// all, which is the one place this pool deliberately differs from torch's.
///
/// The count of these calls is kept for the test that pins the saving: one
/// hand-out, one clear, whatever the caller's constructor then does with it.
///
/// `at` is the line that asked for the bytes, carried across the fill's function
/// pointer so the stream audit can name it (see [`RawFill`]).
fn clear_block(
    ptr: usize,
    class: usize,
    fill: RawFill,
    at: &'static core::panic::Location<'static>,
) -> Result<(), String> {
    #[cfg(test)]
    CLEARS.fetch_add(1, Ordering::Relaxed);
    fill(ptr as *mut c_void, 0, class, at)
}

/// Clears the pool has issued since the last [`reset_counters`] (tests only).
#[cfg(test)]
static CLEARS: AtomicUsize = AtomicUsize::new(0);

/// How many clears the pool has issued on this build (tests only).
#[cfg(test)]
pub fn clears() -> usize {
    CLEARS.load(Ordering::Relaxed)
}

/// What the allocation path did to the span it handed out.
///
/// The pool is the only party that knows whether the bytes a request receives are
/// already zero: a block taken off a free list or out of a position slot was
/// cleared by the pool over (at least) the requested span, while a fresh driver
/// allocation was not - `cudaMalloc` reads as zero on this driver by luck rather
/// than by contract. [`Handout::cleared`] carries that fact to the constructor, so
/// a buffer named `zeros` does not queue the same `cudaMemset` a second time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Handout {
    /// The block the request was served from.
    pub ptr: *mut c_void,
    /// Bytes from `ptr` the pool has just written to zero: `0` when nothing was
    /// cleared (a fresh driver allocation, a pool that is off, or a caller that
    /// declared it overwrites the span itself), the requested span for a position
    /// slot, and the whole size class for a free-list block, which is a superset
    /// of the request.
    pub cleared: usize,
}

impl Handout {
    /// The report for a hand-out nothing was cleared for.
    pub const NONE: Handout = Handout { ptr: core::ptr::null_mut(), cleared: 0 };
}

thread_local! {
    /// The report of the most recent [`alloc`] on this thread.
    ///
    /// Out of band because the caller that needs it is `Buffer`, which reaches
    /// the pool through `cudamem::alloc` - the layer that owns the driver call and
    /// its timing - and that function returns the pointer alone. Read it with
    /// [`take_handout`] immediately after the allocation returns.
    static LAST_HANDOUT: std::cell::Cell<Handout> = const { std::cell::Cell::new(Handout::NONE) };
    /// Whether the next allocation's caller overwrites the whole span. See
    /// [`without_clear`].
    static OVERWRITE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Takes the report of the most recent allocation on this thread, leaving
/// [`Handout::NONE`] behind.
///
/// Taking rather than reading is the safety property: the report describes one
/// hand-out, and a stale "already zero" is the only error this mechanism can make.
/// A second reader gets `cleared: 0` and clears, which is the old path.
pub fn take_handout() -> Handout {
    LAST_HANDOUT.with(|cell| cell.replace(Handout::NONE))
}

/// Records the report of the hand-out [`alloc`] is about to return.
fn note_handout(handout: Handout) {
    LAST_HANDOUT.with(|cell| cell.set(handout));
}

/// Arms [`Overwrite`] for the next allocation, and returns the guard that disarms
/// it.
///
/// For a caller whose own writer covers every byte of the span before anybody can
/// read it (`Buffer::from_bytes`, and the decode sites that upload a whole index
/// table). The next allocation hands its block out uncleared and reports
/// `cleared: 0`; every other part of the path is unchanged. The block's bytes are
/// the caller's responsibility from that moment, so the declaration is only sound
/// for a writer that provably covers the span: a site that writes less than the
/// span, or reads it first, must not use this. Neither must a layout whose padding
/// a consumer addresses by stride: the padding lies outside the span an upload can
/// assert it wrote, and the clear is what keeps it zero (see the call site of the
/// size-class clear for the layouts that read padding).
///
/// A guard rather than a closure so the caller can keep the allocation call
/// itself transparent: `#[track_caller]` does not cross a closure, and the line
/// that asks for the bytes is the position table's key.
pub fn without_clear() -> Overwrite {
    OVERWRITE.with(|flag| flag.set(true));
    Overwrite(())
}

/// The guard [`without_clear`] returns. Disarms the mark when it drops, so a
/// caller that ends up allocating nothing cannot leave it armed for an unrelated
/// request; the mark is one-shot in any case, consumed by the first allocation.
pub struct Overwrite(());

impl Drop for Overwrite {
    fn drop(&mut self) {
        OVERWRITE.with(|flag| flag.set(false));
    }
}

/// One size class's share of the census.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClassRow {
    /// The rounded block size this class serves.
    pub class_bytes: usize,
    /// Requests served from this class.
    pub requests: u64,
    /// Requests that had to call the driver because the class was empty.
    pub fresh: u64,
    /// Sum of the requested (unrounded) bytes.
    pub bytes: u64,
    /// Highest number of blocks of this class alive at one instant.
    pub peak_live: u64,
}

/// One step's allocation fingerprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepRow {
    pub layer: usize,
    pub step: &'static str,
    pub requests: u64,
    pub fresh: u64,
    pub fresh_bytes: usize,
    /// A rolling hash of the (class, pointer) sequence this step allocated, in
    /// order. Two steps of the same name in different layers doing the same work
    /// must produce the same hash: that is what "the addresses did not move"
    /// means, and it is the property capture needs.
    pub hash: u64,
    /// The same roll over the **requested** classes alone: the shape sequence,
    /// with the pointer taken out. A name whose `shape_hash` differs between
    /// layers hands the same addresses to operands of different sizes.
    pub shape_hash: u64,
}

/// One step name's fingerprint history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NameRow {
    pub name: &'static str,
    /// Layers that ran this step.
    pub layers: usize,
    /// Distinct (class, pointer) fingerprints among the compared layers.
    pub distinct_hashes: usize,
    /// True when every compared layer produced the same fingerprint.
    pub stable: bool,
    /// Distinct requested-class fingerprints among the compared layers.
    pub distinct_shape_hashes: usize,
    /// True when every compared layer asked for the same sizes.
    pub shapes_stable: bool,
}

/// How stable the per-step pointer sequences were.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stability {
    /// Step names with at least three layers: two of warm-up, one or more
    /// compared.
    pub checked: usize,
    /// Of those, the number whose per-layer fingerprint is identical.
    pub stable: usize,
    /// Step names whose fingerprint differs between layers. Always empty for a
    /// pooled steady state; a name here is a step whose addresses move.
    pub unstable: usize,
    /// Step names whose requested-size sequence is identical in every compared
    /// layer. `stable` above is the item's counter; this one is the stricter
    /// question, and it is the one a captured descriptor would still have to
    /// answer when a slot absorbed a shape change.
    pub shapes_stable: usize,
    pub shapes_unstable: usize,
    /// Every name that was compared, sorted, so a reader can tell the steps whose
    /// shapes are layer-invariant from the ones whose shapes are not.
    pub names: Vec<NameRow>,
}

/// Everything the census recorded.
#[derive(Debug, Clone, Default)]
pub struct Census {
    pub enabled: bool,
    pub requests: u64,
    pub fresh: u64,
    /// Requests that arrived outside any step bracket.
    pub unstepped_requests: u64,
    pub requested_bytes: u64,
    pub retained_bytes: usize,
    pub cap_bytes: usize,
    pub classes: Vec<ClassRow>,
    /// Lifetime histogram: index `i` counts blocks released `i` step boundaries
    /// after they were allocated, the last index meaning seven or more.
    pub life: [u64; LIFE_BUCKETS],
    pub steps: Vec<StepRow>,
    pub stability: Stability,
    pub slots: SlotStats,
    pub slot_names: Vec<SlotNameRow>,
    pub growths: Vec<GrowthRow>,
}

/// A snapshot of the pool's own counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub enabled: bool,
    /// Requests served, hit or miss.
    pub requests: u64,
    /// Requests that called the driver.
    pub fresh: u64,
    /// Requests served from the free list.
    pub reused: u64,
    /// Releases returned to the driver because the ceiling was reached.
    pub evicted: u64,
    /// Bytes currently on the free list.
    pub retained_bytes: usize,
    /// Bytes currently handed out.
    pub live_bytes: usize,
    /// Retained plus live: the pool's whole footprint.
    pub reserved_bytes: usize,
    /// Highest `reserved_bytes` seen.
    pub peak_reserved_bytes: usize,
    /// Blocks on the free list.
    pub free_blocks: usize,
    /// Size classes the pool has served.
    pub classes: usize,
    pub cap_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct ClassStat {
    requests: u64,
    fresh: u64,
    bytes: u64,
    live: u64,
    peak_live: u64,
}

#[derive(Debug, Clone, Copy)]
struct StepAcc {
    layer: usize,
    step: &'static str,
    requests: u64,
    fresh: u64,
    fresh_bytes: usize,
    hash: u64,
    /// A rolling hash of the **requested** class sequence, with no pointer in it:
    /// when this differs between layers the step's operand sizes vary and it was
    /// the slot, not the shape, that made the address sequence repeat.
    shape_hash: u64,
}

struct Inner {
    /// Rounded size -> freed blocks, last in first out.
    free: HashMap<usize, Vec<usize>>,
    /// `DS41F_ALLOC_POOL_WORKSPACE_FREE=1`: blocks released inside a graph
    /// workspace, kept for that workspace only, keyed by (workspace, class).
    ws_free: HashMap<(u64, usize), Vec<usize>>,
    /// Pointer -> (class, step ordinal it was handed out in, owned by the pool).
    live: HashMap<usize, (usize, u32, bool)>,
    retained: usize,
    live_bytes: usize,
    peak_reserved: usize,
    requests: u64,
    fresh: u64,
    reused: u64,
    evicted: u64,
    classes: HashMap<usize, ClassStat>,
    life: [u64; LIFE_BUCKETS],
    ordinal: u32,
    step_acc: Option<StepAcc>,
    steps: Vec<StepRow>,
    unstepped_requests: u64,
    /// The position table: one slot per (step, call site, hit).
    slots: HashMap<SlotKey, Slot>,
    /// Every pointer the position table owns, current or retired. `free` on one
    /// of these is a no-op.
    slot_ptrs: HashMap<usize, SlotKey>,
    /// How many times each call site has allocated in the current run of each
    /// step: the hit index of the next slot.
    site_hits: HashMap<SiteKey, u16>,
    slot_requests: u64,
    slot_created: u64,
    slot_grew: u64,
    slot_retakes: u64,
    slot_releases: u64,
    slot_bytes: usize,
    growths: Vec<GrowthRow>,
}

impl Inner {
    fn new() -> Self {
        Self {
            free: HashMap::new(),
            ws_free: HashMap::new(),
            live: HashMap::new(),
            retained: 0,
            live_bytes: 0,
            peak_reserved: 0,
            requests: 0,
            fresh: 0,
            reused: 0,
            evicted: 0,
            classes: HashMap::new(),
            life: [0; LIFE_BUCKETS],
            ordinal: 0,
            step_acc: None,
            steps: Vec::new(),
            unstepped_requests: 0,
            slots: HashMap::new(),
            slot_ptrs: HashMap::new(),
            site_hits: HashMap::new(),
            slot_requests: 0,
            slot_created: 0,
            slot_grew: 0,
            slot_retakes: 0,
            slot_releases: 0,
            slot_bytes: 0,
            growths: Vec::new(),
        }
    }

    fn reserved(&self) -> usize {
        self.retained + self.live_bytes
    }

    fn note_reserved(&mut self) {
        let reserved = self.reserved();
        if reserved > self.peak_reserved {
            self.peak_reserved = reserved;
        }
    }

    /// Files one request into the census, in the step it arrived in.
    fn note_request(&mut self, class: usize, ptr: usize, fresh: bool) {
        self.requests += 1;
        if fresh {
            self.fresh += 1;
        }
        let Some(acc) = self.step_acc.as_mut() else {
            self.unstepped_requests += 1;
            return;
        };
        acc.requests += 1;
        acc.hash = mix(acc.hash, class, ptr);
        if fresh {
            acc.fresh += 1;
            acc.fresh_bytes += class;
        }
    }

    /// Files one request's **requested** class into the step's shape sequence.
    fn note_shape(&mut self, request_class: usize) {
        if let Some(acc) = self.step_acc.as_mut() {
            acc.shape_hash = acc
                .shape_hash
                .rotate_left(7)
                ^ (request_class as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    /// Files one release: its lifetime bucket and its class's live count.
    fn note_release(&mut self, class: usize, alloc_ordinal: u32) {
        if let Some(stat) = self.classes.get_mut(&class) {
            stat.live = stat.live.saturating_sub(1);
        }
        let survived = self.ordinal.saturating_sub(alloc_ordinal) as usize;
        self.life[survived.min(LIFE_BUCKETS - 1)] += 1;
    }
}

fn state() -> &'static Mutex<Inner> {
    static STATE: OnceLock<Mutex<Inner>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(Inner::new()))
}

/// A poisoned pool is still structurally consistent: no panic happens while the
/// lock is held, and every mutation is a single statement on the maps. So the
/// lock is taken through the poisoning rather than turning a measurement run
/// into a process abort.
fn inner() -> MutexGuard<'static, Inner> {
    state().lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Mixes one (class, pointer) pair into a step's fingerprint.
fn mix(hash: u64, class: usize, ptr: usize) -> u64 {
    let mut h = hash.rotate_left(7) ^ (class as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= (ptr as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    h ^= h >> 29;
    h
}

// ---------------------------------------------------------------------------
// the step scope: which position is allocating
// ---------------------------------------------------------------------------

thread_local! {
    /// The steps currently executing on this thread. A stack rather than one
    /// slot because `execute_row` reaches `execute` (and the tail loop reaches
    /// `execute` directly); nesting the same step must not restart the hit
    /// counters, so only the outermost entry opens a run.
    static STEP_STACK: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
    /// Depth of [`outside_slots`]. While it is non-zero, [`current_step`] is
    /// `None`, so allocations take the pool's size-class path and the position
    /// table never sees them.
    static OUTSIDE_SLOTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static GRAPH_WORKSPACE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Depth of [`enter_prefill_transient`].
    static PREFILL_TRANSIENT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `DS41F_R11_PREFILL_TRANSIENT_ZEROS=1` (default off): the packed prefill layer walk's
/// per-layer intermediates are transient like a decode step's (DeepInfer's `torch.empty`), but
/// the prefill driver never enters the position table, so [`current_step_name`] cannot say so.
pub fn prefill_transient_zeros_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R11_PREFILL_TRANSIENT_ZEROS").as_deref() == Ok("1"))
}

/// Guard of one prefill layer's transient scope; see [`enter_prefill_transient`].
pub struct PrefillTransient(bool);

impl Drop for PrefillTransient {
    fn drop(&mut self) {
        if self.0 {
            PREFILL_TRANSIENT.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
}

/// Marks a packed prefill layer's allocations as transient while the switch is on (a no-op
/// otherwise). Buffers built inside [`outside_slots`] (caches, rings, segment owners) are not.
pub fn enter_prefill_transient() -> PrefillTransient {
    enter_transient(prefill_transient_zeros_enabled())
}

/// `DS41F_R11_DECODE_TRANSIENT_ZEROS=1` (default off): the same for a batched decode
/// layer. The captured-text Engram decode never enters the position table's step scope, so
/// its per-layer intermediates were cleared and the clears became graph memset nodes.
pub fn enter_decode_transient() -> PrefillTransient {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    enter_transient(*ENABLED.get_or_init(|| std::env::var("DS41F_R11_DECODE_TRANSIENT_ZEROS").as_deref() == Ok("1")))
}

fn enter_transient(on: bool) -> PrefillTransient {
    if on {
        PREFILL_TRANSIENT.with(|depth| depth.set(depth.get() + 1));
    }
    PrefillTransient(on)
}

/// Whether a new buffer is a step-scoped intermediate: inside a decode step's scope, or inside a
/// packed prefill layer under [`enter_prefill_transient`], and never inside [`outside_slots`].
pub fn transient_allocation() -> bool {
    current_step().is_some()
        || (PREFILL_TRANSIENT.with(std::cell::Cell::get) > 0 && OUTSIDE_SLOTS.with(|depth| depth.get() == 0))
}

pub(crate) fn graph_workspace() -> u64 {
    GRAPH_WORKSPACE.with(std::cell::Cell::get)
}

pub(crate) fn in_graph_workspace<T>(id: u64, run: impl FnOnce() -> T) -> T {
    struct Restore(u64);
    impl Drop for Restore {
        fn drop(&mut self) {
            GRAPH_WORKSPACE.with(|active| active.set(self.0));
        }
    }
    let _restore = Restore(GRAPH_WORKSPACE.with(|active| active.replace(id)));
    run()
}

pub(crate) fn graph_slot_identity() -> Vec<(usize, usize)> {
    let workspace = graph_workspace();
    let pool = inner();
    let mut addresses: Vec<_> = pool.slots.iter()
        .filter(|(key, _)| key.site.workspace == workspace)
        .map(|(_, slot)| (slot.ptr, slot.class))
        .collect();
    addresses.sort_unstable();
    addresses
}

/// Runs `body` with the position table bypassed.
///
/// For a buffer that outlives the layer that first asked for it. The table's
/// contract is that a position's block may be cleared and reused by the next
/// layer's request at the same call site, which is sound only while the previous
/// owner dropped the handle (the per-layer intermediates it was built for). A
/// resident table is still live, so the same block would be handed to another
/// resident table built at that site, aliasing two live buffers. Allocating on
/// the size-class pool instead gives each an address that cannot be re-handed
/// while it is alive; the buffer's upload destinations stay stable for a capture
/// because a resident is built once, at setup or on the first step.
pub fn outside_slots<T>(body: impl FnOnce() -> T) -> T {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            OUTSIDE_SLOTS.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    OUTSIDE_SLOTS.with(|depth| depth.set(depth.get() + 1));
    let _pop = Pop;
    body()
}

/// Marks the steps whose allocations the position table serves.
///
/// Entered by the prefill driver around each step. A no-op when the position
/// table is off (`DS41F_ALLOC_SLOTS=0`), so the control arm of the A/B is the
/// same binary with one variable changed.
pub struct StepScope {
    outermost: bool,
}

/// Enters one step; the returned guard leaves it when dropped.
pub fn enter_step(step: &'static str) -> StepScope {
    let outermost = STEP_STACK.with(|stack| {
        let mut stack = stack.borrow_mut();
        let outermost = stack.is_empty();
        stack.push(step);
        outermost
    });
    if outermost && slots_enabled() {
        // Each run of a step numbers its allocations from zero, so the hit index
        // of a call site means "the k-th time this position allocated in this
        // layer", which is the same in every layer. A run that abandoned early
        // still starts from zero: the counters are per run, not per forward.
        inner().site_hits.clear();
    }
    StepScope { outermost }
}

impl Drop for StepScope {
    fn drop(&mut self) {
        STEP_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            stack.pop();
        });
        let _ = self.outermost;
    }
}

/// The step whose allocations the position table is serving, if any.
fn current_step() -> Option<&'static str> {
    if OUTSIDE_SLOTS.with(|depth| depth.get() > 0) {
        return None;
    }
    STEP_STACK.with(|stack| stack.borrow().last().copied())
}

/// The step name the allocator is currently serving, for the pin-plan census.
///
/// It is public beside the allocator because a destination's provenance is half
/// of what a capture needs to know about it: a pointer allocated inside a step
/// belongs to that step's position set, while one allocated outside every step
/// is a setup-time buffer whose address is fixed by when it was created.
pub fn current_step_name() -> Option<&'static str> {
    current_step()
}

/// What kind of allocation a destination pointer is.
///
/// The three classes are the capture's vocabulary, not the allocator's:
///
/// * `Slot`: the pointer belongs to one position in the position table, so it is
///   a function of `(step, call site, hit)` and not of the history before it.
/// * `Pool`: the pointer is a block the size-class pool has handed out but the
///   position table does not own, so its address came from a free list and
///   depends on what ran before it.
/// * `Outside`: neither; the driver or a pre-pool owner allocated it, and its
///   address is fixed by that allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerKind {
    Slot,
    Pool,
    Outside,
}

impl PointerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            PointerKind::Slot => "slot",
            PointerKind::Pool => "pool",
            PointerKind::Outside => "outside",
        }
    }
}

/// Classifies one destination pointer. See [`PointerKind`].
pub fn pointer_kind(ptr: *mut c_void) -> PointerKind {
    let pool = inner();
    let address = ptr as usize;
    if pool.slot_ptrs.contains_key(&address) {
        PointerKind::Slot
    } else if pool.live.contains_key(&address) {
        PointerKind::Pool
    } else {
        PointerKind::Outside
    }
}

/// True when the pool or the position table still owns `ptr` at this moment.
///
/// The pin-plan census uses it to tell a per-call destination (allocated and
/// released inside the pass) from a buffer that is retained across steps: the
/// first is still live when a step's scratch is dropped, the second is not.
pub fn pointer_live(ptr: *mut c_void) -> bool {
    let pool = inner();
    let address = ptr as usize;
    pool.live.contains_key(&address)
}

/// The hit index of one call site in the current run of its step.
fn next_hit(pool: &mut Inner, site: SiteKey) -> u16 {
    let entry = pool.site_hits.entry(site).or_insert(0);
    let hit = *entry;
    *entry = entry.saturating_add(1);
    hit
}

/// Allocates through the pool, falling back to `raw` (the driver) on a miss.
///
/// `raw` is the timed driver call, so a pool hit is not charged to the
/// allocation-wait class at all: that class keeps meaning "the host blocked in
/// `cudaMalloc`/`cudaFree`", which is what the acceptance compares. `fill` is the
/// backend's clear, used on a hit for the reason written at that branch.
///
/// `site` is the caller's source position. Inside a step it is half of the slot
/// key; outside one the request takes the pool's path unchanged.
///
/// The pointer is the return value because this is the function `cudamem::alloc`
/// calls; what was cleared on the way is left for [`take_handout`].
pub fn alloc(
    bytes: usize,
    site: &'static core::panic::Location<'static>,
    raw: RawAlloc,
    fill: RawFill,
) -> Result<*mut c_void, String> {
    let handout = alloc_reported(bytes, site, raw, fill)?;
    note_handout(handout);
    Ok(handout.ptr)
}

/// [`alloc`] with the report, for the pool to file before it returns the pointer.
fn alloc_reported(
    bytes: usize,
    site: &'static core::panic::Location<'static>,
    raw: RawAlloc,
    fill: RawFill,
) -> Result<Handout, String> {
    // The caller's declaration that its own writer covers the span. Consumed
    // here, and one-shot, so an unrelated request cannot inherit it.
    let overwritten = OVERWRITE.with(|flag| flag.replace(false));
    let class = class_of(bytes);
    if let Some(step) = current_step() {
        if slots_enabled() {
            return alloc_slot(step, site, bytes, class, overwritten, raw, fill);
        }
    }
    let census = census_enabled();
    if !enabled() {
        let out = raw(bytes)?;
        if census {
            let mut pool = inner();
            let ptr = out as usize;
            // Not owned by the pool, so it is not part of the pool's footprint:
            // `live_bytes` counts only blocks the pool would have to hold.
            let ordinal = pool.ordinal;
            pool.live.insert(ptr, (class, ordinal, false));
            pool.note_request(class, ptr, true);
            pool.note_shape(class);
            let stat = pool.classes.entry(class).or_default();
            stat.requests += 1;
            stat.fresh += 1;
            stat.bytes += bytes as u64;
            stat.live += 1;
            stat.peak_live = stat.peak_live.max(stat.live);
            pool.note_reserved();
        }
        return Ok(Handout { ptr: out, cleared: 0 });
    }
    let mut pool = inner();
    // A graph workspace first takes back the blocks it released itself (its warm
    // walk's), so another workspace's allocations between its warm walk and its capture
    // (the draft step between two verify steps, another verify bucket) cannot take them.
    let workspace = if workspace_free_enabled() { graph_workspace() } else { 0 };
    let reused = match (workspace != 0)
        .then(|| pool.ws_free.get_mut(&(workspace, class)).and_then(Vec::pop))
        .flatten()
    {
        Some(ptr) => Some(ptr),
        None => match pool.free.get_mut(&class) {
            Some(blocks) => blocks.pop(),
            None => None,
        },
    };
    if let Some(ptr) = reused {
        // The block is ours again: move it off the free list and into the live
        // set, then clear it before the caller sees it.
        //
        // Clearing is not what torch does, and it is the one place this port has
        // to differ: several layouts rely on their padding reading as zero - the
        // MLA index row is padded to the 32-byte access width and its comment
        // says the padding "stays zero" (`MlaPlan::build_with_q`), and the
        // scale-factor views carry a pitch the entries address by stride. A
        // fresh `cudaMalloc` reads as zero on this driver by luck rather than by
        // contract; a reused block would carry the previous owner's bytes. The
        // measured price of clearing is one write of the block per reuse, and
        // the alternative is a plausible wrong answer instead of a fault, which
        // is the failure mode this round has to rule out rather than trade with.
        pool.reused += 1;
        pool.retained = pool.retained.saturating_sub(class);
        let ordinal = pool.ordinal;
        pool.live.insert(ptr, (class, ordinal, true));
        pool.live_bytes += class;
        if census {
            pool.note_request(class, ptr, false);
            pool.note_shape(class);
            let stat = pool.classes.entry(class).or_default();
            stat.requests += 1;
            stat.bytes += bytes as u64;
            stat.live += 1;
            stat.peak_live = stat.peak_live.max(stat.live);
        }
        pool.note_reserved();
        drop(pool);
        if overwritten || graph_no_clear() {
            if !overwritten && graph_poison() {
                fill(ptr as *mut c_void, POISON, class, site)?;
            }
            // The caller's own writer covers every byte of the span, so the block
            // goes out as it is and the report says so (see [`without_clear`]).
            return Ok(Handout { ptr: ptr as *mut c_void, cleared: 0 });
        }
        // Outside the lock: the fill is a queued device operation, but it is a
        // driver call and nothing else needs the pool while it is issued.
        clear_block(ptr, class, fill, site)?;
        return Ok(Handout { ptr: ptr as *mut c_void, cleared: class });
    }
    // A miss: the driver call happens outside the lock, because it is the one
    // call that can block for milliseconds and nothing else needs the pool while
    // it does. The driver is asked for the **class** size and not the requested
    // one: the block belongs to the class from this moment, a later request in
    // the same class may be larger than this one was, and the clear on reuse
    // writes the class. Asking for `bytes` made a 300-byte allocation hold a
    // 512-byte request, and the clear that followed failed with
    // `cudaMemset ... error 1` inside the next layer's step.
    drop(pool);
    let out = raw(class)?;
    let mut pool = inner();
    let ptr = out as usize;
    let ordinal = pool.ordinal;
    pool.live.insert(ptr, (class, ordinal, true));
    pool.live_bytes += class;
    if census {
        pool.note_request(class, ptr, true);
        pool.note_shape(class);
        let stat = pool.classes.entry(class).or_default();
        stat.requests += 1;
        stat.fresh += 1;
        stat.bytes += bytes as u64;
        stat.live += 1;
        stat.peak_live = stat.peak_live.max(stat.live);
    }
    pool.note_reserved();
    // A fresh block: the driver hands back memory nothing has written, so the
    // report says no byte of it is zero (see `Handout::cleared`).
    Ok(Handout { ptr: out, cleared: 0 })
}

/// Serves one request from the position table: the slot for this
/// `(step, call site, hit)`, created on first use and never returned.
///
/// The block is cleared over the **requested** span (not the slot's capacity, and
/// not the class) because that span is exactly what the caller's descriptor can
/// address; clearing less would leave the previous layer's bytes in the padding
/// several layouts read by stride, and clearing the whole capacity would write
/// twice the bytes for nothing. A hand-out whose caller declared it overwrites
/// the span is not cleared at all, and the report says so.
fn alloc_slot(
    step: &'static str,
    site: &'static core::panic::Location<'static>,
    bytes: usize,
    request_class: usize,
    overwritten: bool,
    raw: RawAlloc,
    fill: RawFill,
) -> Result<Handout, String> {
    let site_key = SiteKey {
        workspace: graph_workspace(), step, file: site.file(), line: site.line(), column: site.column(),
    };
    let census = census_enabled();
    let mut pool = inner();
    let hit = next_hit(&mut pool, site_key);
    let key = SlotKey { site: site_key, hit };
    if let Some(slot) = pool.slots.get(&key).copied() {
        if bytes <= slot.class {
            // A hit: mark the hand-out, file it, and clear the block outside the
            // lock (the clear is a queued device operation).
            pool.slot_requests += 1;
            let retake = slot.live > 0;
            if retake {
                // The previous layer's handle for this position is still alive
                // on the host (a `Scratch` entry is only replaced when the step
                // inserts the new buffer). That is safe under stream order: every
                // reader of the old bytes was launched before this layer's step,
                // so the clear and the writes that follow are queued after them.
                // Counted, because it is the exact shape a capture's "slot reused
                // before its consumer finished" would take if the ordering
                // argument were wrong.
                pool.slot_retakes += 1;
            }
            if census {
                pool.note_request(slot.class, slot.ptr, false);
                pool.note_shape(request_class);
                let stat = pool.classes.entry(slot.class).or_default();
                stat.requests += 1;
                stat.bytes += bytes as u64;
            }
            if let Some(slot) = pool.slots.get_mut(&key) {
                slot.requests += 1;
                slot.smallest = slot.smallest.min(request_class);
                slot.largest = slot.largest.max(request_class);
                slot.live += 1;
                if retake {
                    slot.retakes += 1;
                }
            }
            pool.note_reserved();
            drop(pool);
            if overwritten || graph_no_clear() {
                if !overwritten && graph_poison() {
                    fill(slot.ptr as *mut c_void, POISON, bytes, site)?;
                }
                // The caller's writer covers the span (see [`without_clear`]).
                return Ok(Handout { ptr: slot.ptr as *mut c_void, cleared: 0 });
            }
            clear_block(slot.ptr, bytes, fill, site)?;
            return Ok(Handout { ptr: slot.ptr as *mut c_void, cleared: bytes });
        }
        // A growth: a later layer asks for more than the slot's capacity. The
        // old block is retired, not freed (a handle may still point at it), and
        // the address moves, which the stability counter then shows.
        let capacity = slot_capacity(bytes);
        drop(pool);
        let out = raw(capacity)?;
        let mut pool = inner();
        let ptr = out as usize;
        let ordinal = pool.ordinal;
        pool.live.insert(ptr, (capacity, ordinal, true));
        pool.live_bytes += capacity;
        pool.slot_bytes += capacity;
        pool.slot_ptrs.insert(ptr, key);
        pool.slot_requests += 1;
        pool.slot_grew += 1;
        if census {
            pool.note_request(capacity, ptr, true);
            pool.note_shape(request_class);
            let stat = pool.classes.entry(capacity).or_default();
            stat.requests += 1;
            stat.fresh += 1;
            stat.bytes += bytes as u64;
            stat.live += 1;
            stat.peak_live = stat.peak_live.max(stat.live);
        }
        let mut growth = None;
        if let Some(slot) = pool.slots.get_mut(&key) {
            growth = Some((slot.class, capacity));
            slot.ptr = ptr;
            slot.class = capacity;
            slot.requests += 1;
            slot.smallest = slot.smallest.min(request_class);
            slot.largest = slot.largest.max(request_class);
            slot.live += 1;
            slot.grew += 1;
        }
        if let Some((from_class, to_class)) = growth {
            pool.growths.push(GrowthRow {
                step,
                site: site_label(site),
                hit,
                from_class,
                to_class,
            });
        }
        pool.note_reserved();
        // A grown slot is a fresh driver block: nothing has written it, so the
        // report says no byte of it is zero.
        return Ok(Handout { ptr: out, cleared: 0 });
    }
    // A creation: the position's first hand-out, and the only driver call this
    // position will ever make.
    let capacity = slot_capacity(bytes);
    drop(pool);
    let out = raw(capacity)?;
    let mut pool = inner();
    let ptr = out as usize;
    let ordinal = pool.ordinal;
    pool.slots.insert(
        key,
        Slot {
            ptr,
            class: capacity,
            requests: 1,
            smallest: request_class,
            largest: request_class,
            live: 1,
            grew: 0,
            retakes: 0,
        },
    );
    pool.slot_ptrs.insert(ptr, key);
    pool.live.insert(ptr, (capacity, ordinal, true));
    pool.live_bytes += capacity;
    pool.slot_bytes += capacity;
    pool.slot_requests += 1;
    pool.slot_created += 1;
    if census {
        pool.note_request(capacity, ptr, true);
        pool.note_shape(request_class);
        let stat = pool.classes.entry(capacity).or_default();
        stat.requests += 1;
        stat.fresh += 1;
        stat.bytes += bytes as u64;
        stat.live += 1;
        stat.peak_live = stat.peak_live.max(stat.live);
    }
    pool.note_reserved();
    Ok(Handout { ptr: out, cleared: 0 })
}

/// `file:line` for the manifest, built once per call site.
fn site_label(site: &'static core::panic::Location<'static>) -> &'static str {
    static LABELS: OnceLock<Mutex<HashMap<(&'static str, u32, u32), &'static str>>> = OnceLock::new();
    let labels = LABELS.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (site.file(), site.line(), site.column());
    if let Some(label) = labels.lock().ok().and_then(|map| map.get(&key).copied()) {
        return label;
    }
    let file = site.file();
    let short = file.rsplit(['/', '\\']).next().unwrap_or(file);
    let label: &'static str = Box::leak(format!("{short}:{}", site.line()).into_boxed_str());
    if let Ok(mut map) = labels.lock() {
        map.insert(key, label);
    }
    label
}

/// Releases a block to the pool, or to `raw` when the pool does not own it or
/// the retained ceiling is reached.
pub fn free(ptr: *mut c_void, raw: RawFree) -> Result<(), String> {
    let address = ptr as usize;
    let census = census_enabled();
    let mut pool = inner();
    if let Some(key) = pool.slot_ptrs.get(&address).copied() {
        // A slot's block belongs to its position for the process's life. A handle
        // that outlives its step (the layer-boundary buffers, the `s10` q_b
        // cache) must not be able to release bytes the next layer is already
        // writing, so this is a no-op by contract and a counter for the report.
        pool.slot_releases += 1;
        if let Some(slot) = pool.slots.get_mut(&key) {
            if slot.ptr == address {
                slot.live = slot.live.saturating_sub(1);
            }
        }
        return Ok(());
    }
    let Some((class, alloc_ordinal, owned)) = pool.live.remove(&address) else {
        // Not ours: allocated before the pool was enabled, or by the vendor. The
        // driver is the only owner, so ask it.
        drop(pool);
        return raw(ptr);
    };
    if owned {
        pool.live_bytes = pool.live_bytes.saturating_sub(class);
    }
    if census {
        pool.note_release(class, alloc_ordinal);
    }
    if !owned {
        drop(pool);
        return raw(ptr);
    }
    let workspace = if workspace_free_enabled() { graph_workspace() } else { 0 };
    if workspace != 0 {
        // Kept for the releasing workspace regardless of the ceiling: a capture that
        // cannot find its warm walk's block fails with CUDA error 900.
        pool.retained += class;
        pool.ws_free.entry((workspace, class)).or_default().push(address);
        return Ok(());
    }
    if pool.retained + class <= cap_bytes() {
        pool.retained += class;
        pool.free.entry(class).or_default().push(address);
        return Ok(());
    }
    // A packed prefill frees multi-GiB blocks that fill the ceiling; with the
    // default policy every later small block then goes to the driver, so a decode graph's
    // capture finds no block its warm walk released (CUDA error 900). `DS41F_ALLOC_POOL_EVICT_LARGEST=1`
    // evicts retained blocks larger than this one, largest first, until it fits. Never
    // inside a capture, where the driver free is not allowed.
    if evict_largest_enabled() && !crate::cudamem::capture_active() {
        let cap = cap_bytes();
        let mut larger: Vec<usize> = pool.free.keys().copied().filter(|&size| size > class).collect();
        larger.sort_unstable_by(|a, b| b.cmp(a));
        let mut victims = Vec::new();
        'evict: for size in larger {
            while pool.retained + class > cap {
                let Some(list) = pool.free.get_mut(&size) else { break };
                let Some(victim) = list.pop() else { break };
                if list.is_empty() {
                    pool.free.remove(&size);
                }
                pool.retained -= size;
                pool.evicted += 1;
                victims.push(victim);
            }
            if pool.retained + class <= cap {
                break 'evict;
            }
        }
        let fits = pool.retained + class <= cap;
        if fits {
            pool.retained += class;
            pool.free.entry(class).or_default().push(address);
        } else {
            pool.evicted += 1;
        }
        drop(pool);
        for victim in victims {
            raw(victim as *mut c_void)?;
        }
        return if fits { Ok(()) } else { raw(ptr) };
    }
    pool.evicted += 1;
    drop(pool);
    raw(ptr)
}

/// Diagnostic (`DS41F_R11_GRAPH_NO_CLEAR=1`, default off): inside a graph workspace
/// (the verify and draft graphs' walks) a reused block goes out uncleared, as torch's
/// `torch.empty` does in DeepInfer's graphs. Constructors that need zeros still clear
/// (the report says nothing was cleared). Measures what the per-step clears cost; the
/// padding-reads-zero layouts above are why it is not the default.
fn graph_no_clear() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    static ALL: OnceLock<bool> = OnceLock::new();
    // `DS41F_R11_NO_CLEAR_ALL=1` extends it to every workspace (the eager packed
    // prefill's memsets, measured at 44.7 ms per P dispatch), under the same
    // poison validation.
    *ALL.get_or_init(|| std::env::var("DS41F_R11_NO_CLEAR_ALL").as_deref() == Ok("1"))
        || (*ENABLED.get_or_init(|| std::env::var("DS41F_R11_GRAPH_NO_CLEAR").as_deref() == Ok("1"))
            && graph_workspace() != 0)
}

/// Validation (`DS41F_R11_GRAPH_POISON=1`, with `DS41F_R11_GRAPH_NO_CLEAR=1`): the
/// hand-outs the no-clear mode leaves uncleared are filled with `POISON` instead. 0x5A is a
/// huge positive index (out of range, not the -1 "no entry" convention) and a huge finite
/// float, so any consumer that reads bytes its producer did not write changes the output.
fn graph_poison() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R11_GRAPH_POISON").as_deref() == Ok("1"))
}

const POISON: u8 = 0x5A;

/// Per-workspace free lists (`DS41F_ALLOC_POOL_WORKSPACE_FREE=1`).
pub(crate) fn workspace_free_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_ALLOC_POOL_WORKSPACE_FREE").as_deref() == Ok("1"))
}

/// The largest-first eviction policy of [`free`] (`DS41F_ALLOC_POOL_EVICT_LARGEST=1`).
fn evict_largest_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_ALLOC_POOL_EVICT_LARGEST").as_deref() == Ok("1"))
}

/// The pool's counters.
pub fn stats() -> PoolStats {
    let pool = inner();
    PoolStats {
        enabled: enabled(),
        requests: pool.requests,
        fresh: pool.fresh,
        reused: pool.reused,
        evicted: pool.evicted,
        retained_bytes: pool.retained,
        live_bytes: pool.live_bytes,
        reserved_bytes: pool.reserved(),
        peak_reserved_bytes: pool.peak_reserved,
        free_blocks: pool.free.values().map(Vec::len).sum(),
        classes: pool.classes.len(),
        cap_bytes: cap_bytes(),
    }
}

/// Zeroes the counters that describe *this* region, keeping the blocks.
///
/// The blocks must survive: they are the pool. What a measured region wants to
/// start from zero is how many requests it served and how many of them reached
/// the driver.
#[cfg(test)]
pub fn reset_counters() {
    // The clear count is part of the per-region accounting a test compares
    // against: `Buffer::zeros` is expected to issue zero of them when the block
    // it receives was just cleared by the pool.
    CLEARS.store(0, Ordering::Relaxed);
    let mut pool = inner();
    pool.requests = 0;
    pool.fresh = 0;
    pool.reused = 0;
    pool.evicted = 0;
    pool.peak_reserved = pool.reserved();
    pool.classes.clear();
    pool.life = [0; LIFE_BUCKETS];
    pool.steps.clear();
    pool.ordinal = 0;
    pool.step_acc = None;
    pool.unstepped_requests = 0;
    pool.slot_requests = 0;
    pool.slot_created = 0;
    pool.slot_grew = 0;
    pool.slot_retakes = 0;
    pool.slot_releases = 0;
    pool.growths.clear();
    pool.site_hits.clear();
    for slot in pool.slots.values_mut() {
        slot.requests = 1;
        slot.retakes = 0;
        slot.live = 0;
    }
}

/// Drops the position table. Tests only: the slots' blocks are handed back to
/// nobody here (a test's stand-in driver is not the real one), but the live set
/// and the byte counters are cleaned so the next test starts empty.
#[cfg(test)]
pub fn reset_slots() {
    let mut pool = inner();
    let owned: Vec<usize> = pool.slot_ptrs.keys().copied().collect();
    for ptr in owned {
        if let Some((class, _, true)) = pool.live.remove(&ptr) {
            pool.live_bytes = pool.live_bytes.saturating_sub(class);
        }
    }
    pool.slots.clear();
    pool.slot_ptrs.clear();
    pool.site_hits.clear();
    pool.growths.clear();
    pool.slot_bytes = 0;
    pool.slot_requests = 0;
    pool.slot_created = 0;
    pool.slot_grew = 0;
    pool.slot_retakes = 0;
    pool.slot_releases = 0;
}

/// Drops every retained block back to the driver. Tests only: a measured run
/// lets process teardown reclaim them, which is what a graph pool does too.
#[cfg(test)]
pub fn release(raw: RawFree) {
    let mut pool = inner();
    let mut blocks: Vec<usize> = pool.free.drain().flat_map(|(_, list)| list).collect();
    blocks.extend(pool.ws_free.drain().flat_map(|(_, list)| list));
    pool.retained = 0;
    drop(pool);
    for address in blocks {
        let _ = raw(address as *mut c_void);
    }
}

/// Opens a step: every request from here until [`step_end`] belongs to it.
pub fn step_begin(layer: usize, step: &'static str) {
    if !census_enabled() {
        return;
    }
    let mut pool = inner();
    // A previous step that was never closed (an early return) still gets filed,
    // so the table has one row per step and not one row per well-behaved step.
    close_step(&mut pool);
    pool.ordinal = pool.ordinal.saturating_add(1);
    pool.step_acc = Some(StepAcc {
        layer,
        step,
        requests: 0,
        fresh: 0,
        fresh_bytes: 0,
        hash: 0,
        shape_hash: 0,
    });
}

/// Closes the open step.
pub fn step_end() {
    if !census_enabled() {
        return;
    }
    let mut pool = inner();
    close_step(&mut pool);
}

fn close_step(pool: &mut Inner) {
    if let Some(acc) = pool.step_acc.take() {
        pool.steps.push(StepRow {
            layer: acc.layer,
            step: acc.step,
            requests: acc.requests,
            fresh: acc.fresh,
            fresh_bytes: acc.fresh_bytes,
            hash: acc.hash,
            shape_hash: acc.shape_hash,
        });
    }
}

/// Everything the census recorded, summarised.
pub fn census() -> Census {
    let mut pool = inner();
    close_step(&mut pool);
    let mut classes: Vec<ClassRow> = pool
        .classes
        .iter()
        .map(|(class, stat)| ClassRow {
            class_bytes: *class,
            requests: stat.requests,
            fresh: stat.fresh,
            bytes: stat.bytes,
            peak_live: stat.peak_live,
        })
        .collect();
    classes.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.class_bytes.cmp(&b.class_bytes)));
    let mut life = pool.life;
    // Blocks still alive when the region ended survived at least as long as the
    // region did; they belong in the last bucket rather than nowhere.
    life[LIFE_BUCKETS - 1] += pool.live.len() as u64;
    let steps = pool.steps.clone();
    let stability = stability_of(&steps);
    let slots = slot_stats_locked(&pool);
    let slot_names = slot_names_locked(&pool);
    let growths = pool.growths.clone();
    Census {
        enabled: census_enabled(),
        requests: pool.requests,
        fresh: pool.fresh,
        unstepped_requests: pool.unstepped_requests,
        requested_bytes: classes.iter().map(|row| row.bytes).sum(),
        retained_bytes: pool.retained,
        cap_bytes: cap_bytes(),
        classes,
        life,
        steps,
        stability,
        slots,
        slot_names,
        growths,
    }
}

fn slot_stats_locked(pool: &Inner) -> SlotStats {
    SlotStats {
        enabled: slots_enabled(),
        positions: pool.slots.len(),
        bytes: pool.slot_bytes,
        requests: pool.slot_requests,
        created: pool.slot_created,
        grew: pool.slot_grew,
        retakes: pool.slot_retakes,
        releases: pool.slot_releases,
        shape_varying: pool.slots.values().filter(|slot| slot.smallest != slot.largest).count(),
    }
}

/// The position table's counters, without closing a step.
pub fn slot_stats() -> SlotStats {
    slot_stats_locked(&inner())
}

fn slot_names_locked(pool: &Inner) -> Vec<SlotNameRow> {
    let mut by_step: HashMap<&'static str, SlotNameRow> = HashMap::new();
    for (key, slot) in pool.slots.iter() {
        let row = by_step.entry(key.site.step).or_default();
        row.step = key.site.step;
        row.positions += 1;
        row.bytes += slot.class;
        row.requests += slot.requests;
        // A slot is created by its first hand-out and never released, so a
        // position is one creation.
        row.created += 1;
        row.grew += slot.grew as u64;
        row.retakes += slot.retakes;
        if slot.smallest != slot.largest {
            row.shape_varying += 1;
        }
    }
    let mut rows: Vec<SlotNameRow> = by_step.into_values().collect();
    rows.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.step.cmp(b.step)));
    rows
}

/// Counts the step names whose per-layer fingerprint never changes.
///
/// The first two layers that run a step name are the pool's warm-up (a class is
/// created the first time it is needed and the free list has to reach its steady
/// state), so they are not compared. Everything after them must agree exactly: a
/// name that does not is a step whose addresses move, and capture cannot be built
/// on it.
fn stability_of(steps: &[StepRow]) -> Stability {
    let mut by_name: HashMap<&'static str, Vec<&StepRow>> = HashMap::new();
    for row in steps {
        by_name.entry(row.step).or_default().push(row);
    }
    let mut stability = Stability::default();
    for rows in by_name.values() {
        let mut layers: Vec<usize> = rows.iter().map(|row| row.layer).collect();
        layers.sort_unstable();
        layers.dedup();
        if layers.len() < 3 {
            continue;
        }
        let warm: Vec<usize> = layers.iter().copied().take(2).collect();
        let steady: Vec<&&StepRow> = rows.iter().filter(|row| !warm.contains(&row.layer)).collect();
        if steady.is_empty() {
            continue;
        }
        stability.checked += 1;
        let first = steady[0].hash;
        let stable = steady.iter().all(|row| row.hash == first);
        if stable {
            stability.stable += 1;
        } else {
            stability.unstable += 1;
        }
        // The same question with the pointer taken out: did the step ask for the
        // same sizes in every layer? A name can be stable and shape-varying at
        // once, and that pair is what a slot bought (the address) against what a
        // captured descriptor would still need (the shape).
        let first_shape = steady[0].shape_hash;
        let shapes_stable = steady.iter().all(|row| row.shape_hash == first_shape);
        if shapes_stable {
            stability.shapes_stable += 1;
        } else {
            stability.shapes_unstable += 1;
        }
        let mut distinct: Vec<u64> = steady.iter().map(|row| row.hash).collect();
        distinct.sort_unstable();
        distinct.dedup();
        let mut distinct_shapes: Vec<u64> = steady.iter().map(|row| row.shape_hash).collect();
        distinct_shapes.sort_unstable();
        distinct_shapes.dedup();
        stability.names.push(NameRow {
            name: steady[0].step,
            layers: layers.len(),
            distinct_hashes: distinct.len(),
            stable,
            distinct_shape_hashes: distinct_shapes.len(),
            shapes_stable,
        });
    }
    stability.names.sort_by(|a, b| a.name.cmp(b.name));
    stability
}

// ---------------------------------------------------------------------------
// the manifest views
// ---------------------------------------------------------------------------

/// The pool's counters, as the run manifest carries them.
///
/// `requests - fresh` is the number of driver calls the pool absorbed, which is
/// the price this item claims: the allocation-wait class can only fall by that
/// many calls.
pub fn stats_json() -> serde_json::Value {
    let stats = stats();
    serde_json::json!({
        "enabled": stats.enabled,
        "env": ENV,
        "cap_env": CAP_ENV,
        "requests": stats.requests,
        "fresh": stats.fresh,
        "reused": stats.reused,
        "evicted": stats.evicted,
        "absorbed": stats.requests.saturating_sub(stats.fresh),
        "retained_gib": bytes_to_gib(stats.retained_bytes as u64),
        "live_gib": bytes_to_gib(stats.live_bytes as u64),
        "reserved_gib": bytes_to_gib(stats.reserved_bytes as u64),
        "peak_reserved_gib": bytes_to_gib(stats.peak_reserved_bytes as u64),
        "free_blocks": stats.free_blocks,
        "cap_gib": bytes_to_gib(stats.cap_bytes as u64),
        "note": "one row per driver-facing request: fresh is a cudaMalloc, reused is a block taken from its size class. peak_reserved is the pool's own high-water, i.e. what it can add to the device peak; the device figure itself is peak_mem_gib.",
    })
}

/// The position table's size: how many fixed addresses it holds.
///
/// One slot per position, held for the process's life. The count is the capture
/// path's address surface: a graph names one address per position it writes, and a
/// later forward that has to create a new position changes that surface.
pub fn slot_positions() -> usize {
    inner().slots.len()
}

/// How many times the table had to move a position's address to serve a wider
/// request.
///
/// A growth is the one event that invalidates a captured graph other than the
/// prompt and the length: the graph names the block's old address, and the block
/// that address named is gone. A capture driver samples this before and after a
/// forward and destroys the graphs it was holding when the figure moves.
pub fn slot_growths() -> u64 {
    inner().slots.values().map(|slot| u64::from(slot.grew)).sum()
}

/// The position table as the capture probe's manifest carries it.
///
/// The table is the proof the item owes: every entry is one place a decode step
/// can upload to, keyed by the step and call site that owns it. The addresses
/// are not printed as numbers because they are process-specific; the count, the
/// step, the site and the hit index are what a reader can check.
pub fn slot_table_json() -> serde_json::Value {
    let pool = inner();
    let mut rows: Vec<serde_json::Value> = Vec::with_capacity(pool.slots.len());
    for (key, slot) in pool.slots.iter() {
        let file = key.site.file.rsplit(['/', '\\']).next().unwrap_or(key.site.file);
        rows.push(serde_json::json!({
            "step": key.site.step,
            "site": format!("{file}:{}", key.site.line),
            "hit": key.hit,
            "class_bytes": slot.class,
            "requests": slot.requests,
            "smallest_request_class": slot.smallest,
            "largest_request_class": slot.largest,
            "grew": slot.grew,
            "retakes": slot.retakes,
        }));
    }
    rows.sort_by(|a, b| {
        let step = a["step"].as_str().unwrap_or("").cmp(b["step"].as_str().unwrap_or(""));
        step.then_with(|| {
            a["site"].as_str().unwrap_or("").cmp(b["site"].as_str().unwrap_or(""))
        })
        .then_with(|| {
            a["hit"].as_u64().unwrap_or(0).cmp(&b["hit"].as_u64().unwrap_or(0))
        })
    });
    serde_json::json!({
        "enabled": slots_enabled(),
        "decode_env": DECODE_SLOTS_ENV,
        "decode_enabled": decode_slots_enabled(),
        "positions": pool.slots.len(),
        "bytes": pool.slot_bytes,
        "positions_table": rows,
    })
}

/// The request census, as the run manifest carries it.
///
/// The per-step table is summarised rather than printed: 921 rows of six fields
/// would triple the manifest and say one thing, which is whether the fingerprint
/// of a step repeats in every later layer.
pub fn census_json() -> serde_json::Value {
    let census = census();
    let region_requests: u64 = census.steps.iter().map(|row| row.requests).sum();
    let region_fresh: u64 = census.steps.iter().map(|row| row.fresh).sum();
    let region_steps = census.steps.len();
    // The layer the pool finishes warming in: the first layer whose steps made
    // no driver call at all. A steady state is "no fresh calls after it".
    let mut warm_layer: Option<usize> = None;
    let mut layers_with_steps: Vec<usize> = census.steps.iter().map(|row| row.layer).collect();
    layers_with_steps.sort_unstable();
    layers_with_steps.dedup();
    for layer in &layers_with_steps {
        let fresh: u64 = census
            .steps
            .iter()
            .filter(|row| row.layer == *layer)
            .map(|row| row.fresh)
            .sum();
        if fresh == 0 {
            warm_layer = Some(*layer);
            break;
        }
    }
    let fresh_after_warm: u64 = match warm_layer {
        Some(layer) => census
            .steps
            .iter()
            .filter(|row| row.layer > layer)
            .map(|row| row.fresh)
            .sum(),
        None => region_fresh,
    };
    let classes: Vec<serde_json::Value> = census
        .classes
        .iter()
        .take(24)
        .map(|row| {
            serde_json::json!({
                "class_bytes": row.class_bytes,
                "requests": row.requests,
                "fresh": row.fresh,
                "requested_gib": bytes_to_gib(row.bytes),
                "peak_live": row.peak_live,
            })
        })
        .collect();
    let life: Vec<serde_json::Value> = (0..LIFE_BUCKETS)
        .map(|index| {
            serde_json::json!({
                "survived_steps": index,
                "blocks": census.life[index],
            })
        })
        .collect();
    serde_json::json!({
        "enabled": census.enabled,
        "env": CENSUS_ENV,
        "note": "one row per allocation request; the region is the bracketed steps, the whole-process figure includes the load. lifetime counts how many step brackets a block survived before it was released; the last bucket is seven or more, or still alive when the region ended.",
        "requests": census.requests,
        "fresh": census.fresh,
        "unstepped_requests": census.unstepped_requests,
        "requested_gib": bytes_to_gib(census.requested_bytes),
        "retained_gib": bytes_to_gib(census.retained_bytes as u64),
        "cap_gib": bytes_to_gib(census.cap_bytes as u64),
        "region": {
            "steps": region_steps,
            "requests": region_requests,
            "fresh": region_fresh,
            "requests_per_step": per(region_requests, region_steps),
        },
        "steady_state": {
            "warm_layer": warm_layer,
            "fresh_after_warm": fresh_after_warm,
            "note": "warm_layer is the first layer whose every step crossed no driver call; fresh_after_warm counts the misses after it. Zero after the warm-up layer is the pool's structural claim.",
        },
        "stability": {
            "step_names_checked": census.stability.checked,
            "stable": census.stability.stable,
            "unstable": census.stability.unstable,
            "shapes_stable": census.stability.shapes_stable,
            "shapes_unstable": census.stability.shapes_unstable,
            "rule": "the first two layers that run a step name are warm-up; every later layer must allocate the same class/pointer sequence for that step, which is what a captured graph needs. A name with distinct_hashes > 1 is either a step whose shapes depend on the layer type (the compressed and ratio-1 layers take different row counts) or a step whose addresses move; the decode path's `decode_step` is the capture-relevant one because every decode step allocates the same shapes.",
            "shape_rule": "distinct_shape_hashes is the same roll over the requested class sequence with the pointer taken out. A name that is stable and shape-varying at once is a step whose addresses a slot fixed while its operand sizes still differ by layer type; that residue is what a captured descriptor would have to pin, and it is reported rather than folded into `stable`.",
            "names": census.stability.names.iter().map(|row| serde_json::json!({
                "step": row.name,
                "layers": row.layers,
                "distinct_hashes": row.distinct_hashes,
                "stable": row.stable,
                "distinct_shape_hashes": row.distinct_shape_hashes,
                "shapes_stable": row.shapes_stable,
            })).collect::<Vec<_>>(),
        },
        "slots": slots_json(&census),
        "lifetime": life,
        "classes": classes,
    })
}

/// One position's address, as the cross-run check carries it.
///
/// A captured graph is replayed with the addresses it was captured with, so the
/// property capture depends on is that a position gets the *same* address on
/// every run of the same phase - not that two different steps share a sequence.
/// This is that property's unit: one row per position, sorted, with the pointer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PositionRow {
    pub step: &'static str,
    pub site: &'static str,
    pub hit: u16,
    pub class: usize,
    pub ptr: usize,
}

/// Every position and the address it holds, sorted by (step, site, hit).
///
/// The pointers are comparable only within one process, which is exactly the
/// scope of a capture: a graph is captured and replayed by the same process.
pub fn positions() -> Vec<PositionRow> {
    let pool = inner();
    let mut rows: Vec<PositionRow> = pool
        .slots
        .iter()
        .map(|(key, slot)| PositionRow {
            step: key.site.step,
            site: site_label_of(key.site),
            hit: key.hit,
            class: slot.class,
            ptr: slot.ptr,
        })
        .collect();
    rows.sort_by(|a, b| {
        a.step
            .cmp(b.step)
            .then(a.site.cmp(b.site))
            .then(a.hit.cmp(&b.hit))
    });
    rows
}

/// The label for a site key, built once per site.
fn site_label_of(site: SiteKey) -> &'static str {
    static LABELS: OnceLock<Mutex<HashMap<SiteKey, &'static str>>> = OnceLock::new();
    let labels = LABELS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(label) = labels.lock().ok().and_then(|map| map.get(&site).copied()) {
        return label;
    }
    let short = site.file.rsplit(['/', '\\']).next().unwrap_or(site.file);
    let label: &'static str = Box::leak(format!("{short}:{}", site.line).into_boxed_str());
    if let Ok(mut map) = labels.lock() {
        map.insert(site, label);
    }
    label
}

/// Two position tables describe the same addresses.
pub fn positions_identical(a: &[PositionRow], b: &[PositionRow]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.step == y.step && x.site == y.site && x.hit == y.hit && x.class == y.class && x.ptr == y.ptr
        })
}

/// The differing rows of two position tables, for the report: at most `limit`.
pub fn positions_differing(
    a: &[PositionRow],
    b: &[PositionRow],
    limit: usize,
) -> Vec<(PositionRow, Option<PositionRow>)> {
    let mut out = Vec::new();
    for (index, x) in a.iter().enumerate() {
        let y = b.get(index);
        if y != Some(x) {
            out.push((x.clone(), y.cloned()));
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}

/// The full cross-run record, as `<out>/slot-positions.json` carries it.
pub fn positions_json(tables: &[Vec<PositionRow>], errors: &[String]) -> serde_json::Value {
    let mut comparisons = Vec::new();
    for index in 1..tables.len() {
        let identical = positions_identical(&tables[index - 1], &tables[index]);
        comparisons.push(serde_json::json!({
            "from": index - 1,
            "to": index,
            "identical": identical,
            "differing": positions_differing(&tables[index - 1], &tables[index], 8)
                .iter()
                .map(|(a, b)| serde_json::json!({
                    "step": a.step, "site": a.site, "hit": a.hit,
                    "class_a": a.class, "ptr_a": a.ptr,
                    "class_b": b.as_ref().map(|r| r.class),
                    "ptr_b": b.as_ref().map(|r| r.ptr),
                }))
                .collect::<Vec<_>>(),
        }));
    }
    // The question the item turns on: the phase, run again after its own first
    // pass, hands every position the same address. `after_first` is false when
    // only the measured pass differs, which is the first-use case (a cache the
    // load path did not fill) and not an address that moves under replay.
    let after_first_identical = tables.len() >= 3
        && tables[1..].windows(2).all(|pair| positions_identical(&pair[0], &pair[1]));
    serde_json::json!({
        "runs": tables.len(),
        "positions": tables.first().map(|t| t.len()).unwrap_or(0),
        "identical_all": tables.windows(2).all(|pair| positions_identical(&pair[0], &pair[1])),
        "identical_after_first": after_first_identical,
        "errors": errors,
        "comparisons": comparisons,
        "tables": tables.iter().map(|rows| rows.iter().map(|row| serde_json::json!({
            "step": row.step, "site": row.site, "hit": row.hit,
            "class": row.class, "ptr": row.ptr,
        })).collect::<Vec<_>>()).collect::<Vec<_>>(),
    })
}

/// The position table, as the run manifest carries it.
///
/// The per-name rows are the enumeration this item owes its report: what each
/// step allocates, how many positions it owns, how many bytes they hold, and
/// whether any of its shapes varied across layers. `grew` is the structural
/// failure - a position that had to move its address after the warm-up - and it
/// is printed as a list rather than a count so a reader can see the position.
pub fn slots_json(census: &Census) -> serde_json::Value {
    let stats = &census.slots;
    serde_json::json!({
        "enabled": stats.enabled,
        "env": SLOTS_ENV,
        "note": "one device block per (step, call site, hit), created on first use and kept for the process's life; capacity is twice the first request rounded through the pool's size class, so a layer type that asks for twice as much keeps the address. free on a slot pointer is a no-op. retakes counts hand-outs of a slot whose previous handle was still alive (the Scratch pattern); the block is cleared before it is handed out again.",
        "positions": stats.positions,
        "bytes_gib": bytes_to_gib(stats.bytes as u64),
        "requests": stats.requests,
        "created": stats.created,
        "grew": stats.grew,
        "retakes": stats.retakes,
        "releases": stats.releases,
        "shape_varying_positions": stats.shape_varying,
        "growths": census.growths.iter().map(|row| serde_json::json!({
            "step": row.step,
            "site": row.site,
            "hit": row.hit,
            "from_bytes": row.from_class,
            "to_bytes": row.to_class,
        })).collect::<Vec<_>>(),
        "names": census.slot_names.iter().map(|row| serde_json::json!({
            "step": row.step,
            "positions": row.positions,
            "bytes": row.bytes,
            "requests": row.requests,
            "created": row.created,
            "grew": row.grew,
            "retakes": row.retakes,
            "shape_varying": row.shape_varying,
        })).collect::<Vec<_>>(),
    })
}

fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

fn per(requests: u64, steps: usize) -> f64 {
    if steps == 0 {
        0.0
    } else {
        requests as f64 / steps as f64
    }
}

/// A no-op driver release, for the test lock's own clean-up: the lock is taken
/// before a test sets up its backend, so it must not name that backend.
#[cfg(test)]
fn test_release_noop(_ptr: *mut c_void) -> Result<(), String> {
    Ok(())
}

/// The lock the pool's tests hold: one test at a time, an empty pool and the
/// census on. Exposed so a `Buffer`-level test in another module can hold the
/// same lock instead of racing this module's tests over one global pool.
///
/// A test that also needs the fake device's lock (`cudamem::fake::serial`, which
/// `enter_device` takes) takes that one first and this one second, as every such
/// test does: two tests taking them in opposite orders deadlock the test binary,
/// each holding the lock the other waits for.
#[cfg(test)]
pub fn test_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    set_test_pool(Some(true));
    set_test_census(Some(true));
    reset_counters();
    reset_slots();
    release(test_release_noop);
    guard
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering as AtomicOrdering;

    /// A driver stand-in: hands out distinct, class-separated addresses and
    /// counts the calls, so "the pool did not enter the driver" is a number.
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static FREES: AtomicUsize = AtomicUsize::new(0);
    static FILLS: AtomicUsize = AtomicUsize::new(0);

    fn fake_reset() {
        sizes()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        NEXT.store(0, AtomicOrdering::SeqCst);
        CALLS.store(0, AtomicOrdering::SeqCst);
        FREES.store(0, AtomicOrdering::SeqCst);
        FILLS.store(0, AtomicOrdering::SeqCst);
    }

    fn fake_alloc(bytes: usize) -> Result<*mut c_void, String> {
        assert!(bytes > 0, "a zero-byte device allocation is a caller bug");
        let slot = NEXT.fetch_add(1, AtomicOrdering::SeqCst);
        // 32 MiB apart, so no two blocks can collide across classes.
        // Distinct from cudamem::fake's 0x7d00 range: the shared pool ledger
        // outlives either stand-in's reset, so overlapping handles alias slots.
        let address = 0x6d00_0000_0000usize + slot * (32 << 20);
        sizes()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(address, bytes);
        CALLS.fetch_add(1, AtomicOrdering::SeqCst);
        Ok(address as *mut c_void)
    }

    /// What the driver was asked for, per address: the clear on reuse must not
    /// write past it.
    fn sizes() -> &'static Mutex<HashMap<usize, usize>> {
        static SIZES: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();
        SIZES.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn fake_free(_ptr: *mut c_void) -> Result<(), String> {
        FREES.fetch_add(1, AtomicOrdering::SeqCst);
        Ok(())
    }

    /// The fill stand-in: counts clears, so "a reused block is cleared before it
    /// is handed out" is a number and not an assumption. The bytes themselves are
    /// checked through the real backend in `layer0`'s pool test.
    fn fake_fill(
        ptr: *mut c_void,
        _value: u8,
        len: usize,
        _at: &'static core::panic::Location<'static>,
    ) -> Result<(), String> {
        let held = sizes()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&(ptr as usize))
            .copied();
        if let Some(held) = held {
            assert!(
                len <= held,
                "a clear of {len} bytes exceeds the {held} byte driver allocation: a block is \
                 handed out for its class, so the driver must be asked for the class"
            );
        }
        FILLS.fetch_add(1, AtomicOrdering::SeqCst);
        Ok(())
    }

    fn driver_calls() -> usize {
        CALLS.load(AtomicOrdering::SeqCst)
    }

    fn driver_frees() -> usize {
        FREES.load(AtomicOrdering::SeqCst)
    }

    fn clears() -> usize {
        FILLS.load(AtomicOrdering::SeqCst)
    }

    /// Takes the shared pool lock and zeroes this module's driver stand-in.
    fn lock() -> std::sync::MutexGuard<'static, ()> {
        let guard = test_lock();
        fake_reset();
        guard
    }

    fn unlock() {
        set_test_pool(None);
        set_test_census(None);
        set_test_slots(Some(false));
        set_test_decode_slots(None);
    }

    /// Takes the shared lock with the position table on and empty.
    fn lock_slots() -> std::sync::MutexGuard<'static, ()> {
        let guard = test_lock();
        fake_reset();
        set_test_slots(Some(true));
        guard
    }

    #[test]
    fn graph_workspaces_reuse_only_their_own_step_slots() {
        let _pool = lock_slots();
        fn handout() -> *mut c_void {
            let _step = enter_step("test-graph-workspace");
            let pointer = alloc_test(64).unwrap();
            free(pointer, fake_free).unwrap();
            pointer
        }
        let one = in_graph_workspace(1, handout);
        let first = in_graph_workspace(1, graph_slot_identity);
        assert_eq!(first.len(), 1);
        let two = in_graph_workspace(2, handout);
        assert_ne!(one, two);
        assert_eq!(first, in_graph_workspace(1, graph_slot_identity));
        assert_eq!(one, in_graph_workspace(1, handout));
        assert_eq!(two, in_graph_workspace(2, handout));
        assert_eq!(graph_workspace(), 0);
        reset_slots();
        release(test_release_noop);
        unlock();
    }

    /// Independent driver stand-ins must not share a synthetic address range.
    /// A stale slot from this driver must not intercept the other driver's free.
    #[test]
    fn driver_standins_do_not_alias_each_others_slot_addresses() {
        let _device = crate::cudamem::fake::enter_device();
        let _pool = lock_slots();
        let slot = {
            let _scope = enter_step("backend-address-separation");
            let ptr = alloc_test(64).expect("pool-driver slot");
            free(ptr, fake_free).expect("release slot handle");
            ptr
        };
        set_test_slots(Some(false));
        set_test_pool(Some(false));
        set_test_census(Some(false));
        let other = crate::cudamem::alloc(64).expect("device-driver allocation");
        let distinct = slot != other;
        crate::cudamem::free(other).expect("device-driver release");
        let counters = crate::cudamem::fake::counters();
        reset_slots();
        release(test_release_noop);
        unlock();
        assert!(distinct, "two stand-ins reused the same address for unrelated allocations");
        assert_eq!(counters.live, 0, "a foreign slot must not swallow the device free");
        assert_eq!(counters.frees, 1);
    }

    /// A backend reset invalidates its allocations while the graph pool's slot
    /// ledger survives. A new epoch must not reuse an invalidated slot handle.
    #[test]
    fn fake_backend_epochs_do_not_reuse_a_retired_slot_handle() {
        let _device = crate::cudamem::fake::enter_device();
        let _pool = test_lock();
        set_test_slots(Some(true));
        let slot = {
            let _scope = enter_step("backend-epoch-separation");
            let ptr = crate::cudamem::alloc(64).expect("old epoch slot");
            crate::cudamem::free(ptr).expect("release old slot handle");
            ptr
        };
        crate::cudamem::fake::reset();
        set_test_slots(Some(false));
        set_test_pool(Some(false));
        set_test_census(Some(false));
        let fresh = crate::cudamem::alloc(64).expect("new epoch allocation");
        let distinct = fresh != slot;
        crate::cudamem::free(fresh).expect("release new epoch allocation");
        let counters = crate::cudamem::fake::counters();
        reset_slots();
        release(test_release_noop);
        unlock();
        assert!(distinct, "a fresh fake allocation aliases an invalidated graph slot");
        assert_eq!(counters.live, 0, "the old slot must not swallow a new allocation's free");
        assert_eq!(counters.frees, 1);
    }

    /// A request whose call site is the caller's line, so the position table's
    /// keys in a test are the test's own positions.
    #[track_caller]
    fn alloc_test(bytes: usize) -> Result<*mut c_void, String> {
        alloc(bytes, core::panic::Location::caller(), fake_alloc, fake_fill)
    }

    #[test]
    fn r11_geometric_classes_are_quarter_octaves_within_a_quarter() {
        let mib = 1usize << 20;
        assert_eq!(geometric_class(512 * mib), 512 * mib);
        assert_eq!(geometric_class(512 * mib + 1), 640 * mib);
        assert_eq!(geometric_class(577_000_000), 640 * mib);
        assert_eq!(geometric_class(659_000_000), 640 * mib);
        assert_eq!(geometric_class(700_000_000), 768 * mib);
        assert_eq!(geometric_class(1023 * mib), 1024 * mib);
        for bytes in [65 * mib, 100 * mib, 3 * 1024 * mib + 7, 5_000_000_000] {
            let class = geometric_class(bytes);
            assert!(class >= bytes && class * 4 <= bytes * 5 + 4, "{bytes} -> {class}");
        }
    }

    /// Mixed loads (`DS41F_ALLOC_POOL_GEOMETRIC_MIN_MB`): with the geometric classes from 1 MiB,
    /// variable-length prefill buffers of 1-64 MiB fall into a few quarter-octave classes (each
    /// within 25% of the request) instead of one 64 KiB class per row count; the default limit
    /// keeps today's classes exactly.
    #[test]
    fn geometric_min_mb_groups_the_mid_sizes() {
        let mib = 1usize << 20;
        let row = 5120 * 2; // one [rows, 5120] bf16 row
        let sizes: Vec<usize> = (900..1100).map(|rows| rows * row).collect();
        let fine: std::collections::BTreeSet<_> = sizes.iter().map(|&b| class_for(b, Some(64 * mib))).collect();
        let coarse: std::collections::BTreeSet<_> = sizes.iter().map(|&b| class_for(b, Some(mib))).collect();
        assert!(fine.len() >= 30 && coarse.len() <= 3, "{} vs {}", fine.len(), coarse.len());
        for &bytes in &sizes {
            let class = class_for(bytes, Some(mib));
            assert!(class >= bytes && class * 4 <= bytes * 5 + 4, "{bytes} -> {class}");
            assert_eq!(class_for(bytes, Some(64 * mib)), class_for(bytes, None));
        }
        // At or below the limit, and with the geometric classes off, nothing changes.
        assert_eq!(class_for(mib, Some(mib)), mib);
        assert_eq!(class_for(100 * mib + 1, None), (100 * mib + 1).div_ceil(64 << 10) * (64 << 10));
    }

    #[test]
    fn a_size_class_serves_the_next_request_without_the_driver() {
        let _guard = lock();
        let first = alloc_test(5_000).expect("first");
        assert_eq!(driver_calls(), 1, "the first request must reach the driver");
        free(first, fake_free).expect("free");
        assert_eq!(driver_frees(), 0, "a released block is retained, not freed");
        assert_eq!(clears(), 0, "a fresh block is not cleared by the pool");
        let second = alloc_test(5_000).expect("second");
        assert_eq!(driver_calls(), 1, "the second request is served from the free list");
        assert_eq!(first, second, "the same class must return the same address");
        assert_eq!(clears(), 1, "a reused block is cleared before it is handed out");
        free(second, fake_free).expect("free");
        unlock();
    }

    #[test]
    fn a_request_rounds_up_to_its_class() {
        let _guard = lock();
        assert_eq!(class_of(1), 512);
        assert_eq!(class_of(512), 512);
        assert_eq!(class_of(513), 1024);
        assert_eq!(class_of(1 << 20), 1 << 20);
        assert_eq!(class_of((1 << 20) + 1), (1 << 20) + (64 << 10));
        let block = alloc_test(600).expect("first");
        free(block, fake_free).expect("free");
        // A request that rounds to the same class takes the same block.
        let again = alloc_test(1_000).expect("second");
        assert_eq!(driver_calls(), 1);
        assert_eq!(block, again);
        assert_eq!(clears(), 1, "the reused class is cleared once");
        free(again, fake_free).expect("free");
        unlock();
    }

    /// The size a block is handed out for is its **class**, so the driver must be
    /// asked for the class. Asking for the requested size made a 300-byte
    /// allocation satisfy a 512-byte request, and the clear that followed wrote
    /// past the driver allocation (`cudaMemset ... error 1`, on the device, in the
    /// next layer's step).
    #[test]
    fn a_smaller_request_does_not_leave_a_class_block_short() {
        let _guard = lock();
        let small = alloc_test(300).expect("small");
        assert_eq!(class_of(300), 512);
        free(small, fake_free).expect("free");
        // The same class, a larger request: this is what overran.
        let large = alloc_test(512).expect("large");
        assert_eq!(large, small, "same class, same block");
        assert_eq!(clears(), 1);
        free(large, fake_free).expect("free");
        unlock();
    }

    #[test]
    fn two_live_buffers_never_share_a_block() {
        let _guard = lock();
        let a = alloc_test(4_096).expect("a");
        let b = alloc_test(4_096).expect("b");
        assert_ne!(a, b, "a live block cannot be handed out twice");
        assert_eq!(driver_calls(), 2);
        free(a, fake_free).expect("free a");
        let c = alloc_test(4_096).expect("c");
        assert_eq!(c, a, "the released block comes back first");
        assert_ne!(c, b);
        free(b, fake_free).expect("free b");
        free(c, fake_free).expect("free c");
        unlock();
    }

    #[test]
    fn a_pointer_the_pool_does_not_own_goes_back_to_the_driver() {
        let _guard = lock();
        // An address no stand-in allocation hands out. A slot block stays the pool's for the
        // process's life (`slot_ptrs`), and `fake_reset` restarts the stand-in's addresses at
        // slot 0, so after any slot test the stand-in's first address is pool-owned and its
        // release a no-op: the full suite failed here now and then, depending on test order.
        set_test_slots(Some(true));
        {
            let _step = enter_step("test-stray-after-slots");
            let slot_block = alloc_test(64).expect("slot block");
            free(slot_block, fake_free).expect("slot release");
        }
        set_test_slots(Some(false));
        fake_reset();
        let stray = 0x6f00_0000_0000usize as *mut c_void;
        sizes().lock().unwrap_or_else(|poisoned| poisoned.into_inner()).insert(stray as usize, 4_096);
        let frees_before = driver_frees();
        free(stray, fake_free).expect("free");
        assert_eq!(driver_frees(), frees_before + 1, "an unknown pointer must reach the driver");
        unlock();
    }

    #[test]
    fn the_census_counts_requests_classes_and_lifetimes() {
        let _guard = lock();
        step_begin(0, "s1");
        let a = alloc_test(10_000).expect("a");
        let b = alloc_test(20_000).expect("b");
        free(a, fake_free).expect("free a");
        step_end();
        step_begin(1, "s1");
        free(b, fake_free).expect("free b");
        step_end();
        let census = census();
        assert!(census.enabled);
        assert_eq!(census.requests, 2);
        assert_eq!(census.fresh, 2);
        assert_eq!(census.classes.len(), 2);
        assert_eq!(census.life[0], 1, "a was released in the step it was allocated in");
        assert_eq!(census.life[1], 1, "b survived one step boundary");
        let by_class: HashMap<usize, &ClassRow> =
            census.classes.iter().map(|row| (row.class_bytes, row)).collect();
        assert_eq!(by_class[&class_of(10_000)].requests, 1);
        assert_eq!(by_class[&class_of(20_000)].peak_live, 1);
        unlock();
    }

    #[test]
    fn a_repeated_step_in_later_layers_keeps_its_addresses() {
        let _guard = lock();
        let mut seen = Vec::new();
        for layer in 0..4 {
            step_begin(layer, "s2");
            let a = alloc_test(64_000).expect("a");
            let b = alloc_test(128_000).expect("b");
            seen.push((a, b));
            free(b, fake_free).expect("free b");
            free(a, fake_free).expect("free a");
            step_end();
        }
        let first = seen[0];
        for pair in &seen[1..] {
            assert_eq!(*pair, first, "the same step must see the same two addresses");
        }
        let census = census();
        // Two warm-up layers, then the same fingerprint twice.
        assert_eq!(census.stability.checked, 1);
        assert_eq!(census.stability.stable, 1);
        assert_eq!(census.stability.unstable, 0);
        unlock();
    }

    #[test]
    fn the_ceiling_returns_blocks_to_the_driver() {
        let _guard = lock();
        // A class above the ceiling cannot be retained at all.
        let huge = cap_bytes() + (64 << 20);
        let block = alloc_test(huge).expect("huge");
        let frees_before = driver_frees();
        free(block, fake_free).expect("free huge");
        assert_eq!(driver_frees(), frees_before + 1, "a block over the ceiling is freed");
        assert_eq!(stats().evicted, 1);
        unlock();
    }

    #[test]
    fn the_pool_off_switch_reaches_the_driver_every_time() {
        let _guard = lock();
        set_test_pool(Some(false));
        let a = alloc_test(8_192).expect("a");
        free(a, fake_free).expect("free");
        let b = alloc_test(8_192).expect("b");
        assert_eq!(driver_calls(), 2, "without the pool every request is a driver call");
        assert_ne!(a, b);
        free(b, fake_free).expect("free");
        assert_eq!(driver_frees(), 2);
        assert_eq!(clears(), 0, "without the pool there is no reuse and no clear");
        // The census still describes the region, which is what makes the A/B
        // comparable: same requests, different number of driver calls.
        let census = census();
        assert_eq!(census.requests, 2);
        assert_eq!(census.fresh, 2);
        unlock();
    }

    // -----------------------------------------------------------------------
    // the position table
    // -----------------------------------------------------------------------

    /// Three runs of one step, the same shapes each time: the pointers must not
    /// move. This is the item's mechanism in one test, and it is the case the
    /// size-class pool cannot serve (its free list carries the preceding steps'
    /// history, and here the preceding steps differ run to run).
    #[test]
    fn the_same_step_in_three_runs_keeps_its_pointers() {
        let _guard = lock_slots();
        let mut seen = Vec::new();
        for run in 0..3 {
            let _scope = enter_step("s2a_hc_prenorm");
            let a = alloc_test(if run == 0 { 1_000 } else { 900 }).expect("a");
            let b = alloc_test(70_000).expect("b");
            seen.push((a, b));
        }
        assert_eq!(seen[0], seen[1], "the same position in the next run must keep its address");
        assert_eq!(seen[0], seen[2]);
        assert_eq!(driver_calls(), 2, "one driver call per position, never one per run");
        let stats = slot_stats();
        assert_eq!(stats.positions, 2);
        assert_eq!(stats.created, 2);
        assert_eq!(stats.requests, 6);
        unlock();
    }

    /// The decode walk's switch is a second variable, and its default is on: the
    /// item's delivery is the decode path, not a probe-only arm. The prefill's
    /// switch is untouched, so the decode A/B keeps the same prompt forward.
    #[test]
    fn the_decode_slots_switch_defaults_on_and_is_separable_from_the_prefill() {
        let _guard = lock_slots();
        set_test_decode_slots(None);
        assert!(decode_slots_enabled(), "the decode position table is on by default");
        set_test_decode_slots(Some(false));
        assert!(!decode_slots_enabled(), "the A/B control must be reachable in one binary");
        assert!(slots_enabled(), "the prefill's switch is a different question");
        set_test_decode_slots(None);
        unlock();
    }

    /// A destination's provenance is the allocator's answer, and the pin plan's
    /// census is built on it: a position is a slot, a block the pool handed out
    /// is pool-owned, and anything else is outside both.
    #[test]
    fn a_destination_is_classified_by_which_allocator_owns_it() {
        let _guard = lock_slots();
        set_test_pool(Some(true));
        let slot = {
            let _scope = enter_step("s1_expand");
            alloc_test(4_096).expect("slot")
        };
        assert_eq!(pointer_kind(slot), PointerKind::Slot);
        assert!(pointer_live(slot), "a slot is retained by its position");
        let pooled = alloc_test(8_192).expect("pooled");
        assert_eq!(pointer_kind(pooled), PointerKind::Pool);
        assert!(pointer_live(pooled));
        free(pooled, fake_free).expect("free");
        assert!(!pointer_live(pooled), "a released pool block is no longer a destination");
        let stray = fake_alloc(1_024).expect("driver block");
        assert_eq!(pointer_kind(stray), PointerKind::Outside);
        fake_free(stray).expect("free the stray");
        unlock();
    }

    /// A position is a call site, not an ordinal: two allocations of the same
    /// size from two sites in one step are two slots, and a run that skips the
    /// first site still finds the second at its own address.
    #[test]
    fn a_position_is_the_call_site_not_the_order() {        let _guard = lock_slots();
        let first_a = first_site();
        let first_b = second_site();
        assert_ne!(first_a, first_b, "two sites are two positions, same size or not");
        // The first site does not allocate in this run (the arm took a resident
        // handle); the second must still get its own slot.
        let second_b = second_site();
        assert_eq!(second_b, first_b, "the surviving site keeps its own slot");
        assert_eq!(driver_calls(), 2);
        unlock();
    }

    /// Two call sites inside one step, so the test above has two positions.
    // Not `#[track_caller]`: the position this helper models is its own body
    // line, so calling it from two places is still one position.
    fn first_site() -> *mut c_void {
        let _scope = enter_step("s3_attn_norm");
        alloc_test(4_096).expect("a")
    }

    // Not `#[track_caller]`: the position this helper models is its own body
    // line, so calling it from two places is still one position.
    fn second_site() -> *mut c_void {
        let _scope = enter_step("s3_attn_norm");
        alloc_test(4_096).expect("b")
    }

    /// A later layer that asks for more moves the address, and says so. The
    /// growth is the structural failure this item has to be able to see: a
    /// manifest with `grew > 0` is a forward whose capture would need a warm-up.
    #[test]
    fn a_later_run_that_asks_for_more_grows_the_slot_and_reports_it() {
        let _guard = lock_slots();
        let first = growing_position(64_000);
        let second = growing_position(400_000);
        assert_ne!(first, second, "a request past the capacity has to move the address");
        let census = census();
        assert_eq!(census.slots.grew, 1);
        assert_eq!(census.slots.created, 1, "one position, created once");
        assert_eq!(driver_calls(), 2, "the creation and the growth both reached the driver");
        assert_eq!(census.growths.len(), 1);
        assert_eq!(census.growths[0].step, "s11_attention");
        assert_eq!(census.growths[0].from_class, slot_capacity(64_000));
        assert_eq!(census.growths[0].to_class, slot_capacity(400_000));
        unlock();
    }

    /// One position, asked for at whatever size the run needs: the same call
    /// site, so the second run reuses the first run's slot.
    // Not `#[track_caller]`: the position this helper models is its own body
    // line, so calling it from two places is still one position.
    fn growing_position(bytes: usize) -> *mut c_void {
        let _scope = enter_step("s11_attention");
        alloc_test(bytes).expect("operand")
    }

    /// A slot's block never goes back to the free list, so a handle that outlives
    /// its step cannot free bytes the next layer is using. The proof in the test:
    /// after the step's handles are dropped, an allocation *outside* any step of
    /// the same size must not be handed the slot's block.
    #[test]
    fn a_slot_block_is_never_handed_to_another_position() {
        let _guard = lock_slots();
        let slot_ptr = {
            let _scope = enter_step("s7_kv_norm_rope");
            let ptr = alloc_test(32_000).expect("slot");
            free(ptr, fake_free).expect("free");
            ptr
        };
        assert_eq!(slot_stats().releases, 1, "the release was the no-op the contract says");
        let outside = alloc_test(32_000).expect("outside");
        assert_ne!(outside, slot_ptr, "a slot's bytes stay with their position");
        free(outside, fake_free).expect("free outside");
        unlock();
    }

    /// A slot absorbs a shape change without hiding it: the address sequence is
    /// identical across runs (the item's counter), and the requested sizes are
    /// not (the stricter counter that says what a captured descriptor would still
    /// have to pin).
    #[test]
    fn a_slot_absorbs_a_shape_change_and_the_shape_counter_still_sees_it() {
        let _guard = lock_slots();
        for run in 0..4 {
            step_begin(run, "c2_shared_kv_attn");
            let _scope = enter_step("c2_shared_kv_attn");
            // Runs 0 and 1 are the warm-up; run 3 asks for twice the rows run 2
            // did, which the slot's capacity covers.
            let bytes = if run >= 3 { 2_000 } else { 1_000 };
            let ptr = alloc_test(bytes).expect("operand");
            free(ptr, fake_free).expect("free");
            step_end();
        }
        let census = census();
        assert_eq!(census.slots.grew, 0, "twice the first request fits the slot");
        assert_eq!(census.stability.checked, 1);
        assert_eq!(census.stability.stable, 1, "the pointer sequence is stable");
        assert_eq!(census.stability.unstable, 0);
        assert_eq!(census.stability.shapes_unstable, 1, "the sizes are not");
        assert_eq!(census.stability.shapes_stable, 0);
        let row = &census.stability.names[0];
        assert_eq!(row.distinct_hashes, 1);
        assert_eq!(row.distinct_shape_hashes, 2);
        assert_eq!(census.slots.shape_varying, 1);
        unlock();
    }

    /// The scope is per step: the same size from two step names is two slots, and
    /// leaving one step and entering another does not reuse the first's bytes.
    #[test]
    fn two_step_names_do_not_share_a_position() {
        let _guard = lock_slots();
        let a = {
            let _scope = enter_step("s13_wv_einsum");
            alloc_test(8_192).expect("a")
        };
        let b = {
            let _scope = enter_step("s14_out_proj");
            alloc_test(8_192).expect("b")
        };
        assert_ne!(a, b);
        let names: Vec<&'static str> = census().slot_names.iter().map(|row| row.step).collect();
        assert!(names.contains(&"s13_wv_einsum"));
        assert!(names.contains(&"s14_out_proj"));
        unlock();
    }

    /// Without the scope nothing is slotted: the load path and the decode walk
    /// keep the pool's behaviour, which is what keeps this item's blast radius the
    /// prefill walk.
    #[test]
    fn an_allocation_outside_a_step_is_not_slotted() {
        let _guard = lock_slots();
        let a = alloc_test(8_192).expect("a");
        free(a, fake_free).expect("a free");
        let b = alloc_test(8_192).expect("b");
        assert_eq!(a, b, "the pool still reuses its class");
        assert_eq!(slot_stats().positions, 0);
        unlock();
    }

    /// The retake counter names the `Scratch` pattern: a slot handed out again
    /// while the previous handle is still alive. It is expected, and counted so a
    /// run that never saw one is distinguishable from a run that always did.
    #[test]
    fn a_slot_handed_out_twice_before_its_handle_drops_is_counted() {
        let _guard = lock_slots();
        let first = boundary_position();
        // `first` is still outstanding: this is the layer-boundary pattern.
        let second = boundary_position();
        assert_eq!(first, second);
        assert_eq!(slot_stats().retakes, 1);
        free(first, fake_free).expect("free first");
        free(second, fake_free).expect("free second");
        unlock();
    }

    // Not `#[track_caller]`: the position this helper models is its own body
    // line, so calling it from two places is still one position.
    fn boundary_position() -> *mut c_void {
        let _scope = enter_step("s19_tail_post_mix");
        alloc_test(16_000).expect("boundary operand")
    }

    /// The measurement the item turns on: one position, one phase run three
    /// times in one process, the same address every time. A table that differs in
    /// one position's pointer must compare unequal, so the check can fail.
    #[test]
    fn a_position_keeps_its_address_across_three_runs_of_the_same_phase() {
        let _guard = lock_slots();
        let mut tables = Vec::new();
        for _ in 0..3 {
            let ptr = phase_operand();
            // The handle is dropped every run (a step's locals are), and the
            // next run must still get the same bytes.
            free(ptr, fake_free).expect("free");
            tables.push(positions());
        }
        assert_eq!(tables[0].len(), 1);
        assert!(positions_identical(&tables[0], &tables[1]));
        assert!(positions_identical(&tables[1], &tables[2]));
        let json = positions_json(&tables, &[]);
        assert_eq!(json["identical_all"], serde_json::Value::Bool(true));
        assert_eq!(json["identical_after_first"], serde_json::Value::Bool(true));
        assert_eq!(json["runs"], serde_json::json!(3));
        assert_eq!(json["positions"], serde_json::json!(1));
        // A table with a different pointer is a different address surface, and
        // the differing row is what the report needs.
        let mut moved = tables[2].clone();
        moved[0].ptr += 0x1000;
        assert!(!positions_identical(&tables[2], &moved));
        let differing = positions_differing(&tables[2], &moved, 8);
        assert_eq!(differing.len(), 1);
        assert_eq!(differing[0].0.step, "s5_q_a_kv_proj");
        unlock();
    }

    /// One position of the phase above: a fixed call site, so every run is the
    /// same position.
    fn phase_operand() -> *mut c_void {
        let _scope = enter_step("s5_q_a_kv_proj");
        alloc_test(8_192).expect("phase operand")
    }
}
