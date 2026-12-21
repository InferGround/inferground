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
//! * `DS41F_ALLOC_POOL_KEEP_HOT_MB=<MiB>` (default 0, off) keeps the packed prefill's
//!   large blocks beyond the ceiling, up to that budget, instead of returning them to
//!   the driver at the end of every producer dispatch. See [`KEEP_HOT_ENV`].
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

/// The hot reserve, MiB (default 0: off, the pool behaves exactly as without it).
///
/// Why it exists. With the largest-first policy every packed prefill (producer) dispatch
/// ends by returning its multi-GiB blocks over the ceiling to the driver, and the next
/// dispatch allocates the same blocks again. The driver zeroes every freed block, and the
/// eight ranks' frees queue behind each other in the driver while every GPU idles (40-326
/// ms per producer round, measured). Mature caching allocators do not return memory to the
/// driver in steady state: PyTorch's `free()` only puts a block back in its pool
/// (CUDACachingAllocator.cpp:2475-2480, `free_block` at 3502) and calls `cudaFree` only from
/// `release_block` (4120-4140), which runs on `emptyCache`, on the retry chain of a failed
/// allocation (1784-1791) and on garbage collection.
///
/// So a released block that is **hot** - its class at least [`HOT_MIN_BYTES`], handed out
/// since the current producer dispatch began ([`begin_producer_dispatch`]) - may stay
/// beyond the ceiling while the blocks held that way (the reserve) fit this budget:
///
/// 1. over the ceiling, stale retained blocks larger than it (handed out in neither the
///    current nor the previous producer dispatch) go first, largest first, as before;
/// 2. if it still does not fit, it joins the reserve, after the reserve's own stale
///    blocks made room; only a full reserve leaves it to the largest-first rule;
/// 3. the ceiling counts the blocks under it only: a release that is not hot first moves
///    recent producer blocks larger than it from under the ceiling into the reserve, so a
///    small block is never pushed out by a hot one;
/// 4. a miss may take a retained block of at least [`HOT_MIN_BYTES`] one or two classes
///    larger (at most [`LARGER_REUSE_PERCENT`] percent above the request) before it calls
///    the driver, so a token count that moves the class by one step costs no allocation;
/// 5. a miss the driver refuses for lack of memory releases reserve blocks, then retained
///    blocks, until the request is covered (the smallest block that covers it alone, else
///    largest first), and retries once (PyTorch's `release_available_cached_blocks` and
///    retry, 4003-4048 and 1784-1791).
///
/// None of it runs inside a capture, the graph workspaces' lists and the position slots are
/// not touched, and a reused block carries the same content contract as any other.
pub const KEEP_HOT_ENV: &str = "DS41F_ALLOC_POOL_KEEP_HOT_MB";
/// The smallest class a hot block can have: the producer dispatch's working set (a packed
/// prefill's per-layer buffers are 2.9-4.9 GiB at the official load), not the decode path's.
pub const HOT_MIN_BYTES: usize = 1 << 30;
/// How much larger than the request a retained block served on a miss may be: one or two
/// quarter-octave classes, at most half an octave.
pub const LARGER_REUSE_PERCENT: usize = 41;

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
/// [`KEEP_HOT_ENV`] in bytes once read; `usize::MAX` until then.
static KEEP_HOT_BYTES: AtomicUsize = AtomicUsize::new(usize::MAX);

/// The size class a request of `bytes` is served from.
pub fn class_of(bytes: usize) -> usize {
    class_for(bytes, geometric())
}

/// Where the geometric classes start (`None`: off), as [`class_of`] uses it.
fn geometric() -> Option<usize> {
    #[cfg(test)]
    if let Some(limit) = TEST_GEOMETRIC.with(|cell| cell.get()) {
        return limit;
    }
    geometric_enabled().then(geometric_limit)
}

/// The next one or two classes above `class` that a miss may take a retained block of
/// (`DS41F_ALLOC_POOL_KEEP_HOT_MB`): at least [`HOT_MIN_BYTES`] and at most
/// [`LARGER_REUSE_PERCENT`] percent above `class`, smallest first.
fn larger_classes(class: usize, geometric: Option<usize>) -> impl Iterator<Item = usize> {
    let first = class_for(class + 1, geometric);
    let second = class_for(first + 1, geometric);
    [first, second].into_iter().filter(move |&larger| {
        larger >= HOT_MIN_BYTES && larger.saturating_mul(100) <= class.saturating_mul(100 + LARGER_REUSE_PERCENT)
    })
}

/// Reads a [`KEEP_HOT_ENV`] value: unset or empty is 0 (off), a whole number is that many
/// MiB, anything else is refused with the variable's name.
pub fn keep_hot_mib_from(value: Option<&str>) -> Result<usize, String> {
    match value {
        None | Some("") => Ok(0),
        Some(text) => text
            .parse::<usize>()
            .map_err(|_| format!("{KEEP_HOT_ENV} must be a whole number of MiB, got {text:?}")),
    }
}

/// The hot reserve's budget in bytes, from [`KEEP_HOT_ENV`] (read once; 0: off). A value
/// that is not a whole number of MiB stops the process with the variable's name.
pub fn keep_hot_bytes() -> usize {
    #[cfg(test)]
    if let Some(bytes) = TEST_KEEP_HOT.with(|cell| cell.get()) {
        return bytes;
    }
    let cached = KEEP_HOT_BYTES.load(Ordering::Relaxed);
    if cached != usize::MAX {
        return cached;
    }
    let mib = keep_hot_mib_from(std::env::var(KEEP_HOT_ENV).ok().as_deref()).unwrap_or_else(|error| panic!("{error}"));
    let bytes = mib.saturating_mul(1 << 20).min(usize::MAX - 1);
    KEEP_HOT_BYTES.store(bytes, Ordering::Relaxed);
    bytes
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
    #[cfg(test)]
    if let Some(bytes) = TEST_CAP.with(|cell| cell.get()) {
        return bytes;
    }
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
    /// The eviction timing, off in tests unless a test asks for it.
    static TEST_EVICT_TIMING: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(Some(false)) };
    /// The hot reserve's budget in bytes: off in tests unless a test sets one.
    static TEST_KEEP_HOT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(Some(0)) };
    /// The ceiling in bytes; unset reads the environment (the 8 GiB default in tests).
    static TEST_CAP: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Where the geometric classes start (`Some(None)`: off); unset reads the environment.
    static TEST_GEOMETRIC: std::cell::Cell<Option<Option<usize>>> = const { std::cell::Cell::new(None) };
    /// The largest-first eviction policy and the per-workspace lists; unset reads the environment.
    static TEST_EVICT_LARGEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_WORKSPACE_FREE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Sets the hot reserve's budget, the ceiling, the geometric classes, the largest-first
/// policy and the per-workspace lists for the calling thread (tests only; `None` reads the
/// environment, as the default test state does for all but the budget, which is 0).
#[cfg(test)]
pub fn set_test_reserve(
    keep_hot: Option<usize>,
    cap: Option<usize>,
    geometric: Option<Option<usize>>,
    evict_largest: Option<bool>,
    workspace_free: Option<bool>,
) {
    TEST_KEEP_HOT.with(|cell| cell.set(keep_hot));
    TEST_CAP.with(|cell| cell.set(cap));
    TEST_GEOMETRIC.with(|cell| cell.set(geometric));
    TEST_EVICT_LARGEST.with(|cell| cell.set(evict_largest));
    TEST_WORKSPACE_FREE.with(|cell| cell.set(workspace_free));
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

/// Turns the eviction timing on or off for the calling thread (tests only).
#[cfg(test)]
pub fn set_test_evict_timing(on: Option<bool>) {
    TEST_EVICT_TIMING.with(|cell| cell.set(on));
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
    /// Driver frees of evicted blocks (`evicted`) that `DS41F_SERVE_STEP_LOG=1` counts and times on
    /// the host ([`evict_timing`]): calls, bytes, and the wall time spent inside them.
    pub evict_calls: u64,
    pub evict_bytes: u64,
    pub evict_ns: u64,
    /// Bytes currently on the free list, under the ceiling (the hot reserve is apart).
    pub retained_bytes: usize,
    /// Bytes currently handed out.
    pub live_bytes: usize,
    /// [`KEEP_HOT_ENV`] in bytes (0: off).
    pub keep_hot_bytes: usize,
    /// Bytes and blocks of the hot reserve: released blocks kept beyond the ceiling.
    pub hot_over_bytes: usize,
    pub hot_blocks: usize,
    /// Releases the reserve kept instead of handing them to the driver.
    pub hot_kept: u64,
    /// Misses served from the reserve at the request's own class, and from a retained block
    /// one or two classes larger.
    pub hot_reused: u64,
    pub larger_reused: u64,
    /// Misses the driver refused for lack of memory, retried once after releasing blocks.
    pub oom_retries: u64,
    /// Retained (both sides of the ceiling) plus live: the pool's whole footprint.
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
    /// Rounded size -> freed blocks under the ceiling, last in first out, each with the
    /// producer dispatch it was last handed out in (see `dispatch`).
    free: HashMap<usize, Vec<(usize, u64)>>,
    /// `DS41F_ALLOC_POOL_WORKSPACE_FREE=1`: blocks released inside a graph
    /// workspace, kept for that workspace only, keyed by (workspace, class).
    ws_free: HashMap<(u64, usize), Vec<usize>>,
    /// [`KEEP_HOT_ENV`]: the hot reserve, blocks kept beyond the ceiling, in the same
    /// layout as `free`; `hot_over` is their bytes.
    hot: HashMap<usize, Vec<(usize, u64)>>,
    hot_over: usize,
    /// Pointer -> (class, step ordinal it was handed out in, owned by the pool, producer
    /// dispatch it was handed out in).
    live: HashMap<usize, (usize, u32, bool, u64)>,
    /// Producer (packed prefill) dispatches begun while the reserve is on; 0 before the
    /// first one, and always 0 with the reserve off.
    dispatch: u64,
    hot_kept: u64,
    hot_reused: u64,
    larger_reused: u64,
    oom_retries: u64,
    /// Bytes on `free` and `ws_free`: what the ceiling bounds.
    retained: usize,
    live_bytes: usize,
    /// Highest `live_bytes` since the last [`take_live_high`] (the serving step log's per-dispatch
    /// transient peak, which the live figure at the end of a dispatch does not show).
    live_high: usize,
    peak_reserved: usize,
    requests: u64,
    fresh: u64,
    reused: u64,
    evicted: u64,
    /// [`PoolStats::evict_calls`], `evict_bytes`, `evict_ns`; and the longest timed call since
    /// [`take_evict_max`], as (ns, bytes).
    evict_calls: u64,
    evict_bytes: u64,
    evict_ns: u64,
    evict_max: (u64, u64),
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
            hot: HashMap::new(),
            hot_over: 0,
            live: HashMap::new(),
            dispatch: 0,
            hot_kept: 0,
            hot_reused: 0,
            larger_reused: 0,
            oom_retries: 0,
            retained: 0,
            live_bytes: 0,
            live_high: 0,
            peak_reserved: 0,
            requests: 0,
            fresh: 0,
            reused: 0,
            evicted: 0,
            evict_calls: 0,
            evict_bytes: 0,
            evict_ns: 0,
            evict_max: (0, 0),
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
        self.retained + self.hot_over + self.live_bytes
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
///
/// `release` is the driver free, used only by the hot reserve's out-of-memory retry
/// ([`KEEP_HOT_ENV`]), which hands retained blocks back before it asks again.
pub fn alloc(
    bytes: usize,
    site: &'static core::panic::Location<'static>,
    raw: RawAlloc,
    fill: RawFill,
    release: RawFree,
) -> Result<*mut c_void, String> {
    let handout = alloc_reported(bytes, site, raw, fill, release)?;
    note_handout(handout);
    Ok(handout.ptr)
}

/// Where a pool hit came from: the ceiling's lists (a graph workspace's own included) or
/// the hot reserve, at the request's class or one or two classes larger.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Retained,
    Reserve,
    LargerRetained,
    LargerReserve,
}

/// [`alloc`] with the report, for the pool to file before it returns the pointer.
fn alloc_reported(
    bytes: usize,
    site: &'static core::panic::Location<'static>,
    raw: RawAlloc,
    fill: RawFill,
    release: RawFree,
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
            pool.live.insert(ptr, (class, ordinal, false, 0));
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
            Some(blocks) => blocks.pop().map(|(ptr, _)| ptr),
            None => None,
        },
    };
    // The hot reserve (off: never consulted), outside a capture only: the request's own
    // class in the reserve, then a retained producer-size block one or two classes larger.
    let keep_hot = keep_hot_bytes() != 0 && !crate::cudamem::capture_active();
    let (reused, block, source) = match reused {
        Some(ptr) => (Some(ptr), class, Source::Retained),
        None if keep_hot => match take_reserved(&mut pool, class) {
            Some((ptr, block, source)) => (Some(ptr), block, source),
            None => (None, class, Source::Retained),
        },
        None => (None, class, Source::Retained),
    };
    if let Some(ptr) = reused {
        // A block one or two classes larger is handed out as itself: it is filed, cleared,
        // and later released under its own class; the caller addresses its own span of it,
        // as with any request below its class.
        let request = class;
        let class = block;
        match source {
            Source::Retained => {}
            Source::Reserve => pool.hot_reused += 1,
            Source::LargerRetained | Source::LargerReserve => pool.larger_reused += 1,
        }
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
        if source == Source::Retained {
            // `take_reserved` did its own lists' accounting.
            pool.retained = pool.retained.saturating_sub(class);
        }
        let ordinal = pool.ordinal;
        let dispatch = pool.dispatch;
        pool.live.insert(ptr, (class, ordinal, true, dispatch));
        pool.live_bytes += class;
        pool.live_high = pool.live_high.max(pool.live_bytes);
        if census {
            pool.note_request(class, ptr, false);
            pool.note_shape(request);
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
    let out = match raw(class) {
        Ok(out) => out,
        Err(first) if keep_hot && crate::cudamem::is_out_of_memory(&first) => {
            retry_after_release(class, raw, release, first)?
        }
        Err(first) => return Err(first),
    };
    let mut pool = inner();
    let ptr = out as usize;
    let ordinal = pool.ordinal;
    let dispatch = pool.dispatch;
    pool.live.insert(ptr, (class, ordinal, true, dispatch));
    pool.live_bytes += class;
    pool.live_high = pool.live_high.max(pool.live_bytes);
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
        pool.live.insert(ptr, (capacity, ordinal, true, 0));
        pool.live_bytes += capacity;
        pool.live_high = pool.live_high.max(pool.live_bytes);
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
    pool.live.insert(ptr, (capacity, ordinal, true, 0));
    pool.live_bytes += capacity;
    pool.live_high = pool.live_high.max(pool.live_bytes);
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
    let Some((class, alloc_ordinal, owned, dispatch)) = pool.live.remove(&address) else {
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
        pool.free.entry(class).or_default().push((address, dispatch));
        return Ok(());
    }
    let mut victims = Vec::new();
    // The hot reserve (`DS41F_ALLOC_POOL_KEEP_HOT_MB`; off, this is skipped and the rest is
    // the pool's rule as it was). Never inside a capture.
    let budget = keep_hot_bytes();
    if budget != 0
        && !crate::cudamem::capture_active()
        && keep_hot(&mut pool, address, class, dispatch, budget, &mut victims)
    {
        drop(pool);
        return evict_to_driver(&victims, raw);
    }
    // A packed prefill frees multi-GiB blocks that fill the ceiling; with the
    // default policy every later small block then goes to the driver, so a decode graph's
    // capture finds no block its warm walk released (CUDA error 900). `DS41F_ALLOC_POOL_EVICT_LARGEST=1`
    // evicts retained blocks larger than this one, largest first, until it fits. Never
    // inside a capture, where the driver free is not allowed.
    if evict_largest_enabled() && !crate::cudamem::capture_active() {
        largest_first(&mut pool, address, class, dispatch, &mut victims);
        drop(pool);
        // The victims, largest first, then this block if it did not fit.
        return evict_to_driver(&victims, raw);
    }
    pool.evicted += 1;
    victims.push((address, class));
    drop(pool);
    evict_to_driver(&victims, raw)
}

/// The largest-first rule of [`free`]: retained blocks larger than the released one go to
/// `victims`, largest first, until it fits under the ceiling; if it still does not, it goes
/// to `victims` itself.
fn largest_first(pool: &mut Inner, address: usize, class: usize, dispatch: u64, victims: &mut Vec<(usize, usize)>) {
    let cap = cap_bytes();
    let mut larger: Vec<usize> = pool.free.keys().copied().filter(|&size| size > class).collect();
    larger.sort_unstable_by(|a, b| b.cmp(a));
    'evict: for size in larger {
        while pool.retained + class > cap {
            let Some(list) = pool.free.get_mut(&size) else { break };
            let Some((victim, _)) = list.pop() else { break };
            if list.is_empty() {
                pool.free.remove(&size);
            }
            pool.retained -= size;
            pool.evicted += 1;
            victims.push((victim, size));
        }
        if pool.retained + class <= cap {
            break 'evict;
        }
    }
    let fits = pool.retained + class <= cap;
    if fits {
        pool.retained += class;
        pool.free.entry(class).or_default().push((address, dispatch));
    } else {
        pool.evicted += 1;
        victims.push((address, class));
    }
}

/// Opens a producer (packed prefill) dispatch for the hot reserve: blocks handed out from
/// here on are hot when released ([`KEEP_HOT_ENV`]). A no-op with the reserve off.
pub fn begin_producer_dispatch() {
    if keep_hot_bytes() == 0 {
        return;
    }
    inner().dispatch += 1;
}

/// A released block is hot: its class is the producer's (at least [`HOT_MIN_BYTES`]) and it
/// was handed out since the current producer dispatch began (`now`).
fn is_hot(class: usize, dispatch: u64, now: u64) -> bool {
    class >= HOT_MIN_BYTES && dispatch != 0 && dispatch == now
}

/// A retained block was handed out in the current or the previous producer dispatch: one the
/// running dispatch may still ask for again. Every other retained block is stale.
fn is_recent(dispatch: u64, now: u64) -> bool {
    dispatch != 0 && dispatch + 1 >= now
}

/// The hot reserve's part of [`free`] for a block over the ceiling (outside a capture, with a
/// budget of `budget` bytes). True when the block was kept, under the ceiling or in the
/// reserve, with `victims` holding the blocks to hand to the driver; false leaves the block
/// (and the ceiling as this left it) to the largest-first rule.
fn keep_hot(
    pool: &mut Inner,
    address: usize,
    class: usize,
    dispatch: u64,
    budget: usize,
    victims: &mut Vec<(usize, usize)>,
) -> bool {
    let cap = cap_bytes();
    let now = pool.dispatch;
    if is_hot(class, dispatch, now) {
        // Stale blocks larger than this one first, largest first: the largest-first rule
        // restricted to the blocks the running dispatch will not ask for.
        if evict_largest_enabled() {
            evict_stale(pool, class, cap, now, victims);
            if pool.retained + class <= cap {
                pool.retained += class;
                pool.free.entry(class).or_default().push((address, dispatch));
                return true;
            }
        }
        // Then the reserve, after its own stale blocks made room.
        if pool.hot_over + class > budget {
            evict_stale_reserve(pool, class, budget, now, victims);
        }
        if pool.hot_over + class <= budget {
            pool.hot_over += class;
            pool.hot.entry(class).or_default().push((address, dispatch));
            pool.hot_kept += 1;
            return true;
        }
        return false;
    }
    // Not hot: the ceiling counts the blocks under it only, so recent producer blocks larger
    // than this one leave it for the reserve (no driver call) before anything is evicted.
    demote_recent(pool, class, cap, budget, now);
    if pool.retained + class <= cap {
        pool.retained += class;
        pool.free.entry(class).or_default().push((address, dispatch));
        return true;
    }
    false
}

/// Moves stale blocks larger than `class` from under the ceiling to `victims`, largest first,
/// until `class` more bytes fit under `cap`.
fn evict_stale(pool: &mut Inner, class: usize, cap: usize, now: u64, victims: &mut Vec<(usize, usize)>) {
    let mut larger: Vec<usize> = pool.free.keys().copied().filter(|&size| size > class).collect();
    larger.sort_unstable_by(|a, b| b.cmp(a));
    for size in larger {
        if pool.retained + class <= cap {
            return;
        }
        let Some(list) = pool.free.get_mut(&size) else { continue };
        let mut index = list.len();
        while index > 0 && pool.retained + class > cap {
            index -= 1;
            if !is_recent(list[index].1, now) {
                let (victim, _) = list.remove(index);
                pool.retained -= size;
                pool.evicted += 1;
                victims.push((victim, size));
            }
        }
        if list.is_empty() {
            pool.free.remove(&size);
        }
    }
}

/// Moves stale blocks of the reserve to `victims`, largest first, until `class` more bytes
/// fit the budget.
fn evict_stale_reserve(pool: &mut Inner, class: usize, budget: usize, now: u64, victims: &mut Vec<(usize, usize)>) {
    let mut sizes: Vec<usize> = pool.hot.keys().copied().collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    for size in sizes {
        if pool.hot_over + class <= budget {
            return;
        }
        let Some(list) = pool.hot.get_mut(&size) else { continue };
        let mut index = list.len();
        while index > 0 && pool.hot_over + class > budget {
            index -= 1;
            if !is_recent(list[index].1, now) {
                let (victim, _) = list.remove(index);
                pool.hot_over -= size;
                pool.evicted += 1;
                victims.push((victim, size));
            }
        }
        if list.is_empty() {
            pool.hot.remove(&size);
        }
    }
}

/// Moves recent producer blocks larger than `class` from under the ceiling into the reserve,
/// largest first, while the reserve has room, until `class` more bytes fit under `cap`.
fn demote_recent(pool: &mut Inner, class: usize, cap: usize, budget: usize, now: u64) {
    let mut larger: Vec<usize> =
        pool.free.keys().copied().filter(|&size| size > class && size >= HOT_MIN_BYTES).collect();
    larger.sort_unstable_by(|a, b| b.cmp(a));
    for size in larger {
        if pool.retained + class <= cap {
            return;
        }
        if pool.hot_over + size > budget {
            continue;
        }
        let Some(list) = pool.free.get_mut(&size) else { continue };
        let mut moved = Vec::new();
        let mut index = list.len();
        while index > 0 && pool.retained + class > cap && pool.hot_over + size <= budget {
            index -= 1;
            if is_recent(list[index].1, now) {
                moved.push(list.remove(index));
                pool.retained -= size;
                pool.hot_over += size;
            }
        }
        if list.is_empty() {
            pool.free.remove(&size);
        }
        if !moved.is_empty() {
            pool.hot.entry(size).or_default().extend(moved.into_iter().rev());
        }
    }
}

/// A miss's block from the hot reserve: the request's own class there, else a retained block
/// one or two classes larger ([`larger_classes`]), the reserve's first. Takes it off its list
/// and out of that list's bytes; `None` when there is none.
fn take_reserved(pool: &mut Inner, class: usize) -> Option<(usize, usize, Source)> {
    if let Some((ptr, _)) = pool.hot.get_mut(&class).and_then(Vec::pop) {
        pool.hot_over -= class;
        return Some((ptr, class, Source::Reserve));
    }
    for larger in larger_classes(class, geometric()) {
        if let Some((ptr, _)) = pool.hot.get_mut(&larger).and_then(Vec::pop) {
            pool.hot_over -= larger;
            return Some((ptr, larger, Source::LargerReserve));
        }
        if let Some((ptr, _)) = pool.free.get_mut(&larger).and_then(Vec::pop) {
            pool.retained -= larger;
            return Some((ptr, larger, Source::LargerRetained));
        }
    }
    None
}

/// The out-of-memory path of a miss with the hot reserve on (outside a capture): the first step
/// of PyTorch's retry chain (CUDACachingAllocator.cpp:1784-1791). Blocks of the reserve, then
/// retained blocks under the ceiling, go back to the driver until they cover `class`, as
/// `release_available_cached_blocks` (4003-4048) picks them ([`release_covering`]; the graph
/// workspaces' lists and the slots are left alone); CUDA's error state of the refused call is
/// cleared (`alloc_block`, 3929-3948) and the driver is asked once more. PyTorch's second
/// fallback (every cached block, another try) is not taken: one retry, and its refusal is
/// reported with the first. Nothing to release: the first error stands.
fn retry_after_release(class: usize, raw: RawAlloc, release: RawFree, first: String) -> Result<*mut c_void, String> {
    let victims = {
        let mut guard = inner();
        let pool = &mut *guard;
        pool.oom_retries += 1;
        let mut victims = Vec::new();
        let from_reserve = release_covering(&mut pool.hot, class, &mut victims);
        pool.hot_over -= from_reserve;
        let from_retained = release_covering(&mut pool.free, class.saturating_sub(from_reserve), &mut victims);
        pool.retained -= from_retained;
        pool.evicted += victims.len() as u64;
        victims
    };
    let _ = crate::cudamem::take_last_error();
    if victims.is_empty() {
        return Err(first);
    }
    let bytes: usize = victims.iter().map(|&(_, size)| size).sum();
    evict_to_driver(&victims, release)?;
    raw(class).map_err(|second| {
        format!("{second} (retried once after returning {} retained blocks, {bytes} bytes; first: {first})", victims.len())
    })
}

/// Moves blocks of `lists` to `victims` to cover `need` bytes, as PyTorch's
/// `release_available_cached_blocks` (CUDACachingAllocator.cpp:4003-4048) does: the smallest
/// block that covers it alone, else blocks largest first until they cover it (or the lists are
/// empty). Returns the bytes moved.
fn release_covering(lists: &mut HashMap<usize, Vec<(usize, u64)>>, need: usize, victims: &mut Vec<(usize, usize)>) -> usize {
    if need == 0 {
        return 0;
    }
    let single = lists.iter().filter(|(size, list)| **size >= need && !list.is_empty()).map(|(&size, _)| size).min();
    if let Some(size) = single {
        if let Some(list) = lists.get_mut(&size) {
            if let Some((victim, _)) = list.pop() {
                if list.is_empty() {
                    lists.remove(&size);
                }
                victims.push((victim, size));
                return size;
            }
        }
    }
    let mut sizes: Vec<usize> = lists.keys().copied().collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let mut released = 0;
    for size in sizes {
        if released >= need {
            break;
        }
        let Some(list) = lists.get_mut(&size) else { continue };
        while released < need {
            let Some((victim, _)) = list.pop() else { break };
            released += size;
            victims.push((victim, size));
        }
        if list.is_empty() {
            lists.remove(&size);
        }
    }
    released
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
    #[cfg(test)]
    if let Some(on) = TEST_WORKSPACE_FREE.with(|cell| cell.get()) {
        return on;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_ALLOC_POOL_WORKSPACE_FREE").as_deref() == Ok("1"))
}

/// The step log's eviction timing: with `DS41F_SERVE_STEP_LOG=1` (read once) the pool counts the
/// driver frees of the blocks it evicts and times each one on the host ([`evict_to_driver`]); off, the
/// eviction path does no extra work. Host timestamps and byte counts only: no device call is added.
fn evict_timing() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_EVICT_TIMING.with(|cell| cell.get()) {
        return on;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_SERVE_STEP_LOG").as_deref() == Ok("1"))
}

/// Hands evicted blocks, `(address, bytes)`, to the driver in order, stopping at the first failure.
/// Under [`evict_timing`] each call is timed with a pair of host timestamps and the calls, bytes,
/// time and the longest call go into the pool's counters with one lock at the end.
fn evict_to_driver(blocks: &[(usize, usize)], raw: RawFree) -> Result<(), String> {
    if !evict_timing() {
        for &(block, _) in blocks {
            raw(block as *mut c_void)?;
        }
        return Ok(());
    }
    let (mut calls, mut bytes, mut ns, mut longest) = (0u64, 0u64, 0u64, (0u64, 0u64));
    let mut result = Ok(());
    for &(block, size) in blocks {
        let started = std::time::Instant::now();
        result = raw(block as *mut c_void);
        let took = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        calls += 1;
        bytes += size as u64;
        ns = ns.saturating_add(took);
        if took > longest.0 {
            longest = (took, size as u64);
        }
        if result.is_err() {
            break;
        }
    }
    let mut pool = inner();
    pool.evict_calls += calls;
    pool.evict_bytes += bytes;
    pool.evict_ns = pool.evict_ns.saturating_add(ns);
    if longest.0 > pool.evict_max.0 {
        pool.evict_max = longest;
    }
    result
}

/// The longest timed eviction free since the last call, as (ns, bytes), and a fresh start.
pub fn take_evict_max() -> (u64, u64) {
    std::mem::take(&mut inner().evict_max)
}

/// The largest-first eviction policy of [`free`] (`DS41F_ALLOC_POOL_EVICT_LARGEST=1`).
fn evict_largest_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_EVICT_LARGEST.with(|cell| cell.get()) {
        return on;
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_ALLOC_POOL_EVICT_LARGEST").as_deref() == Ok("1"))
}

/// The highest live byte count since the previous call (or since the start), then restarts the
/// count from the bytes live now: called once per serving dispatch, it is that dispatch's peak.
pub fn take_live_high() -> usize {
    let mut pool = inner();
    let high = pool.live_high.max(pool.live_bytes);
    pool.live_high = pool.live_bytes;
    high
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
        evict_calls: pool.evict_calls,
        evict_bytes: pool.evict_bytes,
        evict_ns: pool.evict_ns,
        retained_bytes: pool.retained,
        live_bytes: pool.live_bytes,
        keep_hot_bytes: keep_hot_bytes(),
        hot_over_bytes: pool.hot_over,
        hot_blocks: pool.hot.values().map(Vec::len).sum(),
        hot_kept: pool.hot_kept,
        hot_reused: pool.hot_reused,
        larger_reused: pool.larger_reused,
        oom_retries: pool.oom_retries,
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
    pool.evict_calls = 0;
    pool.evict_bytes = 0;
    pool.evict_ns = 0;
    pool.evict_max = (0, 0);
    pool.hot_kept = 0;
    pool.hot_reused = 0;
    pool.larger_reused = 0;
    pool.oom_retries = 0;
    pool.dispatch = 0;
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
        if let Some((class, _, true, _)) = pool.live.remove(&ptr) {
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
    let mut blocks: Vec<usize> = pool.free.drain().flat_map(|(_, list)| list).map(|(ptr, _)| ptr).collect();
    blocks.extend(pool.ws_free.drain().flat_map(|(_, list)| list));
    blocks.extend(pool.hot.drain().flat_map(|(_, list)| list).map(|(ptr, _)| ptr));
    pool.retained = 0;
    pool.hot_over = 0;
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
        "keep_hot_env": KEEP_HOT_ENV,
        "keep_hot_gib": bytes_to_gib(stats.keep_hot_bytes as u64),
        "hot_over_gib": bytes_to_gib(stats.hot_over_bytes as u64),
        "hot_blocks": stats.hot_blocks,
        "hot_kept": stats.hot_kept,
        "hot_reused": stats.hot_reused,
        "larger_reused": stats.larger_reused,
        "oom_retries": stats.oom_retries,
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
        alloc(bytes, core::panic::Location::caller(), fake_alloc, fake_fill, fake_free)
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

    fn slow_free(ptr: *mut c_void) -> Result<(), String> {
        std::thread::sleep(std::time::Duration::from_millis(1));
        fake_free(ptr)
    }

    fn refuses_block_two(ptr: *mut c_void) -> Result<(), String> {
        if ptr as usize == 2 { Err("the driver refused".into()) } else { Ok(()) }
    }

    fn nothing_free(_ptr: *mut c_void) -> Result<(), String> {
        Ok(())
    }

    /// Eviction timing: off (no step log), the driver frees of evicted blocks are not counted; on,
    /// each is counted with its bytes and host time, the longest is taken once, and a failing free
    /// stops the run and is still counted.
    #[test]
    fn evicted_driver_frees_are_counted_and_timed_only_under_the_step_log() {
        let _guard = lock();
        let huge = cap_bytes() + (64 << 20);
        let block = alloc_test(huge).expect("huge");
        free(block, fake_free).expect("free huge");
        let off = stats();
        assert_eq!(off.evicted, 1);
        assert_eq!((off.evict_calls, off.evict_bytes, off.evict_ns), (0, 0, 0), "no timing without the step log");
        assert_eq!(take_evict_max(), (0, 0));
        set_test_evict_timing(Some(true));
        for _ in 0..2 {
            let block = alloc_test(huge).expect("huge");
            free(block, slow_free).expect("free huge");
        }
        let on = stats();
        assert_eq!((on.evicted, on.evict_calls), (3, 2));
        assert!(on.evict_bytes >= 2 * huge as u64 && on.evict_bytes.is_multiple_of(2), "{}", on.evict_bytes);
        assert!(on.evict_ns >= 2_000_000, "each free is timed: {} ns", on.evict_ns);
        let (longest, bytes) = take_evict_max();
        assert!((1_000_000..=on.evict_ns).contains(&longest), "{longest}");
        assert_eq!(bytes, on.evict_bytes / 2);
        assert_eq!(take_evict_max(), (0, 0), "taken once");
        assert!(evict_to_driver(&[(1, 10), (2, 20), (3, 30)], refuses_block_two).is_err());
        let failed = stats();
        assert_eq!((failed.evict_calls - on.evict_calls, failed.evict_bytes - on.evict_bytes), (2, 30));
        set_test_evict_timing(Some(false));
        unlock();
    }

    /// Micro-benchmark of what the eviction timing adds per driver free, against a free that does
    /// nothing: one block per call (one lock per free, the worst case) and 25 per call. Run with
    /// `-- --ignored --nocapture evict_timing_overhead`.
    #[test]
    #[ignore]
    fn evict_timing_overhead() {
        let _guard = lock();
        for batch in [1usize, 25] {
            let blocks: Vec<(usize, usize)> = (1..=batch).map(|i| (i, i << 20)).collect();
            let calls = 2_000_000 / batch;
            let per_free = |on: bool| {
                set_test_evict_timing(Some(on));
                (0..5)
                    .map(|_| {
                        let started = std::time::Instant::now();
                        for _ in 0..calls {
                            evict_to_driver(std::hint::black_box(&blocks), nothing_free).expect("free");
                        }
                        started.elapsed().as_nanos() as f64 / (calls * batch) as f64
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            let (off, on) = (per_free(false), per_free(true));
            println!("EVICT_TIMING_OVERHEAD batch={batch} ns_per_free off={off:.1} on={on:.1} added={:.1}", on - off);
        }
        set_test_evict_timing(Some(false));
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

    // -----------------------------------------------------------------------
    // the hot reserve (DS41F_ALLOC_POOL_KEEP_HOT_MB)
    // -----------------------------------------------------------------------

    const MIB: usize = 1 << 20;
    const GIB: usize = 1 << 30;

    /// Blocks handed to the driver, in order, with the bytes the driver was asked for.
    static FREED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    /// A device with a memory limit, for the out-of-memory path: bytes in use and the limit.
    static DEVICE_USED: AtomicUsize = AtomicUsize::new(0);
    static DEVICE_LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);
    static DEVICE_REFUSED: AtomicUsize = AtomicUsize::new(0);

    /// The driver free stand-in that records what it was handed.
    fn logging_free(ptr: *mut c_void) -> Result<(), String> {
        let address = ptr as usize;
        let bytes = sizes().lock().unwrap_or_else(|poisoned| poisoned.into_inner()).remove(&address).unwrap_or(0);
        DEVICE_USED.fetch_sub(bytes.min(DEVICE_USED.load(AtomicOrdering::SeqCst)), AtomicOrdering::SeqCst);
        FREED.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push((address, bytes));
        fake_free(ptr)
    }

    /// The driver allocation stand-in with a memory limit: past it, the request is refused as
    /// out of memory, as `cudaMalloc` refuses it.
    fn device_alloc(bytes: usize) -> Result<*mut c_void, String> {
        if DEVICE_USED.load(AtomicOrdering::SeqCst) + bytes > DEVICE_LIMIT.load(AtomicOrdering::SeqCst) {
            DEVICE_REFUSED.fetch_add(1, AtomicOrdering::SeqCst);
            return Err("fake cudaMalloc: out of memory".to_string());
        }
        DEVICE_USED.fetch_add(bytes, AtomicOrdering::SeqCst);
        fake_alloc(bytes)
    }

    fn take_freed() -> Vec<(usize, usize)> {
        std::mem::take(&mut *FREED.lock().unwrap_or_else(|poisoned| poisoned.into_inner()))
    }

    /// Takes the shared lock with the hot reserve set up: `budget` and `cap` bytes, the
    /// geometric classes from 1 MiB (the serving setting), the largest-first rule on, no
    /// per-workspace lists, and an unlimited device.
    fn lock_reserve(budget: usize, cap: usize) -> std::sync::MutexGuard<'static, ()> {
        let guard = lock();
        set_test_reserve(Some(budget), Some(cap), Some(Some(MIB)), Some(true), Some(false));
        take_freed();
        DEVICE_USED.store(0, AtomicOrdering::SeqCst);
        DEVICE_LIMIT.store(usize::MAX, AtomicOrdering::SeqCst);
        DEVICE_REFUSED.store(0, AtomicOrdering::SeqCst);
        guard
    }

    fn unlock_reserve() {
        crate::cudamem::set_thread_capturing(false);
        GRAPH_WORKSPACE.with(|cell| cell.set(0));
        release(test_release_noop);
        set_test_reserve(Some(0), None, None, None, None);
        unlock();
    }

    #[track_caller]
    fn take(bytes: usize) -> usize {
        alloc(bytes, core::panic::Location::caller(), device_alloc, fake_fill, logging_free).expect("allocation") as usize
    }

    fn give(ptr: usize) {
        free(ptr as *mut c_void, logging_free).expect("release");
    }

    fn freed_addresses() -> Vec<usize> {
        take_freed().into_iter().map(|(address, _)| address).collect()
    }

    /// The switch: unset or empty is off, a whole number of MiB is taken, anything else is
    /// refused with the variable's name.
    #[test]
    fn keep_hot_switch_takes_whole_mib_and_refuses_the_rest() {
        assert_eq!(keep_hot_mib_from(None), Ok(0));
        assert_eq!(keep_hot_mib_from(Some("")), Ok(0));
        assert_eq!(keep_hot_mib_from(Some("0")), Ok(0));
        assert_eq!(keep_hot_mib_from(Some("20480")), Ok(20480));
        for bad in ["abc", "1.5", "-1", " 5", "5 ", "20G", "0x10"] {
            let error = keep_hot_mib_from(Some(bad)).expect_err(bad);
            assert!(error.contains(KEEP_HOT_ENV) && error.contains(bad), "{error}");
        }
    }

    /// The candidate classes of a miss: the next one or two geometric classes, at most 41% above
    /// the request and at least 1 GiB.
    #[test]
    fn larger_classes_are_one_or_two_steps_within_the_bound() {
        let geometric = Some(MIB);
        let list = |class: usize| larger_classes(class, geometric).collect::<Vec<_>>();
        assert_eq!(list(2 * GIB), vec![5 * GIB / 2], "3 GiB is 50% above 2 GiB");
        assert_eq!(list(5 * GIB / 2), vec![3 * GIB, 7 * GIB / 2]);
        assert_eq!(list(7 * GIB / 2), vec![4 * GIB], "5 GiB is 43% above 3.5 GiB");
        assert_eq!(list(768 * MIB), vec![GIB], "896 MiB is below the producer classes");
        assert!(list(64 * MIB).is_empty());
    }

    /// Budget accounting: over the ceiling a hot release joins the reserve while it fits the
    /// budget, a full reserve leaves the release to the largest-first rule, the next dispatch
    /// takes the reserve's blocks back (no driver call), and the reserve's stale blocks make room
    /// for a hot one.
    #[test]
    fn the_hot_reserve_keeps_releases_up_to_its_budget() {
        let _guard = lock_reserve(6 * GIB, 4 * GIB);
        begin_producer_dispatch();
        let blocks: Vec<usize> = (0..4).map(|_| take(3 * GIB)).collect();
        let calls = driver_calls();
        for &block in &blocks {
            give(block);
        }
        let first = stats();
        assert_eq!((first.retained_bytes, first.hot_over_bytes, first.hot_blocks), (3 * GIB, 6 * GIB, 2));
        assert_eq!((first.hot_kept, first.evicted), (2, 1));
        assert_eq!(freed_addresses(), vec![blocks[3]], "the release over the full budget goes to the driver");
        assert_eq!(first.reserved_bytes, first.retained_bytes + first.hot_over_bytes + first.live_bytes);
        // The next dispatch: one block from under the ceiling, two from the reserve, one fresh.
        begin_producer_dispatch();
        let again: Vec<usize> = (0..4).map(|_| take(3 * GIB)).collect();
        let second = stats();
        assert_eq!(driver_calls(), calls + 1, "three of four requests come back without the driver");
        assert_eq!((second.hot_reused, second.hot_over_bytes, second.retained_bytes), (2, 0, 0));
        for &block in &again {
            give(block);
        }
        assert_eq!(freed_addresses().len(), 1);
        assert!(stats().hot_over_bytes <= 6 * GIB);
        // Two dispatches later the reserve's blocks are stale: a hot release over the ceiling
        // and over the budget hands them back, largest first, and takes their place.
        begin_producer_dispatch();
        begin_producer_dispatch();
        let wide = take(4 * GIB);
        give(wide);
        let reserve: Vec<usize> = again[1..3].to_vec();
        let mut freed = freed_addresses();
        freed.sort_unstable();
        let mut expected = reserve.clone();
        expected.sort_unstable();
        let last = stats();
        assert_eq!(freed, expected, "the stale reserve blocks make room");
        assert_eq!((last.hot_over_bytes, last.hot_blocks), (4 * GIB, 1));
        assert!(last.hot_over_bytes <= 6 * GIB);
        unlock_reserve();
    }

    /// The ceiling counts the blocks under it only: hot releases never push a small block out,
    /// and a small release over a ceiling full of hot blocks moves them into the reserve
    /// instead of handing one to the driver (the reserve off hands the largest one over).
    #[test]
    fn small_blocks_are_never_displaced_by_hot_blocks() {
        let guard = lock_reserve(4 * GIB, GIB);
        begin_producer_dispatch();
        let small: Vec<usize> = (0..16).map(|_| take(64 * MIB)).collect();
        let hot: Vec<usize> = (0..3).map(|_| take(2 * GIB)).collect();
        for &block in &small {
            give(block);
        }
        for &block in &hot {
            give(block);
        }
        let freed = take_freed();
        assert_eq!(freed.iter().map(|&(address, _)| address).collect::<Vec<_>>(), vec![hot[2]]);
        assert!(freed.iter().all(|&(_, bytes)| bytes >= HOT_MIN_BYTES), "no small block went to the driver");
        let after = stats();
        assert_eq!((after.free_blocks, after.retained_bytes, after.hot_over_bytes), (16, GIB, 4 * GIB));
        unlock_reserve();
        drop(guard);
        for (budget, expected_freed) in [(4 * GIB, 0usize), (0, 1)] {
            let _guard = lock_reserve(budget, 4 * GIB);
            begin_producer_dispatch();
            let hot: Vec<usize> = (0..2).map(|_| take(2 * GIB)).collect();
            let small = take(64 * MIB);
            for &block in &hot {
                give(block);
            }
            give(small);
            let freed = take_freed();
            assert_eq!(freed.len(), expected_freed, "budget {budget}");
            assert!(freed.iter().all(|&(_, bytes)| bytes == 2 * GIB), "only a hot block can leave");
            let after = stats();
            assert_eq!(after.retained_bytes, 2 * GIB + 64 * MIB, "the small block stays under the ceiling");
            assert_eq!(after.hot_over_bytes, if budget == 0 { 0 } else { 2 * GIB });
            unlock_reserve();
        }
    }

    /// Inside a capture the reserve adds nothing: a miss does not look in it, a release over the
    /// ceiling takes the path it took before, and an out-of-memory miss is not retried.
    #[test]
    fn the_hot_reserve_adds_no_driver_call_inside_a_capture() {
        let mut windows = Vec::new();
        for budget in [0, 4 * GIB] {
            let _guard = lock_reserve(budget, GIB);
            begin_producer_dispatch();
            let block = take(2 * GIB);
            give(block);
            take_freed();
            let reserve = stats().hot_over_bytes;
            crate::cudamem::set_thread_capturing(true);
            let (calls, refused) = (driver_calls(), DEVICE_REFUSED.load(AtomicOrdering::SeqCst));
            let captured = take(2 * GIB);
            give(captured);
            DEVICE_LIMIT.store(DEVICE_USED.load(AtomicOrdering::SeqCst) + GIB, AtomicOrdering::SeqCst);
            let refusal =
                alloc(3 * GIB, core::panic::Location::caller(), device_alloc, fake_fill, logging_free).expect_err("over the limit");
            crate::cudamem::set_thread_capturing(false);
            let inside = stats();
            windows.push((
                driver_calls() - calls,
                DEVICE_REFUSED.load(AtomicOrdering::SeqCst) - refused,
                take_freed().len(),
                inside.oom_retries,
                inside.hot_reused + inside.larger_reused,
            ));
            assert!(refusal.contains("out of memory") && !refusal.contains("retried"), "{refusal}");
            assert_eq!(inside.hot_over_bytes, reserve, "the reserve is not touched inside a capture");
            unlock_reserve();
        }
        assert_eq!(windows[0], windows[1], "the capture window's driver calls are the same with and without the reserve");
        assert_eq!(windows[1], (1, 1, 1, 0, 0));
    }

    /// An out-of-memory miss outside a capture releases reserve blocks, then retained ones,
    /// only as many as cover the request (one block that covers it alone, else largest first),
    /// and asks once more; the reserve off reports the refusal as before. A second refusal is
    /// reported with the retry.
    #[test]
    fn out_of_memory_releases_then_retries_once() {
        for budget in [8 * GIB, 0] {
            let _guard = lock_reserve(budget, 4 * GIB);
            begin_producer_dispatch();
            let under = take(4 * GIB);
            let kept: Vec<usize> = (0..2).map(|_| take(3 * GIB)).collect();
            give(under);
            for &block in &kept {
                give(block);
            }
            if budget == 0 {
                take_freed();
            }
            DEVICE_LIMIT.store(DEVICE_USED.load(AtomicOrdering::SeqCst), AtomicOrdering::SeqCst);
            let refused = DEVICE_REFUSED.load(AtomicOrdering::SeqCst);
            let result = alloc(5 * GIB, core::panic::Location::caller(), device_alloc, fake_fill, logging_free);
            let after = stats();
            if budget == 0 {
                assert!(result.is_err(), "the reserve off: no retry");
                assert_eq!((after.oom_retries, take_freed().len()), (0, 0));
            } else {
                assert!(result.is_ok(), "{result:?}");
                let mut freed = freed_addresses();
                freed.sort_unstable();
                assert_eq!(freed, kept, "the reserve's two blocks cover the request; the block under the ceiling stays");
                assert_eq!((after.oom_retries, after.hot_over_bytes, after.retained_bytes), (1, 0, 4 * GIB));
                assert_eq!(DEVICE_REFUSED.load(AtomicOrdering::SeqCst), refused + 1, "one refusal, one retry");
            }
            unlock_reserve();
        }
        // One block that covers the request alone goes back instead of several (PyTorch's
        // smallest sufficient block): of 3 and 10 GiB in the reserve, the 10 GiB block.
        {
            let _guard = lock_reserve(14 * GIB, 4 * GIB);
            begin_producer_dispatch();
            let under = take(4 * GIB);
            let small = take(3 * GIB);
            let large = take(10 * GIB);
            for block in [under, small, large] {
                give(block);
            }
            assert_eq!((stats().retained_bytes, stats().hot_over_bytes), (4 * GIB, 13 * GIB));
            DEVICE_LIMIT.store(DEVICE_USED.load(AtomicOrdering::SeqCst), AtomicOrdering::SeqCst);
            let block = alloc(5 * GIB, core::panic::Location::caller(), device_alloc, fake_fill, logging_free).expect("retried");
            assert_eq!(freed_addresses(), vec![large], "the smallest block that covers 5 GiB alone");
            let after = stats();
            assert_eq!((after.oom_retries, after.hot_over_bytes, after.retained_bytes), (1, 3 * GIB, 4 * GIB));
            give(block as usize);
            unlock_reserve();
        }
        // Nothing retained covers it: the retry is refused as well and says so.
        let _guard = lock_reserve(8 * GIB, 4 * GIB);
        begin_producer_dispatch();
        let held = take(6 * GIB);
        let under = take(4 * GIB);
        give(under);
        DEVICE_LIMIT.store(DEVICE_USED.load(AtomicOrdering::SeqCst), AtomicOrdering::SeqCst);
        let error = alloc(5 * GIB, core::panic::Location::caller(), device_alloc, fake_fill, logging_free)
            .expect_err("6 GiB stay live");
        assert!(error.contains("retried once") && error.contains("first:"), "{error}");
        assert_eq!((stats().oom_retries, freed_addresses(), DEVICE_REFUSED.load(AtomicOrdering::SeqCst)), (1, vec![under], 2));
        give(held);
        unlock_reserve();
    }

    /// A miss takes a retained producer block one or two classes larger before it calls the
    /// driver; the block keeps its own class in every count and goes back to its own list. A
    /// block 50% larger is not taken, and the reserve off never does this.
    #[test]
    fn a_miss_takes_a_block_one_or_two_classes_larger() {
        for budget in [4 * GIB, 0] {
            let _guard = lock_reserve(budget, 4 * GIB);
            begin_producer_dispatch();
            let block = take(3 * GIB);
            give(block);
            begin_producer_dispatch();
            let (calls, live) = (driver_calls(), stats().live_bytes);
            let smaller = take(5 * GIB / 2);
            let after = stats();
            if budget == 0 {
                assert_eq!(driver_calls(), calls + 1, "the reserve off: a fresh block");
                assert_ne!(smaller, block);
                give(smaller);
                unlock_reserve();
                continue;
            }
            assert_eq!(smaller, block, "the 3 GiB block serves the 2.5 GiB request");
            assert_eq!(driver_calls(), calls);
            assert_eq!((after.larger_reused, after.live_bytes - live, after.retained_bytes), (1, 3 * GIB, 0));
            let census = census();
            let row = |class: usize| census.classes.iter().find(|row| row.class_bytes == class).copied();
            assert_eq!(row(3 * GIB).map(|row| (row.requests, row.fresh, row.peak_live)), Some((2, 1, 1)));
            assert!(row(5 * GIB / 2).is_none(), "no 2.5 GiB block exists");
            give(smaller);
            let back = stats();
            assert_eq!((back.retained_bytes, back.live_bytes), (3 * GIB, live), "it went back as a 3 GiB block");
            let calls = driver_calls();
            let two = take(2 * GIB);
            assert_eq!(driver_calls(), calls + 1, "3 GiB is half again 2 GiB: not taken");
            give(two);
            unlock_reserve();
        }
    }

    // -----------------------------------------------------------------------
    // replay: a census-shaped allocation sequence through the pool and through
    // the decisions as they were before the hot reserve
    // -----------------------------------------------------------------------

    /// One operation of an allocation sequence.
    #[derive(Clone, Copy, Debug)]
    enum Op {
        /// A producer (packed prefill) dispatch begins.
        Dispatch,
        /// Handle `.0` requests `.1` bytes.
        Alloc(usize, usize),
        /// Handle `.0` is released.
        Free(usize),
        /// A decode graph capture begins (`true`) or ends.
        Capture(bool),
        /// Requests and releases from here on run in this graph workspace (0: none).
        Workspace(u64),
    }

    /// What the pool did for one operation: an allocation's block and whether the driver was
    /// asked, and the blocks handed to the driver, in order.
    #[derive(Debug, PartialEq, Eq)]
    enum Decision {
        Alloc { ptr: usize, fresh: bool, freed: Vec<usize> },
        Free { freed: Vec<usize> },
        None,
    }

    /// The sequence and where each round (one producer dispatch and its decode steps) starts.
    #[derive(Default)]
    struct Trace {
        ops: Vec<Op>,
        rounds: Vec<usize>,
        next: usize,
    }

    impl Trace {
        fn alloc(&mut self, bytes: usize) -> usize {
            let id = self.next;
            self.next += 1;
            self.ops.push(Op::Alloc(id, bytes));
            id
        }

        fn free(&mut self, id: usize) {
            self.ops.push(Op::Free(id));
        }
    }

    /// The round the replay's steady stretch starts at: from here every round has the same
    /// shapes, no capture and no graph workspace.
    const STEADY_FROM: usize = 24;
    const ROUNDS: usize = 40;

    /// A census-shaped sequence: resident buffers, then rounds of one packed prefill dispatch
    /// and twelve decode steps. A dispatch holds two dispatch-wide buffers of rows x 1.7-1.8 MiB
    /// (3-4 GiB classes at 2,000 rows, the producer's multi-GiB blocks) and walks six layers that
    /// each allocate four buffers of rows x 10, 40, 600 and 4 KiB, carry two of them into the
    /// next layer, and use two transient buffers of rows x 2.3 and 1.3 MiB in between; the row
    /// counts drift between 1,600 and 2,450 (the packed rows a rank sees vary that much). Decode
    /// steps allocate five blocks of 64 KiB to 12 MiB and keep one across a step. Some rounds run
    /// three steps inside a capture (one of them releasing a block larger than any ceiling) or a
    /// graph workspace. From [`STEADY_FROM`] on, every round repeats one shape.
    fn census_trace() -> Trace {
        const ROWS: [usize; 12] = [1800, 2100, 1650, 2400, 1900, 1750, 2250, 2000, 1600, 2350, 1950, 2150];
        let mut trace = Trace::default();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as usize
        };
        for index in 0..24 {
            trace.alloc((64 << 10) << (index % 7));
        }
        for round in 0..ROUNDS {
            let steady = round >= STEADY_FROM;
            let rows = if steady { 2000 } else { ROWS[round % ROWS.len()] + random() % 64 };
            trace.rounds.push(trace.ops.len());
            trace.ops.push(Op::Dispatch);
            let wide: Vec<usize> = (0..2).map(|k| trace.alloc(rows * ((1700 + 100 * k) << 10))).collect();
            let mut carried = Vec::new();
            for layer in 0..6 {
                let hidden = trace.alloc(rows * (10 << 10));
                let mid = trace.alloc(rows * (40 << 10) + layer * (256 << 10));
                let big = trace.alloc(rows * (600 << 10));
                let small = trace.alloc(rows * (4 << 10));
                // Two transient producer buffers of neighbouring clusters, the larger released first.
                let up = trace.alloc(rows * (2300 << 10));
                let down = trace.alloc(rows * (1300 << 10));
                trace.free(up);
                trace.free(down);
                trace.free(hidden);
                trace.free(small);
                for id in carried.drain(..) {
                    trace.free(id);
                }
                carried.extend([mid, big]);
            }
            // The dispatch's end releases its wide buffers before or after the last layer's: with
            // the wide ones first, the smaller releases that follow find them retained over the
            // ceiling (the old rule evicts them, larger first); the other order evicts the wide
            // ones themselves.
            let mut tail = wide;
            if steady || round % 2 == 0 {
                tail.extend(carried.drain(..));
            } else {
                tail.splice(0..0, carried.drain(..));
            }
            for id in tail {
                trace.free(id);
            }
            let capture = !steady && round % 5 == 2;
            let workspace = !steady && round % 4 == 1;
            let mut kept = None;
            for step in 0..12 {
                match step {
                    3 if capture => trace.ops.push(Op::Capture(true)),
                    6 if capture => trace.ops.push(Op::Capture(false)),
                    _ => {}
                }
                match step {
                    6 if workspace => trace.ops.push(Op::Workspace(7)),
                    9 if workspace => trace.ops.push(Op::Workspace(0)),
                    _ => {}
                }
                if capture && step == 4 {
                    // A release over any ceiling inside the capture: the old rule's capture branch.
                    let over = trace.alloc(12 * GIB);
                    trace.free(over);
                }
                let ids: Vec<usize> = [64usize << 10, 256 << 10, 1 << 20, 3 << 20, 12 << 20]
                    .iter()
                    .map(|&bytes| trace.alloc(bytes + if steady { 0 } else { (random() % 4) * (64 << 10) }))
                    .collect();
                for &id in &ids[1..] {
                    trace.free(id);
                }
                if let Some(old) = kept.replace(ids[0]) {
                    trace.free(old);
                }
            }
            if let Some(old) = kept {
                trace.free(old);
            }
        }
        trace
    }

    /// The pool's decisions as they were before the hot reserve (the largest-first rule with
    /// per-workspace lists), restated over plain maps: the reference the switch-off replay must
    /// match call by call. Its driver numbers blocks as the stand-in does.
    #[derive(Default)]
    struct Before {
        free: HashMap<usize, Vec<usize>>,
        ws_free: HashMap<(u64, usize), Vec<usize>>,
        live: HashMap<usize, usize>,
        retained: usize,
        next: usize,
        /// Releases that evicted larger blocks, that evicted the released block itself, that
        /// did so inside a capture, that went to a workspace's list; hits.
        evict_larger: usize,
        self_evicted: usize,
        capture_evicted: usize,
        workspace_frees: usize,
        hits: usize,
    }

    impl Before {
        fn alloc(&mut self, bytes: usize, workspace: u64) -> (usize, bool) {
            let class = class_for(bytes, Some(MIB));
            let reused = match (workspace != 0)
                .then(|| self.ws_free.get_mut(&(workspace, class)).and_then(Vec::pop))
                .flatten()
            {
                Some(ptr) => Some(ptr),
                None => self.free.get_mut(&class).and_then(Vec::pop),
            };
            let (ptr, fresh) = match reused {
                Some(ptr) => {
                    self.retained = self.retained.saturating_sub(class);
                    self.hits += 1;
                    (ptr, false)
                }
                None => {
                    let ptr = 0x6d00_0000_0000usize + self.next * (32 << 20);
                    self.next += 1;
                    (ptr, true)
                }
            };
            self.live.insert(ptr, class);
            (ptr, fresh)
        }

        fn free(&mut self, ptr: usize, workspace: u64, capturing: bool, cap: usize) -> Vec<usize> {
            let class = self.live.remove(&ptr).expect("a live block");
            if workspace != 0 {
                self.retained += class;
                self.ws_free.entry((workspace, class)).or_default().push(ptr);
                self.workspace_frees += 1;
                return Vec::new();
            }
            if self.retained + class <= cap {
                self.retained += class;
                self.free.entry(class).or_default().push(ptr);
                return Vec::new();
            }
            if capturing {
                self.capture_evicted += 1;
                return vec![ptr];
            }
            let mut larger: Vec<usize> = self.free.keys().copied().filter(|&size| size > class).collect();
            larger.sort_unstable_by(|a, b| b.cmp(a));
            let mut victims = Vec::new();
            'evict: for size in larger {
                while self.retained + class > cap {
                    let Some(list) = self.free.get_mut(&size) else { break };
                    let Some(victim) = list.pop() else { break };
                    if list.is_empty() {
                        self.free.remove(&size);
                    }
                    self.retained -= size;
                    victims.push(victim);
                }
                if self.retained + class <= cap {
                    break 'evict;
                }
            }
            if !victims.is_empty() {
                self.evict_larger += 1;
            }
            if self.retained + class <= cap {
                self.retained += class;
                self.free.entry(class).or_default().push(ptr);
            } else {
                self.self_evicted += 1;
                victims.push(ptr);
            }
            victims
        }
    }

    /// The replay of one sequence through the pool as it is configured.
    struct Replayed {
        decisions: Vec<Decision>,
        /// Driver allocations, driver frees and the bytes freed, per round.
        rounds: Vec<(usize, usize, usize)>,
        /// The largest reserve seen, and the frees of blocks under 1 GiB during the release of a
        /// block of 1 GiB or more.
        max_hot_over: usize,
        small_freed_by_large: usize,
    }

    fn replay_pool(trace: &Trace) -> Replayed {
        let mut handles: HashMap<usize, usize> = HashMap::new();
        let mut decisions = Vec::with_capacity(trace.ops.len());
        let mut rounds = vec![(0usize, 0usize, 0usize); trace.rounds.len()];
        let (mut max_hot_over, mut small_freed_by_large, mut round) = (0usize, 0usize, None::<usize>);
        for (index, op) in trace.ops.iter().enumerate() {
            if let Some(next) = trace.rounds.iter().position(|&start| start == index) {
                round = Some(next);
            }
            let decision = match *op {
                Op::Dispatch => {
                    begin_producer_dispatch();
                    Decision::None
                }
                Op::Alloc(id, bytes) => {
                    let calls = driver_calls();
                    let ptr = alloc(bytes, core::panic::Location::caller(), fake_alloc, fake_fill, logging_free)
                        .expect("replay allocation") as usize;
                    handles.insert(id, ptr);
                    let fresh = driver_calls() > calls;
                    if let (Some(round), true) = (round, fresh) {
                        rounds[round].0 += 1;
                    }
                    Decision::Alloc { ptr, fresh, freed: freed_addresses() }
                }
                Op::Free(id) => {
                    let ptr = handles.remove(&id).expect("a live handle");
                    let class = sizes().lock().unwrap_or_else(|poisoned| poisoned.into_inner()).get(&ptr).copied().unwrap_or(0);
                    free(ptr as *mut c_void, logging_free).expect("replay release");
                    let freed = take_freed();
                    if class >= HOT_MIN_BYTES {
                        small_freed_by_large += freed.iter().filter(|&&(_, bytes)| bytes < HOT_MIN_BYTES).count();
                    }
                    if let Some(round) = round {
                        rounds[round].1 += freed.len();
                        rounds[round].2 += freed.iter().map(|&(_, bytes)| bytes).sum::<usize>();
                    }
                    Decision::Free { freed: freed.into_iter().map(|(address, _)| address).collect() }
                }
                Op::Capture(on) => {
                    crate::cudamem::set_thread_capturing(on);
                    Decision::None
                }
                Op::Workspace(workspace) => {
                    GRAPH_WORKSPACE.with(|cell| cell.set(workspace));
                    Decision::None
                }
            };
            max_hot_over = max_hot_over.max(stats().hot_over_bytes);
            decisions.push(decision);
        }
        for (_, ptr) in handles {
            free(ptr as *mut c_void, test_release_noop).expect("closing release");
        }
        Replayed { decisions, rounds, max_hot_over, small_freed_by_large }
    }

    fn replay_before(trace: &Trace, cap: usize) -> (Vec<Decision>, Before) {
        let mut before = Before::default();
        let mut handles: HashMap<usize, usize> = HashMap::new();
        let (mut workspace, mut capturing) = (0u64, false);
        let decisions = trace
            .ops
            .iter()
            .map(|op| match *op {
                Op::Dispatch => Decision::None,
                Op::Alloc(id, bytes) => {
                    let (ptr, fresh) = before.alloc(bytes, workspace);
                    handles.insert(id, ptr);
                    Decision::Alloc { ptr, fresh, freed: Vec::new() }
                }
                Op::Free(id) => {
                    let ptr = handles.remove(&id).expect("a live handle");
                    Decision::Free { freed: before.free(ptr, workspace, capturing, cap) }
                }
                Op::Capture(on) => {
                    capturing = on;
                    Decision::None
                }
                Op::Workspace(id) => {
                    workspace = id;
                    Decision::None
                }
            })
            .collect();
        (decisions, before)
    }

    /// The replay gate: a census-shaped sequence of 40 rounds through the pool with the reserve
    /// off makes exactly the decisions the pool made before it (every allocation's block and
    /// driver call, every release's driver frees, in order), at a 5 GiB ceiling where the sequence
    /// exercises every branch of the old rule, and at 4, 8 and 12 GiB. With a reserve sized as the
    /// budget is to be sized (the largest bytes one steady round hands to the driver with the
    /// reserve off, rounded up to whole GiB), the same sequence never frees a small block while
    /// releasing a large one, keeps the reserve within its budget, calls the driver less, and in
    /// the steady stretch calls it not at all where the old rule still evicts every round.
    #[test]
    fn a_census_replay_with_the_reserve_off_makes_the_old_decisions_call_by_call() {
        const CAP: usize = 5 * GIB;
        let trace = census_trace();
        let replay_off = |cap: usize| {
            let guard = lock_reserve(0, cap);
            set_test_reserve(Some(0), Some(cap), Some(Some(MIB)), Some(true), Some(true));
            let off = replay_pool(&trace);
            unlock_reserve();
            drop(guard);
            let (reference, before) = replay_before(&trace, cap);
            assert_eq!(off.decisions.len(), reference.len());
            for (index, (got, want)) in off.decisions.iter().zip(&reference).enumerate() {
                assert_eq!(got, want, "ceiling {cap}: operation {index} ({:?}) differs from the old rule", trace.ops[index]);
            }
            (off, before)
        };
        for cap in [4 * GIB, 8 * GIB, 12 * GIB] {
            replay_off(cap);
        }
        let (off, before) = replay_off(CAP);
        let steady = STEADY_FROM + 4..ROUNDS;
        let round_bytes = off.rounds[steady.clone()].iter().map(|round| round.2).max().unwrap_or(0);
        let budget = round_bytes.div_ceil(GIB).max(1) * GIB;
        let guard = lock_reserve(budget, CAP);
        set_test_reserve(Some(budget), Some(CAP), Some(Some(MIB)), Some(true), Some(true));
        let on = replay_pool(&trace);
        let counters = stats();
        unlock_reserve();
        drop(guard);
        let total = |rounds: &[(usize, usize, usize)]| rounds.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let (off_total, on_total) = (total(&off.rounds), total(&on.rounds));
        let (off_steady, on_steady) = (total(&off.rounds[steady.clone()]), total(&on.rounds[steady.clone()]));
        println!(
            "O8_REPLAY ops={} rounds={ROUNDS} cap_gib=5 steady_round_evict_gib={:.2} budget_gib={} off_mallocs={} off_frees={} \
             on_mallocs={} on_frees={} steady_rounds={} off_steady={:?} on_steady={:?} hot_kept={} hot_reused={} \
             larger_reused={} max_hot_over_gib={:.2} old_rule: evict_larger={} self_evicted={} capture_evicted={} \
             workspace_frees={} hits={}",
            trace.ops.len(), round_bytes as f64 / GIB as f64, budget / GIB, off_total.0, off_total.1, on_total.0,
            on_total.1, steady.len(), off_steady, on_steady, counters.hot_kept, counters.hot_reused,
            counters.larger_reused, on.max_hot_over as f64 / GIB as f64, before.evict_larger, before.self_evicted,
            before.capture_evicted, before.workspace_frees, before.hits
        );
        // The sequence reaches every branch of the old rule: larger blocks evicted for a smaller
        // release (in every steady round), the released block evicted itself, an eviction inside a
        // capture, a workspace's own list, and pool hits.
        assert!(before.evict_larger >= ROUNDS - STEADY_FROM, "larger blocks evicted: {}", before.evict_larger);
        assert!(before.self_evicted >= 10 && before.capture_evicted > 0, "{} {}", before.self_evicted, before.capture_evicted);
        assert!(before.workspace_frees > 0 && before.hits > 1000, "{} {}", before.workspace_frees, before.hits);
        assert_eq!(on.small_freed_by_large, 0, "a large release never frees a small block");
        assert_eq!(off.small_freed_by_large, 0);
        assert!(on.max_hot_over <= budget);
        assert!(on_total.0 < off_total.0 && on_total.1 < off_total.1, "{on_total:?} against {off_total:?}");
        assert!(off_steady.1 >= steady.len(), "the old rule evicts in every steady round: {off_steady:?}");
        assert_eq!(on_steady, (0, 0), "steady rounds with the reserve: no driver call");
    }
}
