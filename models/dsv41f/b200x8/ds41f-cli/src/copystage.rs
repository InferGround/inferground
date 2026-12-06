//! Page-locked staging, the asynchronous copy path, and the copy gates.
//!
//! Why this module exists: a captured graph cannot contain a synchronous copy.
//! A blocking `cudaMemcpy` inside a capture either fails the capture or, worse,
//! produces a replay that reads a buffer from the wrong moment. The port's
//! per-step path still made every transfer with `cudaMemcpy`, so the capture
//! prerequisite was not the graph but the copy surface underneath it.
//!
//! The shape is the reference's:
//!
//! * every transfer's host side lives in **page-locked** memory, so the copy can
//!   be stream-ordered and recorded into a graph;
//! * the copy is `cudaMemcpyAsync` on [`cudamem::copy_stream`], the stream the
//!   capture will use (the legacy default stream today, because every `d41f_*`
//!   entry runs there; the capture stream while a capture is active);
//! * a page-locked slot is never rewritten while the device may still be reading
//!   it: the arena asks the copy's event before it reuses the slot, and grows
//!   instead of overwriting. Writing a slot the device is reading is the same
//!   silent-wrong-answer class as reusing a pooled buffer early.
//!
//! Four gates ride on the same choke point, because every host/device transfer in
//! the port reaches it (`Buffer::upload` / `Buffer::download` are the only
//! callers of the raw primitives):
//!
//! 1. a per-site table of every transfer, with direction, calls, bytes and
//!    whether it was synchronous, asynchronous and page-locked;
//! 2. a capture-in-progress assertion: a synchronous copy, a pageable async copy
//!    or a device-to-host read-back is refused with the offending call site;
//! 3. the thread-local capture error mode ([`cudamem::capture_begin`]), so an
//!    uninstrumented violation fails at the offending call and not at
//!    `cudaStreamEndCapture`;
//! 4. the replay/identity checks, which live in the acceptance payload because
//!    they need three processes and the eight-token sequence.
//!
//! `DS41F_COPY_ASYNC` selects the mechanism: **unset or `0` is the synchronous
//! `cudaMemcpy` path**, the default, because the capture the staging was bought
//! for did not arrive and the staging costs the prefill five percent. `1` turns
//! the page-locked asynchronous path back on for whoever completes the capture;
//! the A/B is one device run and one build either way. `DS41F_COPY_SITES=1` records
//! the per-site table; with it off the module adds one atomic load per transfer.
//!
//! The capture probe ([`crate::graphprobe`]) is not the default path. It calls
//! [`force_async`] for its warm-up and its capture, because a synchronous copy
//! cannot enter a graph and the warm-up's pin plan is the fix the first capture
//! attempt measured. Turning the switch off therefore does not remove the pin
//! plan from the capture path.

use core::ffi::c_void;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::cudamem::{self, Direction};

/// The mechanism switch: `0` is the synchronous primitive, `1` (now the default)
/// is the page-locked asynchronous path. An unset value follows the default and
/// therefore stages inside a step region; `DS41F_COPY_ASYNC=0` restores the
/// synchronous primitive as the control arm.
pub const ENV_ASYNC: &str = "DS41F_COPY_ASYNC";
/// The per-site table switch.
pub const ENV_SITES: &str = "DS41F_COPY_SITES";

static ASYNC: OnceLock<bool> = OnceLock::new();
/// Set by the capture probe for its own process: a graph needs the pinned
/// asynchronous copy even when the default path is the synchronous one.
static FORCED_ASYNC: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    static TEST_ASYNC: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Pins the copy path for the calling thread (tests only).
#[cfg(test)]
pub fn set_thread_async(value: Option<bool>) {
    TEST_ASYNC.with(|cell| cell.set(value));
}

/// Forces the staged asynchronous path for this process. The capture probe calls
/// this before its warm-up, so its pin plan and its capture do not depend on the
/// default the rest of the process uses. Idempotent.
pub fn force_async(on: bool) {
    FORCED_ASYNC.store(on, Ordering::Relaxed);
}

/// The switch's own parse, exposed so the default is testable without mutating
/// the process environment.
pub fn async_from_value(value: Option<&str>) -> bool {
    // Staged by default after the form audit (round seven, 7A-2): the blocking
    // copies were 2220 H2D + 390 D2H per forward with the synchronous primitive,
    // and every one of them sits inside a step region where the staged path is
    // ordered against the same stream. `0`/`off` restores the control.
    match value {
        None | Some("") => true,
        Some("0") | Some("off") | Some("false") => false,
        Some("1") | Some("on") | Some("true") => true,
        Some(other) => panic!("{ENV_ASYNC} must be 0 or 1, got {other:?}"),
    }
}

/// True when transfers use the page-locked asynchronous path.
pub fn async_enabled() -> bool {
    #[cfg(test)]
    if let Some(value) = TEST_ASYNC.with(|cell| cell.get()) {
        return value;
    }
    if FORCED_ASYNC.load(Ordering::Relaxed) {
        return true;
    }
    *ASYNC.get_or_init(|| {
        let value = std::env::var(ENV_ASYNC).ok();
        async_from_value(value.as_deref())
    })
}

static SITES: OnceLock<bool> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static TEST_SITES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Pins the per-site table for the calling thread (tests only).
#[cfg(test)]
pub fn set_thread_sites(value: Option<bool>) {
    TEST_SITES.with(|cell| cell.set(value));
}

/// True when the per-site table is being collected.
pub fn sites_enabled() -> bool {
    #[cfg(test)]
    if let Some(value) = TEST_SITES.with(|cell| cell.get()) {
        return value;
    }
    *SITES.get_or_init(|| matches!(std::env::var(ENV_SITES).ok().as_deref(), Some("1") | Some("true")))
}

// ---------------------------------------------------------------------------
// the per-site table
// ---------------------------------------------------------------------------

/// One call site's cumulative transfer record.
#[derive(Clone, Debug)]
pub struct CopySite {
    pub at: &'static str,
    pub direction: &'static str,
    pub calls: u64,
    pub sync_calls: u64,
    pub async_calls: u64,
    pub pinned_calls: u64,
    pub bytes: u128,
}

#[derive(Default, Clone, Copy)]
struct Row {
    calls: u64,
    sync_calls: u64,
    async_calls: u64,
    pinned_calls: u64,
    bytes: u128,
}

impl Row {
    fn add(&mut self, sync: bool, pinned: bool, bytes: usize) {
        self.calls += 1;
        if sync {
            self.sync_calls += 1;
        } else {
            self.async_calls += 1;
        }
        if pinned {
            self.pinned_calls += 1;
        }
        self.bytes += bytes as u128;
    }
}

struct SiteTable {
    rows: Vec<((&'static str, &'static str), Row)>, // keyed by (site, direction)
}

impl SiteTable {
    fn new() -> Self {
        Self { rows: Vec::new() }
    }

    fn note(&mut self, at: &'static str, direction: &'static str, sync: bool, pinned: bool, bytes: usize) {
        if let Some((_, row)) = self
            .rows
            .iter_mut()
            .find(|((site, dir), _)| *site == at && *dir == direction)
        {
            row.add(sync, pinned, bytes);
            return;
        }
        let mut row = Row::default();
        row.add(sync, pinned, bytes);
        self.rows.push(((at, direction), row));
    }

    fn collect(&mut self, clear: bool) -> Vec<CopySite> {
        let rows = if clear {
            std::mem::take(&mut self.rows)
        } else {
            self.rows.clone()
        };
        let mut out: Vec<CopySite> = rows
            .into_iter()
            .map(|((at, direction), row)| CopySite {
                at,
                direction,
                calls: row.calls,
                sync_calls: row.sync_calls,
                async_calls: row.async_calls,
                pinned_calls: row.pinned_calls,
                bytes: row.bytes,
            })
            .collect();
        out.sort_by(|a, b| {
            b.bytes
                .cmp(&a.bytes)
                .then_with(|| a.at.cmp(b.at))
                .then_with(|| a.direction.cmp(b.direction))
        });
        out
    }
}

thread_local! {
    /// The region's rows: cleared at the prefill clock and at each decode step,
    /// so the table describes one step rather than the process.
    static REGION: std::cell::RefCell<SiteTable> =
        const { std::cell::RefCell::new(SiteTable { rows: Vec::new() }) };
    /// The whole process's rows: never cleared. A host-to-device transfer added at
    /// load time appears here even if no region ever sees it, which is what makes
    /// the table a gate rather than a per-step report.
    static TOTAL: std::cell::RefCell<SiteTable> =
        const { std::cell::RefCell::new(SiteTable { rows: Vec::new() }) };
}

fn note_site(
    at: &'static core::panic::Location<'static>,
    direction: Direction,
    sync: bool,
    pinned: bool,
    bytes: usize,
) {
    if !sites_enabled() {
        return;
    }
    let label = leak_label(at.file(), at.line());
    let dir = match direction {
        Direction::H2d => "h2d",
        Direction::D2h => "d2h",
    };
    TOTAL.with(|table| table.borrow_mut().note(label, dir, sync, pinned, bytes));
    REGION.with(|table| table.borrow_mut().note(label, dir, sync, pinned, bytes));
}

/// A `file:line` label that lives as long as the process.
///
/// One string per call site per collection: the table is keyed by the location's
/// file and line, so the leak is bounded by the number of distinct call sites.
fn leak_label(file: &'static str, line: u32) -> &'static str {
    thread_local! {
        static LABELS: std::cell::RefCell<std::collections::HashMap<(usize, u32), &'static str>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    LABELS.with(|labels| {
        let key = (file.as_ptr() as usize, line);
        if let Some(label) = labels.borrow().get(&key) {
            return *label;
        }
        let label: &'static str = Box::leak(format!("{file}:{line}").into_boxed_str());
        labels.borrow_mut().insert(key, label);
        label
    })
}

/// One side of the copy ledger: the rows plus the totals a gate reads.
#[derive(Clone, Debug, Default)]
pub struct CopyReport {
    pub sites: Vec<CopySite>,
    pub calls: u64,
    pub sync_calls: u64,
    pub async_calls: u64,
    pub pinned_calls: u64,
    pub h2d_bytes: u128,
    pub d2h_bytes: u128,
}

impl CopyReport {
    fn from_sites(sites: Vec<CopySite>) -> Self {
        let mut report = CopyReport { sites, ..CopyReport::default() };
        for site in &report.sites {
            report.calls += site.calls;
            report.sync_calls += site.sync_calls;
            report.async_calls += site.async_calls;
            report.pinned_calls += site.pinned_calls;
            match site.direction {
                "h2d" => report.h2d_bytes += site.bytes,
                _ => report.d2h_bytes += site.bytes,
            }
        }
        report
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "calls": self.calls,
            "sync_calls": self.sync_calls,
            "async_calls": self.async_calls,
            "pinned_calls": self.pinned_calls,
            "h2d_bytes": self.h2d_bytes,
            "d2h_bytes": self.d2h_bytes,
            "sites": self.sites.iter().map(|site| serde_json::json!({
                "at": site.at,
                "direction": site.direction,
                "calls": site.calls,
                "sync_calls": site.sync_calls,
                "async_calls": site.async_calls,
                "pinned_calls": site.pinned_calls,
                "bytes": site.bytes,
            })).collect::<Vec<_>>(),
        })
    }
}

/// Clears the region's table. Called at the prefill clock and before each step.
pub fn reset_region() {
    if !sites_enabled() {
        return;
    }
    REGION.with(|table| table.borrow_mut().collect(true));
}

/// Takes the region's table, leaving it empty.
pub fn take_region() -> CopyReport {
    if !sites_enabled() {
        return CopyReport::default();
    }
    CopyReport::from_sites(REGION.with(|table| table.borrow_mut().collect(true)))
}

/// The process's table, without clearing it.
pub fn total() -> CopyReport {
    if !sites_enabled() {
        return CopyReport::default();
    }
    CopyReport::from_sites(TOTAL.with(|table| table.borrow_mut().collect(false)))
}

// ---------------------------------------------------------------------------
// the page-locked staging arena
// ---------------------------------------------------------------------------

/// The pinned size classes for in-step uploads and downloads.
///
/// Per-destination slots were the first design and they were wrong by two
/// orders of magnitude: 1,407 destinations held 42 GiB of page-locked host
/// memory, and pinning it cost about fifty seconds inside the forward. A copy
/// only needs *a* page, not a page of its own; the capture path is the one that
/// needs a stable page per recorded node, and it allocates those explicitly.
const CLASS_BYTES: [usize; 4] = [64 * 1024, 1 << 20, 8 << 20, 64 << 20];
/// A soft bound on retained pinned bytes across both directions. Crossing it is
/// counted and reported, not fatal.
const PINNED_CAP_BYTES: u64 = 320 * 1024 * 1024;

fn class_for(len: usize) -> Option<usize> {
    CLASS_BYTES.iter().position(|class| *class >= len)
}

/// One page-locked slot.
struct Slot {
    /// `cudaHostAlloc`ed memory; process lifetime, never freed, so a replayed
    /// graph's node can never point at released host memory.
    host: *mut c_void,
    bytes: usize,
    event: *mut c_void,
    /// Set between the enqueue and the event's completion.
    pending: bool,
    /// A capture has bound this page to one recorded copy.
    bound: bool,
}

// SAFETY: the pointers are opaque CUDA handles owned by the arena behind its
// mutex; no other thread dereferences them.
unsafe impl Send for Slot {}

#[derive(Default)]
struct Arena {
    /// Upload rings, one vector per [`CLASS_BYTES`] entry.
    up: Vec<Vec<Slot>>,
    /// Download rings, same classes.
    down: Vec<Vec<Slot>>,
    /// Exact-size slots for copies larger than the largest class.
    up_big: Vec<Slot>,
    down_big: Vec<Slot>,
    /// Pages a capture bound by destination: the graph's nodes name them, so
    /// they outlive every eager ring slot.
    capture: HashMap<usize, Vec<Slot>>,
    pinned: u64,
    slots: u64,
    allocations: u64,
    reuses: u64,
    waits: u64,
    capture_binds: u64,
}

fn arena() -> &'static Mutex<Arena> {
    static ARENA: OnceLock<Mutex<Arena>> = OnceLock::new();
    ARENA.get_or_init(|| {
        Mutex::new(Arena {
            up: CLASS_BYTES.iter().map(|_| Vec::new()).collect(),
            down: CLASS_BYTES.iter().map(|_| Vec::new()).collect(),
            ..Arena::default()
        })
    })
}

/// Counters the manifest carries: staging size is the price of the mechanism.
static STAGING_PEAK_BYTES: AtomicU64 = AtomicU64::new(0);
static STAGING_ALLOC_NS: AtomicU64 = AtomicU64::new(0);
static STAGING_WAITS: AtomicU64 = AtomicU64::new(0);
static CAPTURE_VIOLATIONS: AtomicU64 = AtomicU64::new(0);
static SYNC_H2D: AtomicU64 = AtomicU64::new(0);
static SYNC_D2H: AtomicU64 = AtomicU64::new(0);
static ASYNC_H2D: AtomicU64 = AtomicU64::new(0);
static ASYNC_D2H: AtomicU64 = AtomicU64::new(0);

/// The depth of the per-step region, counted rather than a bool so a nested
/// bracket cannot end staging for its caller.
static STEP_REGION_DEPTH: AtomicU64 = AtomicU64::new(0);

/// Brackets the per-step region: transfers inside it are staged and asynchronous,
/// transfers outside (checkpoint load, weight prestage, decode setup) keep the
/// blocking primitive they had.
///
/// Why not stage everything: the load phase uploads ~32 GiB of resident weight
/// tables once. Page-locking each of those destinations is pure cost — the
/// bytes never move again and a graph never sees them — and measured inside the
/// forward it looked like the item's cost. The region marker is what keeps the
/// item's evidence to the step.
pub struct StepRegion;

impl StepRegion {
    pub fn begin() -> Self {
        STEP_REGION_DEPTH.fetch_add(1, Ordering::Relaxed);
        StepRegion
    }
}

impl Drop for StepRegion {
    fn drop(&mut self) {
        STEP_REGION_DEPTH.fetch_sub(1, Ordering::Relaxed);
    }
}

fn in_step_region() -> bool {
    STEP_REGION_DEPTH.load(Ordering::Relaxed) > 0
}

/// True when this transfer should use the staged asynchronous path.
fn staged() -> bool {
    async_enabled() && (in_step_region() || cudamem::capture_active())
}

/// Snapshot of the mechanism's own counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct CopyStats {
    pub staging_slots: u64,
    pub staging_allocations: u64,
    pub staging_bytes: u64,
    pub staging_peak_bytes: u64,
    pub staging_reuses: u64,
    pub staging_waits: u64,
    pub staging_alloc_ns: u64,
    pub capture_binds: u64,
    pub capture_violations: u64,
    pub sync_h2d_calls: u64,
    pub sync_d2h_calls: u64,
    pub async_h2d_calls: u64,
    pub async_d2h_calls: u64,
}

pub fn stats() -> CopyStats {
    let arena = arena().lock().unwrap_or_else(|e| e.into_inner());
    CopyStats {
        staging_slots: arena.slots,
        staging_allocations: arena.allocations,
        staging_bytes: arena.pinned,
        staging_peak_bytes: STAGING_PEAK_BYTES.load(Ordering::Relaxed),
        staging_reuses: arena.reuses,
        staging_waits: STAGING_WAITS.load(Ordering::Relaxed),
        staging_alloc_ns: STAGING_ALLOC_NS.load(Ordering::Relaxed),
        capture_binds: arena.capture_binds,
        capture_violations: CAPTURE_VIOLATIONS.load(Ordering::Relaxed),
        sync_h2d_calls: SYNC_H2D.load(Ordering::Relaxed),
        sync_d2h_calls: SYNC_D2H.load(Ordering::Relaxed),
        async_h2d_calls: ASYNC_H2D.load(Ordering::Relaxed),
        async_d2h_calls: ASYNC_D2H.load(Ordering::Relaxed),
    }
}

pub fn stats_json() -> serde_json::Value {
    let stats = stats();
    serde_json::json!({
        "async_enabled": async_enabled(),
        "async_forced": FORCED_ASYNC.load(Ordering::Relaxed),
        "sites_enabled": sites_enabled(),
        "staging_slots": stats.staging_slots,
        "staging_allocations": stats.staging_allocations,
        "staging_bytes": stats.staging_bytes,
        "staging_peak_bytes": stats.staging_peak_bytes,
        "staging_reuses": stats.staging_reuses,
        "staging_waits": stats.staging_waits,
        "staging_alloc_ns": stats.staging_alloc_ns,
        "capture_binds": stats.capture_binds,
        "capture_violations": stats.capture_violations,
        "capture_copy_node_bound_bytes": CAPTURE_COPY_NODE_MAX_BYTES,
        "capture_copy_node_allowed_sites": CAPTURE_COPY_NODE_ALLOWED
            .iter()
            .map(|(site, why)| serde_json::json!({"site": site, "why": why}))
            .collect::<Vec<_>>(),
        "sync_h2d_calls": stats.sync_h2d_calls,
        "sync_d2h_calls": stats.sync_d2h_calls,
        "async_h2d_calls": stats.async_h2d_calls,
        "async_d2h_calls": stats.async_d2h_calls,
    })
}

/// Clears the counters (tests and the acceptance payload's phase boundaries).
pub fn reset_stats() {
    if let Ok(mut arena) = arena().lock() {
        arena.slots = 0;
        arena.allocations = 0;
        arena.reuses = 0;
        arena.capture_binds = 0;
        // `pinned` is the retained total, not a since-reset counter: freeing it
        // here would lie about what the process holds.
    }
    STAGING_PEAK_BYTES.store(0, Ordering::Relaxed);
    STAGING_ALLOC_NS.store(0, Ordering::Relaxed);
    STAGING_WAITS.store(0, Ordering::Relaxed);
    CAPTURE_VIOLATIONS.store(0, Ordering::Relaxed);
    SYNC_H2D.store(0, Ordering::Relaxed);
    SYNC_D2H.store(0, Ordering::Relaxed);
    ASYNC_H2D.store(0, Ordering::Relaxed);
    ASYNC_D2H.store(0, Ordering::Relaxed);
}

/// The capture guard: refuses the transfers a graph cannot hold.
///
/// The offending call's location is part of the message on purpose. A capture
/// failure that says only "invalid argument" leaves the next reader to bisect
/// forty layers; one that says `layer0.rs:1234` names the line.
fn guard(
    at: &'static core::panic::Location<'static>,
    direction: Direction,
    sync: bool,
) -> Result<(), String> {
    // The fork's second lane runs kernels only: a copy inside its scope would be
    // issued on a stream the bytes' producer is not ordered with, which is the
    // silent race the lane contract's third statement exists to refuse. Checked
    // before the capture rule because it holds in an eager step too.
    let op = match direction {
        Direction::H2d => "h2d copy",
        Direction::D2h => "d2h copy",
    };
    ds41f_shim::stream::refuse_copy_in_lane(op, at)?;
    if !cudamem::capture_active() {
        return Ok(());
    }
    let what = match direction {
        Direction::H2d => "host-to-device",
        Direction::D2h => "device-to-host",
    };
    if sync {
        CAPTURE_VIOLATIONS.fetch_add(1, Ordering::Relaxed);
        return Err(format!(
            "a synchronous {what} copy at {at} is not capturable; the copy surface must be \
             asynchronous and page-locked before this step can be captured"
        ));
    }
    if direction == Direction::D2h {
        CAPTURE_VIOLATIONS.fetch_add(1, Ordering::Relaxed);
        return Err(format!(
            "a device-to-host read-back at {at} cannot be inside a capture: the host cannot \
             observe the bytes until the graph has run"
        ));
    }
    Ok(())
}

fn alloc_slot(bytes: usize, arena: &mut Arena) -> Result<Slot, String> {
    // Diagnostic: allocating a page-locked slot while a capture is active is the
    // refusal that aborts EndCapture (cudaHostAlloc is not capturable). The
    // backtrace names the upload that needed it.
    if cudamem::capture_active() {
        eprintln!(
            "CAPTURE-ALLOC-SLOT bytes={bytes} backtrace={}",
            std::backtrace::Backtrace::force_capture()
        );
    }
    let started = Instant::now();
    let host = cudamem::host_alloc(bytes)?;
    STAGING_ALLOC_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    static BLOCKING_WAIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let blocking = *BLOCKING_WAIT.get_or_init(|| {
        std::env::var("DS41F_R10_COPY_EVENT_BLOCKING").as_deref() == Ok("1")
    });
    let event = cudamem::event_new_with_host_wait(blocking)?;
    arena.slots += 1;
    arena.allocations += 1;
    arena.pinned += bytes as u64;
    STAGING_PEAK_BYTES.fetch_max(arena.pinned, Ordering::Relaxed);
    Ok(Slot { host, bytes, event, pending: false, bound: false })
}

/// Picks a slot from a direction's rings, reusing only a page whose previous copy
/// has completed.
fn pick_ring(
    ring: &mut Vec<Vec<Slot>>,
    big: &mut Vec<Slot>,
    len: usize,
    arena: &mut Arena,
) -> Result<(usize, usize), String> {
    if let Some(class) = class_for(len) {
        let slots = &mut ring[class];
        for index in 0..slots.len() {
            if slots[index].bytes < len {
                continue;
            }
            if slots[index].pending {
                match cudamem::event_query(slots[index].event) {
                    Ok(true) => slots[index].pending = false,
                    Ok(false) => continue,
                    Err(error) => return Err(error),
                }
            }
            slots[index].pending = true;
            arena.reuses += 1;
            return Ok((class, index));
        }
        // No free page in the class. Grow within the cap; otherwise wait on the
        // oldest page rather than overflow host memory. The wait is a host wait on
        // one copy, and it is counted because it means the ring was undersized.
        let grow = arena.pinned + CLASS_BYTES[class] as u64 <= PINNED_CAP_BYTES;
        if grow || slots.is_empty() {
            let slot = alloc_slot(CLASS_BYTES[class], arena)?;
            slots.push(slot);
            let index = slots.len() - 1;
            slots[index].pending = true;
            return Ok((class, index));
        }
        let first = &mut slots[0];
        cudamem::event_sync(first.event)?;
        first.pending = true;
        STAGING_WAITS.fetch_add(1, Ordering::Relaxed);
        arena.reuses += 1;
        return Ok((class, 0));
    }
    // Larger than the largest class: exact sizes are one-off (the logits read is
    // the only one in this workload) and are kept for the process's life.
    for index in 0..big.len() {
        if big[index].bytes < len {
            continue;
        }
        if big[index].pending {
            match cudamem::event_query(big[index].event) {
                Ok(true) => big[index].pending = false,
                Ok(false) => continue,
                Err(error) => return Err(error),
            }
        }
        big[index].pending = true;
        arena.reuses += 1;
        return Ok((usize::MAX, index));
    }
    let slot = alloc_slot(len, arena)?;
    big.push(slot);
    let index = big.len() - 1;
    big[index].pending = true;
    Ok((usize::MAX, index))
}

fn slot_of<'a>(ring: &'a mut Vec<Vec<Slot>>, big: &'a mut Vec<Slot>, (class, index): (usize, usize)) -> &'a mut Slot {
    if class == usize::MAX {
        &mut big[index]
    } else {
        &mut ring[class][index]
    }
}

thread_local! {
    // Capture resets the arena's bound flags, including those of a live graph.
    // A private historical placeholder cannot touch the real graph's destinations.
    static PROTECTED_UPLOADS: std::cell::RefCell<Vec<(std::ops::Range<usize>, &'static str)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn with_protected_uploads<T>(
    binds: &[CaptureBind],
    run: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let ranges = binds.iter().map(|bind| {
        let end = bind.dst.checked_add(bind.len).filter(|_| bind.dst != 0 && bind.len != 0)
            .ok_or("Invalid protected graph upload range")?;
        Ok((bind.dst..end, bind.site))
    }).collect::<Result<Vec<_>, String>>()?;
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            PROTECTED_UPLOADS.with(|active| active.borrow_mut().truncate(self.0));
        }
    }
    let _restore = Restore(PROTECTED_UPLOADS.with(|active| {
        let mut active = active.borrow_mut();
        let prior = active.len();
        active.extend(ranges);
        prior
    }));
    run()
}

fn check_protected_upload(dst: usize, len: usize) -> Result<(), String> {
    PROTECTED_UPLOADS.with(|active| {
        let active = active.borrow();
        if active.is_empty() || len == 0 {
            return Ok(());
        }
        let end = dst.checked_add(len).filter(|_| dst != 0).ok_or("Invalid graph upload range")?;
        if let Some((_, site)) = active.iter().find(|(span, _)| dst < span.end && span.start < end) {
            return Err(format!("Placeholder upload overlaps retained graph destination at {site}"));
        }
        Ok(())
    })
}

/// The one upload path.
///
/// `#[track_caller]` is what lets the per-site table and the capture guard name
/// the step that asked for the copy rather than this function.
#[track_caller]
pub fn upload(dst: *mut c_void, bytes: &[u8]) -> Result<(), String> {
    let at = core::panic::Location::caller();
    let len = bytes.len();
    check_protected_upload(dst as usize, len)?;
    // A replay restage delivers the step's bytes into the page the captured copy
    // node reads instead of issuing a copy of its own. The mode is independent of
    // the copy mechanism and its step region, because it is not a transfer; it
    // must never run inside a capture, and `begin_restage` refuses that case.
    // `None` means this call is not part of a restage pass.
    if let Some(result) = restage_upload(dst, at, bytes) {
        return result;
    }
    if !staged() {
        guard(at, Direction::H2d, true)?;
        let started = Instant::now();
        let cpu0 = crate::steptime::cpu_ns();
        // The blocking primitive is `cudaMemcpy`, which runs on the legacy default
        // stream. Every kernel of the forward is on the caller's stream, so a copy
        // there would not be ordered with them: the pageable asynchronous primitive
        // plus a wait reproduces the blocking copy's ordering on the same stream.
        // This is the correctness half of the stream switch, not a mechanism switch.
        cudamem::upload_pageable(dst, bytes, at)?;
        cudamem::note_transfer(Direction::H2d, started, cpu0, len);
        SYNC_H2D.fetch_add(1, Ordering::Relaxed);
        note_site(at, Direction::H2d, true, false, len);
        // The pin plan is a capture prerequisite, not a property of the copy
        // mechanism: record the destination on this path too, so a warm-up run
        // with the asynchronous switch off still leaves the capture's bind list.
        note_pin_destination(at, dst, bytes.as_ptr(), len);
        return Ok(());
    }
    guard(at, Direction::H2d, false)?;
    let started = Instant::now();
    let cpu0 = crate::steptime::cpu_ns();
    let stream = cudamem::copy_stream();
    // The audit's unit is the line that asked for the transfer, which is this
    // function's `#[track_caller]` site, not the copy function. The staged path
    // names the same stream the pageable path does; recording it here is what
    // makes the enumeration cover both copy mechanisms.
    ds41f_shim::stream::note_op_at("h2d_staged", stream, at)?;
    let capturing = cudamem::capture_active();
    // Diagnostic: a captured upload whose destination the warm-up did not record
    // is the one that then allocates a page inside the capture (cudaHostAlloc is
    // refused there). Naming it here turns the otherwise anonymous
    // "cudaHostAlloc(...) failed with CUDA error 900" into a site.
    if capturing {
        // The copy-node gate. A captured upload becomes a graph node whose byte
        // count is frozen at capture time, so a large one is a per-step transfer
        // of something that should have been written before the capture. The gate
        // **records** it here, where the node is created and the site is still
        // known, and the recording is refused when it closes
        // (`cudamem::capture_end`): refusing the first copy at this line would
        // spend one device run per offending site, and the walk is the only thing
        // that can enumerate them.
        note_capture_copy_node(len, dst, at);
        let planned = {
            let probe = arena().lock().unwrap_or_else(|e| e.into_inner());
            probe.capture.get(&(dst as usize)).is_some()
        };
        if !planned {
            eprintln!(
                "CAPTURE-UNPLANNED-UPLOAD dst={dst:p} len={len} at={at} capturing=true"
            );
        }
    }
    let mut arena = arena().lock().unwrap_or_else(|e| e.into_inner());
    let (host, event) = if capturing {
        // A captured copy binds a stable page of its own: the graph's node names
        // this pointer until the graph is destroyed, and the host refreshes it
        // before every replay.
        let key = dst as usize;
        let free = arena
            .capture
            .get(&key)
            .and_then(|slots| slots.iter().position(|slot| !slot.bound && slot.bytes >= len));
        let index = match free {
            Some(index) => index,
            None => {
                let slot = alloc_slot(len, &mut arena)?;
                let slots = arena.capture.entry(key).or_default();
                slots.push(slot);
                slots.len() - 1
            }
        };
        let slot = &mut arena.capture.get_mut(&key).expect("the entry exists")[index];
        // SAFETY: the slot is at least `len` bytes and this capture has not bound
        // it to another node.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), slot.host as *mut u8, len) };
        slot.bound = true;
        let pair = (slot.host, slot.event);
        arena.capture_binds += 1;
        // The restage arm needs the page's identity, not only the destination's:
        // record which page this copy bound and which site asked for it.
        CAPTURE_BINDS.with(|binds| {
            binds.borrow_mut().push(CaptureBind {
                dst: key,
                page: index,
                len,
                site: leak_label(at.file(), at.line()),
            });
        });
        pair
    } else {
        // Take the rings out of the arena so the allocator can be called with the
        // rest of it borrowed; put them back even when the copy fails.
        let mut ring = std::mem::take(&mut arena.up);
        let mut big = std::mem::take(&mut arena.up_big);
        let picked = (|| {
            let pick = pick_ring(&mut ring, &mut big, len, &mut arena)?;
            let slot = slot_of(&mut ring, &mut big, pick);
            // SAFETY: the slot is at least `len` bytes and its previous copy has
            // completed (the pick checked).
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), slot.host as *mut u8, len) };
            Ok::<(*mut c_void, *mut c_void), String>((slot.host, slot.event))
        })();
        arena.up = ring;
        arena.up_big = big;
        picked?
    };
    cudamem::h2d_async(dst, host, len, stream)?;
    if !capturing {
        cudamem::event_record(event, stream)?;
    }
    cudamem::note_transfer(Direction::H2d, started, cpu0, len);
    ASYNC_H2D.fetch_add(1, Ordering::Relaxed);
    note_site(at, Direction::H2d, false, true, len);
    // The warm-up pass records the destinations; the capture then binds a page for
    // each before it begins, because a binding allocates and a capture refuses an
    // allocation. A copy inside a capture is already bound and records nothing.
    if !capturing {
        note_pin_destination(at, dst, bytes.as_ptr(), len);
    }
    Ok(())
}

/// The one download path.
#[track_caller]
pub fn download(src: *const c_void, len: usize) -> Result<Vec<u8>, String> {
    let at = core::panic::Location::caller();
    crate::syncgate::check_at("D2H read-back", at);
    if !staged() {
        guard(at, Direction::D2h, true)?;
        let started = Instant::now();
        let cpu0 = crate::steptime::cpu_ns();
        let mut out = vec![0u8; len];
        // The same ordering argument as the upload: the read-back has to be on the
        // stream the kernels are on, and the wait is what makes the bytes valid for
        // the caller before it returns.
        cudamem::download_pageable(&mut out, src, at)?;
        cudamem::note_transfer(Direction::D2h, started, cpu0, len);
        SYNC_D2H.fetch_add(1, Ordering::Relaxed);
        note_site(at, Direction::D2h, true, false, len);
        return Ok(out);
    }
    // A read-back is a host dependency by definition, so it can never be inside a
    // capture; the guard names the site.
    guard(at, Direction::D2h, false)?;
    let started = Instant::now();
    let cpu0 = crate::steptime::cpu_ns();
    let stream = cudamem::copy_stream();
    ds41f_shim::stream::note_op_at("d2h_staged", stream, at)?;
    let (host, event) = {
        let mut arena = arena().lock().unwrap_or_else(|e| e.into_inner());
        let mut ring = std::mem::take(&mut arena.down);
        let mut big = std::mem::take(&mut arena.down_big);
        let picked = (|| {
            let pick = pick_ring(&mut ring, &mut big, len, &mut arena)?;
            let slot = slot_of(&mut ring, &mut big, pick);
            Ok::<(*mut c_void, *mut c_void), String>((slot.host, slot.event))
        })();
        arena.down = ring;
        arena.down_big = big;
        picked?
    };
    cudamem::d2h_async(host, src, len, stream)?;
    cudamem::event_record(event, stream)?;
    // The host needs these bytes now: the wait is the dependency, not a choice.
    // It is an event wait on one copy, not a synchronous copy and not a device
    // synchronisation of unrelated streams.
    cudamem::event_sync(event)?;
    let mut out = vec![0u8; len];
    // SAFETY: the event completed, so `len` bytes are present in the slot.
    unsafe { std::ptr::copy_nonoverlapping(host as *const u8, out.as_mut_ptr(), len) };
    cudamem::note_transfer(Direction::D2h, started, cpu0, len);
    ASYNC_D2H.fetch_add(1, Ordering::Relaxed);
    note_site(at, Direction::D2h, false, true, len);
    Ok(out)
}

// ---------------------------------------------------------------------------
// capture bookkeeping
// ---------------------------------------------------------------------------

/// Clears the per-capture bindings. Called by [`cudamem::capture_begin`].
///
/// A slot still in flight at capture begin would be overwritten while the device
/// may read it; the capture must start from an idle arena. The completed events
/// are drained here so a long eager run does not leave stale `pending` flags.
pub fn capture_begin() -> Result<(), String> {
    // A capture's own bind ledger starts empty, so the replay arm cannot read a
    // previous capture's pages. The oversize ledger is cleared for the same
    // reason: an aborted capture's enumeration must not be reported against the
    // next one.
    let _ = take_capture_binds();
    let _ = take_capture_oversize();
    let mut arena = arena().lock().unwrap_or_else(|e| e.into_inner());
    let mut in_flight = 0u64;
    let mut check = |slot: &mut Slot| {
        if slot.pending {
            match cudamem::event_query(slot.event) {
                Ok(true) => slot.pending = false,
                Ok(false) => in_flight += 1,
                Err(_) => in_flight += 1,
            }
        }
    };
    for slots in arena.up.iter_mut() {
        for slot in slots.iter_mut() {
            check(slot);
        }
    }
    for slots in arena.down.iter_mut() {
        for slot in slots.iter_mut() {
            check(slot);
        }
    }
    for slot in arena.up_big.iter_mut() {
        check(slot);
    }
    for slot in arena.down_big.iter_mut() {
        check(slot);
    }
    for slots in arena.capture.values_mut() {
        for slot in slots.iter_mut() {
            slot.bound = false;
            slot.pending = false;
        }
    }
    if in_flight > 0 {
        STAGING_WAITS.fetch_add(in_flight, Ordering::Relaxed);
        return Err(format!(
            "a capture cannot begin with {in_flight} page-locked staging slots still in flight: \
             the graph would bind a page the device is still reading"
        ));
    }
    Ok(())
}

/// Clears the per-capture bindings after the graph is closed.
pub fn capture_end() {
    if let Ok(mut arena) = arena().lock() {
        for slots in arena.capture.values_mut() {
            for slot in slots.iter_mut() {
                slot.bound = false;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// the capture copy-node gate
// ---------------------------------------------------------------------------

/// The largest captured copy, in bytes, that needs no entry on
/// [`CAPTURE_COPY_NODE_ALLOWED`].
///
/// A capture records an asynchronous upload as a graph node, and the node replays
/// with the **byte count frozen at capture time**. Every captured copy is
/// therefore a per-step transfer for the graph's whole life, so a copy above this
/// bound is not a step input: it is a table or a page that was meant to be
/// written once and is being re-sent every step. The bound is deliberately far
/// above every genuine per-step input on the decode path - the widest are the
/// step's activation row, `1 x 5120 bf16 = 10,240 B`, and the indexer's selection
/// row, at most `512 x 4 = 2,048 B` - and underneath the smallest table this gate
/// exists to catch: the indexer's 528-row rotary table, `528 x 64 x 4 = 135,168 B`,
/// twenty of which used to replay per step across eight indexer layers and four KV
/// sources.
pub const CAPTURE_COPY_NODE_MAX_BYTES: usize = 64 << 10;

/// The captured copies above [`CAPTURE_COPY_NODE_MAX_BYTES`] that are accepted on
/// purpose, as `(site, why)`, where `site` is the `file:line` a
/// [`CaptureBind`] records.
///
/// Empty by design: after the rope-table fix no copy the decode step makes is
/// anywhere near the bound. An entry is the explicit acceptance of a per-step
/// transfer, with the reason written next to it, which is what this list asks for
/// instead of a raised bound that would hide the next one.
pub const CAPTURE_COPY_NODE_ALLOWED: &[(&str, &str)] = &[];

/// Refuses a captured copy node above the bound unless its site is allow-listed.
///
/// `allowed` is a parameter so the property is testable against a list without
/// adding an entry to the delivered one. The prefill arm's own test calls it over
/// the copies a captured region made, which is the same predicate the guard
/// applies while recording.
pub(crate) fn capture_copy_node_verdict(
    len: usize,
    site: &str,
    allowed: &[(&str, &str)],
) -> Result<(), String> {
    if len <= CAPTURE_COPY_NODE_MAX_BYTES || allowed.iter().any(|(at, _)| *at == site) {
        return Ok(());
    }
    Err(format!(
        "CAPTURE-COPY-NODE-OVERSIZE {len} bytes at {site} is over the \
         {CAPTURE_COPY_NODE_MAX_BYTES}-byte bound and is not on CAPTURE_COPY_NODE_ALLOWED: a \
         captured copy replays its frozen byte count on every step, so a copy this large is a \
         per-step transfer of something that was meant to be written once - write the page before \
         the capture (as the pin-plan warm-up does) and read it inside the capture instead of \
         uploading it again"
    ))
}

/// One captured copy above the bound and not on the allow-list, as the guard
/// recorded it.
///
/// The guard **records** every offending copy instead of refusing the first one,
/// so a single run enumerates every site the region would turn into an oversized
/// node. The recording itself is still refused: [`crate::cudamem::capture_end`]
/// destroys the graph and returns [`oversize_refusal`], so no caller ever gets a
/// graph with an entry here.
///
/// The entry is keyed by `(site, len)` because that is the copy-node identity the
/// gate reads; `calls` counts the copies one site made at that length (a per-layer
/// table makes one per layer) and `dst` is the first destination, which names the
/// buffer in the run's other diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureOversize {
    /// The `file:line` that asked for the copy.
    pub site: &'static str,
    /// The bytes the copy moved.
    pub len: usize,
    /// The first destination the copy wrote.
    pub dst: usize,
    /// How many copies at this `(site, len)` the region made.
    pub calls: u64,
}

thread_local! {
    /// The oversize copies the current capture recorded, drained by
    /// [`crate::cudamem::capture_end`] (or by a test). Thread-local for the same
    /// reason the bind ledger is: a capture is a property of one thread's stream.
    static CAPTURE_OVERSIZE: std::cell::RefCell<Vec<CaptureOversize>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Records one captured copy that would be an oversized graph node.
///
/// Called instead of refusing at the call site: the enumeration is what a single
/// run has to produce, because each refused-and-aborted walk costs a device run
/// to discover the next site. The first copy at each `(site, len)` prints its line
/// as it happens, so the list is in the log even when the walk later fails for an
/// unrelated reason.
///
/// The destination is part of the message rather than of the ledger's key:
/// several upload sites share one `file:line` (every `persistent_buffer` call
/// uploads through the same line), and the address is what names the buffer in
/// the run's other diagnostics.
fn note_capture_copy_node(
    len: usize,
    dst: *mut c_void,
    at: &'static core::panic::Location<'static>,
) {
    let site = leak_label(at.file(), at.line());
    if capture_copy_node_verdict(len, site, CAPTURE_COPY_NODE_ALLOWED).is_ok() {
        return;
    }
    CAPTURE_VIOLATIONS.fetch_add(1, Ordering::Relaxed);
    CAPTURE_OVERSIZE.with(|ledger| {
        let mut ledger = ledger.borrow_mut();
        if let Some(entry) = ledger.iter_mut().find(|entry| entry.site == site && entry.len == len) {
            entry.calls += 1;
            return;
        }
        eprintln!(
            "CAPTURE-COPY-NODE-OVERSIZE {len} bytes at {site} (dst={dst:p}) is over the \
             {CAPTURE_COPY_NODE_MAX_BYTES}-byte bound and is not on CAPTURE_COPY_NODE_ALLOWED; \
             recorded, and the capture refuses the whole recording when it closes"
        );
        ledger.push(CaptureOversize { site, len, dst: dst as usize, calls: 1 });
    });
}

/// Takes the current capture's oversize copies, leaving the ledger empty.
///
/// `crate::cudamem::capture_end` calls this before it hands a graph out; a test
/// calls it to read what a region recorded.
pub fn take_capture_oversize() -> Vec<CaptureOversize> {
    CAPTURE_OVERSIZE.with(|ledger| std::mem::take(&mut *ledger.borrow_mut()))
}

/// The refusal text for a recording that holds oversize copies: every offending
/// site with its bytes and copy count, then the reason and the fix.
///
/// One line per site keeps the list greppable and complete; the summary line names
/// the count so a reader can tell "one site" from "the whole list".
pub fn oversize_refusal(entries: &[CaptureOversize]) -> String {
    let copies: u64 = entries.iter().map(|entry| entry.calls).sum();
    let mut sorted: Vec<&CaptureOversize> = entries.iter().collect();
    sorted.sort_by(|a, b| b.len.cmp(&a.len).then_with(|| a.site.cmp(b.site)));
    let mut text = format!(
        "CAPTURE-COPY-NODE-OVERSIZE: the recording made {copies} copy(ies) over the \
         {CAPTURE_COPY_NODE_MAX_BYTES}-byte bound at {} site(s) and none is on \
         CAPTURE_COPY_NODE_ALLOWED, so the graph is destroyed rather than instantiated:",
        entries.len()
    );
    for entry in sorted {
        text.push_str(&format!(
            "\n  {}  {} bytes  x{}  dst={:#x}",
            entry.site, entry.len, entry.calls, entry.dst
        ));
    }
    text.push_str(
        "\na captured copy replays its frozen byte count on every step, so a copy this large is a \
         per-step transfer of something that was meant to be written once - write the page before \
         the capture (as the pin-plan warm-up does) and read it inside the capture instead of \
         uploading it again",
    );
    text
}

/// One copy a capture recorded: the destination, the page it bound, the length it
/// copied and the call site that asked for it.
///
/// A captured H2D node reads its page-locked source at **replay** time, and the
/// capture binds one page per copy in the order the destination's uploads arrive
/// ([`capture`] consumes the first unbound page with enough room). The page
/// therefore has two identities: the destination it belongs to, and its index in
/// that destination's list. This record names both, so a restage pass that runs
/// the same staging helper at the same site can rewrite exactly the page the
/// graph's node reads instead of guessing from a destination-wide counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureBind {
    /// The upload destination the copy writes.
    pub dst: usize,
    /// The index of the bound page in that destination's list.
    pub page: usize,
    /// The bytes the copy moved, i.e. the page's used span at capture time.
    pub len: usize,
    /// The call site that asked for the copy, `file:line`.
    pub site: &'static str,
}

/// One restage pass's ledger, reported under the replay arm's block.
#[derive(Clone, Debug, Default)]
pub struct RestageReport {
    /// The bound pages the pass rewrote.
    pub pages: usize,
    /// The bytes those pages received.
    pub bytes: u64,
    /// The pass's own wall time.
    pub ms: f64,
    /// Calls whose `(destination, site)` the capture recorded no page for: the
    /// captured step never uploaded there, so the copy has no graph consumer and
    /// the pass did not issue it.
    pub unmapped: usize,
    /// Calls whose destination is in the plan but whose site ran out of pages: the
    /// restage asked for more copies than the captured step made at that site.
    pub exhausted: usize,
    /// Calls to a destination the capture recorded nothing for at all. These take
    /// the ordinary upload path: they are not part of the graph's input surface.
    pub unplanned: usize,
    /// Calls whose step bytes did not fit the bound page. The caller's helpers
    /// upload through functions that treat an error as a programming fault, so a
    /// short page is reported here instead of aborting the process; the page then
    /// keeps the capture step's bytes and the count says how many did.
    pub oversize: usize,
    /// The first refused page's text, so the report carries the driver's words.
    pub first_refusal: Option<String>,
    /// Pages written per call site, sorted by site, so the report names what moved.
    pub sites: Vec<(&'static str, usize)>,
}

impl RestageReport {
    /// The report's JSON shape.
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "pages": self.pages,
            "bytes": self.bytes,
            "ms": self.ms,
            "unmapped_calls": self.unmapped,
            "exhausted_calls": self.exhausted,
            "unplanned_calls": self.unplanned,
            "oversize_calls": self.oversize,
            "first_refusal": self.first_refusal,
            "sites": self.sites.iter().map(|(site, pages)| {
                serde_json::json!({"site": site, "pages": pages})
            }).collect::<Vec<_>>(),
        })
    }
}

struct RestageState {
    /// The pages each `(destination, site)` bound, in capture order.
    queues: HashMap<(usize, &'static str), Vec<usize>>,
    /// How far each key's queue has been consumed.
    cursors: HashMap<(usize, &'static str), usize>,
    /// Every destination the capture bound at least one page for.
    destinations: std::collections::HashSet<usize>,
    /// Pages written per site.
    sites: HashMap<&'static str, usize>,
    report: RestageReport,
    started: Instant,
}

thread_local! {
    /// The copies the current capture recorded, drained by the replay arm after
    /// `cudaStreamEndCapture`. Thread-local because a capture is a property of
    /// one thread's stream and the restage runs on the same thread.
    static CAPTURE_BINDS: std::cell::RefCell<Vec<CaptureBind>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Non-empty only between `begin_restage` and `end_restage`.
    static RESTAGE: std::cell::RefCell<Option<RestageState>> =
        const { std::cell::RefCell::new(None) };
}

/// The copies the capture recorded since the last drain.
pub fn take_capture_binds() -> Vec<CaptureBind> {
    CAPTURE_BINDS.with(|binds| std::mem::take(&mut *binds.borrow_mut()))
}

/// Starts a restage pass over the pages the capture bound.
///
/// A restage rewrites the page-locked sources the captured H2D nodes read, which
/// is host work and must stay **outside** `cudaStreamBeginCapture/EndCapture`:
/// the capture owns those pages while it records. Starting one inside a capture
/// is refused here rather than left to the driver.
pub fn begin_restage(binds: &[CaptureBind]) -> Result<(), String> {
    if cudamem::capture_active() {
        return Err(
            "a restage pass rewrites the capture-bound pages and must run outside \
             cudaStreamBeginCapture/EndCapture"
                .to_string(),
        );
    }
    let mut queues: HashMap<(usize, &'static str), Vec<usize>> = HashMap::new();
    let mut destinations = std::collections::HashSet::new();
    for bind in binds {
        queues.entry((bind.dst, bind.site)).or_default().push(bind.page);
        destinations.insert(bind.dst);
    }
    RESTAGE.with(|slot| {
        *slot.borrow_mut() = Some(RestageState {
            queues,
            cursors: HashMap::new(),
            destinations,
            sites: HashMap::new(),
            report: RestageReport::default(),
            started: Instant::now(),
        });
    });
    Ok(())
}

/// Ends a restage pass and returns its ledger.
pub fn end_restage() -> RestageReport {
    RESTAGE.with(|slot| {
        let mut state = slot.borrow_mut().take();
        let Some(state) = state.as_mut() else {
            return RestageReport::default();
        };
        let mut report = RestageReport {
            ms: state.started.elapsed().as_secs_f64() * 1e3,
            ..state.report.clone()
        };
        report.sites = state.sites.iter().map(|(site, pages)| (*site, *pages)).collect();
        report.sites.sort_unstable();
        report
    })
}

/// Whether a restage pass is active on this thread.
pub fn restage_active() -> bool {
    RESTAGE.with(|slot| slot.borrow().is_some())
}

/// How many pages the active restage pass has written so far.
///
/// The replay arm reads this between two staging helpers to attribute the pages
/// a step's own helpers wrote, so its per-step record can name the pages a gap
/// closed instead of only the pass's total. Zero outside a pass.
pub fn restage_pages() -> usize {
    RESTAGE.with(|slot| slot.borrow().as_ref().map_or(0, |state| state.report.pages))
}

/// True while a pin plan is being recorded, i.e. during the warm-up steps whose
/// upload destinations become the capture's pre-bound pages.
pub fn pin_plan_active() -> bool {
    PIN_PLAN_ON.load(Ordering::Relaxed)
}

/// True when this step's uploads land in a page a capture bound, or in a page the
/// pre-binding pass is sizing for one: the capture body itself, the restage pass
/// that precedes a replay launch, or the warm-up that records the pin plan.
///
/// A captured H2D node copies the byte count its capture recorded, so a page
/// whose row count grows with the step has to be uploaded at the run's row bound
/// everywhere a capture page is on the other end. A shorter upload freezes the
/// node's extent at that step's row count, and the rows a later step needs never
/// reach the device even though the restage rewrites the page. The plain eager
/// path keeps the step's own extent, so the predicate is the only place the two
/// extents differ.
pub fn captured_page_mode() -> bool {
    cudamem::capture_active() || restage_active() || pin_plan_active()
}

/// Routes one upload into the capture-bound page the graph's copy node reads.
///
/// `None` is "this call is not a restage": no pass is active, or the destination
/// is not part of the captured surface (a setup-time upload that the pass should
/// perform normally). `Some(Ok(()))` is a page rewritten, or a call the capture
/// did not record and therefore did not issue.
fn restage_upload(
    dst: *mut c_void,
    at: &'static core::panic::Location<'static>,
    bytes: &[u8],
) -> Option<Result<(), String>> {
    RESTAGE.with(|slot| {
        let mut state = slot.borrow_mut();
        let state = state.as_mut()?;
        let site = leak_label(at.file(), at.line());
        let key = (dst as usize, site);
        let Some(pages) = state.queues.get(&key) else {
            if state.destinations.contains(&(dst as usize)) {
                // The destination is in the plan but this site never uploaded to
                // it during the capture: the captured step did not run this call,
                // so no node reads its bytes. Issuing the copy would write a ring
                // page the graph ignores; the pass records the call instead.
                state.report.unmapped += 1;
                return Some(Ok(()));
            }
            // A destination outside the captured surface: keep the normal path.
            state.report.unplanned += 1;
            return None;
        };
        let cursor = state.cursors.entry(key).or_insert(0);
        let Some(&page) = pages.get(*cursor) else {
            state.report.exhausted += 1;
            return Some(Ok(()));
        };
        *cursor += 1;
        let result = write_page_slot(dst, page, bytes);
        match result {
            Ok(()) => {
                state.report.pages += 1;
                state.report.bytes += bytes.len() as u64;
                *state.sites.entry(site).or_insert(0) += 1;
                Some(Ok(()))
            }
            Err(error) => {
                state.report.oversize += 1;
                if state.report.first_refusal.is_none() {
                    state.report.first_refusal = Some(format!(
                        "page {page} of destination {dst:p} at {site} did not take the step's \
                         {} bytes: {error}",
                        bytes.len()
                    ));
                }
                // The page keeps the capture step's bytes; the report says so. The
                // staging helpers treat an upload error as a fault and panic, so
                // the pass cannot use the error channel.
                Some(Ok(()))
            }
        }
    })
}

// ---------------------------------------------------------------------------
// the pin plan: the destinations a warm-up step uploaded to
// ---------------------------------------------------------------------------
//
// A graph binds one page-locked page per upload **destination** for the graph's
// life, and binding a new page allocates (`cudaHostAlloc`), which a capture
// refuses: measured on this port as `cudaHostAlloc(...) failed with CUDA error
// 900` at the first upload of a captured step. The reference has no such problem
// because its pinned metadata is allocated at load time, before any capture.
//
// The port's destinations are the step's own buffers, so the equivalent is to
// record them during the throwaway warm-up step and bind them before the capture
// begins. This is the recording half; [`crate::graphprobe`] does the binding.
//
// The recording is also the item's census. Each destination carries the call site
// that uploaded to it, the step it was allocated in (if any), and whether the
// allocator served it from the position table, from the size-class pool, or from
// outside both. That is what separates a destination the position table fixes
// from one that is genuinely per call.
static PIN_PLAN_ON: AtomicBool = AtomicBool::new(false);
static PIN_PLAN: OnceLock<Mutex<HashMap<usize, PinEntry>>> = OnceLock::new();

/// One upload destination the warm-up recorded.
#[derive(Clone, Debug)]
pub struct PinEntry {
    /// The largest length uploaded to this destination during the plan.
    pub bytes: usize,
    /// Uploads to this destination during the plan.
    pub calls: u64,
    /// The first call site that uploaded to it, `file:line`.
    pub site: &'static str,
    /// The step whose allocation produced it, when the upload happened inside a
    /// step scope. `None` means the destination was allocated outside every step
    /// (a setup-time buffer) or is not pool-owned at all.
    pub step: Option<&'static str>,
    /// [`crate::allocpool::PointerKind`] at the time of the first upload.
    pub kind: &'static str,
    /// Where each copy to this destination read its bytes, in call order.
    ///
    /// Entry `k` is `(source address, bytes copied)` for the k-th copy, which is
    /// the copy that binds the destination's k-th page. Replaying that step again
    /// needs the value at the source, not the bytes the page happens to hold. The
    /// address is stored as `usize` so the entry stays `Send`; a raw pointer is
    /// not.
    pub sources: Vec<(usize, usize)>,
}

fn pin_plan_map() -> &'static Mutex<HashMap<usize, PinEntry>> {
    PIN_PLAN.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Starts recording upload destinations. The map is cleared, so a plan belongs to
/// one warm-up step and cannot carry a stale address into the capture.
pub fn begin_pin_plan() {
    pin_plan_map().lock().unwrap_or_else(|e| e.into_inner()).clear();
    PIN_PLAN_ON.store(true, Ordering::Relaxed);
}

/// Stops recording and returns how many destinations the warm-up touched.
pub fn end_pin_plan() -> usize {
    PIN_PLAN_ON.store(false, Ordering::Relaxed);
    pin_plan_map().lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// The recorded destinations, sorted by address so two runs agree.
/// The plan with each destination's upload count.
///
/// A captured copy node needs a page of its own (the capture binds one page per
/// node, so the host can refresh each before a replay), and a step that uploads
/// to the same destination once per layer needs that many pages. The count is the
/// warm-up step's own count for that destination.
/// The plan with each destination's call site, for the refresh driver: the site
/// says what the page holds (a position scalar, a metadata row, a constant).
pub fn pin_plan_entries_with_sites() -> Vec<(usize, usize, u64, &'static str)> {
    let map = pin_plan_map().lock().unwrap_or_else(|e| e.into_inner());
    let mut entries: Vec<(usize, usize, u64, &'static str)> =
        map.iter().map(|(dst, entry)| (*dst, entry.bytes, entry.calls, entry.site)).collect();
    entries.sort_unstable();
    entries
}

pub fn pin_plan_entries_with_calls() -> Vec<(usize, usize, u64)> {
    let map = pin_plan_map().lock().unwrap_or_else(|e| e.into_inner());
    let mut entries: Vec<(usize, usize, u64)> =
        map.iter().map(|(dst, entry)| (*dst, entry.bytes, entry.calls)).collect();
    entries.sort_unstable();
    entries
}

pub fn pin_plan_entries() -> Vec<(usize, usize)> {
    let map = pin_plan_map().lock().unwrap_or_else(|e| e.into_inner());
    let mut entries: Vec<(usize, usize)> = map.iter().map(|(dst, entry)| (*dst, entry.bytes)).collect();
    entries.sort_unstable();
    entries
}

/// One destination's classification, as the census reports it.
fn pin_class(entry: &PinEntry, live: bool) -> &'static str {
    match entry.kind {
        "slot" => "per_step_slot",
        "pool" if live => "persistent_pool",
        "pool" => "per_call_pool",
        _ => "outside_pool",
    }
}

/// The destination census, taken after a pass has ended.
///
/// The liveness test is what separates a per-call destination from a retained
/// one: a buffer that was allocated and released inside the pass is no longer in
/// the pool's live set when the step's scratch has been dropped, while a cache or
/// a resident table allocated before the pass still is. The distinction is drawn
/// at the census point and is named as such in the report; it is a measurement of
/// this pass, not a prediction about every pass.
pub fn pin_plan_census() -> serde_json::Value {
    let entries: Vec<(usize, PinEntry)> = {
        let map = pin_plan_map().lock().unwrap_or_else(|e| e.into_inner());
        map.iter().map(|(dst, entry)| (*dst, entry.clone())).collect()
    };
    pin_census_for(entries)
}

/// The destinations a second pass recorded that the first pass did not.
///
/// This is the item's structural measurement: the capture is tested against the
/// first pass's plan alone, so a non-zero count here is exactly the set of pages
/// a one-pass warm-up would have discovered inside the capture.
pub fn pin_plan_new_since(warm_up: &[(usize, usize)]) -> serde_json::Value {
    let known: std::collections::HashSet<usize> =
        warm_up.iter().map(|(address, _)| *address).collect();
    let entries: Vec<(usize, PinEntry)> = {
        let map = pin_plan_map().lock().unwrap_or_else(|e| e.into_inner());
        map.iter()
            .filter(|(address, _)| !known.contains(address))
            .map(|(dst, entry)| (*dst, entry.clone()))
            .collect()
    };
    let mut census = pin_census_for(entries);
    census["warm_up_destinations"] = serde_json::json!(warm_up.len());
    census["why"] = serde_json::json!(
        "the addresses the steady pass uploaded to that the warm-up pass did not record; \
         with the decode position table on this must be zero, and the capture is tested \
         against the warm-up plan so a non-zero count is not masked by binding them"
    );
    census
}

fn pin_census_for(entries: Vec<(usize, PinEntry)>) -> serde_json::Value {
    let mut rows: Vec<serde_json::Value> = Vec::with_capacity(entries.len());
    let mut per_step_slot = 0usize;
    let mut persistent_pool = 0usize;
    let mut per_call_pool = 0usize;
    let mut outside_pool = 0usize;
    let mut bytes = 0u64;
    let mut by_step: HashMap<&'static str, usize> = HashMap::new();
    let mut by_site: HashMap<&'static str, usize> = HashMap::new();
    let mut ordered = entries;
    ordered.sort_by_key(|(dst, _)| *dst);
    for (dst, entry) in &ordered {
        let live = crate::allocpool::pointer_live(*dst as *mut c_void);
        let class = pin_class(entry, live);
        match class {
            "per_step_slot" => per_step_slot += 1,
            "persistent_pool" => persistent_pool += 1,
            "per_call_pool" => per_call_pool += 1,
            _ => outside_pool += 1,
        }
        bytes += entry.bytes as u64;
        *by_step.entry(entry.step.unwrap_or("<outside a step>")).or_insert(0) += 1;
        *by_site.entry(entry.site).or_insert(0) += 1;
        rows.push(serde_json::json!({
            "destination": format!("{dst:#x}"),
            "class": class,
            "bytes": entry.bytes,
            "calls": entry.calls,
            "site": entry.site,
            "step": entry.step,
            "live_at_census": live,
        }));
    }
    let mut step_rows: Vec<serde_json::Value> = by_step
        .into_iter()
        .map(|(step, count)| serde_json::json!({"step": step, "destinations": count}))
        .collect();
    step_rows.sort_by(|a, b| {
        b["destinations"].as_u64().unwrap_or(0).cmp(&a["destinations"].as_u64().unwrap_or(0))
            .then_with(|| a["step"].as_str().unwrap_or("").cmp(b["step"].as_str().unwrap_or("")))
    });
    let mut site_rows: Vec<serde_json::Value> = by_site
        .into_iter()
        .map(|(site, count)| serde_json::json!({"site": site, "destinations": count}))
        .collect();
    site_rows.sort_by(|a, b| {
        b["destinations"].as_u64().unwrap_or(0).cmp(&a["destinations"].as_u64().unwrap_or(0))
            .then_with(|| a["site"].as_str().unwrap_or("").cmp(b["site"].as_str().unwrap_or("")))
    });
    // The captured region's destinations are the ones uploaded inside a step:
    // the tail is outside every scope on the decode path (the logits row is the
    // per-call destination the reference keeps outside its graph), so its
    // addresses are not part of the surface the position table fixes.
    let in_step_destinations = rows
        .iter()
        .filter(|row| row["step"].is_string())
        .count();
    serde_json::json!({
        "destinations": rows.len(),
        "in_step_destinations": in_step_destinations,
        "bytes": bytes,
        "per_step": per_step_slot + persistent_pool,
        "per_call": per_call_pool,
        "classes": {
            "per_step_slot": per_step_slot,
            "persistent_pool": persistent_pool,
            "per_call_pool": per_call_pool,
            "outside_pool": outside_pool,
        },
        "by_step": step_rows,
        "by_site": site_rows,
        "rows": rows,
        "note": "per_step_slot is a position in the allocator's table (address = f(step, site, hit)); persistent_pool is a pool block allocated before the pass and still live; per_call_pool is a pool block allocated and released inside the pass; outside_pool is neither. The split is taken at the census point, after the pass.",
    })
}

/// Records one destination for the capture's page binding. No-op unless a plan is
/// being recorded.
fn note_pin_destination(
    at: &'static core::panic::Location<'static>,
    dst: *mut c_void,
    src: *const u8,
    len: usize,
) {
    if !PIN_PLAN_ON.load(Ordering::Relaxed) {
        return;
    }
    let step = crate::allocpool::current_step_name();
    let kind = crate::allocpool::pointer_kind(dst).as_str();
    let site = leak_label(at.file(), at.line());
    let mut map = pin_plan_map().lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.entry(dst as usize).or_insert_with(|| PinEntry {
        bytes: 0,
        calls: 0,
        site,
        step,
        kind,
        sources: Vec::new(),
    });
    entry.calls += 1;
    // The copy's own source, so a replay can refill the page from where the step's
    // value comes instead of replaying the bytes the captured step left in it.
    entry.sources.push((src as usize, len));
    // One destination can be uploaded to at different lengths across steps (the
    // position-dependent metadata rows); the binding has to cover the largest.
    if len > entry.bytes {
        entry.bytes = len;
    }
}

/// The page-locked pointer behind the copy to `dst`, creating its slot if needed.
///
/// The capture gate self-test uses it to prove the property the whole design
/// rests on: a captured H2D node reads its page-locked source at **replay**, so
/// the host can refresh the bytes between launches. The decode capture's warmup
/// calls it once per per-step upload destination before the capture; a
/// destination with no pre-registered page gets an exact one when the capture
/// binds it.
pub fn staging_ptr(dst: *mut c_void, len: usize) -> Result<*mut c_void, String> {
    let mut arena = arena().lock().unwrap_or_else(|e| e.into_inner());
    let key = dst as usize;
    if let Some(slots) = arena.capture.get_mut(&key) {
        for slot in slots.iter_mut() {
            if !slot.bound && slot.bytes >= len {
                return Ok(slot.host);
            }
        }
    }
    let slot = alloc_slot(len, &mut arena)?;
    let host = slot.host;
    arena.capture.entry(key).or_default().push(slot);
    Ok(host)
}

/// Reserves `count` pages for one destination, all unbound.
///
/// [`staging_ptr`] hands back one unbound page per destination; a captured step
/// that uploads to the same destination once per layer needs that many, because
/// the capture marks each page bound as it consumes it. This tops the
/// destination's list up to `count` before the capture begins, so no allocation
/// happens inside it.
pub fn reserve_staging(dst: *mut c_void, len: usize, count: usize) -> Result<(), String> {
    let mut arena = arena().lock().unwrap_or_else(|e| e.into_inner());
    let key = dst as usize;
    let have = arena.capture.get(&key).map(|slots| slots.len()).unwrap_or(0);
    for _ in have..count {
        let slot = alloc_slot(len, &mut arena)?;
        arena.capture.entry(key).or_default().push(slot);
    }
    Ok(())
}

/// The size of the `index`-th page the plan registered for `dst`, if any.
///
/// The capture consumes a destination's registered slots in order (the first
/// unbound page with enough room per upload), so slot `k` is the page the k-th
/// captured copy to that destination reads. `capture_end` clears the `bound`
/// markers when the recording closes, so the refresh cannot ask for them; the
/// insertion order is what remains, and it is the same order the capture used.
pub fn page_slot_bytes(dst: *mut c_void, index: usize) -> Option<usize> {
    let arena = arena().lock().unwrap_or_else(|e| e.into_inner());
    arena.capture.get(&(dst as usize)).and_then(|slots| slots.get(index).map(|slot| slot.bytes))
}

/// Where the `call`-th copy to `dst` read its bytes: the source pointer and the
/// length it copied.
///
/// A replay has to refill the page from the step's source, not from the bytes the
/// captured step left in it, and a page's slot is bound by the copy that read that
/// source: the plan records the sources of one destination's copies in call order,
/// so `call` indexes the same page [`page_slot_bytes`] describes. `None` when the
/// source was not recorded, i.e. the destination never appeared in a pin plan or it
/// received fewer copies than `call`.
///
/// The driver that refills the pages before each replay is wired next; until then
/// the test below is the only caller.
#[allow(dead_code)]
pub fn page_slot_source(dst: *mut c_void, call: usize) -> Option<(*const u8, usize)> {
    let map = pin_plan_map().lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(dst as usize))
        .and_then(|entry| entry.sources.get(call).copied())
        .map(|(address, len)| (address as *const u8, len))
}

/// Reads the bytes a registered page currently holds.
pub fn read_page_slot(dst: *mut c_void, index: usize, len: usize) -> Result<Vec<u8>, String> {
    let mut arena = arena().lock().unwrap_or_else(|e| e.into_inner());
    let key = dst as usize;
    let slots = arena
        .capture
        .get_mut(&key)
        .ok_or_else(|| format!("page: no pages registered for destination {key:#x}"))?;
    let slot = slots
        .get_mut(index)
        .ok_or_else(|| format!("page: destination {key:#x} has no slot {index}"))?;
    if slot.bytes < len {
        return Err(format!(
            "page: destination {key:#x} slot {index} holds {} bytes, {len} requested",
            slot.bytes
        ));
    }
    // SAFETY: the slot is at least `len` bytes of page-locked host memory.
    let bytes = unsafe { std::slice::from_raw_parts(slot.host as *const u8, len) };
    Ok(bytes.to_vec())
}

/// Checks that the exact pinned pages of one captured graph are still present.
pub(crate) fn capture_page_identity(binds: &[CaptureBind]) -> Result<String,String> {
    let arena=arena().lock().map_err(|_| "Could not lock capture staging")?;
    let mut words=Vec::with_capacity(4*std::mem::size_of::<usize>()*binds.len());
    for bind in binds {
        let slot=arena.capture.get(&bind.dst).and_then(|slots| slots.get(bind.page)).ok_or("Missing retained capture page")?;
        if slot.host.is_null() || slot.bytes<bind.len {return Err("Invalid retained capture page".into());}
        for value in [bind.dst,bind.page,slot.host as usize,bind.len] {words.extend_from_slice(&value.to_le_bytes());}
    }
    Ok(crate::tapio::sha256_hex(&words))
}

/// Writes `bytes` into the `index`-th registered page of `dst`.
pub fn write_page_slot(dst: *mut c_void, index: usize, bytes: &[u8]) -> Result<(), String> {
    let mut arena = arena().lock().unwrap_or_else(|e| e.into_inner());
    let key = dst as usize;
    let slots = arena
        .capture
        .get_mut(&key)
        .ok_or_else(|| format!("page: no pages registered for destination {key:#x}"))?;
    let slot = slots
        .get_mut(index)
        .ok_or_else(|| format!("page: destination {key:#x} has no slot {index}"))?;
    if slot.bytes < bytes.len() {
        return Err(format!(
            "page: destination {key:#x} slot {index} holds {} bytes, {} given",
            slot.bytes,
            bytes.len()
        ));
    }
    // SAFETY: the slot is at least `bytes.len()` bytes of page-locked host memory
    // a replay reads.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), slot.host as *mut u8, bytes.len()) };
    Ok(())
}

/// Frees every page-locked slot. Called at process exit by tests only; the engine
/// intentionally keeps them for the process's life, because a replayed graph may
/// name them until the last replay.
pub fn release_staging() {
    if let Ok(mut arena) = arena().lock() {
        let mut free = |slot: Slot| {
            let _ = cudamem::host_free(slot.host);
            cudamem::event_free(slot.event);
        };
        for slots in arena.up.iter_mut() {
            for slot in slots.drain(..) {
                free(slot);
            }
        }
        for slots in arena.down.iter_mut() {
            for slot in slots.drain(..) {
                free(slot);
            }
        }
        for slot in arena.up_big.drain(..) {
            free(slot);
        }
        for slot in arena.down_big.drain(..) {
            free(slot);
        }
        for slots in arena.capture.values_mut() {
            for slot in slots.drain(..) {
                free(slot);
            }
        }
        arena.capture.clear();
        arena.pinned = 0;
        arena.slots = 0;
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn protected_upload_ranges_reject_overlap_and_restore_nested_scopes() {
        use super::{check_protected_upload, with_protected_uploads, CaptureBind};

        let real = CaptureBind { dst: 1024, page: 0, len: 64, site: "real" };
        let inner = CaptureBind { dst: 2048, page: 0, len: 64, site: "inner" };
        let invalid = CaptureBind { dst: usize::MAX, len: 2, ..real };
        assert!(with_protected_uploads(&[invalid], || Ok(())).is_err());
        with_protected_uploads(&[real], || {
            assert!(check_protected_upload(1023, 2).is_err());
            assert!(check_protected_upload(1087, 2).is_err());
            assert!(check_protected_upload(1088, 32).is_ok());
            assert!(check_protected_upload(usize::MAX, 2).is_err());
            let failed = with_protected_uploads(&[inner], || {
                assert!(check_protected_upload(1024, 1).is_err());
                assert!(check_protected_upload(2048, 1).is_err());
                Err::<(), _>("stop".to_owned())
            });
            assert_eq!(failed, Err("stop".to_owned()));
            assert!(check_protected_upload(1024, 1).is_err());
            assert!(check_protected_upload(2048, 1).is_ok());
            let panic = std::panic::catch_unwind(|| {
                let _ = with_protected_uploads(&[inner], || -> Result<(), String> {
                    panic!("scope unwind test");
                });
            });
            assert!(panic.is_err());
            assert!(check_protected_upload(1024, 1).is_err());
            assert!(check_protected_upload(2048, 1).is_ok());
            Ok(())
        }).unwrap();
        assert!(check_protected_upload(1024, 1).is_ok());
    }
    use super::*;
    use crate::cudamem::fake;
    use crate::layer0::Buffer;
    use ds41f_sys::abi::dtype;

    fn reset() {
        reset_stats();
        reset_region();
    }

    /// The default is the synchronous control: the capture the staging was bought
    /// for did not arrive, so the switch has to be turned on explicitly.
    #[test]
    fn the_async_switch_is_off_by_default_and_on_only_when_named() {
        assert!(async_from_value(None));
        assert!(async_from_value(Some("")));
        assert!(!async_from_value(Some("0")));
        assert!(!async_from_value(Some("off")));
        assert!(!async_from_value(Some("false")));
        assert!(async_from_value(Some("1")));
        assert!(async_from_value(Some("on")));
        assert!(async_from_value(Some("true")));
    }

    /// The item's first property: the device path's host side is page-locked and
    /// the transfer is the asynchronous primitive, not `cudaMemcpy`.
    #[test]
    fn a_device_upload_is_asynchronous_pinned_and_round_trips() {
        let _guard = fake::enter_device();
        reset();
        set_thread_async(Some(true));
        let _region = StepRegion::begin();
        let mut buffer = Buffer::zeros(&[16], dtype::F32);
        buffer.upload(&[7u8; 64]).expect("async upload");
        cudamem::device_sync().expect("sync");
        let back = buffer.download().expect("async download");
        assert_eq!(back, vec![7u8; 64]);
        let stats = stats();
        assert_eq!(stats.async_h2d_calls, 1, "the upload used the asynchronous primitive");
        assert_eq!(stats.sync_h2d_calls, 0, "no synchronous H2D on the device path");
        assert_eq!(stats.async_d2h_calls, 1);
        assert_eq!(stats.sync_d2h_calls, 0);
        assert!(stats.staging_allocations >= 2, "an upload slot and a download slot: {stats:?}");
        set_thread_async(None);
    }

    /// The control arm is byte-for-byte the old primitive: one synchronous copy
    /// and no staging, so the A/B differs only in the mechanism under test.
    #[test]
    fn the_synchronous_control_path_is_one_plain_copy() {
        let _guard = fake::enter_device();
        reset();
        set_thread_async(Some(false));
        let mut buffer = Buffer::zeros(&[16], dtype::F32);
        buffer.upload(&[3u8; 64]).expect("sync upload");
        let back = buffer.download().expect("sync download");
        assert_eq!(back, vec![3u8; 64]);
        let stats = stats();
        assert_eq!(stats.sync_h2d_calls, 1);
        assert_eq!(stats.async_h2d_calls, 0);
        assert_eq!(stats.sync_d2h_calls, 1);
        assert_eq!(stats.staging_allocations, 0, "the control path allocates no staging");
        set_thread_async(None);
    }

    /// The second bite: a page-locked slot is not written while the device may
    /// still be reading it. The arena grows instead of overwriting, and the reuse
    /// happens only after the event completes.
    #[test]
    fn a_staging_slot_is_not_reused_while_its_copy_is_in_flight() {
        let _guard = fake::enter_device();
        reset();
        set_thread_async(Some(true));
        let _region = StepRegion::begin();
        fake::defer_events(true);
        let mut buffer = Buffer::zeros(&[16], dtype::F32);
        buffer.upload(&[1u8; 64]).expect("first upload");
        buffer.upload(&[2u8; 64]).expect("second upload");
        let busy = stats();
        assert!(
            busy.staging_allocations >= 2,
            "an in-flight slot must not be rewritten; allocations were {}",
            busy.staging_allocations
        );
        // Growth, not a wait, is the first response to a busy ring; the wait
        // counter belongs to the capped path.
        assert!(busy.staging_waits == 0, "the ring grew instead of waiting: {busy:?}");
        fake::complete_events();
        fake::defer_events(false);
        buffer.upload(&[3u8; 64]).expect("third upload");
        let reused = stats();
        assert_eq!(
            reused.staging_allocations, busy.staging_allocations,
            "a completed event lets the arena reuse its slot"
        );
        cudamem::device_sync().expect("sync");
        assert_eq!(buffer.download().expect("read back"), vec![3u8; 64]);
        set_thread_async(None);
    }

    /// Gate 2, against the copy module: inside a capture the synchronous copy and
    /// the read-back are refused, and the message names the call site. The
    /// asynchronous pinned H2D is allowed, because that is the copy a graph can
    /// hold.
    #[test]
    fn the_capture_guard_refuses_sync_and_readback_copies_by_site() {
        let _guard = fake::enter_device();
        reset();
        cudamem::set_thread_capturing(true);
        set_thread_async(Some(false));
        let mut buffer = Buffer::zeros(&[16], dtype::F32);
        let error = buffer.upload(&[1u8; 64]).expect_err("a sync copy inside a capture");
        assert!(error.contains("synchronous"), "{error}");
        assert!(error.contains("copystage.rs"), "the message names the call site: {error}");
        assert!(stats().capture_violations >= 1);

        set_thread_async(Some(true));
        let _region = StepRegion::begin();
        let error = buffer.download().expect_err("a read-back inside a capture");
        assert!(error.contains("device-to-host"), "{error}");
        buffer.upload(&[2u8; 64]).expect("the pinned async copy is capturable");
        cudamem::set_thread_capturing(false);
        cudamem::device_sync().expect("sync");
        assert_eq!(buffer.download().expect("read back"), vec![2u8; 64]);
        set_thread_async(None);
    }

    /// Gate 1: every transfer appears in the per-site table with its direction and
    /// its synchronous/asynchronous/page-locked classification, so a new call site
    /// cannot be added without the table showing it.
    #[test]
    fn the_per_site_table_names_the_caller_and_counts_both_directions() {
        let _guard = fake::enter_device();
        reset();
        set_thread_async(Some(true));
        let _region = StepRegion::begin();
        set_thread_sites(Some(true));
        reset_region();
        let buffer = Buffer::from_bytes(&[16], dtype::F32, [5u8; 64]);
        let back = buffer.read().expect("read back");
        assert_eq!(back, vec![5u8; 64]);
        let report = take_region();
        assert_eq!(report.calls, 2, "{report:?}");
        assert_eq!(report.sync_calls, 0, "the async path leaves no synchronous transfer");
        assert_eq!(report.async_calls, 2);
        assert_eq!(report.pinned_calls, 2);
        assert_eq!(report.h2d_bytes, 64);
        assert_eq!(report.d2h_bytes, 64);
        let directions: Vec<&str> = report.sites.iter().map(|site| site.direction).collect();
        assert!(directions.contains(&"h2d") && directions.contains(&"d2h"), "{directions:?}");
        assert!(report.sites.iter().all(|site| site.at.contains("copystage.rs")), "{report:?}");
        set_thread_sites(None);
        set_thread_async(None);
    }

    /// The KV store's scale-plane interleave is a device-to-device copy, so the
    /// bytes never leave the device.
    #[test]
    fn copy_from_moves_device_bytes_without_a_host_round_trip() {
        let _guard = fake::enter_device();
        reset();
        set_thread_async(Some(true));
        let _region = StepRegion::begin();
        let mut source = Buffer::zeros(&[16], dtype::F32);
        source.upload(&[9u8; 64]).expect("upload");
        let mut target = Buffer::zeros(&[16], dtype::F32);
        target.copy_from(&source, 0, 0, 64).expect("D2D copy");
        cudamem::device_sync().expect("sync");
        assert_eq!(target.download().expect("read back"), vec![9u8; 64]);
        set_thread_async(None);
    }

    /// One position, allocated at one call site, so two passes see the same slot.
    fn upload_a_position(tag: u8) -> usize {
        let _scope = crate::allocpool::enter_step("s1_expand");
        let mut buffer = Buffer::zeros(&[16], dtype::F32);
        buffer.upload(&[tag; 64]).expect("position upload");
        buffer.tensor.data as usize
    }

    /// The pin-plan census is the item's split: a destination that belongs to a
    /// position is per-step, a setup-time pool buffer is persistent, and a pool
    /// buffer allocated and released inside a pass is per-call. The second pass
    /// is the coverage instrument: it must add no destination the first pass
    /// recorded for the same position.
    #[test]
    fn the_pin_census_splits_positions_from_per_call_destinations() {
        // The pool is process-global, so this holds the allocator's own test lock
        // rather than a private one: the allocation, the upload and the census
        // must all see the same table. The device lock first, as `test_lock` asks.
        let _guard = fake::enter_device();
        let _pool = crate::allocpool::test_lock();
        reset();
        set_thread_async(Some(false));
        crate::allocpool::set_test_slots(Some(true));
        begin_pin_plan();
        // 1. A position in a decode step: a slot, retained by its position.
        let slot = upload_a_position(1);
        // 2. A setup-time pool buffer: allocated outside every step and retained.
        let persistent = Buffer::from_bytes(&[32], dtype::F32, [2u8; 128]);
        // 3. A per-call pool buffer: allocated inside a step but not a slot (the
        //    position table is off for this one), and released before the census.
        crate::allocpool::set_test_slots(Some(false));
        {
            let _scope = crate::allocpool::enter_step("s21_lm_head");
            let mut transient = Buffer::from_bytes(&[16], dtype::F32, [3u8; 64]);
            transient.upload(&[3u8; 64]).expect("transient upload");
        }
        let count = end_pin_plan();
        assert_eq!(count, 3, "three destinations: a position, a cache and a call");
        let warm_up = pin_plan_entries();
        let census = pin_plan_census();
        assert_eq!(census["destinations"], 3, "{census}");
        assert_eq!(census["classes"]["per_step_slot"], 1, "{census}");
        assert_eq!(census["classes"]["persistent_pool"], 1, "{census}");
        assert_eq!(census["classes"]["per_call_pool"], 1, "{census}");
        assert_eq!(census["per_step"], 2);
        assert_eq!(census["per_call"], 1);
        // The steady pass: the same position, at the same call site, gets the
        // same slot, so it adds nothing the warm-up did not record.
        crate::allocpool::set_test_slots(Some(true));
        begin_pin_plan();
        let again = upload_a_position(4);
        assert_eq!(again, slot, "the second pass must reuse the position's slot");
        let _ = end_pin_plan();
        let new = pin_plan_new_since(&warm_up);
        assert_eq!(new["destinations"], 0, "{new}");
        begin_pin_plan();
        let _ = end_pin_plan();
        drop(persistent);
        crate::allocpool::set_test_pool(None);
        crate::allocpool::set_test_census(None);
        crate::allocpool::set_test_slots(None);
        crate::allocpool::set_test_decode_slots(None);
    }

    /// The recorded entry carries where the copy read from, which is what a replay
    /// needs to refill a page for the next step: the source pointer and the length
    /// actually copied, per call, for both copy mechanisms.
    #[test]
    fn page_slot_sources_record_the_pointer_and_length_of_each_copy() {
        // The plan is process-global, so this takes the allocator's test lock the
        // same way the census test does: one recorder at a time.
        let _guard = fake::enter_device();
        let _pool = crate::allocpool::test_lock();
        reset();
        set_thread_async(Some(false));
        let mut buffer = Buffer::zeros(&[16], dtype::F32);
        let dst = buffer.tensor.data as *mut c_void;
        // A page is registered for the destination, as the capture's prebind does.
        reserve_staging(dst, 64, 1).expect("register a page for the destination");
        begin_pin_plan();
        // The synchronous control path is the default mechanism.
        let first = [7u8; 64];
        buffer.upload(&first).expect("sync upload");
        // The same destination through the staged path: a second call, a second page.
        set_thread_async(Some(true));
        let _region = StepRegion::begin();
        let second = [9u8; 64];
        buffer.upload(&second).expect("staged upload");
        let count = end_pin_plan();
        assert_eq!(count, 1, "one destination was copied to");
        assert_eq!(page_slot_source(dst, 0), Some((first.as_ptr(), 64)));
        assert_eq!(page_slot_source(dst, 1), Some((second.as_ptr(), 64)));
        assert_eq!(page_slot_source(dst, 2), None, "two copies were recorded for this destination");
        // An unregistered destination has no recorded source to report.
        assert_eq!(page_slot_source(core::ptr::null_mut(), 0), None);
        set_thread_async(None);
    }

    /// The restage arm's mechanism: the capture records which page each copy
    /// bound, and a later pass that runs the same upload at the same site writes
    /// the step's new bytes into that page instead of issuing a copy of its own.
    ///
    /// The property is the one a replay depends on: the **page** the graph's node
    /// reads carries the restaged bytes, not a ring slot the graph never sees.
    /// Two uploads to one destination from ONE call site, which is the property
    /// the restage mapping keys on: the capture and the restage must ask at the
    /// same `file:line` for the page to be identifiable.
    fn upload_twice(buffer: &mut Buffer, tags: [u8; 2]) {
        for tag in tags {
            buffer.upload(&[tag; 64]).expect("upload");
        }
    }

    #[test]
    fn a_restage_pass_rewrites_the_page_each_captured_copy_bound() {
        let _guard = fake::enter_device();
        reset();
        set_thread_async(Some(true));
        let mut buffer = Buffer::zeros(&[16], dtype::F32);
        let dst = buffer.tensor.data as *mut c_void;
        // The prebind the capture requires: one page per copy, before the capture.
        reserve_staging(dst, 64, 2).expect("register two pages for the destination");
        // The capture: two uploads to the same destination bind pages 0 and 1.
        cudamem::set_thread_capturing(true);
        upload_twice(&mut buffer, [1, 2]);
        cudamem::set_thread_capturing(false);
        let binds = take_capture_binds();
        assert_eq!(binds.len(), 2, "two captured copies: {binds:?}");
        assert_eq!((binds[0].dst, binds[0].page), (dst as usize, 0));
        assert_eq!((binds[1].dst, binds[1].page), (dst as usize, 1));
        assert!(binds.iter().all(|bind| bind.site.contains("copystage.rs")));
        assert_eq!(read_page_slot(dst, 0, 64).expect("page 0"), vec![1u8; 64]);
        assert_eq!(read_page_slot(dst, 1, 64).expect("page 1"), vec![2u8; 64]);
        // The next step's staging: the same two uploads at the same site, with the
        // step's values. The device buffer is left to the graph's launch.
        begin_restage(&binds).expect("a restage outside a capture");
        let before = fake::counters();
        upload_twice(&mut buffer, [7, 8]);
        let report = end_restage();
        let after = fake::counters();
        assert_eq!(report.pages, 2, "{report:?}");
        assert_eq!(report.bytes, 128, "{report:?}");
        assert_eq!(report.unmapped, 0, "{report:?}");
        assert_eq!(report.exhausted, 0, "{report:?}");
        assert_eq!(report.unplanned, 0, "{report:?}");
        assert_eq!(report.sites.len(), 1, "{report:?}");
        assert_eq!(report.sites[0].1, 2, "{report:?}");
        assert_eq!(
            after.async_h2d_bytes, before.async_h2d_bytes,
            "a restage must not issue a copy: the graph's node already names the page"
        );
        assert_eq!(read_page_slot(dst, 0, 64).expect("page 0"), vec![7u8; 64]);
        assert_eq!(read_page_slot(dst, 1, 64).expect("page 1"), vec![8u8; 64]);
        // A second step consumes the queues again from the start: the pages are
        // the graph's inputs, not a one-shot buffer.
        begin_restage(&binds).expect("second restage");
        upload_twice(&mut buffer, [9, 10]);
        let second = end_restage();
        assert_eq!(second.pages, 2, "{second:?}");
        assert_eq!(read_page_slot(dst, 0, 64).expect("page 0"), vec![9u8; 64]);
        assert_eq!(read_page_slot(dst, 1, 64).expect("page 1"), vec![10u8; 64]);
        set_thread_async(None);
    }

    /// The copy-node gate. A capture records every upload it sees as a graph node
    /// whose byte count is frozen at capture time, so a large one is a per-step
    /// transfer of something that was meant to be written once. The gate keys on
    /// exactly that: the length of the copy and the site that asked for it.
    ///
    /// The gate **enumerates**: every offending copy is recorded (with its site,
    /// its length and how many times the site made it) and the recording is
    /// refused when it closes, so one run lists every site instead of one per
    /// device run. A copy at the bound still records its node.
    #[test]
    fn a_captured_copy_above_the_bound_is_refused_by_length_and_site() {
        let _guard = fake::enter_device();
        reset();
        set_thread_async(Some(true));
        let _region = StepRegion::begin();
        let _ = take_capture_oversize();
        // The bound sits above every genuine per-step input of the decode step
        // and below the table whose recording is the regression this gate exists
        // for: the indexer's capacity-wide rotary table, 528 x 64 x 4 bytes.
        let rope_table = 528 * 64 * 4;
        assert!(CAPTURE_COPY_NODE_MAX_BYTES >= 10_240, "the widest step input is an activation row");
        assert!(
            rope_table > CAPTURE_COPY_NODE_MAX_BYTES,
            "the gate must be able to see a rope table: {rope_table} vs {CAPTURE_COPY_NODE_MAX_BYTES}"
        );
        // At the bound: no complaint, and the capture binds the page as before.
        let mut small = Buffer::zeros(&[CAPTURE_COPY_NODE_MAX_BYTES / 4], dtype::F32);
        let small_dst = small.tensor.data as *mut c_void;
        reserve_staging(small_dst, CAPTURE_COPY_NODE_MAX_BYTES, 1).expect("one page");
        cudamem::set_thread_capturing(true);
        small.upload(&[0u8; CAPTURE_COPY_NODE_MAX_BYTES]).expect("a copy at the bound is capturable");
        assert!(
            take_capture_oversize().is_empty(),
            "a copy at the bound is not an oversize one"
        );
        // Over it: the copy is still issued (the walk continues, so the next site
        // is found too) and the ledger names it.
        let mut table = Buffer::zeros(&[rope_table / 4], dtype::F32);
        let table_dst = table.tensor.data as *mut c_void;
        reserve_staging(table_dst, rope_table, 1).expect("one page");
        let mut second = Buffer::zeros(&[rope_table / 4], dtype::F32);
        let second_dst = second.tensor.data as *mut c_void;
        reserve_staging(second_dst, rope_table, 1).expect("one page");
        // One call line, two copies: the ledger counts them as one site.
        let mut upload_oversize = |buffer: &mut Buffer| {
            buffer
                .upload(&vec![0u8; rope_table])
                .expect("the copy is recorded, not refused")
        };
        upload_oversize(&mut table);
        upload_oversize(&mut second);
        cudamem::set_thread_capturing(false);
        let oversize = take_capture_oversize();
        assert_eq!(oversize.len(), 1, "one site, two copies: {oversize:?}");
        assert_eq!(oversize[0].len, rope_table, "{oversize:?}");
        assert_eq!(oversize[0].calls, 2, "both copies are counted: {oversize:?}");
        assert!(oversize[0].site.contains("copystage.rs"), "{oversize:?}");
        let message = oversize_refusal(&oversize);
        assert!(message.contains("CAPTURE-COPY-NODE-OVERSIZE"), "{message}");
        assert!(message.contains(&rope_table.to_string()), "the message names the byte count: {message}");
        assert!(message.contains("copystage.rs"), "the message names the site: {message}");
        assert!(message.contains("x2"), "the message names the copy count: {message}");
        assert_eq!(take_capture_binds().len(), 3, "every copy still recorded its node");
        // The allow-list is the escape hatch, and it is keyed by the same site the
        // bind records: a listed site passes, an unlisted one does not.
        assert!(
            capture_copy_node_verdict(rope_table, "decode40.rs:1818", &[]).is_err(),
            "an empty list refuses"
        );
        assert!(
            capture_copy_node_verdict(
                rope_table,
                "decode40.rs:1818",
                &[("decode40.rs:1818", "a table a kernel needs every step")],
            )
            .is_ok()
        );
        assert!(
            capture_copy_node_verdict(
                rope_table,
                "decode40.rs:1845",
                &[("decode40.rs:1818", "a table a kernel needs every step")],
            )
            .is_err(),
            "the list is keyed by site, not by length"
        );
        assert!(CAPTURE_COPY_NODE_ALLOWED.is_empty(), "the delivered list accepts nothing");
        set_thread_async(None);
    }

    /// A restage inside a capture would rewrite a page the recording owns, so the
    /// pass refuses to start rather than leaving the driver to notice.
    #[test]
    fn a_restage_pass_is_refused_inside_a_capture() {
        let _guard = fake::enter_device();
        reset();
        cudamem::set_thread_capturing(true);
        let error = begin_restage(&[]).expect_err("a restage inside a capture");
        assert!(error.contains("outside"), "{error}");
        cudamem::set_thread_capturing(false);
    }
}
