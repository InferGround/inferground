//! Wall-clock and CPU-clock attribution for one prompt forward.
//!
//! Why this exists: the run path measured the prefill wall time and two of its
//! components (tap writes and checkpoint reads). Everything else was reported as
//! one residual called `ex_io`, so an optimisation could move a number without
//! being able to say which part of the forward it moved. This module brackets
//! every step with a device synchronisation and splits the bracket into named
//! buckets that add up to the measured wall time.
//!
//! The split is an identity, not an estimate. For one step:
//!
//! ```text
//! wall = tap + kernel + h2d + repack + engram + host + read
//! ```
//!
//! * `read` is checkpoint payload I/O, timed where a weight is fetched.
//! * `h2d` is host-to-device upload, timed inside the copy.
//! * `repack` is the MoE expert staging block's thread CPU time (the interleave
//!   and scale-factor packing), with the checkpoint reads nested inside it
//!   subtracted so they are counted once, under `read`.
//! * `engram` is the Engram fetch: once the wall time of the per-forward shard
//!   read (`gather_rows`, 5,367.7 ms on the round's baseline), now the
//!   stream-ordered hand-off of one layer's receive region from the fetch that
//!   the forward issued before layer 0. It stays a class of its own so the two
//!   rounds' reports are comparable and so its CPU and wait halves are not
//!   charged to `host` and `kernel` separately.
//! * `host` is the remaining thread CPU time of the step.
//! * `kernel` is what is left of the wall time after the measured host CPU and
//!   the blocking I/O waits above: the time the host spent blocked on device
//!   work (kernel completion, D2H readbacks, driver waits). It is the device's
//!   exposed share of the critical path.
//! * `tap` is tap file writing, a separate quantity in the manifest because the
//!   prefill comparison excludes it.
//!
//! Thread CPU time is `CLOCK_THREAD_CPUTIME_ID`, so a driver wait is not charged
//! to the host and a host memcpy is not charged to the device. This matters for
//! a port whose host staging is large: wall-clock alone would charge every kernel
//! that runs while the host launches the next one to the host.
//!
//! Off by default. `DS41F_STEP_TIMING=1` enables collection. The default path
//! takes one atomic load per instrumented site, never synchronises the device and
//! writes no buckets, so it runs the same code as before the switch existed.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// The environment switch. Off unless it is exactly `1` or `true`.
pub const ENV: &str = "DS41F_STEP_TIMING";

static ENABLED: OnceLock<bool> = OnceLock::new();

#[cfg(test)]
thread_local! {
    /// Test seam: a switch that applies to the calling thread only, so the
    /// timing test cannot turn collection on under the other tests running in
    /// parallel (the same shape `cudamem::set_thread_mode` uses).
    static TEST_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Pins collection for the calling thread (tests only).
#[cfg(test)]
pub fn set_thread_enabled(value: Option<bool>) {
    TEST_ENABLED.with(|cell| cell.set(value));
}

pub fn enabled() -> bool {
    #[cfg(test)]
    if let Some(value) = TEST_ENABLED.with(|cell| cell.get()) {
        return value;
    }
    *ENABLED.get_or_init(|| {
        matches!(std::env::var(ENV).ok().as_deref(), Some("1") | Some("true"))
    })
}

// ---------------------------------------------------------------------------
// the clocks
// ---------------------------------------------------------------------------

/// The calling thread's consumed CPU time, in nanoseconds.
///
/// Zero when collection is off, so the call sites need no second switch. A
/// failure of the clock is also zero rather than an error: timing is diagnostic
/// and must not fail a forward.
#[cfg(target_os = "linux")]
pub fn cpu_ns() -> u128 {
    if !enabled() {
        return 0;
    }
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
    const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
    extern "C" {
        fn clock_gettime(clockid: i32, tp: *mut Timespec) -> i32;
    }
    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a live out-parameter of the documented layout.
    let code = unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    if code != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 {
        return 0;
    }
    (ts.tv_sec as u128) * 1_000_000_000 + (ts.tv_nsec as u128)
}

/// Non-Linux hosts report zero host CPU; `kernel` then absorbs the host work.
#[cfg(not(target_os = "linux"))]
pub fn cpu_ns() -> u128 {
    0
}

// ---------------------------------------------------------------------------
// the counters the instrumented sites feed
// ---------------------------------------------------------------------------

macro_rules! counter {
    ($name:ident) => {
        static $name: AtomicU64 = AtomicU64::new(0);
    };
}

counter!(READ_WALL_NS);
counter!(READ_CPU_NS);
counter!(H2D_WALL_NS);
counter!(H2D_CPU_NS);
counter!(H2D_BYTES);
counter!(D2H_WALL_NS);
counter!(D2H_CPU_NS);
counter!(D2H_BYTES);
counter!(D2H_CALLS);
counter!(H2D_CALLS);
counter!(REPACK_WALL_NS);
counter!(REPACK_CPU_NS);
counter!(REPACK_READ_CPU_NS);
counter!(TAP_WALL_NS);
counter!(TAP_CPU_NS);
counter!(ENGRAM_WALL_NS);
counter!(ENGRAM_CPU_NS);
counter!(ENGRAM_BYTES);
counter!(ENGRAM_ROWS);
counter!(ENGRAM_CALLS);
counter!(ALLOC_WALL_NS);
counter!(ALLOC_CPU_NS);
counter!(ALLOC_BYTES);
counter!(ALLOC_CALLS);

fn add(counter: &AtomicU64, value: u128) {
    counter.fetch_add(value as u64, Ordering::Relaxed);
}

fn load(counter: &AtomicU64) -> u128 {
    counter.load(Ordering::Relaxed) as u128
}

/// A snapshot of every accumulator. Deltas between two snapshots are what one
/// step is charged.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counters {
    pub read_wall_ns: u128,
    pub read_cpu_ns: u128,
    pub h2d_wall_ns: u128,
    pub h2d_cpu_ns: u128,
    pub h2d_bytes: u128,
    pub d2h_wall_ns: u128,
    pub d2h_cpu_ns: u128,
    pub d2h_bytes: u128,
    pub d2h_calls: u64,
    pub h2d_calls: u64,
    pub repack_wall_ns: u128,
    pub repack_cpu_ns: u128,
    pub repack_read_cpu_ns: u128,
    pub tap_wall_ns: u128,
    pub tap_cpu_ns: u128,
    pub engram_wall_ns: u128,
    pub engram_cpu_ns: u128,
    pub engram_bytes: u128,
    pub engram_rows: u64,
    pub engram_calls: u64,
    /// Device allocation and release calls: wall time, thread CPU time, bytes
    /// requested and calls. The blocked share (`wall - cpu`) is the allocation
    /// wait the kernel class used to carry unnamed.
    pub alloc_wall_ns: u128,
    pub alloc_cpu_ns: u128,
    pub alloc_bytes: u128,
    pub alloc_calls: u64,
}

pub fn counters() -> Counters {
    Counters {
        read_wall_ns: load(&READ_WALL_NS),
        read_cpu_ns: load(&READ_CPU_NS),
        h2d_wall_ns: load(&H2D_WALL_NS),
        h2d_cpu_ns: load(&H2D_CPU_NS),
        h2d_bytes: load(&H2D_BYTES),
        d2h_wall_ns: load(&D2H_WALL_NS),
        d2h_cpu_ns: load(&D2H_CPU_NS),
        d2h_bytes: load(&D2H_BYTES),
        d2h_calls: D2H_CALLS.load(Ordering::Relaxed),
        h2d_calls: H2D_CALLS.load(Ordering::Relaxed),
        repack_wall_ns: load(&REPACK_WALL_NS),
        repack_cpu_ns: load(&REPACK_CPU_NS),
        repack_read_cpu_ns: load(&REPACK_READ_CPU_NS),
        tap_wall_ns: load(&TAP_WALL_NS),
        tap_cpu_ns: load(&TAP_CPU_NS),
        engram_wall_ns: load(&ENGRAM_WALL_NS),
        engram_cpu_ns: load(&ENGRAM_CPU_NS),
        engram_bytes: load(&ENGRAM_BYTES),
        engram_rows: ENGRAM_ROWS.load(Ordering::Relaxed),
        engram_calls: ENGRAM_CALLS.load(Ordering::Relaxed),
        alloc_wall_ns: load(&ALLOC_WALL_NS),
        alloc_cpu_ns: load(&ALLOC_CPU_NS),
        alloc_bytes: load(&ALLOC_BYTES),
        alloc_calls: ALLOC_CALLS.load(Ordering::Relaxed),
    }
}

/// Records one checkpoint payload read: wall and consumed CPU.
pub fn note_read(wall_ns: u128, cpu_ns: u128) {
    if !enabled() {
        return;
    }
    add(&READ_WALL_NS, wall_ns);
    add(&READ_CPU_NS, cpu_ns);
}

/// Records one device allocation or release: wall time, consumed CPU and the
/// requested bytes. The blocked share is `wall_ns - cpu_ns`: `cudaMalloc` and
/// `cudaFree` can wait on the driver, and that wait used to land in `kernel_ns`,
/// the class that is supposed to name device execution.
pub fn note_alloc(wall_ns: u128, cpu_ns: u128, bytes: usize) {
    if !enabled() {
        return;
    }
    add(&ALLOC_WALL_NS, wall_ns);
    add(&ALLOC_CPU_NS, cpu_ns);
    add(&ALLOC_BYTES, bytes as u128);
    ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// Records one host-to-device upload.
pub fn note_h2d(wall_ns: u128, cpu_ns: u128, bytes: usize) {
    if !enabled() {
        return;
    }
    add(&H2D_WALL_NS, wall_ns);
    add(&H2D_CPU_NS, cpu_ns);
    add(&H2D_BYTES, bytes as u128);
    H2D_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// Records one device-to-host readback.
pub fn note_d2h(wall_ns: u128, cpu_ns: u128, bytes: usize) {
    if !enabled() {
        return;
    }
    add(&D2H_WALL_NS, wall_ns);
    add(&D2H_CPU_NS, cpu_ns);
    add(&D2H_BYTES, bytes as u128);
    D2H_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// The per-site read-back switch.
///
/// The read-back loop is a handful of call sites and the class split alone
/// cannot say which of them the wall time is in. This switch adds one
/// thread-local row per call site; it is separate from `DS41F_STEP_TIMING`
/// because the row is bookkeeping the timed step should not pay for unless the
/// question being asked is "which site".
pub const ENV_SITES: &str = "DS41F_STEP_TIMING_SITES";

static SITES_ENABLED: OnceLock<bool> = OnceLock::new();

#[cfg(test)]
thread_local! {
    /// Test seam for the per-site table, the same shape as `TEST_ENABLED`.
    static TEST_SITES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Pins the per-site table for the calling thread (tests only).
#[cfg(test)]
pub fn set_thread_sites(value: Option<bool>) {
    TEST_SITES.with(|cell| cell.set(value));
}

pub fn sites_enabled() -> bool {
    #[cfg(test)]
    if let Some(value) = TEST_SITES.with(|cell| cell.get()) {
        return value;
    }
    *SITES_ENABLED.get_or_init(|| {
        matches!(std::env::var(ENV_SITES).ok().as_deref(), Some("1") | Some("true"))
    })
}

/// One call site's device-to-host totals.
#[derive(Clone, Debug)]
pub struct D2hSite {
    pub at: &'static str,
    pub calls: u64,
    pub wall_ns: u128,
    pub cpu_ns: u128,
    pub bytes: u128,
}

thread_local! {
    static D2H_SITES: std::cell::RefCell<Vec<(D2hSite, &'static str, u32)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Records one device-to-host readback against its source location.
///
/// `at` is the caller's location, threaded through the buffer methods with
/// `#[track_caller]`, so a row names the line that asked for the bytes rather
/// than the line that copied them.
pub fn note_d2h_site(at: &'static core::panic::Location<'static>, wall_ns: u128, cpu_ns: u128, bytes: usize) {
    if !sites_enabled() {
        return;
    }
    D2H_SITES.with(|sites| {
        let mut sites = sites.borrow_mut();
        if let Some(row) = sites
            .iter_mut()
            .find(|(_, file, line)| *file == at.file() && *line == at.line())
        {
            row.0.calls += 1;
            row.0.wall_ns += wall_ns;
            row.0.cpu_ns += cpu_ns;
            row.0.bytes += bytes as u128;
            return;
        }
        sites.push((
            D2hSite { at: "", calls: 1, wall_ns, cpu_ns, bytes: bytes as u128 },
            at.file(),
            at.line(),
        ));
    });
}

/// Takes this thread's per-site rows, leaving the table empty.
pub fn take_d2h_sites() -> Vec<D2hSite> {
    if !sites_enabled() {
        return Vec::new();
    }
    D2H_SITES.with(|sites| {
        std::mem::take(&mut *sites.borrow_mut())
            .into_iter()
            .map(|(mut row, file, line)| {
                row.at = leak_label(file, line);
                row
            })
            .collect()
    })
}

/// A `file:line` label that lives as long as the process.
///
/// One string per call site per collection, not per call: the table is taken
/// once per step and the same site repeats, so the leak is bounded by the number
/// of distinct sites.
fn leak_label(file: &'static str, line: u32) -> &'static str {
    Box::leak(format!("{file}:{line}").into_boxed_str())
}

/// Records one tap file write.
pub fn note_tap(wall_ns: u128, cpu_ns: u128) {
    if !enabled() {
        return;
    }
    add(&TAP_WALL_NS, wall_ns);
    add(&TAP_CPU_NS, cpu_ns);
}

/// The MoE expert staging bracket: wall time, thread CPU time, and the CPU time
/// of any checkpoint read nested inside it.
pub struct Repack {
    started: Instant,
    cpu0: u128,
    read_cpu0: u128,
}

impl Repack {
    /// Starts the bracket, or returns `None` when collection is off.
    pub fn start() -> Option<Self> {
        if !enabled() {
            return None;
        }
        Some(Self {
            started: Instant::now(),
            cpu0: cpu_ns(),
            read_cpu0: load(&READ_CPU_NS),
        })
    }
}

impl Drop for Repack {
    fn drop(&mut self) {
        let wall = self.started.elapsed().as_nanos();
        let cpu = cpu_ns().saturating_sub(self.cpu0);
        let read_cpu = load(&READ_CPU_NS).saturating_sub(self.read_cpu0);
        add(&REPACK_WALL_NS, wall);
        add(&REPACK_CPU_NS, cpu);
        add(&REPACK_READ_CPU_NS, read_cpu);
    }
}

/// The Engram fetch bracket: the row set that `e2_engram_fetch` reads from the
/// resident table, and the hand-off of this layer's receive region.
///
/// Before the resident table this bracket covered `gather_rows`, from the shard
/// open through the last positioned read; that is the class the round's first
/// measurement put at 5,367.7 ms. The fetch itself is now issued once before
/// layer 0 (the reference's structure), so the wall this bracket measures is the
/// stream-ordered hand-off, and the class's row and byte counts stay the same so
/// the two reports are comparable. `Drop` files the bracket, which carries the
/// measurement through an early `?` return.
pub struct EngramGather {
    started: Instant,
    cpu0: u128,
    rows: u64,
    bytes: u64,
}

impl EngramGather {
    /// Starts the bracket, or returns `None` when collection is off.
    pub fn start() -> Option<Self> {
        if !enabled() {
            return None;
        }
        Some(Self { started: Instant::now(), cpu0: cpu_ns(), rows: 0, bytes: 0 })
    }

    /// Counts one row read and its payload bytes.
    pub fn row(&mut self, bytes: usize) {
        self.rows += 1;
        self.bytes += bytes as u64;
    }
}

impl Drop for EngramGather {
    fn drop(&mut self) {
        let wall = self.started.elapsed().as_nanos();
        let cpu = cpu_ns().saturating_sub(self.cpu0);
        add(&ENGRAM_WALL_NS, wall);
        add(&ENGRAM_CPU_NS, cpu);
        add(&ENGRAM_BYTES, self.bytes as u128);
        ENGRAM_ROWS.fetch_add(self.rows, Ordering::Relaxed);
        ENGRAM_CALLS.fetch_add(1, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// per-step brackets
// ---------------------------------------------------------------------------

/// One step's measured record. The classes add up to `wall_ns`.
#[derive(Clone, Debug, Default)]
pub struct StepSample {
    pub layer: usize,
    pub step: &'static str,
    pub wall_ns: u128,
    pub cpu_ns: u128,
    pub read_ns: u128,
    pub h2d_ns: u128,
    pub repack_ns: u128,
    /// The Engram fetch: the wall time of this layer's hand-off from the
    /// forward's one resident-table fetch. Its CPU and wait halves are removed
    /// from `host_ns` and `kernel_ns`, so this class is additive.
    pub engram_ns: u128,
    /// The CPU share of `engram_ns`, which `host_ns` would otherwise carry.
    /// Informational: already inside `engram_ns`, so do not add it again.
    pub engram_cpu_ns: u128,
    pub engram_rows: u64,
    pub engram_bytes: u128,
    pub engram_calls: u64,
    pub kernel_ns: u128,
    pub host_ns: u128,
    pub tap_ns: u128,
    /// Time inside the closing device synchronisation (a subset of `kernel_ns`).
    pub sync_ns: u128,
    /// Device-to-host readback wall time (informational; it is split between
    /// `kernel_ns` and `host_ns` and must not be added to them).
    pub d2h_ns: u128,
    /// The CPU share of those readbacks: the marshalling half, which `host_ns`
    /// carries. Also informational and also already inside a class.
    pub d2h_cpu_ns: u128,
    pub d2h_calls: u64,
    pub h2d_bytes: u128,
    pub d2h_bytes: u128,
    /// Device allocation and release calls inside the step.
    pub alloc_ns: u128,
    pub alloc_cpu_ns: u128,
    pub alloc_wait_ns: u128,
    pub alloc_calls: u64,
    pub alloc_bytes: u128,
    /// The kernel class after the closing synchronisation and the allocation wait
    /// are named: `kernel_ns - sync_ns - alloc_wait_ns`. `kernel_ns` stays the
    /// total so the four-class identity is unchanged; this is its residual.
    pub kernel_residual_ns: u128,
}

thread_local! {
    static SAMPLES: std::cell::RefCell<Vec<StepSample>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Drops records from an earlier walk on this thread (benchmark passes reuse the
/// process, and a mixed set would describe no single forward).
pub fn clear_samples() {
    if !enabled() {
        return;
    }
    SAMPLES.with(|samples| samples.borrow_mut().clear());
}

/// Takes this thread's records, leaving the accumulator empty.
pub fn take_samples() -> Vec<StepSample> {
    if !enabled() {
        return Vec::new();
    }
    SAMPLES.with(|samples| std::mem::take(&mut *samples.borrow_mut()))
}

/// Brackets one step with a device synchronisation.
///
/// The drop performs the closing synchronisation and files the record, so an
/// early `break` or a `?` that abandons the step still leaves a record whose
/// buckets cover the time it occupied. Nothing is written when the switch is off.
pub struct StepBracket {
    layer: usize,
    step: &'static str,
    started: Instant,
    cpu0: u128,
    c0: Counters,
}

impl StepBracket {
    pub fn start(layer: usize, step: &'static str) -> Option<Self> {
        if !enabled() {
            return None;
        }
        // Drain whatever the previous step left on the device before the clock
        // starts, so no part of one step is charged to the next. Suspended from
        // the D1 gate: this bracket boundary is outside the forward region the
        // gate describes (syncgate::suspend documents the exemption).
        let _ = crate::syncgate::suspend(|| crate::cudamem::device_sync());
        // The allocation census files a step's requests against this boundary:
        // its lifetime histogram counts how many step brackets a block survived,
        // and its fingerprint says whether the step saw the same addresses as the
        // same step in the previous layer. A no-op unless DS41F_ALLOC_CENSUS=1.
        crate::allocpool::step_begin(layer, step);
        Some(Self {
            layer,
            step,
            started: Instant::now(),
            cpu0: cpu_ns(),
            c0: counters(),
        })
    }
}

impl Drop for StepBracket {
    fn drop(&mut self) {
        let cpu = cpu_ns().saturating_sub(self.cpu0);
        let c1 = counters();
        let before_sync = self.started.elapsed().as_nanos();
        // The closing boundary is the same kind of site as the opening one: it
        // joins the step before the sample is filed, outside the forward region
        // the D1 gate describes.
        let _ = crate::syncgate::suspend(|| crate::cudamem::device_sync());
        crate::allocpool::step_end();
        let wall = self.started.elapsed().as_nanos();
        let sample = derive(self.layer, self.step, wall, before_sync, cpu, self.c0, c1);
        SAMPLES.with(|samples| samples.borrow_mut().push(sample));
    }
}

/// Turns two counter snapshots and the two clocks into one record.
///
/// Pure, so the arithmetic that makes the classes sum to the wall time is
/// testable without a device.
pub fn derive(
    layer: usize,
    step: &'static str,
    wall_ns: u128,
    before_sync_ns: u128,
    cpu_ns: u128,
    c0: Counters,
    c1: Counters,
) -> StepSample {
    let tap_ns = c1.tap_wall_ns.saturating_sub(c0.tap_wall_ns);
    let tap_cpu = c1.tap_cpu_ns.saturating_sub(c0.tap_cpu_ns);
    let read_ns = c1.read_wall_ns.saturating_sub(c0.read_wall_ns);
    let read_cpu = c1.read_cpu_ns.saturating_sub(c0.read_cpu_ns);
    let h2d_ns = c1.h2d_wall_ns.saturating_sub(c0.h2d_wall_ns);
    let h2d_cpu = c1.h2d_cpu_ns.saturating_sub(c0.h2d_cpu_ns);
    let d2h_ns = c1.d2h_wall_ns.saturating_sub(c0.d2h_wall_ns);
    let d2h_cpu_ns = c1.d2h_cpu_ns.saturating_sub(c0.d2h_cpu_ns);
    let d2h_calls = c1.d2h_calls.saturating_sub(c0.d2h_calls);
    let repack_cpu = c1.repack_cpu_ns.saturating_sub(c0.repack_cpu_ns);
    let repack_read_cpu = c1
        .repack_read_cpu_ns
        .saturating_sub(c0.repack_read_cpu_ns);
    let h2d_bytes = c1.h2d_bytes.saturating_sub(c0.h2d_bytes);
    let d2h_bytes = c1.d2h_bytes.saturating_sub(c0.d2h_bytes);
    let engram_ns = c1.engram_wall_ns.saturating_sub(c0.engram_wall_ns);
    let engram_cpu = c1.engram_cpu_ns.saturating_sub(c0.engram_cpu_ns);
    let engram_rows = c1.engram_rows.saturating_sub(c0.engram_rows);
    let engram_bytes = c1.engram_bytes.saturating_sub(c0.engram_bytes);
    let engram_calls = c1.engram_calls.saturating_sub(c0.engram_calls);
    let alloc_ns = c1.alloc_wall_ns.saturating_sub(c0.alloc_wall_ns);
    let alloc_cpu = c1.alloc_cpu_ns.saturating_sub(c0.alloc_cpu_ns);
    let alloc_calls = c1.alloc_calls.saturating_sub(c0.alloc_calls);
    let alloc_bytes = c1.alloc_bytes.saturating_sub(c0.alloc_bytes);

    // Tap writing is measured separately in the manifest, so it leaves the
    // bracket before the classes are split.
    let wall_net = wall_ns.saturating_sub(tap_ns);
    let cpu_net = cpu_ns.saturating_sub(tap_cpu);
    let blocked = wall_net.saturating_sub(cpu_net);
    let read_wait = read_ns.saturating_sub(read_cpu);
    let h2d_wait = h2d_ns.saturating_sub(h2d_cpu);
    // The Engram seek is both a CPU consumer and a file-wait producer. Its CPU
    // share would otherwise be charged to `host` and its wait to `kernel`, so
    // both are removed before the class is added back as `engram_ns`.
    let engram_wait = engram_ns.saturating_sub(engram_cpu);
    let kernel_ns = blocked
        .saturating_sub(read_wait)
        .saturating_sub(h2d_wait)
        .saturating_sub(engram_wait);
    let repack_ns = repack_cpu.saturating_sub(repack_read_cpu);
    let host_ns = cpu_net
        .saturating_sub(repack_cpu)
        .saturating_sub(read_cpu.saturating_sub(repack_read_cpu))
        .saturating_sub(h2d_cpu)
        .saturating_sub(engram_cpu);
    // Allocation wait is the blocked share of the driver's own malloc/free calls.
    // It is a subset of `blocked` and therefore of `kernel_ns`; naming it here
    // splits the kernel class into sync + allocwait + residual without changing
    // the four-class identity.
    let alloc_wait = alloc_ns.saturating_sub(alloc_cpu);
    let sync_ns = wall_ns.saturating_sub(before_sync_ns);
    let kernel_residual_ns = kernel_ns
        .saturating_sub(sync_ns)
        .saturating_sub(alloc_wait);

    StepSample {
        layer,
        step,
        wall_ns,
        cpu_ns,
        read_ns,
        h2d_ns,
        repack_ns,
        engram_ns,
        engram_cpu_ns: engram_cpu,
        engram_rows,
        engram_bytes,
        engram_calls,
        kernel_ns,
        host_ns,
        tap_ns,
        sync_ns,
        d2h_ns,
        d2h_cpu_ns,
        d2h_calls,
        h2d_bytes,
        d2h_bytes,
        alloc_ns,
        alloc_cpu_ns: alloc_cpu,
        alloc_wait_ns: alloc_wait,
        alloc_calls,
        alloc_bytes,
        kernel_residual_ns,
    }
}

/// One step name's samples folded together: the whole set, not the `TOP_STEPS`
/// truncation. Every field is a sum of an existing per-sample field, so the
/// fold adds no clock.
#[derive(Clone, Debug, Default)]
pub struct ByStep {
    pub step: &'static str,
    pub count: usize,
    pub wall_ns: u128,
    pub host_ns: u128,
    /// CPU share of the readbacks. Informational: already inside `host_ns`.
    pub d2h_cpu_ns: u128,
    pub tap_ns: u128,
}

/// The classes summed over a forward, plus the top steps by wall time.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub steps: usize,
    pub wall_ns: u128,
    pub kernel_ns: u128,
    pub h2d_ns: u128,
    pub repack_ns: u128,
    pub engram_ns: u128,
    pub engram_cpu_ns: u128,
    pub engram_rows: u64,
    pub engram_bytes: u128,
    pub engram_calls: u64,
    pub host_ns: u128,
    pub read_ns: u128,
    pub tap_ns: u128,
    pub d2h_ns: u128,
    pub d2h_cpu_ns: u128,
    pub d2h_calls: u64,
    pub sync_ns: u128,
    pub h2d_bytes: u128,
    pub d2h_bytes: u128,
    pub alloc_ns: u128,
    pub alloc_cpu_ns: u128,
    pub alloc_wait_ns: u128,
    pub alloc_calls: u64,
    pub alloc_bytes: u128,
    pub kernel_residual_ns: u128,
    /// Every sample folded by step name, before `top` truncates the table.
    pub by_step: Vec<ByStep>,
    pub top: Vec<StepSample>,
}

/// How many step rows the manifest carries for the reader who wants to know
/// which step to look at next.
pub const TOP_STEPS: usize = 12;

pub fn summarize(mut samples: Vec<StepSample>) -> Report {
    let mut report = Report::default();
    report.steps = samples.len();
    for sample in &samples {
        report.wall_ns += sample.wall_ns;
        report.kernel_ns += sample.kernel_ns;
        report.h2d_ns += sample.h2d_ns;
        report.repack_ns += sample.repack_ns;
        report.engram_ns += sample.engram_ns;
        report.engram_cpu_ns += sample.engram_cpu_ns;
        report.engram_rows += sample.engram_rows;
        report.engram_bytes += sample.engram_bytes;
        report.engram_calls += sample.engram_calls;
        report.host_ns += sample.host_ns;
        report.read_ns += sample.read_ns;
        report.tap_ns += sample.tap_ns;
        report.d2h_ns += sample.d2h_ns;
        report.d2h_cpu_ns += sample.d2h_cpu_ns;
        report.d2h_calls += sample.d2h_calls;
        report.sync_ns += sample.sync_ns;
        report.h2d_bytes += sample.h2d_bytes;
        report.d2h_bytes += sample.d2h_bytes;
        report.alloc_ns += sample.alloc_ns;
        report.alloc_cpu_ns += sample.alloc_cpu_ns;
        report.alloc_wait_ns += sample.alloc_wait_ns;
        report.alloc_calls += sample.alloc_calls;
        report.alloc_bytes += sample.alloc_bytes;
        report.kernel_residual_ns += sample.kernel_residual_ns;
    }
    // Fold every sample by step name before the truncation below, so the host
    // time the top table cannot show still reaches the manifest.
    let mut folded: std::collections::BTreeMap<&'static str, ByStep> =
        std::collections::BTreeMap::new();
    for sample in &samples {
        let row = folded.entry(sample.step).or_default();
        row.step = sample.step;
        row.count += 1;
        row.wall_ns += sample.wall_ns;
        row.host_ns += sample.host_ns;
        row.d2h_cpu_ns += sample.d2h_cpu_ns;
        row.tap_ns += sample.tap_ns;
    }
    let mut by_step: Vec<ByStep> = folded.into_values().collect();
    by_step.sort_by(|a, b| b.wall_ns.cmp(&a.wall_ns).then(a.step.cmp(b.step)));
    report.by_step = by_step;
    samples.sort_by(|a, b| b.wall_ns.cmp(&a.wall_ns));
    samples.truncate(TOP_STEPS);
    report.top = samples;
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    // The counters are process-wide statics; each test thread sees the same
    // values, so the test drives the pure `derive` with explicit snapshots
    // instead of adding to the statics.
    fn snapshot(values: &[(&str, u128)]) -> Counters {
        let mut c = Counters::default();
        for (key, value) in values {
            match *key {
                "read_wall" => c.read_wall_ns = *value,
                "read_cpu" => c.read_cpu_ns = *value,
                "h2d_wall" => c.h2d_wall_ns = *value,
                "h2d_cpu" => c.h2d_cpu_ns = *value,
                "h2d_bytes" => c.h2d_bytes = *value,
                "d2h_wall" => c.d2h_wall_ns = *value,
                "d2h_cpu" => c.d2h_cpu_ns = *value,
                "d2h_calls" => c.d2h_calls = *value as u64,
                "repack_wall" => c.repack_wall_ns = *value,
                "repack_cpu" => c.repack_cpu_ns = *value,
                "repack_read_cpu" => c.repack_read_cpu_ns = *value,
                "tap_wall" => c.tap_wall_ns = *value,
                "tap_cpu" => c.tap_cpu_ns = *value,
                "engram_wall" => c.engram_wall_ns = *value,
                "engram_cpu" => c.engram_cpu_ns = *value,
                "engram_bytes" => c.engram_bytes = *value,
                "engram_rows" => c.engram_rows = *value as u64,
                "engram_calls" => c.engram_calls = *value as u64,
                "alloc_wall" => c.alloc_wall_ns = *value,
                "alloc_cpu" => c.alloc_cpu_ns = *value,
                "alloc_bytes" => c.alloc_bytes = *value,
                "alloc_calls" => c.alloc_calls = *value as u64,
                other => panic!("unknown counter {other}"),
            }
        }
        c
    }

    /// The classes are an identity: with one step's clocks and counters, the
    /// classes plus tap plus read equal the measured wall time. This is the
    /// property the manifest's sum check reports, tested without a device.
    #[test]
    fn the_four_classes_sum_to_the_step_wall() {
        let before = vec![
            ("read_wall", 10),
            ("read_cpu", 4),
            ("h2d_wall", 60),
            ("h2d_cpu", 2),
            ("h2d_bytes", 1000),
            ("repack_wall", 200),
            ("repack_cpu", 180),
            ("repack_read_cpu", 20),
            ("tap_wall", 30),
            ("tap_cpu", 6),
        ];
        let after = vec![
            ("read_wall", 110),
            ("read_cpu", 44),
            ("h2d_wall", 160),
            ("h2d_cpu", 4),
            ("h2d_bytes", 9000),
            ("repack_wall", 500),
            ("repack_cpu", 380),
            ("repack_read_cpu", 60),
            ("tap_wall", 80),
            ("tap_cpu", 10),
        ];
        let c0 = snapshot(&before);
        let c1 = snapshot(&after);
        // Step: wall 1000 ns, of which tap writing is 50 ns and the host thread
        // consumed 240 ns of CPU.
        let sample = derive(7, "s18_moe", 1000, 970, 240, c0, c1);
        let read_ns = 100;
        let tap_ns = 50;
        let sum = sample.kernel_ns
            + sample.h2d_ns
            + sample.repack_ns
            + sample.engram_ns
            + sample.host_ns;
        assert_eq!(sum + read_ns + tap_ns, 1000, "classes must partition the wall");
        // Repack is 200 ns of CPU with the 40 ns of nested checkpoint reads
        // subtracted; those stay under read.
        assert_eq!(sample.repack_ns, 160, "repack CPU net of nested reads");
        // Host CPU excludes every measured CPU class: 236 ns net of tap CPU,
        // minus 200 repack, minus the 0 read CPU outside repack, minus 2 H2D.
        assert_eq!(sample.host_ns, 34, "host CPU remainder");
        // The identities inside the derivation, spelled out for a reader.
        assert_eq!(sample.tap_ns, tap_ns);
        assert_eq!(sample.read_ns, read_ns);
        assert_eq!(sample.h2d_ns, 100);
        assert_eq!(sample.kernel_ns, 556);
        assert_eq!(sample.sync_ns, 30);
        // No Engram gather in this step: the seventh class is a measured zero,
        // and the older six-class arithmetic is unchanged.
        assert_eq!(sample.engram_ns, 0);
        assert_eq!(sample.engram_calls, 0);
    }

    /// The Engram seek is carved out of the two classes it used to hide in:
    /// its CPU share leaves `host`, its file-wait share leaves `kernel`, and the
    /// seven terms still sum to the wall. The test drives the same counters twice,
    /// once without the gather, so the deltas are the carve-out and not a
    /// re-derivation of the whole sample.
    #[test]
    fn the_engram_class_is_carved_out_of_host_and_kernel() {
        let before = vec![
            ("read_wall", 10),
            ("read_cpu", 4),
            ("h2d_wall", 60),
            ("h2d_cpu", 2),
            ("h2d_bytes", 1000),
            ("repack_wall", 200),
            ("repack_cpu", 180),
            ("repack_read_cpu", 20),
            ("tap_wall", 30),
            ("tap_cpu", 6),
        ];
        let base_after = vec![
            ("read_wall", 110),
            ("read_cpu", 44),
            ("h2d_wall", 160),
            ("h2d_cpu", 4),
            ("h2d_bytes", 9000),
            ("repack_wall", 500),
            ("repack_cpu", 380),
            ("repack_read_cpu", 60),
            ("tap_wall", 80),
            ("tap_cpu", 10),
        ];
        let c0 = snapshot(&before);
        let without = derive(7, "e2_engram_fetch", 1000, 970, 240, c0, snapshot(&base_after));
        // The same step with a 60 ns gather, 25 ns of it thread CPU and 35 ns
        // blocked in the file read; 3 rows of 264 B each.
        let mut after = base_after.clone();
        after.extend([
            ("engram_wall", 60),
            ("engram_cpu", 25),
            ("engram_bytes", 792),
            ("engram_rows", 3),
            ("engram_calls", 1),
        ]);
        let with = derive(7, "e2_engram_fetch", 1000, 970, 240, c0, snapshot(&after));
        assert_eq!(with.engram_ns, 60);
        assert_eq!(with.engram_cpu_ns, 25);
        assert_eq!(with.engram_rows, 3);
        assert_eq!(with.engram_bytes, 792);
        assert_eq!(with.engram_calls, 1);
        // The 35 ns file wait leaves kernel; the 25 ns of syscall CPU leaves host.
        assert_eq!(without.kernel_ns - with.kernel_ns, 35);
        assert_eq!(without.host_ns - with.host_ns, 25);
        let sum = with.kernel_ns
            + with.h2d_ns
            + with.repack_ns
            + with.engram_ns
            + with.host_ns;
        assert_eq!(sum + with.read_ns + with.tap_ns, 1000, "seven terms must partition the wall");
        let four_without =
            without.kernel_ns + without.host_ns + without.h2d_ns + without.repack_ns;
        let four_with = with.kernel_ns + with.host_ns + with.h2d_ns + with.repack_ns;
        assert_eq!(four_without - four_with, 60, "the four old classes lose the gather");
        assert_eq!(four_with + with.engram_ns, four_without, "the gather is moved, not added");
    }

    /// The allocation wait names a subset of the kernel class without changing the
    /// four-class identity: `kernel = sync + allocwait + residual`. The same step is
    /// derived twice, once without an allocation and once with a 60 ns allocation
    /// whose 25 ns is thread CPU, so the 35 ns blocked share is the delta.
    #[test]
    fn the_allocation_wait_splits_the_kernel_class_without_moving_it() {
        let before = vec![
            ("read_wall", 10),
            ("read_cpu", 4),
            ("h2d_wall", 60),
            ("h2d_cpu", 2),
            ("h2d_bytes", 1000),
            ("repack_wall", 200),
            ("repack_cpu", 180),
            ("repack_read_cpu", 20),
            ("tap_wall", 30),
            ("tap_cpu", 6),
        ];
        let base_after = vec![
            ("read_wall", 110),
            ("read_cpu", 44),
            ("h2d_wall", 160),
            ("h2d_cpu", 4),
            ("h2d_bytes", 9000),
            ("repack_wall", 500),
            ("repack_cpu", 380),
            ("repack_read_cpu", 60),
            ("tap_wall", 80),
            ("tap_cpu", 10),
        ];
        let c0 = snapshot(&before);
        let without = derive(7, "s18_moe", 1000, 970, 240, c0, snapshot(&base_after));
        let mut after = base_after.clone();
        after.extend([
            ("alloc_wall", 60),
            ("alloc_cpu", 25),
            ("alloc_bytes", 4096),
            ("alloc_calls", 2),
        ]);
        let with = derive(7, "s18_moe", 1000, 970, 240, c0, snapshot(&after));
        assert_eq!(with.alloc_ns, 60);
        assert_eq!(with.alloc_cpu_ns, 25);
        assert_eq!(with.alloc_wait_ns, 35);
        assert_eq!(with.alloc_calls, 2);
        assert_eq!(with.alloc_bytes, 4096);
        // The kernel class is the total, unchanged: the split is a decomposition,
        // not a second subtraction. Its residual loses exactly the allocation wait.
        assert_eq!(with.kernel_ns, without.kernel_ns);
        assert_eq!(without.kernel_residual_ns - with.kernel_residual_ns, 35);
        assert_eq!(
            with.kernel_ns,
            with.sync_ns + with.alloc_wait_ns + with.kernel_residual_ns,
            "kernel = sync + allocwait + residual"
        );
        // The four classes still partition the wall exactly.
        let sum = with.kernel_ns + with.h2d_ns + with.repack_ns + with.engram_ns + with.host_ns;
        assert_eq!(sum + with.read_ns + with.tap_ns, 1000);
    }

    /// The bracket accumulates one row at a time and files one gather on drop.
    /// The counters are process-wide, so the test asserts deltas; it is the only
    /// test that starts an `EngramGather`.
    #[test]
    fn the_engram_bracket_records_rows_bytes_and_calls() {
        set_thread_enabled(Some(true));
        let c0 = counters();
        {
            let mut gather = EngramGather::start().expect("collection is on");
            gather.row(256);
            gather.row(8);
        }
        let c1 = counters();
        assert_eq!(c1.engram_rows - c0.engram_rows, 2);
        assert_eq!(c1.engram_bytes - c0.engram_bytes, 264);
        assert_eq!(c1.engram_calls - c0.engram_calls, 1);
        assert!(c1.engram_wall_ns >= c0.engram_wall_ns);
        assert!(c1.engram_cpu_ns >= c0.engram_cpu_ns);
        set_thread_enabled(None);
    }

    /// The per-site table keys on the caller's location, accumulates, and clears
    /// when taken. This is the table the read-back inventory is built from, so it
    /// is tested without a device.
    #[test]
    fn the_site_table_is_keyed_per_location_and_clears() {
        set_thread_sites(Some(true));
        let _ = take_d2h_sites();
        // One call site, so a table keyed by line must keep one row and
        // accumulate the calls made through it.
        fn readback(wall_ns: u128, cpu_ns: u128, bytes: usize) {
            note_d2h_site(core::panic::Location::caller(), wall_ns, cpu_ns, bytes);
        }
        for (wall, cpu, bytes) in [(100u128, 10u128, 8usize), (200, 20, 16)] {
            readback(wall, cpu, bytes);
        }
        let rows = take_d2h_sites();
        assert_eq!(rows.len(), 1, "one line is one row");
        assert_eq!(rows[0].calls, 2);
        assert_eq!(rows[0].wall_ns, 300);
        assert_eq!(rows[0].cpu_ns, 30);
        assert_eq!(rows[0].bytes, 24);
        assert!(take_d2h_sites().is_empty(), "taking clears the table");
        set_thread_sites(None);
    }

    /// A disabled bracket writes nothing and the summarize of nothing is empty.
    #[test]
    fn the_default_path_writes_no_records() {
        set_thread_enabled(Some(false));
        {
            let _bracket = StepBracket::start(0, "s3_attn_norm");
            assert!(_bracket.is_none(), "collection is off, so there is no bracket");
            let _repack = Repack::start();
            assert!(_repack.is_none(), "collection is off, so there is no repack bracket");
            let _engram = EngramGather::start();
            assert!(_engram.is_none(), "collection is off, so there is no Engram bracket");
        }
        assert!(take_samples().is_empty());
        set_thread_enabled(None);
    }

    /// A bracket that runs real host work records one sample whose wall covers
    /// that work, and the next bracket starts from a fresh baseline.
    #[test]
    fn a_bracket_records_the_step_it_encloses() {
        set_thread_enabled(Some(true));
        clear_samples();
        {
            let _bracket = StepBracket::start(2, "s18_moe");
            std::thread::sleep(std::time::Duration::from_millis(3));
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
        {
            let _bracket = StepBracket::start(2, "s19_tail_post_mix");
        }
        let samples = take_samples();
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].step, "s18_moe");
        assert!(samples[0].wall_ns >= 3_000_000, "wall {} ns", samples[0].wall_ns);
        assert!(samples[1].wall_ns < samples[0].wall_ns, "baseline must reset");
        set_thread_enabled(None);
    }
}
