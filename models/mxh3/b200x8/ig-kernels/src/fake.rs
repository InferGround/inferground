//! Fake device for CPU rehearsals (the A2 job's first run stopped at an exact-size upload that
//! the dry run never reached, because the no-backend `Ops` refused before any device path started).
//!
//! Only a build WITHOUT the CUDA backend (`ig_no_cuda`) can turn it on, and only by an explicit [`enable`] call
//! (a gate's `--dry-device`), so a real build never fakes anything. When it is on:
//! - `Ops::open` / `alloc` hand out fake, 256-byte aligned addresses from a registry (nothing is allocated);
//! - `Ops::upload` / `download` apply the real backend's exact byte-count check, then require the range to lie
//!   inside ONE live allocation (a stale or overrunning view fails here); a download fills zeros;
//! - glue kernel calls (`sgl::call`) are counted and return Ok without running anything (their arguments are not
//!   inspected: values and in-kernel ranges are the GPU gate's business);
//! - the NCCL collectives used on raw pointers check their send / receive ranges like an upload.
//!
//! Values are meaningless in this mode; what it proves is that every host-side size, view and buffer choice on a
//! device path holds together end to end.
//! English-only code.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

static ON: AtomicBool = AtomicBool::new(false);
static UPLOADS: AtomicU64 = AtomicU64::new(0);
static DOWNLOADS: AtomicU64 = AtomicU64::new(0);
static LAUNCHES: AtomicU64 = AtomicU64::new(0);
static COLLECTIVES: AtomicU64 = AtomicU64::new(0);

struct Registry {
    next: usize,
    /// (base, bytes) of every live allocation, in allocation order.
    live: Vec<(usize, usize)>,
    allocs: u64,
    bad_frees: u64,
    live_bytes: usize,
    peak_bytes: usize,
}

static REG: Mutex<Registry> = Mutex::new(Registry {
    next: 0x1000_0000_0000,
    live: Vec::new(),
    allocs: 0,
    bad_frees: 0,
    live_bytes: 0,
    peak_bytes: 0,
});

const ALIGN: usize = 256;

/// Whether this build can fake a device at all (no CUDA backend compiled).
pub const AVAILABLE: bool = cfg!(ig_no_cuda);

/// Turn the fake device on for this process. Refused in a build with the CUDA backend.
pub fn enable() -> Result<(), String> {
    if !AVAILABLE {
        return Err("fake device: this build has the CUDA backend; the fake device is for no-CUDA rehearsals only"
            .to_string());
    }
    ON.store(true, Ordering::SeqCst);
    Ok(())
}

/// True only in a no-CUDA build after [`enable`].
pub fn enabled() -> bool {
    AVAILABLE && ON.load(Ordering::SeqCst)
}

/// A fresh fake allocation of `bytes` (a zero-byte request still gets a distinct address).
pub fn alloc(bytes: usize) -> *mut c_void {
    let mut r = REG.lock().unwrap();
    let base = r.next;
    // a 256-byte guard after every allocation, so an overrun never lands inside the next one
    r.next = base + bytes.max(1).div_ceil(ALIGN) * ALIGN + ALIGN;
    r.live.push((base, bytes));
    r.allocs += 1;
    r.live_bytes += bytes;
    r.peak_bytes = r.peak_bytes.max(r.live_bytes);
    base as *mut c_void
}

/// Release a fake allocation; an unknown address is counted (reported by [`stats`]), never fatal.
pub fn free(ptr: *mut c_void) {
    let mut r = REG.lock().unwrap();
    let p = ptr as usize;
    if let Some(i) = r.live.iter().position(|&(b, _)| b == p) {
        let (_, n) = r.live.swap_remove(i);
        r.live_bytes -= n;
    } else {
        r.bad_frees += 1;
    }
}

/// The real async collectives' argument check (h3-a2a-glue.cpp: null pointers or `count <= 0` are refused with
/// "<name>: bad arguments"), applied before the fake range checks (FAKE-SKIP-CHECKS A46 / B04).
pub fn check_collective_args(name: &str, send: *const c_void, recv: *const c_void, count: usize) -> Result<(), String> {
    if send.is_null() || recv.is_null() || count == 0 {
        return Err(format!("{name}: bad arguments"));
    }
    Ok(())
}

/// `[ptr, ptr + bytes)` must lie inside one live allocation.
pub fn check(ptr: *const c_void, bytes: usize, what: &str) -> Result<(), String> {
    let p = ptr as usize;
    let r = REG.lock().unwrap();
    let hit = r.live.iter().find(|&&(b, n)| p >= b && p < b + n.max(1));
    match hit {
        Some(&(b, n)) if p + bytes <= b + n => Ok(()),
        Some(&(b, n)) => Err(format!(
            "fake device: {what} range {p:#x}+{bytes} overruns its allocation {b:#x}+{n} by {} bytes",
            p + bytes - (b + n)
        )),
        None => Err(format!("fake device: {what} range {p:#x}+{bytes} is outside every live allocation")),
    }
}

pub(crate) fn count_upload() {
    UPLOADS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn count_download() {
    DOWNLOADS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn count_launch() {
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn count_collective() {
    COLLECTIVES.fetch_add(1, Ordering::Relaxed);
}

/// Bytes held by live fake allocations.
pub fn live_bytes() -> usize {
    REG.lock().unwrap().live_bytes
}

/// The nominal device memory `Ops::mem_info` reports on the fake device (B200, 183 GiB usable): free =
/// this - live fake bytes. A rehearsal that "allocates" past it shows up as free = 0.
pub const NOMINAL_TOTAL: usize = 183 << 30;

/// One line for the rehearsal log.
pub fn stats() -> String {
    let r = REG.lock().unwrap();
    format!(
        "allocs={} live={} peak_bytes={} bad_frees={} uploads={} downloads={} launches={} collectives={}",
        r.allocs,
        r.live.len(),
        r.peak_bytes,
        r.bad_frees,
        UPLOADS.load(Ordering::Relaxed),
        DOWNLOADS.load(Ordering::Relaxed),
        LAUNCHES.load(Ordering::Relaxed),
        COLLECTIVES.load(Ordering::Relaxed)
    )
}
