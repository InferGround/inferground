//! Round five (default off, `IG_PREFILL_PAGEROW_DEV`): the batched page-row
//! device lane's switch and census.
//!
//! The switch itself is the S-1 4a one (`IG_PREFILL_PAGEROW_DEV`), extended
//! from the per-token eager lane to the batched prefill lane. Nothing here
//! changes a number: the module owns the value contract, the once-per-process
//! latch and the counters the next census reads, so an armed run can prove from
//! a structured count (not from a grep of a log line) that the device writer
//! ran, over how many rows, and that the host build it replaces ran zero times.
//!
//! Counters are process-global and printed once per forward by
//! `prefill_stage` when the switch is armed; the disarmed path never prints and
//! never touches them, so an unarmed run's output is unchanged.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// The switch (shared with the per-token lane; see `dsv4::prefill_pagerow_dev`).
pub const PAGEROW_DEV_SWITCH: &str = "IG_PREFILL_PAGEROW_DEV";
/// The per-forward census line.
pub const PAGEROW_DEV_STATS_LINE: &str = "PAGEROW_DEV_STATS";
/// A named refusal of an out-of-contract value.
pub const PAGEROW_DEV_REFUSED: &str = "IG_PREFILL_PAGEROW_DEV_REFUSED";

/// Pure value contract: unset / empty / "0" / "false" are off; every other
/// value is on. Identical to the parser the S-1 4a lane shipped with, kept
/// here so the two lanes cannot drift apart.
pub fn parse(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None | Some("") | Some("0") => false,
        Some(s) => !s.eq_ignore_ascii_case("false"),
    }
}

/// Once-per-process latch.
pub fn on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| parse(std::env::var(PAGEROW_DEV_SWITCH).ok().as_deref()))
}

static DEV_N: AtomicU64 = AtomicU64::new(0);
static DEV_ROWS: AtomicU64 = AtomicU64::new(0);
static LAUNCH_N: AtomicU64 = AtomicU64::new(0);
static HOST_ROWS: AtomicU64 = AtomicU64::new(0);
static TAB_UPLOADS: AtomicU64 = AtomicU64::new(0);
static TAB_ROWS: AtomicU64 = AtomicU64::new(0);
static SELFTEST: AtomicU64 = AtomicU64::new(0);

/// One covered call: `rows` page-table rows were built and written on the
/// device by `launches` kernel launches (one today).
pub fn note_dev(rows: u64, launches: u64) {
    DEV_N.fetch_add(1, Ordering::Relaxed);
    DEV_ROWS.fetch_add(rows, Ordering::Relaxed);
    LAUNCH_N.fetch_add(launches, Ordering::Relaxed);
}

/// Rows a covered call site still built on the host while the switch was armed.
/// Zero is the contract; a non-zero value is a half-device run and must void the
/// arm instead of being averaged in.
pub fn note_host_rows(rows: u64) {
    HOST_ROWS.fetch_add(rows, Ordering::Relaxed);
}

/// One refresh of the device-resident block-table mirror.
pub fn note_tab_upload(rows: u64) {
    TAB_UPLOADS.fetch_add(1, Ordering::Relaxed);
    TAB_ROWS.fetch_add(rows, Ordering::Relaxed);
}

/// The bit-exactness selftest's comparison count (for provenance only).
pub fn note_selftest(cmp: u64) {
    SELFTEST.store(cmp, Ordering::Relaxed);
}

/// `(dev_calls, dev_rows, launches, host_rows, tab_uploads, tab_rows, selftest_cmp)`.
pub fn stats() -> (u64, u64, u64, u64, u64, u64, u64) {
    (
        DEV_N.load(Ordering::Relaxed),
        DEV_ROWS.load(Ordering::Relaxed),
        LAUNCH_N.load(Ordering::Relaxed),
        HOST_ROWS.load(Ordering::Relaxed),
        TAB_UPLOADS.load(Ordering::Relaxed),
        TAB_ROWS.load(Ordering::Relaxed),
        SELFTEST.load(Ordering::Relaxed),
    )
}

/// Zero the census (measurement hygiene: a driver that warms the process and
/// then measures one forward calls this between the two).
pub fn reset_census() {
    DEV_N.store(0, Ordering::Relaxed);
    DEV_ROWS.store(0, Ordering::Relaxed);
    LAUNCH_N.store(0, Ordering::Relaxed);
    HOST_ROWS.store(0, Ordering::Relaxed);
    TAB_UPLOADS.store(0, Ordering::Relaxed);
    TAB_ROWS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_value_contract_is_exact() {
        for off in [None, Some(""), Some("   "), Some("0"), Some(" 0 "), Some("false"), Some("FALSE")] {
            assert!(!parse(off), "{off:?} must be off");
        }
        for armed in [Some("1"), Some(" 1 "), Some("true"), Some("TRUE"), Some("yes")] {
            assert!(parse(armed), "{armed:?} must arm the switch");
        }
    }
}
