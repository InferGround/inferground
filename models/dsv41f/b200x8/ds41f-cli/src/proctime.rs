//! The process-start clock.
//!
//! `Instant` can only be started where a program calls `Instant::now()`, so the
//! earliest a Rust program can observe itself is the first instruction of
//! `main`. Everything before that - the loader, the runtime and the dynamic
//! libraries - is still part of "process start" for a comparison, so
//! [`mark_start`] also reads how old the process already was from `/proc` on
//! Linux and adds that age to the monotonic clock:
//!
//! `process_start = main_entry - pre_main_age`, and every reading is
//! `pre_main_age + (at - main_entry)`.
//!
//! Why this exists: the prompt-forward clock arms at layer 0, not at the
//! process. `load_ms` has to be the complement of `prefill_ms` against the
//! process start for the two to tile the run instead of overlapping it. The
//! `/proc` source is preferred because it includes the work the loader did
//! before `main`; when `/proc` is unavailable the clock falls back to the
//! `main` entry and says so in the manifest instead of pretending otherwise.
//!
//! The pre-main age is derived from `/proc/self/stat` (field 22, `starttime` in
//! clock ticks since boot), `/proc/uptime` (seconds since boot) and
//! `AT_CLKTCK` from `/proc/self/auxv` (ticks per second). `/proc/uptime` is
//! `CLOCK_BOOTTIME` semantics and `Instant` is `CLOCK_MONOTONIC`; on a server
//! without suspend they advance together, and the fallback keeps a wrong
//! answer from being fabricated when a read fails.

use std::sync::OnceLock;
use std::time::Instant;

/// `AT_CLKTCK` in the ELF auxiliary vector (`elf.h`).
const AT_CLKTCK: usize = 17;

/// The one process clock. `None` until [`mark_start`] runs, which is why a
/// manifest built without it reports null rather than a zero load.
static CLOCK: OnceLock<Clock> = OnceLock::new();

struct Clock {
    /// The monotonic instant of `main`'s first instruction.
    entry: Instant,
    /// How old the process already was at `entry`.
    pre_main_ns: u128,
    /// Where `pre_main_ns` came from: `"proc-starttime"` or `"main-entry"`.
    source: &'static str,
}

/// One reading of the process clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SinceStart {
    /// Process start -> the instant the reading was taken.
    pub total_ns: u128,
    /// Process start -> `main`'s entry, the part `/proc` supplied.
    pub pre_main_ns: u128,
    /// `"proc-starttime"` when `/proc` supplied the age, else `"main-entry"`.
    pub source: &'static str,
}

/// Marks the process start. Called once, as the first statement of `main`.
pub fn mark_start() {
    let entry = Instant::now();
    let measured = proc_pre_main_ns();
    let _ = CLOCK.set(Clock {
        entry,
        pre_main_ns: measured.unwrap_or(0),
        source: if measured.is_some() { "proc-starttime" } else { "main-entry" },
    });
}

/// The process clock read now, or `None` before [`mark_start`] ran.
pub fn since_start() -> Option<SinceStart> {
    since_start_at(Instant::now())
}

/// The process clock evaluated at `at`, for a boundary a caller already stamped.
///
/// Reading at a caller-supplied instant is what makes `load_ms` and
/// `prefill_ms` share one boundary instead of two nearly equal ones: the
/// prefill clock and the process clock are sampled at the same `Instant`.
pub fn since_start_at(at: Instant) -> Option<SinceStart> {
    let clock = CLOCK.get()?;
    let after_entry = at.checked_duration_since(clock.entry)?.as_nanos();
    Some(SinceStart {
        total_ns: clock.pre_main_ns.saturating_add(after_entry),
        pre_main_ns: clock.pre_main_ns,
        source: clock.source,
    })
}

/// The process age at `main`'s entry, from `/proc`.
fn proc_pre_main_ns() -> Option<u128> {
    let uptime_ns = read_uptime_ns()?;
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let start_ticks = stat_starttime(&stat)?;
    let hz = read_clktck()?;
    age_ns(uptime_ns, start_ticks, hz)
}

/// `/proc/uptime`'s first field, in nanoseconds.
fn read_uptime_ns() -> Option<u128> {
    let text = std::fs::read_to_string("/proc/uptime").ok()?;
    let first = text.split_whitespace().next()?;
    let seconds: f64 = first.parse().ok()?;
    if !seconds.is_finite() || seconds < 0.0 {
        return None;
    }
    Some((seconds * 1e9).round() as u128)
}

/// Field 22 of `/proc/self/stat`, in clock ticks since boot.
///
/// The `comm` field is parenthesised and may itself contain spaces and
/// parentheses, so the split starts after the *last* `)`. The fields after it
/// begin at field 3 (`state`); `starttime` is field 22, i.e. index 19.
fn stat_starttime(stat: &str) -> Option<u128> {
    let close = stat.rfind(')')?;
    let rest = stat.get(close + 1..)?;
    rest.split_whitespace().nth(19)?.parse().ok()
}

/// `AT_CLKTCK` from `/proc/self/auxv`.
fn read_clktck() -> Option<u128> {
    let bytes = std::fs::read("/proc/self/auxv").ok()?;
    let word = core::mem::size_of::<usize>();
    if word == 0 {
        return None;
    }
    let mut buf = [0u8; core::mem::size_of::<usize>()];
    for chunk in bytes.chunks_exact(2 * word) {
        buf.copy_from_slice(&chunk[..word]);
        let kind = usize::from_ne_bytes(buf);
        if kind == AT_CLKTCK {
            buf.copy_from_slice(&chunk[word..]);
            let value = usize::from_ne_bytes(buf);
            return Some(value as u128);
        }
    }
    None
}

/// `uptime - starttime / hz`, in nanoseconds, clamped at zero.
///
/// Kept separate from the readers so the arithmetic is testable with pinned
/// values instead of the host's clock.
fn age_ns(uptime_ns: u128, start_ticks: u128, hz: u128) -> Option<u128> {
    if hz == 0 {
        return None;
    }
    let started_ns = start_ticks.checked_mul(1_000_000_000)? / hz;
    Some(uptime_ns.saturating_sub(started_ns))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_starttime_survives_a_comm_with_spaces_and_parentheses() {
        // pid (comm with spaces and a paren) state ppid ... starttime is field 22.
        let mut fields = vec![
            "1234".to_string(),
            "(light dm (worker))".to_string(),
            "S".to_string(),
        ];
        // Fields 4..=21, then field 22 = 987654.
        for value in 4..=21 {
            fields.push(value.to_string());
        }
        fields.push("987654".to_string());
        fields.push("more".to_string());
        let stat = fields.join(" ");
        assert_eq!(stat_starttime(&stat), Some(987_654));
    }

    #[test]
    fn the_age_is_uptime_minus_the_start_tick_and_clamps_at_zero() {
        // 100.5 s uptime, started 50 ticks ago at 100 Hz -> 100.0 s old.
        assert_eq!(age_ns(100_500_000_000, 50, 100), Some(100_000_000_000));
        // A start time in the future of the sampled uptime cannot produce a
        // negative age; it is zero, which the caller then uses as "unknown
        // pre-main work", not as a measured negative duration.
        assert_eq!(age_ns(1_000, 50, 100), Some(0));
        assert_eq!(age_ns(1_000, 50, 0), None);
    }

    #[test]
    fn an_unmarked_clock_reports_none_rather_than_a_zero() {
        // The tests never call `mark_start`; a manifest built from a test (or a
        // non-main entry point) must report null, not 0 ms of load.
        assert_eq!(since_start(), None);
    }
}
