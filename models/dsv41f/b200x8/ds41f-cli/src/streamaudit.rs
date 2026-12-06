//! The stream audit's report shape, and the line the payload reads.
//!
//! The record itself lives in `ds41f_shim::stream`: every entry call and every
//! copy names the forward's stream there, and the record is a table keyed by the
//! call line. This module only turns one phase's snapshot into JSON for the run
//! manifest, so the enumeration the item asks for is an artefact of the run and
//! not something reconstructed from the source afterwards.
//!
//! English-only (gate: scripts/check-code-english.sh).

use serde_json::{json, Value};

/// One phase's fills as the manifest carries them: the audit's call count per
/// requesting line, biggest first.
///
/// The pool clears a reused block through a function pointer, which is why the
/// requesting line is passed into the clear rather than read from the fill's own
/// caller (see `cudamem::memset_at`). With that line in the record, this table is
/// the histogram the fill bill is read from: one run of `DS41F_STREAM_AUDIT=1`
/// answers "whose clears are these" by file:line instead of pointing every one of
/// them at the fill primitive's definition line.
pub(crate) fn memsets(sites: &[ds41f_shim::stream::Site]) -> Value {
    let mut rows: Vec<&ds41f_shim::stream::Site> = sites
        .iter()
        .filter(|site| site.entry == crate::cudamem::MEMSET_ENTRY)
        .collect();
    rows.sort_by(|left, right| right.calls.cmp(&left.calls).then_with(|| left.at.cmp(&right.at)));
    json!({
        "entry": crate::cudamem::MEMSET_ENTRY,
        "calls": rows.iter().map(|site| site.calls).sum::<u64>(),
        "sites": rows.len(),
        "by_site": rows
            .iter()
            .map(|site| json!({
                "at": site.at,
                "calls": site.calls,
                "on_expected": site.on_expected,
                "off_expected": site.off_expected,
            }))
            .collect::<Vec<Value>>(),
    })
}

/// One phase's allocation requests as the manifest carries them: the audit's
/// count per requesting line, biggest first.
///
/// This is the allocation bill's per-site table, the twin of `memsets`. It exists
/// because a prefill forward's non-clearing allocations - `from_bytes`, the
/// overwritten constructors, a pool hit that skips the fill - never reach the
/// memset table, so the census could only say how many there were, not which line
/// asked for them. `at` is the requesting line, not the pool's or the
/// constructor's definition line: the same explicit location the position table
/// keys on.
fn allocations(snapshot: &ds41f_shim::stream::Snapshot) -> Value {
    let mut rows: Vec<&ds41f_shim::stream::AllocSite> = snapshot.allocations.iter().collect();
    rows.sort_by(|left, right| right.calls.cmp(&left.calls).then_with(|| left.at.cmp(&right.at)));
    json!({
        "entry": crate::cudamem::ALLOC_ENTRY,
        "calls": snapshot.alloc_calls,
        "sites": snapshot.alloc_sites,
        "by_site": rows
            .iter()
            .map(|site| json!({
                "at": site.at,
                "entry": site.entry,
                "calls": site.calls,
            }))
            .collect::<Vec<Value>>(),
    })
}

/// One phase's snapshot as the manifests carry it.
pub fn to_json(snapshot: &ds41f_shim::stream::Snapshot) -> Value {
    let sites = |sites: &[ds41f_shim::stream::Site]| -> Value {
        Value::Array(
            sites
                .iter()
                .map(|site| {
                    json!({
                        "at": site.at,
                        "entry": site.entry,
                        "calls": site.calls,
                        "on_expected": site.on_expected,
                        "off_expected": site.off_expected,
                        "streams": site.streams.iter().map(|(stream, calls)| {
                            json!({"stream": stream, "calls": calls})
                        }).collect::<Vec<Value>>(),
                    })
                })
                .collect(),
        )
    };
    // A phase that declared a second lane says "one of the step's lanes"; the
    // single-lane phase keeps the sentence every manifest has carried, because its
    // report must stay byte for byte what it was.
    let second_lane = snapshot.lanes.iter().any(|lane| !lane.primary);
    let assertion = match (second_lane, snapshot.sites_off_expected == 0) {
        (false, true) => "every device operation of this phase named the forward's stream",
        (false, false) => {
            "at least one device operation of this phase did not name the forward's stream"
        }
        (true, true) => "every device operation of this phase named one of the step's lanes",
        (true, false) => {
            "at least one device operation of this phase did not name one of the step's lanes"
        }
    };
    let mut report = json!({
        "enabled": snapshot.enabled,
        "strict": snapshot.strict,
        "expected_stream": snapshot.expected,
        "calls": snapshot.calls,
        "sites": snapshot.sites,
        "sites_on_expected": snapshot.sites_on_expected,
        "sites_off_expected": snapshot.sites_off_expected,
        "off_expected": sites(&snapshot.off_expected),
        "all_sites": sites(&snapshot.all),
        "memsets": memsets(&snapshot.all),
        "allocations": allocations(snapshot),
        "assertion": assertion,
    });
    // The lane table appears only once a second lane is declared. A phase that
    // installed one lane must produce the manifest it always produced, so the
    // delivered single-lane step compares byte for byte with the manifests that
    // predate the lane contract; a fork's phase adds the per-lane rows and the
    // fork/join ledger it owes. `lanes` always carries the primary lane's row,
    // which is why "more than the primary" is the condition.
    if second_lane {
        report["lanes"] = json!(
            snapshot
                .lanes
                .iter()
                .map(|lane| json!({
                    "name": lane.name,
                    "stream": lane.stream,
                    "primary": lane.primary,
                    "calls": lane.calls,
                    "forks": lane.forks,
                    "joins": lane.joins,
                    "open": lane.open,
                }))
                .collect::<Vec<Value>>()
        );
        report["forks"] = json!(
            snapshot
                .forks
                .iter()
                .map(|fork| json!({
                    "event": fork.event,
                    "lane": fork.lane,
                    "waited_by": fork.waited_by,
                    "open": fork.open,
                }))
                .collect::<Vec<Value>>()
        );
        report["open_forks"] = json!(snapshot.open_forks);
    }
    report
}

/// One phase's snapshot as a single line, for the payload's log.
///
/// The line a single-lane phase prints is the one this module has always printed;
/// the lane and fork figures are appended only when a second lane was declared, so
/// a payload that greps the single-lane line keeps matching it.
pub fn log_line(phase: &str, snapshot: &ds41f_shim::stream::Snapshot) {
    let first = snapshot
        .off_expected
        .first()
        .map(|site| format!("{} {}", site.at, site.entry))
        .unwrap_or_else(|| "none".to_string());
    let mut line = format!(
        "STREAMAUDIT phase={phase} enabled={} strict={} calls={} sites={} on={} off={} first_off={first}",
        snapshot.enabled,
        snapshot.strict,
        snapshot.calls,
        snapshot.sites,
        snapshot.sites_on_expected,
        snapshot.sites_off_expected,
    );
    if snapshot.lanes.iter().any(|lane| !lane.primary) {
        line.push_str(&format!(
            " lanes={} forks={} open_forks={}",
            snapshot.lanes.len(),
            snapshot.forks.len(),
            snapshot.open_forks
        ));
    }
    println!("{line}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::ffi::c_void;

    /// The lane table is what a declared second lane adds, and nothing else. A
    /// phase that installed one lane keeps the manifest shape it has always had, so
    /// the delivered single-lane step's artefacts are unchanged by the contract.
    #[test]
    fn a_single_lane_phase_keeps_the_historical_report_shape() {
        // The shim compiled for this test binary is a normal dependency, not a test
        // build, so the lane switch would otherwise be read from the environment.
        ds41f_shim::stream::set_lane_switch_for_test(Some(true));
        let primary = 0x1000 as *mut c_void;
        let lane = 0x2000 as *mut c_void;
        let first = ds41f_shim::stream::install(primary).expect("primary");
        ds41f_shim::stream::audit_force_start();
        let _ = ds41f_shim::stream::entry("d41f_test").expect("entry");
        let single = to_json(&ds41f_shim::stream::audit_snapshot());
        assert!(single.get("lanes").is_none(), "no second lane, no lane table");
        assert!(single.get("forks").is_none(), "no fork, no fork table");
        assert_eq!(single["expected_stream"], ds41f_shim::stream::describe(primary));
        assert_eq!(single["sites_off_expected"], 0);
        assert_eq!(
            single["assertion"],
            "every device operation of this phase named the forward's stream",
            "the single-lane report keeps the sentence it has always carried"
        );

        ds41f_shim::stream::audit_force_start();
        let second = ds41f_shim::stream::install_lane("indexer", lane).expect("lane");
        let event = 0x9000 as *mut c_void;
        ds41f_shim::stream::note_fork(event, primary).expect("fork");
        ds41f_shim::stream::note_join(event, lane).expect("join");
        let both = to_json(&ds41f_shim::stream::audit_snapshot());
        assert_eq!(both["lanes"].as_array().map(|rows| rows.len()), Some(2));
        assert_eq!(both["lanes"][1]["name"], "indexer");
        assert_eq!(both["forks"][0]["waited_by"][0], "indexer");
        assert_eq!(both["open_forks"], 0);
        assert_eq!(
            both["assertion"],
            "every device operation of this phase named one of the step's lanes",
            "a fork phase says what it checked: one of the lanes"
        );
        drop(second);
        drop(first);
        ds41f_shim::stream::set_lane_switch_for_test(None);
    }
}

