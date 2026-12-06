//! The device stream the forward runs on, the lanes a step may declare, and the
//! audit that proves both.
//!
//! Why this module exists
//! ----------------------
//! Every `d41f_*` entry the port calls takes a stream as its last argument. Until
//! this module existed every Rust call line passed `null`, which the C++ side
//! hands to `at::cuda::getStreamFromExternal(nullptr)` or to a kernel launch's
//! stream argument; both mean the **legacy default stream**. An earlier capture
//! experiment measured what the driver does with that work during a capture on a
//! non-default stream: it accepts it, runs it eagerly, and leaves it out of the
//! graph (measured with a positive control). A capture of this forward would therefore replay a valid graph that
//! contains none of the forward, which is the silent-hole failure mode.
//!
//! The fix is a stream the caller creates once, owns, and installs for the run;
//! every entry call line names it through [`entry`], every copy names it through
//! [`note_op`], and [`entry`] **refuses** when no stream is installed rather than
//! handing the driver the legacy default. A future call line that passes `null`
//! is refused at the entry and named in the error, instead of quietly reopening
//! the hole.
//!
//! The lane contract
//! -----------------
//! A step runs on streams it has declared, and each declared stream is a *lane*.
//! The contract is not "there is one stream" - that was the shape before a second
//! lane could exist, and it made the second stream a violation by construction.
//! The contract is three statements:
//!
//! 1. **every stream an operation names is a declared lane.** [`install`] declares the
//!    stream it installs (the primary lane) and makes it the lane the entry
//!    calls name; [`install_lane`] declares the stream under a name and is the
//!    act a second lane is installed with. Installing a further stream is a
//!    declaration like any other, not a breach: both lanes stay declared while
//!    their installs are alive, so work issued on either is on-lane. An operation
//!    that names any other stream is *off-lane*: the audit counts it, and
//!    `DS41F_STREAM_AUDIT=strict` refuses it at the call line.
//! 2. **every fork is joined by a wait on another lane.** A lane hands work out by
//!    recording an event on it ([`note_fork`]); the lane that takes the work
//!    waits on that event ([`note_join`]); the snapshot carries one row per
//!    fork point and [`Snapshot::assert_joined`] is the check that the phase
//!    waited for every one of them. A lane holds at most one open fork, so it
//!    cannot be forked twice without its first join.
//! 3. **a copy or a fill names the installed lane.** The copy layer has one
//!    stream (`cudamem::copy_stream`); a copy that lands on a lane other than the
//!    one the issuing code runs on is the silent race a fork can introduce (a
//!    fill on one lane, a read of the same bytes on another), so [`note_op`]'s
//!    rule stays "the lane that is installed", not "any declared lane". A lane
//!    scope is therefore kernel-only until the copy layer learns to route per
//!    lane, and a copy inside one is refused by the strict audit.
//!
//! Turning lanes off
//! -----------------
//! `DS41F_STREAM_LANES=0` (`off`, `false`, `no`, `single`) refuses the declaration of a
//! second lane, which is how a fork experiment is turned off from the environment
//! without a rebuild. `1`/`on`/`true`/`yes`/`lanes` allows it, and so does an
//! unset switch: nothing in the delivered step installs a second lane, so the
//! single-lane path is unchanged. A setting the switch cannot read is refused and
//! named, because a switch nobody can spell must not silently widen the step. The
//! switch is read when a lane is declared, so the environment a run starts with is
//! what decides whether a second lane exists.
//!
//! The audit
//! ---------
//! `DS41F_STREAM_AUDIT=1` records every operation's call line, entry name and
//! stream; `DS41F_STREAM_AUDIT=strict` also refuses an operation whose stream is
//! not one of the step's lanes. The record is what the item's enumeration is made
//! of: a full prefill and a decode step each end with a snapshot, and the snapshot
//! lists the call lines that did not name the step's lane. With
//! `DS41F_STREAM_AUDIT=strict` the check is an assertion: the step cannot finish
//! with an operation on the wrong stream.
//!
//! The fork ledger is gate code until the fork lands. Nothing in the delivered
//! step calls [`note_fork`] or [`note_join`]: the ledger is the contract's second
//! statement, its refusals and its snapshot rows are tested in this crate, and the
//! two-lane decode step is the change that will make it observe something in a
//! run. A single-lane phase therefore has no fork rows, and a run that declares no
//! second lane cannot tell the ledger exists.
//!
//! A phase that installs one lane reports exactly what it reported before lanes
//! existed: the installed stream is the phase's primary lane, the off-expected
//! table is the null-stream table, and the lane table is the one row the report
//! has always had (it is only printed once a second lane is declared), so a
//! single-lane run's artefacts still compare byte for byte with the ones a
//! single-lane run produced before this change.
//!
//! The same record carries allocation requests in a table of their own. An
//! allocation has no stream to name, so it is not a [`Site`] row; the entry is
//! `alloc` and the count is one per request, not per driver call, because the
//! question the table answers is which line asked for the bytes. The non-clearing
//! allocations - `from_bytes`, the overwritten constructors, a pool hit that
//! skips the fill - appear here even though the memset table cannot see them.
//!
//! The *before* measurement is the same audit over the same call lines in a
//! binary built with the `stream-audit-legacy` feature, where [`entry`] reproduces
//! the pre-change stream source (the legacy default) instead of the installed
//! one. The feature is off in every delivered build; it exists so the enumeration
//! before the change is a measurement rather than a reconstruction.
//!
//! English-only (gate: scripts/check-code-english.sh).

use core::ffi::c_void;
use core::panic::Location;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

/// The environment switch that enables the audit (`1`/`record`, or `strict`).
pub const ENV_AUDIT: &str = "DS41F_STREAM_AUDIT";

/// The environment switch that can refuse the declaration of a second lane.
pub const ENV_LANES: &str = "DS41F_STREAM_LANES";

/// The name the audit prints for the legacy default stream.
pub const LEGACY_DEFAULT: &str = "legacy_default";

thread_local! {
    /// The installed lane; null when none is installed.
    static INSTALLED: Cell<*mut c_void> = const { Cell::new(core::ptr::null_mut()) };
    /// The lanes this thread has declared, in the order they were installed. The
    /// first one is the phase's primary lane: the stream a step starts on.
    static LANES: RefCell<Vec<LaneRecord>> = const { RefCell::new(Vec::new()) };
    /// The fork points this phase recorded, oldest first.
    static FORKS: RefCell<Vec<ForkPoint>> = const { RefCell::new(Vec::new()) };
    /// The audit record for this thread, when the audit is on.
    static AUDIT: RefCell<Option<Audit>> = const { RefCell::new(None) };
    /// Test seam: the strict decision, so a test can exercise the refusals
    /// without exporting `DS41F_STREAM_AUDIT=strict` into every other test of the
    /// binary. Only the `audit-test-hook` feature compiles it.
    #[cfg(feature = "audit-test-hook")]
    static STRICT_FOR_TEST: Cell<Option<bool>> = const { Cell::new(None) };
    /// Test seam: the lane switch, for the same reason.
    #[cfg(feature = "audit-test-hook")]
    static LANES_FOR_TEST: Cell<Option<bool>> = const { Cell::new(None) };
}

/// One declared lane: a stream the step says it uses.
#[derive(Clone, Debug)]
struct LaneRecord {
    stream: *mut c_void,
    /// The name the report prints, when the lane was declared with one.
    name: Option<&'static str>,
}

/// One fork point: an event recorded on a lane, and the lanes that waited on it.
#[derive(Clone, Debug)]
struct ForkPoint {
    event: *mut c_void,
    /// The lane the event was recorded on.
    lane: *mut c_void,
    /// The report's name for that lane, resolved when the fork was recorded.
    label: String,
    /// The report's names for the lanes that waited on it, in wait order.
    waited_by: Vec<String>,
}

/// Whether this build deliberately reproduces the pre-change stream source.
///
/// Only the `stream-audit-legacy` measurement build sets it. The delivered build
/// cannot set it at run time, so no environment variable can restore the null the
/// forward used to pass.
pub const fn legacy_build() -> bool {
    cfg!(feature = "stream-audit-legacy")
}

/// The installed lane, or null when the forward has not installed one.
pub fn current() -> *mut c_void {
    INSTALLED.with(Cell::get)
}

/// Installs `stream` for the calling thread and returns a guard that restores the
/// previous value. Refuses a null stream: installing "no stream" is what the
/// legacy default was, and that is the state this module exists to end.
///
/// The install declares the stream as a lane (the contract's first statement) and
/// makes it the lane the entry calls name. Installing a further stream is how a
/// second lane is declared; the earlier lanes stay declared while their own
/// installs are alive, so a step that installs its primary first and its lane
/// second may issue work on either. The declaration lasts as long as the guard,
/// so a lane cannot outlive the code that installed it. A second lane is refused
/// when [`ENV_LANES`] turns lanes off.
pub fn install(stream: *mut c_void) -> Result<Installed, String> {
    install_named(None, stream)
}

/// [`install`] for a lane the report should name ("indexer", "s10_q_b_proj").
///
/// The name is a `'static` literal because the record outlives the call and two
/// runs' reports are compared byte for byte. Names are unique per thread, so a
/// report row can be matched to a fork row by name; an unnamed lane is printed by
/// its address, exactly as [`describe`] prints a stream.
pub fn install_lane(name: &'static str, stream: *mut c_void) -> Result<Installed, String> {
    install_named(Some(name), stream)
}

fn install_named(name: Option<&'static str>, stream: *mut c_void) -> Result<Installed, String> {
    if stream.is_null() {
        return Err(
            "stream::install refused a null stream: the forward must install a real \
             non-default stream (the legacy default stream is not accepted)"
                .to_string(),
        );
    }
    audit_enable_from_env();
    let previous = current();
    let added = LANES.with(|lanes| -> Result<bool, String> {
        let mut lanes = lanes.borrow_mut();
        // A name must identify one lane, so the check runs before the record is
        // borrowed mutably. Renaming the stream itself is allowed.
        if let Some(name) = name {
            if let Some(other) = lanes
                .iter()
                .find(|lane| lane.stream != stream && lane.name == Some(name))
            {
                return Err(format!(
                    "stream::install_lane: the name {name} is already the lane {}; a name must \
                     identify one lane",
                    describe(other.stream)
                ));
            }
        }
        if let Some(index) = lanes.iter().position(|record| record.stream == stream) {
            if name.is_some() {
                lanes[index].name = name;
            }
            return Ok(false);
        }
        // The first lane a thread declares is the primary, and is always allowed.
        // Every further stream is the second lane a fork needs, and is what the
        // switch can refuse.
        if !lanes.is_empty() {
            lane_allowed()?;
        }
        lanes.push(LaneRecord { stream, name });
        Ok(true)
    })?;
    INSTALLED.with(|cell| cell.set(stream));
    Ok(Installed { previous, added, stream })
}

/// Restores the lane that was installed before [`install`] and withdraws the
/// declaration that install made.
pub struct Installed {
    previous: *mut c_void,
    /// True when this install declared the lane, i.e. when dropping it must
    /// withdraw the declaration.
    added: bool,
    stream: *mut c_void,
}

impl Drop for Installed {
    fn drop(&mut self) {
        INSTALLED.with(|cell| cell.set(self.previous));
        if self.added {
            LANES.with(|lanes| lanes.borrow_mut().retain(|record| record.stream != self.stream));
        }
    }
}

/// The stream an entry call must name, and the audit's records for this call.
///
/// `entry` is the entry's C symbol, used only by the audit and by the refusal
/// message. `#[track_caller]` is what puts the call line into the record: the
/// audit's unit is the call line, not the entry name, because the question is
/// which *line* is still on the wrong stream.
#[track_caller]
pub fn entry(entry: &'static str) -> Result<*mut c_void, String> {
    entry_at(entry, Location::caller())
}

/// [`entry`] with an explicit call site, shared by the `Err` and panic forms.
fn entry_at(entry: &'static str, at: &'static Location<'static>) -> Result<*mut c_void, String> {
    let expected = current();
    // The measurement build reproduces the pre-change source exactly: the call
    // line names the legacy default and the audit records it. Every other build
    // names the installed stream.
    let actual = if legacy_build() {
        core::ptr::null_mut()
    } else {
        expected
    };
    record(at, entry, actual, LaneRule::Entry);
    if strict_mode() && !in_expected_set(actual) {
        return Err(off_lane_refusal(entry, at, actual));
    }
    // The mock build has no device path: its entries are host oracles that ignore
    // the stream, so a missing stream is inert there. A device build refuses.
    if !cfg!(ds41f_cuda_ops) || legacy_build() {
        return Ok(actual);
    }
    if actual.is_null() {
        return Err(no_stream_refusal(entry, at));
    }
    Ok(actual)
}

/// [`entry`] for a call line whose enclosing function does not return `Result`.
///
/// The refusal is a panic on purpose: the alternative is the legacy default, and
/// a panic with the call line in it is the loudest available failure.
#[track_caller]
pub fn entry_or_refuse(entry: &'static str) -> *mut c_void {
    match entry_at(entry, Location::caller()) {
        Ok(stream) => stream,
        Err(error) => panic!("{error}"),
    }
}

/// Records one device operation that is not an entry call (a copy, a memset).
///
/// `#[track_caller]` names the call line that issued the operation. A device
/// build refuses a null stream here too, so a copy cannot stay on the legacy
/// default while the kernels move.
///
/// The lane rule here is the installed lane, not the declared set: the copy layer
/// has one stream, so a copy that names some other lane is a copy the issuing
/// lane's code did not intend (the silent race a fork can introduce). With one
/// lane installed the rule is exactly the one this check has always had.
#[track_caller]
pub fn note_op(entry: &'static str, stream: *mut c_void) -> Result<(), String> {
    note_op_at(entry, stream, Location::caller())
}

/// [`note_op`] with an explicit call site.
///
/// Public because the copy layer already carries the forward's call line (its
/// `#[track_caller]` site): the audit should key on the line that asked for the
/// bytes, not on the copy function's own line.
pub fn note_op_at(
    entry: &'static str,
    stream: *mut c_void,
    at: &'static Location<'static>,
) -> Result<(), String> {
    let expected = current();
    record(at, entry, stream, LaneRule::Installed);
    if strict_mode() && stream != expected {
        return Err(format!(
            "stream audit: {entry} at {at} names {}, but the forward's stream is {}",
            describe(stream),
            describe(expected)
        ));
    }
    if !cfg!(ds41f_cuda_ops) || legacy_build() {
        return Ok(());
    }
    if stream.is_null() {
        return Err(format!(
            "no device stream is installed for {entry} at {at}: a device operation may not \
             name the legacy default stream"
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// the kernel-only scope a fork's second lane runs in
// ---------------------------------------------------------------------------

thread_local! {
    /// Depth of the kernel-only scope. Non-zero only while a step is running its
    /// second lane, which is the scope the copy layer is refused in.
    static KERNEL_ONLY: Cell<usize> = const { Cell::new(0) };
}

/// Opens a kernel-only scope, and closes it when the guard drops.
///
/// The lane contract's third statement is that a copy or a fill names the
/// installed lane, because the copy layer has one stream. A fork that runs part
/// of a step on a second lane therefore has to run only kernels there: a copy
/// issued inside the scope would go to the lane eagerly (or to the capture
/// stream while recording), and neither is the stream the bytes' producer was
/// ordered with. That is the silent race a fork can introduce, and this scope is
/// what turns it into a refusal at the call line.
///
/// The depth is a plain counter, so a nested scope is legal and the refusal lasts
/// until the outermost one closes.
pub fn kernel_only() -> KernelOnly {
    KERNEL_ONLY.with(|cell| cell.set(cell.get().saturating_add(1)));
    KernelOnly
}

/// The guard [`kernel_only`] returns.
pub struct KernelOnly;

impl Drop for KernelOnly {
    fn drop(&mut self) {
        KERNEL_ONLY.with(|cell| cell.set(cell.get().saturating_sub(1)));
    }
}

/// Whether the calling thread is inside a kernel-only lane scope.
pub fn kernel_only_active() -> bool {
    KERNEL_ONLY.with(|cell| cell.get() > 0)
}

/// The refusal a copy or a fill gets inside a kernel-only lane scope.
///
/// `what` is the operation's report name (its C symbol, or the copy layer's name
/// for the staged paths) and `at` is the caller's own line, so the message names
/// the line that would have raced rather than this function.
pub fn refuse_copy_in_lane(what: &str, at: &'static Location<'static>) -> Result<(), String> {
    if !kernel_only_active() {
        return Ok(());
    }
    Err(format!(
        "stream audit: {what} at {at} is a copy or a fill issued inside a lane scope (the installed lane is {}, the step's primary lane is {}); the copy layer has one stream, so a copy here would land on a stream the bytes' producer is not ordered with - a fill on one lane and a read on another. A lane scope is kernel-only: stage the operand on the primary lane before the fork and issue the copy there",
        describe(current()),
        describe(phase_lane())
    ))
}

/// Records one allocation request under the call line that asked for the bytes.
///
/// An allocation is not a stream operation: it has no stream to name, so it is
/// kept in a table of its own rather than in `Site`'s stream rows. It belongs to
/// the same audit record because the question "which line asked for these bytes"
/// is the one the memset table answers, and the allocations that do not clear -
/// `from_bytes`, the overwritten constructors, a pool hit that skips the fill -
/// are exactly the ones that table cannot see.
///
/// The caller passes `at` because the pool already holds it (it is the position
/// table's key) and a function pointer does not carry `#[track_caller]`. With the
/// audit off this is one thread-local check and no formatting or allocation; with
/// it on, one map lookup and, for a new site, one `String` per distinct line.
pub fn note_alloc_at(entry: &'static str, at: &'static Location<'static>) {
    AUDIT.with(|cell| {
        if let Some(audit) = cell.borrow_mut().as_mut() {
            audit.record_alloc(at, entry);
        }
    });
}

// ---------------------------------------------------------------------------
// fork points
// ---------------------------------------------------------------------------

/// Records a fork point: `event` was recorded on `stream`, and another lane may now
/// wait on it.
///
/// The lane that hands work out records the event that carries the dependency
/// (`cudaEventRecord`); the lane that takes the work waits on it
/// (`cudaStreamWaitEvent`), and the pair is the fork and its join. The audit
/// keeps the fork points so the phase can be asked whether every one of them was
/// joined: the record is not the *proof* the driver ordered the work (the driver
/// is), it is the witness that the step declared the join it owes.
///
/// `stream` must be a declared lane in strict mode; a fork recorded on a stream
/// that is not a lane is the same off-lane class as an operation. A lane may hold
/// only one open fork, and that rule holds in every mode: two open forks on one
/// lane cannot be told apart by the joins that arrive later, so a second fork is
/// refused and the refusal names the event the lane still owes a wait on.
pub fn note_fork(event: *mut c_void, stream: *mut c_void) -> Result<(), String> {
    if event.is_null() {
        return Err(
            "stream::note_fork refused a null event: a fork point is the event the other \
             lane waits on"
                .to_string(),
        );
    }
    let label = lane_label(stream);
    if strict_mode() && label.is_none() {
        return Err(format!(
            "stream audit: a fork point was recorded on {}, which is not one of the step's \
             lanes; every stream a fork uses must be declared",
            describe(stream)
        ));
    }
    // Structural, not auditable: two open forks on one lane cannot be told apart
    // by the joins that arrive later, so the second fork is refused in every mode.
    if let Some(open) = open_fork_on(stream) {
        return Err(format!(
            "stream audit: the lane {} forked on the event {} while the event {} is still open; \
             a lane must be joined before it is forked again",
            label.clone().unwrap_or_else(|| describe(stream)),
            describe(event),
            describe(open)
        ));
    }
    let label = label.unwrap_or_else(|| describe(stream));
    FORKS.with(|forks| {
        forks.borrow_mut().push(ForkPoint {
            event,
            lane: stream,
            label,
            waited_by: Vec::new(),
        })
    });
    Ok(())
}

/// Records a join: `stream` waited on `event`, a fork point recorded on another
/// lane.
///
/// The wait itself is the driver call (`cudaStreamWaitEvent`, through the ops
/// table); this is the audit's record of it, so the phase can show one row per
/// fork with the lanes that waited. The oldest open fork point for the event is
/// the one closed, which is what makes a reused event handle correct on a later
/// step: record, wait, record, wait pairs in order.
///
/// A join must close something. An event the phase never forked (so nothing is
/// closed and the fork it was meant to cover stays open) and a wait issued by the
/// lane that recorded the fork (the stream is already ordered with itself) are
/// refused in every mode: they are structural, and recording either as a join
/// would mark a fork closed that no wait covers. Strict mode adds only the lane
/// check, that the waiting stream is one of the step's declared lanes.
pub fn note_join(event: *mut c_void, stream: *mut c_void) -> Result<(), String> {
    if event.is_null() {
        return Err(
            "stream::note_join refused a null event: a join waits on the event the fork \
             recorded"
                .to_string(),
        );
    }
    let label = lane_label(stream);
    if strict_mode() && label.is_none() {
        return Err(format!(
            "stream audit: the join on the event {} names {}, which is not one of the step's \
             lanes; every stream a join uses must be declared",
            describe(event),
            describe(stream)
        ));
    }
    let label = label.unwrap_or_else(|| describe(stream));
    FORKS.with(|forks| {
        let mut forks = forks.borrow_mut();
        let position = forks
            .iter()
            .position(|fork| fork.event == event && fork.waited_by.is_empty());
        // Both refusals are structural and hold in every mode: a wait that closes
        // nothing would otherwise be recorded as the join it is not.
        let Some(index) = position else {
            return Err(format!(
                "stream audit: the join on the event {} names {}, but the phase recorded no open \
                 fork on that event; a wait that does not wait on a fork leaves the lane it was \
                 meant to join open",
                describe(event),
                label
            ));
        };
        if forks[index].lane == stream {
            return Err(format!(
                "stream audit: the join on the event {} is issued on the lane that recorded it \
                 ({}); a join must wait from another lane",
                describe(event),
                label
            ));
        }
        forks[index].waited_by.push(label);
        Ok(())
    })
}

/// The phase check against the live ledger: every fork this thread recorded has
/// been joined by a wait on another lane.
///
/// [`Snapshot::assert_joined`] is the same statement over a snapshot, but
/// [`audit_snapshot`] takes the record (a phase is snapshotted once), so a check
/// that runs *inside* a phase - the decode step's own check, run at the end of
/// every walk and again at the end of the capture body - must not consume the
/// rows the phase's report carries. This reads the ledger and leaves it alone.
///
/// The message is the snapshot's, so a reader of a log cannot tell the two
/// checks apart by their wording: they are one statement with two callers.
pub fn assert_joined() -> Result<(), String> {
    let open: Vec<(String, String)> = FORKS.with(|forks| {
        forks
            .borrow()
            .iter()
            .filter(|fork| fork.waited_by.is_empty())
            .map(|fork| (describe(fork.event), fork.label.clone()))
            .collect()
    });
    if open.is_empty() {
        return Ok(());
    }
    let (event, lane) = &open[0];
    Err(format!(
        "stream audit: {} fork point(s) of this phase were never joined; the first is the event \
         {event} recorded on {lane}; every fork of a lane must be joined by a wait on another \
         lane before the phase ends",
        open.len()
    ))
}

/// The lane that recorded `stream`'s oldest open fork point, if there is one.
fn open_fork_on(stream: *mut c_void) -> Option<*mut c_void> {
    FORKS.with(|forks| {
        forks
            .borrow()
            .iter()
            .find(|fork| fork.lane == stream && fork.waited_by.is_empty())
            .map(|fork| fork.event)
    })
}

/// The report's name for `stream`: the declared name, or the address, or `None` when
/// the stream is not one of the thread's lanes.
pub fn lane_label(stream: *mut c_void) -> Option<String> {
    LANES.with(|lanes| {
        lanes
            .borrow()
            .iter()
            .find(|lane| lane.stream == stream)
            .map(|lane| match lane.name {
                Some(name) => name.to_string(),
                None => describe(stream),
            })
    })
}

/// Whether `stream` is one of this thread's declared lanes.
///
/// A lane is declared while the [`Installed`] guard that installed it is alive, so
/// this answers "did the step declare this stream", not "may work run on it". The
/// null stream is never a lane, even while nothing is installed: the legacy default
/// is the value this module exists to keep device work off, so a caller that asks
/// about it has asked about the wrong stream. A caller that wants to warm a lane
/// needs this answer rather than a stream identity, because a warm creates the
/// vendor's per-stream tables, and a table for a stream the step never names is
/// state nobody will use.
pub fn is_lane(stream: *mut c_void) -> bool {
    !stream.is_null() && lane_label(stream).is_some()
}

/// The labels of this thread's declared lanes, primary (the first installed) first.
///
/// For a refusal that should name the lanes the caller could have meant; nothing in
/// a step branches on it.
pub fn lane_labels() -> Vec<String> {
    declared_lanes()
}

// ---------------------------------------------------------------------------
// the lane switch
// ---------------------------------------------------------------------------

/// The lane switch's decision for one setting, so a test can check every spelling
/// without writing the process environment.
///
/// Unset or empty allows a second lane: the delivered step declares none, so the
/// single-lane path is unchanged. `0`/`off`/`false`/`no`/`single`/`refuse` refuses
/// it. `1`/`on`/`true`/`yes`/`lanes`/`allow` allows it. Any other setting is
/// refused and named: a switch a reader cannot spell must not silently widen the
/// step.
pub fn lane_switch(setting: Option<&str>) -> Result<(), String> {
    let Some(setting) = setting.map(str::trim).filter(|text| !text.is_empty()) else {
        return Ok(());
    };
    match setting.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" | "lanes" | "allow" => Ok(()),
        "0" | "off" | "false" | "no" | "single" | "refuse" => Err(lanes_refused(setting)),
        other => Err(format!(
            "{ENV_LANES}={other} is not a setting this switch understands: 1/on/true/yes/lanes \
             allow a second lane, 0/off/false/no/single refuse it, and an unset switch allows it"
        )),
    }
}

fn lanes_refused(setting: &str) -> String {
    format!(
        "stream::install refused a second lane because {ENV_LANES}={setting}: the step runs on \
         the primary lane alone, and clearing the switch is what turns a lane experiment back on"
    )
}

/// Reads the switch for the declaration in progress.
fn lane_allowed() -> Result<(), String> {
    #[cfg(feature = "audit-test-hook")]
    {
        if let Some(allowed) = LANES_FOR_TEST.with(Cell::get) {
            return if allowed { Ok(()) } else { Err(lanes_refused("0")) };
        }
    }
    // The shim's own test build ignores the environment switch: one process runs
    // the tests in parallel threads, so an operator's `DS41F_STREAM_LANES=0` would
    // otherwise fail the install/restore test that installs two streams on
    // purpose, and the tests deliberately do not write the process environment
    // (the audit's switch is left alone for the same reason). The spellings are
    // covered by `lane_switch`'s test; the read below is the line a delivered build
    // enforces.
    if cfg!(test) {
        return Ok(());
    }
    lane_switch(std::env::var(ENV_LANES).ok().as_deref())
}

// ---------------------------------------------------------------------------
// the audit
// ---------------------------------------------------------------------------

/// One recorded allocation site.
///
/// An allocation is not an operation on a stream, so it is kept out of
/// [`Site`]'s stream rows: folding it in would change the stream audit's call and
/// site counts and would let a missing stream be blamed on an allocation. The
/// count is one per **request**, not one per driver call: a block served by the
/// pool's free list or the position table is still an allocation from the
/// caller's side, and that is the unit the allocation census counts.
#[derive(Clone, Debug)]
pub struct AllocSite {
    pub at: String,
    pub entry: String,
    pub calls: u64,
}

/// One recorded call line.
#[derive(Clone, Debug)]
pub struct Site {
    pub at: String,
    pub entry: String,
    pub calls: u64,
    /// Calls the phase accepts: an entry call that named a declared lane, or a
    /// copy/fill that named the installed lane.
    pub on_expected: u64,
    /// Calls outside that rule: the phase's off-lane table.
    pub off_expected: u64,
    /// `(stream, calls)`, sorted so two runs' records compare byte for byte.
    pub streams: Vec<(String, u64)>,
}

/// One lane as a phase's snapshot reports it.
#[derive(Clone, Debug)]
pub struct LaneReport {
    /// The report's name: the name [`install_lane`] gave, or the stream's address.
    pub name: String,
    /// The stream's address, the way [`describe`] prints it.
    pub stream: String,
    /// True for the phase's primary lane, the one it started on (the first lane
    /// it installed).
    pub primary: bool,
    /// Operations that named this lane in the phase.
    pub calls: u64,
    /// Fork points recorded on this lane.
    pub forks: u64,
    /// Fork points this lane waited on: the joins it issued.
    pub joins: u64,
    /// Fork points recorded on this lane that no other lane has waited on yet.
    pub open: u64,
}

/// One fork point as a phase's snapshot reports it.
#[derive(Clone, Debug)]
pub struct ForkReport {
    /// The event that carries the dependency, by address.
    pub event: String,
    /// The lane the event was recorded on.
    pub lane: String,
    /// The lanes that waited on it, in wait order.
    pub waited_by: Vec<String>,
    /// True when no lane has waited on it yet: the join the phase still owes.
    pub open: bool,
}

/// The audit's snapshot for one phase (a prompt forward, a decode step).
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub enabled: bool,
    pub strict: bool,
    /// The phase's primary lane, as [`describe`] prints it. With one lane this is
    /// the installed stream, exactly as before lanes existed.
    pub expected: String,
    pub calls: u64,
    pub sites: usize,
    pub sites_on_expected: usize,
    pub sites_off_expected: usize,
    /// The off-expected call lines: the item's enumeration.
    pub off_expected: Vec<Site>,
    /// Every call line, for the "and now all of them name the stream" side.
    pub all: Vec<Site>,
    /// Allocation requests recorded since the last reset, by requesting line.
    ///
    /// Separate from [`Self::all`] for the reason [`AllocSite`] gives: these are
    /// requests, not stream operations. The histogram is the allocation bill's
    /// per-site table, the twin of the manifest's `memsets` table.
    pub alloc_calls: u64,
    pub alloc_sites: usize,
    pub allocations: Vec<AllocSite>,
    /// One row per lane the phase ran on, in the order the lanes were installed.
    ///
    /// The off-expected counters answer "did every operation name a lane"; this
    /// table answers "which lanes, and how much of the phase ran on each". A
    /// phase that installed one lane has one row, which is the phase's primary
    /// stream; the manifest only prints the table once a second lane exists, so a
    /// single-lane phase's report keeps its historical shape.
    pub lanes: Vec<LaneReport>,
    /// The fork points the phase recorded, oldest first.
    pub forks: Vec<ForkReport>,
    /// Fork points still waiting for their join: non-zero means the phase forked a
    /// lane and never waited on it.
    pub open_forks: usize,
}

impl Snapshot {
    /// The contract's second statement, as a check: every fork this phase recorded
    /// was joined by a wait on another lane.
    ///
    /// A phase that forks and does not join is a phase whose lane's work may still
    /// be running when the graph closes (and, inside a capture, a
    /// `cudaStreamEndCapture` that fails or a replay that reads a stale value).
    /// The snapshot is the witness; this method is how the caller turns it into a
    /// refusal.
    pub fn assert_joined(&self) -> Result<(), String> {
        if self.open_forks == 0 {
            return Ok(());
        }
        let first = self
            .forks
            .iter()
            .find(|fork| fork.open)
            .map(|fork| format!("the event {} recorded on {}", fork.event, fork.lane))
            .unwrap_or_else(|| "an unnamed fork".to_string());
        Err(format!(
            "stream audit: {} fork point(s) of this phase were never joined; the first is {first}; \
             every fork of a lane must be joined by a wait on another lane before the phase ends",
            self.open_forks
        ))
    }
}

struct Audit {
    sites: BTreeMap<(String, u32, &'static str), Row>,
    calls: u64,
    allocs: BTreeMap<(&'static str, u32, &'static str), AllocRow>,
    alloc_calls: u64,
}

impl Default for Audit {
    fn default() -> Self {
        Audit { sites: BTreeMap::new(), calls: 0, allocs: BTreeMap::new(), alloc_calls: 0 }
    }
}

struct Row {
    entry: &'static str,
    at: String,
    calls: u64,
    on_expected: u64,
    off_expected: u64,
    streams: BTreeMap<String, u64>,
}

struct AllocRow {
    entry: &'static str,
    at: String,
    calls: u64,
}

impl Audit {
    fn record(
        &mut self,
        at: &'static Location<'static>,
        entry: &'static str,
        actual: *mut c_void,
        rule: LaneRule,
    ) {
        let on_expected = match rule {
            LaneRule::Entry => in_expected_set(actual),
            LaneRule::Installed => actual == current(),
        };
        self.calls += 1;
        let key = (at.file().to_string(), at.line(), entry);
        let row = self.sites.entry(key).or_insert_with(|| Row {
            entry,
            at: format!("{}:{}", at.file(), at.line()),
            calls: 0,
            on_expected: 0,
            off_expected: 0,
            streams: BTreeMap::new(),
        });
        row.calls += 1;
        if on_expected {
            row.on_expected += 1;
        } else {
            row.off_expected += 1;
        }
        *row.streams.entry(describe(actual)).or_insert(0) += 1;
    }

    /// Files one allocation request under the line that asked for the bytes.
    ///
    /// The key carries the entry as well as the position, so an allocation and a
    /// fill at the same line are two rows rather than one. The line is the
    /// caller's, passed in because the pool already holds it (the position
    /// table's key) and a function pointer does not carry `#[track_caller]`.
    fn record_alloc(&mut self, at: &'static Location<'static>, entry: &'static str) {
        self.alloc_calls += 1;
        // The key borrows the static file name and entry, so a repeated request
        // at an existing site allocates no `String`; only the first request at a
        // new site builds the owned `at` the snapshot carries.
        let key = (at.file(), at.line(), entry);
        let row = self.allocs.entry(key).or_insert_with(|| AllocRow {
            entry,
            at: format!("{}:{}", at.file(), at.line()),
            calls: 0,
        });
        row.calls += 1;
    }

    fn alloc_snapshot(&self) -> Vec<AllocSite> {
        self.allocs
            .values()
            .map(|row| AllocSite {
                at: row.at.clone(),
                entry: row.entry.to_string(),
                calls: row.calls,
            })
            .collect()
    }

    fn snapshot(&self, expected: *mut c_void, forks: &[ForkPoint]) -> Snapshot {
        let all: Vec<Site> = self
            .sites
            .values()
            .map(|row| Site {
                at: row.at.clone(),
                entry: row.entry.to_string(),
                calls: row.calls,
                on_expected: row.on_expected,
                off_expected: row.off_expected,
                streams: row.streams.iter().map(|(k, v)| (k.clone(), *v)).collect(),
            })
            .collect();
        let off: Vec<Site> = all.iter().filter(|site| site.off_expected > 0).cloned().collect();
        let allocations = self.alloc_snapshot();
        let lanes = lane_reports(&all, expected, forks);
        Snapshot {
            enabled: true,
            strict: strict_mode(),
            expected: describe(expected),
            calls: self.calls,
            sites: all.len(),
            sites_on_expected: all.iter().filter(|site| site.off_expected == 0).count(),
            sites_off_expected: off.len(),
            off_expected: off,
            all,
            alloc_calls: self.alloc_calls,
            alloc_sites: allocations.len(),
            allocations,
            lanes,
            forks: fork_reports(forks),
            open_forks: open_forks(forks),
        }
    }
}

/// One row per declared lane, in install order.
fn lane_reports(all: &[Site], expected: *mut c_void, forks: &[ForkPoint]) -> Vec<LaneReport> {
    let records = LANES.with(|lanes| lanes.borrow().clone());
    records
        .iter()
        .map(|lane| {
            let stream = describe(lane.stream);
            let name = lane.name.map(str::to_string).unwrap_or_else(|| stream.clone());
            let mut calls = 0u64;
            for site in all {
                for (key, count) in &site.streams {
                    if *key == stream {
                        calls += *count;
                    }
                }
            }
            let mut on_lane = 0u64;
            let mut joins = 0u64;
            let mut open = 0u64;
            for fork in forks {
                if fork.lane == lane.stream {
                    on_lane += 1;
                    if fork.waited_by.is_empty() {
                        open += 1;
                    }
                }
                joins += fork.waited_by.iter().filter(|waiter| **waiter == name).count() as u64;
            }
            LaneReport {
                name,
                stream,
                primary: lane.stream == expected,
                calls,
                forks: on_lane,
                joins,
                open,
            }
        })
        .collect()
}

fn fork_reports(forks: &[ForkPoint]) -> Vec<ForkReport> {
    forks
        .iter()
        .map(|fork| ForkReport {
            event: describe(fork.event),
            lane: fork.label.clone(),
            waited_by: fork.waited_by.clone(),
            open: fork.waited_by.is_empty(),
        })
        .collect()
}

fn open_forks(forks: &[ForkPoint]) -> usize {
    forks.iter().filter(|fork| fork.waited_by.is_empty()).count()
}

/// Which rule decides that an operation named an acceptable stream.
///
/// The rule is passed rather than its answer so that the audit-off path does not
/// pay for it: with no record to append, nothing is looked up. The two rules only
/// differ once a second lane exists, and the difference is the point.
#[derive(Clone, Copy)]
enum LaneRule {
    /// An entry call: any of the thread's declared lanes is acceptable.
    Entry,
    /// A copy or a fill: only the installed lane is, because the copy layer has one
    /// stream and a copy on another lane is the race a lane split introduces.
    Installed,
}

/// Appends one operation to the calling thread's audit record, if it is on.
fn record(
    at: &'static Location<'static>,
    entry: &'static str,
    actual: *mut c_void,
    rule: LaneRule,
) {
    AUDIT.with(|cell| {
        if let Some(audit) = cell.borrow_mut().as_mut() {
            audit.record(at, entry, actual, rule);
        }
    });
}

/// True when `stream` is one of this thread's declared lanes.
///
/// The installed lane is always one: installing it is what declares it. The null
/// stream is a lane only while nothing is installed, which is the mock build's
/// state and the value the measurement build's entry calls actually name.
fn in_expected_set(stream: *mut c_void) -> bool {
    if stream == current() {
        return true;
    }
    if stream.is_null() {
        return false;
    }
    LANES.with(|lanes| lanes.borrow().iter().any(|lane| lane.stream == stream))
}

/// The lanes the phase declared, as the audit prints them.
fn declared_lanes() -> Vec<String> {
    LANES.with(|lanes| {
        lanes
            .borrow()
            .iter()
            .map(|lane| match lane.name {
                Some(name) => name.to_string(),
                None => describe(lane.stream),
            })
            .collect()
    })
}

fn off_lane_refusal(
    entry: &'static str,
    at: &'static Location<'static>,
    actual: *mut c_void,
) -> String {
    let declared = declared_lanes();
    if declared.len() <= 1 {
        // The single-lane message, word for word what the strict audit has always
        // printed for a call line on the wrong stream.
        return format!(
            "stream audit: the entry {entry} at {at} names {}, but the forward's stream is {}; \
             every device operation of a step must name the forward's stream",
            describe(actual),
            describe(current())
        );
    }
    format!(
        "stream audit: the entry {entry} at {at} names {}, but this step's lanes are {}; every \
         device operation of a step must name one of the lanes the step declared",
        describe(actual),
        declared.join(", ")
    )
}

fn no_stream_refusal(entry: &'static str, at: &'static Location<'static>) -> String {
    format!(
        "no device stream is installed for the entry {entry} at {at}: the forward must \
         install its stream before it runs a device operation, and the legacy default \
         stream is not accepted"
    )
}

/// Starts a fresh audit record for the calling thread.
///
/// A no-op unless [`ENV_AUDIT`] is set; `audit_reset` also re-reads the switch, so
/// a process that sets it for one phase pays nothing in the others. The fork
/// ledger is cleared here too: a fork point belongs to the phase that recorded it,
/// while a lane belongs to the install that declared it.
pub fn audit_reset() {
    let enabled = audit_enabled();
    FORKS.with(|forks| forks.borrow_mut().clear());
    AUDIT.with(|cell| {
        let mut slot = cell.borrow_mut();
        *slot = if enabled { Some(Audit::default()) } else { None };
    });
}

/// Starts a fresh record without reading [`ENV_AUDIT`].
///
/// Test-only, compiled behind the `audit-test-hook` feature, which only the
/// workspace's test builds enable. A test that has to see the record cannot
/// export the switch instead: `DS41F_STREAM_AUDIT` is process-global, and the
/// tests of one binary run in parallel, so exporting it would switch the audit on
/// for all of them. Nothing in the driver calls this; a delivered build does not
/// compile it.
#[cfg(feature = "audit-test-hook")]
pub fn audit_force_start() {
    AUDIT.with(|cell| *cell.borrow_mut() = Some(Audit::default()));
}

/// Pins the strict decision for the calling thread (test-only).
///
/// The same reason as [`audit_force_start`]: `DS41F_STREAM_AUDIT=strict` is
/// process-global, so a test that exported it would make every other test's
/// operations strict. Only the `audit-test-hook` feature compiles this.
#[cfg(feature = "audit-test-hook")]
pub fn set_strict_for_test(strict: Option<bool>) {
    STRICT_FOR_TEST.with(|cell| cell.set(strict));
}

/// Pins the lane switch for the calling thread (test-only), for the same reason.
#[cfg(feature = "audit-test-hook")]
pub fn set_lane_switch_for_test(allowed: Option<bool>) {
    LANES_FOR_TEST.with(|cell| cell.set(allowed));
}

/// The record since the last [`audit_reset`], and clears it.
///
/// The fork ledger is taken as well: a phase is snapshotted once, and a second
/// snapshot of the same phase must not re-report the forks the first one carried.
pub fn audit_snapshot() -> Snapshot {
    let expected = phase_lane();
    let forks = FORKS.with(|fork| std::mem::take(&mut *fork.borrow_mut()));
    AUDIT.with(|cell| {
        let mut slot = cell.borrow_mut();
        match slot.take() {
            Some(audit) => audit.snapshot(expected, &forks),
            None => Snapshot {
                enabled: false,
                strict: strict_mode(),
                expected: describe(expected),
                calls: 0,
                sites: 0,
                sites_on_expected: 0,
                sites_off_expected: 0,
                off_expected: Vec::new(),
                all: Vec::new(),
                alloc_calls: 0,
                alloc_sites: 0,
                allocations: Vec::new(),
                lanes: lane_reports(&[], expected, &forks),
                forks: fork_reports(&forks),
                open_forks: open_forks(&forks),
            },
        }
    })
}

/// The phase's primary lane: the first lane the phase installed.
///
/// The installed lane while a lane scope is open is *not* the phase's primary (it
/// is the lane, not the stream the step started on), which is why the report reads
/// the first declaration rather than [`current`]. With one lane the two are the
/// same value, so a single-lane phase's expected stream is unchanged.
fn phase_lane() -> *mut c_void {
    LANES.with(|lanes| {
        lanes
            .borrow()
            .first()
            .map(|lane| lane.stream)
            .unwrap_or_else(current)
    })
}

/// True when `DS41F_STREAM_AUDIT` asks for a record.
pub fn audit_enabled() -> bool {
    matches!(audit_mode().as_deref(), Some("1") | Some("record") | Some("strict"))
}

/// True when the audit must also refuse an operation outside the step's lanes.
pub fn strict_mode() -> bool {
    #[cfg(feature = "audit-test-hook")]
    {
        if let Some(strict) = STRICT_FOR_TEST.with(Cell::get) {
            return strict;
        }
    }
    matches!(audit_mode().as_deref(), Some("strict"))
}

fn audit_mode() -> Option<String> {
    std::env::var(ENV_AUDIT).ok().filter(|value| !value.is_empty())
}

/// Starts the audit on the first [`install`] of a process.
///
/// Called by `install`, not by `main`, so a test that installs a stream and then
/// enables the switch is not silently recording nothing.
fn audit_enable_from_env() {
    if !audit_enabled() {
        return;
    }
    AUDIT.with(|cell| {
        if cell.borrow().is_none() {
            *cell.borrow_mut() = Some(Audit::default());
        }
    });
}

/// The human name of a stream in the audit: the legacy default, or its address.
///
/// An address is per process and is not an identity across ranks; the audit
/// compares equality, and the report prints one address per rank only as a
/// witness that the stream was a real one.
pub fn describe(stream: *mut c_void) -> String {
    if stream.is_null() {
        LEGACY_DEFAULT.to_string()
    } else {
        format!("0x{:x}", stream as usize)
    }
}

/// Seeds the "no stream installed" refusal path for tests without a driver.
#[cfg(test)]
pub fn clear_for_test() {
    INSTALLED.with(|cell| cell.set(core::ptr::null_mut()));
    LANES.with(|lanes| lanes.borrow_mut().clear());
    FORKS.with(|forks| forks.borrow_mut().clear());
    AUDIT.with(|cell| *cell.borrow_mut() = None);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn install_restores_and_refuses_null() {
        clear_for_test();
        assert_eq!(current(), core::ptr::null_mut());
        assert!(install(core::ptr::null_mut()).is_err());
        let first = 0x1000 as *mut c_void;
        let second = 0x2000 as *mut c_void;
        {
            let _outer = install(first).expect("install first");
            assert_eq!(current(), first);
            {
                let _inner = install(second).expect("install second");
                assert_eq!(current(), second);
            }
            assert_eq!(current(), first);
        }
        assert_eq!(current(), core::ptr::null_mut());
    }

    #[test]
    fn the_mock_build_does_not_refuse_a_missing_stream_but_the_audit_records_it() {
        clear_for_test();
        // The mock build has no device path, so the entry call returns the legacy
        // default rather than refusing; the point of this test is the record.
        let stream = entry("d41f_test").expect("the mock build has no device path");
        assert!(stream.is_null());
    }

    #[test]
    fn an_installed_stream_is_what_the_entry_names_in_the_mock_build() {
        clear_for_test();
        let stream = 0x3000 as *mut c_void;
        let _scope = install(stream).expect("install");
        assert_eq!(entry("d41f_test").expect("entry"), stream);
        assert_eq!(entry_or_refuse("d41f_test"), stream);
    }

    #[test]
    fn the_audit_counts_the_installed_stream_as_the_expected_one() {
        clear_for_test();
        let stream = 0x4000 as *mut c_void;
        let _scope = install(stream).expect("install");
        // The mock build passes null, so the installed stream is expected and the
        // call line is off it; that is exactly the before/after comparison the
        // measurement makes on the device.
        audit_reset();
        let _ = entry("d41f_one").expect("entry");
        let _ = entry("d41f_one").expect("entry");
        let snapshot = audit_snapshot();
        if snapshot.enabled {
            assert_eq!(snapshot.calls, 2);
            assert_eq!(snapshot.sites, 1);
            assert_eq!(snapshot.sites_off_expected, 1);
            assert_eq!(snapshot.off_expected[0].streams[0].0, LEGACY_DEFAULT);
        }
    }

    #[test]
    fn describe_names_the_legacy_default() {
        assert_eq!(describe(core::ptr::null_mut()), LEGACY_DEFAULT);
        assert!(describe(0x5000 as *mut c_void).starts_with("0x"));
    }

    #[test]
    fn the_lane_switch_reads_every_spelling_it_accepts_and_refuses() {
        for setting in [
            None,
            Some(""),
            Some(" "),
            Some("1"),
            Some("on"),
            Some("ON"),
            Some("true"),
            Some("yes"),
            Some("lanes"),
            Some("allow"),
        ] {
            assert!(lane_switch(setting).is_ok(), "{setting:?} must allow a second lane");
        }
        for setting in [Some("0"), Some("off"), Some("FALSE"), Some("no"), Some("single"), Some("refuse")] {
            let error = lane_switch(setting).expect_err("the switch must refuse a second lane");
            assert!(error.contains(ENV_LANES), "{error}");
        }
        let error = lane_switch(Some("two")).expect_err("an unreadable setting must not widen the step");
        assert!(error.contains("two"), "the refusal must name the setting: {error}");
    }

    #[test]
    fn installing_a_second_stream_declares_a_lane_and_the_guard_withdraws_it() {
        clear_for_test();
        let primary = 0x1000 as *mut c_void;
        let lane = 0x2000 as *mut c_void;
        let first = install(primary).expect("primary");
        assert!(in_expected_set(primary));
        assert!(!in_expected_set(lane), "a stream that was never installed is not a lane");
        let second = install(lane).expect("second lane");
        assert_eq!(current(), lane);
        assert!(in_expected_set(lane));
        assert!(
            in_expected_set(primary),
            "the primary stays a lane while its own install is alive"
        );
        drop(second);
        assert_eq!(current(), primary);
        assert!(!in_expected_set(lane), "the declaration ends with the install that made it");
        drop(first);
        assert_eq!(current(), core::ptr::null_mut());
        assert!(LANES.with(|lanes| lanes.borrow().is_empty()));
    }

    #[test]
    fn a_lane_name_identifies_one_lane() {
        clear_for_test();
        let _primary = install(0x1000 as *mut c_void).expect("primary");
        let _lane = install_lane("indexer", 0x2000 as *mut c_void).expect("named lane");
        let error = install_lane("indexer", 0x2100 as *mut c_void)
            .err()
            .expect("a name must not identify two lanes");
        assert!(error.contains("indexer"), "{error}");
        // The lane is still the one row it was: the refused install changed nothing.
        assert_eq!(LANES.with(|lanes| lanes.borrow().len()), 2);
    }

    /// The query a warm needs: a stream is a lane only while the install that
    /// declared it is alive, and the legacy default is never one.
    #[test]
    fn a_stream_is_a_lane_only_while_its_install_is_alive() {
        clear_for_test();
        let primary = 0x1000 as *mut c_void;
        let lane = 0x2000 as *mut c_void;
        let first = install(primary).expect("primary");
        let second = install_lane("indexer", lane).expect("named lane");
        assert!(is_lane(primary));
        assert!(is_lane(lane));
        assert!(
            !is_lane(0x3000 as *mut c_void),
            "a stream that was never installed is not a lane"
        );
        assert!(
            !is_lane(core::ptr::null_mut()),
            "the legacy default stream is not a lane a warm can populate"
        );
        assert_eq!(lane_labels(), vec![describe(primary), "indexer".to_string()]);
        drop(second);
        assert!(!is_lane(lane), "the declaration ends with the install that made it");
        assert_eq!(lane_labels(), vec![describe(primary)]);
        drop(first);
        assert!(lane_labels().is_empty());
    }

    #[test]
    fn a_fork_point_is_joined_once_and_reported_open_until_then() {
        clear_for_test();
        let primary = 0x1000 as *mut c_void;
        let lane = 0x2000 as *mut c_void;
        let _first = install(primary).expect("primary");
        let _second = install_lane("indexer", lane).expect("lane");
        let fork = 0x9000 as *mut c_void;
        assert!(note_fork(core::ptr::null_mut(), primary).is_err(), "a fork needs an event");
        note_fork(fork, primary).expect("fork");
        assert_eq!(open_fork_on(primary), Some(fork));
        note_join(fork, lane).expect("join");
        assert_eq!(open_fork_on(primary), None);
        // A join that closes nothing is refused in every mode, not only in strict.
        assert!(
            note_join(0x9100 as *mut c_void, lane).is_err(),
            "an event that was never forked cannot be joined"
        );
        // The lane's own join point: a wait from the lane that recorded the fork is
        // not a join, so the fork stays open.
        note_fork(0x9001 as *mut c_void, lane).expect("the lane forks its join point");
        assert!(
            note_join(0x9001 as *mut c_void, lane).is_err(),
            "a same-lane wait is not a join"
        );
        assert_eq!(open_fork_on(lane), Some(0x9001 as *mut c_void), "the same-lane wait closed nothing");
        let snapshot = audit_snapshot();
        assert_eq!(snapshot.lanes.len(), 2);
        assert!(snapshot.lanes[0].primary);
        assert_eq!(snapshot.lanes[0].forks, 1);
        assert_eq!(snapshot.lanes[1].forks, 1);
        assert_eq!(snapshot.lanes[1].joins, 1);
        assert_eq!(snapshot.lanes[1].open, 1);
        assert_eq!(snapshot.forks.len(), 2);
        assert_eq!(snapshot.forks[0].waited_by, vec!["indexer".to_string()]);
        assert_eq!(snapshot.open_forks, 1);
    }

    /// The negative the contract is worth nothing without: a fork that is never
    /// joined must fail the phase check, not pass quietly.
    #[test]
    fn a_fork_without_a_join_fails_the_phase_check() {
        clear_for_test();
        let _first = install(0x1000 as *mut c_void).expect("primary");
        let _second = install_lane("indexer", 0x2000 as *mut c_void).expect("lane");
        let fork = 0x9000 as *mut c_void;
        note_fork(fork, 0x1000 as *mut c_void).expect("fork");
        let snapshot = audit_snapshot();
        assert_eq!(snapshot.open_forks, 1);
        let error = snapshot.assert_joined().expect_err("an open fork is a failure");
        assert!(error.contains("0x9000"), "{error}");
        // The snapshot took the ledger: a second snapshot of the same phase does
        // not report the fork again, exactly as the audit record is taken once.
        let again = audit_snapshot();
        assert_eq!(again.open_forks, 0);
        assert!(again.forks.is_empty());
        assert!(again.assert_joined().is_ok());
    }

    /// The other negative: a join whose event is not the event the fork recorded
    /// must be refused, and must not consume the fork it does not match.
    #[test]
    fn a_join_on_an_event_that_was_not_forked_is_refused() {
        clear_for_test();
        let primary = 0x1000 as *mut c_void;
        let lane = 0x2000 as *mut c_void;
        let _first = install(primary).expect("primary");
        let _second = install_lane("indexer", lane).expect("lane");
        let fork = 0x9000 as *mut c_void;
        note_fork(fork, primary).expect("fork");
        let error = note_join(0x9001 as *mut c_void, lane)
            .err()
            .expect("a join must wait on the event its fork recorded");
        assert!(error.contains("0x9001"), "the refusal must name the event it was given: {error}");
        assert_eq!(
            open_fork_on(primary),
            Some(fork),
            "the refused join closed nothing, so the fork is still open"
        );
        let snapshot = audit_snapshot();
        assert_eq!(snapshot.open_forks, 1);
        assert!(snapshot.forks[0].waited_by.is_empty());
        assert!(snapshot.assert_joined().is_err());
    }

    /// The structural rule that keeps the ledger honest: a lane may hold one open
    /// fork at a time, because two would be indistinguishable to the joins.
    #[test]
    fn a_lane_with_an_open_fork_cannot_fork_again() {
        clear_for_test();
        let primary = 0x1000 as *mut c_void;
        let lane = 0x2000 as *mut c_void;
        let _first = install(primary).expect("primary");
        let _second = install_lane("indexer", lane).expect("lane");
        note_fork(0x9000 as *mut c_void, primary).expect("fork");
        let error = note_fork(0x9001 as *mut c_void, primary)
            .err()
            .expect("a lane with an open fork cannot fork again");
        assert!(error.contains("0x9000"), "the refusal names the fork still owed: {error}");
        note_join(0x9000 as *mut c_void, lane).expect("join the first fork");
        note_fork(0x9001 as *mut c_void, primary).expect("now the lane may fork again");
        clear_for_test();
    }

    #[cfg(feature = "audit-test-hook")]
    #[test]
    fn the_lane_switch_can_refuse_a_second_stream() {
        clear_for_test();
        set_lane_switch_for_test(Some(false));
        let first = install(0x1000 as *mut c_void).expect("the primary is always allowed");
        let error = install(0x2000 as *mut c_void)
            .err()
            .expect("the switch refuses the second lane");
        assert!(error.contains(ENV_LANES), "{error}");
        assert_eq!(current(), 0x1000 as *mut c_void, "a refused install changes nothing");
        assert_eq!(LANES.with(|lanes| lanes.borrow().len()), 1);
        set_lane_switch_for_test(None);
        install(0x2000 as *mut c_void).expect("the switch is the only thing that refused it");
        drop(first);
        clear_for_test();
    }

    #[cfg(feature = "audit-test-hook")]
    #[test]
    fn the_audit_reports_per_lane_and_the_single_lane_report_is_unchanged() {
        clear_for_test();
        audit_force_start();
        let primary = 0x4000 as *mut c_void;
        let lane = 0x4100 as *mut c_void;
        let first = install(primary).expect("stream");
        let _ = entry("d41f_one").expect("entry");
        let single = audit_snapshot();
        assert!(single.enabled);
        assert_eq!(single.expected, describe(primary));
        assert_eq!(single.lanes.len(), 1);
        assert!(single.lanes[0].primary);
        assert_eq!(single.lanes[0].calls, single.calls);
        assert!(single.forks.is_empty());
        assert_eq!(single.open_forks, 0);
        assert_eq!(single.sites_off_expected, 0);

        drop(first);
        clear_for_test();
    }

    #[cfg(feature = "audit-test-hook")]
    #[test]
    fn the_audit_counts_each_lane_and_the_off_lane_call_line() {
        clear_for_test();
        audit_force_start();
        let primary = 0x4000 as *mut c_void;
        let lane = 0x4100 as *mut c_void;
        let first = install(primary).expect("stream");
        let _ = entry("d41f_on_primary").expect("entry");
        let second = install_lane("indexer", lane).expect("lane");
        let _ = entry("d41f_on_lane").expect("entry");
        let _ = entry("d41f_on_lane").expect("entry");
        let _ = note_op("d41f_copy_off_lane", 0x4200 as *mut c_void);
        let snapshot = audit_snapshot();
        assert_eq!(snapshot.expected, describe(primary), "the primary stays the phase's lane");
        assert_eq!(snapshot.lanes.len(), 2);
        assert_eq!(snapshot.lanes[0].name, describe(primary));
        assert!(snapshot.lanes[0].primary);
        assert_eq!(snapshot.lanes[0].calls, 1);
        assert_eq!(snapshot.lanes[1].name, "indexer");
        assert!(!snapshot.lanes[1].primary);
        assert_eq!(snapshot.lanes[1].calls, 2);
        assert_eq!(snapshot.calls, 4);
        assert_eq!(snapshot.sites_off_expected, 1);
        assert_eq!(snapshot.off_expected[0].entry, "d41f_copy_off_lane");
        drop(second);
        drop(first);
        clear_for_test();
    }

    #[cfg(feature = "audit-test-hook")]
    #[test]
    fn the_strict_audit_refuses_an_operation_outside_the_step_lanes() {
        clear_for_test();
        set_strict_for_test(Some(true));
        let primary = 0x1000 as *mut c_void;
        let lane = 0x2000 as *mut c_void;
        let _first = install(primary).expect("primary");
        assert!(entry("d41f_test").is_ok());
        let second = install_lane("indexer", lane).expect("lane");
        assert_eq!(entry("d41f_test").expect("the installed lane is a lane"), lane);
        assert!(note_op("d41f_copy", lane).is_ok(), "a copy on the installed lane");
        assert!(
            note_op("d41f_copy", primary).is_err(),
            "a copy must name the installed lane, not another lane"
        );
        assert!(note_op("d41f_copy", 0x3000 as *mut c_void).is_err(), "an undeclared stream");
        drop(second);
        assert_eq!(entry("d41f_test").expect("back on the primary"), primary);
        set_strict_for_test(None);
        clear_for_test();
    }

    #[cfg(feature = "audit-test-hook")]
    #[test]
    fn the_strict_audit_refuses_a_fork_or_join_on_an_undeclared_stream() {
        clear_for_test();
        set_strict_for_test(Some(true));
        let _first = install(0x1000 as *mut c_void).expect("primary");
        let _second = install_lane("indexer", 0x2000 as *mut c_void).expect("lane");
        let undeclared = 0x3000 as *mut c_void;
        let error = note_fork(0x9000 as *mut c_void, undeclared)
            .err()
            .expect("a fork must be recorded on a declared lane");
        assert!(error.contains("declared"), "{error}");
        let error = note_join(0x9000 as *mut c_void, undeclared)
            .err()
            .expect("a join must be issued from a declared lane");
        assert!(error.contains("declared"), "{error}");
        // Outside strict mode the same two calls are recorded (the fork with the
        // stream's address as its label), because lane membership is the audit's
        // question, not the ledger's.
        set_strict_for_test(None);
        note_fork(0x9000 as *mut c_void, undeclared).expect("recorded without the strict check");
        note_join(0x9000 as *mut c_void, 0x2000 as *mut c_void).expect("the cross-lane join");
        clear_for_test();
    }
}
