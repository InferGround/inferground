//! The decode step's second lane: the one fork the step has.
//!
//! Why this lane, and why only this one
//! ------------------------------------
//! A decode step is one stream, so every kernel waits for every earlier kernel:
//! the dependency is the stream, not the data. Exactly one place in the step has
//! two branches that depend on the same step and meet again later: the query
//! projection `s10_q_b_proj` and the two indexer steps `i1_indexer_qk_pack` and
//! `i2_indexer_select` all depend only on `s9_q_a_cast`, and they meet again at
//! `s11_attention`, which reads both the projected query and the selection `i2`
//! published. Every other pair of step rows is either in the residual chain or
//! reads the other's product. So this lane is the step's whole overlap
//! opportunity, and the estimate carried for it is 0.16-0.32 ms.
//!
//! The four points
//! ---------------
//! The fork is four calls, wired in `decode40::walk_decode` because that is where
//! the step table's order is walked:
//!
//! 1. [`DecodeLane::fork`], on the primary lane, after `s9` and before `s10`:
//!    records the event that says "everything this layer produced up to `s9` is
//!    queued", and registers it in the shim's fork ledger.
//! 2. [`DecodeLane::join_forward`], on the lane, before `i1`: the lane waits for
//!    that event, which is the join of point 1 and the only reason `i1` may read
//!    what `s9` wrote.
//! 3. [`DecodeLane::record_back`], on the lane, after `i2` and before `s11`:
//!    the lane says its own work is queued.
//! 4. [`DecodeLane::join_back`], on the primary lane, before `s11`: the primary
//!    waits for point 3, so `s11` reads the selection `i2` published and not the
//!    previous layer's.
//!
//! Points 1 and 4 are the primary lane's, points 2 and 3 are the lane's, and the
//! event each pair uses is created once, before the run's capture begins, and
//! reused: the ledger pairs a record with the oldest open wait on that event, so
//! record/wait/record/wait is the shape it expects (see `ds41f_shim::stream`).
//!
//! Why the lane is kernel-only
//! --------------------------
//! The copy layer has one stream ([`crate::cudamem::copy_stream`]), so a copy or a
//! fill issued while this lane is installed would be ordered with the lane and not
//! with the stream the bytes came from: a fill on one lane and a read on another
//! is the silent race a fork can introduce, and it would not show up in the audit
//! at all in an eager step. [`DecodeLane::enter`] therefore opens the shim's
//! kernel-only scope together with the lane install, and the copy and fill
//! primitives refuse inside it (R3). Everything the two indexer steps read from
//! the host is staged on the primary lane *before* point 1, which is what makes
//! the scope true rather than merely asserted.
//!
//! Turning it on, and what is left of the step
//! -------------------------------------------
//! `DS41F_DECODE_FORK` is the switch. Unset, empty, `0`, `off`, `false` and `no`
//! are off, which is the delivered single-lane step: no lane is declared, no event
//! is created, the fork ledger stays empty, and the stream audit's report keeps the
//! shape it has always had. `1`, `on`, `true` and `yes` turn it on. A setting the
//! switch cannot read is refused and named, for the same reason the lane switch
//! refuses one: a switch nobody can spell must not silently change the step.
//!
//! The lane's stream is created by [`DecodeLane::open`], which refuses while a
//! capture is recording (creating a stream during a capture is not allowed), and
//! the lane must be warmed before it is recorded on: [`DecodeLane::fork`] refuses
//! until [`DecodeLane::warm`] has run. The vendor's per-stream barrier table is
//! created on the first gate call and asserts that no capture is active, so a warm
//! that ran inside the recording would either be refused by the vendor or replay
//! its one-time zeroing on every step - the failure R4's negative control proved
//! load-bearing last round.
//!
//! The primary the four points name is not the lane's stream: it is the stream the
//! step is on. [`DecodeLane::open`] binds it to the forward stream, and a capture
//! rebinds it to the stream the capture installed, after that stream is installed
//! and before the walk records its first fork ([`DecodeLane::bind_primary`]). The
//! guard that rebind returns puts the forward stream back when the capture body
//! ends, so the lane never keeps the capture stream's address after the graph
//! destroys the stream. The warm is unaffected: the capture path warms the
//! installed stream (the one that will record), not the stream the lane was opened
//! with.
//!
//! English-only (gate: scripts/check-code-english.sh).

use core::ffi::c_void;

use crate::cudamem;
use crate::lanewarm;
use crate::layer0::{Geo, Weights};

/// The switch. See the module header for the two arms.
pub const ENV_FORK: &str = "DS41F_DECODE_FORK";

/// The name the lane's report rows carry. A 'static literal because two runs'
/// reports are compared row by row.
pub const LANE_NAME: &str = "indexer";

/// The switch's decision for one setting.
///
/// Unset or empty is off: the delivered step is single-lane, and a switch that
/// was never set must not change it. Any other value is either one of the
/// spellings below or a refusal that names the value, so a typo cannot be read as
/// "off" by accident.
pub fn fork_from_value(value: Option<&str>) -> Result<bool, String> {
    let Some(value) = value.map(str::trim).filter(|text| !text.is_empty()) else {
        return Ok(false);
    };
    match value.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" | "fork" => Ok(true),
        "0" | "off" | "false" | "no" | "single" => Ok(false),
        other => Err(format!(
            "{ENV_FORK}={other} is not a setting this switch understands: 1/on/true/yes turn \
             the decode step's second lane on, 0/off/false/no/single are the delivered \
             single-lane step, and an unset switch is off"
        )),
    }
}

/// The step's second lane: a stream declared as a lane, the two events its fork
/// points use, and the guard that keeps the lane declared for the run.
///
/// The lane is created once per run, before any capture begins, and holds its
/// declaration until the run ends. Entering it for a step is a separate, narrower
/// act ([`DecodeLane::enter`]) that installs it as the lane the entry calls name
/// and opens the kernel-only scope; the guard it returns restores the primary
/// lane, so the declaration outlives every step that uses it while the install
/// does not.
pub struct DecodeLane {
    /// The lane's stream.
    lane: *mut c_void,
    /// The stream the step is on now: what the fork point records on and what the
    /// join back waits on. Bound to the forward stream by [`Self::open`], rebound
    /// to the capture stream for the span a capture body records
    /// ([`Self::bind_primary`]), and restored when that body ends.
    primary: core::cell::Cell<*mut c_void>,
    /// The fork point's event: recorded on the primary at point 1, waited on by
    /// the lane at point 2.
    forward: *mut c_void,
    /// The join back's event: recorded on the lane at point 3, waited on by the
    /// primary at point 4.
    back: *mut c_void,
    /// Whether the vendor's per-stream tables were created outside a capture.
    warmed: core::cell::Cell<bool>,
    /// The primary lane installed on top of the lane's declaration.
    restore: Option<ds41f_shim::stream::Installed>,
    /// The lane's declaration.
    declared: Option<ds41f_shim::stream::Installed>,
}

impl DecodeLane {
    /// Opens the step's second lane, or `None` when the switch is off.
    ///
    /// `primary` is the forward stream the step starts on. The lane's stream is
    /// created here, which is why the caller must have reached this before any
    /// capture begins; a call while a capture is recording is refused with that
    /// reason rather than allowed to fail later at the driver. The capture stream
    /// does not exist yet at this point, which is why a capture rebinds the primary
    /// with [`DecodeLane::bind_primary`] instead of naming it here.
    pub fn open(primary: *mut c_void) -> Result<Option<DecodeLane>, String> {
        let enabled = fork_from_value(std::env::var(ENV_FORK).ok().as_deref())?;
        if !enabled {
            return Ok(None);
        }
        Self::create(primary).map(Some)
    }

    /// [`DecodeLane::open`] without the switch, for a caller that has already
    /// decided.
    fn create(primary: *mut c_void) -> Result<DecodeLane, String> {
        if primary.is_null() {
            return Err(
                "decode lane refused: the primary lane is the null stream. A fork joins back to \
                 the stream the step starts on, and the legacy default stream is not one"
                    .to_string(),
            );
        }
        if cudamem::capture_active() {
            return Err(concat!(
                "decode lane refused: a capture is already recording on this thread. The lane's ",
                "stream and its two events must be created before cudaStreamBeginCapture, ",
                "because creating either while recording is not allowed"
            )
            .to_string());
        }
        // The same non-blocking creation the capture stream uses: a blocking
        // stream would carry an implicit dependency on the legacy default stream,
        // which is exactly what a second lane must not have.
        let lane = cudamem::capture_stream_create()?;
        let declared = match ds41f_shim::stream::install_lane(LANE_NAME, lane) {
            Ok(scope) => scope,
            Err(error) => {
                let _ = cudamem::stream_destroy(lane);
                return Err(error);
            }
        };
        // The declaration is the lane's; the install is the primary's. Recording
        // the fork on the primary while the lane stays declared is the whole
        // arrangement, and dropping the two guards in this order (restore, then
        // declared) puts the caller's install back.
        let restore = match ds41f_shim::stream::install(primary) {
            Ok(scope) => scope,
            Err(error) => {
                drop(declared);
                let _ = cudamem::stream_destroy(lane);
                return Err(error);
            }
        };
        let forward = match cudamem::event_new() {
            Ok(event) => event,
            Err(error) => {
                drop(restore);
                drop(declared);
                let _ = cudamem::stream_destroy(lane);
                return Err(error);
            }
        };
        let back = match cudamem::event_new() {
            Ok(event) => event,
            Err(error) => {
                cudamem::event_free(forward);
                drop(restore);
                drop(declared);
                let _ = cudamem::stream_destroy(lane);
                return Err(error);
            }
        };
        Ok(DecodeLane {
            lane,
            primary: core::cell::Cell::new(primary),
            forward,
            back,
            warmed: core::cell::Cell::new(false),
            restore: Some(restore),
            declared: Some(declared),
        })
    }

    /// The lane's stream, the way an operation names it.
    pub fn stream(&self) -> *mut c_void {
        self.lane
    }

    /// Warms the vendor's per-stream tables on this lane, outside any capture.
    ///
    /// This is the call that makes the lane safe to record on: the mega-gate entry
    /// allocates its barrier table on the first call a stream makes and asserts
    /// that no capture is active, so the warm has to run before
    /// `cudaStreamBeginCapture` and on this stream. [`DecodeLane::fork`] refuses
    /// until it has run, which is what keeps the two in the order the vendor
    /// requires instead of in the order a caller happened to write.
    pub fn warm(
        &self,
        geo: &Geo,
        weights: &mut Weights,
        tokens: usize,
    ) -> Result<lanewarm::Warm, String> {
        let warm = lanewarm::warm_lane(geo, weights, self.lane, tokens)?;
        self.warmed.set(true);
        Ok(warm)
    }

    /// Binds the primary to the stream this step is running on, and returns the
    /// guard that puts the previous primary back.
    ///
    /// A capture records on a stream of its own, created and installed by the
    /// capture code after this lane was opened. Every call the capture body makes -
    /// point 1 first - runs on that stream, so the primary has to name it; a lane
    /// left bound to the forward stream fails [`Self::fork`]'s own check with the
    /// two addresses, which is how the first device run refused the fork. The call
    /// site is the start of the capture body: after the capture stream is installed
    /// and before the walk records anything.
    ///
    /// Three refusals, each for a move that would be silent rather than wrong on
    /// its face. The null stream is not a primary (the fork would go to the legacy
    /// default); the lane's own stream is not one either (point 1 and point 2 would
    /// name the same stream, and the ledger refuses a join from the lane that
    /// recorded the fork); and a rebind while a fork is open is refused because
    /// `note_join` accepts a wait from any lane other than the one that recorded
    /// the fork, so point 4 from a new primary would be recorded as the old fork's
    /// join. The last check is also what makes the ledger's identity stable for the
    /// whole fork/join pair.
    pub fn bind_primary(&self, primary: *mut c_void) -> Result<PrimaryBound<'_>, String> {
        if primary.is_null() {
            return Err(concat!(
                "decode lane refused: the primary is the null stream. The fork point and the ",
                "join back are recorded on the step's stream, and the legacy default is not one"
            )
            .to_string());
        }
        if primary == self.lane {
            return Err(format!(
                concat!(
                    "decode lane refused: {} is the lane's own stream; the primary is the ",
                    "stream the fork is recorded on and the join back waits on, which has to ",
                    "be the other side of the fork"
                ),
                ds41f_shim::stream::describe(primary)
            ));
        }
        let current = ds41f_shim::stream::current();
        if current != primary {
            return Err(format!(
                concat!(
                    "decode lane refused: the primary can only be bound to the stream this ",
                    "step is running on {}, but the installed stream is {}"
                ),
                ds41f_shim::stream::describe(primary),
                ds41f_shim::stream::describe(current)
            ));
        }
        // The ledger's join accepts a wait from any lane but the one that recorded
        // the fork. A primary that moved between the two calls would therefore be
        // reported as joined while point 4 waited from a stream the fork was not
        // recorded on; the move is refused instead.
        if let Err(open) = ds41f_shim::stream::assert_joined() {
            return Err(format!(
                "decode lane refused: the primary cannot move while a fork is open: {open}"
            ));
        }
        let previous = self.primary.replace(primary);
        Ok(PrimaryBound { lane: self, previous })
    }

    /// Point 1: records the fork point on the primary lane, after `s9` and before
    /// `s10`.
    ///
    /// The event is recorded first and registered second: the registration is the
    /// ledger's witness of the dependency, and a driver call that failed recorded
    /// nothing and owes nothing.
    pub fn fork(&self) -> Result<(), String> {
        self.require_warm("fork")?;
        let primary = self.primary.get();
        if ds41f_shim::stream::current() != primary {
            return Err(format!(
                "decode lane: the fork must be recorded on the step's primary lane {}, but the \
                 installed lane is {}",
                ds41f_shim::stream::describe(primary),
                ds41f_shim::stream::describe(ds41f_shim::stream::current())
            ));
        }
        cudamem::event_record(self.forward, primary)?;
        ds41f_shim::stream::note_fork(self.forward, primary)
    }

    /// Installs the lane and opens the kernel-only scope for the span points 2-3
    /// run in, and returns the guard that puts the primary lane back.
    pub fn enter(&self) -> Result<LaneScope, String> {
        let install = ds41f_shim::stream::install(self.lane)?;
        let kernel = ds41f_shim::stream::kernel_only();
        Ok(LaneScope { install, kernel })
    }

    /// Point 2: the lane waits on the fork point, before `i1`.
    pub fn join_forward(&self) -> Result<(), String> {
        if ds41f_shim::stream::current() != self.lane {
            return Err(format!(
                "decode lane: the join on the fork point must be issued on the lane {}, but the \
                 installed lane is {}",
                ds41f_shim::stream::describe(self.lane),
                ds41f_shim::stream::describe(ds41f_shim::stream::current())
            ));
        }
        cudamem::stream_wait_event(self.lane, self.forward, 0)
    }

    /// Point 3: the lane records the event the primary waits on before `s11`.
    pub fn record_back(&self) -> Result<(), String> {
        if ds41f_shim::stream::current() != self.lane {
            return Err(format!(
                "decode lane: the join back must be recorded on the lane {}, but the installed \
                 lane is {}",
                ds41f_shim::stream::describe(self.lane),
                ds41f_shim::stream::describe(ds41f_shim::stream::current())
            ));
        }
        cudamem::event_record(self.back, self.lane)?;
        ds41f_shim::stream::note_fork(self.back, self.lane)
    }

    /// Point 4: the primary lane waits on the event recorded at point 3, before
    /// `s11` reads the selection `i2` published.
    pub fn join_back(&self) -> Result<(), String> {
        let primary = self.primary.get();
        if ds41f_shim::stream::current() != primary {
            return Err(format!(
                "decode lane: the join back must be waited on by the step's primary lane {}, but \
                 the installed lane is {}",
                ds41f_shim::stream::describe(primary),
                ds41f_shim::stream::describe(ds41f_shim::stream::current())
            ));
        }
        cudamem::stream_wait_event(primary, self.back, 0)
    }

    /// The shim's phase check, named for the phase it is checking.
    ///
    /// Every fork point this thread recorded must have been joined. Run at the end
    /// of each decode walk and again at the end of the capture body, it is what
    /// turns a deleted join into a refusal instead of a step that reads the
    /// previous layer's selection.
    pub fn assert_joined(&self, phase: &str) -> Result<(), String> {
        ds41f_shim::stream::assert_joined()
            .map_err(|error| format!("decode lane: {phase}: {error}"))
    }

    fn require_warm(&self, what: &str) -> Result<(), String> {
        if self.warmed.get() {
            return Ok(());
        }
        Err(format!(
            "decode lane: the {what} needs the lane to be warmed first. The vendor's mega-gate \
             entry creates its per-stream barrier table on the lane's first call and asserts that \
             no capture is active (vendor/DeepGEMM/csrc/apis/mega_gate.hpp:19-20), so a lane that \
             was never warmed would create that table inside the recording and replay its one-time \
             zeroing on every step. Call DecodeLane::warm before cudaStreamBeginCapture"
        ))
    }

    /// One line for the run's report: the lane, its warmed state, and the two
    /// events it holds. Only a run that opened a lane carries it, so a
    /// single-lane run's manifest keeps its shape.
    pub fn describe(&self) -> String {
        format!(
            "decode lane {LANE_NAME}: stream {}, fork event {}, join event {}, warmed={}",
            ds41f_shim::stream::describe(self.stream()),
            ds41f_shim::stream::describe(self.forward),
            ds41f_shim::stream::describe(self.back),
            self.warmed.get()
        )
    }

    #[cfg(test)]
    /// [`DecodeLane::create`] over caller-supplied handles, so the four points can
    /// be exercised against the fake backend with no driver and no checkpoint.
    pub fn open_for_test(primary: *mut c_void, lane: *mut c_void) -> Result<DecodeLane, String> {
        if primary.is_null() || lane.is_null() {
            return Err("decode lane test: both handles must be non-null".to_string());
        }
        let declared = ds41f_shim::stream::install_lane(LANE_NAME, lane)?;
        let restore = ds41f_shim::stream::install(primary)?;
        let forward = cudamem::event_new()?;
        let back = cudamem::event_new()?;
        Ok(DecodeLane {
            lane,
            primary: core::cell::Cell::new(primary),
            forward,
            back,
            warmed: core::cell::Cell::new(false),
            restore: Some(restore),
            declared: Some(declared),
        })
    }

    #[cfg(test)]
    /// Marks the lane warmed, for a test whose entries are the fake table's.
    pub fn warm_for_test(&self) {
        self.warmed.set(true);
    }
}

/// The guard [`DecodeLane::bind_primary`] returns: dropping it puts the previous
/// primary back.
///
/// The capture stream belongs to the graph handle and is destroyed with it, so
/// the lane must not keep the capture stream's address after the body that
/// recorded on it ends. The one caller binds at the start of a capture body and
/// drops this guard when the body returns; a body that aborted with a fork still
/// open ends the run, so the restore cannot be followed by a join that would
/// pair the open fork with the new stream. [`DecodeLane::bind_primary`] is the
/// check that keeps a *move between a fork and its join* out of the first place;
/// this guard only undoes a binding that outlived the body it was made for.
pub struct PrimaryBound<'a> {
    lane: &'a DecodeLane,
    previous: *mut c_void,
}

impl Drop for PrimaryBound<'_> {
    fn drop(&mut self) {
        self.lane.primary.set(self.previous);
    }
}

impl Drop for DecodeLane {
    fn drop(&mut self) {
        // The lane's work is ordered before the destroy by the caller's last join;
        // the synchronise is what makes the destroy safe.
        let _ = cudamem::event_sync(self.back);
        drop(self.restore.take());
        drop(self.declared.take());
        if !self.lane.is_null() {
            let _ = cudamem::stream_synchronize(self.lane);
            let _ = cudamem::stream_destroy(self.lane);
        }
        if !self.forward.is_null() {
            cudamem::event_free(self.forward);
        }
        if !self.back.is_null() {
            cudamem::event_free(self.back);
        }
    }
}

/// The span points 2-3 run in: the lane installed, and the copy layer refused.
///
/// Both halves are statements of the same fact (this span is kernel-only), so
/// they are one guard: a caller cannot have the lane without the refusal, which
/// is what keeps a copy from being added to these steps without the run saying so.
pub struct LaneScope {
    /// Dropping this restores the primary lane; nothing reads it.
    #[allow(dead_code)]
    install: ds41f_shim::stream::Installed,
    /// Dropping this closes the kernel-only scope; nothing reads it.
    #[allow(dead_code)]
    kernel: ds41f_shim::stream::KernelOnly,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layer0::Buffer;

    fn primary() -> *mut c_void {
        0x1000 as *mut c_void
    }

    fn lane() -> *mut c_void {
        0x2000 as *mut c_void
    }

    /// The switch: off unless a caller asks, a named value for every spelling, and
    /// a refusal with the value in it for anything else.
    #[test]
    fn the_fork_switch_is_off_by_default_and_refuses_what_it_cannot_read() {
        for value in [
            None,
            Some(""),
            Some("0"),
            Some("off"),
            Some("false"),
            Some("no"),
            Some("single"),
        ] {
            assert!(!fork_from_value(value).expect("off"), "{value:?}");
        }
        for value in [Some("1"), Some("on"), Some("true"), Some("yes"), Some("fork")] {
            assert!(fork_from_value(value).expect("on"), "{value:?}");
        }
        let error = fork_from_value(Some("ture")).expect_err("a misspelt switch is refused");
        assert!(error.contains("ture"), "{error}");
        assert!(error.contains(ENV_FORK), "{error}");
    }

    /// The four points on the fake backend: two fork rows, one join each, and the
    /// phase check satisfied. This is the positive control the three negative ones
    /// below are read against.
    #[test]
    fn the_four_points_record_two_fork_rows_that_are_each_joined_once() {
        let _device = cudamem::fake::enter_device();
        cudamem::fake::reset();
        let _primary = ds41f_shim::stream::install(primary()).expect("the primary lane");
        ds41f_shim::stream::audit_reset();
        let lane = DecodeLane::open_for_test(primary(), lane()).expect("the lane");
        lane.warm_for_test();
        // Point 1, on the primary.
        lane.fork().expect("point 1");
        // Points 2 and 3, in the lane scope.
        let scope = lane.enter().expect("the lane scope");
        lane.join_forward().expect("point 2");
        lane.record_back().expect("point 3");
        drop(scope);
        // Point 4, back on the primary.
        lane.join_back().expect("point 4");
        lane.assert_joined("the four points").expect("every fork is joined");
        let snapshot = ds41f_shim::stream::audit_snapshot();
        assert_eq!(snapshot.forks.len(), 2, "one fork per direction");
        assert_eq!(snapshot.open_forks, 0, "both are joined");
        let lane_row = snapshot
            .lanes
            .iter()
            .find(|row| row.name == LANE_NAME)
            .expect("the lane is in the report");
        assert_eq!(lane_row.forks, 1, "point 3 is a fork on the lane");
        assert_eq!(lane_row.joins, 1, "point 2 is the lane's join");
        let primary_row = snapshot
            .lanes
            .iter()
            .find(|row| row.primary)
            .expect("the primary is in the report");
        assert_eq!(primary_row.forks, 1, "point 1 is a fork on the primary");
        assert_eq!(primary_row.joins, 1, "point 4 is the primary's join");
    }

    /// R1/R2's local arm: delete point 4 and the phase check names the event that
    /// was left open. The device red lines (the token and logits comparison, and
    /// the driver's cudaStreamEndCapture) need a device run; what runs here is the
    /// check the step calls on itself.
    #[test]
    fn a_deleted_join_back_leaves_the_fork_open_and_the_check_says_so() {
        let _device = cudamem::fake::enter_device();
        cudamem::fake::reset();
        let _primary = ds41f_shim::stream::install(primary()).expect("the primary lane");
        ds41f_shim::stream::audit_reset();
        let lane = DecodeLane::open_for_test(primary(), lane()).expect("the lane");
        lane.warm_for_test();
        lane.fork().expect("point 1");
        let scope = lane.enter().expect("the lane scope");
        lane.join_forward().expect("point 2");
        lane.record_back().expect("point 3");
        drop(scope);
        // Point 4 is deleted on purpose. The phase check is the gate that has to
        // bite; without it the step would read the previous layer's selection.
        let error = lane.assert_joined("the capture body").expect_err("an open fork");
        assert!(error.contains("never joined"), "{error}");
        assert!(error.contains("1 fork point(s)"), "{error}");
        assert!(error.contains("recorded on"), "{error}");
        let snapshot = ds41f_shim::stream::audit_snapshot();
        assert_eq!(snapshot.open_forks, 1, "the missing join is the open one");
        assert!(snapshot.assert_joined().is_err());
    }

    /// R3: a fill inside the lane scope is refused, and the same fill outside it
    /// succeeds. The second half is what makes the first a gate rather than a
    /// property of the fake backend.
    #[test]
    fn a_copy_or_a_fill_inside_a_lane_scope_is_refused() {
        let _device = cudamem::fake::enter_device();
        cudamem::fake::reset();
        let _primary = ds41f_shim::stream::install(primary()).expect("the primary lane");
        let lane = DecodeLane::open_for_test(primary(), lane()).expect("the lane");
        lane.warm_for_test();
        let buffer = Buffer::zeros(&[64], ds41f_sys::abi::dtype::I32);
        let at = core::panic::Location::caller();
        let scope = lane.enter().expect("the lane scope");
        let mut buffer = buffer;
        let refused = buffer
            .clear_at(at)
            .expect_err("a fill inside a lane scope must be refused");
        assert!(refused.contains("lane scope"), "{refused}");
        assert!(refused.contains("kernel-only"), "{refused}");
        drop(scope);
        buffer.clear_at(at).expect("the same fill outside the scope");
    }

    /// R4's local arm: a fork before the warm is refused, with the vendor site in
    /// the message. The device half of R4 (no graph at all without the warm) was
    /// proven by the previous round's negative control.
    #[test]
    fn a_fork_before_the_warm_is_refused() {
        let _device = cudamem::fake::enter_device();
        cudamem::fake::reset();
        let _primary = ds41f_shim::stream::install(primary()).expect("the primary lane");
        let lane = DecodeLane::open_for_test(primary(), lane()).expect("the lane");
        let error = lane.fork().expect_err("an unwarmed lane cannot be recorded on");
        assert!(error.contains("warmed"), "{error}");
        assert!(error.contains("mega_gate.hpp"), "{error}");
        lane.warm_for_test();
        lane.fork().expect("a warmed lane forks");
    }

    /// The lane cannot be created inside a recording: the stream and the two
    /// events have to exist before cudaStreamBeginCapture, and the refusal names
    /// that instead of letting the driver fail later.
    #[test]
    fn a_lane_cannot_be_created_inside_a_capture() {
        let _device = cudamem::fake::enter_device();
        cudamem::fake::reset();
        let _primary = ds41f_shim::stream::install(primary()).expect("the primary lane");
        cudamem::set_thread_capturing(true);
        let error = match DecodeLane::create(primary()) {
            Ok(_) => panic!("a lane must not be created inside a recording"),
            Err(error) => error,
        };
        cudamem::set_thread_capturing(false);
        assert!(error.contains("before cudaStreamBeginCapture"), "{error}");
    }

    /// The shape the "off is unchanged" requirement is read as: with the switch
    /// off nothing is declared, so the audit's lane table stays the one row it has
    /// always had, the fork table is empty, and the assertion sentence is the
    /// single-lane one.
    #[test]
    fn the_switch_off_declares_no_lane_and_leaves_the_audit_shape_alone() {
        let _device = cudamem::fake::enter_device();
        cudamem::fake::reset();
        let _primary = ds41f_shim::stream::install(primary()).expect("the primary lane");
        ds41f_shim::stream::audit_reset();
        assert!(DecodeLane::open(primary()).expect("the switch is off").is_none());
        let snapshot = ds41f_shim::stream::audit_snapshot();
        assert_eq!(snapshot.lanes.len(), 1, "one lane");
        assert!(snapshot.lanes[0].primary);
        assert!(snapshot.forks.is_empty(), "no fork rows");
        assert_eq!(snapshot.open_forks, 0);
    }

    /// The rebind's three claims, on the fake backend: with the capture stream
    /// installed but the lane still bound to the forward stream the fork refuses
    /// with the two addresses the device run reported; after the rebind the same
    /// point 1 records on the capture stream; and a second rebind while that fork
    /// is open is refused, because `note_join` would otherwise accept the join
    /// from the new primary as the old fork's. The guard then puts the forward
    /// stream back, which the last refusal shows (the installed stream is still
    /// the capture stream; the primary is the forward one again).
    ///
    /// The middle claim is the silent-failure window; removing the
    /// `assert_joined` refusal in `bind_primary` turns this test red.
    #[test]
    fn a_rebound_primary_carries_the_fork_and_cannot_move_while_a_fork_is_open() {
        let _device = cudamem::fake::enter_device();
        cudamem::fake::reset();
        let _forward = ds41f_shim::stream::install(primary()).expect("the forward lane");
        ds41f_shim::stream::audit_reset();
        let lane = DecodeLane::open_for_test(primary(), lane()).expect("the lane");
        lane.warm_for_test();
        let capture = 0x3000 as *mut c_void;
        let other = 0x4000 as *mut c_void;
        let _capture =
            ds41f_shim::stream::install(capture).expect("the capture stream is installed");
        let expected = format!(
            "primary lane {}, but the installed lane is {}",
            ds41f_shim::stream::describe(primary()),
            ds41f_shim::stream::describe(capture)
        );
        // The device run's refusal, reproduced: the installed stream is the
        // capture stream, the lane's primary is still the forward stream, and the
        // fork says so with the two addresses.
        let stale = lane.fork().expect_err("the forward primary is not the capture stream");
        assert!(stale.contains(&expected), "{stale}");
        // The binding the capture body makes: after it, point 1 is recorded on the
        // capture stream and the check passes.
        let bound = lane
            .bind_primary(capture)
            .expect("bind the capture stream");
        lane.fork().expect("point 1 is on the rebound primary");
        // A second binding while that fork is open would let the join arrive from
        // a different lane and still be recorded as this fork's. It is refused.
        let _other = ds41f_shim::stream::install(other).expect("another stream");
        let error = match lane.bind_primary(other) {
            Ok(_) => panic!("an open fork cannot be moved to another primary"),
            Err(error) => error,
        };
        assert!(error.contains("fork is open"), "{error}");
        drop(_other);
        // The rest of the pair, on the streams the four points name.
        let scope = lane.enter().expect("the lane scope");
        lane.join_forward().expect("point 2");
        lane.record_back().expect("point 3");
        drop(scope);
        lane.join_back().expect("point 4");
        lane.assert_joined("the four points").expect("joined");
        // The guard restores the forward stream: the installed stream is still the
        // capture stream, so the same refusal names the forward stream again.
        drop(bound);
        let restored = lane
            .fork()
            .expect_err("the guard restored the forward primary");
        assert!(restored.contains(&expected), "{restored}");
    }
}
