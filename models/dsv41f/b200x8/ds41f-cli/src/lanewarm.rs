//! Warming a lane: the vendor's per-stream tables, created before any capture.
//!
//! Why a warm exists at all
//! -----------------------
//! Two vendor kernels of a decode step keep state keyed by the stream they run on, and
//! create it on the first call that stream makes. The mega-gate entry allocates a barrier
//! table (`vendor/DeepGEMM/csrc/apis/mega_gate.hpp:13-26`) and the mega-mHC entry a
//! split-barrier table (`mega_mhc.hpp:26-38`); each allocation asserts that no
//! capture is active (`mega_gate.hpp:20`, `mega_mhc.hpp:33`), because what it creates
//! is a zeroed tensor whose write would become a graph node. The vendor's own comment
//! says the reason: warm each stream before capture so the one-time zeroing is not
//! replayed with the graph (`mega_gate.hpp:19`).
//!
//! Why it is per lane, and why it is the one prerequisite that can be silently wrong:
//! every other prerequisite of a two-lane step fails on its own - a stream that was
//! never declared is refused by the entry, a copy on the wrong lane is refused by
//! [`crate::copystage`], a fork without a join fails the audit. A per-stream table
//! that does not exist yet fails only at the vendor assertion, and if that assertion
//! ever stops firing the recording contains the zeroing and replays it on every step:
//! the step still runs and its numbers move. Warming is therefore a call a lane's
//! owner makes on purpose, on that lane's stream, before `cudaStreamBeginCapture` -
//! not something the capture path can do for itself.
//!
//! The guard, and the fact behind it
//! ---------------------------------
//! [`warm_lane`] refuses when a capture is active on this thread and says so, rather
//! than running the entries and hoping. The fact is [`cudamem::capture_active`], the
//! same thread-local that [`cudamem::capture_begin`] sets and that the copy layer, the
//! decode step and the graph probes all branch on: this tree begins a capture in
//! exactly one place, so there is one answer to the question and no second copy of
//! it. A warm that ran inside a recording would either be refused by the vendor
//! (loud, and the capture is lost) or, on a vendor that did not assert, record the
//! one-time zeroing into the graph.
//!
//! What is warmed, and what is not
//! ------------------------------
//! [`WARMED`] lists the vendor entries whose kernels keep per-stream state and that
//! this tree binds; [`UNBOUND`] lists the ones that keep it but have no `d41f_*`
//! entry, with the vendor site and the reason. The second list is part of the
//! contract, not a note: a warm that silently skipped an entry would be the same class
//! of omission it exists to prevent, so the list is returned in the report
//! ([`Warm::describe`]) and pinned by a test. Binding one of those entries means
//! moving its row into [`WARMED`] and adding its call to [`warm_lane`]; the array
//! there is sized by `WARMED.len()`, so a name cannot be added without a call.
//!
//! Turning it on
//! -------------
//! Nothing in the delivered step calls [`warm_lane`]: a single-lane forward has no
//! second lane to warm and its own stream is warmed by its first gate call. The call
//! sites are the capture arms this tree already gates - `DS41F_WARM_CAPTURE_GATE` in the
//! prefill capture and in the two decode capture arms - so warming costs no new switch
//! and no new environment variable. The only switch that can refuse a lane at all is the
//! lane switch in [`ds41f_shim::stream`], which is not this module's.
//!
//! The enumeration, and its two exclusions
//! ---------------------------------------
//! Four vendor sites keep state keyed by the current stream (`grep -rn by_stream
//! vendor/DeepGEMM/csrc`): the two above, the FP8 cast-with-clamp epilogue's ready flag
//! (`jit_kernels/impls/epilogue_class.hpp:73-83`) and the sparse MQA-logits workspace
//! (`apis/attention.hpp:282-299`). The last two are unreachable from this port and are
//! therefore not in the table: the epilogue's flag is created only when a call passes a
//! `clamped_count`, and no `d41f_*` entry does (`fp8_fp4_mega_moe` has no such parameter,
//! `apis/mega_moe.hpp:155-170`), while the sparse-logits workspace belongs to
//! `fp8_mqa_logits`, which the port does not bind - the indexer is the TileLang pair in
//! `csrc/w6_indexer_ops.cpp`. So the bound set is one entry and the unbound set is one,
//! and both are stated rather than assumed.
//!
//! English-only (gate: scripts/check-code-english.sh).

use core::ffi::c_void;
use std::time::Instant;

use crate::cudamem;
use crate::layer0::{self, Geo, Weights};

/// The vendor entries a lane warm exercises, in order, by C symbol.
///
/// One row per bound entry: the name is what a report prints and what
/// [`warm_lane`]'s table has to agree with.
pub const WARMED: &[&str] = &["d41f_moe_gate"];

/// A vendor entry that keeps per-stream state and has no `d41f_*` binding here.
pub struct Unbound {
    /// The vendor kernel's name.
    pub entry: &'static str,
    /// Where the vendor allocates the table and asserts the capture is off.
    pub site: &'static str,
    /// Why this tree has no entry that calls it, and what that means for a warm.
    pub why: &'static str,
}

/// The per-stream entries this tree does not bind.
///
/// The port's mHC path is the six TileLang entries (`csrc/mhc_ops.cpp`),
/// which keep no per-stream state, and DeepGEMM's fused `mega_mhc` is registered only
/// for Python (`vendor/DeepGEMM/csrc/python_api.cpp:47`), so no `d41f_*` entry reaches
/// it and no step of this port can call it. Its barrier table is therefore not
/// warmable here and not needed here: the day an entry binds it, the row moves to
/// [`WARMED`].
pub const UNBOUND: &[Unbound] = &[Unbound {
    entry: "mega_mhc",
    site: "vendor/DeepGEMM/csrc/apis/mega_mhc.hpp:26-38, the split-barrier table and the capture assertion at line 33",
    why: "no d41f_* binding: the port calls the six TileLang mHC entries, and DeepGEMM's fused mega_mhc is registered for Python only (vendor/DeepGEMM/csrc/python_api.cpp:47)",
}];
/// What one lane warm did.
#[derive(Clone, Debug)]
pub struct Warm {
    /// The lane's report name: the name its install declared, or its address.
    pub lane: String,
    /// The entries that ran, in order.
    pub entries: Vec<&'static str>,
    /// Wall time of the warm, including the closing device synchronise.
    pub ms: f64,
}

impl Warm {
    /// One line for a run's report: what ran, on which lane, and what could not.
    ///
    /// The entries that could not be warmed are named with the vendor site and the
    /// reason, in the same line: a reader of a device report has to be able to see the
    /// gap without opening the source, and a warm that reported only what it did would
    /// read as a warm that covered everything.
    pub fn describe(&self) -> String {
        let mut text = format!(
            "lane {}: warmed {} entr{} ({}) in {:.3} ms",
            self.lane,
            self.entries.len(),
            if self.entries.len() == 1 { "y" } else { "ies" },
            self.entries.join(", "),
            self.ms
        );
        for row in UNBOUND {
            text.push_str(&format!(
                "; not warmed: {} at {} ({})",
                row.entry, row.site, row.why
            ));
        }
        text
    }
}

/// One vendor entry and the call that exercises it on the installed lane.
type Entry<'a> = (&'static str, &'a mut dyn FnMut(usize) -> Result<(), String>);

/// Exercises every bound per-stream vendor entry once on `lane`, outside a capture.
///
/// This is the one call a lane's owner makes before capturing a step that runs part
/// of itself on that lane. It installs the lane for the duration (the entries name the
/// installed stream, so this is what makes them run on *this* lane), calls each entry
/// in [`WARMED`] with `tokens`, synchronises so the vendor's one-time zeroing is
/// complete, and restores whatever lane the caller had installed.
///
/// `tokens` is the captured step's token count: the values the gate computes are
/// irrelevant, but the call is a real one and its shape is the shape the first captured
/// call will have.
///
/// Refused, with the reason: a capture that is already recording on this thread (the
/// one this module exists for), the null stream, a stream that is not one of this
/// thread's declared lanes, and zero tokens.
pub fn warm_lane(
    geo: &Geo,
    weights: &mut Weights,
    lane: *mut c_void,
    tokens: usize,
) -> Result<Warm, String> {
    let mut gate = |tokens: usize| layer0::warm_moe_gate(geo, weights, tokens);
    // The length is `WARMED`'s, so a name cannot be added to the list without the
    // call that exercises it: this literal would no longer have the right length.
    let mut entries: [Entry<'_>; WARMED.len()] = [("d41f_moe_gate", &mut gate)];
    warm_on(lane, tokens, &mut entries)
}

/// [`warm_lane`]'s body, over an explicit entry table.
///
/// The table is a parameter so a test can exercise the guard and the lane scope with
/// entries that record what they saw, without a checkpoint or a device: the guards and
/// the scope are the part a host test can prove, and the entries are the part only the
/// device can.
fn warm_on(
    lane: *mut c_void,
    tokens: usize,
    entries: &mut [Entry<'_>],
) -> Result<Warm, String> {
    if cudamem::capture_active() {
        return Err(refusal_inside_capture(lane));
    }
    if lane.is_null() {
        return Err(concat!(
            "lane warm refused: the lane is the null stream, which is the legacy default and ",
            "not a lane. A warm creates per-stream vendor state, and the legacy default is the ",
            "stream this port keeps device work off; pass the stream the lane was declared with"
        )
        .to_string());
    }
    if !ds41f_shim::stream::is_lane(lane) {
        return Err(refusal_not_a_lane(lane));
    }
    if tokens == 0 {
        return Err(concat!(
            "lane warm refused: a warm needs at least one token. The gate entry is called for ",
            "real and its shape is the captured call's shape, so a zero-row call would warm the ",
            "stream with an operand the capture never uses"
        )
        .to_string());
    }
    let name = ds41f_shim::stream::lane_label(lane)
        .unwrap_or_else(|| ds41f_shim::stream::describe(lane));
    let previous = ds41f_shim::stream::current();
    // A declared lane, so this install declares nothing new; it only makes the lane the
    // one the entry calls name, and its guard restores the caller's lane.
    let scope = ds41f_shim::stream::install(lane)?;
    let started = Instant::now();
    let mut ran = Vec::with_capacity(entries.len());
    for (entry, run) in entries.iter_mut() {
        if let Err(error) = run(tokens) {
            drop(scope);
            return Err(format!(
                "lane warm: the vendor entry {entry} refused on the lane {name}: {error}"
            ));
        }
        ran.push(*entry);
    }
    // The one-time zeroing must be complete before the caller begins the capture: a
    // write still in flight when the recording starts is a write the graph records.
    let synced = cudamem::device_sync();
    let ms = started.elapsed().as_secs_f64() * 1e3;
    drop(scope);
    debug_assert_eq!(
        ds41f_shim::stream::current(),
        previous,
        "a lane warm must leave the caller's lane installed"
    );
    synced.map_err(|error| {
        format!("lane warm: the lane {name} could not be synchronised after the warm: {error}")
    })?;
    Ok(Warm { lane: name, entries: ran, ms })
}

/// The refusal the module exists for: a warm inside a recording.
///
/// It names the vendor site, because the operator's next question is which call would
/// have created what, and it says where the warm belongs, because "refused" without
/// "call it earlier" leaves the run where it was.
fn refusal_inside_capture(lane: *mut c_void) -> String {
    format!(
        concat!(
            "lane warm refused: a capture is already recording on this thread, so warming the ",
            "lane {} now would create the vendor's per-stream tables inside the recording. The ",
            "mega-gate entry allocates a per-stream score-barrier table on its first call and ",
            "asserts that no capture is active (vendor/DeepGEMM/csrc/apis/mega_gate.hpp:19-20), ",
            "and the mega-mHC entry does the same (mega_mhc.hpp:32-33); a creation a recording ",
            "contained would replay the one-time zeroing on every step, which changes the ",
            "numbers instead of the time. Warm the lane before cudaStreamBeginCapture, on the ",
            "stream the capture will use"
        ),
        ds41f_shim::stream::describe(lane)
    )
}

/// The refusal for a stream the step never declared.
fn refusal_not_a_lane(lane: *mut c_void) -> String {
    let declared = ds41f_shim::stream::lane_labels();
    let declared = if declared.is_empty() { "none".to_string() } else { declared.join(", ") };
    format!(
        concat!(
            "lane warm refused: {} is not one of this thread's declared lanes (declared: {}). ",
            "A warm populates the vendor's per-stream state for a lane the step already ",
            "declared, so the stream has to be the one the install handed out; warming a ",
            "stream the step never names would create a table nothing on that lane reads"
        ),
        ds41f_shim::stream::describe(lane),
        declared
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::{Cell, RefCell};

    const PRIMARY: *mut c_void = 0x1000 as *mut c_void;
    const LANE: *mut c_void = 0x2000 as *mut c_void;

    /// What the test entries saw. `Cell`/`RefCell` so two entries can share one
    /// recorder: the table borrows each closure mutably, and each closure borrows
    /// the recorder immutably.
    #[derive(Default)]
    struct Recorder {
        calls: Cell<usize>,
        lanes: RefCell<Vec<*mut c_void>>,
    }

    impl Recorder {
        /// Records one entry call and the lane it ran on.
        fn note(&self) {
            self.calls.set(self.calls.get() + 1);
            self.lanes.borrow_mut().push(ds41f_shim::stream::current());
        }

        fn calls(&self) -> usize {
            self.calls.get()
        }

        fn lanes(&self) -> Vec<*mut c_void> {
            self.lanes.borrow().clone()
        }
    }

    #[test]
    fn a_capture_refuses_the_warm_before_any_entry_runs() {
        let _primary = ds41f_shim::stream::install(PRIMARY).expect("primary lane");
        cudamem::set_thread_capturing(true);
        let recorder = Recorder::default();
        let result = {
            let mut entry = |_tokens: usize| {
                recorder.note();
                Ok(())
            };
            let mut table: [Entry<'_>; 1] = [("recorder", &mut entry)];
            warm_on(PRIMARY, 1, &mut table)
        };
        cudamem::set_thread_capturing(false);
        let error = result.expect_err("a warm inside a capture must be refused");
        assert!(
            error.contains("capture is already recording"),
            "the refusal must say the call was inside a capture: {error}"
        );
        assert!(
            error.contains("mega_gate.hpp:19-20"),
            "the refusal must name the vendor site whose allocation it protects: {error}"
        );
        assert!(
            error.contains("cudaStreamBeginCapture"),
            "the refusal must say where the warm belongs: {error}"
        );
        assert_eq!(
            recorder.calls(),
            0,
            "the guard comes first: no vendor entry may run inside the recording"
        );
    }

    #[test]
    fn a_stream_the_step_never_declared_is_not_warmable() {
        let _primary = ds41f_shim::stream::install(PRIMARY).expect("primary lane");
        let recorder = Recorder::default();
        let undeclared = 0x3000 as *mut c_void;
        let result = {
            let mut entry = |_tokens: usize| {
                recorder.note();
                Ok(())
            };
            let mut table: [Entry<'_>; 1] = [("recorder", &mut entry)];
            warm_on(undeclared, 1, &mut table)
        };
        let error = result.expect_err("an undeclared stream is not a lane");
        assert!(error.contains("not one of this thread's declared lanes"), "{error}");
        assert!(
            error.contains(&ds41f_shim::stream::describe(PRIMARY)),
            "the refusal must name the lanes the caller could have meant: {error}"
        );
        assert_eq!(recorder.calls(), 0);
    }

    #[test]
    fn the_legacy_default_and_a_zero_token_warm_are_refused() {
        let _primary = ds41f_shim::stream::install(PRIMARY).expect("primary lane");
        let recorder = Recorder::default();
        let mut entry = |_tokens: usize| {
            recorder.note();
            Ok(())
        };
        let mut table: [Entry<'_>; 1] = [("recorder", &mut entry)];
        let null = warm_on(core::ptr::null_mut(), 1, &mut table)
            .expect_err("the legacy default is not a lane");
        assert!(null.contains("legacy default"), "{null}");
        let zero = warm_on(PRIMARY, 0, &mut table).expect_err("a zero-token warm is refused");
        assert!(zero.contains("at least one token"), "{zero}");
        assert_eq!(recorder.calls(), 0);
    }

    /// The scope: every entry runs with the lane installed, and the caller's lane is
    /// back when the call returns, whichever lane the caller was on.
    #[test]
    fn every_entry_runs_on_the_lane_and_the_callers_lane_is_restored() {
        let primary_scope = ds41f_shim::stream::install(PRIMARY).expect("primary lane");
        // Declared under a name, and the declaration stays alive: dropping its guard is
        // what withdraws a lane.
        let _lane_scope =
            ds41f_shim::stream::install_lane("indexer", LANE).expect("named lane");
        // The caller is on the primary lane again, with both lanes declared.
        let caller_scope = ds41f_shim::stream::install(PRIMARY).expect("primary again");
        assert_eq!(ds41f_shim::stream::current(), PRIMARY);
        let recorder = Recorder::default();
        let warm = {
            let mut first = |_tokens: usize| {
                recorder.note();
                Ok(())
            };
            let mut second = |_tokens: usize| {
                recorder.note();
                Ok(())
            };
            let mut table: [Entry<'_>; 2] = [("first", &mut first), ("second", &mut second)];
            warm_on(LANE, 7, &mut table)
        }
        .expect("a declared lane outside a capture is warmable");
        assert_eq!(
            ds41f_shim::stream::current(),
            PRIMARY,
            "the warm must leave the caller's lane installed"
        );
        assert_eq!(warm.lane, "indexer");
        assert_eq!(warm.entries, vec!["first", "second"]);
        assert_eq!(recorder.calls(), 2, "every entry must run");
        assert_eq!(
            recorder.lanes(),
            vec![LANE, LANE],
            "each entry must run with the warmed lane installed, not the caller's"
        );
        let described = warm.describe();
        assert!(described.contains("indexer"), "{described}");
        assert!(described.contains("first, second"), "{described}");
        assert!(
            described.contains("mega_mhc"),
            "the report must name the entry that could not be warmed: {described}"
        );
        drop(caller_scope);
        drop(primary_scope);
    }

    /// The completeness claim, pinned: one bound per-stream entry, and the one that is
    /// not bound listed with its reason. Binding `mega_mhc` means editing both lists,
    /// and this test is the reminder.
    #[test]
    fn the_bound_and_unbound_per_stream_entries_are_pinned() {
        assert_eq!(WARMED, ["d41f_moe_gate"]);
        assert_eq!(UNBOUND.len(), 1);
        assert_eq!(UNBOUND[0].entry, "mega_mhc");
        assert!(
            UNBOUND[0].site.contains("mega_mhc.hpp:26-38"),
            "the row must name the vendor site that allocates the table: {}",
            UNBOUND[0].site
        );
        assert!(
            UNBOUND[0].why.contains("no d41f_* binding"),
            "the row must say why this tree cannot warm it: {}",
            UNBOUND[0].why
        );
    }
}
