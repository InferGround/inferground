//! The prefill layer loop captured into a CUDA graph, and the replay path.
//!
//! What is captured
//! ----------------
//! The whole walk over the model's layers: layer 0's first step through the last
//! layer's last step. The model tail (s20_out_norm, s21_lm_head) and the sampler
//! that decides a token from the logits row stay **outside** the graph, which is
//! the boundary the decode side already draws: the reference keeps its head and its
//! sampler outside its graph, because the token is chosen on the host by design.
//! The capture opens before the layer loop and closes after it, so the region is
//! the forty layers and nothing else.
//!
//! Why it can be captured now
//! --------------------------
//! Three properties have to hold at once, and none of them can be checked by
//! reading the driver:
//!
//! * the loop allocates nothing. Every buffer a step asks for is a position in the
//!   fixed-address table ([`crate::allocpool`]), created on the first forward
//!   and held for the process's life, so the capture pass calls no `cudaMalloc`.
//!   A capture refuses an allocation, and a graph that recorded one would not be a
//!   replay of anything.
//! * the loop reads nothing back to the host. The only read-back left in a prompt
//!   forward is the tail's logits row, outside the region by construction. A
//!   device-to-host copy inside a capture is refused by [`crate::copystage`]'s
//!   guard *at the call site*, so a read-back that creeps back into the region
//!   fails loudly instead of being silently left out of the graph.
//! * the host-to-device copies can be made asynchronous. A synchronous copy inside
//!   a capture is refused, so the capture entry forces the staged asynchronous
//!   path ([`crate::copystage::force_async`]) and restores the environment's
//!   decision when the region closes. That is the same forcing the decode capture
//!   does at its own boundary.
//!
//! Placement, and why it is not on the first forward
//! -------------------------------------------------
//! The capture happens on the **third** forward at a sequence length. The first
//! forward builds every position's block and absorbs the vendor's one-time
//! initialisation; the second is the warm eager pass whose logits row becomes the
//! uncaptured reference and whose upload destinations become the pages the graph's
//! copy nodes read; the third records the loop and launches the graph once so the
//! forward still produces a product. This is the decode probe's placement
//! (DS41F_PROBE_AT=2, two throwaway eager steps and the capture on the third), not
//! an arbitrary margin: a capture on the first forward contains the allocations
//! that build the blocks, and the driver refuses the whole recording.
//!
//! The graph is bucketed by sequence length, because a graph is shape-specific. A
//! second length gets its own bucket and its own capture (up to [`MAX_LENGTHS`]);
//! past the budget the forward falls back to the uncaptured path and the fallback
//! is counted and reported. A captured length's graph is only replayed for the
//! prompt it was captured on: the ids' digest is part of the bucket, so a different
//! prompt at the same length is an uncaptured forward with the reason recorded.
//! Reusing the wrong graph is not a case this module can reach.
//!
//! The two numbers the first attempt is judged by
//! --------------------------------------------
//! * the node count, read from the capture with [`cudamem::graph_nodes`] before
//!   the graph is instantiated, exactly as [`crate::graphprobe::Attempt`]
//!   reports it. A change to the captured path that adds or removes an operation
//!   moves this figure even when the graph still launches and its bytes are
//!   unchanged.
//! * the logits row, compared **bit for bit** against the uncaptured reference: the
//!   sha256 of the replayed row and of the eager row, the compared length, and the
//!   first differing byte when they differ. A mismatch is the result the run
//!   reports; the replay is not described as a working arm.
//!
//! The switch
//! ----------
//! [`ENV`] is off by default. Unset, empty, `0`, `off` and `false` are
//! the delivered path: no capture stream, no forced copies, no tail read-back, and
//! the forward is the one the binary ran before this module existed. `probe`
//! captures and replays once per length; `replay` captures and then replays every
//! later forward at that length. A value that names neither is refused rather than
//! silently measuring one of the arms.
//!
//! What a replay must not be allowed to do
//! --------------------------------------
//! A graph names the addresses it was captured with, so the module re-checks the
//! address surface on every forward: a position the table had to grow moves the
//! block's address, which invalidates every graph that named it, and the graphs are
//! destroyed with the reason recorded. A later capture at another length binds the
//! same page-locked pages (`copystage` hands them out again), so a second graph
//! is kept only when its bound page set is disjoint from the first's; overlapping
//! pages mean the newer capture overwrote the bytes the older graph's copy nodes
//! read, and the older graph is dropped rather than replayed on stale input.

use core::ffi::c_void;
use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{json, Value};

use crate::copystage;
use crate::cudamem;
use crate::layer0::Scratch;
use crate::tapio;

/// The capture switch. Off by default: see the module documentation.
pub const ENV: &str = "DS41F_PREFILL_GRAPH";

/// The vendor per-stream warm-up switch, the same variable the decode capture
/// reads. `1` runs one lane warm ([`crate::lanewarm::warm_lane`]) on the capture
/// stream after that stream is installed and before `cudaStreamBeginCapture`: the
/// vendor's per-stream barrier table is created by the first call, a creation inside
/// the capture is refused by the vendor, and the warm itself refuses to run once the
/// recording has started. The warm's own report line is kept in the graph's pin
/// block as `lane_warm`.
pub const ENV_WARM_CAPTURE_GATE: &str = "DS41F_WARM_CAPTURE_GATE";

/// How many distinct sequence lengths may hold a captured graph at once.
///
/// A graph is shape-specific, so a second length is a second graph. The budget
/// bounds what a process retains: each graph pins its own copy pages and its own
/// recorded work. Past it the forward falls back to the uncaptured path. Four
/// covers the two-length and short-prompt arms this round measures.
pub const MAX_LENGTHS: usize = 4;

/// Which arm `DS41F_PREFILL_GRAPH` selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    /// The delivered path: no capture, no replay, no extra read-back.
    Off,
    /// Capture once per length, replay once, then walk eagerly again.
    Probe,
    /// Capture once per length, then replay every later forward at that length.
    Replay,
}

impl core::fmt::Display for Arm {
    /// The arm's name in a refusal or a manifest, never a debug rendering: the
    /// strings are what the docs and the report use.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Probe => "probe",
            Self::Replay => "replay",
        }
    }

    /// How many launches a length's graph may serve before the arm stops
    /// replaying. The capture's own launch is one of them.
    fn replay_budget(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Probe => 2,
            Self::Replay => usize::MAX,
        }
    }
}

/// Parses one `DS41F_PREFILL_GRAPH` value.
///
/// Unset and the empty string are the default (`Off`); the two arms and the
/// explicit off states are accepted; anything else is refused, so a typo cannot
/// silently select one of the arms.
pub fn arm_from_value(value: Option<&str>) -> Result<Arm, String> {
    match value {
        None | Some("") | Some("0") | Some("off") | Some("false") => Ok(Arm::Off),
        Some("1") | Some("true") | Some("on") | Some("replay") => Ok(Arm::Replay),
        Some("probe") => Ok(Arm::Probe),
        Some(other) => Err(format!(
            "{ENV}={other:?} is not an arm: use 0/off (the default), probe (capture and replay \
             once per length) or replay (capture once, replay every later forward)"
        )),
    }
}

fn warm_capture_gate() -> bool {
    matches!(
        std::env::var(ENV_WARM_CAPTURE_GATE).ok().as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

/// What this forward does with the layer loop.
///
/// The walk matches on it before the loop, so the decision is made once, before
/// any step runs, and a fallback is a decision rather than a failure in the middle
/// of a forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Walk the loop as the driver always did.
    Eager {
        /// Keep the forward's logits row as the uncaptured reference a later
        /// replay is compared with.
        record_logits: bool,
        /// Record the loop's upload destinations so a later capture can bind their
        /// pages before it begins (a binding allocates, and a capture refuses an
        /// allocation).
        record_destinations: bool,
    },
    /// Record the loop into the graph and launch it once for this forward's
    /// product.
    Capture,
    /// Launch the length's graph instead of walking the loop.
    Replay,
}

impl Step {
    pub fn runs_layers(self) -> bool {
        !matches!(self, Self::Replay)
    }

    pub fn captures(self) -> bool {
        matches!(self, Self::Capture)
    }

    pub fn replays(self) -> bool {
        matches!(self, Self::Replay)
    }

    /// Whether the tail must build the logits row for this forward: the reference
    /// pass keeps it, and a captured or replayed forward is compared with it.
    pub fn wants_logits(self) -> bool {
        match self {
            Self::Eager { record_logits, .. } => record_logits,
            Self::Capture | Self::Replay => true,
        }
    }
}

/// One forward's logits row, in the form the comparison needs.
///
/// The row is kept byte for byte when it is small enough (the default last-row tap
/// is `[1, vocab]` f32), so a mismatch can name the first differing byte instead
/// of only reporting that the digests differ. A full `[n, vocab]` row is 268 MB
/// at this checkpoint, so above [`RETAIN_LIMIT`] only the digest and its length
/// are kept and the comparison is a digest comparison.
#[derive(Clone, Debug)]
struct Witness {
    len: usize,
    sha256: String,
    bytes: Option<Vec<u8>>,
}

/// Rows above this many bytes are compared by digest only.
const RETAIN_LIMIT: usize = 4 << 20;

impl Witness {
    fn of(bytes: &[u8]) -> Self {
        Self {
            len: bytes.len(),
            sha256: tapio::sha256_hex(bytes),
            bytes: (bytes.len() <= RETAIN_LIMIT).then(|| bytes.to_vec()),
        }
    }
}

/// The comparison of the replayed rows against the uncaptured reference.
#[derive(Clone, Debug, Default)]
struct Comparison {
    replay_len: usize,
    replay_sha256: String,
    /// `bytes` when both rows were retained, `sha256` when only the digests
    /// were.
    method: &'static str,
    first_difference: String,
    mismatches: usize,
    compared: usize,
}

impl Comparison {
    /// Whether every compared replay matched. `None` means no replay has been
    /// compared yet: the arm is unverified, not equal.
    fn matched(&self) -> Option<bool> {
        if self.compared == 0 {
            return None;
        }
        Some(self.mismatches == 0)
    }
}

/// One captured graph: the handle a replay launches, and what the capture
/// reported.
struct Graph {
    graph: *mut c_void,
    exec: *mut c_void,
    /// The stream the capture ran on and every replay launches on. The handle owns
    /// it, not the calling thread: the forward's own stream is restored when the
    /// capture closes, so a replay must not depend on what is installed then.
    stream: *mut c_void,
    /// `cudaGraphGetNodes`' count, taken before the instantiation.
    nodes: Option<usize>,
    nodes_error: String,
    /// Device allocations the capture pass made after `cudaStreamBeginCapture`.
    /// Zero is the property the whole arm rests on.
    allocations_inside: u64,
    /// The page-locked pages the capture bound, `(destination, page)`. A later
    /// capture at another length reuses pages, so an overlap is the case where two
    /// graphs cannot both be kept.
    binds: Vec<(usize, usize)>,
    /// The position table's growth count when this graph was captured.
    growths: u64,
    capture_ms: f64,
    record_ms: f64,
    end_ms: f64,
    instantiate_ms: f64,
    launch_ms: Vec<f64>,
    launches: usize,
    /// The forward index (per process) the capture ran on.
    captured_at_forward: usize,
    /// The pre-bind's report: the destinations the warm pass recorded and the
    /// pages the capture bound before it began.
    pin: Value,
}

impl Graph {
    fn pages(&self) -> usize {
        self.binds.len()
    }
}

impl Drop for Graph {
    /// Destroys the exec, the graph and the stream, in that order. The order is the
    /// dependency order: an exec names its graph and a launch names the stream. It
    /// is [`crate::graphprobe::ReplayGraph`]'s teardown.
    fn drop(&mut self) {
        if !self.exec.is_null() {
            cudamem::graph_exec_destroy(self.exec);
        }
        if !self.graph.is_null() {
            cudamem::graph_destroy(self.graph);
        }
        if !self.stream.is_null() {
            let _ = cudamem::stream_destroy(self.stream);
        }
    }
}

/// One length's state.
struct Bucket {
    n: usize,
    /// The prompt this length's forward walks on: a replay is only allowed for the
    /// exact prompt the graph was captured on.
    prompt: String,
    forwards: usize,
    /// The uncaptured reference (the warm eager pass's logits row).
    reference: Option<Witness>,
    /// Whether the previous forward at this length was the warm reference for
    /// `prompt`. A capture needs two consecutive forwards of the same prompt: the
    /// reference's logits row and upload destinations are what the recording is
    /// compared with and bound to.
    reference_ready: bool,
    graph: Option<Graph>,
    comparison: Comparison,
    /// The capture pass's scratch: the map whose names the tail reads. The graph
    /// writes the same addresses, so every replay's tail must read this map.
    scratch: Option<Scratch>,
    /// The layer walk's step list, kept for a replay's record.
    steps: Option<Vec<String>>,
    /// Why this length's forwards are not captured, when they are not.
    refusal: Option<String>,
    /// The walk's own failure record for the pass whose recording was abandoned:
    /// the layer, the step id, the kind and the entry's reason. `None` when no
    /// pass of this length failed while its recording was open.
    ///
    /// This is the reason the refusal above only names: a capture whose recording
    /// a step refused used to report the sentence and nothing else, so the entry
    /// that actually refused (a vendor assertion, a guard's site) was lost with
    /// the pass that saw it. It is reported beside `first_pass.first_failure` and
    /// never in its place, because the two describe different passes.
    failure: Option<Value>,
    /// Why a forward of this length ran uncaptured after a graph existed.
    fallback: Option<String>,
    fallbacks: usize,
    /// The upload destinations the warm pass recorded, for the capture's pre-bind.
    destinations: Option<Vec<(usize, usize, u64)>>,
}

impl Bucket {
    fn new(n: usize, prompt: String) -> Self {
        Self {
            n,
            prompt,
            forwards: 0,
            reference: None,
            reference_ready: false,
            graph: None,
            comparison: Comparison::default(),
            scratch: None,
            steps: None,
            refusal: None,
            failure: None,
            fallback: None,
            fallbacks: 0,
            destinations: None,
        }
    }
}

/// A capture that has begun and not yet closed.
struct Pending {
    stream: *mut c_void,
    scope: Option<ds41f_shim::stream::Installed>,
    /// The driver's allocation count when the capture began.
    allocations: u64,
    /// Whether this capture forced the asynchronous copy path, so the close puts
    /// the environment's decision back.
    forced_async: bool,
    begin_ms: f64,
    record_start: Instant,
    /// The pre-bind's own report (destinations, bound pages, failures).
    pin: Value,
    capturing: bool,
}

impl Drop for Pending {
    /// A capture that is never closed makes the context unusable for every later
    /// call, so an early return still ends it and destroys what it recorded.
    ///
    /// An abandoned recording that the copy-node gate refused still has to say
    /// which sites it saw: the walk may have stopped for an unrelated reason, and
    /// the enumeration is the arm's whole diagnostic. Every site was already
    /// printed as it happened; this prints the summary the close produced.
    fn drop(&mut self) {
        if self.capturing {
            match cudamem::capture_end() {
                Ok(graph) => cudamem::graph_destroy(graph),
                Err(error) => {
                    if error.contains("CAPTURE-COPY-NODE-OVERSIZE") {
                        eprintln!("CAPTURE-REFUSED {error}");
                    }
                }
            }
        }
        if self.forced_async {
            copystage::force_async(false);
        }
        // The forward's own stream is restored before the capture stream is
        // destroyed; destroying it while it is still installed would leave the
        // shim naming a dead handle.
        self.scope.take();
        if !self.stream.is_null() {
            let _ = cudamem::stream_destroy(self.stream);
        }
        let _ = cudamem::take_last_error();
    }
}

/// The prefill capture's state for one run.
pub struct PrefillGraphs {
    arm: Arm,
    buckets: BTreeMap<usize, Bucket>,
    /// The forward index (per process), for the placement record.
    forwards: usize,
    captures: usize,
    replays: usize,
    /// The length and step of the forward that is running.
    current: Option<(usize, Step)>,
    pending: Option<Pending>,
    /// A note for a run that never offers the arm a forward (`--run` walks one).
    not_run: Option<String>,
    /// The position table's growth count at the last forward.
    growths: u64,
    /// Whether this run started the destination plan it later ends, so a plan
    /// another caller owns is never closed here.
    destinations_recording: bool,
    /// Set when a graph was destroyed because the address surface moved.
    invalidations: Vec<String>,
    /// What the tail read, for the report's `logits` block.
    logits_note: Option<String>,
}

impl PrefillGraphs {
    /// The delivered path, with no environment read.
    pub fn off() -> Self {
        Self::with_arm(Arm::Off)
    }

    /// The arm's state for a test or for a driver that already parsed the value.
    ///
    /// This is the seam a unit test uses: the address-surface and device checks
    /// belong to [`Self::from_env`], because they describe a run's environment.
    pub fn with_arm(arm: Arm) -> Self {
        Self {
            arm,
            buckets: BTreeMap::new(),
            forwards: 0,
            captures: 0,
            replays: 0,
            current: None,
            pending: None,
            not_run: None,
            growths: crate::allocpool::slot_growths(),
            destinations_recording: false,
            invalidations: Vec::new(),
            logits_note: None,
        }
    }

    /// Reads and validates the process environment.
    ///
    /// The refusals are the arm's preconditions, stated once and loudly: a replay
    /// hands back the addresses the capture recorded, so the fixed-address table has
    /// to be the one serving them, and a capture needs a build with the CUDA runtime
    /// behind it.
    pub fn from_env() -> Result<Self, String> {
        let raw = std::env::var(ENV).ok();
        let arm = arm_from_value(raw.as_deref())?;
        if arm != Arm::Off {
            if !crate::allocpool::slots_enabled() {
                return Err(format!(
                    "{ENV}={} needs the position table: a replayed graph hands back the device \
                     addresses it was captured with, and {} serves them from a pool whose free \
                     list moves them",
                    arm.name(),
                    crate::allocpool::SLOTS_ENV
                ));
            }
            if cudamem::compiled_backend() != "cuda" {
                return Err(format!(
                    "{ENV}={} needs a device build: capture and replay are CUDA graph calls, and \
                     this binary was built without --features cuda-mem",
                    arm.name()
                ));
            }
        }
        Ok(Self::with_arm(arm))
    }

    /// Records that this run never offered the arm a forward.
    pub fn note_not_run(&mut self, reason: &str) {
        self.not_run = Some(reason.to_string());
    }

    pub fn arm(&self) -> Arm {
        self.arm
    }

    /// The step the most recent forward was planned as.
    ///
    /// The timing harness reads this after a pass to label what it measured: a
    /// replayed repeat's wall and an eager repeat's wall are different
    /// quantities, and an arm that fell back mid-run must not report the two as
    /// one distribution. `None` before the first forward.
    pub fn last_step(&self) -> Option<Step> {
        self.current.map(|(_, step)| step)
    }

    /// The decision for the forward that is about to walk `ids`.
    ///
    /// The order is the policy, and it is written in one place because every branch
    /// is a way the arm can go wrong:
    ///
    /// * a length with a graph and the captured prompt replays (within the arm's
    ///   launch budget);
    /// * a length with a graph and a different prompt walks eagerly, because the
    ///   graph's copy pages hold the captured prompt's bytes and its product would
    ///   be another prompt's;
    /// * a length past the budget, or one whose capture failed, walks eagerly;
    /// * otherwise the first two forwards warm the length and the third captures.
    pub fn begin_forward(&mut self, ids: &[usize]) -> Step {
        self.forwards += 1;
        let n = ids.len();
        if self.arm == Arm::Off {
            let step = Step::Eager { record_logits: false, record_destinations: false };
            self.current = Some((n, step));
            return step;
        }
        let prompt = prompt_digest(ids);
        let held = self.buckets.len();
        let budget_ok = self.buckets.contains_key(&n) || held < MAX_LENGTHS;
        let bucket = self
            .buckets
            .entry(n)
            .or_insert_with(|| Bucket::new(n, prompt.clone()));
        bucket.forwards += 1;
        let step = if let Some(graph) = bucket.graph.as_ref() {
            if bucket.prompt != prompt {
                bucket.fallbacks += 1;
                bucket.fallback = Some(format!(
                    "the graph at this length was captured on prompt {}, this forward is prompt {}",
                    short(&bucket.prompt),
                    short(&prompt)
                ));
                Step::Eager { record_logits: false, record_destinations: false }
            } else if graph.launches < self.arm.replay_budget() {
                Step::Replay
            } else {
                bucket.fallbacks += 1;
                bucket.fallback = Some(format!(
                    "the {} arm replays a length {} time(s); this forward is past that budget",
                    self.arm.name(),
                    self.arm.replay_budget()
                ));
                Step::Eager { record_logits: false, record_destinations: false }
            }
        } else if let Some(refusal) = bucket.refusal.as_ref() {
            bucket.fallbacks += 1;
            bucket.fallback = Some(format!("the capture at this length was refused: {refusal}"));
            Step::Eager { record_logits: false, record_destinations: false }
        } else if !budget_ok {
            let reason = format!(
                "the capture budget is {MAX_LENGTHS} length(s) and this run already holds {held}"
            );
            bucket.refusal = Some(reason.clone());
            bucket.fallback = Some(reason);
            bucket.fallbacks += 1;
            Step::Eager { record_logits: false, record_destinations: false }
        } else if bucket.forwards == 1 {
            // The build pass: every position's block is created here. It is not
            // captured, and it is not the reference either - the vendor's one-time
            // initialisation can still be in it.
            bucket.prompt = prompt;
            bucket.reference_ready = false;
            Step::Eager { record_logits: false, record_destinations: false }
        } else if bucket.prompt != prompt || !bucket.reference_ready {
            // The warm eager pass: its logits row is the reference a replay is
            // compared with, and its upload destinations are the pages the capture
            // binds. A prompt change since the previous forward makes this the new
            // reference rather than a capture of a forward the previous pass did not
            // describe: a capture needs two consecutive forwards of one prompt.
            if bucket.prompt != prompt {
                bucket.fallbacks += 1;
                bucket.fallback = Some(
                    "the prompt at this length changed before a capture; this forward is the \
                     new reference"
                        .to_string(),
                );
                bucket.reference = None;
                bucket.destinations = None;
            }
            bucket.prompt = prompt;
            bucket.reference_ready = true;
            Step::Eager { record_logits: true, record_destinations: true }
        } else {
            Step::Capture
        };
        self.current = Some((n, step));
        if step.replays() {
            self.replays += 1;
        }
        step
    }

    /// Whether the current forward's tail must build the logits row.
    pub fn wants_logits(&self) -> bool {
        self.current.map(|(_, step)| step.wants_logits()).unwrap_or(false)
    }

    /// The graph's node count for the report when exactly one graph exists.
    pub fn graph_nodes(&self) -> Option<usize> {
        let mut nodes = None;
        for bucket in self.buckets.values() {
            let Some(graph) = bucket.graph.as_ref() else { continue };
            if nodes.is_some() {
                return None;
            }
            nodes = graph.nodes;
        }
        nodes
    }

    /// Starts recording this forward's upload destinations.
    pub fn begin_destinations(&mut self) {
        if self.arm == Arm::Off || copystage::pin_plan_active() {
            return;
        }
        copystage::begin_pin_plan();
        self.destinations_recording = true;
    }

    /// Stops the recording and keeps the destinations for the capture's pre-bind.
    pub fn end_destinations(&mut self) {
        if self.arm == Arm::Off || !self.destinations_recording {
            return;
        }
        self.destinations_recording = false;
        let _ = copystage::end_pin_plan();
        let entries = copystage::pin_plan_entries_with_calls();
        let Some((n, step)) = self.current else { return };
        if !matches!(step, Step::Eager { record_destinations: true, .. }) {
            return;
        }
        if let Some(bucket) = self.buckets.get_mut(&n) {
            bucket.destinations = Some(entries);
        }
    }

    /// Opens the capture region: a dedicated stream installed as the forward's, the
    /// staged asynchronous copy path forced, the recorded destinations' pages
    /// bound, and `cudaStreamBeginCapture` on that stream.
    ///
    /// The order is the one [`crate::graphprobe::attempt`] established for the decode
    /// step, and each step is a failure this arm would otherwise meet as a driver
    /// error with nothing left to name it.
    pub fn begin_capture(
        &mut self,
        // The warm returns the one line its own report prints (which entries it
        // exercised, on which lane, and what could not be warmed), so the capture's
        // pin block records what the warm did rather than only that it ran.
        warm: &mut dyn FnMut() -> Result<String, String>,
    ) -> Result<(), String> {
        if self.pending.is_some() {
            return Err(format!("{ENV}: a capture is already open in this forward"));
        }
        let Some((length, step)) = self.current else {
            return Err(format!("{ENV}: a capture needs a forward"));
        };
        if step != Step::Capture {
            return Err(format!("{ENV}: this forward was not planned as a capture"));
        }
        let Some(destinations) = self
            .buckets
            .get(&length)
            .and_then(|bucket| bucket.destinations.clone())
        else {
            return Err(format!(
                "{ENV}: the capture at length {length} has no recorded upload destinations; the \
                 pass before it did not run with the destination plan"
            ));
        };
        let stream = cudamem::capture_stream_create()?;
        let scope = match ds41f_shim::stream::install(stream) {
            Ok(scope) => scope,
            Err(error) => {
                let _ = cudamem::stream_destroy(stream);
                return Err(format!("{ENV}: install the capture stream: {error}"));
            }
        };
        // The copies inside the region are asynchronous because the capture entry
        // says so, not because the environment did. A synchronous copy cannot be
        // captured, and the staged path is the one whose pages the graph's copy
        // nodes read. The environment's decision is put back when the region
        // closes.
        let forced_async = !copystage::async_enabled();
        if forced_async {
            copystage::force_async(true);
        }
        // A captured copy binds a page-locked page, and a binding allocates, which
        // a capture refuses. The warm pass recorded one entry per upload
        // destination; bind them now, before the recording starts.
        let pin = crate::graphprobe::prebind_pages(&destinations, 1);
        let failed = pin["failed"].as_u64().unwrap_or(0);
        if failed > 0 {
            let first = pin["first_failure"].as_str().unwrap_or("").to_string();
            if forced_async {
                copystage::force_async(false);
            }
            drop(scope);
            let _ = cudamem::stream_destroy(stream);
            return Err(format!(
                "{ENV}: {failed} upload destination(s) could not be bound before the capture \
                 ({first}); a page bound inside the recording is an allocation the driver refuses"
            ));
        }
        // The staging arena must be idle before the graph binds its pages.
        if let Err(error) = cudamem::device_sync() {
            if forced_async {
                copystage::force_async(false);
            }
            drop(scope);
            let _ = cudamem::stream_destroy(stream);
            return Err(format!("{ENV}: the capture needs an idle device: {error}"));
        }
        // The vendor's per-stream initialisation, on the stream the capture will
        // use, when the run asked for it. Off by default, as on the decode side.
        // The warm is one call per lane (`crate::lanewarm`), and its own refusal is
        // what stops it from running once this region is recording.
        let (warm_status, lane_warm) = if warm_capture_gate() {
            match warm() {
                Ok(detail) => ("ok", detail),
                Err(error) => {
                    if forced_async {
                        copystage::force_async(false);
                    }
                    drop(scope);
                    let _ = cudamem::stream_destroy(stream);
                    return Err(format!(
                        "{ENV}: the capture stream's warm-up failed: {error}"
                    ));
                }
            }
        } else {
            ("disabled", String::new())
        };
        let started = Instant::now();
        if let Err(error) = cudamem::capture_begin(stream) {
            if forced_async {
                copystage::force_async(false);
            }
            drop(scope);
            let _ = cudamem::stream_destroy(stream);
            return Err(format!("{ENV}: cudaStreamBeginCapture: {error}"));
        }
        let begin_ms = started.elapsed().as_secs_f64() * 1e3;
        // A stale error from the warm pass would make the first step of the
        // recording read as the capture's failure.
        let _ = cudamem::take_last_error();
        self.pending = Some(Pending {
            stream,
            scope: Some(scope),
            allocations: cudamem::alloc_stats().allocations,
            forced_async,
            begin_ms,
            record_start: Instant::now(),
            pin: json!({
                "destinations": destinations.len(),
                "bound": pin["bound"].clone(),
                "pinned_bytes": pin["pinned_bytes"].clone(),
                "headroom": pin["headroom"].clone(),
                "warm_capture_gate": warm_status,
                "lane_warm": lane_warm,
            }),
            capturing: true,
        });
        self.logits_note = None;
        Ok(())
    }

    /// Closes the capture: ends the recording, reads the node count **before** the
    /// instantiation, refuses a recording that allocated, instantiates, launches
    /// once so this forward still has a product, and takes ownership of the graph.
    pub fn end_capture(&mut self) -> Result<(), String> {
        let Some(mut pending) = self.pending.take() else {
            return Err(format!("{ENV}: no capture is open"));
        };
        let record_ms = pending.record_start.elapsed().as_secs_f64() * 1e3;
        let started = Instant::now();
        let ended = cudamem::capture_end();
        let end_ms = started.elapsed().as_secs_f64() * 1e3;
        pending.capturing = false;
        if pending.forced_async {
            copystage::force_async(false);
            pending.forced_async = false;
        }
        // The forward's own stream is restored before anything else; the handle is
        // the only thing that still names the capture stream.
        pending.scope.take();
        let allocations_inside =
            cudamem::alloc_stats().allocations.saturating_sub(pending.allocations);
        // The handle takes ownership of the stream from here on, so the pending's
        // Drop must not release it a second time on a failure path.
        let stream = pending.stream;
        pending.stream = core::ptr::null_mut();
        let graph = match ended {
            Ok(graph) => graph,
            Err(error) => {
                let _ = cudamem::stream_destroy(stream);
                let _ = cudamem::take_last_error();
                // Two refusals arrive here and they must not be confused: the
                // driver's own `cudaStreamEndCapture` text, and the copy-node
                // gate's enumeration (which already lists every offending site).
                let refusal = if error.contains("CAPTURE-COPY-NODE-OVERSIZE") {
                    format!("{ENV}: the copy-node gate refused the recording: {error}")
                } else {
                    format!("{ENV}: cudaStreamEndCapture refused the recording: {error}")
                };
                return Err(format!(
                    "{refusal}; the capture pass advanced the host-side walk, so the forward has \
                     no product and cannot fall back to the eager path"
                ));
            }
        };
        let (nodes, nodes_error) = match cudamem::graph_nodes(graph) {
            Ok(nodes) => (Some(nodes), String::new()),
            Err(error) => (None, error),
        };
        let binds: Vec<(usize, usize)> = copystage::take_capture_binds()
            .into_iter()
            .map(|bind| (bind.dst, bind.page))
            .collect();
        // The property the warm pass exists for. A recording that allocated is not
        // a replay of the forward: the block it asked for did not exist yet, and a
        // cudaMalloc inside a recording is either refused by the driver or captured
        // as something the steady state does not do.
        if allocations_inside > 0 {
            cudamem::graph_destroy(graph);
            let _ = cudamem::stream_destroy(stream);
            let _ = cudamem::take_last_error();
            return Err(format!(
                "{ENV}: the capture pass allocated {allocations_inside} device block(s) after \
                 cudaStreamBeginCapture; the pass before it did not build every block, so the \
                 graph would not be a replay of the forward"
            ));
        }
        let recorded = nodes.unwrap_or(0);
        if recorded == 0 {
            cudamem::graph_destroy(graph);
            let _ = cudamem::stream_destroy(stream);
            let _ = cudamem::take_last_error();
            return Err(format!(
                "{ENV}: the capture recorded no node{}; an empty graph is not a capture of the \
                 layer loop",
                if nodes_error.is_empty() {
                    String::new()
                } else {
                    format!(" ({nodes_error})")
                }
            ));
        }
        let instantiate_started = Instant::now();
        let exec = match cudamem::graph_instantiate(graph) {
            Ok(exec) => exec,
            Err(error) => {
                cudamem::graph_destroy(graph);
                let _ = cudamem::stream_destroy(stream);
                let _ = cudamem::take_last_error();
                return Err(format!("{ENV}: cudaGraphInstantiate: {error}"));
            }
        };
        let instantiate_ms = instantiate_started.elapsed().as_secs_f64() * 1e3;
        let launch_started = Instant::now();
        if let Err(error) =
            cudamem::graph_launch(exec, stream).and_then(|()| cudamem::device_sync())
        {
            cudamem::graph_exec_destroy(exec);
            cudamem::graph_destroy(graph);
            let _ = cudamem::stream_destroy(stream);
            let _ = cudamem::take_last_error();
            return Err(format!(
                "{ENV}: the capture's first launch failed: {error}; the recording did not \
                 execute, so this forward has no product"
            ));
        }
        let first_launch_ms = launch_started.elapsed().as_secs_f64() * 1e3;
        let Some((length, _)) = self.current else {
            cudamem::graph_exec_destroy(exec);
            cudamem::graph_destroy(graph);
            let _ = cudamem::stream_destroy(stream);
            return Err(format!("{ENV}: the capture closed without a sequence length"));
        };
        let graph = Graph {
            graph,
            exec,
            stream,
            nodes,
            nodes_error,
            allocations_inside,
            binds,
            growths: crate::allocpool::slot_growths(),
            capture_ms: pending.begin_ms + record_ms + end_ms,
            record_ms,
            end_ms,
            instantiate_ms,
            launch_ms: vec![first_launch_ms],
            launches: 1,
            captured_at_forward: self.forwards,
            pin: pending.pin.clone(),
        };
        if let Some(bucket) = self.buckets.get_mut(&length) {
            bucket.graph = Some(graph);
            bucket.destinations = None;
            bucket.refusal = None;
        }
        self.captures += 1;
        self.replays += 1;
        self.drop_overlapping(length);
        Ok(())
    }

    /// Closes a recording that must not be kept: a walk that failed inside it, or a
    /// boundary that refused the hand-off.
    ///
    /// The pending's Drop ends the capture, restores the stream and the copy path,
    /// and destroys whatever was recorded, so the context stays usable for the
    /// refusal the caller is about to print. The bucket records why, so a later
    /// forward at that length walks eagerly instead of capturing again blindly.
    ///
    /// `failure` is the failed pass's own record (layer, step, kind, entry reason),
    /// when the caller has one. It is kept beside the sentence rather than folded
    /// into it: the sentence says a step failed, the record says which entry
    /// refused and why, and that is the half the pass it happened in used to take
    /// with it.
    pub fn abort_capture(&mut self, reason: &str, failure: Option<&Value>) {
        if self.pending.take().is_none() {
            return;
        }
        self.record_refusal(reason, failure);
    }

    /// The bucket-side half of [`Self::abort_capture`].
    ///
    /// Split out so a refused pass's record can be checked without a device: the
    /// abort itself needs an open capture, the record does not.
    fn record_refusal(&mut self, reason: &str, failure: Option<&Value>) {
        if let Some((length, _)) = self.current {
            if let Some(bucket) = self.buckets.get_mut(&length) {
                bucket.refusal = Some(format!("the capture was abandoned: {reason}"));
                bucket.failure = failure.cloned();
                bucket.destinations = None;
            }
        }
    }

    /// Drops every *other* graph whose bound pages the newest capture shares.
    ///
    /// The page-locked pages are per upload destination and are handed out again
    /// after a capture closes (`copystage` clears the bound markers), so a second
    /// capture at another length can bind a page the first graph's copy node names.
    /// The first graph's node would then read the new capture's bytes, which is the
    /// stale-input failure this arm must never produce; the older graph is dropped
    /// and the report says why.
    fn drop_overlapping(&mut self, newest: usize) {
        let Some(pages) = self
            .buckets
            .get(&newest)
            .and_then(|bucket| bucket.graph.as_ref())
            .map(|graph| graph.binds.clone())
        else {
            return;
        };
        if pages.is_empty() {
            return;
        }
        let set: std::collections::BTreeSet<(usize, usize)> = pages.into_iter().collect();
        for (n, bucket) in self.buckets.iter_mut() {
            if *n == newest {
                continue;
            }
            let Some(graph) = bucket.graph.as_ref() else { continue };
            let overlap = graph.binds.iter().filter(|bind| set.contains(bind)).count();
            if overlap == 0 {
                continue;
            }
            let nodes = graph.nodes.unwrap_or(0);
            let pages = graph.pages();
            bucket.graph = None;
            // A later forward at this length must record a fresh reference and a fresh
            // destination plan before it can capture again: the capture took the
            // previous plan as its own.
            bucket.reference_ready = false;
            self.invalidations.push(format!(
                "length {n}: {overlap} of {pages} page(s) were bound again by the capture at \
                 length {newest}; the graph ({nodes} node(s)) named bytes the newer capture \
                 overwrote, so it was destroyed instead of replayed"
            ));
        }
    }

    /// Launches the length's graph once: the replay. Returns the launch's cost.
    pub fn replay(&mut self) -> Result<f64, String> {
        let Some((length, _)) = self.current else {
            return Err(format!("{ENV}: a replay has no sequence length"));
        };
        let Some(graph) = self
            .buckets
            .get_mut(&length)
            .and_then(|bucket| bucket.graph.as_mut())
        else {
            return Err(format!("{ENV}: length {length} has no graph to replay"));
        };
        let started = Instant::now();
        cudamem::graph_launch(graph.exec, graph.stream).map_err(|error| {
            format!(
                "{ENV}: the graph at length {length} did not replay: {error}; the replay did not \
                 execute, so this forward has no product"
            )
        })?;
        cudamem::device_sync().map_err(|error| {
            format!("{ENV}: the replay at length {length} did not complete: {error}")
        })?;
        let ms = started.elapsed().as_secs_f64() * 1e3;
        graph.launches = graph.launches.saturating_add(1);
        graph.launch_ms.push(ms);
        Ok(ms)
    }

    /// Takes the capture pass's scratch for a replay's tail.
    ///
    /// The graph writes the same addresses the capture pass's walk wrote, so the
    /// tail must read the map the capture built: a fresh map would name new buffers
    /// the replay never wrote. This is the decode replay's hand-off (the capture
    /// body's scratch kept for the eager tail) applied to the prompt forward.
    pub fn take_scratch(&mut self) -> Option<Scratch> {
        let (length, _) = self.current?;
        self.buckets.get_mut(&length)?.scratch.take()
    }

    /// Keeps a walk's scratch so a later replay's tail can read it.
    pub fn keep_scratch(&mut self, scratch: Scratch) {
        let Some((length, _)) = self.current else { return };
        if let Some(bucket) = self.buckets.get_mut(&length) {
            bucket.scratch = Some(scratch);
        }
    }

    /// Keeps the walk's step list, so a replay reports the steps the graph
    /// re-executes instead of an empty list.
    ///
    /// The list is the forward's own record: the manifest and the benchmark compare
    /// it across passes, and a replayed pass runs no host step, so without this the
    /// pass would look like it did less work.
    pub fn keep_steps(&mut self, steps: &[String]) {
        let Some((length, _)) = self.current else { return };
        if let Some(bucket) = self.buckets.get_mut(&length) {
            bucket.steps = Some(steps.to_vec());
        }
    }

    /// The step list the capture pass walked, for a replay's record.
    pub fn steps(&self) -> Option<Vec<String>> {
        let (length, _) = self.current?;
        self.buckets.get(&length)?.steps.clone()
    }

    /// Records or compares one forward's logits row.
    pub fn observe_logits(&mut self, row: Option<&[u8]>) -> Result<(), String> {
        if self.arm == Arm::Off {
            return Ok(());
        }
        let Some((length, step)) = self.current else { return Ok(()) };
        let Some(row) = row else {
            self.logits_note = Some(
                "the tail read no logits row on this forward (DS41F_PREFILL_TOP2=1 or \
                 DS41F_LOGITS_ROW=0), so the replay has no reference to be compared with"
                    .to_string(),
            );
            return Ok(());
        };
        let Some(bucket) = self.buckets.get_mut(&length) else { return Ok(()) };
        match step {
            Step::Eager { record_logits: true, .. } => {
                bucket.reference = Some(Witness::of(row));
                Ok(())
            }
            Step::Capture | Step::Replay => {
                let Some(reference) = bucket.reference.clone() else {
                    self.logits_note = Some(format!(
                        "the replay at length {length} has no uncaptured reference: the warm pass \
                         did not run with the logits row"
                    ));
                    return Ok(());
                };
                let replay = Witness::of(row);
                let retained = reference.bytes.is_some() && replay.bytes.is_some();
                let matched = reference.len == replay.len && reference.sha256 == replay.sha256;
                let difference = if matched {
                    "none".to_string()
                } else if retained {
                    first_difference(
                        reference.bytes.as_deref().unwrap_or(&[]),
                        replay.bytes.as_deref().unwrap_or(&[]),
                    )
                } else {
                    format!(
                        "the digests differ ({} != {}); the rows were not retained",
                        short(&reference.sha256),
                        short(&replay.sha256)
                    )
                };
                bucket.comparison.replay_len = replay.len;
                bucket.comparison.replay_sha256 = replay.sha256.clone();
                bucket.comparison.method = if retained { "bytes" } else { "sha256" };
                bucket.comparison.compared += 1;
                if matched {
                    if bucket.comparison.first_difference.is_empty() {
                        bucket.comparison.first_difference = difference;
                    }
                } else {
                    // The first mismatch is the one the report explains: a later
                    // matching replay must not erase it.
                    bucket.comparison.mismatches += 1;
                    if bucket.comparison.first_difference.is_empty()
                        || bucket.comparison.first_difference == "none"
                    {
                        bucket.comparison.first_difference = difference;
                    }
                }
                Ok(())
            }
            Step::Eager { .. } => Ok(()),
        }
    }

    /// The end-of-forward check on the address surface.
    ///
    /// The position table holds a block for the process's life, but a *wider*
    /// request grows it and moves the address. A graph names the addresses it was
    /// captured with, so a growth invalidates every graph captured before it, and the
    /// graphs are destroyed rather than replayed on blocks that no longer belong to
    /// them.
    pub fn finish_forward(&mut self) {
        if self.arm == Arm::Off {
            return;
        }
        let growths = crate::allocpool::slot_growths();
        self.check_growths(growths);
    }

    fn check_growths(&mut self, growths: u64) {
        let moved = growths.saturating_sub(self.growths);
        if moved == 0 {
            return;
        }
        self.growths = growths;
        for (n, bucket) in self.buckets.iter_mut() {
            let Some(graph) = bucket.graph.as_ref() else { continue };
            if graph.growths == growths {
                continue;
            }
            let nodes = graph.nodes.unwrap_or(0);
            bucket.graph = None;
            bucket.reference_ready = false;
            self.invalidations.push(format!(
                "length {n}: the position table grew {moved} block(s) after the capture, so a \
                 position's address moved; the graph ({nodes} node(s)) was destroyed"
            ));
        }
    }

    /// The report's block, in the shape the decode probe's attempt uses: the arm, the
    /// placement, the per-length records, the node count and the comparison.
    pub fn json(&self) -> Value {
        let mut nodes_by_length = serde_json::Map::new();
        let buckets: Vec<Value> = self
            .buckets
            .values()
            .map(|bucket| {
                if let Some(nodes) = bucket.graph.as_ref().and_then(|graph| graph.nodes) {
                    nodes_by_length.insert(bucket.n.to_string(), json!(nodes));
                }
                let graph = bucket.graph.as_ref().map(|graph| {
                    json!({
                        "nodes": graph.nodes,
                        "nodes_error": graph.nodes_error,
                        "captured_at_forward": graph.captured_at_forward,
                        "capture_ms": graph.capture_ms,
                        "record_ms": graph.record_ms,
                        "end_capture_ms": graph.end_ms,
                        "instantiate_ms": graph.instantiate_ms,
                        "launch_ms": graph.launch_ms,
                        "launches": graph.launches,
                        "pages_bound": graph.pages(),
                        "allocations_inside_capture": graph.allocations_inside,
                        "growths_at_capture": graph.growths,
                        "pin_plan": graph.pin,
                    })
                });
                let reference = bucket
                    .reference
                    .as_ref()
                    .map(|witness| json!({"len": witness.len, "sha256": witness.sha256}));
                json!({
                    "n": bucket.n,
                    "prompt_sha256": bucket.prompt,
                    "forwards": bucket.forwards,
                    "graph": graph,
                    "reference_logits": reference,
                    "comparison": {
                        "compared": bucket.comparison.compared,
                        "replay_len": bucket.comparison.replay_len,
                        "replay_sha256": bucket.comparison.replay_sha256,
                        "method": bucket.comparison.method,
                        "first_difference": bucket.comparison.first_difference,
                        "mismatches": bucket.comparison.mismatches,
                        "bit_equal": bucket.comparison.matched(),
                    },
                    "refusal": bucket.refusal,
                    // The failed pass's own record, in the same shape the run
                    // manifest's `first_failure` uses, so a reader that knows one
                    // key finds the other. Null when no pass failed inside this
                    // length's recording.
                    "failure": bucket.failure,
                    "fallback": bucket.fallback,
                    "fallbacks": bucket.fallbacks,
                })
            })
            .collect();
        let mismatches: usize = self.buckets.values().map(|b| b.comparison.mismatches).sum();
        let compared: usize = self
            .buckets
            .values()
            .filter(|b| b.comparison.matched().is_some())
            .count();
        let verdict = if self.arm == Arm::Off {
            "disabled"
        } else if self.captures == 0 {
            "not_captured"
        } else if mismatches > 0 {
            "replay_mismatch"
        } else if compared == 0 {
            "captured_unverified"
        } else {
            "captured"
        };
        json!({
            "arm": self.arm.name(),
            "env": ENV,
            "value": std::env::var(ENV).ok(),
            "warm_capture_gate_env": ENV_WARM_CAPTURE_GATE,
            "max_lengths": MAX_LENGTHS,
            "forwards": self.forwards,
            "captures": self.captures,
            "replays": self.replays,
            "graph_nodes": self.graph_nodes(),
            "graph_nodes_by_length": Value::Object(nodes_by_length),
            "verdict": verdict,
            "verdict_detail": match verdict {
                "disabled" => format!(
                    "{ENV} is off: the layer loop is the delivered eager walk and nothing in this \
                     run was captured"
                ),
                "not_captured" => format!(
                    "{ENV}={} but no forward was captured: the capture runs on the third forward \
                     at a length, after the build pass and the warm reference pass",
                    self.arm.name()
                ),
                "replay_mismatch" => "at least one replay's logits row differs from the uncaptured reference: the bytes are in each bucket's comparison block and the replay is not a sound arm".to_string(),
                "captured_unverified" => "the graph captured and replayed, but no logits row was available to compare: the arm is unverified".to_string(),
                _ => "the graph captured and every replay's logits row is bit-identical to the uncaptured reference".to_string(),
            },
            "placement": "the whole walk over the model's layers: layer 0's first step to the last layer's last step. The model tail (s20_out_norm, s21_lm_head) and the sampler that decides a token from the logits row are outside the captured region. The capture runs on the third forward at a length: the first builds every position's block, the second is the warm eager reference, the third records the loop and launches it once. In --bench that is the second warmup pass when --warmup is at least 2.",
            "capture_region": {
                "inside": "the layer loop: every step of every layer from layer 0 to the last",
                "outside": [
                    "the model input (m0_embed)",
                    "the Engram prefetch before the loop",
                    "the model tail (s20_out_norm, s21_lm_head)",
                    "the logits row's read-back",
                    "the sampler",
                ],
                "why": "the reference keeps its head and its sampler outside its graph, and a device-to-host read-back cannot be captured at all",
            },
            "switch": {
                "env": ENV,
                "default": "off",
                "values": ["0|off|false", "probe", "replay|1|true|on"],
                "off_is_bit_identical": "with the arm off the module reads no stream, forces no copy path and builds no read-back: begin_forward returns Eager, wants_logits is false, and the destination and capture hooks are never entered",
            },
            "not_run": self.not_run,
            "invalidations": self.invalidations,
            "logits_note": self.logits_note,
            "logits": {
                "reference": "the warm eager pass's t14_logits row",
                "replayed": "the row the replay's tail read after the launch",
                "method": "bytes when both rows are retained (the default last-row tap), sha256 above 4 MiB (DS41F_LOGITS_FULL=1)",
                "sampler": "outside: the row is read by the tail, the token is chosen by the caller",
            },
            "buffer_cache": crate::decbuf::prefill_summary_line(),
            "position_table": {
                "slots_env": crate::allocpool::SLOTS_ENV,
                "enabled": crate::allocpool::slots_enabled(),
                "positions": crate::allocpool::slot_positions(),
                "growths": crate::allocpool::slot_growths(),
                "why": "a replay hands back the addresses the capture recorded, so every buffer the loop writes has to be a position in this table, held for the process's life",
            },
            "buckets": buckets,
        })
    }

    /// Whether any replay's logits row differed from the uncaptured reference.
    ///
    /// The drivers print a second line for this case: the manifest carries the
    /// bytes, but a reader of the run log must not mistake the arm's numbers for a
    /// sound measurement.
    pub fn replay_mismatch(&self) -> bool {
        self.buckets.values().any(|bucket| bucket.comparison.mismatches > 0)
    }

    /// One line for the run log: the arm, what it did and whether the replay's
    /// logits row matched.
    pub fn log_line(&self) -> String {
        let nodes = self
            .graph_nodes()
            .map(|nodes| nodes.to_string())
            .unwrap_or_else(|| "none".to_string());
        let matches: Vec<String> = self
            .buckets
            .values()
            .filter_map(|bucket| {
                bucket.comparison.matched().map(|matched| {
                    format!("{}:{}", bucket.n, if matched { "equal" } else { "DIFF" })
                })
            })
            .collect();
        let fallbacks: usize = self.buckets.values().map(|bucket| bucket.fallbacks).sum();
        format!(
            "MODEL40 PREFILL-GRAPH arm={} forwards={} captures={} replays={} nodes={} \
             logits=[{}] fallbacks={}",
            self.arm.name(),
            self.forwards,
            self.captures,
            self.replays,
            nodes,
            matches.join(","),
            fallbacks
        )
    }

    /// Attaches a graph-shaped record with null handles (tests only).
    ///
    /// The decision, invalidation and report paths are what a unit test can check
    /// without a driver; a null handle is never launched and the destroy calls are
    /// guarded, so the record carries only what those paths read.
    #[cfg(test)]
    fn attach_test_graph(
        &mut self,
        n: usize,
        nodes: usize,
        binds: Vec<(usize, usize)>,
        launches: usize,
    ) {
        if let Some(bucket) = self.buckets.get_mut(&n) {
            bucket.graph = Some(Graph {
                graph: core::ptr::null_mut(),
                exec: core::ptr::null_mut(),
                stream: core::ptr::null_mut(),
                nodes: Some(nodes),
                nodes_error: String::new(),
                allocations_inside: 0,
                binds,
                growths: self.growths,
                capture_ms: 0.0,
                record_ms: 0.0,
                end_ms: 0.0,
                instantiate_ms: 0.0,
                launch_ms: Vec::new(),
                launches,
                captured_at_forward: 3,
                pin: Value::Null,
            });
        }
    }
}

/// The ids' digest: the bucket's prompt identity.
fn prompt_digest(ids: &[usize]) -> String {
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for id in ids {
        bytes.extend_from_slice(&(*id as u32).to_le_bytes());
    }
    tapio::sha256_hex(&bytes)
}

fn short(digest: &str) -> &str {
    &digest[..digest.len().min(12)]
}

/// The first differing byte of two slices, with both values.
fn first_difference(left: &[u8], right: &[u8]) -> String {
    let common = left.len().min(right.len());
    for index in 0..common {
        if left[index] != right[index] {
            return format!("byte {index}: 0x{:02x} != 0x{:02x}", left[index], right[index]);
        }
    }
    if left.len() == right.len() {
        "none".to_string()
    } else {
        format!("length {} != {}", left.len(), right.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(seed: usize, n: usize) -> Vec<usize> {
        (0..n).map(|index| (seed * 1000 + index) % 4096).collect()
    }

    const EAGER: Step = Step::Eager { record_logits: false, record_destinations: false };
    const REFERENCE: Step = Step::Eager { record_logits: true, record_destinations: true };

    /// A recording a step refused keeps the failed pass's own record.
    ///
    /// The sentence alone ("a step failed inside the recording") names no entry,
    /// so an experiment whose capture was refused could not say which mechanism
    /// refused; the record carries the layer, step, kind and reason - the vendor's
    /// assertion text among them - and it is reported beside the first pass's
    /// record, never in its place.
    #[test]
    fn a_refused_capture_reports_the_failed_pass_beside_the_first_pass() {
        let mut graphs = PrefillGraphs::with_arm(Arm::Replay);
        let prompt = ids(5, 8);
        assert_eq!(graphs.begin_forward(&prompt), EAGER, "the build pass");
        assert_eq!(graphs.begin_forward(&prompt), REFERENCE, "the warm reference");
        assert_eq!(graphs.begin_forward(&prompt), Step::Capture, "the capture pass");
        let failure = json!({
            "layer": 17,
            "step": "s17_moe_gate",
            "kind": "entry",
            "reason": concat!(
                "Assertion error (mega_gate.hpp:20): ",
                "currentStreamCaptureStatusMayInitCtx() == CaptureStatus::None"
            ),
        });
        // The abort's recording half, without a device: the pending capture is what
        // needs one, the record is what the report reads.
        graphs.record_refusal("a step failed inside the recording", Some(&failure));
        let report = graphs.json();
        let bucket = &report["buckets"][0];
        assert_eq!(bucket["failure"], failure, "the failed pass's record is in the bucket");
        assert!(
            bucket["failure"]["reason"]
                .as_str()
                .unwrap_or("")
                .contains("mega_gate.hpp:20"),
            "the entry's own text survives: {bucket}"
        );
        assert!(
            bucket["refusal"].as_str().unwrap_or("").contains("step failed inside the recording"),
            "the sentence stays, so an existing reader still matches: {bucket}"
        );
        // A later forward at this length walks eagerly and says why, which is the
        // fallback the refusal was always for.
        assert_eq!(graphs.begin_forward(&prompt), EAGER, "a refused length falls back");
        assert!(
            graphs.json()["buckets"][0]["fallback"]
                .as_str()
                .unwrap_or("")
                .contains("refused"),
            "the fallback names the refusal"
        );
    }

    /// The switch: off is the default, the two arms and the explicit off states are
    /// accepted, and a typo is refused by name instead of selecting an arm.
    #[test]
    fn the_switch_defaults_off_and_refuses_unknown_values() {
        assert_eq!(arm_from_value(None), Ok(Arm::Off), "unset is the delivered path");
        for value in ["", "0", "off", "false"] {
            assert_eq!(arm_from_value(Some(value)), Ok(Arm::Off), "{value:?} is off");
        }
        assert_eq!(arm_from_value(Some("probe")), Ok(Arm::Probe));
        for value in ["1", "true", "on", "replay"] {
            assert_eq!(arm_from_value(Some(value)), Ok(Arm::Replay), "{value:?} is the replay arm");
        }
        let error = arm_from_value(Some("Probe")).expect_err("a case-sensitive typo is refused");
        assert!(error.contains(ENV), "the refusal names the switch: {error}");
        assert!(error.contains("Probe"), "the refusal quotes the value: {error}");
    }

    /// The arm off: every forward is the eager walk, no bucket is created, and the
    /// tail is never asked for the logits row. This is the bit-identical claim.
    #[test]
    fn the_arm_off_walks_every_forward_eagerly() {
        let mut graphs = PrefillGraphs::off();
        for _ in 0..5 {
            let step = graphs.begin_forward(&ids(1, 8));
            assert_eq!(step, EAGER);
            assert!(step.runs_layers(), "the loop runs");
            assert!(!graphs.wants_logits(), "the off arm builds no logits read-back");
            graphs.finish_forward();
        }
        assert_eq!(graphs.captures, 0);
        let report = graphs.json();
        assert!(report["buckets"].as_array().is_some_and(|rows| rows.is_empty()));
        assert_eq!(report["verdict"], "disabled");
        assert!(report["graph_nodes"].is_null(), "no capture closed, so no count");
    }

    /// The placement: the first forward builds, the second is the reference and the
    /// third captures. Capturing on the first forward is the failure this ordering
    /// exists to prevent.
    #[test]
    fn the_capture_is_planned_on_the_third_forward_after_the_warm_reference() {
        let mut graphs = PrefillGraphs::with_arm(Arm::Replay);
        let prompt = ids(7, 16);
        assert_eq!(graphs.begin_forward(&prompt), EAGER, "the build pass is not captured");
        assert!(!graphs.wants_logits(), "the cold pass is not the reference");
        assert_eq!(graphs.begin_forward(&prompt), REFERENCE, "the warm pass is the reference");
        assert!(graphs.wants_logits(), "the reference pass keeps the logits row");
        assert_eq!(graphs.begin_forward(&prompt), Step::Capture);
        assert!(graphs.wants_logits(), "the capture pass is compared with the reference");
        assert!(graphs.json()["placement"].as_str().unwrap_or("").contains("third forward"));
    }

    /// A second length is a second bucket with its own build/reference/capture
    /// sequence, so a graph captured at one shape is never replayed at another.
    #[test]
    fn a_second_length_gets_its_own_bucket_and_never_reuses_the_first_graph() {
        let mut graphs = PrefillGraphs::with_arm(Arm::Replay);
        let short_prompt = ids(1, 8);
        let long = ids(2, 32);
        assert_eq!(graphs.begin_forward(&short_prompt), EAGER);
        assert_eq!(graphs.begin_forward(&short_prompt), REFERENCE);
        assert_eq!(graphs.begin_forward(&short_prompt), Step::Capture);
        assert_eq!(graphs.begin_forward(&long), EAGER, "the second shape is not replayed");
        assert_eq!(graphs.begin_forward(&long), REFERENCE);
        assert_eq!(graphs.begin_forward(&long), Step::Capture, "a second shape is a second capture");
        let rows = graphs.json()["buckets"].as_array().cloned().unwrap_or_default();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["n"], json!(8));
        assert_eq!(rows[1]["n"], json!(32));
        assert_ne!(rows[0]["prompt_sha256"], rows[1]["prompt_sha256"]);
    }

    /// A capture needs two consecutive forwards of the same prompt. A prompt change
    /// before the capture turns that forward into the new reference, so a run whose
    /// prompts vary never captures a forward the previous pass did not describe.
    #[test]
    fn a_prompt_change_before_the_capture_becomes_the_new_reference() {
        let mut graphs = PrefillGraphs::with_arm(Arm::Replay);
        let first = ids(1, 8);
        let second = ids(2, 8);
        assert_eq!(graphs.begin_forward(&first), EAGER, "the build pass");
        assert_eq!(graphs.begin_forward(&first), REFERENCE, "the reference pass");
        assert_eq!(
            graphs.begin_forward(&second),
            REFERENCE,
            "a different prompt is the new reference, not a capture of the old one"
        );
        assert_eq!(graphs.begin_forward(&second), Step::Capture, "two in a row of one prompt");
        let bucket = &graphs.json()["buckets"][0];
        assert_eq!(bucket["prompt_sha256"], json!(prompt_digest(&second)));
        assert!(bucket["fallback"].as_str().unwrap_or("").contains("new reference"));
    }

    /// Past the budget a length still walks eagerly, and the reason is recorded: the
    /// fallback is decided before the loop, never discovered after reuse.
    #[test]
    fn a_length_past_the_budget_falls_back_with_its_reason() {
        let mut graphs = PrefillGraphs::with_arm(Arm::Replay);
        for length in 0..MAX_LENGTHS {
            let prompt = ids(length + 1, 8 + length);
            for _ in 0..3 {
                graphs.begin_forward(&prompt);
            }
        }
        let over = ids(99, 64);
        assert_eq!(graphs.begin_forward(&over), EAGER, "a length past the budget is not captured");
        let rows = graphs.json()["buckets"].as_array().cloned().unwrap_or_default();
        let last = rows.last().expect("the over-budget length is reported");
        assert_eq!(last["n"], json!(64));
        assert!(last["refusal"].as_str().unwrap_or("").contains("budget"));
        assert!(last["fallbacks"].as_u64().unwrap_or(0) >= 1);
    }

    /// A graph replays only the prompt it was captured on: a different prompt at the
    /// same length walks eagerly and the fallback names the prompts.
    #[test]
    fn a_different_prompt_at_the_same_length_is_not_replayed() {
        let mut graphs = PrefillGraphs::with_arm(Arm::Replay);
        let captured = ids(3, 16);
        for _ in 0..3 {
            graphs.begin_forward(&captured);
        }
        graphs.attach_test_graph(16, 1_200, vec![(0x1000, 0)], 1);
        assert_eq!(graphs.begin_forward(&captured), Step::Replay, "the captured prompt replays");
        let other = ids(4, 16);
        assert_eq!(graphs.begin_forward(&other), EAGER, "a different prompt is not replayed");
        let bucket = &graphs.json()["buckets"][0];
        assert!(bucket["fallback"].as_str().unwrap_or("").contains("prompt"));
        assert_eq!(bucket["fallbacks"], json!(1));
    }

    /// The arm budgets: `probe` replays once and then walks eagerly; `replay`
    /// keeps replaying. Both stop at the budget instead of reusing a graph silently.
    #[test]
    fn the_probe_arm_stops_replaying_at_its_budget() {
        assert_eq!(Arm::Off.replay_budget(), 0);
        assert_eq!(Arm::Probe.replay_budget(), 2, "the capture's launch and one replay");
        assert_eq!(Arm::Replay.replay_budget(), usize::MAX);
        let mut graphs = PrefillGraphs::with_arm(Arm::Probe);
        let prompt = ids(5, 8);
        for _ in 0..3 {
            graphs.begin_forward(&prompt);
        }
        graphs.attach_test_graph(8, 900, Vec::new(), 1);
        assert_eq!(graphs.begin_forward(&prompt), Step::Replay, "one replay");
        // The replay's launch is what spends the budget; this test has no device to
        // launch on, so it states the post-launch count the decision reads.
        graphs.attach_test_graph(8, 900, Vec::new(), 2);
        assert_eq!(graphs.begin_forward(&prompt), EAGER, "then the arm walks eagerly again");
        assert!(graphs.json()["buckets"][0]["fallback"]
            .as_str()
            .unwrap_or("")
            .contains("budget"));
    }

    /// The comparison is the item's acceptance: a matching row is `bit_equal`, a
    /// differing row names the first differing byte and counts as a mismatch. The
    /// rows are compared byte for byte when they are retained.
    #[test]
    fn the_logits_comparison_is_bit_for_bit_and_names_the_first_difference() {
        let mut graphs = PrefillGraphs::with_arm(Arm::Replay);
        let prompt = ids(6, 4);
        assert_eq!(graphs.begin_forward(&prompt), EAGER);
        assert_eq!(graphs.begin_forward(&prompt), REFERENCE);
        let reference = [0u8, 0, 0, 0, 0, 0, 0, 0];
        graphs.observe_logits(Some(&reference)).expect("the reference row");
        assert!(graphs.wants_logits());
        assert_eq!(graphs.begin_forward(&prompt), Step::Capture);
        // The capture's own launch is compared with the reference.
        graphs.observe_logits(Some(&reference)).expect("the captured launch's row");
        let bucket = &graphs.json()["buckets"][0];
        assert_eq!(bucket["comparison"]["bit_equal"], json!(true));
        assert_eq!(bucket["comparison"]["method"], "bytes");
        assert_eq!(bucket["comparison"]["first_difference"], "none");
        // A replay whose row moved by one byte: the digest moves and the report names
        // the byte.
        let mut moved = reference;
        moved[5] = 1;
        graphs.observe_logits(Some(&moved)).expect("a differing row");
        let bucket = &graphs.json()["buckets"][0];
        assert_eq!(bucket["comparison"]["bit_equal"], json!(false));
        assert_eq!(bucket["comparison"]["first_difference"], "byte 5: 0x00 != 0x01");
        assert_eq!(bucket["comparison"]["mismatches"], json!(1));
        // The verdict is the report's answer, and the drivers print a second line
        // for it: a mismatched replay is not a sound arm even though it launched.
        graphs.captures = 1;
        assert!(graphs.replay_mismatch());
        assert_eq!(graphs.json()["verdict"], "replay_mismatch");
        assert_eq!(Witness::of(&[1, 2, 3]).len, 3);
        assert!(
            Witness::of(&[0u8; RETAIN_LIMIT + 1]).bytes.is_none(),
            "a full row is compared by digest"
        );
    }

    /// Two captures at different lengths share the page-locked pages, so the older
    /// graph is dropped when its pages were bound again: a replay would read the
    /// newer capture's bytes.
    #[test]
    fn an_overlapping_page_set_drops_the_older_graph() {
        let mut graphs = PrefillGraphs::with_arm(Arm::Replay);
        let first = ids(1, 8);
        let second = ids(2, 16);
        for _ in 0..3 {
            graphs.begin_forward(&first);
        }
        graphs.attach_test_graph(8, 1_000, vec![(0x2000, 0), (0x2000, 1)], 1);
        for _ in 0..3 {
            graphs.begin_forward(&second);
        }
        graphs.attach_test_graph(16, 2_000, vec![(0x2000, 1)], 1);
        graphs.drop_overlapping(16);
        assert!(
            graphs.buckets.get(&16).and_then(|b| b.graph.as_ref()).is_some(),
            "the newest stays"
        );
        assert!(
            graphs.buckets.get(&8).and_then(|b| b.graph.as_ref()).is_none(),
            "the older graph named a page the newer capture overwrote"
        );
        assert!(graphs.json()["invalidations"]
            .as_array()
            .is_some_and(|rows| rows.iter().any(|row| row
                .as_str()
                .unwrap_or("")
                .contains("overwrote"))));
    }

    /// The address surface: a growth of the position table invalidates every graph
    /// captured before it, and the invalidation is reported.
    #[test]
    fn a_position_growth_invalidates_every_graph() {
        let mut graphs = PrefillGraphs::with_arm(Arm::Replay);
        let prompt = ids(1, 8);
        for _ in 0..3 {
            graphs.begin_forward(&prompt);
        }
        graphs.attach_test_graph(8, 1_000, Vec::new(), 1);
        let before = graphs.growths;
        graphs.check_growths(before + 1);
        assert!(
            graphs.buckets.get(&8).and_then(|b| b.graph.as_ref()).is_none(),
            "the graph named an address the growth moved"
        );
        let invalidations = graphs.json()["invalidations"].as_array().cloned().unwrap_or_default();
        assert_eq!(invalidations.len(), 1);
        assert!(invalidations[0].as_str().unwrap_or("").contains("address moved"));
        // The capture took the destination plan with it, so the length has to warm a
        // new reference (and a new plan) before it can capture again.
        assert_eq!(
            graphs.begin_forward(&prompt),
            REFERENCE,
            "a length whose graph was invalidated re-records its reference"
        );
        assert_eq!(graphs.begin_forward(&prompt), Step::Capture);
    }

    /// The module's report carries the placement, the switch, the node count and the
    /// region's boundary, so a manifest can be read without the source. A run that
    /// captured nothing says so instead of implying a graph.
    #[test]
    fn the_report_names_the_placement_the_switch_and_the_node_count() {
        let mut graphs = PrefillGraphs::with_arm(Arm::Replay);
        let prompt = ids(1, 8);
        for _ in 0..3 {
            graphs.begin_forward(&prompt);
        }
        graphs.attach_test_graph(8, 1_234, Vec::new(), 1);
        let report = graphs.json();
        assert_eq!(report["arm"], "replay");
        assert_eq!(report["env"], ENV);
        assert_eq!(report["switch"]["default"], "off");
        assert_eq!(report["graph_nodes"], json!(1_234));
        assert_eq!(report["graph_nodes_by_length"]["8"], json!(1_234));
        assert!(report["placement"].as_str().unwrap_or("").contains("sampler"));
        let outside = report["capture_region"]["outside"].as_array().cloned().unwrap_or_default();
        let names: Vec<&str> = outside.iter().filter_map(|value| value.as_str()).collect();
        assert!(names.iter().any(|name| name.contains("s21_lm_head")), "{names:?}");
        assert!(names.iter().any(|name| name.contains("sampler")), "{names:?}");
        assert!(report["logits"]["sampler"].as_str().unwrap_or("").contains("outside"));
        let line = graphs.log_line();
        assert!(line.contains("arm=replay"), "{line}");
        assert!(line.contains("nodes=1234"), "{line}");
        assert_eq!(first_difference(&[1, 2], &[1, 2]), "none");
        assert_eq!(first_difference(&[1], &[1, 2]), "length 1 != 2");
    }
}
