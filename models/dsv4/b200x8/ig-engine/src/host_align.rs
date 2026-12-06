//! Stage-2 Q3 (axis A long grid) B7 host alignment -- default off.
//!
//! Upstream shape (vLLM 0.29.0, the local copy under the sandbox vllm-sdist
//! tree): the DSV4 decoder layer forward is a pure op sequence with no host
//! drain anywhere in the layer path (vllm/models/deepseek_v4/nvidia/model.py,
//! decoder layer forward at line 1147 and the layer loop at line 1609; that
//! file contains no synchronize / .item() / .cpu() call), the runner enters the
//! model once per step (vllm/v1/worker/gpu_model_runner.py, execute_model at
//! line 4249) and the whole forward is graph wrapped
//! (vllm/compilation/cuda_graph.py, CUDAGraphWrapper at line 145). The archived
//! nsys census of an upstream DP8+EP8 R=1 pass is 50.535 launches per layer per
//! rank with H2D 9 / D2H 2 over the whole 43-layer window, that
//! is: no per-layer page table upload and no per-layer readback.
//!
//! Our lane (the ig-ep-cli device hooks) already shares the no-per-layer-host-
//! sync property for the fixed-receive configuration, so the remaining B7 lever
//! is the host emission count itself. This module owns the policy and the
//! census for the three emissions that are provably redundant on that lane:
//!
//! 1. cudaSetDevice when the calling thread already sits on that device
//!    (ig_kernels::get_device() == target): setting the same device again is a
//!    documented no-op.
//! 2. The dispatch input pack on a DP-idle rank: the very next emission zeroes
//!    the same buffer, so the pack is dead by construction.
//! 3. The fixed-receive padding zeroing on the AgRs decode carrier: the
//!    all-gather fetch writes every receive row (deep_ep_agrs_kernels.cu line
//!    131: one block per world row; decode-only by construction in
//!    deep_ep_cabi.cpp line 265), so no padding row can survive into a consumer.
//!
//! Default off: with IG_HOST_ALIGN unset (or "0") every rule above is disabled,
//! the emitted call sequence is byte for byte the shipped one, and this module
//! adds one cached env read per hook call. Invalid values fail loud with the
//! token IG_HOST_ALIGN_REFUSED; a request on a lane where the rules are not
//! provable is refused, never silently downgraded.
//!
//! Pure host code: no CUDA call, no device work, and the census is a relaxed
//! atomic add behind one cached branch.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// Switch name. Unset / "" / "0" => Policy::Off; "1" => Policy::Align.
pub const ENV_SWITCH: &str = "IG_HOST_ALIGN";
/// Optional live census ("1" arms it). Measurement only, no behaviour change.
pub const ENV_COUNT: &str = "IG_HOST_ALIGN_COUNT";
/// Fail-loud token for every refused request.
pub const REFUSE_TOKEN: &str = "IG_HOST_ALIGN_REFUSED";
/// Stable token printed by the live census report.
pub const CENSUS_TOKEN: &str = "HOST_ALIGN_CENSUS";

/// Host-alignment policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Shipped behaviour: every emission is issued exactly as before.
    Off,
    /// Drop the three provably redundant emissions described in the module doc.
    Align,
}

impl Policy {
    /// Parse the switch value. Pure: the caller reads the environment.
    pub fn from_env_value(value: Option<&str>) -> Result<Policy, String> {
        match value {
            None | Some("") | Some("0") => Ok(Policy::Off),
            Some("1") => Ok(Policy::Align),
            Some(other) => Err(format!(
                "{}: {}={:?} is not 0 or 1; refusing instead of guessing a policy",
                REFUSE_TOKEN, ENV_SWITCH, other
            )),
        }
    }

    /// Parse the process environment once and cache it. Failures stay sticky:
    /// every later call returns the same refusal.
    pub fn cached() -> Result<Policy, String> {
        static POLICY: OnceLock<Result<Policy, String>> = OnceLock::new();
        POLICY
            .get_or_init(|| Policy::from_env_value(std::env::var(ENV_SWITCH).ok().as_deref()))
            .clone()
    }

    /// True when the aligned emission policy is requested.
    pub fn is_on(self) -> bool {
        matches!(self, Policy::Align)
    }
}

/// One host emission site of a device-hook layer step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Emit {
    /// cudaSetDevice (thread current device switch).
    SetDevice,
    /// Dispatch input pack (bf16 cast into the dispatch staging buffer).
    PackInput,
    /// Zero of the dispatch staging buffer on a DP-idle rank.
    ZeroIdleInput,
    /// Device-side router selection widen (i32 -> i64).
    RouterCast,
    /// Device-side router weight copy.
    RouterCopy,
    /// Legacy router selection host upload (two emissions, device route off).
    RouterUpload,
    /// One padding zeroing emission of the fixed-receive scheme (4 per step).
    ZeroRecv,
    /// Event record (either stream).
    EventRecord,
    /// Event wait (either stream).
    EventWait,
    /// Token profiler mark (inert unless the pool is armed).
    Mark,
    /// DeepEP dispatch C ABI entry (deep_ep_dispatch / deep_ep_dispatch_issue).
    DispatchAbi,
    /// DeepEP dispatch wait C ABI entry.
    DispatchWaitAbi,
    /// Receive-row bf16 -> f32 unpack.
    UnpackRecv,
    /// Local -> global top-k id remap (static device table).
    Remap,
    /// Engine routed-expert chain (one entry point, its kernels inside).
    ExpertChain,
    /// Row-out pack for the combine.
    PackRowout,
    /// DeepEP combine C ABI entry.
    CombineAbi,
    /// Combined bf16 -> f32 unpack into the layer output.
    UnpackOut,
}

impl Emit {
    /// Stable short name used by the census lines and the scaffold.
    pub fn as_str(self) -> &'static str {
        match self {
            Emit::SetDevice => "set_device",
            Emit::PackInput => "pack_input",
            Emit::ZeroIdleInput => "zero_idle_input",
            Emit::RouterCast => "router_cast",
            Emit::RouterCopy => "router_copy",
            Emit::RouterUpload => "router_upload",
            Emit::ZeroRecv => "zero_recv",
            Emit::EventRecord => "event_record",
            Emit::EventWait => "event_wait",
            Emit::Mark => "mark",
            Emit::DispatchAbi => "dispatch_abi",
            Emit::DispatchWaitAbi => "dispatch_wait_abi",
            Emit::UnpackRecv => "unpack_recv",
            Emit::Remap => "remap",
            Emit::ExpertChain => "expert_chain",
            Emit::PackRowout => "pack_rowout",
            Emit::CombineAbi => "combine_abi",
            Emit::UnpackOut => "unpack_out",
        }
    }
}

/// Shape of one device-hook layer step (pre hook + post hook) as the caller
/// sees it. Every field is already decided by the shipped lane configuration,
/// so the plan below is a pure function of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerCfg {
    /// Thread current device already equals the rank device.
    pub device_switch_redundant: bool,
    /// DP-idle rank sentinel row (dispatch input zeroed right after the pack).
    pub dp_idle: bool,
    /// Device router selection view present (IG_EP_DEVICE_ROUTE=1).
    pub device_route: bool,
    /// Fixed receive bound armed (IG_EP_FIXED_RECV=1, bound > 0).
    pub fixed_recv: bool,
    /// AgRs decode carrier is the transport the C ABI takes for this step.
    pub agrs_decode: bool,
    /// Receive row count is positive (the post hook body runs).
    pub nrecv_positive: bool,
    /// Token profiler pool armed (adds two marks per hook pair).
    pub profile_armed: bool,
}

impl LayerCfg {
    /// The registered Q3 lane configuration: DP8+EP8 R=1 long grid, split
    /// device hook, device route, static device, fixed receive, AgRs decode
    /// carrier off for the prefill chunks, profiler off, all ranks active.
    pub fn q3_long_grid() -> LayerCfg {
        LayerCfg {
            device_switch_redundant: true,
            dp_idle: false,
            device_route: true,
            fixed_recv: true,
            agrs_decode: false,
            nrecv_positive: true,
            profile_armed: false,
        }
    }

    /// The same lane on a decode step (AgRs carrier active, one token).
    pub fn q3_decode() -> LayerCfg {
        LayerCfg {
            agrs_decode: true,
            ..LayerCfg::q3_long_grid()
        }
    }
}

/// Enumerate the emissions of one layer step under the given policy.
///
/// Policy::Off returns the shipped sequence; Policy::Align drops exactly the
/// rules listed in the module doc and nothing else.
pub fn layer_plan(cfg: &LayerCfg, policy: Policy) -> Vec<Emit> {
    let mut out = Vec::with_capacity(24);
    // --- pre hook ---------------------------------------------------------
    if !(policy.is_on() && cfg.device_switch_redundant) {
        out.push(Emit::SetDevice);
    }
    if !(policy.is_on() && cfg.dp_idle) {
        out.push(Emit::PackInput);
    }
    if cfg.dp_idle {
        out.push(Emit::ZeroIdleInput);
    }
    if cfg.device_route {
        out.push(Emit::RouterCast);
        out.push(Emit::RouterCopy);
    } else {
        out.push(Emit::RouterUpload);
        out.push(Emit::RouterUpload);
    }
    if cfg.fixed_recv && !(policy.is_on() && cfg.agrs_decode) {
        for _ in 0..4 {
            out.push(Emit::ZeroRecv);
        }
    }
    out.push(Emit::EventRecord);
    out.push(Emit::EventWait);
    if cfg.profile_armed {
        out.push(Emit::Mark);
        out.push(Emit::Mark);
    }
    out.push(Emit::DispatchAbi);
    // --- post hook --------------------------------------------------------
    if !(policy.is_on() && cfg.device_switch_redundant) {
        out.push(Emit::SetDevice);
    }
    out.push(Emit::DispatchWaitAbi);
    out.push(Emit::EventRecord);
    out.push(Emit::EventWait);
    if cfg.nrecv_positive {
        out.push(Emit::UnpackRecv);
        if cfg.device_route {
            out.push(Emit::Remap);
        }
        out.push(Emit::ExpertChain);
        out.push(Emit::PackRowout);
    }
    out.push(Emit::EventRecord);
    out.push(Emit::EventWait);
    out.push(Emit::CombineAbi);
    out.push(Emit::EventRecord);
    out.push(Emit::EventWait);
    out.push(Emit::UnpackOut);
    out
}

/// Counted plan: total plus a per-site histogram.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Census {
    /// Total emissions in the plan.
    pub total: usize,
    /// Per-site counts, ordered by site name for a stable printout.
    pub by_site: BTreeMap<&'static str, usize>,
}

/// Summarize a plan into a Census.
pub fn summarize(plan: &[Emit]) -> Census {
    let mut by_site: BTreeMap<&'static str, usize> = BTreeMap::new();
    for e in plan {
        *by_site.entry(e.as_str()).or_insert(0) += 1;
    }
    Census {
        total: plan.len(),
        by_site,
    }
}

/// Registered baseline for the Q3 long-grid lane plan (Policy::Off): the
/// histogram printed by `registered_plans_are_printable` must sum to this.
pub const Q3_LONG_GRID_OFF_TOTAL: usize = 25;
/// Registered baseline for the Q3 decode lane plan (Policy::Off).
pub const Q3_DECODE_OFF_TOTAL: usize = 25;
/// Aligned total for the Q3 long-grid lane (both device switches dropped).
pub const Q3_LONG_GRID_ALIGN_TOTAL: usize = 23;
/// Aligned total for the Q3 decode lane (switches plus AgRs padding zeroing).
pub const Q3_DECODE_ALIGN_TOTAL: usize = 19;

/// One-line census summary used by the dry-run and the scaffold.
pub fn census_line(label: &str, cfg: &LayerCfg, policy: Policy) -> String {
    let c = summarize(&layer_plan(cfg, policy));
    let sites: Vec<String> = c.by_site.iter().map(|(k, v)| format!("{}={}", k, v)).collect();
    format!(
        "HOST_ALIGN_PLAN label={} policy={} total={} {}",
        label,
        if policy.is_on() { "align" } else { "off" },
        c.total,
        sites.join(" ")
    )
}

// --- live census (measurement only, armed by IG_HOST_ALIGN_COUNT=1) --------

const SITE_SLOTS: usize = 18;
static LIVE: [AtomicU64; SITE_SLOTS] = [const { AtomicU64::new(0) }; SITE_SLOTS];
static LIVE_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// True when the live census is armed. Cached; reads the environment once.
pub fn counting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var(ENV_COUNT).ok().as_deref() == Some("1"))
}

fn slot(e: Emit) -> usize {
    match e {
        Emit::SetDevice => 0,
        Emit::PackInput => 1,
        Emit::ZeroIdleInput => 2,
        Emit::RouterCast => 3,
        Emit::RouterCopy => 4,
        Emit::RouterUpload => 5,
        Emit::ZeroRecv => 6,
        Emit::EventRecord => 7,
        Emit::EventWait => 8,
        Emit::Mark => 9,
        Emit::DispatchAbi => 10,
        Emit::DispatchWaitAbi => 11,
        Emit::UnpackRecv => 12,
        Emit::Remap => 13,
        Emit::ExpertChain => 14,
        Emit::PackRowout => 15,
        Emit::CombineAbi => 16,
        Emit::UnpackOut => 17,
    }
}

/// Count one issued emission. No-op unless the census is armed, so the shipped
/// path pays a single cached branch.
pub fn bump(e: Emit) {
    if counting() {
        LIVE[slot(e)].fetch_add(1, Ordering::Relaxed);
    }
}

/// Count one emission the aligned policy dropped.
pub fn bump_skipped() {
    if counting() {
        LIVE_SKIPPED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Render the live census as stable key=value tokens. Called once at the end of
/// a run (and by the dry-run); a process that never armed the census prints the
/// zero line, which is the honest reading rather than a missing value.
pub fn census_report() -> String {
    let mut parts: Vec<String> = Vec::with_capacity(SITE_SLOTS + 1);
    for e in [
        Emit::SetDevice,
        Emit::PackInput,
        Emit::ZeroIdleInput,
        Emit::RouterCast,
        Emit::RouterCopy,
        Emit::RouterUpload,
        Emit::ZeroRecv,
        Emit::EventRecord,
        Emit::EventWait,
        Emit::Mark,
        Emit::DispatchAbi,
        Emit::DispatchWaitAbi,
        Emit::UnpackRecv,
        Emit::Remap,
        Emit::ExpertChain,
        Emit::PackRowout,
        Emit::CombineAbi,
        Emit::UnpackOut,
    ] {
        parts.push(format!("{}={}", e.as_str(), LIVE[slot(e)].load(Ordering::Relaxed)));
    }
    parts.push(format!("skipped={}", LIVE_SKIPPED.load(Ordering::Relaxed)));
    format!("{} {}", CENSUS_TOKEN, parts.join(" "))
}

/// Decide whether the thread device switch must be issued.
///
/// Policy::Off always issues it (shipped behaviour). Policy::Align skips it when
/// the thread already sits on the target device, which cudaSetDevice treats as
/// a no-op; the caller passes the value of ig_kernels::get_device().
pub fn want_set_device(target: i32, current: i32, policy: Policy) -> bool {
    !(policy.is_on() && target == current)
}

/// Pure switch rule: issue unless the aligned policy is on, this is not the
/// first switch of the process, and the thread already sits on the target.
///
/// The first aligned switch is always issued on purpose. ig_kernels::set_device
/// runs the one-time device selection and peer-access setup (ensure_device,
/// ig-kernels/src/lib.rs:1548) and that setup probes every device with
/// cudaSetDevice, so it can leave the thread on another device; the following
/// cudaSetDevice(target) is what makes the thread current again. Skipping that
/// first call could therefore strand the thread on the last probed device,
/// which is the class of deferred-CUDA-error bug that once-block warns about.
pub fn switch_needed(target: i32, current: i32, policy: Policy, first_switch: bool) -> bool {
    if !policy.is_on() || first_switch {
        return true;
    }
    target != current
}

/// Wiring-site decision. Supplies the first-switch flag from a process-wide
/// latch, so the pure rule above stays testable.
pub fn want_switch(target: i32, current: i32, policy: Policy) -> bool {
    static FIRST_SWITCH_DONE: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);
    let first = policy.is_on() && !FIRST_SWITCH_DONE.swap(true, Ordering::SeqCst);
    switch_needed(target, current, policy, first)
}

/// Refuse an aligned request on a lane where the rules are not provable.
pub fn require_lane(device_resident: bool, policy: Policy) -> Result<(), String> {
    if policy.is_on() && !device_resident {
        return Err(format!(
            "{}: {}=1 needs the device-resident hook lane (IG_EP_DEEPE_CABI=1 + IG_EP_DEVICE_RESIDENT=1); the host lane has no aligned emission set",
            REFUSE_TOKEN, ENV_SWITCH
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Zero-safe site lookup: an absent site means zero emissions.
    fn n(c: &Census, site: &str) -> usize {
        *c.by_site.get(site).unwrap_or(&0)
    }

    #[test]
    fn off_is_the_registered_baseline() {
        let cfg = LayerCfg::q3_long_grid();
        assert_eq!(layer_plan(&cfg, Policy::Off).len(), Q3_LONG_GRID_OFF_TOTAL);
        let dec = LayerCfg::q3_decode();
        assert_eq!(layer_plan(&dec, Policy::Off).len(), Q3_DECODE_OFF_TOTAL);
    }

    #[test]
    fn off_ignores_every_alignable_field() {
        let cfg = LayerCfg::q3_long_grid();
        let other = LayerCfg {
            device_switch_redundant: false,
            dp_idle: true,
            ..cfg
        };
        let a = summarize(&layer_plan(&cfg, Policy::Off));
        let b = summarize(&layer_plan(&other, Policy::Off));
        for site in ["set_device", "pack_input", "zero_recv"] {
            assert_eq!(n(&a, site), n(&b, site), "site moved: {}", site);
        }
        assert_eq!(n(&b, "zero_idle_input"), 1);
    }

    #[test]
    fn align_drops_exactly_the_registered_sites() {
        let cfg = LayerCfg::q3_long_grid();
        let off = summarize(&layer_plan(&cfg, Policy::Off));
        let on = summarize(&layer_plan(&cfg, Policy::Align));
        assert_eq!(n(&off, "set_device"), 2);
        assert_eq!(n(&on, "set_device"), 0, "both switches must go");
        assert_eq!(n(&on, "pack_input"), 1, "pack stays on an active rank");
        for (site, k) in off.by_site.iter() {
            if *site == "set_device" {
                continue;
            }
            assert_eq!(n(&on, site), *k, "site must not move: {}", site);
        }
        assert_eq!(on.total, Q3_LONG_GRID_ALIGN_TOTAL);
    }

    #[test]
    fn align_skips_the_idle_pack_and_the_agrs_padding_zeroing() {
        let idle = LayerCfg {
            dp_idle: true,
            ..LayerCfg::q3_long_grid()
        };
        let off = summarize(&layer_plan(&idle, Policy::Off));
        let on = summarize(&layer_plan(&idle, Policy::Align));
        assert_eq!(n(&off, "pack_input"), 1);
        assert_eq!(n(&on, "pack_input"), 0, "dead pack must go");
        assert_eq!(n(&on, "zero_idle_input"), 1, "the zero stays");

        let dec = LayerCfg::q3_decode();
        let off = summarize(&layer_plan(&dec, Policy::Off));
        let on = summarize(&layer_plan(&dec, Policy::Align));
        assert_eq!(n(&off, "zero_recv"), 4);
        assert_eq!(n(&on, "zero_recv"), 0, "fetch overwrites every row");
        assert_eq!(on.total, Q3_DECODE_ALIGN_TOTAL);
        let prefill = LayerCfg::q3_long_grid();
        assert_eq!(n(&summarize(&layer_plan(&prefill, Policy::Align)), "zero_recv"), 4);
    }

    #[test]
    fn invalid_values_fail_loud() {
        for v in ["2", "-1", "true", "on", " ", "00", "align"] {
            let e = Policy::from_env_value(Some(v)).expect_err("must refuse");
            assert!(e.contains(REFUSE_TOKEN), "{}: {}", v, e);
        }
        assert_eq!(Policy::from_env_value(None), Ok(Policy::Off));
        assert_eq!(Policy::from_env_value(Some("")), Ok(Policy::Off));
        assert_eq!(Policy::from_env_value(Some("0")), Ok(Policy::Off));
        assert_eq!(Policy::from_env_value(Some("1")), Ok(Policy::Align));
    }

    #[test]
    fn lane_guard_refuses_the_host_path() {
        assert!(require_lane(true, Policy::Align).is_ok());
        assert!(require_lane(false, Policy::Off).is_ok());
        let e = require_lane(false, Policy::Align).expect_err("must refuse");
        assert!(e.contains(REFUSE_TOKEN), "{}", e);
    }

    /// Print the registered plans so the scaffold can quote the real code's
    /// counts instead of a hand copy. The assertions make the printout safe to
    /// consume: a plan that drifts fails here before it reaches a judgement.
    #[test]
    fn registered_plans_are_printable() {
        for (label, cfg, policy) in [
            ("q3_long_grid", LayerCfg::q3_long_grid(), Policy::Off),
            ("q3_long_grid", LayerCfg::q3_long_grid(), Policy::Align),
            ("q3_decode", LayerCfg::q3_decode(), Policy::Off),
            ("q3_decode", LayerCfg::q3_decode(), Policy::Align),
        ] {
            let c = summarize(&layer_plan(&cfg, policy));
            assert_eq!(c.total, layer_plan(&cfg, policy).len());
            println!("{}", census_line(label, &cfg, policy));
        }
    }

    #[test]
    fn device_switch_rule_is_off_identity() {
        assert!(want_set_device(3, 3, Policy::Off));
        assert!(want_set_device(3, 0, Policy::Off));
        assert!(!want_set_device(3, 3, Policy::Align));
        assert!(want_set_device(3, 0, Policy::Align));
    }

    #[test]
    fn first_aligned_switch_is_always_issued() {
        // The first switch carries the one-time device and peer setup, so it
        // may never be skipped, whatever the current device reads.
        assert!(switch_needed(3, 3, Policy::Align, true));
        assert!(switch_needed(0, 0, Policy::Align, true));
        // Later switches follow the rule.
        assert!(!switch_needed(3, 3, Policy::Align, false));
        assert!(switch_needed(3, 4, Policy::Align, false));
        // Off never skips.
        assert!(switch_needed(3, 3, Policy::Off, false));
    }
}
