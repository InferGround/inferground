//! The two w8a8 switches, their resolution table, and the activation arm in
//! front of the grouped GEMM.
//!
//! # What this module is for
//!
//! The w8a8 path replaces the f32-activation scalar GEMM with activation quantisation plus
//! a block-scaled tensor-core GEMM. The specification splits that into two attributable
//! steps: the quant-dequant arm adds **only** the activation quantisation error (the GEMM
//! stays the old scalar one, same arithmetic order), and the `mma` arm adds **only** the
//! reduction-order change. This module owns the two switches and the decision table over
//! them; the quant-dequant bridge and the `mma` dispatch both live behind that table.
//!
//! # HD2: w8a8 is always opt-in
//!
//! Both switches default to off, and "off" means the pre-w8a8 tree: [`switches`] resolves to
//! [`W8a8Switches::OFF`] and every caller takes the f32 baseline path without allocating a
//! quantisation buffer, launching a kernel or changing a single bit. The default release
//! shape stays the f32-activation baseline; "isomorphic to vLLM" is a statement about the
//! `IG_MIMO26F_W8A8=1` configuration only.
//!
//! # The four combinations (gate `G-P6-1.9` (1))
//!
//! | `IG_MIMO26F_W8A8` | `IG_MIMO26F_W8A8_GEMM` | resolved arm | behaviour |
//! | -- | -- | -- | -- |
//! | `0` / unset | `0` / unset / `scalar` | [`ActivationArm::F32Baseline`] | old GEMM, no quantiser, no extra buffer (the bit-exact default) |
//! | `1` | `0` / unset / `scalar` | [`ActivationArm::QuantDequant`] | quantise -> dequantise -> the **same** old GEMM |
//! | `0` / `1` | `1` / `mma` | [`GemmArm::Mma`] | the block-scaled tensor-core GEMM: the arm quantises the activation itself and the kernel folds one `s_a*s_w` per 128-K block |
//!
//! The `mma` arm is a dispatch, not a parse-time refusal. The arm reads e4m3
//! activations plus their `1x128` scales (that is its input format, not a second activation
//! switch), so selecting it quantises the activation - reported in the witness as
//! [`MMA_PATH`] with `activation_dtype=e4m3` and `dequantised=no`. `IG_MIMO26F_W8A8=0` with
//! `IG_MIMO26F_W8A8_GEMM=scalar` stays the bit-exact baseline; the switch-off judge below only
//! speaks about that combination (spec `G-P6-1.1`: `IG_MIMO26F_W8A8=0` **and** GEMM unset or
//! `scalar`).
//!
//! An unrecognised value on either switch, and a build without the tensor-core entry, are
//! **named refusals**, never a silent default (`G-P6-1.9` (3), invariant I-4): "requested
//! but unavailable" must never look like "ran the scalar one anyway".
//!
//! # Why the quant-dequant arm's dequantisation is host code here
//!
//! The activation quantiser comes as an f32 host twin plus a device entry, with a host
//! dequantiser; the compiled dequantisation belongs to the `mma` arm's block GEMM, which reads
//! `q`/`s` directly and dequantises one 128-K block per scale slot in the kernel. The scalar
//! arm keeps the quant-dequant bridge: it quantises on the device, reads the e4m3 bytes and
//! the f32 scales back, and calls [`dequant_host`] -- the exact function the sandbox lane
//! calls through [`quant_dequant_host`]. The `mma` arm never dequantises on the host.

use std::sync::OnceLock;

use mimo26f_kernels::act_quant::{act_dequant_dynamic_f32_host, act_quant_dynamic_f32_host};
use mimo26f_kernels::fp8_layout::{act_groups, FP8_BLOCK};
use mimo26f_kernels::{Fp8Error, Fp8ScaleFmt};

use crate::{Error, Result};

/// The activation-arm switch (`G-P6-1.1`, `G-P6-1.9`).
pub const W8A8_ENV: &str = "IG_MIMO26F_W8A8";

/// The GEMM-arm switch (the `mma` arm dispatches on it; quant-dequant pins it to `scalar`).
pub const W8A8_GEMM_ENV: &str = "IG_MIMO26F_W8A8_GEMM";

/// The identity of the GEMM both scalar-GEMM arms (f32 baseline and quant-dequant) call.
///
/// It is the string `forward_device::GROUPED_GEMM_PLAIN` carries, and a test pins the two
/// together: the witness below cannot claim "the old GEMM" while the engine calls
/// something else.
pub const OLD_GEMM: &str = "grouped_gemm::grouped_gemm (GroupedGemmKind::Plain)";

/// The identity of the block-scaled GEMM the `mma` arm calls.
///
/// The kernel symbol is the selected GEMM family's; the wrapper is `grouped_gemm::w8a8_gemm_device`. A
/// witness that reports this string cannot also be running the scalar kernel.
pub const MMA_GEMM: &str = "grouped_gemm::w8a8_gemm_device (mimo26f_w8a8_gemm_kernel)";

/// The witness path of the tensor-core arm.
///
/// It is not [`ActivationArm::QuantDequant`] on purpose: the `mma` arm quantises as part
/// of its input format and does **not** dequantise to f32 on the host, so a witness that
/// reported the quant-dequant arm would hide which of the two GEMMs ran.
pub const MMA_PATH: &str = "w8a8-quant-mma";

/// The f32 control lane's measured device digest (`e5-accept.sh` `E5_PIN_SHA_F32`):
/// the **recorded reference**, no longer the baseline.
///
/// This is the digest of the `arm=off` / `kernel_used=grouped_gemm_plain` lane. A control
/// lane must still reproduce it, because it is the object the w8a8 drift is measured
/// against; it may never be silently dropped from an arm lane's evidence (the arm lane
/// carries it as `control_sha=`).
///
/// History: this constant was first the **comparison object** of the arm gate. A probe
/// measured why that comparison is the wrong one (the quantiser is not inert), and a later
/// measurement showed that the old value `254e4405b64343f0` came from a lane submitted with
/// `IG_MIMO26F_W8A8=1 IG_MIMO26F_W8A8_GEMM=1`: it is the `mma` arm's digest, not the f32 baseline. The
/// two pins were then recorded separately and this constant moved to the measured f32 value
/// `775dacea9fee4cd4`. The human re-baseline of 2026-10-22 made the w8a8 arm the baseline;
/// this digest stays as the recorded f32 reference and its deviation
/// ([`W8A8_VS_F32_KNOWN_DRIFT_REL`]) is a known drift, never a failure.
///
/// `MATH-EQ` is a **different object**: the arm against a same-shape host twin (also
/// quantising, f64 accumulation) under `2e-5`. The drift below is against this f32 row and
/// must never be read as, or compared to, `MATH-EQ`.
pub const F32_BASELINE_LOGITS_SHA: u64 = 0x775d_acea_9fee_4cd4;

/// The w8a8 arm's device digest: **the `B-ANCHOR` baseline after the human re-baseline**
/// (measured on the 2026-10-22 lease; that day's human re-baseline re-based on it).
///
/// Measured from the `arm=s4` / `kernel_used=mimo26f_w8a8_gemm_kernel` lane
/// (`no-op=no`, `top1=64`) of the 2026-10-22 B200 lease that re-based the anchor.
///
/// `B-ANCHOR` is now three things, in this order:
/// (a) an `arm=s4` lane reproduces **this** digest (reproducibility of the new baseline);
/// (b) the greedy `top1` stays `64` (see [`W8A8_ANCHOR_TOP1`]);
/// (c) the f32 control lane keeps measuring [`F32_BASELINE_LOGITS_SHA`], and the deviation
///     between the two ([`W8A8_VS_F32_KNOWN_DRIFT_REL`]) is recorded as a **known drift** --
///     never a failure and never dropped from the evidence.
///
/// The deviation is structural: e4m3 activation quantisation plus 1x128 block scaling
/// against an f32 row. It is not a defect and not a band: `B-ANCHOR` has no `rel` threshold
/// any more. The old `5e-3` band belonged to the f32-vs-f32 world before the arm existed.
pub const W8A8_ARM_LOGITS_SHA: u64 = 0x254e_4405_b643_43f0;

/// The greedy top-1 both the w8a8 baseline and the f32 reference preserve (`B-ANCHOR` b).
///
/// A lane whose `top1` is not this value has moved the anchor, which is a reviewed change,
/// never a silent one.
pub const W8A8_ANCHOR_TOP1: u32 = 64;

/// The measured `rel` of the w8a8 arm against the f32 control reference: a **known drift**.
///
/// Value `6.366414e-2` (basis `topk`, `n=32`, `max_abs=8.211250e-1`) from the same lease
/// (its f32 control lane and its arm lane, `top1_match=yes`). The cause is the execution form itself: e4m3 activation quantisation
/// (`2^-4` relative grid) plus `1x128` block scaling, against an f32 row whose reduction
/// order also differs. It is a known drift of the re-based `B-ANCHOR`; it is **not** a failure and it is **not** a
/// `MATH-EQ` reading (that band is `2e-5` and its object is the same-shape host twin).
pub const W8A8_VS_F32_KNOWN_DRIFT_REL: f64 = 6.366414e-2;

/// The `max_abs` of the same known drift (the numerator behind
/// [`W8A8_VS_F32_KNOWN_DRIFT_REL`]), recorded so the drift can be reported with its scale.
pub const W8A8_VS_F32_KNOWN_DRIFT_MAX_ABS: f64 = 8.211250e-1;

/// The env var the control lane's digest is carried in for the arm lane of the same job.
///
/// The control digest is a 16-hex `logits_sha` measured by a process whose witness resolved
/// to `arm=off` **inside the same lease** (same broker job). A value without the matching
/// [`CONTROL_JOB_ENV`] -- or with a job that is not this process's `IG_MIMO26F_RUN_ID` -- is
/// not a control and is ignored by name (`no-op=unjudged`).
pub const CONTROL_SHA_ENV: &str = "IG_MIMO26F_W8A8_CONTROL_SHA";

/// The broker job id the control digest was measured under.
pub const CONTROL_JOB_ENV: &str = "IG_MIMO26F_W8A8_CONTROL_JOB";

/// The id of the run (one job of the runner that starts the lanes), exported into every
/// process of that run; the control and arm lanes of one run share it.
pub const JOB_ENV: &str = "IG_MIMO26F_RUN_ID";

/// A control digest together with the lease that measured it.
///
/// Carried from the control process to the arm process as the env pair
/// `IG_MIMO26F_W8A8_CONTROL_SHA` / `IG_MIMO26F_W8A8_CONTROL_JOB`; the paired runner also keeps the
/// same two values in `w8a8-control.sha` under the lane for a reader. The pair is accepted
/// only when the job is a real broker id and equals this process's job, so a digest copied
/// from another lease is refused rather than silently compared.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ControlDigest {
    /// The control lane's `logits_sha`.
    pub sha: u64,
    /// The broker job the control lane ran in.
    pub job: String,
}

/// Parse a control digest from a lookup (`std::env::var` in production, a map in tests).
///
/// Returns `None` when either half is missing or malformed, when the job is not a real
/// broker id (`direct`/`pending`/empty is not a lease), or when the job differs from this
/// process's job. `None` is the named `no-op=unjudged` outcome, never a pass.
pub fn control_digest_from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Option<ControlDigest> {
    let sha = parse_digest_hex(lookup(CONTROL_SHA_ENV)?.trim())?;
    let job = lookup(CONTROL_JOB_ENV)?.trim().to_string();
    if !is_lease_job(&job) {
        return None;
    }
    let this_job = lookup(JOB_ENV)?.trim().to_string();
    if !is_lease_job(&this_job) || this_job != job {
        return None;
    }
    Some(ControlDigest { sha, job })
}

/// The control digest this process was handed, if any ([`control_digest_from_lookup`]).
pub fn control_digest() -> Option<ControlDigest> {
    control_digest_from_lookup(|name| std::env::var(name).ok())
}

/// A broker job id, never the `direct`/`pending` placeholders.
fn is_lease_job(job: &str) -> bool {
    !job.is_empty() && job != "direct" && job != "pending"
}

/// Exactly 16 hex digits, non-zero: the digest shape the producer prints.
fn parse_digest_hex(text: &str) -> Option<u64> {
    if text.len() != 16 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let sha = u64::from_str_radix(text, 16).ok()?;
    (sha != 0).then_some(sha)
}

/// Which arm a lane's witness says actually ran.
///
/// Derived from the recorded dispatch and the quantiser counters -- the same
/// [`W8a8LaneWitness`] that carries `kernel_used` -- never from the env. The digest line
/// prints it, so a reader can tell which arm produced the digest that follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArmState {
    /// The f32 baseline: the plain GEMM with no quantiser work. This lane is the control.
    Off,
    /// The quant-dequant bridge: quantise -> dequantise -> the plain GEMM.
    S2,
    /// The `mma` tensor-core arm: e4m3 activations plus block scales into the w8a8 GEMM.
    S4,
    /// No dispatch (or a mixed one) was recorded: the arm cannot be claimed.
    Unrecorded,
}

impl ArmState {
    /// The name the digest line and the verdict line carry.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::S2 => "s2",
            Self::S4 => "s4",
            Self::Unrecorded => "unrecorded",
        }
    }

    /// Whether this is an arm whose digest must move (the control is `off`).
    pub fn is_arm(self) -> bool {
        matches!(self, Self::S2 | Self::S4)
    }
}

// ---------------------------------------------------------------------------
// w8a8 `MATH-EQ` / `B-ANCHOR`: the rel carrier and the `rel` producer
// ---------------------------------------------------------------------------
//
// Why this exists: the two 2026-10-22 lanes (control `20261022-203140` and
// arm `20261022-204806`) both passed their gates, but the only number that crossed the
// process boundary was a 16-hex `logits_sha`. A digest cannot be differenced, so `MATH-EQ`
// (`rel <= 2e-5`) and the `rel` half of `B-ANCHOR` had no computable value at all: the
// judge demanded a `mimo26f-p6w1-step ... rel=` row and nothing in the tree wrote one.
//
// The carrier is the smallest honest object that makes those numbers computable without
// shipping a 154880-wide f32 row between processes: the control lane's top-k logit values
// **at their indices** for the prompt's last position, plus the digest over the full row
// (`sha=`, the same FNV-1a 64 the digest line prints) and the lease that measured them. The
// arm lane reads it, takes its own value at each carried index, and reports
//
//     rel = max|arm - control| / max|control|        over the carried indices
//
// (`rel_basis=topk`, `n` = the number of carried indices). This is a **restricted** ratio,
// not the full-vocabulary one: it is a number to report, not a new band, and the judge
// compares it against the existing `2e-5` constant. A `rel_basis=full` carrier (the whole
// row) would be the same ratio over every index; nothing here produces one, and the field
// exists so that a future full carrier cannot be confused with this one.
//
// The pairing rules are the same-lease rules of [`control_digest`]: the carrier's `job=`
// must equal the handed `IG_MIMO26F_W8A8_CONTROL_JOB`, the carrier's `sha=` must equal the handed
// `IG_MIMO26F_W8A8_CONTROL_SHA`, and that job must equal this process's own `IG_MIMO26F_RUN_ID`.
// A `direct` job, a cross-job pair and a carrier from another lease are named refusals that
// produce no `rel` line at all (the judge then refuses the lane by name).

/// The env var naming the carrier exchanged inside one pair.
///
/// One variable on purpose: the pair wrapper (`scripts/mimo26f/p6w1-w8a8-pair.sh`) hands the
/// same path to both processes, so the control lane (`arm=off`) writes it and the arm lane
/// (`arm=s2|s4`) reads it. A lane run without it prints neither a carrier nor a `rel` row,
/// which the judge reports as `no rel producer output` instead of a green.
pub const CONTROL_CARRIER_ENV: &str = "IG_MIMO26F_W8A8_CONTROL_CARRIER";

/// The carrier's fixed filename next to `w8a8-control.sha`.
pub const CONTROL_CARRIER_NAME: &str = "w8a8-control.topk";

/// The env var carrying the quant-dequant arm's whole `mimo26f-p6w1-step ... rel=` row into
/// the `mma` arm.
///
/// The `B-STEP` band needs `rel_s2` (quant-dequant) and `rel_s4` (`mma`) side by side in one
/// row, and one producer process can only measure one arm (the switch is read once). The pair
/// driver therefore runs the quant-dequant lane first and hands its emitted row, verbatim, to
/// the `mma` lane. The `mma` lane re-checks that row's arm, basis, control digest and control
/// job against its own carrier before it prints the combined row; a mismatched or missing
/// quant-dequant row is a named refusal, never a half-filled B-STEP line.
pub const BSTEP_S2_ROW_ENV: &str = "IG_MIMO26F_W8A8_BSTEP_S2_ROW";

/// The carrier's first token: a greppable artifact kind, not a bare number dump.
pub const CARRIER_KIND: &str = "mimo26f-p6w1-carrier";

/// The carrier format version a reader accepts; any other value is a named refusal.
pub const CARRIER_VERSION: u32 = 1;

/// How many control logits are carried (the top-k of the prompt's last position).
///
/// 32 keeps the artifact a few hundred bytes and still covers the logits that dominate the
/// denominator `max|control|`. It is a carrier-width constant, not a tolerance.
pub const CARRIER_TOP_K: usize = 32;

/// The `rel_basis=` value this producer emits.
pub const REL_BASIS_TOPK: &str = "topk";

/// One control lane's carried logits, exactly as the arm lane needs them.
#[derive(Clone, PartialEq, Debug)]
pub struct RelCarrier {
    /// Which arm produced the carrier: always `off` (a control); anything else is refused.
    pub arm: String,
    /// The broker job that measured it.
    pub job: String,
    /// The token-id prompt, printed as the lane prints it (`3,5,7`).
    pub prompt: String,
    /// The width of the full logits row the `sha` covers.
    pub vocab: usize,
    /// `topk` (this carrier) or `full` (a whole-row carrier; never produced here).
    pub basis: String,
    /// FNV-1a 64 over the full f32 logits row: the same value the digest line prints.
    pub sha: u64,
    /// The control lane's greedy top-1, carried so `B-ANCHOR`'s `top1` half is checkable.
    pub top1: u32,
    /// Carried indices, ascending (a stable, diff-friendly order).
    pub indices: Vec<u32>,
    /// The control's value at each carried index, in the same order.
    pub values: Vec<f32>,
}

impl RelCarrier {
    /// How many logits this carrier carries.
    pub fn len(&self) -> usize {
        self.indices.len()
    }

    /// Whether the carrier carries nothing (a reader refuses that).
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }
}

/// The `rel` a carrier yields against one lane's logits: a restricted relative difference.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RelReading {
    /// `max|arm - control| / max|control|` over the carried indices.
    pub rel: f64,
    /// `max|arm - control|` (the same numerator, reported so a reader sees the scale).
    pub max_abs: f64,
    /// `max|control|`, the denominator.
    pub control_max_abs: f64,
    /// How many carried indices were compared.
    pub n: usize,
}

/// The top-k logit indices of one f32 row, ascending.
///
/// Deterministic by construction: `f32::total_cmp` orders every bit pattern (so repeats and
/// NaN do not make the selection depend on the input order), ties break on the smaller
/// index, and the result is then sorted by index so the carrier is stable across runs.
pub fn top_k_indices(logits: &[f32], k: usize) -> Vec<u32> {
    let mut all: Vec<u32> = (0..logits.len() as u32).collect();
    all.sort_by(|a, b| {
        logits[*b as usize]
            .total_cmp(&logits[*a as usize])
            .then(a.cmp(b))
    });
    all.truncate(k.min(logits.len()));
    all.sort_unstable();
    all
}

/// Build the control carrier from a lane's full logits row.
///
/// `sha` is the whole-row digest the digest line already printed; `job` is this process's
/// `IG_MIMO26F_RUN_ID` (or `direct` when it has none, which the arm lane then refuses).
pub fn carrier_from_logits(
    logits: &[f32],
    sha: u64,
    top1: u32,
    prompt: &str,
    job: &str,
) -> RelCarrier {
    let indices = top_k_indices(logits, CARRIER_TOP_K);
    let values = indices
        .iter()
        .map(|i| logits[*i as usize])
        .collect::<Vec<_>>();
    RelCarrier {
        arm: ArmState::Off.as_str().to_string(),
        job: job.to_string(),
        prompt: prompt.to_string(),
        vocab: logits.len(),
        basis: REL_BASIS_TOPK.to_string(),
        sha,
        top1,
        indices,
        values,
    }
}

/// Serialise a carrier. One header line plus the two parallel lists:
///
/// ```text
/// mimo26f-p6w1-carrier v=1 arm=off job=<id> prompt=<ids> vocab=<n> basis=topk n=<k> sha=<16hex> top1=<u32>
/// idx=<i,i,...>
/// val=<v,v,...>
/// ```
///
/// Values are printed with 10 significant digits, enough for an f32 to round-trip exactly,
/// so the arm lane differences the control's measured value and not a rounded copy.
pub fn carrier_text(carrier: &RelCarrier) -> String {
    let idx = carrier
        .indices
        .iter()
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let val = carrier
        .values
        .iter()
        .map(|v| format!("{v:.9e}"))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{CARRIER_KIND} v={CARRIER_VERSION} arm={} job={} prompt={} vocab={} basis={} n={} \
         sha={:016x} top1={}\nidx={idx}\nval={val}\n",
        carrier.arm,
        carrier.job,
        carrier.prompt,
        carrier.vocab,
        carrier.basis,
        carrier.indices.len(),
        carrier.sha,
        carrier.top1
    )
}

/// A `key=value` field of a carrier header (space-delimited; no value may contain a space).
fn carrier_field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    header
        .split_whitespace()
        .find_map(|token| token.strip_prefix(key).and_then(|rest| rest.strip_prefix('=')))
}

/// Parse one comma-separated list line (`idx=` / `val=`).
fn carrier_list<T>(line: &str, key: &str) -> Result<Vec<T>>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let body = line
        .strip_prefix(key)
        .and_then(|rest| rest.strip_prefix('='))
        .ok_or_else(|| {
            Error::new(format!(
                "p6w1: the rel carrier line '{line}' is not the '{key}=' list"
            ))
        })?;
    if body.is_empty() {
        return Err(Error::new(format!(
            "p6w1: the rel carrier's '{key}=' list is empty"
        )));
    }
    body.split(',')
        .map(|item| {
            item.trim().parse::<T>().map_err(|e| {
                Error::new(format!(
                    "p6w1: the rel carrier's '{key}=' item '{item}' does not parse ({e})"
                ))
            })
        })
        .collect()
}

/// Parse a carrier back into its fields, refusing every malformed shape by name.
pub fn parse_carrier(text: &str) -> Result<RelCarrier> {
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or_else(|| Error::new("p6w1: the rel carrier is empty"))?;
    if !header.starts_with(CARRIER_KIND) {
        return Err(Error::new(format!(
            "p6w1: the rel carrier does not start with '{CARRIER_KIND}': '{header}'"
        )));
    }
    let version = carrier_field(header, "v")
        .and_then(|v| v.parse::<u32>().ok())
        .ok_or_else(|| Error::new(format!("p6w1: the rel carrier has no version: '{header}'")))?;
    if version != CARRIER_VERSION {
        return Err(Error::new(format!(
            "p6w1: the rel carrier version is {version}, not {CARRIER_VERSION}"
        )));
    }
    let arm = carrier_field(header, "arm")
        .ok_or_else(|| Error::new("p6w1: the rel carrier has no arm="))?
        .to_string();
    let job = carrier_field(header, "job")
        .ok_or_else(|| Error::new("p6w1: the rel carrier has no job="))?
        .to_string();
    let prompt = carrier_field(header, "prompt")
        .ok_or_else(|| Error::new("p6w1: the rel carrier has no prompt="))?
        .to_string();
    let vocab = carrier_field(header, "vocab")
        .and_then(|v| v.parse::<usize>().ok())
        .ok_or_else(|| Error::new("p6w1: the rel carrier has no numeric vocab="))?;
    let basis = carrier_field(header, "basis")
        .ok_or_else(|| Error::new("p6w1: the rel carrier has no basis="))?
        .to_string();
    if basis != REL_BASIS_TOPK && basis != "full" {
        return Err(Error::new(format!(
            "p6w1: the rel carrier basis='{basis}' is neither '{REL_BASIS_TOPK}' nor 'full'"
        )));
    }
    let declared_n = carrier_field(header, "n")
        .and_then(|v| v.parse::<usize>().ok())
        .ok_or_else(|| Error::new("p6w1: the rel carrier has no numeric n="))?;
    let sha = carrier_field(header, "sha")
        .and_then(parse_digest_hex)
        .ok_or_else(|| Error::new("p6w1: the rel carrier has no 16-hex sha="))?;
    let top1 = carrier_field(header, "top1")
        .and_then(|v| v.parse::<u32>().ok())
        .ok_or_else(|| Error::new("p6w1: the rel carrier has no numeric top1="))?;
    let idx_line = lines
        .next()
        .ok_or_else(|| Error::new("p6w1: the rel carrier has no idx= line"))?;
    let val_line = lines
        .next()
        .ok_or_else(|| Error::new("p6w1: the rel carrier has no val= line"))?;
    let indices: Vec<u32> = carrier_list(idx_line, "idx")?;
    let values: Vec<f32> = carrier_list(val_line, "val")?;
    if indices.len() != values.len() {
        return Err(Error::new(format!(
            "p6w1: the rel carrier carries {} indices but {} values",
            indices.len(),
            values.len()
        )));
    }
    if declared_n != indices.len() {
        return Err(Error::new(format!(
            "p6w1: the rel carrier declares n={declared_n} but carries {} entries",
            indices.len()
        )));
    }
    Ok(RelCarrier {
        arm,
        job,
        prompt,
        vocab,
        basis,
        sha,
        top1,
        indices,
        values,
    })
}

/// Compute `rel` over the carrier's carried indices.
///
/// `logits` is this lane's full row; only the carried indices are read. A non-finite value
/// on either side and a zero control maximum are named refusals, never a `0.0` reading: an
/// undefined ratio must not look like a perfect match.
pub fn rel_over_carried(logits: &[f32], carrier: &RelCarrier) -> Result<RelReading> {
    if carrier.is_empty() {
        return Err(Error::new("p6w1: the rel carrier carries no indices"));
    }
    if carrier.indices.len() != carrier.values.len() {
        return Err(Error::new(format!(
            "p6w1: the rel carrier carries {} indices but {} values",
            carrier.indices.len(),
            carrier.values.len()
        )));
    }
    let mut max_abs = 0.0f64;
    let mut control_max_abs = 0.0f64;
    for (index, control) in carrier.indices.iter().zip(carrier.values.iter()) {
        let arm = *logits.get(*index as usize).ok_or_else(|| {
            Error::new(format!(
                "p6w1: the rel carrier indexes logit {index}, outside this lane's {} logits",
                logits.len()
            ))
        })?;
        let arm = f64::from(arm);
        let control = f64::from(*control);
        if !arm.is_finite() || !control.is_finite() {
            return Err(Error::new(format!(
                "p6w1: the rel carrier compares a non-finite logit at index {index} \
                 (arm={arm} control={control})"
            )));
        }
        max_abs = max_abs.max((arm - control).abs());
        control_max_abs = control_max_abs.max(control.abs());
    }
    if control_max_abs == 0.0 {
        return Err(Error::new(
            "p6w1: the rel denominator max|control| is zero at every carried index; \
             rel is undefined there, not zero",
        ));
    }
    Ok(RelReading {
        rel: max_abs / control_max_abs,
        max_abs,
        control_max_abs,
        n: carrier.indices.len(),
    })
}

/// Format the `mimo26f-p6w1-step` row that carries `rel` and the control's `top1`.
///
/// The judged fields are `arm=`, `rel=`, `rel_basis=`, `n=`, `control_sha=`, `control_job=`
/// and `same_lease=yes`; `top1=` / `control_top1=` / `top1_match=` are the `B-ANCHOR` half
/// (`top1` equality against the f32 control, checkable in this one line).
pub fn rel_step_line(
    arm: &str,
    prompt: &str,
    reading: &RelReading,
    control: &ControlDigest,
    top1: u32,
    control_top1: u32,
) -> String {
    let top1_match = if top1 == control_top1 { "yes" } else { "no" };
    format!(
        "mimo26f-p6w1-step detail=prompt={prompt} arm={arm} rel={:.6e} rel_basis={REL_BASIS_TOPK} \
         n={} max_abs={:.6e} control_sha={:016x} control_job={} same_lease=yes top1={top1} \
         control_top1={control_top1} top1_match={top1_match}",
        reading.rel, reading.n, reading.max_abs, control.sha, control.job
    )
}

/// The arm lane's whole `rel` decision: carrier lookup, pairing checks, ratio, line.
///
/// `lookup` reads one env var (std::env in production, a map in tests) and
/// `read_carrier` reads one file. The order of the refusals is the order of the claims:
/// first that there is a control digest and it is this lease's, then that the carrier is
/// this control's (job + full-row digest), then that the two rows describe the same
/// vocabulary, and only then the arithmetic. Each refusal is `reason=<token>` so the lane
/// log carries a greppable name and the judge can repeat it.
struct RelOutcome {
    reading: RelReading,
    control: ControlDigest,
    control_top1: u32,
}

fn rel_outcome_from_lookup(
    lookup: impl Fn(&str) -> Option<String>,
    read_carrier: impl Fn(&str) -> Option<String>,
    logits: &[f32],
    arm: &str,
) -> Result<RelOutcome> {
    if arm != ArmState::S2.as_str() && arm != ArmState::S4.as_str() {
        return Err(Error::new(format!(
            "reason=arm-unrecorded (no rel is defined for arm='{arm}'; only s2 and s4 are arms)"
        )));
    }
    let field = |name: &str| lookup(name).map(|v| v.trim().to_string());
    let control_sha_text = field(CONTROL_SHA_ENV).unwrap_or_default();
    let control_job = field(CONTROL_JOB_ENV).unwrap_or_default();
    let this_job = field(JOB_ENV).unwrap_or_default();
    if control_sha_text.is_empty() || control_job.is_empty() {
        return Err(Error::new(format!(
            "reason=no-control-digest ({CONTROL_SHA_ENV} and {CONTROL_JOB_ENV} must both name \
             the control lane of this pair)"
        )));
    }
    if !is_lease_job(&control_job) {
        return Err(Error::new(format!(
            "reason=direct (control_job='{control_job}' is not a lease, so this is not a \
             same-lease pair)"
        )));
    }
    if control_job != this_job {
        return Err(Error::new(format!(
            "reason=cross-job (control_job='{control_job}' != this lane's job='{this_job}')"
        )));
    }
    let control = control_digest_from_lookup(&lookup).ok_or_else(|| {
        Error::new(format!(
            "reason=control-sha (control_sha='{control_sha_text}' is not a 16-hex digest, or \
             this process has no lease of its own)"
        ))
    })?;
    let path = field(CONTROL_CARRIER_ENV).filter(|p| !p.is_empty()).ok_or_else(|| {
        Error::new(format!(
            "reason=no-carrier ({CONTROL_CARRIER_ENV} is unset: the control lane of this pair \
             wrote no carrier)"
        ))
    })?;
    let text = read_carrier(&path).ok_or_else(|| {
        Error::new(format!(
            "reason=carrier-unreadable (path='{path}': the control lane's carrier is missing \
             or unreadable)"
        ))
    })?;
    let carrier = parse_carrier(&text)?;
    if carrier.arm != ArmState::Off.as_str() {
        return Err(Error::new(format!(
            "reason=carrier-arm (the carrier says arm='{}', not '{}')",
            carrier.arm,
            ArmState::Off.as_str()
        )));
    }
    if carrier.job != control.job {
        return Err(Error::new(format!(
            "reason=carrier-job (the carrier was measured in job='{}', the handed control is \
             job='{}')",
            carrier.job, control.job
        )));
    }
    if carrier.sha != control.sha {
        return Err(Error::new(format!(
            "reason=control-sha-mismatch (carrier sha={:016x} control_sha={:016x})",
            carrier.sha, control.sha
        )));
    }
    if carrier.vocab != logits.len() {
        return Err(Error::new(format!(
            "reason=vocab-mismatch (carrier vocab={} this lane's logits={})",
            carrier.vocab,
            logits.len()
        )));
    }
    let reading = rel_over_carried(logits, &carrier)?;
    Ok(RelOutcome {
        reading,
        control,
        control_top1: carrier.top1,
    })
}

/// The arm lane's whole `rel` decision, as the public row producer.
///
/// This is the wrapper the lane process calls; it keeps the historical signature and returns
/// the judged row. The arithmetic and every pairing refusal live in `rel_outcome_from_lookup`,
/// which `bstep_line_from_lookup` reuses so the B-STEP row and the `rel` row can never disagree
/// about the `mma` reading or its control.
pub fn rel_step_line_from_lookup(
    lookup: impl Fn(&str) -> Option<String>,
    read_carrier: impl Fn(&str) -> Option<String>,
    logits: &[f32],
    prompt: &str,
    arm: &str,
    top1: u32,
) -> Result<String> {
    let outcome = rel_outcome_from_lookup(lookup, read_carrier, logits, arm)?;
    Ok(rel_step_line(
        arm,
        prompt,
        &outcome.reading,
        &outcome.control,
        top1,
        outcome.control_top1,
    ))
}

/// One `key=value` field of a `mimo26f-p6w1-step` row (the pairs are whitespace-separated).
fn step_row_field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    line.split_whitespace().find_map(|part| {
        let (name, value) = part.split_once('=')?;
        (name == key).then_some(value)
    })
}

/// The `B-STEP` row: `rel_s2` (quant-dequant) and `rel_s4` (`mma`) side by side, from the
/// `mma` lane.
///
/// The quant-dequant row arrives verbatim via [`BSTEP_S2_ROW_ENV`]. This function re-checks
/// that row against this lane's own carrier (`arm=s2`, `rel_basis=topk`, `same_lease=yes`,
/// the same `control_sha` and `control_job`) before it prints the combined line, so a stale,
/// cross-job or half-filled quant-dequant row is a named refusal and yields no B-STEP row.
///
/// `attribution=inverted` is emitted when `rel_s4 >= rel_s2` (the reviewed observation, not a
/// failure); the judge then requires a recorded explanation. `rel_anchor` is this `mma`
/// lane's arm-vs-f32 drift, the recorded `B-ANCHOR` known drift.
pub fn bstep_line_from_lookup(
    lookup: impl Fn(&str) -> Option<String>,
    read_carrier: impl Fn(&str) -> Option<String>,
    logits: &[f32],
    prompt: &str,
    arm: &str,
    top1: u32,
) -> Result<String> {
    if arm != ArmState::S4.as_str() {
        return Err(Error::new(format!(
            "reason=bstep-arm (the B-STEP row is emitted by the mma lane; this lane is \
             arm='{arm}')"
        )));
    }
    let s2_row = lookup(BSTEP_S2_ROW_ENV)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .ok_or_else(|| {
            Error::new(format!(
                "reason=bstep-no-s2-row ({BSTEP_S2_ROW_ENV} is unset or empty: the quant-dequant arm's \
                 rel row is the other half of B-STEP)"
            ))
        })?;
    let s2_arm = step_row_field(&s2_row, "arm").unwrap_or_default();
    if s2_arm != ArmState::S2.as_str() {
        return Err(Error::new(format!(
            "reason=bstep-s2-arm (the handed row says arm='{s2_arm}', not '{}')",
            ArmState::S2.as_str()
        )));
    }
    let s2_basis = step_row_field(&s2_row, "rel_basis").unwrap_or_default();
    if s2_basis != REL_BASIS_TOPK {
        return Err(Error::new(format!(
            "reason=bstep-s2-basis (the quant-dequant row's rel_basis='{s2_basis}', not \
             '{REL_BASIS_TOPK}')"
        )));
    }
    let s2_rel_text = step_row_field(&s2_row, "rel").unwrap_or_default();
    let s2_rel: f64 = s2_rel_text.parse().map_err(|_| {
        Error::new(format!(
            "reason=bstep-s2-rel (the quant-dequant row's rel='{s2_rel_text}' is not a number)"
        ))
    })?;
    if !s2_rel.is_finite() || s2_rel < 0.0 {
        return Err(Error::new(format!(
            "reason=bstep-s2-rel (the quant-dequant row's rel={s2_rel} is not a finite non-negative number)"
        )));
    }
    if step_row_field(&s2_row, "same_lease") != Some("yes") {
        return Err(Error::new(
            "reason=bstep-s2-lease (the quant-dequant row does not say same_lease=yes)",
        ));
    }

    let outcome = rel_outcome_from_lookup(lookup, read_carrier, logits, arm)?;
    let own_sha = format!("{:016x}", outcome.control.sha);
    let s2_sha = step_row_field(&s2_row, "control_sha").unwrap_or_default();
    if s2_sha != own_sha.as_str() {
        return Err(Error::new(format!(
            "reason=bstep-s2-control-sha (the quant-dequant row's control_sha='{s2_sha}' is not this \
             lane's control {own_sha})"
        )));
    }
    let s2_job = step_row_field(&s2_row, "control_job").unwrap_or_default();
    if s2_job != outcome.control.job.as_str() {
        return Err(Error::new(format!(
            "reason=bstep-s2-control-job (the quant-dequant row's control_job='{s2_job}' is not this \
             lane's control job '{}')",
            outcome.control.job
        )));
    }

    let inverted = outcome.reading.rel >= s2_rel;
    let attribution = if inverted { " attribution=inverted" } else { "" };
    let top1_match = if top1 == outcome.control_top1 {
        "yes"
    } else {
        "no"
    };
    Ok(format!(
        "mimo26f-p6w1-step detail=prompt={prompt} rel_s2={s2_rel:.6e} rel_s4={:.6e} \
         rel_anchor={:.6e} rel_basis={REL_BASIS_TOPK} top1_match={top1_match}{attribution} \
         control_sha={own_sha} control_job={} same_lease=yes source=mimo26f-p6w1-bstep",
        outcome.reading.rel, outcome.reading.rel, outcome.control.job
    ))
}

/// The judged relation between an arm lane's digest and the same-lease control digest.
///
/// The `no-op=` field of the digest line is [`Self::as_str`], so the outcomes are greppable
/// by name: `control` (this lane IS the control), `no` (an arm that moved), `yes` (an arm
/// that did not: the red) and `unjudged` (an arm with no same-lease control: named, never
/// green and never the no-op red).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum W8a8LogitsVerdict {
    /// The lane's witness is `arm=off`: its digest is the control for this lease.
    Control,
    /// The arm's digest differs from the same-lease control: the arm moved the numbers.
    Moved {
        /// The control digest it differed from.
        control: u64,
    },
    /// The arm's digest equals the same-lease control: the arm is a numerical no-op.
    NoOp {
        /// The control digest it equalled.
        control: u64,
    },
    /// No same-lease control digest was available: nothing was judged, by name.
    Unjudged,
}

impl W8a8LogitsVerdict {
    /// The `no-op=` value the digest line carries.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Control => "control",
            Self::Moved { .. } => "no",
            Self::NoOp { .. } => "yes",
            Self::Unjudged => "unjudged",
        }
    }

    /// The control digest the verdict compared against, when there was one.
    pub fn control(self) -> Option<u64> {
        match self {
            Self::Moved { control } | Self::NoOp { control } => Some(control),
            Self::Control | Self::Unjudged => None,
        }
    }

    /// Whether the lane must stop (the no-op red).
    pub fn is_red(self) -> bool {
        matches!(self, Self::NoOp { .. })
    }
}

/// Which GEMM kernel a projection actually dispatched.
///
/// The lane line used to carry only `gemm=`, which [`W8a8Witness::for_switches`] fills from
/// the **parsed switches**. That cannot distinguish "the requested arm ran" from "the
/// request was echoed while the numbers stayed on the old path", which a lane once did. This type is
/// set at the call site, next to the function pointer that is called, and is the only source
/// of the lane line's `kernel_used=` field.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KernelUsed {
    /// `grouped_gemm::grouped_gemm_device` -> `mimo26f_grouped_gemm_kernel` (f32 activation).
    Plain,
    /// `grouped_gemm::w8a8_gemm_device` -> `mimo26f_w8a8_gemm_kernel` (e4m3 + block scales).
    W8a8Mma,
    /// Qualified opt-in dense provider; the historical judge does not accept it.
    R4CutlassDense,
    /// Native3 owner uses the original quantizer and a bit-preserving scale pack.
    R4CutlassDenseNative3,
}

impl KernelUsed {
    /// The kernel symbol the dispatch ran, as the witness prints it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "grouped_gemm_plain",
            Self::W8a8Mma => "mimo26f_w8a8_gemm_kernel",
            Self::R4CutlassDense => "cutlass_sm100_dense_fp8",
            Self::R4CutlassDenseNative3 => "cutlass_sm100_dense_fp8_native3",
        }
    }
}

/// Which arm the activation takes in front of the GEMM.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ActivationArm {
    /// The default: hand the f32 activation straight to the old GEMM.
    F32Baseline,
    /// Opt-in: quantise to e4m3 + 1x128 f32 scales, dequantise back to f32, same GEMM.
    QuantDequant,
}

impl ActivationArm {
    /// The name the witness line carries.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32Baseline => "f32-baseline",
            Self::QuantDequant => "w8a8-quant-dequant",
        }
    }
}

/// Which GEMM the activation arm feeds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GemmArm {
    /// The unchanged scalar grouped GEMM (the default; the quant-dequant arm's only GEMM).
    Scalar,
    /// The block-scaled tensor-core GEMM
    /// (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, four per 128-K block).
    Mma,
}

impl GemmArm {
    /// The name the witness line carries.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Mma => "mma",
        }
    }
}

/// The resolved pair of switches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct W8a8Switches {
    /// `IG_MIMO26F_W8A8`.
    pub activation: ActivationArm,
    /// `IG_MIMO26F_W8A8_GEMM`.
    pub gemm: GemmArm,
}

impl W8a8Switches {
    /// Both switches off: the default, and the pre-w8a8 behaviour.
    pub const OFF: Self = Self {
        activation: ActivationArm::F32Baseline,
        gemm: GemmArm::Scalar,
    };

    /// Parse both raw values. `None` (unset) and an empty string are the default.
    ///
    /// Every failure here is a named refusal: an unknown name. The tensor-core arm is a
    /// real arm (a build without the entry refuses when it is called, not when the
    /// switch is read), so nothing degrades to a plausible default.
    pub fn parse(activation: Option<&str>, gemm: Option<&str>) -> Result<Self> {
        Ok(Self {
            activation: parse_activation(activation)?,
            gemm: parse_gemm(gemm)?,
        })
    }

    /// Parse the pair through a lookup, which is what makes the table testable without
    /// mutating this process's environment.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Self::parse(lookup(W8A8_ENV).as_deref(), lookup(W8A8_GEMM_ENV).as_deref())
    }

    /// Parse the pair from the process environment.
    pub fn from_env() -> Result<Self> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// Whether the activation arm quantises (the scalar quant-dequant bypass).
    pub fn quantises(self) -> bool {
        self.activation == ActivationArm::QuantDequant
    }

    /// Whether the selected GEMM reads e4m3 activations (the `mma` tensor-core arm).
    ///
    /// The `mma` arm quantises the activation to build its own input, so this is also
    /// "this arm runs the quantiser even with `IG_MIMO26F_W8A8=0`". It is not a second
    /// activation switch; it is the input format of the GEMM the caller asked for.
    pub fn gemm_quantises(self) -> bool {
        self.gemm == GemmArm::Mma
    }
}

/// The process's resolved switches, read once.
///
/// Read once for two reasons: the environment does not change under a lane, and resolving
/// per linear layer would put two environment lookups (and two allocations) in the GEMM's
/// call path for no benefit. A refusal is cached exactly like a resolution, so a bad value
/// refuses on every call instead of being ignored after the first one.
pub fn switches() -> Result<W8a8Switches> {
    static SWITCHES: OnceLock<Result<W8a8Switches>> = OnceLock::new();
    match SWITCHES.get_or_init(W8a8Switches::from_env) {
        Ok(resolved) => Ok(*resolved),
        Err(e) => Err(Error::new(e.message())),
    }
}

/// The `IG_MIMO26F_W8A8` value table.
fn parse_activation(raw: Option<&str>) -> Result<ActivationArm> {
    match raw.map(str::trim) {
        None | Some("") | Some("0") | Some("off") | Some("f32") => Ok(ActivationArm::F32Baseline),
        Some("1") | Some("on") | Some("w8a8") => Ok(ActivationArm::QuantDequant),
        Some(other) => Err(Error::new(format!(
            "p6w1: unknown {W8A8_ENV} value '{other}'; the activation arm is `0` (f32 baseline, \
             the default) or `1` (quantise + dequantise the activation before the unchanged \
             GEMM)"
        ))),
    }
}

/// The `IG_MIMO26F_W8A8_GEMM` value table.
fn parse_gemm(raw: Option<&str>) -> Result<GemmArm> {
    match raw.map(str::trim) {
        None | Some("") | Some("0") | Some("scalar") => Ok(GemmArm::Scalar),
        Some("1") | Some("mma") => Ok(GemmArm::Mma),
        Some(other) => Err(Error::new(format!(
            "p6w1: unknown {W8A8_GEMM_ENV} value '{other}'; the GEMM arm is `scalar` (the \
             unchanged grouped GEMM, the default) or `mma` (the block-scaled tensor-core GEMM \
             on mma.sync)"
        ))),
    }
}

/// What one activation arm actually did, as named fields.
///
/// This is the observable the switch gate reads (spec `G-P6-1.1`/`G-P6-1.9`): which path
/// ran, which GEMM it fed, and how much quantiser work happened. `gemm` carries
/// [`OLD_GEMM`] or [`MMA_GEMM`] verbatim, so an arm that quietly swapped the GEMM cannot
/// also report "old". The counters are the teeth of the switch-off promise: a default run
/// must show zero quantiser work, and a lane that shows otherwise is red by name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct W8a8Witness {
    /// The activation path: `f32-baseline`, `w8a8-quant-dequant` or [`MMA_PATH`].
    pub path: &'static str,
    /// The GEMM the path fed: [`OLD_GEMM`] for both scalar-GEMM arms, [`MMA_GEMM`] for `mma`.
    pub gemm: &'static str,
    /// The activation dtype the GEMM received: `f32` on the scalar arms (the bypass dequantises before
    /// the GEMM), `e4m3` for the `mma` tensor-core arm (the kernel reads the quantised bytes and
    /// folds the 128-K block scale itself).
    pub activation_dtype: &'static str,
    /// How many activation tensors went through the quantiser.
    pub quantiser_runs: u64,
    /// How many 1x128 activation tiles were quantised (`rows * cols / 128`).
    pub tiles: u64,
    /// Whether the quantised tensor was dequantised back to f32 before the GEMM.
    pub dequantised: bool,
    /// The kernel the dispatch actually ran, recorded at the call site. `None` means the
    /// witness was built from the switches and no dispatch has been observed; the lane
    /// judge refuses that shape once a projection was served.
    pub kernel_used: Option<KernelUsed>,
}

impl W8a8Witness {
    /// The witness of an arm that did nothing but call the old GEMM.
    pub const fn baseline() -> Self {
        Self {
            path: "f32-baseline",
            gemm: OLD_GEMM,
            activation_dtype: "f32",
            quantiser_runs: 0,
            tiles: 0,
            dequantised: false,
            kernel_used: Some(KernelUsed::Plain),
        }
    }

    /// The witness a fresh arm starts from, given the switches.
    ///
    /// The tensor-core arm starts on its own path: it quantises as part of its input
    /// format and hands the e4m3 bytes plus the scales to the block-scaled kernel.
    pub fn for_switches(switches: W8a8Switches) -> Self {
        if switches.gemm_quantises() {
            return Self {
                path: MMA_PATH,
                gemm: MMA_GEMM,
                activation_dtype: "e4m3",
                kernel_used: None,
                ..Self::baseline()
            };
        }
        Self {
            path: switches.activation.as_str(),
            kernel_used: None,
            ..Self::baseline()
        }
    }

    /// The witness of a completed tensor-core arm: one quantiser pass over `rows * groups`
    /// tiles, no host dequantisation, the mma GEMM.
    pub fn mma(rows: u32, cols: u32) -> Result<Self> {
        let groups = act_groups(cols).map_err(block_refusal)?;
        Ok(Self {
            path: MMA_PATH,
            gemm: MMA_GEMM,
            activation_dtype: "e4m3",
            quantiser_runs: 1,
            tiles: u64::from(rows) * u64::from(groups),
            dequantised: false,
            kernel_used: Some(KernelUsed::W8a8Mma),
        })
    }

    /// The evidence line fields, in one place.
    pub fn named_line(&self) -> String {
        format!(
            "w8a8 path={} gemm={} activation_dtype={} quantiser_runs={} tiles={} dequantised={} \
             kernel_used={}",
            self.path,
            self.gemm,
            self.activation_dtype,
            self.quantiser_runs,
            self.tiles,
            if self.dequantised { "yes" } else { "no" },
            self.kernel_used.map(KernelUsed::as_str).unwrap_or("unrecorded")
        )
    }
}

/// What **one lane's** device forward did with the switches, accumulated over every FP8
/// projection the pass served.
///
/// [`W8a8Witness`] describes one activation tensor, which is the right unit for
/// [`judge_activation_arm`]. A lane needs a different unit: "did the arm run at all, and how
/// many projections did it serve". Before this struct existed no lane printed the witness at
/// all -- `grep -ci w8a8 logs/raw.log` was 0 on `reports/mimo26f-e5-e2e/20261022-074015` while
/// the 78-layer trunk forward demonstrably called `fp8_linear_device`, so a zero count could
/// not tell "the switch was off" from "the line has no producer".
///
/// The counters are observation only: they add no buffer, no kernel and no branch on the
/// numeric path, so the switch-off run stays the pre-w8a8 path bit for bit (`G-P6-1.1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W8a8LaneWitness {
    /// How many FP8 projections the switch-selected GEMM path served.
    pub calls: u64,
    /// How many of those ran the activation quantiser.
    pub quantiser_runs: u64,
    /// The 1x128 activation tiles quantised, summed over those calls.
    pub tiles: u64,
    /// Whether a quantised activation was dequantised back to f32 on the host (quant-dequant only).
    pub dequantised: bool,
    /// The kernel the dispatch actually ran for this lane.
    pub kernel_used: Option<KernelUsed>,
    /// Whether more than one kernel was recorded in this lane (a mixed dispatch is red).
    pub mixed_kernels: bool,
}

impl W8a8LaneWitness {
    /// Count one FP8 projection the switch-selected path served.
    pub fn note_call(&mut self) {
        self.calls += 1;
    }

    /// Record the kernel the dispatch is about to run, at the call site.
    ///
    /// This is the field the line reports as `kernel_used=`. It is deliberately separate
    /// from [`W8a8Switches`]: a line built from the parsed switches alone can say
    /// `w8a8-quant-mma` while nothing but the old scalar GEMM ran, as a lane once did.
    pub fn note_dispatch(&mut self, kernel: KernelUsed) {
        match self.kernel_used {
            None => self.kernel_used = Some(kernel),
            Some(previous) if previous != kernel => self.mixed_kernels = true,
            Some(_) => {}
        }
    }

    /// Count one activation tensor that went through the quantiser, and its tiles.
    ///
    /// A width the quantiser cannot tile is the same named refusal the arm itself produces,
    /// so the counter can never quietly round a shape.
    pub fn record_quantised(&mut self, rows: u32, cols: u32, dequantised: bool) -> Result<()> {
        let groups = act_groups(cols).map_err(block_refusal)?;
        self.quantiser_runs += 1;
        self.tiles += u64::from(rows) * u64::from(groups);
        self.dequantised |= dequantised;
        Ok(())
    }

    /// The witness this lane reports: the arm the switches name, with the run's counters.
    pub fn witness(self, switches: W8a8Switches) -> W8a8Witness {
        W8a8Witness {
            quantiser_runs: self.quantiser_runs,
            tiles: self.tiles,
            dequantised: self.dequantised,
            kernel_used: self.kernel_used,
            ..W8a8Witness::for_switches(switches)
        }
    }

    /// The lane's evidence line: one line, once per lane.
    pub fn line(self, switches: W8a8Switches) -> String {
        self.witness(switches).named_line()
    }

    /// The lane-level judge: the counters must match the arm the switches name.
    ///
    /// The switch-off branch is why this exists: `IG_MIMO26F_W8A8=0` must show **zero** quantiser
    /// work, so a lane that reports work under the off switch is red by name instead of
    /// looking green. Conversely a lane with no FP8 projection cannot claim the arm ran --
    /// "unexercised" is a named refusal, never a silent pass.
    pub fn judge(self, switches: W8a8Switches) -> Result<()> {
        if self.calls == 0 {
            return Err(Error::new(format!(
                "p6w1: the lane served no FP8 projection, so it cannot witness the arm \
                 ({} is requested; the trunk forward must run for this line to mean anything)",
                switches.activation.as_str()
            )));
        }
        if self.mixed_kernels {
            return Err(Error::new(
                "p6w1: the lane dispatched more than one GEMM kernel; a lane must select one \
                 kernel, so a mixed dispatch is red by name",
            ));
        }
        let expected = if switches.gemm_quantises() {
            KernelUsed::W8a8Mma
        } else {
            KernelUsed::Plain
        };
        match self.kernel_used {
            None => {
                return Err(Error::new(format!(
                    "p6w1: the lane served {} FP8 projections but recorded no dispatch; the \
                     witness may not claim a kernel it did not observe",
                    self.calls
                )));
            }
            Some(actual) if actual != expected => {
                return Err(Error::new(format!(
                    "p6w1: the switches request the {} arm but the dispatch recorded {}; \
                     refusing instead of accepting a silent fallback",
                    expected.as_str(),
                    actual.as_str()
                )));
            }
            Some(_) => {}
        }
        if switches.gemm_quantises() {
            if self.quantiser_runs != self.calls {
                return Err(Error::new(format!(
                    "p6w1: the tensor-core arm quantised {} of {} activations; every projection \
                     takes the quantiser on this arm",
                    self.quantiser_runs, self.calls
                )));
            }
            if self.dequantised {
                return Err(Error::new(
                    "p6w1: the tensor-core arm dequantised an activation on the host; its one \
                     dequantisation is the 128-K block fold inside the kernel",
                ));
            }
            return Ok(());
        }
        if !switches.quantises() {
            if self.quantiser_runs != 0 || self.tiles != 0 || self.dequantised {
                return Err(Error::new(format!(
                    "p6w1: the quantiser ran with {W8A8_ENV}=0 (runs={} tiles={} dequantised={}); \
                     the switch-off lane must be the f32 baseline path",
                    self.quantiser_runs, self.tiles, self.dequantised
                )));
            }
            return Ok(());
        }
        if self.quantiser_runs != self.calls {
            return Err(Error::new(format!(
                "p6w1: the switch-on lane quantised {} of {} activations; every projection takes \
                 the quantise-dequantise bridge on this arm",
                self.quantiser_runs, self.calls
            )));
        }
        if !self.dequantised {
            return Err(Error::new(
                "p6w1: the switch-on lane quantised the activation but never dequantised it to \
                 f32; the scalar GEMM behind it takes f32",
            ));
        }
        Ok(())
    }

    /// Which arm this lane's recorded dispatch says ran.
    ///
    /// Derived from the same fields the witness line prints (`kernel_used`, the quantiser
    /// counters) and never from `IG_MIMO26F_W8A8*`: a lane whose switch said `mma` but whose
    /// dispatch never happened must not claim `arm=s4` on its digest line.
    pub fn arm(self) -> ArmState {
        if self.mixed_kernels {
            return ArmState::Unrecorded;
        }
        match self.kernel_used {
            None => ArmState::Unrecorded,
            Some(KernelUsed::W8a8Mma) => ArmState::S4,
            Some(KernelUsed::R4CutlassDense | KernelUsed::R4CutlassDenseNative3) => ArmState::Unrecorded,
            Some(KernelUsed::Plain) if self.quantiser_runs > 0 => ArmState::S2,
            Some(KernelUsed::Plain) => ArmState::Off,
        }
    }

    /// The discriminating gate: an arm that ran must have moved the device logits.
    ///
    /// The comparison object is the **control digest measured in the same lease**, never a
    /// bare constant: a constant cannot carry the arm state, so it cannot
    /// distinguish "a digest produced by the arm" from "a digest produced against the arm".
    /// The rules are exactly three:
    ///
    /// * this lane's witness is `arm=off` -> its digest is the control ([`Self::control`]);
    /// * this lane is `arm=s2`/`arm=s4` and a same-lease control is present -> red **only**
    ///   when the two digests are equal;
    /// * no control is available -> [`W8a8LogitsVerdict::Unjudged`], a distinct, greppable
    ///   outcome. It is not green and it is not the no-op red.
    pub fn judge_logits(self, logits_sha: u64, control: Option<u64>) -> W8a8LogitsVerdict {
        let arm = self.arm();
        if arm == ArmState::Unrecorded {
            return W8a8LogitsVerdict::Unjudged;
        }
        if !arm.is_arm() {
            return W8a8LogitsVerdict::Control;
        }
        match control {
            None => W8a8LogitsVerdict::Unjudged,
            Some(control_sha) if control_sha == logits_sha => {
                W8a8LogitsVerdict::NoOp { control: control_sha }
            }
            Some(control_sha) => W8a8LogitsVerdict::Moved { control: control_sha },
        }
    }
}

/// `G-P6-1.1`'s judge: does this arm's witness match the arm the switches name?
///
/// The switch-off branch is the one the gate exists for. "The quantiser did not run" is not
/// something a passing forward can demonstrate by itself -- it is exactly the claim a false
/// green would make -- so the judge refuses a switch-off witness that shows quantiser work
/// **by name**. The quant-dequant switch-on branch checks the two things it promises: exactly one
/// quantiser pass over exactly `rows * cols / 128` tiles, and the **old** GEMM behind it.
/// The `mma` branch checks the tensor-core arm's own contract: the activation really
/// reached it as e4m3 (no host dequantisation, so `dequantised=no`), one quantiser pass,
/// and the block-scaled GEMM named.
pub fn judge_activation_arm(
    switches: W8a8Switches,
    witness: &W8a8Witness,
    rows: u32,
    cols: u32,
) -> Result<()> {
    let groups = act_groups(cols).map_err(block_refusal)?;
    let expected_tiles = u64::from(rows) * u64::from(groups);
    if switches.gemm_quantises() {
        return judge_mma_arm(witness, expected_tiles, rows, groups);
    }
    if !switches.quantises() {
        if witness.quantiser_runs != 0 || witness.tiles != 0 || witness.dequantised {
            return Err(Error::new(format!(
                "p6w1: quantiser ran with {W8A8_ENV}=0 (runs={} tiles={} dequantised={}): the \
                 switch-off arm must be the f32 baseline path, so this reading is red by name \
                 instead of a false green",
                witness.quantiser_runs, witness.tiles, witness.dequantised
            )));
        }
        if witness.path != ActivationArm::F32Baseline.as_str() {
            return Err(Error::new(format!(
                "p6w1: {W8A8_ENV}=0 resolved to arm '{}', expected '{}'",
                witness.path,
                ActivationArm::F32Baseline.as_str()
            )));
        }
        if witness.gemm != OLD_GEMM {
            return Err(Error::new(format!(
                "p6w1: the switch-off arm fed GEMM '{}', expected the unchanged {OLD_GEMM}",
                witness.gemm
            )));
        }
        judge_plain_kernel(witness)?;
        return Ok(());
    }
    if witness.path != ActivationArm::QuantDequant.as_str() {
        return Err(Error::new(format!(
            "p6w1: {W8A8_ENV}=1 resolved to arm '{}', expected '{}'",
            witness.path,
            ActivationArm::QuantDequant.as_str()
        )));
    }
    if witness.gemm != OLD_GEMM {
        return Err(Error::new(format!(
            "p6w1: the quantise arm fed GEMM '{}', expected the unchanged {OLD_GEMM} (the quant-dequant arm adds \
             quantisation only; changing the GEMM is the mma arm's step)",
            witness.gemm
        )));
    }
    judge_plain_kernel(witness)?;
    if !witness.dequantised {
        return Err(Error::new(
            "p6w1: the quantised activation was not dequantised to f32 before the GEMM (the quant-dequant \
             arm's GEMM takes f32; only the mma tensor-core arm reads e4m3 directly)",
        ));
    }
    if witness.quantiser_runs != 1 {
        return Err(Error::new(format!(
            "p6w1: the activation quantiser ran {} times on one activation tensor, expected \
             exactly once",
            witness.quantiser_runs
        )));
    }
    if witness.tiles != expected_tiles {
        return Err(Error::new(format!(
            "p6w1: the activation quantiser ran {} tiles, expected exactly {expected_tiles} \
             ({rows} rows x {groups} 1x{FP8_BLOCK} groups)",
            witness.tiles
        )));
    }
    Ok(())
}

/// The tensor-core (`mma`) arm's judge: the activation reached the block-scaled GEMM as e4m3,
/// with the block scales the kernel folds, and nothing dequantised it on the way.
fn judge_mma_arm(
    witness: &W8a8Witness,
    expected_tiles: u64,
    rows: u32,
    groups: u32,
) -> Result<()> {
    if witness.path != MMA_PATH {
        return Err(Error::new(format!(
            "p6w1: {W8A8_GEMM_ENV}=mma resolved to arm '{}', expected '{MMA_PATH}'",
            witness.path
        )));
    }
    if witness.gemm != MMA_GEMM {
        return Err(Error::new(format!(
            "p6w1: the tensor-core arm fed GEMM '{}', expected {MMA_GEMM}",
            witness.gemm
        )));
    }
    if witness.activation_dtype != "e4m3" {
        return Err(Error::new(format!(
            "p6w1: the tensor-core arm fed '{}' activations; the block-scaled kernel reads \
             e4m3 bytes plus 1x{FP8_BLOCK} scales and has no f32 path (G-P6-1.5 (1))",
            witness.activation_dtype
        )));
    }
    if witness.dequantised {
        return Err(Error::new(
            "p6w1: the tensor-core arm dequantised the activation on the host; its one \
             dequantisation is the 128-K block fold inside the kernel",
        ));
    }
    if witness.quantiser_runs != 1 {
        return Err(Error::new(format!(
            "p6w1: the tensor-core arm ran the activation quantiser {} times on one activation \
             tensor, expected exactly once",
            witness.quantiser_runs
        )));
    }
    if witness.tiles != expected_tiles {
        return Err(Error::new(format!(
            "p6w1: the tensor-core arm quantised {} tiles, expected exactly {expected_tiles} \
             ({rows} rows x {groups} 1x{FP8_BLOCK} groups)",
            witness.tiles
        )));
    }
    if witness.kernel_used != Some(KernelUsed::W8a8Mma) {
        return Err(Error::new(format!(
            "p6w1: the tensor-core arm's witness records kernel_used={}, expected {}; the \
             kernel must come from the dispatch, not the parsed switch",
            witness
                .kernel_used
                .map(KernelUsed::as_str)
                .unwrap_or("unrecorded"),
            KernelUsed::W8a8Mma.as_str()
        )));
    }
    Ok(())
}

/// The scalar arms must report the plain kernel, from the dispatch not the switch.
fn judge_plain_kernel(witness: &W8a8Witness) -> Result<()> {
    if witness.kernel_used != Some(KernelUsed::Plain) {
        return Err(Error::new(format!(
            "p6w1: the scalar arm's witness records kernel_used={}, expected {}; the kernel \
             must come from the dispatch, not the parsed switch",
            witness
                .kernel_used
                .map(KernelUsed::as_str)
                .unwrap_or("unrecorded"),
            KernelUsed::Plain.as_str()
        )));
    }
    Ok(())
}

/// Dequantise one activation tensor: `x' = e4m3(q) * s`, one exact codebook decode and one
/// f32 multiply per element, per 128-column block.
///
/// This is the function both quant-dequant legs share: the device leg calls it on the read-back
/// `q`/`s`, and the sandbox lane reaches it through [`quant_dequant_host`]. The `mma`
/// tensor-core arm does not call it: its dequantisation is the kernel's block fold.
pub fn dequant_host(q: &[u8], s: &[f32], rows: u32, cols: u32) -> Result<Vec<f32>> {
    act_groups(cols).map_err(block_refusal)?;
    let mut out = vec![0.0f32; rows as usize * cols as usize];
    act_dequant_dynamic_f32_host(q, s, &mut out, rows, cols).map_err(quantiser_refusal)?;
    Ok(out)
}

/// The exact bytes the scalar quant-dequant arm feeds the unchanged grouped GEMM: the dequantised
/// activation ([dequant_host] -- the function the device leg calls on the bytes it read back)
/// packed little-endian, `[rows, cols]`.
///
/// Split out of the device leg so a host-only test can pin what the GEMM is handed. The device
/// path needs a card, but the *bytes* are a host value, and "the scalar arm's GEMM input is the
/// host bridge's tensor, not the e4m3 bytes and not a second dequantisation rule" is the claim
/// the quant-dequant arm rests on (it adds the quantisation error, nothing else).
pub fn scalar_activation_bytes(q: &[u8], s: &[f32], rows: u32, cols: u32) -> Result<Vec<u8>> {
    let values = dequant_host(q, s, rows, cols)?;
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in &values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(bytes)
}

/// The switch-on arm as a host value: quantise with the quantiser's f32 entry (the same rule the device
/// kernel implements, `G-P6-1.0`), dequantise, and hand back the f32 tensor the unchanged
/// GEMM reads.
///
/// `witness` accumulates the quantiser work, so the same struct a device run reports is the
/// one this lane reports; the judge then reads one shape of evidence for both.
pub fn quant_dequant_host(
    x: &[f32],
    rows: u32,
    cols: u32,
    fmt: Fp8ScaleFmt,
    witness: &mut W8a8Witness,
) -> Result<Vec<f32>> {
    let groups = act_groups(cols).map_err(block_refusal)?;
    let mut q = vec![0u8; rows as usize * cols as usize];
    let mut s = vec![0.0f32; rows as usize * groups as usize];
    act_quant_dynamic_f32_host(x, &mut q, &mut s, rows, cols, fmt)
        .map_err(quantiser_refusal)?;
    witness.quantiser_runs += 1;
    witness.tiles += u64::from(rows) * u64::from(groups);
    witness.path = ActivationArm::QuantDequant.as_str();
    witness.activation_dtype = "f32";
    witness.dequantised = true;
    witness.kernel_used = Some(KernelUsed::Plain);
    dequant_host(&q, &s, rows, cols)
}

/// The activation quantiser's own outputs for one tensor, for digest comparisons.
///
/// Returned as `(q, s)` so a caller can fingerprint exactly the bytes a device lane would
/// read back, instead of re-deriving them.
pub fn quantise_host(
    x: &[f32],
    rows: u32,
    cols: u32,
    fmt: Fp8ScaleFmt,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let groups = act_groups(cols).map_err(block_refusal)?;
    let mut q = vec![0u8; rows as usize * cols as usize];
    let mut s = vec![0.0f32; rows as usize * groups as usize];
    act_quant_dynamic_f32_host(x, &mut q, &mut s, rows, cols, fmt)
        .map_err(quantiser_refusal)?;
    Ok((q, s))
}

/// The quant-dequant bypass's coverage, as the source of a baseline row's `w8a8_cover=` field
/// (gate `G-P6-1.5` (5)).
///
/// The list is deliberately a checked constant instead of prose: "which linear layers the
/// w8a8 arm covers" is a field a lane row must carry, and a layer class that is not listed
/// here cannot be claimed. The bypass covers the two trunk GEMM wrappers it changed and nothing
/// else; the layer-78 MTP draft leg and the EP8 sharded expert leg have their own GEMM call
/// sites and stay `uncovered` until a later change either covers them or refuses them by name.
pub const W8A8_COVERAGE: [&str; 5] = [
    "leg=device scope=trunk-resident:covered (fp8_linear_device; scalar and mma arms)",
    "leg=device scope=trunk-streamed:covered (fp8_linear_streamed_device; scalar and mma arms)",
    "leg=device scope=layer-78-mtp:uncovered (the mma dispatch lands in the two trunk wrappers; the MTP draft wrappers own their GEMM calls and are untouched)",
    "leg=device scope=ep8-sharded-experts:uncovered (ep8_moe's GEMM calls are untouched by both w8a8 arms)",
    "leg=host scope=p5d2-forward:uncovered (f32 reference path; it never quantises)",
];

/// A shape the activation quantiser cannot tile is a named refusal, never a padded tensor.
fn block_refusal(e: Fp8Error) -> Error {
    Error::new(format!(
        "p6w1: K is not a multiple of the 128 block ({e}; the activation quantiser's 1x128 \
         groups cannot tile in_dim)"
    ))
}

/// A quantiser failure keeps its own name: it is never a quiet pass-through of the f32
/// activation (`p6w1: activation quantiser has no device entry`).
fn quantiser_refusal(e: Fp8Error) -> Error {
    Error::new(format!("p6w1: activation quantiser refused the tensor ({e})"))
}

#[cfg(test)]
mod r4_dense_witness_tests {
    use super::*;

    #[test]
    fn historical_judge_rejects_new_dense_and_mixed_dispatch() {
        let switches = W8a8Switches::parse(Some("1"), Some("1")).unwrap();
        let mut old = W8a8LaneWitness::default();
        old.note_call();
        old.note_dispatch(KernelUsed::W8a8Mma);
        old.record_quantised(1, 6144, false).unwrap();
        old.judge(switches).unwrap();
        let mut dense = W8a8LaneWitness::default();
        dense.note_call();
        dense.note_dispatch(KernelUsed::R4CutlassDense);
        dense.record_quantised(1, 6144, false).unwrap();
        assert!(dense.line(switches).contains("kernel_used=cutlass_sm100_dense_fp8"));
        assert_eq!(dense.arm(), ArmState::Unrecorded);
        assert!(dense.judge(switches).is_err());
        dense.note_dispatch(KernelUsed::W8a8Mma);
        assert!(dense.mixed_kernels);
        assert!(dense.judge(switches).is_err());
    }
    #[test]
    fn mixed_m1_native3_lane_keeps_first_tag_and_rejects_historical_judge() {
        let switches = W8a8Switches::parse(Some("1"), Some("1")).unwrap();
        let mut lane = W8a8LaneWitness::default();
        lane.note_call();
        lane.note_dispatch(KernelUsed::R4CutlassDense);
        lane.record_quantised(1, 6144, false).unwrap();
        lane.note_call();
        lane.note_dispatch(KernelUsed::R4CutlassDenseNative3);
        lane.record_quantised(3, 6144, false).unwrap();
        assert!(lane.mixed_kernels);
        assert_eq!(lane.kernel_used, Some(KernelUsed::R4CutlassDense));
        let line = lane.line(switches);
        assert!(line.contains("kernel_used=cutlass_sm100_dense_fp8"));
        assert!(!line.contains("kernel_used=mixed"));
        assert_eq!(lane.arm(), ArmState::Unrecorded);
        assert!(lane.judge(switches).is_err());
    }

    #[test]
    fn native3_dispatch_never_passes_the_historical_kernel_judge() {
        let switches=W8a8Switches::parse(Some("1"),Some("1")).unwrap();
        let mut lane=W8a8LaneWitness::default();
        lane.note_call();lane.note_dispatch(KernelUsed::R4CutlassDenseNative3);
        lane.record_quantised(3,6144,false).unwrap();
        assert!(lane.line(switches).contains("kernel_used=cutlass_sm100_dense_fp8_native3"));
        assert_eq!(lane.arm(),ArmState::Unrecorded);assert!(lane.judge(switches).is_err());
        lane.note_dispatch(KernelUsed::R4CutlassDense);assert!(lane.mixed_kernels);
        assert!(lane.judge(switches).is_err());
    }

}
