//! P2-M4: the trtllm-gen FP4 expert path on the short (batch) lane.
//!
//! `IG_EXPERT_TRTLLM=1` (default off) replaces the layer's `n_chain` masked DG
//! chains (`run_routed_moe_dg_scratch`'s merged arm) with ONE trtllm-gen call
//! chain: one fused gate|up GEMM (swiGlu in the epilogue) followed by one down
//! GEMM, over the same routing decision:
//!
//! ```text
//!   recv f32 rows --quant--> E4M3 + linear [T, K/32] E8M0
//!                 --plan--> routeMap / ctaIdxXyTo* / numNonExitingCtas (device)
//!                 --GEMM1-> [padded, 2H] x [T, H] -> C e4m3 + R8c4 SfC (swiGlu)
//!                 --GEMM2-> C x down weights -> bf16 [padded, H]
//!                 --finalize (existing)--> moe_out
//! ```
//!
//! The kernel is the vendored trtllm-gen cubin pair (`config[1293]` /
//! `config[2742]`, 128x8 tiles) driven through the library C ABI in
//! `ig_kernels::trtllm_fp4`; the weights are re-ordered at load into the
//! reference implementation's pre-permuted row order (`w31`) with R128c4
//! scales.
//!
//! This module holds only what can be decided and unit-tested on the host: the
//! switch contract, the numeric gate's tolerance, and the reporting helpers.
//! The EP-graph opt-in `IG_EP_GRAPH_TRTLLM_OK` (default off) sits in the switch
//! list below; it widens only the decode-phase graph+trtllm combination, keeps
//! the prefill block eager, and refuses the pair by name only when the prefill
//! graph switch `IG_PREFILL_CUDA_GRAPH` is armed too.
//! The launch path lives behind `#[cfg(all(ig_fp8_gemm, ig_trtllm_fp4))]` and
//! takes plain `ig_kernels` types, so the DG lane's own tables never leave
//! `dsv4.rs`.
//!
//! ## Why this is a drift arm and not a bitwise arm
//!
//! The DG chain quantises its activation with a per-expert 128-row tile scale
//! (one E8M0 exponent per expert), while the routed MxE4m3 contract wants one
//! exponent per 32-element block. So the two paths necessarily feed the GEMM
//! different (both faithful) activation bytes, and the outputs can only agree
//! within a tolerance, never bitwise. What CAN be bitwise is proven elsewhere:
//! on identical operand bytes the prototype's GEMM1 is 786432/786432 identical
//! to flashinfer (a measured run).
//!
//! English-only code (gate: scripts/check-code-english.sh).

use std::sync::OnceLock;

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The switch. Unset / "" / "0" keeps today's lane byte for byte.
pub const TRTLLM_SWITCH: &str = "IG_EXPERT_TRTLLM";
/// The numeric gate (measurement only; runs both paths on the same step).
///
/// Scope: with `IG_EXPERT_TRTLLM_PREFILL=1` armed, the gate covers the PREFILL
/// block and reports `EXPERT_TRTLLM_PREFILL_GATE`; the batch decode block is not
/// gated in that arm because its DG reference is produced after it (it would
/// compare against the previous layer). Without the prefill arm the gate covers
/// the decode shape exactly as before.
pub const GATE_SWITCH: &str = "IG_EXPERT_TRTLLM_GATE";
/// The prefill gate's SELF-CHECK (`=1`, default off, measurement only): instead
/// of the trtllm chain, run the SAME Q8/static reference chain a second time and
/// compare the two outputs through the same probe. Both sides then come from one
/// deterministic chain over the same live rows, so `rel_rms` must be ~0 and
/// `top1` 1.0; anything else proves the probe, the reference buffer or the row
/// layout is wrong, and no trtllm number can be trusted. Requires
/// `PREFILL=1 GATE=1`; refused at startup otherwise.
pub const GATE_SELFTEST_SWITCH: &str = "IG_EXPERT_TRTLLM_GATE_SELFTEST";
/// The table instrumentation (`=1`, default off, requires the gate arm because
/// the DG chain must run to leave its table in the region): one D2H per forward
/// of the DG table, the CSR counts, the plan's table and its liveness mask, then
/// an element-by-element comparison printed as `ds: TABLE_DIFF ...`.
pub const TABLE_DUMP_SWITCH: &str = "IG_EXPERT_TRTLLM_TABLE_DUMP";
/// Name of the refusal raised when the plan's table and the DG chain's do not
/// agree (a named failure, not a number to interpret).
pub(crate) const TABLE_DIFF_REFUSAL: &str = "EXPERT_TRTLLM_TABLE_DIFF";
/// Name of the refusal raised when a receive is wider than the prepared row
/// bound. It is a HARD error at both call sites (the prefill and the decode
/// branch of `dsv4.rs`), never a fallback: a block wider than the plan is
/// refused instead of being truncated, so a lane that hands the plan more rows
/// than it was prepared for can never produce partial rows.
pub(crate) const ROWS_OVER_CAP_REFUSAL: &str = "reason=rows_over_cap";
/// Name of the driver's preflight refusal: the SAME capacity predicate as
/// [`ROWS_OVER_CAP_REFUSAL`] (both go through [`rows_over_cap`]), evaluated
/// before the first forward instead of at the first wide layer. A distinct
/// token, so a lease log separates "refused before any forward, no run burned"
/// from "refused inside the first forward".
pub(crate) const PREFILL_PREFLIGHT_REFUSAL: &str = "EXPERT_TRTLLM_REFUSED_PREFLIGHT";
/// The GEMM1 self-dot bisect (`=1`, default off, epilogue-only): recomputes one
/// output element of the fused gate|up GEMM in f64 from the bytes the kernel
/// consumed and prints `EXPERT_TRTLLM_CHAIN_TRACE`. Splits "the kernel is fed the
/// wrong bytes/layout" from "the bytes themselves are wrong".
pub const TRACE_SWITCH: &str = "IG_EXPERT_TRTLLM_TRACE";
/// The same-layer snapshot comparison (`=1`, default off, gate arm only): copies
/// BOTH sides for one layer at the moment both are final (the start of the next
/// layer) and compares them in the epilogue. This is the method the epilogue-time
/// gate could not use -- by then the DG buffer had been cleared.
pub const SNAPSHOT_SWITCH: &str = "IG_EXPERT_TRTLLM_SNAPSHOT";
/// Dump one layer's REAL operands in the parity driver's layout
/// (`=1`, default off): makes the bit-exact-vs-flashinfer comparison runnable on
/// engine bytes with no engine running.
pub const DUMP_SWITCH: &str = "IG_EXPERT_TRTLLM_DUMP_OPERANDS";
/// The real-output self-check. **Default ON** when the path is armed: it is one
/// small device reduction per layer plus one readback per step, and it is what
/// turns "fast but wrong" into a named failure instead of zero tokens. `=0`
/// restores the pure timing arm (for the final number, after the self-check has
/// been green on the same shape).
pub const SELFCHECK_SWITCH: &str = "IG_EXPERT_TRTLLM_SELFCHECK";
/// The prefill arm (`=1`, default off): route a batch lane PREFILL block -- a
/// receive wider than one masked alignment step, i.e. the merged 8 x 128 batch
/// cell at `IG_BATCH_MAX=1024` -- through the same trtllm-gen FP4 chain the
/// 64-row decode shape uses. Off: unset / "" / "0" / "false", and the lane is
/// byte-identical to the decode-only form. Refused at startup when it cannot be
/// served (no `IG_EXPERT_TRTLLM=1`, or a lane whose widest prefill block
/// exceeds the launcher's row budget), so an armed lease never falls back to
/// the Q8 chain.
///
/// Combined with `IG_EXPERT_TRTLLM_GATE=1` it runs the numeric gate at prefill
/// width too: the lane's shipped second chain (the Q8/dp4a static chain, which
/// is what the unarmed arm computes at this width -- the DG masked chain has no
/// 1024-row form) is run FIRST into the step output, the trtllm chain then
/// finalizes into the library accumulator, and the two [rows, hidden] results
/// are compared by the same probe. That keeps the step output (and every token
/// downstream of it) on the reference path, so the gate measures the drift
/// without perturbing the run.
pub const PREFILL_SWITCH: &str = "IG_EXPERT_TRTLLM_PREFILL";
/// The decode-phase half of the same chain (`IG_EXPERT_TRTLLM_DECODE`, default
/// 1 = today's lane).
///
/// `IG_EXPERT_TRTLLM=1` arms the trtllm-gen FP4 chain for BOTH blocks, and until
/// this switch landed the two could not be separated: `PREFILL=1` requires
/// `IG_EXPERT_TRTLLM=1` (see [`prefill_startup_gate`]) and that same switch
/// armed the decode branch, so "trtllm prefill + native decode" had never been
/// run when the decode regression was measured. `PREFILL=1 DECODE=0` is that
/// split: the prefill block keeps the trtllm chain and the decode steps keep the
/// lane's own DG/Q8 chain (the decode path of the no-prefill arm).
///
/// Scope: ONE site, the decode branch of the routed-MoE chain
/// (`real/dsv4.rs::run_routed_moe_dg_scratch`, the `armed()` test above the
/// trtllm decode call, now `armed() && decode_on()`). The prefill branch keeps
/// `armed() && prefill_on()`, so this switch can never make a `PREFILL=1` arm
/// fall back to the Q8 chain at prefill width.
///
/// Value contract: only unset / "" / "1" (default: decode on) and "0" (decode
/// off) are accepted. Every other value is refused by name at startup, even with
/// the path off, because a lease whose arm silently ran the baseline is worse
/// than a failed lease.
///
/// `DECODE=0` with `PREFILL=0` (or with `IG_EXPERT_TRTLLM=0`) is ALLOWED and
/// simply means the native chain everywhere: the decode block would have run the
/// native chain anyway, so the switch is an identity there rather than a silent
/// no-op that could read as a measured arm. `DECODE=0 PREFILL=1` still pays the
/// path's residency (the 43 per-layer weight images and the plan group stay
/// allocated for the prefill block), so that arm prices the decode EMISSION, not
/// the layout shift.
pub const DECODE_SWITCH: &str = "IG_EXPERT_TRTLLM_DECODE";
/// The one line that reports the split this process will run:
/// `EXPERT_TRTLLM_PHASE decode=trtllm|native prefill=trtllm|native`.
///
/// Printed once per process at the startup gate, before any model or device
/// work, so a lease can prove from a rank log alone which of the four
/// combinations each arm actually ran -- including the `decode=native
/// prefill=native` of a lane without the path.
pub const PHASE_LINE: &str = "ds: EXPERT_TRTLLM_PHASE";
/// The decode-seam host barrier (`IG_DECODE_SEAM_BARRIER`, default 0).
///
/// WHAT IT DOES. At the decode seam of the rank-parallel lane -- the point
/// between the prefill section and the first decode step, next to
/// `decode_phase_begin`, in `bin/ig-ep-cli.rs` -- every rank waits on the lane's
/// existing `HostBarrier` before it enters the decode loop, so the ranks start
/// their first all-to-all together.
///
/// WHY IT IS A CANDIDATE. The prefill section has no barrier
/// (`IG_PREFILL_BARRIER_OVERLAP` is off by default), so the ranks reach the
/// decode seam at different times. The first arrived rank then waits inside
/// DeepEP's dispatch while the others are still in the prefill tail, and
/// DeepEP's poll backing-off can turn a millisecond entry skew into the tens of
/// milliseconds of `ep_disp_wait` the trtllm-prefill arm shows -- with the slow
/// rank moving from rep to rep, which is what a per-run entry-order effect looks
/// like and what a static layout defect does not.
///
/// SCOPE AND FAILURE MODE. One wait per process, outside every capture (the
/// decode graph is captured later, inside the loop, and `HostBarrier::wait`
/// itself refuses file IO inside a captured region); it allocates nothing on the
/// device and holds no device resource. The rendezvous is the lane's own
/// file-based barrier: a rank that dies BEFORE the wait cannot release the
/// others, so they stop at the barrier's own 900 s deadline and fail by name
/// (`ep barrier timeout at tag 0 (rank r)`) instead of waiting forever, and the
/// lease's per-run timeout kills the run at the same scale. The tag namespace is
/// per lane (`<IG_EP_DIR>/seam_<lane>/barrier`, tag 0), so the seam can never
/// rendezvous with a layer-parity barrier; a re-run that reuses a DIRTY
/// `IG_EP_DIR` would find tag 0 already complete and return at once, which is
/// why the line prints `waited_ms` -- a 0.000 reading is the signature.
///
/// Lives next to the other phase seams so its value contract is unit-tested on
/// the CPU with them; the wait itself belongs to the driver.
pub const SEAM_BARRIER_SWITCH: &str = "IG_DECODE_SEAM_BARRIER";
/// Prefix of the one line the seam barrier prints, once per rank, with the wait.
pub const SEAM_BARRIER_ARMED: &str = "ds: SEAM_BARRIER_ARMED";
/// The decode-phase EP graph opt-in next to an ARMED trtllm chain (`=1`,
/// default off). Off: unset / "" / "0" keeps the pre-guard lane byte for byte --
/// an armed trtllm switch forces the EP graph eager and an explicit
/// IG_EP_CUDA_GRAPH=1 is refused by name. On: the decode step may be captured
/// with IG_EXPERT_TRTLLM=1, and also with IG_EXPERT_TRTLLM_PREFILL=1 because
/// only the decode step is captured while the prefill block runs eager. The
/// prefill PLAN is the part that is not capturable, so the pair stays refused by
/// name only when the prefill graph switch IG_PREFILL_CUDA_GRAPH is armed
/// (exact "1") as well.
pub const EP_GRAPH_OK_SWITCH: &str = "IG_EP_GRAPH_TRTLLM_OK";
/// The largest token-dim CTA count this build admits, i.e. the largest
/// `trtllm_max_ctas(rows_cap)` a plan may reach. It is a DERIVED number, not a
/// round one: 6172 is the SMALLEST bound whose ceiling covers the 8192-row
/// merged cell, the ceiling being the largest `rows_cap` with
/// `max_ctas(rows_cap) <= LAUNCHER_MAX_CTAS`:
///
/// ```text
/// max_ctas(rows) = min(6*rows, 32) + (6*rows - min(6*rows, 32)) / 8
///                = 32 + (6*rows - 32) / 8     (integer division)
/// max_ctas(8191) = 32 + (49146 - 32) / 8 = 32 + 6139 = 6171
/// max_ctas(8192) = 32 + (49120 - 32) / 8 = 32 + 6140 = 6172
/// max_ctas(8193) = 32 + 6140             = 6172   (49126 / 8 truncates)
/// max_ctas(8194) = 32 + (49164 - 32) / 8 = 32 + 6141 = 6173
/// ```
///
/// so `ceiling(6171) = 8191 < 8192` (6171 CTAs cannot carry the merged cell)
/// and `ceiling(6172) = 8193 >= 8192`: 6172 is the minimum, and the 8192-row
/// capacity sits one row inside the ceiling while its plan's
/// `rows_buf = 6172 * 8 = 49376` padded rows fills the extent exactly.
///
/// WHY IT MAY EXCEED THE VENDORED `MaxNumCtas` (still 2048). `setKernelParams`
/// declares `int32_t const maxNumCtas = KernelParams::MaxNumCtas` as its 33rd
/// positional parameter, but `BatchedGemmInterface::run` fills that slot with
/// `numCtaBatch` (BatchedGemmInterface.h:736, the value `getGridDim` derives
/// from `mMaxNumCtasInTokenDim`). `setKernelParams` then sets
/// `cgaOffset = maxNumCtas` and
/// `paddedTokensInBatchDim = cgaOffset * tile_n * clusterDim`
/// (KernelParams.h:518-523, :549-553), so the TMA token extent follows THIS
/// launch's CTA count. `MaxNumCtas` itself only sizes the two
/// `ctaIdxXyTo*[MaxNumCtas]` arrays, which are written in the STATIC-batch
/// branches alone (KernelParams.h:467-503, with the
/// `cgaOffset + numCgas > MaxNumCtas` throw at :488); the routed MoE plan is
/// dynamic (`dynB` tactics 1293/2742, the device-buffer inputs
/// `mPtrTotalNumPaddedTokens` / `mPtrNumNonExitingCtas`) and takes the else
/// branch at :518-524, which reads those pointers and never touches the arrays.
/// Hence the bound is what admits the capacity, and it is passed as a VALUE:
/// changing `MaxNumCtas` itself would grow the 17472-byte parameter block and
/// force a cubin respin, changing this does not (the C ABI audit still reads
/// 17472).
pub const LAUNCHER_MAX_CTAS: i32 = 6172;
/// `DG_TRTLLM_FP4_TILE_N`: the launcher's token-dim tile, i.e. the padded rows
/// one token-dim CTA maps.
pub const LAUNCHER_TILE_N: i32 = 8;
/// The receive-row capacity the prefill arm prepares for: **8192**, the widest
/// receive the merged batch cell can produce (world 8 x bound_r 1024; the local
/// merged block is `IG_BATCH_MAX=1024` rows, the receive is the union over
/// ranks). Derived twice over:
///   * 8192 is the smallest capacity that admits the H1 cell: the layer guard
///     and the driver preflight both refuse `rows > cap`, so a 1024-row cap
///     refuses the very arm the raise exists to measure (that is the
///     `rows=8192 rows_cap=1024` refusal of a measured run);
///   * 8192 <= `prefill_rows_ceiling(6, 32)` = 8193 under
///     `LAUNCHER_MAX_CTAS = 6172`, while 6171 CTAs (ceiling 8191) would be one
///     row short -- which is why the CTA bound moved in the same commit.
///
/// A COMPILE-TIME CONSTANT, deliberately: an env override would let "today's
/// lane" and "the raised lane" share one binary and destroy the single-variable
/// proof. ROLLBACK IS `git revert` + a rebuild (canonical release + nvcc);
/// there is no runtime switch back to 1024 -- `IG_EXPERT_TRTLLM_PHASE_CAP=0` is
/// not one, because with this cap it prepares at 8192 at adopt
/// (`prepare_rows_cap_for`) instead of at the decode width.
pub const PREFILL_ROWS_CAP: i32 = 8192;

/// Absolute tolerance of the numeric gate's per-element evidence line.
///
/// This pair is **evidence, not the verdict**: the two paths quantise their
/// activations differently by design (the DG chain uses one E8M0 exponent per
/// expert 128-row tile; the routed MxE4m3 contract uses one per 32-element
/// block), so a single block can carry up to a 2x different scale and a
/// per-element band has no dtype derivation. The verdict is
/// [`GATE_REL_RMS_MAX`] on the layer output; the fraction outside this pair is
/// printed next to the relative RMS so a reader can see the distribution.
pub const GATE_REL_RMS_MAX: f64 = 2.0e-2;
///
/// Chosen from the one rounding step the two paths cannot share: the trtllm
/// chain stores its down output in bf16 (the pinned tactic's C dtype), so a
/// single element already carries up to `2^-8` of relative rounding, and the
/// two activation quantisers differ by at most one binade on a 32-element
/// block. An element that is large in absolute terms therefore moves by
/// `4e-3 * |x|`; `1e-3` absolute covers the near-zero elements where a
/// relative test is meaningless. Both are reported, never assumed: the gate
/// prints max |a-b| and the over-tolerance count, and `GATE_MAX_OVER_FRACTION`
/// is the pass line for the lease.
pub const GATE_TOL_ABS: f32 = 1.0e-3;
/// Relative tolerance (see [`GATE_TOL_ABS`]).
pub const GATE_TOL_REL: f32 = 4.0e-3;
/// Fraction of compared elements allowed to exceed the tolerance pair.
pub const GATE_MAX_OVER_FRACTION: f64 = 1.0e-3;

/// The prefill gate's decision-level pass line, i.e. the share of live receive
/// rows whose top-1 (argmax over the hidden dimension) agrees between the two
/// chains. Read from the same probe as `rel_rms`, reported next to it.
///
/// WHY IT IS A SEPARATE NUMBER AND NOT A SUBSTITUTE FOR THE TOKEN TOP-1: the
/// gate compares the expert segment, which is earlier than the logits, so this
/// index is the hidden-vector argmax and NOT the vocabulary argmax. It answers
/// "does the strongest channel of the expert result survive the FP4 path", and
/// the token-level D2 gate stays the two-arm ids/logits comparison. Both are
/// printed; a numeric FAIL here is never folded into a silent pass.
pub const PREFILL_GATE_TOP1_MIN: f64 = 0.999;

/// Strict value contract of `IG_EXPERT_TRTLLM`: only unset / "" / "0" / "1".
///
/// No clamping, no "true"/"on"/"yes", no whitespace games: an unrecognised
/// value is refused by name before any model or device work, because a lease
/// whose arm silently ran the baseline is worse than a failed lease.
pub fn trtllm_parse(value: Option<&str>) -> Res<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(s) => Err(format!(
            "EXPERT_TRTLLM_REFUSED: {TRTLLM_SWITCH}={s} is not one of 0/1 (unset and the empty \
             string are the default-off lane; 1 replaces the layer's masked DG chains with one \
             trtllm-gen gate|up + down call chain; no clamping, no silent fallback)"
        )
        .into()),
    }
}

/// Strict value contract of `IG_EXPERT_TRTLLM_GATE`: the same 0/1 discipline.
/// Meaningful only together with [`TRTLLM_SWITCH`]; a gate without the path is
/// refused by [`gate_parse`]'s caller instead of being ignored.
pub fn gate_parse(value: Option<&str>) -> Res<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(s) => Err(format!(
            "EXPERT_TRTLLM_REFUSED: {GATE_SWITCH}={s} is not one of 0/1 (1 runs BOTH expert \
             paths on the same step and reports their difference; it never changes the step's \
             output)"
        )
        .into()),
    }
}

/// Strict value contract of `IG_EXPERT_TRTLLM_SELFCHECK`. Unset is ON when the
/// path is armed (the safe default for this stage); "0" turns it off.
pub fn selfcheck_parse(value: Option<&str>) -> Res<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(s) => Err(format!(
            "EXPERT_TRTLLM_REFUSED: {SELFCHECK_SWITCH}={s} is not one of 0/1 (unset means ON: the \
             real-output self-check is the guard against a fast-but-wrong path)"
        )
        .into()),
    }
}

fn cached<T: Clone + 'static>(
    cell: &'static OnceLock<Result<T, String>>,
    f: impl FnOnce() -> Res<T>,
) -> Res<T> {
    cell.get_or_init(|| f().map_err(|e| e.to_string()))
        .clone()
        .map_err(|e| e.into())
}

/// `IG_EXPERT_TRTLLM`, latched once. `Err` is the named refusal.
pub fn armed() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || {
        trtllm_parse(std::env::var(TRTLLM_SWITCH).ok().as_deref())
    })
}

/// `IG_EXPERT_TRTLLM_SELFCHECK`, latched once (unset = on).
pub fn selfcheck_on() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || {
        selfcheck_parse(std::env::var(SELFCHECK_SWITCH).ok().as_deref())
    })
}

/// Strict value contract of `IG_EXPERT_TRTLLM_PREFILL`: unset / "" / "0" /
/// "false" is the default-off lane, "1" arms the prefill block, and every other
/// value is refused by name (no clamping, no "true"/"on"/"yes": a lease whose
/// arm silently ran the baseline is worse than a failed lease).
pub fn prefill_parse(value: Option<&str>) -> Res<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") | Some("false") => Ok(false),
        Some("1") => Ok(true),
        Some(s) => Err(format!(
            "EXPERT_TRTLLM_REFUSED: {PREFILL_SWITCH}={s} is not one of 0/1/false (unset, the empty \
             string, \"0\" and \"false\" are the default-off lane; 1 routes a batch prefill block, \
             i.e. a receive wider than one masked alignment step, through the trtllm-gen FP4 \
             chain; no clamping, no silent fallback)"
        )
        .into()),
    }
}

/// `IG_EXPERT_TRTLLM_PREFILL`, latched once. `Err` is the named refusal.
pub fn prefill_on() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || {
        prefill_parse(std::env::var(PREFILL_SWITCH).ok().as_deref())
    })
}

/// Strict value contract of [`DECODE_SWITCH`]: only unset / "" / "1" (the
/// default, decode on) and "0" (decode off); every other value is refused by
/// name. No "true"/"on"/"yes", no whitespace games, no clamping.
pub fn decode_parse(value: Option<&str>) -> Res<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(s) => Err(format!(
            "EXPERT_TRTLLM_REFUSED: {DECODE_SWITCH}={s} is not one of 0/1 (unset and the empty \
             string keep the default 1: the decode block runs the trtllm-gen FP4 chain; 0 keeps \
             that chain for the prefill block only and leaves the decode block on the lane's own \
             DG/Q8 chain; no clamping, no silent fallback)"
        )
        .into()),
    }
}

/// `IG_EXPERT_TRTLLM_DECODE`, latched once. `Err` is the named refusal.
pub fn decode_on() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || {
        decode_parse(std::env::var(DECODE_SWITCH).ok().as_deref())
    })
}

/// Strict value contract of [`SEAM_BARRIER_SWITCH`]: only unset / "" / "0" /
/// "1". A typo is a named refusal, never a silent off: an arm that was meant to
/// be synchronised and silently was not would read as a measured arm.
pub fn seam_barrier_parse(value: Option<&str>) -> Res<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(s) => Err(format!(
            "EXPERT_TRTLLM_REFUSED: {SEAM_BARRIER_SWITCH}={s} is not one of 0/1 (unset, the \
             empty string and \"0\" are the default-off lane; 1 makes every rank wait on the \
             lane's host barrier at the decode seam; no clamping, no silent fallback)"
        )
        .into()),
    }
}

/// `IG_DECODE_SEAM_BARRIER`, latched once. `Err` is the named refusal.
pub fn seam_barrier_on() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || {
        seam_barrier_parse(std::env::var(SEAM_BARRIER_SWITCH).ok().as_deref())
    })
}

/// Strict value contract of `IG_EP_GRAPH_TRTLLM_OK`: only unset / "" / "0" /
/// "1". A typo is a named refusal, never a silent off: the whole point of the
/// switch is to make a graph+trtllm lease auditable.
pub fn ep_graph_ok_parse(value: Option<&str>) -> Res<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(s) => Err(format!(
            "EXPERT_TRTLLM_GRAPH_OK_REFUSED: {EP_GRAPH_OK_SWITCH}={s} is not one of 0/1 \
             (unset, the empty string and \"0\" are the default-off lane; 1 allows the decode \
             EP graph to be captured with IG_EXPERT_TRTLLM=1, and with \
             IG_EXPERT_TRTLLM_PREFILL=1 too as long as IG_PREFILL_CUDA_GRAPH is not 1, the \
             prefill block always staying eager; no clamping, no silent fallback)"
        )
        .into()),
    }
}

/// `IG_EP_GRAPH_TRTLLM_OK`, latched once. `Err` is the named refusal.
pub fn ep_graph_ok() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || {
        ep_graph_ok_parse(std::env::var(EP_GRAPH_OK_SWITCH).ok().as_deref())
    })
}

/// The loud provenance line owed when the opt-in actually arms the decode
/// graph and only the decode trtllm chain is armed. It names the armed scope,
/// the switch and the residual risk so a lease log can never read
/// `captures>0` as "the opt-in was off" and can tell the two scopes apart.
pub(crate) const EP_GRAPH_TRTLLM_OK_LINE: &str = "ds: EXPERT_TRTLLM_GRAPH_TRTLLM_OK scope=decode_only (IG_EP_GRAPH_TRTLLM_OK=1: the decode EP graph is captured with the trtllm expert chain armed; residual risk: the per-step plan read and the 719 history are assumed capture-legal -- watch captures>0, illegal=0 and the first steps' logits)";

/// The same provenance line when the trtllm PREFILL block is armed too: the
/// decode step is still the only captured scope and the prefill block stays
/// eager, so the line says both things.
pub(crate) const EP_GRAPH_TRTLLM_OK_PREFILL_LINE: &str = "ds: EXPERT_TRTLLM_GRAPH_TRTLLM_OK scope=decode_only trtllm_prefill=1 (IG_EP_GRAPH_TRTLLM_OK=1: the decode EP graph is captured with the trtllm expert chain armed while the prefill block stays eager; residual risk: the per-step plan read and the 719 history are assumed capture-legal -- watch captures>0, illegal=0 and the first steps' logits)";

/// The default-on lane's named eager fallback when the opt-in is set but the
/// uncapturable prefill PLAN is armed (IG_EXPERT_TRTLLM_PREFILL=1 together with
/// IG_PREFILL_CUDA_GRAPH=1). The same combination with an EXPLICIT graph
/// request uses `EP_GRAPH_PREFILL_REFUSAL` instead.
pub(crate) const EP_GRAPH_PREFILL_EAGER: &str = "ds: EXPERT_TRTLLM_GRAPH_PREFILL_REFUSED (IG_EP_GRAPH_TRTLLM_OK=1 with IG_EXPERT_TRTLLM_PREFILL=1 and IG_PREFILL_CUDA_GRAPH=1: the prefill plan is the uncapturable part, so the EP graph stays off and the prefill block runs eager; drop IG_PREFILL_CUDA_GRAPH to capture the decode step)";

/// The named panic raised by an EXPLICIT `IG_EP_CUDA_GRAPH=1` when the opt-in
/// is on but the uncapturable prefill PLAN is armed.
pub(crate) const EP_GRAPH_PREFILL_REFUSAL: &str = "EXPERT_TRTLLM_GRAPH_PREFILL_REFUSED: IG_EP_CUDA_GRAPH=1 is unsatisfiable with IG_EXPERT_TRTLLM_PREFILL=1 and IG_PREFILL_CUDA_GRAPH=1 even with IG_EP_GRAPH_TRTLLM_OK=1 (the prefill plan is the uncapturable part; the decode plan is the only part the opt-in legalises, and prefill must stay eager). Drop IG_PREFILL_CUDA_GRAPH or IG_EXPERT_TRTLLM_PREFILL";

/// The historical refusal next to an explicit graph request while a trtllm
/// switch is armed. The opt-in-unset lane must keep this byte for byte, so the
/// exact text is pinned by `ep_graph_marker_strings_are_the_contract`.
pub(crate) const EP_GRAPH_TRTLLM_REFUSAL: &str = "EXPERT_TRTLLM_GRAPH_REFUSED: IG_EP_CUDA_GRAPH=1 is unsatisfiable with IG_EXPERT_TRTLLM=1 (the trtllm plan is built and read on the device every step and is not graph-capturable; replaying it faults with cudaError 719). Drop IG_EP_CUDA_GRAPH (the lane then runs eager) or unset the trtllm switch";

/// The historical forced-eager notice on the default-on lane while a trtllm
/// switch is armed. Exact text pinned for the same reason.
pub(crate) const EP_GRAPH_FORCED_EAGER: &str = "ds: EXPERT_TRTLLM_GRAPH_FORCED_EAGER (the trtllm plan is not graph-capturable; the EP graph stays off for this arm)";

/// What `ep_graph_default_on` must do for one switch tuple. Pure: no
/// environment and no process state, so the whole default-off/opt-in contract
/// is unit-tested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EpGraphPolicy {
    /// Graph off; no notice.
    Eager,
    /// Graph off; the historical forced-eager notice is owed.
    EagerForcedTrtllm,
    /// Graph off; the opt-in is on but the uncapturable prefill plan is armed,
    /// so the named prefill fallback line is owed.
    EagerPrefillRefused,
    /// Graph on; no notice.
    Graph,
    /// Graph on under the opt-in with only the decode trtllm chain armed; the
    /// decode_only provenance line is owed.
    GraphTrtllm,
    /// Graph on under the opt-in with the trtllm prefill block armed too; only
    /// the decode step is captured (the prefill block stays eager), and the
    /// decode_only + trtllm_prefill=1 provenance line is owed.
    GraphTrtllmPrefill,
    /// Explicit graph request refused with the historical trtllm marker.
    RefuseTrtllm,
    /// Explicit graph request refused with the prefill marker.
    RefusePrefill,
}

/// The whole EP-graph default policy for one tuple. With `opt_in` false this is
/// exactly the pre-opt-in guard, for every value of `prefill_graph`. With it
/// true the decode-phase trtllm pair may capture even when the trtllm prefill
/// block is armed, because only the decode step is captured; the pair is
/// refused by name only when the prefill graph lane is armed as well, i.e. when
/// the uncapturable prefill PLAN would have to be captured.
pub(crate) fn ep_graph_policy(
    graph: Option<&str>,
    trtllm_decode: bool,
    trtllm_prefill: bool,
    prefill_graph: bool,
    opt_in: bool,
    default_on_lane: bool,
) -> EpGraphPolicy {
    // The prefill plan is uncapturable only while BOTH the prefill block and
    // its graph lane are armed; an eager prefill block is graph-safe.
    let uncapturable_prefill = trtllm_prefill && prefill_graph;
    match graph {
        Some("0") => EpGraphPolicy::Eager,
        Some("1") => {
            if opt_in && uncapturable_prefill {
                EpGraphPolicy::RefusePrefill
            } else if (trtllm_decode || trtllm_prefill) && !opt_in {
                EpGraphPolicy::RefuseTrtllm
            } else if opt_in && trtllm_prefill {
                EpGraphPolicy::GraphTrtllmPrefill
            } else if opt_in && trtllm_decode {
                EpGraphPolicy::GraphTrtllm
            } else {
                EpGraphPolicy::Graph
            }
        }
        _ => {
            if !default_on_lane {
                EpGraphPolicy::Eager
            } else if uncapturable_prefill {
                if opt_in {
                    EpGraphPolicy::EagerPrefillRefused
                } else {
                    EpGraphPolicy::EagerForcedTrtllm
                }
            } else if trtllm_prefill {
                if opt_in {
                    EpGraphPolicy::GraphTrtllmPrefill
                } else {
                    EpGraphPolicy::EagerForcedTrtllm
                }
            } else if trtllm_decode {
                if opt_in {
                    EpGraphPolicy::GraphTrtllm
                } else {
                    EpGraphPolicy::EagerForcedTrtllm
                }
            } else {
                EpGraphPolicy::Graph
            }
        }
    }
}

/// The plan's token-dim CTA count for one receive width, i.e. the exact mirror
/// of `max_ctas_for` in `dg_trtllm_fp4.cu` (which itself mirrors the vendored
/// `getMaxNumCtasInBatchDim`): the first `min(pairs, experts)` CTAs cover one
/// pair each, the rest cover `tile_n` padded rows each. Pure, so the launcher's
/// row budget is unit-testable without a device.
pub fn trtllm_max_ctas(rows_cap: i32, top_k: i32, experts: i32) -> i32 {
    if rows_cap <= 0 || top_k <= 0 || experts <= 0 {
        return 0;
    }
    let pairs = rows_cap * top_k;
    let filled = pairs.min(experts);
    filled + (pairs - filled) / LAUNCHER_TILE_N
}

/// The largest `rows_cap` whose plan still fits the token-dim CTA bound this
/// build admits, i.e. `max_ctas_for(rows_cap) <= LAUNCHER_MAX_CTAS`.
///
/// WHY THIS IS THE BOUND AND NOT `rows_cap <= some round number`: the launcher
/// sizes every TMA descriptor from `maxNumCtas * tile_n` padded rows
/// (`KernelParams.h`: `cgaOffset = maxNumCtas`, then
/// `paddedTokensInBatchDim = cgaOffset * tileN`), and `run()` passes THIS
/// launch's CTA count into that slot, so the extent is a function of the plan
/// width and cannot be raised independently of it. A plan that prepares
/// `rows_buf = max_ctas * tile_n` beyond the admitted bound does not fail -- it
/// launches and TMA clips the tail, which is silent wrong rows. The arithmetic
/// is proved in `ig-kernels/tests/trtllm_fp4_abi.rs`
/// (`the_cta_and_tma_row_budget_pins_the_prepare_ceiling`), re-derived here:
/// under `LAUNCHER_MAX_CTAS = 6172` the production shape (top_k 6, 32 local
/// experts) gives ceiling 8193 (its `rows_buf` is 6172 * 8 = 49376 padded
/// rows, the extent itself), the merged 8192-row receive gives 6172 CTAs /
/// 49376 rows (the same extent, one row inside the ceiling) and the 1024-row
/// batch block gives 796 CTAs / 6368 padded rows (7.75x headroom).
pub fn prefill_rows_ceiling(top_k: i32, experts: i32) -> i32 {
    if trtllm_max_ctas(1, top_k, experts) > LAUNCHER_MAX_CTAS {
        return 0;
    }
    let (mut lo, mut hi) = (1i32, 1i32 << 20);
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        if trtllm_max_ctas(mid, top_k, experts) <= LAUNCHER_MAX_CTAS {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// The capacity-phase switch (`IG_EXPERT_TRTLLM_PHASE_CAP`, default 0).
///
/// WHY IT EXISTS. With `IG_EXPERT_TRTLLM_PREFILL=1` the plan used to be prepared
/// at the PREFILL capacity, so the ~103 MB/rank capacity-sized group was
/// allocated INSIDE `adopt_fp8_lane`, interleaved with the 43 per-layer expert
/// arena uploads, and every buffer allocated after it moved. The same stack
/// without the prefill switch reads 29.963 ms/step (IQR 0.060) while the
/// prefill arm reads 36.850 (IQR 13.282) with identical graph counters, so the
/// adopt-time allocation sequence is the remaining difference.
///
/// `=1` makes the adopt-time geometry the DECODE capacity (byte-for-byte the
/// no-prefill arm) and raises the plan capacity ONCE, at the prefill seam,
/// outside any capture: the high-water-mark contract the DeepEP handle buffers
/// already use (`ensure_device` in deep_ep_cabi.cpp: reuse when large enough,
/// grow otherwise, never shrink). Unset / "0" keeps today's behaviour bit for
/// bit (prepare at the prefill capacity); any other value is a named refusal.
///
/// The switch is the rollback: `IG_EXPERT_TRTLLM_PHASE_CAP=0` restores the
/// shipped lane exactly, with no seam line and no reallocation.
pub const PHASE_CAP_SWITCH: &str = "IG_EXPERT_TRTLLM_PHASE_CAP";

/// Strict value contract of [`PHASE_CAP_SWITCH`]: only unset / "" / "0" / "1".
///
/// No clamping and no "true"/"on"/"yes": a lease whose arm silently ran the
/// other allocation order would be read as a measurement of this one.
pub fn phase_cap_parse(value: Option<&str>) -> Res<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(s) => Err(format!(
            "EXPERT_TRTLLM_REFUSED: {PHASE_CAP_SWITCH}={s} is not one of 0/1 (unset and the \
             empty string are the default-off lane: the plan is prepared at the prefill \
             capacity exactly as before; 1 prepares at the decode capacity and raises it once \
             at the prefill seam, outside any capture; no clamping, no silent fallback)"
        )
        .into()),
    }
}

/// `IG_EXPERT_TRTLLM_PHASE_CAP`, latched once. `Err` is the named refusal.
pub fn phase_cap_on() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || {
        phase_cap_parse(std::env::var(PHASE_CAP_SWITCH).ok().as_deref())
    })
}

/// The `rows_cap` this process prepares the trtllm shape with.
///
/// Off (the shipped default): the masked capacity, so the prepared shape is the
/// decode shape byte for byte. On: the prefill capacity, because the plan's
/// buffers / `rows_buf` / R8c4 SfC extent are all derived from `rows_cap` at
/// prepare and a batch prefill block never fits the masked capacity. Never
/// below the masked capacity, so a decode step stays admissible.
///
/// With the phase-cap switch armed the geometry is ALWAYS the decode capacity
/// (and the prefill capacity is installed later, by `prefill_phase_begin`):
/// that is the whole point of the switch, and `prefill_rows_cap_from_prepared`
/// is the number the seam raises to.
pub fn prepare_rows_cap(align: i32, top_k: i32, experts: i32) -> i32 {
    prepare_rows_cap_staged(
        align,
        top_k,
        experts,
        prefill_on().unwrap_or(false),
        phase_cap_on().unwrap_or(false),
    )
}

/// The env-free half of [`prepare_rows_cap`], so both branches are unit-tested
/// without touching the process environment.
pub fn prepare_rows_cap_for(align: i32, top_k: i32, experts: i32, prefill: bool) -> i32 {
    if !prefill {
        return align;
    }
    PREFILL_ROWS_CAP.min(prefill_rows_ceiling(top_k, experts)).max(align)
}

/// [`prepare_rows_cap`]'s decision, including the phase-cap split (pure).
///
/// `phase_cap && prefill` is the Option-C order: prepare at the DECODE width so
/// the adopt-time allocation sequence (and therefore every address after it)
/// equals the no-prefill arm, then grow at the prefill seam. `!phase_cap` keeps
/// the shipped behaviour for every combination of the other two switches.
pub fn prepare_rows_cap_staged(
    align: i32,
    top_k: i32,
    experts: i32,
    prefill: bool,
    phase_cap: bool,
) -> i32 {
    if phase_cap {
        return align;
    }
    prepare_rows_cap_for(align, top_k, experts, prefill)
}

/// The capacity the prefill seam raises the plan to, given the capacity the
/// plan was prepared with (pure).
///
/// It is the same prefill class [`prepare_rows_cap_for`] computes, floored by
/// the prepared capacity: a lane whose decode width already exceeds the prefill
/// class must keep its decode width, because the plan's own buffers are sized
/// for it. With the shipped geometry that is `8192` from a `128`-row prepare.
pub fn prefill_rows_cap_from_prepared(prepared_rows_cap: i32, top_k: i32, experts: i32) -> i32 {
    prepare_rows_cap_for(prepared_rows_cap, top_k, experts, true)
}

/// The ONE capacity predicate behind every `reason=rows_over_cap` refusal:
/// `rows > cap` is the whole of it.
///
/// WHY IT IS A NAMED FUNCTION. The same decision is made in two places that
/// must never disagree:
///   * the per-layer guard (`dsv4.rs`), on the receive the lane actually got;
///   * the driver's preflight (`ig-ep-cli.rs`, through
///     [`prefill_recv_preflight`]), on the widest receive the run will hand
///     the lane, BEFORE the first forward.
/// A duplicated comparison would let the two drift, and the drift would be
/// invisible: the preflight would pass a run the layer then refuses (the defect
/// a measured run paid 4/4 runs for), or refuse a run that runs.
///
/// The capacity is a prepared row count, so it is never negative; the floor
/// keeps an unprepared plan (`cap = 0`) refusing a non-empty receive instead
/// of underflowing into "fits".
pub fn rows_over_cap(rows: usize, cap: i32) -> bool {
    rows > cap.max(0) as usize
}

/// Mirror of the C probe's scan bound (`probe_rows_buf_for` in
/// dg_trtllm_fp4.cu): a probe reduces c1/c2 over the rows the LAST launch's
/// plan wrote (`max_ctas_for(rows) * tile_n`), never over the installed
/// capacity.
///
/// WHY THIS IS PART OF THE CAPACITY WORK. `selfcheck_on()` defaults ON, and the
/// probe's kernel loops are `rows_buf * inter` (c1) and `rows_buf * hidden`
/// (c2). A capacity installed for prefill therefore made every decode step read
/// ~55 MB per layer of untouched allocation (~2.37 GB/step/rank) unless this
/// bound is applied. Kept as a Rust mirror because the capacity seam's CPU test
/// lane cannot call the C probe; the two expressions are pinned against each
/// other in ig-kernels/tests/trtllm_fp4_abi.rs.
pub fn probe_scan_rows_buf(rows_buf: u32, rows: u32, top_k: i32, experts: i32) -> u32 {
    if rows_buf == 0 || rows == 0 {
        return 0;
    }
    let written = trtllm_max_ctas(rows as i32, top_k, experts) as u32 * LAUNCHER_TILE_N as u32;
    written.min(rows_buf)
}

/// Which capacity the plan is installed at, for the seam's state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapPhase {
    /// Prepared at the decode capacity; no prefill seam has run yet.
    Decode,
    /// The prefill capacity is installed (the plan group was reallocated once).
    Prefill,
    /// The decode seam has run: the capacity is frozen for the rest of the
    /// process, because a captured decode graph holds the plan's pointers.
    Frozen,
}

/// What a seam must do to the library capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapStep {
    /// Nothing: the switch is off, the phase repeated, or the capacity is
    /// already large enough.
    Noop,
    /// Raise the plan capacity to this value (the only case that reallocates).
    Set(i32),
}

/// The pure capacity-phase state machine: no env, no globals, no device.
///
/// Order rules, which are the whole reason it is a state machine:
///   * `begin_prefill` is idempotent and may run at most once before the decode
///     seam; repeating it is a no-op, and running it AFTER the decode seam is a
///     named refusal, because the grow reallocates the plan group and a decode
///     graph captured after that seam holds those pointers;
///   * `begin_decode` freezes the capacity and never reallocates (the capacity
///     is a high-water mark: the prefill width is the wide one);
///   * with `enabled == false` every entry is a no-op, so the disarm path is
///     exactly today's lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapPhaseState {
    /// Capacity the plan was prepared with (the decode width).
    pub decode: i32,
    /// Capacity the prefill seam raises to.
    pub prefill: i32,
    /// Capacity currently installed in the library.
    pub installed: i32,
    /// Where the process is.
    pub phase: CapPhase,
    /// The switch: off makes every entry a no-op.
    pub enabled: bool,
}

impl CapPhaseState {
    /// A process prepared at `decode`, with `prefill` as the seam's target.
    /// `prefill` below `decode` is clamped up: the plan's own buffers are sized
    /// for `decode`, so the capacity can never be installed below it.
    pub fn new(decode: i32, prefill: i32, enabled: bool) -> Self {
        Self {
            decode,
            prefill: prefill.max(decode),
            installed: decode,
            phase: CapPhase::Decode,
            enabled,
        }
    }

    /// The prefill seam: grow to the prefill capacity, at most once.
    pub fn begin_prefill(&mut self) -> Result<CapStep, String> {
        if !self.enabled {
            return Ok(CapStep::Noop);
        }
        if self.phase == CapPhase::Frozen {
            return Err(format!(
                "EXPERT_TRTLLM_CAP_REFUSED reason=prefill_after_decode prepared={} installed={} \
                 want={} ({PHASE_CAP_SWITCH}=1: the prefill capacity must be raised BEFORE the \
                 decode phase begins; the grow reallocates the plan group, and the decode graph \
                 captured after that seam replays the pointers it was captured with, so a late \
                 grow would silently replay them into freed memory)",
                self.decode, self.installed, self.prefill
            ));
        }
        if self.installed >= self.prefill {
            self.phase = CapPhase::Prefill;
            return Ok(CapStep::Noop);
        }
        self.installed = self.prefill;
        self.phase = CapPhase::Prefill;
        Ok(CapStep::Set(self.prefill))
    }

    /// The decode seam: freeze. Never reallocates (the prefill width is the
    /// wider one), so the returned step is always `Noop`; the return value keeps
    /// both seams' shape identical and lets a future shrink be added without
    /// changing the call sites.
    pub fn begin_decode(&mut self) -> CapStep {
        if self.enabled {
            self.phase = CapPhase::Frozen;
        }
        CapStep::Noop
    }
}

/// What [`prefill_gate`] admitted, for the startup line and the lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillAdmission {
    /// The receive-row capacity the PREFILL arm is admitted for (the plan's
    /// capacity at the time a prefill block runs: with
    /// `IG_EXPERT_TRTLLM_PHASE_CAP=1` the plan is prepared at the decode width
    /// and raised to this number at the prefill seam).
    pub rows_cap: i32,
    /// The launcher's own ceiling for this shape (`prefill_rows_ceiling`).
    pub ceiling: i32,
    /// The plan's CTA count at `rows_cap` (must be <= `LAUNCHER_MAX_CTAS`).
    pub max_ctas: i32,
    /// The numeric gate is armed for this prefill arm (`PREFILL=1 GATE=1`), so
    /// the lane runs the shipped second chain as the reference and compares.
    pub gate: bool,
}

/// Admission of `IG_EXPERT_TRTLLM_PREFILL`, evaluated ONCE at startup before
/// any model or device work (pure, so the sandbox pins every branch).
///
/// Refusals, all by name:
///   * a value that is not 0/1/false;
///   * the prefill arm without `IG_EXPERT_TRTLLM=1` (it extends that path's
///     chain, plan and finalize);
///   * a `IG_EXPERT_TRTLLM_GATE` value that is not 0/1 (a typo must never sit
///     silently next to an armed prefill block);
///   * a lane whose widest prefill block exceeds the launcher's own ceiling
///     (the TMA extent: silent tail clipping, never a device error);
///   * a lane wider than the capacity this build prepares (raise
///     `PREFILL_ROWS_CAP` after the chain has been measured on the small one).
///
/// `PREFILL=1` WITH `GATE=1` is ALLOWED since the prefill gate landed: the
/// reference at this width is the lane's shipped Q8/dp4a static chain (the DG
/// masked chain only exists at `rows <= alignment`, so it cannot be the
/// reference for a 1024-row block), and the step output stays on that reference
/// while the trtllm result goes to the library accumulator for the comparison.
///
/// `lane_prefill_rows` is the widest receive a prefill block can hand the path:
/// `max(prefill_alloc_rows, batch_max)`, i.e. the same host-static numbers the
/// lane allocates from.
pub fn prefill_startup_gate(
    value: Option<&str>,
    path_on: bool,
    gate_value: Option<&str>,
    selftest_value: Option<&str>,
) -> std::result::Result<bool, String> {
    let on = prefill_parse(value).map_err(|e| e.to_string())?;
    // Validated even when the arm is off, so a typo never sits silently.
    let gate = gate_parse(gate_value).map_err(|e| e.to_string())?;
    let selftest = gate_parse(selftest_value).map_err(|e| e.to_string())?;
    if selftest && !(on && gate) {
        return Err(format!(
            "EXPERT_TRTLLM_REFUSED: {GATE_SELFTEST_SWITCH}=1 requires {PREFILL_SWITCH}=1 with              {GATE_SWITCH}=1 (the self-check compares the Q8/static reference chain against a              second run of the same chain at prefill width, so there is nothing to check otherwise)"
        ));
    }
    if !on {
        return Ok(false);
    }
    if !path_on {
        return Err(format!(
            "EXPERT_TRTLLM_REFUSED: {PREFILL_SWITCH}=1 requires {TRTLLM_SWITCH}=1 (the prefill arm \
             runs the same trtllm-gen chain, plan and finalize as the decode arm; without the path \
             there is nothing to extend -- {DECODE_SWITCH}=0 is allowed here because it only \
             selects the decode block's chain, which the prefill arm never reads)"
        ));
    }
    Ok(true)
}

/// Admission of [`DECODE_SWITCH`], evaluated once at startup (pure).
///
/// Refusals, by name: a value that is not 0/1. The value is validated even when
/// `IG_EXPERT_TRTLLM` is off, so a typo can never sit silently in the
/// environment of a native arm.
///
/// NO DEPENDENCY IS REFUSED. `DECODE=0` without the prefill arm (and even
/// without the path) is the native chain everywhere -- exactly what those lanes
/// run with the switch unset -- so the switch is an identity there, not a silent
/// no-op that could be mistaken for a measured arm.
pub fn decode_startup_gate(value: Option<&str>) -> std::result::Result<bool, String> {
    decode_parse(value).map_err(|e| e.to_string())
}

/// Admission of [`SEAM_BARRIER_SWITCH`], evaluated once at startup (pure).
///
/// Refusals, by name: a value that is not 0/1, validated even when the seam is
/// never reached, so a typo never sits silently in the environment.
pub fn seam_barrier_startup_gate(value: Option<&str>) -> std::result::Result<bool, String> {
    seam_barrier_parse(value).map_err(|e| e.to_string())
}


/// Admission of [`PHASE_CAP_SWITCH`], evaluated once at startup (pure).
///
/// Refusals, by name:
///   * a value that is not 0/1 -- validated even when the switch is off, so a
///     typo never sits silently next to an armed lane;
///   * the switch without `IG_EXPERT_TRTLLM=1`: it moves the plan capacity of
///     the trtllm-gen expert path, so without the path there is no plan to
///     resize, and a silent no-op would read as a measured arm.
///
/// No requirement on the prefill arm: `PHASE_CAP=1 PREFILL=0` is an identity
/// (the plan is prepared at the decode width either way and the prefill seam
/// never runs), so it is admitted instead of refused.
pub fn phase_cap_startup_gate(
    value: Option<&str>,
    path_on: bool,
) -> std::result::Result<bool, String> {
    let on = phase_cap_parse(value).map_err(|e| e.to_string())?;
    if on && !path_on {
        return Err(format!(
            "EXPERT_TRTLLM_REFUSED: {PHASE_CAP_SWITCH}=1 requires {TRTLLM_SWITCH}=1 (the switch \
             moves the plan capacity of the trtllm-gen expert path; without the path there is \
             no plan to resize, and a silent no-op would read as a measured arm)"
        ));
    }
    Ok(on)
}

/// The shape-dependent half of the prefill admission (see
/// [`prefill_startup_gate`] for the value and dependency contract, which is
/// validated once at process startup so the latch happens outside any capture).
pub fn prefill_gate(
    value: Option<&str>,
    path_on: bool,
    gate_value: Option<&str>,
    lane_prefill_rows: usize,
    top_k: i32,
    experts: i32,
) -> std::result::Result<Option<PrefillAdmission>, String> {
    if !prefill_startup_gate(value, path_on, gate_value, None)? {
        return Ok(None);
    }
    let ceiling = prefill_rows_ceiling(top_k, experts);
    let cap = PREFILL_ROWS_CAP.min(ceiling);
    let rows = lane_prefill_rows as i32;
    if rows > ceiling {
        return Err(format!(
            "EXPERT_TRTLLM_PREFILL_ROWS reason=over_launcher_ceiling rows={rows} ceiling={ceiling} \
             top_k={top_k} experts={experts} (this build admits plans up to \
             LAUNCHER_MAX_CTAS*tile_n = {} padded rows -- the launcher's TMA token extent at that CTA \
             bound -- so a wider plan would be silently clipped; lower IG_BATCH_MAX/IG_PREFILL_MOE_STEP \
             or re-derive LAUNCHER_MAX_CTAS/PREFILL_ROWS_CAP from the ceiling arithmetic)",
            LAUNCHER_MAX_CTAS * LAUNCHER_TILE_N
        ));
    }
    if rows > cap {
        return Err(format!(
            "EXPERT_TRTLLM_PREFILL_ROWS reason=over_prepared_cap rows={rows} cap={cap} \
             ceiling={ceiling} (this build prepares the {cap}-row class; raise PREFILL_ROWS_CAP -- \
             after the chain has been measured there -- instead of running a plan the prepare did \
             not size)"
        ));
    }
    let max_ctas = trtllm_max_ctas(cap, top_k, experts);
    let gate = gate_parse(gate_value).map_err(|e| e.to_string())?;
    Ok(Some(PrefillAdmission { rows_cap: cap, ceiling, max_ctas, gate }))
}

/// Where to dump operands, from the env OR from the fixed marker
/// `/tmp/ig_dump_operands` (its contents, if non-empty, name the directory;
/// otherwise `/tmp/ig_operands` is used). The marker exists because the payload's
/// per-arm `mode_env` does not reliably forward new variables -- the reason the
/// teacher-forcing switch needed the same treatment.
pub fn dump_dir() -> Option<String> {
    if let Some(v) = std::env::var(DUMP_SWITCH).ok().filter(|v| !v.trim().is_empty()) {
        return Some(v.trim().to_string());
    }
    let marker = "/tmp/ig_dump_operands";
    let p = std::path::Path::new(marker);
    if p.exists() {
        let inside = std::fs::read_to_string(marker).ok().unwrap_or_default();
        let d = inside.trim();
        return Some(if d.is_empty() { "/tmp/ig_operands".to_string() } else { d.to_string() });
    }
    None
}

/// One startup line so a lease can never be silent about the dump again.
pub fn report_dump() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let env_set = std::env::var(DUMP_SWITCH).ok().filter(|v| !v.trim().is_empty()).is_some();
        let marker = std::path::Path::new("/tmp/ig_dump_operands").exists();
        match dump_dir() {
            Some(dir) => eprintln!(
                "ds: OPERAND_DUMP armed=1 source={} dir={dir} (one layer, written once in the \
                 epilogue; nothing is copied inside the capture)",
                if env_set { "env" } else { "file" }
            ),
            None => eprintln!(
                "ds: OPERAND_DUMP armed=0 (neither {DUMP_SWITCH} nor /tmp/ig_dump_operands present)"
            ),
        }
        let _ = marker;
    });
}

/// `IG_EXPERT_TRTLLM_SNAPSHOT`, latched once.
pub fn snapshot_on() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || gate_parse(std::env::var(SNAPSHOT_SWITCH).ok().as_deref()))
}

/// `IG_EXPERT_TRTLLM_TRACE`, latched once.
pub fn trace_on() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || gate_parse(std::env::var(TRACE_SWITCH).ok().as_deref()))
}

/// `IG_EXPERT_TRTLLM_TABLE_DUMP`, latched once.
pub fn table_dump_on() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || {
        gate_parse(std::env::var(TABLE_DUMP_SWITCH).ok().as_deref())
    })
}

/// `IG_EXPERT_TRTLLM_GATE`, latched once.
pub fn gate_on() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || {
        gate_parse(std::env::var(GATE_SWITCH).ok().as_deref())
    })
}

/// `IG_EXPERT_TRTLLM_GATE_SELFTEST`, latched once (same 0/1 discipline).
pub fn gate_selftest_on() -> Res<bool> {
    static V: OnceLock<Result<bool, String>> = OnceLock::new();
    cached(&V, || {
        gate_parse(std::env::var(GATE_SELFTEST_SWITCH).ok().as_deref())
    })
}

/// Admission gate for the two switches, evaluated ONCE at startup before any
/// model or device work (pure, so the sandbox can pin every branch).
///
/// Refusals, all by name:
///   * a value that is not 0/1;
///   * the gate without the path (a gate arm that cannot run is a mis-typed
///     lease, not a measurement);
///   * the path without `DS_EXPERT_DG=1` (it replaces the masked DG chain and
///     reuses that lane's routing plan, its router weights and its finalize);
///   * the path in a binary built without `IG_TRTLLM_FP4=1` (a lease whose arm
///     silently ran the baseline is worse than a failed lease).
pub fn startup_gate(
    dg_armed: bool,
    value: Option<&str>,
    gate_value: Option<&str>,
    selfcheck_value: Option<&str>,
    built_in: bool,
) -> std::result::Result<bool, String> {
    let on = trtllm_parse(value).map_err(|e| e.to_string())?;
    let gate = gate_parse(gate_value).map_err(|e| e.to_string())?;
    // Validated even when the path is off, so a typo never sits silently.
    let _selfcheck = selfcheck_parse(selfcheck_value).map_err(|e| e.to_string())?;
    if gate && !on {
        return Err(format!(
            "EXPERT_TRTLLM_REFUSED: {GATE_SWITCH}=1 without {TRTLLM_SWITCH}=1 (the gate compares the \
             trtllm-gen path against the DG path on the same step, so the path must be armed)"
        ));
    }
    if on && !dg_armed {
        return Err(format!(
            "EXPERT_TRTLLM_REFUSED: {TRTLLM_SWITCH}=1 requires DS_EXPERT_DG=1 (the path replaces \
             the DG masked expert chain and reuses its routing plan, router weights and finalize; \
             no silent fallback)"
        ));
    }
    if on && !built_in {
        return Err(format!(
            "EXPERT_TRTLLM_REFUSED: {TRTLLM_SWITCH}=1 but this binary was built without \
             IG_TRTLLM_FP4=1 (the expert path's C ABI and cubin loader are a build-time switch; \
             rebuild with IG_TRTLLM_FP4=1 and IG_FP8_GEMM=1)"
        ));
    }
    Ok(on)
}

/// One-shot startup line for the prefill arm: what the admission proved, printed
/// once at load so a lease's rank log carries the row budget next to the
/// timing. `block_rows` is the widest prefill block the lane can hand the path.
pub fn report_prefill(a: PrefillAdmission, block_rows: usize) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "ds: EXPERT_TRTLLM_PREFILL_ARMED rows_cap={} ceiling={} max_ctas={} block_rows={} \
             launcher_max_ctas={} tile_n={} gate={} (a receive wider than one masked alignment step \
             runs the trtllm-gen FP4 chain over a table built at the capacity stride; gate=1 also \
             runs the shipped Q8/dp4a chain as the reference and reports \
             EXPERT_TRTLLM_PREFILL_GATE; the ceiling is the vendored launcher's TMA token extent \
             -- max_ctas*tile_n padded rows -- and is refused, never truncated, above it)",
            a.rows_cap,
            a.ceiling,
            a.max_ctas,
            block_rows,
            LAUNCHER_MAX_CTAS,
            LAUNCHER_TILE_N,
            if a.gate { 1 } else { 0 }
        );
    });
}

/// The one line that reports the split this process will run (pure, so the
/// whole truth table is unit-tested and the string is pinned by a test).
///
/// `path` is `IG_EXPERT_TRTLLM`, `decode` is `IG_EXPERT_TRTLLM_DECODE` and
/// `prefill` is `IG_EXPERT_TRTLLM_PREFILL` (which the startup gate refuses
/// without the path, so `path && prefill` is the only way prefill can be on).
/// A phase is named `trtllm` only when BOTH its own switch and the path are on.
pub fn phase_line(path: bool, decode: bool, prefill: bool) -> String {
    let name = |on: bool| if on { "trtllm" } else { "native" };
    format!(
        "ds: EXPERT_TRTLLM_PHASE decode={} prefill={} ({TRTLLM_SWITCH}={} {DECODE_SWITCH}={} \
         {PREFILL_SWITCH}={}; the decode block is the routed-MoE decode call and the prefill \
         block is a receive wider than one masked alignment step; native means the lane's own \
         DG/Q8 chain in that phase)",
        name(path && decode),
        name(path && prefill),
        u8::from(path),
        u8::from(decode),
        u8::from(prefill),
    )
}

/// Print [`phase_line`] once per process, at the startup gate.
pub fn report_phase(path: bool, decode: bool, prefill: bool) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| eprintln!("{}", phase_line(path, decode, prefill)));
}

/// One-shot startup line: the audit `prepare` proved, printed once per process
/// so a lease's rank log carries the weight-preparation evidence next to the
/// timing. `layers` is the number of prepared slots.
pub fn report_armed(audit: &DsAuditView, layers: usize) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        report_dump();
        // The prefill arm changes the scope line and nothing else here: the
        // audit's own numbers already describe the prepared shape, and when the
        // arm is on `rows_cap` IS the prefill capacity.
        let prefill = prefill_on().unwrap_or(false);
        let scope = if prefill {
            format!("scope=decode+prefill prefill_rows_cap={PREFILL_ROWS_CAP}")
        } else {
            "scope=decode_only".to_string()
        };
        eprintln!(
            "ds: EXPERT_TRTLLM_ARMED layers={layers} experts={} hidden={} inter={} top_k={} \
             rows_cap={} param_bytes={} manifest={} cfg_gemm1={} cfg_gemm2={} max_ctas={} \
             rows_buf={} sf_c={} {scope} (a chunk wider than one alignment step keeps the DG/Q8 \
             chain unless the prefill arm is on, in which case it runs this same chain over a \
             table built at the capacity stride; the 64..128-row decode shape is the proven \
             envelope)",
            audit.experts,
            audit.hidden,
            audit.inter,
            audit.top_k,
            audit.rows_cap,
            audit.param_bytes,
            audit.manifest_configs,
            audit.config_gemm1,
            audit.config_gemm2,
            audit.plan_max_ctas,
            audit.plan_rows_buf,
            audit.plan_sf_c_bytes
        );
        // The ABI numbers, always both: the host struct's size is a toolkit fact
        // (17472/64 under CUDA 12, 17536/128 under CUDA 13) and the cubin's
        // block is the ABI. A lease log must show why the audit passed.
        eprintln!(
            "ds: EXPERT_TRTLLM_ABI header_param_bytes={} field_span={} struct_align={} \
             cubin_param_bytes={} cubin_param_align={} checks={} failed={} \
             (host struct = sizeof(KernelParams) on this toolkit; cubin block = what the driver \
             copies; the audit requires roundUp(field_span, cubin_align) == cubin_param_bytes and \
             that the host struct covers it with tail padding only)",
            audit.header_param_bytes,
            audit.field_span_bytes,
            audit.struct_align_bytes,
            audit.param_bytes,
            audit.cubin_param_align,
            audit.checks_run,
            audit.checks_failed
        );
        eprintln!(
            "ds: EXPERT_TRTLLM_WEIGHTS gemm1_weight_fnv=0x{:016x} gemm1_sf_fnv=0x{:016x} \
             gemm2_weight_fnv=0x{:016x} gemm2_sf_fnv=0x{:016x} perm_bijection_errors={} \
             perm_reference_misses={} spot_rows={} spot_bytes={} spot_mismatches={}",
            audit.gemm1_weight_fnv,
            audit.gemm1_sf_fnv,
            audit.gemm2_weight_fnv,
            audit.gemm2_sf_fnv,
            audit.perm_bijection_errors,
            audit.perm_reference_misses,
            audit.spot_rows,
            audit.spot_bytes,
            audit.spot_mismatches
        );
        eprintln!(
            "ds: EXPERT_TRTLLM_PLAN gate={} tol_abs={} tol_rel={} max_over_fraction={} \
             (gate=1 runs the DG chain first, then this path into the library accumulator, and \
             reports the per-step difference; the step output stays the DG result)",
            if gate_on().unwrap_or(false) { 1 } else { 0 },
            GATE_TOL_ABS,
            GATE_TOL_REL,
            GATE_MAX_OVER_FRACTION
        );
    });
}

/// Host-side view of one prepared slot's audit, so [`report_armed`] does not
/// depend on the FFI type existing (it is absent when the build switch is off).
pub struct DsAuditView {
    pub experts: i32,
    pub hidden: i32,
    pub inter: i32,
    pub top_k: i32,
    pub rows_cap: i32,
    pub param_bytes: i64,
    pub header_param_bytes: i64,
    pub field_span_bytes: i64,
    pub struct_align_bytes: i64,
    pub cubin_param_align: i64,
    pub checks_run: i64,
    pub checks_failed: i64,
    pub manifest_configs: i64,
    pub config_gemm1: i64,
    pub config_gemm2: i64,
    pub plan_max_ctas: i64,
    pub plan_rows_buf: i64,
    pub plan_sf_c_bytes: i64,
    pub perm_bijection_errors: i64,
    pub perm_reference_misses: i64,
    pub spot_rows: i64,
    pub spot_bytes: i64,
    pub spot_mismatches: i64,
    pub gemm1_weight_fnv: u64,
    pub gemm1_sf_fnv: u64,
    pub gemm2_weight_fnv: u64,
    pub gemm2_sf_fnv: u64,
}

impl DsAuditView {
    /// Build the view from the library's audit for this process's shape.
    #[cfg(all(ig_fp8_gemm, ig_trtllm_fp4))]
    pub fn from_library(a: &ig_kernels::trtllm_fp4::Audit, shape: &ig_kernels::trtllm_fp4::Shape) -> Self {
        DsAuditView {
            experts: shape.experts,
            hidden: shape.hidden,
            inter: shape.inter,
            top_k: shape.top_k,
            rows_cap: shape.rows_cap,
            param_bytes: a.cubin_param_bytes,
            header_param_bytes: a.header_param_bytes,
            field_span_bytes: a.field_span_bytes,
            struct_align_bytes: a.struct_align_bytes,
            cubin_param_align: a.cubin_param_align,
            checks_run: a.checks_run,
            checks_failed: a.checks_failed,
            manifest_configs: a.manifest_configs,
            config_gemm1: a.config_gemm1,
            config_gemm2: a.config_gemm2,
            plan_max_ctas: a.plan_max_ctas,
            plan_rows_buf: a.plan_rows_buf,
            plan_sf_c_bytes: a.plan_sf_c_bytes,
            perm_bijection_errors: a.perm_bijection_errors,
            perm_reference_misses: a.perm_reference_misses,
            spot_rows: a.spot_rows,
            spot_bytes: a.spot_bytes,
            spot_mismatches: a.spot_mismatches,
            gemm1_weight_fnv: a.gemm1_weight_fnv,
            gemm1_sf_fnv: a.gemm1_sf_fnv,
            gemm2_weight_fnv: a.gemm2_weight_fnv,
            gemm2_sf_fnv: a.gemm2_sf_fnv,
        }
    }
}

/// Decode the gate's eight counters into the line a lease reads. Kept here (not
/// in the launch path) so the format is unit-tested without a device.
pub fn gate_line(step: u64, layer: usize, rows: u32, hidden: u32, c: &[i64; 8]) -> String {
    let max_abs = f32::from_bits(c[0] as u32);
    let compared = c[1].max(0) as u64;
    let over = c[3].max(0) as u64;
    let frac = if compared == 0 {
        0.0
    } else {
        over as f64 / compared as f64
    };
    let verdict = if compared == 0 {
        "EMPTY"
    } else if frac <= GATE_MAX_OVER_FRACTION {
        "PASS"
    } else {
        "FAIL"
    };
    format!(
        "ds: EXPERT_TRTLLM_GATE step={step} layer={layer} rows={rows} hidden={hidden} \
         max_abs={max_abs:.6e} compared={compared} exact={} over={over} over_fraction={frac:.6e} \
         tol_abs={GATE_TOL_ABS:.1e} tol_rel={GATE_TOL_REL:.1e} verdict={verdict}",
        c[2].max(0),
    )
}

/// The prefill gate's one line: the same population the probe reduced, the
/// relative-RMS verdict, and the decision-level top-1 companion.
///
/// Kept here (not in the launch path) so the format and the verdict arithmetic
/// are unit-tested without a device. `c` is the 64-slot probe counter array.
///
/// POPULATION: the prefill block is one forward over `rows` receive rows, but
/// only the rows the plan mapped to a LOCAL expert are compared (the library's
/// `row_live` mask), and that count can differ per layer -- so the decode
/// identity `gate_rows == gate_calls * rows` is replaced by the two facts that
/// still must hold: every compared element belongs to a compared row
/// (`compared == gate_rows * hidden`) and no layer can contribute more than
/// `rows` live rows (`gate_rows <= gate_calls * rows`, `gate_rows > 0`). The
/// top-1 population must be the very same live rows.
pub fn prefill_gate_line(rows: u32, hidden: u32, got: &str, c: &[i64]) -> String {
    let max_abs = f32::from_bits(c[0] as u32);
    let compared = c[1].max(0) as u64;
    let gate_calls = c[4].max(0) as u64;
    let gate_rows = c[23].max(0) as u64;
    let d2 = f32::from_bits((c[24] as u64 & 0xFFFF_FFFF) as u32) as f64;
    let b2 = f32::from_bits((c[25] as u64 & 0xFFFF_FFFF) as u32) as f64;
    let rel_rms = if b2 > 0.0 { (d2 / b2).sqrt() } else { f64::INFINITY };
    let top1_rows = c[39].max(0) as u64;
    let top1_match = c[38].max(0) as u64;
    let top1 = if top1_rows > 0 {
        top1_match as f64 / top1_rows as f64
    } else {
        f64::NAN
    };
    let population_ok = prefill_population_ok(rows, hidden, c);
    let verdict = if !population_ok {
        "UNTRUSTWORTHY"
    } else if rel_rms <= GATE_REL_RMS_MAX && top1 >= PREFILL_GATE_TOP1_MIN {
        "PASS"
    } else {
        "FAIL"
    };
    format!(
        "ds: EXPERT_TRTLLM_PREFILL_GATE rows={rows} hidden={hidden} layers={gate_calls} \
         live_rows={gate_rows} compared={compared} max_abs={max_abs:.6e} rel_rms={rel_rms:.6e} \
         rel_rms_max={GATE_REL_RMS_MAX:.1e} top1={top1:.6} top1_rows={top1_rows} \
         top1_min={PREFILL_GATE_TOP1_MIN:.3} population_ok={} \
         got={got} ref=q8_static verdict={verdict}",
        population_ok as i32,
    )
}

// ===========================================================================
// The prefill gate's PER-RUN reduction (host only; no device call, no kernel)
// ===========================================================================
//
// The probe line (prefill_gate_line) is ONE aggregate over every live row of
// the gated layer. That is the right shape for "does the chain agree at all",
// and the wrong shape for "which sequence disagreed": with 8 x 128 rows in one
// block a single bad sequence is 1/8 of the population and one bad row is
// 1/1024, so the aggregate can pass while a whole sequence is wrong -- the
// slot-parity collapse is exactly that failure and a measured run
// already lost a reading to the same dilution across 43 layers.
//
// The reduction below re-reads the two finalize buffers the probe just
// compared -- the Q8 reference (the step output) and the library accumulator
// (the trtllm result) -- and reduces them per run, i.e. per sequence, with the
// probe's own over-tolerance rule. It is pure host math on two slices, so it is
// pinned by unit tests here instead of by a lease.

/// One sequence's slice of the gated layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RunGate {
    /// The sequence index the run belongs to (runs[i].0).
    pub seq: u32,
    /// Rows [r0, r1) of the block.
    pub r0: u32,
    pub r1: u32,
    /// Elements compared (= rows * hidden, every row of the run).
    pub elements: u64,
    /// Elements outside tol_abs + tol_rel*|ref|, the probe's own rule.
    pub over: u64,
    pub max_abs: f64,
    /// sqrt(sum (a-b)^2 / sum b^2), the probe's rel_rms over this run alone.
    pub rel_rms: f64,
}

impl RunGate {
    pub fn verdict(&self) -> &'static str {
        if self.elements == 0 || !self.rel_rms.is_finite() {
            "EMPTY"
        } else if self.rel_rms <= GATE_REL_RMS_MAX {
            "PASS"
        } else {
            "FAIL"
        }
    }
}

/// Reduce one gated layer per run. `got` is the armed result, `want` the
/// reference, both `rows * hidden` f32 in block row order; `runs` is the
/// block's seq -> row assignment. Rows outside every run (there are none by
/// construction) and runs past the end of the buffers are skipped rather than
/// read out of bounds.
pub fn run_gate_segments(
    got: &[f32],
    want: &[f32],
    hidden: usize,
    runs: &[(u32, u32, u32)],
    tol_abs: f32,
    tol_rel: f32,
) -> Vec<RunGate> {
    let rows = if hidden == 0 {
        0
    } else {
        got.len().min(want.len()) / hidden
    };
    let mut out = Vec::with_capacity(runs.len());
    for &(seq, r0, r1) in runs {
        let (r0, r1) = (r0.min(rows as u32), r1.min(rows as u32));
        let mut seg = RunGate {
            seq,
            r0,
            r1,
            elements: 0,
            over: 0,
            max_abs: 0.0,
            rel_rms: f64::NAN,
        };
        if r1 > r0 && hidden > 0 {
            let lo = r0 as usize * hidden;
            let hi = r1 as usize * hidden;
            let mut d2 = 0.0f64;
            let mut b2 = 0.0f64;
            for i in lo..hi {
                let a = got[i];
                let b = want[i];
                let d = (a - b) as f64;
                let ad = d.abs();
                if ad > seg.max_abs {
                    seg.max_abs = ad;
                }
                d2 += d * d;
                b2 += (b as f64) * (b as f64);
                if ad != 0.0 && ad as f32 > tol_abs + tol_rel * b.abs() {
                    seg.over += 1;
                }
                seg.elements += 1;
            }
            seg.rel_rms = if b2 > 0.0 {
                (d2 / b2).sqrt()
            } else {
                f64::INFINITY
            };
        }
        out.push(seg);
    }
    out
}

/// One line per gated prefill forward: every run's own rel_rms, so a single
/// collapsed sequence cannot be diluted by the other seven. `worst_seq` and
/// `bad_runs` are the two fields a gate greps.
pub fn prefill_gate_runs_line(layer: usize, rows: u32, hidden: u32, segs: &[RunGate]) -> String {
    let worst = segs
        .iter()
        .filter(|s| s.rel_rms.is_finite())
        .fold(None::<&RunGate>, |acc, s| match acc {
            Some(w) if w.rel_rms >= s.rel_rms => Some(w),
            _ => Some(s),
        });
    let bad = segs.iter().filter(|s| s.verdict() == "FAIL").count();
    let body: Vec<String> = segs
        .iter()
        .map(|s| {
            format!(
                "seq={} rows=[{},{}) compared={} over={} max_abs={:.6e} rel_rms={:.6e} verdict={}",
                s.seq,
                s.r0,
                s.r1,
                s.elements,
                s.over,
                s.max_abs,
                s.rel_rms,
                s.verdict()
            )
        })
        .collect();
    format!(
        "ds: EXPERT_TRTLLM_PREFILL_GATE_RUN layer={layer} rows={rows} hidden={hidden} \
         segments={} bad_runs={bad} worst_seq={} worst_rel_rms={:.6e} \
         rel_rms_max={GATE_REL_RMS_MAX:.1e} population=all_rows_of_each_run \
         got=armed_finalize ref=q8_static [{}] (per-run companion of \
         EXPERT_TRTLLM_PREFILL_GATE: the aggregate can pass while one sequence is \
         wrong, and a single swapped sequence is exactly the failure this line \
         exists to catch)",
        segs.len(),
        worst.map(|s| s.seq).unwrap_or(u32::MAX),
        worst.map(|s| s.rel_rms).unwrap_or(f64::NAN),
        body.join("; ")
    )
}

/// The prefill gate's population identity, shared by its line and by the
/// epilogue that decides whether the line may be read at all.
///
/// Scope: with IG_EXPERT_TRTLLM_PREFILL=1 the gate is armed on ONE layer -- the
/// first ROUTED layer of the forward (the reference is refreshed per call, so one
/// layer is the unit that can actually be compared) -- and one gated call
/// therefore covers the whole forward. The
/// receive width is uniform inside that call, but the number of rows whose
/// experts are LOCAL to this rank is not: in a measured run the
/// prefill block's LAST layer mapped 554 of its 1024 rows to a local expert
/// (SELFCHECK step=0 plan_rows_in=1024 plan_live_rows=554), and layer 0's own
/// count is the same kind of partial subset. The decode identity
/// gate_rows == gate_calls * rows therefore cannot hold here (it would read a
/// partial row set as an unknown population); the four facts that must hold
/// instead are:
///   - every compared element belongs to a compared row: compared == gate_rows * hidden
///   - something was compared:                            gate_rows > 0
///   - no call contributes more than its receive width:    gate_rows <= gate_calls * rows
///   - the top-1 reduction saw the same rows:              top1_rows == gate_rows
pub fn prefill_population_ok(rows: u32, hidden: u32, c: &[i64]) -> bool {
    let compared = c[1].max(0) as u64;
    let gate_calls = c[4].max(0) as u64;
    let gate_rows = c[23].max(0) as u64;
    let top1_rows = c[39].max(0) as u64;
    let row_span = (gate_calls * rows as u64).max(1);
    compared == gate_rows * hidden as u64
        && gate_rows > 0
        && gate_rows <= row_span
        && top1_rows == gate_rows
}

/// The plan-side shape one probed call reports (lib::plan_read's 12 int64
/// slots). Only the slots the self-check reads are carried here, so the verdict
/// below is a pure function of a plan and a launch -- unit-testable with no
/// device, which is what the empty-plan rule needs.
// The plan verdict is host-side only and the armed build is its only caller:
// without the trtllm chain nothing constructs it. The unit tests still exercise
// it in every build, so the allow is scoped to the builds where the launch path
// is compiled out (the dsv4.rs precedent: cfg_attr(not(ig_fp8_gemm), allow)).
#[cfg_attr(not(all(ig_fp8_gemm, ig_trtllm_fp4)), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) struct PlanShape {
    /// plan[0]: routed (receive row, slot) pairs of THIS call.
    pub pairs: i64,
    /// plan[6]: source rows the plan kernel could not map (fatal when non-zero).
    pub out_of_range: i64,
    /// plan[7]: the rows the plan was built for (must equal the launch's).
    pub rows_in: i64,
    /// plan[8]: receive rows that got at least one routed slot. ZERO IS LEGAL
    /// and means every row of this block is padding for this rank.
    pub live_rows: i64,
    /// The rows this process launched with.
    pub launch_rows: u32,
    /// top_k: the most pairs one live row can route.
    pub top_k: i64,
}

/// The self-check's plan verdict: the reason text, whether it is a fault, and
/// whether this call was the legal all-padding receive.
#[cfg_attr(not(all(ig_fp8_gemm, ig_trtllm_fp4)), allow(dead_code))]
pub(crate) struct PlanVerdict {
    /// Empty on a PASS; the reason text of the SELFCHECK line otherwise.
    pub why: String,
    pub fault: bool,
    pub empty_plan: bool,
}

#[cfg_attr(not(all(ig_fp8_gemm, ig_trtllm_fp4)), allow(dead_code))]
const NONFINITE_CHANNELS: [&str; 4] = [
    "act_nonfinite",
    "c1_nonfinite",
    "c2_nonfinite",
    "accum_nonfinite",
];

/// The self-check's plan rules, factored out of the epilogue so each one is
/// pinned by a unit test instead of by a lease.
///
/// EMPTY PLAN IS LEGAL: on an 8-way expert-parallel receive the router can hand
/// this rank nothing for every row of the block, and the plan kernel then
/// reports pairs=0, live_rows=0, ctas=0 and padded=0. Leases
/// one measured run (step 99, rank 7) and another (step 36,
/// rank 7) both read exactly that; the pre-round-3 predicate required
/// live_rows > 0, so this legal shape became EXPERT_TRTLLM_SELFCHECK_FAIL, the
/// rank exited, the other seven blocked in DeepEP for about 100 s and the
/// process died at the next stream sync with cudaError 719.
///
/// Everything that WAS a fault still is one: non-finite anywhere on the path, a
/// non-zero out-of-range count, a plan/launch row mismatch, a zero GEMM2 output
/// next to a non-empty plan, and pairs that no set of live rows can explain.
#[cfg_attr(not(all(ig_fp8_gemm, ig_trtllm_fp4)), allow(dead_code))]
pub(crate) fn plan_verdict(
    plan: &PlanShape,
    nonfinite: [i64; 4],
    c2_maxabs_bits: i64,
) -> PlanVerdict {
    // A live row is one with AT LEAST ONE routed slot, not one that routes all
    // top_k slots: the DG lane only routes the slots whose source row exists, so
    // the old lower bound (pairs >= live_rows*top_k - dedup) was a false
    // identity -- one measured run read pairs=37 against
    // live_rows=33 with top_k=6, which is perfectly legal. The sound bounds are:
    // every live row routes at least one pair, and no row can route more than
    // top_k. With NO live row the only consistent pair count is zero.
    let pairs_ok = if plan.live_rows == 0 {
        plan.pairs == 0
    } else {
        plan.pairs >= plan.live_rows && plan.pairs <= plan.live_rows.saturating_mul(plan.top_k)
    };
    let empty_plan = plan.live_rows == 0 && plan.pairs == 0;
    // The plan and the launch must agree on the row count: the GEMMs and the
    // probe use the launch's rows, the plan kernel records its own in plan[7].
    let rows_agree = plan.rows_in == plan.launch_rows as i64;
    let empty = plan.pairs > 0 && c2_maxabs_bits == 0;
    let total_nonfinite: i64 = nonfinite.iter().sum();
    let mut why = String::new();
    if total_nonfinite != 0 {
        why.push_str(&format!("nonfinite={total_nonfinite} "));
        for (slot, name) in NONFINITE_CHANNELS.iter().enumerate() {
            if nonfinite[slot] != 0 {
                why.push_str(name);
                why.push(' ');
            }
        }
    }
    if empty {
        why.push_str("c2_maxabs==0_with_real_rows ");
    }
    if plan.out_of_range != 0 {
        why.push_str(&format!("out_of_range={} ", plan.out_of_range));
    }
    if !rows_agree {
        why.push_str(&format!(
            "plan_rows_in={}_launch_rows={} ",
            plan.rows_in, plan.launch_rows
        ));
    }
    if !pairs_ok {
        why.push_str(&format!(
            "plan_pairs={}_live_rows={}_k={} ",
            plan.pairs, plan.live_rows, plan.top_k
        ));
    }
    PlanVerdict {
        fault: !why.is_empty(),
        why,
        empty_plan,
    }
}

// ===========================================================================
// The prefill gate's own latch (host-only state; see run_layer / step_end)
// ===========================================================================
//
// The prefill gate is armed on ONE layer -- the FIRST ROUTED layer of the forward
// (real/dsv4.rs: gate_on() && moe_trtllm::prefill_gate_arms_on(layer); it used to
// be "layer == 0", which cannot arm on this model because its leading layers are
// dense and never enter the prefill branch) -- while every other layer of the
// same block runs the very same chain un-gated,
// and the step epilogue runs after the block's LAST layer. A flag overwritten by
// every call is therefore already false when the line is due -- which is exactly
// what happened in a measured run: PREFILL=1 GATE=1 gated layer 0
// (log line EXPERT_TRTLLM_PREFILL_LAYER ... gate=1), layers 1..42 cleared
// GATE_LAST, and EXPERT_TRTLLM_PREFILL_GATE was never printed at all, so the
// round-2 rel_rms was read as "unmeasured" rather than as "the latch is wrong".
//
// The prefill gate keeps its own state instead: SET by a gated call, cleared
// only when a new forward starts, i.e. by the same "a layer index that does not
// advance marks a new forward" rule run_layer already applies to the probe
// reset (a graph replay reproduces that sequence, so a captured region carries
// it). The decode gate keeps GATE_LAST and is not re-scoped by this.
//
// Host-only atomic stores: no device call, so a captured forward body may
// execute them (the same argument GATE_LAST's store already relies on).
static PREFILL_GATE_ARMED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// The layer the prefill gate armed on last (see `prefill_gate_arms_on`).
static PREFILL_GATE_LAYER: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);

/// Pure arming policy of the prefill gate: the gate arms on the FIRST ROUTED
/// layer of a forward, i.e. the first layer that reaches the prefill branch
/// since the layer index last failed to advance. `prev` is the previous arming
/// candidate's layer (u32::MAX = none yet).
///
/// Why not layer 0: this lane's leading layers are DENSE (they never enter the
/// prefill branch -- the same fact the decode snapshot arm prints as SNAP_SKIP
/// on its first armed layer, and the probe-reset comment in `run_layer` records
/// it as "dense layers come first"). The old `gate_on() && layer == 0` predicate
/// therefore could not arm on any layer of this model: with PREFILL=1 GATE=1 the
/// gate ran nowhere and printed nothing, which is the instrumentation defect the
/// slot-parity analysis names (not a numeric defect).
pub fn first_routed_layer(prev: u32, layer: u32) -> bool {
    layer <= prev
}

/// Book this prefill-branch entry and report whether the gate arms on it: true
/// exactly once per forward (per block), on the first routed layer. The same
/// "a layer index that does not advance starts a new forward" rule
/// [`note_prefill_gate_call`] clears its own latch with, so a replayed capture
/// reproduces the sequence. Host-only atomic store, no device call.
pub fn prefill_gate_arms_on(layer: u32) -> bool {
    let prev = PREFILL_GATE_LAYER.swap(layer, std::sync::atomic::Ordering::Relaxed);
    first_routed_layer(prev, layer)
}

/// Drop the arming latch (tests, an explicit re-arm).
pub fn forget_prefill_gate_layer() {
    PREFILL_GATE_LAYER.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
}

static PREFILL_GATE_PREV: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);
static PREFILL_GATE_ROWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static PREFILL_GATE_HIDDEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Book one probed call. gated is probe.gate && probe.prefill_gate, i.e. true
/// only on the layer the prefill gate is armed on.
pub fn note_prefill_gate_call(slot: u32, rows: u32, hidden: u32, gated: bool) {
    let prev = PREFILL_GATE_PREV.swap(slot, std::sync::atomic::Ordering::Relaxed);
    if slot <= prev {
        // A layer index that does not advance starts a new forward.
        PREFILL_GATE_ARMED.store(false, std::sync::atomic::Ordering::Release);
    }
    if gated {
        PREFILL_GATE_ROWS.store(rows, std::sync::atomic::Ordering::Relaxed);
        PREFILL_GATE_HIDDEN.store(hidden, std::sync::atomic::Ordering::Relaxed);
        PREFILL_GATE_ARMED.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Whether this forward made a gated prefill call, i.e. whether the epilogue
/// owes an EXPERT_TRTLLM_PREFILL_GATE line.
pub fn prefill_gate_armed() -> bool {
    PREFILL_GATE_ARMED.load(std::sync::atomic::Ordering::Acquire)
}

/// The (rows, hidden) of that gated call. Meaningful only while armed.
pub fn prefill_gate_shape() -> (u32, u32) {
    (
        PREFILL_GATE_ROWS.load(std::sync::atomic::Ordering::Relaxed),
        PREFILL_GATE_HIDDEN.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Drop the latch together with the forward boundary (explicit re-arm; tests).
pub fn forget_prefill_gate() {
    PREFILL_GATE_ARMED.store(false, std::sync::atomic::Ordering::Relaxed);
    PREFILL_GATE_PREV.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
    forget_prefill_gate_layer();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_accepts_only_the_documented_values() {
        assert_eq!(trtllm_parse(None).unwrap(), false);
        assert_eq!(trtllm_parse(Some("")).unwrap(), false);
        assert_eq!(trtllm_parse(Some("0")).unwrap(), false);
        assert_eq!(trtllm_parse(Some("1")).unwrap(), true);
        assert_eq!(trtllm_parse(Some(" 1 ")).unwrap(), true);
        for bad in ["2", "-1", "01", "1.0", "true", "on", "yes", "armed", "1x", "x1"] {
            let err = trtllm_parse(Some(bad)).expect_err(bad);
            assert!(
                err.to_string().starts_with("EXPERT_TRTLLM_REFUSED"),
                "{bad}: {err}"
            );
        }
    }

    #[test]
    fn gate_switch_has_the_same_contract() {
        assert_eq!(gate_parse(None).unwrap(), false);
        assert_eq!(gate_parse(Some("0")).unwrap(), false);
        assert_eq!(gate_parse(Some("1")).unwrap(), true);
        for bad in ["2", "true", "on", "1.0"] {
            let err = gate_parse(Some(bad)).expect_err(bad);
            assert!(err.to_string().starts_with("EXPERT_TRTLLM_REFUSED"));
        }
    }

    #[test]
    fn the_decode_switch_is_default_on_and_strict() {
        // Default ON: unset and the empty string are today's lane, so an arm
        // that never heard of the switch keeps its bytes.
        assert!(decode_parse(None).unwrap());
        assert!(decode_parse(Some("")).unwrap());
        assert!(decode_parse(Some("1")).unwrap());
        assert!(!decode_parse(Some("0")).unwrap());
        for bad in ["2", "true", "false", "on", "1.0"] {
            let e = decode_parse(Some(bad)).expect_err(bad);
            assert!(
                e.to_string().starts_with("EXPERT_TRTLLM_REFUSED"),
                "{bad}: {e}"
            );
            assert!(e.to_string().contains(DECODE_SWITCH), "{bad}: {e}");
        }
        // NO DEPENDENCY: DECODE=0 without the path (and without the prefill
        // arm) is the native chain everywhere, so it is admitted, not refused.
        assert!(!decode_startup_gate(Some("0")).unwrap());
        assert!(decode_startup_gate(None).unwrap());
        assert!(decode_startup_gate(Some("yes")).is_err());
    }

    #[test]
    fn the_seam_barrier_switch_is_default_off_and_strict() {
        assert!(!seam_barrier_parse(None).unwrap());
        assert!(!seam_barrier_parse(Some("")).unwrap());
        assert!(!seam_barrier_parse(Some("0")).unwrap());
        assert!(seam_barrier_parse(Some("1")).unwrap());
        for bad in ["2", "true", "on"] {
            let e = seam_barrier_parse(Some(bad)).expect_err(bad);
            assert!(e.to_string().contains(SEAM_BARRIER_SWITCH), "{bad}: {e}");
        }
        assert!(seam_barrier_startup_gate(Some("1")).unwrap());
        assert!(seam_barrier_startup_gate(Some("yes")).is_err());
    }

    #[test]
    fn the_phase_line_names_both_phases_for_every_combination() {
        // (path, decode, prefill) -> the two names the line must carry. The path
        // is what arms the chain, so a phase can only be trtllm with it on.
        let cases = [
            (false, true, false, "decode=native prefill=native"),
            (false, false, false, "decode=native prefill=native"),
            (true, true, false, "decode=trtllm prefill=native"),
            (true, false, true, "decode=native prefill=trtllm"),
            (true, true, true, "decode=trtllm prefill=trtllm"),
        ];
        for (path, decode, prefill, want) in cases {
            let line = phase_line(path, decode, prefill);
            assert!(line.starts_with(PHASE_LINE), "{line}");
            assert!(line.contains(want), "{line}");
            assert!(line.contains(DECODE_SWITCH), "{line}");
            assert!(line.contains(PREFILL_SWITCH), "{line}");
            assert!(
                line.contains(&format!("{DECODE_SWITCH}={}", u8::from(decode))),
                "{line}"
            );
        }
    }


    #[test]
    fn gate_line_reports_a_pass_and_a_fail() {
        let mut c = [0i64; 8];
        c[0] = (1.5e-3f32).to_bits() as i64;
        c[1] = 1_000_000;
        c[2] = 999_000;
        c[3] = 10;
        let line = gate_line(7, 3, 48, 4096, &c);
        assert!(line.contains("verdict=PASS"), "{line}");
        assert!(line.contains("over_fraction=1.000000e-5"), "{line}");
        c[3] = 5_000;
        let line = gate_line(8, 3, 48, 4096, &c);
        assert!(line.contains("verdict=FAIL"), "{line}");
        let empty = gate_line(9, 0, 0, 4096, &[0i64; 8]);
        assert!(empty.contains("verdict=EMPTY"), "{empty}");
    }

    #[test]
    fn startup_gate_refuses_every_missing_dependency_by_name() {
        // off stays off, whatever the other arguments are
        assert_eq!(startup_gate(false, None, None, None, false).unwrap(), false);
        assert_eq!(startup_gate(true, Some("0"), None, None, true).unwrap(), false);
        // armed and complete (the self-check defaults on ::value None)
        assert_eq!(startup_gate(true, Some("1"), None, None, true).unwrap(), true);
        // a bad value is the parse refusal, not a silent false
        let e = startup_gate(true, Some("on"), None, None, true).unwrap_err();
        assert!(e.starts_with("EXPERT_TRTLLM_REFUSED"), "{e}");
        // a bad self-check value is refused too, even with the path off
        let e = startup_gate(false, None, None, Some("2"), true).unwrap_err();
        assert!(e.contains("IG_EXPERT_TRTLLM_SELFCHECK"), "{e}");
        // the gate without the path
        let e = startup_gate(true, None, Some("1"), None, true).unwrap_err();
        assert!(e.contains("without IG_EXPERT_TRTLLM=1"), "{e}");
        // the path without the masked DG lane
        let e = startup_gate(false, Some("1"), None, None, true).unwrap_err();
        assert!(e.contains("requires DS_EXPERT_DG=1"), "{e}");
        // the path in a binary that never compiled it
        let e = startup_gate(true, Some("1"), None, None, false).unwrap_err();
        assert!(e.contains("built without IG_TRTLLM_FP4=1"), "{e}");
        // the gate NO LONGER needs an eager step: the probe reads at the step
        // end, outside the capture (the previous version refused here, which is
        // exactly what a measured run hit).
        assert_eq!(
            startup_gate(true, Some("1"), Some("1"), None, true).unwrap(),
            true
        );
    }

    #[test]
    fn selfcheck_defaults_on_and_accepts_only_zero_or_one() {
        assert_eq!(selfcheck_parse(None).unwrap(), true);
        assert_eq!(selfcheck_parse(Some("")).unwrap(), true);
        assert_eq!(selfcheck_parse(Some("1")).unwrap(), true);
        assert_eq!(selfcheck_parse(Some("0")).unwrap(), false);
        for bad in ["2", "true", "on", "off", "1.0"] {
            let e = selfcheck_parse(Some(bad)).expect_err(bad);
            assert!(
                e.to_string().contains("IG_EXPERT_TRTLLM_SELFCHECK"),
                "{bad}: {e}"
            );
        }
    }

    #[test]
    fn tolerances_are_the_documented_pair() {
        // The gate's pass line is a published number: a silent edit here is a
        // silent loosening of the arm's acceptance, so pin it.
        assert_eq!(GATE_TOL_ABS, 1.0e-3);
        assert_eq!(GATE_TOL_REL, 4.0e-3);
        assert_eq!(GATE_MAX_OVER_FRACTION, 1.0e-3);
        // The criterion is relative RMS, because the two paths quantise their
        // activations differently by design (per-expert tile scale vs per-32
        // block), so no per-element band follows from the dtypes. 2e-2 is the
        // band one binade of E8M0 scale on a 32-block can produce on the layer
        // output; the per-element pair above is printed as evidence only.
        assert_eq!(GATE_REL_RMS_MAX, 2.0e-2);
    }


    #[test]
    fn prefill_switch_is_off_by_default_and_refuses_everything_else() {
        // The task's contract: unset / empty / "0" / "false" is OFF, "1" is ON,
        // anything else is a named refusal (no clamping, no "true"/"on"/"yes").
        for off in [None, Some(""), Some("0"), Some("false"), Some(" 0 "), Some("false ")] {
            assert_eq!(prefill_parse(off).unwrap(), false, "{off:?} must be off");
        }
        for on in [Some("1"), Some(" 1 ")] {
            assert_eq!(prefill_parse(on).unwrap(), true, "{on:?} must be on");
        }
        for bad in ["2", "-1", "01", "1.0", "true", "on", "yes", "FALSE", "False", "0x0"] {
            let e = prefill_parse(Some(bad)).expect_err(bad);
            assert!(
                e.to_string().starts_with("EXPERT_TRTLLM_REFUSED"),
                "{bad}: {e}"
            );
            assert!(e.to_string().contains(PREFILL_SWITCH), "{bad}: {e}");
        }
    }

    #[test]
    fn ep_graph_opt_in_is_default_off_and_strict() {
        // Unset / empty / 0 is the pre-opt-in lane and must stay false.
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(ep_graph_ok_parse(off).unwrap(), false, "{off:?} must be off");
        }
        for on in [Some("1"), Some(" 1 ")] {
            assert_eq!(ep_graph_ok_parse(on).unwrap(), true, "{on:?} must be on");
        }
        // A typo is a named refusal, never a silent off.
        for bad in ["2", "-1", "01", "1.0", "true", "on", "yes", "FALSE"] {
            let e = ep_graph_ok_parse(Some(bad)).expect_err(bad);
            let text = e.to_string();
            assert!(
                text.starts_with("EXPERT_TRTLLM_GRAPH_OK_REFUSED"),
                "{bad}: {e}"
            );
            assert!(text.contains(EP_GRAPH_OK_SWITCH), "{bad}: {e}");
        }
    }

    #[test]
    fn ep_graph_guard_without_the_opt_in_is_the_old_guard() {
        // Explicit 1 + either trtllm arm: the historical named refusal, and
        // IG_PREFILL_CUDA_GRAPH changes nothing at all on this lane.
        for (decode, prefill, prefill_graph) in [
            (true, false, false),
            (false, true, false),
            (true, true, false),
            (true, true, true),
            (false, true, true),
        ] {
            assert_eq!(
                ep_graph_policy(Some("1"), decode, prefill, prefill_graph, false, false),
                EpGraphPolicy::RefuseTrtllm,
                "decode={decode} prefill={prefill} prefill_graph={prefill_graph}"
            );
        }
        // Explicit 1 + no trtllm: graph on (the old branch 3), prefill graph on
        // or off.
        for prefill_graph in [false, true] {
            assert_eq!(
                ep_graph_policy(Some("1"), false, false, prefill_graph, false, false),
                EpGraphPolicy::Graph
            );
        }
        // Unset + verified lane + armed: the historical forced eager.
        for (decode, prefill, prefill_graph) in [
            (true, false, false),
            (false, true, false),
            (true, true, false),
            (true, true, true),
            (false, true, true),
        ] {
            assert_eq!(
                ep_graph_policy(None, decode, prefill, prefill_graph, false, true),
                EpGraphPolicy::EagerForcedTrtllm,
                "decode={decode} prefill={prefill} prefill_graph={prefill_graph}"
            );
        }
        // Unset + verified lane + no trtllm: graph on.
        assert_eq!(
            ep_graph_policy(None, false, false, false, false, true),
            EpGraphPolicy::Graph
        );
        // Unset + incomplete lane: quiet eager, no notice.
        assert_eq!(
            ep_graph_policy(None, true, false, false, false, false),
            EpGraphPolicy::Eager
        );
        // Explicit 0 stays quiet eager whatever the rest says.
        assert_eq!(
            ep_graph_policy(Some("0"), true, true, true, true, true),
            EpGraphPolicy::Eager
        );
    }

    #[test]
    fn ep_graph_opt_in_allows_the_decode_pair_without_prefill() {
        // Explicit graph request: the decode trtllm pair may capture whether or
        // not the prefill graph lane is armed (the prefill block itself is not).
        for prefill_graph in [false, true] {
            assert_eq!(
                ep_graph_policy(Some("1"), true, false, prefill_graph, true, false),
                EpGraphPolicy::GraphTrtllm
            );
            // Unset keeps the default-on logic: the verified lane now captures.
            assert_eq!(
                ep_graph_policy(None, true, false, prefill_graph, true, true),
                EpGraphPolicy::GraphTrtllm
            );
        }
        // The provenance line names the armed scope, the switch and the residual
        // risk, so a captures>0 log can never be read as "the opt-in was off"
        // and the decode-only scope can never be mistaken for the prefill one.
        assert!(EP_GRAPH_TRTLLM_OK_LINE.contains("scope=decode_only"));
        assert!(!EP_GRAPH_TRTLLM_OK_LINE.contains("trtllm_prefill=1"));
        assert!(EP_GRAPH_TRTLLM_OK_LINE.contains(EP_GRAPH_OK_SWITCH));
        assert!(EP_GRAPH_TRTLLM_OK_LINE.contains("residual risk"));
    }

    #[test]
    fn ep_graph_opt_in_allows_the_decode_step_with_trtllm_prefill_armed() {
        // The prefill BLOCK is armed but its graph lane is off/unset: only the
        // decode step is captured, so the pair is allowed and the prefill block
        // stays eager.
        assert_eq!(
            ep_graph_policy(Some("1"), true, true, false, true, false),
            EpGraphPolicy::GraphTrtllmPrefill
        );
        assert_eq!(
            ep_graph_policy(None, true, true, false, true, true),
            EpGraphPolicy::GraphTrtllmPrefill
        );
        // A verified lane is still required on the unset branch, as before.
        assert_eq!(
            ep_graph_policy(None, true, true, false, true, false),
            EpGraphPolicy::Eager
        );
        // The loud line names both scopes and the eager prefill block.
        assert!(EP_GRAPH_TRTLLM_OK_PREFILL_LINE.contains("scope=decode_only trtllm_prefill=1"));
        assert!(EP_GRAPH_TRTLLM_OK_PREFILL_LINE.contains(EP_GRAPH_OK_SWITCH));
        assert!(EP_GRAPH_TRTLLM_OK_PREFILL_LINE.contains("prefill block stays eager"));
        assert!(EP_GRAPH_TRTLLM_OK_PREFILL_LINE.contains("residual risk"));
    }

    #[test]
    fn ep_graph_opt_in_refuses_only_when_the_prefill_graph_is_armed() {
        // Explicit graph request + armed prefill + armed prefill graph: the
        // named refusal, not capture.
        assert_eq!(
            ep_graph_policy(Some("1"), true, true, true, true, false),
            EpGraphPolicy::RefusePrefill
        );
        // Default-on lane + the same pair: the same name, as a loud eager
        // fallback (the prefill plan is the uncapturable part).
        assert_eq!(
            ep_graph_policy(None, true, true, true, true, true),
            EpGraphPolicy::EagerPrefillRefused
        );
        // Unverified lane: quiet eager, no notice.
        assert_eq!(
            ep_graph_policy(None, true, true, true, true, false),
            EpGraphPolicy::Eager
        );
        assert!(EP_GRAPH_PREFILL_REFUSAL.starts_with("EXPERT_TRTLLM_GRAPH_PREFILL_REFUSED"));
        assert!(EP_GRAPH_PREFILL_REFUSAL.contains("prefill plan is the uncapturable part"));
        assert!(EP_GRAPH_PREFILL_REFUSAL.contains("IG_PREFILL_CUDA_GRAPH=1"));
        assert!(EP_GRAPH_PREFILL_EAGER.contains("EXPERT_TRTLLM_GRAPH_PREFILL_REFUSED"));
        assert!(EP_GRAPH_PREFILL_EAGER.contains("prefill plan is the uncapturable part"));
        assert!(EP_GRAPH_PREFILL_EAGER.contains("IG_PREFILL_CUDA_GRAPH=1"));
    }

    #[test]
    fn ep_graph_opt_in_with_trtllm_off_is_a_no_op() {
        // No trtllm arm: the opt-in changes neither the explicit branch nor the
        // default-on branch, whatever the prefill graph switch says, and it
        // never prints the loud provenance line.
        for prefill_graph in [false, true] {
            assert_eq!(
                ep_graph_policy(Some("1"), false, false, prefill_graph, true, false),
                EpGraphPolicy::Graph
            );
            assert_eq!(
                ep_graph_policy(None, false, false, prefill_graph, true, true),
                EpGraphPolicy::Graph
            );
        }
        assert_eq!(
            ep_graph_policy(None, false, false, true, true, false),
            EpGraphPolicy::Eager
        );
        assert_eq!(
            ep_graph_policy(Some("0"), false, false, true, true, true),
            EpGraphPolicy::Eager
        );
    }

    #[test]
    fn ep_graph_marker_strings_are_the_contract() {
        // A lease reads these markers, not the branch that produced them: a
        // silent rename is a silent audit failure, so pin the exact text. The
        // scope names are the part a lease log uses to tell the two opt-in
        // scopes apart (decode_only vs decode_only + trtllm_prefill=1).
        assert_eq!(
            EP_GRAPH_FORCED_EAGER,
            "ds: EXPERT_TRTLLM_GRAPH_FORCED_EAGER (the trtllm plan is not graph-capturable; the EP graph stays off for this arm)"
        );
        assert_eq!(
            EP_GRAPH_TRTLLM_REFUSAL,
            "EXPERT_TRTLLM_GRAPH_REFUSED: IG_EP_CUDA_GRAPH=1 is unsatisfiable with IG_EXPERT_TRTLLM=1 (the trtllm plan is built and read on the device every step and is not graph-capturable; replaying it faults with cudaError 719). Drop IG_EP_CUDA_GRAPH (the lane then runs eager) or unset the trtllm switch"
        );
        assert_eq!(
            EP_GRAPH_TRTLLM_OK_LINE,
            "ds: EXPERT_TRTLLM_GRAPH_TRTLLM_OK scope=decode_only (IG_EP_GRAPH_TRTLLM_OK=1: the decode EP graph is captured with the trtllm expert chain armed; residual risk: the per-step plan read and the 719 history are assumed capture-legal -- watch captures>0, illegal=0 and the first steps' logits)"
        );
        assert_eq!(
            EP_GRAPH_TRTLLM_OK_PREFILL_LINE,
            "ds: EXPERT_TRTLLM_GRAPH_TRTLLM_OK scope=decode_only trtllm_prefill=1 (IG_EP_GRAPH_TRTLLM_OK=1: the decode EP graph is captured with the trtllm expert chain armed while the prefill block stays eager; residual risk: the per-step plan read and the 719 history are assumed capture-legal -- watch captures>0, illegal=0 and the first steps' logits)"
        );
        assert_eq!(
            EP_GRAPH_PREFILL_EAGER,
            "ds: EXPERT_TRTLLM_GRAPH_PREFILL_REFUSED (IG_EP_GRAPH_TRTLLM_OK=1 with IG_EXPERT_TRTLLM_PREFILL=1 and IG_PREFILL_CUDA_GRAPH=1: the prefill plan is the uncapturable part, so the EP graph stays off and the prefill block runs eager; drop IG_PREFILL_CUDA_GRAPH to capture the decode step)"
        );
        assert_eq!(
            EP_GRAPH_PREFILL_REFUSAL,
            "EXPERT_TRTLLM_GRAPH_PREFILL_REFUSED: IG_EP_CUDA_GRAPH=1 is unsatisfiable with IG_EXPERT_TRTLLM_PREFILL=1 and IG_PREFILL_CUDA_GRAPH=1 even with IG_EP_GRAPH_TRTLLM_OK=1 (the prefill plan is the uncapturable part; the decode plan is the only part the opt-in legalises, and prefill must stay eager). Drop IG_PREFILL_CUDA_GRAPH or IG_EXPERT_TRTLLM_PREFILL"
        );
        assert_eq!(
            ep_graph_ok_parse(Some("true")).unwrap_err().to_string(),
            "EXPERT_TRTLLM_GRAPH_OK_REFUSED: IG_EP_GRAPH_TRTLLM_OK=true is not one of 0/1 (unset, the empty string and \"0\" are the default-off lane; 1 allows the decode EP graph to be captured with IG_EXPERT_TRTLLM=1, and with IG_EXPERT_TRTLLM_PREFILL=1 too as long as IG_PREFILL_CUDA_GRAPH is not 1, the prefill block always staying eager; no clamping, no silent fallback)"
        );
    }

    #[test]
    fn the_prefill_ceiling_is_the_launchers_tma_extent() {
        // Production shape: 32 local experts (EP8), top_k 6, tile_n 8. Pinned
        // against the vendored launcher by
        // ig-kernels/tests/trtllm_fp4_abi.rs::the_cta_and_tma_row_budget_...;
        // here the arithmetic the engine admits on is pinned, and it is
        // RE-DERIVED from the two constants instead of restating their product:
        // the ceiling is the largest rows_cap with max_ctas <= a CTA bound, so
        // the same search must give the production ceiling at LAUNCHER_MAX_CTAS
        // and the one-row-short ceiling at LAUNCHER_MAX_CTAS - 1.
        let (k, e) = (6i32, 32i32);
        let ceiling_for = |bound: i32| {
            let (mut lo, mut hi) = (1i32, 1i32 << 20);
            while lo < hi {
                let mid = lo + (hi - lo + 1) / 2;
                if trtllm_max_ctas(mid, k, e) <= bound {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            lo
        };
        // The bound itself: 6172 = 32 + (6*8192 - 32) / 8 (integer division),
        // and 8191 -- one row less -- maps to 6171, so a bound of LAUNCHER_MAX_CTAS - 1
        // caps the ceiling at 8191 and cannot carry the 8192-row merged cell.
        assert_eq!(LAUNCHER_MAX_CTAS, 6172);
        assert_eq!(LAUNCHER_TILE_N, 8);
        assert_eq!(trtllm_max_ctas(8191, k, e), 6171);
        assert_eq!(trtllm_max_ctas(8192, k, e), LAUNCHER_MAX_CTAS);
        assert_eq!(ceiling_for(LAUNCHER_MAX_CTAS - 1), 8191);
        assert_eq!(ceiling_for(LAUNCHER_MAX_CTAS), 8193);
        assert_eq!(prefill_rows_ceiling(k, e), 8193);
        // The ceiling's own rows_buf IS the extent (6172 * 8 = 49376 padded
        // rows) and one row past it overflows the CTA bound.
        assert_eq!(
            trtllm_max_ctas(8193, k, e) * LAUNCHER_TILE_N,
            LAUNCHER_MAX_CTAS * LAUNCHER_TILE_N
        );
        assert!(trtllm_max_ctas(8194, k, e) > LAUNCHER_MAX_CTAS);
        // The capacity this build prepares is inside the ceiling -- the point of
        // the raise -- and the merged 1024-row block (8 x 128, the shipped cell)
        // is still the 796-CTA / 6368-row case with 7.75x headroom. The
        // prototype's own shape (48 rows -> 64 CTAs, 8 rows -> 34) is unchanged.
        assert_eq!(PREFILL_ROWS_CAP, 8192);
        assert!(PREFILL_ROWS_CAP <= prefill_rows_ceiling(k, e));
        assert_eq!(trtllm_max_ctas(1024, k, e), 796);
        assert_eq!(trtllm_max_ctas(1024, k, e) * LAUNCHER_TILE_N, 6368);
        assert_eq!(trtllm_max_ctas(48, k, e), 64);
        assert_eq!(trtllm_max_ctas(8, k, e), 34);
        // degenerate inputs are a zero, never a panic
        assert_eq!(trtllm_max_ctas(0, k, e), 0);
        assert_eq!(trtllm_max_ctas(1024, 0, e), 0);
        assert_eq!(trtllm_max_ctas(1024, k, 0), 0);
    }

    #[test]
    fn prepare_rows_cap_is_the_decode_shape_off_and_the_prefill_class_on() {
        let (k, e) = (6i32, 32i32);
        // OFF: the masked capacity, i.e. the shipped decode shape, whatever the
        // ceiling would allow.
        for align in [16, 32, 64, 128, 256] {
            assert_eq!(prepare_rows_cap_for(align, k, e, false), align, "align={align}");
        }
        // ON: the prefill class (this build: 8192), never below the masked
        // capacity, and never above the launcher's ceiling.
        assert_eq!(prepare_rows_cap_for(128, k, e, true), PREFILL_ROWS_CAP);
        assert_eq!(prepare_rows_cap_for(128, k, e, true), 8192);
        assert_eq!(prepare_rows_cap_for(256, k, e, true), PREFILL_ROWS_CAP);
        assert!(prepare_rows_cap_for(128, k, e, true) >= 128);
        assert!(prepare_rows_cap_for(128, k, e, true) <= prefill_rows_ceiling(k, e));
    }

    #[test]
    fn the_phase_cap_switch_is_off_by_default_and_strict() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert_eq!(phase_cap_parse(off).unwrap(), false, "{off:?} must be off");
        }
        assert_eq!(phase_cap_parse(Some("1")).unwrap(), true);
        for bad in ["2", "true", "on", "yes", "01", "1.0", "0x1"] {
            let e = phase_cap_parse(Some(bad)).expect_err(bad);
            assert!(e.to_string().starts_with("EXPERT_TRTLLM_REFUSED"), "{bad}: {e}");
            assert!(e.to_string().contains(PHASE_CAP_SWITCH), "{bad}: {e}");
        }
    }

    #[test]
    fn the_phase_cap_prepares_at_the_decode_width_and_grows_at_the_seam() {
        let (k, e) = (6i32, 32i32);
        // OFF: exactly the shipped decision, for every combination of the other
        // two switches (this is the rollback guarantee, not a new branch).
        for prefill in [false, true] {
            for align in [16, 64, 128, 256] {
                assert_eq!(
                    prepare_rows_cap_staged(align, k, e, prefill, false),
                    prepare_rows_cap_for(align, k, e, prefill),
                    "prefill={prefill} align={align}"
                );
            }
        }
        // ON: the DECODE width at prepare, whether or not the prefill arm is
        // armed (the adopt sequence is the point, not the prefill switch).
        for align in [16, 64, 128, 256] {
            assert_eq!(prepare_rows_cap_staged(align, k, e, true, true), align);
            assert_eq!(prepare_rows_cap_staged(align, k, e, false, true), align);
        }
        // The width the seam raises to is the prefill class, and it is the same
        // number the old prepare-at-prefill path used.
        let prepared = prepare_rows_cap_staged(128, k, e, true, true);
        assert_eq!(prepared, 128);
        let target = prefill_rows_cap_from_prepared(prepared, k, e);
        assert_eq!(target, PREFILL_ROWS_CAP);
        assert_eq!(target, prepare_rows_cap_for(128, k, e, true));
        assert!(target <= prefill_rows_ceiling(k, e));
        // The interaction the raise must keep: the seam raises 128 -> 8192, and
        // 8192 is exactly the widest receive the merged cell sends (world 8 x
        // bound_r 1024) and one row inside the ceiling, so the seam that
        // installs it can never be refused as over_launcher_ceiling.
        assert_eq!(target, 8192);
        assert_eq!(8 * 1024, target);
        // A decode width already past the prefill class keeps its own width:
        // the plan's buffers are sized for it, so the capacity can never be
        // installed below what prepare allocated. (4096 was that case while the
        // class was 1024; after the raise the first width past the class is
        // PREFILL_ROWS_CAP + 1.)
        assert_eq!(
            prefill_rows_cap_from_prepared(PREFILL_ROWS_CAP + 1, k, e),
            PREFILL_ROWS_CAP + 1
        );
    }

    /// The CSR builder's row limit, pinned on BOTH sides of the raised bound.
    ///
    /// WHY. `ig_fp8_dev_csr_merged` picks the parallel builder when
    /// `rows <= kCsrParMaxRows` and otherwise falls back to the single-threaded
    /// POC (`ig_fp8_act_quant.cu`). Raising `PREFILL_ROWS_CAP` to 8192 without
    /// raising that limit would silently move every 8192-row table build onto
    /// the serial path -- the one the round-5 bench priced at 175.8 us per layer
    /// -- so the M1 arm would be measuring a regression the design never
    /// priced. The limit therefore has to BE the capacity, and the dispatch
    /// predicate is strict (`rows > limit`), which is what keeps 8192 itself on
    /// the parallel builder.
    ///
    /// The limit lives inside a .cu and cannot be read from Rust any other way,
    /// so this reads the kernel source: the same no-CUDA/no-nvcc lane
    /// `ig-kernels/tests/accum_src_dtype_source.rs` runs in.
    #[test]
    fn the_csr_par_builder_covers_the_raised_capacity() {
        const KERNEL: &str = include_str!("../../../ig-kernels/cuda/ig_fp8_act_quant.cu");
        // `constexpr int kCsrParMaxRows = <literal>;` -- parsed, so the test
        // reads the number the dispatch reads.
        let at = KERNEL
            .find("constexpr int kCsrParMaxRows = ")
            .expect("the CSR parallel row limit must stay a named constant");
        let rest = &KERNEL[at + "constexpr int kCsrParMaxRows = ".len()..];
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        let limit: i32 = digits.parse().expect("the limit must be an integer literal");
        assert_eq!(limit, PREFILL_ROWS_CAP, "the CSR builder must cover the capacity");
        assert_eq!(limit, 8192);
        // Both sides of the bound, evaluated exactly as the dispatch does.
        let serial = |rows: i32| rows > limit;
        assert!(!serial(8191), "8191 rows must stay on the parallel builder");
        assert!(!serial(8192), "the 8192-row merged table must be parallel");
        assert!(serial(8193), "8193 rows is past the scatter's bound -> serial");
        // The width that used to fall back (1025, the first row past the old
        // 1024 limit) is parallel now.
        assert!(!serial(1025));
        // The predicate itself: `>=` would send the 8192-row merged table to
        // the serial POC, which is the whole failure this pin exists for.
        let flat = KERNEL.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            flat.contains("if (csr_serial_poc() || rows > kCsrParMaxRows) {"),
            "the dispatch must stay strictly `rows > kCsrParMaxRows`"
        );
        // The one-shot witness, and its silence below the OLD limit: the default
        // lane (cap 1024, every receive <= 1024) must log exactly what it logged
        // before, while a wide lane prints which builder ran.
        assert!(
            flat.contains("ds: FP8_DEV_CSR_BUILD rows=%d par_max_rows=%d path=%s\\n"),
            "the CSR build path must name itself once"
        );
        assert!(
            flat.contains("constexpr int kCsrParOldMaxRows = 1024;"),
            "the witness threshold must be the pre-raise bound"
        );
        assert!(flat.contains("rows <= kCsrParOldMaxRows"));
    }

    #[test]
    fn the_phase_cap_dependency_is_named_at_startup() {
        // Off: nothing to say, whatever the path says (the value is parsed anyway).
        assert_eq!(phase_cap_startup_gate(None, true).unwrap(), false);
        assert_eq!(phase_cap_startup_gate(Some("0"), false).unwrap(), false);
        // On with the path it resizes: admitted.
        assert_eq!(phase_cap_startup_gate(Some("1"), true).unwrap(), true);
        // On without the path: a named refusal, before any model work.
        let why = phase_cap_startup_gate(Some("1"), false).unwrap_err();
        assert!(why.contains(PHASE_CAP_SWITCH), "{why}");
        assert!(why.contains(TRTLLM_SWITCH), "{why}");
        // A typo is refused even with the path off.
        assert!(phase_cap_startup_gate(Some("yes"), false).is_err());
    }

    #[test]
    fn the_capacity_state_machine_latches_and_refuses_the_wrong_order() {
        let mut st = CapPhaseState::new(128, 1024, true);
        assert_eq!(st.phase, CapPhase::Decode);
        assert_eq!(st.installed, 128);
        // The first prefill seam: exactly one grow.
        assert_eq!(st.begin_prefill().unwrap(), CapStep::Set(1024));
        assert_eq!(st.installed, 1024);
        assert_eq!(st.phase, CapPhase::Prefill);
        // Latched: repeating the seam never reallocates again.
        for _ in 0..3 {
            assert_eq!(st.begin_prefill().unwrap(), CapStep::Noop);
            assert_eq!(st.installed, 1024);
        }
        // The decode seam freezes, and never reallocates (high-water mark).
        assert_eq!(st.begin_decode(), CapStep::Noop);
        assert_eq!(st.phase, CapPhase::Frozen);
        assert_eq!(st.installed, 1024);
        assert_eq!(st.begin_decode(), CapStep::Noop);
        // WRONG ORDER: a grow after the decode seam. Named refusal, and the
        // state that a grow would have moved is unchanged.
        let e = st.begin_prefill().expect_err("prefill after decode must refuse");
        assert!(e.starts_with("EXPERT_TRTLLM_CAP_REFUSED"), "{e}");
        assert!(e.contains("reason=prefill_after_decode"), "{e}");
        assert!(e.contains(PHASE_CAP_SWITCH), "{e}");
        assert_eq!(st.installed, 1024);
        assert_eq!(st.phase, CapPhase::Frozen);
        // A decode-only lane: the seam has nothing to grow, so it is a no-op
        // and the prepared capacity stands.
        let mut d = CapPhaseState::new(128, 128, true);
        assert_eq!(d.begin_prefill().unwrap(), CapStep::Noop);
        assert_eq!(d.installed, 128);
        assert_eq!(d.phase, CapPhase::Prefill);
        // A target BELOW the prepared capacity is clamped up, never down.
        let mut c = CapPhaseState::new(256, 128, true);
        assert_eq!(c.prefill, 256);
        assert_eq!(c.begin_prefill().unwrap(), CapStep::Noop);
        assert_eq!(c.installed, 256);
    }

    #[test]
    fn the_disarmed_capacity_path_is_todays_lane() {
        // Switch off: every seam entry is a no-op, the capacity never moves and
        // no phase is latched, so the off lane allocates and runs exactly as
        // before (nothing to reallocate, nothing to freeze).
        let mut st = CapPhaseState::new(128, 1024, false);
        for _ in 0..3 {
            assert_eq!(st.begin_prefill().unwrap(), CapStep::Noop);
            assert_eq!(st.installed, 128);
            assert_eq!(st.phase, CapPhase::Decode);
            assert_eq!(st.begin_decode(), CapStep::Noop);
            assert_eq!(st.installed, 128);
            assert_eq!(st.phase, CapPhase::Decode);
        }
        // Off also means the wrong-order rule does not exist: there is nothing
        // to move, so a late prefill entry stays a no-op instead of failing a
        // lane that never armed the switch.
        assert_eq!(st.begin_prefill().unwrap(), CapStep::Noop);
        // And the prepare decision is the shipped one: prefill+off prepares at
        // the prefill class, byte for byte what today's lane does.
        assert_eq!(prepare_rows_cap_staged(128, 6, 32, true, false), PREFILL_ROWS_CAP);
    }

    #[test]
    fn the_probe_scans_the_launch_plan_not_the_installed_capacity() {
        let (k, e) = (6i32, 32i32);
        // The analysis' C4 case: a 1024-row capacity installed, a 128-row decode
        // launch. The probe's c1/c2 loops are rows_buf*inter / rows_buf*hidden,
        // so the bound must be the launch's own plan (mc * tile_n = 992), not
        // the 6368-row capacity.
        assert_eq!(probe_scan_rows_buf(6368, 128, k, e), 992);
        assert_eq!(probe_scan_rows_buf(992, 128, k, e), 992);
        // A prefill-width launch legitimately covers the whole buffer.
        assert_eq!(probe_scan_rows_buf(6368, 1024, k, e), 6368);
        // Never past the buffer; never zero for a real bound.
        assert_eq!(probe_scan_rows_buf(992, 1024, k, e), 992);
        assert_eq!(probe_scan_rows_buf(6368, 64, k, e), 608);
        assert_eq!(probe_scan_rows_buf(0, 128, k, e), 0);
        assert_eq!(probe_scan_rows_buf(6368, 0, k, e), 0);
        // Price the claim with the analysis' own numbers: the rows the probe no
        // longer reads, times the bytes per row (bf16 c2 + e4m3 c1), per layer,
        // times the 43 routed layers of a step.
        let per_layer = (6368u64 - 992) * (4096 * 2 + 2048);
        assert_eq!(per_layer, 55_050_240); // ~55.1 MB per layer
        assert_eq!(per_layer * 43, 2_367_160_320); // ~2.37 GB/step/rank
    }

    #[test]
    fn the_prefill_gate_refuses_every_missing_dependency_by_name() {
        let (k, e) = (6i32, 32i32);
        // OFF: no admission, and the block width is irrelevant then (the lane
        // never reads it on the off path). A gate value next to an unarmed
        // prefill arm is still validated.
        assert_eq!(prefill_gate(None, true, None, 4096, k, e).unwrap(), None);
        assert_eq!(prefill_gate(Some("0"), false, None, 64, k, e).unwrap(), None);
        assert_eq!(prefill_gate(Some("false"), true, None, 4096, k, e).unwrap(), None);
        assert_eq!(prefill_gate(None, true, Some("1"), 4096, k, e).unwrap(), None);
        assert!(prefill_gate(None, true, Some("true"), 4096, k, e).is_err());
        // The gate self-check exists only on top of the armed prefill gate.
        assert_eq!(
            prefill_startup_gate(Some("1"), true, Some("1"), Some("1")).unwrap(),
            true
        );
        assert!(prefill_startup_gate(Some("1"), true, Some("0"), Some("1")).is_err());
        assert!(prefill_startup_gate(None, true, None, Some("1")).is_err());
        assert!(prefill_startup_gate(Some("1"), true, Some("1"), Some("on")).is_err());
        // ON and complete: the 8192-row class, with its CTA count and ceiling.
        let a = prefill_gate(Some("1"), true, None, 1024, k, e)
            .unwrap()
            .expect("armed admission");
        assert_eq!(a.rows_cap, PREFILL_ROWS_CAP);
        assert_eq!(a.rows_cap, 8192);
        assert_eq!(a.max_ctas, 6172);
        assert_eq!(a.ceiling, 8193);
        assert!(!a.gate);
        assert!(a.max_ctas <= LAUNCHER_MAX_CTAS);
        // a bad value is the parse refusal, never a silent off
        let bad = prefill_gate(Some("true"), true, None, 64, k, e).unwrap_err();
        assert!(bad.starts_with("EXPERT_TRTLLM_REFUSED"), "{bad}");
        // the prefill arm without the decode path it extends
        let no_path = prefill_gate(Some("1"), false, None, 64, k, e).unwrap_err();
        assert!(no_path.contains("requires IG_EXPERT_TRTLLM=1"), "{no_path}");
        // WITH the numeric gate: ADMITTED since the prefill gate landed. The
        // reference is the shipped Q8/dp4a chain (there is no 1024-row DG
        // masked chain), and the admission records the gate so the lane and
        // the startup line can prove the combination is intentional.
        let g = prefill_gate(Some("1"), true, Some("1"), 1024, k, e)
            .unwrap()
            .expect("prefill+gate admission");
        assert!(g.gate, "gate must be recorded in the admission");
        assert_eq!(g.rows_cap, PREFILL_ROWS_CAP);
        // a malformed gate value is refused by name, not rounded to off
        let bad_gate = prefill_gate(Some("1"), true, Some("on"), 1024, k, e).unwrap_err();
        assert!(bad_gate.contains(GATE_SWITCH), "{bad_gate}");
        // The semantic flip the raise causes, asserted instead of assumed: the
        // widths that were REFUSED before (1025..=2694 by the prepared cap,
        // 2695..=8192 by the old ceiling) are now admitted, because the prepared
        // class is 8192 and the ceiling is 8193. Without this the test would
        // pass on stale numbers alone.
        for rows in [1025usize, 2048, 2694, 4096, 8192] {
            let ad = prefill_gate(Some("1"), true, None, rows, k, e)
                .unwrap()
                .expect("admitted after the raise");
            assert_eq!(ad.rows_cap, PREFILL_ROWS_CAP, "rows={rows}");
        }
        // wider than the TMA extent -> refused, never truncated (8194 is the
        // first row past the ceiling; 16384 is twice the prepared class)
        for rows in [8194usize, 16384] {
            let over_ceiling = prefill_gate(Some("1"), true, None, rows, k, e).unwrap_err();
            assert!(over_ceiling.contains("over_launcher_ceiling"), "rows={rows}: {over_ceiling}");
            assert!(over_ceiling.contains("ceiling=8193"), "rows={rows}: {over_ceiling}");
        }
        // inside the ceiling but wider than this build prepares -> refused by
        // the other name. After the raise exactly ONE width is in that band
        // (cap=8192 < rows <= ceiling=8193).
        let e2 = prefill_gate(Some("1"), true, None, 8193, k, e).unwrap_err();
        assert!(e2.contains("over_prepared_cap"), "rows=8193: {e2}");
        assert!(e2.contains("cap=8192"), "rows=8193: {e2}");
        // the default cell (64-row blocks) is admissible and simply never
        // reaches the prefill branch (rows <= align keeps the decode path)
        let small = prefill_gate(Some("1"), true, None, 64, k, e).unwrap().unwrap();
        assert_eq!(small.rows_cap, PREFILL_ROWS_CAP);
    }

    #[test]
    fn the_prefill_gate_line_reports_the_population_and_the_two_criteria() {
        // A well-formed prefill forward: 43 probed layers, every one of the
        // 1024 receive rows live (the easy population: 43*1024 compared rows).
        let mut c = [0i64; 64];
        let rows: u32 = 1024;
        let hidden: u32 = 4096;
        let live = 43u64 * rows as u64;
        c[0] = (3.5e-3f32).to_bits() as i64;
        c[1] = (live * hidden as u64) as i64;
        c[4] = 43;
        c[23] = live as i64;
        let d2: f64 = 1.0e-4;
        let b2: f64 = 4.0;
        c[24] = f32::to_bits(d2 as f32) as i64;
        c[25] = f32::to_bits(b2 as f32) as i64;
        c[38] = live as i64;
        c[39] = live as i64;
        let line = prefill_gate_line(rows, hidden, "q8_static_rerun", &c);
        assert!(line.starts_with("ds: EXPERT_TRTLLM_PREFILL_GATE "), "{line}");
        assert!(line.contains("rel_rms=5.000000e-3"), "{line}");
        assert!(line.contains("rel_rms_max=2.0e-2"), "{line}");
        assert!(line.contains("top1=1.000000"), "{line}");
        assert!(line.contains("top1_min=0.999"), "{line}");
        assert!(line.contains("population_ok=1"), "{line}");
        assert!(line.contains("verdict=PASS"), "{line}");
        // The prefill population permits a per-layer live-row count BELOW the
        // receive width (only locally mapped rows are compared), which is the
        // case the decode identity would have refused.
        c[1] = (live * hidden as u64 / 2) as i64;
        c[23] = (live / 2) as i64;
        c[38] = (live / 2) as i64;
        c[39] = (live / 2) as i64;
        let line = prefill_gate_line(rows, hidden, "q8_static_rerun", &c);
        assert!(line.contains("live_rows=22016"), "{line}");
        assert!(line.contains("population_ok=1"), "{line}");
        assert!(line.contains("verdict=PASS"), "{line}");
        // A ratio over an unknown population is UNTRUSTWORTHY, never a pass.
        c[23] += 1;
        let line = prefill_gate_line(rows, hidden, "q8_static_rerun", &c);
        assert!(line.contains("population_ok=0"), "{line}");
        assert!(line.contains("verdict=UNTRUSTWORTHY"), "{line}");
        // rel_rms above the line fails even at top1 = 1.
        c[23] -= 1;
        c[24] = f32::to_bits(3.6e-3) as i64;
        let line = prefill_gate_line(rows, hidden, "q8_static_rerun", &c);
        assert!(line.contains("rel_rms=3.000000e-2"), "{line}");
        assert!(line.contains("verdict=FAIL"), "{line}");
        // top1 below the line fails even at rel_rms = 0.
        c[24] = 0;
        c[38] = (live / 2 - 200) as i64;
        let line = prefill_gate_line(rows, hidden, "q8_static_rerun", &c);
        assert!(line.contains("top1=0.990916"), "{line}");
        assert!(line.contains("verdict=FAIL"), "{line}");
    }

    // ---- round 3: the empty-plan rule and the prefill latch -----------------

    fn plain_plan() -> PlanShape {
        PlanShape {
            pairs: 0,
            out_of_range: 0,
            rows_in: 64,
            live_rows: 0,
            launch_rows: 64,
            top_k: 6,
        }
    }

    #[test]
    fn an_all_padding_receive_is_a_legal_plan_not_a_fault() {
        // One measured run at step 99 (rank 7) and another
        // at step 36 (rank 7) both read exactly this shape.
        // The pre-round-3 predicate required live_rows > 0 and turned it into
        // EXPERT_TRTLLM_SELFCHECK_FAIL, which is what took the lease down.
        let plan = plain_plan();
        // c2_maxabs is still the previous layer's number in the real log
        // (1.85e2), so the empty-plan rule must not depend on it being zero.
        for c2_bits in [0i64, (185.0f32).to_bits() as i64] {
            let v = plan_verdict(&plan, [0; 4], c2_bits);
            assert!(!v.fault, "c2_bits={c2_bits}: why={}", v.why);
            assert!(v.empty_plan, "c2_bits={c2_bits}");
            assert_eq!(v.why, "", "c2_bits={c2_bits}");
        }
        // The same plan at a wider launch is still empty, and a plan whose
        // rows_in disagrees with the launch is still a fault.
        let mut wide = plan;
        wide.rows_in = 1024;
        wide.launch_rows = 1024;
        assert!(plan_verdict(&wide, [0; 4], 0).empty_plan);
        let mut split = plan;
        split.rows_in = 63;
        assert!(plan_verdict(&split, [0; 4], 0).fault);
    }

    #[test]
    fn pairs_that_no_set_of_live_rows_explains_are_still_a_fault() {
        // live_rows > 0 with zero pairs: the pre-round-3 failure mode that IS
        // real (the plan dropped every routed slot of a row it says is live).
        let mut plan = plain_plan();
        plan.live_rows = 3;
        let v = plan_verdict(&plan, [0; 4], 0);
        assert!(v.fault);
        assert!(!v.empty_plan);
        assert!(v.why.contains("plan_pairs=0_live_rows=3_k=6"), "{}", v.why);
        // More pairs than live rows * top_k.
        let mut over = plan;
        over.pairs = 19;
        let v = plan_verdict(&over, [0; 4], 0);
        assert!(v.fault);
        assert!(v.why.contains("plan_pairs=19_live_rows=3_k=6"), "{}", v.why);
        assert!(!v.empty_plan);
        // Pairs without a single live row is NOT the legal empty plan either.
        let mut zero = plain_plan();
        zero.pairs = 5;
        let v = plan_verdict(&zero, [0; 4], 0);
        assert!(v.fault, "pairs without a live row: {}", v.why);
        assert!(!v.empty_plan);
        // The legal bounds still pass: one pair per live row is the lower edge,
        // live_rows * top_k the upper.
        // c2_maxabs is non-zero here (a real GEMM2 wrote the buffer), so the
        // empty-result rule is not what is being tested.
        let c2 = (1.0f32).to_bits() as i64;
        let mut ok = plain_plan();
        ok.live_rows = 33;
        ok.pairs = 37; // as measured
        assert!(!plan_verdict(&ok, [0; 4], c2).fault);
        ok.pairs = 33;
        assert!(!plan_verdict(&ok, [0; 4], c2).fault);
        ok.pairs = 198;
        assert!(!plan_verdict(&ok, [0; 4], c2).fault);
        ok.pairs = 199;
        assert!(plan_verdict(&ok, [0; 4], c2).fault);
        ok.pairs = 33;
        assert!(plan_verdict(&ok, [0; 4], 0).fault, "zero GEMM2 max is a fault");
    }

    #[test]
    fn every_nonfinite_out_of_range_and_empty_gemm_channel_still_fails() {
        let mut plan = plain_plan();
        plan.live_rows = 4;
        plan.pairs = 4;
        // Non-finite is fatal on every channel, and the reason names it.
        for (slot, name) in [
            "act_nonfinite",
            "c1_nonfinite",
            "c2_nonfinite",
            "accum_nonfinite",
        ]
        .iter()
        .enumerate()
        {
            let mut nf = [0i64; 4];
            nf[slot] = 2;
            let v = plan_verdict(&plan, nf, (1.0f32).to_bits() as i64);
            assert!(v.fault);
            assert!(v.why.contains("nonfinite=2"), "{}", v.why);
            assert!(v.why.contains(name), "{}", v.why);
        }
        // out_of_range stands alone.
        let mut oob = plan;
        oob.out_of_range = 7;
        let v = plan_verdict(&oob, [0; 4], 1);
        assert!(v.fault);
        assert_eq!(v.why, "out_of_range=7 ");
        // A zero GEMM2 max next to a non-empty plan is the empty-result fault.
        let v = plan_verdict(&plan, [0; 4], 0);
        assert!(v.fault);
        assert!(v.why.contains("c2_maxabs==0_with_real_rows"), "{}", v.why);
    }

    #[test]
    fn the_prefill_population_accepts_one_gated_layer_with_partial_live_rows() {
        // Layer-0 scope, with the shape the prefill block of lease
        // a measured run had: one gated call over 1024 receive rows, only a
        // subset of which had a LOCAL expert (that block's last layer mapped 554
        // of 1024). The decode identity (gate_rows == gate_calls * rows) refuses
        // this reading; the prefill scope must accept it, because the live rows
        // ARE the whole compared set.
        let (rows, hidden) = (1024u32, 4096u32);
        let live = 554u64;
        let mut c = [0i64; 64];
        c[1] = (live * hidden as u64) as i64;
        c[4] = 1;
        c[23] = live as i64;
        c[39] = live as i64;
        assert!(prefill_population_ok(rows, hidden, &c));
        assert_ne!(live, rows as u64, "the decode identity must not hold here");
        // An element count that is not gate_rows * hidden is not a population.
        c[1] += 1;
        assert!(!prefill_population_ok(rows, hidden, &c));
        c[1] -= 1;
        // Nothing compared is not a measurement.
        c[23] = 0;
        c[1] = 0;
        c[39] = 0;
        assert!(!prefill_population_ok(rows, hidden, &c));
        // The top-1 reduction must see the very same rows.
        c[23] = live as i64;
        c[1] = (live * hidden as u64) as i64;
        c[39] = live as i64 - 1;
        assert!(!prefill_population_ok(rows, hidden, &c));
        // No call can contribute more than its receive width.
        c[23] = rows as i64 + 1;
        c[1] = (c[23] as u64 * hidden as u64) as i64;
        c[39] = c[23];
        assert!(!prefill_population_ok(rows, hidden, &c));
    }

    #[test]
    fn the_prefill_latch_survives_ungated_layers_and_resets_per_forward() {
        // One prefill block: layer 0 is gated, layers 1..42 run the same chain
        // un-gated, and the epilogue runs after layer 42. The latch must still be
        // armed there -- this is the exact sequence that lost the round-2 line.
        forget_prefill_gate();
        note_prefill_gate_call(0, 1024, 4096, true);
        for slot in 1..=42u32 {
            note_prefill_gate_call(slot, 1024, 4096, false);
        }
        assert!(prefill_gate_armed(), "the un-gated layers cleared the latch");
        assert_eq!(prefill_gate_shape(), (1024, 4096));
        // The decode block that follows is a NEW forward: it starts at layer 0
        // again and is un-gated throughout, so the latch clears.
        note_prefill_gate_call(0, 64, 4096, false);
        assert!(!prefill_gate_armed());
        for slot in 1..=42u32 {
            note_prefill_gate_call(slot, 64, 4096, false);
        }
        assert!(!prefill_gate_armed());
        // The next forward's gated layer arms it again, with its own shape.
        forget_prefill_gate();
        note_prefill_gate_call(0, 1024, 4096, true);
        assert!(prefill_gate_armed());
        assert_eq!(prefill_gate_shape(), (1024, 4096));
        // An un-gated FIRST layer of a forward never arms it (gate=0 arm).
        forget_prefill_gate();
        note_prefill_gate_call(0, 1024, 4096, false);
        assert!(!prefill_gate_armed());
    }

    #[test]
    fn the_prefill_gate_arms_on_the_first_routed_layer_not_on_layer_zero() {
        // The policy is pure: a layer that does not ADVANCE the layer index
        // starts a new forward (the rule the probe reset already applies), and
        // the first layer of a forward is the one the gate arms on.
        assert!(first_routed_layer(u32::MAX, 3), "first call of the process");
        assert!(
            !first_routed_layer(3, 4),
            "a later routed layer of the same forward"
        );
        assert!(!first_routed_layer(4, 42));
        assert!(
            first_routed_layer(42, 3),
            "a new forward restarts at the first routed layer"
        );
        assert!(
            first_routed_layer(3, 3),
            "a non-advancing index is a new forward"
        );
        // The policy itself is layer-agnostic: layer 0 WOULD be the first if it
        // ever entered this branch. On this model it does not (the leading
        // layers are dense), which is why the old `layer == 0` predicate armed
        // nowhere and the gate stayed silent.
        assert!(first_routed_layer(u32::MAX, 0));
        assert!(
            first_routed_layer(42, 0),
            "a new forward that starts at 0 also arms"
        );
    }

    #[test]
    fn the_arming_latch_fires_once_per_forward() {
        forget_prefill_gate_layer();
        assert!(
            prefill_gate_arms_on(3),
            "the first routed layer of the forward arms"
        );
        for layer in 4..=42u32 {
            assert!(
                !prefill_gate_arms_on(layer),
                "layer {layer} must not re-arm"
            );
        }
        // The next forward restarts at its own first routed layer.
        assert!(prefill_gate_arms_on(3));
        assert!(!prefill_gate_arms_on(4));
        forget_prefill_gate_layer();
        assert!(
            prefill_gate_arms_on(3),
            "the explicit re-arm restores the first-call state"
        );
    }

    #[test]
    fn the_per_run_reduction_names_the_run_the_aggregate_dilutes() {
        // Eight sequences x 4 rows, hidden 1: one row of sequence 5 is off by one
        // hundredth. The aggregate rel_rms over all 32 rows is sqrt(32/4) = 2.83x
        // SMALLER than sequence 5's own -- that factor (sqrt of the population
        // ratio) is exactly the dilution the per-run line removes.
        let runs: Vec<(u32, u32, u32)> = (0..8u32).map(|s| (s, s * 4, s * 4 + 4)).collect();
        let want = vec![1.0f32; 32];
        let mut got = want.clone();
        got[5 * 4 + 2] = 1.01;
        let segs = run_gate_segments(&got, &want, 1, &runs, GATE_TOL_ABS, GATE_TOL_REL);
        assert_eq!(segs.len(), 8);
        for (i, s) in segs.iter().enumerate() {
            assert_eq!(
                s.seq, i as u32,
                "the segment keeps the run's sequence index"
            );
            assert_eq!((s.r0, s.r1), (i as u32 * 4, i as u32 * 4 + 4));
            assert_eq!(s.elements, 4);
        }
        assert_eq!(
            segs[5].over, 1,
            "the single off row is the only one outside tolerance"
        );
        // 1.01f32 - 1.0f32 is 0.00999999..., not 0.01 exactly.
        assert!((segs[5].max_abs - 0.01).abs() < 1e-6, "{}", segs[5].max_abs);
        assert_eq!(segs[0].over, 0);
        assert_eq!(segs[0].rel_rms, 0.0);
        // The same one-row defect in the aggregate over all 32 rows: d2 is the
        // same single delta, b2 counts every row of the block.
        let d = (1.01f32 - 1.0f32) as f64;
        let aggregate = (d * d / 32.0f64).sqrt();
        assert!(
            (segs[5].rel_rms / aggregate - 8.0f64.sqrt()).abs() < 1e-12,
            "per-run rel_rms must be sqrt(rows_total/rows_run) times the aggregate: {} vs {}",
            segs[5].rel_rms,
            aggregate
        );
        // Both populations stay under the band here -- the point is attribution.
        assert_eq!(segs[5].verdict(), "PASS");
        assert_eq!(segs[0].verdict(), "PASS");
        // A whole collapsed sequence is the case the band is meant to catch.
        let mut got = want.clone();
        for i in 5 * 4..5 * 4 + 4 {
            got[i] = 1.5;
        }
        let segs = run_gate_segments(&got, &want, 1, &runs, GATE_TOL_ABS, GATE_TOL_REL);
        assert_eq!(segs[5].verdict(), "FAIL");
        assert_eq!(segs[0].verdict(), "PASS");
        let line = prefill_gate_runs_line(7, 32, 1, &segs);
        assert!(
            line.starts_with("ds: EXPERT_TRTLLM_PREFILL_GATE_RUN "),
            "{line}"
        );
        assert!(line.contains("layer=7"), "{line}");
        assert!(line.contains("segments=8"), "{line}");
        assert!(line.contains("bad_runs=1"), "{line}");
        assert!(line.contains("worst_seq=5"), "{line}");
        assert!(line.contains("seq=5 rows=[20,24)"), "{line}");
        assert!(line.contains("ref=q8_static"), "{line}");
    }

    #[test]
    fn the_per_run_reduction_never_reads_past_the_buffers() {
        // A run that claims more rows than the buffers hold is clamped, not read
        // out of bounds (the plan and the finalize buffers are sized by the
        // launch, and a stale run table must not turn into an OOB read).
        let segs = run_gate_segments(
            &[1.0, 2.0],
            &[1.0, 2.0],
            1,
            &[(0, 0, 2), (1, 2, 9)],
            1e-3,
            4e-3,
        );
        assert_eq!(segs.len(), 2);
        assert_eq!((segs[1].r0, segs[1].r1), (2, 2));
        assert_eq!(segs[1].elements, 0);
        assert_eq!(segs[1].verdict(), "EMPTY");
        // A zero-width hidden cannot be divided by: no rows, no comparison.
        let segs = run_gate_segments(&[1.0], &[1.0], 0, &[(0, 0, 1)], 1e-3, 4e-3);
        assert_eq!(segs[0].elements, 0);
        assert_eq!(segs[0].verdict(), "EMPTY");
    }

    /// The row-capacity predicate is exactly `rows > cap`, for every boundary a
    /// lease can produce. This is the arithmetic both the layer guard and the
    /// driver's preflight call, so its boundary is the whole contract.
    #[test]
    fn the_row_capacity_predicate_is_rows_greater_than_cap() {
        for cap in [0i32, 1, 8, 128, 1024, 2694, 8192] {
            for rows in [0usize, 1, 7, 8, 127, 128, 1023, 1024, 1025, 8192, 8193] {
                assert_eq!(
                    rows_over_cap(rows, cap),
                    rows > cap as usize,
                    "rows={rows} cap={cap}"
                );
            }
        }
        // A negative capacity cannot be prepared; it refuses every non-empty
        // receive instead of wrapping into "fits".
        assert!(rows_over_cap(1, -1));
        assert!(!rows_over_cap(0, 0));
    }

    /// The preflight witness and its refusal: same numbers, the refusal token in
    /// the error only, and the witness clean of every token a lease-wide grep
    /// would read as a refusal (it prints on every armed run).
    #[test]
    fn the_preflight_line_and_refusal_carry_the_numbers() {
        // The lease's MERGE reading: world 8 x bound_r 1024 = recv_rows 8192.
        let line = prefill_preflight_line(0, 8, 1024, 1024);
        for key in [
            "rank=0",
            "world=8",
            "bound_r=1024",
            "recv_rows=8192",
            "cap=1024",
            "verdict=over_cap",
        ] {
            assert!(line.contains(key), "line lacks {key}: {line}");
        }
        assert!(!line.contains("_REFUSED"), "witness carries a refusal token: {line}");
        assert!(!line.contains("reason="), "witness carries a reason field: {line}");
        // The lease's BASE reading: world 8 x bound_r 128 = recv_rows 1024 = cap,
        // i.e. the arm that runs today reads fit, and reads it with no token.
        let fit = prefill_preflight_line(0, 8, 128, 1024);
        assert!(fit.contains("recv_rows=1024"), "{fit}");
        assert!(fit.contains("verdict=fit"), "{fit}");
        assert!(!fit.contains("_REFUSED") && !fit.contains("reason="), "{fit}");
        // The refusal: the distinct token, the reason field, the same numbers,
        // and the layer's own token as the thing it replaces.
        let err = prefill_preflight_refusal(0, 8, 1024, 1024);
        assert!(err.starts_with(PREFILL_PREFLIGHT_REFUSAL), "{err}");
        assert!(err.contains("reason=recv_over_prepared_cap"), "{err}");
        for key in ["world=8", "bound_r=1024", "recv_rows=8192", "cap=1024"] {
            assert!(err.contains(key), "refusal lacks {key}: {err}");
        }
        assert!(err.contains(ROWS_OVER_CAP_REFUSAL), "{err}");
        // The refusal can only be emitted for a receive the predicate rejects,
        // and the two lease readings are on opposite sides of it.
        assert!(rows_over_cap(8192, 1024));
        assert!(!rows_over_cap(1024, 1024));
    }

    /// R0 item (ii): the `EXPERT_TRTLLM_PREFILL_SKIP` witness says what the code
    /// does -- the caller raises a hard refusal in the same call -- and cannot be
    /// read as a silent fallback to the DG/Q8 chain.
    #[test]
    fn the_too_wide_witness_says_hard_refusal_not_fallback() {
        let note = too_wide_note_line("batch_scratch", 0, 8192, 1024);
        for key in [
            "EXPERT_TRTLLM_PREFILL_SKIP",
            "leg=batch_scratch",
            "layer=0",
            "rows=8192",
            "rows_cap=1024",
            "HARD",
        ] {
            assert!(note.contains(key), "note lacks {key}: {note}");
        }
        // The alignment that makes the text true: the note names the very token
        // both call sites format into their `EXPERT_TRTLLM_REFUSED` error.
        assert!(note.contains(ROWS_OVER_CAP_REFUSAL), "{note}");
        // The stale claim, and the framing that produced it, are gone.
        for stale in ["keeps the DG/Q8 chain", "scoped to the decode shape"] {
            assert!(!note.contains(stale), "stale claim {stale:?} in {note}");
        }
        // The one place the word "benign" may appear is the negated warning.
        assert!(
            !note.contains("is a benign")
                && !note.contains("benign skip that")
                && note.matches("benign").count() <= 1,
            "{note}"
        );
        // And the note is only ever printed for a receive the predicate calls
        // over the bound -- i.e. exactly when a refusal is owed.
        assert!(rows_over_cap(8192, 1024));
        assert!(!rows_over_cap(1024, 1024));
    }
}

// ===========================================================================
// The launch path (only in a IG_FP8_GEMM + IG_TRTLLM_FP4 build)
// ===========================================================================
#[cfg(all(ig_fp8_gemm, ig_trtllm_fp4))]
pub(crate) use launch_path::*;

/// The step epilogue hook for the CLI (`ig-ep-cli` calls it at the same drain
/// point as the geometry probe). Public because the binary is a separate crate
/// compilation unit; a no-op when the path is off or the build switch is unset.
pub fn step_end() -> Result<(), String> {
    #[cfg(all(ig_fp8_gemm, ig_trtllm_fp4))]
    {
        launch_path::step_end()
    }
    #[cfg(not(all(ig_fp8_gemm, ig_trtllm_fp4)))]
    {
        Ok(())
    }
}

/// The PREFILL cap seam (`IG_EXPERT_TRTLLM_PHASE_CAP=1`): raise the plan
/// capacity from the decode width to the prefill width, once.
///
/// Call it once before the first prefill forward, outside every capture. Off,
/// or in a build without the trtllm path, this is a constant `Ok(())`: no env
/// read, no lock, no device call. The engine also calls it from the prefill
/// branch itself, so a driver that forgets the seam cannot launch a prefill
/// block into a decode-sized plan (the launch would be refused by the C entry
/// -- this makes it happen before the first table write instead).
pub fn prefill_phase_begin() -> Result<(), String> {
    #[cfg(all(ig_fp8_gemm, ig_trtllm_fp4))]
    {
        launch_path::prefill_phase_begin()
    }
    #[cfg(not(all(ig_fp8_gemm, ig_trtllm_fp4)))]
    {
        Ok(())
    }
}

/// The DECODE cap seam (`IG_EXPERT_TRTLLM_PHASE_CAP=1`): freeze the capacity
/// (never reallocates) and print `EXPERT_TRTLLM_CAP_DECODE`.
///
/// Call it after the last prefill forward and before the first decode step /
/// any capture. Off, or in a build without the trtllm path, this is a constant
/// `Ok(())`.
pub fn decode_phase_begin() -> Result<(), String> {
    #[cfg(all(ig_fp8_gemm, ig_trtllm_fp4))]
    {
        launch_path::decode_phase_begin()
    }
    #[cfg(not(all(ig_fp8_gemm, ig_trtllm_fp4)))]
    {
        Ok(())
    }
}

/// The plan capacity currently installed (0 before prepare, or in a build
/// without the trtllm path).
pub fn installed_rows_cap() -> i32 {
    #[cfg(all(ig_fp8_gemm, ig_trtllm_fp4))]
    {
        launch_path::installed_rows_cap()
    }
    #[cfg(not(all(ig_fp8_gemm, ig_trtllm_fp4)))]
    {
        0
    }
}

/// The prefill-side capacity: the width the prefill seam raises the plan to,
/// latched from the prepared shape (0 before prepare, or in a build without
/// the trtllm path).
///
/// This is what the prefill arm's dispatch tables are sized for
/// (`dg.prefill` in dsv4.rs). It must come from here rather than from
/// `prepared_rows_cap()`: with the phase-cap switch armed the plan is prepared
/// at the DECODE width, so `prepared_rows_cap() > decode` is false and the
/// prefill tables would never be allocated (`reason=prefill_tables_absent` at
/// the first wide forward).
pub fn prefill_rows_cap() -> i32 {
    #[cfg(all(ig_fp8_gemm, ig_trtllm_fp4))]
    {
        launch_path::prefill_cap_latched()
    }
    #[cfg(not(all(ig_fp8_gemm, ig_trtllm_fp4)))]
    {
        0
    }
}


/// The witness text for a receive wider than the prepared row bound.
///
/// WHY THE TEXT IS PART OF THE CONTRACT. The first version ended with "this
/// chunk keeps the DG/Q8 chain", which is the opposite of what happens: both
/// call sites raise `EXPERT_TRTLLM_REFUSED` in the SAME call, so no chunk is
/// served by a fallback and no row is produced. A measured run read
/// that line as a benign skip. The sentence is now
/// generated from [`ROWS_OVER_CAP_REFUSAL`], the token the two refusals
/// themselves carry, so the witness and the refusal cannot disagree; a unit test
/// pins that this line names the token, that it is printed only when
/// [`rows_over_cap`] says the receive is over the bound, and that the old
/// fallback claim is gone.
///
/// Module level (not inside the cfg-gated launch path) so the text is compiled
/// and testable in every build, including the CPU-only test lane.
#[cfg_attr(
    not(all(ig_fp8_gemm, ig_trtllm_fp4)),
    allow(dead_code)
)]
pub(crate) fn too_wide_note_line(leg: &str, layer: usize, rows: u32, cap: u32) -> String {
    format!(
        "ds: EXPERT_TRTLLM_PREFILL_SKIP leg={leg} layer={layer} rows={rows} rows_cap={cap} \
         (the receive is wider than the prepared plan: this line is the witness for the HARD \
         refusal the caller raises in the same call -- {} -- not a fallback to the DG/Q8 \
         chain and not a chunk that still produces rows; any gate that reads this line as a \
         benign skip would accept a run with no expert output at this layer)",
        ROWS_OVER_CAP_REFUSAL
    )
}

/// The preflight's ONE line: the four numbers the capacity decision is made
/// from, plus its own reading of the predicate.
///
/// It carries NO refusal token and no `reason=` field on purpose: it prints on
/// every armed prefill run, and a lease-wide grep for a refusal token (or for
/// `reason=rows_over_cap`, the reverse criterion of the widening probe) must not
/// match a run that never refused.
pub fn prefill_preflight_line(rank: u32, world: u32, bound_r: usize, cap: i32) -> String {
    let recv_rows = (world as usize).saturating_mul(bound_r);
    let verdict = if rows_over_cap(recv_rows, cap) {
        "over_cap"
    } else {
        "fit"
    };
    format!(
        "ds: EXPERT_TRTLLM_PREFILL_PREFLIGHT rank={rank} world={world} bound_r={bound_r} \
         recv_rows={recv_rows} cap={cap} verdict={verdict} (one host check before the first \
         forward: every prefill dispatch of this run hands the lane world x bound_r receive \
         rows -- bound_r is the widest this run will issue -- and the plan was prepared for \
         cap rows; verdict=over_cap is the SAME predicate the prefill block applies at its \
         first wide layer, so an arm that cannot be served is refused before it burns a \
         forward, and verdict=fit is the proof the arm was admitted by the same arithmetic)"
    )
}

/// The preflight's named refusal. Every number is repeated here because this text
/// is what the top level prints as the run's failure, i.e. the line a lease
/// actually reads (`ig-ep-cli: EXPERT_TRTLLM_REFUSED_PREFLIGHT ...`).
pub fn prefill_preflight_refusal(rank: u32, world: u32, bound_r: usize, cap: i32) -> String {
    let recv_rows = (world as usize).saturating_mul(bound_r);
    format!(
        "{PREFILL_PREFLIGHT_REFUSAL} reason=recv_over_prepared_cap rank={rank} world={world} \
         bound_r={bound_r} recv_rows={recv_rows} cap={cap} (IG_EXPERT_TRTLLM_PREFILL=1: the \
         widest prefill dispatch of this run is world x bound_r = {recv_rows} receive rows, \
         while the plan was prepared for {cap}; the first wide block would refuse with \
         {ROWS_OVER_CAP_REFUSAL} leg=batch_scratch layer=0 rows={recv_rows} rows_cap={cap}, so \
         the driver refuses HERE -- before the first forward -- instead of spending the arm's \
         timing runs to learn a number that is computable at load; nothing is truncated and \
         nothing falls back to the Q8 chain; raise PREFILL_ROWS_CAP or narrow the receive)"
    )
}

/// The driver's preflight: the plan's row capacity against the widest receive
/// this run will hand the lane, BEFORE the first forward.
///
/// WHY IT EXISTS. The startup admission compares `prefill_block_rows()` (LOCAL
/// rows, `max(prefill_alloc_rows, batch_max)`) with the prepared class, while the
/// plan sees `world x bound_r` RECEIVE rows. A merged prefill block is admitted at
/// load and refused at the first wide layer, after the arm's runs have already
/// burned: a measured run lost 4/4 MERGE runs to
/// `EXPERT_TRTLLM_REFUSED leg=batch_scratch reason=rows_over_cap layer=0 rows=8192
/// rows_cap=1024`, a number the driver could compute at load.
///
/// EQUIVALENCE, NOT A SECOND OPINION. The verdict is [`rows_over_cap`], the same
/// predicate the layer guard uses, applied to the widest per-dispatch receive of
/// the section (see `dsv4::dp_prefill_widest_bound_rows` for why that maximum is
/// the widest the layer can ever see). A run that fits today keeps running --
/// including the arms whose SCRATCH receive capacity is larger than the plan (the
/// 4096-row scratch of a 1024-row per-sequence prefill), which is why this is
/// `world x bound_r` and not the scratch size.
///
/// Switch off (`IG_EXPERT_TRTLLM_PREFILL` unset/0): one cached atomic load -- the
/// same latch `prefill_phase_begin` reads on this lane -- then `Ok`; no env read,
/// no atomic beyond it, no line, no allocation. That is the
/// `IG_PREFILL_STAGE_PROFILE` discipline.
/// No plan prepared yet (`prefill_rows_cap() == 0`): nothing is shadowed; the
/// layer's own named refusal stays the truth for that case.
pub fn prefill_recv_preflight(rank: u32, world: u32, bound_r: usize) -> Result<(), String> {
    if !prefill_on().map_err(|e| e.to_string())? {
        return Ok(());
    }
    let cap = prefill_rows_cap();
    if cap <= 0 {
        return Ok(());
    }
    eprintln!("{}", prefill_preflight_line(rank, world, bound_r, cap));
    if rows_over_cap((world as usize).saturating_mul(bound_r), cap) {
        return Err(prefill_preflight_refusal(rank, world, bound_r, cap));
    }
    Ok(())
}

#[cfg(all(ig_fp8_gemm, ig_trtllm_fp4))]
mod launch_path {
    use super::{
        armed, gate_on, gate_selftest_on, note_prefill_gate_call, plan_verdict, prefill_gate_armed,
        prefill_gate_line, prefill_gate_shape, prefill_population_ok, selfcheck_on, snapshot_on,
        table_dump_on, trace_on, CapPhaseState, CapStep, DsAuditView, PlanShape,
        GATE_REL_RMS_MAX, GATE_TOL_ABS, GATE_TOL_REL, TABLE_DIFF_REFUSAL,
    };

    /// The `rows_cap` the slots were prepared with (0 = no prepare yet).
    static CAP: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    /// The capacity the prefill seam raises the plan to (0 = no prepare yet).
    /// Latched from the prepared shape, so the seam needs no arguments.
    static PREFILL_CAP: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    /// The prepared shape's `top_k` / local experts, so the DECODE line can
    /// report the probe's scan bound (`max_ctas_for(decode_cap) * tile_n`).
    static SHAPE_TOP_K: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    static SHAPE_EXPERTS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
    /// The capacity-phase state machine, created on the first seam. `None` on
    /// every switch-off path, so the default lane locks nothing.
    static PHASE: std::sync::Mutex<Option<CapPhaseState>> = std::sync::Mutex::new(None);
    /// The last launch's receive rows / hidden, for the self-check line.
    static LAST_ROWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static LAST_HIDDEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    /// The last launch's top_k, so the pairs identity is checkable.
    static LAST_TOP_K: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static LAST_EXPERTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    static TABLE_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    /// Device address of the DG result the gate compares against, so the epilogue
    /// can scan both supports without a new argument.
    static COVER_REF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    /// The layer whose two results were snapshotted (-1 = none).
    static SNAP_LAYER: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);
    /// The layer index of the previous armed-layer call (see snap_prev_layer).
    static SNAP_PREV: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);
    /// The three role descriptors the last `prepare` was given (for the arena dump).
    thread_local! {
        /// The three role descriptors the last `prepare` was given (arena dump).
        static ARENA_ROLES: std::cell::RefCell<Option<[lib::Role; 3]>> =
            const { std::cell::RefCell::new(None) };
    }
    /// Device address of the merged region that holds THIS layer's DG `src_row`
    /// once the DG arm has run (routing is per layer, so the table cannot be
    /// carried across layers).
    static TABLE_REGION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    fn table_diff_pending() -> bool {
        TABLE_PENDING.load(std::sync::atomic::Ordering::Relaxed)
    }
    /// Device addresses of the two buffers the gate compares, so the line proves
    /// it is comparing the armed finalize output against the DG result and not a
    /// buffer the other path left behind.
    static GATE_GOT_PTR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static GATE_REF_PTR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    /// The last probe call actually had the gate armed. With the prefill arm
    /// on, the switch is scoped to prefill blocks, so the decode epilogue must
    /// NOT evaluate a decode gate that this probe did not compute (zero
    /// counters would read as a population failure and abort the run).
    static GATE_LAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    fn g_hidden_hint() -> u32 {
        LAST_HIDDEN.load(std::sync::atomic::Ordering::Relaxed)
    }
    use ig_kernels::deepgemm_abi as dg;
    use ig_kernels::trtllm_fp4 as lib;
    use ig_kernels::DeviceBuf;

    /// The problem shape one process prepares. Every layer shares it.
    #[derive(Clone, Copy)]
    pub(crate) struct ShapeSpec {
        pub experts: i32,
        pub hidden: i32,
        pub inter: i32,
        pub top_k: i32,
        pub rows_cap: i32,
    }

    /// One role's MXFP4 slab as a STRIDED VIEW of the host expert arena
    /// (`native_layout::NativeExpertArena`).
    ///
    /// Why a view and not a contiguous slice: the DG carrier (which is the only
    /// carrier this path runs on, it replaces the DG chain) asks for the
    /// adjacency form, and `NativeExpertArena::from_layouts_merged` fills
    /// `merged_gate_up` / `merged_gate_up_sf` while deliberately leaving
    /// `gate` / `up` / `gate_sf` / `up_sf` EMPTY. Reading those empty members is
    /// exactly what refused a measured run with
    /// "role slab is short (weight 0 < 4194304, sf 0 < 65536)". In the merged
    /// image expert `g` holds `[gate rows 0..H)[up rows H..2H)`, so gate's base
    /// is the image start, up's is `gate_rows * gate_cols_packed` bytes in, and
    /// both keep an expert stride of `2 * gate_rows * gate_cols_packed`; the SF
    /// twin is word-column major (`word p` of gate then of up), hence
    /// `sf_word_stride = 2 * tma_mn` and up's base offset of `tma_mn` words.
    pub(crate) struct RoleSlab<'a> {
        pub weight: &'a [u8],
        pub sf: &'a [u32],
        pub rows: i32,
        pub cols: i32,
        pub packed_sf_k: i32,
        pub w_expert: i64,
        pub w_row: i64,
        pub sf_expert: i64,
        pub sf_word: i64,
        pub sf_row: i64,
        /// Which member of the arena this view came from (`merged_gate_up`,
        /// `separate_roles`), for the log line and the refusal text.
        pub source: &'static str,
    }

    impl RoleSlab<'_> {
        /// Bytes the view spans for `experts` experts.
        pub(crate) fn weight_span(&self, experts: i64) -> i64 {
            (experts - 1) * self.w_expert
                + (self.rows as i64 - 1) * self.w_row
                + self.cols as i64 / 2
        }
        /// Words the view spans for `experts` experts.
        pub(crate) fn sf_span(&self, experts: i64) -> i64 {
            (experts - 1) * self.sf_expert
                + (self.packed_sf_k as i64 - 1) * self.sf_word
                + (self.rows as i64 - 1) * self.sf_row
                + 1
        }
    }

    fn role(slab: &RoleSlab<'_>, experts: i64) -> Result<lib::Role, String> {
        let want_w = slab.weight_span(experts);
        let want_sf = slab.sf_span(experts);
        if want_w <= 0 || want_sf <= 0 {
            return Err(format!(
                "EXPERT_TRTLLM_REFUSED: role view from {} has a non-positive span (weight {} B,                  sf {} words, rows={} cols={} strides w=[{},{}] sf=[{},{},{}])",
                slab.source,
                want_w,
                want_sf,
                slab.rows,
                slab.cols,
                slab.w_expert,
                slab.w_row,
                slab.sf_expert,
                slab.sf_word,
                slab.sf_row
            ));
        }
        if (slab.weight.len() as i64) < want_w || (slab.sf.len() as i64) < want_sf {
            return Err(format!(
                "EXPERT_TRTLLM_REFUSED: role slab from {} is short (weight {} < {}, sf {} < {};                  rows={} cols={} strides w=[{},{}] sf=[{},{},{}])",
                slab.source,
                slab.weight.len(),
                want_w,
                slab.sf.len(),
                want_sf,
                slab.rows,
                slab.cols,
                slab.w_expert,
                slab.w_row,
                slab.sf_expert,
                slab.sf_word,
                slab.sf_row
            ));
        }
        Ok(lib::Role {
            weight: slab.weight.as_ptr() as *const std::ffi::c_void,
            sf_words: slab.sf.as_ptr() as *const std::ffi::c_void,
            rows: slab.rows,
            cols: slab.cols,
            packed_sf_k: slab.packed_sf_k,
            weight_expert_stride: slab.w_expert,
            weight_row_stride: slab.w_row,
            sf_expert_stride: slab.sf_expert,
            sf_word_stride: slab.sf_word,
            sf_row_stride: slab.sf_row,
        })
    }

    /// Build the three role views from the host arena the lane actually loaded.
    ///
    /// Two forms exist (`native_layout.rs`): the **adjacency** form the DG
    /// carrier loads (`merged_gate_up` filled, the separate members empty) and
    /// the historical **separate** form. Both are described here, so the path
    /// works on either carrier and a future arena change fails at this one
    /// place instead of producing an empty slab at prepare.
    pub(crate) fn roles_from_arena<'a>(
        host: &'a super::super::native_layout::NativeExpertArena,
    ) -> Result<[RoleSlab<'a>; 3], String> {
        let e = host.n_local as i64;
        if e <= 0 || host.gate_rows == 0 || host.gate_cols_packed == 0 || host.down_rows == 0 {
            return Err(format!(
                "EXPERT_TRTLLM_REFUSED: the host expert arena is empty (n_local={e} gate_rows={}                  gate_cols_packed={} down_rows={})",
                host.gate_rows, host.gate_cols_packed, host.down_rows
            ));
        }
        let g_rows = host.gate_rows as i64;
        let g_pack = host.gate_cols_packed as i64;
        let g_tma = host.gate_tma_mn as i64;
        let g_words = host.gate_packed_sf_k as i64;
        let d_rows = host.down_rows as i64;
        let d_pack = host.down_cols_packed as i64;
        let d_tma = host.down_tma_mn as i64;
        let d_words = host.down_packed_sf_k as i64;

        let gate_cols = (g_pack * 2) as i32;
        let down_cols = (d_pack * 2) as i32;
        let down = RoleSlab {
            weight: &host.down,
            sf: &host.down_sf,
            rows: d_rows as i32,
            cols: down_cols,
            packed_sf_k: d_words as i32,
            w_expert: d_rows * d_pack,
            w_row: d_pack,
            sf_expert: d_tma * d_words,
            sf_word: d_tma,
            sf_row: 1,
            source: "down",
        };

        if let (Some(mw), Some(msf)) = (&host.merged_gate_up, &host.merged_gate_up_sf) {
            // Adjacency form: one [G, 2H, K/2] weight image and its
            // [G, 2H, packed] word-column-major SF twin.
            let one_role_w = g_rows * g_pack;
            let one_role_sf = g_tma * g_words;
            let gate = RoleSlab {
                weight: mw,
                sf: msf,
                rows: g_rows as i32,
                cols: gate_cols,
                packed_sf_k: g_words as i32,
                w_expert: 2 * one_role_w,
                w_row: g_pack,
                sf_expert: 2 * one_role_sf,
                sf_word: 2 * g_tma,
                sf_row: 1,
                source: "merged_gate_up",
            };
            let up = RoleSlab {
                weight: &mw[(one_role_w as usize).min(mw.len())..],
                sf: &msf[(g_tma as usize).min(msf.len())..],
                rows: g_rows as i32,
                cols: gate_cols,
                packed_sf_k: g_words as i32,
                w_expert: 2 * one_role_w,
                w_row: g_pack,
                sf_expert: 2 * one_role_sf,
                sf_word: 2 * g_tma,
                sf_row: 1,
                source: "merged_gate_up",
            };
            return Ok([gate, up, down]);
        }
        // Separate form: two contiguous role images.
        if host.gate.is_empty() || host.up.is_empty() {
            return Err(format!(
                "EXPERT_TRTLLM_REFUSED: the host expert arena carries neither the merged gate|up                  image nor the separate role slabs (n_local={e} gate={} up={} merged={}) -- the                  arena was not loaded by this carrier",
                host.gate.len(),
                host.up.len(),
                host.merged_gate_up.is_some()
            ));
        }
        let gate = RoleSlab {
            weight: &host.gate,
            sf: &host.gate_sf,
            rows: g_rows as i32,
            cols: gate_cols,
            packed_sf_k: g_words as i32,
            w_expert: g_rows * g_pack,
            w_row: g_pack,
            sf_expert: g_tma * g_words,
            sf_word: g_tma,
            sf_row: 1,
            source: "separate_roles",
        };
        let up = RoleSlab {
            weight: &host.up,
            sf: &host.up_sf,
            rows: g_rows as i32,
            cols: gate_cols,
            packed_sf_k: g_words as i32,
            w_expert: g_rows * g_pack,
            w_row: g_pack,
            sf_expert: g_tma * g_words,
            sf_word: g_tma,
            sf_row: 1,
            source: "separate_roles",
        };
        Ok([gate, up, down])
    }

    /// One line, once per process, naming the arena the prepare will read and
    /// the byte extent of each role view -- the diagnostic the previous round
    /// lacked (the refusal said "weight 0" with no hint of where it looked).
    pub(crate) fn report_arena(
        layer: usize,
        shape: ShapeSpec,
        roles: &[RoleSlab<'_>; 3],
        image_bytes: u64,
    ) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let e = shape.experts as i64;
            let (g, u, d) = (&roles[0], &roles[1], &roles[2]);
            eprintln!(
                "ds: EXPERT_TRTLLM_ARENA layer={layer} n_local={} source_gate_up={} source_down={}              experts={e}",
                shape.experts, g.source, d.source
            );
            eprintln!(
                "ds: EXPERT_TRTLLM_ARENA_ROLE role=gate rows={} cols={} weight_span={} B sf_span={}              words strides_w=[{},{}] strides_sf=[{},{},{}]",
                g.rows,
                g.cols,
                g.weight_span(e),
                g.sf_span(e),
                g.w_expert,
                g.w_row,
                g.sf_expert,
                g.sf_word,
                g.sf_row
            );
            eprintln!(
                "ds: EXPERT_TRTLLM_ARENA_ROLE role=up   rows={} cols={} weight_span={} B sf_span={}              words (base = the global image + one role's row block)",
                u.rows,
                u.cols,
                u.weight_span(e),
                u.sf_span(e)
            );
            eprintln!(
                "ds: EXPERT_TRTLLM_ARENA_ROLE role=down rows={} cols={} weight_span={} B sf_span={}              words strides_w=[{},{}] strides_sf=[{},{},{}]",
                d.rows,
                d.cols,
                d.weight_span(e),
                d.sf_span(e),
                d.w_expert,
                d.w_row,
                d.sf_expert,
                d.sf_word,
                d.sf_row
            );
            eprintln!(
                "ds: EXPERT_TRTLLM_ARENA_PLAN prepared_bytes={} B/layer (GEMM1 image + its R128c4              scales + GEMM2 image + its R128c4 scales; the kernel reads these bytes, they are a              re-ordering of the DG arena, not a copy of a copy)",
                image_bytes
            );
        });
    }

    /// The `rows_cap` every slot was prepared with (0 before the first
    /// prepare). The plan builder re-indexes the DG masked row
    /// (`expert * t_cap + i`), so the caller asserts `t_cap == rows_cap` once
    /// per layer instead of trusting the two host-static values to agree.
    pub(crate) fn prepared_rows_cap() -> i32 {
        CAP.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Prepare one layer's weight images at load time (outside any capture).
    ///
    /// `audit_out` is written once, on the first prepared layer, so the caller
    /// can print the startup line with the checksums.
    pub(crate) fn prepare_layer(
        slot: i32,
        shape: ShapeSpec,
        roles: &[RoleSlab<'_>; 3],
    ) -> Result<lib::Audit, String> {
        let (gate, up, down) = (&roles[0], &roles[1], &roles[2]);
        let spec = lib::Shape {
            abi_version: lib::ABI_VERSION,
            experts: shape.experts,
            hidden: shape.hidden,
            inter: shape.inter,
            top_k: shape.top_k,
            rows_cap: shape.rows_cap,
        };
        let experts = shape.experts as i64;
        let audit = lib::prepare(
            slot,
            spec,
            role(gate, experts)?,
            role(up, experts)?,
            role(down, experts)?,
        )?;
        CAP.store(shape.rows_cap, std::sync::atomic::Ordering::Relaxed);
        // The prefill seam's target, from the SAME arithmetic that decides the
        // prepare width (moe_trtllm::prefill_rows_cap_from_prepared), so the two
        // cannot drift: with the phase-cap switch armed this is the prefill
        // class (8192) raised from the decode-width prepare; with it off it is
        // the prepared capacity itself and the seam is a no-op.
        PREFILL_CAP.store(
            super::prefill_rows_cap_from_prepared(shape.rows_cap, shape.top_k, shape.experts),
            std::sync::atomic::Ordering::Relaxed,
        );
        SHAPE_TOP_K.store(shape.top_k, std::sync::atomic::Ordering::Relaxed);
        SHAPE_EXPERTS.store(shape.experts, std::sync::atomic::Ordering::Relaxed);
        Ok(audit)
    }

    /// The capacity the plan currently has installed (0 before prepare).
    ///
    /// Read straight from the library, not from the host mirror: after a seam
    /// this is the only number that says whether a launch of a given width is
    /// admissible.
    pub(crate) fn installed_rows_cap() -> i32 {
        lib::rows_cap()
    }

    /// The capacity the prefill seam raises the plan to, as latched from the
    /// prepared shape by `prepare_layer` (0 before prepare).
    pub(crate) fn prefill_cap_latched() -> i32 {
        PREFILL_CAP.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The prefill seam: raise the plan capacity to the prefill width, once.
    ///
    /// Contract (the phase-cap state machine owns it, this is the device half):
    ///   * switch off => nothing happens, no line, no lock, no device call;
    ///   * inside a captured region => a named refusal (a reallocation there
    ///     would be recorded as an illegal cudaMalloc);
    ///   * repeat => no-op (idempotent);
    ///   * after the decode seam => a named refusal, because the grow moves
    ///     pointers a captured decode graph holds.
    pub(crate) fn prefill_phase_begin() -> Result<(), String> {
        if !super::phase_cap_on().map_err(|e| e.to_string())? {
            return Ok(());
        }
        if ig_kernels::ep_capture_guard::armed() {
            return Err(format!(
                "EXPERT_TRTLLM_CAP_REFUSED reason=capture_armed phase=prefill ({}: the plan \
                 capacity is reallocated by the prefill seam, which is illegal inside a captured \
                 region; the seam must run before the first prefill forward, outside every \
                 capture)",
                super::PHASE_CAP_SWITCH
            ));
        }
        let mut guard = PHASE
            .lock()
            .map_err(|_| "EXPERT_TRTLLM_CAP_REFUSED reason=phase_poisoned".to_string())?;
        if guard.is_none() {
            let decode = CAP.load(std::sync::atomic::Ordering::Relaxed);
            let prefill = PREFILL_CAP.load(std::sync::atomic::Ordering::Relaxed);
            if decode <= 0 || prefill <= 0 {
                return Err(format!(
                    "EXPERT_TRTLLM_CAP_REFUSED reason=prepare_absent phase=prefill decode_cap={decode} \
                     prefill_cap={prefill} (the plan capacity can only move after `prepare` has run; \
                     nothing was reallocated)"
                ));
            }
            *guard = Some(CapPhaseState::new(decode, prefill, true));
        }
        let st = guard.as_mut().expect("created above");
        let from = st.installed;
        match st.begin_prefill()? {
            CapStep::Noop => Ok(()),
            CapStep::Set(to) => {
                // The C entry device-synchronises, frees the old group and
                // allocates the new one; on failure the library refuses every
                // later call, so the error is fatal by design.
                lib::set_rows_cap(to)?;
                eprintln!(
                    "ds: EXPERT_TRTLLM_CAP_PREFILL from={from} to={to} rows_buf={} max_ctas={} \
                     grew={} ({}={}: prepared at the DECODE capacity so the adopt sequence \
                     equals the no-prefill arm, raised here once, outside any capture, \
                     free-then-alloc so the peak is one plan group)",
                    lib::rows_buf(),
                    lib::max_ctas(),
                    u32::from(to > from),
                    super::PHASE_CAP_SWITCH,
                    1,
                );
                Ok(())
            }
        }
    }

    /// The decode seam: freeze the capacity and report it. Never reallocates.
    ///
    /// The capacity is a high-water mark, so "shrink back before decode" is not
    /// part of the contract: the ecosystem resizes nothing at a phase transition
    /// (vLLM locks its workspace before execution, SGLang/TRT-LLM allocate the
    /// max and index by shape, DeepEP resizes only for elastic-EP), and the part
    /// that actually cost the decode step -- the probe scanning the capacity --
    /// is fixed by shape-indexing it (`probe_scan_rows_buf`). The line below is
    /// the lease's evidence that the seam ran and that no reallocation happened.
    pub(crate) fn decode_phase_begin() -> Result<(), String> {
        if !super::phase_cap_on().map_err(|e| e.to_string())? {
            return Ok(());
        }
        if ig_kernels::ep_capture_guard::armed() {
            return Err(format!(
                "EXPERT_TRTLLM_CAP_REFUSED reason=capture_armed phase=decode ({}: the decode \
                 seam must run before the decode graph is captured)",
                super::PHASE_CAP_SWITCH
            ));
        }
        let mut guard = PHASE
            .lock()
            .map_err(|_| "EXPERT_TRTLLM_CAP_REFUSED reason=phase_poisoned".to_string())?;
        if guard.is_none() {
            // A decode-only lane never calls the prefill seam: the prepared
            // capacity IS the decode capacity, so initialising here is right.
            let decode = CAP.load(std::sync::atomic::Ordering::Relaxed);
            let prefill = PREFILL_CAP.load(std::sync::atomic::Ordering::Relaxed);
            if decode <= 0 || prefill <= 0 {
                return Err(format!(
                    "EXPERT_TRTLLM_CAP_REFUSED reason=prepare_absent phase=decode decode_cap={decode} \
                     prefill_cap={prefill} (the decode seam reports the installed capacity; without \
                     a prepare there is none)"
                ));
            }
            *guard = Some(CapPhaseState::new(decode, prefill, true));
        }
        let st = guard.as_mut().expect("created above");
        let from = st.installed;
        let _ = st.begin_decode();
        let cap = installed_rows_cap();
        let rows_buf = lib::rows_buf();
        let top_k = SHAPE_TOP_K.load(std::sync::atomic::Ordering::Relaxed);
        let experts = SHAPE_EXPERTS.load(std::sync::atomic::Ordering::Relaxed);
        // The probe's scan bound is a function of the rows the LAST plan wrote,
        // never of the installed capacity. Passing the capacity here is what
        // made this line an identity (cap 1024 -> max_ctas_for(1024)*8 = 6368 =
        // rows_buf), which a lease then read as "the clamp did not run" -- the
        // C side clamps with the launch's own rows (dg_trtllm_fp4.cu:1769).
        // Both numbers are printed so the two readings cannot be confused.
        let probe_rows = LAST_ROWS.load(std::sync::atomic::Ordering::Relaxed);
        let scan = super::probe_scan_rows_buf(rows_buf, probe_rows, top_k, experts);
        eprintln!(
            "ds: EXPERT_TRTLLM_CAP_DECODE from={from} to={cap} rows_buf={rows_buf} kept={} \
             probe_rows={probe_rows} probe_scan={scan} phase={:?} (no reallocation: the capacity \
             is a monotone high-water mark; the decode path indexes by shape, and the probe \
             scans the rows the last plan wrote instead of the capacity)",
            u8::from(cap == from),
            st.phase,
        );
        Ok(())
    }

    /// Device bytes one layer's images occupy: GEMM1's A (E x 2I x K/2) plus its
    /// R128c4 scales, and GEMM2's A (E x H x I/2) plus its R128c4 scales. A
    /// re-ordering of the DG arena's bytes, so this is also the extra residency
    /// arming the path costs per layer.
    pub(crate) fn image_bytes(shape: ShapeSpec) -> u64 {
        let e = shape.experts as u64;
        let h = shape.hidden as u64;
        let i = shape.inter as u64;
        let a1 = e * 2 * i * (h / 2);
        let sfa1 = e * 2 * i * (h / 32);
        let a2 = e * h * (i / 2);
        let sfa2 = e * h * (i / 32);
        a1 + sfa1 + a2 + sfa2
    }

    /// Run one layer's expert chain and the (existing) slot-ordered finalize.
    ///
    /// The five device buffers are the merged CSR's one-chain table plus the
    /// library's own plan/activation/output buffers; `out` is the caller's
    /// `[rows, hidden]` f32 accumulator (the step's `moe_out`, or the library
    /// accumulator in the gate arm). Launch-only: no allocation, no readback,
    /// no sync, so a captured step replays it.
    /// What the probe should do for this layer.
    #[derive(Clone, Copy)]
    pub(crate) struct ProbeCfg {
        /// Reduce the real buffers and report them at the step end (default on).
        pub selfcheck: bool,
        /// Also compare the accumulator against `reference` (the DG result).
        pub gate: bool,
        /// This is the PREFILL gate: the reference is the lane's shipped
        /// Q8/dp4a chain (the DG masked chain does not exist at this width) and
        /// the epilogue prints `EXPERT_TRTLLM_PREFILL_GATE` with the top-1
        /// companion. Off for every decode call, so the shipped line and its
        /// population identity are unchanged.
        pub prefill_gate: bool,
    }

    /// The table instrumentation's one-shot hooks (see [`super::TABLE_DUMP_SWITCH`]).
    pub(crate) fn table_dump(
        dg_src_row: *const std::ffi::c_void,
        csr_counts: *const std::ffi::c_void,
        experts: u32,
        rows: u32,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        lib::table_dump(dg_src_row, csr_counts, experts, rows, stream)
    }

    /// Snapshot both sides for the layer that just finished (see
    /// [`super::SNAPSHOT_SWITCH`]).
    pub(crate) fn snap(
        dg_buf: *const std::ffi::c_void,
        rows: u32,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        lib::snap(dg_buf, rows, stream)
    }

    /// True once a snapshot has been recorded for this forward.
    pub(crate) fn snapshot_taken() -> bool {
        SNAP_LAYER.load(std::sync::atomic::Ordering::Relaxed) >= 0
    }

    /// The layer of the previous armed-layer call (-1 until one has run). The
    /// snapshot pairs OUR accumulator and the DG buffer from that previous call, so
    /// both sides belong to the same MoE layer; the very first call has no such
    /// pair and is skipped by name.
    pub(crate) fn snap_prev_layer() -> Option<i32> {
        let v = SNAP_PREV.load(std::sync::atomic::Ordering::Relaxed);
        (v >= 0).then_some(v)
    }

    pub(crate) fn note_snap_prev_layer(layer: i32) {
        SNAP_PREV.store(layer, std::sync::atomic::Ordering::Relaxed);
    }

    /// Record which layer the snapshot belongs to (the one that just finished).
    pub(crate) fn note_snapshot_layer(layer: i32) {
        SNAP_LAYER.store(layer, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn snap_compare(layer: i32) -> Result<bool, String> {
        lib::snap_compare(layer, std::ptr::null_mut())
    }

    /// Dump the ARENA role rows (the strided views `prepare` emits from) so a parity
    /// container can be built that reproduces the kernel image exactly.
    pub(crate) fn dump_arena(experts: u32, dir: &str) -> Result<(), String> {
        let (gate, up, down) = ARENA_ROLES.with(|c| {
            c.borrow()
                .as_ref()
                .map(|v| (v[0], v[1], v[2]))
                .ok_or_else(|| "ARENA_ROLES are not stashed (prepare has not run)".to_string())
        })?;
        let c = std::ffi::CString::new(dir).map_err(|e| e.to_string())?;
        lib::dump_arena(&gate, &up, &down, experts, &c)
    }

    /// Stash the role descriptors `prepare` will be given (host copy, no device work).
    pub(crate) fn note_arena_roles(gate: lib::Role, up: lib::Role, down: lib::Role) {
        ARENA_ROLES.with(|c| *c.borrow_mut() = Some([gate, up, down]));
    }

    pub(crate) fn table_self(stream: *mut std::ffi::c_void) -> Result<(), String> {
        lib::table_self(stream)
    }

    pub(crate) fn table_diff(
        experts: u32,
        rows: u32,
        stream: *mut std::ffi::c_void,
    ) -> Result<bool, String> {
        lib::table_diff(experts, rows, stream)
    }

    /// True on the SECOND armed layer of a forward: by then the DG chain of the
    /// previous layer has left its `src_row` in the region for THIS forward's
    /// routing, so the two tables are comparable. (The routing is identical for
    /// every layer of a step but not necessarily across steps, which is why the
    /// comparison waits one layer instead of using the previous step's table.)
    pub(crate) fn table_diff_due(layer: usize) -> bool {
        static PREV: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let prev = PREV.swap(layer as u32, std::sync::atomic::Ordering::Relaxed);
        let n = if (layer as u32) <= prev {
            COUNT.store(1, std::sync::atomic::Ordering::Relaxed);
            1
        } else {
            COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
        };
        n == 2
    }

    impl ProbeCfg {
        pub(crate) fn any(self) -> bool {
            self.selfcheck || self.gate
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_layer(
        slot: i32,
        rows: u32,
        // `t_cap`: the stride the caller's `dg_src_row` table was built with
        // (the masked capacity on the decode arm, the prepare capacity on the
        // prefill arm). The plan kernel divides it back out of the encoded
        // source rows, so it must match `dev_csr_merged`'s `t_cap` exactly.
        t_cap: u32,
        k: u32,
        ne: u32,
        experts: u32,
        recv: &DeviceBuf,
        bounds: &DeviceBuf,
        ids: &DeviceBuf,
        counts: &DeviceBuf,
        dg_src_row: &DeviceBuf,
        wslot: &DeviceBuf,
        out: &mut DeviceBuf,
        reference: Option<&DeviceBuf>,
        probe: ProbeCfg,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        lib::launch(
            slot,
            recv.ptr(),
            bounds.ptr(),
            ids.ptr(),
            counts.ptr(),
            dg_src_row.ptr(),
            rows,
            t_cap,
            stream,
        )?;
        // The padded bf16 output and the tight source-row table are the
        // library's; the finalize is the SAME slot-ordered weighted accumulate
        // the DG merged arm uses, over the same k slots in the same order, so
        // the add order downstream of the GEMMs is unchanged.
        let rows_buf = lib::rows_buf() as usize;
        let src = DeviceBuf::from_dev_ptr(
            lib::output() as *mut std::ffi::c_void,
            rows_buf * ne as usize * 2,
        );
        let src_row = DeviceBuf::from_dev_ptr(
            lib::src_row() as *mut std::ffi::c_void,
            k as usize * rows as usize * 4,
        );
        dg::accum_rows_slots(out, &src, true, &src_row, wslot, rows, k, ne, stream)?;
        // The probe: kernels only, no readback, so a captured step can carry it.
        // `reset` on the layer that starts the step (the graph replays the same
        // sequence, so layer 0 is that layer on every replay).
        // The shape bookkeeping is UNCONDITIONAL: everything that reads it later
        // (the operand dump, the trace, the epilogue prints) must see the real
        // numbers even when every probe is off. Keeping it inside `probe.any()`
        // made the dump receive rows=0 and therefore ERR_ARG (lease
        // a measured run).
        LAST_ROWS.store(rows, std::sync::atomic::Ordering::Relaxed);
        LAST_HIDDEN.store(ne, std::sync::atomic::Ordering::Relaxed);
        LAST_TOP_K.store(k, std::sync::atomic::Ordering::Relaxed);
        LAST_EXPERTS.store(experts, std::sync::atomic::Ordering::Relaxed);
        // The DECODE gate's flag, overwritten by EVERY call on purpose: that
        // gate must only fire on the very call that computed it. The prefill
        // gate does not use it (see note_prefill_gate_call).
        GATE_LAST.store(probe.gate, std::sync::atomic::Ordering::Relaxed);
        // The PREFILL gate's latch must SURVIVE this call: the gate is armed on
        // ONE layer (the forward's first routed one, see prefill_gate_arms_on)
        // and the rest of the block runs the same chain un-gated, so the epilogue
        // -- which runs after the block's last layer -- still owes the line.
        // Booked on EVERY call
        // (not only probed ones) so the forward boundary is tracked even in an
        // arm with the self-check off; the same "a layer index that does not
        // advance starts a new forward" rule the probe reset below applies.
        note_prefill_gate_call(slot as u32, rows, ne, probe.gate && probe.prefill_gate);
        if probe.any() {
            if probe.gate && reference.is_none() {
                return Err(
                    "EXPERT_TRTLLM_REFUSED: the numeric gate needs the reference accumulator".into(),
                );
            }
            let ref_ptr = reference.map_or(std::ptr::null(), |r| r.ptr());
            COVER_REF.store(ref_ptr as u64, std::sync::atomic::Ordering::Relaxed);
            GATE_GOT_PTR.store(out.ptr() as u64, std::sync::atomic::Ordering::Relaxed);
            GATE_REF_PTR.store(ref_ptr as u64, std::sync::atomic::Ordering::Relaxed);
            // The reset must happen on the FIRST probed layer of a forward --
            // not on layer 0, because this lane may start at a layer index that
            // is not 0 (dense layers come first). A layer index that does not
            // advance marks a new forward, which is also what a graph replay
            // reproduces (the reset is baked into the captured region).
            static PREV_LAYER: std::sync::atomic::AtomicU32 =
                std::sync::atomic::AtomicU32::new(u32::MAX);
            let prev = PREV_LAYER.swap(slot as u32, std::sync::atomic::Ordering::Relaxed);
            let reset = (slot as u32) <= prev;
            lib::probe(
                ref_ptr,
                rows,
                GATE_TOL_ABS,
                GATE_TOL_REL,
                reset,
                stream,
            )?;
        }
        Ok(())
    }

    /// The SELF-CHECK probe: reduce the library's accumulator (which the caller
    /// filled with a SECOND run of the Q8/static chain) against `reference`
    /// (the FIRST run), through the very same probe the trtllm gate uses.
    /// No trtllm launch, no plan, no finalize: if the probe, the reference
    /// buffer or the row layout is wrong, rel_rms will not be ~0 here and the
    /// trtllm number would be meaningless. Measurement only; called from the
    /// prefill selftest branch, one call per layer.
    pub(crate) fn probe_only(
        rows: u32,
        ne: u32,
        reference: &DeviceBuf,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let ref_ptr = reference.ptr();
        COVER_REF.store(ref_ptr as u64, std::sync::atomic::Ordering::Relaxed);
        GATE_GOT_PTR.store(lib::accum() as u64, std::sync::atomic::Ordering::Relaxed);
        GATE_REF_PTR.store(ref_ptr as u64, std::sync::atomic::Ordering::Relaxed);
        LAST_ROWS.store(rows, std::sync::atomic::Ordering::Relaxed);
        LAST_HIDDEN.store(ne, std::sync::atomic::Ordering::Relaxed);
        GATE_LAST.store(true, std::sync::atomic::Ordering::Relaxed);
        // The self-check IS this forward's gated prefill call, so it arms the
        // prefill latch with the shape it compared. Slot 0 because there is one
        // such call per forward and the next forward's first call clears it.
        note_prefill_gate_call(0, rows, ne, true);
        static PREV_LAYER: std::sync::atomic::AtomicU32 =
            std::sync::atomic::AtomicU32::new(u32::MAX);
        // The selftest is one call per layer and has no layer index here; every
        // call starts a fresh population, so the reset is unconditional.
        PREV_LAYER.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        // No trtllm launch runs in the self-check, so the plan's live mask is
        // stale/zero; mark every row live so the probe really compares the two
        // Q8 runs (including the zero padding rows, where both sides are 0).
        lib::row_live_fill(rows, stream)?;
        lib::probe(ref_ptr, rows, GATE_TOL_ABS, GATE_TOL_REL, true, stream)
    }

    /// The step epilogue: ONE readback of the probe and the plan counters, then
    /// the self-check verdict. MUST be called outside every capture (the engine
    /// calls it from the same drain point as the geometry probe).
    /// One host-only line (no device access, so it is legal inside a capture) at
    /// the first armed layer of the first forward: it separates "the branch
    /// never ran in this phase" from "the branch ran and the probes are silent",
    /// which is the ambiguity that made a measured run unreadable.
    /// One host-only line per armed layer: it proves which layers take the
    /// branch, and because a REPLAYED capture makes no host calls at all, the
    /// running `call` count is also the number of host-side forward bodies that
    /// executed (i.e. captures, not steps).
    /// Remember the merged region holding this layer's DG table (capture-legal:
    /// it is a host store, no device call). The epilogue reads it once the last
    /// layer's DG arm has written the table for the last layer's routing.
    pub(crate) fn note_table_region(ptr: *const std::ffi::c_void) {
        TABLE_REGION.store(ptr as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// Mark that this forward shadowed a DG table and its own counts, so the
    /// epilogue knows a comparison is owed.
    pub(crate) fn note_table_pending() {
        TABLE_PENDING.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn note_layer(leg: &str, layer: usize, rows: u32, k: u32, cap: u32, gate: bool) {
        static CALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let call = CALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "ds: EXPERT_TRTLLM_LAYER call={call} leg={leg} layer={layer} rows={rows} k={k} \
             rows_cap={cap} gate={} selfcheck={} (host-only; one line per host-side layer body, \
             so a replayed graph prints nothing)",
            gate as i32,
            selfcheck_on().map(|v| v as i32).unwrap_or(-1),
        );
    }

    /// A receive the lane handed us that does not fit the prepared row bound: one
    /// loud one-shot marker, then the caller's named refusal. The text lives at
    /// module level (`super::too_wide_note_line`) so it is compiled and unit
    /// tested in every build; see there for why the wording is a contract.
    pub(crate) fn note_too_wide(leg: &str, layer: usize, rows: u32, cap: u32) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            eprintln!("{}", super::too_wide_note_line(leg, layer, rows, cap));
        });
    }


    /// The prefill arm's arming witness: one host-only line at the FIRST prefill
    /// block of the process, so a lease log can separate "the switch never fired"
    /// from "the switch fired and the chain was slow/wrong". It prints the three
    /// numbers that must agree with the prepare: the receive rows, the prepared
    /// capacity, and the DG table stride the plan decodes.
    pub(crate) fn note_prefill_layer(layer: usize, rows: u32, cap: u32, t_cap: u32, k: u32) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            eprintln!(
                "ds: EXPERT_TRTLLM_PREFILL_LAYER layer={layer} rows={rows} rows_cap={cap} \
                 t_cap={t_cap} slots={k} selfcheck={} gate={} (the batch lane's prefill block runs \
                 the trtllm-gen FP4 chain: one merged CSR table at the capacity stride, one plan, \
                 GEMM1 gate|up + swiGlu, GEMM2 down, then the shipped slot-ordered accumulate; \
                 gate=1 also ran the shipped Q8/dp4a chain, which stays the step output and the \
                 reference of EXPERT_TRTLLM_PREFILL_GATE)",
                selfcheck_on().map(|v| v as i32).unwrap_or(-1),
                gate_on().map(|v| v as i32).unwrap_or(-1)
            );
        });
    }

    pub(super) fn step_end() -> Result<(), String> {
        let fail = |e: Box<dyn std::error::Error>| e.to_string();
        // The operand dump is independent of SELFCHECK/GATE (lease
        // a measured run ran with SELFCHECK=0 and no gate, so the early
        // return below never let it run).
        if armed().map_err(fail)? {
            if let Some(dir) = super::dump_dir() {
                static DUMPED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !DUMPED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    if let Ok(c) = std::ffi::CString::new(dir.clone()) {
                        let rows = LAST_ROWS.load(std::sync::atomic::Ordering::Relaxed);
                        eprintln!(
                            "ds: OPERAND_DUMP_CALL slot=<library> rows={rows} hidden={} top_k={} \
                             experts={} dir_ptr=0x{:x}",
                            LAST_HIDDEN.load(std::sync::atomic::Ordering::Relaxed),
                            LAST_TOP_K.load(std::sync::atomic::Ordering::Relaxed),
                            LAST_EXPERTS.load(std::sync::atomic::Ordering::Relaxed),
                            c.as_ptr() as usize
                        );
                        if let Err(e) = lib::dump_operands(&c, rows, std::ptr::null_mut()) {
                            eprintln!("ds: OPERAND_DUMP_FAIL dir={dir} {e} (rows={rows}; 0 means the \
                                       shape bookkeeping never ran -- it is unconditional now)");
                        }
                    }
                }
            }
        }
        if !armed().map_err(fail)? || !(selfcheck_on().map_err(fail)? || gate_on().map_err(fail)?) {
            return Ok(());
        }
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let plan = lib::plan_read()?;
        let c = lib::probe_read()?;
        // GATE SELF-CHECK (`IG_EXPERT_TRTLLM_GATE_SELFTEST=1`): both sides of
        // this comparison came from the SAME Q8/static chain (two runs, same
        // live rows), so there is no plan/selfcheck/cover story to tell -- the
        // one thing to read is whether the probe reproduces zero.
        if prefill_gate_armed() && gate_selftest_on().map_err(fail)? {
            // The shape of the gated call, not of the last call of the block:
            // the latch carries the former across the un-gated layers.
            let (rows_last, hidden) = prefill_gate_shape();
            let line = prefill_gate_line(rows_last, hidden, "q8_static_rerun", &c);
            eprintln!("{line}");
            if line.contains("verdict=UNTRUSTWORTHY") {
                return Err(format!(
                    "EXPERT_TRTLLM_PREFILL_GATE_POPULATION rows={rows_last} hidden={hidden} \
                     compared={} gate_rows={} gate_calls={} top1_rows={} (selftest population \
                     identity failed; the probe is not reading the two Q8 runs it was given)",
                    c[1], c[23], c[4], c[39]
                )
                .into());
            }
            return Ok(());
        }
        // The table comparison belongs HERE, not in the layer: it needs a
        // device-to-host copy and a printf, and the layer runs inside the
        // captured region (a measured run: that refused the capture).
        // The same-layer snapshot: the only comparison whose data is taken while
        // both sides are final.
        if snapshot_on().map_err(fail)? && SNAP_LAYER.load(std::sync::atomic::Ordering::Relaxed) >= 0
        {
            static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let layer = SNAP_LAYER.load(std::sync::atomic::Ordering::Relaxed);
                if !lib::snap_compare(layer, std::ptr::null_mut())? {
                    eprintln!(
                        "ds: SNAP_EMPTY step={call} layer={layer} (the DG arm's result was not in the "
                    );
                }
            }
        }
        // The GEMM1 self-dot bisect: one readback of five floats, epilogue-only.
        if trace_on().map_err(fail)? {
            static TRACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !TRACED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let t = lib::selfdot(0, std::ptr::null_mut())?;
                let ratio = if t[1] != 0.0 { t[0] / t[1] } else { f32::NAN };
                eprintln!(
                    "ds: EXPERT_TRTLLM_TRACE_SUM first_expert={} padded_row={} act_row={} \
                     ratio={ratio:.6e} (the per-row EXPERT_TRTLLM_CHAIN_TRACE lines carry the \
                     activation codes/scales and the weight byte/scale; kernel_c1 ~= ref => the \
                     GEMM is faithful to its bytes, so the BYTES are wrong, otherwise the laid-out \
                     descriptors are)",
                    t[5], t[6], t[7]
                );
            }
        }
        if table_dump_on().map_err(fail)? && table_diff_pending() {
            // Shadow the DG table NOW: at this point the region holds the LAST
            // layer's DG arm output, i.e. the same routing the last layer's plan
            // used (per-layer routing means an earlier snapshot is a different
            // router's answer, which is what the 172-difference line was).
            let region = TABLE_REGION.load(std::sync::atomic::Ordering::Relaxed) as *const std::ffi::c_void;
            if !region.is_null() {
                lib::table_dump(
                    region,
                    std::ptr::null(),
                    LAST_EXPERTS.load(std::sync::atomic::Ordering::Relaxed),
                    LAST_ROWS.load(std::sync::atomic::Ordering::Relaxed),
                    std::ptr::null_mut(),
                )?;
            }
            let (experts, rows) = (LAST_EXPERTS.load(std::sync::atomic::Ordering::Relaxed),
                                   LAST_ROWS.load(std::sync::atomic::Ordering::Relaxed));
            static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                let same = lib::table_diff(experts, rows, std::ptr::null_mut())?;
                if !same {
                    return Err(format!(
                        "{} (the plan's src_row table differs from the DG chain's for the same routing; the TABLE_DIFF line above names the first entries)",
                        TABLE_DIFF_REFUSAL
                    )
                    .into());
                }
            }
        }
        // C2's max is a BF16 bit pattern, so widen it before reading it as f32
        // (bits << 16). v1 printed it raw and a perfectly good 1.0 showed up as
        // the "denormal" 2.35e-41 in a measured run.
        let bf16_max = |bits: i64| f32::from_bits(((bits as u32) & 0x7FFF) << 16);
        let f32_max = |bits: i64| f32::from_bits(bits as u32);
        let launch_rows = LAST_ROWS.load(std::sync::atomic::Ordering::Relaxed);
        // The plan-side verdict is a pure function (plan_verdict) so every rule
        // is pinned by a unit test instead of by a lease. Round 3: an
        // all-padding receive -- live_rows == 0 AND pairs == 0, i.e. the router
        // handed this rank no local expert for ANY row of the block -- is LEGAL
        // and is reported as empty_plan=1. Everything the pre-round-3 line
        // called a fault still is one: non-finite anywhere, a non-zero
        // out_of_range, a plan/launch row mismatch, a zero GEMM2 output next to
        // a non-empty plan, and pairs no set of live rows can explain.
        let plan_shape = PlanShape {
            pairs: plan[0],
            out_of_range: plan[6],
            rows_in: plan[7],
            live_rows: plan[8],
            launch_rows,
            top_k: LAST_TOP_K.load(std::sync::atomic::Ordering::Relaxed) as i64,
        };
        let plan_check = plan_verdict(&plan_shape, [c[5], c[12], c[15], c[18]], c[17]);
        eprintln!(
            "ds: EXPERT_TRTLLM_SELFCHECK step={call} rows={} hidden={} plan_rows_in={} \
             plan_live_rows={} plan_pairs={} plan_ctas={} plan_padded={} empty_plan={} \
             plan_calls={} \
             dedup_skips={} out_of_range={} act_nonfinite={} act_zeros={} act_max_code={} \
             sfa_zeros={} sfa_one={} sfa_ff={} sfa_sum={} \
             c1_nonfinite={} c1_zeros={} c1_max_code={} \
             c2_nonfinite={} c2_zeros={} c2_maxabs={:.6e} \
             accum_nonfinite={} accum_zeros={} accum_maxabs={:.6e} probe_calls={}",
            launch_rows,
            g_hidden_hint(),
            plan[7],
            plan[8],
            plan[0],
            plan[2],
            plan[1],
            plan_check.empty_plan as i32,
            plan[4],
            plan[5],
            plan[6],
            c[5],
            c[6],
            c[7],
            c[8],
            c[9],
            c[10],
            c[11],
            c[12],
            c[13],
            c[14],
            c[15],
            c[16],
            bf16_max(c[17]),
            c[18],
            c[19],
            f32_max(c[20]),
            c[21]
        );
        let nonfinite = c[5] + c[12] + c[15] + c[18];
        let mut verdict = if plan_check.fault { "FAIL" } else { "PASS" };
        let why = plan_check.why;
        // Two independent latches, at most one line each:
        //   - the DECODE gate's GATE_LAST: overwritten by EVERY call, so it fires
        //     only on the very call that computed it (unchanged by round 3);
        //   - the PREFILL gate's own latch: armed on the forward's first ROUTED
        //     layer and carried across the un-gated layers of the same block, so
        //     the epilogue that runs after the block's LAST layer still owes its
        //     line.
        let prefill_gate = gate_on().map_err(fail)? && prefill_gate_armed();
        let gate_epilogue = gate_on().map_err(fail)?
            && GATE_LAST.load(std::sync::atomic::Ordering::Relaxed);
        // COVER first: do the two finalizes write the same rows? The samples and
        // rel_rms are only meaningful once the supports match (lease
        // a measured run: dg_zero_frac=0.87 against zero_frac=0.05).
        if gate_epilogue && COVER_REF.load(std::sync::atomic::Ordering::Relaxed) != 0 {
            let reference = COVER_REF.load(std::sync::atomic::Ordering::Relaxed) as *const std::ffi::c_void;
            let rows = LAST_ROWS.load(std::sync::atomic::Ordering::Relaxed);
            let same = lib::cover(reference, rows, LAST_HIDDEN.load(std::sync::atomic::Ordering::Relaxed))?;
            if !same {
                eprintln!(
                    "ds: COVER_MISMATCH step={call} (the armed finalize writes rows the DG chain leaves "
                );
            }
        }
        // STEP_SAMPLES: eight channels of the first live row, both sides, plus the
        // zero share of each. One line classifies the difference: a constant ratio
        // is a scale, a shuffle is a row/column permutation, scattered values with
        // mixed signs mean the dot product itself differs.
        if gate_epilogue {
            let sample_row = c[27];
            let mut samples: Vec<String> = Vec::new();
            for i in 0..8usize {
                let packed = c[28 + i] as u64;
                let armed = f32::from_bits((packed >> 32) as u32);
                let dg = f32::from_bits((packed & 0xFFFF_FFFF) as u32);
                let ratio = if dg != 0.0 { armed / dg } else { f32::NAN };
                samples.push(format!("({i},{dg:.6e},{armed:.6e},{ratio:.4e})"));
            }
            let compared = c[1].max(1) as f64;
            eprintln!(
                "ds: STEP_SAMPLES n=8 row={sample_row} first=[{}] zero_frac={:.6e} dg_zero_frac={:.6e}",
                samples.join(" "),
                c[36] as f64 / compared,
                c[37] as f64 / compared
            );
        }
        // Step-wide divergence of the armed expert output from the DG chain's, over
        // every probed layer and every live row of the step. This is the number
        // that decides whether the armed output is USABLE (the per-layer gate line
        // is the same quantity per layer); it needs no dot-product reference and no
        // second run, because the gate arm computes both.
        if gate_epilogue {
            let hidden = g_hidden_hint() as i64;
            let rows = LAST_ROWS.load(std::sync::atomic::Ordering::Relaxed) as i64;
            let d2 = f32::from_bits((c[24] as u64 & 0xFFFF_FFFF) as u32) as f64;
            let b2 = f32::from_bits((c[25] as u64 & 0xFFFF_FFFF) as u32) as f64;
            let rel = if b2 > 0.0 { (d2 / b2).sqrt() } else { f64::INFINITY };
            eprintln!(
                "ds: STEP_DIVERGE step={call} layers={} rows={rows} hidden={hidden} \
                 elements={} rel_rms={rel:.6e} max_abs={:.6e} argmax_comparable=0 \
                 (the gate arm keeps the DG result as the step output, so the logits are the DG's \
                 by construction; the armed output's usability is this rel_rms, and the A/B's ids \
                 comparison is what answers it end to end)",
                c[4],
                c[1],
                f32_max(c[0])
            );
        }
        // Either latch can owe a line here. The prefill one is checked first and
        // the two are exclusive: with the prefill arm on, the decode gate is
        // disabled by design (EXPERT_TRTLLM_GATE_SCOPE), so gate_epilogue is
        // false on the decode forwards.
        if gate_epilogue || prefill_gate {
            if prefill_gate {
                // ---- the PREFILL gate -------------------------------------------------
                // One forward of the batch prefill block, reference = the shipped
                // Q8/dp4a static chain (the DG masked chain has no 1024-row form).
                // The step output is the REFERENCE, so this line measures the drift
                // without touching any token the run produces.
                //
                // The shape is the GATED call's, not the last call of the block's:
                // the latch carries it across the un-gated layers. That is also why
                // the population test here is the gated layer's scope and not the
                // decode identity: only rows with a LOCAL expert are compared (that
                // same block's last layer mapped 554 of 1024 in lease
                // a measured run), so gate_rows == gate_calls * rows cannot
                // hold and must not be asked for.
                let (rows_last, hidden) = prefill_gate_shape();
                let line = prefill_gate_line(rows_last, hidden, "trtllm_accum", &c);
                eprintln!("{line}");
                if !prefill_population_ok(rows_last, hidden, &c) {
                    // Same rule as the decode gate: a ratio over an unknown
                    // population is not a measurement.
                    return Err(format!(
                        "EXPERT_TRTLLM_PREFILL_GATE_POPULATION rows={rows_last} hidden={hidden} \
                         compared={} gate_rows={} gate_calls={} top1_rows={} \
                         (prefill population identity failed; no verdict is reported)",
                        c[1], c[23], c[4], c[39]
                    )
                    .into());
                }
                // A numeric FAIL is REPORTED, not raised: the gate arm's step
                // output is the reference, so aborting would only discard the
                // measurement (and the next decode step's gate). The self-check
                // above still fails the lease on a non-finite/empty path.
            } else {
                // Population identity FIRST: the ratio is only meaningful if the
                // denominator is exactly the elements the kernel looked at.
                //   compared  == gate_rows * hidden   (per-element tally vs rows)
                //   gate_rows == gate_calls * rows    (rows per call are uniform in
                //                                      one forward; the reset makes
                //                                      a forward the unit)
                let hidden = g_hidden_hint() as i64;
                let rows_last = LAST_ROWS.load(std::sync::atomic::Ordering::Relaxed) as i64;
                let gate_rows = c[23];
                let gate_calls = c[4];
                let compared = c[1];
                let population_ok = compared == gate_rows.saturating_mul(hidden)
                    && gate_rows == gate_calls.saturating_mul(rows_last)
                    && gate_calls > 0;
                let d2 = f32::from_bits((c[24] as u64 & 0xFFFF_FFFF) as u32) as f64;
                let b2 = f32::from_bits((c[25] as u64 & 0xFFFF_FFFF) as u32) as f64;
                let rel_rms = if b2 > 0.0 { (d2 / b2).sqrt() } else { f64::INFINITY };
                let over = c[3];
                let frac = if compared > 0 {
                    over as f64 / compared as f64
                } else {
                    0.0
                };
                let gverdict = if !population_ok {
                    "UNTRUSTWORTHY"
                } else if rel_rms <= GATE_REL_RMS_MAX {
                    "PASS"
                } else {
                    "FAIL"
                };
                eprintln!(
                    "ds: EXPERT_TRTLLM_GATE step={call} rows={rows_last} hidden={hidden} \
                     plan_rows_in={} plan_live_rows={} plan_pairs={} plan_padded={} gate_calls={gate_calls} \
                     gate_rows={gate_rows} skipped_rows={} compared={compared} max_abs={:.6e} exact={} \
                     within={} over={over} over_fraction={frac:.6e} rel_rms={rel_rms:.6e} \
                     rel_rms_max={GATE_REL_RMS_MAX:.1e} population_ok={} \
                     got=armed_finalize ref=DG_moe_out got_ptr=0x{:x} ref_ptr=0x{:x} verdict={gverdict}",
                    plan[7],
                    plan[8],
                    plan[0],
                    plan[1],
                    c[26],
                    f32_max(c[0]),
                    c[2],
                    c[22],
                    population_ok as i32,
                    GATE_GOT_PTR.load(std::sync::atomic::Ordering::Relaxed),
                    GATE_REF_PTR.load(std::sync::atomic::Ordering::Relaxed),
                );
                if !population_ok {
                    // Loud, because a ratio over an unknown population is exactly
                    // the failure mode that produced three wrong readings in a row.
                    return Err(format!(
                        "EXPERT_TRTLLM_GATE_POPULATION step={call} compared={compared} \
                         gate_rows={gate_rows} gate_calls={gate_calls} rows={rows_last} hidden={hidden} \
                         (compared != gate_rows*hidden or gate_rows != gate_calls*rows: the ratio is \
                         not over a known population, so no verdict is reported)"
                    )
                    .into());
                }
                if gverdict == "FAIL" {
                    verdict = "FAIL";
                }
            }
        } else if gate_on().map_err(fail)? && super::prefill_on().map_err(fail)? {
            // NEITHER latch fired with the prefill arm and its gate both armed:
            // this forward reached the epilogue without a routed layer, so the
            // gate that was supposed to measure it ran nowhere. The old code said
            // nothing at all here, which is why "GATE=1 printed nothing" read as
            // "the gate is unmeasured" for two rounds. One named line per process
            // (the decode forwards of the same arm land here on every step and
            // must not flood the log), carrying the shape the epilogue saw so the
            // reader can tell a dense-only forward from a forward the gate missed.
            static GAP: std::sync::Once = std::sync::Once::new();
            GAP.call_once(|| {
                eprintln!(
                    "ds: EXPERT_TRTLLM_PREFILL_GATE_GAP step={call} reason=no_routed_layer \
                     rows={} hidden={} gate_calls={} (IG_EXPERT_TRTLLM_PREFILL=1 and \
                     IG_EXPERT_TRTLLM_GATE=1 are armed, but no layer reached the prefill branch \
                     since the last forward boundary, so this forward owes no \
                     EXPERT_TRTLLM_PREFILL_GATE line; if the prefill section itself printed this \
                     once, the gate is aiming at a layer the block never routes)",
                    LAST_ROWS.load(std::sync::atomic::Ordering::Relaxed),
                    g_hidden_hint(),
                    c[4]
                );
            });
        }
        let why = if verdict == "FAIL" { why } else { String::new() };
        eprintln!("ds: EXPERT_TRTLLM_SELFCHECK_{verdict} step={call} reason=[{why}]");
        if verdict == "FAIL" {
            return Err(format!(
                "EXPERT_TRTLLM_SELFCHECK_FAIL step={call} nonfinite={nonfinite} \
                 c2_maxabs={:.6e} plan_pairs={} dedup_skips={} out_of_range={} \
                 (the armed expert path produced a non-finite or empty result; the \
                 EXPERT_TRTLLM_SELFCHECK line above says which buffer broke: act_* = the \
                 quantiser, c1_* = GEMM1, c2_* = GEMM2, plan_*/out_of_range = the plan)"
                ,
                f32::from_bits(((c[17] as u32) & 0x7FFF) << 16),
                plan[0],
                plan[5],
                plan[6]
            )
            .into());
        }
        Ok(())
    }

    /// Device view of the library's f32 accumulator: the gate arm's destination
    /// so the step's own `moe_out` keeps the DG result.
    pub(crate) fn accum_view(rows: u32, ne: u32) -> DeviceBuf {
        DeviceBuf::from_dev_ptr(
            lib::accum() as *mut std::ffi::c_void,
            rows as usize * ne as usize * 4,
        )
    }

    /// One startup line with the audit the library returned for the first
    /// prepared layer, followed by the residency note.
    pub(crate) fn report(audit: &lib::Audit, shape: ShapeSpec, layers: usize) {
        let view = DsAuditView::from_library(audit, &lib::Shape {
            abi_version: lib::ABI_VERSION,
            experts: shape.experts,
            hidden: shape.hidden,
            inter: shape.inter,
            top_k: shape.top_k,
            rows_cap: shape.rows_cap,
        });
        super::report_armed(&view, layers);
        let bytes = image_bytes(shape) * layers as u64;
        eprintln!(
            "ds: EXPERT_TRTLLM_RESIDENCY layers={layers} images={:.1} MiB/rank (a re-ordering of \
             the DG arena's bytes: the DG arena stays resident for the A/B baseline and the gate, \
             so arming this path doubles the rank's expert residency)",
            bytes as f64 / (1024.0 * 1024.0)
        );
    }
}
