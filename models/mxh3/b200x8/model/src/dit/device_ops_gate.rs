//! P6.1 step 6h -- the per-op device-vs-host numeric gate.
//!
//! # Why this module exists
//!
//! The first real B200 run of the single-card device gate (broker job
//! `20260926-235008-6306`, logged in `logs/step6g-first-host-vs-device-numbers.log`)
//! completed the device DiT forward and disagreed with the host far beyond any
//! rounding story:
//!
//! ```text
//! video  max_abs=4.188072e+00  ratio_to_host_max=6.785e-01  bad=96/192
//! audio  max_abs=3.176690e+00  ratio_to_host_max=6.180e-01  bad=64/64
//! ```
//!
//! A `ratio_to_host_max` of 0.68 means the difference is the same order as full
//! scale. That is a STRUCTURAL disagreement, and the design already froze,
//! for every op of the device surface, that the syntax baseline is this lane's own
//! host implementation and the truth gate is "same input, diff against the host".
//! The end-to-end gate alone cannot say WHICH operator diverges, and guessing is
//! forbidden. This module is the missing instrument: one
//! deterministic comparison per device op, one printed line each, so the machine
//! log localizes the disagreement to an operator instead of to "the forward".
//!
//! # The comparison
//!
//! Each arm builds a small deterministic host input (the same `h3rand` stream the
//! rest of this lane uses), runs the DEVICE op on the exact bytes the device path
//! would hand it (`host_bf16_bytes` / `host_f32_bytes` / `host_i64_bytes`), runs
//! the HOST baseline on the same values, and reports `max_abs` plus
//! `rel = max_abs / max|host|`:
//!
//! * `bf16` arms compare the device's bf16 output widened back to f32 against the
//!   host baseline's f32 value ROUNDED through [`dtype::round_bf16`], because the
//!   device op stores its result in bf16 -- that rounding is part of the device
//!   semantics (the design records the four extra round points), not an
//!   error to be graded away;
//! * `f32` arms compare raw f32.
//!
//! # The provisional bound (READ THIS BEFORE CHANGING IT)
//!
//! [`PROVISIONAL_REL_BOUND`] is NOT a decided per-op bound. It exists only to catch
//! a GROSS error (an argument-order seam, a wrong reduction axis, a skipped pass)
//! while the instrument is being brought up. The real per-op bounds must be set
//! from the numbers THIS gate prints on the machine, in a later step, and recorded
//! in the design. Nothing here weakens an existing gate.
//!
//! # The mutation arm
//!
//! One arm is deliberately WRONG so the instrument is proven load-bearing: the
//! device `modulate_scale_shift_bf16` is called with `(shift, scale)` -- the HOST
//! argument order -- instead of the device's `(scale, shift)` (seam
//! 1, the seam that "would not fail loudly"). The arm asserts the comparison
//! moves past the bound. The companion non-ignored test
//! [`the_comparator_flags_a_swapped_scale_shift_host_reference`] proves the same
//! comparator flags a swapped reference without any device, so the detection logic
//! itself is covered on a CPU host.
//!
//! # Coverage, stated explicitly (and one earlier claim corrected)
//!
//! Every device op the DiT forward uses is compared here, `attention_packed_bf16`
//! included. The attention arm exists because the earlier claim in this file that
//! the entry "already has its own machine gate" was FALSE: P3.2-p and the
//! dense/causal closure self-tests drive `mxh3_fmha_attention_f32`, the
//! HOST-PACKING entry (host f32 q/k/v, host packing, two `cudaMemcpy`s), while the
//! DiT device forward calls `mxh3_fmha_attention_bf16_packed`, the DEVICE-POINTER
//! entry, which had never been numerically validated by anything. That gap is one
//! of the reasons a real defect escaped detection
//! (the step 6j root-cause log), and this arm is what closes
//! it: the device-pointer entry is compared against the pure host reference
//! `dit::attention::sdpa_varlen(SegmentMask::None)` on the same PackedQkv input,
//! at one small closure-supported geometry (56 heads, head_dim 128, dense).
//!
//! This module does not touch `models/mxh3/b200x8/ig-kernels/**` or `crates/**`: an op that
//! disagreed BY CONSTRUCTION would be fixed there, as a separate reported step, not
//! by relaxing this gate.
//!
//! Everything here is CPU-side design plus one `#[ignore]`d device test. NO DEVICE
//! COMPARISON HAS RUN ON THE AUTHORING HOST -- the prebuilt FMHA closure cannot be
//! linked there (GCC 11+ libstdc++, `cuda/fmha-kernels/PROVENANCE.md:43`) and there
//! is no GPU. Run it on the machine with:
//!
//! ```text
//! cargo test -p mxh3-engine --features fmha-closure,cuda-exec -- \
//!     --ignored --nocapture device_ops_match_the_host_baseline_op_by_op
//! ```

#![cfg(test)]
// The arms are written as explicit `[row, col]` index arithmetic, exactly the shape
// the device op sees; a slice iterator would hide the layout this gate checks.
#![allow(clippy::needless_range_loop)]

use mxh3_kernels::fmha::FmhaMask;
use mxh3_kernels::ops::{DeviceBuf, Ops};

use crate::dit::device_tables::{
    bytes_to_f32, host_bf16_bytes, host_f32_bytes, host_i32_bytes, host_i64_bytes, packed_qkv_view,
    rope_cos_sin_tables, PackedQkvSection,
};
use crate::dit::forward_device::attention_probe;
use crate::dit::{adaln, attention, block, dtype, norm, rope, sp};

/// The provisional relative gate. See the module doc: this is deliberately loose
/// and is NOT the per-op bound -- the real bounds come from the printed numbers.
const PROVISIONAL_REL_BOUND: f64 = 1e-2;

/// The attention SUB-PATH gate's relative bound, now MEASURED rather than provisional.
///
/// First derivation (2026-09-27, step 6n): the end-to-end arm that changes only the host stream
/// to bf16 is `6.539e-02` absolute on a host max of `6.172` (P4.4-k; the H3 development
/// plan), i.e. `rel = 1.06e-02`. The sub-path has bf16 storage on BOTH sides and
/// differs only in WHERE it rounds (the design's four extra round points) plus
/// reduction order, so a gap at or below one full bf16-stream change is a rounding story, not an
/// addressing defect. That is why the first, deliberately loose bound was `2e-2`.
///
/// Tightened (2026-09-27, step 6u) from three independent leases whose numbers are BIT-IDENTICAL
/// (`logs/step6u-subpath-bound-tightened.log`; jobs `20260927-024034-6437`, `20260927-083350-3814`
/// and the dev7 run before them):
///   * `attention_subpath.packed` rel = `1.136364e-03`, max_abs = `1.562500e-02`;
///   * `attention_subpath.out`    rel = `4.672897e-03`, max_abs = `5.000000e-01`;
///   * the 6j mutation arms       rel = `1.171591e+00` / `3.463785e+00`.
///
/// `1e-2` is 2.14x above the largest measured correct arm and 117x below the smaller mutation,
/// and it is the same scale as the per-op `PROVISIONAL_REL_BOUND` (which is itself derived from
/// the same measured yardstick). The design's rule is "record, then tighten": the record
/// now exists and is reproducible, so the loose provisional bound is retired.
/// [`PROVISIONAL_REL_BOUND`] is still deliberately NOT changed: it keeps gating the existing
/// per-op arms exactly as before.
const ATTENTION_SUBPATH_REL_BOUND: f64 = 1e-2;

/// Fixed, tiny shapes so one lease runs the whole surface.
const ROWS: usize = 3;
const WIDTH: usize = 4;
const IN: usize = 4;
const OUT: usize = 5;
const FFN: usize = 3;
const HEADS: usize = 2;
const HEAD_DIM: usize = 8;
/// `rope_rot_dim() == 6 * inv_freq_len`; one entry gives `rot_dim = 6`.
const INV_FREQ_LEN: usize = 1;
const ROT_DIM: usize = 6 * INV_FREQ_LEN;
const TABLE_ROWS: usize = 2;
const SRC_ROWS: usize = 4;
const EPS: f64 = 1e-5;

/// The ONE attention geometry the device-pointer arm runs: 56 heads and head_dim
/// 128 are the P3.1 probe's Case A and the only widths the closure has kSM_100
/// cubins for that the DiT uses. Two short documents keep
/// the host reference cheap inside a lease.
const ATTN_HEADS: usize = 56;
const ATTN_HEAD_DIM: usize = 128;
const ATTN_DOC_LENS: [usize; 2] = [32, 16];

/// `max_abs` and the relative figure `max_abs / max|host|`.
#[derive(Debug)]
struct Gap {
    max_abs: f64,
    rel: f64,
}

/// Round a host values through bf16, the storage the device path uses.
fn to_bf16(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| dtype::round_bf16(*value))
        .collect()
}

/// The positional `max_abs` and relative gap of `got` against `want`.
///
/// A NaN difference is reported as an infinite gap rather than being dropped by
/// `f64::max`, so a NaN can never read as "small".
fn gap(got: &[f32], want: &[f32]) -> Gap {
    assert_eq!(
        got.len(),
        want.len(),
        "per-op gate: device returned {} values, host baseline has {}",
        got.len(),
        want.len()
    );
    let denom = want.iter().fold(0.0f64, |m, v| m.max(v.abs() as f64));
    let mut max_abs = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        let d = (*g as f64 - *w as f64).abs();
        max_abs = if d.is_nan() {
            f64::INFINITY
        } else {
            max_abs.max(d)
        };
    }
    Gap {
        max_abs,
        rel: max_abs / denom.max(f64::MIN_POSITIVE),
    }
}

/// The one print per op. The shape, the host baseline symbol, `max_abs` and the
/// relative figure are the point of this instrument, so they are all on the line.
fn print_arm(tag: &str, op: &str, shape: &str, host: &str, g: &Gap, verdict: &str) {
    println!(
        "{tag:<16} op={op:<26} shape={shape:<26} host={host:<44} \
         max_abs={:.6e} rel={:.6e} bound={:.0e} {verdict}",
        g.max_abs, g.rel, PROVISIONAL_REL_BOUND
    );
}

/// Accumulates the per-op verdicts so one bad op does not stop the rest of the
/// scan: the machine log must name every diverging operator in one run.
#[derive(Default)]
struct Gate {
    failures: Vec<String>,
}

impl Gate {
    /// One op judged against the provisional bound.
    fn gated<F>(&mut self, op: &str, shape: &str, host: &str, arm: F)
    where
        F: FnOnce() -> Result<Gap, String>,
    {
        match arm() {
            Ok(g) => {
                let pass = g.rel <= PROVISIONAL_REL_BOUND;
                print_arm(
                    "GATED",
                    op,
                    shape,
                    host,
                    &g,
                    if pass { "pass" } else { "FAIL" },
                );
                if !pass {
                    self.failures.push(format!("{op} rel={:.3e}", g.rel));
                }
            }
            Err(reason) => {
                println!("GATED op={op} shape={shape} host={host} device-error={reason}");
                self.failures.push(format!("{op}: {reason}"));
            }
        }
    }

    /// A comparison that is RECORDED but not gated, because the divergence is the
    /// known fp64-vs-f32 accumulation band the design already names.
    fn known_different<F>(&mut self, op: &str, shape: &str, host: &str, arm: F)
    where
        F: FnOnce() -> Result<Gap, String>,
    {
        match arm() {
            Ok(g) => print_arm("KNOWN-DIFFERENT", op, shape, host, &g, "ungated"),
            Err(reason) => {
                println!("KNOWN-DIFFERENT op={op} shape={shape} host={host} device-error={reason}");
                self.failures.push(format!("{op}: {reason}"));
            }
        }
    }

    /// A deliberately wrong arm: it MUST move past the bound, or the instrument is
    /// not load-bearing.
    fn mutation<F>(&mut self, op: &str, shape: &str, host: &str, arm: F)
    where
        F: FnOnce() -> Result<Gap, String>,
    {
        match arm() {
            Ok(g) => {
                let detected = g.rel > PROVISIONAL_REL_BOUND;
                print_arm(
                    "MUTATION",
                    op,
                    shape,
                    host,
                    &g,
                    if detected { "DETECTED" } else { "NOT-DETECTED" },
                );
                if !detected {
                    self.failures
                        .push(format!("mutation not detected: {op} rel={:.3e}", g.rel));
                }
            }
            Err(reason) => {
                println!("MUTATION op={op} shape={shape} host={host} device-error={reason}");
                self.failures.push(format!("mutation {op}: {reason}"));
            }
        }
    }

    fn finish(self) -> Vec<String> {
        self.failures
    }
}

// ---- device buffer helpers ---------------------------------------------------

fn alloc_f32(ops: &Ops, values: &[f32], what: &str) -> Result<DeviceBuf, String> {
    let buf = ops
        .alloc(values.len() * 4)
        .map_err(|reason| format!("{what}: alloc: {reason}"))?;
    ops.upload(&buf, &host_f32_bytes(values))
        .map_err(|reason| format!("{what}: upload: {reason}"))?;
    Ok(buf)
}

/// Upload host f32 values as bf16. `host_bf16_bytes` rounds first (contract C4),
/// so passing already-rounded values is idempotent and passing raw values gives
/// the device exactly what the device path would.
fn alloc_bf16(ops: &Ops, values: &[f32], what: &str) -> Result<DeviceBuf, String> {
    let buf = ops
        .alloc(values.len() * 2)
        .map_err(|reason| format!("{what}: alloc: {reason}"))?;
    ops.upload(&buf, &host_bf16_bytes(values))
        .map_err(|reason| format!("{what}: upload: {reason}"))?;
    Ok(buf)
}

fn alloc_i64(ops: &Ops, values: &[i64], what: &str) -> Result<DeviceBuf, String> {
    let buf = ops
        .alloc(values.len() * 8)
        .map_err(|reason| format!("{what}: alloc: {reason}"))?;
    ops.upload(&buf, &host_i64_bytes(values))
        .map_err(|reason| format!("{what}: upload: {reason}"))?;
    Ok(buf)
}

fn alloc_i32(ops: &Ops, values: &[i32], what: &str) -> Result<DeviceBuf, String> {
    let buf = ops
        .alloc(values.len() * 4)
        .map_err(|reason| format!("{what}: alloc: {reason}"))?;
    ops.upload(&buf, &host_i32_bytes(values))
        .map_err(|reason| format!("{what}: upload: {reason}"))?;
    Ok(buf)
}

fn blank(ops: &Ops, bytes: usize, what: &str) -> Result<DeviceBuf, String> {
    ops.alloc(bytes)
        .map_err(|reason| format!("{what}: alloc: {reason}"))
}

fn read_f32(ops: &Ops, buf: &DeviceBuf, what: &str) -> Result<Vec<f32>, String> {
    ops.sync()
        .map_err(|reason| format!("{what}: sync: {reason}"))?;
    let mut bytes = vec![0u8; buf.bytes()];
    ops.download(&mut bytes, buf)
        .map_err(|reason| format!("{what}: download: {reason}"))?;
    Ok(bytes_to_f32(&bytes))
}

fn read_bf16(ops: &Ops, buf: &DeviceBuf, count: usize, what: &str) -> Result<Vec<f32>, String> {
    ops.sync()
        .map_err(|reason| format!("{what}: sync: {reason}"))?;
    let mut bytes = vec![0u8; count * 2];
    ops.download(&mut bytes, buf)
        .map_err(|reason| format!("{what}: download: {reason}"))?;
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| f32::from_bits((u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16))
        .collect())
}

/// An identity weight matrix, used to make the host `linear` produce its BIAS TERM
/// alone (`x @ I^T + bias == x + bias`), which is the host baseline
/// for `add_row_broadcast_*`.
fn identity(width: usize) -> Vec<f32> {
    let mut weight = vec![0.0f32; width * width];
    for i in 0..width {
        weight[i * width + i] = 1.0;
    }
    weight
}

fn modulation_inputs() -> (Vec<f32>, Vec<f32>, Vec<i64>) {
    let scale = to_bf16(&crate::h3rand::h3_rand_f32(
        "gate.modulate.scale",
        TABLE_ROWS * WIDTH,
    ));
    let shift = to_bf16(&crate::h3rand::h3_rand_f32(
        "gate.modulate.shift",
        TABLE_ROWS * WIDTH,
    ));
    let indices: Vec<i64> = (0..ROWS).map(|r| (r % TABLE_ROWS) as i64).collect();
    (scale, shift, indices)
}

// ---- the comparator's own proof, no device -----------------------------------

/// The comparator must flag the seam-1 argument swap and must not flag the correct
/// order. This is pure: it runs on a CPU host and proves the detection the ignored
/// device mutation arm relies on.
#[test]
fn the_comparator_flags_a_swapped_scale_shift_host_reference() {
    let x = to_bf16(&crate::h3rand::h3_rand_f32(
        "gate.comparator.x",
        ROWS * WIDTH,
    ));
    let (scale, shift, indices) = modulation_inputs();

    let mut want = x.clone();
    block::modulate_scale_shift(&mut want, ROWS, WIDTH, &shift, &scale, &indices);
    let want = to_bf16(&want);

    // The seam-1 trap: the HOST order is `(shift, scale)`, so passing `(scale,
    // shift)` into the host signature is exactly what a device call site holding
    // the host order would do to the device op.
    let mut swapped = x.clone();
    block::modulate_scale_shift(&mut swapped, ROWS, WIDTH, &scale, &shift, &indices);
    let swapped = to_bf16(&swapped);

    let correct = gap(&want, &want);
    let wrong = gap(&swapped, &want);
    println!(
        "PURE-COMPARATOR correct_rel={:.6e} swapped_rel={:.6e} bound={:.0e}",
        correct.rel, wrong.rel, PROVISIONAL_REL_BOUND
    );
    assert!(
        correct.rel <= PROVISIONAL_REL_BOUND,
        "the correct reference must not be flagged"
    );
    assert!(
        wrong.rel > PROVISIONAL_REL_BOUND,
        "the comparator must flag the seam-1 host-order swap"
    );
}

/// Count the elements whose f32 bit patterns differ. `layer_norm_bf16`'s device
/// contract pins ONE formula only if the three host baselines are bit-identical,
/// so this is the strictest possible comparison and it is used as such.
fn bit_mismatches(got: &[f32], want: &[f32]) -> usize {
    assert_eq!(
        got.len(),
        want.len(),
        "host baseline comparison: left has {} values, right has {}",
        got.len(),
        want.len()
    );
    got.iter()
        .zip(want.iter())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

/// P13/G9, the layer-norm contract's own precondition (frozen op-surface contract,
/// write order step 1a). The contract's claim that the three host
/// `layer_norm_last_dim` implementations share one f64 formula is a READ
/// conclusion, and a read conclusion is not
/// evidence. This test executes all three on the same deterministic input and
/// compares f32 bit patterns:
///
/// * `vae::vit3d::layer_norm_last_dim` (the T1 authority for the new op);
/// * `vae::dac::layer_norm_last_dim`;
/// * `encoder::vision::layer_norm_last_dim(..., f32_accumulate = false)`.
///
/// `encoder::vision`'s `f32_accumulate = true` branch is a DIFFERENT arithmetic
/// band (f32 accumulation, the `fp64_accum = false` arm of the device op) and is
/// reported on its own line, never merged into the bit-for-bit verdict.
///
/// If the three do NOT agree, the contract's "pin one formula" decision is wrong
/// and this test going red is the finding, not a test to adjust.
#[test]
fn the_three_host_layer_norm_baselines_agree_bit_for_bit() {
    // Two shapes: the contract's G9 geometry, plus a wider row where a different
    // accumulation association would have a chance to show up.
    for (rows, width) in [(3usize, 4usize), (5, 17)] {
        let x = crate::h3rand::h3_rand_f32("gate.layer_norm_host.x", rows * width);
        let w = crate::h3rand::h3_rand_f32("gate.layer_norm_host.w", width);
        let b = crate::h3rand::h3_rand_f32("gate.layer_norm_host.b", width);

        let vit3d = crate::vae::vit3d::layer_norm_last_dim(&x, rows, width, &w, Some(&b), EPS)
            .expect("vae::vit3d host baseline");
        let dac = crate::vae::dac::layer_norm_last_dim(&x, rows, width, &w, &b, EPS)
            .expect("vae::dac host baseline");
        let vision_f64 = crate::encoder::vision::layer_norm_last_dim(
            &x,
            rows as i64,
            width as i64,
            &w,
            Some(&b),
            EPS,
            false,
        );
        let vision_f32 = crate::encoder::vision::layer_norm_last_dim(
            &x,
            rows as i64,
            width as i64,
            &w,
            Some(&b),
            EPS,
            true,
        );

        let vit3d_vs_dac = bit_mismatches(&vit3d, &dac);
        let vit3d_vs_vision = bit_mismatches(&vit3d, &vision_f64);
        let dac_vs_vision = bit_mismatches(&dac, &vision_f64);
        let f32_vs_f64 = bit_mismatches(&vision_f32, &vision_f64);
        let f32_gap = gap(&vision_f32, &vision_f64);
        println!(
            "HOST-THREE-WAY rows={rows} width={width} eps={EPS:.1e} \
             vit3d_vs_dac_bits={vit3d_vs_dac} vit3d_vs_vision_bits={vit3d_vs_vision} \
             dac_vs_vision_bits={dac_vs_vision} f64_all_equal={} \
             f32_accum_differs_from_f64_bits={f32_vs_f64} \
             f32_accum_max_abs={:.6e} f32_accum_rel={:.6e}",
            vit3d_vs_dac == 0 && vit3d_vs_vision == 0 && dac_vs_vision == 0,
            f32_gap.max_abs,
            f32_gap.rel
        );

        assert_eq!(
            vit3d_vs_dac, 0,
            "vae::vit3d and vae::dac layer_norm_last_dim are NOT bit-identical at [{rows},{width}]"
        );
        assert_eq!(
            vit3d_vs_vision, 0,
            "vae::vit3d and encoder::vision layer_norm_last_dim (f64) are NOT bit-identical at [{rows},{width}]"
        );
        assert_eq!(
            dac_vs_vision, 0,
            "vae::dac and encoder::vision layer_norm_last_dim (f64) are NOT bit-identical at [{rows},{width}]"
        );
    }
}

/// The `layer_norm_bf16` mutation arm drops the op's bias. It can only run on a device
/// lease, so the SAME deterministic input is compared here with a host reference that drops
/// the bias against the host reference that keeps it. The two host references are the
/// authority (`vae::vit3d::layer_norm_last_dim`, the T1 baseline), so this is a pure proof
/// that the dropped-bias defect is detectable at all; the device arm above then carries the
/// same defect through the real kernel. If this gap did not clear the bound, the device
/// mutation arm would be NOT-DETECTED and the instrument would not be load-bearing.
#[test]
fn the_comparator_flags_a_dropped_layer_norm_bias_reference() {
    let x = to_bf16(&crate::h3rand::h3_rand_f32(
        "gate.layer_norm.x",
        ROWS * WIDTH,
    ));
    let w = to_bf16(&crate::h3rand::h3_rand_f32("gate.layer_norm.w", WIDTH));
    let b = to_bf16(&crate::h3rand::h3_rand_f32("gate.layer_norm.b", WIDTH));
    let zero = vec![0.0f32; WIDTH];
    let with_bias = to_bf16(
        &crate::vae::vit3d::layer_norm_last_dim(&x, ROWS, WIDTH, &w, Some(&b), EPS)
            .expect("vae::vit3d host baseline"),
    );
    let without_bias = to_bf16(
        &crate::vae::vit3d::layer_norm_last_dim(&x, ROWS, WIDTH, &w, Some(&zero), EPS)
            .expect("vae::vit3d host baseline"),
    );

    let correct = gap(&with_bias, &with_bias);
    let dropped = gap(&without_bias, &with_bias);
    println!(
        "PURE-COMPARATOR layer_norm correct_rel={:.6e} bias_dropped_rel={:.6e} bound={:.0e}",
        correct.rel, dropped.rel, PROVISIONAL_REL_BOUND
    );
    assert!(
        correct.rel <= PROVISIONAL_REL_BOUND,
        "the correct reference must not be flagged"
    );
    assert!(
        dropped.rel > PROVISIONAL_REL_BOUND,
        "the comparator must flag a dropped LayerNorm bias"
    );
}

// ---- the device gate ---------------------------------------------------------

/// One comparison per device op of the DiT forward, against this lane's own host
/// baseline. The printed lines localize the structural
/// disagreement the first B200 run measured end to end.
///
/// Ignored by default because there is no device on a CPU host; the machine lease
/// pre-check collects it through `--ignored`.
#[test]
#[ignore = "needs a real SM100 (B200) device via the broker"]
fn device_ops_match_the_host_baseline_op_by_op() {
    let ops = Ops::open(0)
        .unwrap_or_else(|reason| panic!("mxh3 per-op gate: Ops::open(0) refused: {reason}"));
    let mut gate = Gate::default();

    // ---- gemm_bf16: `dit::adaln::linear` with no bias ------------------------
    gate.gated(
        "gemm_bf16",
        "[3,4]x[5,4]^T->[3,5]",
        "dit::adaln::linear (bias=None)",
        || {
            let a = to_bf16(&crate::h3rand::h3_rand_f32("gate.gemm_bf16.a", ROWS * IN));
            let w = to_bf16(&crate::h3rand::h3_rand_f32("gate.gemm_bf16.w", OUT * IN));
            let want = to_bf16(&adaln::linear(
                &a,
                ROWS as i64,
                IN as i64,
                &w,
                OUT as i64,
                None,
            ));
            let da = alloc_bf16(&ops, &a, "gemm_bf16.a")?;
            let dw = alloc_bf16(&ops, &w, "gemm_bf16.w")?;
            let dc = blank(&ops, ROWS * OUT * 2, "gemm_bf16.c")?;
            ops.gemm_bf16(&da, &dw, &dc, ROWS as i64, IN as i64, OUT as i64)
                .map_err(|reason| format!("gemm_bf16: {reason}"))?;
            let got = read_bf16(&ops, &dc, ROWS * OUT, "gemm_bf16.c")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- gemm_f32: the fp32 islands, same TN mapping -------------------------
    gate.gated(
        "gemm_f32",
        "[3,4]x[5,4]^T->[3,5]",
        "dit::adaln::linear (bias=None)",
        || {
            let a = crate::h3rand::h3_rand_f32("gate.gemm_f32.a", ROWS * IN);
            let w = crate::h3rand::h3_rand_f32("gate.gemm_f32.w", OUT * IN);
            let want = adaln::linear(&a, ROWS as i64, IN as i64, &w, OUT as i64, None);
            let da = alloc_f32(&ops, &a, "gemm_f32.a")?;
            let dw = alloc_f32(&ops, &w, "gemm_f32.w")?;
            let dc = blank(&ops, ROWS * OUT * 4, "gemm_f32.c")?;
            ops.gemm_f32(&da, &dw, &dc, ROWS as i64, IN as i64, OUT as i64)
                .map_err(|reason| format!("gemm_f32: {reason}"))?;
            let got = read_f32(&ops, &dc, "gemm_f32.c")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- add_row_broadcast_bf16: the host `linear` bias term -----------------
    gate.gated(
        "add_row_broadcast_bf16",
        "[3,4]+[4]",
        "dit::adaln::linear (identity weight, bias term)",
        || {
            let x = to_bf16(&crate::h3rand::h3_rand_f32(
                "gate.rowbias_bf16.x",
                ROWS * WIDTH,
            ));
            let bias = to_bf16(&crate::h3rand::h3_rand_f32("gate.rowbias_bf16.b", WIDTH));
            let want = to_bf16(&adaln::linear(
                &x,
                ROWS as i64,
                WIDTH as i64,
                &identity(WIDTH),
                WIDTH as i64,
                Some(&bias),
            ));
            let dx = alloc_bf16(&ops, &x, "add_row_broadcast_bf16.x")?;
            let db = alloc_bf16(&ops, &bias, "add_row_broadcast_bf16.bias")?;
            let dout = blank(&ops, ROWS * WIDTH * 2, "add_row_broadcast_bf16.out")?;
            ops.add_row_broadcast_bf16(&dout, &dx, &db, ROWS as i64, WIDTH as i64)
                .map_err(|reason| format!("add_row_broadcast_bf16: {reason}"))?;
            let got = read_bf16(&ops, &dout, ROWS * WIDTH, "add_row_broadcast_bf16.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- add_row_broadcast_f32 -----------------------------------------------
    gate.gated(
        "add_row_broadcast_f32",
        "[3,4]+[4]",
        "dit::adaln::linear (identity weight, bias term)",
        || {
            let x = crate::h3rand::h3_rand_f32("gate.rowbias_f32.x", ROWS * WIDTH);
            let bias = crate::h3rand::h3_rand_f32("gate.rowbias_f32.b", WIDTH);
            let want = adaln::linear(
                &x,
                ROWS as i64,
                WIDTH as i64,
                &identity(WIDTH),
                WIDTH as i64,
                Some(&bias),
            );
            let dx = alloc_f32(&ops, &x, "add_row_broadcast_f32.x")?;
            let db = alloc_f32(&ops, &bias, "add_row_broadcast_f32.bias")?;
            let dout = blank(&ops, ROWS * WIDTH * 4, "add_row_broadcast_f32.out")?;
            ops.add_row_broadcast_f32(&dout, &dx, &db, ROWS as i64, WIDTH as i64)
                .map_err(|reason| format!("add_row_broadcast_f32: {reason}"))?;
            let got = read_f32(&ops, &dout, "add_row_broadcast_f32.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- cast_f32_bf16: the C4 boundary cast out of an fp32 island ------------
    gate.gated(
        "cast_f32_bf16",
        "[37] f32->bf16",
        "dit::dtype::round_bf16",
        || {
            let mut x = crate::h3rand::h3_rand_f32("gate.cast_f32_bf16.x", 32);
            // RNE edge patterns so a truncating narrowing cannot pass.
            x.extend_from_slice(&[
                f32::from_bits(0x3F80_8000),
                f32::from_bits(0x3F81_8000),
                f32::from_bits(0x3F7F_FFFF),
                f32::from_bits(0xBF80_8000),
                f32::from_bits(0x0000_0001),
            ]);
            let count = x.len();
            let want = to_bf16(&x);
            let dx = alloc_f32(&ops, &x, "cast_f32_bf16.x")?;
            let dout = blank(&ops, count * 2, "cast_f32_bf16.out")?;
            ops.cast_f32_bf16(&dout, &dx, count as i64)
                .map_err(|reason| format!("cast_f32_bf16: {reason}"))?;
            let got = read_bf16(&ops, &dout, count, "cast_f32_bf16.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- cast_bf16_f32: exact widening into an fp32 island --------------------
    gate.gated(
        "cast_bf16_f32",
        "[32] bf16->f32",
        "exact widening (f32::from_bits(bits << 16))",
        || {
            let x = to_bf16(&crate::h3rand::h3_rand_f32("gate.cast_bf16_f32.x", 32));
            let dx = alloc_bf16(&ops, &x, "cast_bf16_f32.x")?;
            let dout = blank(&ops, x.len() * 4, "cast_bf16_f32.out")?;
            ops.cast_bf16_f32(&dout, &dx, x.len() as i64)
                .map_err(|reason| format!("cast_bf16_f32: {reason}"))?;
            let got = read_f32(&ops, &dout, "cast_bf16_f32.out")?;
            Ok(gap(&got, &x))
        },
    );

    // ---- rms_norm_bf16, fp64_accum = true (the matching arm) ------------------
    gate.gated(
        "rms_norm_bf16(fp64)",
        "[3,4] weight[4]",
        "dit::norm::rms_norm_rows",
        || {
            let x = to_bf16(&crate::h3rand::h3_rand_f32("gate.rms_bf16.x", ROWS * WIDTH));
            let w = to_bf16(&crate::h3rand::h3_rand_f32("gate.rms_bf16.w", WIDTH));
            let want = to_bf16(&norm::rms_norm_rows(&x, &w, ROWS, WIDTH, EPS));
            let dx = alloc_bf16(&ops, &x, "rms_norm_bf16.x")?;
            let dw = alloc_bf16(&ops, &w, "rms_norm_bf16.w")?;
            let dout = blank(&ops, ROWS * WIDTH * 2, "rms_norm_bf16.out")?;
            ops.rms_norm_bf16(&dout, &dx, &dw, ROWS as i64, WIDTH as i64, EPS, true)
                .map_err(|reason| format!("rms_norm_bf16(fp64): {reason}"))?;
            let got = read_bf16(&ops, &dout, ROWS * WIDTH, "rms_norm_bf16.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- rms_norm_bf16, fp64_accum = false: a KNOWN band, recorded not gated --
    gate.known_different(
        "rms_norm_bf16(f32)",
        "[3,4] weight[4]",
        "dit::norm::rms_norm_rows (fp64 variance)",
        || {
            let x = to_bf16(&crate::h3rand::h3_rand_f32("gate.rms_bf16.x", ROWS * WIDTH));
            let w = to_bf16(&crate::h3rand::h3_rand_f32("gate.rms_bf16.w", WIDTH));
            let want = to_bf16(&norm::rms_norm_rows(&x, &w, ROWS, WIDTH, EPS));
            let dx = alloc_bf16(&ops, &x, "rms_norm_bf16_f32.x")?;
            let dw = alloc_bf16(&ops, &w, "rms_norm_bf16_f32.w")?;
            let dout = blank(&ops, ROWS * WIDTH * 2, "rms_norm_bf16_f32.out")?;
            ops.rms_norm_bf16(&dout, &dx, &dw, ROWS as i64, WIDTH as i64, EPS, false)
                .map_err(|reason| format!("rms_norm_bf16(f32): {reason}"))?;
            let got = read_bf16(&ops, &dout, ROWS * WIDTH, "rms_norm_bf16_f32.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- rms_norm_f32, fp64_accum = true -------------------------------------
    gate.gated(
        "rms_norm_f32(fp64)",
        "[3,4] weight[4]",
        "dit::norm::rms_norm_rows",
        || {
            let x = crate::h3rand::h3_rand_f32("gate.rms_f32.x", ROWS * WIDTH);
            let w = crate::h3rand::h3_rand_f32("gate.rms_f32.w", WIDTH);
            let want = norm::rms_norm_rows(&x, &w, ROWS, WIDTH, EPS);
            let dx = alloc_f32(&ops, &x, "rms_norm_f32.x")?;
            let dw = alloc_f32(&ops, &w, "rms_norm_f32.w")?;
            let dout = blank(&ops, ROWS * WIDTH * 4, "rms_norm_f32.out")?;
            ops.rms_norm_f32(&dout, &dx, &dw, ROWS as i64, WIDTH as i64, EPS, true)
                .map_err(|reason| format!("rms_norm_f32(fp64): {reason}"))?;
            let got = read_f32(&ops, &dout, "rms_norm_f32.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- rms_norm_f32, fp64_accum = false: KNOWN band, recorded not gated -----
    gate.known_different(
        "rms_norm_f32(f32)",
        "[3,4] weight[4]",
        "dit::norm::rms_norm_rows (fp64 variance)",
        || {
            let x = crate::h3rand::h3_rand_f32("gate.rms_f32.x", ROWS * WIDTH);
            let w = crate::h3rand::h3_rand_f32("gate.rms_f32.w", WIDTH);
            let want = norm::rms_norm_rows(&x, &w, ROWS, WIDTH, EPS);
            let dx = alloc_f32(&ops, &x, "rms_norm_f32_f32.x")?;
            let dw = alloc_f32(&ops, &w, "rms_norm_f32_f32.w")?;
            let dout = blank(&ops, ROWS * WIDTH * 4, "rms_norm_f32_f32.out")?;
            ops.rms_norm_f32(&dout, &dx, &dw, ROWS as i64, WIDTH as i64, EPS, false)
                .map_err(|reason| format!("rms_norm_f32(f32): {reason}"))?;
            let got = read_f32(&ops, &dout, "rms_norm_f32_f32.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- layer_norm_bf16, fp64_accum = true (the matching arm) ----------------
    // The T1 authority is `vae::vit3d::layer_norm_last_dim` (frozen op-surface contract).
    // Comparing against this one baseline is licensed by the pure
    // `the_three_host_layer_norm_baselines_agree_bit_for_bit` test above, which executes
    // all three and finds them bit-identical.
    gate.gated(
        "layer_norm_bf16(fp64)",
        "[3,4] weight[4] bias[4]",
        "vae::vit3d::layer_norm_last_dim",
        || {
            let x = to_bf16(&crate::h3rand::h3_rand_f32(
                "gate.layer_norm.x",
                ROWS * WIDTH,
            ));
            let w = to_bf16(&crate::h3rand::h3_rand_f32("gate.layer_norm.w", WIDTH));
            let b = to_bf16(&crate::h3rand::h3_rand_f32("gate.layer_norm.b", WIDTH));
            let want = to_bf16(
                &crate::vae::vit3d::layer_norm_last_dim(&x, ROWS, WIDTH, &w, Some(&b), EPS)
                    .map_err(|reason| format!("layer_norm_bf16 host baseline: {reason}"))?,
            );
            let dx = alloc_bf16(&ops, &x, "layer_norm_bf16.x")?;
            let dw = alloc_bf16(&ops, &w, "layer_norm_bf16.w")?;
            let db = alloc_bf16(&ops, &b, "layer_norm_bf16.b")?;
            let dout = blank(&ops, ROWS * WIDTH * 2, "layer_norm_bf16.out")?;
            ops.layer_norm_bf16(&dout, &dx, &dw, &db, ROWS as i64, WIDTH as i64, EPS, true)
                .map_err(|reason| format!("layer_norm_bf16(fp64): {reason}"))?;
            let got = read_bf16(&ops, &dout, ROWS * WIDTH, "layer_norm_bf16.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- layer_norm_bf16, fp64_accum = false: a KNOWN band, recorded not gated
    // The f32-accumulation band is `encoder::vision`'s `f32_accumulate = true` arm
    // (op-surface contract); the op must be assembled with `true`, and this arm only
    // measures the f32 band. It is never merged into the gated verdict.
    gate.known_different(
        "layer_norm_bf16(f32)",
        "[3,4] weight[4] bias[4]",
        "vae::vit3d::layer_norm_last_dim (fp64 mean/variance)",
        || {
            let x = to_bf16(&crate::h3rand::h3_rand_f32(
                "gate.layer_norm.x",
                ROWS * WIDTH,
            ));
            let w = to_bf16(&crate::h3rand::h3_rand_f32("gate.layer_norm.w", WIDTH));
            let b = to_bf16(&crate::h3rand::h3_rand_f32("gate.layer_norm.b", WIDTH));
            let want = to_bf16(
                &crate::vae::vit3d::layer_norm_last_dim(&x, ROWS, WIDTH, &w, Some(&b), EPS)
                    .map_err(|reason| format!("layer_norm_bf16 host baseline: {reason}"))?,
            );
            let dx = alloc_bf16(&ops, &x, "layer_norm_bf16_f32.x")?;
            let dw = alloc_bf16(&ops, &w, "layer_norm_bf16_f32.w")?;
            let db = alloc_bf16(&ops, &b, "layer_norm_bf16_f32.b")?;
            let dout = blank(&ops, ROWS * WIDTH * 2, "layer_norm_bf16_f32.out")?;
            ops.layer_norm_bf16(&dout, &dx, &dw, &db, ROWS as i64, WIDTH as i64, EPS, false)
                .map_err(|reason| format!("layer_norm_bf16(f32): {reason}"))?;
            let got = read_bf16(&ops, &dout, ROWS * WIDTH, "layer_norm_bf16_f32.out")?;
            Ok(gap(&got, &want))
        },
    );

    // The deliberately wrong arm. The defect is an OPERATOR one, not a harness one: the op
    // is called WITHOUT its bias (a zero bias buffer), which is exactly the wiring a loader
    // that loses the LayerNorm bias row would produce. The host reference keeps its bias, so
    // the measured difference is the bias term alone. The pure (no-device) test
    // `the_comparator_flags_a_dropped_layer_norm_bias_reference` proves on the SAME
    // deterministic input that this difference clears the bound, which is what makes the
    // arm load-bearing even though it can only run on a device lease.
    gate.mutation(
        "layer_norm_bf16(BIAS-DROPPED)",
        "[3,4] weight[4] bias=[0,0,0,0]",
        "vae::vit3d::layer_norm_last_dim (with bias)",
        || {
            let x = to_bf16(&crate::h3rand::h3_rand_f32(
                "gate.layer_norm.x",
                ROWS * WIDTH,
            ));
            let w = to_bf16(&crate::h3rand::h3_rand_f32("gate.layer_norm.w", WIDTH));
            let b = to_bf16(&crate::h3rand::h3_rand_f32("gate.layer_norm.b", WIDTH));
            let want = to_bf16(
                &crate::vae::vit3d::layer_norm_last_dim(&x, ROWS, WIDTH, &w, Some(&b), EPS)
                    .map_err(|reason| format!("layer_norm_bf16 host baseline: {reason}"))?,
            );
            let zero = vec![0.0f32; WIDTH];
            let dx = alloc_bf16(&ops, &x, "layer_norm_bf16_bad.x")?;
            let dw = alloc_bf16(&ops, &w, "layer_norm_bf16_bad.w")?;
            let dzero = alloc_bf16(&ops, &zero, "layer_norm_bf16_bad.bias")?;
            let dout = blank(&ops, ROWS * WIDTH * 2, "layer_norm_bf16_bad.out")?;
            ops.layer_norm_bf16(
                &dout,
                &dx,
                &dw,
                &dzero,
                ROWS as i64,
                WIDTH as i64,
                EPS,
                true,
            )
            .map_err(|reason| format!("layer_norm_bf16(BIAS-DROPPED): {reason}"))?;
            let got = read_bf16(&ops, &dout, ROWS * WIDTH, "layer_norm_bf16_bad.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- per_head_norm_bf16 (q/k norm) ---------------------------------------
    gate.gated(
        "per_head_norm_bf16",
        "[3,2,8] weight[8]",
        "dit::norm::per_head_norm",
        || {
            let x = to_bf16(&crate::h3rand::h3_rand_f32(
                "gate.per_head_bf16.x",
                ROWS * HEADS * HEAD_DIM,
            ));
            let w = to_bf16(&crate::h3rand::h3_rand_f32(
                "gate.per_head_bf16.w",
                HEAD_DIM,
            ));
            let want = to_bf16(&norm::per_head_norm(&x, &w, ROWS, HEADS, HEAD_DIM, EPS));
            let dx = alloc_bf16(&ops, &x, "per_head_norm_bf16.x")?;
            let dw = alloc_bf16(&ops, &w, "per_head_norm_bf16.w")?;
            let dout = blank(&ops, ROWS * HEADS * HEAD_DIM * 2, "per_head_norm_bf16.out")?;
            ops.per_head_norm_bf16(
                &dout,
                &dx,
                &dw,
                ROWS as i64,
                HEADS as i64,
                HEAD_DIM as i64,
                EPS,
                true,
            )
            .map_err(|reason| format!("per_head_norm_bf16: {reason}"))?;
            let got = read_bf16(
                &ops,
                &dout,
                ROWS * HEADS * HEAD_DIM,
                "per_head_norm_bf16.out",
            )?;
            Ok(gap(&got, &want))
        },
    );

    // ---- per_head_norm_f32 ---------------------------------------------------
    gate.gated(
        "per_head_norm_f32",
        "[3,2,8] weight[8]",
        "dit::norm::per_head_norm",
        || {
            let x = crate::h3rand::h3_rand_f32("gate.per_head_f32.x", ROWS * HEADS * HEAD_DIM);
            let w = crate::h3rand::h3_rand_f32("gate.per_head_f32.w", HEAD_DIM);
            let want = norm::per_head_norm(&x, &w, ROWS, HEADS, HEAD_DIM, EPS);
            let dx = alloc_f32(&ops, &x, "per_head_norm_f32.x")?;
            let dw = alloc_f32(&ops, &w, "per_head_norm_f32.w")?;
            let dout = blank(&ops, ROWS * HEADS * HEAD_DIM * 4, "per_head_norm_f32.out")?;
            ops.per_head_norm_f32(
                &dout,
                &dx,
                &dw,
                ROWS as i64,
                HEADS as i64,
                HEAD_DIM as i64,
                EPS,
                true,
            )
            .map_err(|reason| format!("per_head_norm_f32: {reason}"))?;
            let got = read_f32(&ops, &dout, "per_head_norm_f32.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- rope_bf16: the cos/sin cache seam (seam 2) ------------------------
    gate.gated(
        "rope_bf16",
        "[3,2,8] rot=6",
        "dit::rope::apply_rope (cache via rope_cos_sin_tables)",
        || {
            let tables = rope_tables();
            let x = to_bf16(&crate::h3rand::h3_rand_f32(
                "gate.rope_bf16.x",
                ROWS * HEADS * HEAD_DIM,
            ));
            let mut host = x.clone();
            rope::apply_rope(
                &mut host,
                ROWS,
                HEADS,
                HEAD_DIM,
                &tables.freqs[..ROWS * ROT_DIM],
                ROT_DIM,
            );
            let want = to_bf16(&host);
            let dx = alloc_bf16(&ops, &x, "rope_bf16.x")?;
            let dout = blank(&ops, ROWS * HEADS * HEAD_DIM * 2, "rope_bf16.out")?;
            let dcos = alloc_f32(&ops, &tables.cos, "rope_bf16.cos")?;
            let dsin = alloc_f32(&ops, &tables.sin, "rope_bf16.sin")?;
            ops.rope_bf16(
                &dout,
                &dx,
                &dcos,
                &dsin,
                ROWS as i64,
                HEADS as i64,
                HEAD_DIM as i64,
                ROT_DIM as i64,
            )
            .map_err(|reason| format!("rope_bf16: {reason}"))?;
            let got = read_bf16(&ops, &dout, ROWS * HEADS * HEAD_DIM, "rope_bf16.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- rope_f32 ------------------------------------------------------------
    gate.gated(
        "rope_f32",
        "[3,2,8] rot=6",
        "dit::rope::apply_rope (cache via rope_cos_sin_tables)",
        || {
            let tables = rope_tables();
            let x = crate::h3rand::h3_rand_f32("gate.rope_f32.x", ROWS * HEADS * HEAD_DIM);
            let mut host = x.clone();
            rope::apply_rope(
                &mut host,
                ROWS,
                HEADS,
                HEAD_DIM,
                &tables.freqs[..ROWS * ROT_DIM],
                ROT_DIM,
            );
            let dx = alloc_f32(&ops, &x, "rope_f32.x")?;
            let dout = blank(&ops, ROWS * HEADS * HEAD_DIM * 4, "rope_f32.out")?;
            let dcos = alloc_f32(&ops, &tables.cos, "rope_f32.cos")?;
            let dsin = alloc_f32(&ops, &tables.sin, "rope_f32.sin")?;
            ops.rope_f32(
                &dout,
                &dx,
                &dcos,
                &dsin,
                ROWS as i64,
                HEADS as i64,
                HEAD_DIM as i64,
                ROT_DIM as i64,
            )
            .map_err(|reason| format!("rope_f32: {reason}"))?;
            let got = read_f32(&ops, &dout, "rope_f32.out")?;
            Ok(gap(&got, &host))
        },
    );

    // ---- silu_bf16 -----------------------------------------------------------
    gate.gated("silu_bf16", "[12]", "dit::adaln::silu", || {
        let x = to_bf16(&crate::h3rand::h3_rand_f32(
            "gate.silu_bf16.x",
            ROWS * WIDTH,
        ));
        let want: Vec<f32> = x
            .iter()
            .map(|v| dtype::round_bf16(adaln::silu(*v)))
            .collect();
        let dx = alloc_bf16(&ops, &x, "silu_bf16.x")?;
        let dout = blank(&ops, ROWS * WIDTH * 2, "silu_bf16.out")?;
        ops.silu_bf16(&dout, &dx, (ROWS * WIDTH) as i64)
            .map_err(|reason| format!("silu_bf16: {reason}"))?;
        let got = read_bf16(&ops, &dout, ROWS * WIDTH, "silu_bf16.out")?;
        Ok(gap(&got, &want))
    });

    // ---- silu_and_mul_bf16: the host gate/up split ---------------------------
    gate.gated(
        "silu_and_mul_bf16",
        "[3,6]->[3,3]",
        "dit::block::block_mlp (silu(gate)*up split)",
        || {
            let x = to_bf16(&crate::h3rand::h3_rand_f32(
                "gate.silu_and_mul_bf16.x",
                ROWS * 2 * FFN,
            ));
            let mut want = vec![0.0f32; ROWS * FFN];
            for r in 0..ROWS {
                for i in 0..FFN {
                    let gate = x[r * 2 * FFN + i];
                    let up = x[r * 2 * FFN + FFN + i];
                    want[r * FFN + i] = dtype::round_bf16(adaln::silu(gate) * up);
                }
            }
            let dx = alloc_bf16(&ops, &x, "silu_and_mul_bf16.x")?;
            let dout = blank(&ops, ROWS * FFN * 2, "silu_and_mul_bf16.out")?;
            ops.silu_and_mul_bf16(&dout, &dx, ROWS as i64, FFN as i64)
                .map_err(|reason| format!("silu_and_mul_bf16: {reason}"))?;
            let got = read_bf16(&ops, &dout, ROWS * FFN, "silu_and_mul_bf16.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- modulate_scale_shift_bf16 (seam 1) ----------------------------------
    // Computed once so the correct arm and the mutation arm share one reference.
    let x_mod = to_bf16(&crate::h3rand::h3_rand_f32(
        "gate.modulate_scale_shift.x",
        ROWS * WIDTH,
    ));
    let (scale, shift, indices) = modulation_inputs();
    let mut want_mod = x_mod.clone();
    block::modulate_scale_shift(&mut want_mod, ROWS, WIDTH, &shift, &scale, &indices);
    let want_mod = to_bf16(&want_mod);

    gate.gated(
        "modulate_scale_shift_bf16",
        "[3,4] table[2,4]",
        "dit::block::modulate_scale_shift",
        || {
            let dx = alloc_bf16(&ops, &x_mod, "modulate_scale_shift_bf16.x")?;
            let dscale = alloc_bf16(&ops, &scale, "modulate_scale_shift_bf16.scale")?;
            let dshift = alloc_bf16(&ops, &shift, "modulate_scale_shift_bf16.shift")?;
            let dindices = alloc_i64(&ops, &indices, "modulate_scale_shift_bf16.indices")?;
            // Device argument order is `(x, scale, shift, ...)`.
            ops.modulate_scale_shift_bf16(
                &dx,
                &dscale,
                &dshift,
                &dindices,
                ROWS as i64,
                WIDTH as i64,
                TABLE_ROWS as i64,
            )
            .map_err(|reason| format!("modulate_scale_shift_bf16: {reason}"))?;
            let got = read_bf16(&ops, &dx, ROWS * WIDTH, "modulate_scale_shift_bf16.x")?;
            Ok(gap(&got, &want_mod))
        },
    );

    // The deliberately wrong arm: pass `(shift, scale)`, the HOST order.
    gate.mutation(
        "modulate_scale_shift_bf16(SWAPPED)",
        "[3,4] table[2,4]",
        "dit::block::modulate_scale_shift (host order into device)",
        || {
            let dx = alloc_bf16(&ops, &x_mod, "modulate_scale_shift_bf16_bad.x")?;
            let dscale = alloc_bf16(&ops, &scale, "modulate_scale_shift_bf16_bad.scale")?;
            let dshift = alloc_bf16(&ops, &shift, "modulate_scale_shift_bf16_bad.shift")?;
            let dindices = alloc_i64(&ops, &indices, "modulate_scale_shift_bf16_bad.indices")?;
            ops.modulate_scale_shift_bf16(
                &dx,
                &dshift,
                &dscale,
                &dindices,
                ROWS as i64,
                WIDTH as i64,
                TABLE_ROWS as i64,
            )
            .map_err(|reason| format!("modulate_scale_shift_bf16(SWAPPED): {reason}"))?;
            let got = read_bf16(&ops, &dx, ROWS * WIDTH, "modulate_scale_shift_bf16_bad.x")?;
            Ok(gap(&got, &want_mod))
        },
    );

    // ---- modulate_gate_bf16 --------------------------------------------------
    gate.gated(
        "modulate_gate_bf16",
        "[3,4]+table[2,4]",
        "dit::block::modulate_gate",
        || {
            let residual = to_bf16(&crate::h3rand::h3_rand_f32(
                "gate.modulate_gate.residual",
                ROWS * WIDTH,
            ));
            let other = to_bf16(&crate::h3rand::h3_rand_f32(
                "gate.modulate_gate.other",
                ROWS * WIDTH,
            ));
            let (gate_tab, _, gate_indices) = modulation_inputs();
            let mut want = residual.clone();
            block::modulate_gate(&mut want, ROWS, WIDTH, &gate_tab, &other, &gate_indices);
            let want = to_bf16(&want);
            let dres = alloc_bf16(&ops, &residual, "modulate_gate_bf16.residual")?;
            let dgate = alloc_bf16(&ops, &gate_tab, "modulate_gate_bf16.gate")?;
            let dother = alloc_bf16(&ops, &other, "modulate_gate_bf16.other")?;
            let dindices = alloc_i64(&ops, &gate_indices, "modulate_gate_bf16.indices")?;
            ops.modulate_gate_bf16(
                &dres,
                &dgate,
                &dother,
                &dindices,
                ROWS as i64,
                WIDTH as i64,
                TABLE_ROWS as i64,
            )
            .map_err(|reason| format!("modulate_gate_bf16: {reason}"))?;
            let got = read_bf16(&ops, &dres, ROWS * WIDTH, "modulate_gate_bf16.residual")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- row_gather_bf16 -----------------------------------------------------
    let selected: Vec<usize> = vec![2, 0, 3];
    let src = to_bf16(&crate::h3rand::h3_rand_f32(
        "gate.row_gather.x",
        SRC_ROWS * WIDTH,
    ));
    gate.gated(
        "row_gather_bf16",
        "[4,4] idx[3]->[3,4]",
        "dit::sp::gather_selected_rows",
        || {
            let want =
                sp::gather_selected_rows(std::slice::from_ref(&src), SRC_ROWS, WIDTH, &selected)
                    .map_err(|reason| format!("row_gather_bf16 host baseline: {reason}"))?;
            let idx: Vec<i64> = selected.iter().map(|v| *v as i64).collect();
            let dx = alloc_bf16(&ops, &src, "row_gather_bf16.x")?;
            let didx = alloc_i64(&ops, &idx, "row_gather_bf16.idx")?;
            let dout = blank(&ops, selected.len() * WIDTH * 2, "row_gather_bf16.out")?;
            ops.row_gather_bf16(
                &dout,
                &dx,
                &didx,
                selected.len() as i64,
                WIDTH as i64,
                SRC_ROWS as i64,
            )
            .map_err(|reason| format!("row_gather_bf16: {reason}"))?;
            let got = read_bf16(&ops, &dout, selected.len() * WIDTH, "row_gather_bf16.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- row_gather_f32 ------------------------------------------------------
    let src_f32 = crate::h3rand::h3_rand_f32("gate.row_gather_f32.x", SRC_ROWS * WIDTH);
    gate.gated(
        "row_gather_f32",
        "[4,4] idx[3]->[3,4]",
        "dit::sp::gather_selected_rows",
        || {
            let want = sp::gather_selected_rows(
                std::slice::from_ref(&src_f32),
                SRC_ROWS,
                WIDTH,
                &selected,
            )
            .map_err(|reason| format!("row_gather_f32 host baseline: {reason}"))?;
            let idx: Vec<i64> = selected.iter().map(|v| *v as i64).collect();
            let dx = alloc_f32(&ops, &src_f32, "row_gather_f32.x")?;
            let didx = alloc_i64(&ops, &idx, "row_gather_f32.idx")?;
            let dout = blank(&ops, selected.len() * WIDTH * 4, "row_gather_f32.out")?;
            ops.row_gather_f32(
                &dout,
                &dx,
                &didx,
                selected.len() as i64,
                WIDTH as i64,
                SRC_ROWS as i64,
            )
            .map_err(|reason| format!("row_gather_f32: {reason}"))?;
            let got = read_f32(&ops, &dout, "row_gather_f32.out")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- row_mask_zero_bf16: the pinned-row zeroing --------------------------
    let keep: Vec<i64> = vec![1, 0, 1];
    let mask_src = to_bf16(&crate::h3rand::h3_rand_f32(
        "gate.row_mask_zero.x",
        ROWS * WIDTH,
    ));
    gate.gated(
        "row_mask_zero_bf16",
        "[3,4] keep[3]",
        "dit::forward::final_layer_rows (pinned-row zeroing)",
        || {
            let mut want = mask_src.clone();
            for (r, &k) in keep.iter().enumerate() {
                if k == 0 {
                    for value in want[r * WIDTH..(r + 1) * WIDTH].iter_mut() {
                        *value = 0.0;
                    }
                }
            }
            let dx = alloc_bf16(&ops, &mask_src, "row_mask_zero_bf16.x")?;
            let dkeep = alloc_i64(&ops, &keep, "row_mask_zero_bf16.keep")?;
            ops.row_mask_zero_bf16(&dx, &dkeep, ROWS as i64, WIDTH as i64)
                .map_err(|reason| format!("row_mask_zero_bf16: {reason}"))?;
            let got = read_bf16(&ops, &dx, ROWS * WIDTH, "row_mask_zero_bf16.x")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- row_mask_zero_f32 ---------------------------------------------------
    let mask_src_f32 = crate::h3rand::h3_rand_f32("gate.row_mask_zero_f32.x", ROWS * WIDTH);
    gate.gated(
        "row_mask_zero_f32",
        "[3,4] keep[3]",
        "dit::forward::final_layer_rows (pinned-row zeroing)",
        || {
            let mut want = mask_src_f32.clone();
            for (r, &k) in keep.iter().enumerate() {
                if k == 0 {
                    for value in want[r * WIDTH..(r + 1) * WIDTH].iter_mut() {
                        *value = 0.0;
                    }
                }
            }
            let dx = alloc_f32(&ops, &mask_src_f32, "row_mask_zero_f32.x")?;
            let dkeep = alloc_i64(&ops, &keep, "row_mask_zero_f32.keep")?;
            ops.row_mask_zero_f32(&dx, &dkeep, ROWS as i64, WIDTH as i64)
                .map_err(|reason| format!("row_mask_zero_f32: {reason}"))?;
            let got = read_f32(&ops, &dx, "row_mask_zero_f32.x")?;
            Ok(gap(&got, &want))
        },
    );

    // ---- add_bf16 (residual) -------------------------------------------------
    let a = to_bf16(&crate::h3rand::h3_rand_f32("gate.add_bf16.a", ROWS * WIDTH));
    let b = to_bf16(&crate::h3rand::h3_rand_f32("gate.add_bf16.b", ROWS * WIDTH));
    gate.gated("add_bf16", "[12]+[12]", "elementwise a+b", || {
        let want: Vec<f32> = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| dtype::round_bf16(x + y))
            .collect();
        let da = alloc_bf16(&ops, &a, "add_bf16.a")?;
        let db = alloc_bf16(&ops, &b, "add_bf16.b")?;
        let dout = blank(&ops, ROWS * WIDTH * 2, "add_bf16.out")?;
        ops.add_bf16(&dout, &da, &db, (ROWS * WIDTH) as i64)
            .map_err(|reason| format!("add_bf16: {reason}"))?;
        let got = read_bf16(&ops, &dout, ROWS * WIDTH, "add_bf16.out")?;
        Ok(gap(&got, &want))
    });

    // ---- add_f32 (residual) --------------------------------------------------
    let a_f32 = crate::h3rand::h3_rand_f32("gate.add_f32.a", ROWS * WIDTH);
    let b_f32 = crate::h3rand::h3_rand_f32("gate.add_f32.b", ROWS * WIDTH);
    gate.gated("add_f32", "[12]+[12]", "elementwise a+b", || {
        let want: Vec<f32> = a_f32.iter().zip(b_f32.iter()).map(|(x, y)| x + y).collect();
        let da = alloc_f32(&ops, &a_f32, "add_f32.a")?;
        let db = alloc_f32(&ops, &b_f32, "add_f32.b")?;
        let dout = blank(&ops, ROWS * WIDTH * 4, "add_f32.out")?;
        ops.add_f32(&dout, &da, &db, (ROWS * WIDTH) as i64)
            .map_err(|reason| format!("add_f32: {reason}"))?;
        let got = read_f32(&ops, &dout, "add_f32.out")?;
        Ok(gap(&got, &want))
    });

    // ---- attention_packed_bf16: the DEVICE-POINTER closure entry --------------
    // This is the entry the DiT device forward calls. P3.2-p validated the
    // HOST-PACKING entry (`mxh3_fmha_attention_f32`), NOT this one, which is why
    // the earlier claim that attention was already covered was wrong; without this
    // arm the device-pointer path has no numeric gate at all (see the module doc
    // and the step 6j root-cause log).
    gate.gated(
        "attention_packed_bf16",
        "[48,3*56,128] PackedQkv, 2 docs",
        "dit::attention::sdpa_varlen (SegmentMask::None)",
        || {
            let rows: usize = ATTN_DOC_LENS.iter().sum();
            let heads = ATTN_HEADS;
            let head_dim = ATTN_HEAD_DIM;
            let elems = rows * heads * head_dim;
            let q = to_bf16(&crate::h3rand::h3_rand_f32("gate.attn.q", elems));
            let k = to_bf16(&crate::h3rand::h3_rand_f32("gate.attn.k", elems));
            let v = to_bf16(&crate::h3rand::h3_rand_f32("gate.attn.v", elems));
            let mut cu: Vec<i64> = Vec::with_capacity(ATTN_DOC_LENS.len() + 1);
            cu.push(0);
            for len in ATTN_DOC_LENS {
                cu.push(cu.last().unwrap() + len as i64);
            }
            // The host baseline is the PURE seam: `sdpa_varlen` with
            // `SegmentMask::None`. `sdpa_varlen_non_causal` adds the env-gated
            // closure switch on top, which would make the "host" side non-host
            // whenever `MXH3_ATTN_BACKEND=fmha`.
            let want = to_bf16(&attention::sdpa_varlen(
                &q,
                &k,
                &v,
                attention::AttnGeometry {
                    rows,
                    heads,
                    head_dim,
                },
                &cu,
                attention::attention_scale(head_dim),
                attention::SegmentMask::None,
            ));
            // The closure's PackedQkv layout: per row the q heads, then the k heads,
            // then the v heads (`[rows, heads_q + 2*heads_kv, head_dim]`).
            let mut packed = vec![0.0f32; rows * 3 * heads * head_dim];
            for r in 0..rows {
                for h in 0..heads {
                    for d in 0..head_dim {
                        let src = (r * heads + h) * head_dim + d;
                        let dst = (r * 3 * heads + h) * head_dim + d;
                        packed[dst] = q[src];
                        packed[dst + heads * head_dim] = k[src];
                        packed[dst + 2 * heads * head_dim] = v[src];
                    }
                }
            }
            let dqkv = alloc_bf16(&ops, &packed, "attention_packed_bf16.qkv")?;
            let dout = blank(&ops, elems * 2, "attention_packed_bf16.o")?;
            let cum: Vec<i32> = cu.iter().map(|offset| *offset as i32).collect();
            let lens: Vec<i32> = ATTN_DOC_LENS.iter().map(|len| *len as i32).collect();
            let dcum = alloc_i32(&ops, &cum, "attention_packed_bf16.cum")?;
            let dlens = alloc_i32(&ops, &lens, "attention_packed_bf16.lens")?;
            let batch = ATTN_DOC_LENS.len() as i32;
            let max_seq = ATTN_DOC_LENS.iter().copied().max().unwrap_or(0) as i32;
            let sum_seq = rows as i32;
            ops.attention_packed_bf16(
                &dqkv,
                &dout,
                &dcum,
                &dcum,
                &dlens,
                batch,
                heads as i32,
                heads as i32,
                head_dim as i32,
                head_dim as i32,
                max_seq,
                max_seq,
                sum_seq,
                sum_seq,
                // Seam 5: the closure's `scale_q` is the DIVISOR
                // multiplier, so plain attention passes 1.0.
                1.0,
                FmhaMask::Dense,
            )
            .map_err(|reason| format!("attention_packed_bf16: {reason}"))?;
            let got = read_bf16(&ops, &dout, elems, "attention_packed_bf16.o")?;
            Ok(gap(&got, &want))
        },
    );

    println!(
        "PER-OP GATE: bound={:.0e} is PROVISIONAL; set the real per-op bounds from these \
         max_abs/rel numbers in a later step.",
        PROVISIONAL_REL_BOUND
    );
    let failures = gate.finish();
    assert!(
        failures.is_empty(),
        "the per-op device-vs-host gate moved past the provisional bound: {failures:#?}"
    );
}

/// The shared RoPE tables: the host angle table and the device cos/sin cache built
/// from it (seam 2). The `[rows, 3]` fp64 position grid and the
/// fp32 inverse frequencies are local to the builder; only these three leave it.
struct RopeTables {
    /// `[rows, rot_dim]` host angles (`dit::rope::rope_freqs`).
    freqs: Vec<f32>,
    /// The device cosine cache (`rope_cos_sin_tables`).
    cos: Vec<f32>,
    /// The device sine cache (`rope_cos_sin_tables`).
    sin: Vec<f32>,
}

fn rope_tables() -> RopeTables {
    let positions: Vec<f64> = (0..ROWS * 3).map(|i| (i as f64) * 0.5).collect();
    let inv_freq: Vec<f32> = (0..INV_FREQ_LEN)
        .map(|i| 0.5f32.powi(i as i32 + 1))
        .collect();
    let freqs = rope::rope_freqs(&positions, ROWS, &inv_freq);
    let (cos, sin) = rope_cos_sin_tables(&freqs);
    RopeTables { freqs, cos, sin }
}

// ---- the attention SUB-PATH gate --------------------------------------------
//
// The per-op gate above proved every operator in isolation. Step 6j then showed that "every op
// passes" does not imply "the assembly is right": the q/k views were wrong while the operators
// were fine. This second gate compares the whole attention sub-path
// (`qkv_proj -> q/k norm -> RoPE -> FMHA (packed, Dense) -> out_proj`) device-vs-host at one
// closure-legal geometry, on the SAME code `forward_device::attention()` runs for the
// addressing-sensitive steps (mechanism R1b: the probe calls that private function directly).

/// The sub-path's own one-line print. [`print_arm`] is left untouched for the per-op arms.
fn print_subpath_arm(tag: &str, op: &str, shape: &str, host: &str, g: &Gap, verdict: &str) {
    println!(
        "{tag:<16} op={op:<32} shape={shape:<30} host={host:<52} \
         max_abs={:.6e} rel={:.6e} bound={:.0e} {verdict}",
        g.max_abs, g.rel, ATTENTION_SUBPATH_REL_BOUND
    );
}

/// The sub-path gate's accumulator. It mirrors [`Gate`]'s conventions but uses
/// [`ATTENTION_SUBPATH_REL_BOUND`], whose derivation is measured (see the constant); the
/// per-op [`Gate`] and [`PROVISIONAL_REL_BOUND`] are deliberately untouched.
#[derive(Default)]
struct SubpathGate {
    failures: Vec<String>,
}

impl SubpathGate {
    fn gated<F>(&mut self, op: &str, shape: &str, host: &str, arm: F)
    where
        F: FnOnce() -> Result<Gap, String>,
    {
        match arm() {
            Ok(g) => {
                let pass = g.rel <= ATTENTION_SUBPATH_REL_BOUND;
                print_subpath_arm(
                    "GATED",
                    op,
                    shape,
                    host,
                    &g,
                    if pass { "pass" } else { "FAIL" },
                );
                if !pass {
                    self.failures.push(format!("{op} rel={:.3e}", g.rel));
                }
            }
            Err(reason) => {
                println!("GATED op={op} shape={shape} host={host} device-error={reason}");
                self.failures.push(format!("{op}: {reason}"));
            }
        }
    }

    fn mutation<F>(&mut self, op: &str, shape: &str, host: &str, arm: F)
    where
        F: FnOnce() -> Result<Gap, String>,
    {
        match arm() {
            Ok(g) => {
                let detected = g.rel > ATTENTION_SUBPATH_REL_BOUND;
                print_subpath_arm(
                    "MUTATION",
                    op,
                    shape,
                    host,
                    &g,
                    if detected { "DETECTED" } else { "NOT-DETECTED" },
                );
                if !detected {
                    self.failures
                        .push(format!("mutation not detected: {op} rel={:.3e}", g.rel));
                }
            }
            Err(reason) => {
                println!("MUTATION op={op} shape={shape} host={host} device-error={reason}");
                self.failures.push(format!("mutation {op}: {reason}"));
            }
        }
    }

    fn finish(self) -> Vec<String> {
        self.failures
    }
}

/// The attention sub-path's HOST reference, in the device's OWN bf16 storage semantics.
///
/// Every step is the design's host baseline symbol, and every bf16 store the device
/// performs is reproduced with [`dtype::round_bf16`] -- the qkv GEMM output, the normalized
/// q/k, the rotated q/k, the FMHA output and the out projection -- so the comparison is
/// device-vs-host with the bf16 stream on BOTH sides; the four extra device round points that
/// the design records are then the stream difference, not a hidden variable.
///
/// The addressing is taken from [`packed_qkv_view`], the SAME single source the assembly uses;
/// it is never re-derived by hand here. `contiguous_thirds` replaces the q/k sections'
/// `(base, head_stride, row_stride)` triple with the contiguous per-section thirds (the 6j
/// mutation). The FMHA / out-projection half always reads the packed buffer through the TRUE
/// layout: the closure's PackedQkv view does not change just because q/k were written in the
/// wrong place, and that is what makes the mutation observable downstream.
struct HostSubpath {
    packed: Vec<f32>,
    out: Vec<f32>,
}

fn host_attention_subpath(
    fixture: &attention_probe::Fixture,
    contiguous_thirds: bool,
) -> HostSubpath {
    let arch = &fixture.arch;
    let rows = fixture.rows;
    let heads = arch.num_attention_heads as usize;
    let head_dim = arch.attention_head_dim as usize;
    let inner = heads * head_dim;
    let hidden = arch.hidden_size as usize;
    let rot_dim = arch.rope_rot_dim() as usize;
    let input = to_bf16(&fixture.input);
    let qkv_weight = to_bf16(&fixture.qkv_weight);
    let q_norm = to_bf16(&fixture.q_norm);
    let k_norm = to_bf16(&fixture.k_norm);
    let out_proj = to_bf16(&fixture.out_proj);

    // qkv_proj: `dit::adaln::linear` then the bf16 store the device GEMM performs.
    let mut packed = to_bf16(&adaln::linear(
        &input,
        rows as i64,
        hidden as i64,
        &qkv_weight,
        (3 * inner) as i64,
        None,
    ));

    // SEAM 11.13: the section addressing comes from `packed_qkv_view`, never a hand-derived
    // stride. The mutation swaps in the contiguous per-section thirds.
    let q = packed_qkv_view(heads as i64, head_dim as i64, PackedQkvSection::Q).expect("q view");
    let k = packed_qkv_view(heads as i64, head_dim as i64, PackedQkvSection::K).expect("k view");
    let q_at = if contiguous_thirds {
        (0usize, head_dim, inner)
    } else {
        (
            q.base as usize,
            q.head_stride as usize,
            q.row_stride as usize,
        )
    };
    let k_at = if contiguous_thirds {
        (rows * inner, head_dim, inner)
    } else {
        (
            k.base as usize,
            k.head_stride as usize,
            k.row_stride as usize,
        )
    };

    // per-head norm (the host's fp64 variance matches the device's `fp64_accum = true`) then
    // RoPE, IN PLACE, q and k only: `v` is never normalized or rotated.
    let mut apply = |base: usize, head_stride: usize, row_stride: usize, weight: &[f32]| {
        let mut section = vec![0.0f32; rows * inner];
        for r in 0..rows {
            for h in 0..heads {
                for d in 0..head_dim {
                    section[(r * heads + h) * head_dim + d] =
                        packed[base + r * row_stride + h * head_stride + d];
                }
            }
        }
        let mut normed =
            norm::per_head_norm(&section, weight, rows, heads, head_dim, arch.qk_norm_eps);
        for value in normed.iter_mut() {
            *value = dtype::round_bf16(*value);
        }
        rope::apply_rope(
            &mut normed,
            rows,
            heads,
            head_dim,
            &fixture.freqs[..rows * rot_dim],
            rot_dim,
        );
        for value in normed.iter_mut() {
            *value = dtype::round_bf16(*value);
        }
        for r in 0..rows {
            for h in 0..heads {
                for d in 0..head_dim {
                    packed[base + r * row_stride + h * head_stride + d] =
                        normed[(r * heads + h) * head_dim + d];
                }
            }
        }
    };
    apply(q_at.0, q_at.1, q_at.2, &q_norm);
    apply(k_at.0, k_at.1, k_at.2, &k_norm);

    // The FMHA entry reads the packed buffer through the TRUE layout, whatever was written where.
    let gather = |base: usize, head_stride: usize, row_stride: usize| -> Vec<f32> {
        let mut section = vec![0.0f32; rows * inner];
        for r in 0..rows {
            for h in 0..heads {
                for d in 0..head_dim {
                    section[(r * heads + h) * head_dim + d] =
                        packed[base + r * row_stride + h * head_stride + d];
                }
            }
        }
        section
    };
    let q_flat = gather(
        q.base as usize,
        q.head_stride as usize,
        q.row_stride as usize,
    );
    let k_flat = gather(
        k.base as usize,
        k.head_stride as usize,
        k.row_stride as usize,
    );
    let v = packed_qkv_view(heads as i64, head_dim as i64, PackedQkvSection::V).expect("v view");
    let v_flat = gather(
        v.base as usize,
        v.head_stride as usize,
        v.row_stride as usize,
    );
    let attn = to_bf16(&attention::sdpa_varlen(
        &q_flat,
        &k_flat,
        &v_flat,
        attention::AttnGeometry {
            rows,
            heads,
            head_dim,
        },
        &fixture.cu_seqlens,
        attention::attention_scale(head_dim),
        attention::SegmentMask::None,
    ));
    let out = to_bf16(&adaln::linear(
        &attn,
        rows as i64,
        inner as i64,
        &out_proj,
        hidden as i64,
        None,
    ));
    HostSubpath { packed, out }
}

/// The comparator must flag the 6j contiguous-third addressing with NO device. This is the pure
/// half of the sub-path gate: it proves the judgement itself moves when the addressing is wrong,
/// so the ignored device mutation arms are not the only thing standing behind the instrument.
#[test]
fn the_comparator_flags_the_contiguous_third_qkv_reference() {
    let fixture = attention_probe::fixture();
    let correct = host_attention_subpath(&fixture, false);
    let wrong = host_attention_subpath(&fixture, true);
    let packed = gap(&wrong.packed, &correct.packed);
    let out = gap(&wrong.out, &correct.out);
    println!(
        "PURE-COMPARATOR attention-subpath contiguous-thirds packed_rel={:.6e} out_rel={:.6e} \
         bound={:.0e}",
        packed.rel, out.rel, ATTENTION_SUBPATH_REL_BOUND
    );
    assert!(
        packed.rel > ATTENTION_SUBPATH_REL_BOUND,
        "the 6j addressing must move the packed buffer past the sub-path bound"
    );
    assert!(
        out.rel > ATTENTION_SUBPATH_REL_BOUND,
        "the 6j addressing must move the sub-path output past the sub-path bound"
    );
}

// ---- G11/G12: the two P6.2 load-time folds (pure host, no GPU) -----------------

/// `(mismatch count, first (index, left bits, right bits))` under `to_bits`, so +/-0.0
/// and distinct NaN payloads are compared, not `==`-collapsed.
fn bit_diff(got: &[f32], want: &[f32]) -> (usize, Option<(usize, u32, u32)>) {
    assert_eq!(got.len(), want.len(), "bit comparison needs equal lengths");
    let mut mismatches = 0usize;
    let mut first = None;
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            mismatches += 1;
            if first.is_none() {
                first = Some((i, a.to_bits(), b.to_bits()));
            }
        }
    }
    (mismatches, first)
}

/// A whole-buffer fingerprint (FNV-1a 64 over the little-endian f32 bits), so the log
/// shows the BYTES moved instead of only that a comparison returned false.
fn fnv1a64(values: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// [`fnv1a64`] over the three `split_qkv` sections in `q`/`k`/`v` order.
fn qkv_fnv(qkv: &crate::vae::vit3d::Qkv) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for part in [&qkv.0, &qkv.1, &qkv.2] {
        for value in part {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    hash
}

/// One print per pure fold arm. These arms are BIT-EXACT comparisons, so there is no
/// `max_abs`/`rel` band to report: the load-bearing numbers are the `to_bits` mismatch
/// count and, for a mutation, the first mismatching index plus the two bit patterns
/// and whole-buffer fingerprints there. Evidence first, verdict second.
#[allow(clippy::too_many_arguments)]
fn print_bit_arm(
    tag: &str,
    op: &str,
    shape: &str,
    host: &str,
    mismatches: usize,
    first: Option<(usize, u32, u32)>,
    left_fnv: u64,
    right_fnv: u64,
    verdict: &str,
) {
    match first {
        Some((index, left, right)) => println!(
            "{tag:<16} op={op:<32} shape={shape:<22} host={host:<40} \
             bit_mismatches={mismatches} first_mismatch={index} left_bits=0x{left:08x} \
             right_bits=0x{right:08x} left_fnv={left_fnv:016x} right_fnv={right_fnv:016x} \
             {verdict}"
        ),
        None => println!(
            "{tag:<16} op={op:<32} shape={shape:<22} host={host:<40} \
             bit_mismatches={mismatches} left_fnv={left_fnv:016x} right_fnv={right_fnv:016x} \
             {verdict}"
        ),
    }
}

/// G11 (op-surface contract):
/// `fold_qkv_rows_interleaved_to_sections` moves WHOLE rows only, so
/// `split_qkv(fold(W)*x + fold(b), QkvLayout::Contiguous)` must equal
/// `split_qkv(W*x + b, QkvLayout::Interleaved)` bit for bit.
///
/// The mutation is the IDENTITY permutation -- a fold that does nothing. It MUST make
/// the comparison red; that is the proof the assertion pins the layout and is not a
/// tautology. (the P6.1 lesson: a `to_bits` end-to-end gate cannot catch "the addressing
/// is right but the wrong thing was fed in", and a bijection alone is blind to a wrong
/// `k` order, so this compares the fold's OUTPUT through `split_qkv` itself.)
#[test]
fn vit3d_qkv_fold_bit_exact() {
    use crate::vae::vit3d::{
        fold_qkv_rows_interleaved_to_sections, linear_rows, split_qkv, QkvLayout,
    };

    let (heads, dim_head, seq, in_features) = (3usize, 4usize, 2usize, 5usize);
    let out_features = 3 * heads * dim_head;
    let weight =
        crate::h3rand::h3_rand_f32("gate.vit3d_qkv_fold.weight", out_features * in_features);
    let bias = crate::h3rand::h3_rand_f32("gate.vit3d_qkv_fold.bias", out_features);
    let x = crate::h3rand::h3_rand_f32("gate.vit3d_qkv_fold.x", seq * in_features);

    // The host side: the checkpoint's per-head interleaved layout, read as such.
    let host_row = linear_rows(&x, seq, in_features, &weight, Some(&bias), out_features)
        .expect("host-row linear");
    let host_split =
        split_qkv(&host_row, seq, heads, dim_head, QkvLayout::Interleaved).expect("host split");

    // The device side: a plain GEMM over the folded rows, read as section order.
    let (folded_w, folded_b) =
        fold_qkv_rows_interleaved_to_sections(&weight, &bias, heads, dim_head)
            .expect("the contract's own shape must fold");
    let device_row = linear_rows(
        &x,
        seq,
        in_features,
        &folded_w,
        Some(&folded_b),
        out_features,
    )
    .expect("device-row linear");
    let device_split =
        split_qkv(&device_row, seq, heads, dim_head, QkvLayout::Contiguous).expect("device split");

    let (mismatches, first) = {
        let mut mismatches = 0usize;
        let mut first = None;
        for (left, right) in [
            (&device_split.0, &host_split.0),
            (&device_split.1, &host_split.1),
            (&device_split.2, &host_split.2),
        ] {
            let (m, f) = bit_diff(left, right);
            mismatches += m;
            if first.is_none() {
                first = f;
            }
        }
        (mismatches, first)
    };
    print_bit_arm(
        "GATED",
        "vit3d_qkv_fold_bit_exact",
        "[2, 3*3*4] row fold",
        "vae::vit3d::split_qkv (Interleaved)",
        mismatches,
        first,
        qkv_fnv(&device_split),
        qkv_fnv(&host_split),
        if mismatches == 0 { "pass" } else { "FAIL" },
    );
    assert_eq!(
        mismatches, 0,
        "the interleaved -> section fold must be bit-exact"
    );

    // ---- mutation: the identity permutation (the fold that does nothing) ----------
    let identity_split =
        split_qkv(&host_row, seq, heads, dim_head, QkvLayout::Contiguous).expect("identity split");
    let (id_mismatches, id_first) = {
        let mut mismatches = 0usize;
        let mut first = None;
        for (left, right) in [
            (&identity_split.0, &host_split.0),
            (&identity_split.1, &host_split.1),
            (&identity_split.2, &host_split.2),
        ] {
            let (m, f) = bit_diff(left, right);
            mismatches += m;
            if first.is_none() {
                first = f;
            }
        }
        (mismatches, first)
    };
    print_bit_arm(
        "MUTATION",
        "vit3d_qkv_fold_bit_exact(IDENTITY)",
        "[2, 3*3*4] no-op fold",
        "vae::vit3d::split_qkv (Interleaved)",
        id_mismatches,
        id_first,
        qkv_fnv(&identity_split),
        qkv_fnv(&host_split),
        if id_mismatches > 0 {
            "DETECTED"
        } else {
            "NOT-DETECTED"
        },
    );
    assert!(
        id_mismatches > 0,
        "the identity permutation must be red, or G11 is not load-bearing"
    );
}

/// G12 (op-surface contract): `fold_channel_scale_into_rows` is exactly
/// `w'[o*in_f+i] == w[o*in_f+i] * s[o]`, and with `s` all `1.0` the fold is a
/// BIT-FOR-BIT identity -- a fold that rounded when there was nothing to fold would be
/// introducing error it has no right to.
///
/// F2 is NOT bit-exact against the host's unfolded residual (`(x*W)*s` vs `x*(W*s)`,
/// op-surface contract): it is an accounting item, not an equivalence claim. Only the
/// fold's own arithmetic and the `s == 1` identity are pinned here.
///
/// The mutation is `s = 1.0000001`; it MUST make the `s == 1` identity assertion red.
#[test]
fn vit3d_scale_fold_identity() {
    use crate::vae::vit3d::fold_channel_scale_into_rows;

    // The contract's G12 geometry.
    let (out_features, in_features) = (4usize, 3usize);
    let weight =
        crate::h3rand::h3_rand_f32("gate.vit3d_scale_fold.weight", out_features * in_features);

    // The gated arm: s == 1 is the bit-for-bit identity.
    let ones = vec![1.0f32; out_features];
    let folded = fold_channel_scale_into_rows(&weight, &ones, out_features, in_features)
        .expect("the contract's own shape must fold");
    let (ones_mismatches, ones_first) = bit_diff(&folded, &weight);
    print_bit_arm(
        "GATED",
        "vit3d_scale_fold_identity",
        "[4, 3] s=1",
        "vae::vit3d::linear_rows (unfolded residual)",
        ones_mismatches,
        ones_first,
        fnv1a64(&folded),
        fnv1a64(&weight),
        if ones_mismatches == 0 { "pass" } else { "FAIL" },
    );
    assert_eq!(
        ones_mismatches, 0,
        "an all-ones channel scale must be a bit-for-bit identity"
    );

    // The element-wise contract: w'[o,i] is exactly the explicit product.
    let scale = crate::h3rand::h3_rand_f32("gate.vit3d_scale_fold.scale", out_features);
    let scaled = fold_channel_scale_into_rows(&weight, &scale, out_features, in_features)
        .expect("scaled fold");
    let mut explicit = vec![0.0f32; weight.len()];
    for o in 0..out_features {
        for i in 0..in_features {
            explicit[o * in_features + i] = weight[o * in_features + i] * scale[o];
        }
    }
    let (product_mismatches, product_first) = bit_diff(&scaled, &explicit);
    print_bit_arm(
        "GATED",
        "vit3d_scale_fold_product",
        "[4, 3] elementwise",
        "w[o*in_f+i]*s[o] (explicit product)",
        product_mismatches,
        product_first,
        fnv1a64(&scaled),
        fnv1a64(&explicit),
        if product_mismatches == 0 {
            "pass"
        } else {
            "FAIL"
        },
    );
    assert_eq!(
        product_mismatches, 0,
        "w'[o,in_f+i] must be exactly w[o,in_f+i]*s[o]"
    );

    // ---- mutation: a scale that is not 1.0 must break the identity ----------------
    let almost_ones = vec![1.000_000_1f32; out_features];
    let mutated = fold_channel_scale_into_rows(&weight, &almost_ones, out_features, in_features)
        .expect("mutated fold");
    let (mutated_mismatches, mutated_first) = bit_diff(&mutated, &weight);
    print_bit_arm(
        "MUTATION",
        "vit3d_scale_fold_identity(s=1.0000001)",
        "[4, 3] s=1.0000001",
        "vae::vit3d::linear_rows (unfolded residual)",
        mutated_mismatches,
        mutated_first,
        fnv1a64(&mutated),
        fnv1a64(&weight),
        if mutated_mismatches > 0 {
            "DETECTED"
        } else {
            "NOT-DETECTED"
        },
    );
    assert!(
        mutated_mismatches > 0,
        "s = 1.0000001 must be red, or G12 is not load-bearing"
    );
}

/// The attention sub-path
/// (`qkv_proj -> q/k norm -> RoPE -> FMHA (packed, Dense) -> out_proj`) device-vs-host at one
/// closure-legal geometry, so the attention segment is pinned even if some other part of the
/// full forward is still wrong.
///
/// The device side of the CORRECT arm is the REAL assembly: `attention_probe::run_assembly`
/// calls the existing private `forward_device::attention()` (mechanism R1b), so this instrument
/// cannot silently diverge from the addressing-sensitive steps it exists to pin. The two
/// MUTATION arms drive the test-only 6j reproduction (contiguous first/middle thirds) and MUST
/// move past the bound, which is what makes this a gate rather than a print.
///
/// Ignored by default because there is no device on a CPU host; the machine lease pre-check
/// collects it through `--ignored` with no driver change.
#[test]
#[ignore = "needs a real SM100 (B200) device via the broker"]
fn device_attention_subpath_matches_the_host_baseline() {
    let ops = Ops::open(0).unwrap_or_else(|reason| {
        panic!("mxh3 attention sub-path gate: Ops::open(0) refused: {reason}")
    });
    let mut gate = SubpathGate::default();
    let fixture = attention_probe::fixture();
    let correct = host_attention_subpath(&fixture, false);
    let rows = fixture.rows;
    let heads = fixture.arch.num_attention_heads;
    let head_dim = fixture.arch.attention_head_dim;

    gate.gated(
        "attention_subpath.packed",
        &format!("[{rows}, 3*{heads}*{head_dim}] packed qkv bf16"),
        "dit::norm::per_head_norm + dit::rope::apply_rope via packed_qkv_view",
        || {
            let device = attention_probe::run_assembly(&ops, &fixture, false)?;
            Ok(gap(&device.packed, &correct.packed))
        },
    );
    gate.gated(
        "attention_subpath.out",
        &format!("[{rows}, {}] out-proj bf16", fixture.arch.hidden_size),
        "dit::attention::sdpa_varlen(SegmentMask::None) + dit::adaln::linear",
        || {
            let device = attention_probe::run_assembly(&ops, &fixture, false)?;
            Ok(gap(&device.out, &correct.out))
        },
    );
    gate.mutation(
        "attention_subpath.packed+6j",
        "q/k as contiguous thirds",
        "the SAME correct host reference (adding stride pair)",
        || {
            let device = attention_probe::run_assembly(&ops, &fixture, true)?;
            Ok(gap(&device.packed, &correct.packed))
        },
    );
    gate.mutation(
        "attention_subpath.out+6j",
        "q/k as contiguous thirds",
        "the SAME correct host reference (adding stride pair)",
        || {
            let device = attention_probe::run_assembly(&ops, &fixture, true)?;
            Ok(gap(&device.out, &correct.out))
        },
    );

    println!(
        "ATTENTION SUB-PATH GATE: bound={:.0e} is PROVISIONAL; set the real bound from these \
         max_abs/rel numbers on the machine.",
        ATTENTION_SUBPATH_REL_BOUND
    );
    let failures = gate.finish();
    assert!(
        failures.is_empty(),
        "the attention sub-path device-vs-host gate moved past the provisional bound: {failures:#?}"
    );
}
