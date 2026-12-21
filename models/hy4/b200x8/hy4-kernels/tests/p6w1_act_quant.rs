//! The f32 activation-quantisation entry, its device-form twin, and the
//! dtype contract. Gates `G-P6-1.0` (host twin vs device form, bit for bit, plus
//! two constructive negatives) and `G-P6-1.3` (activation entry dtype = f32, bf16
//! only as a named A/B leg, per-(leg, layer) contract table, difference-rate
//! field present).
//!
//! # What can and cannot be judged without a device
//!
//! The compiled kernel (`cuda/hy4_act_quant.cu::hy4_act_quant_f32_kernel`) can
//! only run on a lease. What runs here is [`device_form`], a step-by-step
//! transcription of that kernel's instruction sequence; the transcription is
//! pinned to the kernel text by [`the_device_form_is_pinned_to_the_kernel_text`],
//! so a kernel edit that changes the arithmetic without changing the transcription
//! turns this file red instead of silently passing. The compiled-kernel comparison
//! is the lease lane and is **not** claimed here.
//!
//! # The two negatives
//!
//! `G-P6-1.0` is only worth anything if it can be broken by the two choices it
//! names, so both are constructed rather than argued:
//!
//! * [`negative_a_div_approx_turns_the_gate_red`] -- the device form with
//!   `div.approx` (`x * rcp.approx(scale)`, modelled at its documented 2-ulp
//!   worst case) instead of `__fdiv_rn`.
//! * [`negative_b_exp2_log2_ue8m0_turns_the_gate_red`] -- the device form with
//!   `exp2f(ceilf(log2f(scale)))` instead of the exponent-field UE8M0 coercion.
//!
//! Each asserts that the canonical form has zero differences first, so the red
//! belongs to the knob and not to a broken corpus.

#![cfg(target_os = "linux")]

use std::fs;
use std::path::{Path, PathBuf};

use hy4_kernels::act_quant::device_form::{self, DivideForm, Knobs, Ue8m0Form, CANONICAL};
use hy4_kernels::act_quant::{act_dequant_dynamic_f32_host, act_quant_dynamic_f32_host};
use hy4_kernels::dequant::{bf16_to_f32, ceil_to_ue8m0, f32_to_bf16_rne, f32_to_e4m3_rne};
use hy4_kernels::fp8_layout::{act_groups, ACT_QUANT_EPS, FP8_E4M3_MAX};
use hy4_kernels::{Fp8Error, Fp8ScaleFmt};

/// Two 1x128 groups per row, so a scale that leaks across the 128-column boundary
/// is visible as a digest difference and not just as a rounding difference.
const COLS: u32 = 256;

/// The kernel's 128-column group side.
const GROUP: usize = 128;

// ---------------------------------------------------------------------------
// The adversarial corpus
// ---------------------------------------------------------------------------

/// One row of the corpus: a label, the group's intended absolute maximum and the
/// hand-placed values that make the class adversarial.
struct RowSpec {
    label: &'static str,
    amax: f32,
    specials: &'static [f32],
}

/// Every input class `G-P6-1.0` names, plus the two the negatives need.
///
/// The corpus is written out rather than generated so a reviewer can check each
/// class against the e4m3 grid by hand: near the format maximum, e4m3 denormals,
/// exact RNE ties, `0`, `-0`, f32 subnormals, and a scale that sits one ulp above
/// a power of two (where `exp2f(ceilf(log2f(x)))` and the exponent field part
/// ways). `inf`/`nan` are a refusal class, not a corpus row (see
/// [`non_finite_input_is_a_named_refusal_in_both_forms`]).
const ROW_SPECS: [RowSpec; 7] = [
    RowSpec {
        label: "near-e4m3-max",
        amax: 448.0,
        specials: &[
            448.0,
            -448.0,
            447.99997,
            -447.99997,
            224.0,
            -224.0,
            0.0,
            -0.0,
        ],
    },
    RowSpec {
        label: "e4m3-denormals",
        amax: 1.0,
        specials: &[
            1.0,
            -1.0,
            0.001953125,   // 2**-9, the first e4m3 subnormal step
            -0.0009765625, // 2**-10
            0.0029296875,  // 3 * 2**-10
            0.000000059604645, // 2**-24, rounds to zero
            -0.000000059604645,
        ],
    },
    RowSpec {
        label: "exact-ties",
        // 1344 / 448 = 3 exactly, so the quotients below are exact ties on the
        // e4m3 grid and round-to-nearest-even decides them.
        amax: 1344.0,
        specials: &[
            1344.0,
            25.5,  // 8.5  -> tie between 8 and 9   -> 8 (even)
            28.5,  // 9.5  -> tie between 9 and 10  -> 10 (even)
            31.5,  // 10.5 -> tie between 10 and 11 -> 10 (even)
            37.5,  // 12.5 -> tie between 12 and 13 -> 12 (even)
            43.5,  // 14.5 -> tie between 14 and 15 -> 14 (even)
            -25.5,
            3.0, // quotient 1.0, the first normal step
        ],
    },
    RowSpec {
        label: "all-zero",
        amax: 0.0,
        specials: &[],
    },
    RowSpec {
        label: "negative-zero",
        amax: 0.0,
        specials: &[],
    },
    RowSpec {
        label: "f32-subnormals",
        amax: 1.4e-38,
        specials: &[
            1.4e-38,
            1.0e-40,
            -1.0e-40,
            5.0e-40,
            1.4e-45, // the smallest positive f32 subnormal
            -1.4e-45,
        ],
    },
    RowSpec {
        label: "ue8m0-power-of-two-edge",
        // 448 * 2**-8 * (1 + 2**-23): the scale is one ulp above 2**-8, where a
        // correctly rounded log2f returns exactly -8 and the exponent field
        // returns 2**-7.
        amax: 448.0 * 0.00390625 * (1.0 + 1.0 / 8388608.0),
        specials: &[
            448.0 * 0.00390625 * (1.0 + 1.0 / 8388608.0),
            -448.0 * 0.00390625 * (1.0 + 1.0 / 8388608.0),
            0.0009765625,
            -0.0009765625,
            0.0,
        ],
    },
];

/// Deterministic spread used to pad a group; exactly zero for the zero rows.
fn pad(row: usize, g: usize, i: usize, amax: f32) -> f32 {
    if amax == 0.0 {
        // The two zero rows differ only in the sign of their elements.
        return if row == 4 { -0.0 } else { 0.0 };
    }
    // A different pattern per (row, group) so a boundary leak changes the digest.
    let width = 1.0 + ((row * 3 + g * 5) % 7) as f32;
    let phase = (i as f32 + 1.0) / (GROUP as f32 + 1.0);
    let magnitude = amax * (0.05 + 0.9 * ((phase * width) % 1.0));
    if (i + row + g).is_multiple_of(2) {
        magnitude
    } else {
        -magnitude
    }
}

/// Build the `[rows, COLS]` corpus and its per-row labels.
fn corpus() -> (Vec<f32>, Vec<&'static str>) {
    let mut values = Vec::with_capacity(ROW_SPECS.len() * COLS as usize);
    let mut labels = Vec::with_capacity(ROW_SPECS.len());
    for (r, spec) in ROW_SPECS.iter().enumerate() {
        labels.push(spec.label);
        for g in 0..(COLS as usize / GROUP) {
            let mut group = vec![0.0f32; GROUP];
            if g == 0 {
                for (i, &v) in spec.specials.iter().enumerate() {
                    group[i] = v;
                }
            }
            for (i, slot) in group.iter_mut().enumerate() {
                if *slot == 0.0 && !(g == 0 && i < spec.specials.len() && spec.specials[i] == 0.0)
                {
                    *slot = pad(r, g, i, spec.amax);
                }
            }
            values.extend_from_slice(&group);
        }
    }
    (values, labels)
}

/// Run the host twin on the corpus.
fn host_run(x: &[f32], rows: u32, fmt: Fp8ScaleFmt) -> (Vec<u8>, Vec<f32>) {
    let groups = act_groups(COLS).expect("256 columns is two groups");
    let mut q = vec![0u8; x.len()];
    let mut s = vec![0.0f32; rows as usize * groups as usize];
    act_quant_dynamic_f32_host(x, &mut q, &mut s, rows, COLS, fmt)
        .expect("the host twin accepts the corpus");
    (q, s)
}

/// Run the device form on the corpus under the given knobs.
fn device_run(
    x: &[f32],
    rows: u32,
    fmt: Fp8ScaleFmt,
    knobs: Knobs,
) -> (Vec<u8>, Vec<f32>) {
    let groups = act_groups(COLS).expect("256 columns is two groups");
    let mut q = vec![0u8; x.len()];
    let mut s = vec![0.0f32; rows as usize * groups as usize];
    device_form::quantize_f32(x, &mut q, &mut s, rows, COLS, fmt, knobs)
        .expect("the device form accepts the corpus");
    (q, s)
}

/// The kernel's own knobs.
fn canonical() -> Knobs {
    CANONICAL
}

/// The first byte where two `q` buffers differ, or `None`.
fn first_q_difference(a: &[u8], b: &[u8]) -> Option<(usize, u8, u8)> {
    a.iter()
        .zip(b)
        .enumerate()
        .find(|(_, (x, y))| x != y)
        .map(|(i, (x, y))| (i, *x, *y))
}

fn describe(index: usize) -> String {
    format!("row={} col={}", index / COLS as usize, index % COLS as usize)
}

// ---------------------------------------------------------------------------
// G-P6-1.0: the host twin and the device form are bitwise equal
// ---------------------------------------------------------------------------

#[test]
fn the_host_twin_and_the_device_form_are_bitwise_equal() {
    let (x, labels) = corpus();
    let rows = labels.len() as u32;
    let mut checked = 0usize;
    for fmt in [Fp8ScaleFmt::F32, Fp8ScaleFmt::Ue8m0] {
        let (hq, hs) = host_run(&x, rows, fmt);
        let (dq, ds) = device_run(&x, rows, fmt, CANONICAL);
        assert_eq!(hq.len(), dq.len(), "the two forms cover the same grid");
        assert_eq!(hs.len(), ds.len(), "the two forms emit the same scale grid");
        if let Some((i, a, b)) = first_q_difference(&hq, &dq) {
            panic!(
                "G-P6-1.0: host and device forms disagree on the f32 entry ({}): \
                 host_code={a:#04x} device_code={b:#04x} x={:e}",
                describe(i),
                x[i]
            );
        }
        for (index, (a, b)) in hs.iter().zip(&ds).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "G-P6-1.0: scale bits differ at group {index} ({fmt:?}): \
                 host={:#010x} device={:#010x}",
                a.to_bits(),
                b.to_bits()
            );
        }
        if fmt.is_ue8m0() {
            for (index, s) in hs.iter().enumerate() {
                assert!(
                    *s == 0.0 || (s.to_bits() & 0x007F_FFFF) == 0,
                    "a ue8m0 scale must be a power of two, group {index} is {s:e}"
                );
            }
        }
        checked += hq.len() + hs.len();
        println!(
            "p6w1-act-quant host_device=bitwise q_bytes={} s_bits={} classes={} fmt={fmt:?}",
            hq.len(),
            hs.len(),
            labels.len(),
        );
    }
    assert_eq!(checked, 2 * (x.len() + 2 * labels.len()));
    println!(
        "p6w1-act-quant input_classes={:?}",
        ROW_SPECS.iter().map(|r| r.label).collect::<Vec<_>>()
    );
}

/// The scale derivation is `amax / 448` with the kernel's `1e-10` floor, so a
/// zero group gets exactly `1e-10 / 448` and the e4m3 bytes are zeros, never NaN
/// and never a sentinel. `-0.0` keeps its sign bit through the encoder.
#[test]
fn an_all_zero_group_gets_the_floor_scale_and_no_non_finite_code() {
    let floor_scale = ACT_QUANT_EPS / FP8_E4M3_MAX;
    for (label, fill) in [("all-zero", 0.0f32), ("negative-zero", -0.0f32)] {
        let x = vec![fill; 2 * COLS as usize];
        for fmt in [Fp8ScaleFmt::F32, Fp8ScaleFmt::Ue8m0] {
            let (hq, hs) = host_run(&x, 2, fmt);
            let (dq, ds) = device_run(&x, 2, fmt, CANONICAL);
            let want_scale = if fmt.is_ue8m0() {
                // The ue8m0 state floors again at 1e-10 and coerces to a power of two.
                ceil_to_ue8m0(floor_scale.max(ACT_QUANT_EPS))
                    .expect("the floor scale is finite")
            } else {
                floor_scale
            };
            for s in hs.iter().chain(ds.iter()) {
                assert_eq!(
                    s.to_bits(),
                    want_scale.to_bits(),
                    "{label}/{fmt:?}: a zero group must carry the floor scale, got {s:e}"
                );
                assert!(s.is_finite() && *s > 0.0, "the floor scale is positive");
            }
            let want_code = if fill.is_sign_negative() { 0x80 } else { 0x00 };
            for code in hq.iter().chain(dq.iter()) {
                assert_eq!(
                    *code, want_code,
                    "{label}/{fmt:?}: a zero element must encode as {want_code:#04x}"
                );
            }
        }
    }
}

/// `cols % 128 != 0`, `rows == 0` and a non-finite activation are all named
/// refusals in both forms; a non-finite value does not become a sentinel code.
#[test]
fn non_finite_input_is_a_named_refusal_in_both_forms() {
    // 130 columns: the kernel's own `cols % 128 != 0` refusal.
    let mut q = vec![0u8; 130];
    let mut s = vec![0.0f32; 2];
    let err = act_quant_dynamic_f32_host(&[1.0f32; 130], &mut q, &mut s, 1, 130, Fp8ScaleFmt::F32)
        .expect_err("130 columns must be refused");
    println!("p6w1-act-quant refusal cols-130: {err}");
    assert!(err.to_string().contains("128"), "the refusal names 128: {err}");
    let err = device_form::quantize_f32_canonical(
        &[1.0f32; 130],
        &mut q,
        &mut s,
        1,
        130,
        Fp8ScaleFmt::F32,
    )
    .expect_err("130 columns must be refused by the device form too");
    assert!(err.to_string().contains("128"), "the refusal names 128: {err}");

    // rows == 0.
    let err = act_quant_dynamic_f32_host(&[], &mut [], &mut [], 0, COLS, Fp8ScaleFmt::F32)
        .expect_err("zero rows must be refused");
    assert!(err.to_string().contains("zero activation rows"), "{err}");

    // Non-finite activations: the same named refusal, not a code.
    for poison in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut x = vec![1.0f32; COLS as usize];
        x[65] = poison;
        let mut q = vec![0u8; x.len()];
        let mut s = vec![0.0f32; 2];
        let host = act_quant_dynamic_f32_host(&x, &mut q, &mut s, 1, COLS, Fp8ScaleFmt::F32)
            .expect_err("a non-finite activation must be refused by the host twin");
        let device = device_form::quantize_f32_canonical(
            &x,
            &mut q,
            &mut s,
            1,
            COLS,
            Fp8ScaleFmt::F32,
        )
        .expect_err("a non-finite activation must be refused by the device form");
        assert_eq!(
            format!("{host}"),
            format!("{device}"),
            "both forms must refuse with the same named error ({poison})"
        );
        assert!(matches!(host, Fp8Error::InvalidArgument(_)), "{host}");
        assert!(
            q.iter().all(|c| c == &0u8),
            "a refused row must not leave sentinel codes behind"
        );
    }
}

/// The e4m3 encode rule the kernel issues (`cvt.rn.satfinite.e4m3x2.f32`) for the
/// codes a saturating convert is easy to get wrong: the format maximum, the
/// values just either side of it, and the two non-finite classes.
#[test]
fn the_e4m3_encode_rule_matches_the_saturating_convert() {
    let cases: [(f32, u8, &str); 12] = [
        (0.0, 0x00, "zero"),
        (-0.0, 0x80, "negative zero keeps its sign"),
        (448.0, 0x7E, "the format maximum"),
        (-448.0, 0xFE, "the negative format maximum"),
        (447.99997, 0x7E, "just below the maximum rounds to it"),
        (448.00003, 0x7E, "above the maximum saturates"),
        (-448.00003, 0xFE, "negative saturation"),
        (1.0, 0x38, "one"),
        (0.001953125, 0x01, "the first subnormal step"),
        (f32::INFINITY, 0x7E, "inf saturates: the format has no infinity"),
        (f32::NEG_INFINITY, 0xFE, "negative inf saturates"),
        (f32::NAN, 0x7F, "nan is the format's NaN code"),
    ];
    for (value, want, why) in cases {
        assert_eq!(f32_to_e4m3_rne(value), want, "{why}: {value}");
    }
}

/// The dequant half of the entry: `x' = e4m3(q) * s`, one exact decode and one
/// f32 multiply per element, and the round trip stays inside the D2 half-step
/// bound (`B-QUANT`): `|x' - x| <= 0.5 * 2^-3 * max(|x|, scale)` per group.
///
/// The bound is a property of the construction, not a measured tolerance, so it is
/// asserted here (the `B-QUANT` lane still has to measure the *engine* on a
/// lease). The three per-element quantiles are printed as observations only.
#[test]
fn the_dequant_returns_f32_and_inverts_the_codebook() {
    let (x, labels) = corpus();
    let rows = labels.len() as u32;
    let (q, s) = host_run(&x, rows, Fp8ScaleFmt::F32);
    let mut back = vec![0.0f32; x.len()];
    act_dequant_dynamic_f32_host(&q, &s, &mut back, rows, COLS).expect("the dequant runs");
    assert_eq!(back.len(), x.len(), "the dequant returns the full f32 tensor");

    // The dequant is exactly the codebook decode times the group scale.
    for (i, &value) in back.iter().enumerate() {
        let want = hy4_kernels::dequant::e4m3_to_f32(q[i])
            * s[(i / COLS as usize) * 2 + (i % COLS as usize) / GROUP];
        assert_eq!(
            value.to_bits(),
            want.to_bits(),
            "the dequant must be e4m3(code) * scale at {i}"
        );
    }

    // D2 (`B-QUANT`): half an e4m3 step, normalised by max(|x|, scale).
    let step_rel = 0.5f32 * 0.125; // 0.5 * 2^-3
    let mut ratios: Vec<f32> = Vec::with_capacity(x.len());
    let mut worst_ratio = 0.0f32;
    for (i, &value) in back.iter().enumerate() {
        let group = (i / COLS as usize) * 2 + (i % COLS as usize) / GROUP;
        let scale = s[group];
        let denom = x[i].abs().max(scale);
        let ratio = (value - x[i]).abs() / denom;
        if ratio > worst_ratio {
            worst_ratio = ratio;
        }
        ratios.push(ratio);
    }
    ratios.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in a ratio"));
    let at = |p: usize| ratios[(ratios.len() - 1) * p / 100];
    println!(
        "p6w1-act-quant dequant=f32 roundtrip_b_quant_max_rel={worst_ratio:.6} \
         p50={:.6} p99={:.6} bound={step_rel:.6} (observation: the quantiles; the bound is D2)",
        at(50),
        at(99)
    );
    assert!(
        worst_ratio <= step_rel,
        "B-QUANT: max |dequant(q(x)) - x| / max(|x|, scale) = {worst_ratio} exceeds half an \
         e4m3 step ({step_rel})"
    );

    // Named refusals: the half must not invent a shape.
    let mut short = vec![0.0f32; x.len() - 1];
    let err = act_dequant_dynamic_f32_host(&q, &s, &mut short, rows, COLS)
        .expect_err("a short output buffer must be refused");
    assert!(err.to_string().contains("dequantized buffer"), "{err}");
    let err = act_dequant_dynamic_f32_host(&q, &s, &mut back, rows, 130)
        .expect_err("130 columns must be refused");
    assert!(err.to_string().contains("128"), "{err}");
}

// ---------------------------------------------------------------------------
// G-P6-1.0 negatives: each must be red, by name
// ---------------------------------------------------------------------------

#[test]
fn negative_a_div_approx_turns_the_gate_red() {
    let (x, labels) = corpus();
    let rows = labels.len() as u32;
    let fmt = Fp8ScaleFmt::F32;
    // The canonical device form is green first, so the red below belongs to the knob.
    let (hq, _hs) = host_run(&x, rows, fmt);
    let (cq, _cs) = device_run(&x, rows, fmt, canonical());
    assert!(
        first_q_difference(&hq, &cq).is_none(),
        "the canonical device form must be bitwise equal before a negative is run"
    );

    let (aq, _as) = device_run(
        &x,
        rows,
        fmt,
        Knobs {
            divide: DivideForm::ApproxReciprocal,
            ue8m0: Ue8m0Form::ExponentField,
        },
    );
    let differing = hq.iter().zip(&aq).filter(|(a, b)| a != b).count();
    let (i, host_code, device_code) = first_q_difference(&hq, &aq).unwrap_or_else(|| {
        panic!(
            "NEG-div-approx: replacing __fdiv_rn with the div.approx reciprocal-multiply did \
             not change a single byte; the gate would be unable to see the fork it names"
        )
    });
    println!(
        "p6w1-act-quant NEG-div-approx red: div=ApproxReciprocal q_bytes_differing={differing} \
         first={} x={:e} host_code={host_code:#04x} device_code={device_code:#04x}",
        describe(i),
        x[i]
    );
    // The exact tie is the constructive witness: 25.5 / 3 is 8.5, which
    // round-to-nearest-even takes to 8; any reciprocal error moves it above the
    // tie, where it rounds to 9.
    assert_eq!(host_code, 0x50, "the even side of the tie is code 8");
    assert_eq!(device_code, 0x51, "the approximate quotient lands on 9");
    assert!(differing >= 1);
}

#[test]
fn negative_b_exp2_log2_ue8m0_turns_the_gate_red() {
    let (x, labels) = corpus();
    let rows = labels.len() as u32;
    let fmt = Fp8ScaleFmt::Ue8m0;
    // Green first: the exponent-field form is bitwise equal.
    let (hq, hs) = host_run(&x, rows, fmt);
    let (cq, cs) = device_run(&x, rows, fmt, canonical());
    assert!(
        first_q_difference(&hq, &cq).is_none() && hs.iter().zip(&cs).all(|(a, b)| a.to_bits() == b.to_bits()),
        "the canonical ue8m0 device form must be bitwise equal before a negative is run"
    );

    // The knob only touches the ue8m0 state: in the f32 state it changes nothing.
    let (fq, fs) = device_run(
        &x,
        rows,
        Fp8ScaleFmt::F32,
        Knobs {
            divide: DivideForm::FdivRn,
            ue8m0: Ue8m0Form::Exp2Log2,
        },
    );
    let (hqf, hsf) = host_run(&x, rows, Fp8ScaleFmt::F32);
    assert!(
        fq == hqf && fs.iter().zip(&hsf).all(|(a, b)| a.to_bits() == b.to_bits()),
        "the ue8m0 derivation knob must not affect the f32-scale state"
    );

    let (lq, ls) = device_run(
        &x,
        rows,
        fmt,
        Knobs {
            divide: DivideForm::FdivRn,
            ue8m0: Ue8m0Form::Exp2Log2,
        },
    );
    let differing = hq.iter().zip(&lq).filter(|(a, b)| a != b).count();
    let (g, a, b) = hs
        .iter()
        .zip(&ls)
        .enumerate()
        .find(|(_, (a, b))| a.to_bits() != b.to_bits())
        .map(|(g, (a, b))| (g, a.to_bits(), b.to_bits()))
        .unwrap_or_else(|| {
            panic!(
                "NEG-ue8m0-log2: replacing the exponent-field ue8m0 coercion with \
                 exp2f(ceilf(log2f(x))) did not change a single scale bit; the gate would \
                 be unable to see the fork it names"
            )
        });
    println!(
        "p6w1-act-quant NEG-ue8m0-log2 red: ue8m0=Exp2Log2 q_bytes_differing={differing} \
         first_scale_group={g} exponent_field={a:#010x} exp2_log2={b:#010x}"
    );
    assert!(
        differing > GROUP / 2,
        "a scale error moves most of a group's codes, got {differing}"
    );
    assert_eq!(g / 2, 6, "the witness is the power-of-two-edge row");
    assert_eq!(a, 0x3c00_0000, "the exponent-field scale is 2**-7");
    assert_eq!(b, 0x3b80_0000, "exp2(ceil(log2)) lands one power of two low");
}

// ---------------------------------------------------------------------------
// The transcription is pinned to the kernel text
// ---------------------------------------------------------------------------

fn crate_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The device-form transcription must stay a transcription: the kernel's exactness
/// choices have to be visible in its text, in the f32 entry only, and the two
/// temptations the negatives model must not appear in the kernel's arithmetic.
#[test]
fn the_device_form_is_pinned_to_the_kernel_text() {
    let text = fs::read_to_string(crate_root().join("cuda/hy4_act_quant.cu"))
        .expect("the activation-quantisation kernel is in the tree");
    let f32_entry = text
        .split("hy4_act_quant_f32_kernel")
        .nth(1)
        .expect("the f32 kernel exists");
    // The kernel body and its launch wrapper are one entry: the wrapper carries
    // the `cols % 128` refusal, the kernel body the arithmetic.
    let entry_body = f32_entry;
    for (needle, why) in [
        ("__fdiv_rn(value, scale)", "the division must be the exact one"),
        ("__fdiv_rn(reduction[0], kE4m3Max)", "the scale derivation is an exact division"),
        ("__nv_cvt_float_to_fp8(quantized, __NV_SATFINITE, __NV_E4M3)", "the saturating RNE convert"),
        ("fminf(fmaxf(quantized, -kE4m3Max), kE4m3Max)", "the +/-448 clamp"),
        ("hy4_ceil_to_ue8m0", "the ue8m0 coercion is the exponent-field helper"),
        ("cols % 128u != 0u", "the 1x128 grid has no partial group"),
    ] {
        assert!(
            entry_body.contains(needle),
            "the f32 kernel body lost `{needle}` ({why}); the device-form transcription \
             would no longer describe it"
        );
    }
    for (needle, why) in [
        ("log2f", "exp2f(log2f()) is the negative, not the kernel"),
        ("exp2f", "exp2f(log2f()) is the negative, not the kernel"),
        ("__expf", "an approximate transcendental has no place in the scale"),
    ] {
        assert!(
            !entry_body.contains(needle),
            "the f32 kernel body gained `{needle}` ({why})"
        );
    }
    // The exponent-field helper is the bf16 kernel's own; it must still be there
    // and must not have been replaced by a transcendental.
    let helper = text
        .split("hy4_ceil_to_ue8m0(float x)")
        .nth(1)
        .expect("the ue8m0 helper exists");
    let helper_body = helper.split("__device__").next().unwrap_or(helper);
    assert!(
        helper_body.contains("exp_field") && helper_body.contains("mant_field"),
        "the ue8m0 helper is exponent-field arithmetic"
    );
    // The Rust side must still declare the symbol the wrapper launches.
    let rust = fs::read_to_string(crate_root().join("src/hy4/act_quant.rs"))
        .expect("the host twin is in the tree");
    assert!(
        rust.contains("fn hy4_act_quant_f32_dynamic("),
        "the device wrapper must declare the f32 entry symbol"
    );
    assert!(
        rust.contains("pub fn act_quant_dynamic_f32_host("),
        "the host twin must exist"
    );
    println!("p6w1-act-quant kernel_text_pinned=YES symbol=hy4_act_quant_f32_dynamic");
}

// ---------------------------------------------------------------------------
// G-P6-1.3: dtype contract, per (leg, layer), presence only
// ---------------------------------------------------------------------------

/// The contract fixture, relative to this crate.
const CONTRACT_PATH: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/p6w1_dtype_contract.txt");

/// The ASCII marker the code-side check looks for in the parameter-contract doc.
const DOC_MARKER: &str = "p6w1-activation-quant-entry";

/// The keys every `(leg, layer)` row must carry, and the two the file must.
///
/// `G-P6-1.3`③ judges **presence only**: the values below are observations that
/// a lease refreshes, so the parser demands the field, never a number.
const ROW_FIELDS: [&str; 9] = [
    "leg",
    "layer",
    "weight_dtype",
    "activation_dtype",
    "activation_entry",
    "block",
    "act_block",
    "use_ue8m0",
    "w8a8_cover",
];
const FILE_FIELDS: [&str; 7] = [
    "contract_version",
    "gate",
    "activation_entry_dtype",
    "bf16_entry",
    "k_set",
    "k_source",
    "w8a8_cover",
];

/// The four buckets the cover line must name, presence only.
const COVER_BUCKETS: [&str; 4] = ["device:0-77", "device:78", "host:0-77", "host:78"];

/// The K values `G-P6-1.3` pins, each asserted `% 128 == 0`: the in_dim of every FP8
/// projection the w8a8 arm quantizes for (the fixture names the config field of each).
const K_SET: [u32; 5] = [6144, 2048, 512, 16384, 18432];

/// One `key=value` record of the contract fixture.
type Record = Vec<(String, String)>;

fn parse_contract(text: &str) -> Result<(Record, Vec<Record>), String> {
    let mut header: Vec<(String, String)> = Vec::new();
    let mut rows: Vec<Vec<(String, String)>> = Vec::new();
    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut record: Vec<(String, String)> = Vec::new();
        for token in line.split_whitespace() {
            let (key, value) = token.split_once('=').ok_or_else(|| {
                format!(
                    "p6w1-contract: line {} has a token without '=': '{token}'",
                    line_no + 1
                )
            })?;
            if record.iter().any(|(k, _)| k == key) {
                return Err(format!(
                    "p6w1-contract: line {} repeats the key '{key}'",
                    line_no + 1
                ));
            }
            record.push((key.to_string(), value.to_string()));
        }
        if record.iter().any(|(k, _)| k == "leg") {
            rows.push(record);
        } else {
            for entry in record {
                if header.iter().any(|(k, _)| *k == entry.0) {
                    return Err(format!(
                        "p6w1-contract: the header repeats '{}'",
                        entry.0
                    ));
                }
                header.push(entry);
            }
        }
    }
    Ok((header, rows))
}

fn lookup<'a>(fields: &'a [(String, String)], key: &str) -> Option<&'a str> {
    fields
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// Judge the contract fixture.
///
/// Presence is the gate; the K set is the one value the spec makes a contract
/// (`K % 128 == 0` for each), and the activation entry dtype is the row
/// `G-P6-1.3`① names.
fn check_contract(text: &str) -> Result<usize, String> {
    let (header, rows) = parse_contract(text)?;
    for field in FILE_FIELDS {
        if lookup(&header, field).is_none() {
            return Err(format!("p6w1-contract: the header has no '{field}' field"));
        }
    }
    if lookup(&header, "activation_entry_dtype") != Some("f32") {
        return Err(
            "p6w1-contract: the activation entry dtype must be declared f32 (bf16 is an A/B leg)"
                .to_string(),
        );
    }
    if lookup(&header, "bf16_entry") != Some("ab-only") {
        return Err(
            "p6w1-contract: the bf16 entry must be declared ab-only, never the default".to_string(),
        );
    }
    let k_text = lookup(&header, "k_set").expect("checked above");
    let mut ks: Vec<u32> = Vec::new();
    for token in k_text.split(',') {
        let k: u32 = token
            .parse()
            .map_err(|_| format!("p6w1-contract: k_set entry '{token}' is not a number"))?;
        if !k.is_multiple_of(128) {
            return Err(format!(
                "p6w1-contract: k={k} is not a multiple of 128; the 1x128 blocking contract \
                 cannot cover it"
            ));
        }
        ks.push(k);
    }
    ks.sort_unstable();
    let mut want = K_SET;
    want.sort_unstable();
    if ks != want {
        return Err(format!(
            "p6w1-contract: k_set={ks:?} is not the pinned set {want:?}"
        ));
    }
    // Every K must say where it was derived from (presence, not value).
    let k_source = lookup(&header, "k_source").expect("checked above");
    for k in K_SET {
        if !k_source.split(',').any(|entry| entry.starts_with(&format!("{k}:"))) {
            return Err(format!(
                "p6w1-contract: k={k} has no k_source= entry; an underived K is a claim, not \
                 a contract"
            ));
        }
    }
    // The cover line must name all four buckets, including the two uncovered ones:
    // "the whole model is w8a8" is not expressible without deleting a field.
    let cover = lookup(&header, "w8a8_cover").expect("checked above");
    for bucket in COVER_BUCKETS {
        if !cover.split(',').any(|entry| entry.starts_with(bucket)) {
            return Err(format!(
                "p6w1-contract: w8a8_cover= does not name '{bucket}'; the host leg and layer 78 \
                 may not be dropped from the cover statement"
            ));
        }
    }
    let mut seen: Vec<(String, String)> = Vec::new();
    for row in &rows {
        for field in ROW_FIELDS {
            if lookup(row, field).is_none() {
                return Err(format!(
                    "p6w1-contract: the (leg={}, layer={}) row has no '{field}' field",
                    lookup(row, "leg").unwrap_or("?"),
                    lookup(row, "layer").unwrap_or("?")
                ));
            }
        }
        if lookup(row, "w8a8_cover").unwrap_or("").is_empty() {
            return Err("p6w1-contract: a row's w8a8_cover= is empty".to_string());
        }
        let key = (
            lookup(row, "leg").unwrap().to_string(),
            lookup(row, "layer").unwrap().to_string(),
        );
        if seen.contains(&key) {
            return Err(format!(
                "p6w1-contract: the (leg={}, layer={}) row appears twice",
                key.0, key.1
            ));
        }
        seen.push(key);
    }
    for (leg, layer) in [
        ("device", "0-77"),
        ("device", "78"),
        ("host", "0-77"),
        ("host", "78"),
    ] {
        if !seen
            .iter()
            .any(|(l, y)| l == leg && y == layer)
        {
            return Err(format!(
                "p6w1-contract: the (leg={leg}, layer={layer}) row is missing; every leg and \
                 layer bucket needs its own dtype declaration"
            ));
        }
    }
    Ok(rows.len())
}

/// The parameter-contract doc is `G-P6-1.3`①'s only carrier, so the doc side is
/// checked too: an ASCII marker line inside the section that declares the entry.
///
/// The doc's filename is not ASCII, so the scan is by marker over every `*.md` in
/// the documents directory rather than by path.
fn check_doc_marker(docs_dir: &Path) -> Result<PathBuf, String> {
    let mut found = Vec::new();
    let entries = fs::read_dir(docs_dir)
        .map_err(|err| format!("p6w1-contract: cannot list {}: {err}", docs_dir.display()))?;
    for entry in entries {
        let path = entry.map_err(|err| err.to_string())?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        if !text.contains(DOC_MARKER) {
            continue;
        }
        let section = &text[text.find(DOC_MARKER).unwrap()..];
        for needle in ["f32", "bf16", "A/B", "use_ue8m0"] {
            if !section.contains(needle) {
                return Err(format!(
                    "p6w1-contract: the section marked '{DOC_MARKER}' does not declare \
                     '{needle}'"
                ));
            }
        }
        found.push(path);
    }
    match found.len() {
        0 => Err(format!(
            "p6w1-contract: no doc under {} carries the '{DOC_MARKER}' marker; the activation \
             entry dtype row has no carrier",
            docs_dir.display()
        )),
        1 => Ok(found.pop().unwrap()),
        n => Err(format!(
            "p6w1-contract: {n} docs carry the '{DOC_MARKER}' marker; the row must have one \
             carrier"
        )),
    }
}

// The check against the internal contract documents; only the internal tree has the
// module (it is not part of the public sources).
#[cfg(hy4_internal)]
mod p6w1_internal;

/// The internal tree switches the internal tests on. The public snapshot leaves out both
/// INTERNAL-ONLY.txt and scripts/oss/internal/, so the internal tree is recognised by the
/// latter; without this, a missing list file only switches the internal tests off, and the
/// crate's own cfg test still passes. (It lives here, not in src/lib.rs: that file is a
/// refrozen copy of the source line's crate root and takes no hy4-only additions.)
#[test]
fn the_internal_tree_builds_the_internal_tests() {
    let root = crate_root().join("../../../..");
    if root.join("scripts/oss/internal").is_dir() && !cfg!(hy4_internal) {
        panic!(
            "this is the internal tree, but hy4_internal is off: models/hy4/b200x8/INTERNAL-ONLY.txt \
             is missing, so the internal tests are not compiled"
        );
    }
}

#[test]
fn a_contract_row_missing_a_field_is_red_by_name() {
    let text = fs::read_to_string(CONTRACT_PATH).expect("the contract fixture is in the tree");
    check_contract(&text).expect("the fixture is well formed before a negative is run");
    let mutated = text.replace("use_ue8m0=false block=128x128", "block=128x128");
    assert_ne!(mutated, text, "the mutation must change the fixture");
    let err = check_contract(&mutated).expect_err("a row without use_ue8m0 must be red");
    println!("p6w1-contract NEG-missing-field red: {err}");
    assert!(err.contains("use_ue8m0"), "the refusal names the field: {err}");
}

#[test]
fn a_cover_line_without_the_host_leg_is_red_by_name() {
    let text = fs::read_to_string(CONTRACT_PATH).expect("the contract fixture is in the tree");
    let header_cover = text
        .lines()
        .find(|line| line.starts_with("w8a8_cover="))
        .expect("the fixture has a cover line")
        .to_string();
    let mutated = text.replace(&header_cover, "w8a8_cover=device:0-77=covered");
    assert_ne!(mutated, text, "the mutation must change the fixture");
    let err = check_contract(&mutated).expect_err("a cover line without the host leg must be red");
    println!("p6w1-contract NEG-cover-host red: {err}");
    assert!(
        err.contains("host:0-77") || err.contains("device:78"),
        "the refusal names the dropped bucket: {err}"
    );
}

#[test]
fn a_k_that_is_not_a_multiple_of_128_is_red_by_name() {
    let text = fs::read_to_string(CONTRACT_PATH).expect("the contract fixture is in the tree");
    let mutated = text.replace("k_set=6144,2048,512,", "k_set=6144,2048,1600,");
    assert_ne!(mutated, text, "the mutation must change the fixture");
    let err = check_contract(&mutated).expect_err("a K that is not 128-aligned must be red");
    println!("p6w1-contract NEG-k-set red: {err}");
    assert!(err.contains("1600"), "the refusal names the value: {err}");
}

#[test]
fn a_missing_doc_marker_is_red_by_name() {
    let dir = std::env::temp_dir().join("p6w1_contract_docs_0000000000000000");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("a temporary docs dir");
    fs::write(dir.join("no-marker.md"), "# a doc without the carrier marker\n")
        .expect("write the temp doc");
    let err = check_doc_marker(&dir).expect_err("a doc without the marker must be red");
    println!("p6w1-contract NEG-doc-marker red: {err}");
    assert!(err.contains(DOC_MARKER), "the refusal names the marker: {err}");
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// G-P6-1.3(3): the bf16 A/B leg's difference field must EXIST, not pass a band
// ---------------------------------------------------------------------------

/// The observation a lease lane refreshes. Only the presence of the rate is
/// judged; the number is an observation (`G-P6-1.3`③).
struct EntryDiff {
    q_bit_diff_rate: Option<f64>,
    q_differing_bytes: Option<usize>,
    samples: usize,
}

/// The presence check the gate runs. A missing field is the red, whatever the
/// number would have been.
fn require_difference_field(diff: &EntryDiff) -> Result<f64, String> {
    let rate = diff
        .q_bit_diff_rate
        .ok_or_else(|| "q_bit_diff_rate field is missing".to_string())?;
    diff.q_differing_bytes
        .ok_or_else(|| "q_differing_bytes field is missing".to_string())?;
    if diff.samples == 0 {
        return Err("the difference field was computed on zero samples".to_string());
    }
    Ok(rate)
}

/// The f32 entry against the named bf16 A/B leg (f32 -> bf16 -> f32, then the
/// same entry). The two are *supposed* to differ; the gate only demands that the
/// difference is reported and that the f32 entry carries the contract.
#[test]
fn the_bf16_ab_leg_reports_its_difference_field() {
    let (x, labels) = corpus();
    let rows = labels.len() as u32;
    let (fq, _fs) = host_run(&x, rows, Fp8ScaleFmt::F32);
    let narrowed: Vec<f32> = x.iter().map(|v| bf16_to_f32(f32_to_bf16_rne(*v))).collect();
    // The narrowing is lossy for the corpus by construction; assert that, so the
    // A/B leg is a real second leg and not an alias of the f32 entry.
    assert!(
        narrowed
            .iter()
            .zip(&x)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "the bf16 leg must actually narrow the inputs"
    );
    let groups = act_groups(COLS).expect("two groups");
    let mut bq = vec![0u8; narrowed.len()];
    let mut bs = vec![0.0f32; rows as usize * groups as usize];
    act_quant_dynamic_f32_host(&narrowed, &mut bq, &mut bs, rows, COLS, Fp8ScaleFmt::F32)
        .expect("the bf16 A/B leg runs");
    let differing = fq.iter().zip(&bq).filter(|(a, b)| a != b).count();
    let diff = EntryDiff {
        q_bit_diff_rate: Some(differing as f64 / fq.len() as f64),
        q_differing_bytes: Some(differing),
        samples: fq.len(),
    };
    let rate = require_difference_field(&diff).unwrap_or_else(|err| panic!("{err}"));
    println!(
        "p6w1-act-quant g-p6-1.3-3 field=q_bit_diff_rate present=YES value={rate:.6} \
         q_differing_bytes={} samples={} (observation only, not a band)",
        diff.q_differing_bytes.unwrap(),
        diff.samples
    );

    // The negative: the same object without the field is red by name, whatever the
    // true rate would have been.
    let missing = EntryDiff {
        q_bit_diff_rate: None,
        q_differing_bytes: Some(differing),
        samples: fq.len(),
    };
    let err = require_difference_field(&missing).expect_err("a missing rate field must be red");
    println!("p6w1-act-quant NEG-rate-field-missing red: {err}");
    assert!(err.contains("q_bit_diff_rate"), "{err}");
}
