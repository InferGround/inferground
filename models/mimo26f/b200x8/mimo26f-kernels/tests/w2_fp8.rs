//! Contract tests for the FP8 domain: block-128 layout, E4M3 round trip,
//! block dequantization and dynamic per-token activation quantization.
//!
//! These run without a GPU on purpose. Everything here is the *expectation
//! source* the hardware kernels are later judged against, so the tests are
//! written as properties with hand-derivable values (a scale slot index, a
//! power of two, a rounding tie) rather than as recordings of whatever the
//! implementation happened to print. Where a value comes from the independent
//! Python twin (`scripts/mimo26f/oracle/mimo26f_ref.py`) that is stated explicitly.
//!
//! The hardware half of the contract -- device output equal to these twins bit
//! for bit -- is the GPU lane's job and cannot be asserted
//! from a CPU-only build.

#![cfg(target_os = "linux")]

use mimo26f_kernels::dequant::{
    bf16_to_f32, ceil_to_ue8m0, dequant_block_bf16_host, dequant_block_f32_host, e4m3_to_f32,
    f32_to_bf16_rne, f32_to_e4m3_rne, requant_weight_ue8m0_host,
};
use mimo26f_kernels::fp8_layout::{act_groups, ceil_div, scale_shape, validate_block_shapes};
use mimo26f_kernels::{act_quant, Fp8Error, Fp8ScaleFmt};

// ---------------------------------------------------------------------------
// Layout: the ceil rule and the shapes measured on the official shard headers
// ---------------------------------------------------------------------------

#[test]
fn scale_shape_matches_measured_checkpoint_headers() {
    // Every pair below was read off a real shard header.
    // (out, in, scale rows, scale cols)
    let cases = [
        (576, 6144, 5, 48),     // kv_a_proj_with_mqa: 576 = 4*128 + 64, the counterexample
        (128, 6144, 1, 48),     // indexer.wk: row dimension degenerates to 1
        (2048, 6144, 16, 48),   // q_a_proj / expert gate_proj
        (6144, 2048, 48, 16),   // expert down_proj
        (28672, 512, 224, 4),   // kv_b_proj
        (16384, 2048, 128, 16), // q_b_proj
        (6144, 16384, 48, 128), // o_proj
    ];
    for (out_dim, in_dim, rows, cols) in cases {
        assert_eq!(
            scale_shape(out_dim, in_dim),
            (rows, cols),
            "scale_shape({out_dim}, {in_dim})"
        );
    }
}

#[test]
fn floor_division_would_be_wrong_and_is_rejected() {
    // The tempting `out / 128` gives 4 for kv_a_proj_with_mqa. Assert both that
    // the contract disagrees with it and that it is refused as an argument.
    assert_eq!(576 / 128, 4);
    assert_ne!(scale_shape(576, 6144), (4, 48));
    match validate_block_shapes(576, 6144, 4, 48) {
        Err(Fp8Error::InvalidArgument(_)) => {}
        other => panic!("floor-division scale shape must be rejected, got {other:?}"),
    }
    // ... and the correct one is accepted.
    validate_block_shapes(576, 6144, 5, 48).expect("ceil scale shape");
    assert_eq!(ceil_div(576, 128), 5);
    assert_eq!(ceil_div(6144, 128), 48);
    assert_eq!(ceil_div(128, 128), 1);
}

#[test]
fn zero_shaped_weight_is_refused() {
    assert!(matches!(
        validate_block_shapes(0, 6144, 0, 48),
        Err(Fp8Error::InvalidArgument(_))
    ));
}

#[test]
fn activation_width_must_be_a_nonzero_multiple_of_128() {
    for cols in [128u32, 2048, 6144, 12288, 16384] {
        assert_eq!(act_groups(cols).unwrap(), cols / 128);
    }
    for cols in [0u32, 100, 127, 129] {
        assert!(
            matches!(act_groups(cols), Err(Fp8Error::InvalidArgument(_))),
            "cols={cols} must be refused"
        );
    }
}

// ---------------------------------------------------------------------------
// E4M3 scalar: decode, encode, tie rule
// ---------------------------------------------------------------------------

#[test]
fn e4m3_decode_is_exact_for_the_format_grid() {
    // Expected values computed from the format definition by the Python twin
    // (mimo26f_ref._E4M3); the two NaN codes are the only non-finite entries.
    let cases: [(u8, f32); 12] = [
        (0x00, 0.0),
        (0x01, 0.001953125), // smallest subnormal: 2**-9
        (0x02, 0.00390625),  // 2**-8
        (0x08, 0.015625),    // smallest normal: 2**-6
        (0x0F, 0.029296875), // 1.875 * 2**-6
        (0x10, 0.03125),     // 2**-5
        (0x38, 1.0),
        (0x3C, 1.5),
        (0x40, 2.0),
        (0x7E, 448.0), // largest finite
        (0x80, -0.0),
        (0x81, -0.001953125),
    ];
    for (bits, want) in cases {
        let got = e4m3_to_f32(bits);
        assert_eq!(got.to_bits(), want.to_bits(), "decode 0x{bits:02X}");
    }
    assert!(e4m3_to_f32(0x7F).is_nan());
    assert!(e4m3_to_f32(0xFF).is_nan());
}

#[test]
fn e4m3_encode_rounds_ties_to_even() {
    // Hand-derivable dyadic midpoints: the parenthesised parity of the mantissa
    // decides. Same vectors as the Python twin's fp8_round_ties_to_even.
    let cases: [(f64, u8); 6] = [
        (1.4375, 0x3C),   // 0b110 vs 0b111 -> 1.5 (0x3C) wins, mantissa even
        (1.8125, 0x3E),   // same tie, lower code is the even one -> 1.75
        (1.9375, 0x40),   // carry into the next exponent -> 2.0
        (2.875, 0x44),    // 0b011 vs 0b100 -> 3.0 (0x44) wins, mantissa even
        (1.0625, 0x38),   // -> 1.0
        (0.0029296875, 0x02), // 3 * 2**-10 on the subnormal grid -> 2**-8
    ];
    for (v, want) in cases {
        assert_eq!(f32_to_e4m3_rne(v as f32), want, "encode {v}");
    }
}

#[test]
fn e4m3_encode_saturates_and_keeps_the_sign() {
    assert_eq!(f32_to_e4m3_rne(448.0), 0x7E);
    assert_eq!(f32_to_e4m3_rne(1.0e9), 0x7E);
    assert_eq!(f32_to_e4m3_rne(-448.0), 0xFE);
    assert_eq!(f32_to_e4m3_rne(-1.0e9), 0xFE);
    assert_eq!(f32_to_e4m3_rne(f32::INFINITY), 0x7E);
    assert_eq!(f32_to_e4m3_rne(-f32::INFINITY), 0xFE);
    assert_eq!(f32_to_e4m3_rne(0.0), 0x00);
    assert_eq!(f32_to_e4m3_rne(-0.0), 0x80);
    assert!(f32_to_e4m3_rne(f32::NAN) & 0x7F == 0x7F);
}

#[test]
fn e4m3_encode_decode_round_trip_is_idempotent_on_the_grid() {
    for bits in 0u16..=0xFF {
        let bits = bits as u8;
        let v = e4m3_to_f32(bits);
        if v.is_nan() {
            continue;
        }
        assert_eq!(
            f32_to_e4m3_rne(v),
            bits,
            "round trip through 0x{bits:02X} must be the identity"
        );
    }
}

#[test]
fn bf16_cast_rounds_ties_to_even() {
    // bf16 has 8 explicit mantissa bits: the grid near 1.0 is 1 + k/128.
    assert_eq!(f32_to_bf16_rne(1.0), 0x3F80);
    // 1 + 1/256 is the midpoint between 1.0 (even) and 1 + 1/128 -> 1.0
    assert_eq!(f32_to_bf16_rne(1.0 + 1.0 / 256.0), 0x3F80);
    // 1 + 3/256 is the midpoint between 1 + 1/128 and 1 + 1/64 -> 1 + 1/64
    assert_eq!(bf16_to_f32(f32_to_bf16_rne(1.0 + 3.0 / 256.0)), 1.0 + 1.0 / 64.0);
    // exact values survive
    assert_eq!(bf16_to_f32(f32_to_bf16_rne(-2.5)), -2.5);
}

// ---------------------------------------------------------------------------
// UE8M0 scale coercion
// ---------------------------------------------------------------------------

#[test]
fn ceil_to_ue8m0_rounds_up_to_a_power_of_two() {
    let cases: [(f32, f32); 8] = [
        (0.0, 0.0),
        (1.0, 1.0),
        (1.5, 2.0),
        (0.75, 1.0),
        (2.0, 2.0),
        (3.0, 4.0),
        (0.0009765625, 0.0009765625),       // 2**-10 stays
        (0.0029296875, 0.00390625),         // 3 * 2**-10 -> 2**-8
    ];
    for (v, want) in cases {
        let got = ceil_to_ue8m0(v).expect("finite scale");
        assert_eq!(got, want, "ceil_to_ue8m0({v})");
        if got != 0.0 {
            // The defining property: exponent-only, mantissa zero.
            assert_eq!(got.to_bits() & 0x007F_FFFF, 0, "not a power of two: {got}");
            assert!(got >= v.abs(), "must round up, not down");
        }
    }
    assert!(ceil_to_ue8m0(f32::NAN).is_err());
    assert!(ceil_to_ue8m0(f32::INFINITY).is_err());
}

// ---------------------------------------------------------------------------
// Block dequantization
// ---------------------------------------------------------------------------

/// Independent, deliberately naive restatement of the layout: block index by
/// integer division, scale fetched straight from the tile grid. It shares only
/// the E4M3 decode with the implementation under test, so an indexing mistake in
/// either shows up as a mismatch.
fn naive_dequant(w: &[u8], s: &[f32], out_dim: u32, in_dim: u32) -> Vec<f32> {
    let out = out_dim as usize;
    let inn = in_dim as usize;
    let n_scale_cols = inn / 128;
    let mut dst = vec![0.0f32; out * inn];
    for r in 0..out {
        for c in 0..inn {
            let scale = s[(r / 128) * n_scale_cols + (c / 128)];
            dst[r * inn + c] = e4m3_to_f32(w[r * inn + c]) * scale;
        }
    }
    dst
}

#[test]
fn dequant_tail_block_uses_the_extra_scale_row() {
    // [576, 6144] is the real kv_a_proj_with_mqa shape: 5 scale rows for 576
    // rows of weight. Make each scale row distinguishable so the row range that
    // uses slot 4 is unambiguous.
    let out_dim = 576u32;
    let in_dim = 6144u32;
    let (so, si) = scale_shape(out_dim, in_dim);
    assert_eq!((so, si), (5, 48));
    let w = vec![0x38u8; (out_dim * in_dim) as usize]; // decode to 1.0
    let mut s = vec![0.0f32; (so * si) as usize];
    for row in 0..so {
        for col in 0..si {
            s[(row * si + col) as usize] = [0.5f32, 1.0, 2.0, 4.0, 8.0][row as usize];
        }
    }
    let mut dst = vec![0.0f32; (out_dim * in_dim) as usize];
    dequant_block_f32_host(&w, &s, out_dim, in_dim, (so, si), &mut dst).expect("dequant");
    // slot 3 covers rows 384..512, slot 4 covers 512..576 (the partial tile) and
    // the other 64 rows of slot 4 simply do not exist.
    // slot k covers rows [128k, 128k+128): 0, 383 -> 0 and 2; 384, 511 -> 3;
    // 512, 575 -> 4 (the partial tile).
    for (r, want) in [
        (0usize, 0.5f32),
        (383, 2.0),
        (384, 4.0),
        (511, 4.0),
        (512, 8.0),
        (575, 8.0),
    ] {
        assert_eq!(dst[r * in_dim as usize], want, "row {r} scale");
    }
    assert_eq!(dst, naive_dequant(&w, &s, out_dim, in_dim));
}

#[test]
fn dequant_tail_block_uses_the_extra_scale_column() {
    // Same argument on the column axis: 6144 + 128 would be trivial, so use a
    // width that is not a multiple of 128 to exercise the column tail too.
    let out_dim = 128u32;
    let in_dim = 6144u32;
    let (so, _) = scale_shape(out_dim, in_dim);
    let mut w = vec![0x00u8; (out_dim * in_dim) as usize];
    // Put a 1.0 only in the last partial column band (columns 5376..6144 = 48*128,
    // so add one more band by using a width of 6144 + 64).
    let in_dim = in_dim + 64;
    let (so, si) = (so, ceil_div(in_dim, 128));
    assert_eq!((so, si), (1, 49));
    w.resize((out_dim * in_dim) as usize, 0x00);
    for r in 0..out_dim as usize {
        for c in 6144..in_dim as usize {
            w[r * in_dim as usize + c] = 0x38; // 1.0 in the trailing 64 columns
        }
    }
    let mut s = vec![1.0f32; (so * si) as usize];
    s[48] = 3.0; // only the last (partial) column band
    let mut dst = vec![0.0f32; (out_dim * in_dim) as usize];
    dequant_block_f32_host(&w, &s, out_dim, in_dim, (so, si), &mut dst).expect("dequant");
    assert_eq!(dst[6144], 3.0, "tail band takes the extra scale column");
    assert_eq!(dst[6143], 0.0, "the band before it does not");
    assert_eq!(dst, naive_dequant(&w, &s, out_dim, in_dim));
}

#[test]
fn dequant_bf16_casts_exactly_once() {
    let (out_dim, in_dim) = (256u32, 384u32);
    let (so, si) = scale_shape(out_dim, in_dim);
    // Codes chosen so the f32 product is not exactly representable in bf16.
    let mut w = vec![0u8; (out_dim * in_dim) as usize];
    for (i, byte) in w.iter_mut().enumerate() {
        *byte = [0x38u8, 0x39, 0x3A, 0x3B, 0x3C, 0x3D][i % 6];
    }
    let mut s = vec![0.0f32; (so * si) as usize];
    for (i, v) in s.iter_mut().enumerate() {
        *v = 1.0 + (i as f32) / 64.0;
    }
    let mut f32_out = vec![0.0f32; (out_dim * in_dim) as usize];
    let mut bf16_out = vec![0u16; (out_dim * in_dim) as usize];
    dequant_block_f32_host(&w, &s, out_dim, in_dim, (so, si), &mut f32_out).unwrap();
    dequant_block_bf16_host(&w, &s, out_dim, in_dim, (so, si), &mut bf16_out).unwrap();
    // bf16 output must be the f32 twin cast once, never a double rounding path.
    for i in 0..f32_out.len() {
        assert_eq!(bf16_out[i], f32_to_bf16_rne(f32_out[i]), "element {i}");
    }
    // ... and the inputs must actually exercise rounding (otherwise the check
    // above would pass vacuously on exactly representable values).
    assert!(
        bf16_out
            .iter()
            .zip(&f32_out)
            .any(|(&b, &v)| bf16_to_f32(b) != v),
        "no element required rounding"
    );
}

#[test]
fn dequant_refuses_short_buffers_and_bad_scale_dims() {
    let (out_dim, in_dim) = (128u32, 128u32);
    let w = vec![0u8; 128 * 128];
    let s = vec![1.0f32; 1];
    let mut dst = vec![0.0f32; 128 * 128];
    assert!(matches!(
        dequant_block_f32_host(&w[..100], &s, out_dim, in_dim, (1, 1), &mut dst),
        Err(Fp8Error::InvalidArgument(_))
    ));
    assert!(matches!(
        dequant_block_f32_host(&w, &s[..0], out_dim, in_dim, (1, 1), &mut dst),
        Err(Fp8Error::InvalidArgument(_))
    ));
    assert!(matches!(
        dequant_block_f32_host(&w, &s, out_dim, in_dim, (2, 1), &mut dst),
        Err(Fp8Error::InvalidArgument(_))
    ));
    assert!(matches!(
        dequant_block_f32_host(&w, &s, out_dim, in_dim, (1, 1), &mut dst[..10]),
        Err(Fp8Error::InvalidArgument(_))
    ));
}

#[test]
fn requant_ue8m0_casts_the_scale_up_and_re_encodes_the_weight() {
    // A block of 1.0 with an F32 scale of 3.0: amax = 3.0, so the new scale is
    // 2**ceil(log2(3/448)) = 2**-7 and the weight becomes 3.0 / 2**-7 = 384.
    let (out_dim, in_dim) = (128u32, 128u32);
    let mut w = vec![0x38u8; (out_dim * in_dim) as usize];
    let mut s = vec![3.0f32; 1];
    requant_weight_ue8m0_host(&mut w, &mut s, out_dim, in_dim, (1, 1)).expect("requant");
    assert_eq!(s[0], 0.007_812_5, "scale must become a power of two");
    assert_eq!(s[0].to_bits() & 0x007F_FFFF, 0);
    assert_eq!(w[0], 0x7C, "384 encodes as 1.5 * 2**8");
    assert_eq!(e4m3_to_f32(w[0]) * s[0], 3.0, "requant preserves the value");
}

// ---------------------------------------------------------------------------
// Dynamic activation quantization
// ---------------------------------------------------------------------------

fn bf16_bits(v: f32) -> u16 {
    f32_to_bf16_rne(v)
}

#[test]
fn act_quant_f32_scale_is_amax_over_448() {
    // One row, two 128-wide groups. Group 0 holds 1.0 and -2.0; group 1 holds 3.0.
    let cols = 256u32;
    let mut x = vec![0u16; cols as usize];
    x[0] = bf16_bits(1.0);
    x[1] = bf16_bits(-2.0);
    x[130] = bf16_bits(3.0);
    let mut q = vec![0u8; cols as usize];
    let mut s = vec![0.0f32; 2];
    act_quant::act_quant_dynamic_host(&x, &mut q, &mut s, 1, cols, Fp8ScaleFmt::F32).unwrap();

    let s0 = 2.0f32 / 448.0;
    let s1 = 3.0f32 / 448.0;
    assert_eq!(s[0], s0);
    assert_eq!(s[1], s1);
    // 1.0 / (2/448) = 224 -> exact code; -2.0 -> -448 -> 0xFE
    assert_eq!(q[0], f32_to_e4m3_rne(224.0));
    assert_eq!(q[1], 0xFE);
    assert_eq!(q[2], 0x00);
    // 3.0 / (3/448) = 448 -> the largest finite magnitude
    assert_eq!(q[130], 0x7E);
    assert_eq!(q[129], 0x00);
}

#[test]
fn act_quant_ue8m0_scale_is_a_power_of_two_and_never_overflows() {
    let cols = 256u32;
    let mut x = vec![0u16; cols as usize];
    x[0] = bf16_bits(1.0);
    x[1] = bf16_bits(-2.0); // group amax 2.0
    x[130] = bf16_bits(3.0); // group amax 3.0
    let mut q = vec![0u8; cols as usize];
    let mut s = vec![0.0f32; 2];
    act_quant::act_quant_dynamic_host(&x, &mut q, &mut s, 1, cols, Fp8ScaleFmt::Ue8m0).unwrap();
    for (i, &v) in s.iter().enumerate() {
        assert_eq!(v.to_bits() & 0x007F_FFFF, 0, "scale {i} not a power of two: {v}");
        assert!(v >= 2.0 / 448.0 || i == 1, "scale {i} must round up");
    }
    // Both groups land on 2**-7: ceil(log2(2/448)) and ceil(log2(3/448)) agree.
    assert_eq!(s[0], 0.007_812_5);
    assert_eq!(s[1], 0.007_812_5);
    assert_eq!(q[0], f32_to_e4m3_rne(1.0 / 0.0078125)); // 128
    assert_eq!(q[1], f32_to_e4m3_rne(-2.0 / 0.0078125)); // -256
    assert_eq!(q[130], f32_to_e4m3_rne(3.0 / 0.0078125)); // 384
    // The point of coercing the scale: no value may clip against 448.
    for i in [0usize, 1, 130] {
        let v = bf16_to_f32(x[i]);
        assert!((v / s[i / 128]).abs() <= 448.0, "element {i} would clip");
    }
}

#[test]
fn act_quant_zero_group_produces_zero_and_a_floor_scale() {
    let cols = 128u32;
    let x = vec![0u16; cols as usize];
    let mut q = vec![0xFFu8; cols as usize];
    let mut s = vec![0.0f32; 1];
    act_quant::act_quant_dynamic_host(&x, &mut q, &mut s, 1, cols, Fp8ScaleFmt::F32).unwrap();
    assert_eq!(s[0], 1.0e-10 / 448.0, "eps floor");
    assert!(q.iter().all(|&b| b == 0x00), "zeros stay zeros, not NaN");
}

#[test]
fn act_quant_refuses_non_finite_and_bad_shapes() {
    let cols = 128u32;
    let mut x = vec![0u16; cols as usize];
    let mut q = vec![0u8; cols as usize];
    let mut s = vec![0.0f32; 1];

    // non-finite: bf16 +inf is 0x7F80
    x[5] = 0x7F80;
    assert!(matches!(
        act_quant::act_quant_dynamic_host(&x, &mut q, &mut s, 1, cols, Fp8ScaleFmt::F32),
        Err(Fp8Error::InvalidArgument(_))
    ));
    x[5] = 0x7FC0; // NaN
    assert!(matches!(
        act_quant::act_quant_dynamic_host(&x, &mut q, &mut s, 1, cols, Fp8ScaleFmt::F32),
        Err(Fp8Error::InvalidArgument(_))
    ));

    x[5] = 0;
    assert!(matches!(
        act_quant::act_quant_dynamic_host(&x, &mut q, &mut s, 1, 100, Fp8ScaleFmt::F32),
        Err(Fp8Error::InvalidArgument(_))
    ));
    assert!(matches!(
        act_quant::act_quant_dynamic_host(&x, &mut q, &mut s, 0, cols, Fp8ScaleFmt::F32),
        Err(Fp8Error::InvalidArgument(_))
    ));
    assert!(matches!(
        act_quant::act_quant_dynamic_host(&x[..10], &mut q, &mut s, 1, cols, Fp8ScaleFmt::F32),
        Err(Fp8Error::InvalidArgument(_))
    ));
    assert!(matches!(
        act_quant::act_quant_dynamic_host(&x, &mut q[..10], &mut s, 1, cols, Fp8ScaleFmt::F32),
        Err(Fp8Error::InvalidArgument(_))
    ));
    assert!(matches!(
        act_quant::act_quant_dynamic_host(&x, &mut q, &mut s[..0], 1, cols, Fp8ScaleFmt::F32),
        Err(Fp8Error::InvalidArgument(_))
    ));
}

#[test]
fn act_quant_row_major_layout_is_per_row() {
    // Two rows with different magnitudes must not share a scale.
    let cols = 128u32;
    let mut x = vec![0u16; (2 * cols) as usize];
    x[0] = bf16_bits(1.0);
    x[cols as usize] = bf16_bits(100.0);
    let mut q = vec![0u8; (2 * cols) as usize];
    let mut s = vec![0.0f32; 2];
    act_quant::act_quant_dynamic_host(&x, &mut q, &mut s, 2, cols, Fp8ScaleFmt::F32).unwrap();
    assert_eq!(s[0], 1.0 / 448.0);
    assert_eq!(s[1], 100.0 / 448.0);
    assert_eq!(q[0], 0x7E); // 1.0 / (1/448) = 448
    assert_eq!(q[cols as usize], 0x7E); // 100 / (100/448) = 448
    assert_eq!(q[cols as usize + 1], 0x00);
}
