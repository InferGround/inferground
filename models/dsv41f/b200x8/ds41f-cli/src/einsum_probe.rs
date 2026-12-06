//! A probe that makes the value projection say what its reduction axis means.
//!
//! The comparison that matters could not be settled by reading: the four descriptors conform to their
//! contract, the tap is the very buffer the entry consumes, and the entry's arithmetic is pinned by its
//! own hand tests. What remained was the order of the values *inside* two individually conforming
//! operands, and no further reading can report that.
//!
//! So the entry is asked directly. With a weight whose reduction axis is an identity - one nonzero per
//! output column, at a known position - the output is the operand's own permutation, with nothing to
//! deconvolve. Each output column then names the input position it summed, and the probe prints that
//! mapping for the leading positions of the first group.
//!
//! This is a probe and not a gate: it asserts only that the call succeeded, and reports what came back.
//! Deciding whether the reported order is the intended one is a separate question, and one this file
//! deliberately does not answer.

use ds41f_sys::abi::{dtype, status};

use crate::layer0::{call_fp8_einsum, last_error, Buffer, Fp8EinsumArgs, EINSUM_RECIPE};

/// One group, one batch row, `out_dim` outputs, `group_dim` reduction positions. Small enough to print.
const GROUPS: usize = 1;
const OUT_DIM: usize = 128; // h*d must be 128-aligned for the scale words
const GROUP_DIM: usize = 4096;
const BATCH: usize = 1;

/// A scale-factor buffer with the given shape and strides, every exponent 2^0 (byte 127).
fn make_words(shape: &[usize], strides: &[i64]) -> Buffer {
    let mut buf = Buffer::strided(shape, strides, dtype::I32);
    let n = buf.bytes_len();
    let mut bytes = vec![127u8; n];
    // Little endian: four exponent bytes per word, all 127.
    bytes.iter_mut().for_each(|b| *b = 127);
    buf.upload(&bytes).expect("upload scale words");
    buf
}

pub fn run(args: &[String]) -> std::process::ExitCode {
    let mut stride = 1usize;
    for (i, a) in args.iter().enumerate() {
        if a == "--stride" {
            if let Some(v) = args.get(i + 1).and_then(|v| v.parse::<usize>().ok()) {
                stride = v.max(1);
            }
        }
    }
    println!("einsum-probe groups={GROUPS} out_dim={OUT_DIM} group_dim={GROUP_DIM} stride={stride}");

    // A is a ramp: position r carries the e4m3 code for a value that identifies it. Only the first
    // sixteen positions are distinguishable, which is enough to read a permutation over them.
    let mut a_codes = vec![0u8; BATCH * GROUPS * GROUP_DIM];
    for r in 0..GROUP_DIM {
        // e4m3: exponent 8 (2^1 .. 2^2 range). Codes 0x40..0x4F step by 1/8 of 2.
        a_codes[r] = if r < 16 { 0x40 + r as u8 } else { 0 };
    }

    // B is an identity over the reduction axis: output column o sums exactly the input position o*stride.
    let mut b_codes = vec![0u8; GROUPS * OUT_DIM * GROUP_DIM];
    for o in 0..OUT_DIM {
        let k = (o * stride) % GROUP_DIM;
        b_codes[o * GROUP_DIM + k] = 0x38; // e4m3 for 1.0
    }

    let a = Buffer::from_bytes(&[BATCH, GROUPS, GROUP_DIM], dtype::FP8_E4M3, a_codes);
    let b = Buffer::from_bytes(&[GROUPS, OUT_DIM, GROUP_DIM], dtype::FP8_E4M3, b_codes);

    // Both scale tables are the packed, transposed views the entry asserts, not plain row-major arrays:
    // a row-major array is rejected with the strides it wanted.
    let aligned_b = 4usize.max(4);
    let words = GROUP_DIM / 128;
    let a_sfa = make_words(&[BATCH, GROUPS, words], &[1, (words * aligned_b) as i64, aligned_b as i64]);
    let aligned_out = OUT_DIM;
    let b_sfb = make_words(
        &[GROUPS, OUT_DIM, words],
        &[(words * aligned_out) as i64, 1, aligned_out as i64],
    );
    let d = Buffer::zeros(&[BATCH, GROUPS, OUT_DIM], dtype::FP8_E4M3);
    let sfd = make_words(&[BATCH, OUT_DIM / 128], &[1, aligned_b as i64]);

    let mut call = Fp8EinsumArgs {
        a: a.ptr(),
        sfa: a_sfa.ptr(),
        b: b.ptr(),
        sfb: b_sfb.ptr(),
        d: d.out_ptr(),
        sfd: sfd.out_ptr(),
        layout: crate::layer0::EINSUM_LAYOUT_BHR_HDR_BHD,
        recipe_gran_mn_a: EINSUM_RECIPE.0,
        recipe_gran_mn_b: EINSUM_RECIPE.1,
        recipe_gran_k: EINSUM_RECIPE.2,
    };
    let code = call_fp8_einsum(&call);
    if code != status::OK {
        let err = last_error();
        eprintln!("einsum-probe: entry returned {code}: {err}");
        return std::process::ExitCode::FAILURE;
    }
    let out = match d.read() {
        Ok(v) => v,
        Err(err) => {
            eprintln!("einsum-probe: read d: {err}");
            return std::process::ExitCode::FAILURE;
        }
    };
    // The output is quantised, so a column that summed input position k holds a scaled copy of the code
    // at k. Printing the first eight codes is enough to read the mapping by eye.
    print!("einsum-probe d[0..8] =");
    for byte in out.iter().take(8) {
        print!(" {byte:02x}");
    }
    println!();
    print!("einsum-probe d[64..72] =");
    for byte in out.iter().skip(64).take(8) {
        print!(" {byte:02x}");
    }
    println!();
    std::process::ExitCode::SUCCESS
}
