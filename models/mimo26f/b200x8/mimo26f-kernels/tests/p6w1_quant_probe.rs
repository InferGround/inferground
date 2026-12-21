//! w8a8 probe: is the f32 activation quantiser inert, and do the two arms' numbers
//! actually differ?
//!
//! This test exists because a lane reported `kernel_used=mimo26f_w8a8_gemm_kernel` with a
//! device `logits_sha` bit-identical to the f32 baseline. That is only possible if one of
//! four things holds: the GEMM reads the f32 input instead of the e4m3 bytes, the scale is
//! degenerate, the kernel's `s_a * s_w` fold cancels the quantisation, or the quantiser
//! copies f32 through. The first and the last two are measurable on the host, so this test
//! measures them instead of arguing about them:
//!
//!   1. `q`, `s` and `dequant(q, s)` for a fixture, printed as hex and decimal;
//!   2. an assertion that `dequant(q, s) != x` elementwise *somewhere*, with the measured
//!      relative error, i.e. that the quantiser is not inert;
//!   3. an assertion that `s != 1.0` (the scale is `amax / 448`, not a no-op scale);
//!   4. the two GEMMs' arithmetics on the *same* quantised operands: the block-scaled
//!      form the mma kernel issues (`grouped_gemm::block_scale_form`, one `s_a * s_w`
//!      fold per 128-K block) against the plain form the scalar kernel issues (one f32
//!      multiply per element on the dequantised weight). They are different numbers, so an
//!      arm that dispatches the former cannot reproduce the latter bit for bit.
//!
//! CPU only, no CUDA, no device: `IG_NO_CUDA=1` builds run it unchanged.

use mimo26f_kernels::dequant::{e4m3_to_f32, f32_to_e4m3_rne};
use mimo26f_kernels::fp8_layout::{act_groups, scale_shape, FP8_BLOCK, FP8_E4M3_MAX};
use mimo26f_kernels::grouped_gemm::block_scale_form;
use mimo26f_kernels::{act_quant, Fp8ScaleFmt};

/// One deterministic fixture row, `cols` wide, in the range a normalised activation has.
fn activation(cols: usize) -> Vec<f32> {
    (0..cols)
        .map(|c| {
            let t = c as f32;
            // Single-signed on purpose: the dot products below then do not cancel, so a
            // relative error is a meaningful figure rather than f32 noise on a near-zero
            // sum. The values still span more than two binades, i.e. many e4m3 codes.
            1.0 + 0.62 * (t * 0.37).sin() + 0.21 * (t * 0.113).cos()
        })
        .collect()
}

/// One deterministic weight row block, `[out_dim, in_dim]` row-major, e4m3-friendly range.
fn weight(out_dim: usize, in_dim: usize) -> Vec<f32> {
    (0..out_dim * in_dim)
        .map(|i| {
            let t = i as f32;
            // Positive, like a checkpoint's e4m3 weights after their block scale.
            0.020 + 0.006 * (t * 0.017).sin() + 0.003 * (t * 0.0031).cos()
        })
        .collect()
}

fn hex(x: f32) -> String {
    format!("0x{:08x}", x.to_bits())
}

#[test]
fn quantiser_is_not_inert_and_the_two_arms_differ() {
    let in_dim: u32 = 256; // two 1x128 groups
    let out_dim: u32 = 128; // one weight-scale block row
    let cols = in_dim as usize;
    let outs = out_dim as usize;
    let rows: u32 = 1;
    let groups = act_groups(in_dim).expect("256 is two 128-column groups");
    assert_eq!(groups, 2);
    assert_eq!(FP8_BLOCK, 128);

    // ---- 1. the quantiser's actual output -------------------------------------------
    let x = activation(cols);
    let mut q = vec![0u8; cols];
    let mut s = vec![0.0f32; groups as usize];
    act_quant::act_quant_dynamic_f32_host(&x, &mut q, &mut s, rows, in_dim, Fp8ScaleFmt::F32)
        .expect("the fixture is a legal 1x256 activation");

    let mut deq = vec![0.0f32; cols];
    act_quant::act_dequant_dynamic_f32_host(&q, &s, &mut deq, rows, in_dim)
        .expect("the quantiser's own output dequantises");

    // Every 128-column group's scale is that group's amax / 448, in f32.
    for g in 0..groups as usize {
        let seg = &x[g * 128..(g + 1) * 128];
        let amax = seg.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let want = amax.max(1e-10) / FP8_E4M3_MAX;
        assert_eq!(
            s[g].to_bits(),
            want.to_bits(),
            "group {g}: scale is not amax/448 (got {:#010x}, want {:#010x})",
            s[g].to_bits(),
            want.to_bits()
        );
        assert!(s[g] > 0.0, "group {g}: a zero scale would make q a singular value");
        assert_ne!(s[g], 1.0, "group {g}: a unit scale would make e4m3 round-trip the input");
    }

    println!("fixture rows={rows} cols={in_dim} out_dim={out_dim} groups={groups}");
    println!("  g   amax          s(hex)      s(dec)");
    for g in 0..groups as usize {
        let seg = &x[g * 128..(g + 1) * 128];
        let amax = seg.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!("  {g}  {amax:<12e}  {}  {:<12e}", hex(s[g]), s[g]);
    }
    println!("  i   x(hex)     x(dec)          q  dequant(hex)  dequant(dec)     dq-x");
    for i in 0..8 {
        println!(
            "  {i}  {}  {:<14e}  {:#04x}  {}  {:<14e}  {:e}",
            hex(x[i]),
            x[i],
            q[i],
            hex(deq[i]),
            deq[i],
            deq[i] - x[i]
        );
    }
    // The same eight values through the encoder/decoder pair, as a cross-check that the
    // buffer path above is the codec and not something that copied the input through.
    for i in 0..8 {
        let direct = e4m3_to_f32(f32_to_e4m3_rne(x[i] / s[0])) * s[0];
        assert_eq!(
            direct.to_bits(),
            deq[i].to_bits(),
            "element {i}: dequant(q, s) is not e4m3_to_f32(f32_to_e4m3_rne(x / s)) * s"
        );
    }

    // ---- 2. dequant(q, s) != x, elementwise, somewhere ------------------------------
    let differing = (0..cols).filter(|&i| deq[i].to_bits() != x[i].to_bits()).count();
    let max_abs = (0..cols)
        .map(|i| (deq[i] - x[i]).abs())
        .fold(0.0f32, f32::max);
    let max_rel = (0..cols)
        .map(|i| {
            if x[i] == 0.0 {
                0.0
            } else {
                ((deq[i] - x[i]) / x[i]).abs()
            }
        })
        .fold(0.0f32, f32::max);
    println!(
        "dequant_vs_x differing={differing}/{cols} max_abs={max_abs:e} max_rel={max_rel:e}"
    );
    assert!(
        differing > 0,
        "the quantiser is inert: all {cols} elements round-trip bit for bit"
    );
    // e4m3 carries three mantissa bits, so a quantised value's relative error is at least
    // 2**-4 (6.25%) for values on the coarsest grid step. Anything below 1e-3 would mean
    // the fixture never left the codebook, i.e. an inert quantiser that this test must not
    // accept as "not inert" by luck.
    assert!(
        max_rel > 1.0e-3,
        "the largest relative change is {max_rel:e}, which is too small to call the \
         quantiser live (e4m3's grid is 2**-4 at its coarsest)"
    );
    assert!(
        max_rel <= 0.0625 + 1.0e-6,
        "the largest relative change is {max_rel:e}, above e4m3's 2**-4 rounding bound"
    );

    // ---- 3. the two arms' arithmetics on the same quantised operands -----------------
    // The weight uses the checkpoint's 128x128 block rule (one scale per block, not the
    // activation's per-token row rule), so it is quantised here with the same
    // `amax / 448` + e4m3 encode, over 128-row x 128-column blocks.
    let w = weight(outs, cols);
    let mut q_w = vec![0u8; outs * cols];
    let (wsr, wsc) = scale_shape(out_dim, in_dim);
    assert_eq!((wsr, wsc), (1, 2));
    let mut s_w = vec![0.0f32; wsr as usize * wsc as usize];
    for br in 0..wsr as usize {
        for bc in 0..wsc as usize {
            let mut amax = 0.0f32;
            for o in br * 128..(br + 1) * 128 {
                for c in bc * 128..(bc + 1) * 128 {
                    amax = amax.max(w[o * cols + c].abs());
                }
            }
            let sw = amax.max(1e-10) / FP8_E4M3_MAX;
            s_w[br * wsc as usize + bc] = sw;
            for o in br * 128..(br + 1) * 128 {
                for c in bc * 128..(bc + 1) * 128 {
                    q_w[o * cols + c] = f32_to_e4m3_rne(
                        (w[o * cols + c] / sw).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX),
                    );
                }
            }
        }
    }

    // The plain kernel's form (`cuda/mimo26f_grouped_gemm.cu:52-54`): one f32 multiply per
    // element on the dequantised weight, and the f32 activation as it arrived.
    let mut plain = vec![0.0f32; outs];
    for o in 0..outs {
        let mut acc = 0.0f32;
        for c in 0..cols {
            let deq_w = e4m3_to_f32(q_w[o * cols + c]) * s_w[(o >> 7) * wsc as usize + (c >> 7)];
            acc = (x[c] * deq_w).mul_add(1.0, acc);
        }
        plain[o] = acc;
    }
    // The mma kernel's form (`cuda/mimo26f_w8a8_gemm.cu:157-174`): the e4m3 product
    // accumulates per 128-K block, then one `s_a * s_w` fold per block.
    let mma = block_scale_form::gemm_canonical(&q, &s, &q_w, &s_w, rows, in_dim, out_dim)
        .expect("the same shapes the kernel's host entry accepts");

    let n_diff = (0..outs)
        .filter(|&o| mma[o].to_bits() != plain[o].to_bits())
        .count();
    // A per-output relative error is meaningless here: the fixture's outputs are dot
    // products of signed terms, so some of them land near zero and a relative figure
    // explodes on f32 noise. The metric is the largest absolute gap normalised by the
    // tensor's own largest magnitude, which is the scale the arm's arithmetic moves.
    let row_scale = (0..outs).map(|o| plain[o].abs()).fold(0.0f32, f32::max);
    let arm_gap = (0..outs)
        .map(|o| (mma[o] - plain[o]).abs())
        .fold(0.0f32, f32::max)
        / row_scale;
    println!(
        "arms plain_vs_block_scale differing={n_diff}/{outs} max_gap/row_scale={arm_gap:e} \
         plain[0]={:#010x} block[0]={:#010x} plain[1]={:#010x} block[1]={:#010x}",
        plain[0].to_bits(),
        mma[0].to_bits(),
        plain[1].to_bits(),
        mma[1].to_bits()
    );
    assert_eq!(
        n_diff, outs,
        "the block-scaled form reproduced the plain form on {}/{outs} outputs; if that \
         ever holds the mma arm really is a numerical no-op",
        outs - n_diff
    );
    assert!(
        arm_gap > 1.0e-3,
        "the two arms differ by only {arm_gap:e} of the row scale, which is inside f32 noise"
    );
    // ...and the block form is still the *correct* dequantisation, not a broken one: it
    // must sit within the e4m3 quantisation band of the exact f32 reference.
    let mut exact = vec![0.0f32; outs];
    for o in 0..outs {
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += x[c] * w[o * cols + c];
        }
        exact[o] = acc;
    }
    let exact_scale = (0..outs).map(|o| exact[o].abs()).fold(0.0f32, f32::max);
    let band = (0..outs)
        .map(|o| (mma[o] - exact[o]).abs())
        .fold(0.0f32, f32::max)
        / exact_scale;
    let plain_band = (0..outs)
        .map(|o| (plain[o] - exact[o]).abs())
        .fold(0.0f32, f32::max)
        / exact_scale;
    println!(
        "vs_exact_f32 block_gap={band:e} plain_gap={plain_band:e} exact_scale={exact_scale:e}"
    );
    // The block form must be the *correct* dequantisation of the quantised operands, i.e.
    // inside the e4m3 band of the exact f32 reference, not a broken one. 0.1 is well above
    // the 2**-4 grid and well below a missing or doubled scale (which is O(1) here).
    assert!(
        band < 0.1,
        "the block-scaled form is not a dequantisation of this fixture: gap={band:e}"
    );
}
