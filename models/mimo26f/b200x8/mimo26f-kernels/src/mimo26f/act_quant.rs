//! Dynamic per-token x 128-column FP8 activation quantization (host side).
//!
//! The contract mirrors the upstream C++ kernel
//! `csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu` and its
//! Triton fallback:
//!
//! ```text
//!   amax  = max(1e-10, max|x| over the 128-column group)
//!   scale = amax / 448                      (F32)  |  2**ceil(log2(scale))  (UE8M0)
//!   q     = clamp(x / scale, -448, 448) -> e4m3   (round to nearest even)
//! ```
//!
//! Three deliberate choices, each with a reason rather than a preference:
//!
//!   * **Division, not multiplication by a reciprocal.** The upstream
//!     register-resident "packed" path multiplies by `inv_y` while the shared
//!     memory path divides; the Triton fallback (the Python-visible semantics)
//!     divides. We take the dividing path, so host, device and the Triton
//!     reference all agree bit for bit.
//!   * **Refuse non-finite input.** Quantizing a NaN/Inf activation against a
//!     scale derived from it degrades into a silent zero (measured in the
//!     sibling line's FP8 work); a caller handing us non-finite activations has a
//!     bug upstream that must surface here, not as a plausible tensor.
//!   * **No partial trailing group.** The upstream kernels assert
//!     `cols % 128 == 0`; every activation width in this model satisfies it.

use super::dequant::{f32_to_e4m3_rne, ceil_to_ue8m0};
use super::fp8_layout::{act_groups, ACT_QUANT_EPS, FP8_BLOCK, FP8_E4M3_MAX};
use super::{Fp8Error, Fp8Result, Fp8ScaleFmt};

/// The F32 scale of one 128-column group from its absolute maximum.
///
/// `amax` is floored at `ACT_QUANT_EPS` so an all-zero group yields a scale
/// instead of a division by zero (the resulting quantized values are zeros).
pub fn act_scale_f32(amax: f32) -> f32 {
    amax.max(ACT_QUANT_EPS) / FP8_E4M3_MAX
}

/// The scale of one group for the requested format.
pub fn act_scale(amax: f32, fmt: Fp8ScaleFmt) -> Fp8Result<f32> {
    let s = act_scale_f32(amax);
    if fmt.is_ue8m0() {
        // Upstream applies a second floor before the power-of-two coercion.
        ceil_to_ue8m0(s.max(ACT_QUANT_EPS))
    } else {
        Ok(s)
    }
}

/// Quantize one f32 value against a group scale.
pub fn act_quant_value(x: f32, scale: f32) -> u8 {
    f32_to_e4m3_rne((x / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX))
}

/// Host twin of the per-token x 128-column dynamic quantizer.
///
/// `x` holds bf16 bit patterns (the engine's activation dtype), row-major
/// `[rows, cols]`; `out_q` receives e4m3 bytes of the same shape and `out_s`
/// `[rows, cols/128]` f32 scales. UE8M0 scales are still stored as f32, but every
/// value is then a power of two, which callers may assert.
pub fn act_quant_dynamic_host(
    x: &[u16],
    out_q: &mut [u8],
    out_s: &mut [f32],
    rows: u32,
    cols: u32,
    fmt: Fp8ScaleFmt,
) -> Fp8Result<()> {
    let groups = act_groups(cols)?;
    if rows == 0 {
        return Err(Fp8Error::InvalidArgument("zero activation rows"));
    }
    let n = rows as usize * cols as usize;
    if x.len() < n {
        return Err(Fp8Error::InvalidArgument("activation buffer shorter than [rows, cols]"));
    }
    if out_q.len() < n {
        return Err(Fp8Error::InvalidArgument("quantized buffer shorter than [rows, cols]"));
    }
    if out_s.len() < rows as usize * groups as usize {
        return Err(Fp8Error::InvalidArgument("scale buffer shorter than [rows, cols/128]"));
    }
    let cols_us = cols as usize;
    let groups_us = groups as usize;
    for r in 0..rows as usize {
        let row = &x[r * cols_us..(r + 1) * cols_us];
        for g in 0..groups_us {
            let seg = &row[g * FP8_BLOCK as usize..(g + 1) * FP8_BLOCK as usize];
            let mut amax = 0.0f32;
            for &b in seg {
                let v = super::dequant::bf16_to_f32(b);
                if !v.is_finite() {
                    return Err(Fp8Error::InvalidArgument(
                        "non-finite activation value cannot be quantized",
                    ));
                }
                amax = amax.max(v.abs());
            }
            let scale = act_scale(amax, fmt)?;
            for (i, &b) in seg.iter().enumerate() {
                let v = super::dequant::bf16_to_f32(b);
                out_q[r * cols_us + g * FP8_BLOCK as usize + i] = act_quant_value(v, scale);
            }
            out_s[r * groups_us + g] = scale;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The f32 entry (opt-in w8a8 path; the f32 baseline stays the default)
// ---------------------------------------------------------------------------
//
// The engine's hidden state is f32. Narrowing it to bf16 before quantising would
// add a rounding step the vLLM comparison does not have, so this module adds
// a **second, opt-in** entry over f32 activations. The bf16 entry above and its
// kernel are untouched (invariant I-6); the f32 baseline path calls neither (HD2).
// The rule is the same value for value:
//
//   amax  = max(1e-10, max|x| over the 128-column group)
//   scale = amax / 448                    (F32)  |  2**ceil(log2(scale)) (UE8M0)
//   q     = clamp(x / scale, -448, 448) -> e4m3, round to nearest even
//
// The device kernel is `cuda/mimo26f_act_quant.cu`'s `mimo26f_act_quant_f32_kernel`.
// [`device_form`] is a step-by-step transcription of that kernel's instruction
// sequence: it is what the CPU-only judgement compares against (gate G-P6-1.0),
// and its two knobs are the two exactness choices that gate must be able to
// break (division form, UE8M0 derivation form). It is test support, never a
// production path, and the compiled kernel remains the object a lease compares.

/// Host twin of the F32 per-token x 128-column dynamic quantiser.
///
/// `x` is row-major `[rows, cols]` f32; `out_q` receives e4m3 bytes of the same
/// shape and `out_s` `[rows, cols/128]` f32 scales. `cols % 128 != 0`, a
/// non-finite activation and `rows == 0` are each a named refusal: none of them
/// degrades into a plausible tensor.
pub fn act_quant_dynamic_f32_host(
    x: &[f32],
    out_q: &mut [u8],
    out_s: &mut [f32],
    rows: u32,
    cols: u32,
    fmt: Fp8ScaleFmt,
) -> Fp8Result<()> {
    let groups = act_groups(cols)?;
    if rows == 0 {
        return Err(Fp8Error::InvalidArgument("zero activation rows"));
    }
    let n = rows as usize * cols as usize;
    if x.len() < n {
        return Err(Fp8Error::InvalidArgument(
            "activation buffer shorter than [rows, cols]",
        ));
    }
    if out_q.len() < n {
        return Err(Fp8Error::InvalidArgument(
            "quantized buffer shorter than [rows, cols]",
        ));
    }
    if out_s.len() < rows as usize * groups as usize {
        return Err(Fp8Error::InvalidArgument(
            "scale buffer shorter than [rows, cols/128]",
        ));
    }
    let cols_us = cols as usize;
    let groups_us = groups as usize;
    let block = FP8_BLOCK as usize;
    for r in 0..rows as usize {
        for g in 0..groups_us {
            let base = r * cols_us + g * block;
            let seg = &x[base..base + block];
            let mut amax = 0.0f32;
            for &v in seg {
                if !v.is_finite() {
                    return Err(Fp8Error::InvalidArgument(
                        "non-finite activation value cannot be quantized",
                    ));
                }
                amax = amax.max(v.abs());
            }
            let scale = act_scale(amax, fmt)?;
            for (i, &v) in seg.iter().enumerate() {
                out_q[base + i] = act_quant_value(v, scale);
            }
            out_s[r * groups_us + g] = scale;
        }
    }
    Ok(())
}

/// Host dequantizer for the f32 activation entry: `x' = e4m3(q) * s`.
///
/// The other half of the f32 entry: [`act_quant_dynamic_f32_host`] produces the
/// e4m3 bytes and the `[rows, cols/128]` f32 scales, and this turns them back into
/// an f32 activation with one exact codebook decode and one f32 multiply per
/// element. There is no rounding choice to fork on here (the decode is exact and
/// the product is a single IEEE multiply), so the compiled path is the w8a8 block
/// GEMM's per-128-block dequantization, not a second kernel with its own
/// arithmetic. A caller that gets a shape wrong is refused by name, never given a
/// short or padded tensor.
pub fn act_dequant_dynamic_f32_host(
    q: &[u8],
    s: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
) -> Fp8Result<()> {
    let groups = act_groups(cols)?;
    if rows == 0 {
        return Err(Fp8Error::InvalidArgument("zero activation rows"));
    }
    let n = rows as usize * cols as usize;
    if q.len() < n {
        return Err(Fp8Error::InvalidArgument(
            "quantized buffer shorter than [rows, cols]",
        ));
    }
    if out.len() < n {
        return Err(Fp8Error::InvalidArgument(
            "dequantized buffer shorter than [rows, cols]",
        ));
    }
    if s.len() < rows as usize * groups as usize {
        return Err(Fp8Error::InvalidArgument(
            "scale buffer shorter than [rows, cols/128]",
        ));
    }
    let cols_us = cols as usize;
    let groups_us = groups as usize;
    let block = FP8_BLOCK as usize;
    for r in 0..rows as usize {
        for g in 0..groups_us {
            let base = r * cols_us + g * block;
            let scale = s[r * groups_us + g];
            for i in 0..block {
                out[base + i] = super::dequant::e4m3_to_f32(q[base + i]) * scale;
            }
        }
    }
    Ok(())
}

/// A step-by-step transcription of the f32 kernel body, for the CPU-only gate.
///
/// Read [`quantize_f32`] next to `cuda/mimo26f_act_quant.cu`'s
/// `mimo26f_act_quant_f32_kernel`: every expression below names the instruction it
/// stands in for. The transcription uses the same 1x128 blocking and the same
/// e4m3 encode rule, which is deliberately shared with the host twin (its
/// 256-code table is pinned by `tests/w2_fp8.rs`, and its independent expectation
/// source is the Python twin), so the gate's independence lives exactly where the
/// gate names it: the division instruction and the UE8M0 derivation.
pub mod device_form {
    use crate::mimo26f::dequant::f32_to_e4m3_rne;
    use crate::mimo26f::fp8_layout::{act_groups, ACT_QUANT_EPS, FP8_BLOCK, FP8_E4M3_MAX};
    use crate::mimo26f::{Fp8Error, Fp8Result, Fp8ScaleFmt};

    /// Which division the kernel issues for `x / scale`.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum DivideForm {
        /// `__fdiv_rn`: IEEE round-to-nearest division. The kernel's choice.
        FdivRn,
        /// What `--use_fast_math` (`build.rs`) lowers `/` to: `div.approx`, a
        /// reciprocal-approximation multiply. Modelled at its documented worst
        /// case of 2 ulp: one ulp above the correctly rounded reciprocal.
        ApproxReciprocal,
    }

    /// Which derivation produces the UE8M0 scale.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Ue8m0Form {
        /// Exponent-field arithmetic, exactly as `mimo26f_ceil_to_ue8m0` does it.
        ExponentField,
        /// The tempting `exp2f(ceilf(log2f(x)))`, which is *not* the kernel.
        Exp2Log2,
    }

    /// The two knobs, so a caller cannot pass the wrong order or forget one.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct Knobs {
        pub divide: DivideForm,
        pub ue8m0: Ue8m0Form,
    }

    /// The pair the kernel actually issues.
    pub const CANONICAL: Knobs = Knobs {
        divide: DivideForm::FdivRn,
        ue8m0: Ue8m0Form::ExponentField,
    };

    /// `fmaxf(a, b)`: whichever operand is not NaN, else the larger.
    ///
    /// Every reduction operand in the kernel is a finite non-negative value
    /// (`fmaxf(1e-10, fabsf(v))`), so this is associative and commutative on the
    /// kernel's domain: the shared-memory tree and the host's running max give
    /// the same `amax` bit for bit.
    fn fmaxf(a: f32, b: f32) -> f32 {
        if a.is_nan() {
            b
        } else if b.is_nan() || a >= b {
            a
        } else {
            b
        }
    }

    /// `fminf(a, b)`.
    fn fminf(a: f32, b: f32) -> f32 {
        if a.is_nan() {
            b
        } else if b.is_nan() || a <= b {
            a
        } else {
            b
        }
    }

    /// The next f32 above `x` (`x > 0`): the one-ulp perturbation the approximate
    /// reciprocal is modelled with.
    fn next_up(x: f32) -> f32 {
        debug_assert!(x > 0.0);
        f32::from_bits(x.to_bits() + 1)
    }

    /// `mimo26f_ceil_to_ue8m0`: smallest power of two `>= |x|`, `0` for `0`.
    ///
    /// A transcription of the kernel helper, kept separate from the host's
    /// `dequant::ceil_to_ue8m0` on purpose: the gate compares two derivations.
    fn exponent_field_ue8m0(x: f32) -> Fp8Result<f32> {
        if !x.is_finite() {
            return Err(Fp8Error::InvalidArgument(
                "ue8m0 scale from a non-finite value",
            ));
        }
        let a = x.abs();
        if a == 0.0 {
            return Ok(0.0);
        }
        let bits = a.to_bits();
        let exp_field = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        let (e, exact_pow2) = if exp_field == 0 {
            let p = 31 - mant.leading_zeros() as i32;
            (p - 149, mant == (1u32 << p))
        } else {
            (exp_field - 127, mant == 0)
        };
        let exponent = if exact_pow2 { e } else { e + 1 };
        if exponent < -149 {
            return Ok(0.0);
        }
        if exponent < -126 {
            return Ok(f32::from_bits(1u32 << (exponent + 149)));
        }
        Ok(f32::from_bits((((exponent + 127) as u32) & 0xFF) << 23))
    }

    /// Quantize `[rows, cols]` f32 exactly as the kernel does, under `knobs`.
    pub fn quantize_f32(
        x: &[f32],
        out_q: &mut [u8],
        out_s: &mut [f32],
        rows: u32,
        cols: u32,
        fmt: Fp8ScaleFmt,
        knobs: Knobs,
    ) -> Fp8Result<()> {
        let groups = act_groups(cols)?;
        if rows == 0 {
            return Err(Fp8Error::InvalidArgument("zero activation rows"));
        }
        let n = rows as usize * cols as usize;
        if x.len() < n || out_q.len() < n || out_s.len() < rows as usize * groups as usize {
            return Err(Fp8Error::InvalidArgument(
                "activation, quantized or scale buffer shorter than [rows, cols]",
            ));
        }
        let cols_us = cols as usize;
        let groups_us = groups as usize;
        let block = FP8_BLOCK as usize;
        for r in 0..rows as usize {
            for g in 0..groups_us {
                let base = r * cols_us + g * block;
                let seg = &x[base..base + block];
                // reduction[threadIdx.x] = fmaxf(kEps, fabsf(value)), then the tree.
                let mut amax = ACT_QUANT_EPS;
                for &v in seg {
                    if !v.is_finite() {
                        return Err(Fp8Error::InvalidArgument(
                            "non-finite activation value cannot be quantized",
                        ));
                    }
                    amax = fmaxf(amax, fmaxf(ACT_QUANT_EPS, v.abs()));
                }
                // __fdiv_rn(reduction[0], kE4m3Max)
                let mut scale = amax / FP8_E4M3_MAX;
                if fmt.is_ue8m0() {
                    let floored = fmaxf(scale.abs(), ACT_QUANT_EPS);
                    scale = match knobs.ue8m0 {
                        Ue8m0Form::ExponentField => exponent_field_ue8m0(floored)?,
                        Ue8m0Form::Exp2Log2 => floored.log2().ceil().exp2(),
                    };
                }
                for (i, &v) in seg.iter().enumerate() {
                    // __fdiv_rn(value, scale), then fminf(fmaxf(q, -448), 448).
                    let q = match knobs.divide {
                        DivideForm::FdivRn => v / scale,
                        // div.approx: the reciprocal-multiply lowering, at its
                        // documented worst case of 2 ulp.
                        DivideForm::ApproxReciprocal => v * next_up(1.0 / scale),
                    };
                    let q = fminf(fmaxf(q, -FP8_E4M3_MAX), FP8_E4M3_MAX);
                    // __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3)
                    out_q[base + i] = f32_to_e4m3_rne(q);
                }
                out_s[r * groups_us + g] = scale;
            }
        }
        Ok(())
    }

    /// The kernel's own instruction sequence, with no knob turned.
    pub fn quantize_f32_canonical(
        x: &[f32],
        out_q: &mut [u8],
        out_s: &mut [f32],
        rows: u32,
        cols: u32,
        fmt: Fp8ScaleFmt,
    ) -> Fp8Result<()> {
        quantize_f32(x, out_q, out_s, rows, cols, fmt, CANONICAL)
    }
}

// ---------------------------------------------------------------------------
// Device entry point
// ---------------------------------------------------------------------------
//
// Launch lives in `cuda/mimo26f_act_quant.cu`; see the note in `dequant.rs` for why
// the kernel is behind a C wrapper.

#[cfg(not(mimo26f_no_cuda))]
mod device {
    use super::*;
    use crate::error::check;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        fn mimo26f_act_quant_dynamic(
            stream: *mut core::ffi::c_void,
            x: *const u16,
            q: *mut u8,
            s: *mut f32,
            rows: u32,
            cols: u32,
            ue8m0: u32,
        ) -> i32;
    }

    /// Quantize a BF16 activation `[rows, cols]` into e4m3 plus one scale per
    /// 128-column group (device twin of [`super::act_quant_dynamic_host`]).
    pub fn act_quant_dynamic(
        stream: &Stream,
        x: &DeviceBuf,
        out_q: &mut DeviceBuf,
        out_s: &mut DeviceBuf,
        rows: u32,
        cols: u32,
        fmt: Fp8ScaleFmt,
    ) -> Fp8Result<()> {
        let groups = act_groups(cols)?;
        if rows == 0 {
            return Err(Fp8Error::InvalidArgument("zero activation rows"));
        }
        let elems = rows as usize * cols as usize;
        if x.bytes() < elems * 2 {
            return Err(Fp8Error::InvalidArgument("activation device buffer shorter than [rows, cols] bf16"));
        }
        if out_q.bytes() < elems {
            return Err(Fp8Error::InvalidArgument("quantized device buffer shorter than [rows, cols]"));
        }
        if out_s.bytes() < rows as usize * groups as usize * 4 {
            return Err(Fp8Error::InvalidArgument("scale device buffer shorter than [rows, cols/128]"));
        }
        let ret = unsafe {
            mimo26f_act_quant_dynamic(
                stream.as_raw(),
                x.ptr() as *const u16,
                out_q.ptr_mut() as *mut u8,
                out_s.ptr_mut() as *mut f32,
                rows,
                cols,
                if fmt.is_ue8m0() { 1 } else { 0 },
            )
        };
        check(ret, "mimo26f_act_quant_dynamic").map_err(Fp8Error::from)
    }

    extern "C" {
        fn mimo26f_act_quant_f32_dynamic(
            stream: *mut core::ffi::c_void,
            x: *const f32,
            q: *mut u8,
            s: *mut f32,
            rows: u32,
            cols: u32,
            ue8m0: u32,
        ) -> i32;
    }

    /// Quantize an F32 activation `[rows, cols]` into e4m3 plus one scale per
    /// 128-column group (device twin of [`super::act_quant_dynamic_f32_host`]).
    ///
    /// The launch site owns the non-finite precondition: the host twin refuses a
    /// non-finite row before this is reached, which is what lets the kernel's max
    /// tree be order-independent (see the kernel's header comment).
    pub fn act_quant_dynamic_f32(
        stream: &Stream,
        x: &DeviceBuf,
        out_q: &mut DeviceBuf,
        out_s: &mut DeviceBuf,
        rows: u32,
        cols: u32,
        fmt: Fp8ScaleFmt,
    ) -> Fp8Result<()> {
        let groups = act_groups(cols)?;
        if rows == 0 {
            return Err(Fp8Error::InvalidArgument("zero activation rows"));
        }
        let elems = rows as usize * cols as usize;
        if x.bytes() < elems * 4 {
            return Err(Fp8Error::InvalidArgument(
                "activation device buffer shorter than [rows, cols] f32",
            ));
        }
        if out_q.bytes() < elems {
            return Err(Fp8Error::InvalidArgument(
                "quantized device buffer shorter than [rows, cols]",
            ));
        }
        if out_s.bytes() < rows as usize * groups as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "scale device buffer shorter than [rows, cols/128]",
            ));
        }
        let ret = unsafe {
            mimo26f_act_quant_f32_dynamic(
                stream.as_raw(),
                x.ptr() as *const f32,
                out_q.ptr_mut() as *mut u8,
                out_s.ptr_mut() as *mut f32,
                rows,
                cols,
                if fmt.is_ue8m0() { 1 } else { 0 },
            )
        };
        check(ret, "mimo26f_act_quant_f32_dynamic").map_err(Fp8Error::from)
    }
}

#[cfg(mimo26f_no_cuda)]
mod device_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// Declarations-only build: no device, so this fails loudly.
    pub fn act_quant_dynamic(
        _stream: &Stream,
        _x: &DeviceBuf,
        _out_q: &mut DeviceBuf,
        _out_s: &mut DeviceBuf,
        _rows: u32,
        _cols: u32,
        _fmt: Fp8ScaleFmt,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device activation quantization requires a CUDA build (this is declarations-only)",
        ))
    }

    /// Declarations-only build: the f32 entry has no device, so it is a named
    /// refusal rather than a silent fallback to the bf16 kernel or to the host.
    pub fn act_quant_dynamic_f32(
        _stream: &Stream,
        _x: &DeviceBuf,
        _out_q: &mut DeviceBuf,
        _out_s: &mut DeviceBuf,
        _rows: u32,
        _cols: u32,
        _fmt: Fp8ScaleFmt,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device f32 activation quantization requires a CUDA build (this is declarations-only)",
        ))
    }
}

#[cfg(not(mimo26f_no_cuda))]
pub use device::{act_quant_dynamic, act_quant_dynamic_f32};
#[cfg(mimo26f_no_cuda)]
pub use device_stub::{act_quant_dynamic, act_quant_dynamic_f32};
