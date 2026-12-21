//! RMSNorm host twin.
//!
//! GLM-5.3 has exactly one norm family in the trunk: RMSNorm, and the *same* module is
//! applied with **two different epsilons** upstream (`refs/tf_glm_moe_dsa.py`):
//!
//! | call site | eps | source |
//! | -- | -- | -- |
//! | `input_layernorm`, `post_attention_layernorm`, `model.norm` | `config.rms_norm_eps` | `:594-595`, `:673` |
//! | `q_a_layernorm`, `kv_a_layernorm` | the class **default** `1e-6` | `:49` (default), `:336`, `:344` |
//!
//! The second row is not a config value and is not the same number: treating the two as
//! one epsilon is a silent correctness bug, so the callers pass eps explicitly and the
//! engine pins the `1e-6` default in one named constant.
//!
//! The arithmetic mirrors the Phase 2 oracle twin (`scripts/mimo26f/oracle/mimo26f_ref.py:60-66`):
//! the mean of squares, the reciprocal square root and the affine multiply all run in f64,
//! and the result is narrowed to f32 once. That is deliberately *more* precise than the
//! fp32 reduction the operator contract (O1) names for the device path, for the same reason
//! `grouped_gemm_host` accumulates in f64: the host side is the expectation source, so the
//! device is judged by drift instead of being tied to one reduction order.
//!
//! The device entry point is **not** here yet: a later step adds the RMSNorm kernel and this host
//! twin becomes the reference it is judged against.

use super::{Fp8Error, Fp8Result};

/// The upstream module's default eps (`refs/tf_glm_moe_dsa.py:49`), used by
/// `q_a_layernorm` / `kv_a_layernorm` because those two call sites pass no eps
/// (`:336`, `:344`). The trunk norms use the config's `rms_norm_eps` (1e-5) instead.
pub const CLASS_DEFAULT_EPS: f32 = 1e-6;

/// One RMSNorm row set: `out = x / sqrt(mean(x^2) + eps) * weight`, f64 reduction.
///
/// `x` and `out` are `[rows, width]` row-major; `weight` has `width` entries. Every row is
/// computed independently, so `rows` (the `S` parameter) is free.
pub fn rms_norm_host(
    x: &[f32],
    weight: &[f32],
    rows: u32,
    width: u32,
    eps: f32,
    out: &mut [f32],
) -> Fp8Result<()> {
    let r = rows as usize;
    let w = width as usize;
    if r == 0 || w == 0 {
        return Err(Fp8Error::InvalidArgument("empty rms norm input"));
    }
    if x.len() < r * w || out.len() < r * w {
        return Err(Fp8Error::InvalidArgument(
            "rms norm buffers shorter than [rows, width]",
        ));
    }
    if weight.len() != w {
        return Err(Fp8Error::InvalidArgument(
            "rms norm weight length must equal the row width",
        ));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Fp8Error::InvalidArgument(
            "rms norm eps must be a positive finite value",
        ));
    }
    let eps = eps as f64;
    for row in 0..r {
        let src = &x[row * w..(row + 1) * w];
        let dst = &mut out[row * w..(row + 1) * w];
        let mut sq = 0.0f64;
        for v in src {
            if !v.is_finite() {
                return Err(Fp8Error::InvalidArgument("non-finite value in rms norm input"));
            }
            sq += (*v as f64) * (*v as f64);
        }
        // Division by the root, not multiplication by its reciprocal: the oracle does the
        // same, and the two differ in the last ulp.
        let denom = (sq / w as f64 + eps).sqrt();
        for i in 0..w {
            dst[i] = (((src[i] as f64) / denom) * weight[i] as f64) as f32;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Device entry point (the first device primitive)
// ---------------------------------------------------------------------------
//
// Launch lives in `cuda/mimo26f_norm.cu`. The kernel is one launch on caller-owned
// buffers: no allocation, no `write`/`read`, no synchronise, so it is legal
// inside a `Graph::capture_on` window (I-G3).
//
// `eps` has **no default**. The two epsilon families (trunk `config.rms_norm_eps`
// = 1e-5, `q_a_layernorm`/`kv_a_layernorm` = 1e-6) are the defect class an earlier
// review #61 found: a convenience default would let a call site collapse them
// silently. The engine names the constant at every call site
// (`forward.rs`'s `QKV_A_LAYERNORM_EPS`).

#[cfg(not(mimo26f_no_cuda))]
mod device {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        fn mimo26f_rms_norm(
            stream: *mut core::ffi::c_void,
            x: *const f32,
            weight: *const f32,
            out: *mut f32,
            rows: u32,
            width: u32,
            eps: f32,
        ) -> i32;
        fn mimo26f_rms_norm_probe(
            stream: *mut core::ffi::c_void,
            x: *const f32,
            weight: *const f32,
            out: *mut f32,
            ss_out: *mut f32,
            rows: u32,
            width: u32,
            eps: f32,
        ) -> i32;
    }

    /// Device twin of [`super::rms_norm_host`]. `eps` is **required**: the two
    /// epsilon families must be named at every call site.
    ///
    /// `x` and `out` may alias (in-place norm is a legal call, exactly as in the
    /// host twin); `weight` must be exactly `width` f32 values.
    pub fn rms_norm_device(
        stream: &Stream,
        x: &DeviceBuf,
        weight: &DeviceBuf,
        out: &mut DeviceBuf,
        rows: u32,
        width: u32,
        eps: f32,
    ) -> Fp8Result<()> {
        if rows == 0 || width == 0 {
            return Err(Fp8Error::InvalidArgument("empty rms norm input"));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Fp8Error::InvalidArgument(
                "rms norm eps must be a positive finite value",
            ));
        }
        let elems = rows as usize * width as usize;
        if x.bytes() < elems * 4 || out.bytes() < elems * 4 {
            return Err(Fp8Error::InvalidArgument(
                "rms norm device buffers shorter than [rows, width]",
            ));
        }
        if weight.bytes() != width as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "rms norm weight length must equal the row width",
            ));
        }
        let ret = unsafe {
            mimo26f_rms_norm(
                stream.as_raw(),
                x.ptr() as *const f32,
                weight.ptr() as *const f32,
                out.ptr_mut() as *mut f32,
                rows,
                width,
                eps,
            )
        };
        crate::error::check(ret, "mimo26f_rms_norm").map_err(Fp8Error::from)
    }

    /// Device probe twin of [`rms_norm_device`]: runs the **same** kernel and additionally
    /// writes the pre-sqrt sum of squares the kernel actually reduced into `ss_out` (one f32
    /// per row).
    ///
    /// This is the additive diagnostic tap the layer-78 `enorm` investigation needs: the
    /// host-side witness can only record the operands *handed* to the kernel, never the
    /// reduction the kernel ran. The tap does not change the arithmetic (the kernel stores
    /// `reduction[0]` after the tree and before the mean), so `out` is bit-identical to
    /// [`rms_norm_device`]'s output for the same inputs. `ss_out` must be a separate buffer
    /// of at least `rows` f32 values; too small is refused by name rather than truncated.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_probe_device(
        stream: &Stream,
        x: &DeviceBuf,
        weight: &DeviceBuf,
        out: &mut DeviceBuf,
        ss_out: &mut DeviceBuf,
        rows: u32,
        width: u32,
        eps: f32,
    ) -> Fp8Result<()> {
        if rows == 0 || width == 0 {
            return Err(Fp8Error::InvalidArgument("empty rms norm input"));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Fp8Error::InvalidArgument(
                "rms norm eps must be a positive finite value",
            ));
        }
        let elems = rows as usize * width as usize;
        if x.bytes() < elems * 4 || out.bytes() < elems * 4 {
            return Err(Fp8Error::InvalidArgument(
                "rms norm device buffers shorter than [rows, width]",
            ));
        }
        if weight.bytes() != width as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "rms norm weight length must equal the row width",
            ));
        }
        if ss_out.bytes() < rows as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "rms norm probe sum-of-squares buffer shorter than one f32 per row",
            ));
        }
        let ret = unsafe {
            mimo26f_rms_norm_probe(
                stream.as_raw(),
                x.ptr() as *const f32,
                weight.ptr() as *const f32,
                out.ptr_mut() as *mut f32,
                ss_out.ptr_mut() as *mut f32,
                rows,
                width,
                eps,
            )
        };
        crate::error::check(ret, "mimo26f_rms_norm_probe").map_err(Fp8Error::from)
    }
}

#[cfg(mimo26f_no_cuda)]
mod device_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// Declarations-only build: no device, so this fails loudly.
    pub fn rms_norm_device(
        _stream: &Stream,
        _x: &DeviceBuf,
        _weight: &DeviceBuf,
        _out: &mut DeviceBuf,
        _rows: u32,
        _width: u32,
        _eps: f32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device rms norm requires a CUDA build (this is declarations-only)",
        ))
    }

    /// Declarations-only build: the probe tap needs the device kernel, so it fails loudly
    /// instead of returning an empty `ss_out` that a caller could mistake for a reading.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_probe_device(
        _stream: &Stream,
        _x: &DeviceBuf,
        _weight: &DeviceBuf,
        _out: &mut DeviceBuf,
        _ss_out: &mut DeviceBuf,
        _rows: u32,
        _width: u32,
        _eps: f32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device rms norm probe requires a CUDA build (this is declarations-only)",
        ))
    }
}

#[cfg(not(mimo26f_no_cuda))]
pub use device::{rms_norm_device, rms_norm_probe_device};
#[cfg(mimo26f_no_cuda)]
pub use device_stub::{rms_norm_device, rms_norm_probe_device};

// ---------------------------------------------------------------------------
// Device reference arm for the MTP head: the layer-78 `normed` face
// ---------------------------------------------------------------------------
//
// The judged `normed` face is judged device-against-device, bit for bit, so the
// reference leg must be a separately compiled DEVICE translation unit with the same
// flags as the judged one. `cuda/mimo26f_mtp78_normed_ref.cu` is that unit; it mirrors
// `mimo26f_rms_norm_kernel`'s 256-slot f32 tree and its pinned intrinsics exactly, which
// is what makes the two arms bit-identical on the same operands.
//
// `rms_norm_ref_host` is the declarations-only twin used by the CPU tests: a host
// implementation of the SAME expression order (per-thread accumulation stride 256, the
// 128..1 pairwise tree, then the divide-by-root and the affine multiply). It is not a
// substitute for the device arm on a lease; it is how the sandbox proves that the
// reference expression reproduces the production device-order norm bit for bit.

/// The reference arm's f32 row, computed in the device kernel's own association order.
///
/// The host `f32` operations (`+`, `*`, `/`, `sqrt`) are IEEE-754 round-to-nearest and
/// Rust does not enable floating-point contraction, so this sequence is the same set of
/// single-rounded operations as the kernel's `__fadd_rn` / `__fmul_rn` / `__fdiv_rn` /
/// `__fsqrt_rn` chain (over the non-subnormal range: the kernel's fast-math `ftz` does
/// not flush values this gate uses).
pub fn rms_norm_ref_host(
    x: &[f32],
    weight: &[f32],
    rows: u32,
    width: u32,
    eps: f32,
    out: &mut [f32],
) -> Fp8Result<()> {
    let r = rows as usize;
    let w = width as usize;
    if r == 0 || w == 0 {
        return Err(Fp8Error::InvalidArgument("empty rms norm reference input"));
    }
    if x.len() < r * w || out.len() < r * w {
        return Err(Fp8Error::InvalidArgument(
            "rms norm reference buffers shorter than [rows, width]",
        ));
    }
    if weight.len() != w {
        return Err(Fp8Error::InvalidArgument(
            "rms norm reference weight length must equal the row width",
        ));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Fp8Error::InvalidArgument(
            "rms norm reference eps must be a positive finite value",
        ));
    }
    let mut reduction = [0.0f32; 256];
    for row in 0..r {
        let src = &x[row * w..(row + 1) * w];
        for (thread, slot) in reduction.iter_mut().enumerate() {
            let mut local = 0.0f32;
            let mut i = thread;
            while i < w {
                let value = src[i];
                let product = value * value;
                local += product;
                i += 256;
            }
            *slot = local;
        }
        let mut off = 128usize;
        while off > 0 {
            for thread in 0..off {
                let right = reduction[thread + off];
                reduction[thread] += right;
            }
            off >>= 1;
        }
        let mean = reduction[0] / w as f32;
        let denom = (mean + eps).sqrt();
        let dst = &mut out[row * w..(row + 1) * w];
        for i in 0..w {
            dst[i] = (src[i] / denom) * weight[i];
        }
    }
    Ok(())
}

/// Run the same-flag device reference TU (`cuda/mimo26f_mtp78_normed_ref.cu`).
///
/// `rows` is the number of rows to recompute (the layer-78 face uses one). Inputs are
/// the exact production operands: the row the production `shared_head.norm` was handed
/// and the same widened f32 weight. The output is the reference arm's own result; the
/// caller compares it against the production readback element by element.
#[cfg(not(mimo26f_no_cuda))]
pub fn rms_norm_ref_device(
    stream: &crate::host::Stream,
    x: &crate::host::DeviceBuf,
    weight: &crate::host::DeviceBuf,
    out: &mut crate::host::DeviceBuf,
    rows: u32,
    width: u32,
    eps: f32,
) -> Fp8Result<()> {
    if rows == 0 || width == 0 {
        return Err(Fp8Error::InvalidArgument("empty rms norm reference input"));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(Fp8Error::InvalidArgument(
            "rms norm reference eps must be a positive finite value",
        ));
    }
    let elems = rows as usize * width as usize;
    if x.bytes() < elems * 4 || out.bytes() < elems * 4 {
        return Err(Fp8Error::InvalidArgument(
            "rms norm reference device buffers shorter than [rows, width]",
        ));
    }
    if weight.bytes() != width as usize * 4 {
        return Err(Fp8Error::InvalidArgument(
            "rms norm reference weight length must equal the row width",
        ));
    }
    extern "C" {
        fn mimo26f_mtp78_normed_ref(
            stream: *mut core::ffi::c_void,
            x: *const f32,
            weight: *const f32,
            out: *mut f32,
            rows: u32,
            width: u32,
            eps: f32,
        ) -> i32;
    }
    let ret = unsafe {
        mimo26f_mtp78_normed_ref(
            stream.as_raw(),
            x.ptr() as *const f32,
            weight.ptr() as *const f32,
            out.ptr_mut() as *mut f32,
            rows,
            width,
            eps,
        )
    };
    crate::error::check(ret, "mimo26f_mtp78_normed_ref").map_err(Fp8Error::from)
}

/// Declarations-only build: the device reference arm has no device to run on, so it
/// refuses loudly instead of returning a row that was never computed.
#[cfg(mimo26f_no_cuda)]
pub fn rms_norm_ref_device(
    _stream: &crate::host::Stream,
    _x: &crate::host::DeviceBuf,
    _weight: &crate::host::DeviceBuf,
    _out: &mut crate::host::DeviceBuf,
    _rows: u32,
    _width: u32,
    _eps: f32,
) -> Fp8Result<()> {
    Err(Fp8Error::Unsupported(
        "device rms norm reference arm requires a CUDA build (this is declarations-only)",
    ))
}
