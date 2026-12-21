//! Element-wise glue host twins.
//!
//! "Element-wise glue" is one of the three primitives the
//! kernel list is missing: the residual adds, the `silu(gate) * up` product the `Plain`
//! gate/up GEMMs need (the host decode chose `Plain` x2 over the fused `GateUpFused` weight layout),
//! and the top-k weighted accumulation of the expert outputs. The host decode ran all of them on the
//! host; the device primitives turn them into capture-safe device kernels and these functions become the
//! references those kernels are judged against.
//!
//! Precision follows the existing host twins in this crate: `silu` and the weighted expert
//! accumulation run in f64 (exactly like `moe::swiglu_mlp_host` / `moe::moe_experts_host`,
//! whose loops these mirror), while a plain residual add is a single f32 addition -- an
//! f64 intermediate would round back to the same f32, so there is no precision to buy.

use super::{Fp8Error, Fp8Result};

/// `silu(x) = x / (1 + exp(-x))`, f64 (same expression as `moe.rs`'s private twin).
pub fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// `dst[i] += src[i]`, element-wise, f32.
pub fn add_in_place_host(dst: &mut [f32], src: &[f32]) -> Fp8Result<()> {
    if dst.len() < src.len() {
        return Err(Fp8Error::InvalidArgument(
            "residual add destination shorter than the source",
        ));
    }
    for (d, s) in dst.iter_mut().zip(src) {
        *d += *s;
    }
    Ok(())
}

/// `out[i] = silu(gate[i]) * up[i]`, f64 product narrowed to f32 once.
///
/// This is the `Plain` x2 replacement for the fused `silu(gate) * up` the
/// `GroupedGemmKind::GateUpFused` kernel computes internally, so it must use the same
/// `silu` expression as that kernel's host twin.
pub fn silu_mul_host(gate: &[f32], up: &[f32], out: &mut [f32]) -> Fp8Result<()> {
    if gate.len() != up.len() || out.len() < gate.len() {
        return Err(Fp8Error::InvalidArgument(
            "silu_mul needs gate/up of equal length and an output at least as long",
        ));
    }
    for i in 0..gate.len() {
        if !gate[i].is_finite() || !up[i].is_finite() {
            return Err(Fp8Error::InvalidArgument("non-finite silu_mul input"));
        }
        out[i] = (silu(gate[i] as f64) * up[i] as f64) as f32;
    }
    Ok(())
}

/// `acc[i] += weight * src[i]` with an f64 accumulator.
///
/// The expert outputs are combined this way (one slot per routed expert, f64 accumulation
/// and one narrowing at the end), which is the accumulation order `moe::moe_experts_host`
/// already uses for the same sum.
pub fn accumulate_scaled_host(acc: &mut [f64], src: &[f32], weight: f64) -> Fp8Result<()> {
    if acc.len() < src.len() {
        return Err(Fp8Error::InvalidArgument(
            "accumulator shorter than the source",
        ));
    }
    if !weight.is_finite() {
        return Err(Fp8Error::InvalidArgument("non-finite accumulation weight"));
    }
    for (a, s) in acc.iter_mut().zip(src) {
        if !s.is_finite() {
            return Err(Fp8Error::InvalidArgument("non-finite accumulation input"));
        }
        *a += weight * (*s as f64);
    }
    Ok(())
}

/// Narrow an f64 accumulator into f32 (one rounding, the end of the expert sum).
pub fn narrow_host(acc: &[f64], out: &mut [f32]) -> Fp8Result<()> {
    if out.len() < acc.len() {
        return Err(Fp8Error::InvalidArgument(
            "narrow destination shorter than the accumulator",
        ));
    }
    for (o, a) in out.iter_mut().zip(acc) {
        *o = *a as f32;
    }
    Ok(())
}

/// Narrow f32 into bf16 bit patterns, one RNE rounding per element.
///
/// This is the host twin of the device `narrow_f32_bf16` kernel and the piece the
/// indexer-K FP8 encoder needs before the FP8 block quantiser (which consumes bf16): the
/// engine's activation dtype is bf16, so `encode_row` narrows first. There is
/// exactly one rounding rule in the crate (`dequant::f32_to_bf16_rne`); this
/// wrapper only applies it element-wise, which is what makes the device/GPU
/// comparison an EXACT one rather than a tolerance.
pub fn narrow_f32_bf16_host(x: &[f32], out: &mut [u16]) -> Fp8Result<()> {
    if out.len() < x.len() {
        return Err(Fp8Error::InvalidArgument(
            "bf16 narrow destination shorter than the source",
        ));
    }
    for (o, v) in out.iter_mut().zip(x) {
        *o = super::dequant::f32_to_bf16_rne(*v);
    }
    Ok(())
}

/// Fill `out` with a constant (host twin of the device `fill_f32` kernel).
///
/// The device kernel's reason to exist is that `DeviceBuf::write` is illegal
/// inside a capture window (I-G3): the BF16 indexer row's unit scale must be
/// produced by a launch, not by a host write.
pub fn fill_f32_host(out: &mut [f32], value: f32) {
    for o in out.iter_mut() {
        *o = value;
    }
}

/// Host twin of the `k_nope || k_rot` concat / head-slice glue in `expand_kv`
/// (the loop at `forward.rs:1042-1052`), byte-preserving and order-free, hence EXACT.
///
/// `expanded` is `[rows, heads, qk_nope + v_head]` (`kv_b_proj` output),
/// `rot` is `[rows, qk_rope]` (shared across heads); the outputs are the packed
/// `[rows, heads, qk_nope + qk_rope]` keys and `[rows, heads, v_head]` values the
/// sparse MLA kernel consumes.
#[allow(clippy::too_many_arguments)]
pub fn concat_k_nope_rot_host(
    expanded: &[f32],
    rot: &[f32],
    keys: &mut [f32],
    values: &mut [f32],
    rows: u32,
    heads: u32,
    qk_nope: u32,
    qk_rope: u32,
    v_head: u32,
) -> Fp8Result<()> {
    if rows == 0 || heads == 0 || qk_nope == 0 || qk_rope == 0 || v_head == 0 {
        return Err(Fp8Error::InvalidArgument(
            "concat_k_nope_rot: zero-sized dimension",
        ));
    }
    let (r, h) = (rows as usize, heads as usize);
    let (nope, rope, vdim) = (qk_nope as usize, qk_rope as usize, v_head as usize);
    let per_head = nope + vdim;
    let qk_head = nope + rope;
    if expanded.len() < r * h * per_head || rot.len() < r * rope {
        return Err(Fp8Error::InvalidArgument(
            "concat_k_nope_rot: source buffers shorter than their shapes",
        ));
    }
    if keys.len() < r * h * qk_head || values.len() < r * h * vdim {
        return Err(Fp8Error::InvalidArgument(
            "concat_k_nope_rot: destination buffers shorter than their shapes",
        ));
    }
    for row in 0..r {
        for head in 0..h {
            let src = &expanded[(row * h + head) * per_head..(row * h + head) * per_head + per_head];
            let k_base = (row * h + head) * qk_head;
            let v_base = (row * h + head) * vdim;
            keys[k_base..k_base + nope].copy_from_slice(&src[..nope]);
            keys[k_base + nope..k_base + qk_head]
                .copy_from_slice(&rot[row * rope..(row + 1) * rope]);
            values[v_base..v_base + vdim].copy_from_slice(&src[nope..nope + vdim]);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Device entry points (the second device-step primitive)
// ---------------------------------------------------------------------------
//
// Launch lives in `cuda/mimo26f_elementwise.cu`. Every entry is one launch on
// caller-owned `DeviceBuf`s: no allocation, no `write`/`read` and no synchronise
// inside the body, so all of them are legal inside a `Graph::capture_on` window
// (I-G3). `fill_f32` exists precisely to replace the capture-illegal
// `DeviceBuf::write` for constants.

#[cfg(not(mimo26f_no_cuda))]
mod device {
    use super::*;
    use crate::error::check;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        fn mimo26f_add_in_place(
            stream: *mut core::ffi::c_void,
            dst: *mut f32,
            src: *const f32,
            n: usize,
        ) -> i32;

        fn mimo26f_accumulate_scaled(
            stream: *mut core::ffi::c_void,
            acc: *mut f64,
            src: *const f32,
            weight: f64,
            n: usize,
        ) -> i32;

        fn mimo26f_narrow_f64_f32(
            stream: *mut core::ffi::c_void,
            acc: *const f64,
            out: *mut f32,
            n: usize,
        ) -> i32;

        fn mimo26f_narrow_f32_bf16(
            stream: *mut core::ffi::c_void,
            x: *const f32,
            out: *mut u16,
            n: usize,
        ) -> i32;

        fn mimo26f_fill_f32(
            stream: *mut core::ffi::c_void,
            dst: *mut f32,
            value: f32,
            n: usize,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        fn mimo26f_concat_k_nope_rot(
            stream: *mut core::ffi::c_void,
            expanded: *const f32,
            rot: *const f32,
            keys: *mut f32,
            values: *mut f32,
            rows: u32,
            heads: u32,
            qk_nope: u32,
            qk_rope: u32,
            v_head: u32,
        ) -> i32;
    }

    /// Device twin of [`super::add_in_place_host`]: `dst[i] += src[i]`, EXACT.
    pub fn add_in_place_device(
        stream: &Stream,
        dst: &mut DeviceBuf,
        src: &DeviceBuf,
        n: usize,
    ) -> Fp8Result<()> {
        if n == 0 {
            return Err(Fp8Error::InvalidArgument("empty residual add"));
        }
        if dst.bytes() < n * 4 || src.bytes() < n * 4 {
            return Err(Fp8Error::InvalidArgument(
                "residual add buffers smaller than n",
            ));
        }
        let ret = unsafe {
            mimo26f_add_in_place(stream.as_raw(), dst.ptr_mut() as *mut f32, src.ptr() as *const f32, n)
        };
        check(ret, "mimo26f_add_in_place").map_err(Fp8Error::from)
    }

    /// Device twin of [`super::accumulate_scaled_host`], one launch per slot:
    /// `acc[i] = __dadd_rn(acc[i], __dmul_rn(weight, src[i]))`, EXACT.
    ///
    /// EXACT requires the caller to launch the slots in the host twin's order
    /// (`forward.rs:948`'s `picked.iter().enumerate()`) and to pass the exact
    /// `routed.weights[slot] as f64` bit pattern (an f32->f64 widening is exact).
    pub fn accumulate_scaled_device(
        stream: &Stream,
        acc: &mut DeviceBuf,
        src: &DeviceBuf,
        weight: f64,
        n: usize,
    ) -> Fp8Result<()> {
        if n == 0 {
            return Err(Fp8Error::InvalidArgument("empty accumulation"));
        }
        if !weight.is_finite() {
            return Err(Fp8Error::InvalidArgument("non-finite accumulation weight"));
        }
        if acc.bytes() < n * 8 || src.bytes() < n * 4 {
            return Err(Fp8Error::InvalidArgument(
                "accumulate buffers smaller than n",
            ));
        }
        let ret = unsafe {
            mimo26f_accumulate_scaled(
                stream.as_raw(),
                acc.ptr_mut() as *mut f64,
                src.ptr() as *const f32,
                weight,
                n,
            )
        };
        check(ret, "mimo26f_accumulate_scaled").map_err(Fp8Error::from)
    }

    /// Device twin of [`super::narrow_host`]: f64 -> f32, one RNE rounding, EXACT.
    pub fn narrow_f64_f32_device(
        stream: &Stream,
        acc: &DeviceBuf,
        out: &mut DeviceBuf,
        n: usize,
    ) -> Fp8Result<()> {
        if n == 0 {
            return Err(Fp8Error::InvalidArgument("empty f64 narrow"));
        }
        if acc.bytes() < n * 8 || out.bytes() < n * 4 {
            return Err(Fp8Error::InvalidArgument("narrow buffers smaller than n"));
        }
        let ret = unsafe {
            mimo26f_narrow_f64_f32(
                stream.as_raw(),
                acc.ptr() as *const f64,
                out.ptr_mut() as *mut f32,
                n,
            )
        };
        check(ret, "mimo26f_narrow_f64_f32").map_err(Fp8Error::from)
    }

    /// Device twin of [`super::narrow_f32_bf16_host`]: f32 -> bf16 RNE, EXACT.
    pub fn narrow_f32_bf16_device(
        stream: &Stream,
        x: &DeviceBuf,
        out: &mut DeviceBuf,
        n: usize,
    ) -> Fp8Result<()> {
        if n == 0 {
            return Err(Fp8Error::InvalidArgument("empty bf16 narrow"));
        }
        if x.bytes() < n * 4 || out.bytes() < n * 2 {
            return Err(Fp8Error::InvalidArgument("bf16 narrow buffers smaller than n"));
        }
        let ret = unsafe {
            mimo26f_narrow_f32_bf16(
                stream.as_raw(),
                x.ptr() as *const f32,
                out.ptr_mut() as *mut u16,
                n,
            )
        };
        check(ret, "mimo26f_narrow_f32_bf16").map_err(Fp8Error::from)
    }

    /// Device twin of [`super::fill_f32_host`], EXACT. Capture-legal constant write.
    pub fn fill_f32_device(
        stream: &Stream,
        dst: &mut DeviceBuf,
        value: f32,
        n: usize,
    ) -> Fp8Result<()> {
        if n == 0 {
            return Err(Fp8Error::InvalidArgument("empty fill"));
        }
        if dst.bytes() < n * 4 {
            return Err(Fp8Error::InvalidArgument("fill buffer smaller than n"));
        }
        let ret =
            unsafe { mimo26f_fill_f32(stream.as_raw(), dst.ptr_mut() as *mut f32, value, n) };
        check(ret, "mimo26f_fill_f32").map_err(Fp8Error::from)
    }

    /// Device twin of [`super::concat_k_nope_rot_host`], EXACT (pure moves).
    #[allow(clippy::too_many_arguments)]
    pub fn concat_k_nope_rot_device(
        stream: &Stream,
        expanded: &DeviceBuf,
        rot: &DeviceBuf,
        keys: &mut DeviceBuf,
        values: &mut DeviceBuf,
        rows: u32,
        heads: u32,
        qk_nope: u32,
        qk_rope: u32,
        v_head: u32,
    ) -> Fp8Result<()> {
        if rows == 0 || heads == 0 || qk_nope == 0 || qk_rope == 0 || v_head == 0 {
            return Err(Fp8Error::InvalidArgument(
                "concat_k_nope_rot: zero-sized dimension",
            ));
        }
        let per_head = (qk_nope + v_head) as usize;
        let qk_head = (qk_nope + qk_rope) as usize;
        let (r, h) = (rows as usize, heads as usize);
        if expanded.bytes() < r * h * per_head * 4
            || rot.bytes() < r * qk_rope as usize * 4
            || keys.bytes() < r * h * qk_head * 4
            || values.bytes() < r * h * v_head as usize * 4
        {
            return Err(Fp8Error::InvalidArgument(
                "concat_k_nope_rot: a buffer is smaller than its shape",
            ));
        }
        let ret = unsafe {
            mimo26f_concat_k_nope_rot(
                stream.as_raw(),
                expanded.ptr() as *const f32,
                rot.ptr() as *const f32,
                keys.ptr_mut() as *mut f32,
                values.ptr_mut() as *mut f32,
                rows,
                heads,
                qk_nope,
                qk_rope,
                v_head,
            )
        };
        check(ret, "mimo26f_concat_k_nope_rot").map_err(Fp8Error::from)
    }
}

#[cfg(mimo26f_no_cuda)]
mod device_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// Declarations-only build: no device, so this fails loudly.
    pub fn add_in_place_device(
        _stream: &Stream,
        _dst: &mut DeviceBuf,
        _src: &DeviceBuf,
        _n: usize,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device element-wise add requires a CUDA build (this is declarations-only)",
        ))
    }

    /// See the CUDA twin.
    pub fn accumulate_scaled_device(
        _stream: &Stream,
        _acc: &mut DeviceBuf,
        _src: &DeviceBuf,
        _weight: f64,
        _n: usize,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device element-wise f64 accumulation requires a CUDA build (this is declarations-only)",
        ))
    }

    /// See the CUDA twin.
    pub fn narrow_f64_f32_device(
        _stream: &Stream,
        _acc: &DeviceBuf,
        _out: &mut DeviceBuf,
        _n: usize,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device element-wise f64 narrow requires a CUDA build (this is declarations-only)",
        ))
    }

    /// See the CUDA twin.
    pub fn narrow_f32_bf16_device(
        _stream: &Stream,
        _x: &DeviceBuf,
        _out: &mut DeviceBuf,
        _n: usize,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device element-wise bf16 narrow requires a CUDA build (this is declarations-only)",
        ))
    }

    /// See the CUDA twin.
    pub fn fill_f32_device(
        _stream: &Stream,
        _dst: &mut DeviceBuf,
        _value: f32,
        _n: usize,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device element-wise fill requires a CUDA build (this is declarations-only)",
        ))
    }

    /// See the CUDA twin.
    #[allow(clippy::too_many_arguments)]
    pub fn concat_k_nope_rot_device(
        _stream: &Stream,
        _expanded: &DeviceBuf,
        _rot: &DeviceBuf,
        _keys: &mut DeviceBuf,
        _values: &mut DeviceBuf,
        _rows: u32,
        _heads: u32,
        _qk_nope: u32,
        _qk_rope: u32,
        _v_head: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device k_nope/k_rot concat glue requires a CUDA build (this is declarations-only)",
        ))
    }
}

#[cfg(not(mimo26f_no_cuda))]
pub use device::{
    accumulate_scaled_device, add_in_place_device, concat_k_nope_rot_device, fill_f32_device,
    narrow_f32_bf16_device, narrow_f64_f32_device,
};
#[cfg(mimo26f_no_cuda)]
pub use device_stub::{
    accumulate_scaled_device, add_in_place_device, concat_k_nope_rot_device, fill_f32_device,
    narrow_f32_bf16_device, narrow_f64_f32_device,
};

/// `silu(gate) * up` is **not** a new device-step kernel: the expert path already ships
/// `cuda/mimo26f_swiglu.cu` plus `moe::swiglu_mul`, and a second implementation
/// would create a second drift contract for the same operator. The
/// re-export only gives the primitive its device-step name.
pub use super::moe::swiglu_mul as silu_mul_device;
