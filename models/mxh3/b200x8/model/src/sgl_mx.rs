//! R2 FP8 step 1: SGLang 0.5.23's `--quantization mxfp8` linear path, behind `IG_MXH3_MXFP8=1` (default off;
//! a precision-affecting option, so never on by default).
//!
//! What SGLang does with `--quantization mxfp8` (multimodal_gen/runtime/layers/quantization/mxfp8_online.py,
//! models/dits/minimax_h3.py), mirrored here call for call:
//!   at load    every quantized linear's bf16 weight [n, k] -> mxfp8_quantize_swizzled -> e4m3 [n, k] plus
//!              swizzled E8M0 block-32 scales; the bf16 copy is dropped
//!   per call   a bf16 input is quantized the same way (`apply`: x.reshape(-1, k).contiguous()); the DiT block
//!              hands qkv / fc1 a prequantized input (norm -> indexed_scale_shift_mxfp8_) and fc2 the output of
//!              silu_mul_mxfp8; the GEMM is torch scaled_mm (BlockWise1x32, SWIZZLE_32_4_4) -> cuBLASLt
//! Quantized linears (those built with quant_config; K % 32 == 0, N % 16 == 0, bf16 params): the 50 blocks'
//! AdaLN / qkv / out_proj / fc1 / fc2, the refiner's condition_proj and its two blocks' qkv / out_proj / fc1 /
//! fc2, the final layer's AdaLN. The time embedder, patch projections and video / audio out keep their
//! (fp32, quant_config=None) paths; the text encoder is not part of the DiT and is unchanged.
//! Kernels: mxh3_kernels::sgl::Mx (SGLang's own Triton cubins + torch's cuBLASLt descriptor).
//! English-only code.

pub const ENV: &str = "IG_MXH3_MXFP8";
/// The cuBLASLt workspace torch gives scaled_mm (MAX_WORKSPACE_BYTES in SGLang's cuBLASLt log, 1 MiB).
pub const LT_WORKSPACE: i64 = 1 << 20;

/// `IG_MXH3_MXFP8=1` turns the mxfp8 path on; unset or any other value leaves the bf16 path.
pub fn enabled() -> bool {
    std::env::var(ENV).is_ok_and(|v| v == "1")
}

#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
pub mod device {
    use crate::sgl_r1::device::upload;
    use mxh3_kernels::ops::{DeviceBuf, Ops};
    use mxh3_kernels::sgl::{aten, DevPtr, Mx};

    fn ptr(b: &DeviceBuf) -> DevPtr {
        b.as_ptr() as DevPtr
    }

    /// Open SGLang's mxfp8 kernels on `device` when the switch is on.
    pub fn open_if_enabled(device: i32) -> Result<Option<Mx>, String> {
        if super::enabled() {
            Mx::open(device, super::LT_WORKSPACE).map(Some)
        } else {
            Ok(None)
        }
    }

    /// One quantized weight: e4m3 [n, k] and its swizzled scales.
    pub struct MxW {
        pub q: DeviceBuf,
        pub s: DeviceBuf,
        pub n: usize,
        pub k: usize,
    }

    impl MxW {
        /// Upload the bf16 weight [n, k] (host bytes, SGLang's in-memory layout), quantize it on the ops stream
        /// (process_weights_after_loading), wait, and drop the bf16 staging copy. The scales are zeroed first
        /// (SGLang's _alloc zero-allocates them).
        pub fn from_host(ops: &Ops, mx: &Mx, bf16: &[u8], n: usize, k: usize) -> Result<MxW, String> {
            if bf16.len() != n * k * 2 {
                return Err(format!("mx weight: {} bytes for [{n}, {k}] bf16", bf16.len()));
            }
            let s = ops.stream_ptr();
            let staging = upload(ops, bf16)?;
            let q = ops.alloc(n * k)?;
            let sb = Mx::scale_bytes(n as i64, k as i64) as usize;
            let sc = ops.alloc(sb)?;
            aten::zero(s, ptr(&sc), sb as i64)?;
            mx.quant(s, ptr(&staging), ptr(&q), ptr(&sc), n as i64, k as i64, k as i64)?;
            ops.sync()?;
            drop(staging);
            Ok(MxW { q, s: sc, n, k })
        }
    }

    /// Activation scratch for a [rows <= max_rows, k] operand: e4m3 rows and swizzled scales, the scales
    /// zeroed once (SGLang zero-allocates per call; the kernels write every valid position, and the padding
    /// rows only feed output rows >= m, which the GEMM does not produce).
    pub struct MxA {
        pub q: DeviceBuf,
        pub s: DeviceBuf,
        pub max_rows: usize,
        pub k: usize,
    }

    impl MxA {
        pub fn new(ops: &Ops, max_rows: usize, k: usize) -> Result<MxA, String> {
            let rows = max_rows.max(1);
            let q = ops.alloc(rows * k)?;
            let sb = Mx::scale_bytes(rows as i64, k as i64) as usize;
            let s = ops.alloc(sb)?;
            aten::zero(ops.stream_ptr(), ptr(&s), sb as i64)?;
            ops.sync()?;
            Ok(MxA { q, s, max_rows: rows, k })
        }

        pub fn q(&self) -> DevPtr {
            ptr(&self.q)
        }

        pub fn s(&self) -> DevPtr {
            ptr(&self.s)
        }
    }

    /// `MXFP8OnlineLinearMethod.apply` on a bf16 input: quantize x [m, k] (row stride k), then the
    /// block-scaled GEMM into out [m, n] bf16 (+ bias, null for none).
    pub fn linear(mx: &Mx, s: DevPtr, out: DevPtr, x: DevPtr, a: &MxA, w: &MxW, bias: DevPtr, m: usize)
        -> Result<(), String> {
        check(a, w, m)?;
        mx.quant(s, x, a.q(), a.s(), m as i64, w.k as i64, w.k as i64)?;
        gemm(mx, s, out, a, w, bias, m)
    }

    /// The GEMM on an already quantized input held in `a` (prequantized qkv / fc1 / fc2 inputs).
    pub fn gemm(mx: &Mx, s: DevPtr, out: DevPtr, a: &MxA, w: &MxW, bias: DevPtr, m: usize) -> Result<(), String> {
        check(a, w, m)?;
        mx.gemm(s, out, a.q(), a.s(), ptr(&w.q), ptr(&w.s), bias, m as i64, w.n as i64, w.k as i64, None)
    }

    fn check(a: &MxA, w: &MxW, m: usize) -> Result<(), String> {
        if a.k != w.k || m > a.max_rows {
            return Err(format!("mx linear: activation [{m} (max {}), {}] vs weight k {}", a.max_rows, a.k, w.k));
        }
        Ok(())
    }

    pub const NULL: DevPtr = std::ptr::null_mut();
}

#[cfg(test)]
mod tests {
    #[test]
    fn switch_is_off_unless_exactly_one() {
        // The process environment is shared by the test threads; only read it.
        let v = std::env::var(super::ENV).ok();
        assert_eq!(super::enabled(), v.as_deref() == Some("1"));
    }
}
