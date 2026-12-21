//! BF16 `lm_head` GEMV device entry and its host twin (the third device-step primitive).
//!
//! Contract O10: `lm_head(h) -> logits`, `bias=False`, no weight tying, weight
//! BF16 `[vocab, hidden]` = `[154880, 6144]` (1.772 GiB), activation f32, output
//! f32. The matrix is resident on device; the host path's `CHUNK_ROWS = 4096` is
//! a host RAM/read constraint, not a device one.
//!
//! Ported from `ds4-ref/ds4_cuda.cu:27823 mimo26f_matvec_bf16_f32_kernel` (warp
//! per column, lane strided over the row, f32 FMA accumulate, warp-shuffle
//! reduce, exact bf16->f32 left shift) with the axes assigned explicitly:
//!
//! ```text
//! grid  = (rows, ceil(out_dim / 8), 1)     out_dim % 8 == 0
//! block = (256, 1, 1)                      8 warps; warp w -> column by*8 + w
//! ```
//!
//! The ds4-ref assignment (`(ceil(out_dim/8), rows, 1)`) is not unlaunchable here:
//! reading it as `rows = vocab = 154880` (over the `gridDim.y` cap of 65535) conflates
//! the batch `rows` (host decode: S = 1) with the vocabulary; in ds4-ref `rows` is
//! `n_rows <= 8`. With the correct reading both assignments launch for this model. We
//! keep the batch on `blockIdx.x` and the columns on `blockIdx.y`, and [`launch_dims`]
//! still asserts every component against the CUDA caps, so a future vocabulary above
//! 524280 (`out_dim / 8 > 65535`) is refused instead of silently truncated. The second
//! grid component is `ceil(out_dim / 8)`, not `ceil(out_dim / (8 * warps_per_block))`:
//! `col = blockIdx.y * 8 + warp` needs one block per 8 columns (`out_dim/8 = 19360`),
//! and the other formula would cover one eighth of the vocabulary.

use super::{Fp8Error, Fp8Result};

/// CUDA `gridDim.x` is a 31-bit signed maximum.
pub const CUDA_GRID_X_MAX: u64 = (1u64 << 31) - 1;
/// CUDA `gridDim.y` / `gridDim.z` are 16-bit maxima.
pub const CUDA_GRID_Y_MAX: u32 = 65535;
pub const CUDA_GRID_Z_MAX: u32 = 65535;
/// One warp per output column, 8 warps per 256-thread block.
pub const LM_HEAD_WARPS_PER_BLOCK: u32 = 8;

/// CUDA grid for the GEMV: `(rows, ceil(out_dim / warps), 1)`.
///
/// Pure so the sandbox can assert every component against the CUDA limits
/// (`gridDim.x <= 2**31-1`, `gridDim.y/z <= 65535`) without a device.
pub fn launch_dims(rows: u32, out_dim: u32) -> (u32, u32, u32) {
    let col_groups = out_dim.div_ceil(LM_HEAD_WARPS_PER_BLOCK);
    (rows, col_groups, 1)
}

/// Host twin of the device GEMV:
/// `out[r, o] = sum_c h[r, c] * bf16_to_f32(w[o, c])`, f64 accumulator.
///
/// This is the same loop `forward::lm_head_logits` runs per chunk
/// (`forward.rs:1266-1275`): for each output row, an f64 inner product over the
/// hidden axis, narrowed to f32 once. `w` is `[out_dim, hidden]` row-major, so
/// `out_dim` is derived from `w.len() / hidden`.
pub fn gemv_bf16_host(
    h: &[f32],
    w: &[u16],
    rows: u32,
    hidden: u32,
    out: &mut [f32],
) -> Fp8Result<()> {
    if rows == 0 || hidden == 0 {
        return Err(Fp8Error::InvalidArgument("empty lm_head gemv"));
    }
    if w.is_empty() || !w.len().is_multiple_of(hidden as usize) {
        return Err(Fp8Error::InvalidArgument(
            "lm_head weight length must be a whole number of [out, hidden] rows",
        ));
    }
    let (r, c) = (rows as usize, hidden as usize);
    let out_dim = w.len() / c;
    if h.len() < r * c || out.len() < r * out_dim {
        return Err(Fp8Error::InvalidArgument(
            "lm_head gemv buffers shorter than their shapes",
        ));
    }
    for row in 0..r {
        let hrow = &h[row * c..(row + 1) * c];
        for o in 0..out_dim {
            let wrow = &w[o * c..(o + 1) * c];
            let mut acc = 0.0f64;
            for (hv, wv) in hrow.iter().zip(wrow) {
                acc += *hv as f64 * super::dequant::bf16_to_f32(*wv) as f64;
            }
            out[row * out_dim + o] = acc as f32;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Device entry point
// ---------------------------------------------------------------------------
//
// Launch lives in `cuda/mimo26f_lm_head.cu`. One launch, reads the resident weight
// and writes the caller's logits buffer: capture-legal (I-G3/I-G4). The caller
// must keep the weight `DeviceBuf` alive and at a stable address across replays
// (I-G4), i.e. it belongs in `DecodeState`'s resident set, not a per-step alloc.

#[cfg(not(mimo26f_no_cuda))]
mod device {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        fn mimo26f_lm_head_gemv(
            stream: *mut core::ffi::c_void,
            w: *const u16,
            h: *const f32,
            out: *mut f32,
            rows: u32,
            in_dim: u32,
            out_dim: u32,
        ) -> i32;
    }

    /// Device twin of [`super::gemv_bf16_host`] and of `forward::lm_head_logits`.
    ///
    /// `rows` is the activation/output row count (host decode: S = 1; the signature keeps
    /// it for batched prefill) and `out_dim` is the vocabulary. Both the kernel body
    /// (`out[row * out_dim + col]`) and the `extern "C"` launcher already carry
    /// `out_dim`; without it, guards such as `out.bytes() >= rows * 4` only
    /// type-check when `rows` is read as the vocabulary. Passing `out_dim`
    /// explicitly is the only form whose guards mean what they say.
    ///
    /// Guards mirror the host twin and the geometry: `rows>0 && in_dim>0`,
    /// `weight.bytes() >= out_dim*in_dim*2` (BF16 so x2),
    /// `hidden.bytes() >= rows*in_dim*4`, `out.bytes() >= rows*out_dim*4`.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_gemv_device(
        stream: &Stream,
        weight: &DeviceBuf,
        hidden: &DeviceBuf,
        out: &mut DeviceBuf,
        rows: u32,
        in_dim: u32,
        out_dim: u32,
    ) -> Fp8Result<()> {
        if rows == 0 || in_dim == 0 || out_dim == 0 {
            return Err(Fp8Error::InvalidArgument("empty lm_head gemv"));
        }
        if !out_dim.is_multiple_of(LM_HEAD_WARPS_PER_BLOCK) {
            return Err(Fp8Error::InvalidArgument(
                "lm_head out_dim must be a multiple of 8 for the warp-per-column geometry",
            ));
        }
        let (gx, gy, gz) = launch_dims(rows, out_dim);
        if gx as u64 > CUDA_GRID_X_MAX || gy > CUDA_GRID_Y_MAX || gz > CUDA_GRID_Z_MAX {
            return Err(Fp8Error::InvalidArgument(
                "lm_head launch geometry exceeds the CUDA grid limits",
            ));
        }
        if weight.bytes() < out_dim as usize * in_dim as usize * 2 {
            return Err(Fp8Error::InvalidArgument(
                "lm_head weight device buffer smaller than [out_dim, in_dim] bf16",
            ));
        }
        if hidden.bytes() < rows as usize * in_dim as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "lm_head activation device buffer smaller than [rows, in_dim] f32",
            ));
        }
        if out.bytes() < rows as usize * out_dim as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "lm_head output device buffer smaller than [rows, out_dim] f32",
            ));
        }
        let ret = unsafe {
            mimo26f_lm_head_gemv(
                stream.as_raw(),
                weight.ptr() as *const u16,
                hidden.ptr() as *const f32,
                out.ptr_mut() as *mut f32,
                rows,
                in_dim,
                out_dim,
            )
        };
        crate::error::check(ret, "mimo26f_lm_head_gemv").map_err(Fp8Error::from)
    }
}

#[cfg(mimo26f_no_cuda)]
mod device_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// Declarations-only build: no device, so this fails loudly.
    #[allow(clippy::too_many_arguments)]
    pub fn lm_head_gemv_device(
        _stream: &Stream,
        _weight: &DeviceBuf,
        _hidden: &DeviceBuf,
        _out: &mut DeviceBuf,
        _rows: u32,
        _in_dim: u32,
        _out_dim: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device lm_head gemv requires a CUDA build (this is declarations-only)",
        ))
    }
}

#[cfg(not(mimo26f_no_cuda))]
pub use device::lm_head_gemv_device;
#[cfg(mimo26f_no_cuda)]
pub use device_stub::lm_head_gemv_device;
