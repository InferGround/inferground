//! FP8 block-128 grouped GEMM (host reference).
//!
//! One GEMM per expert, each with its own e4m3 weight and F32 block scales in the FP8
//! layout (`scale[r, c]` covering the 128x128 tile at `weight[r*128:(r+1)*128,
//! c*128:(c+1)*128]`, with the partial edge tile still occupying one slot). The
//! reference path dequantises through the host twin -- there is exactly one dequantiser in
//! this crate -- and then does a plain GEMM with f64 accumulation, so the device path
//! (block-scaled FP8, f32 accumulate) is judged by drift.
//!
//! `rows_per_expert[e]` may be zero (an expert that no token routed to); a zero-row group
//! must be a no-op, not an error, and must not read its weight.
//!
//! Scale format: the reference uses the checkpoint's F32 scales. The U-W2-1 A/B
//! (`scale_fmt_ab`) requantises the same weight to UE8M0 with the dequantiser's twin and reports the
//! accuracy delta, which is the host half of that open item; the timing half is measured
//! on hardware.

use crate::host::DeviceBuf;
use super::dequant::{dequant_block_f32_host, requant_weight_ue8m0_host};
use super::fp8_layout::{scale_shape, validate_block_shapes, FP8_BLOCK};
use super::{Fp8Error, Fp8Result};

/// What the grouped GEMM does with the result.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GroupedGemmKind {
    /// `out[e] = in[e] @ weight[e]^T`, output width `out_dim`.
    Plain,
    /// The weight holds `[gate; up]` stacked (gate first, `out_dim = 2 * mi`); the output
    /// is `silu(gate) * up` with width `mi` -- the fused form the device kernel uses.
    GateUpFused,
}

/// One expert's FP8 weight plus its block scales.
#[derive(Clone, Copy, Debug)]
pub struct GroupedWeight<'a> {
    /// e4m3, row-major `[out_dim, in_dim]`.
    pub weight: &'a [u8],
    /// `(ceil(out_dim/128), ceil(in_dim/128))` F32.
    pub scale: &'a [f32],
    pub out_dim: u32,
    pub in_dim: u32,
}

impl<'a> GroupedWeight<'a> {
    /// Shape contract check (the FP8 layout rule, not a re-derivation).
    pub fn validate(&self) -> Fp8Result<()> {
        if self.in_dim == 0 || self.out_dim == 0 {
            return Err(Fp8Error::InvalidArgument("empty expert weight"));
        }
        if !self.in_dim.is_multiple_of(128) {
            return Err(Fp8Error::Unsupported(
                "in_dim must be a multiple of 128 for the block path",
            ));
        }
        let (rows, cols) = scale_shape(self.out_dim, self.in_dim);
        validate_block_shapes(self.out_dim, self.in_dim, rows, cols)?;
        if self.weight.len() < (self.out_dim as usize) * (self.in_dim as usize) {
            return Err(Fp8Error::InvalidArgument("expert weight shorter than [out, in]"));
        }
        if self.scale.len() < (rows as usize) * (cols as usize) {
            return Err(Fp8Error::InvalidArgument("expert scale shorter than the tile grid"));
        }
        Ok(())
    }
}

/// Reference grouped GEMM.
///
/// `inputs` holds one `[rows_per_expert[e], in_dim]` row-major slice per expert and `out`
/// receives one `[rows_per_expert[e], out_width]` block per expert, concatenated in expert
/// order (`out_width = out_dim` for [`GroupedGemmKind::Plain`], `out_dim / 2` for
/// [`GroupedGemmKind::GateUpFused`]).
pub fn grouped_gemm_host(
    inputs: &[&[f32]],
    weights: &[GroupedWeight<'_>],
    out: &mut [f32],
    rows_per_expert: &[u32],
    kind: GroupedGemmKind,
) -> Fp8Result<()> {
    if inputs.len() != weights.len() || weights.len() != rows_per_expert.len() {
        return Err(Fp8Error::InvalidArgument(
            "inputs/weights/rows_per_expert must have the same length",
        ));
    }
    if weights.is_empty() {
        return Err(Fp8Error::InvalidArgument("no expert groups given"));
    }
    let mut out_offset = 0usize;
    let mut scratch: Vec<f32> = Vec::new();
    for (e, w) in weights.iter().enumerate() {
        w.validate()?;
        let in_dim = w.in_dim as usize;
        let out_dim = w.out_dim as usize;
        let rows = rows_per_expert[e] as usize;
        let width = match kind {
            GroupedGemmKind::Plain => out_dim,
            GroupedGemmKind::GateUpFused => out_dim / 2,
        };
        if kind == GroupedGemmKind::GateUpFused && !out_dim.is_multiple_of(2) {
            return Err(Fp8Error::InvalidArgument("gate/up weight needs an even out_dim"));
        }
        let need = rows * width;
        if out.len() < out_offset + need {
            return Err(Fp8Error::InvalidArgument("output shorter than the grouped result"));
        }
        if rows == 0 {
            continue; // zero-row expert: no-op, and its weight is never read
        }
        if inputs[e].len() < rows * in_dim {
            return Err(Fp8Error::InvalidArgument("expert input shorter than [rows, in_dim]"));
        }
        scratch.resize(out_dim * in_dim, 0.0);
        dequant_block_f32_host(
            w.weight,
            w.scale,
            w.out_dim,
            w.in_dim,
            scale_shape(w.out_dim, w.in_dim),
            &mut scratch,
        )?;
        for r in 0..rows {
            let x = &inputs[e][r * in_dim..(r + 1) * in_dim];
            for v in x {
                if !v.is_finite() {
                    return Err(Fp8Error::InvalidArgument("non-finite GEMM input"));
                }
            }
            if kind == GroupedGemmKind::Plain {
                for o in 0..out_dim {
                    let mut acc = 0.0f64;
                    for c in 0..in_dim {
                        acc += x[c] as f64 * scratch[o * in_dim + c] as f64;
                    }
                    out[out_offset + r * width + o] = acc as f32;
                }
            } else {
                for j in 0..width {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    for c in 0..in_dim {
                        let xv = x[c] as f64;
                        g += xv * scratch[j * in_dim + c] as f64;
                        u += xv * scratch[(width + j) * in_dim + c] as f64;
                    }
                    let act = g / (1.0 + (-g).exp());
                    out[out_offset + r * width + j] = (act * u) as f32;
                }
            }
        }
        out_offset += need;
    }
    Ok(())
}

/// The host half of U-W2-1: how much accuracy the UE8M0 scale re-cast costs on one weight.
///
/// Both sides go through the same dequantiser; only the scale format differs, so the
/// returned `max_rel` is attributable to the re-cast alone. The timing half of the A/B is
/// measured on hardware (a lane line), because it depends on the GEMM backend.
pub struct ScaleFmtDelta {
    pub max_abs: f32,
    /// `max_abs` normalised by the tile's largest magnitude: the worst error expressed
    /// against the dynamic range that matters (host half of U-W2-1).
    pub amax: f32,
    /// Worst relative deviation over *every* element. Dominated by the smallest codes,
    /// whose own quantisation step is coarse relative to themselves, so it is reported
    /// next to `rms_rel` rather than alone.
    pub max_rel: f32,
    /// RMS relative deviation over elements above a 1e-3 magnitude floor: the aggregate
    /// accuracy cost, insensitive to denormals.
    pub rms_rel: f32,
    pub scale_elems: usize,
}

/// Requantise `weight`/`scale` to UE8M0 **in place** and report the dequantised
/// difference against the F32 original.
pub fn scale_fmt_ab(
    weight: &[u8],
    scale: &[f32],
    out_dim: u32,
    in_dim: u32,
) -> Fp8Result<ScaleFmtDelta> {
    if weight.is_empty() || scale.is_empty() {
        return Err(Fp8Error::InvalidArgument("empty weight/scale for the A/B"));
    }
    let dims = scale_shape(out_dim, in_dim);
    validate_block_shapes(out_dim, in_dim, dims.0, dims.1)?;
    let n = out_dim as usize * in_dim as usize;
    if weight.len() < n || scale.len() < dims.0 as usize * dims.1 as usize {
        return Err(Fp8Error::InvalidArgument("weight/scale smaller than their shapes"));
    }
    let mut before = vec![0.0f32; n];
    dequant_block_f32_host(weight, scale, out_dim, in_dim, dims, &mut before)?;
    let mut w = weight[..n].to_vec();
    let mut s = scale[..dims.0 as usize * dims.1 as usize].to_vec();
    requant_weight_ue8m0_host(&mut w, &mut s, out_dim, in_dim, dims)?;
    let mut after = vec![0.0f32; n];
    dequant_block_f32_host(&w, &s, out_dim, in_dim, dims, &mut after)?;
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut amax = 0.0f32;
    let mut sq = 0.0f64;
    let mut counted = 0usize;
    for (a, b) in after.iter().zip(&before) {
        let abs = (a - b).abs();
        max_abs = max_abs.max(abs);
        amax = amax.max(b.abs());
        let denom = b.abs().max(1e-6);
        max_rel = max_rel.max(abs / denom);
        if b.abs() >= 1e-3 {
            sq += ((abs / b.abs()) as f64) * ((abs / b.abs()) as f64);
            counted += 1;
        }
    }
    let rms_rel = if counted == 0 {
        0.0
    } else {
        (sq / counted as f64).sqrt() as f32
    };
    Ok(ScaleFmtDelta {
        max_abs,
        amax,
        max_rel,
        rms_rel,
        scale_elems: s.len(),
    })
}

// ---------------------------------------------------------------------------
// Device entry point
// ---------------------------------------------------------------------------
//
// Launch lives in `cuda/mimo26f_grouped_gemm.cu`: one thread per (row, output) element, the
// 128-block scale read per element. The scale values are plain f32 on device, so both
// U-W2-1 formats (F32 and UE8M0) run the same arithmetic and the A/B is a data difference.

#[cfg(not(mimo26f_no_cuda))]
mod device {
    use super::*;
    use crate::error::check;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn mimo26f_grouped_gemm(
            stream: *mut core::ffi::c_void,
            input: *const f32,
            weight: *const u8,
            scale: *const f32,
            out: *mut f32,
            rows: u32,
            in_dim: u32,
            out_dim: u32,
            kind: u32,
            scale_rows: u32,
            scale_cols: u32,
        ) -> i32;
    }

    /// Device twin of [`super::grouped_gemm_host`] for one expert group.
    ///
    /// `out` must hold `rows * width` with `width = out_dim` (`Plain`) or `out_dim / 2`
    /// (`GateUpFused`). A `rows == 0` group is refused here rather than launched, because
    /// the host loop has already skipped it.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_gemm(
        stream: &Stream,
        input: &DeviceBuf,
        weight: &DeviceBuf,
        scale: &DeviceBuf,
        out: &mut DeviceBuf,
        rows: u32,
        in_dim: u32,
        out_dim: u32,
        kind: GroupedGemmKind,
    ) -> Fp8Result<()> {
        if rows == 0 || in_dim == 0 || out_dim == 0 {
            return Err(Fp8Error::InvalidArgument("empty grouped gemm input"));
        }
        if !in_dim.is_multiple_of(128) {
            return Err(Fp8Error::Unsupported(
                "in_dim must be a multiple of 128 for the block path",
            ));
        }
        if kind == GroupedGemmKind::GateUpFused && !out_dim.is_multiple_of(2) {
            return Err(Fp8Error::InvalidArgument("gate/up weight needs an even out_dim"));
        }
        let (sr, sc) = scale_shape(out_dim, in_dim);
        validate_block_shapes(out_dim, in_dim, sr, sc)?;
        let width = match kind {
            GroupedGemmKind::Plain => out_dim,
            GroupedGemmKind::GateUpFused => out_dim / 2,
        };
        if input.bytes() < rows as usize * in_dim as usize * 4
            || weight.bytes() < out_dim as usize * in_dim as usize
            || scale.bytes() < sr as usize * sc as usize * 4
        {
            return Err(Fp8Error::InvalidArgument("grouped gemm inputs smaller than their shapes"));
        }
        if out.bytes() < rows as usize * width as usize * 4 {
            return Err(Fp8Error::InvalidArgument("grouped gemm output smaller than [rows, width]"));
        }
        let kind_code = match kind {
            GroupedGemmKind::Plain => 0u32,
            GroupedGemmKind::GateUpFused => 1u32,
        };
        let ret = unsafe {
            mimo26f_grouped_gemm(
                stream.as_raw(),
                input.ptr() as *const f32,
                weight.ptr() as *const u8,
                scale.ptr() as *const f32,
                out.ptr_mut() as *mut f32,
                rows,
                in_dim,
                out_dim,
                kind_code,
                sr,
                sc,
            )
        };
        check(ret, "mimo26f_grouped_gemm").map_err(Fp8Error::from)
    }
}

/// Declarations-only build: the device twin cannot run, and says so.
#[cfg(mimo26f_no_cuda)]
mod device_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// See the CUDA twin.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_gemm(
        _stream: &Stream,
        _input: &DeviceBuf,
        _weight: &DeviceBuf,
        _scale: &DeviceBuf,
        _out: &mut DeviceBuf,
        _rows: u32,
        _in_dim: u32,
        _out_dim: u32,
        _kind: GroupedGemmKind,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported("device grouped gemm requires a CUDA build"))
    }
}

#[cfg(not(mimo26f_no_cuda))]
pub use device::grouped_gemm as grouped_gemm_device;
#[cfg(mimo26f_no_cuda)]
pub use device_stub::grouped_gemm as grouped_gemm_device;

// ---------------------------------------------------------------------------
// The block-scaled w8a8 GEMM (`mma.sync`) and its host fold
// ---------------------------------------------------------------------------
//
// The GEMM-family selection pinned the target implementation and the two entry symbols;
// this section is the `mma` arm's Rust half: the parameter contract, the device wrapper, and a
// transcription of the kernel's scaling loop that the CPU-only gate judges
// (`G-P6-1.5` (3)). The compiled kernel is `cuda/mimo26f_w8a8_gemm.cu`; the engine's
// `tests/p6w1_gemm.rs` runs the SASS leg against that file.
//
// The arithmetic contract (I-5/I-7):
//
//   out[r, o] = sum_kb ( sum_{c in block kb} e4m3(a[r, c]) * e4m3(b[o, c]) )
//                     * (a_scale[r, kb] * b_scale[o >> 7, kb])
//
// with one 128-K block per scale slot, a f32 `part` per block (the `mma.sync`
// accumulator), and one scale product folded in at the block end.

/// The device kernel symbol pinned for the GEMM family. `cuobjdump -sass` filters on this literal, so an
/// `extern "C"` kernel that keeps its name is the difference between a real SASS leg and
/// a grep over a mangled name.
pub const W8A8_GEMM_KERNEL_SYMBOL: &str = "mimo26f_w8a8_gemm_kernel";

/// The host entry symbol pinned for the GEMM family.
pub const W8A8_GEMM_HOST_SYMBOL: &str = "mimo26f_w8a8_gemm";

/// The one PTX instruction the kernel issues.
pub const W8A8_GEMM_PTX: &str = "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32";

/// K consumed by one `mma.sync` (`k32`).
pub const W8A8_GEMM_MMA_K: u32 = 32;

/// Four `mma.sync` per 128-K scale block: `128 / 32`.
pub const W8A8_GEMM_MMAS_PER_BLOCK: u32 = FP8_BLOCK / W8A8_GEMM_MMA_K;

/// The parameter contract of the block-scaled entry.
///
/// Four refusals, each named: `rows == 0`, `out_dim == 0`, `in_dim` not a multiple of the
/// 128-K block, and a weight scale grid that is not exactly
/// `(ceil(out_dim/128), ceil(in_dim/128))`. The grid travels as explicit dimensions
/// because a flattened scale buffer cannot carry its own shape; `scale_shape` remains the
/// single source of truth, so a caller cannot pass a grid this crate would not have
/// produced. The tail slot is part of the contract: `out_dim = 576` needs a 5-row grid
/// (slot 4 covers the 64-row tail), and a 4-row grid is refused rather than silently
/// dropping the tail (I-7).
pub fn validate_w8a8_gemm_shapes(
    rows: u32,
    in_dim: u32,
    out_dim: u32,
    weight_scale_rows: u32,
    weight_scale_cols: u32,
) -> Fp8Result<()> {
    if rows == 0 {
        return Err(Fp8Error::InvalidArgument("w8a8 gemm needs at least one row"));
    }
    if out_dim == 0 {
        return Err(Fp8Error::InvalidArgument("w8a8 gemm needs a non-zero out_dim"));
    }
    if in_dim == 0 || !in_dim.is_multiple_of(FP8_BLOCK) {
        return Err(Fp8Error::Unsupported(
            "in_dim must be a multiple of 128 for the block-scaled w8a8 path",
        ));
    }
    if validate_block_shapes(out_dim, in_dim, weight_scale_rows, weight_scale_cols).is_err() {
        return Err(Fp8Error::InvalidArgument(
            "weight scale grid is not (ceil(out_dim/128), ceil(in_dim/128)): the block-scaled \
             GEMM reads one f32 per 128x128 weight block, and the N tail keeps the slot of \
             (out_dim - 1) >> 7 rather than a slot of its own",
        ));
    }
    let (want_rows, want_cols) = scale_shape(out_dim, in_dim);
    debug_assert_eq!((weight_scale_rows, weight_scale_cols), (want_rows, want_cols));
    Ok(())
}

/// A step-by-step transcription of the block-scaled GEMM's scaling loop, for the CPU-only
/// gate (`G-P6-1.5` (3): "one dequantisation per 128-K block == the element-wise math").
///
/// Read [`gemm`] next to `cuda/mimo26f_w8a8_gemm.cu`: every expression names the instruction
/// it stands in for -- an f32 `part` per 128-K block (the `mma.sync` accumulator), one
/// `s_a * s_w` product at the block end, an f32 fold into `acc`, and the weight scale slot
/// `o >> 7` with the tail keeping that slot. The compiled kernel remains the object a
/// lease compares; what runs here is its arithmetic order.
///
/// [`FoldForm`] is the gate's negative: `DropBlock(kb)` folds that block's `part` without
/// its scale, which is exactly "one 128-K block's scale was forgotten" (review MF10). The
/// compiled kernel has no such switch, and `All` is the only form it issues.
pub mod block_scale_form {
    use super::*;
    use crate::mimo26f::dequant::e4m3_to_f32;

    /// Which 128-K blocks carry their `a_scale * b_scale` factor.
    ///
    /// `All` is the contract. `DropBlock(kb)` exists so the gate's negative is
    /// *constructed*: it is host test support, never a production path, and it has no
    /// effect for `kb >= blocks` (nothing to drop).
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum FoldForm {
        /// Every block is scaled once, at the block end.
        All,
        /// Every block is scaled once except `kb`, whose `part` is folded unscaled.
        DropBlock(usize),
    }

    /// The form the kernel issues.
    pub const CANONICAL: FoldForm = FoldForm::All;

    /// The transcription, with the shape checks of [`super::validate_w8a8_gemm_shapes`]
    /// plus buffer-length checks. `out` is f32 `[rows, out_dim]` row-major.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        q_a: &[u8],
        a_scale: &[f32],
        q_b: &[u8],
        b_scale: &[f32],
        rows: u32,
        in_dim: u32,
        out_dim: u32,
        form: FoldForm,
    ) -> Fp8Result<Vec<f32>> {
        let (scale_rows, scale_cols) = scale_shape(out_dim, in_dim);
        super::validate_w8a8_gemm_shapes(rows, in_dim, out_dim, scale_rows, scale_cols)?;
        let blocks = (in_dim / FP8_BLOCK) as usize;
        let rws = rows as usize;
        let outs = out_dim as usize;
        let cols = in_dim as usize;
        if q_a.len() < rws * cols {
            return Err(Fp8Error::InvalidArgument("w8a8 activation shorter than [rows, in_dim]"));
        }
        if q_b.len() < outs * cols {
            return Err(Fp8Error::InvalidArgument("w8a8 weight shorter than [out_dim, in_dim]"));
        }
        if a_scale.len() < rws * blocks {
            return Err(Fp8Error::InvalidArgument(
                "w8a8 activation scale shorter than [rows, in_dim/128]",
            ));
        }
        if b_scale.len() < scale_rows as usize * scale_cols as usize {
            return Err(Fp8Error::InvalidArgument(
                "w8a8 weight scale shorter than the (ceil(out/128), ceil(in/128)) grid",
            ));
        }
        let a: Vec<f32> = q_a[..rws * cols].iter().map(|&b| e4m3_to_f32(b)).collect();
        let b: Vec<f32> = q_b[..outs * cols].iter().map(|&q| e4m3_to_f32(q)).collect();
        let mut out = vec![0.0f32; rws * outs];
        for r in 0..rws {
            let a_row = &a[r * cols..(r + 1) * cols];
            let a_scales = &a_scale[r * blocks..(r + 1) * blocks];
            for o in 0..outs {
                let b_row = &b[o * cols..(o + 1) * cols];
                let w_scales =
                    &b_scale[(o >> 7) * blocks..((o >> 7) + 1) * blocks];
                let mut acc = 0.0f32;
                for kb in 0..blocks {
                    let mut part = 0.0f32;
                    for c in kb * FP8_BLOCK as usize..(kb + 1) * FP8_BLOCK as usize {
                        part += a_row[c] * b_row[c];
                    }
                    // The block end: one re-dequantisation, then the fold. `DropBlock` is
                    // the gate's missing multiply, not a kernel form.
                    let scaled = match form {
                        FoldForm::DropBlock(drop) if drop == kb => part,
                        _ => part * (a_scales[kb] * w_scales[kb]),
                    };
                    acc += scaled;
                }
                out[r * outs + o] = acc;
            }
        }
        Ok(out)
    }

    /// [`gemm`] under the kernel's form.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_canonical(
        q_a: &[u8],
        a_scale: &[f32],
        q_b: &[u8],
        b_scale: &[f32],
        rows: u32,
        in_dim: u32,
        out_dim: u32,
    ) -> Fp8Result<Vec<f32>> {
        gemm(q_a, a_scale, q_b, b_scale, rows, in_dim, out_dim, CANONICAL)
    }
}

/// The block-scaled entry's device twin.
///
/// `activation_q` is e4m3 `[rows, in_dim]`, `activation_scale` f32 `[rows, in_dim/128]`,
/// `weight_q` e4m3 `[out_dim, in_dim]` (the resident checkerboard layout), `weight_scale`
/// the f32 `(ceil(out_dim/128), ceil(in_dim/128))` grid, and `out` f32
/// `[rows, out_dim]`. The scale grid travels as explicit dimensions so the exact-shape
/// check of [`validate_w8a8_gemm_shapes`] can run; the device entry itself only needs the
/// column counts, which it re-checks.
#[cfg(not(mimo26f_no_cuda))]
mod w8a8_device {
    use super::*;
    use crate::error::check;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn mimo26f_w8a8_gemm(
            stream: *mut core::ffi::c_void,
            a: *const u8,
            a_scale: *const f32,
            b: *const u8,
            b_scale: *const f32,
            out: *mut f32,
            rows: u32,
            in_dim: u32,
            out_dim: u32,
            a_scale_cols: u32,
            b_scale_cols: u32,
        ) -> i32;
    }

    /// See the module note above.
    #[allow(clippy::too_many_arguments)]
    pub fn w8a8_gemm(
        stream: &Stream,
        activation_q: &DeviceBuf,
        activation_scale: &DeviceBuf,
        weight_q: &DeviceBuf,
        weight_scale: &DeviceBuf,
        out: &mut DeviceBuf,
        rows: u32,
        in_dim: u32,
        out_dim: u32,
        weight_scale_rows: u32,
        weight_scale_cols: u32,
    ) -> Fp8Result<()> {
        super::validate_w8a8_gemm_shapes(rows, in_dim, out_dim, weight_scale_rows, weight_scale_cols)?;
        let groups = (in_dim / FP8_BLOCK) as usize;
        let rws = rows as usize;
        let outs = out_dim as usize;
        let cols = in_dim as usize;
        if activation_q.bytes() < rws * cols {
            return Err(Fp8Error::InvalidArgument(
                "w8a8 gemm activation buffer is smaller than [rows, in_dim] e4m3",
            ));
        }
        if activation_scale.bytes() < rws * groups * 4 {
            return Err(Fp8Error::InvalidArgument(
                "w8a8 gemm activation scale buffer is smaller than [rows, in_dim/128] f32",
            ));
        }
        if weight_q.bytes() < outs * cols {
            return Err(Fp8Error::InvalidArgument(
                "w8a8 gemm weight buffer is smaller than [out_dim, in_dim] e4m3",
            ));
        }
        if weight_scale.bytes() < weight_scale_rows as usize * weight_scale_cols as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "w8a8 gemm weight scale buffer is smaller than its declared grid",
            ));
        }
        if out.bytes() < rws * outs * 4 {
            return Err(Fp8Error::InvalidArgument(
                "w8a8 gemm output buffer is smaller than [rows, out_dim] f32",
            ));
        }
        let ret = unsafe {
            mimo26f_w8a8_gemm(
                stream.as_raw(),
                activation_q.ptr() as *const u8,
                activation_scale.ptr() as *const f32,
                weight_q.ptr() as *const u8,
                weight_scale.ptr() as *const f32,
                out.ptr_mut() as *mut f32,
                rows,
                in_dim,
                out_dim,
                groups as u32,
                weight_scale_cols,
            )
        };
        check(ret, W8A8_GEMM_HOST_SYMBOL).map_err(Fp8Error::from)
    }
}

/// Declarations-only build: the tensor-core entry cannot run, and says so by name.
///
/// The shape contract is checked **first**, in both builds, so a caller that gets a
/// parameter wrong hears about the parameter rather than about the build. A valid call
/// refuses with a named `Unsupported`, never with a zero tensor: `IG_MIMO26F_W8A8_GEMM=mma`
/// requested a kernel that this build does not contain (spec `G-P6-1.9` (3), invariant
/// I-4).
#[cfg(mimo26f_no_cuda)]
mod w8a8_device_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// See the CUDA twin.
    #[allow(clippy::too_many_arguments)]
    pub fn w8a8_gemm(
        _stream: &Stream,
        _activation_q: &DeviceBuf,
        _activation_scale: &DeviceBuf,
        _weight_q: &DeviceBuf,
        _weight_scale: &DeviceBuf,
        _out: &mut DeviceBuf,
        rows: u32,
        in_dim: u32,
        out_dim: u32,
        weight_scale_rows: u32,
        weight_scale_cols: u32,
    ) -> Fp8Result<()> {
        super::validate_w8a8_gemm_shapes(rows, in_dim, out_dim, weight_scale_rows, weight_scale_cols)?;
        Err(Fp8Error::Unsupported(
            "device block-scaled w8a8 gemm requires a CUDA build: this is the declarations-only \
             (mimo26f_no_cuda) build, so the mma.sync entry is unavailable and the arm refuses \
             rather than returning a zero tensor",
        ))
    }
}

#[cfg(not(mimo26f_no_cuda))]
pub use w8a8_device::w8a8_gemm as w8a8_gemm_device;
#[cfg(mimo26f_no_cuda)]
pub use w8a8_device_stub::w8a8_gemm as w8a8_gemm_device;

#[cfg(not(mimo26f_no_cuda))]
mod w8a8_grouped_device {
    use super::*;
    use crate::error::check;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn mimo26f_w8a8_grouped_gemm(
            stream: *mut core::ffi::c_void,
            a: *const u8,
            a_scale: *const f32,
            groups: *const W8a8GroupRaw,
            n_groups: u32,
            out: *mut f32,
            in_dim: u32,
            out_dim: u32,
            a_scale_cols: u32,
            b_scale_cols: u32,
        ) -> i32;
    }

    /// Grouped twin of w8a8_gemm: 1..=8 expert groups in one launch.
    ///
    /// activation_q/activation_scale are the shared [rows, in_dim] / [rows, in_dim/128]
    /// buffers; each group names its slice by row offset. out is the shared
    /// [rows, out_dim] buffer. The per-group weight/scale buffers are checked against
    /// the same shape contract as the single entry.
    #[allow(clippy::too_many_arguments)]
    pub fn w8a8_grouped_gemm(
        stream: &Stream,
        activation_q: &DeviceBuf,
        activation_scale: &DeviceBuf,
        groups: &[W8a8Group<'_>],
        out: &mut DeviceBuf,
        in_dim: u32,
        out_dim: u32,
        weight_scale_rows: u32,
        weight_scale_cols: u32,
    ) -> Fp8Result<()> {
        super::validate_w8a8_gemm_shapes(1, in_dim, out_dim, weight_scale_rows, weight_scale_cols)?;
        let activation_rows = u32::try_from(activation_q.bytes() / in_dim as usize)
            .map_err(|_| Fp8Error::InvalidArgument("activation rows exceed u32"))?;
        let output_rows = u32::try_from(out.bytes() / out_dim as usize)
            .map_err(|_| Fp8Error::InvalidArgument("output rows exceed u32"))?;
        let layout: Vec<(u32, u32, u32)> = groups
            .iter()
            .map(|g| (g.rows, g.in_row_off, g.out_row_off))
            .collect();
        super::validate_w8a8_group_layout(&layout, activation_rows, output_rows)?;
        let scale_cols = in_dim / FP8_BLOCK;
        let max_in_end = layout
            .iter()
            .map(|(rows, in_off, _)| in_off.saturating_add(*rows))
            .max()
            .unwrap_or(0);
        let max_out_end = layout
            .iter()
            .map(|(rows, _, out_off)| out_off.saturating_add(*rows))
            .max()
            .unwrap_or(0);
        if activation_scale.bytes() < max_in_end as usize * scale_cols as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "grouped w8a8 gemm activation scale buffer is smaller than the group rows",
            ));
        }
        if out.bytes() < max_out_end as usize * out_dim as usize * 4 {
            return Err(Fp8Error::InvalidArgument(
                "grouped w8a8 gemm output buffer is smaller than the group rows",
            ));
        }
        let mut raw: Vec<W8a8GroupRaw> = Vec::with_capacity(groups.len());
        for group in groups {
            if group.weight.bytes() < out_dim as usize * in_dim as usize {
                return Err(Fp8Error::InvalidArgument(
                    "grouped w8a8 gemm group weight is smaller than [out_dim, in_dim]",
                ));
            }
            if group.scale.bytes()
                < weight_scale_rows as usize * weight_scale_cols as usize * 4
            {
                return Err(Fp8Error::InvalidArgument(
                    "grouped w8a8 gemm group weight scale is smaller than its grid",
                ));
            }
            raw.push(W8a8GroupRaw {
                weight: group.weight.ptr() as *const u8,
                scale: group.scale.ptr() as *const f32,
                rows: group.rows,
                in_row_off: group.in_row_off,
                out_row_off: group.out_row_off,
            });
        }
        let ret = unsafe {
            mimo26f_w8a8_grouped_gemm(
                stream.as_raw(),
                activation_q.ptr() as *const u8,
                activation_scale.ptr() as *const f32,
                raw.as_ptr(),
                raw.len() as u32,
                out.ptr_mut() as *mut f32,
                in_dim,
                out_dim,
                scale_cols,
                weight_scale_cols,
            )
        };
        check(ret, "mimo26f_w8a8_grouped_gemm").map_err(Fp8Error::from)
    }
}

#[cfg(mimo26f_no_cuda)]
mod w8a8_grouped_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// See the CUDA twin. The layout contract is checked first.
    #[allow(clippy::too_many_arguments)]
    pub fn w8a8_grouped_gemm(
        _stream: &Stream,
        activation_q: &DeviceBuf,
        _activation_scale: &DeviceBuf,
        groups: &[W8a8Group<'_>],
        out: &mut DeviceBuf,
        in_dim: u32,
        out_dim: u32,
        weight_scale_rows: u32,
        weight_scale_cols: u32,
    ) -> Fp8Result<()> {
        super::validate_w8a8_gemm_shapes(1, in_dim, out_dim, weight_scale_rows, weight_scale_cols)?;
        let activation_rows = u32::try_from(activation_q.bytes() / in_dim as usize)
            .map_err(|_| Fp8Error::InvalidArgument("activation rows exceed u32"))?;
        let output_rows = u32::try_from(out.bytes() / out_dim as usize)
            .map_err(|_| Fp8Error::InvalidArgument("output rows exceed u32"))?;
        let layout: Vec<(u32, u32, u32)> = groups
            .iter()
            .map(|g| (g.rows, g.in_row_off, g.out_row_off))
            .collect();
        super::validate_w8a8_group_layout(&layout, activation_rows, output_rows)?;
        Err(Fp8Error::Unsupported(
            "grouped w8a8 gemm requires a CUDA build: this is the declarations-only \
             (mimo26f_no_cuda) build, so the grouped mma.sync entry is unavailable",
        ))
    }
}

#[cfg(not(mimo26f_no_cuda))]
pub use w8a8_grouped_device::w8a8_grouped_gemm as w8a8_grouped_gemm_device;
#[cfg(mimo26f_no_cuda)]
pub use w8a8_grouped_stub::w8a8_grouped_gemm as w8a8_grouped_gemm_device;


/// One expert group of the grouped `mma` entry: its weight/scale and its row offsets.
///
/// The grouped entry is the M7 EP8 batch path: one launch serves every routed cell of
/// a card/round instead of one launch per cell. Each group owns one expert's weight
/// ([out_dim, in_dim] e4m3) and scale grid; in_row_off/out_row_off place its rows in the
/// shared activation and output buffers.
pub struct W8a8Group<'a> {
    pub weight: &'a DeviceBuf,
    pub scale: &'a DeviceBuf,
    pub rows: u32,
    pub in_row_off: u32,
    pub out_row_off: u32,
}

#[cfg(not(mimo26f_no_cuda))]
#[repr(C)]
#[derive(Clone, Copy)]
struct W8a8GroupRaw {
    weight: *const u8,
    scale: *const f32,
    rows: u32,
    in_row_off: u32,
    out_row_off: u32,
}

/// The pure layout contract of the grouped entry: 1..=8 groups, non-zero rows, and
/// every group's input/output rows inside the shared buffers. Separate from the FFI so
/// the CPU-only build and the tests can refuse a bad group table by name.
fn validate_w8a8_group_layout(
    groups: &[(u32, u32, u32)],
    activation_rows: u32,
    output_rows: u32,
) -> Fp8Result<()> {
    if groups.is_empty() {
        return Err(Fp8Error::InvalidArgument(
            "grouped w8a8 gemm needs at least one group",
        ));
    }
    if groups.len() > 8 {
        return Err(Fp8Error::InvalidArgument(
            "grouped w8a8 gemm supports at most 8 groups",
        ));
    }
    for (rows, in_row_off, out_row_off) in groups {
        if *rows == 0 {
            return Err(Fp8Error::InvalidArgument(
                "grouped w8a8 gemm group has zero rows",
            ));
        }
        let in_end = in_row_off
            .checked_add(*rows)
            .ok_or(Fp8Error::InvalidArgument(
                "grouped w8a8 gemm group input rows overflow",
            ))?;
        if in_end > activation_rows {
            return Err(Fp8Error::InvalidArgument(
                "grouped w8a8 gemm group input rows exceed the activation buffer",
            ));
        }
        let out_end = out_row_off
            .checked_add(*rows)
            .ok_or(Fp8Error::InvalidArgument(
                "grouped w8a8 gemm group output rows overflow",
            ))?;
        if out_end > output_rows {
            return Err(Fp8Error::InvalidArgument(
                "grouped w8a8 gemm group output rows exceed the output buffer",
            ));
        }
    }
    Ok(())
}


#[cfg(test)]
mod grouped_w8a8_tests {
    use super::*;

    #[test]
    fn grouped_layout_refuses_empty_too_many_zero_and_out_of_range() {
        let err = validate_w8a8_group_layout(&[], 8, 8).unwrap_err();
        assert!(err.to_string().contains("at least one"), "{err}");
        let err = validate_w8a8_group_layout(&vec![(1, 0, 0); 9], 8, 8).unwrap_err();
        assert!(err.to_string().contains("at most 8"), "{err}");
        let err = validate_w8a8_group_layout(&[(0, 0, 0)], 8, 8).unwrap_err();
        assert!(err.to_string().contains("zero rows"), "{err}");
        let err = validate_w8a8_group_layout(&[(1, 8, 0)], 8, 8).unwrap_err();
        assert!(err.to_string().contains("activation"), "{err}");
        let err = validate_w8a8_group_layout(&[(1, 0, 8)], 8, 8).unwrap_err();
        assert!(err.to_string().contains("output"), "{err}");
        let ok: Vec<(u32, u32, u32)> = (0..8).map(|i| (1, i, i)).collect();
        validate_w8a8_group_layout(&ok, 8, 8).expect("eight one-row groups fit");
    }
}
