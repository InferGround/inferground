//! Interleaved partial RoPE.
//!
//! The model rotates exactly 64 of each head's dimensions (`qk_rope_head_dim`,
//! `rope_theta = 1e7` for Hy4f) with **interleaved** (GPT-J style) pairs, and the two
//! consumers slice those 64 dims from *opposite ends* of the head:
//!
//! | consumer | split (from `transformers`, `modeling_glm_moe_dsa.py`) | rotated slice |
//! | -- | -- | -- |
//! | indexer | `split(q, [64, 64])` at `:226`, `split(k, [64, 64])` at `:229` | **first** 64 |
//! | MLA q | `split(q, [192, 64])` at `:396` | **last** 64 |
//! | MLA kv | `split(compressed_kv, [512, 64])` at `:399` | **last** 64 |
//!
//! Both orders produce perfectly legal shapes, so getting it wrong is silent: this
//! module therefore exposes one function per order instead of a `dim` parameter,
//! and the tests carry a control case that must go red if the halves are swapped.
//!
//! The indexer row is the head as the engine's loader serves it, not as Hy4f's checkpoint
//! stores it: the checkpoint keeps each indexer head as `[pass(64) | rot(64)]`, and the
//! loader moves the rot half to the front (hy4f-engine `weights::indexer_layout`, as SGLang's
//! loader does), so `IndexerRopeFirst` rotates the checkpoint's dims 64..128.
//!
//! The cos/sin table is produced on the **host** in f64 and narrowed to f32
//! exactly like the Phase 2 oracle twin (`np.cos(np.float64).astype(np.float32)`).
//! That is what lets the device kernel be judged bit for bit: with
//! `--use_fast_math` the device's `cosf`/`sinf` are approximations, so a table
//! computed on the device could never equal the twin. The kernel only performs
//! `x*cos + rot(x)*sin`, which is pure f32 arithmetic with no reduction order.

use super::{Fp8Error, Fp8Result};
use crate::host::{DeviceBuf, Stream};

/// The model's `qk_rope_head_dim`; the contract is a hard 64, not a parameter.
pub const ROPE_DIM: u32 = 64;
/// The model's `rope_theta` (Hy4f: `rope_parameters.rope_theta`; the engine's model contract
/// asserts the two agree).
pub const ROPE_THETA: f64 = 1.0e7;
/// Positions per cached table chunk. The full table for 1M positions would be
/// 1M x 64 x 2 x 4 B = 512 MB of f32, so it is never materialized whole.
pub const ROPE_CHUNK: u32 = 4096;

/// Which end of the head the 64 rotated dims sit at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RopeLayout {
    /// indexer: `[rot(64) | pass(...)]` -- `modeling_glm_moe_dsa.py:226-234`; on Hy4f, the layout
    /// the loader serves (each head's rot half moved to the front, see the module documentation).
    IndexerRopeFirst,
    /// MLA q/kv: `[pass(...) | rot(64)]` -- `modeling_glm_moe_dsa.py:396-411`.
    MlaRopeLast,
}

/// The interleaved partial-RoPE table.
#[derive(Debug, Clone)]
pub struct RopeTable {
    dim: u32,
    theta: f64,
    /// `theta^(-2i/dim)` for `i in 0..dim/2`, in the **upstream order**: the exponent,
    /// the power and the reciprocal are all f32, because that is what the reference does
    /// (`tf:103` `1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))`,
    /// then a f32 matmul against the positions, `tf:109-117`). Measured 2026-09-24
    /// (U-W3-1): a f64 table differs from this one by up to 2.45e-2 in `cos` at position
    /// 999999 -- the f32 angle `p * inv_freq` cannot hold the fractional part there --
    /// which moved indexer scores far beyond D5 and could flip a decidable top-k
    /// selection. Aligning to the reference removes the deviation by construction.
    inv_freq: Vec<f32>,
}

impl RopeTable {
    /// Build a table for the model's rope contract.
    ///
    /// `dim` must equal [`ROPE_DIM`] and `theta` must equal [`ROPE_THETA`]: both are
    /// validated against the checkpoint config rather than defaulted, because a
    /// silent mismatch shifts every frequency and only shows up as a quality loss.
    pub fn new(dim: u32, theta: f64) -> Fp8Result<Self> {
        if dim != ROPE_DIM {
            return Err(Fp8Error::InvalidArgument(
                "rope dim must be qk_rope_head_dim = 64",
            ));
        }
        if !dim.is_multiple_of(2) {
            return Err(Fp8Error::InvalidArgument("rope dim must be even"));
        }
        if theta != ROPE_THETA {
            return Err(Fp8Error::InvalidArgument(
                "rope theta must be rope_theta = 1e7",
            ));
        }
        let half = (dim / 2) as usize;
        let mut inv_freq = Vec::with_capacity(half);
        let base = theta as f32;
        for i in 0..half {
            let exponent = (2 * i) as f32 / dim as f32;
            inv_freq.push(1.0f32 / base.powf(exponent));
        }
        Ok(RopeTable {
            dim,
            theta,
            inv_freq,
        })
    }

    /// The model contract's table.
    pub fn model() -> Fp8Result<Self> {
        Self::new(ROPE_DIM, ROPE_THETA)
    }

    pub fn dim(&self) -> u32 {
        self.dim
    }

    pub fn theta(&self) -> f64 {
        self.theta
    }

    /// `cos`/`sin` for `positions`, each `[positions.len(), dim]`, interleaved so
    /// that consecutive dims share one frequency.
    ///
    /// The angle and the trigonometry are f32, the upstream order (`tf:109-120`); the
    /// table then goes to the kernel unchanged, so "same table in, same rotation out"
    /// (the EXACT property) still holds bit for bit. `oracle.rope_cos_sin` uses the same
    /// order, so the L1 twin comparison no longer carries a table-generation deviation.
    pub fn cos_sin(&self, positions: &[u32]) -> Fp8Result<(Vec<f32>, Vec<f32>)> {
        if positions.is_empty() {
            return Err(Fp8Error::InvalidArgument("no positions given"));
        }
        let dim = self.dim as usize;
        let half = dim / 2;
        let mut cos = vec![0.0f32; positions.len() * dim];
        let mut sin = vec![0.0f32; positions.len() * dim];
        for (r, &p) in positions.iter().enumerate() {
            for i in 0..half {
                let angle = p as f32 * self.inv_freq[i];
                let c = angle.cos();
                let s = angle.sin();
                // interleave: dims 2i and 2i+1 carry the same frequency
                cos[r * dim + 2 * i] = c;
                cos[r * dim + 2 * i + 1] = c;
                sin[r * dim + 2 * i] = s;
                sin[r * dim + 2 * i + 1] = s;
            }
        }
        Ok((cos, sin))
    }

    /// Number of chunks a position range touches.
    pub fn chunks_for(max_position: u32) -> u32 {
        max_position / ROPE_CHUNK + 1
    }
}

/// Rotate the interleaved pairs of one row set in place (host twin).
///
/// `x` is row-major `[rows, row_len]`; only the 64 dims selected by `layout` are
/// read and written, and every other dim is left bit-identical.
pub fn apply_rope_interleaved_host(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    rows: u32,
    row_len: u32,
    layout: RopeLayout,
) -> Fp8Result<()> {
    let dim = ROPE_DIM as usize;
    let rows = rows as usize;
    let row_len = row_len as usize;
    if row_len < dim {
        return Err(Fp8Error::InvalidArgument("row is shorter than the 64 rope dims"));
    }
    if x.len() < rows * row_len {
        return Err(Fp8Error::InvalidArgument("row data shorter than [rows, row_len]"));
    }
    if cos.len() < rows * dim || sin.len() < rows * dim {
        return Err(Fp8Error::InvalidArgument("cos/sin shorter than [rows, 64]"));
    }
    let offset = match layout {
        RopeLayout::IndexerRopeFirst => 0usize,
        RopeLayout::MlaRopeLast => row_len - dim,
    };
    for r in 0..rows {
        let base = r * row_len + offset;
        let cs = &cos[r * dim..(r + 1) * dim];
        let sn = &sin[r * dim..(r + 1) * dim];
        for i in (0..dim).step_by(2) {
            let x0 = x[base + i];
            let x1 = x[base + i + 1];
            let c = cs[i];
            let s = sn[i]; // interleaved: pair shares one frequency
            // (x0, x1) -> (x0*c - x1*s, x0*s + x1*c)
            x[base + i] = x0 * c - x1 * s;
            x[base + i + 1] = x0 * s + x1 * c;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Device entry point
// ---------------------------------------------------------------------------
//
// The launch lives in `cuda/hy4f_rope.cu` (kernel launches need `<<<>>>`, which
// only the CUDA front end parses). The host supplies cos/sin, so the kernel is
// pure f32 multiply-add and can be judged bit for bit against
// [`apply_rope_interleaved_host`].

#[cfg(not(hy4f_no_cuda))]
mod device {
    use super::*;
    use crate::error::check;

    extern "C" {
        fn hy4f_rope_interleaved_position(
            stream: *mut core::ffi::c_void,
            x: *mut f32,
            cos: *const f32,
            sin: *const f32,
            rows: u32,
            row_len: u32,
            rope_offset: u32,
            params: *const u32,
            positions: u32,
        ) -> i32;
        fn hy4f_rope_interleaved(
            stream: *mut core::ffi::c_void,
            x: *mut f32,
            cos: *const f32,
            sin: *const f32,
            rows: u32,
            row_len: u32,
            rope_offset: u32,
        ) -> i32;
    }

    /// Rotate using the same resident table row for each head at the live decode position.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_rope_interleaved_position(
        stream: &Stream,
        x: &mut DeviceBuf,
        cos: &DeviceBuf,
        sin: &DeviceBuf,
        rows: u32,
        row_len: u32,
        layout: RopeLayout,
        params: &DeviceBuf,
        positions: u32,
    ) -> Fp8Result<()> {
        if rows == 0 || rows > 64 || row_len < ROPE_DIM || !(1..=128).contains(&positions)
            || x.bytes() < rows as usize * row_len as usize * 4
            || cos.bytes() < (positions * ROPE_DIM * 4) as usize
            || sin.bytes() < (positions * ROPE_DIM * 4) as usize
            || params.bytes() != super::super::decode::DECODE_PARAM_BYTES
            || [x.device(), cos.device(), sin.device(), params.device()].into_iter()
                .any(|device| device != crate::host::current_device_index())
        {
            return Err(Fp8Error::InvalidArgument("invalid live-position RoPE geometry or owner"));
        }
        let offset = match layout {
            RopeLayout::IndexerRopeFirst => 0,
            RopeLayout::MlaRopeLast => row_len - ROPE_DIM,
        };
        let ret = unsafe {
            hy4f_rope_interleaved_position(
                stream.as_raw(), x.ptr_mut().cast(), cos.ptr().cast(), sin.ptr().cast(),
                rows, row_len, offset, params.ptr().cast(), positions,
            )
        };
        check(ret, "hy4f_rope_interleaved_position").map_err(Fp8Error::from)
    }

    /// Rotate `x` (row-major `[rows, row_len]`, f32) in place on `stream`.
    pub fn apply_rope_interleaved(
        stream: &Stream,
        x: &mut DeviceBuf,
        cos: &DeviceBuf,
        sin: &DeviceBuf,
        rows: u32,
        row_len: u32,
        layout: RopeLayout,
    ) -> Fp8Result<()> {
        let dim = ROPE_DIM as usize;
        if rows == 0 || (row_len as usize) < dim {
            return Err(Fp8Error::InvalidArgument("row shorter than the 64 rope dims"));
        }
        let offset = match layout {
            RopeLayout::IndexerRopeFirst => 0u32,
            RopeLayout::MlaRopeLast => row_len - ROPE_DIM,
        };
        if x.bytes() < rows as usize * row_len as usize * 4 {
            return Err(Fp8Error::InvalidArgument("row device buffer shorter than [rows, row_len]"));
        }
        let table_bytes = rows as usize * dim * 4;
        if cos.bytes() < table_bytes || sin.bytes() < table_bytes {
            return Err(Fp8Error::InvalidArgument("cos/sin device buffer shorter than [rows, 64]"));
        }
        let ret = unsafe {
            hy4f_rope_interleaved(
                stream.as_raw(),
                x.ptr_mut() as *mut f32,
                cos.ptr() as *const f32,
                sin.ptr() as *const f32,
                rows,
                row_len,
                offset,
            )
        };
        check(ret, "hy4f_rope_interleaved").map_err(Fp8Error::from)
    }
}

#[cfg(hy4f_no_cuda)]
mod device_stub {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    pub fn apply_rope_interleaved_position(
        _stream: &Stream, _x: &mut DeviceBuf, _cos: &DeviceBuf, _sin: &DeviceBuf,
        _rows: u32, _row_len: u32, _layout: RopeLayout, _params: &DeviceBuf, _positions: u32,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported("device RoPE requires CUDA"))
    }

    /// Declarations-only build: no device, so this fails loudly.
    pub fn apply_rope_interleaved(
        _stream: &Stream,
        _x: &mut DeviceBuf,
        _cos: &DeviceBuf,
        _sin: &DeviceBuf,
        _rows: u32,
        _row_len: u32,
        _layout: RopeLayout,
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device rope requires a CUDA build (this is declarations-only)",
        ))
    }
}

#[cfg(not(hy4f_no_cuda))]
pub use device::{apply_rope_interleaved, apply_rope_interleaved_position};
#[cfg(hy4f_no_cuda)]
pub use device_stub::{apply_rope_interleaved, apply_rope_interleaved_position};
