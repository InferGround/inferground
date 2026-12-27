//! The interpolated position embedding, computed on the host.
//!
//! Reference (vLLM 5790aa81, `vllm/models/hy_v4/nvidia/vision.py:154-178`): the F32 table
//! `weight[1:]` ([16384, 1536], the checkpoint's BF16 values) viewed as a 128 x 128 grid, then
//! `F.interpolate(mode="bilinear", align_corners=False, scale_factor=((h + 0.1) / 128,
//! (w + 0.1) / 128))` to h x w, then `.to(BF16)`. With a scale factor given (and
//! `recompute_scale_factor` unset) output index i maps to source `max(r * (i + 0.5) - 0.5, 0)`
//! with `r = float(1 / s)`, not 128 / h.
//!
//! Three cases, each matching the CPU oracle's grids bit for bit (tests/posemb.rs):
//! - 128 x 128: the table itself (torch copies when the whole size is unchanged, on the CPU and
//!   on CUDA alike);
//! - exactly one side 128 (an image side of 2048 pixels): the CUDA kernel's rule, which only
//!   copies when both sides are unchanged and otherwise interpolates both axes with `r`
//!   (`upsample_bilinear2d_out_cuda_template` on PyTorch main, as the oracle reads it;
//!   `native/p6/vit_oracle.py` `bilinear_reference`): `(1 - ly) * ((1 - lx) * t00 + lx * t01) +
//!   ly * ((1 - lx) * t10 + lx * t11)`, each operation rounded to F32. Not checked against a GPU
//!   yet (lease L1, arm R);
//! - otherwise: torch's CPU kernel as the oracle ran it (torch 2.14, AVX512), the corner weights
//!   `w_yx = h_y * w_x` rounded to F32 and summed as `fma(w00, t00, fma(w01, t01, fma(w11, t11,
//!   w10 * t10)))`; that order was found by matching the oracle's arrays and is what those
//!   arrays hold, not a reading of the reference's GPU kernel.
//!
//! Source indices: `src = max(r * (i + 0.5) - 0.5, 0)` (one fused multiply-add in the torch CPU
//! case, see [`axis`]), `i0 = min(floor(src), 127)`, `i1 = i0 + 1` unless `i0` is the last row,
//! `lambda1 = clamp(src - i0, 0, 1)`, `lambda0 = 1 - lambda1`, all in F32.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::config::{HIDDEN, POS_EDGE};
use crate::layout::f32_to_bf16;

/// One axis of the interpolation: source rows and weights per output index.
#[derive(Debug, Clone, PartialEq)]
pub struct Axis {
    pub i0: Vec<usize>,
    pub i1: Vec<usize>,
    pub l0: Vec<f32>,
    pub l1: Vec<f32>,
}

/// The source indices and weights of an axis of `n` outputs over `POS_EDGE` inputs. `fused`:
/// the source index as one fused multiply-add, `fma(r, i + 0.5, -0.5)` (torch's CPU kernel as
/// built, which the oracle's upsampled grids 10 x 1638 and 1638 x 10 tell apart from two
/// roundings); otherwise `r * (i + 0.5)` then `- 0.5`, each rounded (the oracle's written-out
/// CUDA rule).
pub fn axis(n: usize, fused: bool) -> Axis {
    let s = (n as f64 + 0.1) / POS_EDGE as f64;
    let r = (1.0 / s) as f32;
    let mut a = Axis { i0: Vec::with_capacity(n), i1: Vec::with_capacity(n), l0: Vec::new(), l1: Vec::new() };
    for i in 0..n {
        let x = i as f32 + 0.5;
        let src = if fused { r.mul_add(x, -0.5) } else { r * x - 0.5 }.max(0.0);
        let i0 = (src.floor() as usize).min(POS_EDGE - 1);
        let l1 = (src - i0 as f32).clamp(0.0, 1.0);
        a.i0.push(i0);
        a.i1.push(if i0 < POS_EDGE - 1 { i0 + 1 } else { i0 });
        a.l1.push(l1);
        a.l0.push(1.0 - l1);
    }
    a
}

/// Which rule a grid follows (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    Copy,
    CudaBothAxes,
    TorchCpu,
}

pub fn rule(gh: usize, gw: usize) -> Rule {
    match (gh == POS_EDGE, gw == POS_EDGE) {
        (true, true) => Rule::Copy,
        (true, false) | (false, true) => Rule::CudaBothAxes,
        (false, false) => Rule::TorchCpu,
    }
}

/// The F32 position embedding [gh * gw, 1536] from `rows`, the table without its first row
/// ([16384, 1536] F32).
pub fn interpolate_f32(rows: &[f32], gh: usize, gw: usize) -> Vec<f32> {
    assert!(rows.len() == POS_EDGE * POS_EDGE * HIDDEN && gh > 0 && gw > 0);
    let mut out = vec![0f32; gh * gw * HIDDEN];
    let row = |y: usize, x: usize| &rows[(y * POS_EDGE + x) * HIDDEN..(y * POS_EDGE + x + 1) * HIDDEN];
    let r = rule(gh, gw);
    if r == Rule::Copy {
        out.copy_from_slice(rows);
        return out;
    }
    let fused = r == Rule::TorchCpu;
    let (ya, xa) = (axis(gh, fused), axis(gw, fused));
    for oy in 0..gh {
        for ox in 0..gw {
            let o = &mut out[(oy * gw + ox) * HIDDEN..(oy * gw + ox + 1) * HIDDEN];
            let (t00, t01) = (row(ya.i0[oy], xa.i0[ox]), row(ya.i0[oy], xa.i1[ox]));
            let (t10, t11) = (row(ya.i1[oy], xa.i0[ox]), row(ya.i1[oy], xa.i1[ox]));
            let (h0, h1, w0, w1) = (ya.l0[oy], ya.l1[oy], xa.l0[ox], xa.l1[ox]);
            match r {
                Rule::CudaBothAxes => {
                    for c in 0..HIDDEN {
                        let top = w0 * t00[c] + w1 * t01[c];
                        let bot = w0 * t10[c] + w1 * t11[c];
                        o[c] = h0 * top + h1 * bot;
                    }
                }
                _ => {
                    let (w00, w01, w10, w11) = (h0 * w0, h0 * w1, h1 * w0, h1 * w1);
                    for c in 0..HIDDEN {
                        let acc = w10 * t10[c];
                        let acc = w11.mul_add(t11[c], acc);
                        let acc = w01.mul_add(t01[c], acc);
                        o[c] = w00.mul_add(t00[c], acc);
                    }
                }
            }
        }
    }
    out
}

/// The BF16 position embedding (the F32 values rounded to nearest even), as the bits.
pub fn interpolate_bf16(rows: &[f32], gh: usize, gw: usize) -> Vec<u16> {
    interpolate_f32(rows, gh, gw).into_iter().map(f32_to_bf16).collect()
}

/// BF16 grids by (gh, gw).
type GridCache = Mutex<HashMap<(usize, usize), Arc<Vec<u16>>>>;

/// The table in F32 and the BF16 grids computed from it, cached by (gh, gw).
pub struct PosTable {
    rows: Vec<f32>,
    cache: GridCache,
    capacity: usize,
}

impl PosTable {
    /// `table`: the checkpoint's `vit.embeddings.position_embedding.weight` [16385, 1536] BF16;
    /// the first row is skipped (vision.py:159). `capacity`: grids kept in the cache.
    pub fn new(table: &[u16], capacity: usize) -> Self {
        assert!(table.len() == (POS_EDGE * POS_EDGE + 1) * HIDDEN);
        let rows = table[HIDDEN..].iter().map(|&b| crate::layout::bf16_to_f32(b)).collect();
        Self { rows, cache: Mutex::new(HashMap::new()), capacity: capacity.max(1) }
    }

    /// The table without its first row, F32 [16384, 1536].
    pub fn rows(&self) -> &[f32] {
        &self.rows
    }

    /// The BF16 grid [gh * gw, 1536], computed once per (gh, gw) while it stays cached.
    pub fn grid_bf16(&self, gh: usize, gw: usize) -> Arc<Vec<u16>> {
        if let Some(hit) = self.cache.lock().unwrap_or_else(|e| e.into_inner()).get(&(gh, gw)) {
            return hit.clone();
        }
        let grid = Arc::new(interpolate_bf16(&self.rows, gh, gw));
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= self.capacity {
            cache.clear();
        }
        cache.insert((gh, gw), grid.clone());
        grid
    }
}
