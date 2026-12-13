//! torchvision `resize(uint8 [C, H, W], interpolation=BICUBIC, antialias=True)` on the CPU, as the HF Qwen
//! processors run it (transformers 5.19 TorchvisionBackend; torchvision 0.29 `resize_image` keeps uint8 for
//! bicubic on the CPU, `_do_native_uint8_resize_on_cpu`), i.e. ATen `_upsample_bicubic2d_aa` on uint8
//! (pytorch 5c48869, aten/src/ATen/native/cpu/UpSampleKernel.cpp + UpSampleKernelAVXAntialias.h):
//! - same size: a copy;
//! - weights per axis in float64 (`_compute_indices_min_size_weights_aa`, Keys cubic a = -0.5, support 2 x
//!   max(1, scale)), normalised by their sum, then rescaled to int16 with the largest precision that keeps the
//!   largest weight below 2^15 (`_compute_index_ranges_int16_weights`);
//! - horizontal pass first (when the width changes), then vertical (when the height changes), each output byte
//!   `clamp((2^(p-1) + sum px * w16) >> p, 0, 255)` in int32 (the AVX kernels and the scalar fallback
//!   `basic_loop_separable_1d_*<uint8_t>` compute the same integers).
//! The float64 weight arithmetic is the only place a compiler could fuse multiply-adds; `FUSED` selects the
//! variant that matches torch (C-b gate `g8a_cb_qwen_resize.py`).
//! English-only code.

use super::RgbImage;

/// Whether the cubic filter polynomial is evaluated with fused multiply-adds (see the module note).
pub const FUSED: bool = false;

#[inline]
fn madd(a: f64, b: f64, c: f64, fused: bool) -> f64 {
    if fused { a.mul_add(b, c) } else { a * b + c }
}

/// `HelperInterpCubic::aa_filter<double, true>` (a = -0.5).
fn cubic(x: f64, fused: bool) -> f64 {
    let a = -0.5f64;
    let x = x.abs();
    if x < 1.0 {
        // ((A + 2) * x - (A + 3)) * x * x + 1
        let t = madd(a + 2.0, x, -(a + 3.0), fused);
        madd(t * x, x, 1.0, fused)
    } else if x < 2.0 {
        // ((A * x - 5 * A) * x + 8 * A) * x - 4 * A
        let t = madd(a, x, -(5.0 * a), fused);
        let t = madd(t, x, 8.0 * a, fused);
        madd(t, x, -(4.0 * a), fused)
    } else {
        0.0
    }
}

/// Per-output (xmin, xsize) and int16 weights ([out, ksize]) plus the precision, for one axis.
pub struct AxisWeights {
    pub xmin: Vec<usize>,
    pub xsize: Vec<usize>,
    pub ksize: usize,
    pub w: Vec<i32>,
    pub precision: u32,
}

pub fn axis_weights(input: usize, output: usize, fused: bool) -> AxisWeights {
    let scale = input as f64 / output as f64; // area_pixel_compute_scale<double>, no user scale
    let support = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
    let ksize = (support.ceil() as usize) * 2 + 1;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let mut xmin = Vec::with_capacity(output);
    let mut xsize = Vec::with_capacity(output);
    let mut wf = vec![0f64; output * ksize];
    let mut wt_max = 0f64;
    for i in 0..output {
        let center = scale * (i as f64 + 0.5);
        let lo = ((center - support + 0.5) as i64).max(0); // static_cast<int64_t> truncates
        let hi = ((center + support + 0.5) as i64).min(input as i64);
        let size = (hi - lo).clamp(0, ksize as i64) as usize;
        let row = &mut wf[i * ksize..(i + 1) * ksize];
        let mut total = 0f64;
        for j in 0..size {
            let w = cubic((((j as i64 + lo) as f64) - center + 0.5) * invscale, fused);
            row[j] = w;
            total += w;
        }
        let mut row_max = 0f64;
        if total != 0.0 {
            for v in row.iter_mut().take(size) {
                *v /= total;
                row_max = row_max.max(*v);
            }
        }
        wt_max = wt_max.max(row_max);
        xmin.push(lo as usize);
        xsize.push(size);
    }
    let mut precision = 0u32;
    while precision < 22 {
        let next = (0.5 + wt_max * (1u64 << (precision + 1)) as f64) as i32;
        if next >= 1 << 15 {
            break;
        }
        precision += 1;
    }
    let s = (1u64 << precision) as f64;
    let w = wf.iter().map(|&v| {
        let v = v * s;
        (if v < 0.0 { (-0.5 + v) as i32 } else { (0.5 + v) as i32 }) as i16 as i32
    }).collect();
    AxisWeights { xmin, xsize, ksize, w, precision }
}

#[inline]
fn round_clamp(acc: i32, p: u32) -> u8 {
    (acc >> p).clamp(0, 255) as u8
}

/// The resize, on an RGB image (HWC bytes; the integer results do not depend on the memory layout).
pub fn resize_bicubic_aa(img: &RgbImage, out_w: usize, out_h: usize) -> RgbImage {
    resize_bicubic_aa_with(img, out_w, out_h, FUSED)
}

pub fn resize_bicubic_aa_with(img: &RgbImage, out_w: usize, out_h: usize, fused: bool) -> RgbImage {
    let (w, h) = (img.width, img.height);
    if (w, h) == (out_w, out_h) {
        return img.clone();
    }
    let mut cur = img.clone();
    if out_w != w {
        let ax = axis_weights(w, out_w, fused);
        let mut out = vec![0u8; h * out_w * 3];
        let init = 1i32 << (ax.precision - 1);
        for y in 0..h {
            let src = &cur.data[y * w * 3..(y + 1) * w * 3];
            for x in 0..out_w {
                let k = &ax.w[x * ax.ksize..];
                for c in 0..3 {
                    let mut acc = init;
                    for j in 0..ax.xsize[x] {
                        acc += src[(ax.xmin[x] + j) * 3 + c] as i32 * k[j];
                    }
                    out[(y * out_w + x) * 3 + c] = round_clamp(acc, ax.precision);
                }
            }
        }
        cur = RgbImage { width: out_w, height: h, data: out };
    }
    if out_h != h {
        let ax = axis_weights(h, out_h, fused);
        let cw = cur.width;
        let mut out = vec![0u8; out_h * cw * 3];
        let init = 1i32 << (ax.precision - 1);
        for y in 0..out_h {
            let k = &ax.w[y * ax.ksize..];
            for i in 0..cw * 3 {
                let mut acc = init;
                for j in 0..ax.xsize[y] {
                    acc += cur.data[(ax.xmin[y] + j) * cw * 3 + i] as i32 * k[j];
                }
                out[y * cw * 3 + i] = round_clamp(acc, ax.precision);
            }
        }
        cur = RgbImage { width: cw, height: out_h, data: out };
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_are_normalised_and_fit_int16() {
        for (i, o) in [(100usize, 256usize), (256, 100), (4000, 33), (33, 4000), (7, 7)] {
            let ax = axis_weights(i, o, false);
            assert!(ax.precision >= 1 && ax.precision <= 22);
            for x in 0..o {
                let s: i32 = ax.w[x * ax.ksize..x * ax.ksize + ax.xsize[x]].iter().sum();
                let one = 1i32 << ax.precision;
                assert!((s - one).abs() <= ax.xsize[x] as i32, "{i}->{o} x={x} sum {s} vs {one}");
                assert!(ax.xmin[x] + ax.xsize[x] <= i);
            }
        }
    }

    #[test]
    fn flat_image_stays_flat_and_same_size_is_a_copy() {
        let img = RgbImage { width: 37, height: 23, data: vec![200; 37 * 23 * 3] };
        let r = resize_bicubic_aa(&img, 64, 50);
        assert!(r.data.iter().all(|&v| v == 200), "flat image changed");
        assert_eq!(resize_bicubic_aa(&img, 37, 23), img);
    }
}
