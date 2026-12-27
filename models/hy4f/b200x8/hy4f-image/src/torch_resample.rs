// SPDX-License-Identifier: Apache-2.0
//
// Copied from llm-multimodal (the `crates/multimodal` crate of https://github.com/smg-project/smg)
// at commit 2787f7cde21e0a2511f481994d731c98109020af, the revision vLLM 5790aa81 pins
// (rust/Cargo.toml `llm-multimodal`), Apache-2.0. Two upstream files:
// - crates/multimodal/src/vision/torch_resample.rs: `Axis`, `resize_rgb`, the scalar width
//   and height rows;
// - crates/multimodal/src/vision/transforms.rs: `round_half_to_even`, `PilResizeFilter`
//   (its Bicubic arm), `pil_cubic`, `pil_normalized_weights`, `FixedKernel::new` (its
//   `TorchUint8` arm) and the shape checks of `resize_bicubic_torch_aa_rgb`.
// Record: scripts/hy4f/COPIED-FROM.json (kind "derived", upstream smg).
//
// What changed against the upstream files:
// - upstream on x86-64 sends `resize_bicubic_torch_aa_rgb` through the banded Pillow-exact
//   passes of transforms.rs (`resize_pil_bytes` with `KernelQuantization::TorchUint8`, AVX2
//   and AVX-512 arms); off x86-64 through torch_resample.rs. Upstream documents both routes
//   as one per-sample definition, `clip8((half + sum(pixel * tap)) >> precision)` with the
//   width pass rounded to bytes first, "so the bytes are the same". This copy is the
//   torch_resample.rs route on every target, its scalar rows only: the AArch64 NEON rows, the
//   row banding over llm-multimodal's thread pool (`execution`; upstream: "the banding changes
//   nothing") and the Lanczos and Bilinear filters are left out;
// - the quantization is fixed to `TorchUint8` (the Pillow arm is not used here);
// - `resize_bicubic_torch_aa_rgb` returns the bytes (upstream: an `image::RgbImage`) and its
//   error is a `String`;
// - `resize_bicubic_torch_aa_rgb_streamed` and `resize_rgb_streamed` are hy4f's own (the front's
//   resident memory): the same passes without the whole-frame intermediate;
// - the tests are this crate's: the per-sample `i64` reference of transforms.rs
//   (`per_sample_reference_channels`, the oracle upstream's tests use) against the rows on the
//   upstream test sizes; the bytes against torchvision are checked by tests/golden.rs.

//! The torchvision `uint8` antialiased BICUBIC resample over interleaved RGB bytes: what
//! `torch.nn.functional.interpolate(mode="bicubic", antialias=True)` computes on a CPU
//! `uint8` tensor, which is where torchvision's `resize` sends a `uint8` image and so what
//! the reference `HYV4VLImageProcessor` (a torchvision-backed transformers processor) does
//! to the decoded bytes.
//!
//! Pillow's separable resample (width first, then height, each pass rounded back to bytes)
//! with one difference from Pillow's own current code: the normalized kernel is quantized to
//! 16-bit taps at the finest scale that keeps the largest weight below 2^15, not at a fixed
//! 22 bits. Each output sample is `clip8((half + Σ pixel · tap) >> precision)`; a tap is below
//! 2^15 in magnitude and a sum stays well inside an `i32`.

/// Python-compatible rounding (banker's rounding / round half to even).
/// Matches Python's `round()` where 0.5 rounds to the nearest even number
/// (`12.5 -> 12`, `13.5 -> 14`), unlike Rust's `f64::round()` which rounds
/// half away from zero.
#[inline]
pub fn round_half_to_even(x: f64) -> f64 {
    let rounded = x.round();
    // Check if we're exactly at a .5 case
    if (x - x.floor() - 0.5).abs() < 1e-9 {
        // Round to nearest even
        if rounded as i64 % 2 != 0 {
            return rounded - 1.0;
        }
    }
    rounded
}

const PIL_PRECISION_BITS: u32 = 32 - 8 - 2;
const PIL_BICUBIC_SUPPORT: f64 = 2.0;

#[derive(Clone, Copy)]
enum PilResizeFilter {
    Bicubic,
}

impl PilResizeFilter {
    fn support(self) -> f64 {
        match self {
            Self::Bicubic => PIL_BICUBIC_SUPPORT,
        }
    }

    fn weight(self, x: f64) -> f64 {
        match self {
            Self::Bicubic => pil_cubic(x),
        }
    }
}

#[inline]
fn pil_cubic(x: f64) -> f64 {
    // Keys cubic with a = -0.5 (Pillow's BICUBIC).
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Pillow `precompute_coeffs` for one axis: the normalized floating-point
/// kernel per output index with its source bounds `(start, count)`.
fn pil_normalized_weights(
    in_size: usize,
    out_size: usize,
    filter: PilResizeFilter,
) -> (Vec<(usize, usize)>, Vec<Vec<f64>>) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = if scale >= 1.0 { scale } else { 1.0 };
    let support = filter.support() * filterscale;
    let inv = 1.0 / filterscale;

    let mut bounds = Vec::with_capacity(out_size);
    let mut weights = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let mut xmin = (center - support + 0.5) as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        let xmin = xmin as usize;
        let xmax = (xmax as usize).saturating_sub(xmin);

        let mut w = vec![0.0_f64; xmax];
        let mut tot = 0.0;
        for (x, wx) in w.iter_mut().enumerate() {
            let v = filter.weight(((x + xmin) as f64 - center + 0.5) * inv);
            *wx = v;
            tot += v;
        }
        if tot != 0.0 {
            for wx in &mut w {
                *wx /= tot;
            }
        }
        bounds.push((xmin, xmax));
        weights.push(w);
    }
    (bounds, weights)
}

/// One axis of a separable resample in fixed point: per output index the
/// source bounds `(start, count)` and the integer taps, plus the shift that
/// undoes their scale.
struct FixedKernel {
    bounds: Vec<(usize, usize)>,
    taps: Vec<Vec<i32>>,
    precision: u32,
}

impl FixedKernel {
    /// The `KernelQuantization::TorchUint8` arm of upstream `FixedKernel::new`: PyTorch's
    /// `uint8` resampler, 16-bit taps at the finest scale that keeps the largest weight
    /// below 2^15.
    fn torch_uint8(in_size: usize, out_size: usize, filter: PilResizeFilter) -> Self {
        let (bounds, weights) = pil_normalized_weights(in_size, out_size, filter);
        let precision = {
            // PyTorch's `_compute_index_ranges_int16_weights`: the largest
            // weight is the (positive) centre tap of some output index.
            let max_weight = weights
                .iter()
                .flatten()
                .fold(0.0_f64, |max, &weight| max.max(weight));
            let mut precision = 0;
            while precision < PIL_PRECISION_BITS {
                let next = (0.5 + max_weight * f64::from(1_u32 << (precision + 1))) as i64;
                if next >= 1 << 15 {
                    break;
                }
                precision += 1;
            }
            precision
        };
        let coeff_scale = f64::from(1_u32 << precision);
        // Round half away from zero into fixed point (Pillow and PyTorch alike).
        let taps = weights
            .iter()
            .map(|w| {
                w.iter()
                    .map(|&c| {
                        if c < 0.0 {
                            (-0.5 + c * coeff_scale) as i32
                        } else {
                            (0.5 + c * coeff_scale) as i32
                        }
                    })
                    .collect()
            })
            .collect();
        Self {
            bounds,
            taps,
            precision,
        }
    }
}

/// One resample axis in the layout the passes read: per output index the
/// source start and tap count, the taps as `i16` at a fixed stride (a
/// multiple of four, zero-padded), and the shift that undoes their scale.
struct Axis {
    bounds: Vec<(usize, usize)>,
    stride: usize,
    taps: Vec<i16>,
    precision: u32,
}

impl Axis {
    fn new(in_size: usize, out_size: usize, filter: PilResizeFilter) -> Self {
        let kernel = FixedKernel::torch_uint8(in_size, out_size, filter);
        let stride = kernel
            .taps
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(0)
            .div_ceil(4)
            * 4;
        let mut taps = vec![0i16; out_size * stride];
        for (index, output_taps) in kernel.taps.iter().enumerate() {
            for (k, &tap) in output_taps.iter().enumerate() {
                // Below 2^15 in magnitude by the quantization's rule (the
                // finest scale that keeps the largest tap under it); a tap
                // outside `i16` would be a broken invariant, not a value to
                // clamp.
                debug_assert!(
                    i16::try_from(tap).is_ok(),
                    "torch uint8 tap {tap} exceeds i16"
                );
                taps[index * stride + k] = tap as i16;
            }
        }
        Self {
            bounds: kernel.bounds,
            stride,
            taps,
            precision: kernel.precision,
        }
    }

    #[inline]
    fn half(&self) -> i32 {
        1 << (self.precision - 1)
    }

    #[inline]
    fn clip8(&self, sum: i32) -> u8 {
        (sum >> self.precision).clamp(0, 255) as u8
    }
}

/// `data` (`in_w` x `in_h` interleaved RGB) resampled to `out_w` x `out_h`
/// with `filter`'s kernel in the torch `uint8` quantization: the width pass
/// first, then the height pass, each skipped on an axis that keeps its size.
fn resize_rgb(
    data: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    filter: PilResizeFilter,
) -> Vec<u8> {
    debug_assert_eq!(data.len(), in_w * in_h * 3);
    let width_axis = || Axis::new(in_w, out_w, filter);
    let height_axis = || Axis::new(in_h, out_h, filter);
    match (in_w != out_w, in_h != out_h) {
        // A zero-sized target has no pixels (the passes would band a zero
        // chunk); the fallible entry point refuses it, the infallible one
        // keeps its empty answer.
        _ if out_w == 0 || out_h == 0 => Vec::new(),
        (false, false) => data.to_vec(),
        (true, false) => horizontal_pass(data, in_w, in_h, out_w, &width_axis()),
        (false, true) => vertical_pass(data, out_w, out_h, &height_axis()),
        (true, true) => {
            let mid = horizontal_pass(data, in_w, in_h, out_w, &width_axis());
            vertical_pass(&mid, out_w, out_h, &height_axis())
        }
    }
}

/// Every input row resampled along its width.
fn horizontal_pass(src: &[u8], in_w: usize, rows: usize, out_w: usize, axis: &Axis) -> Vec<u8> {
    let row_out = out_w * 3;
    let mut out = vec![0u8; rows * row_out];
    let row_in = in_w * 3;
    for (i, out_row) in out.chunks_exact_mut(row_out).enumerate() {
        let row = &src[i * row_in..(i + 1) * row_in];
        horizontal_row_scalar(row, axis, out_row);
    }
    out
}

fn horizontal_row_scalar(row: &[u8], axis: &Axis, out_row: &mut [u8]) {
    let half = axis.half();
    for (index, out) in out_row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (x0, n) = axis.bounds[index];
        let taps = &axis.taps[index * axis.stride..index * axis.stride + n];
        let (mut r, mut g, mut b) = (half, half, half);
        for (pixel, &tap) in row[x0 * 3..(x0 + n) * 3]
            .as_chunks::<3>()
            .0
            .iter()
            .zip(taps)
        {
            let tap = i32::from(tap);
            r += i32::from(pixel[0]) * tap;
            g += i32::from(pixel[1]) * tap;
            b += i32::from(pixel[2]) * tap;
        }
        out[0] = axis.clip8(r);
        out[1] = axis.clip8(g);
        out[2] = axis.clip8(b);
    }
}

/// Every output row resampled along the height.
fn vertical_pass(src: &[u8], width: usize, out_h: usize, axis: &Axis) -> Vec<u8> {
    let row_len = width * 3;
    let mut out = vec![0u8; out_h * row_len];
    let mut sums = vec![0i32; row_len];
    for (i, out_row) in out.chunks_exact_mut(row_len).enumerate() {
        let (start, n) = axis.bounds[i];
        let taps = &axis.taps[i * axis.stride..i * axis.stride + n];
        sums.fill(axis.half());
        for (k, &tap) in taps.iter().enumerate() {
            let tap = i32::from(tap);
            let row = &src[(start + k) * row_len..(start + k + 1) * row_len];
            for (sum, &value) in sums.iter_mut().zip(row) {
                *sum += i32::from(value) * tap;
            }
        }
        for (out, &sum) in out_row.iter_mut().zip(&sums) {
            *out = axis.clip8(sum);
        }
    }
    out
}

/// PyTorch's antialiased BICUBIC resize of `uint8` RGB pixels (see the module docs):
/// `width` x `height` interleaved RGB bytes to `out_w` x `out_h`.
pub fn resize_bicubic_torch_aa_rgb(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<Vec<u8>, String> {
    let (in_w, in_h) = (width as usize, height as usize);
    let expected = in_w.saturating_mul(in_h).saturating_mul(3);
    if data.len() != expected {
        return Err(format!(
            "torch bicubic RGB source has {} bytes, expected {expected} for {width}x{height}",
            data.len()
        ));
    }
    if width == 0 || height == 0 || out_w == 0 || out_h == 0 {
        return Err(format!(
            "torch bicubic RGB resize {width}x{height} -> {out_w}x{out_h} must be non-empty"
        ));
    }
    Ok(resize_rgb(data, in_w, in_h, out_w as usize, out_h as usize, PilResizeFilter::Bicubic))
}

/// [`resize_bicubic_torch_aa_rgb`] without its whole-frame intermediate (hy4f's addition, not
/// upstream's): when both axes change, the width pass makes its rows on demand into a ring that
/// holds the height kernel's window, so the only frame-sized allocation is the result. The
/// same rows and the same sums as the two passes, so the same bytes (tested against them).
/// Falls back to the two passes if the height kernel's windows ever moved backwards (they do
/// not: both bounds of [`pil_normalized_weights`] grow with the output index).
pub fn resize_bicubic_torch_aa_rgb_streamed(
    data: &[u8],
    width: u32,
    height: u32,
    out_w: u32,
    out_h: u32,
) -> Result<Vec<u8>, String> {
    let (in_w, in_h) = (width as usize, height as usize);
    let expected = in_w.saturating_mul(in_h).saturating_mul(3);
    if data.len() != expected {
        return Err(format!(
            "torch bicubic RGB source has {} bytes, expected {expected} for {width}x{height}",
            data.len()
        ));
    }
    if width == 0 || height == 0 || out_w == 0 || out_h == 0 {
        return Err(format!(
            "torch bicubic RGB resize {width}x{height} -> {out_w}x{out_h} must be non-empty"
        ));
    }
    let (out_w, out_h) = (out_w as usize, out_h as usize);
    if in_w == out_w || in_h == out_h {
        // One pass or none: no intermediate to save.
        return Ok(resize_rgb(data, in_w, in_h, out_w, out_h, PilResizeFilter::Bicubic));
    }
    Ok(resize_rgb_streamed(data, in_w, in_h, out_w, out_h, PilResizeFilter::Bicubic))
}

/// The two passes of [`resize_rgb`] with the width pass's rows made on demand (see
/// [`resize_bicubic_torch_aa_rgb_streamed`]); both axes change.
fn resize_rgb_streamed(
    data: &[u8],
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    filter: PilResizeFilter,
) -> Vec<u8> {
    let width_axis = Axis::new(in_w, out_w, filter);
    let height_axis = Axis::new(in_h, out_h, filter);
    // The ring must hold every row from an output's first source row to the furthest row
    // made so far; with forward-moving windows that is the largest tap count.
    let mut window = 1usize;
    let mut furthest = 0usize;
    let mut previous_start = 0usize;
    for &(start, n) in &height_axis.bounds {
        if start < previous_start {
            return resize_rgb(data, in_w, in_h, out_w, out_h, filter);
        }
        previous_start = start;
        furthest = furthest.max(start + n);
        window = window.max(furthest - start);
    }
    let row_in = in_w * 3;
    let row_len = out_w * 3;
    let mut ring = vec![0u8; window * row_len];
    // Width-pass rows [0, made) are made; row r lives in ring slot r % window.
    let mut made = 0usize;
    let mut out = vec![0u8; out_h * row_len];
    let mut sums = vec![0i32; row_len];
    for (i, out_row) in out.chunks_exact_mut(row_len).enumerate() {
        let (start, n) = height_axis.bounds[i];
        // Rows before `start` are never read again (the windows only move forward).
        made = made.max(start);
        while made < start + n {
            let slot = made % window;
            horizontal_row_scalar(
                &data[made * row_in..(made + 1) * row_in],
                &width_axis,
                &mut ring[slot * row_len..(slot + 1) * row_len],
            );
            made += 1;
        }
        let taps = &height_axis.taps[i * height_axis.stride..i * height_axis.stride + n];
        sums.fill(height_axis.half());
        for (k, &tap) in taps.iter().enumerate() {
            let tap = i32::from(tap);
            let slot = (start + k) % window;
            let row = &ring[slot * row_len..(slot + 1) * row_len];
            for (sum, &value) in sums.iter_mut().zip(row) {
                *sum += i32::from(value) * tap;
            }
        }
        for (out, &sum) in out_row.iter_mut().zip(&sums) {
            *out = height_axis.clip8(sum);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream transforms.rs `per_sample_reference_channels` (the computation the
    /// fixed-point passes replace): per sample, the kernel's own taps summed in `i64`,
    /// width first then height, `(sum >> precision)` clamped to a byte.
    fn per_sample_reference(data: &[u8], in_w: usize, in_h: usize, out_w: usize, out_h: usize) -> Vec<u8> {
        const C: usize = 3;
        fn clip(kernel: &FixedKernel, v: i64) -> u8 {
            (v >> kernel.precision).clamp(0, 255) as u8
        }
        let filter = PilResizeFilter::Bicubic;
        let mut mid = data.to_vec();
        if in_w != out_w {
            let k = FixedKernel::torch_uint8(in_w, out_w, filter);
            let half = 1_i64 << (k.precision - 1);
            let mut out = vec![0u8; in_h * out_w * C];
            for y in 0..in_h {
                for xx in 0..out_w {
                    let (x0, n) = k.bounds[xx];
                    for c in 0..C {
                        let mut s = half;
                        for x in 0..n {
                            s += i64::from(data[(y * in_w + x0 + x) * C + c]) * i64::from(k.taps[xx][x]);
                        }
                        out[(y * out_w + xx) * C + c] = clip(&k, s);
                    }
                }
            }
            mid = out;
        }
        if in_h == out_h {
            return mid;
        }
        let k = FixedKernel::torch_uint8(in_h, out_h, filter);
        let half = 1_i64 << (k.precision - 1);
        let mut out = vec![0u8; out_h * out_w * C];
        for yy in 0..out_h {
            let (y0, n) = k.bounds[yy];
            for x in 0..out_w * C {
                let mut s = half;
                for y in 0..n {
                    s += i64::from(mid[(y0 + y) * out_w * C + x]) * i64::from(k.taps[yy][y]);
                }
                out[yy * out_w * C + x] = clip(&k, s);
            }
        }
        out
    }

    /// A deterministic test image with smooth and hard-edged regions.
    fn gradient_rgb(w: usize, h: usize, seed: usize) -> Vec<u8> {
        (0..w * h * 3)
            .map(|i| {
                let (p, c) = (i / 3, i % 3);
                let (x, y) = (p % w, p / w);
                let v = (x * 7 + y * 13 + c * 31 + seed * 17) ^ ((((x / 3) + (y / 5)) & 1) * 200);
                (v % 256) as u8
            })
            .collect()
    }

    /// The upstream test sizes: up- and downscales, extreme aspect ratios, identity axes.
    #[test]
    fn every_byte_equals_the_per_sample_reference() {
        let cases = [
            (37, 23, 64, 32),
            (259, 194, 256, 192),
            (640, 480, 320, 224),
            (100, 20, 32, 32),
            (20, 100, 32, 32),
            (113, 97, 112, 96),
            (7, 5, 33, 17),
            (33, 17, 7, 5),
            (31, 23, 31, 17),
            (31, 23, 19, 23),
            (1, 1, 5, 3),
            (5, 3, 1, 1),
        ];
        for (seed, &(in_w, in_h, out_w, out_h)) in cases.iter().enumerate() {
            let data = gradient_rgb(in_w, in_h, seed * 13);
            let expected = per_sample_reference(&data, in_w, in_h, out_w, out_h);
            let got = resize_rgb(&data, in_w, in_h, out_w, out_h, PilResizeFilter::Bicubic);
            assert!(got == expected, "{in_w}x{in_h} -> {out_w}x{out_h}");
        }
    }

    /// The streamed resize gives the two passes' bytes, on the upstream sizes and on the
    /// sizes of the hook's largest images (a 2304 x 2304 and a 2560 x 1920 source).
    #[test]
    fn the_streamed_resize_equals_the_two_passes() {
        let cases = [
            (37, 23, 64, 32),
            (259, 194, 256, 192),
            (640, 480, 320, 224),
            (100, 20, 32, 32),
            (20, 100, 32, 32),
            (113, 97, 112, 96),
            (7, 5, 33, 17),
            (33, 17, 7, 5),
            (31, 23, 31, 17),
            (31, 23, 19, 23),
            (1, 1, 5, 3),
            (5, 3, 1, 1),
            (2304, 2304, 2048, 2048),
            (2560, 1920, 2368, 1760),
            (3000, 400, 1024, 160),
        ];
        for (seed, &(in_w, in_h, out_w, out_h)) in cases.iter().enumerate() {
            let data = gradient_rgb(in_w, in_h, seed * 7 + 1);
            let two = resize_bicubic_torch_aa_rgb(&data, in_w as u32, in_h as u32, out_w as u32, out_h as u32).unwrap();
            let one =
                resize_bicubic_torch_aa_rgb_streamed(&data, in_w as u32, in_h as u32, out_w as u32, out_h as u32).unwrap();
            assert!(one == two, "{in_w}x{in_h} -> {out_w}x{out_h}");
        }
        let data = gradient_rgb(9, 4, 1);
        assert_eq!(resize_bicubic_torch_aa_rgb_streamed(&data, 9, 4, 9, 4).unwrap(), data);
        assert!(resize_bicubic_torch_aa_rgb_streamed(&data, 9, 4, 0, 4).is_err());
        assert!(resize_bicubic_torch_aa_rgb_streamed(&data[1..], 9, 4, 3, 2).is_err());
    }

    #[test]
    fn an_unchanged_size_copies_the_bytes_and_bad_shapes_are_refused() {
        let data = gradient_rgb(9, 4, 1);
        assert_eq!(resize_bicubic_torch_aa_rgb(&data, 9, 4, 9, 4).unwrap(), data);
        assert!(resize_bicubic_torch_aa_rgb(&data, 9, 4, 0, 4).is_err());
        assert!(resize_bicubic_torch_aa_rgb(&data[1..], 9, 4, 3, 2).is_err());
    }

    #[test]
    fn python_rounding_is_half_to_even() {
        assert_eq!(
            [0.5, 1.5, 2.5, 12.5, 13.5, 2.4, 2.6].map(round_half_to_even),
            [0.0, 2.0, 2.0, 12.0, 14.0, 2.0, 3.0]
        );
    }
}
