//! Host-side halves of the vision tower that have no kernel upstream.
//!
//! They follow DeepInfer's vision path: the patch step (V7) and the rope table
//! (V9) of the tower walk, the processor's normalisation constants and pad colour,
//! and the tower's taps v06 and v08.
//!
//! Three pieces live here, and none of them is an ABI entry, because upstream
//! does not have a kernel for them either:
//!
//! * **V7 geometry**: centre-pad an image into its patch grid with pad colour
//!   127 and lay the result out as `[patches, 3, p, p]` (`rgb_pad_to_patches_tl`
//!   is the *kernel* half; this is the same geometry expressed on the host, used
//!   to prove the kernel's expectation without a GPU);
//! * **V7 normalisation**: `(byte/255 - mean)/std` in f32, then bf16 RNE at the
//!   store. The order of the three f32 operations is part of the contract
//!   (upstream compiles with `--fmad=false`, header `d41f_abi_w4c_vision.h`);
//! * **V9 rope table**: 2D rotary tables built from `config.json` alone
//!   (`vit.py:80-86`, `:196-198`, `:200-203`); there is no rope weight.
//!
//! `vision_geom` remains the single source of the geometry itself
//! ([`crate::vision_geom::compute_image_layout`], [`pad_canvas`],
//! [`pad_color`]); this module only adds the patch layout and the numeric
//! encoding, so the two cannot drift.
//!
//! The kernel path is `d41f_vision_rgb_pad_to_patches`, and the driver refuses to
//! fall back to this module: it exists to be *compared against* (a golden
//! fixture), not to be called by the driver.

use crate::vision_geom::{pad_canvas, pad_color, PatchCanvas};

/// The V4.1 processor's channel constants (`deepseek_vl.py:258-260`).
///
/// They are not in the HF `vision_config`: they belong to the processor name
/// `rl_mm_processor_20260707`, and the config only records the derived scalars.
pub const MEAN: f64 = 0.5;
pub const STD: f64 = 0.5;

/// The pad colour as the wrapper derives it: `int(mean * 255)` = **127**.
///
/// `round()` would give 128, a negative case the tests pin: every pad pixel
/// would differ by one byte, i.e. 2/255 after normalisation.
pub fn vision_pad_color() -> u8 {
    pad_color(MEAN)
}

// ---------------------------------------------------------------------------
// bf16, exactly as a kernel stores it
// ---------------------------------------------------------------------------

/// Rounds an f32 to bf16 with round-half-to-even and returns the bit pattern.
///
/// This is the store the kernel performs (`cvt.rn.bf16.f32`), and it is the same
/// rule as `ds41f-cli`'s tap encoder: a value is not "close to" its bf16 image
/// here, it is that image.
pub fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        // NaN stays NaN and stays quiet.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round = 0x7fff + ((bits >> 16) & 1);
    (bits.wrapping_add(round) >> 16) as u16
}

/// The kernel's per-pixel value: `(byte / 255 - mean) / std`, f32, then bf16.
///
/// Written as three separate f32 operations on purpose: upstream compiles the
/// kernel with `--fmad=false`, so the pad value is bit-identical to this. With
/// `mean = std = 0.5` and byte 127 the result is `-0.0039215688...`, whose bf16
/// image is `0xbb81` (`-0.003936767578125`); a reader expecting 0 is off by a
/// whole bf16 step, and a reader expecting `0xbb80` is off by one.
pub fn normalized_bf16(byte: u8, mean: f64, std: f64) -> u16 {
    let value = ((byte as f32 / 255.0) - mean as f32) / std as f32;
    bf16_bits(value)
}

/// The same expression without the store, for a caller that wants the f32.
pub fn normalized_f32(byte: u8, mean: f64, std: f64) -> f32 {
    ((byte as f32 / 255.0) - mean as f32) / std as f32
}

// ---------------------------------------------------------------------------
// V7: canvas -> [patches, 3, p, p] bf16
// ---------------------------------------------------------------------------

/// One image's patch buffer, in the ABI's output layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchBuffer {
    pub canvas: PatchCanvas,
    pub patch_size: usize,
    pub n_vit_w: usize,
    pub n_vit_h: usize,
    /// `total_patches * 3 * patch_size^2` bf16 values, little-endian.
    pub bytes: Vec<u8>,
}

impl PatchBuffer {
    pub fn total_patches(&self) -> usize {
        self.n_vit_w * self.n_vit_h
    }
}

/// Pads one image to its grid and normalises it into the output layout.
///
/// `image` is what the producer delivers: tightly packed HWC RGB uint8 at the
/// **real** size (`images_raw`), which for an in-budget image is the source
/// size, not the grid (trap 1).
///
/// Layout, element by element (`d41f_abi_w4c_vision.h`):
/// `output[p, c, ph, pw]` with `p = tile_row * n_vit_w + tile_col`,
/// `tile_row = p / n_vit_w`, `tile_col = p % n_vit_w`; the source pixel is
/// `(tile_row * p + ph - top, tile_col * p + pw - left)` and the pad colour
/// stands in outside the real image. Channel order is RGB, not reversed.
#[allow(clippy::too_many_arguments)]
pub fn patch_buffer(
    image: &[u8],
    real_w: usize,
    real_h: usize,
    n_vit_w: usize,
    n_vit_h: usize,
    patch_size: usize,
    mean: f64,
    std: f64,
) -> PatchBuffer {
    let canvas = pad_canvas(image, real_w, real_h, n_vit_w, n_vit_h, patch_size, vision_pad_color());
    let mut bytes = Vec::with_capacity(n_vit_w * n_vit_h * 3 * patch_size * patch_size * 2);
    for tile_row in 0..n_vit_h {
        for tile_col in 0..n_vit_w {
            for channel in 0..3 {
                for ph in 0..patch_size {
                    for pw in 0..patch_size {
                        let row = tile_row * patch_size + ph;
                        let col = tile_col * patch_size + pw;
                        let byte = canvas.pixels[(row * canvas.width + col) * 3 + channel];
                        bytes.extend_from_slice(&normalized_bf16(byte, mean, std).to_le_bytes());
                    }
                }
            }
        }
    }
    PatchBuffer { canvas, patch_size, n_vit_w, n_vit_h, bytes }
}

/// Reads a little-endian bf16 tap buffer back as bit patterns.
pub fn patch_bits(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect()
}

// ---------------------------------------------------------------------------
// V9: the 2D rope table
// ---------------------------------------------------------------------------

/// Number of frequencies the tower uses: `EMBED_DIM // NUM_HEADS // 2 // 2`.
///
/// `VisionRotaryEmbedding(EMBED_DIM // NUM_HEADS // 2)` gets `dim = 32`, its
/// `arange(0, 32, 2)` has 16 entries, so `rope_half = 16` and the gathered table
/// has `4 * 16 = 64` columns, exactly `head_dim` (`vit.py:181`, `:196-198`).
pub fn rope_half(head_dim: usize) -> usize {
    head_dim / 4
}

/// `inv_freq = 1 / theta ** (arange(0, dim, 2) / dim)` with `dim = 2 * half`
/// (`vit.py:80-82`), in f32: the arange is `dtype=torch.float`, so every step of
/// the table is an f32 operation.
pub fn inv_freq(head_dim: usize, theta: f64) -> Vec<f32> {
    let half = rope_half(head_dim);
    let dim = half * 2;
    (0..half)
        .map(|i| {
            let exponent = (2 * i) as f32 / dim as f32;
            1.0f32 / (theta as f32).powf(exponent)
        })
        .collect()
}

/// One position's `(cos, sin)` over the `half` frequencies, f32.
///
/// `freqs = outer(arange(MAX_GRID_SIZE), inv_freq)` and the table is
/// `cat(cos, sin, dim=-1)` (`vit.py:85-86`), so `cos` occupies the first `half`
/// columns of a position's 32-column slice.
pub fn rope_position(pos: usize, inv_freq: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let phase = pos as f32;
    let cos: Vec<f32> = inv_freq.iter().map(|freq| (phase * freq).cos()).collect();
    let sin: Vec<f32> = inv_freq.iter().map(|freq| (phase * freq).sin()).collect();
    (cos, sin)
}

/// The gathered `[n, 4 * half]` rope rows for one image's patch positions.
///
/// `pos_id[i] = (row, col)` in scanline order, and `_rope` transposes the
/// `(pos, cos/sin)` axes so the column order is
/// **`cos_row, cos_col, sin_row, sin_col`** (`vit.py:200-203`). Swapping the two
/// cos halves is silently wrong (the shapes still match and nothing fails; every position just rotates by the wrong angles), which is why the
/// order is asserted in the tests below.
pub fn rope_rows(pos_id: &[[i32; 2]], head_dim: usize, theta: f64) -> Vec<f32> {
    let freqs = inv_freq(head_dim, theta);
    let half = freqs.len();
    let mut out = Vec::with_capacity(pos_id.len() * 4 * half);
    for [row, col] in pos_id {
        assert!(*row >= 0 && *col >= 0, "rope positions are non-negative");
        let (cos_row, sin_row) = rope_position(*row as usize, &freqs);
        let (cos_col, sin_col) = rope_position(*col as usize, &freqs);
        out.extend_from_slice(&cos_row);
        out.extend_from_slice(&cos_col);
        out.extend_from_slice(&sin_row);
        out.extend_from_slice(&sin_col);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision_geom::{centred_offset, compute_image_layout, GeometryParams};

    /// The shipped processor's constants (patch 14, ratio 3, budget 1024).
    fn params() -> GeometryParams {
        GeometryParams {
            patch_size: 14,
            downsample_ratio: 3,
            max_n_token: 1024,
            min_pixels: 295_936,
            max_wh_ratio: None,
        }
    }

    /// A synthetic image whose bytes identify their own position:
    /// `byte(row, col, c) = (row * 20 + col * 3 + c) % 100 + 1`, so a misplaced
    /// pixel or a swapped channel is visible in the numbers, not in a hash. The
    /// range stops at 100 so that no image byte can be mistaken for the pad
    /// colour 127 by the counting assertions below.
    fn synthetic(width: usize, height: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(width * height * 3);
        for row in 0..height {
            for col in 0..width {
                for c in 0..3 {
                    bytes.push(((row * 20 + col * 3 + c) % 100 + 1) as u8);
                }
            }
        }
        bytes
    }

    /// Trap: the pad byte is
    /// 127, so the pad value is -0.0039215688, not zero and not 128's +0.0039...
    ///
    /// Hand-checkable: with mean = std = 0.5 the expression folds to
    /// `2 * byte / 255 - 1`, so byte 0 -> -1.0 and byte 255 -> +1.0 exactly, and
    /// byte 127 -> -1/255. The bf16 store of -1/255 is `0xbb81`; byte 128 would
    /// give `0x3b81`, i.e. the sign alone tells the two apart.
    #[test]
    fn trap_pad_byte_is_127_and_normalises_to_minus_1_over_255() {
        assert_eq!(vision_pad_color(), 127, "int(0.5 * 255) truncates, it does not round");
        assert_eq!(vision_pad_color(), pad_color(MEAN));
        // round(0.5 * 255) would be 128: the negative case, one byte high.
        assert_ne!(vision_pad_color(), 128u8);

        assert_eq!(normalized_bf16(0, MEAN, STD), 0xbf80, "byte 0 is exactly -1.0");
        assert_eq!(normalized_bf16(255, MEAN, STD), 0x3f80, "byte 255 is exactly +1.0");

        // The pad value, to the last bit: f32 -1/255 widened is -0.0039215688...,
        // and its bf16 image is -0.003936767578125 (0xbb81), one bf16 step away
        // from -0.00390625 (0xbb80) and NOT zero.
        // -0.0039215684, which is one f32 step away from the single-rounding
        // -1.0/255.0 = -0.003921569: the expression order leaves a different
        // low bit, and the bf16 store absorbs it (both round to 0xbb81).
        assert!((normalized_f32(127, MEAN, STD) + 0.003_921_57).abs() < 1e-8);
        assert_eq!(normalized_bf16(127, MEAN, STD), 0xbb81);
        assert_eq!(f32::from_bits(0xbb81u32 << 16), -0.003936767578125);
        assert_ne!(normalized_bf16(127, MEAN, STD) & 0x7fff, 0, "a pad pixel is not zero");
        assert_eq!(normalized_bf16(128, MEAN, STD), 0x3b81, "128 differs in sign, not in step");
    }

    /// The expression order is part of the contract: `(b/255 - mean)/std`, not
    /// `(b - mean*255)/(std*255)` and not a fused multiply-add.
    #[test]
    fn normalisation_keeps_the_upstream_operation_order() {
        for byte in [1u8, 63, 64, 127, 128, 200, 254] {
            let expected = ((byte as f32 / 255.0) - MEAN as f32) / STD as f32;
            assert_eq!(normalized_f32(byte, MEAN, STD).to_bits(), expected.to_bits(), "byte {byte}");
            // The algebraically equal rewrite is a different f32 number for at
            // least one byte, which is why the order is pinned rather than left
            // to the optimiser.
            let rewrite = 2.0f32 * byte as f32 / 255.0 - 1.0;
            if normalized_f32(byte, MEAN, STD).to_bits() != rewrite.to_bits() {
                assert!((normalized_f32(byte, MEAN, STD) - rewrite).abs() <= f32::EPSILON);
            }
        }
    }

    /// Trap 1: for an in-budget image the
    /// producer's bytes are at the *source* size, and the grid is larger, so the
    /// canvas is mostly pad. A driver that "resizes to the grid" would produce a
    /// full canvas with no pad at all, i.e. a different scale of the same image.
    ///
    /// Hand-checkable for 64x48 (layout numbers are in
    /// `vision_geom::tests::geometry_table`): grid 630x476, so the image sits at
    /// `(left, top) = (283, 214)` - both gaps are even, so banker's rounding is
    /// not even needed here - and the pad border is
    /// `(630*476 - 64*48) * 3 = 890,424` bytes of value 127.
    #[test]
    fn trap_in_budget_images_are_padded_not_resampled() {
        let (width, height) = (64usize, 48usize);
        let layout = compute_image_layout(width, height, &params());
        assert!(layout.contain_is_noop(width, height), "an in-budget image is never resampled");
        let grid = layout.patch_grid();
        assert_eq!((grid.width, grid.height), (630, 476));
        assert_eq!((grid.patches_w, grid.patches_h), (45, 34));

        let image = synthetic(width, height);
        let patches = patch_buffer(
            &image,
            width,
            height,
            layout.n_vit_w,
            layout.n_vit_h,
            params().patch_size,
            MEAN,
            STD,
        );
        assert_eq!(patches.canvas.left, centred_offset(630 - 64));
        assert_eq!(patches.canvas.top, centred_offset(476 - 48));
        assert_eq!((patches.canvas.left, patches.canvas.top), (283, 214));
        assert_eq!(patches.canvas.pixels.len(), 630 * 476 * 3);
        assert_eq!(patches.total_patches(), 45 * 34);
        assert_eq!(patches.bytes.len(), 45 * 34 * 3 * 14 * 14 * 2);

        // The pad reaches the canvas and the image keeps its own bytes.
        let at = |row: usize, col: usize, c: usize| patches.canvas.pixels[(row * 630 + col) * 3 + c];
        assert_eq!(at(0, 0, 0), 127, "the top-left corner is pad");
        assert_eq!(at(475, 629, 2), 127, "so is the bottom-right");
        assert_eq!((at(214, 283, 0), at(214, 283, 1), at(214, 283, 2)), (image[0], image[1], image[2]));
        assert_eq!(at(214 + 47, 283 + 63, 2), image[image.len() - 1], "the last real byte");
        let pad_pixels = 630 * 476 - 64 * 48;
        assert_eq!(
            patches.canvas.pixels.iter().filter(|b| **b == 127).count(),
            pad_pixels * 3,
            "every byte of every pad pixel, and only those"
        );

        // Patch 0 is entirely pad here (the image starts at column 283, patch
        // column 20 = 280..293), so every element of patch 0 is 0xbb81.
        let bits = patch_bits(&patches.bytes);
        let per_patch = 3 * 14 * 14;
        assert!(bits[..per_patch].iter().all(|b| *b == 0xbb81), "patch 0 is pad");
        // ... and at least one patch carries real pixels, otherwise the test
        // would pass on an all-pad buffer.
        let real = bits.iter().filter(|b| **b != 0xbb81).count();
        assert!(real >= 64 * 48 * 3, "only {real} non-pad elements for a 64x48 image");
    }

    /// The patch layout, checked by hand on a 3x2 image in a 2x1 patch grid of
    /// 2x2 patches. Byte `(row, col, c)` is `row*20 + col*3 + c + 1`, so the
    /// expected sequence below is a literal transcription of the ABI's indexing
    /// rule, not a re-run of the implementation.
    ///
    /// gap_x = 4 - 3 = 1 -> left = 0 (half = 0, even); gap_y = 2 - 2 = 0 -> top = 0.
    /// Patch 0 covers canvas columns 0..1: (0,0) is pad, (1,0) is image (0,0).
    /// Patch 1 covers columns 2..3: image (0,1), (0,2), then row 1's (1,1), (1,2).
    #[test]
    fn patch_order_is_row_major_over_the_grid_and_channel_major_inside_a_patch() {
        let (width, height) = (3usize, 2usize);
        let image = synthetic(width, height);
        let patches = patch_buffer(&image, width, height, 2, 1, 2, MEAN, STD);
        assert_eq!((patches.canvas.left, patches.canvas.top), (0, 0));
        let bits = patch_bits(&patches.bytes);
        assert_eq!(bits.len(), 2 * 3 * 2 * 2);

        let pad = normalized_bf16(127, MEAN, STD);
        let value = |row: usize, col: usize, c: usize| normalized_bf16(image[(row * 3 + col) * 3 + c], MEAN, STD);

        // The 1-pixel horizontal gap rounds to a left offset of 0 (banker's:
        // 1/2 -> 0), so the image starts at column 0 and the pad is on the
        // right. Patch 0 = [[(0,0), (0,1)], [(1,0), (1,1)]] per channel.
        for c in 0..3 {
            let base = c * 4;
            assert_eq!(
                bits[base..base + 4],
                [value(0, 0, c), value(0, 1, c), value(1, 0, c), value(1, 1, c)],
                "patch 0, channel {c}"
            );
        }
        // Patch 1 = [[(0,2), pad], [(1,2), pad]] per channel.
        let base = 3 * 4;
        for c in 0..3 {
            let at = base + c * 4;
            assert_eq!(
                bits[at..at + 4],
                [value(0, 2, c), pad, value(1, 2, c), pad],
                "patch 1, channel {c}"
            );
        }
        // The real bytes are exactly the image, in RGB order, none dropped.
        let mut real: Vec<u16> = bits.iter().copied().filter(|b| *b != pad).collect();
        let mut expected: Vec<u16> = image.iter().map(|b| normalized_bf16(*b, MEAN, STD)).collect();
        real.sort_unstable();
        expected.sort_unstable();
        assert_eq!(real, expected);
    }

    /// The patch buffer and the geometry module's canvas cannot drift: the buffer
    /// is built on top of `pad_canvas`.
    #[test]
    fn the_canvas_is_the_geometry_modules_canvas() {
        let image = synthetic(3, 3);
        let patches = patch_buffer(&image, 3, 3, 1, 1, 8, MEAN, STD);
        let canvas = pad_canvas(&image, 3, 3, 1, 1, 8, vision_pad_color());
        assert_eq!(patches.canvas, canvas);
        // gap 5 in both directions: 5/2 = 2 with a remainder, and 2 is even, so
        // banker's rounding leaves 2 where half-up would take 3.
        assert_eq!((canvas.left, canvas.top), (centred_offset(5), centred_offset(5)));
        assert_eq!((canvas.left, canvas.top), (2, 2));
    }

    /// The rope table: 16 frequencies over a 32-wide angular axis, 64 columns per
    /// patch, column order `cos_row, cos_col, sin_row, sin_col`.
    ///
    /// Hand-checkable: position 0 has cos = 1 and sin = 0 in every column, and
    /// position (1, 0) differs from (0, 1) only in *which* cos half moves.
    #[test]
    fn rope_columns_are_cos_row_cos_col_sin_row_sin_col() {
        assert_eq!(rope_half(64), 16);
        let freqs = inv_freq(64, 10_000.0);
        assert_eq!(freqs.len(), 16);
        // inv_freq[0] = 1/theta^0 = 1; inv_freq[1] = 1/theta^(1/16).
        assert_eq!(freqs[0], 1.0);
        assert_eq!(freqs[1], 1.0f32 / 10_000f32.powf(1.0 / 16.0));

        let origin = rope_rows(&[[0, 0]], 64, 10_000.0);
        assert_eq!(origin.len(), 64);
        for (i, value) in origin.iter().enumerate() {
            if i < 32 {
                assert_eq!(*value, 1.0, "cos of position 0 is 1 at column {i}");
            } else {
                assert_eq!(*value, 0.0, "sin of position 0 is 0 at column {i}");
            }
        }

        // The difference between (1,0) and (0,1) is *where* the moving values
        // sit: the cos_row half (columns 0..16) for the row position and the
        // cos_col half (columns 16..32) for the column position.
        let row_one = rope_rows(&[[1, 0]], 64, 10_000.0);
        let col_one = rope_rows(&[[0, 1]], 64, 10_000.0);
        assert_eq!(row_one[16..32], vec![1.0f32; 16], "cos of column 0");
        assert_eq!(col_one[..16], vec![1.0f32; 16], "cos of row 0");
        assert!(row_one[..16].iter().any(|v| *v != 1.0), "cos of row 1 is not all 1");
        assert!(col_one[16..32].iter().any(|v| *v != 1.0), "cos of column 1 is not all 1");
        assert_eq!(row_one[..16], col_one[16..32], "the same frequencies, different position");
        // sin_row of position 1 lives in 32..48; sin_col of position 0 is zero,
        // and vice versa.
        assert!(row_one[32..48].iter().any(|v| *v != 0.0), "sin_row of position 1");
        assert!(row_one[48..].iter().all(|v| *v == 0.0), "sin_col of position 0 is 0");
        assert!(col_one[32..48].iter().all(|v| *v == 0.0), "sin_row of position 0 is 0");
        assert!(col_one[48..].iter().any(|v| *v != 0.0), "sin_col of position 1");
        assert_eq!(col_one[32..48], row_one[48..], "the same sines, swapped halves");
    }

    /// `bf16_bits` is the same round-half-to-even as the tap encoder's. A drift
    /// here would move every `v06_images` byte.
    #[test]
    fn bf16_rounding_is_round_half_to_even() {
        // 1 + 2^-8 is exactly between two bf16 values -> ties to even (1.0).
        assert_eq!(bf16_bits(f32::from_bits(0x3f80_8000)), 0x3f80);
        // 1 + 3*2^-8 = 1.01171875 ties between 1.0078125 and 1.015625: the even
        // mantissa is 2, so it rounds up to 0x3f82.
        assert_eq!(bf16_bits(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(bf16_bits(-1.0), 0xbf80);
        assert_eq!(bf16_bits(0.0), 0x0000);
        assert_eq!(bf16_bits(1.0 + 2f32.powi(-20)), 0x3f80, "a tiny increment rounds away");
    }
}
