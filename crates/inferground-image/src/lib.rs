//! Model-agnostic image preprocessing for the InferGround frontend.
//!
//! The reference is the Pillow 11.3.0 pipeline the competitor engines run
//! (DeepInfer `ve/processor/image_processor.py`): decode, `convert("RGB")`,
//! then `ImageOps.contain(image, target)` with BICUBIC, or a plain stretch to
//! the target. Parity was measured on the CPU against Pillow itself (200
//! synthetic images: noise, smooth gradients, hard edges, blurred, including
//! extreme aspect ratios, each scaled 0.1x to 3x), with the gate "at least
//! 99.9% of channel values within 1 LSB". That gate decides each choice below:
//!
//! - Resizing is not a bit-exact port of Pillow: a cubic kernel with the same
//!   coefficient done in Pillow's pass order passes (99.999% within 1 LSB),
//!   while a single two-dimensional pass does not (99.43%, up to 28 LSB on
//!   hard edges, because Pillow rounds the overshooting intermediate to u8).
//! - Decoding must use the C libraries Pillow bundles: a pure-Rust JPEG
//!   decoder differs in both IDCT and colour conversion (only 89.5% within
//!   1 LSB on 4:2:0, the most common JPEG layout, up to 15 LSB), an error ten
//!   times that of resizing.
//!
//! - [`contain_size`]: the exact `ImageOps.contain` sizing, including Python's
//!   round-half-to-even.
//! - [`resize_bicubic`]: Pillow's BICUBIC (Keys a = -0.5, which is
//!   `fast_image_resize`'s CatmullRom) done in Pillow's order, horizontal pass
//!   clamped to u8 and then vertical; within 1 LSB of Pillow on 99.999% of
//!   values, at most 2 LSB.
//! - [`decode`]: PNG (lossless, so any correct decoder matches) and JPEG
//!   through libjpeg-turbo 3.1.1, the version Pillow 11.3.0 bundles, built
//!   from its release source and set up as Pillow's decoder (bit-exact against
//!   Pillow on the fixtures); JPEG needs the `jpeg` feature and a build given
//!   that source ([`JPEG_LINKED`]); WebP likewise through libwebp 1.5.0's
//!   animation decoder, Pillow's entry point (the `webp` feature, [`WEBP_LINKED`]).
//!
//! - [`geometry`]: the any-resolution layout planner (resize target, patch
//!   grid, token layout), parameterised by the model profile's vision
//!   parameters; equal to DeepInfer 774ce244 on its golden fixture.

pub mod geometry;

use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};

/// An 8-bit RGB image, rows top to bottom, `width * height * 3` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbImage {
    /// Wrap raw HWC bytes; `None` when the length does not match.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Option<Self> {
        (data.len() as u64 == u64::from(width) * u64::from(height) * 3 && width > 0 && height > 0)
            .then_some(Self { width, height, data })
    }
}

/// Preprocessing failure.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ImageError {
    #[error("unsupported image format")]
    UnsupportedFormat,
    #[error("{0} decoding is not linked in this build yet")]
    DecoderPending(&'static str),
    #[error("corrupt image: {0}")]
    Corrupt(String),
    #[error("image of {width}x{height} exceeds the {limit} pixel limit")]
    TooLarge { width: u32, height: u32, limit: u64 },
    #[error("target size must be positive")]
    EmptyTarget,
}

/// Python's `round()` on a float: round half to even.
fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// The size Pillow's `ImageOps.contain(image, target)` resizes to: the
/// largest size within `target` that keeps the aspect ratio. Returns `None`
/// when a side rounds to zero (Pillow raises `ValueError`; DeepInfer then
/// stretches to `target`).
pub fn contain_size(src: (u32, u32), target: (u32, u32)) -> Option<(u32, u32)> {
    let (w, h) = (f64::from(src.0), f64::from(src.1));
    let (tw, th) = target;
    // Python compares the two true divisions as floats; mirror that exactly.
    let im_ratio = w / h;
    let dest_ratio = f64::from(tw) / f64::from(th);
    let size = if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            let new_height = py_round(h / w * f64::from(tw));
            (i64::from(tw), new_height)
        } else {
            let new_width = py_round(w / h * f64::from(th));
            (new_width, i64::from(th))
        }
    } else {
        (i64::from(tw), i64::from(th))
    };
    (size.0 > 0 && size.1 > 0).then_some((size.0 as u32, size.1 as u32))
}

/// Pillow BICUBIC resize of an RGB image (see the crate docs for the
/// measured parity). Returns a copy when the size does not change, as
/// Pillow does.
pub fn resize_bicubic(image: &RgbImage, width: u32, height: u32) -> Result<RgbImage, ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::EmptyTarget);
    }
    if (width, height) == (image.width, image.height) {
        return Ok(image.clone());
    }
    let src = Image::from_vec_u8(image.width, image.height, image.data.clone(), PixelType::U8x3)
        .map_err(|e| ImageError::Corrupt(e.to_string()))?;
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
    let mut resizer = Resizer::new();
    // Pillow: horizontal pass into an 8-bit image, then the vertical pass.
    let mut mid = Image::new(width, image.height, PixelType::U8x3);
    let horizontal = if width != image.width {
        resizer.resize(&src, &mut mid, &options).map_err(|e| ImageError::Corrupt(e.to_string()))?;
        &mid
    } else {
        &src
    };
    let mut dst = Image::new(width, height, PixelType::U8x3);
    if height != image.height {
        resizer.resize(horizontal, &mut dst, &options).map_err(|e| ImageError::Corrupt(e.to_string()))?;
        Ok(RgbImage { width, height, data: dst.into_vec() })
    } else {
        Ok(RgbImage { width, height, data: horizontal.buffer().to_vec() })
    }
}

/// DeepInfer `_prepare_image`: `contain` to `target`, falling back to a
/// stretch when Pillow would raise; `stretch` forces the plain resize.
pub fn prepare(image: &RgbImage, target: (u32, u32), stretch: bool) -> Result<RgbImage, ImageError> {
    let size = if stretch { Some(target) } else { contain_size((image.width, image.height), target) };
    let (w, h) = size.unwrap_or(target);
    resize_bicubic(image, w, h)
}

/// Decode an encoded image to RGB (Pillow `Image.open(..).convert("RGB")`:
/// alpha is dropped, palettes are expanded, grayscale is replicated).
pub fn decode(bytes: &[u8], max_pixels: u64) -> Result<RgbImage, ImageError> {
    match bytes {
        [0x89, b'P', b'N', b'G', ..] => decode_png(bytes, max_pixels),
        [0xFF, 0xD8, 0xFF, ..] => decode_jpeg(bytes, max_pixels),
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] => decode_webp(bytes, max_pixels),
        _ => Err(ImageError::UnsupportedFormat),
    }
}

/// This build decodes JPEG (the `jpeg` feature, built with the libjpeg-turbo source).
#[cfg(feature = "jpeg")]
pub const JPEG_LINKED: bool = inferground_image_jpeg::LINKED;
/// This build decodes JPEG (the `jpeg` feature, built with the libjpeg-turbo source).
#[cfg(not(feature = "jpeg"))]
pub const JPEG_LINKED: bool = false;

#[cfg(not(feature = "jpeg"))]
fn decode_jpeg(_bytes: &[u8], _max_pixels: u64) -> Result<RgbImage, ImageError> {
    Err(ImageError::DecoderPending("JPEG"))
}

/// Pillow's JPEG path: libjpeg-turbo decodes to L, RGB or CMYK (the image's mode; Pillow
/// reads CMYK as Adobe-inverted, `CMYK;I`), then `convert("RGB")`: L is replicated, CMYK
/// goes through Pillow's `cmyk2rgb`. EXIF orientation is not applied (`Image.open` does not).
#[cfg(feature = "jpeg")]
fn decode_jpeg(bytes: &[u8], max_pixels: u64) -> Result<RgbImage, ImageError> {
    use inferground_image_jpeg::Error;
    let d = inferground_image_jpeg::decode(bytes, max_pixels).map_err(|e| match e {
        Error::NotLinked => ImageError::DecoderPending("JPEG"),
        Error::Corrupt(text) => ImageError::Corrupt(text),
        Error::TooLarge { width, height } => ImageError::TooLarge { width, height, limit: max_pixels },
    })?;
    let data = match d.components {
        3 => d.samples,
        1 => d.samples.iter().flat_map(|&v| [v, v, v]).collect(),
        4 => d.samples.chunks_exact(4).flat_map(|px| cmyk_inverted_to_rgb([px[0], px[1], px[2], px[3]])).collect(),
        n => return Err(ImageError::Corrupt(format!("JPEG decoded to {n} components"))),
    };
    Ok(RgbImage { width: d.width, height: d.height, data })
}

/// This build decodes WebP (the `webp` feature, built with the libwebp source).
#[cfg(feature = "webp")]
pub const WEBP_LINKED: bool = inferground_image_webp::LINKED;
/// This build decodes WebP (the `webp` feature, built with the libwebp source).
#[cfg(not(feature = "webp"))]
pub const WEBP_LINKED: bool = false;

#[cfg(not(feature = "webp"))]
fn decode_webp(_bytes: &[u8], _max_pixels: u64) -> Result<RgbImage, ImageError> {
    Err(ImageError::DecoderPending("WebP"))
}

/// Pillow's WebP path: the animation decoder's first frame, its alpha dropped by
/// `convert("RGB")` (the RGB under a transparent pixel is kept as decoded).
#[cfg(feature = "webp")]
fn decode_webp(bytes: &[u8], max_pixels: u64) -> Result<RgbImage, ImageError> {
    use inferground_image_webp::Error;
    let d = inferground_image_webp::decode(bytes, max_pixels).map_err(|e| match e {
        Error::NotLinked => ImageError::DecoderPending("WebP"),
        Error::Corrupt(text) => ImageError::Corrupt(text),
        Error::TooLarge { width, height } => ImageError::TooLarge { width, height, limit: max_pixels },
    })?;
    Ok(RgbImage { width: d.width, height: d.height, data: d.rgb })
}

/// One pixel of Pillow's `CMYK;I` unpacker (Adobe-inverted samples) and `cmyk2rgb`:
/// `255 - k - c * (255 - k) / 255` per channel, with Pillow's integer `MULDIV255`.
#[cfg_attr(not(feature = "jpeg"), allow(dead_code))]
fn cmyk_inverted_to_rgb(px: [u8; 4]) -> [u8; 3] {
    let [c, m, y, k] = px.map(|v| 255 - i32::from(v));
    let nk = 255 - k;
    let muldiv255 = |a: i32, b: i32| {
        let t = a * b + 128;
        ((t >> 8) + t) >> 8
    };
    [c, m, y].map(|v| (nk - muldiv255(v, nk)).clamp(0, 255) as u8)
}

fn decode_png(bytes: &[u8], max_pixels: u64) -> Result<RgbImage, ImageError> {
    use png::{BitDepth, ColorType, Transformations};
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    // EXPAND: palette to RGB(A), low bit depths to 8 bits by bit replication
    // (Pillow's L;1/L;2/L;4 unpackers scale the same way). 16-bit samples
    // keep their high byte, as Pillow's RGB;16B / RGBA;16B unpackers do.
    decoder.set_transformations(Transformations::EXPAND | Transformations::STRIP_16);
    let corrupt = |e: png::DecodingError| ImageError::Corrupt(e.to_string());
    let info = decoder.read_header_info().map_err(corrupt)?;
    let (width, height) = (info.width, info.height);
    if u64::from(width) * u64::from(height) > max_pixels {
        return Err(ImageError::TooLarge { width, height, limit: max_pixels });
    }
    let source = (info.color_type, info.bit_depth);
    if matches!(source, (ColorType::Grayscale | ColorType::GrayscaleAlpha, BitDepth::Sixteen)) {
        // Pillow opens these as I;16 and its RGB conversion clips instead of
        // taking the high byte; not reproduced yet.
        return Err(ImageError::DecoderPending("16-bit grayscale PNG"));
    }
    let mut reader = decoder.read_info().map_err(corrupt)?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or_else(|| ImageError::Corrupt("PNG too large".into()))?];
    let frame = reader.next_frame(&mut buf).map_err(corrupt)?;
    let buf = &buf[..frame.buffer_size()];
    let pixels = width as usize * height as usize;
    let channels = match frame.color_type {
        ColorType::Grayscale => 1,
        ColorType::GrayscaleAlpha => 2,
        ColorType::Rgb => 3,
        ColorType::Rgba => 4,
        ColorType::Indexed => return Err(ImageError::Corrupt("palette not expanded".into())),
    };
    if frame.bit_depth != BitDepth::Eight || buf.len() != pixels * channels {
        return Err(ImageError::Corrupt("unexpected PNG sample layout".into()));
    }
    let mut data = Vec::with_capacity(pixels * 3);
    for px in buf.chunks_exact(channels) {
        match channels {
            1 | 2 => data.extend_from_slice(&[px[0], px[0], px[0]]),
            _ => data.extend_from_slice(&px[..3]),
        }
    }
    Ok(RgbImage { width, height, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_rounding_is_half_to_even() {
        assert_eq!((py_round(0.5), py_round(1.5), py_round(2.5), py_round(-0.5)), (0, 2, 2, 0));
    }

    #[test]
    fn contain_keeps_the_size_when_it_already_fits_and_degenerates_to_none() {
        assert_eq!(contain_size((1000, 700), (1008, 700)), Some((1000, 700)));
        assert_eq!(contain_size((640, 480), (1280, 960)), Some((1280, 960)));
        assert_eq!(contain_size((1, 100_000), (14, 14)), None);
    }

    #[test]
    fn resize_is_identity_at_the_same_size_and_rejects_empty_targets() {
        let image = RgbImage::new(3, 2, (0..18).collect()).unwrap();
        assert_eq!(resize_bicubic(&image, 3, 2).unwrap(), image);
        assert_eq!(resize_bicubic(&image, 0, 2), Err(ImageError::EmptyTarget));
        assert_eq!(resize_bicubic(&image, 6, 4).unwrap().data.len(), 6 * 4 * 3);
    }

    #[test]
    fn formats_are_sniffed() {
        if JPEG_LINKED {
            assert!(matches!(decode(b"\xFF\xD8\xFF\xE0rest", 1 << 30), Err(ImageError::Corrupt(_))));
        } else {
            assert_eq!(decode(b"\xFF\xD8\xFF\xE0rest", 1 << 30), Err(ImageError::DecoderPending("JPEG")));
        }
        if WEBP_LINKED {
            assert!(matches!(decode(b"RIFF\0\0\0\0WEBPVP8 ", 1 << 30), Err(ImageError::Corrupt(_))));
        } else {
            assert_eq!(decode(b"RIFF\0\0\0\0WEBPVP8 ", 1 << 30), Err(ImageError::DecoderPending("WebP")));
        }
        assert_eq!(decode(b"GIF89a", 1 << 30), Err(ImageError::UnsupportedFormat));
    }
}
