//! The synthetic test images: a deterministic pattern (smooth gradients, hash noise, hard
//! block edges and thin lines, so a resize difference shows) and its encodings. Shared by
//! the tests and by `examples/synth.rs`, which writes the same files for the golden
//! generator (tests/data/gen_goldens.py).

#![allow(dead_code)]

/// One synthetic image: its pixel source and its encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Case {
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
    pub format: Format,
    pub seed: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// RGB PNG (png crate).
    Png,
    /// RGBA PNG with varying alpha (png crate).
    PngRgba,
    /// 8-bit grayscale PNG (png crate).
    PngGray,
    /// Baseline JPEG, quality 90 (the `image` crate's encoder).
    Jpeg,
    /// Lossless WebP (the `image` crate's encoder).
    WebpLossless,
}

impl Format {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::PngRgba => "png-rgba",
            Self::PngGray => "png-gray",
            Self::Jpeg => "jpeg",
            Self::WebpLossless => "webp-lossless",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Png | Self::PngRgba | Self::PngGray => "png",
            Self::Jpeg => "jpg",
            Self::WebpLossless => "webp",
        }
    }
}

const fn case(name: &'static str, width: u32, height: u32, format: Format, seed: u32) -> Case {
    Case { name, width, height, format, seed }
}

/// The cases with goldens: 10 x 10 up to 3000 x 4000 (height x width), the aspect ratio 200
/// at both orientations, and the three formats. The aspect ratio 201 is refused before a
/// golden exists (tests/errors.rs).
pub const CASES: &[Case] = &[
    case("10x10", 10, 10, Format::Png, 1),
    case("10x10", 10, 10, Format::Jpeg, 1),
    case("10x10", 10, 10, Format::WebpLossless, 1),
    case("77x33", 33, 77, Format::Png, 2),
    case("77x33", 33, 77, Format::Jpeg, 2),
    case("77x33", 33, 77, Format::WebpLossless, 2),
    case("1x200", 200, 1, Format::Png, 3),
    case("200x1", 1, 200, Format::Png, 4),
    case("384x512", 512, 384, Format::Png, 5),
    case("384x512", 512, 384, Format::Jpeg, 5),
    case("384x512", 512, 384, Format::WebpLossless, 5),
    case("384x512-rgba", 512, 384, Format::PngRgba, 6),
    case("384x512-gray", 512, 384, Format::PngGray, 7),
    case("480x640", 640, 480, Format::Png, 8),
    case("1000x500", 500, 1000, Format::Png, 9),
    case("1024x1024", 1024, 1024, Format::Png, 10),
    case("1024x1024", 1024, 1024, Format::Jpeg, 10),
    case("1080x1920", 1920, 1080, Format::Png, 11),
    case("1080x1920", 1920, 1080, Format::Jpeg, 11),
    case("2048x2048", 2048, 2048, Format::Png, 12),
    case("2048x2048", 2048, 2048, Format::Jpeg, 12),
    case("2048x2048", 2048, 2048, Format::WebpLossless, 12),
    case("3000x4000", 4000, 3000, Format::Png, 13),
    case("3000x4000", 4000, 3000, Format::Jpeg, 13),
    case("3000x4000", 4000, 3000, Format::WebpLossless, 13),
    case("100x20000", 20000, 100, Format::Png, 14),
    case("100x20000", 20000, 100, Format::Jpeg, 14),
    case("20000x100", 100, 20000, Format::Png, 15),
];

/// SplitMix32-style mixing of `(x, y, seed)`.
fn hash(x: u32, y: u32, seed: u32) -> u32 {
    let mut z = x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B) ^ seed.wrapping_mul(0xC2B2_AE35);
    z ^= z >> 16;
    z = z.wrapping_mul(0x7FEB_352D);
    z ^= z >> 15;
    z = z.wrapping_mul(0x846C_A68B);
    z ^ (z >> 16)
}

/// The RGB pixel at `(x, y)` of a `width` x `height` image.
pub fn pixel(x: u32, y: u32, width: u32, height: u32, seed: u32) -> [u8; 3] {
    let gx = x * 255 / (width - 1).max(1);
    let gy = y * 255 / (height - 1).max(1);
    let n = hash(x, y, seed);
    // Hard-edged blocks of 7 x 5 pixels, flipping the red gradient.
    let block = ((x / 7) + (y / 5) + seed) & 1 == 1;
    let r = if block { gx } else { 255 - gx };
    let r = (r * 3 + (n & 0xff)) / 4;
    let g = (gy * 7 + ((n >> 8) & 0x3f) * 4) / 8;
    // Thin diagonal lines on a noisy blue.
    let b = if (x + 2 * y + seed) % 23 < 2 { 255 } else { (n >> 16) & 0xff };
    [r.min(255) as u8, g.min(255) as u8, b as u8]
}

/// The raw RGB source of a case, `width * height * 3` bytes.
pub fn rgb(case: &Case) -> Vec<u8> {
    let mut out = Vec::with_capacity(case.width as usize * case.height as usize * 3);
    for y in 0..case.height {
        for x in 0..case.width {
            out.extend_from_slice(&pixel(x, y, case.width, case.height, case.seed));
        }
    }
    out
}

/// The alpha of the RGBA case at `(x, y)`: opaque, transparent and partial regions.
pub fn alpha(x: u32, y: u32, seed: u32) -> u8 {
    match (x / 16 + y / 16) % 4 {
        0 => 255,
        1 => 0,
        _ => (hash(x, y, seed ^ 0xA5) & 0xff) as u8,
    }
}

fn png(width: u32, height: u32, color: png::ColorType, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut e = png::Encoder::new(&mut out, width, height);
        e.set_color(color);
        e.set_depth(png::BitDepth::Eight);
        let mut w = e.write_header().expect("png header");
        w.write_image_data(data).expect("png data");
    }
    out
}

/// The encoded bytes of a case.
pub fn encode(case: &Case) -> Vec<u8> {
    let (w, h) = (case.width, case.height);
    let src = rgb(case);
    match case.format {
        Format::Png => png(w, h, png::ColorType::Rgb, &src),
        Format::PngRgba => {
            let mut rgba = Vec::with_capacity(src.len() / 3 * 4);
            for (i, px) in src.as_chunks::<3>().0.iter().enumerate() {
                let (x, y) = (i as u32 % w, i as u32 / w);
                rgba.extend_from_slice(px);
                rgba.push(alpha(x, y, case.seed));
            }
            png(w, h, png::ColorType::Rgba, &rgba)
        }
        Format::PngGray => {
            let gray: Vec<u8> = src.as_chunks::<3>().0.iter().map(|p| p[1]).collect();
            png(w, h, png::ColorType::Grayscale, &gray)
        }
        Format::Jpeg => {
            let mut out = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
                .encode(&src, w, h, image::ExtendedColorType::Rgb8)
                .expect("jpeg encode");
            out
        }
        Format::WebpLossless => {
            let mut out = Vec::new();
            image::codecs::webp::WebPEncoder::new_lossless(&mut out)
                .encode(&src, w, h, image::ExtendedColorType::Rgb8)
                .expect("webp encode");
            out
        }
    }
}

/// The file name of a case's encoding.
pub fn file_name(case: &Case) -> String {
    format!("{}-{}.{}", case.name, case.format.tag(), case.format.extension())
}

/// Lowercase hex sha256.
pub fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}
