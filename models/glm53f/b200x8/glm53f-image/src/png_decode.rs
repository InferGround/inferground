//! PNG to RGB into a buffer the caller gives (the front's resident memory): derived from the
//! PNG arm of `inferground-image`'s `decode` (`decode_png` in crates/inferground-image/src/lib.rs),
//! with the same transformations, checks and conversion, so the same bytes; what changed is
//! where they go:
//! - an 8-bit RGB frame (the common case) is decoded straight into `out`, with no second frame;
//! - any other layout is decoded into `scratch` and converted into `out` as upstream does;
//! - the errors are this crate's [`ImageError`] values that `crate::decode` maps upstream's to.
//!
//! `out` and `scratch` are reused buffers ([`crate::BufferPool`]), so a hook that decodes
//! many PNGs does not leave a frame-sized block behind in every thread's malloc arena.

use crate::ImageError;

/// Decode `bytes` (a PNG) to `width x height` RGB in `out` (cleared first); `scratch` holds
/// the decoded frame of a non-RGB PNG. Returns `(width, height)`.
pub(crate) fn decode_png_into(
    bytes: &[u8],
    max_pixels: u64,
    out: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
) -> Result<(u32, u32), ImageError> {
    use png::{BitDepth, ColorType, Transformations};
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    // EXPAND: palette to RGB(A), low bit depths to 8 bits by bit replication
    // (Pillow's L;1/L;2/L;4 unpackers scale the same way). 16-bit samples
    // keep their high byte, as Pillow's RGB;16B / RGBA;16B unpackers do.
    decoder.set_transformations(Transformations::EXPAND | Transformations::STRIP_16);
    let corrupt = |_: png::DecodingError| ImageError::Corrupt;
    let info = decoder.read_header_info().map_err(corrupt)?;
    let (width, height) = (info.width, info.height);
    if u64::from(width) * u64::from(height) > max_pixels {
        return Err(ImageError::TooLarge { width, height });
    }
    let source = (info.color_type, info.bit_depth);
    if matches!(source, (ColorType::Grayscale | ColorType::GrayscaleAlpha, BitDepth::Sixteen)) {
        // Pillow opens these as I;16 and its RGB conversion clips instead of
        // taking the high byte; not reproduced yet.
        return Err(ImageError::Unsupported("16-bit grayscale PNG"));
    }
    let mut reader = decoder.read_info().map_err(corrupt)?;
    let size = reader.output_buffer_size().ok_or(ImageError::Corrupt)?;
    let pixels = width as usize * height as usize;
    out.clear();
    if reader.output_color_type() == (ColorType::Rgb, BitDepth::Eight) {
        // The frame is the RGB bytes themselves.
        out.resize(size, 0);
        let frame = reader.next_frame(out).map_err(corrupt)?;
        out.truncate(frame.buffer_size());
        if frame.color_type != ColorType::Rgb || frame.bit_depth != BitDepth::Eight || out.len() != pixels * 3 {
            out.clear();
            return Err(ImageError::Corrupt);
        }
        return Ok((width, height));
    }
    scratch.clear();
    scratch.resize(size, 0);
    let frame = reader.next_frame(scratch).map_err(corrupt)?;
    let buf = &scratch[..frame.buffer_size()];
    let channels = match frame.color_type {
        ColorType::Grayscale => 1,
        ColorType::GrayscaleAlpha => 2,
        ColorType::Rgb => 3,
        ColorType::Rgba => 4,
        ColorType::Indexed => return Err(ImageError::Corrupt),
    };
    if frame.bit_depth != BitDepth::Eight || buf.len() != pixels * channels {
        return Err(ImageError::Corrupt);
    }
    out.reserve(pixels * 3);
    for px in buf.chunks_exact(channels) {
        match channels {
            1 | 2 => out.extend_from_slice(&[px[0], px[0], px[0]]),
            _ => out.extend_from_slice(&px[..3]),
        }
    }
    Ok((width, height))
}
