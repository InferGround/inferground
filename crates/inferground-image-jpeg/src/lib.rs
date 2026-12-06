//! libjpeg-turbo 3.1.1 decoding as Pillow 11.3.0's `JpegDecode.c` sets it up (integer slow
//! IDCT, fancy upsampling, output in the image's own mode), for `inferground-image`'s `jpeg`
//! feature. The library is built from the release source that `INFERGROUND_LIBJPEG_TURBO_SRC`
//! names (see build.rs); without it this crate links nothing and [`LINKED`] is false.

/// The decoder is linked (the build was given the libjpeg-turbo source).
pub const LINKED: bool = cfg!(dsimg_jpeg);

/// Decoded samples in the image's own mode: `components` is 1 (grayscale), 3 (RGB) or
/// 4 (CMYK as stored, Adobe-inverted for Adobe files).
pub struct Decoded {
    pub width: u32,
    pub height: u32,
    pub components: u32,
    pub samples: Vec<u8>,
}

/// Why a decode failed.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// The decoder is not linked in this build.
    NotLinked,
    /// libjpeg's message (corrupt or truncated data).
    Corrupt(String),
    /// More than `max_pixels` pixels.
    TooLarge { width: u32, height: u32 },
}

#[cfg(not(dsimg_jpeg))]
pub fn decode(_bytes: &[u8], _max_pixels: u64) -> Result<Decoded, Error> {
    Err(Error::NotLinked)
}

#[cfg(dsimg_jpeg)]
extern "C" {
    fn dsimg_jpeg_decode(
        data: *const u8,
        len: usize,
        max_pixels: u64,
        out: *mut *mut u8,
        width: *mut u32,
        height: *mut u32,
        components: *mut u32,
        message: *mut std::ffi::c_char,
        message_len: usize,
    ) -> i32;
    fn dsimg_jpeg_free(pixels: *mut u8);
}

/// Decode a JPEG stream; a truncated stream is an error.
#[cfg(dsimg_jpeg)]
pub fn decode(bytes: &[u8], max_pixels: u64) -> Result<Decoded, Error> {
    let mut out = std::ptr::null_mut();
    let (mut width, mut height, mut components) = (0u32, 0u32, 0u32);
    let mut message = [0 as std::ffi::c_char; 256];
    // SAFETY: the shim reads `len` bytes of `data`, writes the out-parameters and a
    // NUL-terminated message of at most `message_len` bytes, and on success hands over a
    // malloc'ed buffer of width * height * components bytes that dsimg_jpeg_free releases.
    let rc = unsafe {
        dsimg_jpeg_decode(
            bytes.as_ptr(), bytes.len(), max_pixels, &mut out, &mut width, &mut height, &mut components,
            message.as_mut_ptr(), message.len(),
        )
    };
    match rc {
        0 => {}
        2 => return Err(Error::TooLarge { width, height }),
        _ => {
            // SAFETY: the shim NUL-terminates the message it wrote.
            let text = unsafe { std::ffi::CStr::from_ptr(message.as_ptr()) }.to_string_lossy().into_owned();
            return Err(Error::Corrupt(text));
        }
    }
    let len = width as usize * height as usize * components as usize;
    // SAFETY: rc 0: `out` holds `len` bytes, released right after the copy.
    let samples = unsafe {
        let samples = std::slice::from_raw_parts(out, len).to_vec();
        dsimg_jpeg_free(out);
        samples
    };
    Ok(Decoded { width, height, components, samples })
}
