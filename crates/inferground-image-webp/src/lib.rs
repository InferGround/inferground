//! libwebp 1.5.0 decoding as Pillow 11.3.0 opens WebP (the animation decoder, first frame,
//! RGB of a non-premultiplied RGBA canvas), for `inferground-image`'s `webp` feature. The
//! library is built from the release source that `INFERGROUND_LIBWEBP_SRC` names (see
//! build.rs); without it this crate links nothing and [`LINKED`] is false.

/// The decoder is linked (the build was given the libwebp source).
pub const LINKED: bool = cfg!(dsimg_webp);

/// Why a decode failed.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// The decoder is not linked in this build.
    NotLinked,
    /// libwebp refused the data.
    Corrupt(String),
    /// More than `max_pixels` pixels.
    TooLarge { width: u32, height: u32 },
}

/// RGB samples, `width * height * 3` bytes.
pub struct Decoded {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

#[cfg(not(dsimg_webp))]
pub fn decode(_bytes: &[u8], _max_pixels: u64) -> Result<Decoded, Error> {
    Err(Error::NotLinked)
}

#[cfg(dsimg_webp)]
extern "C" {
    fn dsimg_webp_decode(
        data: *const u8,
        len: usize,
        max_pixels: u64,
        out: *mut *mut u8,
        width: *mut u32,
        height: *mut u32,
        message: *mut std::ffi::c_char,
        message_len: usize,
    ) -> i32;
    fn dsimg_webp_free(pixels: *mut u8);
}

/// Decode a WebP file (the first frame of an animation).
#[cfg(dsimg_webp)]
pub fn decode(bytes: &[u8], max_pixels: u64) -> Result<Decoded, Error> {
    let mut out = std::ptr::null_mut();
    let (mut width, mut height) = (0u32, 0u32);
    let mut message = [0 as std::ffi::c_char; 256];
    // SAFETY: the shim reads `len` bytes of `data`, writes the out-parameters and a
    // NUL-terminated message of at most `message_len` bytes, and on success hands over a
    // malloc'ed buffer of width * height * 3 bytes that dsimg_webp_free releases.
    let rc = unsafe {
        dsimg_webp_decode(bytes.as_ptr(), bytes.len(), max_pixels, &mut out, &mut width, &mut height, message.as_mut_ptr(), message.len())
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
    let len = width as usize * height as usize * 3;
    // SAFETY: rc 0: `out` holds `len` bytes, released right after the copy.
    let rgb = unsafe {
        let rgb = std::slice::from_raw_parts(out, len).to_vec();
        dsimg_webp_free(out);
        rgb
    };
    Ok(Decoded { width, height, rgb })
}
