//! Pillow 11.3.0 WebP path: `WebPImagePlugin.WebPImageFile` over `_webp.WebPAnimDecoder`, i.e.
//! libwebpdemux's `WebPAnimDecoderNew(data, NULL)` (MODE_RGBA, no threads), `GetInfo`,
//! `GetDemuxer` + `WebPDemuxGetChunk(.., "EXIF"/"XMP ", 1, ..)`, and the first `GetNext` frame,
//! called through dlopen on the venv's bundled libwebp 1.5.0. Pillow keeps the frame's RGB
//! bytes (mode "RGB" from rawmode "RGBX", or "RGBA" whose `convert("RGB")` drops alpha); both
//! give the same RGB.
//!
//! English-only code.

use super::{Libs, Native};
use std::ffi::c_void;

type R<T> = Result<T, String>;

const WEBP_DEMUX_ABI_VERSION: i32 = 0x0107;

pub fn accept(prefix: &[u8]) -> bool {
    prefix.starts_with(b"RIFF")
        && prefix.get(8..12) == Some(b"WEBP")
        && matches!(prefix.get(12..16), Some(b"VP8 ") | Some(b"VP8X") | Some(b"VP8L"))
}

#[repr(C)]
struct WebPData {
    bytes: *const u8,
    size: usize,
}

#[repr(C)]
struct AnimInfo {
    canvas_width: u32,
    canvas_height: u32,
    loop_count: u32,
    bgcolor: u32,
    frame_count: u32,
    pad: [u32; 4],
}

#[repr(C)]
struct ChunkIterator {
    chunk_num: i32,
    num_chunks: i32,
    chunk: WebPData,
    pad: [u32; 6],
    private_: *mut c_void,
}

pub struct WebpFns {
    new: unsafe extern "C" fn(*const WebPData, *const c_void, i32) -> *mut c_void,
    get_info: unsafe extern "C" fn(*const c_void, *mut AnimInfo) -> i32,
    get_next: unsafe extern "C" fn(*mut c_void, *mut *mut u8, *mut i32) -> i32,
    get_demuxer: unsafe extern "C" fn(*const c_void) -> *const c_void,
    delete: unsafe extern "C" fn(*mut c_void),
    get_chunk: unsafe extern "C" fn(*const c_void, *const u8, i32, *mut ChunkIterator) -> i32,
    release_chunk: unsafe extern "C" fn(*mut ChunkIterator),
}

unsafe impl Send for WebpFns {}
unsafe impl Sync for WebpFns {}

impl WebpFns {
    pub fn load(demux: *mut c_void) -> R<WebpFns> {
        unsafe {
            let sym = |n: &str| super::dlsym_checked(demux, n);
            Ok(WebpFns {
                new: std::mem::transmute::<*mut c_void, _>(sym("WebPAnimDecoderNewInternal")?),
                get_info: std::mem::transmute::<*mut c_void, _>(sym("WebPAnimDecoderGetInfo")?),
                get_next: std::mem::transmute::<*mut c_void, _>(sym("WebPAnimDecoderGetNext")?),
                get_demuxer: std::mem::transmute::<*mut c_void, _>(sym("WebPAnimDecoderGetDemuxer")?),
                delete: std::mem::transmute::<*mut c_void, _>(sym("WebPAnimDecoderDelete")?),
                get_chunk: std::mem::transmute::<*mut c_void, _>(sym("WebPDemuxGetChunk")?),
                release_chunk: std::mem::transmute::<*mut c_void, _>(sym("WebPDemuxReleaseChunkIterator")?),
            })
        }
    }
}

pub struct Opened<'a> {
    f: &'a WebpFns,
    dec: *mut c_void,
    _data: Vec<u8>,
    pub size: (u32, u32),
    pub exif: Option<Vec<u8>>,
    pub xmp: Option<Vec<u8>>,
}

impl Drop for Opened<'_> {
    fn drop(&mut self) {
        if !self.dec.is_null() {
            unsafe { (self.f.delete)(self.dec) };
        }
    }
}

/// `WebPImageFile._open`.
pub fn open<'a>(data: &[u8], libs: &'a Libs) -> R<Opened<'a>> {
    let f = libs.webp()?;
    // Pillow copies the bytes (WebPDataCopy); keep our own copy alive with the decoder.
    let copy = data.to_vec();
    let wd = WebPData { bytes: copy.as_ptr(), size: copy.len() };
    unsafe {
        let dec = (f.new)(&wd, std::ptr::null(), WEBP_DEMUX_ABI_VERSION);
        if dec.is_null() {
            return Err("could not create decoder object".into());
        }
        let mut o = Opened { f, dec, _data: copy, size: (0, 0), exif: None, xmp: None };
        let mut info: AnimInfo = std::mem::zeroed();
        if (f.get_info)(dec, &mut info) == 0 {
            return Err("could not create decoder object".into());
        }
        o.size = (info.canvas_width, info.canvas_height);
        let demux = (f.get_demuxer)(dec);
        let chunk = |fourcc: &[u8; 4]| -> Option<Vec<u8>> {
            let mut it: ChunkIterator = std::mem::zeroed();
            if (f.get_chunk)(demux, fourcc.as_ptr(), 1, &mut it) == 0 {
                return None;
            }
            let v = if it.chunk.size == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(it.chunk.bytes, it.chunk.size).to_vec()
            };
            (f.release_chunk)(&mut it);
            Some(v)
        };
        // `if exif:` / `if xmp:` -- empty chunks are not recorded
        o.exif = chunk(b"EXIF").filter(|v| !v.is_empty());
        o.xmp = chunk(b"XMP ").filter(|v| !v.is_empty());
        Ok(o)
    }
}

/// `WebPImageFile.load` for frame 0.
pub fn load(o: &Opened<'_>) -> R<Native> {
    let (w, h) = (o.size.0 as usize, o.size.1 as usize);
    unsafe {
        let mut buf: *mut u8 = std::ptr::null_mut();
        let mut ts: i32 = 0;
        if (o.f.get_next)(o.dec, &mut buf, &mut ts) == 0 {
            return Err("failed to read next frame".into());
        }
        let src = std::slice::from_raw_parts(buf, w * h * 4);
        let mut rgb = vec![0u8; w * h * 3];
        for (d, s) in rgb.chunks_exact_mut(3).zip(src.chunks_exact(4)) {
            d.copy_from_slice(&s[..3]);
        }
        Ok(Native::Rgb(rgb))
    }
}
