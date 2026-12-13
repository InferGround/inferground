//! Pillow 11.3.0 JPEG path: `JpegImagePlugin.JpegImageFile._open` (the Python marker walk that
//! decides mode / size / EXIF / XMP / MPF), `jpeg_factory`'s MPO test, `_read_dpi_from_exif`'s
//! side effects, and `JpegDecode.c` driving the venv's bundled libjpeg-turbo 3.1.1
//! (JPEG_LIB_VERSION 62) through dlopen, fed exactly as `ImageFile.load` feeds it (64 KiB reads,
//! suspending source manager).
//!
//! English-only code.

use super::tiff::{self, TVal};
use super::{Libs, Native};
use std::ffi::c_void;

type R<T> = Result<T, String>;

pub fn accept(prefix: &[u8]) -> bool {
    prefix.starts_with(b"\xff\xd8\xff")
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    L,
    Rgb,
    Cmyk,
}

/// What the Python open step produced.
pub struct Opened {
    pub mode: Option<Mode>,
    pub size: (u32, u32),
    pub exif: Option<Vec<u8>>,
    pub xmp: Option<Vec<u8>>,
    pub has_dpi: bool,
    pub mp: Option<Vec<u8>>,
    pub applist: Vec<(u8, Vec<u8>)>,
}

fn i16be(s: &[u8], o: usize) -> R<u32> {
    s.get(o..o + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as u32).ok_or_else(|| "struct.error".to_string())
}

struct Fp<'a> {
    d: &'a [u8],
    pos: usize,
}
impl<'a> Fp<'a> {
    fn read(&mut self, n: usize) -> &'a [u8] {
        let s = self.pos.min(self.d.len());
        let e = s.saturating_add(n).min(self.d.len());
        self.pos = e;
        &self.d[s..e]
    }
    fn safe_read(&mut self, n: i64) -> R<&'a [u8]> {
        if n <= 0 {
            return Ok(&self.d[0..0]);
        }
        let s = self.read(n as usize);
        if (s.len() as i64) < n {
            return Err("Truncated File Read".into());
        }
        Ok(s)
    }
    fn seg_len(&mut self) -> R<i64> {
        let b = self.read(2);
        Ok(i16be(b, 0)? as i64 - 2)
    }
}

fn is_marker(i: u32) -> bool {
    (0xFFC0..=0xFFFE).contains(&i)
}

/// `JpegImageFile._open`.
pub fn open(data: &[u8]) -> R<Opened> {
    let mut fp = Fp { d: data, pos: 0 };
    if !accept(fp.read(3)) {
        return Err("not a JPEG file".into());
    }
    let mut o = Opened { mode: None, size: (0, 0), exif: None, xmp: None, has_dpi: false, mp: None, applist: Vec::new() };
    let mut icclist: Vec<Vec<u8>> = Vec::new();
    let mut s: Vec<u8> = vec![0xff];
    loop {
        let i0 = *s.first().ok_or("IndexError")?;
        let i: u32;
        if i0 == 0xff {
            s.extend_from_slice(fp.read(1));
            i = i16be(&s, 0)?;
        } else {
            s = fp.read(1).to_vec();
            continue;
        }
        if is_marker(i) {
            match i {
                // SOF0-3, SOF5-7, SOF9-11, SOF13-15, DHP
                0xFFC0..=0xFFC3 | 0xFFC5..=0xFFC7 | 0xFFC9..=0xFFCB | 0xFFCD..=0xFFCF | 0xFFDE => {
                    let n = fp.seg_len()?;
                    let s2 = fp.safe_read(n)?;
                    o.size = (i16be(s2, 3)?, i16be(s2, 1)?);
                    let bits = *s2.first().ok_or("IndexError")?;
                    if bits != 8 {
                        return Err(format!("cannot handle {bits}-bit layers"));
                    }
                    let layers = *s2.get(5).ok_or("IndexError")?;
                    o.mode = Some(match layers {
                        1 => Mode::L,
                        3 => Mode::Rgb,
                        4 => Mode::Cmyk,
                        _ => return Err(format!("cannot handle {layers}-layer images")),
                    });
                    if !icclist.is_empty() {
                        icclist.sort();
                        // `self.icclist[0][13]`
                        icclist[0].get(13).ok_or("IndexError")?;
                        icclist.clear();
                    }
                    let mut k = 6;
                    while k < s2.len() {
                        if s2.len() < k + 3 {
                            return Err("IndexError".into());
                        }
                        k += 3;
                    }
                }
                0xFFC4 | 0xFFCC | 0xFFDA | 0xFFDC | 0xFFDD | 0xFFDF => {
                    let n = fp.seg_len()?;
                    fp.safe_read(n)?;
                }
                0xFFDB => {
                    let n = fp.seg_len()?;
                    let mut s2 = fp.safe_read(n)?;
                    while !s2.is_empty() {
                        let v = s2[0];
                        let precision = if v / 16 == 0 { 1 } else { 2 };
                        let qt_length = 1 + precision * 64;
                        if s2.len() < qt_length {
                            return Err("bad quantization table marker".into());
                        }
                        s2 = &s2[qt_length..];
                    }
                }
                0xFFE0..=0xFFEF => {
                    let n = fp.seg_len()?;
                    let s2 = fp.safe_read(n)?.to_vec();
                    app(&mut o, &mut icclist, i, &s2)?;
                    o.applist.push(((i & 15) as u8, s2));
                }
                0xFFFE => {
                    let n = fp.seg_len()?;
                    fp.safe_read(n)?;
                }
                _ => {} // no handler
            }
            if i == 0xFFDA {
                break;
            }
            s = fp.read(1).to_vec();
        } else if i == 0 || i == 0xFFFF {
            s = vec![0xff];
        } else if i == 0xFF00 {
            s = fp.read(1).to_vec();
        } else {
            return Err("no marker found".into());
        }
    }
    Ok(o)
}

fn app(o: &mut Opened, icclist: &mut Vec<Vec<u8>>, marker: u32, s: &[u8]) -> R<()> {
    if marker == 0xFFE0 && s.starts_with(b"JFIF") {
        i16be(s, 5)?;
        // try: unit = s[7]; density = i16(s, 8), i16(s, 10) / except Exception: pass
        if let (Some(&unit), Ok(_), Ok(_)) = (s.get(7), i16be(s, 8), i16be(s, 10)) {
            if unit == 1 || unit == 2 {
                o.has_dpi = true;
            }
        }
    } else if marker == 0xFFE1 && s.starts_with(b"Exif\0\0") {
        match &mut o.exif {
            Some(e) => e.extend_from_slice(&s[6..]),
            None => o.exif = Some(s.to_vec()),
        }
    } else if marker == 0xFFE1 && s.starts_with(b"http://ns.adobe.com/xap/1.0/\x00") {
        let i = s.iter().position(|&b| b == 0).unwrap();
        o.xmp = Some(s[i + 1..].to_vec());
    } else if marker == 0xFFE2 && s.starts_with(b"FPXR\0") {
    } else if marker == 0xFFE2 && s.starts_with(b"ICC_PROFILE\0") {
        icclist.push(s.to_vec());
    } else if marker == 0xFFED && s.starts_with(b"Photoshop 3.0\x00") {
        let mut off = 14usize;
        while s.get(off..off + 4) == Some(b"8BIM") {
            off += 4;
            let Ok(code) = i16be(s, off) else { break };
            off += 2;
            let name_len = *s.get(off).ok_or("IndexError")? as usize;
            off += 1 + name_len;
            off += off & 1;
            let Some(b) = s.get(off..off + 4) else { break };
            let size = u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize;
            off += 4;
            let data = s.get(off.min(s.len())..off.saturating_add(size).min(s.len())).unwrap_or(&[]);
            if code == 0x03ED && data.len() < 14 {
                break; // struct.error while reading ResolutionInfo
            }
            off += size;
            off += off & 1;
        }
    } else if marker == 0xFFEE && s.starts_with(b"Adobe") {
        i16be(s, 5)?;
    } else if marker == 0xFFE2 && s.starts_with(b"MPF\0") {
        o.mp = Some(s[4..].to_vec());
    }
    Ok(())
}

/// The part of `jpeg_factory` that matters: Ok(true) = it becomes an MPO (format "MPO"),
/// Ok(false) = it stays a JPEG, Err = the open fails.
pub fn is_mpo(o: &Opened) -> R<bool> {
    let Some(data) = &o.mp else { return Ok(false) };
    let head = &data[..data.len().min(8)];
    let big = head.starts_with(b"\x4d\x4d\x00\x2a");
    let mut ifd = match tiff::Ifd::new(head) {
        Ok(i) => i,
        Err(_) => return Ok(false), // SyntaxError -> warning, JPEG
    };
    ifd.load(data);
    let Some(quant) = ifd.get(0xB001) else { return Ok(false) };
    let quant = match quant {
        TVal::Int(q) => q,
        _ => return Ok(false), // TypeError in range() / comparison
    };
    if quant > 0 {
        let raw = match ifd.get(0xB002) {
            None => return Ok(false), // KeyError -> SyntaxError
            Some(TVal::Bytes(b)) => b,
            Some(_) => return Ok(false), // TypeError
        };
        for e in 0..quant as usize {
            let off = e * 16;
            let Some(b) = raw.get(off..off + 16) else {
                return Err("struct.error in MP entries".into());
            };
            let attr = if big {
                u32::from_be_bytes([b[0], b[1], b[2], b[3]])
            } else {
                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            };
            if (attr >> 24) & 7 != 0 {
                return Ok(false); // SyntaxError (unsupported picture format) -> JPEG
            }
        }
    }
    if quant > 1 {
        for (seg, content) in &o.applist {
            if *seg == 1 && content.windows(16).any(|w| w == b" hdrgm:Version=\"") {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    Ok(false)
}

// ---------------------------------------------------------------------------------------------
// libjpeg-turbo 3.1.1 (JPEG_LIB_VERSION 62) ABI, x86_64. Offsets measured with gcc against the
// release's jpeglib.h / jmorecfg.h; jpeg_CreateDecompress verifies the struct size.

const SIZEOF_DECOMPRESS: usize = 632;
const SIZEOF_ERR: usize = 168;
const OFF_ERR: usize = 0;
const OFF_SRC: usize = 40;
const OFF_OUT_COLOR_SPACE: usize = 64;
const OFF_OUTPUT_WIDTH: usize = 136;
const OFF_OUTPUT_COMPONENTS: usize = 148;
const ERR_ERROR_EXIT: usize = 0;
const ERR_OUTPUT_MESSAGE: usize = 16;
const ERR_MSG_CODE: usize = 40;
const JCS_GRAYSCALE: i32 = 1;
const JCS_CMYK: i32 = 4;
const JCS_EXT_RGBX: i32 = 7;
const JPEG_SUSPENDED: i32 = 0;
const JPEG_HEADER_TABLES_ONLY: i32 = 2;

#[repr(C)]
struct SourceMgr {
    next_input_byte: *const u8,
    bytes_in_buffer: usize,
    init_source: extern "C-unwind" fn(*mut c_void),
    fill_input_buffer: extern "C-unwind" fn(*mut c_void) -> i32,
    skip_input_data: extern "C-unwind" fn(*mut c_void, i64),
    resync_to_restart: *const c_void,
    term_source: extern "C-unwind" fn(*mut c_void),
    // JPEGSOURCE.skip
    skip: i64,
}

pub struct JpegFns {
    std_error: unsafe extern "C-unwind" fn(*mut c_void) -> *mut c_void,
    create: unsafe extern "C-unwind" fn(*mut c_void, i32, usize),
    destroy: unsafe extern "C-unwind" fn(*mut c_void),
    read_header: unsafe extern "C-unwind" fn(*mut c_void, i32) -> i32,
    start: unsafe extern "C-unwind" fn(*mut c_void) -> i32,
    read_scanlines: unsafe extern "C-unwind" fn(*mut c_void, *mut *mut u8, u32) -> u32,
    finish: unsafe extern "C-unwind" fn(*mut c_void) -> i32,
    resync: *const c_void,
}

unsafe impl Send for JpegFns {}
unsafe impl Sync for JpegFns {}

impl JpegFns {
    pub fn load(h: *mut c_void) -> R<JpegFns> {
        unsafe {
            let sym = |n: &str| super::dlsym_checked(h, n);
            Ok(JpegFns {
                std_error: std::mem::transmute::<*mut c_void, _>(sym("jpeg_std_error")?),
                create: std::mem::transmute::<*mut c_void, _>(sym("jpeg_CreateDecompress")?),
                destroy: std::mem::transmute::<*mut c_void, _>(sym("jpeg_destroy_decompress")?),
                read_header: std::mem::transmute::<*mut c_void, _>(sym("jpeg_read_header")?),
                start: std::mem::transmute::<*mut c_void, _>(sym("jpeg_start_decompress")?),
                read_scanlines: std::mem::transmute::<*mut c_void, _>(sym("jpeg_read_scanlines")?),
                finish: std::mem::transmute::<*mut c_void, _>(sym("jpeg_finish_decompress")?),
                resync: sym("jpeg_resync_to_restart")?,
            })
        }
    }
}

/// Unwind payload used to leave libjpeg from `error_exit` (Pillow longjmps).
struct JpegAbort;

extern "C-unwind" fn error_exit(_cinfo: *mut c_void) {
    std::panic::resume_unwind(Box::new(JpegAbort));
}
extern "C-unwind" fn output_message(_cinfo: *mut c_void) {}
extern "C-unwind" fn stub(_cinfo: *mut c_void) {}
extern "C-unwind" fn fill_input_buffer(_cinfo: *mut c_void) -> i32 {
    0
}
extern "C-unwind" fn skip_input_data(cinfo: *mut c_void, num_bytes: i64) {
    unsafe {
        let src = *((cinfo as *mut u8).add(OFF_SRC) as *mut *mut SourceMgr);
        skip_impl(&mut *src, num_bytes);
    }
}
fn skip_impl(src: &mut SourceMgr, num_bytes: i64) {
    if num_bytes > src.bytes_in_buffer as i64 {
        src.skip = num_bytes - src.bytes_in_buffer as i64;
        src.next_input_byte = unsafe { src.next_input_byte.add(src.bytes_in_buffer) };
        src.bytes_in_buffer = 0;
    } else {
        src.bytes_in_buffer -= num_bytes as usize;
        src.next_input_byte = unsafe { src.next_input_byte.add(num_bytes as usize) };
        src.skip = 0;
    }
}

struct Decoder<'f> {
    f: &'f JpegFns,
    cinfo: Vec<u64>,
    err: Vec<u64>,
    src: Box<SourceMgr>,
    state: u32,
    created: bool,
    y: usize,
    xsize: usize,
    ysize: usize,
    out_cs: i32,
    comps: usize,
    row: Vec<u8>,
}

enum Step {
    Consumed(usize),
    Done,
    Broken(i32),
}

impl<'f> Decoder<'f> {
    fn cptr(&mut self) -> *mut c_void {
        self.cinfo.as_mut_ptr() as *mut c_void
    }

    fn destroy(&mut self) {
        if self.created {
            let p = self.cptr();
            let f = self.f.destroy;
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { f(p) }));
            self.created = false;
        }
    }

    /// `ImagingJpegDecode` for one buffer. Writes finished rows into `img`.
    fn decode(&mut self, buf: &[u8], img: &mut Native) -> Step {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.decode_inner(buf, img)));
        match r {
            Ok(s) => s,
            Err(p) => {
                if p.downcast_ref::<JpegAbort>().is_none() {
                    std::panic::resume_unwind(p);
                }
                let code = unsafe { *((self.err.as_ptr() as *const u8).add(ERR_MSG_CODE) as *const i32) };
                self.destroy();
                Step::Broken(code)
            }
        }
    }

    fn decode_inner(&mut self, buf: &[u8], img: &mut Native) -> Step {
        let f = self.f;
        unsafe {
            let c = self.cptr();
            if self.state == 0 {
                let e = self.err.as_mut_ptr() as *mut c_void;
                (f.std_error)(e);
                *((e as *mut u8).add(ERR_ERROR_EXIT) as *mut extern "C-unwind" fn(*mut c_void)) = error_exit;
                *((e as *mut u8).add(ERR_OUTPUT_MESSAGE) as *mut extern "C-unwind" fn(*mut c_void)) = output_message;
                *((c as *mut u8).add(OFF_ERR) as *mut *mut c_void) = e;
                (f.create)(c, 62, SIZEOF_DECOMPRESS);
                self.created = true;
                self.src.init_source = stub;
                self.src.fill_input_buffer = fill_input_buffer;
                self.src.skip_input_data = skip_input_data;
                self.src.resync_to_restart = f.resync;
                self.src.term_source = stub;
                self.src.bytes_in_buffer = 0;
                self.src.skip = 0;
                *((c as *mut u8).add(OFF_SRC) as *mut *mut SourceMgr) = &mut *self.src;
                self.state = 1;
            }
            self.src.next_input_byte = buf.as_ptr();
            self.src.bytes_in_buffer = buf.len();
            if self.src.skip > 0 {
                let sk = self.src.skip;
                skip_impl(&mut self.src, sk);
                if self.src.skip > 0 {
                    return Step::Consumed(self.src.next_input_byte.offset_from(buf.as_ptr()) as usize);
                }
            }
            if self.state == 1 {
                let mut ok;
                loop {
                    ok = (f.read_header)(c, 0);
                    if ok != JPEG_HEADER_TABLES_ONLY {
                        break;
                    }
                }
                if ok == JPEG_SUSPENDED {
                    return Step::Consumed(self.src.next_input_byte.offset_from(buf.as_ptr()) as usize);
                }
                *((c as *mut u8).add(OFF_OUT_COLOR_SPACE) as *mut i32) = self.out_cs;
                self.state = 2;
            }
            if self.state == 2 {
                if (f.start)(c) == 0 {
                    return Step::Consumed(self.src.next_input_byte.offset_from(buf.as_ptr()) as usize);
                }
                let ow = *((c as *const u8).add(OFF_OUTPUT_WIDTH) as *const u32) as usize;
                let oc = *((c as *const u8).add(OFF_OUTPUT_COMPONENTS) as *const i32) as usize;
                if ow != self.xsize || oc != self.comps {
                    // Pillow would write past (or read stale bytes of) its row buffer here.
                    panic_free_abort();
                }
                self.state = 3;
            }
            if self.state == 3 {
                while self.y < self.ysize {
                    let mut rp = self.row.as_mut_ptr();
                    let ok = (f.read_scanlines)(c, &mut rp, 1);
                    if ok != 1 {
                        return Step::Consumed(self.src.next_input_byte.offset_from(buf.as_ptr()) as usize);
                    }
                    store_row(img, self.y, self.xsize, self.comps, &self.row);
                    self.y += 1;
                }
                self.state = 4;
            }
            if self.state == 4 {
                if (f.finish)(c) == 0 && self.y < self.ysize {
                    return Step::Consumed(self.src.next_input_byte.offset_from(buf.as_ptr()) as usize);
                }
                (f.destroy)(c);
                self.created = false;
                return Step::Done;
            }
            Step::Consumed(self.src.next_input_byte.offset_from(buf.as_ptr()) as usize)
        }
    }
}

fn panic_free_abort() -> ! {
    std::panic::resume_unwind(Box::new(SizeMismatch));
}
struct SizeMismatch;

fn store_row(img: &mut Native, y: usize, w: usize, comps: usize, row: &[u8]) {
    match img {
        Native::Gray(g) => g[y * w..(y + 1) * w].copy_from_slice(&row[..w]),
        Native::Rgb(p) => {
            for x in 0..w {
                p[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&row[x * comps..x * comps + 3]);
            }
        }
        Native::Cmyk(p) => {
            // rawmode "CMYK;I": inverted bytes
            for (d, s) in p[y * w * 4..(y + 1) * w * 4].iter_mut().zip(&row[..w * 4]) {
                *d = !*s;
            }
        }
        _ => unreachable!(),
    }
}

/// `ImageFile.load` for the JPEG tile: decode with libjpeg the way Pillow does.
pub fn load(data: &[u8], o: &Opened, libs: &Libs) -> R<Native> {
    let f = libs.jpeg()?;
    let mode = o.mode.ok_or("no mode")?;
    let (w, h) = (o.size.0 as usize, o.size.1 as usize);
    let (out_cs, comps, mut img) = match mode {
        Mode::L => (JCS_GRAYSCALE, 1, Native::Gray(vec![0; w * h])),
        Mode::Rgb => (JCS_EXT_RGBX, 4, Native::Rgb(vec![0; w * h * 3])),
        Mode::Cmyk => (JCS_CMYK, 4, Native::Cmyk(vec![0; w * h * 4])),
    };
    let _ = SIZEOF_ERR;
    let mut dec = Decoder {
        f,
        cinfo: vec![0u64; SIZEOF_DECOMPRESS.div_ceil(8)],
        err: vec![0u64; SIZEOF_ERR.div_ceil(8) + 8],
        src: Box::new(SourceMgr {
            next_input_byte: std::ptr::null(),
            bytes_in_buffer: 0,
            init_source: stub,
            fill_input_buffer,
            skip_input_data,
            resync_to_restart: std::ptr::null(),
            term_source: stub,
            skip: 0,
        }),
        state: 0,
        created: false,
        y: 0,
        xsize: w,
        ysize: h,
        out_cs,
        comps,
        row: vec![0u8; w * comps + 64],
    };
    // The read loop of ImageFile.load: tile offset 0, decodermaxblock 65536.
    let mut pos = 0usize;
    let mut b: Vec<u8> = Vec::new();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> R<()> {
        loop {
            let e = (pos + 65536).min(data.len());
            let s = &data[pos..e];
            pos = e;
            if s.is_empty() {
                return Err(format!("image file is truncated ({} bytes not processed)", b.len()));
            }
            b.extend_from_slice(s);
            match dec.decode(&b, &mut img) {
                Step::Consumed(n) => {
                    b.drain(..n);
                }
                Step::Done => return Ok(()),
                Step::Broken(code) => return Err(format!("broken data stream (libjpeg msg {code})")),
            }
        }
    }));
    dec.destroy();
    match res {
        Ok(r) => r?,
        Err(p) => {
            if p.downcast_ref::<SizeMismatch>().is_some() {
                return Err("libjpeg output geometry differs from the SOF Pillow parsed".into());
            }
            std::panic::resume_unwind(p);
        }
    }
    Ok(img)
}
