//! SGLang 0.5.23 fl2va key-frame host preparation, ported for byte-identical results without a
//! Python interpreter (R3 G2 C-b image part).
//!
//! What SGLang does per key-frame image (`minimax_h3/canvas.py`, `material_io.py`,
//! `stages/text_encoding.py`), and where each step lives here:
//!
//! 1. `Image.open(path)` (Pillow 11.3.0), format must be JPEG / PNG / WEBP, size checks and the
//!    decompression-bomb limit (error above 2 * `Image.MAX_IMAGE_PIXELS`): [`load_display_rgb`].
//!    Decoders: [`png`] (pure Rust, zlib's inflate ported in [`zinflate`]), [`jpeg`] (Pillow's
//!    Python marker walk + the venv's libjpeg-turbo through dlopen) and [`webp`] (the venv's
//!    libwebp / libwebpdemux through dlopen).
//! 2. `ImageOps.exif_transpose`: EXIF Orientation from JPEG APP1 / PNG eXIf or text chunks /
//!    WebP EXIF, else XMP `tiff:Orientation`, with Pillow's TIFF value types ([`tiff`]), the
//!    eight transposes, and the EXIF rewrite after a transpose (`Exif.tobytes()`, which can
//!    raise on malformed tags: [`exif_write`]).
//! 3. `convert("RGB")` for every mode those decoders produce ([`Native::to_rgb`]).
//! 4. Key frame 0: `minimax_h3_stretch_keyframe_canvas` (identity, else LANCZOS to the canvas);
//!    later key frames: `minimax_h3_prepare_keyframe_canvas(allow_upscale=True)` (identity, else
//!    `minimax_h3_cover_crop_plan` + LANCZOS + crop) -- Pillow's `Resample.c` 8-bit path.
//! 5. `processor.image_processor(images=...)` (transformers 5.19 `Qwen2VLImageProcessor`,
//!    torchvision backend): `pixel_values` [patches, 1536] fp32 and `image_grid_thw`
//!    ([`qwen_pixel_values`]). Its `smart_resize` is the identity for every canvas of at least
//!    65,536 pixels (all fl2va canvases with short edge >= 256); otherwise the image is resized with
//!    torchvision's antialiased bicubic on uint8 ([`tv_bicubic`], R3 G8a: ref2va reference images).
//!
//! English-only code.

mod exif_write;
pub mod tv_bicubic;
mod jpeg;
mod png;
mod tiff;
mod tiff_tags;
mod webp;
pub mod zinflate;

use std::ffi::{c_char, c_int, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// `Image.MAX_IMAGE_PIXELS` (Pillow 11.3.0 default); open fails above twice this.
pub const MAX_IMAGE_PIXELS: u64 = 1024 * 1024 * 1024 / 4 / 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// SGLang: "MiniMax H3 image material uses an unsupported format" (or not an image Pillow
    /// can identify as JPEG / PNG / WebP).
    Unsupported,
    /// SGLang: "MiniMax H3 image material is invalid" (Pillow raised while opening / loading /
    /// transposing / converting).
    Invalid,
    /// A step SGLang can do that this port deliberately does not reproduce.
    NotPorted,
    /// The bundled native libraries could not be loaded.
    Library,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageError {
    pub kind: ErrorKind,
    pub reason: String,
}

impl std::fmt::Display for ImageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.reason)
    }
}
impl std::error::Error for ImageError {}

fn invalid(r: impl Into<String>) -> ImageError {
    ImageError { kind: ErrorKind::Invalid, reason: r.into() }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    Jpeg,
    Png,
    Webp,
}

impl ImageFormat {
    pub fn pillow_name(self) -> &'static str {
        match self {
            ImageFormat::Jpeg => "JPEG",
            ImageFormat::Png => "PNG",
            ImageFormat::Webp => "WEBP",
        }
    }
}

/// Packed 8-bit RGB, row-major (what `Image.tobytes()` gives for mode "RGB").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// A Python value in an image's `info` dict (only the shapes the PNG path can produce).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Val {
    Int(i64),
    Bool(bool),
    Bytes(Vec<u8>),
    Str(String),
    Tuple(Vec<i64>),
}

impl Val {
    fn truthy(&self) -> bool {
        match self {
            Val::Int(i) => *i != 0,
            Val::Bool(b) => *b,
            Val::Bytes(b) => !b.is_empty(),
            Val::Str(s) => !s.is_empty(),
            Val::Tuple(t) => !t.is_empty(),
        }
    }
}

/// A decoded image in Pillow's mode semantics, before `convert("RGB")`.
pub(crate) enum Native {
    /// "1" (0 / 255), "L", and "LA" (alpha dropped: `convert("RGB")` ignores it).
    Gray(Vec<u8>),
    /// "I;16"
    Gray16(Vec<u16>),
    /// "RGB", and "RGBA" (alpha dropped).
    Rgb(Vec<u8>),
    /// "P": indices + the 256-entry RGB palette (unset entries are black).
    Pal { idx: Vec<u8>, palette: [u8; 768] },
    /// "CMYK" after the "CMYK;I" unpacker (bytes already inverted).
    Cmyk(Vec<u8>),
}

impl Native {
    /// Pillow's `Convert.c` to "RGB": l2rgb / bit2rgb / la2rgb, I16_RGB, p2rgb, rgba2rgb,
    /// cmyk2rgb.
    fn to_rgb(&self) -> Vec<u8> {
        match self {
            Native::Gray(g) => {
                let mut o = Vec::with_capacity(g.len() * 3);
                for &v in g {
                    o.extend_from_slice(&[v, v, v]);
                }
                o
            }
            Native::Gray16(g) => {
                let mut o = Vec::with_capacity(g.len() * 3);
                for &v in g {
                    let b = if v >> 8 == 0 { v as u8 } else { 255 };
                    o.extend_from_slice(&[b, b, b]);
                }
                o
            }
            Native::Rgb(p) => p.clone(),
            Native::Pal { idx, palette } => {
                let mut o = Vec::with_capacity(idx.len() * 3);
                for &i in idx {
                    let i = i as usize * 3;
                    o.extend_from_slice(&palette[i..i + 3]);
                }
                o
            }
            Native::Cmyk(p) => {
                let mut o = Vec::with_capacity(p.len() / 4 * 3);
                let clip8 = |v: i32| v.clamp(0, 255) as u8;
                let muldiv255 = |a: i32, b: i32| {
                    let t = a * b + 128;
                    ((t >> 8) + t) >> 8
                };
                for px in p.chunks_exact(4) {
                    let nk = 255 - px[3] as i32;
                    o.push(clip8(nk - muldiv255(px[0] as i32, nk)));
                    o.push(clip8(nk - muldiv255(px[1] as i32, nk)));
                    o.push(clip8(nk - muldiv255(px[2] as i32, nk)));
                }
                o
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Bundled native libraries (dlopen, same pattern as sgl_numa).

extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;

fn dlopen_path(p: &Path) -> Result<*mut c_void, String> {
    let c = CString::new(p.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
    let h = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
    if h.is_null() {
        let e = unsafe { dlerror() };
        let msg = if e.is_null() { String::new() } else { unsafe { std::ffi::CStr::from_ptr(e) }.to_string_lossy().into_owned() };
        return Err(format!("dlopen {} failed: {msg}", p.display()));
    }
    Ok(h)
}

pub(crate) fn dlsym_checked(h: *mut c_void, name: &str) -> Result<*mut c_void, String> {
    let c = CString::new(name).unwrap();
    let p = unsafe { dlsym(h, c.as_ptr()) };
    if p.is_null() {
        return Err(format!("dlsym {name} failed"));
    }
    Ok(p)
}

/// The Pillow wheel's bundled libraries (`site-packages/pillow.libs`): libjpeg-turbo 3.1.1
/// (`libjpeg-*.so.62*`) and libwebp 1.5.0 (`libsharpyuv-*`, `libwebp-*.so.7*`,
/// `libwebpdemux-*.so.2*`). Loaded lazily, once.
pub struct Libs {
    dir: PathBuf,
    jpeg: OnceLock<Result<jpeg::JpegFns, String>>,
    webp: OnceLock<Result<webp::WebpFns, String>>,
}

impl Libs {
    pub fn new(dir: impl Into<PathBuf>) -> Libs {
        Libs { dir: dir.into(), jpeg: OnceLock::new(), webp: OnceLock::new() }
    }

    /// From `IG_MXH3_PILLOW_LIBS` (a `pillow.libs` directory).
    pub fn from_env() -> Result<Libs, ImageError> {
        match std::env::var_os("IG_MXH3_PILLOW_LIBS") {
            Some(d) => Ok(Libs::new(d)),
            None => Err(ImageError { kind: ErrorKind::Library, reason: "IG_MXH3_PILLOW_LIBS is not set".into() }),
        }
    }

    fn find(&self, prefix: &str, so: &str) -> Result<PathBuf, String> {
        let rd = std::fs::read_dir(&self.dir).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        let mut hits: Vec<PathBuf> = rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                n.starts_with(prefix) && n.contains(so)
            })
            .collect();
        hits.sort();
        match hits.len() {
            1 => Ok(hits.remove(0)),
            0 => Err(format!("no {prefix}*{so}* in {}", self.dir.display())),
            _ => Err(format!("several {prefix}*{so}* in {}", self.dir.display())),
        }
    }

    fn jpeg(&self) -> Result<&jpeg::JpegFns, String> {
        self.jpeg
            .get_or_init(|| {
                let p = self.find("libjpeg-", ".so.62")?;
                jpeg::JpegFns::load(dlopen_path(&p)?)
            })
            .as_ref()
            .map_err(|e| e.clone())
    }

    fn webp(&self) -> Result<&webp::WebpFns, String> {
        self.webp
            .get_or_init(|| {
                dlopen_path(&self.find("libsharpyuv-", ".so.0")?)?;
                dlopen_path(&self.find("libwebp-", ".so.7")?)?;
                let d = dlopen_path(&self.find("libwebpdemux-", ".so.2")?)?;
                webp::WebpFns::load(d)
            })
            .as_ref()
            .map_err(|e| e.clone())
    }
}

// ---------------------------------------------------------------------------------------------
// EXIF orientation (`Image.getexif` + `ImageOps.exif_transpose`).

/// `re.search(rb'tiff:Orientation(="|>)([0-9])', xmp)` -> int(group 2).
fn xmp_orientation(x: &[u8]) -> Option<i64> {
    let pat = b"tiff:Orientation";
    let mut i = 0;
    while i + pat.len() + 2 <= x.len() {
        if &x[i..i + pat.len()] == pat {
            let r = &x[i + pat.len()..];
            if r.len() >= 3 && &r[..2] == b"=\"" && r[2].is_ascii_digit() {
                return Some((r[2] - b'0') as i64);
            }
            if r.len() >= 2 && r[0] == b'>' && r[1].is_ascii_digit() {
                return Some((r[1] - b'0') as i64);
            }
        }
        i += 1;
    }
    None
}

/// `bytes.fromhex(s)` (skips ASCII whitespace between byte pairs).
fn fromhex(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let hv = |c: u8| (c as char).to_digit(16);
    loop {
        while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            i += 1;
        }
        if i >= b.len() {
            return Some(out);
        }
        if !b[i].is_ascii() {
            return None;
        }
        let hi = hv(b[i])?;
        let lo = b.get(i + 1).filter(|c| c.is_ascii()).and_then(|&c| hv(c))?;
        out.push((hi * 16 + lo) as u8);
        i += 2;
    }
}

/// The state `Image.getexif()` leaves: orientation value (if the tag exists) and whether the
/// load raised (JPEG's open-time `_read_dpi_from_exif` swallows that).
struct ExifResult {
    /// Some(method 2..8) when the lookup hits; None = no transpose.
    method: Option<u8>,
}

/// What `Exif.load` received (info["exif"] or the decoded raw profile), None when neither key
/// exists. `exif_transpose` rewrites it with `Exif.tobytes()` after a transpose.
type ExifSource = Option<Vec<u8>>;

/// `Image.getexif()` then the method lookup. `exif`: info["exif"]; `raw_profile`: info["Raw
/// profile type exif"]; `xml_xmp`: info["XML:com.adobe.xmp"]; `xmp`: info["xmp"].
fn getexif_method(
    exif: Option<&Val>,
    raw_profile: Option<&Val>,
    xml_xmp: Option<&Val>,
    xmp: Option<&[u8]>,
) -> Result<(ExifResult, ExifSource), String> {
    let mut exif_info: Option<Vec<u8>> = None;
    match exif {
        Some(Val::Bytes(b)) => exif_info = Some(b.clone()),
        Some(Val::Str(s)) => {
            if !s.is_empty() {
                return Err("TypeError: str exif".into());
            }
            exif_info = Some(Vec::new());
        }
        Some(_) => return Err("unexpected exif value".into()),
        None => {
            if let Some(rp) = raw_profile {
                let Val::Str(s) = rp else { return Err("unexpected raw profile value".into()) };
                let joined: String = s.split('\n').skip(3).collect::<Vec<_>>().concat();
                exif_info = Some(fromhex(&joined).ok_or("ValueError: fromhex")?);
            }
        }
    }
    let ifd = match &exif_info {
        Some(d) => tiff::exif_load(d).map_err(|e| format!("exif load: {e:?}"))?,
        None => None,
    };
    Ok((exif_method_from(ifd.as_ref(), xml_xmp, xmp)?, exif_info))
}

fn exif_method_from(ifd: Option<&tiff::Ifd>, xml_xmp: Option<&Val>, xmp: Option<&[u8]>) -> Result<ExifResult, String> {
    if let Some(ifd) = ifd {
        if ifd.contains(0x0112) {
            let v = ifd.get(0x0112).ok_or("orientation decode")?;
            return Ok(ExifResult { method: tiff::orientation_method(&v) });
        }
    }
    // XMP: info["XML:com.adobe.xmp"] if truthy, else info["xmp"]
    let src: Option<Vec<u8>> = match xml_xmp {
        Some(v) if v.truthy() => match v {
            Val::Str(s) => Some(s.as_bytes().to_vec()),
            Val::Bytes(b) => Some(b.clone()),
            _ => None,
        },
        _ => xmp.filter(|x| !x.is_empty()).map(|x| x.to_vec()),
    };
    let o = src.as_deref().and_then(xmp_orientation);
    Ok(ExifResult { method: o.and_then(|k| if (2..=8).contains(&k) { Some(k as u8) } else { None }) })
}

/// Pillow's `Image.transpose` for the exif_transpose methods on packed RGB.
fn transpose(img: &RgbImage, method: u8) -> RgbImage {
    let (w, h) = (img.width, img.height);
    let swap = matches!(method, 5..=8);
    let (ow, oh) = if swap { (h, w) } else { (w, h) };
    let mut out = vec![0u8; ow * oh * 3];
    for y in 0..oh {
        for x in 0..ow {
            let (sx, sy) = match method {
                2 => (w - 1 - x, y),                 // FLIP_LEFT_RIGHT
                3 => (w - 1 - x, h - 1 - y),         // ROTATE_180
                4 => (x, h - 1 - y),                 // FLIP_TOP_BOTTOM
                5 => (y, x),                         // TRANSPOSE
                6 => (y, h - 1 - x),                 // ROTATE_270
                7 => (w - 1 - y, h - 1 - x),         // TRANSVERSE
                8 => (w - 1 - y, x),                 // ROTATE_90
                _ => (x, y),
            };
            let s = (sy * w + sx) * 3;
            let d = (y * ow + x) * 3;
            out[d..d + 3].copy_from_slice(&img.data[s..s + 3]);
        }
    }
    RgbImage { width: ow, height: oh, data: out }
}

/// One opened, loaded, EXIF-transposed and RGB-converted image.
#[derive(Clone, Debug)]
pub struct LoadedImage {
    pub format: ImageFormat,
    /// `image.size` right after `Image.open`.
    pub coded_width: usize,
    pub coded_height: usize,
    /// The applied exif_transpose method (1 = none, 2..8 = Orientation value).
    pub orientation: u8,
    /// `exif_transpose(image).convert("RGB")`.
    pub image: RgbImage,
}

fn size_checks(w: u32, h: u32) -> Result<(), ImageError> {
    if w == 0 || h == 0 {
        return Err(invalid("not identified by this driver (empty size)"));
    }
    let px = (w as u64).max(1) * (h as u64).max(1);
    if px > 2 * MAX_IMAGE_PIXELS {
        return Err(invalid(format!("Image size ({px} pixels) exceeds limit of {} pixels", 2 * MAX_IMAGE_PIXELS)));
    }
    Ok(())
}

/// `Image.open(bytes)` + `ImageOps.exif_transpose` + `convert("RGB")`, with Pillow 11.3.0's
/// accept / reject decisions for JPEG, PNG and WebP. Any other content is `Unsupported`.
pub fn load_display_rgb(data: &[u8], libs: &Libs) -> Result<LoadedImage, ImageError> {
    let prefix = &data[..data.len().min(16)];
    let (format, w, h, native, method, exif_src) = if jpeg::accept(prefix) {
        let o = jpeg::open(data).map_err(invalid)?;
        // `_read_dpi_from_exif` (inside _open): getexif may raise and be swallowed, which
        // leaves an empty, "loaded" Exif behind (no XMP fallback either).
        let mut cached: Option<ExifResult> = None;
        if !o.has_dpi {
            if let Some(ex) = &o.exif {
                match tiff::exif_load(ex) {
                    Err(_) => cached = Some(ExifResult { method: None }),
                    Ok(ifd) => {
                        if let Some(ifd) = &ifd {
                            if ifd.contains(0x0128) {
                                if let Some(xr) = ifd.get(0x011A) {
                                    let index_error = match &xr {
                                        tiff::TVal::Bytes(b) => b.len() < 2,
                                        tiff::TVal::Str(s) => {
                                            let c: Vec<char> = s.chars().collect();
                                            c.is_empty() || (c.len() == 1 && c[0].is_ascii_digit())
                                        }
                                        _ => false,
                                    };
                                    if index_error {
                                        return Err(invalid("IndexError in _read_dpi_from_exif"));
                                    }
                                }
                            }
                        }
                        let xmpv = o.xmp.as_deref();
                        cached = Some(exif_method_from(ifd.as_ref(), None, xmpv).map_err(invalid)?);
                    }
                }
            }
        }
        if o.mode.is_none() {
            return Err(invalid("not identified by this driver (no SOF)"));
        }
        size_checks(o.size.0, o.size.1)?;
        if jpeg::is_mpo(&o).map_err(invalid)? {
            return Err(ImageError { kind: ErrorKind::Unsupported, reason: "MPO".into() });
        }
        let native = jpeg::load(data, &o, libs).map_err(|e| {
            if e.starts_with("dlopen") || e.starts_with("dlsym") || e.starts_with("no libjpeg") {
                ImageError { kind: ErrorKind::Library, reason: e }
            } else {
                invalid(e)
            }
        })?;
        let r = match cached {
            Some(c) => c,
            None => {
                let ex = o.exif.clone().map(Val::Bytes);
                getexif_method(ex.as_ref(), None, None, o.xmp.as_deref()).map_err(invalid)?.0
            }
        };
        (ImageFormat::Jpeg, o.size.0, o.size.1, native, r.method, o.exif.clone())
    } else if png::accept(prefix) {
        let o = png::open(data).map_err(invalid)?;
        let mode = o.mode.ok_or_else(|| invalid("not identified by this driver (no mode)"))?;
        let (w, h) = o.size;
        size_checks(w, h)?;
        let (native, info) = png::load(o).map_err(invalid)?;
        let xmpb = match info.get("xmp") {
            Some(Val::Bytes(b)) => Some(b.clone()),
            _ => None,
        };
        let (r, src) = getexif_method(info.get("exif"), info.get("Raw profile type exif"), info.get("XML:com.adobe.xmp"), xmpb.as_deref())
            .map_err(invalid)?;
        // convert("RGB"): L and P go through the transparency colour conversion, where a str
        // (from a text chunk named "transparency") fails in putpixel; RGB returns a copy first
        if matches!(mode, png::Mode::L | png::Mode::P) {
            if let Some(Val::Str(_)) = info.get("transparency") {
                return Err(invalid("TypeError: transparency color"));
            }
        }
        (ImageFormat::Png, w, h, native, r.method, src)
    } else if webp::accept(prefix) {
        let o = webp::open(data, libs).map_err(|e| {
            if e.starts_with("dlopen") || e.starts_with("dlsym") || e.starts_with("no lib") {
                ImageError { kind: ErrorKind::Library, reason: e }
            } else {
                invalid(e)
            }
        })?;
        size_checks(o.size.0, o.size.1)?;
        let native = webp::load(&o).map_err(invalid)?;
        let ex = o.exif.clone().map(Val::Bytes);
        let r = getexif_method(ex.as_ref(), None, None, o.xmp.as_deref()).map_err(invalid)?.0;
        (ImageFormat::Webp, o.size.0, o.size.1, native, r.method, o.exif.clone())
    } else {
        return Err(ImageError { kind: ErrorKind::Unsupported, reason: "not a JPEG / PNG / WebP file".into() });
    };
    if method.is_some() {
        if let Some(src) = &exif_src {
            match exif_write::rewrite_check(src) {
                Ok(()) => {}
                Err(exif_write::Fail::Raise(r)) => return Err(invalid(format!("exif_transpose EXIF rewrite: {r}"))),
                Err(exif_write::Fail::NotPorted(r)) => {
                    return Err(ImageError { kind: ErrorKind::NotPorted, reason: format!("exif_transpose EXIF rewrite: {r}") })
                }
            }
        }
    }
    let rgb = RgbImage { width: w as usize, height: h as usize, data: native.to_rgb() };
    let (image, orientation) = match method {
        Some(m) => (transpose(&rgb, m), m),
        None => (rgb, 1),
    };
    Ok(LoadedImage { format, coded_width: w as usize, coded_height: h as usize, orientation, image })
}

/// `_validate_localized_media(path, condition_type="image")` facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeFacts {
    pub coded_width: usize,
    pub coded_height: usize,
    pub display_width: usize,
    pub display_height: usize,
    pub image_format: &'static str,
    pub exif_transposed: bool,
}

pub fn probe(data: &[u8], libs: &Libs) -> Result<ProbeFacts, ImageError> {
    let l = load_display_rgb(data, libs)?;
    Ok(ProbeFacts {
        coded_width: l.coded_width,
        coded_height: l.coded_height,
        display_width: l.image.width,
        display_height: l.image.height,
        image_format: l.format.pillow_name(),
        exif_transposed: (l.coded_width, l.coded_height) != (l.image.width, l.image.height),
    })
}

// ---------------------------------------------------------------------------------------------
// Pillow Resample.c, LANCZOS, 8 bits per channel, 3 bands.

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn lanczos(x: f64) -> f64 {
    fn sinc(x: f64) -> f64 {
        if x == 0.0 {
            return 1.0;
        }
        let x = x * std::f64::consts::PI;
        x.sin() / x
    }
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// `precompute_coeffs` + `normalize_coeffs_8bpc`: (ksize, bounds (xmin, xmax) per output, kk).
fn precompute_coeffs(in_size: usize, in0: f32, in1: f32, out_size: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let support_base = 3.0f64;
    let scale = (in1 - in0) as f64 / out_size as f64;
    let filterscale = if scale < 1.0 { 1.0 } else { scale };
    let support = support_base * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0i32; out_size * ksize];
    let mut k = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = in0 as f64 + (xx as f64 + 0.5) * scale;
        let mut ww = 0.0f64;
        let ss = 1.0 / filterscale;
        let mut xmin = (center - support + 0.5) as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        xmax -= xmin;
        let xmax_u = xmax.max(0) as usize;
        for x in 0..xmax_u {
            let w = lanczos(((x as i64 + xmin) as f64 - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for x in 0..xmax_u {
            if ww != 0.0 {
                k[x] /= ww;
            }
        }
        for x in xmax_u..ksize {
            k[x] = 0.0;
        }
        for x in 0..ksize {
            let p = k[x];
            kk[xx * ksize + x] = if p < 0.0 {
                (-0.5 + p * (1u32 << PRECISION_BITS) as f64) as i32
            } else {
                (0.5 + p * (1u32 << PRECISION_BITS) as f64) as i32
            };
        }
        bounds.push((xmin as usize, xmax_u));
    }
    (ksize, bounds, kk)
}

#[inline]
fn clip8(v: i32) -> u8 {
    let i = v >> PRECISION_BITS;
    i.clamp(0, 255) as u8
}

/// `Image.resize(size, LANCZOS)` on mode "RGB" (box = whole image).
pub fn resize_lanczos(img: &RgbImage, out_w: usize, out_h: usize) -> RgbImage {
    let (in_w, in_h) = (img.width, img.height);
    if (out_w, out_h) == (in_w, in_h) {
        return img.clone();
    }
    let need_h = out_w != in_w;
    let need_v = out_h != in_h;
    let (ks_h, b_h, k_h) = precompute_coeffs(in_w, 0.0, in_w as f32, out_w);
    let (ks_v, mut b_v, k_v) = precompute_coeffs(in_h, 0.0, in_h as f32, out_h);
    let ybox_first = b_v[0].0;
    let ybox_last = b_v[out_h - 1].0 + b_v[out_h - 1].1;
    let half = 1i32 << (PRECISION_BITS - 1);
    let mut cur: (usize, usize, Vec<u8>) = (in_w, in_h, img.data.clone());
    if need_h {
        for b in b_v.iter_mut() {
            b.0 -= ybox_first;
        }
        let th = ybox_last - ybox_first;
        let mut tmp = vec![0u8; out_w * th * 3];
        for yy in 0..th {
            let row = &img.data[(yy + ybox_first) * in_w * 3..(yy + ybox_first + 1) * in_w * 3];
            for xx in 0..out_w {
                let (xmin, xmax) = b_h[xx];
                let k = &k_h[xx * ks_h..xx * ks_h + ks_h];
                let (mut s0, mut s1, mut s2) = (half, half, half);
                for x in 0..xmax {
                    let p = (x + xmin) * 3;
                    s0 = s0.wrapping_add((row[p] as i32).wrapping_mul(k[x]));
                    s1 = s1.wrapping_add((row[p + 1] as i32).wrapping_mul(k[x]));
                    s2 = s2.wrapping_add((row[p + 2] as i32).wrapping_mul(k[x]));
                }
                let o = (yy * out_w + xx) * 3;
                tmp[o] = clip8(s0);
                tmp[o + 1] = clip8(s1);
                tmp[o + 2] = clip8(s2);
            }
        }
        cur = (out_w, th, tmp);
    }
    if need_v {
        let (cw, _ch, src) = (cur.0, cur.1, &cur.2);
        let mut out = vec![0u8; cw * out_h * 3];
        for yy in 0..out_h {
            let (ymin, ymax) = b_v[yy];
            let k = &k_v[yy * ks_v..yy * ks_v + ks_v];
            for xx in 0..cw {
                let (mut s0, mut s1, mut s2) = (half, half, half);
                for y in 0..ymax {
                    let p = ((y + ymin) * cw + xx) * 3;
                    s0 = s0.wrapping_add((src[p] as i32).wrapping_mul(k[y]));
                    s1 = s1.wrapping_add((src[p + 1] as i32).wrapping_mul(k[y]));
                    s2 = s2.wrapping_add((src[p + 2] as i32).wrapping_mul(k[y]));
                }
                let o = (yy * cw + xx) * 3;
                out[o] = clip8(s0);
                out[o + 1] = clip8(s1);
                out[o + 2] = clip8(s2);
            }
        }
        cur = (cw, out_h, out);
    }
    RgbImage { width: cur.0, height: cur.1, data: cur.2 }
}

/// `Image.crop(box)` inside the image.
pub fn crop(img: &RgbImage, left: usize, top: usize, right: usize, bottom: usize) -> RgbImage {
    let (w, h) = (right - left, bottom - top);
    let mut out = Vec::with_capacity(w * h * 3);
    for y in top..bottom {
        out.extend_from_slice(&img.data[(y * img.width + left) * 3..(y * img.width + right) * 3]);
    }
    RgbImage { width: w, height: h, data: out }
}

/// `minimax_h3_cover_crop_plan` (fp64, Python `round` = ties-to-even).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoverCropPlan {
    pub scale: f64,
    pub resized: (usize, usize),
    pub crop_box: (usize, usize, usize, usize),
}

pub fn cover_crop_plan(sw: usize, sh: usize, tw: usize, th: usize, allow_upscale: bool) -> Result<CoverCropPlan, ImageError> {
    if sw == 0 || sh == 0 {
        return Err(invalid("cover_crop requires positive source width/height"));
    }
    let a = tw as f64 / sw as f64;
    let b = th as f64 / sh as f64;
    let scale = if b > a { b } else { a };
    if scale > 1.0 && !allow_upscale {
        return Err(invalid(format!(
            "target_canvas cover_crop would upscale the source; set allow_upscale=true (source={sw}x{sh}, target={tw}x{th})"
        )));
    }
    let rw = tw.max((sw as f64 * scale).round_ties_even() as usize);
    let rh = th.max((sh as f64 * scale).round_ties_even() as usize);
    let left = (rw - tw) / 2;
    let top = (rh - th) / 2;
    Ok(CoverCropPlan { scale, resized: (rw, rh), crop_box: (left, top, left + tw, top + th) })
}

/// `minimax_h3_stretch_keyframe_canvas` (after `convert("RGB")`).
pub fn stretch_keyframe_canvas(img: &RgbImage, tw: usize, th: usize) -> RgbImage {
    if (img.width, img.height) == (tw, th) {
        return img.clone();
    }
    resize_lanczos(img, tw, th)
}

/// `minimax_h3_prepare_keyframe_canvas` (after `convert("RGB")`).
pub fn prepare_keyframe_canvas(img: &RgbImage, tw: usize, th: usize, allow_upscale: bool) -> Result<RgbImage, ImageError> {
    if (img.width, img.height) == (tw, th) {
        return Ok(img.clone());
    }
    let p = cover_crop_plan(img.width, img.height, tw, th, allow_upscale)?;
    let r = resize_lanczos(img, p.resized.0, p.resized.1);
    Ok(crop(&r, p.crop_box.0, p.crop_box.1, p.crop_box.2, p.crop_box.3))
}

/// `minimax_h3_prepared_keyframes` for the images in key-frame order: the first is stretched,
/// the others are cover-cropped with upscaling allowed.
pub fn prepare_fl2va_keyframes(files: &[&[u8]], canvas_w: usize, canvas_h: usize, libs: &Libs) -> Result<Vec<RgbImage>, ImageError> {
    let mut out = Vec::with_capacity(files.len());
    for (i, f) in files.iter().enumerate() {
        let l = load_display_rgb(f, libs)?;
        out.push(if i == 0 {
            stretch_keyframe_canvas(&l.image, canvas_w, canvas_h)
        } else {
            prepare_keyframe_canvas(&l.image, canvas_w, canvas_h, true)?
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// transformers 5.19 Qwen2VLImageProcessor (torchvision backend) for prepared canvases.

pub const QWEN_PATCH: usize = 16;
pub const QWEN_TEMPORAL: usize = 2;
pub const QWEN_MERGE: usize = 2;
pub const QWEN_MIN_PIXELS: u64 = 65536;
pub const QWEN_MAX_PIXELS: u64 = 16_777_216;
pub const QWEN_ROW: usize = 3 * QWEN_TEMPORAL * QWEN_PATCH * QWEN_PATCH;

/// `smart_resize(height, width, factor=32, min_pixels, max_pixels)`.
pub fn qwen_smart_resize(h: usize, w: usize) -> Result<(usize, usize), ImageError> {
    let factor = (QWEN_PATCH * QWEN_MERGE) as f64;
    let (hf, wf) = (h as f64, w as f64);
    if hf.max(wf) / hf.min(wf) > 200.0 {
        return Err(invalid("absolute aspect ratio must be smaller than 200"));
    }
    let mut hb = (hf / factor).round_ties_even() * factor;
    let mut wb = (wf / factor).round_ties_even() * factor;
    if hb * wb > QWEN_MAX_PIXELS as f64 {
        let beta = ((hf * wf) / QWEN_MAX_PIXELS as f64).sqrt();
        hb = factor.max((hf / beta / factor).floor() * factor);
        wb = factor.max((wf / beta / factor).floor() * factor);
    } else if hb * wb < QWEN_MIN_PIXELS as f64 {
        let beta = (QWEN_MIN_PIXELS as f64 / (hf * wf)).sqrt();
        hb = (hf * beta / factor).ceil() * factor;
        wb = (wf * beta / factor).ceil() * factor;
    }
    Ok((hb as usize, wb as usize))
}

#[derive(Clone, Debug, PartialEq)]
pub struct QwenVision {
    /// [patches, 1536] row-major.
    pub pixel_values: Vec<f32>,
    pub image_grid_thw: Vec<[i64; 3]>,
}

/// `processor.image_processor(images=canvases, return_tensors="pt")`.
pub fn qwen_pixel_values(canvases: &[&RgbImage]) -> Result<QwenVision, ImageError> {
    let mut pv: Vec<f32> = Vec::new();
    let mut grids = Vec::new();
    for c in canvases {
        let (h, w) = (c.height, c.width);
        let (rh, rw) = qwen_smart_resize(h, w)?;
        // torchvision antialiased bicubic on uint8 when smart_resize changes the size (identity otherwise)
        let resized;
        let c: &RgbImage = if (rh, rw) != (h, w) {
            resized = tv_bicubic::resize_bicubic_aa(c, rw, rh);
            &resized
        } else {
            c
        };
        let (h, w) = (rh, rw);
        let (gh, gw) = (h / QWEN_PATCH, w / QWEN_PATCH);
        grids.push([1, gh as i64, gw as i64]);
        let norm = |v: u8| (v as f32 - 127.5f32) / 127.5f32;
        pv.reserve(gh * gw * QWEN_ROW);
        for bh in 0..gh / QWEN_MERGE {
            for bw in 0..gw / QWEN_MERGE {
                for mh in 0..QWEN_MERGE {
                    for mw in 0..QWEN_MERGE {
                        let y0 = (bh * QWEN_MERGE + mh) * QWEN_PATCH;
                        let x0 = (bw * QWEN_MERGE + mw) * QWEN_PATCH;
                        for ch in 0..3 {
                            for _t in 0..QWEN_TEMPORAL {
                                for ph in 0..QWEN_PATCH {
                                    let row = (y0 + ph) * w;
                                    for pw in 0..QWEN_PATCH {
                                        pv.push(norm(c.data[(row + x0 + pw) * 3 + ch]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(QwenVision { pixel_values: pv, image_grid_thw: grids })
}

// transformers 5.19 Qwen3VLVideoProcessor (torchvision backend), `do_sample_frames=False`,
// `cap_pixels_per_frame` unset (= False): R3 G8a reference videos.

pub const QWEN_VIDEO_MIN_PIXELS: u64 = 4096;
pub const QWEN_VIDEO_MAX_PIXELS: u64 = 25_165_824;

/// qwen3_vl `smart_resize(num_frames, height, width, temporal_factor=2, factor=32, min_pixels, max_pixels)`.
pub fn qwen_video_smart_resize(t: usize, h: usize, w: usize) -> Result<(usize, usize), ImageError> {
    let factor = (QWEN_PATCH * QWEN_MERGE) as f64;
    if t < QWEN_TEMPORAL {
        return Err(invalid(&format!("t:{t} must be larger than temporal_factor:{QWEN_TEMPORAL}")));
    }
    let (mut hh, mut ww) = (h as f64, w as f64);
    if h < QWEN_PATCH * QWEN_MERGE || w < QWEN_PATCH * QWEN_MERGE {
        let scale = (factor / hh).max(factor / ww);
        hh = (hh * scale).trunc();
        ww = (ww * scale).trunc();
    }
    if hh.max(ww) / hh.min(ww) > 200.0 {
        return Err(invalid("absolute aspect ratio must be smaller than 200"));
    }
    let tf = t as f64;
    let mut hb = (hh / factor).round_ties_even() * factor;
    let mut wb = (ww / factor).round_ties_even() * factor;
    let tb = (tf / QWEN_TEMPORAL as f64).round_ties_even() * QWEN_TEMPORAL as f64;
    if tb * hb * wb > QWEN_VIDEO_MAX_PIXELS as f64 {
        let beta = ((tf * hh * ww) / QWEN_VIDEO_MAX_PIXELS as f64).sqrt();
        hb = factor.max((hh / beta / factor).floor() * factor);
        wb = factor.max((ww / beta / factor).floor() * factor);
    } else if tb * hb * wb < QWEN_VIDEO_MIN_PIXELS as f64 {
        let beta = (QWEN_VIDEO_MIN_PIXELS as f64 / (tf * hh * ww)).sqrt();
        hb = (hh * beta / factor).ceil() * factor;
        wb = (ww * beta / factor).ceil() * factor;
    }
    Ok((hb as usize, wb as usize))
}

/// `processor.video_processor(videos=[frames], do_sample_frames=False)` for one video (equal-size RGB frames):
/// resize every frame (antialiased bicubic on uint8), pad to an even frame count with the last frame, then
/// patchify in temporal pairs. Returns ([grid_t * grid_h * grid_w, 1536] row-major, [grid_t, grid_h, grid_w]).
pub fn qwen_video_pixel_values(frames: &[RgbImage]) -> Result<(Vec<f32>, [i64; 3]), ImageError> {
    let first = frames.first().ok_or_else(|| invalid("video: no frames"))?;
    let (h, w) = (first.height, first.width);
    if frames.iter().any(|f| (f.height, f.width) != (h, w)) {
        return Err(invalid("video: frames of different sizes"));
    }
    let (rh, rw) = qwen_video_smart_resize(frames.len(), h, w)?;
    let mut fr: Vec<RgbImage> = frames.iter().map(|f| tv_bicubic::resize_bicubic_aa(f, rw, rh)).collect();
    if fr.len() % QWEN_TEMPORAL != 0 {
        fr.push(fr.last().unwrap().clone());
    }
    let gt = fr.len() / QWEN_TEMPORAL;
    let (gh, gw) = (rh / QWEN_PATCH, rw / QWEN_PATCH);
    let norm = |v: u8| (v as f32 - 127.5f32) / 127.5f32;
    let mut pv = Vec::with_capacity(gt * gh * gw * QWEN_ROW);
    for t0 in 0..gt {
        for bh in 0..gh / QWEN_MERGE {
            for bw in 0..gw / QWEN_MERGE {
                for mh in 0..QWEN_MERGE {
                    for mw in 0..QWEN_MERGE {
                        let y0 = (bh * QWEN_MERGE + mh) * QWEN_PATCH;
                        let x0 = (bw * QWEN_MERGE + mw) * QWEN_PATCH;
                        for ch in 0..3 {
                            for tp in 0..QWEN_TEMPORAL {
                                let f = &fr[t0 * QWEN_TEMPORAL + tp];
                                for ph in 0..QWEN_PATCH {
                                    let row = (y0 + ph) * rw;
                                    for pw in 0..QWEN_PATCH {
                                        pv.push(norm(f.data[(row + x0 + pw) * 3 + ch]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((pv, [gt as i64, gh as i64, gw as i64]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(w: usize, h: usize) -> RgbImage {
        let mut d = Vec::new();
        for y in 0..h {
            for x in 0..w {
                d.extend_from_slice(&[(x * 7 + y) as u8, (y * 5) as u8, (x ^ y) as u8]);
            }
        }
        RgbImage { width: w, height: h, data: d }
    }

    #[test]
    fn cover_crop_plan_matches_python() {
        // python: minimax_h3_cover_crop_plan(1920, 1080, 768, 1344, True)
        let p = cover_crop_plan(1920, 1080, 768, 1344, true).unwrap();
        assert_eq!(p.resized, (2389, 1344));
        assert_eq!(p.crop_box, (810, 0, 1578, 1344));
        assert!(cover_crop_plan(100, 100, 200, 200, false).is_err());
        let q = cover_crop_plan(1000, 500, 500, 500, true).unwrap();
        assert_eq!(q.resized, (1000, 500));
    }

    #[test]
    fn transposes_are_permutations_and_invert() {
        let a = ramp(5, 3);
        for m in 2..=8u8 {
            let t = transpose(&a, m);
            let back = match m {
                6 => transpose(&t, 8),
                8 => transpose(&t, 6),
                _ => transpose(&t, m),
            };
            assert_eq!(back, a, "method {m}");
        }
        assert_eq!(transpose(&a, 6).width, 3);
    }

    #[test]
    fn resize_identity_and_shape() {
        let a = ramp(40, 30);
        assert_eq!(resize_lanczos(&a, 40, 30), a);
        let r = resize_lanczos(&a, 17, 61);
        assert_eq!((r.width, r.height, r.data.len()), (17, 61, 17 * 61 * 3));
        // a constant image stays constant under a normalized filter
        let c = RgbImage { width: 9, height: 7, data: vec![200; 9 * 7 * 3] };
        assert!(resize_lanczos(&c, 23, 4).data.iter().all(|&v| v == 200));
    }

    #[test]
    fn qwen_layout_and_values() {
        assert_eq!(qwen_smart_resize(256, 256).unwrap(), (256, 256));
        assert_eq!(qwen_smart_resize(32, 32).unwrap(), (256, 256));
        let a = ramp(256, 256);
        let v = qwen_pixel_values(&[&a]).unwrap();
        assert_eq!(v.image_grid_thw, vec![[1, 16, 16]]);
        assert_eq!(v.pixel_values.len(), 256 * QWEN_ROW);
        // row 1 = merge position (mh 0, mw 1): x0 = 16; channel 0, t 0, first pixel
        assert_eq!(v.pixel_values[QWEN_ROW], (a.data[16 * 3] as f32 - 127.5) / 127.5);
        // temporal duplicate
        assert_eq!(v.pixel_values[0], v.pixel_values[256]);
        let small = ramp(32, 32);
        let v = qwen_pixel_values(&[&small]).unwrap();
        assert_eq!(v.image_grid_thw, vec![[1, 16, 16]]);
    }

    #[test]
    fn xmp_and_fromhex() {
        assert_eq!(xmp_orientation(b"<x tiff:Orientation=\"6\"/>"), Some(6));
        assert_eq!(xmp_orientation(b"<tiff:Orientation>3</tiff:Orientation>"), Some(3));
        assert_eq!(xmp_orientation(b"tiff:Orientation='6'"), None);
        assert_eq!(fromhex("0a ff\r\n10").unwrap(), vec![0x0a, 0xff, 0x10]);
        assert!(fromhex("0 a").is_none());
        assert!(fromhex("abc").is_none());
    }

    #[test]
    fn unsupported_magic_is_named() {
        let libs = Libs::new("/nonexistent");
        let e = load_display_rgb(b"GIF89a....", &libs).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Unsupported);
    }

    #[test]
    fn png_minimal_gray_and_palette() {
        fn chunk(out: &mut Vec<u8>, cid: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(cid);
            out.extend_from_slice(data);
            let c = png::crc32(png::crc32(0, cid), data);
            out.extend_from_slice(&c.to_be_bytes());
        }
        fn zstore(raw: &[u8]) -> Vec<u8> {
            let mut z = vec![0x78, 0x01, 0x01];
            z.extend_from_slice(&(raw.len() as u16).to_le_bytes());
            z.extend_from_slice(&(!(raw.len() as u16)).to_le_bytes());
            z.extend_from_slice(raw);
            let (mut a, mut b) = (1u32, 0u32);
            for &x in raw {
                a = (a + x as u32) % 65521;
                b = (b + a) % 65521;
            }
            z.extend_from_slice(&((b << 16) | a).to_be_bytes());
            z
        }
        let libs = Libs::new("/nonexistent");
        // 2x2 8-bit gray, filter 1 on row 1
        let mut f = b"\x89PNG\r\n\x1a\n".to_vec();
        chunk(&mut f, b"IHDR", &[0, 0, 0, 2, 0, 0, 0, 2, 8, 0, 0, 0, 0]);
        chunk(&mut f, b"IDAT", &zstore(&[0, 10, 20, 1, 5, 5]));
        chunk(&mut f, b"IEND", &[]);
        let l = load_display_rgb(&f, &libs).unwrap();
        assert_eq!(l.image.data, vec![10, 10, 10, 20, 20, 20, 5, 5, 5, 10, 10, 10]);
        // palette, index beyond PLTE is black
        let mut f = b"\x89PNG\r\n\x1a\n".to_vec();
        chunk(&mut f, b"IHDR", &[0, 0, 0, 2, 0, 0, 0, 1, 8, 3, 0, 0, 0]);
        chunk(&mut f, b"PLTE", &[1, 2, 3]);
        chunk(&mut f, b"IDAT", &zstore(&[0, 0, 7]));
        chunk(&mut f, b"IEND", &[]);
        let l = load_display_rgb(&f, &libs).unwrap();
        assert_eq!(l.image.data, vec![1, 2, 3, 0, 0, 0]);
        // Pillow 11.3.0: losing IEND + the IDAT CRC + adler32 still loads (all rows decoded);
        // losing one more byte of the deflate data is "image file is truncated".
        assert!(load_display_rgb(&f[..f.len() - 20], &libs).is_ok());
        for cut in [24, 26, 28] {
            assert_eq!(load_display_rgb(&f[..f.len() - cut], &libs).unwrap_err().kind, ErrorKind::Invalid);
        }
    }

    /// The H0a media files decode when the bundled libraries are present (CPU only): IG_MXH3_PILLOW_LIBS names
    /// the Pillow wheel's `pillow.libs`, IG_MXH3_TEST_MEDIA the H0a media directory; skipped when either is unset.
    #[test]
    fn h0a_media_decode_if_present() {
        let (Ok(dir), Ok(media)) = (std::env::var("IG_MXH3_PILLOW_LIBS"), std::env::var("IG_MXH3_TEST_MEDIA")) else {
            eprintln!("IG_MXH3_PILLOW_LIBS / IG_MXH3_TEST_MEDIA unset: skipped");
            return;
        };
        let dir = dir.as_str();
        if !Path::new(dir).exists() || !Path::new(&media).exists() {
            return;
        }
        let libs = Libs::new(dir);
        let exif = std::fs::read(format!("{media}/m3_exif6_1200x800.jpg")).unwrap();
        let l = load_display_rgb(&exif, &libs).unwrap();
        assert_eq!((l.orientation, l.image.width, l.image.height), (6, 800, 1200));
        let w = std::fs::read(format!("{media}/m6_1280x720.webp")).unwrap();
        let l = load_display_rgb(&w, &libs).unwrap();
        assert_eq!((l.format, l.image.width, l.image.height), (ImageFormat::Webp, 1280, 720));
        let g = std::fs::read(format!("{media}/m8_64x64.gif")).unwrap();
        assert_eq!(load_display_rgb(&g, &libs).unwrap_err().kind, ErrorKind::Unsupported);
    }
}
