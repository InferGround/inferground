//! Pillow 11.3.0 PNG path: `PngImagePlugin.PngImageFile` (open, `load_prepare`, `load_read`,
//! `load_end`, including the APNG frame-0 bookkeeping), `ImageFile.load`'s read loop, and the C
//! `ZipDecode.c` + `Unpack.c` row path, ported for byte-identical pixels and the same accept /
//! reject decisions. Every Python exception on the way is an `Err`.
//!
//! English-only code.

use super::zinflate::{python_decompress_limited, Inflater, ZStatus};
use super::{Native, Val};
use std::collections::BTreeMap;

type R<T> = Result<T, String>;

const MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const SAFEBLOCK: usize = 1024 * 1024;
const MAX_TEXT_CHUNK: usize = SAFEBLOCK;
const MAX_TEXT_MEMORY: usize = 64 * MAX_TEXT_CHUNK;
const MAXBLOCK: usize = 65536;

pub fn accept(prefix: &[u8]) -> bool {
    prefix.starts_with(MAGIC)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    One,
    L,
    I16,
    Rgb,
    P,
    La,
    Rgba,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Raw {
    One,
    L2,
    L4,
    L8,
    I16B,
    Rgb8,
    Rgb16,
    P1,
    P2,
    P4,
    P8,
    La8,
    La16,
    Rgba8,
    Rgba16,
}

impl Raw {
    fn bits(self) -> usize {
        match self {
            Raw::One | Raw::P1 => 1,
            Raw::L2 | Raw::P2 => 2,
            Raw::L4 | Raw::P4 => 4,
            Raw::L8 | Raw::P8 => 8,
            Raw::I16B | Raw::La8 => 16,
            Raw::Rgb8 => 24,
            Raw::La16 | Raw::Rgba8 => 32,
            Raw::Rgb16 => 48,
            Raw::Rgba16 => 64,
        }
    }
}

fn modes(bits: u8, color: u8) -> Option<(Mode, Raw)> {
    Some(match (bits, color) {
        (1, 0) => (Mode::One, Raw::One),
        (2, 0) => (Mode::L, Raw::L2),
        (4, 0) => (Mode::L, Raw::L4),
        (8, 0) => (Mode::L, Raw::L8),
        (16, 0) => (Mode::I16, Raw::I16B),
        (8, 2) => (Mode::Rgb, Raw::Rgb8),
        (16, 2) => (Mode::Rgb, Raw::Rgb16),
        (1, 3) => (Mode::P, Raw::P1),
        (2, 3) => (Mode::P, Raw::P2),
        (4, 3) => (Mode::P, Raw::P4),
        (8, 3) => (Mode::P, Raw::P8),
        (8, 4) => (Mode::La, Raw::La8),
        (16, 4) => (Mode::Rgba, Raw::La16),
        (8, 6) => (Mode::Rgba, Raw::Rgba8),
        (16, 6) => (Mode::Rgba, Raw::Rgba16),
        _ => return None,
    })
}

fn i32be(s: &[u8], o: usize) -> R<u32> {
    s.get(o..o + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(|| "struct.error".to_string())
}
fn i16be(s: &[u8], o: usize) -> R<u32> {
    s.get(o..o + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as u32).ok_or_else(|| "struct.error".to_string())
}

fn is_cid(c: &[u8]) -> bool {
    c.len() >= 4 && c[..4].iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

fn latin1(b: &[u8]) -> String {
    b.iter().map(|&c| c as char).collect()
}

/// A Python file object over the bytes: `read` returns short at EOF.
struct Fp<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> Fp<'a> {
    fn read(&mut self, n: usize) -> &'a [u8] {
        // io.BytesIO.read: past the end returns b"" and leaves the position alone
        if self.pos >= self.d.len() {
            return &self.d[0..0];
        }
        let s = self.pos;
        let e = s.saturating_add(n).min(self.d.len());
        self.pos = e;
        &self.d[s..e]
    }
    /// `ImageFile._safe_read`.
    fn safe_read(&mut self, n: usize) -> R<&'a [u8]> {
        if n == 0 {
            return Ok(&self.d[0..0]);
        }
        let s = self.read(n);
        if s.len() < n {
            return Err("Truncated File Read".into());
        }
        Ok(s)
    }
}

enum Call {
    Data(Vec<u8>),
    Eof,
    NoHandler,
}

struct Stream {
    info: BTreeMap<String, Val>,
    size: (u32, u32),
    mode: Option<Mode>,
    rawmode: Option<Raw>,
    palette: Option<Vec<u8>>,
    n_frames: Option<u32>,
    seq_num: Option<u32>,
    tile: Option<(Val, usize)>,
    text_memory: usize,
    queue: Vec<(Vec<u8>, usize, u32)>,
}

impl Stream {
    fn new() -> Self {
        Stream {
            info: BTreeMap::new(),
            size: (0, 0),
            mode: None,
            rawmode: None,
            palette: None,
            n_frames: None,
            seq_num: None,
            tile: None,
            text_memory: 0,
            queue: Vec::new(),
        }
    }

    /// `ChunkStream.read` (LOAD_TRUNCATED_IMAGES is False). Errors: struct.error / SyntaxError.
    fn read(&mut self, fp: &mut Fp) -> R<(Vec<u8>, usize, u32)> {
        if let Some((cid, pos, len)) = self.queue.pop() {
            fp.pos = pos;
            if !is_cid(&cid) {
                return Err("broken PNG file (chunk)".into());
            }
            return Ok((cid, pos, len));
        }
        let s = fp.read(8);
        let cid = s.get(4..).unwrap_or(&[]).to_vec();
        let pos = fp.pos;
        let length = i32be(s, 0)?;
        if !is_cid(&cid) {
            return Err("broken PNG file (chunk)".into());
        }
        Ok((cid, pos, length))
    }

    fn crc(&mut self, fp: &mut Fp, cid: &[u8], data: &[u8]) -> R<()> {
        let c1 = crc32(crc32(0, cid), data);
        let c2 = fp.read(4);
        if c2.len() < 4 {
            return Err("broken PNG file (incomplete checksum)".into());
        }
        if c1 != u32::from_be_bytes([c2[0], c2[1], c2[2], c2[3]]) {
            return Err("broken PNG file (bad header checksum)".into());
        }
        Ok(())
    }

    fn check_text_memory(&mut self, n: usize) -> R<()> {
        self.text_memory += n;
        if self.text_memory > MAX_TEXT_MEMORY {
            return Err("Too much memory used in text chunks".into());
        }
        Ok(())
    }

    fn set_text(&mut self, k: String, v: Val, chars: usize) -> R<()> {
        self.info.insert(k, v);
        self.check_text_memory(chars)
    }

    fn chunk_idat(&mut self, pos: usize, length: u32) -> R<Call> {
        let _ = length;
        let Some(_raw) = self.rawmode else {
            // `self.im_rawmode` was never assigned: AttributeError -> treated as an unknown chunk.
            return Ok(Call::NoHandler);
        };
        let ext = if let Some(b) = self.info.get("bbox") {
            b.clone()
        } else {
            if self.n_frames.is_some() {
                self.info.insert("default_image".into(), Val::Bool(true));
            }
            Val::Tuple(vec![0, 0, self.size.0 as i64, self.size.1 as i64])
        };
        self.tile = Some((ext, pos));
        Ok(Call::Eof)
    }

    /// `ChunkStream.call` -> `chunk_<cid>`.
    fn call(&mut self, fp: &mut Fp, cid: &[u8], pos: usize, length: u32) -> R<Call> {
        let length_us = length as usize;
        match cid {
            b"IHDR" => {
                let s = fp.safe_read(length_us)?;
                if length < 13 {
                    return Err("Truncated IHDR chunk".into());
                }
                self.size = (i32be(s, 0)?, i32be(s, 4)?);
                if let Some((m, r)) = modes(s[8], s[9]) {
                    self.mode = Some(m);
                    self.rawmode = Some(r);
                }
                if s[12] != 0 {
                    self.info.insert("interlace".into(), Val::Int(1));
                }
                if s[11] != 0 {
                    return Err("unknown filter category".into());
                }
                Ok(Call::Data(s.to_vec()))
            }
            b"IDAT" => self.chunk_idat(pos, length),
            b"IEND" => Ok(Call::Eof),
            b"PLTE" => {
                let s = fp.safe_read(length_us)?;
                if self.mode == Some(Mode::P) {
                    self.palette = Some(s.to_vec());
                }
                Ok(Call::Data(s.to_vec()))
            }
            b"tRNS" => {
                let s = fp.safe_read(length_us)?;
                match self.mode {
                    Some(Mode::P) => {
                        // `^\xff*\x00\xff*$` (`$` also matches before one trailing newline)
                        let t: &[u8] = if s.last() == Some(&b'\n') { &s[..s.len() - 1] } else { s };
                        let simple = {
                            let mut it = t.iter().skip_while(|&&b| b == 0xff);
                            it.next() == Some(&0) && it.all(|&b| b == 0xff)
                        } || {
                            let mut it = s.iter().skip_while(|&&b| b == 0xff);
                            it.next() == Some(&0) && it.all(|&b| b == 0xff)
                        };
                        if simple {
                            if let Some(i) = s.iter().position(|&b| b == 0) {
                                self.info.insert("transparency".into(), Val::Int(i as i64));
                            }
                        } else {
                            self.info.insert("transparency".into(), Val::Bytes(s.to_vec()));
                        }
                    }
                    Some(Mode::One) | Some(Mode::L) | Some(Mode::I16) => {
                        let v = i16be(s, 0)?;
                        self.info.insert("transparency".into(), Val::Int(v as i64));
                    }
                    Some(Mode::Rgb) => {
                        let v = vec![i16be(s, 0)? as i64, i16be(s, 2)? as i64, i16be(s, 4)? as i64];
                        self.info.insert("transparency".into(), Val::Tuple(v));
                    }
                    _ => {}
                }
                Ok(Call::Data(s.to_vec()))
            }
            b"gAMA" => {
                let s = fp.safe_read(length_us)?;
                i32be(s, 0)?;
                Ok(Call::Data(s.to_vec()))
            }
            b"cHRM" => {
                let s = fp.safe_read(length_us)?;
                if s.len() % 4 != 0 {
                    return Err("struct.error".into());
                }
                Ok(Call::Data(s.to_vec()))
            }
            b"sRGB" => {
                let s = fp.safe_read(length_us)?;
                if length < 1 {
                    return Err("Truncated sRGB chunk".into());
                }
                Ok(Call::Data(s.to_vec()))
            }
            b"pHYs" => {
                let s = fp.safe_read(length_us)?;
                if length < 9 {
                    return Err("Truncated pHYs chunk".into());
                }
                Ok(Call::Data(s.to_vec()))
            }
            b"iCCP" => {
                let s = fp.safe_read(length_us)?;
                let i = s.iter().position(|&b| b == 0).map(|i| i as isize).unwrap_or(-1);
                let cm = *s.get((i + 1) as usize).ok_or_else(|| "IndexError".to_string())?;
                if cm != 0 {
                    return Err("Unknown compression method in iCCP chunk".into());
                }
                let rest = s.get((i + 2) as usize..).unwrap_or(&[]);
                match python_decompress_limited(rest, MAX_TEXT_CHUNK) {
                    Ok(_) | Err(true) => {}
                    Err(false) => return Err("Decompressed data too large".into()),
                }
                Ok(Call::Data(s.to_vec()))
            }
            b"tEXt" => {
                let s = fp.safe_read(length_us)?;
                let (k, v) = match s.iter().position(|&b| b == 0) {
                    Some(i) => (&s[..i], &s[i + 1..]),
                    None => (s, &s[0..0]),
                };
                if !k.is_empty() {
                    let ks = latin1(k);
                    let val = if k == b"exif" { Val::Bytes(v.to_vec()) } else { Val::Str(latin1(v)) };
                    self.set_text(ks, val, v.len())?;
                }
                Ok(Call::Data(s.to_vec()))
            }
            b"zTXt" => {
                let s = fp.safe_read(length_us)?;
                let (k, v) = match s.iter().position(|&b| b == 0) {
                    Some(i) => (&s[..i], &s[i + 1..]),
                    None => (s, &s[0..0]),
                };
                let cm = v.first().copied().unwrap_or(0);
                if cm != 0 {
                    return Err("Unknown compression method in zTXt chunk".into());
                }
                let dv = match python_decompress_limited(v.get(1..).unwrap_or(&[]), MAX_TEXT_CHUNK) {
                    Ok(d) => d,
                    Err(true) => Vec::new(),
                    Err(false) => return Err("Decompressed data too large".into()),
                };
                if !k.is_empty() {
                    let n = dv.len();
                    self.set_text(latin1(k), Val::Str(latin1(&dv)), n)?;
                }
                Ok(Call::Data(s.to_vec()))
            }
            b"iTXt" => {
                let s = fp.safe_read(length_us)?.to_vec();
                let Some(i) = s.iter().position(|&b| b == 0) else { return Ok(Call::Data(s)) };
                let k = &s[..i];
                let r = &s[i + 1..];
                if r.len() < 2 {
                    return Ok(Call::Data(s.clone()));
                }
                let (cf, cm, r) = (r[0], r[1], &r[2..]);
                let Some(a) = r.iter().position(|&b| b == 0) else { return Ok(Call::Data(s.clone())) };
                let lang = &r[..a];
                let r2 = &r[a + 1..];
                let Some(b) = r2.iter().position(|&b| b == 0) else { return Ok(Call::Data(s.clone())) };
                let tk = &r2[..b];
                let mut v = r2[b + 1..].to_vec();
                if cf != 0 {
                    if cm == 0 {
                        match python_decompress_limited(&v, MAX_TEXT_CHUNK) {
                            Ok(d) => v = d,
                            Err(false) => return Err("Decompressed data too large".into()),
                            Err(true) => return Ok(Call::Data(s.clone())),
                        }
                    } else {
                        return Ok(Call::Data(s.clone()));
                    }
                }
                if k == b"XML:com.adobe.xmp" {
                    self.info.insert("xmp".into(), Val::Bytes(v.clone()));
                }
                let (Ok(_), Ok(_), Ok(vs)) =
                    (std::str::from_utf8(lang), std::str::from_utf8(tk), String::from_utf8(v.clone()))
                else {
                    return Ok(Call::Data(s.clone()));
                };
                let n = vs.chars().count();
                self.set_text(latin1(k), Val::Str(vs), n)?;
                Ok(Call::Data(s.clone()))
            }
            b"eXIf" => {
                let s = fp.safe_read(length_us)?;
                let mut e = b"Exif\x00\x00".to_vec();
                e.extend_from_slice(s);
                self.info.insert("exif".into(), Val::Bytes(e));
                Ok(Call::Data(s.to_vec()))
            }
            b"acTL" => {
                let s = fp.safe_read(length_us)?;
                if length < 8 {
                    return Err("APNG contains truncated acTL chunk".into());
                }
                if self.n_frames.is_some() {
                    self.n_frames = None;
                    return Ok(Call::Data(s.to_vec()));
                }
                let n = i32be(s, 0)?;
                if n == 0 || n > 0x8000_0000 {
                    return Ok(Call::Data(s.to_vec()));
                }
                self.n_frames = Some(n);
                self.info.insert("loop".into(), Val::Int(i32be(s, 4)? as i64));
                Ok(Call::Data(s.to_vec()))
            }
            b"fcTL" => {
                let s = fp.safe_read(length_us)?;
                if length < 26 {
                    return Err("APNG contains truncated fcTL chunk".into());
                }
                let seq = i32be(s, 0)?;
                if (self.seq_num.is_none() && seq != 0)
                    || (self.seq_num.is_some() && self.seq_num.unwrap() as i64 != seq as i64 - 1)
                {
                    return Err("APNG contains frame sequence errors".into());
                }
                self.seq_num = Some(seq);
                let (w, h, px, py) = (i32be(s, 4)? as i64, i32be(s, 8)? as i64, i32be(s, 12)? as i64, i32be(s, 16)? as i64);
                if px + w > self.size.0 as i64 || py + h > self.size.1 as i64 {
                    return Err("APNG contains invalid frames".into());
                }
                self.info.insert("bbox".into(), Val::Tuple(vec![px, py, px + w, py + h]));
                self.info.insert("disposal".into(), Val::Int(s[24] as i64));
                self.info.insert("blend".into(), Val::Int(s[25] as i64));
                Ok(Call::Data(s.to_vec()))
            }
            b"fdAT" => {
                if length < 4 {
                    return Err("APNG contains truncated fDAT chunk".into());
                }
                let s = fp.safe_read(4)?;
                let seq = i32be(s, 0)?;
                if self.seq_num.map(|v| v as i64) != Some(seq as i64 - 1) {
                    return Err("APNG contains frame sequence errors".into());
                }
                self.seq_num = Some(seq);
                self.chunk_idat(pos + 4, length - 4)
            }
            _ => Ok(Call::NoHandler),
        }
    }
}

pub fn crc32(mut crc: u32, data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (n, e) in t.iter_mut().enumerate() {
            let mut c = n as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    crc = !crc;
    for &b in data {
        crc = t[((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

/// What the open step leaves for the caller (size + mode decide the bomb / size checks).
pub struct Opened<'a> {
    fp: Fp<'a>,
    st: Stream,
    pub size: (u32, u32),
    pub mode: Option<Mode>,
    palette: Option<Vec<u8>>,
    prepare_idat: usize,
    is_animated: bool,
}

/// `PngImageFile._open`.
pub fn open(data: &[u8]) -> R<Opened<'_>> {
    let mut fp = Fp { d: data, pos: 0 };
    if !accept(fp.read(8)) {
        return Err("not a PNG file".into());
    }
    let mut st = Stream::new();
    let (mut last_cid, mut last_len);
    loop {
        let (cid, pos, length) = st.read(&mut fp)?;
        last_cid = cid.clone();
        last_len = length;
        let s = match st.call(&mut fp, &cid, pos, length)? {
            Call::Eof => break,
            Call::NoHandler => fp.safe_read(length as usize)?.to_vec(),
            Call::Data(s) => s,
        };
        st.crc(&mut fp, &cid, &s)?;
    }
    let mut n_frames = st.n_frames.unwrap_or(1) as u64;
    let default_image = st.info.get("default_image").map(|v| v.truthy()).unwrap_or(false);
    let prepare_idat = if last_cid == b"fdAT" { last_len as usize - 4 } else { last_len as usize };
    if st.n_frames.is_some() {
        if default_image {
            n_frames += 1;
        }
        // `_seek(0)`: only the dispose bookkeeping, which can raise when "disposal" asks for a
        // background fill but no bbox was ever recorded.
        let bbox_truthy = st.info.get("bbox").map(|v| v.truthy()).unwrap_or(false);
        if let Some(Val::Int(d)) = st.info.get("disposal") {
            if (*d == 1 || *d == 2) && !bbox_truthy {
                return Err("AttributeError: dispose_extent".into());
            }
        }
        if st.mode.is_none() {
            return Err("unrecognized image mode".into());
        }
    }
    Ok(Opened {
        size: st.size,
        mode: st.mode,
        palette: st.palette.clone(),
        prepare_idat,
        is_animated: n_frames > 1,
        fp,
        st,
    })
}

/// Pixel storage while decoding, in Pillow's mode semantics (see `Native`).
fn new_native(mode: Mode, w: usize, h: usize) -> Native {
    match mode {
        Mode::One | Mode::L | Mode::La => Native::Gray(vec![0; w * h]),
        Mode::I16 => Native::Gray16(vec![0; w * h]),
        Mode::Rgb | Mode::Rgba => Native::Rgb(vec![0; w * h * 3]),
        Mode::P => Native::Pal { idx: vec![0; w * h], palette: [0u8; 768] },
    }
}

/// The unpacker (`Unpack.c`) for `n` pixels starting at pixel `dst` of the image.
fn shuffle(raw: Raw, src: &[u8], n: usize, img: &mut Native, dst: usize) {
    match (raw, img) {
        (Raw::One, Native::Gray(g)) => {
            for i in 0..n {
                let b = src[i / 8] << (i % 8);
                g[dst + i] = if b & 128 != 0 { 255 } else { 0 };
            }
        }
        (Raw::L2, Native::Gray(g)) => {
            for i in 0..n {
                let b = src[i / 4] << (2 * (i % 4));
                g[dst + i] = ((b >> 6) & 3) * 0x55;
            }
        }
        (Raw::L4, Native::Gray(g)) => {
            for i in 0..n {
                let b = src[i / 2] << (4 * (i % 2));
                g[dst + i] = ((b >> 4) & 15) * 0x11;
            }
        }
        (Raw::L8, Native::Gray(g)) => g[dst..dst + n].copy_from_slice(&src[..n]),
        (Raw::La8, Native::Gray(g)) => {
            for i in 0..n {
                g[dst + i] = src[2 * i];
            }
        }
        (Raw::I16B, Native::Gray16(g)) => {
            for i in 0..n {
                g[dst + i] = u16::from_be_bytes([src[2 * i], src[2 * i + 1]]);
            }
        }
        (Raw::P1, Native::Pal { idx, .. }) => {
            for i in 0..n {
                idx[dst + i] = (src[i / 8] << (i % 8)) >> 7;
            }
        }
        (Raw::P2, Native::Pal { idx, .. }) => {
            for i in 0..n {
                idx[dst + i] = ((src[i / 4] << (2 * (i % 4))) >> 6) & 3;
            }
        }
        (Raw::P4, Native::Pal { idx, .. }) => {
            for i in 0..n {
                idx[dst + i] = ((src[i / 2] << (4 * (i % 2))) >> 4) & 15;
            }
        }
        (Raw::P8, Native::Pal { idx, .. }) => idx[dst..dst + n].copy_from_slice(&src[..n]),
        (Raw::Rgb8, Native::Rgb(p)) => p[dst * 3..(dst + n) * 3].copy_from_slice(&src[..n * 3]),
        (Raw::Rgb16, Native::Rgb(p)) => {
            for i in 0..n {
                let o = (dst + i) * 3;
                p[o] = src[6 * i];
                p[o + 1] = src[6 * i + 2];
                p[o + 2] = src[6 * i + 4];
            }
        }
        (Raw::La16, Native::Rgb(p)) => {
            for i in 0..n {
                let o = (dst + i) * 3;
                let v = src[4 * i];
                p[o] = v;
                p[o + 1] = v;
                p[o + 2] = v;
            }
        }
        (Raw::Rgba8, Native::Rgb(p)) => {
            for i in 0..n {
                let o = (dst + i) * 3;
                p[o..o + 3].copy_from_slice(&src[4 * i..4 * i + 3]);
            }
        }
        (Raw::Rgba16, Native::Rgb(p)) => {
            for i in 0..n {
                let o = (dst + i) * 3;
                p[o] = src[8 * i];
                p[o + 1] = src[8 * i + 2];
                p[o + 2] = src[8 * i + 4];
            }
        }
        _ => unreachable!("raw mode / storage mismatch"),
    }
}

const OFFSET: [usize; 7] = [7, 3, 3, 1, 1, 0, 0];
const STARTING_COL: [usize; 7] = [0, 4, 0, 2, 0, 1, 0];
const STARTING_ROW: [usize; 7] = [0, 0, 4, 0, 2, 0, 1];
const COL_INCREMENT: [usize; 7] = [8, 8, 4, 4, 2, 2, 1];
const ROW_INCREMENT: [usize; 7] = [8, 8, 8, 4, 4, 2, 2];

/// `ZipDecode.c` state for one tile.
struct Zip {
    z: Inflater,
    raw: Raw,
    bits: usize,
    bytes: usize,
    xsize: usize,
    ysize: usize,
    xoff: usize,
    yoff: usize,
    im_w: usize,
    interlaced: bool,
    pass: usize,
    y: usize,
    buffer: Vec<u8>,
    previous: Vec<u8>,
    last_output: usize,
}

enum Dec {
    Consumed,
    Done,
    Error(String),
}

impl Zip {
    fn row_len(&self) -> usize {
        if self.interlaced {
            ((self.xsize + OFFSET[self.pass]) / COL_INCREMENT[self.pass] * self.bits + 7) / 8
        } else {
            self.bytes
        }
    }

    fn decode(&mut self, buf: &[u8], img: &mut Native) -> Dec {
        let mut row_len = self.row_len();
        let mut ip = 0usize;
        while ip < buf.len() {
            let full = row_len + 1;
            let mut op = self.last_output;
            let err = self.z.inflate(buf, &mut ip, &mut self.buffer[..full], &mut op);
            match err {
                ZStatus::DataError(m) => return Dec::Error(format!("broken data stream ({m})")),
                ZStatus::BufError => return Dec::Error("zlib buffer error".into()),
                _ => {}
            }
            let n = op;
            if n < full {
                self.last_output = n;
                break;
            }
            let bpp = (self.bits + 7) / 8;
            let (b, p) = (&mut self.buffer, &self.previous);
            match b[0] {
                0 => {}
                1 => {
                    for i in bpp + 1..=row_len {
                        b[i] = b[i].wrapping_add(b[i - bpp]);
                    }
                }
                2 => {
                    for i in 1..=row_len {
                        b[i] = b[i].wrapping_add(p[i]);
                    }
                }
                3 => {
                    let mut i = 1;
                    while i <= bpp {
                        b[i] = b[i].wrapping_add(p[i] / 2);
                        i += 1;
                    }
                    while i <= row_len {
                        b[i] = b[i].wrapping_add(((b[i - bpp] as u32 + p[i] as u32) / 2) as u8);
                        i += 1;
                    }
                }
                4 => {
                    let mut i = 1;
                    while i <= bpp {
                        b[i] = b[i].wrapping_add(p[i]);
                        i += 1;
                    }
                    while i <= row_len {
                        let a = b[i - bpp] as i32;
                        let bb = p[i] as i32;
                        let c = p[i - bpp] as i32;
                        let pa = (bb - c).abs();
                        let pb = (a - c).abs();
                        let pc = (a + bb - 2 * c).abs();
                        let pred = if pa <= pb && pa <= pc {
                            a
                        } else if pb <= pc {
                            bb
                        } else {
                            c
                        };
                        b[i] = b[i].wrapping_add(pred as u8);
                        i += 1;
                    }
                }
                _ => return Dec::Error("unknown PNG filter".into()),
            }
            if self.interlaced {
                let mut col = STARTING_COL[self.pass];
                if self.bits >= 8 {
                    let step = (self.bits + 7) / 8;
                    let mut i = 0;
                    while i < row_len {
                        shuffle(self.raw, &self.buffer[1 + i..], 1, img, self.y * self.im_w + col);
                        col += COL_INCREMENT[self.pass];
                        i += step;
                    }
                } else {
                    let row_bits = ((self.xsize + OFFSET[self.pass]) / COL_INCREMENT[self.pass]) * self.bits;
                    let mut i = 0;
                    while i < row_bits {
                        let byte = [self.buffer[1 + i / 8] << (i % 8)];
                        shuffle(self.raw, &byte, 1, img, self.y * self.im_w + col);
                        col += COL_INCREMENT[self.pass];
                        i += self.bits;
                    }
                }
                self.y += ROW_INCREMENT[self.pass];
                while self.y >= self.ysize || row_len == 0 {
                    self.pass += 1;
                    if self.pass == 7 {
                        self.y = self.ysize;
                        break;
                    }
                    self.y = STARTING_ROW[self.pass];
                    row_len = self.row_len();
                    for v in self.buffer.iter_mut() {
                        *v = 0;
                    }
                }
            } else {
                shuffle(self.raw, &self.buffer[1..], self.xsize, img, (self.y + self.yoff) * self.im_w + self.xoff);
                self.y += 1;
            }
            self.last_output = 0;
            if self.y >= self.ysize || err == ZStatus::StreamEnd {
                return Dec::Done;
            }
            std::mem::swap(&mut self.buffer, &mut self.previous);
        }
        Dec::Consumed
    }
}

/// `ImageFile.load` for the PNG tile, then `load_end`. Returns the decoded image and the final
/// info dict (text chunks after the image data are part of it).
pub fn load(mut o: Opened<'_>) -> R<(Native, BTreeMap<String, Val>)> {
    let mode = o.mode.ok_or("no mode")?;
    let Some((ext, offset)) = o.st.tile.clone() else {
        return Err("cannot load this image".into());
    };
    let (w, h) = (o.size.0 as usize, o.size.1 as usize);
    let interlaced = o.st.info.get("interlace").map(|v| v.truthy()).unwrap_or(false);
    let mut img = new_native(mode, w, h);
    // load_prepare for "P": realize the palette (putpalette refuses more than 256 entries)
    if let (Native::Pal { palette, .. }, Some(pl)) = (&mut img, &o.palette) {
        let n = pl.len() * 8 / 24;
        if n > 256 {
            return Err("invalid palette size".into());
        }
        palette[..n * 3].copy_from_slice(&pl[..n * 3]);
    }
    // decoder.setimage(im, extents)
    let Val::Tuple(e) = &ext else { return Err("bad tile extents".into()) };
    if e.len() != 4 {
        return Err("bad tile extents".into());
    }
    let (x0, y0, x1, y1) = (e[0], e[1], e[2], e[3]);
    let (xoff, yoff, xs, ys) = if x0 == 0 && x1 == 0 { (0, 0, w as i64, h as i64) } else { (x0, y0, x1 - x0, y1 - y0) };
    if xs <= 0 || xs + xoff > w as i64 || ys <= 0 || ys + yoff > h as i64 || xoff < 0 || yoff < 0 {
        return Err("tile cannot extend outside image".into());
    }
    let raw = o.st.rawmode.ok_or("no rawmode")?;
    let bits = raw.bits();
    let bytes = (bits * xs as usize + 7) / 8;
    let mut zip = Zip {
        z: Inflater::new(),
        raw,
        bits,
        bytes,
        xsize: xs as usize,
        ysize: ys as usize,
        xoff: xoff as usize,
        yoff: yoff as usize,
        im_w: w,
        interlaced,
        pass: 0,
        y: 0,
        buffer: vec![0; bytes + 1],
        previous: vec![0; bytes + 1],
        last_output: 0,
    };
    let fp = &mut o.fp;
    let st = &mut o.st;
    fp.pos = offset;
    let mut idat = o.prepare_idat;
    let mut err_code_neg: Option<String> = None;
    loop {
        // load_read(MAXBLOCK)
        let mut read_bytes = MAXBLOCK;
        let mut eof_chunk = false;
        while idat == 0 {
            fp.read(4);
            let (cid, pos, length) = match st.read(fp) {
                Ok(v) => v,
                Err(e) => {
                    if e == "struct.error" {
                        return Err("image file is truncated".into());
                    }
                    return Err(e);
                }
            };
            if cid != b"IDAT" && cid != b"DDAT" && cid != b"fdAT" {
                st.queue.push((cid, pos, length));
                eof_chunk = true;
                break;
            }
            if cid == b"fdAT" {
                match st.call(fp, &cid, pos, length)? {
                    Call::Eof | Call::NoHandler | Call::Data(_) => {}
                }
                idat = length as usize - 4;
            } else {
                idat = length as usize;
            }
        }
        let s: &[u8] = if eof_chunk {
            &[]
        } else {
            read_bytes = read_bytes.min(idat);
            idat -= read_bytes;
            fp.read(read_bytes)
        };
        if s.is_empty() {
            return Err("image file is truncated".into());
        }
        match zip.decode(s, &mut img) {
            Dec::Consumed => {}
            Dec::Done => break,
            Dec::Error(m) => {
                err_code_neg = Some(m);
                break;
            }
        }
    }
    // load_end
    if idat != 0 {
        fp.read(idat);
    }
    loop {
        fp.read(4);
        let (cid, pos, length) = match st.read(fp) {
            Ok(v) => v,
            Err(_) => break,
        };
        if cid == b"IEND" {
            break;
        } else if cid == b"fcTL" && o.is_animated {
            break;
        }
        match st.call(fp, &cid, pos, length)? {
            Call::Data(_) => {}
            Call::Eof => {
                let l = if cid == b"fdAT" { length as usize - 4 } else { length as usize };
                fp.safe_read(l)?;
            }
            Call::NoHandler => {
                fp.safe_read(length as usize)?;
            }
        }
    }
    if let Some(m) = err_code_neg {
        return Err(m);
    }
    Ok((img, std::mem::take(&mut st.info)))
}
