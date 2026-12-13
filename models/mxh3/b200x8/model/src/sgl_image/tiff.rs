//! The slice of Pillow 11.3.0's `TiffImagePlugin.ImageFileDirectory_v2` and `Image.Exif` that
//! `ImageOps.exif_transpose` (Orientation, 0x0112), `JpegImageFile._read_dpi_from_exif`
//! (0x0128 / 0x011A) and `JpegImagePlugin._getmp` (0xB001 / 0xB002) read, with the same Python
//! value types so dict lookups / indexing behave identically.
//!
//! English-only code.

/// A decoded tag value as the Python code sees it (after `_setitem` and `Exif._fixup`).
#[derive(Clone, Debug, PartialEq)]
pub enum TVal {
    Int(i64),
    Float(f64),
    /// IFDRational(num, den)
    Rational(i64, i64),
    Bytes(Vec<u8>),
    Str(String),
}

#[derive(Debug)]
pub enum IfdError {
    /// SyntaxError (bad header)
    Syntax,
    /// struct.error
    Struct,
}

pub struct Ifd {
    le: bool,
    pub next: u64,
    /// (tag, type, raw data); later entries replace earlier ones with the same tag.
    tags: Vec<(u16, u16, Vec<u8>)>,
}

const PREFIXES: [&[u8; 4]; 6] = [b"MM\x00\x2a", b"II\x2a\x00", b"MM\x2a\x00", b"II\x00\x2a", b"MM\x00\x2b", b"II\x2b\x00"];

fn unit_size(typ: u16) -> Option<usize> {
    Some(match typ {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16 => 8,
        _ => return None,
    })
}

impl Ifd {
    /// `ImageFileDirectory_v2(ifh)` with `ifh` = up to 8 header bytes.
    pub fn new(ifh: &[u8]) -> Result<Ifd, IfdError> {
        if !PREFIXES.iter().any(|p| ifh.starts_with(&p[..])) {
            return Err(IfdError::Syntax);
        }
        let le = &ifh[..2] == b"II";
        let bigtiff = ifh[2] == 43;
        let next = if bigtiff {
            // `self._unpack("Q", ifh[8:])` on an 8-byte header: always a struct.error
            return Err(IfdError::Struct);
        } else {
            let b = ifh.get(4..).ok_or(IfdError::Struct)?;
            if b.len() != 4 {
                return Err(IfdError::Struct);
            }
            let a = [b[0], b[1], b[2], b[3]];
            (if le { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) }) as u64
        };
        Ok(Ifd { le, next, tags: Vec::new() })
    }

    fn u16_at(&self, b: &[u8]) -> u16 {
        if self.le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        }
    }
    fn u32_at(&self, b: &[u8]) -> u32 {
        let a = [b[0], b[1], b[2], b[3]];
        if self.le {
            u32::from_le_bytes(a)
        } else {
            u32::from_be_bytes(a)
        }
    }

    /// `load(fp)` with `fp` positioned at `self.next` inside `data`. OSError inside the loop
    /// (short reads) ends the load silently, keeping the tags read so far.
    pub fn load(&mut self, data: &[u8]) {
        let at = self.next;
        self.load_at(data, at);
    }

    /// `load(fp)` with `fp` positioned at `at` (a sub-IFD offset; may lie past the end).
    pub fn load_at(&mut self, data: &[u8], at: u64) {
        self.tags.clear();
        let mut pos = usize::try_from(at).unwrap_or(usize::MAX);
        let read = |pos: &mut usize, n: usize| -> Option<Vec<u8>> {
            let s = (*pos).min(data.len());
            let e = s.saturating_add(n).min(data.len());
            if *pos <= data.len() {
                *pos = e;
            }
            if e - s != n {
                None
            } else {
                Some(data[s..e].to_vec())
            }
        };
        let Some(c) = read(&mut pos, 2) else { return };
        let count = self.u16_at(&c);
        for _ in 0..count {
            let Some(e) = read(&mut pos, 12) else { return };
            let tag = self.u16_at(&e[0..2]);
            let typ = self.u16_at(&e[2..4]);
            let cnt = self.u32_at(&e[4..8]) as u64;
            let Some(us) = unit_size(typ) else { continue };
            let size = cnt * us as u64;
            let val = if size > 4 {
                let off = self.u32_at(&e[8..12]) as usize;
                let mut p = off;
                if size > data.len() as u64 {
                    return; // _safe_read raises OSError
                }
                match read(&mut p, size as usize) {
                    Some(v) => v,
                    None => return,
                }
            } else {
                e[8..8 + size as usize].to_vec()
            };
            if val.is_empty() {
                continue;
            }
            self.tags.retain(|t| t.0 != tag);
            self.tags.push((tag, typ, val));
        }
        let Some(n) = read(&mut pos, 4) else { return };
        self.next = self.u32_at(&n) as u64;
    }

    /// `ImageFileDirectory_v2(head)` again (same byte order and `next`), with no tags.
    pub fn empty_like(&self) -> Ifd {
        Ifd { le: self.le, next: self.next, tags: Vec::new() }
    }

    pub fn little_endian(&self) -> bool {
        self.le
    }

    /// The loaded tags (tag, file type, raw data); order is not significant.
    pub fn raw_tags(&self) -> &[(u16, u16, Vec<u8>)] {
        &self.tags
    }

    pub fn contains(&self, tag: u16) -> bool {
        self.tags.iter().any(|t| t.0 == tag)
    }

    /// `ifd[tag]` for a tag whose TiffTags entry has length 1 (all tags read here), then
    /// `Exif._fixup`.
    pub fn get(&self, tag: u16) -> Option<TVal> {
        let (_, typ, d) = self.tags.iter().find(|t| t.0 == tag)?;
        let le = self.le;
        let rd = |i: usize, n: usize| -> &[u8] { &d[i * n..i * n + n] };
        let u16v = |b: &[u8]| if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) };
        let u32v = |b: &[u8]| {
            let a = [b[0], b[1], b[2], b[3]];
            if le {
                u32::from_le_bytes(a)
            } else {
                u32::from_be_bytes(a)
            }
        };
        let u64v = |b: &[u8]| {
            let mut a = [0u8; 8];
            a.copy_from_slice(&b[..8]);
            if le {
                u64::from_le_bytes(a)
            } else {
                u64::from_be_bytes(a)
            }
        };
        Some(match typ {
            1 | 7 => TVal::Bytes(d.clone()),
            2 => {
                let s = if d.last() == Some(&0) { &d[..d.len() - 1] } else { &d[..] };
                TVal::Str(s.iter().map(|&c| c as char).collect())
            }
            3 => TVal::Int(u16v(rd(0, 2)) as i64),
            4 | 13 => TVal::Int(u32v(rd(0, 4)) as i64),
            6 => TVal::Int(d[0] as i8 as i64),
            8 => TVal::Int(u16v(rd(0, 2)) as i16 as i64),
            9 => TVal::Int(u32v(rd(0, 4)) as i32 as i64),
            16 => TVal::Int(u64v(rd(0, 8)) as i64),
            11 => TVal::Float(f32::from_bits(u32v(rd(0, 4))) as f64),
            12 => TVal::Float(f64::from_bits(u64v(rd(0, 8)))),
            5 => TVal::Rational(u32v(&d[0..4]) as i64, u32v(&d[4..8]) as i64),
            10 => TVal::Rational(u32v(&d[0..4]) as i32 as i64, u32v(&d[4..8]) as i32 as i64),
            _ => return None,
        })
    }
}

/// The orientation dict lookup in `exif_transpose`: `{2: ..., 8: ...}.get(value)`.
pub fn orientation_method(v: &TVal) -> Option<u8> {
    let k = match v {
        TVal::Int(i) => *i,
        TVal::Float(f) => {
            if f.fract() == 0.0 && f.is_finite() && (2.0..=8.0).contains(f) {
                *f as i64
            } else {
                return None;
            }
        }
        TVal::Rational(n, d) => {
            if *d == 0 || n % d != 0 {
                return None;
            }
            n / d
        }
        _ => return None,
    };
    if (2..=8).contains(&k) {
        Some(k as u8)
    } else {
        None
    }
}

/// `Exif.load(data)` (bytes input). Ok(None) = empty after stripping "Exif\0\0".
pub fn exif_load(data: &[u8]) -> Result<Option<Ifd>, IfdError> {
    let mut d = data;
    while !d.is_empty() && d.starts_with(b"Exif\x00\x00") {
        d = &d[6..];
    }
    if d.is_empty() {
        return Ok(None);
    }
    let head = &d[..d.len().min(8)];
    let mut ifd = Ifd::new(head)?;
    ifd.load(d);
    Ok(Some(ifd))
}
