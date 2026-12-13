//! Whether Pillow 11.3.0's `ImageOps.exif_transpose` raises while it rewrites the EXIF block of the
//! transposed image: `exif = transposed.getexif(); del exif[Orientation]; info["exif"] =
//! exif.tobytes()` (also for PNG's "Raw profile type exif"). The pixels never depend on it, but a
//! raise there makes SGLang reject the material, so accept / reject parity needs it.
//!
//! Ported: `Exif.tobytes` (IFD0 values through `Exif.__getitem__` / `_fixup`, `get_ifd` for the
//! Exif / GPS / Interop sub-IFDs with `BytesIO.seek` semantics), `ImageFileDirectory_v2.__getitem__`
//! / `_setitem` (TiffTags types / lengths / enums, the type guess for unknown tags, the RATIONAL
//! int-to-float and UNDEFINED str-to-bytes conversions, the single-value rule) and `tobytes`
//! (every `_write_dispatch` writer's error conditions, entry sizes, sub-IFD recursion and the
//! StripOffsets fix-up). The Python values are modelled exactly. Not decided (reported as
//! `Fail::NotPorted`): a str value in a SIGNED_RATIONAL tag whose `Fraction(str)` needs more than
//! 128-bit integers, or any str value in a SIGNED_RATIONAL-typed StripOffsets entry.
//!
//! English-only code.

use super::tiff::Ifd;
use super::tiff_tags;

/// A Python value as Pillow's IFD code holds it.
#[derive(Clone, Debug, PartialEq)]
pub enum PV {
    Int(i128),
    Float(f64),
    /// `IFDRational(n, d)` with the raw numerator / denominator from the file.
    Rat(i64, i64),
    Bytes(Vec<u8>),
    /// A latin-1 str: one byte per character.
    Str(Vec<u8>),
    Tuple(Vec<PV>),
    Dict(Vec<(u16, PV)>),
}

#[derive(Debug, PartialEq, Eq)]
pub enum Fail {
    /// Pillow raises (the reason names the Python exception).
    Raise(&'static str),
    NotPorted(&'static str),
}

type R<T> = Result<T, Fail>;

const BYTE: u8 = 1;
const ASCII: u8 = 2;
const SHORT: u8 = 3;
const LONG: u8 = 4;
const RATIONAL: u8 = 5;
const SBYTE: u8 = 6;
const UNDEFINED: u8 = 7;
const SSHORT: u8 = 8;
const SLONG: u8 = 9;
const SRATIONAL: u8 = 10;
const FLOAT: u8 = 11;
const DOUBLE: u8 = 12;
const IFD: u8 = 13;
const LONG8: u8 = 16;

const STRIPOFFSETS: u16 = 273;
const EXIF_IFD: u16 = 34665;
const GPS_IFD: u16 = 34853;
const INTEROP_IFD: u16 = 40965;
const ORIENTATION: u16 = 274;

struct Info {
    typ: Option<u8>,
    length: Option<u32>,
    enum_: &'static [(&'static str, i64)],
}

fn lookup(tag: u16, group: Option<u16>) -> Info {
    match tiff_tags::lookup(tag, group) {
        Some((t, l, e)) => Info { typ: Some(t), length: Some(l), enum_: e },
        None => Info { typ: None, length: None, enum_: &[] },
    }
}

fn cvt_enum(info: &Info, v: PV) -> PV {
    if let PV::Str(s) = &v {
        for (k, val) in info.enum_ {
            if k.as_bytes() == s.as_slice() {
                return PV::Int(*val as i128);
            }
        }
    }
    v
}

/// The `_load_dispatch` handler output for a file type.
fn decode(le: bool, typ: u16, d: &[u8]) -> PV {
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
    let ints = |n: usize, f: &dyn Fn(&[u8]) -> PV| PV::Tuple(d.chunks_exact(n).map(f).collect());
    match typ {
        1 | 7 => PV::Bytes(d.to_vec()),
        2 => PV::Str(if d.last() == Some(&0) { d[..d.len() - 1].to_vec() } else { d.to_vec() }),
        3 => ints(2, &|b| PV::Int(u16v(b) as i128)),
        4 | 13 => ints(4, &|b| PV::Int(u32v(b) as i128)),
        6 => ints(1, &|b| PV::Int(b[0] as i8 as i128)),
        8 => ints(2, &|b| PV::Int(u16v(b) as i16 as i128)),
        9 => ints(4, &|b| PV::Int(u32v(b) as i32 as i128)),
        16 => ints(8, &|b| PV::Int(u64v(b) as i128)),
        11 => ints(4, &|b| PV::Float(f32::from_bits(u32v(b)) as f64)),
        12 => ints(8, &|b| PV::Float(f64::from_bits(u64v(b)))),
        5 => ints(8, &|b| PV::Rat(u32v(&b[0..4]) as i64, u32v(&b[4..8]) as i64)),
        10 => ints(8, &|b| PV::Rat(u32v(&b[0..4]) as i32 as i64, u32v(&b[4..8]) as i32 as i64)),
        _ => unreachable!("load only keeps supported types"),
    }
}

/// `values = [value] if isinstance(value, (Number, bytes, str)) else value`.
fn as_values(v: PV) -> Vec<PV> {
    match v {
        PV::Tuple(t) => t,
        PV::Dict(d) => d.into_iter().map(|(k, _)| PV::Int(k as i128)).collect(),
        x => vec![x],
    }
}

/// Read side: `ifd[tag]` (`_setitem` with the file type already in `tagtype`), then
/// `Exif._fixup`.
fn read_value(le: bool, group: Option<u16>, tag: u16, typ: u16, data: &[u8]) -> PV {
    let info = lookup(tag, group);
    let values: Vec<PV> = as_values(decode(le, typ, data)).into_iter().map(|v| cvt_enum(&info, v)).collect();
    let scalar = info.length == Some(1) || typ == BYTE as u16 || (info.length.is_none() && values.len() == 1);
    let stored = if scalar { values.into_iter().next().expect("loaded tags are non-empty") } else { PV::Tuple(values) };
    match stored {
        PV::Tuple(mut t) if t.len() == 1 => t.remove(0),
        x => x,
    }
}

fn ifd_dict(ifd: &Ifd, group: u16) -> PV {
    let le = ifd.little_endian();
    PV::Dict(ifd.raw_tags().iter().map(|(t, ty, d)| (*t, read_value(le, Some(group), *t, *ty, d))).collect())
}

fn rat_negative(n: i64, d: i64) -> bool {
    d != 0 && n != 0 && ((n < 0) != (d < 0))
}

/// Write side: `ImageFileDirectory_v2._setitem(tag, value)` on a fresh directory.
fn setitem(tag: u16, value: PV, group: Option<u16>) -> R<(u8, PV)> {
    let info = lookup(tag, group);
    let is_dict = matches!(value, PV::Dict(_));
    let typ = match info.typ {
        Some(t) => t,
        None => {
            // the guess iterates `values`: the tuple, the scalar, or the dict's int keys
            let vals = as_values(value.clone());
            if vals.iter().all(|v| matches!(v, PV::Rat(..))) {
                if vals.iter().any(|v| matches!(v, PV::Rat(n, d) if rat_negative(*n, *d))) {
                    SRATIONAL
                } else {
                    RATIONAL
                }
            } else if vals.iter().all(|v| matches!(v, PV::Int(_))) {
                let ints: Vec<i128> = vals.iter().map(|v| if let PV::Int(i) = v { *i } else { 0 }).collect();
                int_type(&ints)
            } else if vals.iter().all(|v| matches!(v, PV::Float(_))) {
                DOUBLE
            } else if vals.iter().all(|v| matches!(v, PV::Str(_))) {
                ASCII
            } else if vals.iter().all(|v| matches!(v, PV::Bytes(_))) {
                BYTE
            } else {
                UNDEFINED
            }
        }
    };
    if typ == LONG && is_dict {
        return Ok((typ, value));
    }
    let mut values = as_values(value);
    if typ == UNDEFINED {
        values = values
            .into_iter()
            .map(|v| match v {
                PV::Str(s) => PV::Bytes(ascii_replace(&s)),
                x => x,
            })
            .collect();
    } else if typ == RATIONAL {
        values = values.into_iter().map(|v| if let PV::Int(i) = v { PV::Float(i as f64) } else { v }).collect();
    }
    let values: Vec<PV> = values.into_iter().map(|v| cvt_enum(&info, v)).collect();
    let scalar = info.length == Some(1) || typ == BYTE || (info.length.is_none() && values.len() == 1);
    if scalar {
        // `(dest[tag],) = values`, falling back to `values[0]`
        match values.into_iter().next() {
            Some(v) => Ok((typ, v)),
            None => Err(Fail::Raise("IndexError: empty value")),
        }
    } else {
        Ok((typ, PV::Tuple(values)))
    }
}

/// `str.encode("ascii", "replace")` for a latin-1 str.
fn ascii_replace(s: &[u8]) -> Vec<u8> {
    s.iter().map(|&c| if c < 128 { c } else { b'?' }).collect()
}

fn int_type(v: &[i128]) -> u8 {
    let short = v.iter().all(|&x| (0..1 << 16).contains(&x));
    let sshort = v.iter().all(|&x| -(1 << 15) < x && x < (1 << 15));
    let long = v.iter().all(|&x| x >= 0);
    if short {
        SHORT
    } else if sshort {
        SSHORT
    } else if long {
        LONG
    } else {
        SLONG
    }
}

/// `int(IFDRational(n, d))` (Fraction truncation); None = `int(nan)` (ValueError).
fn rat_int(n: i64, d: i64) -> Option<i128> {
    if d == 0 {
        return None;
    }
    Some(n as i128 / d as i128) // truncates toward zero, like Fraction.__int__
}

/// `float(IFDRational(n, d))` = `int(n) / int(d)`; None = ZeroDivisionError. |n|, |d| < 2**32
/// are exact in f64 and one IEEE division is the correctly rounded quotient Python computes.
fn rat_float(n: i64, d: i64) -> Option<f64> {
    if d == 0 {
        None
    } else {
        Some(n as f64 / d as f64)
    }
}

const N_RAT: u128 = 4294967295; // 2**32 - 1, write_rational
const S_MAX: u128 = 2147483647; // 2**31 - 1, write_signed_rational
const S_MIN_ABS: u128 = 2147483648; // 2**31

/// For a finite float y (|y| <= 1): is `Fraction(y).limit_denominator(max_d)` nonzero? The closest
/// fraction to y with denominator <= M is 0 iff |y| <= 1 / (2M): `limit_denominator` returns the
/// convergent (here 0) on a tie, which only a power-of-two M allows.
fn limited_nonzero_m(y: f64, max_d: u128) -> bool {
    if y == 0.0 {
        return false;
    }
    let (m, e) = frexp_int(y.abs());
    if e >= 0 {
        return true;
    }
    let sh = (-e) as u32;
    if sh >= 127 {
        return false;
    }
    m as u128 * 2 * max_d > (1u128 << sh)
}

fn limited_nonzero(y: f64) -> bool {
    limited_nonzero_m(y, N_RAT)
}

/// Does `_limit_rational(x, max_d)` (x float) return a zero denominator? Only when it inverts
/// (|x| > 1) and `1 / x` limits to 0, giving (1, 0) reversed.
fn limit_float_zero_den(x: f64, max_d: u128) -> bool {
    x.abs() > 1.0 && !limited_nonzero_m(1.0 / x, max_d)
}

/// The denominator `write_signed_rational` packs for one value is zero (StripOffsets fix-up).
/// Values that raise in the first write never get here.
fn srational_zero_den(v: &PV) -> Option<bool> {
    Some(match v {
        PV::Int(i) => *i > S_MAX as i128 && limit_float_zero_den(*i as f64, S_MAX),
        PV::Rat(n, d) => {
            if *d == 0 {
                true
            } else if (*n).max(*d) as i128 > S_MAX as i128 {
                limit_float_zero_den(*n as f64 / *d as f64, S_MAX)
            } else {
                false
            }
        }
        PV::Float(x) => {
            if *x == 0.0 {
                return Some(false);
            }
            // Fraction(x) = (num, den): num = +-m * 2**e, den = 1 (e >= 0) or num = +-m, den = 2**-e
            let (m, e) = frexp_int(x.abs());
            let num_abs = |limit: u128| if e >= 0 { e >= 32 || (m as u128) << e > limit } else { m as u128 > limit };
            if *x < 0.0 && num_abs(S_MIN_ABS) {
                // min branch: _limit_rational(x, 2**31) gives (1, 0) when 1 / x limits to 0; any
                // other result keeps a nonzero denominator through the max branch
                limit_float_zero_den(*x, S_MIN_ABS)
            } else if (*x > 0.0 && num_abs(S_MAX)) || e <= -31 {
                // max branch: _limit_rational(num / den, 2**31 - 1), and num / den == x exactly
                limit_float_zero_den(*x, S_MAX)
            } else {
                false
            }
        }
        _ => return None,
    })
}

/// The denominator `write_rational` packs for one (non-raising) value is zero.
fn rational_zero_den(v: &PV) -> bool {
    match v {
        PV::Float(x) => limit_float_zero_den(*x, N_RAT),
        PV::Rat(_, d) => *d == 0,
        _ => false,
    }
}

/// x (finite, > 0) = m * 2**e with m odd.
fn frexp_int(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mut m, mut e) = if exp == 0 { (frac, -1074) } else { (frac | (1u64 << 52), exp - 1075) };
    while m & 1 == 0 && m != 0 {
        m >>= 1;
        e += 1;
    }
    (m, e)
}

enum FracStr {
    Ok,
    Raise(&'static str),
    TooBig,
}

/// Python 3.12 `str.isspace()`-style `\s` for a latin-1 character (re, str pattern).
fn py_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c | 0x1c..=0x1f | 0x85 | 0xa0)
}

/// `\d+(_\d+)*` by maximal munch from `i` (empty allowed); returns (end, digits without '_').
fn digits(s: &[u8], mut i: usize) -> (usize, Vec<u8>) {
    let mut out = Vec::new();
    while i < s.len() && s[i].is_ascii_digit() {
        out.push(s[i]);
        i += 1;
        if i + 1 < s.len() && s[i] == b'_' && s[i + 1].is_ascii_digit() && !out.is_empty() {
            i += 1;
        }
    }
    (i, out)
}

fn to_u128(d: &[u8]) -> Option<u128> {
    let mut v: u128 = 0;
    for &c in d {
        v = v.checked_mul(10)?.checked_add((c - b'0') as u128)?;
    }
    Some(v)
}

fn pow10(e: u32) -> Option<u128> {
    10u128.checked_pow(e)
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `_limit_signed_rational(str)`: `Fraction(s)` (the `_RATIONAL_FORMAT` grammar), then the
/// `float()` of numerator / denominator and the `min < -2**31` branch, which calls `abs(str)`.
fn fraction_str(s: &[u8]) -> FracStr {
    let bad = FracStr::Raise("ValueError: Invalid literal for Fraction");
    let mut i = 0;
    while i < s.len() && py_space(s[i]) {
        i += 1;
    }
    let neg = i < s.len() && s[i] == b'-';
    if i < s.len() && (s[i] == b'-' || s[i] == b'+') {
        i += 1;
    }
    let digit_at = |k: usize| k < s.len() && s[k].is_ascii_digit();
    if !(digit_at(i) || (i < s.len() && s[i] == b'.' && digit_at(i + 1))) {
        return bad;
    }
    let (j, num) = digits(s, i);
    let ws_end = |mut k: usize| {
        while k < s.len() && py_space(s[k]) {
            k += 1;
        }
        k == s.len()
    };
    // alternative 1: an optional "/ denominator"
    let mut k = j;
    while k < s.len() && py_space(s[k]) {
        k += 1;
    }
    let (n, d): (Option<u128>, Option<u128>);
    if k < s.len() && s[k] == b'/' {
        k += 1;
        while k < s.len() && py_space(s[k]) {
            k += 1;
        }
        let (e, den) = digits(s, k);
        if den.is_empty() || !ws_end(e) {
            return bad;
        }
        if den.iter().all(|&c| c == b'0') {
            return FracStr::Raise("ZeroDivisionError: Fraction(x, 0)");
        }
        n = to_u128(&num);
        d = to_u128(&den);
    } else if ws_end(j) {
        n = to_u128(&num);
        d = Some(1);
    } else {
        // alternative 2: [. decimal] [E exponent]
        let mut k = j;
        let mut dec = Vec::new();
        if k < s.len() && s[k] == b'.' {
            let (e, dd) = digits(s, k + 1);
            k = e;
            dec = dd;
        }
        let mut exp: Option<(bool, Vec<u8>)> = None;
        if k < s.len() && (s[k] == b'e' || s[k] == b'E') {
            let mut q = k + 1;
            let eneg = q < s.len() && s[q] == b'-';
            if q < s.len() && (s[q] == b'-' || s[q] == b'+') {
                q += 1;
            }
            let (e, ed) = digits(s, q);
            if ed.is_empty() {
                return bad;
            }
            exp = Some((eneg, ed));
            k = e;
        }
        if !ws_end(k) {
            return bad;
        }
        let mut all: Vec<u8> = num.clone();
        all.extend(&dec);
        if all.iter().all(|&c| c == b'0') {
            return FracStr::Ok; // zero, whatever the scale: 0 / 1 after reduction
        }
        let Some(mut nn) = to_u128(&all) else { return FracStr::TooBig };
        let Some(mut dd) = u32::try_from(dec.len()).ok().and_then(pow10) else { return FracStr::TooBig };
        if let Some((eneg, ed)) = exp {
            let Some(e) = to_u128(&ed).and_then(|e| u32::try_from(e).ok()) else { return FracStr::TooBig };
            let Some(p) = pow10(e) else { return FracStr::TooBig };
            if eneg {
                let Some(x) = dd.checked_mul(p) else { return FracStr::TooBig };
                dd = x;
            } else {
                let Some(x) = nn.checked_mul(p) else { return FracStr::TooBig };
                nn = x;
            }
        }
        n = Some(nn);
        d = Some(dd);
    }
    let (Some(n), Some(d)) = (n, d) else { return FracStr::TooBig };
    // reduced values below 2**128 always convert to float
    let g = gcd(n, d).max(1);
    let n = n / g;
    if neg && n > 1u128 << 31 {
        return FracStr::Raise("TypeError: bad operand type for abs(): 'str'");
    }
    FracStr::Ok
}

struct Ctx {
    le: bool,
    /// For the last RATIONAL / SIGNED_RATIONAL write: Some(any packed denominator is zero), None
    /// when undecided (a str value).
    last_zero_den: Option<bool>,
    /// Set when an outcome is not decided by this port; a definite raise still wins.
    not_ported: Option<&'static str>,
}

impl Ctx {
    fn int_bytes(&self, i: i128, size: usize) -> Vec<u8> {
        let b = (i as u64).to_le_bytes();
        let mut v = b[..size].to_vec();
        if !self.le {
            v.reverse();
        }
        v
    }

    /// One `_write_dispatch[typ](self, *values)` call: the bytes it returns (rational payloads are
    /// zero placeholders of the exact length), or the raise.
    fn write(&mut self, typ: u8, values: &[PV]) -> R<Vec<u8>> {
        let one = |what: &'static str| -> R<&PV> {
            if values.len() != 1 {
                Err(Fail::Raise(what))
            } else {
                Ok(&values[0])
            }
        };
        let range_err = || Fail::Raise("ValueError: bytes must be in range(0, 256)");
        match typ {
            SHORT | LONG | SBYTE | SSHORT | SLONG | IFD | LONG8 => {
                let (lo, hi, size): (i128, i128, usize) = match typ {
                    SHORT => (0, 1 << 16, 2),
                    LONG | IFD => (0, 1 << 32, 4),
                    SBYTE => (-128, 128, 1),
                    SSHORT => (-(1 << 15), 1 << 15, 2),
                    SLONG => (-(1 << 31), 1 << 31, 4),
                    _ => (0, 1 << 64, 8),
                };
                let mut out = Vec::new();
                for v in values {
                    match v {
                        PV::Int(i) if (lo..hi).contains(i) => out.extend(self.int_bytes(*i, size)),
                        _ => return Err(Fail::Raise("struct.error")),
                    }
                }
                Ok(out)
            }
            FLOAT | DOUBLE => {
                let mut out = Vec::new();
                for v in values {
                    let x = match v {
                        PV::Int(i) => *i as f64,
                        PV::Float(f) => *f,
                        PV::Rat(n, d) => rat_float(*n, *d).ok_or(Fail::Raise("ZeroDivisionError"))?,
                        _ => return Err(Fail::Raise("struct.error")),
                    };
                    if typ == FLOAT {
                        let y = x as f32;
                        if x.is_finite() && y.is_infinite() {
                            return Err(Fail::Raise("OverflowError: float too large to pack with f format"));
                        }
                        out.extend(if self.le { y.to_le_bytes() } else { y.to_be_bytes() });
                    } else {
                        out.extend(if self.le { x.to_le_bytes() } else { x.to_be_bytes() });
                    }
                }
                Ok(out)
            }
            BYTE => match one("TypeError: write_byte arguments")? {
                PV::Bytes(b) => Ok(b.clone()),
                PV::Int(i) => u8::try_from(*i).map(|b| vec![b]).map_err(|_| range_err()),
                PV::Rat(n, d) => match rat_int(*n, *d) {
                    Some(i) => u8::try_from(i).map(|b| vec![b]).map_err(|_| range_err()),
                    None => Err(Fail::Raise("ValueError: cannot convert float NaN to integer")),
                },
                // a float has no len(); a str fails at ljust / at the bytes concatenation
                _ => Err(Fail::Raise("TypeError: non-bytes BYTE data")),
            },
            ASCII => {
                let mut v = match one("TypeError: write_string arguments")? {
                    PV::Int(i) => i.to_string().into_bytes(),
                    PV::Str(s) => ascii_replace(s),
                    PV::Bytes(b) => b.clone(),
                    _ => return Err(Fail::Raise("AttributeError: no encode")),
                };
                v.push(0);
                Ok(v)
            }
            UNDEFINED => match one("TypeError: write_undefined arguments")? {
                PV::Bytes(b) => Ok(b.clone()),
                PV::Int(i) => Ok(i.to_string().into_bytes()),
                PV::Rat(n, d) => match rat_int(*n, *d) {
                    Some(i) => Ok(i.to_string().into_bytes()),
                    None => Err(Fail::Raise("ValueError: cannot convert float NaN to integer")),
                },
                _ => Err(Fail::Raise("TypeError: non-bytes UNDEFINED data")),
            },
            RATIONAL => {
                for v in values {
                    match v {
                        PV::Float(x) => {
                            if x.is_nan() {
                                return Err(Fail::Raise("ValueError: cannot convert NaN to integer ratio"));
                            }
                            // _limit_rational: inv = abs(val) > 1 -> IFDRational(1 / val); a nonzero
                            // negative result packs a negative "L"
                            if *x < 0.0 {
                                let y = if x.abs() > 1.0 { 1.0 / *x } else { *x };
                                if limited_nonzero(y) {
                                    return Err(Fail::Raise("struct.error: negative rational"));
                                }
                            }
                        }
                        PV::Rat(n, d) => {
                            let neg = if *d == 0 { *n < 0 } else { rat_negative(*n, *d) };
                            if neg {
                                return Err(Fail::Raise("struct.error: negative rational"));
                            }
                        }
                        PV::Int(_) => unreachable!("ints become floats in RATIONAL tags"),
                        _ => return Err(Fail::Raise("TypeError: bad operand type for abs()")),
                    }
                }
                self.last_zero_den = Some(values.iter().any(rational_zero_den));
                Ok(vec![0; values.len() * 8])
            }
            SRATIONAL => {
                for v in values {
                    match v {
                        PV::Int(_) => {}
                        PV::Rat(n, d) => {
                            // Fraction(val) keeps the raw (n, d); n / d is evaluated when max > 2**31 - 1
                            if *d == 0 && *n > (1 << 31) - 1 {
                                return Err(Fail::Raise("ZeroDivisionError"));
                            }
                        }
                        PV::Float(x) => {
                            if !x.is_finite() {
                                return Err(Fail::Raise("ValueError/OverflowError: Fraction of a non-finite float"));
                            }
                            // float(denominator) of the exact Fraction overflows from 2**1024 on
                            if *x != 0.0 && frexp_int(x.abs()).1 <= -1024 {
                                return Err(Fail::Raise("OverflowError: int too large to convert to float"));
                            }
                        }
                        PV::Str(st) => match fraction_str(st) {
                            FracStr::Ok => {}
                            FracStr::Raise(r) => return Err(Fail::Raise(r)),
                            FracStr::TooBig => {
                                self.not_ported.get_or_insert("SIGNED_RATIONAL str beyond 128-bit (Fraction(str))");
                            }
                        },
                        _ => return Err(Fail::Raise("TypeError: Fraction(bytes)")),
                    }
                }
                let mut zero = Some(false);
                for v in values {
                    match (zero, srational_zero_den(v)) {
                        (Some(z), Some(x)) => zero = Some(z || x),
                        _ => zero = None,
                    }
                }
                self.last_zero_den = zero;
                Ok(vec![0; values.len() * 8])
            }
            _ => Err(Fail::Raise("KeyError: write dispatch")),
        }
    }

    /// `ImageFileDirectory_v2.tobytes(offset)` for entries already through `_setitem`; Ok(length).
    fn tobytes(&mut self, mut entries: Vec<(u16, u8, PV)>, offset0: u64) -> R<u64> {
        entries.sort_by_key(|e| e.0);
        let n = entries.len() as u64;
        let mut offset = offset0 + 2 + n * 12 + 4;
        let mut aux = 0u64;
        let mut strip: Option<(u8, Vec<u8>, Option<bool>)> = None;
        for (tag, typ, value) in entries {
            let data_len;
            let mut data = Vec::new();
            if typ == LONG && matches!(value, PV::Dict(_)) {
                let PV::Dict(d) = value else { unreachable!() };
                let mut sub = Vec::with_capacity(d.len());
                for (k, v) in d {
                    let (t, s) = setitem(k, v, Some(tag))?;
                    sub.push((k, t, s));
                }
                data_len = self.tobytes(sub, offset)?;
            } else {
                let values = match value {
                    PV::Tuple(t) => t,
                    x => vec![x],
                };
                self.last_zero_den = Some(false);
                data = self.write(typ, &values)?;
                data_len = data.len() as u64;
            }
            if tag == STRIPOFFSETS {
                strip = Some((typ, data, self.last_zero_den));
            }
            if data_len > 4 {
                let padded = (data_len + 1) / 2 * 2;
                offset += padded;
                aux += padded;
            }
        }
        if let Some((typ, data, zero_den)) = strip {
            if data.len() > 4 {
                // values = [val + offset for val in handler(data)]; write_dispatch[typ](*values)
                match typ {
                    SHORT | LONG | SBYTE | SSHORT | SLONG | IFD | LONG8 => {
                        let PV::Tuple(vals) = decode(self.le, typ as u16, &data) else { unreachable!() };
                        let shifted: Vec<PV> =
                            vals.into_iter().map(|v| if let PV::Int(i) = v { PV::Int(i + offset as i128) } else { v }).collect();
                        self.write(typ, &shifted)?;
                    }
                    FLOAT | DOUBLE => {}
                    BYTE | ASCII | UNDEFINED => return Err(Fail::Raise("TypeError: StripOffsets fix-up")),
                    // load_(signed_)rational -> IFDRational + offset: nan for a zero denominator,
                    // which the rewrite turns into Fraction(nan) (ValueError)
                    _ => match zero_den {
                        Some(true) => return Err(Fail::Raise("ValueError: StripOffsets fix-up of n/0")),
                        Some(false) => {}
                        None => {
                            self.not_ported.get_or_insert("SIGNED_RATIONAL str StripOffsets fix-up");
                        }
                    },
                }
            } else {
                // `self._pack("L", self._unpack("L", value)[0] + offset)` on the padded inline bytes
                let mut b = data.clone();
                b.resize(4, 0);
                let a = [b[0], b[1], b[2], b[3]];
                let first = if self.le { u32::from_le_bytes(a) } else { u32::from_be_bytes(a) } as u64;
                if first + offset >= 1 << 32 {
                    return Err(Fail::Raise("struct.error: StripOffsets fix-up"));
                }
            }
        }
        Ok(2 + n * 12 + 4 + aux)
    }
}

/// `get_ifd` sub-IFD resolution: `self.fp.seek(offset)` then a load with `group`.
fn sub_ifd(head_ifd: &Ifd, data: &[u8], offset: &PV, group: u16) -> R<PV> {
    match offset {
        PV::Int(i) => {
            if *i < 0 {
                return Err(Fail::Raise("ValueError: negative seek value"));
            }
            if *i > i64::MAX as i128 {
                return Err(Fail::Raise("OverflowError: seek offset"));
            }
            let mut sub = head_ifd.empty_like();
            sub.load_at(data, *i as u64);
            Ok(ifd_dict(&sub, group))
        }
        // floats, rationals, bytes, str, tuples: TypeError, caught -> {}
        _ => Ok(PV::Dict(Vec::new())),
    }
}

/// Does `exif.tobytes()` raise after `exif_transpose` deleted the Orientation tag? `data` is the
/// image's info["exif"] (or the decoded raw profile) exactly as `Exif.load` receives it.
pub fn rewrite_check(data: &[u8]) -> R<()> {
    let mut d = data;
    while !d.is_empty() && d.starts_with(b"Exif\x00\x00") {
        d = &d[6..];
    }
    if d.is_empty() {
        return Ok(());
    }
    let head = &d[..d.len().min(8)];
    // the same load already succeeded on the source image
    let mut ifd0 = Ifd::new(head).map_err(|_| Fail::Raise("Exif.load"))?;
    ifd0.load(d);
    let mut cx = Ctx { le: ifd0.little_endian(), last_zero_den: None, not_ported: None };
    let mut entries = Vec::new();
    for (tag, typ, raw) in ifd0.raw_tags() {
        if *tag == ORIENTATION {
            continue;
        }
        let mut v = read_value(cx.le, None, *tag, *typ, raw);
        if *tag == EXIF_IFD || *tag == GPS_IFD {
            v = sub_ifd(&ifd0, d, &v, *tag)?;
            if *tag == EXIF_IFD {
                if let PV::Dict(items) = &mut v {
                    if let Some(pos) = items.iter().position(|(k, _)| *k == INTEROP_IFD) {
                        if !matches!(items[pos].1, PV::Dict(_)) {
                            let off = items[pos].1.clone();
                            items[pos].1 = sub_ifd(&ifd0, d, &off, INTEROP_IFD)?;
                        }
                    }
                }
            }
        }
        let (t, s) = setitem(*tag, v, None)?;
        entries.push((*tag, t, s));
    }
    cx.tobytes(entries, 8)?;
    match cx.not_ported {
        Some(w) => Err(Fail::NotPorted(w)),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limited_nonzero_threshold() {
        let n = 4294967295.0f64;
        assert!(limited_nonzero(-1.0 / n));
        assert!(!limited_nonzero(-1e-12));
        assert!(limited_nonzero(-0.5));
        assert!(!limited_nonzero(-0.0));
        // just below / above 1 / (2N)
        let t = 1.0 / (2.0 * n);
        assert!(!limited_nonzero(t * 0.999999));
        assert!(limited_nonzero(t * 1.000001));
    }

    #[test]
    fn fraction_strings() {
        let ok = |x: &[u8]| matches!(fraction_str(x), FracStr::Ok);
        let raise = |x: &[u8]| matches!(fraction_str(x), FracStr::Raise(_));
        for s in [&b"5"[..], b"72", b" 1/2 ", b"1 / 3", b"1.5", b"1.", b".5", b"1e5", b"1.e-3", b"-7", b"1_000", b"+3", b"0e999999", b"-2147483648"] {
            assert!(ok(s), "{}", String::from_utf8_lossy(s));
        }
        for s in [&b""[..], b"a", b"inch", b"1/0", b"1_", b"1__0", b".", b"1e", b"-2147483649", b"5\xe9", b"1/2.5", b"e5"] {
            assert!(raise(s), "{}", String::from_utf8_lossy(s));
        }
        assert!(matches!(fraction_str(b"1e400"), FracStr::TooBig));
    }

    #[test]
    fn zero_denominators_match_pillow() {
        // _limit_signed_rational(v, 2**31 - 1, -2**31) in Pillow 11.3.0
        assert_eq!(srational_zero_den(&PV::Float(5e9)), Some(true)); // (1, 0)
        assert_eq!(srational_zero_den(&PV::Int(4294967295)), Some(true)); // (1, 0)
        assert_eq!(srational_zero_den(&PV::Float(-3e9)), Some(false)); // (2147483647, -1)
        assert_eq!(srational_zero_den(&PV::Float(-(2f64.powi(32)))), Some(true)); // (1, 0), tie to 0
        assert_eq!(srational_zero_den(&PV::Rat(5, 0)), Some(true));
        assert_eq!(srational_zero_den(&PV::Float(0.1)), Some(false));
        assert_eq!(srational_zero_den(&PV::Str(b"1".to_vec())), None);
        // _limit_rational(v, 2**32 - 1)
        assert!(rational_zero_den(&PV::Float(1e20)));
        assert!(rational_zero_den(&PV::Float(f64::INFINITY)));
        assert!(!rational_zero_den(&PV::Float(72.0)));
    }

    #[test]
    fn frexp_odd_mantissa() {
        assert_eq!(frexp_int(1.0), (1, 0));
        assert_eq!(frexp_int(0.75), (3, -2));
        assert_eq!(frexp_int(5e-324), (1, -1074));
    }
}
