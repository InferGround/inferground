//! `tar+offset://` / `tar+b64header://` material URIs, read as SGLang 0.5.23 reads them
//! (`material_io._parse_tar_member_uri` and `_stream_tar_member_material`), same checks, order, texts and
//! status codes:
//! 1. the URI must start with one of the two prefixes (the dispatcher only matched `tar+offset:` /
//!    `tar+b64header:`), then `<tar_path>:<encoded_header>` split at the last `:`;
//! 2. the encoded header: at most 64 Ki characters, padded with `=` to a multiple of 4, ASCII,
//!    `base64.b64decode(altchars=b"-_", validate=True)`, UTF-8, `json.loads`; any failure is one text;
//! 3. a JSON object whose `schema` is `sglang.tar_member_ref/v1`, `int()` of `offset_data` and `size`
//!    (KeyError / TypeError / ValueError are one text; `int(inf)` raises OverflowError, a 500), both >= 0;
//! 4. `size` > 0, the tar file exists (else FileNotFoundError, a 500), `offset + size` within it;
//! 5. the member name's suffix (`urlsplit`, whose ValueError is a 400), then the bytes.
//! mxh3 only: with `IG_MXH3_LOCAL_MEDIA_ROOT` set, the tar file must lie inside that directory
//! ([`super::TEXT_TAR_ROOT`]), checked after the URI checks and before the file is touched.
//! The header is parsed by [`py_json_loads`], a port of CPython 3.12's `json` C scanner (NaN / Infinity,
//! arbitrary-size ints up to 4,300 digits, lone surrogates, the last duplicate key wins, a nesting limit).
//! English-only code.

use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

use super::{b64decode_strict, expanduser, outside_root, pathlib_str, py_int_digits, urlsplit, with_i, PostError,
            TEXT_TAR_ROOT};

/// `MINIMAX_H3_TAR_HEADER_MAX_ENCODED_CHARS`.
pub const TAR_HEADER_MAX_ENCODED_CHARS: usize = 64 * 1024;
/// `MINIMAX_H3_HTTP_READ_CHUNK_BYTES` (the reader's chunk).
const READ_CHUNK: u64 = 1024 * 1024;
/// Deepest container nesting CPython's json C scanner decodes inside SGLang's POST handler before
/// RecursionError: 9,994 measured on the real route under uvicorn (gate C-a cases `tar_header_depth_*`).
pub const PY_JSON_MAX_DEPTH: usize = 9_994;

/// A Python int in decimal (no leading zeros; "0" is never negative).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PyInt {
    pub neg: bool,
    pub digits: String,
}

impl PyInt {
    fn new(neg: bool, digits: &str) -> PyInt {
        let d = digits.trim_start_matches('0');
        let d = if d.is_empty() { "0" } else { d };
        PyInt { neg: neg && d != "0", digits: d.to_string() }
    }

    fn small(v: u64) -> PyInt {
        PyInt::new(false, &v.to_string())
    }

    fn u64(&self) -> Option<u64> {
        if self.neg { None } else { self.digits.parse().ok() }
    }

    fn is_positive(&self) -> bool {
        !self.neg && self.digits != "0"
    }

    fn show(&self) -> String {
        format!("{}{}", if self.neg { "-" } else { "" }, self.digits)
    }
}

/// A value `json.loads` returns. Strings are code points (a lone surrogate stays one, as in Python).
#[derive(Clone, Debug, PartialEq)]
pub enum PyVal {
    None,
    Bool(bool),
    Int(PyInt),
    Float(f64),
    Str(Vec<u32>),
    List(Vec<PyVal>),
    /// Insertion order of the first occurrence, value of the last (CPython's dict from a JSON object).
    Dict(Vec<(Vec<u32>, PyVal)>),
}

fn cps(s: &str) -> Vec<u32> {
    s.chars().map(|c| c as u32).collect()
}

/// A code-point string as Rust text (a lone surrogate becomes U+FFFD; only used where that cannot matter).
fn lossy(s: &[u32]) -> String {
    s.iter().map(|&c| char::from_u32(c).unwrap_or('\u{fffd}')).collect()
}

impl PyVal {
    fn get(&self, key: &str) -> Option<&PyVal> {
        match self {
            PyVal::Dict(kv) => {
                let k = cps(key);
                kv.iter().find(|(x, _)| *x == k).map(|(_, v)| v)
            }
            _ => None,
        }
    }

    fn truthy(&self) -> bool {
        match self {
            PyVal::None => false,
            PyVal::Bool(b) => *b,
            PyVal::Int(i) => i.digits != "0",
            PyVal::Float(f) => *f != 0.0,
            PyVal::Str(s) => !s.is_empty(),
            PyVal::List(l) => !l.is_empty(),
            PyVal::Dict(d) => !d.is_empty(),
        }
    }
}

/// Python's `str.isprintable` for one code point. Exact for Latin-1, the separators, the common format
/// characters, surrogates and private use; other unassigned / format code points count as printable.
fn py_printable(c: u32) -> bool {
    !matches!(c,
        0x00..=0x1f | 0x7f..=0xa0 | 0xad | 0x600..=0x605 | 0x61c | 0x6dd | 0x70f | 0x180e | 0x1680
        | 0x2000..=0x200f | 0x2028..=0x202f | 0x205f..=0x2064 | 0x2066..=0x206f | 0x3000 | 0xd800..=0xdfff
        | 0xe000..=0xf8ff | 0xfeff | 0xfff9..=0xfffb | 0xfffe | 0xffff | 0x110bd | 0x110cd | 0x1bca0..=0x1bca3
        | 0x1d173..=0x1d17a | 0xe0001 | 0xe0020..=0xe007f | 0xf0000..=0x10ffff)
}

/// Python `repr(str)`.
fn repr_str(s: &[u32]) -> String {
    let (sq, dq) = (s.contains(&('\'' as u32)), s.contains(&('"' as u32)));
    let q = if sq && !dq { '"' } else { '\'' };
    let mut out = String::from(q);
    for &c in s {
        match c {
            0x5c => out.push_str("\\\\"),
            0x0a => out.push_str("\\n"),
            0x0d => out.push_str("\\r"),
            0x09 => out.push_str("\\t"),
            c if c == q as u32 => {
                out.push('\\');
                out.push(q);
            }
            c if c < 0x20 || c == 0x7f => out.push_str(&format!("\\x{c:02x}")),
            c if c < 0x7f => out.push(char::from_u32(c).unwrap()),
            c if !py_printable(c) => out.push_str(&if c <= 0xff {
                format!("\\x{c:02x}")
            } else if c <= 0xffff {
                format!("\\u{c:04x}")
            } else {
                format!("\\U{c:08x}")
            }),
            c => out.push(char::from_u32(c).unwrap()),
        }
    }
    out.push(q);
    out
}

/// Python `repr(float)`.
fn repr_float(f: f64) -> String {
    if f.is_nan() {
        "nan".into()
    } else if f.is_infinite() {
        if f > 0.0 { "inf".into() } else { "-inf".into() }
    } else {
        crate::sgl_serve::py_str(&serde_json::Value::from(f))
    }
}

/// Python `repr` of a JSON value.
pub fn py_repr(v: &PyVal) -> String {
    match v {
        PyVal::None => "None".into(),
        PyVal::Bool(b) => if *b { "True".into() } else { "False".into() },
        PyVal::Int(i) => i.show(),
        PyVal::Float(f) => repr_float(*f),
        PyVal::Str(s) => repr_str(s),
        PyVal::List(l) => format!("[{}]", l.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        PyVal::Dict(d) => format!("{{{}}}", d.iter().map(|(k, x)| format!("{}: {}", repr_str(k), py_repr(x)))
                                              .collect::<Vec<_>>().join(", ")),
    }
}

/// Python `str` of a JSON value (`str(header.get("member") or "")`).
fn py_str_val(v: &PyVal) -> Vec<u32> {
    match v {
        PyVal::Str(s) => s.clone(),
        other => cps(&py_repr(other)),
    }
}

/// `json.loads(s)` (CPython 3.12, C scanner, strict): None where it raises.
pub fn py_json_loads(s: &str) -> Option<PyVal> {
    let c: Vec<char> = s.chars().collect();
    if c.first() == Some(&'\u{feff}') {
        return None;
    }
    let mut p = JsonParser { c: &c, i: 0 };
    p.ws();
    let v = p.value(0)?;
    p.ws();
    (p.i == c.len()).then_some(v)
}

struct JsonParser<'a> {
    c: &'a [char],
    i: usize,
}

impl JsonParser<'_> {
    fn ws(&mut self) {
        while matches!(self.c.get(self.i), Some(' ' | '\t' | '\n' | '\r')) {
            self.i += 1;
        }
    }

    fn lit(&mut self, w: &str) -> bool {
        let n = w.chars().count();
        if self.c.len() >= self.i + n && self.c[self.i..self.i + n].iter().copied().eq(w.chars()) {
            self.i += n;
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Option<PyVal> {
        match *self.c.get(self.i)? {
            '"' => {
                self.i += 1;
                self.string().map(PyVal::Str)
            }
            '{' => {
                if depth + 1 > PY_JSON_MAX_DEPTH {
                    return None;
                }
                self.i += 1;
                self.object(depth + 1)
            }
            '[' => {
                if depth + 1 > PY_JSON_MAX_DEPTH {
                    return None;
                }
                self.i += 1;
                self.array(depth + 1)
            }
            'n' if self.lit("null") => Some(PyVal::None),
            't' if self.lit("true") => Some(PyVal::Bool(true)),
            'f' if self.lit("false") => Some(PyVal::Bool(false)),
            'N' if self.lit("NaN") => Some(PyVal::Float(f64::NAN)),
            'I' if self.lit("Infinity") => Some(PyVal::Float(f64::INFINITY)),
            '-' if self.lit("-Infinity") => Some(PyVal::Float(f64::NEG_INFINITY)),
            '-' | '0'..='9' => self.number(),
            _ => None,
        }
    }

    fn number(&mut self) -> Option<PyVal> {
        let start = self.i;
        let digit = |p: &Self, k: usize| p.c.get(k).is_some_and(|c| c.is_ascii_digit());
        if self.c[self.i] == '-' {
            self.i += 1;
        }
        if self.c.get(self.i) == Some(&'0') {
            self.i += 1;
        } else if digit(self, self.i) {
            while digit(self, self.i) {
                self.i += 1;
            }
        } else {
            return None;
        }
        let mut float = false;
        if self.c.get(self.i) == Some(&'.') && digit(self, self.i + 1) {
            self.i += 1;
            while digit(self, self.i) {
                self.i += 1;
            }
            float = true;
        }
        if matches!(self.c.get(self.i), Some('e' | 'E')) {
            let mut k = self.i + 1;
            if matches!(self.c.get(k), Some('+' | '-')) {
                k += 1;
            }
            if digit(self, k) {
                while digit(self, k) {
                    k += 1;
                }
                self.i = k;
                float = true;
            }
        }
        let text: String = self.c[start..self.i].iter().collect();
        if float {
            text.parse::<f64>().ok().map(PyVal::Float)
        } else {
            let (neg, d) = match text.strip_prefix('-') {
                Some(d) => (true, d),
                None => (false, text.as_str()),
            };
            // int(str) refuses more than 4,300 digits (ValueError)
            (d.len() <= 4300).then(|| PyVal::Int(PyInt::new(neg, d)))
        }
    }

    fn hex4(&self, at: usize) -> Option<u32> {
        if at + 4 > self.c.len() {
            return None;
        }
        let mut v = 0u32;
        for k in 0..4 {
            v = v * 16 + self.c[at + k].to_digit(16)?;
        }
        Some(v)
    }

    fn string(&mut self) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        loop {
            let ch = *self.c.get(self.i)?;
            self.i += 1;
            match ch {
                '"' => return Some(out),
                '\\' => {
                    let e = *self.c.get(self.i)?;
                    self.i += 1;
                    match e {
                        '"' => out.push(0x22),
                        '\\' => out.push(0x5c),
                        '/' => out.push(0x2f),
                        'b' => out.push(0x08),
                        'f' => out.push(0x0c),
                        'n' => out.push(0x0a),
                        'r' => out.push(0x0d),
                        't' => out.push(0x09),
                        'u' => {
                            let mut u = self.hex4(self.i)?;
                            self.i += 4;
                            if (0xd800..=0xdbff).contains(&u)
                                && self.c.get(self.i) == Some(&'\\')
                                && self.c.get(self.i + 1) == Some(&'u')
                            {
                                if let Some(lo) = self.hex4(self.i + 2).filter(|lo| (0xdc00..=0xdfff).contains(lo)) {
                                    u = 0x10000 + ((u - 0xd800) << 10) + (lo - 0xdc00);
                                    self.i += 6;
                                }
                            }
                            out.push(u);
                        }
                        _ => return None,
                    }
                }
                c if (c as u32) < 0x20 => return None,
                c => out.push(c as u32),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Option<PyVal> {
        let mut kv: Vec<(Vec<u32>, PyVal)> = Vec::new();
        self.ws();
        if self.c.get(self.i) == Some(&'}') {
            self.i += 1;
            return Some(PyVal::Dict(kv));
        }
        loop {
            if self.c.get(self.i) != Some(&'"') {
                return None;
            }
            self.i += 1;
            let k = self.string()?;
            self.ws();
            if self.c.get(self.i) != Some(&':') {
                return None;
            }
            self.i += 1;
            self.ws();
            let v = self.value(depth)?;
            match kv.iter_mut().find(|(x, _)| *x == k) {
                Some(slot) => slot.1 = v,
                None => kv.push((k, v)),
            }
            self.ws();
            match self.c.get(self.i) {
                Some('}') => {
                    self.i += 1;
                    return Some(PyVal::Dict(kv));
                }
                Some(',') => {
                    self.i += 1;
                    self.ws();
                }
                _ => return None,
            }
        }
    }

    fn array(&mut self, depth: usize) -> Option<PyVal> {
        let mut out = Vec::new();
        self.ws();
        if self.c.get(self.i) == Some(&']') {
            self.i += 1;
            return Some(PyVal::List(out));
        }
        loop {
            out.push(self.value(depth)?);
            self.ws();
            match self.c.get(self.i) {
                Some(']') => {
                    self.i += 1;
                    return Some(PyVal::List(out));
                }
                Some(',') => {
                    self.i += 1;
                    self.ws();
                }
                _ => return None,
            }
        }
    }
}

/// The exact integer value of a finite float's truncation (Python `int(float)`).
fn float_int(f: f64) -> PyInt {
    let t = f.trunc();
    if t.abs() < 9.0e15 {
        return PyInt::new(t < 0.0, &(t.abs() as u64).to_string());
    }
    let bits = t.abs().to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1075;
    let mant = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    // mant * 2^exp in base 1e9 limbs (exp > 0 here)
    let mut limbs: Vec<u64> = vec![mant % 1_000_000_000, (mant / 1_000_000_000) % 1_000_000_000, mant / 1_000_000_000_000_000_000];
    for _ in 0..exp {
        let mut carry = 0u64;
        for l in limbs.iter_mut() {
            let v = *l * 2 + carry;
            *l = v % 1_000_000_000;
            carry = v / 1_000_000_000;
        }
        if carry > 0 {
            limbs.push(carry);
        }
    }
    while limbs.len() > 1 && *limbs.last().unwrap() == 0 {
        limbs.pop();
    }
    let mut s = limbs.last().unwrap().to_string();
    for l in limbs.iter().rev().skip(1) {
        s.push_str(&format!("{l:09}"));
    }
    PyInt::new(t < 0.0, &s)
}

/// Why `int(v)` fails: TypeError / ValueError (SGLang maps both to one 400) or OverflowError (a 500).
enum IntErr {
    Value,
    Overflow,
}

/// Python `int(v)` of a JSON value.
fn py_int(v: &PyVal) -> Result<PyInt, IntErr> {
    match v {
        PyVal::Bool(b) => Ok(PyInt::small(*b as u64)),
        PyVal::Int(i) => Ok(i.clone()),
        PyVal::Float(f) if f.is_nan() => Err(IntErr::Value),
        PyVal::Float(f) if f.is_infinite() => Err(IntErr::Overflow),
        PyVal::Float(f) => Ok(float_int(*f)),
        PyVal::Str(s) => {
            if s.iter().any(|&c| char::from_u32(c).is_none()) {
                return Err(IntErr::Value);
            }
            py_int_digits(&lossy(s)).map(|(neg, d)| PyInt::new(neg, &d)).ok_or(IntErr::Value)
        }
        PyVal::None | PyVal::List(_) | PyVal::Dict(_) => Err(IntErr::Value),
    }
}

type Parsed = (String, PyInt, PyInt, Option<Vec<u32>>);

/// `_parse_tar_member_uri`: (tar path, offset, size, member). The header may nest ~10k containers deep;
/// parsing, repr and drop recurse, so they run on a thread with a large stack.
fn parse_tar_member_uri(uri: &str) -> Result<Parsed, PostError> {
    let u = uri.to_string();
    std::thread::Builder::new()
        .name("mxh3-tar-header".into())
        .stack_size(512 << 20)
        .spawn(move || parse_tar_member_uri_inner(&u))
        .map_err(|e| PostError::internal(format!("tar header thread: {e}")))?
        .join()
        .map_err(|_| PostError::internal("tar header thread panicked"))?
}

fn parse_tar_member_uri_inner(uri: &str) -> Result<Parsed, PostError> {
    let rest = if let Some(r) = uri.strip_prefix("tar+offset://") {
        r
    } else if let Some(r) = uri.strip_prefix("tar+b64header://") {
        r
    } else {
        return Err(PostError::bad("unsupported tar material URI"));
    };
    let (tar_path, encoded) = rest
        .rsplit_once(':')
        .ok_or_else(|| PostError::bad("tar material URI must contain '<tar_path>:<encoded_header>'"))?;
    let n = encoded.chars().count();
    if n > TAR_HEADER_MAX_ENCODED_CHARS {
        return Err(PostError::bad("tar material URI encoded header is too large"));
    }
    let invalid = || PostError::bad("tar material URI has an invalid encoded header");
    let mut padded = encoded.as_bytes().to_vec();
    padded.extend(std::iter::repeat(b'=').take((4 - n % 4) % 4));
    if !padded.is_ascii() {
        return Err(invalid());
    }
    let raw = b64decode_strict(&padded).ok_or_else(invalid)?;
    let text = String::from_utf8(raw).map_err(|_| invalid())?;
    let header = py_json_loads(&text).ok_or_else(invalid)?;
    if !matches!(header, PyVal::Dict(_)) {
        return Err(PostError::bad("tar material URI header must be a JSON object"));
    }
    let schema = header.get("schema");
    if schema != Some(&PyVal::Str(cps("sglang.tar_member_ref/v1"))) {
        return Err(PostError::bad(format!("unsupported tar material header schema: {}",
                                          py_repr(schema.unwrap_or(&PyVal::None)))));
    }
    let need = "tar material header requires integer offset_data and size";
    let int_of = |k: &str| -> Result<PyInt, PostError> {
        match header.get(k).map(py_int) {
            None | Some(Err(IntErr::Value)) => Err(PostError::bad(need)),
            Some(Err(IntErr::Overflow)) => Err(PostError::internal("cannot convert float infinity to integer")),
            Some(Ok(i)) => Ok(i),
        }
    };
    let offset = int_of("offset_data")?;
    let size = int_of("size")?;
    if offset.neg || size.neg {
        return Err(PostError::bad("tar material offset_data and size must be non-negative"));
    }
    let member = header.get("member").filter(|m| m.truthy()).map(py_str_val).filter(|m| !m.is_empty());
    Ok((tar_path.to_string(), offset, size, member))
}

/// `_stream_tar_member_material` for condition `i`: the member's bytes.
pub(super) fn read_tar_member(fd: &super::FrontDoor, i: usize, uri: &str) -> Result<Vec<u8>, PostError> {
    read_tar_member_named(fd, i, uri).map(|(b, _)| b)
}

/// [`read_tar_member`] plus the member name as SGLang keeps it (`str(header.get("member") or "") or None`), whose
/// suffix names the localized file.
pub(super) fn read_tar_member_named(fd: &super::FrontDoor, i: usize, uri: &str)
                                    -> Result<(Vec<u8>, Option<String>), PostError> {
    let (tar_path, offset, size, member) = parse_tar_member_uri(uri)?;
    // Path(tar_path).expanduser()
    let shown = pathlib_str(&expanduser(&pathlib_str(&tar_path)).map_err(PostError::internal)?);
    if !size.is_positive() {
        return Err(PostError::bad("tar material payload is empty"));
    }
    let p = PathBuf::from(&shown);
    if outside_root(fd, &p) {
        return Err(PostError::bad(with_i(TEXT_TAR_ROOT, i)));
    }
    let meta = std::fs::metadata(&p).ok().filter(|m| m.is_file()).ok_or_else(|| {
        PostError::internal(format!("tar material source does not exist or is not a file: {shown}"))
    })?;
    let source_size = meta.len();
    let off = offset.u64().filter(|&o| o <= source_size);
    let sz = off.and_then(|o| size.u64().filter(|&s| s <= source_size - o));
    let (off, sz) = match (off, sz) {
        (Some(o), Some(s)) => (o, s),
        _ => {
            let available = off.map_or(0, |o| source_size - o);
            return Err(PostError::bad(format!("tar material payload is truncated: expected {} bytes, only {available} \
                                               available", size.show())));
        }
    };
    // the output file's suffix comes from the member name through urlsplit, which may raise ValueError
    if let Some(m) = &member {
        urlsplit(&lossy(m)).map_err(PostError::bad)?;
    }
    let mut f = std::fs::File::open(&p).map_err(|e| PostError::internal(format!("{shown}: {e}")))?;
    f.seek(SeekFrom::Start(off)).map_err(|e| PostError::internal(format!("{shown}: {e}")))?;
    let mut out = Vec::with_capacity(sz as usize);
    let mut remaining = sz;
    while remaining > 0 {
        let want = remaining.min(READ_CHUNK) as usize;
        let start = out.len();
        out.resize(start + want, 0);
        let got = f.read(&mut out[start..]).map_err(|e| PostError::internal(format!("{shown}: {e}")))?;
        out.truncate(start + got);
        if got == 0 {
            return Err(PostError::bad(format!("tar material payload is truncated with {remaining} bytes left")));
        }
        remaining -= got as u64;
    }
    Ok((out, member.as_ref().map(|m| lossy(m))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(h: &str) -> String {
        const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let b = h.as_bytes();
        let mut s = String::new();
        for c in b.chunks(3) {
            let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            for k in 0..=c.len() {
                s.push(A[((n >> (18 - 6 * k)) & 63) as usize] as char);
            }
        }
        s
    }

    #[test]
    fn json_like_python() {
        let l = |s: &str| py_json_loads(s);
        assert_eq!(l(" {\"a\": 1, \"a\": 2, \"b\": [true, null]} "),
                   Some(PyVal::Dict(vec![(cps("a"), PyVal::Int(PyInt::small(2))),
                                         (cps("b"), PyVal::List(vec![PyVal::Bool(true), PyVal::None]))])));
        assert!(matches!(l("NaN"), Some(PyVal::Float(f)) if f.is_nan()));
        assert_eq!(l("-Infinity"), Some(PyVal::Float(f64::NEG_INFINITY)));
        assert_eq!(l("1e400"), Some(PyVal::Float(f64::INFINITY)));
        assert_eq!(l("-0"), Some(PyVal::Int(PyInt::small(0))));
        assert_eq!(l("\"\\ud800x\\ud83d\\ude00\""), Some(PyVal::Str(vec![0xd800, 'x' as u32, 0x1f600])));
        for bad in ["01", "1.", ".5", "+1", "[1,]", "{\"a\":1,}", "{'a':1}", "\"\t\"", "\"\\x\"", "\u{feff}1", "1 2", "",
                    "\"\\u12\""] {
            assert_eq!(l(bad), None, "{bad:?}");
        }
        assert_eq!(l(&format!("1{}", "0".repeat(4300))), None);
        assert!(l(&format!("1{}", "0".repeat(4299))).is_some());
        // nesting: through parse_tar_member_uri (its big-stack thread)
        let deep = |d: usize| {
            let h = format!("{{\"schema\": {}1{}}}", "[".repeat(d - 1), "]".repeat(d - 1));
            parse_tar_member_uri(&format!("tar+offset://x:{}", enc(&h))).unwrap_err().detail
        };
        assert!(deep(PY_JSON_MAX_DEPTH).starts_with("unsupported tar material header schema: [[[["));
        assert_eq!(deep(PY_JSON_MAX_DEPTH + 1), "tar material URI has an invalid encoded header");
    }

    #[test]
    fn python_reprs_and_ints() {
        assert_eq!(py_repr(&py_json_loads("[\"it's\", \"a\\u0000\\u00a0\\u00e9\", 1.0, 1e16, -0.0, {\"k\": false}]").unwrap()),
                   "[\"it's\", 'a\\x00\\xa0\u{e9}', 1.0, 1e+16, -0.0, {'k': False}]");
        assert_eq!(float_int(1e20).show(), "100000000000000000000");
        assert_eq!(float_int(-1.5e300).digits.len(), 301);
        assert_eq!(float_int(-2.7).show(), "-2");
        assert_eq!(float_int(9007199254740993.0).show(), "9007199254740992");
        assert!(matches!(py_int(&PyVal::Str(cps(" 1_000 "))), Ok(i) if i.show() == "1000"));
        assert!(matches!(py_int(&PyVal::Float(f64::INFINITY)), Err(IntErr::Overflow)));
        assert!(matches!(py_int(&PyVal::Bool(true)), Ok(i) if i.show() == "1"));
    }

    #[test]
    fn header_texts() {
        let hdr = |h: &str| format!("tar+b64header:///x.tar:{}", enc(h));
        let e = |u: &str| parse_tar_member_uri(u).unwrap_err();
        assert_eq!(e("tar+offset:/x.tar:abc"), PostError::bad("unsupported tar material URI"));
        assert_eq!(e("tar+offset://x.tar"), PostError::bad("tar material URI must contain '<tar_path>:<encoded_header>'"));
        assert_eq!(e(&format!("tar+offset://x:{}", "A".repeat(65537))), PostError::bad("tar material URI encoded header is too large"));
        let inv = PostError::bad("tar material URI has an invalid encoded header");
        assert_eq!(e("tar+offset://x:QUJD$"), inv);
        assert_eq!(e("tar+offset://x:Q"), inv);
        assert_eq!(e("tar+offset://x:\u{e9}AAA"), inv);
        assert_eq!(e(&hdr("{\"schema\": ")), inv);
        assert_eq!(e("tar+offset://x:_w"), inv); // 0xff: not UTF-8
        assert_eq!(e(&hdr("[1]")), PostError::bad("tar material URI header must be a JSON object"));
        assert_eq!(e(&hdr("{}")), PostError::bad("unsupported tar material header schema: None"));
        assert_eq!(e(&hdr("{\"schema\": [\"v1\", 2.5]}")), PostError::bad("unsupported tar material header schema: ['v1', 2.5]"));
        let s = "\"schema\": \"sglang.tar_member_ref/v1\"";
        let need = PostError::bad("tar material header requires integer offset_data and size");
        assert_eq!(e(&hdr(&format!("{{{s}, \"size\": 3}}"))), need);
        assert_eq!(e(&hdr(&format!("{{{s}, \"offset_data\": \"x\", \"size\": 3}}"))), need);
        assert_eq!(e(&hdr(&format!("{{{s}, \"offset_data\": null, \"size\": 3}}"))), need);
        assert_eq!(e(&hdr(&format!("{{{s}, \"offset_data\": NaN, \"size\": 3}}"))), need);
        assert_eq!(e(&hdr(&format!("{{{s}, \"offset_data\": Infinity, \"size\": 3}}"))).status, 500);
        assert_eq!(e(&hdr(&format!("{{{s}, \"offset_data\": -1, \"size\": 3}}"))),
                   PostError::bad("tar material offset_data and size must be non-negative"));
        let (p, o, z, m) = parse_tar_member_uri(&format!("tar+offset://~/a::b:{}",
            enc(&format!("{{{s}, \"offset_data\": \"5\", \"size\": 2.9, \"member\": 7}}")))).unwrap();
        assert_eq!((p.as_str(), o.show(), z.show(), m), ("~/a::b", "5".into(), "2".into(), Some(cps("7"))));
        // b64decode(validate=True) after padding: trailing '=' past a full quantum is accepted, '-_' and '+/' both
        let ok = enc(&format!("{{{s}, \"offset_data\": 0, \"size\": 1}}"));
        assert!(parse_tar_member_uri(&format!("tar+offset://x:{}", ok.replace('-', "+").replace('_', "/"))).is_ok());
    }

    #[test]
    fn member_reads_and_errors() {
        let dir = std::env::temp_dir().join(format!("mxh3-front-tar-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("jail")).unwrap();
        let tar = dir.join("jail/a.tar");
        std::fs::write(&tar, b"0123456789abcdef").unwrap();
        let fd = |root: Option<&std::path::Path>| super::super::FrontDoor {
            libs: None, remote_media: true, local_media_root: root.map(|r| std::fs::canonicalize(r).unwrap()),
            http_timeout: std::time::Duration::from_secs(1), reservation: None, reservation_ref2va: None,
            ref2va: None };
        let s = "\"schema\": \"sglang.tar_member_ref/v1\"";
        let uri = |path: &std::path::Path, extra: &str| {
            format!("tar+offset://{}:{}", path.display(), enc(&format!("{{{s}{extra}}}")))
        };
        let open = fd(None);
        let r = |u: &str| read_tar_member(&open, 1, u);
        assert_eq!(r(&uri(&tar, ", \"offset_data\": 4, \"size\": 3")).unwrap(), b"456");
        assert_eq!(r(&uri(&tar, ", \"offset_data\": 0, \"size\": 16, \"member\": \"x.png\"")).unwrap().len(), 16);
        assert_eq!(r(&uri(&tar, ", \"offset_data\": 4, \"size\": 0")).unwrap_err(), PostError::bad("tar material payload is empty"));
        assert_eq!(r(&uri(&tar, ", \"offset_data\": 10, \"size\": 7")).unwrap_err(),
                   PostError::bad("tar material payload is truncated: expected 7 bytes, only 6 available"));
        assert_eq!(r(&uri(&tar, ", \"offset_data\": 99, \"size\": 1e30")).unwrap_err(),
                   PostError::bad("tar material payload is truncated: expected 1000000000000000019884624838656 bytes, only 0 available"));
        assert_eq!(r(&uri(&tar, ", \"offset_data\": 0, \"size\": 1, \"member\": \"//[x\"")).unwrap_err(),
                   PostError::bad("Invalid IPv6 URL"));
        let gone = dir.join("missing.tar");
        assert_eq!(r(&uri(&gone, ", \"offset_data\": 0, \"size\": 1")).unwrap_err().status, 500);
        assert_eq!(r(&uri(&dir, ", \"offset_data\": 0, \"size\": 1")).unwrap_err().status, 500);
        // the media-root switch: after the URI checks, before the file
        let jail = fd(Some(&dir.join("jail")));
        let rj = |u: &str| read_tar_member(&jail, 1, u);
        assert_eq!(rj(&uri(&tar, ", \"offset_data\": 4, \"size\": 3")).unwrap(), b"456");
        let refused = PostError::bad(TEXT_TAR_ROOT.replace("{i}", "1"));
        assert_eq!(rj(&uri(&gone, ", \"offset_data\": 0, \"size\": 1")).unwrap_err(), refused);
        assert_eq!(rj(&uri(&dir.join("jail/../jail/../missing.tar"), ", \"offset_data\": 0, \"size\": 1")).unwrap_err(), refused);
        assert_eq!(rj(&uri(&gone, ", \"offset_data\": 0, \"size\": 0")).unwrap_err(), PostError::bad("tar material payload is empty"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
