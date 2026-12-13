//! P4.2-a: a dependency-free `safetensors` reader.
//!
//! # Why this exists
//!
//! C1, the H3 load contract, requires that the two H3 VAEs are read as
//! `safetensors` DIRECTLY -- no conversion step, because a conversion is one more
//! silent drift surface. This module supplies the thin, dependency-free reader every
//! component uses: the VAEs, the DiT and the text tower.
//!
//! The format is small enough to read without a JSON dependency, which keeps this
//! crate dependency-light on purpose (the same reason [`crate::npy`] is
//! hand-rolled):
//!
//! ```text
//! [0..8)          u64 little-endian header length N
//! [8..8+N)        a JSON object: { "__metadata__"?: {..}, "<tensor>": {
//!                     "dtype": "F32", "shape": [..], "data_offsets": [b, e] } }
//! [8+N..)         the tensor payloads; offsets are relative to 8+N
//! ```
//!
//! Parsing is deliberately strict: a header whose declared length runs past the
//! buffer, a tensor whose `data_offsets` run past the payload, an offset pair
//! whose length disagrees with `dtype x shape`, a duplicate name, an unsupported
//! dtype and a missing name are all explicit errors. The fail-loud property is
//! the point: C1 says the VAE weights must never be half-loaded silently.
//!
//! # What it does not do
//!
//! It does not mmap, does not own the file, and does not know about H3 tensor
//! NAMES: it turns a byte slice into named tensors (or into a
//! [`crate::vae::tensors::TensorBag`] of `f32`), and the callers that know the
//! checkpoint layout (P4.2-a's VAE sourcing) select the names.

use crate::vae::tensors::TensorBag;

/// The dtypes the safetensors spec defines. `bag` accepts the float ones; the
/// integer ones are reported so a caller can see that a file carries them
/// (`num_batches_tracked` is an ordinary `I64` in diffusers VAEs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StDtype {
    /// `F64`.
    F64,
    /// `F32`.
    F32,
    /// `F16`.
    F16,
    /// `BF16`.
    BF16,
    /// `I64`.
    I64,
    /// `I32`.
    I32,
    /// `I16`.
    I16,
    /// `I8`.
    I8,
    /// `U8`.
    U8,
    /// `BOOL`.
    Bool,
}

impl StDtype {
    /// Parse the spec's name.
    pub fn parse(name: &str) -> Result<Self, String> {
        Ok(match name {
            "F64" => Self::F64,
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "I64" => Self::I64,
            "I32" => Self::I32,
            "I16" => Self::I16,
            "I8" => Self::I8,
            "U8" => Self::U8,
            "BOOL" => Self::Bool,
            other => return Err(format!("safetensors: unsupported dtype {other:?}")),
        })
    }

    /// The spec's name.
    pub fn name(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::Bool => "BOOL",
        }
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }

    /// Whether [`crate::vae::tensors::TensorBag`] can hold it.
    pub fn is_float(self) -> bool {
        matches!(self, Self::F64 | Self::F32 | Self::F16 | Self::BF16)
    }
}

/// One tensor's header entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StTensor {
    /// The tensor name as it appears in the header.
    pub name: String,
    /// Its dtype.
    pub dtype: StDtype,
    /// Its shape (row-major).
    pub shape: Vec<usize>,
    /// `data_offsets[0]`, relative to the payload start.
    pub begin: usize,
    /// `data_offsets[1]`, relative to the payload start.
    pub end: usize,
}

impl StTensor {
    /// The flat element count.
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// The byte length the shape/dtype implies.
    pub fn expected_bytes(&self) -> usize {
        self.elements() * self.dtype.size()
    }
}

/// A parsed safetensors header plus the payload window.
#[derive(Clone, Debug)]
pub struct StFile {
    /// Header length as declared by the file.
    pub header_len: usize,
    /// Where the payload starts (`8 + header_len`).
    pub data_start: usize,
    /// The tensor entries, in header order.
    pub tensors: Vec<StTensor>,
}

impl StFile {
    /// Parse the header of `buf` (the whole file, or at least header + payload).
    pub fn parse(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 8 {
            return Err(format!(
                "safetensors: file is {} bytes, need at least the 8-byte header length",
                buf.len()
            ));
        }
        let mut len_bytes = [0u8; 8];
        len_bytes.copy_from_slice(&buf[..8]);
        let header_len = u64::from_le_bytes(len_bytes) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| "safetensors: header length overflows".to_string())?;
        if data_start > buf.len() {
            return Err(format!(
                "safetensors: header length {header_len} runs past the {} byte buffer",
                buf.len()
            ));
        }
        let header = std::str::from_utf8(&buf[8..data_start])
            .map_err(|exc| format!("safetensors: header is not UTF-8: {exc}"))?;
        let value = JsonParser::new(header).parse()?;
        let object = match value {
            Json::Object(entries) => entries,
            _ => return Err("safetensors: header is not a JSON object".to_string()),
        };
        let payload_len = buf.len() - data_start;
        let mut tensors = Vec::new();
        let mut seen: Vec<&str> = Vec::new();
        for (name, value) in &object {
            if name == "__metadata__" {
                continue;
            }
            if seen.contains(&name.as_str()) {
                return Err(format!("safetensors: duplicate tensor {name:?}"));
            }
            seen.push(name.as_str());
            tensors.push(parse_entry(name, value, payload_len)?);
        }
        Ok(Self {
            header_len,
            data_start,
            tensors,
        })
    }

    /// The tensor names, in header order.
    pub fn names(&self) -> Vec<&str> {
        self.tensors.iter().map(|t| t.name.as_str()).collect()
    }

    /// One tensor's header entry.
    pub fn tensor(&self, name: &str) -> Option<&StTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Read one tensor as `f32`, converting from `F32`/`F64`/`F16`/`BF16`.
    ///
    /// Integer and boolean dtypes are rejected by name: a VAE weight that is not
    /// a float is a layout mistake, and C1 wants that to be loud.
    pub fn read_f32(&self, buf: &[u8], name: &str) -> Result<Vec<f32>, String> {
        let tensor = self
            .tensor(name)
            .ok_or_else(|| format!("safetensors: no tensor named {name:?}"))?;
        if !tensor.dtype.is_float() {
            return Err(format!(
                "safetensors: tensor {name:?} is {}, not a float type",
                tensor.dtype.name()
            ));
        }
        let bytes = &buf[self.data_start + tensor.begin..self.data_start + tensor.end];
        let out = match tensor.dtype {
            StDtype::F32 => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            StDtype::F64 => bytes
                .chunks_exact(8)
                .map(|c| {
                    f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32
                })
                .collect(),
            StDtype::F16 => bytes
                .chunks_exact(2)
                .map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            StDtype::BF16 => bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => {
                return Err(format!(
                    "safetensors: tensor {name:?} is {} (unreachable after the float check)",
                    other.name()
                ))
            }
        };
        Ok(out)
    }

    /// Build a [`TensorBag`] from the named tensors.
    ///
    /// The bag validates its own invariants on insert, so a name/shape/payload
    /// disagreement cannot pass silently here either.
    pub fn bag(&self, buf: &[u8], names: &[&str]) -> Result<TensorBag, String> {
        let mut bag = TensorBag::new();
        for name in names {
            let tensor = self
                .tensor(name)
                .ok_or_else(|| format!("safetensors: no tensor named {name:?}"))?;
            let data = self.read_f32(buf, name)?;
            bag.insert(name, &tensor.shape, data)?;
        }
        bag.validate()?;
        Ok(bag)
    }
}

pub(crate) fn parse_entry(
    name: &str,
    value: &Json,
    payload_len: usize,
) -> Result<StTensor, String> {
    let fields = match value {
        Json::Object(entries) => entries,
        _ => return Err(format!("safetensors: entry {name:?} is not an object")),
    };
    let mut dtype = None;
    let mut shape = None;
    let mut offsets = None;
    for (key, value) in fields {
        match key.as_str() {
            "dtype" => {
                let text = value
                    .as_str()
                    .ok_or_else(|| format!("safetensors: {name:?}.dtype is not a string"))?;
                dtype = Some(StDtype::parse(text)?);
            }
            "shape" => {
                let items = value
                    .as_array()
                    .ok_or_else(|| format!("safetensors: {name:?}.shape is not an array"))?;
                let mut dims = Vec::new();
                for item in items {
                    let dim = item
                        .as_usize()
                        .ok_or_else(|| format!("safetensors: {name:?}.shape has a non-integer"))?;
                    dims.push(dim);
                }
                shape = Some(dims);
            }
            "data_offsets" => {
                let items = value
                    .as_array()
                    .ok_or_else(|| format!("safetensors: {name:?}.data_offsets is not an array"))?;
                if items.len() != 2 {
                    return Err(format!(
                        "safetensors: {name:?}.data_offsets has {} entries, want 2",
                        items.len()
                    ));
                }
                let begin = items[0].as_usize().ok_or_else(|| {
                    format!("safetensors: {name:?}.data_offsets[0] is not a usize")
                })?;
                let end = items[1].as_usize().ok_or_else(|| {
                    format!("safetensors: {name:?}.data_offsets[1] is not a usize")
                })?;
                offsets = Some((begin, end));
            }
            other => {
                return Err(format!(
                    "safetensors: entry {name:?} has an unknown field {other:?}"
                ))
            }
        }
    }
    let dtype = dtype.ok_or_else(|| format!("safetensors: entry {name:?} has no dtype"))?;
    let shape = shape.ok_or_else(|| format!("safetensors: entry {name:?} has no shape"))?;
    let (begin, end) =
        offsets.ok_or_else(|| format!("safetensors: entry {name:?} has no data_offsets"))?;
    if begin > end {
        return Err(format!(
            "safetensors: {name:?} has data_offsets [{begin}, {end}] (begin > end)"
        ));
    }
    if end > payload_len {
        return Err(format!(
            "safetensors: {name:?} ends at {end}, past the {payload_len} byte payload"
        ));
    }
    let tensor = StTensor {
        name: name.to_string(),
        dtype,
        shape,
        begin,
        end,
    };
    if tensor.expected_bytes() != end - begin {
        return Err(format!(
            "safetensors: {name:?} is {} x {} = {} bytes, but data_offsets span {}",
            tensor.elements(),
            dtype.name(),
            tensor.expected_bytes(),
            end - begin
        ));
    }
    Ok(tensor)
}

/// `f16` bits to `f32` (the spec's `F16`).
pub fn half_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) as u32;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x3ff) as u32;
    let out = if exponent == 0 {
        if mantissa == 0 {
            sign << 31
        } else {
            // Subnormal: normalise it.
            let mut mantissa = mantissa;
            let mut exponent = 127 - 15 + 1;
            while mantissa & 0x400 == 0 {
                mantissa <<= 1;
                exponent -= 1;
            }
            mantissa &= 0x3ff;
            (sign << 31) | ((exponent as u32) << 23) | (mantissa << 13)
        }
    } else if exponent == 0x1f {
        (sign << 31) | (0xff << 23) | (mantissa << 13)
    } else {
        (sign << 31) | ((exponent + 127 - 15) << 23) | (mantissa << 13)
    };
    f32::from_bits(out)
}

/// `bfloat16` bits to `f32` (the spec's `BF16`): the top half of an `f32`.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

// ---------------------------------------------------------------------------
// A minimal JSON reader: objects, arrays, strings and unsigned integers. That
// is exactly what a safetensors header contains, and nothing more is accepted.
// ---------------------------------------------------------------------------
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Json {
    Object(Vec<(String, Json)>),
    Array(Vec<Json>),
    String(String),
    Number(u64),
}

impl Json {
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(text) => Some(text),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }

    pub(crate) fn as_usize(&self) -> Option<usize> {
        match self {
            Json::Number(value) => Some(*value as usize),
            _ => None,
        }
    }

    /// One field of a JSON object, if this value is an object and has that key.
    pub(crate) fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The entries of a JSON object.
    pub(crate) fn entries(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Object(entries) => Some(entries),
            _ => None,
        }
    }
}

pub(crate) struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    pub(crate) fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    pub(crate) fn parse(mut self) -> Result<Json, String> {
        let value = self.value()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!(
                "safetensors: trailing data at byte {} of the header",
                self.pos
            ));
        }
        Ok(value)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(c) if c.is_ascii_digit() => self.number(),
            other => Err(format!("safetensors: unexpected JSON token {other:?}")),
        }
    }

    fn object(&mut self) -> Result<Json, String> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("safetensors: expected ':' in the header object".to_string());
            }
            self.pos += 1;
            let value = self.value()?;
            entries.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Object(entries));
                }
                other => {
                    return Err(format!(
                        "safetensors: expected ',' or '}}' in the header object, got {other:?}"
                    ))
                }
            }
        }
    }

    fn array(&mut self) -> Result<Json, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Array(items));
                }
                other => {
                    return Err(format!(
                        "safetensors: expected ',' or ']' in an array, got {other:?}"
                    ))
                }
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("safetensors: expected a JSON string".to_string());
        }
        self.pos += 1;
        let mut out = String::new();
        loop {
            let byte = self
                .peek()
                .ok_or_else(|| "safetensors: unterminated JSON string".to_string())?;
            self.pos += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let escaped = self
                        .peek()
                        .ok_or_else(|| "safetensors: unterminated escape".to_string())?;
                    self.pos += 1;
                    match escaped {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'r' => out.push('\r'),
                        other => {
                            return Err(format!(
                                "safetensors: unsupported escape \\{}",
                                other as char
                            ))
                        }
                    }
                }
                other => out.push(other as char),
            }
        }
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        while self.peek().map(|c| c.is_ascii_digit()) == Some(true) {
            self.pos += 1;
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|exc| format!("safetensors: bad number: {exc}"))?;
        text.parse::<u64>()
            .map(Json::Number)
            .map_err(|exc| format!("safetensors: bad integer {text:?}: {exc}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a valid safetensors buffer from (name, dtype, shape, payload).
    fn build(entries: &[(&str, &str, &[usize], usize)]) -> Vec<u8> {
        let mut header = String::from("{");
        let mut offset = 0usize;
        for (index, (name, dtype, shape, bytes)) in entries.iter().enumerate() {
            if index > 0 {
                header.push(',');
            }
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
                dims.join(","),
                offset + bytes
            ));
            offset += bytes;
        }
        header.push('}');
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.resize(8 + header.len() + offset, 0);
        out
    }

    /// Split a buffer built by [`build`] into its header text and payload.
    fn split(buf: &[u8]) -> (String, Vec<u8>) {
        let mut len_bytes = [0u8; 8];
        len_bytes.copy_from_slice(&buf[..8]);
        let header_len = u64::from_le_bytes(len_bytes) as usize;
        let header = String::from_utf8(buf[8..8 + header_len].to_vec()).expect("utf8 header");
        (header, buf[8 + header_len..].to_vec())
    }

    /// Re-emit a file from a patched header, keeping the length field honest.
    fn rebuild(header: &str, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn parses_a_two_tensor_file_and_reads_the_payload() {
        // 2 x 3 f32, then 4 i64 (an integer tensor is legal in the file).
        let mut buf = build(&[("w", "F32", &[2, 3], 24), ("n", "I64", &[4], 32)]);
        let base = buf.len() - 56;
        for (index, value) in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].iter().enumerate() {
            buf[base + index * 4..base + index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        let file = StFile::parse(&buf).expect("parse");
        assert_eq!(file.names(), vec!["w", "n"]);
        assert_eq!(file.tensor("w").unwrap().shape, vec![2, 3]);
        assert_eq!(file.tensor("w").unwrap().elements(), 6);
        assert_eq!(
            file.read_f32(&buf, "w").unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        // An integer tensor is visible but refused by the f32 reader.
        assert!(file
            .read_f32(&buf, "n")
            .unwrap_err()
            .contains("not a float type"));
        assert!(file
            .read_f32(&buf, "missing")
            .unwrap_err()
            .contains("no tensor"));
    }

    #[test]
    fn builds_a_tensor_bag_from_named_tensors() {
        let mut buf = build(&[("a", "F32", &[2], 8), ("b", "F32", &[1, 2], 8)]);
        let base = buf.len() - 16;
        for (index, value) in [7.0f32, 8.0, 9.0, 10.0].iter().enumerate() {
            buf[base + index * 4..base + index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        let file = StFile::parse(&buf).expect("parse");
        let bag = file.bag(&buf, &["a", "b"]).expect("bag");
        assert_eq!(bag.len(), 2);
        assert_eq!(bag.get("a").unwrap().data(), &[7.0, 8.0]);
        assert_eq!(bag.get("b").unwrap().shape(), &[1, 2]);
        assert_eq!(bag.total_elems(), 4);
    }

    #[test]
    fn f16_and_bf16_convert_to_f32() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert_eq!(half_to_f32(0x7c00), f32::INFINITY);
        assert!(half_to_f32(0x0001) > 0.0); // subnormal, not flushed to zero
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc000), -2.0);

        let mut header = String::from(
            "{\"h\":{\"dtype\":\"F16\",\"shape\":[2],\"data_offsets\":[0,4]},\
             \"b\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[4,8]}}",
        );
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        buf.extend_from_slice(&0x3c00u16.to_le_bytes()); // 1.0
        buf.extend_from_slice(&0x4000u16.to_le_bytes()); // 2.0
        buf.extend_from_slice(&0x3f80u16.to_le_bytes()); // 1.0
        buf.extend_from_slice(&0xc000u16.to_le_bytes()); // -2.0
        header.clear();
        let file = StFile::parse(&buf).expect("parse");
        assert_eq!(file.read_f32(&buf, "h").unwrap(), vec![1.0, 2.0]);
        assert_eq!(file.read_f32(&buf, "b").unwrap(), vec![1.0, -2.0]);
    }

    #[test]
    fn rejects_a_buffer_shorter_than_the_header_length_field() {
        assert!(StFile::parse(&[0, 1, 2]).unwrap_err().contains("at least"));
    }

    #[test]
    fn rejects_a_header_that_runs_past_the_buffer() {
        let mut buf = 100u64.to_le_bytes().to_vec();
        buf.extend_from_slice(b"{}");
        assert!(StFile::parse(&buf).unwrap_err().contains("runs past"));
    }

    #[test]
    fn rejects_malformed_json_and_non_object_headers() {
        let mut buf = 2u64.to_le_bytes().to_vec();
        buf.extend_from_slice(b"[]");
        assert!(StFile::parse(&buf)
            .unwrap_err()
            .contains("not a JSON object"));
        let mut buf = 5u64.to_le_bytes().to_vec();
        buf.extend_from_slice(b"{1:2}");
        assert!(StFile::parse(&buf).is_err());
    }

    #[test]
    fn rejects_offsets_past_the_payload_and_size_disagreements() {
        // Rewrite the offsets to run past the payload, keeping the header
        // length field honest so the failure is the OFFSET check, not a
        // truncated header.
        let buf = build(&[("w", "F32", &[2], 8)]);
        let (header, payload) = split(&buf);
        let bad = rebuild(&header.replace("[0,8]", "[0,80]"), &payload);
        assert!(StFile::parse(&bad).unwrap_err().contains("past the"));

        // Correct offsets, wrong declared shape (3 f32 = 12 bytes, declared
        // as 2 elements = 8 bytes).
        let buf = build(&[("w", "F32", &[3], 12)]);
        let (header, payload) = split(&buf);
        let bad = rebuild(&header.replace("[3]", "[2]"), &payload);
        assert!(StFile::parse(&bad)
            .unwrap_err()
            .contains("data_offsets span"));
    }

    #[test]
    fn rejects_an_unsupported_dtype_and_a_bad_entry() {
        let buf = build(&[("w", "F32", &[1], 4)]);
        let (header, payload) = split(&buf);
        let bad = rebuild(&header.replace("F32", "F128"), &payload);
        assert!(StFile::parse(&bad)
            .unwrap_err()
            .contains("unsupported dtype"));

        let bad = rebuild(
            &header.replace("\"shape\":[1]", "\"shape\":[1],\"extra\":1"),
            &payload,
        );
        assert!(StFile::parse(&bad).unwrap_err().contains("unknown field"));
    }

    #[test]
    fn metadata_is_skipped_and_names_preserve_header_order() {
        let mut header = String::from(
            "{\"__metadata__\":{\"format\":\"pt\"},\"z\":{\"dtype\":\"F32\",\"shape\":[1],\
             \"data_offsets\":[0,4]},\"a\":{\"dtype\":\"F32\",\"shape\":[1],\
             \"data_offsets\":[4,8]}}",
        );
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        buf.extend_from_slice(&1.0f32.to_le_bytes());
        buf.extend_from_slice(&2.0f32.to_le_bytes());
        header.clear();
        let file = StFile::parse(&buf).expect("parse");
        assert_eq!(file.names(), vec!["z", "a"]);
        assert_eq!(file.read_f32(&buf, "a").unwrap(), vec![2.0]);
    }
}
