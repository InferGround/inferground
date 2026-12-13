//! Minimal, dependency-free writer for NumPy `.npy` array files.
//!
//! Why this exists: the L1 candidate channel (`scripts/mxh3/compare.py:177-213 (evaluate_case)`,
//! `:219-221 (candidate_from_producer)`)
//! loads a case's pinned arrays as `<dir>/<case>/<key>.npy`, and the fp64
//! position grid plus the `exact` int64 index arrays must round-trip
//! bit-exactly. A text format cannot carry int64 losslessly (and turns an exact
//! comparison into a decimal round trip), so the Rust emitter writes `.npy`.
//!
//! The format is deliberately tiny: a fixed magic/version/length prefix and a
//! Python-dict header padded with spaces, followed by the raw little-endian
//! payload. Only v1.0 is written; the header is padded so the payload starts on
//! a 64-byte boundary, which is what `numpy.save` does and what every reader
//! accepts.
//!
//! ```text
//! magic   b"\x93NUMPY"                     (6 bytes)
//! version 0x01 0x00                        (2 bytes)
//! hlen    u16 little-endian                (2 bytes)
//! header  "{'descr': ..., 'fortran_order': False, 'shape': (...), }" + pad + '\n'
//! data    C-order little-endian payload
//! ```

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// `.npy` magic string (`\x93NUMPY`).
pub const MAGIC: [u8; 6] = [0x93, b'N', b'U', b'M', b'P', b'Y'];

/// The dtype subset the H3 host emitters need.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    /// Little-endian IEEE-754 binary64 (`<f8`).
    F64,
    /// Little-endian IEEE-754 binary32 (`<f4`).
    F32,
    /// Little-endian signed 64-bit (`<i8`).
    I64,
    /// Unsigned 8-bit (`|u1`).
    U8,
}

impl DType {
    /// The `descr` string numpy writes for this dtype.
    pub fn descr(self) -> &'static str {
        match self {
            DType::F64 => "<f8",
            DType::F32 => "<f4",
            DType::I64 => "<i8",
            DType::U8 => "|u1",
        }
    }
}

/// Build the padded v1.0 header for `shape`.
///
/// numpy pads the header with ASCII spaces so the payload begins on a 64-byte
/// boundary; the trailing `\n` is part of the header and is counted in `hlen`.
pub fn build_header(dtype: DType, shape: &[usize]) -> Vec<u8> {
    let mut dict = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        dtype.descr(),
        shape_literal(shape)
    );
    // 6 magic + 2 version + 2 hlen + dict + '\n' must be a multiple of 64.
    let unpadded = 10 + dict.len() + 1;
    let pad = (64 - (unpadded % 64)) % 64;
    dict.push_str(&" ".repeat(pad));
    dict.push('\n');
    dict.into_bytes()
}

/// numpy's `shape` literal: `(n,)` for 1-D, `()` for a 0-d scalar.
fn shape_literal(shape: &[usize]) -> String {
    match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => {
            let mut out = String::from("(");
            for (i, dim) in shape.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&dim.to_string());
            }
            out.push(')');
            out
        }
    }
}

/// Write a raw payload as a `.npy` file.
///
/// `payload` must already be little-endian and hold `product(shape)` elements of
/// `dtype`; the length is not validated here because the typed helpers below are
/// the only intended callers.
pub fn write_array(path: &Path, dtype: DType, shape: &[usize], payload: &[u8]) -> io::Result<()> {
    let header = build_header(dtype, shape);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&MAGIC)?;
    writer.write_all(&[1, 0])?;
    writer.write_all(&(header.len() as u16).to_le_bytes())?;
    writer.write_all(&header)?;
    writer.write_all(payload)?;
    writer.flush()
}

/// Write a 1-D/0-d `float64` array (`<f8`).
pub fn write_f64(path: &Path, shape: &[usize], data: &[f64]) -> io::Result<()> {
    let mut payload = Vec::with_capacity(data.len() * 8);
    for value in data {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    write_array(path, DType::F64, shape, &payload)
}

/// Write a 1-D/0-d `int64` array (`<i8`).
pub fn write_i64(path: &Path, shape: &[usize], data: &[i64]) -> io::Result<()> {
    let mut payload = Vec::with_capacity(data.len() * 8);
    for value in data {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    write_array(path, DType::I64, shape, &payload)
}

/// Write a 1-D/0-d `float32` array (`<f4`).
pub fn write_f32(path: &Path, shape: &[usize], data: &[f32]) -> io::Result<()> {
    let mut payload = Vec::with_capacity(data.len() * 4);
    for value in data {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    write_array(path, DType::F32, shape, &payload)
}

/// Write a 1-D/0-d `uint8` array (`|u1`).
pub fn write_u8(path: &Path, shape: &[usize], data: &[u8]) -> io::Result<()> {
    write_array(path, DType::U8, shape, data)
}

// ---------------------------------------------------------------------------
// Reader
//
// The P3.2-t whole-forward emitter consumes its INPUT tensors from a fixture
// directory written by the Python packed-sequence builder (one `numpy.save` per
// array), because MiniMax-H3 sequence packing -- D1 slices d/e/f/g -- is not
// ported to Rust yet. The fixture is ordinary `.npy`, so the reader below is the
// inverse of the writer above: v1.0/v2.0 container, C-order, little-endian.
// ---------------------------------------------------------------------------

/// Element size in bytes of the container dtypes this module reads and writes.
fn element_size(dtype: DType) -> usize {
    match dtype {
        DType::F64 | DType::I64 => 8,
        DType::F32 => 4,
        DType::U8 => 1,
    }
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Extract the single-quoted literal that follows `key` in a `.npy` header dict.
fn quoted_after<'a>(dict: &'a str, key: &str) -> io::Result<&'a str> {
    let at = dict
        .find(key)
        .ok_or_else(|| invalid(format!("npy header has no {key}")))?;
    let rest = &dict[at + key.len()..];
    let open = rest
        .find('\'')
        .ok_or_else(|| invalid(format!("npy header {key} is not quoted")))?;
    let close = rest[open + 1..]
        .find('\'')
        .ok_or_else(|| invalid(format!("npy header {key} is not terminated")))?;
    Ok(&rest[open + 1..open + 1 + close])
}

/// Parse a `.npy` header dict into `(dtype, shape, fortran_order)`.
fn parse_header(dict: &str) -> io::Result<(DType, Vec<usize>, bool)> {
    let dtype = match quoted_after(dict, "'descr':")? {
        "<f8" => DType::F64,
        "<f4" => DType::F32,
        "<i8" => DType::I64,
        "|u1" => DType::U8,
        other => return Err(invalid(format!("unsupported npy descr `{other}`"))),
    };
    // `fortran_order` is a bare Python bool, so it is read textually rather than
    // through `quoted_after` (which would run on into the `shape` key).
    let order_key = "'fortran_order':";
    let order_at = dict
        .find(order_key)
        .ok_or_else(|| invalid("npy header has no 'fortran_order'".to_string()))?;
    let order_text = dict[order_at + order_key.len()..].trim_start();
    let fortran_order = if order_text.starts_with("True") {
        true
    } else if order_text.starts_with("False") {
        false
    } else {
        return Err(invalid("npy fortran_order is not a boolean".to_string()));
    };
    let shape_at = dict
        .find("'shape':")
        .ok_or_else(|| invalid("npy header has no 'shape'".to_string()))?;
    let tail = &dict[shape_at + "'shape':".len()..];
    let open = tail
        .find('(')
        .ok_or_else(|| invalid("npy header shape is not a tuple".to_string()))?;
    let close = tail[open..]
        .find(')')
        .ok_or_else(|| invalid("npy header shape is not closed".to_string()))?
        + open;
    let mut shape = Vec::new();
    for part in tail[open + 1..close].split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        shape.push(
            part.parse::<usize>()
                .map_err(|_| invalid(format!("npy shape component `{part}` is not a usize")))?,
        );
    }
    Ok((dtype, shape, fortran_order))
}

/// Read a `.npy` file into its dtype, shape and raw little-endian payload.
///
/// Accepts the v1.0 and v2.0 container `numpy.save` writes and the v1.0 one
/// [`write_array`] writes. Fortran-ordered arrays are rejected: every H3 fixture
/// array is C-order.
pub fn read_array(path: &Path) -> io::Result<(DType, Vec<usize>, Vec<u8>)> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 10 || bytes[..6] != MAGIC {
        return Err(invalid(format!(
            "{}: not a .npy file (bad magic)",
            path.display()
        )));
    }
    let major = bytes[6];
    let (prefix_len, header_len) = match major {
        1 => (10_usize, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        2 => {
            if bytes.len() < 12 {
                return Err(invalid(format!("{}: truncated v2 header", path.display())));
            }
            (
                12_usize,
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            )
        }
        other => {
            return Err(invalid(format!(
                "{}: unsupported npy major version {other}",
                path.display()
            )))
        }
    };
    let header_end = prefix_len
        .checked_add(header_len)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| invalid(format!("{}: truncated npy header", path.display())))?;
    let dict = std::str::from_utf8(&bytes[prefix_len..header_end])
        .map_err(|_| invalid(format!("{}: npy header is not ASCII", path.display())))?;
    let (dtype, shape, fortran_order) = parse_header(dict)?;
    if fortran_order {
        return Err(invalid(format!(
            "{}: fortran_order is not supported",
            path.display()
        )));
    }
    let count: usize = shape.iter().product::<usize>();
    let expected = count * element_size(dtype);
    let payload = bytes[header_end..].to_vec();
    if payload.len() != expected {
        return Err(invalid(format!(
            "{}: payload is {} bytes, expected {expected} for shape {shape:?}",
            path.display(),
            payload.len()
        )));
    }
    Ok((dtype, shape, payload))
}

/// Read a `.npy` file as `f32`, rejecting a mismatched dtype.
pub fn read_f32(path: &Path) -> io::Result<Vec<f32>> {
    let (dtype, _shape, payload) = read_array(path)?;
    if dtype != DType::F32 {
        return Err(invalid(format!(
            "{}: expected <f4, found {}",
            path.display(),
            dtype.descr()
        )));
    }
    Ok(payload
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Read a `.npy` file as `f64`, rejecting a mismatched dtype.
pub fn read_f64(path: &Path) -> io::Result<Vec<f64>> {
    let (dtype, _shape, payload) = read_array(path)?;
    if dtype != DType::F64 {
        return Err(invalid(format!(
            "{}: expected <f8, found {}",
            path.display(),
            dtype.descr()
        )));
    }
    Ok(payload
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

/// Read a `.npy` file as `i64`, rejecting a mismatched dtype.
pub fn read_i64(path: &Path) -> io::Result<Vec<i64>> {
    let (dtype, _shape, payload) = read_array(path)?;
    if dtype != DType::I64 {
        return Err(invalid(format!(
            "{}: expected <i8, found {}",
            path.display(),
            dtype.descr()
        )));
    }
    Ok(payload
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_is_64_byte_aligned_and_terminated() {
        let header = build_header(DType::F64, &[48]);
        assert_eq!(header.last(), Some(&b'\n'));
        assert_eq!((10 + header.len()) % 64, 0);
        let text = String::from_utf8(header).unwrap();
        assert!(text.starts_with("{'descr': '<f8', 'fortran_order': False, 'shape': (48,), }"));
    }

    #[test]
    fn scalar_and_2d_shape_literals() {
        assert_eq!(shape_literal(&[]), "()");
        assert_eq!(shape_literal(&[7]), "(7,)");
        assert_eq!(shape_literal(&[2, 3]), "(2, 3)");
    }

    #[test]
    fn round_trip_prefix_and_payload() {
        let dir = std::env::temp_dir().join("mxh3_npy_writer_test");
        let path = dir.join("values.npy");
        let data = [1.0_f64, -2.5, f64::INFINITY];
        write_f64(&path, &[3], &data).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..6], &MAGIC);
        assert_eq!(bytes[6], 1);
        assert_eq!(bytes[7], 0);
        let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!((10 + header_len) % 64, 0);
        let payload = &bytes[10 + header_len..];
        assert_eq!(payload.len(), 24);
        assert_eq!(f64::from_le_bytes(payload[..8].try_into().unwrap()), 1.0);
        assert_eq!(f64::from_le_bytes(payload[8..16].try_into().unwrap()), -2.5);
        assert!(f64::from_le_bytes(payload[16..24].try_into().unwrap()).is_infinite());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn reader_round_trips_every_dtype_and_shape() {
        let dir = std::env::temp_dir().join("mxh3_npy_reader_test");
        let f32_path = dir.join("f32.npy");
        let i64_path = dir.join("i64.npy");
        let f64_path = dir.join("f64.npy");
        let u8_path = dir.join("u8.npy");
        let floats = [0.5_f32, -1.25, f32::MIN, 3.5];
        let ints = [-7_i64, 0, i64::MIN, i64::MAX];
        let doubles = [1.0e-300_f64, -2.0, 0.0];
        write_f32(&f32_path, &[2, 2], &floats).unwrap();
        write_i64(&i64_path, &[4], &ints).unwrap();
        write_f64(&f64_path, &[3], &doubles).unwrap();
        write_u8(&u8_path, &[3], &[0, 1, 255]).unwrap();

        assert_eq!(read_f32(&f32_path).unwrap(), floats);
        assert_eq!(read_i64(&i64_path).unwrap(), ints);
        assert_eq!(read_f64(&f64_path).unwrap(), doubles);
        let (dtype, shape, payload) = read_array(&u8_path).unwrap();
        assert_eq!(dtype, DType::U8);
        assert_eq!(shape, vec![3]);
        assert_eq!(payload, vec![0, 1, 255]);
        // A dtype mismatch is refused rather than silently reinterpreted.
        assert!(read_i64(&f32_path).is_err());

        for path in [&f32_path, &i64_path, &f64_path, &u8_path] {
            let _ = std::fs::remove_file(path);
        }
    }
}
