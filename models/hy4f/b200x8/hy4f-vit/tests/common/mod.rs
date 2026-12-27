//! Helpers shared by the integration tests: a reader of the CPU oracle's `.npy` arrays and the
//! data directories, named by environment variables (never hard-coded):
//!
//! - `HY4F_P6_ORACLE`: a run directory of `native/p6/vit_oracle_cli.py run` (index.json, A/, B/,
//!   C/, posgrid/);
//! - `HY4F_P6_CKPT`: the checkpoint directory (only `config.json`, the index and `vit.*` are read);
//! - `HY4F_VIT_STUB_LIB`, `HY4F_VIT_CUBIN` (tests/host_stub.rs): the built host stand-in of
//!   libhy4f_vit.so and the attention cubin;
//! - `HY4F_VIT_STUB_NOID_LIB` (tests/missing_export.rs): the host stand-in built with
//!   -DHY4_VIT_STUB_WITHOUT_IDENTITY (one export missing);
//! - `HY4F_VIT_KERNELS` (tests/arm_io.rs): a kernel directory written by
//!   hy4f-serve/tools/build-vit.py.
//!
//! Tests that need them are `#[ignore]`d; run them with `--ignored` and both variables set.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

pub fn data_dir(var: &str) -> PathBuf {
    let v = std::env::var_os(var).unwrap_or_else(|| panic!("{var} is not set (see tests/common/mod.rs)"));
    let p = PathBuf::from(v);
    assert!(p.is_dir(), "{var}={} is not a directory", p.display());
    p
}

/// A file named by an environment variable.
pub fn data_file(var: &str) -> PathBuf {
    let v = std::env::var_os(var).unwrap_or_else(|| panic!("{var} is not set (see tests/common/mod.rs)"));
    let p = PathBuf::from(v);
    assert!(p.is_file(), "{var}={} is not a file", p.display());
    p
}

pub fn oracle() -> PathBuf {
    data_dir("HY4F_P6_ORACLE")
}

pub fn ckpt() -> PathBuf {
    data_dir("HY4F_P6_CKPT")
}

/// One `.npy` array: dtype descriptor, shape, raw little-endian element bytes.
pub struct Npy {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Npy {
    pub fn read(path: &Path) -> Npy {
        let raw = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(raw.len() > 10 && &raw[..6] == b"\x93NUMPY", "{}: not an npy file", path.display());
        let (hlen, start) = match raw[6] {
            1 => (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10),
            _ => (u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize, 12),
        };
        let header = std::str::from_utf8(&raw[start..start + hlen]).unwrap();
        assert!(header.contains("'fortran_order': False"), "{}: Fortran order", path.display());
        let descr = header.split("'descr': '").nth(1).unwrap().split('\'').next().unwrap().to_owned();
        let shape_text = header.split("'shape': (").nth(1).unwrap().split(')').next().unwrap();
        let shape: Vec<usize> =
            shape_text.split(',').map(str::trim).filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect();
        let data = raw[start + hlen..].to_vec();
        let elems: usize = shape.iter().product();
        let size = match descr.as_str() {
            "<f8" | "<i8" => 8,
            "<f4" => 4,
            "<u2" | "<i2" => 2,
            "|u1" => 1,
            d => panic!("{}: dtype {d} not handled", path.display()),
        };
        assert_eq!(data.len(), elems * size, "{}: data length", path.display());
        Npy { descr, shape, data }
    }

    pub fn f64(&self) -> Vec<f64> {
        assert_eq!(self.descr, "<f8");
        self.data.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b)).collect()
    }

    pub fn f32(&self) -> Vec<f32> {
        assert_eq!(self.descr, "<f4");
        self.data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    }

    /// float64, or float32 widened (the oracle stores large truths in float32).
    pub fn as_f64(&self) -> Vec<f64> {
        match self.descr.as_str() {
            "<f8" => self.f64(),
            "<f4" => self.f32().into_iter().map(f64::from).collect(),
            d => panic!("dtype {d} is not a float"),
        }
    }

    /// BF16 bit patterns (stored as uint16).
    pub fn u16(&self) -> Vec<u16> {
        assert_eq!(self.descr, "<u2");
        self.data.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect()
    }

    pub fn u8(&self) -> Vec<u8> {
        assert_eq!(self.descr, "|u1");
        self.data.clone()
    }
}
