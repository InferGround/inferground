//! `layer0 --gemm-check`: three implementations of one fp8 block GEMM, compared two by two.
//!
//! The layer's first GEMM disagrees with the reference by l2_rel 1.4 and the two outputs
//! are uncorrelated, so the usual suspects (a scale, a permutation, a transpose) are
//! already excluded. The way to settle it is not another hypothesis but three distances:
//!
//!   A = `d41f_gemm_fp8_block`        the device entry            (needs a device)
//!   B = `d41f_gemm_fp8_block_ref`    the shim's host reference,
//!   C = this module's f64 slow path, straight from the bytes.
//!
//! B vs C runs on the host: if B and C agree, the entry's call path is the suspect; if
//! they disagree, the host reference is wrong (this port has already found two such
//! defects in the reference). A is left to a device run.
//!
//! This module is the only place in the binary that names an `_ref` symbol, and it is a
//! diagnostic: the driver's compute path (`layer0.rs`) is still checked by
//! `the_driver_never_links_a_host_oracle_entry` to contain none.

use std::ffi::c_void;
use std::path::Path;

use ds41f_sys::abi::{dtype, Tensor};

extern "C" {
    fn d41f_gemm_fp8_block_ref(
        a: *mut Tensor,
        sfa: *mut Tensor,
        b: *mut Tensor,
        sfb: *mut Tensor,
        d: *mut Tensor,
        recipe_gran_m_a: i32,
        recipe_gran_n_b: i32,
        recipe_gran_k: i32,
        stream: *mut c_void,
    ) -> i32;
    fn d41f_last_error() -> *const std::ffi::c_char;
}

fn last_error() -> String {
    // SAFETY: the shim returns a NUL-terminated thread-local buffer.
    let ptr = unsafe { d41f_last_error() };
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: as above.
    unsafe { std::ffi::CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

/// e4m3 code -> f32 (finite codes only; the checkpoint's weights are finite).
fn e4m3(code: u8) -> f64 {
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = ((code >> 3) & 0x0f) as i32;
    let man = (code & 0x07) as f64;
    if exp == 0 {
        sign * man * 2f64.powi(-9)
    } else if exp == 0x0f {
        f64::NAN
    } else {
        sign * (1.0 + man / 8.0) * 2f64.powi(exp - 7)
    }
}

/// ue8m0 byte -> 2^(e-127).
fn ue8m0(byte: u8) -> f64 {
    2f64.powi(byte as i32 - 127)
}

/// The slow path: f64 accumulation, scales applied per (1, 32) block to A and per
/// (32, 32) block to B, exactly as `d41f_abi_lib.h:29,31` states.
pub fn slow_reference(
    a: &[u8],
    sfa: &[u8],
    b: &[u8],
    sfb: &[u8],
    n: usize,
    k: usize,
    o: usize,
) -> Result<Vec<f32>, String> {
    if a.len() != n * k || b.len() != o * k {
        return Err(format!("sizes: a {} (n*k {}), b {} (o*k {})", a.len(), n * k, b.len(), o * k));
    }
    let blocks = k / 32;
    if sfa.len() != n * blocks {
        return Err(format!("sfa is {} bytes, expected n*k/32 = {}", sfa.len(), n * blocks));
    }
    if sfb.len() != o.div_ceil(32) * blocks {
        return Err(format!("sfb is {} bytes, expected ceil(o/32)*k/32", sfb.len()));
    }
    let mut out = vec![0f32; n * o];
    for t in 0..n {
        for row in 0..o {
            let mut acc = 0f64;
            for blk in 0..blocks {
                let sa = ue8m0(sfa[t * blocks + blk]);
                let sb = ue8m0(sfb[(row / 32) * blocks + blk]);
                let mut partial = 0f64;
                for j in blk * 32..(blk + 1) * 32 {
                    partial += e4m3(a[t * k + j]) * e4m3(b[row * k + j]);
                }
                acc += partial * sa * sb;
            }
            out[t * o + row] = acc as f32;
        }
    }
    Ok(out)
}

fn buffer(shape: &[i64], dtype: i32, bytes: &[u8]) -> Tensor {
    let data = Box::leak(bytes.to_vec().into_boxed_slice());
    Tensor {
        data: data.as_mut_ptr() as *mut c_void,
        dtype,
        ndim: shape.len() as i32,
        shape: {
            let mut s = [0i64; 4];
            s[..shape.len()].copy_from_slice(shape);
            s
        },
        stride: {
            let mut s = [0i64; 4];
            let mut acc = 1i64;
            for i in (0..shape.len()).rev() {
                s[i] = acc;
                acc *= shape[i];
            }
            s
        },
    }
}

fn l2_rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += f64::from(*x - *y) * f64::from(*x - *y);
        den += f64::from(*y) * f64::from(*y);
    }
    if den > 0.0 { (num / den).sqrt() } else { 0.0 }
}

/// Entry point of `layer0 --gemm-check`.
///
/// Inputs come from files so this needs neither a device nor a checkpoint loader:
/// `--a <fp8 activation>` `--sfa <ue8m0 bytes>` `--b <fp8 weight>` `--sfb <ue8m0 block
/// table>` `--n <tokens>` `--k <in>` `--o <out>`.
pub fn run(files: &[(&str, String)]) -> Result<String, String> {
    let read = |name: &str| -> Result<Vec<u8>, String> {
        let path = files
            .iter()
            .find(|(flag, _)| *flag == name)
            .map(|(_, path)| path.clone())
            .ok_or_else(|| format!("missing {name}"))?;
        std::fs::read(Path::new(&path)).map_err(|e| format!("read {path}: {e}"))
    };
    let number = |name: &str| -> Result<usize, String> {
        let path = files
            .iter()
            .find(|(flag, _)| *flag == name)
            .map(|(_, path)| path.clone())
            .ok_or_else(|| format!("missing {name}"))?;
        path.parse::<usize>().map_err(|e| format!("{name} {path}: {e}"))
    };
    let (a, sfa, b, sfb) = (read("--a")?, read("--sfa")?, read("--b")?, read("--sfb")?);
    let (n, k, o) = (number("--n")?, number("--k")?, number("--o")?);

    // C: the slow path.
    let c = slow_reference(&a, &sfa, &b, &sfb, n, k, o)?;

    // B: the shim's host reference, fed the same bytes through the same descriptors.
    let mut a_t = buffer(&[n as i64, k as i64], dtype::FP8_E4M3, &a);
    let mut sfa_t = buffer(&[n as i64, (k / 32) as i64], dtype::F32, &f32_bytes(&expanded_sfa(&sfa, n, k)));
    let mut b_t = buffer(&[o as i64, k as i64], dtype::FP8_E4M3, &b);
    let mut sfb_t = buffer(
        &[o.div_ceil(32) as i64, (k / 32) as i64],
        dtype::F32,
        &f32_bytes(&expanded_sfb(&sfb, o, k)),
    );
    let mut d_t = buffer(&[n as i64, o as i64], dtype::BF16, &vec![0u8; n * o * 2]);
    // SAFETY: every descriptor is a live local and the stream is null.
    let code = unsafe {
        d41f_gemm_fp8_block_ref(
            &mut a_t,
            &mut sfa_t,
            &mut b_t,
            &mut sfb_t,
            &mut d_t,
            1,
            32,
            32,
            ds41f_shim::stream::entry_or_refuse("d41f_gemm_fp8_block_ref"),
        )
    };
    if code != 0 {
        return Err(format!("d41f_gemm_fp8_block_ref: {code}: {}", last_error()));
    }
    // SAFETY: the entry wrote n*o bf16 values into the descriptor above.
    let raw = unsafe { std::slice::from_raw_parts(d_t.data as *const u8, n * o * 2) };
    let b_out: Vec<f32> = raw
        .chunks_exact(2)
        .map(|p| f32::from(u16::from_le_bytes([p[0], p[1]])))
        .collect();

    let mut out = String::new();
    out.push_str(&format!("gemm-check n={n} k={k} o={o}\n"));
    out.push_str(&format!("  B vs C  l2_rel = {:.3e}\n", l2_rel(&b_out, &c)));
    let preview = |v: &[f32]| -> String { (0..7.min(v.len())).map(|i| format!("{:.4}", v[i])).collect::<Vec<_>>().join(", ") };
    out.push_str(&format!("  C preview [{}]\n  B preview [{}]\n", preview(&c), preview(&b_out)));
    out.push_str(
        "  A (the device entry) is the lease's job; B vs C alone decides whether the host\n  \
         reference can be trusted as the oracle for this GEMM.\n",
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// C pinned against a hand-computed case, so a claim that "C is broken" can be
    /// settled without a device: one token, one 32-value block, activation scales 2^-1,
    /// weight scale 2^-2, and a single non-zero product per row.
    #[test]
    fn the_slow_reference_matches_a_hand_computed_product() {
        let (n, k, o) = (1usize, 32usize, 32usize);
        // a[0][0] = 0x38 = 1.0 (e4m3 exponent 7 = bias, mantissa 0); b[0][0] = 0x40 = 2.0.
        let mut a = vec![0u8; n * k];
        let mut b = vec![0u8; o * k];
        a[0] = 0x38;
        b[0] = 0x40;
        let sfa = vec![127 - 1]; // 2^-1
        let sfb = vec![127 - 2]; // 2^-2
        let out = slow_reference(&a, &sfa, &b, &sfb, n, k, o).expect("slow path");
        // 1.0 * 2.0 * 2^-1 * 2^-2 = 0.25
        assert!((out[0] - 0.25).abs() < 1e-9, "{}", out[0]);
        assert_eq!(out[1], 0.0);
        // The dequantisers themselves: 0x38 is 1.0 and 0x40 is 2.0 in e4m3.
        assert!((e4m3(0x38) - 1.0).abs() < 1e-12);
        assert!((e4m3(0x40) - 2.0).abs() < 1e-12);
        // And a subnormal-ish code: 0x01 = 2^-9.
        assert!((e4m3(0x01) - 2f64.powi(-9)).abs() < 1e-15);
        assert!((ue8m0(127 - 5) - 2f64.powi(-5)).abs() < 1e-15);
        // A mismatched scale-table length is refused rather than read out of bounds.
        assert!(slow_reference(&a, &sfa[..0], &b, &sfb, n, k, o).is_err());
    }
}

fn expanded_sfa(bytes: &[u8], n: usize, k: usize) -> Vec<f32> {
    bytes.iter().map(|b| ue8m0(*b) as f32).collect::<Vec<_>>()[..n * (k / 32)].to_vec()
}

fn expanded_sfb(bytes: &[u8], o: usize, k: usize) -> Vec<f32> {
    bytes.iter().map(|b| ue8m0(*b) as f32).collect::<Vec<_>>()[..o.div_ceil(32) * (k / 32)].to_vec()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}


/// Native BF16-input GEMM output precision, using an exact two-product fixture.
/// The long reduction dimension selects the real compressor kernel geometry.
pub fn bf16_f32_probe(args: &[String]) -> std::process::ExitCode {
    let run = || -> Result<String, String> {
        use ds41f_sys::abi::{dtype, status};
        use crate::layer0::Buffer;
        let m = match args.windows(2).find(|w| w[0] == "--m") {
            Some(pair) => pair[1].parse::<usize>().map_err(|e| format!("invalid --m: {e}"))?,
            None => 16,
        };
        if ![1, 16, 512, 1024].contains(&m) { return Err("--m must be 1,16,512 or 1024".to_string()); }
        if !crate::cudamem::device_mode() { return Err("the probe requires LAYER0_BUFFERS=device".to_string()); }
        crate::layer0::init_backend()?;
        let (n, k) = (512usize, 5120usize);
        let rows = |count: usize| {
            let mut bytes = vec![0u8; count * k * 2];
            for row in 0..count {
                bytes[row*k*2..row*k*2+2].copy_from_slice(&0x3f80u16.to_le_bytes());
                bytes[row*k*2+2..row*k*2+4].copy_from_slice(&0x3d00u16.to_le_bytes());
            }
            bytes
        };
        let a = Buffer::from_bytes(&[m,k], dtype::BF16, rows(m));
        let b = Buffer::from_bytes(&[n,k], dtype::BF16, rows(n));
        let fp32 = Buffer::zeros(&[m,n], dtype::F32);
        let bf16 = Buffer::zeros(&[m,n], dtype::BF16);
        unsafe extern "C" {
            fn d41f_gemm_nt_bf16(a: *const Tensor, b: *const Tensor, d: *mut Tensor, stream: *mut c_void) -> i32;
        }
        for output in [&fp32, &bf16] {
            // SAFETY: the descriptors own live device buffers for this call.
            let code = unsafe { d41f_gemm_nt_bf16(a.ptr(), b.ptr(), output.out_ptr(),
                ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16")) };
            if code != status::OK { return Err(format!("bf16-f32-probe m={m} dtype={} code={code}: {}", output.dtype, last_error())); }
        }
        let expected = 1.0f32 + 2f32.powi(-10);
        let wide = fp32.read_dense()?;let narrow = bf16.read_dense()?;
        if !wide.chunks_exact(4).all(|w| u32::from_le_bytes(w.try_into().unwrap()) == expected.to_bits()) {
            return Err("FP32 output did not retain the exact low mantissa bit".to_string());
        }
        if !narrow.chunks_exact(2).all(|w| u16::from_le_bytes(w.try_into().unwrap()) == 0x3f80) {
            return Err("BF16 control did not round the same dot product to one".to_string());
        }
        Ok(serde_json::json!({"m":m,"n":n,"k":k,"expected_fp32":expected,
            "expected_bf16":1.0,"all_elements_exact":true,"device":crate::cudamem::backend()}).to_string())
    };
    match run() {
        Ok(report) => { println!("GEMM-F32-PROBE {report}");std::process::ExitCode::SUCCESS }
        Err(error) => { eprintln!("{error}");std::process::ExitCode::FAILURE }
    }
}
