//! The decisive step-parity experiment for s5 (`d41f_gemm_fp8_block`).
//!
//! The layer's first GEMM disagreed with O0 on ~99.9% of its bits, which is either a
//! layout mistake in the driver's descriptors or arithmetic the comparison should
//! tolerate. Both entries — the dispatch symbol and the host oracle — take the *same*
//! descriptor set through the *same* argument gate, so running them side by side
//! splits the search space in half: a difference means the driver's descriptor
//! construction is wrong (layout, scale table, stride), agreement means the GEMM is
//! fine and the divergence lives before or after this step.
//!
//! It needs the vendor backend and a device, so it is `#[ignore]`: run it on a GPU host
//! with
//!
//! ```text
//! cargo test --release -p ds41f-cli --features cuda-ops,cuda-mem --test step_parity -- --ignored --nocapture
//! ```

#![cfg(feature = "cuda-ops")]

use ds41f_sys::abi::{dtype, Tensor};

/// One call of either entry on one descriptor set.
fn call(a: &mut Tensor, sfa: &mut Tensor, b: &mut Tensor, sfb: &mut Tensor, d: &mut Tensor, oracle: bool) -> i32 {
    // SAFETY: every descriptor is a live local, and the stream is null (the entries
    // synchronise before returning).
    unsafe {
        if oracle {
            d41f_gemm_fp8_block_ref(a, sfa, b, sfb, d, 1, 32, 32, std::ptr::null_mut())
        } else {
            d41f_gemm_fp8_block(a, sfa, b, sfb, d, 1, 32, 32, std::ptr::null_mut())
        }
    }
}

extern "C" {
    fn d41f_gemm_fp8_block(
        a: *mut Tensor,
        sfa: *mut Tensor,
        b: *mut Tensor,
        sfb: *mut Tensor,
        d: *mut Tensor,
        recipe_gran_m_a: i32,
        recipe_gran_n_b: i32,
        recipe_gran_k: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    fn d41f_gemm_fp8_block_ref(
        a: *mut Tensor,
        sfa: *mut Tensor,
        b: *mut Tensor,
        sfb: *mut Tensor,
        d: *mut Tensor,
        recipe_gran_m_a: i32,
        recipe_gran_n_b: i32,
        recipe_gran_k: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    fn d41f_backend_init(config: *const std::ffi::c_void) -> i32;
}

fn buffer(shape: &[i64], dtype: i32, bytes: Vec<u8>) -> Tensor {
    let len = bytes.len();
    let data = Box::leak(bytes.into_boxed_slice());
    assert_eq!(data.len(), len);
    Tensor { data: data.as_mut_ptr() as *mut std::ffi::c_void, dtype, ndim: shape.len() as i32, shape: {
        let mut s = [0i64; 4];
        s[..shape.len()].copy_from_slice(shape);
        s
    }, stride: {
        let mut s = [0i64; 4];
        let mut acc = 1i64;
        for i in (0..shape.len()).rev() {
            s[i] = acc;
            acc *= shape[i];
        }
        s
    } }
}

#[test]
#[ignore = "needs the vendor backend and a device; run on a GPU host"]
fn s5_gemm_matches_its_host_oracle_on_the_layers_descriptors() {
    // A small geometry with the layer's dtype/stride conventions: fp8 activation, its
    // f32 power-of-two table, fp8 weight, its 32x32 block table, bf16 output.
    // Reference the shim so the ABI symbols are linked into this test binary: an
    // integration test links only crates it names, and the entries live in the shim's
    // archive.
    assert!(!ds41f_shim::backend_name().is_empty());
    let (n, k, o) = (4usize, 128usize, 64usize);
    assert_eq!(unsafe { d41f_backend_init(std::ptr::null()) }, 0, "backend init");

    let mut a_bytes = vec![0u8; n * k];
    let mut b_bytes = vec![0u8; o * k];
    for (i, byte) in a_bytes.iter_mut().enumerate() {
        *byte = (60 + (i % 8)) as u8; // finite e4m3 codes
    }
    for (i, byte) in b_bytes.iter_mut().enumerate() {
        *byte = (56 + (i % 16)) as u8;
    }
    let a_sf = vec![2f32.powi(-4); n * (k / 32)];
    let b_sf = vec![2f32.powi(-5); (o / 32) * (k / 32)];

    let mut a = buffer(&[n as i64, k as i64], dtype::FP8_E4M3, a_bytes);
    let mut sfa = buffer(&[n as i64, (k / 32) as i64], dtype::F32, a_sf.iter().flat_map(|v| v.to_le_bytes()).collect());
    let mut b = buffer(&[o as i64, k as i64], dtype::FP8_E4M3, b_bytes);
    let mut sfb = buffer(&[(o / 32) as i64, (k / 32) as i64], dtype::F32, b_sf.iter().flat_map(|v| v.to_le_bytes()).collect());
    let mut device = buffer(&[n as i64, o as i64], dtype::BF16, vec![0u8; n * o * 2]);
    let mut oracle = device;
    oracle.data = Box::leak(vec![0u8; n * o * 2].into_boxed_slice()).as_mut_ptr() as *mut std::ffi::c_void;

    assert_eq!(call(&mut a, &mut sfa, &mut b, &mut sfb, &mut device, false), 0, "device entry");
    assert_eq!(call(&mut a, &mut sfa, &mut b, &mut sfb, &mut oracle, true), 0, "host oracle");

    // SAFETY: both outputs were written by the entries above.
    let read = |t: &Tensor| -> Vec<f32> {
        let bytes = unsafe { std::slice::from_raw_parts(t.data as *const u8, n * o * 2) };
        bytes.chunks_exact(2).map(|p| f32::from(u16::from_le_bytes([p[0], p[1]]))).collect()
    };
    let (dv, ov) = (read(&device), read(&oracle));
    let (mut max_abs, mut norm_d, mut norm_o) = (0f32, 0f64, 0f64);
    for (x, y) in dv.iter().zip(&ov) {
        max_abs = max_abs.max((x - y).abs());
        norm_d += f64::from(x - y) * f64::from(x - y);
        norm_o += f64::from(*y) * f64::from(*y);
    }
    let l2_rel = if norm_o > 0.0 { (norm_d / norm_o).sqrt() } else { 0.0 };
    println!("S5-PARITY max_abs={max_abs:.3e} l2_rel={l2_rel:.3e} n={n} k={k} o={o}");
    assert!(l2_rel < 1e-2, "the descriptor set is wrong, not the arithmetic: l2_rel={l2_rel:.3e}");
}
