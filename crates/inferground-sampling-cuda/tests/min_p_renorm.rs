//! GPU test: the device min_p renormalization matches its host reference
//! (`min_p_renorm_reference`) and leaves rows with min_p 0 untouched. Compiles everywhere;
//! runs only on a CUDA build and only when asked:
//! `cargo test -p inferground-sampling-cuda --test min_p_renorm -- --ignored` on a GPU host.
//! A declarations-only build (`IG_NO_CUDA`) compiles it to nothing.
#![cfg(ig_sampling_cuda)]

use inferground_sampling_cuda as ds;
use std::ffi::c_void;

extern "C" {
    fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaFree(ptr: *mut c_void) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
    fn cudaDeviceSynchronize() -> i32;
}
const H2D: i32 = 1;
const D2H: i32 = 2;

struct Dev(*mut c_void);
impl Dev {
    fn new<T: Copy>(host: &[T]) -> Self {
        let bytes = std::mem::size_of_val(host).max(16);
        let mut p = std::ptr::null_mut();
        assert_eq!(unsafe { cudaMalloc(&mut p, bytes) }, 0, "cudaMalloc");
        assert_eq!(unsafe { cudaMemcpy(p, host.as_ptr().cast(), std::mem::size_of_val(host), H2D) }, 0, "h2d");
        Dev(p)
    }
    fn read<T: Copy + Default>(&self, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
        assert_eq!(unsafe { cudaMemcpy(out.as_mut_ptr().cast(), self.0, n * std::mem::size_of::<T>(), D2H) }, 0, "d2h");
        out
    }
}
impl Drop for Dev {
    fn drop(&mut self) {
        unsafe { cudaFree(self.0) };
    }
}

/// The vocabulary of the largest model the crate serves; not a multiple of the block size.
const VOCAB: usize = 154_880;

/// A peaked distribution over the vocabulary, different per `salt`.
fn distribution(salt: u32) -> Vec<f32> {
    let w: Vec<f32> = (0..VOCAB as u32)
        .map(|t| {
            let h = t.wrapping_mul(2_654_435_761) ^ salt.wrapping_mul(40_503);
            if h % 4093 == 0 { 50.0 + (h % 31) as f32 } else { 1e-3 * (1 + h % 97) as f32 }
        })
        .collect();
    let sum: f32 = w.iter().sum();
    w.iter().map(|x| x / sum).collect()
}

#[test]
#[ignore = "needs a GPU: run with --ignored on a CUDA build"]
fn device_min_p_renormalization_matches_the_host_reference() {
    assert!(ds::built());
    let min_p = [0.5f32, 0.0, 0.05, 1.0, 0.9];
    let rows = min_p.len();
    let host: Vec<f32> = (0..rows as u32).flat_map(distribution).collect();
    let (p, m) = (Dev::new(&host), Dev::new(&min_p));
    let probs = ds::Probs { data: p.0.cast(), rows: rows as u32, vocab: VOCAB as u32 };
    unsafe {
        ds::min_p_renorm_probs(std::ptr::null_mut(), probs, m.0.cast()).expect("launch");
        assert_eq!(cudaDeviceSynchronize(), 0);
    }
    let got = p.read::<f32>(rows * VOCAB);
    for (r, &mp) in min_p.iter().enumerate() {
        let mut want = host[r * VOCAB..(r + 1) * VOCAB].to_vec();
        ds::min_p_renorm_reference(&mut want, mp);
        let row = &got[r * VOCAB..(r + 1) * VOCAB];
        if mp == 0.0 {
            assert_eq!(row, &host[r * VOCAB..(r + 1) * VOCAB], "row {r}: min_p 0 must not touch the row");
            continue;
        }
        for (t, (&g, &w)) in row.iter().zip(&want).enumerate() {
            // Same support exactly; values agree to the rounding of the two summation orders.
            assert_eq!(g == 0.0, w == 0.0, "row {r} token {t}: support differs ({g} vs {w})");
            assert!((g - w).abs() <= 1e-5 * w.max(1e-12) + 1e-9, "row {r} token {t}: {g} vs {w}");
        }
        let sum: f64 = row.iter().map(|&x| f64::from(x)).sum();
        assert!((sum - 1.0).abs() < 1e-4, "row {r}: kept mass {sum}");
    }
}
