//! GPU test: top_k_renorm_probs over many rows (more rows than CTA groups, so the library
//! splits the launch) gives every row exactly what a one-row launch gives it, round after
//! round on one row_states buffer, for k = vocab (the plain renormalization) and k < vocab.
//! Compiles everywhere; runs only on a CUDA build and only when asked:
//! `cargo test -p inferground-sampling-cuda --test renorm_rows -- --ignored` on a GPU host.
//! A declarations-only build (`IG_NO_CUDA`) compiles it to nothing.
#![cfg(ig_sampling_cuda)]

use inferground_sampling_cuda as ds;
use std::ffi::c_void;

extern "C" {
    fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaFree(ptr: *mut c_void) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
    fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
    fn cudaDeviceSynchronize() -> i32;
}
const H2D: i32 = 1;
const D2H: i32 = 2;

struct Dev(*mut c_void);
impl Dev {
    fn zeroed(bytes: usize) -> Self {
        let mut p = std::ptr::null_mut();
        assert_eq!(unsafe { cudaMalloc(&mut p, bytes.max(16)) }, 0, "cudaMalloc");
        assert_eq!(unsafe { cudaMemset(p, 0, bytes.max(16)) }, 0, "cudaMemset");
        Dev(p)
    }
    fn new<T: Copy>(host: &[T]) -> Self {
        let d = Dev::zeroed(std::mem::size_of_val(host));
        assert_eq!(unsafe { cudaMemcpy(d.0, host.as_ptr().cast(), std::mem::size_of_val(host), H2D) }, 0, "h2d");
        d
    }
    fn read<T: Copy + Default>(&self, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
        assert_eq!(unsafe { cudaMemcpy(out.as_mut_ptr().cast(), self.0, n * std::mem::size_of::<T>(), D2H) }, 0, "d2h");
        out
    }
    fn at(&self, bytes: usize) -> *mut c_void {
        unsafe { self.0.cast::<u8>().add(bytes) }.cast()
    }
}
impl Drop for Dev {
    fn drop(&mut self) {
        unsafe { cudaFree(self.0) };
    }
}

/// Split over 3 CTAs per row on a B200.
const VOCAB: usize = 120_832;
const ROWS: usize = 384;

fn distribution(rows: usize) -> Vec<f32> {
    let mut all = Vec::with_capacity(rows * VOCAB);
    for r in 0..rows as u32 {
        let w: Vec<f32> = (0..VOCAB as u32)
            .map(|t| {
                let h = t.wrapping_mul(2_654_435_761) ^ r.wrapping_mul(40_503);
                if h % 4093 == 0 { 50.0 + (h % 31) as f32 } else { 1e-3 * (1 + h % 97) as f32 }
            })
            .collect();
        // Deliberately not normalized: the renormalization has work to do.
        all.extend(w);
    }
    all
}

#[test]
#[ignore = "needs a GPU: run with --ignored on a CUDA build"]
fn many_rows_renormalize_like_single_rows() {
    assert!(ds::built());
    let host = distribution(ROWS);
    let p = Dev::new(&host);
    let states = Dev::zeroed(ds::row_states_bytes(ROWS as u32).unwrap());
    for k in [VOCAB as i32, 4096, 50] {
        let top_k = Dev::new(&vec![k; ROWS]);
        // Reference: each row on its own launch.
        let single = Dev::zeroed(ROWS * VOCAB * 4);
        for r in 0..ROWS {
            let one = |d: &Dev| ds::Probs { data: d.at(r * VOCAB * 4).cast(), rows: 1, vocab: VOCAB as u32 };
            unsafe {
                ds::top_k_renorm_probs(std::ptr::null_mut(), one(&p), top_k.at(r * 4).cast(), one(&single), states.0)
                    .expect("one row");
            }
        }
        assert_eq!(unsafe { cudaDeviceSynchronize() }, 0);
        let want = single.read::<f32>(ROWS * VOCAB);
        let out = Dev::zeroed(ROWS * VOCAB * 4);
        let all = |d: &Dev| ds::Probs { data: d.0.cast(), rows: ROWS as u32, vocab: VOCAB as u32 };
        for round in 0..20 {
            unsafe {
                ds::top_k_renorm_probs(std::ptr::null_mut(), all(&p), top_k.0.cast(), all(&out), states.0).expect("rows");
                assert_eq!(cudaDeviceSynchronize(), 0);
            }
            let got = out.read::<f32>(ROWS * VOCAB);
            for r in 0..ROWS {
                let (g, w) = (&got[r * VOCAB..(r + 1) * VOCAB], &want[r * VOCAB..(r + 1) * VOCAB]);
                assert!(g == w, "k {k} round {round} row {r}: differs from its one-row launch");
            }
            if round == 0 {
                for r in 0..ROWS {
                    let sum: f64 = got[r * VOCAB..(r + 1) * VOCAB].iter().map(|&x| f64::from(x)).sum();
                    assert!((sum - 1.0).abs() < 1e-4, "k {k} row {r}: sum {sum}");
                }
            }
        }
    }
}
