//! GPU regression test: a seeded row's draw does not depend on its place in the batch or on
//! the other rows (FlashInfer's TopKTopP / MinP kernels read only row 0's seed and offset;
//! the crate launches row by row). Compiles everywhere; runs only on a CUDA build and only
//! when asked: `cargo test -p inferground-sampling-cuda --test seed_invariance -- --ignored`
//! on a GPU host (through the broker). A declarations-only build (`IG_NO_CUDA`) compiles it
//! to nothing: it calls the CUDA runtime, which such a build does not link.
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

const VOCAB: u32 = 4096;

/// A smooth distribution over the vocabulary, different per `salt`.
fn distribution(salt: u32) -> Vec<f32> {
    let w: Vec<f32> = (0..VOCAB).map(|t| 1.0 + ((t.wrapping_mul(2654435761) ^ salt) % 997) as f32).collect();
    let sum: f32 = w.iter().sum();
    w.iter().map(|x| x / sum).collect()
}

/// Draw every row of a batch; `rows[i]` = (distribution salt, seed, position).
fn draw(kind: &str, rows: &[(u32, u64, u64)]) -> Vec<i32> {
    let probs: Vec<f32> = rows.iter().flat_map(|&(salt, _, _)| distribution(salt)).collect();
    let seeds: Vec<u64> = rows.iter().map(|r| r.1).collect();
    let offsets: Vec<u64> = rows.iter().map(|r| ds::position_offset(r.2)).collect();
    let n = rows.len();
    let (p, s, o) = (Dev::new(&probs), Dev::new(&seeds), Dev::new(&offsets));
    let (top_k, top_p, min_p) = (Dev::new(&vec![VOCAB as i32; n]), Dev::new(&vec![0.95f32; n]), Dev::new(&vec![0.01f32; n]));
    let (samples, valid) = (Dev::new(&vec![-1i32; n]), Dev::new(&vec![0u8; n]));
    let probs = ds::Probs { data: p.0.cast(), rows: n as u32, vocab: VOCAB };
    let random = ds::RowRandom { seed: s.0.cast(), offset: o.0.cast() };
    unsafe {
        match kind {
            "top_k_top_p" => ds::top_k_top_p_sampling_from_probs(
                std::ptr::null_mut(), probs, top_k.0.cast(), top_p.0.cast(), random, samples.0.cast(), valid.0.cast()),
            _ => ds::min_p_sampling_from_probs(std::ptr::null_mut(), probs, min_p.0.cast(), random, samples.0.cast(), valid.0.cast()),
        }
        .expect("launch");
        assert_eq!(cudaDeviceSynchronize(), 0);
    }
    assert!(valid.read::<u8>(n).iter().all(|&v| v == 1));
    samples.read::<i32>(n)
}

#[test]
#[ignore = "needs a GPU: run with --ignored on a CUDA build"]
fn a_seeded_row_draws_the_same_token_wherever_it_sits_in_the_batch() {
    assert!(ds::built());
    for kind in ["top_k_top_p", "min_p"] {
        let mut differs_across_seeds = false;
        for trial in 0..64u64 {
            let me = (7u32, 1000 + trial, 50 + trial);
            // Alone at row 0; then at row 2 between other seeds; then at row 3 with row 0
            // sharing its seed but not its position.
            let alone = draw(kind, &[me])[0];
            let middle = draw(kind, &[(1, 11, 3), (2, 12, 4), me, (3, 13, 5)])[2];
            let last = draw(kind, &[(1, me.1, 9), (2, 12, 4), (3, 13, 5), me])[3];
            assert_eq!((alone, middle, last), (alone, alone, alone), "{kind} trial {trial}: depends on the batch");
            differs_across_seeds |= alone != draw(kind, &[(7, 5000 + trial, 50 + trial)])[0];
        }
        assert!(differs_across_seeds, "{kind}: the seed has no effect");
    }
}
