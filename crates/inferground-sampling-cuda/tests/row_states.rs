//! GPU test: a `row_states` buffer of `row_states_bytes(rows)` holds everything the radix
//! kernels write (FlashInfer's deterministic top-k of `logprobs` puts one collect scratch
//! per CTA group past the states), and the `_checked` entry points refuse a smaller buffer
//! before any launch. Compiles everywhere; runs only on a CUDA build and only when asked:
//! `cargo test -p inferground-sampling-cuda --test row_states -- --ignored` on a GPU host.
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
    fn read<T: Copy + Default>(&self, at: usize, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
        let src = unsafe { self.0.cast::<u8>().add(at) }.cast::<c_void>();
        assert_eq!(unsafe { cudaMemcpy(out.as_mut_ptr().cast(), src, n * std::mem::size_of::<T>(), D2H) }, 0, "d2h");
        out
    }
}
impl Drop for Dev {
    fn drop(&mut self) {
        unsafe { cudaFree(self.0) };
    }
}

/// A vocabulary the radix kernels split over several CTAs on a B200 (3 chunks).
const VOCAB: usize = 120_832;
const CANARY: u8 = 0xA5;
const CANARY_BYTES: usize = 256 << 10;

fn distribution(rows: usize) -> Vec<f32> {
    let mut all = Vec::with_capacity(rows * VOCAB);
    for r in 0..rows as u32 {
        let w: Vec<f32> = (0..VOCAB as u32)
            .map(|t| {
                let h = t.wrapping_mul(2_654_435_761) ^ r.wrapping_mul(40_503);
                if h % 4093 == 0 { 50.0 + (h % 31) as f32 } else { 1e-3 * (1 + h % 97) as f32 }
            })
            .collect();
        let sum: f32 = w.iter().sum();
        all.extend(w.iter().map(|x| x / sum));
    }
    all
}

#[test]
#[ignore = "needs a GPU: run with --ignored on a CUDA build"]
fn logprobs_stay_inside_row_states_bytes() {
    assert!(ds::built());
    let k = 20u32;
    for rows in [1usize, 2, 16, 32, 48, 49, 50, 64, 148, 256] {
        let probs_host = distribution(rows);
        let p = Dev::new(&probs_host);
        let probs = ds::Probs { data: p.0.cast(), rows: rows as u32, vocab: VOCAB as u32 };
        let need = ds::row_states_bytes(rows as u32).expect("row_states_bytes");
        // The states, then a canary the kernels must not touch.
        let buf = Dev::zeroed(need + CANARY_BYTES);
        let canary = unsafe { buf.0.cast::<u8>().add(need) }.cast::<c_void>();
        assert_eq!(unsafe { cudaMemset(canary, i32::from(CANARY), CANARY_BYTES) }, 0);
        let ids = Dev::zeroed(rows * k as usize * 4);
        let vals = Dev::zeroed(rows * k as usize * 4);
        let states = ds::RowStates { data: buf.0, bytes: need };
        for _ in 0..3 {
            unsafe {
                ds::logprobs_checked(
                    std::ptr::null_mut(),
                    probs,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    k,
                    ids.0.cast(),
                    vals.0.cast(),
                    states,
                )
                .expect("logprobs");
                assert_eq!(cudaDeviceSynchronize(), 0, "rows {rows}: kernel fault");
            }
        }
        let after = buf.read::<u8>(need, CANARY_BYTES);
        let touched = after.iter().filter(|&&b| b != CANARY).count();
        assert_eq!(touched, 0, "rows {rows}: {touched} canary bytes past row_states_bytes changed");
        // The top value of each row is its largest probability.
        let got = vals.read::<f32>(0, rows * k as usize);
        for r in 0..rows {
            let max = probs_host[r * VOCAB..(r + 1) * VOCAB].iter().cloned().fold(0.0f32, f32::max);
            assert!((got[r * k as usize] - max.ln()).abs() < 1e-5, "rows {rows} row {r}: top logprob");
        }
    }
}

#[test]
#[ignore = "needs a GPU: run with --ignored on a CUDA build"]
fn checked_entry_points_refuse_a_short_buffer_before_launch() {
    assert!(ds::built());
    let rows = 16u32;
    let need = ds::row_states_bytes(rows).unwrap();
    let legacy = ds::radix_row_state_bytes().unwrap() * rows as usize;
    assert!(need > legacy, "row_states_bytes must cover the collect scratch past the states");
    let p = Dev::new(&distribution(rows as usize));
    let out = Dev::zeroed(rows as usize * VOCAB * 4);
    let top_k = Dev::new(&vec![VOCAB as i32; rows as usize]);
    let buf = Dev::zeroed(need);
    let probs = ds::Probs { data: p.0.cast(), rows, vocab: VOCAB as u32 };
    let outp = ds::Probs { data: out.0.cast(), rows, vocab: VOCAB as u32 };
    let short = ds::RowStates { data: buf.0, bytes: legacy };
    let ids = Dev::zeroed(rows as usize * 4);
    let vals = Dev::zeroed(rows as usize * 4);
    let refused = Err(ds::Error::Invalid("row_states smaller than row_states_bytes(rows)"));
    unsafe {
        assert_eq!(ds::top_k_renorm_probs_checked(std::ptr::null_mut(), probs, top_k.0.cast(), outp, short), refused);
        let r = ds::logprobs_checked(
            std::ptr::null_mut(),
            probs,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            1,
            ids.0.cast(),
            vals.0.cast(),
            short,
        );
        assert_eq!(r, refused);
        // k == 0 never runs the radix kernel: the buffer is not needed.
        let r = ds::logprobs_checked(
            std::ptr::null_mut(),
            probs,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            0,
            0,
            ids.0.cast(),
            vals.0.cast(),
            short,
        );
        assert_eq!(r, Ok(()));
        let full = ds::RowStates { data: buf.0, bytes: need };
        ds::top_k_renorm_probs_checked(std::ptr::null_mut(), probs, top_k.0.cast(), outp, full).expect("renorm");
        assert_eq!(cudaDeviceSynchronize(), 0);
    }
}
