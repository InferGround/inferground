//! w5v_ops - safe Rust wrappers for the vision tower's 2-D rotary and SwiGLU.
//!
//! One file per porting task: the FFI declarations, the wrappers, the host
//! reference's expectations, the non-GPU geometry gate and the device-only parity
//! tests live here, so groups never edit the same source.
//!
//! Upstream (tile-kernels wheel), driven by DeepInfer `vit.py`:
//!
//! | upstream | entry |
//! | --- | --- |
//! | `tile_kernels.transform.rope_cuda` (2-D vision rotary, `vit.py:203`) | [`apply_rotary_2d`] |
//! | `tile_kernels.quant.swiglu_forward_cuda` (`vit.py:135`) | [`swiglu`] |
//!
//! ABI contract: `csrc/d41f_abi_vision_ops.h` (read it first: it records the
//! four-segment rotary cache order and the gate-first SwiGLU half order, both
//! taken from the export's own evidence). Conventions:
//!
//!   - bf16 travels as `u16` (dtype 1); the conversion bit pattern is the
//!     payload, not a number to reinterpret;
//!   - every descriptor is dense row-major and exactly the shape the device code
//!     bakes (`rotary_dim = 64`, `hidden = 2816`, `cols = 5632`), because neither
//!     kernel takes a stride or extent argument beyond the token/row count;
//!   - the rotary entry is called once for q and once for k (the wheel launches
//!     the same kernel twice), and `interleaved` is explicit: only 0 is served.
//!
//! # The two recorded orders
//!
//! * Rotary: the 64-wide cache row is `(cos_row[16], cos_col[16], sin_row[16],
//!   sin_col[16])`; the kernel splits it at 32 (cos = `[:, :32]`, sin =
//!   `[:, 32:]`) and pairs column `c` with `c + 32` (NeoX, `interleaved=False`).
//!   The "half = 16" of `vit.py:203` is the per-axis width; the kernel's
//!   `half_dim = 32` is `rotary_dim / 2`. Both are right, they differ.
//! * SwiGLU: `gate` is the LEFT half (`x[:, :2816]`), `up` the right half
//!   (`x[:, 2816:5632]`), `out = bf16(silu(gate) * up)`. Read from the wheel's
//!   own indexing, recorded in the manifest as `swiglu_half_order`, and pinned by
//!   a swapped-half negative below: a swap changes every element and is not a
//!   shape error.
//!
//! # One block per position, 16 heads (re-exported artifact)
//!
//! The first export of the rotary collapsed its index map (a 7-element window
//! per thread, one angle per 4-element group, writes past the row); it was
//! re-exported with the row stride the wheel actually declares. The vendored
//! `apply_rotary/interleaved_false/kernel.cu` (`sha256 79fe34f9...`) indexes
//! `x[blockIdx.x * 1024 + (tid >> 3) * 256 + i * 64 + (tid & 7) * 4 (+32)]`, so
//! one block owns the whole 1024-wide row of one position: heads
//! `4 * (tid >> 3) + i` (16 of them), columns `(tid & 7) * 4 + j`, each column
//! both as the first half and as its `+32` partner. 32 x 4 x 4 x 2 = 1024
//! elements, every column of every head exactly once, and the angle used is the
//! column's own (`cos_sin_local[j]` with column `= (tid & 7) * 4 + j`).
//!
//! The root cause of the first export is worth keeping: `rope_cuda.py:32-33`
//! declares `x` as (batch, seqlen, nheads, rotary_dim) with
//! `x_strides = (x_stride_b, x_stride_0, x_stride_1, 1)`, so `x_stride_0` is the
//! SEQLEN stride and `x_stride_1` the NHEADS stride - the first export passed
//! 64/1 ("contiguous inside a head") instead of 1024/64.
//!
//! `geometry_gate::the_exported_rotary_index_map_is_complete` replays this index
//! arithmetic rather than trusting the manifest, and cross-checks the numbers
//! the export itself recorded (`struct_check`). Both parity rows are now
//! expected green; the rotary row has no transcendental, so it must be
//! byte-exact.

#![allow(dead_code)]

use core::ffi::c_void;

use ds41f_sys::abi::{dtype, Tensor};

/// `rotary_dim`: the 64-wide rotary window, and the cache row width.
pub const ROTARY_DIM: i64 = 64;
/// `rotary_dim / 2`: the kernel's `half_dim`, i.e. where the cache splits into
/// cos and sin.
pub const ROTARY_HALF: i64 = 32;
/// One per-axis segment of the 2-D cache (row or column, cos or sin).
pub const ROTARY_SEGMENT: i64 = 16;
/// `nheads` of the vision attention, baked in the export's host assertions.
pub const ROTARY_HEADS: i64 = 16;
/// One position's row: `nheads * rotary_dim = 1024`. This is also the row stride
/// the export was built with (`x_stride_0`), and the extent one block covers.
pub const ROTARY_ROW: i64 = ROTARY_HEADS * ROTARY_DIM;

/// `hidden`: the SwiGLU output width and the per-half input width.
pub const SWIGLU_HIDDEN: i64 = 2816;
/// `2 * hidden`: the SwiGLU input row width.
pub const SWIGLU_COLS: i64 = 5632;
/// Block of the persistent SwiGLU kernel.
pub const SWIGLU_BLOCK: i64 = 1024;
/// Column chunks of 256 per row (`2816 = 11 * 256`).
pub const SWIGLU_CHUNKS: i64 = 11;
/// Token groups of 32 the grid covers in one wave (`148 / 11 = 13`).
pub const SWIGLU_GROUPS: i64 = 13;
/// Tokens a `num_expanded_tokens` walk advances per iteration (`13 * 32`).
pub const SWIGLU_WAVE: i64 = SWIGLU_GROUPS * 32;
/// grid.x of the export = the SM count injected at export time.
pub const SWIGLU_GRID: i64 = 148;

/// bf16 -> f32, exact: bf16 is the top 16 bits of f32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// f32 -> bf16, round-to-nearest-even: the same rule as the emitted kernels'
/// `__float2bfloat16_rn` and as `csrc/vision_ops.cpp::f32_to_bf16`.
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if bits & 0x7fff_ffff > 0x7f80_0000 {
        return ((bits >> 16) | 0x0040) as u16; // NaN stays NaN
    }
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        #[link_name = "d41f_vision_apply_rotary_2d"]
        pub fn apply_rotary_2d(
            cos_sin_cache: *const Tensor,
            x: *mut Tensor,
            seqlen_offset: i32,
            interleaved: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_vision_swiglu"]
        pub fn swiglu(x: *const Tensor, out: *mut Tensor, stream: *mut c_void) -> i32;
    }
}

fn host_2d<T>(buffer: &mut [T], rows: i64, cols: i64, dtype_code: i32) -> Tensor {
    assert_eq!(
        buffer.len() as i64,
        rows * cols,
        "buffer length {} does not match [{rows}, {cols}]",
        buffer.len()
    );
    Tensor::contiguous_2d(buffer.as_mut_ptr().cast(), rows, cols, dtype_code)
}

/// In-place 2-D rotary over every 1024-wide row of `x`.
///
/// `cos_sin_cache` is `[window, 64]` f32 and `x` is `[rows, 1024]` bf16 (16 heads
/// of 64 per row); row `r` uses cache row `seqlen_offset + r` for all 16 heads,
/// and a position outside `[0, window)` is zeroed rather than clamped (that is
/// what the emitted kernel does). `rows` is passed separately because it is the
/// entry's grid dimension.
pub fn apply_rotary_2d(
    cos_sin_cache: &mut [f32],
    x: &mut [u16],
    rows: i64,
    seqlen_offset: i32,
    interleaved: i32,
) -> Result<(), String> {
    if cos_sin_cache.is_empty() || cos_sin_cache.len() as i64 % ROTARY_DIM != 0 {
        return Err(format!(
            "cos_sin_cache length {} is not a multiple of {ROTARY_DIM}",
            cos_sin_cache.len()
        ));
    }
    if x.len() as i64 != rows * ROTARY_ROW {
        return Err(format!(
            "x length {} does not match [{rows}, {ROTARY_ROW}]",
            x.len()
        ));
    }
    let window = cos_sin_cache.len() as i64 / ROTARY_DIM;
    let cache = host_2d(cos_sin_cache, window, ROTARY_DIM, dtype::F32);
    let mut input = host_2d(x, rows, ROTARY_ROW, dtype::BF16);
    // SAFETY: both descriptors point at live Rust buffers for the duration of the
    // call; the shim only reads the descriptor and the kernel never sees the
    // descriptors themselves.
    let code = unsafe {
        ffi::apply_rotary_2d(
            &cache,
            &mut input,
            seqlen_offset,
            interleaved,
            crate::stream::entry_or_refuse("apply_rotary_2d"),
        )
    };
    crate::status_result(code)
}

/// `out[t, c] = bf16(silu(x[t, c]) * x[t, 2816 + c])` for `[n, 5632] -> [n, 2816]`.
pub fn swiglu(x: &mut [u16], out: &mut [u16], n: i64) -> Result<(), String> {
    if x.len() as i64 != n * SWIGLU_COLS {
        return Err(format!(
            "x length {} does not match [{n}, {SWIGLU_COLS}]",
            x.len()
        ));
    }
    if out.len() as i64 != n * SWIGLU_HIDDEN {
        return Err(format!(
            "out length {} does not match [{n}, {SWIGLU_HIDDEN}]",
            out.len()
        ));
    }
    let input = host_2d(x, n, SWIGLU_COLS, dtype::BF16);
    let mut output = host_2d(out, n, SWIGLU_HIDDEN, dtype::BF16);
    // SAFETY: both descriptors point at live Rust buffers for the duration of the
    // call; the kernel only reads the input.
    let code = unsafe { ffi::swiglu(&input, &mut output, crate::stream::entry_or_refuse("swiglu")) };
    crate::status_result(code)
}

// ---------------------------------------------------------------------------
// Host oracle (always compiled; the `_ref` symbols of csrc/vision_ops.cpp)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod ref_oracle {
    use super::*;

    extern "C" {
        #[link_name = "d41f_vision_apply_rotary_2d_ref"]
        fn apply_rotary_2d_ref(
            cos_sin_cache: *const Tensor,
            x: *mut Tensor,
            seqlen_offset: i32,
            interleaved: i32,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_vision_swiglu_ref"]
        fn swiglu_ref(x: *const Tensor, out: *mut Tensor, stream: *mut c_void) -> i32;
    }

    fn host<T>(buffer: &[T], dims: &[i64], dtype_code: i32) -> Tensor {
        let expected: i64 = dims.iter().product();
        assert_eq!(
            buffer.len() as i64,
            expected,
            "oracle buffer length {} does not match dims {dims:?}",
            buffer.len()
        );
        Tensor::contiguous(buffer.as_ptr() as *mut c_void, dims, dtype_code)
    }

    /// The oracle body, called directly so the tests never touch the device path
    /// (the `_raw` variants take explicit descriptors for the rejection matrix).
    /// The descriptor aliases the `Vec` it was built from, which is exactly the
    /// in-place contract of the entry.
    pub fn rotary(
        cache: &[f32],
        x: &[u16],
        rows: usize,
        offset: i32,
        interleaved: i32,
    ) -> Result<Vec<u16>, String> {
        let out = x.to_vec();
        let rows = rows as i64;
        let window = cache.len() as i64 / ROTARY_DIM;
        let tc = host(cache, &[window, ROTARY_DIM], dtype::F32);
        let mut tx = host(&out, &[rows, ROTARY_ROW], dtype::BF16);
        let code =
            unsafe { apply_rotary_2d_ref(&tc, &mut tx, offset, interleaved, crate::stream::entry_or_refuse("apply_rotary_2d_ref")) };
        crate::status_result(code)?;
        Ok(out)
    }

    pub fn rotary_raw(tc: &Tensor, tx: &mut Tensor, offset: i32, interleaved: i32) -> i32 {
        unsafe { apply_rotary_2d_ref(tc, tx, offset, interleaved, crate::stream::entry_or_refuse("apply_rotary_2d_ref")) }
    }

    pub fn swiglu_body(x: &[u16], n: usize) -> Result<Vec<u16>, String> {
        let n = n as i64;
        let tx = host(x, &[n, SWIGLU_COLS], dtype::BF16);
        let out = vec![0u16; (n * SWIGLU_HIDDEN) as usize];
        let mut to = host(&out, &[n, SWIGLU_HIDDEN], dtype::BF16);
        let code = unsafe { swiglu_ref(&tx, &mut to, crate::stream::entry_or_refuse("swiglu_ref")) };
        crate::status_result(code)?;
        Ok(out)
    }

    pub fn swiglu_raw(tx: &Tensor, to: &mut Tensor) -> i32 {
        unsafe { swiglu_ref(tx, to, crate::stream::entry_or_refuse("swiglu_ref")) }
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

#[cfg(test)]
mod fixtures {
    use core::marker::PhantomData;

    /// A buffer whose base is 256-byte aligned, so a descriptor built from it
    /// satisfies the launcher's alignment gates (`float4`/`uint4` accesses).
    pub struct AlignedVec<T> {
        storage: Vec<u64>,
        len: usize,
        marker: PhantomData<T>,
    }

    impl<T: Copy> AlignedVec<T> {
        pub fn new(len: usize) -> Self {
            let bytes = len * core::mem::size_of::<T>();
            let words = (bytes + 255 + 8) / 8 + 1;
            AlignedVec {
                storage: vec![0u64; words],
                len,
                marker: PhantomData,
            }
        }

        pub fn from_slice(values: &[T]) -> Self {
            let mut out = Self::new(values.len());
            out.as_mut_slice().copy_from_slice(values);
            out
        }

        fn base(&self) -> *mut T {
            let raw = self.storage.as_ptr() as usize;
            let aligned = (raw + 255) & !255usize;
            aligned as *mut T
        }

        pub fn as_slice(&self) -> &[T] {
            // SAFETY: the storage outlives the slice and covers `len` elements at
            // the aligned base by construction.
            unsafe { core::slice::from_raw_parts(self.base(), self.len) }
        }

        pub fn as_mut_slice(&mut self) -> &mut [T] {
            // SAFETY: as above, with exclusive access (`&mut self`).
            unsafe { core::slice::from_raw_parts_mut(self.base(), self.len) }
        }
    }

    fn lcg(seed: u64) -> u64 {
        seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)
    }

    /// Deterministic f32 ramp in `[-1, 1)`.
    pub fn ramp(len: usize, seed: u64) -> Vec<f32> {
        let mut state = lcg(seed | 1);
        (0..len)
            .map(|_| {
                state = lcg(state);
                let unit = ((state >> 40) & 0xffff) as f32 / 32768.0 - 1.0;
                unit * 0.75
            })
            .collect()
    }

    /// Deterministic bf16 ramp (payloads of the same ramp, rounded).
    pub fn ramp_bf16(len: usize, seed: u64) -> Vec<u16> {
        ramp(len, seed)
            .into_iter()
            .map(super::f32_to_bf16)
            .collect()
    }

    /// A 2-D rotary cache with four distinguishable segments: the value depends
    /// on the position, on the column and on which of the four 16-wide segments
    /// the column belongs to, so a swapped cos/sin pair or a shifted segment
    /// boundary cannot look like rounding noise.
    pub fn rotary_cache(window: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(window * 64);
        for p in 0..window {
            for c in 0..64 {
                let segment = (c / 16) as f32;
                let value = 0.30 - 0.02 * c as f32 + 0.01 * p as f32 + 0.05 * segment;
                out.push(value);
            }
        }
        out
    }

    pub const ROTARY_WINDOW: usize = 8;
    pub const ROTARY_ROWS: usize = 5;
    pub const SWIGLU_N: usize = 6;
}

// ---------------------------------------------------------------------------
// Independent formula (no GPU): pins the oracle and proves the negatives
// ---------------------------------------------------------------------------

/// The same two formulas written a second time in Rust, so "the oracle is the
/// formula" is not an assumption: the tests below assert bit equality with the
/// C++ `_ref`, then perturb the one thing each order decides and assert the
/// result changes.
#[cfg(test)]
mod scalar {
    use super::{bf16_to_f32, f32_to_bf16, ROTARY_DIM, ROTARY_HALF, ROTARY_ROW, SWIGLU_HIDDEN};

    /// `interleaved = false` (the export): `x[c]` pairs with `x[c + 32]`.
    /// `segments_swapped` flips the two 32-wide cache halves (cos <-> sin), which
    /// is the segment-order negative.
    pub fn rotary(cache: &[f32], x: &[u16], rows: usize, offset: i32, segments_swapped: bool) -> Vec<u16> {
        let window = cache.len() / ROTARY_DIM as usize;
        let row_width = ROTARY_ROW as usize;
        let mut out = x.to_vec();
        for r in 0..rows {
            let position = offset as i64 + r as i64;
            let row = &mut out[r * row_width..(r + 1) * row_width];
            if position < 0 || position >= window as i64 {
                for value in row.iter_mut() {
                    *value = 0;
                }
                continue;
            }
            let cache_row = &cache[position as usize * 64..position as usize * 64 + 64];
            // Every head of the row uses the same cache row (the kernel visits
            // all 16 heads of a position).
            for head in row.chunks_mut(64) {
                for c in 0..ROTARY_HALF as usize {
                    let (cosine, sine) = if segments_swapped {
                        (cache_row[32 + c], cache_row[c])
                    } else {
                        (cache_row[c], cache_row[32 + c])
                    };
                    let first = bf16_to_f32(head[c]);
                    let second = bf16_to_f32(head[c + 32]);
                    head[c] = f32_to_bf16(first.mul_add(cosine, -(second * sine)));
                    head[c + 32] = f32_to_bf16(first.mul_add(sine, second * cosine));
                }
            }
        }
        out
    }

    /// The interleaved reading of the same cache: `x[2k]` pairs with `x[2k + 1]`
    /// and uses `cos[k]`. Not served by the entry - this is the negative that
    /// proves the flag is load-bearing.
    pub fn rotary_interleaved(cache: &[f32], x: &[u16], rows: usize, offset: i32) -> Vec<u16> {
        let window = cache.len() / ROTARY_DIM as usize;
        let row_width = ROTARY_ROW as usize;
        let mut out = x.to_vec();
        for r in 0..rows {
            let position = offset as i64 + r as i64;
            let row = &mut out[r * row_width..(r + 1) * row_width];
            if position < 0 || position >= window as i64 {
                for value in row.iter_mut() {
                    *value = 0;
                }
                continue;
            }
            let cache_row = &cache[position as usize * 64..position as usize * 64 + 64];
            for head in row.chunks_mut(64) {
                for k in 0..32usize {
                    let cosine = cache_row[k];
                    let sine = cache_row[32 + k];
                    let first = bf16_to_f32(head[2 * k]);
                    let second = bf16_to_f32(head[2 * k + 1]);
                    head[2 * k] = f32_to_bf16(first.mul_add(cosine, -(second * sine)));
                    head[2 * k + 1] = f32_to_bf16(first.mul_add(sine, second * cosine));
                }
            }
        }
        out
    }

    /// `swapped_halves` reads the gate from the right half and up from the left -
    /// the negative the manifest's `swiglu_half_order` exists to prevent.
    pub fn swiglu(x: &[u16], n: usize, swapped_halves: bool) -> Vec<u16> {
        let mut out = vec![0u16; n * SWIGLU_HIDDEN as usize];
        for t in 0..n {
            let row = &x[t * 5632..t * 5632 + 5632];
            for c in 0..SWIGLU_HIDDEN as usize {
                let (left, right) = (bf16_to_f32(row[c]), bf16_to_f32(row[2816 + c]));
                let (gate, up) = if swapped_halves { (right, left) } else { (left, right) };
                let silu = gate / (1.0 + (-gate).exp());
                out[t * SWIGLU_HIDDEN as usize + c] = f32_to_bf16(silu * up);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Non-GPU oracle expectations and the negative cases
// ---------------------------------------------------------------------------

#[cfg(test)]
mod oracle_expectations {
    use super::fixtures::*;
    use super::ref_oracle;
    use super::*;
    use ds41f_sys::abi::status;

    fn count_differing(a: &[u16], b: &[u16]) -> usize {
        assert_eq!(a.len(), b.len(), "images of different length");
        a.iter().zip(b.iter()).filter(|(x, y)| x != y).count()
    }

    /// The oracle reproduces the documented 2-D formula at position 0, every one
    /// of the 16 heads of a row rotates, and the independent Rust rewrite agrees
    /// bit for bit.
    #[test]
    fn rotary_at_position_zero_matches_the_formula() {
        let cache = rotary_cache(ROTARY_WINDOW);
        let x = ramp_bf16(ROTARY_ROWS * ROTARY_ROW as usize, 11);
        let got = ref_oracle::rotary(&cache, &x, ROTARY_ROWS, 0, 0).expect("rotary ref");
        let want = scalar::rotary(&cache, &x, ROTARY_ROWS, 0, false);
        assert_eq!(got, want, "the C++ reference and the Rust formula disagree");
        assert_ne!(got, x, "a rotary that changes nothing is not a rotary");
        // All 16 heads of a position share one cache row, and every head must
        // have moved: a reference that stops after the first head would pass
        // `got != x` but not this.
        for row in 0..ROTARY_ROWS {
            for head in 0..ROTARY_HEADS as usize {
                let base = (row * ROTARY_ROW as usize) + head * 64;
                assert_ne!(
                    &got[base..base + 64],
                    &x[base..base + 64],
                    "row {row} head {head} did not rotate"
                );
            }
        }

        // The four-segment order is load-bearing: swapping the two 32-wide cache
        // halves (cos <-> sin) must change the result.
        let swapped = scalar::rotary(&cache, &x, ROTARY_ROWS, 0, true);
        let differing = count_differing(&got, &swapped);
        println!("VISION-ROTARY segment-swap: differing={differing} of {}", got.len());
        assert!(
            differing > got.len() / 2,
            "swapping cos and sin segments changed {differing} of {} elements - the segment \
             order is not being exercised",
            got.len()
        );
    }

    /// The last row of the window uses the last cache row, and the row past the
    /// window is zeroed (the emitted kernel substitutes cos = sin = 0 there
    /// instead of clamping, so this is a defined result, not an OOB read).
    #[test]
    fn rotary_at_the_end_of_the_window_and_one_row_past_it() {
        const ROW: usize = ROTARY_ROW as usize;
        let cache = rotary_cache(ROTARY_WINDOW);
        let x = ramp_bf16(3 * ROW, 12);
        let offset = (ROTARY_WINDOW - 2) as i32; // positions 6, 7, 8; the window is 0..7
        let got = ref_oracle::rotary(&cache, &x, 3, offset, 0).expect("rotary ref");

        let last = &cache[(ROTARY_WINDOW - 1) * 64..ROTARY_WINDOW * 64];
        let last_cache = last.to_vec();
        let last_row = &x[ROW..2 * ROW];
        let last_formula = scalar::rotary(&last_cache, last_row, 1, 0, false);
        assert_eq!(
            &got[ROW..2 * ROW],
            &last_formula[..],
            "position {} must use cache row {} (the end of the window)",
            ROTARY_WINDOW - 1,
            ROTARY_WINDOW - 1
        );
        assert_ne!(
            &got[ROW..2 * ROW],
            last_row,
            "the end-of-window row must actually rotate"
        );
        assert!(
            got[2 * ROW..3 * ROW].iter().all(|value| *value == 0),
            "position {} is past the window and must be zeroed, got {:?}",
            ROTARY_WINDOW,
            &got[2 * ROW..2 * ROW + 16]
        );
        assert!(
            &got[0..ROW] != &x[0..ROW],
            "position {} must still rotate",
            ROTARY_WINDOW - 2
        );
        // The zeroed row is zeroed in every head, not just the first 64 bytes.
        for head in 0..ROTARY_HEADS as usize {
            let base = 2 * ROW + head * 64;
            assert!(
                got[base..base + 64].iter().all(|value| *value == 0),
                "past-the-window head {head} was not zeroed"
            );
        }
    }

    /// Flipping `interleaved` changes the arithmetic, and the entry rejects the
    /// flag instead of silently reinterpreting the cache.
    #[test]
    fn the_interleaved_layout_differs_and_the_entry_rejects_it() {
        let cache = rotary_cache(ROTARY_WINDOW);
        let x = ramp_bf16(ROTARY_ROWS * ROTARY_ROW as usize, 13);
        let neox = ref_oracle::rotary(&cache, &x, ROTARY_ROWS, 0, 0).expect("rotary ref");
        let interleaved = scalar::rotary_interleaved(&cache, &x, ROTARY_ROWS, 0);
        let differing = count_differing(&neox, &interleaved);
        println!("VISION-ROTARY interleaved: differing={differing} of {}", neox.len());
        assert!(
            differing > neox.len() / 2,
            "the interleaved flag changed only {differing} of {} elements",
            neox.len()
        );

        let mut cache_copy = cache.clone();
        let mut x_copy = x.clone();
        let error = apply_rotary_2d(&mut cache_copy, &mut x_copy, ROTARY_ROWS as i64, 0, 1)
            .expect_err("interleaved = 1 must be refused");
        println!("VISION-ROTARY interleaved rejection: {error}");
        assert!(
            error.contains("interleaved"),
            "the message must name the flag: {error}"
        );
        assert!(
            error.contains("interleaved_false"),
            "the message must name the exported variant: {error}"
        );

        // The oracle keeps the same contract.
        let mut raw = host_rotary(&cache, &x);
        let code = ref_oracle::rotary_raw(&raw.0, &mut raw.1, 0, 1);
        assert_eq!(code, status::ERR_UNSUPPORTED, "the reference must refuse it too");
    }

    fn host_rotary(cache: &[f32], x: &[u16]) -> (ds41f_sys::abi::Tensor, ds41f_sys::abi::Tensor) {
        let window = (cache.len() as i64) / ROTARY_DIM;
        let rows = (x.len() as i64) / ROTARY_ROW;
        (
            Tensor::contiguous_2d(cache.as_ptr() as *mut c_void, window, ROTARY_DIM, dtype::F32),
            Tensor::contiguous_2d(x.as_ptr() as *mut c_void, rows, ROTARY_ROW, dtype::BF16),
        )
    }

    /// SwiGLU: the gate is the left half, and swapping the halves changes nearly
    /// every element (which is why the manifest records the order at all).
    #[test]
    fn swiglu_matches_the_formula_and_a_half_swap_changes_the_result() {
        let x = ramp_bf16(SWIGLU_N * SWIGLU_COLS as usize, 21);
        let got = ref_oracle::swiglu_body(&x, SWIGLU_N).expect("swiglu ref");
        let want = scalar::swiglu(&x, SWIGLU_N, false);
        assert_eq!(got, want, "the C++ reference and the Rust formula disagree");

        let swapped = scalar::swiglu(&x, SWIGLU_N, true);
        let differing = count_differing(&got, &swapped);
        println!(
            "VISION-SWIGLU half-swap: differing={differing} of {} ({:.1}%)",
            got.len(),
            100.0 * differing as f64 / got.len() as f64
        );
        assert!(
            differing > got.len() * 9 / 10,
            "a half swap changed only {differing} of {} elements",
            got.len()
        );
    }

    /// The descriptor gate: every rejection is named, and none of them silently
    /// falls back to the host body.
    #[test]
    fn the_rejection_matrix_is_named() {
        let cache = rotary_cache(ROTARY_WINDOW);
        let x = ramp_bf16(ROTARY_ROWS * ROTARY_ROW as usize, 31);

        // rotary: wrong cache dtype (the cache must stay f32).
        let (mut tc, mut tx) = host_rotary(&cache, &x);
        tc.dtype = dtype::BF16;
        assert_eq!(
            ref_oracle::rotary_raw(&tc, &mut tx, 0, 0),
            status::ERR_UNSUPPORTED
        );
        assert!(crate::last_error().contains("dtype"), "{}", crate::last_error());

        // rotary: wrong row width on either side. 64 is the width of ONE head,
        // which is exactly the mistake the first export made - it must be a
        // shape error, not a silently different binding.
        let (mut tc, mut tx) = host_rotary(&cache, &x);
        tc.shape[1] = 32;
        assert_eq!(ref_oracle::rotary_raw(&tc, &mut tx, 0, 0), status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("shape[1]"),
            "{}",
            crate::last_error()
        );
        let (mut tc, mut tx) = host_rotary(&cache, &x);
        tx.shape[1] = 64;
        assert_eq!(ref_oracle::rotary_raw(&tc, &mut tx, 0, 0), status::ERR_SHAPE);
        assert!(
            crate::last_error().contains("1024"),
            "the message must say the row is 1024 wide: {}",
            crate::last_error()
        );

        // rotary: a non-dense row stride has no meaning for this kernel.
        let (mut tc, mut tx) = host_rotary(&cache, &x);
        tx.stride[0] = 128;
        assert_eq!(
            ref_oracle::rotary_raw(&tc, &mut tx, 0, 0),
            status::ERR_UNSUPPORTED
        );
        assert!(
            crate::last_error().contains("dense"),
            "{}",
            crate::last_error()
        );

        // rotary: a negative window offset would index before the cache.
        let (mut tc, mut tx) = host_rotary(&cache, &x);
        assert_eq!(
            ref_oracle::rotary_raw(&tc, &mut tx, -1, 0),
            status::ERR_INVALID
        );
        assert!(
            crate::last_error().contains("negative"),
            "{}",
            crate::last_error()
        );

        // rotary: a null descriptor is refused, not dereferenced.
        let (_, mut tx) = host_rotary(&cache, &x);
        let null: *const Tensor = core::ptr::null();
        assert_eq!(
            unsafe {
                ffi::apply_rotary_2d(null, &mut tx, 0, 0, core::ptr::null_mut())
            },
            status::ERR_INVALID
        );

        // swiglu: both halves of the shape contract.
        let mut xw = ramp_bf16(2 * SWIGLU_COLS as usize, 32);
        let mut out = vec![0u16; 2 * SWIGLU_HIDDEN as usize];
        let input = host_2d(&mut xw, 2, SWIGLU_COLS, dtype::BF16);
        let mut output = host_2d(&mut out, 2, SWIGLU_HIDDEN, dtype::BF16);
        let mut wrong = input;
        wrong.shape[1] = SWIGLU_HIDDEN;
        assert_eq!(
            ref_oracle::swiglu_raw(&wrong, &mut output),
            status::ERR_SHAPE
        );
        let mut wrong_out = output;
        wrong_out.shape[1] = SWIGLU_COLS;
        assert_eq!(
            ref_oracle::swiglu_raw(&input, &mut wrong_out),
            status::ERR_SHAPE
        );
        let mut wrong_rows = output;
        wrong_rows.shape[0] = 3;
        assert_eq!(
            ref_oracle::swiglu_raw(&input, &mut wrong_rows),
            status::ERR_SHAPE
        );
        assert!(
            crate::last_error().contains("shape[0]") || crate::last_error().contains("shape[1]"),
            "{}",
            crate::last_error()
        );
        let mut wrong_dtype = input;
        wrong_dtype.dtype = dtype::F32;
        assert_eq!(
            ref_oracle::swiglu_raw(&wrong_dtype, &mut output),
            status::ERR_UNSUPPORTED
        );
        assert!(
            crate::last_error().contains("dtype"),
            "{}",
            crate::last_error()
        );
    }
}

// ---------------------------------------------------------------------------
// Non-GPU geometry gate: the launch table against the exported host stack
// ---------------------------------------------------------------------------

/// Reverse-solves every `host.c` launch stack and compares it with
/// `csrc/vision_launch_table.h`, the same header the launcher includes to pass
/// `threads` and `smem` at each launch.
///
/// Stack layout (`p` arguments, `g` grid dimensions):
///
///     [kernel args..., grid dims..., block.x, block.y, block.z, (smem), stream]
///
/// plus one extra, never-passed slot the TVM codegen always writes. That is
/// `p + g + 4` real slots without dynamic shared memory and `p + g + 5` with it,
/// the smem literal (when present) sitting at slot `p + g + 3`. `g` and the smem
/// slot are solved rather than assumed, and `threads` is cross-checked against
/// the kernel's `__launch_bounds__` in the manifest, which is an independent
/// anchor: a stack read that slips one slot cannot pass.
///
/// Negative case (run live, by hand): setting `apply_rotary_2d`'s 32
/// to 16 fails the `__launch_bounds__` row, and setting `swiglu`'s smem 0 to 1
/// fails the slot-count row.
#[cfg(test)]
mod geometry_gate {
    use super::{ROTARY_DIM, ROTARY_ROW};
    use std::collections::BTreeMap;

    struct Launch {
        id: String,
        threads: i64,
        smem: i64,
        kernel: usize,
        host: String,
    }

    /// Grid and launcher text each row must produce. The grid strings are the
    /// normalized expressions `host.c` pushes; the launcher strings must appear
    /// in csrc/cuda/w5v_ops_cuda.cu.
    struct Expected {
        id: &'static str,
        grid: &'static [&'static str],
        launcher: &'static [&'static str],
    }

    const EXPECTED: &[Expected] = &[
        Expected {
            id: "apply_rotary_2d",
            // host.c pushes gridDim.x and gridDim.y (the manifest records
            // n_grid_dims = 2); gridDim.z = 1 is not pushed.
            grid: &["seqlen", "1"],
            launcher: &[
                "_rope_kernel_kernel<<<dim3(static_cast<unsigned>(rows), 1u, 1u)",
                "static_cast<int32_t>(rows), seqlen_offset",
                "static_cast<int32_t>(window));",
            ],
        },
        Expected {
            id: "swiglu",
            grid: &["148"],
            launcher: &[
                "swiglu_forward_and_per_token_cast_kernel_cuda_kernel<<<dim3(D41F_VISION_SWIGLU_GRID, 1u, 1u)",
            ],
        },
    ];

    const TABLE: &str = include_str!("../csrc/vision_launch_table.h");
    const LAUNCHER: &str = include_str!("../csrc/cuda/w5v_ops_cuda.cu");
    const ABI: &str = include_str!("../csrc/d41f_abi_vision_ops.h");
    const ROTARY_KERNEL: &str = include_str!(
        "../../vendor/TileLang/kernels/w5v06/apply_rotary/interleaved_false/kernel.cu"
    );
    const SWIGLU_KERNEL: &str =
        include_str!("../../vendor/TileLang/kernels/w5v06/swiglu_forward/bf16_2816/kernel.cu");

    fn table() -> Vec<Launch> {
        let lines: Vec<&str> = TABLE.lines().collect();
        let mut rows = Vec::new();
        let mut index = 0usize;
        while index < lines.len() {
            let trimmed = lines[index].trim();
            if !trimmed.starts_with("D41F_VISION_LAUNCH(") {
                index += 1;
                continue;
            }
            let mut row = trimmed.to_string();
            while !row.contains(')') {
                index += 1;
                row.push(' ');
                row.push_str(lines.get(index).expect("unterminated row").trim());
            }
            index += 1;
            let start = "D41F_VISION_LAUNCH(".len();
            let end = start + row[start..].find(')').expect("unterminated row");
            let body = &row[start..end];
            let fields: Vec<&str> = body.split(',').map(str::trim).collect();
            assert_eq!(fields.len(), 5, "row needs 5 fields: {body}");
            rows.push(Launch {
                id: fields[0].to_string(),
                threads: fields[1].parse().expect("threads"),
                smem: fields[2].parse().expect("smem"),
                kernel: fields[3].parse().expect("kernel index"),
                host: fields[4].trim_matches('"').to_string(),
            });
        }
        assert!(!rows.is_empty(), "no rows parsed from the launch table");
        rows
    }

    struct HostStack {
        slots: i64,
        real_slots: i64,
        exprs: Vec<String>,
        literals: BTreeMap<i64, i64>,
    }

    fn normalize(text: &str) -> String {
        text.chars().filter(|c| !c.is_whitespace()).collect()
    }

    fn unwrap_int64(rhs: &str) -> String {
        let trimmed = rhs.trim();
        let inner = trimmed.strip_prefix("((int64_t)").unwrap_or(trimmed);
        let inner = inner.strip_suffix(')').unwrap_or(inner);
        inner.trim().to_string()
    }

    fn host_stack(path: &std::path::Path, kernel: usize) -> HostStack {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let mut segments: Vec<(&str, &str)> = Vec::new();
        let mut cursor = 0usize;
        while let Some(offset) = text[cursor..].find("_packed == NULL)") {
            let marker = cursor + offset;
            let symbol_start = text[..marker].rfind("if (").expect("if ( prefix") + 4;
            let symbol = &text[symbol_start..marker];
            if !symbol.starts_with("__tvm_set_device") {
                segments.push((symbol, &text[cursor..marker]));
            }
            cursor = marker + "_packed == NULL)".len();
        }
        assert!(
            kernel < segments.len(),
            "{}: only {} launch segments, wanted #{}",
            path.display(),
            segments.len(),
            kernel
        );
        let (symbol, segment) = segments[kernel];

        let mut slots = 0i64;
        let mut real_slots = 0i64;
        let mut exprs: Vec<String> = Vec::new();
        let mut literals = BTreeMap::new();
        let mut rest = segment;
        while let Some(offset) = rest.find("stack_ffi_any)[") {
            let after = &rest[offset + "stack_ffi_any)[".len()..];
            let close = after.find(']').expect("slot index");
            let index: i64 = after[..close].parse().expect("slot index digits");
            let tail = &after[close + 1..];
            let statement_end = tail.find(';').expect("statement end");
            let statement = tail[..statement_end].trim();
            if let Some(value) = statement.strip_prefix(".type_index) = ") {
                let type_index: i64 = value.trim().parse().unwrap_or(-1);
                if type_index != 0 && index + 1 > real_slots {
                    real_slots = index + 1;
                }
            } else if let Some(value) = statement.strip_prefix(".v_int64) = ") {
                let expr = normalize(&unwrap_int64(value));
                while exprs.len() <= index as usize {
                    exprs.push(String::new());
                }
                exprs[index as usize] = expr.clone();
                if let Ok(number) = expr.parse::<i64>() {
                    literals.insert(index, number);
                }
            }
            if index + 1 > slots {
                slots = index + 1;
            }
            rest = &after[close..];
        }
        assert!(slots > 0, "{}: no stack slots parsed ({symbol})", path.display());
        assert_eq!(
            exprs.len() as i64,
            slots,
            "{}: slot text and slot count disagree",
            path.display()
        );
        HostStack {
            slots,
            real_slots,
            exprs,
            literals,
        }
    }

    fn manifest_field(variant_dir: &std::path::Path, field: &str, kernel: usize) -> String {
        let path = variant_dir.join("manifest.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let needle = format!("\"{field}\"");
        let mut starts: Vec<usize> = Vec::new();
        let mut cursor = 0usize;
        while let Some(offset) = text[cursor..].find(&needle) {
            starts.push(cursor + offset);
            cursor += offset + needle.len();
        }
        let begin = *starts.get(kernel).unwrap_or_else(|| {
            panic!("{}: only {} {field} blocks", path.display(), starts.len())
        });
        let field_text = &text[begin + needle.len()..];
        let colon = field_text.find(':').expect("field value");
        let quoted = field_text[colon..].find('"').expect("field quote") + colon + 1;
        let end = field_text[quoted..].find('"').expect("field end") + quoted;
        field_text[quoted..end].to_string()
    }

    fn param_count(variant_dir: &std::path::Path, kernel: usize) -> i64 {
        let path = variant_dir.join("manifest.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let mut starts: Vec<usize> = Vec::new();
        let mut cursor = 0usize;
        while let Some(offset) = text[cursor..].find("\"params_cu_order\"") {
            starts.push(cursor + offset);
            cursor += offset + "\"params_cu_order\"".len();
        }
        assert!(
            kernel < starts.len(),
            "{}: only {} params_cu_order blocks",
            path.display(),
            starts.len()
        );
        let begin = starts[kernel];
        let end = starts.get(kernel + 1).copied().unwrap_or(text.len());
        let decls = text[begin..end].matches("\"decl\"").count() as i64;
        assert!(decls > 0, "{}: kernel #{} has no params", path.display(), kernel);
        decls
    }

    #[test]
    fn launcher_geometry_matches_the_exported_host_stack() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vendor/TileLang/kernels");
        let rows = table();
        assert_eq!(rows.len(), 2, "the table must cover both vision kernels");
        for row in &rows {
            let expected = EXPECTED
                .iter()
                .find(|entry| entry.id == row.id)
                .unwrap_or_else(|| panic!("{}: no expectation for this row", row.id));
            let host_path = root.join(&row.host);
            let variant_dir = host_path.parent().expect("host.c has a parent").to_path_buf();
            let n_params = param_count(&variant_dir, row.kernel);
            let bounds = manifest_field(&variant_dir, "launch_bounds", row.kernel);
            let block_x: i64 = bounds
                .split(',')
                .next()
                .expect("threads")
                .trim()
                .parse()
                .expect("launch_bounds threads");
            let stack = host_stack(&host_path, row.kernel);
            assert_eq!(
                stack.slots - stack.real_slots,
                1,
                "{}: the TVM stack must end with exactly one never-passed slot, {} pushed in {}",
                row.id,
                row.host,
                stack.slots
            );

            let mut solved: Option<(i64, i64, i64)> = None; // (grid, threads, smem)
            for grid_dims in 1i64..=3 {
                let base = n_params + grid_dims + 3;
                let threads = match stack.literals.get(&(n_params + grid_dims)) {
                    Some(value) => *value,
                    None => continue,
                };
                if threads != block_x {
                    continue;
                }
                if stack.real_slots == base {
                    solved = Some((grid_dims, threads, 0));
                    break;
                }
                if stack.real_slots == base + 1 {
                    if let Some(smem) = stack.literals.get(&base) {
                        solved = Some((grid_dims, threads, *smem));
                        break;
                    }
                }
            }
            let (grid_dims, threads, smem) = solved.unwrap_or_else(|| {
                panic!(
                    "{}: the {} slots of {} (n_params {n_params}, __launch_bounds__ {block_x}) \
                     fit neither a 1/2/3-D grid without smem nor one with a smem slot",
                    row.id, stack.slots, row.host
                )
            });
            assert_eq!(
                (row.threads, row.smem),
                (threads, smem),
                "{}: launcher table says (threads {}, smem {}) but host.c reverse-solves to \
                 (threads {threads}, smem {smem}) [n_params {n_params}, {grid_dims} grid dims, \
                 {} real of {} slots, kernel #{}]",
                row.id,
                row.threads,
                row.smem,
                stack.real_slots,
                stack.slots,
                row.kernel
            );
            assert_eq!(
                grid_dims as usize,
                expected.grid.len(),
                "{}: host.c pushes {grid_dims} grid dims, the gate expects {}",
                row.id,
                expected.grid.len()
            );
            for (dim, want) in expected.grid.iter().enumerate() {
                let slot = n_params + dim as i64;
                assert_eq!(
                    stack.exprs[slot as usize],
                    normalize(want),
                    "{}: grid dim {dim} of {} is `{}`, the gate expects `{}`",
                    row.id,
                    row.host,
                    stack.exprs[slot as usize],
                    normalize(want)
                );
            }
            for needle in expected.launcher {
                assert!(
                    LAUNCHER.contains(needle),
                    "{}: the launcher does not contain `{needle}`",
                    row.id
                );
            }
        }
    }

    fn abi_define(name: &str) -> i64 {
        let needle = format!("#define {name} ");
        let line = ABI
            .lines()
            .find(|line| line.starts_with(&needle))
            .unwrap_or_else(|| panic!("{name} is not defined in d41f_abi_vision_ops.h"));
        line[needle.len()..]
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} is not a literal: {line}"))
    }

    fn rotary_variant_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vendor/TileLang/kernels/w5v06/apply_rotary/interleaved_false")
    }

    /// Reads `"key": <int>` out of a manifest. The files are generated JSON with
    /// one field per line, so a string search is enough and keeps the gate free
    /// of a JSON dependency (the shape facts it needs are the numbers, not the
    /// structure).
    fn manifest_int(text: &str, key: &str) -> i64 {
        let needle = format!("\"{key}\":");
        let at = text
            .find(&needle)
            .unwrap_or_else(|| panic!("manifest has no {key}"));
        let rest = &text[at + needle.len()..];
        let digits: String = rest
            .trim_start()
            .trim_start_matches('[')
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '-')
            .collect();
        digits
            .parse()
            .unwrap_or_else(|_| panic!("manifest {key} is not an integer: {rest:.40}"))
    }

    /// Reads `"key": "<string>"` out of a manifest.
    fn manifest_str<'a>(text: &'a str, key: &str) -> &'a str {
        let needle = format!("\"{key}\":");
        let at = text
            .find(&needle)
            .unwrap_or_else(|| panic!("manifest has no {key}"));
        let rest = &text[at + needle.len()..];
        let open = rest
            .find('"')
            .unwrap_or_else(|| panic!("manifest {key} is not a string: {rest:.40}"));
        let tail = &rest[open + 1..];
        let close = tail
            .find('"')
            .unwrap_or_else(|| panic!("manifest {key} is unterminated"));
        &tail[..close]
    }

    /// The SwiGLU grid is the SM count injected at export time, and it is only
    /// meaningful because it covers the 143 blocks that do work. The guard inside
    /// the kernel is a compile-time literal, so a host with fewer SMs cannot be
    /// served by launching a smaller grid: it needs a re-export.
    #[test]
    fn the_swiglu_grid_is_the_injected_sm_count_and_covers_the_working_blocks() {
        let chunks = abi_define("D41F_VISION_SWIGLU_CHUNKS");
        let groups = abi_define("D41F_VISION_SWIGLU_GROUPS");
        let grid = abi_define("D41F_VISION_SWIGLU_GRID");
        assert_eq!(chunks, 11, "2816 = 11 * 256 columns");
        assert_eq!(groups, 13, "148 / 11 = 13 token groups of 32");
        assert_eq!(grid, 148, "the export's SM count");

        // The kernel's own early return: `if (143 <= ((int)blockIdx.x)) { return; }`.
        let marker = "<= ((int)blockIdx.x))";
        let guard_at = SWIGLU_KERNEL
            .find(marker)
            .unwrap_or_else(|| panic!("the swiglu kernel no longer carries `{marker}`"));
        assert!(
            SWIGLU_KERNEL[guard_at + marker.len()..].contains("return;"),
            "the guard `{marker}` no longer returns: it is not the working-block bound"
        );
        let head = &SWIGLU_KERNEL[..guard_at];
        let open = head.rfind('(').expect("guard (");
        let guard: i64 = head[open + 1..]
            .trim()
            .trim_start_matches('(')
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("guard is not a literal: {}", &head[open + 1..]));
        println!(
            "VISION-SWIGLU grid={grid} working_blocks={guard} idle={} chunks={chunks} groups={groups}",
            grid - guard
        );
        assert_eq!(
            guard,
            chunks * groups,
            "the working-block guard must be 11 * 13, the kernel says {guard}"
        );
        assert!(
            grid >= guard,
            "the persistent grid {grid} is smaller than the {guard} blocks that do work: the \
             export must be redone on this host's SM count"
        );
        assert!(
            grid - guard <= 8,
            "{} idle blocks is more than the export's 5; the grid and the guard drifted apart",
            grid - guard
        );
        // The batch index records the same floor; a re-export on a smaller device
        // would move both numbers together.
        let index = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../vendor/TileLang/kernels/w5v06/index.json"),
        )
        .expect("read the w5v06 index.json");
        assert_eq!(
            manifest_int(&index, "minimum_sm_count"),
            guard,
            "index.json minimum_sm_count disagrees with the kernel's working-block guard"
        );

        // The half order, from the emitted indexing: the right half is read at
        // +2816, and the row strides are 5632 (input) and 2816 (output).
        assert!(
            SWIGLU_KERNEL.contains("+ (int64_t)2816"),
            "the up half must be read at +2816"
        );
        assert!(
            SWIGLU_KERNEL.contains("* (int64_t)5632"),
            "the input row stride must be 5632"
        );
        assert!(
            SWIGLU_KERNEL.contains("* (int64_t)2816"),
            "the output row stride must be 2816"
        );
        assert!(
            SWIGLU_KERNEL.contains("expf((val_l * -0x1p+0f/*-1.000000e+00*/))"),
            "the activation must be silu of the left half (val_l), not of val_r"
        );
        assert!(
            SWIGLU_KERNEL.contains(") * val_r);"),
            "the up half must multiply the silu, not the other way round"
        );
        assert!(
            !SWIGLU_KERNEL.contains("expf((val_r"),
            "the activation must not be applied to the right half"
        );
    }

    /// The rotary export's index map, replayed rather than trusted.
    ///
    /// The first export of this kernel collapsed its index arithmetic (a
    /// 7-element window per thread, one angle per 4-element group, writes past
    /// the row); it was re-exported after the row stride was corrected
    /// (`x_strides = (x_stride_b, x_stride_0, x_stride_1, 1)`, so `x_stride_0`
    /// is the SEQLEN stride: 1024, not 64). This gate replays the emitted
    /// arithmetic and asserts the six properties the fix was supposed to deliver,
    /// then cross-checks the numbers the export itself recorded:
    ///
    ///   coverage 1024/1024 | zero duplicate writes | max column 63 |
    ///   16 heads (max head 15) | angle == column | row stride 1024
    ///
    /// Geometry is asserted too (`__launch_bounds__(32, 1)`; the launch-table
    /// gate pins threads 32 / smem 0 against host.c), so a re-export that also
    /// moved the block would be caught here.
    ///
    /// Negative case (run live): putting the previous kernel.cu back makes this
    /// test fail on the coverage assertion (79 distinct offsets of 1024), which
    /// is how the pin was validated before the fix landed.
    #[test]
    fn the_exported_rotary_index_map_is_complete() {
        // Geometry: unchanged by the re-export.
        assert!(
            ROTARY_KERNEL.contains("__launch_bounds__(32, 1)"),
            "the exported block is 32 threads"
        );

        // The emitted address algebra, in the C spelling of the vendored file.
        // One row per block, 1024 wide; heads 4 apart in the tid>>3 group, 64
        // apart in i; columns (tid & 7) * 4 + j; second half at +32.
        let head_stride = "((((int64_t)((int)blockIdx.x)) * (int64_t)1024) + \
            ((((int64_t)((int)threadIdx.x)) >> (int64_t)3) * (int64_t)256))";
        assert!(
            ROTARY_KERNEL.contains(head_stride),
            "the emitted load no longer advances 1024 per row and 256 per tid group"
        );
        assert!(
            ROTARY_KERNEL.contains("+ (((int64_t)i) * (int64_t)64)"),
            "the head loop must stride 64 (one head), not 4"
        );
        assert!(
            ROTARY_KERNEL.contains("+ ((((int64_t)((int)threadIdx.x)) & (int64_t)7) * (int64_t)4)"),
            "the column base must be (tid & 7) * 4"
        );
        let second_half = "(int64_t)4)) + (int64_t)32)";
        assert!(
            ROTARY_KERNEL.matches(second_half).count() >= 2,
            "the +32 partner must appear on both the load and the store side"
        );
        assert_eq!(
            ROTARY_KERNEL.matches("* (int64_t)1024").count(),
            4,
            "one row per block: 1024 must scale the row on both the two loads and the two stores"
        );
        // The angle follows the column: cos_sin_local[j] with j the lane inside
        // the vector, and the same j for sin.
        assert!(
            ROTARY_KERNEL.contains("float cosine = cos_sin_local[j];"),
            "the angle must come from the vector lane j (the column low bits)"
        );
        assert!(
            ROTARY_KERNEL.contains("float sine = cos_sin_local[(j + 4)];"),
            "the sine must come from the same lane, 4 slots later"
        );
        // The cache row is still 64 wide with the split at 32.
        assert!(
            ROTARY_KERNEL.contains(
                "((((int64_t)position) * (int64_t)64) + ((((int64_t)((int)threadIdx.x)) & \
                 (int64_t)7) * (int64_t)4)) + (int64_t)32)"
            ),
            "the sin half must be loaded 32 floats after the cos half"
        );

        // Replay: block 0, all 32 threads, i and j as the emitted loops.
        const ROW: i64 = ROTARY_ROW;
        let mut writes = vec![0i32; ROW as usize];
        let mut heads = std::collections::BTreeSet::new();
        let mut max_col = -1i64;
        let mut min_col = i64::MAX;
        let mut angle_mismatches = 0i64;
        let mut row_tail_overflow = 0i64;
        for tid in 0..32i64 {
            for i in 0..4i64 {
                for j in 0..4i64 {
                    let first = (tid >> 3) * 256 + i * 64 + (tid & 7) * 4 + j;
                    let second = first + 32;
                    if first < 0 || second >= ROW {
                        row_tail_overflow += 2; // both halves of the pair
                        continue;
                    }
                    // Pairing stays inside one head, second half at +32.
                    assert_eq!(first / 64, second / 64, "the +32 partner changed head");
                    assert_eq!(second - first, 32, "the partner offset is not +32");
                    // The angle index the kernel uses for this element.
                    let angle = (tid & 7) * 4 + j;
                    if angle != first % 64 {
                        angle_mismatches += 1;
                    }
                    for element in [first, second] {
                        writes[element as usize] += 1;
                        let head = element / 64;
                        heads.insert(head);
                        let col = element % 64;
                        max_col = max_col.max(col);
                        min_col = min_col.min(col);
                    }
                }
            }
        }
        let distinct = writes.iter().filter(|count| **count > 0).count() as i64;
        let duplicate_writes: i64 = writes
            .iter()
            .map(|count| (*count as i64 - 1).max(0))
            .sum();
        println!(
            "VISION-ROTARY replay: distinct={distinct}/{ROW} duplicate_writes={duplicate_writes} \
             max_col={max_col} min_col={min_col} heads={} max_head={} angle_mismatches={angle_mismatches} \
             row_stride={ROW}",
            heads.len(),
            heads.iter().next_back().copied().unwrap_or(-1)
        );
        assert_eq!(distinct, ROW, "coverage is {distinct}/{ROW}");
        assert_eq!(
            writes.iter().map(|c| *c as i64).sum::<i64>(),
            ROW,
            "the block issues more than one write per element"
        );
        assert_eq!(duplicate_writes, 0, "duplicate writes: {duplicate_writes}");
        assert_eq!(max_col, 63, "max column is {max_col}");
        assert_eq!(min_col, 0, "min column is {min_col}");
        assert_eq!(row_tail_overflow, 0, "row-tail overflow: {row_tail_overflow}");
        assert_eq!(heads.len(), 16, "the block must cover all 16 heads");
        assert_eq!(
            heads.iter().next_back().copied(),
            Some(15),
            "max head is not 15"
        );
        assert_eq!(angle_mismatches, 0, "angle != column for {angle_mismatches} elements");
        assert_eq!(ROW, 1024, "row stride is {ROW}");

        // Negative control: the same replay machinery, run on the pre-fix algebra
        // (`blockIdx.x * 64 + (tid >> 3) * 4 + (tid & 7) * 4 + i + j`, a 64-wide
        // row), must produce the defect that made the first export unusable: 79
        // distinct offsets with a maximum of 78. A replay that cannot tell the two
        // algebras apart would pass both, so this is what makes the assertions
        // above discriminating rather than decorative.
        let mut pre_fix = std::collections::BTreeSet::new();
        for tid in 0..32i64 {
            let base = (tid >> 3) * 4 + (tid & 7) * 4;
            for i in 0..4i64 {
                for j in 0..4i64 {
                    pre_fix.insert(base + i + j);
                    pre_fix.insert(base + i + j + 32);
                }
            }
        }
        println!(
            "VISION-ROTARY control (pre-fix algebra): distinct={} max_offset={}",
            pre_fix.len(),
            pre_fix.iter().next_back().copied().unwrap_or(-1)
        );
        assert_eq!(
            pre_fix.len(),
            79,
            "the control replay no longer reproduces the pre-fix defect"
        );
        assert_eq!(
            pre_fix.iter().next_back().copied(),
            Some(78),
            "the pre-fix algebra ended at offset 78 of a 64-wide row"
        );

        // The export recorded the same properties; the replay above is the
        // independent half, this is the crate's copy of the export's own claim.
        let manifest = std::fs::read_to_string(rotary_variant_dir().join("manifest.json"))
            .expect("read the rotary manifest");
        assert_eq!(
            manifest_str(&manifest, "struct_check_status"),
            "PASS",
            "the export's own struct check did not pass"
        );
        for (key, want) in [
            ("distinct_elements", 1024),
            ("duplicate_writes", 0),
            ("row_tail_overflow", 0),
            ("max_head", 15),
            ("max_col", 63),
            ("angle_mismatches", 0),
            ("row_stride_observed", 1024),
        ] {
            assert_eq!(
                manifest_int(&manifest, key),
                want,
                "manifest {key} disagrees with the replay"
            );
        }
        assert_eq!(
            manifest_str(&manifest, "expected_coverage_per_position"),
            "1024/1024",
            "the manifest's coverage claim is not 1024/1024"
        );
        assert_eq!(
            manifest_int(&manifest, "x_stride_0"),
            1024,
            "x_stride_0 is the SEQLEN stride and must be the row width"
        );
        assert_eq!(
            manifest_int(&manifest, "x_stride_1"),
            ROTARY_DIM,
            "x_stride_1 is the NHEADS stride and must be one head"
        );
    }
}

// ---------------------------------------------------------------------------
// CUDA parity (device-only)
// ---------------------------------------------------------------------------

/// CUDA vs host-oracle parity for both entries, one test per entry.
///
/// Compiled only in a `DS41F_WITH_CUDA_OPS=1` test build, so the sandbox reports
/// zero of these tests even under `--ignored`. On a GPU host run:
/// `cargo test -p ds41f-shim -- --ignored cuda_parity_vision`.
///
/// Every test asserts `d41f_cuda_ops_active() == 1` first (that value can only
/// come from an nvcc-compiled launcher), then the launcher's variant count, then
/// after the dispatch the variant name the launcher recorded, so a host-reference
/// fallback cannot masquerade as a CUDA run. Inputs and outputs live in
/// `cudaMalloc` memory; the oracle side is the same `_ref` body the source
/// describes, run on host copies, and the comparison is byte exact.
///
/// Expected device result: both rows green. The rotary row was expected RED while
/// the first export's index map was collapsed; the kernel was re-exported with
/// the corrected row stride (see the module note at the top of this file), so the
/// row is now a normal byte-exact comparison - the rope path has no
/// transcendental, so any difference is a defect, not a rounding budget.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::fixtures::*;
    use super::ref_oracle;
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::status;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn cudaGetLastError() -> i32;
        fn cudaGetErrorString(err: i32) -> *const core::ffi::c_char;
        // nvcc-compiled probes. d41f_cuda_ops_active also exists strongly in the
        // meta/decode and mHC launchers; the weak copy in ours keeps a lone link
        // resolvable.
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_w5v_ops_variant_count() -> i32;
        fn d41f_cuda_w5v_ops_last_variant() -> *const core::ffi::c_char;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;

    /// One CUDA context, one test at a time: the CUDA "last error" is per-thread
    /// but the context is shared, and a sticky error from one test otherwise
    /// makes the next one fail inside `cudaMalloc` and look like an independent
    /// defect. Poisoning is ignored on purpose.
    static CUDA_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn one_test_at_a_time() -> std::sync::MutexGuard<'static, ()> {
        CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn cuda_error_name(err: i32) -> String {
        let pointer = unsafe { cudaGetErrorString(err) };
        if pointer.is_null() {
            return format!("error {err}");
        }
        // SAFETY: cudaGetErrorString returns a NUL-terminated static string.
        unsafe { core::ffi::CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned()
    }

    /// One `cudaMalloc` block sliced into per-buffer, 256-byte aligned sub-buffers.
    struct Arena {
        base: *mut u8,
        used: usize,
        bytes: usize,
    }

    impl Arena {
        fn new(bytes: usize) -> Arena {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { cudaMalloc(&mut ptr, bytes) };
            assert_eq!(rc, 0, "cudaMalloc({bytes})");
            Arena {
                base: ptr.cast::<u8>(),
                used: 0,
                bytes,
            }
        }

        fn push<T: Copy>(&mut self, values: &[T]) -> *mut c_void {
            let len = core::mem::size_of_val(values).max(1);
            let offset = (self.used + 255) / 256 * 256;
            assert!(
                offset + len <= self.bytes,
                "arena overflow: {} + {} > {}",
                offset,
                len,
                self.bytes
            );
            let ptr = unsafe { self.base.add(offset) };
            let rc = unsafe { cudaMemcpy(ptr.cast(), values.as_ptr().cast(), len, H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
            self.used = offset + len;
            ptr.cast()
        }

        fn get<T: Copy>(&self, ptr: *mut c_void, out: &mut [T]) {
            let len = core::mem::size_of_val(out);
            let rc = unsafe { cudaMemcpy(out.as_mut_ptr().cast(), ptr, len, D2H) };
            assert_eq!(rc, 0, "cudaMemcpy D2H");
        }
    }

    impl Drop for Arena {
        fn drop(&mut self) {
            unsafe {
                cudaFree(self.base.cast());
            }
        }
    }

    fn dev(ptr: *mut c_void, dims: &[i64], dtype_code: i32) -> Tensor {
        Tensor::contiguous(ptr, dims, dtype_code)
    }

    fn assert_cuda_path() {
        let stale = unsafe { cudaGetLastError() };
        assert_eq!(
            stale, 0,
            "a previous test left CUDA error {stale} ({}) - fix that test first",
            cuda_error_name(stale)
        );
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { d41f_cuda_w5v_ops_variant_count() },
            2,
            "launcher variant count"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w5v_ops_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    fn first_byte_mismatch(role: &str, got: &[u8], want: &[u8]) -> Option<String> {
        if got.len() != want.len() {
            return Some(format!(
                "{role}: length {} differs from the oracle's {}",
                got.len(),
                want.len()
            ));
        }
        for (offset, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            if g != w {
                return Some(format!(
                    "{role}: byte {offset} differs: cuda 0x{g:02x} oracle 0x{w:02x}"
                ));
            }
        }
        None
    }

    fn image_u16(values: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 2);
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    fn assert_same_bytes(role: &str, got: &[u8], want: &[u8]) {
        if let Some(detail) = first_byte_mismatch(role, got, want) {
            panic!("{detail}");
        }
    }

    /// SwiGLU: [6, 5632] bf16 in, [6, 2816] bf16 out, byte exact against the
    /// oracle. Only the device `expf` can move a byte, and only for a value
    /// inside ~2^-16 of a bf16 midpoint (see the header's caveat).
    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_vision_swiglu() {
        let _guard = one_test_at_a_time();
        assert_cuda_path();
        let n = SWIGLU_N;
        let x = AlignedVec::from_slice(&ramp_bf16(n * SWIGLU_COLS as usize, 21));
        let mut arena = Arena::new(4 << 20);
        let p_x = arena.push(x.as_slice());
        let p_out = arena.push(&vec![0u16; n * SWIGLU_HIDDEN as usize]);
        let t_x = dev(p_x, &[n as i64, SWIGLU_COLS], dtype::BF16);
        let mut t_out = dev(p_out, &[n as i64, SWIGLU_HIDDEN], dtype::BF16);
        let code = unsafe { ffi::swiglu(&t_x, &mut t_out, crate::stream::entry_or_refuse("swiglu")) };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("swiglu/bf16_2816");
        let mut cuda = vec![0u16; n * SWIGLU_HIDDEN as usize];
        arena.get(p_out, &mut cuda);

        let oracle = ref_oracle::swiglu_body(x.as_slice(), n).expect("d41f_vision_swiglu_ref");
        assert_same_bytes("swiglu", &image_u16(&cuda), &image_u16(&oracle));
    }

    /// Rotary: q-shaped [rows, 1024] bf16 in place, cache [window, 64] f32,
    /// offset 3 (so the last two rows come from the end of the window and one row
    /// is past it). Byte exact against the documented 2-D formula: 16 heads per
    /// row, NeoX pairing inside each head, the four-segment cache.
    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_vision_apply_rotary_2d() {
        let _guard = one_test_at_a_time();
        assert_cuda_path();
        let rows = 5usize;
        let window = ROTARY_WINDOW;
        let offset = 3i32;
        let cache = AlignedVec::from_slice(&rotary_cache(window));
        let x = AlignedVec::from_slice(&ramp_bf16(rows * ROTARY_ROW as usize, 13));
        let mut arena = Arena::new(4 << 20);
        let p_cache = arena.push(cache.as_slice());
        let p_x = arena.push(x.as_slice());
        let t_cache = dev(p_cache, &[window as i64, ROTARY_DIM], dtype::F32);
        let mut t_x = dev(p_x, &[rows as i64, ROTARY_ROW], dtype::BF16);
        let code = unsafe {
            ffi::apply_rotary_2d(&t_cache, &mut t_x, offset, 0, crate::stream::entry_or_refuse("apply_rotary_2d"))
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("apply_rotary/interleaved_false");
        let mut cuda = vec![0u16; rows * ROTARY_ROW as usize];
        arena.get(p_x, &mut cuda);

        let oracle = ref_oracle::rotary(cache.as_slice(), x.as_slice(), rows, offset, 0)
            .expect("d41f_vision_apply_rotary_2d_ref");
        assert_same_bytes("apply_rotary_2d", &image_u16(&cuda), &image_u16(&oracle));
    }
}
