//! w4a_sched - safe Rust wrapper for the "sched" operator group.
//!
//! One file per porting task: the FFI declarations and the wrapper that turns a
//! D41F_* status into `Result` live here, so groups never edit the same source.
//!
//! Upstream module: `schedule_mtp_varlen.py`
//! (`compute_seqlens_q_by_confidence_rates_tl(nextn)`), one Python entry that
//! emits two sequential kernels: phase 1 writes the cumulative confidence rates
//! through `remap`, phase 2 turns a global rank count into `seqlens_q`. ABI
//! contract: `csrc/d41f_abi_w4a_sched.h`.
//!
//! The wrapper allocates both outputs and returns them (`cum_rates`,
//! `seqlens_q`); upstream's caller owns those buffers, so this is the only
//! signature difference. `n_prev_seq` is explicit because an empty previous
//! batch (`n_prev_seq == 0`) is legal when every `remap` entry is -1.
//!
//! No CUDA binding in this task: the dispatching symbol is the host reference,
//! alias-pinned in unit tests the same way the other operator groups do it. The
//! takeover markers for the two exported kernels live in `w4a_sched_ops.cpp`.

#![cfg(not(ds41f_shim_stub))]
#![allow(dead_code)]

use core::ffi::c_void;

use ds41f_sys::abi::{dtype, Tensor};

mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_seqlens_q_by_confidence_rates"]
        pub fn d41f_seqlens_q_by_confidence_rates_impl(
            remap: *const Tensor,
            prev_confidence_rates: *const Tensor,
            cum_rates: *mut Tensor,
            seqlens_q: *mut Tensor,
            nextn: i32,
            total_q: i32,
            stream: *mut c_void,
        ) -> i32;

        #[allow(clippy::too_many_arguments)]
        #[link_name = "d41f_seqlens_q_by_confidence_rates_ref"]
        pub fn d41f_seqlens_q_by_confidence_rates_ref(
            remap: *const Tensor,
            prev_confidence_rates: *const Tensor,
            cum_rates: *mut Tensor,
            seqlens_q: *mut Tensor,
            nextn: i32,
            total_q: i32,
            stream: *mut c_void,
        ) -> i32;
    }

    /// Unit tests pin the host oracle; see the identical note in w4a_idx.rs.
    #[cfg(test)]
    pub use d41f_seqlens_q_by_confidence_rates_ref as d41f_seqlens_q_by_confidence_rates;
    #[cfg(not(test))]
    pub use d41f_seqlens_q_by_confidence_rates_impl as d41f_seqlens_q_by_confidence_rates;
}

/// Outputs of [`seqlens_q_by_confidence_rates`], in upstream tensor order.
#[derive(Debug, Clone, PartialEq)]
pub struct SeqlensQOutput {
    /// `num_seqs * nextn` cumulative rates, row-major, one row per sequence.
    /// A fresh sequence (`remap == -1`) contributes `nextn` zeros.
    pub cum_rates: Vec<f32>,
    /// One query length per sequence, at least 1.
    pub seqlens_q: Vec<i32>,
}

/// Runs both `compute_seqlens_q_by_confidence_rates_tl(nextn)` phases in order.
///
/// Phase 1 accumulates `prev_confidence_rates[remap[seq], :]` into
/// `cum_rates[seq, :]` (a fresh sequence gets zeros). Phase 2 ranks all
/// `num_seqs * nextn` positions by rate, higher first and ties to the lower flat
/// index (`seq * nextn + pos`), funds the first `total_q - num_seqs` ranks with
/// one extra position each, and returns `1 + funded_positions` per sequence.
///
/// `remap` holds -1 or a row of `prev_confidence_rates`; every entry is
/// validated by the C++ side before anything is written. `nextn` must be at
/// least 1. `total_q` may be smaller than `num_seqs` (nothing is funded then)
/// and is never range-checked, matching the int32 device arithmetic.
pub fn seqlens_q_by_confidence_rates(
    remap: &[i32],
    prev_confidence_rates: &[f32],
    n_prev_seq: usize,
    nextn: i32,
    total_q: i32,
) -> Result<SeqlensQOutput, String> {
    if nextn < 1 {
        return Err(format!("nextn must be >= 1, got {nextn}"));
    }
    let num_seqs = remap.len();
    if num_seqs == 0 {
        return Err("remap must hold at least one sequence".to_string());
    }
    if num_seqs > i32::MAX as usize {
        return Err("num_seqs does not fit in i32".to_string());
    }
    let nextn_usize = nextn as usize;
    let expected_prev = n_prev_seq
        .checked_mul(nextn_usize)
        .ok_or_else(|| "n_prev_seq * nextn overflows usize".to_string())?;
    if prev_confidence_rates.len() != expected_prev {
        return Err(format!(
            "prev_confidence_rates must hold n_prev_seq * nextn = {expected_prev} values, got {}",
            prev_confidence_rates.len()
        ));
    }
    let cum_len = num_seqs
        .checked_mul(nextn_usize)
        .ok_or_else(|| "num_seqs * nextn overflows usize".to_string())?;
    let mut cum_rates = vec![0f32; cum_len];
    let mut seqlens_q = vec![0i32; num_seqs];
    let t_remap = Tensor::contiguous_1d(remap.as_ptr() as *mut c_void, num_seqs as i64, dtype::I32);
    let t_prev = Tensor::contiguous_2d(
        prev_confidence_rates.as_ptr() as *mut c_void,
        n_prev_seq as i64,
        nextn as i64,
        dtype::F32,
    );
    let mut t_cum =
        Tensor::contiguous_2d(cum_rates.as_mut_ptr().cast(), num_seqs as i64, nextn as i64, dtype::F32);
    let mut t_seq =
        Tensor::contiguous_1d(seqlens_q.as_mut_ptr().cast(), num_seqs as i64, dtype::I32);
    // SAFETY: every descriptor points at a live Rust buffer for the whole call;
    // the shim only reads remap/prev_confidence_rates and writes cum_rates and
    // seqlens_q, whose lengths were checked above.
    let code = unsafe {
        ffi::d41f_seqlens_q_by_confidence_rates(
            &t_remap,
            &t_prev,
            &mut t_cum,
            &mut t_seq,
            nextn,
            total_q,
            crate::stream::entry_or_refuse("d41f_seqlens_q_by_confidence_rates"),
        )
    };
    crate::status_result(code)?;
    Ok(SeqlensQOutput { cum_rates, seqlens_q })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::last_error;
    use ds41f_sys::abi::status;

    fn raw_1d(data: *mut c_void, len: i64, row_stride: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data,
            shape: [len, 0, 0, 0],
            stride: [row_stride, 0, 0, 0],
            ndim: 1,
            dtype: dtype_code,
        }
    }

    fn raw_2d(
        data: *mut c_void,
        rows: i64,
        cols: i64,
        row_stride: i64,
        dtype_code: i32,
    ) -> Tensor {
        Tensor {
            data,
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype: dtype_code,
        }
    }

    /// Cumulative product per row, computed with f32 arithmetic exactly like
    /// the phase-1 kernel, so the expectations cannot drift on rounding.
    fn cumprod_rows(rates: &[f32], rows: usize, nextn: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows * nextn);
        for row in 0..rows {
            let mut acc = 1.0f32;
            for pos in 0..nextn {
                acc *= rates[row * nextn + pos];
                out.push(acc);
            }
        }
        out
    }

    /// A full call fixture: buffers start at sentinel values, so a test can
    /// also prove that a rejected call wrote nothing.
    struct Fixture {
        remap: Vec<i32>,
        prev: Vec<f32>,
        n_prev_seq: i64,
        nextn: i32,
        cum_rates: Vec<f32>,
        seqlens_q: Vec<i32>,
    }

    impl Fixture {
        fn new(remap: Vec<i32>, prev: Vec<f32>, n_prev_seq: i64, nextn: i32) -> Self {
            let num_seqs = remap.len();
            Self {
                remap,
                prev,
                n_prev_seq,
                nextn,
                cum_rates: vec![777.0; num_seqs * nextn.max(0) as usize],
                seqlens_q: vec![777; num_seqs],
            }
        }

        fn call(&mut self, total_q: i32) -> i32 {
            let num_seqs = self.remap.len();
            let nextn = self.nextn;
            let n_prev_seq = self.n_prev_seq;
            let t_remap = raw_1d(self.remap.as_mut_ptr().cast(), num_seqs as i64, 1, dtype::I32);
            let t_prev = raw_2d(
                self.prev.as_mut_ptr().cast(),
                n_prev_seq,
                nextn as i64,
                nextn as i64,
                dtype::F32,
            );
            let mut t_cum = raw_2d(
                self.cum_rates.as_mut_ptr().cast(),
                num_seqs as i64,
                nextn as i64,
                nextn as i64,
                dtype::F32,
            );
            let mut t_seq =
                raw_1d(self.seqlens_q.as_mut_ptr().cast(), num_seqs as i64, 1, dtype::I32);
            // SAFETY: all four descriptors point at fixture fields that outlive
            // the call; the C++ side reads two and writes two.
            unsafe {
                ffi::d41f_seqlens_q_by_confidence_rates(
                    &t_remap,
                    &t_prev,
                    &mut t_cum,
                    &mut t_seq,
                    nextn,
                    total_q,
                    core::ptr::null_mut(),
                )
            }
        }

        fn expect_ok(&mut self, total_q: i32) {
            let code = self.call(total_q);
            assert_eq!(code, status::OK, "unexpected error: {}", last_error());
        }
    }

    #[test]
    fn full_positive_case_covers_both_phases() {
        // remap: seq 0 and seq 3 reuse previous row 0, seq 1 reuses row 1,
        // seq 2 is fresh. nextn = 2.
        let mut fixture = Fixture::new(vec![0, 1, -1, 0], vec![0.5, 0.5, 0.9, 0.8], 2, 2);
        fixture.expect_ok(8); // extra_budget = 8 - 4 = 4

        let mut expected = Vec::new();
        expected.extend(cumprod_rows(&[0.5, 0.5], 1, 2)); // seq 0
        expected.extend(cumprod_rows(&[0.9, 0.8], 1, 2)); // seq 1
        expected.extend([0.0, 0.0]); // seq 2, fresh
        expected.extend(cumprod_rows(&[0.5, 0.5], 1, 2)); // seq 3
        assert_eq!(fixture.cum_rates, expected);

        // Rates are [0.5, 0.25, 0.9, 0.72, 0, 0, 0.5, 0.25]; ranks are
        // 2, 4, 0, 1, 6, 7, 3, 5. Budget 4 funds ranks 0..=3, i.e. seq 0 pos 0,
        // seq 1 both positions and seq 3 pos 0.
        assert_eq!(fixture.seqlens_q, vec![2, 3, 1, 2]);

        // The same fixture at the top of the range: budget 8 funds every rank.
        fixture.expect_ok(12);
        assert_eq!(fixture.seqlens_q, vec![3, 3, 3, 3]);

        // And at the bottom: budget 0 funds nothing, so every sequence keeps
        // exactly the one mandatory position.
        fixture.expect_ok(4);
        assert_eq!(fixture.seqlens_q, vec![1, 1, 1, 1]);
    }

    #[test]
    fn tie_between_sequences_goes_to_the_lower_flat_index() {
        // seq 0 and seq 1 hold the same cumulative rate 0.5; seq 2 holds 0.9.
        let mut fixture = Fixture::new(vec![0, 0, 1], vec![0.5, 0.9], 2, 1);
        fixture.expect_ok(5); // extra_budget = 5 - 3 = 2
        // Rank order: 0.9 (flat 2), then the 0.5 of seq 0 (flat 0), then the
        // identical 0.5 of seq 1 (flat 1). The last funded rank is flat 0, so
        // seq 0 gets the extra position. A "higher flat index wins" tie-break
        // would fund seq 1 instead and produce [1, 2, 2].
        assert_eq!(fixture.seqlens_q, vec![2, 1, 2]);
    }

    #[test]
    fn tie_across_steps_uses_flat_index_order() {
        // nextn = 2 and both sequences reuse a row whose cumulative rate is
        // 0.5 at both positions, so all four candidates are exactly 0.5.
        let mut fixture = Fixture::new(vec![0, 0], vec![0.5, 1.0], 1, 2);
        fixture.expect_ok(3); // extra_budget = 3 - 2 = 1
        // Flat order is (0,0) (0,1) (1,0) (1,1); budget 1 funds only (0,0).
        // A reversed tie-break would fund (1,1) and yield [1, 2].
        assert_eq!(fixture.seqlens_q, vec![2, 1]);
    }

    #[test]
    fn extra_budget_is_total_q_minus_num_seqs() {
        // Rates are 0.9, 0.72, 0.7, 0.42, so the four positions rank 0..3 in
        // flat order.
        let mut fixture = Fixture::new(vec![0, 1], vec![0.9, 0.8, 0.7, 0.6], 2, 2);
        fixture.expect_ok(4); // extra_budget = 4 - 2 = 2 -> both slots to seq 0
        assert_eq!(fixture.seqlens_q, vec![3, 1]);
        // Using total_q itself as the budget (4) would fund all four ranks and
        // produce [3, 3], which is exactly what this assertion rules out.
        fixture.expect_ok(6); // extra_budget = 4 -> every rank funded
        assert_eq!(fixture.seqlens_q, vec![3, 3]);
        fixture.expect_ok(2); // extra_budget = 0
        assert_eq!(fixture.seqlens_q, vec![1, 1]);
    }

    #[test]
    fn fresh_sequences_get_zero_rates() {
        // nextn = 3 over a row whose cumulative product is 0.5, 0.25, 0.125.
        let mut fixture = Fixture::new(vec![-1, 0], vec![0.5, 0.5, 0.5], 1, 3);
        fixture.expect_ok(2); // extra_budget = 0
        assert_eq!(fixture.cum_rates, vec![0.0, 0.0, 0.0, 0.5, 0.25, 0.125]);
        assert_eq!(fixture.seqlens_q, vec![1, 1]);

        // extra_budget = 3 equals the number of strictly positive positions:
        // the three zeros tie among themselves and all rank behind them.
        fixture.expect_ok(5);
        assert_eq!(fixture.seqlens_q, vec![1, 4]);
    }

    #[test]
    fn nextn_one_through_three_are_supported() {
        let rates = [[0.5f32, 0.6, 0.7], [1.0, 0.5, 0.25]];
        for nextn in 1..=3i32 {
            let width = nextn as usize;
            let mut prev = rates[0][..width].to_vec();
            prev.extend_from_slice(&rates[1][..width]);
            let mut fixture = Fixture::new(vec![0, 1], prev, 2, nextn);
            let mut expected = Vec::new();
            expected.extend(cumprod_rows(&rates[0][..width], 1, width));
            expected.extend(cumprod_rows(&rates[1][..width], 1, width));
            // num_seqs + num_seqs * nextn funds every position.
            fixture.expect_ok(2 + 2 * nextn);
            assert_eq!(fixture.cum_rates, expected, "nextn {nextn}");
            assert_eq!(fixture.seqlens_q, vec![1 + nextn, 1 + nextn], "nextn {nextn}");
        }
    }

    #[test]
    fn wrapper_returns_both_outputs() {
        let out =
            seqlens_q_by_confidence_rates(&[0, 1, -1], &[0.5, 0.5, 0.9, 0.8], 2, 2, 6)
                .expect("valid call");
        let mut expected = Vec::new();
        expected.extend(cumprod_rows(&[0.5, 0.5], 1, 2));
        expected.extend(cumprod_rows(&[0.9, 0.8], 1, 2));
        expected.extend([0.0, 0.0]);
        assert_eq!(out.cum_rates, expected);
        // extra_budget = 6 - 3 = 3: ranks 0.9, 0.72, 0.5 win.
        assert_eq!(out.seqlens_q, vec![2, 3, 1]);
    }

    #[test]
    fn out_of_range_remap_is_rejected_before_any_write() {
        for bad in [1i32, 2, -2, i32::MIN] {
            let mut fixture = Fixture::new(vec![0, bad], vec![0.5, 0.5], 1, 2);
            let code = fixture.call(4);
            assert_eq!(code, status::ERR_INVALID, "remap {bad}: {}", last_error());
            assert_eq!(
                fixture.cum_rates,
                vec![777.0; 4],
                "a rejected call wrote cum_rates (remap {bad})"
            );
            assert_eq!(
                fixture.seqlens_q,
                vec![777; 2],
                "a rejected call wrote seqlens_q (remap {bad})"
            );
        }
    }

    #[test]
    fn non_positive_nextn_is_rejected() {
        for nextn in [0i32, -1] {
            let mut fixture = Fixture::new(vec![0], Vec::new(), 1, nextn);
            let code = fixture.call(1);
            assert_eq!(code, status::ERR_INVALID, "nextn {nextn}: {}", last_error());
            assert!(
                last_error().contains("nextn"),
                "unexpected error: {}",
                last_error()
            );
        }
    }

    #[test]
    fn wrong_dtypes_are_rejected() {
        // remap must be i32: hand it an f32 descriptor.
        let mut remap = [0f32];
        let mut prev = [0.5f32];
        let mut cum = [0f32];
        let mut seqlens = [0i32];
        let t_remap = raw_1d(remap.as_mut_ptr().cast(), 1, 1, dtype::F32);
        let t_prev = raw_2d(prev.as_mut_ptr().cast(), 1, 1, 1, dtype::F32);
        let mut t_cum = raw_2d(cum.as_mut_ptr().cast(), 1, 1, 1, dtype::F32);
        let mut t_seq = raw_1d(seqlens.as_mut_ptr().cast(), 1, 1, dtype::I32);
        // SAFETY: descriptors point at live buffers; the call rejects on dtype.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                1,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(last_error().contains("i32"), "unexpected error: {}", last_error());

        // cum_rates must be f32: hand it an i32 descriptor. The remap and
        // seqlens descriptors are retyped so only the cum dtype is wrong.
        let mut remap_i32 = [0i32];
        let mut cum_i32 = [0i32];
        let t_remap = raw_1d(remap_i32.as_mut_ptr().cast(), 1, 1, dtype::I32);
        let mut t_cum = raw_2d(cum_i32.as_mut_ptr().cast(), 1, 1, 1, dtype::I32);
        // SAFETY: descriptors point at live buffers; the call rejects on dtype.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                1,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_UNSUPPORTED);
        assert!(last_error().contains("f32"), "unexpected error: {}", last_error());
    }

    #[test]
    fn shape_mismatches_are_rejected() {
        let mut remap = [0i32, 0];
        let mut prev = [0.5f32, 0.5];
        let mut cum = [0f32; 4];
        let mut seqlens = [0i32; 2];
        // nextn = 2 but prev has one column.
        let t_remap = raw_1d(remap.as_mut_ptr().cast(), 2, 1, dtype::I32);
        let t_prev = raw_2d(prev.as_mut_ptr().cast(), 1, 1, 1, dtype::F32);
        let mut t_cum = raw_2d(cum.as_mut_ptr().cast(), 2, 2, 2, dtype::F32);
        let mut t_seq = raw_1d(seqlens.as_mut_ptr().cast(), 2, 1, dtype::I32);
        // SAFETY: descriptors point at live buffers; the call rejects on shape.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                2,
                2,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(
            last_error().contains("prev_confidence_rates"),
            "unexpected error: {}",
            last_error()
        );

        // cum_rates has one column while nextn is 2.
        let t_prev = raw_2d(prev.as_mut_ptr().cast(), 1, 2, 2, dtype::F32);
        let mut t_cum = raw_2d(cum.as_mut_ptr().cast(), 2, 1, 1, dtype::F32);
        // SAFETY: descriptors point at live buffers; the call rejects on shape.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                2,
                2,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(last_error().contains("cum_rates"), "unexpected error: {}", last_error());

        // seqlens_q has one row while remap has two.
        let mut t_cum = raw_2d(cum.as_mut_ptr().cast(), 2, 2, 2, dtype::F32);
        let mut t_seq = raw_1d(seqlens.as_mut_ptr().cast(), 1, 1, dtype::I32);
        // SAFETY: descriptors point at live buffers; the call rejects on shape.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                2,
                2,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(last_error().contains("seqlens_q"), "unexpected error: {}", last_error());
    }

    #[test]
    fn padded_strides_are_rejected() {
        // Row pads are refused for both 2-D tensors: the emitted kernels index
        // flat with nextn baked in, so a pad would be a silent device misread.
        let mut remap = [0i32];
        let mut prev = [0.5f32, 9.0]; // row stride 2 for one column
        let mut cum = [0f32; 4];
        let mut seqlens = [0i32];
        let t_remap = raw_1d(remap.as_mut_ptr().cast(), 1, 1, dtype::I32);
        let t_prev = raw_2d(prev.as_mut_ptr().cast(), 1, 1, 2, dtype::F32);
        let mut t_cum = raw_2d(cum.as_mut_ptr().cast(), 1, 1, 1, dtype::F32);
        let mut t_seq = raw_1d(seqlens.as_mut_ptr().cast(), 1, 1, dtype::I32);
        // SAFETY: descriptors point at live buffers; the call rejects on stride.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                1,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(last_error().contains("contiguous"), "unexpected error: {}", last_error());

        let t_prev = raw_2d(prev.as_mut_ptr().cast(), 1, 1, 1, dtype::F32);
        let mut t_cum = raw_2d(cum.as_mut_ptr().cast(), 1, 1, 2, dtype::F32);
        // SAFETY: descriptors point at live buffers; the call rejects on stride.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                1,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(last_error().contains("contiguous"), "unexpected error: {}", last_error());

        // A strided remap is rejected too.
        let t_remap = raw_1d(remap.as_mut_ptr().cast(), 1, 2, dtype::I32);
        let mut t_cum = raw_2d(cum.as_mut_ptr().cast(), 1, 1, 1, dtype::F32);
        // SAFETY: descriptors point at live buffers; the call rejects on stride.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                1,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_SHAPE);
        assert!(last_error().contains("stride"), "unexpected error: {}", last_error());
    }

    #[test]
    fn null_descriptors_and_data_are_rejected() {
        let mut remap = [0i32];
        let mut prev = [0.5f32];
        let mut cum = [0f32];
        let mut seqlens = [0i32];
        let t_remap = raw_1d(remap.as_mut_ptr().cast(), 1, 1, dtype::I32);
        let t_prev = raw_2d(prev.as_mut_ptr().cast(), 1, 1, 1, dtype::F32);
        let mut t_cum = raw_2d(cum.as_mut_ptr().cast(), 1, 1, 1, dtype::F32);
        let mut t_seq = raw_1d(seqlens.as_mut_ptr().cast(), 1, 1, dtype::I32);
        // SAFETY: the only null is the descriptor argument, rejected before use.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates(
                core::ptr::null(),
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                1,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_INVALID);
        assert!(last_error().contains("null"), "unexpected error: {}", last_error());

        // A present descriptor with null data is rejected as well.
        let t_remap = raw_1d(core::ptr::null_mut(), 1, 1, dtype::I32);
        // SAFETY: descriptors are well formed except for the null data pointer.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                1,
                1,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_INVALID);
        assert!(last_error().contains("data"), "unexpected error: {}", last_error());
    }

    #[test]
    fn flat_index_overflow_is_rejected() {
        // A shape-only descriptor: num_seqs * nextn exceeds int32, so the entry
        // must reject before dereferencing the dangling pointers.
        let dangling = core::ptr::NonNull::<i32>::dangling().as_ptr();
        let t_remap = raw_1d(dangling.cast(), 1 << 30, 1, dtype::I32);
        let t_prev = raw_2d(dangling.cast(), 1, 4, 4, dtype::F32);
        let mut t_cum = raw_2d(dangling.cast(), 1 << 30, 4, 4, dtype::F32);
        let mut t_seq = raw_1d(dangling.cast(), 1 << 30, 1, dtype::I32);
        // SAFETY: rejected on the scalar/overflow check before any element read.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                4,
                4,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(code, status::ERR_INVALID);
        assert!(last_error().contains("int32"), "unexpected error: {}", last_error());
    }

    #[test]
    fn empty_previous_batch_is_legal_only_without_hits() {
        // n_prev_seq == 0 and every remap entry -1: the documented empty batch.
        let mut fixture = Fixture::new(vec![-1, -1], Vec::new(), 0, 2);
        fixture.expect_ok(2); // extra_budget = 0
        assert_eq!(fixture.cum_rates, vec![0.0; 4]);
        assert_eq!(fixture.seqlens_q, vec![1, 1]);

        // The same empty batch with one hit is out of contract.
        let mut fixture = Fixture::new(vec![-1, 0], Vec::new(), 0, 2);
        let code = fixture.call(2);
        assert_eq!(code, status::ERR_INVALID);
        assert_eq!(fixture.cum_rates, vec![777.0; 4], "a rejected call must not write");
    }

    #[test]
    fn wrapper_rejects_inconsistent_lengths() {
        let err = seqlens_q_by_confidence_rates(&[], &[], 0, 1, 0).expect_err("empty remap");
        assert!(err.contains("remap"), "unexpected error: {err}");

        let err = seqlens_q_by_confidence_rates(&[0], &[0.5, 0.5], 1, 1, 1)
            .expect_err("prev length mismatch");
        assert!(err.contains("prev_confidence_rates"), "unexpected error: {err}");

        let err =
            seqlens_q_by_confidence_rates(&[0], &[], 0, 3, 1).expect_err("nextn and prev disagree");
        assert!(err.contains("prev_confidence_rates"), "unexpected error: {err}");

        let err = seqlens_q_by_confidence_rates(&[0], &[], 0, 0, 1).expect_err("nextn 0");
        assert!(err.contains("nextn"), "unexpected error: {err}");
    }
}

/// Guard for the comparison the CUDA parity tests rely on: a mutated copy is
/// never equal, so a byte-exact assertion cannot pass by accident. Runs in the
/// sandbox (no CUDA, no `#[ignore]`).
#[cfg(test)]
mod parity_guard {
    #[test]
    fn parity_helper_detects_a_mutated_buffer() {
        let oracle: Vec<u32> = (0..32u32).map(|i| i.wrapping_mul(2654435761)).collect();
        let mut cuda = oracle.clone();
        assert_eq!(oracle, cuda, "identical buffers must compare equal");
        cuda[5] ^= 0x8000_0000;
        assert_ne!(oracle, cuda, "a mutated buffer must be detected");
    }
}

/// CUDA vs host-oracle parity for the two bound `nextn` variants of
/// `d41f_seqlens_q_by_confidence_rates` (both phases run inside one entry).
///
/// Compiled only in a `DS41F_WITH_CUDA_OPS=1` test build, so the sandbox
/// reports zero of these tests even under `--ignored`. On a GPU host run:
/// `cargo test -p ds41f-shim -- --ignored cuda_parity`.
///
/// Every test asserts `d41f_cuda_ops_active() == 1` first (that value can only
/// come from an nvcc-compiled launcher), then the group's variant count, then
/// after the dispatch the variant name recorded by the launcher, so a
/// host-reference fallback cannot masquerade as a CUDA run. Inputs and outputs
/// live in `cudaMalloc` memory; the oracle side is the always-linked `_ref`
/// alias, run on host copies of the same inputs.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::status;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_w4a_yoco_sched_variant_count() -> i32;
        fn d41f_cuda_w4a_yoco_sched_last_variant() -> *const core::ffi::c_char;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;

    struct Dev {
        ptr: *mut c_void,
        bytes: usize,
    }

    impl Dev {
        fn new(bytes: usize) -> Dev {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { cudaMalloc(&mut ptr, bytes.max(1)) };
            assert_eq!(rc, 0, "cudaMalloc({bytes})");
            Dev { ptr, bytes }
        }

        fn put<T: Copy>(&self, values: &[T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "put size");
            let rc = unsafe { cudaMemcpy(self.ptr, values.as_ptr().cast(), self.bytes, H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
        }

        fn get<T: Copy>(&self, values: &mut [T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "get size");
            let rc = unsafe { cudaMemcpy(values.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) };
            assert_eq!(rc, 0, "cudaMemcpy D2H");
        }
    }

    impl Drop for Dev {
        fn drop(&mut self) {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }

    fn t1(ptr: *mut c_void, len: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype: dtype_code,
        }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, dtype_code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [cols, 1, 0, 0],
            ndim: 2,
            dtype: dtype_code,
        }
    }

    fn assert_cuda_path() {
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { d41f_cuda_w4a_yoco_sched_variant_count() },
            5,
            "launcher variant count"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w4a_yoco_sched_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    /// Runs one (remap, prev) fixture through both engines and compares the two
    /// outputs byte for byte.
    fn compare(nextn: i32, remap: &[i32], prev: &[f32], total_q: i32, expected_variant: &str) {
        let num_seqs = remap.len();
        let n_prev = prev.len() / nextn as usize;
        let mut cuda_cum = vec![0x7FC0_0000u32; num_seqs * nextn as usize]; // f32 NaN sentinels
        let mut cuda_seq = vec![0x5A5A_5A5Ai32; num_seqs];
        let mut ref_cum = cuda_cum.clone();
        let mut ref_seq = cuda_seq.clone();

        let d_remap = Dev::new(core::mem::size_of_val(remap));
        d_remap.put(remap);
        let d_prev = Dev::new(core::mem::size_of_val(prev));
        d_prev.put(prev);
        let d_cum = Dev::new(core::mem::size_of_val(&cuda_cum[..]));
        d_cum.put(&cuda_cum);
        let d_seq = Dev::new(core::mem::size_of_val(&cuda_seq[..]));
        d_seq.put(&cuda_seq);

        let t_remap = t1(d_remap.ptr, num_seqs as i64, dtype::I32);
        let t_prev = t2(d_prev.ptr, n_prev as i64, nextn as i64, dtype::F32);
        let mut t_cum = t2(d_cum.ptr, num_seqs as i64, nextn as i64, dtype::F32);
        let mut t_seq = t1(d_seq.ptr, num_seqs as i64, dtype::I32);
        // The *_impl symbol, NOT the test-mode alias: `ffi::d41f_seqlens_q_by_confidence_rates`
        // resolves to the host oracle in `cfg(test)` builds (see the `pub use` at the
        // top of this file), and handing that oracle `cudaMalloc` pointers is a host
        // SIGSEGV with zero device errors - the crash this test caused in the first
        // sanitizer run. `parity_test_binds_the_real_entry_not_the_test_alias` below
        // keeps this file from regressing to the alias.
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates_impl(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                nextn,
                total_q,
                crate::stream::entry_or_refuse("d41f_seqlens_q_by_confidence_rates_impl"),
            )
        };
        assert_eq!(code, status::OK, "nextn {nextn}: {}", crate::last_error());
        assert_variant(expected_variant);
        d_cum.get(&mut cuda_cum);
        d_seq.get(&mut cuda_seq);

        let t_remap = t1(remap.as_ptr() as *mut c_void, num_seqs as i64, dtype::I32);
        let t_prev = t2(prev.as_ptr() as *mut c_void, n_prev as i64, nextn as i64, dtype::F32);
        let mut t_cum = t2(ref_cum.as_mut_ptr().cast(), num_seqs as i64, nextn as i64, dtype::F32);
        let mut t_seq = t1(ref_seq.as_mut_ptr().cast(), num_seqs as i64, dtype::I32);
        let code = unsafe {
            ffi::d41f_seqlens_q_by_confidence_rates_ref(
                &t_remap,
                &t_prev,
                &mut t_cum,
                &mut t_seq,
                nextn,
                total_q,
                crate::stream::entry_or_refuse("d41f_seqlens_q_by_confidence_rates_ref"),
            )
        };
        assert_eq!(code, status::OK, "ref nextn {nextn}: {}", crate::last_error());
        assert_eq!(cuda_cum, ref_cum, "nextn {nextn}: cum_rates mismatch");
        assert_eq!(cuda_seq, ref_seq, "nextn {nextn}: seqlens_q mismatch");
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_seqlens_nextn1() {
        assert_cuda_path();
        // remap [0,1] over a two-row previous batch, nextn 1: extra_budget =
        // total_q - num_seqs = 2, so both positions are funded.
        compare(
            1,
            &[0, 1],
            &[0.5, 0.9],
            4,
            "compute_seqlens_q_by_confidence_rates_tl/nextn1",
        );
        // A fresh sequence (-1) gets a zero rate and therefore the lowest rank.
        compare(
            1,
            &[-1, 0],
            &[0.5],
            3,
            "compute_seqlens_q_by_confidence_rates_tl/nextn1",
        );
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_seqlens_nextn3() {
        assert_cuda_path();
        // nextn 3, three sequences, one fresh: the staircase 0.5/0.6/0.7 versus
        // 1.0/0.5/0.25 ranks every position of both rows.
        compare(
            3,
            &[0, -1, 1],
            &[0.5, 0.6, 0.7, 1.0, 0.5, 0.25],
            6,
            "compute_seqlens_q_by_confidence_rates_tl/nextn3",
        );
        // total_q below num_seqs makes extra_budget negative: no position is
        // funded and every sequence keeps its single mandatory q slot.
        compare(
            3,
            &[0, 1],
            &[0.5, 0.6, 0.7, 1.0, 0.5, 0.25],
            1,
            "compute_seqlens_q_by_confidence_rates_tl/nextn3",
        );
    }
}

/// Non-GPU gates for this group's launcher. Both run in the sandbox (no CUDA, no
/// `#[ignore]`).
///
/// `launcher_geometry_matches_the_exported_host_stack` is the requirement that a
/// silently wrong launch geometry cannot ship: the launcher's table (in
/// `csrc/cuda/w4a_yoco_sched_cuda.cu`) must match the raw launch stack of the
/// exported `host.c`, slot by slot. The manifest's derived `dyn_smem` / `smem` /
/// parsed `grid` fields are NOT trusted - the exporter under-reports them, and
/// phase 2's parsed grid is documented "low".
///
/// `parity_test_binds_the_real_entry_not_the_test_alias` keeps the crash that the
/// first whole-suite sanitizer run found from coming back: in `cfg(test)` the
/// name `ffi::d41f_seqlens_q_by_confidence_rates` is the HOST ORACLE (see the
/// `pub use` at the top of this file), so a parity test that calls it passes
/// `cudaMalloc` pointers to host code and dies with SIGSEGV while the device
/// sanitizer reports zero errors.
#[cfg(test)]
mod launcher_geometry {
    use std::collections::BTreeMap;
    use std::path::Path;

    const LAUNCHER: &str = include_str!("../csrc/cuda/w4a_yoco_sched_cuda.cu");

    struct Row {
        id: String,
        threads: i64,
        smem: i64,
        grid: String,
        host: String,
    }

    /// The four `D41F_W4A_SCHED_LAUNCH(...)` rows of the launcher's table, with
    /// the macro's line continuations joined first.
    fn table() -> Vec<Row> {
        let joined = LAUNCHER.replace("\\\n", " ");
        let start = joined
            .find("D41F_W4A_SCHED_LAUNCH_TABLE(X)")
            .expect("the launcher must define D41F_W4A_SCHED_LAUNCH_TABLE(X)");
        let block = &joined[start..];
        let ids = ["nextn1_phase1", "nextn1_phase2", "nextn3_phase1", "nextn3_phase2"];
        let mut rows = Vec::new();
        for id in ids {
            let needle = format!("X({id},");
            let at = block
                .find(&needle)
                .unwrap_or_else(|| panic!("the launch table has no {id} row"));
            let body_start = at + 2; // skip "X("
            let body_end = body_start + block[body_start..].find(')').expect("row close");
            let body = &block[body_start..body_end];
            let fields: Vec<&str> = body.split(',').map(str::trim).collect();
            assert_eq!(fields.len(), 6, "{id}: {} fields, expected 6", fields.len());
            rows.push(Row {
                id: fields[0].to_string(),
                threads: fields[1].parse().unwrap_or_else(|_| panic!("{id}: threads")),
                smem: fields[2].parse().unwrap_or_else(|_| panic!("{id}: smem")),
                grid: fields[3].to_string(),
                host: fields[5].trim_matches('"').to_string(),
            });
        }
        rows
    }

    /// One launch stack of a `host.c`: the pushed scalar slots, both as raw source
    /// text (variable pushes such as the grid) and as numeric literals.
    struct Stack {
        rhs: BTreeMap<i64, String>,
        literals: BTreeMap<i64, i64>,
    }

    fn host_stack(path: &Path, kernel: usize) -> Stack {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        // The pushes of one launch precede its `if (<symbol>_packed == NULL) {`.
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
        let (_, segment) = segments[kernel];

        let mut rhs = BTreeMap::new();
        let mut literals = BTreeMap::new();
        let mut rest = segment;
        while let Some(offset) = rest.find(")[") {
            let after = &rest[offset + 2..];
            let close = after.find(']').expect("slot index");
            let index: i64 = after[..close].parse().expect("slot index digits");
            let tail = &after[close..];
            // Scalar pushes carry the geometry; pointer pushes carry the tensors.
            if let Some(value_at) = tail.find(".v_int64) = ") {
                if value_at < 40 {
                    let value = &tail[value_at + ".v_int64) = ".len()..];
                    let value = &value[..value.find(';').expect("statement end")];
                    rhs.insert(index, value.trim().to_string());
                    let digits: String = value
                        .trim_start_matches('(')
                        .trim_start_matches('(')
                        .trim_start_matches("int64_t)")
                        .chars()
                        .take_while(|c| c.is_ascii_digit() || *c == '-')
                        .collect();
                    if let Ok(number) = digits.parse::<i64>() {
                        literals.insert(index, number);
                    }
                }
            }
            rest = &after[close..];
        }
        assert!(
            !rhs.is_empty(),
            "{}: no scalar stack slots parsed",
            path.display()
        );
        Stack { rhs, literals }
    }

    /// Parameter count of the k-th kernel of a variant, from its manifest. Only
    /// the derived `dyn_smem` / `smem` / `grid` fields are untrusted, not the
    /// emitted `params_cu_order`.
    fn param_count(variant_dir: &Path, kernel: usize) -> i64 {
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
        let root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../vendor/TileLang/kernels");
        let rows = table();
        assert_eq!(rows.len(), 4, "the table must cover both phases of nextn1 and nextn3");
        for row in &rows {
            let host_path = root.join(&row.host);
            let variant_dir = host_path.parent().expect("host.c has a parent");
            let kernel = if row.id.ends_with("phase1") { 0 } else { 1 };
            let n = param_count(variant_dir, kernel);
            let stack = host_stack(&host_path, kernel);

            // Slot layout of the export: [args (n)..., grid.x, block.x, block.y,
            // block.z, dynamic smem, trailing zero].
            let grid = stack
                .rhs
                .get(&n)
                .unwrap_or_else(|| panic!("{}: no grid.x slot at {n}", row.id));
            let token = row.grid.to_ascii_lowercase().replace("grid_", "");
            assert!(
                grid.contains(&token),
                "{}: host.c pushes the grid slot as `{grid}`, the table says {}",
                row.id,
                row.grid
            );
            assert_eq!(
                stack.literals.get(&(n + 1)).copied(),
                Some(row.threads),
                "{}: block.x differs from the host stack",
                row.id
            );
            assert_eq!(stack.literals.get(&(n + 2)).copied(), Some(1), "{}: block.y", row.id);
            assert_eq!(stack.literals.get(&(n + 3)).copied(), Some(1), "{}: block.z", row.id);
            assert_eq!(
                stack.literals.get(&(n + 4)).copied(),
                Some(row.smem),
                "{}: dynamic smem differs from the host stack",
                row.id
            );
        }
        // Phase 2 owns the 128-lane AllReduce workspace; phase 1 has none.
        for row in &rows {
            let expected = if row.id.ends_with("phase2") { 512 } else { 0 };
            assert_eq!(
                row.smem, expected,
                "{} must launch with {expected} bytes of dynamic shared memory",
                row.id
            );
        }
    }

    #[test]
    fn parity_test_binds_the_real_entry_not_the_test_alias() {
        let source = include_str!("w4a_sched.rs");
        // Only the parity module itself: this gate's own source (and its pattern
        // literals) must not be part of the haystack.
        let start = source
            .find("mod cuda_parity")
            .expect("the file must keep its cuda_parity module");
        let end = source.find("mod launcher_geometry").unwrap_or(source.len());
        let parity = &source[start..end];
        // Built at compile time so this file's own text never carries the pattern.
        let alias = concat!("d41f_seqlens_q_by_confidence_rates", "(");
        assert!(
            parity.contains("d41f_seqlens_q_by_confidence_rates_impl("),
            "the CUDA parity test must call the *_impl symbol"
        );
        assert!(
            parity.contains("d41f_seqlens_q_by_confidence_rates_ref("),
            "the CUDA parity test must compare against the *_ref oracle"
        );
        assert!(
            !parity.contains(alias),
            "the CUDA parity test must not call the test-mode alias: in cfg(test) it is the \
             host oracle, which dereferences cudaMalloc pointers on the host and segfaults"
        );
    }
}
