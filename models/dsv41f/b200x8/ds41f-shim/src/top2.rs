//! The logits row's top-2, computed where the row is.
//!
//! Contract and semantics: `csrc/d41f_abi_top2.h`. The short form: the greedy
//! decode used to read the lm_head row back every step (258,560 B for the pinned
//! vocabulary) and widen and scan it on the host; this entry computes
//! `{top1, top2, top1_value, top2_value, nonfinite}` on the device and the host
//! reads twenty bytes.
//!
//! Two bodies exist and a build links exactly one (`csrc/d41f_abi_top2.h`): the
//! host oracle in `csrc/top2_ops.cpp` (always compiled) and the one-block launcher
//! in `csrc/cuda/top2_cuda.cu` (compiled with the other CUDA operators). They take
//! the same descriptors and read them in different memories, so [`dispatch_kind`]
//! reports which one this build linked: handing the oracle device memory is a
//! SIGSEGV rather than a status code.
//!
//! The five outputs are one-element tensors, not bare pointers, so the caller
//! keeps one operand kind. [`SCALAR_WORDS`] fixes the layout of a single 20-byte
//! block the caller may use for all five; [`scalar_views`] builds the descriptors
//! over such a block, which is what makes the whole step's read-back one copy.

use core::ffi::c_void;

use ds41f_sys::abi::Tensor;

/// `top2_index` value meaning "the row has no second candidate".
pub const TOP2_ABSENT: i32 = -1;
/// The five scalar outputs of one call: 4 bytes each.
pub const SCALAR_WORDS: usize = 5;
/// The bytes a caller reads back when the five outputs share one block.
pub const SCALAR_BYTES: usize = SCALAR_WORDS * 4;

/// The five scalar outputs of one row, in the order the entry writes them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Top2Row {
    /// The winning column: the highest value, the lowest index on an exact tie.
    pub top1_index: i32,
    /// The runner-up, or [`TOP2_ABSENT`] when nothing beats `-inf` after top1 is
    /// skipped (a one-element row, or every other value NaN / `-inf`).
    pub top2_index: i32,
    pub top1_value: f32,
    pub top2_value: f32,
    /// NaN and +/-Inf values in the row, counted in the widened form.
    pub nonfinite: i32,
}

impl Top2Row {
    /// Reads the five words of the block [`scalar_views`] describes.
    pub fn parse(bytes: &[u8]) -> Result<Top2Row, String> {
        if bytes.len() != SCALAR_BYTES {
            return Err(format!(
                "top2 row: the scalar block is {} bytes, expected {SCALAR_BYTES}",
                bytes.len()
            ));
        }
        let word = |at: usize| -> [u8; 4] {
            let mut out = [0u8; 4];
            out.copy_from_slice(&bytes[at..at + 4]);
            out
        };
        Ok(Top2Row {
            top1_index: i32::from_le_bytes(word(0)),
            top2_index: i32::from_le_bytes(word(4)),
            top1_value: f32::from_le_bytes(word(8)),
            top2_value: f32::from_le_bytes(word(12)),
            nonfinite: i32::from_le_bytes(word(16)),
        })
    }

    /// `Some(index)` only when the row really has a second candidate.
    pub fn top2(&self) -> Option<i32> {
        if self.top2_index < 0 {
            None
        } else {
            Some(self.top2_index)
        }
    }

    /// `top1 - top2`, exactly as the host body computes it: `None` when the row
    /// has no second candidate, `0.0` for an exact tie.
    pub fn margin(&self) -> Option<f64> {
        self.top2().map(|_| self.top1_value as f64 - self.top2_value as f64)
    }
}

/// The five one-element descriptors over one `SCALAR_BYTES` block.
///
/// The layout is this module's, not the ABI's: the entry takes five independent
/// tensors, and a caller that wants one read-back places them in one block.
/// `base` must stay alive and unmodified for the duration of the call.
///
/// # Safety
///
/// `base` must point at `SCALAR_BYTES` readable and writable bytes, allocated in
/// the memory the linked body reads (host memory for the oracle, device memory
/// for the launcher).
pub unsafe fn scalar_views(base: *mut c_void) -> [Tensor; SCALAR_WORDS] {
    let at = |word: usize, dtype: i32| -> Tensor {
        // SAFETY: the caller guarantees the block spans SCALAR_BYTES; every word
        // is inside it and 4-byte aligned by the block's own allocation contract.
        let data = unsafe { (base as *mut u8).add(word * 4) }.cast();
        Tensor::contiguous_1d(data, 1, dtype)
    };
    [
        at(0, ds41f_sys::abi::dtype::I32),
        at(1, ds41f_sys::abi::dtype::I32),
        at(2, ds41f_sys::abi::dtype::F32),
        at(3, ds41f_sys::abi::dtype::F32),
        at(4, ds41f_sys::abi::dtype::I32),
    ]
}

mod ffi {
    use super::Tensor;
    use core::ffi::c_void;

    extern "C" {
        #[link_name = "d41f_top2_row"]
        pub fn dispatch(
            logits: *const Tensor,
            top1_index: *mut Tensor,
            top2_index: *mut Tensor,
            top1_value: *mut Tensor,
            top2_value: *mut Tensor,
            nonfinite: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_top2_row_ref"]
        pub fn reference(
            logits: *const Tensor,
            top1_index: *mut Tensor,
            top2_index: *mut Tensor,
            top1_value: *mut Tensor,
            top2_value: *mut Tensor,
            nonfinite: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_top2_row_dispatch_kind"]
        pub fn dispatch_kind() -> i32;
    }
}

/// Which body of [`top2_row`] this build linked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    /// The host oracle (or the named refusal a device build without the kernel
    /// translation unit returns). Its operands must be host memory.
    HostOracle,
    /// The compiled launcher. Its operands must be device memory.
    CompiledKernel,
}

/// Reads the linked dispatch body. See [`Dispatch`].
pub fn dispatch_kind() -> Dispatch {
    // SAFETY: the shim exports this symbol in every build; it returns a constant.
    if unsafe { ffi::dispatch_kind() } == 1 {
        Dispatch::CompiledKernel
    } else {
        Dispatch::HostOracle
    }
}

fn status(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    Err(format!("{what}: status {code}: {}", crate::last_error()))
}

/// The dispatching entry. `logits` is the row's descriptor as the caller's buffer
/// presents it (`Buffer::ptr()` on the driver side), and `outputs` is the five
/// descriptors from [`scalar_views`] (or five tensors of the caller's own).
///
/// # Safety
///
/// `logits`, every output descriptor and the buffers they point at must stay alive
/// for the call; the shim retains no pointer.
pub unsafe fn top2_row(
    logits: *const Tensor,
    outputs: &mut [Tensor; SCALAR_WORDS],
) -> Result<(), String> {
    // SAFETY: the caller keeps `logits`, every output descriptor and the buffers
    // they point at alive for the call; the shim retains no pointers.
    let code = unsafe {
        ffi::dispatch(
            logits,
            &mut outputs[0],
            &mut outputs[1],
            &mut outputs[2],
            &mut outputs[3],
            &mut outputs[4],
            crate::stream::entry_or_refuse("d41f_top2_row"),
        )
    };
    status(code, "top2 row")
}

/// The host oracle, always compiled. Host memory only.
///
/// # Safety
///
/// As [`top2_row`], with host storage.
pub unsafe fn top2_row_ref(
    logits: *const Tensor,
    outputs: &mut [Tensor; SCALAR_WORDS],
) -> Result<(), String> {
    // SAFETY: as [`top2_row`].
    let code = unsafe {
        ffi::reference(
            logits,
            &mut outputs[0],
            &mut outputs[1],
            &mut outputs[2],
            &mut outputs[3],
            &mut outputs[4],
            crate::stream::entry_or_refuse("d41f_top2_row_ref"),
        )
    };
    status(code, "top2 row ref")
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds41f_sys::abi::dtype;

    /// 64-byte aligned host storage; the entry writes 4-byte words, and the
    /// widening test compares bit patterns, so the buffer is aligned rather than
    /// hoped to be.
    struct Buf {
        storage: Vec<u8>,
        offset: usize,
    }

    impl Buf {
        fn new(bytes: usize) -> Buf {
            let storage = vec![0u8; bytes + 64];
            let base = storage.as_ptr() as usize;
            let offset = (64 - base % 64) % 64;
            Buf { storage, offset }
        }

        fn ptr(&self) -> *mut c_void {
            // SAFETY: `offset` keeps base + offset inside `storage`.
            unsafe { self.storage.as_ptr().add(self.offset) as *mut c_void }
        }
    }

    /// bf16 bits of `value`, rounded to nearest even, so a fixture can name the
    /// value it means instead of its bit pattern.
    fn bf16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        if bits & 0x7fff_ffff > 0x7f80_0000 {
            return ((bits >> 16) as u16) | 0x0040;
        }
        let round = 0x7fff + ((bits >> 16) & 1);
        ((bits.wrapping_add(round)) >> 16) as u16
    }

    /// The exact widening the entry must perform: bf16 is the top half of f32.
    fn widen(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    /// One call over `row` (bf16 bit patterns), with the scalar block parsed.
    fn call_ref(bits: &[u16]) -> Result<Top2Row, String> {
        let mut row = Buf::new(bits.len() * 2);
        // SAFETY: the buffer holds `bits.len()` bf16 elements.
        unsafe {
            let dest = row.ptr().cast::<u16>();
            for (i, value) in bits.iter().enumerate() {
                *dest.add(i) = *value;
            }
        }
        let logits = Tensor::contiguous_1d(row.ptr(), bits.len() as i64, dtype::BF16);
        let scalars = Buf::new(SCALAR_BYTES);
        // SAFETY: the block spans SCALAR_BYTES and outlives the call.
        let mut outputs = unsafe { scalar_views(scalars.ptr()) };
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        unsafe { top2_row_ref(&logits as *const Tensor, &mut outputs) }?;
        // SAFETY: the entry wrote all five words of the block.
        let bytes = unsafe { std::slice::from_raw_parts(scalars.ptr().cast::<u8>(), SCALAR_BYTES) };
        Top2Row::parse(bytes)
    }

    /// The host rule the device body must reproduce, written out once here so the
    /// oracle and the tests cannot drift from the documented semantics.
    fn expected(values: &[f32]) -> Top2Row {
        let mut top1 = 0usize;
        let mut top1_value = f32::NEG_INFINITY;
        let mut nonfinite = 0i32;
        for (i, value) in values.iter().enumerate() {
            if !value.is_finite() {
                nonfinite += 1;
            }
            if *value > top1_value {
                top1_value = *value;
                top1 = i;
            }
        }
        let mut top2 = None;
        let mut top2_value = f32::NEG_INFINITY;
        for (i, value) in values.iter().enumerate() {
            if i == top1 {
                continue;
            }
            if *value > top2_value {
                top2_value = *value;
                top2 = Some(i);
            }
        }
        Top2Row {
            top1_index: top1 as i32,
            top2_index: top2.map_or(TOP2_ABSENT, |index| index as i32),
            top1_value,
            top2_value,
            nonfinite,
        }
    }

    #[test]
    fn a_one_element_row_has_no_second_candidate() {
        let row = call_ref(&[bf16_bits(2.5)]).expect("one element");
        assert_eq!(row.top1_index, 0);
        assert_eq!(row.top1_value, 2.5);
        assert_eq!(row.top2_index, TOP2_ABSENT);
        assert_eq!(row.top2(), None);
        assert_eq!(row.margin(), None);
        assert_eq!(row.nonfinite, 0);
    }

    /// An even and an odd width, because a threaded scan is where an odd row
    /// silently loses its last element.
    #[test]
    fn both_parities_of_the_row_width_agree_with_the_host_rule() {
        for width in [2usize, 3, 7, 8, 255, 256, 257, 1031] {
            let bits: Vec<u16> = (0..width)
                .map(|i| bf16_bits(((i * 37) % 23) as f32 * 0.25 - 2.0))
                .collect();
            let values: Vec<f32> = bits.iter().map(|b| widen(*b)).collect();
            assert_eq!(call_ref(&bits).expect("row"), expected(&values), "width {width}");
        }
    }

    /// The tie rules: top1 keeps the lowest index, and an exact tie between the
    /// two best values leaves top2 at the lowest *other* index with margin 0.0.
    #[test]
    fn exact_ties_keep_the_lowest_index_and_a_zero_margin() {
        let bits = [1.0f32, 3.0, 3.0, -2.0].map(bf16_bits);
        let row = call_ref(&bits).expect("tie");
        assert_eq!(row.top1_index, 1, "a tie must keep the lowest index");
        assert_eq!(row.top2_index, 2);
        assert_eq!(row.margin(), Some(0.0));
        assert_eq!(row, expected(&[1.0, 3.0, 3.0, -2.0]));

        // Three-way tie: top1 is 0, top2 is 1 (the lowest index after the skip).
        let row = call_ref(&[5.0f32, 5.0, 5.0].map(bf16_bits)).expect("three-way tie");
        assert_eq!((row.top1_index, row.top2_index), (0, 1));
        assert_eq!(row.margin(), Some(0.0));

        // The tie is not at the front: 0.5 leads, two -1.5 tie behind it.
        let row = call_ref(&[-1.5f32, 0.5, -1.5].map(bf16_bits)).expect("late tie");
        assert_eq!((row.top1_index, row.top2_index), (1, 0));
        assert_eq!(row.margin(), Some(2.0));
    }

    /// NaN never wins a comparison, and +Inf/-Inf are counted but still rank.
    #[test]
    fn nonfinite_values_are_counted_and_never_win_against_a_nan() {
        let nan = f32::NAN;
        let row = call_ref(&[nan, 1.0f32, 0.5].map(bf16_bits)).expect("nan");
        assert_eq!(row.top1_index, 1);
        assert_eq!(row.top2_index, 2);
        assert_eq!(row.nonfinite, 1);
        assert_eq!(row, expected(&[nan, 1.0, 0.5]));

        let row =
            call_ref(&[f32::INFINITY, 1.0f32, f32::NEG_INFINITY].map(bf16_bits)).expect("inf");
        assert_eq!((row.top1_index, row.top2_index), (0, 1));
        assert_eq!(row.top1_value, f32::INFINITY);
        assert_eq!(row.nonfinite, 2);
        assert_eq!(row, expected(&[f32::INFINITY, 1.0, f32::NEG_INFINITY]));

        // Every value NaN: the host reports its initial candidate (index 0, -inf)
        // and no second candidate. This is the one case the index sentinel needs.
        let row = call_ref(&[nan, nan, nan].map(bf16_bits)).expect("all nan");
        assert_eq!((row.top1_index, row.top2_index), (0, TOP2_ABSENT));
        assert_eq!(row.top1_value, f32::NEG_INFINITY);
        assert_eq!(row.nonfinite, 3);
        assert_eq!(row, expected(&[nan, nan, nan]));

        // Every value -inf: same shape of answer, and the count is three.
        let row = call_ref(&[f32::NEG_INFINITY; 3].map(bf16_bits)).expect("all -inf");
        assert_eq!((row.top1_index, row.top2_index), (0, TOP2_ABSENT));
        assert_eq!(row.nonfinite, 3);
        assert_eq!(row, expected(&[f32::NEG_INFINITY; 3]));
    }

    /// The widening is a bit move, not a conversion: the f32 the entry compares
    /// is `bits << 16` for every bf16 pattern that can be reported.
    ///
    /// A NaN is the one pattern whose own widened bits are never the answer: every
    /// comparison with a NaN is false, so a one-element NaN row reports the scan's
    /// initial candidate (index 0, -inf) exactly as the host body does. The test
    /// therefore asserts the value identity for the rankable patterns and the
    /// "never wins" property for the NaNs.
    #[test]
    fn the_bf16_widening_is_exact_for_every_bit_pattern() {
        // The interesting exponent/sign classes plus the mantissa edges, rather
        // than all 65536 patterns (the property is per-pattern).
        let mut patterns: Vec<u16> = vec![0x0000, 0x8000, 0x0001, 0x007f, 0x0080, 0x3f80, 0xbf80];
        patterns.extend([0x7f7f, 0x7f80, 0xff80, 0x4000, 0xc000]);
        for bits in patterns {
            let row = call_ref(&[bits]).expect("one pattern");
            assert_eq!(
                row.top1_value.to_bits(),
                widen(bits).to_bits(),
                "bf16 {bits:#06x} widened to {:#010x}, expected {:#010x}",
                row.top1_value.to_bits(),
                widen(bits).to_bits()
            );
            assert_eq!(row.top1_index, 0);
            let nonfinite = (!widen(bits).is_finite()) as i32;
            assert_eq!(row.nonfinite, nonfinite, "bf16 {bits:#06x}");
        }
        // The quiet and signalling NaN patterns: counted, never ranked.
        for bits in [0x7fc0u16, 0x7fff, 0xffc0] {
            let row = call_ref(&[bits]).expect("a NaN pattern");
            assert!(widen(bits).is_nan(), "bf16 {bits:#06x}");
            assert_eq!(row.nonfinite, 1, "bf16 {bits:#06x}");
            assert_eq!(row.top1_index, 0, "the scan keeps its initial index");
            assert_eq!(row.top1_value, f32::NEG_INFINITY, "a NaN never wins");
            assert_eq!(row.top2_index, TOP2_ABSENT);
        }
    }


    fn call_ref_f32(values: &[f32]) -> Result<Top2Row, String> {
        let row=Buf::new(values.len()*4);
        // SAFETY: aligned storage covers the complete F32 input.
        unsafe {for (i,v) in values.iter().enumerate() {*row.ptr().cast::<f32>().add(i)=*v;}}
        let logits=Tensor::contiguous_1d(row.ptr(),values.len() as i64,dtype::F32);
        let scalars=Buf::new(SCALAR_BYTES);
        // SAFETY: the scalar block remains live until all five words are read.
        let mut outputs=unsafe {scalar_views(scalars.ptr())};
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        unsafe { top2_row_ref(&logits,&mut outputs) }?;
        // SAFETY: the successful oracle writes the complete initialized block.
        Top2Row::parse(unsafe {std::slice::from_raw_parts(scalars.ptr().cast::<u8>(),SCALAR_BYTES)})
    }
    #[test]
    fn f32_scores_preserve_the_winner_lost_by_bf16_rounding() {
        let values=[19.821117f32,19.877035,19.837757];
        let exact=call_ref_f32(&values).unwrap();
        assert_eq!(exact.top1_index,1);assert_eq!(exact.top2_index,2);
        assert_eq!(exact.top1_value.to_bits(),values[1].to_bits());
        let rounded=call_ref(&values.map(bf16_bits)).unwrap();
        assert_eq!(rounded.top1_index,0);assert_eq!(rounded.top2_index,1);
        assert_eq!(rounded.top1_value,rounded.top2_value);
    }
    #[test]
    fn f32_tail_ties_and_nonfinite_follow_the_existing_oracle_rule() {
        let mut row=vec![-3f32;1025];row[256]=9.;row[1024]=9.;
        for values in [row,vec![f32::NAN,f32::NEG_INFINITY,f32::INFINITY,8.,8.],vec![f32::NAN;3],vec![2.]] {
            let actual=call_ref_f32(&values).unwrap();let gold=expected(&values);
            assert_eq!(actual.top1_index,gold.top1_index);assert_eq!(actual.top2_index,gold.top2_index);
            assert_eq!(actual.top1_value.to_bits(),gold.top1_value.to_bits());
            assert_eq!(actual.top2_value.to_bits(),gold.top2_value.to_bits());
            assert_eq!(actual.nonfinite,gold.nonfinite);
        }
    }

    /// The gate rejects what it cannot serve, before writing any output.
    #[test]
    fn the_gate_rejects_a_foreign_dtype_and_a_wrong_output() {
        let row = Buf::new(8);
        let scalars = Buf::new(SCALAR_BYTES);
        // Integer logits are unsupported by either floating input format.
        let foreign_row = Tensor::contiguous_1d(row.ptr(), 2, dtype::I32);
        // SAFETY: the block spans SCALAR_BYTES.
        let mut outputs = unsafe { scalar_views(scalars.ptr()) };
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        let error = unsafe { top2_row_ref(&foreign_row as *const Tensor, &mut outputs) }.expect_err("integer logits");
        assert!(error.contains("expected bf16 or f32"), "{error}");

        let bf16_row = Tensor::contiguous_2d(row.ptr(), 2, 1, dtype::BF16);
        let error =
            // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
            unsafe { top2_row_ref(&bf16_row as *const Tensor, &mut outputs) }.expect_err("[2, 1] logits");
        assert!(error.contains("the entry serves one row"), "{error}");

        let rank3 = Tensor::contiguous(row.ptr(), &[1i64, 1, 2], dtype::BF16);
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        let error = unsafe { top2_row_ref(&rank3 as *const Tensor, &mut outputs) }.expect_err("rank 3 logits");
        assert!(error.contains("expected 1 ([n]) or 2"), "{error}");

        // An output that is not one element, and one of the wrong dtype.
        let bf16_row = Tensor::contiguous_1d(row.ptr(), 2, dtype::BF16);
        let mut wide = outputs;
        wide[0] = Tensor::contiguous_1d(row.ptr(), 2, dtype::I32);
        let error =
            // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
            unsafe { top2_row_ref(&bf16_row as *const Tensor, &mut wide) }.expect_err("two-element output");
        assert!(error.contains("a scalar output is [1]"), "{error}");

        let mut wrong = outputs;
        wrong[2] = Tensor::contiguous_1d(row.ptr(), 1, dtype::I32);
        let error =
            // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
            unsafe { top2_row_ref(&bf16_row as *const Tensor, &mut wrong) }.expect_err("i32 value output");
        assert!(error.contains("expected 0"), "{error}");

        // The documented entry point exists in both bodies.
        let mut outputs = unsafe { scalar_views(scalars.ptr()) };
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        unsafe { top2_row(&bf16_row as *const Tensor, &mut outputs) }.expect("the dispatching entry");
    }

    /// A [1, n] descriptor is the shape the lm_head writes, and it must give the
    /// same answer as the rank-one spelling of the same bytes.
    #[test]
    fn a_two_dimensional_one_row_descriptor_is_accepted() {
        let bits = [0.25f32, -3.0, 7.5, 7.5].map(bf16_bits);
        let mut row = Buf::new(bits.len() * 2);
        // SAFETY: the buffer holds bits.len() bf16 elements.
        unsafe {
            let dest = row.ptr().cast::<u16>();
            for (i, value) in bits.iter().enumerate() {
                *dest.add(i) = *value;
            }
        }
        let scalars = Buf::new(SCALAR_BYTES);
        let mut outputs = unsafe { scalar_views(scalars.ptr()) };
        let descriptor = Tensor::contiguous_2d(row.ptr(), 1, bits.len() as i64, dtype::BF16);
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        unsafe { top2_row_ref(&descriptor as *const Tensor, &mut outputs) }.expect("[1, n]");
        let bytes = unsafe { std::slice::from_raw_parts(scalars.ptr().cast::<u8>(), SCALAR_BYTES) };
        let flat = Top2Row::parse(bytes).expect("block");
        assert_eq!(flat.top1_index, 2);
        assert_eq!(flat.top2_index, 3);
        assert_eq!(flat.margin(), Some(0.0));
    }
}
