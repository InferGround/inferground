//! The vision tower's varlen non-causal attention.
//!
//! Vision stage V14 is one upstream call (`vit.py:107-122`):
//! `flash_attn_varlen_func` over q, k, v of shape `[total_patches, 16, 64]` bf16,
//! `cu_seqlens` varlen, `causal=False`, `softmax_scale=None` (which resolves to
//! `head_dim ** -0.5` = 0.125 for head_dim 64), `num_splits=1`. flash-attn-4
//! `4.0.0b34` is not vendored and is a large dependency for one fixed shape, so
//! `d41f_vision_attn_varlen` implements the operation from source instead of
//! re-exporting it (the two MLA entries are not this shape).
//!
//! There is **no upstream dump** for V14 in this tree, so the device kernel is
//! verified against [`varlen_attention_ref`] - an fp64 host implementation
//! written from the same source, with the same segmentation, the same mask and
//! the same scale - and the acceptance criterion is the tolerance derived in
//! [`parity_tolerance`] rather than a dump comparison: reference-verified, not
//! dump-verified.
//!
//! Contract: `models/dsv41f/b200x8/ds41f-shim/csrc/d41f_abi_vision_attn.h`.

use ds41f_sys::abi::{dtype, Tensor};

/// `vit.py:96` sizes qkv as 3 * 1024 and `vit.py:101-104` reshapes to `[n, 16, 64]`.
pub const NUM_HEADS: i32 = 16;
/// Head width; also the rope table width (`vit.py:203`).
pub const HEAD_DIM: i32 = 64;
/// `64^-0.5`, exactly representable (flash-attn's `softmax_scale=None` default).
pub const SCALE: f32 = 0.125;
/// No split-KV: upstream passes `num_splits=1`.
pub const NUM_SPLITS: i32 = 1;
/// flash-attn's "no sliding window" value.
pub const WINDOW_NONE: i32 = -1;
/// Elements in one packed row (all heads of one patch).
pub const ROW: i64 = (NUM_HEADS as i64) * (HEAD_DIM as i64);
/// Query rows per device block (a launch-shape constant, not arithmetic). Read by
/// the device parity test, which asserts its fixture crosses a tile boundary.
#[allow(dead_code)]
pub const QUERIES_PER_BLOCK: i64 = 64;

/// POD mirror of `d41f_vision_attn_varlen_args`; `void *stream` is last.
#[repr(C)]
pub struct VarlenArgs {
    pub q: *const Tensor,
    pub k: *const Tensor,
    pub v: *const Tensor,
    pub cu_seqlens: *const Tensor,
    pub out: *mut Tensor,
    pub num_heads: i32,
    pub head_dim: i32,
    pub batch: i32,
    pub causal: i32,
    pub window_left: i32,
    pub window_right: i32,
    pub num_splits: i32,
    pub softmax_scale: f32,
}

/// Mirror of `d41f_vision_attn_plan`: what the shared gate resolved. The tests use
/// it to check the plan the entry will act on, not just the verdict.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Plan {
    pub batch: i64,
    pub total: i64,
    pub q_row_stride: i64,
    pub k_row_stride: i64,
    pub v_row_stride: i64,
    pub out_row_stride: i64,
    pub causal: i32,
    pub softmax_scale: f32,
}

mod ffi {
    use super::VarlenArgs;
    use core::ffi::c_void;

    extern "C" {
        #[link_name = "d41f_vision_attn_varlen"]
        pub fn dispatch(args: *const VarlenArgs, stream: *mut c_void) -> i32;
        #[link_name = "d41f_vision_attn_varlen_ref"]
        pub fn reference(args: *const VarlenArgs, stream: *mut c_void) -> i32;
        #[link_name = "d41f_vision_attn_varlen_device_active"]
        pub fn device_active() -> i32;
        /// Descriptor + scalar gate, shared with the production entry. The plan is
        /// opaque here: the tests only need the accept/reject verdict.
        #[link_name = "d41f_int_vision_attn_validate"]
        pub fn validate(args: *const VarlenArgs, oracle_knobs: i32, plan: *mut c_void) -> i32;
        #[link_name = "d41f_vision_attn_fa4_status"]
        pub fn fa4_status(buf: *mut core::ffi::c_char, buf_len: i32) -> i32;
        #[link_name = "d41f_vision_attn_varlen_fa4"]
        pub fn fa4_dispatch(args: *const VarlenArgs, max_seqlen: i32, device: i32, stream: *mut c_void) -> i32;
    }
}

/// The FA4 library's state (csrc/vision_attn_fa4.cpp): 1 loaded, 0 not configured, -1 unusable,
/// with the path or the reason.
pub fn fa4_status() -> (i32, String) {
    let mut buf = vec![0u8; 512];
    // SAFETY: buf is writable for its whole length; the shim NUL-terminates.
    let code = unsafe { ffi::fa4_status(buf.as_mut_ptr().cast(), buf.len() as i32) };
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    (code, String::from_utf8_lossy(&buf[..end]).into_owned())
}

fn status(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    Err(format!("{what}: status {code}: {}", crate::last_error()))
}

/// The production entry: the tower's pinned scalars only. In a build without
/// `DS41F_WITH_CUDA_OPS=1` this is the fp64 host path (the weak fallback in
/// `csrc/vision_attn_ops.cpp`), never a half device path.
pub fn varlen_attention(args: &VarlenArgs) -> Result<(), String> {
    // SAFETY: the caller keeps every descriptor and the buffer behind it alive
    // for the duration of the call; the shim retains no pointers.
    let code = unsafe { ffi::dispatch(args, crate::stream::entry_or_refuse("dispatch")) };
    status(code, "vision attn varlen")
}

/// Host oracle: fp64, always compiled. Accepts `causal` 0/1 and any finite
/// positive scale so the negatives can run against the same arithmetic; the
/// production entry above pins both.
pub fn varlen_attention_ref(args: &VarlenArgs) -> Result<(), String> {
    let code = unsafe { ffi::reference(args, crate::stream::entry_or_refuse("reference")) };
    status(code, "vision attn varlen ref")
}

/// True when the compiled kernel replaced the weak host fallback.
pub fn device_active() -> bool {
    unsafe { ffi::device_active() == 1 }
}

/// The fp32-vs-fp64 gap of one output element, in absolute units, excluding the
/// bf16 output rounding. Terms 1-5 of the derivation below.
fn fp32_gap(amax: f64, vmax: f64, terms: f64) -> f64 {
    const U: f64 = 1.0 / ((1u64 << 24) as f64);
    let gamma = |n: f64| n * U / (1.0 - n * U);
    let scale = SCALE as f64;
    let head_dim = HEAD_DIM as f64;
    let delta = scale * gamma(head_dim) * amax + U * scale * amax + 4.0 * U;
    4.0 * delta * vmax + (gamma(terms) + U) * vmax
}

/// The parity bound, in absolute units, for an output
/// whose magnitude is `out_scale`.
///
/// Derivation, for one output element, with `H = 64` (head width), `N` the
/// sequence length, `c` the softmax scale, `A = max_j sum_d |q_d k_d|`,
/// `V = max |v|` and `u = 2^-24`:
///
///   1. score: `|ig_j| <= gamma(H) * a_j <= gamma(H) * A` (one fused rounding per
///      term, ascending `d`);
///   2. exponent argument: `|d(c s_j)| <= c * (gamma(H) + u) * A`;
///   3. `expf` is documented to 2 ulp, i.e. a relative weight error `<= 4u`;
///   4. the softmax is 2-Lipschitz in the exponent, so the weights move by
///      `|dw|_1 <= 2 * delta` (delta = 2 + 3) and the weighted mean moves by
///      `<= 2 * delta * max_j |v_j - out| <= 4 * delta * V`;
///   5. the fp32 accumulation of up to `N` terms adds `gamma(N) * V`, and the
///      final fp32 division adds `u * V`;
///   6. both sides round to bf16 with RNE and those two roundings can land on
///      adjacent grid points, i.e. one bf16 ulp apart, so the bound carries
///      `2^-8 * out_scale` (an upper bound on `ulp`) on top of the fp32 gap.
///
/// At these sizes term 6 dominates (the gap is ~0.05 ulp), so the honest claim is
/// "the same bf16 byte, or one ulp apart where the fp32 value straddles a
/// midpoint".
///
/// What the bound would have been if the reduction order mattered: term 5 would
/// have to be `2 * gamma(N) * V` (the worst case of two unspecified orders), and
/// the parity would have to tolerate the tiling order as well. For `N = 4096`
/// that doubles `2.4e-4 * V` to `4.9e-4 * V`, still 1/8 of a bf16 ulp: order
/// cannot move a byte until `N` approaches 2^14. Both sides nevertheless fix the
/// order (the kernel sums `d` ascending and `j` ascending), which is why term 5
/// is one-sided here and why the doc can quote a single number.
pub fn parity_tolerance(amax: f64, vmax: f64, out_scale: f64, terms: f64) -> f64 {
    fp32_gap(amax, vmax, terms) + (2.0f64).powi(-8) * out_scale
}

#[cfg(test)]
mod fixture {
    use super::*;

    /// A varlen fixture: `lens.len()` sequences, packed rows, all 16 heads and 64
    /// dims dense. `row_pad` elements are inserted between rows so a padded
    /// `stride[0]` can be exercised, `head_count` / `head_dim` / `head_stride`
    /// are descriptor knobs and the `arg_*` fields are call-site knobs; the
    /// buffers stay full size, so a rejected descriptor never reads out of bounds.
    pub(super) struct Fixture {
        pub(super) total: i64,
        pub(super) batch: i32,
        pub(super) cu: Vec<i32>,
        pub(super) q: Vec<u16>,
        pub(super) k: Vec<u16>,
        pub(super) v: Vec<u16>,
        pub(super) out: Vec<u16>,
        pub(super) row_pad: i64,
        pub(super) head_count: i64,
        pub(super) head_dim: i64,
        pub(super) head_stride: i64,
        pub(super) arg_num_heads: i32,
        pub(super) arg_head_dim: i32,
        pub(super) arg_window_left: i32,
        pub(super) arg_window_right: i32,
        pub(super) arg_num_splits: i32,
    }

    /// bf16 bit pattern of a value that is exact in bf16. Every fixture input is a
    /// power of two or a small integer, so this is a lossless cast.
    pub(super) fn bf16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        assert_eq!(bits & 0xFFFF, 0, "value {value} is not exactly representable in bf16");
        (bits >> 16) as u16
    }

    pub(super) fn bits_to_f32(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    impl Fixture {
        pub(super) fn new(lens: &[i32]) -> Fixture {
            let total: i64 = lens.iter().map(|&len| len as i64).sum();
            let mut cu = Vec::with_capacity(lens.len() + 1);
            cu.push(0);
            for &len in lens {
                let last = *cu.last().unwrap();
                cu.push(last + len);
            }
            Fixture {
                total,
                batch: lens.len() as i32,
                cu,
                q: vec![0u16; (total * ROW) as usize],
                k: vec![0u16; (total * ROW) as usize],
                v: vec![0u16; (total * ROW) as usize],
                out: vec![0u16; (total * ROW) as usize],
                row_pad: 0,
                head_count: NUM_HEADS as i64,
                head_dim: HEAD_DIM as i64,
                head_stride: HEAD_DIM as i64,
                arg_num_heads: NUM_HEADS,
                arg_head_dim: HEAD_DIM,
                arg_window_left: WINDOW_NONE,
                arg_window_right: WINDOW_NONE,
                arg_num_splits: NUM_SPLITS,
            }
        }

        pub(super) fn row_stride(&self) -> i64 {
            ROW + self.row_pad
        }

        /// Set the row padding and resize every buffer to the padded layout.
        pub(super) fn set_row_pad(&mut self, pad: i64) {
            self.row_pad = pad;
            let slots = (self.total * self.row_stride()) as usize;
            self.q.resize(slots, 0);
            self.k.resize(slots, 0);
            self.v.resize(slots, 0);
            self.out.resize(slots, 0);
        }

        pub(super) fn slot(&self, row: i64, head: i64, dim: i64) -> usize {
            (row * self.row_stride() + head * self.head_stride + dim) as usize
        }

        /// Fill one (row, head) slice with `value` in every dim.
        pub(super) fn fill_head(&mut self, buffer: usize, row: i64, head: i64, value: f32) {
            for dim in 0..HEAD_DIM as i64 {
                self.set(buffer, row, head, dim, value);
            }
        }

        /// Fill every head of one row.
        pub(super) fn fill_row(&mut self, buffer: usize, row: i64, value: f32) {
            for head in 0..NUM_HEADS as i64 {
                self.fill_head(buffer, row, head, value);
            }
        }

        pub(super) fn fill_all(&mut self, buffer: usize, value: f32) {
            for row in 0..self.total {
                self.fill_row(buffer, row, value);
            }
        }

        pub(super) fn set(&mut self, buffer: usize, row: i64, head: i64, dim: i64, value: f32) {
            let slot = self.slot(row, head, dim);
            let bits = bf16_bits(value);
            match buffer {
                0 => self.q[slot] = bits,
                1 => self.k[slot] = bits,
                _ => self.v[slot] = bits,
            }
        }

        pub(super) fn get(&self, row: i64, head: i64, dim: i64) -> f32 {
            bits_to_f32(self.out[self.slot(row, head, dim)])
        }

        /// Run the fp64 oracle at the tower's scalars.
        ///
        /// The fixture never hands host pointers to `d41f_vision_attn_varlen`: in a
        /// `ds41f_cuda_ops` build that entry launches a kernel and would read host
        /// memory as device memory. The arithmetic tests therefore drive the oracle,
        /// the accept/reject tests drive the shared gate (the exact function the
        /// entry calls, so the policy under test is the entry's), and the device
        /// parity test in `cuda_parity` builds real device buffers.
        pub(super) fn run(&mut self) -> Result<(), String> {
            self.call(true, 0, SCALE)
        }

        pub(super) fn run_ref(&mut self, causal: i32, scale: f32) -> Result<(), String> {
            self.call(true, causal, scale)
        }

        /// The production entry's gate: `oracle_knobs = 0` (tower scalars pinned).
        pub(super) fn gate_tower(&self, causal: i32, scale: f32) -> Result<Plan, String> {
            self.gate(0, causal, scale)
        }

        /// The oracle's gate: `oracle_knobs = 1` (causal and scale relaxed).
        pub(super) fn gate_oracle(&self, causal: i32, scale: f32) -> Result<Plan, String> {
            self.gate(1, causal, scale)
        }

        fn gate(&self, oracle_knobs: i32, causal: i32, scale: f32) -> Result<Plan, String> {
            let mut plan = Plan::default();
            let (code, _) = self.with_args(causal, scale, &self.cu, self.batch, |args| {
                // SAFETY: `args`, `plan` and everything `args` points at outlive this
                // call; the gate reads descriptors only, never tensor data.
                unsafe {
                    ffi::validate(args, oracle_knobs, (&mut plan as *mut Plan).cast())
                }
            });
            status(code, "vision attn varlen gate")?;
            assert_eq!(plan.total, self.total, "the plan's total must be the packed total");
            assert_eq!(plan.batch, self.batch as i64, "the plan's batch");
            assert_eq!(plan.q_row_stride, self.row_stride(), "the plan's q row stride");
            Ok(plan)
        }

        pub(super) fn call(&mut self, reference: bool, causal: i32, scale: f32) -> Result<(), String> {
            self.call_with_cu(reference, causal, scale, None)
        }

        /// `cu_override` lets the varlen negative run the same data as one merged
        /// sequence, which is exactly what a naive batched implementation does.
        pub(super) fn call_with_cu(
            &mut self,
            reference: bool,
            causal: i32,
            scale: f32,
            cu_override: Option<(&[i32], i32)>,
        ) -> Result<(), String> {
            let (cu_values, batch) = match cu_override {
                Some((cu, batch)) => (cu, batch),
                None => (self.cu.as_slice(), self.batch),
            };
            let (result, out) = self.with_args(causal, scale, cu_values, batch, |args| {
                if reference {
                    varlen_attention_ref(args)
                } else {
                    varlen_attention(args)
                }
            });
            if result.is_ok() {
                self.out.copy_from_slice(&out);
            }
            result
        }

        /// Builds one call's descriptors and hands them to `f`, returning `f`'s
        /// result and the output buffer it filled.
        fn with_args<R>(
            &self,
            causal: i32,
            scale: f32,
            cu_values: &[i32],
            batch: i32,
            f: impl FnOnce(&VarlenArgs) -> R,
        ) -> (R, Vec<u16>) {
            let mut cu = cu_values.to_vec();
            let mut q = self.q.clone();
            let mut k = self.k.clone();
            let mut v = self.v.clone();
            let mut out = vec![0u16; self.out.len()];
            let mut shape = [self.total, self.head_count, self.head_dim, 0];
            shape[3] = 0;
            let stride = [self.row_stride(), self.head_stride, 1, 0];
            let template = Tensor {
                data: q.as_mut_ptr().cast(),
                shape,
                stride,
                ndim: 3,
                dtype: dtype::BF16,
            };
            let tq = template;
            let mut tk = template;
            let mut tv = template;
            tk.data = k.as_mut_ptr().cast();
            tv.data = v.as_mut_ptr().cast();
            let mut tout = template;
            tout.data = out.as_mut_ptr().cast();
            let tcu = Tensor::contiguous_1d(cu.as_mut_ptr().cast(), cu.len() as i64, dtype::I32);
            let args = VarlenArgs {
                q: &tq,
                k: &tk,
                v: &tv,
                cu_seqlens: &tcu,
                out: &mut tout,
                num_heads: self.arg_num_heads,
                head_dim: self.arg_head_dim,
                batch,
                causal,
                window_left: self.arg_window_left,
                window_right: self.arg_window_right,
                num_splits: self.arg_num_splits,
                softmax_scale: scale,
            };
            let result = f(&args);
            // Keep every buffer alive until after the call.
            let _ = (&mut q, &mut k, &mut v, &mut cu, &tcu, &tout);
            (result, out)
        }

        /// `(A, V)` of the tolerance formula: `A = max_j sum_d |q_d k_d|` over every
        /// (sequence, head, query, key) the call performs, `V = max |v|`.
        pub(super) fn extremes(&self) -> (f64, f64) {
            let mut amax = 0.0f64;
            let mut vmax = 0.0f64;
            for seq in 0..self.batch as usize {
                let begin = self.cu[seq] as i64;
                let len = (self.cu[seq + 1] - self.cu[seq]) as i64;
                for head in 0..NUM_HEADS as i64 {
                    for i in 0..len {
                        for j in 0..len {
                            let mut sum = 0.0f64;
                            for dim in 0..HEAD_DIM as i64 {
                                let qv = bits_to_f32(self.q[self.slot(begin + i, head, dim)]).abs();
                                let kv = bits_to_f32(self.k[self.slot(begin + j, head, dim)]).abs();
                                sum += qv as f64 * kv as f64;
                            }
                            amax = amax.max(sum);
                            for dim in 0..HEAD_DIM as i64 {
                                let vv = bits_to_f32(self.v[self.slot(begin + j, head, dim)]).abs();
                                vmax = vmax.max(vv as f64);
                            }
                        }
                    }
                }
            }
            (amax, vmax)
        }

        /// Longest sequence, i.e. the largest number of terms the reductions sum.
        pub(super) fn longest(&self) -> f64 {
            let mut longest = 0i32;
            for seq in 0..self.batch as usize {
                longest = longest.max(self.cu[seq + 1] - self.cu[seq]);
            }
            longest as f64
        }

        pub(super) fn out_max(&self) -> f64 {
            self.out
                .iter()
                .map(|&bits| bits_to_f32(bits).abs() as f64)
                .fold(0.0f64, f64::max)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::*;
    use super::*;

    /// Without DS41F_FA4_LIB the FA4 library is not configured (status 0, the reason names the
    /// variable) and its entry refuses with UNSUPPORTED before it reads any argument: the tower
    /// keeps the built-in entry.
    #[test]
    fn fa4_is_not_configured_without_its_library_and_its_entry_refuses() {
        if std::env::var_os("DS41F_FA4_LIB").is_some() {
            return;
        }
        let (code, detail) = fa4_status();
        assert_eq!(code, 0, "{detail}");
        assert!(detail.contains("DS41F_FA4_LIB"), "{detail}");
        // SAFETY: the entry checks the library state before it touches args.
        let rc = unsafe { ffi::fa4_dispatch(core::ptr::null(), 16, 0, core::ptr::null_mut()) };
        assert_eq!(rc, dtype_status_unsupported());
    }

    fn dtype_status_unsupported() -> i32 {
        ds41f_sys::abi::status::ERR_UNSUPPORTED
    }

    fn max_abs_difference(left: &[u16], right: &[u16]) -> f64 {
        assert_eq!(left.len(), right.len(), "buffer length");
        left.iter()
            .zip(right.iter())
            .map(|(&a, &b)| (bits_to_f32(a) as f64 - bits_to_f32(b) as f64).abs())
            .fold(0.0f64, f64::max)
    }

    /// Hand-computable case: one sequence of three patches, uniform softmax.
    ///
    /// q = k = 1 in every dim => every score is 64 (64 terms of 1.0, exact), the
    /// max is 64, `exp(0.125 * (64 - 64)) = 1` exactly, so the three weights are
    /// 1/3 each and the output is `(v0 + v1 + v2) / 3 = (1 + 2 + 3) / 3 = 2`, which
    /// is exactly representable in bf16. Every one of the 3 * 16 * 64 outputs must
    /// therefore be the bf16 byte for 2.0 - asserted as a bit, not a tolerance.
    #[test]
    fn hand_computed_uniform_softmax_over_three_patches() {
        let mut fx = Fixture::new(&[3]);
        fx.fill_all(0, 1.0);
        fx.fill_all(1, 1.0);
        fx.fill_row(2, 0, 1.0);
        fx.fill_row(2, 1, 2.0);
        fx.fill_row(2, 2, 3.0);
        fx.run().expect("uniform softmax");
        let want = bf16_bits(2.0);
        for row in 0..3 {
            for head in 0..NUM_HEADS as i64 {
                for dim in 0..HEAD_DIM as i64 {
                    assert_eq!(
                        fx.out[fx.slot(row, head, dim)],
                        want,
                        "patch {row} head {head} dim {dim}: expected the bf16 byte for 2.0"
                    );
                }
            }
        }
    }

    /// The head and dim slices are independent: perturbing v at (patch 1, head 3,
    /// dim 5) must move exactly one output element, from 1.0 to (1 + 5) / 2 = 3.0.
    /// A transposed head/dim index would move a whole slice instead.
    #[test]
    fn head_and_dim_slices_are_independent() {
        let mut fx = Fixture::new(&[2]);
        fx.fill_all(0, 1.0);
        fx.fill_all(1, 1.0);
        fx.fill_all(2, 1.0);
        fx.set(2, 1, 3, 5, 5.0);
        fx.run().expect("indexing");
        // Both patches see the whole sequence, so the perturbed key/value slot moves
        // the same (head, dim) element in *both* rows: (1 + 5) / 2 = 3.0.
        for row in 0..2 {
            for head in 0..NUM_HEADS as i64 {
                for dim in 0..HEAD_DIM as i64 {
                    let want = if head == 3 && dim == 5 { 3.0 } else { 1.0 };
                    assert_eq!(
                        fx.get(row, head, dim),
                        want,
                        "row {row} head {head} dim {dim}"
                    );
                }
            }
        }
    }

    /// Negative 1 of 3, the mask: `causal=True` must move
    /// the output. It is asserted in both directions, because the two directions
    /// catch different bugs:
    ///
    ///   * the entry's own output equals the non-causal value (2.0 for patch 0, the
    ///     mean of v = 1, 2, 3), so the entry is not silently causal;
    ///   * the causal variant puts patch 0 at exactly v0 = 1.0 and patch 1 at
    ///     (v0 + v1) / 2 = 1.5, a difference of 1.0 and 0.5 against the entry.
    ///
    /// The last patch is *unchanged* by a correct causal mask (query 2 of 3 already
    /// sees every key), so a check on "the last patches" would see nothing:
    /// the row that a causal mask moves is the first one. Asserting that the last
    /// patch does **not** move is what catches a mask applied backwards (`j >= i`),
    /// which would leave patch 2 at exactly v2 = 3.0 and patch 0 untouched.
    #[test]
    fn causal_mask_moves_the_first_patch_and_not_the_last() {
        let mut fx = Fixture::new(&[3]);
        fx.fill_all(0, 1.0);
        fx.fill_all(1, 1.0);
        fx.fill_row(2, 0, 1.0);
        fx.fill_row(2, 1, 2.0);
        fx.fill_row(2, 2, 3.0);
        fx.run().expect("non-causal entry");
        let non_causal = fx.out.clone();
        fx.run_ref(1, SCALE).expect("causal oracle");

        let (amax, vmax) = fx.extremes();
        let tol = parity_tolerance(amax, vmax, fx.out_max(), fx.longest());

        for dim in 0..HEAD_DIM as i64 {
            // patch 0: only itself, so the output is v0 = 1.0 exactly.
            assert!((fx.get(0, 0, dim) as f64 - 1.0).abs() <= tol, "causal patch 0 dim {dim}");
            // patch 1: (1 + 2) / 2 = 1.5
            assert!((fx.get(1, 0, dim) as f64 - 1.5).abs() <= tol, "causal patch 1 dim {dim}");
            // patch 2: still the mean of all three.
            assert!((fx.get(2, 0, dim) as f64 - 2.0).abs() <= tol, "causal patch 2 dim {dim}");
        }
        // The entry is not causal: patch 0 differs by 1.0, far above the bound.
        let row = ROW as usize;
        let moved = max_abs_difference(&non_causal[0..row], &fx.out[0..row]);
        assert!(moved > tol, "causal must move patch 0 (moved {moved}, tol {tol})");
        assert_eq!(bits_to_f32(non_causal[0]), 2.0, "entry patch 0 is non-causal");
        // And a backwards mask would have moved the last patch instead.
        let last = 2 * row;
        let last_moved = max_abs_difference(&non_causal[last..last + row], &fx.out[last..last + row]);
        assert!(
            last_moved <= 0.0,
            "a correct causal mask leaves the last patch alone; a backwards one would not \
             (moved {last_moved})"
        );
    }

    /// Negative 2 of 3: the scale. The wrong value is `1/64` instead of `1/sqrt(64)`,
    /// and both are exact in f32, so this is a clean switch.
    ///
    /// Scores are 64, 32, 0 (k row 0 = 1, row 1 = 0.5, row 2 = 0), so with the tower
    /// scale the weights are proportional to e^8, e^4, 1 and the output is
    /// `(e^8 * 1 + e^4 * 2 + 3) / (e^8 + e^4 + 1) = 1.01864...`; with 1/64 they are
    /// proportional to e^1, e^0.5, 1 and the output is 1.67985..., a difference of
    /// 0.66, three orders of magnitude above the bound.
    #[test]
    fn scale_one_over_64_moves_the_result() {
        let mut fx = Fixture::new(&[3]);
        fx.fill_all(0, 1.0);
        fx.fill_head(1, 0, 0, 1.0);
        fx.fill_head(1, 1, 0, 0.5);
        fx.fill_head(1, 2, 0, 0.0);
        for head in 1..NUM_HEADS as i64 {
            // The other heads keep the uniform case so only head 0 is analysed.
            fx.fill_head(1, 0, head, 1.0);
            fx.fill_head(1, 1, head, 1.0);
            fx.fill_head(1, 2, head, 1.0);
        }
        fx.fill_row(2, 0, 1.0);
        fx.fill_row(2, 1, 2.0);
        fx.fill_row(2, 2, 3.0);
        fx.run().expect("tower scale");

        let (amax, vmax) = fx.extremes();
        let tol = parity_tolerance(amax, vmax, fx.out_max(), fx.longest());
        let (e8, e4) = ((8.0f64).exp(), (4.0f64).exp());
        let expected = (e8 * 1.0 + e4 * 2.0 + 3.0) / (e8 + e4 + 1.0);
        for dim in 0..HEAD_DIM as i64 {
            let got = fx.get(0, 0, dim) as f64;
            assert!((got - expected).abs() <= tol, "tower scale dim {dim}: {got} vs {expected}");
        }

        fx.run_ref(0, 1.0 / 64.0).expect("wrong scale oracle");
        let (e1, e05) = ((1.0f64).exp(), (0.5f64).exp());
        let wrong = (e1 * 1.0 + e05 * 2.0 + 3.0) / (e1 + e05 + 1.0);
        for dim in 0..HEAD_DIM as i64 {
            let got = fx.get(0, 0, dim) as f64;
            assert!((got - wrong).abs() <= tol, "1/64 dim {dim}: {got} vs {wrong}");
        }
        let moved = (expected - wrong).abs();
        assert!(
            moved > 10.0 * tol,
            "1/64 must move the result well past the bound (moved {moved}, tol {tol})"
        );
    }

    /// Negative 3 of 3, the varlen one. Two sequences of 3 and 5 patches, uniform
    /// softmax inside each, v = 8.0 in the first and 1.0 in the second. A correct
    /// varlen call returns exactly 8.0 and exactly 1.0. A naive batched
    /// implementation that lets the second sequence attend into the first returns
    /// `(3 * 8 + 5 * 1) / 8 = 3.625` for it - and that value is produced here by the
    /// same entry with `cu_seqlens = [0, 8]`, so the negative is measured against a
    /// real alternative rather than asserted in the abstract.
    #[test]
    fn varlen_keeps_the_second_sequence_out_of_the_first() {
        let mut fx = Fixture::new(&[3, 5]);
        fx.fill_all(0, 1.0);
        fx.fill_all(1, 1.0);
        for row in 0..3 {
            fx.fill_row(2, row, 8.0);
        }
        for row in 3..8 {
            fx.fill_row(2, row, 1.0);
        }
        fx.run().expect("varlen");
        let correct = fx.out.clone();
        for row in 0..3 {
            for head in 0..NUM_HEADS as i64 {
                assert_eq!(fx.get(row, head, 0), 8.0, "first sequence row {row} head {head}");
            }
        }
        for row in 3..8 {
            for head in 0..NUM_HEADS as i64 {
                assert_eq!(
                    fx.get(row, head, 0),
                    1.0,
                    "second sequence row {row} head {head} leaked into the first sequence"
                );
            }
        }

        // The naive alternative: the same bytes as one merged sequence of 8 patches.
        fx.call_with_cu(false, 0, SCALE, Some((&[0, 8], 1)))
            .expect("merged packing");
        for row in 3..8 {
            for head in 0..NUM_HEADS as i64 {
                assert_eq!(
                    fx.get(row, head, 0),
                    3.625,
                    "merged packing row {row} head {head} should average all eight patches"
                );
            }
        }
        let leak = max_abs_difference(&correct[3 * ROW as usize..], &fx.out[3 * ROW as usize..]);
        let (amax, vmax) = {
            let mut dense = Fixture::new(&[3, 5]);
            dense.fill_all(0, 1.0);
            dense.fill_all(1, 1.0);
            for row in 0..3 {
                dense.fill_row(2, row, 8.0);
            }
            for row in 3..8 {
                dense.fill_row(2, row, 1.0);
            }
            dense.extremes()
        };
        let tol = parity_tolerance(amax, vmax, 8.0, 5.0);
        assert!(leak > tol, "the merged packing differs by {leak}, bound {tol}");
        assert!(
            (leak - 2.625).abs() <= tol,
            "the cross-sequence leak is exactly 8.0 - 3.625 = 2.625, got {leak}"
        );
    }

    /// A padded `stride[0]` must give byte-identical output: a head slice lives
    /// inside its row, the row stride is only an index multiplier.
    #[test]
    fn a_padded_row_stride_changes_nothing() {
        let build = |pad: i64| {
            let mut fx = Fixture::new(&[2, 3]);
            fx.set_row_pad(pad);
            fx.fill_all(0, 1.0);
            fx.fill_head(1, 0, 2, 0.5);
            fx.fill_head(1, 3, 2, 0.25);
            for row in 0..5 {
                fx.fill_row(2, row, 1.0 + row as f32);
            }
            fx.run().expect("padded");
            fx
        };
        let dense = build(0);
        let padded = build(64);
        // The pad elements are never written, so compare row by row.
        for row in 0..dense.total {
            let a = dense.slot(row, 0, 0);
            let b = padded.slot(row, 0, 0);
            assert_eq!(
                &dense.out[a..a + ROW as usize],
                &padded.out[b..b + ROW as usize],
                "row padding changed row {row}"
            );
        }
    }

    /// The shape gate names the tuple it refused, in both places a caller can get
    /// it wrong: the call's scalars and the descriptor's inner extents.
    #[test]
    fn rejects_a_foreign_head_tuple_and_names_it() {
        let mut fx = Fixture::new(&[2]);
        fx.arg_num_heads = 8;
        let error = fx.gate_tower(0, SCALE).expect_err("8 heads must be rejected");
        assert!(error.contains("(8, 64)"), "message must name the refused tuple: {error}");
        assert!(error.contains("(16, 64)"), "message must name the tower tuple: {error}");

        let mut fx = Fixture::new(&[2]);
        fx.arg_head_dim = 128;
        let error = fx.gate_tower(0, SCALE).expect_err("head_dim 128 must be rejected");
        assert!(error.contains("(16, 128)"), "message must name the refused tuple: {error}");
        assert!(error.contains("(16, 64)"), "message must name the tower tuple: {error}");

        let mut fx = Fixture::new(&[2]);
        fx.head_count = 8;
        let error = fx.run().expect_err("an 8-head descriptor must be rejected");
        assert!(error.contains("[2, 8, 64]"), "descriptor: {error}");

        let mut fx = Fixture::new(&[2]);
        fx.head_stride = 128;
        let error = fx.run().expect_err("a padded head slice must be rejected");
        assert!(error.contains("stride[1]"), "descriptor: {error}");
    }

    /// The production entry refuses the tower's two negatives and the two knobs the
    /// tower never sets; the oracle accepts the negatives so they can be expressed.
    #[test]
    fn rejects_the_values_the_tower_does_not_pass() {
        // The tower's own scalars must pass, or every other rejection test below is
        // measuring the wrong thing.
        let fx = Fixture::new(&[2]);
        fx.gate_tower(0, SCALE).expect("the tower's scalars must be accepted");
        fx.gate_oracle(0, SCALE).expect("the oracle accepts the tower's scalars too");

        let error = fx.gate_tower(1, SCALE).expect_err("causal=1 must be refused by the entry");
        assert!(error.contains("causal 1"), "message: {error}");
        fx.gate_oracle(1, SCALE)
            .expect("the oracle must accept causal=1, or the causal negative cannot run");

        let error = fx
            .gate_tower(0, 1.0 / 64.0)
            .expect_err("scale 1/64 must be refused by the entry");
        assert!(error.contains("softmax_scale"), "message: {error}");
        fx.gate_oracle(0, 1.0 / 64.0).expect("the oracle must accept 1/64");

        let mut fx = Fixture::new(&[2]);
        fx.arg_window_left = 0;
        assert!(fx.gate_tower(0, SCALE).unwrap_err().contains("window"));

        let mut fx = Fixture::new(&[2]);
        fx.arg_num_splits = 2;
        assert!(fx.gate_tower(0, SCALE).unwrap_err().contains("num_splits"));
    }

    /// `cu_seqlens` is data, so its values are the oracle's check; the entries
    /// reject a malformed packing only there.
    #[test]
    fn rejects_a_malformed_packing() {
        let mut fx = Fixture::new(&[2, 2]);
        fx.cu = vec![1, 3, 4];
        assert!(fx.run().unwrap_err().contains("cu_seqlens[0]"));

        let mut fx = Fixture::new(&[2, 2]);
        fx.cu = vec![0, 3, 2];
        assert!(fx.run().unwrap_err().contains("decreases"));

        let mut fx = Fixture::new(&[2, 2]);
        fx.cu = vec![0, 2, 3];
        assert!(fx.run().unwrap_err().contains("packed total"));

        let mut fx = Fixture::new(&[2, 2]);
        fx.cu = vec![0, 4];
        assert!(fx.run().unwrap_err().contains("batch"));

        // An empty sequence is legal packing and must be accepted.
        let mut fx = Fixture::new(&[2, 2]);
        fx.cu = vec![0, 4, 4];
        assert!(fx.run().is_ok(), "a zero-length sequence is legal");
    }

    /// The bound is what it claims: dominated by the bf16 output rounding, with the
    /// fp32-vs-fp64 gap an order of magnitude below one bf16 ulp.
    #[test]
    fn the_bound_is_dominated_by_the_output_rounding() {
        let amax = 64.0;
        let vmax = 3.0;
        let terms = 3.0;
        let gap = fp32_gap(amax, vmax, terms);
        let ulp_at_two = (2.0f64).powi(-8) * 2.0;
        assert!(gap < 0.125 * ulp_at_two, "fp32 gap {gap} should be far below ulp {ulp_at_two}");
        let total = parity_tolerance(amax, vmax, 2.0, terms);
        assert!(total > ulp_at_two, "the bound must cover one bf16 ulp: {total}");
        assert!(total < 2.0 * ulp_at_two, "and not much more: {total}");
        // A long sequence does not change that, which is the order claim.
        let long = parity_tolerance(amax, vmax, 2.0, 4096.0);
        assert!(
            long < 2.0 * ulp_at_two,
            "for N = 4096 the order term ({}) must stay under the ulp term",
            fp32_gap(amax, vmax, 4096.0)
        );
    }

    #[test]
    #[cfg(not(ds41f_cuda_ops))]
    fn the_mock_build_has_no_kernel() {
        assert!(!device_active(), "a build without DS41F_WITH_CUDA_OPS=1 must report no kernel");
    }
}

/// Device parity. Gated on `ds41f_cuda_ops` because it needs `cudaMalloc` and a
/// real kernel: the numbers come from the same fixture the host tests use, and the
/// acceptance criterion is [`parity_tolerance`], not byte equality (the reference
/// is fp64, the kernel fp32, so byte equality is not a property either side
/// claims - on the uniform fixture it happens to hold and is asserted as well).
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::fixture::*;
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::dtype;

    const H2D: i32 = 1;
    const D2H: i32 = 2;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn cudaGetLastError() -> i32;
        fn cudaGetErrorString(code: i32) -> *const core::ffi::c_char;
    }

    /// The CUDA error state is sticky and process-wide: if an earlier test in the
    /// same binary left one behind, the first `cudaMalloc` here fails with *that*
    /// code and the failure looks like ours. Drain it and report whose it was.
    fn drain_previous_cuda_error() {
        let stale = unsafe { cudaGetLastError() };
        if stale != 0 {
            let text = unsafe { core::ffi::CStr::from_ptr(cudaGetErrorString(stale)) };
            panic!(
                "a previous test left CUDA error {stale} ({}): the CUDA state is sticky, so this \
                 entry cannot be blamed for the next failure",
                text.to_string_lossy()
            );
        }
    }

    struct Dev {
        ptr: *mut c_void,
        bytes: usize,
    }

    impl Dev {
        fn new(bytes: usize) -> Dev {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let code = unsafe { cudaMalloc(&mut ptr, bytes) };
            assert_eq!(code, 0, "cudaMalloc({bytes} bytes) failed with {code}");
            assert!(!ptr.is_null(), "cudaMalloc({bytes} bytes) returned a null pointer");
            Dev { ptr, bytes }
        }
        fn put<T: Copy>(&self, values: &[T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "put size");
            assert_eq!(
                unsafe { cudaMemcpy(self.ptr, values.as_ptr().cast(), self.bytes, H2D) },
                0,
                "H2D"
            );
        }
        fn get<T: Copy>(&self, values: &mut [T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "get size");
            assert_eq!(
                unsafe { cudaMemcpy(values.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) },
                0,
                "D2H"
            );
        }
    }

    impl Drop for Dev {
        fn drop(&mut self) {
            unsafe { cudaFree(self.ptr) };
        }
    }

    /// Runs the production entry against device buffers and returns the output.
    fn run_on_device(fx: &Fixture) -> Vec<u16> {
        assert_eq!(fx.row_pad, 0, "the parity fixture is dense");
        let mut cu = fx.cu.clone();
        let device_q = Dev::new(core::mem::size_of_val(&fx.q[..]));
        let device_k = Dev::new(core::mem::size_of_val(&fx.k[..]));
        let device_v = Dev::new(core::mem::size_of_val(&fx.v[..]));
        let device_cu = Dev::new(core::mem::size_of_val(&cu[..]));
        let device_out = Dev::new(core::mem::size_of_val(&fx.out[..]));
        device_q.put(&fx.q);
        device_k.put(&fx.k);
        device_v.put(&fx.v);
        device_cu.put(&cu);

        let mut tq = Tensor::contiguous(device_q.ptr, &[fx.total, 16, 64], dtype::BF16);
        let mut tk = Tensor::contiguous(device_k.ptr, &[fx.total, 16, 64], dtype::BF16);
        let mut tv = Tensor::contiguous(device_v.ptr, &[fx.total, 16, 64], dtype::BF16);
        let mut tcu = Tensor::contiguous_1d(device_cu.ptr, cu.len() as i64, dtype::I32);
        let mut tout = Tensor::contiguous(device_out.ptr, &[fx.total, 16, 64], dtype::BF16);
        let args = VarlenArgs {
            q: &tq,
            k: &tk,
            v: &tv,
            cu_seqlens: &tcu,
            out: &mut tout,
            num_heads: NUM_HEADS,
            head_dim: HEAD_DIM,
            batch: fx.batch,
            causal: 0,
            window_left: WINDOW_NONE,
            window_right: WINDOW_NONE,
            num_splits: NUM_SPLITS,
            softmax_scale: SCALE,
        };
        varlen_attention(&args).expect("device launch");
        let mut out = vec![0u16; fx.out.len()];
        device_out.get(&mut out);
        let _ = (&mut tq, &mut tk, &mut tv, &mut tcu, &mut tout, &mut cu);
        out
    }

    #[test]
    fn the_kernel_is_live() {
        assert!(device_active(), "a ds41f_cuda_ops build must define the kernel");
    }

    /// The uniform fixture: every value is a grid point on both sides, so the
    /// kernel must reproduce the reference byte for byte. This is the strongest
    /// statement available without a dump.
    #[test]
    fn the_kernel_is_byte_exact_on_the_uniform_fixture() {
        drain_previous_cuda_error();
        let mut fx = Fixture::new(&[3]);
        fx.fill_all(0, 1.0);
        fx.fill_all(1, 1.0);
        fx.fill_row(2, 0, 1.0);
        fx.fill_row(2, 1, 2.0);
        fx.fill_row(2, 2, 3.0);
        fx.run_ref(0, SCALE).expect("fp64 reference");
        let want = fx.out.clone();
        let got = run_on_device(&fx);
        assert_eq!(got, want, "uniform fixture: the kernel and the fp64 reference must agree");
    }

    /// Compares the kernel against the fp64 reference element by element, with the
    /// derived bound taken at each element's own magnitude, and reports the gap in
    /// bf16 ulps.
    fn check_against_reference(fx: &mut Fixture, label: &str) {
        fx.run_ref(0, SCALE).expect("fp64 reference");
        let want = fx.out.clone();
        let got = run_on_device(fx);
        let (amax, vmax) = fx.extremes();
        let terms = fx.longest();
        let mut worst = 0.0f64;
        let mut worst_ulp = 0.0f64;
        let mut differing = 0usize;
        for (a, b) in want.iter().zip(got.iter()) {
            let reference = bits_to_f32(*a) as f64;
            let kernel = bits_to_f32(*b) as f64;
            let tolerance =
                parity_tolerance(amax, vmax, reference.abs().max(kernel.abs()), terms);
            let difference = (reference - kernel).abs();
            assert!(
                difference <= tolerance,
                "{label}: kernel {kernel} vs reference {reference}: difference {difference} \
                 exceeds the derived bound {tolerance}"
            );
            if a != b {
                differing += 1;
            }
            let ulp = (2.0f64).powi(-8) * reference.abs();
            worst = worst.max(difference);
            worst_ulp = worst_ulp.max(difference / ulp);
        }
        let bound = parity_tolerance(amax, vmax, fx.out_max(), terms);
        println!(
            "{label}: elements {} differing {differing} max_abs {worst:.3e} ({worst_ulp:.3} bf16 \
             ulp) bound {bound:.3e} gap {:.3e} A {amax:.1} V {vmax:.3} N {terms}",
            want.len(),
            fp32_gap(amax, vmax, terms)
        );
        assert!(worst <= bound, "{label}: max_abs {worst} exceeds the reported bound {bound}");
    }

    /// A fixture whose exp() argument is not an integer, i.e. where the fp32-vs-fp64
    /// gap is live. The assertion is the derived bound, and the report is the gap in
    /// bf16 ulps.
    #[test]
    fn the_kernel_agrees_with_the_reference_within_the_derived_bound() {
        drain_previous_cuda_error();
        let mut fx = Fixture::new(&[3, 5]);
        for row in 0..8 {
            for head in 0..NUM_HEADS as i64 {
                for dim in 0..HEAD_DIM as i64 {
                    let q = 1.0 - 0.0625 * (dim as f32) / 64.0 + 0.125 * (head as f32) / 16.0;
                    let k = 0.5 + 0.25 * ((row + (dim as i64)) % 3) as f32;
                    fx.set(0, row, head, dim, q);
                    fx.set(1, row, head, dim, k);
                    fx.set(2, row, head, dim, (row as f32) * 0.5 - 1.0 + 0.0625 * head as f32);
                }
            }
        }
        check_against_reference(&mut fx, "mixed");
    }

    /// The tiling case: a sequence longer than one query tile. The uniform softmax
    /// keeps every weight at `1 / len`, so a block that mixed up its tile base
    /// (`tile * QUERIES_PER_BLOCK + lane`) or that lost the last partial tile would
    /// produce a value that is not the mean of the sequence's v rows.
    #[test]
    fn the_kernel_tiles_a_sequence_longer_than_one_block() {
        drain_previous_cuda_error();
        let lens = [70, 5];
        assert!(
            lens[0] as i64 > QUERIES_PER_BLOCK,
            "this test must cross a query tile ({} rows per block)",
            QUERIES_PER_BLOCK
        );
        let mut fx = Fixture::new(&lens);
        fx.fill_all(0, 1.0);
        fx.fill_all(1, 1.0);
        for row in 0..lens[0] as i64 + lens[1] as i64 {
            let value = if row < 64 { 1.0 } else if row < 70 { 5.0 } else { 2.0 };
            fx.fill_row(2, row, value);
        }
        check_against_reference(&mut fx, "tiled");
        // 64 rows of 1.0 and 6 rows of 5.0 in the first sequence: 94 / 70.
        let mean = 94.0f32 / 70.0;
        let got = fx.get(0, 0, 0);
        assert!(
            (got - mean).abs() < 0.02,
            "first sequence should average to {mean}, got {got}"
        );
    }
}
