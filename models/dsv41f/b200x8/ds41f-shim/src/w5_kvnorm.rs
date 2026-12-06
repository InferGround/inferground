//! Kv-side RMSNorm + RoPE for the prefill window.
//!
//! `d41f_mla_prefill_fused` fuses the query side only; its `kv` argument must
//! arrive as bf16 `[s_kv, 1, 512]` already normalised and roped
//! (`vendor/FlashMLA/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp:88-121`,
//! `kernel.cuh:27-33`). This entry produces exactly that tensor from the raw kv
//! projection, the 512-wide norm weight, the cos/sin cache and the positions.
//!
//! Contract: `csrc/d41f_abi_kvnorm.h`, which records the upstream call this
//! mirrors (`v4_modules/attn.py:404-437`) and why the rope offset is 448 rather
//! than the query side's 384: the kv norm covers the whole 512-wide row, so the
//! rotated window is the suffix `[head_dim - rope_dim, head_dim)`.
//!
//! The arithmetic is the `d41f_fused_transform` port; this entry validates
//! the scalars the kv path pins and forwards the same descriptors, so there is
//! one set of per-element expressions in the tree, not two.

use core::ffi::c_void;

use ds41f_sys::abi::Tensor;

/// `head_dim`: the fused prefill reader is `d_qk == d_v == 512`.
pub const KV_HEAD_DIM: i64 = 512;
/// `rope_dim`: the rotated suffix width (`qk_rope_head_dim`).
pub const KV_ROPE_DIM: i64 = 64;
/// `rope_offset`: `head_dim - rope_dim`, the upstream `offset=` expression.
pub const KV_ROPE_OFFSET: i32 = (KV_HEAD_DIM - KV_ROPE_DIM) as i32;
/// The upstream prompt cast granularity (one ue8m0 scale per 32 channels).
pub const KV_CAST_GROUP: i32 = 32;

/// POD mirror of `d41f_kv_norm_rope_args`; `void *stream` is last.
#[repr(C)]
pub struct KvNormRopeArgs {
    pub kv: *const Tensor,
    pub weight: *const Tensor,
    pub positions: *const Tensor,
    pub cos_sin_cache: *const Tensor,
    pub out: *mut Tensor,
    pub head_dim: i32,
    pub rope_dim: i32,
    pub rope_offset: i32,
    pub is_neox: i32,
    pub cast_back: i32,
    pub num_per_channels: i32,
    pub norm_eps: f32,
    /// Optional decode store; all five are null/0 together on the prefill path.
    pub cache_num_blocks: i32,
    pub cache_block_size: i32,
    pub cache_quant: *mut Tensor,
    pub cache_sf: *mut Tensor,
    pub slot_mapping: *const Tensor,
    /// Optional row offset into `out`: a one-element i32 device scalar.
    /// Null means row 0, which is what every pre-existing caller passes. This
    /// mirror was missing the field the C struct carries, so a call through it
    /// left the C side reading whatever followed the struct; null states the
    /// contract instead.
    pub out_row_offset: *const Tensor,
}

mod ffi {
    use super::KvNormRopeArgs;
    use core::ffi::c_void;

    extern "C" {
        #[link_name = "d41f_kv_norm_rope"]
        pub fn dispatch(args: *const KvNormRopeArgs, stream: *mut c_void) -> i32;
        #[link_name = "d41f_kv_norm_rope_mode"]
        pub fn mode(args: *const KvNormRopeArgs, stream: *mut c_void, native_rsqrt: i32) -> i32;
        #[link_name = "d41f_kv_norm_rope_ref"]
        pub fn reference(args: *const KvNormRopeArgs, stream: *mut c_void) -> i32;
        #[link_name = "d41f_kv_norm_rope_device_active"]
        pub fn device_active() -> i32;
        /// Descriptor-only gate, shared with the CUDA launcher. The plan is
        /// opaque here: the test only needs its lifetime.
        #[link_name = "d41f_int_kv_norm_rope_validate"]
        pub fn validate(args: *const KvNormRopeArgs, plan: *mut c_void) -> i32;
    }
}

fn status(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    Err(format!("{what}: status {code}: {}", crate::last_error()))
}

/// Device entry: the compiled kernel when `DS41F_WITH_CUDA_OPS=1`, otherwise a
/// link-time alias of [`kv_norm_rope_ref`] (the weak-oracle convention).
pub fn kv_norm_rope(args: &KvNormRopeArgs) -> Result<(), String> {
    // SAFETY: the caller keeps the descriptors and the buffers they point at
    // alive for the duration of the call; the shim retains no pointers.
    let code = unsafe { ffi::dispatch(args, crate::stream::entry_or_refuse("dispatch")) };
    status(code, "kv norm rope")
}

/// Whether this build links the CUDA launcher as `d41f_kv_norm_rope`
/// (`DS41F_WITH_CUDA_OPS=1`) instead of the weak alias of [`kv_norm_rope_ref`]
/// (`csrc/d41f_kvnorm_ops.cpp`).
///
/// The C probe for the same question (`d41f_kv_norm_rope_device_active`) is
/// `extern "C"` only in the CUDA translation unit; the host-arm definition in
/// `d41f_kvnorm_ops.cpp` is a C++-mangled weak symbol, so Rust can rely on the C
/// symbol only in a `ds41f_cuda_ops` build. The build script's own cfg is that
/// same switch, so this answers in both arms - which is what the caller needs,
/// because the host reference cannot honour `out_row_offset`.
pub fn kv_norm_rope_device_linked() -> bool {
    cfg!(ds41f_cuda_ops)
}

/// Explicit arithmetic mode; mode1 requires the compiled native CUDA entry.
pub fn kv_norm_rope_mode(args: &KvNormRopeArgs, native_rsqrt: i32) -> Result<(), String> {
    // SAFETY: caller-owned descriptors stay live; the mode gate retains nothing.
    let code = unsafe { ffi::mode(args, crate::stream::entry_or_refuse("kv_norm_rope_mode"), native_rsqrt) };
    status(code, "kv norm rope mode")
}

/// Host oracle: f32 arithmetic, no device.
pub fn kv_norm_rope_ref(args: &KvNormRopeArgs) -> Result<(), String> {
    let code = unsafe { ffi::reference(args, crate::stream::entry_or_refuse("reference")) };
    status(code, "kv norm rope ref")
}

#[cfg(test)]
mod fixture {
    use super::*;
    use ds41f_sys::abi::dtype;

    pub(super) const HEAD_DIM: usize = KV_HEAD_DIM as usize;
    pub(super) const ROPE_DIM: usize = KV_ROPE_DIM as usize;
    pub(super) const HALF: usize = ROPE_DIM / 2;
    pub(super) const OFFSET: usize = KV_ROPE_OFFSET as usize;

    /// 64-byte aligned host storage: the gate rejects a base that is not 16-byte
    /// aligned and the fused attention's tensor map wants it too, so every
    /// fixture buffer is aligned rather than hoped to be.
    pub(super) struct Buf {
        storage: Vec<u8>,
        offset: usize,
    }

    impl Buf {
        pub(super) fn new(bytes: usize) -> Buf {
            let storage = vec![0u8; bytes + 64];
            let base = storage.as_ptr() as usize;
            let offset = (64 - base % 64) % 64;
            Buf { storage, offset }
        }
        pub(super) fn ptr(&self) -> *mut c_void {
            // SAFETY: `offset` keeps base + offset inside `storage`.
            unsafe { self.storage.as_ptr().add(self.offset) as *mut c_void }
        }
        pub(super) fn bf16(&self) -> *mut u16 {
            self.ptr().cast()
        }
        pub(super) fn f32(&self) -> *mut f32 {
            self.ptr().cast()
        }
        pub(super) fn i32(&self) -> *mut i32 {
            self.ptr().cast()
        }
        pub(super) fn u8(&self) -> *mut u8 {
            self.ptr().cast()
        }
        pub(super) fn write_bf16(&mut self, values: &[f32]) {
            let dest = self.bf16();
            for (i, value) in values.iter().enumerate() {
                // SAFETY: the buffer is sized for `values.len()` bf16 elements.
                unsafe { *dest.add(i) = bf16_bits(*value) };
            }
        }
        pub(super) fn write_f32(&mut self, values: &[f32]) {
            let dest = self.f32();
            for (i, value) in values.iter().enumerate() {
                unsafe { *dest.add(i) = *value };
            }
        }
        pub(super) fn write_i32(&mut self, values: &[i32]) {
            let dest = self.i32();
            for (i, value) in values.iter().enumerate() {
                unsafe { *dest.add(i) = *value };
            }
        }
        pub(super) fn read_bf16(&self, len: usize) -> Vec<u16> {
            let src = self.bf16();
            (0..len).map(|i| unsafe { *src.add(i) }).collect()
        }
    }

    /// f32 -> bf16, round to nearest even.
    pub(super) fn bf16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
        (rounded >> 16) as u16
    }

    pub(super) fn bf16_value(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    pub(super) fn bf16_round(value: f32) -> f32 {
        bf16_value(bf16_bits(value))
    }

    pub(super) fn kv_desc(data: *mut c_void, n: usize) -> Tensor {
        Tensor {
            data,
            shape: [n as i64, 1, KV_HEAD_DIM, 0],
            stride: [KV_HEAD_DIM, KV_HEAD_DIM, 1, 0],
            ndim: 3,
            dtype: dtype::BF16,
        }
    }

    pub(super) fn out_desc(data: *mut c_void, n: usize) -> Tensor {
        kv_desc(data, n)
    }

    pub(super) fn cache_desc(data: *mut c_void, n_pos: usize) -> Tensor {
        Tensor {
            data,
            shape: [n_pos as i64, KV_ROPE_DIM, 0, 0],
            stride: [KV_ROPE_DIM, 1, 0, 0],
            ndim: 2,
            dtype: dtype::F32,
        }
    }

    /// One fixture: `n` tokens, an `n_pos`-row cache and the descriptors the
    /// entry reads. Everything is dense; the negative tests patch a stride.
    pub(super) struct Fixture {
        pub(super) kv: Buf,
        pub(super) weight: Buf,
        pub(super) positions: Buf,
        pub(super) cache: Buf,
        pub(super) out: Buf,
        pub(super) n: usize,
        pub(super) n_pos: usize,
        pub(super) tokens: Vec<f32>,
        pub(super) weight_values: Vec<f32>,
        pub(super) cache_values: Vec<f32>,
        pub(super) position_values: Vec<i32>,
    }

    impl Fixture {
        pub(super) fn new(n: usize, n_pos: usize) -> Fixture {
            Fixture {
                kv: Buf::new(n * HEAD_DIM * 2),
                weight: Buf::new(HEAD_DIM * 2),
                positions: Buf::new(n * 4),
                cache: Buf::new(n_pos * ROPE_DIM * 4),
                out: Buf::new(n * HEAD_DIM * 2),
                n,
                n_pos,
                tokens: vec![0.0; n * HEAD_DIM],
                weight_values: vec![1.0; HEAD_DIM],
                cache_values: vec![0.0; n_pos * ROPE_DIM],
                position_values: vec![0; n],
            }
        }

        /// Set one `(token, dim)` value of the raw projection.
        pub(super) fn set(&mut self, token: usize, dim: usize, value: f32) {
            self.tokens[token * HEAD_DIM + dim] = value;
        }

        /// Set every weight column.
        pub(super) fn weight(&mut self, value: f32) {
            self.weight_values = vec![value; HEAD_DIM];
        }

        /// Put `cos`/`sin` into row `position`, all 32 pairs alike.
        pub(super) fn rope_row(&mut self, position: usize, cos: f32, sin: f32) {
            for j in 0..HALF {
                self.cache_values[position * ROPE_DIM + j] = cos;
                self.cache_values[position * ROPE_DIM + HALF + j] = sin;
            }
        }

        /// Flush the value vectors into the buffers and poison the output, so a
        /// partial write is visible.
        pub(super) fn commit(&mut self) {
            let tokens = self.tokens.clone();
            let weights = self.weight_values.clone();
            let positions = self.position_values.clone();
            let cache = self.cache_values.clone();
            self.kv.write_bf16(&tokens);
            self.weight.write_bf16(&weights);
            self.positions.write_i32(&positions);
            self.cache.write_f32(&cache);
            let out = self.out.bf16();
            for i in 0..self.n * HEAD_DIM {
                // SAFETY: `out` is an `n * HEAD_DIM` bf16 buffer.
                unsafe { *out.add(i) = 0xDEADu16 };
            }
        }

        pub(super) fn descriptors(&self) -> [Tensor; 4] {
            [
                kv_desc(self.kv.ptr(), self.n),
                Tensor::contiguous_1d(self.weight.ptr(), KV_HEAD_DIM, dtype::BF16),
                Tensor::contiguous_1d(self.positions.ptr(), self.n as i64, dtype::I32),
                cache_desc(self.cache.ptr(), self.n_pos),
            ]
        }

        pub(super) fn out_tensor(&self) -> Tensor {
            out_desc(self.out.ptr(), self.n)
        }

        /// The descriptor array must outlive the args: `KvNormRopeArgs` borrows
        /// its elements, so the caller owns it (returning both from one function
        /// would dangle on the move).
        pub(super) fn args(&self, ds: &[Tensor; 4], out: &mut Tensor, cast_back: i32) -> KvNormRopeArgs {
            KvNormRopeArgs {
                kv: &ds[0],
                weight: &ds[1],
                positions: &ds[2],
                cos_sin_cache: &ds[3],
                out,
                head_dim: KV_HEAD_DIM as i32,
                rope_dim: KV_ROPE_DIM as i32,
                rope_offset: KV_ROPE_OFFSET,
                is_neox: 0,
                cast_back,
                num_per_channels: if cast_back != 0 { KV_CAST_GROUP } else { 0 },
                norm_eps: 0.0,
                cache_num_blocks: 0,
                cache_block_size: 0,
                cache_quant: core::ptr::null_mut(),
                cache_sf: core::ptr::null_mut(),
                slot_mapping: core::ptr::null(),
                out_row_offset: core::ptr::null(),
            }
        }

        /// Run the oracle against this fixture's own buffers.
        pub(super) fn run(&mut self, cast_back: i32) -> Result<(), String> {
            self.commit();
            let ds = self.descriptors();
            let mut out = self.out_tensor();
            let args = self.args(&ds, &mut out, cast_back);
            kv_norm_rope_ref(&args)
        }

        pub(super) fn output(&self) -> Vec<u16> {
            self.out.read_bf16(self.n * HEAD_DIM)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::*;
    use super::*;
    use ds41f_sys::abi::dtype;

    /// The hand-computed case: `x = 2` everywhere, `eps = 0`, weight `0.5` except
    /// the last column `2.0`.
    ///   mean square = 512 * 4 / 512 = 4  ->  rstd = 1 / sqrt(4) = 0.5 exactly
    ///   out[col]    = 2 * 0.5 * 0.5 = 0.5, out[511] = 2 * 0.5 * 2 = 2.0
    /// The rope row is (cos, sin) = (1, 0), i.e. the identity, so the norm is the
    /// only live stage. Every value is exactly representable in bf16, so the
    /// assertion is bit equality and a wrong arithmetic shows as a wrong byte.
    #[test]
    fn kv_norm_rope_matches_the_hand_computed_norm() {
        let mut fx = Fixture::new(2, 1);
        for token in 0..2 {
            for dim in 0..HEAD_DIM {
                fx.set(token, dim, 2.0);
            }
        }
        fx.weight(0.5);
        fx.weight_values[HEAD_DIM - 1] = 2.0;
        fx.rope_row(0, 1.0, 0.0);
        fx.run(0).expect("oracle");
        let got = fx.output();
        assert_eq!(got.len(), 2 * HEAD_DIM);
        for token in 0..2 {
            for dim in 0..HEAD_DIM {
                let want = if dim == HEAD_DIM - 1 { 2.0f32 } else { 0.5 };
                assert_eq!(
                    got[token * HEAD_DIM + dim],
                    bf16_bits(want),
                    "token {token} col {dim}: norm must be x * rstd * w with rstd = 0.5"
                );
            }
        }
    }

    /// The two ends of the window: position 0 and position `n_pos - 1`, with
    /// different (cos, sin) rows. Only dims 448/449 are non-zero, so
    ///   sum of squares = 2^2 + 2^2 = 8, mean square = 8/512 = 0.015625,
    ///   rstd = 1 / sqrt(0.015625) = 8 exactly, weight 0.5
    ///   -> normed[448] = normed[449] = 8
    ///   out[448] = fma(8, c, -(8 s)), out[449] = fma(8, s, 8 c)
    #[test]
    fn kv_norm_rope_ropes_the_suffix_at_both_ends_of_the_window() {
        let mut fx = Fixture::new(2, 8);
        for token in 0..2 {
            fx.set(token, OFFSET, 2.0);
            fx.set(token, OFFSET + 1, 2.0);
        }
        fx.weight(0.5);
        fx.rope_row(0, 0.6, 0.8);
        fx.rope_row(7, 0.8, 0.6);
        fx.position_values = vec![0, 7];
        fx.run(0).expect("oracle");

        let got = fx.output();
        let predict = |cos: f32, sin: f32| {
            let x0 = 8.0f32;
            let x1 = 8.0f32;
            (
                bf16_bits(x0.mul_add(cos, -(x1 * sin))),
                bf16_bits(x0.mul_add(sin, x1 * cos)),
            )
        };
        let first = predict(0.6, 0.8);
        assert_eq!((got[OFFSET], got[OFFSET + 1]), first, "position 0 pair");
        let last = predict(0.8, 0.6);
        assert_eq!(
            (got[HEAD_DIM + OFFSET], got[HEAD_DIM + OFFSET + 1]),
            last,
            "the last cache row must be the one position 7 reads"
        );
        assert_ne!(first, last, "the fixture must separate the two ends");
        // Dims outside the rotated suffix are untouched by the rope.
        assert_eq!(got[0], bf16_bits(0.0));
        assert_eq!(got[HEAD_DIM - 2], bf16_bits(0.0));
        assert_eq!(got[2 * HEAD_DIM - 1], bf16_bits(0.0));
    }

    /// The pairing is fixed by the source, not by symmetry: interleaved pairs
    /// `(2j, 2j+1)` inside `[448, 512)`. The fixture puts a value at 480, which
    /// an interleaved reader pairs with 481 (zero) and a neox reader pairs with
    /// 448, so the correct output at 448 differs from the neox output.
    #[test]
    fn the_interleaved_and_neox_pairings_are_not_interchangeable() {
        let mut fx = Fixture::new(1, 1);
        fx.set(0, OFFSET, 2.0);
        fx.set(0, OFFSET + 1, 2.0);
        fx.set(0, OFFSET + 32, 4.0); // dim 480, first member of pair j = 16
        fx.weight(0.5);
        fx.rope_row(0, 0.6, 0.8);
        fx.run(0).expect("oracle");

        // sum of squares = 4 + 4 + 16 = 24 -> mean square = 24/512 = 0.046875
        let rstd = 1.0f32 / (24.0f32 / 512.0).sqrt();
        let normed = |v: f32| bf16_round(v * rstd * 0.5);
        let (a, b, c) = (normed(2.0), normed(2.0), normed(4.0));
        let interleaved = bf16_bits(a.mul_add(0.6, -(b * 0.8)));
        let neox = bf16_bits(a.mul_add(0.6, -(c * 0.8)));
        let got = fx.output();
        assert_eq!(
            got[OFFSET], interleaved,
            "dim 448 must pair with 449 (interleaved), got {:#x}",
            got[OFFSET]
        );
        assert_ne!(got[OFFSET], neox, "the neox pairing must be distinguishable");
        let gap = (bf16_value(got[OFFSET]) - bf16_value(neox)).abs();
        assert!(gap > 0.5, "the two pairings must differ by more than a step, {gap}");
        // The entry refuses the neox flag outright, so the only reachable layout
        // is the one the fused reader uses.
        let ds = fx.descriptors();
        let mut out = fx.out_tensor();
        let mut args = fx.args(&ds, &mut out, 0);
        args.is_neox = 1;
        let err = kv_norm_rope_ref(&args).expect_err("neox must be refused");
        assert!(err.contains("-2") && err.contains("interleaved"), "{err}");
    }

    /// The upstream prompt path is the e4m3 round trip (`cast_back=True`,
    /// attn.py:404-427), so the bf16 the attention reads is quantised per 32
    /// channels with a ue8m0 scale. Two properties are pinned: every value stays
    /// within one e4m3 step of the plain bf16 row, and a power-of-two input
    /// scale leaves the decoded row unchanged (the exponent absorbs it, which is
    /// what makes the scale per group rather than per element).
    #[test]
    fn kv_norm_rope_cast_back_is_a_per_group_e4m3_round_trip() {
        let shape = |dim: usize| 0.25 + (dim % 7) as f32 * 0.125;

        let mut plain = Fixture::new(1, 1);
        for dim in 0..HEAD_DIM {
            plain.set(0, dim, shape(dim));
        }
        plain.weight(1.0);
        plain.rope_row(0, 0.6, 0.8);
        plain.run(0).expect("oracle");
        let want = plain.output();

        let mut cast = Fixture::new(1, 1);
        for dim in 0..HEAD_DIM {
            cast.set(0, dim, shape(dim));
        }
        cast.weight(1.0);
        cast.rope_row(0, 0.6, 0.8);
        cast.run(1).expect("oracle");
        let got = cast.output();

        assert_ne!(got, want, "cast_back must change bytes, not be a no-op");
        // The quantum is the group's, not the element's: a ue8m0 scale sets
        // 448/2^exp across the whole 32-channel block, so the rounding error of
        // a small element is bounded by the block amax, not by its own magnitude.
        // Half a step at the block top is 0.0625 * amax (e4m3 has 3 mantissa
        // bits, so the step just below 448 is 2^-3 * 448).
        for group in 0..HEAD_DIM / KV_CAST_GROUP as usize {
            let base = group * KV_CAST_GROUP as usize;
            let amax = (0..KV_CAST_GROUP as usize)
                .map(|k| bf16_value(want[base + k]).abs())
                .fold(0.0f32, f32::max);
            for k in 0..KV_CAST_GROUP as usize {
                let index = base + k;
                let (quantised, exact) = (bf16_value(got[index]), bf16_value(want[index]));
                assert!(
                    (quantised - exact).abs() <= 0.0625 * amax + 1e-6,
                    "col {index}: {quantised} is more than half an e4m3 step of the block amax                      {amax} away from {exact}"
                );
            }
        }
    }

    /// Rejection matrix: each probe fails with the named code and the message
    /// names the field, so a caller cannot discover the contract by trying.
    #[test]
    fn kv_norm_rope_rejects_a_window_it_cannot_produce() {
        let mut fx = Fixture::new(2, 4);
        fx.weight(1.0);
        fx.rope_row(0, 1.0, 0.0);
        fx.position_values = vec![0, 3];
        let probes: [(fn(&mut KvNormRopeArgs), i32, &str); 6] = [
            (|a| a.is_neox = 1, -2, "interleaved"),
            (|a| a.rope_offset = 384, -2, "rope_offset"),
            (|a| a.rope_dim = 128, -2, "rope_dim"),
            (|a| a.head_dim = 256, -2, "head_dim"),
            (|a| a.cast_back = 2, -1, "cast_back"),
            (|a| a.num_per_channels = 16, -2, "num_per_channels"),
        ];
        for (patch, code, needle) in probes {
            fx.commit();
            let ds = fx.descriptors();
            let mut out = fx.out_tensor();
            let mut args = fx.args(&ds, &mut out, 0);
            patch(&mut args);
            let err = kv_norm_rope_ref(&args).expect_err(needle);
            assert!(err.contains(&format!("status {code}")), "{needle}: {err}");
            assert!(err.contains(needle), "{needle}: {err}");
        }
        // A cast_back call must declare the group size, and a plain call must not.
        fx.commit();
        let ds = fx.descriptors();
        let mut out = fx.out_tensor();
        let mut args = fx.args(&ds, &mut out, 1);
        args.num_per_channels = 0;
        assert!(kv_norm_rope_ref(&args)
            .expect_err("group")
            .contains("num_per_channels"));
    }

    /// Layout and value gates: a padded output row, a non-dense kv last axis, a
    /// position outside the cache and a norm weight of the wrong width.
    #[test]
    fn kv_norm_rope_rejects_layout_and_value_violations() {
        let mut fx = Fixture::new(2, 4);
        fx.weight(1.0);
        fx.rope_row(0, 1.0, 0.0);
        fx.position_values = vec![0, 3];

        fx.commit();
        let ds = fx.descriptors();
        let mut padded = fx.out_tensor();
        padded.stride[0] = KV_HEAD_DIM + 8;
        let args = fx.args(&ds, &mut padded, 0);
        let err = kv_norm_rope_ref(&args).expect_err("padded out");
        assert!(err.contains("-2") && err.contains("dense"), "{err}");

        fx.commit();
        let mut ds = fx.descriptors();
        ds[0].stride[2] = 2;
        let mut out = fx.out_tensor();
        let args = fx.args(&ds, &mut out, 0);
        let err = kv_norm_rope_ref(&args).expect_err("kv last axis");
        assert!(err.contains("-2") && err.contains("kv"), "{err}");

        fx.commit();
        let positions = vec![0i32, 4];
        fx.positions.write_i32(&positions);
        let ds = fx.descriptors();
        let mut out = fx.out_tensor();
        let args = fx.args(&ds, &mut out, 0);
        let err = kv_norm_rope_ref(&args).expect_err("position out of range");
        assert!(err.contains("-1") && err.contains("position 4"), "{err}");

        fx.commit();
        let short_weight = Tensor::contiguous_1d(fx.weight.ptr(), KV_HEAD_DIM - 1, dtype::BF16);
        let ds = fx.descriptors();
        let mut out = fx.out_tensor();
        let mut args = fx.args(&ds, &mut out, 0);
        args.weight = &short_weight;
        let err = kv_norm_rope_ref(&args).expect_err("weight width");
        assert!(err.contains("-3") && err.contains("weight"), "{err}");
    }

    /// A CUDA launch cannot read device buffers (see
    /// `csrc/cuda/w4c_fused2_cuda.cu:64-67`), so the gate that the device entry
    /// runs must be descriptor-only. This test calls that shared gate with every
    /// `data` pointer replaced by address 0x10 - page zero is mapped on no
    /// platform, and 16 keeps the gate's pointer-alignment rule satisfied so the
    /// call reaches the descriptor checks: if any
    /// host-side code ever dereferences tensor data again the test process dies
    /// here, in the sandbox, instead of on the GPU host.
    ///
    /// It is the constructive gate for the device run where the
    /// shared gate scanned `positions` and the host read a `cudaMalloc` buffer.
    /// A companion probe patches a stride to prove the gate still does its work
    /// (an early-return would pass the first half of this test).
    #[test]
    fn the_shared_gate_never_reads_tensor_data() {
        let mut fx = Fixture::new(2, 4);
        fx.weight(1.0);
        fx.rope_row(0, 1.0, 0.0);
        fx.position_values = vec![0, 3];
        let mut ds = fx.descriptors();
        let mut out = fx.out_tensor();
        for tensor in ds.iter_mut().chain(core::iter::once(&mut out)) {
            tensor.data = 0x10 as *mut c_void;
        }
        // The plan grew when the decode store was added; the shim treats it as
        // opaque, so this buffer is sized to the C struct plus slack rather than
        // to a field count (an undersized plan is a memset overflow in the gate).
        let mut plan = [0u8; 128];
        let args = fx.args(&ds, &mut out, 0);
        let rc = unsafe { ffi::validate(&args, plan.as_mut_ptr().cast()) };
        assert_eq!(rc, 0, "descriptor-only gate rejected a valid call: {}", crate::last_error());

        // Still a real gate: an undense kv last axis is refused by the same call.
        ds[0].stride[2] = 2;
        let args = fx.args(&ds, &mut out, 0);
        let rc = unsafe { ffi::validate(&args, plan.as_mut_ptr().cast()) };
        assert_eq!(rc, -2, "the gate must still inspect descriptors: {}", crate::last_error());
        assert!(crate::last_error().contains("kv"), "{}", crate::last_error());
    }

    /// The point of the entry: what it writes is what the fused prefill
    /// attention's gate accepts. The gate runs before the backend, so in a mock
    /// build a well-formed call reports `-4` (no vendor backend) and a malformed
    /// one reports `-3`; the two are distinguishable, which is what makes this a
    /// gate test rather than a smoke test.
    #[test]
    fn the_fused_prefill_gate_accepts_the_kv_this_entry_writes() {
        use crate::d41f_lib::{mla_prefill_fused, MlaPrefillArgs, MLA_HEAD_DIM as ATTN_D};

        const S_Q: usize = 1;
        const S_KV: usize = 2;
        const H_Q: usize = 64;
        const N_WV_GROUP: usize = 8;
        const GROUP: usize = 8;
        const WORDS: usize = GROUP * ATTN_D as usize / 32 / 4; // 32 i32 words

        let mut fx = Fixture::new(S_KV, 1);
        for slot in 0..S_KV {
            for dim in 0..HEAD_DIM {
                fx.set(slot, dim, 0.5);
            }
        }
        fx.weight(1.0);
        fx.rope_row(0, 1.0, 0.0);
        fx.run(1).expect("oracle");
        assert_eq!(fx.output().len(), S_KV * HEAD_DIM);

        let mut q = Buf::new(S_Q * H_Q * HEAD_DIM * 2);
        let mut indices = Buf::new(S_Q * 8 * 4);
        let mut sink = Buf::new(H_Q * 4);
        let mut positions = Buf::new(S_Q * 4);
        let mut cos_sin = Buf::new(4 * ROPE_DIM * 4);
        let mut out_fp8 = Buf::new(S_Q * N_WV_GROUP * GROUP * HEAD_DIM);
        let mut out_sf = Buf::new(N_WV_GROUP * WORDS * 4 * 4);
        let mut lse = Buf::new(S_Q * H_Q * 4);
        q.write_bf16(&vec![0.0; S_Q * H_Q * HEAD_DIM]);
        indices.write_i32(&[0, 1, 0, 0, 0, 0, 0, 0]);
        sink.write_f32(&vec![0.0; H_Q]);
        positions.write_i32(&vec![0; S_Q]);
        let mut cache = vec![0.0f32; 4 * ROPE_DIM];
        for position in 0..2 {
            for j in 0..HALF {
                cache[position * ROPE_DIM + j] = 1.0;
            }
        }
        cos_sin.write_f32(&cache);
        unsafe {
            for i in 0..S_Q * N_WV_GROUP * GROUP * HEAD_DIM {
                *out_fp8.u8().add(i) = 0xCD;
            }
            for i in 0..N_WV_GROUP * WORDS * 4 {
                *out_sf.i32().add(i) = i32::MIN;
            }
            for i in 0..S_Q * H_Q {
                *lse.f32().add(i) = f32::NAN;
            }
        }

        let q_tensor = Tensor {
            data: q.ptr(),
            shape: [S_Q as i64, H_Q as i64, ATTN_D, 0],
            stride: [H_Q as i64 * ATTN_D, ATTN_D, 1, 0],
            ndim: 3,
            dtype: dtype::BF16,
        };
        let kv_tensor = fx.out_tensor();
        let indices_tensor = Tensor {
            data: indices.ptr(),
            shape: [S_Q as i64, 1, 8, 0],
            stride: [8, 8, 1, 0],
            ndim: 3,
            dtype: dtype::I32,
        };
        let sink_tensor = Tensor::contiguous_1d(sink.ptr(), H_Q as i64, dtype::F32);
        let positions_tensor = Tensor::contiguous_1d(positions.ptr(), S_Q as i64, dtype::I32);
        let cos_sin_tensor = Tensor {
            data: cos_sin.ptr(),
            shape: [4, KV_ROPE_DIM, 0, 0],
            stride: [KV_ROPE_DIM, 1, 0, 0],
            ndim: 2,
            dtype: dtype::F32,
        };
        let mut out_fp8_tensor = Tensor {
            data: out_fp8.ptr(),
            shape: [S_Q as i64, N_WV_GROUP as i64, (GROUP * HEAD_DIM) as i64, 0],
            stride: [
                (N_WV_GROUP * GROUP * HEAD_DIM) as i64,
                (GROUP * HEAD_DIM) as i64,
                1,
                0,
            ],
            ndim: 3,
            dtype: dtype::FP8_E4M3,
        };
        let mut out_sf_tensor = Tensor {
            data: out_sf.ptr(),
            shape: [S_Q as i64, N_WV_GROUP as i64, (GROUP * 4) as i64, 0],
            stride: [1, (WORDS * 4) as i64, 4, 0],
            ndim: 3,
            dtype: dtype::I32,
        };
        let mut lse_tensor = Tensor {
            data: lse.ptr(),
            shape: [S_Q as i64, H_Q as i64, 0, 0],
            stride: [H_Q as i64, 1, 0, 0],
            ndim: 2,
            dtype: dtype::F32,
        };

        let mut make = |kv: &Tensor| MlaPrefillArgs {
            q: &q_tensor,
            kv,
            indices: &indices_tensor,
            attn_sink: &sink_tensor,
            topk_length: core::ptr::null(),
            token_positions: &positions_tensor,
            cos_sin_cache: &cos_sin_tensor,
            out_fp8: &mut out_fp8_tensor,
            out_sf: &mut out_sf_tensor,
            lse: &mut lse_tensor,
            sm_scale: 1.0,
            rms_norm_eps: 1e-6,
            d_v: ATTN_D as i32,
            enable_q_norm: 1,
            is_rope_neox_style: 0,
            rope_dim: KV_ROPE_DIM as i32,
            n_wv_group: N_WV_GROUP as i32,
            num_per_channels: 32,
            use_tma_aligned_col_major_sf: 1,
            round_sf: 1,
            use_packed_ue8m0: 1,
        };

        // Positive: every gate passes, so a mock build reports only the missing
        // backend (with DS41F_WITH_VENDOR=1 the same call reaches FlashMLA).
        let accepted = make(&kv_tensor);
        match mla_prefill_fused(&accepted) {
            Ok(()) => {}
            Err(err) => assert!(
                err.contains("status -4"),
                "the kv this entry writes must pass the attention gate, got: {err}"
            ),
        }

        // Negative: the same call with a kv row stride the kernel refuses. This
        // proves the gate really inspected our tensor instead of accepting
        // anything (a vacuous fixture would report -4 both times).
        // `stride[1]` is not the probe: with h_kv == 1 the reader never uses it.
        // The row stride is what the prefill tensor map encodes as a global byte
        // stride, so an odd element stride is the layout violation it refuses
        // (kernel.cuh:1657-1661).
        let mut broken_kv = kv_tensor;
        broken_kv.stride[0] = KV_HEAD_DIM / 2 + 1;
        let refused = make(&broken_kv);
        let err = mla_prefill_fused(&refused).expect_err("an odd kv row stride must be refused");
        assert!(err.contains("status -3") && err.contains("kv"), "{err}");
    }
}

/// Device parity: the device kernel against the host oracle, byte for byte.
///
/// `#[ignore]` because the sandbox has no GPU. `ds41f_cuda_ops` because a build
/// without CUDA operators makes `d41f_kv_norm_rope` an alias of the oracle, and
/// a ref-vs-ref comparison would be a false green; the first
/// assertion checks the probe, so "the device path was active" is proven rather
/// than assumed.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::fixture::*;
    use super::*;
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
                "a previous test left CUDA error {stale} ({}): the CUDA state is sticky, so \
                 this entry cannot be blamed for the next failure",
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
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }

    fn parity(cast_back: i32) {
        drain_previous_cuda_error();
        assert_eq!(
            unsafe { ffi::device_active() },
            1,
            "the CUDA translation unit must be linked: DS41F_WITH_CUDA_OPS=1"
        );
        let n = 3usize;
        let n_pos = 4usize;
        let mut host = Fixture::new(n, n_pos);
        for token in 0..n {
            for dim in 0..HEAD_DIM {
                host.set(token, dim, 0.125 * ((token * 37 + dim * 11) % 29) as f32 - 1.5);
            }
            host.position_values[token] = (token * 3 % n_pos) as i32;
        }
        host.weight(1.0);
        for position in 0..n_pos {
            host.rope_row(position, 0.6, 0.8);
        }
        host.run(cast_back).expect("oracle");
        let want = host.output();

        // Every size below is the descriptor's own byte count (bf16 = 2 B,
        // f32 and i32 = 4 B); the prints exist so a size mistake is visible in
        // the log rather than as a crash in the next memcpy.
        println!(
            "KV_PARITY buffers n={n} n_pos={n_pos} kv={} weight={} positions={} cache={} out={}",
            n * HEAD_DIM * 2,
            HEAD_DIM * 2,
            n * 4,
            n_pos * ROPE_DIM * 4,
            n * HEAD_DIM * 2
        );
        let kv_dev = Dev::new(n * HEAD_DIM * 2);
        let weight_dev = Dev::new(HEAD_DIM * 2);
        let positions_dev = Dev::new(n * 4);
        let cache_dev = Dev::new(n_pos * ROPE_DIM * 4);
        let out_dev = Dev::new(n * HEAD_DIM * 2);
        let kv_bits: Vec<u16> = host.tokens.iter().map(|value| bf16_bits(*value)).collect();
        let weight_bits: Vec<u16> = host
            .weight_values
            .iter()
            .map(|value| bf16_bits(*value))
            .collect();
        kv_dev.put(&kv_bits);
        weight_dev.put(&weight_bits);
        positions_dev.put(&host.position_values);
        cache_dev.put(&host.cache_values);

        let kv_tensor = kv_desc(kv_dev.ptr, n);
        let weight_tensor = Tensor::contiguous_1d(weight_dev.ptr, KV_HEAD_DIM, dtype::BF16);
        let positions_tensor = Tensor::contiguous_1d(positions_dev.ptr, n as i64, dtype::I32);
        let cache_tensor = cache_desc(cache_dev.ptr, n_pos);
        let mut out_tensor = out_desc(out_dev.ptr, n);
        let args = KvNormRopeArgs {
            kv: &kv_tensor,
            weight: &weight_tensor,
            positions: &positions_tensor,
            cos_sin_cache: &cache_tensor,
            out: &mut out_tensor,
            head_dim: KV_HEAD_DIM as i32,
            rope_dim: KV_ROPE_DIM as i32,
            rope_offset: KV_ROPE_OFFSET,
            is_neox: 0,
            cast_back,
            num_per_channels: if cast_back != 0 { KV_CAST_GROUP } else { 0 },
            norm_eps: 0.0,
            cache_num_blocks: 0,
            cache_block_size: 0,
            cache_quant: core::ptr::null_mut(),
            cache_sf: core::ptr::null_mut(),
            slot_mapping: core::ptr::null(),
            out_row_offset: core::ptr::null(),
        };
        kv_norm_rope(&args).expect("device entry");
        let mut got = vec![0u16; n * HEAD_DIM];
        out_dev.get(&mut got);
        let mut differences = 0usize;
        for (index, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            if a != b {
                if differences < 8 {
                    println!(
                        "KV_PARITY cast_back={cast_back} index={index} device={a:#06x} oracle={b:#06x}"
                    );
                }
                differences += 1;
            }
        }
        println!(
            "KV_PARITY cast_back={cast_back} n={n} bytes={} diffs={differences}",
            got.len() * 2
        );
        assert_eq!(differences, 0, "cast_back={cast_back}: device and oracle must agree");
    }

    #[test]
    #[ignore = "device only: needs a B200 with DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_kv_norm_rope() {
        parity(0);
        parity(1);
    }
}

#[cfg(all(test, not(ds41f_cuda_ops)))]
mod native_mode_tests {
    use super::*;

    #[test]
    fn mode0_reproduces_legacy_and_native_or_invalid_modes_never_write() {
        let mut f=fixture::Fixture::new(2,2);
        for row in 0..2 {for col in 0..512 {f.set(row,col,0.25+(col%17) as f32/32.0);}}
        f.rope_row(0,1.0,0.0);f.commit();
        let ds=f.descriptors();let mut out=f.out_tensor();let args=f.args(&ds,&mut out,1);
        kv_norm_rope(&args).unwrap();let legacy=f.output();
        f.commit();kv_norm_rope_mode(&args,0).unwrap();assert_eq!(f.output(),legacy);
        for mode in [-1,1,2,i32::MAX] {
            f.commit();let poisoned=f.output();assert!(kv_norm_rope_mode(&args,mode).is_err());assert_eq!(f.output(),poisoned);
        }
    }
}
