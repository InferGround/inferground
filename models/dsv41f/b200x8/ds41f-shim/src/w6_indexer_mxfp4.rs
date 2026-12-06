//! The packed-MXFP4 producer the sparse indexer consumes.
//!
//! Contract and the citations for the three conventions that had to be sourced
//! (nibble order, ue8m0 bias and where the block maximum is taken, the rotary
//! window and pairing): `csrc/d41f_abi_indexer_mxfp4.h`. The short form: norm
//! (optional) -> interleaved RoPE on the trailing 64 columns (optional) -> one
//! UE8M0 exponent per 32 columns and an E2M1 cast -> two values per byte, even
//! column in the low nibble -> four scale bytes in one i32 word.
//!
//! The norm and the rope are the oracle's (`d41f_fused_transform_ref` under
//! `do_cast = none, return_bf16 = 1, bf16_stage = transform`), so this file adds
//! only the e2m1 group and the packing. Two bodies of the dispatching entry exist
//! and a build links exactly one: this reference (always compiled) and the fused
//! device kernel in `csrc/cuda/w6_indexer_mxfp4_cuda.cu`, which reproduces the
//! same expressions and is compared against this reference byte for byte by
//! `ds41f-cli/tests/indexer_parity.rs`. [`dispatch_kind`] reports which one a build
//! linked.

use ds41f_sys::abi::{dtype, Tensor};

/// `index_head_dim`; also the width the indexer scores.
pub const HEAD_DIM: i64 = 128;
/// Two E2M1 values per byte.
pub const PACKED_DIM: i64 = HEAD_DIM / 2;
/// One UE8M0 exponent per 32 columns (`FP4_INDEX_KV_FORMAT`).
pub const GROUP: i64 = 32;
/// Four scale bytes per i32 word, so one word per 128-column row.
pub const SCALE_WORDS: i64 = HEAD_DIM / 128;
/// The indexer rotates the trailing 64 columns (`index_attn.py:83`).
pub const ROPE_DIM: i64 = 64;
/// `rope_offset = head_dim - rope_dim`.
pub const ROPE_OFFSET: i64 = 64;
/// E2M1's largest finite magnitude (`FLOAT4_E2M1_MAX`, `common.py:23`).
pub const E2M1_MAX: f32 = 6.0;
/// `FP4_AMAX_MARGIN = 6 * 2^-126`, the floor an all-zero block takes
/// (`common.py:23`). 2^-126 is the smallest normal f32.
pub const AMAX_MARGIN: f32 = 6.0 * 1.1754944e-38;
/// The eight E2M1 magnitudes, sign-less code order.
pub const E2M1_MAGNITUDE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// POD mirror of `d41f_indexer_mxfp4_args`; `void *stream` is last at the ABI.
#[repr(C)]
pub struct PackArgs {
    pub x: *const Tensor,
    pub weight: *const Tensor,
    pub positions: *const Tensor,
    pub cos_sin_cache: *const Tensor,
    pub out_packed: *mut Tensor,
    pub out_sf: *mut Tensor,
    pub num_heads: i32,
    pub head_dim: i32,
    pub rope_dim: i32,
    pub rope_offset: i32,
    pub do_norm: i32,
    pub do_rope: i32,
    pub is_neox: i32,
    pub conjugate: i32,
    pub num_per_channels: i32,
    pub norm_eps: f32,
}

/// POD mirror of `d41f_indexer_mxfp4_geometry`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Geometry {
    pub n: i64,
    pub num_heads: i64,
    pub head_dim: i64,
    pub groups: i64,
    pub scale_words: i64,
    pub packed_stride: i64,
    pub sf_stride: i64,
}

mod ffi {
    use super::{Geometry, PackArgs};
    use core::ffi::c_void;

    extern "C" {
        #[link_name = "d41f_indexer_mxfp4_pack"]
        pub fn dispatch(args: *const PackArgs, stream: *mut c_void) -> i32;
        #[link_name = "d41f_indexer_mxfp4_pack_ref"]
        pub fn reference(args: *const PackArgs, stream: *mut c_void) -> i32;
        #[link_name = "d41f_indexer_mxfp4_pack_dispatch_kind"]
        pub fn dispatch_kind() -> i32;
        #[link_name = "d41f_int_indexer_mxfp4_validate"]
        pub fn validate(args: *const PackArgs, geometry: *mut Geometry) -> i32;
    }
}

fn status(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    Err(format!("{what}: status {code}: {}", crate::last_error()))
}

/// The dispatching entry under the production gate. In this build it is the
/// weak reference below.
pub fn pack(args: &PackArgs) -> Result<(), String> {
    // SAFETY: the caller keeps every descriptor and its buffer alive for the
    // call; the shim retains no pointers.
    let code = unsafe { ffi::dispatch(args, crate::stream::entry_or_refuse("dispatch")) };
    status(code, "indexer_mxfp4")
}

/// Host oracle: same body, always compiled.
pub fn pack_ref(args: &PackArgs) -> Result<(), String> {
    let code = unsafe { ffi::reference(args, crate::stream::entry_or_refuse("reference")) };
    status(code, "indexer_mxfp4 ref")
}

/// Which body of [`pack`] this build linked: the compiled device kernel or the
/// host reference. See [`crate::w6_indexer::Dispatch`] for why it matters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    /// The host reference (or the named refusal a device build without the
    /// translation unit returns). Its operands must be host memory.
    HostOracle,
    /// The compiled kernel. Its operands must be device memory.
    CompiledKernel,
}

/// Reads the linked dispatch body.
pub fn dispatch_kind() -> Dispatch {
    // SAFETY: the shim exports this symbol in every build; it returns a constant.
    match unsafe { ffi::dispatch_kind() } {
        1 => Dispatch::CompiledKernel,
        _ => Dispatch::HostOracle,
    }
}

/// Geometry gate: descriptors and fixed scalars only, no device, no tensor data.
pub fn validate(args: &PackArgs) -> Result<Geometry, String> {
    let mut geometry = Geometry::default();
    let code = unsafe { ffi::validate(args, &mut geometry) };
    status(code, "indexer_mxfp4 validate")?;
    Ok(geometry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::w4c_fused2::{
        fused_transform, CastInputs, FusedTransformInputs, FusedTransformOutputs, Positions,
        RopeInputs, CAST_FMT_E4M3, SF_FORMAT_UE8M0,
    };

    /// One call's descriptors plus the buffers they point at.
    struct Call {
        tensors: Vec<Tensor>,
        args: PackArgs,
    }

    struct Fixture {
        n: i64,
        heads: i64,
        do_norm: i32,
        do_rope: i32,
        x: Vec<u16>,
        weight: Vec<u16>,
        positions: Vec<i32>,
        cache: Vec<f32>,
        packed: Vec<u8>,
        sf: Vec<i32>,
    }

    impl Fixture {
        fn new(n: i64, heads: i64, do_norm: i32, do_rope: i32) -> Fixture {
            Fixture {
                n,
                heads,
                do_norm,
                do_rope,
                x: vec![0u16; (n * heads * HEAD_DIM) as usize],
                weight: vec![bf16_bits(1.0); HEAD_DIM as usize],
                positions: vec![0; n as usize],
                // Two cache rows: cos in the first 32 columns, sin in the next 32.
                cache: vec![0.0f32; (2 * ROPE_DIM) as usize],
                packed: vec![0xAAu8; (n * heads * PACKED_DIM) as usize],
                sf: vec![i32::MIN; (n * heads * SCALE_WORDS) as usize],
            }
        }

        /// Identity rotation: cos = 1, sin = 0 on every row.
        fn identity_rope(&mut self) {
            for row in 0..2usize {
                for j in 0..(ROPE_DIM as usize / 2) {
                    self.cache[row * ROPE_DIM as usize + j] = 1.0;
                    self.cache[row * ROPE_DIM as usize + 32 + j] = 0.0;
                }
            }
        }

        /// Quarter turn on every pair: (x0, x1) -> (-x1, x0).
        fn quarter_turn_rope(&mut self) {
            for row in 0..2usize {
                for j in 0..(ROPE_DIM as usize / 2) {
                    self.cache[row * ROPE_DIM as usize + j] = 0.0;
                    self.cache[row * ROPE_DIM as usize + 32 + j] = 1.0;
                }
            }
        }

        fn set(&mut self, token: i64, head: i64, column: i64, value: f32) {
            let index = ((token * self.heads + head) * HEAD_DIM + column) as usize;
            self.x[index] = bf16_bits(value);
        }

        fn call(&mut self) -> Call {
            let mut tensors = Vec::with_capacity(6);
            tensors.push(Tensor::contiguous(
                self.x.as_mut_ptr().cast(),
                &[self.n, self.heads, HEAD_DIM],
                dtype::BF16,
            ));
            tensors.push(Tensor::contiguous_1d(
                self.weight.as_mut_ptr().cast(),
                HEAD_DIM,
                dtype::BF16,
            ));
            tensors.push(Tensor::contiguous_1d(
                self.positions.as_mut_ptr().cast(),
                self.n,
                dtype::I32,
            ));
            tensors.push(Tensor::contiguous(
                self.cache.as_mut_ptr().cast(),
                &[2, ROPE_DIM],
                dtype::F32,
            ));
            tensors.push(Tensor::contiguous(
                self.packed.as_mut_ptr().cast(),
                &[self.n, self.heads, PACKED_DIM],
                dtype::U8,
            ));
            tensors.push(Tensor::contiguous(
                self.sf.as_mut_ptr().cast(),
                &[self.n, self.heads, SCALE_WORDS],
                dtype::I32,
            ));
            let base = tensors.as_ptr();
            let args = PackArgs {
                x: unsafe { base.add(0) },
                weight: if self.do_norm != 0 {
                    unsafe { base.add(1) }
                } else {
                    core::ptr::null()
                },
                positions: if self.do_rope != 0 {
                    unsafe { base.add(2) }
                } else {
                    core::ptr::null()
                },
                cos_sin_cache: if self.do_rope != 0 {
                    unsafe { base.add(3) }
                } else {
                    core::ptr::null()
                },
                out_packed: unsafe { tensors.as_mut_ptr().add(4) },
                out_sf: unsafe { tensors.as_mut_ptr().add(5) },
                num_heads: self.heads as i32,
                head_dim: HEAD_DIM as i32,
                rope_dim: ROPE_DIM as i32,
                rope_offset: ROPE_OFFSET as i32,
                do_norm: self.do_norm,
                do_rope: self.do_rope,
                is_neox: 0,
                conjugate: 0,
                num_per_channels: GROUP as i32,
                norm_eps: 0.0,
            };
            Call { tensors, args }
        }
    }

    /// Round-to-nearest-even bf16 bits, the shim's `f32_to_bf16`.
    fn bf16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        if (bits & 0x7F80_0000u32) == 0x7F80_0000u32 {
            return (bits >> 16) as u16;
        }
        let lsb = (bits >> 16) & 1;
        ((bits + 0x7FFF + lsb) >> 16) as u16
    }

    fn bf16_value(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    /// Sign-less E2M1 code of one packed column.
    fn code(packed: &[u8], column: usize) -> u8 {
        let byte = packed[column / 2];
        if column % 2 == 0 {
            byte & 0x0F
        } else {
            byte >> 4
        }
    }

    /// E2M1 code -> f32, -0.0 included.
    fn e2m1_value(signless: u8) -> f32 {
        E2M1_MAGNITUDE[(signless & 0x7) as usize]
    }

    fn sf_byte(word: i32, group: usize) -> u8 {
        ((word as u32 >> (8 * group)) & 0xFF) as u8
    }

    fn sf_scale(byte: u8) -> f32 {
        // 2^(byte - 127); 0xFF is NaN and this entry never writes it.
        f32::from_bits(((byte as u32) << 23) & 0x7F80_0000)
    }

    /// E4M3 byte -> f32 (`f32_to_fp8_e4m3`'s decode, the fused-transform oracle's format).
    fn e4m3_value(byte: u8) -> f32 {
        let exponent = (byte >> 3) & 0x0F;
        let mantissa = (byte & 0x07) as f32;
        let magnitude = if exponent == 0 {
            mantissa * f32::from_bits(0x3A00_0000) // 2^-9
        } else {
            (1.0 + mantissa / 8.0) * f32::from_bits(((exponent as u32) + 120) << 23)
        };
        if (byte & 0x80) != 0 {
            -magnitude
        } else {
            magnitude
        }
    }

    fn dequantized(packed: &[u8], sf: i32) -> Vec<f32> {
        (0..HEAD_DIM as usize)
            .map(|column| {
                let signless = code(packed, column);
                let magnitude = e2m1_value(signless);
                let value = if (signless & 0x8) != 0 {
                    -magnitude
                } else {
                    magnitude
                };
                value * sf_scale(sf_byte(sf, column / 32))
            })
            .collect()
    }

    /// See `w6_indexer::tests::a_host_build_links_the_reference`: the host build's
    /// only legal body is the reference, which reads host memory.
    #[test]
    #[cfg(not(ds41f_cuda_ops))]
    fn a_host_build_links_the_reference() {
        assert_eq!(
            dispatch_kind(),
            Dispatch::HostOracle,
            "a build without the CUDA operators must link the host reference"
        );
    }

    #[test]
    fn hand_computable_packing_of_the_largest_value_the_subnormal_and_zeros() {
        // One k-shaped row (num_heads 1), no norm, no rope: a pure cast, so the
        // codes below are the whole of the arithmetic. Group 0's maximum is
        // exactly 6.0, so its exponent is ceil(log2(6/6)) = 0 and the multiplier
        // is 1: the stored codes are the hand table.
        let mut fixture = Fixture::new(1, 1, 0, 0);
        fixture.set(0, 0, 0, 5.9); // > 5.0 midpoint -> 6.0, code 7 (the largest E2M1)
        fixture.set(0, 0, 1, 0.3); // subnormal branch -> 0.5, code 1
        fixture.set(0, 0, 2, -0.1); // rounds to zero, sign kept -> code 0x8 (-0.0)
        fixture.set(0, 0, 3, 0.75); // tie 0.5/1.0 -> even code 2 (1.0)
        fixture.set(0, 0, 4, 5.0); // tie 4.0/6.0 -> even code 6 (4.0)
        fixture.set(0, 0, 5, 0.25); // tie 0/0.5 -> even code 0 (0.0)
        fixture.set(0, 0, 6, 6.0); // exactly the maximum, code 7
        fixture.set(0, 0, 7, -6.0); // negative maximum, code 0xF
        let call = fixture.call();

        pack_ref(&call.args).expect("hand fixture is accepted");

        // Even column in the low nibble: 0x17 is (col0 = 7, col1 = 1).
        assert_eq!(fixture.packed[0], 0x17);
        assert_eq!(fixture.packed[1], 0x28, "col2 = 0x8 (-0.0), col3 = 0x2 (1.0)");
        assert_eq!(fixture.packed[2], 0x06, "col4 = 6 (4.0), col5 = 0 (0.0)");
        assert_eq!(fixture.packed[3], 0xF7, "col6 = 7 (6.0), col7 = 0xF (-6.0)");
        assert!(
            fixture.packed[4..16].iter().all(|byte| *byte == 0),
            "the rest of group 0 is +0"
        );

        // Group 0 is 6.0 -> byte 127; groups 1..3 are all zeros and take the
        // amax margin 6*2^-126, i.e. exponent -126 -> byte 1, not 0.
        assert_eq!(fixture.sf[0], 0x0101_017F);

        // The dequantised round trip, hand-computed: the scale is exactly 1.
        assert_eq!(
            sf_byte(fixture.sf[0], 1),
            1,
            "an all-zero group takes the margin {AMAX_MARGIN:e} -> exponent -126"
        );

        let values = dequantized(&fixture.packed, fixture.sf[0]);
        assert_eq!(values[0], E2M1_MAX);
        assert_eq!(values[1], 0.5);
        assert_eq!(values[2], 0.0);
        assert_eq!(values[3], 1.0);
        assert_eq!(values[4], 4.0);
        assert_eq!(values[5], 0.0);
        assert_eq!(values[6], 6.0);
        assert_eq!(values[7], -6.0);
    }

    #[test]
    fn the_block_maximum_rounds_up_to_a_power_of_two() {
        // exp = ceil(log2(amax / 6)), byte = exp + 127 (bias 127). Each case is a
        // one-value group, so amax is that value.
        let cases: [(f32, u8, u8); 5] = [
            // amax, expected ue8m0 byte, expected stored code for the amax column
            (6.0, 127, 7),  // 6/6 = 1 = 2^0 exactly -> stays at exponent 0
            (6.5, 128, 5),  // 6.5/6 = 1.083 -> ceil -> 1, multiplier 1/2: 3.25 -> 3.0
            (12.0, 128, 7), // 12/6 = 2 = 2^1 exactly
            (12.5, 129, 5), // 12.5/6 = 2.083 -> 2, multiplier 1/4: 3.125 -> 3.0
            (3.0, 126, 7),  // 3/6 = 0.5 = 2^-1 exactly, multiplier 2: 6.0
        ];
        for (amax, expected_byte, expected_code) in cases {
            let mut fixture = Fixture::new(1, 1, 0, 0);
            fixture.set(0, 0, 0, amax);
            let call = fixture.call();
            pack_ref(&call.args).expect("one-value group");
            assert_eq!(
                sf_byte(fixture.sf[0], 0),
                expected_byte,
                "amax {amax} must round the exponent up to a power of two"
            );
            assert_eq!(code(&fixture.packed, 0), expected_code, "amax {amax}");
            // The scale alone recovers the value up to the E2M1 grid.
            let recovered =
                e2m1_value(expected_code) * sf_scale(sf_byte(fixture.sf[0], 0));
            assert!(
                (recovered - amax).abs() <= amax / 8.0 + 1e-6,
                "amax {amax} recovered as {recovered}"
            );
        }
    }

    #[test]
    fn e2m1_and_e4m3_disagree_only_where_the_e2m1_grid_ends() {
        // The same 128-column row cast both ways: this entry, and the fused
        // transform's e4m3/ue8m0 cast that the fp8 path uses. Both normalise the block to
        // their own maximum (6 vs 448), so the two quantisers differ only in
        // their grid -- which is exactly what a format-distinguishing negative
        // has to isolate.
        let mut fixture = Fixture::new(1, 1, 0, 0);
        fixture.identity_rope();
        // Group 0 has amax 6.0 (exponent 0, multiplier 1) and three columns on
        // the E2M1 grid, plus one below its smallest representable magnitude.
        fixture.set(0, 0, 0, 6.0);
        fixture.set(0, 0, 1, 2.0);
        fixture.set(0, 0, 2, 5.5); // > the 5.0 midpoint to 6.0
        fixture.set(0, 0, 3, 0.1); // <= 0.25 -> E2M1 zero
        let call = fixture.call();
        pack_ref(&call.args).expect("same input through the e2m1 entry");

        // The e4m3 view of the same row, through the fused-transform entry. `0.0` filler
        // keeps the other 124 columns identical in both casts.
        let mut e4m3_quant = vec![0u8; HEAD_DIM as usize];
        let mut e4m3_sf = vec![0u8; 4];
        // The kernel's two views of one cache: `sin` starts 32 floats into
        // `cos`, and `cos_sin_stride` is the whole 64-float row. A wrapper-side
        // length rule turns that into `2 + (len - half) / stride` rows, so the
        // views are (96, 96) floats for two cache rows.
        let mut padded = fixture.cache.clone();
        padded.resize(fixture.cache.len() + 32, 0.0);
        let cos = &padded[..96];
        let sin = &padded[32..128];
        fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: HEAD_DIM as usize,
                x: &fixture.x,
                x_stride_n: HEAD_DIM as usize,
                x_stride_h: HEAD_DIM as usize,
                norm: None,
                rope: Some(RopeInputs {
                    positions: Positions::I32(&fixture.positions),
                    cos,
                    sin,
                    cos_sin_stride: ROPE_DIM as usize,
                    rotary_dim: ROPE_DIM as usize,
                    rope_offset: ROPE_OFFSET as usize,
                    is_neox: false,
                    conjugate: false,
                }),
                hadamard_scale: None,
                cast: Some(CastInputs {
                    fmt: CAST_FMT_E4M3,
                    num_per_channels: GROUP as usize,
                    round_sf: true,
                    sf_format: SF_FORMAT_UE8M0,
                }),
                bf16_stage: 1,
                small_batch: false,
                cache: None,
            },
            FusedTransformOutputs {
                out_bf16: None,
                out_quant: Some(&mut e4m3_quant),
                out_sf: Some(&mut e4m3_sf),
            },
        )
        .expect("the e4m3 cast accepts the same row");

        let e2m1 = dequantized(&fixture.packed, fixture.sf[0]);
        let e4m3: Vec<f32> = (0..HEAD_DIM as usize)
            .map(|column| {
                e4m3_value(e4m3_quant[column]) * sf_scale(e4m3_sf[column / 32])
            })
            .collect();

        // On the grid both casts are exact, so the two entries are the same
        // pipeline with a different quantiser.
        assert_eq!(e2m1[0], 6.0);
        assert!((e4m3[0] - 6.0).abs() < 1e-6, "e4m3 {}", e4m3[0]);
        assert_eq!(e2m1[1], 2.0);
        assert!((e4m3[1] - 2.0).abs() < 1e-6, "e4m3 {}", e4m3[1]);
        for column in 4..HEAD_DIM as usize {
            assert_eq!(e2m1[column], 0.0);
            assert_eq!(e4m3[column], 0.0);
        }

        // 0.1 is below E2M1's smallest magnitude for this block (0.5 * 2^0), so
        // it flushes; e4m3's grid extends into the subnormal range and keeps it.
        assert_eq!(code(&fixture.packed, 3), 0, "0.1 must flush to E2M1 zero");
        assert!(
            (e4m3[3] - 0.1).abs() < 0.01,
            "e4m3 keeps 0.1 as {}, so the two casts differ",
            e4m3[3]
        );
        assert!(e4m3[3] > 0.05, "the difference is not a rounding ulp");

        // 5.5 sits above the 4.0/6.0 midpoint: E2M1 stores 6.0 where e4m3 stores
        // 5.5 exactly, so the E2M1 grid also ends differently at the top.
        assert_eq!(code(&fixture.packed, 2), 7);
        assert_eq!(e2m1[2], 6.0);
        assert!((e4m3[2] - 5.5).abs() < 1e-6, "e4m3 {}", e4m3[2]);
        assert!(
            (e2m1[2] - e4m3[2]).abs() > 0.4,
            "the two formats must disagree where E2M1's grid ends"
        );
    }

    #[test]
    fn the_rope_runs_before_the_cast_with_the_interleaved_pairing() {
        // A quarter turn on every pair, (x0, x1) -> (-x1, x0). Only column 64
        // (the first column of the rope window) is non-zero and only column 65
        // pairs with it; if the pairing were neox (64, 96) or the rotation ran
        // after the cast, the bytes below cannot come out.
        let mut fixture = Fixture::new(1, 1, 0, 1);
        fixture.quarter_turn_rope();
        fixture.set(0, 0, 64, 0.5);
        fixture.set(0, 0, 65, 1.0);
        let call = fixture.call();
        pack_ref(&call.args).expect("rope window fixture");

        // Group 2 (columns 64..96) has amax 1.0 -> exponent ceil(log2(1/6)) = -2,
        // byte 125, multiplier 4. The quarter turn maps the pair (0.5, 1.0) to
        // (-1.0, 0.5), so the codes are 0xE (-4.0) and 4 (2.0).
        assert_eq!(sf_byte(fixture.sf[0], 2), 125);
        assert_eq!(code(&fixture.packed, 64), 0xE, "y0 = -(x1) = -1.0 -> -4.0");
        assert_eq!(code(&fixture.packed, 65), 4, "y1 = x0 = 0.5 -> 2.0");
        // Everything outside the window and the rest of group 2 stays +0, so the
        // interleaved partner of column 64 is 65, not 96.
        assert_eq!(code(&fixture.packed, 96), 0);
        assert_eq!(code(&fixture.packed, 0), 0);
        for column in 0..64 {
            assert_eq!(code(&fixture.packed, column), 0, "column {column}");
        }
        for column in 66..HEAD_DIM as usize {
            assert_eq!(code(&fixture.packed, column), 0, "column {column}");
        }

        // The same input under the neox pairing would rotate (64, 96): column 96
        // is +0 and column 64 keeps 0.5, so the stored bytes differ. The entry
        // refuses that convention by name instead of computing it.
        let mut neox = Fixture::new(1, 1, 0, 1);
        neox.quarter_turn_rope();
        neox.set(0, 0, 64, 0.5);
        let mut call = neox.call();
        call.args.is_neox = 1;
        let error = pack_ref(&call.args).expect_err("neox is not this model's convention");
        assert!(error.contains("interleaved"), "{error}");
        assert_eq!(
            neox.packed,
            vec![0xAA; PACKED_DIM as usize],
            "a rejected call writes nothing"
        );
    }

    #[test]
    fn the_normalised_row_reaches_the_cast_through_the_w4c_oracle() {
        // norm on, rope on, weight 0.5 and every column 2.0 with eps 0: the mean
        // square is 4, rstd is exactly 0.5, so every normed column is
        // 2.0 * 0.5 * 0.5 = 0.5 and the identity rope leaves it there. Every
        // group then has amax 0.5: exponent ceil(log2(0.5/6)) = -3, byte 124,
        // multiplier 8, 0.5*8 = 4.0 -> code 6 in every nibble.
        let mut fixture = Fixture::new(2, 1, 1, 1);
        fixture.identity_rope();
        fixture.weight = vec![bf16_bits(0.5); HEAD_DIM as usize];
        for token in 0..2 {
            for column in 0..HEAD_DIM {
                fixture.set(token, 0, column, 2.0);
            }
        }
        let call = fixture.call();
        pack_ref(&call.args).expect("norm + rope fixture");

        for token in 0..2 {
            assert_eq!(
                fixture.sf[token as usize], 0x7C7C_7C7C,
                "four groups of amax 0.5 -> exponent -3 -> byte 124"
            );
            let base = (token * PACKED_DIM) as usize;
            assert!(
                fixture.packed[base..base + PACKED_DIM as usize]
                    .iter()
                    .all(|byte| *byte == 0x66),
                "token {token}: 4.0 is code 6 in both nibbles"
            );
        }

        // A position past the cache is a value rejection and names the row.
        let mut bad = Fixture::new(1, 1, 0, 1);
        bad.identity_rope();
        bad.positions[0] = 2;
        let call = bad.call();
        let error = pack_ref(&call.args).expect_err("position 2 with a 2-row cache");
        assert!(error.contains("position 2"), "{error}");
    }

    #[test]
    fn the_packed_operands_feed_the_indexer_end_to_end() {
        // The point of this entry: its bytes are the operands `d41f_indexer`
        // reads. One query, one key, all columns 1.0, 32 heads for q and one for
        // k. Each group has amax 1.0 -> exponent -2 -> byte 125, multiplier 4,
        // 1.0 * 4 = 4.0 -> code 6; dequantised 4.0 * 0.25 = 1.0 exactly. The
        // indexer's dot is therefore 128 * 1 = 128 per head, the folded weight
        // is 0.5 * (1/64), so the score is 32 * 128 * 0.5 / 64 = 32.
        let mut q = Fixture::new(1, 32, 0, 0);
        for head in 0..32 {
            for column in 0..HEAD_DIM {
                q.set(0, head, column, 1.0);
            }
        }
        let q_call = q.call();
        pack(&q_call.args).expect("q operands");

        let mut k = Fixture::new(1, 1, 0, 0);
        for column in 0..HEAD_DIM {
            k.set(0, 0, column, 1.0);
        }
        let k_call = k.call();
        pack(&k_call.args).expect("k operands");

        // The indexer reads q as [s_q, 32, 64] u8 and k as [s_kv, 64] u8; both
        // are the same bytes as the 3-D descriptors this entry wrote.
        let mut q_tensor = Tensor::contiguous(
            q.packed.as_mut_ptr().cast(),
            &[1, 32, PACKED_DIM],
            dtype::U8,
        );
        let mut q_sf_tensor =
            Tensor::contiguous(q.sf.as_mut_ptr().cast(), &[1, 32], dtype::I32);
        let mut k_tensor =
            Tensor::contiguous(k.packed.as_mut_ptr().cast(), &[1, PACKED_DIM], dtype::U8);
        let mut k_sf_tensor = Tensor::contiguous_1d(k.sf.as_mut_ptr().cast(), 1, dtype::I32);
        let mut weights = vec![bf16_bits(0.5); 32];
        let mut weights_tensor =
            Tensor::contiguous(weights.as_mut_ptr().cast(), &[1, 32], dtype::BF16);
        let mut start = vec![0i32];
        let mut start_tensor = Tensor::contiguous_1d(start.as_mut_ptr().cast(), 1, dtype::I32);
        let mut end = vec![1i32];
        let mut end_tensor = Tensor::contiguous_1d(end.as_mut_ptr().cast(), 1, dtype::I32);
        let mut scores = vec![0u16; 1];
        let mut scores_tensor =
            Tensor::contiguous(scores.as_mut_ptr().cast(), &[1, 1], dtype::BF16);
        let mut topk = vec![i32::MIN; 1];
        let mut topk_tensor = Tensor::contiguous(topk.as_mut_ptr().cast(), &[1, 1], dtype::I32);

        let args = crate::w6_indexer::IndexerArgs {
            q: &mut q_tensor,
            q_sf: &mut q_sf_tensor,
            k: &mut k_tensor,
            k_sf: &mut k_sf_tensor,
            weights: &mut weights_tensor,
            cu_seq_len_k_start: &mut start_tensor,
            cu_seq_len_k_end: &mut end_tensor,
            scores: &mut scores_tensor,
            topk_indices: &mut topk_tensor,
            top_k: 1,
            softmax_scale: crate::w6_indexer::SOFTMAX_SCALE,
            head_scale: crate::w6_indexer::HEAD_SCALE,
        };
        crate::w6_indexer::indexer_ref(&args).expect("the indexer consumes the pack");
        assert_eq!(scores[0], bf16_bits(32.0), "score = 32 * 128 * 0.5/64");
        assert_eq!(topk[0], 0);
    }

    #[test]
    fn the_geometry_gate_runs_without_a_device() {
        let mut fixture = Fixture::new(3, 32, 1, 1);
        fixture.identity_rope();
        let call = fixture.call();
        let geometry = validate(&call.args).expect("descriptors only");
        assert_eq!(
            geometry,
            Geometry {
                n: 3,
                num_heads: 32,
                head_dim: HEAD_DIM,
                groups: 4,
                scale_words: SCALE_WORDS,
                packed_stride: 32 * PACKED_DIM,
                sf_stride: 32,
            }
        );

        // The gate reads no tensor data: an x full of signalling NaNs still
        // resolves a geometry, and only the reference rejects the values.
        let mut nan = Fixture::new(1, 1, 0, 0);
        nan.x = vec![0x7F80u16; HEAD_DIM as usize];
        let call = nan.call();
        validate(&call.args).expect("the gate is descriptor-only");
        let error = pack_ref(&call.args).expect_err("inf is not a block maximum");
        assert!(error.contains("not finite"), "{error}");

        let mut bad = Fixture::new(1, 1, 0, 0);
        let mut call = bad.call();
        call.tensors[4].shape[2] = PACKED_DIM / 2;
        let error = validate(&call.args).expect_err("packed width must be head_dim/2");
        assert!(error.contains("out_packed shape"), "{error}");
    }

    #[test]
    fn the_rejection_matrix_is_named() {
        // A null args pointer is the one case with no fixture.
        let code_value = unsafe { ffi::dispatch(core::ptr::null(), core::ptr::null_mut()) };
        assert_eq!(code_value, ds41f_sys::abi::status::ERR_INVALID);
        assert!(crate::last_error().contains("args is null"));

        let cases: Vec<(&str, Box<dyn Fn(&mut Call)>)> = vec![
            ("x dtype", Box::new(|call| call.tensors[0].dtype = dtype::F32)),
            ("x ndim", Box::new(|call| call.tensors[0].ndim = 2)),
            (
                "x head stride",
                Box::new(|call| call.tensors[0].stride[1] = HEAD_DIM / 2),
            ),
            (
                "x row stride alignment",
                Box::new(|call| call.tensors[0].stride[0] = HEAD_DIM + 1),
            ),
            ("weight dtype", Box::new(|call| call.tensors[1].dtype = dtype::F32)),
            (
                "weight extent",
                Box::new(|call| call.tensors[1].shape[0] = HEAD_DIM - 1),
            ),
            (
                "positions dtype",
                Box::new(|call| call.tensors[2].dtype = dtype::F32),
            ),
            (
                "positions extent",
                Box::new(|call| call.tensors[2].shape[0] = 0),
            ),
            (
                "cache width",
                Box::new(|call| call.tensors[3].shape[1] = ROPE_DIM / 2),
            ),
            (
                "out_packed dtype",
                Box::new(|call| call.tensors[4].dtype = dtype::BF16),
            ),
            (
                "out_packed inner stride",
                Box::new(|call| call.tensors[4].stride[2] = 2),
            ),
            (
                "out_packed head stride",
                Box::new(|call| call.tensors[4].stride[1] = PACKED_DIM / 2),
            ),
            (
                "out_sf dtype",
                Box::new(|call| call.tensors[5].dtype = dtype::U8),
            ),
            (
                "out_sf width",
                Box::new(|call| call.tensors[5].shape[2] = 2),
            ),
            (
                "out_sf inner stride",
                Box::new(|call| call.tensors[5].stride[2] = 2),
            ),
        ];
        for (name, mutate) in cases {
            let mut fixture = Fixture::new(2, 4, 1, 1);
            fixture.identity_rope();
            let mut call = fixture.call();
            mutate(&mut call);
            let error = validate(&call.args).expect_err(name);
            assert!(!error.is_empty(), "{name}: a rejection must be named");
        }

        // Fixed factory scalars, each rejected with the field in the message.
        let scalars: Vec<(&str, Box<dyn Fn(&mut PackArgs)>, &str)> = vec![
            (
                "head_dim",
                Box::new(|args| args.head_dim = 512),
                "head_dim",
            ),
            (
                "num_per_channels",
                Box::new(|args| args.num_per_channels = 16),
                "num_per_channels",
            ),
            (
                "rope_dim",
                Box::new(|args| args.rope_dim = 128),
                "rope window",
            ),
            (
                "rope_offset",
                Box::new(|args| args.rope_offset = 448),
                "rope window",
            ),
            (
                "is_neox",
                Box::new(|args| args.is_neox = 1),
                "interleaved",
            ),
            (
                "conjugate",
                Box::new(|args| args.conjugate = 1),
                "conjugate",
            ),
            ("do_norm", Box::new(|args| args.do_norm = 2), "do_norm"),
            (
                "num_heads",
                Box::new(|args| args.num_heads = 0),
                "num_heads",
            ),
            (
                "norm_eps negative",
                Box::new(|args| args.norm_eps = -1.0),
                "norm_eps",
            ),
            (
                "norm_eps NaN",
                Box::new(|args| args.norm_eps = f32::NAN),
                "norm_eps",
            ),
        ];
        for (name, mutate, needle) in scalars {
            let mut fixture = Fixture::new(1, 1, 1, 1);
            fixture.identity_rope();
            let mut call = fixture.call();
            mutate(&mut call.args);
            let error = validate(&call.args).expect_err(name);
            assert!(error.contains(needle), "{name}: {error}");
        }
    }
}
