//! The acceptance test for the indexer's device translation units: the two
//! entries must reproduce the host oracle **exactly** on the operands the decode
//! path produces, including the padded tail of the selection.
//!
//! Why this is not a tolerance test
//! --------------------------------
//! The oracle (csrc/w6_indexer_ops.cpp, csrc/w6_indexer_mxfp4_ops.cpp) is the
//! written definition of both entries, and the device bodies were written to
//! reproduce its rounding sequence: double accumulation with `__dadd_rn` /
//! `__dmul_rn` in the oracle's order, one f32 then one bf16 rounding, the
//! RMSNorm tree shape, `1.0f / sqrtf`, and the oracle's integer bf16 / E2M1
//! conversions. That argument is only worth what a measurement makes it worth, so
//! the count of differing elements and the maximum difference are printed for
//! every shape and asserted to be zero.
//!
//! A third arm, computed in Rust
//! -----------------------------
//! `reference_scores` recomputes the score matrix from the packed bytes in f64
//! with the documented order. If the oracle and this arm disagree, the oracle is
//! not the arithmetic this port believes it is (FMA contraction in the oracle's
//! double loop is the likely cause), and that is a finding rather than a device
//! problem. It is asserted separately so it cannot mask the primary comparison.
//!
//! What the score comparison cannot see, and the three gates that close it
//! -----------------------------------------------------------------------
//! Every fixture above runs `start = 0, end = s_kv`, which production never does
//! (the compressed-KV capacity is 528 rows and a decode step keeps ~515 of them
//! live), and every assertion is made on the bf16 score, which sits two roundings
//! behind the kernel's accumulator: f64 -> f32 -> bf16. A changed reduction order
//! -- a reversed dot loop, a pairwise or vectorised tree -- moves the double by
//! ~2^-52 relative and the bf16 by nothing, so three gates were added for it:
//! `indexer_range_gate` for the masked tail (`end < s_kv`, `end <= start`, and a
//! malformed range), `indexer_capacity_gate` for the production capacity (528)
//! and an odd size (601) that leaves the last block partly filled, and
//! `indexer_reduction_order_gate`, which compares the accumulator itself at 53
//! bits because the score matrix cannot. The kernel exposes that accumulator
//! through the test-only `d41f_indexer_score_totals` entry.
//!
//! It needs a device and the CUDA-ops build, so it is `#[ignore]`:
//!
//! ```text
//! cargo test --release -p ds41f-cli --features cuda-ops,cuda-mem \
//!     --test indexer_parity -- --ignored --nocapture
//! ```
//!
//! A green run with the host oracle in place is impossible by construction: the
//! first assertion is that both dispatch probes answer 1 (the compiled launcher),
//! which only a build with csrc/cuda/w6_indexer*.cu can do.

#![cfg(feature = "cuda-ops")]

use ds41f_shim::w6_indexer::{self, IndexerArgs};
use ds41f_shim::w6_indexer_mxfp4::{self, PackArgs};
use ds41f_sys::abi::{dtype, Tensor};
use std::ffi::c_void;

const NUM_HEADS: i64 = 32;
const HEAD_DIM: i64 = 128;
const PACKED_DIM: i64 = 64;
const TOP_K: i64 = 512;
const SOFTMAX_SCALE: f32 = 0.088_388_346;
const HEAD_SCALE: f32 = 0.176_776_69;
/// The masked-column fill, `-inf` in bf16, mirrored from the kernel's
/// `kNegInfBits` and `ds41f_shim::w6_indexer::NEG_INF_BITS`.
const NEG_INF_BITS: u16 = 0xFF80;
/// Written into `scores` before a call. A bf16 NaN pattern: no finite total
/// produces it, so "the entry never wrote this column" is distinguishable from
/// "the entry wrote the -inf fill".
const POISON_SCORE: u16 = 0xFFFF;
/// Written into the accumulator dump before a call, for the same reason at f64
/// granularity: 64 set bits are a NaN, and no accumulator value can be one.
const POISON_TOTAL: u64 = 0xFFFF_FFFF_FFFF_FFFF;

// ---------------------------------------------------------------------------
// device memory (the entries themselves are the shim's wrappers, so the test
// exercises the same Rust face the driver calls)
// ---------------------------------------------------------------------------

extern "C" {
    /// Test-only: the score kernel's double accumulator, before the f32 and bf16
    /// roundings. Defined in `csrc/cuda/w6_indexer_cuda.cu`; it takes the same
    /// descriptor tuple and runs the same shared gate as the production entry, and
    /// leaves the buffer untouched outside `[start, end)`.
    fn d41f_indexer_score_totals(
        args: *const IndexerArgs,
        totals: *mut f64,
        stream: *mut c_void,
    ) -> i32;
    fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
    fn cudaFree(ptr: *mut c_void) -> i32;
    fn cudaDeviceSynchronize() -> i32;
    fn cudaGetLastError() -> i32;
}

const H2D: i32 = 1;
const D2H: i32 = 2;

// ---------------------------------------------------------------------------
// device memory
// ---------------------------------------------------------------------------

struct Dev {
    ptr: *mut c_void,
    bytes: usize,
}

impl Dev {
    fn new(bytes: usize) -> Dev {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let code = unsafe { cudaMalloc(&mut ptr, bytes) };
        assert_eq!(code, 0, "cudaMalloc {bytes} B: {code}");
        Dev { ptr, bytes }
    }

    fn put<T: Copy>(&self, values: &[T]) {
        assert_eq!(std::mem::size_of_val(values), self.bytes, "H2D size");
        let code = unsafe { cudaMemcpy(self.ptr, values.as_ptr().cast(), self.bytes, H2D) };
        assert_eq!(code, 0, "H2D {code}");
    }

    fn get<T: Copy>(&self, values: &mut [T]) {
        let code = unsafe { cudaDeviceSynchronize() };
        assert_eq!(code, 0, "cudaDeviceSynchronize {code}: {}", unsafe {
            cudaGetLastError()
        });
        assert_eq!(std::mem::size_of_val(values), self.bytes, "D2H size");
        let code = unsafe { cudaMemcpy(values.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) };
        assert_eq!(code, 0, "D2H {code}");
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        unsafe { cudaFree(self.ptr) };
    }
}

/// A descriptor over `bytes` elements, contiguous row-major.
fn tensor(data: *mut c_void, shape: &[i64], dt: i32) -> Tensor {
    let mut descriptor = Tensor {
        data,
        dtype: dt,
        ndim: shape.len() as i32,
        shape: [0; 4],
        stride: [0; 4],
    };
    let mut stride = 1i64;
    for axis in (0..shape.len()).rev() {
        descriptor.shape[axis] = shape[axis];
        descriptor.stride[axis] = stride;
        stride *= shape[axis];
    }
    descriptor
}

// ---------------------------------------------------------------------------
// the numbers both entries are driven with
// ---------------------------------------------------------------------------

/// One byte of packed E2M1, from a fixed LCG: eight sign-less codes drawn from the
/// whole table, both nibbles used.
fn packed_byte(seed: u64) -> u8 {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    let mut byte = 0u8;
    for nibble in 0..2 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let code = ((state >> 33) & 0xF) as u8;
        byte |= (code & 0xF) << (4 * nibble);
    }
    byte
}

/// A UE8M0 word with four plausible exponents in [120, 131): the dequantised
/// values then span a few binades, which is what makes ties rare and the double
/// accumulation order-sensitive enough to catch a reassociation.
fn scale_word(seed: u64) -> i32 {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    let mut word = 0u32;
    for block in 0..4 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let byte = 120 + ((state >> 35) % 11) as u32;
        word |= byte << (8 * block);
    }
    word as i32
}

/// A UE8M0 word over almost the whole exponent range the entry accepts
/// (2^-31 .. 2^32 per 32-column block).
///
/// `scale_word`'s range is the production-plausible one, and it makes every dot
/// in this file EXACT: a product is a multiple of 2^-16 bounded by 2^13, so the
/// 128-term sum needs 29 bits and a double never rounds it. With an exact dot no
/// reordering of that loop can move anything, which is why the reduction-order
/// gate draws its scales from here instead: the same sum then spans ~133 bits and
/// every re-association of it changes the double.
fn wide_scale_word(seed: u64) -> i32 {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    let mut word = 0u32;
    for block in 0..4 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let byte = 96 + ((state >> 35) % 64) as u32;
        word |= byte << (8 * block);
    }
    word as i32
}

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

fn e2m1_value(code: u8) -> f32 {
    const MAGNITUDE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let magnitude = MAGNITUDE[(code & 0x7) as usize];
    if (code & 0x8) != 0 {
        -magnitude
    } else {
        magnitude
    }
}

fn ue8m0_value(byte: u8) -> f32 {
    f32::from_bits((byte as u32) << 23)
}

/// Which order a `reference_totals` call accumulates in.
///
/// `Order::Documented` is the oracle's sequence and the kernel's: d ascending
/// inside a head, then h ascending across heads. The other variants are what a
/// re-associated implementation computes instead -- a reversed dot loop, a
/// reversed head loop, a pairwise (vectorised) tree -- and they exist so the order
/// gate can demonstrate that its fixture separates them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Order {
    Documented,
    DimDescending,
    HeadDescending,
    DimTree,
}

/// A pairwise tree over the 128 products: what a vectorised dot product computes.
fn tree_sum(terms: &[f64]) -> f64 {
    let mut level = terms.to_vec();
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|pair| pair[0] + pair.get(1).copied().unwrap_or(0.0))
            .collect();
    }
    level[0]
}

/// The Rust arm at full precision: the double total behind every (row, column),
/// and `f64::NAN` outside `[start, end)`.
///
/// This is the oracle's arithmetic expression for expression, except that it
/// returns the accumulator instead of the bf16 score, so a comparison against the
/// device is exact at 53 bits instead of at the 8 the score keeps. `dot` and
/// `total` are built with plain `+` and `*`, which Rust never contracts into an
/// FMA, and every product here is exact in f64 because both factors are f32.
fn reference_totals(
    q: &[u8],
    q_sf: &[i32],
    k: &[u8],
    k_sf: &[i32],
    weights: &[u16],
    starts: &[i32],
    ends: &[i32],
    s_q: usize,
    s_kv: usize,
    order: Order,
) -> Vec<f64> {
    let mut totals = vec![f64::NAN; s_q * s_kv];
    for row in 0..s_q {
        let start = starts[row].max(0) as usize;
        let end = (ends[row].max(0) as usize).min(s_kv);
        if start >= end {
            continue;
        }
        // The bf16 weight DeepGEMM reads, folded in the published order.
        let mut scaled_weight = [0.0f64; NUM_HEADS as usize];
        for head in 0..NUM_HEADS as usize {
            let raw = bf16_value(weights[row * 32 + head]);
            let step_one = raw * SOFTMAX_SCALE;
            let scaled = step_one * HEAD_SCALE;
            scaled_weight[head] = bf16_value(bf16_bits(scaled)) as f64;
        }
        let heads: Vec<usize> = match order {
            Order::HeadDescending => (0..NUM_HEADS as usize).rev().collect(),
            _ => (0..NUM_HEADS as usize).collect(),
        };
        for column in start..end {
            let k_word = k_sf[column] as u32;
            let mut total = 0.0f64;
            for &head in &heads {
                let q_word = q_sf[row * 32 + head] as u32;
                let mut terms = [0.0f64; HEAD_DIM as usize];
                for block in 0..4usize {
                    let q_scale = ue8m0_value(((q_word >> (8 * block)) & 0xFF) as u8);
                    let k_scale = ue8m0_value(((k_word >> (8 * block)) & 0xFF) as u8);
                    for within in 0..32usize {
                        let dim = block * 32 + within;
                        let q_byte = q[(row * 32 + head) * 64 + (dim >> 1)];
                        let k_byte = k[column * 64 + (dim >> 1)];
                        let q_code = if (dim & 1) != 0 { q_byte >> 4 } else { q_byte & 0xF };
                        let k_code = if (dim & 1) != 0 { k_byte >> 4 } else { k_byte & 0xF };
                        let q_value = e2m1_value(q_code) * q_scale;
                        let k_value = e2m1_value(k_code) * k_scale;
                        terms[dim] = (q_value as f64) * (k_value as f64);
                    }
                }
                let dot = match order {
                    Order::DimDescending => terms.iter().rev().fold(0.0f64, |sum, term| sum + term),
                    Order::DimTree => tree_sum(&terms),
                    _ => terms.iter().fold(0.0f64, |sum, term| sum + term),
                };
                let positive = if dot > 0.0 { dot } else { 0.0 };
                total += positive * scaled_weight[head];
            }
            totals[row * s_kv + column] = total;
        }
    }
    totals
}

/// The Rust arm: the score matrix the oracle's comments say it computes.
///
/// Returns bf16 bits of the score for every (row, column), with `0xFF80` outside
/// `[start, end)` exactly as the oracle writes it.
fn reference_scores(
    q: &[u8],
    q_sf: &[i32],
    k: &[u8],
    k_sf: &[i32],
    weights: &[u16],
    starts: &[i32],
    ends: &[i32],
    s_q: usize,
    s_kv: usize,
) -> Vec<u16> {
    let totals = reference_totals(
        q, q_sf, k, k_sf, weights, starts, ends, s_q, s_kv, Order::Documented,
    );
    let mut scores = vec![NEG_INF_BITS; s_q * s_kv];
    for row in 0..s_q {
        let start = starts[row].max(0) as usize;
        let end = (ends[row].max(0) as usize).min(s_kv);
        for column in start..end {
            scores[row * s_kv + column] = bf16_bits(totals[row * s_kv + column] as f32);
        }
    }
    scores
}

/// The oracle's selection rule, in Rust: sort by (score descending, column
/// ascending), keep `min(top_k, valid)`, emit ascending, pad with `-1`.
fn reference_topk(scores: &[u16], starts: &[i32], ends: &[i32], s_kv: usize, top_k: usize) -> Vec<i32> {
    let rows = starts.len();
    let mut out = vec![-1i32; rows * top_k];
    for row in 0..rows {
        let start = starts[row].max(0) as usize;
        let end = (ends[row] as usize).min(s_kv);
        let mut candidates: Vec<(f32, usize)> = (start..end)
            .map(|column| (bf16_value(scores[row * s_kv + column]), column))
            .collect();
        candidates.sort_by(|left, right| {
            if left.0 != right.0 {
                right.0.partial_cmp(&left.0).unwrap()
            } else {
                left.1.cmp(&right.1)
            }
        });
        let keep = top_k.min(candidates.len());
        let mut indices: Vec<i32> = candidates[..keep].iter().map(|c| c.1 as i32).collect();
        indices.sort_unstable();
        out[row * top_k..row * top_k + keep].copy_from_slice(&indices);
    }
    out
}

// ---------------------------------------------------------------------------
// one case
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Shape {
    s_q: usize,
    s_kv: usize,
}

/// A case's inputs, materialised once in host memory and copied to the device, so
/// both entries see the same bytes.
struct Case {
    shape: Shape,
    q: Vec<u8>,
    q_sf: Vec<i32>,
    k: Vec<u8>,
    k_sf: Vec<i32>,
    weights: Vec<u16>,
    starts: Vec<i32>,
    ends: Vec<i32>,
}

impl Case {
    /// `zero_weights` makes every score tie, which is the selection's worst case
    /// and the one the padded tail shares: every candidate equal, so the tie rule
    /// (lower column) and the `-1` fill are the whole answer.
    fn new(shape: Shape, zero_weights: bool) -> Case {
        let (s_q, s_kv) = (shape.s_q, shape.s_kv);
        let q: Vec<u8> = (0..(s_q * 32 * 64)).map(|i| packed_byte(i as u64)).collect();
        let q_sf: Vec<i32> = (0..(s_q * 32)).map(|i| scale_word(i as u64 + 7)).collect();
        let k: Vec<u8> = (0..(s_kv * 64)).map(|i| packed_byte(i as u64 + 1_000_000)).collect();
        let k_sf: Vec<i32> = (0..s_kv).map(|i| scale_word(i as u64 + 2_000_000)).collect();
        let weights: Vec<u16> = if zero_weights {
            vec![0u16; s_q * 32]
        } else {
            (0..(s_q * 32))
                .map(|i| {
                    let angle = (i as f32) * 0.37;
                    // A spread that includes zeros, negatives (which the ReLU
                    // drops) and repeated values (which tie).
                    bf16_bits(angle.sin() * 1.5 + 0.25 * ((i % 5) as f32))
                })
                .collect()
        };
        let starts = vec![0i32; s_q];
        let ends = vec![s_kv as i32; s_q];
        Case { shape, q, q_sf, k, k_sf, weights, starts, ends }
    }

    /// The same fixture with its UE8M0 exponents drawn from `wide_scale_word`, so
    /// the dot's exact sum does not fit in a double and a reordering of it is
    /// observable at all. The reduction-order gate is the only caller.
    fn with_wide_scales(mut self) -> Case {
        self.q_sf = (0..self.shape.s_q * NUM_HEADS as usize)
            .map(|index| wide_scale_word(index as u64 + 7))
            .collect();
        self.k_sf = (0..self.shape.s_kv)
            .map(|index| wide_scale_word(index as u64 + 2_000_000))
            .collect();
        self
    }

    /// A case whose rows carry explicit `[start, end)` ranges. `new` fills both
    /// with the whole extent, which is the one shape production never uses: the
    /// compressed-KV capacity is 528 rows and a decode step masks the tail.
    fn with_ranges(shape: Shape, zero_weights: bool, starts: Vec<i32>, ends: Vec<i32>) -> Case {
        assert_eq!(starts.len(), shape.s_q, "one start per query row");
        assert_eq!(ends.len(), shape.s_q, "one end per query row");
        Case { starts, ends, ..Case::new(shape, zero_weights) }
    }

    fn run_oracle(&self) -> (Vec<u16>, Vec<i32>) {
        let (s_q, s_kv) = (self.shape.s_q, self.shape.s_kv);
        let mut q = self.q.clone();
        let mut q_sf = self.q_sf.clone();
        let mut k = self.k.clone();
        let mut k_sf = self.k_sf.clone();
        let mut weights = self.weights.clone();
        let mut starts = self.starts.clone();
        let mut ends = self.ends.clone();
        let mut scores = vec![0u16; s_q * s_kv];
        let mut topk = vec![i32::MIN; s_q * TOP_K as usize];
        let mut q_t = tensor(q.as_mut_ptr().cast(), &[s_q as i64, 32, 64], dtype::U8);
        let mut q_sf_t = tensor(q_sf.as_mut_ptr().cast(), &[s_q as i64, 32], dtype::I32);
        let mut k_t = tensor(k.as_mut_ptr().cast(), &[s_kv as i64, 64], dtype::U8);
        let mut k_sf_t = tensor(k_sf.as_mut_ptr().cast(), &[s_kv as i64], dtype::I32);
        let mut weights_t = tensor(weights.as_mut_ptr().cast(), &[s_q as i64, 32], dtype::BF16);
        let mut starts_t = tensor(starts.as_mut_ptr().cast(), &[s_q as i64], dtype::I32);
        let mut ends_t = tensor(ends.as_mut_ptr().cast(), &[s_q as i64], dtype::I32);
        let mut scores_t = tensor(scores.as_mut_ptr().cast(), &[s_q as i64, s_kv as i64], dtype::BF16);
        let mut topk_t = tensor(topk.as_mut_ptr().cast(), &[s_q as i64, TOP_K], dtype::I32);
        let args = IndexerArgs {
            q: &mut q_t,
            q_sf: &mut q_sf_t,
            k: &mut k_t,
            k_sf: &mut k_sf_t,
            weights: &mut weights_t,
            cu_seq_len_k_start: &mut starts_t,
            cu_seq_len_k_end: &mut ends_t,
            scores: &mut scores_t,
            topk_indices: &mut topk_t,
            top_k: TOP_K,
            softmax_scale: SOFTMAX_SCALE,
            head_scale: HEAD_SCALE,
        };
        w6_indexer::indexer_ref(&args).expect("the host oracle accepts the fixture");
        (scores, topk)
    }

    /// The same descriptors, pointed at device memory, through the dispatching
    /// entry (the compiled launcher in this build).
    fn run_device(&self) -> (Vec<u16>, Vec<i32>) {
        self.run_device_inner(None, None)
    }

    /// The same run with the score buffer pre-filled, which is what makes "the
    /// entry never wrote this column" observable rather than inferred.
    fn run_device_with_scores_fill(&self, fill: u16) -> (Vec<u16>, Vec<i32>) {
        self.run_device_inner(Some(fill), None)
    }

    /// The accumulator probe: the score kernel alone, with its pre-rounding double
    /// written into an f64 buffer instead of the selection running. Returned as bit
    /// patterns so a poisoned slot can be recognised exactly; the `topk` that
    /// `run_device_inner` also returns is meaningless on this path.
    fn run_device_totals(&self) -> Vec<u64> {
        let entries = self.shape.s_q * self.shape.s_kv;
        let totals = Dev::new(entries * 8);
        totals.put(&vec![POISON_TOTAL; entries]);
        let _ = self.run_device_inner(None, Some(&totals));
        let mut bits = vec![0u64; entries];
        totals.get(&mut bits);
        bits
    }

    /// `scores_fill` pre-loads the score buffer; `totals` selects the accumulator
    /// probe instead of the production entry, and the descriptors are built once
    /// so both entries see identical operands.
    fn run_device_inner(&self, scores_fill: Option<u16>, totals: Option<&Dev>) -> (Vec<u16>, Vec<i32>) {
        let (s_q, s_kv) = (self.shape.s_q, self.shape.s_kv);
        let d_q = Dev::new(self.q.len());
        let d_q_sf = Dev::new(self.q_sf.len() * 4);
        let d_k = Dev::new(self.k.len());
        let d_k_sf = Dev::new(self.k_sf.len() * 4);
        let d_weights = Dev::new(self.weights.len() * 2);
        let d_starts = Dev::new(self.starts.len() * 4);
        let d_ends = Dev::new(self.ends.len() * 4);
        let d_scores = Dev::new(s_q * s_kv * 2);
        let d_topk = Dev::new(s_q * TOP_K as usize * 4);
        d_q.put(&self.q);
        d_q_sf.put(&self.q_sf);
        d_k.put(&self.k);
        d_k_sf.put(&self.k_sf);
        d_weights.put(&self.weights);
        d_starts.put(&self.starts);
        d_ends.put(&self.ends);
        if let Some(value) = scores_fill {
            d_scores.put(&vec![value; s_q * s_kv]);
        }

        // The descriptors are host structs; only `data` is device memory, exactly
        // as the driver's Buffer builds them.
        let mut q_t = tensor(d_q.ptr, &[s_q as i64, 32, 64], dtype::U8);
        let mut q_sf_t = tensor(d_q_sf.ptr, &[s_q as i64, 32], dtype::I32);
        let mut k_t = tensor(d_k.ptr, &[s_kv as i64, 64], dtype::U8);
        let mut k_sf_t = tensor(d_k_sf.ptr, &[s_kv as i64], dtype::I32);
        let mut weights_t = tensor(d_weights.ptr, &[s_q as i64, 32], dtype::BF16);
        let mut starts_t = tensor(d_starts.ptr, &[s_q as i64], dtype::I32);
        let mut ends_t = tensor(d_ends.ptr, &[s_q as i64], dtype::I32);
        let mut scores_t = tensor(d_scores.ptr, &[s_q as i64, s_kv as i64], dtype::BF16);
        let mut topk_t = tensor(d_topk.ptr, &[s_q as i64, TOP_K], dtype::I32);
        let args = IndexerArgs {
            q: &mut q_t,
            q_sf: &mut q_sf_t,
            k: &mut k_t,
            k_sf: &mut k_sf_t,
            weights: &mut weights_t,
            cu_seq_len_k_start: &mut starts_t,
            cu_seq_len_k_end: &mut ends_t,
            scores: &mut scores_t,
            topk_indices: &mut topk_t,
            top_k: TOP_K,
            softmax_scale: SOFTMAX_SCALE,
            head_scale: HEAD_SCALE,
        };
        match totals {
            None => w6_indexer::indexer(&args).expect("the device entry accepts the fixture"),
            Some(buffer) => {
                let code = unsafe {
                    d41f_indexer_score_totals(&args, buffer.ptr.cast::<f64>(), std::ptr::null_mut())
                };
                assert_eq!(
                    code,
                    0,
                    "the accumulator probe accepts the fixture: {}",
                    ds41f_shim::last_error()
                );
            }
        }
        let mut scores = vec![0u16; s_q * s_kv];
        let mut topk = vec![0i32; s_q * TOP_K as usize];
        d_scores.get(&mut scores);
        d_topk.get(&mut topk);
        (scores, topk)
    }
}

fn max_difference(left: &[u16], right: &[u16]) -> (usize, f32) {
    let mut differing = 0usize;
    let mut worst = 0.0f32;
    for (index, (a, b)) in left.iter().zip(right).enumerate() {
        if a != b {
            differing += 1;
            let difference = (bf16_value(*a) - bf16_value(*b)).abs();
            if difference > worst || difference.is_nan() {
                worst = difference;
            }
            if differing <= 4 {
                println!("    score[{index}]: oracle 0x{a:04X} device 0x{b:04X}");
            }
        }
    }
    (differing, worst)
}

/// Both dispatch probes must answer "compiled kernel". A build that linked a host
/// body would make every comparison in this file a ref-vs-ref false green, and the
/// oracle reading device memory fails as a crash rather than as a return code.
fn require_compiled_kernels() {
    assert_eq!(
        w6_indexer::dispatch_kind(),
        w6_indexer::Dispatch::CompiledKernel,
        "this build links the host oracle, so a ref-vs-ref comparison would be a false green"
    );
    assert_eq!(
        w6_indexer_mxfp4::dispatch_kind(),
        w6_indexer_mxfp4::Dispatch::CompiledKernel,
        "this build links the host pack oracle, not the compiled kernel"
    );
}

/// Every case in one test, so the payload's process-per-test isolation sees one
/// device context and one summary line.
#[test]
#[ignore = "needs a B200 and the cuda-ops build"]
fn indexer_cuda_parity() {
    require_compiled_kernels();

    // The shapes the decode path uses, plus the boundaries of the padded tail:
    // a single query at a decode position has s_kv = the completed compressed
    // windows (8..16 at the measured position), and the selection pads the other
    // 496..504 slots with -1. 512 is "exactly full"; 600 crosses the cutoff, which
    // is the only case that exercises the radix descent past the high byte.
    let shapes = [
        Shape { s_q: 1, s_kv: 1 },
        Shape { s_q: 1, s_kv: 8 },
        Shape { s_q: 1, s_kv: 16 },
        Shape { s_q: 1, s_kv: 512 },
        Shape { s_q: 1, s_kv: 600 },
        Shape { s_q: 4, s_kv: 40 },
    ];
    let mut total_differing = 0usize;
    let mut total_entries = 0usize;
    let mut worst = 0.0f32;
    let mut cases = 0usize;

    for shape in shapes {
        for zero_weights in [false, true] {
            let case = Case::new(shape, zero_weights);
            let (oracle_scores, oracle_topk) = case.run_oracle();
            let (device_scores, device_topk) = case.run_device();
            let expected_scores = reference_scores(
                &case.q,
                &case.q_sf,
                &case.k,
                &case.k_sf,
                &case.weights,
                &case.starts,
                &case.ends,
                shape.s_q,
                shape.s_kv,
            );
            let expected_topk = reference_topk(
                &expected_scores,
                &case.starts,
                &case.ends,
                shape.s_kv,
                TOP_K as usize,
            );

            let (score_differing, score_worst) = max_difference(&oracle_scores, &device_scores);
            let topk_differing = oracle_topk
                .iter()
                .zip(&device_topk)
                .filter(|(left, right)| left != right)
                .count();
            let (rust_score_differing, rust_score_worst) =
                max_difference(&expected_scores, &oracle_scores);
            let rust_topk_differing = expected_topk
                .iter()
                .zip(&oracle_topk)
                .filter(|(left, right)| left != right)
                .count();
            let padded = oracle_topk.iter().filter(|index| **index == -1).count();
            total_differing += score_differing + topk_differing;
            total_entries += oracle_scores.len() + oracle_topk.len();
            if score_worst > worst {
                worst = score_worst;
            }
            cases += 1;
            println!(
                "INDEXER-PARITY s_q={} s_kv={} tie_weights={} entries={} \
                 scores_diff={}/{} topk_diff={}/{} max_abs={:e} padded={} \
                 | rust-vs-oracle scores_diff={}/{} max_abs={:e} topk_diff={}",
                shape.s_q,
                shape.s_kv,
                zero_weights as u8,
                oracle_scores.len() + oracle_topk.len(),
                score_differing,
                oracle_scores.len(),
                topk_differing,
                oracle_topk.len(),
                score_worst,
                padded,
                rust_score_differing,
                oracle_scores.len(),
                rust_score_worst,
                rust_topk_differing,
            );
            assert_eq!(
                score_differing, 0,
                "s_q={} s_kv={} tie_weights={}: the device scores must be bit-identical to the \
                 oracle (max_abs={score_worst:e})",
                shape.s_q, shape.s_kv, zero_weights as u8
            );
            assert_eq!(
                topk_differing, 0,
                "s_q={} s_kv={} tie_weights={}: the device selection must be identical to the \
                 oracle's, padded tail included",
                shape.s_q, shape.s_kv, zero_weights as u8
            );
            // The third arm: if this fails, the oracle itself is not the arithmetic
            // the port documented, and that is a finding rather than a device bug.
            assert_eq!(
                rust_score_differing, 0,
                "s_q={} s_kv={}: the host oracle disagrees with the Rust f64 reference \
                 (max_abs={rust_score_worst:e}); the likely cause is FMA contraction in the \
                 oracle's double loop, not the device entry",
                shape.s_q, shape.s_kv
            );
            assert_eq!(
                rust_topk_differing, 0,
                "s_q={} s_kv={}: the host oracle's selection disagrees with the documented rule",
                shape.s_q, shape.s_kv
            );
        }
    }
    println!(
        "INDEXER-PARITY SUMMARY cases={cases} entries={total_entries} \
         differing_elements={total_differing} max_abs={worst:e}"
    );
    assert_eq!(total_differing, 0);
}

// ---------------------------------------------------------------------------
// gate 1: the masked tail, and the clamp that keeps a bad range in bounds
// ---------------------------------------------------------------------------

/// The range gate: `end < s_kv`, `end <= start`, `start < 0` and `end > s_kv`.
///
/// Every other fixture in this file runs `start = 0, end = s_kv`, so the masked
/// tail -- the columns that are neither scored nor selectable -- has never been
/// observed, and production is nothing but masked tails: the compressed-KV
/// capacity is 528 rows and a decode step keeps ~515 of them live.
///
/// Three properties are asserted on the device's own output:
///   * every column outside `[start, end)` holds exactly `0xFF80`, the fill the
///     oracle writes and the selection treats as never-selectable;
///   * no column in the row still holds the poison the buffer was seeded with, so
///     the entry cannot have skipped a cell it is responsible for;
///   * a range outside `0 <= start <= end <= s_kv` -- which the oracle refuses by
///     name and the launcher clamps -- produces exactly the score matrix and the
///     selection of its clamped equivalent, so the clamp is what stands between a
///     caller's mistake and a read past the buffer.
///
/// The rows whose ranges the oracle's value checks accept are then compared
/// against it, bit for bit, which is the half that says the fill and the scored
/// window are also arithmetically right, not just correctly placed.
#[test]
#[ignore = "needs a B200 and the cuda-ops build"]
fn indexer_range_gate() {
    require_compiled_kernels();

    // Rows the oracle's value checks accept: a truncated window, a truncated
    // window with a nonzero start, the whole extent, and two empty ranges.
    let accepted: [(i32, i32); 5] = [(0, 40), (12, 40), (0, 64), (8, 8), (0, 0)];
    let shape = Shape { s_q: accepted.len(), s_kv: 64 };
    let case = Case::with_ranges(
        shape,
        false,
        accepted.iter().map(|range| range.0).collect(),
        accepted.iter().map(|range| range.1).collect(),
    );
    let (oracle_scores, oracle_topk) = case.run_oracle();
    let (device_scores, device_topk) = case.run_device_with_scores_fill(POISON_SCORE);

    let mut masked = 0usize;
    for (row, (first, last)) in accepted.iter().enumerate() {
        let (first, last) = (*first as usize, *last as usize);
        for column in 0..shape.s_kv {
            let value = device_scores[row * shape.s_kv + column];
            assert_ne!(
                value, POISON_SCORE,
                "row {row} column {column} still holds the poison: the entry wrote no score for it"
            );
            if first <= column && column < last {
                assert_ne!(
                    value, NEG_INF_BITS,
                    "row {row} column {column} is inside [{first}, {last}) and must be scored"
                );
            } else {
                masked += 1;
                assert_eq!(
                    value, NEG_INF_BITS,
                    "row {row} column {column} is outside [{first}, {last}) and must hold the -inf fill"
                );
            }
        }
    }
    let (score_differing, score_worst) = max_difference(&oracle_scores, &device_scores);
    let topk_differing = oracle_topk
        .iter()
        .zip(&device_topk)
        .filter(|(left, right)| left != right)
        .count();
    println!(
        "INDEXER-RANGE accepted_rows={} columns_per_row={} masked_columns={masked} scores_diff={score_differing}/{} topk_diff={topk_differing}/{} max_abs={score_worst:e}",
        accepted.len(),
        shape.s_kv,
        oracle_scores.len(),
        oracle_topk.len()
    );
    assert_eq!(
        score_differing, 0,
        "the scored window and the masked tail must both be bit-identical to the oracle"
    );
    assert_eq!(
        topk_differing, 0,
        "a row shorter than top_k must select every candidate and pad the rest with -1"
    );

    // The ranges the oracle refuses and the kernel clamps, against the in-bounds
    // ranges they clamp to.
    let malformed: [(i32, i32); 4] = [(-5, 40), (40, 12), (0, 64 + 9), (32, 4)];
    let clamped: [(i32, i32); 4] = [(0, 40), (40, 12), (0, 64), (32, 4)];
    let malformed_shape = Shape { s_q: malformed.len(), s_kv: 64 };
    let build = |ranges: [(i32, i32); 4]| {
        Case::with_ranges(
            malformed_shape,
            false,
            ranges.iter().map(|range| range.0).collect(),
            ranges.iter().map(|range| range.1).collect(),
        )
    };
    let (malformed_scores, malformed_topk) =
        build(malformed).run_device_with_scores_fill(POISON_SCORE);
    let (clamped_scores, clamped_topk) = build(clamped).run_device_with_scores_fill(POISON_SCORE);
    assert!(
        malformed_scores.iter().all(|value| *value != POISON_SCORE),
        "a clamped row must be fully written"
    );
    let (score_differing, score_worst) = max_difference(&malformed_scores, &clamped_scores);
    let topk_differing = malformed_topk
        .iter()
        .zip(&clamped_topk)
        .filter(|(left, right)| left != right)
        .count();
    let mut empty_selected = 0usize;
    for row in [1usize, 3] {
        for slot in 0..TOP_K as usize {
            assert_eq!(
                malformed_topk[row * TOP_K as usize + slot], -1,
                "row {row} is an empty range and must select nothing"
            );
            empty_selected += 1;
        }
    }
    println!(
        "INDEXER-RANGE clamp rows={} scores_diff={score_differing}/{} topk_diff={topk_differing}/{} padded_slots_checked={empty_selected} max_abs={score_worst:e}",
        malformed.len(),
        malformed_scores.len(),
        malformed_topk.len()
    );
    assert_eq!(
        score_differing, 0,
        "a range outside 0 <= start <= end <= s_kv must behave exactly like its clamped equivalent"
    );
    assert_eq!(
        topk_differing, 0,
        "the same for the selection: end <= start selects nothing and pads with -1"
    );
}

// ---------------------------------------------------------------------------
// gate 2: the production capacity, and an odd size that leaves a partial block
// ---------------------------------------------------------------------------

/// The capacity gate: the production compressed-KV capacity and one odd size.
///
/// 528 = 512 + 16 is what a decode step reaches with a full cache, and it is the
/// shape where `top_k` (512) cuts a full row: 16 candidates are dropped, so the
/// radix descent has to cross the cutoff instead of taking everything, which the
/// 600 case only reaches by accident of its extent. 601 is odd and leaves the last
/// 256-thread block with 89 live lanes (528 leaves 16), so the `column >= s_kv`
/// early return is exercised on a partly filled block in both.
#[test]
#[ignore = "needs a B200 and the cuda-ops build"]
fn indexer_capacity_gate() {
    require_compiled_kernels();
    let mut total_differing = 0usize;
    let mut total_entries = 0usize;
    let mut worst = 0.0f32;
    for shape in [Shape { s_q: 2, s_kv: 528 }, Shape { s_q: 2, s_kv: 601 }] {
        for zero_weights in [false, true] {
            let case = Case::new(shape, zero_weights);
            let (oracle_scores, oracle_topk) = case.run_oracle();
            let (device_scores, device_topk) = case.run_device();
            let expected_scores = reference_scores(
                &case.q,
                &case.q_sf,
                &case.k,
                &case.k_sf,
                &case.weights,
                &case.starts,
                &case.ends,
                shape.s_q,
                shape.s_kv,
            );
            let expected_topk = reference_topk(
                &expected_scores,
                &case.starts,
                &case.ends,
                shape.s_kv,
                TOP_K as usize,
            );
            let (score_differing, score_worst) = max_difference(&oracle_scores, &device_scores);
            let topk_differing = oracle_topk
                .iter()
                .zip(&device_topk)
                .filter(|(left, right)| left != right)
                .count();
            let (rust_score_differing, rust_score_worst) =
                max_difference(&expected_scores, &oracle_scores);
            let rust_topk_differing = expected_topk
                .iter()
                .zip(&oracle_topk)
                .filter(|(left, right)| left != right)
                .count();
            let dropped = shape.s_kv - TOP_K as usize;
            let live = shape.s_kv % 256;
            total_differing += score_differing + topk_differing + rust_score_differing + rust_topk_differing;
            total_entries += 2 * oracle_scores.len() + 2 * oracle_topk.len();
            if score_worst > worst {
                worst = score_worst;
            }
            println!(
                "INDEXER-CAPACITY s_q={} s_kv={} tie_weights={} last_block_lanes={live} dropped_by_top_k={dropped} scores_diff={score_differing}/{} topk_diff={topk_differing}/{} max_abs={score_worst:e} | rust-vs-oracle scores_diff={rust_score_differing} topk_diff={rust_topk_differing} max_abs={rust_score_worst:e}",
                shape.s_q,
                shape.s_kv,
                zero_weights as u8,
                oracle_scores.len(),
                oracle_topk.len()
            );
            assert_eq!(
                score_differing, 0,
                "s_kv={} tie_weights={}: the device scores must be bit-identical to the oracle (max_abs={score_worst:e})",
                shape.s_kv, zero_weights as u8
            );
            assert_eq!(
                topk_differing, 0,
                "s_kv={} tie_weights={}: the device selection must be identical to the oracle's",
                shape.s_kv, zero_weights as u8
            );
            assert_eq!(
                rust_score_differing, 0,
                "s_kv={}: the host oracle disagrees with the Rust f64 reference (max_abs={rust_score_worst:e})",
                shape.s_kv
            );
            assert_eq!(
                rust_topk_differing, 0,
                "s_kv={}: the host oracle's selection disagrees with the documented rule",
                shape.s_kv
            );
        }
    }
    println!(
        "INDEXER-CAPACITY SUMMARY entries={total_entries} differing_elements={total_differing} max_abs={worst:e}"
    );
    assert_eq!(total_differing, 0);
}

// ---------------------------------------------------------------------------
// gate 3: the reduction order, at 53 bits instead of 8
// ---------------------------------------------------------------------------

/// The order gate: the score kernel's accumulator, bit for bit.
///
/// The bf16 score is two roundings behind the accumulator, f64 -> f32 -> bf16, and
/// the f32 step alone quantises at 2^-24 relative. A re-associated double sum -- a
/// reversed dot loop, a pairwise or vectorised tree, a reversed head loop -- moves
/// the accumulator by a few ulps, about 2^-52, so the score matrix can only see it
/// when the exact total lands within one double ulp of an f32 rounding boundary: a
/// 2^-28 window, which is the ~1e-10 detection probability the score-level
/// comparison inherits. A fixture built around an exact bf16 tie does not help,
/// because a tie is representable in f32 and both sides of it round back to it.
///
/// So this gate compares the accumulator itself. `d41f_indexer_score_totals` runs
/// the same kernel with the test-only totals output, and every column inside
/// `[start, end)` must be bit-identical to `reference_totals(.., Order::Documented)`
/// at 53 bits, while every column outside it must still hold the poison. The same
/// fixture is then evaluated in three re-associated orders and the test asserts
/// that each one moves at least one live column, which is what makes the
/// comparison a gate rather than a coincidence.
#[test]
#[ignore = "needs a B200 and the cuda-ops build"]
fn indexer_reduction_order_gate() {
    require_compiled_kernels();
    let cases: [(Shape, [i32; 2], [i32; 2], &str); 4] = [
        (Shape { s_q: 2, s_kv: 528 }, [0, 0], [528, 528], "capacity-528"),
        (Shape { s_q: 2, s_kv: 601 }, [0, 0], [601, 601], "odd-601"),
        (Shape { s_q: 2, s_kv: 64 }, [0, 12], [40, 40], "truncated-64"),
        (Shape { s_q: 2, s_kv: 40 }, [0, 0], [40, 40], "full-40"),
    ];
    let mut total_differing = 0usize;
    let mut total_live = 0usize;
    for (shape, starts, ends, label) in cases {
        let case = Case::with_ranges(shape, false, starts.to_vec(), ends.to_vec()).with_wide_scales();
        let device = case.run_device_totals();
        let documented = reference_totals(
            &case.q,
            &case.q_sf,
            &case.k,
            &case.k_sf,
            &case.weights,
            &case.starts,
            &case.ends,
            shape.s_q,
            shape.s_kv,
            Order::Documented,
        );
        let mut live = Vec::new();
        let mut differing = 0usize;
        for row in 0..shape.s_q {
            let first = case.starts[row].max(0) as usize;
            let last = (case.ends[row].max(0) as usize).min(shape.s_kv);
            for column in 0..shape.s_kv {
                let index = row * shape.s_kv + column;
                if first <= column && column < last {
                    live.push(index);
                    if device[index] != documented[index].to_bits() {
                        differing += 1;
                        if differing <= 4 {
                            println!(
                                "    total[{row},{column}]: reference 0x{:016X} device 0x{:016X}",
                                documented[index].to_bits(),
                                device[index]
                            );
                        }
                    }
                } else {
                    assert_eq!(
                        device[index], POISON_TOTAL,
                        "{label}: row {row} column {column} is outside [{first}, {last}) and was still computed"
                    );
                }
            }
        }
        let mut separated = 0usize;
        for order in [Order::DimDescending, Order::HeadDescending, Order::DimTree] {
            let other = reference_totals(
                &case.q,
                &case.q_sf,
                &case.k,
                &case.k_sf,
                &case.weights,
                &case.starts,
                &case.ends,
                shape.s_q,
                shape.s_kv,
                order,
            );
            let moved = live
                .iter()
                .filter(|index| other[**index].to_bits() != documented[**index].to_bits())
                .count();
            assert!(
                moved > 0,
                "{label}: {order:?} reproduces the documented accumulator on every live column, so this fixture cannot gate the reduction order"
            );
            separated += moved;
        }
        total_differing += differing;
        total_live += live.len();
        println!(
            "INDEXER-ORDER {label} s_q={} s_kv={} live_columns={} totals_diff={differing} order_separated={separated}",
            shape.s_q,
            shape.s_kv,
            live.len()
        );
        assert_eq!(
            differing, 0,
            "{label}: the kernel's double accumulator must be bit-identical to the Rust arm's documented order"
        );
    }
    println!(
        "INDEXER-ORDER SUMMARY live_columns={total_live} differing_totals={total_differing}"
    );
    assert_eq!(total_differing, 0);
}

/// The pack: norm off/on, rope off/on, at the two shapes the decode path calls
/// (one token, 32 heads for q; `rows` tokens, one head for k), byte for byte
/// against the oracle.
#[test]
#[ignore = "needs a B200 and the cuda-ops build"]
fn indexer_mxfp4_pack_cuda_parity() {
    assert_eq!(
        w6_indexer_mxfp4::dispatch_kind(),
        w6_indexer_mxfp4::Dispatch::CompiledKernel,
        "this build links the host pack oracle, so a ref-vs-ref comparison would be a false green"
    );

    let cases: [(usize, usize, bool, bool, &str); 5] = [
        (1, 32, false, true, "q: rope only"),
        (1, 32, true, true, "q: norm and rope"),
        (8, 1, true, true, "k: norm and rope, 8 rows"),
        (16, 1, true, true, "k: norm and rope, 16 rows"),
        (2, 1, false, false, "plain cast, no norm, no rope"),
    ];
    let mut total_differing = 0usize;
    for (n, heads, do_norm, do_rope, label) in cases {
        // Inputs: everything the entry reads, in host memory first.
        let x: Vec<u16> = (0..(n * heads * HEAD_DIM as usize))
            .map(|i| {
                let angle = (i as f32) * 0.13 + 0.01 * ((i % 11) as f32);
                bf16_bits(angle.sin() * 2.0 + 0.125)
            })
            .collect();
        let weight: Vec<u16> = (0..HEAD_DIM as usize)
            .map(|i| bf16_bits(((i as f32) * 0.05).cos() * 0.5 + 1.0))
            .collect();
        let positions: Vec<i32> = (0..n).map(|i| (i % 4) as i32).collect();
        let cache: Vec<f32> = (0..(4 * 64))
            .map(|i| {
                let j = i % 64;
                let position = i / 64;
                if j < 32 {
                    ((position as f32) * 0.11 + (j as f32) * 0.017).cos()
                } else {
                    ((position as f32) * 0.11 + (j as f32) * 0.017).sin()
                }
            })
            .collect();
        let mut oracle_packed = vec![0u8; n * heads * PACKED_DIM as usize];
        let mut oracle_sf = vec![0i32; n * heads];

        let mut x_h = x.clone();
        let mut w_h = weight.clone();
        let mut p_h = positions.clone();
        let mut c_h = cache.clone();
        let mut packed_h = oracle_packed.clone();
        let mut sf_h = oracle_sf.clone();
        let mut x_t = tensor(x_h.as_mut_ptr().cast(), &[n as i64, heads as i64, HEAD_DIM], dtype::BF16);
        let mut w_t = tensor(w_h.as_mut_ptr().cast(), &[HEAD_DIM], dtype::BF16);
        let mut p_t = tensor(p_h.as_mut_ptr().cast(), &[n as i64], dtype::I32);
        let mut c_t = tensor(c_h.as_mut_ptr().cast(), &[4, 64], dtype::F32);
        let mut packed_t = tensor(
            packed_h.as_mut_ptr().cast(),
            &[n as i64, heads as i64, PACKED_DIM],
            dtype::U8,
        );
        let mut sf_t = tensor(sf_h.as_mut_ptr().cast(), &[n as i64, heads as i64, 1], dtype::I32);
        let args_host = PackArgs {
            x: &x_t,
            weight: if do_norm { &w_t } else { std::ptr::null() },
            positions: if do_rope { &p_t } else { std::ptr::null() },
            cos_sin_cache: if do_rope { &c_t } else { std::ptr::null() },
            out_packed: &mut packed_t,
            out_sf: &mut sf_t,
            num_heads: heads as i32,
            head_dim: HEAD_DIM as i32,
            rope_dim: 64,
            rope_offset: 64,
            do_norm: do_norm as i32,
            do_rope: do_rope as i32,
            is_neox: 0,
            conjugate: 0,
            num_per_channels: 32,
            norm_eps: 1e-6,
        };
        w6_indexer_mxfp4::pack_ref(&args_host).expect("the pack oracle accepts the fixture");
        oracle_packed.copy_from_slice(&packed_h);
        oracle_sf.copy_from_slice(&sf_h);

        let d_x = Dev::new(x.len() * 2);
        let d_weight = Dev::new(weight.len() * 2);
        let d_positions = Dev::new(positions.len() * 4);
        let d_cache = Dev::new(cache.len() * 4);
        let d_packed = Dev::new(oracle_packed.len());
        let d_sf = Dev::new(oracle_sf.len() * 4);
        d_x.put(&x);
        d_weight.put(&weight);
        d_positions.put(&positions);
        d_cache.put(&cache);
        let mut dx_t = tensor(d_x.ptr, &[n as i64, heads as i64, HEAD_DIM], dtype::BF16);
        let mut dw_t = tensor(d_weight.ptr, &[HEAD_DIM], dtype::BF16);
        let mut dp_t = tensor(d_positions.ptr, &[n as i64], dtype::I32);
        let mut dc_t = tensor(d_cache.ptr, &[4, 64], dtype::F32);
        let mut d_packed_t = tensor(
            d_packed.ptr,
            &[n as i64, heads as i64, PACKED_DIM],
            dtype::U8,
        );
        let mut d_sf_t = tensor(d_sf.ptr, &[n as i64, heads as i64, 1], dtype::I32);
        let args_device = PackArgs {
            x: &dx_t,
            weight: if do_norm { &dw_t } else { std::ptr::null() },
            positions: if do_rope { &dp_t } else { std::ptr::null() },
            cos_sin_cache: if do_rope { &dc_t } else { std::ptr::null() },
            out_packed: &mut d_packed_t,
            out_sf: &mut d_sf_t,
            num_heads: heads as i32,
            head_dim: HEAD_DIM as i32,
            rope_dim: 64,
            rope_offset: 64,
            do_norm: do_norm as i32,
            do_rope: do_rope as i32,
            is_neox: 0,
            conjugate: 0,
            num_per_channels: 32,
            norm_eps: 1e-6,
        };
        w6_indexer_mxfp4::pack(&args_device).expect("the pack kernel accepts the fixture");
        let mut device_packed = vec![0u8; oracle_packed.len()];
        let mut device_sf = vec![0i32; oracle_sf.len()];
        d_packed.get(&mut device_packed);
        d_sf.get(&mut device_sf);

        let packed_differing = oracle_packed
            .iter()
            .zip(&device_packed)
            .filter(|(left, right)| left != right)
            .count();
        let sf_differing = oracle_sf
            .iter()
            .zip(&device_sf)
            .filter(|(left, right)| left != right)
            .count();
        let max_packed = oracle_packed
            .iter()
            .zip(&device_packed)
            .map(|(left, right)| (*left as i32 - *right as i32).abs())
            .max()
            .unwrap_or(0);
        let max_sf = oracle_sf
            .iter()
            .zip(&device_sf)
            .map(|(left, right)| (*left as i64 - *right as i64).abs())
            .max()
            .unwrap_or(0);
        println!(
            "PACK-PARITY {label}: n={n} heads={heads} bytes={} packed_diff={} max_packed_delta={} \
             sf_words={} sf_diff={} max_sf_delta={}",
            oracle_packed.len(),
            packed_differing,
            max_packed,
            oracle_sf.len(),
            sf_differing,
            max_sf
        );
        total_differing += packed_differing + sf_differing;
        assert_eq!(
            packed_differing, 0,
            "{label}: {packed_differing}/{} packed bytes differ from the oracle",
            oracle_packed.len()
        );
        assert_eq!(
            sf_differing, 0,
            "{label}: {sf_differing}/{} scale words differ from the oracle",
            oracle_sf.len()
        );
    }
    println!("PACK-PARITY SUMMARY differing_elements={total_differing}");
    assert_eq!(total_differing, 0);
}

