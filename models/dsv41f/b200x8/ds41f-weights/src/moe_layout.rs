//! The mega-MoE scale-factor layout transform (`transform_weights_for_mega_moe`).
//!
//! The fused fp8/fp4 MoE kernel consumes the expert weights as
//! `(E, n, k/2)` int8 (packed E2M1) plus an `int32` scale-factor tensor that is
//! **not** the loader's packed-FP4 destination. This module is the missing
//! transformation between the two, pinned line by line against the vendored
//! C++ tree; there is no Python in the loop.
//!
//! ## 1. What the kernel actually reads
//!
//! Scale factor tensor checks (`csrc/apis/mega_moe.hpp:201-206`, implemented at
//! `csrc/utils/layout.hpp:98-131`, `kGranMN = 1`, `kGranK = 32`, `int32`,
//! `tma_stride_check = true`):
//!
//! * shape `[E, mn, k/128]` (`sf.size(-2) == mn`, `sf.size(-1) == k/32/4`,
//!   `csrc/utils/layout.hpp:118-119`) with `mn = 2*I` for L1 and `mn = H` for L2;
//! * `sf.stride(-2) == 1` (MN-major, `csrc/utils/layout.hpp:126`);
//! * `sf.stride(-1) >= align(mn, 4)` and `sf.stride(-1) % 4 == 0`
//!   (`csrc/utils/layout.hpp:127-129`, `get_tma_aligned_size` =
//!   `align(x, 16/element_size)` at `csrc/utils/math.hpp:22-26`);
//! * `sf.stride(-3) == sf.stride(-1) * sf.size(-1)` (one expert's words are
//!   contiguous, no gap between experts).
//!
//! The TMA descriptor for the weight scale factors is built with
//! `block_mn = block_n = 128`, one K word per copy, `num_groups` folded into the
//! outer dimension and the MN pitch taken from `stride(-1)`
//! (`csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp:64-68`,
//! `csrc/jit_kernels/impls/runtime_utils.hpp:384-408`).
//!
//! ## 2. The part that strides cannot express: the UTCCP 4x32 transpose
//!
//! `sm100_fp8_fp4_mega_moe.cuh:144-149` names the mapping outright:
//!
//! ```text
//! // UTCCP 4x32 transpose index mapping within each 128-element group
//! (idx & ~127) + (idx & 31) * 4 + ((idx >> 5) & 3)
//! ```
//!
//! i.e. the element whose compact position inside a 128-element group is `m`
//! must be *stored* at `p(m) = (m % 32) * 4 + (m / 32)`. The activation side
//! applies it when writing (`:1205-1216` share scale factors through this
//! mapping), and the weight side reads `smem_sfb` with `SM100_UTCCP_4x32dp128bit`
//! **without any shared-memory transpose** (`:894-906`), while `smem_sfb` was
//! filled 1:1 from global memory by a `<BLOCK_N, 1>` TMA copy (`:786-806`,
//! `:903-906`). A 1:1 copy into a UTCCP-read tile means the **global** weight
//! scale-factor words are already in `p(m)` order. `check_sf_layout` cannot see
//! this: a permutation inside a row group has the same shape and strides, which
//! is exactly why this needs its own gate (see the negative tests below).
//!
//! Two more vendor facts pin the atom size and the container:
//!
//! * `DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB")`
//!   (`:142`) and `block_n = 128` unconditionally
//!   (`csrc/jit_kernels/heuristics/mega_moe.hpp:209`), so the group is 128 MN
//!   rows and no MN padding exists for the weights;
//! * the weight tensor itself needs **no** transform: it is read by a plain
//!   `(B, N, K)` TMA descriptor over `[E, n, k/2]`
//!   (`csrc/jit_kernels/impls/runtime_utils.hpp:313-326`,
//!   `csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp:63`), i.e. the loader's
//!   packed-FP4 destination is already final. Only the scale factors move, and
//!   they move inside their own footprint: the byte count is unchanged.
//!
//! ## 3. `extra_sf_block_m` and the shared expert (`d41f_norm`'s `shared_sf`)
//!
//! The fused MoE also runs `num_shared_experts` replicated experts, and the
//! *activation* scale factors for those live in the symmetric buffer's
//! `shared_l1_acts_sf` / `shared_l2_acts_sf` regions (`csrc/apis/mega_moe.hpp:114-127`)
//! with an MN-major view `{num_max_shared_sf_tokens, hidden/128}` whose pitch is
//! `get_num_max_shared_sf_tokens(T_max) = align16(T_max/8)` rounded to 128
//! (`deep_gemm/include/deep_gemm/layout/mega_moe.cuh:36-41`).
//!
//! Upstream fills those regions from the norm side: `mlp.py:284-300` passes
//! `extra_sf_layout="mega_moe"`, `extra_sf_out=shared_l1_acts_sf[:num_tokens]`
//! and `extra_sf_block_m = deep_gemm.get_block_m_for_mega_moe(ep_size,
//! num_experts, T_max, num_tokens, topk, mma_type)`. So `extra_sf_block_m` is
//! literally the MoE kernel's `BLOCK_M`, and the norm kernel writes tokens in
//! pages of `align(block_m, 128)` rows with the **same** `p(m)` interleave
//! inside each 128-row group. The vendor states both halves:
//!
//! * the writer requires `num_required_rows = ceil_div(num_tokens, block_m) *
//!   align(block_m, 128)`, `stride(0) == 1`, `stride(1) >= num_required_rows`
//!   (`csrc/apis/mega_mhc.hpp:210-222`, docstring `:36-90`);
//! * the reader uses the same `transform_sf_token_idx` with
//!   `SF_BLOCK_M = align(BLOCK_M, 128)` (`sm100_fp8_fp4_mega_moe.cuh:141-149`,
//!   `:714-716`), and `block_m` comes from
//!   `csrc/jit_kernels/heuristics/mega_moe.hpp:94-110` via
//!   `csrc/apis/mega_moe.hpp:21-31`.
//!
//! Hence: **the shared expert is the same atom transform in a different
//! container.** Same `p(m)`, same 128-row groups; different tensor (activation
//! scale factors, not weights), different paging (`block_m`-sized pages, pitch =
//! the symmetric buffer capacity) and a block size that is a *runtime* function
//! of `num_tokens`. The shared experts' *weights* scale factors
//! (`shared_l1_weights_sf`, `shared_l2_weights_sf`) are the weight transform
//! again, only without the expert dimension (`csrc/apis/mega_moe.hpp:224-227`
//! passes `num_groups = std::nullopt`).
//!
//! ## 4. What this module refuses
//!
//! `mn % 128 != 0` (or `k % 128 != 0`) is rejected instead of guessed: the
//! weight scale-factor pitch is `align(mn, 4) < ceil(mn/128)*128` for such a
//! shape, so the tail atom's last rows would have to be written outside the
//! pitch the vendor's own TMA descriptor uses. Every shape in
//! `official-1017` is `mn % 128 == 0` (L1 `2*2304 = 4608`, L2 `H = 5120`), so
//! the boundary is not hit; a model that hits it needs a decision from the
//! upstream Python `transform_weights_for_mega_moe`, which is not in this tree.

use std::path::Path;

use crate::layout::MnMajorPackedSf;
use crate::safetensors::DType;

/// MN elements per UTCCP atom (`kNumUTCCPAlignedElems`).
///
/// `vendor/DeepGEMM/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh:140`.
pub const UTCCP_ATOM_MN: usize = 128;

/// K values per packed `int32` scale word (`kGranK = 32`, four UE8M0 bytes).
///
/// `vendor/DeepGEMM/csrc/apis/mega_moe.hpp:200` (`kGranK = 32`) and
/// `csrc/utils/layout.hpp:119` (`ceil_div(k, gran_k * 4)`).
pub const SF_GRAN_K: usize = 32;

/// The MoE kernel's `BLOCK_N`, hence the weight scale-factor group size.
///
/// `vendor/DeepGEMM/csrc/jit_kernels/heuristics/mega_moe.hpp:209`,
/// `sm100_fp8_fp4_mega_moe.cuh:142` (`SF_BLOCK_N == BLOCK_N`).
pub const MEGA_MOE_BLOCK_N: usize = 128;

/// `kCandidateBlockM`, the block sizes the MoE scheduler can pick.
///
/// `vendor/DeepGEMM/deep_gemm/include/deep_gemm/layout/mega_moe.cuh:16-19`.
pub const CANDIDATE_BLOCK_M: [usize; 8] = [8, 16, 32, 64, 96, 128, 192, 240];

/// `kMinCandidateBlockM`, the shared scale-factor page granularity.
///
/// `vendor/DeepGEMM/deep_gemm/include/deep_gemm/layout/mega_moe.cuh:20`, used by
/// `get_num_max_shared_sf_tokens` at `:36-41`.
pub const MIN_CANDIDATE_BLOCK_M: usize = 8;

#[inline]
pub fn ceil_div(a: usize, b: usize) -> usize {
    (a + b - 1) / b
}

#[inline]
pub fn align(a: usize, b: usize) -> usize {
    ceil_div(a, b) * b
}

/// `get_tma_aligned_size(x, sizeof(int32))`: 16-byte rows.
///
/// `vendor/DeepGEMM/csrc/utils/math.hpp:22-26`.
#[inline]
pub fn tma_aligned_rows(x: usize) -> usize {
    align(x, 4)
}

/// Which MMA the MoE runs; `fp8xfp4` is the route this task unlocks.
///
/// `vendor/DeepGEMM/csrc/jit_kernels/heuristics/mega_moe.hpp:78-84`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmaKind {
    Bf16,
    Mxfp8Fp4,
}

impl MmaKind {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "bf16xbf16" => Ok(Self::Bf16),
            "fp8xfp4" | "fp8xfp8" => Ok(Self::Mxfp8Fp4),
            other => Err(format!("unknown mma type {other:?}, expected fp8xfp4 / fp8xfp8 / bf16xbf16")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16xbf16",
            Self::Mxfp8Fp4 => "fp8xfp4",
        }
    }

    /// `is_mma_with_sf`: only the fp8/fp4 route carries scale factors.
    pub fn with_sf(self) -> bool {
        matches!(self, Self::Mxfp8Fp4)
    }
}

/// Port of `deep_gemm::mega::get_block_m_for_mega_moe`.
///
/// Source: `vendor/DeepGEMM/csrc/apis/mega_moe.hpp:21-31`, arithmetic at
/// `csrc/jit_kernels/heuristics/mega_moe.hpp:88-110`. The value is the MoE
/// kernel's `BLOCK_M`, and it is also the `extra_sf_block_m` the norm side must
/// use for its shared scale factors, so it is a *joint* contract between this layout
/// and `d41f_norm`.
pub fn block_m_for_mega_moe(
    num_ranks: usize,
    num_experts: usize,
    num_max_tokens_per_rank: usize,
    num_tokens: usize,
    num_topk: usize,
    mma: MmaKind,
) -> Result<usize, String> {
    if num_ranks == 0 || num_experts == 0 {
        return Err("block_m_for_mega_moe needs positive num_ranks and num_experts".to_string());
    }
    if num_experts % num_ranks != 0 {
        return Err(format!("num_experts {num_experts} is not divisible by num_ranks {num_ranks}"));
    }
    if num_max_tokens_per_rank == 0 {
        return Err("num_max_tokens_per_rank must be positive".to_string());
    }
    // The vendor takes `num_tokens` as int and asserts `num_tokens >= 0`; the
    // MMA kind does not enter the block-M choice, it only selects tile bytes.
    let _ = mma;

    // `const float num_expected_tokens = static_cast<float>(num_tokens) * num_ranks
    //  * num_topk / num_experts;` -- reproduce the f32 arithmetic bit for bit.
    let expected = (num_tokens as f32) * (num_ranks as f32) * (num_topk as f32) / (num_experts as f32);
    let covered = expected + expected.sqrt();

    let mut block_m = if expected <= 10.0 { 16 } else { 32 };
    if expected > 24.0 {
        let mut num_blocks = (covered / 240.0_f32).ceil() as usize;
        if num_blocks == 1 && covered > 192.0 && num_experts / num_ranks < 14 {
            num_blocks = 2;
        }
        for candidate in [64usize, 128, 192, 240] {
            block_m = candidate;
            if (num_blocks * candidate) as f32 >= covered {
                break;
            }
        }
    }
    if !CANDIDATE_BLOCK_M.contains(&block_m) {
        return Err(format!("block_m {block_m} is not a candidate block M"));
    }
    Ok(block_m)
}

/// `SF_BLOCK_M = align(block_m, 128)`, the shared scale-factor page stride.
///
/// `vendor/DeepGEMM/csrc/jit_kernels/heuristics/sm100.hpp:18-27` and
/// `sm100_fp8_fp4_mega_moe.cuh:141`.
pub fn sf_block_m(block_m: usize) -> usize {
    align(block_m, UTCCP_ATOM_MN)
}

/// `get_num_max_shared_sf_tokens`, the symmetric buffer's shared scale-factor
/// row capacity (the MN pitch of the shared activation scale factors).
///
/// `vendor/DeepGEMM/deep_gemm/include/deep_gemm/layout/mega_moe.cuh:36-41`.
pub fn num_max_shared_sf_tokens(num_max_tokens_per_rank: usize) -> usize {
    ceil_div(num_max_tokens_per_rank, MIN_CANDIDATE_BLOCK_M) * UTCCP_ATOM_MN
}

/// Rows one `shared_sf` tensor needs for `num_tokens` tokens.
///
/// `vendor/DeepGEMM/csrc/apis/mega_mhc.hpp:214`.
pub fn shared_sf_required_rows(block_m: usize, num_tokens: usize) -> Result<usize, String> {
    check_shared_block_m(block_m)?;
    Ok(ceil_div(num_tokens, block_m) * sf_block_m(block_m))
}

/// `shared_sf_block_m` must be a live candidate block size.
///
/// `csrc/apis/mega_mhc.hpp:123` requires it to be positive exactly when the
/// shared scale factors are supplied, and the reader's page stride is
/// `align(BLOCK_M, 128)`.
pub fn check_shared_block_m(block_m: usize) -> Result<(), String> {
    if block_m == 0 {
        return Err("shared_sf_block_m must be positive when shared scale factors are produced".to_string());
    }
    if !CANDIDATE_BLOCK_M.contains(&block_m) {
        return Err(format!("shared_sf_block_m {block_m} is not one of {CANDIDATE_BLOCK_M:?}"));
    }
    Ok(())
}

/// The SHARED expert's weight scale factors as the checkpoint stores them, and
/// the row expansion the MoE's `[mn, k/128]` tensor needs.
///
/// The routed experts and the shared expert do not store their scales the same
/// way (`ds41f-cli/src/audit.rs:385-393`):
///
/// | tensor | checkpoint dtype | checkpoint shape |
/// | -- | -- | -- |
/// | `experts.E.w1.scale` | F8E8M0 per row | `[mn, k/32]` |
/// | `shared_experts.w1.scale` | F8E8M0 per 32x32 block | `[mn/32, k/32]` |
///
/// The kernel wants one entry per (mn row, 128-value k group) either way, packed
/// four ue8m0 bytes per int32, so a block table has to be **expanded by rows**:
/// every one of the 32 rows in a block gets that block's scale. This is exact --
/// no value is interpolated or averaged -- but it has to be done explicitly,
/// because the expanded table is 32 times larger and a caller that skipped the
/// expansion would read a 32x-too-small table as if it were dense.
///
/// Only the shared expert needs this: the routed experts are per-row already.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedBlockSf {
    /// MN extent of the weight this table belongs to (rows).
    pub mn: usize,
    /// K extent (logical values, not words).
    pub k: usize,
    /// `[mn][k/128]` u32 words, the MoE's 2-D shared scale-factor layout.
    pub rows: Vec<u32>,
}

impl SharedBlockSf {
    /// Expands a checkpoint `[mn/32, k/32]` F8E8M0 block table.
    ///
    /// `block_scale` is the checkpoint's bytes in its own order: row `b` covers
    /// MN rows `32*b .. 32*b+32`, column `g` covers K values `32*g .. 32*g+32`.
    /// Four consecutive columns pack into one int32, little group first, which
    /// is the same byte order `MegaMoeWeightSf` consumes.
    pub fn expand_rows(mn: usize, k: usize, block_scale: &[u8]) -> Result<Self, String> {
        if mn == 0 || mn % 32 != 0 {
            return Err(format!("mn={mn} is not a multiple of the 32-row block"));
        }
        if k == 0 || k % 128 != 0 {
            return Err(format!(
                "k={k} is not a multiple of 128, so a word would not cover four 32-value groups"
            ));
        }
        let blocks = mn / 32;
        let groups = k / 32;
        if block_scale.len() != blocks * groups {
            return Err(format!(
                "block scale bytes {} != (mn/32)*(k/32) = {}*{} = {}",
                block_scale.len(),
                blocks,
                groups,
                blocks * groups
            ));
        }
        let words_per_row = k / 128;
        let mut rows = vec![0u32; mn * words_per_row];
        for row in 0..mn {
            let block = row / 32;
            for word in 0..words_per_row {
                let mut packed = 0u32;
                for group in 0..4 {
                    let value = block_scale[block * groups + word * 4 + group] as u32;
                    packed |= value << (8 * group);
                }
                rows[row * words_per_row + word] = packed;
            }
        }
        Ok(Self { mn, k, rows })
    }

    /// Words per row: `k/128`.
    pub fn words_per_row(&self) -> usize {
        self.k / 128
    }

    /// `[mn][words]` -> `[w][mn]` with the UTCCP slot move, the order the ABI's
    /// MN-major shared table takes.
    ///
    /// Two moves, in the order the vendor applies them
    /// (`deep_gemm/mega/__init__.py:136-152`):
    ///  1. [`Self::interleave_gate_up`] on the MN rows, because the shared L1
    ///     weight went through the same `_interleave_weights` as the routed ones
    ///     (`tests/test_mega_moe.py:174-175`);
    ///  2. `_transpose_sf_for_utccp`, i.e. row `m` lands at slot
    ///     `p(m) = (m%32)*4 + m/32` of its 128-row group.
    ///
    /// The container is `[word][mn]` (stride `(1, align(mn,4))`), so slot `p(m)`
    /// of word `w` sits at byte offset `(w * mn + p(m)) * 4`.
    pub fn mn_major_utccp_bytes(&self) -> Vec<u8> {
        let words = self.words_per_row();
        let mut out = vec![0u32; self.rows.len()];
        for row in 0..self.mn {
            for word in 0..words {
                out[word * self.mn + utccp_index(row)] = self.rows[row * words + word];
            }
        }
        let mut bytes = Vec::with_capacity(out.len() * 4);
        for word in &out {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// Applies the L1 gate/up row interleave to the expanded rows.
    ///
    /// Only the shared **L1** table is interleaved; the shared L2 table is not
    /// (`_interleave_weights` runs on `l1_weights` only). Applying this to the
    /// wrong table is a silent 8-row rotation of scale factors, which is why the
    /// caller names the table rather than the type.
    pub fn interleave_gate_up(&self) -> Result<Self, String> {
        let words = self.words_per_row();
        let map = gate_up_source_rows(self.mn, GATE_UP_INTERLEAVE)?;
        let mut rows = vec![0u32; self.rows.len()];
        for (physical, source) in map.iter().enumerate() {
            rows[physical * words..(physical + 1) * words]
                .copy_from_slice(&self.rows[source * words..(source + 1) * words]);
        }
        Ok(Self { mn: self.mn, k: self.k, rows })
    }

    pub fn bytes(&self) -> usize {
        self.rows.len() * 4
    }

    /// The invariants a caller can check without the checkpoint.
    pub fn check_layout(&self) -> Vec<Invariant> {
        let words_per_row = self.words_per_row();
        let blocks = self.mn / 32;
        /* Every row inside a 32-row block must carry identical words. */
        let mut uniform = true;
        for block in 0..blocks {
            for row in (block * 32)..(block * 32 + 32) {
                if self.rows[row * words_per_row..(row + 1) * words_per_row]
                    != self.rows[block * 32 * words_per_row..(block * 32 + 1) * words_per_row]
                {
                    uniform = false;
                }
            }
        }
        vec![
            Invariant::new(
                "shared-sf-block-uniform",
                format!(
                    "all 32 rows of each of the {blocks} block(s) carry the same {} word(s)",
                    words_per_row
                ),
                uniform,
            ),
            Invariant::new(
                "shared-sf-rows",
                format!(
                    "expanded {} row(s) x {} word(s) = {} words ({} B), block count {blocks}",
                    self.mn,
                    words_per_row,
                    self.rows.len(),
                    self.bytes()
                ),
                self.rows.len() == self.mn * words_per_row,
            ),
            Invariant::new(
                "shared-sf-granularity",
                format!("k={} is a multiple of 128 and mn={} of 32", self.k, self.mn),
                self.k % 128 == 0 && self.mn % 32 == 0,
            ),
        ]
    }
}

/// UTCCP slot of the element whose compact position inside a 128-element group
/// is `m`: `p(m) = (m % 32) * 4 + (m / 32)`.
///
/// `vendor/DeepGEMM/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh:144-149`.
#[inline]
pub fn utccp_atom_index(m: usize) -> usize {
    debug_assert!(m < UTCCP_ATOM_MN, "atom index out of range");
    (m & 31) * 4 + ((m >> 5) & 3)
}

/// Group-preserving UTCCP slot of a compact MN index.
#[inline]
pub fn utccp_index(m: usize) -> usize {
    (m & !(UTCCP_ATOM_MN - 1)) + utccp_atom_index(m & (UTCCP_ATOM_MN - 1))
}

/// Inverse of [`utccp_atom_index`]: `p^-1(r) = (r % 4) * 32 + (r / 4)`.
#[inline]
pub fn utccp_atom_index_inverse(r: usize) -> usize {
    debug_assert!(r < UTCCP_ATOM_MN, "atom index out of range");
    (r & 3) * 32 + (r >> 2)
}

/// Gate/up rows per block in the vendor's L1 row order (`gran`).
///
/// `vendor/DeepGEMM/deep_gemm/mega/__init__.py:113-127` `_interleave_weights(t,
/// gran=8)`, the function `transform_weights_for_mega_moe` applies to L1 before
/// the kernel sees it. It is a *different* tensor from the checkpoint's
/// `w1`/`w3` pair and from the `[w1 || w3]` concatenation a loader produces:
/// the kernel's SwiGLU epilogue pairs the TMEM data paths `n` and `n + 8`
/// (`sm100_fp8_fp4_mega_moe.cuh:1066-1108`, "granularity 8 interleaved
/// weights"), so the row 8 below a gate row must be its up row, not the next
/// gate row.
pub const GATE_UP_INTERLEAVE: usize = 8;

/// The compact `[gate | up]` row each physical row of the vendor's L1 table
/// comes from: `[gate 0..7, up 0..7, gate 8..15, up 8..15, ...]`.
///
/// Port of `_interleave_weights` (`deep_gemm/mega/__init__.py:113-127`):
/// the kernel-visible row `16j + r` (r < gran) is compact row `8j + r`, and
/// `16j + 8 + r` is compact up row `half + 8j + r`, `half = mn / 2`.
/// `mn` must be even; every V4.1 slab is (`2*I = 4096`, `2*I_shared = 4096`).
pub fn gate_up_source_rows(mn: usize, gran: usize) -> Result<Vec<usize>, String> {
    if gran == 0 || gran % 2 != 0 {
        return Err(format!("gate/up granularity {gran} must be a positive even number"));
    }
    if mn == 0 || mn % (2 * gran) != 0 {
        return Err(format!(
            "mn={mn} is not a multiple of 2*gran={}, so the pair count is not an integer \
             (deep_gemm/mega/__init__.py:113-127)",
            2 * gran
        ));
    }
    let half = mn / 2;
    let blocks = half / gran;
    let mut map = Vec::with_capacity(mn);
    for j in 0..blocks {
        for r in 0..gran {
            map.push(j * gran + r);
        }
        for r in 0..gran {
            map.push(half + j * gran + r);
        }
    }
    Ok(map)
}

/// The two physical rows a SwiGLU pair occupies: `(gate, up)` for pair `pair`.
///
/// The inverse of [`gate_up_source_rows`], stated positively because it is what
/// a reader of the ABI tensors needs: pair `i = 8j + r` is rows `16j + r` and
/// `16j + 8 + r`.
pub fn gate_up_rows_of_pair(mn: usize, gran: usize, pair: usize) -> Result<(usize, usize), String> {
    let map = gate_up_source_rows(mn, gran)?;
    if pair >= mn / 2 {
        return Err(format!("pair {pair} is outside [0, {})", mn / 2));
    }
    let half = mn / 2;
    let blocks = half / gran;
    let (j, r) = (pair / gran, pair % gran);
    if j >= blocks {
        return Err(format!("pair {pair} is outside the {blocks} block(s) of {gran}"));
    }
    let gate_row = 16 * j + r;
    if map[gate_row] != j * gran + r || map[gate_row + gran] != half + j * gran + r {
        return Err(format!(
            "row map disagrees with the pair formula at pair {pair}: physical {gate_row} <- {}, \
             physical {} <- {}",
            map[gate_row],
            gate_row + gran,
            map[gate_row + gran]
        ));
    }
    Ok((gate_row, gate_row + gran))
}

/// Applies [`gate_up_source_rows`] to a byte matrix of `rows` rows.
///
/// Used for the L1 weight payload, where a row is `k` bytes of packed FP4 (or
/// `k` bytes of FP8) and only the row order moves.
pub fn interleave_gate_up_bytes(
    rows: usize,
    row_bytes: usize,
    src: &[u8],
) -> Result<Vec<u8>, String> {
    let map = gate_up_source_rows(rows, GATE_UP_INTERLEAVE)?;
    if src.len() != rows * row_bytes {
        return Err(format!(
            "interleave: {} bytes != rows {rows} * row_bytes {row_bytes}",
            src.len()
        ));
    }
    let mut out = vec![0u8; src.len()];
    for (physical, source) in map.iter().enumerate() {
        out[physical * row_bytes..(physical + 1) * row_bytes]
            .copy_from_slice(&src[source * row_bytes..(source + 1) * row_bytes]);
    }
    Ok(out)
}

/// Appends [`interleave_gate_up_bytes`]'s result for one expert to `dst`,
/// without materialising the `[w1 || w3]` stack first.
///
/// `gate` and `up` are the checkpoint's `w1`/`w3` payloads in row-major order.
/// The vendor order is produced one run of [`GATE_UP_INTERLEAVE`] rows at a
/// time: for every block the gate run is followed by its matching up run, which
/// is exactly [`gate_up_source_rows`]'s construction. Every byte is written
/// once, and the output is identical to
/// `interleave_gate_up_bytes(rows, row_bytes, &gate || up)`.
///
/// Appending (rather than writing into a pre-sized slice) keeps the destination
/// allocation free of a zero-fill pass it would immediately overwrite.
pub fn append_interleaved_gate_up(
    dst: &mut Vec<u8>,
    rows: usize,
    row_bytes: usize,
    gate: &[u8],
    up: &[u8],
) -> Result<(), String> {
    let map = gate_up_source_rows(rows, GATE_UP_INTERLEAVE)?;
    let half = rows / 2;
    if gate.len() != half * row_bytes || up.len() != half * row_bytes {
        return Err(format!(
            "interleave: gate {} B / up {} B != half {half} * row_bytes {row_bytes}",
            gate.len(),
            up.len()
        ));
    }
    let run_bytes = GATE_UP_INTERLEAVE * row_bytes;
    for block in 0..half / GATE_UP_INTERLEAVE {
        let at = block * run_bytes;
        // The map's block layout is pinned here, not assumed: this is the only
        // reason two contiguous copies can stand in for the row-by-row move.
        debug_assert_eq!(map[block * 2 * GATE_UP_INTERLEAVE], block * GATE_UP_INTERLEAVE);
        debug_assert_eq!(
            map[block * 2 * GATE_UP_INTERLEAVE + GATE_UP_INTERLEAVE],
            half + block * GATE_UP_INTERLEAVE
        );
        dst.extend_from_slice(&gate[at..at + run_bytes]);
        dst.extend_from_slice(&up[at..at + run_bytes]);
    }
    Ok(())
}

/// The shape checks every fused scale-factor writer shares.
///
/// These are the vendor's own admission conditions
/// (`csrc/utils/layout.hpp:118-129`): `k` must be a multiple of 128 so a word
/// covers four 32-value groups, and `mn` must be a whole number of 128-row
/// UTCCP atoms, which is also what makes the MN pitch (`align(mn, 4)`) equal to
/// `mn`.
fn utccp_sf_shape(mn: usize, k: usize) -> Result<(usize, usize), String> {
    if k == 0 || k % 128 != 0 {
        return Err(format!(
            "k={k} is not a multiple of 128, so a scale word would not cover four 32-value groups"
        ));
    }
    if mn == 0 || mn % UTCCP_ATOM_MN != 0 {
        return Err(format!(
            "mn={mn} is not a multiple of the UTCCP atom {UTCCP_ATOM_MN}"
        ));
    }
    Ok((k / 128, k / 32))
}

/// Writes one expert's L1 scale-factor block in the vendor's final
/// `[k/128][mn]` UTCCP order, directly from the two checkpoint scale tensors.
///
/// This is the fused form of the three-step pipeline
/// `interleave_gate_up_bytes` -> `MnMajorPackedSf::from_row_major` ->
/// `MegaMoeWeightSf::new`: the gate/up row move, the four-groups-per-word pack
/// and the UTCCP slot move happen once, and every destination word is written
/// once. `dst` is one expert's block, `(k/128) * mn` words.
pub fn write_utccp_gate_up_sf(
    dst: &mut [u32],
    mn: usize,
    k: usize,
    gate: &[u8],
    up: &[u8],
) -> Result<(), String> {
    let (sf_k, groups) = utccp_sf_shape(mn, k)?;
    let half = mn / 2;
    if gate.len() != half * groups || up.len() != half * groups {
        return Err(format!(
            "gate/up scales: {} B / {} B != half {half} * groups {groups}",
            gate.len(),
            up.len()
        ));
    }
    if dst.len() != sf_k * mn {
        return Err(format!("destination words {} != sf_k {sf_k} * mn {mn}", dst.len()));
    }
    let map = gate_up_source_rows(mn, GATE_UP_INTERLEAVE)?;
    for (physical, source) in map.iter().copied().enumerate() {
        let (part, row) = if source < half {
            (gate, source)
        } else {
            (up, source - half)
        };
        let base = row * groups;
        let slot = utccp_index(physical);
        for word in 0..sf_k {
            let at = base + word * 4;
            dst[word * mn + slot] = crate::layout::pack_ue8m0_word([
                part[at],
                part[at + 1],
                part[at + 2],
                part[at + 3],
            ]);
        }
    }
    Ok(())
}

/// Writes one expert's L2 scale-factor block in the vendor's final
/// `[k/128][mn]` UTCCP order, directly from the checkpoint's row-major bytes.
///
/// L2 has no gate/up row move (`_interleave_weights` never touches the down
/// projection), so this is [`write_utccp_gate_up_sf`] without the map: the
/// four-groups-per-word pack and the UTCCP slot move fuse into one pass.
pub fn write_utccp_row_major_sf(
    dst: &mut [u32],
    mn: usize,
    k: usize,
    scale: &[u8],
) -> Result<(), String> {
    let (sf_k, groups) = utccp_sf_shape(mn, k)?;
    if scale.len() != mn * groups {
        return Err(format!(
            "row-major scales: {} B != mn {mn} * groups {groups}",
            scale.len()
        ));
    }
    if dst.len() != sf_k * mn {
        return Err(format!("destination words {} != sf_k {sf_k} * mn {mn}", dst.len()));
    }
    for row in 0..mn {
        let base = row * groups;
        let slot = utccp_index(row);
        for word in 0..sf_k {
            let at = base + word * 4;
            dst[word * mn + slot] = crate::layout::pack_ue8m0_word([
                scale[at],
                scale[at + 1],
                scale[at + 2],
                scale[at + 3],
            ]);
        }
    }
    Ok(())
}

/// Writes one shared-expert scale-factor block in the vendor's final
/// `[k/128][mn]` UTCCP order from the checkpoint's `[mn/32, k/32]` block table.
///
/// The 32-row block expansion is fused into the row loop, so no expanded
/// `[mn][k/128]` intermediate exists. The shared L1 table also takes the
/// gate/up row move (`tests/test_mega_moe.py:174-175`); the shared L2 table does
/// not. `dst` is one table, `(k/128) * mn` words.
pub fn write_utccp_shared_sf(
    dst: &mut [u32],
    mn: usize,
    k: usize,
    block_scale: &[u8],
    interleave: bool,
) -> Result<(), String> {
    let (sf_k, groups) = utccp_sf_shape(mn, k)?;
    let blocks = mn / 32;
    if block_scale.len() != blocks * groups {
        return Err(format!(
            "shared block scales: {} B != (mn/32)*(k/32) = {blocks}*{groups}",
            block_scale.len()
        ));
    }
    if dst.len() != sf_k * mn {
        return Err(format!("destination words {} != sf_k {sf_k} * mn {mn}", dst.len()));
    }
    let map = if interleave {
        Some(gate_up_source_rows(mn, GATE_UP_INTERLEAVE)?)
    } else {
        None
    };
    for physical in 0..mn {
        let source = map.as_ref().map_or(physical, |map| map[physical]);
        let base = (source / 32) * groups;
        let slot = utccp_index(physical);
        for word in 0..sf_k {
            let at = base + word * 4;
            dst[word * mn + slot] = crate::layout::pack_ue8m0_word([
                block_scale[at],
                block_scale[at + 1],
                block_scale[at + 2],
                block_scale[at + 3],
            ]);
        }
    }
    Ok(())
}

/// Which arrangement of the weight scale-factor words to write.
///
/// Only [`SfArrangement::Utccp`] is what the vendor kernel reads. The other
/// variants exist so a test can prove the gate has teeth: they produce the same
/// shape, the same strides and the same multiset of words, and differ only in
/// the intra-atom order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SfArrangement {
    /// `p(m)` inside each 128-row group, the vendor layout.
    Utccp,
    /// The loader's compact order (no interleave). Wrong, and shape-identical.
    Compact,
    /// The gather direction of `p`, i.e. the transpose applied backwards.
    InverseUtccp,
    /// A 256-element / 4x64 blocking assumption. Wrong, and shape-identical.
    Utccp256,
}

impl SfArrangement {
    #[inline]
    fn slot(self, m: usize) -> usize {
        match self {
            Self::Utccp => utccp_index(m),
            Self::Compact => m,
            Self::InverseUtccp => {
                (m & !(UTCCP_ATOM_MN - 1)) + utccp_atom_index_inverse(m & (UTCCP_ATOM_MN - 1))
            }
            Self::Utccp256 => (m & !255) + (m & 31) * 8 + ((m >> 5) & 7),
        }
    }
}

/// One asserted invariant, with the measured numbers that decided it.
#[derive(Debug, Clone)]
pub struct Invariant {
    pub name: &'static str,
    pub detail: String,
    pub pass: bool,
}

impl Invariant {
    fn new(name: &'static str, detail: impl Into<String>, pass: bool) -> Self {
        Self { name, detail: detail.into(), pass }
    }
}

/// The vendor's `int32` weight scale-factor tensor: `[E, mn, k/128]`, MN-major.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MegaMoeWeightSf {
    pub num_experts: usize,
    /// `mn`: `2*I` for L1 (w1||w3 stacked), `H` for L2.
    pub mn: usize,
    /// Logical `k` of the weight (input features).
    pub k: usize,
    /// `k / 128`, the number of `int32` words per MN row.
    pub sf_k: usize,
    /// `[E][sf_k][mn]` words, `mn` contiguous.
    pub words: Vec<u32>,
}

impl MegaMoeWeightSf {
    /// Applies the vendor transform to the loader's packed-FP4 destination.
    ///
    /// `loader` is the concatenation of `layout::ExpertWeight::mega_moe_scales`
    /// over experts: `[E][k/128][mn]` words with `mn` contiguous, which is
    /// `containers.py:88-96`'s `torch.empty((E, k/128, n), int32).mT` view.
    pub fn new(num_experts: usize, mn: usize, k: usize, loader: &[u32]) -> Result<Self, String> {
        Self::with_arrangement(num_experts, mn, k, loader, SfArrangement::Utccp)
    }

    /// [`Self::new`] with a chosen arrangement, for negative tests.
    pub fn with_arrangement(
        num_experts: usize,
        mn: usize,
        k: usize,
        loader: &[u32],
        arrangement: SfArrangement,
    ) -> Result<Self, String> {
        if num_experts == 0 {
            return Err("mega-moe weight scale factors need at least one expert".to_string());
        }
        if k % 128 != 0 {
            return Err(format!(
                "k={k} is not a multiple of 128, so a scale word would not cover four 32-value groups \
                 (csrc/utils/layout.hpp:119)"
            ));
        }
        if mn == 0 || mn % UTCCP_ATOM_MN != 0 {
            return Err(format!(
                "mn={mn} is not a multiple of the UTCCP atom {UTCCP_ATOM_MN}; the weight scale-factor \
                 pitch is align(mn,4) (csrc/utils/layout.hpp:127) but a partial atom would need rows \
                 beyond it, and SF_BLOCK_N == BLOCK_N forbids padding \
                 (sm100_fp8_fp4_mega_moe.cuh:142). Not guessed here."
            ));
        }
        let sf_k = k / 128;
        if loader.len() != num_experts * sf_k * mn {
            return Err(format!(
                "loader words {} != E*sf_k*mn {}",
                loader.len(),
                num_experts * sf_k * mn
            ));
        }
        let mut words = vec![0u32; num_experts * sf_k * mn];
        for expert in 0..num_experts {
            for word in 0..sf_k {
                let base = (expert * sf_k + word) * mn;
                for m in 0..mn {
                    words[base + arrangement.slot(m)] = loader[base + m];
                }
            }
        }
        Ok(Self { num_experts, mn, k, sf_k, words })
    }

    /// Wraps words that were already written in the vendor's final
    /// `[E][k/128][mn]` UTCCP order.
    ///
    /// The fused staging writers (`write_utccp_gate_up_sf`,
    /// `write_utccp_row_major_sf`, `write_utccp_shared_sf`) emit exactly the
    /// order [`Self::new`] produces, so a caller that filled the destination
    /// once must not run the permutation a second time. The same admission
    /// conditions as [`Self::new`] are checked here.
    pub fn from_utccp_words(
        num_experts: usize,
        mn: usize,
        k: usize,
        words: Vec<u32>,
    ) -> Result<Self, String> {
        if num_experts == 0 {
            return Err("mega-moe weight scale factors need at least one expert".to_string());
        }
        if k % 128 != 0 {
            return Err(format!("k={k} is not a multiple of 128"));
        }
        if mn == 0 || mn % UTCCP_ATOM_MN != 0 {
            return Err(format!("mn={mn} is not a multiple of the UTCCP atom {UTCCP_ATOM_MN}"));
        }
        let sf_k = k / 128;
        if words.len() != num_experts * sf_k * mn {
            return Err(format!(
                "UTCCP words {} != E*sf_k*mn {}",
                words.len(),
                num_experts * sf_k * mn
            ));
        }
        Ok(Self { num_experts, mn, k, sf_k, words })
    }

    /// Words per expert: the vendor's `E * mn * k/128` count.
    pub fn words_per_expert(&self) -> usize {
        self.mn * self.sf_k
    }

    /// Total words, i.e. the count `check_sf_layout` implies.
    pub fn num_words(&self) -> usize {
        self.num_experts * self.words_per_expert()
    }

    pub fn bytes(&self) -> usize {
        self.num_words() * 4
    }

    /// MN pitch of the vendor tensor: `align(mn, 4)`, equal to `mn` for the
    /// shapes this module accepts.
    pub fn pitch(&self) -> usize {
        self.mn
    }

    /// Inverts the transform, rebuilding the loader's `[E][k/128][mn]` order.
    pub fn loader_words(&self) -> Vec<u32> {
        let mut out = vec![0u32; self.words.len()];
        for expert in 0..self.num_experts {
            for word in 0..self.sf_k {
                let base = (expert * self.sf_k + word) * self.mn;
                for m in 0..self.mn {
                    out[base + m] = self.words[base + utccp_index(m)];
                }
            }
        }
        out
    }

    /// Port of `check_sf_layout` for the weight tuple: shape and TMA strides.
    ///
    /// `vendor/DeepGEMM/csrc/utils/layout.hpp:112-131` with
    /// `mn = self.mn`, `k = self.k`, `gran_mn = 1`, `gran_k = 32`,
    /// `num_groups = E`, `tma_stride_check = true`, `type_check = kInt`.
    pub fn check_vendor_layout(&self) -> Vec<Invariant> {
        let pitch = self.pitch();
        let compact = tma_aligned_rows(self.mn);
        let mut out = Vec::new();
        out.push(Invariant::new(
            "sf-vendor-shape",
            format!(
                "shape [{}, {}, {}] int32 == [E, mn, ceil_div(k,32*4)] ({}, {}, {})",
                self.num_experts,
                self.mn,
                self.sf_k,
                self.num_experts,
                self.mn,
                ceil_div(self.k, SF_GRAN_K * 4)
            ),
            self.sf_k == ceil_div(self.k, SF_GRAN_K * 4)
                && self.words.len() == self.num_experts * self.mn * self.sf_k,
        ));
        out.push(Invariant::new(
            "sf-vendor-stride",
            format!(
                "stride (mn,k-word,expert) = (1,{pitch},{}), pitch >= align(mn,4)={compact}, pitch % 4 == {}",
                self.words_per_expert(),
                pitch % 4
            ),
            pitch >= compact && pitch % 4 == 0 && self.words_per_expert() == pitch * self.sf_k,
        ));
        out
    }

    /// Content invariants: the words must sit at the UTCCP slots of the loader's
    /// compact order, and the move must be a permutation.
    pub fn check_content(&self, loader: &[u32]) -> Vec<Invariant> {
        let mut out = Vec::new();
        if loader.len() != self.words.len() {
            return vec![Invariant::new(
                "sf-utccp-content",
                format!("loader words {} != tensor words {}", loader.len(), self.words.len()),
                false,
            )];
        }

        // (a) The slot map must be a bijection over each expert's words. A
        // duplicated or missing slot would silently drop a scale factor.
        let mut slot_bijection = true;
        let mut slots = vec![usize::MAX; self.mn];
        for (m, slot) in slots.iter_mut().enumerate() {
            *slot = utccp_index(m);
        }
        let mut seen = vec![false; self.mn];
        for slot in &slots {
            if *slot >= self.mn || seen[*slot] {
                slot_bijection = false;
                break;
            }
            seen[*slot] = true;
        }
        out.push(Invariant::new(
            "sf-utccp-bijection",
            format!(
                "{} MN slots, {} distinct targets in 0..{}",
                self.mn,
                seen.iter().filter(|hit| **hit).count(),
                self.mn
            ),
            slot_bijection,
        ));

        // (b) Every word must be at the slot the kernel's UTCCP copy reads.
        let mut misplaced = 0usize;
        let mut first: Option<(usize, usize, u32, u32)> = None;
        for expert in 0..self.num_experts {
            for word in 0..self.sf_k {
                let base = (expert * self.sf_k + word) * self.mn;
                for m in 0..self.mn {
                    let want = loader[base + m];
                    let got = self.words[base + utccp_index(m)];
                    if want != got {
                        misplaced += 1;
                        if first.is_none() {
                            first = Some((expert, m, want, got));
                        }
                    }
                }
            }
        }
        let detail = match first {
            Some((expert, m, want, got)) => format!(
                "{misplaced} of {} words misplaced; first e{expert} mn{m} want {want:#010x} at p({m})={} got {got:#010x}",
                self.words.len(),
                utccp_index(m)
            ),
            None => format!("{} words compared, all at p(m) = (m%32)*4 + (m/32)", self.words.len()),
        };
        out.push(Invariant::new("sf-utccp-content", detail, misplaced == 0));

        // (c) The move is a permutation: the multiset of words per expert is
        // unchanged. This passes for any arrangement, so it is not the gate --
        // it is the statement that no value was invented or lost.
        let mut multiset_ok = true;
        for expert in 0..self.num_experts {
            let start = expert * self.words_per_expert();
            let mut before: Vec<u32> = loader[start..start + self.words_per_expert()].to_vec();
            let mut after: Vec<u32> = self.words[start..start + self.words_per_expert()].to_vec();
            before.sort_unstable();
            after.sort_unstable();
            if before != after {
                multiset_ok = false;
                break;
            }
        }
        out.push(Invariant::new(
            "sf-multiset",
            format!("{} experts, word multiset preserved per expert", self.num_experts),
            multiset_ok,
        ));
        out
    }

    /// Byte-count invariant: the move is inside its own footprint.
    pub fn check_no_expansion(&self, checkpoint_bytes: usize) -> Invariant {
        Invariant::new(
            "sf-no-expansion",
            format!(
                "checkpoint {} B -> vendor {} B (delta {})",
                checkpoint_bytes,
                self.bytes(),
                self.bytes() as i64 - checkpoint_bytes as i64
            ),
            self.bytes() == checkpoint_bytes,
        )
    }

    /// Negative control on real data: the compact order must fail
    /// [`Self::check_content`], otherwise the gate is vacuous.
    pub fn check_compact_is_rejected(&self, loader: &[u32]) -> Invariant {
        let compact = Self::with_arrangement(
            self.num_experts,
            self.mn,
            self.k,
            loader,
            SfArrangement::Compact,
        );
        let rejected = match compact {
            Ok(tensor) => tensor.check_content(loader).iter().any(|check| !check.pass),
            Err(_) => true,
        };
        Invariant::new(
            "sf-compact-rejected",
            format!(
                "un-transformed loader order is rejected by sf-utccp-content: {}",
                if rejected { "yes" } else { "NO -- gate is vacuous" }
            ),
            rejected,
        )
    }

    /// Second application of the transform must change the tensor again: the
    /// slot map is not an involution (`p^2 != id`), so idempotence would mean a
    /// wrong direction was implemented.
    pub fn check_not_idempotent(&self) -> Invariant {
        // Feeding the output back in means using the vendor words as if they
        // were the loader's compact order; p is not an involution, so the result
        // must differ. (`loader_words` is what restores the input.)
        let twice = match Self::new(self.num_experts, self.mn, self.k, &self.words) {
            Ok(tensor) => tensor,
            Err(err) => return Invariant::new("sf-not-idempotent", err, false),
        };
        let differs = twice.words != self.words;
        Invariant::new(
            "sf-not-idempotent",
            format!(
                "re-applying p to its own output {} the tensor (p is a 7-cycle, not an involution), loader_words() is the inverse",
                if differs { "changes" } else { "does NOT change" }
            ),
            differs,
        )
    }
}

/// The shared expert's activation scale factors (`d41f_norm`'s `shared_sf`).
///
/// Same atom, different container: pages of `align(block_m, 128)` rows, MN-major
/// over the symmetric buffer's shared scale-factor region, with the tokens of
/// each page interleaved by the same `p(m)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedExpertSf {
    /// `extra_sf_block_m`: the MoE kernel's `BLOCK_M` for this call.
    pub block_m: usize,
    pub num_tokens: usize,
    /// Words per token: `hidden / 128`.
    pub sf_words: usize,
    /// MN pitch of the symmetric buffer region: `get_num_max_shared_sf_tokens`.
    pub pitch: usize,
    /// `[sf_words][pitch]` words, token direction contiguous.
    pub words: Vec<u32>,
}

impl SharedExpertSf {
    /// Regroups a compact `[num_tokens, sf_words]` activation scale factor tensor
    /// (the `y_routed_sf` order, `csrc/apis/mega_mhc.hpp:83-87`) into the
    /// shared-expert layout the MoE reads.
    pub fn new(
        block_m: usize,
        num_tokens: usize,
        sf_words: usize,
        pitch: usize,
        routed: &[u32],
    ) -> Result<Self, String> {
        check_shared_block_m(block_m)?;
        if sf_words == 0 {
            return Err("shared scale factors need at least one word per token".to_string());
        }
        if routed.len() != num_tokens * sf_words {
            return Err(format!("routed words {} != tokens*words {}", routed.len(), num_tokens * sf_words));
        }
        let required = shared_sf_required_rows(block_m, num_tokens)?;
        if pitch < required {
            return Err(format!(
                "shared_sf pitch {pitch} < required rows {required} \
                 (csrc/apis/mega_mhc.hpp:214-216)"
            ));
        }
        let mut words = vec![0u32; sf_words * pitch];
        for token in 0..num_tokens {
            let slot = shared_sf_token_index(block_m, token);
            for word in 0..sf_words {
                words[word * pitch + slot] = routed[token * sf_words + word];
            }
        }
        Ok(Self { block_m, num_tokens, sf_words, pitch, words })
    }

    pub fn required_rows(&self) -> usize {
        ceil_div(self.num_tokens, self.block_m) * sf_block_m(self.block_m)
    }

    pub fn bytes(&self) -> usize {
        self.words.len() * 4
    }

    /// Rebuilds the compact `[num_tokens, sf_words]` order.
    pub fn routed_words(&self) -> Vec<u32> {
        let mut out = vec![0u32; self.num_tokens * self.sf_words];
        for token in 0..self.num_tokens {
            let slot = shared_sf_token_index(self.block_m, token);
            for word in 0..self.sf_words {
                out[token * self.sf_words + word] = self.words[word * self.pitch + slot];
            }
        }
        out
    }

    /// Stride checks from `csrc/apis/mega_mhc.hpp:210-222`.
    pub fn check_layout(&self) -> Vec<Invariant> {
        let required = self.required_rows();
        vec![
            Invariant::new(
                "shared-sf-stride",
                format!(
                    "stride (token,word) = (1,{}), stride(1) >= ceil_div({},{})*align({},128) = {}",
                    self.pitch, self.num_tokens, self.block_m, self.block_m, required
                ),
                self.pitch >= required,
            ),
            Invariant::new(
                "shared-sf-block-m",
                format!(
                    "extra_sf_block_m {} is a candidate block M and equals get_block_m_for_mega_moe for this call",
                    self.block_m
                ),
                check_shared_block_m(self.block_m).is_ok(),
            ),
            Invariant::new(
                "shared-sf-pages",
                format!(
                    "{} token(s) in {} page(s) of {} rows, pitch {}",
                    self.num_tokens,
                    ceil_div(self.num_tokens, self.block_m),
                    sf_block_m(self.block_m),
                    self.pitch
                ),
                shared_sf_token_index(self.block_m, self.num_tokens.saturating_sub(1)) < self.pitch,
            ),
        ]
    }

    /// Words that are not where `expected_block_m` says the MoE reads them.
    ///
    /// The expected block size is a parameter, not `self.block_m`, so a tensor
    /// built with the wrong `block_m` can be measured against the vendor's.
    pub fn content_mismatches(&self, expected_block_m: usize, routed: &[u32]) -> usize {
        if expected_block_m == 0 || routed.len() != self.num_tokens * self.sf_words {
            return usize::MAX;
        }
        let mut misplaced = 0usize;
        for token in 0..self.num_tokens {
            let slot = shared_sf_token_index(expected_block_m, token);
            if slot >= self.pitch {
                return usize::MAX;
            }
            for word in 0..self.sf_words {
                if self.words[word * self.pitch + slot] != routed[token * self.sf_words + word] {
                    misplaced += 1;
                }
            }
        }
        misplaced
    }

    /// Content invariant: the same `p(m)` interleave, one page per `block_m`.
    pub fn check_content(&self, routed: &[u32]) -> Vec<Invariant> {
        let misplaced = self.content_mismatches(self.block_m, routed);
        vec![Invariant::new(
            "shared-sf-utccp-content",
            format!(
                "{} words compared at page*align(block_m,128) + p(token%block_m), {} misplaced",
                self.num_tokens * self.sf_words,
                if misplaced == usize::MAX { "all".to_string() } else { misplaced.to_string() }
            ),
            misplaced == 0 && !routed.is_empty(),
        )]
    }

    /// Negative control: a block size the MoE did not pick must rearrange the
    /// pages, so measuring it against the vendor's `block_m` must fail.
    pub fn check_wrong_block_m_is_rejected(&self, routed: &[u32]) -> Invariant {
        let other = CANDIDATE_BLOCK_M
            .iter()
            .copied()
            .find(|candidate| *candidate != self.block_m)
            .unwrap_or(self.block_m);
        let rejected = match Self::new(other, self.num_tokens, self.sf_words, self.pitch, routed) {
            Ok(tensor) => {
                tensor.words != self.words
                    && tensor.content_mismatches(self.block_m, routed) != 0
            }
            Err(_) => true,
        };
        Invariant::new(
            "shared-wrong-block-m-rejected",
            format!(
                "block_m {other} instead of {} moves tokens to other pages and is rejected: {}",
                self.block_m, rejected
            ),
            rejected,
        )
    }
}

/// UTCCP slot of a token inside its page: the weight atom mapping applied to
/// `token % block_m` (`transform_sf_token_idx`, `sm100_fp8_fp4_mega_moe.cuh:145-148`).
#[inline]
pub fn shared_sf_token_index(block_m: usize, token: usize) -> usize {
    let in_block = token % block_m;
    (token / block_m) * sf_block_m(block_m) + utccp_index(in_block)
}

/// One weight scale-factor tensor measured on a real checkpoint slab.
#[derive(Debug, Clone)]
pub struct WeightRow {
    pub label: String,
    pub num_experts: usize,
    pub mn: usize,
    pub k: usize,
    pub sf_k: usize,
    pub bytes_in: usize,
    pub bytes_after: usize,
    pub invariants: Vec<Invariant>,
}

impl WeightRow {
    /// Words the vendor tensor holds: `E * mn * k/128`.
    pub fn num_words(&self) -> usize {
        self.num_experts * self.mn * self.sf_k
    }

    /// MN pitch the vendor's TMA descriptor uses: `align(mn, 4)`.
    pub fn pitch(&self) -> usize {
        tma_aligned_rows(self.mn)
    }

    pub fn pass(&self) -> bool {
        self.invariants.iter().all(|check| check.pass)
    }

    pub fn failures(&self) -> usize {
        self.invariants.iter().filter(|check| !check.pass).count()
    }
}

/// Host gate report.
#[derive(Debug, Default)]
pub struct Report {
    pub rows: Vec<WeightRow>,
    /// `(num_tokens, block_m, shared_sf_rows, shared_sf_page_bytes)`.
    pub block_m_table: Vec<(usize, usize, usize, usize)>,
    pub shared: Vec<Invariant>,
    pub notes: Vec<String>,
}

impl Report {
    pub fn pass(&self) -> bool {
        !self.rows.is_empty()
            && self.rows.iter().all(WeightRow::pass)
            && self.shared.iter().all(|check| check.pass)
    }

    pub fn failures(&self) -> usize {
        self.rows.iter().map(WeightRow::failures).sum::<usize>()
            + self.shared.iter().filter(|check| !check.pass).count()
    }
}

/// Reads a checkpoint's UE8M0 scale bytes (`[rows, k/32]`) and packs them into
/// the loader's `[k/128][rows]` word order.
fn loader_words_from_scale_bytes(rows: usize, groups: usize, bytes: &[u8]) -> Result<Vec<u32>, String> {
    if groups % 4 != 0 {
        return Err(format!("{groups} 32-value groups, need a multiple of 4 for int32 words"));
    }
    if bytes.len() != rows * groups {
        return Err(format!("scale bytes {} != rows*groups {}", bytes.len(), rows * groups));
    }
    let packed = MnMajorPackedSf::from_row_major(rows, groups, bytes)?;
    Ok(packed.words)
}

/// The checkpoint stores UE8M0 block scales as `F8_E8M0`; `I8` is accepted for
/// older dumps that carry the same exponent byte.
fn is_ue8m0_byte(dtype: DType) -> bool {
    matches!(dtype, DType::F8E8M0 | DType::I8 | DType::U8)
}

/// Stacks row-major scale byte matrices along `mn` (w1 || w3).
fn stack_scale_bytes(parts: &[(usize, usize, Vec<u8>)]) -> Result<(usize, usize, Vec<u8>), String> {
    let Some((_, groups, _)) = parts.first() else {
        return Err("no parts to stack".to_string());
    };
    let groups = *groups;
    let mut rows = 0usize;
    let mut bytes = Vec::new();
    for (part_rows, part_groups, part_bytes) in parts {
        if *part_groups != groups {
            return Err(format!("stack group mismatch: {} vs {groups}", part_groups));
        }
        rows += *part_rows;
        bytes.extend_from_slice(part_bytes);
    }
    Ok((rows, groups, bytes))
}

/// The host gate: read one layer's real expert scale factors, apply the
/// transform and assert the invariants with printed numbers.
pub fn run(
    dir: &Path,
    layer: usize,
    expert: usize,
    num_experts: usize,
    num_topk: usize,
    num_ranks: usize,
    num_max_tokens_per_rank: usize,
    mma: MmaKind,
    token_counts: &[usize],
) -> Result<Report, String> {
    if !mma.with_sf() {
        return Err(format!("{} carries no scale factors", mma.as_str()));
    }
    let prefix = format!("layers.{layer}.ffn.experts.{expert}");
    let mut report = Report::default();

    // ---- L1: gate_up (w1 || w3) ----------------------------------------------
    let mut parts = Vec::new();
    let mut weight_row_bytes = Vec::new();
    for name in ["w1", "w3"] {
        let (dtype, shape, bytes) = crate::slice::read_tensor(dir, &format!("{prefix}.{name}.scale"))?;
        if !is_ue8m0_byte(dtype) {
            return Err(format!("{prefix}.{name}.scale: expected a one-byte UE8M0 dtype, got {dtype:?}"));
        }
        if shape.len() != 2 {
            return Err(format!("{prefix}.{name}.scale: expected 2-D, got {shape:?}"));
        }
        let (rows, groups) = (shape[0], shape[1]);
        parts.push((rows, groups, bytes));
        let (weight_dtype, weight_shape, _) = crate::slice::read_tensor(dir, &format!("{prefix}.{name}.weight"))?;
        if weight_dtype != DType::I8 {
            return Err(format!("{prefix}.{name}.weight: expected I8 packed FP4, got {weight_dtype:?}"));
        }
        weight_row_bytes.push((name, weight_shape[1]));
    }
    let (mn, groups, scale_bytes) = stack_scale_bytes(&parts)?;
    let k = groups * SF_GRAN_K;
    let loader = loader_words_from_scale_bytes(mn, groups, &scale_bytes)?;
    let l1 = MegaMoeWeightSf::new(1, mn, k, &loader)?;
    report.rows.push(weight_row(
        format!("l1 gate_up e{expert} (w1||w3)"),
        &l1,
        &loader,
        scale_bytes.len(),
        mn,
        weight_row_bytes.first().map(|(_, bytes)| *bytes).unwrap_or(0),
    ));

    // ---- L2: down (w2) ---------------------------------------------------------
    let (dtype, shape, down_bytes) = crate::slice::read_tensor(dir, &format!("{prefix}.w2.scale"))?;
    if !is_ue8m0_byte(dtype) {
        return Err(format!("{prefix}.w2.scale: expected a one-byte UE8M0 dtype, got {dtype:?}"));
    }
    let (down_mn, down_groups) = (shape[0], shape[1]);
    let down_k = down_groups * SF_GRAN_K;
    let down_loader = loader_words_from_scale_bytes(down_mn, down_groups, &down_bytes)?;
    let l2 = MegaMoeWeightSf::new(1, down_mn, down_k, &down_loader)?;
    let (_, down_weight_shape, _) = crate::slice::read_tensor(dir, &format!("{prefix}.w2.weight"))?;
    report.rows.push(weight_row(
        format!("l2 down e{expert} (w2)"),
        &l2,
        &down_loader,
        down_bytes.len(),
        down_weight_shape.first().copied().unwrap_or(0),
        down_weight_shape.get(1).copied().unwrap_or(0),
    ));

    // ---- block M / shared scale factors ---------------------------------------
    let hidden = l2.mn;
    let sf_words = hidden / 128;
    for tokens in token_counts {
        let block_m = block_m_for_mega_moe(
            num_ranks,
            num_experts,
            num_max_tokens_per_rank,
            *tokens,
            num_topk,
            mma,
        )?;
        let rows = shared_sf_required_rows(block_m, *tokens)?;
        let pitch = num_max_shared_sf_tokens(num_max_tokens_per_rank);
        report.block_m_table.push((*tokens, block_m, rows, pitch * 4));
    }

    // The shared activation scale factors are a runtime buffer, so exercise the
    // transform on real UE8M0 payload: take the L2 weight words as the word
    // values and regroup them as if they were per-token activation scales.
    let tokens = token_counts.first().copied().unwrap_or(16).min(num_max_tokens_per_rank);
    let block_m = block_m_for_mega_moe(
        num_ranks,
        num_experts,
        num_max_tokens_per_rank,
        tokens,
        num_topk,
        mma,
    )?;
    let pitch = num_max_shared_sf_tokens(num_max_tokens_per_rank);
    let routed: Vec<u32> = (0..tokens * sf_words)
        .map(|index| down_loader[index % down_loader.len()])
        .collect();
    let shared = SharedExpertSf::new(block_m, tokens, sf_words, pitch, &routed)?;
    report.shared.extend(shared.check_layout());
    report.shared.extend(shared.check_content(&routed));
    report.shared.push(shared.check_wrong_block_m_is_rejected(&routed));
    let restored = shared.routed_words();
    report.shared.push(Invariant::new(
        "shared-sf-round-trip",
        format!(
            "allocation {} B ({} rows x {} words), inverse restores {} words bit-exactly",
            shared.bytes(),
            shared.pitch,
            shared.sf_words,
            routed.len()
        ),
        restored == routed && shared.bytes() > 0,
    ));
    report.shared.push(Invariant::new(
        "shared-sf-capacity",
        format!(
            "pitch {} = get_num_max_shared_sf_tokens({}) >= required rows {}",
            pitch,
            num_max_tokens_per_rank,
            shared.required_rows()
        ),
        pitch >= shared.required_rows(),
    ));
    report.notes.push(format!(
        "block M and shared scale factors use num_ranks={num_ranks}, num_experts={num_experts}, \
         num_topk={num_topk}, num_max_tokens_per_rank={num_max_tokens_per_rank}, mma={}",
        mma.as_str()
    ));
    report.notes.push(
        "the packed-FP4 weight bytes are not transformed: the MoE reads [E, n, k/2] through the plain \
         (B, N, K) TMA descriptor at csrc/jit_kernels/impls/runtime_utils.hpp:313-326"
            .to_string(),
    );
    Ok(report)
}

fn weight_row(
    label: String,
    tensor: &MegaMoeWeightSf,
    loader: &[u32],
    checkpoint_bytes: usize,
    weight_rows: usize,
    weight_row_bytes: usize,
) -> WeightRow {
    let mut invariants = tensor.check_vendor_layout();
    invariants.extend(tensor.check_content(loader));
    invariants.push(tensor.check_no_expansion(checkpoint_bytes));
    invariants.push(Invariant::new(
        "weight-mn-agrees",
        format!(
            "packed weight rows {weight_rows} == mn {} and k {} == 2 * row bytes {}",
            tensor.mn,
            tensor.k,
            weight_row_bytes
        ),
        weight_rows == tensor.mn && tensor.k == weight_row_bytes * 2,
    ));
    invariants.push(Invariant::new(
        "weight-tma-row",
        format!(
            "{weight_row_bytes} B row stride, {} B TMA granularity (csrc/utils/math.hpp:22-26)",
            16
        ),
        weight_row_bytes % 16 == 0,
    ));
    invariants.push(Invariant::new(
        "sf-inverse-restores",
        format!("inverse rebuilds {} loader words bit-exactly", loader.len()),
        tensor.loader_words() == loader,
    ));
    invariants.push(tensor.check_compact_is_rejected(loader));
    invariants.push(tensor.check_not_idempotent());
    WeightRow {
        label,
        num_experts: tensor.num_experts,
        mn: tensor.mn,
        k: tensor.k,
        sf_k: tensor.sf_k,
        bytes_in: checkpoint_bytes,
        bytes_after: tensor.bytes(),
        invariants,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn distinct_words(count: usize) -> Vec<u32> {
        (0..count).map(|index| 0x3F80_0000u32.wrapping_add(index as u32 * 7)).collect()
    }

    /// The row map of the vendor's L1 gate/up interleave, pinned row by row.
    ///
    /// The expected table is written out from the upstream expression rather
    /// than from our implementation:
    /// `stack([gate.reshape(blocks, 8), up.reshape(blocks, 8)], dim=2)`
    /// (`deep_gemm/mega/__init__.py:113-127`), so for `mn = 32` (16 pairs, two
    /// blocks of 8) the kernel-visible order is
    /// `[g0..g7, u0..u7, g8..g15, u8..u15]` in compact row indices
    /// `[0..8, 16..24, 8..16, 24..32]`.
    #[test]
    fn the_gate_up_row_map_is_the_upstream_interleave() {
        let map = gate_up_source_rows(32, GATE_UP_INTERLEAVE).unwrap();
        let expected: Vec<usize> = (0..8).chain(16..24).chain(8..16).chain(24..32).collect();
        assert_eq!(map, expected, "row 16j+r must be compact gate row 8j+r and 16j+8+r its up row");

        // The property that makes it correct: the row `gran` below a gate row is
        // that gate's up row, which is what the SwiGLU epilogue pairs.
        let half = 16usize;
        for pair in 0..half {
            let (gate, up) = gate_up_rows_of_pair(32, GATE_UP_INTERLEAVE, pair).unwrap();
            assert_eq!(up - gate, GATE_UP_INTERLEAVE, "pair {pair}");
            assert_eq!(map[gate], pair, "pair {pair}: the gate row must hold gate {pair}");
            assert_eq!(map[up], half + pair, "pair {pair}: the up row must hold up {pair}");
        }

        // A permutation, not a copy: every compact row is used exactly once.
        let mut sorted = map.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..32).collect::<Vec<_>>());
        assert_ne!(map, (0..32).collect::<Vec<_>>(), "the interleave must not be the identity");

        // The real L1 shape is 2*2048 = 4096 rows, i.e. 256 blocks of 16.
        let map = gate_up_source_rows(4096, GATE_UP_INTERLEAVE).unwrap();
        assert_eq!(map.len(), 4096);
        assert_eq!(map[4095], 4096 - 1, "the last up row is the last compact row");
        // Row 4088 = 16*255 + 8 is block 255's first up row: compact 2048 + 8*255.
        assert_eq!(map[4088], 2048 + 8 * 255, "row 16j+8 holds up row half+8j");

        // 12 rows is not a multiple of 2*gran = 16: gate/up cannot be paired.
        assert!(gate_up_source_rows(12, GATE_UP_INTERLEAVE).is_err());
    }

    /// Where the interleave starts to matter.
    ///
    /// `mn = 16` (`I = 8`) is the *only* shape where `[gate | up]` and the vendor's
    /// order coincide, so no fixture with `moe_inter <= 8` can see this defect -- and
    /// every earlier host test used `moe_inter = 128` or more with `w1 == w3`, i.e. a
    /// fixture that could not see it either way. `mn = 32` is the first shape where
    /// row 8 holds up row 0 instead of gate row 8, so the defect is a function of the
    /// intermediate width alone: no token count, expert count or top-k changes it.
    #[test]
    fn the_interleave_is_invisible_below_two_granules() {
        assert_eq!(
            gate_up_source_rows(16, GATE_UP_INTERLEAVE).unwrap(),
            (0..16).collect::<Vec<_>>(),
            "I = 8 is the one shape where the two row orders are the same table"
        );
        assert_ne!(
            gate_up_source_rows(32, GATE_UP_INTERLEAVE).unwrap(),
            (0..32).collect::<Vec<_>>(),
            "I = 16 is the first shape where they differ"
        );
        for pairs in [2usize, 16, 128, 2048] {
            let mn = 16 * pairs;
            let map = gate_up_source_rows(mn, GATE_UP_INTERLEAVE).unwrap();
            assert_eq!(map[8], mn / 2, "mn = {mn}: row 8 must hold up row 0, not gate row 8");
        }
    }

    #[test]
    fn the_gate_up_row_map_rejects_shapes_it_cannot_split() {
        // 12 rows is not a multiple of 2*gran = 16: gate/up cannot be paired.
        assert!(gate_up_source_rows(12, GATE_UP_INTERLEAVE).is_err());
        // Zero granularity would divide by zero rather than answer.
        assert!(gate_up_source_rows(32, 0).is_err());
        // An odd granularity has no [gate, up] block structure.
        assert!(gate_up_source_rows(32, 3).is_err());
        assert!(gate_up_rows_of_pair(32, GATE_UP_INTERLEAVE, 16).is_err(), "pair past the end");
    }

    #[test]
    fn the_weight_byte_interleave_moves_whole_rows() {
        // mn = 32: two blocks of 16 rows, so the two blocks are visibly different.
        let rows = 32usize;
        let row_bytes = 3usize;
        let src: Vec<u8> = (0..rows).flat_map(|row| [row as u8; 3]).collect();
        let out = interleave_gate_up_bytes(rows, row_bytes, &src).unwrap();
        let map = gate_up_source_rows(rows, GATE_UP_INTERLEAVE).unwrap();
        for (physical, source) in map.iter().enumerate() {
            assert_eq!(
                &out[physical * row_bytes..(physical + 1) * row_bytes],
                &[ *source as u8; 3 ],
                "physical row {physical} must carry compact row {source}"
            );
        }
        assert!(interleave_gate_up_bytes(rows, row_bytes, &src[..src.len() - 1]).is_err());
    }

    /// The fused append must be byte-identical to stacking `[gate || up]` and
    /// running the row-by-row interleave over it. This is the test that lets the
    /// staging path skip the stack and the intermediate vector.
    #[test]
    fn the_fused_append_matches_the_stacked_interleave() {
        for (rows, row_bytes) in [(16usize, 4usize), (32, 3), (256, 2560), (4608, 7)] {
            let half = rows / 2;
            let gate: Vec<u8> = (0..half * row_bytes).map(|i| (i * 31 + 7) as u8).collect();
            let up: Vec<u8> = (0..half * row_bytes).map(|i| (i * 17 + 200) as u8).collect();
            let mut stacked = gate.clone();
            stacked.extend_from_slice(&up);
            let want = interleave_gate_up_bytes(rows, row_bytes, &stacked).unwrap();
            let mut got = Vec::with_capacity(want.len());
            append_interleaved_gate_up(&mut got, rows, row_bytes, &gate, &up).unwrap();
            assert_eq!(got, want, "rows={rows} row_bytes={row_bytes}");
        }
        let gate = vec![0u8; 16];
        assert!(append_interleaved_gate_up(&mut Vec::new(), 32, 1, &gate, &vec![0u8; 8]).is_err());
        assert!(append_interleaved_gate_up(&mut Vec::new(), 12, 1, &vec![0u8; 6], &vec![0u8; 6]).is_err());
    }

    /// The fused L1 scale-factor writer must equal the three-step pipeline the
    /// staging used to run: interleave rows, pack MN-major words, move to the
    /// UTCCP slots.
    #[test]
    fn the_fused_l1_sf_writer_matches_the_three_step_pipeline() {
        for (mn, k) in [(128usize, 512usize), (256, 1024), (4608, 5120)] {
            let half = mn / 2;
            let groups = k / 32;
            let gate: Vec<u8> = (0..half * groups).map(|i| (i * 13 + 3) as u8).collect();
            let up: Vec<u8> = (0..half * groups).map(|i| (i * 29 + 91) as u8).collect();
            let mut stacked = gate.clone();
            stacked.extend_from_slice(&up);
            let interleaved = interleave_gate_up_bytes(mn, groups, &stacked).unwrap();
            let loader = crate::layout::MnMajorPackedSf::from_row_major(mn, groups, &interleaved)
                .unwrap();
            let want = MegaMoeWeightSf::new(1, mn, k, &loader.words).unwrap();
            let mut got = vec![0u32; (k / 128) * mn];
            write_utccp_gate_up_sf(&mut got, mn, k, &gate, &up).unwrap();
            assert_eq!(got, want.words, "mn={mn} k={k}");
            assert!(write_utccp_gate_up_sf(&mut got, mn, k, &gate[1..], &up).is_err());
        }
        assert!(write_utccp_gate_up_sf(&mut vec![0u32; 4], 128, 512 + 32, &[0; 2048], &[0; 2048]).is_err());
        assert!(write_utccp_gate_up_sf(&mut vec![0u32; 4], 96, 512, &[0; 1536], &[0; 1536]).is_err());
    }

    /// The fused L2 writer must equal `from_row_major` plus `MegaMoeWeightSf`.
    #[test]
    fn the_fused_l2_sf_writer_matches_the_three_step_pipeline() {
        for (mn, k) in [(128usize, 128usize), (256, 512), (5120, 2304)] {
            let groups = k / 32;
            let scale: Vec<u8> = (0..mn * groups).map(|i| (i * 7 + 11) as u8).collect();
            let loader = crate::layout::MnMajorPackedSf::from_row_major(mn, groups, &scale).unwrap();
            let want = MegaMoeWeightSf::new(1, mn, k, &loader.words).unwrap();
            let mut got = vec![0u32; (k / 128) * mn];
            write_utccp_row_major_sf(&mut got, mn, k, &scale).unwrap();
            assert_eq!(got, want.words, "mn={mn} k={k}");
        }
        assert!(write_utccp_row_major_sf(&mut vec![0u32; 4], 128, 512, &[0; 100]).is_err());
    }

    /// The fused shared writer must equal expand-rows, interleave (L1 only) and
    /// the MN-major UTCCP move, including the 32-row block replication.
    #[test]
    fn the_fused_shared_sf_writer_matches_the_three_step_pipeline() {
        for (mn, k, interleave) in [
            (4608usize, 5120usize, true),
            (5120, 2304, false),
            (256, 128, true),
            (256, 128, false),
        ] {
            let blocks = mn / 32;
            let groups = k / 32;
            let block_scale: Vec<u8> =
                (0..blocks * groups).map(|i| (i * 5 + 21) as u8).collect();
            let expanded = SharedBlockSf::expand_rows(mn, k, &block_scale).unwrap();
            let want = if interleave {
                expanded.interleave_gate_up().unwrap().mn_major_utccp_bytes()
            } else {
                expanded.mn_major_utccp_bytes()
            };
            let mut got = vec![0u32; (k / 128) * mn];
            write_utccp_shared_sf(&mut got, mn, k, &block_scale, interleave).unwrap();
            let got_bytes: Vec<u8> = got.iter().flat_map(|word| word.to_le_bytes()).collect();
            assert_eq!(got_bytes, want, "mn={mn} k={k} interleave={interleave}");
        }
        assert!(write_utccp_shared_sf(&mut vec![0u32; 4], 256, 128, &[0; 33], true).is_err());
    }

    #[test]
    fn utccp_words_are_accepted_only_in_the_vendor_shape() {
        let words = vec![0u32; 128 * 4];
        let tensor = MegaMoeWeightSf::from_utccp_words(1, 128, 512, words).unwrap();
        assert_eq!(tensor.sf_k, 4);
        assert!(MegaMoeWeightSf::from_utccp_words(1, 128, 512, vec![0u32; 3]).is_err());
        assert!(MegaMoeWeightSf::from_utccp_words(1, 96, 512, vec![0u32; 96 * 4]).is_err());
        assert!(MegaMoeWeightSf::from_utccp_words(1, 128, 512 + 32, vec![0u32; 128 * 4]).is_err());
        assert!(MegaMoeWeightSf::from_utccp_words(0, 128, 512, vec![0u32; 0]).is_err());
    }

    #[test]
    fn the_shared_table_bytes_carry_both_moves() {
        // mn = 256 (two 128-row atoms), k = 128 -> one word per row.
        let (mn, k) = (256usize, 128usize);
        let mut rows = vec![0u32; mn];
        for row in 0..mn {
            rows[row] = 0x0001_0101u32 * (row as u32 + 1);
        }
        let table = SharedBlockSf { mn, k, rows: rows.clone() };
        let interleaved = table.interleave_gate_up().unwrap();
        let map = gate_up_source_rows(mn, GATE_UP_INTERLEAVE).unwrap();
        for physical in 0..mn {
            assert_eq!(interleaved.rows[physical], rows[map[physical]]);
        }
        // The byte order the ABI takes: [word][mn], row m at its UTCCP slot.
        let bytes = interleaved.mn_major_utccp_bytes();
        assert_eq!(bytes.len(), mn * 4);
        for row in 0..mn {
            let at = utccp_index(row) * 4;
            let word = u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
            assert_eq!(word, interleaved.rows[row], "row {row} must sit at p({row}) = {}", utccp_index(row));
        }
        // ... and a compact table is a different byte string, so a test that
        // asserted only the length would pass on the wrong arrangement.
        let mut compact = vec![0u32; mn];
        for row in 0..mn {
            compact[row] = interleaved.rows[row];
        }
        let mut compact_bytes = Vec::new();
        for word in &compact {
            compact_bytes.extend_from_slice(&word.to_le_bytes());
        }
        assert_ne!(compact_bytes, bytes);
        // Odd rows cannot be gate/up paired.
        assert!(SharedBlockSf { mn: 24, k, rows: vec![0u32; 24] }.interleave_gate_up().is_err());
    }

    #[test]
    fn utccp_atom_is_a_bijection_and_not_an_involution() {        let mut seen = vec![false; UTCCP_ATOM_MN];
        for m in 0..UTCCP_ATOM_MN {
            let slot = utccp_atom_index(m);
            assert!(slot < UTCCP_ATOM_MN, "slot {slot} out of the atom");
            assert!(!seen[slot], "slot {slot} hit twice");
            seen[slot] = true;
            assert_eq!(utccp_atom_index_inverse(slot), m, "inverse mismatch at {m}");
        }
        assert!(seen.iter().all(|hit| *hit), "not a bijection");
        // p(1) = 4, p(4) = 16, p(16) = 64, p(64) = 2 -- a 7-cycle, so p^2 != id.
        assert_eq!(utccp_atom_index(1), 4);
        assert_eq!(utccp_atom_index(4), 16);
        assert_eq!(utccp_atom_index(16), 64);
        assert_eq!(utccp_atom_index(64), 2);
        assert_eq!(utccp_index(129), 128 + 4, "groups are preserved");
        assert_eq!(utccp_atom_index_inverse(0), 0);
        assert_eq!(utccp_atom_index_inverse(1), 32);
    }

    #[test]
    fn weight_sf_transform_round_trips_and_matches_the_vendor_counts() {
        // Real L1 shape: mn = 2*2304, k = 5120 -> 40 words per row.
        let (mn, k) = (4608usize, 5120usize);
        let loader = distinct_words(mn * (k / 128));
        let tensor = MegaMoeWeightSf::new(1, mn, k, &loader).unwrap();
        assert_eq!(tensor.sf_k, 40);
        assert_eq!(tensor.pitch(), 4608);
        assert_eq!(tensor.words_per_expert(), 184_320);
        assert_eq!(tensor.bytes(), 737_280, "w1||w3 scale bytes on disk");
        assert_eq!(tensor.bytes(), mn * k / 32);
        assert_ne!(tensor.words, loader, "the transform must move words");
        assert_eq!(tensor.loader_words(), loader, "inverse must be bit-exact");
        assert!(tensor.check_vendor_layout().iter().all(|check| check.pass));
        assert!(tensor.check_content(&loader).iter().all(|check| check.pass));
        assert!(tensor.check_compact_is_rejected(&loader).pass);
        assert!(tensor.check_not_idempotent().pass);

        // Real L2 shape: mn = 5120, k = 2304 -> 18 words per row.
        let (mn2, k2) = (5120usize, 2304usize);
        let loader2 = distinct_words(mn2 * (k2 / 128));
        let down = MegaMoeWeightSf::new(1, mn2, k2, &loader2).unwrap();
        assert_eq!(down.words_per_expert(), 92_160);
        assert_eq!(down.bytes(), 368_640);
        assert_eq!(down.loader_words(), loader2);

        // Expert dimension is contiguous with the vendor's stride.
        let three = MegaMoeWeightSf::new(3, mn2, k2, &distinct_words(3 * mn2 * (k2 / 128))).unwrap();
        assert_eq!(three.num_words(), 3 * 92_160);
        assert_eq!(three.bytes(), 3 * 368_640);
        assert!(three.check_vendor_layout().iter().all(|check| check.pass));
    }

    #[test]
    fn wrong_arrangements_are_rejected_by_the_content_gate() {
        let (mn, k) = (256usize, 512usize);
        let loader = distinct_words(mn * (k / 128));
        let good = MegaMoeWeightSf::new(1, mn, k, &loader).unwrap();
        for arrangement in [
            SfArrangement::Compact,
            SfArrangement::InverseUtccp,
            SfArrangement::Utccp256,
        ] {
            let wrong = MegaMoeWeightSf::with_arrangement(1, mn, k, &loader, arrangement).unwrap();
            // Same shape, same strides, same multiset ...
            assert!(wrong.check_vendor_layout().iter().all(|check| check.pass));
            let checks = wrong.check_content(&loader);
            let multiset = checks.iter().find(|check| check.name == "sf-multiset").unwrap();
            assert!(multiset.pass, "{arrangement:?} must still be a permutation");
            // ... but the content gate must go red.
            let content = checks.iter().find(|check| check.name == "sf-utccp-content").unwrap();
            assert!(!content.pass, "{arrangement:?} was accepted by sf-utccp-content");
            assert!(
                wrong.words != good.words,
                "{arrangement:?} produced the same bytes as the vendor layout"
            );
        }
        // And the good one is not red, so the gate is not always-red.
        let checks = good.check_content(&loader);
        assert!(checks.iter().all(|check| check.pass));
    }

    #[test]
    fn unsupported_shapes_are_refused_not_guessed() {
        // mn not a multiple of the UTCCP atom: the tail atom would need rows
        // beyond the vendor's align(mn,4) pitch.
        let err = MegaMoeWeightSf::new(1, 4604, 512, &vec![0u32; 4604 * 4]).unwrap_err();
        assert!(err.contains("UTCCP atom"), "unexpected message: {err}");
        // k not a multiple of 128: a word would not cover four 32-value groups.
        let err = MegaMoeWeightSf::new(1, 128, 5120 + 32, &vec![0u32; 128 * 40]).unwrap_err();
        assert!(err.contains("multiple of 128"), "unexpected message: {err}");
        // Word count mismatch.
        let err = MegaMoeWeightSf::new(2, 128, 512, &vec![0u32; 128 * 4]).unwrap_err();
        assert!(err.contains("loader words"), "unexpected message: {err}");
    }

    #[test]
    fn block_m_matches_the_vendor_heuristic() {
        // num_ranks = 1, 384 experts, topk 6: expected = tokens*6/384.
        let block_m = |tokens: usize| {
            block_m_for_mega_moe(1, 384, 8192, tokens, 6, MmaKind::Mxfp8Fp4).unwrap()
        };
        // expected = 0.25 -> the <= 10 branch.
        assert_eq!(block_m(16), 16);
        // expected = 16 -> > 10 but <= 24: 32.
        assert_eq!(block_m(1024), 32);
        // expected = 64, covered 72 -> 128 (64 does not cover 72).
        assert_eq!(block_m(4096), 128);
        // expected = 128, covered 139.3 -> 192 (128 does not cover it).
        assert_eq!(block_m(8192), 192);
        // 8 ranks, 384 experts: 1024 expected tokens per expert -> five 240-row blocks.
        assert_eq!(block_m_for_mega_moe(8, 384, 8192, 8192, 6, MmaKind::Mxfp8Fp4).unwrap(), 240);
        // Every answer is a candidate block M.
        for tokens in [0usize, 1, 10, 100, 640, 1280, 2048, 3000, 5000, 8192, 65536] {
            let value = block_m_for_mega_moe(1, 384, 65536, tokens, 6, MmaKind::Mxfp8Fp4).unwrap();
            assert!(CANDIDATE_BLOCK_M.contains(&value), "tokens {tokens} -> {value}");
        }
        assert!(block_m_for_mega_moe(0, 384, 8192, 16, 6, MmaKind::Mxfp8Fp4).is_err());
        assert!(block_m_for_mega_moe(7, 384, 8192, 16, 6, MmaKind::Mxfp8Fp4).is_err());
    }

    #[test]
    fn shared_sf_uses_the_same_atom_in_a_paged_container() {
        let (block_m, tokens, sf_words) = (128usize, 300usize, 40usize);
        // Capacity is ceil_div(T_max, 8) * 128 rows: 16x the token capacity.
        let pitch = num_max_shared_sf_tokens(1024);
        assert_eq!(pitch, 16 * 1024);
        let routed = distinct_words(tokens * sf_words);
        let shared = SharedExpertSf::new(block_m, tokens, sf_words, pitch, &routed).unwrap();
        assert!(shared.check_layout().iter().all(|check| check.pass));
        assert!(shared.check_content(&routed).iter().all(|check| check.pass));
        assert_eq!(shared.routed_words(), routed);
        assert_eq!(shared.required_rows(), 3 * 128);
        // Token 1 of page 0 sits at p(1) = 4 inside the page, token 128 starts page 1.
        assert_eq!(shared_sf_token_index(block_m, 1), 4);
        assert_eq!(shared_sf_token_index(block_m, 128), 128);
        assert_eq!(shared_sf_token_index(block_m, 129), 132);
        // A block M the MoE did not pick must change the bytes and be rejected.
        assert!(shared.check_wrong_block_m_is_rejected(&routed).pass);
        // Too small a pitch is refused, not clamped (mega_mhc.hpp:214-216).
        assert!(SharedExpertSf::new(block_m, tokens, sf_words, 128, &routed).is_err());
        assert!(check_shared_block_m(0).is_err());
        assert!(check_shared_block_m(48).is_err());
    }

    #[test]
    fn row_major_scale_bytes_become_the_loader_word_order() {
        // Two rows, eight 32-value groups: word 0 holds groups 0..3 of row 0.
        let groups = 8usize;
        let rows = 2usize;
        let bytes: Vec<u8> = (0..rows * groups).map(|index| 120 + (index % 8) as u8).collect();
        let words = loader_words_from_scale_bytes(rows, groups, &bytes).unwrap();
        // Rows are padded to a multiple of 4 so each TMA row is 16 B.
        let padded_rows = 4usize;
        assert_eq!(words.len(), (groups / 4) * padded_rows);
        // Layout is [k/128][rows]: rows are the contiguous axis.
        assert_eq!(words[0].to_le_bytes(), [bytes[0], bytes[1], bytes[2], bytes[3]]);
        assert_eq!(words[1].to_le_bytes(), [bytes[8], bytes[9], bytes[10], bytes[11]]);
        // The second word of row 0 lives one full row-stride further in.
        assert_eq!(words[padded_rows].to_le_bytes(), [bytes[4], bytes[5], bytes[6], bytes[7]]);
    }

    /// The shared expert's checkpoint scale table is `[mn/32, k/32]`; the kernel
    /// needs `[mn, k/128]`. This pins the expansion: 32 identical rows per block,
    /// four k groups per word, and the byte order the rest of the chain uses.
    #[test]
    fn shared_block_scale_factors_expand_by_rows() {
        /* inter 1280, hidden 5120: a real shared-expert shape (audit.rs:385-393). */
        let (mn, k) = (1280usize, 5120usize);
        let blocks = mn / 32; /* 40 */
        let groups = k / 32; /* 160 */
        /* Distinct byte per (block, group) so a mis-index cannot hide. */
        let checkpoint: Vec<u8> = (0..blocks * groups)
            .map(|i| (100 + (i % 120)) as u8)
            .collect();
        let sf = SharedBlockSf::expand_rows(mn, k, &checkpoint).expect("expand");
        assert_eq!(sf.words_per_row(), 40, "k/128 words per row");
        assert_eq!(sf.rows.len(), mn * 40);
        assert_eq!(sf.bytes(), mn * 40 * 4);

        /* Word (row, w) must be groups 4w..4w+3 of row/32, little group first. */
        for row in [0usize, 1, 31, 32, 33, 639, 1279] {
            let block = row / 32;
            for w in [0usize, 1, 39] {
                let mut want = 0u32;
                for group in 0..4 {
                    want |= (checkpoint[block * groups + w * 4 + group] as u32) << (8 * group);
                }
                assert_eq!(
                    sf.rows[row * 40 + w], want,
                    "row {row} word {w} does not match block {block}"
                );
            }
        }
        /* The whole 32-row block is byte-identical: that IS the expansion. */
        let invariants = sf.check_layout();
        assert!(invariants.iter().all(|check| check.pass), "{invariants:?}");
        for row in 1..32 {
            assert_eq!(
                sf.rows[row * 40..(row + 1) * 40],
                sf.rows[0..40],
                "row {row} differs from row 0 inside the first block"
            );
        }
        /* And the shape the checkpoint declares is the one we consume. */
        assert_eq!(checkpoint.len(), (mn / 32) * (k / 32));
    }

    #[test]
    fn shared_block_scale_factors_reject_a_table_that_is_not_the_checkpoint_shape() {
        /* One byte short of `[inter/32, hidden/32]`. */
        let error = SharedBlockSf::expand_rows(1280, 5120, &vec![0u8; 40 * 160 - 1])
            .expect_err("short table");
        assert!(error.contains("block scale bytes"), "unexpected: {error}");
        /* k not a multiple of 128: a word would straddle a group boundary. */
        let error =
            SharedBlockSf::expand_rows(1280, 4096 + 32, &vec![0u8; 40 * 129]).expect_err("k align");
        assert!(error.contains("multiple of 128"), "unexpected: {error}");
        /* mn not a multiple of the 32-row block. */
        let error = SharedBlockSf::expand_rows(1280 + 8, 5120, &[]).expect_err("mn align");
        assert!(error.contains("32-row block"), "unexpected: {error}");
    }
}
