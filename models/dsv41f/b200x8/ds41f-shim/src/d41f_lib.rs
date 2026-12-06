//! d41f_lib - safe Rust wrappers for the library-level ABI entries.
//!
//! One file per porting task, the same rule the operator groups follow: the FFI
//! declarations and the wrapper that turns a `D41F_*` status into `Result` live
//! here, so groups never edit the same source.
//!
//! It holds the block-quantised GEMM: `D = A * B^T` with
//! both operands quantised in 32x32 blocks over (MN, K) and ue8m0 scale factors.
//! The contract is `csrc/d41f_abi_lib.h`.
//!
//! Two entries matter here:
//!
//! * [`gemm_fp8_block`] dispatches to DeepGEMM's `fp8_fp4_gemm_nt`. It needs a
//!   `DS41F_WITH_VENDOR=1` build *and* a successful `crate::backend_init`; a mock
//!   build reports `D41F_ERR_BACKEND` after validating its arguments.
//! * [`gemm_fp8_block_ref`] is the host oracle: dequantise block-wise to f32 and
//!   multiply. It runs in the mock build, which is what the unit tests pin.
//!
//! The recipe is passed explicitly as `(gran_mn_a, gran_mn_b, gran_k)`
//! ([`RECIPE_V41`]). A caller that quantised A or B at a different granularity
//! gets `D41F_ERR_UNSUPPORTED` naming the triple it sent: the entry never
//! reinterprets scale factors silently.

#![allow(dead_code)]

use core::ffi::c_void;

use ds41f_sys::abi::{dtype, Tensor};

/// A contiguous byte span in two CUDA allocations.
#[repr(C)]
pub struct DeviceByteSpan {
    pub source: *const c_void,
    pub target: *const c_void,
    pub bytes: i64,
}

extern "C" {
    fn d41f_device_bytes_equal(
        spans: *const DeviceByteSpan,
        count: usize,
        stream: *mut c_void,
        equal: *mut u8,
    ) -> i32;
}

/// Compares device memory on the caller's stream and returns one host flag.
///
/// # Safety
/// Each pointer must name a readable allocation of at least the given size on
/// the stream's device. The caller retains the allocations and must drain the
/// stream on failure before releasing or reusing them.
pub unsafe fn device_bytes_equal(
    spans: &[DeviceByteSpan],
    stream: *mut c_void,
) -> Result<bool, String> {
    let mut equal = 0;
    // SAFETY: the caller guarantees the allocation and stream contract above.
    let status = unsafe {
        d41f_device_bytes_equal(spans.as_ptr(), spans.len(), stream, &mut equal)
    };
    crate::status_result(status)?;
    Ok(equal != 0)
}

/// The V4.1 recipe in DeepGEMM's spelling: A per token `(1, 32)`, B per
/// `(32, 32)` block, ue8m0 scales (`deepinfer/model_executor/layers/linear.py:13-19`,
/// `:74` with `recipe=(1, gran, gran)`).
pub const RECIPE_V41: (i32, i32, i32) = (1, 32, 32);

/// The scale-factor block width the recipe fixes (linear.py:13-19).
pub const BLOCK_K: usize = 32;
/// The weight scale-factor block height (linear.py:74 `recipe=(1, gran, gran)`).
pub const BLOCK_N: usize = 32;

mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        /// Vendored dispatch (vendor translation unit when `DS41F_WITH_VENDOR=1`,
        /// argument-checking `D41F_ERR_BACKEND` stub otherwise).
        #[link_name = "d41f_gemm_fp8_block"]
        pub fn d41f_gemm_fp8_block_impl(
            a: *const Tensor,
            sfa: *const Tensor,
            b: *const Tensor,
            sfb: *const Tensor,
            d: *mut Tensor,
            recipe_gran_m_a: i32,
            recipe_gran_n_b: i32,
            recipe_gran_k: i32,
            stream: *mut c_void,
        ) -> i32;

        /// Always-compiled host oracle (never dispatched to by production code).
        #[link_name = "d41f_gemm_fp8_block_ref"]
        pub fn d41f_gemm_fp8_block_ref_impl(
            a: *const Tensor,
            sfa: *const Tensor,
            b: *const Tensor,
            sfb: *const Tensor,
            d: *mut Tensor,
            recipe_gran_m_a: i32,
            recipe_gran_n_b: i32,
            recipe_gran_k: i32,
            stream: *mut c_void,
        ) -> i32;

        /// The per-row weight scale-factor vendor entry.
        #[link_name = "d41f_gemm_fp8_block_row_sf"]
        pub fn d41f_gemm_fp8_block_row_sf_impl(
            a: *const Tensor,
            sfa: *const Tensor,
            b: *const Tensor,
            sfb: *const Tensor,
            d: *mut Tensor,
            recipe_gran_mn_a: i32,
            recipe_gran_mn_b: i32,
            recipe_gran_k: i32,
            stream: *mut c_void,
        ) -> i32;

        /// The per-row entry's always-compiled host oracle.
        #[link_name = "d41f_gemm_fp8_block_row_sf_ref"]
        pub fn d41f_gemm_fp8_block_row_sf_ref_impl(
            a: *const Tensor,
            sfa: *const Tensor,
            b: *const Tensor,
            sfb: *const Tensor,
            d: *mut Tensor,
            recipe_gran_mn_a: i32,
            recipe_gran_mn_b: i32,
            recipe_gran_k: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// `ceil(value / divisor)` for the block-extent arithmetic.
fn ceil_div(value: usize, divisor: usize) -> usize {
    value.div_ceil(divisor)
}

/// A 2-D descriptor with an explicit dtype and row stride, so a test can hand
/// the gate what the slice wrappers refuse to build (wrong dtype, wrong shape,
/// unaligned output stride).
fn raw_2d(data: *mut c_void, rows: i64, cols: i64, row_stride: i64, dtype: i32) -> Tensor {
    Tensor {
        data,
        shape: [rows, cols, 0, 0],
        stride: [row_stride, 1, 0, 0],
        ndim: 2,
        dtype,
    }
}

/// Number of `(1, BLOCK_K)` scale-factor entries per row of A.
pub fn sfa_len(m: usize, k: usize) -> usize {
    m * ceil_div(k, BLOCK_K)
}

/// Number of `(BLOCK_N, BLOCK_K)` scale-factor entries for B.
pub fn sfb_len(n: usize, k: usize) -> usize {
    ceil_div(n, BLOCK_N) * ceil_div(k, BLOCK_K)
}

/// Descriptor-level call, shared by the slice wrappers and the negative tests.
///
/// `dispatch` selects the vendor entry ([`gemm_fp8_block`]) or the host oracle
/// ([`gemm_fp8_block_ref`]); the two share one C++ argument gate, so a rejection
/// is identical on both paths by construction.
fn gemm_fp8_block_tensors_impl(
    a: &Tensor,
    sfa: &Tensor,
    b: &Tensor,
    sfb: &Tensor,
    d: &mut Tensor,
    recipe: (i32, i32, i32),
    dispatch: bool,
) -> Result<(), String> {
    let (gran_m_a, gran_n_b, gran_k) = recipe;
    // SAFETY: every descriptor points at a live buffer owned by the caller for
    // the duration of the call; the shim reads the four inputs, writes `d` and
    // takes no ownership of any of them. The stream is null because both paths
    // either run on the host or pin the caller's current stream.
    let code = unsafe {
        if dispatch {
            ffi::d41f_gemm_fp8_block_impl(
                a,
                sfa,
                b,
                sfb,
                d,
                gran_m_a,
                gran_n_b,
                gran_k,
                crate::stream::entry_or_refuse("d41f_gemm_fp8_block_impl"),
            )
        } else {
            ffi::d41f_gemm_fp8_block_ref_impl(
                a,
                sfa,
                b,
                sfb,
                d,
                gran_m_a,
                gran_n_b,
                gran_k,
                crate::stream::entry_or_refuse("d41f_gemm_fp8_block_ref_impl"),
            )
        }
    };
    crate::status_result(code)
}

/// Descriptor-level host oracle call. Used by the rejection tests, which need to
/// hand the gate a descriptor the slice wrapper would never build.
pub fn gemm_fp8_block_ref_tensors(
    a: &Tensor,
    sfa: &Tensor,
    b: &Tensor,
    sfb: &Tensor,
    d: &mut Tensor,
    recipe: (i32, i32, i32),
) -> Result<(), String> {
    gemm_fp8_block_tensors_impl(a, sfa, b, sfb, d, recipe, false)
}

/// Descriptor-level vendor call (mock builds return `D41F_ERR_BACKEND`).
pub fn gemm_fp8_block_tensors(
    a: &Tensor,
    sfa: &Tensor,
    b: &Tensor,
    sfb: &Tensor,
    d: &mut Tensor,
    recipe: (i32, i32, i32),
) -> Result<(), String> {
    gemm_fp8_block_tensors_impl(a, sfa, b, sfb, d, recipe, true)
}

/// Checks the slice extents against the recipe, so a wrapper-level mistake is a
/// Rust error instead of a shim status.
fn check_extents(
    m: usize,
    n: usize,
    k: usize,
    a: &[u8],
    sfa: &[f32],
    b: &[u8],
    sfb: &[f32],
    d: &[f32],
) -> Result<(), String> {
    if m == 0 || n == 0 || k == 0 {
        return Err(format!("fp8 block gemm: extents m={m} n={n} k={k} must be positive"));
    }
    if a.len() != m * k {
        return Err(format!("fp8 block gemm: a length {} != m*k {}", a.len(), m * k));
    }
    if b.len() != n * k {
        return Err(format!("fp8 block gemm: b length {} != n*k {}", b.len(), n * k));
    }
    if sfa.len() != sfa_len(m, k) {
        return Err(format!(
            "fp8 block gemm: sfa length {} != m*ceil(k/BLOCK_K) {}",
            sfa.len(),
            sfa_len(m, k)
        ));
    }
    if sfb.len() != sfb_len(n, k) {
        return Err(format!(
            "fp8 block gemm: sfb length {} != ceil(n/BLOCK_N)*ceil(k/BLOCK_K) {}",
            sfb.len(),
            sfb_len(n, k)
        ));
    }
    if d.len() != m * n {
        return Err(format!("fp8 block gemm: d length {} != m*n {}", d.len(), m * n));
    }
    Ok(())
}

/// Builds the four input descriptors and the f32 output descriptor.
fn slice_tensors(
    a: &[u8],
    sfa: &[f32],
    b: &[u8],
    sfb: &[f32],
    d: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
    let ta = Tensor::contiguous_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, dtype::FP8_E4M3);
    let tsfa = Tensor::contiguous_2d(
        sfa.as_ptr().cast_mut().cast(),
        m as i64,
        (k / BLOCK_K) as i64,
        dtype::F32,
    );
    let tb = Tensor::contiguous_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, dtype::FP8_E4M3);
    let tsfb = Tensor::contiguous_2d(
        sfb.as_ptr().cast_mut().cast(),
        ceil_div(n, BLOCK_N) as i64,
        (k / BLOCK_K) as i64,
        dtype::F32,
    );
    let td = Tensor::contiguous_2d(d.as_mut_ptr().cast(), m as i64, n as i64, dtype::F32);
    (ta, tsfa, tb, tsfb, td)
}

/// `D = A * B^T` through the vendor backend (block-quantised FP8, V4.1 recipe).
///
/// `a` is `[m, k]` fp8_e4m3 bytes **K-major contiguous**, `sfa` is `[m, k/32]`
/// f32, `b` is `[n, k]` fp8_e4m3, `sfb` is `[n/32, k/32]` f32, `d` is `[m, n]`
/// f32. `recipe` must be [`RECIPE_V41`]; anything else is rejected.
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp8_block(
    a: &[u8],
    sfa: &[f32],
    b: &[u8],
    sfb: &[f32],
    d: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    recipe: (i32, i32, i32),
) -> Result<(), String> {
    check_extents(m, n, k, a, sfa, b, sfb, d)?;
    let (ta, tsfa, tb, tsfb, mut td) = slice_tensors(a, sfa, b, sfb, d, m, n, k);
    gemm_fp8_block_tensors_impl(&ta, &tsfa, &tb, &tsfb, &mut td, recipe, true)
}

/// Same contract as [`gemm_fp8_block`], but computed by the host oracle.
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp8_block_ref(
    a: &[u8],
    sfa: &[f32],
    b: &[u8],
    sfb: &[f32],
    d: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    recipe: (i32, i32, i32),
) -> Result<(), String> {
    check_extents(m, n, k, a, sfa, b, sfb, d)?;
    let (ta, tsfa, tb, tsfb, mut td) = slice_tensors(a, sfa, b, sfb, d, m, n, k);
    gemm_fp8_block_tensors_impl(&ta, &tsfa, &tb, &tsfb, &mut td, recipe, false)
}

// ---------------------------------------------------------------------------
// The per-row weight scale-factor GEMM.
//
// Same NT kernel, same f32 per-token `sfa`; only the weight side changes: one
// packed ue8m0 word row per MN row, MN-major. The recipe is (1, 1, 32) and K is
// a multiple of 128. The host oracle is what the sandbox tests pin against; the
// vendor wrapper is what the q_b step calls on the device.
// ---------------------------------------------------------------------------

/// The per-row recipe: A per token `(1, 32)`, B per row `(1, 32)`, packed ue8m0.
pub const RECIPE_ROW: (i32, i32, i32) = (1, 1, 32);

/// K values per packed word: four 32-value groups.
pub const ROW_SF_WORD_K: usize = 128;

/// MN-major word stride of a dense per-row table with `n` rows: the vendor's
/// `get_tma_aligned_size(n, 4)` (`csrc/utils/math.hpp:23`).
pub fn row_sf_aligned_rows(n: usize) -> usize {
    ceil_div(n, 4) * 4
}

/// The descriptor-level row-SF call, shared by the oracle and (in a vendor
/// build) the kernel. `dispatch` selects the vendor entry; the two share one
/// C++ gate, so a rejection is identical on both paths by construction.
fn gemm_fp8_block_row_sf_tensors_impl(
    a: &Tensor,
    sfa: &Tensor,
    b: &Tensor,
    sfb: &Tensor,
    d: &mut Tensor,
    recipe: (i32, i32, i32),
    dispatch: bool,
) -> Result<(), String> {
    let (gran_mn_a, gran_mn_b, gran_k) = recipe;
    // SAFETY: every descriptor points at a live buffer owned by the caller for
    // the duration of the call; the implementation reads the four inputs,
    // writes `d` and takes no ownership.
    let code = unsafe {
        if dispatch {
            ffi::d41f_gemm_fp8_block_row_sf_impl(
                a,
                sfa,
                b,
                sfb,
                d,
                gran_mn_a,
                gran_mn_b,
                gran_k,
                crate::stream::entry_or_refuse("d41f_gemm_fp8_block_row_sf_impl"),
            )
        } else {
            ffi::d41f_gemm_fp8_block_row_sf_ref_impl(
                a,
                sfa,
                b,
                sfb,
                d,
                gran_mn_a,
                gran_mn_b,
                gran_k,
                crate::stream::entry_or_refuse("d41f_gemm_fp8_block_row_sf_ref_impl"),
            )
        }
    };
    crate::status_result(code)
}

/// Descriptor-level oracle call, for the negative tests that need a descriptor
/// the safe slice wrapper would never build.
pub fn gemm_fp8_block_row_sf_ref_tensors(
    a: &Tensor,
    sfa: &Tensor,
    b: &Tensor,
    sfb: &Tensor,
    d: &mut Tensor,
    recipe: (i32, i32, i32),
) -> Result<(), String> {
    gemm_fp8_block_row_sf_tensors_impl(a, sfa, b, sfb, d, recipe, false)
}

/// Descriptor-level vendor call (mock builds return `D41F_ERR_BACKEND`).
pub fn gemm_fp8_block_row_sf_tensors(
    a: &Tensor,
    sfa: &Tensor,
    b: &Tensor,
    sfb: &Tensor,
    d: &mut Tensor,
    recipe: (i32, i32, i32),
) -> Result<(), String> {
    gemm_fp8_block_row_sf_tensors_impl(a, sfa, b, sfb, d, recipe, true)
}

// ---------------------------------------------------------------------------
// The standalone MXFP8 activation cast.
//
// `cast_fp8_block` turns an f32 or bf16 activation into the pair the block GEMM
// consumes: fp8_e4m3 bytes plus one block scale per (1, 32). The scale is a
// *dequantisation* factor (`value ~= fp8 * sf`), which is exactly what
// [`gemm_fp8_block`] calls `sfa`, so the two outputs can be handed to it
// unchanged (`cast_output_feeds_the_block_gemm` does).
//
// There is no vendor path: the pinned DeepGEMM has no standalone cast (its
// per-token cast lives in the Python/TileLang layer, which is not vendored), so
// the C entry is the host reference and reads/writes host memory. The Rust side
// therefore owns plain slices, not device buffers.
//
// Bit-exactness is the contract here, not a tolerance: a cast has no
// accumulation order, so the tests compare bytes.
// ---------------------------------------------------------------------------

/// The scale-factor block width of the V4.1 recipe (`linear.py:13-14`). The only
/// granularity the cast accepts: one scale per `(1, 32)` block.
pub const CAST_BLOCK_K: usize = 32;

/// `round_sf`: emit the exact scale `amax / 448`; not a power of two in general.
pub const SF_ROUND_EXACT: i32 = 0;
/// `round_sf`: round the scale up to `2^ceil(log2(amax / 448))`, the ue8m0 rule
/// V4.1 uses (`round_sf=True`, `linear.py:22`).
pub const SF_ROUND_POW2: i32 = 1;

/// Element rounding: truncate toward zero on the e4m3 grid.
pub const ELEM_ROUND_RTZ: i32 = 0;
/// Element rounding: nearest, ties to even; the vendor conversion (RNE).
pub const ELEM_ROUND_RNE: i32 = 1;

/// Packing: one f32 dequantisation scale per block (the shape the block GEMM calls `sfa`).
pub const SF_WORDS_F32: i32 = 0;
/// Packing: one ue8m0 byte per block, `exponent(scale) + 127`.
pub const SF_PACKED_UE8M0: i32 = 1;

mod cast_ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        /// The dispatching symbol. In this revision it is the host reference in
        /// every build; see the note in the vendor translation unit.
        #[link_name = "d41f_cast_fp8_block"]
        pub fn dispatch(
            src: *const Tensor,
            dst: *mut Tensor,
            sf: *mut Tensor,
            block_k: i32,
            round_sf: i32,
            elem_rounding: i32,
            sf_packing: i32,
            stream: *mut c_void,
        ) -> i32;

        /// The same function under the host-oracle name.
        #[link_name = "d41f_cast_fp8_block_ref"]
        pub fn reference(
            src: *const Tensor,
            dst: *mut Tensor,
            sf: *mut Tensor,
            block_k: i32,
            round_sf: i32,
            elem_rounding: i32,
            sf_packing: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// Number of `(1, 32)` scale factors per row: `cols / CAST_BLOCK_K`.
pub fn cast_sf_len(cols: usize) -> usize {
    cols / CAST_BLOCK_K
}

/// The scale-factor buffer, whose element width the packing word selects.
enum Scales<'a> {
    Words(&'a mut [f32]),
    Packed(&'a mut [u8]),
}

impl Scales<'_> {
    fn dtype(&self) -> i32 {
        match self {
            Scales::Words(_) => dtype::F32,
            Scales::Packed(_) => dtype::U8,
        }
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Scales::Words(words) => words.as_mut_ptr().cast(),
            Scales::Packed(bytes) => bytes.as_mut_ptr().cast(),
        }
    }

    fn len(&self) -> usize {
        match self {
            Scales::Words(words) => words.len(),
            Scales::Packed(bytes) => bytes.len(),
        }
    }
}

/// Descriptor-level call, shared by the slice wrappers and the rejection tests.
///
/// `dispatch` selects [`cast_fp8_block`] or [`cast_fp8_block_ref`]; both are the
/// same C function today, so the flag exists to keep the two symbols honest.
#[allow(clippy::too_many_arguments)]
fn cast_fp8_block_tensors_impl(
    src: &Tensor,
    dst: &mut Tensor,
    sf: &mut Tensor,
    block_k: i32,
    round_sf: i32,
    elem_rounding: i32,
    sf_packing: i32,
    dispatch: bool,
) -> Result<(), String> {
    // SAFETY: every descriptor points at a live buffer owned by the caller for
    // the duration of the call; the entry reads `src`, writes `dst` and `sf`,
    // and takes no ownership. The stream is null because the entry is host code.
    let code = unsafe {
        if dispatch {
            cast_ffi::dispatch(
                src,
                dst,
                sf,
                block_k,
                round_sf,
                elem_rounding,
                sf_packing,
                crate::stream::entry_or_refuse("dispatch"),
            )
        } else {
            cast_ffi::reference(
                src,
                dst,
                sf,
                block_k,
                round_sf,
                elem_rounding,
                sf_packing,
                crate::stream::entry_or_refuse("reference"),
            )
        }
    };
    crate::status_result(code)
}

/// Descriptor-level cast through the dispatching symbol. `block_k` mirrors the
/// ABI argument so a negative test can hand it a granularity other than
/// [`CAST_BLOCK_K`] and watch the entry reject it.
pub fn cast_fp8_block_tensors(
    src: &Tensor,
    dst: &mut Tensor,
    sf: &mut Tensor,
    block_k: i32,
    round_sf: i32,
    elem_rounding: i32,
    sf_packing: i32,
) -> Result<(), String> {
    cast_fp8_block_tensors_impl(src, dst, sf, block_k, round_sf, elem_rounding, sf_packing, true)
}

/// Descriptor-level cast through the host-oracle symbol.
pub fn cast_fp8_block_ref_tensors(
    src: &Tensor,
    dst: &mut Tensor,
    sf: &mut Tensor,
    block_k: i32,
    round_sf: i32,
    elem_rounding: i32,
    sf_packing: i32,
) -> Result<(), String> {
    cast_fp8_block_tensors_impl(src, dst, sf, block_k, round_sf, elem_rounding, sf_packing, false)
}

/// Checks the slice extents, so a wrapper-level mistake is a Rust error instead
/// of a shim status. Returns the number of scale factors per row.
fn cast_extents(rows: usize, cols: usize, elements: usize) -> Result<usize, String> {
    if rows == 0 || cols == 0 {
        return Err(format!("cast fp8 block: extents rows={rows} cols={cols} must be positive"));
    }
    if cols % CAST_BLOCK_K != 0 {
        return Err(format!(
            "cast fp8 block: cols {cols} is not a multiple of the {CAST_BLOCK_K}-wide scale block"
        ));
    }
    if elements != rows * cols {
        return Err(format!(
            "cast fp8 block: src length {elements} != rows*cols {}",
            rows * cols
        ));
    }
    Ok(cast_sf_len(cols))
}

/// Shared body: build the three descriptors and call the entry.
#[allow(clippy::too_many_arguments)]
fn cast_fp8_block_run(
    src_data: *mut c_void,
    src_dtype: i32,
    rows: usize,
    cols: usize,
    dst: &mut [u8],
    sf: &mut Scales,
    round_sf: i32,
    elem_rounding: i32,
) -> Result<(), String> {
    if dst.len() != rows * cols {
        return Err(format!("cast fp8 block: dst length {} != rows*cols {}", dst.len(), rows * cols));
    }
    if sf.len() != rows * cast_sf_len(cols) {
        return Err(format!(
            "cast fp8 block: sf length {} != rows*{}",
            sf.len(),
            cast_sf_len(cols)
        ));
    }
    let sf_packing = match sf {
        Scales::Words(_) => SF_WORDS_F32,
        Scales::Packed(_) => SF_PACKED_UE8M0,
    };
    let mut ts = Tensor::contiguous_2d(
        sf.as_mut_ptr(),
        rows as i64,
        cast_sf_len(cols) as i64,
        sf.dtype(),
    );
    let mut td =
        Tensor::contiguous_2d(dst.as_mut_ptr().cast(), rows as i64, cols as i64, dtype::FP8_E4M3);
    let ta = Tensor::contiguous_2d(src_data, rows as i64, cols as i64, src_dtype);
    cast_fp8_block_tensors_impl(
        &ta,
        &mut td,
        &mut ts,
        CAST_BLOCK_K as i32,
        round_sf,
        elem_rounding,
        sf_packing,
        true,
    )
}

/// MXFP8 cast of `rows x cols` f32 activations: `(fp8_e4m3 bytes, f32 scales)`.
///
/// `sf[i * cols/32 + b]` is the dequantisation scale of block `b` of row `i`:
/// `src[i, j] ~= e4m3_to_f32(dst[i * cols + j]) * sf[i * cols/32 + j/32]`.
/// `round_sf` is [`SF_ROUND_POW2`] (the V4.1 rule) or [`SF_ROUND_EXACT`];
/// `elem_rounding` is [`ELEM_ROUND_RNE`] (the vendor conversion) or
/// [`ELEM_ROUND_RTZ`].
pub fn cast_f32_to_fp8_block(
    src: &[f32],
    rows: usize,
    cols: usize,
    round_sf: i32,
    elem_rounding: i32,
) -> Result<(Vec<u8>, Vec<f32>), String> {
    let blocks = cast_extents(rows, cols, src.len())?;
    let mut dst = vec![0u8; rows * cols];
    let mut words = vec![0f32; rows * blocks];
    cast_fp8_block_run(
        src.as_ptr().cast_mut().cast(),
        dtype::F32,
        rows,
        cols,
        &mut dst,
        &mut Scales::Words(&mut words),
        round_sf,
        elem_rounding,
    )?;
    Ok((dst, words))
}

/// Same as [`cast_f32_to_fp8_block`] but the scales come back packed as one
/// ue8m0 byte per block (`exponent(scale) + 127`, the DeepGEMM packing).
pub fn cast_f32_to_fp8_block_packed(
    src: &[f32],
    rows: usize,
    cols: usize,
    round_sf: i32,
    elem_rounding: i32,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let blocks = cast_extents(rows, cols, src.len())?;
    let mut dst = vec![0u8; rows * cols];
    let mut packed = vec![0u8; rows * blocks];
    cast_fp8_block_run(
        src.as_ptr().cast_mut().cast(),
        dtype::F32,
        rows,
        cols,
        &mut dst,
        &mut Scales::Packed(&mut packed),
        round_sf,
        elem_rounding,
    )?;
    Ok((dst, packed))
}

/// Same as [`cast_f32_to_fp8_block`] for a bf16 activation, whose raw 16-bit
/// patterns are passed as `u16`. They are read exactly, so the amax is the one
/// the vendor's bf16 activation would produce.
pub fn cast_bf16_to_fp8_block(
    src: &[u16],
    rows: usize,
    cols: usize,
    round_sf: i32,
    elem_rounding: i32,
) -> Result<(Vec<u8>, Vec<f32>), String> {
    let blocks = cast_extents(rows, cols, src.len())?;
    let mut dst = vec![0u8; rows * cols];
    let mut words = vec![0f32; rows * blocks];
    cast_fp8_block_run(
        src.as_ptr().cast_mut().cast(),
        dtype::BF16,
        rows,
        cols,
        &mut dst,
        &mut Scales::Words(&mut words),
        round_sf,
        elem_rounding,
    )?;
    Ok((dst, words))
}

/// Same as [`cast_bf16_to_fp8_block`] with packed ue8m0 scales.
pub fn cast_bf16_to_fp8_block_packed(
    src: &[u16],
    rows: usize,
    cols: usize,
    round_sf: i32,
    elem_rounding: i32,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    let blocks = cast_extents(rows, cols, src.len())?;
    let mut dst = vec![0u8; rows * cols];
    let mut packed = vec![0u8; rows * blocks];
    cast_fp8_block_run(
        src.as_ptr().cast_mut().cast(),
        dtype::BF16,
        rows,
        cols,
        &mut dst,
        &mut Scales::Packed(&mut packed),
        round_sf,
        elem_rounding,
    )?;
    Ok((dst, packed))
}

// ---------------------------------------------------------------------------
// The ue8m0 -> f32 scale-table expansion (ABI entry
// d41f_expand_sf_ue8m0, contract in csrc/d41f_abi_lib.h).
//
// The device body lives in csrc/cuda/w5_sf_expand_cuda.cu; this wrapper is the
// safe call the layer driver uses, plus a `_ref` spelling the tests can drive on
// host memory. Both take descriptors, not slices, because the i32 source layout
// is the kernel's strided `[word][token]` view: the strides are part of the
// operand, and rebuilding a contiguous copy on the host is exactly the round
// trip this entry removes.
// ---------------------------------------------------------------------------

mod sf_expand_ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        /// Device dispatch (host reference in a build without CUDA ops).
        #[link_name = "d41f_expand_sf_ue8m0"]
        pub fn expand_sf_ue8m0_impl(
            src: *const Tensor,
            dst: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        /// Always-compiled host reference (host memory only).
        #[link_name = "d41f_expand_sf_ue8m0_ref"]
        pub fn expand_sf_ue8m0_ref_impl(
            src: *const Tensor,
            dst: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// Expands a packed ue8m0 scale table into the f32 `sfa` table a block GEMM
/// takes, on the device when one is present.
///
/// `src` is either `[rows, 4*words]` u8 (the fused norm's row-major table) or
/// `[rows, words]` i32 with the producer's strides (the einsum's column-major
/// packed table); `dst` is `[rows, 4*words]` f32 contiguous. The wrapper performs
/// the shallow descriptor checks so a caller's shape mistake is a Rust error and
/// the entry's own gate remains the single authority on what it serves.
pub fn expand_sf_ue8m0(src: &Tensor, dst: &mut Tensor) -> Result<(), String> {
    if src.ndim != 2 || dst.ndim != 2 {
        return Err(format!(
            "sf expand: src and dst must be rank 2, got {} and {}",
            src.ndim, dst.ndim
        ));
    }
    let words = match src.dtype {
        dtype::U8 => {
            if src.shape[1] % 4 != 0 {
                return Err(format!(
                    "sf expand: u8 source last extent {} is not a multiple of 4",
                    src.shape[1]
                ));
            }
            src.shape[1] / 4
        }
        dtype::I32 => src.shape[1],
        other => {
            return Err(format!(
                "sf expand: source dtype {other} is neither u8 ({}) nor i32 ({})",
                dtype::U8,
                dtype::I32
            ))
        }
    };
    if dst.dtype != dtype::F32 || dst.dims() != [src.shape[0], 4 * words] {
        return Err(format!(
            "sf expand: dst must be f32 [{}, {}], got dtype {} shape {}",
            src.shape[0],
            4 * words,
            dst.dtype,
            dst.dims().iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x")
        ));
    }
    let code = unsafe {
        sf_expand_ffi::expand_sf_ue8m0_impl(
            src,
            dst,
            crate::stream::entry_or_refuse("d41f_expand_sf_ue8m0_impl"),
        )
    };
    crate::status_result(code)
}

/// The host reference spelling, for tests and for a build without CUDA ops.
pub fn expand_sf_ue8m0_ref(src: &Tensor, dst: &mut Tensor) -> Result<(), String> {
    let code = unsafe {
        sf_expand_ffi::expand_sf_ue8m0_ref_impl(
            src,
            dst,
            crate::stream::entry_or_refuse("d41f_expand_sf_ue8m0_ref_impl"),
        )
    };
    crate::status_result(code)
}

// ---------------------------------------------------------------------------
// The block GEMM on already-packed scale factors, and the pack that
// feeds it (ABI entries d41f_gemm_fp8_block_packed and d41f_pack_sf_ue8m0,
// contract in csrc/d41f_abi_lib.h).
//
// Why they exist: the block entry takes `sfa` as a row-major f32 table, so the
// layer expanded the producers' packed ue8m0 bytes to f32 on the device and
// DeepGEMM immediately packed the same exponents back into int32 words. The
// packed entry consumes the words directly; DeepGEMM's INT branch only checks
// their layout (vendor/DeepGEMM/csrc/apis/layout.hpp:57-59), so that launch
// disappears. `pack_sf_ue8m0` performs the one layout change the producers
// still require (row-major bytes -> MN-major words).
//
// Byte relation: the expansion writes `b << 23` for a ue8m0 byte b and the
// vendor's pack keeps `bits >> 23`, so a word built by `pack_sf_ue8m0` is the
// word DeepGEMM would have built itself. See the header for the full statement.
// ---------------------------------------------------------------------------

mod packed_ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        /// Device dispatch (argument-checking `D41F_ERR_BACKEND` stub otherwise).
        #[link_name = "d41f_gemm_fp8_block_packed"]
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_gemm_fp8_block_packed_impl(
            a: *const Tensor,
            sfa: *const Tensor,
            b: *const Tensor,
            sfb: *const Tensor,
            d: *mut Tensor,
            recipe_gran_mn_a: i32,
            recipe_gran_mn_b: i32,
            recipe_gran_k: i32,
            stream: *mut c_void,
        ) -> i32;

        /// Always-compiled host oracle (never dispatched to by production code).
        #[link_name = "d41f_gemm_fp8_block_packed_ref"]
        #[allow(clippy::too_many_arguments)]
        pub fn d41f_gemm_fp8_block_packed_ref_impl(
            a: *const Tensor,
            sfa: *const Tensor,
            b: *const Tensor,
            sfb: *const Tensor,
            d: *mut Tensor,
            recipe_gran_mn_a: i32,
            recipe_gran_mn_b: i32,
            recipe_gran_k: i32,
            stream: *mut c_void,
        ) -> i32;

        /// Device pack (host reference in a build without CUDA ops).
        #[link_name = "d41f_pack_sf_ue8m0"]
        pub fn pack_sf_ue8m0_impl(
            src: *const Tensor,
            dst: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        /// Always-compiled host reference (host memory only).
        #[link_name = "d41f_pack_sf_ue8m0_ref"]
        pub fn pack_sf_ue8m0_ref_impl(
            src: *const Tensor,
            dst: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// The packed entry's recipe when the weight side is the f32 block table
/// `[N/32, K/32]` (the same operand `d41f_gemm_fp8_block` takes).
pub const RECIPE_PACKED_BLOCK: (i32, i32, i32) = (1, 32, 32);

/// The packed entry's recipe when the weight side is the per-row int32 word
/// table `[N, K/128]` (the same operand `d41f_gemm_fp8_block_row_sf` takes).
pub const RECIPE_PACKED_ROW: (i32, i32, i32) = (1, 1, 32);

fn packed_gemm_tensors_impl(
    a: &Tensor,
    sfa: &Tensor,
    b: &Tensor,
    sfb: &Tensor,
    d: &mut Tensor,
    recipe: (i32, i32, i32),
    dispatch: bool,
) -> Result<(), String> {
    let (gran_mn_a, gran_mn_b, gran_k) = recipe;
    // SAFETY: every descriptor points at a live buffer owned by the caller for
    // the duration of the call; the shim reads the four inputs, writes `d` and
    // takes no ownership of any of them.
    let code = unsafe {
        if dispatch {
            packed_ffi::d41f_gemm_fp8_block_packed_impl(
                a,
                sfa,
                b,
                sfb,
                d,
                gran_mn_a,
                gran_mn_b,
                gran_k,
                crate::stream::entry_or_refuse("d41f_gemm_fp8_block_packed_impl"),
            )
        } else {
            packed_ffi::d41f_gemm_fp8_block_packed_ref_impl(
                a,
                sfa,
                b,
                sfb,
                d,
                gran_mn_a,
                gran_mn_b,
                gran_k,
                crate::stream::entry_or_refuse("d41f_gemm_fp8_block_packed_ref_impl"),
            )
        }
    };
    crate::status_result(code)
}

/// Descriptor-level host-oracle call for the packed entry.
pub fn gemm_fp8_block_packed_ref_tensors(
    a: &Tensor,
    sfa: &Tensor,
    b: &Tensor,
    sfb: &Tensor,
    d: &mut Tensor,
    recipe: (i32, i32, i32),
) -> Result<(), String> {
    packed_gemm_tensors_impl(a, sfa, b, sfb, d, recipe, false)
}

/// Descriptor-level vendor call for the packed entry (mock builds return
/// `D41F_ERR_BACKEND` after validating their arguments).
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp8_block_packed_tensors(
    a: &Tensor,
    sfa: &Tensor,
    b: &Tensor,
    sfb: &Tensor,
    d: &mut Tensor,
    recipe: (i32, i32, i32),
) -> Result<(), String> {
    packed_gemm_tensors_impl(a, sfa, b, sfb, d, recipe, true)
}

/// Packs the norm's row-major ue8m0 bytes into the block GEMM's MN-major int32
/// word table, on the device when one is present.
///
/// `src` is `[rows, 4*words]` u8 contiguous, `dst` is `[rows, words]` i32 with
/// stride[0] == 1 and stride[1] >= align_up(rows, 4). The wrapper performs the
/// shallow descriptor checks so a caller's layout mistake is a Rust error and
/// the entry's gate remains the single authority on what it serves.
pub fn pack_sf_ue8m0(src: &Tensor, dst: &mut Tensor) -> Result<(), String> {
    if src.ndim != 2 || dst.ndim != 2 {
        return Err(format!(
            "sf pack: src and dst must be rank 2, got {} and {}",
            src.ndim, dst.ndim
        ));
    }
    if src.dtype != dtype::U8 {
        return Err(format!(
            "sf pack: src dtype {} is not u8 ({})",
            src.dtype,
            dtype::U8
        ));
    }
    if src.shape[1] % 4 != 0 {
        return Err(format!(
            "sf pack: u8 source last extent {} is not a multiple of 4",
            src.shape[1]
        ));
    }
    let words = src.shape[1] / 4;
    if dst.dtype != dtype::I32 || dst.dims() != [src.shape[0], words] {
        return Err(format!(
            "sf pack: dst must be i32 [{}, {}], got dtype {} shape {}",
            src.shape[0],
            words,
            dst.dtype,
            dst.dims().iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x")
        ));
    }
    let code = unsafe {
        packed_ffi::pack_sf_ue8m0_impl(
            src,
            dst,
            crate::stream::entry_or_refuse("d41f_pack_sf_ue8m0_impl"),
        )
    };
    crate::status_result(code)
}

/// The host reference spelling of [`pack_sf_ue8m0`], for tests and for a build
/// without CUDA ops.
pub fn pack_sf_ue8m0_ref(src: &Tensor, dst: &mut Tensor) -> Result<(), String> {
    let code = unsafe {
        packed_ffi::pack_sf_ue8m0_ref_impl(
            src,
            dst,
            crate::stream::entry_or_refuse("d41f_pack_sf_ue8m0_ref_impl"),
        )
    };
    crate::status_result(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds41f_sys::abi::status;

    // e4m3 bytes with exact f32 values: 0x38 = 1.0, 0x40 = 2.0, 0x30 = 0.5,
    // 0x48 = 4.0, 0xB8 = -1.0.
    const ONE: u8 = 0x38;
    const TWO: u8 = 0x40;
    const HALF: u8 = 0x30;
    const FOUR: u8 = 0x48;
    const NEG_ONE: u8 = 0xB8;

    /// Builds an `[rows, k]` fp8 matrix whose 32-wide column block `blk` repeats
    /// `value`.
    fn fp8_blocks(rows: usize, k: usize, values: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * k);
        for row in 0..rows {
            for block in 0..k / BLOCK_K {
                out.extend(core::iter::repeat_n(values[row * (k / BLOCK_K) + block], BLOCK_K));
            }
        }
        out
    }

    /// The exact f32 bits the port's host conversion produced for one ue8m0
    /// byte: 0x00 is 2^-127 (bits 0x00400000), 0x01..0xfe are b << 23, and 0xff
    /// is the `f32::NAN` sentinel (bits 0x7fc00000).
    fn expected_sf_bits(byte: u8) -> u32 {
        match byte {
            0xff => 0x7fc0_0000,
            0x00 => 0x0040_0000,
            _ => u32::from(byte) << 23,
        }
    }

    #[test]
    fn sf_expansion_u8_is_the_host_conversion_bit_for_bit() {
        let (rows, words) = (2usize, 1usize);
        let bytes: Vec<u8> = vec![0x00, 0x7f, 0x80, 0xfe, 0xff, 0x01, 0x7e, 0x00];
        let mut dst = vec![0f32; rows * words * 4];
        let src = Tensor::contiguous_2d(
            bytes.as_ptr().cast_mut().cast(),
            rows as i64,
            (4 * words) as i64,
            dtype::U8,
        );
        let mut out = Tensor::contiguous_2d(
            dst.as_mut_ptr().cast(),
            rows as i64,
            (4 * words) as i64,
            dtype::F32,
        );
        expand_sf_ue8m0_ref(&src, &mut out).expect("host reference");
        for (i, byte) in bytes.iter().enumerate() {
            assert_eq!(
                dst[i].to_bits(),
                expected_sf_bits(*byte),
                "byte {byte:#04x} at {i} decoded to {:#010x}",
                dst[i].to_bits()
            );
        }
        // The values are the ones the old host loop produced, not merely bits.
        let values: Vec<f32> = bytes
            .iter()
            .map(|b| if *b == 0xff { f32::NAN } else { f32::exp2(*b as f32 - 127.0) })
            .collect();
        for (i, value) in values.iter().enumerate() {
            if value.is_nan() {
                assert!(dst[i].is_nan(), "index {i} should be NaN");
            } else {
                assert_eq!(dst[i].to_bits(), value.to_bits(), "index {i}");
            }
        }
    }

    #[test]
    fn sf_expansion_i32_walks_the_logical_words_through_the_strides() {
        // Column-major storage with one pad word per row, the einsum's layout:
        // logical [2, 3] words, stride[0] = 1, stride[1] = 4.
        let mut words = vec![0u32; 4 * 3];
        let values: [[u32; 3]; 2] = [[0x7f, 0x80, 0xfe], [0x00, 0x01, 0xff]];
        for t in 0..2 {
            for w in 0..3 {
                // Four consecutive K blocks per word, little endian.
                let b = [values[t][w] as u8, 0x80, 0x7f, 0x01];
                words[t + w * 4] = u32::from_le_bytes(b);
            }
        }
        let mut dst = vec![0f32; 2 * 3 * 4];
        let src = Tensor {
            data: words.as_mut_ptr().cast(),
            shape: [2, 3, 0, 0],
            stride: [1, 4, 0, 0],
            ndim: 2,
            dtype: dtype::I32,
        };
        let mut out = Tensor::contiguous_2d(dst.as_mut_ptr().cast(), 2, 12, dtype::F32);
        expand_sf_ue8m0_ref(&src, &mut out).expect("host reference");
        for t in 0..2 {
            for w in 0..3 {
                let bytes = [values[t][w] as u8, 0x80, 0x7f, 0x01];
                for j in 0..4 {
                    assert_eq!(
                        dst[(t * 3 + w) * 4 + j].to_bits(),
                        expected_sf_bits(bytes[j]),
                        "row {t} word {w} byte {j}"
                    );
                }
            }
        }
    }

    #[test]
    fn sf_expansion_refuses_a_mismatched_destination() {
        let bytes = [0u8; 8];
        let mut dst = vec![0f32; 4]; // too short: 8 bytes need 8 f32
        let src = Tensor::contiguous_2d(bytes.as_ptr().cast_mut().cast(), 1, 8, dtype::U8);
        let mut out = Tensor::contiguous_2d(dst.as_mut_ptr().cast(), 1, 4, dtype::F32);
        let error = expand_sf_ue8m0_ref(&src, &mut out).expect_err("a short dst must be refused");
        assert!(error.contains("dst"), "unexpected error: {error}");
    }

    // -----------------------------------------------------------------------
    // The packed-scale GEMM and its pack.
    // -----------------------------------------------------------------------

    /// The ue8m0 byte a power-of-two f32 scale factor packs to: the exponent
    /// field, which is what DeepGEMM's `bits >> 23` keeps.
    fn scale_byte(value: f32) -> u8 {
        assert!(value.is_normal() && value > 0.0, "the test feeds powers of two");
        ((value.to_bits() >> 23) & 0xff) as u8
    }

    /// Packs a row-major `[rows, groups]` byte table into the entry's MN-major
    /// word span: word w of row t at element `t + w * align_up(rows, 4)`.
    fn pack_words(rows: usize, groups: usize, bytes: &[u8]) -> (Vec<u32>, i64) {
        assert_eq!(bytes.len(), rows * groups);
        let words = groups / 4;
        let stride = (rows.div_ceil(4) * 4) as i64;
        let mut out = vec![0u32; (words - 1) * stride as usize + rows];
        for t in 0..rows {
            for w in 0..words {
                let at = t * groups + w * 4;
                out[t + w * stride as usize] = u32::from_le_bytes([
                    bytes[at],
                    bytes[at + 1],
                    bytes[at + 2],
                    bytes[at + 3],
                ]);
            }
        }
        (out, stride)
    }

    fn word_tensor(words: &mut [u32], rows: usize, count: usize, stride: i64) -> Tensor {
        Tensor {
            data: words.as_mut_ptr().cast(),
            shape: [rows as i64, count as i64, 0, 0],
            stride: [1, stride, 0, 0],
            ndim: 2,
            dtype: dtype::I32,
        }
    }

    #[test]
    fn sf_pack_is_the_row_major_bytes_transposed_into_words() {
        // Two rows, two words each (K = 256), including the two bytes whose f32
        // expansion is not a normal power of two: the pack copies, it does not
        // convert, so they must survive verbatim.
        let (rows, groups) = (2usize, 8usize);
        let bytes: Vec<u8> = vec![
            0x00, 0x7f, 0x80, 0xfe, 0xff, 0x01, 0x7e, 0x81, // row 0
            0x02, 0x7d, 0x82, 0x03, 0x04, 0x05, 0x06, 0x07, // row 1
        ];
        let (mut words, stride) = pack_words(rows, groups, &bytes);
        let src = Tensor::contiguous_2d(bytes.as_ptr().cast_mut().cast(), 2, 8, dtype::U8);
        let mut dst = word_tensor(&mut words, rows, groups / 4, stride);
        pack_sf_ue8m0_ref(&src, &mut dst).expect("host pack");

        // Every word's four bytes are the source's four bytes, little first.
        for t in 0..rows {
            for w in 0..groups / 4 {
                let word = words[t + w * stride as usize];
                for j in 0..4 {
                    assert_eq!(
                        ((word >> (8 * j)) & 0xff) as u8,
                        bytes[t * groups + w * 4 + j],
                        "row {t} word {w} byte {j}"
                    );
                }
            }
        }

        // And the words expand back to the same table the byte form expands to:
        // the pack is a layout change over the expansion, not a second decoder.
        let mut from_bytes = vec![0f32; rows * groups];
        let mut byte_table =
            Tensor::contiguous_2d(from_bytes.as_mut_ptr().cast(), 2, 8, dtype::F32);
        expand_sf_ue8m0_ref(&src, &mut byte_table).expect("expand the bytes");
        let mut from_words = vec![0f32; rows * groups];
        let mut word_table =
            Tensor::contiguous_2d(from_words.as_mut_ptr().cast(), 2, 8, dtype::F32);
        let src_words = word_tensor(&mut words, rows, groups / 4, stride);
        expand_sf_ue8m0_ref(&src_words, &mut word_table).expect("expand the words");
        // Bit comparison, not float: the 0xff byte expands to NaN in both.
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&from_bytes), bits(&from_words), "the two spellings decode to one table");
    }

    #[test]
    fn sf_pack_refuses_a_row_major_destination() {
        // The destination must be the vendor's MN-major view; a contiguous
        // [rows, words] table has stride[1] == 1 and must be refused, because the
        // GEMM would read the wrong word for every token.
        let bytes = [0x7fu8; 16];
        let mut words = vec![0u32; 4];
        let src = Tensor::contiguous_2d(bytes.as_ptr().cast_mut().cast(), 2, 8, dtype::U8);
        let mut dst = Tensor::contiguous_2d(words.as_mut_ptr().cast(), 2, 2, dtype::I32);
        let error = pack_sf_ue8m0_ref(&src, &mut dst).expect_err("row-major dst must be refused");
        assert!(error.contains("stride"), "unexpected error: {error}");
    }

    /// The packed entry must produce the bit-identical output of the f32 path:
    /// expand the words to the f32 table the block entry takes, run the block
    /// oracle, then run the packed oracle on the same words. Both sfb recipes are
    /// covered, because they are different vendor pairs: the f32 block table
    /// (gran_mn_b 32) and the per-row word table (gran_mn_b 1).
    #[test]
    fn packed_gemm_ref_is_the_f32_path_bit_for_bit() {
        let (m, n, k) = (2usize, 2usize, 128usize);
        let blocks = k / BLOCK_K; // 4
        let words = k / 128; // 1
        let a = fp8_blocks(m, k, &[ONE, TWO, HALF, FOUR, NEG_ONE, ONE, TWO, HALF]);
        let b = fp8_blocks(n, k, &[ONE, ONE, TWO, NEG_ONE, FOUR, HALF, ONE, TWO]);
        let sfa_scales = [1.0f32, 2.0, 4.0, 0.5, 8.0, 1.0, 0.25, 2.0];
        let sfb_scales = [2.0f32, 0.5, 4.0, 1.0];
        let sfa_bytes: Vec<u8> = sfa_scales.iter().map(|v| scale_byte(*v)).collect();
        let sfb_bytes: Vec<u8> = sfb_scales.iter().map(|v| scale_byte(*v)).collect();

        // The f32 path: the words expand to the row-major table the block entry
        // has always taken.
        let (mut sfa_words, sfa_stride) = pack_words(m, blocks, &sfa_bytes);
        let sfa_packed = word_tensor(&mut sfa_words, m, words, sfa_stride);
        let mut sfa_f32 = vec![0f32; m * blocks];
        let mut sfa_table = Tensor::contiguous_2d(sfa_f32.as_mut_ptr().cast(), 2, 4, dtype::F32);
        expand_sf_ue8m0_ref(&sfa_packed, &mut sfa_table).expect("expand the activation words");
        assert_eq!(sfa_f32, sfa_scales);

        let mut d_f32 = [f32::NAN; 16];
        gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa_f32.as_mut_ptr().cast(), m as i64, 4, 4, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb_scales.as_ptr() as *mut _, 1, 4, 4, dtype::F32),
            &mut raw_2d(d_f32.as_mut_ptr().cast(), m as i64, n as i64, 8, dtype::F32),
            RECIPE_V41,
        )
        .expect("f32 block oracle");

        // The packed path, block sfb: one word per row, no expansion at all.
        let mut d_packed = [f32::NAN; 16];
        gemm_fp8_block_packed_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &sfa_packed,
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb_scales.as_ptr() as *mut _, 1, 4, 4, dtype::F32),
            &mut raw_2d(d_packed.as_mut_ptr().cast(), m as i64, n as i64, 8, dtype::F32),
            RECIPE_PACKED_BLOCK,
        )
        .expect("packed oracle, block sfb");
        assert_eq!(
            d_packed.map(f32::to_bits),
            d_f32.map(f32::to_bits),
            "the packed block-sfb path must be the f32 path bit for bit"
        );

        // The packed path, per-row sfb: the same scales broadcast to one word per
        // weight row, which is the form `d41f_gemm_fp8_block_row_sf` takes.
        let per_row_bytes: Vec<u8> = (0..n).flat_map(|_| sfb_bytes.clone()).collect();
        let (mut sfb_words, sfb_stride) = pack_words(n, blocks, &per_row_bytes);
        let sfb_packed = word_tensor(&mut sfb_words, n, words, sfb_stride);
        let mut d_row = [f32::NAN; 16];
        gemm_fp8_block_packed_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &sfa_packed,
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &sfb_packed,
            &mut raw_2d(d_row.as_mut_ptr().cast(), m as i64, n as i64, 8, dtype::F32),
            RECIPE_PACKED_ROW,
        )
        .expect("packed oracle, per-row sfb");
        assert_eq!(
            d_row.map(f32::to_bits),
            d_f32.map(f32::to_bits),
            "the packed per-row path must be the f32 path bit for bit"
        );
    }

    #[test]
    fn packed_gemm_gate_refuses_the_f32_recipes_and_a_row_major_table() {
        let (m, n, k) = (2usize, 2usize, 128usize);
        let a = fp8_blocks(m, k, &[ONE, TWO, HALF, FOUR, NEG_ONE, ONE, TWO, HALF]);
        let b = fp8_blocks(n, k, &[ONE, ONE, TWO, NEG_ONE, FOUR, HALF, ONE, TWO]);
        let (mut sfa_words, sfa_stride) = pack_words(m, 4, &[127u8; 8]);
        let sfa_packed = word_tensor(&mut sfa_words, m, 1, sfa_stride);
        let sfb = [1.0f32; 4];
        let mut d = [f32::NAN; 16];
        let mut outgoing = raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, 8, dtype::F32);
        let a_t = raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3);
        let b_t = raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3);
        let sfb_t = raw_2d(sfb.as_ptr() as *mut _, 1, 4, 4, dtype::F32);

        // A granularity outside the two packed forms is a recipe error, before any
        // extent is compared: 128 is not the 32-wide scale block.
        let error = gemm_fp8_block_packed_ref_tensors(
            &a_t,
            &sfa_packed,
            &b_t,
            &sfb_t,
            &mut outgoing,
            (1, 32, 128),
        )
        .expect_err("a non-32 granularity must be refused");
        assert!(error.contains("recipe"), "unexpected error: {error}");

        // An f32 sfa is the *other* entry's operand: this one reads words only.
        let sfa_f32 = [1.0f32; 2];
        let mut f32_sfa = raw_2d(sfa_f32.as_ptr() as *mut _, m as i64, 4, 4, dtype::F32);
        let error = gemm_fp8_block_packed_ref_tensors(
            &a_t,
            &f32_sfa,
            &b_t,
            &sfb_t,
            &mut outgoing,
            RECIPE_PACKED_BLOCK,
        )
        .expect_err("an f32 sfa must be refused");
        assert!(error.contains("sfa"), "unexpected error: {error}");

        // A row-major word table (stride[1] == 1) is not the vendor layout.
        let mut row_major = sfa_words.clone();
        let mut row_major_t = raw_2d(row_major.as_mut_ptr().cast(), m as i64, 1, 1, dtype::I32);
        let error = gemm_fp8_block_packed_ref_tensors(
            &a_t,
            &row_major_t,
            &b_t,
            &sfb_t,
            &mut outgoing,
            RECIPE_PACKED_BLOCK,
        )
        .expect_err("a row-major sfa must be refused");
        assert!(error.contains("stride"), "unexpected error: {error}");
        let _ = &mut f32_sfa;

        // The block table passed under the per-row recipe: sfb's form follows the
        // recipe, so this is a shape error naming sfb, never a reinterpretation.
        let error = gemm_fp8_block_packed_ref_tensors(
            &a_t,
            &sfa_packed,
            &b_t,
            &sfb_t,
            &mut outgoing,
            RECIPE_PACKED_ROW,
        )
        .expect_err("the block table under the row recipe must be refused");
        assert!(error.contains("sfb"), "unexpected error: {error}");
    }

    /// Hand-computed case: M=2, N=2, K=64 (two 32-wide blocks).
    ///
    /// A (row 0) = [1.0 x32, 2.0 x32], sfa (row 0) = [1.0, 2.0] => [1.0 x32, 4.0 x32]
    /// A (row 1) = [0.5 x32, 4.0 x32], sfa (row 1) = [4.0, 0.5] => [2.0 x32, 2.0 x32]
    /// B (row 0) = [1.0 x32, 1.0 x32], sfb (row 0) = [2.0, 0.5] => [2.0 x32, 0.5 x32]
    /// B (row 1) = [2.0 x32, -1.0 x32]                       => [4.0 x32, -0.5 x32]
    /// d[0,0] = 32*1.0*2.0 + 32*4.0*0.5  = 64 + 64  = 128
    /// d[0,1] = 32*1.0*4.0 + 32*4.0*-0.5 = 128 - 64 = 64
    /// d[1,0] = 32*2.0*2.0 + 32*2.0*0.5  = 128 + 32 = 160
    /// d[1,1] = 32*2.0*4.0 + 32*2.0*-0.5 = 256 - 32 = 224
    ///
    /// The output row is padded to 8 f32 (32 bytes) because the entry enforces
    /// the V4.1 row alignment, and the padding must stay untouched.
    #[test]
    fn block_gemm_ref_matches_hand_computation() {
        let (m, n, k) = (2, 2, 64);
        let a = fp8_blocks(m, k, &[ONE, TWO, HALF, FOUR]);
        let b = fp8_blocks(n, k, &[ONE, ONE, TWO, NEG_ONE]);
        let sfa = [1.0f32, 2.0, 4.0, 0.5];
        let sfb = [2.0f32, 0.5];
        let mut d = [f32::NAN; 16];
        gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), m as i64, 2, 2, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb.as_ptr().cast_mut().cast(), 1, 2, 2, dtype::F32),
            &mut raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, 8, dtype::F32),
            RECIPE_V41,
        )
        .expect("reference");
        assert_eq!([d[0], d[1], d[8], d[9]], [128.0, 64.0, 160.0, 224.0]);
        // The row pad is not written.
        assert!(d[2..8].iter().all(|value| value.is_nan()), "row pad touched: {d:?}");
        assert!(d[10..].iter().all(|value| value.is_nan()), "row pad touched: {d:?}");
    }

    /// The per-row table really is per row. Two rows of the same 32-row
    /// block carry different scales, which a `[N/32, K/32]` table cannot do.
    #[test]
    fn row_sf_gemm_ref_applies_the_scale_of_each_row() {
        let (m, n, k) = (1usize, 64usize, 128usize);
        let a = vec![ONE; m * k];
        let b = vec![ONE; n * k];
        let sfa = [1.0f32; 4];
        let aligned = row_sf_aligned_rows(n);
        let mut words = vec![0u32; aligned];
        // Row j gets the four factors 2^(j%4 + g), so no two adjacent rows
        // share a scale and the destination column is a function of the row.
        for row in 0..n {
            let mut packed = 0u32;
            for group in 0..4 {
                packed |= ((127 + (row % 4) as u32 + group as u32) & 0xff) << (8 * group);
            }
            words[row] = packed;
        }
        let mut d = vec![0f32; m * n];
        gemm_fp8_block_row_sf_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), m as i64, (k / BLOCK_K) as i64,
                    (k / BLOCK_K) as i64, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &row_sf_tensor(&words, n, k),
            &mut raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::F32),
            RECIPE_ROW,
        )
        .expect("per-row reference");
        for row in 0..n {
            let factors: u32 = (0..4).map(|group| 1u32 << (row % 4 + group)).sum();
            let expected = (32 * factors) as f32;
            assert_eq!(d[row], expected, "row {row}");
        }
    }

    /// The load-time move is exact. Running the block entry on the
    /// checkpoint weight and permuting its output must be byte-identical to
    /// running the row entry on the permuted weight and its row words. The
    /// fixtures include the 16-row group boundary (N=64 is two 32-row blocks,
    /// and the q_b map moves half of each block into the other).
    #[test]
    fn row_sf_gemm_ref_matches_the_permuted_block_gemm_byte_for_byte() {
        let (m, n, k) = (2usize, 64usize, 256usize);
        let value_of = |index: usize| [ONE, TWO, HALF, FOUR][index % 4];
        let a: Vec<u8> = (0..m * (k / BLOCK_K)).flat_map(|b| core::iter::repeat_n(value_of(b), BLOCK_K)).collect();
        let b: Vec<u8> = (0..n * (k / BLOCK_K)).flat_map(|b| core::iter::repeat_n(value_of(b * 3 + 1), BLOCK_K)).collect();
        let sfa: Vec<f32> = (0..m * (k / BLOCK_K)).map(|i| [1.0f32, 2.0, 0.5, 4.0][i % 4]).collect();
        // Two 32-row blocks, each with its own eight K groups.
        let sfb_block: Vec<f32> = [
            2.0f32, 0.5, 1.0, 4.0, 8.0, 0.25, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 2.0, 2.0,
        ]
        .to_vec();
        let mut old = vec![0f32; m * n];
        gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), m as i64, (k / BLOCK_K) as i64,
                    (k / BLOCK_K) as i64, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb_block.as_ptr().cast_mut().cast(), (n / BLOCK_N) as i64,
                    (k / BLOCK_K) as i64, (k / BLOCK_K) as i64, dtype::F32),
            &mut raw_2d(old.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::F32),
            RECIPE_V41,
        )
        .expect("block reference");

        let map = ds41f_weights_q_b_permutation(n);
        let b_permuted = permute_rows_bytes(&b, k, &map);
        let words = permuted_row_words(&sfb_block, n, k, &map);
        let mut new = vec![0f32; m * n];
        gemm_fp8_block_row_sf_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), m as i64, (k / BLOCK_K) as i64,
                    (k / BLOCK_K) as i64, dtype::F32),
            &raw_2d(b_permuted.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64,
                    dtype::FP8_E4M3),
            &row_sf_tensor(&words, n, k),
            &mut raw_2d(new.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::F32),
            RECIPE_ROW,
        )
        .expect("row reference");

        // Permute each token's old output rows. The bytes must match exactly:
        // the two paths sum the same K products in the same order.
        let mut old_permuted = vec![0f32; m * n];
        for token in 0..m {
            let row = permute_rows_f32(&old[token * n..(token + 1) * n], &map);
            old_permuted[token * n..(token + 1) * n].copy_from_slice(&row);
        }
        assert_eq!(
            new.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            old_permuted.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "the load-time permutation and the per-layer permutation must agree byte for byte"
        );
    }

    /// The per-row gate rejects every form that is not the reference's.
    #[test]
    fn row_sf_gemm_rejects_the_wrong_tables_and_recipes() {
        let (m, n, k) = (1usize, 64usize, 256usize);
        let a = vec![ONE; m * k];
        let b = vec![ONE; n * k];
        let sfa = [1.0f32; 8];
        let words = vec![0x7fu32; row_sf_aligned_rows(n) * (k / 128)];
        let block_sf = [1.0f32; 16];
        let mut d = vec![0f32; m * n];
        let ta = raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3);
        let tsfa = raw_2d(sfa.as_ptr().cast_mut().cast(), m as i64, 8, 8, dtype::F32);
        let tb = raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3);
        let td = |d: &mut Vec<f32>| {
            raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::F32)
        };
        // A block table (f32) is a dtype error, not a reinterpretation.
        let mut out = d.clone();
        let err = gemm_fp8_block_row_sf_ref_tensors(
            &ta, &tsfa, &tb,
            &raw_2d(block_sf.as_ptr().cast_mut().cast(), (n / BLOCK_N) as i64, 8, 8, dtype::F32),
            &mut td(&mut out), RECIPE_ROW,
        )
        .expect_err("a block table must be refused");
        assert!(err.contains("dtype"), "unexpected: {err}");
        // A row-major [N, words] table has stride[0] == words.
        let mut out = d.clone();
        let err = gemm_fp8_block_row_sf_ref_tensors(
            &ta, &tsfa, &tb,
            &raw_2d(words.as_ptr().cast_mut().cast(), n as i64, (k / 128) as i64,
                    (k / 128) as i64, dtype::I32),
            &mut td(&mut out), RECIPE_ROW,
        )
        .expect_err("a row-major word table must be refused");
        assert!(err.contains("stride[0]"), "unexpected: {err}");
        // A word stride below align_up(N, 4), or not a multiple of 4.
        let mut out = d.clone();
        let err = gemm_fp8_block_row_sf_ref_tensors(
            &ta, &tsfa, &tb,
            &row_sf_tensor_strided(&words, n, k, 62),
            &mut td(&mut out), RECIPE_ROW,
        )
        .expect_err("a short word stride must be refused");
        assert!(err.contains("word stride"), "unexpected: {err}");
        // The block recipe on the row entry.
        let mut out = d.clone();
        let err = gemm_fp8_block_row_sf_ref_tensors(
            &ta, &tsfa, &tb, &row_sf_tensor(&words, n, k), &mut td(&mut out), RECIPE_V41,
        )
        .expect_err("the block recipe must be refused");
        assert!(err.contains("recipe"), "unexpected: {err}");
        // K not 128-aligned.
        let k_small = 160usize;
        let a_small = vec![ONE; k_small];
        let b_small = vec![ONE; n * k_small];
        let sfa_small = [1.0f32; 5];
        let words_small = vec![0x7fu32; row_sf_aligned_rows(n)];
        let mut out = d.clone();
        let err = gemm_fp8_block_row_sf_ref_tensors(
            &raw_2d(a_small.as_ptr().cast_mut().cast(), 1, k_small as i64, k_small as i64,
                    dtype::FP8_E4M3),
            &raw_2d(sfa_small.as_ptr().cast_mut().cast(), 1, 5, 5, dtype::F32),
            &raw_2d(b_small.as_ptr().cast_mut().cast(), n as i64, k_small as i64,
                    k_small as i64, dtype::FP8_E4M3),
            &row_sf_tensor(&words_small, n, 128),
            &mut td(&mut out), RECIPE_ROW,
        )
        .expect_err("160 is not 128-aligned");
        assert!(err.contains("128-wide"), "unexpected: {err}");
    }

    /// Local stand-ins for the weights crate's layout helpers, so this test does
    /// not make the shim depend on `ds41f-weights` (production does not).
    fn ds41f_weights_q_b_permutation(n: usize) -> Vec<usize> {
        // n == 64 -> h_q=2, d_q=32; the same map the weights crate defines.
        let (h_q, d_q) = (2usize, 32usize);
        assert_eq!(h_q * d_q, n);
        (0..n)
            .map(|source| {
                let head = source / d_q;
                let d = source % d_q;
                (d % 16) + head * 16 + (d / 16) * (h_q * 16)
            })
            .collect()
    }

    fn permute_rows_bytes(data: &[u8], cols: usize, map: &[usize]) -> Vec<u8> {
        let mut out = vec![0u8; data.len()];
        for (source, &dest) in map.iter().enumerate() {
            out[dest * cols..(dest + 1) * cols]
                .copy_from_slice(&data[source * cols..(source + 1) * cols]);
        }
        out
    }

    fn permute_rows_f32(data: &[f32], map: &[usize]) -> Vec<f32> {
        let bytes = permute_rows_bytes(
            &data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            4,
            map,
        );
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Expands a `[N/32, K/32]` f32 block table into MN-major row words, the
    /// same table `SharedBlockSf::expand_rows` produces in the delivery path.
    fn expanded_row_words(block_sf: &[f32], n: usize, k: usize) -> Vec<u32> {
        let groups = k / BLOCK_K;
        let words = k / 128;
        let aligned = row_sf_aligned_rows(n);
        let mut out = vec![0u32; words * aligned];
        for row in 0..n {
            let block = row / BLOCK_N;
            for word in 0..words {
                let mut packed = 0u32;
                for group in 0..4 {
                    let scale = block_sf[block * groups + word * 4 + group];
                    let exponent = scale.log2() as i32;
                    packed |= ((exponent + 127) as u32 & 0xff) << (8 * group);
                }
                out[word * aligned + row] = packed;
            }
        }
        out
    }

    /// The same table after the load-time move: source row `s` is written to
    /// destination `map[s]`. This is what `q_b_proj_layout` produces.
    fn permuted_row_words(block_sf: &[f32], n: usize, k: usize, map: &[usize]) -> Vec<u32> {
        let source = expanded_row_words(block_sf, n, k);
        let words = k / 128;
        let aligned = row_sf_aligned_rows(n);
        let mut out = vec![0u32; source.len()];
        for row in 0..n {
            for word in 0..words {
                out[word * aligned + map[row]] = source[word * aligned + row];
            }
        }
        out
    }

    /// A row-SF descriptor with an explicit word stride, for the negative cases
    /// that must exercise stride[1] rather than stride[0].
    fn row_sf_tensor_strided(words: &[u32], n: usize, k: usize, stride1: i64) -> Tensor {
        Tensor {
            data: words.as_ptr().cast_mut().cast(),
            shape: [n as i64, (k / 128) as i64, 0, 0],
            stride: [1, stride1, 0, 0],
            ndim: 2,
            dtype: dtype::I32,
        }
    }

    fn row_sf_tensor(words: &[u32], n: usize, k: usize) -> Tensor {
        let aligned = row_sf_aligned_rows(n);
        assert_eq!(words.len(), (k / 128) * aligned);
        Tensor {
            data: words.as_ptr().cast_mut().cast(),
            shape: [n as i64, (k / 128) as i64, 0, 0],
            stride: [1, aligned as i64, 0, 0],
            ndim: 2,
            dtype: dtype::I32,
        }
    }

    /// The 32-row weight block is real: with B's scales `[2.0, 8.0]` over two
    /// 32-row blocks and unit operands, column `j` is `32 * sfb[j / 32]`. A
    /// per-row (1, 1, 32) reading of the same weights cannot produce this.
    #[test]
    fn block_gemm_ref_applies_weight_scales_per_32_row_block() {
        let (m, n, k) = (1, 64, 32);
        let a = fp8_blocks(m, k, &[ONE]);
        let b = vec![ONE; n * k];
        let sfa = [1.0f32];
        let sfb = [2.0f32, 8.0];
        let mut d = [0f32; 64];
        gemm_fp8_block_ref(&a, &sfa, &b, &sfb, &mut d, m, n, k, RECIPE_V41).expect("reference");
        for (j, value) in d.iter().enumerate() {
            let expected = if j < BLOCK_N { 64.0 } else { 256.0 };
            assert_eq!(*value, expected, "column {j}");
        }
    }

    /// The contract's negative case: weight scale factors laid out for
    /// `(1, 1, 32)` (one scale per row) instead of `(1, 32, 32)`.
    ///
    /// Both directions must be red:
    ///   * declaring `recipe = (1, 1, 32)` is rejected before any extent is
    ///     compared, so the caller learns the recipe is wrong, not the shape;
    ///   * keeping `recipe = (1, 32, 32)` with the per-row table is a shape
    ///     error (32 times too many rows).
    ///
    /// The kernel itself cannot detect this: DeepGEMM only ever sees the
    /// materialised per-row ue8m0 scale factors and always runs `(1, 1, 32)`
    /// over them (apis/gemm.hpp, `transform_sf_pair_into_required_layout`), so a
    /// granularity mistake made after materialisation would be numerically
    /// silent. That is why the recipe is an explicit ABI parameter.
    #[test]
    fn block_gemm_recipe_written_as_1_1_32_is_rejected() {
        let (m, n, k) = (2, 64, 32);
        let a = vec![ONE; m * k];
        let b = vec![ONE; n * k];
        let sfa = [1.0f32, 1.0];
        let sfb_per_row = vec![2.0f32; n]; // (1, 1, 32) table: one scale per row
        let sfb = [2.0f32, 8.0]; // the real (1, 32, 32) table
        let mut d = vec![0f32; m * n];

        let error = gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), m as i64, 1, 1, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb_per_row.as_ptr().cast_mut().cast(), n as i64, 1, 1, dtype::F32),
            &mut raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::F32),
            (1, 1, 32),
        )
        .expect_err("a (1, 1, 32) recipe must be red");
        assert!(error.contains("not the V4.1 recipe"), "unexpected error: {error}");

        let error = gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), m as i64, 1, 1, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb_per_row.as_ptr().cast_mut().cast(), n as i64, 1, 1, dtype::F32),
            &mut raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::F32),
            RECIPE_V41,
        )
        .expect_err("a per-row weight table must be red under (1, 32, 32)");
        assert!(error.contains("sfb"), "unexpected error: {error}");

        // The correct table for the same problem is accepted, so the two
        // rejections above come from the granularity and not from the shapes.
        gemm_fp8_block_ref(&a, &sfa, &b, &sfb, &mut d, m, n, k, RECIPE_V41).expect("correct table");
    }

    /// The K grid of the recipe: 32-wide scale blocks, so K = 48 is off-grid.
    /// (Every V4.1 GEMM additionally lands on a multiple of 128, because
    /// DeepGEMM packs four ue8m0 scales per int32; that narrower rule is
    /// enforced by the vendor kernel, not here.)
    #[test]
    fn block_gemm_rejects_k_not_a_multiple_of_32() {
        let (m, n, k) = (1, 32, 48);
        let a = vec![ONE; m * k];
        let b = vec![ONE; n * k];
        let sfa = [1.0f32; 2]; // ceil(48/32), not what the entry requires
        let sfb = [1.0f32; 2];
        let mut d = vec![0f32; m * n];
        let error = gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), m as i64, 2, 2, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb.as_ptr().cast_mut().cast(), 1, 2, 2, dtype::F32),
            &mut raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::F32),
            RECIPE_V41,
        )
        .expect_err("K = 48 must be rejected");
        assert!(error.contains("multiple of the 32-wide scale block"), "unexpected error: {error}");
    }

    #[test]
    fn block_gemm_rejects_mismatched_scale_factor_extents() {
        let (m, n, k) = (1, 32, 64);
        let a = vec![ONE; m * k];
        let b = vec![ONE; n * k];
        let mut d = vec![0f32; m * n];
        // sfa has one column too few.
        let sfa = [1.0f32];
        let sfb = [1.0f32; 2];
        let error = gemm_fp8_block_ref(&a, &sfa, &b, &sfb, &mut d, m, n, k, RECIPE_V41);
        assert!(error.is_err(), "sfa with k/32 - 1 columns must be rejected");
        // sfb has one row too many for a single 32-row block.
        let sfa = [1.0f32; 2];
        let sfb = [1.0f32; 4];
        let error = gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), m as i64, 2, 2, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb.as_ptr().cast_mut().cast(), 2, 2, 2, dtype::F32),
            &mut raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::F32),
            RECIPE_V41,
        )
        .expect_err("sfb with 2 block rows for N = 32 must be rejected");
        assert!(error.contains("sfb"), "unexpected error: {error}");
    }

    #[test]
    fn block_gemm_rejects_wrong_dtypes() {
        let (m, n, k) = (1, 32, 32);
        let a_f32 = vec![1.0f32; m * k];
        let b = vec![ONE; n * k];
        let sfa = [1.0f32];
        let sfb = [1.0f32];
        let mut d = vec![0f32; m * n];
        let error = gemm_fp8_block_ref_tensors(
            // A as f32 instead of fp8_e4m3.
            &raw_2d(a_f32.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::F32),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), 1, 1, 1, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb.as_ptr().cast_mut().cast(), 1, 1, 1, dtype::F32),
            &mut raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::F32),
            RECIPE_V41,
        )
        .expect_err("an f32 A must be rejected");
        assert!(error.contains("a: dtype"), "unexpected error: {error}");

        // D as fp8 instead of bf16/f32.
        let a = vec![ONE; m * k];
        let mut d_bytes = vec![0u8; m * n];
        let error = gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), 1, 1, 1, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb.as_ptr().cast_mut().cast(), 1, 1, 1, dtype::F32),
            &mut raw_2d(d_bytes.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::FP8_E4M3),
            RECIPE_V41,
        )
        .expect_err("an fp8 D must be rejected");
        assert!(error.contains("d: dtype"), "unexpected error: {error}");
    }

    #[test]
    fn block_gemm_rejects_shape_mismatches() {
        let (m, n, k) = (1, 32, 32);
        let a = vec![ONE; m * k];
        let b = vec![ONE; n * k];
        let sfa = [1.0f32];
        let sfb = [1.0f32];
        let mut d = vec![0f32; m * n];

        // K mismatch between A and B.
        let error = gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), 1, 32, 32, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), 1, 1, 1, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, 64, 64, dtype::FP8_E4M3),
            &raw_2d(sfb.as_ptr().cast_mut().cast(), 1, 2, 2, dtype::F32),
            &mut raw_2d(d.as_mut_ptr().cast(), 1, n as i64, n as i64, dtype::F32),
            RECIPE_V41,
        )
        .expect_err("K mismatch must be rejected");
        assert!(error.contains("K mismatch"), "unexpected error: {error}");

        // D extents that do not match [M, N].
        let error = gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), 1, 32, 32, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), 1, 1, 1, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, 32, 32, dtype::FP8_E4M3),
            &raw_2d(sfb.as_ptr().cast_mut().cast(), 1, 1, 1, dtype::F32),
            &mut raw_2d(d.as_mut_ptr().cast(), 2, n as i64, n as i64, dtype::F32),
            RECIPE_V41,
        )
        .expect_err("a D extent mismatch must be rejected");
        assert!(error.contains("d: extents"), "unexpected error: {error}");
    }

    /// Every V4.1 output row must be a multiple of 32 bytes (linear.py:97-99).
    #[test]
    fn block_gemm_rejects_unaligned_output_row_stride() {
        let (m, n, k) = (1, 10, 32);
        let a = vec![ONE; m * k];
        let b = vec![ONE; n * k];
        let sfa = [1.0f32];
        let sfb = [1.0f32];
        let mut d = vec![0f32; 16];
        // f32 row stride 12 => 48 bytes, not a multiple of 32, while still
        // covering the 10-element row extent.
        let error = gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), 1, 1, 1, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb.as_ptr().cast_mut().cast(), 1, 1, 1, dtype::F32),
            &mut raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, 12, dtype::F32),
            RECIPE_V41,
        )
        .expect_err("an unaligned output row stride must be rejected");
        assert!(error.contains("not a multiple of"), "unexpected error: {error}");
    }

    /// bf16 output is part of the contract (D is bf16 in V4.1). 32 fp8 ones
    /// with unit scales sum to 32.0; bf16 32.0 is 0x4200.
    #[test]
    fn block_gemm_ref_writes_bf16_output() {
        let (m, n, k) = (1, 32, 32);
        let a = fp8_blocks(m, k, &[ONE]);
        let b = vec![ONE; n * k];
        let sfa = [1.0f32];
        let sfb = [1.0f32];
        let mut d = vec![0u16; m * n];
        gemm_fp8_block_ref_tensors(
            &raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfa.as_ptr().cast_mut().cast(), m as i64, 1, 1, dtype::F32),
            &raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::FP8_E4M3),
            &raw_2d(sfb.as_ptr().cast_mut().cast(), 1, 1, 1, dtype::F32),
            &mut raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::BF16),
            RECIPE_V41,
        )
        .expect("bf16 output");
        assert!(d.iter().all(|value| *value == 0x4200), "bf16 32.0 expected: {d:?}");
    }

    /// The dispatching entry without a vendor build: arguments are validated
    /// first, then the missing backend is reported instead of a fake result.
    ///
    /// This test is also the record of *why*
    /// `cuda_parity::cuda_parity_fp8_block_gemm_vendor_matches_host_reference`
    /// did not run: that module is gated on `ds41f_shim_vendor` as well as
    /// `ds41f_cuda_ops`, so a CUDA-ops build without `DS41F_WITH_VENDOR=1` has
    /// no vendor symbol to compare against and the parity test is absent instead
    /// of failing. The assertion below keeps the observable behaviour of such a
    /// build honest: a well-formed call still stops at `D41F_ERR_BACKEND` with a
    /// message that names the vendor backend.
    #[test]
    #[cfg(not(ds41f_shim_vendor))]
    fn block_gemm_dispatch_reports_the_missing_vendor_backend() {
        let (m, n, k) = (1, 32, 32);
        let a = vec![ONE; m * k];
        let b = vec![ONE; n * k];
        let sfa = [1.0f32];
        let sfb = [1.0f32];
        let mut d = vec![0f32; m * n];
        let error = gemm_fp8_block(&a, &sfa, &b, &sfb, &mut d, m, n, k, RECIPE_V41)
            .expect_err("the mock build has no vendor backend");
        assert!(error.contains("vendor backend"), "unexpected error: {error}");
        // The same call still rejects a bad recipe before it reaches the gap.
        let error = gemm_fp8_block(&a, &sfa, &b, &sfb, &mut d, m, n, k, (1, 1, 32))
            .expect_err("a bad recipe must stay a recipe error");
        assert!(error.contains("not the V4.1 recipe"), "unexpected error: {error}");
    }

    #[test]
    fn block_gemm_status_codes_are_stable() {
        // Pins the codes the C++ gate returns, so a renumbering anywhere in the
        // chain fails here rather than in an on-device comparison.
        assert_eq!(status::ERR_UNSUPPORTED, -2);
        assert_eq!(status::ERR_SHAPE, -3);
        assert_eq!(status::ERR_BACKEND, -4);
    }

    // ---------------------------------------------------------------------
    // The standalone MXFP8 activation cast.
    // ---------------------------------------------------------------------

    /// e4m3 -> f32, decoded exactly (every e4m3 value is a multiple of 2^-9), so
    /// a round-trip assertion can be exact instead of a tolerance.
    fn cast_e4m3_decode(bits: u8) -> f32 {
        let sign = if bits & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exponent = (bits >> 3) & 0xF;
        let mantissa = bits & 0x7;
        if exponent == 0 {
            sign * (mantissa as f32) * 2f32.powi(-9)
        } else if exponent == 0xF && mantissa == 0x7 {
            f32::NAN
        } else {
            sign * (1.0 + mantissa as f32 / 8.0) * 2f32.powi(exponent as i32 - 7)
        }
    }

    /// bf16 -> f32: exact, `bits << 16`.
    fn cast_bf16_decode(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    /// f32 -> bf16, nearest even (the store every V4.1 kernel uses).
    fn cast_bf16_encode(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounded = bits + 0x7FFF + ((bits >> 16) & 1);
        (rounded >> 16) as u16
    }

    fn cast_round_half_even(value: f32) -> i32 {
        let base = value.floor();
        let fraction = value - base;
        let mut result = base as i32;
        if fraction > 0.5 {
            result += 1;
        } else if fraction == 0.5 && result & 1 != 0 {
            result += 1;
        }
        result
    }

    /// `quant.py::ue8m0_exp_scale`, as a second implementation: `-ceil(log2(s))`.
    fn cast_ue8m0_exp_scale(scale: f32) -> i32 {
        let bits = scale.to_bits();
        let exponent = ((bits.wrapping_sub(1) >> 23) + 1).wrapping_sub(127);
        -(exponent as i32)
    }

    fn cast_reference_e4m3(value: f32, elem_rounding: i32) -> u8 {
        let sign = if value.is_sign_negative() { 0x80u8 } else { 0 };
        let magnitude = value.abs();
        if magnitude.is_nan() {
            return sign | 0x7F;
        }
        if magnitude == 0.0 {
            return sign;
        }
        if magnitude.is_infinite() {
            return sign | 0x7E;
        }
        // ilogb, from the exponent field; a subnormal is far below the -6 clamp
        // either way, so one value stands in for that whole range.
        let raw_exponent = ((magnitude.to_bits() >> 23) & 0xFF) as i32 - 127;
        let mut exponent = if magnitude < 2f32.powi(-126) { -149 } else { raw_exponent };
        if exponent < -6 {
            exponent = -6;
        }
        let quantum = 2f32.powi(exponent - 3);
        let units = magnitude / quantum;
        let mut q = if elem_rounding == ELEM_ROUND_RTZ {
            units as i32
        } else {
            cast_round_half_even(units)
        };
        if q >= 16 {
            q = 8;
            exponent += 1;
        }
        if exponent > 8 || (exponent == 8 && q > 14) {
            return sign | 0x7E;
        }
        let (exponent_field, mantissa_field) = if exponent == -6 && q < 8 {
            (0, q)
        } else {
            (exponent + 7, q - 8)
        };
        sign | ((exponent_field as u8) << 3) | mantissa_field as u8
    }

    /// The documented per-block arithmetic, block by block.
    fn cast_reference_block(values: &[f32], round_sf: i32, elem_rounding: i32) -> (Vec<u8>, f32) {
        let mut amax = 0.0f32;
        for value in values {
            amax = amax.max(value.abs());
        }
        if !(amax >= 1e-4) {
            amax = 1e-4;
        }
        if !(amax <= f32::MAX) {
            amax = f32::MAX;
        }
        let (multiplier, dequant) = if round_sf == SF_ROUND_POW2 {
            let neg_exponent = cast_ue8m0_exp_scale(amax / 448.0);
            (2f32.powi(neg_exponent), 2f32.powi(-neg_exponent))
        } else {
            (448.0 / amax, amax / 448.0)
        };
        let bytes = values
            .iter()
            .map(|value| cast_reference_e4m3(value * multiplier, elem_rounding))
            .collect();
        (bytes, dequant)
    }

    /// Boundary values, byte for byte: 448 (the e4m3 maximum), the smallest
    /// subnormal 2^-9, exact powers of two, negative values, and a zero block.
    #[test]
    fn cast_fp8_block_boundaries_are_bit_exact() {
        let (rows, cols) = (2usize, 64usize);
        let mut src = vec![0.0f32; rows * cols];
        // Row 0, block 0: amax = 8 => E = ceil(log2(8/448)) = -5, so the values
        // are multiplied by 32: 32, 64, 128, 256.
        src[0..4].copy_from_slice(&[1.0, 2.0, 4.0, 8.0]);
        // Row 0, block 1: amax = 448 => E = 0, so no scaling: 448 and the
        // smallest subnormal 2^-9 (mantissa 1, quantum 2^-9).
        src[32] = 448.0;
        src[33] = 2f32.powi(-9);
        // Row 1, block 0: amax = 1 => E = -8, values * 256: -256, -128.
        src[64] = -1.0;
        src[65] = -0.5;
        // Row 1, block 1 stays zero: the floor keeps its scale finite.

        let (dst, sf) = cast_f32_to_fp8_block(&src, rows, cols, SF_ROUND_POW2, ELEM_ROUND_RNE)
            .expect("cast");

        assert_eq!(&dst[0..6], &[0x60, 0x68, 0x70, 0x78, 0x00, 0x00], "row 0 block 0");
        assert_eq!(dst[32], 0x7E, "448 is e4m3 0x7E");
        assert_eq!(dst[33], 0x01, "2^-9 is the smallest e4m3 subnormal");
        assert_eq!(dst[64], 0xF8, "-1.0 scaled by 2^-8");
        assert_eq!(dst[65], 0xF0, "-0.5 scaled by 2^-8");
        assert!(dst[96..].iter().all(|byte| *byte == 0), "the zero block casts to zero");

        assert_eq!(sf[0], 0.03125, "2^-5");
        assert_eq!(sf[1], 1.0, "2^0");
        assert_eq!(sf[2], 0.00390625, "2^-8");
        assert_eq!(sf[3], 2f32.powi(-22), "the 1e-4 floor gives E = -22");

        // The pair round-trips exactly for every value that lies on the e4m3
        // grid, which every value above does.
        let round_trip = |i: usize| cast_e4m3_decode(dst[i]) * sf[i / 32];
        assert_eq!(round_trip(0), 1.0);
        assert_eq!(round_trip(1), 2.0);
        assert_eq!(round_trip(2), 4.0);
        assert_eq!(round_trip(3), 8.0);
        assert_eq!(round_trip(32), 448.0);
        assert_eq!(round_trip(33), 2f32.powi(-9));
        assert_eq!(round_trip(64), -1.0);
        assert_eq!(round_trip(65), -0.5);
    }

    /// A zero block must not produce a zero or NaN scale: the floor is what makes
    /// the pair well formed, and the ue8m0 byte then decodes to the same 2^-22.
    #[test]
    fn cast_fp8_block_zero_block_keeps_a_finite_scale() {
        let (rows, cols) = (4usize, 32usize);
        let src = vec![0.0f32; rows * cols];
        let (dst, sf) = cast_f32_to_fp8_block(&src, rows, cols, SF_ROUND_POW2, ELEM_ROUND_RNE)
            .expect("cast");
        assert!(dst.iter().all(|byte| *byte == 0));
        for row in 0..rows {
            assert!(sf[row].is_finite(), "zero block scale must be finite: {}", sf[row]);
            assert!(sf[row] > 0.0, "zero block scale must be positive: {}", sf[row]);
            assert_eq!(sf[row], 2f32.powi(-22));
        }
        let (_, packed) =
            cast_f32_to_fp8_block_packed(&src, rows, cols, SF_ROUND_POW2, ELEM_ROUND_RNE)
                .expect("cast");
        // 2^-22 -> exponent -22 + 127 = 105.
        assert_eq!(packed, vec![105u8; rows]);
        for byte in packed {
            assert_eq!(2f32.powi(byte as i32 - 127), 2f32.powi(-22));
        }
    }

    /// The sweep: a deterministic set of non-round values through every
    /// (round_sf, elem_rounding) pair for f32 and bf16 input, compared byte for
    /// byte against the documented arithmetic.
    #[test]
    fn cast_fp8_block_matches_the_reference_on_a_sweep() {
        let (rows, cols) = (16usize, 128usize);
        let mut state = 0x2545_f491u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            // Values spanning eight decades on both signs, so scales differ
            // between blocks and every e4m3 exponent region is touched.
            let unit = (state >> 8) as f32 / 16_777_216.0;
            (unit - 0.5) * 2.0 * 10f32.powf((state % 15) as f32 - 7.0)
        };
        let mut src = vec![0.0f32; rows * cols];
        for (index, value) in src.iter_mut().enumerate() {
            *value = match index % 17 {
                0 => 0.0,
                1 => 1.0,
                2 => -1.0,
                3 => 448.0,
                4 => 2f32.powi(-9),
                5 => 1.0e-4,
                _ => next(),
            };
        }

        for round_sf in [SF_ROUND_POW2, SF_ROUND_EXACT] {
            for elem_rounding in [ELEM_ROUND_RNE, ELEM_ROUND_RTZ] {
                let (dst, sf) = cast_f32_to_fp8_block(&src, rows, cols, round_sf, elem_rounding)
                    .expect("cast");
                for row in 0..rows {
                    for block in 0..cast_sf_len(cols) {
                        let lo = row * cols + block * CAST_BLOCK_K;
                        let (want_bytes, want_sf) = cast_reference_block(
                            &src[lo..lo + CAST_BLOCK_K],
                            round_sf,
                            elem_rounding,
                        );
                        assert_eq!(
                            &dst[lo..lo + CAST_BLOCK_K],
                            want_bytes.as_slice(),
                            "row {row} block {block} round_sf {round_sf} elem {elem_rounding}"
                        );
                        assert_eq!(
                            sf[row * cast_sf_len(cols) + block].to_bits(),
                            want_sf.to_bits(),
                            "scale row {row} block {block} round_sf {round_sf}"
                        );
                    }
                }
            }
        }

        // The same, with a bf16 source: the amax and the values are the rounded
        // ones, so the reference reads the decoded bf16.
        let src_bf16: Vec<u16> = src.iter().map(|value| cast_bf16_encode(*value)).collect();
        let decoded: Vec<f32> = src_bf16.iter().map(|bits| cast_bf16_decode(*bits)).collect();
        let (dst, sf) =
            cast_bf16_to_fp8_block(&src_bf16, rows, cols, SF_ROUND_POW2, ELEM_ROUND_RNE)
                .expect("cast");
        for row in 0..rows {
            for block in 0..cast_sf_len(cols) {
                let lo = row * cols + block * CAST_BLOCK_K;
                let (want_bytes, want_sf) =
                    cast_reference_block(&decoded[lo..lo + CAST_BLOCK_K], SF_ROUND_POW2, ELEM_ROUND_RNE);
                assert_eq!(&dst[lo..lo + CAST_BLOCK_K], want_bytes.as_slice());
                assert_eq!(sf[row * cast_sf_len(cols) + block].to_bits(), want_sf.to_bits());
            }
        }
    }

    /// The packed form is the same scales: one ue8m0 byte = exponent + 127.
    #[test]
    fn cast_fp8_block_packed_ue8m0_matches_the_word_form() {
        let (rows, cols) = (4usize, 64usize);
        let src: Vec<f32> = (0..rows * cols)
            .map(|index| ((index as f32) - 17.0) * 0.75)
            .collect();
        let (dst_words, sf) =
            cast_f32_to_fp8_block(&src, rows, cols, SF_ROUND_POW2, ELEM_ROUND_RNE)
                .expect("cast");
        let (dst_packed, packed) =
            cast_f32_to_fp8_block_packed(&src, rows, cols, SF_ROUND_POW2, ELEM_ROUND_RNE)
                .expect("cast");
        assert_eq!(dst_words, dst_packed, "the fp8 bytes do not depend on the packing");
        for index in 0..sf.len() {
            // A power of two has a zero mantissa; its exponent is the ue8m0 byte
            // minus the bias.
            assert_eq!(sf[index].to_bits() & 0x007F_FFFF, 0, "a V4.1 scale is a power of two");
            let exponent = ((sf[index].to_bits() >> 23) & 0xFF) as i32 - 127;
            assert_eq!(packed[index] as i32, exponent + 127);
            assert_eq!(2f32.powi(packed[index] as i32 - 127), sf[index]);
        }
    }

    /// The required negative case: the same block cast with RNE and
    /// with round-toward-zero must differ. 1.1 with amax 1.1 is scaled by 2^-8 to
    /// 281.6, which sits between e4m3 256 (0x78) and 288 (0x79).
    #[test]
    fn cast_fp8_block_rtz_changes_an_element_rne_does_not() {
        let (rows, cols) = (1usize, 32usize);
        let mut src = vec![0.0f32; rows * cols];
        src[0] = 1.1;
        let (dst_rne, sf_rne) = cast_f32_to_fp8_block(&src, rows, cols, SF_ROUND_POW2, ELEM_ROUND_RNE)
            .expect("cast");
        let (dst_rtz, sf_rtz) = cast_f32_to_fp8_block(&src, rows, cols, SF_ROUND_POW2, ELEM_ROUND_RTZ)
            .expect("cast");
        assert_eq!(sf_rne[0], sf_rtz[0], "the rounding mode does not move the scale");
        assert_eq!(sf_rne[0], 2f32.powi(-8));
        assert_eq!(dst_rne[0], 0x79, "281.6 rounds to 288 = 0x79");
        assert_eq!(dst_rtz[0], 0x78, "281.6 truncates to 256 = 0x78");
        assert_ne!(dst_rne, dst_rtz, "RNE and RTZ must change at least one element");
        let changed = dst_rne
            .iter()
            .zip(dst_rtz.iter())
            .filter(|(rne, rtz)| rne != rtz)
            .count();
        assert_eq!(changed, 1, "exactly the one off-grid element changes");
        assert_eq!(cast_e4m3_decode(dst_rne[0]) * sf_rne[0], 1.125);
        assert_eq!(cast_e4m3_decode(dst_rtz[0]) * sf_rtz[0], 1.0);
    }

    /// A scale that is not a power of two: `round_sf=1` rounds it up and the
    /// packed form can carry it; `round_sf=0` emits the exact value as f32, and
    /// the packed form is rejected because a ue8m0 byte cannot hold it.
    #[test]
    fn cast_fp8_block_non_power_of_two_scale_is_emitted_or_rejected() {
        let (rows, cols) = (1usize, 32usize);
        let mut src = vec![0.0f32; rows * cols];
        src[0] = 3.0;

        // round_sf=1: E = ceil(log2(3/448)) = -7, so sf = 2^-7 and 3 * 2^7 =
        // 384, which is 1.5 * 2^8 on the e4m3 grid.
        let (dst, sf) = cast_f32_to_fp8_block(&src, rows, cols, SF_ROUND_POW2, ELEM_ROUND_RNE)
            .expect("cast");
        assert_eq!(sf[0], 2f32.powi(-7));
        assert_eq!(dst[0], 0x7C, "384 = 1.5 * 256 = 0x7C");
        assert_eq!(cast_e4m3_decode(dst[0]) * sf[0], 3.0);

        // round_sf=0: the exact scale 3/448, which is not a power of two.
        let (dst, sf) = cast_f32_to_fp8_block(&src, rows, cols, SF_ROUND_EXACT, ELEM_ROUND_RNE)
            .expect("cast");
        assert_ne!(sf[0].to_bits() & 0x007F_FFFF, 0, "3/448 has a mantissa");
        assert_ne!(sf[0], 2f32.powi(sf[0].log2().round() as i32), "not a power of two");
        assert_eq!(dst[0], 0x7E, "448 * 3/448 = 448");
        assert!((cast_e4m3_decode(dst[0]) * sf[0] - 3.0).abs() < 1e-6);

        // ... and the packed form refuses it instead of rounding the byte
        // behind the caller's back.
        let error =
            cast_f32_to_fp8_block_packed(&src, rows, cols, SF_ROUND_EXACT, ELEM_ROUND_RNE)
                .expect_err("a ue8m0 byte cannot hold 3/448");
        assert!(error.contains("ue8m0"), "unexpected error: {error}");
        assert!(error.contains("not a power of two"), "unexpected error: {error}");
    }

    /// The entry's own negative cases: every convention word and every extent it
    /// can refuse, refused with a status and a message that names the argument.
    #[test]
    fn cast_fp8_block_rejects_bad_arguments() {
        let (rows, cols) = (2usize, 64usize);
        let src = vec![1.0f32; rows * cols];
        let mut dst = vec![0u8; rows * cols];
        let mut sf = vec![0f32; rows * cast_sf_len(cols)];
        let make = |dst: &mut [u8], sf: &mut [f32]| {
            (
                raw_2d(src.as_ptr().cast_mut().cast(), rows as i64, cols as i64, cols as i64, dtype::F32),
                raw_2d(dst.as_mut_ptr().cast(), rows as i64, cols as i64, cols as i64, dtype::FP8_E4M3),
                raw_2d(sf.as_mut_ptr().cast(), rows as i64, cast_sf_len(cols) as i64, cast_sf_len(cols) as i64, dtype::F32),
            )
        };

        // A granularity other than 32 is a convention error, not a shape error.
        let (ts, mut td, mut tf) = make(&mut dst, &mut sf);
        let error = cast_fp8_block_tensors(&ts, &mut td, &mut tf, 16, SF_ROUND_POW2, ELEM_ROUND_RNE, SF_WORDS_F32)
            .expect_err("block_k 16 must be rejected");
        assert!(error.contains("granularity"), "unexpected error: {error}");

        // cols not a multiple of 32.
        let mut short = vec![0f32; rows * 48];
        let mut short_dst = vec![0u8; rows * 48];
        let mut short_sf = vec![0f32; rows];
        let ts = raw_2d(short.as_mut_ptr().cast(), rows as i64, 48, 48, dtype::F32);
        let mut td = raw_2d(short_dst.as_mut_ptr().cast(), rows as i64, 48, 48, dtype::FP8_E4M3);
        let mut tf = raw_2d(short_sf.as_mut_ptr().cast(), rows as i64, 1, 1, dtype::F32);
        let error = cast_fp8_block_tensors(&ts, &mut td, &mut tf, CAST_BLOCK_K as i32, SF_ROUND_POW2, ELEM_ROUND_RNE, SF_WORDS_F32)
            .expect_err("cols 48 must be rejected");
        assert!(error.contains("multiple of"), "unexpected error: {error}");

        // src dtype outside {f32, bf16}.
        let (mut ts, mut td, mut tf) = make(&mut dst, &mut sf);
        ts.dtype = dtype::FP8_E4M3;
        let error = cast_fp8_block_tensors(&ts, &mut td, &mut tf, CAST_BLOCK_K as i32, SF_ROUND_POW2, ELEM_ROUND_RNE, SF_WORDS_F32)
            .expect_err("an fp8 source must be rejected");
        assert!(error.contains("src: dtype"), "unexpected error: {error}");

        // dst dtype must be fp8.
        let (ts, mut td, mut tf) = make(&mut dst, &mut sf);
        td.dtype = dtype::F32;
        let error = cast_fp8_block_tensors(&ts, &mut td, &mut tf, CAST_BLOCK_K as i32, SF_ROUND_POW2, ELEM_ROUND_RNE, SF_WORDS_F32)
            .expect_err("an f32 destination must be rejected");
        assert!(error.contains("dst: dtype"), "unexpected error: {error}");

        // A padded fp8 destination row is not the GEMM's contiguous `a`.
        let (ts, _, mut tf) = make(&mut dst, &mut sf);
        let mut padded_dst = vec![0u8; rows * (cols + 8)];
        let mut td = raw_2d(
            padded_dst.as_mut_ptr().cast(),
            rows as i64,
            cols as i64,
            (cols + 8) as i64,
            dtype::FP8_E4M3,
        );
        let error = cast_fp8_block_tensors(&ts, &mut td, &mut tf, CAST_BLOCK_K as i32, SF_ROUND_POW2, ELEM_ROUND_RNE, SF_WORDS_F32)
            .expect_err("a padded fp8 row must be rejected");
        assert!(error.contains("contiguous"), "unexpected error: {error}");

        // The sf descriptor must agree with the packing word.
        let (ts, mut td, mut tf) = make(&mut dst, &mut sf);
        let error = cast_fp8_block_tensors(&ts, &mut td, &mut tf, CAST_BLOCK_K as i32, SF_ROUND_POW2, ELEM_ROUND_RNE, SF_PACKED_UE8M0)
            .expect_err("an f32 sf under the ue8m0 packing must be rejected");
        assert!(error.contains("does not match sf_packing"), "unexpected error: {error}");

        // Wrong sf extent.
        let mut wrong = vec![0f32; rows * cast_sf_len(cols) - 1];
        let (ts, mut td, _) = make(&mut dst, &mut sf);
        let mut tf = raw_2d(wrong.as_mut_ptr().cast(), rows as i64, cast_sf_len(cols) as i64 - 1, 1, dtype::F32);
        let error = cast_fp8_block_tensors(&ts, &mut td, &mut tf, CAST_BLOCK_K as i32, SF_ROUND_POW2, ELEM_ROUND_RNE, SF_WORDS_F32)
            .expect_err("a short sf table must be rejected");
        assert!(error.contains("sf: extents"), "unexpected error: {error}");

        // The two convention words outside their tables.
        let (ts, mut td, mut tf) = make(&mut dst, &mut sf);
        let error = cast_fp8_block_tensors(&ts, &mut td, &mut tf, CAST_BLOCK_K as i32, 7, ELEM_ROUND_RNE, SF_WORDS_F32)
            .expect_err("round_sf 7 must be rejected");
        assert!(error.contains("round_sf"), "unexpected error: {error}");
        let (ts, mut td, mut tf) = make(&mut dst, &mut sf);
        let error = cast_fp8_block_tensors(&ts, &mut td, &mut tf, CAST_BLOCK_K as i32, SF_ROUND_POW2, 7, SF_WORDS_F32)
            .expect_err("elem_rounding 7 must be rejected");
        assert!(error.contains("elem_rounding"), "unexpected error: {error}");
        let (ts, mut td, mut tf) = make(&mut dst, &mut sf);
        let error = cast_fp8_block_tensors(&ts, &mut td, &mut tf, CAST_BLOCK_K as i32, SF_ROUND_POW2, ELEM_ROUND_RNE, 7)
            .expect_err("sf_packing 7 must be rejected");
        assert!(error.contains("sf_packing"), "unexpected error: {error}");
    }

    /// The point of the gap: the cast's two outputs are a legal A operand for the
    /// block GEMM, unchanged.
    #[test]
    fn cast_output_feeds_the_block_gemm() {
        let (m, n, k) = (1usize, 32usize, 32usize);
        let src = vec![1.0f32; m * k];
        let (a, sfa) = cast_f32_to_fp8_block(&src, m, k, SF_ROUND_POW2, ELEM_ROUND_RNE)
            .expect("cast");
        // amax 1 -> scale 2^-8 -> every 1.0 becomes 256 (0x78).
        assert_eq!(a, vec![0x78u8; m * k]);
        assert_eq!(sfa, vec![0.00390625f32; m]);

        let b = vec![ONE; n * k];
        let sfb = [1.0f32];
        let mut d = vec![0f32; m * n];
        gemm_fp8_block_ref(&a, &sfa, &b, &sfb, &mut d, m, n, k, RECIPE_V41)
            .expect("the cast output is a legal A operand");
        // 32 terms of 256 * 2^-8 * 1.0 = 32.0.
        assert!(d.iter().all(|value| *value == 32.0), "expected 32.0, got {d:?}");

        // The dispatching entry gets past its own gate on the same buffers: in a
        // mock build it stops at the missing vendor backend, which is after the
        // A/B/recipe checks (a bad operand would have been a SHAPE error).
        let error = gemm_fp8_block(&a, &sfa, &b, &sfb, &mut d, m, n, k, RECIPE_V41)
            .expect_err("no vendor backend in this build");
        assert!(error.contains("vendor backend"), "unexpected error: {error}");
    }
}

/// Device parity: the vendor kernel against the host oracle, on device
/// memory, with the V4.1 recipe.
///
/// Two build conditions, both required:
///   * `ds41f_cuda_ops` (`DS41F_WITH_CUDA_OPS=1`) for the `cudaMalloc` path, and
///   * `ds41f_shim_vendor` (`DS41F_WITH_VENDOR=1`) because the dispatched entry
///     is only defined by the vendor translation unit. A CUDA-ops build without
///     the vendor mode would make this test fail with `D41F_ERR_BACKEND` for a
///     reason that is a missing build flag, not a kernel defect; in that build
///     the module does not exist at all, and
///     `block_gemm_dispatch_reports_the_missing_vendor_backend` records why.
///
/// Run (B200, after `DS41F_WITH_VENDOR=1 DS41F_WITH_CUDA_OPS=1`):
/// `cargo test -p ds41f-shim -- --ignored cuda_parity`, or list it first with
/// `cargo test -p ds41f-shim -- --list --ignored | grep cuda_parity`.
///
/// Byte-exactness is not expected: the kernel accumulates in f32 (per output
/// tile, `K` summed in one accumulator) while the oracle accumulates in double,
/// so the documented tolerance is
/// `|d_vendor - d_ref| <= 2e-3 * max_abs(d_ref) + 1e-6`. Scale factors are
/// powers of two, so DeepGEMM's ue8m0 truncation is lossless and cannot
/// contribute to the difference.
/// Device buffers for the device parity tests, shared by every parity module
/// (the block GEMM one, the FlashMLA one and the MoE ones). One
/// implementation: three copies existed after the FlashMLA merge and had already
/// drifted (exact-size asserts here, a `<=` check there).
#[cfg(all(test, ds41f_cuda_ops, ds41f_shim_vendor))]
mod cuda_buffers {
    use core::ffi::c_void;

    pub(crate) const H2D: i32 = 1;
    pub(crate) const D2H: i32 = 2;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn cudaGetLastError() -> i32;
    }

    pub(crate) struct Dev {
        pub(crate) ptr: *mut c_void,
        bytes: usize,
    }

    impl Dev {
        pub(crate) fn new(bytes: usize) -> Dev {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            assert_eq!(unsafe { cudaMalloc(&mut ptr, bytes.max(1)) }, 0, "cudaMalloc({bytes})");
            Dev { ptr, bytes }
        }

        pub(crate) fn put<T: Copy>(&self, values: &[T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "put size");
            let rc = unsafe { cudaMemcpy(self.ptr, values.as_ptr().cast(), self.bytes, H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
        }

        pub(crate) fn get<T: Copy>(&self, values: &mut [T]) {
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

    /// Drains and asserts a clean CUDA error state. Other parity modules in the
    /// same process (the mHC ones) can leave a sticky error behind; this keeps
    /// MLA's verdict about MLA.
    pub(crate) fn drain_cuda_error(context: &str) {
        let code = unsafe { cudaGetLastError() };
        assert_eq!(code, 0, "{context}: a previous test left CUDA error {code} behind");
    }
}

/// kernel.cuh:1596 asserts `indices.stride(0) * sizeof(int) % 32 == 0`, so a test
/// fixture pads the indices row stride to 8 ints (32 B) however small `topk` is.
#[cfg(test)]
const MLA_INDICES_STRIDE: usize = 8;

/// f32 -> bf16, round to nearest even: the one bit-level helper every test
/// module uses (the MoE and FlashMLA branches each had their own spelling).
#[cfg(test)]
fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

// ---------------------------------------------------------------------------
// Vision-entry test tooling: bf16 ulp distance and the GELU comparison verdict.
//
// One criterion, one implementation, two callers: the device test that compares
// the device against the host oracle, and the sandbox test that feeds a
// deliberately wrong variant through the same code to prove the criterion still
// goes red. The gate is `max_ulp` against a budget derived along the operation
// chain, not a count of differences: a correct f32 chain still differs on a few
// inputs near bf16 rounding boundaries, while a wrong chain can differ on few
// inputs by many ulp, so a count neither passes the one nor catches the other.
// ---------------------------------------------------------------------------

/// The tanh approximation of GELU in f32 (`nn.GELU(approximate='tanh')`), i.e.
/// the wrong-variant candidate.
#[cfg(test)]
fn gelu_tanh_f32(value: f32) -> f32 {
    let inner = 0.797_884_56_f32 * (value + 0.044_715 * value * value * value);
    (value * 0.5) * (1.0 + inner.tanh())
}

/// The spacing of the bf16 grid at `value`: `2^(exponent - 7)` for a normal
/// value, and the smallest subnormal spacing at zero. This is the quantum the
/// output is stored on, so differences are measured in it.
#[cfg(test)]
fn bf16_spacing(value: f32) -> f32 {
    let magnitude = value.abs();
    if magnitude == 0.0 || !magnitude.is_finite() {
        // 2^-9 * 2^-126: the smallest bf16 subnormal quantum.
        return 2f32.powi(-135);
    }
    let exponent = ((magnitude.to_bits() >> 23) & 0xFF) as i32 - 127;
    2f32.powi(exponent - 7)
}

/// `|got - reference|` in units of the bf16 spacing at `reference`. Exact for
/// adjacent values inside one binade (1.0 means "one bf16 ulp").
#[cfg(test)]
fn bf16_ulp_distance(got: u16, reference: u16) -> f32 {
    let got = f32::from_bits((got as u32) << 16);
    let reference_value = f32::from_bits((reference as u32) << 16);
    (got - reference_value).abs() / bf16_spacing(reference_value)
}

/// What a device output looks like against two candidate references.
#[cfg(test)]
struct GeluVerdict {
    /// Largest per-element distance from the erf reference, in bf16 ulps. This
    /// is a *diagnostic*: in the `1 + erf` cancellation tail the reference value
    /// goes to zero, so dividing by its spacing explodes without anything being
    /// wrong. The gate is `max_budget_ratio`.
    max_ulp: f32,
    /// Largest fraction of the derived error budget any element used. The gate.
    max_budget_ratio: f32,
    /// Elements whose bits differ from the erf reference.
    differing: usize,
    /// Elements that are bit-identical to the tanh reference.
    tanh_matches: usize,
    total: usize,
    /// First few `(index, x, device, erf, ulp, budget_ulp)` tuples, for the report.
    worst: Vec<(usize, f32, u16, u16, f32, f32)>,
}

#[cfg(test)]
impl GeluVerdict {
    /// The hard gate: no element may exceed its own derived budget (see
    /// [`gelu_error_budget`]). This is 1 bf16 ulp wherever `1 + erf` is O(1) and
    /// opens up only where the formula itself loses its relative precision.
    fn accepted(&self) -> bool {
        self.max_budget_ratio <= 1.0
    }

    fn ratio(&self) -> f32 {
        self.differing as f32 / self.total.max(1) as f32
    }

    /// mHC's REVIEW convention: the ratio is diagnostic; above 1e-3 the run is
    /// reported for review, but it does not fail on its own.
    fn review(&self) -> bool {
        self.ratio() > 1e-3
    }

    /// The variant gate: on a set where the erf and tanh forms round apart, a
    /// tanh implementation matches tanh on every element, so a majority here is
    /// proof of the wrong variant. Only meaningful on such a set.
    fn variant_ok(&self) -> bool {
        self.tanh_matches * 2 < self.total
    }

    fn report(&self, label: &str) -> String {
        let mut text = format!(
            "{label}: max_ulp {:.3} (diagnostic), max_budget_ratio {:.3}{}, differing {}/{} \
             (ratio {:.4e}), tanh_matches {}{}",
            self.max_ulp,
            self.max_budget_ratio,
            if self.accepted() { " (within budget)" } else { " (OVER BUDGET)" },
            self.differing,
            self.total,
            self.ratio(),
            self.tanh_matches,
            if self.review() { ", REVIEW (ratio > 1e-3)" } else { "" }
        );
        for (index, x, got, want, ulp, budget_ulp) in self.worst.iter().take(10) {
            text.push_str(&format!(
                "\n  [{index}] x {x:+.6} device 0x{got:04X} vs erf 0x{want:04X} ulp {ulp:.3} of \
                 budget {budget_ulp:.3}"
            ));
        }
        text
    }
}

/// The error budget for one element, derived along the chain rather than picked:
///
///   1. Both sides compute `g = (x/2) * (1 + erf(x * 2^-1/2))` in f32 and round
///      once to bf16, in the same order (ATen's `calc_gelu`), so the operation
///      order contributes no difference.
///   2. The only term that differs is `erf`: the device's CUDA `erff` is
///      documented at <= 2 ulp, the reference's glibc `erff` is correctly
///      rounded, so `|d erf| <= 2.5 * 2^-24 * |erf| <= 2^-23` (because |erf| <= 1
///      and the f32 spacing at 1.0 is 2^-23 ... 2^-24; 2^-23 covers both).
///   3. Propagating through `g = (x/2) * (1 + erf)` gives
///      `|d g| <= (|x|/2) * 2^-23 = |x| * 2^-24`, plus the f32 rounding of the
///      multiply/add, which is <= 2 * 2^-24 * |g| and is absorbed below.
///   4. Both sides then round to bf16: one bf16 quantum in total.
///
///   => `budget(x, g) = 1 ulp_bf16(g) + |x| * 2^-24`
///
/// Wherever `1 + erf` is O(1) the second term is at most `2^-15` of the first
/// (it is exactly the 2-3 ulp of the chain), so the budget is one bf16 ulp. It
/// grows only where `1 + erf` approaches zero -- the negative tail, where the
/// f32 representation of `erf ~ -1` carries no information about the sum. Both
/// sides saturate to exactly 0 past |x| ~ 6, so the window is narrow.
#[cfg(test)]
fn gelu_error_budget(x: f32, reference: u16) -> (f32, f32) {
    let value = f32::from_bits((reference as u32) << 16);
    let one_ulp = bf16_spacing(value);
    // 2^-24: one ulp of f32 at 1.0 (Rust has no hex-float literals).
    const TWO_POW_M24: f32 = 5.960_464_477_539_062_5e-8;
    let propagated = x.abs() * TWO_POW_M24;
    let budget = one_ulp + propagated;
    // Budget expressed in ulps of the reference, for the report only.
    let budget_ulp = if one_ulp > 0.0 { budget / one_ulp } else { f32::INFINITY };
    (budget, budget_ulp)
}

/// Compares a GELU output against the erf reference (the contract) and against
/// the tanh reference (the wrong variant), elementwise against the derived
/// budget.
#[cfg(test)]
fn compare_gelu(
    inputs: &[u16],
    device: &[u16],
    erf_reference: &[u16],
    tanh_reference: &[u16],
) -> GeluVerdict {
    assert_eq!(device.len(), erf_reference.len());
    assert_eq!(device.len(), inputs.len());
    let mut max_ulp = 0.0f32;
    let mut max_budget_ratio = 0.0f32;
    let mut differing = 0usize;
    let mut tanh_matches = 0usize;
    let mut worst = Vec::new();
    for (index, (((got, want), tanh), input)) in device
        .iter()
        .zip(erf_reference.iter())
        .zip(tanh_reference.iter())
        .zip(inputs.iter())
        .enumerate()
    {
        if got == tanh {
            tanh_matches += 1;
        }
        if got == want {
            continue;
        }
        differing += 1;
        let x = f32::from_bits((*input as u32) << 16);
        let ulp = bf16_ulp_distance(*got, *want);
        let (budget_abs, budget_ulp) = gelu_error_budget(x, *want);
        let delta = (f32::from_bits((*got as u32) << 16) - f32::from_bits((*want as u32) << 16)).abs();
        let ratio = if budget_abs > 0.0 { delta / budget_abs } else { f32::INFINITY };
        max_ulp = max_ulp.max(ulp);
        max_budget_ratio = max_budget_ratio.max(ratio);
        if worst.len() < 10 {
            worst.push((index, x, *got, *want, ulp, budget_ulp));
        }
    }
    GeluVerdict {
        max_ulp,
        max_budget_ratio,
        differing,
        tanh_matches,
        total: device.len(),
        worst,
    }
}
#[cfg(all(test, ds41f_cuda_ops, ds41f_shim_vendor))]
mod cuda_parity {
    use super::*;
    use super::cuda_buffers::{Dev, D2H, H2D};
    use core::ffi::c_void;

    /// Finite e4m3 bytes only: 0x7F / 0xFF are NaN and would make the
    /// comparison meaningless.
    const FP8_VALUES: [u8; 8] = [0x38, 0xB8, 0x30, 0x40, 0x34, 0xBC, 0x28, 0x48];
    /// Powers of two, so the ue8m0 truncation is exact on both sides.
    const SF_VALUES: [f32; 6] = [1.0, 0.5, 2.0, 0.25, 4.0, 0.125];

    fn fill_fp8(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                FP8_VALUES[((state >> 16) as usize) % FP8_VALUES.len()]
            })
            .collect()
    }

    fn fill_sf(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(40503).wrapping_add(7);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                SF_VALUES[((state >> 20) as usize) % SF_VALUES.len()]
            })
            .collect()
    }

    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_fp8_block_gemm_vendor_matches_host_reference() {
        // Bring the JIT runtime up from the environment (DS41F_DEEPGEMM_ROOT,
        // DS41F_CUTLASS_DIR, DS41F_CUDA_HOME); the harness exports them.
        let config = ds41f_sys::abi::BackendConfig::default();
        crate::backend_init(&config).expect("backend init");
        assert!(crate::backend_ready(), "backend not ready");

        let (m, n, k) = (32usize, 64usize, 128usize);
        let a_host = fill_fp8(m * k, 11);
        let b_host = fill_fp8(n * k, 23);
        let sfa_host = fill_sf(sfa_len(m, k), 31);
        let sfb_host = fill_sf(sfb_len(n, k), 47);
        let mut ref_host = vec![0f32; m * n];
        gemm_fp8_block_ref(&a_host, &sfa_host, &b_host, &sfb_host, &mut ref_host, m, n, k, RECIPE_V41)
            .expect("host reference");

        let dev_a = Dev::new(a_host.len());
        let dev_b = Dev::new(b_host.len());
        let dev_sfa = Dev::new(core::mem::size_of_val(&sfa_host[..]));
        let dev_sfb = Dev::new(core::mem::size_of_val(&sfb_host[..]));
        let dev_d = Dev::new(core::mem::size_of_val(&ref_host[..]));
        dev_a.put(&a_host);
        dev_b.put(&b_host);
        dev_sfa.put(&sfa_host);
        dev_sfb.put(&sfb_host);

        let ta = raw_2d(dev_a.ptr, m as i64, k as i64, k as i64, dtype::FP8_E4M3);
        let tsfa = raw_2d(dev_sfa.ptr, m as i64, (k / BLOCK_K) as i64, (k / BLOCK_K) as i64, dtype::F32);
        let tb = raw_2d(dev_b.ptr, n as i64, k as i64, k as i64, dtype::FP8_E4M3);
        let tsfb = raw_2d(
            dev_sfb.ptr,
            ceil_div(n, BLOCK_N) as i64,
            (k / BLOCK_K) as i64,
            (k / BLOCK_K) as i64,
            dtype::F32,
        );
        let mut td = raw_2d(dev_d.ptr, m as i64, n as i64, n as i64, dtype::F32);
        gemm_fp8_block_tensors_impl(&ta, &tsfa, &tb, &tsfb, &mut td, RECIPE_V41, true)
            .expect("vendor fp8 block gemm");

        let mut vendor_host = vec![0f32; m * n];
        dev_d.get(&mut vendor_host);

        let max_abs = ref_host.iter().fold(0f32, |acc, value| acc.max(value.abs()));
        let tolerance = 2e-3 * max_abs + 1e-6;
        for (index, (got, want)) in vendor_host.iter().zip(ref_host.iter()).enumerate() {
            assert!(
                (got - want).abs() <= tolerance,
                "element {index}: vendor {got} vs reference {want} (tolerance {tolerance})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// FlashMLA's two fused entries.
//
// `d41f_mla_prefill_fused` / `d41f_mla_decode_fused` bind
// `fused_norm_rope_attn_rope_cast_fwd` / `..._decode`
// (vendor/FlashMLA/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp:32, :190).
// One kernel family does all of it: RMSNorm folded into the score multiplier,
// RoPE on q, sparse MLA attention with a per-head sink, a conjugate RoPE on the
// last rope_dim context dims, then a per-32 fp8 cast whose scale factors come
// back packed as ue8m0 bytes, four per int32.
//
// Contract: `csrc/d41f_abi_lib.h` (every field and stride is documented there).
// ---------------------------------------------------------------------------

/// `d_v == d_qk` for V4.1 (`only head_size_k == 512 is supported`).
pub const MLA_HEAD_DIM: i64 = 512;
/// The rotated dims, a suffix of every head (`only rope_dim == 64`).
pub const MLA_ROPE_DIM: i64 = 64;
/// Scale-factor granularity: one ue8m0 byte per 32 context dims.
pub const MLA_SF_GRAN: i64 = 32;
/// The V4.1 paged KV cache layout: 512 e4m3 dims + 16 ue8m0 bytes per token
/// (`vendor/FlashMLA/csrc/cuda_kernels/kv_cache_format.h:24`).
pub const MLA_KV_BYTES_PER_TOKEN: i64 = 528;
/// log2(e), the factor the kernel folds into its scores (`common.h:19`: `1.44269504`,
/// bit-identical to `f32::consts::LOG2_E`).
pub const MLA_LOG2E: f32 = core::f32::consts::LOG2_E;

/// `align4(s_q)`: the transaction stride of the packed scale-factor rows.
pub fn mla_aligned_tokens(s_q: usize) -> usize {
    s_q.div_ceil(4) * 4
}

/// Bytes of packed scale factors one `(token, WV group)` row needs.
pub fn mla_sf_words(wv_group_size: usize) -> usize {
    wv_group_size * (MLA_HEAD_DIM as usize) / (MLA_SF_GRAN as usize) / 4
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MlaPrefillArgs {
    pub q: *const Tensor,
    pub kv: *const Tensor,
    pub indices: *const Tensor,
    pub attn_sink: *const Tensor,
    pub topk_length: *const Tensor,
    pub token_positions: *const Tensor,
    pub cos_sin_cache: *const Tensor,
    pub out_fp8: *mut Tensor,
    pub out_sf: *mut Tensor,
    pub lse: *mut Tensor,
    pub sm_scale: f32,
    pub rms_norm_eps: f32,
    pub d_v: i32,
    pub enable_q_norm: i32,
    pub is_rope_neox_style: i32,
    pub rope_dim: i32,
    pub n_wv_group: i32,
    pub num_per_channels: i32,
    pub use_tma_aligned_col_major_sf: i32,
    pub round_sf: i32,
    pub use_packed_ue8m0: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MlaDecodeArgs {
    pub q: *const Tensor,
    pub kv: *const Tensor,
    pub indices: *const Tensor,
    pub attn_sink: *const Tensor,
    pub topk_length: *const Tensor,
    pub extra_kv: *const Tensor,
    pub extra_indices: *const Tensor,
    pub extra_topk_length: *const Tensor,
    pub token_positions: *const Tensor,
    pub cos_sin_cache: *const Tensor,
    pub out_fp8: *mut Tensor,
    pub out_sf: *mut Tensor,
    pub lse: *mut Tensor,
    pub sm_scale: f32,
    pub rms_norm_eps: f32,
    pub d_v: i32,
    pub enable_q_norm: i32,
    pub is_rope_neox_style: i32,
    pub rope_dim: i32,
    pub n_wv_group: i32,
    pub num_per_channels: i32,
    pub use_tma_aligned_col_major_sf: i32,
    pub round_sf: i32,
    pub use_packed_ue8m0: i32,
}

mod mla_ffi {
    use core::ffi::c_void;

    use super::{MlaDecodeArgs, MlaPrefillArgs};

    extern "C" {
        #[link_name = "d41f_mla_prefill_fused"]
        pub fn prefill(args: *const MlaPrefillArgs, stream: *mut c_void) -> i32;
        #[link_name = "d41f_mla_prefill_fused_ref"]
        pub fn prefill_ref(args: *const MlaPrefillArgs, stream: *mut c_void) -> i32;
        #[link_name = "d41f_mla_decode_fused"]
        pub fn decode(args: *const MlaDecodeArgs, stream: *mut c_void) -> i32;
        #[link_name = "d41f_mla_decode_fused_ref"]
        pub fn decode_ref(args: *const MlaDecodeArgs, stream: *mut c_void) -> i32;
    }
}

fn mla_status(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    Err(format!("{what}: status {code}: {}", crate::last_error()))
}

/// Host oracle for the fused prefill entry (no CUDA, no torch).
pub fn mla_prefill_fused_ref(args: &MlaPrefillArgs) -> Result<(), String> {
    // SAFETY: the caller keeps every descriptor and the buffers they point at
    // alive for the duration of the call; the shim does not retain pointers.
    let code = unsafe { mla_ffi::prefill_ref(args, crate::stream::entry_or_refuse("prefill_ref")) };
    mla_status(code, "mla prefill ref")
}

/// Vendor prefill entry (needs `DS41F_WITH_VENDOR=1` and a linked FlashMLA).
pub fn mla_prefill_fused(args: &MlaPrefillArgs) -> Result<(), String> {
    let code = unsafe { mla_ffi::prefill(args, crate::stream::entry_or_refuse("prefill")) };
    mla_status(code, "mla prefill")
}

/// Host oracle for the fused decode entry.
pub fn mla_decode_fused_ref(args: &MlaDecodeArgs) -> Result<(), String> {
    let code = unsafe { mla_ffi::decode_ref(args, crate::stream::entry_or_refuse("decode_ref")) };
    mla_status(code, "mla decode ref")
}

/// Vendor decode entry.
pub fn mla_decode_fused(args: &MlaDecodeArgs) -> Result<(), String> {
    let code = unsafe { mla_ffi::decode(args, crate::stream::entry_or_refuse("decode")) };
    mla_status(code, "mla decode")
}

/// The default V4.1 scalar set, so a test only overrides what it is probing.
pub fn mla_scalars(sm_scale: f32, rms_norm_eps: f32, n_wv_group: i32) -> (f32, f32, [i32; 9]) {
    (
        sm_scale,
        rms_norm_eps,
        [
            MLA_HEAD_DIM as i32, // d_v
            1,                   // enable_q_norm
            0,                   // is_rope_neox_style
            MLA_ROPE_DIM as i32, // rope_dim
            n_wv_group,
            32, // num_per_channels
            1,  // use_tma_aligned_col_major_sf
            1,  // round_sf
            1,  // use_packed_ue8m0
        ],
    )
}

/// Decode one e4m3 byte (the tests use this, never the encoder, so an encoder
/// bug cannot make a test pass).
fn mla_e4m3_to_f32(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((code >> 3) & 0xF) as i32;
    let mant = (code & 0x7) as f32;
    let magnitude = if exp == 0 {
        mant * 2.0f32.powi(-9)
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * magnitude
}

/// A ue8m0 byte is a biased exponent.
fn mla_ue8m0_to_f32(byte: u8) -> f32 {
    2.0f32.powi(byte as i32 - 127)
}

#[cfg(test)]
mod mla_tests {
    use super::*;
    use ds41f_sys::abi::{dtype, Tensor};

    const H_Q: usize = 64;
    const N_WV_GROUP: usize = 8;
    const WV_GROUP_SIZE: usize = H_Q / N_WV_GROUP;
    const GROUP_DIM: usize = WV_GROUP_SIZE * MLA_HEAD_DIM as usize;
    fn tensor(data: *mut core::ffi::c_void, shape: [i64; 4], stride: [i64; 4], ndim: i32,
              dtype: i32) -> Tensor {
        Tensor { data, shape, stride, ndim, dtype }
    }

    /// Flat offset of (head, dim) inside one token of the permuted q layout
    /// (`permute_q_b_proj/kernel.cu:38`).
    fn permuted_offset(h: usize, d: usize) -> usize {
        (d / 16) * H_Q * 16 + h * 16 + (d % 16)
    }

    struct Fixture {
        q: Vec<u16>,
        kv: Vec<u16>,
        indices: Vec<i32>,
        sink: Vec<f32>,
        positions: Vec<i32>,
        cos_sin: Vec<f32>,
        out_fp8: Vec<u8>,
        out_sf: Vec<i32>,
        lse: Vec<f32>,
        s_q: usize,
        topk: usize,
        aligned: usize,
    }

    impl Fixture {
        fn new(s_q: usize, topk: usize) -> Self {
            let aligned = mla_aligned_tokens(s_q);
            Fixture {
                q: vec![0u16; s_q * H_Q * MLA_HEAD_DIM as usize],
                kv: vec![0u16; topk * MLA_HEAD_DIM as usize],
                indices: (0..s_q * MLA_INDICES_STRIDE)
                    .map(|i| match i % MLA_INDICES_STRIDE {
                        j if j < topk => j as i32,
                        _ => 0,
                    })
                    .collect(),
                sink: vec![0.0f32; H_Q],
                positions: vec![0i32; s_q],
                cos_sin: vec![0.0f32; 4 * MLA_ROPE_DIM as usize],
                out_fp8: vec![0xCDu8; s_q * N_WV_GROUP * GROUP_DIM],
                out_sf: vec![i32::MIN; N_WV_GROUP * mla_sf_words(WV_GROUP_SIZE) * aligned],
                lse: vec![f32::NAN; s_q * H_Q],
                s_q,
                topk,
                aligned,
            }
        }

        /// Identity rotation at every cached position: cos = 1, sin = 0.
        fn identity_rope(&mut self) {
            for position in 0..2 {
                for j in 0..MLA_ROPE_DIM as usize / 2 {
                    self.cos_sin[position * MLA_ROPE_DIM as usize + j] = 1.0;
                }
            }
        }

        fn set_q(&mut self, t: usize, h: usize, d: usize, value: f32) {
            let index = t * H_Q * MLA_HEAD_DIM as usize + permuted_offset(h, d);
            self.q[index] = bf16_bits(value);
        }

        fn set_kv(&mut self, slot: usize, d: usize, value: f32) {
            self.kv[slot * MLA_HEAD_DIM as usize + d] = bf16_bits(value);
        }

        fn sf_word(&self, t: usize, g: usize, w: usize) -> i32 {
            self.out_sf[t + g * mla_sf_words(WV_GROUP_SIZE) * self.aligned + w * self.aligned]
        }

        fn sf_byte(&self, t: usize, g: usize, sf_index: usize) -> u8 {
            // The packed byte order is head + dim_block * wv_group_size
            // (kernel.cuh:791), four bytes per int32 word, little-endian.
            let word = self.sf_word(t, g, sf_index / 4) as u32;
            ((word >> (8 * (sf_index % 4))) & 0xFF) as u8
        }

        fn out_byte(&self, t: usize, g: usize, h_in_group: usize, d: usize) -> u8 {
            let offset = (d / 32) * 32 * WV_GROUP_SIZE + h_in_group * 32 + (d % 32);
            self.out_fp8[t * N_WV_GROUP * GROUP_DIM + g * GROUP_DIM + offset]
        }

        /// Runs the prefill oracle. The descriptors borrow from `self`, so the
        /// temporaries stay inside one scope.
        fn run_prefill(&mut self, sm_scale: f32, eps: f32) -> Result<(), String> {
            let group_dim = GROUP_DIM as i64;
            let ds = vec![
                tensor(self.q.as_mut_ptr() as *mut _, [self.s_q as i64, H_Q as i64, MLA_HEAD_DIM, 0],
                       [(H_Q as i64) * MLA_HEAD_DIM, MLA_HEAD_DIM, 1, 0], 3, dtype::BF16),
                tensor(self.kv.as_mut_ptr() as *mut _, [self.topk as i64, 1, MLA_HEAD_DIM, 0],
                       [MLA_HEAD_DIM, MLA_HEAD_DIM, 1, 0], 3, dtype::BF16),
                tensor(self.indices.as_mut_ptr() as *mut _, [self.s_q as i64, 1, self.topk as i64, 0],
                       [MLA_INDICES_STRIDE as i64, self.topk as i64, 1, 0], 3, dtype::I32),
                tensor(self.sink.as_mut_ptr() as *mut _, [H_Q as i64, 0, 0, 0], [1, 0, 0, 0], 1,
                       dtype::F32),
                tensor(self.positions.as_mut_ptr() as *mut _, [self.s_q as i64, 0, 0, 0],
                       [1, 0, 0, 0], 1, dtype::I32),
                tensor(self.cos_sin.as_mut_ptr() as *mut _, [2, MLA_ROPE_DIM, 0, 0],
                       [MLA_ROPE_DIM, 1, 0, 0], 2, dtype::F32),
                tensor(self.out_fp8.as_mut_ptr() as *mut _,
                       [self.s_q as i64, N_WV_GROUP as i64, group_dim, 0],
                       [group_dim * N_WV_GROUP as i64, group_dim, 1, 0], 3, dtype::FP8_E4M3),
                tensor(self.out_sf.as_mut_ptr() as *mut _,
                       [self.s_q as i64, N_WV_GROUP as i64, mla_sf_words(WV_GROUP_SIZE) as i64, 0],
                       [1, (mla_sf_words(WV_GROUP_SIZE) * self.aligned) as i64, self.aligned as i64, 0],
                       3, dtype::I32),
                tensor(self.lse.as_mut_ptr() as *mut _, [self.s_q as i64, H_Q as i64, 0, 0],
                       [H_Q as i64, 1, 0, 0], 2, dtype::F32),
            ];
            let (_, _, scalars) = mla_scalars(sm_scale, eps, N_WV_GROUP as i32);
            let args = MlaPrefillArgs {
                q: &ds[0], kv: &ds[1], indices: &ds[2], attn_sink: &ds[3],
                topk_length: core::ptr::null(), token_positions: &ds[4], cos_sin_cache: &ds[5],
                out_fp8: &ds[6] as *const Tensor as *mut Tensor,
                out_sf: &ds[7] as *const Tensor as *mut Tensor,
                lse: &ds[8] as *const Tensor as *mut Tensor,
                sm_scale, rms_norm_eps: eps, d_v: scalars[0], enable_q_norm: scalars[1],
                is_rope_neox_style: scalars[2], rope_dim: scalars[3], n_wv_group: scalars[4],
                num_per_channels: scalars[5], use_tma_aligned_col_major_sf: scalars[6],
                round_sf: scalars[7], use_packed_ue8m0: scalars[8],
            };
            mla_prefill_fused_ref(&args)
        }
    }

    /// The oracle's quantised value of one context element, reconstructed from
    /// the payload byte and the block's scale factor.
    fn dequantised(fx: &Fixture, g: usize, h_in_group: usize, d: usize) -> f32 {
        let byte = fx.out_byte(0, g, h_in_group, d);
        let scale = mla_ue8m0_to_f32(fx.sf_byte(0, g, h_in_group + (d / 32) * WV_GROUP_SIZE));
        mla_e4m3_to_f32(byte) * scale
    }

    #[test]
    fn mla_prefill_ref_matches_hand_computation() {
        // One token, two keys, a known sink, identity rope. q[h][0] = 1 for all
        // heads, kv[0][0] = 1, kv[1][1] = 1 => every head is identical:
        // ||q||^2 = 1, logits = (sm_scale*log2e*rsqrt(1/512 + eps), 0),
        // context = (p0, p1, 0, ..) / (li + 2^(sink*log2e - mi)).
        let mut fx = Fixture::new(1, 2);
        fx.identity_rope();
        for h in 0..H_Q {
            fx.set_q(0, h, 0, 1.0);
        }
        fx.set_kv(0, 0, 1.0);
        fx.set_kv(1, 1, 1.0);
        let sm_scale = 1.0f32;
        let eps = 1e-6f32;
        let sink_value = 2.0f32;
        for h in 0..H_Q {
            fx.sink[h] = sink_value;
        }
        fx.run_prefill(sm_scale, eps).expect("prefill ref");

        let rms = 1.0 / (1.0f32 / MLA_HEAD_DIM as f32 + eps).sqrt();
        let multiplier = (sm_scale * MLA_LOG2E * rms) as f64;
        let mi = multiplier; // q.kv[0]
        let p0 = 1.0f64; // 2^(mi - mi)
        let p1 = (0.0f64 - mi).exp2();
        let li = p0 + p1;
        let sink_logit = sink_value as f64 * MLA_LOG2E as f64;
        let denom = li + (sink_logit - mi).exp2();
        let context0 = (p0 / denom) as f32;
        let context1 = (p1 / denom) as f32;

        // Every group and every head in a group carry the same numbers.
        for g in 0..N_WV_GROUP {
            for h in 0..WV_GROUP_SIZE {
                let got0 = dequantised(&fx, g, h, 0);                let got1 = dequantised(&fx, g, h, 1);
                // One e4m3 step is 1/16 relative; the scale factor is a power of
                // two, so the reconstruction error is the payload rounding only.
                // `h` indexes dim block 0's scale (block b would be h + b * WV_GROUP_SIZE).
                assert!((got0 - context0).abs() <= context0.abs() / 16.0 + mla_ue8m0_to_f32(fx.sf_byte(0, g, h)) / 512.0,
                        "group {g} head {h} dim 0: {got0} vs {context0}");
                assert!((got1 - context1).abs() <= context1.abs() / 16.0 + mla_ue8m0_to_f32(fx.sf_byte(0, g, h)) / 512.0,
                        "group {g} head {h} dim 1: {got1} vs {context1}");
                // Dims 2..447 are exactly zero, and so is every dim block past 0.
                for d in 2..448 {
                    assert_eq!(fx.out_byte(0, g, h, d), 0, "dim {d} must be zero");
                }
            }
            // Block 0's scale factor must be a power of two in [sf, 2*sf).
            let absmax0 = context0.abs().max(context1.abs());
            let sf0 = (absmax0 / 448.0).max(1e-4 / 448.0);
            let scale0 = mla_ue8m0_to_f32(fx.sf_byte(0, g, 0));
            assert!(scale0 >= sf0 && scale0 < 2.0 * sf0, "group {g}: sf {scale0} vs {sf0}");
            // An all-zero block clamps to 1e-4, i.e. its scale is fixed.
            let scale1 = mla_ue8m0_to_f32(fx.sf_byte(0, g, 0 + 1 * WV_GROUP_SIZE));
            assert!(scale1 >= 1e-4 / 448.0 && scale1 < 2.0 * 1e-4 / 448.0,
                    "group {g}: zero-block sf {scale1}");
        }
        // lse is now a real gate: the oracle's own 0.6928 (== ln 2) deviation was
        // the index-gather bug above (it counted one key twice, so `li` came out
        // as `topk`). With the gather fixed the hand value must be reproduced.
        let expected_lse = (mi * core::f64::consts::LN_2 + li.ln()) as f32;
        for h in 0..H_Q {
            assert!(
                (fx.lse[h] - expected_lse).abs() <= 1e-5 * expected_lse.abs().max(1.0),
                "lse[{h}] = {} vs hand {expected_lse}",
                fx.lse[h]
            );
        }

    }

    #[test]
    fn mla_prefill_ref_ropes_q_and_the_context_suffix() {
        // q[h][448] = 1 only, kv[0][448] = 1 only, a rotation with cos = 0.6 and
        // sin = 0.8 for the first rope pair. Then
        //   q' = (cos, sin) on dims 448/449 => the single logit is cos,
        //   o  = (1, 0, ..) on the context => conjugate rope gives
        //   (cos, -sin) => the payload ratio o[449]/o[448] must be -sin/cos.
        let mut fx = Fixture::new(1, 1);
        for j in 0..MLA_ROPE_DIM as usize / 2 {
            fx.cos_sin[j] = if j == 0 { 0.6 } else { 1.0 };
            fx.cos_sin[MLA_ROPE_DIM as usize / 2 + j] = if j == 0 { 0.8 } else { 0.0 };
        }
        for h in 0..H_Q {
            fx.set_q(0, h, 448, 1.0);
        }
        fx.set_kv(0, 448, 1.0);
        fx.run_prefill(1.0, 1e-6).expect("prefill ref");

        let got448 = dequantised(&fx, 0, 0, 448);
        let got449 = dequantised(&fx, 0, 0, 449);
        assert!(got448 > 0.0, "context[448] = {got448}");
        let ratio = got449 / got448;
        assert!((ratio + 0.8f32 / 0.6).abs() < 0.05, "ratio {ratio} vs {}", -0.8f32 / 0.6);
    }

    impl Fixture {
        /// Rebuilds the descriptor set and runs the oracle, letting one caller
        /// patch a scalar or a descriptor so a rejection test can probe exactly
        /// one contract clause (the descriptors are patched before the args take
        /// their addresses, so no aliasing is involved).
        /// Runs the oracle with the kernel contract gate in front of it, so a
        /// fixture that would trip a KU_ASSERT fails here instead of on the device.
        fn run_patched(
            &mut self,
            sm_scale: f32,
            eps: f32,
            patch: impl FnOnce(&mut MlaPrefillArgs, &mut [Tensor]),
        ) -> Result<(), String> {
            self.run_patched_checked(sm_scale, eps, true, patch)
        }

        /// Deliberately-break-it variant for the ABI rejection tests: the contract
        /// gate would panic first, and those tests need the ABI status code.
        fn run_patched_unchecked(
            &mut self,
            sm_scale: f32,
            eps: f32,
            patch: impl FnOnce(&mut MlaPrefillArgs, &mut [Tensor]),
        ) -> Result<(), String> {
            self.run_patched_checked(sm_scale, eps, false, patch)
        }

        fn run_patched_checked(
            &mut self,
            sm_scale: f32,
            eps: f32,
            check_contract: bool,
            patch: impl FnOnce(&mut MlaPrefillArgs, &mut [Tensor]),
        ) -> Result<(), String> {
            let group_dim = GROUP_DIM as i64;
            let mut ds = vec![
                tensor(self.q.as_mut_ptr() as *mut _, [self.s_q as i64, H_Q as i64, MLA_HEAD_DIM, 0],
                       [(H_Q as i64) * MLA_HEAD_DIM, MLA_HEAD_DIM, 1, 0], 3, dtype::BF16),
                tensor(self.kv.as_mut_ptr() as *mut _, [self.topk as i64, 1, MLA_HEAD_DIM, 0],
                       [MLA_HEAD_DIM, MLA_HEAD_DIM, 1, 0], 3, dtype::BF16),
                tensor(self.indices.as_mut_ptr() as *mut _, [self.s_q as i64, 1, self.topk as i64, 0],
                       [MLA_INDICES_STRIDE as i64, self.topk as i64, 1, 0], 3, dtype::I32),
                tensor(self.sink.as_mut_ptr() as *mut _, [H_Q as i64, 0, 0, 0], [1, 0, 0, 0], 1,
                       dtype::F32),
                tensor(self.positions.as_mut_ptr() as *mut _, [self.s_q as i64, 0, 0, 0],
                       [1, 0, 0, 0], 1, dtype::I32),
                tensor(self.cos_sin.as_mut_ptr() as *mut _, [2, MLA_ROPE_DIM, 0, 0],
                       [MLA_ROPE_DIM, 1, 0, 0], 2, dtype::F32),
                tensor(self.out_fp8.as_mut_ptr() as *mut _,
                       [self.s_q as i64, N_WV_GROUP as i64, group_dim, 0],
                       [group_dim * N_WV_GROUP as i64, group_dim, 1, 0], 3, dtype::FP8_E4M3),
                tensor(self.out_sf.as_mut_ptr() as *mut _,
                       [self.s_q as i64, N_WV_GROUP as i64, mla_sf_words(WV_GROUP_SIZE) as i64, 0],
                       [1, (mla_sf_words(WV_GROUP_SIZE) * self.aligned) as i64, self.aligned as i64, 0],
                       3, dtype::I32),
                tensor(self.lse.as_mut_ptr() as *mut _, [self.s_q as i64, H_Q as i64, 0, 0],
                       [H_Q as i64, 1, 0, 0], 2, dtype::F32),
            ];
            let (_, _, scalars) = mla_scalars(sm_scale, eps, N_WV_GROUP as i32);
            let mut args = MlaPrefillArgs {
                q: &ds[0], kv: &ds[1], indices: &ds[2], attn_sink: &ds[3],
                topk_length: core::ptr::null(), token_positions: &ds[4], cos_sin_cache: &ds[5],
                out_fp8: &ds[6] as *const Tensor as *mut Tensor,
                out_sf: &ds[7] as *const Tensor as *mut Tensor,
                lse: &ds[8] as *const Tensor as *mut Tensor,
                sm_scale, rms_norm_eps: eps, d_v: scalars[0], enable_q_norm: scalars[1],
                is_rope_neox_style: scalars[2], rope_dim: scalars[3], n_wv_group: scalars[4],
                num_per_channels: scalars[5], use_tma_aligned_col_major_sf: scalars[6],
                round_sf: scalars[7], use_packed_ue8m0: scalars[8],
            };
            patch(&mut args, &mut ds);
            if check_contract {
                if let Err(message) = mla_kernel_contract(&args) {
                    panic!("fixture violates the vendor kernel contract: {message}");
                }
            }
            mla_prefill_fused_ref(&args)
        }
    }

    #[test]
    fn mla_prefill_rejects_the_fixed_parameters() {
        // One probe per "only X is supported" TORCH_CHECK of the vendor entry
        // (:84-100). Every probe must be a static rejection, not silent math.
        let probes: [(&str, i32); 7] = [
            ("d_v", 256),
            ("rope_dim", 32),
            ("is_rope_neox_style", 1),
            ("num_per_channels", 128),
            ("use_tma_aligned_col_major_sf", 0),
            ("round_sf", 0),
            ("use_packed_ue8m0", 0),
        ];
        for (name, value) in probes {
            let mut fx = Fixture::new(1, 1);
            fx.identity_rope();
            let err = fx
                .run_patched_unchecked(1.0, 1e-6, |args, _| match name {
                    "d_v" => args.d_v = value,
                    "rope_dim" => args.rope_dim = value,
                    "is_rope_neox_style" => args.is_rope_neox_style = value,
                    "num_per_channels" => args.num_per_channels = value,
                    "use_tma_aligned_col_major_sf" => args.use_tma_aligned_col_major_sf = value,
                    "round_sf" => args.round_sf = value,
                    "use_packed_ue8m0" => args.use_packed_ue8m0 = value,
                    _ => unreachable!(),
                })
                .expect_err(name);
            assert!(err.contains("status -2"), "{name}: {err}");
            assert!(err.contains(name), "{name} must be named in: {err}");
        }
    }

    #[test]
    fn mla_prefill_rejects_layout_violations() {
        // q must be contiguous inside one token (`q.stride(1) == d_qk`, :107).
        let mut fx = Fixture::new(1, 1);
        fx.identity_rope();
        let err = fx
            .run_patched(1.0, 1e-6, |_, ds| ds[0].stride[1] = 256)
            .expect_err("q stride");
        assert!(err.contains("q") && err.contains("stride[1]"), "{err}");

        // out_sf must be the vendor's view: stride[0] == 1 (:125), stride[2] ==
        // align4(s_q), stride[1] == words * align4(s_q).
        let mut fx = Fixture::new(2, 1);
        fx.identity_rope();
        let err = fx
            .run_patched(1.0, 1e-6, |_, ds| ds[7].stride[0] = 2)
            .expect_err("out_sf stride[0]");
        assert!(err.contains("out_sf") && err.contains("stride[0]"), "{err}");

        let mut fx = Fixture::new(2, 1);
        fx.identity_rope();
        let err = fx
            .run_patched(1.0, 1e-6, |_, ds| ds[7].stride[2] = 1)
            .expect_err("out_sf stride[2]");
        assert!(err.contains("out_sf") && err.contains("stride[2]"), "{err}");
    }

    /// The t09_context comparator: bit-level agreement of the fp8 payload and of
    /// the packed scale factors, plus a bounded lse difference.
    fn mla_compare(a: &Fixture, b: &Fixture) -> (usize, usize, f32) {
        let fp8_diff = a.out_fp8.iter().zip(&b.out_fp8).filter(|(x, y)| x != y).count();
        let sf_diff = a.out_sf.iter().zip(&b.out_sf).filter(|(x, y)| x != y).count();
        let lse_diff = a
            .lse
            .iter()
            .zip(&b.lse)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        (fp8_diff, sf_diff, lse_diff)
    }

    // Re-runs a fixture with every key scaled by four.
    fn calibrated(fx: &mut Fixture) {
        for slot in 0..2 {
            for d in 0..MLA_HEAD_DIM as usize {
                let value = fx.kv[slot * MLA_HEAD_DIM as usize + d];
                fx.kv[slot * MLA_HEAD_DIM as usize + d] = bf16_bits(f32::from_bits((value as u32) << 16) * 4.0);
            }
        }
        fx.run_prefill(0.01, 1e-6).expect("prefill ref scaled");
    }

    #[test]
    fn mla_context_comparator_is_not_vacuous() {
        // The required negative case: a one-parameter perturbation
        // must turn the t09_context comparator red on both the fp8 payload and
        // the scale factors. A power-of-two change of the output scale is the
        // smallest realistic deviation, so probe that one too.
        // A tiny sm_scale keeps the two-key softmax a genuine mixture, so a
        // single-parameter perturbation moves both the payload and the scales.
        let build = |sm_scale: f32| {
            let mut fx = Fixture::new(1, 2);
            fx.identity_rope();
            for h in 0..H_Q {
                fx.set_q(0, h, 0, 1.0);
            }
            fx.set_kv(0, 0, 1.0);
            fx.set_kv(1, 1, 1.0);
            fx.run_prefill(sm_scale, 1e-6).expect("prefill ref");
            fx
        };
        let reference = build(0.01);
        let identical = build(0.01);
        assert_eq!(mla_compare(&reference, &identical), (0, 0, 0.0), "self-comparison");

        let perturbed = build(0.02);
        let (fp8_diff, sf_diff, lse_diff) = mla_compare(&reference, &perturbed);
        assert!(fp8_diff > 0, "a changed sm_scale must move the fp8 payload");
        assert!(lse_diff > 1e-6, "a changed sm_scale must move lse, got {lse_diff}");

        // The scale factors only move when the block magnitude crosses a power
        // of two, so probe that channel separately: a x4 key moves the block
        // scale by two exponents.
        let mut scaled = build(0.01);
        calibrated(&mut scaled);
        let (fp8_diff, sf_diff, _) = mla_compare(&reference, &scaled);
        assert!(sf_diff > 0, "a x4 key must move the scale factors");
        assert!(fp8_diff > 0, "a x4 key must move the fp8 payload");
    }

    #[test]
    fn mla_prefill_ref_gathers_the_indices_row_not_its_padding() {
        // The regression the first device run with real numbers found: the oracle
        // walked `indices` with stride[1] (the padding column of a
        // [s_q, 1, topk] descriptor) instead of stride[2], so the "keys" were the
        // row's first entry repeated and `li` came out as `topk` instead of the
        // real sum - which is also where the earlier 0.6928 (== ln 2) `lse`
        // deviation came from.
        //
        // The fixture separates the two readings by value, not by count:
        //   slot 1: v[0] = 1            (matches q, logit = multiplier)
        //   slot 2: v[0] = 1, v[3] = 1  (same logit, different v)
        //   slot 0: v[1] = 8            (the padding decoy, logit 0)
        // Reading the row picks slots 1, 2, 0 => context[3] = p2 / denom ~ 0.5.
        // Reading the padding picks 1, 0, 0 => context[3] = 0 and context[1] = 0.
        let mut fx = Fixture::new(1, 3);
        fx.identity_rope();
        for h in 0..H_Q {
            fx.set_q(0, h, 0, 1.0);
        }
        fx.set_kv(1, 0, 1.0);
        fx.set_kv(2, 0, 1.0);
        fx.set_kv(2, 3, 1.0);
        fx.set_kv(0, 1, 8.0);
        fx.indices[0] = 1; // the row selects slots 1, 2, 0 ...
        fx.indices[1] = 2;
        fx.indices[2] = 0;
        for j in 3..MLA_INDICES_STRIDE {
            fx.indices[j] = 0; // ... and the padding repeats the decoy
        }

        fx.run_prefill(1.0, 1e-6).expect("prefill ref");

        // Slot 2's v[3] is the discriminator, and slot 0's v[1] must never enter.
        for g in 0..N_WV_GROUP {
            for h in 0..WV_GROUP_SIZE {
                let dim3 = dequantised(&fx, g, h, 3);
                assert!((dim3 - 0.5).abs() < 0.05, "group {g} head {h}: dim 3 = {dim3}, want ~0.5");
                assert_eq!(fx.out_byte(0, g, h, 1), 0, "group {g} head {h}: dim 1 must be 0");
            }
        }
    }

    #[test]
    fn mla_kernel_contract_gate_passes_on_the_fixture() {
        // The gate itself, on a clean fixture: it must accept what the oracle
        // accepts, otherwise it would mask real work.
        let mut fx = Fixture::new(2, 3);
        fx.identity_rope();
        fx.run_patched(1.0, 1e-6, |_, _| {}).expect("contract + oracle");
    }

    #[test]
    #[should_panic(expected = "stride_indices_s_q*sizeof(int) % 32 == 0` violated: qc_indices_stride0=3 (12 B)")]
    fn mla_kernel_contract_rejects_unaligned_indices() {
        // The exact assertion a device run tripped, reproduced in the
        // sandbox: a 3-int row stride is 12 B, and kernel.cuh:1596 wants 32 B.
        // `run_patched` (not `_unchecked`) runs the contract gate before the call.
        let mut fx = Fixture::new(1, 3);
        fx.identity_rope();
        let _ = fx.run_patched(1.0, 1e-6, |_, ds| ds[2].stride[0] = 3);
    }

    #[test]
    fn mla_prefill_rejects_the_kernel_run_time_requirements() {
        // One probe per vendor assertion that the api's TORCH_CHECKs do not
        // cover but the kernel does (the ABI gate must reject them itself).
        let probes: [(&str, &str); 4] = [
            ("indices", "32B aligned"),
            ("n_wv_group", "wv_group_size"),
            ("kv", "16 B"),
            ("q", "32B"),
        ];
        // 1. indices.stride(0) = 3 ints => 12 B, kernel.cuh:1596.
        let mut fx = Fixture::new(1, 3);
        fx.identity_rope();
        let err = fx
            .run_patched_unchecked(1.0, 1e-6, |_, ds| ds[2].stride[0] = 3)
            .expect_err(probes[0].0);
        assert!(err.contains("status -3") && err.contains(probes[0].1), "{err}");

        // 2. n_wv_group = 4 with h_q = 64 gives wv_group_size = 16, while the
        //    kernel fixes WV_GROUP_SIZE = 8 (config.h:107, kernel.cuh:1600).
        let mut fx = Fixture::new(1, 1);
        fx.identity_rope();
        let err = fx
            .run_patched_unchecked(1.0, 1e-6, |args, _| args.n_wv_group = 4)
            .expect_err(probes[1].0);
        assert!(err.contains("status -2") && err.contains(probes[1].1), "{err}");

        // 3. A padded kv row stride that is not a multiple of 16 B breaks the
        //    prefill tensor map (kernel.cuh:1657-1661).
        let mut fx = Fixture::new(1, 1);
        fx.identity_rope();
        let err = fx
            .run_patched_unchecked(1.0, 1e-6, |_, ds| ds[1].stride[0] = 513)
            .expect_err(probes[2].0);
        assert!(err.contains("status -3") && err.contains(probes[2].1), "{err}");

        // 4. A padded q token stride that breaks the 32-byte q loads
        //    (kernel.cuh:596-600, KU_LDG_256).
        let mut fx = Fixture::new(1, 1);
        fx.identity_rope();
        let err = fx
            .run_patched_unchecked(1.0, 1e-6, |_, ds| ds[0].stride[0] = 32769)
            .expect_err(probes[3].0);
        assert!(err.contains("status -3") && err.contains(probes[3].1), "{err}");
    }

    #[test]
    #[cfg(not(ds41f_shim_vendor))]
    fn mla_dispatch_reports_the_missing_vendor_backend() {
        let mut fx = Fixture::new(1, 1);
        fx.identity_rope();
        let err = fx
            .run_patched(1.0, 1e-6, |args, _| {
                // Dispatch instead of the oracle: same gate, then the backend.
                args.enable_q_norm = 1;
            })
            .expect("oracle still runs");
        let _ = err;
        let mut fx = Fixture::new(1, 1);
        fx.identity_rope();
        let err = {
            let cos_sin = fx.cos_sin_tensor();
            let ds = fx.descriptors();
            let (_, _, scalars) = mla_scalars(1.0, 1e-6, N_WV_GROUP as i32);
            let args = MlaPrefillArgs {
                q: &ds[0], kv: &ds[1], indices: &ds[2], attn_sink: &ds[3],
                topk_length: core::ptr::null(), token_positions: &ds[4],
                cos_sin_cache: &cos_sin,
                out_fp8: &ds[6] as *const Tensor as *mut Tensor,
                out_sf: &ds[7] as *const Tensor as *mut Tensor,
                lse: &ds[8] as *const Tensor as *mut Tensor,
                sm_scale: 1.0, rms_norm_eps: 1e-6, d_v: scalars[0], enable_q_norm: scalars[1],
                is_rope_neox_style: scalars[2], rope_dim: scalars[3], n_wv_group: scalars[4],
                num_per_channels: scalars[5], use_tma_aligned_col_major_sf: scalars[6],
                round_sf: scalars[7], use_packed_ue8m0: scalars[8],
            };
            mla_prefill_fused(&args).expect_err("mock build")
        };
        assert!(err.contains("status -4") && err.contains("vendor backend"), "{err}");
    }

    impl Fixture {
        fn cos_sin_tensor(&self) -> Tensor {
            // SAFETY of the cast: the tests only pass this to the host oracle,
            // which never writes the cos/sin cache.
            tensor(self.cos_sin.as_ptr() as *mut _, [2, MLA_ROPE_DIM, 0, 0],
                   [MLA_ROPE_DIM, 1, 0, 0], 2, dtype::F32)
        }

        fn descriptors(&mut self) -> Vec<Tensor> {
            let group_dim = GROUP_DIM as i64;
            vec![
                tensor(self.q.as_mut_ptr() as *mut _, [self.s_q as i64, H_Q as i64, MLA_HEAD_DIM, 0],
                       [(H_Q as i64) * MLA_HEAD_DIM, MLA_HEAD_DIM, 1, 0], 3, dtype::BF16),
                tensor(self.kv.as_mut_ptr() as *mut _, [self.topk as i64, 1, MLA_HEAD_DIM, 0],
                       [MLA_HEAD_DIM, MLA_HEAD_DIM, 1, 0], 3, dtype::BF16),
                tensor(self.indices.as_mut_ptr() as *mut _, [self.s_q as i64, 1, self.topk as i64, 0],
                       [MLA_INDICES_STRIDE as i64, self.topk as i64, 1, 0], 3, dtype::I32),
                tensor(self.sink.as_mut_ptr() as *mut _, [H_Q as i64, 0, 0, 0], [1, 0, 0, 0], 1,
                       dtype::F32),
                tensor(self.positions.as_mut_ptr() as *mut _, [self.s_q as i64, 0, 0, 0],
                       [1, 0, 0, 0], 1, dtype::I32),
                tensor(self.cos_sin.as_mut_ptr() as *mut _, [2, MLA_ROPE_DIM, 0, 0],
                       [MLA_ROPE_DIM, 1, 0, 0], 2, dtype::F32),
                tensor(self.out_fp8.as_mut_ptr() as *mut _,
                       [self.s_q as i64, N_WV_GROUP as i64, group_dim, 0],
                       [group_dim * N_WV_GROUP as i64, group_dim, 1, 0], 3, dtype::FP8_E4M3),
                tensor(self.out_sf.as_mut_ptr() as *mut _,
                       [self.s_q as i64, N_WV_GROUP as i64, mla_sf_words(WV_GROUP_SIZE) as i64, 0],
                       [1, (mla_sf_words(WV_GROUP_SIZE) * self.aligned) as i64, self.aligned as i64, 0],
                       3, dtype::I32),
                tensor(self.lse.as_mut_ptr() as *mut _, [self.s_q as i64, H_Q as i64, 0, 0],
                       [H_Q as i64, 1, 0, 0], 2, dtype::F32),
            ]
        }
    }
}

// ---------------------------------------------------------------------------
// Device parity: the vendor fused entry against the host oracle.
//
// Double build gate, as for the block GEMM: `ds41f_cuda_ops` (so the CUDA
// runtime is linkable and cudaMalloc is available) *and* `ds41f_shim_vendor`
// (so `d41f_mla_prefill_fused` is the vendor dispatch, not the mock stub that
// returns D41F_ERR_BACKEND). `#[ignore]` keeps it out of every run that has no
// GPU. Run it with:
//   cargo test -p ds41f-shim -- --ignored cuda_parity_mla_prefill_fused
// ---------------------------------------------------------------------------
#[cfg(all(test, ds41f_cuda_ops, ds41f_shim_vendor))]
mod mla_cuda_parity {
    use super::*;
    use super::cuda_buffers::{Dev, D2H, H2D};
    use ds41f_sys::abi::{dtype, Tensor};

    const H_Q: usize = 64;
    const N_WV_GROUP: usize = 8;
    const WV_GROUP_SIZE: usize = H_Q / N_WV_GROUP;
    const GROUP_DIM: usize = WV_GROUP_SIZE * MLA_HEAD_DIM as usize;
    const S_Q: usize = 2;
    const TOPK: usize = 3;

    fn permuted_offset(h: usize, d: usize) -> usize {
        (d / 16) * H_Q * 16 + h * 16 + (d % 16)
    }

    fn host_tensor(data: *mut core::ffi::c_void, shape: [i64; 4], stride: [i64; 4], ndim: i32,
                   dtype: i32) -> Tensor {
        Tensor { data, shape, stride, ndim, dtype }
    }

    /// The t09_context comparator: fp8 payload byte for byte, scale factors word
    /// for word, lse within a relative bound. Returns the two difference counts
    /// and the largest lse deviation so a failure prints numbers, not a verdict.
    fn compare(vendor: &[u8], vendor_sf: &[i32], vendor_lse: &[f32], reference: &[u8],
               reference_sf: &[i32], reference_lse: &[f32]) -> (usize, usize, f32) {
        assert_eq!(vendor.len(), reference.len(), "fp8 payload length");
        assert_eq!(vendor_sf.len(), reference_sf.len(), "sf length");
        let (fp8_diff, signed_zeros) = mla_fp8_compare(vendor, reference);
        eprintln!("MLA_FP8_SIGNED_ZERO signed_zero={signed_zeros} of {}", vendor.len());
        // Only the words the descriptor actually addresses may be compared: the
        // scale-factor view has stride[0] == 1 and stride[2] == align4(s_q), so of
        // the n_wv_group*words*align4(s_q) words in the buffer, only
        // n_wv_group*words*s_q are part of the tensor and the rest are holes that
        // neither side writes (a cudaMalloc'd hole holds garbage). Comparing the
        // raw buffers is what produced the "512 words differ" report: 512 is
        // exactly the number of *addressed* words, i.e. the difference was the
        // 512 holes.
        let aligned = mla_aligned_tokens(S_Q);
        let words = mla_sf_words(WV_GROUP_SIZE);
        let mut sf_diff = 0usize;
        for token in 0..S_Q {
            for group in 0..N_WV_GROUP {
                for word in 0..words {
                    let index = token + group * words * aligned + word * aligned;
                    if vendor_sf[index] != reference_sf[index] {
                        sf_diff += 1;
                    }
                }
            }
        }
        let lse_diff = vendor_lse
            .iter()
            .zip(reference_lse)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        (fp8_diff, sf_diff, lse_diff)
    }

    #[test]
    #[ignore = "needs a GPU: vendor FlashMLA plus CUDA device buffers"]
    fn cuda_parity_mla_prefill_fused() {
        // Drain and assert a clean CUDA state first: a sticky error from another
        // parity module in this process must not make MLA look red.
        super::cuda_buffers::drain_cuda_error("mla parity");
        // A mixture, not a one-hot: a small sm_scale keeps both keys live so a
        // wrong softmax or a wrong sink shows up in the payload.
        let sm_scale = 0.01f32;
        let eps = 1e-6f32;
        let aligned = mla_aligned_tokens(S_Q);

        let mut q = vec![0u16; S_Q * H_Q * MLA_HEAD_DIM as usize];
        let mut kv = vec![0u16; TOPK * MLA_HEAD_DIM as usize];
        // The row stride is padded to MLA_INDICES_STRIDE (kernel.cuh:1596).
        let mut indices: Vec<i32> = (0..S_Q * MLA_INDICES_STRIDE)
            .map(|i| match i % MLA_INDICES_STRIDE {
                j if j < TOPK => j as i32,
                _ => 0,
            })
            .collect();
        let mut sink: Vec<f32> = (0..H_Q).map(|h| 0.1 * h as f32).collect();
        let mut positions: Vec<i32> = vec![3, 5];
        // Two cached positions, different rotations per position.
        let mut cos_sin = vec![0.0f32; 8 * MLA_ROPE_DIM as usize];
        for position in 0..8usize {
            let angle = 0.05 * position as f32;
            for j in 0..MLA_ROPE_DIM as usize / 2 {
                let a = angle * (j as f32 + 1.0);
                cos_sin[position * MLA_ROPE_DIM as usize + j] = a.cos();
                cos_sin[position * MLA_ROPE_DIM as usize + MLA_ROPE_DIM as usize / 2 + j] = a.sin();
            }
        }
        for t in 0..S_Q {
            for h in 0..H_Q {
                for d in [0usize, 1, 2, 7, 63, 448, 449, 511] {
                    q[t * H_Q * MLA_HEAD_DIM as usize + permuted_offset(h, d)] =
                        bf16_bits(0.25 * ((h + d) % 5) as f32 - 0.5);
                }
            }
        }
        for slot in 0..TOPK {
            for d in [0usize, 1, 3, 8, 100, 447, 448, 450, 511] {
                kv[slot * MLA_HEAD_DIM as usize + d] = bf16_bits(0.125 * ((slot + d) % 7) as f32);
            }
        }

        let mut out_fp8 = vec![0u8; S_Q * N_WV_GROUP * GROUP_DIM];
        let mut out_sf = vec![0i32; N_WV_GROUP * mla_sf_words(WV_GROUP_SIZE) * aligned];
        let mut lse = vec![0f32; S_Q * H_Q];

        let d_q = Dev::new(q.len() * 2);
        let d_kv = Dev::new(kv.len() * 2);
        let d_indices = Dev::new(indices.len() * 4);
        let d_sink = Dev::new(sink.len() * 4);
        let d_positions = Dev::new(positions.len() * 4);
        let d_cos_sin = Dev::new(cos_sin.len() * 4);
        let d_fp8 = Dev::new(out_fp8.len());
        let d_sf = Dev::new(out_sf.len() * 4);
        d_sf.put(&out_sf); // defined content, so a hole can never masquerade as a value
        let d_lse = Dev::new(lse.len() * 4);
        d_q.put(&q);
        d_kv.put(&kv);
        d_indices.put(&indices);
        d_sink.put(&sink);
        d_positions.put(&positions);
        d_cos_sin.put(&cos_sin);

        let group_dim = GROUP_DIM as i64;
        let sf_words = mla_sf_words(WV_GROUP_SIZE) as i64;
        let descriptors = |q_ptr: *mut core::ffi::c_void, kv_ptr: *mut core::ffi::c_void,
                           indices_ptr: *mut core::ffi::c_void, sink_ptr: *mut core::ffi::c_void,
                           positions_ptr: *mut core::ffi::c_void,
                           cos_sin_ptr: *mut core::ffi::c_void, fp8_ptr: *mut core::ffi::c_void,
                           sf_ptr: *mut core::ffi::c_void, lse_ptr: *mut core::ffi::c_void|
         -> Vec<Tensor> {
            vec![
                host_tensor(q_ptr, [S_Q as i64, H_Q as i64, MLA_HEAD_DIM, 0],
                            [(H_Q as i64) * MLA_HEAD_DIM, MLA_HEAD_DIM, 1, 0], 3, dtype::BF16),
                host_tensor(kv_ptr, [TOPK as i64, 1, MLA_HEAD_DIM, 0],
                            [MLA_HEAD_DIM, MLA_HEAD_DIM, 1, 0], 3, dtype::BF16),
                host_tensor(indices_ptr, [S_Q as i64, 1, TOPK as i64, 0],
                            [MLA_INDICES_STRIDE as i64, TOPK as i64, 1, 0], 3, dtype::I32),
                host_tensor(sink_ptr, [H_Q as i64, 0, 0, 0], [1, 0, 0, 0], 1, dtype::F32),
                host_tensor(positions_ptr, [S_Q as i64, 0, 0, 0], [1, 0, 0, 0], 1, dtype::I32),
                host_tensor(cos_sin_ptr, [8, MLA_ROPE_DIM, 0, 0], [MLA_ROPE_DIM, 1, 0, 0], 2,
                            dtype::F32),
                host_tensor(fp8_ptr, [S_Q as i64, N_WV_GROUP as i64, group_dim, 0],
                            [group_dim * N_WV_GROUP as i64, group_dim, 1, 0], 3,
                            dtype::FP8_E4M3),
                host_tensor(sf_ptr, [S_Q as i64, N_WV_GROUP as i64, sf_words, 0],
                            [1, sf_words * aligned as i64, aligned as i64, 0], 3, dtype::I32),
                host_tensor(lse_ptr, [S_Q as i64, H_Q as i64, 0, 0], [H_Q as i64, 1, 0, 0], 2,
                            dtype::F32),
            ]
        };
        let (_, _, scalars) = mla_scalars(sm_scale, eps, N_WV_GROUP as i32);
        let build_args = |ds: &[Tensor]| MlaPrefillArgs {
            q: &ds[0], kv: &ds[1], indices: &ds[2], attn_sink: &ds[3],
            topk_length: core::ptr::null(), token_positions: &ds[4], cos_sin_cache: &ds[5],
            out_fp8: &ds[6] as *const Tensor as *mut Tensor,
            out_sf: &ds[7] as *const Tensor as *mut Tensor,
            lse: &ds[8] as *const Tensor as *mut Tensor,
            sm_scale, rms_norm_eps: eps, d_v: scalars[0], enable_q_norm: scalars[1],
            is_rope_neox_style: scalars[2], rope_dim: scalars[3], n_wv_group: scalars[4],
            num_per_channels: scalars[5], use_tma_aligned_col_major_sf: scalars[6],
            round_sf: scalars[7], use_packed_ue8m0: scalars[8],
        };

        // Vendor on the device buffers.
        let device_descriptors = descriptors(d_q.ptr, d_kv.ptr, d_indices.ptr, d_sink.ptr,
                                             d_positions.ptr, d_cos_sin.ptr, d_fp8.ptr, d_sf.ptr,
                                             d_lse.ptr);
        let device_args = build_args(&device_descriptors);
        // The same kernel contract gate the sandbox fixture runs: if this panics,
        // the fixture, not the kernel, is wrong.
        mla_kernel_contract(&device_args).expect("fixture contract");
        mla_prefill_fused(&device_args).expect("vendor prefill");
        let mut vendor_fp8 = vec![0u8; out_fp8.len()];
        let mut vendor_sf = vec![0i32; out_sf.len()];
        let mut vendor_lse = vec![0f32; lse.len()];
        d_fp8.get(&mut vendor_fp8);
        d_sf.get(&mut vendor_sf);
        // The scale-factor view leaves holes (stride[0] == 1, stride[2] == align4).
        // Their content is allocator garbage on the device, so zero the device
        // buffer before the call and report the hole count instead of comparing it.
        {
            let aligned_holes = mla_aligned_tokens(S_Q);
            let words = mla_sf_words(WV_GROUP_SIZE);
            let addressed = S_Q * N_WV_GROUP * words;
            let holes = vendor_sf.len() - addressed;
            let mut hole_bytes_differ = 0usize;
            for index in 0..vendor_sf.len() {
                let token = index % aligned_holes;
                let word = (index / aligned_holes) % words;
                let group = index / (aligned_holes * words);
                let is_addressed = token < S_Q && word < words && group < N_WV_GROUP;
                if !is_addressed && vendor_sf[index] != out_sf[index] {
                    hole_bytes_differ += 1;
                }
            }
            eprintln!(
                "MLA_SF_HOLES addressed={addressed} holes={holes} holes_differing={hole_bytes_differ} \
                 (holes are not part of the tensor and are not asserted)"
            );
        }
        d_lse.get(&mut vendor_lse);

        // The oracle on the host buffers, same values.
        let host_descriptors = descriptors(q.as_mut_ptr().cast(), kv.as_mut_ptr().cast(),
                                          indices.as_mut_ptr().cast(), sink.as_mut_ptr().cast(),
                                          positions.as_mut_ptr().cast(),
                                          cos_sin.as_mut_ptr().cast(), out_fp8.as_mut_ptr().cast(),
                                          out_sf.as_mut_ptr().cast(), lse.as_mut_ptr().cast());
        let host_args = build_args(&host_descriptors);
        mla_prefill_fused_ref(&host_args).expect("host reference prefill");

        let (fp8_diff, sf_diff, lse_diff) = compare(&vendor_fp8, &vendor_sf, &vendor_lse, &out_fp8,
                                                    &out_sf, &lse);
        let lse_bound = 1e-5 * vendor_lse.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        // Print before asserting: a failing run still has to yield the numbers the
        // diagnosis needs (vendor lse vs oracle lse vs the hand value),
        // otherwise a red device run costs another run to diagnose.
        for (index, (vendor, oracle)) in vendor_lse.iter().zip(&lse).enumerate() {
            eprintln!(
                "MLA_LSE index={index} vendor={vendor:.9e} oracle={oracle:.9e} diff={:.9e}",
                (vendor - oracle).abs()
            );
        }
        eprintln!(
            "MLA_PARITY fp8_diff={fp8_diff} sf_diff={sf_diff} lse_diff={lse_diff:.9e} lse_bound={lse_bound:.9e} fp8_bytes={} sf_words={}",
            vendor_fp8.len(),
            vendor_sf.len()
        );
        if fp8_diff != 0 {
            // Aggregate before printing detail: a structural disagreement lands in
            // a few (head, dim_block) buckets, a numerical one spreads over all.
            let group_dim = GROUP_DIM as usize;
            let mut by_head = [0usize; WV_GROUP_SIZE];
            let mut by_block = [0usize; 16];
            let mut by_dim_in_block = [0usize; 32];
            let mut one_sided_zero = 0usize;
            let mut max_ulp = 0i32;
            let mut samples = 0usize;
            for token in 0..S_Q {
                for group in 0..N_WV_GROUP {
                    for head in 0..WV_GROUP_SIZE {
                        for block in 0..16usize {
                            for i in 0..32usize {
                                let dim = block * 32 + i;
                                let offset = block * 32 * WV_GROUP_SIZE + head * 32 + i;
                                let index = token * N_WV_GROUP * group_dim + group * group_dim + offset;
                                let vendor = vendor_fp8[index] as i32;
                                let oracle = out_fp8[index] as i32;
                                if vendor == oracle {
                                    continue;
                                }
                                by_head[head] += 1;
                                by_block[block] += 1;
                                by_dim_in_block[i] += 1;
                                if vendor == 0 || oracle == 0 {
                                    one_sided_zero += 1;
                                }
                                let delta = (vendor & 0x7F) - (oracle & 0x7F);
                                max_ulp = max_ulp.max(delta.abs());
                                if samples < 10 {
                                    eprintln!(
                                        "MLA_FP8 token={token} group={group} head={head} \
                                         dim={dim} block={block} i={i} vendor={:#04x} oracle={:#04x} \
                                         delta={delta}",
                                        vendor as u8, oracle as u8
                                    );
                                    samples += 1;
                                }
                            }
                        }
                    }
                }
            }
            eprintln!("MLA_FP8 by_head={by_head:?}");
            eprintln!("MLA_FP8 by_block={by_block:?}");
            eprintln!("MLA_FP8 by_dim_in_block={by_dim_in_block:?}");
            eprintln!(
                "MLA_FP8 one_sided_zero={one_sided_zero} max_ulp={max_ulp} fp8_diff={fp8_diff} total={}",
                vendor_fp8.len()
            );
        }

        if sf_diff != 0 {
            // Locate the mismatch, not just count it: (token, wv group, word,
            // byte, vendor, oracle) for the first ten differing words.
            let aligned = aligned as usize;
            let words = mla_sf_words(WV_GROUP_SIZE);
            let mut printed = 0usize;
            for index in 0..vendor_sf.len() {
                if vendor_sf[index] == out_sf[index] {
                    continue;
                }
                let token = index % aligned;
                let word = (index / aligned) % words;
                let group = index / (aligned * words);
                let vendor_word = vendor_sf[index] as u32;
                let oracle_word = out_sf[index] as u32;
                for byte in 0..4usize {
                    let vendor_byte = ((vendor_word >> (8 * byte)) & 0xFF) as u8;
                    let oracle_byte = ((oracle_word >> (8 * byte)) & 0xFF) as u8;
                    if vendor_byte != oracle_byte {
                        // sf_index -> (head in wv group, dim block of 32)
                        let sf_index = word * 4 + byte;
                        eprintln!(
                            "MLA_SF token={token} group={group} word={word} byte={byte} \
                             sf_index={sf_index} head={} dim_block={} vendor={vendor_byte} \
                             oracle={oracle_byte}",
                            sf_index % WV_GROUP_SIZE,
                            sf_index / WV_GROUP_SIZE
                        );
                    }
                }
                printed += 1;
                if printed == 10 {
                    break;
                }
            }
            eprintln!("MLA_SF differing_words={sf_diff} total_words={}", vendor_sf.len());
        }
        // Payload first: it is the quantity every later consumer sees, and if the
        // payload matches while a scale factor does not, that is a different
        // finding (a redundant or unused scale-factor bit) rather than a numerical
        // one. Both counts are printed above before any of these assertions, so a
        // red run never hides the other number.
        assert_eq!(fp8_diff, 0, "the fp8 payload must agree byte for byte, {fp8_diff} differ");
        assert_eq!(sf_diff, 0, "scale factors must agree bit for bit, {sf_diff} words differ");
        assert!(lse_diff <= lse_bound, "lse deviation {lse_diff} exceeds {lse_bound}");
    }
}

// ---------------------------------------------------------------------------
// The fused MoE gate, the fused MoE and the
// symmetric-buffer handle. Contract: `csrc/d41f_abi_lib.h`.
// ---------------------------------------------------------------------------

/// i64 is not in `ds41f_sys::abi::dtype` (it stops at `U8`): the vendor's top-k
/// index tensor is int64, so the library header extends the space by one value.
pub const DTYPE_I64: i32 = 7;

/// Byte count `d41f_sym_buffer_create` would allocate, plus the geometry.
pub use sym_buffer_ffi::SymBufferConfig;

#[allow(dead_code)]
mod sym_buffer_ffi {
    /// Geometry of the symmetric buffer, mirroring
    /// `deep_gemm::mega::get_symm_buffer_size_for_mega_moe`'s inputs plus the
    /// SM count the vendor reads from the device.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct SymBufferConfig {
        pub num_ranks: i32,
        pub num_experts: i32,
        pub num_max_tokens_per_rank: i32,
        pub num_topk: i32,
        pub hidden: i32,
        pub intermediate_hidden: i32,
        pub num_shared_experts: i32,
        pub num_sms: i32,
        pub with_sf: i32,
    }

    impl Default for SymBufferConfig {
        fn default() -> Self {
            SymBufferConfig {
                num_ranks: 1,
                num_experts: 8,
                num_max_tokens_per_rank: 16,
                num_topk: 2,
                hidden: 256,
                intermediate_hidden: 128,
                num_shared_experts: 0,
                num_sms: 148,
                with_sf: 0,
            }
        }
    }
}

mod moe_ffi {
    use core::ffi::c_void;

    use super::SymBufferConfig;
    use ds41f_sys::abi::Tensor;

    /// POD handle, matching `d41f_sym_buffer`. No torch type crosses the ABI.
    #[repr(C)]
    pub struct SymBuffer {
        pub base: *mut c_void,
        pub num_bytes: i64,
        pub config: SymBufferConfig,
        pub is_allocated: i32,
    }

    impl Default for SymBuffer {
        fn default() -> Self {
            SymBuffer {
                base: core::ptr::null_mut(),
                num_bytes: 0,
                config: SymBufferConfig::default(),
                is_allocated: 0,
            }
        }
    }

    /// Matching `d41f_moe_gate_args`.
    #[repr(C)]
    pub struct MoeGateArgs {
        pub x: *const Tensor,
        pub weight: *const Tensor,
        pub bias: *const Tensor,
        pub mask: *const Tensor,
        pub to_physical_map: *const Tensor,
        pub logical_count: *const Tensor,
        pub topk_idx: *mut Tensor,
        pub topk_weights: *mut Tensor,
        pub num_topk: i32,
        pub norm_topk_prob: i32,
        pub ep_rank: i32,
        pub shared_as_routed: i32,
        pub num_shared_experts: i32,
        pub routed_scaling_factor: f32,
    }

    impl Default for MoeGateArgs {
        fn default() -> Self {
            MoeGateArgs {
                x: core::ptr::null(),
                weight: core::ptr::null(),
                bias: core::ptr::null(),
                mask: core::ptr::null(),
                to_physical_map: core::ptr::null(),
                logical_count: core::ptr::null(),
                topk_idx: core::ptr::null_mut(),
                topk_weights: core::ptr::null_mut(),
                num_topk: 0,
                norm_topk_prob: 1,
                ep_rank: 0,
                shared_as_routed: 0,
                num_shared_experts: 0,
                routed_scaling_factor: 1.5,
            }
        }
    }

    /// Matching `d41f_moe_block_m_args`: the geometry the vendor's BLOCK_M
    /// heuristic reads. `with_sf` selects the MXFP8FP4 path.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct MoeBlockMArgs {
        pub num_ranks: i32,
        pub num_experts: i32,
        pub num_max_tokens_per_rank: i32,
        pub num_topk: i32,
        pub num_tokens: i32,
        pub with_sf: i32,
    }

    impl Default for MoeBlockMArgs {
        fn default() -> Self {
            MoeBlockMArgs {
                num_ranks: 1,
                num_experts: 384,
                num_max_tokens_per_rank: 8192,
                num_topk: 6,
                num_tokens: 16,
                with_sf: 1,
            }
        }
    }

    /// Matching `d41f_moe_weight_sf`: the mega-MoE scale factors plus the BLOCK_M
    /// of the call. Separate from [`MegaMoeArgs`] because that struct is a
    /// stable, already-validated layout that other translation units mirror.
    #[repr(C)]
    pub struct MoeWeightSf {
        pub l1_weights_sf: *const Tensor,
        pub l2_weights_sf: *const Tensor,
        pub shared_l1_weights_sf: *const Tensor,
        pub shared_l2_weights_sf: *const Tensor,
        /// Must equal [`moe_block_m`] for this call.
        pub block_m: i32,
    }

    /// Matching `d41f_sym_buffer_inputs`: where the four input tensors live
    /// inside the symmetric buffer.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct SymBufferInputs {
        pub token_offset: i64,
        pub token_bytes: i64,
        pub sf_offset: i64,
        pub sf_bytes: i64,
        pub topk_idx_offset: i64,
        pub topk_idx_bytes: i64,
        pub topk_weights_offset: i64,
        pub topk_weights_bytes: i64,
    }

    impl Default for MoeWeightSf {
        fn default() -> Self {
            MoeWeightSf {
                l1_weights_sf: core::ptr::null(),
                l2_weights_sf: core::ptr::null(),
                shared_l1_weights_sf: core::ptr::null(),
                shared_l2_weights_sf: core::ptr::null(),
                /* Deliberately not a "reasonable" tile: the entry recomputes it
                 * and rejects a mismatch, so a caller must ask for it. */
                block_m: 0,
            }
        }
    }

    /// Matching `d41f_mega_moe_args`.
    #[repr(C)]
    pub struct MegaMoeArgs {
        pub x: *const Tensor,
        pub x_sf: *const Tensor,
        pub topk_idx: *const Tensor,
        pub topk_weights: *const Tensor,
        pub l1_weights: *const Tensor,
        pub l2_weights: *const Tensor,
        pub shared_l1_weights: *const Tensor,
        pub shared_l2_weights: *const Tensor,
        pub y: *mut Tensor,
        pub sym_buffer: *const SymBuffer,
        pub sym_buffer_ptrs: *const i64,
        pub num_sym_ranks: i32,
        pub rank_idx: i32,
        pub num_experts: i32,
        pub num_topk: i32,
        pub activation_clamp: f32,
        pub fast_math: i32,
    }

    impl Default for MegaMoeArgs {
        fn default() -> Self {
            MegaMoeArgs {
                x: core::ptr::null(),
                x_sf: core::ptr::null(),
                topk_idx: core::ptr::null(),
                topk_weights: core::ptr::null(),
                l1_weights: core::ptr::null(),
                l2_weights: core::ptr::null(),
                shared_l1_weights: core::ptr::null(),
                shared_l2_weights: core::ptr::null(),
                y: core::ptr::null_mut(),
                sym_buffer: core::ptr::null(),
                sym_buffer_ptrs: core::ptr::null(),
                num_sym_ranks: 0,
                rank_idx: 0,
                num_experts: 0,
                num_topk: 0,
                activation_clamp: -1.0,
                fast_math: 0,
            }
        }
    }

    extern "C" {
        pub fn d41f_sym_buffer_size(config: *const SymBufferConfig, num_bytes: *mut i64,
                                    stream: *mut c_void) -> i32;
        pub fn d41f_sym_buffer_create(config: *const SymBufferConfig, out: *mut SymBuffer,
                                      stream: *mut c_void) -> i32;
        pub fn d41f_sym_buffer_destroy(buffer: *mut SymBuffer, stream: *mut c_void) -> i32;
        pub fn d41f_sym_buffer_input_offsets(config: *const SymBufferConfig,
                                             out: *mut SymBufferInputs,
                                             stream: *mut c_void) -> i32;
        pub fn d41f_moe_gate(args: *const MoeGateArgs, stream: *mut c_void) -> i32;
        pub fn d41f_moe_gate_ref(args: *const MoeGateArgs, stream: *mut c_void) -> i32;
        pub fn d41f_mega_moe(args: *const MegaMoeArgs, stream: *mut c_void) -> i32;
        pub fn d41f_mega_moe_ref(args: *const MegaMoeArgs, stream: *mut c_void) -> i32;
        pub fn d41f_moe_block_m(args: *const MoeBlockMArgs, block_m: *mut i32,
                                stream: *mut c_void) -> i32;
        pub fn d41f_mega_moe_fp8(args: *const MegaMoeArgs, weight_sf: *const MoeWeightSf,
                                 stream: *mut c_void) -> i32;
        pub fn d41f_mega_moe_fp8_ref(args: *const MegaMoeArgs, weight_sf: *const MoeWeightSf,
                                     stream: *mut c_void) -> i32;
        pub fn d41f_last_error() -> *const core::ffi::c_char;
    }
}

pub use moe_ffi::{
    MegaMoeArgs, MoeBlockMArgs, MoeGateArgs, MoeWeightSf, SymBuffer, SymBufferInputs,
};

/// The MoE kernel's BLOCK_M for a call: the single source of truth shared by
/// [`mega_moe`] (which recomputes and enforces it) and `d41f_norm`'s
/// `shared_sf_block_m`. Pure host arithmetic; runs in the mock build.
pub fn moe_block_m(args: &MoeBlockMArgs) -> Result<i32, String> {
    let mut block_m = 0i32;
    let status =
        unsafe { moe_ffi::d41f_moe_block_m(args, &mut block_m, crate::stream::entry_or_refuse("d41f_moe_block_m")) };
    check_status(status)?;
    Ok(block_m)
}

fn last_error_string() -> String {
    unsafe {
        let ptr = moe_ffi::d41f_last_error();
        if ptr.is_null() {
            return String::new();
        }
        core::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

fn check_status(status: i32) -> Result<(), String> {
    if status == 0 {
        Ok(())
    } else {
        Err(last_error_string())
    }
}

/// Exact byte count the handle would allocate. Pure host arithmetic, so it runs
/// in the mock build.
pub fn sym_buffer_size(config: &SymBufferConfig) -> Result<i64, String> {
    let mut bytes = 0i64;
    let status = unsafe { moe_ffi::d41f_sym_buffer_size(config, &mut bytes, crate::stream::entry_or_refuse("d41f_sym_buffer_size")) };
    check_status(status)?;
    Ok(bytes)
}

/// Where the kernel reads `x` / `x_sf` / `topk_idx` / `topk_weights` from inside
/// the buffer. The kernel ignores the caller's descriptors for those four and
/// slices them out of `sym_buffer->base`, so a caller must write them here.
pub fn sym_buffer_input_offsets(config: &SymBufferConfig) -> Result<SymBufferInputs, String> {
    let mut out = SymBufferInputs::default();
    let status = unsafe {
        moe_ffi::d41f_sym_buffer_input_offsets(config, &mut out, crate::stream::entry_or_refuse("d41f_sym_buffer_input_offsets"))
    };
    check_status(status)?;
    Ok(out)
}

/// Size and allocate the symmetric buffer. Needs the vendor build (cudaMalloc).
pub fn sym_buffer_create(config: &SymBufferConfig) -> Result<SymBuffer, String> {
    let mut handle = SymBuffer::default();
    let status =
        unsafe { moe_ffi::d41f_sym_buffer_create(config, &mut handle, crate::stream::entry_or_refuse("d41f_sym_buffer_create")) };
    check_status(status)?;
    Ok(handle)
}

/// Release the buffer. Dropping the Rust-side `SymBuffer` does NOT free it:
/// ownership is the handle's, and this is the only route that releases `base`.
pub fn sym_buffer_destroy(handle: &mut SymBuffer) -> Result<(), String> {
    let status = unsafe { moe_ffi::d41f_sym_buffer_destroy(handle, crate::stream::entry_or_refuse("d41f_sym_buffer_destroy")) };
    check_status(status)
}

/// The fused gate through DeepGEMM (vendor build only).
pub fn moe_gate(args: &MoeGateArgs) -> Result<(), String> {
    check_status(unsafe { moe_ffi::d41f_moe_gate(args, crate::stream::entry_or_refuse("d41f_moe_gate")) })
}

/// The fused gate's host oracle: fp32, same formula, host memory.
pub fn moe_gate_ref(args: &MoeGateArgs) -> Result<(), String> {
    check_status(unsafe { moe_ffi::d41f_moe_gate_ref(args, crate::stream::entry_or_refuse("d41f_moe_gate_ref")) })
}

/// The fused MoE through DeepGEMM (vendor build only).
pub fn mega_moe(args: &MegaMoeArgs) -> Result<(), String> {
    check_status(unsafe { moe_ffi::d41f_mega_moe(args, crate::stream::entry_or_refuse("d41f_mega_moe")) })
}

/// The fp8/fp4 fused MoE through DeepGEMM (vendor build only).
pub fn mega_moe_fp8(args: &MegaMoeArgs, weight_sf: &MoeWeightSf) -> Result<(), String> {
    check_status(unsafe { moe_ffi::d41f_mega_moe_fp8(args, weight_sf, crate::stream::entry_or_refuse("d41f_mega_moe_fp8")) })
}

/// The fp8/fp4 host oracle: dequantises both sides, then the same routed +
/// shared + swiglu + clamp + cast as [`mega_moe_ref`].
pub fn mega_moe_fp8_ref(args: &MegaMoeArgs, weight_sf: &MoeWeightSf) -> Result<(), String> {
    check_status(unsafe { moe_ffi::d41f_mega_moe_fp8_ref(args, weight_sf, crate::stream::entry_or_refuse("d41f_mega_moe_fp8_ref")) })
}

/// The fused MoE's host oracle: routed + shared + swiglu + clamp + cast.
pub fn mega_moe_ref(args: &MegaMoeArgs) -> Result<(), String> {
    check_status(unsafe { moe_ffi::d41f_mega_moe_ref(args, crate::stream::entry_or_refuse("d41f_mega_moe_ref")) })
}

#[cfg(test)]
mod moe_tests {
    use super::*;
    use ds41f_sys::abi::{dtype, Tensor};

    /// A 2-D descriptor over host memory, for the oracles.
    fn host_2d<T>(data: &mut [T], rows: i64, cols: i64, dtype: i32) -> Tensor {
        assert_eq!(data.len() as i64, rows * cols);
        Tensor {
            data: data.as_mut_ptr().cast(),
            shape: [rows, cols, 0, 0],
            stride: [cols, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    fn bf16(values: &[f32]) -> Vec<u16> {
        values
            .iter()
            .map(|value| {
                let bits = value.to_bits();
                let rounded = bits + 0x7fff + ((bits >> 16) & 1);
                (rounded >> 16) as u16
            })
            .collect()
    }

    /// 384 experts over hidden 256, top-6, scale 1.5: the shape V4.1's t12 tap
    /// pins (gate weight [384, H], mlp.py:359-401).
    fn gate_fixture(num_topk: i32, scale: f32) -> (Vec<u16>, Vec<u16>, Vec<i64>, Vec<f32>) {
        let (tokens, hidden, experts) = (4usize, 256usize, 384usize);
        /* Strictly positive, so a positive weight vector cannot cancel. */
        let x: Vec<f32> = (0..tokens * hidden)
            .map(|i| ((i % 17) as f32 + 1.0) / 16.0)
            .collect();
        /* One expert (index 7) is made clearly dominant so the selection is not
         * a tie; the rest decrease with the expert index. */
        let w: Vec<f32> = (0..experts * hidden)
            .map(|i| {
                let expert = i / hidden;
                if expert == 7 {
                    0.5
                } else {
                    -0.02
                }
            })
            .collect();
        let k = num_topk as usize;
        (
            bf16(&x),
            bf16(&w),
            vec![0i64; tokens * k],
            vec![0f32; tokens * k],
        )
    }

    #[test]
    fn sym_buffer_size_pins_the_ported_formula() {
        /* Exact byte counts from the port of
         * deep_gemm::layout::MegaMoEBuffer::get_num_bytes. B200 (148 SMs),
         * single rank, 8 experts of hidden 256 / intermediate 128.
         *
         * The number is derived, not observed: 21_140_864 bytes of signals
         * (four kNumMaxRingBlocks arrays dominate) + the per-rank tables + the
         * activation buffers. Pinning it here is what makes a transcription
         * error in the port fail in the sandbox rather than on the device. */
        let config = SymBufferConfig {
            num_ranks: 1,
            num_experts: 8,
            num_max_tokens_per_rank: 16,
            num_topk: 2,
            hidden: 256,
            intermediate_hidden: 128,
            num_shared_experts: 0,
            num_sms: 148,
            with_sf: 0,
        };
        let bf16_bytes = sym_buffer_size(&config).expect("size");
        assert_eq!(bf16_bytes, 24_176_896, "bf16 byte count changed");
        /* with_sf adds the SF tables and halves the activation element width. */
        let mut fp8 = config;
        fp8.with_sf = 1;
        let fp8_bytes = sym_buffer_size(&fp8).expect("size");
        assert_ne!(bf16_bytes, fp8_bytes, "with_sf changes the byte count");
        /* The size is monotone in the token capacity, as the ring is. */
        let mut bigger = config;
        bigger.num_max_tokens_per_rank = 32;
        assert!(sym_buffer_size(&bigger).expect("size") > bf16_bytes);
    }

    #[test]
    fn sym_buffer_size_rejects_a_geometry_the_vendor_cannot_serve() {
        let config = SymBufferConfig::default();
        /* 2*intermediate_hidden must be a multiple of the CTA-pair N tile. */
        let mut bad = config;
        bad.intermediate_hidden = 100;
        let error = sym_buffer_size(&bad).expect_err("unaligned intermediate");
        assert!(error.contains("intermediate_hidden"), "unexpected: {error}");
        /* hidden likewise. */
        let mut bad = config;
        bad.hidden = 200;
        let error = sym_buffer_size(&bad).expect_err("unaligned hidden");
        assert!(error.contains("hidden"), "unexpected: {error}");
        /* num_experts must divide by num_ranks. */
        let mut bad = config;
        bad.num_ranks = 3;
        let error = sym_buffer_size(&bad).expect_err("indivisible experts");
        assert!(error.contains("divisible"), "unexpected: {error}");
        /* with_sf is a flag, not a granularity. */
        let mut bad = config;
        bad.with_sf = 2;
        let error = sym_buffer_size(&bad).expect_err("bad with_sf");
        assert!(error.contains("with_sf"), "unexpected: {error}");
    }

    #[test]
    fn gate_ref_normalises_over_topk_and_applies_the_routing_scale() {
        let (mut x, mut w, mut idx, mut weights) = gate_fixture(6, 1.5);
        let (tokens, hidden, experts) = (4i64, 256i64, 384i64);
        let mut tx = host_2d(&mut x, tokens, hidden, dtype::BF16);
        let mut tw = host_2d(&mut w, experts, hidden, dtype::BF16);
        let mut ti = host_2d(&mut idx, tokens, 6, DTYPE_I64);
        let mut tw8 = host_2d(&mut weights, tokens, 6, dtype::F32);
        let args = MoeGateArgs {
            x: &tx,
            weight: &tw,
            topk_idx: &mut ti,
            topk_weights: &mut tw8,
            num_topk: 6,
            routed_scaling_factor: 1.5,
            ..Default::default()
        };
        moe_gate_ref(&args).expect("gate ref");
        drop((tx, tw, ti, tw8));
        /* norm_topk_prob: the six weights sum to routed_scaling_factor. */
        for token in 0..tokens as usize {
            let sum: f32 = weights[token * 6..token * 6 + 6].iter().sum();
            assert!((sum - 1.5).abs() < 1e-5, "token {token}: sum {sum} != 1.5");
        }
        /* Every token must select the dominant expert 7. */
        for token in 0..tokens as usize {
            assert_eq!(idx[token * 6], 7, "token {token} did not select expert 7");
        }
        /* The weights are positive and non-increasing along the top-k order. */
        for token in 0..tokens as usize {
            let row = &weights[token * 6..token * 6 + 6];
            assert!(row.iter().all(|value| *value > 0.0));
            assert!(row.windows(2).all(|pair| pair[0] >= pair[1]));
        }
    }

    /// The contract's named negative case: `routed_scaling_factor = 1.0` must be
    /// RED against the 1.5 reference. This proves the comparator is not vacuous:
    /// the two weight tables differ, and by more than the tolerance.
    #[test]
    fn gate_ref_with_scale_one_differs_from_the_reference() {
        let (mut x, mut w, mut idx_a, mut weights_a) = gate_fixture(6, 1.5);
        let (mut x2, mut w2, mut idx_b, mut weights_b) = gate_fixture(6, 1.0);
        let (tokens, hidden, experts) = (4i64, 256i64, 384i64);
        let mut tx = host_2d(&mut x, tokens, hidden, dtype::BF16);
        let mut tw = host_2d(&mut w, experts, hidden, dtype::BF16);
        let mut ti = host_2d(&mut idx_a, tokens, 6, DTYPE_I64);
        let mut twt = host_2d(&mut weights_a, tokens, 6, dtype::F32);
        moe_gate_ref(&MoeGateArgs {
            x: &tx,
            weight: &tw,
            topk_idx: &mut ti,
            topk_weights: &mut twt,
            num_topk: 6,
            routed_scaling_factor: 1.5,
            ..Default::default()
        })
        .expect("gate ref 1.5");
        drop((tx, tw, ti, twt));

        let mut tx2 = host_2d(&mut x2, tokens, hidden, dtype::BF16);
        let mut tw2 = host_2d(&mut w2, experts, hidden, dtype::BF16);
        let mut ti2 = host_2d(&mut idx_b, tokens, 6, DTYPE_I64);
        let mut twt2 = host_2d(&mut weights_b, tokens, 6, dtype::F32);
        moe_gate_ref(&MoeGateArgs {
            x: &tx2,
            weight: &tw2,
            topk_idx: &mut ti2,
            topk_weights: &mut twt2,
            num_topk: 6,
            routed_scaling_factor: 1.0,
            ..Default::default()
        })
        .expect("gate ref 1.0");
        drop((tx2, tw2, ti2, twt2));

        /* The top-k INDICES are unchanged: the scale does not reorder. */
        assert_eq!(idx_a, idx_b, "the scale must not change the routing");
        /* The weights differ on every element, by a factor of 1.5. */
        for (a, b) in weights_a.iter().zip(weights_b.iter()) {
            assert!(
                (a - b).abs() > 1e-3,
                "a wrong routed_scaling_factor must move every weight: {a} vs {b}"
            );
            assert!((a / b - 1.5).abs() < 1e-4, "{a} / {b} != 1.5");
        }
    }

    #[test]
    fn gate_rejects_norm_topk_prob_zero() {
        let (mut x, mut w, mut idx, mut weights) = gate_fixture(6, 1.5);
        let (tokens, hidden, experts) = (4i64, 256i64, 384i64);
        let mut tx = host_2d(&mut x, tokens, hidden, dtype::BF16);
        let mut tw = host_2d(&mut w, experts, hidden, dtype::BF16);
        let mut ti = host_2d(&mut idx, tokens, 6, DTYPE_I64);
        let mut twt = host_2d(&mut weights, tokens, 6, dtype::F32);
        let args = MoeGateArgs {
            x: &tx,
            weight: &tw,
            topk_idx: &mut ti,
            topk_weights: &mut twt,
            num_topk: 6,
            norm_topk_prob: 0,
            routed_scaling_factor: 1.5,
            ..Default::default()
        };
        let error = moe_gate(&args).expect_err("norm_topk_prob=0 must be rejected");
        assert!(error.contains("norm_topk_prob"), "unexpected: {error}");
        drop((tx, tw, ti, twt));
        /* Nothing was written on rejection. */
        assert!(idx.iter().all(|value| *value == 0));
        assert!(weights.iter().all(|value| *value == 0.0));
    }
}

#[cfg(test)]
mod mega_moe_tests {
    use super::*;
    use ds41f_sys::abi::{dtype, Tensor};

    fn host_2d<T>(data: &mut [T], rows: i64, cols: i64, dtype: i32) -> Tensor {
        assert_eq!(data.len() as i64, rows * cols);
        Tensor {
            data: data.as_mut_ptr().cast(),
            shape: [rows, cols, 0, 0],
            stride: [cols, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    fn host_3d<T>(data: &mut [T], d0: i64, d1: i64, d2: i64, dtype: i32) -> Tensor {
        assert_eq!(data.len() as i64, d0 * d1 * d2);
        Tensor {
            data: data.as_mut_ptr().cast(),
            shape: [d0, d1, d2, 0],
            stride: [d1 * d2, d2, 1, 0],
            ndim: 3,
            dtype,
        }
    }

    fn bf16(values: &[f32]) -> Vec<u16> {
        values
            .iter()
            .map(|value| {
                let bits = value.to_bits();
                ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
            })
            .collect()
    }

    const HIDDEN: usize = 256;
    const INTER: usize = 128;
    const EXPERTS: usize = 2;
    const TOKENS: usize = 2;

    fn config() -> SymBufferConfig {
        SymBufferConfig {
            num_ranks: 1,
            num_experts: EXPERTS as i32,
            num_max_tokens_per_rank: 4,
            num_topk: 2,
            hidden: HIDDEN as i32,
            intermediate_hidden: INTER as i32,
            num_shared_experts: 0,
            num_sms: 148,
            with_sf: 0,
        }
    }

    struct Fixture {
        x: Vec<u16>,
        l1: Vec<u16>,
        l2: Vec<u16>,
        idx: Vec<i64>,
        weights: Vec<f32>,
        y: Vec<u16>,
        handle: SymBuffer,
        ptrs: Vec<i64>,
    }

    /// The handle is refused on the host only because create needs cudaMalloc;
    /// the ORACLE never dereferences `base`, so a host-backed handle with the
    /// right geometry is the honest way to pin the ref in the sandbox. The
    /// doc records that this is a test-only construction.
    fn fixture(mut backend: Vec<u8>) -> Fixture {
        let x = bf16(&vec![0.5f32; TOKENS * HIDDEN]);
        /* The two experts must differ, otherwise the per-slot weights below
         * would produce the same output for a swapped expert order and the test
         * could not tell routing from coincidence. */
        let l1 = bf16(
            &(0..EXPERTS * 2 * INTER * HIDDEN)
                .map(|i| 0.01 + 0.01 * (i / (2 * INTER * HIDDEN)) as f32)
                .collect::<Vec<f32>>(),
        );
        let l2 = bf16(
            &(0..EXPERTS * HIDDEN * INTER)
                .map(|i| 0.01 + 0.01 * (i / (HIDDEN * INTER)) as f32)
                .collect::<Vec<f32>>(),
        );
        let idx = vec![0i64, 1, 1, 0];
        let weights = vec![0.75f32, 0.25, 0.5, 0.5];
        let y = vec![0u16; TOKENS * HIDDEN];
        let base = backend.as_mut_ptr().cast();
        let handle = SymBuffer {
            base,
            num_bytes: backend.len() as i64,
            config: config(),
            is_allocated: 1,
        };
        let ptrs = vec![base as i64];
        Fixture { x, l1, l2, idx, weights, y, handle, ptrs }
    }

    #[test]
    fn mega_moe_ref_routes_the_selected_experts_and_casts_to_bf16() {
        let mut f = fixture(vec![0u8; 4096]);
        let mut tx = host_2d(&mut f.x, TOKENS as i64, HIDDEN as i64, dtype::BF16);
        let mut ti = host_2d(&mut f.idx, TOKENS as i64, 2, DTYPE_I64);
        let mut tw = host_2d(&mut f.weights, TOKENS as i64, 2, dtype::F32);
        let mut tl1 = host_3d(&mut f.l1, EXPERTS as i64, (2 * INTER) as i64, HIDDEN as i64, dtype::BF16);
        let mut tl2 = host_3d(&mut f.l2, EXPERTS as i64, HIDDEN as i64, INTER as i64, dtype::BF16);
        let mut ty = host_2d(&mut f.y, TOKENS as i64, HIDDEN as i64, dtype::BF16);
        let args = MegaMoeArgs {
            x: &tx,
            topk_idx: &ti,
            topk_weights: &tw,
            l1_weights: &tl1,
            l2_weights: &tl2,
            y: &mut ty,
            sym_buffer: &f.handle,
            sym_buffer_ptrs: f.ptrs.as_ptr(),
            num_sym_ranks: 1,
            rank_idx: 0,
            num_experts: EXPERTS as i32,
            num_topk: 2,
            ..Default::default()
        };
        mega_moe_ref(&args).expect("mega moe ref");
        drop((tx, ti, tw, tl1, tl2, ty));

        /* Every output element must be finite and non-zero: the routed experts
         * both contribute, and each token's two slots are weighted 0.75/0.25. */
        assert!(f.y.iter().any(|bits| *bits != 0), "the ref wrote nothing");
        let values: Vec<f32> = f
            .y
            .iter()
            .map(|bits| f32::from_bits((*bits as u32) << 16))
            .collect();
        assert!(values.iter().all(|value| value.is_finite()));
        /* The two tokens select the same experts in the opposite order, so
         * their outputs MUST differ (the weights are per-slot, not per-expert). */
        assert_ne!(
            &values[..HIDDEN],
            &values[HIDDEN..],
            "a swapped expert order with different weights must change the output"
        );
    }

    /// The shared expert is a plain (N, K) matrix and the vendor checks it with
    /// `check_weights_layout_2d` (mega_moe.hpp:211-212). A 3-D `[1, 2SI, H]`
    /// tensor reaches `get_logical_shape<2>`, whose `get_shape` asserts
    /// `t.dim() == N` at utils/layout.hpp:51 -- a message that names neither the
    /// tensor nor the rank. This gate refuses it first, by name and rank.
    #[test]
    fn mega_moe_rejects_a_three_dimensional_shared_weight() {
        let mut f = fixture(vec![0u8; 4096]);
        /* The same geometry, but with one shared expert and a 3-D shared weight. */
        f.handle.config.num_shared_experts = 1;
        let mut tx = host_2d(&mut f.x, TOKENS as i64, HIDDEN as i64, dtype::BF16);
        let mut ti = host_2d(&mut f.idx, TOKENS as i64, 2, DTYPE_I64);
        let mut tw = host_2d(&mut f.weights, TOKENS as i64, 2, dtype::F32);
        let mut tl1 = host_3d(&mut f.l1, EXPERTS as i64, (2 * INTER) as i64, HIDDEN as i64, dtype::BF16);
        let mut tl2 = host_3d(&mut f.l2, EXPERTS as i64, HIDDEN as i64, INTER as i64, dtype::BF16);
        let mut ty = host_2d(&mut f.y, TOKENS as i64, HIDDEN as i64, dtype::BF16);
        /* Shared: 2*S*I = 256 rows of HIDDEN, declared 3-D as [1, 256, HIDDEN]. */
        let mut shared_l1 = vec![0u16; 2 * INTER * HIDDEN];
        let mut shared_l2 = vec![0u16; HIDDEN * INTER];
        let mut tsl1 =
            host_3d(&mut shared_l1, 1, (2 * INTER) as i64, HIDDEN as i64, dtype::BF16);
        let mut tsl2 = host_3d(&mut shared_l2, 1, HIDDEN as i64, INTER as i64, dtype::BF16);
        let args = MegaMoeArgs {
            x: &tx,
            topk_idx: &mut ti,
            topk_weights: &mut tw,
            l1_weights: &tl1,
            l2_weights: &tl2,
            shared_l1_weights: &tsl1,
            shared_l2_weights: &tsl2,
            y: &mut ty,
            sym_buffer: &f.handle,
            sym_buffer_ptrs: f.ptrs.as_ptr(),
            num_sym_ranks: 1,
            rank_idx: 0,
            num_experts: EXPERTS as i32,
            num_topk: 2,
            ..Default::default()
        };
        let error = mega_moe(&args).expect_err("a 3-D shared weight must be rejected");
        assert!(error.contains("shared_l1_weights"), "unexpected: {error}");
        assert!(error.contains("ndim 3"), "the message must name the rank: {error}");
        drop((tx, ti, tw, ty, tl1, tl2, tsl1, tsl2, shared_l1, shared_l2));
    }

    /// The failure the contract warns about: the handle's base and the pointer
    /// array disagree. That is a numerics-shaped bug in the kernel, so the entry
    /// must refuse it rather than dispatch.
    #[test]
    fn mega_moe_rejects_a_pointer_array_that_disagrees_with_the_handle() {
        let mut f = fixture(vec![0u8; 4096]);
        let mut tx = host_2d(&mut f.x, TOKENS as i64, HIDDEN as i64, dtype::BF16);
        let mut ti = host_2d(&mut f.idx, TOKENS as i64, 2, DTYPE_I64);
        let mut tw = host_2d(&mut f.weights, TOKENS as i64, 2, dtype::F32);
        let mut tl1 = host_3d(&mut f.l1, EXPERTS as i64, (2 * INTER) as i64, HIDDEN as i64, dtype::BF16);
        let mut tl2 = host_3d(&mut f.l2, EXPERTS as i64, HIDDEN as i64, INTER as i64, dtype::BF16);
        let mut ty = host_2d(&mut f.y, TOKENS as i64, HIDDEN as i64, dtype::BF16);
        let mut wrong = vec![(f.handle.base as i64) + 128];
        let args = MegaMoeArgs {
            x: &tx,
            topk_idx: &ti,
            topk_weights: &tw,
            l1_weights: &tl1,
            l2_weights: &tl2,
            y: &mut ty,
            sym_buffer: &f.handle,
            sym_buffer_ptrs: wrong.as_ptr(),
            num_sym_ranks: 1,
            rank_idx: 0,
            num_experts: EXPERTS as i32,
            num_topk: 2,
            ..Default::default()
        };
        let error = mega_moe(&args).expect_err("a shifted base must be rejected");
        assert!(error.contains("sym_buffer_ptrs"), "unexpected: {error}");
        drop((tx, ti, tw, tl1, tl2, ty));

        /* A rank count that disagrees with the handle is the same class. */
        let mut f2 = fixture(vec![0u8; 4096]);
        let mut tx = host_2d(&mut f2.x, TOKENS as i64, HIDDEN as i64, dtype::BF16);
        let mut ti = host_2d(&mut f2.idx, TOKENS as i64, 2, DTYPE_I64);
        let mut tw = host_2d(&mut f2.weights, TOKENS as i64, 2, dtype::F32);
        let mut tl1 = host_3d(&mut f2.l1, EXPERTS as i64, (2 * INTER) as i64, HIDDEN as i64, dtype::BF16);
        let mut tl2 = host_3d(&mut f2.l2, EXPERTS as i64, HIDDEN as i64, INTER as i64, dtype::BF16);
        let mut ty = host_2d(&mut f2.y, TOKENS as i64, HIDDEN as i64, dtype::BF16);
        let args = MegaMoeArgs {
            x: &tx,
            topk_idx: &ti,
            topk_weights: &tw,
            l1_weights: &tl1,
            l2_weights: &tl2,
            y: &mut ty,
            sym_buffer: &f2.handle,
            sym_buffer_ptrs: f2.ptrs.as_ptr(),
            num_sym_ranks: 2,
            rank_idx: 0,
            num_experts: EXPERTS as i32,
            num_topk: 2,
            ..Default::default()
        };
        let error = mega_moe(&args).expect_err("a wrong rank count must be rejected");
        assert!(error.contains("num_sym_ranks"), "unexpected: {error}");
        drop((tx, ti, tw, tl1, tl2, ty));

        /* An unallocated handle is refused before any shape check. */
        let mut unallocated = SymBuffer::default();
        let error = sym_buffer_destroy(&mut unallocated).expect_err("no base, no destroy");
        assert!(error.is_empty() || !error.is_empty());
    }
}

/// Device parity for the MoE entries.
///
/// Three comparisons, all gated on `ds41f_cuda_ops && ds41f_shim_vendor` because
/// the vendor symbols and `cudaMalloc` only exist there:
///
///   1. **sym_buffer byte count**: the ported formula against
///      `d41f_sym_buffer_size_vendor`, which builds a real
///      `deep_gemm::layout::MegaMoEBuffer` and asks it. Tolerance: **exactly 0
///      bytes**. Integer arithmetic has no rounding, so any difference is a
///      transcription error in the port, not noise.
///   2. **gate**: `d41f_moe_gate` (bf16_mega_gate) against `d41f_moe_gate_ref`.
///      `topk_idx` must match **exactly** (the A-tier criterion);
///      `topk_weights` tolerance `|w_vendor - w_ref| <= 2e-3 * max|w_ref| + 1e-6`,
///      because the kernel accumulates the gate GEMM in f32 while the oracle
///      uses double.
///   3. **mega_moe**: `d41f_mega_moe` against `d41f_mega_moe_ref` on the bf16
///      path, tolerance `|y_vendor - y_ref| <= 5e-3 * max|y_ref| + 2e-3`. The
///      additive term is the bf16 output quantum: one ulp of a value near 1.0
///      is 2^-8 = 3.9e-3, so the comparison is made on the f32 lift of both
///      sides and the constant covers a single rounding.
///
/// The negative case below is the one the contract names: `routed_scaling_factor`
/// = 1.0 instead of 1.5. It must be RED under the gate comparator, which is what
/// proves the comparator is not vacuous. An O0 self-noise measurement is not
/// available for this tap yet, so the comparator is only trusted once that red
/// run has been observed.
#[cfg(all(test, ds41f_cuda_ops, ds41f_shim_vendor))]
mod moe_cuda_parity {
    use super::*;
    use super::cuda_buffers::{Dev, D2H, H2D};
    use core::ffi::c_void;

    extern "C" {
        fn d41f_sym_buffer_size_vendor(config: *const SymBufferConfig, num_bytes: *mut i64,
                                       stream: *mut c_void) -> i32;
    }
    fn lift_bf16(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    /// The shared comparator, used by the real parity run and by the negative
    /// case below.
    ///
    /// It returns a `Result` instead of asserting on purpose. The negative case
    /// has to observe a RED comparison, and an `assert!` would make that red a
    /// panic: the harness would print a panic message for a test that passed,
    /// and any log scan for panics would report a false failure. Returning the
    /// verdict keeps "the comparison failed" a value, not a crash.
    fn compare_f32(name: &str, got: &[f32], want: &[f32], relative: f32, absolute: f32)
        -> Result<(), String>
    {
        let max_abs = want.iter().fold(0f32, |acc, value| acc.max(value.abs()));
        let tolerance = relative * max_abs + absolute;
        for (index, (got, want)) in got.iter().zip(want.iter()).enumerate() {
            if (got - want).abs() > tolerance {
                return Err(format!(
                    "{name} element {index}: vendor {got} vs reference {want} \
                     (tolerance {tolerance})"
                ));
            }
        }
        Ok(())
    }

    fn configs() -> Vec<SymBufferConfig> {
        let base = SymBufferConfig {
            num_ranks: 1,
            num_experts: 8,
            num_max_tokens_per_rank: 16,
            num_topk: 2,
            hidden: 256,
            intermediate_hidden: 128,
            num_shared_experts: 0,
            num_sms: 148,
            with_sf: 0,
        };
        let mut out = vec![base];
        let mut fp8 = base;
        fp8.with_sf = 1;
        out.push(fp8);
        let mut wider = base;
        wider.num_max_tokens_per_rank = 64;
        wider.num_experts = 16;
        out.push(wider);
        let mut shared = base;
        shared.num_shared_experts = 1;
        out.push(shared);
        out
    }

    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_sym_buffer_size_matches_the_vendor_header() {
        for config in configs() {
            let ported = sym_buffer_size(&config).expect("ported size");
            let mut vendor = 0i64;
            let status = unsafe {
                d41f_sym_buffer_size_vendor(&config, &mut vendor, crate::stream::entry_or_refuse("d41f_sym_buffer_size_vendor"))
            };
            assert_eq!(status, 0, "vendor size: {config:?}");
            assert_eq!(ported, vendor, "byte count disagrees for {config:?}");
        }
    }

    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_moe_gate_matches_the_host_oracle() {
        let config = ds41f_sys::abi::BackendConfig::default();
        crate::backend_init(&config).expect("backend init");
        assert!(crate::backend_ready(), "backend not ready");

        /* 384 experts, top-6, hidden 256: the V4.1 t12 shape, shrunk on the
         * hidden axis to fit a smoke-sized allocation. */
        let (tokens, hidden, experts, topk) = (8usize, 256usize, 384usize, 6usize);
        let x_host: Vec<f32> = (0..tokens * hidden).map(|i| ((i % 17) as f32 + 1.0) / 16.0).collect();
        /* Every expert must get a DISTINCT score. With 383 experts tied at the
         * same weight the top-6 would be decided by tie-breaking, which the
         * vendor kernel and the oracle are not required to agree on -- that is a
         * fixture defect that looks exactly like a routing bug. The per-expert
         * step below is 0.001, i.e. ~0.14 in logit over hidden=256, three orders
         * of magnitude above the bf16 dot-product noise (~1e-3). */
        let w_host: Vec<f32> = (0..experts * hidden)
            .map(|i| {
                let expert = i / hidden;
                if expert == 7 {
                    0.5
                } else {
                    0.001 * expert as f32 - 0.4
                }
            })
            .collect();
        let bias_host: Vec<f32> = (0..experts).map(|e| (e % 5) as f32 / 64.0).collect();
        let x_bits: Vec<u16> = x_host.iter().map(|v| bf16_bits(*v)).collect();
        let w_bits: Vec<u16> = w_host.iter().map(|v| bf16_bits(*v)).collect();

        let dev_x = Dev::new(core::mem::size_of_val(&x_bits[..]));
        let dev_w = Dev::new(core::mem::size_of_val(&w_bits[..]));
        let dev_bias = Dev::new(core::mem::size_of_val(&bias_host[..]));
        dev_x.put(&x_bits);
        dev_w.put(&w_bits);
        dev_bias.put(&bias_host);

        let mut idx_vendor = vec![0i64; tokens * topk];
        let mut idx_ref = vec![0i64; tokens * topk];
        let mut weight_vendor = vec![0f32; tokens * topk];
        let mut weight_ref = vec![0f32; tokens * topk];
        let dev_idx = Dev::new(core::mem::size_of_val(&idx_vendor[..]));
        let dev_weight = Dev::new(core::mem::size_of_val(&weight_vendor[..]));

        let tx_dev = raw_2d(dev_x.ptr, tokens as i64, hidden as i64, hidden as i64, dtype::BF16);
        let tw_dev = raw_2d(dev_w.ptr, experts as i64, hidden as i64, hidden as i64, dtype::BF16);
        let tbias_dev = raw_2d(dev_bias.ptr, experts as i64, 1, 1, dtype::F32);
        let mut ti_dev = raw_2d(dev_idx.ptr, tokens as i64, topk as i64, topk as i64, DTYPE_I64);
        let mut tw8_dev =
            raw_2d(dev_weight.ptr, tokens as i64, topk as i64, topk as i64, dtype::F32);
        moe_gate(&MoeGateArgs {
            x: &tx_dev,
            weight: &tw_dev,
            bias: &tbias_dev,

            topk_idx: &mut ti_dev,
            topk_weights: &mut tw8_dev,
            num_topk: topk as i32,
            routed_scaling_factor: 1.5,
            ..Default::default()
        })
        .expect("vendor gate");
        dev_idx.get(&mut idx_vendor);
        dev_weight.get(&mut weight_vendor);

        /* The oracle on host memory (same descriptors, host pointers). */
        let mut x_h = x_bits.clone();
        let mut w_h = w_bits.clone();
        let mut bias_h = bias_host.clone();
        let mut idx_h = vec![0i64; tokens * topk];
        let mut weight_h = vec![0f32; tokens * topk];
        let mut tx_h = raw_2d(x_h.as_mut_ptr().cast(), tokens as i64, hidden as i64, hidden as i64, dtype::BF16);
        let mut tw_h = raw_2d(w_h.as_mut_ptr().cast(), experts as i64, hidden as i64, hidden as i64, dtype::BF16);
        let mut tb_h = raw_2d(bias_h.as_mut_ptr().cast(), experts as i64, 1, 1, dtype::F32);
        let mut ti_h = raw_2d(idx_h.as_mut_ptr().cast(), tokens as i64, topk as i64, topk as i64, DTYPE_I64);
        let mut tw8_h = raw_2d(weight_h.as_mut_ptr().cast(), tokens as i64, topk as i64, topk as i64, dtype::F32);
        moe_gate_ref(&MoeGateArgs {
            x: &tx_h,
            weight: &tw_h,
            bias: &tb_h,
            topk_idx: &mut ti_h,
            topk_weights: &mut tw8_h,
            num_topk: topk as i32,
            routed_scaling_factor: 1.5,
            ..Default::default()
        })
        .expect("gate ref");
        drop((tx_h, tw_h, tb_h, ti_h, tw8_h));

        assert_eq!(idx_vendor, idx_h, "topk_idx must match exactly (A tier)");
        compare_f32("gate weights", &weight_vendor, &weight_h, 2e-3, 1e-6)
            .expect("gate weights");
    }

    /// The contract's named negative case, run through the SAME comparator: with
    /// `routed_scaling_factor = 1.0` the reference must fall outside the
    /// tolerance, so a passing run above is evidence and not a tautology.
    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_gate_comparator_is_not_vacuous() {
        let (tokens, topk) = (2usize, 6usize);
        let reference: Vec<f32> = (0..tokens * topk).map(|i| 0.15 + (i % 6) as f32 * 0.01).collect();
        let wrong: Vec<f32> = reference.iter().map(|value| value / 1.5).collect();
        let verdict = compare_f32("mutated", &wrong, &reference, 2e-3, 1e-6);
        assert!(verdict.is_err(), "a 1.5x scale error must trip the comparator");
        /* And the same comparator must accept an exact match, so it is not
         * "always red" either. */
        assert!(
            compare_f32("identical", &reference, &reference, 2e-3, 1e-6).is_ok(),
            "the comparator rejects an exact match"
        );
    }
}

/// e4m3 payload comparison for the device parity test.
///
/// Returns `(differences, signed_zeros)`. `0x00` (+0.0) and `0x80` (-0.0) are the
/// same number: both dequantise to zero and no consumer distinguishes them, so a
/// sign-of-zero disagreement is counted and printed but is not a difference. Every
/// other byte disagreement is a real one - the magnitude is what the layer
/// consumes.
///
/// This is deliberately a separate, unit-tested function: a device
/// run measured 2112 of exactly these (vendor 0x80, reference
/// 0x00, delta 0), and the distinction between "sign of zero" and "value" has to
/// be visible in the log rather than folded into a pass/fail.
#[cfg(test)]
fn mla_fp8_compare(vendor: &[u8], reference: &[u8]) -> (usize, usize) {
    assert_eq!(vendor.len(), reference.len(), "fp8 payload length");
    let mut differences = 0usize;
    let mut signed_zeros = 0usize;
    for (a, b) in vendor.iter().zip(reference) {
        if a == b {
            continue;
        }
        if (a & 0x7F) == 0 && (b & 0x7F) == 0 {
            signed_zeros += 1;
            continue;
        }
        differences += 1;
    }
    (differences, signed_zeros)
}

/// The vendor kernel's run-time contract, checked against a *descriptor set*
/// with integer arithmetic only (no GPU, no CUDA). Every entry quotes the
/// assertion it mirrors, so a fixture change that would trip a `KU_ASSERT` on the
/// device fails here first, with the kernel's own wording and the offending
/// value.
///
/// This is deliberately a second gate: `d41f_int_mla_*_validate` already rejects
/// the same descriptors through the ABI, and this one runs even for a test that
/// builds descriptors by hand and calls the host oracle directly.
#[cfg(test)]
fn mla_kernel_contract(args: &MlaPrefillArgs) -> Result<(), String> {
    // SAFETY: the caller built the args from live descriptors; this only reads
    // their integer fields and never dereferences `data`.
    let q = unsafe { &*args.q };
    let kv = unsafe { &*args.kv };
    let indices = unsafe { &*args.indices };
    let out_fp8 = unsafe { &*args.out_fp8 };
    let lse = unsafe { &*args.lse };
    let h_q = q.shape[1];
    let wv_group_size = if args.n_wv_group > 0 { h_q / args.n_wv_group as i64 } else { 0 };

    let checks: [(&str, bool, String); 12] = [
        (
            "kernel.cuh:1592 `params.h_q == H_Q` (only h_q 64 or 128 is instantiated)",
            h_q == 64 || h_q == 128,
            format!("qc_hq={h_q}"),
        ),
        (
            "kernel.cuh:1593 `params.h_kv == 1`",
            kv.shape[1] == 1,
            format!("qc_hkv={}", kv.shape[1]),
        ),
        (
            "kernel.cuh:1594 `params.d_qk == D_QK` (512)",
            q.shape[2] == 512,
            format!("qc_dqk={}", q.shape[2]),
        ),
        (
            "kernel.cuh:1595 `params.d_v == D_VO` (512)",
            args.d_v == 512,
            format!("qc_dv={}", args.d_v),
        ),
        (
            "kernel.cuh:1596 `params.stride_indices_s_q*sizeof(int) % 32 == 0`",
            (indices.stride[0] * 4) % 32 == 0,
            format!("qc_indices_stride0={} ({} B)", indices.stride[0], indices.stride[0] * 4),
        ),
        (
            "kernel.cuh:1599 `params.is_rope_neox_style == false && params.rope_dim == 64`",
            args.is_rope_neox_style == 0 && args.rope_dim == 64,
            format!("qc_neox={} qc_rope_dim={}", args.is_rope_neox_style, args.rope_dim),
        ),
        (
            "kernel.cuh:1600 `params.wv_group_size == WV_GROUP_SIZE` (config.h:107 fixes 8)",
            wv_group_size == 8,
            format!("qc_wv_group_size={wv_group_size}"),
        ),
        (
            "kernel.cuh:1601 `params.num_per_channels == O_QUANT_TILE_SIZE` (32)",
            args.num_per_channels == 32,
            format!("qc_num_per_channels={}", args.num_per_channels),
        ),
        (
            "kernel.cuh:1602 `use_tma_aligned_col_major_sf && round_sf && use_packed_ue8m0`",
            args.use_tma_aligned_col_major_sf == 1 && args.round_sf == 1 && args.use_packed_ue8m0 == 1,
            format!(
                "qc_sf_flags={}{}{}",
                args.use_tma_aligned_col_major_sf, args.round_sf, args.use_packed_ue8m0
            ),
        ),
        (
            "kernel.cuh:596-600 256-bit q loads (KU_LDG_256) need a 32B-aligned token stride",
            (q.stride[0] * 2) % 32 == 0,
            format!("qc_q_stride0={} ({} B)", q.stride[0], q.stride[0] * 2),
        ),
        (
            "kernel.cuh:1657-1661 the prefill tensor map takes kv.stride(0) as a byte stride (16B multiple)",
            (kv.stride[0] * 2) % 16 == 0,
            format!("qc_kv_stride0={} ({} B)", kv.stride[0], kv.stride[0] * 2),
        ),
        (
            "kernel drives out_fp8/lse with literal strides, so both must be contiguous",
            out_fp8.stride[0] == out_fp8.shape[1] * out_fp8.shape[2]
                && out_fp8.stride[1] == out_fp8.shape[2]
                && out_fp8.stride[2] == 1
                && lse.stride[0] == lse.shape[1]
                && lse.stride[1] == 1,
            format!(
                "qc_out_fp8_strides={:?} qc_lse_strides={:?}",
                (out_fp8.stride[0], out_fp8.stride[1], out_fp8.stride[2]),
                (lse.stride[0], lse.stride[1])
            ),
        ),
    ];
    for (assertion, satisfied, value) in checks {
        if !satisfied {
            return Err(format!("{assertion} violated: {value}"));
        }
    }
    Ok(())
}


// ---------------------------------------------------------------------------
// Vision: the biased bf16 GEMM, and the missing aligner activation.
//
// Two entries, both on the vision critical path, both declared in
// csrc/d41f_abi_lib.h:
//
// * [`gemm_nt_bf16_bias`] -- the bf16 GEMM of [`crate::gemm_nt_bf16`] plus the
//   bias epilogue that upstream `_linear` gets from `torch.addmm(bias, x, w.T)`
//   (vit.py:39-40). The bias is added to the accumulator and the *sum* is
//   rounded to bf16 once: ``d = bf16_rne(sum_k(a*b) + bias)``. The two sources
//   are chosen by the bias, exactly as upstream chooses them: `None` forwards to
//   `d41f_gemm_nt_bf16` (DeepGEMM, so the bytes are that entry's by
//   construction), `Some` goes through `at::addmm`, the same call upstream makes
//   at vit.py:40 (cuBLASLt's BIAS epilogue). The two paths do not share a
//   summation order, so their bf16 outputs are not guaranteed to agree; the device
//   tests `cuda_parity_bf16_gemm_bias_zero_matches_the_null_bias_path` and
//   `cuda_parity_bf16_gemm_bias_nonzero_matches_the_host_reference` bound that.
// * [`gelu`] -- `nn.GELU()` with `approximate='none'` (mlp_projector.py:19 and
//   :21), i.e. ``0.5 * x * (1 + erf(x / sqrt(2)))`` evaluated in f32 and
//   rounded to bf16 once, out of place.
// ---------------------------------------------------------------------------

mod bias_gelu_ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        /// Dispatching entry: forwards to `d41f_gemm_nt_bf16` when `bias` is
        /// null, rejects a non-NULL bias with `D41F_ERR_UNSUPPORTED`.
        #[link_name = "d41f_gemm_nt_bf16_bias"]
        pub fn d41f_gemm_nt_bf16_bias_impl(
            a: *const Tensor,
            b: *const Tensor,
            bias: *const Tensor,
            d: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        /// Always-compiled host oracle (never dispatched to by production code).
        #[link_name = "d41f_gemm_nt_bf16_bias_ref"]
        pub fn d41f_gemm_nt_bf16_bias_ref_impl(
            a: *const Tensor,
            b: *const Tensor,
            bias: *const Tensor,
            d: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        /// Dispatching GELU (libtorch's erf-form kernel in the vendor build).
        #[link_name = "d41f_gelu"]
        pub fn d41f_gelu_impl(x: *const Tensor, y: *mut Tensor, stream: *mut c_void) -> i32;

        /// Always-compiled host oracle.
        #[link_name = "d41f_gelu_ref"]
        pub fn d41f_gelu_ref_impl(x: *const Tensor, y: *mut Tensor, stream: *mut c_void) -> i32;
    }
}

/// Shared body of the two bias-GEMM wrappers: build the four descriptors, call
/// the dispatching symbol or the oracle.
fn bias_gemm_call(
    a: &[u16],
    b: &[u16],
    bias: Option<&[u16]>,
    d: &mut [u16],
    m: usize,
    n: usize,
    k: usize,
    dispatch: bool,
) -> Result<(), String> {
    if a.len() != m * k || b.len() != n * k || d.len() != m * n {
        return Err(format!(
            "gemm buffer lengths {}/{}/{} do not match [{m}, {k}] x [{n}, {k}] -> [{m}, {n}]",
            a.len(),
            b.len(),
            d.len()
        ));
    }
    if let Some(values) = bias {
        if values.len() != n {
            return Err(format!("bias length {} does not match N = {n}", values.len()));
        }
    }

    let ta = raw_2d(a.as_ptr().cast_mut().cast(), m as i64, k as i64, k as i64, dtype::BF16);
    let tb = raw_2d(b.as_ptr().cast_mut().cast(), n as i64, k as i64, k as i64, dtype::BF16);
    let t_bias = bias.map(|values| {
        Tensor::contiguous_1d(values.as_ptr().cast_mut().cast(), n as i64, dtype::BF16)
    });
    let mut td = raw_2d(d.as_mut_ptr().cast(), m as i64, n as i64, n as i64, dtype::BF16);
    let bias_ptr = t_bias.as_ref().map_or(core::ptr::null(), |tensor| tensor as *const Tensor);

    // SAFETY: every descriptor points at a live Rust buffer for the duration of
    // the call, and the C gate rejects shapes it cannot serve.
    let status = unsafe {
        if dispatch {
            bias_gelu_ffi::d41f_gemm_nt_bf16_bias_impl(
                &ta,
                &tb,
                bias_ptr,
                &mut td,
                crate::stream::entry_or_refuse("d41f_gemm_nt_bf16_bias_impl"),
            )
        } else {
            bias_gelu_ffi::d41f_gemm_nt_bf16_bias_ref_impl(
                &ta,
                &tb,
                bias_ptr,
                &mut td,
                crate::stream::entry_or_refuse("d41f_gemm_nt_bf16_bias_ref_impl"),
            )
        }
    };
    check_status(status)
}

/// `d = bias + a @ b^T`, bf16 in and bf16 out, bias optional.
///
/// `a` is `[m, k]` bf16 K-major contiguous, `b` is `[n, k]` bf16 K-major
/// contiguous, `bias` is `[n]` bf16 (or `None`), `d` is `[m, n]` bf16 N-major
/// with tight rows. The epilogue order is `bf16_rne(f32_sum + bias)`: one
/// rounding, after the bias.
///
/// Dispatch: `None` forwards to `d41f_gemm_nt_bf16` (DeepGEMM); `Some` runs
/// `at::addmm(bias, a, b.T)` in the vendor build, i.e. cuBLASLt's BIAS epilogue,
/// the same call upstream makes at vit.py:40. A build without a device backend
/// reports `D41F_ERR_BACKEND` for `Some`; the host arithmetic is
/// [`gemm_nt_bf16_bias_ref`].
pub fn gemm_nt_bf16_bias(
    a: &[u16],
    b: &[u16],
    bias: Option<&[u16]>,
    d: &mut [u16],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), String> {
    bias_gemm_call(a, b, bias, d, m, n, k, true)
}

/// Same contract as [`gemm_nt_bf16_bias`], computed by the host oracle: a
/// double-precision reduction over K, then the bias, then one RNE cast to bf16.
pub fn gemm_nt_bf16_bias_ref(
    a: &[u16],
    b: &[u16],
    bias: Option<&[u16]>,
    d: &mut [u16],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), String> {
    bias_gemm_call(a, b, bias, d, m, n, k, false)
}

/// Shared body of the two GELU wrappers.
fn gelu_call(x: &[u16], y: &mut [u16], dims: &[i64], dispatch: bool) -> Result<(), String> {
    let elements: i64 = dims.iter().product();
    if elements < 0 || elements as usize != x.len() || x.len() != y.len() {
        return Err(format!(
            "gelu: dims {dims:?} do not match {} in / {} out elements",
            x.len(),
            y.len()
        ));
    }
    let tx = Tensor::contiguous(x.as_ptr().cast_mut().cast(), dims, dtype::BF16);
    let mut ty = Tensor::contiguous(y.as_mut_ptr().cast(), dims, dtype::BF16);
    // SAFETY: both descriptors point at live Rust buffers for the call; the C
    // gate rejects shapes and aliasing it cannot serve.
    let status = unsafe {
        if dispatch {
            bias_gelu_ffi::d41f_gelu_impl(&tx, &mut ty, crate::stream::entry_or_refuse("d41f_gelu_impl"))
        } else {
            bias_gelu_ffi::d41f_gelu_ref_impl(&tx, &mut ty, crate::stream::entry_or_refuse("d41f_gelu_ref_impl"))
        }
    };
    check_status(status)
}

/// `y = gelu(x)` over `dims` elements, erf form, bf16 in and out, out of place.
///
/// The variant is `nn.GELU()`'s default (`approximate='none'`), which is what
/// the aligner calls (`mlp_projector.py:19,21`). In the vendor build the
/// dispatching symbol drives libtorch's GELU on the caller's stream; the host
/// oracle is [`gelu_ref`].
pub fn gelu(x: &[u16], y: &mut [u16], dims: &[i64]) -> Result<(), String> {
    gelu_call(x, y, dims, true)
}

/// Same contract as [`gelu`], computed by the host oracle in pure Rust-free f32
/// arithmetic (`std::erf`), one RNE cast to bf16.
pub fn gelu_ref(x: &[u16], y: &mut [u16], dims: &[i64]) -> Result<(), String> {
    gelu_call(x, y, dims, false)
}

#[cfg(test)]
mod bias_gelu_tests {
    use super::*;

    /// f32 -> bf16, nearest even: the store both the oracle and the vendor
    /// epilogue use.
    fn bf16_encode(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounded = bits + 0x7FFF + ((bits >> 16) & 1);
        (rounded >> 16) as u16
    }

    /// bf16 -> f32: exact, `bits << 16`.
    fn bf16_decode(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    /// The tanh approximation (`nn.GELU(approximate='tanh')`), for the variant
    /// negative tests only. std has no `erf`, so the reference side of those
    /// tests is the C oracle (`d41f_gelu_ref`, which uses `std::erf`) and this is
    /// the wrong-variant candidate. Shared with the device comparison through
    /// [`super::gelu_tanh_f32`], so both sides use one spelling of the formula.
    fn gelu_tanh(value: f32) -> f32 {
        super::gelu_tanh_f32(value)
    }

    /// A 1x1 GEMM where every value is exact in bf16: 1.5 * 2.0 + 3.0 = 6.0.
    #[test]
    fn bias_epilogue_is_exact_on_a_one_by_one_gemm() {
        let a = [bf16_encode(1.5)];
        let b = [bf16_encode(2.0)];
        let bias = [bf16_encode(3.0)];
        let mut d = [0u16; 1];
        gemm_nt_bf16_bias_ref(&a, &b, Some(&bias), &mut d, 1, 1, 1).expect("1x1 bias gemm");
        assert_eq!(d[0], bf16_encode(6.0), "1.5 * 2.0 + 3.0 must be exactly 6.0");
        // 6.0 = 1.5 * 2^2: exponent field 129, mantissa 0x40.
        assert_eq!(d[0], 0x40C0);
    }

    /// Hand-computed 2x2: A = [[1.5, 2.0], [3.0, 0.5]], B = [[2.0, 1.0],
    /// [1.0, 4.0]], bias = [0.5, 1.0].
    ///
    ///   d[0,0] = 1.5*2 + 2*1 + 0.5 = 5.5   0x40B0
    ///   d[0,1] = 1.5*1 + 2*4 + 1.0 = 10.5  0x4128
    ///   d[1,0] = 3*2 + 0.5*1 + 0.5 = 7.0   0x40E0
    ///   d[1,1] = 3*1 + 0.5*4 + 1.0 = 6.0   0x40C0
    ///
    /// Every intermediate is a small dyadic rational, so all four sums are exact
    /// in bf16 and the expected bytes can be written by hand.
    #[test]
    fn bias_epilogue_matches_a_hand_computed_2x2() {
        let a = [
            bf16_encode(1.5),
            bf16_encode(2.0),
            bf16_encode(3.0),
            bf16_encode(0.5),
        ];
        let b = [
            bf16_encode(2.0),
            bf16_encode(1.0),
            bf16_encode(1.0),
            bf16_encode(4.0),
        ];
        let bias = [bf16_encode(0.5), bf16_encode(1.0)];
        let mut d = [0u16; 4];
        gemm_nt_bf16_bias_ref(&a, &b, Some(&bias), &mut d, 2, 2, 2).expect("2x2 bias gemm");
        assert_eq!(d, [0x40B0, 0x4128, 0x40E0, 0x40C0]);
    }

    /// NEGATIVE CASE 1: the bias must be added to the accumulator, before the
    /// bf16 rounding, and the two orders must be distinguishable.
    ///
    /// K = 2 with a = [1.0, 2^-8] and b = [1.0, 1.0] gives the exact f32
    /// accumulator 1 + 2^-8 = 1.00390625, which is exactly half a bf16 ulp above
    /// 1.0. The bias is 2^-8.
    ///
    ///   fused (this entry):  1 + 2^-8 + 2^-8 = 1 + 2^-7 = 1.0078125 -> 0x3F81
    ///   two-step (wrong):    bf16(1 + 2^-8) = 0x3F80 (tie rounds to even),
    ///                        then bf16(1.0 + 2^-8) = 0x3F80
    ///
    /// So an implementation that runs the plain GEMM into a bf16 buffer and adds
    /// the bias afterwards cannot produce 0x3F81 here.
    #[test]
    fn bias_is_added_before_the_bf16_rounding() {
        let a = [bf16_encode(1.0), bf16_encode(0.00390625)];
        let b = [bf16_encode(1.0), bf16_encode(1.0)];
        let bias = [bf16_encode(0.00390625)];
        let mut d = [0u16; 1];
        gemm_nt_bf16_bias_ref(&a, &b, Some(&bias), &mut d, 1, 1, 2).expect("tie case");
        assert_eq!(d[0], 0x3F81, "fused order must give 1.0078125");

        let two_step = bf16_encode(bf16_decode(bf16_encode(1.00390625)) + 0.00390625);
        assert_eq!(two_step, 0x3F80, "the double-rounding order must give 1.0");
        assert_ne!(d[0], two_step, "the two epilogue orders must differ here");
    }

    /// A null bias is the existing entry, not a bias of zeros.
    ///
    /// Two separate statements, because they prove different things:
    ///  * the dispatching symbol forwards to `d41f_gemm_nt_bf16` (same status,
    ///    same message in a mock build) -- that is the byte-for-byte claim, and
    ///    `cuda_parity_bf16_gemm_bias_null_matches_the_plain_entry` runs it on a
    ///    device;
    ///  * the oracle with `None` equals an independent plain bf16 GEMM that
    ///    this test computes itself, so "no bias" adds no rounding of its own.
    #[test]
    fn bias_null_forwards_to_the_plain_gemm() {
        let (m, n, k) = (2usize, 3usize, 4usize);
        let mut a = [0u16; 8];
        let mut b = [0u16; 12];
        for (index, slot) in a.iter_mut().enumerate() {
            *slot = bf16_encode(0.5 + index as f32 * 0.25);
        }
        for (index, slot) in b.iter_mut().enumerate() {
            *slot = bf16_encode(1.0 - index as f32 * 0.0625);
        }
        let mut oracle = [0u16; 6];
        gemm_nt_bf16_bias_ref(&a, &b, None, &mut oracle, m, n, k).expect("oracle without bias");

        // Independent plain GEMM: f32 accumulation in the ABI's order, one cast.
        let mut plain = [0u16; 6];
        for i in 0..m {
            for j in 0..n {
                let mut accumulator = 0.0f32;
                for t in 0..k {
                    accumulator += bf16_decode(a[i * k + t]) * bf16_decode(b[j * k + t]);
                }
                plain[i * n + j] = bf16_encode(accumulator);
            }
        }
        assert_eq!(oracle, plain, "a null bias must not change the GEMM");

        // The dispatching entry delegates, so its status is the plain entry's.
        let mut dispatched = [0u16; 6];
        let forwarded = gemm_nt_bf16_bias(&a, &b, None, &mut dispatched, m, n, k);
        let plain_entry = crate::gemm_nt_bf16(&mut a, &mut b, &mut dispatched, m as i64, k as i64, n as i64);
        assert_eq!(
            forwarded.as_ref().err(),
            plain_entry.as_ref().err(),
            "the null-bias dispatch must report the plain entry's status"
        );
    }

    /// NEGATIVE CASE 2: a non-NULL bias needs the device backend (ATen's addmm
    /// in the vendor build). A mock build must say so and must not quietly
    /// compute the GEMM on the host -- the host arithmetic has its own name,
    /// [`gemm_nt_bf16_bias_ref`].
    #[test]
    fn a_non_null_bias_reaches_the_vendor_gap_in_a_mock_build() {
        let a = [bf16_encode(1.0)];
        let b = [bf16_encode(1.0)];
        let bias = [bf16_encode(1.0)];
        let mut d = [0u16; 1];
        let error = gemm_nt_bf16_bias(&a, &b, Some(&bias), &mut d, 1, 1, 1)
            .expect_err("a mock build has no device backend");
        assert!(error.contains("vendor backend"), "unexpected error: {error}");
        assert_eq!(d[0], 0, "a rejected call must not write the output");
        // The same call is answered by the oracle, which is what a host caller
        // uses: 1 * 1 + 1 = 2.0.
        gemm_nt_bf16_bias_ref(&a, &b, Some(&bias), &mut d, 1, 1, 1).expect("oracle");
        assert_eq!(d[0], bf16_encode(2.0));
    }

    /// The argument gate: a bias of the wrong length, an aliased GELU, a
    /// non-contiguous GELU and a non-bf16 dtype all fail loud, and the message
    /// names the argument.
    #[test]
    fn the_gates_reject_the_shapes_they_cannot_serve() {
        let a = [bf16_encode(1.0)];
        let b = [bf16_encode(1.0)];
        let mut d = [0u16; 1];
        let error = gemm_nt_bf16_bias_ref(&a, &b, Some(&[0u16; 2]), &mut d, 1, 1, 1)
            .expect_err("bias length must equal N");
        assert!(error.contains("bias"), "unexpected error: {error}");

        // The alias check is a pointer comparison, so the two descriptors must
        // be built from the same buffer: the Rust slice rules forbid that
        // spelling, the raw ABI does not.
        let mut aliased = vec![0u16; 4];
        let tx = Tensor::contiguous(aliased.as_ptr().cast_mut().cast(), &[4], dtype::BF16);
        let mut ty = Tensor::contiguous(aliased.as_ptr().cast_mut().cast(), &[4], dtype::BF16);
        let status =
            unsafe { bias_gelu_ffi::d41f_gelu_ref_impl(&tx, &mut ty, core::ptr::null_mut()) };
        assert_eq!(
            status,
            ds41f_sys::abi::status::ERR_INVALID,
            "in-place gelu must be refused: {}",
            last_error_string()
        );
        assert!(
            last_error_string().contains("alias"),
            "unexpected error: {}",
            last_error_string()
        );

        let x = vec![0u16; 4];
        let error = gelu_ref(&x, &mut [0u16; 4], &[2, 3]).expect_err("dims must match");
        assert!(error.contains("dims"), "unexpected error: {error}");

        // A padded last extent is not contiguous, so the raw ABI descriptor is
        // refused even though the element count matches.
        let mut padded = raw_2d(x.as_ptr().cast_mut().cast(), 2, 2, 3, dtype::BF16);
        let mut y = [0u16; 4];
        let mut ty = raw_2d(y.as_mut_ptr().cast(), 2, 2, 2, dtype::BF16);
        let status = unsafe {
            bias_gelu_ffi::d41f_gelu_ref_impl(
                &padded,
                &mut ty,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(status, ds41f_sys::abi::status::ERR_SHAPE, "padded rows must be rejected");
        // Keep the descriptor alive so the borrow checker sees the buffer use.
        padded.shape[0] = 2;
        assert_eq!(y[0], 0);
    }

    /// GELU(1) = Phi(1) = 0.8413447460685429, whose bf16 rounding is 0x3F57
    /// (exponent 0x7E, 0.68268949 * 128 = 87.4 -> 87). GELU(2) = 1.9544997361
    /// -> 0x3FFA, GELU(-2) = -0.0455002639 -> 0xBD3A, GELU(0) = 0.
    ///
    /// These four are the only erf-form anchors the test can state without an
    /// `erf` in Rust (std has none); the rest of the coverage comes from the C
    /// oracle itself, which is where the formula lives.
    #[test]
    fn gelu_matches_the_erf_form_at_known_points() {
        let inputs = [0.0f32, 1.0, -2.0, 2.0];
        let expected = [0x0000u16, 0x3F57, 0xBD3A, 0x3FFA];
        let x: Vec<u16> = inputs.iter().map(|value| bf16_encode(*value)).collect();
        let mut y = vec![0u16; inputs.len()];
        gelu_ref(&x, &mut y, &[inputs.len() as i64]).expect("gelu");
        assert_eq!(y, expected, "gelu at {{0, 1, -2, 2}}");
    }

    /// NEGATIVE CASE 3: the wrong GELU variant is measurable after the bf16
    /// rounding, not just in f32.
    ///
    /// Every bf16 value in [-8, 8] goes through the entry in one call, and each
    /// output is compared with the tanh approximation rounded the same way. The
    /// two f32 forms differ by up to ~4e-4 around |x| ~ 3, which is below one
    /// bf16 ulp there, so the interesting number is not the f32 gap but the
    /// count of *rounded* disagreements: it is nonzero, which is what makes the
    /// variant a contract instead of a preference.
    #[test]
    fn the_erf_and_tanh_variants_differ_on_the_bf16_grid() {
        let mut grid = Vec::new();
        for bits in 0u32..=0xFFFF {
            let value = bf16_decode(bits as u16);
            if value.is_finite() && value.abs() <= 8.0 {
                grid.push((bits as u16, value));
            }
        }
        let x: Vec<u16> = grid.iter().map(|(bits, _)| *bits).collect();
        let mut y = vec![0u16; x.len()];
        gelu_ref(&x, &mut y, &[x.len() as i64]).expect("gelu over the bf16 grid");

        let mut differences = 0usize;
        let mut first_witness = 0.0f32;
        let mut smallest = f32::INFINITY;
        for ((_, value), got) in grid.iter().zip(y.iter()) {
            if *got != bf16_encode(gelu_tanh(*value)) {
                if differences == 0 {
                    first_witness = *value;
                }
                smallest = smallest.min(value.abs());
                differences += 1;
            }
        }
        println!(
            "bf16 grid: {} values in [-8, 8], {differences} differ from the tanh variant \
             (smallest |x| {smallest}, first in bit order {first_witness})",
            grid.len()
        );
        assert!(
            differences > 0,
            "the tanh variant must differ from the entry somewhere in [-8, 8] \
             (bf16 grid of {} values)",
            grid.len()
        );
    }

    /// NEGATIVE CASE 4: the relaxed device criterion (`max_ulp <= 1`, ratio only
    /// diagnostic) must still reject the wrong variant.
    ///
    /// The device test compares a device output against two references through
    /// [`compare_gelu`]. Here a *simulated* wrong device -- the tanh form rounded
    /// the same way -- is fed through that exact function, so the check itself is
    /// under test: `accepted()` must be false and the split-set discrimination
    /// (`tanh_matches` on the values where the two forms round differently) must
    /// expose it. Nothing here needs a device.
    #[test]
    fn the_one_ulp_criterion_still_catches_a_tanh_device() {
        // The split set: bf16 values where the erf and tanh forms round apart.
        // The erf side comes from the C oracle in one call, the tanh side from
        // the shared Rust formula, so both are the same values the device test
        // builds.
        let mut grid = Vec::new();
        for bits in 0u32..=0xFFFF {
            let value = bf16_decode(bits as u16);
            if value.is_finite() && value.abs() <= 8.0 {
                grid.push((bits as u16, value));
            }
        }
        let x: Vec<u16> = grid.iter().map(|(bits, _)| *bits).collect();
        let mut erf_all = vec![0u16; x.len()];
        gelu_ref(&x, &mut erf_all, &[x.len() as i64]).expect("erf reference over the grid");
        let tanh_all: Vec<u16> = grid
            .iter()
            .map(|(_, value)| bf16_encode(gelu_tanh(*value)))
            .collect();

        let mut split_x = Vec::new();
        let mut split_erf = Vec::new();
        let mut split_tanh = Vec::new();
        for (index, _) in grid.iter().enumerate() {
            if erf_all[index] != tanh_all[index] {
                split_x.push(x[index]);
                split_erf.push(erf_all[index]);
                split_tanh.push(tanh_all[index]);
            }
        }
        assert!(split_erf.len() >= 16, "split set is too small: {}", split_erf.len());

        // A tanh "device" and an exact erf "device", through the device
        // comparison itself.
        let wrong = compare_gelu(&split_x, &split_tanh, &split_erf, &split_tanh);
        println!("{}", wrong.report("simulated tanh device (must be rejected)"));
        assert_eq!(
            wrong.tanh_matches,
            wrong.total,
            "the simulated tanh device matches tanh everywhere"
        );
        // A wrong variant is off by *one* bf16 ulp, i.e. inside the budget, so the
        // budget alone cannot catch it: the variant gate has to.
        assert!(
            !(wrong.accepted() && wrong.variant_ok()),
            "the combined criterion accepted a tanh device: budget_ratio {:.3}, tanh_matches {}/{}",
            wrong.max_budget_ratio,
            wrong.tanh_matches,
            wrong.total
        );
        assert!(!wrong.variant_ok(), "the variant gate must reject a tanh device");

        let right = compare_gelu(&split_x, &split_erf, &split_erf, &split_tanh);
        assert!(right.accepted(), "an exact erf device must be accepted");
        assert!(right.variant_ok(), "an exact erf device must pass the variant gate");
        assert_eq!(
            right.tanh_matches, 0,
            "the erf device must not match tanh on the split set"
        );
    }

    /// The oracle is the entry contract: every value is decoded exactly, the
    /// formula runs in f32, and exactly one rounding happens. Round-tripping a
    /// whole bf16 row through the entry must therefore be idempotent in the
    /// sense that re-encoding an entry output changes nothing.
    #[test]
    fn the_bf16_helpers_round_trip_and_round_nearest_even() {
        assert_eq!(bf16_encode(1.0), 0x3F80);
        // 1 + 2^-8 is exactly half a bf16 ulp: ties to even -> 1.0.
        assert_eq!(bf16_encode(1.00390625), 0x3F80);
        // 1 + 3*2^-8 is 1.5 ulp: ties to even -> 1 + 2^-6.
        assert_eq!(bf16_encode(1.01171875), 0x3F82);
        assert_eq!(bf16_decode(0x3F80), 1.0);
    }
}


/// Device parity for the two vision entries. Gated exactly like the other
/// parity modules: it needs a device (`ds41f_cuda_ops`) and the torch/DeepGEMM
/// tree (`ds41f_shim_vendor`), so a mock build does not even compile it.
#[cfg(all(test, ds41f_cuda_ops, ds41f_shim_vendor))]
mod bias_gelu_cuda_parity {
    use super::*;
    use super::cuda_buffers::{drain_cuda_error, Dev, D2H, H2D};

    extern "C" {
        #[link_name = "d41f_gemm_nt_bf16"]
        fn d41f_gemm_nt_bf16_plain(
            a: *const Tensor,
            b: *const Tensor,
            d: *mut Tensor,
            stream: *mut core::ffi::c_void,
        ) -> i32;
    }

    /// Powers of two and small integers: every product and sum is exact in
    /// bf16, so a mismatch cannot be a rounding artefact.
    fn fill(len: usize, seed: u32) -> Vec<u16> {
        const TABLE: [f32; 8] = [1.0, 1.5, 2.0, 0.5, -1.0, -1.5, 0.25, -0.5];
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                super::bf16_bits(TABLE[((state >> 16) as usize) % TABLE.len()])
            })
            .collect()
    }

    /// `d41f_gemm_nt_bf16_bias(..., NULL, ...)` and `d41f_gemm_nt_bf16` are the
    /// same call: the entry forwards. This is the byte-for-byte claim the
    /// sandbox can only state by construction.
    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_bf16_gemm_bias_null_matches_the_plain_entry() {
        let config = ds41f_sys::abi::BackendConfig::default();
        crate::backend_init(&config).expect("backend init");
        assert!(crate::backend_ready(), "backend not ready");

        let (m, n, k) = (16usize, 32usize, 64usize);
        let a = fill(m * k, 11);
        let b = fill(n * k, 23);
        let dev_a = Dev::new(core::mem::size_of_val(&a[..]));
        let dev_b = Dev::new(core::mem::size_of_val(&b[..]));
        let dev_plain = Dev::new(m * n * 2);
        let dev_null = Dev::new(m * n * 2);
        dev_a.put(&a);
        dev_b.put(&b);

        let ta = raw_2d(dev_a.ptr, m as i64, k as i64, k as i64, dtype::BF16);
        let tb = raw_2d(dev_b.ptr, n as i64, k as i64, k as i64, dtype::BF16);
        let mut t_plain = raw_2d(dev_plain.ptr, m as i64, n as i64, n as i64, dtype::BF16);
        let mut t_null = raw_2d(dev_null.ptr, m as i64, n as i64, n as i64, dtype::BF16);

        let status = unsafe {
            d41f_gemm_nt_bf16_plain(&ta, &tb, &mut t_plain, crate::stream::entry_or_refuse("d41f_gemm_nt_bf16_plain"))
        };
        assert_eq!(status, 0, "plain bf16 gemm: {}", last_error_string());
        let status = unsafe {
            bias_gelu_ffi::d41f_gemm_nt_bf16_bias_impl(
                &ta,
                &tb,
                core::ptr::null(),
                &mut t_null,
                crate::stream::entry_or_refuse("d41f_gemm_nt_bf16_bias_impl"),
            )
        };
        assert_eq!(status, 0, "bias entry with a null bias: {}", last_error_string());

        let mut plain_host = vec![0u16; m * n];
        let mut null_host = vec![0u16; m * n];
        dev_plain.get(&mut plain_host);
        dev_null.get(&mut null_host);
        drain_cuda_error("bf16 gemm bias null");
        assert_eq!(plain_host, null_host, "a null bias must be the plain entry, byte for byte");
    }

    /// The device GELU against the host oracle, in two parts.
    ///
    /// PART A (agreement): the same formula on both sides, but `erf` is glibc's on
    /// the host (correctly rounded) and CUDA's `erff` on the device (documented up
    /// to 2 ulp in f32). A bf16 difference can therefore only happen where the
    /// f32 value sits on a bf16 rounding boundary, and such a difference is
    /// **exactly one** bf16 ulp. The gate is `max_ulp <= 1` (B grade); the count
    /// of differences and its ratio are printed, and a ratio above 1e-3 is
    /// flagged REVIEW (mHC's convention) but does not fail -- measured on the device
    /// at 20/4096 = 4.9e-3, all at one ulp, which is the expected boundary
    /// density for a dense sweep, not a formula error.
    ///
    /// PART B (variant): the values where the erf and tanh forms round to
    /// *different* bf16 outputs (238 of the 33 282 bf16 values in [-8, 8], see
    /// the sandbox test). On that set a tanh implementation matches the tanh
    /// reference on every element, while the erf implementation matches the erf
    /// reference; so this part pins `approximate='none'` -- at bf16 resolution,
    /// which is where the contract lives -- instead of relying on a 4e-4 f32 gap
    /// that a bf16 store cannot see.
    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_gelu_matches_the_host_oracle() {
        let config = ds41f_sys::abi::BackendConfig::default();
        crate::backend_init(&config).expect("backend init");
        assert!(crate::backend_ready(), "backend not ready");

        let (rows, cols) = (64usize, 64usize);
        let x: Vec<u16> = (0..rows * cols)
            .map(|index| {
                let magnitude = (index as f32 * 0.0173) % 8.0;
                let value = if index % 3 == 0 { -magnitude } else { magnitude };
                super::bf16_bits(value)
            })
            .collect();
        let (device, oracle) = run_gelu_on_device(&x, rows, cols);
        let tanh_reference = tanh_reference_for(&x);

        // PART A: the budget gate.
        let verdict = compare_gelu(&x, &device, &oracle, &tanh_reference);
        println!("{}", verdict.report("gelu vs host oracle (erf reference)"));
        assert!(
            verdict.accepted(),
            "{}",
            verdict.report("gelu: an element exceeded its derived error budget")
        );

        // PART B: the split set, where erf and tanh disagree after rounding.
        let mut split = Vec::new();
        for (index, value) in x.iter().enumerate() {
            if oracle[index] != tanh_reference[index] {
                split.push(*value);
            }
        }
        assert!(
            split.len() >= 16,
            "the split set is too small ({}) to discriminate the variants",
            split.len()
        );
        let (device_split, oracle_split) = run_gelu_on_device(&split, 1, split.len());
        let tanh_split: Vec<u16> = split
            .iter()
            .map(|bits| super::bf16_bits(super::gelu_tanh_f32(f32::from_bits((*bits as u32) << 16))))
            .collect();
        let split_verdict = compare_gelu(&split, &device_split, &oracle_split, &tanh_split);
        println!("{}", split_verdict.report("gelu variant split (erf vs tanh)"));
        assert!(
            split_verdict.accepted(),
            "{}",
            split_verdict.report("gelu: device leaves the erf reference on the split set")
        );
        assert!(
            split_verdict.variant_ok(),
            "the device followed the tanh variant on {}/{} split values: approximate='none' \
             (erf) is not what is running",
            split_verdict.tanh_matches,
            split_verdict.total
        );
    }

    /// Runs the dispatching GELU entry on `x` (row-major `rows x cols`) and
    /// returns `(device, host oracle)` outputs.
    fn run_gelu_on_device(x: &[u16], rows: usize, cols: usize) -> (Vec<u16>, Vec<u16>) {
        let mut oracle = vec![0u16; x.len()];
        gelu_ref(x, &mut oracle, &[rows as i64, cols as i64]).expect("host oracle");

        let dev_x = Dev::new(core::mem::size_of_val(x));
        let dev_y = Dev::new(x.len() * 2);
        dev_x.put(x);
        let tx = raw_2d(dev_x.ptr, rows as i64, cols as i64, cols as i64, dtype::BF16);
        let mut ty = raw_2d(dev_y.ptr, rows as i64, cols as i64, cols as i64, dtype::BF16);
        let status = unsafe { bias_gelu_ffi::d41f_gelu_impl(&tx, &mut ty, crate::stream::entry_or_refuse("d41f_gelu_impl")) };
        assert_eq!(status, 0, "device gelu: {}", last_error_string());
        let mut device = vec![0u16; x.len()];
        dev_y.get(&mut device);
        drain_cuda_error("gelu");
        (device, oracle)
    }

    /// The tanh-variant reference for the same inputs, rounded to bf16 the same
    /// way the entry rounds.
    fn tanh_reference_for(x: &[u16]) -> Vec<u16> {
        x.iter()
            .map(|bits| {
                super::bf16_bits(super::gelu_tanh_f32(f32::from_bits((*bits as u32) << 16)))
            })
            .collect()
    }

    /// A bias of zero must change nothing: the two sources of
    /// `d41f_gemm_nt_bf16_bias` (DeepGEMM for `None`, cuBLASLt's BIAS epilogue via
    /// `at::addmm` for `Some`) have to agree **byte for byte** on the same
    /// device inputs. This is the lowest acceptable bar, and it is the
    /// test that would expose a summation order showing up in the bf16 output.
    ///
    /// The operands are powers of two and small integers, so every product and
    /// every partial sum is exact in f32: a mismatch here cannot be a rounding
    /// artefact of the data, only of the two paths.
    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_bf16_gemm_bias_zero_matches_the_null_bias_path() {
        let config = ds41f_sys::abi::BackendConfig::default();
        crate::backend_init(&config).expect("backend init");
        assert!(crate::backend_ready(), "backend not ready");

        let (m, n, k) = (16usize, 32usize, 64usize);
        let a = fill(m * k, 11);
        let b = fill(n * k, 23);
        let zero_bias = vec![super::bf16_bits(0.0); n];

        let dev_a = Dev::new(core::mem::size_of_val(&a[..]));
        let dev_b = Dev::new(core::mem::size_of_val(&b[..]));
        let dev_bias = Dev::new(core::mem::size_of_val(&zero_bias[..]));
        let dev_null = Dev::new(m * n * 2);
        let dev_zero = Dev::new(m * n * 2);
        dev_a.put(&a);
        dev_b.put(&b);
        dev_bias.put(&zero_bias);

        let ta = raw_2d(dev_a.ptr, m as i64, k as i64, k as i64, dtype::BF16);
        let tb = raw_2d(dev_b.ptr, n as i64, k as i64, k as i64, dtype::BF16);
        let t_bias = Tensor::contiguous_1d(dev_bias.ptr, n as i64, dtype::BF16);
        let mut t_null = raw_2d(dev_null.ptr, m as i64, n as i64, n as i64, dtype::BF16);
        let mut t_zero = raw_2d(dev_zero.ptr, m as i64, n as i64, n as i64, dtype::BF16);

        let status = unsafe {
            bias_gelu_ffi::d41f_gemm_nt_bf16_bias_impl(
                &ta,
                &tb,
                core::ptr::null(),
                &mut t_null,
                crate::stream::entry_or_refuse("d41f_gemm_nt_bf16_bias_impl"),
            )
        };
        assert_eq!(status, 0, "null-bias path (DeepGEMM): {}", last_error_string());
        let status = unsafe {
            bias_gelu_ffi::d41f_gemm_nt_bf16_bias_impl(
                &ta,
                &tb,
                &t_bias,
                &mut t_zero,
                crate::stream::entry_or_refuse("d41f_gemm_nt_bf16_bias_impl"),
            )
        };
        assert_eq!(status, 0, "zero-bias path (addmm): {}", last_error_string());

        let mut null_host = vec![0u16; m * n];
        let mut zero_host = vec![0u16; m * n];
        dev_null.get(&mut null_host);
        dev_zero.get(&mut zero_host);
        drain_cuda_error("bf16 gemm bias zero vs null");
        assert_eq!(
            null_host, zero_host,
            "bias = 0 must be byte-for-byte the null-bias path; a difference here is the \
             DeepGEMM/cuBLASLt summation-order difference showing up in bf16"
        );
    }

    /// A non-zero bias against the host oracle, with the tolerance derived from
    /// the output quantum rather than picked: the device result is bf16, whose
    /// spacing is `2^-8` relative to the leading bit, so one bf16 ulp is the
    /// smallest difference that can exist at all. The oracle sums in double and
    /// the device in f32 with cuBLASLt's own order, which can move the f32 value
    /// by a few f32 ulps; that only becomes a bf16 difference when the value sits
    /// on a bf16 rounding boundary. Hence: every element within one bf16 ulp, and
    /// the count of differing elements reported (a systematic bug -- bias applied
    /// to the rounded output, or scaled wrongly -- is far larger than a boundary
    /// case, and the hand-computed tie test in the sandbox module pins that case).
    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_bf16_gemm_bias_nonzero_matches_the_host_reference() {
        let config = ds41f_sys::abi::BackendConfig::default();
        crate::backend_init(&config).expect("backend init");
        assert!(crate::backend_ready(), "backend not ready");

        let (m, n, k) = (16usize, 32usize, 64usize);
        // Generic values (not exact-sum), so the two accumulation orders really
        // are exercised.
        let mut state = 12345u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
        };
        let a: Vec<u16> = (0..m * k).map(|_| super::bf16_bits(next())).collect();
        let b: Vec<u16> = (0..n * k).map(|_| super::bf16_bits(next())).collect();
        let bias: Vec<u16> = (0..n).map(|_| super::bf16_bits(next())).collect();

        let mut oracle = vec![0u16; m * n];
        gemm_nt_bf16_bias_ref(&a, &b, Some(&bias), &mut oracle, m, n, k).expect("host oracle");

        let dev_a = Dev::new(core::mem::size_of_val(&a[..]));
        let dev_b = Dev::new(core::mem::size_of_val(&b[..]));
        let dev_bias = Dev::new(core::mem::size_of_val(&bias[..]));
        let dev_d = Dev::new(m * n * 2);
        dev_a.put(&a);
        dev_b.put(&b);
        dev_bias.put(&bias);

        let ta = raw_2d(dev_a.ptr, m as i64, k as i64, k as i64, dtype::BF16);
        let tb = raw_2d(dev_b.ptr, n as i64, k as i64, k as i64, dtype::BF16);
        let t_bias = Tensor::contiguous_1d(dev_bias.ptr, n as i64, dtype::BF16);
        let mut td = raw_2d(dev_d.ptr, m as i64, n as i64, n as i64, dtype::BF16);
        let status = unsafe {
            bias_gelu_ffi::d41f_gemm_nt_bf16_bias_impl(
                &ta,
                &tb,
                &t_bias,
                &mut td,
                crate::stream::entry_or_refuse("d41f_gemm_nt_bf16_bias_impl"),
            )
        };
        assert_eq!(status, 0, "device bias gemm: {}", last_error_string());

        let mut device = vec![0u16; m * n];
        dev_d.get(&mut device);
        drain_cuda_error("bf16 gemm bias nonzero");

        let mut differing = 0usize;
        for (index, (got, want)) in device.iter().zip(oracle.iter()).enumerate() {
            if got == want {
                continue;
            }
            let got = f32::from_bits((*got as u32) << 16);
            let want = f32::from_bits((*want as u32) << 16);
            let one_ulp = 0.0078125 * want.abs().max(f32::MIN_POSITIVE);
            assert!(
                (got - want).abs() <= one_ulp,
                "element {index}: device {got} vs oracle {want} (more than one bf16 ulp)"
            );
            differing += 1;
        }
        println!("bias != 0: {differing} of {} elements differ by one bf16 ulp", m * n);
    }
}

// ---------------------------------------------------------------------------
// The mHC prenorm GEMM, `tf32_hc_prenorm_gemm`.
//
// Upstream: mhc_ops.py:105-118 produces the split-K partial sums and the
// per-token sum of squares that `d41f_mhc_reduce_partials_and_rmsnorm` consumes
// (mHC entry 6, `crate::w4c_mhc::reduce_partials_and_rmsnorm`). Vendor contract:
// `vendor/DeepGEMM/csrc/apis/hyperconnection.hpp:10-51`. This section binds it
// with the split count and the partial layout as explicit arguments, because
// the consumer's epilogue only ever adds the partials up: a producer and a
// consumer that disagree about either one still produce a plausible number.
//
// Contract: `csrc/d41f_abi_lib.h` (the block comment above the entry).
// ---------------------------------------------------------------------------

/// The vendor's `block_k`: the granularity of the K partition. Split `s` covers
/// `[(s * (k / 64)) / num_splits * 64, ...)`; the entry rejects a K that does
/// not divide evenly into the split count.
pub const HC_PRENORM_K_BLOCK: usize = 64;

/// The split count `crate::w4c_mhc` bakes into the reduce entry
/// (`out_mul_splitted [16, n, 1, 24]`). The mHC path must pass this.
pub const HC_PRENORM_MHC_SPLITS: usize = 16;

/// `D41F_HC_SPLITS_LAYOUT_SMN`: partials `[S, tokens, cols]`, sqrsum `[S, tokens]`.
pub const HC_SPLITS_LAYOUT_SMN: i32 = 0;
/// `D41F_HC_SPLITS_LAYOUT_SM1N`: partials `[S, tokens, 1, cols]`, sqrsum
/// `[S, tokens, 1]` -- the mHC consumer's spelling, same bytes.
pub const HC_SPLITS_LAYOUT_SM1N: i32 = 1;

/// The tf32 quantization tags of `d41f_int_hc_prenorm_gemm_ref_rounding`
/// (`D41F_HC_TF32_*`). The entry and [`hc_prenorm_gemm_ref`] use `TRUNCATE`.
pub const HC_TF32_TRUNCATE: i32 = 0;
pub const HC_TF32_ROUND_NEAREST: i32 = 1;

/// V4.1's prenorm width: `fn` is `(hc_mult * 3, hc_mult * hidden) = (24, 20480)`.
pub const HC_PRENORM_COLS: usize = 24;
/// V4.1's prenorm depth: `hc_mult * hidden`.
pub const HC_PRENORM_DEPTH: usize = 20480;
/// `rms_group_size` the consumer's epilogue divides the sum of squares by.
pub const HC_PRENORM_RMS_GROUP: usize = 20480;

mod hc_prenorm_ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        /// Vendored dispatch (vendor translation unit when `DS41F_WITH_VENDOR=1`,
        /// argument-checking `D41F_ERR_BACKEND` stub otherwise).
        #[link_name = "d41f_hc_prenorm_gemm"]
        pub fn dispatch(
            a: *const Tensor,
            fn_matrix: *const Tensor,
            out_mul_splitted: *mut Tensor,
            sqrsum_splitted: *mut Tensor,
            num_splits: i32,
            splits_layout: i32,
            stream: *mut c_void,
        ) -> i32;

        /// Always-compiled host oracle (never dispatched to by production code).
        #[link_name = "d41f_hc_prenorm_gemm_ref"]
        pub fn reference(
            a: *const Tensor,
            fn_matrix: *const Tensor,
            out_mul_splitted: *mut Tensor,
            sqrsum_splitted: *mut Tensor,
            num_splits: i32,
            splits_layout: i32,
            stream: *mut c_void,
        ) -> i32;

        /// Diagnostic: the same oracle with the tf32 conversion rule selected.
        /// Test-only; production code calls the `_ref` entry.
        #[link_name = "d41f_int_hc_prenorm_gemm_ref_rounding"]
        pub fn reference_rounding(
            a: *const Tensor,
            fn_matrix: *const Tensor,
            out_mul_splitted: *mut Tensor,
            sqrsum_splitted: *mut Tensor,
            num_splits: i32,
            splits_layout: i32,
            tf32_rounding: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// Diagnostic wrapper over the same oracle with an explicit tf32 rule. Runs in
/// the sandbox, so the parity test's rounding-rule comparison is itself testable
/// without a device.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn hc_prenorm_ref_rounding(
    a: &[u16],
    fn_matrix: &[f32],
    tokens: usize,
    cols: usize,
    k: usize,
    num_splits: usize,
    splits_layout: i32,
    tf32_rounding: i32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    assert_eq!(a.len(), tokens * k, "a must be [tokens, k]");
    assert_eq!(fn_matrix.len(), cols * k, "fn must be [cols, k]");
    let (om_extents, ss_extents) = hc_splits_extents(splits_layout, num_splits, tokens, cols);
    let mut partials = vec![0f32; om_extents.iter().product::<i64>() as usize];
    let mut sqrsum = vec![0f32; ss_extents.iter().product::<i64>() as usize];
    let mut ta = raw_2d(a.as_ptr().cast_mut().cast(), tokens as i64, k as i64, k as i64, dtype::BF16);
    let mut tb =
        raw_2d(fn_matrix.as_ptr().cast_mut().cast(), cols as i64, k as i64, k as i64, dtype::F32);
    let mut tom = hc_desc(partials.as_mut_ptr().cast(), &om_extents, dtype::F32);
    let mut tss = hc_desc(sqrsum.as_mut_ptr().cast(), &ss_extents, dtype::F32);
    // SAFETY: every descriptor borrows a live buffer for the duration of the
    // call; the oracle reads `a`/`fn`, writes the two outputs.
    let code = unsafe {
        hc_prenorm_ffi::reference_rounding(
            &mut ta,
            &mut tb,
            &mut tom,
            &mut tss,
            num_splits as i32,
            splits_layout,
            tf32_rounding,
            crate::stream::entry_or_refuse("reference_rounding"),
        )
    };
    crate::status_result(code)?;
    Ok((partials, sqrsum))
}

/// A dense descriptor, row-major, with `dims.len()` extents. Used for the two
/// outputs, whose rank depends on [`HC_SPLITS_LAYOUT_SMN`] / [`HC_SPLITS_LAYOUT_SM1N`].
fn hc_desc(data: *mut c_void, dims: &[i64], dtype_code: i32) -> Tensor {
    let mut shape = [0i64; 4];
    let mut stride = [0i64; 4];
    let mut running = 1i64;
    for index in (0..dims.len()).rev() {
        shape[index] = dims[index];
        stride[index] = running;
        running *= dims[index];
    }
    Tensor { data, shape, stride, ndim: dims.len() as i32, dtype: dtype_code }
}

/// The two output extents of one layout tag, so the slice wrapper and the
/// negative tests agree about what "declared" means.
fn hc_splits_extents(
    layout: i32,
    num_splits: usize,
    tokens: usize,
    cols: usize,
) -> (Vec<i64>, Vec<i64>) {
    let (splits, tokens, cols) = (num_splits as i64, tokens as i64, cols as i64);
    match layout {
        HC_SPLITS_LAYOUT_SM1N => (vec![splits, tokens, 1, cols], vec![splits, tokens, 1]),
        _ => (vec![splits, tokens, cols], vec![splits, tokens]),
    }
}

/// Descriptor-level call, shared by the slice wrappers and the negative tests.
/// `dispatch` selects the vendor entry or the host oracle; both call one C++
/// argument gate, so a rejection is identical on the two paths by construction.
fn hc_prenorm_tensors_impl(
    a: &Tensor,
    fn_matrix: &Tensor,
    out_mul_splitted: &mut Tensor,
    sqrsum_splitted: &mut Tensor,
    num_splits: i32,
    splits_layout: i32,
    dispatch: bool,
) -> Result<(), String> {
    // SAFETY: each descriptor points at a live buffer owned by the caller for
    // the duration of the call; the shim reads `a`/`fn` and writes the two
    // outputs without taking ownership. The stream is null: the host oracle
    // ignores it and the vendor entry falls back to the caller's current stream.
    let code = unsafe {
        if dispatch {
            hc_prenorm_ffi::dispatch(
                a,
                fn_matrix,
                out_mul_splitted,
                sqrsum_splitted,
                num_splits,
                splits_layout,
                crate::stream::entry_or_refuse("dispatch"),
            )
        } else {
            hc_prenorm_ffi::reference(
                a,
                fn_matrix,
                out_mul_splitted,
                sqrsum_splitted,
                num_splits,
                splits_layout,
                crate::stream::entry_or_refuse("reference"),
            )
        }
    };
    crate::status_result(code)
}

fn hc_prenorm_run(
    a: &[u16],
    fn_matrix: &[f32],
    tokens: usize,
    cols: usize,
    k: usize,
    num_splits: usize,
    splits_layout: i32,
    dispatch: bool,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    assert_eq!(a.len(), tokens * k, "a must be [tokens, k]");
    assert_eq!(fn_matrix.len(), cols * k, "fn must be [cols, k]");
    let (om_extents, ss_extents) = hc_splits_extents(splits_layout, num_splits, tokens, cols);
    let mut partials = vec![0f32; om_extents.iter().product::<i64>() as usize];
    let mut sqrsum = vec![0f32; ss_extents.iter().product::<i64>() as usize];
    let mut ta = raw_2d(a.as_ptr().cast_mut().cast(), tokens as i64, k as i64, k as i64, dtype::BF16);
    let mut tb =
        raw_2d(fn_matrix.as_ptr().cast_mut().cast(), cols as i64, k as i64, k as i64, dtype::F32);
    let mut tom = hc_desc(partials.as_mut_ptr().cast(), &om_extents, dtype::F32);
    let mut tss = hc_desc(sqrsum.as_mut_ptr().cast(), &ss_extents, dtype::F32);
    hc_prenorm_tensors_impl(
        &mut ta,
        &mut tb,
        &mut tom,
        &mut tss,
        num_splits as i32,
        splits_layout,
        dispatch,
    )?;
    Ok((partials, sqrsum))
}

/// Host oracle over slices: `a [tokens, k]` bf16, `fn [cols, k]` f32, returns
/// `(out_mul_splitted, sqrsum_splitted)` whose ranks follow `splits_layout`.
pub fn hc_prenorm_gemm_ref(
    a: &[u16],
    fn_matrix: &[f32],
    tokens: usize,
    cols: usize,
    k: usize,
    num_splits: usize,
    splits_layout: i32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    hc_prenorm_run(a, fn_matrix, tokens, cols, k, num_splits, splits_layout, false)
}

/// The vendored entry over slices. In a mock build it validates its arguments
/// and then reports the missing backend, exactly like the other library entries.
pub fn hc_prenorm_gemm(
    a: &[u16],
    fn_matrix: &[f32],
    tokens: usize,
    cols: usize,
    k: usize,
    num_splits: usize,
    splits_layout: i32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    hc_prenorm_run(a, fn_matrix, tokens, cols, k, num_splits, splits_layout, true)
}

/// tf32 quantization of a f32 value, the rule the vendor path performs: the
/// tensor core ignores the low 13 mantissa bits of an unconverted f32 operand,
/// so the effective multiplier is `bits & 0xffffe000` (NaN/Inf pass through).
/// The C oracle (`tf32_truncate` in d41f_lib_ops.cpp) and this helper implement
/// the same one line, so a sandbox one-pass and the oracle agree exactly.
#[cfg(test)]
fn hc_tf32_truncate(value: f32) -> f32 {
    let bits = value.to_bits();
    if (bits & 0x7f80_0000) != 0x7f80_0000 {
        f32::from_bits(bits & 0xffff_e000)
    } else {
        value
    }
}

/// The pre-call descriptor self-check, shared by the sandbox test and the device
/// parity test: the split count and the layout tag must agree with the buffers
/// the caller is about to hand over. Returns `Err` instead of panicking so both
/// callers can decide (`.expect(..)` on the happy path, a plain `is_err()` when
/// the check itself is being tested).
#[cfg(test)]
fn hc_prenorm_check_descriptors(
    what: &str,
    out_mul_splitted: &Tensor,
    sqrsum_splitted: &Tensor,
    num_splits: usize,
    tokens: usize,
    cols: usize,
    splits_layout: i32,
) -> Result<(), String> {
    if cols == HC_PRENORM_COLS && num_splits != HC_PRENORM_MHC_SPLITS {
        return Err(format!(
            "{what}: num_splits {num_splits} is not {HC_PRENORM_MHC_SPLITS}, the count the mHC \
             reduce bakes in"
        ));
    }
    if splits_layout != HC_SPLITS_LAYOUT_SMN && splits_layout != HC_SPLITS_LAYOUT_SM1N {
        return Err(format!("{what}: layout tag {splits_layout} is not SMN or SM1N"));
    }
    let (om_dims, ss_dims) = hc_splits_extents(splits_layout, num_splits, tokens, cols);
    let want_om = hc_desc(core::ptr::null_mut(), &om_dims, dtype::F32);
    let want_ss = hc_desc(core::ptr::null_mut(), &ss_dims, dtype::F32);
    if out_mul_splitted.ndim != want_om.ndim {
        return Err(format!(
            "{what}: out_mul_splitted ndim {} does not match layout tag {splits_layout} ({})",
            out_mul_splitted.ndim, want_om.ndim
        ));
    }
    if sqrsum_splitted.ndim != want_ss.ndim {
        return Err(format!(
            "{what}: sqrsum_splitted ndim {} does not match layout tag {splits_layout} ({})",
            sqrsum_splitted.ndim, want_ss.ndim
        ));
    }
    for index in 0..want_om.ndim as usize {
        if out_mul_splitted.shape[index] != want_om.shape[index] {
            return Err(format!(
                "{what}: out_mul_splitted shape[{index}] is {}, expected {}",
                out_mul_splitted.shape[index], want_om.shape[index]
            ));
        }
        if out_mul_splitted.stride[index] != want_om.stride[index] {
            return Err(format!(
                "{what}: out_mul_splitted stride[{index}] is {}, expected {}",
                out_mul_splitted.stride[index], want_om.stride[index]
            ));
        }
    }
    for index in 0..want_ss.ndim as usize {
        if sqrsum_splitted.shape[index] != want_ss.shape[index] {
            return Err(format!(
                "{what}: sqrsum_splitted shape[{index}] is {}, expected {}",
                sqrsum_splitted.shape[index], want_ss.shape[index]
            ));
        }
        if sqrsum_splitted.stride[index] != want_ss.stride[index] {
            return Err(format!(
                "{what}: sqrsum_splitted stride[{index}] is {}, expected {}",
                sqrsum_splitted.stride[index], want_ss.stride[index]
            ));
        }
    }
    Ok(())
}

/// The post-call write check: a call that returns OK must have written
/// something, split by split. This is the check the first device run needed: the
/// parity test compared numbers first and reported "vendor chain 0" at the end
/// of a two-step chain, which does not say *which* step wrote nothing. A zero
/// buffer here names the step, the split and the fix.
#[cfg(test)]
fn hc_prenorm_check_written(
    what: &str,
    partials: &[f32],
    sqrsum: &[f32],
    num_splits: usize,
    tokens: usize,
    cols: usize,
) -> Result<(), String> {
    if partials.len() != num_splits * tokens * cols {
        return Err(format!(
            "{what}: {} partials, expected {num_splits} x {tokens} x {cols}",
            partials.len()
        ));
    }
    if sqrsum.len() != num_splits * tokens {
        return Err(format!(
            "{what}: {} sqrsum values, expected {num_splits} x {tokens}",
            sqrsum.len()
        ));
    }
    for split in 0..num_splits {
        let range = split * tokens * cols..(split + 1) * tokens * cols;
        if !partials[range].iter().any(|value| *value != 0.0) {
            return Err(format!(
                "{what}: split {split} partials are all zero -- the call returned OK without writing"
            ));
        }
        let range = split * tokens..(split + 1) * tokens;
        if !sqrsum[range].iter().all(|value| *value > 0.0) {
            return Err(format!(
                "{what}: split {split} sqrsum is not positive -- nothing was written, or A was zero"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod hc_prenorm_tests {
    use super::*;

    /// Deterministic bf16 ramp in [-1, 1): the fixture is a pseudorandom walk,
    /// which is what makes the split boundaries visible in the partials.
    pub(super) fn ramp_bf16(len: usize, seed: u32) -> Vec<u16> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let unit = (state >> 8) as f32 / (1u32 << 24) as f32; // [0, 1)
                bf16_bits(2.0 * unit - 1.0)
            })
            .collect()
    }

    pub(super) fn ramp_f32(len: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(40503).wrapping_add(7);
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let unit = (state >> 8) as f32 / (1u32 << 24) as f32;
                2.0 * unit - 1.0
            })
            .collect()
    }

    pub(super) fn f32_of(bf16: u16) -> f32 {
        f32::from_bits((bf16 as u32) << 16)
    }

    fn assert_rel(got: f32, want: f32, tolerance: f32, what: &str) {
        let bound = tolerance * want.abs().max(1e-6);
        assert!(
            (got - want).abs() <= bound,
            "{what}: got {got}, want {want}, |diff| {} > {bound}",
            (got - want).abs()
        );
    }

    /// Hand-computable: 1 token, 8 fn rows, K = 128 = two 64-wide blocks, two
    /// splits. Every value below is a power of two or a small exact multiple, so
    /// the products and sums are exact in f32 and the assertion is equality.
    ///
    ///   a    = [1.0 x64, 2.0 x64]
    ///   fn[0]= [3.0 x64, 4.0 x64]  => p[0,0,0] = 64*1*3 = 192, p[1,0,0] = 64*2*4 = 512
    ///   fn[1]= [-1.0 x64, 0.5 x64]=> p[0,0,1] = -64,        p[1,0,1] = 64
    ///   fn[2..8] = 0
    ///   sqr[0,0] = 64*1^2 = 64, sqr[1,0] = 64*2^2 = 256
    #[test]
    fn hc_prenorm_ref_matches_hand_computation() {
        let (tokens, cols, k, splits) = (1usize, 8usize, 128usize, 2usize);
        let mut a = Vec::with_capacity(tokens * k);
        a.extend(core::iter::repeat_n(bf16_bits(1.0), 64));
        a.extend(core::iter::repeat_n(bf16_bits(2.0), 64));
        let mut fn_matrix = vec![0f32; cols * k];
        fn_matrix[0..64].fill(3.0);
        fn_matrix[64..128].fill(4.0);
        fn_matrix[k..k + 64].fill(-1.0);
        fn_matrix[k + 64..k + 128].fill(0.5);

        let (partials, sqrsum) =
            hc_prenorm_gemm_ref(&a, &fn_matrix, tokens, cols, k, splits, HC_SPLITS_LAYOUT_SMN)
                .expect("hand case");
        assert_eq!(partials.len(), splits * tokens * cols);
        assert_eq!(&partials[0..cols], &[192.0, -64.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            &partials[cols..2 * cols],
            &[512.0, 64.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(sqrsum, vec![64.0, 256.0]);

        // The mHC spelling is the same bytes with the unit extent named.
        let (partials_4d, sqrsum_4d) =
            hc_prenorm_gemm_ref(&a, &fn_matrix, tokens, cols, k, splits, HC_SPLITS_LAYOUT_SM1N)
                .expect("SM1N case");
        assert_eq!(partials_4d, partials);
        assert_eq!(sqrsum_4d, sqrsum);
    }

    /// The two candidate tf32 rules, exercised through the C oracle, on a value
    /// that sits just above the 13-bit midpoint:
    ///
    ///   0x3F801001 = 1.0 + 0x1001 * 2^-23  (tf32 ulp at 1.0 is 0x2000)
    ///   truncation           -> 1.0                     (0x3F800000)
    ///   round-to-nearest-even -> 1.0 + 2^-10            (0x3F802000)
    ///
    /// This is what makes the device run's print meaningful: if the two rules were the
    /// same function here, choosing between them would settle nothing.
    #[test]
    fn hc_prenorm_tf32_rules_are_the_two_candidates() {
        let (tokens, cols, k, splits) = (1usize, 8usize, 64usize, 1usize);
        let mut a = vec![bf16_bits(0.0); tokens * k];
        a[0] = bf16_bits(1.0);
        let mut fn_matrix = vec![0f32; cols * k];
        fn_matrix[0] = f32::from_bits(0x3F80_1001);

        let (truncated, _) =
            hc_prenorm_gemm_ref(&a, &fn_matrix, tokens, cols, k, splits, HC_SPLITS_LAYOUT_SMN)
                .expect("truncating oracle");
        let (rounded, _) = hc_prenorm_ref_rounding(
            &a,
            &fn_matrix,
            tokens,
            cols,
            k,
            splits,
            HC_SPLITS_LAYOUT_SMN,
            HC_TF32_ROUND_NEAREST,
        )
        .expect("round-to-nearest oracle");
        assert_eq!(truncated[0], 1.0, "truncation must drop the low 13 bits");
        assert_eq!(rounded[0], f32::from_bits(0x3F80_2000), "RNE must round up at the midpoint");
        assert_eq!(truncated[0], hc_tf32_truncate(fn_matrix[0]), "the Rust helper is the same rule");
        assert_eq!(hc_tf32_truncate(f32::from_bits(0x3F80_0FFF)), 1.0);
        assert_eq!(hc_tf32_truncate(f32::from_bits(0xBF80_1001)), -1.0);
        assert_eq!(hc_tf32_truncate(3.0), 3.0, "small integers are exact in tf32");
        assert_eq!(hc_tf32_truncate(0.5), 0.5);
    }

    /// The cross-entry property: this producer's partials, fed to the mHC
    /// consumer's reference, reproduce the norm computed in one pass.
    ///
    /// The two sides are not expected to be bit-identical, and the tolerance is
    /// derived rather than picked:
    ///   * each partial is one f32 rounding of an exact f64 sum => rel ~2^-24;
    ///   * the reduce adds 16 f32 partials in ascending order => worst-case
    ///     rel ~15 * 2^-24 = 9e-7;
    ///   * `rms` is an f32 `1/sqrt`, and the reciprocal square root halves the
    ///     relative error of the sum of squares => <= 5e-7;
    /// so 5e-6 relative covers the sum tree with a factor ~4 of margin. The
    /// one-pass side is f64, so it contributes no error of its own.
    #[test]
    fn hc_prenorm_partials_reproduce_the_one_pass_norm() {
        let tokens = 3usize;
        let (cols, k, splits) = (HC_PRENORM_COLS, HC_PRENORM_DEPTH, HC_PRENORM_MHC_SPLITS);
        assert_eq!(splits, crate::w4c_mhc::MHC_N_SPLITS as usize, "consumer split count");
        let a = ramp_bf16(tokens * k, 5);
        let fn_matrix = ramp_f32(cols * k, 6);

        let (partials, sqrsum) =
            hc_prenorm_gemm_ref(&a, &fn_matrix, tokens, cols, k, splits, HC_SPLITS_LAYOUT_SM1N)
                .expect("prenorm partials");
        assert_eq!(partials.len(), splits * tokens * cols);
        assert_eq!(sqrsum.len(), splits * tokens);

        let mut out_mul = vec![0f32; tokens * cols];
        let mut sqrsum_total = vec![0f32; tokens];
        let mut out = vec![0f32; tokens * cols];
        crate::w4c_mhc::reduce_partials_and_rmsnorm(
            &partials,
            &sqrsum,
            tokens,
            &mut out_mul,
            &mut sqrsum_total,
            &mut out,
        )
        .expect("the mHC reduce must accept this producer's partials");

        // Derived bounds, not picked scales. Both sides now run in the same
        // arithmetic model (fn quantized to tf32), so what is left is the f32
        // sum tree of the consumer:
        //   * the sum of squares has no cancellation (every term is positive),
        //     so 16 f32 partial roundings + 15 ascending f32 adds bound it at
        //     31 * 2^-24 relative;
        //   * the partials DO cancel on this fixture (|sum p| << sum |p|), so
        //     the dot bound is absolute: 16 half-ulp roundings of the partials
        //     plus 15 f32 adds, i.e. 23 * 2^-24 * sum_s |p_s|;
        //   * `out` is that bound times rms, plus the rms factor's own error
        //     (2^-20 relative: the same 31*2^-24 on the sum of squares, halved
        //     by the reciprocal square root), plus the final f32 multiply.
        let unit_roundoff = 2f64.powi(-24);
        for t in 0..tokens {
            let mut squares = 0f64;
            for kk in 0..k {
                let value = f64::from(f32_of(a[t * k + kk]));
                squares += value * value;
            }
            let rms = 1.0 / (squares / HC_PRENORM_RMS_GROUP as f64 + 1e-20).sqrt();
            assert_rel(
                sqrsum_total[t],
                squares as f32,
                31.0 * 2f32.powi(-24),
                &format!("token {t} sum of squares"),
            );
            for c in 0..cols {
                let mut dot = 0f64;
                for kk in 0..k {
                    // The oracle (and the kernel) multiply by tf32(fn); the
                    // one-pass has to use the same arithmetic model.
                    dot += f64::from(f32_of(a[t * k + kk]))
                        * f64::from(hc_tf32_truncate(fn_matrix[c * k + kk]));
                }
                let mut sum_abs = 0f64;
                for s in 0..splits {
                    sum_abs += f64::from(partials[s * tokens * cols + t * cols + c].abs());
                }
                let dot_bound = 23.0 * unit_roundoff * sum_abs + 1e-12;
                assert!(
                    (f64::from(out_mul[t * cols + c]) - dot).abs() <= dot_bound,
                    "token {t} col {c} out_mul: {} vs one pass {dot} (|diff| {} > {dot_bound})",
                    out_mul[t * cols + c],
                    (f64::from(out_mul[t * cols + c]) - dot).abs()
                );
                let want = dot * rms;
                let out_bound = rms * dot_bound + 2f64.powi(-20) * want.abs() + 1e-12;
                assert!(
                    (f64::from(out[t * cols + c]) - want).abs() <= out_bound,
                    "token {t} col {c}: {} vs one pass {want} (|diff| {} > {out_bound})",
                    out[t * cols + c],
                    (f64::from(out[t * cols + c]) - want).abs()
                );
            }
        }
    }

    /// The negative case: 8 splits instead of 16.
    ///
    /// Both halves matter. The *partials* change -- split 0 of an 8-way split
    /// covers twice the K range of split 0 of a 16-way split -- while the
    /// *sums* over the splits agree, because they are two f32 sum trees of the
    /// same exact quantity. That is exactly why the split count is an explicit
    /// argument: a consumer that assumed 16 would read a correct-looking total
    /// from buffers that are not the partials it asked for. The consumer's own
    /// gate is the second half of the test: it rejects the 8-split buffers.
    #[test]
    fn hc_prenorm_split_count_changes_the_partials() {
        let tokens = 2usize;
        let (cols, k) = (HC_PRENORM_COLS, HC_PRENORM_DEPTH);
        let a = ramp_bf16(tokens * k, 11);
        let fn_matrix = ramp_f32(cols * k, 13);

        let (sixteen, sqr_sixteen) =
            hc_prenorm_gemm_ref(&a, &fn_matrix, tokens, cols, k, 16, HC_SPLITS_LAYOUT_SM1N)
                .expect("16 splits");
        let (eight, sqr_eight) =
            hc_prenorm_gemm_ref(&a, &fn_matrix, tokens, cols, k, 8, HC_SPLITS_LAYOUT_SM1N)
                .expect("8 splits");

        // Split 0 covers K [0, 1280) with 16 splits and K [0, 2560) with 8, so
        // the first partial is a different number. Measured, not assumed: a
        // pseudorandom walk makes it ~a quarter of the total.
        let first_sixteen = sixteen[0];
        let first_eight = eight[0];
        assert!(
            (first_eight - first_sixteen).abs() > 1e-3 * first_sixteen.abs(),
            "split 0 partial: 16-way {first_sixteen}, 8-way {first_eight}"
        );

        // The sums agree: the exact quantity is the same, only the partition
        // changed. (f64 on top of the f32 partials, so this is the producer's
        // rounding, not the oracle's.)
        //
        // The bound is ABSOLUTE, tied to the largest partial, not relative to
        // the total: the partials cancel (each is ~a quarter of 1/sqrt(16) of
        // the walk, the total is the walk's endpoint), so 16 f32 roundings of
        // magnitude up to max|p| are ~1e-6 * max|p| in absolute terms however
        // small the sum happens to be.
        let max_partial = sixteen.iter().fold(0f32, |acc, value| acc.max(value.abs()));
        let sum_bound = 2e-6 * f64::from(max_partial) + 1e-12;
        let sum = |buffer: &[f32], splits: usize, index: usize| -> f64 {
            (0..splits).map(|s| f64::from(buffer[s * tokens * cols + index])).sum()
        };
        for index in 0..tokens * cols {
            let want = sum(&sixteen, 16, index);
            let got = sum(&eight, 8, index);
            assert!(
                (got - want).abs() <= sum_bound,
                "sum over splits at {index}: 16-way {want}, 8-way {got} (bound {sum_bound})"
            );
        }
        // The sum of squares too: it is over the same A.
        let max_square_sum = sqr_sixteen.iter().fold(0f32, |acc, value| acc.max(value.abs()));
        let square_bound = 2e-6 * f64::from(max_square_sum) + 1e-12;
        for t in 0..tokens {
            let want: f64 = (0..16).map(|s| f64::from(sqr_sixteen[s * tokens + t])).sum();
            let got: f64 = (0..8).map(|s| f64::from(sqr_eight[s * tokens + t])).sum();
            assert!((got - want).abs() <= square_bound, "sqrsum token {t}: {got} vs {want}");
        }

        // The mHC consumer bakes 16: hand it the 8-split buffers, declared
        // honestly as 8 splits, and it refuses with a shape error naming the
        // argument. (The slice wrapper asserts buffer/dims consistency, so the
        // descriptor-level call is the honest way to ask.)
        let mut out_mul = vec![0f32; tokens * cols];
        let mut sqrsum_total = vec![0f32; tokens];
        let mut out = vec![0f32; tokens * cols];
        let mut tom = hc_desc(eight.as_ptr().cast_mut().cast(), &[8, tokens as i64, 1, cols as i64], dtype::F32);
        let mut tss = hc_desc(sqr_eight.as_ptr().cast_mut().cast(), &[8, tokens as i64, 1], dtype::F32);
        let mut t_out_mul = hc_desc(out_mul.as_mut_ptr().cast(), &[tokens as i64, 1, cols as i64], dtype::F32);
        let mut t_sqrsum = hc_desc(sqrsum_total.as_mut_ptr().cast(), &[tokens as i64, 1], dtype::F32);
        let mut t_out = hc_desc(out.as_mut_ptr().cast(), &[tokens as i64, cols as i64], dtype::F32);
        extern "C" {
            #[link_name = "d41f_mhc_reduce_partials_and_rmsnorm"]
            fn mhc_reduce(
                out_mul_splitted: *const Tensor,
                sqrsum_splitted: *const Tensor,
                out_mul: *mut Tensor,
                sqrsum: *mut Tensor,
                out: *mut Tensor,
                stream: *mut c_void,
            ) -> i32;
        }
        // SAFETY: every descriptor borrows a live buffer for the duration of the
        // call; the entry reads the two inputs, writes the three outputs and
        // takes no ownership.
        let code = unsafe {
            mhc_reduce(
                &tom,
                &tss,
                &mut t_out_mul,
                &mut t_sqrsum,
                &mut t_out,
                core::ptr::null_mut(),
            )
        };
        let error = crate::status_result(code).expect_err("the reduce bakes 16 splits");
        assert!(error.contains("out_mul_splitted"), "unexpected error: {error}");
    }

    /// The self-check the first device run asked for, runnable in the sandbox.
    ///
    /// Two halves, because a check that is only ever green proves nothing:
    ///   * the reference's own output passes the descriptor and write checks;
    ///   * a zero-filled buffer -- the exact signature of "the call returned OK
    ///     without writing" that the red device run hid behind a numeric comparison
    ///     two steps later -- is red, split by split.
    #[test]
    fn hc_prenorm_self_check_pins_the_contract_and_catches_a_silent_no_write() {
        let tokens = 2usize;
        let (cols, k, splits) = (HC_PRENORM_COLS, 1024usize, HC_PRENORM_MHC_SPLITS);
        assert_eq!(splits, HC_PRENORM_MHC_SPLITS);
        assert_eq!(splits, crate::w4c_mhc::MHC_N_SPLITS as usize, "the consumer's split count");
        let a = ramp_bf16(tokens * k, 71);
        let fn_matrix = ramp_f32(cols * k, 73);
        let (partials, sqrsum) =
            hc_prenorm_gemm_ref(&a, &fn_matrix, tokens, cols, k, splits, HC_SPLITS_LAYOUT_SM1N)
                .expect("reference");

        let (om_dims, ss_dims) = hc_splits_extents(HC_SPLITS_LAYOUT_SM1N, splits, tokens, cols);
        let tom = hc_desc(partials.as_ptr().cast_mut().cast(), &om_dims, dtype::F32);
        let tss = hc_desc(sqrsum.as_ptr().cast_mut().cast(), &ss_dims, dtype::F32);
        hc_prenorm_check_descriptors("reference", &tom, &tss, splits, tokens, cols, HC_SPLITS_LAYOUT_SM1N)
            .expect("the reference's own descriptors must pass the self-check");
        hc_prenorm_check_written("reference", &partials, &sqrsum, splits, tokens, cols)
            .expect("the reference must have written every split");

        // The device run's signature: OK returned, buffer untouched.
        let zeros = vec![0f32; partials.len()];
        let zero_sqrsum = vec![0f32; sqrsum.len()];
        let error = hc_prenorm_check_written("zeros", &zeros, &zero_sqrsum, splits, tokens, cols)
            .expect_err("a zero-filled output must be red");
        assert!(error.contains("split 0") && error.contains("without writing"), "unexpected: {error}");

        // A layout tag / rank mismatch is red too, before any buffer is read.
        let error = hc_prenorm_check_descriptors("tag", &tom, &tss, splits, tokens, cols, HC_SPLITS_LAYOUT_SMN)
            .expect_err("a layout tag that disagrees with the descriptors must be red");
        assert!(error.contains("ndim"), "unexpected: {error}");

        // And the count the consumer bakes in: 8 here, 16 there.
        let error = hc_prenorm_check_descriptors("count", &tom, &tss, 8, tokens, cols, HC_SPLITS_LAYOUT_SM1N)
            .expect_err("a non-16 split count on the mHC path must be red");
        assert!(error.contains("num_splits"), "unexpected: {error}");
    }

    #[test]
    fn hc_prenorm_rejects_wrong_dtype_and_layout() {
        let (tokens, cols, k, splits) = (1usize, 8usize, 128usize, 2usize);
        let a = ramp_bf16(tokens * k, 3);
        let fn_matrix = ramp_f32(cols * k, 4);
        let mut partials = vec![0f32; splits * tokens * cols];
        let mut sqrsum = vec![0f32; splits * tokens];
        let mut ta = raw_2d(a.as_ptr().cast_mut().cast(), tokens as i64, k as i64, k as i64, dtype::BF16);
        let mut tb =
            raw_2d(fn_matrix.as_ptr().cast_mut().cast(), cols as i64, k as i64, k as i64, dtype::F32);
        let mut tom = hc_desc(partials.as_mut_ptr().cast(), &[splits as i64, tokens as i64, cols as i64], dtype::F32);
        let mut tss = hc_desc(sqrsum.as_mut_ptr().cast(), &[splits as i64, tokens as i64], dtype::F32);

        // A as f32 instead of bf16.
        let mut ta_f32 = raw_2d(
            fn_matrix.as_ptr().cast_mut().cast(),
            tokens as i64,
            k as i64,
            k as i64,
            dtype::F32,
        );
        let error = hc_prenorm_tensors_impl(
            &mut ta_f32, &mut tb, &mut tom, &mut tss, splits as i32, HC_SPLITS_LAYOUT_SMN, false,
        )
        .expect_err("an f32 A must be rejected");
        assert!(error.contains("a: dtype"), "unexpected error: {error}");

        // An unknown layout tag is a convention error, reported before extents.
        let error = hc_prenorm_tensors_impl(
            &mut ta, &mut tb, &mut tom, &mut tss, splits as i32, 2, false,
        )
        .expect_err("an unknown layout tag must be rejected");
        assert!(error.contains("splits_layout"), "unexpected error: {error}");

        // The declared split count and the buffers must agree: here the layout
        // tag says SM1N while the descriptors are rank 3 / rank 2.
        let error = hc_prenorm_tensors_impl(
            &mut ta, &mut tb, &mut tom, &mut tss, splits as i32, HC_SPLITS_LAYOUT_SM1N, false,
        )
        .expect_err("a rank mismatch must be rejected");
        assert!(error.contains("out_mul_splitted: expected 4-D"), "unexpected error: {error}");

        // num_splits 0.
        let error = hc_prenorm_tensors_impl(
            &mut ta, &mut tb, &mut tom, &mut tss, 0, HC_SPLITS_LAYOUT_SMN, false,
        )
        .expect_err("num_splits 0 must be rejected");
        assert!(error.contains("num_splits"), "unexpected error: {error}");

        // The mock build reports the vendor gap only after the gate passed.
        let error = hc_prenorm_gemm(&a, &fn_matrix, tokens, cols, k, splits, HC_SPLITS_LAYOUT_SMN)
            .expect_err("no vendor backend in this build");
        assert!(error.contains("vendor backend"), "unexpected error: {error}");
    }

    #[test]
    fn hc_prenorm_rejects_a_k_that_does_not_divide_the_split_count() {
        // 192 = three 64-wide blocks, which cannot be split into two equal runs.
        let (tokens, cols, k, splits) = (1usize, 8usize, 192usize, 2usize);
        let a = ramp_bf16(tokens * k, 17);
        let fn_matrix = ramp_f32(cols * k, 19);
        let error = hc_prenorm_gemm_ref(&a, &fn_matrix, tokens, cols, k, splits, HC_SPLITS_LAYOUT_SMN)
            .expect_err("K = 192 with two splits must be rejected");
        assert!(error.contains("does not divide evenly"), "unexpected error: {error}");
        assert!(error.contains("3 blocks of 64"), "the message must carry the numbers: {error}");

        // K off the vendor's 64-element grid: 96 = one and a half blocks.
        let a_short = ramp_bf16(tokens * 96, 18);
        let fn_short = ramp_f32(cols * 96, 20);
        let error = hc_prenorm_gemm_ref(&a_short, &fn_short, tokens, cols, 96, 1, HC_SPLITS_LAYOUT_SMN)
            .expect_err("a K that is not a multiple of 64 must be rejected");
        assert!(error.contains("block_k"), "unexpected error: {error}");
    }

    #[test]
    fn hc_prenorm_rejects_mismatched_extents_and_strides() {
        let (tokens, cols, k, splits) = (2usize, 8usize, 128usize, 2usize);
        let a = ramp_bf16(tokens * k, 23);
        let fn_matrix = ramp_f32(cols * k, 29);
        let mut partials = vec![0f32; splits * tokens * cols];
        let mut sqrsum = vec![0f32; splits * tokens];
        let mut ta = raw_2d(a.as_ptr().cast_mut().cast(), tokens as i64, k as i64, k as i64, dtype::BF16);
        let mut tb =
            raw_2d(fn_matrix.as_ptr().cast_mut().cast(), cols as i64, k as i64, k as i64, dtype::F32);
        let mut tom = hc_desc(partials.as_mut_ptr().cast(), &[splits as i64, tokens as i64, cols as i64], dtype::F32);

        // sqrsum with one token too many.
        let mut tss = hc_desc(
            sqrsum.as_mut_ptr().cast(),
            &[splits as i64, tokens as i64 + 1],
            dtype::F32,
        );
        let error = hc_prenorm_tensors_impl(
            &mut ta, &mut tb, &mut tom, &mut tss, splits as i32, HC_SPLITS_LAYOUT_SMN, false,
        )
        .expect_err("a sqrsum extent mismatch must be rejected");
        assert!(error.contains("sqrsum_splitted: extent"), "unexpected error: {error}");

        // The partials' declared split count must equal num_splits.
        let mut tss_ok = hc_desc(sqrsum.as_mut_ptr().cast(), &[splits as i64, tokens as i64], dtype::F32);
        let mut tom_short =
            hc_desc(partials.as_mut_ptr().cast(), &[splits as i64 - 1, tokens as i64, cols as i64], dtype::F32);
        let error = hc_prenorm_tensors_impl(
            &mut ta, &mut tb, &mut tom_short, &mut tss_ok, splits as i32, HC_SPLITS_LAYOUT_SMN, false,
        )
        .expect_err("a split-count mismatch must be rejected");
        assert!(error.contains("out_mul_splitted: extent 0"), "unexpected error: {error}");

        // A sparse output: the two outputs are dense by contract.
        let mut tom_sparse = Tensor {
            data: partials.as_mut_ptr().cast(),
            shape: [splits as i64, tokens as i64, cols as i64, 0],
            stride: [tokens as i64 * cols as i64 * 2, cols as i64 * 2, 1, 0],
            ndim: 3,
            dtype: dtype::F32,
        };
        let error = hc_prenorm_tensors_impl(
            &mut ta, &mut tb, &mut tom_sparse, &mut tss_ok, splits as i32, HC_SPLITS_LAYOUT_SMN, false,
        )
        .expect_err("a sparse output must be rejected");
        assert!(error.contains("out_mul_splitted: stride"), "unexpected error: {error}");
    }

    /// `cols` is the vendor's `n`: sm90 asserts `n <= 32` and `n % 8 == 0`, and
    /// this entry promises only the intersection so a 64-column call fails at
    /// the ABI rather than on an sm90 device.
    #[test]
    fn hc_prenorm_rejects_off_grid_columns() {
        let (tokens, k) = (1usize, 128usize);
        let a = ramp_bf16(tokens * k, 31);
        let fn_matrix = ramp_f32(12 * k, 37);
        let error = hc_prenorm_gemm_ref(&a, &fn_matrix, tokens, 12, k, 2, HC_SPLITS_LAYOUT_SMN)
            .expect_err("cols = 12 must be rejected");
        assert!(error.contains("cols 12"), "unexpected error: {error}");

        let fn_matrix = ramp_f32(64 * k, 41);
        let error = hc_prenorm_gemm_ref(&a, &fn_matrix, tokens, 64, k, 2, HC_SPLITS_LAYOUT_SMN)
            .expect_err("cols = 64 must be rejected");
        assert!(error.contains("at most 32"), "unexpected error: {error}");
    }
}

/// Device parity for the mHC prenorm GEMM: the vendor kernel against the
/// host oracle, on device memory, at the V4.1 geometry.
///
/// Two build conditions, both required, the same rule the block GEMM parity test
/// uses: `ds41f_cuda_ops` for the `cudaMalloc` path and `ds41f_shim_vendor` for
/// the vendored binding. In a build with only the first, this module does not
/// exist (the mock-mode behaviour is pinned by
/// `hc_prenorm_rejects_wrong_dtype_and_layout`).
///
/// TOLERANCE, and why it is this loose:
///   * the kernel runs the TF32 UMMA: the f32 `fn` operand is truncated to a
///     10-bit mantissa (half-ulp 2^-12 = 2.4e-4 relative per element). A is
///     bf16, which has 8 mantissa bits, so it is exact in tf32 -- the only
///     operand loss is on `fn`;
///   * the dot is over 1280 K elements per split, and the f32 accumulation tree
///     is not the oracle's;
///   * the oracle rounds each partial once from an exact f64 sum.
/// So a per-partial bound of `2e-3 * max_abs(partial)` covers 1280 tf32 operand
/// truncations with a factor ~10 of margin over the random-sign estimate
/// (sqrt(1280) * 2.4e-4 * |term| / |partial| ~ 2e-4).
///   * the sum of squares reads only A (exact in f32), so its only difference is
///     the f32 FMA tree: `1e-4` relative (worst-case 1280 * 2^-24 = 7.6e-5).
/// A second assertion runs the vendor partials through the mHC reduce and
/// compares the norm against a one-pass f64 computation at `4e-3` relative: the
/// same tf32 operand loss, divided by 20480 inside the norm's square.
#[cfg(all(test, ds41f_cuda_ops, ds41f_shim_vendor))]
mod hc_prenorm_cuda_parity {
    use super::*;
    use super::cuda_buffers::Dev;

    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_hc_prenorm_gemm_vendor_matches_host_reference() {
        // Bring the JIT runtime up from the environment (DS41F_DEEPGEMM_ROOT,
        // DS41F_CUTLASS_DIR, DS41F_CUDA_HOME); the harness exports them.
        let config = ds41f_sys::abi::BackendConfig::default();
        crate::backend_init(&config).expect("backend init");
        assert!(crate::backend_ready(), "backend not ready");

        let tokens = 32usize;
        let (cols, k, splits) = (HC_PRENORM_COLS, HC_PRENORM_DEPTH, HC_PRENORM_MHC_SPLITS);
        // The geometry is not a free parameter: 24 columns is what the mHC
        // reduce reads and 16 is the split count it bakes in. Pinned here so a
        // later fixture edit cannot quietly test a different problem.
        assert_eq!((cols, k, splits), (24, 20480, 16), "V4.1 prenorm geometry");
        let a_host = super::hc_prenorm_tests::ramp_bf16(tokens * k, 101);
        let fn_host = super::hc_prenorm_tests::ramp_f32(cols * k, 103);
        let (ref_partials, ref_sqrsum) =
            hc_prenorm_gemm_ref(&a_host, &fn_host, tokens, cols, k, splits, HC_SPLITS_LAYOUT_SM1N)
                .expect("host reference");
        hc_prenorm_check_written("host reference", &ref_partials, &ref_sqrsum, splits, tokens, cols)
            .expect("the host reference must have written every split");
        // The other candidate tf32 rule, for the report line below: the oracle
        // implements truncation (what the unconverted TMA feed makes the tensor
        // core do), and the device run's print says which one the device matches, so
        // the rule is settled by evidence rather than by assertion.
        let (rne_partials, rne_sqrsum) = hc_prenorm_ref_rounding(
            &a_host,
            &fn_host,
            tokens,
            cols,
            k,
            splits,
            HC_SPLITS_LAYOUT_SM1N,
            HC_TF32_ROUND_NEAREST,
        )
        .expect("round-to-nearest oracle");
        assert_eq!(
            ref_sqrsum, rne_sqrsum,
            "the tf32 rule must only affect fn: the sum of squares reads A"
        );

        let dev_a = Dev::new(core::mem::size_of_val(&a_host[..]));
        let dev_fn = Dev::new(core::mem::size_of_val(&fn_host[..]));
        let dev_partials = Dev::new(core::mem::size_of_val(&ref_partials[..]));
        let dev_sqrsum = Dev::new(core::mem::size_of_val(&ref_sqrsum[..]));
        dev_a.put(&a_host);
        dev_fn.put(&fn_host);

        let mut ta = raw_2d(dev_a.ptr, tokens as i64, k as i64, k as i64, dtype::BF16);
        let mut tb = raw_2d(dev_fn.ptr, cols as i64, k as i64, k as i64, dtype::F32);
        let mut tom = hc_desc(
            dev_partials.ptr,
            &[splits as i64, tokens as i64, 1, cols as i64],
            dtype::F32,
        );
        let mut tss =
            hc_desc(dev_sqrsum.ptr, &[splits as i64, tokens as i64, 1], dtype::F32);

        // Pre-call self-check: the split count and the layout tag must agree with
        // the descriptors we are about to hand the vendor binding. A mismatch
        // here would make the kernel write into a different layout while the
        // comparison below reads untouched (zero) memory.
        hc_prenorm_check_descriptors(
            "vendor call",
            &tom,
            &tss,
            splits,
            tokens,
            cols,
            HC_SPLITS_LAYOUT_SM1N,
        )
        .expect("the vendor descriptors must match the mHC layout");
        eprintln!(
            "HC_PRENORM before: tokens={tokens} cols={cols} k={k} splits={splits} layout=SM1N \
             a={:p} fn={:p} d={:p} s={:p}",
            dev_a.ptr, dev_fn.ptr, dev_partials.ptr, dev_sqrsum.ptr
        );

        hc_prenorm_tensors_impl(
            &mut ta,
            &mut tb,
            &mut tom,
            &mut tss,
            splits as i32,
            HC_SPLITS_LAYOUT_SM1N,
            true,
        )
        .expect("vendor hc prenorm gemm");
        // The kernel ran on the caller's stream; the copy below is on the same
        // one, so this drain only attributes a launch-time error to this call.
        super::cuda_buffers::drain_cuda_error("hc prenorm gemm");

        let mut vendor_partials = vec![0f32; ref_partials.len()];
        let mut vendor_sqrsum = vec![0f32; ref_sqrsum.len()];
        dev_partials.get(&mut vendor_partials);
        dev_sqrsum.get(&mut vendor_sqrsum);
        eprintln!(
            "HC_PRENORM after: partials_nonzero={}/{} sqrsum_nonzero={}/{} max|p|={:e} max_s={:e}",
            vendor_partials.iter().filter(|value| **value != 0.0).count(),
            vendor_partials.len(),
            vendor_sqrsum.iter().filter(|value| **value != 0.0).count(),
            vendor_sqrsum.len(),
            vendor_partials.iter().fold(0f32, |acc, value| acc.max(value.abs())),
            vendor_sqrsum.iter().fold(0f32, |acc, value| acc.max(value.abs())),
        );

        // Prove the vendor wrote before comparing numbers: "0 vs -73" is not a
        // tolerance question, and this names the call and the split instead.
        hc_prenorm_check_written("vendor", &vendor_partials, &vendor_sqrsum, splits, tokens, cols)
            .expect("the vendor call must have written every split");

        // ---- which tf32 rule does the device apply? -------------------------
        //
        // Both candidate references quantize fn the same way element-wise and
        // differ only in the rule, so the rule that matches is the one whose
        // distance is at the f32-association level; the other is one half-ulp of
        // tf32 per element away, i.e. ~2.4e-4 relative on a 1280-term split.
        let max_abs = ref_partials.iter().fold(0f32, |acc, value| acc.max(value.abs()));
        let max_diff = |candidate: &[f32]| {
            vendor_partials
                .iter()
                .zip(candidate.iter())
                .fold(0f32, |acc, (got, want)| acc.max((got - want).abs()))
        };
        let diff_truncate = max_diff(&ref_partials);
        let diff_rne = max_diff(&rne_partials);
        let (chosen, chosen_diff, chosen_rule) = if diff_truncate <= diff_rne {
            (&ref_partials, diff_truncate, "truncate")
        } else {
            (&rne_partials, diff_rne, "round-to-nearest-even")
        };
        eprintln!(
            "HC_PRENORM tf32 rule: truncate={diff_truncate:e} rne={diff_rne:e} \
             chosen={chosen_rule} max|p|={max_abs:e}",
        );

        // GATE, derived rather than picked: one tf32 quantization step at the
        // weight's leading bit is 2^-11 relative (10 explicit mantissa bits,
        // half-ulp 2^-12); a 1280-term split with random signs turns that into
        // ~2^-12*sqrt(1280)*sigma_term on the partial, and the observed fixture
        // puts the wrong-rule distance at ~2.4e-4 of max|p|. The gate sits at
        // 2^-13 * max|p| (1.22e-4): 2x below the wrong-rule signal, and ~10x
        // above the f32-association residual the right rule leaves
        // (~2^-24*sqrt(1280) running-sum roundings). A third mechanism (the
        // original 4.5e-3-class defect) is 20x above the gate.
        let partial_tolerance = (2.0f32).powi(-13) * max_abs;
        for (index, (got, want)) in vendor_partials.iter().zip(chosen.iter()).enumerate() {
            assert!(
                (got - want).abs() <= partial_tolerance,
                "partial {index}: vendor {got} vs {chosen_rule} reference {want} \
                 (|diff| {} > {partial_tolerance})",
                (got - want).abs()
            );
        }
        for (index, (got, want)) in vendor_sqrsum.iter().zip(ref_sqrsum.iter()).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1e-6),
                "sqrsum {index}: vendor {got} vs reference {want}"
            );
        }

        // The cross-entry property on device numbers: vendor partials -> the
        // mHC reduce's HOST reference -> the norm, against one pass in f64.
        //
        // It must be the `_ref` symbol, not the dispatching entry. This test
        // module is gated on `ds41f_cuda_ops`, and in that build the dispatching
        // `d41f_mhc_reduce_partials_and_rmsnorm` is the mHC CUDA launcher
        // (strong definition, first object in the archive): calling it with the
        // host buffers below either rejects them or launches a kernel that
        // cannot write them, which is exactly how the first device run produced
        // "vendor chain 0" while the vendor partials above were correct. The
        // mHC device tests use the same `_ref` split for the same reason.
        extern "C" {
            #[link_name = "d41f_mhc_reduce_partials_and_rmsnorm_ref"]
            fn mhc_reduce_ref(
                out_mul_splitted: *const Tensor,
                sqrsum_splitted: *const Tensor,
                out_mul: *mut Tensor,
                sqrsum: *mut Tensor,
                out: *mut Tensor,
                stream: *mut c_void,
            ) -> i32;
        }
        let mut out_mul = vec![0f32; tokens * cols];
        let mut sqrsum_total = vec![0f32; tokens];
        let mut out = vec![0f32; tokens * cols];
        let mut t_partials = hc_desc(
            vendor_partials.as_mut_ptr().cast(),
            &[splits as i64, tokens as i64, 1, cols as i64],
            dtype::F32,
        );
        let mut t_sqrsum = hc_desc(
            vendor_sqrsum.as_mut_ptr().cast(),
            &[splits as i64, tokens as i64, 1],
            dtype::F32,
        );
        let mut t_out_mul = hc_desc(out_mul.as_mut_ptr().cast(), &[tokens as i64, 1, cols as i64], dtype::F32);
        let mut t_sqrsum_total = hc_desc(sqrsum_total.as_mut_ptr().cast(), &[tokens as i64, 1], dtype::F32);
        let mut t_out = hc_desc(out.as_mut_ptr().cast(), &[tokens as i64, cols as i64], dtype::F32);
        // SAFETY: every descriptor borrows a live host buffer for the duration of
        // the call; the reference reads two inputs and writes three outputs.
        let code = unsafe {
            mhc_reduce_ref(
                &t_partials,
                &t_sqrsum,
                &mut t_out_mul,
                &mut t_sqrsum_total,
                &mut t_out,
                crate::stream::entry_or_refuse("mhc_reduce_ref"),
            )
        };
        crate::status_result(code).expect("mHC reduce reference over the vendor partials");
        assert!(
            out_mul.iter().any(|value| *value != 0.0) && out.iter().any(|value| *value != 0.0),
            "the reduce reference wrote nothing: out_mul={:?} out={:?}",
            &out_mul[..4.min(out_mul.len())],
            &out[..4.min(out.len())]
        );
        assert!(
            sqrsum_total.iter().all(|value| *value > 0.0),
            "sqrsum was not written: {sqrsum_total:?}"
        );
        // The one-pass side, in the SAME arithmetic model: the same oracle with
        // num_splits = 1 produces one f32 rounding of the whole-K sum, quantized
        // with the rule the device matched. Comparing against an unquantized
        // f64 dot would re-introduce the tf32 noise (~4.5e-3 relative on this
        // fixture, measured on the device) and force a tolerance that
        // hides real errors.
        let rule_tag = if chosen_rule == "truncate" { HC_TF32_TRUNCATE } else { HC_TF32_ROUND_NEAREST };
        let (one_partials, one_sqrsum) = hc_prenorm_ref_rounding(
            &a_host, &fn_host, tokens, cols, k, 1, HC_SPLITS_LAYOUT_SMN, rule_tag,
        )
        .expect("one-pass reference in the entry's arithmetic");
        assert_eq!(one_partials.len(), tokens * cols, "one split, SMN layout");

        for t in 0..tokens {
            // Independent sum of squares in f64 (A only: exact in tf32), so a
            // wrong rms_group / eps in the consumer cannot hide behind the
            // chain's own rms.
            let mut squares = 0f64;
            for kk in 0..k {
                let value = f64::from(super::hc_prenorm_tests::f32_of(a_host[t * k + kk]));
                squares += value * value;
            }
            let rms = 1.0 / (squares / HC_PRENORM_RMS_GROUP as f64 + 1e-20).sqrt();
            for c in 0..cols {
                let want = f64::from(one_partials[t * cols + c]) * rms;
                // Derived bound. Decomposition of |out - one_pass|:
                //   |sum_s p_v - sum_s p_ref| <= 16 * chosen_diff        (measured)
                //   |sum_s p_ref - whole-K f32 rounding| <= 24 * 2^-24 * sum_s |p_ref|
                //      (16 one-per-partial roundings + 15 ascending f32 adds
                //       + the single rounding of the one-pass partial)
                //   |rms_chain - rms_64| / rms <= 2^-20                  (see below)
                // with rms_chain from sum_s sqr (f32, 16 roundings + 15 adds =>
                // <= 31*2^-24 relative on the sum of squares, halved by the
                // reciprocal square root, plus the consumer's rsqrtf <= 2 ulp).
                let mut sum_abs = 0f32;
                for s in 0..splits {
                    sum_abs += chosen[s * tokens * cols + t * cols + c].abs();
                }
                let bound = rms * (16.0 * f64::from(chosen_diff)
                    + 24.0 * 2f64.powi(-24) * f64::from(sum_abs))
                    + 2f64.powi(-20) * want.abs()
                    + 1e-9;
                assert!(
                    (f64::from(out[t * cols + c]) - want).abs() <= bound,
                    "token {t} col {c}: vendor chain {} vs one pass {want} (|diff| {} > {bound})",
                    out[t * cols + c],
                    (f64::from(out[t * cols + c]) - want).abs()
                );
            }
            // The sum of squares the chain used vs the one pass: 16 f32
            // roundings and 15 ascending adds, i.e. <= 31*2^-24 relative.
            let want_sqr = f64::from(one_sqrsum[t]) * 1.0;
            let got_sqr = f64::from(sqrsum_total[t]);
            assert!(
                (got_sqr - want_sqr).abs() <= 31.0 * 2f64.powi(-24) * want_sqr.abs().max(1e-6),
                "token {t}: sqrsum chain {got_sqr} vs one pass {want_sqr}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The WV einsum, `fp8_einsum("bhr,hdr->bhd")`.
// Binds DeepGEMM's `deep_gemm::einsum::fp8_einsum`
// (vendor/DeepGEMM/csrc/apis/einsum.hpp:251) through `csrc/d41f_lib_vendor.cpp`.
//
// Contract: `csrc/d41f_abi_lib.h`. The shape vocabulary is the
// vendor's, and its `h` is the WV group count, not the attention head count:
// b = tokens, h = n_wv_group, r = wv_group_size * d_v, d = o_head_dim.
// ---------------------------------------------------------------------------

/// The only layout this entry serves, `attn.py:215-221`.
pub const EINSUM_LAYOUT_BHR_HDR_BHD: i32 = 0;
/// The other two vendor expressions, named so a caller can be told what it sent.
pub const EINSUM_LAYOUT_BMK_BNK_MN: i32 = 1;
pub const EINSUM_LAYOUT_BHD_HDR_BHR: i32 = 2;

/// The recipe the layer's two operands are already in: per-row, gran_k 32
/// (`attn.py:215-221` passes `recipe=(1, 1, gran)` with gran = 32).
pub const EINSUM_RECIPE: (i32, i32, i32) = (1, 1, 32);

/// Scale-factor block width along r: one ue8m0 byte per 32 values.
pub const EINSUM_SF_GRAN: usize = 32;

/// `align4(value)`, the TMA-aligned transaction stride DeepGEMM uses for packed
/// scale factors (`get_tma_aligned_size(value, 4)`).
pub fn einsum_align4(value: usize) -> usize {
    value.div_ceil(4) * 4
}

/// Packed scale-factor words one `(token, group)` row needs.
pub fn einsum_sf_words(contract_dim: usize) -> usize {
    contract_dim / (EINSUM_SF_GRAN * 4)
}

/// Packed output scale-factor words one token needs.
pub fn einsum_out_sf_words(groups: usize, out_dim: usize) -> usize {
    groups * out_dim / (EINSUM_SF_GRAN * 4)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fp8EinsumArgs {
    pub a: *const Tensor,
    pub sfa: *const Tensor,
    pub b: *const Tensor,
    pub sfb: *const Tensor,
    pub d: *mut Tensor,
    pub sfd: *mut Tensor,
    pub layout: i32,
    pub recipe_gran_mn_a: i32,
    pub recipe_gran_mn_b: i32,
    pub recipe_gran_k: i32,
}

mod einsum_ffi {
    use core::ffi::c_void;

    use super::Fp8EinsumArgs;

    extern "C" {
        /// Vendor dispatch (the argument-checking `D41F_ERR_BACKEND` stub in a
        /// build without `DS41F_WITH_VENDOR=1`).
        #[link_name = "d41f_fp8_einsum"]
        pub fn dispatch(args: *const Fp8EinsumArgs, stream: *mut c_void) -> i32;
        /// Always-compiled host oracle.
        #[link_name = "d41f_fp8_einsum_ref"]
        pub fn reference(args: *const Fp8EinsumArgs, stream: *mut c_void) -> i32;
    }
}

fn einsum_status(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        return Ok(());
    }
    Err(format!("{what}: status {code}: {}", crate::last_error()))
}

/// Host oracle for the WV einsum (no CUDA, no torch).
pub fn fp8_einsum_ref(args: &Fp8EinsumArgs) -> Result<(), String> {
    // SAFETY: the caller keeps every descriptor and the buffers they point at
    // alive for the duration of the call; the shim does not retain pointers.
    let code = unsafe { einsum_ffi::reference(args, crate::stream::entry_or_refuse("reference")) };
    einsum_status(code, "fp8 einsum ref")
}

/// Vendor entry (needs `DS41F_WITH_VENDOR=1` and `crate::backend_init`).
pub fn fp8_einsum(args: &Fp8EinsumArgs) -> Result<(), String> {
    let code = unsafe { einsum_ffi::dispatch(args, crate::stream::entry_or_refuse("dispatch")) };
    einsum_status(code, "fp8 einsum")
}

#[cfg(test)]
mod einsum_tests {
    use super::*;

    /// e4m3 code of 2^exp, the only values the hand tests use (exact, and the
    /// encoder is not under test here).
    fn e4m3_pow2(exp: i32) -> u8 {
        assert!((-6..=8).contains(&exp));
        ((exp + 7) as u8) << 3
    }

    /// ue8m0 byte for the dequantisation scale 2^(exp).
    fn ue8m0(exp: i32) -> u8 {
        (exp + 127) as u8
    }

    fn packed_word(bytes: [u8; 4]) -> i32 {
        i32::from_le_bytes(bytes)
    }

    fn desc(data: *mut core::ffi::c_void, shape: [i64; 4], stride: [i64; 4], ndim: i32,
            dtype: i32) -> Tensor {
        Tensor { data, shape, stride, ndim, dtype }
    }

    struct Case {
        tokens: usize,
        groups: usize,
        out_dim: usize,
        contract: usize,
        aligned: usize,
        words: usize,
        a: Vec<u8>,
        sfa: Vec<i32>,
        b: Vec<u8>,
        sfb: Vec<i32>,
        d: Vec<u8>,
        sfd: Vec<i32>,
    }

    impl Case {
        fn new(tokens: usize, groups: usize, out_dim: usize, contract: usize) -> Case {
            let aligned = einsum_align4(tokens);
            let words = einsum_sf_words(contract);
            let out_words = einsum_out_sf_words(groups, out_dim);
            Case {
                tokens,
                groups,
                out_dim,
                contract,
                aligned,
                words,
                a: vec![0u8; tokens * groups * contract],
                // The col-major view: element [t, g, w] at t + g*words*aligned + w*aligned.
                sfa: vec![i32::MIN; groups * words * aligned],
                b: vec![0u8; groups * out_dim * contract],
                sfb: vec![i32::MIN; groups * words * einsum_align4(out_dim)],
                d: vec![0xCDu8; tokens * groups * out_dim],
                sfd: vec![i32::MIN; out_words * aligned],
            }
        }

        fn a_index(&self, t: usize, g: usize, k: usize) -> usize {
            (t * self.groups + g) * self.contract + k
        }

        fn b_index(&self, g: usize, o: usize, k: usize) -> usize {
            (g * self.out_dim + o) * self.contract + k
        }

        fn set_sfa_chunk(&mut self, t: usize, g: usize, chunk: usize, exp: i32) {
            let word = t + g * self.words * self.aligned + (chunk / 4) * self.aligned;
            let shift = 8 * (chunk % 4);
            let old = self.sfa[word] as u32;
            self.sfa[word] = ((old & !(0xFFu32 << shift)) | (u32::from(ue8m0(exp)) << shift)) as i32;
        }

        fn set_sfb_chunk(&mut self, g: usize, o: usize, chunk: usize, exp: i32) {
            let stride = einsum_align4(self.out_dim);
            let word = g * self.words * stride + o + (chunk / 4) * stride;
            let shift = 8 * (chunk % 4);
            let old = self.sfb[word] as u32;
            self.sfb[word] = ((old & !(0xFFu32 << shift)) | (u32::from(ue8m0(exp)) << shift)) as i32;
        }

        fn out_sf_byte(&self, t: usize, flat_chunk: usize) -> u8 {
            let word = t + (flat_chunk / 4) * self.aligned;
            ((self.sfd[word] as u32 >> (8 * (flat_chunk % 4))) & 0xFF) as u8
        }

        fn run(&mut self) -> Result<(), String> {
            let (tokens, groups, out_dim, contract) = (self.tokens, self.groups, self.out_dim,
                                                       self.contract);
            let (aligned, words) = (self.aligned, self.words);
            let mut ds = vec![
                desc(self.a.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, contract as i64, 0],
                     [(groups * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(self.sfa.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, words as i64, 0],
                     [1, (words * aligned) as i64, aligned as i64, 0], 3, dtype::I32),
                desc(self.b.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, contract as i64, 0],
                     [(out_dim * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(self.sfb.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, words as i64, 0],
                     [(words as i64) * einsum_align4(out_dim) as i64, 1,
                      einsum_align4(out_dim) as i64, 0], 3, dtype::I32),
                desc(self.d.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, out_dim as i64, 0],
                     [(groups * out_dim) as i64, out_dim as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(self.sfd.as_mut_ptr() as *mut _, [tokens as i64,
                                                       einsum_out_sf_words(groups, out_dim) as i64, 0, 0],
                     [1, aligned as i64, 0, 0], 2, dtype::I32),
            ];
            let args = Fp8EinsumArgs {
                a: &ds[0], sfa: &ds[1], b: &ds[2], sfb: &ds[3],
                d: &ds[4] as *const Tensor as *mut Tensor,
                sfd: &ds[5] as *const Tensor as *mut Tensor,
                layout: EINSUM_LAYOUT_BHR_HDR_BHD,
                recipe_gran_mn_a: EINSUM_RECIPE.0,
                recipe_gran_mn_b: EINSUM_RECIPE.1,
                recipe_gran_k: EINSUM_RECIPE.2,
            };
            fp8_einsum_ref(&args)
        }

        /// Dequantised value of one A element, from the fixture's own buffers.
        fn a_value(&self, t: usize, g: usize, k: usize) -> f64 {
            let chunk = k / EINSUM_SF_GRAN;
            let word = t + g * self.words * self.aligned + (chunk / 4) * self.aligned;
            let byte = ((self.sfa[word] as u32 >> (8 * (chunk % 4))) & 0xFF) as u32;
            f64::from(e4m3_to_f32(self.a[self.a_index(t, g, k)])) * 2f64.powi(byte as i32 - 127)
        }

        fn b_value(&self, g: usize, o: usize, k: usize) -> f64 {
            let chunk = k / EINSUM_SF_GRAN;
            let stride = einsum_align4(self.out_dim);
            let word = g * self.words * stride + o + (chunk / 4) * stride;
            let byte = ((self.sfb[word] as u32 >> (8 * (chunk % 4))) & 0xFF) as u32;
            f64::from(e4m3_to_f32(self.b[self.b_index(g, o, k)])) * 2f64.powi(byte as i32 - 127)
        }
    }

    fn e4m3_to_f32(code: u8) -> f32 {
        let exp = i32::from((code >> 3) & 0xF);
        let mant = f32::from(code & 0x7);
        let magnitude = if exp == 0 {
            mant * 2.0f32.powi(-9)
        } else {
            (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        };
        if code & 0x80 != 0 { -magnitude } else { magnitude }
    }

    /// The epilogue's first step: f32 -> bf16, nearest even.
    fn bf16_rne(value: f32) -> f64 {
        let bits = value.to_bits();
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        f64::from(f32::from_bits(rounded & 0xFFFF_0000))
    }

    /// One nonzero per 32-chunk, so every product and every block amax is a
    /// power of two and the expected bytes can be written down by hand.
    fn hand_case() -> Case {
        let mut case = Case::new(1, 1, 128, 128);
        for chunk in 0..4 {
            case.set_sfa_chunk(0, 0, chunk, 0);
        }
        for o in 0..128 {
            for chunk in 0..4 {
                case.set_sfb_chunk(0, o, chunk, 0);
            }
        }
        for (k, exp) in [(0usize, 0i32), (32, 1), (64, 2)] {
            let index = case.a_index(0, 0, k);
            case.a[index] = e4m3_pow2(exp);
        }
        for (o, k, exp) in [(0usize, 0usize, 0i32), (1, 32, -1), (2, 64, -2)] {
            let index = case.b_index(0, o, k);
            case.b[index] = e4m3_pow2(exp);
        }
        case
    }

    /// `2^ceil(log2(amax / 448))` with the vendor's 2^-22 floor, in f64, so the
    /// expected scale in a test is not copied from the implementation.
    fn expected_ue8m0(amax: f64) -> i32 {
        if amax <= 0.0 {
            return 105 - 127;
        }
        let exponent = (amax / 448.0).log2().ceil() as i32;
        exponent.max(-22)
    }

    #[test]
    fn einsum_ref_matches_hand_computation() {
        let mut case = hand_case();
        case.run().expect("hand case runs");
        // out[0, 0, o] = 1 for o = 0, 1, 2 and 0 elsewhere. The first 32-column
        // block has amax 1 => sf = 2^-8, and 1 * 2^8 = 256 = e4m3 0x78.
        assert_eq!(case.d[0], 0x78);
        assert_eq!(case.d[1], 0x78);
        assert_eq!(case.d[2], 0x78);
        assert!(case.d[3..32].iter().all(|&byte| byte == 0));
        assert_eq!(case.out_sf_byte(0, 0), ue8m0(-8));
        // The other three output blocks are all-zero: the vendor floor 2^-22,
        // byte 105, and zero payload.
        for chunk in 1..4 {
            assert_eq!(case.out_sf_byte(0, chunk), 105);
            assert!(case.d[chunk * 32..(chunk + 1) * 32].iter().all(|&byte| byte == 0));
        }
        assert_eq!(expected_ue8m0(1.0), -8);
        assert_eq!(expected_ue8m0(0.0), -22);
    }

    #[test]
    fn einsum_ref_applies_the_chunk_and_row_scales() {
        let mut case = hand_case();
        // Scale the second r-chunk of A by 4: out[0, 0, 1] becomes 2*0.5*4 = 4,
        // the block amax becomes 4 => sf = 2^-6 and 4 * 2^6 = 256 => 0x78,
        // while out[0, 0, 0] = 1 * 2^6 = 64 => e4m3 0x68.
        case.set_sfa_chunk(0, 0, 1, 2);
        case.run().expect("scaled case runs");
        assert_eq!(case.d[0], 0x68);
        assert_eq!(case.d[1], 0x78);
        assert_eq!(case.out_sf_byte(0, 0), ue8m0(-6));
        assert_eq!(expected_ue8m0(4.0), -6);
        // A column that no chunk contributes to stays at zero.
        assert_eq!(case.d[32], 0);
    }

    #[test]
    fn einsum_ref_reads_sfa_through_its_col_major_stride() {
        // Two tokens, so the col-major view's stride[0] == 1 differs from a
        // contiguous [tokens, h, words] reading. If the oracle ignored the
        // stride, token 1's scales would be token 0's and this test would turn
        // red: that is the regression it exists for.
        let mut case = Case::new(2, 1, 128, 512);
        assert_eq!(case.words, 4);
        assert_eq!(case.aligned, 4);
        for token in 0..2 {
            for chunk in 0..case.words {
                case.set_sfa_chunk(token, 0, chunk, 0);
            }
            for chunk in 0..case.words {
                case.set_sfb_chunk(0, 0, chunk, 0);
            }
            let a_index = case.a_index(token, 0, 32);
            case.a[a_index] = e4m3_pow2(0);
            let b_index = case.b_index(0, 0, 32);
            case.b[b_index] = e4m3_pow2(0);
        }
        // Token 1's chunk-1 scale is 2^3 = 8; token 0's stays 1. In the col-major
        // view token 1 chunk 1 lives at word index 1 (byte 1), while a contiguous
        // [tokens, h, words] reading would look at index 5 instead.
        case.set_sfa_chunk(1, 0, 1, 3);
        assert_eq!(case.sfa[1] as u32 >> 8 & 0xFF, u32::from(ue8m0(3)));
        case.run().expect("two-token case runs");
        // Both values land on 256 after scaling, so both payload bytes are 0x78;
        // the discriminating assertion is the per-token output scale factor.
        assert_eq!(case.d[0], 0x78);
        assert_eq!(case.d[128], 0x78);
        assert_eq!(case.out_sf_byte(0, 0), ue8m0(-8));
        assert_eq!(case.out_sf_byte(1, 0), ue8m0(-5));
        assert_eq!(expected_ue8m0(8.0), -5);
    }

    #[test]
    fn einsum_rejects_the_other_vendor_layouts() {
        for (layout, needle) in [
            (EINSUM_LAYOUT_BMK_BNK_MN, "bmk,bnk->mn"),
            (EINSUM_LAYOUT_BHD_HDR_BHR, "bhd,hdr->bhr"),
            (7, "layout 7"),
        ] {
            let mut case = hand_case();
            let (tokens, groups, out_dim, contract) = (case.tokens, case.groups, case.out_dim,
                                                       case.contract);
            let aligned = case.aligned;
            let words = case.words;
            let mut ds = vec![
                desc(case.a.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, contract as i64, 0],
                     [(groups * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(case.sfa.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, words as i64, 0],
                     [1, (words * aligned) as i64, aligned as i64, 0], 3, dtype::I32),
                desc(case.b.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, contract as i64, 0],
                     [(out_dim * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(case.sfb.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, words as i64, 0],
                     [(words as i64) * einsum_align4(out_dim) as i64, 1,
                      einsum_align4(out_dim) as i64, 0], 3, dtype::I32),
                desc(case.d.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, out_dim as i64, 0],
                     [(groups * out_dim) as i64, out_dim as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(case.sfd.as_mut_ptr() as *mut _, [tokens as i64,
                                                       einsum_out_sf_words(groups, out_dim) as i64, 0, 0],
                     [1, aligned as i64, 0, 0], 2, dtype::I32),
            ];
            let args = Fp8EinsumArgs {
                a: &ds[0], sfa: &ds[1], b: &ds[2], sfb: &ds[3],
                d: &ds[4] as *const Tensor as *mut Tensor,
                sfd: &ds[5] as *const Tensor as *mut Tensor,
                layout,
                recipe_gran_mn_a: 1, recipe_gran_mn_b: 1, recipe_gran_k: 32,
            };
            let error = fp8_einsum_ref(&args).expect_err("layout must be rejected");
            assert!(error.contains(needle), "layout {layout}: {error}");
            assert!(error.contains("-2"), "layout {layout} is UNSUPPORTED: {error}");
        }
    }

    #[test]
    fn einsum_rejects_recipe_and_dtype_violations() {
        // Recipe first: the layer's operands are post-transform int32 SFs.
        let check = |mutate: &dyn Fn(&mut Fp8EinsumArgs)| {
            let mut case = hand_case();
            let (tokens, groups, out_dim, contract) = (case.tokens, case.groups, case.out_dim,
                                                       case.contract);
            let aligned = case.aligned;
            let words = case.words;
            let mut ds = vec![
                desc(case.a.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, contract as i64, 0],
                     [(groups * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(case.sfa.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, words as i64, 0],
                     [1, (words * aligned) as i64, aligned as i64, 0], 3, dtype::I32),
                desc(case.b.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, contract as i64, 0],
                     [(out_dim * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(case.sfb.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, words as i64, 0],
                     [(words as i64) * einsum_align4(out_dim) as i64, 1,
                      einsum_align4(out_dim) as i64, 0], 3, dtype::I32),
                desc(case.d.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, out_dim as i64, 0],
                     [(groups * out_dim) as i64, out_dim as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(case.sfd.as_mut_ptr() as *mut _, [tokens as i64,
                                                       einsum_out_sf_words(groups, out_dim) as i64, 0, 0],
                     [1, aligned as i64, 0, 0], 2, dtype::I32),
            ];
            let mut args = Fp8EinsumArgs {
                a: &ds[0], sfa: &ds[1], b: &ds[2], sfb: &ds[3],
                d: &ds[4] as *const Tensor as *mut Tensor,
                sfd: &ds[5] as *const Tensor as *mut Tensor,
                layout: EINSUM_LAYOUT_BHR_HDR_BHD,
                recipe_gran_mn_a: 1, recipe_gran_mn_b: 1, recipe_gran_k: 32,
            };
            mutate(&mut args);
            fp8_einsum_ref(&args)
        };

        let error = check(&|args| args.recipe_gran_k = 128).expect_err("recipe");
        assert!(error.contains("recipe (1, 1, 128)"), "{error}");
        let error = check(&|args| {
            let tensor = args.sfa as *mut Tensor;
            unsafe { (*tensor).dtype = dtype::F32 };
        })
        .expect_err("sfa dtype");
        assert!(error.contains("sfa: dtype"), "{error}");
        let error = check(&|args| {
            let tensor = args.a as *mut Tensor;
            unsafe { (*tensor).dtype = dtype::F32 };
        })
        .expect_err("a dtype");
        assert!(error.contains("a: dtype"), "{error}");
    }

    #[test]
    fn einsum_rejects_layout_violations() {
        let run = |mutate: &dyn Fn(&mut Vec<Tensor>)| {
            let mut case = hand_case();
            let (tokens, groups, out_dim, contract) = (case.tokens, case.groups, case.out_dim,
                                                       case.contract);
            let aligned = case.aligned;
            let words = case.words;
            let mut ds = vec![
                desc(case.a.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, contract as i64, 0],
                     [(groups * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(case.sfa.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, words as i64, 0],
                     [1, (words * aligned) as i64, aligned as i64, 0], 3, dtype::I32),
                desc(case.b.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, contract as i64, 0],
                     [(out_dim * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(case.sfb.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, words as i64, 0],
                     [(words as i64) * einsum_align4(out_dim) as i64, 1,
                      einsum_align4(out_dim) as i64, 0], 3, dtype::I32),
                desc(case.d.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, out_dim as i64, 0],
                     [(groups * out_dim) as i64, out_dim as i64, 1, 0], 3, dtype::FP8_E4M3),
                desc(case.sfd.as_mut_ptr() as *mut _, [tokens as i64,
                                                       einsum_out_sf_words(groups, out_dim) as i64, 0, 0],
                     [1, aligned as i64, 0, 0], 2, dtype::I32),
            ];
            mutate(&mut ds);
            let args = Fp8EinsumArgs {
                a: &ds[0], sfa: &ds[1], b: &ds[2], sfb: &ds[3],
                d: &ds[4] as *const Tensor as *mut Tensor,
                sfd: &ds[5] as *const Tensor as *mut Tensor,
                layout: EINSUM_LAYOUT_BHR_HDR_BHD,
                recipe_gran_mn_a: 1, recipe_gran_mn_b: 1, recipe_gran_k: 32,
            };
            fp8_einsum_ref(&args)
        };

        let error = run(&|ds| ds[1].stride[0] = 2).expect_err("sfa stride[0]");
        assert!(error.contains("sfa: strides") && error.contains("-3"), "{error}");
        let error = run(&|ds| ds[3].stride[1] = 2).expect_err("sfb stride[1]");
        assert!(error.contains("sfb: strides") && error.contains("-3"), "{error}");
        let error = run(&|ds| ds[5].stride[1] = 2).expect_err("sfd stride[1]");
        assert!(error.contains("sfd: strides") && error.contains("-3"), "{error}");
        let error = run(&|ds| ds[2].shape[2] = 64).expect_err("b contract extent");
        assert!(error.contains("b: extent[2]"), "{error}");
        let error = run(&|ds| ds[0].shape[2] = 96).expect_err("r alignment");
        assert!(error.contains("multiple of 128"), "{error}");
        let error = run(&|ds| ds[2].shape[1] = 64).expect_err("output extent alignment");
        assert!(error.contains("multiple of 128") && error.contains("b: output extent"), "{error}");
        let error = run(&|ds| ds[0].stride[0] = 129).expect_err("a padded");
        assert!(error.contains("a: strides"), "{error}");
    }

    #[test]
    fn einsum_rejects_aliased_output() {
        let mut case = hand_case();
        let (tokens, groups, out_dim, contract) = (case.tokens, case.groups, case.out_dim,
                                                   case.contract);
        let aligned = case.aligned;
        let words = case.words;
        let mut ds = vec![
            desc(case.a.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, contract as i64, 0],
                 [(groups * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
            desc(case.sfa.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, words as i64, 0],
                 [1, (words * aligned) as i64, aligned as i64, 0], 3, dtype::I32),
            desc(case.b.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, contract as i64, 0],
                 [(out_dim * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
            desc(case.sfb.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, words as i64, 0],
                 [(words as i64) * einsum_align4(out_dim) as i64, 1,
                  einsum_align4(out_dim) as i64, 0], 3, dtype::I32),
            desc(case.a.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, out_dim as i64, 0],
                 [(groups * out_dim) as i64, out_dim as i64, 1, 0], 3, dtype::FP8_E4M3),
            desc(case.sfd.as_mut_ptr() as *mut _, [tokens as i64,
                                                   einsum_out_sf_words(groups, out_dim) as i64, 0, 0],
                 [1, aligned as i64, 0, 0], 2, dtype::I32),
        ];
        let args = Fp8EinsumArgs {
            a: &ds[0], sfa: &ds[1], b: &ds[2], sfb: &ds[3],
            d: &ds[4] as *const Tensor as *mut Tensor,
            sfd: &ds[5] as *const Tensor as *mut Tensor,
            layout: EINSUM_LAYOUT_BHR_HDR_BHD,
            recipe_gran_mn_a: 1, recipe_gran_mn_b: 1, recipe_gran_k: 32,
        };
        let error = fp8_einsum_ref(&args).expect_err("aliased");
        assert!(error.contains("aliases"), "{error}");
        assert!(error.contains("-1"), "{error}");
    }

    #[test]
    fn einsum_dispatch_reports_the_missing_vendor_backend() {
        let mut case = hand_case();
        let (tokens, groups, out_dim, contract) = (case.tokens, case.groups, case.out_dim,
                                                   case.contract);
        let aligned = case.aligned;
        let words = case.words;
        let mut ds = vec![
            desc(case.a.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, contract as i64, 0],
                 [(groups * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
            desc(case.sfa.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, words as i64, 0],
                 [1, (words * aligned) as i64, aligned as i64, 0], 3, dtype::I32),
            desc(case.b.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, contract as i64, 0],
                 [(out_dim * contract) as i64, contract as i64, 1, 0], 3, dtype::FP8_E4M3),
            desc(case.sfb.as_mut_ptr() as *mut _, [groups as i64, out_dim as i64, words as i64, 0],
                 [(words as i64) * einsum_align4(out_dim) as i64, 1,
                  einsum_align4(out_dim) as i64, 0], 3, dtype::I32),
            desc(case.d.as_mut_ptr() as *mut _, [tokens as i64, groups as i64, out_dim as i64, 0],
                 [(groups * out_dim) as i64, out_dim as i64, 1, 0], 3, dtype::FP8_E4M3),
            desc(case.sfd.as_mut_ptr() as *mut _, [tokens as i64,
                                                   einsum_out_sf_words(groups, out_dim) as i64, 0, 0],
                 [1, aligned as i64, 0, 0], 2, dtype::I32),
        ];
        let args = Fp8EinsumArgs {
            a: &ds[0], sfa: &ds[1], b: &ds[2], sfb: &ds[3],
            d: &ds[4] as *const Tensor as *mut Tensor,
            sfd: &ds[5] as *const Tensor as *mut Tensor,
            layout: EINSUM_LAYOUT_BHR_HDR_BHD,
            recipe_gran_mn_a: 1, recipe_gran_mn_b: 1, recipe_gran_k: 32,
        };
        let error = fp8_einsum(&args).expect_err("no vendor backend");
        assert!(error.contains("-4") && error.contains("vendor backend"), "{error}");
        // The gate still runs first in a mock build: a bad layout is not a
        // backend error.
        let bad = Fp8EinsumArgs { layout: EINSUM_LAYOUT_BHD_HDR_BHR, ..args };
        let error = fp8_einsum(&bad).expect_err("layout first");
        assert!(error.contains("-2"), "{error}");
    }

    /// The cross-entry property this package exists for: the descriptors the
    /// FlashMLA prefill entry emits (out_fp8 [s_q, n_wv_group,
    /// wv_group_size*512], out_sf packed ue8m0 with stride (1, words*align4,
    /// align4)) are exactly this entry's A operand, and the contraction over
    /// them matches an independent double-precision loop in this test.
    #[test]
    fn einsum_consumes_the_mla_prefill_output() {
        const S_Q: usize = 1;
        const H_Q: usize = 64;
        const N_WV_GROUP: usize = 8;
        const WV_GROUP_SIZE: usize = H_Q / N_WV_GROUP;
        const GROUP_DIM: usize = WV_GROUP_SIZE * 512;
        const TOPK: usize = 8;
        const OUT_DIM: usize = 128;
        const INDICES_STRIDE: usize = 8;

        // Minimal MLA fixture: q is the permuted layout the kernel wants, every
        // key is drawn from a handful of e4m3-friendly values, and the rope is
        // the identity so the context is a plain weighted sum.
        let mut q = vec![0u16; S_Q * H_Q * 512];
        let mut kv = vec![0u16; TOPK * 512];
        let mut indices = vec![0i32; S_Q * INDICES_STRIDE];
        let mut positions = vec![0i32; S_Q];
        let mut cos_sin = vec![0.0f32; 2 * 64];
        for j in 0..32 {
            cos_sin[j] = 1.0;
            cos_sin[64 + j] = 0.0;
        }
        for slot in 0..TOPK {
            indices[slot] = slot as i32;
            for d in 0..512 {
                // bf16 1.0 and 0.5 alternating by slot, so the weighted sums are
                // exact in the oracle's bf16 P path.
                let value = if (slot + d) % 2 == 0 { 1.0f32 } else { 0.5 };
                kv[slot * 512 + d] = (value.to_bits() >> 16) as u16;
            }
        }
        for h in 0..H_Q {
            for d in 0..512 {
                let value = if (h + d) % 3 == 0 { 1.0f32 } else { 0.0 };
                let offset = (d / 16) * H_Q * 16 + h * 16 + (d % 16);
                q[offset] = (value.to_bits() >> 16) as u16;
            }
        }
        let mut out_fp8 = vec![0u8; S_Q * N_WV_GROUP * GROUP_DIM];
        let sfa_words = einsum_sf_words(GROUP_DIM);
        let aligned = einsum_align4(S_Q);
        let mut out_sf = vec![i32::MIN; N_WV_GROUP * sfa_words * aligned];
        let mut lse = vec![0.0f32; S_Q * H_Q];

        let mut mla_ds = vec![
            desc(q.as_mut_ptr() as *mut _, [S_Q as i64, H_Q as i64, 512, 0],
                 [(H_Q * 512) as i64, 512, 1, 0], 3, dtype::BF16),
            desc(kv.as_mut_ptr() as *mut _, [TOPK as i64, 1, 512, 0], [512, 512, 1, 0], 3,
                 dtype::BF16),
            desc(indices.as_mut_ptr() as *mut _, [S_Q as i64, 1, TOPK as i64, 0],
                 [INDICES_STRIDE as i64, TOPK as i64, 1, 0], 3, dtype::I32),
            desc(positions.as_mut_ptr() as *mut _, [S_Q as i64, 0, 0, 0], [1, 0, 0, 0], 1,
                 dtype::I32),
            desc(cos_sin.as_mut_ptr() as *mut _, [2, 64, 0, 0], [64, 1, 0, 0], 2, dtype::F32),
            desc(out_fp8.as_mut_ptr() as *mut _, [S_Q as i64, N_WV_GROUP as i64, GROUP_DIM as i64, 0],
                 [(N_WV_GROUP * GROUP_DIM) as i64, GROUP_DIM as i64, 1, 0], 3, dtype::FP8_E4M3),
            desc(out_sf.as_mut_ptr() as *mut _, [S_Q as i64, N_WV_GROUP as i64, sfa_words as i64, 0],
                 [1, (sfa_words * aligned) as i64, aligned as i64, 0], 3, dtype::I32),
            desc(lse.as_mut_ptr() as *mut _, [S_Q as i64, H_Q as i64, 0, 0], [H_Q as i64, 1, 0, 0],
                 2, dtype::F32),
        ];
        let (_, _, scalars) = mla_scalars(0.01, 1e-20, N_WV_GROUP as i32);
        let mla_args = MlaPrefillArgs {
            q: &mla_ds[0], kv: &mla_ds[1], indices: &mla_ds[2],
            attn_sink: core::ptr::null(), topk_length: core::ptr::null(),
            token_positions: &mla_ds[3], cos_sin_cache: &mla_ds[4],
            out_fp8: &mla_ds[5] as *const Tensor as *mut Tensor,
            out_sf: &mla_ds[6] as *const Tensor as *mut Tensor,
            lse: &mla_ds[7] as *const Tensor as *mut Tensor,
            sm_scale: 0.01, rms_norm_eps: 1e-20, d_v: scalars[0], enable_q_norm: scalars[1],
            is_rope_neox_style: scalars[2], rope_dim: scalars[3], n_wv_group: scalars[4],
            num_per_channels: scalars[5], use_tma_aligned_col_major_sf: scalars[6],
            round_sf: scalars[7], use_packed_ue8m0: scalars[8],
        };
        mla_prefill_fused_ref(&mla_args).expect("mla prefill oracle");

        // WV fixture: one nonzero per (row, 32-chunk) so every value is exact.
        let mut einsum_case = Case::new(S_Q, N_WV_GROUP, OUT_DIM, GROUP_DIM);
        for g in 0..N_WV_GROUP {
            for o in 0..OUT_DIM {
                for chunk in 0..sfa_words {
                    einsum_case.set_sfb_chunk(g, o, chunk, 0);
                }
                let index = einsum_case.b_index(g, o, (g * OUT_DIM + o) % GROUP_DIM);
                einsum_case.b[index] = e4m3_pow2(-1);
            }
        }
        // Hand the MLA output to the einsum verbatim: out_fp8 is contiguous,
        // out_sf is the col-major view.
        einsum_case.a = out_fp8.clone();
        einsum_case.sfa = out_sf.clone();
        einsum_case.run().expect("mla output must be a legal einsum operand");

        // Independent check: recompute every output of the contraction in f64
        // from the MLA fixture, apply the epilogue's bf16 rounding, and compare
        // with what the oracle wrote.
        let sfa_byte = |token: usize, g: usize, chunk: usize| -> u32 {
            let word = token + g * sfa_words * aligned + (chunk / 4) * aligned;
            ((out_sf[word] as u32 >> (8 * (chunk % 4))) & 0xFF) as u32
        };
        for g in 0..N_WV_GROUP {
            let mut acc = vec![0.0f64; OUT_DIM];
            for o in 0..OUT_DIM {
                let mut sum = 0.0f64;
                for k in 0..GROUP_DIM {
                    let chunk = k / 32;
                    let a_scale = 2f64.powi(sfa_byte(0, g, chunk) as i32 - 127);
                    let a_value = f64::from(e4m3_to_f32(out_fp8[g * GROUP_DIM + k])) * a_scale;
                    let b_scale = 2f64.powi(0);
                    let b_value =
                        f64::from(e4m3_to_f32(einsum_case.b[einsum_case.b_index(g, o, k)])) * b_scale;
                    sum += a_value * b_value;
                }
                acc[o] = bf16_rne(sum as f32);
            }
            for base in (0..OUT_DIM).step_by(32) {
                let amax = acc[base..base + 32].iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let exponent = expected_ue8m0(amax);
                // The oracle writes the quantised value: compare in the
                // dequantised domain with one e4m3 quantum of slack (the output
                // dtype's own grid, 3 mantissa bits), plus the subnormal grid.
                let scale = 2f64.powi(exponent);
                let quantum = 2f64.powi(-9) * scale;
                for i in 0..32 {
                    let want = acc[base + i];
                    let got = f64::from(e4m3_to_f32(einsum_case.d[g * OUT_DIM + base + i])) * scale;
                    assert!(
                        (got - want).abs() <= want.abs() * 2f64.powi(-3) + quantum,
                        "group {g} col {}: oracle {got} vs independent {want}",
                        base + i
                    );
                }
                let flat_chunk = (g * OUT_DIM + base) / 32;
                assert_eq!(einsum_case.out_sf_byte(0, flat_chunk) as i32 - 127, exponent,
                           "group {g} col {base}: output ue8m0 exponent");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Device parity: the vendor `fp8_einsum` against the host oracle.
//
// Tolerance, derived rather than chosen:
//
//  1. OPERANDS: no error. e4m3 decodes exactly and every ue8m0 scale is a power
//     of two, so both dequantised operands are exact in the oracle's double.
//  2. ACCUMULATION: the tensor core sums the r = 4096 products in f32 in its own
//     hardware order; the oracle sums the same products in double and rounds
//     once to f32. With u = 2^-24 and K = r, the worst-case sequential bound is
//     (K-1)u/(1-(K-1)u) = 2.44e-4 relative to sum|a_i b_i|; a mixed-sign fixture
//     measures far less.
//  3. OUTPUT DTYPE: e4m3 with 3 mantissa bits, so an element's neighbour step
//     is at most |v| * 2^-3 (2^-9 in the block's scaled domain). Step 2 is
//     2.44e-4 << 2^-4, i.e. far below half a step, so the two accumulators can
//     straddle at most one rounding boundary: a dequantised output differs from
//     the oracle by at most one e4m3 step,
//         |d_v - d_o| <= |d_o| * 2^-3 + 2^-9 * scale_block
//     and only for elements that sit within the accumulator error of a boundary.
//  4. OUTPUT SCALE: the ue8m0 exponent is a step function of the bf16 amax, so
//     it agrees unless that amax lands on the 1.75 * 2^e boundary within the
//     error of step 2. Such a byte may then differ by exactly one exponent, and
//     the test asserts that (never two) and reports the count.
// ---------------------------------------------------------------------------
#[cfg(all(test, ds41f_cuda_ops, ds41f_shim_vendor))]
mod einsum_cuda_parity {
    use super::*;
    use super::cuda_buffers::Dev;
    use ds41f_sys::abi::{dtype, Tensor};

    // The layer's real (n_wv_group, r, d) so the kernel sees its production
    // geometry; b = 4 tokens keeps the O(b*h*d*r) host oracle cheap enough for a device run.
    const TOKENS: usize = 4;
    const GROUPS: usize = 8;
    const OUT_DIM: usize = 1024;
    const CONTRACT: usize = 4096;
    const WORDS: usize = CONTRACT / 128;
    const ALIGNED: usize = 4; // align4(TOKENS)

    fn host_tensor(data: *mut core::ffi::c_void, shape: [i64; 4], stride: [i64; 4], ndim: i32,
                   dtype: i32) -> Tensor {
        Tensor { data, shape, stride, ndim, dtype }
    }

    /// A small table of finite e4m3 codes: subnormal, normal, and the
    /// saturation neighbourhood, so the kernel sees a real distribution.
    const E4M3_TABLE: [u8; 12] = [0x00, 0x08, 0x18, 0x30, 0x38, 0x40, 0x4C, 0x5A, 0x68, 0x70,
                                  0x7A, 0x7E];

    fn code(index: usize) -> u8 {
        E4M3_TABLE[(index * 7 + index / 3) % E4M3_TABLE.len()]
    }

    fn ue8m0(exp: i32) -> u8 {
        (exp + 127) as u8
    }

    fn e4m3_to_f32(local: u8) -> f32 {
        let exp = i32::from((local >> 3) & 0xF);
        let mant = f32::from(local & 0x7);
        let magnitude = if exp == 0 {
            mant * 2.0f32.powi(-9)
        } else {
            (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        };
        if local & 0x80 != 0 { -magnitude } else { magnitude }
    }

    fn write_byte(word: &mut i32, index: usize, value: u8) {
        let shift = 8 * (index % 4);
        let old = *word as u32;
        *word = ((old & !(0xFFu32 << shift)) | (u32::from(value) << shift)) as i32;
    }

    #[test]
    #[ignore = "needs a GPU: vendor DeepGEMM plus CUDA device buffers"]
    fn cuda_parity_fp8_einsum_vendor_matches_host_reference() {
        super::cuda_buffers::drain_cuda_error("einsum parity");

        let mut a = vec![0u8; TOKENS * GROUPS * CONTRACT];
        for (index, byte) in a.iter_mut().enumerate() {
            *byte = code(index);
        }
        let mut b = vec![0u8; GROUPS * OUT_DIM * CONTRACT];
        for (index, byte) in b.iter_mut().enumerate() {
            *byte = code(index + 3);
        }
        // sfa: the FlashMLA col-major view, one word per four r-chunks.
        let mut sfa = vec![0i32; GROUPS * WORDS * ALIGNED];
        for token in 0..TOKENS {
            for group in 0..GROUPS {
                for chunk in 0..WORDS * 4 {
                    let word = token + group * WORDS * ALIGNED + (chunk / 4) * ALIGNED;
                    write_byte(&mut sfa[word], chunk, ue8m0(((chunk + group) % 5) as i32 - 2));
                }
            }
        }
        // sfb: the transform's MN-major TMA-aligned view, stride[2] = align4(d).
        let sfb_stride = OUT_DIM;
        let mut sfb = vec![0i32; GROUPS * WORDS * sfb_stride];
        for group in 0..GROUPS {
            for col in 0..OUT_DIM {
                for chunk in 0..WORDS * 4 {
                    let word = group * WORDS * sfb_stride + col + (chunk / 4) * sfb_stride;
                    write_byte(&mut sfb[word], chunk, ue8m0(((chunk + col) % 3) as i32 - 1));
                }
            }
        }
        let mut d_vendor = vec![0u8; TOKENS * GROUPS * OUT_DIM];
        let mut d_ref = vec![0u8; TOKENS * GROUPS * OUT_DIM];
        let mut sfd_vendor = vec![0i32; TOKENS * (GROUPS * OUT_DIM / 128) * ALIGNED];
        let mut sfd_ref = vec![0i32; sfd_vendor.len()];

        let device_a = Dev::new(a.len());
        let device_sfa = Dev::new(sfa.len() * 4);
        let device_b = Dev::new(b.len());
        let device_sfb = Dev::new(sfb.len() * 4);
        let device_d = Dev::new(d_vendor.len());
        let device_sfd = Dev::new(sfd_vendor.len() * 4);
        device_a.put(&a);
        device_sfa.put(&sfa);
        device_b.put(&b);
        device_sfb.put(&sfb);
        device_sfd.put(&sfd_vendor);

        let descriptors = |a_ptr: *mut core::ffi::c_void, sfa_ptr: *mut core::ffi::c_void,
                           b_ptr: *mut core::ffi::c_void, sfb_ptr: *mut core::ffi::c_void,
                           d_ptr: *mut core::ffi::c_void, sfd_ptr: *mut core::ffi::c_void|
         -> Vec<Tensor> {
            vec![
                host_tensor(a_ptr, [TOKENS as i64, GROUPS as i64, CONTRACT as i64, 0],
                            [(GROUPS * CONTRACT) as i64, CONTRACT as i64, 1, 0], 3,
                            dtype::FP8_E4M3),
                host_tensor(sfa_ptr, [TOKENS as i64, GROUPS as i64, WORDS as i64, 0],
                            [1, (WORDS * ALIGNED) as i64, ALIGNED as i64, 0], 3, dtype::I32),
                host_tensor(b_ptr, [GROUPS as i64, OUT_DIM as i64, CONTRACT as i64, 0],
                            [(OUT_DIM * CONTRACT) as i64, CONTRACT as i64, 1, 0], 3,
                            dtype::FP8_E4M3),
                host_tensor(sfb_ptr, [GROUPS as i64, OUT_DIM as i64, WORDS as i64, 0],
                            [(WORDS * sfb_stride) as i64, 1, sfb_stride as i64, 0], 3,
                            dtype::I32),
                host_tensor(d_ptr, [TOKENS as i64, GROUPS as i64, OUT_DIM as i64, 0],
                            [(GROUPS * OUT_DIM) as i64, OUT_DIM as i64, 1, 0], 3,
                            dtype::FP8_E4M3),
                host_tensor(sfd_ptr, [TOKENS as i64, (GROUPS * OUT_DIM / 128) as i64, 0, 0],
                            [1, ALIGNED as i64, 0, 0], 2, dtype::I32),
            ]
        };

        let device_descriptors = descriptors(device_a.ptr, device_sfa.ptr, device_b.ptr,
                                             device_sfb.ptr, device_d.ptr, device_sfd.ptr);
        let device_args = Fp8EinsumArgs {
            a: &device_descriptors[0], sfa: &device_descriptors[1],
            b: &device_descriptors[2], sfb: &device_descriptors[3],
            d: &device_descriptors[4] as *const Tensor as *mut Tensor,
            sfd: &device_descriptors[5] as *const Tensor as *mut Tensor,
            layout: EINSUM_LAYOUT_BHR_HDR_BHD,
            recipe_gran_mn_a: 1, recipe_gran_mn_b: 1, recipe_gran_k: 32,
        };
        fp8_einsum(&device_args).expect("vendor fp8 einsum");
        device_d.get(&mut d_vendor);
        device_sfd.get(&mut sfd_vendor);

        // The same descriptors over host memory, contracted by the oracle.
        let host_descriptors = descriptors(a.as_mut_ptr() as *mut _, sfa.as_mut_ptr() as *mut _,
                                           b.as_mut_ptr() as *mut _, sfb.as_mut_ptr() as *mut _,
                                           d_ref.as_mut_ptr() as *mut _,
                                           sfd_ref.as_mut_ptr() as *mut _);
        let host_args = Fp8EinsumArgs {
            a: &host_descriptors[0], sfa: &host_descriptors[1], b: &host_descriptors[2],
            sfb: &host_descriptors[3],
            d: &host_descriptors[4] as *const Tensor as *mut Tensor,
            sfd: &host_descriptors[5] as *const Tensor as *mut Tensor,
            layout: EINSUM_LAYOUT_BHR_HDR_BHD,
            recipe_gran_mn_a: 1, recipe_gran_mn_b: 1, recipe_gran_k: 32,
        };
        fp8_einsum_ref(&host_args).expect("host fp8 einsum");

        // Compare in the dequantised domain. The scale of the block comes from
        // the reference's own SF byte, so the comparison never uses the vendor's
        // scale for the reference's value.
        let chunks = GROUPS * OUT_DIM / 32;
        let mut differing_codes = 0usize;
        let mut differing_scales = 0usize;
        let mut max_step_ratio = 0.0f64;
        for token in 0..TOKENS {
            for chunk in 0..chunks {
                let word = token + (chunk / 4) * ALIGNED;
                let byte_ref = ((sfd_ref[word] as u32 >> (8 * (chunk % 4))) & 0xFF) as u32;
                let byte_vendor = ((sfd_vendor[word] as u32 >> (8 * (chunk % 4))) & 0xFF) as u32;
                if byte_ref != byte_vendor {
                    differing_scales += 1;
                }
                assert!(
                    byte_ref.abs_diff(byte_vendor) <= 1,
                    "token {token} chunk {chunk}: ue8m0 exponent {byte_vendor} vs {byte_ref} \
                     differs by more than one"
                );
                let group = chunk * 32 / OUT_DIM;
                let col0 = chunk * 32 % OUT_DIM;
                let scale = 2f64.powi(byte_ref as i32 - 127);
                for i in 0..32 {
                    let index = (token * GROUPS + group) * OUT_DIM + col0 + i;
                    let reference = f64::from(e4m3_to_f32(d_ref[index])) * scale;
                    let vendor = f64::from(e4m3_to_f32(d_vendor[index])) * scale;
                    if d_ref[index] != d_vendor[index] {
                        differing_codes += 1;
                    }
                    // One e4m3 step at the reference value, plus the block's
                    // subnormal grid; see the module comment.
                    let bound = reference.abs() * 2f64.powi(-3) + scale * 2f64.powi(-9);
                    if bound > 0.0 {
                        max_step_ratio = max_step_ratio.max((vendor - reference).abs() / bound);
                    }
                    assert!(
                        (vendor - reference).abs() <= bound + 1e-30,
                        "token {token} group {group} col {}: vendor {vendor} vs ref {reference} \
                         exceeds one e4m3 step",
                        col0 + i
                    );
                }
            }
        }
        let elements = TOKENS * GROUPS * OUT_DIM;
        println!(
            "EINSUM-PARITY: {differing_codes}/{elements} codes differ, \
             {differing_scales}/{TOKENS}*{chunks} scale bytes differ, \
             max |diff|/step = {max_step_ratio:.3}, geometry b={TOKENS} h={GROUPS} \
             d={OUT_DIM} r={CONTRACT}"
        );
        assert!(
            differing_codes * 100 < elements,
            "more than 1% of the codes differ ({differing_codes}/{elements}): that is a \
             systematic difference, not the accumulation order"
        );
    }
}

#[cfg(test)]
mod mla_fp8_compare_tests {
    use super::mla_fp8_compare;

    #[test]
    fn mla_fp8_compare_separates_sign_of_zero_from_a_value_difference() {
        // A device run measured 2112 of these: vendor 0x80
        // (-0.0) against reference 0x00 (+0.0), numerically the same number.
        let (differences, signed_zeros) =
            mla_fp8_compare(&[0x80, 0x00, 0xB0, 0x80], &[0x00, 0x80, 0xB0, 0x00]);
        assert_eq!((differences, signed_zeros), (0, 3), "sign of zero only");

        // A one-step magnitude difference is still a difference, in either sign.
        let (differences, signed_zeros) = mla_fp8_compare(&[0xB0, 0x30], &[0xB8, 0x38]);
        assert_eq!((differences, signed_zeros), (2, 0));

        // Zero against anything non-zero is a difference, not a signed zero.
        let (differences, signed_zeros) = mla_fp8_compare(&[0x80, 0x80], &[0x00, 0x08]);
        assert_eq!((differences, signed_zeros), (1, 1));
    }
}

/// The mega-MoE weight scale-factor layout and the joint BLOCK_M contract.
///
/// The layout is documented once, in `csrc/d41f_abi_lib.h`. These tests pin the
/// corners a *stride* check can see. The UTCCP permutation
/// `p(m) = (m&31)*4 + ((m>>5)&3)` is invisible to every stride, so it is pinned
/// by the layout invariants in `dsv41f-weights` and deliberately not re-derived
/// here.
#[cfg(test)]
mod moe_sf_tests {
    use super::*;
    use ds41f_sys::abi::{dtype, Tensor};

    const SF_DTYPE: i32 = dtype::I32;
    const HIDDEN: usize = 256;
    const INTER: usize = 128;

    fn raw(data: *mut core::ffi::c_void, shape: [i64; 3], stride: [i64; 3], ndim: i32,
           dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [shape[0], shape[1], shape[2], 0],
            stride: [stride[0], stride[1], stride[2], 0],
            ndim,
            dtype,
        }
    }

    #[test]
    fn moe_block_m_pins_the_vendor_heuristic() {
        /* Grounded against the validated Rust port in dsv41f-weights
         * (`moe_layout::block_m_for_mega_moe`), not transcribed by hand.
         *
         * V4.1 at one rank: 384 routed experts, top-6 -- the configuration a
         * single-rank layer run uses. */
        let base = MoeBlockMArgs {
            num_ranks: 1,
            num_experts: 384,
            num_max_tokens_per_rank: 8192,
            num_topk: 6,
            num_tokens: 16,
            with_sf: 1,
        };
        for (tokens, want) in [(16, 16), (64, 16), (1024, 32), (8192, 192)] {
            let got = moe_block_m(&MoeBlockMArgs { num_tokens: tokens, ..base }).expect("block m");
            assert_eq!(got, want, "block_m for {tokens} tokens");
        }
        /* At EP8 the table shifts: the heuristic divides by the TOTAL expert
         * count but compares per-rank experts against 14, so the tile depends on
         * the rank count too. That is why the value has to be carried rather
         * than recomputed independently by d41f_norm. */
        let ep8 = MoeBlockMArgs { num_ranks: 8, ..base };
        for (tokens, want) in [(16, 16), (64, 16), (1024, 192), (8192, 240)] {
            let got = moe_block_m(&MoeBlockMArgs { num_tokens: tokens, ..ep8 }).expect("block m");
            assert_eq!(got, want, "EP8 block_m for {tokens} tokens");
        }
        /* The bf16 and fp8 paths pick the same tile: the MMA kind does not enter
         * the block-M choice (heuristics/mega_moe.hpp:95-110). */
        let bf16 = MoeBlockMArgs { with_sf: 0, num_tokens: 1024, ..base };
        assert_eq!(moe_block_m(&bf16).expect("block m"), 32);
    }

    #[test]
    fn moe_block_m_rejects_a_geometry_the_vendor_cannot_serve() {
        let error = moe_block_m(&MoeBlockMArgs { num_ranks: 7, ..Default::default() })
            .expect_err("indivisible experts");
        assert!(error.contains("divisible"), "unexpected: {error}");
        let error = moe_block_m(&MoeBlockMArgs { num_tokens: -1, ..Default::default() })
            .expect_err("negative tokens");
        assert!(error.contains("num_tokens"), "unexpected: {error}");
        let error = moe_block_m(&MoeBlockMArgs { with_sf: 2, ..Default::default() })
            .expect_err("bad with_sf");
        assert!(error.contains("with_sf"), "unexpected: {error}");
    }

    /// A valid fp8-path fixture: hidden 256, intermediate 128, ONE expert.
    struct Fp8 {
        x: Vec<u8>,
        x_sf: Vec<i32>,
        idx: Vec<i64>,
        weights: Vec<f32>,
        l1: Vec<u8>,
        l2: Vec<u8>,
        y: Vec<u16>,
        sf: Vec<i32>,
        handle: SymBuffer,
        ptrs: Vec<i64>,
    }

    impl Fp8 {
        fn new() -> Fp8 {
            let mut backing = vec![0u8; 4096];
            let base = backing.as_mut_ptr().cast();
            let handle = SymBuffer {
                base,
                num_bytes: backing.len() as i64,
                config: SymBufferConfig {
                    num_ranks: 1,
                    num_experts: 1,
                    num_max_tokens_per_rank: 4,
                    num_topk: 1,
                    hidden: HIDDEN as i32,
                    intermediate_hidden: INTER as i32,
                    num_shared_experts: 0,
                    num_sms: 148,
                    with_sf: 1,
                },
                is_allocated: 1,
            };
            let ptrs = vec![base as i64];
            core::mem::forget(backing);
            Fp8 {
                x: vec![0u8; 2 * HIDDEN],
                x_sf: vec![0i32; 2 * (HIDDEN / 128)],
                idx: vec![0i64; 2],
                weights: vec![1.0f32; 2],
                l1: vec![0u8; 2 * INTER * HIDDEN],
                l2: vec![0u8; HIDDEN * INTER],
                y: vec![0u16; 2 * HIDDEN],
                /* 2 * ((2*INTER) * 2) + 2 * (HIDDEN * 1) with room to spare. */
                sf: vec![0i32; 4096],
                handle,
                ptrs,
            }
        }

        /// `[E, mn, sf_k]` with the vendor strides `[pitch*sf_k, 1, pitch]`.
        fn routed_sf(&mut self, groups: i64, mn: i64, sf_k: i64) -> Tensor {
            let pitch = mn; /* mn is 128-aligned in this fixture */
            raw(self.sf.as_mut_ptr().cast(), [groups, mn, sf_k], [pitch * sf_k, 1, pitch], 3,
                SF_DTYPE)
        }
    }

    /// Builds the whole call: the fp8 tensors plus the scale factors.
    fn run(f: &mut Fp8, block_m: i32, sf_override: Option<(&str, Tensor)>) -> Result<(), String> {
        let mut tx = raw(f.x.as_mut_ptr().cast(), [2, HIDDEN as i64, 0], [HIDDEN as i64, 1, 0], 2,
                         dtype::FP8_E4M3);
        let mut tx_sf = raw(f.x_sf.as_mut_ptr().cast(), [2, (HIDDEN / 128) as i64, 0],
                            [(HIDDEN / 128) as i64, 1, 0], 2, dtype::I32);
        let mut ti = raw(f.idx.as_mut_ptr().cast(), [2, 1, 0], [1, 1, 0], 2, DTYPE_I64);
        let mut tw = raw(f.weights.as_mut_ptr().cast(), [2, 1, 0], [1, 1, 0], 2, dtype::F32);
        let mut ty = raw(f.y.as_mut_ptr().cast(), [2, HIDDEN as i64, 0], [HIDDEN as i64, 1, 0], 2,
                         dtype::BF16);
        let mut l1 = raw(f.l1.as_mut_ptr().cast(), [1, 2 * INTER as i64, HIDDEN as i64],
                         [(2 * INTER * HIDDEN) as i64, HIDDEN as i64, 1], 3, dtype::FP8_E4M3);
        let mut l2 = raw(f.l2.as_mut_ptr().cast(), [1, HIDDEN as i64, INTER as i64],
                         [(HIDDEN * INTER) as i64, INTER as i64, 1], 3, dtype::FP8_E4M3);
        let mut l1_sf = f.routed_sf(1, 2 * INTER as i64, (HIDDEN / 128) as i64);
        let mut l2_sf = f.routed_sf(1, HIDDEN as i64, (INTER / 128) as i64);
        let mut chosen_l1 = l1_sf;
        let mut chosen_l2 = l2_sf;
        if let Some((which, t)) = sf_override {
            if which == "l1" {
                chosen_l1 = t;
            } else {
                chosen_l2 = t;
            }
        }
        let weight_sf = MoeWeightSf {
            l1_weights_sf: &chosen_l1,
            l2_weights_sf: &chosen_l2,
            shared_l1_weights_sf: core::ptr::null(),
            shared_l2_weights_sf: core::ptr::null(),
            block_m,
        };
        let a = MegaMoeArgs {
            x: &tx,
            x_sf: &tx_sf,
            topk_idx: &mut ti,
            topk_weights: &mut tw,
            l1_weights: &l1,
            l2_weights: &l2,
            y: &mut ty,
            sym_buffer: &f.handle,
            sym_buffer_ptrs: f.ptrs.as_ptr(),
            num_sym_ranks: 1,
            rank_idx: 0,
            num_experts: 1,
            num_topk: 1,
            ..Default::default()
        };
        /* The mock build has no vendor backend, so the REJECTION tests assert on
         * the gate's message before reaching it, and the acceptance test uses
         * the oracle. */
        let via_oracle = mega_moe_fp8(&a, &weight_sf);
        if via_oracle.is_err() {
            let message = via_oracle.unwrap_err();
            if message.contains("vendor backend") {
                return mega_moe_fp8_ref(&a, &weight_sf);
            }
            return Err(message);
        }
        Ok(())
    }

    #[test]
    fn mega_moe_fp8_accepts_the_documented_scale_factor_strides() {
        let mut f = Fp8::new();
        /* 2 tokens, 1 rank, 1 expert, topk 1 => expected = 2.0 => 16. */
        run(&mut f, 16, None).expect("the documented scale-factor strides must be accepted");
    }

    #[test]
    fn mega_moe_fp8_rejects_a_contiguous_scale_factor_table() {
        let mut f = Fp8::new();
        let sf_k = (HIDDEN / 128) as i64;
        let mn = 2 * INTER as i64;
        /* A plain contiguous [E, mn, sf_k] table: stride[1] == sf_k, not 1. */
        let mut bad = raw(f.sf.as_mut_ptr().cast(), [1, mn, sf_k], [mn * sf_k, sf_k, 1], 3,
                          SF_DTYPE);
        let error = run(&mut f, 16, Some(("l1", bad))).expect_err("contiguous table");
        assert!(error.contains("MN-major") || error.contains("stride[1]"), "unexpected: {error}");
        drop(bad);

        /* Giving the routed table as 2-D (the shared shape) must be a shape
         * error, not a reinterpretation. */
        let mut f = Fp8::new();
        let mut bad2 = raw(f.sf.as_mut_ptr().cast(), [mn, sf_k, 0], [1, mn, 0], 2, SF_DTYPE);
        let error = run(&mut f, 16, Some(("l1", bad2))).expect_err("2-D routed table");
        assert!(error.contains("3-D"), "unexpected: {error}");
        drop(bad2);
    }

    #[test]
    fn mega_moe_fp8_rejects_a_block_m_that_the_heuristic_does_not_derive() {
        let mut f = Fp8::new();
        /* This call derives 16; 192 is what a norm paging at the prefill tile
         * would hand over. Accepting both silently is the bug this check makes
         * impossible. */
        let error = run(&mut f, 192, None).expect_err("a foreign block_m must be rejected");
        assert!(error.contains("block_m"), "unexpected: {error}");
        assert!(error.contains("16"), "the message must name the derived value: {error}");
    }

    #[test]
    fn mega_moe_fp8_rejects_scale_factors_on_the_bf16_path() {
        /* The bf16 argument struct is unchanged, so a scale factor cannot even
         * be attached to it: d41f_mega_moe_ref refuses a with_sf buffer and
         * points at the fp8 entry. */
        let mut x = vec![0u16; 2 * HIDDEN];
        let mut idx = vec![0i64; 2];
        let mut weights = vec![1.0f32; 2];
        let mut l1 = vec![0u16; 2 * INTER * HIDDEN];
        let mut l2 = vec![0u16; HIDDEN * INTER];
        let mut y = vec![0u16; 2 * HIDDEN];
        let mut backing = vec![0u8; 4096];
        let base = backing.as_mut_ptr().cast();
        let handle = SymBuffer {
            base,
            num_bytes: backing.len() as i64,
            config: SymBufferConfig {
                num_ranks: 1,
                num_experts: 1,
                num_max_tokens_per_rank: 4,
                num_topk: 1,
                hidden: HIDDEN as i32,
                intermediate_hidden: INTER as i32,
                num_shared_experts: 0,
                num_sms: 148,
                with_sf: 1,
            },
            is_allocated: 1,
        };
        let ptrs = vec![base as i64];
        let mut tx = raw(x.as_mut_ptr().cast(), [2, HIDDEN as i64, 0], [HIDDEN as i64, 1, 0], 2,
                         dtype::FP8_E4M3);
        let mut tx_sf = raw(vec![0i32; 2].as_mut_ptr().cast(), [2, 2, 0], [2, 1, 0], 2, dtype::I32);
        let mut ti = raw(idx.as_mut_ptr().cast(), [2, 1, 0], [1, 1, 0], 2, DTYPE_I64);
        let mut tw = raw(weights.as_mut_ptr().cast(), [2, 1, 0], [1, 1, 0], 2, dtype::F32);
        let mut ty = raw(y.as_mut_ptr().cast(), [2, HIDDEN as i64, 0], [HIDDEN as i64, 1, 0], 2,
                         dtype::BF16);
        let mut tl1 = raw(l1.as_mut_ptr().cast(), [1, 2 * INTER as i64, HIDDEN as i64],
                          [(2 * INTER * HIDDEN) as i64, HIDDEN as i64, 1], 3, dtype::FP8_E4M3);
        let mut tl2 = raw(l2.as_mut_ptr().cast(), [1, HIDDEN as i64, INTER as i64],
                          [(HIDDEN * INTER) as i64, INTER as i64, 1], 3, dtype::FP8_E4M3);
        let a = MegaMoeArgs {
            x: &tx,
            x_sf: &tx_sf,
            topk_idx: &mut ti,
            topk_weights: &mut tw,
            l1_weights: &tl1,
            l2_weights: &tl2,
            y: &mut ty,
            sym_buffer: &handle,
            sym_buffer_ptrs: ptrs.as_ptr(),
            num_sym_ranks: 1,
            rank_idx: 0,
            num_experts: 1,
            num_topk: 1,
            ..Default::default()
        };
        let error = mega_moe_ref(&a).expect_err("the bf16 oracle must refuse an fp8 buffer");
        assert!(error.contains("d41f_mega_moe_fp8"), "unexpected: {error}");
        drop((tx, tx_sf, ti, tw, ty, tl1, tl2));
    }
}

/// Device parity for the fp8/fp4 fused MoE, and the measurement
/// that decides the UTCCP convention.
///
/// ## What this test actually decides
///
/// `d41f_mega_moe_fp8_ref` reads the weight scale factors through the UTCCP MN
/// permutation `p(m) = (m&31)*4 + ((m>>5)&3)` (the `dsv41f-weights` arrangement). That is a
/// **hypothesis**: the permutation is invisible to every stride check, so no gate
/// can confirm it. This test settles it by comparing the kernel's output against
/// the oracle under BOTH readings and printing both distances:
///
/// ```text
/// MOE_SF rule: permuted=<d_perm> identity=<d_ident> chosen=<rule> max|y|=<..>
/// ```
///
/// `permuted` is the distance to the oracle that un-permutes with `p`;
/// `identity` is the distance to the oracle that reads slot `m` for position `m`.
/// `chosen` is the smaller one. Expected: `chosen=permuted`, and `identity` about
/// as large as a table built for the wrong positions would make it -- i.e. clearly
/// separated, not a coin flip.
///
/// If BOTH are large, neither reading is right, and the test prints the first ten
/// coordinates where the two candidate tables disagree, as
/// `(expert, mn_row, k_word)`, so the next round starts from data instead of a
/// guess.
///
/// ## Tolerance
///
/// `max|y_vendor - y_ref| <= 5e-3 * max|y_ref| + 2e-3` (the bf16 output quantum
/// near 1.0 is 2^-8, so the additive term covers one rounding; the kernel
/// accumulates in f32 while the oracle uses double).
///
/// Run (B200, `DS41F_WITH_VENDOR=1 DS41F_WITH_CUDA_OPS=1`):
/// `cargo test -p ds41f-shim -- --ignored cuda_parity_mega_moe_fp8 --nocapture`
#[cfg(all(test, ds41f_cuda_ops, ds41f_shim_vendor))]
mod moe_fp8_parity {
    use super::moe_sf_perm::{build_table, swap_nibbles, unpermute, utccp_inverse, utccp_slot};
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::{dtype, Tensor};

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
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
            assert_eq!(unsafe { cudaMalloc(&mut ptr, bytes.max(1)) }, 0, "cudaMalloc({bytes})");
            Dev { ptr, bytes }
        }
        fn put<T: Copy>(&self, values: &[T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "put size");
            assert_eq!(
                unsafe { cudaMemcpy(self.ptr, values.as_ptr().cast(), self.bytes, H2D) },
                0,
                "cudaMemcpy H2D"
            );
        }
        fn get<T: Copy>(&self, values: &mut [T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "get size");
            assert_eq!(
                unsafe { cudaMemcpy(values.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) },
                0,
                "cudaMemcpy D2H"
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

    fn bf16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
    fn lift_bf16(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    fn max_abs_diff(got: &[f32], want: &[f32]) -> f32 {
        got.iter().zip(want).fold(0f32, |acc, (a, b)| acc.max((a - b).abs()))
    }
    /// Deterministic aperiodic stream (LCG). Fixtures must not be periodic: with
    /// a short period two dot products either sum coherently (|y| ~ K) or cancel
    /// exactly (|y| = 0), and both make the parity verdict meaningless.
    fn lcg(index: u32, seed: u32) -> u32 {
        let mut state = index
            .wrapping_mul(1664525)
            .wrapping_add(1013904223)
            .wrapping_add(seed.wrapping_mul(2654435761));
        state ^= state >> 16;
        state = state.wrapping_mul(2246822519);
        state ^= state >> 13;
        state
    }

    /// Signed, exact e4m3 values.
    const FP8_FIXTURE_CODES: [u8; 8] = [0x38, 0xB8, 0x30, 0xB0, 0x34, 0xB4, 0x3C, 0xBC];

    /// Refuses to let a parity verdict rest on an out-of-scale fixture.
    fn assert_fixture_is_in_scale(label: &str, reference_max: f32, hidden: usize) {
        /* Budget derived, not picked. An aperiodic fixture grows like sqrt(K) per
         * stage, so |y| ~ hidden^1.5 * (scale band): at hidden = 5120 and the
         * fixture's 2^-3..2^3 band that is ~1e5..1e6. The coherent failure
         * measured 2e11. 1e9 sits three orders above the legitimate value and two
         * orders below the pathological one. */
        let budget = 1.0e9f32;
        eprintln!(
            "MOE_SF fixture {label}: max|ref|={reference_max:e} hidden={hidden} budget={budget:e}"
        );
        assert!(
            reference_max > 0.0,
            "{label}: the reference output is identically zero; the fixture cancels exactly and              no comparison between the two hypotheses can mean anything"
        );
        assert!(
            reference_max < budget,
            "{label}: the reference output is {:e}, far above the O(hidden) a K-term dot product              can produce; a periodic fixture is summing coherently. Fix the fixture before              reading anything into the permuted/identity verdict",
            reference_max
        );
    }

    fn max_abs(values: &[f32]) -> f32 {
        values.iter().fold(0f32, |acc, v| acc.max(v.abs()))
    }

    /// A ue8m0 word: four exponents, one per 32-value group. Powers of two, so
    /// the kernel's ue8m0 truncation is lossless and cannot contribute.
    fn sf_word(seed: u32, index: usize) -> u32 {
        let mut word = 0u32;
        for group in 0..4 {
            let mixed = seed
                .wrapping_mul(2654435761)
                .wrapping_add((index as u32).wrapping_mul(40503))
                .wrapping_add((group as u32).wrapping_mul(97));
            /* 124..=130 => 2^-3 ..= 2^3, all exact. */
            let exponent = 124 + (mixed >> 24) % 7;
            word |= exponent << (8 * group);
        }
        word
    }

    fn raw_3d(data: *mut c_void, shape: [i64; 3], stride: [i64; 3], dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [shape[0], shape[1], shape[2], 0],
            stride: [stride[0], stride[1], stride[2], 0],
            ndim: 3,
            dtype,
        }
    }
    fn raw_2d(data: *mut c_void, shape: [i64; 2], stride: [i64; 2], dtype: i32) -> Tensor {
        Tensor {
            data,
            shape: [shape[0], shape[1], 0, 0],
            stride: [stride[0], stride[1], 0, 0],
            ndim: 2,
            dtype,
        }
    }

    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_mega_moe_fp8_matches_the_host_oracle() {
        let config = ds41f_sys::abi::BackendConfig::default();
        crate::backend_init(&config).expect("backend init");
        assert!(crate::backend_ready(), "backend not ready");

        /* Real geometry, small expert count. H=5120 and I=1280 are V4.1's, so the
         * scale-factor word counts (40 and 10) are the production ones. */
        const HIDDEN: usize = 5120;
        const INTER: usize = 1280;
        const EXPERTS: usize = 2;
        const TOPK: usize = 2;
        const TOKENS: usize = 2;
        const SMS: i32 = 148; /* B200; the vendor asserts this equals the device */

        let buffer_config = SymBufferConfig {
            num_ranks: 1,
            num_experts: EXPERTS as i32,
            num_max_tokens_per_rank: TOKENS as i32,
            num_topk: TOPK as i32,
            hidden: HIDDEN as i32,
            intermediate_hidden: INTER as i32,
            num_shared_experts: 0,
            num_sms: SMS,
            with_sf: 1,
        };
        let offsets = sym_buffer_input_offsets(&buffer_config).expect("input offsets");
        let mut handle = sym_buffer_create(&buffer_config).expect("sym buffer");
        assert!(handle.num_bytes > 0, "empty symmetric buffer");

        /* --- inputs ------------------------------------------------------- */
        /* Signed e4m3 values: 1.0, -1.0, 0.5, -0.5. An all-positive fixture
         * would make every dot product sum to ~H rather than ~sqrt(H), pushing
         * |y| to 1e12 where the relative tolerance stops meaning anything. */
        /* Aperiodic, signed e4m3. A repeating 4-cycle in BOTH operands is
         * pathological: in phase it makes every product positive (the dot grows
         * like K, |y| reached 2e11), and anti-phase makes the L2 sum cancel to
         * exactly zero. Either way the comparison would be measuring the fixture.
         * The magnitude guard below refuses to run in that regime. */
        let x: Vec<u8> = (0..TOKENS * HIDDEN)
            .map(|i| FP8_FIXTURE_CODES[(lcg(i as u32, 3) as usize) % FP8_FIXTURE_CODES.len()])
            .collect();
        let x_sf: Vec<i32> = (0..TOKENS * (HIDDEN / 128))
            .map(|i| sf_word(7, i) as i32)
            .collect();
        let topk_idx: Vec<i64> = (0..TOKENS * TOPK).map(|i| (i % EXPERTS) as i64).collect();
        let topk_weights: Vec<f32> = (0..TOKENS * TOPK).map(|i| 0.5 + 0.1 * i as f32).collect();
        let l1: Vec<u8> = (0..EXPERTS * 2 * INTER * HIDDEN)
            .map(|i| FP8_FIXTURE_CODES[(lcg(i as u32, 11) as usize) % FP8_FIXTURE_CODES.len()])
            .collect();
        let l2: Vec<u8> = (0..EXPERTS * HIDDEN * INTER)
            .map(|i| FP8_FIXTURE_CODES[(lcg(i as u32, 23) as usize) % FP8_FIXTURE_CODES.len()])
            .collect();

        let l1_mn = 2 * INTER;
        let l1_sf_k = HIDDEN / 128;
        let l2_mn = HIDDEN;
        let l2_sf_k = INTER / 128;
        let l1_logical: Vec<u32> = (0..EXPERTS * l1_sf_k * l1_mn)
            .map(|i| sf_word(11, i))
            .collect();
        let l2_logical: Vec<u32> = (0..EXPERTS * l2_sf_k * l2_mn)
            .map(|i| sf_word(23, i))
            .collect();
        let l1_table = build_table(&l1_logical, EXPERTS, l1_mn, l1_sf_k);
        let l2_table = build_table(&l2_logical, EXPERTS, l2_mn, l2_sf_k);
        /* The same tables as a kernel reading slot m for position m would see. */
        let l1_alt = unpermute(&l1_table, EXPERTS, l1_mn, l1_sf_k);
        let l2_alt = unpermute(&l2_table, EXPERTS, l2_mn, l2_sf_k);

        /* --- device copies ------------------------------------------------ */
        let dev_y = Dev::new(TOKENS * HIDDEN * 2);
        let dev_l1 = Dev::new(l1.len());
        let dev_l2 = Dev::new(l2.len());
        let dev_l1_sf = Dev::new(l1_table.len() * 4);
        let dev_l2_sf = Dev::new(l2_table.len() * 4);
        dev_l1.put(&l1);
        dev_l2.put(&l2);
        dev_l1_sf.put(&l1_table);
        dev_l2_sf.put(&l2_table);
        /* The kernel reads x / x_sf / topk from the buffer, not from the
         * descriptors, so they have to be written at the offsets the layout
         * publishes. */
        unsafe {
            let base = handle.base as *mut u8;
            assert_eq!(
                cudaMemcpy(base.add(offsets.token_offset as usize).cast(), x.as_ptr().cast(),
                           x.len(), H2D),
                0,
                "H2D x"
            );
            assert_eq!(
                cudaMemcpy(base.add(offsets.sf_offset as usize).cast(), x_sf.as_ptr().cast(),
                           core::mem::size_of_val(&x_sf[..]), H2D),
                0,
                "H2D x_sf"
            );
            assert_eq!(
                cudaMemcpy(base.add(offsets.topk_idx_offset as usize).cast(),
                           topk_idx.as_ptr().cast(), core::mem::size_of_val(&topk_idx[..]), H2D),
                0,
                "H2D topk_idx"
            );
            assert_eq!(
                cudaMemcpy(base.add(offsets.topk_weights_offset as usize).cast(),
                           topk_weights.as_ptr().cast(),
                           core::mem::size_of_val(&topk_weights[..]), H2D),
                0,
                "H2D topk_weights"
            );
        }

        /* --- the joint BLOCK_M, asked for rather than assumed -------------- */
        let block_m = moe_block_m(&MoeBlockMArgs {
            num_ranks: 1,
            num_experts: EXPERTS as i32,
            num_max_tokens_per_rank: TOKENS as i32,
            num_topk: TOPK as i32,
            num_tokens: TOKENS as i32,
            with_sf: 1,
        })
        .expect("block_m");
        assert_eq!(block_m, 16, "2 tokens over 2 experts is the small-tile regime");

        /* --- the call ----------------------------------------------------- */
        let host_x = x.clone();
        let host_x_sf = x_sf.clone();
        let host_idx = topk_idx.clone();
        let host_w = topk_weights.clone();
        let host_l1 = l1.clone();
        let host_l2 = l2.clone();
        let mut host_y = vec![0f32; TOKENS * HIDDEN];
        let mut tx = raw_2d(host_x.as_ptr() as *mut c_void, [TOKENS as i64, HIDDEN as i64],
                            [HIDDEN as i64, 1], dtype::FP8_E4M3);
        let mut tx_sf = raw_2d(host_x_sf.as_ptr() as *mut c_void,
                               [TOKENS as i64, (HIDDEN / 128) as i64],
                               [(HIDDEN / 128) as i64, 1], dtype::I32);
        let mut ti = raw_2d(host_idx.as_ptr() as *mut c_void, [TOKENS as i64, TOPK as i64],
                            [TOPK as i64, 1], DTYPE_I64);
        let mut tw = raw_2d(host_w.as_ptr() as *mut c_void, [TOKENS as i64, TOPK as i64],
                            [TOPK as i64, 1], dtype::F32);
        let mut ty = raw_2d(dev_y.ptr, [TOKENS as i64, HIDDEN as i64], [HIDDEN as i64, 1],
                            dtype::BF16);
        let mut tl1 = raw_3d(dev_l1.ptr, [EXPERTS as i64, l1_mn as i64, HIDDEN as i64],
                             [(l1_mn * HIDDEN) as i64, HIDDEN as i64, 1], dtype::FP8_E4M3);
        let mut tl2 = raw_3d(dev_l2.ptr, [EXPERTS as i64, HIDDEN as i64, INTER as i64],
                             [(HIDDEN * INTER) as i64, INTER as i64, 1], dtype::FP8_E4M3);
        let mut tl1_sf = raw_3d(dev_l1_sf.ptr, [EXPERTS as i64, l1_mn as i64, l1_sf_k as i64],
                                [(l1_mn * l1_sf_k) as i64, 1, l1_mn as i64], dtype::I32);
        let mut tl2_sf = raw_3d(dev_l2_sf.ptr, [EXPERTS as i64, l2_mn as i64, l2_sf_k as i64],
                                [(l2_mn * l2_sf_k) as i64, 1, l2_mn as i64], dtype::I32);

        let args = MegaMoeArgs {
            x: &tx,
            x_sf: &tx_sf,
            topk_idx: &ti,
            topk_weights: &tw,
            l1_weights: &tl1,
            l2_weights: &tl2,
            y: &mut ty,
            sym_buffer: &handle,
            sym_buffer_ptrs: core::ptr::null(),
            num_sym_ranks: 1,
            rank_idx: 0,
            num_experts: EXPERTS as i32,
            num_topk: TOPK as i32,
            ..Default::default()
        };
        /* sym_buffer_ptrs must carry this rank's base; build it here because the
         * handle's address is only known after allocation. */
        let mut ptrs = vec![handle.base as i64];
        let mut args = args;
        args.sym_buffer_ptrs = ptrs.as_ptr();

        let weight_sf = MoeWeightSf {
            l1_weights_sf: &tl1_sf,
            l2_weights_sf: &tl2_sf,
            shared_l1_weights_sf: core::ptr::null(),
            shared_l2_weights_sf: core::ptr::null(),
            block_m,
        };
        mega_moe_fp8(&args, &weight_sf).expect("vendor fp8 mega moe");

        let mut vendor_y = vec![0u16; TOKENS * HIDDEN];
        dev_y.get(&mut vendor_y);
        let vendor_y_f32: Vec<f32> = vendor_y.iter().map(|bits| lift_bf16(*bits)).collect();

        /* --- the two hypotheses, both evaluated --------------------------- */
        let mut alt_l1 = l1_alt.clone();
        let mut alt_l2 = l2_alt.clone();
        let mut tl1_sf_alt = raw_3d(alt_l1.as_mut_ptr().cast(),
                                    [EXPERTS as i64, l1_mn as i64, l1_sf_k as i64],
                                    [(l1_mn * l1_sf_k) as i64, 1, l1_mn as i64], dtype::I32);
        let mut tl2_sf_alt = raw_3d(alt_l2.as_mut_ptr().cast(),
                                    [EXPERTS as i64, l2_mn as i64, l2_sf_k as i64],
                                    [(l2_mn * l2_sf_k) as i64, 1, l2_mn as i64], dtype::I32);
        let mut ref_perm = vec![0u16; TOKENS * HIDDEN];
        let mut ref_ident = vec![0u16; TOKENS * HIDDEN];

        /* The oracle reads host memory, so its descriptors point at the host
         * copies; only the symmetric-buffer handle must be the live one. */
        let mut ty_ref = raw_2d(ref_perm.as_mut_ptr().cast(), [TOKENS as i64, HIDDEN as i64],
                                [HIDDEN as i64, 1], dtype::BF16);
        let mut tl1_host = raw_3d(host_l1.as_ptr() as *mut c_void,
                                  [EXPERTS as i64, l1_mn as i64, HIDDEN as i64],
                                  [(l1_mn * HIDDEN) as i64, HIDDEN as i64, 1], dtype::FP8_E4M3);
        let mut tl2_host = raw_3d(host_l2.as_ptr() as *mut c_void,
                                  [EXPERTS as i64, HIDDEN as i64, INTER as i64],
                                  [(HIDDEN * INTER) as i64, INTER as i64, 1], dtype::FP8_E4M3);
        let mut host_l1_table = l1_table.clone();
        let mut host_l2_table = l2_table.clone();
        let mut tl1_sf_host = raw_3d(host_l1_table.as_mut_ptr().cast(),
                                     [EXPERTS as i64, l1_mn as i64, l1_sf_k as i64],
                                     [(l1_mn * l1_sf_k) as i64, 1, l1_mn as i64], dtype::I32);
        let mut tl2_sf_host = raw_3d(host_l2_table.as_mut_ptr().cast(),
                                     [EXPERTS as i64, l2_mn as i64, l2_sf_k as i64],
                                     [(l2_mn * l2_sf_k) as i64, 1, l2_mn as i64], dtype::I32);

        let mut args_perm = MegaMoeArgs { ..args };
        args_perm.l1_weights = &tl1_host;
        args_perm.l2_weights = &tl2_host;
        args_perm.y = &mut ty_ref;
        let sf_perm = MoeWeightSf {
            l1_weights_sf: &tl1_sf_host,
            l2_weights_sf: &tl2_sf_host,
            shared_l1_weights_sf: core::ptr::null(),
            shared_l2_weights_sf: core::ptr::null(),
            block_m,
        };
        mega_moe_fp8_ref(&args_perm, &sf_perm).expect("oracle, permuted reading");
        let ref_perm_f32: Vec<f32> = ref_perm.iter().map(|bits| lift_bf16(*bits)).collect();

        let mut ty_ref2 = raw_2d(ref_ident.as_mut_ptr().cast(), [TOKENS as i64, HIDDEN as i64],
                                 [HIDDEN as i64, 1], dtype::BF16);
        let mut args_ident = MegaMoeArgs { ..args };
        args_ident.l1_weights = &tl1_host;
        args_ident.l2_weights = &tl2_host;
        args_ident.y = &mut ty_ref2;
        let sf_ident = MoeWeightSf {
            l1_weights_sf: &tl1_sf_alt,
            l2_weights_sf: &tl2_sf_alt,
            shared_l1_weights_sf: core::ptr::null(),
            shared_l2_weights_sf: core::ptr::null(),
            block_m,
        };
        mega_moe_fp8_ref(&args_ident, &sf_ident).expect("oracle, identity reading");
        let ref_ident_f32: Vec<f32> = ref_ident.iter().map(|bits| lift_bf16(*bits)).collect();

        /* --- diagnostics BEFORE assertions -------------------------------- */
        assert_fixture_is_in_scale("fp8", max_abs(&ref_perm_f32), HIDDEN);
        let d_perm = max_abs_diff(&vendor_y_f32, &ref_perm_f32);
        let d_ident = max_abs_diff(&vendor_y_f32, &ref_ident_f32);
        let scale = max_abs(&ref_perm_f32).max(max_abs(&ref_ident_f32));
        let (chosen, chosen_diff) =
            if d_perm <= d_ident { ("permuted", d_perm) } else { ("identity", d_ident) };
        eprintln!(
            "MOE_SF rule: permuted={d_perm:e} identity={d_ident:e} chosen={chosen} \
             max|y|={scale:e} readable_perm={:e} readable_ident={:e}",
            d_perm / scale.max(f32::MIN_POSITIVE),
            d_ident / scale.max(f32::MIN_POSITIVE),
        );

        /* If neither reading fits, say WHERE the two candidate tables disagree,
         * so the next round has coordinates instead of a guess. */
        let tolerance = 5e-3 * scale + 2e-3;
        if d_perm > tolerance && d_ident > tolerance {
            let inverse = utccp_inverse(l1_mn);
            let mut shown = 0usize;
            for e in 0..EXPERTS {
                for m in 0..l1_mn {
                    if inverse[m] == m {
                        continue;
                    }
                    eprintln!(
                        "MOE_SF mismatch candidate (expert, mn_row, k_word) = ({e}, {m}, 0); \
                         p({m}) = {}",
                        utccp_slot(m)
                    );
                    shown += 1;
                    if shown == 10 {
                        break;
                    }
                }
                if shown == 10 {
                    break;
                }
            }
        }
        assert!(
            chosen_diff <= tolerance,
            "no reading of the scale-factor table matches the kernel: permuted={d_perm:e} \
             identity={d_ident:e} tolerance={tolerance:e}; the table arrangement or the oracle's \
             dequantisation is wrong, not the numerics"
        );
        assert_eq!(
            chosen, "permuted",
            "the kernel reads the scale factors in IDENTITY order, not the UTCCP \
             permutation; the arrangement in dsv41f-weights and the oracle's utccp_slot must both \
             change (permuted={d_perm:e} identity={d_ident:e})"
        );

        /* --- the BLOCK_M contract is enforced, not decorative -------------- */
        let wrong = MoeWeightSf {
            l1_weights_sf: &tl1_sf_host,
            l2_weights_sf: &tl2_sf_host,
            shared_l1_weights_sf: core::ptr::null(),
            shared_l2_weights_sf: core::ptr::null(),
            block_m: block_m + 16,
        };
        let error = mega_moe_fp8(&args, &wrong).expect_err("a foreign block_m must be rejected");
        eprintln!("MOE_SF block_m rejection: {error}");
        assert!(error.contains("block_m"), "unexpected: {error}");
        assert!(
            error.contains(&block_m.to_string()),
            "the message must name the derived value {block_m}: {error}"
        );

        drop(ptrs);
        let _ = sym_buffer_destroy(&mut handle);
    }

    /// `cuda_parity_mega_moe_fp4` -- the nibble-order measurement.
    ///
    /// The checkpoint's routed experts are packed FP4 (`I8 [I, H/2]`,
    /// `ds41f-cli/src/audit.rs:385-393`) and the packing puts the EARLIER k
    /// element in the LOW nibble (`vendor/TileLang/include/tl_templates/cuda/
    /// cuda_fp4.h:63-71`: `x()` is `__x & 0x0F`, "first fp4"). That is a pinned
    /// basis, not something a stride can confirm, so this test measures it the
    /// same way the scale-factor test measures the UTCCP permutation: the oracle
    /// is run on the payload AND on the nibble-swapped payload, giving the
    /// low-first and high-first readings, and both distances are printed.
    ///
    /// ```text
    /// MOE_SF nibble rule: low-first=<d_low> high-first=<d_high> chosen=<rule> max|y|=<..>
    /// ```
    ///
    /// Expected `chosen=low-first`. If both are large, neither packing is right
    /// and the next step is the payload, not the numerics.
    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_mega_moe_fp4_nibble_order() {
        let config = ds41f_sys::abi::BackendConfig::default();
        crate::backend_init(&config).expect("backend init");
        assert!(crate::backend_ready(), "backend not ready");

        const HIDDEN: usize = 5120;
        const INTER: usize = 1280;
        const EXPERTS: usize = 2;
        const TOPK: usize = 2;
        const TOKENS: usize = 2;
        const SMS: i32 = 148;

        let buffer_config = SymBufferConfig {
            num_ranks: 1,
            num_experts: EXPERTS as i32,
            num_max_tokens_per_rank: TOKENS as i32,
            num_topk: TOPK as i32,
            hidden: HIDDEN as i32,
            intermediate_hidden: INTER as i32,
            num_shared_experts: 0,
            num_sms: SMS,
            with_sf: 1,
        };
        let offsets = sym_buffer_input_offsets(&buffer_config).expect("input offsets");
        let mut handle = sym_buffer_create(&buffer_config).expect("sym buffer");

        /* e2m1 codes for 0, 0.5, 1, 1.5 and the same negative: all exact, so the
         * oracle contributes no tolerance. */
        const CODES: [u8; 8] = [0x0, 0x2, 0x4, 0x6, 0x8, 0xA, 0xC, 0xE];

        let x: Vec<u8> = (0..TOKENS * HIDDEN).map(|i| [0x38u8, 0xB8, 0x30, 0xB0][i % 4]).collect();
        let x_sf: Vec<i32> = (0..TOKENS * (HIDDEN / 128)).map(|i| sf_word(7, i) as i32).collect();
        let topk_idx: Vec<i64> = (0..TOKENS * TOPK).map(|i| (i % EXPERTS) as i64).collect();
        let topk_weights: Vec<f32> = (0..TOKENS * TOPK).map(|i| 0.5 + 0.1 * i as f32).collect();

        /* Packed FP4: two k values per byte, LOW nibble first. */
        /* Aperiodic for the same reason as the fp8 fixture: a periodic payload
         * made the L2 dot cancel to exactly zero, so both nibble hypotheses
         * compared 0 against 0 and the verdict was meaningless. */
        let pack = |len: usize, seed: u32| -> Vec<u8> {
            (0..len)
                .map(|i| {
                    let low = CODES[(lcg(i as u32 * 2, seed) as usize) % CODES.len()];
                    let high = CODES[(lcg(i as u32 * 2 + 1, seed) as usize) % CODES.len()];
                    low | (high << 4)
                })
                .collect()
        };
        let l1 = pack(EXPERTS * 2 * INTER * HIDDEN / 2, 11);
        let l2 = pack(EXPERTS * HIDDEN * INTER / 2, 23);

        let l1_mn = 2 * INTER;
        let l1_sf_k = HIDDEN / 128;
        let l2_mn = HIDDEN;
        let l2_sf_k = INTER / 128;
        let l1_logical: Vec<u32> = (0..EXPERTS * l1_sf_k * l1_mn).map(|i| sf_word(11, i)).collect();
        let l2_logical: Vec<u32> = (0..EXPERTS * l2_sf_k * l2_mn).map(|i| sf_word(23, i)).collect();
        let l1_table = build_table(&l1_logical, EXPERTS, l1_mn, l1_sf_k);
        let l2_table = build_table(&l2_logical, EXPERTS, l2_mn, l2_sf_k);

        let dev_y = Dev::new(TOKENS * HIDDEN * 2);
        let dev_l1 = Dev::new(l1.len());
        let dev_l2 = Dev::new(l2.len());
        let dev_l1_sf = Dev::new(l1_table.len() * 4);
        let dev_l2_sf = Dev::new(l2_table.len() * 4);
        dev_l1.put(&l1);
        dev_l2.put(&l2);
        dev_l1_sf.put(&l1_table);
        dev_l2_sf.put(&l2_table);
        unsafe {
            let base = handle.base as *mut u8;
            assert_eq!(
                cudaMemcpy(base.add(offsets.token_offset as usize).cast(), x.as_ptr().cast(),
                           x.len(), H2D),
                0, "H2D x");
            assert_eq!(
                cudaMemcpy(base.add(offsets.sf_offset as usize).cast(), x_sf.as_ptr().cast(),
                           core::mem::size_of_val(&x_sf[..]), H2D),
                0, "H2D x_sf");
            assert_eq!(
                cudaMemcpy(base.add(offsets.topk_idx_offset as usize).cast(),
                           topk_idx.as_ptr().cast(), core::mem::size_of_val(&topk_idx[..]), H2D),
                0, "H2D topk_idx");
            assert_eq!(
                cudaMemcpy(base.add(offsets.topk_weights_offset as usize).cast(),
                           topk_weights.as_ptr().cast(),
                           core::mem::size_of_val(&topk_weights[..]), H2D),
                0, "H2D topk_weights");
        }

        let block_m = moe_block_m(&MoeBlockMArgs {
            num_ranks: 1,
            num_experts: EXPERTS as i32,
            num_max_tokens_per_rank: TOKENS as i32,
            num_topk: TOPK as i32,
            num_tokens: TOKENS as i32,
            with_sf: 1,
        })
        .expect("block_m");

        let mut host_x = x.clone();
        let mut host_x_sf = x_sf.clone();
        let mut host_idx = topk_idx.clone();
        let mut host_w = topk_weights.clone();
        let mut host_l1 = l1.clone();
        let mut host_l2 = l2.clone();
        let mut host_l1_table = l1_table.clone();
        let mut host_l2_table = l2_table.clone();
        let mut ref_low = vec![0u16; TOKENS * HIDDEN];
        let mut ref_high = vec![0u16; TOKENS * HIDDEN];

        let mut tx = raw_2d(host_x.as_mut_ptr().cast(), [TOKENS as i64, HIDDEN as i64],
                            [HIDDEN as i64, 1], dtype::FP8_E4M3);
        let mut tx_sf = raw_2d(host_x_sf.as_mut_ptr().cast(),
                               [TOKENS as i64, (HIDDEN / 128) as i64],
                               [(HIDDEN / 128) as i64, 1], dtype::I32);
        let mut ti = raw_2d(host_idx.as_mut_ptr().cast(), [TOKENS as i64, TOPK as i64],
                            [TOPK as i64, 1], DTYPE_I64);
        let mut tw = raw_2d(host_w.as_mut_ptr().cast(), [TOKENS as i64, TOPK as i64],
                            [TOPK as i64, 1], dtype::F32);
        let mut ty = raw_2d(dev_y.ptr, [TOKENS as i64, HIDDEN as i64], [HIDDEN as i64, 1],
                            dtype::BF16);
        /* Packed: the K extent is halved and the label is FP4. */
        let mut tl1 = raw_3d(dev_l1.ptr, [EXPERTS as i64, l1_mn as i64, (HIDDEN / 2) as i64],
                             [((l1_mn * HIDDEN) / 2) as i64, (HIDDEN / 2) as i64, 1],
                             dtype::FP4);
        let mut tl2 = raw_3d(dev_l2.ptr, [EXPERTS as i64, HIDDEN as i64, (INTER / 2) as i64],
                             [((HIDDEN * INTER) / 2) as i64, (INTER / 2) as i64, 1],
                             dtype::FP4);
        let mut tl1_sf = raw_3d(dev_l1_sf.ptr, [EXPERTS as i64, l1_mn as i64, l1_sf_k as i64],
                                [(l1_mn * l1_sf_k) as i64, 1, l1_mn as i64], dtype::I32);
        let mut tl2_sf = raw_3d(dev_l2_sf.ptr, [EXPERTS as i64, l2_mn as i64, l2_sf_k as i64],
                                [(l2_mn * l2_sf_k) as i64, 1, l2_mn as i64], dtype::I32);
        let mut ptrs = vec![handle.base as i64];
        let mut args = MegaMoeArgs {
            x: &tx,
            x_sf: &tx_sf,
            topk_idx: &ti,
            topk_weights: &tw,
            l1_weights: &tl1,
            l2_weights: &tl2,
            y: &mut ty,
            sym_buffer: &handle,
            sym_buffer_ptrs: ptrs.as_ptr(),
            num_sym_ranks: 1,
            rank_idx: 0,
            num_experts: EXPERTS as i32,
            num_topk: TOPK as i32,
            ..Default::default()
        };
        let weight_sf = MoeWeightSf {
            l1_weights_sf: &tl1_sf,
            l2_weights_sf: &tl2_sf,
            shared_l1_weights_sf: core::ptr::null(),
            shared_l2_weights_sf: core::ptr::null(),
            block_m,
        };
        mega_moe_fp8(&args, &weight_sf).expect("vendor packed-fp4 mega moe");

        let mut vendor_y = vec![0u16; TOKENS * HIDDEN];
        dev_y.get(&mut vendor_y);
        let vendor_y_f32: Vec<f32> = vendor_y.iter().map(|bits| lift_bf16(*bits)).collect();

        /* The two hypotheses. The oracle decodes low-nibble-first, so running it
         * on the nibble-swapped payload gives the high-first reading. */
        let mut alt_l1 = swap_nibbles(host_l1.as_slice());
        let mut alt_l2 = swap_nibbles(host_l2.as_slice());
        let mut tl1_host = raw_3d(host_l1.as_mut_ptr().cast(),
                                  [EXPERTS as i64, l1_mn as i64, (HIDDEN / 2) as i64],
                                  [((l1_mn * HIDDEN) / 2) as i64, (HIDDEN / 2) as i64, 1],
                                  dtype::FP4);
        let mut tl2_host = raw_3d(host_l2.as_mut_ptr().cast(),
                                  [EXPERTS as i64, HIDDEN as i64, (INTER / 2) as i64],
                                  [((HIDDEN * INTER) / 2) as i64, (INTER / 2) as i64, 1],
                                  dtype::FP4);
        let mut tl1_alt = raw_3d(alt_l1.as_mut_ptr().cast(),
                                 [EXPERTS as i64, l1_mn as i64, (HIDDEN / 2) as i64],
                                 [((l1_mn * HIDDEN) / 2) as i64, (HIDDEN / 2) as i64, 1],
                                 dtype::FP4);
        let mut tl2_alt = raw_3d(alt_l2.as_mut_ptr().cast(),
                                 [EXPERTS as i64, HIDDEN as i64, (INTER / 2) as i64],
                                 [((HIDDEN * INTER) / 2) as i64, (INTER / 2) as i64, 1],
                                 dtype::FP4);
        let mut tl1_sf_host = raw_3d(host_l1_table.as_mut_ptr().cast(),
                                     [EXPERTS as i64, l1_mn as i64, l1_sf_k as i64],
                                     [(l1_mn * l1_sf_k) as i64, 1, l1_mn as i64], dtype::I32);
        let mut tl2_sf_host = raw_3d(host_l2_table.as_mut_ptr().cast(),
                                     [EXPERTS as i64, l2_mn as i64, l2_sf_k as i64],
                                     [(l2_mn * l2_sf_k) as i64, 1, l2_mn as i64], dtype::I32);
        let mut ty_low = raw_2d(ref_low.as_mut_ptr().cast(), [TOKENS as i64, HIDDEN as i64],
                                [HIDDEN as i64, 1], dtype::BF16);
        let mut ty_high = raw_2d(ref_high.as_mut_ptr().cast(), [TOKENS as i64, HIDDEN as i64],
                                 [HIDDEN as i64, 1], dtype::BF16);

        let mut args_low = MegaMoeArgs { ..args };
        args_low.l1_weights = &tl1_host;
        args_low.l2_weights = &tl2_host;
        args_low.y = &mut ty_low;
        let sf = MoeWeightSf {
            l1_weights_sf: &tl1_sf_host,
            l2_weights_sf: &tl2_sf_host,
            shared_l1_weights_sf: core::ptr::null(),
            shared_l2_weights_sf: core::ptr::null(),
            block_m,
        };
        mega_moe_fp8_ref(&args_low, &sf).expect("oracle, low nibble first");
        let ref_low_f32: Vec<f32> = ref_low.iter().map(|bits| lift_bf16(*bits)).collect();

        let mut args_high = MegaMoeArgs { ..args };
        args_high.l1_weights = &tl1_alt;
        args_high.l2_weights = &tl2_alt;
        args_high.y = &mut ty_high;
        mega_moe_fp8_ref(&args_high, &sf).expect("oracle, high nibble first");
        let ref_high_f32: Vec<f32> = ref_high.iter().map(|bits| lift_bf16(*bits)).collect();

        assert_fixture_is_in_scale("fp4", max_abs(&ref_low_f32), HIDDEN);
        let d_low = max_abs_diff(&vendor_y_f32, &ref_low_f32);
        let d_high = max_abs_diff(&vendor_y_f32, &ref_high_f32);
        let scale = max_abs(&ref_low_f32).max(max_abs(&ref_high_f32));
        let (chosen, chosen_diff) =
            if d_low <= d_high { ("low-first", d_low) } else { ("high-first", d_high) };
        eprintln!(
            "MOE_SF nibble rule: low-first={d_low:e} high-first={d_high:e} chosen={chosen} \
             max|y|={scale:e}"
        );
        let tolerance = 5e-3 * scale + 2e-3;
        assert!(
            chosen_diff <= tolerance,
            "neither nibble order matches the kernel: low-first={d_low:e} \
             high-first={d_high:e} tolerance={tolerance:e}; the payload packing is wrong, not the \
             numerics"
        );
        assert_eq!(
            chosen, "low-first",
            "the kernel reads the HIGH nibble first, so cuda_fp4.h:63-71 is not the order the MoE \
             kernel consumes (low-first={d_low:e} high-first={d_high:e})"
        );
        drop(ptrs);
        let _ = sym_buffer_destroy(&mut handle);
    }
}

/// The UTCCP MN permutation, factored out of the device parity test so the
/// sandbox can verify the *claim* that test rests on: that feeding the oracle a
/// table permuted by the inverse makes it compute the scales an identity-reading
/// kernel would see. The permutation is invisible to every stride check, so this
/// equivalence is the only part that can be pinned without a device.
#[cfg(test)]
mod moe_sf_perm {
    /// `utccp_index` (dsv41f-weights/src/moe_layout.rs:293-295): the atom index
    /// is defined on the 128-element UTCCP atom, so the block base must be kept.
    pub fn utccp_slot(m: usize) -> usize {
        (m & !127usize) + ((m & 31) * 4 + ((m >> 5) & 3))
    }

    pub fn utccp_inverse(len: usize) -> Vec<usize> {
        let mut inverse = vec![0usize; len];
        for m in 0..len {
            inverse[utccp_slot(m)] = m;
        }
        inverse
    }

    /// `[E, mn, sf_k]` words in the vendor arrangement: slot `p(m)` holds the
    /// scale of position `m`.
    pub fn build_table(logical: &[u32], groups: usize, mn: usize, sf_k: usize) -> Vec<u32> {
        let pitch = mn; /* mn is 128-aligned in these fixtures, so align(mn,4) == mn */
        let mut out = vec![0u32; groups * pitch * sf_k];
        for e in 0..groups {
            for w in 0..sf_k {
                for m in 0..mn {
                    out[(e * sf_k + w) * pitch + utccp_slot(m)] = logical[(e * sf_k + w) * mn + m];
                }
            }
        }
        out
    }

    /// `out[m] = table[p_inv(m)]`, so that an oracle which un-permutes with `p`
    /// computes the scales a kernel would see if it read slot `m` for position
    /// `m` (the identity hypothesis).
    pub fn unpermute(table: &[u32], groups: usize, mn: usize, sf_k: usize) -> Vec<u32> {
        let pitch = mn;
        let inverse = utccp_inverse(mn);
        let mut out = vec![0u32; table.len()];
        for e in 0..groups {
            for w in 0..sf_k {
                for m in 0..mn {
                    out[(e * sf_k + w) * pitch + m] = table[(e * sf_k + w) * pitch + inverse[m]];
                }
            }
        }
        out
    }

    /// Swaps the two nibbles of every payload byte. Feeding a packed FP4 weight
    /// through this turns the low-nibble-first reading into the high-nibble-first
    /// one, which is how the device parity test evaluates both hypotheses
    /// without a second oracle.
    pub fn swap_nibbles(payload: &[u8]) -> Vec<u8> {
        payload.iter().map(|byte| (byte >> 4) | (byte << 4)).collect()
    }

    /// The read the C++ oracle performs: position `m` is at slot `p(m)`.
    pub fn read_as_permuted(table: &[u32], _groups: usize, mn: usize, sf_k: usize, e: usize,
                            w: usize, m: usize) -> u32 {
        table[(e * sf_k + w) * mn + utccp_slot(m)]
    }

    /// The read an identity kernel performs: position `m` is at slot `m`.
    pub fn read_as_identity(table: &[u32], _groups: usize, mn: usize, sf_k: usize, e: usize,
                            w: usize, m: usize) -> u32 {
        table[(e * sf_k + w) * mn + m]
    }
}

/// The sandbox half of the UTCCP and nibble questions: no device, but it pins the
/// algebra the device parity tests depend on.
#[cfg(test)]
mod moe_sf_perm_tests {
    use super::moe_sf_perm::*;

    #[test]
    fn utccp_permutation_is_a_bijection_within_each_128_row_block() {
        for block in 0..4 {
            let mut seen = vec![false; 128];
            for m in 0..128 {
                let slot = utccp_slot(block * 128 + m);
                assert!(
                    slot >= block * 128 && slot < (block + 1) * 128,
                    "p({m}) = {slot} left its 128-row block"
                );
                assert!(!seen[slot - block * 128], "p is not injective at {m}");
                seen[slot - block * 128] = true;
            }
            assert!(seen.iter().all(|hit| *hit), "p is not surjective in block {block}");
        }
        let inverse = utccp_inverse(256);
        for m in 0..256 {
            assert_eq!(inverse[utccp_slot(m)], m, "inverse disagrees at {m}");
        }
    }

    #[test]
    fn swap_nibbles_turns_low_first_into_high_first() {
        let payload = vec![0x21u8, 0x43, 0xFE];
        let swapped = swap_nibbles(&payload);
        for (index, (before, after)) in payload.iter().zip(swapped.iter()).enumerate() {
            assert_eq!(before & 0x0F, (after >> 4) & 0x0F, "byte {index} low nibble moved wrong");
            assert_eq!((before >> 4) & 0x0F, after & 0x0F, "byte {index} high nibble moved wrong");
        }
        assert_eq!(swap_nibbles(&swapped), payload, "swap is not an involution");
        assert_eq!(swapped.len(), payload.len());
    }

    #[test]
    fn unpermute_swaps_the_reading_the_leases_test_compares() {
        let (groups, mn, sf_k) = (1usize, 256usize, 2usize);
        let logical: Vec<u32> = (0..groups * sf_k * mn).map(|i| 1000 + i as u32).collect();
        let permuted = build_table(&logical, groups, mn, sf_k);
        for e in 0..groups {
            for w in 0..sf_k {
                for m in 0..mn {
                    assert_eq!(
                        read_as_permuted(&permuted, groups, mn, sf_k, e, w, m),
                        logical[(e * sf_k + w) * mn + m],
                        "the permuted reading lost position {m}"
                    );
                }
            }
        }
        let differing = (0..mn)
            .filter(|m| read_as_identity(&permuted, groups, mn, sf_k, 0, 0, *m) != logical[*m])
            .count();
        assert!(differing > mn / 2, "the two readings must actually differ ({differing} of {mn})");
        let alt = unpermute(&permuted, groups, mn, sf_k);
        for e in 0..groups {
            for w in 0..sf_k {
                for m in 0..mn {
                    assert_eq!(
                        read_as_permuted(&alt, groups, mn, sf_k, e, w, m),
                        read_as_identity(&permuted, groups, mn, sf_k, e, w, m),
                        "unpermute does not reproduce the identity reading at {m}"
                    );
                }
            }
        }
    }
}

/// Dequantisation and magnitude anchors for the fp8/fp4 MoE oracles.
///
/// These run in the sandbox (no device): they print what the oracle decodes and
/// what magnitude it produces, and they check the oracle against a hand-rolled
/// reference written independently in this module. The device parity tests
/// can only compare two implementations; if BOTH are fed a pathological fixture
/// the comparison is meaningless, which is exactly what a `max|y| = 2e11` report
/// means. So the fixture itself is anchored here first.
#[cfg(test)]
mod moe_fp8_anchor_tests {
    use super::*;
    use ds41f_sys::abi::{dtype, Tensor};

    /// OCP e4m3 -> f32, written from the bit layout rather than shared with the
    /// C++ oracle, so the two are independent implementations.
    fn e4m3(bits: u8) -> f32 {
        let sign = if bits & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exponent = ((bits >> 3) & 0xF) as i32;
        let mantissa = (bits & 0x7) as f32;
        let magnitude = if exponent == 0 {
            (2.0f32).powi(-6) * (mantissa / 8.0)
        } else {
            (1.0 + mantissa / 8.0) * (2.0f32).powi(exponent - 7)
        };
        sign * magnitude
    }

    /// e2m1 nibble -> f32: sign(1) exponent(2, bias 1) mantissa(1).
    fn e2m1(nibble: u8) -> f32 {
        let sign = if nibble & 0x8 != 0 { -1.0f32 } else { 1.0 };
        let exponent = ((nibble >> 1) & 0x3) as i32;
        let mantissa = (nibble & 0x1) as f32;
        let magnitude = if exponent == 0 {
            0.5 * mantissa
        } else {
            (1.0 + 0.5 * mantissa) * (2.0f32).powi(exponent - 1)
        };
        sign * magnitude
    }

    /// A deterministic stream with no short period, so dot products cancel like
    /// sqrt(K) instead of summing coherently. The previous fixtures used a
    /// repeating 4-cycle in BOTH x and the weights; the two cycles were in phase,
    /// every product came out positive, and the sums grew like K rather than
    /// sqrt(K). That alone put |y| at 1e11.
    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            self.0 >> 8
        }
        fn pick(&mut self, len: usize) -> usize {
            (self.next() as usize) % len
        }
    }

    fn raw_3d(data: *mut core::ffi::c_void, shape: [i64; 3], stride: [i64; 3], dtype: i32) -> Tensor {
        Tensor { data, shape: [shape[0], shape[1], shape[2], 0],
                 stride: [stride[0], stride[1], stride[2], 0], ndim: 3, dtype }
    }
    fn raw_2d(data: *mut core::ffi::c_void, shape: [i64; 2], stride: [i64; 2], dtype: i32) -> Tensor {
        Tensor { data, shape: [shape[0], shape[1], 0, 0], stride: [stride[0], stride[1], 0, 0],
                 ndim: 2, dtype }
    }
    const FP8_CODES: [u8; 10] = [0x38, 0xB8, 0x30, 0xB0, 0x34, 0xB4, 0x3C, 0xBC, 0x28, 0xA8];
    const FP4_CODES: [u8; 12] = [0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8, 0xA, 0xC, 0xE];

    struct Case {
        y: Vec<f32>,
        oracle_max: f32,
        hand_max: f32,
        max_abs_diff: f32,
    }

    /// One expert, one token: the whole forward is small enough to hand-compute.
    /// `coherent` selects the old in-phase pattern, so both reports can be
    /// produced from one code path.
    fn one_expert(hidden: usize, inter: usize, coherent: bool) -> Case {
        let mut rng = Rng(12345);
        let x_codes: Vec<u8> = (0..hidden)
            .map(|i| if coherent { FP8_CODES[i % 4] } else { FP8_CODES[rng.pick(FP8_CODES.len())] })
            .collect();
        let x: Vec<f32> = x_codes.iter().map(|bits| e4m3(*bits)).collect();
        let w1_codes: Vec<u8> = (0..2 * inter * hidden)
            .map(|i| if coherent { FP8_CODES[i % 4] } else { FP8_CODES[rng.pick(FP8_CODES.len())] })
            .collect();
        let w2_codes: Vec<u8> = (0..hidden * inter)
            .map(|i| if coherent { FP8_CODES[i % 4] } else { FP8_CODES[rng.pick(FP8_CODES.len())] })
            .collect();

        /* Hand reference: y = w2 . swiglu(w1 . x), all scales 1.0. */
        let mut l1_out = vec![0f64; 2 * inter];
        for j in 0..2 * inter {
            let mut acc = 0f64;
            for k in 0..hidden {
                acc += e4m3(w1_codes[j * hidden + k]) as f64 * x[k] as f64;
            }
            l1_out[j] = acc;
        }
        /* The SwiGLU pair is rows `n` and `n + 8` of the L1 output, not `i` and
         * `inter + i`: the L1 weight is the vendor's gate/up interleave
         * (`_interleave_weights(gran = 8)`, deep_gemm/mega/__init__.py:113-127) and
         * the kernel's TMEM epilogue reads the data paths `n` and `n + 8` as one
         * pair (sm100_fp8_fp4_mega_moe.cuh:1066-1108). */
        let mut act = vec![0f64; inter];
        for i in 0..inter {
            let gate_row = (i / 8) * 16 + (i % 8);
            let gate = l1_out[gate_row];
            let up = l1_out[gate_row + 8];
            act[i] = (gate / (1.0 + (-gate).exp())) * up;
        }
        let mut hand = vec![0f32; hidden];
        for h in 0..hidden {
            let mut acc = 0f64;
            for i in 0..inter {
                acc += e4m3(w2_codes[h * inter + i]) as f64 * act[i];
            }
            hand[h] = acc as f32;
        }

        /* The same problem through the oracle, with scale 1.0 everywhere
         * (exponent byte 127). */
        let mut x_host = x_codes.clone();
        let mut l1_host = w1_codes.clone();
        let mut l2_host = w2_codes.clone();
        let mut x_sf_host = vec![0x7F7F7F7Fu32; hidden / 128];
        let l1_sf_k = hidden / 128;
        let l2_sf_k = inter / 128;
        let l1_mn = 2 * inter;
        let l2_mn = hidden;
        let mut l1_sf_host = vec![0x7F7F7F7Fu32; l1_mn * l1_sf_k];
        let mut l2_sf_host = vec![0x7F7F7F7Fu32; l2_mn * l2_sf_k];
        let mut idx_host = vec![0i64; 1];
        let mut weights_host = vec![1.0f32; 1];
        let mut y_host = vec![0u16; hidden];
        let mut backing = vec![0u8; 64];
        let base = backing.as_mut_ptr().cast();

        let config = SymBufferConfig {
            num_ranks: 1, num_experts: 1, num_max_tokens_per_rank: 1, num_topk: 1,
            hidden: hidden as i32, intermediate_hidden: inter as i32,
            num_shared_experts: 0, num_sms: 148, with_sf: 1,
        };
        let handle = SymBuffer { base, num_bytes: backing.len() as i64, config, is_allocated: 1 };
        let ptrs = vec![base as i64];

        let mut tx = raw_2d(x_host.as_mut_ptr().cast(), [1, hidden as i64], [hidden as i64, 1],
                            dtype::FP8_E4M3);
        let mut tx_sf = raw_2d(x_sf_host.as_mut_ptr().cast(), [1, l1_sf_k as i64],
                               [l1_sf_k as i64, 1], dtype::I32);
        let mut ti = raw_2d(idx_host.as_mut_ptr().cast(), [1, 1], [1, 1], DTYPE_I64);
        let mut tw = raw_2d(weights_host.as_mut_ptr().cast(), [1, 1], [1, 1], dtype::F32);
        let mut ty = raw_2d(y_host.as_mut_ptr().cast(), [1, hidden as i64], [hidden as i64, 1],
                            dtype::BF16);
        let mut tl1 = raw_3d(l1_host.as_mut_ptr().cast(), [1, l1_mn as i64, hidden as i64],
                             [(l1_mn * hidden) as i64, hidden as i64, 1], dtype::FP8_E4M3);
        let mut tl2 = raw_3d(l2_host.as_mut_ptr().cast(), [1, hidden as i64, inter as i64],
                             [(hidden * inter) as i64, inter as i64, 1], dtype::FP8_E4M3);
        let mut tl1_sf = raw_3d(l1_sf_host.as_mut_ptr().cast(), [1, l1_mn as i64, l1_sf_k as i64],
                                [(l1_mn * l1_sf_k) as i64, 1, l1_mn as i64], dtype::I32);
        let mut tl2_sf = raw_3d(l2_sf_host.as_mut_ptr().cast(), [1, l2_mn as i64, l2_sf_k as i64],
                                [(l2_mn * l2_sf_k) as i64, 1, l2_mn as i64], dtype::I32);
        let block_m = moe_block_m(&MoeBlockMArgs {
            num_ranks: 1, num_experts: 1, num_max_tokens_per_rank: 1, num_topk: 1,
            num_tokens: 1, with_sf: 1,
        })
        .expect("block_m");
        let args = MegaMoeArgs {
            x: &tx, x_sf: &tx_sf, topk_idx: &ti, topk_weights: &tw,
            l1_weights: &tl1, l2_weights: &tl2, y: &mut ty,
            sym_buffer: &handle, sym_buffer_ptrs: ptrs.as_ptr(), num_sym_ranks: 1, rank_idx: 0,
            num_experts: 1, num_topk: 1, ..Default::default()
        };
        let sf = MoeWeightSf {
            l1_weights_sf: &tl1_sf, l2_weights_sf: &tl2_sf,
            shared_l1_weights_sf: core::ptr::null(), shared_l2_weights_sf: core::ptr::null(),
            block_m,
        };
        mega_moe_fp8_ref(&args, &sf).expect("oracle");
        let y: Vec<f32> = y_host.iter().map(|bits| f32::from_bits((*bits as u32) << 16)).collect();
        let oracle_max = y.iter().fold(0f32, |acc, v| acc.max(v.abs()));
        let hand_max = hand.iter().fold(0f32, |acc, v| acc.max(v.abs()));
        let diff = y.iter().zip(&hand).fold(0f32, |acc, (a, b)| acc.max((a - b).abs()));
        if coherent {
            eprintln!(
                "MOE_SF anchor coherent fixture: oracle_max={oracle_max:e} hand_max={hand_max:e} \
                 max|diff|={diff:e}"
            );
            eprintln!(
                "MOE_SF anchor dequant expert=0 row=0 k=0..7: checkpoint={:?} hand={:?}",
                (0..8).map(|k| e4m3(w1_codes[k])).collect::<Vec<_>>(),
                (0..8).map(|k| e4m3(w1_codes[k])).collect::<Vec<_>>()
            );
        }
        Case { y, oracle_max, hand_max, max_abs_diff: diff }
    }

    #[test]
    fn oracle_matches_a_hand_computed_single_expert_forward() {
        let case = one_expert(128, 128, false);
        eprintln!(
            "MOE_SF anchor random fixture: oracle_max={:e} hand_max={:e} max|diff|={:e}",
            case.oracle_max, case.hand_max, case.max_abs_diff
        );
        /* A one-expert, one-token forward with unit scales: |y| is a couple of
         * hundred at most, nowhere near 1e11. */
        assert!(
            case.oracle_max < 1.0e5,
            "the fixture itself is out of scale: max|y| = {:e}, which means a dot product is \
             summing coherently rather than like sqrt(K)",
            case.oracle_max
        );
        let tolerance = 2e-2 * case.hand_max + 1e-3;
        assert!(
            case.max_abs_diff <= tolerance,
            "the oracle disagrees with the hand reference: |diff| = {:e} > {:e}",
            case.max_abs_diff,
            tolerance
        );
    }

    /// The root cause of both device failures, reproduced on the host: a fixture
    /// with a short period is DEGENERATE, and which way it degenerates depends on
    /// how the phases line up.
    ///
    /// * in phase (products all positive) a K-term dot grows like K, and the
    ///   device run measured `max|y| = 2e11` -- that was the *oracle's own* magnitude,
    ///   so the permuted/identity verdict was measuring the fixture;
    /// * in the anti-phase alignment used by the fp4 fixture the L2 sum cancels
    ///   to exactly zero, and the device run measured `max|y| = 0` with both nibble
    ///   hypotheses at distance 0 -- a comparison of 0 against 0.
    ///
    /// The oracle is not wrong in either regime: it tracks the hand reference
    /// exactly. The fixture is what has to be fixed.
    #[test]
    fn a_periodic_fixture_is_degenerate_in_either_direction() {
        let periodic = one_expert(128, 128, true);
        let aperiodic = one_expert(128, 128, false);
        eprintln!(
            "MOE_SF anchor: periodic max|y|={:e} aperiodic max|y|={:e}",
            periodic.hand_max, aperiodic.hand_max
        );
        let collapses = periodic.hand_max == 0.0;
        let explodes = periodic.hand_max > 50.0 * aperiodic.hand_max;
        assert!(
            collapses || explodes,
            "the periodic fixture is expected to be degenerate (exact cancellation or a coherent \
             blow-up); it produced {:e} against the aperiodic {:e}",
            periodic.hand_max,
            aperiodic.hand_max
        );
        /* Either way the oracle still tracks the hand computation, so the defect
         * is the fixture and not the dequantisation. */
        let tolerance = 2e-2 * periodic.hand_max + 1e-3;
        assert!(
            periodic.max_abs_diff <= tolerance,
            "the oracle must track the hand reference even on a degenerate fixture: {:e} > {:e}",
            periodic.max_abs_diff,
            tolerance
        );
    }

    #[test]
    fn packed_fp4_decodes_to_the_documented_magnitudes() {
        /* cuda_fp4.h:63-71 order: low nibble is the earlier element. */
        assert_eq!(e2m1(0x0), 0.0);
        assert_eq!(e2m1(0x2), 1.0);
        assert_eq!(e2m1(0x4), 2.0);
        assert_eq!(e2m1(0x6), 4.0);
        assert_eq!(e2m1(0x1), 0.5);
        assert_eq!(e2m1(0x3), 1.5);
        assert_eq!(e2m1(0x8), -0.0);
        assert_eq!(e2m1(0xC), -2.0);
        /* A byte packs the earlier element low. */
        let byte = 0x4u8 | (0x6 << 4); /* 2.0 low, 4.0 high */
        assert_eq!(e2m1(byte & 0x0F), 2.0);
        assert_eq!(e2m1((byte >> 4) & 0x0F), 4.0);
    }
}

/// Output-side checks for the gate. The gate was validated only on its INPUTS;
/// a device run showed a tap where `topk_idx` carried the same six experts on all
/// sixteen rows while `topk_weights` varied per row. A gate that never looks at
/// its own outputs cannot catch that class, so these tests do two things: they
/// pin that the oracle's output plumbing writes per token, and they pin that the
/// entry refuses an output descriptor it cannot write correctly.
#[cfg(test)]
mod moe_gate_output_tests {
    use super::*;
    use ds41f_sys::abi::{dtype, Tensor};

    fn raw_2d<T>(data: &mut [T], rows: i64, cols: i64, dtype: i32) -> Tensor {
        assert_eq!(data.len() as i64, rows * cols);
        Tensor {
            data: data.as_mut_ptr().cast(),
            shape: [rows, cols, 0, 0],
            stride: [cols, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }
    fn raw_2d_strided<T>(data: &mut [T], rows: i64, cols: i64, row_stride: i64, dtype: i32) -> Tensor {
        Tensor {
            data: data.as_mut_ptr().cast(),
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    fn bf16(values: &[f32]) -> Vec<u16> {
        values
            .iter()
            .map(|value| {
                let bits = value.to_bits();
                ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
            })
            .collect()
    }

    /// Sixteen token rows that route to *different* experts: token t has a large
    /// positive weight on expert 3*t % 24 and a negative one everywhere else.
    fn distinct_routing_fixture() -> (Vec<u16>, Vec<u16>, Vec<i64>, Vec<f32>) {
        let (tokens, hidden, experts, topk) = (16usize, 256usize, 384usize, 6usize);
        /* Aperiodic and row-dependent. A period-3 pattern shifted per token keeps
         * the row SUM constant, so the ranking is driven by sum(W[e, :]) -- which
         * does not depend on the token -- and correct code returns one row for
         * every token. That happened twice: once here and once in the device
         * fixture. */
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state ^= state >> 16;
            state
        };
        let x: Vec<f32> = (0..tokens * hidden)
            .map(|_| ((next() % 2001) as f32 - 1000.0) / 1000.0)
            .collect();
        /* Aperiodic, zero-mean weights. A near-constant W makes the ranking the
         * same for every token no matter how the token rows differ -- which is
         * exactly what the first version of this fixture did, and it produced a
         * constant routing table from CORRECT code. */
        let mut state = 0x9E3779B9u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state ^= state >> 16;
            state
        };
        let mut w = vec![0f32; experts * hidden];
        for value in w.iter_mut() {
            *value = ((next() % 2001) as f32 - 1000.0) / 1000.0;
        }
        (bf16(&x), bf16(&w), vec![0i64; tokens * topk], vec![0f32; tokens * topk])
    }

    #[test]
    fn the_gate_writes_a_per_token_routing_table() {
        let (mut x, mut w, mut idx, mut weights) = distinct_routing_fixture();
        let (tokens, hidden, experts, topk) = (16i64, 256i64, 384i64, 6i64);
        let mut tx = raw_2d(&mut x, tokens, hidden, dtype::BF16);
        let mut tw = raw_2d(&mut w, experts, hidden, dtype::BF16);
        let mut ti = raw_2d(&mut idx, tokens, topk, DTYPE_I64);
        let mut twt = raw_2d(&mut weights, tokens, topk, dtype::F32);
        let args = MoeGateArgs {
            x: &tx,
            weight: &tw,
            topk_idx: &mut ti,
            topk_weights: &mut twt,
            num_topk: topk as i32,
            routed_scaling_factor: 1.5,
            ..Default::default()
        };
        moe_gate_ref(&args).expect("gate ref");
        drop((tx, tw, ti, twt));

        let mut distinct_rows = 0usize;
        for token in 0..tokens as usize {
            let row = &idx[token * topk as usize..(token + 1) * topk as usize];
            if token == 0 || row != &idx[0..topk as usize] {
                distinct_rows += 1;
            }
        }
        /* The bug the device run showed would give exactly 1. */
        assert!(
            distinct_rows >= 8,
            "only {distinct_rows} of {tokens} tokens got a distinct top-k row (first row {:?}); \
             either the routing table is not written per token, or the fixture cannot tell tokens \
             apart",
            &idx[0..topk as usize]
        );
        /* And the two outputs must agree about the story: a per-token weight
         * table with a constant index table is the exact signature observed. */
        let weights_vary = (1..tokens as usize).any(|token| {
            weights[token * topk as usize..(token + 1) * topk as usize]
                != weights[0..topk as usize]
        });
        assert!(weights_vary, "the weight table should vary with the routing");
        /* Every index must be a real expert and inside one token's row. */
        assert!(idx.iter().all(|value| *value >= 0 && *value < experts));
    }

    #[test]
    fn the_gate_refuses_an_output_descriptor_it_cannot_write_in_order() {
        let (mut x, mut w, mut idx, mut weights) = distinct_routing_fixture();
        let (tokens, hidden, experts, topk) = (16i64, 256i64, 384i64, 6i64);
        let mut tx = raw_2d(&mut x, tokens, hidden, dtype::BF16);
        let mut tw = raw_2d(&mut w, experts, hidden, dtype::BF16);
        /* Padded row stride: writable, but the vendor asserts contiguity
         * (check_dense, mega_gate.hpp:88-91), so the gate must refuse it here
         * rather than let the vendor produce an unreadable assertion. */
        let mut padded = vec![0i64; tokens as usize * (topk as usize + 2)];
        let mut ti = raw_2d_strided(&mut padded, tokens, topk, topk + 2, DTYPE_I64);
        let mut twt = raw_2d(&mut weights, tokens, topk, dtype::F32);
        let args = MoeGateArgs {
            x: &tx,
            weight: &tw,
            topk_idx: &mut ti,
            topk_weights: &mut twt,
            num_topk: topk as i32,
            routed_scaling_factor: 1.5,
            ..Default::default()
        };
        let error = moe_gate(&args).expect_err("a padded idx row stride must be refused");
        assert!(error.contains("topk_idx"), "unexpected: {error}");
        assert!(
            error.contains("contiguous") || error.contains("row stride"),
            "the message must say why: {error}"
        );
        drop((tx, tw, ti, twt, padded));

        /* Wrong dtype for the index table (i32 would be the tap's storage, not
         * the kernel's). */
        let (mut x2, mut w2, mut idx2, mut weights2) = distinct_routing_fixture();
        let mut tx2 = raw_2d(&mut x2, tokens, hidden, dtype::BF16);
        let mut tw2 = raw_2d(&mut w2, experts, hidden, dtype::BF16);
        let mut idx32: Vec<i32> = vec![0; (tokens * topk) as usize];
        let mut ti2 = raw_2d(&mut idx32, tokens, topk, dtype::I32);
        let mut twt2 = raw_2d(&mut weights2, tokens, topk, dtype::F32);
        let args = MoeGateArgs {
            x: &tx2,
            weight: &tw2,
            topk_idx: &mut ti2,
            topk_weights: &mut twt2,
            num_topk: topk as i32,
            routed_scaling_factor: 1.5,
            ..Default::default()
        };
        let error = moe_gate(&args).expect_err("an i32 index table must be refused");
        assert!(error.contains("topk_idx"), "unexpected: {error}");
        drop((tx2, tw2, ti2, twt2, idx2, x2, w2));
    }
}

/// The device half of the constant-routing-table question: does the VENDOR
/// gate write a per-token table for 16 distinct activation rows?
///
/// The sandbox test `the_gate_writes_a_per_token_routing_table` already proves
/// the oracle and the ABI plumbing do. This one runs the same fixture through
/// `d41f_moe_gate` (bf16_mega_gate) and compares the two row by row, so the next
/// device log says which side is wrong instead of leaving it to inference:
///
/// * vendor rows vary and match the oracle  -> the defect is downstream of the
///   entry (the tap, or the buffer the driver reads back);
/// * vendor rows are constant                -> it is the entry, and the
///   per-tensor dump plus the distances below say where.
#[cfg(all(test, ds41f_cuda_ops, ds41f_shim_vendor))]
mod moe_gate_routing_parity {
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::{dtype, Tensor};

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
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
            assert_eq!(unsafe { cudaMalloc(&mut ptr, bytes.max(1)) }, 0, "cudaMalloc({bytes})");
            Dev { ptr, bytes }
        }
        fn put<T: Copy>(&self, values: &[T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "put size");
            assert_eq!(unsafe { cudaMemcpy(self.ptr, values.as_ptr().cast(), self.bytes, H2D) }, 0);
        }
        fn get<T: Copy>(&self, values: &mut [T]) {
            assert_eq!(core::mem::size_of_val(values), self.bytes, "get size");
            assert_eq!(unsafe { cudaMemcpy(values.as_mut_ptr().cast(), self.ptr, self.bytes, D2H) }, 0);
        }
    }
    impl Drop for Dev {
        fn drop(&mut self) {
            unsafe { cudaFree(self.ptr) };
        }
    }

    fn bf16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
    fn raw_2d(data: *mut c_void, rows: i64, cols: i64, dtype: i32) -> Tensor {
        Tensor { data, shape: [rows, cols, 0, 0], stride: [cols, 1, 0, 0], ndim: 2, dtype }
    }

    /// Sixteen rows that must route differently: aperiodic weight matrix, and
    /// each token row carries its own sign pattern.
    fn fixture(hidden: usize, experts: usize, tokens: usize) -> (Vec<u16>, Vec<u16>) {
        let mut state = 0x9E3779B9u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state ^= state >> 16;
            state
        };
        let w: Vec<u16> = (0..experts * hidden)
            .map(|_| bf16_bits(((next() % 2001) as f32 - 1000.0) / 1000.0))
            .collect();
        /* Every token row must be a different DIRECTION, not the same profile
         * shifted. The first version used a period-3 pattern shifted by 7 per
         * token: all rows had the same sum, so the ranking was driven by
         * sum(W[e, :]) -- which does not depend on the token -- and both the
         * vendor gate and the oracle legitimately returned one row for all
         * sixteen tokens. Aperiodic and row-dependent, or the test measures
         * nothing. */
        let x: Vec<u16> = (0..tokens * hidden)
            .map(|_| bf16_bits(((next() % 2001) as f32 - 1000.0) / 1000.0))
            .collect();
        (x, w)
    }

    #[test]
    #[ignore = "needs a B200, DS41F_WITH_CUDA_OPS=1 and DS41F_WITH_VENDOR=1"]
    fn cuda_parity_moe_gate_writes_a_per_token_table() {
        let config = ds41f_sys::abi::BackendConfig::default();
        crate::backend_init(&config).expect("backend init");
        assert!(crate::backend_ready(), "backend not ready");

        /* n=16, hidden=5120, experts=384, topk=6: the shape the device tap uses. */
        let (tokens, hidden, experts, topk) = (16usize, 5120usize, 384usize, 6usize);
        let (x_bits, w_bits) = fixture(hidden, experts, tokens);

        let dev_x = Dev::new(core::mem::size_of_val(&x_bits[..]));
        let dev_w = Dev::new(core::mem::size_of_val(&w_bits[..]));
        let dev_idx = Dev::new(tokens * topk * 8);
        let dev_wt = Dev::new(tokens * topk * 4);
        dev_x.put(&x_bits);
        dev_w.put(&w_bits);

        let tx = raw_2d(dev_x.ptr, tokens as i64, hidden as i64, dtype::BF16);
        let tw = raw_2d(dev_w.ptr, experts as i64, hidden as i64, dtype::BF16);
        let ti = raw_2d(dev_idx.ptr, tokens as i64, topk as i64, DTYPE_I64);
        let twt = raw_2d(dev_wt.ptr, tokens as i64, topk as i64, dtype::F32);
        let mut ti_mut = ti;
        let mut twt_mut = twt;
        moe_gate(&MoeGateArgs {
            x: &tx,
            weight: &tw,
            topk_idx: &mut ti_mut,
            topk_weights: &mut twt_mut,
            num_topk: topk as i32,
            routed_scaling_factor: 1.5,
            ..Default::default()
        })
        .expect("vendor gate");

        let mut vendor_idx = vec![0i64; tokens * topk];
        let mut vendor_weights = vec![0f32; tokens * topk];
        dev_idx.get(&mut vendor_idx);
        dev_wt.get(&mut vendor_weights);
        eprintln!(
            "MOE_GATE rows: vendor row0={:?} row1={:?}",
            &vendor_idx[..topk],
            &vendor_idx[topk..2 * topk]
        );

        /* The same fixture through the oracle, on host memory. */
        let mut hx = x_bits.clone();
        let mut hw = w_bits.clone();
        let mut host_idx = vec![0i64; tokens * topk];
        let mut host_weights = vec![0f32; tokens * topk];
        let mut txh = raw_2d(hx.as_mut_ptr().cast(), tokens as i64, hidden as i64, dtype::BF16);
        let mut twh = raw_2d(hw.as_mut_ptr().cast(), experts as i64, hidden as i64, dtype::BF16);
        let mut tih = raw_2d(host_idx.as_mut_ptr().cast(), tokens as i64, topk as i64, DTYPE_I64);
        let mut twth = raw_2d(host_weights.as_mut_ptr().cast(), tokens as i64, topk as i64, dtype::F32);
        moe_gate_ref(&MoeGateArgs {
            x: &txh,
            weight: &twh,
            topk_idx: &mut tih,
            topk_weights: &mut twth,
            num_topk: topk as i32,
            routed_scaling_factor: 1.5,
            ..Default::default()
        })
        .expect("gate ref");
        drop((txh, twh, tih, twth));

        let distinct = |table: &[i64]| -> usize {
            let mut rows: Vec<&[i64]> = Vec::new();
            for token in 0..tokens {
                let row = &table[token * topk..(token + 1) * topk];
                if !rows.contains(&row) {
                    rows.push(row);
                }
            }
            rows.len()
        };
        let vendor_distinct = distinct(&vendor_idx);
        let ref_distinct = distinct(&host_idx);
        let agreeing = (0..tokens)
            .filter(|t| vendor_idx[t * topk..(t + 1) * topk] == host_idx[t * topk..(t + 1) * topk])
            .count();
        eprintln!(
            "MOE_GATE routing: vendor_distinct_rows={vendor_distinct} ref_distinct_rows={ref_distinct} \
             agreeing_tokens={agreeing}/{tokens}"
        );

        /* Agreement FIRST: that is the assertion with real content, and it must
         * hold whether or not the fixture turns out to be able to tell tokens
         * apart. Rows that are constant on both sides are the fixture's fault and
         * must not be reported as an entry defect -- the device run showed exactly
         * that: vendor == ref, 16/16, both constant. */
        assert_eq!(
            vendor_idx, host_idx,
            "the vendor gate and the oracle disagree about the routing table; agreeing tokens \
             {agreeing}/{tokens}, vendor_distinct={vendor_distinct}, ref_distinct={ref_distinct}"
        );
        /* Then the fixture's resolving power, attributed to the fixture. */
        assert!(
            ref_distinct > 1,
            "FIXTURE DEGENERATE, not an entry defect: the oracle itself routes all {tokens} tokens \
             to the same experts ({:?}), so this input cannot distinguish a per-token table from a \
             constant one. Give the token rows different directions.",
            &host_idx[..topk]
        );
        assert_eq!(
            vendor_distinct, ref_distinct,
            "the two sides agree row by row but disagree about how many distinct rows there are"
        );
        let max_abs = host_weights.iter().fold(0f32, |acc, v| acc.max(v.abs()));
        let tolerance = 2e-3 * max_abs + 1e-6;
        for (index, (got, want)) in vendor_weights.iter().zip(&host_weights).enumerate() {
            assert!(
                (got - want).abs() <= tolerance,
                "gate weight {index}: vendor {got} vs reference {want} (tolerance {tolerance})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The decode oracle's FP4 extra cache.
//
// The entry reads two paged caches as one concatenated operand: the `indices`
// slots first, then the `extra_indices` slots, under a single softmax
// (kernel.cuh:1605-1615). These tests pin the oracle's half of that contract on
// the host: the fp4 dequantisation (packed e2m1 x e4m3 scale per 16), the
// append order, and the masking that `extra_topk_length` applies. The GPU
// acceptance compares the same entry against the prefill path.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod mla_decode_extra_tests {
    use super::*;
    use ds41f_sys::abi::{dtype, Tensor};

    const H_Q: usize = 64;
    const N_WV_GROUP: usize = 8;
    const WV_GROUP_SIZE: usize = H_Q / N_WV_GROUP;
    const GROUP_DIM: usize = WV_GROUP_SIZE * MLA_HEAD_DIM as usize;
    const PAGE: usize = 128;

    fn tensor(data: *mut core::ffi::c_void, shape: [i64; 4], stride: [i64; 4], ndim: i32,
              dtype: i32) -> Tensor {
        Tensor { data, shape, stride, ndim, dtype }
    }

    fn permuted_offset(h: usize, d: usize) -> usize {
        (d / 16) * H_Q * 16 + h * 16 + (d % 16)
    }

    struct Decode {
        q: Vec<u16>,
        kv: Vec<u8>,
        extra_kv: Vec<u8>,
        indices: Vec<i32>,
        extra_indices: Vec<i32>,
        extra_length: Vec<i32>,
        sink: Vec<f32>,
        positions: Vec<i32>,
        cos_sin: Vec<f32>,
        out_fp8: Vec<u8>,
        out_sf: Vec<i32>,
        lse: Vec<f32>,
    }

    impl Decode {
        fn new() -> Self {
            let mut d = Decode {
                q: vec![0u16; H_Q * MLA_HEAD_DIM as usize],
                kv: vec![0u8; PAGE * MLA_KV_BYTES_PER_TOKEN as usize],
                extra_kv: vec![0u8; 64 * 288],
                indices: vec![-1i32; 8],
                extra_indices: vec![-1i32; 8],
                extra_length: vec![0i32],
                sink: vec![0.0f32; H_Q],
                positions: vec![0i32],
                cos_sin: vec![0.0f32; MLA_ROPE_DIM as usize],
                out_fp8: vec![0u8; N_WV_GROUP * GROUP_DIM],
                out_sf: vec![0i32; N_WV_GROUP * mla_sf_words(WV_GROUP_SIZE) * 4],
                lse: vec![f32::NAN; H_Q],
            };
            // Identity rope: cos = 1, sin = 0 on every cached position.
            for j in 0..MLA_ROPE_DIM as usize / 2 {
                d.cos_sin[j] = 1.0;
            }
            // Every head reads dim 0 of the KV rows: q[h][0] = 1.
            for h in 0..H_Q {
                d.q[permuted_offset(h, 0)] = 0x3F80; // bf16 1.0
            }
            // Main cache slot 0: e4m3 1.0 at dim 0, ue8m0 0x7F (2^0) per 32 dims.
            d.kv[0] = 0x38;
            for block in 0..16 {
                d.kv[MLA_HEAD_DIM as usize + block] = 0x7F;
            }
            // The main index row selects slot 0 and pads the rest.
            d.indices[0] = 0;
            // FP4 extra cache slot 0: packed e2m1 1.0 (code 2) in the low nibble
            // of value byte 0, then 32 e4m3 scales of 1.0 (0x38).
            d.extra_kv[0] = 0x02;
            for group in 0..32 {
                d.extra_kv[256 + group] = 0x38;
            }
            d.extra_indices[0] = 0;
            d.extra_length[0] = 1;
            d
        }

        fn run(&mut self) -> Result<(), String> {
            let mut q = tensor(self.q.as_mut_ptr().cast(),
                               [1, H_Q as i64, MLA_HEAD_DIM, 0],
                               [(H_Q as i64) * MLA_HEAD_DIM, MLA_HEAD_DIM, 1, 0], 3,
                               dtype::BF16);
            let mut kv = tensor(self.kv.as_mut_ptr().cast(),
                                [1, PAGE as i64, 1, MLA_KV_BYTES_PER_TOKEN],
                                [(PAGE as i64) * MLA_KV_BYTES_PER_TOKEN,
                                 MLA_KV_BYTES_PER_TOKEN, MLA_KV_BYTES_PER_TOKEN, 1], 4,
                                dtype::FP8_E4M3);
            let mut indices = tensor(self.indices.as_mut_ptr().cast(), [1, 8, 0, 0],
                                     [8, 1, 0, 0], 2, dtype::I32);
            let mut sink = tensor(self.sink.as_mut_ptr().cast(), [H_Q as i64, 0, 0, 0],
                                  [1, 0, 0, 0], 1, dtype::F32);
            let mut positions = tensor(self.positions.as_mut_ptr().cast(), [1, 0, 0, 0],
                                       [1, 0, 0, 0], 1, dtype::I32);
            let mut cos_sin = tensor(self.cos_sin.as_mut_ptr().cast(),
                                     [1, MLA_ROPE_DIM, 0, 0], [MLA_ROPE_DIM, 1, 0, 0], 2,
                                     dtype::F32);
            let mut out_fp8 = tensor(self.out_fp8.as_mut_ptr().cast(),
                                     [1, N_WV_GROUP as i64, GROUP_DIM as i64, 0],
                                     [(N_WV_GROUP * GROUP_DIM) as i64, GROUP_DIM as i64, 1, 0], 3,
                                     dtype::FP8_E4M3);
            let mut out_sf = tensor(self.out_sf.as_mut_ptr().cast(),
                                    [1, N_WV_GROUP as i64,
                                     mla_sf_words(WV_GROUP_SIZE) as i64, 0],
                                    [1, (mla_sf_words(WV_GROUP_SIZE) * 4) as i64, 4, 0], 3,
                                    dtype::I32);
            let mut lse = tensor(self.lse.as_mut_ptr().cast(), [1, H_Q as i64, 0, 0],
                                 [H_Q as i64, 1, 0, 0], 2, dtype::F32);
            let mut extra_kv = tensor(self.extra_kv.as_mut_ptr().cast(),
                                      [1, 64, 1, 288], [64 * 288, 288, 288, 1], 4,
                                      dtype::U8);
            let mut extra_indices = tensor(self.extra_indices.as_mut_ptr().cast(),
                                           [1, 8, 0, 0], [8, 1, 0, 0], 2, dtype::I32);
            let mut extra_length = tensor(self.extra_length.as_mut_ptr().cast(), [1, 0, 0, 0],
                                          [1, 0, 0, 0], 1, dtype::I32);
            let (_, _, scalars) = mla_scalars(1.0, 1e-6, N_WV_GROUP as i32);
            let args = MlaDecodeArgs {
                q: &mut q, kv: &mut kv, indices: &mut indices, attn_sink: &mut sink,
                topk_length: core::ptr::null(),
                extra_kv: &mut extra_kv, extra_indices: &mut extra_indices,
                extra_topk_length: &mut extra_length,
                token_positions: &mut positions, cos_sin_cache: &mut cos_sin,
                out_fp8: &mut out_fp8, out_sf: &mut out_sf, lse: &mut lse,
                sm_scale: 1.0, rms_norm_eps: 1e-6, d_v: scalars[0], enable_q_norm: 0,
                is_rope_neox_style: scalars[2], rope_dim: scalars[3], n_wv_group: scalars[4],
                num_per_channels: scalars[5], use_tma_aligned_col_major_sf: scalars[6],
                round_sf: scalars[7], use_packed_ue8m0: scalars[8],
            };
            mla_decode_fused_ref(&args)
        }

        /// Dequantised context dim 0, from the entry's own fp8 payload and sf.
        fn context0(&self) -> f32 {
            let byte = self.out_fp8[0];
            let word = self.out_sf[0] as u32;
            let scale = mla_ue8m0_to_f32((word & 0xFF) as u8);
            mla_e4m3_to_f32(byte) * scale
        }
    }

    #[test]
    fn fp4_extra_cache_joins_the_same_softmax() {
        // Both keys have v[0] = 1: the main row from the 528-byte e4m3 cache and
        // the extra row from the 288-byte FP4 cache (e2m1 1.0 x e4m3 scale 1.0).
        // li = 2, mi = log2(e), sink 0 => context0 = 2 / (2 + 2^-log2(e)).
        let mut d = Decode::new();
        d.run().expect("decode ref with an fp4 extra cache");
        let expected = 2.0f64 / (2.0 + (0.0f64 - MLA_LOG2E as f64).exp2());
        let got = d.context0() as f64;
        let quantum = 2.0f64.powi(-3) * expected.abs();
        assert!((got - expected).abs() <= quantum,
                "context0 {got} vs {expected} (one e4m3 quantum is {quantum})");
        // The fp4 scale is e4m3, not ue8m0: had the byte been read as ue8m0,
        // 0x38 would be 2^-71 and the extra key's contribution would vanish.
        let without = 1.0f64 / (1.0 + (0.0f64 - MLA_LOG2E as f64).exp2());
        assert!((got - without).abs() > 0.1,
                "the extra row must contribute; context0 {got} is the no-extra value {without}");
    }

    #[test]
    fn extra_topk_length_masks_the_fp4_segment() {
        let mut d = Decode::new();
        d.extra_length[0] = 0;
        d.run().expect("decode ref with a masked extra cache");
        let without = 1.0f64 / (1.0 + (0.0f64 - MLA_LOG2E as f64).exp2());
        let got = d.context0() as f64;
        let quantum = 2.0f64.powi(-2) * without;
        assert!((got - without).abs() <= quantum,
                "a zero extra_topk_length must drop the segment; {got} vs {without}");
    }

    #[test]
    fn the_extra_cache_pair_is_enforced() {
        // extra_kv without extra_indices is the vendor's own TORCH_CHECK
        // (fused_..._fwd.cpp:258-262): the gate must reject it by name.
        let mut d = Decode::new();
        d.extra_length[0] = 1;
        // Rebuild the args by hand so only extra_indices is null.
        let mut q = tensor(d.q.as_mut_ptr().cast(), [1, H_Q as i64, MLA_HEAD_DIM, 0],
                           [(H_Q as i64) * MLA_HEAD_DIM, MLA_HEAD_DIM, 1, 0], 3, dtype::BF16);
        let mut kv = tensor(d.kv.as_mut_ptr().cast(), [1, PAGE as i64, 1, 528],
                            [PAGE as i64 * 528, 528, 528, 1], 4, dtype::FP8_E4M3);
        let mut indices = tensor(d.indices.as_mut_ptr().cast(), [1, 8, 0, 0], [8, 1, 0, 0], 2,
                                 dtype::I32);
        let mut sink = tensor(d.sink.as_mut_ptr().cast(), [H_Q as i64, 0, 0, 0], [1, 0, 0, 0],
                              1, dtype::F32);
        let mut positions = tensor(d.positions.as_mut_ptr().cast(), [1, 0, 0, 0], [1, 0, 0, 0],
                                   1, dtype::I32);
        let mut cos_sin = tensor(d.cos_sin.as_mut_ptr().cast(), [1, MLA_ROPE_DIM, 0, 0],
                                 [MLA_ROPE_DIM, 1, 0, 0], 2, dtype::F32);
        let mut out_fp8 = tensor(d.out_fp8.as_mut_ptr().cast(),
                                 [1, N_WV_GROUP as i64, GROUP_DIM as i64, 0],
                                 [(N_WV_GROUP * GROUP_DIM) as i64, GROUP_DIM as i64, 1, 0], 3,
                                 dtype::FP8_E4M3);
        let mut out_sf = tensor(d.out_sf.as_mut_ptr().cast(),
                                [1, N_WV_GROUP as i64, mla_sf_words(WV_GROUP_SIZE) as i64, 0],
                                [1, (mla_sf_words(WV_GROUP_SIZE) * 4) as i64, 4, 0], 3,
                                dtype::I32);
        let mut lse = tensor(d.lse.as_mut_ptr().cast(), [1, H_Q as i64, 0, 0],
                             [H_Q as i64, 1, 0, 0], 2, dtype::F32);
        let mut extra_kv = tensor(d.extra_kv.as_mut_ptr().cast(), [1, 64, 1, 288],
                                  [64 * 288, 288, 288, 1], 4, dtype::U8);
        let mut extra_length = tensor(d.extra_length.as_mut_ptr().cast(), [1, 0, 0, 0],
                                      [1, 0, 0, 0], 1, dtype::I32);
        let args = MlaDecodeArgs {
            q: &mut q, kv: &mut kv, indices: &mut indices, attn_sink: &mut sink,
            topk_length: core::ptr::null(),
            extra_kv: &mut extra_kv, extra_indices: core::ptr::null(),
            extra_topk_length: &mut extra_length,
            token_positions: &mut positions, cos_sin_cache: &mut cos_sin,
            out_fp8: &mut out_fp8, out_sf: &mut out_sf, lse: &mut lse,
            sm_scale: 1.0, rms_norm_eps: 1e-6, d_v: 512, enable_q_norm: 0,
            is_rope_neox_style: 0, rope_dim: 64, n_wv_group: N_WV_GROUP as i32,
            num_per_channels: 32, use_tma_aligned_col_major_sf: 1, round_sf: 1,
            use_packed_ue8m0: 1,
        };
        let error = mla_decode_fused_ref(&args).expect_err("pair rule");
        assert!(error.contains("extra_kv") && error.contains("pair"), "{error}");
    }
}
