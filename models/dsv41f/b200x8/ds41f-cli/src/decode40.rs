//! The forty-layer decode step: one token, one rank, no sampler.
//!
//! What this is
//! ------------
//! A forward that reads a cache the prompt forward filled and computes **one**
//! token. It is the join of the pieces below it: the SWA record store, the
//! compressed FP4 page, the decode compressor's persistent ring, the indexer's
//! selection and the fused decode attention. The prompt forward
//! ([`crate::model40::walk_model`]) is run first on the same ids; this module
//! captures the rows it wrote and then walks forty layers for the last id.
//!
//! The comparison is the acceptance: the decode token's row at each layer, and
//! the logits, against the same row of the prompt forward. Both rows come from
//! one process and one checkpoint view, so the input cannot differ. A nonzero
//! difference is reported in bytes, never hidden behind a tolerance; the
//! per-layer table says where it starts and how it grows.
//!
//! The cache split
//! ---------------
//! * **stored** (`layer < n_prefill_layer`): the SWA record ring is part of the
//!   persisted state image. The decode step reads positions `0..C-1` from it and
//!   writes position `C`.
//! * **dropped** (`layer >= n_prefill_layer`): the ring is **not persisted**;
//!   upstream recomputes it with a re-prefill after an eviction. Inside this
//!   process the prompt forward that wrote it has just finished, so the ring is
//!   still resident and the one-token step reads it exactly like a stored one.
//!   The boundary is durability, not availability -- reading a masked window
//!   here instead is what made layer 20 disagree with the prompt. The boundary is
//!   derived from `compress_ratios` (the first ratio-1 layer), never written.
//! * **compressed**: a KV source publishes one page per segment (sources 2, 8,
//!   14 at ratio 2, source 20 at ratio 1). The page prefix the prompt wrote is
//!   kept byte for byte; the decode step appends the row its token completes.
//!   Consumers read the nearest source's page through the indexer's top-k.
//!
//! Engram
//! ------
//! The hook's hash is an n-gram over the tokens *before* the current one, so a
//! one-token step must be given the sequence's ids to reproduce the prompt
//! row's window. [`decode_engram_hash`] uses exactly the rows the prompt used
//! for its last position; `the_decode_ngram_window_is_the_prefill_row` pins it.
//!
//! The greedy sequence
//! -------------------
//! [`run_generate`] turns the one-token walk into a sequence: the prompt forward
//! over all `n` ids produces the first output token (the argmax of its last
//! logits row), and `G - 1` decode steps at positions `n..n+G-2` produce the
//! rest. The state containers carry across steps without being rebuilt: the SWA
//! ring keeps its slots, the compressor's persistent ring and page append one
//! row per completed window, and the indexer's k grows with the source's rows.
//!
//! Sampling is argmax with the lowest id on a tie. That is *not* the reference's
//! sampler: DeepInfer clamps the temperature to 1e-5, works in a fixed-point CDF
//! and settles ties with one curand sample, so the two are equivalent only while
//! `top1 - top2 > 1e-5 * ln(2^31) ~ 2.15e-4`. Every step reports its margin and
//! is marked ambiguous when it lands inside that window; an ambiguous step is
//! listed, never counted as a disagreement.
//!
//! Timing is part of the contract: each decode step is bracketed by a device
//! synchronisation and wall clock, and `tpot_ms` is the interval from the first
//! decode step to the last divided by the number of intervals, the definition the
//! reference harness uses for its own `tpot_s`.
//!
//! What is not here
//! ----------------
//! A KV pager, a block table beyond one page per source, top-k/top-p sampling,
//! repetition penalties, EP, and nextn. The walk is one sequence on one rank;
//! the eight-token sequence is the state test, not a serving loop.

use std::collections::{BTreeMap, BTreeSet};

#[path = "first_decode_export.rs"]
mod first_decode_export;
#[path = "first_decode_inputs.rs"]
mod first_decode_inputs;
#[path = "first_decode_mhc.rs"]
mod first_decode_mhc;
#[path = "native_mhc_decode.rs"]
mod native_mhc_decode;
use std::path::Path;

use serde_json::{json, Value};

use crate::decolane::{DecodeLane, LaneScope};
use crate::engram_tables as et;
use crate::engram_token_map::TokenMap;
use crate::kvshare::{CandidateBlocks, ShareCache, TopkRows};
use crate::layer0::{
    self, act_sf_shape, bf16_bytes, f32_bytes, find_tap, fp8_block_descriptors, weight_sf_shape,
    Buffer, Fp8BlockSet, Geo, Handoff, Scratch, StepGeometry, SwaCache, SwaGeometry, Weights,
    KV_HEAD_DIM, PACKED_KV_BYTES_PER_TOKEN,
};
use crate::model40::{self, PrefillCapture, TapLayers, TapSink, Topology, INDEX_TOP_K};
use crate::tapio::{self, Tap, Taps};
use ds41f_sys::abi::{dtype, status, Tensor};

extern "C" {
    fn d41f_gemm_nt_bf16(
        a: *const Tensor,
        b: *const Tensor,
        d: *mut Tensor,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_gemm_nt_bf16_dynamic_m(
        a: *const Tensor,
        b: *const Tensor,
        d: *mut Tensor,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_last_error() -> *const core::ffi::c_char;
    fn d41f_r10_gather_index_k_latent(
        latent: *const Tensor, row: *const Tensor, output: *const Tensor,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_r10_paged_index_select_cached(
        q: *const Tensor, q_sf: *const Tensor, weights: *const Tensor,
        pages: *const Tensor, block_table: *const Tensor, query_index: *const Tensor,
        length: *const Tensor, candidates: *const Tensor, page_rows: i32,
        max_context_len: i32, candidate_block_size: i32, output: *const Tensor,
        schedule_owner: *mut *mut core::ffi::c_void, schedule_reused: *mut u8,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_r10_paged_index_select_original_candidates(
        q: *const Tensor, q_sf: *const Tensor, weights: *const Tensor,
        pages: *const Tensor, block_table: *const Tensor, query_index: *const Tensor,
        length: *const Tensor, page_rows: i32, max_context_len: i32, candidate_block_size: i32,
        output: *const Tensor, schedule_owner: *mut *mut core::ffi::c_void, schedule_reused: *mut u8,
        original: *mut OriginalDecodeCandidates, stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_r10_paged_index_schedules_drop(owner: *mut core::ffi::c_void);
    fn d41f_r10_publish_index_k_row(
        pages: *const Tensor, page_rows: i32, metadata: *const Tensor,
        keys: *const Tensor, scales: *const Tensor, key_row: *const Tensor,
        scale_row: *const Tensor, stream: *mut core::ffi::c_void,
    ) -> i32;
}

fn last_error() -> String {
    // SAFETY: the shim owns a thread-local NUL-terminated message.
    let ptr = unsafe { d41f_last_error() };
    if ptr.is_null() {
        return String::new();
    }
    unsafe { core::ffi::CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

fn align_up(value: usize, step: usize) -> usize {
    if step == 0 {
        return value;
    }
    value.div_ceil(step) * step
}

thread_local! {
    /// One run-lifetime scalar buffer per name (see [`step_scalar_value`]).
    static STEP_SCALARS: std::cell::RefCell<std::collections::BTreeMap<&'static str, *mut layer0::Buffer>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

/// A per-thread, run-lifetime i32 buffer for a per-step scalar.
///
/// The decode position and the indexer's q position are four bytes uploaded every
/// step. Built with `Buffer::from_bytes` their destination is a fresh allocation
/// each step, so a graph's bound page (one per upload destination, recorded by the
/// warm-up step) would not cover the captured step's buffer and the capture would
/// allocate a page inside the graph, which `cudaHostAlloc` refuses. One buffer per
/// name keeps the destination stable; only the contents change per step.
#[track_caller]
fn step_scalar(name: &'static str, bytes: &[u8]) -> Result<&'static layer0::Buffer, String> {
    // The block is created inside an `or_insert_with` closure, and a caller
    // location does not cross a closure. Capture it first so the one allocation
    // is filed under the step that asked for the scalar, not under this helper.
    let at = core::panic::Location::caller();
    let ptr = STEP_SCALARS.with(|map| {
        let mut map = map.borrow_mut();
        *map.entry(name).or_insert_with(|| {
            Box::into_raw(Box::new(layer0::Buffer::zeros_at(&[bytes.len() / 4], dtype::I32, at)))
        })
    });
    // SAFETY: the pointer is a leaked Box owned by this thread's map for the
    // process lifetime; the upload is its only mutation and it happens here.
    let buffer = unsafe { &mut *ptr };
    buffer.upload(bytes)?;
    Ok(unsafe { &*ptr })
}

/// The standing buffer [`step_scalar`] writes, without the copy.
///
/// The layer helpers read the step's scalar from here: the value is written once
/// per step by [`stage_step_scalars`], and every layer hands this same buffer to
/// its kernels. The lookup is the map `step_scalar` fills, so the destination is
/// the one the warm-up recorded and the capture bound.
#[track_caller]
fn step_scalar_value(name: &'static str) -> &'static layer0::Buffer {
    let at = core::panic::Location::caller();
    let ptr = STEP_SCALARS.with(|map| {
        let mut map = map.borrow_mut();
        *map.entry(name).or_insert_with(|| {
            Box::into_raw(Box::new(layer0::Buffer::zeros_at(&[1], dtype::I32, at)))
        })
    });
    // SAFETY: the pointer is a leaked Box owned by this thread's map for the
    // process lifetime; only `step_scalar` mutates what it points at.
    unsafe { &*ptr }
}

/// Uploads the step's two position scalars, once each, before the layer loop.
///
/// The decode position and the indexer's q position are both the step's
/// `caches.position`, not a function of the layer: the forty attention layers read
/// the first buffer and the indexer layers read the second. The upload therefore
/// belongs to the step. Doing it here keeps the destinations
/// ([`step_scalar_value`]) and the bytes unchanged while leaving the capture one
/// H2D node per buffer instead of one per layer.
fn stage_step_scalars(position: usize) -> Result<(), String> {
    let bytes = i32_bytes(&[position as i32]);
    let _ = step_scalar("decode_position", &bytes)?;
    let _ = step_scalar("decode_q_pos", &bytes)?;
    Ok(())
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// greedy sampling and the ambiguity window
// ---------------------------------------------------------------------------

/// DeepInfer has no argmax. Its greedy path clamps the temperature to 1e-5,
/// builds the CDF in fixed point (`floor(p * 2^31)`), and settles the winner
/// with one curand sample. A second candidate's fixed-point mass is zero while
/// `exp(-(top1 - top2) / 1e-5) >= 2^-31`, i.e. while the gap exceeds
/// `1e-5 * ln(2^31) ~ 2.15e-4`. Inside that window the reference may pick the
/// second token; a comparison must list the step as ambiguous instead of
/// counting a disagreement. This bound is the one the round-two plan states.
pub const AMBIGUITY_WINDOW: f64 = 2.15e-4;

/// The clamped temperature the bound is derived from, kept beside it.
pub const TEMPERATURE_CLAMP: f64 = 1e-5;

/// The top-1 and top-2 values of one logits row, with the sampling verdict.
#[derive(Debug, Clone, Copy)]
pub struct Top2 {
    /// The winning column. Ties go to the lowest index (`>` rather than `>=`).
    pub top1: usize,
    pub top2: Option<usize>,
    pub top1_value: f32,
    pub top2_value: Option<f32>,
    /// Non-finite values in the row; any is a reason to distrust the argmax.
    pub nonfinite: usize,
}

impl Top2 {
    /// `top1 - top2`, or `None` when the row has a single column.
    pub fn margin(&self) -> Option<f64> {
        self.top2_value
            .map(|second| self.top1_value as f64 - second as f64)
    }

    /// True when the reference's fixed-point sampler could pick another column:
    /// a gap at or inside the window, or a row the argmax cannot rank.
    pub fn ambiguous(&self) -> bool {
        if self.nonfinite > 0 {
            return true;
        }
        match self.margin() {
            Some(margin) => margin <= AMBIGUITY_WINDOW,
            None => true,
        }
    }

    /// The same answer, rebuilt from the five scalars `d41f_top2_row` wrote.
    ///
    /// This is an identity, not a second rule: the entry implements exactly the
    /// two strictly-greater ascending scans above (`csrc/d41f_abi_top2.h`), so a
    /// disagreement with a row is the row-less arm's failure and the tests compare
    /// the two on the same bytes. `top2_index` is `-1` when the row has no second
    /// candidate, which is the host's `None`.
    fn from_row_top2(row: &ds41f_shim::top2::Top2Row) -> Result<Top2, String> {
        if row.top1_index < 0 {
            return Err(format!(
                "greedy: the entry reported top1_index {} for a row it accepted",
                row.top1_index
            ));
        }
        if row.nonfinite < 0 {
            return Err(format!(
                "greedy: the entry reported a negative non-finite count ({})",
                row.nonfinite
            ));
        }
        let second = row.top2();
        Ok(Top2 {
            top1: row.top1_index as usize,
            top2: second.map(|index| index as usize),
            top1_value: row.top1_value,
            top2_value: second.map(|_| row.top2_value),
            nonfinite: row.nonfinite as usize,
        })
    }
}

/// The independent greedy decision: the highest logit, lowest index on a tie.
///
/// The comparison is strict `>`, so equal logits keep the first index. That is
/// the port's sampling rule (`D7`), not the reference's fixed-point sampler; a
/// step whose margin is at or inside [`AMBIGUITY_WINDOW`] is marked ambiguous.
fn top2_row(bytes: &[u8]) -> Result<Top2, String> {
    if bytes.len() % 4 != 0 || bytes.is_empty() {
        return Err(format!(
            "greedy: a logits row of {} bytes is not a non-empty f32 vector",
            bytes.len()
        ));
    }
    let values = f32_values(bytes);
    let mut top1 = 0usize;
    let mut top1_value = f32::NEG_INFINITY;
    let mut nonfinite = 0usize;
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
    Ok(Top2 {
        top1,
        top2,
        top1_value,
        top2_value: top2.map(|_| top2_value),
        nonfinite,
    })
}

// ---------------------------------------------------------------------------
// Where the row's top-2 is computed
// ---------------------------------------------------------------------------

/// The delivered switch: compute the logits row's top-2 where the row is.
///
/// Default **on**. `=0` is the control: the host body [`top2_row`] plus the full
/// row read-back, which is the pre-item path and stays exercised by the same
/// binary, so one device run can pair the two arms on the same step level.
pub const ENV_DEVICE_TOP2: &str = "DS41F_DEVICE_TOP2";

/// The evidence switch: read the logits row back even when the delivered arm
/// would not.
///
/// The acceptance compares eight logits digests, and a digest is a function of the
/// row's bytes. The delivered arm does not read the row, so it cannot produce one;
/// this switch is how the same binary produces the digests for the evidence arm
/// (`=1`), and the manifest names which arm ran rather than reporting an empty
/// digest as a pass. The replay arm (`--replay`) and `DS41F_STEP_HASH_INLINE=1`
/// imply it, because their products are the bytes themselves.
pub const ENV_LOGITS_ROW: &str = "DS41F_LOGITS_ROW";

/// Default on: only an explicit `0`/`off`/`false` selects the host control.
fn device_top2_from_value(value: Option<&str>) -> bool {
    !matches!(value, Some("0") | Some("off") | Some("false"))
}

/// Default off: only an explicit `1`/`on`/`true` asks for the row.
fn logits_row_from_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("on") | Some("true"))
}

fn device_top2_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        device_top2_from_value(std::env::var(ENV_DEVICE_TOP2).ok().as_deref())
    })
}

fn logits_row_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| logits_row_from_value(std::env::var(ENV_LOGITS_ROW).ok().as_deref()))
}

/// One bias-free bf16 GEMM `[rows, k] x [o, k]^T -> [rows, o]`, the entry the
/// compressor and indexer projections all use.
///
/// The weight is a descriptor, not bytes: a resident parameter is passed as the
/// shared handle the set owns, and the A/B control path uploads its bytes into a
/// buffer before calling here. That keeps the step's shape identical on both paths
/// while letting the resident one skip the copy entirely.
fn gemm_nt_bf16(
    a: &Buffer,
    b: &Buffer,
    rows: usize,
    k: usize,
    o: usize,
    // The decode run's buffer-cache role: the output is a run-lifetime
    // block, not a fresh allocation per step. `what` stays the diagnostic name.
    role: &'static str,
    // The row count the run can reach, so the block is allocated once at that
    // size and the address does not move when the shape grows.
    capacity_rows: usize,
    what: &str,
) -> Result<Buffer, String> {
    if a.bytes_len() != rows * k * 2 {
        return Err(format!("{what}: a is {} bytes, expected {}", a.bytes_len(), rows * k * 2));
    }
    gemm_nt_bf16_desc(&a.tensor, b, rows, k, o, role, capacity_rows, what)
}

/// The same call on an **existing** descriptor.
///
/// The activation a step already holds is not always rank 2: `attn_normed` is
/// stored `[1, 1, hidden]` because the norm entry writes three axes, and the
/// GEMM's gate refuses anything but a rank-2 operand. Handing it the buffer
/// meant reading it back and re-uploading a rank-2 copy; [`Buffer::view`] is the
/// same bytes with the descriptor the gate wants, so the copy has no product.
fn gemm_nt_bf16_desc(
    a: &Tensor,
    b: &Buffer,
    rows: usize,
    k: usize,
    o: usize,
    role: &'static str,
    capacity_rows: usize,
    what: &str,
) -> Result<Buffer, String> {
    gemm_nt_bf16_desc_m(a, b, rows, k, o, role, capacity_rows, what, false)
}

/// `DS41F_OSS_PREFILL_GEMM_DYNAMIC_M=1` (default 0, read once): the packed prefill's BF16 GEMMs
/// whose M is the round's packed row count (compressor wkv, indexer wk, indexer weights_proj) run
/// DeepGEMM's `"nk"` kernel, M left to run time, as the DeepInfer profile does. The default
/// profile compiles M into the kernel (`"mn"`), so every new row count is a JIT compile; the
/// official closed loop repeats a few hundred counts the warm-up has seen, but a serving load with
/// other prompt lengths (or the event-driven refill rounds, 718 counts outside the prepared list)
/// compiles inside the measurement window. Same arithmetic per row; only the compiled shape differs.
pub(super) fn r11_prefill_gemm_dynamic_m() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DS41F_OSS_PREFILL_GEMM_DYNAMIC_M").as_deref() {
        Err(_) | Ok("0") => false,
        Ok("1") => true,
        Ok(other) => panic!("DS41F_OSS_PREFILL_GEMM_DYNAMIC_M must be 0 or 1, not {other:?}"),
    })
}

/// [`gemm_nt_bf16`] with the compiled-M choice explicit (`dynamic_m`: the `"nk"` kernel).
#[allow(clippy::too_many_arguments)]
fn gemm_nt_bf16_m(
    a: &Buffer,
    b: &Buffer,
    rows: usize,
    k: usize,
    o: usize,
    role: &'static str,
    capacity_rows: usize,
    what: &str,
    dynamic_m: bool,
) -> Result<Buffer, String> {
    if a.bytes_len() != rows * k * 2 {
        return Err(format!("{what}: a is {} bytes, expected {}", a.bytes_len(), rows * k * 2));
    }
    gemm_nt_bf16_desc_m(&a.tensor, b, rows, k, o, role, capacity_rows, what, dynamic_m)
}

/// [`gemm_nt_bf16_desc`] with the compiled-M choice explicit (`dynamic_m`: the `"nk"` kernel).
#[allow(clippy::too_many_arguments)]
fn gemm_nt_bf16_desc_m(
    a: &Tensor,
    b: &Buffer,
    rows: usize,
    k: usize,
    o: usize,
    role: &'static str,
    capacity_rows: usize,
    what: &str,
    dynamic_m: bool,
) -> Result<Buffer, String> {
    if a.ndim != 2 || a.shape[0] != rows as i64 || a.shape[1] != k as i64 {
        return Err(format!(
            "{what}: a is rank {} {:?}, expected [{rows}, {k}]",
            a.ndim,
            &a.shape[..a.ndim as usize]
        ));
    }
    if b.dtype != dtype::BF16 || b.bytes_len() != o * k * 2 {
        return Err(format!(
            "{what}: weight is dtype {} / {} bytes, expected bf16 [{o}, {k}] = {} bytes",
            b.dtype,
            b.bytes_len(),
            o * k * 2
        ));
    }
    // The GEMM writes every element of `[rows, o]`: `d41f_gemm_nt_bf16` is a
    // dense NT product with no masked rows, and its output is the whole
    // descriptor. So the block needs no zeroing on reuse (`Fate::Overwritten`):
    // the only bytes a later step can read are the ones this call just wrote.
    let out = crate::decbuf::buffer_capacity(
        role,
        &[capacity_rows.max(rows), o],
        &[rows, o],
        dtype::BF16,
        crate::decbuf::Fate::Overwritten,
    );
    let a_t = *a;
    let b_t = b.tensor;
    let mut d_t = out.tensor;
    // SAFETY: every descriptor refers to a live buffer for the call.
    let code = unsafe {
        if dynamic_m {
            d41f_gemm_nt_bf16_dynamic_m(&a_t, &b_t, &mut d_t,
                ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16_dynamic_m"))
        } else {
            d41f_gemm_nt_bf16(&a_t, &b_t, &mut d_t, ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16"))
        }
    };
    if code != status::OK {
        let entry = if dynamic_m { "d41f_gemm_nt_bf16_dynamic_m" } else { "d41f_gemm_nt_bf16" };
        return Err(format!("{what}: {entry}: {code}: {}", last_error()));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// the persistent state one decode step reads
// ---------------------------------------------------------------------------

/// One KV source's page and compression state for the token that is about to
/// be decoded.
/// The native index context bound (the frozen 16384 unless a longer
/// `DS41F_OSS_MAX_MODEL_LEN` is admitted).
fn native_index_max_context() -> usize {
    crate::layer0::model_context_limit()
}

fn native_index_block_table(rows: &[&[i32]], physical_pages: usize, width: usize) -> Result<Buffer, String> {
    if rows.is_empty() || width == 0 || width > model40::native_index_table_width() {
        return Err("Native index block table requires an admitted page-table width".into());
    }
    let mut table = vec![-1; rows.len() * width];
    for (padded, row) in table.chunks_exact_mut(width).zip(rows) {
        if row.is_empty() || row.len() > width
            || row.iter().any(|&page| page < 0 || page as usize >= physical_pages)
        {
            return Err("Native index block table references pages outside the pool".into());
        }
        padded[..row.len()].copy_from_slice(row);
    }
    Ok(Buffer::from_bytes(&[rows.len(), width], dtype::I32, i32_bytes(&table)))
}

/// Decode metadata shared by every attention layer in the step.
pub(crate) struct NativeSwaDecodeIndex {
    offset_lengths: Buffer,
    indices: Buffer,
}

impl NativeSwaDecodeIndex {
    fn new(batch: usize, geo: &SwaGeometry) -> Result<Self, String> {
        if !crate::cudamem::device_mode() || !(1..=192).contains(&batch)
            || geo.window != 128 || geo.ring != decode_scheduler::r11_swa_ring()
        {
            return Err("Native decode SWA index requires device buffers, width 128 and ring 129/134".into());
        }
        Ok(Self {
            offset_lengths: Buffer::zeros(&[batch, 2], dtype::I32),
            indices: Buffer::zeros(&[batch, geo.window], dtype::I32),
        })
    }

    fn stage(&mut self, rows: &[(usize, usize)], geo: &SwaGeometry) -> Result<(), String> {
        if rows.len() != self.offset_lengths.shape[0] {
            return Err("Decode SWA metadata row count changed".into());
        }
        self.offset_lengths.upload(&i32_bytes(&Self::offset_rows(rows, geo)?))
    }

    fn offset_rows(rows: &[(usize, usize)], geo: &SwaGeometry) -> Result<Vec<i32>, String> {
        let mut offsets = Vec::with_capacity(rows.len() * 2);
        for &(state_id, position) in rows {
            if state_id >= geo.num_state_slots || position >= native_index_max_context() {
                return Err("Decode SWA metadata refers to an invalid state slot or position".into());
            }
            let len = (position + 1).min(geo.window);
            let offset = state_id * geo.ring + (position + 1 - len) % geo.ring;
            offsets.extend([offset as i32, len as i32]);
        }
        Ok(offsets)
    }

    fn expand(&mut self) -> Result<(), String> {
        model40::native_expand_swa_index(&self.offset_lengths, &mut self.indices)
    }

    fn indices(&self) -> Buffer {
        let [batch, width] = self.indices.shape.as_slice() else {
            unreachable!("the native SWA index has two dimensions");
        };
        Buffer::reinterpreted_at(&self.indices, 0, &[*batch, *width], &[*width as i64, 1])
    }
}

/// Owns the original Torch schedule tensors for one ratio of one forward.
#[derive(Default)]
struct NativePagedIndexSchedules {
    owner: *mut core::ffi::c_void,
    counts: [usize; 4],
    candidate_counts: [usize; 3],
}

#[repr(C)]
struct OriginalDecodeCandidates {
    block_folder: *const core::ffi::c_char,
    lens_folder: *const core::ffi::c_char,
    restore_folder: *const core::ffi::c_char,
    conversion_lengths: *mut Tensor,
    source: u8,
    compact_generated: u8,
}

fn original_decode_candidates_requested() -> bool {
    std::env::var("DS41F_R10_ORIGINAL_DECODE_CANDIDATES").as_deref() == Ok("1")
}

impl Drop for NativePagedIndexSchedules {
    fn drop(&mut self) {
        if !self.owner.is_null() {
            // SAFETY: this is the unique owner returned by the paged index shim.
            unsafe { d41f_r10_paged_index_schedules_drop(self.owner) };
        }
    }
}

pub(crate) struct NativePagedIndex {
    pub block_table: Buffer,
    pub query_index: Buffer,
    pub candidates: Option<Buffer>,
    candidate_block_size: usize,
    page_rows: usize,
    max_context_len: usize,
    pub(crate) convert_slots: bool,
    /// The context geometry the table width, `max_context_len` and the tier-pinned kernels
    /// (candidate blocks, slot conversion) follow.
    geometry: crate::layer0::Geometry,
}

impl NativePagedIndex {
    pub(crate) fn new(
        rows: &[&[i32]], physical_pages: usize, ratio: usize, candidate_block_size: usize,
        candidate_count: Option<usize>, convert_slots: bool, geometry: crate::layer0::Geometry,
    ) -> Result<Self, String> {
        let batch = rows.len();
        if !(1..=192).contains(&batch) {
            return Err("Native paged index requires 1 to 192 requests".into());
        }
        let page_rows = model40::native_index_k_page_rows(ratio)?;
        if !matches!(candidate_block_size, 8 | 16)
            || candidate_count.is_some_and(|count| count == 0 || count > 4096 || count % 8 != 0)
        {
            return Err("Native paged index candidate geometry is unsupported".into());
        }
        let width = if convert_slots {
            geometry.table_width()
        } else {
            rows.iter().map(|row| row.len()).max().unwrap_or_default()
        };
        let block_table = native_index_block_table(rows, physical_pages, width)?;
        let query_rows = (0..batch as i32).collect::<Vec<_>>();
        let query_index = Buffer::from_bytes(&[batch], dtype::I32, i32_bytes(&query_rows));
        let candidates = candidate_count.map(|count| {
            Buffer::from_bytes(&[batch, count], dtype::I32, vec![0xff; batch * count * 4])
        });
        Ok(Self {
            block_table, query_index, candidates, candidate_block_size,
            page_rows, max_context_len: geometry.limit() / ratio, convert_slots, geometry,
        })
    }

    /// The batch decode's shared-table form (`decode_batch_metadata`): the table and query rows
    /// are views the caller owns, sized for `geometry`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_views(
        block_table: Buffer, query_index: Buffer, candidates: Option<Buffer>, candidate_block_size: usize,
        page_rows: usize, convert_slots: bool, geometry: crate::layer0::Geometry, ratio: usize,
    ) -> Self {
        Self {
            block_table, query_index, candidates, candidate_block_size, page_rows,
            max_context_len: geometry.limit() / ratio, convert_slots, geometry,
        }
    }

    pub(crate) fn geometry(&self) -> crate::layer0::Geometry {
        self.geometry
    }

    /// The admitted DeepSelect fast path retains every visible candidate block.
    fn stage_candidates(&mut self, lengths: &[usize]) -> Result<(), String> {
        let Some(candidates) = &mut self.candidates else { return Ok(()); };
        let count = candidates.shape[1];
        if lengths.len() != candidates.shape[0] {
            return Err("Native paged index candidate row count changed".into());
        }
        candidates.upload(&i32_bytes(&Self::candidate_rows(lengths, count, self.candidate_block_size)?))
    }

    fn candidate_rows(lengths: &[usize], count: usize, candidate_block_size: usize) -> Result<Vec<i32>, String> {
        let mut blocks = vec![-1_i32; lengths.len() * count];
        for (row, &length) in blocks.chunks_exact_mut(count).zip(lengths) {
            let live = length.div_ceil(candidate_block_size);
            let prefix = row.get_mut(..live).ok_or("Visible blocks exceed the native candidate table")?;
            for (index, slot) in prefix.iter_mut().enumerate() {
                *slot = index as i32;
            }
        }
        Ok(blocks)
    }

    fn select_logical(
        &self, query: (&Buffer, &Buffer, &Buffer), pages: &Buffer, lengths: &Buffer,
        sparse: bool, output: &Buffer, mut schedules: Option<&mut NativePagedIndexSchedules>,
    ) -> Result<(), String> {
        let (q, scales, weights) = query;
        let batch = self.query_index.shape[0];
        if q.shape.first().copied() != Some(batch) || lengths.shape != [batch] {
            return Err("Native paged index metadata and query batch sizes differ".into());
        }
        let candidates = if sparse {
            &self.candidates.as_ref().ok_or("Missing the native sparse candidate table")?.tensor
        } else {
            std::ptr::null()
        };
        let stream = ds41f_shim::stream::entry_or_refuse("d41f_r10_paged_index_select");
        let mut reused = u8::MAX;
        let (schedule_owner, schedule_reused) = match schedules.as_deref_mut() {
            Some(scope) => (&raw mut scope.owner, &raw mut reused),
            None => (std::ptr::null_mut(), std::ptr::null_mut()),
        };
        // SAFETY: the caller keeps query, cache, output and schedule metadata
        // alive on the current stream for all their consumers in this forward.
        let code = unsafe {
            d41f_r10_paged_index_select_cached(
                &q.tensor, &scales.tensor, &weights.tensor, &pages.tensor,
                &self.block_table.tensor, &self.query_index.tensor, &lengths.tensor,
                candidates, self.page_rows as i32, self.max_context_len as i32,
                self.candidate_block_size as i32, &output.tensor, schedule_owner, schedule_reused,
                stream,
            )
        };
        if code != status::OK {
            return Err(format!("Native paged index: {code}: {}", last_error()));
        }
        if let Some(scope) = schedules {
            if scope.owner.is_null() || reused > 1 {
                return Err("Native paged index did not return its schedule owner and reuse status".into());
            }
            scope.counts[2 * usize::from(sparse) + usize::from(reused)] += 1;
        }
        Ok(())
    }

    fn select_original_candidates(
        &self, query: (&Buffer, &Buffer, &Buffer), pages: &Buffer, lengths: &Buffer,
        source: bool, output: &mut Buffer, schedules: &mut NativePagedIndexSchedules,
    ) -> Result<(), String> {
        use std::{ffi::CString, sync::OnceLock};
        let (q, scales, weights) = query;
        let batch = self.query_index.shape[0];
        if q.shape.first().copied() != Some(batch) || lengths.shape != [batch] || !self.convert_slots {
            return Err("Original paged candidate descriptors have inconsistent rows or cache layout".into());
        }
        static RESTORE: OnceLock<Result<CString, String>> = OnceLock::new();
        let (blocks, lens) = model40::NativePrefillCandidates::folders(self.geometry)?;
        let restore = model40::native_index_transform_folder(&RESTORE, "DS41F_R10_NATIVE_DECODE_RESTORE_DIR",
            "24f9175e43f5176326ef9bd73d0a7b6b39e0d722104759cb7ec3c449b1e64e21")?;
        let mut conversion = Tensor::contiguous(std::ptr::null_mut(), &[batch as i64], dtype::I32);
        let mut original = OriginalDecodeCandidates {
            block_folder: blocks.as_ptr(),
            lens_folder: lens.as_ptr(),
            restore_folder: restore.as_ptr(),
            conversion_lengths: &raw mut conversion,
            source: u8::from(source),
            compact_generated: u8::MAX,
        };
        let stream = ds41f_shim::stream::entry("d41f_r10_paged_index_select_original_candidates")?;
        let mut reused = u8::MAX;
        // SAFETY: schedule ownership covers all candidate buffers and all calls
        // use the same model stream. The shim writes the borrowed conversion
        // descriptor only after its producer has been enqueued.
        let code = unsafe {
            d41f_r10_paged_index_select_original_candidates(
                q.ptr(), scales.ptr(), weights.ptr(), pages.ptr(), self.block_table.ptr(),
                self.query_index.ptr(), lengths.ptr(), self.page_rows as i32, self.max_context_len as i32,
                self.candidate_block_size as i32, output.ptr(), &raw mut schedules.owner,
                &raw mut reused, &raw mut original, stream,
            )
        };
        if code != status::OK {
            return Err(format!("Original paged decode candidates: {code}: {}", last_error()));
        }
        if schedules.owner.is_null() || reused > 1 || original.compact_generated > 1
            || conversion.data.is_null() || conversion.ndim != 1 || conversion.dtype != dtype::I32
            || conversion.shape[0] != batch as i64 || conversion.stride[0] != 1
        {
            return Err("Original paged decode candidate output identity is invalid".into());
        }
        schedules.counts[2 * usize::from(!source) + usize::from(reused)] += 1;
        schedules.candidate_counts[0] += usize::from(source);
        schedules.candidate_counts[1] += usize::from(original.compact_generated);
        schedules.candidate_counts[2] += usize::from(!source);
        // SAFETY: this borrows either the live dense lengths or the compact
        // tensor owned by schedules. Neither can be released before conversion.
        let conversion = unsafe { layer0::borrow_native_device_tensor(conversion) };
        self.convert_output(&conversion, output)
    }

    fn convert_output(&self, lengths: &Buffer, output: &mut Buffer) -> Result<(), String> {
        if self.convert_slots {
            model40::native_convert_index_slots(&self.block_table, lengths, output, self.page_rows, self.geometry)?;
        }
        Ok(())
    }
}

/// The request owns the same K and scale pages from prefill through decode.
pub(crate) struct NativeDecodeIndexK {
    pub pages: Buffer,
    pub dense: Option<(Buffer, Buffer)>,
    pub paged: Option<NativePagedIndex>,
    pub metadata: Buffer,
    page_rows: usize,
    capacity: usize,
}

impl NativeDecodeIndexK {
    fn seed(
        pages: Buffer, prefix: &(Buffer, Buffer), rows: usize, capacity: usize,
        ratio: usize, topo: &Topology, paged: bool,
    ) -> Result<Self, String> {
        let (keys, scales) = prefix;
        let page_rows = model40::native_index_k_page_rows(ratio)?;
        let page_shape = [capacity.div_ceil(page_rows), model40::native_index_k_page_stride(page_rows)];
        if rows > capacity || keys.shape != [rows, 64] || scales.shape != [rows]
            || pages.shape != page_shape || pages.dtype != dtype::U8
        {
            return Err("Decode index K seed does not match the prefill row count".into());
        }
        let (dense, paged) = if paged {
            let block = topo.candidate_block_size;
            let count = topo.candidate_topk_blocks;
            if capacity > native_index_max_context() / ratio || !matches!(block, 8 | 16)
                || count == 0 || count % 8 != 0 || count > 4096 || !page_rows.is_multiple_of(block)
                || (ratio == 1 && capacity.div_ceil(block) > count)
            {
                return Err("Native paged index requires an identity candidate prefix within the pinned context".into());
            }
            let blocks = (0..page_shape[0] as i32).collect::<Vec<_>>();
            let convert_slots = std::env::var("DS41F_R10_NATIVE_INDEX_CONVERT").as_deref() == Ok("1");
            (None, Some(NativePagedIndex::new(
                &[&blocks], page_shape[0], ratio, block, (ratio == 1).then_some(count), convert_slots,
                crate::layer0::Geometry::Long,
            )?))
        } else {
            // The last dense row absorbs graph replays with no completed window.
            let mut key_view = Buffer::zeros(&[capacity + 1, 64], dtype::U8);
            let mut scale_view = Buffer::zeros(&[capacity + 1], dtype::I32);
            key_view.copy_from(keys, 0, 0, rows * 64)?;
            scale_view.copy_from(scales, 0, 0, rows * 4)?;
            (Some((key_view, scale_view)), None)
        };
        Ok(Self {
            pages,
            dense,
            paged,
            metadata: Buffer::zeros(&[8], dtype::I32),
            page_rows,
            capacity,
        })
    }

    fn stage(&mut self, position: usize, ratio: usize, rows_before: usize, completed: bool) -> Result<(), String> {
        if completed && rows_before >= self.capacity {
            return Err("Decode index K append exceeded its reserved rows".into());
        }
        if let Some(paged) = &mut self.paged {
            paged.stage_candidates(&[rows_before + usize::from(completed)])?;
            let compressed_position = if completed { position / ratio * ratio } else { 0 };
            return self.metadata.upload_at(0, &(compressed_position as i32).to_le_bytes());
        }
        let physical_slot = if completed { rows_before } else { 0 };
        let dense_slot = if completed { rows_before } else { self.capacity };
        let stride = model40::native_index_k_page_stride(self.page_rows);
        let page = physical_slot / self.page_rows;
        let row = physical_slot % self.page_rows;
        let mut metadata = [0; 32];
        metadata[..4].copy_from_slice(&((position / ratio * ratio) as i32).to_le_bytes());
        metadata[8..16].copy_from_slice(&((page * (stride / 64) + row) as i64).to_le_bytes());
        metadata[16..24].copy_from_slice(&((page * (stride / 4) + row) as i64).to_le_bytes());
        metadata[24..].copy_from_slice(&(dense_slot as i64).to_le_bytes());
        self.metadata.upload(&metadata)
    }

    fn dense_views(&self) -> Option<(Buffer, Buffer)> {
        self.dense.as_ref().map(|(keys, scales)| (
            Buffer::reinterpreted(keys, &[self.capacity, 64], &[64, 1]),
            Buffer::reinterpreted(scales, &[self.capacity], &[1]),
        ))
    }
}

pub struct SourceState {
    pub ratio: usize,
    /// Rows present before the decode token (from the prompt forward).
    pub rows: usize,
    /// The page: the prompt's records copied byte for byte, with room for the
    /// row the decode token may complete.
    pub page: layer0::PackedCache,
    /// Post-norm pre-RoPE rows for every row in `page` (the indexer's k input).
    pub pre_rope: Vec<u8>,
    /// The same rows on the device: the captured step cannot append to the host
    /// vector, so its tail writes here and the indexer's k reads a view of it.
    pub pre_rope_device: layer0::Buffer,
    pub(crate) native_index_k: Option<NativeDecodeIndexK>,
    /// The token position each compressed row stands for.
    pub positions: Vec<i32>,
    /// The persistent ring: the prompt's raw score/latent rows, plus the slot
    /// the decode token's row will be written into.
    pub compress: layer0::CompressState,
    /// The prompt's page for `C + 1` tokens; the row this decode may append can
    /// be compared with it (the entry A/B, when the hidden states agree).
    pub ref_store: Vec<u8>,
    /// The prompt's pre-store rows, for the quantiser's independent bound.
    pub ref_dense: Vec<u8>,
    /// The prompt's pre-store, post-norm, pre-RoPE rows for the whole capture:
    /// the indexer's k input. The row a later step appends is compared with it.
    pub ref_pre_rope: Vec<u8>,
}

/// Everything a decode step inherits from the prompt forward, kept across every
/// step of a sequence.
pub struct DecodeCaches {
    /// The prompt's token count: the number of rows the state was built from.
    pub prompt_tokens: usize,
    /// The position of the next decode step. It advances by one per generated
    /// token; `decode_kv_step`, the attention metadata and the compressor's
    /// `start_len` read this field rather than a second counter.
    pub position: usize,
    pub boundary: usize,
    pub swa_geo: SwaGeometry,
    pub state_id: usize,
    /// The prompt forward's SWA rings, one per layer.
    ///
    /// Layers below the boundary are the **stored** region: their rings are
    /// what a disk state would carry. Layers at or above it are the **dropped**
    /// region: upstream excludes them from the persisted image and recomputes
    /// them by re-prefill after an eviction. This process is still inside the
    /// forward chain that wrote them, so the one-token step can read them; the
    /// distinction the boundary makes is durability, not availability. Skipping
    /// them here is what made layer 20 differ from the prompt by a window.
    pub swa: BTreeMap<usize, SwaCache>,
    pub sources: BTreeMap<usize, SourceState>,
    /// The selection cache: the indexers publish here, the consumers read the
    /// nearest source's rows. Only `topk` is used by the decode step.
    pub shares: ShareCache,
    /// The extra segment's valid count as a device scalar, with the value it
    /// currently holds.
    ///
    /// One buffer for the whole sequence instead of one per layer per step: the
    /// count only changes when the layer's KV source does, and a device scalar
    /// the kernel reads is exactly the form DeepInfer passes as `topk_lens`
    /// (`index_attn.py:_topk_decode`). Re-uploading it per layer would be the
    /// same host work in a smaller unit.
    pub extra_len: Option<(i32, Buffer)>,
    /// True when the candidate chain wrote the extra-length scalar on the device
    /// this step: the attention path then must not upload a host value over it.
    pub extra_len_from_chain: bool,
    /// The candidate chain's count scalar, `i2.chain_selected`: the same `take`
    /// the chain writes into `extra_len` (`d41f_abi_candidate_chain.h:45-50`).
    ///
    /// An aliased consumer runs no chain call, so the only writer of its count is
    /// gone while `extra_len` is one scalar the host also uploads dense counts
    /// into. The chain's own `selected` output still holds that `take`, so the
    /// aliased consumer's layer group reads it from there. `None` on the
    /// delivered path, where every consumer call writes `extra_len` itself.
    pub chain_take: Option<Buffer>,
    /// The index sources whose layer group reads [`Self::chain_take`]: the
    /// candidate consumers the alias fired for. A group is a consumer and the
    /// dense layers up to the next index source, which read that consumer's
    /// selection and therefore its count.
    pub chain_take_sources: BTreeSet<usize>,
    /// The largest cos/sin row count the run can ask for: `prompt_tokens +
    /// lookahead`. The resident table is built at this size on its first use, so
    /// the decode steps do not re-upload a table whose only change is one more
    /// valid row; a step that needs more forces a full rebuild (and the rebuild
    /// is a full table, never an appended prefix).
    pub cos_rows_capacity: usize,
    pub(crate) native_index_rope: Option<Buffer>,
    pub(crate) native_swa_index: Option<NativeSwaDecodeIndex>,
}

/// The switch that keeps the per-step KV-store bit-diff diagnostics inside the
/// timed step.
///
/// The two checks it guards read the SWA ring and the compressor page back to the
/// host on every layer of every step purely to compare them with an independent
/// host derivation. They are the record's proof that the store is right, and they
/// are not needed to produce a token, so the timed step runs them on the first
/// decode step only (which `tpot` excludes by definition) and the replay arm runs
/// them on every step with this switch. A diagnostic that is only affordable when
/// the feature is off is not a measurement of the feature; a diagnostic inside
/// the timed window is not a measurement of the step either.
pub const ENV_STEP_AB: &str = "DS41F_STEP_AB";

fn step_ab_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(std::env::var(ENV_STEP_AB).ok().as_deref(), Some("1") | Some("true"))
    })
}

impl DecodeCaches {
    /// Whether this step runs the KV-store bit-diff diagnostics.
    ///
    /// True on the first decode step (outside the `tpot` window) and on every step
    /// when `DS41F_STEP_AB=1`; the replay arm sets it, so the diagnostic is kept,
    /// not deleted.
    fn step_diagnostics(&self) -> bool {
        step_ab_enabled() || (self.position == self.prompt_tokens && !crate::cudamem::torch_model_capture_active())
    }

    /// Installs (or refreshes) the extra segment's valid count as a device
    /// scalar, re-uploading only when the count changes.
    ///
    /// The count is `min(source rows, INDEX_TOP_K)`: the number of candidates
    /// the indexer can select at this context length. It is derived from the
    /// page's extent on the host, so no readback is involved, and the buffer is
    /// one allocation for the sequence rather than one per layer.
    fn ensure_extra_length(&mut self, valid: i32) -> Result<(), String> {
        match &mut self.extra_len {
            Some((value, buffer)) => {
                if *value != valid {
                    buffer.upload(&i32_bytes(&[valid]))?;
                    *value = valid;
                }
            }
            None => {
                let mut buffer = Buffer::zeros(&[1], dtype::I32);
                buffer.upload(&i32_bytes(&[valid]))?;
                self.extra_len = Some((valid, buffer));
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct SeedProbeOptions {
    swa_tail_check: Option<bool>,
    reuse_completed_pages: bool,
    direct_swa_scales: bool,
    batch_swa_scales: bool,
    bound_tables: bool,
}

/// Builds the decode state from what the prompt forward wrote.
///
/// The page prefix is the prompt's **own** bytes: the persistent page is a
/// larger allocation that starts with them. Nothing is re-quantised here, so a
/// decode read of an old row and a prompt read of the same row cannot differ.
///
/// `prompt_tokens` is the number of rows the state starts with, which is not
/// always `capture.n`: the generation pass captures exactly its prompt, while
/// the replay pass captures the prompt plus the generated ids and builds the
/// same state from the first `prompt_tokens` rows. `lookahead_tokens` sizes the
/// packed page for the rows the following steps may append; the page's block
/// size stays derived from the ratio (64 at ratio 2, 128 at ratio 1).
fn build_caches(
    geo: &Geo,
    topo: &Topology,
    capture: &PrefillCapture,
    mut device_swa_records: BTreeMap<usize, SwaCache>,
    mut native_index_pages: BTreeMap<usize, Buffer>,
    prompt_tokens: usize,
    lookahead_tokens: usize,
    weights: &mut Weights,
    verbose: bool,
    options: &SeedProbeOptions,
) -> Result<(DecodeCaches, Vec<Value>, Vec<Value>, Option<Value>), String> {
    let swa_seed_tail_check = options.swa_tail_check;
    let timing_start = swa_seed_tail_check.map(|_| std::time::Instant::now());
    let total = capture.n;
    if prompt_tokens < 2 {
        return Err(format!(
            "decode: a prompt of {prompt_tokens} ids is not a sequence; pass at least two"
        ));
    }
    if total < prompt_tokens {
        return Err(format!(
            "decode: the capture holds {total} rows but the decode state starts with \
             {prompt_tokens}"
        ));
    }
    let position = prompt_tokens;
    let boundary = geo.n_prefill_layer()?;
    let swa_geo = SwaGeometry::from_env(geo);
    // A prompt longer than the ring is the sliding window's normal case, not an
    // error: the store below writes row p at slot p % ring, so the ring ends
    // with the last `ring` positions -- exactly the window the next step reads
    // (the 512-token arm depends on this). The bound check maps each slot back
    // to its last writer; the ring size itself does not change.
    let state_id = 0usize;
    let cos_rows_capacity = prompt_tokens + lookahead_tokens.max(1);
    let native_paged_index = std::env::var("DS41F_R10_NATIVE_PAGED_INDEX").as_deref() == Ok("1");
    if native_paged_index && !model40::native_decode_index_k_enabled() {
        return Err("Native paged index requires the native decode K page handoff".into());
    }
    let native_index_rope = if model40::native_decode_index_k_enabled() {
        if std::env::var("DS41F_R10_NATIVE_INDEX_K_ALL").as_deref() != Ok("1")
            || capture.prefill_index_keys.len() != topo.kv_sources.len()
            || native_index_pages.len() != topo.kv_sources.len()
            || !crate::cudamem::device_mode()
        {
            return Err("Native decode index K requires the native chunked prefill keys for every source".into());
        }
        Some(model40::with_indexer_rope_bytes(geo, cos_rows_capacity, |bytes| {
            Buffer::from_bytes(&[cos_rows_capacity, geo.rope_dim], dtype::F32, bytes.to_vec())
        })?)
    } else {
        None
    };
    let mut caches = DecodeCaches {
        prompt_tokens,
        position,
        boundary,
        swa_geo: swa_geo.clone(),
        state_id,
        swa: BTreeMap::new(),
        sources: BTreeMap::new(),
        shares: ShareCache::new(topo.kv_sources.clone(), topo.index_sources.clone()),
        extra_len: None,
        extra_len_from_chain: false,
        chain_take: None,
        chain_take_sources: BTreeSet::new(),
        // The prompt forward covers `prompt_tokens` positions and the steps cover
        // the lookahead; a row count larger than this would have to grow the table,
        // which is correct but is not the sized-for-the-run path.
        cos_rows_capacity,
        native_index_rope,
        // The historical real graph retains its original SWA index work, even
        // when the private packed placeholder has the native cubin available.
        native_swa_index: if !historical_c8_real_policy()
            && std::env::var_os("DS41F_R10_NATIVE_SWA_INDEX_DIR").is_some()
        {
            Some(NativeSwaDecodeIndex::new(1, &swa_geo)?)
        } else {
            None
        },
    };
    let mut swa_checks: Vec<Value> = Vec::new();
    let mut compress_checks: Vec<Value> = Vec::new();

    if capture.device_swa_geometry.is_some() && device_swa_records.len() != topo.layers {
        return Err("Prefill did not publish every device SWA seed ring".into());
    }
    // --- the SWA rings, stored and dropped alike ----------------------------
    for layer in 0..topo.layers {
        let region = caches.swa_geo.region(layer, boundary);
        let kv = capture.kv_swa.get(&layer).ok_or_else(|| {
            format!(
                "decode: the prompt captured no t05_kv_swa for layer {layer} ({} region)",
                region.word()
            )
        })?;
        let start = prompt_tokens.saturating_sub(swa_geo.ring);
        let retained_first = capture.swa_seed_first_row.unwrap_or(0);
        if capture.swa_seed_first_row.is_some()
            && (retained_first != start || total != prompt_tokens || swa_seed_tail_check != Some(true)) {
            return Err("SWA capture does not cover the exact retained prompt window".into());
        }
        let row_bytes = geo.head_dim * 4;
        let expected = (total - retained_first) * row_bytes;
        if kv.len() != expected {
            return Err(format!(
                "decode: layer {layer} t05_kv_swa is {} bytes, expected {}",
                kv.len(),
                expected
            ));
        }
        // The ring holds one window: feed the store only the last `ring` rows.
        // Passing every prompt row writes the same slot several times from
        // parallel blocks, so the surviving record is not ordered; a 512 prompt
        // then lands rows of unrelated positions in the ring (the 162,228-step
        // bound the first long-prompt run measured). One write per slot makes
        // the last window exact and keeps the store's cost O(ring).
        let prompt_end = (prompt_tokens - retained_first) * row_bytes;
        let first = &kv[(start - retained_first) * row_bytes..prompt_end];
        let positions: Vec<i32> = (start..prompt_tokens).map(|p| p as i32).collect();
        let slots: Vec<i32> = (start..prompt_tokens)
            .map(|p| (state_id * swa_geo.ring + p % swa_geo.ring) as i32)
            .collect();
        weights.set_layer(layer);
        let norm = weights.get("layers.0.attn.kv_norm.weight")?;
        let device_seed = device_swa_records.remove(&layer);
        if device_seed.as_ref().is_some_and(|cache| cache.geo != swa_geo) {
            return Err(format!("Prefill SWA store changed the geometry for layer {layer}"));
        }
        let seeded_on_device = device_seed.is_some();
        // This handle borrows Weights' existing owner. No resident cache mutation
        // occurs until both the seed store and its independent plain check end.
        let seed_rope = if layer0::seed_rope_native::selected(geo.rope_variant(layer))? {
            Some(weights.kv_norm_resident_mut().cos_sin(
                geo.rope_variant(layer),prompt_tokens,prompt_tokens)?)
        } else { None };
        let (cache, legacy_store_view) = if let Some(cache) = device_seed {
            (cache, None)
        } else {
            let mut cache = SwaCache::new(swa_geo.clone());
            let view = layer0::kv_store_rows(
                geo, layer, &swa_geo, &mut cache, &norm.bytes, first, &positions, &slots,
                seed_rope.as_ref(), options.direct_swa_scales, options.batch_swa_scales,
            )?;
            (cache, Some(view))
        };
        // The store's own bf16 view does not test the quantiser against the
        // input it quantised; the plain (cast_back = 0) row does. Bound the
        // record's independent decode by the e4m3/32 grid it must lie on.
        // Only the final writer of each retained ring slot enters the bound.
        // Keep absolute RoPE positions when building just that logical window.
        let check_start = if swa_seed_tail_check == Some(true) { start } else { 0 };
        let check_kv = &kv[(check_start - retained_first) * row_bytes..prompt_end];
        let full_positions;
        let plain_positions = if check_start == start {
            positions.as_slice()
        } else {
            full_positions = (0..prompt_tokens).map(|p| p as i32).collect::<Vec<_>>();
            full_positions.as_slice()
        };
        let plain = if let Some(table) = seed_rope.as_ref() {
            model40::kv_norm_rope_plain_table(geo, &bf16_bytes(check_kv), table,
                &norm.bytes, plain_positions, KV_HEAD_DIM)?
        } else {
            model40::kv_norm_rope_plain_bytes(
                geo,
                &bf16_bytes(check_kv),
                &geo.rope_cache_rows(layer, prompt_tokens)?,
                &norm.bytes,
                plain_positions,
                KV_HEAD_DIM,
            )?
        };
        let retained_plain = &plain[(start - check_start) * KV_HEAD_DIM * 2..];
        let records = cache.bytes.read()?;
        let store_view = match legacy_store_view {
            Some(view) => view,
            None => {
                let retained = slots.iter().flat_map(|&slot| {
                    let offset = slot as usize * swa_geo.token_bytes;
                    records[offset..offset + swa_geo.token_bytes].iter().copied()
                }).collect::<Vec<_>>();
                e4m3_record_rows(&retained, slots.len(), &swa_geo)?
            }
        };
        let bound = if options.bound_tables {
            swa_record_bound_table(&records, &plain, prompt_tokens, check_start, &swa_geo)?
        } else if prompt_tokens <= swa_geo.ring {
            swa_record_bound(&records, &plain, prompt_tokens, &swa_geo)?
        } else {
            swa_record_bound_ring(&records, &plain, prompt_tokens, check_start, &swa_geo)?
        };
        if verbose {
            println!(
                "DECODE40-SWA-CACHE layer={layer} region={} rows={prompt_tokens} ring={} \
                 slot_stride={} record_bytes={} store_bit_diff={} quantiser_bound={:.3} \
                 provenance=prompt-forward-in-memory",
                region.word(),
                swa_geo.ring,
                swa_geo.block_stride,
                swa_geo.token_bytes,
                bit_diff(&store_view, retained_plain).0,
                bound
            );
        }
        if bound > 2.0 {
            return Err(format!(
                "decode: layer {layer}'s SWA record is {bound:.3} grid steps from the unquantised \
                 row; a correct e4m3/32 store is within one half step. The scale exponent or the \
                 value cast is wrong, and a decode-versus-prompt comparison cannot see it because \
                 both sides would read the same wrong bytes"
            ));
        }
        let mut swa_check = json!({
            "layer": layer,
            "region": region.word(),
            "durable": layer < boundary,
            "provenance": "prompt-forward in-memory; the dropped region is excluded from the persisted image and is recomputed by re-prefill, not re-read after an eviction",
            "rows": prompt_tokens,
            "ring": swa_geo.ring,
            "slot_stride": swa_geo.block_stride,
            "record_bytes": swa_geo.token_bytes,
            "store_bit_diff": bit_diff(&store_view, &plain).0,
            "quantiser_bound_steps": bound,
        });
        if swa_seed_tail_check.is_some() {
            swa_check["plain_first_position"] = json!(check_start);
            swa_check["plain_rows"] = json!(plain_positions.len());
            swa_check["direct_record_sf"] = json!(seeded_on_device || options.direct_swa_scales);
            if options.batch_swa_scales && !seeded_on_device {
                swa_check["batch_record_sf"] = json!(true);
            }
            swa_check["retained_plain_sha256"] = json!(tapio::sha256_hex(retained_plain));
            swa_check["ring_sha256"] = json!(tapio::sha256_hex(&records));
        }
        if seeded_on_device {
            swa_check["device_prefill_seed"] = json!(true);
        }
        swa_checks.push(swa_check);
        caches.swa.insert(layer, cache);
    }

    let compress_start = timing_start.map(|_| std::time::Instant::now());
    // --- the compressed pages and the compressor rings ----------------------
    for &source in &topo.kv_sources {
        let ratio = geo.ratio(source);
        if ratio == 0 {
            continue;
        }
        let captured = capture.sources.get(&source).ok_or_else(|| {
            format!("decode: the prompt captured no compressed rows for source {source}")
        })?;
        let rows_before = prompt_tokens / ratio;
        if captured.store.len() < rows_before * PACKED_KV_BYTES_PER_TOKEN
            || captured.dense.len() < rows_before * KV_HEAD_DIM * 2
            || captured.pre_rope.len() < rows_before * KV_HEAD_DIM * 2
            || captured.positions.len() < rows_before
        {
            return Err(format!(
                "decode: source {source} published {} page bytes, {} dense bytes, {} pre-rope \
                 bytes and {} positions for {rows_before} rows",
                captured.store.len(),
                captured.dense.len(),
                captured.pre_rope.len(),
                captured.positions.len()
            ));
        }
        let page_bytes = &captured.store[..rows_before * PACKED_KV_BYTES_PER_TOKEN];
        // The persistent page has room for every row the following steps may
        // complete. Its block size is still the ratio-derived page (64 at ratio
        // 2, 128 at ratio 1); only the number of blocks can grow.
        let mut page = layer0::PackedCache::for_rows(
            geo,
            ratio,
            rows_before + lookahead_tokens.max(1),
        )?;
        page.bytes.upload_at(0, page_bytes)?;
        // The ring length is chosen once, from the prompt, and every later call
        // keeps it: a ring that grew between calls would move the token slots
        // the open window reads.
        let mut compress = layer0::CompressState::new(geo, source, prompt_tokens + 1)?;
        if options.reuse_completed_pages && (!matches!(ratio, 1 | 2) || prompt_tokens % ratio != 0) {
            return Err(format!("Compressed seed reuse needs complete ratio 1/2 windows, got {prompt_tokens} tokens at ratio {ratio}"));
        }
        // Seed the ring with the prompt's first `prompt_tokens` rows. Its output
        // rows go to a scratch page, not the persistent one: the persistent
        // page already holds the prompt's own bytes, and overwriting them with
        // a re-derivation would erase the very thing this state exists to keep.
        let seed_normed = if capture.seed_and_fingerprint_only {
            None
        } else {
            let normed = capture.attn_normed.get(&source).ok_or_else(|| {
                format!("decode: the prompt captured no attn_normed for source {source}")
            })?;
            if normed.len() != total * geo.hidden * 2 {
                return Err(format!(
                    "decode: source {source} attn_normed is {} bytes, expected {}",
                    normed.len(),
                    total * geo.hidden * 2
                ));
            }
            Some(&normed[..prompt_tokens * geo.hidden * 2])
        };
        weights.set_layer(source);
        let (quantiser_bound, store_diff, dense_diff, pre_diff) = if options.reuse_completed_pages {
            // The fixed ratio 1/2 decode kernels write new rows before reading
            // their current window. A complete prompt leaves no pending row.
            compress.produced = rows_before;
            let bound = if options.bound_tables {
                fp4_page_bound_table(page_bytes, &captured.dense, rows_before)?
            } else {
                fp4_page_bound(page_bytes, &captured.dense, rows_before)?
            };
            (bound, None, None, None)
        } else {
            let seed_normed = seed_normed.ok_or("Compressor rebuild needs the prompt norm rows")?;
            let score = if ratio >= 2 {
                layer0::decoder_compressor_projection(geo, prompt_tokens, weights, "wgate", seed_normed)?
            } else {
                Buffer::zeros(&[prompt_tokens, KV_HEAD_DIM], dtype::F32)
            };
            let latent =
                layer0::decoder_compressor_projection(geo, prompt_tokens, weights, "wkv", seed_normed)?;
            let norm = weights.get("layers.0.attn.compressor.norm.weight")?;
            let mut scratch_page = layer0::PackedCache::for_rows(geo, ratio, rows_before.max(1))?;
            let seed = layer0::decode_compress_rows(
                geo,
                prompt_tokens,
                0,
                &score,
                &latent,
                &norm.bytes,
                &mut scratch_page,
                &mut compress,
                None,
            )?;
            if seed.rows != rows_before {
                return Err(format!(
                    "decode: source {source} seeded {} rows for {prompt_tokens} tokens at ratio \
                     {ratio}, expected {rows_before}",
                    seed.rows
                ));
            }
            // Entry A/B on identical inputs: the decode compressor entry over the
            // prompt's own normed rows must reproduce the prompt entry's page and
            // rows. This is the comparison that a decode-versus-prompt logit check
            // cannot make, because it uses one producer on both sides.
            let seeded_page = scratch_page.bytes.read()?;
            let (store_diff, store_first) = bit_diff(
                &seeded_page[..rows_before * PACKED_KV_BYTES_PER_TOKEN],
                page_bytes,
            );
            let (dense_diff, dense_first) = bit_diff(
                &seed.dense,
                &captured.dense[..rows_before * KV_HEAD_DIM * 2],
            );
            let (pre_diff, pre_first) = bit_diff(
                &seed.pre_rope,
                &captured.pre_rope[..rows_before * KV_HEAD_DIM * 2],
            );
            let quantiser_bound = fp4_page_bound(page_bytes, captured.dense.as_slice(), rows_before)?;
            if verbose {
                println!(
                    "DECODE40-COMPRESS-CACHE source={source} ratio={ratio} rows={rows_before} \
                     page={} block_stride={} record_bytes={} store_bit_diff={store_diff} \
                     store_first_diff={store_first:?} dense_bit_diff={dense_diff} \
                     dense_first_diff={dense_first:?} pre_rope_bit_diff={pre_diff} \
                     pre_rope_first_diff={pre_first:?} quantiser_bound={quantiser_bound:.3}",
                    page.page, page.block_stride, PACKED_KV_BYTES_PER_TOKEN
                );
            }
            (quantiser_bound, Some(store_diff), Some(dense_diff), Some(pre_diff))
        };
        // The A/B is reported, not fatal: a difference means the two entries'
        // rounding differs on the same input, which is exactly the kind of
        // cause the logits comparison is meant to measure. The ring still holds
        // the prompt's rows, so the decode may proceed and the per-layer table
        // will show the consequence. The persistent page is the prompt's bytes
        // either way.
        if quantiser_bound > 2.0 {
            return Err(format!(
                "decode: source {source}'s prompt page is {quantiser_bound:.3} grid steps from \
                 its pre-store rows; a correct e2m1/e4m3 store is within one half step. The page \
                 and the decode read would agree with each other while both were wrong"
            ));
        }
        compress_checks.push(json!({
            "source": source,
            "ratio": ratio,
            "rows": rows_before,
            "page": page.page,
            "block_stride": page.block_stride,
            "record_bytes": PACKED_KV_BYTES_PER_TOKEN,
            "store_bit_diff": store_diff,
            "dense_bit_diff": dense_diff,
            "pre_rope_bit_diff": pre_diff,
            "entry_ab_identical": store_diff.zip(dense_diff).zip(pre_diff)
                .map(|((store, dense), pre)| store == 0 && dense == 0 && pre == 0),
            "reused_completed_pages": options.reuse_completed_pages,
            "quantiser_bound_steps": quantiser_bound,
        }));
        // WP1 of R1: the capacity is the run's row bound, not the prompt's rows
        // plus a 512-row guess. A captured graph binds this block, and a step that
        // outgrew the guess would have to reallocate inside the capture (CUDA
        // error 900, 8A-2). The bound is the same one `cos_rows_capacity` uses, so
        // the two tables a step reads cannot disagree about how far the run goes.
        //
        // One row more than the bound: the compressor tail launches on every
        // step, including the steps that close no window, and such a step writes
        // its pre-RoPE row to the block's spare row (index `pre_rope_rows`) so that
        // no reader's range can reach it. `state.rows` never exceeds the bound, so
        // the spare row is never a produced row.
        let pre_rope_rows = (prompt_tokens + lookahead_tokens.max(1)).max(rows_before + 1);
        compress.set_mask_row(pre_rope_rows)?;
        caches.sources.insert(
            source,
            SourceState {
                ratio,
                rows: rows_before,
                page,
                pre_rope: captured.pre_rope[..rows_before * KV_HEAD_DIM * 2].to_vec(),
                pre_rope_device: {
                    let device =
                        layer0::Buffer::zeros(&[pre_rope_rows + 1, KV_HEAD_DIM], dtype::BF16);
                    crate::copystage::upload(
                        device.tensor.data,
                        &captured.pre_rope[..rows_before * KV_HEAD_DIM * 2],
                    )?;
                    device
                },
                positions: captured.positions[..rows_before].to_vec(),
                native_index_k: if caches.native_index_rope.is_some() {
                    let pages = native_index_pages.remove(&source).ok_or("Missing prefill index K pages")?;
                    let prefix = capture.prefill_index_keys.get(&source).ok_or("Missing prefill index K score view")?;
                    Some(NativeDecodeIndexK::seed(
                        pages, prefix, rows_before, cos_rows_capacity / ratio, ratio, topo, native_paged_index,
                    )?)
                } else {
                    None
                },
                compress,
                ref_store: captured.store.clone(),
                ref_dense: captured.dense.clone(),
                ref_pre_rope: captured.pre_rope.clone(),
            },
        );
    }

    let timing = match (swa_seed_tail_check, timing_start, compress_start) {
        (Some(tail_only), Some(start), Some(split)) => {
            let end = std::time::Instant::now();
            Some(json!({"tail_only": tail_only,
                "swa_ns": first_output_since_begin_ns(start, split)?,
                "compress_ns": first_output_since_begin_ns(split, end)?,
            }))
        }
        _ => None,
    };
    Ok((caches, swa_checks, compress_checks, timing))
}

// ---------------------------------------------------------------------------
// the independent quantiser bounds
// ---------------------------------------------------------------------------

fn bf16_at(bytes: &[u8], index: usize) -> f64 {
    tapio::bf16_to_f32(u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]])) as f64
}

/// Decodes a 528-byte SWA record without the entry's own arithmetic:
/// `e4m3 value x 2^(ue8m0 exponent - 127)`, rounded to bf16. Returns bf16 bytes.
fn e4m3_record_rows(records: &[u8], rows: usize, geo: &SwaGeometry) -> Result<Vec<u8>, String> {
    if records.len() < rows * geo.token_bytes {
        return Err(format!(
            "SWA bound: {} record bytes for {rows} rows of {}",
            records.len(),
            geo.token_bytes
        ));
    }
    let mut out = Vec::with_capacity(rows * KV_HEAD_DIM * 2);
    for row in 0..rows {
        let record = &records[row * geo.token_bytes..(row + 1) * geo.token_bytes];
        for d in 0..KV_HEAD_DIM {
            let scale = 2f32.powi(record[KV_HEAD_DIM + d / 32] as i32 - 127);
            let value = tapio::fx_e4m3(record[d]) * scale;
            out.extend_from_slice(&tapio::f32_to_bf16(value).to_le_bytes());
        }
    }
    Ok(out)
}

/// The largest ratio between a record's independent decode and the unquantised
/// row it quantised, in e4m3/32 half-step units. A correct store is <= 1.
/// The last prompt position that writes `slot` (the ring's overwrite order).
///
/// A prompt longer than the ring is the sliding window's normal case: row `p`
/// goes to slot `p % ring`, so each slot's record is the last writer's row.
fn swa_slot_last_writer(slot: usize, prompt_tokens: usize, ring: usize) -> usize {
    debug_assert!(ring > 0 && slot < ring && prompt_tokens > slot);
    slot + ring * ((prompt_tokens - 1 - slot) / ring)
}

/// The bound for a prompt longer than the ring.
///
/// `swa_record_bound` compares slot `row` with plain row `row`, which is only
/// the chronological order while `prompt_tokens <= ring`. Past the ring, slot
/// `slot` holds the row of its last writer ([`swa_slot_last_writer`]), so the
/// comparison must follow that map; the ring size stays.
fn swa_record_bound_ring(
    records: &[u8],
    plain: &[u8],
    prompt_tokens: usize,
    plain_start: usize,
    geo: &SwaGeometry,
) -> Result<f64, String> {
    let ring = geo.ring;
    if ring == 0 || prompt_tokens <= ring || (plain_start != 0 && plain_start != prompt_tokens - ring) {
        return Err("SWA bound: invalid ring or plain row origin".into());
    }
    let plain_rows = prompt_tokens - plain_start;
    if plain.len() != plain_rows * KV_HEAD_DIM * 2 {
        return Err(format!(
            "SWA bound: plain is {} bytes for {plain_rows} rows",
            plain.len()
        ));
    }
    let decoded = e4m3_record_rows(records, ring, geo)?;
    let mut worst = 0f64;
    for slot in 0..ring {
        let p = swa_slot_last_writer(slot, prompt_tokens, ring);
        let record = &records[slot * geo.token_bytes..(slot + 1) * geo.token_bytes];
        for d in 0..KV_HEAD_DIM {
            let at = slot * KV_HEAD_DIM + d;
            let plain_at = (p - plain_start) * KV_HEAD_DIM + d;
            let x = bf16_at(plain, plain_at);
            let q = bf16_at(&decoded, at);
            let scale = 2f64.powi(record[KV_HEAD_DIM + d / 32] as i32 - 127);
            let tol = (x.abs() * 2f64.powi(-4)).max(scale * 2f64.powi(-10)) * 1.01 + 1e-30;
            worst = worst.max((q - x).abs() / tol);
        }
    }
    Ok(worst)
}

fn swa_record_bound(
    records: &[u8],
    plain: &[u8],
    rows: usize,
    geo: &SwaGeometry,
) -> Result<f64, String> {
    let decoded = e4m3_record_rows(records, rows, geo)?;
    if plain.len() != rows * KV_HEAD_DIM * 2 {
        return Err(format!("SWA bound: plain is {} bytes for {rows} rows", plain.len()));
    }
    let mut worst = 0f64;
    for row in 0..rows {
        let record = &records[row * geo.token_bytes..(row + 1) * geo.token_bytes];
        for d in 0..KV_HEAD_DIM {
            let at = row * KV_HEAD_DIM + d;
            let x = bf16_at(plain, at);
            let q = bf16_at(&decoded, at);
            let scale = 2f64.powi(record[KV_HEAD_DIM + d / 32] as i32 - 127);
            // e4m3 has three mantissa bits: half an ulp is 2^-4 relative for a
            // normal value and 2^-10 of the scale for a subnormal one.
            let tol = (x.abs() * 2f64.powi(-4)).max(scale * 2f64.powi(-10)) * 1.01 + 1e-30;
            worst = worst.max((q - x).abs() / tol);
        }
    }
    Ok(worst)
}

const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decodes one 288-byte `V41_FP4` record with no help from the store.
fn fp4_record_row(record: &[u8]) -> Result<Vec<u8>, String> {
    if record.len() != PACKED_KV_BYTES_PER_TOKEN {
        return Err(format!(
            "FP4 bound: a record is {} bytes, expected {PACKED_KV_BYTES_PER_TOKEN}",
            record.len()
        ));
    }
    let mut out = Vec::with_capacity(KV_HEAD_DIM * 2);
    for d in 0..KV_HEAD_DIM {
        let packed = record[d / 2];
        let code = if d % 2 == 0 { packed & 0x0f } else { (packed >> 4) & 0x0f };
        let magnitude = E2M1_MAGNITUDES[(code & 0x07) as usize];
        let value = if code & 0x08 != 0 { -magnitude } else { magnitude };
        let scale = tapio::fx_e4m3(record[256 + d / 16]);
        out.extend_from_slice(&tapio::f32_to_bf16(value * scale).to_le_bytes());
    }
    Ok(out)
}

/// The largest ratio between the page's independent decode and the pre-store
/// rows, in e2m1 half-step units. A correct page is <= 1.
fn fp4_page_bound(page: &[u8], dense: &[u8], rows: usize) -> Result<f64, String> {
    if dense.len() < rows * KV_HEAD_DIM * 2 {
        return Err(format!(
            "FP4 bound: {} dense bytes for {rows} rows",
            dense.len()
        ));
    }
    let mut worst = 0f64;
    for row in 0..rows {
        let record = &page[row * PACKED_KV_BYTES_PER_TOKEN..(row + 1) * PACKED_KV_BYTES_PER_TOKEN];
        let decoded = fp4_record_row(record)?;
        for d in 0..KV_HEAD_DIM {
            let x = bf16_at(dense, row * KV_HEAD_DIM + d);
            let q = bf16_at(&decoded, d);
            let scale = tapio::fx_e4m3(record[256 + d / 16]) as f64;
            // The coarsest e2m1 cell is 4-6, i.e. 2*scale wide; half of it is
            // one scale. A value stored at half scale lands two scales away.
            let tol = scale * 1.01 + 1e-30;
            worst = worst.max((q - x).abs() / tol);
        }
    }
    Ok(worst)
}

struct SeedBoundTables {
    fp8: [f32; 256],
    ue8_scale: [f32; 256],
    ue8_half_step: [f64; 256],
    fp4_bf16: [[u16; 16]; 256],
    fp4_tolerance: [f64; 256],
}

impl SeedBoundTables {
    fn get() -> &'static Self {
        static TABLES: std::sync::OnceLock<SeedBoundTables> = std::sync::OnceLock::new();
        TABLES.get_or_init(|| {
            let fp8 = std::array::from_fn(|code| tapio::fx_e4m3(code as u8));
            Self {
                fp8,
                ue8_scale: std::array::from_fn(|code| 2f32.powi(code as i32 - 127)),
                ue8_half_step: std::array::from_fn(|code| 2f64.powi(code as i32 - 127) * 2f64.powi(-10)),
                fp4_bf16: std::array::from_fn(|scale| std::array::from_fn(|code| {
                    let magnitude = E2M1_MAGNITUDES[code & 7];
                    let value = if code & 8 == 0 { magnitude } else { -magnitude };
                    tapio::f32_to_bf16(value * fp8[scale])
                })),
                fp4_tolerance: std::array::from_fn(|scale| fp8[scale] as f64 * 1.01 + 1e-30),
            }
        })
    }
}

/// Same independent decode, BF16 rounding and half-step tolerance as the old bounds.
fn swa_record_bound_table(records: &[u8], plain: &[u8], prompt: usize, start: usize,
                          geo: &SwaGeometry) -> Result<f64, String> {
    let rows = prompt.min(geo.ring);
    if rows == 0 || start != prompt - rows || geo.token_bytes != KV_HEAD_DIM + KV_HEAD_DIM / 32
        || records.len() < rows * geo.token_bytes || plain.len() != rows * KV_HEAD_DIM * 2 {
        return Err("SWA seed bound table requires complete retained records and plain rows".into());
    }
    let tables = SeedBoundTables::get();
    let mut worst = 0f64;
    for (slot, record) in records.chunks_exact(geo.token_bytes).take(rows).enumerate() {
        let row = (swa_slot_last_writer(slot, prompt, geo.ring) - start) * KV_HEAD_DIM;
        for (group, values) in record[..KV_HEAD_DIM].chunks_exact(32).enumerate() {
            let exponent = record[KV_HEAD_DIM + group] as usize;
            let scale = tables.ue8_scale[exponent];
            let half_step = tables.ue8_half_step[exponent];
            for (column, code) in values.iter().copied().enumerate() {
                let x = bf16_at(plain, row + group * 32 + column);
                let value = tables.fp8[code as usize] * scale;
                let q = tapio::bf16_to_f32(tapio::f32_to_bf16(value)) as f64;
                let tol = (x.abs() * 2f64.powi(-4)).max(half_step) * 1.01 + 1e-30;
                worst = worst.max((q - x).abs() / tol);
            }
        }
    }
    Ok(worst)
}

fn fp4_page_bound_table(page: &[u8], dense: &[u8], rows: usize) -> Result<f64, String> {
    if page.len() < rows * PACKED_KV_BYTES_PER_TOKEN || dense.len() < rows * KV_HEAD_DIM * 2 {
        return Err("FP4 seed bound table requires complete packed and dense rows".into());
    }
    let tables = SeedBoundTables::get();
    let mut worst = 0f64;
    for (row, record) in page.chunks_exact(PACKED_KV_BYTES_PER_TOKEN).take(rows).enumerate() {
        for (group, packed) in record[..256].chunks_exact(8).enumerate() {
            let scale = record[256 + group] as usize;
            let tolerance = tables.fp4_tolerance[scale];
            let values = &tables.fp4_bf16[scale];
            for (column, byte) in packed.iter().copied().enumerate() {
                let at = row * KV_HEAD_DIM + group * 16 + column * 2;
                let lo = tapio::bf16_to_f32(values[(byte & 15) as usize]) as f64;
                let hi = tapio::bf16_to_f32(values[(byte >> 4) as usize]) as f64;
                worst = worst.max((lo - bf16_at(dense, at)).abs() / tolerance);
                worst = worst.max((hi - bf16_at(dense, at + 1)).abs() / tolerance);
            }
        }
    }
    Ok(worst)
}

#[cfg(test)]
#[test]
fn packed_page_bound_table_reproduces_all_fp4_codes_and_scales() {
    let tables = SeedBoundTables::get();
    let mut record = [0u8; PACKED_KV_BYTES_PER_TOKEN];
    for (index, byte) in record[..8].iter_mut().enumerate() {
        *byte = ((2 * index) | ((2 * index + 1) << 4)) as u8;
    }
    let dense = [0u8; KV_HEAD_DIM * 2];
    for scale in 0..256 {
        record[256] = scale as u8;
        let original = fp4_record_row(&record).unwrap();
        for code in 0..16 {
            let actual = u16::from_le_bytes([original[code * 2], original[code * 2 + 1]]);
            assert_eq!(tables.fp4_bf16[scale][code], actual);
        }
        assert_eq!(fp4_page_bound_table(&record, &dense, 1).unwrap().to_bits(),
                   fp4_page_bound(&record, &dense, 1).unwrap().to_bits());
    }
    assert!(fp4_page_bound_table(&record[..record.len() - 1], &dense, 1).is_err());
}

// ---------------------------------------------------------------------------
// the decode step
// ---------------------------------------------------------------------------

/// One decode token's per-layer result, for the comparison.
pub struct DecodedLayer {
    pub taps: BTreeMap<&'static str, Vec<u8>>,
}

pub struct DecodeOutcome {
    pub layers: Vec<DecodedLayer>,
    pub steps_ok: Vec<String>,
    pub tail_norm: Option<Vec<u8>>,
    /// The logits row as f32 bytes, when this walk read it back.
    pub logits: Option<Vec<u8>>,
    /// The row's top-2 as five scalars, when this walk computed it where the row
    /// is instead (`DS41F_DEVICE_TOP2`). Exactly one of the two is
    /// present for a walk that ran the tail; the trace never has both.
    pub top2: Option<ds41f_shim::top2::Top2Row>,
    pub attention: Vec<Value>,
    pub compressor_steps: Vec<Value>,
}

fn tap_bytes<'a>(taps: &'a Taps, name: &str) -> Option<&'a [u8]> {
    find_tap(taps, name)
}

fn layer_input_tap(bits: &[u8], hidden: usize) -> Tap {
    let values: Vec<f32> = bits
        .chunks_exact(2)
        .map(|c| tapio::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    tapio::f32_tap("t00_residual_in", &[1, hidden], &values)
}

/// s7 on the decode path: the same KV producer, with the store descriptors on
/// the layers whose ring survived the prompt and without them past the
/// boundary.
///
/// The kv projection comes from `s5_q_a_kv_proj`'s device buffer now that the
/// walk hands operands over as buffers (`Handoff::Scratch`). The old signature
/// consumed `t05_kv_swa`, the f32 tap the previous step had widened and written
/// to the host; that download and re-upload were the only reason the decode walk
/// kept the tap handoff.
/// The norm+rope store's per-step metadata: the token position the row is written
/// at, and the ring slot that position maps to.
///
/// The eager store passes them to [`layer0::kv_store_rows_device`], which uploads
/// them through [`layer0::KvNormResident`] when the values change; the replay
/// arm's restage calls this helper and then the same two resident uploads, so both
/// paths deliver the same two rows with the same code.
fn decode_kv_metadata_values(caches: &DecodeCaches) -> (Vec<i32>, Vec<i32>) {
    let ring = caches.swa_geo.ring;
    let slot = (caches.state_id * ring + caches.position % ring) as i32;
    (vec![caches.position as i32], vec![slot])
}

fn decode_kv_step(
    geo: &Geo,
    weights: &mut Weights,
    scratch: &mut Scratch,
    caches: &mut DecodeCaches,
    write_taps: bool,
) -> Result<Taps, String> {
    // The same gate as the prefill walk, armed per decode layer when the
    // operator asks for the zero-sync inventory.
    let _sync_gate = crate::syncgate::enter_if_requested();
    let layer = weights.layer();
    let kv = layer0::scratch_get(scratch, "kv_proj")?;
    if kv.bytes_len() != 1 * geo.head_dim * 2 {
        return Err(format!(
            "decode s7: kv_proj is {} bytes, expected {} bf16",
            kv.bytes_len(),
            geo.head_dim * 2
        ));
    }
    // The store's two per-step metadata rows: the token position and the ring
    // slot it writes. One helper supplies both, so the eager store and the replay
    // arm's restage stage the same values (WP5-d).
    let (positions, slots) = decode_kv_metadata_values(caches);
    let mut out = Taps::new();
    let region = caches.swa_geo.region(layer, caches.boundary);
    // Read once, before the ring is borrowed mutably.
    let diagnostics = caches.step_diagnostics();
    let want_tap = crate::layer0::tap_needed(write_taps, "t06_kv_swa_normed_roped");
    let read_out = diagnostics || want_tap;
    // The weight is the current layer's resident handle: the device weight set
    // holds it (placed once at load) or `KvNormResident` caches one upload per
    // layer for the run. The host bytes are read only on a diagnostic step, where
    // the independent plain-row check needs them.
    let weight_buf = weights.kv_norm_weight()?;
    let weight_bytes =
        if diagnostics { Some(weights.get("layers.0.attn.kv_norm.weight")?.bytes) } else { None };
    let store_view = {
        let ring = caches.swa_geo.ring;
        let cos_rows_capacity = caches.cos_rows_capacity;
        let cache = caches
            .swa
            .get_mut(&layer)
            .ok_or_else(|| format!("decode s7: layer {layer} has no ring"))?;
        let view = layer0::kv_store_rows_device(
            geo,
            layer,
            &caches.swa_geo,
            cache,
            &weight_buf,
            &kv,
            &positions,
            &slots,
            cos_rows_capacity,
            read_out,
            weights.kv_norm_resident_mut(),
        )?;
        if diagnostics {
            let view = view.as_ref().expect("diagnostics asked for the store's view");
            // The independent check the record needs: the unquantised norm+rope
            // row, from the same entry with the cast off, bounded against the
            // record's own decode. This is evidence, so it downloads the 1 KB
            // projection on the steps the diagnostic runs on.
            let weight_bytes =
                weight_bytes.as_ref().expect("diagnostics asked for the host weight bytes");
            let plain = model40::kv_norm_rope_plain_bytes(
                geo,
                // The projection is already bf16; the old tap was f32, so the
                // old call narrowed it first. Narrowing bf16 bytes again would
                // reinterpret them as f32 and halve the row.
                &kv.read()?,
                &geo.rope_cache_rows(layer, caches.position + 1)?,
                weight_bytes,
                &positions,
                KV_HEAD_DIM,
            )?;
            let records = cache.bytes.read()?;
            let token = caches.position % ring;
            let start = token * caches.swa_geo.token_bytes;
            let record = &records[start..start + caches.swa_geo.token_bytes];
            let decoded = e4m3_record_rows(record, 1, &caches.swa_geo)?;
            let bound = {
                let mut worst = 0f64;
                for d in 0..KV_HEAD_DIM {
                    let x = bf16_at(&plain, d);
                    let q = bf16_at(&decoded, d);
                    let scale = 2f64.powi(record[KV_HEAD_DIM + d / 32] as i32 - 127);
                    let tol = (x.abs() * 2f64.powi(-4)).max(scale * 2f64.powi(-10)) * 1.01 + 1e-30;
                    worst = worst.max((q - x).abs() / tol);
                }
                worst
            };
            if bound > 2.0 {
                return Err(format!(
                    "decode s7: layer {layer}'s record is {bound:.3} grid steps from the unquantised \
                     row; a correct e4m3 store is within one half step (scale exponent or cast)"
                ));
            }
            let (store_diff, _) = bit_diff(view, &plain);
            println!(
                "DECODE40-SWA-STORE layer={layer} region={} durable={} position={} slot={} \
                 ring={ring} record_bytes={} store_bit_diff={store_diff} quantiser_bound={bound:.3}",
                region.word(),
                layer < caches.boundary,
                caches.position,
                slots.first().copied().unwrap_or(-1),
                caches.swa_geo.token_bytes
            );
        }
        view
    };
    if let (true, Some(view)) = (want_tap, store_view.as_ref()) {
        out.push(tapio::bf16_as_f32_tap(
            "t06_kv_swa_normed_roped",
            &[1, geo.head_dim],
            view,
        ));
    }
    Ok(out)
}

/// The switch that lets the decode attention read the norm+rope step's resident
/// cos/sin table instead of uploading its own copy per layer.
///
/// Unset, empty or `1` is the resident path (the delivered one); `0` restores the
/// per-call `Buffer::from_bytes` construction as the same-binary A/B control.
/// The table itself belongs to [`layer0::KvNormResident`], which is why the
/// delivered path also requires `DS41F_KV_NORM_RESIDENT` (default on): turning
/// that switch off returns every cos/sin handle, including this one, to the
/// per-call path.
pub const ENV_S11_ROPE_RESIDENT: &str = "DS41F_S11_ROPE_RESIDENT";

/// The switch's own parse, exposed so the default is testable without mutating
/// the process environment.
pub fn s11_rope_resident_from_value(value: Option<&str>) -> bool {
    match value {
        None | Some("") | Some("1") | Some("on") | Some("true") => true,
        Some("0") | Some("off") | Some("false") => false,
        Some(other) => panic!("{ENV_S11_ROPE_RESIDENT} must be 0 or 1, got {other:?}"),
    }
}

pub(crate) fn s11_rope_resident_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| s11_rope_resident_from_value(std::env::var(ENV_S11_ROPE_RESIDENT).ok().as_deref()))
}

/// The per-step inputs the decode attention reads.
///
/// Every field is staged by one helper ([\`stage_attention_inputs\`]) so the eager
/// walk and the replay arm's restage run the same buffer construction and the same
/// uploads. The window index row is this helper's upload; the position scalar is
/// written once per step by [\`stage_step_scalars\`], before the layer loop, and
/// the cos/sin table is a run-lifetime resident prefix (no copy per step).
struct AttentionInputs {
    /// The attention sink vector, shared with the resident weight set.
    sink: Buffer,
    /// The norm+rope table prefix covering this step's rows.
    cos_sin: Buffer,
    /// How many rotary positions that prefix covers.
    cos_rows: usize,
    /// The step's position, as the entry's one-element i32 operand.
    positions: &'static layer0::Buffer,
    /// The window index row: one absolute slot per visible ring position.
    indices: Buffer,
}

/// Stages the decode attention's per-step operands.
///
/// The window row. Every layer has a ring in this process -- the stored layers'
/// is durable, the dropped layers' is the prompt forward's runtime state -- so
/// every layer names the same causal window. Masking it past the boundary was the
/// layer-20 divergence: the page alone is not the operand the prompt's consumer
/// attention used.
fn stage_attention_inputs(
    geo: &Geo,
    weights: &mut Weights,
    caches: &DecodeCaches,
) -> Result<AttentionInputs, String> {
    let layer = weights.layer();
    let position = caches.position;
    let sink = match weights.resident_tensor("layers.0.attn.attn_sink", &[geo.heads], dtype::F32)? {
        Some(buffer) => buffer,
        None => {
            let sink = weights.get("layers.0.attn.attn_sink")?;
            if sink.shape != vec![geo.heads] {
                return Err(format!("attn_sink is {:?}, expected [{}]", sink.shape, geo.heads));
            }
            Buffer::from_bytes(&[geo.heads], dtype::F32, sink.bytes)
        }
    };
    let cos_rows = position + 1;
    // The table's content is a function of the position rows and the layer's
    // rope variant (`Geo::rope_variant` reads the checkpoint's compress_ratios);
    // it is not a function of the layer. The norm+rope store (s7) already builds
    // it resident for the run, one table per variant, at
    // `prompt_tokens + lookahead` rows (B13). The decode attention read the same
    // rows a second time per layer, which is 40 uploads per step of a table the
    // process already holds; it now takes the resident table's prefix. The
    // descriptor must report the prefix's bytes (not the resident capacity), so
    // the handle is `Buffer::prefix`. `DS41F_S11_ROPE_RESIDENT=0` restores the
    // per-call construction as the same-binary control.
    let cos_sin = if s11_rope_resident_enabled() {
        weights.kv_norm_resident_mut().cos_sin(
            geo.rope_variant(layer),
            cos_rows,
            caches.cos_rows_capacity,
        )?
    } else {
        Buffer::from_bytes(
            &[cos_rows, geo.rope_dim],
            dtype::F32,
            f32_le(&geo.rope_cache_rows(layer, cos_rows)?),
        )
    };
    let positions = step_scalar_value("decode_position");
    if let Some(swa) = &caches.native_swa_index {
        return Ok(AttentionInputs { sink, cos_sin, cos_rows, positions, indices: swa.indices() });
    }
    let step = StepGeometry { seqlen_k: position + 1, seqlen_q: 1 };
    let index = step.index_row(caches.state_id, caches.swa_geo.ring, geo.window, 0);
    let padded = align_up(geo.window, 8);
    let mut index_bytes = i32_bytes(&index);
    for _ in geo.window..padded {
        index_bytes.extend_from_slice(&(-1i32).to_le_bytes());
    }
    // The index row is a padded `[1, window]` table the upload writes over its
    // whole span (`index_bytes` is built at the descriptor's own length), so the
    // block needs no zeroing on reuse. The stride is the padded row the
    // entry asserts, and the cache lease reports that same span.
    let mut indices = crate::decbuf::strided(
        "s11.attention_indices",
        &[1, geo.window],
        &[layer0::indices_row_stride(geo.window), 1],
        dtype::I32,
        crate::decbuf::Fate::Overwritten,
    );
    indices.upload(&index_bytes[..indices.bytes_len()])?;
    Ok(AttentionInputs { sink, cos_sin, cos_rows, positions, indices })
}

/// s11 on the decode path: the fused decode entry over the persistent ring and
/// the source's page, with the indexer's real selection as the extra segment.
fn decode_attention(
    geo: &Geo,
    weights: &mut Weights,
    scratch: &mut Scratch,
    caches: &mut DecodeCaches,
    verbose: bool,
) -> Result<Taps, String> {
    let layer = weights.layer();
    let q = layer0::scratch_get(scratch, "q_b_permuted")?;
    let AttentionInputs { sink, cos_sin, cos_rows, positions, indices } =
        stage_attention_inputs(geo, weights, caches)?;

    // The extra segment: the nearest index source's top-k, read **on the device**
    // by the attention entry. DeepInfer's sparse decode is handed the selection
    // and a length (`index_attn.py:_topk_decode` returns the topk tensor; the
    // FlashMLA decode kernel reads it with `cur_idx != -1 && abs_pos + i <
    // extra_topk_length`, `sm100/decode/sparse/head64/kernel.cuh:581`), and the
    // selection never returns to the host. The port used to read the row back,
    // drop the `-1` pads, re-pad to an 8-row boundary and upload the result: a
    // host round trip whose only product was a narrower buffer.
    //
    // The row can be handed over as published because `d41f_indexer`'s reference
    // sorts the selection ascending and pads the tail with `-1` (`w6_indexer_ops.cpp`),
    // so the valid entries are exactly positions `0..valid`, in order. The valid
    // count is `min(source rows, INDEX_TOP_K)` - the number of candidates the
    // indexer can select at this context length - which the host knows from the
    // page extent and needs no readback to compute. With the same count and the
    // same front-loaded order, the kernel's valid set, its order and its block
    // count (`ceil(extra_topk_length / B_TOPK)`, :124) are the ones the compacted
    // buffer produced, so the attention result is bit-identical.
    let mut extra: Option<(Tensor, &Buffer, &Buffer)> = None;
    let ratio = geo.ratio(layer);
    if ratio >= 1 {
        let source = caches
            .shares
            .kv_source_for(layer)
            .ok_or_else(|| format!("decode s11: layer {layer} has no KV source at or before it"))?;
        let index_source = caches.shares.index_source_for(layer).ok_or_else(|| {
            format!("decode s11: layer {layer} has no index source at or before it")
        })?;
        // The page's extent is a host-side fact, so the count below costs no
        // readback. Take the mutable borrow first and drop it before the
        // immutable ones the operands need.
        let (source_rows, ratio_v, page, page_index, block_stride) = {
            let state = caches
                .sources
                .get(&source)
                .ok_or_else(|| format!("decode s11: source {source} has no page"))?;
            (state.rows, state.ratio, state.page.kv_tensor(), state.page.page, state.page.block_stride)
        };
        // The valid count travels with the selection: it is the reference's
        // `topk_lens`, and a candidate consumer's row holds `compact_lens` real
        // entries (505 at the 512-token blocker), not `min(page rows, top_k)`
        // (512). It still lives in one device scalar reused across layers and
        // steps.
        let valid = caches.shares.topk_valid_for(layer)?;
        if caches.extra_len_from_chain {
            // The chain wrote this layer's count on the device; an upload here
            // would overwrite it with the host's capacity. Consume it once: the
            // next layer may be a dense one whose own count must be uploaded.
            if caches.extra_len.is_none() {
                caches.extra_len = Some((0, Buffer::zeros(&[1], dtype::I32)));
            }
            caches.extra_len_from_chain = false;
        } else {
            caches.ensure_extra_length(valid)?;
        }
        let rows = caches.shares.topk_for(layer)?;
        if rows.rows.bytes_len() != INDEX_TOP_K * 4 {
            return Err(format!(
                "decode s11: the top-k row is {} bytes, expected {}",
                rows.rows.bytes_len(),
                INDEX_TOP_K * 4
            ));
        }
        // The count. A layer group reads the count of the nearest index source's
        // selection: a dense source's is uploaded by the host into `extra_len`,
        // and a candidate consumer's is written by the chain's own kernel. In the
        // alias arm (decode i2's redundant-consumer elimination) the consumer ran
        // no kernel, so nothing writes its `take` into `extra_len` -- but the
        // chain writes the same `take` into its `selected` output, and that
        // scalar is what this group reads. Every other group keeps `extra_len`,
        // which is the delivered path byte for byte.
        let aliased_take = caches
            .chain_take
            .as_ref()
            .filter(|_| caches.chain_take_sources.contains(&index_source));
        let extra_length = match aliased_take {
            Some(take) => take,
            None => &caches
                .extra_len
                .as_ref()
                .ok_or("decode s11: the extra length scalar was not installed")?
                .1,
        };
        extra = Some((page, &rows.rows, extra_length));
        if verbose {
            println!(
                "DECODE40-ATTN-EXTRA layer={layer} kv_source={source} index_source={index_source} \
                 rows={source_rows} ratio={ratio_v} selected={valid} extra_width={INDEX_TOP_K} \
                 page={page_index} block_stride={block_stride} selection=device"
            );
        }
    }
    let cache = caches
        .swa
        .get(&layer)
        .ok_or_else(|| format!("decode s11: layer {layer} has no ring"))?;
    let extra_ref = extra
        .as_ref()
        .map(|(page, idx, len)| (page as &Tensor, *idx as &Buffer, *len as &Buffer));
    let _l24_attention_call = layer0::first_decode_attention_audit::l24::arm(layer, caches.position, || {
        let source = caches.shares.kv_source_for(layer).ok_or("L24 audit has no KV source")?;
        let index_source = caches.shares.index_source_for(layer).ok_or("L24 audit has no index source")?;
        let rows = caches.sources.get(&source).ok_or("L24 audit has no published source")?.rows;
        Ok((source, index_source, rows))
    })?;
    let (out_fp8, out_sf, lse) = layer0::mla_decode_call_permuted(
        geo,
        1,
        cache,
        q,
        indices,
        &sink,
        positions,
        &cos_sin,
        cos_rows,
        extra_ref,
    )?;
    scratch.insert("context_fp8", out_fp8);
    scratch.insert("context_sf", out_sf);
    scratch.insert("context_lse", lse);
    Ok(Taps::new())
}

/// The compressor row of the decode token at a KV source.
fn decode_compressor(
    geo: &Geo,
    weights: &mut Weights,
    scratch: &mut Scratch,
    caches: &mut DecodeCaches,
    verbose: bool,
) -> Result<Taps, String> {
    let layer = weights.layer();
    let ratio = geo.ratio(layer);
    if ratio == 0 {
        return Err(format!("decode compressor: layer {layer} has ratio 0"));
    }
    let normed_device = layer0::scratch_get(scratch, "attn_normed")?;
    let norm = weights.get("layers.0.attn.compressor.norm.weight")?;
    // The reference path widens on the device (csrc/d41f_abi_bf16cast.h), so the
    // captured step has no read-back here; the digest path keeps the host widen.
    let (score, latent) = if layer0::ref_arith() {
        let score = if ratio >= 2 {
            layer0::decoder_compressor_projection_device(geo, 1, weights, "wgate", normed_device)?
        } else {
            Buffer::zeros(&[1, KV_HEAD_DIM], dtype::F32)
        };
        let latent =
            layer0::decoder_compressor_projection_device(geo, 1, weights, "wkv", normed_device)?;
        (score, latent)
    } else {
        let normed = normed_device.read_dense()?;
        if normed.len() != geo.hidden * 2 {
            return Err(format!(
                "decode compressor: attn_normed is {} bytes, expected {}",
                normed.len(),
                geo.hidden * 2
            ));
        }
        let score = if ratio >= 2 {
            layer0::decoder_compressor_projection(geo, 1, weights, "wgate", &normed)?
        } else {
            Buffer::zeros(&[1, KV_HEAD_DIM], dtype::F32)
        };
        let latent = layer0::decoder_compressor_projection(geo, 1, weights, "wkv", &normed)?;
        (score, latent)
    };
    // Read once, before the source entry is borrowed mutably.
    let diagnostics = caches.step_diagnostics();
    let state = caches
        .sources
        .get_mut(&layer)
        .ok_or_else(|| format!("decode compressor: layer {layer} is not a captured source"))?;
    // The context length this step extends: every token before it, prompt or
    // generated. The compressor's `produced` count must agree with it, which is
    // the state check that catches a ring and a page that drifted apart.
    let start_len = caches.position;
    let rows_before = start_len / ratio;
    let rows = layer0::decode_compress_rows(
        geo,
        1,
        start_len,
        &score,
        &latent,
        &norm.bytes,
        &mut state.page,
        &mut state.compress,
        Some(&mut state.pre_rope_device),
    )?;
    let first = rows.first_row;
    if let (Some(index), Some(rope)) = (&mut state.native_index_k, &caches.native_index_rope) {
        index.stage(start_len, ratio, rows_before, rows.rows != 0)?;
        if rows.rows != 0 || crate::cudamem::capture_active() {
            append_native_index_k(
                weights, &state.pre_rope_device, &state.compress, index, rope,
            )?;
        }
    }
    if rows.rows > 0 {
        state.rows = state.compress.produced;
        state.pre_rope.extend_from_slice(&rows.pre_rope);
        for k in 0..rows.rows {
            state.positions.push(((first + k) * ratio) as i32);
        }
        // Entry A/B at this token when the prompt page has the same row: if
        // the hidden states agree, the two entries must produce identical
        // bytes; if they do not, the difference is the layer input, not the
        // producer. The three forms are checked separately because they feed
        // different consumers: `ref_store` is the page a later attention reads,
        // `ref_dense` is the pre-store row the quantiser bound used, and
        // `ref_pre_rope` is the indexer's k input.
        let at = first * PACKED_KV_BYTES_PER_TOKEN;
        let dense_at = first * KV_HEAD_DIM * 2;
        // The page comparison is the one readback here: the dense and pre-rope
        // forms are already host values. It runs on the first decode step and in
        // the replay arm (`DS41F_STEP_AB=1`), not on every layer of every timed
        // step.
        let (ab_diff, ab_first) =
            if diagnostics
                && !crate::cudamem::capture_active()
                && at + PACKED_KV_BYTES_PER_TOKEN <= state.ref_store.len()
            {
                let page_bytes = state.page.bytes.read()?;
                bit_diff(
                    &page_bytes[at..at + PACKED_KV_BYTES_PER_TOKEN],
                    &state.ref_store[at..at + PACKED_KV_BYTES_PER_TOKEN],
                )
            } else {
                (usize::MAX, None)
            };
        let (dense_diff, _dense_first) = if rows.dense.len() >= KV_HEAD_DIM * 2
            && dense_at + KV_HEAD_DIM * 2 <= state.ref_dense.len()
        {
            bit_diff(
                &rows.dense[..KV_HEAD_DIM * 2],
                &state.ref_dense[dense_at..dense_at + KV_HEAD_DIM * 2],
            )
        } else {
            (usize::MAX, None)
        };
        let (pre_rope_diff, pre_rope_first) =
            if rows.pre_rope.len() >= KV_HEAD_DIM * 2
                && dense_at + KV_HEAD_DIM * 2 <= state.ref_pre_rope.len()
            {
                bit_diff(
                    &rows.pre_rope[..KV_HEAD_DIM * 2],
                    &state.ref_pre_rope[dense_at..dense_at + KV_HEAD_DIM * 2],
                )
            } else {
                (usize::MAX, None)
            };
        if verbose {
            println!(
                "DECODE40-COMPRESS-STEP layer={layer} ratio={ratio} rows_before={rows_before} \
                 rows_now={} new_row={first} position={} page={} block_stride={} \
                 prompt_row_present={} prompt_row_bit_diff={ab_diff} first_diff={ab_first:?} \
                 prompt_dense_bit_diff={dense_diff} prompt_pre_rope_bit_diff={pre_rope_diff} \
                 pre_rope_first_diff={pre_rope_first:?}",
                state.rows,
                (first * ratio) as i32,
                state.page.page,
                state.page.block_stride,
                at + PACKED_KV_BYTES_PER_TOKEN <= state.ref_store.len(),
            );
        }
    } else if verbose {
        println!(
            "DECODE40-COMPRESS-STEP layer={layer} ratio={ratio} rows_before={rows_before} \
             rows_now={} new_row=none position={} window_open={}",
            state.rows,
            caches.position,
            (caches.position + 1) % ratio
        );
    }
    Ok(Taps::new())
}

fn append_native_index_k(
    weights: &mut Weights,
    latent: &Buffer,
    compress: &layer0::CompressState,
    index: &NativeDecodeIndexK,
    rope: &Buffer,
) -> Result<(), String> {
    let input = crate::decbuf::buffer(
        "i1.index_k_append_latent", &[1, KV_HEAD_DIM], dtype::BF16,
        crate::decbuf::Fate::Overwritten,
    );
    let stream = ds41f_shim::stream::entry_or_refuse("d41f_r10_gather_index_k_latent");
    // SAFETY: all descriptors outlive the kernels on this stream.
    let code = unsafe {
        d41f_r10_gather_index_k_latent(&latent.tensor, &compress.out_row_offset.tensor, &input.tensor, stream)
    };
    if code != status::OK {
        return Err(format!("Gather native index K latent: {code}: {}", last_error()));
    }
    let weight = weights.resident_tensor("layers.0.attn.indexer.wk.weight", &[128, KV_HEAD_DIM], dtype::BF16)?
        .ok_or("Native decode index K requires resident projection weights")?;
    let norm = weights.resident_tensor("layers.0.attn.indexer.k_norm.weight", &[128], dtype::BF16)?
        .ok_or("Native decode index K requires resident normalization weights")?;
    let projected = gemm_nt_bf16(&input, &weight, 1, KV_HEAD_DIM, 128, "i1.index_k_append", 1, "indexer.wk")?;
    let position = Buffer::reinterpreted_at(&index.metadata, 0, &[1], &[1]);
    model40::native_store_index_k(compress.ratio, &projected, &norm, rope, &position, &compress.store_slot, &index.pages)?;
    let Some((keys, scales)) = &index.dense else {
        return Ok(());
    };
    let key_row = crate::decbuf::buffer(
        "i1.index_k_append_key", &[1, 64], dtype::U8, crate::decbuf::Fate::Overwritten,
    );
    let scale_row = crate::decbuf::buffer(
        "i1.index_k_append_scale", &[1], dtype::I32, crate::decbuf::Fate::Overwritten,
    );
    // SAFETY: the request owns the cache and metadata, and the step owns both scratch rows.
    let code = unsafe {
        d41f_r10_publish_index_k_row(
            &index.pages.tensor, index.page_rows as i32, &index.metadata.tensor,
            &keys.tensor, &scales.tensor, &key_row.tensor, &scale_row.tensor, stream,
        )
    };
    if code != status::OK {
        return Err(format!("Publish native index K row: {code}: {}", last_error()));
    }
    Ok(())
}

/// The switch that restores the e2 row buffer's **device** placement.
///
/// Unset or `0` is the delivered path: the row indices are computed on the host
/// and their consumer is the host. `engram_step`'s e2 reads them as `&[i32]`:
/// the resident fetch's one-layer entry (`EngramResident::fetch_one`) takes host
/// rows, validates them and uploads them for the device fetch, and the delivered
/// fallback (`gather_rows`) preads the checkpoint at those row offsets on the
/// host. `1` is the same-binary control: it places the rows in a device buffer
/// exactly as before this item, so one device run measures the read-back row and its
/// absence.
pub const ENV_ENGRAM_ROWS_DEVICE: &str = "DS41F_ENGRAM_ROWS_DEVICE";

/// The pure half of [`engram_rows_device_control`], so the switch is testable
/// without a process-wide variable.
fn engram_rows_device_from_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true") | Some("on"))
}

fn engram_rows_device_control() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        engram_rows_device_from_value(std::env::var(ENV_ENGRAM_ROWS_DEVICE).ok().as_deref())
    })
}

/// The Engram row index for the one decode token: the same n-gram window the
/// prompt row used, computed from the sequence the caller was given.
///
/// The rows are a function of the sequence and the position alone, which is what
/// lets the replay arm's restage recompute them for its own step ([
/// `restage_engram_rows`]) instead of reading the capture step's page back.
fn decode_engram_rows(layer: usize, ids: &[usize], position: usize) -> Result<Vec<i32>, String> {
    let slot = et::LAYERS
        .iter()
        .position(|l| *l == layer)
        .ok_or_else(|| format!("decode e1: layer {layer} does not mount the hook"))?;
    // The map is static data: once per process, not once per layer per step.
    let map = TokenMap::cached()?;
    let window = model40::ngram_window(ids, position, map)?;
    let rows = model40::engram_hash_rows(&window, slot);
    if rows.len() != et::ENTRIES_PER_TOKEN {
        return Err(format!(
            "decode e1: {} rows for one token, expected {}",
            rows.len(),
            et::ENTRIES_PER_TOKEN
        ));
    }
    Ok(rows)
}

/// e1 on the decode path: the hash row set, in the placement its reader uses.
fn decode_engram_hash(
    layer: usize,
    ids: &[usize],
    position: usize,
    scratch: &mut Scratch,
) -> Result<Taps, String> {
    let rows = decode_engram_rows(layer, ids, position)?;
    // Host memory on purpose, exactly as the eager step-level e1 branch
    // (`model40::engram_step`) already places it. The rows are computed on the
    // host (`engram_hash_rows`) and their only reader is the host:
    // `engram_step`'s e2 takes `&[i32]` and either the resident fetch's
    // one-layer entry uploads them itself or the checkpoint gather reads the
    // rows at those offsets. A device buffer here is uploaded only for the e2
    // read to copy the same bytes back, and that D2H is the read a capture
    // cannot hold. The switch restores the device placement as the control.
    let index_bytes = i32_bytes(&rows);
    let rows_buf = if engram_rows_device_control() {
        // The upload covers the whole descriptor.
        crate::decbuf::uploaded("e1.engram_rows_dev", &[1, et::ENTRIES_PER_TOKEN], dtype::I32, &index_bytes)
    } else {
        // The delivered placement is host memory (see the comment above), and the
        // host upload covers every byte of it, so a run-lifetime host block is
        // just as correct as a fresh one.
        crate::decbuf::host_uploaded("e1.engram_rows_host", &[1, et::ENTRIES_PER_TOKEN], dtype::I32, &index_bytes)
    };
    scratch.insert("engram_rows", rows_buf);
    Ok(Taps::new())
}

/// The indexer's per-step host metadata.
///
/// The four operands are the ones the pack's two entries read from host values:
/// the query's position scalar, the query's rope table, the source rows' rope
/// table and their position row. The eager walk stages them from
/// [`stage_indexer_inputs`]; the replay arm's restage calls the same helper, so a
/// replayed step evaluates its own position with the same bytes an eager step
/// would upload.
struct IndexerInputs {
    /// The query position, as the pack's one-element i32 operand.
    q_pos: &'static layer0::Buffer,
    /// The query's rope table, one row per position up to this step's.
    q_cos: Buffer,
    /// The source rows' rope table, one row per position up to the newest row's.
    k_metadata: Option<(Buffer, Buffer)>,
}

/// Stages the indexer's per-step host metadata.
///
/// The pack's metadata operands live in the caller's buffer mode. A host entry
/// needed them in host memory (and `Buffer::host` + `upload` was the same bytes
/// without a round trip); the compiled device entry reads them in place, so
/// `from_bytes` is what puts them where it reads them. `indexer_pack` picks the
/// body and the mode together, and the uploads below cover their whole
/// descriptor.
///
/// Only two of the four operands carry this step's position: the query position
/// scalar (written once per step by [\`stage_step_scalars\`], read here from its
/// standing buffer) and the source rows' positions row. The two rope tables are a
/// function of the row index alone, and on a captured page they are uploaded at the run's
/// row bound, so the page holds the same bytes from the capture on; a restage pass
/// reuses those two pages instead of copying the capacity-wide tables again.
fn stage_indexer_inputs(
    geo: &Geo,
    layer: usize,
    caches: &DecodeCaches,
) -> Result<IndexerInputs, String> {
    let source = caches
        .shares
        .kv_source_for(layer)
        .ok_or_else(|| format!("decode i1: layer {layer} has no KV source"))?;
    let state = caches
        .sources
        .get(&source)
        .ok_or_else(|| format!("decode i1: source {source} has no page"))?;
    let q_pos = step_scalar_value("decode_q_pos");
    if state.native_index_k.is_some() {
        let rope = caches.native_index_rope.as_ref().ok_or("Missing the request's index RoPE table")?;
        // Both native index transforms use the same position table. Keep the
        // request's graph-bound allocation and pass its descriptor to Q.
        let q_cos = Buffer::reinterpreted(rope, &rope.shape, &rope.tensor.stride[..2]);
        return Ok(IndexerInputs { q_pos, q_cos, k_metadata: None });
    }
    let ratio = state.ratio;
    // The three rows below grow with the step. A captured copy node copies the
    // byte count its capture recorded, so from the capture on they are uploaded at
    // the run's row capacity: a shorter upload would freeze the node's extent at
    // the capture step's row count and the rows a later step needs would never
    // reach the device, however often the restage rewrites the page. The eager
    // path keeps the step's own extent, byte for byte.
    let page = crate::copystage::captured_page_mode();
    // The two rope tables are the only operands here whose bytes no step decides:
    // row `p` is a function of `p` alone (`layer0::rope_cache_rows` builds
    // positions `0..rows`), and in page mode `rows` is the run's row bound, so a
    // page that already received that table holds the same bytes at every later
    // step. Three conditions make the reuse safe, and they are the whole of it:
    //
    // * the block is the cache's (`decbuf::block_cached`): only a cached block is
    //   the one run-lifetime address a capture binds, and a fresh `Buffer::zeros`
    //   per step would not be;
    // * an earlier page-mode upload covered every byte this call would copy
    //   (`decbuf::written`, the role's widest recorded extent). The pin-plan
    //   warm-up is that write: it runs in page mode, so it covers the row bound,
    //   and it runs before the capture begins. A page nothing has written falls
    //   through to the upload, which is the old path;
    // * the step is in one of the two windows in which the page must not be
    //   written again: a restage pass (the graph's H2D node reads this page) or
    //   the capture itself. The capture is the case this arm exists for: a copy
    //   recorded there becomes a graph node, and the node replays its frozen byte
    //   count on every step, which is how these tables and the compressor's were
    //   still moving 20 x 135,168 bytes per step after the restage ledger had
    //   dropped them. The warm-up window is excluded on purpose: that step's
    //   upload is the write the page needs.
    //
    // Nothing the capture records depends on the upload happening there: the
    // table is a kernel operand, not a kernel product, so no node waits on a
    // completion the copy would have produced. The bytes are the ones the warm-up
    // wrote, so the device sees the same tables - only the node is gone.
    let page_bytes = caches.cos_rows_capacity * geo.rope_dim * 4;
    let page_write_window = crate::copystage::restage_active() || crate::cudamem::capture_active();
    let rope_page_is_stable = |role: &'static str| {
        page
            && page_write_window
            && crate::decbuf::block_cached(role)
            && crate::decbuf::written(role, dtype::F32, false) >= page_bytes
    };
    let q_rows = if page { caches.cos_rows_capacity } else { caches.position + 1 };
    let q_cos = if rope_page_is_stable("i1.index_q_cos") {
        // `Fate::Overwritten` is what keeps the block's bytes: the page's one
        // writer (the warm-up step's upload, or this step's when no reuse is
        // possible) already ran, so the clear a `Zeroed` lease would issue is
        // exactly what must not happen here. The shape is the page's own extent
        // because the reuse arm is only reachable with `page` set, which makes
        // `q_rows` the run's row bound.
        crate::decbuf::buffer_capacity(
            "i1.index_q_cos",
            &[caches.cos_rows_capacity, geo.rope_dim],
            &[q_rows, geo.rope_dim],
            dtype::F32,
            crate::decbuf::Fate::Overwritten,
        )
    } else {
        model40::with_indexer_rope_bytes(geo, q_rows, |bytes| {
            crate::decbuf::uploaded_capacity(
                "i1.index_q_cos",
                &[caches.cos_rows_capacity, geo.rope_dim],
                &[q_rows, geo.rope_dim],
                dtype::F32,
                bytes,
            )
        })?
    };
    // k: every row in the source's stream, at the positions the rows stand for.
    // The newest row's position is `(rows - 1) * ratio`, so the table covers one
    // row per position the k rows name - derived from the row count, never read
    // back.
    let max_pos = state.positions.iter().copied().max().unwrap_or(0).max(0) as usize;
    let k_rows = if page { caches.cos_rows_capacity } else { max_pos + 1 };
    let k_cos = if rope_page_is_stable("i1.index_k_cos") {
        // Same page reuse as q above: the k table's page is the capacity-wide
        // table, which no step's position changes, so nothing here can depend on
        // this step's upload.
        crate::decbuf::buffer_capacity(
            "i1.index_k_cos",
            &[caches.cos_rows_capacity, geo.rope_dim],
            &[k_rows, geo.rope_dim],
            dtype::F32,
            crate::decbuf::Fate::Overwritten,
        )
    } else {
        model40::with_indexer_rope_bytes(geo, k_rows, |bytes| {
            crate::decbuf::uploaded_capacity(
                "i1.index_k_cos",
                &[caches.cos_rows_capacity, geo.rope_dim],
                &[k_rows, geo.rope_dim],
                dtype::F32,
                bytes,
            )
        })?
    };
    // The source rows' positions: row `k` stands for token `k * ratio`. The host
    // mirror already holds the step's rows (the compressor advances it); a captured
    // page is filled on to the run's **row** bound with the same closed form, so no
    // reader sees a row the extent does not cover.
    //
    // The row bound is the position bound over the ratio: one compressed row per
    // `ratio` positions, `(capacity - 1) / ratio + 1`. That is the largest row
    // count the run can reach, and every padded position `k * ratio` then stays
    // inside the k cos table (whose extent is the position bound), which the pack
    // indexes with these values for every row of the block it runs.
    let cpos_rows =
        if page { (caches.cos_rows_capacity.saturating_sub(1)) / ratio + 1 } else { state.rows };
    let mut positions = state.positions.clone();
    positions.truncate(cpos_rows);
    positions.extend((positions.len()..cpos_rows).map(|k| (k * ratio) as i32));
    let cpos = crate::decbuf::uploaded_capacity(
        "i1.index_k_positions",
        &[caches.cos_rows_capacity],
        &[cpos_rows],
        dtype::I32,
        &i32_bytes(&positions),
    );
    Ok(IndexerInputs { q_pos, q_cos, k_metadata: Some((k_cos, cpos)) })
}
/// The indexer pack's operands, staged on the primary lane before the fork.
///
/// The fork runs `i1` on the second lane, and that lane is kernel-only: a copy or
/// a fill inside it is refused (see `decolane`). So everything `i1` reads from the
/// host is put where it reads it *before* the fork's first point, on the stream
/// that is ordered with `s9`. The values are the ones the step would have staged
/// itself; only the line that issues them moves.
struct PackStage {
    /// `stage_indexer_inputs`'s four operands: the query position, the two rope
    /// tables and the source rows' positions.
    meta: IndexerInputs,
    /// The eager arm's `i1.index_k_rows` operand, and whether it is the capacity
    /// lease (`true`) or the step's own upload (`false`, the buffer cache off).
    /// Absent inside a capture, where `i1` reads the source's device mirror.
    k_rows: Option<(layer0::Buffer, bool)>,
}

/// The selection's operands, staged on the primary lane before the fork.
struct SelectStage {
    /// `cu_seq_len_k_start` and `cu_seq_len_k_end` for the step's one query.
    bounds: (layer0::Buffer, layer0::Buffer),
    /// The candidate chain's valid-row scalar, when this layer's chain binds.
    valid_lens: Option<layer0::Buffer>,
    /// The selection row the entry writes and the share cache publishes.
    topk: layer0::Buffer,
    /// The chain's published valid-block row, on a candidate source.
    published_valid: Option<layer0::Buffer>,
}

/// Stages every host operand of the two indexer steps on the primary lane.
///
/// Called at the fork's first point, before the event is recorded: the event
/// carries everything the layer queued up to `s9`, and these copies have to be
/// inside that prefix or the lane's kernels would not be ordered after them. Each
/// call is the one the step makes when the fork is off, with the step's own
/// arguments, so the fork-on and fork-off arms read the same bytes.
fn stage_indexer_lane(
    geo: &Geo,
    topo: &Topology,
    caches: &DecodeCaches,
    layer: usize,
) -> Result<(PackStage, SelectStage), String> {
    let meta = stage_indexer_inputs(geo, layer, caches)?;
    let source = caches
        .shares
        .kv_source_for(layer)
        .ok_or_else(|| format!("decode i1: layer {layer} has no KV source"))?;
    let state = caches
        .sources
        .get(&source)
        .ok_or_else(|| format!("decode i1: source {source} has no page"))?;
    // The eager k operand: the same upload and the same capacity lease
    // `decode_indexer_pack` takes, identified by the same role. Inside a capture
    // the step reads the source's device mirror, which needs no host bytes.
    let k_rows = if state.native_index_k.is_some() || crate::cudamem::capture_active() {
        None
    } else {
        let uploaded = crate::decbuf::uploaded_capacity(
            "i1.index_k_rows",
            &[caches.cos_rows_capacity, KV_HEAD_DIM],
            &[state.rows, KV_HEAD_DIM],
            dtype::BF16,
            &state.pre_rope,
        );
        if crate::decbuf::enabled() {
            Some((
                crate::decbuf::buffer_capacity(
                    "i1.index_k_rows",
                    &[caches.cos_rows_capacity, KV_HEAD_DIM],
                    &[caches.cos_rows_capacity, KV_HEAD_DIM],
                    dtype::BF16,
                    crate::decbuf::Fate::Overwritten,
                ),
                true,
            ))
        } else {
            Some((uploaded, false))
        }
    };
    // The selection's two bounds rows, from the same helper the entry call uses
    // (`indexer_bounds`), so the staged rows and the rows the entry would have
    // built cannot drift.
    let (starts, ends) = model40::indexer_bounds(1, state.rows, Some(&[state.rows as i32]))?;
    let bounds = model40::stage_indexer_bounds(&starts, &ends)?;
    let valid_lens = if chain_binds(topo, layer, state.ratio, state.rows)? {
        Some(stage_chain_valid_lens(state.rows)?)
    } else {
        None
    };
    // The entry writes every slot of the selection row before anything reads it,
    // so the zeroed constructor owns nothing but the allocation: staged here, it
    // is one fill on the primary instead of one inside the lane.
    let topk = Buffer::zeros(&[1, INDEX_TOP_K], dtype::I32);
    let published_valid = if topo.is_candidate_source(layer) {
        Some(Buffer::zeros(&[4], dtype::I32))
    } else {
        None
    };
    Ok((
        PackStage { meta, k_rows },
        SelectStage { bounds, valid_lens, topk, published_valid },
    ))
}

/// i1 on the decode path: the indexer's q for this token, its k over the
/// source's whole row set, and the two MXFP4 packs the selection consumes.
fn decode_indexer_pack(
    geo: &Geo,
    weights: &mut Weights,
    scratch: &mut Scratch,
    caches: &DecodeCaches,
    // The fork's staged operands. `None` is the delivered single-lane step: the
    // step stages its own host operands exactly where it always has.
    stage: Option<PackStage>,
) -> Result<Taps, String> {
    let (mut stage, staged_k_rows) = match stage {
        Some(PackStage { meta, k_rows }) => (Some(meta), k_rows),
        None => (None, None),
    };
    let staged_k_capacity = staged_k_rows.as_ref().is_some_and(|(_, capacity)| *capacity);
    let layer = weights.layer();
    let act = layer0::scratch_get(scratch, "q_a_cast")?;
    let act_sf = layer0::scratch_get(scratch, "q_a_cast_sf")?;
    let o = 32 * 128;
    let (b, sfb) = match weights.resident_fp8("layers.0.attn.indexer.wq_b", o, geo.q_lora)? {
        Some((weight, sf)) => (weight, sf),
        None => {
            let (wb, wsf, wo, wk) = weights.gemm_weight("layers.0.attn.indexer.wq_b")?;
            if (wo, wk) != (o, geo.q_lora) {
                return Err(format!(
                    "decode i1: wq_b is [{wo}, {wk}], expected [4096, {}]",
                    geo.q_lora
                ));
            }
            (
                Buffer::from_bytes(&[o, geo.q_lora], dtype::FP8_E4M3, wb),
                Buffer::from_bytes(&weight_sf_shape(o, geo.q_lora), dtype::F32, f32_bytes(&wsf)),
            )
        }
    };
    // The activation side stays where the cast wrote it. `q_a_cast`/`q_a_cast_sf`
    // are already the operands this entry reads (the sf table is f32 by
    // construction), so the read-back-and-reupload that used to stand here was
    // two device copies per layer with no product.
    // `d41f_fp8_block_gemm` is a dense GEMM: it writes every element of
    // `[1, o]`, so the block needs no zeroing on reuse.
    let q_out = crate::decbuf::buffer("i1.index_q_b", &[1, o], dtype::BF16, crate::decbuf::Fate::Overwritten);
    layer0::fp8_block_gemm(act, act_sf, &b, &sfb, &q_out, 1, geo.q_lora, o)?;
    // The GEMM's output is already the pack's `x`: `[1, 32 * 128]` and
    // `[1, 32, 128]` are the same bytes, so the descriptor is re-ranked instead of
    // the buffer being read back and re-uploaded (one round trip per layer whose
    // only product was the rank).
    let mut q_x = q_out;
    q_x.reshape(&[1, 32, 128]);
    let source = caches
        .shares
        .kv_source_for(layer)
        .ok_or_else(|| format!("decode i1: layer {layer} has no KV source"))?;
    let state = caches
        .sources
        .get(&source)
        .ok_or_else(|| format!("decode i1: source {source} has no page"))?;
    if let Some(index) = &state.native_index_k {
        let IndexerInputs { q_pos, q_cos, .. } = match stage.take() {
            Some(meta) => meta,
            None => stage_indexer_inputs(geo, layer, caches)?,
        };
        let (q_pack, q_sf) = if index.paged.is_some()
            && std::env::var_os("DS41F_R10_NATIVE_INDEX_Q_DIR").is_some()
        {
            model40::native_pack_index_q(&q_x, &q_cos, q_pos, false)?
        } else {
            model40::indexer_pack(&q_x, 1, 32, None, Some(q_pos), Some(&q_cos), geo, None)?
        };
        scratch.insert("index_q", q_pack);
        scratch.insert("index_q_sf", q_sf);
        if let Some((keys, scales)) = index.dense_views() {
            scratch.insert("index_k", keys);
            scratch.insert("index_k_sf", scales);
        }
        return Ok(Taps::new());
    }
    // WP5-h: inside a capture the k rows are the **device** mirror of the source's
    // pre-RoPE rows, at the run's row capacity.
    //
    // The host mirror cannot be the operand: the captured tail writes the step's
    // row on the device and appends nothing to `state.pre_rope`, so a page
    // uploaded from the host would carry the capture step's rows forever (the
    // exact signature of the step-3 divergence). The device buffer is the one the
    // tail already writes at `out_row_offset`, so every replay advances it inside
    // the graph and no host value is involved. The extent is the capacity because
    // the GEMM's `M` is a recorded node parameter; rows past the produced count are
    // the buffer's untouched zeros and i2 masks them with `cu_seq_len_k_end`.
    let captured = crate::cudamem::capture_active();
    // The staged operand is the fork's: the upload it needs was made on the
    // primary lane before the fork point, and this step runs on the lane. The
    // three arms are the same three the single-lane step has - the device mirror
    // inside a capture, the uploaded block eagerly, the staged block when the
    // caller staged one - and the staged arm is the eager one with the copy
    // already made.
    let a_owned;
    let a: &Buffer = if captured {
        if state.pre_rope_device.bytes_len() < caches.cos_rows_capacity * KV_HEAD_DIM * 2 {
            return Err(format!(
                "decode i1: the pre-RoPE block holds {} bytes, the captured k operand needs {}",
                state.pre_rope_device.bytes_len(),
                caches.cos_rows_capacity * KV_HEAD_DIM * 2
            ));
        }
        a_owned = Buffer::reinterpreted_at(
            &state.pre_rope_device,
            0,
            &[caches.cos_rows_capacity, KV_HEAD_DIM],
            &[KV_HEAD_DIM as i64, 1],
        );
        &a_owned
    } else if let Some((staged, _)) = staged_k_rows.as_ref() {
        staged
    } else {
        // The upload covers the whole descriptor: `from_bytes` was `zeros` + a
        // full H2D copy, and the copy is the only writer.
        a_owned = crate::decbuf::uploaded_capacity(
            "i1.index_k_rows",
            &[caches.cos_rows_capacity, KV_HEAD_DIM],
            &[state.rows, KV_HEAD_DIM],
            dtype::BF16,
            &state.pre_rope,
        );
        &a_owned
    };
    // The `wk` GEMM's M is a node parameter, so a captured graph binds it and an
    // M that changes per step makes the graph unusable on the next one. Running the
    // GEMM at the capacity needs a *capacity-shaped* operand, not just a larger M:
    // the lease above carries the step's shape, so the same block is re-opened with
    // `buffer_capacity` at the capacity (identical role and dtype key, so it is the
    // same block, and `Fate::Overwritten` leaves the uploaded prefix alone). The rows
    // past `state.rows` are the block's untouched zeros, so their product is zero and
    // i2 never reads them (its descriptor keeps the capacity extent and the true
    // length travels in `cu_seq_len_k_end`). With the cache off there is no shared
    // block to re-open, so the GEMM keeps the step's M and the two paths stay
    // byte-identical to before.
    //
    // The capacity block is the **eager** operand only: inside a capture it would
    // shadow the device mirror above, and it holds whatever the last eager step
    // uploaded - the capture step's rows, not the replayed step's.
    let capacity_operand = if staged_k_rows.is_none() && crate::decbuf::enabled() && !captured {
        Some(crate::decbuf::buffer_capacity(
            "i1.index_k_rows",
            &[caches.cos_rows_capacity, KV_HEAD_DIM],
            &[caches.cos_rows_capacity, KV_HEAD_DIM],
            dtype::BF16,
            crate::decbuf::Fate::Overwritten,
        ))
    } else {
        None
    };
    let (a_used, k_rows) = if captured {
        (a, caches.cos_rows_capacity)
    } else {
        match &capacity_operand {
            Some(view) => (view, caches.cos_rows_capacity),
            // A staged capacity lease is the eager path's capacity operand, made
            // before the fork; a staged step-shaped upload is the cache-off path.
            None if staged_k_capacity => (a, caches.cos_rows_capacity),
            None => (a, state.rows),
        }
    };
    let b = match weights.resident_tensor(
        &format!("layers.{source}.attn.indexer.wk.weight"),
        &[128, KV_HEAD_DIM],
        dtype::BF16,
    )? {
        Some(buffer) => buffer,
        None => {
            let wk = weights.get(&format!("layers.{source}.attn.indexer.wk.weight"))?;
            if wk.dtype != ds41f_weights::safetensors::DType::Bf16
                || wk.shape != vec![128, KV_HEAD_DIM]
            {
                return Err(format!("decode i1: wk is {:?} {:?}", wk.dtype, wk.shape));
            }
            Buffer::from_bytes(&[128, KV_HEAD_DIM], dtype::BF16, wk.bytes)
        }
    };
    // WP1: the GEMM's M is the run's row capacity, not the step's live rows. A
    // captured graph binds the node's grid, so an M that changes per step makes the
    // graph unusable on the next one. The rows past `state.rows` are the block's
    // untouched zeros (the upload covers only the live prefix), so their product is
    // zero and i2 never reads them: it hands the pack's capacity-shaped result back
    // as a `[state.rows, ...]` view, which is the shape its entry requires.
    let k_out = gemm_nt_bf16(
        a_used,
        &b,
        k_rows,
        KV_HEAD_DIM,
        128,
        "i1.index_k",
        caches.cos_rows_capacity,
        "indexer.wk",
    )?;
    let IndexerInputs { q_pos, q_cos, k_metadata } = match stage.take() {
        Some(meta) => meta,
        None => stage_indexer_inputs(geo, layer, caches)?,
    };
    let (q_pack, q_sf) =
        model40::indexer_pack(&q_x, 1, 32, None, Some(q_pos), Some(&q_cos), geo, None)?;
    let (k_cos, cpos) = k_metadata.ok_or("Missing decode index K metadata")?;
    // WP1: the pack runs at the capacity, so its metadata operands have to carry the
    // capacity's shape too - the entry compares them against `n`, not against the
    // live rows (`positions.shape[0] is 256, expected 520`). Both blocks are
    // allocated at the capacity by `uploaded_capacity`, so the same blocks are
    // re-opened here for the capacity read; the rows past `state.rows` stay the zeros
    // the blocks were created with, and with the cache off the plain leases are used.
    let (k_cos_cap, cpos_cap) = if crate::decbuf::enabled() {
        (
            Some(crate::decbuf::buffer_capacity(
                "i1.index_k_cos",
                &[caches.cos_rows_capacity, geo.rope_dim],
                &[caches.cos_rows_capacity, geo.rope_dim],
                dtype::F32,
                crate::decbuf::Fate::Overwritten,
            )),
            Some(crate::decbuf::buffer_capacity(
                "i1.index_k_positions",
                &[caches.cos_rows_capacity],
                &[caches.cos_rows_capacity],
                dtype::I32,
                crate::decbuf::Fate::Overwritten,
            )),
        )
    } else {
        (None, None)
    };
    let k_norm_buf = match weights.resident_tensor(
        &format!("layers.{source}.attn.indexer.k_norm.weight"),
        &[128],
        dtype::BF16,
    )? {
        Some(buffer) => buffer,
        None => {
            let k_norm = weights.get(&format!("layers.{source}.attn.indexer.k_norm.weight"))?;
            if k_norm.dtype != ds41f_weights::safetensors::DType::Bf16 || k_norm.shape != vec![128] {
                return Err(format!("decode i1: k_norm is {:?} {:?}", k_norm.dtype, k_norm.shape));
            }
            Buffer::from_bytes(&[128], dtype::BF16, k_norm.bytes)
        }
    };
    // Same re-rank for k: the `wk` GEMM wrote `[cap, 128]` and the pack reads
    // `[cap, 1, 128]` (WP1: capacity, not the live rows).
    let mut k_x = k_out;
    k_x.reshape(&[k_rows, 1, 128]);
    let cpos_arg = cpos_cap.as_ref().unwrap_or(&cpos);
    let k_cos_arg = k_cos_cap.as_ref().unwrap_or(&k_cos);
    let (k_pack_cap, k_sf_cap) = model40::indexer_pack(
        &k_x,
        k_rows,
        1,
        Some(&k_norm_buf),
        Some(cpos_arg),
        Some(k_cos_arg),
        geo,
        // The k pack's rows grow one per step, and a capture cannot grow a block:
        // hand it the run's row bound instead (8A-2, CUDA error 900 at layer 19).
        Some(caches.cos_rows_capacity),
    )?;
    // The pack returns the indexer's own ranks (q [1,32,64]/[1,32], k
    // [rows,64]/[rows]) as descriptors over the same bytes, so these are moves and
    // not read-back-and-rebuild round trips.
    //
    // The descriptors keep the pack's capacity extent. i2's entry reads `s_kv` from
    // `k->shape[0]` and uses it as a kernel immediate and as `grid.x`
    // (`w6_indexer_ops.cpp`), so a per-step extent would freeze the captured
    // scores/select nodes. The step's true length travels beside the descriptor in
    // the `cu_seq_len_k_end` device tensor, and both kernels bound their work with
    // it (`w6_indexer_cuda.cu`), so the capacity tail is never read.
    let k_pack = Buffer::reinterpreted(&k_pack_cap, &[k_rows, 64], &[64, 1]);
    let k_sf = Buffer::reinterpreted(&k_sf_cap, &[k_rows], &[1]);
    scratch.insert("index_q", q_pack);
    scratch.insert("index_q_sf", q_sf);
    scratch.insert("index_k", k_pack);
    scratch.insert("index_k_sf", k_sf);
    Ok(Taps::new())
}

/// i2 on the decode path: `weights_proj` for the token and the selection over
/// the source's causally visible rows.
fn decode_indexer_select(
    geo: &Geo,
    weights: &mut Weights,
    scratch: &mut Scratch,
    caches: &mut DecodeCaches,
    topo: &Topology,
    verbose: bool,
    // The fork's staged operands. `None` is the delivered single-lane step: the
    // step stages its own bounds, its own valid-row scalar and its own zeroed
    // outputs, exactly where it always has.
    stage: Option<SelectStage>,
) -> Result<Taps, String> {
    let (bounds, valid_lens, topk, published_valid) = match stage {
        Some(stage) => {
            (Some(stage.bounds), stage.valid_lens, Some(stage.topk), stage.published_valid)
        }
        None => (None, None, None, None),
    };
    let layer = weights.layer();
    let q = layer0::scratch_get(scratch, "index_q")?;
    let q_sf = layer0::scratch_get(scratch, "index_q_sf")?;
    let x = layer0::scratch_get(scratch, "attn_normed")?;
    let b = match weights.resident_tensor(
        "layers.0.attn.indexer.weights_proj.weight",
        &[32, geo.hidden],
        dtype::BF16,
    )? {
        Some(buffer) => buffer,
        None => {
            let w = weights.get("layers.0.attn.indexer.weights_proj.weight")?;
            if w.dtype != ds41f_weights::safetensors::DType::Bf16 || w.shape != vec![32, geo.hidden] {
                return Err(format!(
                    "decode i2: weights_proj is {:?} {:?}, expected bf16 [32, {}]",
                    w.dtype, w.shape, geo.hidden
                ));
            }
            Buffer::from_bytes(&[32, geo.hidden], dtype::BF16, w.bytes)
        }
    };
    // `attn_normed` is already the device buffer this GEMM reads; reading it back
    // only to upload it again was one round trip per layer with no product.
    if x.bytes_len() != geo.hidden * 2 {
        return Err(format!(
            "decode i2: attn_normed is {} bytes, expected {}",
            x.bytes_len(),
            geo.hidden * 2
        ));
    }
    let x_row = x.view(&[1, geo.hidden], &[geo.hidden as i64, 1]);
    let projected =
        gemm_nt_bf16_desc(&x_row, &b, 1, geo.hidden, 32, "i2.index_weights", 1, "indexer.weights_proj")?;
    let source = caches
        .shares
        .kv_source_for(layer)
        .ok_or_else(|| format!("decode i2: layer {layer} has no KV source"))?;
    let state = caches.sources.get(&source)
        .ok_or_else(|| format!("decode i2: source {source} has no page"))?;
    let (s_kv, source_ratio) = (state.rows, state.ratio);
    if let Some((index, paged)) = state.native_index_k.as_ref()
        .and_then(|index| index.paged.as_ref().map(|paged| (index, paged)))
    {
        let owned_bounds;
        let lens = match bounds.as_ref() {
            Some((_, end)) => end,
            None => {
                owned_bounds = model40::stage_indexer_bounds(&[0], &[s_kv as i32])?;
                &owned_bounds.1
            }
        };
        let mut output = topk.unwrap_or_else(|| crate::decbuf::buffer(
            "i2.native_index_topk", &[1, INDEX_TOP_K], dtype::I32, crate::decbuf::Fate::Overwritten,
        ));
        paged.select_logical(
            (q, q_sf, &projected), &index.pages, lens, topo.is_candidate_consumer(layer), &output, None,
        ).map_err(|error| format!("Decode index layer {layer}: {error}"))?;
        paged.convert_output(lens, &mut output)?;
        if caches.shares.is_index_source(layer) {
            let valid = s_kv.min(INDEX_TOP_K) as i32;
            caches.shares.publish_topk_valid(TopkRows { source: layer, rows: output }, valid)?;
        }
        return Ok(Taps::new());
    }
    let k = layer0::scratch_get(scratch, "index_k")?;
    let k_sf = layer0::scratch_get(scratch, "index_k_sf")?;
    // The candidate chain's geometry, and the reference's shortcut.
    //
    // `candidate_block_size` is the scored block width in **compressed** tokens:
    // the reference stores `candidate_block_size_before_compress = bs *
    // source_ratio` and every candidate layer divides by its own ratio
    // (`index_attn.py:239-240`), and the config validation requires a consumer's
    // ratio to equal the source's (`cross_layer.py:230-232`), so the block is
    // `bs` columns on every candidate layer -- not `bs / ratio`.
    //
    // A context that produces more blocks than `candidate_topk_blocks` is the
    // ordinary case past `candidate_topk_blocks * block_size` tokens, not an
    // error: the block top-k keeps the bound and drops the excess
    // (`index_attn.py:213-226`). The old guard refused exactly there -- 65
    // blocks > 64 kept at the 512-token arm.
    let chain_blocks = candidate_chain_blocks(topo, layer, source_ratio, s_kv)?;
    // The reference's shortcut: when a row has no more blocks than the bound,
    // deep_select's block top-k with `end <= k` is the identity prefix
    // (`deep_select/interface.py:56-57`, kernel
    // `topk_select.cuh:58-60`/`common_parts.cuh:160-167`), so the candidate set is
    // the whole visible compressed prefix, the compact layout is the identity
    // map, and the consumer's token top-k is the dense top-k. Take it before any
    // read-back: at the 16-token arm (3 blocks <= 64) this is the difference
    // between zero chain work and one host round trip per candidate layer.
    let chain_blocks = chain_blocks.filter(|blocks| *blocks > topo.candidate_topk_blocks);
    let ends = [s_kv as i32];
    // The entry's `s_kv` is the k descriptor's row extent, and i1 hands over the
    // capacity (`[k_rows, 64]`): that extent is what the captured scores/select
    // nodes bind, so it cannot be the step's live rows. `s_kv` above stays the
    // live count - it feeds the candidate geometry, the taps and the `ends`
    // device tensor the kernels mask with.
    let s_kv_cap = k.shape[0];
    let staged_select = match bounds.as_ref() {
        Some((start, end)) => Some(model40::IndexerSelectStaged { bounds: (start, end), topk }),
        None => None,
    };
    let (indices, scores) = model40::indexer_select_call(
        q,
        q_sf,
        k,
        k_sf,
        &projected,
        1,
        s_kv_cap,
        INDEX_TOP_K,
        Some(&ends),
        // No column bound of this step's own: the prompt forward created the
        // scores block at the geometry's live compressed-row maximum, and this
        // step's ask - one row by `s_kv_cap` columns, where `s_kv_cap` is the k
        // descriptor's row extent, i.e. the page's `prompt_tokens + lookahead`
        // capacity - is a lease of it (`2 * s_kv_cap` bytes against the block's
        // `2 * n * maximum`). The step's own ask must not move the address a
        // capture binds, so it states no capacity of its own.
        None,
        staged_select,
    )?;
    layer0::first_decode_attention_audit::l24::capture_indexer(
        layer, caches.position, s_kv, q, q_sf, k, k_sf, &projected, &scores,
    )?;
    // The chain: the source publishes this step's blocks, a consumer selects only
    // inside them. Both roles read the full-K scores the entry just wrote; the
    // block max / block top-k / compact lens / restore entries have host bodies
    // only at this geometry (their device variants cover (32768, 64|128),
    // (1024|128, 64) and (2048, 1024, 64)), so this is the chain's known host
    // class (the device chain does not cover it).
    let mut rows = indices;
    let mut valid = s_kv.min(INDEX_TOP_K) as i32;
    let mut chain_info: Option<(i32, usize, i32)> = None;
    // True when a consumer layer read its source's published selection instead of
    // running its own chain call (the redundant-consumer elimination below); the
    // verbose line names the arm so a log says which one ran.
    let mut chain_alias = false;
    // The device chain runs where the capture needs it (no read-back).
    // The delivered path keeps the host chain: at 512 tokens the device body's
    // selection did not match the host's (its token diverged at position 6) and
    // its one-thread token top-k is three times slower, so the switch is opt-in
    // until both are closed.
    // Default on: the device chain is bit-exact against the host chain at the
    // 512-token shape (tokens and margins) and faster (57.3 vs 62.8 ms tpot on
    // build aa5725bf), and it is the no-read-back path the capture needs.
    // `DS41F_CANDIDATE_CHAIN_DEVICE=0` is the same-binary host-chain control.
    let device_chain = device_chain_enabled();
    if bounds.is_some() && !device_chain {
        return Err(
            "decode i2: the decode lane's fork is wired for the device candidate chain, but \
             DS41F_CANDIDATE_CHAIN_DEVICE=0 selects the host chain, whose read-back cannot run \
             inside a lane. Clear the switch or turn the fork off (DS41F_DECODE_FORK=0)"
                .to_string(),
        );
    }
    if device_chain && chain_blocks.is_some() {
        // Only where the chain actually binds: below the block bound the
        // reference's shortcut is the whole prefix, and the consumer path would
        // look for a publisher that never ran (the 16-token arm's "layer 2 has no
        // candidate source").
        let block_size = topo.candidate_block_size;
        let topk_blocks = topo.candidate_topk_blocks;
        // The device chain: the score row, the block set and the token
        // selection stay on the device. The count the sparse attention takes is
        // written into the extra-length scalar by the same call, so this path has
        // no read-back at all -- the host values below are only the taps' bounds.
        if caches.extra_len.is_none() {
            caches.extra_len = Some((0, Buffer::zeros(&[1], dtype::I32)));
        }
        let extra_len_ptr = {
            let (_, buffer) = caches.extra_len.as_mut().unwrap();
            &mut buffer.tensor as *mut Tensor
        };
        // `d41f_candidate_chain_decode` writes every slot of `selected` and of
        // `indices` (`restored`): the kernel's last block runs
        // `for t in 0..top_k { indices[t] = t < take ? restored[t] : -1 }`
        // (`csrc/cuda/candidate_chain_cuda.cu:378`), and `selected[0] = take`
        // (:380). Both are fully overwritten, so reuse needs no zeroing.
        // `published_valid` below stays zeroed: the same kernel writes only slot
        // 0 of its four (`:379`-equivalent `valid_blocks[0] = row_blocks`, :224)
        // and the host body is the one that zeroes slots 1..4, so a reused block
        // would show the previous layer's count there.
        //
        // The restored row is published to the selection cache and read by the
        // candidate consumers' attention. One block serves every candidate layer,
        // which is safe for the same reason the position table's slots are: the
        // walk ascends by layer, a consumer reads the **nearest source at or
        // before** it, and that source published immediately before it (layers
        // 20, 24, 28, 32, 36). A later publication overwrites a row no later
        // reader asks for.
        let mut selected =
            crate::decbuf::buffer("i2.chain_selected", &[1], dtype::I32, crate::decbuf::Fate::Overwritten);
        let mut restored = crate::decbuf::buffer(
            "i2.chain_restored",
            &[1, INDEX_TOP_K],
            dtype::I32,
            crate::decbuf::Fate::Overwritten,
        );
        // The row's causal end, in a stable destination: a fresh upload here is a
        // page the capture's plan cannot record. A staged view (the fork's) is the
        // same scalar uploaded on the primary lane before the fork point.
        let valid_view = match valid_lens {
            Some(view) => view,
            None => stage_chain_valid_lens(s_kv)?,
        };
        let stream = ds41f_shim::stream::entry_or_refuse("d41f_candidate_chain_decode");
        if topo.is_candidate_source(layer) {
            // Mode 0 writes all `topk_blocks` slots (`blocks[b] = b < keep ?
            // picked[b] : -1`, candidate_chain_cuda.cu:222), so the block is
            // fully overwritten. `published_valid` is **not**: only slot 0
            // is written by the device kernel (:224), so it keeps the zeros
            // constructor -- a reused block would republish a stale count in
            // slots 1..4.
            let mut published_blocks = crate::decbuf::buffer(
                "i2.chain_published_blocks",
                &[1, topk_blocks],
                dtype::I32,
                crate::decbuf::Fate::Overwritten,
            );
            let mut published_valid =
                published_valid.unwrap_or_else(|| Buffer::zeros(&[4], dtype::I32));
            // Mode 0: the source computes its own block set.
            // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
            let code = unsafe { ds41f_shim::candidate_chain::candidate_chain_decode(
                &scores.tensor,
                &valid_view.tensor,
                &mut published_blocks.tensor,
                &mut published_valid.tensor,
                &mut restored.tensor,
                &mut selected.tensor,
                extra_len_ptr,
                0,
                block_size as i32,
                topk_blocks as i32,
                INDEX_TOP_K as i32,
                std::ptr::null_mut(),
                0,
                stream,
            ) };
            if code != ds41f_sys::abi::status::OK {
                return Err(format!(
                    "decode i2: candidate chain (source, layer {layer}): {code}: {}",
                    last_error()
                ));
            }
            caches.shares.publish_candidates(CandidateBlocks {
                source: layer,
                ratio: source_ratio,
                block_size,
                blocks: published_blocks,
                valid_blocks: Vec::new(),
                valid_blocks_device: published_valid,
            })?;
            chain_info = Some((0, 0, 0));
        } else {
            // Mode 1: a consumer reads its source's published set, unchanged.
            let (published_blocks, published_valid, published_source, published_ratio, published_size) = {
                let cands = caches.shares.candidates_for(layer)?;
                (
                    cands.blocks.tensor,
                    cands.valid_blocks_device.tensor,
                    cands.source,
                    cands.ratio,
                    cands.block_size,
                )
            };
            if published_ratio != source_ratio || published_size != block_size {
                return Err(format!(
                    "decode i2: layer {layer} reads candidate blocks of ratio {published_ratio} \
                     / block {published_size} but its own compressed stream is ratio \
                     {source_ratio} / block {block_size}"
                ));
            }
            // The redundant-consumer elimination: these four layers add no
            // information to the step.
            //
            // The chain's `take == compact_len` short-circuit fills
            // `s_compact_idx[t] = t`, and the restore then writes
            // `restored[t] = blocks[t / block_size] * block_size + t % block_size`
            // (candidate_chain_cuda.cu, steps 5-6) -- a function of the source's
            // published block row and the index, never of this layer's scores. The
            // take is `min(compact_len, INDEX_TOP_K)` and `compact_len` is at
            // most the compact width `topk_blocks * block_size`, so a width within
            // `INDEX_TOP_K` makes the take the whole compact row on every row of
            // every step: the identity is a geometry fact, decided without a
            // read-back.
            //
            // The selection is then the source's row byte for byte. One
            // run-lifetime block holds the role `i2.chain_restored`, the source's
            // mode-0 call wrote it in this step, and `published_source == source`
            // says both layers read one `SourceState`, hence the same `valid_lens`.
            // Aliasing the block allocates nothing (the lease below is the block
            // the consumer's own call would have written) and drops four kernel
            // nodes from the step.
            //
            // Taken only in the all-step replay arm (`DS41F_REPLAY_ALL=1`) and only
            // when the role really is one run-lifetime block; otherwise the
            // consumer keeps its own call, exactly as the control does.
            let alias = replay_all_enabled()
                && consumer_selection_is_identity(topk_blocks, block_size)
                && crate::decbuf::block_cached("i2.chain_restored")
                && published_source == source;
            if !alias {
                let mut blocks_t = published_blocks;
                let mut valid_t = published_valid;
                // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
                let code = unsafe { ds41f_shim::candidate_chain::candidate_chain_decode(
                    &scores.tensor,
                    &valid_view.tensor,
                    &mut blocks_t,
                    &mut valid_t,
                    &mut restored.tensor,
                    &mut selected.tensor,
                    extra_len_ptr,
                    1,
                    block_size as i32,
                    topk_blocks as i32,
                    INDEX_TOP_K as i32,
                    std::ptr::null_mut(),
                    0,
                    stream,
                ) };
                if code != ds41f_sys::abi::status::OK {
                    return Err(format!(
                        "decode i2: candidate chain (consumer, layer {layer}): {code}: {}",
                        last_error()
                    ));
                }
            }
            chain_alias = alias;
            if alias {
                // The consumer's count, without the consumer's kernel: the chain
                // writes the same `take` into its `selected` output, and this
                // layer group reads it from there (s11's `chain_take`).
                caches.chain_take = Some(selected);
                caches.chain_take_sources.insert(layer);
            }
            // The taps' bound: the chain's count is on the device; this is the
            // capacity the selection can hold, which is what a diagnostic can say
            // without a read-back.
            valid = s_kv.min(topk_blocks * block_size).min(INDEX_TOP_K) as i32;
            // A consumer's attention reads the candidate-restricted selection the
            // chain wrote, and the count it wrote is that layer's extra length.
            rows = restored;
            caches.extra_len_from_chain = true;
            chain_info = Some((0, 0, 0));
        }
        // A candidate source keeps the dense top-k `indices` and its capacity:
        // publishing the block set is its whole job; the host chain does the same
        // (its source branch never touches `rows`).
    } else if let Some(blocks) = chain_blocks {
        let block_size = topo.candidate_block_size;
        let topk_blocks = topo.candidate_topk_blocks;
        // The scores are capacity-wide; the host chain reads one row and its own
        // length is the source page's row count (`s_kv`), not the descriptor's
        // extent.
        let score_row = scores.download_at(0, s_kv * 2)?;
        if topo.is_candidate_source(layer) {
            let block_max = model40::candidate_block_max_rows(
                &score_row,
                1,
                s_kv,
                &[s_kv as i32],
                block_size,
            )?;
            let selected = model40::candidate_block_select(&block_max, 0, topk_blocks)?;
            let kept = selected.iter().filter(|block| **block >= 0).count();
            let mut published = Buffer::host(&[1, topk_blocks], dtype::I32);
            published.upload(&i32_bytes(&selected))?;
            caches.shares.publish_candidates(CandidateBlocks {
                source: layer,
                ratio: source_ratio,
                block_size,
                blocks: published,
                valid_blocks: vec![block_max.valid_blocks[0]],
                valid_blocks_device: Buffer::zeros(&[4], dtype::I32),
            })?;
            chain_info = Some((block_max.valid_blocks[0], kept, 0));
        } else {
            let (published_blocks, published_valid, published_ratio, published_size) = {
                let cands = caches.shares.candidates_for(layer)?;
                (
                    cands.blocks.read()?,
                    cands.valid_blocks.first().copied().unwrap_or(0),
                    cands.ratio,
                    cands.block_size,
                )
            };
            if published_ratio != source_ratio || published_size != block_size {
                return Err(format!(
                    "decode i2: layer {layer} reads candidate blocks of ratio {published_ratio} \
                     / block {published_size} but its own compressed stream is ratio \
                     {source_ratio} / block {block_size}"
                ));
            }
            if published_valid <= 0 {
                return Err(format!(
                    "decode i2: layer {layer}'s candidate source published no valid block"
                ));
            }
            let block_list: Vec<i32> = published_blocks
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            if block_list.len() != topk_blocks {
                return Err(format!(
                    "decode i2: the candidate row has {} slots, expected {topk_blocks}",
                    block_list.len()
                ));
            }
            let picked = model40::candidate_token_select(
                &score_row,
                s_kv,
                s_kv as i32,
                &block_list,
                block_size,
                INDEX_TOP_K,
            )?;
            // The candidate set is a capacity, never empty at a decode position:
            // the forced last block always contributes at least one visible token.
            // An empty set would publish a row of -1 and drop every attended row.
            debug_assert!(
                picked.compact_lens > 0,
                "decode i2: layer {layer} selected an empty candidate set"
            );
            if picked.compact_lens == 0 {
                return Err(format!(
                    "decode i2: layer {layer} has an empty candidate set; a selection of -1 \
                     would drop every attended row"
                ));
            }
            valid = picked.selected as i32;
            let mut restored = Buffer::zeros(&[1, INDEX_TOP_K], dtype::I32);
            restored.upload(&i32_bytes(&picked.indices))?;
            rows = restored;
            chain_info = Some((
                published_valid,
                block_list.iter().filter(|block| **block >= 0).count(),
                picked.compact_lens,
            ));
        }
    }
    // The selection stays where the entry wrote it. The consumer (`decode_attention`)
    // hands this buffer to the sparse decode kernel, so publishing it is a move,
    // not a read-back-then-reupload: the row is 2 KB and the round trip around it
    // was one device wait per layer. `d41f_indexer`'s layout (ascending, `-1`
    // tail) is the layout the kernel masks against, so no reshape is needed.
    //
    // The valid count travels with the selection from now on: a candidate
    // consumer's row holds `compact_lens` real entries, so it can no longer be
    // derived from the page extent (the reference passes the same number as
    // `topk_lens` to the sparse kernel, `index_attn.py:467`, `:505`).
    scratch.insert("index_scores", scores);
    if caches.shares.is_index_source(layer) {
        caches.shares.publish_topk_valid(TopkRows { source: layer, rows }, valid)?;
    }
    if verbose {
        if chain_alias {
            println!(
                "DECODE40-INDEXER layer={layer} source={source} rows={s_kv} ratio={source_ratio} \
                 selected={valid} top_k={INDEX_TOP_K} selection=candidate-alias \
                 blocks={} kept={}", topo.candidate_topk_blocks, topo.candidate_topk_blocks
            );
        } else {
            match chain_info {
                Some((blocks, kept, compact_lens)) if compact_lens > 0 => println!(
                    "DECODE40-INDEXER layer={layer} source={source} rows={s_kv} ratio={source_ratio} \
                     selected={valid} top_k={INDEX_TOP_K} selection=candidate blocks={blocks} \
                     kept={kept} compact_lens={compact_lens}"
                ),
                Some((blocks, kept, _)) => println!(
                    "DECODE40-INDEXER layer={layer} source={source} rows={s_kv} ratio={source_ratio} \
                     selected={valid} top_k={INDEX_TOP_K} selection=candidate-source blocks={blocks} \
                     kept={kept}"
                ),
                None => println!(
                    "DECODE40-INDEXER layer={layer} source={source} rows={s_kv} ratio={source_ratio} \
                     selected={valid} top_k={INDEX_TOP_K} selection=dense (block bound not binding)"
                ),
            }
        }
    }
    Ok(Taps::new())
}

/// How many candidate blocks this layer's context produces, or `None` when the
/// layer is not in the chain.
///
/// The checks are the reference's own config preconditions, reported as errors
/// because a wrong topology has no defined selection: the block width is 8 or 16
/// (`candidate_blocks.py:38`, `:97`; `index_attn.py:104`), `candidate_topk_blocks`
/// is a positive multiple of 4 (`index_attn.py:105`; `cross_layer.py:221` also
/// requires 8), and a consumer's compression ratio equals the candidate source's
/// (`cross_layer.py:230-232`). A context that needs more blocks than the bound is
/// **not** an error: that is the chain's job (`index_attn.py:213-226`).
fn candidate_chain_blocks(
    topo: &Topology,
    layer: usize,
    ratio: usize,
    s_kv: usize,
) -> Result<Option<usize>, String> {
    if !topo.is_candidate_source(layer) && !topo.is_candidate_consumer(layer) {
        return Ok(None);
    }
    let block_size = topo.candidate_block_size;
    if block_size != 8 && block_size != 16 {
        return Err(format!(
            "decode i2: candidate_block_size is {block_size}; the chain's entries are defined \
             for 8 or 16 (candidate_blocks.py:38, :97)"
        ));
    }
    let topk_blocks = topo.candidate_topk_blocks;
    if topk_blocks == 0 || topk_blocks % 4 != 0 {
        return Err(format!(
            "decode i2: candidate_topk_blocks is {topk_blocks}; the reference requires a positive \
             multiple of 4 (index_attn.py:105)"
        ));
    }
    let source = topo.candidate_source.expect("the layer is in the chain only with a source");
    let source_ratio = topo.compress_ratios.get(source).copied().unwrap_or(0);
    if source_ratio == 0 || ratio != source_ratio {
        return Err(format!(
            "decode i2: layer {layer} compresses at ratio {ratio} but the candidate source \
             {source} is ratio {source_ratio}; the shared blocks would not be the same compressed \
             stream (cross_layer.py:230-232)"
        ));
    }
    Ok(Some(s_kv.div_ceil(block_size)))
}

/// The candidate chain's valid-row scalar: the causal end the chain's consumer
/// entries take as `valid_lens`, as a run-lifetime device `i32`.
///
/// The chain's `s_kv` is the score matrix's row stride (the capacity), so the
/// step's true length lives only in this scalar, exactly as it does for the
/// indexer's own bounds. One statement for both arms: the eager step passes the
/// source's row count, and the replay arm's restage calls it with the
/// position-derived one (WP5-h).
fn stage_chain_valid_lens(s_kv: usize) -> Result<layer0::Buffer, String> {
    let valid_bytes = i32_bytes(&[s_kv as i32]);
    let store =
        layer0::Buffer::persistent_buffer("chain_valid_lens", dtype::I32, 1 << 12, &valid_bytes)?;
    Ok(layer0::Buffer::reinterpreted_at(store, 0, &[1], &[1]))
}

/// The bytes [`stage_chain_valid_lens`] writes: `s_kv` as one little-endian i32.
///
/// Split out so a test can pin that the scalar follows the position without a
/// device upload, and so the restage and the eager step cannot encode it two
/// different ways.
fn chain_valid_bytes(s_kv: usize) -> Vec<u8> {
    i32_bytes(&[s_kv as i32])
}

/// Whether the candidate chain binds on this layer: the layer is in the chain,
/// the device chain is on, and the source publishes more blocks than the bound
/// (below it the reference's shortcut is the whole visible prefix and no chain
/// entry runs).
///
/// The restage pass asks this with the step's source row count, so a step whose
/// graph holds no chain node stages no chain page.
fn chain_binds(topo: &Topology, layer: usize, ratio: usize, s_kv: usize) -> Result<bool, String> {
    if !device_chain_enabled() {
        return Ok(false);
    }
    let blocks = candidate_chain_blocks(topo, layer, ratio, s_kv)?;
    Ok(blocks.is_some_and(|blocks| blocks > topo.candidate_topk_blocks))
}

/// Whether the candidate chain runs its device body.
///
/// `DS41F_CANDIDATE_CHAIN_DEVICE=0` is the same-binary host-chain control. The
/// host chain reads the score row back, so it cannot run inside a fork's lane; the
/// decode step refuses the combination rather than letting the lane's kernel-only
/// rule fire on the read-back.
fn device_chain_enabled() -> bool {
    !matches!(
        std::env::var("DS41F_CANDIDATE_CHAIN_DEVICE").ok().as_deref(),
        Some("0") | Some("false")
    )
}

/// Whether a consumer's token selection is the identity map of its source's
/// published blocks, so the consumer's chain call cannot change the step.
///
/// The chain takes its `take == compact_len` short-circuit whenever the compact
/// row is no wider than `top_k`, which fills `compact_idx[t] = t` and restores
/// `blocks[t / block_size] * block_size + t % block_size`: the source's row and
/// the index, no score of the consumer's own. `compact_len` is at most the
/// compact width `topk_blocks * block_size` and every caller passes
/// `top_k = INDEX_TOP_K`, so this bound is the whole condition and the host can
/// decide it without a read-back. Above it the take is the token top-k itself,
/// which reads the consumer's scores, and the consumer must keep its own call.
fn consumer_selection_is_identity(topk_blocks: usize, block_size: usize) -> bool {
    topk_blocks * block_size <= INDEX_TOP_K
}

/// Runs the decode token through every layer, in the prompt's own step order.
#[allow(clippy::too_many_arguments)]
fn walk_decode(
    geo: &Geo,
    topo: &Topology,
    ids: &[usize],
    weights: &mut Weights,
    caches: &mut DecodeCaches,
    sink: &mut TapSink,
    tap_layers: &TapLayers,
    verbose: bool,
    write_taps: bool,
    // False for the capture probe: the graph the item describes holds the forty
    // layers and stops before the model tail, because the reference keeps its head
    // and its argmax outside the graph. A captured arm that included them would be
    // a different graph from the one the item is about.
    with_tail: bool,
    // Whether the tail reads the logits row back to the host. `true` is every arm
    // whose product is the row (the traced single-step driver, the replay
    // comparison, the prompt forward); `false` is the delivered decode arm,
    // where `d41f_top2_row` computes the five scalars where the row is.
    read_logits_row: bool,
    // The step's operand scratch. The caller owns it because the captured arm's
    // tail runs after the capture: the names in this map are the buffers the walk
    // wrote, and the replay's launch wrote the same addresses, so the tail reads
    // the replayed values only if it is handed the same map.
    scratch: &mut Scratch,
    // The step's second lane, when the fork is on. `None` is the delivered
    // single-lane step: no lane is entered, no event is recorded, and every step
    // runs on the stream it always ran on.
    lane: Option<&DecodeLane>,
) -> Result<DecodeOutcome, String> {
    let native_mhc = native_mhc_decode::admit(crate::cudamem::capture_active() && !crate::cudamem::torch_model_capture_active())?;
    let layer_count = topo.layers;
    let mut mhc_walk = if native_mhc { Some(model40::mhc_boundary::Walk::decode(layer_count)) } else { None };
    let position = caches.position;
    let retain_decode_inputs=first_decode_inputs::requested()?;
    let retain_decode_mhc=first_decode_mhc::requested()?;
    if retain_decode_mhc && !write_taps {return Err("first decode mHC requires the replay CPU tap path".into());}
    if !retain_decode_inputs.taps().is_empty() && !write_taps {return Err("first decode inputs require the replay CPU tap path".into());}
    // The two position scalars are the step's, not a layer's: upload them once
    // here so all forty attention layers and every indexer layer read the same
    // standing buffers, and the capture records one H2D node per buffer instead
    // of one per layer.
    stage_step_scalars(position)?;
    if let Some(swa) = &mut caches.native_swa_index {
        swa.stage(&[(caches.state_id, position)], &caches.swa_geo)?;
        swa.expand()?;
    }
    // The decode step's MoE handle is the engine's 1024-token view only on the
    // engine-lifetime path. This is the plan's "capacity is the engine maximum,
    // the step passes the logical count" path: the kernel's 1024-token JIT
    // variant is the one this benchmark's engine was built for, and keeping it
    // across steps means no decode step pays a new compile. The prompt forward
    // keeps its own (smaller) view so the prefill does not compile a 1024-token
    // kernel for a 512-token workload. Off (the default) is the pre-B2 path: one
    // token's view, over the session the prompt forward opened.
    let view = if layer0::session_lifetime_enabled() {
        layer0::ENGINE_MAX_TOKENS
    } else {
        ids[position..=position].len()
    };
    weights.set_forward_capacity(view);
    // One decode step is one forward: the indexers publish this step's
    // selection and the consumers read it. Without this, the second step would
    // either be refused by the publish-twice guard or, worse, read the previous
    // step's top-k.
    caches.shares.begin_step();
    let mut steps_ok: Vec<String> = Vec::new();
    let scopes = topo.scopes();
    let input = model40::residual_input(weights, &ids[position..=position], geo.vocab, geo.hidden)?;
    let mut tail_norm: Option<Vec<u8>> = None;
    let mut logits: Option<Vec<u8>> = None;
    let mut top2: Option<ds41f_shim::top2::Top2Row> = None;
    let mut layers: Vec<DecodedLayer> = Vec::with_capacity(layer_count);
    let mut attention: Vec<Value> = Vec::new();
    let mut compressor_steps: Vec<Value> = Vec::new();
    // The fork's state across the step loop. The four points land in three
    // different iterations (s10 records, i1/i2 run in the lane, s11 joins), so the
    // lane scope and the two staged operand sets are kept here: the loop is one
    // layer's walk, and the lane's work for a layer ends before the next layer's
    // fork is recorded.
    let mut lane_scope: Option<LaneScope> = None;
    let mut pack_stage: Option<PackStage> = None;
    let mut select_stage: Option<SelectStage> = None;
    // Where the four points are engaged. The fork is the recorded step's: a graph
    // is what turns two branches into two edges with no order between them, and the
    // eager arm is the bitwise reference the captured arm is compared with, so it
    // stays single-lane by construction. The *staging* below runs either way,
    // because its buffers (the selection row and the chain's valid row) have to
    // exist before the recording starts: a first-use allocation inside a capture is
    // refused by the driver, and the pool's slots are keyed by the line that asks,
    // so the eager steps are what warm them.
    let fork_engaged = lane.is_some() && crate::cudamem::capture_active();

    for layer in 0..layer_count {
        weights.set_layer(layer);
        let mhc_plan = match mhc_walk.as_mut() {
            Some(walk) => walk.begin(layer,topo.engram.contains(&layer),topo.engram.contains(&(layer+1)))?,
            None => model40::mhc_boundary::Plan { native_input:false, defer_tail:false },
        };
        if mhc_plan.native_input {
            let _scope=crate::allocpool::enter_step("mhc_cross_layer");
            layer0::mega_mhc_attn_execute_decode(geo,weights,scratch,write_taps)?;
        }
        // Whether this layer has the two indexer steps the fork runs on the lane.
        // The table decides (the index source layers), so a layer without them
        // takes no part of the fork and its s10 is an ordinary step.
        let laned_layer = lane.is_some()
            && model40::layer_steps(layer, &scopes)
                .iter()
                .any(|step| step.id == "i1_indexer_qk_pack");
        let (mut produced, mut ran) = model40::seeds(layer, &scopes);
        let mut layer_taps = Taps::new();
        if layer == 0 {
            layer_taps.push(Tap {
                name: input.name,
                shape: input.shape.clone(),
                dtype: input.dtype,
                bytes: input.bytes.clone(),
            });
        } else if write_taps {
            // The layer input is the boundary's device hand-off; the only consumer
            // of its bytes is the tap record, so a run that does not record taps
            // does not read it back. `t00_residual_in` for layer 0 is the
            // embedding row, which is host data already.
            let raw = scratch
                .get("layer_input_attn")
                .ok_or_else(|| format!("decode layer {layer:02}: the boundary left no layer input"))?
                .download()?;
            layer_taps.push(layer_input_tap(&raw, geo.hidden));
        }
        if verbose {
            println!("DECODE40 RUN layer={layer:02} input ok");
        }
        for step in model40::layer_steps(layer, &scopes) {
            if step.id == "s0_input" {
                for name in step.taps {
                    produced.push(name);
                }
                ran.push(step.id);
                steps_ok.push(format!("L{layer:02}:{}", step.id));
                continue;
            }
            // The decode walk's fixed address surface. The capture's upload
            // destinations are the buffers this step allocates, so with the
            // position table on they are keyed by `(step, call site, hit)` and
            // are the same in every step's run of the step, not a function of
            // the history the preceding steps left in the pool. `DS41F_DECODE_SLOTS=0`
            // keeps the pre-item path and is the A/B control; the prefill's own
            // table is a separate switch so the two arms share it.
            //
            // The tail is deliberately outside: `s21_lm_head`'s logits row is a
            // per-call destination the host reads, and the reference keeps its
            // head and sampler outside its graph. The captured region ends before
            // the tail for the same reason.
            let _decode_step_scope = if crate::allocpool::decode_slots_enabled() {
                Some(crate::allocpool::enter_step(step.id))
            } else {
                None
            };
            if let Err(refusal) = layer0::classify(step, &produced, &ran) {
                return Err(format!(
                    "decode layer {layer:02} step {} is not reachable: {}: {}",
                    step.id, refusal.kind, refusal.reason
                ));
            }
            // Point 1 of the fork, and the staging that has to precede it.
            //
            // s10 is the first of the three rows that depend only on s9, and the
            // event recorded here is what says "everything up to s9 is queued".
            // The staging is on this lane and *before* the record on purpose: the
            // two indexer steps run on the second lane, which is kernel-only, so
            // every host operand they read is put where they read it here - on the
            // stream that is ordered with s9 - and the lane's kernels are then
            // ordered after all of it by the wait at point 2.
            if step.id == "s10_q_b_proj" {
                if let Some(lane) = lane {
                    if laned_layer {
                        let (pack, select) = stage_indexer_lane(geo, topo, caches, layer)?;
                        pack_stage = Some(pack);
                        select_stage = Some(select);
                        if fork_engaged {
                            lane.fork()?;
                        }
                    }
                }
            }
            let result: Result<Option<Taps>, String> = match step.id {
                "s19_tail_post_mix" if mhc_plan.defer_tail => Ok(Some(Taps::new())),
                "s2a_hc_prenorm" | "s2b_hc_mix_reduce" if mhc_plan.native_input => Ok(Some(Taps::new())),
                "s2c_hc_split_sinkhorn" if mhc_plan.native_input => layer0::mega_mhc_attn_coeff_taps(1,scratch,write_taps).map(Some),
                "s15_mhc_post_pre" if native_mhc => layer0::mega_mhc_ffn_execute_decode(geo,weights,scratch,write_taps).map(Some),
                "s7_kv_norm_rope" => {
                    decode_kv_step(geo, weights, scratch, caches, write_taps).map(Some)
                }
                "s11_attention" => {
                    // Points 3 and 4, and they have to come before the attention
                    // call: s11 reads the selection i2 published, so the primary
                    // lane waits for the lane's event here, and the lane's scope
                    // (kernel-only, and the lane installed) closes first.
                    if let Some(lane) = lane {
                        if lane_scope.is_some() {
                            debug_assert!(fork_engaged, "a lane scope exists only in a capture");
                            lane.record_back()?;
                            lane_scope = None;
                            lane.join_back()?;
                        }
                    }
                    let taps = decode_attention(geo, weights, scratch, caches, verbose)?;
                    let ratio = geo.ratio(layer);
                    let region = caches.swa_geo.region(layer, caches.boundary);
                    let window = (position + 1).min(geo.window);
                    if ratio >= 1 {
                        let source = caches.shares.kv_source_for(layer).unwrap_or(layer);
                        let rows = caches.sources.get(&source).map_or(0, |s| s.rows);
                        attention.push(json!({
                            "layer": layer,
                            "kv_source": source,
                            "ratio": ratio,
                            "rows": rows,
                            // The number of compressed rows this step's attention
                            // can actually name: the length the selection was
                            // published with (`topk_lens`), which is the page
                            // extent capped by the top-k width on a dense source
                            // and `compact_lens` on a candidate consumer. `rows`
                            // is the page's extent; the two differ from layer 24
                            // on at the 512-token blocker (505 vs 513). One rank's
                            // value differs from another's only if the state
                            // diverged.
                            "extra_valid": caches
                                .shares
                                .topk_valid_for(layer)
                                .unwrap_or_else(|_| rows.min(INDEX_TOP_K) as i32),
                            "window": window,
                            "region": region.word(),
                        }));
                    } else {
                        attention.push(json!({
                            "layer": layer,
                            "kv_source": Value::Null,
                            "ratio": 0,
                            "rows": 0,
                            "window": window,
                            "region": region.word(),
                        }));
                    }
                    Ok(Some(taps))
                }
                "c1_compress_kv" | "c1b_compress_kv_ratio1" => {
                    decode_compressor(geo, weights, scratch, caches, verbose)?;
                    let source = layer;
                    let state = caches.sources.get(&source);
                    compressor_steps.push(json!({
                        "layer": layer,
                        "ratio": geo.ratio(layer),
                        "rows": state.map_or(0, |s| s.rows),
                        "page": state.map_or(0, |s| s.page.page),
                        "block_stride": state.map_or(0, |s| s.page.block_stride),
                    }));
                    Ok(Some(Taps::new()))
                }
                "i1_indexer_qk_pack" if fork_engaged => {
                    let lane = lane.expect("the guard just matched");
                    // Point 2: the lane is installed and waits on the fork point
                    // before i1 runs. The scope stays open through i2 and is
                    // closed before s11 (points 3 and 4).
                    let scope = lane.enter()?;
                    lane.join_forward()?;
                    lane_scope = Some(scope);
                    decode_indexer_pack(geo, weights, scratch, caches, pack_stage.take())
                        .map(Some)
                }
                "i1_indexer_qk_pack" => {
                    // The fork is not engaged (an eager step, or no lane): the step
                    // still takes the staged operands when the lane exists, so the
                    // two arms allocate at the same lines and read the same bytes.
                    decode_indexer_pack(geo, weights, scratch, caches, pack_stage.take())
                        .map(Some)
                }
                "i2_indexer_select" => {
                    decode_indexer_select(
                        geo,
                        weights,
                        scratch,
                        caches,
                        topo,
                        verbose,
                        select_stage.take(),
                    )
                    .map(Some)
                }
                "e1_engram_hash" => decode_engram_hash(layer, ids, position, scratch)
                    .map(Some),
                // The decode entry already applies the selection to every
                // compressed layer's s11, so the prompt table's reruns have no
                // second job here. They are marked run so the dataflow stays
                // complete, and named in the report as skipped by construction.
                "i3_indexer_sparse_attn" | "c2_shared_kv_attn" => Ok(None),
                // The candidate chain runs at the end of i2 (one `publish_topk`
                // per index source per step, and the chain needs the scores i2
                // wrote), so the tableau's two rows have no second job in the
                // decode walk. They stay named so the dataflow is complete:
                // prefill dispatches the same two scopes to `cand1_step` /
                // `cand2_step` (`model40.rs:execute_row`).
                "cand1_select_blocks" | "cand2_topk_in_candidates" => Ok(None),
                // The routed MoE is the decode walk's only cross-rank
                // collective. Two markers bracket it, so a rank killed inside a
                // hung dispatch says which layer it entered and whether the
                // kernel returned: the step after the last BEGIN and the step
                // before the next layer's marker are the interval in question.
                // Gated on an EP world, so a single-rank run's log keeps its
                // old shape and the two runs stay comparable line for line.
                "s18_moe" if weights.ep().is_some() => {
                    let ep = weights.ep().expect("the guard just matched");
                    println!(
                        "DECODE40-MOE-BEGIN layer={layer:02} position={position} rank={}/{}",
                        ep.rank, ep.world
                    );
                    let produced = model40::execute_row(
                        step,
                        geo,
                        1,
                        ids,
                        weights,
                        &layer_taps,
                        None,
                        scratch,
                        &mut caches.shares,
                        write_taps,
                        // The decode walk now hands operands over as the buffers
                        // the entries wrote, like the prompt forward. The tap form
                        // was the last per-step host round trip in the step.
                        Handoff::Scratch,
                    );
                    match &produced {
                        Ok(_) => println!(
                            "DECODE40-MOE-END layer={layer:02} position={position} rank={}/{}",
                            ep.rank, ep.world
                        ),
                        Err(_) => println!(
                            "DECODE40-MOE-FAILED layer={layer:02} position={position} rank={}/{}",
                            ep.rank, ep.world
                        ),
                    }
                    produced.map(Some)
                }
                _ => model40::execute_row(
                    step,
                    geo,
                    1,
                    ids,
                    weights,
                    &layer_taps,
                    None,
                    scratch,
                    &mut caches.shares,
                    write_taps,
                    Handoff::Scratch,
                )
                .map(Some),
            };
            match result {
                Ok(Some(mut produced_taps)) => {
                    let trace_scratch =
                        (step.id != "s19_tail_post_mix" || !mhc_plan.defer_tail).then_some(&*scratch);
                    decode_batch_trace::record(layer, step.id, trace_scratch)?;
                    if graph_first_diff::enabled() && crate::cudamem::torch_model_capture_active() {
                        graph_first_diff::observe(layer,step.id,scratch)?;
                    }
                    for tap in produced_taps.0.drain(..) {
                        model40::emit_layer_tap(sink, &tap, layer, layer_count, tap_layers)?;
                        layer_taps.push(tap);
                    }
                    for name in step.taps {
                        produced.push(name);
                    }
                    ran.push(step.id);
                    steps_ok.push(format!("L{layer:02}:{}", step.id));
                }
                Ok(None) => {
                    ran.push(step.id);
                    steps_ok.push(format!("L{layer:02}:{} (decode entry already applied)", step.id));
                }
                Err(err) => {
                    return Err(format!("decode layer {layer:02} step {}: {err}", step.id));
                }
            }
        }
        if let Some(walk)=mhc_walk.as_mut() {walk.finish(layer)?;}
        let mut row = BTreeMap::new();
        for name in PrefillCapture::LAYER_TAPS {
            if let Some(bytes) = tap_bytes(&layer_taps, name) {
                row.insert(name, bytes.to_vec());
            }
        }
        for &name in retain_decode_inputs.taps() {
            let bytes = tap_bytes(&layer_taps, name)
                .ok_or_else(|| format!("Missing existing CPU replay input L{layer:02}_{name}"))?;
            row.insert(name, bytes.to_vec());
        }
        if retain_decode_mhc {
            for name in first_decode_mhc::MHC_TAPS {
                let bytes=tap_bytes(&layer_taps,name).ok_or_else(||format!("Missing existing CPU replay mHC L{layer:02}_{name}"))?;
                row.insert(name,bytes.to_vec());
            }
        }
        layers.push(DecodedLayer { taps: row });
        if layer + 1 == layer_count && with_tail {
            let product = run_decode_tail(
                geo,
                weights,
                scratch,
                sink,
                tap_layers,
                layer,
                layer_count,
                read_logits_row,
            )?;
            steps_ok.extend(product.steps);
            tail_norm = product.tail_norm;
            logits = product.logits;
            top2 = product.top2;
        } else if layer < layer_count - 1 && !mhc_plan.defer_tail {
            model40::hand_off(scratch)?;
        }
    }
    if let Some(walk)=mhc_walk.as_ref() {walk.complete()?;}
    // The phase check. A layer that forked and never joined would leave the lane's
    // work unaccounted for, and the next layer's fork would be recorded on top of
    // it; this is what makes a deleted join a refusal instead of a step that reads
    // the previous layer's selection. Also run at the end of the capture body, so a
    // recording that ends with an open fork says so before the driver is asked to
    // close it.
    if let Some(lane) = lane {
        lane.assert_joined("the decode step")?;
    }
    Ok(DecodeOutcome {
        layers,
        steps_ok,
        tail_norm,
        logits,
        top2,
        attention,
        compressor_steps,
    })
}

/// What the model tail produced: the rows the walk reports as the step's product.
struct TailProduct {
    steps: Vec<String>,
    tail_norm: Option<Vec<u8>>,
    logits: Option<Vec<u8>>,
    top2: Option<ds41f_shim::top2::Top2Row>,
}

/// Runs the model tail, `s20_out_norm` then `s21_lm_head`, on the buffers the
/// last layer left in `scratch`.
///
/// The tail is outside every captured region, in both arms: `s21_lm_head`'s
/// logits row is a per-call destination the host reads, and the reference keeps
/// its head and its sampler outside its graph. The eager step therefore runs it
/// at the end of its walk (the `with_tail` arm above), and `--graph replay` runs
/// it here, after the one replay launch, on the buffers that launch wrote. That
/// is why the caller owns `scratch`: the names in it are the walk's buffers, and
/// the replay wrote the same addresses.
///
/// The scope is the tail, not the walk: `s21_lm_head` is the only step that
/// consults `read_logits_row`, and the flag is restored on the way out so a later
/// walk in this process is not silently handed the previous arm.
#[allow(clippy::too_many_arguments)]
fn run_decode_tail(
    geo: &Geo,
    weights: &mut Weights,
    scratch: &mut Scratch,
    sink: &mut TapSink,
    tap_layers: &TapLayers,
    layer: usize,
    layer_count: usize,
    read_logits_row: bool,
) -> Result<TailProduct, String> {
    let mut steps: Vec<String> = Vec::new();
    // The tail's own taps. `s21_lm_head` reads `t13_out_norm` as host bytes and
    // the logits read-back is the one copy the reference also makes (outside a
    // graph); `s20` reads the device buffer in scratch and only widens for the tap.
    let mut taps = Taps::new();
    let _logits_scope = layer0::LogitsRowScope::enter(read_logits_row);
    for step in model40::tail_steps() {
        let mut produced_taps =
            layer0::execute(step, geo, 1, weights, &taps, None, scratch, true, Handoff::Scratch)
                .map_err(|err| format!("decode tail {}: {err}", step.id))?;
        decode_batch_trace::record(layer, step.id, Some(scratch))?;
        for tap in produced_taps.0.drain(..) {
            model40::emit_layer_tap(sink, &tap, layer, layer_count, tap_layers)?;
            sink.emit(&tap, "M_")?;
            taps.push(tap);
        }
        steps.push(step.id.to_string());
    }
    let tail_norm = tap_bytes(&taps, "t13_out_norm").map(|b| b.to_vec());
    let logits = tap_bytes(&taps, "t14_logits").map(|b| b.to_vec());
    // 7C-4: the row-less arm's product travels two ways - as `t14_top2` on an arm
    // that writes taps, and in `Scratch` on every arm. Prefer the tap and fall
    // back to the scratch block; `t14_logits` stays the *bytes* channel above, so
    // a step that read the row and one that did not are read the same way here.
    let top2 = match tap_bytes(&taps, "t14_top2") {
        Some(words) => Some(ds41f_shim::top2::Top2Row::parse(words)?),
        None => match scratch.get(layer0::TOP2_ROW_SCRATCH) {
            Some(scalars) => {
                // The five words the entry wrote, already on the host: the
                // read-back itself is the one 20-byte copy in
                // `layer0::top2_row_entry`, recorded there so the step's D2H table
                // names the logits decision rather than this parse.
                Some(ds41f_shim::top2::Top2Row::parse(&scalars.download()?)?)
            }
            None => None,
        },
    };
    Ok(TailProduct { steps, tail_norm, logits, top2 })
}

/// Completes the host mirror of the compressor's pre-RoPE rows after a replay.
///
/// The eager walk appends `CompressedRows::pre_rope` as host bytes. Inside a
/// capture the host cannot observe them, so the captured step writes the rows
/// into the source's run-lifetime device buffer (`pre_rope_device`, the view the
/// captured indexer reads) and leaves `state.pre_rope` as the prompt left it —
/// while `state.rows` and `state.positions` are advanced by the handler. That is
/// the state sync the captured tail names as the replay path's job
/// (`layer0::decode_compress_rows`). A replay arm then continues eagerly, and the
/// next eager step's indexer uploads the host mirror, so the rows the replay
/// wrote are read back here and appended. The producer is the same entry call on
/// both arms (`compressor_pre_rope_device_into` under `DS41F_REF_ARITH=1`), so
/// these are the bytes the eager walk would have appended.
///
/// Returns how many rows were read back (0 when nothing is missing).
fn sync_pre_rope_after_replay(caches: &mut DecodeCaches) -> Result<usize, String> {
    let row_bytes = KV_HEAD_DIM * 2;
    let mut read = 0usize;
    for state in caches.sources.values_mut() {
        let have = state.pre_rope.len() / row_bytes;
        if have >= state.rows {
            continue;
        }
        let missing = state.rows - have;
        let bytes = state
            .pre_rope_device
            .download_at(have * row_bytes, missing * row_bytes)
            .map_err(|err| format!("decode: reading the replay's pre-RoPE rows back: {err}"))?;
        state.pre_rope.extend_from_slice(&bytes);
        read += missing;
    }
    Ok(read)
}

// ---------------------------------------------------------------------------
// the comparison
// ---------------------------------------------------------------------------

fn bit_diff(a: &[u8], b: &[u8]) -> (usize, Option<usize>) {
    let total = a.len().min(b.len());
    let mut diff = 0usize;
    let mut first = None;
    for i in 0..total {
        if a[i] != b[i] {
            diff += 1;
            if first.is_none() {
                first = Some(i);
            }
        }
    }
    let extra = a.len().abs_diff(b.len());
    (diff + extra, first)
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[derive(Debug, Clone, Copy)]
struct F32Diff {
    bytes: usize,
    byte_diff: usize,
    max_abs: f64,
    max_rel: f64,
    l2_rel: f64,
}

fn compare_f32(a: &[u8], b: &[u8]) -> F32Diff {
    let (byte_diff, _) = bit_diff(a, b);
    let av = f32_values(a);
    let bv = f32_values(b);
    let mut max_abs = 0f64;
    let mut max_rel = 0f64;
    let mut num = 0f64;
    let mut den = 0f64;
    for (x, y) in av.iter().zip(bv.iter()) {
        let (x, y) = (*x as f64, *y as f64);
        let d = (x - y).abs();
        max_abs = max_abs.max(d);
        let scale = x.abs().max(y.abs());
        if scale > 0.0 {
            max_rel = max_rel.max(d / scale);
        }
        num += d * d;
        den += y * y;
    }
    F32Diff {
        bytes: a.len().min(b.len()),
        byte_diff,
        max_abs,
        max_rel,
        l2_rel: if den > 0.0 { (num / den).sqrt() } else { 0.0 },
    }
}

fn top1(bytes: &[u8]) -> usize {
    let values = f32_values(bytes);
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (i, v) in values.iter().enumerate() {
        if *v > best_value {
            best_value = *v;
            best = i;
        }
    }
    best
}

/// The comparison the acceptance is judged on: every layer's row and the tail.
fn compare(prefill: &PrefillCapture, decoded: &DecodeOutcome) -> Result<Value, String> {
    let total = prefill.n;
    let position = prefill.position;
    let mut table = Vec::with_capacity(decoded.layers.len());
    let mut first_divergence: Option<Value> = None;
    for (layer, row) in decoded.layers.iter().enumerate() {
        let mut cells = serde_json::Map::new();
        let mut line = String::new();
        let mut any = false;
        if let Some(prompt) = prefill.layers.get(&layer) {
            for name in PrefillCapture::LAYER_TAPS {
                let (Some(a), Some(b)) = (prompt.get(name), row.taps.get(name)) else {
                    continue;
                };
                let (diff, first) = bit_diff(a, b);
                let cell = if name == "t09_context" {
                    json!({"bytes": a.len(), "byte_diff": diff, "first_diff": first})
                } else {
                    let c = compare_f32(a, b);
                    json!({
                        "bytes": c.bytes,
                        "byte_diff": c.byte_diff,
                        "max_abs": c.max_abs,
                        "max_rel": c.max_rel,
                        "l2_rel": c.l2_rel,
                        "first_diff": first,
                    })
                };
                if diff != 0 {
                    any = true;
                    if first_divergence.is_none() {
                        first_divergence = Some(json!({"layer": layer, "tap": name, "byte_diff": diff}));
                    }
                    line.push_str(&format!(" {name}={diff}"));
                }
                cells.insert(name.to_string(), cell);
            }
        }
        table.push(json!({"layer": layer, "diverged": any, "taps": cells}));
        if any {
            println!("DECODE40-LAYER layer={layer:02} diverged{line}");
        } else {
            println!("DECODE40-LAYER layer={layer:02} same");
        }
    }
    // The tail: the final norm and the logits row.
    let out_norm = match (prefill.out_norm.as_ref(), decoded.tail_norm.as_ref()) {
        (Some(a), Some(b)) => {
            if total == 0 || a.len() % total != 0 {
                return Err(format!(
                    "compare: the prompt's t13 is {} bytes for {total} rows",
                    a.len()
                ));
            }
            let width = a.len() / total;
            let row = &a[position * width..(position + 1) * width];
            Some(compare_f32(row, b))
        }
        _ => None,
    };
    // The comparison is defined on the row's **bytes**, so it is one of the two
    // consumers that outlast the row-less prompt arm: this forward runs with
    // `DS41F_LOGITS_FULL=1` (see `run_decode`). If it ever does not, the failure
    // names the switch instead of reading as a capture bug.
    let prompt_logits = prefill.logits.as_ref().ok_or(
        "compare: the prompt forward wrote no t14_logits (the comparison needs the prompt's \
         bytes; it runs with DS41F_LOGITS_FULL=1, and DS41F_PREFILL_TOP2 moves the \
         prompt's product to t14_top2 when that is unset)",
    )?;
    if total == 0 || prompt_logits.len() % total != 0 {
        return Err(format!(
            "compare: the prompt's logits are {} bytes for {total} rows",
            prompt_logits.len()
        ));
    }
    let row_bytes = prompt_logits.len() / total;
    let prompt_row = &prompt_logits[position * row_bytes..(position + 1) * row_bytes];
    // The step's row is read under `DS41F_LOGITS_ROW=1` (`read_logits_row`) or
    // when `DS41F_DEVICE_TOP2=0` selects the host scan; with the delivered arms
    // both defaults are off, so the step's product is the five words and this line
    // is the one that must not guess.
    let decode_row = decoded.logits.as_ref().ok_or(
        "compare: the decode step wrote no t14_logits (this arm needs the row: \
         DS41F_LOGITS_ROW=1 reads it, DS41F_DEVICE_TOP2=0 computes the host scan)",
    )?;
    if decode_row.len() != row_bytes {
        return Err(format!(
            "compare: the decode's logits are {} bytes, expected {row_bytes}",
            decode_row.len()
        ));
    }
    let logits = compare_f32(prompt_row, decode_row);
    let prompt_top1 = top1(prompt_row);
    let decode_top1 = top1(decode_row);
    let identical = first_divergence.is_none()
        && out_norm.map_or(true, |d| d.byte_diff == 0)
        && logits.byte_diff == 0;
    println!(
        "DECODE40-TAIL norm_byte_diff={} norm_max_abs={:.6e}",
        out_norm.map_or(0, |d| d.byte_diff),
        out_norm.map_or(0.0, |d| d.max_abs)
    );
    println!(
        "DECODE40-LOGITS position={position} bytes={} byte_diff={} max_abs={:.6e} \
         max_rel={:.6e} l2_rel={:.6e} top1_prompt={prompt_top1} top1_decode={decode_top1} \
         top1_equal={}",
        logits.bytes, logits.byte_diff, logits.max_abs, logits.max_rel, logits.l2_rel,
        prompt_top1 == decode_top1
    );
    Ok(json!({
        "position": position,
        "prompt_tokens": total,
        "layers": decoded.layers.len(),
        "first_divergence": first_divergence,
        "layer_table": table,
        "tail_norm": out_norm.map(|d| json!({
            "bytes": d.bytes,
            "byte_diff": d.byte_diff,
            "max_abs": d.max_abs,
            "l2_rel": d.l2_rel,
        })),
        "logits": {
            "bytes": logits.bytes,
            "byte_diff": logits.byte_diff,
            "max_abs": logits.max_abs,
            "max_rel": logits.max_rel,
            "l2_rel": logits.l2_rel,
            "top1_prompt": prompt_top1,
            "top1_decode": decode_top1,
            "top1_equal": prompt_top1 == decode_top1,
        },
        "bit_identical": identical,
    }))
}

// ---------------------------------------------------------------------------
// entry point
// ---------------------------------------------------------------------------

/// The device admission of a walk on this rank's (already selected) device: this build's CUDA
/// memory backend, one allocation, and the vendor device path. It does not set the buffer mode;
/// [`model40::init_device`] does, once the checkpoint's tensor map is open.
pub(crate) fn device_admission() -> Result<(), String> {
    // A device build posts its own gate here, before the first allocation.
    crate::cudamem::install_default();
    if crate::cudamem::backend() != "cuda" {
        return Err(
            "decode: this walk needs device buffers and this build has no CUDA memory backend \
             (no cudaMalloc); rebuild with --features cuda-mem and --features cuda-ops against a \
             host with libcudart"
                .to_string(),
        );
    }
    crate::cudamem::alloc(64)
        .and_then(|ptr| crate::cudamem::free(ptr))
        .map_err(|err| format!("decode: the device could not allocate: {err}"))?;
    if let layer0::DeviceGate::Refused(why) = layer0::device_gate() {
        return Err(format!("decode: the vendor device path is refused: {why}"));
    }
    Ok(())
}

/// The device gate, the model plan, the vendor backend and the layer-selection
/// switch, in the order every decode entry needs them.
///
/// Extracted so the one-step walk and the greedy sequence cannot disagree on the
/// gate: a build without `cuda-mem` has to refuse before the first allocation,
/// and a refusal after a prompt forward would have wasted a device run.
fn open_device_model(
    dir: &Path,
    layers: Option<usize>,
    ep: Option<layer0::EpConfig>,
    mut startup: Option<&mut RankStartupProfile>,
) -> Result<(Geo, Topology, Weights, TapLayers), String> {
    // The EP launcher gives every rank all the node's GPUs in one order, so this
    // rank's GPU is visible ordinal `rank` in every process. Select it before
    // anything creates a context: the cudaIpc handle exchange publishes this
    // ordinal, and a peer must be able to name the same GPU with it. The
    // selection also has to precede the allocation probe below, or that probe
    // would create the context on ordinal 0 and every rank would share one card.
    if let Some(config) = &ep {
        crate::cudamem::set_device(config.rank as i32)
            .map_err(|error| format!("decode: select EP rank {} device: {error}", config.rank))?;
        // The transport refuses a session directory that already exists, so the
        // parent is created here and the failure, if any, is this line rather
        // than a rendezvous timeout later.
        std::fs::create_dir_all(&config.session_dir).map_err(|e| {
            format!("decode: create EP session directory {}: {e}", config.session_dir.display())
        })?;
    }
    device_admission()?;
    if let Some(profile) = &mut startup {
        profile.mark("cuda_device_and_admission");
    }
    let (geo, topo, mut weights) = model40::open_model(dir, layers, ep)?;
    if let Some(profile) = &mut startup {
        profile.mark("checkpoint_tensor_map");
    }
    model40::init_device()?;
    if let Some(profile) = &mut startup {
        profile.mark("vendor_backend");
    }
    // The engine-lifetime session, before the first forward and before the
    // resident tables: the reference's `allocate_userbuffer` point. The prompt
    // forward and every decode step then read the same addresses, so the
    // collectives' addressing is a property of the engine, not of a call. Only
    // the engine-lifetime switch does this here; the default (off) path opens the
    // session per forward in the prompt forward, at the prompt's own capacity.
    if layer0::session_lifetime_enabled() {
        weights.ensure_ep_sym(&geo, layer0::ENGINE_MAX_TOKENS)?;
        // The DSpark draft's 128-expert MegaMoE session, opened by every
        // rank at this same point (its rendezvous is a collective).
        if layer0::r11_draft_layers() != 0 {
            weights.open_r11_draft_session(&layer0::r11_draft_geo(&geo), layer0::R11_DRAFT_ROWS)?;
        }
        // The packed prefill's own MegaMoE session, also a collective.
        if layer0::r11_prefill_capacity() > layer0::ENGINE_MAX_TOKENS {
            weights.open_r11_prefill_session(&geo, layer0::r11_prefill_capacity())?;
        }
        if let Some(profile) = &mut startup {
            profile.mark("resident_ep_session");
        }
    }
    // The Engram tables are load, not forward, for decode too: the decode walk
    // runs the same `e2_engram_fetch` row, and that row now reads the resident
    // table instead of the checkpoint.
    // The decode step keeps the checkpoint gather by default: its per-layer
    // resident fetch costs 10-12 ms of tpot more than the gather's prefetch
    // (measured), so only an explicit DS41F_ENGRAM_RESIDENT=1 turns the table on
    // here; the prefill forward defaults to the resident table.
    let _engram_resident = model40::prestage_engram_resident_for(&mut weights, &topo, false)?;
    if topo.layers != geo.layers {
        return Err(format!(
            "decode: this walk needs the checkpoint's {} layers, not {}",
            geo.layers, topo.layers
        ));
    }
    let tap_layers = TapLayers::from_env(topo.layers)?;
    if let Some(profile) = &mut startup {
        profile.mark("checkpoint_engram_residency_and_model_config");
    }
    Ok((geo, topo, weights, tap_layers))
}

/// The EP facts a decode manifest carries, in the shape `model40 --run` uses.
///
/// Two runs that differ only in EP width would otherwise write
/// indistinguishable manifests, and a decode artefact that named no rank is
/// exactly the mistake the stage-3 contract records. The session geometry is
/// read back from the open session, not restated, so a manifest cannot claim a
/// geometry the process did not get from the transport.
fn ep_manifest(
    weights: &Weights,
    geo: &Geo,
    ep: Option<&layer0::EpConfig>,
) -> Value {
    match ep {
        Some(ep) => json!({
            "enabled": true,
            "rank": ep.rank,
            "world": ep.world,
            "session_dir": ep.session_dir.display().to_string(),
            "tag": ep.tag,
            "attention": "data parallel: every rank computes the same prompt and the same decode token; only the routed experts are sharded",
            "experts_per_rank": geo.n_routed / ep.world,
            "local_experts": layer0::ep_local_experts(geo, ep.rank, ep.world).ok(),
            "session": weights.ep_sym_layout().map(|layout| json!({
                "layout_bytes": layout.layout_bytes,
                "dispatch_capacity": layout.dispatch_capacity,
                "sym_offset": layout.sym_offset,
                "sym_bytes": layout.sym_bytes,
                "segment_bytes": layout.segment_bytes(),
                "num_ranks": layout.config.num_ranks,
                "capacity": layout.capacity(),
                "num_max_tokens_per_rank": layout.config.num_max_tokens_per_rank,
            })),
            "collectives_per_decode_step": geo.layers * 2,
            "collectives_note": "one dispatch + one combine per layer, at one token per rank; the prompt forward ran the same count over its own tokens",
        }),
        None => json!({ "enabled": false }),
    }
}

/// The prefill the decode state is built from, and the comparison row it keeps.
///
/// `capture_rows` keeps every row of every per-token tap, which is what the
/// greedy sequence's same-state comparison needs: it asks what the prompt
/// forward produced at position `n + j` for every decode step `j`, not only at
/// the last row.
fn run_prompt_forward(
    geo: &Geo,
    topo: &Topology,
    ids: &[usize],
    weights: &mut Weights,
    tap_layers: &TapLayers,
    capture: &mut PrefillCapture,
    sink: &mut TapSink,
    verbose: bool,
    what: &str,
) -> Result<Option<model40::Prefill>, String> {
    // The decode ladder's prompt forward is not the layer-loop capture's region:
    // its `PrefillCapture` reads tap rows back inside the loop, which a capture
    // refuses, and this driver's own graph capture is the decode step's. The arm
    // is therefore handed the delivered path explicitly, so a `DS41F_PREFILL_GRAPH`
    // value in the environment cannot change what this forward does.
    let mut graphs = crate::prefillgraph::PrefillGraphs::off();
    let outcome = model40::walk_model(
        geo,
        topo,
        ids,
        weights,
        sink,
        tap_layers,
        verbose,
        Some(capture),
        &mut graphs,
    )?;
    if !outcome.completed {
        return Err(format!(
            "decode: the {what} forward stopped at {}",
            outcome.first_failure.unwrap_or(Value::Null)
        ));
    }
    let report_prefill = crate::steptime::enabled() || crate::copystage::sites_enabled();
    Ok(outcome.prefill.filter(|_| report_prefill))
}

/// Rebuilds a few cached layers from the checkpoint and compares bytes.
///
/// This is the cache's own negative test inside the measured run: it does not
/// read the cache path, it runs the staging builder again. A cache that served
/// a stale layer, a truncated table or a permuted scale-factor table fails it
/// with the field name, not with a generic "cache mismatch".
fn verify_cache_layers(weights: &mut Weights, geo: &Geo, topo: &Topology) -> Result<Value, String> {
    verify_cache_layers_with(weights, geo, topo, None)
}

fn verify_cache_layers_with(
    weights: &mut Weights, geo: &Geo, topo: &Topology, parallel: Option<bool>,
) -> Result<Value, String> {
    if !weights.stage_cache_enabled() {
        return Ok(json!({"enabled": false, "layers": [], "rows": []}));
    }
    let mut layers = vec![0usize, topo.layers / 2, topo.layers.saturating_sub(1)];
    layers.sort_unstable();
    layers.dedup();
    let rows = if parallel == Some(true) {
        let checked = layers.as_slice().try_into().map_err(|_| "Expected three historical expert layers")?;
        weights.verify_stage_cache_parallel(geo, checked)?
    } else {
        weights.verify_stage_cache(geo, &layers)?
    };
    let all_equal = rows.iter().all(|row| row["equal"].as_bool().unwrap_or(false));
    let mut report = json!({"enabled": true, "layers": layers, "rows": rows, "all_equal": all_equal});
    if let Some(parallel) = parallel {
        report["method"] = json!(if parallel {
            "parallel_checkpoint_rebuild_and_byte_compare"
        } else {
            "serial_checkpoint_rebuild_and_byte_compare"
        });
    }
    Ok(report)
}

/// Runs one prompt forward and one decode step, and writes both tap sets.
///
/// `out/prefill` holds the prompt's taps (the reference row is row `position`
/// of `M_t14_logits`); `out/decode` holds the one-token step's. The comparison
/// is in `out/decode40.json` and on stdout, per layer and at the logits.
pub fn run_decode(
    dir: &Path,
    out: &Path,
    ids: &[usize],
    position: usize,
    layers: Option<usize>,
    verbose: bool,
    ep: Option<layer0::EpConfig>,
) -> Result<Value, String> {
    native_mhc_decode::admit(false)?;
    // The buffer cache is a decode-path mechanism: the prefill forward rebuilds
    // its 512-row activations every layer and the cache only added host work.
    crate::decbuf::set_decode_path();
    if ids.len() < 2 {
        return Err("decode: at least a prompt token and a decode token are required".to_string());
    }
    if position + 1 != ids.len() {
        return Err(format!(
            "decode: position {position} is not the last id of the {} ids the prompt walks; the \
             decode token must be the row after the prompt",
            ids.len()
        ));
    }
    let (geo, topo, mut weights, tap_layers) = open_device_model(dir, layers, ep.clone(), None)?;
    // The step's second lane, if the fork switch is on. Created and warmed here,
    // before the prompt forward and long before any capture: the stream and its two
    // events cannot be created while a capture is recording, and the vendor's
    // per-stream barrier table has to be made outside one. This traced entry has no
    // capture, so the forward stream stays the lane's primary; the capture arm in
    // `run_generate` rebinds it to the capture stream before the walk records the
    // fork (`DecodeLane::bind_primary`).
    let lane = DecodeLane::open(ds41f_shim::stream::current())?;
    let lane_warm = match &lane {
        Some(lane) => Some(lane.warm(&geo, &mut weights, 1)?),
        None => None,
    };
    // The decode path is the only caller that keeps the staged expert tables:
    // the prompt forward builds one layer's tables once, and every decode step
    // reads them again. A prefill-only run leaves the host cache off.
    weights.enable_stage_cache();
    // The resident tables are the port's counterpart of DeepInfer's load-time
    // parameters (`model_loader.get_model` constructs on the device,
    // `_load_expert_params` fills the local experts once). They are packed and
    // uploaded before the prompt forward, so neither the prompt forward nor a
    // decode step contains that work; see `Weights::prestage_expert_tables`.
    let _device_stage_decision = weights.enable_device_stage(&geo, topo.layers)?;
    let _device_stage_prestage = weights.prestage_expert_tables(&geo, topo.layers)?;
    // The non-expert parameters are the second half of the same placement, and
    // they go on the card once, here, before the prompt forward. The host mirror
    // is enabled first so the prestage's reads are the only checkpoint reads of
    // the run: the prompt forward and every decode step then hit it, and the
    // device set serves every buffer the entries read. See
    // `Weights::prestage_device_weights` for the DeepInfer counterpart
    // (`load_covered_params` + `_init_wv_o_proj`).
    weights.enable_decode_weight_cache();
    let _device_weights_decision = weights.enable_device_weights(&geo, topo.layers)?;
    let _device_weights_prestage = weights.prestage_device_weights(&geo, topo.layers)?;
    let mut capture = PrefillCapture::new(ids.len(), position);
    weights.set_decode_mode(true);
    // The decode consumes the prompt's logits from the capture (the last row for
    // the first token), so its prompt forward keeps the full [n, vocab] output
    // even though the plain prefill defaults to the last row only.
    crate::layer0::set_logits_full(true);
    let prefill_out = out.join("prefill");
    {
        let mut sink = TapSink::write(&prefill_out);
        let _ = run_prompt_forward(
            &geo,
            &topo,
            ids,
            &mut weights,
            &tap_layers,
            &mut capture,
            &mut sink,
            verbose,
            "prompt",
        )?;
    }
    let cache_reverify = verify_cache_layers(&mut weights, &geo, &topo)?;
    let (mut caches, swa_checks, compress_checks, _) =
        build_caches(&geo, &topo, &capture, BTreeMap::new(), BTreeMap::new(), position, 1, &mut weights, verbose, &SeedProbeOptions::default())?;
    let decode_out = out.join("decode");
    weights.reset_stage_counters();
    let weight_cache_before = weights.cache_stats();
    let proc_before = proc_sample();
    let mut decoded = {
        let mut sink = TapSink::write(&decode_out);
        // The step's operand scratch, owned by the caller since the captured arm
        // runs its tail after the capture (see `walk_decode`).
        let mut scratch = Scratch::new();
        walk_decode(
            &geo,
            &topo,
            ids,
            &mut weights,
            &mut caches,
            &mut sink,
            &tap_layers,
            verbose,
            // `--decode` is the traced single-step driver: its taps are its
            // product, so this arm records every one of them.
            true,
            // The traced driver runs the tail: its product is the logits row.
            true,
            // And it reads that row back: `compare` diffs it against the prompt
            // forward's row byte for byte, so this arm is an evidence arm and
            // keeps the row even with the device top-2 switch on.
            true,
            &mut scratch,
            lane.as_ref(),
        )?
    };
    let step_stage = weights.stage_counters();
    let weight_cache_after = weights.cache_stats();
    weights.set_layer(0);
    let weight_cache_verify = weights.verify_weight_cache(&[
        "embed.weight",
        "head.weight",
        "layers.0.attn.kv_norm.weight",
        "layers.39.attn.kv_norm.weight",
        "layers.0.ffn.gate.bias",
        "layers.20.attn.compressor.norm.weight",
    ])?;
    let proc_after = proc_sample();
    decoded.steps_ok.retain(|s| !s.is_empty());
    let comparison = compare(&capture, &decoded)?;
    // The one-step run's own greedy decision, printed in the same shape the
    // sequence run uses: an EP reader compares this line across ranks, so it
    // carries the rank, the token, the margin and the step's extra-row count.
    let step_top = decoded
        .logits
        .as_ref()
        .map(|row| top2_row(row))
        .transpose()?;
    if let Some(top) = step_top.as_ref() {
        let logits_sha = decoded
            .logits
            .as_ref()
            .map(|row| tapio::sha256_hex(row))
            .unwrap_or_default();
        println!(
            "DECODE40-RANK rank={} world={} mode=step position={position} token={} margin={} \
             ambiguous={} extra_valid={:?} logits_sha256={logits_sha}",
            ep.as_ref().map_or(0, |config| config.rank),
            ep.as_ref().map_or(1, |config| config.world),
            top.top1,
            margin_or_null(top),
            top.ambiguous(),
            extra_valid_per_layer(&decoded.attention),
        );
    }
    let weight_cache = weight_cache_json(
        &weights.cache_stats(),
        weight_cache_after.hits.saturating_sub(weight_cache_before.hits),
        weight_cache_after.misses.saturating_sub(weight_cache_before.misses),
        weight_cache_after.refusals.saturating_sub(weight_cache_before.refusals),
        &weight_cache_verify,
    );
    let report = json!({
        "mode": "decode40",
        "producer": "ig-cli-v41f model40 --decode",
        "backend": layer0::backend_name(),
        "cuda_ops_active": layer0::cuda_ops_active(),
        "ep": ep_manifest(&weights, &geo, ep.as_ref()),
        "engine_session": weights.ep_session_json(),
        "position": position,
        "prompt_tokens": ids.len(),
        "layers": topo.layers,
        "boundary": caches.boundary,
        "stored_layers": (0..caches.boundary).collect::<Vec<_>>(),
        "dropped_layers": (caches.boundary..topo.layers).collect::<Vec<_>>(),
        "swa_regions": (0..topo.layers).map(|layer| caches.swa_geo.region(layer, caches.boundary).word()).collect::<Vec<_>>(),
        "swa_geometry": caches.swa_geo.json(0, caches.boundary),
        "swa_checks": swa_checks,
        "compressor_checks": compress_checks,
        "sources": caches.sources.iter().map(|(source, state)| json!({
            "source": source,
            "ratio": state.ratio,
            "rows": state.rows,
            "page": state.page.page,
            "block_stride": state.page.block_stride,
            "record_bytes": PACKED_KV_BYTES_PER_TOKEN,
            "positions": state.positions,
        })).collect::<Vec<_>>(),
        "decode_lane": lane.as_ref().map(|lane| json!({
            "line": lane.describe(),
            "warm": lane_warm.as_ref().map(|warm| warm.describe()),
        })),
        "steps_ok": decoded.steps_ok,
        "attention": decoded.attention,
        "compressor_steps": decoded.compressor_steps,
        "comparison": comparison,
        "input_sha256": model40::ids_sha256(ids),
        "stage_cache": {
            "enabled": weights.stage_cache_enabled(),
            "bytes": weights.stage_cache_bytes(),
            "reverify": cache_reverify,
        },
        "device_stage": weights.device_stage_json(),
        "device_weights": weights.device_weights_json(),
        "weight_cache": weight_cache,
        "moe_stage": stage_counters_json(&step_stage),
        "proc": {
            "minflt": proc_after.minflt.saturating_sub(proc_before.minflt),
            "majflt": proc_after.majflt.saturating_sub(proc_before.majflt),
            "rss_kb": proc_after.rss_kb,
            "mem_available_kb": proc_after.available_kb,
        },
    });
    println!("{}", crate::decbuf::summary_line());
    std::fs::create_dir_all(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    let text =
        serde_json::to_string_pretty(&report).map_err(|e| format!("serialise decode40: {e}"))?;
    std::fs::write(out.join("decode40.json"), text)
        .map_err(|e| format!("write decode40.json: {e}"))?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// the greedy sequence: generation and its replay comparison
// ---------------------------------------------------------------------------

/// The process counters one decode step is attributed against.
///
/// `minflt`/`majflt` are cumulative page-fault counts from `/proc/self/stat`;
/// the step records their deltas. A large major-fault delta means the staging
/// came back from disk, a large minor-fault delta means fresh anonymous pages,
/// and near-zero deltas mean the cost was CPU or device, not paging. That is
/// what separates "the host was warming up" from "another job was running".
#[derive(Debug, Clone, Copy, Default)]
struct ProcSample {
    minflt: u64,
    majflt: u64,
    rss_kb: u64,
    available_kb: u64,
}

#[cfg(target_os = "linux")]
fn proc_sample() -> ProcSample {
    let mut sample = ProcSample::default();
    if let Ok(stat) = std::fs::read_to_string("/proc/self/stat") {
        // Field 2 (`comm`) may contain spaces and parentheses, so the fields
        // after the last ')' are the only stable place to start counting.
        if let Some(rest) = stat.rsplit_once(')') {
            let fields: Vec<&str> = rest.1.split_whitespace().collect();
            // `rest` starts at field 3 (`state`), so minflt (10) is index 7,
            // majflt (12) is index 9 and rss in pages (24) is index 21.
            sample.minflt = fields.get(7).and_then(|v| v.parse().ok()).unwrap_or(0);
            sample.majflt = fields.get(9).and_then(|v| v.parse().ok()).unwrap_or(0);
            let pages: u64 = fields.get(21).and_then(|v| v.parse().ok()).unwrap_or(0);
            sample.rss_kb = pages.saturating_mul(4);
        }
    }
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                sample.available_kb = rest
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse()
                    .unwrap_or(0);
                break;
            }
        }
    }
    sample
}

#[cfg(not(target_os = "linux"))]
fn proc_sample() -> ProcSample {
    ProcSample::default()
}

fn ns_to_ms(ns: u128) -> f64 {
    ns as f64 / 1e6
}

/// Wall-clock epoch milliseconds, or `None` when the host clock is before the
/// epoch. The decoder prints this per step so the payload's host and GPU guard
/// samples, which carry the same clock, can be aligned with the step they were
/// taken in; a clock that cannot be read is null, not zero.
fn unix_ms() -> Option<u64> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|elapsed| elapsed.as_millis() as u64)
}

/// One decode step's class split, in the same shape the prompt-forward
/// attribution reports: each class is a wall-time bucket and the identity
/// `wall = tap + read + h2d + repack + engram + kernel + host` holds by
/// construction. `kernel` is the device-blocked remainder and contains the
/// step's dispatch and combine barriers, the closing synchronisation, and any
/// allocation wait; `sync`, `allocwait` and `kernel_residual` are its subsets
/// and add up to it, so the kernel class can be read without the allocation
/// block being mistaken for device execution. `host` is the step's consumed CPU
/// time outside the measured classes; `h2d` is the synchronous upload wait. The
/// decode walk runs the same `e2_engram_fetch` arm through the default branch, so
/// a decode step's `engram` is the one-token resident fetch (96 row reads for the
/// two layers, from the table loaded once at init); the field is present in both
/// phases so one query reads both.
fn step_attribution_json(sample: &crate::steptime::StepSample) -> Value {
    json!({
        "wall_ms": ns_to_ms(sample.wall_ns),
        "cpu_ms": ns_to_ms(sample.cpu_ns),
        "read_ms": ns_to_ms(sample.read_ns),
        "h2d_ms": ns_to_ms(sample.h2d_ns),
        "h2d_gib": sample.h2d_bytes as f64 / (1u64 << 30) as f64,
        "repack_ms": ns_to_ms(sample.repack_ns),
        "engram_ms": ns_to_ms(sample.engram_ns),
        "engram_rows": sample.engram_rows,
        "engram_bytes": sample.engram_bytes,
        "engram_calls": sample.engram_calls,
        "kernel_ms": ns_to_ms(sample.kernel_ns),
        "host_ms": ns_to_ms(sample.host_ns),
        "tap_ms": ns_to_ms(sample.tap_ns),
        "sync_ms": ns_to_ms(sample.sync_ns),
        // The kernel class decomposed: the closing synchronisation and the
        // allocation wait are subsets of `kernel_ms`; `kernel_residual_ms` is what
        // is left after both are named. The allocation wait used to be inside the
        // kernel class, which made a host block on cudaMalloc read as device work.
        "allocwait_ms": ns_to_ms(sample.alloc_wait_ns),
        "alloc_calls": sample.alloc_calls,
        "alloc_gib": sample.alloc_bytes as f64 / (1u64 << 30) as f64,
        "kernel_residual_ms": ns_to_ms(sample.kernel_residual_ns),
        "d2h_ms": ns_to_ms(sample.d2h_ns),
        // The readback's CPU half, which `host_ms` carries. Informational like
        // `d2h_ms`: both halves are already inside a class and adding either to
        // the classes would double-count them.
        "d2h_cpu_ms": ns_to_ms(sample.d2h_cpu_ns),
        "d2h_calls": sample.d2h_calls,
    })
}

/// The per-site read-back rows for one step: which line asked for the bytes, how
/// many calls, and the wall and CPU they cost.
///
/// This is the measured read-back inventory. `d2h_ms` on the attribution says how
/// much of the step was readback; this says where it was spent. Empty unless
/// `DS41F_STEP_TIMING_SITES` is on, because the row is bookkeeping the timed step
/// should not pay for unless the question is "which site".
///
/// Shared with the prompt forward's attribution (`model40::write_attribution`): both
/// phases write the same row shape, so a reader compares them with one query.
pub(crate) fn d2h_sites_json(sites: &[crate::steptime::D2hSite]) -> Value {
    Value::Array(
        sites
            .iter()
            .map(|site| {
                json!({
                    "at": site.at,
                    "calls": site.calls,
                    "wall_ms": ns_to_ms(site.wall_ns),
                    "cpu_ms": ns_to_ms(site.cpu_ns),
                    "bytes": site.bytes,
                })
            })
            .collect(),
    )
}

fn stage_counters_json(stage: &layer0::MoeStageCounters) -> Value {
    json!({
        "enabled": stage.enabled,
        "builds": stage.builds,
        "hits": stage.hits,
        "build_ms": ns_to_ms(stage.build_ns),
        "upload_ms": ns_to_ms(stage.upload_ns),
        "build_gib": stage.build_bytes as f64 / (1u64 << 30) as f64,
        "upload_gib": stage.upload_bytes as f64 / (1u64 << 30) as f64,
        "cache_gib": stage.cache_bytes as f64 / (1u64 << 30) as f64,
        "cache_limit_gib": stage.cache_limit_bytes as f64 / (1u64 << 30) as f64,
        "resident": stage.resident,
        "resident_hits": stage.resident_hits,
        "resident_builds": stage.resident_builds,
        "resident_upload_ms": ns_to_ms(stage.resident_upload_ns),
        "resident_gib": stage.resident_bytes as f64 / (1u64 << 30) as f64,
    })
}

/// The resident weight cache's report block.
///
/// `decode_hits`/`decode_misses` are deltas from the snapshot taken after the
/// prompt forward, so they describe the decode steps rather than the fill. The
/// re-verification rows are the cache's own negative test: they re-read the
/// named tensors from the checkpoint and compare every byte.
fn weight_cache_json(
    stats: &layer0::CacheStats,
    decode_hits: usize,
    decode_misses: usize,
    decode_refusals: usize,
    verify: &Value,
) -> Value {
    json!({
        "enabled": stats.limit_bytes > 0,
        "bytes": stats.bytes,
        "limit_bytes": stats.limit_bytes,
        "items": stats.items,
        "hits_total": stats.hits,
        "misses_total": stats.misses,
        "refusals_total": stats.refusals,
        "read_ms_total": ns_to_ms(stats.read_ns),
        "decode_hits": decode_hits,
        "decode_misses": decode_misses,
        "decode_refusals": decode_refusals,
        "key": "the layer-resolved tensor name; no step, token or position is in the key",
        "reverify": verify,
    })
}

/// The decode buffer cache's counters, for the run's report.
fn decode_buffer_cache_json() -> Value {
    let stats = crate::decbuf::stats();
    json!({
        "switch": crate::decbuf::ENV,
        "enabled": crate::decbuf::enabled(),
        "hits": stats.hits,
        "blocks": stats.misses,
        "growths": stats.growths,
        "clears": stats.clears,
        "block_bytes": stats.bytes,
        "method": "one capacity-sized block per (role, dtype) for the run; a hand-out is a writable lease over the block, and only the roles whose writer covers every byte skip the clear",
    })
}

fn u32_bytes(values: &[usize]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&(*value as u32).to_le_bytes());
    }
    out
}

/// A JSON number, or `null` for a non-finite float: serde cannot carry NaN and a
/// missing value must not read as zero.
fn number_or_null(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else {
        Value::Null
    }
}

fn margin_or_null(top: &Top2) -> Value {
    match top.margin() {
        Some(margin) => number_or_null(margin),
        None => Value::Null,
    }
}

/// The decode step's valid compressed-row counts, one per compressed layer, in
/// layer order.
///
/// Read back from the attention record rather than recomputed, so the printed
/// line and the manifest cannot disagree about what the step's extra segment
/// carried. An empty vector means the step had no compressed layer.
fn extra_valid_per_layer(attention: &[Value]) -> Vec<usize> {
    attention
        .iter()
        .filter(|entry| entry["ratio"].as_u64().unwrap_or(0) >= 1)
        .filter_map(|entry| entry["extra_valid"].as_u64())
        .map(|value| value as usize)
        .collect()
}

/// One named tap row of a capture: the whole-row form slices by position, the
/// one-row form only answers at the position it captured.
fn capture_row<'a>(
    capture: &'a PrefillCapture,
    layer: usize,
    name: &str,
    position: usize,
) -> Option<&'a [u8]> {
    if capture.capture_rows {
        capture.layer_row(layer, name, position)
    } else if position == capture.position {
        capture.layers.get(&layer)?.get(name).map(|bytes| bytes.as_slice())
    } else {
        None
    }
}

/// A hash over every layer's five tap rows at one position, plus the tail norm
/// and the logits row. Two passes agree on a row iff their fingerprints do; the
/// small form keeps the manifest comparable without copying 200 rows into it.
fn row_fingerprint(
    capture: &PrefillCapture,
    position: usize,
    layers: usize,
) -> Result<Value, String> {
    let mut concatenated = Vec::new();
    let mut cells = 0usize;
    for layer in 0..layers {
        for name in PrefillCapture::LAYER_TAPS {
            let row = capture_row(capture, layer, name, position).ok_or_else(|| {
                format!("fingerprint: layer {layer} has no {name} row at position {position}")
            })?;
            concatenated.extend_from_slice(row);
            cells += 1;
        }
    }
    let tail = capture
        .out_norm
        .as_ref()
        .and_then(|bytes| capture.tail_row(bytes, position));
    let logits = capture.logits_row(position);
    let top = match logits.as_deref() {
        Some(row) => Some(top2_row(row)?),
        None => None,
    };
    Ok(json!({
        "position": position,
        "cells": cells,
        "taps_sha256": tapio::sha256_hex(&concatenated),
        "tail_norm_sha256": tail.as_ref().map(|bytes| tapio::sha256_hex(bytes)),
        "logits_sha256": logits.as_ref().map(|bytes| tapio::sha256_hex(bytes)),
        "top1": top.as_ref().map(|top| top.top1),
        "top2": top.as_ref().and_then(|top| top.top2),
        "top1_value": top.as_ref().map(|top| number_or_null(top.top1_value as f64)),
        "top2_value": top.as_ref().and_then(|top| top.top2_value).map(|value| number_or_null(value as f64)),
        "margin": top.as_ref().map(margin_or_null),
        "ambiguous": top.as_ref().map(|top| top.ambiguous()),
    }))
}

/// Compares one decode step's row with the same row of the reference prefill.
///
/// The state test is byte identity on every per-token layer tap, the tail norm
/// and the logits row. `full_table` adds the per-layer table for the step the
/// report calls out (the second decode step), where a nonzero cell names the
/// exact layer and tap that stopped being a copy.
fn compare_decode_row(
    decoded: &DecodeOutcome,
    capture: &PrefillCapture,
    position: usize,
    layers: usize,
    logits_row: &[u8],
    full_table: bool,
) -> Result<Value, String> {
    let mut cells_compared = 0usize;
    let mut cells_differing = 0usize;
    let mut byte_diff_total = 0usize;
    let mut first_divergence: Option<Value> = None;
    let mut tap_diffs: Vec<Value> = Vec::new();
    let mut layer_table: Vec<Value> = Vec::new();
    for layer in 0..layers {
        let mut layer_cells = serde_json::Map::new();
        let mut layer_diff = 0usize;
        for name in PrefillCapture::LAYER_TAPS {
            let Some(candidate) = decoded.layers.get(layer).and_then(|decoded| decoded.taps.get(name))
            else {
                continue;
            };
            let reference = capture_row(capture, layer, name, position).ok_or_else(|| {
                format!(
                    "decode comparison: the prefill kept no {name} row {position} for layer {layer}"
                )
            })?;
            let (diff, first) = bit_diff(candidate, reference);
            cells_compared += 1;
            byte_diff_total += diff;
            layer_diff += diff;
            if diff != 0 {
                cells_differing += 1;
                let cell = json!({
                    "layer": layer,
                    "tap": name,
                    "byte_diff": diff,
                    "first_diff": first,
                });
                if first_divergence.is_none() {
                    first_divergence = Some(cell.clone());
                }
                tap_diffs.push(cell);
            }
            if full_table {
                layer_cells.insert(name.to_string(), json!(diff));
            }
        }
        if full_table {
            layer_table.push(json!({"layer": layer, "byte_diff": layer_diff, "taps": layer_cells}));
        }
    }
    let (tail, tail_diff) = match (decoded.tail_norm.as_ref(), capture.out_norm.as_ref()) {
        (Some(candidate), Some(reference)) => {
            let row = capture.tail_row(reference, position).ok_or_else(|| {
                format!("decode comparison: no tail norm row {position}")
            })?;
            let (diff, first) = bit_diff(candidate, &row);
            (json!({"bytes": candidate.len(), "byte_diff": diff, "first_diff": first}), diff)
        }
        _ => (Value::Null, 0),
    };
    let reference_logits = capture
        .logits
        .as_ref()
        .and_then(|bytes| capture.tail_row(bytes, position))
        .ok_or_else(|| format!("decode comparison: no prefill logits row {position}"))?;
    let logits = compare_f32(logits_row, &reference_logits);
    let identical =
        cells_differing == 0 && tail_diff == 0 && logits.byte_diff == 0 && cells_compared == layers * 5;
    Ok(json!({
        "position": position,
        "cells_compared": cells_compared,
        "cells_differing": cells_differing,
        "byte_diff_total": byte_diff_total,
        "identical": identical,
        "first_divergence": first_divergence,
        "tap_diffs": tap_diffs,
        "layer_table": if full_table { Value::Array(layer_table) } else { Value::Null },
        "tail_norm": tail,
        "tail_norm_byte_diff": tail_diff,
        "logits": {
            "bytes": logits.bytes,
            "byte_diff": logits.byte_diff,
            "max_abs": logits.max_abs,
            "max_rel": logits.max_rel,
            "l2_rel": logits.l2_rel,
        },
    }))
}

/// Which arm a decode run is: the eager control, the capture probe, or the
/// captured-and-replayed step.
///
/// `Probe` and `Replay` share the placement and the whole capture path; they
/// differ in what happens after it. The probe stops and reports the ledger. The
/// replay instantiates, refreshes the bound pages, launches the graph exactly
/// once, runs the model tail eagerly on the buffers that launch wrote, and then
/// continues the sequence eagerly, so its product is the same token vector the
/// eager arm produces.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GraphArm {
    /// Every step runs its walk on the device; nothing is captured.
    Off,
    /// One capture attempt of one step, then a stop. Its product is the ledger.
    Probe,
    /// One capture attempt of one step, one launch, then the eager tail and the
    /// eager remainder of the sequence. Its product is a token vector.
    Replay,
}

impl GraphArm {
    /// The `--graph` argument's spelling, or `None` for a name the arm set does
    /// not have (the caller then prints the three it does).
    pub fn from_name(name: &str) -> Option<GraphArm> {
        match name {
            "off" => Some(GraphArm::Off),
            "probe" => Some(GraphArm::Probe),
            "replay" => Some(GraphArm::Replay),
            _ => None,
        }
    }

    /// True for the two arms that capture: they run the warm-up passes and the
    /// page binding the capture needs.
    fn captures(self) -> bool {
        !matches!(self, GraphArm::Off)
    }
}

/// Runs a greedy sequence on the prompt (`ids`), or replays a recorded sequence
/// against a prefill that contains it.
///
/// * generation (`replay = None`): the prompt forward covers the `n` ids; the
///   state is built from them; `gen - 1` decode steps at positions `n..n+gen-2`
///   choose the sequence.
/// * replay (`replay = Some(tokens)`): the prompt forward covers the `n + gen`
///   ids (the prompt plus the recorded tokens), and the decode state is built
///   from its first `n` rows only. Each step feeds the recorded token and is
///   compared with the prefill row at its position; the argmax must still equal
///   the recorded token, which is the reproducibility check.
///
/// `graph` selects the arm. `Probe` is one throwaway eager step, then one
/// capture attempt on a non-default stream at the position the timed loop would
/// take next, then a stop; the probe's product is the attempt's report — the
/// first refusal with its site, or the capture's own cost — never a token vector.
/// `Replay` captures the same step, instantiates it, refreshes the bound pages,
/// launches it once, runs the tail eagerly on the replayed buffers and continues
/// the sequence eagerly; its product is the token vector the eager arm produces.
///
/// The probe's output is written as `graph-probe.json` and mirrored to
/// `decode40.json` so a payload reads one file either way.
fn finish_graph_probe(
    out: &Path,
    attempt: &crate::graphprobe::Attempt,
    pin_plan: &Value,
    pin_plan_destinations: usize,
    warmup_census: &Value,
    steady_census: &Value,
    steady_new: &Value,
    steady_destinations: usize,
    prompt_tokens: usize,
    gen: usize,
    position: usize,
) -> Result<Value, String> {
    let graph = attempt.json();
    let probe_at = position.saturating_sub(prompt_tokens);
    let warmup_text = if probe_at == 1 {
        "one throwaway eager decode step (index 0) records the only plan; the capture is at index 1, the one-pass placement"
    } else {
        "two throwaway eager decode steps: index 0 runs the diagnostics and records the warm-up plan, index 1 is the steady pass at the adjacent position and records the second half of the union"
    };
    let capture_text = if probe_at == 1 {
        "immediately after the one warm-up pass, bound from that pass's plan alone"
    } else {
        "after the two warm-up passes, bound from the union of the two plans"
    };
    let mut report = json!({
        "mode": "decode40-graph-probe",
        "producer": "ig-cli-v41f model40 --decode --graph probe",
        "prompt_tokens": prompt_tokens,
        "generated": gen,
        "decode_steps": 0,
        "generated_token_ids": [],
        "tpot_ms": Value::Null,
        "tpot_ms_after_first": Value::Null,
        "ambiguous_steps": 0,
        "graph": graph,
        "graph_placement": {
            "probe_at": probe_at,
            "warmup": warmup_text,
            "capture": capture_text,
            "timed_window": "the span from the second step's end to the last divided by the remaining intervals",
            "rewritten_at_position": position,
            "why": "a capture inside the timed window would be charged to the first interval and the number would measure the capture",
        },
        "graph_region": {
            "layers": 40,
            "starts_after": "the warm-up passes",
            "ends_after": "layer 39's last step; the walk runs with the tail disabled (with_tail=false), so s20_out_norm and s21_lm_head are not enqueued at all",
            "head": "outside, as the reference runs its sampler (lm_head + fused sample) eagerly outside the graph",
            "argmax": "outside",
            "logits_read": "outside",
        },
        "same_state_prefill": {
            "available": false,
            "reason": "the probe stops after the capture attempt; the same-state comparison belongs to the replay arms",
        },
        "copy_stats": crate::copystage::stats_json(),
        "alloc_pool": crate::allocpool::stats_json(),
        "alloc_slots": crate::allocpool::slot_table_json(),
    });
    // The pinned-page binding, outside the literal because the macro's expansion
    // depth is finite. A graph binds one page per upload destination and binding
    // allocates, which a capture refuses; the warm-up records the destinations and
    // they are bound here, before the capture begins. Without it the first
    // captured upload failed with `cudaHostAlloc(...) CUDA error 900` (measured).
    report["pin_plan"] = json!({
        "destinations_recorded_by_the_warmup": pin_plan_destinations,
        "steady_destinations_recorded": steady_destinations,
        "binding": pin_plan.clone(),
        "census": {
            "warm_up": warmup_census.clone(),
            "steady": steady_census.clone(),
            "steady_destinations": steady_destinations,
            "new_in_steady": steady_new.clone(),
        },
        "decode_slots_env": crate::allocpool::DECODE_SLOTS_ENV,
        "decode_slots_enabled": crate::allocpool::decode_slots_enabled(),
        "probe_at_env": "DS41F_PROBE_AT",
        "probe_at": probe_at,
        "why": "the position table fixes an upload destination's address; the one-pass plan and the adjacent-position plan are both reported, and the binding is the union of the two when the capture is at the two-pass placement. The union is what covers the compressor's parity-dependent allocation set, which one warm-up pass cannot see.",
    });
    std::fs::create_dir_all(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    let text = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("serialise the graph probe: {e}"))?;
    std::fs::write(out.join("graph-probe.json"), &text)
        .map_err(|e| format!("write graph-probe.json: {e}"))?;
    std::fs::write(out.join("decode40.json"), &text)
        .map_err(|e| format!("write decode40.json: {e}"))?;
    println!(
        "DECODE40-GRAPH verdict={} position={position} begin_ms={:.3} record_ms={:.3} \
         end_ms={:.3} instantiate_ms={} launch_ms={} violations={} end_capture={:?} detail={}",
        attempt.verdict,
        attempt.begin_ms,
        attempt.record_ms,
        attempt.end_ms,
        attempt.instantiate_ms.map_or("null".to_string(), |ms| format!("{ms:.3}")),
        attempt.launch_ms.map_or("null".to_string(), |ms| format!("{ms:.3}")),
        attempt.capture_violations,
        attempt.end_detail,
        attempt.detail,
    );
    Ok(report)
}

/// The measurement control for the decode step's evidence path.
///
/// The delivered default hashes each retained logits row **once, after the
/// token loop**. The digest is evidence about the row, not part of the sampler,
/// so it does not belong in the between-step interval. The control restores the
/// pre-fix path for a same-run A/B: the digest is computed inside the loop,
/// the verbose block runs (two more hashes plus two printed lines), and the
/// deferred digest is still computed after the loop so the two can be compared
/// byte for byte in the same process. Off when unset, so the delivered path is
/// the deferred one.
pub const ENV_STEP_HASH_INLINE: &str = "DS41F_STEP_HASH_INLINE";

fn step_hash_inline_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var(ENV_STEP_HASH_INLINE).ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// The switch that replays the captured graph on every decode step (WP5-c).
///
/// The delivered `--graph replay` arm captures one step, replays it once and then
/// continues the sequence eagerly; only that one step's device work is the
/// graph's. With this switch the captured graph is kept alive for the whole step
/// loop and every step after the capture step is a `ReplayGraph::replay_step`
/// instead of an eager walk, so the arm measures the graph's cost on every step.
///
/// Default off: unset, empty or `0` is the delivered arm, and the binary's
/// behaviour is unchanged. `1`, `true` or `on` enables the all-step replay. The
/// switch is only wired for `--graph replay`; any other arm is refused rather
/// than silently ignored.
pub const ENV_REPLAY_ALL: &str = "DS41F_REPLAY_ALL";

/// Whether a `DS41F_REPLAY_ALL` value selects the all-step replay arm.
fn replay_all_from_value(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true") | Some("on"))
}

fn replay_all_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| replay_all_from_value(std::env::var(ENV_REPLAY_ALL).ok().as_deref()))
}

/// How many bound pages the binding plan covers before the first launch.
///
/// This is the plan's own count: one page per recorded copy whose page the
/// capture registered. It is reported next to the handle's own count
/// (`ReplayGraph::replay_step`'s `RefillReport.pages`) so the two can be
/// compared; they describe the same walk, and the handle's report is the one that
/// says what the pass actually did.
fn replay_refill_pages(plan: &[(usize, usize, u64)]) -> usize {
    let mut pages = 0usize;
    for (dst, len, calls) in plan {
        if *len == 0 {
            continue;
        }
        for call in 0..(*calls).max(1) as usize {
            if crate::copystage::page_slot_bytes(*dst as *mut core::ffi::c_void, call).is_some() {
                pages += 1;
            }
        }
    }
    pages
}

/// The name of the pass a replay's refill ledger describes.
///
/// `skipped` is the `DS41F_REPLAY_REFILL=0` arm and writes nothing; `page_identity`
/// rewrites every page with the bytes it already holds; `source` takes every
/// written page from a recorded source; `mixed` and `partial` name the cases where
/// only some pages came from a source or only some pages were written. The name is
/// derived from the counts, never assumed from the switch, so the arm block says
/// which pass ran even when the switch and the plan disagree.
fn replay_refill_mode(report: &crate::graphprobe::RefillReport) -> &'static str {
    if !report.enabled {
        "skipped"
    } else if report.refilled < report.pages {
        "partial"
    } else if report.from_source == 0 {
        "page_identity"
    } else if report.from_source == report.refilled {
        "source"
    } else {
        "mixed"
    }
}

/// One restage pass's ledger and the walk steps it staged.
struct RestagePass {
    /// What the copystage pass wrote, and what it could not map.
    report: crate::copystage::RestageReport,
    /// The walk step ids whose staging helpers ran, in walk order, each with the
    /// pages its own helpers wrote, plus the pass-level `step_scalars` group that
    /// runs once per pass instead of once per layer. The report names them so a
    /// reader can see the pass covers the same steps the capture recorded rather
    /// than asserting it, and the per-step page count says which gap a page
    /// belongs to.
    steps: Vec<(&'static str, usize)>,
}

impl RestagePass {
    /// The per-step record's JSON shape.
    ///
    /// The walk step ids are reported as counts per id and as pages per id rather
    /// than as the walk order: every replayed step runs the same order, so the
    /// count is what a reader compares against the captured step's own
    /// `steps_executed`, and the page count is what says which step's inputs the
    /// pass actually moved.
    fn json(&self) -> Value {
        let mut counts: std::collections::BTreeMap<&'static str, usize> =
            std::collections::BTreeMap::new();
        let mut pages: std::collections::BTreeMap<&'static str, usize> =
            std::collections::BTreeMap::new();
        for (step, staged) in &self.steps {
            *counts.entry(*step).or_insert(0) += 1;
            *pages.entry(*step).or_insert(0) += *staged;
        }
        let mut value = self.report.json();
        value["staged_steps"] = json!(counts);
        value["restaged_pages_by_step"] = json!(pages);
        value["mode"] = json!("the eager walk's own staging helpers run for the current step, and each upload writes the page the captured H2D node reads");
        value
    }
}

/// Restages the current step's per-step inputs into the pages the capture bound.
///
/// This is the host half of the eager walk and only that half. The walk's upload
/// statements were factored into helpers ([\`layer0::stage_expand_input\`],
/// [\`decode_kv_metadata_values\`] + the resident uploads, [\`stage_attention_inputs\`],
/// [\`stage_indexer_inputs\`], [\`stage_step_scalars\`], [\`layer0::stage_compress_lens\`])
/// that both the eager walk and this pass call, so a replayed step stages its own
/// token, position and metadata with the same code and the same destinations an
/// eager step would.
/// The device work the graph re-executes stays the graph's: no kernel is launched
/// here.
///
/// The pass must run between two launches and **outside** a capture, because it
/// rewrites pages the recording owns; [\`crate::copystage::begin_restage\`] refuses
/// the capture case. The returned ledger counts the pages written, so the arm's
/// report says how much of the captured input surface a step actually restaged.
fn restage_decode_step(
    geo: &Geo,
    topo: &Topology,
    weights: &mut Weights,
    caches: &mut DecodeCaches,
    ids: &[usize],
    binds: &[crate::copystage::CaptureBind],
) -> Result<RestagePass, String> {
    let position = caches.position;
    if position >= ids.len() {
        return Err(format!(
            "decode: {ENV_REPLAY_ALL}=1 cannot restage position {position} from a {}-token \
             sequence",
            ids.len()
        ));
    }
    // The walk computes the embedding row for the step's own token before its layer
    // loop; the restage computes the same row and stages it at the same step.
    let residual = model40::residual_input(
        weights,
        &ids[position..=position],
        geo.vocab,
        geo.hidden,
    )?;
    crate::copystage::begin_restage(binds)?;
    let scopes = topo.scopes();
    let mut staged: Vec<(&'static str, usize)> = Vec::new();
    let result = (|| -> Result<(), String> {
        // The step's two position scalars are written once per pass, through the
        // same helper the eager walk calls; the layer loop below only reads them.
        let before = crate::copystage::restage_pages();
        stage_step_scalars(position)?;
        staged.push(("step_scalars", crate::copystage::restage_pages() - before));
        if let Some(swa) = &mut caches.native_swa_index {
            let before = crate::copystage::restage_pages();
            swa.stage(&[(caches.state_id, position)], &caches.swa_geo)?;
            staged.push(("swa_index_offsets", crate::copystage::restage_pages() - before));
        }
        for layer in 0..topo.layers {
            weights.set_layer(layer);
            for step in model40::layer_steps(layer, &scopes) {
                // The pages this step's own helpers write, so the record can say
                // which gap a page belongs to instead of only the pass's total.
                let before = crate::copystage::restage_pages();
                match step.id {
                    "s1_expand" => {
                        // The same row bound the eager walk states, so a restage
                        // after the prompt forward is a lease of the block that
                        // forward created and never a growth.
                        let _ = layer0::stage_expand_input(
                            geo,
                            1,
                            layer0::ResidualRows::F32(&residual.bytes),
                            weights.rows_capacity(1),
                        );
                    }
                    "s7_kv_norm_rope" => {
                        let (positions, slots) = decode_kv_metadata_values(caches);
                        weights.kv_norm_resident_mut().positions(&positions)?;
                        weights.kv_norm_resident_mut().slot_mapping(&slots)?;
                    }
                    "s11_attention" => {
                        let _ = stage_attention_inputs(geo, weights, caches)?;
                        restage_attention_extra(geo, topo, caches, layer)?;
                    }
                    "i1_indexer_qk_pack" => {
                        // The k rows' *bytes* need no host page: inside the
                        // capture the GEMM reads the source's device mirror, which
                        // the tail advances in the graph itself. What the replay
                        // must still stage is the rows' identity - the positions
                        // row and the two rope tables the pack indexes with it -
                        // and those come from the source's host mirror, which the
                        // compressor arm below advances first.
                        let _ = stage_indexer_inputs(geo, layer, caches)?;
                    }
                    "i2_indexer_select" => {
                        restage_indexer_select(topo, caches, layer)?;
                    }
                    "e1_engram_hash" => {
                        restage_engram_rows(weights, ids, position, layer)?;
                    }
                    "c1_compress_kv" | "c1b_compress_kv_ratio1" => {
                        let _ = layer0::stage_compress_lens(position, 1);
                        restage_compress_step(geo, caches, layer, position)?;
                    }
                    _ => continue,
                }
                staged.push((step.id, crate::copystage::restage_pages() - before));
            }
        }
        Ok(())
    })();
    let report = crate::copystage::end_restage();
    match result {
        Ok(()) => Ok(RestagePass { report, steps: staged }),
        Err(error) => Err(format!(
            "decode: {ENV_REPLAY_ALL}=1 restaging step {position} failed after {} pages: {error}",
            report.pages
        )),
    }
}

/// The compressed-row count a context of `position` tokens owns, and the count
/// its own token completes (WP5-i).
///
/// One closed form for the two numbers the compressor arm publishes:
/// `rows_before = position / ratio` and `produced = (position + 1) / ratio`. The
/// published row mirror is `produced`, and i2's `cu_seq_len_k_start/end` rows and
/// the candidate chain's valid row are both that number, so this is the function
/// a unit test pins: the values must advance with the position instead of
/// staying at the capture step's count.
fn compress_rows_at(position: usize, ratio: usize) -> (usize, usize) {
    let before = position / ratio;
    (before, (position + 1) / ratio)
}

/// Restages one source's compressor step (R1 WP3, WP5-h).
///
/// A compressor step moves four things, and a replayed step has to deliver all
/// four before the launch:
///
/// * the tail's two destination rows (the page slot and the pre-RoPE row), because
///   the capture froze the destinations and only their contents may move;
/// * the tail's compress-RoPE **positions** row: `(position / ratio) * ratio`, the
///   token the row it completes stands for;
/// * the tail's compress-RoPE **table**, which is a function of the position alone
///   and is therefore uploaded at the run's row bound whenever the destination is
///   a captured page (`layer0::stage_compress_cos`);
/// * the source's **host mirror**: the row count, the produced count and the row
///   positions. The eager handler makes those three assignments from the entry's
///   own report ([`decode_compressor`]); a replayed step runs no eager walk, so
///   the pass makes them from the position instead - the same values, because the
///   entry derives them from `start_len` alone.
///
/// Every value here is a closed form of `position` and the source's ratio:
///
/// * the rows a context of `position` tokens owns are `position / ratio`
///   (the tail's `rows_before` this step);
/// * the step completes `(position + 1) / ratio - position / ratio` rows, which
///   is also the count the eager handler advances the source's mirror by;
/// * whether it closes a window at all is that difference being positive - the
///   same pure function the eager path reads out of its `start_len` and batch. A
///   closing step points both scalars at the row it completes; a step that closes
///   nothing points the page slot at `-1` and the pre-RoPE row at the block's
///   spare row, so the captured tail's always-launched nodes stay bytewise inert.
///
/// No device byte is read back: the pre-RoPE rows themselves are produced on the
/// device by the captured tail and are read where they are written (the source's
/// `pre_rope_device`, see [`decode_indexer_pack`]).
fn restage_compress_step(
    geo: &Geo,
    caches: &mut DecodeCaches,
    layer: usize,
    position: usize,
) -> Result<(), String> {
    let source = caches
        .shares
        .kv_source_for(layer)
        .ok_or_else(|| format!("decode restage: layer {layer} has no KV source at or before it"))?;
    let state = caches
        .sources
        .get_mut(&source)
        .ok_or_else(|| format!("decode restage: source {source} has no compressor state"))?;
    let ratio = state.compress.ratio;
    // The replay's batch is the one token at `position`, so the rows this step
    // completes are the ones the position's next token count owns.
    let (rows_before, produced) = compress_rows_at(position, ratio);
    let new_rows = produced - rows_before;
    layer0::stage_compress_tail_rows(&mut state.compress, rows_before, new_rows)
        .map_err(|err| format!("decode restage: layer {layer}: {err}"))?;
    if let Some(index) = &mut state.native_index_k {
        index.stage(position, ratio, rows_before, new_rows != 0)?;
    }
    let _ = layer0::stage_compress_positions(rows_before, ratio, 1)?;
    let (cos_rows, cos_capacity) =
        layer0::compress_cos_bounds(rows_before, ratio, 1, state.compress.mask_row);
    let _ = layer0::stage_compress_cos(geo, cos_rows, cos_capacity)?;
    // The host mirror, as the eager handler leaves it (decode40's
    // `decode_compressor`: `state.rows = state.compress.produced`, one pushed
    // position per completed row). Idempotent, so a second pass over the same
    // position rewrites the same values instead of advancing twice.
    state.compress.produced = produced;
    state.rows = produced;
    state.positions.truncate(produced);
    for k in state.positions.len()..produced {
        state.positions.push((k * ratio) as i32);
    }
    Ok(())
}

/// Restages the attention's extra-segment length (WP5-h).
///
/// s11 hands the fused entry the selection's real length as a device scalar
/// (`topk_lens`), and the eager step installs it through
/// [`DecodeCaches::ensure_extra_length`], which uploads only when the count
/// changed. The count is `min(source rows, INDEX_TOP_K)` - the number of
/// candidates the indexer can select at this context length - so a replayed step
/// derives it from its own row count and installs it the same way. Nothing is
/// read back: the row count is the source's host mirror, which the compressor arm
/// has already advanced.
///
/// Two layers are skipped for the same reasons the eager walk skips them: a layer
/// whose ratio is 0 has no compressed extra segment at all, and a layer whose
/// candidate chain ran leaves the count to the chain's own kernel
/// (`DecodeCaches::extra_len_from_chain`), which the replay's graph re-executes.
fn restage_attention_extra(
    geo: &Geo,
    topo: &Topology,
    caches: &mut DecodeCaches,
    layer: usize,
) -> Result<(), String> {
    // The same two guards the eager block uses: a ratio-0 layer has no compressed
    // extra segment, and a layer with no index source published no selection.
    if geo.ratio(layer) == 0 || caches.shares.index_source_for(layer).is_none() {
        return Ok(());
    }
    let Some(source) = caches.shares.kv_source_for(layer) else {
        return Ok(());
    };
    let Some(state) = caches.sources.get(&source) else {
        return Ok(());
    };
    let (rows, ratio) = (state.rows, state.ratio);
    if chain_binds(topo, layer, ratio, rows)? {
        return Ok(());
    }
    caches.ensure_extra_length(rows.min(INDEX_TOP_K) as i32)
}

/// Restages the Engram hook's row set for the step's own token (WP5-h, WP5-i).
///
/// e1 hashes the token's n-gram window on the host and e2 turns the rows into
/// device pages. The rows are a function of the sequence and the position, so
/// the pass recomputes them with [`decode_engram_rows`] - the same function the
/// eager e1 calls - and writes the pages the capture bound. Nothing is read
/// back from the device.
///
/// Two destinations, one row set:
///
/// * with the resident table mounted, the rows are the fetch's **index page**
///   ([`crate::engram_resident::EngramResident::stage_index_rows`]); nothing is
///   staged when the cached fetch is off, because the fresh fetch's per-step
///   index buffer is a destination the capture's plan cannot record.
/// * with the checkpoint gather (the decode default), the fetch's device inputs
///   are the two **receive pages** the gather fills, and
///   [`model40::stage_engram_fetch`] is the one function that gathers and
///   uploads them - the eager e2 calls it, and so does this pass. The pages
///   belong to the layer's standing pair, so the captured H2D nodes and this
///   pass share the destination; a replayed step therefore reads its own rows
///   instead of the capture step's.
///
/// WP5-i note: before this the pass staged nothing on the gather path (the pair
/// was built per call with `Buffer::from_bytes`), which is why the arm's ledger
/// reported `e1_engram_hash: 0` pages per step while the FFN read the capture
/// step's rows.
fn restage_engram_rows(
    weights: &mut Weights,
    ids: &[usize],
    position: usize,
    layer: usize,
) -> Result<(), String> {
    let rows = decode_engram_rows(layer, ids, position)?;
    if let Some(resident) = weights.engram_resident() {
        if !crate::engram_resident::fast_fetch_enabled() {
            return Ok(());
        }
        return resident.stage_index_rows(layer, &rows, 1);
    }
    let _ = model40::stage_engram_fetch(weights, layer, &rows, 1)?;
    Ok(())
}

/// Restages i2's two length operands and the chain's valid-row scalar (WP5-h).
///
/// The k descriptor keeps the run's **row capacity** as its extent, so the
/// indexer's work is bounded entirely by `cu_seq_len_k_start` /
/// `cu_seq_len_k_end`. A replay that leaves them at the capture step's length
/// masks away every row the step has since produced: the newest k row is computed
/// and then never selected, which is a silent under-read rather than an error.
/// Both rows are derived from the source's row count, which the compressor arm
/// has already advanced from the position.
///
/// The candidate chain's `valid_lens` is the same number for the same reason: its
/// entries take `s_kv` from the score matrix (the capacity) and mask with this
/// scalar. It is staged only where the chain actually binds, mirroring the eager
/// step's own condition, so a step whose graph holds no chain node stages no page
/// the capture never bound.
fn restage_indexer_select(
    topo: &Topology,
    caches: &DecodeCaches,
    layer: usize,
) -> Result<(), String> {
    let source = caches
        .shares
        .kv_source_for(layer)
        .ok_or_else(|| format!("decode restage: layer {layer} has no indexer source"))?;
    let state = caches
        .sources
        .get(&source)
        .ok_or_else(|| format!("decode restage: source {source} has no page"))?;
    let rows = state.rows;
    let _ = model40::stage_indexer_bounds(&[0], &[rows as i32])?;
    if chain_binds(topo, layer, state.ratio, rows)? {
        let _ = stage_chain_valid_lens(rows)?;
    }
    Ok(())
}

/// Writes the all-step replay arm's refusal ledger before the error is returned.
///
/// The delivered replay arm writes `graph-replay.json` when its capture refuses;
/// this arm writes its own file, so a device run leaves the refusal site on disk even when
/// the process exits non-zero.
fn write_replay_all_refusal(out: &Path, probe_at: usize, position: usize, detail: &str) {
    let ledger = json!({
        "mode": "decode40-graph-replay-all",
        "graph_arm": "replay",
        "replay_all": true,
        "probe_at": probe_at,
        "rewritten_at_position": position,
        "verdict": "refused",
        // No graph, so no count: the key is present and null rather than absent,
        // so the all-step arm's reports always carry the same key the captured
        // arm reports and a reader can tell "no capture" from "no such field".
        "graph_nodes": Value::Null,
        "detail": detail,
    });
    std::fs::create_dir_all(out).ok();
    if let Ok(text) = serde_json::to_string_pretty(&ledger) {
        let _ = std::fs::write(out.join("graph-replay-all.json"), text);
    }
}

/// The two clocks one decode step's report carries, plus their difference.
///
/// `bracket_ms` is the step body's own duration: from the bracket start (after
/// the pre-step synchronisation) to the end timestamp (after the closing
/// synchronisation). `step_ms` is the interval that ends at that same end
/// timestamp and begins at the previous step's end. The interval is the step's
/// wall-clock attribution; the bracket is its interior, and `charged_ms` is the
/// part of the interval the bracket does not cover.
pub struct StepInterval {
    /// The interval that ends at the step's end timestamp: the series `tpot_ms`
    /// is the mean of.
    pub step_ms: f64,
    /// The step body's own duration, between the two brackets.
    pub bracket_ms: f64,
    /// `step_ms - bracket_ms`: the time the step's iteration spent before its
    /// bracket. Nonzero on a captured step (the capture window), and nonzero on
    /// every step whose iteration writes its report after the bracket.
    pub charged_ms: f64,
}

/// The self-check's tolerance, in milliseconds.
///
/// The figures it compares are sums of the same nanosecond durations, so they
/// agree to floating-point addition error: a microsecond is far below what any
/// clock here resolves and far above that error.
pub const TIMING_TOLERANCE_MS: f64 = 1e-6;

/// Attributes one step end to the interval that ends at it.
///
/// `previous_end` is the previous step's end, so the interval covers everything
/// that ran between the two ends. `None` for the first step: nothing precedes it
/// inside the tpot window, so its interval is its own bracket. The capture that
/// runs before a captured step's bracket sits between the previous step's end and
/// this step's end, which puts it inside this step's interval -- the step it
/// happens in -- instead of in the gap between two bracketed steps, where the
/// bracket series cannot see it and `tpot_ms` still pays for it.
pub fn attribute_step_interval(
    previous_end: Option<std::time::Instant>,
    ended: std::time::Instant,
    bracket_ms: f64,
) -> StepInterval {
    let step_ms = previous_end.map_or(bracket_ms, |previous| {
        ended.duration_since(previous).as_secs_f64() * 1e3
    });
    StepInterval {
        step_ms,
        bracket_ms,
        charged_ms: (step_ms - bracket_ms).max(0.0),
    }
}

/// Attributes a whole series of step ends, one [`StepInterval`] per step.
///
/// The first step's interval is its bracket; every later step's interval starts
/// at the previous step's end. The series therefore partitions the span from the
/// first end to the last one with no gap, which is exactly the span `tpot_ms`
/// divides: `mean(step_ms[1..])` equals `tpot_ms` up to floating-point
/// addition, and `mean(step_ms[2..])` equals `tpot_ms_after_first`.
pub fn attribute_step_series(
    ends: &[std::time::Instant],
    brackets_ms: &[f64],
) -> Vec<StepInterval> {
    ends.iter()
        .enumerate()
        .map(|(index, ended)| {
            attribute_step_interval(
                index.checked_sub(1).map(|previous| ends[previous]),
                *ended,
                brackets_ms.get(index).copied().unwrap_or_default(),
            )
        })
        .collect()
}

/// Measures request-prefill work after engine initialization and warm-up.
fn first_output_since_begin_ns(
    began: std::time::Instant,
    ready: std::time::Instant,
) -> Result<u64, String> {
    let elapsed = ready.checked_duration_since(began)
        .ok_or("prefill_wall: monotonic clock went backwards")?;
    u64::try_from(elapsed.as_nanos()).map_err(|_| "prefill_wall: span overflow".into())
}

/// Accounts for every interval between host-visible output token decisions.
fn token_ready_metrics(
    ready_ns: &[u64],
    token_count: usize,
    decode_steps: usize,
) -> Result<Value, String> {
    if token_count == 0
        || ready_ns.len() != token_count
        || decode_steps.checked_add(1) != Some(token_count)
        || ready_ns.first() != Some(&0)
    {
        return Err("token_ready: timestamps, output tokens and decode ledger disagree".into());
    }
    let mut intervals = Vec::with_capacity(decode_steps);
    let mut sum = 0_u64;
    for pair in ready_ns.windows(2) {
        let interval = pair[1]
            .checked_sub(pair[0])
            .filter(|value| *value > 0)
            .ok_or("token_ready: output decisions must be strictly increasing")?;
        sum = sum.checked_add(interval).ok_or("token_ready: span overflow")?;
        intervals.push(interval);
    }
    let span_ns = *ready_ns.last().unwrap();
    if sum != span_ns || intervals.len() != decode_steps {
        return Err("token_ready: intervals do not partition the complete token span".into());
    }
    let tpot_ms = if decode_steps == 0 {
        None
    } else {
        Some(span_ns as f64 / decode_steps as f64 / 1e6)
    };
    Ok(json!({
        "clock": "std::time::Instant",
        "boundary": "host top2/argmax available, before replay checks, hashing and reporting",
        "token_count": token_count,
        "interval_count": intervals.len(),
        "ready_ns": ready_ns,
        "interval_ns": intervals,
        "span_ns": span_ns,
        "tpot_ms": tpot_ms,
        "includes_intertoken_cache_setup_and_graph_capture": true,
    }))
}

#[cfg(test)]
mod token_ready_tests {
    use super::token_ready_metrics;

    #[test]
    fn the_first_intertoken_gap_cannot_disappear() {
        let times: Vec<u64> = std::iter::once(0)
            .chain((100..=114).map(|ms| ms * 1_000_000))
            .collect();
        let value = token_ready_metrics(&times, 16, 15).unwrap();
        assert_eq!(value["token_count"], 16);
        assert_eq!(value["interval_count"], 15);
        assert_eq!(value["span_ns"], 114_000_000_u64);
        assert_eq!(value["interval_ns"][0], 100_000_000_u64);
        assert!((value["tpot_ms"].as_f64().unwrap() - 7.6).abs() < 1e-12);
        let legacy_ms = (times[15] - times[1]) as f64 / 14.0 / 1e6;
        assert_eq!(legacy_ms, 1.0);
    }

    #[test]
    fn incomplete_or_nonmonotonic_timelines_are_rejected() {
        for times in [vec![], vec![1], vec![0, 0], vec![0, 2, 1]] {
            assert!(token_ready_metrics(&times, times.len(), times.len().saturating_sub(1)).is_err());
        }
        assert!(token_ready_metrics(&[0, 1], 16, 15).is_err());
        assert!(token_ready_metrics(&[0, 1], 2, 0).is_err());
        assert!(token_ready_metrics(&[0], 1, usize::MAX).is_err());
    }

    #[test]
    fn a_single_token_has_no_intertoken_mean() {
        let value = token_ready_metrics(&[0], 1, 0).unwrap();
        assert_eq!(value["interval_count"], 0);
        assert_eq!(value["span_ns"], 0);
        assert!(value["tpot_ms"].is_null());
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_generate(
    dir: &Path,
    out: &Path,
    ids: &[usize],
    gen: usize,
    replay: Option<&[usize]>,
    layers: Option<usize>,
    verbose: bool,
    graph: GraphArm,
    ep: Option<layer0::EpConfig>,
) -> Result<Value, String> {
    run_generate_inner(dir, out, ids, gen, replay, layers, verbose, graph, ep, None, false, false, None)
}

#[path = "generation_sequence_probe.rs"]
mod generation_sequence_probe;
#[path = "batch_prefill.rs"]
mod batch_prefill;
#[path = "decode_batch.rs"]
mod batch_decode;
#[path = "decode_native_kv.rs"]
pub(crate) mod decode_native_kv;
#[path = "decode_native_sampler.rs"]
mod decode_native_sampler;
#[path = "dspark_reject.rs"]
mod dspark_reject;
#[path = "decode_batch_trace.rs"]
mod decode_batch_trace;
#[cfg(target_os = "linux")]
#[path = "decode_scheduler.rs"]
mod decode_scheduler;
#[cfg(target_os = "linux")]
#[path = "long_dispatch_corpus.rs"]
pub(crate) mod long_dispatch_corpus;

/// The SWA ring size for code outside decode40 (129, or 134 under nextn 5).
pub(crate) fn r11_swa_ring() -> usize {
    decode_scheduler::r11_swa_ring()
}
#[path = "prefill_batch_metadata.rs"]
mod prefill_batch_metadata;
#[path = "prefill_batch_kernels.rs"]
mod prefill_batch_kernels;
#[cfg(target_os = "linux")]
#[path = "decode_group_votes.rs"]
mod decode_group_votes;
#[path = "first_graph_seed.rs"]
mod first_graph_seed;
#[path = "resident_graph.rs"]
mod resident_graph;
#[path = "graph_first_diff.rs"]
mod graph_first_diff;

/// `ig-cli-v41f check-env`. Reads the environment only (no CUDA, no weights) and
/// prints one JSON line: `ok`, `errors` (combinations that would make a run fail) and
/// `warnings` (adopted-configuration switches that are absent). Exit 0 when ok, 2 otherwise.
pub(crate) fn run_check_env() -> std::process::ExitCode {
    let var = |name: &str| std::env::var(name).ok();
    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let max_model_len = match var("DS41F_OSS_MAX_MODEL_LEN") {
        None => None,
        Some(text) => match text.parse::<usize>() {
            Ok(value) if crate::layer0::max_model_len_admitted(value) => Some(value),
            _ => {
                errors.push(format!("DS41F_OSS_MAX_MODEL_LEN={text} is not a multiple of 128 in 1024..={}",
                    crate::layer0::CONTEXT_TIER_LIMIT));
                None
            }
        },
    };
    let chunk_align = match var("DS41F_OSS_CHUNK_ALIGN") {
        None => 1024,
        Some(text) => match text.parse::<usize>() {
            Ok(value) if value % 128 == 0 && (128..=1024).contains(&value) => value,
            _ => {
                errors.push(format!("DS41F_OSS_CHUNK_ALIGN={text} is not a multiple of 128 in 128..=1024"));
                0
            }
        },
    };
    let on = |name: &str| var(name).as_deref() == Some("1");
    let yoco = var("DS41F_R11_YOCO_KEEP").and_then(|text| text.parse::<usize>().ok()).unwrap_or(0);
    if on("DS41F_OSS_SHORT_PROMPT_TAIL") && yoco == 0 {
        errors.push("DS41F_OSS_SHORT_PROMPT_TAIL=1 needs YOCO truncation (DS41F_R11_YOCO_KEEP)".into());
    }
    let cycles = match generation_sequence_probe::closed_loop_batch_probe::oss_cycle_plan() {
        Ok(plan) => plan,
        Err(error) => {
            errors.push(error);
            None
        }
    };
    if let Some(plan) = &cycles {
        if let Err(error) = generation_sequence_probe::closed_loop_batch_probe::oss_replay_pairs(32) {
            errors.push(error);
        }
        // The replay gate is token-exact: it runs on the deterministic backend.
        if plan.iter().any(|&(_, replay)| replay != generation_sequence_probe::closed_loop_batch_probe::OssReplay::Off)
            && var("DS41F_R11_BACKEND_DETERMINISTIC").as_deref() == Some("0")
        {
            warnings.push("DS41F_OSS_SNAPSHOT_REPLAY with DS41F_R11_BACKEND_DETERMINISTIC=0: B vs A is statistical only".into());
        }
    }
    for name in [
        "DS41F_R11_PACKED_PREFILL", "DS41F_R11_DSPARK_DRAFT", "DS41F_R11_VERIFY_BUCKETS", "DS41F_R11_DRAFT_GRAPH",
        "DS41F_R11_DEFER_DRAFT_READ", "DS41F_R11_ROW_SF_WEIGHTS", "DS41F_R11_DIRECT_MOE_INPUTS",
        "DS41F_R11_PREFILL_MLA_NATIVE_CONTEXT", "DS41F_R11_PREFILL_TRANSIENT_ZEROS", "DS41F_R11_DECODE_TRANSIENT_ZEROS",
        "DS41F_R11_DECBUF_OVERWRITTEN_NO_CLEAR", "DS41F_R11_ENGRAM_GPU_STORAGE", "DS41F_R11_VERIFY_IN_PLACE",
        "DS41F_R10_ORIGINAL_DECODE_CANDIDATES", "DS41F_R10_REUSE_PAGED_INDEX_SCHEDULES", "D41F_R11_ENGRAM_DI_FETCH",
    ] {
        let forced = name == "DS41F_R11_ENGRAM_GPU_STORAGE" && var(name).as_deref() == Some("force");
        if !on(name) && !forced {
            warnings.push(format!("{name} is not 1 (adopted configuration)"));
        }
    }
    if on("DS41F_R11_ENGRAM_GPU_STORAGE")
        && !crate::native_engram::engram_gpu_storage_fits(layer0::context_tier_for(max_model_len).map_or(0, |tier| tier.limit))
    {
        warnings.push("DS41F_R11_ENGRAM_GPU_STORAGE=1 above the 32K tier: the Engram tables stay in host memory \
                       (force keeps them on the device)".into());
    }
    let mut cubin_dirs = 0;
    let mut vars: Vec<(String, String)> = std::env::vars().collect();
    vars.sort();
    for (name, value) in &vars {
        if name.starts_with("DS41F_") && name.ends_with("_DIR") && name.contains("_NATIVE_") {
            cubin_dirs += 1;
            if !std::path::Path::new(value).join("kernel.cubin").is_file() {
                errors.push(format!("{name}={value} has no kernel.cubin"));
            }
        }
    }
    if let Some(path) = var("DS41F_R10_NATIVE_ENGRAM_ABI") {
        if !std::path::Path::new(&path).is_file() {
            errors.push(format!("DS41F_R10_NATIVE_ENGRAM_ABI={path} does not exist"));
        }
    }
    let ok = errors.is_empty();
    println!("{}", serde_json::json!({
        "check": "dsv41f-env", "ok": ok, "errors": errors, "warnings": warnings,
        "max_model_len": max_model_len, "chunk_align": chunk_align,
        "oss_cycles": cycles.as_ref().map(Vec::len),
        "oss_split_at": cycles.as_ref().map(|plan| plan.iter().map(|&(cut, _)| cut).collect::<Vec<_>>()),
        "native_cubin_dirs": cubin_dirs,
        "deterministic_backend": layer0::backend_deterministic(),
    }));
    if ok { std::process::ExitCode::SUCCESS } else { std::process::ExitCode::from(2) }
}

#[cfg(target_os = "linux")]
#[path = "serve_rank.rs"]
pub mod serve_rank;

#[path = "host_tier_io.rs"]
pub mod host_tier_io;

pub(crate) fn run_generation_sequence_probe(args: &[String]) -> std::process::ExitCode {
    generation_sequence_probe::run(args)
}

struct StageVerification { revision: u64, report: Value }

fn complete_stage_verification(report: &Value, layers: usize) -> bool {
    let wanted = [0, layers / 2, layers.saturating_sub(1)];
    report["enabled"] == true && report["all_equal"] == true && report["layers"] == json!(wanted) &&
        report["rows"].as_array().is_some_and(|rows| rows.len() == wanted.len() && rows.iter().zip(wanted).all(|(r, layer)|
            r["layer"].as_u64() == Some(layer as u64) && r["cached"] == true && r["equal"] == true &&
            r["first_mismatch"].is_null() && r["bytes"].as_u64().is_some_and(|n| n > 0)))
}

fn stage_verification_hit(proof: Option<&StageVerification>, revision: u64, layers: usize) -> bool {
    proof.is_some_and(|p| p.revision == revision && complete_stage_verification(&p.report, layers))
}

struct GenerationModel {
    // On error, release the native graph before the weights it can still name.
    retained_graph: Option<resident_graph::RetainedGraph>,
    geo: Geo, topo: Topology, weights: Weights, tap_layers: TapLayers,
    stage_verification: Option<StageVerification>,
    /// The production vision tower (`DS41F_P4_IMAGES=1`).
    vision: Option<crate::vision::VisionRunner>,
}

struct StartupIo {
    rchar: u64,
    read_bytes: u64,
    syscr: u64,
}

impl StartupIo {
    fn read() -> Option<Self> {
        let data = std::fs::read_to_string("/proc/self/io").ok()?;
        let counter = |name| {
            data.lines().find_map(|line| {
                let (key, value) = line.split_once(':')?;
                if key == name {
                    value.trim().parse::<u64>().ok()
                } else {
                    None
                }
            })
        };
        Some(Self {
            rchar: counter("rchar")?,
            read_bytes: counter("read_bytes")?,
            syscr: counter("syscr")?,
        })
    }
}

struct RankStartupProfile {
    boundary: std::time::Instant,
    io: Option<StartupIo>,
    phases: Vec<Value>,
    expert_prestage: Value,
    nonexpert_prestage: Value,
}

impl RankStartupProfile {
    fn new() -> Self {
        Self {
            boundary: std::time::Instant::now(),
            io: StartupIo::read(),
            phases: Vec::new(),
            expert_prestage: Value::Null,
            nonexpert_prestage: Value::Null,
        }
    }

    fn mark(&mut self, phase: &str) {
        let boundary = std::time::Instant::now();
        let io = StartupIo::read();
        let io_delta = io.as_ref().zip(self.io.as_ref()).map(|(after, before)| json!({
            "rchar": after.rchar.saturating_sub(before.rchar),
            "read_bytes": after.read_bytes.saturating_sub(before.read_bytes),
            "syscr": after.syscr.saturating_sub(before.syscr),
        }));
        self.phases.push(json!({
            "phase": phase,
            "wall_ns": boundary.duration_since(self.boundary).as_nanos(),
            "process_io_delta": io_delta,
        }));
        self.boundary = boundary;
        self.io = io;
    }

    fn receipt(self) -> Value {
        json!({
            "scope": "generation_model_load",
            "phases": self.phases,
            "expert_prestage": self.expert_prestage,
            "nonexpert_prestage": self.nonexpert_prestage,
        })
    }
}

fn prepare_generation_model(
    dir: &Path, layers: Option<usize>, ep: Option<layer0::EpConfig>,
    native_engram: Option<&crate::native_engram::ModelEngramPaths>,
    mut startup: Option<&mut RankStartupProfile>,
) -> Result<GenerationModel, String> {
    let (geo, topo, mut weights, tap_layers) =
        open_device_model(dir, layers, ep.clone(), startup.as_deref_mut())?;
    if let Some(paths) = native_engram {
        if topo.engram != crate::engram_tables::LAYERS {
            return Err("Native Engram requires the original two checkpoint hook layers".into());
        }
        let owner = crate::native_engram::ModelEngram::initialize(&mut weights, paths)?;
        weights.set_native_engram(owner);
        if let Some(profile) = &mut startup {
            profile.mark("native_engram_residency");
        }
    }
    // Keep the staged expert tables across the decode steps; see the module's
    // `stage_cache` accounting in the step manifest.
    weights.enable_stage_cache();
    // The device tables are packed and uploaded once here, before the prompt
    // forward, so the prompt and every step read them by address; the structure
    // is DeepInfer's load-time residency, see `Weights::prestage_expert_tables`.
    let _device_stage_decision = weights.enable_device_stage(&geo, topo.layers)?;
    let checkpoint_read_before = startup.as_ref().map(|_| weights.read_ns());
    let mut device_stage_prestage = weights.prestage_expert_tables(&geo, topo.layers)?;
    // The DFlash layers' experts (16 of 128 per rank) and their non-expert
    // tensors join the load-time residency as logical layers 40..43.
    if layer0::r11_draft_layers() != 0 {
        device_stage_prestage["r11_draft"] = weights.prestage_r11_draft_experts(&layer0::r11_draft_geo(&geo))?;
    }
    let device_weight_layers = topo.layers + layer0::r11_draft_layers();
    if let Some(profile) = &mut startup {
        profile.mark("expert_checkpoint_pack_and_device_upload");
        let stats = weights.stage_counters();
        profile.expert_prestage = json!({
            "resident": device_stage_prestage,
            "checkpoint_read_ns": checkpoint_read_before.map(|before| weights.read_ns() - before),
            "host_build_ns": stats.build_ns,
            "host_build_bytes": stats.build_bytes,
            "device_upload_ns": stats.resident_upload_ns,
        });
    }
    // The host mirror first, then the device set built from it: the checkpoint is
    // read once, at load, and both the host-side steps and the device entries
    // read what that one pass produced. See `prestage_device_weights`.
    weights.enable_decode_weight_cache();
    let _device_weights_decision = weights.enable_device_weights(&geo, device_weight_layers)?;
    let checkpoint_read_before = startup.as_ref().map(|_| weights.read_ns());
    let device_weights_prestage = weights.prestage_device_weights(&geo, device_weight_layers)?;
    if let Some(profile) = &mut startup {
        profile.mark("nonexpert_checkpoint_layout_and_device_upload");
        profile.nonexpert_prestage = json!({
            "resident": device_weights_prestage,
            "checkpoint_read_ns": checkpoint_read_before.map(|before| weights.read_ns() - before),
        });
    }
    let vision = if crate::layer0::images_enabled() {
        Some(crate::vision::VisionRunner::open(dir)?)
    } else {
        None
    };
    Ok(GenerationModel { geo, topo, weights, tap_layers, retained_graph: None, stage_verification: None, vision })
}

pub(super) fn chunked_prefill_admitted(tokens: usize) -> bool {
    let block = layer0::ENGINE_MAX_TOKENS;
    (2 * block..=8192).contains(&tokens) && tokens % block == 0
        && std::env::var("DS41F_R10_CHUNKED_PREFILL").as_deref() == Ok("1")
}

fn torch_first_prompt_admitted(tokens: usize, resident: bool) -> bool {
    tokens == 16 || (resident && matches!(tokens, 512 | 1024))
}

struct ResidentPublication<'a> {
    origin: std::time::Instant,
    on_completion: &'a mut dyn FnMut(std::time::Instant),
}

fn historical_c8_two_owner_from_value(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(_) => Err("DS41F_R10_HISTORICAL_C8_TWO_OWNER must be 0 or 1".into()),
    }
}

fn historical_c8_two_owner_requested() -> Result<bool, String> {
    match std::env::var("DS41F_R10_HISTORICAL_C8_TWO_OWNER") {
        Ok(value) => historical_c8_two_owner_from_value(Some(&value)),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(error) => Err(error.to_string()),
    }
}

thread_local! {
    static HISTORICAL_C8_REAL_POLICY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn historical_c8_real_policy() -> bool {
    HISTORICAL_C8_REAL_POLICY.with(std::cell::Cell::get)
}

fn with_historical_c8_real_policy<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            HISTORICAL_C8_REAL_POLICY.with(|active| active.set(self.0));
        }
    }
    let _restore = Restore(HISTORICAL_C8_REAL_POLICY.with(|active| active.replace(enabled)));
    run()
}

fn observe_historical_replay(
    start: std::time::Instant,
    graph: &crate::graphprobe::ReplayGraph,
    two_owner: bool,
) -> Result<(std::time::Instant, u64, Option<u64>), String> {
    let owner = graph.torch_model_owner_id().ok_or("Historical replay lost its native owner")?;
    let sequence = two_owner.then(|| batch_decode::GraphLaunchWitness::record(owner, 1))
        .transpose()?.map(|witness| witness.sequence);
    Ok((start, owner, sequence))
}

#[allow(clippy::too_many_arguments)]
fn run_generate_inner(
    dir: &Path,
    out: &Path,
    ids: &[usize],
    gen: usize,
    replay: Option<&[usize]>,
    layers: Option<usize>,
    verbose: bool,
    graph: GraphArm,
    ep: Option<layer0::EpConfig>,
    prepared: Option<&mut GenerationModel>,
    graph_long_run: bool,
    prefill_only: bool,
    mut publication: Option<&mut ResidentPublication>,
) -> Result<Value, String> {
    let torch_model_graph = match std::env::var("DS41F_TORCH_MODEL_GRAPH").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_TORCH_MODEL_GRAPH must be 0 or 1".into()),
    };
    let torch_first = match std::env::var("DS41F_TORCH_MODEL_GRAPH_FIRST").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_TORCH_MODEL_GRAPH_FIRST must be 0 or 1".into()),
    };
    let chunked_prefill = chunked_prefill_admitted(ids.len());
    if chunked_prefill && (prepared.is_none() || (!torch_first && graph != GraphArm::Off) || replay.is_some()
        || ids.len().checked_add(gen).is_none_or(|len| len > 16384))
    {
        return Err("Chunked prefill needs resident generation and a complete context within 16384 tokens".into());
    }
    if prefill_only && (!chunked_prefill || !torch_first || gen != 16) {
        return Err("Prefill-only probe requires the chunked native graph seed configuration".into());
    }
    let first_prompt_supported = torch_first_prompt_admitted(ids.len(), prepared.is_some()) || chunked_prefill;
    if torch_first && (!torch_model_graph || !first_prompt_supported || step_ab_enabled()) {
        return Err("First-step graph diagnostic needs the Torch owner, a supported prompt bucket, and no captured readback checks".into());
    }
    let graph_first_diff=graph_first_diff::enabled();
    if graph_first_diff && (!torch_first || !torch_model_graph || graph!=GraphArm::Replay || ids.len()!=16) {
        return Err("Graph first-difference tracing requires the native first-step graph".into());
    }
    let ordered_torch_tail=match std::env::var("DS41F_TORCH_TAIL_STREAM_ORDERED").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_TORCH_TAIL_STREAM_ORDERED must be 0 or 1".into()),
    };
    if ordered_torch_tail && (!torch_model_graph || !torch_first || graph!=GraphArm::Replay) {
        return Err("Ordered output tail requires the all-step native Torch owner".into());
    }
    let native_mhc = native_mhc_decode::admit(graph.captures() && !torch_model_graph)?;
    if graph_long_run && (!torch_model_graph || !torch_first || graph_first_diff || prepared.is_none() || gen != 128) {
        return Err("Graph long-run needs the first-step native graph, a resident engine and 128 outputs".into());
    }
    if torch_model_graph && (!native_mhc || graph != GraphArm::Replay || !replay_all_enabled() ||
        replay.is_some() || (gen != 16 && !graph_long_run) || ep.as_ref().is_none_or(|c| c.world != 8)) {
        return Err("Torch model graph diagnostic needs native mHC, EP8, replay-all generation and a supported output count".into());
    }
    // The buffer cache is a decode-path mechanism, and this entry *is* the decode
    // path the engine drives: `model40 --gen` dispatches here, not to `run_decode`.
    // Without this line `DECODE_PATH` stayed false, so `decbuf::enabled()` answered
    // no and every `decbuf::buffer` fell back to `Buffer::zeros` - one memset per
    // call, 24,291 of the 36,943 memsets in a fifteen-step
    // run), about 13 ms of host per step. `run_decode` has called
    // it since the cache landed (decode40.rs:2995); this entry was missed.
    crate::decbuf::set_decode_path();
    let graph_probe = graph == GraphArm::Probe;
    let graph_replay = graph == GraphArm::Replay;
    // Both captured arms need the warm-up passes, the forced asynchronous copy
    // and the page binding; only the probe stops at the capture.
    let graph_arm = graph.captures();
    // WP5-c: the all-step replay. Read once, here, so every branch below is the
    // same decision, and refused loudly on an arm it is not wired for instead of
    // being ignored (a flag that silently does nothing is a measurement error).
    let replay_all = replay_all_enabled();
    if replay_all && graph != GraphArm::Replay {
        return Err(format!(
            "{ENV_REPLAY_ALL}=1 replays the captured graph on every decode step and is only \
             wired for `--graph replay`; this run is `--graph {graph:?}`"
        ));
    }
    // WP5-c's second switch: the per-step refill pass. `1` is the delivered
    // behaviour and is what the arm inherits when the variable is unset; `0` skips
    // the pass, so a replay launch reads the pages exactly as the previous launch
    // left them. Read once, here, and every replay of this run uses the same value:
    // a flag that changed mid-run would make the arm's steps incomparable. `0` on
    // an arm it is not wired for is refused rather than ignored, for the same
    // reason `DS41F_REPLAY_ALL` is.
    let replay_refill = crate::graphprobe::replay_refill_enabled()?;
    if !replay_refill && !replay_all {
        return Err(format!(
            "{}=0 skips the all-step replay's per-step page refill and is only wired for \
             {ENV_REPLAY_ALL}=1; this run is `--graph {graph:?}`",
            crate::graphprobe::ENV_REPLAY_REFILL
        ));
    }
    if graph_replay {
        if replay.is_some() {
            return Err(
                "decode: --graph replay is the generation arm. The same-state comparison needs \
                 the step's tap records, and a capture cannot read them back (the capture guard \
                 refuses every device-to-host read inside a capture); run --graph replay \
                 without --replay and compare the two arms' generated_token_ids."
                    .to_string(),
            );
        }
        if !layer0::ref_arith() {
            return Err(
                "decode: --graph replay needs DS41F_REF_ARITH=1. Without it the captured \
                 compressor tail reads its rows back on the host, and the capture guard refuses \
                 every device-to-host read inside a capture."
                    .to_string(),
            );
        }
    }
    if ids.len() < 2 {
        return Err("decode: a greedy sequence needs a prompt of at least two ids".to_string());
    }
    if gen < 2 {
        return Err("decode: --gen needs at least two tokens (one decode step)".to_string());
    }
    if let Some(tokens) = replay {
        if tokens.len() != gen {
            return Err(format!(
                "decode: the replay carries {} ids but --gen is {gen}",
                tokens.len()
            ));
        }
    }
    let resident = prepared.is_some();
    let resident_graph = resident && torch_first;
    let historical_two_owner = publication.is_some() && historical_c8_two_owner_requested()?;
    let parallel_stage = if historical_two_owner {
        match std::env::var("DS41F_R10_HISTORICAL_PARALLEL_STAGE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("") => None,
            Ok("0") => Some(false),
            Ok("1") => Some(true),
            _ => return Err("DS41F_R10_HISTORICAL_PARALLEL_STAGE must be 0 or 1".into()),
        }
    } else {
        None
    };
    // Both chunked arms build the same seed from the final prompt block.
    let resident_seed = resident_graph || chunked_prefill;
    let verify_stage_once = match std::env::var("DS41F_RESIDENT_STAGE_VERIFY_ONCE").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_RESIDENT_STAGE_VERIFY_ONCE must be 0 or 1".into()),
    };
    if verify_stage_once && (!resident || (graph_arm && !resident_graph) || replay.is_some()) {
        return Err("Expert stage verify-once requires the resident generation measurement".into());
    }
    let mut owned;
    let model = match prepared {
        Some(model) => model,
        None => {
            owned = prepare_generation_model(dir, layers, ep.clone(), None, None)?;
            &mut owned
        }
    };
    let geo = &model.geo;
    let topo = &model.topo;
    let mut weights = &mut model.weights;
    let tap_layers = &model.tap_layers;
    // The step's second lane, if the fork switch is on. Created and warmed here,
    // before the prompt forward and long before the capture the graph arms run:
    // the stream and its two events cannot be created while a capture is
    // recording, and the vendor's per-stream barrier table has to be made outside
    // one. Off is the delivered single-lane run, and then nothing here exists. The
    // primary bound here is the forward stream; a capture rebinds it to the stream
    // it installed before the walk records the fork (`DecodeLane::bind_primary`).
    let lane = DecodeLane::open(ds41f_shim::stream::current())?;
    if torch_model_graph && lane.is_some() { return Err("Torch model graph diagnostic requires one forward stream".into()); }
    let lane_warm = match &lane {
        Some(lane) => Some(lane.warm(&geo, &mut weights, 1)?),
        None => None,
    };
    let request_prefill_started = std::time::Instant::now();
    for (index, id) in ids.iter().enumerate() {
        if *id >= geo.vocab {
            return Err(format!(
                "decode: prompt id {id} at index {index} is outside the vocabulary [0, {})",
                geo.vocab
            ));
        }
    }
    if let Some(tokens) = replay {
        for (index, id) in tokens.iter().enumerate() {
            if *id >= geo.vocab {
                return Err(format!(
                    "decode: replay id {id} at index {index} is outside the vocabulary [0, {})",
                    geo.vocab
                ));
            }
        }
    }
    // The delivered path hashes after the loop and runs quiet. The control env
    // restores the pre-fix in-loop digest and the verbose lines, so one device run can
    // pair the two paths on the same step level and compare their digests.
    let inline_evidence = step_hash_inline_enabled();
    let verbose = verbose || inline_evidence;
    let prompt_tokens = ids.len();
    let replaying = replay.is_some();
    // Which arm this run is, decided once before the first step.
    //
    // The delivered arm computes the row's top-2 where the row is and reads five
    // scalars (`d41f_top2_row`); the evidence arm reads the row, because a logits
    // digest is a function of its bytes. Three callers need the bytes themselves:
    // the replay pass (it diffs the row against the prompt's), `DS41F_LOGITS_ROW=1`
    // (the acceptance's eight-digest arm) and `DS41F_STEP_HASH_INLINE=1` (the
    // in-loop/deferred digest A/B). `DS41F_DEVICE_TOP2=0` is the control: the host
    // scan and the full-row D2H, on the same binary.
    let device_top2 = device_top2_enabled();
    let row_evidence = logits_row_enabled();
    let read_logits_row = !device_top2 || replaying || row_evidence || inline_evidence;
    let defer_prompt_fingerprint=match std::env::var("DS41F_GRAPH_DEFER_PROMPT_FINGERPRINT").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_GRAPH_DEFER_PROMPT_FINGERPRINT must be 0 or 1".into()),
    };
    if defer_prompt_fingerprint && (!resident_graph || read_logits_row || graph_first_diff) {
        return Err("Deferred prompt fingerprint requires the resident graph timing arm".into());
    }
    let prefill_last_logits_only = match std::env::var("DS41F_R9_PREFILL_LAST_LOGITS_ONLY").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_R9_PREFILL_LAST_LOGITS_ONLY must be 0 or 1".into()),
    };
    if prefill_last_logits_only && (!resident_seed || replaying || graph_first_diff) {
        return Err("Final prefill logits row requires resident graph or chunked generation".into());
    }
    let top2_entry = ds41f_shim::top2::dispatch_kind();

    let sequence_len = prompt_tokens + gen;
    let row_bytes = geo.vocab * 4;

    // The replay pass prefills the whole recorded sequence, because that forward
    // is the reference every decode step is compared with. The generation pass
    // prefills only the prompt: its sequence does not exist yet.
    let prefill_ids: Vec<usize> = match replay {
        Some(tokens) => {
            let mut full = ids.to_vec();
            full.extend_from_slice(tokens);
            full
        }
        None => ids.to_vec(),
    };
    let mut capture = if replaying {
        PrefillCapture::with_rows(sequence_len, sequence_len - 1)
    } else {
        PrefillCapture::new(prompt_tokens, prompt_tokens - 1)
    };
    if model40::native_decode_index_k_enabled() && !chunked_prefill {
        if replaying || std::env::var("DS41F_R10_NATIVE_INDEX_K_ALL").as_deref() != Ok("1") {
            return Err("Native index K handoff requires a generation prefill with all source writers".into());
        }
        capture.native_index_capacity = Some(prompt_tokens + gen.max(1));
    }
    weights.set_decode_mode(true);
    // The stream audit's first phase: the prompt forward. Every entry call and
    // every copy inside it records the stream it named, and the snapshot below is
    // the item's enumeration for the prefill half.
    ds41f_shim::stream::audit_reset();
    // The diagnostic changes the host readback, while s21 still runs the full GEMM.
    let reuse_completed_pages = match std::env::var("DS41F_R9_COMPRESS_REUSE_COMPLETED_PAGES").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_R9_COMPRESS_REUSE_COMPLETED_PAGES must be 0 or 1".into()),
    };
    let seed_and_fingerprint_only = match std::env::var("DS41F_R9_PREFILL_SEED_FINGERPRINT_ONLY").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_R9_PREFILL_SEED_FINGERPRINT_ONLY must be 0 or 1".into()),
    };
    if seed_and_fingerprint_only && (!resident_seed || replaying || graph_first_diff || !reuse_completed_pages) {
        return Err("Seed and fingerprint capture requires resident graph or chunked generation with completed page reuse".into());
    }
    capture.last_logits_only = prefill_last_logits_only;
    let last_context_row = match std::env::var("DS41F_R9_PREFILL_CONTEXT_LAST_ROW").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_R9_PREFILL_CONTEXT_LAST_ROW must be 0 or 1".into()),
    };
    if last_context_row && !seed_and_fingerprint_only {
        return Err("Final context row capture requires resident seed and fingerprint capture".into());
    }
    capture.seed_and_fingerprint_only = seed_and_fingerprint_only;
    capture.last_context_row = last_context_row;
    let last_bf16_rows = match std::env::var("DS41F_R9_PREFILL_BF16_LAST_ROWS").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_R9_PREFILL_BF16_LAST_ROWS must be 0 or 1".into()),
    };
    if last_bf16_rows && !seed_and_fingerprint_only {
        return Err("Final BF16 fingerprint rows require resident seed and fingerprint capture".into());
    }
    capture.last_bf16_rows = last_bf16_rows;
    let swa_seed_tail_check = match std::env::var("DS41F_R9_SWA_SEED_TAIL_CHECK").ok().as_deref() {
        None | Some("") => None,
        Some("0") => Some(false),
        Some("1") => Some(true),
        Some(_) => return Err("DS41F_R9_SWA_SEED_TAIL_CHECK must be 0 or 1".into()),
    };
    let swa_seed_window = match std::env::var("DS41F_R9_PREFILL_SWA_SEED_WINDOW").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_R9_PREFILL_SWA_SEED_WINDOW must be 0 or 1".into()),
    };
    if swa_seed_window {
        if !seed_and_fingerprint_only || swa_seed_tail_check != Some(true) {
            return Err("SWA seed window capture requires resident seed capture and retained-window checking".into());
        }
        capture.swa_seed_first_row = Some(prompt_tokens.saturating_sub(SwaGeometry::from_env(&geo).ring));
    }
    match std::env::var("DS41F_R10_SWA_DEVICE_SEED").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => {}
        Ok("1") if swa_seed_window => capture.device_swa_geometry = Some(SwaGeometry::from_env(geo)),
        Ok("1") => return Err("Device SWA seed requires the retained-window prefill capture".into()),
        _ => return Err("DS41F_R10_SWA_DEVICE_SEED must be 0 or 1".into()),
    }
    crate::layer0::set_logits_full(!prefill_last_logits_only);
    let prefill_result = {
        let mut sink = TapSink::collect();
        let mut forward = || {
            if chunked_prefill {
                model40::walk_chunked_prompt(
                    geo, topo, &prefill_ids, weights, &mut sink, tap_layers, verbose, &mut capture, gen,
                )?;
                Ok(None)
            } else {
                run_prompt_forward(
                    &geo, &topo, &prefill_ids, &mut weights, &tap_layers, &mut capture, &mut sink,
                    verbose, if replaying { "reference" } else { "prompt" },
                )
            }
        };
        with_historical_c8_real_policy(historical_two_owner, || {
            if resident_seed { crate::decbuf::in_resident_prefill(forward) } else { forward() }
        })
    };
    crate::layer0::set_logits_full(true);
    let prefill_timing = prefill_result?;
    let device_swa_records = std::mem::take(&mut capture.device_swa_records);
    let native_index_pages = std::mem::take(&mut capture.native_index_pages);
    let prefill_stream_audit = ds41f_shim::stream::audit_snapshot();
    crate::streamaudit::log_line("prefill", &prefill_stream_audit);
    let prompt_logits = capture.logits.as_ref().ok_or("decode: the prompt forward wrote no t14_logits")?;
    let expected_rows = if prefill_last_logits_only { 1 } else { prompt_tokens };
    let expected_bytes = expected_rows.checked_mul(row_bytes).ok_or("Prompt logits span overflow")?;
    if prompt_logits.len() < expected_bytes || (prefill_last_logits_only && prompt_logits.len() != expected_bytes) {
        return Err(format!("decode: the prompt's logits are {} bytes, expected {expected_bytes}", prompt_logits.len()));
    }
    let prompt_row = &prompt_logits[expected_bytes - row_bytes..expected_bytes];
    let prefill_logits_capture_bytes = prompt_logits.len();
    let first = top2_row(prompt_row)?;
    if prefill_only {
        let filename = format!("prompt_row_{:02}_logits.bin", prompt_tokens - 1);
        std::fs::write(out.join(filename), prompt_row).map_err(|error| error.to_string())?;
        let layer_rows = if std::env::var("DS41F_R10_PREFILL_LAYER_ROWS").as_deref() == Ok("1") {
            let mut rows = Vec::with_capacity(topo.layers * 2);
            let mut bytes = Vec::new();
            for layer in 0..topo.layers {
                for name in ["t11_attn_out", "t12_moe_out"] {
                    let row = capture_row(&capture, layer, name, prompt_tokens - 1)
                        .ok_or_else(|| format!("Missing last prefill row {name} at layer {layer}"))?;
                    if row.len() != geo.hidden * 4 {
                        return Err(format!("Invalid last prefill row length for {name} at layer {layer}"));
                    }
                    rows.push(json!({"layer": layer, "tap": name, "offset": bytes.len(),
                                     "bytes": row.len(), "sha256": crate::tapio::sha256_hex(row)}));
                    bytes.extend_from_slice(row);
                }
            }
            let file = out.join("prefill-layer-rows.f32");
            std::fs::write(&file, &bytes).map_err(|error| error.to_string())?;
            Some(json!({"file": file, "sha256": crate::tapio::sha256_hex(&bytes), "rows": rows}))
        } else {
            None
        };
        return Ok(json!({
            "state": "CHUNKED_PREFILL_LOGITS_CAPTURED",
            "layer_rows": layer_rows,
            "input_sha256": model40::ids_sha256(ids),
            "prompt_tokens": prompt_tokens,
            "prefill_chunks": capture.prefill_chunks,
            "top1": first.top1,
            "logits_sha256": crate::tapio::sha256_hex(prompt_row),
        }));
    }
    let first_token_ready = std::time::Instant::now();
    let mut resident_replays = Vec::with_capacity(usize::from(publication.is_some()) * (gen - 1));
    if publication.is_some()
        && (!resident_graph || !graph_replay || read_logits_row || prefill_last_logits_only
            || reuse_completed_pages || seed_and_fingerprint_only || last_context_row
            || last_bf16_rows || defer_prompt_fingerprint || verify_stage_once || !replay_refill
            || ordered_torch_tail || capture.swa_seed_first_row.is_some() || swa_seed_tail_check.is_some()
            || model40::native_decode_index_k_enabled() || prompt_logits.len() != expected_bytes
            || first.nonfinite != 0)
    {
        return Err("Historical C8 publication requires full prefill capture, host prompt top2 and independent seed".into());
    }
    let validate_historical_n512 = historical_two_owner && prompt_tokens == 512 && gen == 16;
    if validate_historical_n512 {
        resident_graph::verify_historical_n512_capture(geo, &capture)?;
    }
    let prompt_row_fingerprint = if defer_prompt_fingerprint { None } else {
        Some(row_fingerprint(&capture, prompt_tokens - 1, topo.layers)?)
    };

    let mut tokens: Vec<usize> = vec![first.top1];
    let fingerprint_end = resident.then(std::time::Instant::now);
    let revision = weights.stage_cache_revision();
    let reused_stage_proof = verify_stage_once && stage_verification_hit(model.stage_verification.as_ref(), revision, topo.layers);
    let cache_reverify = if reused_stage_proof {
        model.stage_verification.as_ref().unwrap().report.clone()
    } else {
        let report = verify_cache_layers_with(&mut weights, geo, topo, parallel_stage)?;
        if verify_stage_once {
            if weights.stage_cache_revision()!=revision || !complete_stage_verification(&report, topo.layers) {
                return Err("Resident expert stage verification did not prove all three unchanged cached layers".into());
            }
            model.stage_verification = Some(StageVerification { revision, report: report.clone() });
        }
        report
    };
    if publication.is_some() && !complete_stage_verification(&cache_reverify, topo.layers) {
        return Err("Historical C8 request did not recheck all expert stage bytes".into());
    }
    let verify_end = resident.then(std::time::Instant::now);
    let direct_swa_scales = match std::env::var("DS41F_R9_SWA_SEED_RECORD_SF").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_R9_SWA_SEED_RECORD_SF must be 0 or 1".into()),
    };
    if (swa_seed_tail_check.is_some() || reuse_completed_pages || direct_swa_scales)
        && (!resident_seed || replaying || graph_first_diff) {
        return Err("Seed diagnostics require resident graph or chunked generation".into());
    }
    let bound_tables = match std::env::var("DS41F_R9_SEED_BOUND_TABLES").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_R9_SEED_BOUND_TABLES must be 0 or 1".into()),
    };
    if bound_tables && (swa_seed_tail_check != Some(true) || !reuse_completed_pages) {
        return Err("Seed bound tables require resident SWA tail checks and completed page reuse".into());
    }
    let batch_swa_scales = match std::env::var("DS41F_R9_SWA_SEED_BATCH_SF").ok().as_deref() {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(_) => return Err("DS41F_R9_SWA_SEED_BATCH_SF must be 0 or 1".into()),
    };
    if batch_swa_scales && (swa_seed_tail_check != Some(true) || direct_swa_scales) {
        return Err("Batched SWA scales require the retained-window check and the separate scale plane".into());
    }
    if publication.is_some() && (direct_swa_scales || batch_swa_scales || bound_tables) {
        return Err("Historical C8 requires the original seed construction".into());
    }
    let seed_options = SeedProbeOptions {
        swa_tail_check: swa_seed_tail_check, reuse_completed_pages, direct_swa_scales, batch_swa_scales, bound_tables,
    };
    let seed = || with_historical_c8_real_policy(historical_two_owner, || {
        build_caches(&geo, &topo, &capture, device_swa_records, native_index_pages, prompt_tokens, gen,
                     &mut weights, verbose, &seed_options)
    });
    let (fresh_caches, swa_checks, compress_checks, seed_build_timing)=if resident_seed {
        crate::decbuf::in_resident_prefill(||crate::allocpool::outside_slots(seed))?
    } else {seed()?};
    let seed_end = resident.then(std::time::Instant::now);
    if validate_historical_n512 {
        resident_graph::verify_historical_n512_seed(geo, &fresh_caches)?;
    }
    let (mut caches, retained, resident_reset) = match model.retained_graph.take() {
        Some(mut kept) => {
            if !resident_graph { return Err("Resident graph state entered an incompatible request".into()); }
            kept.signature.check(&kept.binds, weights)?;
            let reset=resident_graph::reset(&mut kept.caches,fresh_caches)?;
            kept.signature.check(&kept.binds, weights)?;
            let resident_graph::RetainedGraph {graph,scratch,caches,steps_ok,binds,binding_pages,signature,requests}=kept;
            (caches,Some((graph,scratch,steps_ok,binds,binding_pages,signature,requests)),Some(reset))
        }
        None => (fresh_caches,None,None),
    };
    if publication.is_some() && resident_reset.as_ref().is_some_and(|reset| {
        reset["device_compare"] != false || reset["all_seed_bytes_exact"] != true
            || reset["all_seed_addresses_retained"] != true
            || reset["bytes"].as_u64().is_none_or(|bytes| {
                reset["comparison_d2h_bytes"].as_u64() != bytes.checked_mul(2)
            })
    }) {
        return Err("Historical C8 reset did not compare both complete seed buffers on the host".into());
    }
    let state_end = resident.then(std::time::Instant::now);
    let mut sequence: Vec<usize> = ids.to_vec();
    if replaying {
        sequence.extend_from_slice(replay.unwrap());
    }
    let mut first_token_matches = replay.map_or(true, |tokens| tokens[0] == first.top1);
    let mut all_argmax_match = first_token_matches;

    let mut steps: Vec<Value> = Vec::new();
    // `None` on a step whose row was not read: the delivered arm's product is the
    // five scalars, and a digest of bytes that were never on the host is not a
    // thing this run can report.
    let mut step_logits_rows: Vec<Option<Vec<u8>>> = Vec::with_capacity(gen - 1);
    let mut token_readies = Vec::with_capacity(gen);
    token_readies.push(first_token_ready);
    let mut step_ends: Vec<std::time::Instant> = Vec::with_capacity(gen - 1);
    // The attributed series: step j's entry is the interval that ends at step j's
    // end and begins at step j-1's end. This is the series `tpot_ms` averages, so
    // the capture window before a captured step's launch is charged to the
    // captured step and no time between two ends is left in a gap.
    let mut step_ms: Vec<f64> = Vec::with_capacity(gen - 1);
    // The bracket series: the same steps' own body durations. Kept beside the
    // attributed series because a bracket excludes the host-side work a step's
    // iteration does outside it (the capture window, the evidence pass's digest,
    // the step record's own construction), which the wall-clock figure includes.
    let mut step_bracket_ms: Vec<f64> = Vec::with_capacity(gen - 1);
    // The part of each interval its bracket does not cover.
    let mut step_pre_bracket_ms: Vec<f64> = Vec::with_capacity(gen - 1);
    // The previous step's end, the left edge of the next interval. `None` before
    // the first step, whose interval is its own bracket.
    let mut previous_step_end: Option<std::time::Instant> = None;
    let first_decode_export_requested=first_decode_export::requested()?;
    if first_decode_export_requested && (!replaying || graph_arm) {
        return Err("first decode byte export requires replay with graph off".into());
    }
    let first_decode_inputs_requested=first_decode_inputs::requested()?;
    if !first_decode_inputs_requested.taps().is_empty() && !first_decode_export_requested {return Err("first decode inputs require DS41F_FIRST_DECODE_EXPORT=1".into());}
    let first_decode_mhc_requested=first_decode_mhc::requested()?;
    if first_decode_mhc_requested && !first_decode_export_requested {return Err("first decode mHC requires DS41F_FIRST_DECODE_EXPORT=1".into());}
    let mut first_decode_mhc_capture=None;
    let mut first_decode_input_capture=None;
    let mut first_decode_capture=None;
    let first_decode_attention_audit = layer0::first_decode_attention_audit::begin(
        prompt_tokens, gen, topo.layers, replaying, graph_arm, first_decode_export_requested,
    )?;
    let first_decode_l24_attention_audit = layer0::first_decode_attention_audit::l24::begin(
        prompt_tokens, gen, topo.layers, replaying, graph_arm, first_decode_export_requested,
    )?;
    let mut decoded_last: Option<DecodeOutcome> = None;
    // The device-timeline bracket: one `cudaEventRecord` before the first decode
    // step and one after the last, elapsed only when step timing is on. It is the
    // reference harness's own mechanism (`graph_timer_cuda.cpp:12-40`,
    // `timer.py:233-270`); the host clocks above cannot say how much of a step the
    // device was busy, because the host runs ahead while kernels are queued.
    let mut device_span: Option<crate::cudamem::DeviceSpan> = None;
    // The nsys capture range: `nsys profile --capture-range=cudaProfilerApi` starts
    // at the first decode step and stops after the last, so its kernel sum excludes
    // the prompt forward. The switch is opt-in; an ordinary run never calls the
    // profiler API.
    let nsys_range = matches!(
        std::env::var("DS41F_NSYS_RANGE").ok().as_deref(),
        Some("1") | Some("true")
    );
    // The prompt forward has already filled the resident cache. From here on,
    // every non-expert weight read should be a hit; this snapshot is what makes
    // the decode steps' hits and misses separable from the fill.
    let weight_cache_before = weights.cache_stats();
    // The capture probe: the warm-up step records every upload destination, and
    // the capture binds a page-locked page for each before it begins, because a
    // capture refuses the allocation a binding would make. The probe is a capture
    // path, not the default path: it forces the staged asynchronous copy on for
    // its own process, because a synchronous copy cannot enter a graph and the
    // pin plan is recorded by the staged upload. Turning the copy switch off
    // therefore does not remove this fix from the capture path.
    //
    // Two passes, and one of them is only an instrument. Index 0 is the warm-up
    // whose plan the capture is bound from. Index 1 is a second eager steady step
    // recorded into a plan of its own: the addresses it adds are the destinations
    // a one-pass warm-up misses, and that count is the item's structural
    // measurement. The capture at index 2 is bound from the warm-up plan alone,
    // so the second pass can never be the thing that fixes it.
    let mut pin_plan_destinations = 0usize;
    let mut warmup_plan: Vec<(usize, usize)> = Vec::new();
    let mut steady_plan: Vec<(usize, usize)> = Vec::new();
    // The same plans with each destination's upload count: a captured copy node
    // needs one page per upload to its destination.
    let mut warmup_plan_calls: Vec<(usize, usize, u64)> = Vec::new();
    let mut steady_plan_calls: Vec<(usize, usize, u64)> = Vec::new();
    let mut warmup_census = Value::Null;
    let mut steady_census = Value::Null;
    let mut steady_new = Value::Null;
    let mut steady_destinations = 0usize;
    // Where the capture sits. `2` is the two-pass instrument (warm-up plan at
    // index 0, steady coverage plan at index 1, capture at index 2) and is the
    // default. `1` is the one-pass placement (one warm-up, capture at index 1), which
    // the capture's original failure was measured at; it exists because a one-pass capture is
    // the case the position table has to serve, and a two-pass placement can hide
    // a one-pass gap behind the second pass's allocations.
    let probe_at = if torch_first {
        if std::env::var("DS41F_PROBE_AT").ok().as_deref()!=Some("0") {
            return Err("First-step Torch graph requires DS41F_PROBE_AT=0".into());
        }
        0
    } else if graph_arm {
        match std::env::var("DS41F_PROBE_AT").ok().as_deref() {
            None | Some("") | Some("2") => 2usize,
            Some("1") => 1usize,
            Some(other) => {
                return Err(format!("DS41F_PROBE_AT must be 1 or 2, got {other:?}"))
            }
        }
    } else {
        2
    };
    // The replay arm's ledger and product, filled at the capture step: the
    // attempt's JSON, the one launch's cost, and the report's summary block.
    let mut graph_attempt = Value::Null;
    let mut replay_ms: Option<f64> = None;
    let mut graph_summary: Option<Value> = None;
    // The rows the replay's state sync read back into the host mirror.
    let mut pre_rope_rows_read_back = 0usize;
    // The step's walk replaced by a replay, when this run is the replay arm and
    // the capture step has been handled.
    let mut replayed_step: Option<DecodeOutcome> = None;
    // WP5-c: the all-step replay arm's state. Empty and unused unless
    // `DS41F_REPLAY_ALL=1`. The handle owns the graph, its instantiation and the
    // capture stream for the whole loop; the scratch is the capture body's, so the
    // eager tail reads the buffers the graph wrote at the same addresses; the
    // ledger carries the per-step launch cost and the binding's page count.
    // The capture buffers must outlive the owner, also on an early error.
    let mut replay_all_scratch: Option<Scratch> = None;
    let mut replay_all_graph: Option<crate::graphprobe::ReplayGraph> = None;
    let mut replay_all_steps_ok: Vec<String> = Vec::new();
    let mut replay_all_ms: Vec<f64> = Vec::new();
    let mut replay_all_capture_ms: Option<f64> = None;
    // The all-step capture's node count, read from the handle between the close
    // and the instantiation (the same point, and the same meaning, as the
    // single-step attempt's `graph_nodes`). Without it this arm's block had no
    // count and a prediction about node counts could only be checked on the
    // other arm.
    let mut replay_all_nodes: Option<usize> = None;
    let mut replay_all_refill_pages = 0usize;
    // Every replayed step's refill ledger, in step order. The handle reports what
    // the pass wrote on each launch, so the arm block names the pass that ran
    // (`skipped`, `page_identity`, `source`, ...) instead of assuming one.
    let mut replay_all_refills: Vec<crate::graphprobe::RefillReport> = Vec::new();
    // WP5-d: the pages the capture bound, and every replayed step's restage
    // ledger. The bind list is the capture's own record of which page each H2D node
    // reads; the restage writes the current step's inputs into exactly those pages
    // before each launch.
    let mut replay_all_binds: Vec<crate::copystage::CaptureBind> = Vec::new();
    let mut replay_all_restages: Vec<RestagePass> = Vec::new();
    // The replay launch cost of the step being built, if that step was replayed.
    let mut replayed_ms_this_step: Option<f64> = None;
    // The refill ledger of the step being built, for its per-step record.
    let mut replayed_refill_this_step: Option<crate::graphprobe::RefillReport> = None;
    // The restage ledger of the step being built, for its per-step record.
    let mut replayed_restage_this_step: Option<Value> = None;
    let resident_reused=retained.is_some();
    let mut retained_signature=None;
    let mut retained_requests=0;
    let mut native_replays_before=0;
    if let Some((graph,scratch,steps_ok,binds,binding_pages,signature,requests))=retained {
        let native=graph.torch_model_info()?.ok_or("Resident graph lost its native owner")?;
        native_replays_before=native["real_replays"].as_u64().ok_or("Resident native replay counter is missing")?;
        if native_replays_before!=(gen - 1) as u64 * requests as u64 { return Err("Resident native replay counter is discontinuous".into()); }
        replay_all_nodes=graph.nodes();
        replay_all_refill_pages=binding_pages;
        replay_all_binds=binds;
        replay_all_steps_ok=steps_ok;
        replay_all_scratch=Some(scratch);
        replay_all_graph=Some(graph);
        retained_signature=Some(signature);
        retained_requests=requests;
        graph_summary=Some(json!({"mode":"replay_all","arm":"replay","verdict":"retained",
            "probe_at":0,"graph_nodes":replay_all_nodes,"capture_and_instantiate_ms":Value::Null,
            "capture_violations":0,"launches_per_step":1,"tail":"eagerly after every replay, outside the graph"}));
    }
    if graph_arm && !resident_reused {
        if gen < probe_at + 2 {
            return Err(format!(
                "decode: --graph {} at index {probe_at} needs --gen at least {}, got {gen}",
                if graph_probe { "probe" } else { "replay" },
                probe_at + 2
            ));
        }
        crate::copystage::force_async(true);
        crate::copystage::begin_pin_plan();
        // The captured compressor tail allocates; run it in the warm-up steps too
        // so its sizes and destinations are warmed before the capture.
        crate::layer0::set_warm_capture_tail(true);
    }
    let mut first_device_boundary_trace=None;
    if graph_first_diff && !resident_reused {graph_first_diff::install()?;}
    let mut torch_owner = if torch_model_graph && !resident_reused {
        if !torch_first && probe_at != 2 { return Err("Torch model graph diagnostic requires two eager plan steps".into()); }
        let owner=crate::graphprobe::TorchModelOwner::new(ep.as_ref().unwrap().rank as i32)?;
        if !torch_first { owner.warm_begin()?; }
        Some(owner)
    } else { None };
    let first_graph_seed_report = if torch_first && !resident_reused {
        if !device_top2 { return Err("First-step graph warm-up requires the device sampler".into()); }
        let owner=torch_owner.as_ref().ok_or("Missing first-step Torch warm owner")?;
        let warm=first_graph_seed::warm_restore(&geo,&topo,&mut weights,&mut caches,&tap_layers,ids,first.top1,owner)?;
        warmup_plan=warm.first.iter().map(|&(address,len,_)| (address,len)).collect();
        steady_plan=warm.second.iter().map(|&(address,len,_)| (address,len)).collect();
        pin_plan_destinations=warm.first.len();
        steady_destinations=warm.second.len();
        warmup_plan_calls=warm.first;
        steady_plan_calls=warm.second;
        Some(warm.record)
    } else { None };
    // The audit's second phase: the decode steps. The first step runs the
    // diagnostics, so the enumeration covers the first step too, not only the
    // steady state.
    ds41f_shim::stream::audit_reset();
    for index in 0..gen - 1 {
        replayed_ms_this_step = None;
        replayed_refill_this_step = None;
        replayed_restage_this_step = None;
        // The capture's placement, stated as code because it is the item.
        //
        // It sits after two throwaway eager steps (index 0, which runs the
        // diagnostics and warms the pool's classes, and index 1, which is the
        // steady pass the plan is measured against) and before the timed steps.
        //
        // The capture itself runs *before* this step's bracket, but *after* the
        // previous step's end, so it is inside the interval that ends at this
        // step's end. `step_ms` is that interval and `tpot_ms` is the mean of the
        // same series, which is what charges the capture window to the step it
        // happens in instead of leaving it in the gap between two brackets.
        // `step_bracket_ms` keeps the bracket's own duration and
        // `step_pre_bracket_ms` reports the charged part, so the capture is
        // visible rather than folded away.
        //
        // The probe stops here on purpose. The step it records is the step whose
        // device work the graph would hold; when the attempt is refused, the
        // caches have already been mutated by the layers that ran, so the
        // sequence cannot be continued and the probe's product is the refusal
        // itself, not a token vector. When it is captured, the replay path (the
        // pinned input pages refreshed before every launch) is the remaining
        // work and is reported as such rather than faked.
        // The step's scratch. One per step, as before; on the replayed step the
        // capture body's walk fills it and the tail below reads it, which is how
        // the tail sees the buffers the replay wrote rather than new ones.
        let mut walk_scratch = Scratch::new();
        if graph_arm && index == probe_at && !resident_reused {
            // The input this step would consume, and the position it would extend,
            // exactly as the loop's own body computes them below.
            let probe_position = prompt_tokens + index;
            let probe_input = match replay {
                Some(supplied) => supplied[index],
                None => tokens[index],
            };
            if sequence.len() == probe_position {
                sequence.push(probe_input);
            }
            caches.position = probe_position;
            let mut probe_sink = TapSink::collect();
            // The capture body's walk outcome. The walk advances the host-side
            // cache state exactly as the eager walk would; a capture records its
            // device work instead of running it, so the buffers it writes stay as
            // the previous step left them until the replay below launches once.
            // The replay arm keeps the outcome for the step's report.
            let mut replayed_walk: Option<DecodeOutcome> = None;
            // The binding. Index 0's plan is the one-pass warm-up; when the
            // two-pass instrument ran (index 1), its plan is the adjacent
            // position's destinations, and the union is bound. The union is the
            // delivery: the position table fixes the addresses, and two adjacent
            // positions cover the compressor's parity-dependent allocation set
            // measured on this port. The one-pass plan is still reported, and the
            // capture is not bound from it alone unless `DS41F_PROBE_AT=1`.
            let mut bind_plan = warmup_plan_calls.clone();
            if probe_at == 2 || torch_first {
                for (address, len, calls) in &steady_plan_calls {
                    match bind_plan.iter_mut().find(|(known, _, _)| known == address) {
                        Some(entry) => entry.2 = entry.2.max(*calls),
                        None => bind_plan.push((*address, *len, *calls)),
                    }
                }
            }
            // Twice the recorded length per destination: the metadata rows grow by
            // one row per step, and a page that is too short is a new allocation
            // inside the capture, which is the failure this pre-binding removes.
            let pin_plan = crate::graphprobe::prebind_pages(&bind_plan, 2);
            // The stopgap: warm the capture stream by running the gate once on
            // it before the capture begins, and discard the routing. The vendor
            // documents this as the supported use of the per-stream barrier
            // (`vendor/DeepGEMM/csrc/apis/mega_gate.hpp:19`); it is a workaround
            // for a vendor initialisation, not structural alignment, and the
            // default is off so the delivered path keeps the refusal it had.
            let warm_capture_gate = !torch_model_graph && matches!(
                std::env::var("DS41F_WARM_CAPTURE_GATE").ok().as_deref(),
                Some("1") | Some("true")
            );
            // The warm-up is run inside the capture body only on the all-step
            // arm, because `ReplayGraph::capture` has no warm phase; the flag
            // records that it has run once.
            let mut capture_stream_warmed = false;
            let mut probe_phase = |phase: crate::graphprobe::Phase| -> Result<(), String> {
                match phase {
                    crate::graphprobe::Phase::Warm => {
                        if !warm_capture_gate {
                            return Ok(());
                        }
                        // One token, the captured step's shape, on the lane the
                        // attempt installed. `warm_lane` is the call that refuses to
                        // run once a capture is recording, and this phase is before
                        // `cudaStreamBeginCapture`.
                        let lane = ds41f_shim::stream::current();
                        crate::lanewarm::warm_lane(&geo, &mut weights, lane, 1).map(|_| ())
                    }
                    crate::graphprobe::Phase::Capture => {
                        // The capture body runs on a stream the capture created and
                        // installed just now, not on the forward stream the lane was
                        // opened with: every call below - point 1 of the fork first -
                        // names the installed stream. Bind the lane's primary to it
                        // here, after that stream is installed and before the walk
                        // records anything, so the fork point and the join back are
                        // the primary's calls on the stream that is recording. The
                        // guard puts the forward stream back when the body ends,
                        // before the capture handle destroys the capture stream; the
                        // warm below still runs on the installed stream, which is the
                        // one that will record.
                        let _primary = match lane.as_ref() {
                            Some(lane) => {
                                Some(lane.bind_primary(ds41f_shim::stream::current())?)
                            }
                            None => None,
                        };
                        // WP5-c: `ReplayGraph::capture` has no warm phase. The
                        // vendor's per-stream barrier map is keyed by the stream
                        // the gate call runs on, so a warm on the caller's stream
                        // would initialize a different entry. The handle has just
                        // begun an (empty) capture on its own stream and installed
                        // that stream as the forward's; end the empty capture, run
                        // the documented one-call warm-up on the installed stream,
                        // and begin the real capture again on the same stream. Only
                        // the second capture's graph is instantiated below.
                        if replay_all && warm_capture_gate && !capture_stream_warmed {
                            capture_stream_warmed = true;
                            let empty = crate::cudamem::capture_end().map_err(|error| {
                                format!(
                                    "decode: {ENV_REPLAY_ALL}=1 could not end the handle's \
                                     empty capture before the vendor warm-up: {error}"
                                )
                            })?;
                            crate::cudamem::graph_destroy(empty);
                            let stream = ds41f_shim::stream::current();
                            crate::lanewarm::warm_lane(&geo, &mut weights, stream, 1)
                                .map(|_| ())?;
                            crate::cudamem::capture_begin(stream).map_err(|error| {
                                format!(
                                    "decode: {ENV_REPLAY_ALL}=1 could not begin the real \
                                     capture after the vendor warm-up: {error}"
                                )
                            })?;
                        }
                        walk_decode(
                            &geo,
                            &topo,
                            &sequence,
                            &mut weights,
                            &mut caches,
                            &mut probe_sink,
                            &tap_layers,
                            // The capture body writes no tap records on the replay arm:
                            // a tap is a host read and the guard refuses every D2H
                            // inside a capture. (The probe keeps its own switch, which
                            // the delivered path leaves off.)
                            verbose && !graph_replay,
                            false,
                            // The captured region ends before the model tail: the head and
                            // the argmax stay outside, as the reference keeps its sampler
                            // outside its graph.
                            false,
                            // No tail, so nothing reads the row; the flag is inert here
                            // and is written as the old path's value for clarity.
                            true,
                            &mut walk_scratch,
                            lane.as_ref(),
                        )
                        // The recording's own fork check: a body that ends with an open
                        // fork would make cudaStreamEndCapture fail (or, worse, replay a
                        // graph whose lane work nobody joined), so the run says so before
                        // the driver is asked to close the capture.
                        .and_then(|outcome| {
                            if let Some(lane) = lane.as_ref() {
                                lane.assert_joined("the capture body")?;
                            }
                            Ok(outcome)
                        })
                        .map(|outcome| {
                            replayed_walk = Some(outcome);
                            // The probe reads this buffer after each replay. The SWA
                            // ring is the step's per-layer store and its slot is the
                            // position's function, so a position refresh must show up
                            // in these bytes; the compressor page's slot is not.
                            // The compressed page is written where the window closes,
                            // so the compressor's own inputs (its lens page) move it.
                            // The compressor's context lengths are `start_len + t + 1`,
                            // i.e. the step's position plus one; the probe finds the
                            // pages whose first word is that value.
                            crate::graphprobe::set_step_position((caches.position + 1) as i32);
                            if let Some(state) = caches.sources.values().next() {
                                crate::graphprobe::set_output_probe(
                                    state.page.bytes.address(),
                                    state.page.bytes.bytes_len(),
                                );
                            }
                        })
                    }
                }
            };
            if replay_all {
                // The all-step arm. The handle owns the graph, its instantiation
                // and the capture stream for the whole loop; `replay_step` refills
                // the bound pages, launches once and synchronises, and the same
                // handle replays every later step. The capture step's own launch is
                // the first replay, so from here on the arm has one replay launch
                // per step.
                let violations_before = crate::copystage::stats().capture_violations;
                let capture_started = std::time::Instant::now();
                let captured = match (torch_model_graph, torch_owner.take()) {
                    (true, Some(owner)) => crate::graphprobe::ReplayGraph::capture_on_torch(&bind_plan,owner,&mut probe_phase),
                    (false, None) => crate::graphprobe::ReplayGraph::capture(&bind_plan,&mut probe_phase),
                    _ => Err("Torch model graph owner and selected backend disagree".into()),
                };
                let mut graph =
                    match captured {
                        Ok(graph) => graph,
                        Err(error) => {
                            // Loud, never an eager fallback: a capture that did not
                            // record has already advanced the host-side caches, so
                            // the sequence cannot be continued eagerly either.
                            let detail = format!(
                                "decode: {ENV_REPLAY_ALL}=1 capture at index {probe_at} \
                                 (position {probe_position}) failed: {error}"
                            );
                            write_replay_all_refusal(&out, probe_at, probe_position, &detail);
                            return Err(detail);
                        }
                    };
                replay_all_capture_ms = Some(capture_started.elapsed().as_secs_f64() * 1e3);
                // The capture's node count, read from the handle (which took it
                // between the close and the instantiation) outside the window the
                // line above measures, so the capture's own cost is untouched.
                replay_all_nodes = graph.nodes();
                // WP5-d: the capture's own record of which page each H2D node
                // reads. The restage writes the next step's inputs into exactly
                // these pages, so the mapping is the capture's, not a second
                // plan derived from destination order.
                replay_all_binds = crate::copystage::take_capture_binds();
                drop(probe_phase);
                // The handle's refill driver reads every bound page's *recorded
                // source* (WP5-b). Those addresses were recorded by the warm-up
                // steps, and a step's upload sources include per-step temporaries
                // (the position scalar, the embedding row, the metadata rows) that
                // are freed when the warm-up step ends; a launch that read them
                // would be undefined, not a second step. The plan is cleared here,
                // before the first launch, so the refill falls back to rewriting
                // each page with the bytes it holds -- exactly the pass the
                // delivered replay arm makes with `refresh_pages`. Every replay
                // therefore evaluates the capture step's inputs; refreshing the
                // pages with the new step's inputs is the remaining work, and the
                // report's `graph_replay_all.refills.mode` says so.
                let _ = crate::copystage::begin_pin_plan();
                let _ = crate::copystage::end_pin_plan();
                replay_all_refill_pages = replay_refill_pages(&bind_plan);
                // WP5-d: the capture step's own launch is a replay too, so it gets
                // the same restage pass. The pages already hold this step's bytes
                // (the capture body uploaded them), so the writes are a no-op in
                // content; running the pass here keeps the invariant "every
                // replay launch is preceded by a restage" and makes this step's
                // per-step record comparable with the later ones instead of a
                // special case.
                let restaged = restage_decode_step(
                    &geo,
                    &topo,
                    &mut weights,
                    &mut caches,
                    &sequence,
                    &replay_all_binds,
                )?;
                replayed_restage_this_step = Some(restaged.json());
                replay_all_restages.push(restaged);
                // `DS41F_REPLAY_REFILL=0` skips even the page-identity rewrite: the
                // pages then keep the capture step's bytes, which is the same
                // product without the copy. The handle reports which pass ran and
                // how many pages it covered either way.
                let observed_start = publication.is_some().then(std::time::Instant::now);
                let step = graph.replay_step_for_tail(replay_refill,ordered_torch_tail).map_err(|error| {
                    format!(
                        "decode: {ENV_REPLAY_ALL}=1 step {index} at position {probe_position} \
                         did not replay: {error}"
                    )
                })?;
                if let Some(start) = observed_start {
                    resident_replays.push(observe_historical_replay(start, &graph, historical_two_owner)?);
                }
                replay_all_ms.push(step.ms);
                replayed_ms_this_step = Some(step.ms);
                replay_all_refills.push(step.refill);
                replayed_refill_this_step = Some(step.refill);
                let violations = crate::copystage::stats()
                    .capture_violations
                    .saturating_sub(violations_before);
                let refill_mode = replay_refill_mode(&step.refill);
                graph_attempt = json!({
                    "mode": "replay_all",
                    "verdict": "captured",
                    // The same key and the same meaning as the single-step
                    // attempt's: the count cudaGraphGetNodes answered before the
                    // graph was instantiated.
                    "graph_nodes": replay_all_nodes,
                    "capture_and_instantiate_ms": replay_all_capture_ms,
                    "replay_ms": step.ms,
                    "capture_violations": violations,
                    "warm_capture_gate": warm_capture_gate,
                    "refill_enabled": step.refill.enabled,
                    "refill_mode": refill_mode,
                    "refill_pages": step.refill.pages,
                    "refilled_pages": step.refill.refilled,
                    "refill_from_source_pages": step.refill.from_source,
                    "refill_ms": step.refill.ms,
                    "launches": 1,
                    "launch_order": if ordered_torch_tail {
                        "optional refill, same-stream Torch enqueue, tail and existing output barrier"
                    } else if replay_refill {
                        "capture, instantiate, refill the bound pages, one graph_launch and device_sync"
                    } else {
                        "capture, instantiate, one graph_launch and device_sync (the refill pass is skipped)"
                    },
                });
                replay_ms = Some(step.ms);
                graph_summary = Some(json!({
                    "mode": "replay_all",
                    "arm": "replay",
                    "verdict": "captured",
                    "probe_at": probe_at,
                    // The all-step arm's node count, under the key the single-step
                    // arm's `graph` block uses, so one reader serves both and a
                    // prediction about node counts is checked on the arm it is
                    // about.
                    "graph_nodes": replay_all_nodes,
                    "rewritten_at_position": probe_position,
                    "capture_and_instantiate_ms": replay_all_capture_ms,
                    "replay_ms": replay_ms,
                    "refill_enabled": step.refill.enabled,
                    "refill_pages_per_step": step.refill.pages,
                    "binding_plan_pages_per_step": replay_all_refill_pages,
                    "refill_mode": refill_mode,
                    "refill_from_source_pages": step.refill.from_source,
                    "refill_ms": step.refill.ms,
                    "capture_violations": violations,
                    "warm_capture_gate": warm_capture_gate,
                    "launches_per_step": 1,
                    "launch_order": if ordered_torch_tail {
                        "optional refill, same-stream Torch enqueue, tail and existing output barrier"
                    } else if replay_refill {
                        "capture, instantiate, refill the bound pages, one graph_launch and device_sync"
                    } else {
                        "capture, instantiate, one graph_launch and device_sync (the refill pass is skipped)"
                    },
                    "tail": "eagerly after every replay, outside the graph",
                    "steps": "every step after the capture step is replayed, not walked; the token loop's `graph_replay_all` block carries the per-step launch costs",
                    "timing": "the capture and the instantiation run before this step's bracket and every replay launch sits inside it; step_bracket_ms excludes the capture, step_ms (the interval that ends at this step's end) charges it to this step, and replay_ms is the first launch's own cost",
                }));
                replay_all_graph = Some(graph);
            } else {
                let attempt = crate::graphprobe::attempt(
                    warm_capture_gate,
                    graph_probe,
                    &bind_plan,
                    &mut probe_phase,
                );
                if graph_probe {
                    return finish_graph_probe(
                        &out,
                        &attempt,
                        &pin_plan,
                        pin_plan_destinations,
                        &warmup_census,
                        &steady_census,
                        &steady_new,
                        steady_destinations,
                        prompt_tokens,
                        gen,
                        probe_position,
                    );
                }
                // The replay arm. The attempt made the capture, instantiated it,
                // refreshed the bound pages and launched the graph exactly once, so
                // the step's own device buffers now hold the replayed values; the
                // product is read the way the eager step reads it, by running the
                // tail eagerly on those buffers (outside the graph, as the reference
                // keeps its head and sampler outside its graph).
                graph_attempt = attempt.json();
                replay_ms = attempt.launch_ms;
                graph_summary = Some(json!({
                    "mode": "replay",
                    "arm": "replay",
                    "verdict": attempt.verdict,
                    // The refusal's own text, under the key the all-step arm's
                    // refusal ledger uses. A verdict of `refused` with no reason
                    // beside it sends a reader into the attempt sub-object for the
                    // one thing they came for.
                    "detail": attempt.detail,
                    "probe_at": probe_at,
                    // The capture's node count, so the gate can compare this run's
                    // graph with the next revision's without reading the attempt
                    // ledger: the number must not move unless the change says it
                    // does.
                    "graph_nodes": attempt.nodes,
                    "rewritten_at_position": probe_position,
                    "replay_ms": replay_ms,
                    "instantiate_ms": attempt.instantiate_ms,
                    "refresh_pages": attempt.refresh_pages,
                    // The refresh pass sits inside `replay_ms` and has never been
                    // separated from the launch. Without this pair a 38 ms replay step
                    // cannot be attributed to "page copying" or "the graph itself",
                    // which is what decides whether removing the pass (the reference
                    // writes metadata in place) is the lever.
                    "refresh_ms": attempt.refresh_ms,
                    "refresh_skipped": attempt.refresh_skipped,
                    "launch_ms": attempt.launch_ms,
                    "capture_violations": attempt.capture_violations,
                    "launches": 1,
                    "launch_order": "instantiate, refresh the bound pages, one graph_launch and device_sync",
                    "tail": "eagerly after the replay, outside the graph",
                    "timing": "the capture and the one launch run before this step's bracket: \
                                step_bracket_ms excludes them, step_ms (the interval that ends at \
                                this step's end) charges them to this step, and replay_ms is the \
                                launch's own cost",
                    "pre_rope_rows_read_back": pre_rope_rows_read_back,
                    "step_product_match": Value::Null,
                    "step_product_match_available": false,
                    "step_product_holds": "the replayed step's own product (steps[probe_at])",
                }));
                if attempt.verdict != "captured" || attempt.refresh_error.is_some() {
                    // A capture that did not record cannot be replaced by the eager walk:
                    // the capture body already advanced the host-side caches, so the
                    // sequence cannot be continued. The ledger is written before the error
                    // so the run's output names the refusal site, not only a line.
                    let ledger = json!({
                        "mode": "decode40-graph-replay",
                        "graph_arm": "replay",
                        "probe_at": probe_at,
                        "rewritten_at_position": probe_position,
                        // The refusal's text at the ledger's top level, as the
                        // all-step arm's refusal ledger carries it: a reader of
                        // this file sees why without opening the attempt.
                        "detail": attempt.detail,
                        "attempt": graph_attempt.clone(),
                        "verdict": attempt.verdict,
                    });
                    std::fs::create_dir_all(&out).ok();
                    if let Ok(text) = serde_json::to_string_pretty(&ledger) {
                        let _ = std::fs::write(out.join("graph-replay.json"), text);
                    }
                    return Err(format!(
                        "decode: --graph replay at index {probe_at} (position {probe_position}) did \
                         not replay the step: verdict={} detail={} refresh_error={:?} \
                         capture_violations={}",
                        attempt.verdict,
                        attempt.detail,
                        attempt.refresh_error,
                        attempt.capture_violations
                    ));
                }
            }
            let walk = replayed_walk.take().ok_or_else(|| {
                format!(
                    "decode: --graph replay at index {probe_at} captured the step but the capture \
                     body returned no walk"
                )
            })?;
            if replay_all {
                // The capture body's scratch is the graph's address space: the
                // replay launch wrote the same buffers, so the eager tail and every
                // later replay's tail must read them, not a fresh map of names. The
                // capture walk's step list is kept too: the graph re-executes those
                // entries on every step.
                replay_all_steps_ok = walk.steps_ok.clone();
                replay_all_scratch = Some(std::mem::replace(&mut walk_scratch, Scratch::new()));
            }
            let scratch: &mut Scratch = if replay_all {
                replay_all_scratch.as_mut().ok_or_else(|| {
                    format!(
                        "decode: {ENV_REPLAY_ALL}=1 lost the capture body's scratch before the \
                         tail"
                    )
                })?
            } else {
                &mut walk_scratch
            };
            let tail = run_decode_tail(
                &geo,
                &mut weights,
                scratch,
                &mut probe_sink,
                &tap_layers,
                topo.layers - 1,
                topo.layers,
                read_logits_row,
            )?;
            // The captured step advanced the host mirrors (`state.rows`,
            // `state.positions`) but wrote the pre-RoPE rows on the device only;
            // the eager remainder reads the host mirror, so the rows are read back
            // before the loop continues.
            pre_rope_rows_read_back = sync_pre_rope_after_replay(&mut caches)?;
            let mut steps_ok = walk.steps_ok;
            steps_ok.extend(tail.steps);
            replayed_step = Some(DecodeOutcome {
                layers: walk.layers,
                steps_ok,
                tail_norm: tail.tail_norm,
                logits: tail.logits,
                top2: tail.top2,
                attention: walk.attention,
                compressor_steps: walk.compressor_steps,
            });
        }
        let position = prompt_tokens + index;
        let input = match replay {
            Some(supplied) => supplied[index],
            None => tokens[index],
        };
        if sequence.len() == position {
            sequence.push(input);
        }
        if sequence.len() <= position || sequence[position] != input {
            return Err(format!(
                "decode: the sequence at {position} is {:?} but this step feeds {input}",
                sequence.get(position)
            ));
        }
        caches.position = position;
        weights.reset_stage_counters();
        let proc_before = proc_sample();
        // The pre-step barrier exists only to make the timing bracket start from a
        // quiescent device: the previous step already closed with its own
        // synchronisation, so a run that takes no measurement does not pay for a
        // second drain here. With DS41F_STEP_TIMING off the bracket is not read.
        if crate::steptime::enabled() {
            crate::cudamem::device_sync()?;
        }
        let started = std::time::Instant::now();
        let started_unix_ms = unix_ms();
        // The per-class snapshot is taken at the same instant as the step clock.
        // Both reads are zero when `DS41F_STEP_TIMING` is off, and the step's
        // class block is then null rather than a zero a reader could mistake for
        // a measurement. No extra synchronisation is introduced: the step is
        // already bracketed by the two device synchronisations below, and the
        // classes are the same ones the prompt-forward attribution reports.
        let step_cpu0 = crate::steptime::cpu_ns();
        let step_counters0 = crate::steptime::counters();
        // The allocation census files this step's requests against a boundary of
        // its own (`s2a` must mean the same thing in every layer for the
        // fingerprint comparison to be meaningful). No-op unless the census is on.
        crate::allocpool::step_begin(index, "decode_step");
        let weight_cache_step0 = weights.cache_stats();
        let mut step_sink = TapSink::collect();
        // The read-back table is per step: drop whatever the previous step (or the
        // prompt forward) left, so the rows describe this walk only.
        let _ = crate::steptime::take_d2h_sites();
        // The copy table is per step for the same reason: the acceptance asks
        // whether a synchronous transfer remains in the step, and the answer has
        // to describe one step, not the process.
        crate::copystage::reset_region();
        if index == 0 && crate::steptime::enabled() {
            // Every operator records into the legacy default stream, so the event
            // marks the first step's first queued operation and the closing event
            // below marks the last step's completion on the same timeline.
            device_span = crate::cudamem::DeviceSpan::start().ok();
        }
        if index == 0 && nsys_range {
            crate::cudamem::profiler_start().ok();
        }
        // The copy region: every transfer the decode entry makes on this step's
        // behalf is staged and asynchronous. Setup (the decode state built from the
        // prompt) is outside it and keeps the blocking primitive.
        let _copy_region = crate::copystage::StepRegion::begin();
        let decoded = match replayed_step.take() {
            // The replayed step: the forty layers are the graph's, and the tail
            // already ran eagerly on the buffers its one launch wrote.
            Some(decoded) => decoded,
            None => match replay_all_graph.as_mut() {
                // WP5-c: every step after the capture step is a replay launch plus
                // the eager tail, not a walk. The graph re-executes the capture
                // step's device work; the host walk is not run, so the step record
                // carries no host taps and the report's capture-time `sources` block
                // stays at the capture step's state.
                Some(graph) => {
                    // WP5-d: the graph re-executes the capture step's device work,
                    // but each captured copy node reads its page-locked source at
                    // launch time. Rewriting those pages with this step's token,
                    // position and metadata is what makes the replay evaluate the
                    // current step. The pass is host work and runs here, between
                    // two launches and outside every capture.
                    let restaged = restage_decode_step(
                        &geo,
                        &topo,
                        &mut weights,
                        &mut caches,
                        &sequence,
                        &replay_all_binds,
                    )?;
                    replayed_restage_this_step = Some(restaged.json());
                    replay_all_restages.push(restaged);
                    let observed_start = publication.is_some().then(std::time::Instant::now);
                    let step = graph.replay_step_for_tail(replay_refill,ordered_torch_tail).map_err(|error| {
                        format!(
                            "decode: {ENV_REPLAY_ALL}=1 step {index} at position {position} did \
                             not replay: {error}"
                        )
                    })?;
                    if let Some(start) = observed_start {
                        resident_replays.push(observe_historical_replay(start, graph, historical_two_owner)?);
                    }
                    replay_all_ms.push(step.ms);
                    replayed_ms_this_step = Some(step.ms);
                    replay_all_refills.push(step.refill);
                    replayed_refill_this_step = Some(step.refill);
                    let scratch = replay_all_scratch.as_mut().ok_or_else(|| {
                        format!(
                            "decode: {ENV_REPLAY_ALL}=1 step {index} has no scratch retained \
                             from the capture body"
                        )
                    })?;
                    let tail = run_decode_tail(
                        &geo,
                        &mut weights,
                        scratch,
                        &mut step_sink,
                        &tap_layers,
                        topo.layers - 1,
                        topo.layers,
                        read_logits_row,
                    )?;
                    let mut steps_ok = replay_all_steps_ok.clone();
                    steps_ok.extend(tail.steps);
                    DecodeOutcome {
                        layers: Vec::new(),
                        steps_ok,
                        tail_norm: tail.tail_norm,
                        logits: tail.logits,
                        top2: tail.top2,
                        attention: Vec::new(),
                        compressor_steps: Vec::new(),
                    }
                }
                None => walk_decode(
                    &geo,
                    &topo,
                    &sequence,
                    &mut weights,
                    &mut caches,
                    &mut step_sink,
                    &tap_layers,
                    verbose,
                    // The tap records are the replay arm's comparison, not the greedy
                    // sequence's product: the timed cell does not pay for them.
                    replaying,
                    // The eager step runs the tail: its logits row is the step's product.
                    true,
                    // The delivered arm computes the row's top-2 where the row is
                    // and reads five scalars; the evidence arm keeps the row.
                    read_logits_row,
                    &mut walk_scratch,
                    lane.as_ref(),
                )?,
            },
        };
        let before_sync_ns = started.elapsed().as_nanos();
        crate::cudamem::device_sync()?;
        if ordered_torch_tail {
            replay_all_graph.as_mut().ok_or("Missing ordered graph at output boundary")?.tail_barrier_completed()?;
        }
        if graph_first_diff && index==0 {
            if replay_all_ms.len()!=1 {return Err("Cannot read first graph trace without one real replay".into());}
            first_device_boundary_trace=Some(graph_first_diff::write(out,input,position)?);
        }
        crate::allocpool::step_end();
        let ended = std::time::Instant::now();
        let ended_unix_ms = unix_ms();
        // The step's two clocks. `elapsed_ms` is the bracket: the body's own
        // duration, from the bracket start to this end timestamp.
        // `step_interval` is the interval that ends here and begins at the
        // previous step's end, so the capture window that ran before this step's
        // bracket is charged to this step. `tpot_ms` averages that same series.
        let elapsed_ms = ended.duration_since(started).as_secs_f64() * 1e3;
        let step_interval = attribute_step_interval(previous_step_end, ended, elapsed_ms);
        let d2h_sites = crate::steptime::take_d2h_sites();
        let copy_sites = crate::copystage::take_region();
        let step_attribution = if crate::steptime::enabled() {
            let sample = crate::steptime::derive(
                index,
                "decode_step",
                started.elapsed().as_nanos(),
                before_sync_ns,
                crate::steptime::cpu_ns().saturating_sub(step_cpu0),
                step_counters0,
                crate::steptime::counters(),
            );
            step_attribution_json(&sample)
        } else {
            Value::Null
        };
        let stage = weights.stage_counters();
        let weight_cache_step1 = weights.cache_stats();
        let proc_after = proc_sample();
        // One of two products, never both. The row is present on the
        // evidence arm (and on the control), the five scalars on the delivered arm.
        let logits_row = match (decoded.top2.as_ref(), decoded.logits.as_deref()) {
            (_, Some(bytes)) => {
                if bytes.len() != row_bytes {
                    return Err(format!(
                        "decode: step {index} wrote {} logits bytes, expected {row_bytes}",
                        bytes.len()
                    ));
                }
                Some(bytes)
            }
            (Some(_), None) => None,
            (None, None) => {
                return Err(format!(
                    "decode: step {index} at position {position} produced neither a logits row \
                     nor its top-2 scalars"
                ))
            }
        };
        let top = match (decoded.top2.as_ref(), logits_row) {
            (Some(row_top2), _) => Top2::from_row_top2(row_top2)?,
            (None, Some(bytes)) => top2_row(bytes)?,
            (None, None) => unreachable!("the arm above refused this combination"),
        };
        let chosen = top.top1;
        let ready = std::time::Instant::now();
        token_readies.push(ready);
        if let Some(publication) = publication.as_mut().filter(|_| index + 2 == gen) {
            (publication.on_completion)(ready);
        }
        if let Some(supplied) = replay {
            if chosen != supplied[index + 1] {
                all_argmax_match = false;
            }
        }
        if index == 0 {
            if let Some(owner) = &torch_owner { owner.warm_end()?; }
        }
        tokens.push(chosen);
        // The delivered default leaves the digest to the deferred pass below;
        // only the measurement control takes this in-loop pass. A step whose row
        // was not read has no digest on any path, and the entry says so rather
        // than carrying an empty string a reader could mistake for a hash.
        let logits_sha256 = match (inline_evidence, logits_row) {
            (true, Some(bytes)) => tapio::sha256_hex(bytes),
            _ => String::new(),
        };
        let mut entry = json!({
            "index": index,
            "position": position,
            "input_token": input,
            "chosen_token": chosen,
            "top1": top.top1,
            "top2": top.top2,
            "top1_value": number_or_null(top.top1_value as f64),
            "top2_value": top.top2_value.map(|value| number_or_null(value as f64)),
            "margin": margin_or_null(&top),
            "ambiguous": top.ambiguous(),
            "logits_source": if logits_row.is_some() { "row" } else { "device_top2" },
            "logits_sha256": if logits_row.is_some() {
                json!(logits_sha256.clone())
            } else {
                Value::Null
            },
            // The attributed series the tpot figures average, and the bracket
            // the same step's body ran in. The pair is reported so the capture
            // charge is visible on the step it lands on.
            "step_ms": step_interval.step_ms,
            "step_bracket_ms": step_interval.bracket_ms,
            "step_pre_bracket_ms": step_interval.charged_ms,
            "started_unix_ms": started_unix_ms,
            "ended_unix_ms": ended_unix_ms,
            "attribution": step_attribution,
            "d2h_sites": d2h_sites_json(&d2h_sites),
            "copy_sites": copy_sites.json(),
            "copy_sync_calls": copy_sites.sync_calls,
            "steps_executed": decoded.steps_ok.len(),
            "extra_valid": extra_valid_per_layer(&decoded.attention),
            "moe_stage": stage_counters_json(&stage),
            // The non-expert set's per-step window: every weight-derived buffer a
            // step asks for should be a resident hit, so a non-zero `misses` here
            // names a site that the prestage does not cover.
            "device_weights": {
                "hits": weights.device_weight_hits(),
                "enabled": weights.device_weights_enabled(),
                "bytes": weights.device_weight_bytes(),
            },
            "weight_cache": {
                "hits": weight_cache_step1.hits.saturating_sub(weight_cache_step0.hits),
                "misses": weight_cache_step1.misses.saturating_sub(weight_cache_step0.misses),
                "refusals": weight_cache_step1.refusals.saturating_sub(weight_cache_step0.refusals),
            },
            "proc": {
                "minflt": proc_after.minflt.saturating_sub(proc_before.minflt),
                "majflt": proc_after.majflt.saturating_sub(proc_before.majflt),
                "rss_kb": proc_after.rss_kb,
                "mem_available_kb": proc_after.available_kb,
            },
        });
        if inline_evidence {
            // Kept for the same-run comparison below; the delivered report does
            // not carry this field because the pass is not taken.
            entry["logits_sha256_inline"] = json!(logits_sha256);
        }
        if index == probe_at && graph_replay {
            // The replayed step's ledger: what the capture cost, what the one
            // launch cost, and what product this arm actually holds. The eager
            // product at the same step is not in this process -- the step's
            // caches advance exactly once (the capture body's walk) and a second
            // walk at the same position is refused by the compressor's
            // produced-row guard -- so the comparison is the two arms' token
            // vectors from one device run, not a field here.
            entry["graph_arm"] = json!("replay");
            entry["graph_attempt"] = graph_attempt.clone();
            entry["replay_ms"] = replay_ms.map_or(Value::Null, number_or_null);
            entry["pre_rope_rows_read_back"] = json!(pre_rope_rows_read_back);
            entry["step_product_match"] = Value::Null;
            entry["step_product_match_available"] = json!(false);
            entry["step_product_holds"] = json!(
                "the replayed step's own product: chosen_token, top1/top2/margin and, on an arm \
                 that reads the row, logits_sha256 of the row the replay wrote"
            );
            entry["step_product_match_reason"] = json!(
                "the eager product at this step is not in this process: the step's caches \
                 advance exactly once, by the capture body's walk, and a second walk at the same \
                 position is refused by the compressor's produced-row guard. Run --graph off and \
                 --graph replay with identical arguments in one lease and compare \
                 generated_token_ids (and steps[i].logits_sha256 with DS41F_LOGITS_ROW=1)"
            );
        }
        if let Some(replay_ms) = replayed_ms_this_step {
            // The all-step arm's per-step ledger: this step's launch replaced the
            // walk, and this is that launch's own cost. The arm-level block is
            // `graph_replay_all` in the report. The refill ledger rides along, so a
            // skipped pass still names the pages it left alone.
            let mut block = json!({
                "replayed": true,
                "replay_ms": number_or_null(replay_ms),
            });
            if let Some(refill) = replayed_refill_this_step {
                block["refill"] = refill.json();
            }
            // WP5-d: the pages this step restaged before the launch, with the walk
            // steps whose staging helpers produced them. A step that restaged no
            // page still reports the block, so "zero pages" is a measurement and
            // not a missing field.
            if let Some(restage) = replayed_restage_this_step.take() {
                block["restage"] = restage;
            }
            entry["graph_replay_all"] = block;
        }
        if replaying {
            let row = logits_row.ok_or_else(|| {
                format!("decode: the replay pass needs step {index}'s logits row")
            })?;
            entry["same_state_prefill"] =
                compare_decode_row(&decoded, &capture, position, topo.layers, row, index == 1)?;
            if first_decode_export_requested && index==0 {
                first_decode_capture=Some(first_decode_export::capture(&decoded,position,input)?);
                if !first_decode_inputs_requested.taps().is_empty() {first_decode_input_capture=Some(first_decode_inputs::capture(&decoded, position, input, first_decode_inputs_requested)?);}
                if first_decode_mhc_requested {first_decode_mhc_capture=Some(first_decode_mhc::capture(&decoded,position,input)?);}
            }
        }
        if verbose {
            // A step whose row was not read has no digest; printing one would mean
            // reading the row the arm exists to avoid, so the field says `-` and
            // the manifest's `logits_evidence` block names the arm.
            let digest_text =
                logits_row.map_or_else(|| "-".to_string(), tapio::sha256_hex);
            println!(
                "DECODE40-GREEDY index={index} position={position} input={input} token={chosen} \
                 top1={} top2={} margin={} ambiguous={} step_ms={:.3} bracket_ms={elapsed_ms:.3} \
                 logits_sha256={} logits_source={}",
                top.top1,
                top.top2.map_or(-1i64, |value| value as i64),
                margin_or_null(&top),
                top.ambiguous(),
                step_interval.step_ms,
                digest_text,
                if logits_row.is_some() { "row" } else { "device_top2" },
            );
            // The same step in the shape an EP reader compares across ranks. One
            // line per rank per step: rank, token, margin and the step's valid
            // compressed-row counts. A rank whose hidden state or staging
            // diverged shows here before it shows in the sequence.
            println!(
                "DECODE40-RANK rank={} world={} mode=gen index={index} position={position} \
                 token={chosen} margin={} ambiguous={} extra_valid={:?} step_ms={:.3} \
                 bracket_ms={elapsed_ms:.3} logits_sha256={}",
                ep.as_ref().map_or(0, |config| config.rank),
                ep.as_ref().map_or(1, |config| config.world),
                margin_or_null(&top),
                top.ambiguous(),
                extra_valid_per_layer(&decoded.attention),
                step_interval.step_ms,
                digest_text,
            );
        }
        steps.push(entry);
        step_logits_rows.push(logits_row.map(|row| row.to_vec()));
        step_ends.push(ended);
        step_ms.push(step_interval.step_ms);
        step_bracket_ms.push(step_interval.bracket_ms);
        step_pre_bracket_ms.push(step_interval.charged_ms);
        // The next step's interval starts here.
        previous_step_end = Some(ended);
        decoded_last = Some(decoded);
        if graph_arm && !torch_first {
            if index == 0 {
                // The warm-up's plan. With the two-pass placement it is the first
                // half of the union; with the one-pass placement it is the whole
                // binding, which is exactly the case the item has to serve.
                pin_plan_destinations = crate::copystage::end_pin_plan();
                warmup_census = crate::copystage::pin_plan_census();
                warmup_plan = crate::copystage::pin_plan_entries();
                warmup_plan_calls = crate::copystage::pin_plan_entries_with_calls();
                if probe_at == 2 {
                    // The coverage instrument and the second half of the union: a
                    // second eager steady step at the adjacent position, recorded
                    // into a plan of its own. The compressor's row-boundary branch
                    // only runs on one parity of the position, so one pass cannot
                    // see both branches; the union can.
                    crate::copystage::begin_pin_plan();
                }
            } else if index == 1 && probe_at == 2 {
                steady_destinations = crate::copystage::end_pin_plan();
                steady_census = crate::copystage::pin_plan_census();
                steady_new = crate::copystage::pin_plan_new_since(&warmup_plan);
                steady_plan = crate::copystage::pin_plan_entries();
                steady_plan_calls = crate::copystage::pin_plan_entries_with_calls();
            }
        }
    }
    // The evidence pass: the retained logits rows are hashed here, after the
    // token loop, so the between-step interval pays only the clone. These are
    // the same bytes the in-loop path hashed. The control keeps its in-loop
    // digest and the two are compared in this process; the delivered default
    // produces the deferred digest alone.
    //
    // A step on the delivered arm retained no row, so there is nothing to
    // hash. Its digest stays null and `steps_without_a_digest` counts it, which is
    // what keeps an empty digest from being read as a pass.
    let mut inline_digests_compared = 0usize;
    let mut inline_digest_mismatches = 0usize;
    let mut steps_with_a_digest = 0usize;
    let mut steps_without_a_digest = 0usize;
    for (index, step) in steps.iter_mut().enumerate() {
        let row = step_logits_rows
            .get(index)
            .ok_or_else(|| format!("decode: step {index} has no retained-logits entry"))?;
        let Some(row) = row else {
            steps_without_a_digest += 1;
            step["logits_sha256"] = Value::Null;
            continue;
        };
        steps_with_a_digest += 1;
        let deferred = tapio::sha256_hex(row);
        let inline = step
            .get("logits_sha256_inline")
            .and_then(Value::as_str)
            .map(str::to_owned);
        if let Some(inline) = inline {
            inline_digests_compared += 1;
            let equal = inline == deferred;
            if !equal {
                inline_digest_mismatches += 1;
            }
            step["logits_sha256_inline_matches"] = json!(equal);
        }
        step["logits_sha256"] = json!(deferred);
    }
    // Closing event of the device bracket. `finish` records, waits for and
    // destroys both events; the value is the device timeline from before the
    // first step's first queued operation to after the last step's completion.
    let device_span_ms = device_span.and_then(|span| span.finish().ok());
    if nsys_range {
        crate::cudamem::profiler_stop().ok();
    }
    // The decode-phase cache accounting: the fill happened in the prompt
    // forward, so a nonzero miss count here is a tensor the cache did not cover
    // (a first-touch tensor or a cap refusal), not the ordinary cold read.
    let weight_cache_after = weights.cache_stats();
    weights.set_layer(0);
    let verify_started = std::time::Instant::now();
    let verified_weights = [
        "embed.weight",
        "head.weight",
        "layers.0.attn.kv_norm.weight",
        "layers.39.attn.kv_norm.weight",
        "layers.0.ffn.gate.bias",
        "layers.20.attn.compressor.norm.weight",
    ];
    let (weight_cache_verify, weight_cache_verification_reused) =
        if std::env::var("DS41F_R10_VERIFY_WEIGHT_CACHE_ONCE").as_deref() == Ok("1") {
            weights.verify_resident_weight_cache(&verified_weights)?
        } else {
            (weights.verify_weight_cache(&verified_weights)?, false)
        };
    let weight_cache_verification_ns =
        first_output_since_begin_ns(verify_started, std::time::Instant::now())?;
    if let Some(supplied) = replay {
        if tokens.len() != supplied.len() || tokens[..] != supplied[..] {
            all_argmax_match = false;
        }
    }

    // The per-token table: the first token comes from the prompt's last row,
    // token k >= 1 from decode step k-1's row.
    let mut per_token: Vec<Value> = Vec::with_capacity(gen);
    per_token.push(json!({
        "index": 0,
        "token_position": prompt_tokens,
        "logits_position": prompt_tokens - 1,
        "source": "prompt_row",
        "step": Value::Null,
        "token": tokens[0],
        "top1": first.top1,
        "top2": first.top2,
        "top1_value": number_or_null(first.top1_value as f64),
        "top2_value": first.top2_value.map(|value| number_or_null(value as f64)),
        "margin": margin_or_null(&first),
        "ambiguous": first.ambiguous(),
        "logits_sha256": tapio::sha256_hex(prompt_row),
        "step_ms": Value::Null,
    }));
    for (index, step) in steps.iter().enumerate() {
        per_token.push(json!({
            "index": index + 1,
            "token_position": prompt_tokens + index + 1,
            "logits_position": prompt_tokens + index,
            "source": "decode_step",
            "step": index,
            "token": step["chosen_token"],
            "top1": step["top1"],
            "top2": step["top2"],
            "top1_value": step["top1_value"],
            "top2_value": step["top2_value"],
            "margin": step["margin"],
            "ambiguous": step["ambiguous"],
            "logits_sha256": step["logits_sha256"],
            "step_ms": step["step_ms"],
        }));
    }
    let ambiguous_steps = per_token
        .iter()
        .filter(|token| token["ambiguous"].as_bool().unwrap_or(false))
        .count();

    if tokens.len() != gen {
        return Err("token_ready: generated token count differs from the request".into());
    }
    let token_ready_ns = token_readies
        .iter()
        .map(|ready| {
            let elapsed = ready
                .checked_duration_since(first_token_ready)
                .ok_or("token_ready: monotonic clock went backwards")?;
            u64::try_from(elapsed.as_nanos())
                .map_err(|_| "token_ready: relative timestamp overflow")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut token_ready = token_ready_metrics(&token_ready_ns, tokens.len(), steps.len())?;
    let prefill_ns = first_output_since_begin_ns(request_prefill_started, first_token_ready)?;
    token_ready["first_output_since_begin_ns"] = json!(prefill_ns);
    token_ready["prefill_wall_ns"] = json!(prefill_ns);
    token_ready["prefill_wall_ms"] = json!(prefill_ns as f64 / 1e6);
    token_ready["prefill_wall_definition"] = json!(
        "After engine initialization and warm-up, before request validation and prefill preparation, through first host token decision"
    );
    token_ready["replay_oracle_active"] = json!(replaying);
    let tpot_ms = if step_ends.len() >= 2 {
        let intervals = step_ends.len() - 1;
        let span = step_ends
            .last()
            .unwrap()
            .saturating_duration_since(*step_ends.first().unwrap());
        Some(span.as_secs_f64() * 1e3 / intervals as f64)
    } else {
        None
    };
    // The same span measured from the *second* step's end: the figure a captured
    // arm reports. Whether this window excludes the capture depends on where the
    // capture step sits, and `timing_selfcheck.capture_in_after_first_window`
    // names it. With the one-pass placement (`DS41F_PROBE_AT=1`) the capture is in
    // the interval that ends at step 1, so the window starts after it; with the
    // delivered two-pass placement (capture at index 2) the window starts at step
    // 1's end and still contains the capture step's interval.
    let tpot_ms_after_first = if step_ends.len() >= 3 {
        let intervals = step_ends.len() - 2;
        let span = step_ends
            .last()
            .unwrap()
            .saturating_duration_since(step_ends[1]);
        Some(span.as_secs_f64() * 1e3 / intervals as f64)
    } else {
        None
    };
    // The consistency ledger the report's gate reads. The two tpot figures are
    // means of the attributed series over the windows they divide, so the deltas
    // below check that the published per-step series and the published tpot
    // figures describe the same run. The bracket means sit beside them because
    // the bracket series excludes the host-side work each iteration does outside
    // its step body; the delta between the bracket mean and tpot_ms is that work
    // per interval, which is a measurement, not a defect: no time is missing
    // from `step_ms`.
    let mean_of = |values: &[f64]| -> Option<f64> {
        if values.is_empty() {
            None
        } else {
            Some(values.iter().sum::<f64>() / values.len() as f64)
        }
    };
    let delta_of = |mean: Option<f64>, figure: Option<f64>| -> Option<f64> {
        match (mean, figure) {
            (Some(mean), Some(figure)) => Some(mean - figure),
            _ => None,
        }
    };
    let agrees = |delta: Option<f64>| delta.map(|value| value.abs() <= TIMING_TOLERANCE_MS);
    let tpot_mean = mean_of(step_ms.get(1..).unwrap_or(&[]));
    let tpot_delta = delta_of(tpot_mean, tpot_ms);
    let bracket_mean = mean_of(step_bracket_ms.get(1..).unwrap_or(&[]));
    let bracket_delta = delta_of(bracket_mean, tpot_ms);
    let after_first_mean = mean_of(step_ms.get(2..).unwrap_or(&[]));
    let after_first_delta = delta_of(after_first_mean, tpot_ms_after_first);
    let after_first_bracket_mean = mean_of(step_bracket_ms.get(2..).unwrap_or(&[]));
    let after_first_bracket_delta = delta_of(after_first_bracket_mean, tpot_ms_after_first);
    // The series recomputed from the ends and the published one: they must be the
    // same values, which keeps a later edit from publishing a series that no
    // longer averages to the tpot figure it is reported beside.
    let attributed = attribute_step_series(&step_ends, &step_bracket_ms);
    let attributed_matches = attributed.len() == step_ms.len()
        && attributed
            .iter()
            .zip(step_ms.iter())
            .all(|(interval, published)| (interval.step_ms - published).abs() <= TIMING_TOLERANCE_MS);
    let capture_step = if graph_arm && probe_at < step_ms.len() {
        Some(probe_at)
    } else {
        None
    };
    let capture_step_ms = capture_step.and_then(|index| step_ms.get(index).copied());
    let capture_step_bracket_ms =
        capture_step.and_then(|index| step_bracket_ms.get(index).copied());
    let capture_charged_ms =
        capture_step.and_then(|index| step_pre_bracket_ms.get(index).copied());
    let capture_in_window = |first: usize| match capture_step {
        Some(index) => json!(index >= first),
        None => Value::Null,
    };
    let pre_bracket_total_ms: f64 = step_pre_bracket_ms.iter().sum();
    let timing_selfcheck = json!({
        "tpot_window": "steps[1..]",
        "tpot_intervals": if step_ms.len() >= 2 { step_ms.len() - 1 } else { 0 },
        "tpot_ms": tpot_ms.map_or(Value::Null, number_or_null),
        "mean_step_ms": tpot_mean.map_or(Value::Null, number_or_null),
        "delta_ms": tpot_delta.map_or(Value::Null, number_or_null),
        "agree": agrees(tpot_delta),
        "tpot_after_first_window": "steps[2..]",
        "after_first_intervals": if step_ms.len() >= 3 { step_ms.len() - 2 } else { 0 },
        "tpot_ms_after_first": tpot_ms_after_first.map_or(Value::Null, number_or_null),
        "mean_step_ms_after_first": after_first_mean.map_or(Value::Null, number_or_null),
        "after_first_delta_ms": after_first_delta.map_or(Value::Null, number_or_null),
        "after_first_agree": agrees(after_first_delta),
        "tolerance_ms": TIMING_TOLERANCE_MS,
        "mean_step_bracket_ms": bracket_mean.map_or(Value::Null, number_or_null),
        "bracket_delta_ms": bracket_delta.map_or(Value::Null, number_or_null),
        "mean_step_bracket_ms_after_first": after_first_bracket_mean.map_or(Value::Null, number_or_null),
        "after_first_bracket_delta_ms": after_first_bracket_delta.map_or(Value::Null, number_or_null),
        "pre_bracket_total_ms": number_or_null(pre_bracket_total_ms),
        "published_series_matches_attribution": attributed_matches,
        "capture_step": capture_step.map_or(Value::Null, |index| json!(index)),
        "capture_step_ms": capture_step_ms.map_or(Value::Null, number_or_null),
        "capture_step_bracket_ms": capture_step_bracket_ms.map_or(Value::Null, number_or_null),
        "capture_charged_ms": capture_charged_ms.map_or(Value::Null, number_or_null),
        "capture_first_replay_ms": replay_ms.map_or(Value::Null, number_or_null),
        "capture_in_tpot_window": capture_in_window(1),
        "capture_in_after_first_window": capture_in_window(2),
        "method": "step_ms is the interval that ends at each step's end and starts at the previous                    step's end; the first step's interval is its own bracket. tpot_ms divides the                    span from the first end to the last, so mean(step_ms[1..]) is tpot_ms and                    mean(step_ms[2..]) is tpot_ms_after_first, up to floating-point addition.                    step_bracket_ms is the same step's body duration and step_pre_bracket_ms is                    the part of the interval outside it: the capture window on the capture step,                    the evidence pass's digest and the step record's construction on every step.",
        "why_the_bracket_mean_is_lower": "a bracket starts after the step's pre-step setup and                    ends at its closing synchronisation, so it excludes the host work each                    iteration does outside it. That work is inside the tpot window, so the                    interval series is the one that averages to tpot_ms; the bracket series is                    the one to read for the step body's own cost.",
    });
    let step_identical: Vec<bool> = steps
        .iter()
        .map(|step| {
            step["same_state_prefill"]["identical"]
                .as_bool()
                .unwrap_or(false)
        })
        .collect();
    let all_steps_identical = !steps.is_empty() && step_identical.iter().all(|value| *value);
    let step_two_identical = steps
        .get(1)
        .and_then(|step| step["same_state_prefill"]["identical"].as_bool());

    let source_rows: Vec<Value> = caches
        .sources
        .iter()
        .map(|(source, state)| {
            json!({
                "source": source,
                "ratio": state.ratio,
                "rows": state.rows,
                "page": state.page.page,
                "block_stride": state.page.block_stride,
                "record_bytes": PACKED_KV_BYTES_PER_TOKEN,
                "positions": state.positions,
            })
        })
        .collect();
    // The phase's fork check, once more, before the recording is closed and
    // reported: a fork point left open is the failure the whole ledger exists for.
    if let Some(lane) = lane.as_ref() {
        lane.assert_joined("the decode phase")?;
    }
    let decode_stream_audit = ds41f_shim::stream::audit_snapshot();
    crate::streamaudit::log_line("decode", &decode_stream_audit);
    let last = decoded_last.ok_or("decode: the greedy sequence ran no decode step")?;
    let weight_cache = weight_cache_json(
        &weights.cache_stats(),
        weight_cache_after.hits.saturating_sub(weight_cache_before.hits),
        weight_cache_after.misses.saturating_sub(weight_cache_before.misses),
        weight_cache_after.refusals.saturating_sub(weight_cache_before.refusals),
        &weight_cache_verify,
    );
    // The literal's two arm-dependent blocks are built here: the macro's
    // expansion depth is finite, and the timing self-check and the two step
    // series already sit in it.
    let same_state_prefill = if replaying {
        json!({
            "available": true,
            "prefill_tokens": sequence_len,
            "state_from_rows": prompt_tokens,
            "state_provenance": "the decode state is built from the first prompt_tokens rows of this prefill; the rows after them are the reference, not part of the state",
            "all_steps_identical": all_steps_identical,
            "step_two_identical": step_two_identical,
            "steps_identical": step_identical,
            "step_two": steps.get(1).map(|step| step["same_state_prefill"].clone()),
        })
    } else {
        json!({
            "available": false,
            "reason": "the generation pass does not know the sequence before it runs; rerun with --replay <the generated ids> to compare against a prefill that contains them",
        })
    };
    let replay_match = match replay {
        Some(supplied) => json!({
            "supplied": supplied,
            "first_token_matches": first_token_matches,
            "all_argmax_match": all_argmax_match,
            "match": all_argmax_match && tokens[..] == supplied[..],
        }),
        None => Value::Null,
    };
    let (prompt_row_fingerprint,deferred_fingerprint_ns) = match prompt_row_fingerprint {
        Some(report) => (report,0),
        None => {
            let start=std::time::Instant::now();
            let report=row_fingerprint(&capture,prompt_tokens-1,topo.layers)?;
            (report,first_output_since_begin_ns(start,std::time::Instant::now())?)
        }
    };
    let mut report = json!({
        "mode": if replaying { "decode40-replay" } else { "decode40-generate" },
        "producer": "ig-cli-v41f model40 --decode --gen",
        "backend": layer0::backend_name(),
        "cuda_ops_active": layer0::cuda_ops_active(),
        "ep": ep_manifest(&weights, &geo, ep.as_ref()),
        "engine_session": weights.ep_session_json(),
        "sampling": {
            "rule": "argmax with the lowest index on a tie",
            "ambiguity_window": AMBIGUITY_WINDOW,
            "temperature_clamp": TEMPERATURE_CLAMP,
            "ambiguity_rule": "a step whose top1 - top2 <= 2.15e-4 is marked ambiguous, listed and never counted as a disagreement",
        },
        "prompt_tokens": prompt_tokens,
        "generated": gen,
        "decode_steps": steps.len(),
        "generated_token_ids": tokens,
        // The step's second lane, or null on the delivered single-lane run: a run
        // that never opened one must not gain a key that says otherwise.
        "decode_lane": lane.as_ref().map(|lane| json!({
            "line": lane.describe(),
            "warm": lane_warm.as_ref().map(|warm| warm.describe()),
        })),
        "input_sha256": model40::ids_sha256(ids),
        "sequence_sha256": tapio::sha256_hex(&u32_bytes(&sequence)),
        "boundary": caches.boundary,
        "layers": topo.layers,
        "swa_geometry": caches.swa_geo.json(0, caches.boundary),
        "swa_checks": swa_checks,
        "compressor_checks": compress_checks,
        "sources": source_rows,
        "tpot_ms": tpot_ms.map_or(Value::Null, |value| number_or_null(value)),
        "tpot_intervals": if steps.len() >= 2 { steps.len() - 1 } else { 0 },
        "tpot_definition": "the interval from the first decode step to the last divided by the number of intervals; the reference harness computes (decode_times[-1] - decode_times[0]) / (len(decode_times) - 1)",
        "device_span": {
            "available": device_span_ms.is_some(),
            "ms": device_span_ms,
            "per_step_ms": device_span_ms.map(|ms| ms / (steps.len().max(1) as f64)),
            "steps": steps.len(),
            "method": "cudaEventRecord before the first decode step and after the last on the forward's stream; cudaEventElapsedTime after cudaEventSynchronize. The span covers queued device work and device idle between steps, not host-only work between steps.",
        },
        "step_ms": step_ms,
        "alloc_pool": crate::allocpool::stats_json(),
        "alloc_census": crate::allocpool::census_json(),
        "copy_stats": crate::copystage::stats_json(),
        "per_token": per_token,
        "ambiguous_steps": ambiguous_steps,
        "steps": steps,
        "prompt_row": prompt_row_fingerprint,
        "same_state_prefill": same_state_prefill,
        "replay": replay_match,
        "steps_executed": last.steps_ok.len(),
        "attention": last.attention,
        "compressor_steps": last.compressor_steps,
        "stage_cache": {
            "enabled": weights.stage_cache_enabled(),
            "bytes": weights.stage_cache_bytes(),
            "reverify": &cache_reverify,
        },
        "device_stage": weights.device_stage_json(),
        "device_weights": weights.device_weights_json(),
        "weight_cache": weight_cache,
    });
    // The timing attribution, added outside the `json!` literal for the same
    // reason as the tables below: the macro expansion depth is finite. `step_ms`
    // (the attributed interval series) stays in the literal beside `tpot_ms`;
    // the bracket series, its definition and the self-check are attached here.
    report["step_ms_definition"] = json!(
        "the interval that ends at each decode step's end and starts at the previous step's          end (the first step's is its own bracket); the capture window that runs before a          captured step's launch is inside that step's interval, so mean(step_ms[1..]) is          tpot_ms and mean(step_ms[2..]) is tpot_ms_after_first; timing_selfcheck carries the          means and the deltas"
    );
    report["step_bracket_ms"] = json!(step_bracket_ms);
    report["step_bracket_ms_definition"] = json!(
        "the step body's own duration, from the bracket start to the end timestamp; it excludes          the capture window and the host-side work each iteration does outside the body"
    );
    report["step_pre_bracket_ms"] = json!(step_pre_bracket_ms);
    report["step_pre_bracket_ms_definition"] = json!(
        "the part of step_ms the bracket does not cover (step_ms - step_bracket_ms); on the          capture step this is the capture window"
    );
    report["timing_selfcheck"] = timing_selfcheck;
    if let (Some(fingerprint), Some(verify), Some(seed), Some(state)) = (fingerprint_end, verify_end, seed_end, state_end) {
        let rechecked_bytes = if reused_stage_proof {0} else {
            cache_reverify["rows"].as_array().into_iter().flatten().filter_map(|r| r["bytes"].as_u64()).sum::<u64>()
        };
        token_ready["first_gap_phases"] = json!({
            "fingerprint_ns":first_output_since_begin_ns(first_token_ready,fingerprint)?,
            "stage_verify_ns":first_output_since_begin_ns(fingerprint,verify)?,
            "build_request_state_ns":first_output_since_begin_ns(verify,state)?,
            "build_seed_ns":first_output_since_begin_ns(verify,seed)?,
            "reset_retained_state_ns":first_output_since_begin_ns(seed,state)?,
            "stage_verify_once":verify_stage_once,"stage_proof_reused":reused_stage_proof,
            "stage_cache_revision":revision,"stage_rechecked_bytes":rechecked_bytes,
        });
    }
    report["token_ready"] = token_ready;
    if let Some(timing) = seed_build_timing {
        report["seed_build_timing"] = timing;
        if bound_tables {
            report["seed_build_timing"]["bound_tables"] = json!(true);
        }
    }
    if let Some(prefill) = prefill_timing.as_ref() {
        model40::write_attribution(&mut report, prefill);
        report["prefill_attribution"]["region_wall_ns"] = json!(prefill.wall_ns);
    }
    if seed_and_fingerprint_only {
        report["prefill_capture_scope"] = json!({
            "seed_and_fingerprint_only": true,
            "compress_normed_sources": capture.attn_normed.len(),
        });
    }
    if last_context_row {
        report["prefill_capture_scope"]["last_context_row"] = json!(true);
    }
    if last_bf16_rows {
        report["prefill_capture_scope"]["last_bf16_rows"] = json!(true);
    }
    if let Some(first) = capture.swa_seed_first_row {
        report["prefill_capture_scope"]["swa_seed_first_row"] = json!(first);
    }
    if !capture.prefill_chunks.is_empty() {
        report["prefill_chunks"] = json!(capture.prefill_chunks);
    }
    report["prefill_logits_capture"] = json!({
        "last_only": prefill_last_logits_only,
        "rows": prefill_logits_capture_bytes / row_bytes,
        "bytes": prefill_logits_capture_bytes,
    });
    report["prompt_fingerprint_timing"]=json!({"deferred_until_after_last_token":defer_prompt_fingerprint,
        "after_last_token_ns":deferred_fingerprint_ns});
    report["weight_cache_verification"] = json!({
        "reused": weight_cache_verification_reused,
        "elapsed_ns": weight_cache_verification_ns,
    });
    // The process's copy table, with the per-step rows already in `steps`. Added
    // outside the `json!` literal because the macro expansion depth is finite and
    // this table is itself a nested array.
    report["copy_total"] = crate::copystage::total().json();
    // The decode buffer cache's counters, attached here for the same
    // reason as `copy_total`.
    report["decode_buffer_cache"] = decode_buffer_cache_json();
    // The evidence path: where the retained rows were hashed, and in the control
    // arm, the byte-for-byte comparison of the in-loop and deferred digests.
    report["step_evidence"] = json!({
        "hash_path": if inline_evidence { "inline_and_deferred" } else { "deferred" },
        "verbose_lines": verbose,
        "rows_hashed_after_loop": steps_with_a_digest,
        "steps_without_a_digest": steps_without_a_digest,
        "inline_digests_compared": inline_digests_compared,
        "inline_digest_mismatches": inline_digest_mismatches,
        "definition": "the delivered arm's rows are hashed once after the token loop when the arm read them; `DS41F_STEP_HASH_INLINE=1` restores the in-loop pass and the verbose block, and the two digests are compared here before the report is written. A step whose row was not read has a null digest and is counted in steps_without_a_digest",
    });
    // Which arm this run is, stated in the manifest instead of inferred
    // from a file that is not there. The acceptance compares eight logits digests
    // (the prompt row and seven decode steps) on the evidence arm; the delivered
    // arm reads no decode-step row, so it reports zero step digests and names the
    // switch that produces them rather than reporting an empty digest as a pass.
    report["logits_evidence"] = json!({
        "device_top2_env": ENV_DEVICE_TOP2,
        "device_top2": device_top2,
        "row_env": ENV_LOGITS_ROW,
        "row_requested": row_evidence,
        "read_logits_row": read_logits_row,
        "top2_entry": match top2_entry {
            ds41f_shim::top2::Dispatch::CompiledKernel => "compiled_kernel",
            ds41f_shim::top2::Dispatch::HostOracle => "host_oracle",
        },
        "decode_step_arm": if steps.is_empty() {
            "none"
        } else if steps_without_a_digest == 0 {
            "host_row"
        } else if steps_with_a_digest == 0 {
            "device_top2_scalars"
        } else {
            "mixed"
        },
        "decode_steps": steps.len(),
        "decode_step_rows_read": steps.len() - steps_without_a_digest,
        "decode_step_digests": steps_with_a_digest,
        "prompt_row_digests": 1,
        "digests_available": steps_with_a_digest + 1,
        "digests_accepted": 1 + steps.len(),
        "evidence_arm": format!(
            "{ENV_LOGITS_ROW}=1 (--replay and {ENV_STEP_HASH_INLINE}=1 imply the same arm)"
        ),
        "definition": "a logits digest is a hash of the row's f32 bytes, so only an arm that read the row can produce one; `decode_step_arm` says which body decided the tokens and `decode_step_digests` says how many of the accepted arm's 1 + decode_steps digests this run actually computed",
    });
    // The item's enumeration: one snapshot for the prompt forward and one for the
    // decode steps, each carrying the call lines whose stream was not the
    // forward's. Zero off-expected lines is the assertion; the list beside it is
    // what makes the assertion checkable rather than a claim.
    report["stream_audit"] = json!({
        "prefill": crate::streamaudit::to_json(&prefill_stream_audit),
        "decode": crate::streamaudit::to_json(&decode_stream_audit),
    });
    // The captured arm's figures, added outside the literal because the macro's
    // expansion depth is finite. `tpot_ms_after_first` is the second window a
    // captured arm reports; `timing_selfcheck` states which steps it covers and
    // whether the capture step's interval is inside it (see the window's own
    // comment above).
    report["tpot_ms_after_first"] =
        tpot_ms_after_first.map_or(Value::Null, |value| number_or_null(value));
    report["tpot_after_first_definition"] = json!(
        "the span from the second decode step's end to the last divided by the remaining \
         intervals. With the one-pass placement (DS41F_PROBE_AT=1) the capture sits in the \
         interval that ends at step 1, so this window starts after it; with the delivered \
         two-pass placement (capture at index 2) the window still contains the capture step's \
         interval. timing_selfcheck.capture_in_after_first_window names which"
    );
    // The captured arm's ledger, or the eager arm's own statement. Only the replay
    // arm sets `graph_summary`; the probe writes its own report and returns above.
    report["graph"] = graph_summary.take().unwrap_or_else(|| {
        json!({
            "mode": "off",
            "reason": "the captured arm is a separate run (`--graph probe`); this arm is the eager \
                       control a captured arm is compared against",
        })
    });
    // WP5-c: the all-step replay arm's block, present only when the switch is on.
    // It carries the launch cost of every replayed step, the binding's page count
    // and the one property that decides whether the arm's token vector can match
    // the control: the refill mode.
    if replay_all {
        let mut sorted = replay_all_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
        let median = if sorted.is_empty() {
            Value::Null
        } else {
            let n = sorted.len();
            let value = if n % 2 == 1 {
                sorted[n / 2]
            } else {
                (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
            };
            number_or_null(value)
        };
        // The refill ledger, summed from the handle's own reports. `pages` is what
        // the pass walked (or would have walked when the switch is off), `refilled`
        // what it wrote and `from_source` what it drew from a recorded source; a
        // skipped pass reports zero for the last two and the same page count, so
        // the two arms' page surfaces remain comparable.
        let refill_pages_per_step =
            replay_all_refills.first().map_or(replay_all_refill_pages, |report| report.pages);
        let refill_pages_total: usize = replay_all_refills.iter().map(|report| report.pages).sum();
        let refilled_total: usize = replay_all_refills.iter().map(|report| report.refilled).sum();
        let from_source_total: usize =
            replay_all_refills.iter().map(|report| report.from_source).sum();
        let torch_model_owner = if torch_model_graph {
            let graph=replay_all_graph.as_mut().ok_or("Missing Torch model graph after the decode loop")?;
            let mut owner=if resident_graph {graph.torch_model_info()?} else {graph.finish_torch_model()?}
                .ok_or("Torch diagnostic lost the native graph owner")?;
            let native_total=owner["real_replays"].as_u64().ok_or("Missing native replay counter")?;
            let count=native_total.checked_sub(native_replays_before).ok_or("Native replay counter moved backwards")?;
            if count!=replay_all_ms.len() as u64 || replay_all_ms.len()!=gen-1-probe_at {
                return Err("Torch model replay count differs from the actual launch ledger".into());
            }
            if resident_graph {
                owner["cumulative_replays"]=json!(native_total);
                owner["real_replays"]=json!(count);
            }
            Some(owner)
        } else { None };
        let refill_ms_total: f64 = replay_all_refills.iter().map(|report| report.ms).sum();
        let refill_mode = match replay_all_refills.first() {
            Some(report) => replay_refill_mode(report),
            None if replay_refill => "no_replay",
            None => "skipped",
        };
        // WP5-d's ledger, summed from each restage pass's own report. The per-step
        // page count is the first replayed step's (every step runs the same walk
        // order, so a differing count is itself a finding and the per-step list
        // carries it); a destination is only counted when its page was written.
        let restage_pages_per_step =
            replay_all_restages.first().map_or(0, |pass| pass.report.pages);
        let restage_pages_total: usize =
            replay_all_restages.iter().map(|pass| pass.report.pages).sum();
        let restage_bytes_total: u64 =
            replay_all_restages.iter().map(|pass| pass.report.bytes).sum();
        let restage_ms_total: f64 =
            replay_all_restages.iter().map(|pass| pass.report.ms).sum();
        let restage_unmapped_total: usize =
            replay_all_restages.iter().map(|pass| pass.report.unmapped).sum();
        let restage_exhausted_total: usize =
            replay_all_restages.iter().map(|pass| pass.report.exhausted).sum();
        let restage_unplanned_total: usize =
            replay_all_restages.iter().map(|pass| pass.report.unplanned).sum();
        let restage_sites = replay_all_restages
            .first()
            .map(|pass| pass.report.sites.clone())
            .unwrap_or_default();
        report["graph_replay_all"] = json!({
            "enabled": true,
            "env": ENV_REPLAY_ALL,
            "env_refill": crate::graphprobe::ENV_REPLAY_REFILL,
            "refill_enabled": replay_refill,
            "arm": "replay",
            "capture_index": probe_at,
            // The capture's node count, under the same key and with the same
            // meaning as the single-step arm's `graph` block: read from the
            // capture before the instantiation, so it describes the recorded
            // body and moves only when the recorded work moves.
            "graph_nodes": replay_all_nodes,
            "capture_and_instantiate_ms": replay_all_capture_ms.map_or(Value::Null, number_or_null),
            "steps_replayed": replay_all_ms.len(),
            "first_replayed_step": probe_at,
            "last_replayed_step": (probe_at + replay_all_ms.len()).saturating_sub(1),
            "replay_ms": replay_all_ms,
            "replay_ms_median": median,
            "refills": {
                "enabled": replay_refill,
                "pages_per_step": refill_pages_per_step,
                "binding_plan_pages": replay_all_refill_pages,
                "pages_total": refill_pages_total,
                "refilled_total": refilled_total,
                "from_source_total": from_source_total,
                "refill_ms_total": number_or_null(refill_ms_total),
                "per_step": replay_all_refills.iter().map(|report| report.json()).collect::<Vec<_>>(),
                "mode": refill_mode,
                "source_refill": from_source_total > 0,
                "counted_from": "the replay handle's own report: one walk of the binding plan per launch, with the pages it wrote and the pages it drew from a recorded source",
                "why": "the WP5-b refill driver reads every bound page's recorded source address. The plan's sources are warm-up-step pointers and include per-step temporaries that are freed when the warm-up step ends, so this arm clears the plan before the first launch and the refill rewrites each page with the bytes it already holds (the delivered replay arm's refresh pass). DS41F_REPLAY_REFILL=0 skips even that pass: no page is read or written, and the same page count is reported so the two arms' surfaces are comparable. Refreshing the pages with the new step's inputs is the remaining work; until then every replay evaluates the capture step.",
            },
            "restage": {
                "enabled": true,
                "mode": "the eager walk's own staging helpers run for the current step before every replay, and each upload writes the page the captured H2D node reads",
                "pages_per_step": restage_pages_per_step,
                "pages_total": restage_pages_total,
                "bytes_total": restage_bytes_total,
                "ms_total": number_or_null(restage_ms_total),
                "unmapped_calls_total": restage_unmapped_total,
                "exhausted_calls_total": restage_exhausted_total,
                "unplanned_calls_total": restage_unplanned_total,
                "pages_per_site": restage_sites.iter().map(|(site, pages)| {
                    json!({"site": site, "pages": pages})
                }).collect::<Vec<_>>(),
                "per_step": replay_all_restages.iter().map(RestagePass::json).collect::<Vec<_>>(),
                "counted_from": "the capture's own bind record: one entry per H2D node the captured step recorded, with the page that node reads and the call site that asked for it. A restage call at the same (destination, site) writes that page, so the count is the number of the graph's input pages this arm actually refreshed",
                "not_restaged": [
                    "the indexer's two capacity-wide rope tables (i1.index_q_cos / i1.index_k_cos, one page per indexer layer each): row p of either table is a function of p alone, and on a captured page both are uploaded at caches.cos_rows_capacity, so every step's table is the same bytes and the capture's copy is the one write those pages need. The pass leaves them alone and still writes the site's other two operands: the query position scalar, which does move with the step, and the source rows' positions row. Two pages per indexer layer, which is the whole of this pass's page-count drop",
                    "the load-time constants the captured step bound while it built state a decode step never rebuilds (the Engram projection's fp8 weight and f32 scale table when the resident weight set does not hold them, the fused gate table, the packed scale tables): their bytes do not depend on the position, and the refill pass's page_identity rewrite is the correct treatment for them",
                    "the pages whose only writer is the graph: every captured kernel's output, and the Engram fetch's receive region on the resident path, which the fetch kernel writes on the device. A replay re-executes that writer, so a host rewrite would fight the graph; the restage covers the H2D inputs, not the device products",
                ],
                "why": "WP5-c measured that a replay evaluates the capture step because the per-step input pages are never restaged. This pass closes the host-staging half for the token, position and metadata rows whose values the replay loop already derives, using the walk's own helpers; the pages are the ones the capture bound, not a second staging path. The device half stays the graph's. The WP4 arm reported exactly one zero-page site, e1_engram_hash: that was the checkpoint-gather fetch's two receive pages, which the fetch built per call (Buffer::from_bytes), so no captured page could be restaged and the FFN read the capture step's Engram rows. WP5-i stages them with model40::stage_engram_fetch from the position-derived row set, into the layer's standing pair (Weights::engram_fetch_pages_mut), so the site now reports pages. The resident path's index page is EngramResident::stage_index_rows from the same row set, also called here.",
            },
            "host_walk": "the device half is not run on a replayed step (the graph re-executes it), and the host half is replaced by the restage pass above: steps[i] still carries no host taps, and the report's attention/compressor_steps/sources blocks stay at the capture step's state",
            "per_step_records": "steps[i].graph_replay_all carries each replay's own launch cost, refill ledger and restage ledger",
            "failures": "a capture or replay that does not run returns an error; the arm never falls back to the eager walk",
        });
        if let Some(owner) = torch_model_owner {
            report["graph_replay_all"]["torch_model_owner"] = owner;
            report["graph_replay_all"]["eager_prefix_steps"] = json!(probe_at);
            if ordered_torch_tail {
                report["graph_replay_all"]["launch_wait_policy"]=json!({"graph_launch":"same-stream enqueue",
                    "tail_precedes_output_barrier":true,"next_restage_waits_for_previous_output_barrier":true,
                    "replay_ms_includes_device_sync":false});
            }
            report["graph_replay_all"]["formal_graph_qualification"] = json!(false);
            if let Some(seed) = first_graph_seed_report {
                report["graph_replay_all"]["first_graph_seed_restore"] = seed;
            }
            if resident_graph {
                if let Some(signature)=&retained_signature {signature.check(&replay_all_binds, weights)?;}
                else {retained_signature=Some(resident_graph::Signature::read(&replay_all_binds, weights, historical_two_owner)?);}
                report["graph_replay_all"]["resident_request"]=json!({"index":retained_requests,"reused":resident_reused,
                    "captures_in_request":usize::from(!resident_reused),"reset":resident_reset,
                    "dependencies":retained_signature.as_ref().unwrap().evidence()});
            }
        }
    }

    if let Some(publication) = publication {
        let ready_ns = token_readies.iter().map(|&ready| {
            first_output_since_begin_ns(publication.origin, ready)
        }).collect::<Result<Vec<_>, _>>()?;
        let replays = resident_replays.into_iter().map(|(start, owner, sequence)| {
            let mut replay = json!({
                "started_ns": first_output_since_begin_ns(publication.origin, start)?,
                "owner": owner.to_string(),
            });
            if let Some(sequence) = sequence {
                replay["sequence"] = json!(sequence);
            }
            Ok(replay)
        }).collect::<Result<Vec<_>, String>>()?;
        if replays.len() != gen - 1 {
            return Err("Historical C8 request did not observe every real graph replay".into());
        }
        report["resident_publication"] = json!({
            "prefill_started_ns": first_output_since_begin_ns(publication.origin, request_prefill_started)?,
            "ready_ns": ready_ns,
            "replays": replays,
            "engine_return_ns": first_output_since_begin_ns(publication.origin, std::time::Instant::now())?,
        });
        // The live probe keeps its observations in memory between client requests.
    }

    if report.get("resident_publication").is_none() {
        if let Some(trace)=first_device_boundary_trace {report["first_graph_device_boundaries"]=trace;}
        if first_decode_export_requested {
            first_decode_capture.as_ref().ok_or("first decode export has no completed first step")?.write_to(&out)?;
        }

        if !first_decode_inputs_requested.taps().is_empty() {
            first_decode_input_capture.as_ref().ok_or("first decode inputs have no completed first step")?.write_to(&out)?;
        }

        if first_decode_mhc_requested {
            first_decode_mhc_capture.as_ref().ok_or("first decode mHC has no completed first step")?.write_to(&out)?;
        }

        first_decode_attention_audit.write_to(&out)?;
        first_decode_l24_attention_audit.write_to(&out)?;

        // Evidence files. The step logits rows are one f32 row each so the payload
        // can run the independent logits-diff on a step without re-deriving a slice;
        // the replay pass writes the matching prefill row beside it.
        let step_dir = out.join("steps");
        std::fs::create_dir_all(&step_dir).map_err(|e| format!("create {}: {e}", step_dir.display()))?;
        for (index, row) in step_logits_rows.iter().enumerate() {
            let Some(row) = row else { continue };
            std::fs::write(step_dir.join(format!("step_{index:02}_logits.bin")), row)
                .map_err(|e| format!("write step {index} logits: {e}"))?;
        }
        if replaying {
            let reference_dir = out.join("reference");
            std::fs::create_dir_all(&reference_dir)
                .map_err(|e| format!("create {}: {e}", reference_dir.display()))?;
            for (index, _) in step_logits_rows.iter().enumerate() {
                let position = prompt_tokens + index;
                let row = capture
                    .logits
                    .as_ref()
                    .and_then(|bytes| capture.tail_row(bytes, position))
                    .ok_or_else(|| format!("decode: no reference logits row {position}"))?;
                std::fs::write(
                    reference_dir.join(format!("row_{position:02}_logits.bin")),
                    row,
                )
                .map_err(|e| format!("write reference row {position}: {e}"))?;
            }
        }
        // The replay uses this same first prediction row. Export its existing bytes
        // alongside the fifteen decode rows for the external fixed-teacher gate.
        std::fs::write(
            out.join(format!("prompt_row_{:02}_logits.bin", prompt_tokens - 1)),
            prompt_row,
        )
        .map_err(|e| format!("write the prompt logits row: {e}"))?;
        std::fs::write(out.join("sequence.bin"), u32_bytes(&sequence))
            .map_err(|e| format!("write sequence.bin: {e}"))?;
        std::fs::create_dir_all(out).map_err(|e| format!("create {}: {e}", out.display()))?;
        let text =
            serde_json::to_string_pretty(&report).map_err(|e| format!("serialise decode40: {e}"))?;
        std::fs::write(out.join("decode40.json"), text)
            .map_err(|e| format!("write decode40.json: {e}"))?;
        println!("{}", crate::decbuf::summary_line());
        println!(
            "DECODE40-TPOT mode={} decode_steps={} intervals={} tpot_ms={} ambiguous_steps={} \
             same_state_prefill={}",
            if replaying { "replay" } else { "generate" },
            steps.len(),
            report["tpot_intervals"],
            report["tpot_ms"],
            ambiguous_steps,
            report["same_state_prefill"]["all_steps_identical"],
        );
    }
    if resident_graph {
        model.retained_graph=Some(resident_graph::RetainedGraph {
            graph:replay_all_graph.take().ok_or("Missing graph to retain")?,
            scratch:replay_all_scratch.take().ok_or("Missing captured scratch to retain")?,
            caches,steps_ok:replay_all_steps_ok,binds:replay_all_binds,binding_pages:replay_all_refill_pages,
            signature:retained_signature.ok_or("Missing graph signature to retain")?,requests:retained_requests+1,
        });
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// tests: the geometry and the bounds, with no device and no checkpoint
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    #[cfg(feature = "cuda-mem")]
    #[test]
    #[ignore = "requires the native paged build and a B200"]
    fn native_paged_index_batched_matches_isolated_requests() {
        use super::*;

        crate::cudamem::install_default();
        let _stream = crate::cudamem::install_forward_stream(0).expect("install device stream");
        crate::cudamem::set_thread_mode(Some(crate::cudamem::Mode::Device));
        crate::layer0::ensure_backend().expect("initialize the native DeepGEMM backend");
        for batch in [8, 32] {
            if std::env::var_os("DS41F_R10_NATIVE_SWA_INDEX_DIR").is_some() {
                let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
                let geo = Geo::from_json(config).expect("parse pinned model geometry");
                let geometry = SwaGeometry::derive(&geo, batch, 0, None, false, 0);
                let mut native = NativeSwaDecodeIndex::new(batch, &geometry).unwrap();
                for base in [0, 8192] {
                    let rows = (0..batch).map(|row| (batch - row, base + row * 7)).collect::<Vec<_>>();
                    native.stage(&rows, &geometry).unwrap();
                    native.expand().unwrap();
                    crate::cudamem::device_sync().expect("wait for native SWA index");
                    let expected = rows.iter().flat_map(|&(slot, position)| {
                        StepGeometry { seqlen_k: position + 1, seqlen_q: 1 }
                            .index_row(slot, geometry.ring, geometry.window, 0)
                    }).collect::<Vec<_>>();
                    assert_eq!(native.indices().read().unwrap(), i32_bytes(&expected));
                }
                println!("NATIVE-DECODE-SWA-INDEX-BATCH width={batch}");
            }
            for (page_rows, sparse) in [(64, false), (128, true)] {
                let stride = model40::native_index_k_page_stride(page_rows);
                let per_request = 576_usize.div_ceil(page_rows);
                let block_count = per_request * batch;
                let mut page_bytes = vec![0; block_count * stride];
                let mut seed = 0x9e37_79b9_u32;
                let mut random_byte = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as u8
                };
                for page in page_bytes.chunks_exact_mut(stride) {
                    let (keys, rest) = page.split_at_mut(page_rows * 64);
                    for byte in keys {
                        *byte = random_byte();
                    }
                    rest[..page_rows * 4].fill(127);
                }
                let pages = Buffer::from_bytes(&[block_count, stride], dtype::U8, page_bytes);
                let q_bytes = (0..batch * 32 * 64).map(|_| random_byte()).collect::<Vec<_>>();
                let q = Buffer::from_bytes(&[batch, 32, 64], dtype::U8, q_bytes);
                let sf = Buffer::from_bytes(&[batch, 32, 1], dtype::I32, vec![127; batch * 32 * 4]);
                let w = Buffer::from_bytes(
                    &[batch, 32], dtype::BF16,
                    (0..batch * 32).flat_map(|_| 0x3f80_u16.to_le_bytes()).collect::<Vec<_>>(),
                );
                let tables: Vec<Vec<i32>> = (0..batch).map(|request| {
                    (0..per_request).map(|logical| (block_count - 1 - (logical * batch + request)) as i32).collect()
                }).collect();
                let pages_by_request = tables.iter().map(Vec::as_slice).collect::<Vec<_>>();
                let ratio = if sparse { 1 } else { 2 };
                let candidate_count = sparse.then_some(2048);
                let lengths = (0..batch).map(|row| if row == 0 { 63 } else { 519 + row })
                    .collect::<Vec<_>>();
                let length_values = lengths.iter().map(|&v| v as i32).collect::<Vec<_>>();
                let lens = Buffer::from_bytes(&[batch], dtype::I32, i32_bytes(&length_values));
                let mut paged = NativePagedIndex::new(
                    &pages_by_request, block_count, ratio, 8, candidate_count, true, crate::layer0::Geometry::Long,
                ).expect("upload disjoint request block tables");
                paged.stage_candidates(&lengths).expect("stage batch candidate prefixes");

                let select = |q: &Buffer, sf: &Buffer, w: &Buffer, metadata: &NativePagedIndex,
                              lens: &Buffer| {
                    let out = Buffer::zeros(&[q.shape[0], INDEX_TOP_K], dtype::I32);
                    metadata.select_logical((q, sf, w), &pages, lens, sparse, &out, None)
                        .expect("select logical TopK");
                    crate::cudamem::device_sync().expect("wait for native index");
                    out
                };
                let mut batched = select(&q, &sf, &w, &paged, &lens);
                let logical = batched.read().expect("read logical TopK rows");
                paged.convert_output(&lens, &mut batched).expect("convert physical slots");
                crate::cudamem::device_sync().expect("wait for physical slot conversion");
                let physical = batched.read().expect("read physical slots");
                #[cfg(feature = "cuda-ops")]
                if std::env::var_os("DS41F_R10_NATIVE_SWA_INDEX_DIR").is_some() {
                    check_native_batched_attention(&tables, &lengths, ratio, &batched);
                }
                for request in 0..batch {
                    let q = Buffer::reinterpreted_at(&q, request * 32 * 64, &[1, 32, 64], &[2048, 64, 1]);
                    let sf = Buffer::reinterpreted_at(&sf, request * 32 * 4, &[1, 32, 1], &[32, 1, 1]);
                    let w = Buffer::reinterpreted_at(&w, request * 32 * 2, &[1, 32], &[32, 1]);
                    let lens = Buffer::reinterpreted_at(&lens, request * 4, &[1], &[1]);
                    let mut paged = NativePagedIndex::new(
                        &[&tables[request]], block_count, ratio, 8, candidate_count, true, crate::layer0::Geometry::Long,
                    ).expect("upload isolated request block table");
                    paged.stage_candidates(&lengths[request..request + 1])
                        .expect("stage isolated candidate prefix");
                    let selected = select(&q, &sf, &w, &paged, &lens)
                        .read().expect("read isolated logical TopK");
                    let start = request * INDEX_TOP_K * 4;
                    let end = start + INDEX_TOP_K * 4;
                    assert_eq!(selected, logical[start..end],
                        "logical TopK, width {batch}, page {page_rows}, request {request}");
                    let live = lengths[request];
                    for (index, (from, to)) in selected.chunks_exact(4)
                        .zip(physical[start..end].chunks_exact(4)).enumerate()
                    {
                        let logical = i32::from_le_bytes(from.try_into().unwrap());
                        let expected = if index < live {
                            assert!((0..live as i32).contains(&logical));
                            let logical = logical as usize;
                            tables[request][logical / page_rows] * page_rows as i32
                                + (logical % page_rows) as i32
                        } else {
                            -1
                        };
                        assert_eq!(i32::from_le_bytes(to.try_into().unwrap()), expected,
                            "physical slot, width {batch}, page {page_rows}, request {request}, TopK row {index}");
                    }
                }
                println!("NATIVE-PAGED-INDEX-BATCH width={batch} page_rows={page_rows} requests={batch}");
            }
        }
    }

    #[cfg(all(feature = "cuda-mem", feature = "cuda-ops"))]
    fn check_native_batched_attention(
        tables: &[Vec<i32>], lengths: &[usize], ratio: usize, physical_topk: &Buffer,
    ) {
        let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
        let geo = Geo::from_json(config).expect("parse pinned model geometry");
        let batch = tables.len();
        let swa_geo = SwaGeometry::derive(&geo, batch, 0, None, false, 0);
        let mut swa = SwaCache::new(swa_geo.clone());
        let page_rows = layer0::KV_ALLOCATION_PAGE / ratio;
        let mut main = layer0::PackedCache::for_rows(&geo, ratio, tables.iter()
            .map(|table| table.len() * page_rows).sum()).expect("allocate compressed main cache");
        let mut swa_bytes = vec![0; swa.bytes.bytes_len()];
        let mut main_bytes = vec![0; main.bytes.bytes_len()];
        let state_and_position = lengths.iter().enumerate().map(|(req, len)| (batch - req, len - 1))
            .collect::<Vec<_>>();
        for (request, (&(state, _), table)) in state_and_position.iter().zip(tables).enumerate() {
            // Both segments carry 1, with one distinct -1 coordinate per request.
            // The signed coordinate distinguishes a page or a ring from its neighbours.
            let mut swa_record = vec![0x38; swa_geo.token_bytes];
            swa_record[request * 2] = 0xb8;
            swa_record[KV_HEAD_DIM..].fill(127);
            let start = state * swa_geo.block_stride;
            let live = swa_geo.ring * swa_geo.token_bytes;
            for token in swa_bytes[start..start + live].chunks_exact_mut(swa_geo.token_bytes) {
                token.copy_from_slice(&swa_record);
            }
            let mut packed_record = vec![0x22; PACKED_KV_BYTES_PER_TOKEN];
            packed_record[request] = 0x2a;
            packed_record[KV_HEAD_DIM / 2..].fill(0x38);
            for &page in table {
                let start = page as usize * main.block_stride;
                for token in main_bytes[start..start + main.block_stride]
                    .chunks_exact_mut(PACKED_KV_BYTES_PER_TOKEN)
                {
                    token.copy_from_slice(&packed_record);
                }
            }
        }
        swa.upload(&swa_bytes).expect("upload disjoint SWA rings");
        main.bytes.upload(&main_bytes).expect("upload disjoint compressed pages");
        let mut index = NativeSwaDecodeIndex::new(batch, &swa_geo).unwrap();
        index.stage(&state_and_position, &swa_geo).unwrap();
        index.expand().unwrap();
        let q = Buffer::zeros(&[batch, geo.heads, geo.head_dim], dtype::BF16);
        let sink = Buffer::zeros(&[geo.heads], dtype::F32);
        let positions = state_and_position.iter().map(|&(_, p)| p as i32).collect::<Vec<_>>();
        let valid = lengths.iter().map(|&n| n.min(INDEX_TOP_K) as i32).collect::<Vec<_>>();
        let cos_rows = lengths.iter().copied().max().unwrap();
        let layer = if ratio == 2 { 2 } else { 20 };
        let cos = Buffer::from_bytes(&[cos_rows, geo.rope_dim], dtype::F32,
            f32_le(&geo.rope_cache_rows(layer, cos_rows).unwrap()));
        let page = main.kv_tensor();
        let invoke = |count, q: &Buffer, swa_idx, positions: &Buffer, topk: &Buffer, valid: &Buffer| {
            let (out, sf, lse) = layer0::mla_decode_call_permuted(
                &geo, count, &swa, q, swa_idx, &sink, positions, &cos, cos_rows,
                Some((&page, topk, valid)),
            ).expect("original FlashMLA decode");
            crate::cudamem::device_sync().expect("wait for original FlashMLA");
            [out.read_dense().unwrap(), sf.read_dense().unwrap(), lse.read_dense().unwrap()]
        };
        let positions = Buffer::from_bytes(&[batch], dtype::I32, i32_bytes(&positions));
        let valid = Buffer::from_bytes(&[batch], dtype::I32, i32_bytes(&valid));
        let combined = invoke(batch, &q, index.indices(), &positions, physical_topk, &valid);
        let query = Buffer::zeros(&[1, geo.heads, geo.head_dim], dtype::BF16);
        let mut distinct = BTreeSet::new();
        for request in 0..batch {
            let pos = Buffer::reinterpreted_at(&positions, request * 4, &[1], &[1]);
            let extra_len = Buffer::reinterpreted_at(&valid, request * 4, &[1], &[1]);
            let swa = Buffer::reinterpreted_at(&index.indices, request * geo.window * 4,
                &[1, geo.window], &[geo.window as i64, 1]);
            let extra = Buffer::reinterpreted_at(physical_topk, request * INDEX_TOP_K * 4,
                &[1, INDEX_TOP_K], &[INDEX_TOP_K as i64, 1]);
            let single = invoke(1, &query, swa, &pos, &extra, &extra_len);
            for (joined, one) in combined[..2].iter().zip(&single[..2]) {
                assert_eq!(joined.len(), batch * one.len());
                assert_eq!(&joined[request * one.len()..(request + 1) * one.len()], one);
            }
            let lse = &single[2];
            let joined = &combined[2][request * lse.len()..(request + 1) * lse.len()];
            for (a, b) in joined.chunks_exact(4).zip(lse.chunks_exact(4)) {
                let a = f32::from_le_bytes(a.try_into().unwrap());
                let b = f32::from_le_bytes(b.try_into().unwrap());
                assert!(a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-5);
            }
            distinct.insert(single[0].clone());
        }
        assert_eq!(distinct.len(), batch);
        println!("NATIVE-PAGED-MLA-BATCH width={batch} page_rows={page_rows}");
    }

    use super::*;

    #[test]
    fn historical_c8_two_owner_is_opt_in() {
        for value in [None, Some(""), Some("0")] {
            assert!(!historical_c8_two_owner_from_value(value).unwrap());
        }
        assert!(historical_c8_two_owner_from_value(Some("1")).unwrap());
        assert!(historical_c8_two_owner_from_value(Some("true")).is_err());
    }

    #[test]
    fn historical_c8_real_policy_is_scoped_to_real_work() {
        assert!(!historical_c8_real_policy());
        with_historical_c8_real_policy(true, || {
            assert!(historical_c8_real_policy());
            with_historical_c8_real_policy(false, || assert!(!historical_c8_real_policy()));
            assert!(historical_c8_real_policy());
        });
        assert!(!historical_c8_real_policy());
    }

    #[test]
    fn first_torch_graph_admits_only_frozen_resident_prompt_lengths() {
        for tokens in [16, 512, 1024] {
            assert!(torch_first_prompt_admitted(tokens, true));
            assert_eq!(torch_first_prompt_admitted(tokens, false), tokens == 16);
        }
        for tokens in [0, 17, 128, 511, 513, 1023, 1025, 16384] {
            assert!(!torch_first_prompt_admitted(tokens, true));
            assert!(!torch_first_prompt_admitted(tokens, false));
        }
    }

    fn geo() -> Geo {
        // The pinned checkpoint's schedule, read from the fixture the whole tree
        // uses for geometry tests.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ds41f-model/tests/fixtures/config.json");
        let text = std::fs::read_to_string(path).expect("config fixture");
        Geo::from_json(&text).expect("fixture parses")
    }

    #[test]
    fn resident_stage_proof_rejects_revision_change_missing_table_and_false_match() {
        let rows=[0,20,39].map(|layer|
            json!({"layer":layer,"cached":true,"equal":true,"bytes":940032000,"first_mismatch":null}));
        let report=json!({"enabled":true,"all_equal":true,"layers":[0,20,39],"rows":rows});
        let mut p=StageVerification { revision:7, report };
        assert!(stage_verification_hit(Some(&p),7,40));
        assert!(!stage_verification_hit(Some(&p),8,40));
        assert!(!stage_verification_hit(None,7,40));
        p.report["rows"][2]["cached"]=json!(false);
        assert!(!stage_verification_hit(Some(&p),7,40));
        p.report["rows"][2]["cached"]=json!(true);
        p.report["rows"][2]["first_mismatch"]=json!("altered");
        assert!(!stage_verification_hit(Some(&p),7,40));
    }

    /// The `--graph` argument's three arms, and the flag that decides whether the
    /// arm runs the capture warm-up passes and the page binding.
    #[test]
    fn the_graph_arm_names_are_the_three_the_argument_accepts() {
        assert_eq!(GraphArm::from_name("off"), Some(GraphArm::Off));
        assert_eq!(GraphArm::from_name("probe"), Some(GraphArm::Probe));
        assert_eq!(GraphArm::from_name("replay"), Some(GraphArm::Replay));
        assert_eq!(GraphArm::from_name("Replay"), None);
        assert_eq!(GraphArm::from_name(""), None);
        assert!(!GraphArm::Off.captures());
        assert!(GraphArm::Probe.captures());
        assert!(GraphArm::Replay.captures());
    }

    /// The attribution invariant the report's `timing_selfcheck` reads.
    ///
    /// A synthetic series of step ends with a capture window before the captured
    /// step's launch: the attributed series' mean over the tpot window equals
    /// `tpot_ms`, the after-first window's mean equals `tpot_ms_after_first`, and
    /// the window is charged to the capture step's interval instead of being left
    /// in the gap between two brackets.
    #[test]
    fn the_attributed_series_mean_is_tpot() {
        let base = std::time::Instant::now();
        let ms = |value: f64| std::time::Duration::from_secs_f64(value / 1e3);
        // Five steps. Step 2 is the capture step: the capture body and its first
        // launch ran before the bracket, so the bracket is 0.5 ms and the 125 ms
        // capture window sits between step 1's end and step 2's end.
        let ends: Vec<std::time::Instant> = [40.0, 75.0, 200.0, 230.0, 262.0]
            .iter()
            .map(|value| base + ms(*value))
            .collect();
        let brackets_ms = [40.0, 35.0, 0.5, 30.0, 32.0];
        let attributed = attribute_step_series(&ends, &brackets_ms);
        // The report's own figures, computed from the same ends.
        let tpot_ms = ends[4].duration_since(ends[0]).as_secs_f64() * 1e3 / 4.0;
        let tpot_ms_after_first = ends[4].duration_since(ends[1]).as_secs_f64() * 1e3 / 3.0;
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
        let step_ms: Vec<f64> = attributed[1..].iter().map(|step| step.step_ms).collect();
        let after_first: Vec<f64> = attributed[2..].iter().map(|step| step.step_ms).collect();
        let mean_step_ms = mean(&step_ms);
        let mean_after_first = mean(&after_first);
        assert!(
            (mean_step_ms - tpot_ms).abs() <= TIMING_TOLERANCE_MS,
            "mean(step_ms[1..])={mean_step_ms} tpot_ms={tpot_ms}"
        );
        assert!(
            (mean_after_first - tpot_ms_after_first).abs() <= TIMING_TOLERANCE_MS,
            "mean(step_ms[2..])={mean_after_first} tpot_ms_after_first={tpot_ms_after_first}"
        );
        assert!((tpot_ms - 55.5).abs() <= TIMING_TOLERANCE_MS, "tpot_ms={tpot_ms}");
        // The capture window is charged to the capture step, and the bracket does
        // not absorb or hide it: the interval is the interval between the ends.
        assert!(
            (attributed[2].step_ms - 125.0).abs() <= TIMING_TOLERANCE_MS,
            "step_ms={}",
            attributed[2].step_ms
        );
        assert!((attributed[2].bracket_ms - 0.5).abs() <= TIMING_TOLERANCE_MS);
        assert!((attributed[2].charged_ms - 124.5).abs() <= TIMING_TOLERANCE_MS);
        // The bracket series alone does not average to tpot_ms: this is the bug
        // the attribution fixes, so the test would fail on the old series.
        let mean_bracket = mean(&brackets_ms[1..]);
        assert!(
            (mean_bracket - tpot_ms).abs() > 1.0,
            "the bracket series is not expected to average to tpot_ms: {mean_bracket} vs {tpot_ms}"
        );
        // The per-step primitive the loop attributes with and the series helper
        // the report recomputes with must produce the same values.
        let mut previous = None;
        for (index, ended) in ends.iter().enumerate() {
            let interval = attribute_step_interval(previous, *ended, brackets_ms[index]);
            assert!((interval.step_ms - attributed[index].step_ms).abs() <= TIMING_TOLERANCE_MS);
            assert!((interval.bracket_ms - brackets_ms[index]).abs() <= TIMING_TOLERANCE_MS);
            assert!(
                (interval.charged_ms - attributed[index].charged_ms).abs() <= TIMING_TOLERANCE_MS
            );
            previous = Some(*ended);
        }
    }

    /// The replay arm is generation-only. Its refusal is part of the arm's
    /// contract, and it fires before the checkpoint is opened, so this test needs
    /// no device and no weights.
    #[test]
    fn the_replay_arm_refuses_the_same_state_comparison() {
        let error = run_generate(
            std::path::Path::new("."),
            std::path::Path::new("."),
            &[1, 2],
            4,
            Some(&[1, 2, 3, 4]),
            None,
            false,
            GraphArm::Replay,
            None,
        )
        .expect_err("the replay arm must refuse --replay");
        assert!(
            error.contains("--graph replay is the generation arm"),
            "{error}"
        );
    }

    #[test]
    fn the_engram_rows_control_is_off_unless_explicitly_set() {
        for value in [None, Some(""), Some("0"), Some("false"), Some("off")] {
            assert!(!engram_rows_device_from_value(value), "{value:?}");
        }
        for value in [Some("1"), Some("true"), Some("on")] {
            assert!(engram_rows_device_from_value(value), "{value:?}");
        }
    }

    #[test]
    fn the_attention_rope_resident_switch_defaults_on_and_only_0_is_the_control() {
        for value in [None, Some(""), Some("1"), Some("on"), Some("true")] {
            assert!(s11_rope_resident_from_value(value), "{value:?}");
        }
        for value in [Some("0"), Some("off"), Some("false")] {
            assert!(!s11_rope_resident_from_value(value), "{value:?}");
        }
    }

    /// The checkpoint's own layer-kind table decides how many rope variants the
    /// run has. The item's design choice depends on this: two variants, so the
    /// resident pattern is one table each; one variant would have made an even
    /// simpler binding argument.
    #[test]
    fn the_pinned_checkpoint_has_two_rope_variants() {
        let geo = geo();
        let mut variants = Vec::new();
        for layer in 0..40 {
            let variant = geo.rope_variant(layer);
            if !variants.contains(&variant) {
                variants.push(variant);
            }
        }
        assert_eq!(variants.len(), 2, "the checkpoint's compress_ratios give {variants:?}");
        assert_eq!(geo.rope_variant(0), crate::ref_layer0::RopeVariant::plain(10_000.0));
        assert_eq!(geo.rope_variant(1), crate::ref_layer0::RopeVariant::plain(10_000.0));
        assert_eq!(
            geo.rope_variant(2),
            crate::ref_layer0::RopeVariant::packed_heads(160_000.0, geo.rope.yarn_params())
        );
        assert_eq!(
            geo.rope_variant(39),
            crate::ref_layer0::RopeVariant::packed_heads(160_000.0, geo.rope.yarn_params())
        );
    }

    #[test]
    fn the_ring_slot_maps_to_its_last_writer() {
        // 512 prompt, 129-row ring: slot 0's last writer is 387, slot 124's is
        // 511, and slot 125 (the oldest slot) is 383.
        assert_eq!(swa_slot_last_writer(0, 512, 129), 387);
        assert_eq!(swa_slot_last_writer(125, 512, 129), 383);
        assert_eq!(swa_slot_last_writer(124, 512, 129), 511);
        // A prompt that fits is the identity.
        assert_eq!(swa_slot_last_writer(0, 129, 129), 0);
        assert_eq!(swa_slot_last_writer(128, 129, 129), 128);
    }

    #[test]
    fn the_boundary_is_the_first_ratio_one_layer() {
        let geo = geo();
        assert_eq!(geo.n_prefill_layer().unwrap(), 20);
        assert_eq!(geo.ratio(0), 0);
        assert_eq!(geo.ratio(1), 0);
        assert_eq!(geo.ratio(2), 2);
        assert_eq!(geo.ratio(19), 2);
        assert_eq!(geo.ratio(20), 1);
        assert_eq!(geo.ratio(39), 1);
    }

    #[test]
    fn the_page_geometry_is_derived_from_the_ratio() {
        let geo = geo();
        let ratio2 = layer0::PackedCache::for_rows(&geo, 2, 8).unwrap();
        assert_eq!((ratio2.page, ratio2.block_stride), (64, 18_432));
        let ratio1 = layer0::PackedCache::for_rows(&geo, 1, 16).unwrap();
        assert_eq!((ratio1.page, ratio1.block_stride), (128, 36_864));
        assert_eq!(ratio2.slot_of_row(7), 7);
        assert_eq!(ratio1.record(15).len(), PACKED_KV_BYTES_PER_TOKEN);
    }

    #[test]
    fn the_decode_position_chooses_the_next_window_row() {
        // ratio 2: a window closes when klen is even. A prompt of 15 tokens
        // (klen 15) has 7 rows; the decode token makes klen 16 and row 7.
        let cases = [(15usize, 2usize, 7usize), (14, 2, 7), (15, 1, 15), (14, 1, 14)];
        for (n_prefill, ratio, rows_before) in cases {
            assert_eq!(n_prefill / ratio, rows_before);
            let after = (n_prefill + 1) / ratio;
            assert_eq!(after - rows_before, usize::from((n_prefill + 1) % ratio == 0));
        }
    }

    #[test]
    fn the_swa_slot_is_the_ring_position_and_the_window_is_causal() {
        let geo = geo();
        let swa = SwaGeometry::derive(&geo, 1, 0, None, false, 128);
        assert_eq!(swa.ring, 129);
        let step = StepGeometry { seqlen_k: 16, seqlen_q: 1 };
        assert_eq!(step.positions(), vec![15]);
        assert_eq!(step.slots(0, swa.ring), vec![15]);
        let row = step.index_row(0, swa.ring, geo.window, 0);
        assert_eq!(row.len(), geo.window);
        assert_eq!(row[0], 0);
        assert_eq!(row[15], 15);
        assert!(row[16..].iter().all(|v| *v == -1));
        // The boundary is a durability split, not a window split: a dropped
        // layer still has the ring this process wrote, so its index row is the
        // same causal window. What changes is whether a disk image carries it.
        assert_eq!(swa.region(19, 20).word(), "stored");
        assert_eq!(swa.region(20, 20).word(), "dropped");
        assert_eq!(swa.region(39, 20).word(), "dropped");
        assert_eq!(row, step.index_row(0, swa.ring, geo.window, 0));
    }

    #[test]
    fn the_topk_tail_is_compacted_to_the_eight_row_boundary() {
        // -1 is the indexer's causal pad, not a row; the extra segment keeps
        // only real rows and pads the width to the vendor's 8-row boundary.
        let raw: Vec<i32> = vec![4, 1, -1, 7, -1, -1, 2, 6, -1, -1];
        let mut values: Vec<i32> = raw.iter().copied().filter(|v| *v >= 0).collect();
        let width = align_up(values.len().max(1), 8);
        assert_eq!(values.len(), 5);
        assert_eq!(width, 8);
        values.resize(width, -1);
        assert_eq!(values, vec![4, 1, 7, 2, 6, -1, -1, -1]);
    }

    #[test]
    fn the_decode_ngram_window_is_the_prefill_row() {
        // The one-token hash must see the same lookback the prompt row did.
        let path = crate::engram_token_map::default_path();
        if !path.exists() {
            return;
        }
        let map = TokenMap::load().expect("token map");
        let ids: Vec<usize> = (0..8192).map(|i| 1000 + i * 7).collect();
        let full = model40::ngram_windows(&ids, &map).expect("full windows");
        for position in [0usize, 1, 3, 15, 1024, 8191] {
            let row = &full[position * et::MAX_NGRAM..(position + 1) * et::MAX_NGRAM];
            let expected: Vec<_> = (0..et::MAX_NGRAM)
                .map(|lookback| match position.checked_sub(lookback) {
                    Some(at) => map.map(ids[at]).expect("mapped token"),
                    None => crate::engram_token_map::PAD_TOKEN as i64,
                })
                .collect();
            assert_eq!(row, expected, "position {position}");
            for (slot, &layer) in et::LAYERS.iter().enumerate() {
                assert_eq!(
                    model40::engram_hash_rows(row, slot),
                    decode_engram_rows(layer, &ids, position).expect("decode row"),
                    "layer {layer}, position {position}"
                );
            }
        }
        assert!(decode_engram_rows(et::LAYERS[0], &ids, ids.len()).is_err());
    }

    #[test]
    fn the_engram_row_index_follows_the_position() {
        // The replay's Engram staging derives the row set from the position
        // instead of reading the capture step's page back, so the derivation has
        // to be position-dependent: two positions of one sequence must not name
        // the same rows, and one position must be stable.
        let path = crate::engram_token_map::default_path();
        if !path.exists() {
            return;
        }
        let ids: Vec<usize> = (0..16).map(|i| 1000 + i * 7).collect();
        let earlier = decode_engram_rows(1, &ids, 5).expect("rows at position 5");
        let later = decode_engram_rows(1, &ids, 6).expect("rows at position 6");
        assert_eq!(earlier.len(), et::ENTRIES_PER_TOKEN);
        assert_eq!(
            decode_engram_rows(1, &ids, 5).expect("rows at position 5 again"),
            earlier,
            "the derivation is a function of the position, not of call order"
        );
        assert_ne!(earlier, later, "the row index must advance with the position");
        // The window is `ids[..=position]`, four tokens deep, so position 5 sees
        // tokens 2..=5 and position 6 sees 3..=6: a different n-gram, a
        // different hash. A row set that ignored the position would be equal.
        let mut positions = std::collections::HashSet::new();
        for position in 3..12 {
            let rows = decode_engram_rows(1, &ids, position).expect("rows");
            assert!(
                positions.insert(rows),
                "positions 3..12 must not repeat a row set (position {position})"
            );
        }
    }

    #[test]
    fn the_published_row_count_advances_with_the_position() {
        // i2's start/end rows and the candidate chain's valid row are the
        // compressor's published row count. The replay derives it from the
        // position, so the derivation must advance: at ratio 1 every token
        // closes a row, at ratio 4 only every fourth token does.
        let ratio1: Vec<usize> = (0..8).map(|position| compress_rows_at(position, 1)).map(|(_, p)| p).collect();
        assert_eq!(ratio1, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let ratio4: Vec<usize> = (0..9).map(|position| compress_rows_at(position, 4)).map(|(_, p)| p).collect();
        assert_eq!(ratio4, vec![0, 0, 0, 1, 1, 1, 1, 2, 2]);
        let (before, produced) = compress_rows_at(7, 4);
        assert_eq!((before, produced), (1, 2));
        // The published count is what the restage hands i2 and the chain, so two
        // positions must stage different values, not the same page again.
        // Staged and read one position at a time: the decode buffer cache may
        // hand both calls the same block (DS41F_DECODE_BUFFER_REUSE=1), and this
        // test pins the value a step uploads, not two live handles.
        let (_, end_at_7) = model40::stage_indexer_bounds(&[0], &[produced as i32]).expect("bounds");
        let read_7 = end_at_7.read().expect("read the staged end row");
        let (_, end_at_8) = model40::stage_indexer_bounds(&[0], &[8i32]).expect("bounds");
        let read_8 = end_at_8.read().expect("read the staged end row");
        assert_eq!(read_7, 2i32.to_le_bytes().to_vec());
        assert_eq!(read_8, 8i32.to_le_bytes().to_vec());
        assert_ne!(read_7, read_8, "the i2 end row must follow the position");
        // The chain's valid row is the same number in the same encoding.
        assert_eq!(chain_valid_bytes(2), read_7);
        assert_eq!(chain_valid_bytes(8), read_8);
    }

    #[test]
    fn the_swa_bound_catches_a_half_exponent() {
        let geo = geo();
        let swa = SwaGeometry::derive(&geo, 1, 0, None, false, 128);
        let values: Vec<f32> = (0..KV_HEAD_DIM).map(|d| (d as f32 - 256.0) / 64.0).collect();
        let plain: Vec<u8> = values
            .iter()
            .flat_map(|v| tapio::f32_to_bf16(*v).to_le_bytes())
            .collect();
        // A correct record: one exponent for the row and e4m3 codes computed
        // by an independent encoder (round to the e4m3 value nearest x/scale).
        let mut record = correct_swa_record(&values, &swa, 0);
        let good = swa_record_bound(&record, &plain, 1, &swa).unwrap();
        assert!(good <= 1.01, "a correct store must be within one half step: {good}");
        // The bug class: the exponent byte written six instead of seven, i.e.
        // every scale half its value.
        for d in 0..16 {
            let at = KV_HEAD_DIM + d;
            if record[at] > 0 {
                record[at] -= 1;
            }
        }
        let bad = swa_record_bound(&record, &plain, 1, &swa).unwrap();
        assert!(bad > 2.0, "a half exponent must be caught, got {bad}");
    }

    #[test]
    fn compact_plain_window_preserves_wrapped_swa_bound() {
        let mut swa = SwaGeometry::derive(&geo(), 1, 0, None, false, 128);
        swa.ring = 3;
        let tokens = 7;
        let start = tokens - swa.ring;
        let values: Vec<Vec<f32>> = (0..tokens).map(|p| vec![p as f32 + 1.0; KV_HEAD_DIM]).collect();
        let plain: Vec<u8> = values.iter().flatten().flat_map(|x| tapio::f32_to_bf16(*x).to_le_bytes()).collect();
        let records: Vec<u8> = (0..swa.ring)
            .flat_map(|slot| correct_swa_record(&values[swa_slot_last_writer(slot, tokens, swa.ring)], &swa, slot))
            .collect();
        let tail = &plain[start * KV_HEAD_DIM * 2..];
        let full = swa_record_bound_ring(&records, &plain, tokens, 0, &swa).unwrap();
        let compact = swa_record_bound_ring(&records, tail, tokens, start, &swa).unwrap();
        let table = swa_record_bound_table(&records, tail, tokens, start, &swa).unwrap();
        assert_eq!(table.to_bits(), compact.to_bits());
        assert!(swa_record_bound_table(&records, tail, tokens, start - 1, &swa).is_err());
        assert_eq!(full, compact);
        assert!(compact <= 1.01);
        assert!(swa_record_bound_ring(&records, tail, tokens, start - 1, &swa).is_err());
        assert!(swa_record_bound_ring(&records, &tail[2..], tokens, start, &swa).is_err());
    }

    // One token's record: `_row` names the caller's row for readability only.
    fn correct_swa_record(values: &[f32], swa: &SwaGeometry, _row: usize) -> Vec<u8> {
        let mut record = vec![0u8; swa.token_bytes];
        for group in 0..KV_HEAD_DIM / 32 {
            let amax = values[group * 32..(group + 1) * 32]
                .iter()
                .fold(0f32, |m, v| m.max(v.abs()));
            let exp = if amax == 0.0 { 127 } else { 127 + amax.log2().floor() as i32 };
            record[KV_HEAD_DIM + group] = exp as u8;
            let scale = 2f32.powi(exp - 127);
            for d in 0..32 {
                let x = values[group * 32 + d] / scale;
                let code = e4m3_nearest(x);
                record[group * 32 + d] = code;
            }
        }
        record
    }

    fn e4m3_nearest(x: f32) -> u8 {
        let mut best = 0u8;
        let mut best_d = f32::INFINITY;
        for code in 0u8..=0x7e {
            let v = tapio::fx_e4m3(code);
            let d = (v - x).abs();
            if d < best_d {
                best_d = d;
                best = code;
            }
            if x < 0.0 {
                let neg = code | 0x80;
                let d = (tapio::fx_e4m3(neg) - x).abs();
                if d < best_d {
                    best_d = d;
                    best = neg;
                }
            }
        }
        best
    }

    #[test]
    fn the_fp4_bound_catches_a_half_scale() {
        // Values near the top of an e2m1 grid: the correct store is within one
        // half step, while doubling the values is many steps away.
        let rows = 2usize;
        let mut dense = Vec::new();
        let mut page = vec![0u8; rows * PACKED_KV_BYTES_PER_TOKEN];
        for row in 0..rows {
            for group in 0..KV_HEAD_DIM / 16 {
                for d in 0..16 {
                    let x = 0.25 + (row * KV_HEAD_DIM + group * 16 + d) as f32 * 0.001;
                    dense.extend_from_slice(&tapio::f32_to_bf16(x).to_le_bytes());
                }
                page[row * PACKED_KV_BYTES_PER_TOKEN + 256 + group] =
                    e4m3_code_for_scale(0.5);
            }
            // Codes for x/scale rounded onto the e2m1 grid, via the independent
            // magnitudes table (not the store's encoder).
            for d in 0..KV_HEAD_DIM {
                let x = 0.25 + (row * KV_HEAD_DIM + d) as f32 * 0.001;
                let code = e2m1_nearest(x / 0.5);
                let byte = &mut page[row * PACKED_KV_BYTES_PER_TOKEN + d / 2];
                if d % 2 == 0 {
                    *byte |= code & 0x0f;
                } else {
                    *byte |= (code & 0x0f) << 4;
                }
            }
        }
        let good = fp4_page_bound(&page, &dense, rows).unwrap();
        assert!(good <= 1.01, "a correct page must be within one half step: {good}");
        let mut doubled = dense.clone();
        for v in doubled.chunks_exact_mut(2) {
            let x = tapio::bf16_to_f32(u16::from_le_bytes([v[0], v[1]]));
            let y = tapio::f32_to_bf16(x * 2.0);
            v[0..2].copy_from_slice(&y.to_le_bytes());
        }
        let bad = fp4_page_bound(&page, &doubled, rows).unwrap();
        assert!(bad > 2.0, "a half scale must be caught, got {bad}");
    }

    fn e4m3_code_for_scale(scale: f32) -> u8 {
        let mut best = 0u8;
        let mut best_d = f32::INFINITY;
        for code in 1u8..=0x7e {
            let d = (tapio::fx_e4m3(code) - scale).abs();
            if d < best_d {
                best_d = d;
                best = code;
            }
        }
        best
    }

    fn e2m1_nearest(x: f32) -> u8 {
        let sign = if x < 0.0 { 0x08 } else { 0 };
        let mut best = 0u8;
        let mut best_d = f32::INFINITY;
        for (code, magnitude) in E2M1_MAGNITUDES.iter().enumerate() {
            let d = (magnitude - x.abs()).abs();
            if d < best_d {
                best_d = d;
                best = code as u8;
            }
        }
        sign | best
    }

    #[test]
    fn the_candidate_bound_is_a_capacity_not_a_refusal() {
        // The 512-token blocker: 513 compressed rows at ratio 1, block 8, so 65
        // blocks; the reference-run config keeps 64. The old guard refused
        // exactly here, and the chain must instead keep the bound and drop the
        // excess (`index_attn.py:213-226`).
        //
        // The device-run config is the fixture's with only `candidate_topk_blocks`
        // changed, which is the one-line difference between the reference run's
        // config and the repository fixture (the chain's semantics are "k = this
        // field", so the test must use the reference run's value).
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ds41f-model/tests/fixtures/config.json");
        let text = std::fs::read_to_string(path).expect("config fixture");
        let lease = text.replace(
            "\"candidate_topk_blocks\": 2048",
            "\"candidate_topk_blocks\": 64",
        );
        let topo = Topology::from_json(&lease).expect("lease topology");
        assert_eq!(topo.candidate_topk_blocks, 64, "the reference-run bound");
        assert_eq!(topo.candidate_block_size, 8, "the reference-run block (compressed)");
        assert_eq!(topo.candidate_source, Some(20));
        assert!(topo.is_candidate_source(20));
        assert!(topo.is_candidate_consumer(24));
        assert!(!topo.is_candidate_consumer(20), "the source keeps its dense selection");
        assert!(!topo.is_candidate_consumer(21), "layer 21 has no index module");
        assert!(!topo.is_candidate_consumer(14), "layer 14 is before the source");

        // 513 rows = 65 blocks > 64: the chain is selected, not refused.
        assert_eq!(
            candidate_chain_blocks(&topo, 20, 1, 513).expect("source geometry"),
            Some(65)
        );
        assert_eq!(
            candidate_chain_blocks(&topo, 24, 1, 513).expect("consumer geometry"),
            Some(65)
        );
        // The reference's shortcut condition: a context that produces no more
        // blocks than the bound leaves the candidate set equal to the visible
        // prefix, so the chain is not entered at all (deep_select's `end <= k`
        // branch, `interface.py:56-57`).
        assert_eq!(candidate_chain_blocks(&topo, 20, 1, 512).expect("512 rows"), Some(64));
        assert_eq!(candidate_chain_blocks(&topo, 24, 1, 512).expect("512 rows"), Some(64));

        // Layers outside the chain are not validated against it.
        assert_eq!(candidate_chain_blocks(&topo, 14, 2, 257).expect("dense layer"), None);
        assert_eq!(candidate_chain_blocks(&topo, 21, 1, 513).expect("dense layer"), None);

        // The reference's config preconditions are errors, not refusals of a
        // context length (`index_attn.py:104-105`, `cross_layer.py:221`).
        let not_multiple = lease.replace(
            "\"candidate_topk_blocks\": 64",
            "\"candidate_topk_blocks\": 6",
        );
        let topo = Topology::from_json(&not_multiple).expect("topology");
        assert!(candidate_chain_blocks(&topo, 20, 1, 17).is_err(), "6 is not a multiple of 4");
        let wrong_block = lease.replace("\"candidate_block_size\": 8", "\"candidate_block_size\": 12");
        let topo = Topology::from_json(&wrong_block).expect("topology");
        assert!(
            candidate_chain_blocks(&topo, 20, 1, 17).is_err(),
            "a 12-token block is not 8 or 16"
        );
        // A consumer's ratio must be the source's (`cross_layer.py:230-232`).
        let topo = Topology::from_json(&lease).expect("lease topology");
        assert!(
            candidate_chain_blocks(&topo, 24, 2, 17).is_err(),
            "a ratio-2 consumer cannot read the ratio-1 source's blocks"
        );
    }

    /// The four consumers of one step add nothing to it: their selection is the
    /// source's row, byte for byte.
    ///
    /// The redundant-consumer elimination (decode i2) hands the consumer layers
    /// the source's published selection instead of launching their chain calls,
    /// and that is sound only because the chain's `take == compact_len`
    /// short-circuit turns a consumer's output into the identity map of the
    /// source's block row. This test pins the equivalence on the host body: one
    /// published block row, two unrelated score rows, mode 0 and mode 1, one
    /// `indices` row.
    #[test]
    fn a_consumer_selection_is_the_source_row_byte_for_byte() {
        // The 512-token decode's chain geometry: 520 compressed rows is 65 blocks
        // over the bound of 64, so the chain binds, and the compact width
        // 64 * 8 = 512 is exactly `INDEX_TOP_K`, so the take is the whole compact
        // row. Above the token bound the take is the top-k itself, which reads the
        // consumer's own scores, and no alias is allowed: 64 blocks of 16 is 1024
        // compact columns.
        let (valid, block_size, topk_blocks, top_k) = (520usize, 8usize, 64usize, INDEX_TOP_K);
        assert!(
            consumer_selection_is_identity(topk_blocks, block_size),
            "64 blocks of 8 is the identity geometry"
        );
        assert!(
            !consumer_selection_is_identity(64, 16),
            "64 blocks of 16 is 1024 compact columns, wider than INDEX_TOP_K"
        );

        // Two score rows with no relation to each other, so a token top-k over the
        // consumer's own scores could not reproduce a selection the source made
        // from its own.
        let row = |salt: usize| -> Vec<u8> {
            (0..valid)
                .flat_map(|i| {
                    let value = ((((i + salt * 37) * 53) % 101) as f32 - 50.0) / 9.0;
                    tapio::f32_to_bf16(value).to_le_bytes()
                })
                .collect()
        };
        let source_row = row(0);
        let consumer_row = row(1);
        assert_ne!(source_row, consumer_row, "the two score rows must differ");

        // One chain call. `blocks` is the caller's row: mode 0 writes it, mode 1
        // reads it.
        let chain = |scores: &[u8], mode: i32, blocks: &mut [i32]| {
            let mut scores = scores.to_vec();
            let mut valid_lens = vec![valid as i32];
            let mut indices = vec![0i32; top_k];
            let mut selected = vec![0i32; 1];
            let mut extra_len = vec![0i32; 1];
            let mut valid_blocks = vec![0i32; 4];
            let mut scores_t =
                Tensor::contiguous(scores.as_mut_ptr().cast(), &[1, valid as i64], dtype::BF16);
            let lens_t = Tensor::contiguous(valid_lens.as_mut_ptr().cast(), &[1], dtype::I32);
            let mut blocks_t = Tensor::contiguous(
                blocks.as_mut_ptr().cast(),
                &[1, topk_blocks as i64],
                dtype::I32,
            );
            let mut valid_blocks_t =
                Tensor::contiguous(valid_blocks.as_mut_ptr().cast(), &[4], dtype::I32);
            let mut indices_t =
                Tensor::contiguous(indices.as_mut_ptr().cast(), &[1, top_k as i64], dtype::I32);
            let mut selected_t =
                Tensor::contiguous(selected.as_mut_ptr().cast(), &[1], dtype::I32);
            let mut extra_len_t =
                Tensor::contiguous(extra_len.as_mut_ptr().cast(), &[1], dtype::I32);
            // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
            let code = unsafe { ds41f_shim::candidate_chain::candidate_chain_decode(
                &scores_t,
                &lens_t,
                &mut blocks_t,
                &mut valid_blocks_t,
                &mut indices_t,
                &mut selected_t,
                &mut extra_len_t,
                mode,
                block_size as i32,
                topk_blocks as i32,
                top_k as i32,
                std::ptr::null_mut(),
                0,
                ds41f_shim::stream::entry_or_refuse("d41f_candidate_chain_decode"),
            ) };
            assert_eq!(code, 0, "chain code (mode {mode})");
            (indices, selected[0], extra_len[0], valid_blocks[0])
        };

        // The source: 64 of the 65 blocks (the +inf last block is forced in), and
        // a compact row that is exactly the token bound.
        let mut source_blocks = vec![0i32; topk_blocks];
        let (source_indices, source_selected, source_extra, source_valid_blocks) =
            chain(&source_row, 0, &mut source_blocks);
        assert_eq!(source_valid_blocks as usize, valid.div_ceil(block_size), "65 blocks");
        assert_eq!(
            source_blocks.iter().filter(|block| **block >= 0).count(),
            topk_blocks,
            "the bound keeps 64 blocks"
        );
        assert_eq!(
            source_selected as usize, top_k,
            "the take is the whole compact row, so the identity applies"
        );
        assert_eq!(source_extra, source_selected, "extra_len carries the same count");

        // The consumer: the source's published row, the consumer's own scores.
        let mut consumer_blocks = source_blocks.clone();
        let (consumer_indices, consumer_selected, consumer_extra, _) =
            chain(&consumer_row, 1, &mut consumer_blocks);
        assert_eq!(consumer_blocks, source_blocks, "mode 1 leaves the block row untouched");
        assert_eq!(consumer_selected, source_selected, "selected");
        assert_eq!(consumer_extra, source_extra, "extra_len");
        assert_eq!(
            consumer_indices, source_indices,
            "the consumer's indices must be the source's, byte for byte"
        );

        // And each entry is the identity map of the published row, which is why
        // the two calls agree: all 512 slots are real (take == top_k), so no pad.
        for (t, value) in source_indices.iter().enumerate() {
            let want = source_blocks[t / block_size] * block_size as i32 + (t % block_size) as i32;
            assert_eq!(*value, want, "indices[{t}] is not the identity map");
        }
    }

    /// One host-oracle call over a bf16 row, returning the parsed five scalars.
    ///
    /// The buffers are `u16`/`i32` vectors so the row is 2-byte and the scalar
    /// block 4-byte aligned, which is what each dtype requires; the entry is host
    /// code on host memory, so no device is involved.
    fn oracle_row_top2(bits: &[u16]) -> ds41f_shim::top2::Top2Row {
        let mut row: Vec<u16> = bits.to_vec();
        let mut scalars: Vec<i32> = vec![0; ds41f_shim::top2::SCALAR_WORDS];
        let logits = Tensor::contiguous_1d(
            row.as_mut_ptr().cast(),
            bits.len() as i64,
            dtype::BF16,
        );
        // SAFETY: the block spans `SCALAR_BYTES` words of 4 bytes and outlives the
        // call; the five descriptors point inside it.
        let mut views = unsafe { ds41f_shim::top2::scalar_views(scalars.as_mut_ptr().cast()) };
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        unsafe { ds41f_shim::top2::top2_row_ref(&logits, &mut views) }.expect("host oracle");
        // SAFETY: the entry wrote all five words; the block is 20 bytes and the
        // vector holds exactly five i32 words.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                scalars.as_ptr().cast::<u8>(),
                ds41f_shim::top2::SCALAR_BYTES,
            )
        };
        ds41f_shim::top2::Top2Row::parse(bytes).expect("scalar block")
    }

    /// The device top-2's control equivalence: the delivered arm (`d41f_top2_row`, five
    /// scalars, no row on the host) and `DS41F_DEVICE_TOP2=0` (the host body plus
    /// the full-row read-back) must decide the same thing for the same bytes.
    ///
    /// The comparison is on the f32 *values* as stored, not on a tolerance: both
    /// sides widen the same bf16 row exactly, so an equal margin is the only
    /// acceptable answer, including the exact 0.0 of a tie and the missing second
    /// candidate of a one-element row.
    #[test]
    fn the_device_arm_and_the_host_control_agree_on_the_same_row() {
        let mut rows: Vec<Vec<f32>> = vec![
            // The exact tie the acceptance calls out, with a lower third value.
            vec![1.0, 3.0, 3.0, -2.0],
            // One element: no second candidate on either side.
            vec![2.5],
            // A NaN and both infinities.
            vec![f32::NAN, 1.0, 0.5],
            vec![f32::INFINITY, 1.0, f32::NEG_INFINITY],
            // Even and odd widths, and a row whose max is not the first column.
            vec![-1.0, -0.5, -2.0, 7.25, 7.25, 0.0, -3.5],
            vec![0.0, -0.0, 0.125, -0.125],
        ];
        // A wider row, so the two scans see more than a handful of columns.
        rows.push((0..257).map(|i| ((i * 37) % 41) as f32 * 0.125 - 2.0).collect());
        for values in rows {
            // Both sides must see the same numbers: the control reads f32 and the
            // entry widens bf16, so the fixture is the bf16-rounded row.
            let bits: Vec<u16> = values.iter().map(|v| tapio::f32_to_bf16(*v)).collect();
            let widened: Vec<f32> =
                bits.iter().map(|b| tapio::bf16_to_f32(*b)).collect();
            let control = top2_row(&f32_le(&widened)).expect("host body");
            let device = Top2::from_row_top2(&oracle_row_top2(&bits)).expect("five scalars");
            assert_eq!(device.top1, control.top1, "row {values:?}");
            assert_eq!(device.top2, control.top2, "row {values:?}");
            assert_eq!(
                device.top1_value.to_bits(),
                control.top1_value.to_bits(),
                "row {values:?}"
            );
            assert_eq!(
                device.top2_value.map(f32::to_bits),
                control.top2_value.map(f32::to_bits),
                "row {values:?}"
            );
            assert_eq!(device.nonfinite, control.nonfinite, "row {values:?}");
            assert_eq!(
                device.margin().map(f64::to_bits),
                control.margin().map(f64::to_bits),
                "row {values:?}"
            );
            assert_eq!(device.ambiguous(), control.ambiguous(), "row {values:?}");
        }
        // The exact tie keeps the margin at exactly 0.0 on both arms, which is the
        // step the acceptance names.
        let tie = [3.0f32, 3.0];
        let bits: Vec<u16> = tie.iter().map(|v| tapio::f32_to_bf16(*v)).collect();
        let control = top2_row(&f32_le(&tie)).expect("host body");
        let device = Top2::from_row_top2(&oracle_row_top2(&bits)).expect("five scalars");
        assert_eq!(control.margin(), Some(0.0));
        assert_eq!(device.margin(), Some(0.0));
    }

    #[test]
    fn the_device_top2_switch_defaults_on_and_only_an_explicit_off_is_the_control() {
        for value in [None, Some(""), Some("1"), Some("on"), Some("true")] {
            assert!(device_top2_from_value(value), "{value:?}");
        }
        for value in [Some("0"), Some("off"), Some("false")] {
            assert!(!device_top2_from_value(value), "{value:?}");
        }
    }

    #[test]
    fn the_logits_row_evidence_switch_is_off_unless_explicitly_set() {
        for value in [None, Some(""), Some("0"), Some("off"), Some("false")] {
            assert!(!logits_row_from_value(value), "{value:?}");
        }
        for value in [Some("1"), Some("on"), Some("true")] {
            assert!(logits_row_from_value(value), "{value:?}");
        }
    }

    /// The device arm's precondition is a pair, not a switch: the linked body and
    /// the row's storage must agree, or the caller keeps the row-read path.
    #[test]
    fn the_device_arm_needs_both_the_kernel_and_device_buffers() {
        use ds41f_shim::top2::Dispatch;
        assert_eq!(
            layer0::top2_body(true, Dispatch::CompiledKernel),
            Some(layer0::Top2Body::Device)
        );
        assert_eq!(
            layer0::top2_body(false, Dispatch::HostOracle),
            Some(layer0::Top2Body::HostOracle)
        );
        // A host pointer into a device kernel and a device pointer into host code
        // are both invalid; neither is a reason to call either body.
        assert_eq!(layer0::top2_body(false, Dispatch::CompiledKernel), None);
        assert_eq!(layer0::top2_body(true, Dispatch::HostOracle), None);
    }

    /// Rebuilding `Top2` from the scalars is an identity, and a malformed block is
    /// refused rather than turned into a token.
    #[test]
    fn a_malformed_scalar_block_is_refused() {
        let row = ds41f_shim::top2::Top2Row {
            top1_index: -3,
            top2_index: 1,
            top1_value: 1.0,
            top2_value: 0.5,
            nonfinite: 0,
        };
        assert!(Top2::from_row_top2(&row).is_err());
        let row = ds41f_shim::top2::Top2Row {
            top1_index: 0,
            top2_index: 1,
            top1_value: 1.0,
            top2_value: 0.5,
            nonfinite: -1,
        };
        assert!(Top2::from_row_top2(&row).is_err());
    }

    #[test]
    fn the_greedy_rule_is_argmax_with_the_lowest_index_on_a_tie() {
        let row = f32_le(&[1.0, 3.0, 3.0, -2.0]);
        let top = top2_row(&row).unwrap();
        assert_eq!(top.top1, 1, "a tie must keep the lowest index");
        assert_eq!(top.top2, Some(2));
        assert_eq!(top.margin(), Some(0.0));
        assert!(top.ambiguous(), "a tie is inside the ambiguity window");

        let row = f32_le(&[1.0, 5.0, 3.0]);
        let top = top2_row(&row).unwrap();
        assert_eq!((top.top1, top.top2), (1, Some(2)));
        assert_eq!(top.margin(), Some(2.0));
        assert!(!top.ambiguous());

        // A row whose top-1 is not the first column, and one with a NaN.
        let row = f32_le(&[-1.0, -0.5, -2.0]);
        assert_eq!(top2_row(&row).unwrap().top1, 1);
        let row = f32_le(&[f32::NAN, 1.0, 0.5]);
        let top = top2_row(&row).unwrap();
        assert_eq!(top.top1, 1);
        assert_eq!(top.nonfinite, 1);
        assert!(top.ambiguous(), "a non-finite logit cannot be ranked");
    }

    #[test]
    fn the_ambiguity_window_is_the_fixed_point_gap() {
        // The reference's second candidate gets one fixed-point quantum when
        // exp(-delta / 1e-5) >= 2^-31, i.e. delta <= 1e-5 * ln(2^31).
        let exact = TEMPERATURE_CLAMP * 2f64.powi(31).ln();
        assert!((AMBIGUITY_WINDOW - exact).abs() < 2e-7, "window {AMBIGUITY_WINDOW} vs {exact}");
        assert!((exact - 2.1488e-4).abs() < 1e-6);

        let mut values = [0f32; 4];
        values[0] = 1.0 + 3.0e-4; // top-1
        values[1] = 1.0 + 1.0e-4; // 2.0e-4 below top-1: inside
        values[2] = 0.5;
        values[3] = 0.0;
        let row = f32_le(&values);
        let top = top2_row(&row).unwrap();
        assert_eq!(top.top1, 0);
        assert!((top.margin().unwrap() - 2.0e-4).abs() < 1e-6);
        assert!(top.ambiguous(), "a 2.0e-4 gap is inside the window");

        let row = f32_le(&[1.0 + 3.0e-4, 1.0, 0.5, 0.0]);
        let top = top2_row(&row).unwrap();
        assert!((top.margin().unwrap() - 3.0e-4).abs() < 1e-6);
        assert!(!top.ambiguous(), "a 3.0e-4 gap is outside the window");
    }

    #[test]
    fn the_eight_token_sequence_is_seven_decode_steps() {
        // Prompt 16 + 8 generated = positions 0..23. The first token is chosen
        // from the prompt's row 15; the seven decode steps run at positions
        // 16..22 and choose tokens 2..8.
        let prompt_tokens = 16usize;
        let gen = 8usize;
        let steps = gen - 1;
        assert_eq!(steps, 7);
        for (index, position) in (prompt_tokens..prompt_tokens + steps).enumerate() {
            assert_eq!(position, prompt_tokens + index);
            assert_eq!(position + 1, prompt_tokens + index + 1);
        }
        assert_eq!(prompt_tokens + steps, 23);
        // Six intervals for seven decode steps; the reference's tpot divides by
        // len(decode_times) - 1 for the same reason.
        assert_eq!(steps - 1, 6);
    }

    #[test]
    fn the_ring_wrap_and_the_page_block_are_not_reached_by_eight_tokens() {
        // The executable form of the report's correction: with the standing
        // 16-token prompt and 8 generated tokens, the SWA ring (129) never
        // wraps, the page (64 rows at ratio 2, 128 at ratio 1) never leaves its
        // first block, and only the compressor's own ring reuses a slot.
        let geo = geo();
        let swa = SwaGeometry::derive(&geo, 1, 0, None, false, 128);
        assert_eq!(swa.ring, 129);
        let last_position = 16 + 8 - 1;
        assert!(last_position < swa.ring, "position {last_position} < ring {}", swa.ring);

        let page2 = layer0::PackedCache::for_rows(&geo, 2, (16 + 8) / 2).unwrap();
        let page1 = layer0::PackedCache::for_rows(&geo, 1, 16 + 8).unwrap();
        assert_eq!((page2.page, page2.num_blocks), (64, 1));
        assert_eq!((page1.page, page1.num_blocks), (128, 1));
        assert!((16 + 8) / 2 + 1 <= page2.num_blocks * page2.page);
        assert!(16 + 8 + 1 <= page1.num_blocks * page1.page);
        // A 128-token prompt is what crosses both: ratio 1 at row 128 (block
        // 1), ratio 2 at row 64 (block 1).
        let page2_128 = layer0::PackedCache::for_rows(&geo, 2, (128 + 8) / 2).unwrap();
        let page1_128 = layer0::PackedCache::for_rows(&geo, 1, 128 + 8).unwrap();
        assert_eq!(page2_128.num_blocks, 2);
        assert_eq!(page1_128.num_blocks, 2);
    }

    #[test]
    fn the_ring_index_row_wraps_at_the_129th_position() {
        // The wrap the eight-token run cannot reach: position 129 writes slot
        // 0 and reads the last 128 slots, 2..128 then 0. The row is the derived
        // expression, not a literal.
        let geo = geo();
        let ring = 129usize;
        let step = StepGeometry { seqlen_k: 130, seqlen_q: 1 };
        assert_eq!(step.positions(), vec![129]);
        assert_eq!(step.slots(0, ring), vec![0]);
        let row = step.index_row(0, ring, geo.window, 0);
        assert_eq!(row.len(), 128);
        assert_eq!(row[0], 2);
        assert_eq!(row[126], 128);
        assert_eq!(row[127], 0, "the newest slot is the wrapped one");
        // The two decode steps this run does execute are still unwrapped.
        for position in [16usize, 17] {
            let step = StepGeometry { seqlen_k: position + 1, seqlen_q: 1 };
            let row = step.index_row(0, ring, geo.window, 0);
            assert_eq!(row[0], 0);
            assert_eq!(row[position], position as i32);
            assert!(row[position + 1..].iter().all(|slot| *slot == -1));
        }
    }

    #[test]
    fn the_compressor_ring_first_reuses_a_slot_after_step_two() {
        // `CompressState::new(geo, source, prompt + 1)` derives
        // `ring = prompt + 1 + ratio`; token klen-1 goes to `(klen-1) % ring`,
        // so the first reused slot is at klen = ring + 1. For the 16-token
        // prompt and 8 tokens, ratio 1 reuses at the third decode step (klen
        // 19) and ratio 2 at the fourth (klen 20) -- not at step two.
        let prompt = 16usize;
        for (ratio, expected_klen) in [(1usize, 19usize), (2usize, 20usize)] {
            let ring = prompt + 1 + ratio;
            assert_eq!(ring + 1, expected_klen);
            let step_index = expected_klen - 1 - prompt;
            let expected_step = if ratio == 1 { 2 } else { 3 };
            assert_eq!(step_index, expected_step);
            // The window is ratio tokens wide and its slots are distinct.
            let slots: Vec<usize> = (0..ratio)
                .map(|offset| (expected_klen - ratio + offset) % ring)
                .collect();
            let mut unique = slots.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), ratio, "ratio {ratio}: window slots {slots:?}");
        }
    }

    #[test]
    fn the_step_comparison_names_the_first_tap_that_differs() {
        // The same-state comparison is a byte comparison per tap, not a
        // tolerance and not an average: one flipped byte must name its layer
        // and tap, and an identical row must report all five cells compared.
        let width = 8usize;
        let position = 2usize;
        let mut capture = PrefillCapture::with_rows(4, 3);
        let mut all: BTreeMap<&'static str, Vec<u8>> = BTreeMap::new();
        for name in PrefillCapture::LAYER_TAPS {
            let mut bytes = Vec::new();
            for row in 0..4u8 {
                bytes.extend(std::iter::repeat(row).take(width));
            }
            all.insert(name, bytes);
        }
        capture.all_layers.insert(0, all);
        capture.out_norm = Some((0..4u8).flat_map(|row| vec![row; width]).collect());
        capture.logits = Some((0..4u8).flat_map(|row| vec![row; width]).collect());

        let mut taps = BTreeMap::new();
        for name in PrefillCapture::LAYER_TAPS {
            taps.insert(name, vec![position as u8; width]);
        }
        let decoded = DecodeOutcome {
            layers: vec![DecodedLayer { taps }],
            steps_ok: Vec::new(),
            tail_norm: Some(vec![position as u8; width]),
            logits: Some(vec![position as u8; width]),
            top2: None,
            attention: Vec::new(),
            compressor_steps: Vec::new(),
        };
        let row = decoded.logits.clone().unwrap();
        let same = compare_decode_row(&decoded, &capture, position, 1, &row, true).unwrap();
        assert_eq!(same["identical"], json!(true));
        assert_eq!(same["cells_compared"], json!(5));
        assert_eq!(same["byte_diff_total"], json!(0));

        let mut broken_taps = decoded.layers[0].taps.clone();
        broken_taps.get_mut("t11_attn_out").unwrap()[3] ^= 0xff;
        let broken = DecodeOutcome {
            layers: vec![DecodedLayer { taps: broken_taps }],
            ..decoded
        };
        let diff = compare_decode_row(&broken, &capture, position, 1, &row, true).unwrap();
        assert_eq!(diff["identical"], json!(false));
        assert_eq!(diff["cells_differing"], json!(1));
        assert_eq!(diff["first_divergence"]["layer"], json!(0));
        assert_eq!(diff["first_divergence"]["tap"], json!("t11_attn_out"));
        assert_eq!(diff["first_divergence"]["first_diff"], json!(3));
        assert_eq!(diff["layer_table"][0]["taps"]["t11_attn_out"], json!(1));
        assert_eq!(diff["layer_table"][0]["taps"]["t00_residual_in"], json!(0));
    }

    #[test]
    fn the_decode_attribution_reports_every_class_in_ms() {
        // The class block is what tells a host-bound step from a
        // collective-bound one, so the mapping from the sample to the manifest
        // is pinned: milliseconds for every class, GiB for the transfer, and no
        // class silently dropped. A zero in a class is a measured zero (the
        // step attribution only runs when `DS41F_STEP_TIMING` is on), not the
        // disabled value, which the caller writes as null.
        let sample = crate::steptime::StepSample {
            wall_ns: 10_000_000,
            cpu_ns: 2_000_000,
            h2d_ns: 3_000_000,
            kernel_ns: 4_000_000,
            host_ns: 1_000_000,
            read_ns: 0,
            repack_ns: 0,
            tap_ns: 0,
            sync_ns: 500_000,
            d2h_ns: 0,
            h2d_bytes: 1u128 << 30,
            ..Default::default()
        };
        let value = step_attribution_json(&sample);
        assert_eq!(value["wall_ms"], json!(10.0));
        assert_eq!(value["cpu_ms"], json!(2.0));
        assert_eq!(value["h2d_ms"], json!(3.0));
        assert_eq!(value["h2d_gib"], json!(1.0));
        assert_eq!(value["kernel_ms"], json!(4.0));
        assert_eq!(value["host_ms"], json!(1.0));
        assert_eq!(value["read_ms"], json!(0.0));
        assert_eq!(value["repack_ms"], json!(0.0));
        assert_eq!(value["engram_ms"], json!(0.0));
        assert_eq!(value["engram_rows"], json!(0));
        assert_eq!(value["sync_ms"], json!(0.5));
        for key in [
            "wall_ms", "cpu_ms", "read_ms", "h2d_ms", "h2d_gib", "repack_ms",
            "engram_ms", "engram_rows", "engram_bytes", "engram_calls",
            "kernel_ms", "host_ms", "tap_ms", "sync_ms", "d2h_ms",
            "allocwait_ms", "alloc_calls", "alloc_gib", "kernel_residual_ms",
        ] {
            assert!(!value[key].is_null(), "class {key} is missing from the block");
        }
    }
}
