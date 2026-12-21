//! Device-side sampling for InferGround backends: every sampling parameter is applied
//! on the device and full logits never come back to the host.
//!
//! Model-agnostic: every entry point takes raw device pointers and a caller CUDA stream,
//! launches asynchronously and never synchronizes the host. Nothing here reads model
//! names, shapes beyond `vocab`, or full logits back to the host.
//!
//! Ported implementations (`cuda/sampling.cu`, built at build time from the pinned headers
//! of `kernels.toml`, class K artifacts of `inferground_backend::prepare`):
//!
//! | Entry point | Upstream |
//! |---|---|
//! | [`softmax`], [`top_k_renorm_probs`], [`top_p_renorm_probs`], [`top_k_top_p_sampling_from_probs`], [`min_p_sampling_from_probs`] | FlashInfer 0.7.1 `include/flashinfer/sampling.cuh`, `topk.cuh` |
//! | [`min_p_renorm_probs`] | InferGround's own kernel: keeps the support of FlashInfer `MinPSamplingFromProb` and renormalizes, so speculative verify rows can honour `min_p`; [`min_p_renorm_reference`] is its host reference |
//! | [`logprobs`] | FlashInfer 0.7.1 `RadixTopKMultiCTA` + `StableSortTopKByValue`, then `log` of the probabilities |
//! | [`tree_speculative_sampling_target_only`] | SGLang v0.5.22 `sgl_kernel/speculative/sampling.cuh` (target-only: one-hot drafts, the default of SGLang EAGLE) |
//! | [`apply_token_bitmask`] | SGLang v0.5.22 AOT `csrc/grammar/apply_token_bitmask_inplace_cuda.cu` (from xgrammar v0.1.18) |
//! | [`Penalties`], [`apply_logit_bias`], [`mask_tokens`], [`bf16_to_f32`], [`uniform_samples`] | element-wise kernels following SGLang's torch semantics (`srt/sampling/penaltylib`, `logit_bias`, `min_new_tokens`, `torch.rand`) |
//!
//! Logits may be FP32 or BF16 ([`Dtype`]) for the logit processors; probabilities are FP32,
//! as in FlashInfer (BF16 logits are widened with [`bf16_to_f32`] before [`softmax`]).
//!
//! Without CUDA (`IG_NO_CUDA` at build time) every entry point returns [`Error::NotBuilt`].

// Without CUDA the entry points check their arguments and refuse; the launch arguments
// are then unused.
#![cfg_attr(not(ig_sampling_cuda), allow(unused_variables, dead_code))]

use std::ffi::c_void;
use std::fmt;

/// A CUDA stream (`cudaStream_t`), owned by the caller.
pub type Stream = *mut c_void;

/// Element type of a logits matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// IEEE single precision.
    F32,
    /// bfloat16.
    Bf16,
}
impl Dtype {
    fn code(self) -> i32 {
        match self {
            Dtype::F32 => 0,
            Dtype::Bf16 => 1,
        }
    }
}

/// Errors of this crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Built without CUDA (`IG_NO_CUDA`).
    NotBuilt,
    /// Arguments refused before launch (shape, alignment, null pointer).
    Invalid(&'static str),
    /// A CUDA launch failed with this `cudaError_t`.
    Cuda(i32),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotBuilt => write!(f, "hy4-sampling-cuda kernels are not built"),
            Error::Invalid(m) => write!(f, "invalid sampling arguments: {m}"),
            Error::Cuda(code) => write!(f, "CUDA error {code}"),
        }
    }
}
impl std::error::Error for Error {}

/// Result of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Whether the kernels were built (false in a `IG_NO_CUDA` build).
pub const fn built() -> bool {
    cfg!(ig_sampling_cuda)
}

/// A row-major logits matrix on the device: `rows` rows of `vocab` values, row `r`
/// starting at element `r * row_stride`. Modified in place by the logit processors.
#[derive(Clone, Copy, Debug)]
pub struct Logits {
    /// Device pointer to the first element.
    pub data: *mut c_void,
    /// Element type.
    pub dtype: Dtype,
    /// Number of rows.
    pub rows: u32,
    /// Vocabulary size (columns).
    pub vocab: u32,
    /// Elements between consecutive rows (`>= vocab`).
    pub row_stride: u32,
}
impl Logits {
    fn check(&self) -> Result<()> {
        if self.rows > 0 && (self.data.is_null() || self.vocab == 0 || self.row_stride < self.vocab) {
            return Err(Error::Invalid("logits pointer, vocab or row stride"));
        }
        Ok(())
    }
}

/// An FP32 probability matrix on the device, `rows x vocab`, contiguous rows.
#[derive(Clone, Copy, Debug)]
pub struct Probs {
    /// Device pointer.
    pub data: *mut f32,
    /// Number of rows.
    pub rows: u32,
    /// Vocabulary size.
    pub vocab: u32,
}
impl Probs {
    fn check(&self) -> Result<()> {
        if self.rows > 0 && (self.data.is_null() || self.vocab == 0) {
            return Err(Error::Invalid("probability pointer or vocab"));
        }
        Ok(())
    }
}

#[cfg(ig_sampling_cuda)]
mod ffi {
    use std::ffi::c_void;
    type S = *mut c_void;
    extern "C" {
        pub fn ig_sampling_bf16_to_f32(src: *const c_void, dst: *mut f32, rows: u32, vocab: u32, src_stride: u32, stream: S) -> i32;
        pub fn ig_sampling_logit_edits(logits: *mut c_void, dtype: i32, rows: u32, vocab: u32, stride: u32, edits: *const c_void, n: u32, mode: i32, stream: S) -> i32;
        pub fn ig_sampling_token_bitmask(logits: *mut c_void, dtype: i32, vocab: u32, stride: u32, bitmask: *const u32, rows: *const i32, n: u32, stream: S) -> i32;
        pub fn ig_sampling_penalties_reset(f: *mut f32, p: *mut f32, r: *mut f32, slots: *const i32, n: u32, vocab: u32, stream: S) -> i32;
        pub fn ig_sampling_penalties_accumulate(f: *mut f32, p: *mut f32, r: *mut f32, slot_of: *const i32, tokens: *const i32, freq: *const f32, pres: *const f32, rep: *const f32, n: u32, slots: u32, vocab: u32, stream: S) -> i32;
        pub fn ig_sampling_penalties_apply(logits: *mut c_void, dtype: i32, rows: u32, vocab: u32, stride: u32, f: *const f32, p: *const f32, r: *const f32, slot_of_row: *const i32, slots: u32, stream: S) -> i32;
        pub fn ig_sampling_softmax(logits: *mut f32, probs: *mut f32, rows: u32, vocab: u32, temperature: *mut f32, workspace: *mut c_void, workspace_bytes: usize, stream: S) -> i32;
        pub fn ig_sampling_radix_row_state_bytes() -> usize;
        pub fn ig_sampling_row_states_bytes(rows: u32, bytes: *mut usize) -> i32;
        pub fn ig_sampling_top_k_renorm(probs: *mut f32, out: *mut f32, top_k: *mut i32, rows: u32, vocab: u32, row_states: *mut c_void, stream: S) -> i32;
        pub fn ig_sampling_top_p_renorm(probs: *mut f32, out: *mut f32, top_p: *mut f32, rows: u32, vocab: u32, stream: S) -> i32;
        pub fn ig_sampling_top_k_top_p(probs: *mut f32, top_k: *mut i32, top_p: *mut f32, seed: *mut u64, offset: *mut u64, samples: *mut i32, valid: *mut u8, rows: u32, vocab: u32, stream: S) -> i32;
        pub fn ig_sampling_min_p(probs: *mut f32, min_p: *mut f32, seed: *mut u64, offset: *mut u64, samples: *mut i32, valid: *mut u8, rows: u32, vocab: u32, stream: S) -> i32;
        pub fn ig_sampling_min_p_renorm(probs: *mut f32, min_p: *const f32, rows: u32, vocab: u32, stream: S) -> i32;
        pub fn ig_sampling_uniform(rows: u32, per_row: u32, seed: *const u64, offset: *const u64, out: *mut f32, stream: S) -> i32;
        pub fn ig_sampling_target_only(predicts: *mut i32, accept_index: *mut i32, accept_count: *mut i32, candidates: *mut i64, index: *mut i64, next_token: *mut i64, next_sibling: *mut i64, coins: *mut f32, final_coins: *mut f32, target: *mut f32, draft: *mut f32, batch: u32, num_speculative: u32, num_draft: u32, vocab: u32, threshold_single: f32, threshold_acc: f32, stream: S) -> i32;
        pub fn ig_sampling_logprobs(probs: *mut f32, rows: u32, vocab: u32, chosen_rows: *const i32, chosen_tokens: *const i32, chosen_out: *mut f32, n_chosen: u32, k: u32, top_ids: *mut i32, top_values: *mut f32, row_states: *mut c_void, stream: S) -> i32;
    }
}

/// Map a launch status.
#[cfg(ig_sampling_cuda)]
fn status(code: i32) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Cuda(code))
    }
}

/// Run `$call` (an `ffi::` launch) when the kernels are built, else `NotBuilt`.
macro_rules! launch {
    ($call:expr) => {{
        #[cfg(ig_sampling_cuda)]
        {
            #[allow(unused_unsafe)]
            status(unsafe { $call })
        }
        #[cfg(not(ig_sampling_cuda))]
        {
            Err(Error::NotBuilt)
        }
    }};
}

// ---------------------------------------------------------------------------
// Logit processors (applied in this order, as SGLang's sampler does: penalties,
// logit bias, min-new-tokens stop mask, grammar bitmask)
// ---------------------------------------------------------------------------

/// Widen BF16 logits into an FP32 matrix (`dst.rows == src.rows`, `dst.vocab == src.vocab`).
///
/// # Safety
/// Pointers must be valid device memory for the described extents on `stream`.
pub unsafe fn bf16_to_f32(stream: Stream, src: Logits, dst: Probs) -> Result<()> {
    src.check()?;
    dst.check()?;
    if src.dtype != Dtype::Bf16 || src.rows != dst.rows || src.vocab != dst.vocab {
        return Err(Error::Invalid("bf16_to_f32 takes BF16 logits of the destination's shape"));
    }
    launch!(ffi::ig_sampling_bf16_to_f32(src.data, dst.data, src.rows, src.vocab, src.row_stride, stream))
}

/// Per-request penalty state on the device (SGLang penalizers), one slot per running
/// request: three dense FP32 `slots x vocab` buffers, allocated by the caller.
///
/// * frequency: `freq[slot][t] += frequency_penalty` per output occurrence of `t`;
/// * presence: `pres[slot][t] = presence_penalty` once `t` was output;
/// * repetition: `rep[slot][t] = repetition_penalty` once `t` was output (1.0 otherwise).
///
/// Applied as `logit -= freq + pres`, then `logit = logit > 0 ? logit / rep : logit * rep`
/// (`apply_scaling_penalties`). Only output tokens count, as in SGLang 0.5.22.
#[derive(Clone, Copy, Debug)]
pub struct Penalties {
    /// `slots x vocab` FP32, additive frequency penalties.
    pub frequency: *mut f32,
    /// `slots x vocab` FP32, additive presence penalties.
    pub presence: *mut f32,
    /// `slots x vocab` FP32, multiplicative repetition penalties.
    pub repetition: *mut f32,
    /// Number of slots.
    pub slots: u32,
    /// Vocabulary size.
    pub vocab: u32,
}

impl Penalties {
    /// Device bytes of the state for `slots` slots.
    pub fn bytes(slots: u32, vocab: u32) -> usize {
        3 * slots as usize * vocab as usize * std::mem::size_of::<f32>()
    }

    fn check(&self) -> Result<()> {
        if self.frequency.is_null() || self.presence.is_null() || self.repetition.is_null() || self.vocab == 0 {
            return Err(Error::Invalid("penalty state pointers or vocab"));
        }
        Ok(())
    }

    /// Clear `n` slots (`slots[i]`, device `i32`, each below `self.slots`) for new
    /// requests: zero additive state, repetition 1.0.
    ///
    /// # Safety
    /// Pointers must be valid device memory for the described extents on `stream`.
    pub unsafe fn reset(&self, stream: Stream, slots: *const i32, n: u32) -> Result<()> {
        self.check()?;
        launch!(ffi::ig_sampling_penalties_reset(self.frequency, self.presence, self.repetition, slots, n, self.vocab, stream))
    }

    /// Record `n` output tokens: token `tokens[i]` of slot `slot_of[i]`, with that request's
    /// `frequency[i]`, `presence[i]`, `repetition[i]` (device arrays of length `n`).
    /// With speculative decoding, call once per step with the tokens the step committed.
    /// Out-of-range slots or tokens are ignored.
    ///
    /// # Safety
    /// As [`Self::reset`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn accumulate(
        &self,
        stream: Stream,
        slot_of: *const i32,
        tokens: *const i32,
        frequency: *const f32,
        presence: *const f32,
        repetition: *const f32,
        n: u32,
    ) -> Result<()> {
        self.check()?;
        launch!(ffi::ig_sampling_penalties_accumulate(
            self.frequency,
            self.presence,
            self.repetition,
            slot_of,
            tokens,
            frequency,
            presence,
            repetition,
            n,
            self.slots,
            self.vocab,
            stream
        ))
    }

    /// Apply the state of slot `slot_of_row[r]` to logits row `r`; rows with a negative
    /// slot are left alone. Verify rows of one request share its slot (SGLang's relaxed
    /// penalties for speculative decoding).
    ///
    /// # Safety
    /// As [`Self::reset`]; `slot_of_row` has `logits.rows` entries.
    pub unsafe fn apply(&self, stream: Stream, logits: Logits, slot_of_row: *const i32) -> Result<()> {
        self.check()?;
        logits.check()?;
        if logits.vocab != self.vocab {
            return Err(Error::Invalid("penalty state and logits differ in vocab"));
        }
        launch!(ffi::ig_sampling_penalties_apply(
            logits.data,
            logits.dtype.code(),
            logits.rows,
            logits.vocab,
            logits.row_stride,
            self.frequency,
            self.presence,
            self.repetition,
            slot_of_row,
            self.slots,
            stream
        ))
    }
}

/// One sparse logit edit: `logits[row][token] += value`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogitEdit {
    /// Row index.
    pub row: i32,
    /// Token id.
    pub token: i32,
    /// Added value (ignored by [`mask_tokens`]).
    pub value: f32,
}

/// OpenAI `logit_bias`: add `edits[i].value` (device array of `n` [`LogitEdit`]);
/// out-of-range rows or tokens are ignored.
///
/// # Safety
/// `edits` is a device array of `n` entries.
pub unsafe fn apply_logit_bias(stream: Stream, logits: Logits, edits: *const LogitEdit, n: u32) -> Result<()> {
    logits.check()?;
    launch!(ffi::ig_sampling_logit_edits(
        logits.data,
        logits.dtype.code(),
        logits.rows,
        logits.vocab,
        logits.row_stride,
        edits.cast(),
        n,
        0,
        stream
    ))
}

/// Set `logits[row][token] = -inf` for every `(row, token)` (`min_new_tokens`: stop ids
/// while fewer tokens were produced; the `value` field is ignored).
///
/// # Safety
/// As [`apply_logit_bias`].
pub unsafe fn mask_tokens(stream: Stream, logits: Logits, edits: *const LogitEdit, n: u32) -> Result<()> {
    logits.check()?;
    launch!(ffi::ig_sampling_logit_edits(
        logits.data,
        logits.dtype.code(),
        logits.rows,
        logits.vocab,
        logits.row_stride,
        edits.cast(),
        n,
        1,
        stream
    ))
}

/// `u32` words of one bitmask row.
pub fn bitmask_words(vocab: u32) -> u32 {
    vocab.div_ceil(32)
}

/// Grammar constraint: for each `i < n`, logits row `rows[i]` keeps token `t` only where
/// bit `t` of bitmask row `i` is set (`bitmask_words(vocab)` words per row, the llguidance /
/// xgrammar layout; compact: bitmask row `i` belongs to `rows[i]`); other tokens become -inf.
///
/// # Safety
/// `bitmask` holds `n * bitmask_words(vocab)` words, `rows` holds `n` row indices.
pub unsafe fn apply_token_bitmask(stream: Stream, logits: Logits, bitmask: *const u32, rows: *const i32, n: u32) -> Result<()> {
    logits.check()?;
    launch!(ffi::ig_sampling_token_bitmask(
        logits.data,
        logits.dtype.code(),
        logits.vocab,
        logits.row_stride,
        bitmask,
        rows,
        n,
        stream
    ))
}

// ---------------------------------------------------------------------------
// Probabilities and sampling (FlashInfer)
// ---------------------------------------------------------------------------

/// `probs[r] = softmax(logits[r] / temperature[r])` (FlashInfer `OnlineSoftmax`). Logits
/// must be FP32 with contiguous rows. A temperature of 0 is not allowed here: greedy rows
/// take the caller's argmax path. `workspace` is FlashInfer's softmax workspace.
///
/// # Safety
/// `temperature` has `logits.rows` entries; `probs` matches `logits` in rows and vocab.
pub unsafe fn softmax(
    stream: Stream,
    logits: Logits,
    temperature: *const f32,
    probs: Probs,
    workspace: *mut c_void,
    workspace_bytes: usize,
) -> Result<()> {
    logits.check()?;
    probs.check()?;
    if logits.dtype != Dtype::F32 || logits.row_stride != logits.vocab || logits.rows != probs.rows || logits.vocab != probs.vocab {
        return Err(Error::Invalid("softmax takes contiguous FP32 logits of the probabilities' shape"));
    }
    launch!(ffi::ig_sampling_softmax(
        logits.data.cast(),
        probs.data,
        probs.rows,
        probs.vocab,
        temperature.cast_mut(),
        workspace,
        workspace_bytes,
        stream
    ))
}

/// Device bytes of one FlashInfer `RadixRowState`.
///
/// Deprecated for sizing: `radix_row_state_bytes() * rows` is too small for [`logprobs`],
/// whose deterministic top-k writes one collect scratch per CTA group past the states
/// (2 KiB per group, up to `min(rows, SMs)` groups). Size the buffer with
/// [`row_states_bytes`] and pass it as [`RowStates`] to the `_checked` entry points.
pub fn radix_row_state_bytes() -> Result<usize> {
    #[cfg(ig_sampling_cuda)]
    {
        Ok(unsafe { ffi::ig_sampling_radix_row_state_bytes() })
    }
    #[cfg(not(ig_sampling_cuda))]
    {
        Err(Error::NotBuilt)
    }
}

/// Bytes of a `row_states` buffer for launches of up to `rows` rows on the current device:
/// one FlashInfer `RadixRowState` and one deterministic collect scratch per CTA group, for
/// `min(rows, SMs)` groups. Allocate it zeroed once; the kernels leave it zeroed.
pub fn row_states_bytes(rows: u32) -> Result<usize> {
    #[cfg(ig_sampling_cuda)]
    {
        let mut bytes = 0usize;
        status(unsafe { ffi::ig_sampling_row_states_bytes(rows, &mut bytes) })?;
        Ok(bytes)
    }
    #[cfg(not(ig_sampling_cuda))]
    {
        Err(Error::NotBuilt)
    }
}

/// A zeroed device `row_states` buffer and its size in bytes (see [`row_states_bytes`]).
#[derive(Clone, Copy, Debug)]
pub struct RowStates {
    /// Device pointer.
    pub data: *mut c_void,
    /// Bytes allocated at `data`.
    pub bytes: usize,
}
impl RowStates {
    /// Refuse a buffer smaller than [`row_states_bytes`]`(rows)` before any launch.
    fn check(&self, rows: u32) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if self.data.is_null() || self.bytes < row_states_bytes(rows)? {
            return Err(Error::Invalid("row_states smaller than row_states_bytes(rows)"));
        }
        Ok(())
    }
}

/// [`top_k_renorm_probs`] with a sized `row_states`: refused before launch when the buffer
/// is smaller than [`row_states_bytes`]`(probs.rows)`.
///
/// # Safety
/// As [`top_k_renorm_probs`], with `states.data` pointing to `states.bytes` zeroed bytes.
pub unsafe fn top_k_renorm_probs_checked(stream: Stream, probs: Probs, top_k: *const i32, out: Probs, states: RowStates) -> Result<()> {
    states.check(probs.rows)?;
    top_k_renorm_probs(stream, probs, top_k, out, states.data)
}

/// Renormalize each row over its `top_k[r]` largest probabilities (`<= 0`: unchanged).
///
/// FlashInfer `RadixTopKRenormProbMultiCTA`, launched in blocks of at most
/// `SMs / ctas_per_group` rows so that each CTA group renormalizes one row per launch
/// (a group that walks several rows reuses its state without a barrier between rows).
///
/// # Safety
/// `top_k` has `probs.rows` entries; `out` must not alias `probs`; `row_states` is a zeroed
/// buffer of `radix_row_state_bytes() * probs.rows` bytes or more (prefer
/// [`top_k_renorm_probs_checked`] with [`row_states_bytes`]).
pub unsafe fn top_k_renorm_probs(stream: Stream, probs: Probs, top_k: *const i32, out: Probs, row_states: *mut c_void) -> Result<()> {
    probs.check()?;
    out.check()?;
    launch!(ffi::ig_sampling_top_k_renorm(probs.data, out.data, top_k.cast_mut(), probs.rows, probs.vocab, row_states, stream))
}

/// Renormalize each row over its nucleus of mass `top_p[r]` (1.0: unchanged).
///
/// # Safety
/// `top_p` has `probs.rows` entries.
pub unsafe fn top_p_renorm_probs(stream: Stream, probs: Probs, top_p: *const f32, out: Probs) -> Result<()> {
    probs.check()?;
    out.check()?;
    launch!(ffi::ig_sampling_top_p_renorm(probs.data, out.data, top_p.cast_mut(), probs.rows, probs.vocab, stream))
}

/// Philox outputs reserved per token position (see [`position_offset`]).
pub const POSITION_STRIDE: u64 = 1 << 32;

/// The `offset` of the draws at token `position`: `position * POSITION_STRIDE`.
///
/// curand's offset counts single outputs, and one draw can take several: FlashInfer's
/// rejection sampling takes one per round, [`uniform_samples`] one per coin. With the bare
/// position as offset, the second output of the draw at `p` is the first of the draw at
/// `p + 1`, so the randomness of consecutive tokens overlaps. A window of 2^32 outputs per
/// position keeps every position's draws disjoint (positions below 2^32, offsets below 2^64)
/// and the stream a function of (seed, position) only.
pub fn position_offset(position: u64) -> u64 {
    position * POSITION_STRIDE
}

/// Per-row random stream: Philox with `seed[r]` and `offset[r]` (a seeded request's
/// stream is a function of (seed, position)); pass [`position_offset`] of the position as
/// offset, not the position itself.
#[derive(Clone, Copy, Debug)]
pub struct RowRandom {
    /// Device `u64` per row.
    pub seed: *const u64,
    /// Device `u64` per row.
    pub offset: *const u64,
}

/// One token per row from `probs` restricted to `top_k[r]` and `top_p[r]` (FlashInfer
/// `TopKTopPSamplingFromProb`, deterministic mode, SGLang's joint order). `valid[r]` is 0
/// when the row had no admissible token.
///
/// # Safety
/// Per-row arrays have `probs.rows` entries; `samples` and `valid` are device outputs.
pub unsafe fn top_k_top_p_sampling_from_probs(
    stream: Stream,
    probs: Probs,
    top_k: *const i32,
    top_p: *const f32,
    random: RowRandom,
    samples: *mut i32,
    valid: *mut u8,
) -> Result<()> {
    probs.check()?;
    launch!(ffi::ig_sampling_top_k_top_p(
        probs.data,
        top_k.cast_mut(),
        top_p.cast_mut(),
        random.seed.cast_mut(),
        random.offset.cast_mut(),
        samples,
        valid,
        probs.rows,
        probs.vocab,
        stream
    ))
}

/// One token per row from `probs` restricted to tokens with `p >= min_p[r] * max(p)`
/// (FlashInfer `MinPSamplingFromProb`). SGLang renormalizes by top-k and top-p first
/// ([`top_k_renorm_probs`], [`top_p_renorm_probs`]).
///
/// # Safety
/// As [`top_k_top_p_sampling_from_probs`].
pub unsafe fn min_p_sampling_from_probs(
    stream: Stream,
    probs: Probs,
    min_p: *const f32,
    random: RowRandom,
    samples: *mut i32,
    valid: *mut u8,
) -> Result<()> {
    probs.check()?;
    launch!(ffi::ig_sampling_min_p(
        probs.data,
        min_p.cast_mut(),
        random.seed.cast_mut(),
        random.offset.cast_mut(),
        samples,
        valid,
        probs.rows,
        probs.vocab,
        stream
    ))
}

/// Renormalize `probs` in place to the min_p support: per row, tokens with
/// `p < min_p[r] * max(p)` get 0 and the kept mass is rescaled to 1 (the support
/// [`min_p_sampling_from_probs`] samples from). Rows with `min_p[r] <= 0` are unchanged.
///
/// SGLang v0.5.22 applies min_p only where it samples a single token; its EAGLE verify
/// (`eagle_utils.py`, softmax, top-k and top-p renormalization, tree sampling) ignores it.
/// InferGround backends run this between top-p renormalization and
/// [`tree_speculative_sampling_target_only`] so accepted draft tokens honour min_p as well.
/// [`min_p_renorm_reference`] is the host definition.
///
/// # Safety
/// `probs` points to `rows * vocab` FP32 on the device, `min_p` to `rows` FP32; both outlive
/// the enqueued work.
pub unsafe fn min_p_renorm_probs(stream: Stream, probs: Probs, min_p: *const f32) -> Result<()> {
    probs.check()?;
    launch!(ffi::ig_sampling_min_p_renorm(probs.data, min_p, probs.rows, probs.vocab, stream))
}

/// Host reference of [`min_p_renorm_probs`] for one row (the device kernel sums in another
/// order, so results agree to rounding).
pub fn min_p_renorm_reference(row: &mut [f32], min_p: f32) {
    // Zero, negative and NaN leave the row as it is.
    if min_p.is_nan() || min_p <= 0.0 {
        return;
    }
    let pivot = min_p * row.iter().copied().fold(0.0f32, f32::max);
    let mut kept = 0.0f64;
    for p in row.iter_mut() {
        if *p >= pivot {
            kept += f64::from(*p);
        } else {
            *p = 0.0;
        }
    }
    if kept > 0.0 {
        let scale = (1.0 / kept) as f32;
        row.iter_mut().for_each(|p| *p *= scale);
    }
}

/// `n_per_row` uniform `[0, 1)` FP32 values per row into `out` (row-major), from per-row
/// Philox streams (the coins of speculative sampling).
///
/// # Safety
/// `out` holds `rows * n_per_row` floats.
pub unsafe fn uniform_samples(stream: Stream, rows: u32, n_per_row: u32, random: RowRandom, out: *mut f32) -> Result<()> {
    launch!(ffi::ig_sampling_uniform(rows, n_per_row, random.seed, random.offset, out, stream))
}

/// Log probabilities (SGLang reports them from the post-transform distribution): for each
/// `i < n_chosen`, `chosen_out[i] = log(probs[chosen_rows[i]][chosen_tokens[i]])`; with
/// `k > 0`, each row's `k` largest probabilities, sorted, as ids and log values
/// (`rows * k` each).
///
/// # Safety
/// Device arrays of the described extents; `row_states` a zeroed buffer of
/// [`row_states_bytes`]`(probs.rows)` bytes. A buffer of `radix_row_state_bytes() * rows`
/// (the former contract) is too small: with `k > 0` the kernel writes up to
/// `min(rows, SMs) * 2 KiB` past it. Prefer [`logprobs_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn logprobs(
    stream: Stream,
    probs: Probs,
    chosen_rows: *const i32,
    chosen_tokens: *const i32,
    chosen_out: *mut f32,
    n_chosen: u32,
    k: u32,
    top_ids: *mut i32,
    top_values: *mut f32,
    row_states: *mut c_void,
) -> Result<()> {
    probs.check()?;
    if k > probs.vocab {
        return Err(Error::Invalid("top logprobs exceed the vocabulary"));
    }
    launch!(ffi::ig_sampling_logprobs(
        probs.data,
        probs.rows,
        probs.vocab,
        chosen_rows,
        chosen_tokens,
        chosen_out,
        n_chosen,
        k,
        top_ids,
        top_values,
        row_states,
        stream
    ))
}

/// [`logprobs`] with a sized `row_states`: with `k > 0`, refused before launch when the
/// buffer is smaller than [`row_states_bytes`]`(probs.rows)` (with `k == 0` the radix kernel
/// does not run and the buffer is not read).
///
/// # Safety
/// As [`logprobs`], with `states.data` pointing to `states.bytes` zeroed bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn logprobs_checked(
    stream: Stream,
    probs: Probs,
    chosen_rows: *const i32,
    chosen_tokens: *const i32,
    chosen_out: *mut f32,
    n_chosen: u32,
    k: u32,
    top_ids: *mut i32,
    top_values: *mut f32,
    states: RowStates,
) -> Result<()> {
    if k > 0 {
        states.check(probs.rows)?;
    }
    logprobs(stream, probs, chosen_rows, chosen_tokens, chosen_out, n_chosen, k, top_ids, top_values, states.data)
}

// ---------------------------------------------------------------------------
// Speculative sampling (SGLang target-only)
// ---------------------------------------------------------------------------

/// Draft tree of one verify step in SGLang's `retrive_*` layout, `batch x num_draft`
/// device `i64` arrays. A chain of `k` drafts (MTP, lookup) is the tree with
/// `next_token[i] = i + 1`, `next_sibling[i] = -1`, `index[b][i] = b * num_draft + i`.
#[derive(Clone, Copy, Debug)]
pub struct DraftTree {
    /// Candidate token ids, `batch x num_draft` (`i64`).
    pub candidates: *const i64,
    /// Row of each candidate in the target probabilities.
    pub index: *const i64,
    /// First child of each node, -1 if none.
    pub next_token: *const i64,
    /// Next sibling of each node, -1 if none.
    pub next_sibling: *const i64,
    /// Requests.
    pub batch: u32,
    /// Nodes per request (bonus row plus drafts).
    pub num_draft: u32,
    /// Maximum accepted path length plus one (`depth + 1` for a chain).
    pub num_speculative: u32,
}

/// Verify drafts by rejection sampling with one-hot drafts (SGLang
/// `TreeSpeculativeSamplingTargetOnly`, as SGLang's target-only path does: the draft
/// is treated as one-hot, so no draft probabilities are kept; MTP top-1 and lookup
/// drafts alike). `target` holds `batch * num_draft` rows of post-temperature, post-top-k/p
/// probabilities; `draft_scratch` is an FP32 buffer of the same shape that the call clears
/// and the kernel then overwrites (no caller zeroing needed). Outputs as in SGLang: `predicts` (`batch *
/// num_draft`), `accept_index` (`batch * num_speculative`), `accept_count` (`batch`).
/// Thresholds 1.0 keep it unbiased.
///
/// # Safety
/// All arrays are device memory of the described extents; `coins` holds `batch *
/// num_draft` and `final_coins` `batch` uniforms from [`uniform_samples`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn tree_speculative_sampling_target_only(
    stream: Stream,
    tree: DraftTree,
    target: Probs,
    draft_scratch: Probs,
    coins: *const f32,
    final_coins: *const f32,
    threshold_single: f32,
    threshold_acc: f32,
    predicts: *mut i32,
    accept_index: *mut i32,
    accept_count: *mut i32,
) -> Result<()> {
    target.check()?;
    draft_scratch.check()?;
    if target.rows != tree.batch * tree.num_draft || draft_scratch.rows != target.rows || draft_scratch.vocab != target.vocab {
        return Err(Error::Invalid("target and draft probabilities need batch * num_draft rows"));
    }
    launch!(ffi::ig_sampling_target_only(
        predicts,
        accept_index,
        accept_count,
        tree.candidates.cast_mut(),
        tree.index.cast_mut(),
        tree.next_token.cast_mut(),
        tree.next_sibling.cast_mut(),
        coins.cast_mut(),
        final_coins.cast_mut(),
        target.data,
        draft_scratch.data,
        tree.batch,
        tree.num_speculative,
        tree.num_draft,
        target.vocab,
        threshold_single,
        threshold_acc,
        stream
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_at_different_positions_never_share_philox_outputs() {
        // A draw may take many outputs (rejection rounds, coins); the windows of two
        // positions are disjoint up to the stride, and the largest position still fits.
        for p in [0u64, 1, 8191, 1 << 20] {
            assert_eq!(position_offset(p + 1) - position_offset(p), POSITION_STRIDE);
        }
        assert!(u64::from(u32::MAX).checked_mul(POSITION_STRIDE).is_some());
        assert_eq!(position_offset(0), 0);
    }

    #[test]
    fn penalty_state_is_three_dense_fp32_buffers() {
        assert_eq!(Penalties::bytes(32, 154_880), 3 * 32 * 154_880 * 4);
    }

    #[test]
    fn logit_edits_have_the_c_layout_the_kernels_read() {
        assert_eq!(std::mem::size_of::<LogitEdit>(), 12);
        assert_eq!(std::mem::align_of::<LogitEdit>(), 4);
    }

    #[test]
    fn bitmask_rows_round_the_vocabulary_up_to_words() {
        assert_eq!((bitmask_words(32), bitmask_words(33), bitmask_words(154_880)), (1, 2, 4840));
    }

    #[test]
    fn shapes_are_checked_before_any_launch() {
        let logits = Logits { data: std::ptr::NonNull::<f32>::dangling().as_ptr().cast(), dtype: Dtype::F32, rows: 2, vocab: 8, row_stride: 4 };
        assert!(matches!(unsafe { apply_logit_bias(std::ptr::null_mut(), logits, std::ptr::null(), 0) }, Err(Error::Invalid(_))));
        let probs = Probs { data: std::ptr::NonNull::dangling().as_ptr(), rows: 2, vocab: 8 };
        let good = Logits { row_stride: 8, ..logits };
        let wide = Logits { row_stride: 16, ..good };
        let r = unsafe { softmax(std::ptr::null_mut(), wide, std::ptr::null(), probs, std::ptr::null_mut(), 0) };
        assert!(matches!(r, Err(Error::Invalid(_))));
        let bf16 = Logits { dtype: Dtype::Bf16, ..good };
        let r = unsafe { softmax(std::ptr::null_mut(), bf16, std::ptr::null(), probs, std::ptr::null_mut(), 0) };
        assert!(matches!(r, Err(Error::Invalid(_))));
    }

    #[test]
    fn min_p_keeps_the_tokens_at_or_above_min_p_times_the_maximum_and_renormalizes() {
        let mut row = vec![0.40, 0.20, 0.19, 0.10, 0.11, 0.0];
        min_p_renorm_reference(&mut row, 0.5);
        // pivot 0.2: 0.40 and 0.20 stay (>=), the rest goes; kept mass 0.6 rescaled to 1.
        let want = [0.40 / 0.6, 0.20 / 0.6, 0.0, 0.0, 0.0, 0.0];
        for (got, want) in row.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{row:?}");
        }
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        // The support is the one min_p sampling draws from: the maximum always stays, and a
        // second pass with the same min_p changes nothing (the pivot scales with the row).
        let mut again = row.clone();
        min_p_renorm_reference(&mut again, 0.5);
        for (a, b) in again.iter().zip(&row) {
            assert!((a - b).abs() < 1e-6);
        }
        let mut one = vec![0.25; 4];
        min_p_renorm_reference(&mut one, 1.0);
        assert_eq!(one, vec![0.25; 4]);
    }

    #[test]
    fn min_p_zero_or_negative_leaves_the_row_unchanged() {
        let base = vec![0.5, 0.3, 0.2];
        for m in [0.0, -0.1, f32::NAN] {
            let mut row = base.clone();
            min_p_renorm_reference(&mut row, m);
            assert_eq!(row, base, "min_p {m}");
        }
    }

    #[test]
    fn without_cuda_entry_points_report_not_built() {
        if built() {
            return;
        }
        let logits = Logits { data: std::ptr::null_mut(), dtype: Dtype::F32, rows: 0, vocab: 0, row_stride: 0 };
        let r = unsafe { apply_logit_bias(std::ptr::null_mut(), logits, std::ptr::null(), 0) };
        assert_eq!(r, Err(Error::NotBuilt));
        assert_eq!(radix_row_state_bytes(), Err(Error::NotBuilt));
        assert_eq!(row_states_bytes(4), Err(Error::NotBuilt));
        let probs = Probs { data: std::ptr::null_mut(), rows: 0, vocab: 0 };
        assert_eq!(unsafe { min_p_renorm_probs(std::ptr::null_mut(), probs, std::ptr::null()) }, Err(Error::NotBuilt));
    }
}
