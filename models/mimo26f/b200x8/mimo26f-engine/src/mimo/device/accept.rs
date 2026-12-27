//! The accept step of the MTP verify, as SGLang 0.5.23 runs it for EAGLE with 3 steps, top-k 1 and 4 draft
//! tokens (`srt/speculative/eagle_utils.py` `verify_tree_greedy_func` / `tree_speculative_sampling_target_only`
//! branch of the verify): every request's chain `[bonus, d0, d1, d2]` against the target's logits of its 4 rows.
//!
//! - The chain tree is the constant of `build_chain_tree` (`kernels/ops/speculative/eagle.py`
//!   `_build_chain_tree_kernel`): `retrive_index[b][j] = 4 b + j`, `retrive_next_token[b] = [1, 2, 3, -1]`,
//!   `retrive_next_sibling` all -1. `predict` starts as zeros, `accept_index` as -1 (`[b, 4]`).
//! - A batch whose requests are all greedy (top-k at most 1, SGLang's `is_all_greedy`) takes
//!   `torch.argmax(logits, -1)` (the torch shim) and the JIT `verify_tree_greedy`.
//! - Any other batch takes, for every row: `softmax(logits / T)` (the shim; a greedy request's temperature is
//!   1 and its top-k 1), `top_k_renorm_prob` when some request has a top-k (SGLang's `need_top_k_sampling`:
//!   `top_k != 1 << 30`), `top_p_renorm_prob` when some request has a top-p below 1, then the JIT
//!   `tree_speculative_sampling_target_only` with `draft_probs` zeros and both thresholds 1.0. By default the
//!   top-k is the sampling crate's deterministic radix top-k and the top-p the competitor's own FlashInfer
//!   0.7.2 AIR top-p with `is_deterministic` true ([`Renorm`]).
//! - Unlike the competitor's verify, which does not read `min_p`: when some request has a `min_p` above 0, its
//!   rows are cut to the `min_p` support and renormalized after the top-p ([`Device::min_p_renorm`]), the
//!   support the row sampler draws its first token from. The rows of the other requests are not written, and
//!   without such a request nothing is launched.
//! - The coins are SGLang's seeded verify coins (`_seeded_verify_coins`): `murmur_hash32(seed, seq_len, col)`
//!   for columns 0..=4 over `u32::MAX`, cast to fp32 and clamped below 1; column 4 is the final draw's coin.
//!   `seq_len` is the bonus token's position. The competitor uses these with a request seed and `torch.rand`
//!   otherwise; the front end gives every request a seed, so every request takes the seeded coins.
//!
//! The accepted tokens of a request are `predict[4 b + j]` for `j` in `0..=accept_token_num[b]`: the drafts
//! it accepted, then the target's own token at the first row it did not accept (the next bonus token).
//!
//! Before the kernels, the rows' logit edits run in place ([`Device::edit_rows_f32`]): each row's penalties,
//! stop mask, grammar mask and logit bias as if the drafts before the row were committed, so that a greedy
//! request commits what it commits without MTP. After them, the logprobs of the requests that ask, as
//! SGLang's `compute_spec_logprobs`, on all four rows of each (row-wise ops: the accepted rows' values are
//! those of SGLang's gather of the accepted rows).
//!
//! The check mode ([`EditCheck`], `IG_MIMO26F_DEBUG_VERIFY_EDITS=check`) compares the device's edits and
//! logprobs of every step with the host reference.
use super::ffi::{Arg, Dt, Frame, TensorArg};
use super::{DevPtr, Device, Entry, SpecLogprobs, TOP_LOGPROBS};
use crate::mimo::sampler::{host_log_softmax, host_verify_edits, DraftPenalties, HostPenalties, HostState, RowRequest};
use crate::{Error, Result};
use std::collections::BTreeSet;

/// Rows per request: the bonus token and the three draft tokens.
pub const CHAIN: usize = 4;
/// SGLang's `TOP_K_ALL`: no top-k cut.
pub const TOP_K_ALL: i32 = 1 << 30;
/// The largest fp32 below one (the clamp of the seeded coins).
const MAX_COIN: f32 = 1.0 - 1.0 / (1u32 << 24) as f32;

fn err(m: impl std::fmt::Display) -> Error {
    Error::new(format!("accept: {m}"))
}

/// One request of an accept step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AcceptReq {
    /// `[bonus, d0, d1, d2]`.
    pub candidates: [i64; CHAIN],
    /// The distribution; `None`: greedy.
    pub sampling: Option<AcceptSampling>,
    /// The logit edits of its rows (rows 0 to 3 of the request), applied in place before the kernels.
    pub edits: Vec<RowRequest>,
    /// The penalties of its rows after the first (rows of the request), in its scratch slot.
    pub draft_penalties: Option<DraftPenalties>,
    /// The logprobs of its accepted tokens.
    pub logprobs: bool,
}

/// A sampled request's verify parameters (SGLang's normalized `SamplingParams`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcceptSampling {
    pub temperature: f32,
    /// `TOP_K_ALL` for none; 1 for a greedy request in a sampled batch.
    pub top_k: i32,
    pub top_p: f32,
    /// 0 for none.
    pub min_p: f32,
    /// The rejection coins of the four rows and the final draw's coin.
    pub coins: [f32; CHAIN],
    pub final_coin: f32,
}

impl AcceptSampling {
    /// A greedy request inside a batch that samples (SGLang: temperature 1, top-k 1, top-p 1, no min-p); its coins
    /// cannot change its walk (its probabilities are one-hot).
    pub fn greedy(coins: [f32; CHAIN], final_coin: f32) -> AcceptSampling {
        AcceptSampling { temperature: 1.0, top_k: 1, top_p: 1.0, min_p: 0.0, coins, final_coin }
    }
}

/// What the accept step gave one request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accepted {
    /// The drafts it accepted, then the next bonus token (`correct + 1` tokens).
    pub tokens: Vec<i64>,
    /// The accepted drafts (`accept_token_num`).
    pub correct: usize,
    /// The raw outputs, for the bitwise checks: `predict` of its 4 rows and its `accept_index` row.
    pub predict: [i32; CHAIN],
    pub accept_index: [i32; CHAIN],
    /// When asked, per token of `tokens`: its logprob's bits and the top [`TOP_LOGPROBS`] (id, logprob bits).
    pub logprobs: Vec<(u32, Vec<(i64, u32)>)>,
}

/// The chain tree of `b` requests: (`retrive_index`, `retrive_next_token`, `retrive_next_sibling`), each
/// `[b, 4]` row-major.
pub fn chain_tree(b: usize) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let index = (0..(b * CHAIN) as i64).collect();
    let next = (0..b).flat_map(|_| (0..CHAIN).map(|j| if j + 1 < CHAIN { j as i64 + 1 } else { -1 })).collect();
    (index, next, vec![-1; b * CHAIN])
}

fn rotl32(x: u32, r: u32) -> u32 {
    x.rotate_left(r)
}

fn murmur3_mix(mut h: u32, mut k: u32) -> u32 {
    k = k.wrapping_mul(0xCC9E_2D51);
    k = rotl32(k, 15);
    k = k.wrapping_mul(0x1B87_3593);
    h ^= k;
    h = rotl32(h, 13);
    h.wrapping_mul(5).wrapping_add(0xE654_6B64)
}

fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

/// SGLang's `murmur_hash32` of one (seed, position, column) (`kernels/ops/sampling/murmur_hash.py`).
pub fn murmur_hash32(seed: u64, position: u32, col: u32) -> u32 {
    let mut h = murmur3_mix(0, seed as u32);
    h = murmur3_mix(h, (seed >> 32) as u32);
    h = murmur3_mix(h, position);
    h = murmur3_mix(h, col);
    fmix32(h ^ 16)
}

/// SGLang's seeded verify coins of a request whose bonus token is at `seq_len`: the four rejection coins and
/// the final draw's coin.
pub fn seeded_coins(seed: u64, seq_len: u64) -> ([f32; CHAIN], f32) {
    let coin = |col: u32| (((murmur_hash32(seed, seq_len as u32, col) as f64) / (u32::MAX as f64)) as f32).min(MAX_COIN);
    (std::array::from_fn(|j| coin(j as u32)), coin(CHAIN as u32))
}

fn tensor(ptr: DevPtr, dt: Dt, shape: &[usize]) -> Arg {
    Arg::Tensor(TensorArg::contiguous(ptr, dt, &shape.iter().map(|&n| n as i64).collect::<Vec<_>>()))
}

fn upload<D: Device>(dev: &mut D, bytes: &[u8]) -> Result<DevPtr> {
    let p = dev.alloc(bytes.len())?;
    dev.upload(p, bytes)?;
    Ok(p)
}

fn upload_i32<D: Device>(dev: &mut D, v: &[i32]) -> Result<DevPtr> {
    upload(dev, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

fn upload_i64<D: Device>(dev: &mut D, v: &[i64]) -> Result<DevPtr> {
    upload(dev, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

fn call<D: Device>(dev: &mut D, entry: Entry, args: Vec<Arg>) -> Result<()> {
    dev.call(entry, &mut Frame::new(args)).map_err(|e| err(format!("{}: {e}", entry.role())))
}

fn download_f32<D: Device>(dev: &mut D, ptr: DevPtr, n: usize) -> Result<Vec<f32>> {
    let mut b = vec![0u8; n * 4];
    dev.download(ptr, &mut b)?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
}

/// The logprob check's tolerance: a device value passes when its bits equal the host's or it is within
/// `LOGPROB_TOL * max(1, |host|)` of it (the device's fp32 log-softmax against the host's f64 accumulation).
pub const LOGPROB_TOL: f64 = 1e-4;

/// The check mode of the verify's logit edits and logprobs (`IG_MIMO26F_DEBUG_VERIFY_EDITS=check`). A step with
/// edits reads its rows and the penalty slots they start from, runs the device's edits, then compares every row
/// bit for bit, and each request's slot after the step, with the host reference ([`host_verify_edits`]: a row's
/// edits as if the drafts before it were committed, the semantics the fake-device tests pin against the same
/// requests served without MTP). A step with logprobs compares each accepted row's chosen and top values with
/// [`host_log_softmax`] of the edited row. It synchronizes the step several times: a debug mode.
#[derive(Clone, Debug, Default)]
pub struct EditCheck {
    /// Steps with edits, the rows compared, and those with a differing value.
    pub steps: u64,
    pub rows: u64,
    pub rows_differ: u64,
    /// The compared rows by edit: the request's penalties, the draft rows' penalties, a stop mask, a grammar
    /// mask, a logit bias.
    pub penalty_rows: u64,
    pub draft_rows: u64,
    pub masked_rows: u64,
    pub bitmask_rows: u64,
    pub bias_rows: u64,
    /// The requests' penalty slots compared after their steps, and those that differ.
    pub slots: u64,
    pub slots_differ: u64,
    /// Accepted rows whose logprobs were compared, those out of tolerance, and the largest difference seen.
    pub logprob_rows: u64,
    pub logprob_bad: u64,
    pub logprob_max_err: f64,
    /// The first difference found.
    pub first: Option<String>,
}

impl EditCheck {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"steps": self.steps, "rows": self.rows, "rows_differ": self.rows_differ,
            "penalty_rows": self.penalty_rows, "draft_rows": self.draft_rows, "masked_rows": self.masked_rows,
            "bitmask_rows": self.bitmask_rows, "bias_rows": self.bias_rows, "slots": self.slots,
            "slots_differ": self.slots_differ, "logprob_rows": self.logprob_rows, "logprob_bad": self.logprob_bad,
            "logprob_max_err": self.logprob_max_err, "logprob_tol": LOGPROB_TOL, "first": self.first})
    }

    fn note(&mut self, what: impl FnOnce() -> String) {
        if self.first.is_none() {
            self.first = Some(what());
        }
    }

    /// Whether a device logprob passes against the host's; records the difference.
    fn close(&mut self, device: f32, host: f32) -> bool {
        if device.to_bits() == host.to_bits() {
            return true;
        }
        let e = if device.is_finite() && host.is_finite() { (f64::from(device) - f64::from(host)).abs() } else { f64::INFINITY };
        if e > self.logprob_max_err {
            self.logprob_max_err = e;
        }
        e <= LOGPROB_TOL * f64::from(host.abs()).max(1.0)
    }
}

fn state_bits(s: &HostState) -> Vec<u32> {
    s.0.iter().chain(&s.1).chain(&s.2).map(|v| v.to_bits()).collect()
}

fn download_i32<D: Device>(dev: &mut D, ptr: DevPtr, n: usize) -> Result<Vec<i32>> {
    let mut b = vec![0u8; n * 4];
    dev.download(ptr, &mut b)?;
    Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
}

/// Device intermediates of a sampled accept, for the bitwise checks: fp32 `[rows, vocab]` after the softmax
/// and after each renormalization that ran.
#[derive(Clone, Copy, Debug, Default)]
pub struct AcceptTrace {
    pub probs: Option<DevPtr>,
    pub top_k: Option<DevPtr>,
    pub top_p: Option<DevPtr>,
    /// After the `min_p` cut, which runs in place: the last of the buffers above.
    pub min_p: Option<DevPtr>,
}

/// Which library runs the top-k and top-p renormalizations of a sampled accept.
///
/// The competitor's calls go to its FlashInfer 0.7.2 JIT `sampling` module through TVM-FFI (a kit with the
/// `flashinfer_sampling` role), as its sampled verify makes them: `top_k_renorm_probs` and
/// `top_p_renorm_probs` with per-row arrays and scalar 0, the zeroed 1 MiB top-k row states and the AIR top-p
/// workspace of `flashinfer/sampling.py`. Host orchestration only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Renorm {
    /// The default: the sampling crate's top-k ([`Device::top_k_renorm`]: FlashInfer's radix top-k with
    /// `deterministic` true, one launch per group of rows that keeps a CTA group on one row) and the
    /// competitor's AIR top-p with `is_deterministic` true (integer histograms, 8-byte workspace entries),
    /// so a row's renormalized probabilities do not depend on the order the CTAs add up in.
    #[default]
    TopPCompetitorDet,
    /// The sampling crate for both ([`Device::top_k_renorm`] and [`Device::top_p_renorm`], FlashInfer
    /// 0.7.1's ternary-search top-p); kept for timing and comparison.
    Crate,
    /// The competitor's calls for both, not deterministic, as the competitor makes them; for comparison.
    Competitor,
    /// The competitor's calls for both with `is_deterministic` true; for comparison.
    CompetitorDet,
}

impl Renorm {
    pub const ALL: [Renorm; 4] = [Renorm::TopPCompetitorDet, Renorm::Crate, Renorm::Competitor, Renorm::CompetitorDet];

    pub fn parse(s: &str) -> Option<Renorm> {
        Renorm::ALL.into_iter().find(|r| r.name() == s)
    }

    pub fn name(self) -> &'static str {
        match self {
            Renorm::TopPCompetitorDet => "top-p-competitor-det",
            Renorm::Crate => "crate",
            Renorm::Competitor => "competitor",
            Renorm::CompetitorDet => "competitor-det",
        }
    }

    /// The `is_deterministic` argument of the competitor's top-k call (None: the sampling crate's top-k).
    pub fn competitor_top_k(self) -> Option<bool> {
        match self {
            Renorm::TopPCompetitorDet | Renorm::Crate => None,
            Renorm::Competitor => Some(false),
            Renorm::CompetitorDet => Some(true),
        }
    }

    /// The `is_deterministic` argument of the competitor's top-p call (None: the sampling crate's top-p).
    pub fn competitor_top_p(self) -> Option<bool> {
        match self {
            Renorm::Crate => None,
            Renorm::Competitor => Some(false),
            Renorm::TopPCompetitorDet | Renorm::CompetitorDet => Some(true),
        }
    }
}

/// The top-k row states `flashinfer/sampling.py` passes to `top_k_renorm_probs` (1 MiB, zeroed when made;
/// the kernel's last CTA of a row group clears its state again).
pub const FI_ROW_STATES_BYTES: usize = 1 << 20;

/// The AIR top-p workspace `flashinfer/sampling.py` (0.7.2) allocates for `top_p_renorm_probs`: the
/// counters, the histogram (float entries, or 64-bit integers when deterministic), the count histogram and
/// two candidate buffers, each per row and aligned to 256 bytes.
pub fn fi_top_p_workspace_bytes(rows: usize, vocab: usize, deterministic: bool) -> usize {
    let a = |x: usize| x.div_ceil(256) * 256;
    let buf_len = a(vocab / 32).max(256);
    let hist_entry = if deterministic { 8 } else { 4 };
    a(384 * rows) + a(hist_entry * 2048 * rows) + a(4 * 2048 * rows) + 2 * a(4 * buf_len * rows)
}

/// The arguments of the competitor's `top_k_renorm_probs(probs, renorm_probs, maybe_top_k_arr, top_k_val,
/// is_deterministic, row_states_buffer)` on `rows` fp32 rows of `vocab`: the per-row int32 `top_k` array,
/// `top_k_val` 0, the 1 MiB row states (zeroed by the caller).
pub fn fi_top_k_args(probs: DevPtr, out: DevPtr, top_k: DevPtr, rows: usize, vocab: usize, row_states: DevPtr, det: bool) -> Vec<Arg> {
    vec![
        tensor(probs, Dt::F32, &[rows, vocab]),
        tensor(out, Dt::F32, &[rows, vocab]),
        tensor(top_k, Dt::I32, &[rows]),
        Arg::Int(0),
        Arg::Bool(det),
        tensor(row_states, Dt::U8, &[FI_ROW_STATES_BYTES]),
    ]
}

/// The arguments of the competitor's `top_p_renorm_probs(probs, renorm_probs, maybe_top_p_arr, top_p_val,
/// is_deterministic, workspace)`: the per-row fp32 `top_p` array, `top_p_val` 0, the workspace of
/// [`fi_top_p_workspace_bytes`] (not cleared: `torch.empty`).
#[allow(clippy::too_many_arguments)]
pub fn fi_top_p_args(probs: DevPtr, out: DevPtr, top_p: DevPtr, rows: usize, vocab: usize, workspace: DevPtr, workspace_bytes: usize, det: bool) -> Vec<Arg> {
    vec![
        tensor(probs, Dt::F32, &[rows, vocab]),
        tensor(out, Dt::F32, &[rows, vocab]),
        tensor(top_p, Dt::F32, &[rows]),
        Arg::Float(0.0),
        Arg::Bool(det),
        tensor(workspace, Dt::U8, &[workspace_bytes]),
    ]
}

/// The competitor's renormalizations of a sampled stage, each with its buffer and `is_deterministic` (none:
/// the sampling crate's, or that renormalization does not run).
#[derive(Clone, Copy, Debug, Default)]
struct FiBufs {
    /// The top-k row states and `is_deterministic`.
    top_k: Option<(DevPtr, bool)>,
    /// The top-p workspace, its bytes and `is_deterministic`.
    top_p: Option<(DevPtr, usize, bool)>,
}

/// The buffers of a sampled accept: per-row temperatures, the top-k, top-p and min-p of the requests that cut
/// (none: that renormalization does not run), the softmax and renormalization outputs, the zero draft probabilities
/// and the coins.
struct SampledBufs {
    temps: DevPtr,
    top_k: Option<DevPtr>,
    top_p: Option<DevPtr>,
    min_p: Option<DevPtr>,
    probs: DevPtr,
    top_k_out: DevPtr,
    top_p_out: DevPtr,
    draft: DevPtr,
    coins: DevPtr,
    finals: DevPtr,
}

/// The logprob buffers of an accept step: the requests that ask (their order in the step), their rows (int64
/// `[m]`, four per request), the rows' temperatures (fp32 `[m]`) and the outputs.
struct LogprobBufs {
    asked: Vec<usize>,
    m: usize,
    index: DevPtr,
    temps: DevPtr,
    /// The temperatures on the host (the check mode's reference).
    host_temps: Vec<f32>,
    chosen: DevPtr,
    values: DevPtr,
    ids: DevPtr,
}

/// One accept step staged on the device: every input uploaded and every buffer allocated (the inputs are known
/// on the host before the verify runs), so [`AcceptStage::launch`] only enqueues kernels and the step can go on
/// to the draft extend with no host synchronization; [`AcceptStage::collect`] reads the results back.
pub struct AcceptStage {
    b: usize,
    vocab: usize,
    cand: DevPtr,
    idx: DevPtr,
    nxt: DevPtr,
    sib: DevPtr,
    /// int32 `[4 b]`: the accepted tokens and the next bonus (SGLang's `predict`, the draft extend's input ids).
    pub predict: DevPtr,
    /// int32 `[b, 4]`.
    pub accept_index: DevPtr,
    /// int32 `[b]`: the accepted drafts (`accept_token_num`, the draft extend's `num_correct_drafts`).
    pub count: DevPtr,
    /// The greedy verify's target (int64 `[4 b]`), or the sampled verify's buffers.
    target: Option<DevPtr>,
    sampled: Option<SampledBufs>,
    /// The rows' logit edits and draft penalties, rows of the step.
    edits: Vec<RowRequest>,
    chains: Vec<DraftPenalties>,
    logprobs: Option<LogprobBufs>,
    /// The renormalizations' choice ([`AcceptStage::set_renorm`]) and the competitor's buffers.
    renorm: Renorm,
    fi: FiBufs,
}

/// Uploads the inputs of the accept step of `reqs` and allocates its buffers in the caller's step memory.
pub fn accept_stage<D: Device>(dev: &mut D, vocab: usize, reqs: &[AcceptReq]) -> Result<AcceptStage> {
    let b = reqs.len();
    if b == 0 {
        return Err(err("no requests"));
    }
    let rows = b * CHAIN;
    let candidates: Vec<i64> = reqs.iter().flat_map(|r| r.candidates).collect();
    if candidates.iter().any(|&t| t < 0 || t as usize >= vocab) {
        return Err(err("a candidate outside the vocabulary"));
    }
    let mut edits = Vec::new();
    let mut chains = Vec::new();
    for (i, r) in reqs.iter().enumerate() {
        let at = (i * CHAIN) as u32;
        for e in &r.edits {
            if e.row as usize >= CHAIN {
                return Err(err(format!("request {i}: a logit edit of row {}", e.row)));
            }
            edits.push(RowRequest { row: at + e.row, ..e.clone() });
        }
        if let Some(c) = &r.draft_penalties {
            if c.rows.iter().any(|&(row, _)| row == 0 || row as usize >= CHAIN) {
                return Err(err(format!("request {i}: draft penalties outside rows 1 to 3")));
            }
            chains.push(DraftPenalties { rows: c.rows.iter().map(|&(row, t)| (at + row, t)).collect(), ..c.clone() });
        }
    }
    if (!edits.is_empty() || !chains.is_empty()) && vocab != crate::mimo::sampler::VOCAB as usize {
        return Err(err("logit edits need the model's vocabulary"));
    }
    let (index, next, sibling) = chain_tree(b);
    let cand = upload_i64(dev, &candidates)?;
    let idx = upload_i64(dev, &index)?;
    let nxt = upload_i64(dev, &next)?;
    let sib = upload_i64(dev, &sibling)?;
    let predict = upload_i32(dev, &vec![0; rows])?;
    let accept_index = upload_i32(dev, &vec![-1; rows])?;
    let count = upload_i32(dev, &vec![0; b])?;
    let greedy = reqs.iter().all(|r| r.sampling.is_none_or(|s| s.top_k <= 1));
    let (target, sampled) = if greedy {
        (Some(dev.alloc(rows * 8)?), None)
    } else {
        if vocab % 4 != 0 {
            return Err(err("the sampled accept needs a vocabulary that is a multiple of 4 (vec 4)"));
        }
        let s: Vec<AcceptSampling> = reqs.iter().map(|r| r.sampling.unwrap_or_else(|| AcceptSampling::greedy([0.0; CHAIN], 0.0))).collect();
        let per_row = |f: &dyn Fn(&AcceptSampling) -> f32| -> Vec<u8> { s.iter().flat_map(|x| std::iter::repeat_n(f(x), CHAIN)).flat_map(f32::to_le_bytes).collect() };
        let temps = upload(dev, &per_row(&|x| x.temperature))?;
        let top_k = if s.iter().any(|x| x.top_k != TOP_K_ALL) {
            let k: Vec<i32> = s.iter().flat_map(|x| std::iter::repeat_n(x.top_k, CHAIN)).collect();
            Some(upload_i32(dev, &k)?)
        } else {
            None
        };
        let top_p = if s.iter().any(|x| x.top_p != 1.0) { Some(upload(dev, &per_row(&|x| x.top_p))?) } else { None };
        let min_p = if s.iter().any(|x| x.min_p > 0.0) { Some(upload(dev, &per_row(&|x| x.min_p))?) } else { None };
        let coins = upload(dev, &s.iter().flat_map(|x| x.coins).flat_map(f32::to_le_bytes).collect::<Vec<u8>>())?;
        let finals = upload(dev, &s.iter().flat_map(|x| x.final_coin.to_le_bytes()).collect::<Vec<u8>>())?;
        let probs = dev.alloc(rows * vocab * 4)?;
        let top_k_out = if top_k.is_some() { dev.alloc(rows * vocab * 4)? } else { 0 };
        let top_p_out = if top_p.is_some() { dev.alloc(rows * vocab * 4)? } else { 0 };
        let draft = dev.alloc(rows * vocab * 4)?;
        (None, Some(SampledBufs { temps, top_k, top_p, min_p, probs, top_k_out, top_p_out, draft, coins, finals }))
    };
    // The logprobs are of `logits / T`, the row sampler's, whatever the batch: SGLang does not divide an
    // all-greedy batch, where a request with top-k 1 may still have a temperature other than 1.
    let asked: Vec<usize> = (0..b).filter(|&i| reqs[i].logprobs).collect();
    let logprobs = if asked.is_empty() {
        None
    } else {
        let index: Vec<i64> = asked.iter().flat_map(|&i| (0..CHAIN).map(move |j| (i * CHAIN + j) as i64)).collect();
        let m = index.len();
        let host_temps: Vec<f32> = asked.iter().flat_map(|&i| std::iter::repeat_n(reqs[i].sampling.map_or(1.0, |s| s.temperature), CHAIN)).collect();
        let temps: Vec<u8> = host_temps.iter().flat_map(|t| t.to_le_bytes()).collect();
        let (index, temps) = (upload_i64(dev, &index)?, upload(dev, &temps)?);
        let (chosen, values, ids) = (dev.alloc(m * 4)?, dev.alloc(m * TOP_LOGPROBS * 4)?, dev.alloc(m * TOP_LOGPROBS * 8)?);
        Some(LogprobBufs { asked, m, index, temps, host_temps, chosen, values, ids })
    };
    let mut stage = AcceptStage { b, vocab, cand, idx, nxt, sib, predict, accept_index, count, target, sampled, edits, chains, logprobs, renorm: Renorm::Crate, fi: FiBufs::default() };
    stage.set_renorm(dev, Renorm::default())?;
    Ok(stage)
}

impl AcceptStage {
    pub fn requests(&self) -> usize {
        self.b
    }

    /// Runs the renormalizations of a sampled stage with `renorm` ([`accept_stage`] sets the default); the
    /// competitor's buffers are allocated here, in the caller's step memory. A greedy stage has none to switch.
    pub fn set_renorm<D: Device>(&mut self, dev: &mut D, renorm: Renorm) -> Result<()> {
        self.renorm = renorm;
        self.fi = FiBufs::default();
        if let Some(s) = &self.sampled {
            if let (Some(_), Some(det)) = (s.top_k, renorm.competitor_top_k()) {
                self.fi.top_k = Some((dev.alloc(FI_ROW_STATES_BYTES)?, det));
            }
            if let (Some(_), Some(det)) = (s.top_p, renorm.competitor_top_p()) {
                let bytes = fi_top_p_workspace_bytes(self.b * CHAIN, self.vocab, det);
                self.fi.top_p = Some((dev.alloc(bytes)?, bytes, det));
            }
        }
        Ok(())
    }

    /// The renormalizations' choice ([`AcceptStage::set_renorm`]).
    pub fn renorm(&self) -> Renorm {
        self.renorm
    }

    /// Enqueues the accept step on the fp32 logits `[4 b, vocab]` of the verify rows (no synchronization): the
    /// rows' logit edits (in place), the kernels, the logprobs. With `check` (the check mode), the step also
    /// synchronizes and compares the edits and the logprobs with the host reference.
    pub fn launch<D: Device>(&self, dev: &mut D, logits: DevPtr, trace: Option<&mut AcceptTrace>, mut check: Option<&mut EditCheck>) -> Result<()> {
        let (b, vocab) = (self.b, self.vocab);
        let rows = b * CHAIN;
        let mut edited = None;
        if !self.edits.is_empty() || !self.chains.is_empty() {
            match check.as_deref_mut() {
                Some(c) => edited = Some(self.checked_edits(dev, logits, c)?),
                None => dev.edit_rows_f32(logits, rows, &self.edits, &self.chains)?,
            }
        }
        self.kernels(dev, logits, trace)?;
        if let Some(l) = &self.logprobs {
            let spec = SpecLogprobs {
                logits,
                rows,
                vocab,
                index: l.index,
                m: l.m,
                temps: l.temps,
                predict: self.predict,
                top: TOP_LOGPROBS,
                chosen: l.chosen,
                values: l.values,
                ids: l.ids,
            };
            dev.spec_logprobs(&spec)?;
            if let Some(c) = check {
                self.check_logprobs(dev, logits, l, edited, c)?;
            }
        }
        Ok(())
    }

    /// The check mode's edits: the rows and the penalty slots they start from read back, the device's edits run
    /// and synchronized, then the rows and the requests' slots compared with the host reference. Returns the
    /// edited rows as the device left them.
    fn checked_edits<D: Device>(&self, dev: &mut D, logits: DevPtr, c: &mut EditCheck) -> Result<Vec<f32>> {
        let (rows, vocab) = (self.b * CHAIN, self.vocab);
        dev.sync()?;
        let mut want = download_f32(dev, logits, rows * vocab)?;
        let own: BTreeSet<u32> = self.edits.iter().filter_map(|e| e.penalty.as_ref().map(|p| p.slot)).collect();
        let mut pen = HostPenalties::default();
        for &s in own.iter().chain(self.chains.iter().map(|ch| &ch.from)) {
            if pen.slot(s).is_none() {
                pen.set_slot(s, dev.read_penalty_slot(s)?);
            }
        }
        dev.edit_rows_f32(logits, rows, &self.edits, &self.chains)?;
        dev.sync()?;
        let got = download_f32(dev, logits, rows * vocab)?;
        host_verify_edits(&mut want, vocab, &self.edits, &self.chains, &mut pen);
        c.steps += 1;
        for r in 0..rows {
            let (g, w) = (&got[r * vocab..(r + 1) * vocab], &want[r * vocab..(r + 1) * vocab]);
            c.rows += 1;
            if let Some(k) = (0..vocab).find(|&k| g[k].to_bits() != w[k].to_bits()) {
                c.rows_differ += 1;
                let step = c.steps;
                c.note(|| format!("step {step}: row {r}, token {k}: device {} host {}", g[k], w[k]));
            }
        }
        for e in &self.edits {
            c.penalty_rows += u64::from(e.penalty.is_some());
            c.masked_rows += u64::from(!e.masked.is_empty());
            c.bitmask_rows += u64::from(e.grammar.is_some());
            c.bias_rows += u64::from(!e.extras.logit_bias.is_empty());
        }
        c.draft_rows += self.chains.iter().map(|ch| ch.rows.len() as u64).sum::<u64>();
        // The requests' own slots after the step: the committed tokens recorded, no draft.
        for &s in &own {
            c.slots += 1;
            let device = dev.read_penalty_slot(s)?;
            if pen.slot(s).map(state_bits) != Some(state_bits(&device)) {
                c.slots_differ += 1;
                let step = c.steps;
                c.note(|| format!("step {step}: penalty slot {s} differs after the step"));
            }
        }
        Ok(got)
    }

    /// The check mode's logprobs: for each asking request's accepted rows, the chosen value against the host's
    /// log-softmax of the edited row at the accepted token, and the top values against the host's at their ids,
    /// the ids distinct, in order, and none below the host's top-k bound.
    fn check_logprobs<D: Device>(&self, dev: &mut D, logits: DevPtr, l: &LogprobBufs, edited: Option<Vec<f32>>, c: &mut EditCheck) -> Result<()> {
        let (rows, vocab) = (self.b * CHAIN, self.vocab);
        dev.sync()?;
        let x = match edited {
            Some(x) => x,
            None => download_f32(dev, logits, rows * vocab)?,
        };
        let predict = download_i32(dev, self.predict, rows)?;
        let count = download_i32(dev, self.count, self.b)?;
        let chosen = download_f32(dev, l.chosen, l.m)?;
        let values = download_f32(dev, l.values, l.m * TOP_LOGPROBS)?;
        let mut raw = vec![0u8; l.m * TOP_LOGPROBS * 8];
        dev.download(l.ids, &mut raw)?;
        let ids: Vec<i64> = raw.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().expect("8 bytes"))).collect();
        for (k, &i) in l.asked.iter().enumerate() {
            let accepted = usize::try_from(count[i]).ok().filter(|&n| n < CHAIN).ok_or_else(|| err(format!("request {i}: accept count {}", count[i])))?;
            for j in 0..=accepted {
                let (r, q) = (i * CHAIN + j, k * CHAIN + j);
                let host = host_log_softmax(&x[r * vocab..(r + 1) * vocab], l.host_temps[q]);
                let t = usize::try_from(predict[r]).ok().filter(|&t| t < vocab).ok_or_else(|| err(format!("request {i}: token {}", predict[r])))?;
                c.logprob_rows += 1;
                let mut bad = Vec::new();
                if !c.close(chosen[q], host[t]) {
                    bad.push(format!("chosen {} host {}", chosen[q], host[t]));
                }
                let (top, tid) = (&values[q * TOP_LOGPROBS..(q + 1) * TOP_LOGPROBS], &ids[q * TOP_LOGPROBS..(q + 1) * TOP_LOGPROBS]);
                let mut sorted = host.clone();
                sorted.select_nth_unstable_by(TOP_LOGPROBS - 1, |a, b| b.total_cmp(a));
                let bound = sorted[TOP_LOGPROBS - 1];
                let above = |h: f32| f64::from(h) >= f64::from(bound) - LOGPROB_TOL * f64::from(bound.abs()).max(1.0);
                let distinct: BTreeSet<i64> = tid.iter().copied().collect();
                if distinct.len() != TOP_LOGPROBS || top.windows(2).any(|w| w[0] < w[1]) {
                    bad.push("top ids repeated or values out of order".into());
                }
                for (&v, &id) in top.iter().zip(tid) {
                    let h = usize::try_from(id).ok().filter(|&h| h < vocab).map(|h| host[h]);
                    match h {
                        Some(h) if c.close(v, h) && above(h) => {}
                        _ => bad.push(format!("top id {id}: device {v} host {h:?} bound {bound}")),
                    }
                }
                if !bad.is_empty() {
                    c.logprob_bad += 1;
                    c.note(|| format!("logprobs of request {i} row {j}: {}", bad.join("; ")));
                }
            }
        }
        Ok(())
    }

    fn kernels<D: Device>(&self, dev: &mut D, logits: DevPtr, trace: Option<&mut AcceptTrace>) -> Result<()> {
        let (b, vocab) = (self.b, self.vocab);
        let rows = b * CHAIN;
        let shape = [b, CHAIN];
        let head = |l: &[Arg]| {
            let mut v = vec![tensor(self.predict, Dt::I32, &[rows]), tensor(self.accept_index, Dt::I32, &shape), tensor(self.count, Dt::I32, &[b])];
            v.extend([tensor(self.cand, Dt::I64, &shape), tensor(self.idx, Dt::I64, &shape), tensor(self.nxt, Dt::I64, &shape), tensor(self.sib, Dt::I64, &shape)]);
            v.extend_from_slice(l);
            v
        };
        if let Some(target) = self.target {
            dev.argmax_f32(logits, rows, vocab, target)?;
            let args = head(&[tensor(target, Dt::I64, &shape)]);
            return call(dev, Entry::VerifyTreeGreedy, args);
        }
        let s = self.sampled.as_ref().ok_or_else(|| err("an accept stage without its verify"))?;
        let mut probs = s.probs;
        dev.temperature_softmax(logits, s.temps, rows, vocab, probs)?;
        let mut tr = AcceptTrace { probs: Some(probs), ..AcceptTrace::default() };
        if let Some(k) = s.top_k {
            match self.fi.top_k {
                None => dev.top_k_renorm(probs, rows, vocab, k, s.top_k_out)?,
                Some((states, det)) => {
                    dev.memset_zero(states, FI_ROW_STATES_BYTES)?;
                    call(dev, Entry::FiTopKRenorm, fi_top_k_args(probs, s.top_k_out, k, rows, vocab, states, det))?;
                }
            }
            probs = s.top_k_out;
            tr.top_k = Some(probs);
        }
        if let Some(p) = s.top_p {
            match self.fi.top_p {
                None => dev.top_p_renorm(probs, rows, vocab, p, s.top_p_out)?,
                Some((workspace, bytes, det)) => {
                    call(dev, Entry::FiTopPRenorm, fi_top_p_args(probs, s.top_p_out, p, rows, vocab, workspace, bytes, det))?
                }
            }
            probs = s.top_p_out;
            tr.top_p = Some(probs);
        }
        if let Some(m) = s.min_p {
            dev.min_p_renorm(probs, rows, vocab, m)?;
            tr.min_p = Some(probs);
        }
        dev.memset_zero(s.draft, rows * vocab * 4)?;
        let probs3 = [b, CHAIN, vocab];
        let args = head(&[tensor(s.coins, Dt::F32, &shape), tensor(s.finals, Dt::F32, &[b]), tensor(probs, Dt::F32, &probs3), tensor(s.draft, Dt::F32, &probs3), Arg::Float(1.0), Arg::Float(1.0)]);
        call(dev, Entry::TreeSampling, args)?;
        if let Some(t) = trace {
            *t = tr;
        }
        Ok(())
    }

    /// Synchronizes and reads the results back (checked against the chain).
    pub fn collect<D: Device>(&self, dev: &mut D) -> Result<Vec<Accepted>> {
        let (b, vocab) = (self.b, self.vocab);
        let rows = b * CHAIN;
        dev.sync()?;
        let p = download_i32(dev, self.predict, rows)?;
        let a = download_i32(dev, self.accept_index, rows)?;
        let n = download_i32(dev, self.count, b)?;
        // Per asking request: its four rows' (chosen bits, top (id, bits)).
        let mut lp: Vec<Vec<(u32, Vec<(i64, u32)>)>> = vec![Vec::new(); b];
        if let Some(l) = &self.logprobs {
            let mut chosen = vec![0u8; l.m * 4];
            let mut values = vec![0u8; l.m * TOP_LOGPROBS * 4];
            let mut ids = vec![0u8; l.m * TOP_LOGPROBS * 8];
            dev.download(l.chosen, &mut chosen)?;
            dev.download(l.values, &mut values)?;
            dev.download(l.ids, &mut ids)?;
            let word = |v: &[u8], k: usize| u32::from_le_bytes(v[k * 4..k * 4 + 4].try_into().expect("4 bytes"));
            for (k, &i) in l.asked.iter().enumerate() {
                for j in 0..CHAIN {
                    let r = k * CHAIN + j;
                    let top = (0..TOP_LOGPROBS)
                        .map(|t| {
                            let id = i64::from_le_bytes(ids[(r * TOP_LOGPROBS + t) * 8..(r * TOP_LOGPROBS + t + 1) * 8].try_into().expect("8 bytes"));
                            if id < 0 || id as usize >= vocab {
                                return Err(err(format!("request {i}: a top logprob id {id} outside the vocabulary")));
                            }
                            Ok((id, word(&values, r * TOP_LOGPROBS + t)))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    lp[i].push((word(&chosen, r), top));
                }
            }
        }
        (0..b)
            .map(|i| {
                let correct = usize::try_from(n[i]).ok().filter(|&c| c < CHAIN).ok_or_else(|| err(format!("request {i}: accept count {}", n[i])))?;
                let predict: [i32; CHAIN] = std::array::from_fn(|j| p[i * CHAIN + j]);
                let accept_index: [i32; CHAIN] = std::array::from_fn(|j| a[i * CHAIN + j]);
                // The chain accepts rows in order: accept_index[j] = 4 i + j for j <= correct.
                if (0..=correct).any(|j| accept_index[j] != (i * CHAIN + j) as i32) {
                    return Err(err(format!("request {i}: accept_index {accept_index:?} is not the chain's")));
                }
                let tokens = predict[..=correct].iter().map(|&t| t as i64).collect::<Vec<_>>();
                if tokens.iter().any(|&t| t < 0 || t as usize >= vocab) {
                    return Err(err(format!("request {i}: a token outside the vocabulary")));
                }
                let logprobs = if lp[i].is_empty() { Vec::new() } else { lp[i][..=correct].to_vec() };
                Ok(Accepted { tokens, correct, predict, accept_index, logprobs })
            })
            .collect()
    }
}

/// The accept step of `reqs` on the fp32 logits `[4 * reqs.len(), vocab]` of their verify rows. Leaves its
/// buffers in the caller's step memory; synchronizes (the results are copied to the host).
pub fn accept<D: Device>(dev: &mut D, logits: DevPtr, vocab: usize, reqs: &[AcceptReq], trace: Option<&mut AcceptTrace>) -> Result<Vec<Accepted>> {
    accept_checked(dev, logits, vocab, reqs, trace, None)
}

/// [`accept`] with the renormalizations of `renorm`.
pub fn accept_with<D: Device>(dev: &mut D, logits: DevPtr, vocab: usize, reqs: &[AcceptReq], trace: Option<&mut AcceptTrace>, renorm: Renorm) -> Result<Vec<Accepted>> {
    let mut stage = accept_stage(dev, vocab, reqs)?;
    stage.set_renorm(dev, renorm)?;
    stage.launch(dev, logits, trace, None)?;
    stage.collect(dev)
}

/// [`accept`] with the check mode's comparisons when `check` is given.
pub fn accept_checked<D: Device>(dev: &mut D, logits: DevPtr, vocab: usize, reqs: &[AcceptReq], trace: Option<&mut AcceptTrace>, check: Option<&mut EditCheck>) -> Result<Vec<Accepted>> {
    let stage = accept_stage(dev, vocab, reqs)?;
    stage.launch(dev, logits, trace, check)?;
    stage.collect(dev)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chain_tree_is_the_competitors() {
        let (i, n, s) = chain_tree(2);
        assert_eq!(i, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(n, vec![1, 2, 3, -1, 1, 2, 3, -1]);
        assert_eq!(s, vec![-1; 8]);
    }

    #[test]
    fn murmur_hash32_matches_the_reference_mixing() {
        // A transcription of the competitor's kernel with explicit 64-bit masking, as its Triton code does.
        fn reference(seed: u64, pos: u32, col: u32) -> u32 {
            let rotl = |x: u64, r: u32| ((x << r) | (x >> (32 - r))) & 0xFFFF_FFFF;
            let mix = |h: u64, k: u64| {
                let mut k = (k * 0xCC9E_2D51) & 0xFFFF_FFFF;
                k = rotl(k, 15);
                k = (k * 0x1B87_3593) & 0xFFFF_FFFF;
                let mut h = h ^ k;
                h = rotl(h, 13);
                (h * 5 + 0xE654_6B64) & 0xFFFF_FFFF
            };
            let mut h = mix(0, seed & 0xFFFF_FFFF);
            h = mix(h, seed >> 32);
            h = mix(h, pos as u64);
            h = mix(h, col as u64);
            h ^= 16;
            h ^= h >> 16;
            h = (h * 0x85EB_CA6B) & 0xFFFF_FFFF;
            h ^= h >> 13;
            h = (h * 0xC2B2_AE35) & 0xFFFF_FFFF;
            (h ^ (h >> 16)) as u32
        }
        for (seed, pos, col) in [(0u64, 0u32, 0u32), (42, 2048, 3), (u64::MAX, u32::MAX, 4), (0x1234_5678_9ABC_DEF0, 77, 1)] {
            assert_eq!(murmur_hash32(seed, pos, col), reference(seed, pos, col));
        }
    }

    /// fp32 logits `[4 b, vocab]` with each row's peak at `peaks[row]` (50 above the rest).
    fn peaked(peaks: &[usize], vocab: usize) -> Vec<u8> {
        peaks.iter().flat_map(|&p| (0..vocab).map(move |t| if t == p { 50.0f32 } else { (t % 3) as f32 * 0.01 })).flat_map(f32::to_le_bytes).collect()
    }

    fn walk(sampling: [Option<AcceptSampling>; 2]) -> Vec<Accepted> {
        let mut dev = crate::mimo::device::fake::FakeDevice::new();
        dev.symmetric = true;
        let vocab = 16;
        // Request 0: the target's argmax is 5, 6, 7, 1; drafts 5, 6, 2 (the third is rejected).
        // Request 1: the target's argmax is 0, ..; draft 3 is rejected at once.
        let bytes = peaked(&[5, 6, 7, 1, 0, 2, 2, 2], vocab);
        let logits = dev.alloc(bytes.len()).unwrap();
        dev.upload(logits, &bytes).unwrap();
        let reqs = [
            AcceptReq { candidates: [9, 5, 6, 2], sampling: sampling[0], ..AcceptReq::default() },
            AcceptReq { candidates: [4, 3, 2, 2], sampling: sampling[1], ..AcceptReq::default() },
        ];
        accept(&mut dev, logits, vocab, &reqs, None).unwrap()
    }

    #[test]
    fn the_chain_keeps_the_accepted_drafts_and_the_next_bonus() {
        let greedy = walk([None, None]);
        assert_eq!((greedy[0].tokens.clone(), greedy[0].correct), (vec![5, 6, 7], 2));
        assert_eq!((greedy[1].tokens.clone(), greedy[1].correct), (vec![0], 0));
        assert_eq!(greedy[0].accept_index, [0, 1, 2, -1]);
        assert_eq!(greedy[1].predict, [0, 0, 0, 0]);
        // A batch that samples walks every row with the sampling kernel; near one-hot rows give the same walk.
        let t1 = AcceptSampling { temperature: 1.0, top_k: TOP_K_ALL, top_p: 1.0, min_p: 0.0, coins: [0.5; CHAIN], final_coin: 0.5 };
        let sampled = walk([None, Some(t1)]);
        assert_eq!(sampled.iter().map(|x| x.tokens.clone()).collect::<Vec<_>>(), vec![vec![5, 6, 7], vec![0]]);
    }

    /// `min_p` after the top-k and the top-p: the rows of a request that has one hold the distribution the row
    /// sampler draws from, every token it commits is in that support whatever the coins, and nothing else in the
    /// batch changes, bit for bit. Without one nothing is launched.
    #[test]
    fn min_p_cuts_the_rows_of_the_requests_that_have_one() {
        use crate::mimo::sampler::{host_filter, host_softmax, RowSampling};
        let vocab = 16;
        // Distinct values a third apart, in another order on every row.
        let logits: Vec<f32> = (0..8 * vocab).map(|i| ((i % vocab * 5 + i / vocab * 3) % vocab) as f32 / 3.0).collect();
        let row = |r: usize| &logits[r * vocab..(r + 1) * vocab];
        let seeds = 0..60u64;
        // The rows the tree sampling reads, both requests' outcomes and the renormalization calls.
        let run = |min_p: [f32; 2], top_k: i32, top_p: f32, seed: u64| {
            let mut dev = crate::mimo::device::fake::FakeDevice::new();
            dev.symmetric = true;
            dev.log_calls = true;
            let at = upload(&mut dev, &logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            // Drafts over the whole vocabulary, so that every `min_p` below meets drafts outside its support.
            let reqs = [0, 1].map(|i| {
                let (coins, final_coin) = seeded_coins(seed, i as u64);
                let d = |j: u64| ((seed * 7 + j * 3 + i as u64) % vocab as u64) as i64;
                let s = AcceptSampling { temperature: 0.8, top_k, top_p, min_p: min_p[i], coins, final_coin };
                AcceptReq { candidates: [0, d(1), d(2), d(3)], sampling: Some(s), ..AcceptReq::default() }
            });
            let mut tr = AcceptTrace::default();
            let got = accept(&mut dev, at, vocab, &reqs, Some(&mut tr)).unwrap();
            let last = tr.top_p.or(tr.top_k).or(tr.probs).unwrap();
            assert_eq!(tr.min_p, min_p.iter().any(|&m| m > 0.0).then_some(last));
            let calls = dev.call_log.iter().filter(|v| v["call"] == "min_p_renorm").count();
            (download_f32(&mut dev, last, 8 * vocab).unwrap(), got, calls)
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for (top_k, top_p) in [(TOP_K_ALL, 1.0f32), (9, 1.0), (TOP_K_ALL, 0.95), (12, 0.97)] {
            let plain: Vec<_> = seeds.clone().map(|seed| run([0.0; 2], top_k, top_p, seed)).collect();
            assert!(plain.iter().all(|p| p.2 == 0));
            for min_p in [0.0f32, 0.05, 0.5, 1.0] {
                let s = RowSampling { temperature: 0.8, top_p, top_k: if top_k == TOP_K_ALL { -1 } else { top_k }, min_p, seed: 0 };
                let want: Vec<Vec<f32>> = (0..4).map(|r| host_filter(&host_softmax(row(r), 0.8), &s)).collect();
                let (mut outside, mut accepted) = (0, 0);
                for (seed, base) in seeds.clone().zip(&plain) {
                    let (probs, got, calls) = run([min_p, 0.0], top_k, top_p, seed);
                    assert_eq!(calls, usize::from(min_p > 0.0));
                    assert_eq!((bits(&probs[4 * vocab..]), &got[1]), (bits(&base.0[4 * vocab..]), &base.1[1]), "the request without min_p");
                    if min_p == 0.0 {
                        assert_eq!((bits(&probs), &got), (bits(&base.0), &base.1));
                    }
                    for (r, want) in want.iter().enumerate() {
                        for (t, (&p, &w)) in probs[r * vocab..(r + 1) * vocab].iter().zip(want).enumerate() {
                            assert_eq!(p > 0.0, w > 0.0, "min_p {min_p} top-k {top_k} top-p {top_p}: row {r} token {t}");
                            assert!((p - w).abs() < 1e-5, "min_p {min_p}: row {r} token {t}: {p} against {w}");
                        }
                    }
                    let inside = |a: &Accepted| a.tokens.iter().enumerate().all(|(r, &t)| want[r][t as usize] > 0.0);
                    assert!(inside(&got[0]), "min_p {min_p}: {:?}", got[0]);
                    outside += usize::from(!inside(&base.1[0]));
                    accepted += got[0].correct;
                }
                // The same requests without min_p leave the support, so the check above can fail.
                if min_p >= 0.5 || (min_p > 0.0 && top_k == TOP_K_ALL && top_p == 1.0) {
                    assert!(outside > 0, "min_p {min_p} top-k {top_k} top-p {top_p}");
                }
                assert!(accepted > 0, "min_p {min_p}: no draft accepted");
            }
        }
    }

    #[test]
    fn the_competitor_renormalizations_are_called_as_its_verify_calls_them() {
        assert_eq!(fi_top_p_workspace_bytes(4, 152_576, false), 1536 + 32768 + 32768 + 2 * 77824);
        assert_eq!(fi_top_p_workspace_bytes(4, 152_576, true), 1536 + 65536 + 32768 + 2 * 77824);
        assert_eq!((Renorm::parse("competitor"), Renorm::parse("crate"), Renorm::parse("x")), (Some(Renorm::Competitor), Some(Renorm::Crate), None));
        assert_eq!(Renorm::parse("competitor-det"), Some(Renorm::CompetitorDet));
        assert_eq!((Renorm::default(), Renorm::parse("top-p-competitor-det")), (Renorm::TopPCompetitorDet, Some(Renorm::TopPCompetitorDet)));
        for r in Renorm::ALL {
            assert_eq!(Renorm::parse(r.name()), Some(r));
        }
        let vocab = 16;
        // Each run: the accepted runs, the renormalized probabilities, the renormalization calls in order
        // (the crate's device methods, or the competitor's entry with its `is_deterministic`), and the stage's
        // choice. None: `accept` itself, the default.
        let run = |renorm: Option<Renorm>| {
            let mut dev = crate::mimo::device::fake::FakeDevice::new();
            dev.symmetric = true;
            dev.log_calls = true;
            let bytes = peaked(&[5, 6, 7, 1, 0, 2, 2, 2], vocab);
            let logits = dev.alloc(bytes.len()).unwrap();
            dev.upload(logits, &bytes).unwrap();
            let s = AcceptSampling { temperature: 2.0, top_k: 3, top_p: 0.9, min_p: 0.0, coins: [0.5; CHAIN], final_coin: 0.5 };
            let reqs = [
                AcceptReq { candidates: [9, 5, 6, 2], sampling: Some(s), ..AcceptReq::default() },
                AcceptReq { candidates: [4, 3, 2, 2], sampling: Some(AcceptSampling { top_k: TOP_K_ALL, ..s }), ..AcceptReq::default() },
            ];
            let mut tr = AcceptTrace::default();
            let got = match renorm {
                Some(r) => accept_with(&mut dev, logits, vocab, &reqs, Some(&mut tr), r).unwrap(),
                None => accept(&mut dev, logits, vocab, &reqs, Some(&mut tr)).unwrap(),
            };
            let read = |dev: &mut crate::mimo::device::fake::FakeDevice, p: Option<DevPtr>| download_f32(dev, p.unwrap(), 8 * vocab).unwrap();
            let probs = (read(&mut dev, tr.top_k), read(&mut dev, tr.top_p));
            // (The fake answers a competitor call with its host reference, which logs a call of its own.)
            let mut calls: Vec<String> = Vec::new();
            for v in &dev.call_log {
                match v["call"].as_str() {
                    Some("flashinfer_sampling") => calls.push(format!("{} {}", v["entry"].as_str().unwrap(), v["args"][4]["value"].as_bool().unwrap())),
                    Some(c @ ("top_k_renorm" | "top_p_renorm")) => {
                        let inner = if c == "top_k_renorm" { "FiTopKRenorm" } else { "FiTopPRenorm" };
                        if !calls.last().is_some_and(|l| l.starts_with(inner)) {
                            calls.push(c.to_owned());
                        }
                    }
                    _ => {}
                }
            }
            (got, probs, calls)
        };
        let (mine, mine_probs, mine_calls) = run(Some(Renorm::Crate));
        // The fake runs the same host reference for every choice, so the walks and the probabilities agree;
        // only the calls differ.
        for (renorm, want) in [
            (None, ["top_k_renorm", "FiTopPRenorm true"]),
            (Some(Renorm::TopPCompetitorDet), ["top_k_renorm", "FiTopPRenorm true"]),
            (Some(Renorm::Crate), ["top_k_renorm", "top_p_renorm"]),
            (Some(Renorm::Competitor), ["FiTopKRenorm false", "FiTopPRenorm false"]),
            (Some(Renorm::CompetitorDet), ["FiTopKRenorm true", "FiTopPRenorm true"]),
        ] {
            let (got, probs, calls) = run(renorm);
            assert_eq!((&got, &probs), (&mine, &mine_probs), "{renorm:?}");
            assert_eq!(calls, want, "{renorm:?}");
        }
        assert_eq!(mine_calls, ["top_k_renorm", "top_p_renorm"]);
        // A greedy stage keeps no competitor buffer whatever the choice.
        let mut dev = crate::mimo::device::fake::FakeDevice::new();
        let stage = accept_stage(&mut dev, vocab, &[AcceptReq { candidates: [1, 2, 3, 4], ..AcceptReq::default() }]).unwrap();
        assert_eq!((stage.renorm(), stage.fi.top_k.is_none(), stage.fi.top_p.is_none()), (Renorm::TopPCompetitorDet, true, true));
    }

    #[test]
    fn seeded_coins_stay_below_one() {
        for seed in 0..2000u64 {
            let (c, f) = seeded_coins(seed, seed * 7);
            assert!(c.iter().chain([&f]).all(|&x| (0.0..1.0).contains(&x)));
        }
        assert_eq!(seeded_coins(5, 9), seeded_coins(5, 9));
        assert_ne!(seeded_coins(5, 9), seeded_coins(5, 10));
    }
}
