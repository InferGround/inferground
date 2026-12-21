//! Host launch for the immutable DeepInfer fused sampler used by the batched decode workload.

use super::batch_decode::decode_batch_graph_profile::{ReplayDurations, since, start_if};
use super::decode_native_kv::{Handle, Module, args};
use super::dspark_reject::{reject_sampling, RejectPlan};
use super::{Buffer, dtype, f32_le, i32_bytes};
use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr::from_mut;

extern "C" {
    /// Logprobs: DeepSelect's FP32 value-sorted top-k (`ds41f-shim`
    /// `d41f_lib_vendor.cpp`), the kernel DeepInfer's sampler takes its top logprobs from.
    fn d41f_logprob_topk(
        logprobs: *const ds41f_sys::abi::Tensor,
        values: *const ds41f_sys::abi::Tensor,
        indices: *const ds41f_sys::abi::Tensor,
        k: i32,
        stream: *mut c_void,
    ) -> i32;
}

pub(super) const VOCAB: usize = 129_280;
const MAX_ROWS: usize = 192;
const TEMPERATURE: f32 = 1e-5;
const TOP_P: f32 = 1.0;
const TOP_K: i32 = -1;
const THREADS: u32 = 256;
const LSE_SHARED_BYTES: u32 = 67_584;
const SAMPLER_SHARED_BYTES: u32 = 38_016;
/// Structured output: DeepInfer's `apply_token_bitmask_by_step_inplace_tl(129280, has_ftp=False)`
/// (774ce244, harvested by v41f-serve-prep, handoff/g2-s2), launched as its TVM host does:
/// grid (16, rows), 128 threads, 1 KiB of dynamic shared memory, PDL.
const GRAMMAR_ENV: &str = "DS41F_R11_NATIVE_GRAMMAR_BITMASK_DIR";
const GRAMMAR_SHA: &str = "ffd371c04df68fa77e54f2591732f31ffba74a9ba8354e996624ad66194a7463";
const GRAMMAR_THREADS: u32 = 128;
const GRAMMAR_SHARED_BYTES: u32 = 1024;
const GRAMMAR_BLOCKS: u32 = 16;
/// DSpark rejection sampling (`DS41F_DSPARK_REJECT_SAMPLING=1`, [`super::dspark_reject`]):
/// DeepInfer's `fused_sample_tl(129280, True, True)` (774ce244), its reject-sampling instance,
/// launched as its TVM host does: both kernels grid (rows), 256 threads; 67584 bytes of dynamic
/// shared memory for the LSE kernel, 49152 for the sampling kernel.
const REJECT_ENV: &str = "DS41F_R11_NATIVE_FUSED_SAMPLER_REJECT_DIR";
const REJECT_SHA: &str = "06a9db6ddc556fd1751655ce66d96595d20d5548285b6750f80a544fffbd4b64";
const REJECT_SHARED_BYTES: u32 = 49_152;
/// Structured output: 32-bit words of one vocabulary bitmask row (505 x 8 = 4040); bit `t % 32` of
/// word `t / 32` set means token `t` is allowed.
#[allow(dead_code)] // used by serve_rank (dsv41f-serve), which is on the serving branch
pub(super) const BITMASK_WORDS: usize = VOCAB.div_ceil(256) * 8;
const _: () = assert!(BITMASK_WORDS == 4040);

/// Logit processors: device work a caller adds around the next real target launch (SGLang's
/// logit processors: penalties before the grammar bitmask, logit bias after it, and min-p rows
/// re-sampled after the DeepInfer kernel). `logits` is the launch's `[rows, VOCAB]` FP32
/// matrix (modified in place, so the sampling and the logprobs see the processed values);
/// `tokens` is its `[rows]` I32 output, read back after `after_sample`. Every call enqueues on
/// `stream` and does not synchronize.
#[allow(dead_code)] // implemented by dsv41f-serve, which is on the serving branch
pub trait LaunchStage {
    fn before_mask(&mut self, logits: *mut c_void, rows: usize, stream: *mut c_void) -> Result<(), String>;
    fn after_mask(&mut self, logits: *mut c_void, rows: usize, stream: *mut c_void) -> Result<(), String>;
    fn after_sample(&mut self, logits: *mut c_void, rows: usize, tokens: *mut c_void, stream: *mut c_void)
        -> Result<(), String>;
}

/// Token-bitmask diagnostics (`DS41F_G2_DIAG_MASK`, default off): stage a mask for every row
/// of every real target launch that has none. `all` allows every token (outputs must not
/// change), `even` allows even token ids only (every sampled token must be even).
fn diag_mask() -> Option<u32> {
    static MASK: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| match std::env::var("DS41F_G2_DIAG_MASK").as_deref() {
        Ok("all") => Some(u32::MAX),
        Ok("even") => Some(0x5555_5555),
        _ => None,
    })
}

/// Per-row sampling parameters of the target rows. Greedy is
/// the loader's constant (`TEMPERATURE` 1e-5, no top-p / top-k), which the
/// kernel's argmax path takes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
}

impl RowParams {
    pub const GREEDY: Self = Self { temperature: TEMPERATURE, top_p: TOP_P, top_k: TOP_K };

    /// The kernel's values for a request's sampling settings: temperature 0
    /// (or below the greedy constant) is greedy; `top_k` 0 means no top-k.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub fn new(temperature: f32, top_p: f32, top_k: u32) -> Result<Self, String> {
        if !temperature.is_finite() || temperature < 0.0 || !(top_p > 0.0 && top_p <= 1.0) {
            return Err(format!("Unsupported sampling parameters: temperature {temperature}, top_p {top_p}"));
        }
        let top_k = if top_k == 0 { TOP_K } else { i32::try_from(top_k).map_err(|_| "top_k overflow")?.min(VOCAB as i32) };
        Ok(Self { temperature: temperature.max(TEMPERATURE), top_p, top_k })
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= TEMPERATURE
    }
}

/// Most top logprobs one row returns (`Capabilities.max_top_logprobs`).
pub const MAX_TOP_LOGPROBS: u8 = 20;

/// The logprobs of one sampled row, as the shared backend contract
/// `inferground_backend::TokenLogprob` defines them ("after sampling transforms, like
/// SGLang"): `log_softmax(logits / T)` with the request's temperature (1 for a greedy
/// row), before top-p and top-k.
#[derive(Clone, Debug, PartialEq)]
pub struct RowLogprobs {
    /// The sampled token's logprob.
    pub token: f32,
    /// The `k` most likely tokens, most likely first (lower id on a tie).
    pub top: Vec<(u32, f32)>,
}

/// The rows of a launch of `n` rows that want logprobs, with their `k`
/// (capped at [`MAX_TOP_LOGPROBS`]); `None` when none does, and then the
/// sampler issues nothing beyond its two usual kernels.
fn logprob_plan(ks: &[u8], n: usize) -> Option<Vec<(usize, u8)>> {
    let plan: Vec<(usize, u8)> = ks
        .iter()
        .take(n)
        .enumerate()
        .filter(|(_, &k)| k > 0)
        .map(|(row, &k)| (row, k.min(MAX_TOP_LOGPROBS)))
        .collect();
    (!plan.is_empty()).then_some(plan)
}

#[derive(Clone, Copy)]
pub(super) struct SamplingRow {
    pub(super) seed: u64,
    /// Number of context tokens consumed, including the last prompt/decode token.
    pub(super) context_len: usize,
}

fn rng_arguments(rows: &[SamplingRow]) -> Result<(Vec<u8>, Vec<u8>), String> {
    let mut positions = Vec::with_capacity(rows.len());
    let mut seeds = Vec::with_capacity(rows.len() * size_of::<u64>());
    for row in rows {
        let position = i32::try_from(row.context_len)
            .ok()
            .filter(|&n| n > 0 && n <= i32::MAX / 3)
            .ok_or("Native sampler context length is outside the RNG position range")?;
        positions.push(position);
        seeds.extend_from_slice(&row.seed.to_le_bytes());
    }
    Ok((i32_bytes(&positions), seeds))
}

pub(super) struct Fp32LogitsBatch {
    pub(super) context_len: usize,
    pub(super) rows: usize,
    pub(super) bytes: usize,
    pub(super) nonfinite: usize,
}

fn inspect_fp32_logits(bytes: &[u8], rows: usize, context_len: usize) -> Result<Fp32LogitsBatch, String> {
    if rows == 0 || rows.checked_mul(VOCAB * size_of::<f32>()) != Some(bytes.len()) {
        return Err("FP32 finiteness audit requires the complete vocabulary of each sampled row".into());
    }
    let nonfinite = bytes.chunks_exact(size_of::<f32>()).filter(|word| {
        !f32::from_le_bytes((*word).try_into().expect("four-byte FP32 logit")).is_finite()
    }).count();
    Ok(Fp32LogitsBatch { context_len, rows, bytes: bytes.len(), nonfinite })
}

/// Sampling diagnostics (`DS41F_DIAG_SAMPLING=T,top_p,top_k,seed_add`, default off): every real
/// target launch first sets all its rows to these parameters through `set_rows` (the call a
/// serving loop makes) and adds `seed_add` to every row's seed. The closed-loop probe then
/// samples instead of decoding greedily, which checks the per-row parameter path on a GPU.
fn diag_sampling() -> Option<(RowParams, u64)> {
    static PARAMS: std::sync::OnceLock<Option<(RowParams, u64)>> = std::sync::OnceLock::new();
    *PARAMS.get_or_init(|| {
        let text = std::env::var("DS41F_DIAG_SAMPLING").ok()?;
        let parts: Vec<&str> = text.split(',').map(str::trim).collect();
        let [t, p, k, add] = parts.as_slice() else { panic!("DS41F_DIAG_SAMPLING={text}: expected T,top_p,top_k,seed_add") };
        let params = RowParams::new(t.parse().ok()?, p.parse().ok()?, k.parse().ok()?)
            .unwrap_or_else(|error| panic!("DS41F_DIAG_SAMPLING={text}: {error}"));
        Some((params, add.parse().ok()?))
    })
}

/// `DS41F_DIAG_SAMPLER_TEMPS=1` (default off): the first launches print the per-row temperature
/// and top-k the kernels are about to read, downloaded from the device buffers.
fn diag_sampler_temps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS41F_DIAG_SAMPLER_TEMPS").as_deref() == Ok("1"))
}

/// The draft sampler's per-row parameters (`DS41F_DSPARK_REJECT_SAMPLING=1`): device arrays of
/// one temperature, top-p and top-k per row, read with stride 1, instead of the greedy row read
/// with stride 0.
#[derive(Clone, Copy)]
pub(super) struct DraftRowParams {
    pub(super) temperatures: *mut c_void,
    pub(super) top_ps: *mut c_void,
    pub(super) top_ks: *mut c_void,
}

/// The reject-sampling instance's two kernels.
struct RejectKernels {
    module: Module,
    lse: Handle,
    sample: Handle,
}

/// What the reject pass of one launch leaves for the host: its tokens and accept results, and
/// the kernel's other buffers, held until the host has read the results.
struct RejectOutputs {
    tokens: Buffer,
    accept: Buffer,
    _held: [Buffer; 5],
}

/// A provider of one target launch's token bitmask ([`NativeSampler::with_late_bitmask`]): the
/// rows to mask and their words, as [`NativeSampler::set_token_bitmask`] takes them, or `None`.
pub(super) type LateBitmask<'a> = dyn FnMut() -> Result<Option<(Vec<usize>, Vec<u32>)>, String> + 'a;

pub(super) struct NativeSampler {
    module: Module,
    lse: Handle,
    sample: Handle,
    temperatures: Buffer,
    top_ps: Buffer,
    top_ks: Buffer,
    /// What the three row buffers hold now (they are rewritten in place, so
    /// captured graphs keep their addresses).
    rows: RefCell<Vec<RowParams>>,
    /// One greedy row read with stride 0 by the DSpark draft sampler: drafts
    /// stay deterministic proposals whatever the target rows sample, and the
    /// verify prefix match is exact. With `DS41F_DSPARK_REJECT_SAMPLING=1` the draft
    /// takes its requests' parameters instead ([`DraftRowParams`]).
    draft_temperature: Buffer,
    draft_top_p: Buffer,
    draft_top_k: Buffer,
    /// Per-row top-logprob counts of the next launch (0 = none), consumed
    /// by it, and the results of the last launch.
    logprob_rows: RefCell<Vec<u8>>,
    logprobs_out: RefCell<Vec<Option<RowLogprobs>>>,
    /// One row of no top-p and no top-k, read with stride 0 by the raw
    /// pass, so kernel 1 writes the untruncated `log_softmax(logits / T)`.
    raw_top_p: Buffer,
    raw_top_k: Buffer,
    /// The token bitmask of the next target launch (constrained rows, one bitmask row per
    /// logits row), consumed by it, and the mask kernel, loaded on first use.
    bitmask: RefCell<Option<(Vec<i32>, Vec<u32>)>>,
    /// The provider of the token bitmask of the target launch running inside
    /// [`Self::with_late_bitmask`] (set only there; taken by that launch).
    late_bitmask: std::cell::Cell<Option<*mut LateBitmask<'static>>>,
    /// The caller's stage of the next real target launch (taken by it).
    stage: RefCell<Option<Box<dyn LaunchStage>>>,
    grammar: std::cell::OnceCell<(Module, Handle)>,
    /// `DS41F_DSPARK_REJECT_SAMPLING=1`: the reject-sampling kernels, the reject plan of the next
    /// real target launch (taken by it), and the accept results of the last launch that ran them.
    reject: Option<RejectKernels>,
    reject_plan: RefCell<Option<RejectPlan>>,
    accept_out: RefCell<Vec<bool>>,
    capacity: usize,
    pinned_io: bool,
    fp32_finiteness: Option<RefCell<Vec<Fp32LogitsBatch>>>,
}

pub(super) struct PrestagedSamplerInputs {
    positions: Buffer,
    seeds: Buffer,
    stream: *mut c_void,
}

impl NativeSampler {
    pub(super) fn load(capacity: usize) -> Result<Self, String> {
        if !(1..=MAX_ROWS).contains(&capacity) || !crate::cudamem::device_mode() {
            return Err("Native sampler requires 1–192 device rows".into());
        }
        let module = Module::load(
            "DS41F_R10_NATIVE_FUSED_SAMPLER_DIR",
            "5bbd918281a60064768be378ef9f08f36d61fe75848677547a07814a8a904a17",
        )?;
        let lse = module.function(c"_fused_sample_kernel")?;
        let sample = module.function(c"_fused_sample_kernel_1")?;
        module.set_dynamic_shared_memory(lse, LSE_SHARED_BYTES)?;
        let reject = if reject_sampling() {
            let module = Module::load(REJECT_ENV, REJECT_SHA)?;
            let lse = module.function(c"_fused_sample_kernel")?;
            let sample = module.function(c"_fused_sample_kernel_1")?;
            module.set_dynamic_shared_memory(lse, LSE_SHARED_BYTES)?;
            module.set_dynamic_shared_memory(sample, REJECT_SHARED_BYTES)?;
            Some(RejectKernels { module, lse, sample })
        } else {
            None
        };
        let temperatures = Buffer::from_bytes(
            &[capacity],
            dtype::F32,
            f32_le(&vec![TEMPERATURE; capacity]),
        );
        let top_ps = Buffer::from_bytes(&[capacity], dtype::F32, f32_le(&vec![TOP_P; capacity]));
        let top_ks = Buffer::from_bytes(&[capacity], dtype::I32, i32_bytes(&vec![TOP_K; capacity]));
        Ok(Self {
            module,
            lse,
            sample,
            temperatures,
            top_ps,
            top_ks,
            rows: RefCell::new(vec![RowParams::GREEDY; capacity]),
            draft_temperature: Buffer::from_bytes(&[1], dtype::F32, f32_le(&[TEMPERATURE])),
            draft_top_p: Buffer::from_bytes(&[1], dtype::F32, f32_le(&[TOP_P])),
            draft_top_k: Buffer::from_bytes(&[1], dtype::I32, i32_bytes(&[TOP_K])),
            logprob_rows: RefCell::new(Vec::new()),
            logprobs_out: RefCell::new(Vec::new()),
            raw_top_p: Buffer::from_bytes(&[1], dtype::F32, f32_le(&[1.0])),
            raw_top_k: Buffer::from_bytes(&[1], dtype::I32, i32_bytes(&[TOP_K])),
            bitmask: RefCell::new(None),
            late_bitmask: std::cell::Cell::new(None),
            stage: RefCell::new(None),
            grammar: std::cell::OnceCell::new(),
            reject,
            reject_plan: RefCell::new(None),
            accept_out: RefCell::new(Vec::new()),
            capacity,
            pinned_io: std::env::var("DS41F_R10_SAMPLER_PINNED_IO").as_deref() == Ok("1"),
            fp32_finiteness: None,
        })
    }

    /// Whether the sampler's per-launch copies take the staged page-locked route
    /// (`DS41F_R10_SAMPLER_PINNED_IO=1`).
    pub(super) fn pinned_io(&self) -> bool {
        self.pinned_io
    }

    /// Set the parameters of the next target rows (row `i` of the next prompt,
    /// sampled or verify launch). Rows past `rows.len()` take row 0's: the
    /// engine pads a launch with copies of row 0 and checks that they sample
    /// row 0's token (`step_verify`). Writes only when something changed, in
    /// place and ordered on the model stream, so an all-greedy workload issues
    /// no device operation at all; never inside a capture.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(super) fn set_rows(&self, rows: &[RowParams]) -> Result<(), String> {
        let Some(&first) = rows.first() else { return Ok(()) };
        if rows.len() > self.capacity {
            return Err("Sampler row parameters exceed the sampler capacity".into());
        }
        let want: Vec<RowParams> =
            rows.iter().copied().chain(std::iter::repeat(first)).take(self.capacity).collect();
        let mut current = self.rows.borrow_mut();
        if *current == want {
            return Ok(());
        }
        if crate::cudamem::capture_active() {
            return Err("Sampler row parameters cannot change inside a capture".into());
        }
        *current = want;
        let temperatures: Vec<f32> = current.iter().map(|r| r.temperature).collect();
        let top_ps: Vec<f32> = current.iter().map(|r| r.top_p).collect();
        let top_ks: Vec<i32> = current.iter().map(|r| r.top_k).collect();
        // Device buffers (`load` requires the device mode): the same copy
        // `Buffer::upload` issues, through a shared reference.
        crate::copystage::upload(self.temperatures.tensor.data, &f32_le(&temperatures))?;
        crate::copystage::upload(self.top_ps.tensor.data, &f32_le(&top_ps))?;
        crate::copystage::upload(self.top_ks.tensor.data, &i32_bytes(&top_ks))
    }

    /// The top-logprob count of each row of the next target launch (0 =
    /// none). One launch consumes it; its results come from [`Self::take_logprobs`].
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(super) fn set_logprob_rows(&self, ks: &[u8]) {
        *self.logprob_rows.borrow_mut() = ks.to_vec();
    }

    /// Constrain the next target launch. `bitmask` holds one row of [`BITMASK_WORDS`] words
    /// per real row the caller hands over (a verify step: k + 1 rows per request); `rows` lists
    /// those to mask (ascending; the others' words are not read). One launch consumes it; a
    /// launch with nothing staged runs no mask kernel at all. When the launch pads its rows to a
    /// bucket width, the padding rows copy row 0 (as `set_rows` does), so they take row 0's mask
    /// when row 0 is masked: the padding check that they reproduce row 0 holds when sampling.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(super) fn set_token_bitmask(&self, rows: &[usize], bitmask: Vec<u32>) -> Result<(), String> {
        if rows.is_empty() {
            *self.bitmask.borrow_mut() = None;
            return Ok(());
        }
        if !bitmask.len().is_multiple_of(BITMASK_WORDS) || rows.windows(2).any(|pair| pair[0] >= pair[1])
            || rows.last().is_some_and(|&last| last >= bitmask.len() / BITMASK_WORDS)
        {
            return Err("Token bitmask rows must ascend within whole bitmask rows".into());
        }
        let rows = rows.iter().map(|&row| i32::try_from(row).map_err(|_| "Token bitmask row overflow"))
            .collect::<Result<Vec<_>, _>>()?;
        *self.bitmask.borrow_mut() = Some((rows, bitmask));
        Ok(())
    }

    /// Run `launch` with `source` as the provider of the token bitmask of the target launch it
    /// makes: that launch calls `source` once, after the model and the head are enqueued and right
    /// before the mask kernel, so the host waits for the masks while the device runs the forward
    /// (the order of vLLM's `execute_model` / `sample_tokens`, SGLang's `build_grammar_vocab_mask`
    /// after the verify launch, and DeepInfer's sampler). What `source` returns replaces any
    /// staged bitmask (`None`: no mask). Returns `launch`'s result and whether `source` was called.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(super) fn with_late_bitmask<R>(&self, source: &mut LateBitmask<'_>, launch: impl FnOnce() -> R) -> (R, bool) {
        struct Clear<'s>(&'s std::cell::Cell<Option<*mut LateBitmask<'static>>>);
        impl Drop for Clear<'_> {
            fn drop(&mut self) {
                self.0.set(None);
            }
        }
        let ptr: *mut LateBitmask<'_> = source;
        // SAFETY: only the lifetime is erased. The pointer is cleared when this function returns
        // or unwinds (`Clear`), and only `take_late_bitmask`, on this thread (the sampler is not
        // `Sync`) while `launch` runs, calls it: it never outlives the borrow of `source`.
        let ptr = unsafe { std::mem::transmute::<*mut LateBitmask<'_>, *mut LateBitmask<'static>>(ptr) };
        self.late_bitmask.set(Some(ptr));
        let clear = Clear(&self.late_bitmask);
        let result = launch();
        let called = self.late_bitmask.get().is_none();
        drop(clear);
        (result, called)
    }

    /// Stage the bitmask of the late provider set by [`Self::with_late_bitmask`], if any (once).
    fn take_late_bitmask(&self) -> Result<(), String> {
        let Some(ptr) = self.late_bitmask.take() else { return Ok(()) };
        // SAFETY: set by `with_late_bitmask` for the duration of its `launch`, which is running.
        let staged = unsafe { (*ptr)() }?;
        match staged {
            None => self.set_token_bitmask(&[], Vec::new()),
            Some((rows, bitmask)) => self.set_token_bitmask(&rows, bitmask),
        }
    }

    /// Mask the staged rows of `logits` (`n` rows of `VOCAB` FP32) in place: disallowed
    /// tokens become -inf before the LSE and sampling kernels read them.
    fn apply_token_bitmask(&self, logits: *mut c_void, n: usize) -> Result<(), String> {
        let Some((mut rows, mut bitmask)) = self.bitmask.borrow_mut().take() else { return Ok(()) };
        let real = bitmask.len() / BITMASK_WORDS;
        if real > n {
            return Err("The staged token bitmask has more rows than this launch".into());
        }
        if rows.first() == Some(&0) {
            let first = bitmask[..BITMASK_WORDS].to_vec();
            for row in real..n {
                bitmask.extend_from_slice(&first);
                rows.push(row as i32);
            }
        } else {
            bitmask.resize(n * BITMASK_WORDS, u32::MAX);
        }
        let bitmask_rows = n;
        if crate::cudamem::capture_active() {
            return Err("A token bitmask cannot be applied inside a capture".into());
        }
        let (module, kernel) = match self.grammar.get() {
            Some(loaded) => loaded,
            None => {
                let module = Module::load(GRAMMAR_ENV, GRAMMAR_SHA)?;
                let kernel = module.function(c"_apply_token_bitmask_by_step_inplace_kernel")?;
                module.set_dynamic_shared_memory(kernel, GRAMMAR_SHARED_BYTES)?;
                let _ = self.grammar.set((module, kernel));
                self.grammar.get().expect("just set")
            }
        };
        let words: Vec<u8> = bitmask.iter().flat_map(|word| word.to_le_bytes()).collect();
        let bitmask_buffer = Buffer::from_bytes(&[bitmask_rows, BITMASK_WORDS], dtype::I32, words);
        let indices = Buffer::from_bytes(&[rows.len()], dtype::I32, i32_bytes(&rows));
        let mut bitmask_ptr = bitmask_buffer.tensor.data;
        let mut indices_ptr = indices.tensor.data;
        let mut logits_ptr = logits;
        let mut bitmask_count = bitmask_rows as i32;
        let mut bitmask_stride = BITMASK_WORDS as i32;
        let mut logits_rows = n as i32;
        let mut logits_stride = VOCAB as i32;
        let mut num_rows = rows.len() as i32;
        module.launch_grid(
            *kernel, [GRAMMAR_BLOCKS, rows.len() as u32, 1], GRAMMAR_THREADS, GRAMMAR_SHARED_BYTES,
            &mut args![bitmask_ptr, indices_ptr, logits_ptr, bitmask_count, bitmask_stride,
                       logits_rows, logits_stride, num_rows],
            "native token bitmask",
        )
    }

    /// Verify the drafts of the next real target launch by rejection sampling where `plan` says
    /// (one launch consumes it; `None` drops a plan a failed launch left behind). The launch
    /// then runs the reject-sampling kernels over every row, and before them the base kernels
    /// when the plan asks for a base pass; each row takes its token as [`RejectPlan::merge`]
    /// says, and [`Self::take_accept_results`] returns the accept results.
    pub(super) fn set_reject_plan(&self, plan: Option<RejectPlan>) -> Result<(), String> {
        if plan.is_some() && self.reject.is_none() {
            return Err("A reject plan needs DS41F_DSPARK_REJECT_SAMPLING=1".into());
        }
        *self.reject_plan.borrow_mut() = plan;
        Ok(())
    }

    /// The accept results of the last launch that consumed a reject plan, one per launch row
    /// (padding rows included); empty when that launch had no plan.
    pub(super) fn take_accept_results(&self) -> Vec<bool> {
        std::mem::take(&mut *self.accept_out.borrow_mut())
    }

    /// The reject-sampling kernels over the launch's `n` rows (the plan padded to them): the
    /// instance's LSE into `lse`, then its sampling kernel against the draft logprobs pool, into
    /// `logprobs` and its own tokens and accept results. Outside any capture; the caller's
    /// `lse` and `logprobs` are free to overwrite (the base pass, if any, has consumed them).
    #[allow(clippy::too_many_arguments)]
    fn reject_pass(
        &self,
        plan: &RejectPlan,
        logits: &Buffer,
        n: usize,
        position_buffer: &Buffer,
        seed_buffer: &Buffer,
        lse: &Buffer,
        logprobs: &Buffer,
    ) -> Result<RejectOutputs, String> {
        let kernels = self.reject.as_ref().ok_or("The reject-sampling kernels are not loaded")?;
        if crate::cudamem::capture_active() {
            return Err("Rejection sampling runs outside graph capture".into());
        }
        if plan.rows() != n || plan.draft_ids.len() != plan.pool.rows() || plan.pool.address == 0 {
            return Err("The reject plan does not match its launch or its draft pool".into());
        }
        let is_verify = Buffer::from_bytes(&[n], dtype::U8, plan.is_verify.clone());
        let read_rows = Buffer::from_bytes(&[n], dtype::I32, i32_bytes(&plan.read_rows));
        let draft_ids = Buffer::from_bytes(&[plan.draft_ids.len()], dtype::I32, i32_bytes(&plan.draft_ids));
        let tokens = Buffer::overwritten(&[n], dtype::I32);
        let accept = Buffer::zeros(&[n], dtype::U8);
        let accept_probs = Buffer::overwritten(&[n], dtype::F32);
        let draft_logprobs = Buffer::overwritten(&[n], dtype::F32);
        let (mut logits_ptr, mut lse_ptr, mut temperatures) = (logits.tensor.data, lse.tensor.data, self.temperatures.tensor.data);
        let (mut logits_stride, mut temperature_stride, mut count) = (VOCAB as i32, 1_i32, n as i32);
        let grid = [n as u32, 1, 1];
        kernels.module.launch_grid(
            kernels.lse, grid, THREADS, LSE_SHARED_BYTES,
            &mut args![logits_ptr, lse_ptr, temperatures, logits_stride, temperature_stride, count],
            "native fused sampler LSE (reject sampling)",
        )?;
        let mut accept_probs_ptr = accept_probs.tensor.data;
        let mut accept_ptr = accept.tensor.data;
        let mut token_ptr = tokens.tensor.data;
        let mut draft_logprobs_ptr = draft_logprobs.tensor.data;
        let mut is_verify_ptr = is_verify.tensor.data;
        let mut draft_ids_ptr = draft_ids.tensor.data;
        let mut pool_ptr = plan.pool.address as *mut c_void;
        let mut logprobs_ptr = logprobs.tensor.data;
        let mut read_rows_ptr = read_rows.tensor.data;
        let (mut position_ptr, mut seed_ptr) = (position_buffer.tensor.data, seed_buffer.tensor.data);
        let (mut top_k_ptr, mut top_p_ptr) = (self.top_ks.tensor.data, self.top_ps.tensor.data);
        let mut top_k_stride = 1_i32;
        let mut pool_stride = VOCAB as i32;
        let mut logprobs_stride = VOCAB as i32;
        let mut top_p_stride = 1_i32;
        let mut pool_rows = i32::try_from(plan.pool.rows()).map_err(|_| "Draft pool rows overflow")?;
        let mut seed_offset = 0_i32;
        kernels.module.launch_grid(
            kernels.sample, grid, THREADS, REJECT_SHARED_BYTES,
            &mut args![
                accept_probs_ptr, accept_ptr, token_ptr, draft_logprobs_ptr, is_verify_ptr, draft_ids_ptr,
                pool_ptr, logits_ptr, logprobs_ptr, lse_ptr, read_rows_ptr, position_ptr, seed_ptr,
                temperatures, top_k_ptr, top_p_ptr, top_k_stride, pool_stride, logits_stride,
                logprobs_stride, top_p_stride, pool_rows, seed_offset, temperature_stride, count,
            ],
            "native fused sampler reject sampling",
        )?;
        Ok(RejectOutputs { tokens, accept, _held: [is_verify, read_rows, draft_ids, accept_probs, draft_logprobs] })
    }

    /// Run `stage` around the next real target launch (placeholder launches leave it
    /// for the next real one); `None` drops a stage a failed launch left behind.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(super) fn set_launch_stage(&self, stage: Option<Box<dyn LaunchStage>>) {
        *self.stage.borrow_mut() = stage;
    }

    /// The logprobs of the last target launch, one entry per row (`None`
    /// for rows that asked for none).
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(super) fn take_logprobs(&self) -> Vec<Option<RowLogprobs>> {
        std::mem::take(&mut *self.logprobs_out.borrow_mut())
    }

    /// The raw pass over the same logits, after the sampled tokens are
    /// back: the two pinned kernels again with each row's temperature (1 for a
    /// greedy row, whose sampling constant is 1e-5) and no top-p / top-k
    /// (stride 0) into their own buffers (the RNG draws are discarded),
    /// then DeepInfer's top-k over the rows and the sampled token's
    /// logprob. Outside any capture; the logits are the caller's, unchanged
    /// by sampling (`const float*` in both kernels).
    #[allow(clippy::too_many_arguments)]
    fn raw_logprobs(
        &self,
        logits: &Buffer,
        n: usize,
        position_buffer: &Buffer,
        seed_buffer: &Buffer,
        sampled: &[usize],
        plan: &[(usize, u8)],
    ) -> Result<Vec<Option<RowLogprobs>>, String> {
        if crate::cudamem::capture_active() {
            return Err("Raw logprobs run outside graph capture".into());
        }
        let raw = Buffer::overwritten(&[n, VOCAB], dtype::F32);
        let lse = Buffer::overwritten(&[n, 2], dtype::F32);
        let tokens = Buffer::overwritten(&[n], dtype::I32);
        let (mut logits_ptr, mut lse_ptr) = (logits.tensor.data, lse.tensor.data);
        // Per-row temperatures of this launch: the rows `set_rows` last wrote
        // (all greedy where nothing set them), greedy read as temperature 1.
        let row_temperatures: Vec<f32> = self.rows.borrow()[..n]
            .iter()
            .map(|r| if r.is_greedy() { 1.0 } else { r.temperature })
            .collect();
        let raw_temperatures = Buffer::from_bytes(&[n], dtype::F32, f32_le(&row_temperatures));
        let mut temperatures = raw_temperatures.tensor.data;
        let (mut logits_stride, mut temperature_stride, mut count) = (VOCAB as i32, 1_i32, n as i32);
        let grid = [n as u32, 1, 1];
        self.module.launch_grid(
            self.lse, grid, THREADS, LSE_SHARED_BYTES,
            &mut args![logits_ptr, lse_ptr, temperatures, logits_stride, temperature_stride, count],
            "native fused sampler LSE (raw logprobs)",
        )?;
        let (mut token_ptr, mut logprobs_ptr) = (tokens.tensor.data, raw.tensor.data);
        let (mut position_ptr, mut seed_ptr) = (position_buffer.tensor.data, seed_buffer.tensor.data);
        let (mut top_k_ptr, mut top_p_ptr) = (self.raw_top_k.tensor.data, self.raw_top_p.tensor.data);
        let (mut top_k_stride, mut top_p_stride, mut logprobs_stride, mut seed_offset) = (0_i32, 0_i32, VOCAB as i32, 0_i32);
        self.module.launch_grid(
            self.sample, grid, THREADS, SAMPLER_SHARED_BYTES,
            &mut args![
                token_ptr, logits_ptr, logprobs_ptr, lse_ptr, position_ptr, seed_ptr, temperatures,
                top_k_ptr, top_p_ptr, top_k_stride, logits_stride, logprobs_stride, top_p_stride,
                seed_offset, temperature_stride, count,
            ],
            "native fused sampler raw logprobs",
        )?;
        // DeepInfer's top logprobs (`_prepare_top_info`): one DeepSelect FP32 value-sorted top-k
        // over every row of the launch at the largest requested k, each row then cut to its own
        // k. Output rows are padded to 32 bytes, DeepSelect's output stride requirement.
        let Some(k_max) = plan.iter().map(|&(_, k)| k).max() else {
            return Ok(vec![None; n]);
        };
        let width = usize::from(k_max).next_multiple_of(8);
        let values = Buffer::overwritten(&[n, width], dtype::F32);
        let indices = Buffer::overwritten(&[n, width], dtype::I32);
        let stream = ds41f_shim::stream::current();
        // SAFETY: the three descriptors point at device buffers that live until the downloads
        // below, which wait for the stream; the entry validates them and retains no pointer.
        let status = unsafe {
            d41f_logprob_topk(&raw.tensor, &values.tensor, &indices.tensor, i32::from(k_max), stream)
        };
        if status != 0 {
            return Err(format!("Raw logprob top-k failed with status {status}: {}", super::layer0::last_error()));
        }
        let values = values.download()?;
        let indices = indices.download()?;
        let mut out = vec![None; n];
        for &(row, k) in plan {
            let token = sampled[row];
            let chosen = raw.download_at((row * VOCAB + token) * size_of::<f32>(), size_of::<f32>())?;
            let span = row * width * size_of::<f32>()..(row * width + usize::from(k)) * size_of::<f32>();
            let top = indices[span.clone()].as_chunks::<4>().0.iter()
                .zip(values[span].as_chunks::<4>().0)
                .map(|(id, lp)| (u32::try_from(i32::from_le_bytes(*id)).unwrap_or(u32::MAX), f32::from_le_bytes(*lp)))
                .collect();
            out[row] = Some(RowLogprobs { token: f32::from_le_bytes(chosen[..4].try_into().expect("four bytes")), top });
        }
        Ok(out)
    }

    pub(super) fn with_fp32_finiteness_audit(mut self) -> Self {
        self.fp32_finiteness = Some(RefCell::new(Vec::new()));
        self
    }

    pub(super) fn take_fp32_finiteness_batches(&self) -> Option<Vec<Fp32LogitsBatch>> {
        self.fp32_finiteness.as_ref().map(|audit| audit.take())
    }

    /// Prompt callers gather the final hidden row of each request before the head.
    pub(super) fn sample_prompt_rows(
        &self,
        geo: &super::Geo,
        weights: &mut super::Weights,
        hidden: &Buffer,
        rows: &[SamplingRow],
    ) -> Result<Vec<usize>, String> {
        if hidden.shape != [rows.len(), geo.hidden]
            || hidden.dtype != dtype::BF16
            || !hidden.is_device()
            || !hidden.is_contiguous()
        {
            return Err("Native prompt sampler requires packed final BF16 hidden rows".into());
        }
        let logits = super::layer0::lm_head_device(geo, rows.len(), weights, hidden)?;
        self.sample(&logits, rows)
    }

    pub(super) fn sample(
        &self,
        logits: &Buffer,
        rows: &[SamplingRow],
    ) -> Result<Vec<usize>, String> {
        self.sample_profiled(logits, rows, None, None)
    }

    pub(super) fn prestage(
        &self,
        rows: &[SamplingRow],
        inputs: &mut Option<PrestagedSamplerInputs>,
    ) -> Result<(), String> {
        let stream = crate::cudamem::copy_stream();
        if rows.len() != 1
            || stream.is_null()
            || stream != ds41f_shim::stream::current()
            || crate::cudamem::capture_active()
            || crate::copystage::restage_active()
        {
            return Err("Sampler prestaging requires one live row on the installed model stream outside capture".into());
        }
        let (positions, seeds) = rng_arguments(rows)?;
        let inputs = inputs.get_or_insert_with(|| PrestagedSamplerInputs {
            positions: Buffer::overwritten(&[1], dtype::I32),
            // The original sampler expects an aligned uint64_t seed.
            seeds: Buffer::overwritten(&[1, size_of::<u64>()], dtype::U8),
            stream,
        });
        if inputs.stream != stream {
            return Err("Sampler prestage buffers belong to a different model stream".into());
        }
        let _copies = self.pinned_io.then(crate::copystage::StepRegion::begin);
        inputs.positions.upload(&positions)?;
        inputs.seeds.upload(&seeds)
    }

    pub(super) fn sample_profiled(
        &self,
        logits: &Buffer,
        rows: &[SamplingRow],
        prestaged: Option<&PrestagedSamplerInputs>,
        profile: Option<&mut ReplayDurations>,
    ) -> Result<Vec<usize>, String> {
        self.sample_output(logits, rows, prestaged, true, profile)
    }

    pub(super) fn sample_placeholder_profiled(
        &self,
        logits: &Buffer,
        profile: Option<&mut ReplayDurations>,
    ) -> Result<(), String> {
        // The reference gives its placeholder a default RNG seed. Its sampled
        // ID is discarded, so use a deterministic seed for this private row.
        let row = SamplingRow {
            seed: 0,
            context_len: 1,
        };
        self.sample_output(logits, &[row], None, false, profile)
            .map(|_| ())
    }

    /// DeepInfer's `fused_sample(..., tag="mtp")` of one draft step
    /// (`DFlash.sample_drafts`): the same two pinned kernels over `n` rows of a row-strided
    /// FP32 logits view (`logits[step::5]`, pitch 5 x vocab), with device RNG positions and
    /// seeds, a seed offset (`_MTP_SEED_OFFSET`), and the caller's device token output. No
    /// host barrier: the next draft step's Markov gather reads the tokens on the stream.
    /// `params`: per-row parameters (stride 1), else the greedy row (stride 0). The logprobs
    /// go to rows `logprobs_row..logprobs_row + n` of `logprobs`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_rows_strided(
        &self,
        logits: *mut c_void,
        logits_stride: usize,
        n: usize,
        positions: &Buffer,
        seeds: &Buffer,
        seed_offset: i32,
        tokens: *mut c_void,
        lse: &Buffer,
        logprobs: &Buffer,
        logprobs_row: usize,
        params: Option<DraftRowParams>,
    ) -> Result<(), String> {
        if !(1..=self.capacity).contains(&n)
            || logits.is_null() || tokens.is_null()
            || logits_stride < VOCAB || logits_stride % 8 != 0
            || positions.dtype != dtype::I32 || positions.bytes_len() < n * 4 || !positions.is_device()
            || seeds.bytes_len() < n * size_of::<u64>() || !seeds.is_device() || seeds.address() % 8 != 0
            || lse.bytes_len() < n * 2 * 4 || !lse.is_device()
            || logprobs.bytes_len() < (logprobs_row + n) * VOCAB * 4 || !logprobs.is_device()
            || params.is_some_and(|p| p.temperatures.is_null() || p.top_ps.is_null() || p.top_ks.is_null())
        {
            return Err("Strided native sampler requires device logits, RNG inputs and outputs for every row".into());
        }
        let (mut position_ptr, mut seed_ptr) = (positions.tensor.data, seeds.tensor.data);
        let mut logits_ptr = logits;
        let mut lse_ptr = lse.tensor.data;
        let mut temperatures = params.map_or(self.draft_temperature.tensor.data, |p| p.temperatures);
        let mut logits_stride = i32::try_from(logits_stride).map_err(|_| "Sampler logits stride overflow")?;
        let row_stride = i32::from(params.is_some());
        let mut temperature_stride = row_stride;
        let mut count = n as i32;
        let grid = [n as u32, 1, 1];
        self.module.launch_grid(
            self.lse, grid, THREADS, LSE_SHARED_BYTES,
            &mut args![logits_ptr, lse_ptr, temperatures, logits_stride, temperature_stride, count],
            "native fused sampler LSE (draft)",
        )?;
        let mut token_ptr = tokens;
        let mut logprobs_ptr = logprobs.tensor.data.cast::<u8>().wrapping_add(logprobs_row * VOCAB * 4).cast::<c_void>();
        let mut top_k_ptr = params.map_or(self.draft_top_k.tensor.data, |p| p.top_ks);
        let mut top_p_ptr = params.map_or(self.draft_top_p.tensor.data, |p| p.top_ps);
        let mut top_k_stride = row_stride;
        let mut top_p_stride = row_stride;
        let mut logprobs_stride = VOCAB as i32;
        let mut seed_offset = seed_offset;
        self.module.launch_grid(
            self.sample, grid, THREADS, SAMPLER_SHARED_BYTES,
            &mut args![
                token_ptr, logits_ptr, logprobs_ptr, lse_ptr, position_ptr, seed_ptr, temperatures,
                top_k_ptr, top_p_ptr, top_k_stride, logits_stride, logprobs_stride, top_p_stride,
                seed_offset, temperature_stride, count,
            ],
            "native fused sampler token selection (draft)",
        )
    }

    fn sample_output(
        &self,
        logits: &Buffer,
        rows: &[SamplingRow],
        prestaged: Option<&PrestagedSamplerInputs>,
        keep_ids: bool,
        mut profile: Option<&mut ReplayDurations>,
    ) -> Result<Vec<usize>, String> {
        let started = start_if(profile.is_some());
        let n = rows.len();
        if !(1..=self.capacity).contains(&n)
            || logits.shape != [n, VOCAB]
            || logits.dtype != dtype::F32
            || !logits.is_device()
            || !logits.is_contiguous()
        {
            return Err("Native sampler requires packed device FP32 vocabulary logits".into());
        }
        let diag = diag_sampling().filter(|_| keep_ids && prestaged.is_none());
        let diag_rows: Vec<SamplingRow>;
        let rows = if let Some((params, seed_add)) = diag {
            self.set_rows(&vec![params; n])?;
            diag_rows = rows.iter().map(|row| SamplingRow { seed: row.seed.wrapping_add(seed_add), ..*row }).collect();
            &diag_rows[..]
        } else {
            rows
        };
        // Only the sampler's RNG uploads and token read-back use this opt-in
        // region. Both original kernels and the output barrier stay on the
        // installed model stream.
        let _copies = self.pinned_io.then(crate::copystage::StepRegion::begin);
        let (positions, seeds);
        let (position_buffer, seed_buffer) = if let Some(inputs) = prestaged {
            if n != 1 || inputs.stream != crate::cudamem::copy_stream() {
                return Err("Sampler prestage inputs do not match the live replay".into());
            }
            (&inputs.positions, &inputs.seeds)
        } else {
            let (position_bytes, seed_bytes) = rng_arguments(rows)?;
            positions = Buffer::from_bytes(&[n], dtype::I32, position_bytes);
            // The CUDA signature consumes uint64_t. Buffer's byte allocation
            // is naturally aligned and preserves all 64 seed bits.
            seeds = Buffer::from_bytes(&[n, size_of::<u64>()], dtype::U8, seed_bytes);
            (&positions, &seeds)
        };
        let (mut position_ptr, mut seed_ptr) = (position_buffer.tensor.data, seed_buffer.tensor.data);
        let logprobs = crate::decbuf::buffer(
            "batch.sampler.logprobs",
            &[n, VOCAB],
            dtype::F32,
            crate::decbuf::Fate::Overwritten,
        );
        let lse = crate::decbuf::buffer(
            "batch.sampler.lse",
            &[n, 2],
            dtype::F32,
            crate::decbuf::Fate::Overwritten,
        );
        let tokens = crate::decbuf::buffer(
            "batch.sampler.tokens",
            &[n],
            dtype::I32,
            crate::decbuf::Fate::Overwritten,
        );
        let mut logits_ptr = logits.tensor.data;
        let mut lse_ptr = lse.tensor.data;
        let mut temperatures = self.temperatures.tensor.data;
        let mut logits_stride = VOCAB as i32;
        let mut temperature_stride = 1_i32;
        let mut count = n as i32;
        let grid = [n as u32, 1, 1];
        if let Some(profile) = profile.as_deref_mut() {
            profile.sampler_inputs = since(started);
        }
        // A staged token bitmask masks its rows first (nothing is launched without one); a
        // placeholder launch (no client rows) leaves it for the next real one.
        // The caller's stage of a real launch (a placeholder leaves it for the next one).
        let mut stage = if keep_ids { self.stage.borrow_mut().take() } else { None };
        if stage.is_some() && crate::cudamem::capture_active() {
            // A captured stage would replay with this step's parameters on every later step.
            return Err("A logit-processing launch stage cannot run inside a capture".into());
        }
        let stage_stream = ds41f_shim::stream::current();
        if keep_ids {
            // A late bitmask is asked for only now, with the model and the head enqueued.
            self.take_late_bitmask()?;
            if let Some(stage) = stage.as_mut() {
                stage.before_mask(logits.tensor.data, n, stage_stream)?;
            }
            if let Some(word) = diag_mask().filter(|_| self.bitmask.borrow().is_none()) {
                let rows: Vec<usize> = (0..n).collect();
                self.set_token_bitmask(&rows, vec![word; n * BITMASK_WORDS])?;
            }
            self.apply_token_bitmask(logits.tensor.data, n)?;
            if let Some(stage) = stage.as_mut() {
                stage.after_mask(logits.tensor.data, n, stage_stream)?;
            }
        }
        if diag_sampler_temps() && keep_ids {
            static LAUNCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let launch = LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if launch < 6 || launch % 500 == 0 {
                let take = n.min(4);
                crate::cudamem::stream_synchronize(crate::cudamem::copy_stream())?;
                let temps = self.temperatures.download_at(0, take * 4)?;
                let top_ks = self.top_ks.download_at(0, take * 4)?;
                let temps: Vec<f32> = temps.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                let top_ks: Vec<i32> = top_ks.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
                eprintln!("DS41F-DIAG-SAMPLER launch={launch} rows={n} device_temperature={temps:?} device_top_k={top_ks:?} \
                           host_rows={:?}", &self.rows.borrow()[..take]);
            }
        }
        // DSpark rejection sampling: a real launch takes the staged reject plan (a placeholder
        // leaves it for the next real one). Without one, or with a plan that asks for a base
        // pass, the base kernels run exactly as without the switch.
        if keep_ids {
            self.accept_out.borrow_mut().clear();
        }
        let reject = match keep_ids.then(|| self.reject_plan.borrow_mut().take()).flatten() {
            Some(plan) => Some(plan.padded(n)?),
            None => None,
        };
        let base_pass = reject.as_ref().is_none_or(|plan| plan.base_pass);
        let lse_started = start_if(profile.is_some());
        if base_pass {
            self.module.launch_grid(
                self.lse,
                grid,
                THREADS,
                LSE_SHARED_BYTES,
                &mut args![
                    logits_ptr,
                    lse_ptr,
                    temperatures,
                    logits_stride,
                    temperature_stride,
                    count,
                ],
                "native fused sampler LSE",
            )?;
        }
        if let Some(profile) = profile.as_deref_mut() {
            profile.sampler_lse_enqueue = since(lse_started);
        }

        let mut token_ptr = tokens.tensor.data;
        let mut logprobs_ptr = logprobs.tensor.data;
        let mut top_k_ptr = self.top_ks.tensor.data;
        let mut top_p_ptr = self.top_ps.tensor.data;
        let mut top_k_stride = 1_i32;
        let mut top_p_stride = 1_i32;
        let mut logprobs_stride = VOCAB as i32;
        let mut seed_offset = 0_i32;
        let selection_started = start_if(profile.is_some());
        if base_pass {
            self.module.launch_grid(
                self.sample,
                grid,
                THREADS,
                SAMPLER_SHARED_BYTES,
                &mut args![
                    token_ptr,
                    logits_ptr,
                    logprobs_ptr,
                    lse_ptr,
                    position_ptr,
                    seed_ptr,
                    temperatures,
                    top_k_ptr,
                    top_p_ptr,
                    top_k_stride,
                    logits_stride,
                    logprobs_stride,
                    top_p_stride,
                    seed_offset,
                    temperature_stride,
                    count,
                ],
                "native fused sampler token selection",
            )?;
        }
        let rejected = match &reject {
            Some(plan) => Some(self.reject_pass(plan, logits, n, position_buffer, seed_buffer, &lse, &logprobs)?),
            None => None,
        };
        // The tokens the host reads first: the base pass's, else the reject pass's. Min-p rows
        // (never verified by rejection) are re-sampled there.
        let first = match (&rejected, base_pass) {
            (Some(out), false) => &out.tokens,
            _ => &tokens,
        };
        if let Some(stage) = stage.as_mut() {
            stage.after_sample(logits.tensor.data, n, first.tensor.data, stage_stream)?;
        }

        if let Some(profile) = profile.as_deref_mut() {
            profile.sampler_select_enqueue = since(selection_started);
            profile.sampler_enqueue = since(started);
        }
        let waiting = start_if(profile.is_some());
        if !keep_ids {
            // The placeholder runs the same two kernels and publishes no IDs.
            // Wait for both before releasing their inputs or advancing EP.
            crate::cudamem::stream_synchronize(crate::cudamem::copy_stream())?;
            if let Some(profile) = profile {
                profile.output_wait = since(waiting);
            }
            return Ok(Vec::new());
        }
        crate::decode40::generation_sequence_probe::closed_loop_batch_probe::g1024_sample_observer::enqueue_prior_trajectory(
            [logits, position_buffer, seed_buffer, &self.temperatures, &self.top_ps, &self.top_ks],
        );
        let bytes = first.download()?;
        if let Some(profile) = profile {
            profile.output_wait = since(waiting);
        }
        let parse = |bytes: Vec<u8>| bytes.as_chunks::<4>().0.iter()
            .map(|&bytes| {
                let token = i32::from_le_bytes(bytes);
                usize::try_from(token)
                    .ok()
                    .filter(|&token| token < VOCAB)
                    .ok_or_else(|| format!("Native sampler returned invalid token {token}"))
            })
            .collect::<Result<Vec<_>, _>>();
        let mut sampled = parse(bytes)?;
        if let (Some(plan), Some(out)) = (&reject, &rejected) {
            sampled = if base_pass {
                plan.merge(Some(&sampled), &parse(out.tokens.download()?)?)?
            } else {
                plan.merge(None, &sampled)?
            };
            *self.accept_out.borrow_mut() = out.accept.download()?.iter().map(|&bit| bit != 0).collect();
        }
        crate::decode40::generation_sequence_probe::closed_loop_batch_probe::g1024_sample_observer::complete_prior_trajectory(&sampled);
        // Nothing at all unless a row of this launch asked for logprobs.
        let ks = std::mem::take(&mut *self.logprob_rows.borrow_mut());
        *self.logprobs_out.borrow_mut() = match logprob_plan(&ks, n) {
            Some(plan) => self.raw_logprobs(logits, n, position_buffer, seed_buffer, &sampled, &plan)?,
            None => Vec::new(),
        };
        crate::decode40::generation_sequence_probe::closed_loop_batch_probe::g1024_sample_observer::record_after_id_barrier(
            logits, position_buffer, seed_buffer, &self.temperatures, &self.top_ps, &self.top_ks, &sampled,
        );
        if let Some(audit) = &self.fp32_finiteness {
            let context_len = rows[0].context_len;
            if rows.iter().any(|row| row.context_len != context_len) || crate::cudamem::capture_active() {
                return Err("FP32 finiteness audit needs one prediction position outside graph capture".into());
            }
            // Read the same logits owner after the sampler's token barrier.
            // This diagnostic does not participate in the captured forward.
            let before = crate::cudamem::transfer_stats().d2h_bytes;
            let bytes = logits.download()?;
            let after = crate::cudamem::transfer_stats().d2h_bytes;
            if after.checked_sub(before) != Some(bytes.len() as u64) {
                return Err("FP32 finiteness audit D2H accounting differs from the observed logits".into());
            }
            audit.borrow_mut().push(inspect_fp32_logits(&bytes, n, context_len)?);
        }
        Ok(sampled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finiteness_audit_checks_the_entire_fp32_vocabulary_and_every_row() {
        let mut bytes = vec![0u8; 2 * VOCAB * size_of::<f32>()];
        assert_eq!(inspect_fp32_logits(&bytes, 2, 512).unwrap().nonfinite, 0);
        for (index, value) in [
            (0, f32::NAN),
            (VOCAB - 1, f32::INFINITY),
            (VOCAB, -0.0),
            (2 * VOCAB - 1, f32::NEG_INFINITY),
        ] {
            bytes[4 * index..4 * (index + 1)].copy_from_slice(&value.to_le_bytes());
        }
        let observed = inspect_fp32_logits(&bytes, 2, 512).unwrap();
        assert_eq!((observed.context_len, observed.rows, observed.bytes, observed.nonfinite),
                   (512, 2, bytes.len(), 3));
        assert!(inspect_fp32_logits(&bytes[..bytes.len() - 4], 2, 512).is_err());
    }

    #[test]
    fn fixed_request_rng_uses_absolute_consumed_positions_and_all_seed_bits() {
        let first = SamplingRow {
            seed: 0xaabb_ccdd_eeff_0123,
            context_len: 16,
        };
        let second = SamplingRow {
            context_len: 17,
            ..first
        };
        let (positions, seeds) = rng_arguments(&[first, second]).unwrap();
        assert_eq!(
            positions,
            [16_i32.to_le_bytes(), 17_i32.to_le_bytes()].concat()
        );
        assert_eq!(
            seeds,
            [first.seed.to_le_bytes(), first.seed.to_le_bytes()].concat()
        );
        assert!(
            rng_arguments(&[SamplingRow {
                seed: 0,
                context_len: 0
            }])
            .is_err()
        );
        assert!(
            rng_arguments(&[SamplingRow {
                seed: 0,
                context_len: usize::MAX
            }])
            .is_err()
        );
    }
}

#[cfg(test)]
mod logprob_tests {
    use super::*;

    /// The default (no row asks for logprobs) plans no raw pass, so the sampler
    /// issues exactly its two kernels and the token read-back (no capture or
    /// launch sequence changes).
    #[test]
    fn no_logprob_row_plans_no_raw_pass() {
        assert_eq!(logprob_plan(&[], 8), None);
        assert_eq!(logprob_plan(&[0; 192], 192), None);
        // Counts past the launch's rows are ignored; k is capped at 20.
        assert_eq!(logprob_plan(&[0, 0, 5, 0, 99], 4), Some(vec![(2, 5)]));
        assert_eq!(logprob_plan(&[0, 0, 0, 0, 99], 5), Some(vec![(4, MAX_TOP_LOGPROBS)]));
    }
}
