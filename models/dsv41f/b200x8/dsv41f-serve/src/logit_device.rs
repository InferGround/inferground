//! The device side of the logit processors (`serve_rank::LogitDevice`) on
//! the shared sampling kernels (`inferground-sampling-cuda`): SGLang 0.5.22's penalties and
//! logit bias, and FlashInfer's min-p sampling for the rows that ask for it. The plan of each
//! launch comes from serve_rank; this module only uploads it and enqueues the kernels on the
//! sampler's stream, around the DeepInfer target launch (`decode_native_sampler::LaunchStage`).
use std::cell::RefCell;
use std::ffi::c_void;
use std::rc::Rc;

use inferground_sampling_cuda as ds;
use ds41f_cli::serve_rank::{LaunchPlan, LaunchStage, LogitDevice};

/// Vocabulary of the DSV4.1-Flash head.
const VOCAB: u32 = 129_280;
/// FlashInfer softmax workspace (the size GLM53's sampler uses).
const SOFTMAX_WORKSPACE: usize = 32 << 20;

extern "C" {
    fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
    fn cudaFree(ptr: *mut c_void) -> i32;
    fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32, stream: *mut c_void) -> i32;
    fn cudaMemsetAsync(ptr: *mut c_void, value: i32, bytes: usize, stream: *mut c_void) -> i32;
}
const HOST_TO_DEVICE: i32 = 1;

fn cuda(status: i32, what: &str) -> Result<(), String> {
    if status == 0 { Ok(()) } else { Err(format!("{what}: CUDA error {status}")) }
}

fn sampling(result: ds::Result<()>, what: &str) -> Result<(), String> {
    result.map_err(|e| format!("{what}: {e:?}"))
}

/// One device allocation.
struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
}

impl DeviceBuf {
    fn new(bytes: usize) -> Result<Self, String> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: cudaMalloc writes one device pointer into `ptr`.
        cuda(unsafe { cudaMalloc(&mut ptr, bytes.max(16)) }, "logit processors: device allocation")?;
        Ok(Self { ptr, bytes: bytes.max(16) })
    }

    fn at<T>(&self, offset: usize) -> *mut T {
        (self.ptr as usize + offset) as *mut T
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // SAFETY: allocated by cudaMalloc and freed once.
        unsafe { cudaFree(self.ptr) };
    }
}

/// Host values packed into one upload, each section 16-byte aligned.
#[derive(Default)]
struct Packed {
    bytes: Vec<u8>,
}

impl Packed {
    fn section<const N: usize>(&mut self, values: impl Iterator<Item = [u8; N]>) -> usize {
        self.bytes.resize(self.bytes.len().next_multiple_of(16), 0);
        let at = self.bytes.len();
        for value in values {
            self.bytes.extend_from_slice(&value);
        }
        at
    }
}

/// The rank's device state, all of it reserved when the rank opens (before the model loads,
/// so the KV arena sizes itself from what is left): penalty slots, the upload area, and the
/// min-p buffers for `min_p_rows` rows.
struct State {
    slots: u32,
    penalties: DeviceBuf,
    /// Grows only when one launch's plan exceeds it (an unusually long logit_bias).
    upload: DeviceBuf,
    min_p: MinPBuffers,
    min_p_rows: usize,
}

/// Two probability planes: softmax into `probs`, top-k renormalization into `renormed`, top-p
/// renormalization back into `probs`, which the min-p draw reads.
struct MinPBuffers {
    probs: DeviceBuf,
    renormed: DeviceBuf,
    workspace: DeviceBuf,
    row_states: DeviceBuf,
    state_bytes: usize,
    valid: DeviceBuf,
}

/// The upload area reserved at open.
const UPLOAD_BYTES: usize = 8 << 20;

impl State {
    fn penalties(&self) -> ds::Penalties {
        let plane = self.slots as usize * VOCAB as usize * size_of::<f32>();
        ds::Penalties {
            frequency: self.penalties.at(0),
            presence: self.penalties.at(plane),
            repetition: self.penalties.at(2 * plane),
            slots: self.slots,
            vocab: VOCAB,
        }
    }

    /// Copy `packed` to the device; returns its base.
    fn upload(&mut self, packed: &Packed, stream: *mut c_void) -> Result<*mut u8, String> {
        if self.upload.bytes < packed.bytes.len() {
            self.upload = DeviceBuf::new(packed.bytes.len().next_power_of_two())?;
        }
        let buf = &self.upload;
        // SAFETY: the area holds `packed.bytes.len()` bytes; a pageable source is staged by the
        // driver before the call returns, so `packed` may go afterwards.
        cuda(
            unsafe { cudaMemcpyAsync(buf.ptr, packed.bytes.as_ptr().cast(), packed.bytes.len(), HOST_TO_DEVICE, stream) },
            "logit processors: upload",
        )?;
        Ok(buf.ptr.cast())
    }
}

/// The rank's logit processors (`ServeRank::set_logit_device`).
pub struct SamplingDevice {
    state: Rc<RefCell<State>>,
}

impl SamplingDevice {
    /// Reserve `slots` penalty slots (12 B per vocabulary entry each: 49.6 MB for 32) now, so
    /// that serving never allocates them; `min_p_rows` bounds the rows of one launch that the
    /// min-p path samples.
    pub fn new(slots: usize, min_p_rows: usize) -> Result<Self, String> {
        let slots = u32::try_from(slots).map_err(|_| "penalty slot count")?;
        let penalties = DeviceBuf::new(ds::Penalties::bytes(slots, VOCAB))?;
        let plane = min_p_rows * VOCAB as usize * size_of::<f32>();
        let state_bytes = ds::radix_row_state_bytes().map_err(|e| format!("min-p row state: {e:?}"))?;
        let row_states = DeviceBuf::new(min_p_rows * state_bytes)?;
        // FlashInfer's radix kernels take a zeroed state and reset it after each use.
        // SAFETY: the buffer holds `min_p_rows * state_bytes` bytes; the null stream is the
        // legacy default, done before any serving work.
        cuda(unsafe { cudaMemsetAsync(row_states.ptr, 0, min_p_rows * state_bytes, std::ptr::null_mut()) }, "min-p row state")?;
        let min_p = MinPBuffers {
            probs: DeviceBuf::new(plane)?,
            renormed: DeviceBuf::new(plane)?,
            workspace: DeviceBuf::new(SOFTMAX_WORKSPACE)?,
            row_states,
            state_bytes,
            valid: DeviceBuf::new(min_p_rows)?,
        };
        let upload = DeviceBuf::new(UPLOAD_BYTES)?;
        Ok(Self { state: Rc::new(RefCell::new(State { slots, penalties, upload, min_p, min_p_rows })) })
    }

    /// Device bytes reserved at open (penalty state, min-p buffers, upload area).
    pub fn reserved_bytes(&self) -> usize {
        let state = self.state.borrow();
        let m = &state.min_p;
        [&state.penalties, &state.upload, &m.probs, &m.renormed, &m.workspace, &m.row_states, &m.valid]
            .iter()
            .map(|buf| buf.bytes)
            .sum()
    }
}

impl LogitDevice for SamplingDevice {
    fn slots(&self) -> usize {
        self.state.borrow().slots as usize
    }

    fn stage(&mut self, plan: LaunchPlan) -> Result<Box<dyn LaunchStage>, String> {
        if plan.min_p.len() > self.state.borrow().min_p_rows {
            return Err(format!("{} min-p rows in one launch (at most {})", plan.min_p.len(), self.state.borrow().min_p_rows));
        }
        Ok(Box::new(Stage { state: Rc::clone(&self.state), plan, padded: None }))
    }
}

/// One launch's processors: the plan for the launch's real rows, and the same plan padded to
/// the rows the sampler launches (made at the first hook, the first point that knows them).
struct Stage {
    state: Rc<RefCell<State>>,
    plan: LaunchPlan,
    padded: Option<LaunchPlan>,
}

impl Stage {
    /// The three hooks of one launch see the same row count.
    fn plan_for(&mut self, rows: usize) -> Result<&LaunchPlan, String> {
        if self.padded.is_none() {
            let padded = self.plan.padded(rows)?;
            let limit = self.state.borrow().min_p_rows;
            if padded.min_p.len() > limit {
                return Err(format!("{} min-p rows in one launch (at most {limit})", padded.min_p.len()));
            }
            self.padded = Some(padded);
        }
        Ok(self.padded.as_ref().expect("made above"))
    }
}

fn logits_of(data: *mut c_void, rows: usize) -> ds::Logits {
    ds::Logits { data, dtype: ds::Dtype::F32, rows: rows as u32, vocab: VOCAB, row_stride: VOCAB }
}

impl LaunchStage for Stage {
    /// Penalties: clear the new slots, record the committed output tokens, apply per row.
    fn before_mask(&mut self, logits: *mut c_void, rows: usize, stream: *mut c_void) -> Result<(), String> {
        let state = Rc::clone(&self.state);
        let plan = self.plan_for(rows)?;
        if plan.slot_of_row.is_empty() {
            return Ok(());
        }
        let slot_rows = plan.slot_of_row.clone();
        let mut packed = Packed::default();
        let resets = packed.section(plan.resets.iter().map(|s| s.to_le_bytes()));
        let slot = packed.section(plan.records.iter().map(|r| r.slot.to_le_bytes()));
        let token = packed.section(plan.records.iter().map(|r| r.token.to_le_bytes()));
        let frequency = packed.section(plan.records.iter().map(|r| r.frequency.to_le_bytes()));
        let presence = packed.section(plan.records.iter().map(|r| r.presence.to_le_bytes()));
        let repetition = packed.section(plan.records.iter().map(|r| r.repetition.to_le_bytes()));
        let slot_of_row = packed.section(slot_rows.iter().map(|s| s.to_le_bytes()));
        let mut state = state.borrow_mut();
        let base = state.upload(&packed, stream)? as usize;
        let at = |offset: usize| (base + offset) as *const i32;
        let atf = |offset: usize| (base + offset) as *const f32;
        let penalties = state.penalties();
        // SAFETY: every pointer is a section of the upload just enqueued on `stream`; the state
        // buffers hold `slots x VOCAB` values each; `logits` is the launch's `[rows, VOCAB]`.
        unsafe {
            if !plan.resets.is_empty() {
                sampling(penalties.reset(stream, at(resets), plan.resets.len() as u32), "penalty reset")?;
            }
            if !plan.records.is_empty() {
                sampling(
                    penalties.accumulate(stream, at(slot), at(token), atf(frequency), atf(presence), atf(repetition), plan.records.len() as u32),
                    "penalty accumulate",
                )?;
            }
            sampling(penalties.apply(stream, logits_of(logits, rows), at(slot_of_row)), "penalty apply")?;
        }
        Ok(())
    }

    /// OpenAI logit bias, after the grammar bitmask (SGLang's post-grammar transform).
    fn after_mask(&mut self, logits: *mut c_void, rows: usize, stream: *mut c_void) -> Result<(), String> {
        let state = Rc::clone(&self.state);
        let plan = self.plan_for(rows)?;
        if plan.biases.is_empty() {
            return Ok(());
        }
        let mut packed = Packed::default();
        let edits = packed.section(
            plan.biases.iter().map(|&(row, token, value)| {
                let mut word = [0u8; 12];
                word[..4].copy_from_slice(&row.to_le_bytes());
                word[4..8].copy_from_slice(&token.to_le_bytes());
                word[8..].copy_from_slice(&value.to_le_bytes());
                word
            }),
        );
        let base = state.borrow_mut().upload(&packed, stream)? as usize;
        // SAFETY: `edits` is a device array of `biases.len()` `LogitEdit`s (12 bytes, repr(C)).
        unsafe {
            sampling(
                ds::apply_logit_bias(stream, logits_of(logits, rows), (base + edits) as *const ds::LogitEdit, plan.biases.len() as u32),
                "logit bias",
            )
        }
    }

    /// Min-p rows (verify rows included, unlike SGLang 0.5.22's EAGLE verify): SGLang's
    /// flashinfer path on the processed logits (softmax at the row's temperature, top-k then
    /// top-p renormalization, `min_p_sampling_from_probs`), written over the DeepInfer kernel's
    /// token of that row.
    fn after_sample(&mut self, logits: *mut c_void, rows: usize, tokens: *mut c_void, stream: *mut c_void) -> Result<(), String> {
        let state = Rc::clone(&self.state);
        let plan = self.plan_for(rows)?;
        if plan.min_p.is_empty() {
            return Ok(());
        }
        if plan.min_p.iter().any(|row| row.row >= rows) {
            return Err("a min-p row is outside the launch".into());
        }
        let mut packed = Packed::default();
        let temperature = packed.section(plan.min_p.iter().map(|r| r.temperature.to_le_bytes()));
        let top_k = packed.section(plan.min_p.iter().map(|r| r.top_k.to_le_bytes()));
        let top_p = packed.section(plan.min_p.iter().map(|r| r.top_p.to_le_bytes()));
        let min_p = packed.section(plan.min_p.iter().map(|r| r.min_p.to_le_bytes()));
        let seed = packed.section(plan.min_p.iter().map(|r| r.seed.to_le_bytes()));
        let offset = packed.section(plan.min_p.iter().map(|r| ds::position_offset(r.position).to_le_bytes()));
        let mut state = state.borrow_mut();
        let base = state.upload(&packed, stream)? as usize;
        let buffers = &state.min_p;
        let row_bytes = VOCAB as usize * size_of::<f32>();
        // Runs of consecutive launch rows (a request's verify rows) go through the kernels at
        // once; entry `i` of the plan is row `i` of the buffers and of the parameter sections.
        let mut first = 0;
        while first < plan.min_p.len() {
            let mut end = first + 1;
            while end < plan.min_p.len() && plan.min_p[end].row == plan.min_p[end - 1].row + 1 {
                end += 1;
            }
            let (i, n, row) = (first, end - first, plan.min_p[first].row);
            let probs = |buf: &DeviceBuf| ds::Probs { data: buf.at(i * row_bytes), rows: n as u32, vocab: VOCAB };
            let run = logits_of((logits as usize + row * row_bytes) as *mut c_void, n);
            let random = ds::RowRandom {
                seed: (base + seed + i * 8) as *const u64,
                offset: (base + offset + i * 8) as *const u64,
            };
            // SAFETY: rows `row..row + n` of the launch's logits and tokens, rows `i..i + n` of
            // the min-p buffers and of the uploaded parameter sections.
            unsafe {
                sampling(
                    ds::softmax(stream, run, (base + temperature + i * 4) as *const f32, probs(&buffers.probs),
                                buffers.workspace.ptr, SOFTMAX_WORKSPACE),
                    "min-p softmax",
                )?;
                sampling(
                    ds::top_k_renorm_probs(stream, probs(&buffers.probs), (base + top_k + i * 4) as *const i32,
                                           probs(&buffers.renormed), buffers.row_states.at(i * buffers.state_bytes)),
                    "min-p top-k renorm",
                )?;
                sampling(
                    ds::top_p_renorm_probs(stream, probs(&buffers.renormed), (base + top_p + i * 4) as *const f32, probs(&buffers.probs)),
                    "min-p top-p renorm",
                )?;
                sampling(
                    ds::min_p_sampling_from_probs(stream, probs(&buffers.probs), (base + min_p + i * 4) as *const f32, random,
                                                  (tokens as usize + row * 4) as *mut i32, buffers.valid.at(i)),
                    "min-p sampling",
                )?;
            }
            first = end;
        }
        Ok(())
    }
}
