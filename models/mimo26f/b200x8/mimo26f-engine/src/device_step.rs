//! E4: the device decode step -- one captured graph for the KV/indexer core of a
//! single decode step, replayed with the visible length travelling as device data.
//!
//! # What this module is
//!
//! The KV layer delivered the pieces (a paged byte arena, a capture primitive, a power-of-two
//! bucket arithmetic) and proved them in **standalone probes**. E4 is the wiring that
//! makes the same claims hold **inside an engine step**: the engine owns the
//! [`KvDevice`] arena, owns the pre-allocated scratch, records one graph with
//! [`DecodeStep::capture`] and replays it with the parameters in the 16-byte device slot
//! (`[request, position, valid_len, reserved]`, `mimo26f_kernels::decode`).
//!
//! # The step assembly
//!
//! The captured body is the part of the host decode step's 27-step dataflow that is **capture-legal
//! today**: the KV producer/consumer and the DSA indexer/top-k core. Every operation is
//! a kernel launch on pre-allocated buffers, so nothing inside the window allocates,
//! reads back, writes to device memory from the host, or synchronises ([`CAPTURE_OPS`]).
//!
//! | host decode step | device assembly here | why not / how |
//! | -- | -- | -- |
//! | 0-9: norms, five FP8 projections, MLA RoPE | **caller input** (`DeviceStepInputs::k_pass`/`k_rot` already normed and roped) | the projections need device-resident FP8 weights; see [`STEP_GAPS`] |
//! | 0-9: packed MLA write | `narrow_f32_bf16` -> `act_quant_dynamic` (or bf16) -> `KvDevice::write_mla_params` | producer is here, address comes from the slot |
//! | 10-16: indexer encode/cache | `indexer_k::encode_row_device` -> `KvDevice::write_indexer_k_params` | the indexer K row is caller input (post `k_norm` + rope) |
//! | 15: causal mask + top-k | `indexer::topk_indices_params` | `valid_len` is read from `params[2]` **in the kernel**, so one graph serves a bucket |
//! | 17-21: `expand_kv`, sparse MLA, `o_proj` | **gap** | the projections/O-projection need device weights; `concat_k_nope_rot` and `sparse_mla_attention` device entries exist but their inputs are the missing projections |
//! | 22-25: router, experts, shared expert | **gap** | routed experts are streamed from host; a captured graph cannot contain 684 GiB of streaming |
//! | 26-27: final norm, `lm_head` | **gap** | `rms_norm`/`lm_head_gemv` device entries exist; the weight residency plan does not |
//! | FP8 KV read (NoPE f32 consumer) | `dequant::dequant_block_f32` on `KvDevice::read_mla_params` | a device-step prerequisite added with the device primitives (the bf16 entry would lose half the mantissa) |
//!
//! `S > 1` is refused by [`require_single_sequence`]: the decode graph is captured for `S = 1` only,
//! and a batch needs one graph per sequence (the arena and the indexer cache are addressed
//! per request). The batched eager path is `Model::forward_prefill`; a batched **captured** step is not here.
//!
//! # The parameter slot contract
//!
//! | slot | meaning | who reads it |
//! | -- | -- | -- |
//! | `params[0]` | request id (block-table row) | `KvDevice::*_params` |
//! | `params[1]` | position (logical token index) | `KvDevice::*_params` |
//! | `params[2]` | `valid_len` (visible key count) | `indexer::topk_indices_params` |
//! | `params[3]` | reserved | nobody (documented, never reinterpreted) |
//!
//! Because the KV address follows `params[0..2]`, the captured graph replays into whatever
//! position the caller writes; because the top-k threshold follows `params[2]`, the same
//! graph is correct for every visible length up to its candidate width (`2^bucket`). A
//! `valid_len` wider than that is a named error ([`check_bucket`]), never a silent
//! wrong-length read.
//!
//! # What the sandbox can and cannot judge
//!
//! No GPU exists there, so `DeviceBuf::alloc` fails and [`EngineDeviceStep::capture`]
//! returns the device's named refusal. The sandbox proves the contract surface: the bucket
//! arithmetic, the parameter bytes, the input validation, the `S > 1` refusal, the static
//! capture-legality of the body, and the constructive negative that a host round trip
//! inside a capture window **is** refused by the guard. The byte-for-byte arena comparison
//! and the bucket-boundary replay are **node-only** gates.

use mimo26f_kernels::decode::{DecodeStep, StepParams, DECODE_PARAM_BYTES};
use mimo26f_kernels::host::{DeviceBuf, Stream};
use mimo26f_kernels::indexer_k::{self, IndexerKRow};
use mimo26f_kernels::kv_dev::{KvDevice, KvGeometry};
use mimo26f_kernels::{act_quant, dequant, elementwise, indexer, Fp8Error, Fp8ScaleFmt};

use crate::graph::{candidate_width, DecodeParams};
use crate::kv::{KvConfig, KvDtype};
use crate::{Error, Result};
use crate::dp_attn::{OwnedDeviceKv, ReqOwnership};

/// The ordered list of device operations the captured body launches. A sandbox test
/// asserts the body's source contains exactly this family (and none of the forbidden host
/// round trips), so the "capture-legal" claim is checkable without a GPU.
pub const CAPTURE_OPS: &[&str] = &[
    "elementwise::narrow_f32_bf16_device (k_pass)",
    "act_quant::act_quant_dynamic (F32 scales) or the bf16 payload copy",
    "elementwise::narrow_f32_bf16_device (k_rot)",
    "KvDevice::write_mla_params",
    "KvDevice::read_mla_params",
    "dequant::dequant_block_f32 (FP8 NoPE consumer)",
    "indexer_k::encode_row_device",
    "KvDevice::write_indexer_k_params",
    "indexer::topk_indices_params (valid_len from the slot)",
];

/// The 27-step dataflow elements this **captured** body does not cover, each with the
/// concrete reason.
///
/// Narrowing (the eager full device forward): the entries below are closed on the **eager** device
/// path, which uploads the resident set once and each layer's streamed experts per
/// layer (`crate::forward_device::EagerForwardDevice`). They remain
/// gaps **for this captured body**: a capture window may contain no host round trip and
/// no allocation (I-G3), and the per-layer weight addresses change every layer, so
/// embedding them is a later capture question, not a
/// wiring item here. The entries are kept, never deleted, so the gap list stays a
/// truthful account of what the captured path covers.
pub const STEP_GAPS: &[(&str, &str)] = &[
    (
        "steps 0-9 device projections (q_a/kv_a/q_b/o_proj, MLA q-RoPE)",
        "no device weight residency inside a capture window: the eager path \
         (forward_device::EagerForwardDevice) now uploads these per layer from the \
         ResidencyPlan and releases them after the layer, but a captured graph cannot \
         embed 703.7 GiB against one 180 GB card, and the per-layer weight addresses \
         change every layer",
    ),
    (
        "steps 17-21 expand_kv / sparse MLA / o_proj",
        "the device entries exist and the eager path now has device-resident views for \
         their weights; the captured body still lacks the projections that produce their \
         inputs, and expand_kv's kv_b_proj matvec reads a per-layer arena address that a \
         captured graph cannot fix",
    ),
    (
        "steps 22-25 router / routed experts / shared expert",
        "routed experts are streamed from host per layer on the eager path \
         (forward_device), which is exactly what a captured graph cannot contain: \
         streaming is a host round trip and an allocation per layer (I-G3)",
    ),
    (
        "steps 26-27 final norm / lm_head",
        "rms_norm and lm_head_gemv device entries exist and the eager path drives them \
         from the cold-start resident set; the captured path would need the weight base \
         address as a device parameter (the reserved word of the parameter slot)",
    ),
    (
        "prefill / S > 1 captured step",
        "the decode graph is captured for S=1 only; a batch needs one graph per sequence. The batched \
         eager path is Model::forward_prefill, and the eager device forward is S=1 eager decode",
    ),
    (
        "device bf16 KV consumer",
        "the FP8 NoPE consumer landed in E4; bf16 k_pass widening to f32 has no device entry \
         in this tree, so the bf16 arena's read side is producer-only here. The eager device forward does not \
         change this: it reuses the existing entries verbatim",
    ),
];

/// The decoded parameters of one captured step, laid out exactly as
/// [`mimo26f_kernels::decode::StepParams::to_le_bytes`] writes them.
pub fn step_param_bytes(params: &DecodeParams) -> [u8; DECODE_PARAM_BYTES] {
    StepParams {
        request: params.request,
        position: params.position,
        valid_len: params.valid_len,
    }
    .to_le_bytes()
}

/// The candidate width of a bucket: `2^bucket`. Returns `None` for a bucket that cannot be
/// a `u32` width.
pub fn bucket_stride(bucket: u32) -> Option<u32> {
    1u32.checked_shl(bucket)
}

/// The bucket a replayed step must fit: a graph captured for `bucket` has candidate width
/// `2^bucket`, and the kernel reads the real `valid_len` from the device slot, so **every**
/// visible length `1..=2^bucket` is served by that one graph (this is exactly what the
/// 511/512/513 boundary gate exercises). `valid_len > 2^bucket` would read past the
/// captured candidate width, so it is a named error instead of a silent wrong-length read.
pub fn check_bucket(valid_len: u32, bucket: u32) -> Result<()> {
    let stride = bucket_stride(bucket).ok_or_else(|| {
        Error::new(format!(
            "device step: bucket {bucket} has no representable candidate width"
        ))
    })?;
    if valid_len == 0 || valid_len > stride {
        return Err(Error::new(format!(
            "device step: valid_len {valid_len} is outside the captured candidate width \
             {stride} (bucket {bucket}); a captured graph serves the visible lengths \
             1..={stride} - re-capture for the bucket valid_len belongs to (0 is not a length)"
        )));
    }
    Ok(())
}

/// The captured graph is `S = 1` only. A row count `> 1` is refused by
/// name; it needs one graph per sequence and belongs to a batched device step.
pub fn require_single_sequence(rows: u32) -> Result<()> {
    if rows != 1 {
        return Err(Error::new(format!(
            "device step: S={rows} is refused; the captured graph is S=1 and a \
             batch needs one graph per sequence because the KV arena and the indexer K cache \
             are addressed per request. The batched eager path is Model::forward_prefill"
        )));
    }
    Ok(())
}

fn kernel(e: Fp8Error) -> Error {
    Error::new(format!("device step: {e}"))
}

/// The host-layer (`mimo26f_kernels::host`) `Error` -> engine `Error` mapper, used by the
/// pre-window allocations and the post-replay reads.
fn host_error(e: mimo26f_kernels::Error) -> Error {
    Error::new(format!("device step: {e}"))
}

/// Everything the captured body reads that the (missing) device projections would have
/// produced. The buffers are **movable into** [`EngineDeviceStep`], which owns them for as
/// long as the recorded graph holds their pointers.
pub struct DeviceStepInputs {
    /// `kv_a_layernorm` output, f32 `[kv_lora]`, one entry per written layer.
    pub k_pass: Vec<DeviceBuf>,
    /// RoPE-rotated `k_rot`, f32 `[qk_rope]`, one entry per written layer.
    pub k_rot: Vec<DeviceBuf>,
    /// Post-`k_norm`, post-RoPE indexer K, f32 `[128]`, one entry per full layer.
    pub indexer_k: Vec<DeviceBuf>,
    /// Indexer scores for one candidate row, f32 `[stride]` (the row the `full` layer
    /// would score against the gathered indexer K).
    pub scores: DeviceBuf,
    /// Causal mask for one candidate row, u8 `[stride]`, `1` = visible.
    pub mask: DeviceBuf,
}

/// Pre-allocated per-step device scratch. `alloc` happens **before** the capture window
/// (I-G3); every buffer is then only a kernel argument inside it.
pub struct StepScratch {
    /// f32 `[pass_bytes/2]` staging for the FP8 producer and the bf16 payload.
    bf16_pass: DeviceBuf,
    /// e4m3 `[kv_lora]` NoPE payload.
    fp8_pass: DeviceBuf,
    /// Four f32 NoPE block scales.
    fp8_scale: DeviceBuf,
    /// bf16 `[qk_rope]` rope slice.
    bf16_rot: DeviceBuf,
    /// bf16 `[128]` indexer row staging.
    bf16_indexer: DeviceBuf,
    /// 132 B / 260 B indexer K row.
    indexer_row: DeviceBuf,
    /// Read-back of the packed NoPE payload.
    mla_pass_out: DeviceBuf,
    /// Read-back of the NoPE scales.
    mla_scale_out: DeviceBuf,
    /// Read-back of the rope slice.
    mla_rot_out: DeviceBuf,
    /// The FP8 NoPE consumer's f32 output.
    nope_f32: DeviceBuf,
    /// The fixed-width top-k row.
    topk_out: DeviceBuf,
}

impl StepScratch {
    /// Allocate the whole step's scratch. `topk` is the real selection width (`INDEX_TOPK`
    /// at most), not the bucket stride.
    pub fn alloc(geom: &KvGeometry, topk: u32) -> Result<Self> {
        if topk == 0 {
            return Err(Error::new("device step: topk must be non-zero"));
        }
        // `pass_bytes` is the *quantized* NoPE width (512 in FP8, 1024 in BF16), so the bf16
        // staging is twice that in the FP8 case and equal to it in the BF16 case; the f32
        // consumer output is always four bytes per latent element.
        let bf16_pass = DeviceBuf::alloc(geom.pass_bytes as usize * 2).map_err(host_error)?;
        let fp8_pass = DeviceBuf::alloc(geom.pass_bytes as usize).map_err(host_error)?;
        let fp8_scale = DeviceBuf::alloc(geom.scale_bytes.max(4) as usize).map_err(host_error)?;
        let bf16_rot = DeviceBuf::alloc(geom.rot_bytes as usize).map_err(host_error)?;
        let bf16_indexer = DeviceBuf::alloc(128 * 2).map_err(host_error)?;
        let indexer_row = DeviceBuf::alloc(geom.row_bytes as usize).map_err(host_error)?;
        let mla_pass_out = DeviceBuf::alloc(geom.pass_bytes as usize).map_err(host_error)?;
        let mla_scale_out = DeviceBuf::alloc(geom.scale_bytes.max(4) as usize).map_err(host_error)?;
        let mla_rot_out = DeviceBuf::alloc(geom.rot_bytes as usize).map_err(host_error)?;
        let nope_f32 = DeviceBuf::alloc(geom.pass_bytes as usize * 4).map_err(host_error)?;
        let topk_out = DeviceBuf::alloc(topk as usize * 4).map_err(host_error)?;
        Ok(Self {
            bf16_pass,
            fp8_pass,
            fp8_scale,
            bf16_rot,
            bf16_indexer,
            indexer_row,
            mla_pass_out,
            mla_scale_out,
            mla_rot_out,
            nope_f32,
            topk_out,
        })
    }
}

/// Validate the caller's per-layer inputs against the arena geometry. Every refusal names
/// the buffer and both numbers.
pub fn validate_inputs(
    geom: &KvGeometry,
    dtype: KvDtype,
    inputs: &DeviceStepInputs,
    stride: u32,
) -> Result<()> {
    let kv_lora = match dtype {
        KvDtype::Fp8E4M3 => geom.pass_bytes,
        KvDtype::Bf16 => geom.pass_bytes / 2,
    };
    let qk_rope = geom.rot_bytes / 2;
    if inputs.k_pass.len() != inputs.k_rot.len() {
        return Err(Error::new(format!(
            "device step: {} k_pass buffers but {} k_rot buffers; a written layer needs both",
            inputs.k_pass.len(),
            inputs.k_rot.len()
        )));
    }
    if inputs.k_pass.len() as u32 > geom.layers {
        return Err(Error::new(format!(
            "device step: {} written layers exceeds the arena's {} layers",
            inputs.k_pass.len(),
            geom.layers
        )));
    }
    if inputs.indexer_k.len() as u32 > geom.full_layers {
        return Err(Error::new(format!(
            "device step: {} indexer K rows exceeds the arena's {} full layers",
            inputs.indexer_k.len(),
            geom.full_layers
        )));
    }
    if inputs.indexer_k.len() > inputs.k_pass.len() {
        return Err(Error::new(format!(
            "device step: {} indexer K rows but only {} written layers; a full layer's row \
             needs its layer's MLA row too",
            inputs.indexer_k.len(),
            inputs.k_pass.len()
        )));
    }
    for (l, b) in inputs.k_pass.iter().enumerate() {
        if b.bytes() < kv_lora as usize * 4 {
            return Err(Error::new(format!(
                "device step: k_pass[{l}] is {} bytes, needs {} (kv_lora={kv_lora} f32)",
                b.bytes(),
                kv_lora as usize * 4
            )));
        }
    }
    for (l, b) in inputs.k_rot.iter().enumerate() {
        if b.bytes() < qk_rope as usize * 4 {
            return Err(Error::new(format!(
                "device step: k_rot[{l}] is {} bytes, needs {} (qk_rope={qk_rope} f32)",
                b.bytes(),
                qk_rope as usize * 4
            )));
        }
    }
    for (fi, b) in inputs.indexer_k.iter().enumerate() {
        if b.bytes() < 128 * 4 {
            return Err(Error::new(format!(
                "device step: indexer_k[{fi}] is {} bytes, needs 512 (128 f32)",
                b.bytes()
            )));
        }
    }
    if inputs.scores.bytes() < stride as usize * 4 {
        return Err(Error::new(format!(
            "device step: the score row is {} bytes, needs {} for candidate width {stride}",
            inputs.scores.bytes(),
            stride as usize * 4
        )));
    }
    if inputs.mask.bytes() < stride as usize {
        return Err(Error::new(format!(
            "device step: the mask row is {} bytes, needs {stride} for candidate width {stride}",
            inputs.mask.bytes()
        )));
    }
    Ok(())
}

/// One engine-owned captured decode step: the arena, the scratch, the recorded graph and
/// the bucket it was recorded for.
pub struct EngineDeviceStep {
    step: DecodeStep,
    kv: KvDevice,
    scratch: StepScratch,
    inputs: DeviceStepInputs,
    cfg: KvConfig,
    bucket: u32,
    stride: u32,
    topk: u32,
    max_tokens: u32,
    /// The DP-attention ownership table the KV reads are gated on. One card by
    /// default; [`EngineDeviceStep::install_ownership`] replaces it for the
    /// multi-card path.
    ownership: ReqOwnership,
    /// This rank, as `ownership` sees it.
    my_rank: u8,
}

/// The ownership table a step starts from: one card, request 0 admitted.
fn one_card_ownership() -> ReqOwnership {
    let mut own = ReqOwnership::new(1).expect("one card is a valid ownership table");
    own.admit(0, 0).expect("request 0 admits at sequence 0 on a fresh table");
    own
}

/// Carry a dynamic refusal message through the kernel crate's `Fp8Error`
/// without losing the exact wording (the crate's own convention: `decode.rs`
/// leaks the captured-body message the same way). The `Device` variant's
/// Display prefix is generic; the refusal text follows it verbatim.
fn dp_refusal(e: crate::dp_attn::DpAttnError) -> Fp8Error {
    Fp8Error::Device(Box::leak(e.to_string().into_boxed_str()))
}

impl EngineDeviceStep {
    /// Capture one `S = 1` device step for `bucket` on `stream`.
    ///
    /// `table` is the request's block table; it must have exactly
    /// `cfg.blocks_per_request()` entries, and the arena gets `physical_blocks` blocks.
    /// `inputs` is moved in: the recorded graph holds its pointers, so it must outlive the
    /// step (this signature makes that structural).
    pub fn capture(
        stream: &Stream,
        cfg: KvConfig,
        physical_blocks: u32,
        table: &[u32],
        bucket: u32,
        topk: u32,
        inputs: DeviceStepInputs,
    ) -> Result<Self> {
        cfg.validate()
            .map_err(|e| Error::new(format!("device step: {e}")))?;
        let stride = bucket_stride(bucket).ok_or_else(|| {
            Error::new(format!(
                "device step: bucket {bucket} has no representable candidate width"
            ))
        })?;
        let widest = candidate_width(cfg.max_tokens);
        if stride > widest {
            return Err(Error::new(format!(
                "device step: bucket {bucket} (width {stride}) is wider than max_tokens={} \
                 would ever need (widest bucket {widest})",
                cfg.max_tokens
            )));
        }
        if table.len() != cfg.blocks_per_request() as usize {
            return Err(Error::new(format!(
                "device step: the block table has {} entries, max_tokens={} needs {}",
                table.len(),
                cfg.max_tokens,
                cfg.blocks_per_request()
            )));
        }
        let geom = cfg
            .geometry(physical_blocks, cfg.blocks_per_request())
            .map_err(|e| Error::new(format!("device step: {e}")))?;
        validate_inputs(&geom, cfg.dtype, &inputs, stride)?;
        // Reject rather than clamp: a selection width past the kernel's ceiling is a caller
        // error, and silently shrinking it would produce a different (shorter) index set
        // than the host twin the gate compares against.
        if topk == 0 || topk > mimo26f_kernels::indexer::INDEX_TOPK {
            return Err(Error::new(format!(
                "device step: topk {topk} must be in 1..={} (the kernel-side selector's \
                 ceiling); it is not clamped",
                mimo26f_kernels::indexer::INDEX_TOPK
            )));
        }

        let mut kv = KvDevice::new(geom).map_err(kernel)?;
        kv.attach_request(table).map_err(kernel)?;
        let mut scratch = StepScratch::alloc(&geom, topk)?;

        // The step starts on a one-card ownership table: request 0 is this
        // rank's, so nothing is refused on the single-card path. A multi-card
        // caller calls `install_ownership` before it replays.
        let ownership = one_card_ownership();

        let step = {
            let inputs_ref = &inputs;
            let own_ref = &ownership;
            DecodeStep::capture(stream, |s, params| {
                run_capture_body(
                    s,
                    params,
                    &mut kv,
                    &mut scratch,
                    inputs_ref,
                    cfg.dtype,
                    stride,
                    topk,
                    own_ref,
                    0,
                    0,
                )
            })
            .map_err(kernel)?
        };

        Ok(Self {
            step,
            kv,
            scratch,
            inputs,
            max_tokens: cfg.max_tokens,
            cfg,
            bucket,
            stride,
            topk,
            ownership,
            my_rank: 0,
        })
    }

    /// The bucket this graph was captured for.
    pub fn bucket(&self) -> u32 {
        self.bucket
    }

    /// The candidate width the captured launches were compiled for.
    pub fn stride(&self) -> u32 {
        self.stride
    }

    /// The real selection width.
    pub fn topk(&self) -> u32 {
        self.topk
    }

    /// How many layers' MLA rows this captured step writes.
    pub fn written_layers(&self) -> usize {
        self.inputs.k_pass.len()
    }

    /// How many full layers' indexer K rows this captured step writes.
    pub fn written_full_layers(&self) -> usize {
        self.inputs.indexer_k.len()
    }

    /// The arena geometry.
    pub fn geometry(&self) -> &KvGeometry {
        self.kv.geometry()
    }

    /// The arena, for the byte-for-byte node gate.
    pub fn kv(&self) -> &KvDevice {
        &self.kv
    }

    /// Mutable arena access, for the node gate's pre-comparison zero-fill (the arena is not
    /// zeroed at allocation, so a whole-block comparison must establish a common base).
    pub fn kv_mut(&mut self) -> &mut KvDevice {
        &mut self.kv
    }

    /// Replay with this step's parameters. `valid_len` must belong to the captured bucket;
    /// the values travel to the kernels through the device slot, not through launch args.
    pub fn replay(&mut self, stream: &Stream, params: DecodeParams) -> Result<()> {
        params
            .validate(self.max_tokens)
            .map_err(|e| Error::new(format!("device step: {e}")))?;
        check_bucket(params.valid_len, self.bucket)?;
        // The replay's KV reads address `params[0]`; a request another rank owns
        // is refused by name here, before the graph runs (DP-attention ownership).
        self.ownership
            .gate_read(params.request, self.my_rank)
            .map_err(|e| Error::new(e.to_string()))?;
        let sp = StepParams {
            request: params.request,
            position: params.position,
            valid_len: params.valid_len,
        };
        self.step.replay(stream, sp).map_err(kernel)
    }

    /// Install the multi-card ownership table the KV reads are gated on.
    ///
    /// A read for a request another rank owns becomes the named refusal
    /// `dp-attn: request <r> KV belongs to rank <o>, not rank <m>`.
    pub fn install_ownership(&mut self, own: ReqOwnership, my_rank: u8) -> Result<()> {
        if my_rank >= own.cards() {
            return Err(Error::new(format!(
                "device step: rank {my_rank} is outside the ownership table's {} card(s)",
                own.cards()
            )));
        }
        self.ownership = own;
        self.my_rank = my_rank;
        Ok(())
    }

    /// Read the parameter slot back (node gates use this to prove the values travelled).
    pub fn read_params(&self) -> Result<DecodeParams> {
        let sp = self.step.read_params().map_err(kernel)?;
        Ok(DecodeParams {
            request: sp.request,
            position: sp.position,
            valid_len: sp.valid_len,
        })
    }

    /// The top-k row the last replay produced, `topk` u32 entries.
    pub fn read_topk(&self) -> Result<Vec<u32>> {
        let mut bytes = vec![0u8; self.topk as usize * 4];
        self.scratch.topk_out.read(0, &mut bytes).map_err(host_error)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// One physical block's raw bytes, for the host-twin comparison.
    pub fn read_block(&self, physical: u32) -> Result<Vec<u8>> {
        self.kv.read_block(physical).map_err(kernel)
    }

    /// How many physical blocks the arena holds.
    pub fn physical_blocks(&self) -> u32 {
        self.cfg.blocks_per_request()
    }
}

/// The captured body: only kernel launches on buffers allocated before the window.
///
/// A reviewer diffing this function against [`CAPTURE_OPS`] can check the capture-legality
/// claim by eye; the static test in `tests/e4_device_step.rs` checks that no forbidden host
/// call appears anywhere in this function's source region.
#[allow(clippy::too_many_arguments)]
fn run_capture_body(
    stream: &Stream,
    params: &DeviceBuf,
    kv: &mut KvDevice,
    scratch: &mut StepScratch,
    inputs: &DeviceStepInputs,
    dtype: KvDtype,
    stride: u32,
    topk: u32,
    ownership: &ReqOwnership,
    req: u32,
    my_rank: u8,
) -> std::result::Result<(), Fp8Error> {
    let geom = *kv.geometry();
    let kv_lora = match dtype {
        KvDtype::Fp8E4M3 => geom.pass_bytes,
        KvDtype::Bf16 => geom.pass_bytes / 2,
    };
    let qk_rope = geom.rot_bytes / 2;
    let groups = (kv_lora / 128).max(1);
    let row_kind = match dtype {
        KvDtype::Fp8E4M3 => IndexerKRow::Fp8E4m3Ue8m0,
        KvDtype::Bf16 => IndexerKRow::Bf16UnitScale,
    };

    // ---- MLA producer + consumer (dataflow steps 0-9 and 17-21's read side) ----
    for layer in 0..inputs.k_pass.len() {
        match dtype {
            KvDtype::Fp8E4M3 => {
                elementwise::narrow_f32_bf16_device(
                    stream,
                    &inputs.k_pass[layer],
                    &mut scratch.bf16_pass,
                    kv_lora as usize,
                )?;
                let mut q = DeviceBuf::from_dev_ptr(scratch.fp8_pass.ptr_mut(), kv_lora as usize);
                let mut s =
                    DeviceBuf::from_dev_ptr(scratch.fp8_scale.ptr_mut(), groups as usize * 4);
                act_quant::act_quant_dynamic(
                    stream,
                    &scratch.bf16_pass,
                    &mut q,
                    &mut s,
                    1,
                    kv_lora,
                    Fp8ScaleFmt::F32,
                )?;
                elementwise::narrow_f32_bf16_device(
                    stream,
                    &inputs.k_rot[layer],
                    &mut scratch.bf16_rot,
                    qk_rope as usize,
                )?;
                kv.write_mla_params(
                    stream,
                    params,
                    layer as u32,
                    &scratch.fp8_pass,
                    &scratch.fp8_scale,
                    &scratch.bf16_rot,
                )?;
                // The read half goes through the ownership gate: a request
                // another rank owns is refused by name, never read (DP-attention ownership).
                OwnedDeviceKv::new(&*kv, ownership, my_rank)
                    .map_err(dp_refusal)?
                    .read_mla_params(
                        stream,
                        req,
                        params,
                        layer as u32,
                        &mut scratch.mla_pass_out,
                        &mut scratch.mla_scale_out,
                        &mut scratch.mla_rot_out,
                    )
                    .map_err(dp_refusal)?;
                // The E4 prerequisite: the NoPE row comes back as f32, not bf16.
                dequant::dequant_block_f32(
                    stream,
                    &scratch.mla_pass_out,
                    &scratch.mla_scale_out,
                    &mut scratch.nope_f32,
                    1,
                    kv_lora,
                    (1, groups),
                )?;
            }
            KvDtype::Bf16 => {
                elementwise::narrow_f32_bf16_device(
                    stream,
                    &inputs.k_pass[layer],
                    &mut scratch.bf16_pass,
                    kv_lora as usize,
                )?;
                elementwise::narrow_f32_bf16_device(
                    stream,
                    &inputs.k_rot[layer],
                    &mut scratch.bf16_rot,
                    qk_rope as usize,
                )?;
                kv.write_mla_params(
                    stream,
                    params,
                    layer as u32,
                    &scratch.bf16_pass,
                    &scratch.fp8_scale,
                    &scratch.bf16_rot,
                )?;
            }
        }
    }

    // ---- indexer K encode/cache (dataflow steps 10-16) ----
    for full_index in 0..inputs.indexer_k.len() {
        indexer_k::encode_row_device(
            stream,
            &inputs.indexer_k[full_index],
            &mut scratch.indexer_row,
            &mut scratch.bf16_indexer,
            row_kind,
        )?;
        kv.write_indexer_k_params(stream, params, full_index as u32, &scratch.indexer_row)?;
    }

    // ---- causal mask + top-k, `valid_len` from the device slot (dataflow step 15) ----
    indexer::topk_indices_params(
        stream,
        &inputs.scores,
        &inputs.mask,
        params,
        &mut scratch.topk_out,
        1,
        stride,
        topk,
    )
}
