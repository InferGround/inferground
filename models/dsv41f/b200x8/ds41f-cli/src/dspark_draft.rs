//! The eager DSpark (DFlash) draft forward, behind `DS41F_R11_DSPARK_DRAFT=1`.
//!
//! DeepInfer runs it once per decode step after verification (`DFlash.run_drafts`,
//! `mtp/dflash.py:313-343`) over a fixed 32 x 5 row layout:
//!
//! * D0 `build_dflash_input` (`input_metadata/dflash.py:36-84`): the pinned
//!   `get_fused_dflash_get_input_tl(134, 192, True, True)` turns each request's first verify
//!   row (position `P`, SWA slot) and its accepted count `a` into the block's positions
//!   `acc + 1 .. acc + 5` (`acc = P + a`), their draft-ring slots, the valid-token mask and
//!   the `[160, 192]` DFlash KV index (main keys `acc - 127 .. acc` plus the block's five
//!   draft keys, shared by the request's five rows; `-1` padding). A padding request
//!   (`ftp = -1`) gets position 0, slot `-1` and an all `-1` index row.
//! * D1 `_embed_draft_init_tokens`: the main embedding of `[golden, noise x 4]`.
//! * D2 three `DFlashDecoderLayer.forward_drafts` through the port's step table as logical
//!   layers 40..42 (HC expand and identity pre-mix in the first, shifted mega mHC between
//!   layers, merged q_a|kv, the ring-134 SWA store of the five block keys, q_a norm, q_b,
//!   FlashMLA sparse decode with the DFlash index and no compressed part, wo_a einsum,
//!   wo_b, the FFN mega mHC, the 128-expert top-3 mega gate and MegaMoE on the draft's own
//!   EP session).
//! * D3 `hc_post` + `mhc_pre_apply_mix` (the last layer's `s19`), `mtp.2.norm`, the shared
//!   vocabulary head (pinned BLOCK_M 160 DeepGEMM instance) to `[160, vocab]` f32.
//! * D4 `sample_drafts` (`dflash.py:247-311`): for step `i` the rows `i::5`, the Markov
//!   correction (pinned 512-byte `gather_tl` of `markov_head.embed` by the previous token,
//!   pinned BLOCK_M 32 DeepGEMM `markov_head.head` GEMM accumulating into the strided
//!   logits rows), and the pinned fused sampler under the `mtp` RNG tag (seed offset
//!   1000000007) at position `seqlen_k - seqlen_q + 1 + a + i + 1`.
//!
//! No kernel here is new: the two TileLang cubins and the markov DeepGEMM cubin are pinned
//! DeepInfer artifacts, every other launch is an existing step-table entry.
//!
//! Draft graphs (`DS41F_R11_DRAFT_GRAPH=1`): DeepInfer replays the draft as a CUDA graph per
//! request-count bucket (`dflash_cuda_graph_runner.py:36,77`). Every per-step input (D0's
//! request vectors, D1's token IDs, D4's golden tokens, sampler positions and seeds) is
//! uploaded before the device walk, so the walk itself issues no host copy and replays
//! as captured. A bucket's first draft is an eager warm walk under its own Torch model
//! owner and allocation workspace, its second is the capture followed by the replay, and
//! later ones replay: like the verify graph, each call executes exactly one draft, so the
//! ranks' three MegaMoE collectives stay in lockstep.
//!
//! Sampled drafts (`DS41F_DSPARK_REJECT_SAMPLING=1`, [`crate::decode40::dspark_reject`]): D4
//! samples each request's rows at its own temperature, top-p and top-k, as DeepInfer's
//! `sample_drafts` does, from one more input block uploaded with the others; each draft step
//! keeps its logprobs in its own rows of a `[5 x bucket, vocab]` pool, which the verify
//! launch's rejection sampling reads. Off: the greedy row and one logprobs block, as before.

use super::*;
use crate::decode40::decode_native_kv::{args, Handle, Module, NativeDecodeKv};
use crate::decode40::decode_native_sampler::{DraftRowParams, RowParams};
use crate::decode40::dspark_reject::{reject_sampling, DraftPool};
use crate::graphprobe::{ReplayGraph, TorchModelOwner};
use crate::layer0::{R11_DRAFT_FIRST_LAYER, R11_DRAFT_ROWS};
use core::ffi::c_void;
use std::collections::BTreeMap;
use std::ptr::from_mut;

/// `dspark_block_size`: draft tokens per request and rows per request in the draft forward.
pub(in crate::decode40) const BLOCK: usize = 5;
/// Requests per draft forward (the verify engine's slots).
pub(in crate::decode40) const REQUESTS: usize = R11_DRAFT_ROWS / BLOCK;
const ROWS: usize = R11_DRAFT_ROWS;
const DRAFT_LAYERS: usize = dspark_feature::FEATURE_LAYERS;
/// `dspark_noise_token_id`.
const NOISE_TOKEN: usize = 128_799;
/// DeepInfer's draft placeholder before a request's first draft step (`vocab_size - 1`).
pub(in crate::decode40) const PLACEHOLDER_DRAFT: usize = 129_279;
/// `dspark_markov_rank`.
const MARKOV_RANK: usize = 256;
/// `fused_sample.py`: `_MTP_SEED_OFFSET`.
const MTP_SEED_OFFSET: i32 = 1_000_000_007;
/// `round_up(window_size + dflash_block_size, 64)`, baked into the pinned D0 instance.
const KV_INDEX_WIDTH: usize = 192;
const WINDOW: usize = 128;
/// Draft positions reach `acc + 5`, up to three past the last context position of a request
/// that has not finished; the draft-owned RoPE table covers them.
const ROPE_SLACK: usize = 8;

const GET_INPUT_ENV: &str = "DS41F_R11_NATIVE_DFLASH_GET_INPUT_DIR";
const GET_INPUT_SHA: &str = "2d38e91e734324e8d46f580cdfc2d964c31656b016176a14827bcaedcd3fb719";
const GATHER_ENV: &str = "DS41F_R11_NATIVE_GATHER_512B_DIR";
const GATHER_SHA: &str = "f69f64392ff17a43df4b648608018f8206c803e41f2291fb1000cedc0c9bd407";
const MARKOV_ENV: &str = "DS41F_R11_NATIVE_MARKOV_32_DIR";
const MARKOV_SHA: &str = "04806e34c4592cf3fdd3d75d5fda4a14c4a85ec0eb737032723ff38749d2df9a";
const MARKOV_BYTES: usize = 39_360;
const TRACE_ENV: &str = "DS41F_R11_DSPARK_DRAFT_TRACE";
/// Draft steps traced per rank under `DS41F_R11_DSPARK_DRAFT_TRACE=1`.
const TRACE_STEPS: u64 = 6;

/// One request's draft input after its verify step.
#[derive(Clone, Copy, Debug)]
pub(in crate::decode40) struct DraftRequest {
    pub slot: usize,
    /// Position of the request's first verify row (its committed position before the step).
    pub position: usize,
    /// Accepted drafts of that verify step (`last_valid_offset`).
    pub accepted: usize,
    /// The bonus token, emitted at `position + accepted + 1`.
    pub golden: usize,
    pub seed: u64,
    /// The request's sampling parameters: the draft samples at them with
    /// `DS41F_DSPARK_REJECT_SAMPLING=1` (otherwise the draft is greedy and they are unused).
    pub params: RowParams,
}

/// The host side of D0, D1 and D4: per-request kernel inputs in DeepInfer's layout.
#[derive(Debug, PartialEq)]
struct DraftInputs {
    ftp: Vec<i32>,
    last_valid_offset: Vec<i32>,
    positions: Vec<i32>,
    slots: Vec<i32>,
    golden: Vec<i32>,
    /// `[BLOCK, REQUESTS]` sampler positions (`sample_positions_table`).
    sample_positions: Vec<i32>,
    seeds: Vec<u64>,
    /// `[REQUESTS * BLOCK]` draft input tokens.
    ids: Vec<usize>,
    /// The requests' sampling parameters, greedy for padding (read only with sampled drafts).
    row_params: Vec<RowParams>,
}

/// `DS41F_R11_DRAFT_BUCKETS=1`: the draft runs the smallest DeepInfer batch-size
/// bucket (1, 2, 4, 8, 16, 24, 32 requests) that holds its requests, `bucket * BLOCK` rows,
/// instead of always 32 requests. Off: always 32. The draft MegaMoE session keeps its
/// 160-token capacity, so its collective config is the same on every rank.
fn draft_bucket(requests: usize) -> usize {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var("DS41F_R11_DRAFT_BUCKETS").as_deref() == Ok("1")) {
        return REQUESTS;
    }
    [1, 2, 4, 8, 16, 24, 32].into_iter().find(|&bucket| bucket >= requests.max(1)).unwrap_or(REQUESTS)
}

fn draft_inputs(
    requests: &[DraftRequest],
    ring: usize,
    base: impl Fn(usize) -> Result<usize, String>,
    rope_rows: usize,
    bucket: usize,
) -> Result<DraftInputs, String> {
    if requests.len() > bucket || bucket > REQUESTS {
        return Err(format!("A draft forward serves at most {bucket} requests"));
    }
    let mut inputs = DraftInputs {
        ftp: vec![-1; bucket],
        last_valid_offset: vec![0; bucket],
        positions: vec![0; bucket],
        slots: vec![0; bucket],
        golden: vec![0; bucket],
        sample_positions: vec![1; BLOCK * bucket],
        seeds: vec![0; bucket],
        ids: vec![NOISE_TOKEN; bucket * BLOCK],
        row_params: vec![RowParams::GREEDY; bucket],
    };
    let mut seen = BTreeSet::new();
    for (r, request) in requests.iter().enumerate() {
        let accepted_position = request.position + request.accepted;
        if !seen.insert(request.slot) || request.accepted >= BLOCK + 1 || request.golden >= PLACEHOLDER_DRAFT + 1
            || accepted_position + BLOCK + 2 > rope_rows || accepted_position + BLOCK + 2 > i32::MAX as usize
        {
            return Err("Draft request is outside the draft geometry".into());
        }
        inputs.ftp[r] = r as i32;
        inputs.last_valid_offset[r] = request.accepted as i32;
        inputs.positions[r] = request.position as i32;
        inputs.slots[r] = (base(request.slot)? + request.position % ring) as i32;
        inputs.golden[r] = request.golden as i32;
        inputs.seeds[r] = request.seed;
        inputs.row_params[r] = request.params;
        inputs.ids[r * BLOCK] = request.golden;
        // `arange(1, nextn + 1) + (seqlen_k - seqlen_q + 1) + last_valid_offset`
        // (`dflash.py:259-263`, `prepare_sample.cpp:206`), with seqlen_k - seqlen_q = P.
        for step in 0..BLOCK {
            inputs.sample_positions[step * bucket + r] = (accepted_position + 2 + step) as i32;
        }
    }
    for r in requests.len()..bucket {
        inputs.ids[r * BLOCK] = 0;
    }
    Ok(inputs)
}

/// The three D0/D4 TileLang launch grids (host_kernel.cu of ad6d897a / aa50de32).
fn get_input_grid(bucket: usize) -> [u32; 3] {
    [bucket as u32, BLOCK as u32, 1]
}

fn gather_grid(rows: usize) -> [u32; 3] {
    [rows.div_ceil(32) as u32, 1, 1]
}

fn i32_le(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

fn trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(TRACE_ENV).as_deref() == Ok("1"))
}

/// Replay the draft walk as a graph per bucket (`DS41F_R11_DRAFT_GRAPH=1`).
fn draft_graph_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R11_DRAFT_GRAPH").as_deref() == Ok("1"))
}

/// A draft step whose device work is enqueued and whose drafts are not yet
/// read back (`DS41F_R11_DEFER_DRAFT_READ=1` lets the host run the next step's votes and
/// plan meanwhile, as DeepInfer's zero-overhead scheduling overlaps host and device).
pub(in crate::decode40) struct PendingDraft {
    bucket: usize,
    requests: usize,
    replayed: bool,
    inputs: DraftInputs,
}

/// `DS41F_HOSTGAP_DRAFT_ONE_UPLOAD` (default on): the draft step's eight per-step inputs are
/// views of one device block, filled by one staged copy of its host image, instead of eight
/// buffers filled by eight copies. `0`: the eight buffers and copies.
pub(in crate::decode40) const DRAFT_ONE_UPLOAD_ENV: &str = "DS41F_HOSTGAP_DRAFT_ONE_UPLOAD";

pub(in crate::decode40) fn draft_one_upload() -> Result<bool, String> {
    static VALUE: std::sync::OnceLock<Result<bool, String>> = std::sync::OnceLock::new();
    VALUE.get_or_init(|| super::env_switch_default_on(DRAFT_ONE_UPLOAD_ENV)).clone()
}

/// The per-step inputs in the order `upload_inputs` copies them: ftp, last_valid_offset,
/// positions, slots, D1's token IDs, golden, sample positions, seeds. Their capacities in bytes
/// are the eight buffers' sizes.
const INPUTS: usize = 8;
const INPUT_CAPACITY: [usize; INPUTS] =
    [REQUESTS * 4, REQUESTS * 4, REQUESTS * 4, REQUESTS * 4, ROWS * 4, REQUESTS * 4, BLOCK * REQUESTS * 4, REQUESTS * 8];
/// Each input of the one-upload block starts on a 256-byte boundary, the alignment its own
/// allocation had.
const INPUT_ALIGN: usize = 256;
const INPUT_OFFSETS: [usize; INPUTS] = input_offsets();
const INPUT_BLOCK_BYTES: usize = align_input(INPUT_OFFSETS[INPUTS - 1] + INPUT_CAPACITY[INPUTS - 1]);

const fn align_input(bytes: usize) -> usize {
    bytes.div_ceil(INPUT_ALIGN) * INPUT_ALIGN
}

const fn input_offsets() -> [usize; INPUTS] {
    let mut offsets = [0; INPUTS];
    let mut index = 1;
    while index < INPUTS {
        offsets[index] = align_input(offsets[index - 1] + INPUT_CAPACITY[index - 1]);
        index += 1;
    }
    offsets
}

/// Sampled drafts (`DS41F_DSPARK_REJECT_SAMPLING=1`): the draft sampler's per-request
/// temperature (F32), top-p (F32) and top-k (I32), each an array of `REQUESTS` at a 256-byte
/// boundary of one more block, filled by one more staged copy before the walk. The input block
/// above keeps its layout.
const ROW_PARAMS: usize = 3;
const ROW_PARAM_CAPACITY: usize = REQUESTS * 4;
const ROW_PARAM_OFFSETS: [usize; ROW_PARAMS] = [0, align_input(ROW_PARAM_CAPACITY), 2 * align_input(ROW_PARAM_CAPACITY)];
const ROW_PARAM_BLOCK_BYTES: usize = align_input(ROW_PARAM_OFFSETS[ROW_PARAMS - 1] + ROW_PARAM_CAPACITY);

/// The host image of the row-parameter block: one entry per request, greedy past them.
fn row_param_image(params: &[RowParams]) -> Result<Vec<u8>, String> {
    if params.len() > REQUESTS {
        return Err("Draft row parameters exceed the draft's requests".into());
    }
    let mut image = vec![0u8; ROW_PARAM_BLOCK_BYTES];
    let rows = params.iter().copied().chain(std::iter::repeat(RowParams::GREEDY)).take(REQUESTS);
    for (r, row) in rows.enumerate() {
        let words = [row.temperature.to_le_bytes(), row.top_p.to_le_bytes(), row.top_k.to_le_bytes()];
        for (offset, word) in ROW_PARAM_OFFSETS.iter().zip(words) {
            image[offset + r * 4..offset + r * 4 + 4].copy_from_slice(&word);
        }
    }
    Ok(image)
}

/// One step's input bytes, in `INPUTS` order (`ids`: D1's token IDs, checked by the caller).
fn input_bytes(inputs: &DraftInputs, ids: &[i32]) -> [Vec<u8>; INPUTS] {
    [
        i32_le(&inputs.ftp),
        i32_le(&inputs.last_valid_offset),
        i32_le(&inputs.positions),
        i32_le(&inputs.slots),
        i32_le(ids),
        i32_le(&inputs.golden),
        i32_le(&inputs.sample_positions),
        inputs.seeds.iter().flat_map(|seed| seed.to_le_bytes()).collect(),
    ]
}

/// Write one step's inputs into the host image of the one-upload block: each input's bytes at
/// its offset. The rest of an input's capacity keeps what earlier steps wrote there, as the
/// input's own buffer keeps it when a smaller bucket uploads a shorter prefix, so the block
/// holds the bytes the eight buffers would hold.
fn stage_inputs(image: &mut [u8], bytes: &[Vec<u8>; INPUTS]) -> Result<(), String> {
    if image.len() != INPUT_BLOCK_BYTES {
        return Err("The draft input image does not match the input block".into());
    }
    for (index, bytes) in bytes.iter().enumerate() {
        if bytes.len() > INPUT_CAPACITY[index] {
            return Err(format!("Draft input {index} holds {} bytes, more than its {}", bytes.len(), INPUT_CAPACITY[index]));
        }
        image[INPUT_OFFSETS[index]..INPUT_OFFSETS[index] + bytes.len()].copy_from_slice(bytes);
    }
    Ok(())
}

/// Read a step's drafts back at the next dispatch instead of right after the
/// launch (`DS41F_R11_DEFER_DRAFT_READ=1`). Off: the readback follows the launch.
pub(in crate::decode40) fn defer_draft_read() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R11_DEFER_DRAFT_READ").as_deref() == Ok("1"))
}

/// One bucket's draft graph.
struct DraftGraph {
    // Destroy the graph before the buffers it writes.
    replay: Option<ReplayGraph>,
    /// The captured walk's outputs and intermediates; their blocks stay owned while the
    /// graph lives (a released block could be handed to another owner).
    captured: Option<Scratch>,
    warm_owner: Option<TorchModelOwner>,
    /// A private allocation workspace: its slots are sized by this bucket alone, and
    /// the blocks its warm walk releases come back to its capture.
    workspace: u64,
    copy_plan: Vec<(usize, usize, u64)>,
    replays: u64,
}

impl DraftGraph {
    fn new() -> Self {
        Self {
            replay: None,
            captured: None,
            warm_owner: None,
            workspace: super::decode_batch_graph::next_workspace(),
            copy_plan: Vec::new(),
            replays: 0,
        }
    }
}

/// The rank's draft-forward device state: the pinned kernels, the draft-owned RoPE table
/// and every activation at its fixed address (the draft graph binds them).
pub(super) struct DsparkDraft {
    geo: Geo,
    /// The draft forward's own allocation workspace (decbuf roles, position table).
    workspace: u64,
    get_input_module: Module,
    get_input_fn: Handle,
    gather_module: Module,
    gather_fn: Handle,
    markov: layer0::PinnedHeadGemm,
    rope: Buffer,
    rope_rows: usize,
    markov_embed: Buffer,
    markov_head: Buffer,
    ftp: Buffer,
    last_valid_offset: Buffer,
    in_positions: Buffer,
    in_slots: Buffer,
    newx_slots: Buffer,
    positions: Buffer,
    input_ids: Buffer,
    valid: Buffer,
    force_random: Buffer,
    kv_index: Buffer,
    residual: Buffer,
    golden: Buffer,
    sample_positions: Buffer,
    seeds: Buffer,
    tokens: Buffer,
    markov_rows: Buffer,
    logits: Buffer,
    lse: Buffer,
    logprobs: Buffer,
    /// D1's token IDs (`[golden, noise x 4]` per request), uploaded with the other inputs.
    embed_ids: Buffer,
    /// Sampled drafts: the row-parameter block (`ROW_PARAM_OFFSETS`); `logprobs` then holds
    /// `[BLOCK * REQUESTS, vocab]`, draft step `j` of request `r` at row `j * bucket + r`.
    row_params: Option<Buffer>,
    /// Draft launches so far (every launch, placeholder ones too), and with sampled drafts
    /// the logprobs pool of the last one.
    generation: u64,
    pool: Option<DraftPool>,
    /// `DS41F_HOSTGAP_DRAFT_ONE_UPLOAD`: the device block the eight input buffers above are views
    /// of (`INPUT_OFFSETS`), and its host image, kept between steps.
    input_block: Option<(Buffer, Vec<u8>)>,
    /// The captured draft graphs, by bucket.
    graphs: BTreeMap<usize, DraftGraph>,
    steps: u64,
}

impl DsparkDraft {
    fn load(main: &Geo, weights: &mut Weights, max_context: usize) -> Result<Self, String> {
        let geo = layer0::r11_draft_geo(main);
        if geo.vocab != PLACEHOLDER_DRAFT + 1 || geo.hidden != 5120 || geo.window != WINDOW {
            return Err("The DSpark draft requires the DSV41F vocabulary, hidden size and window".into());
        }
        let get_input_module = Module::load(GET_INPUT_ENV, GET_INPUT_SHA)?;
        let get_input_fn = get_input_module.function(c"_get_fused_dflash_get_input_kernel")?;
        let gather_module = Module::load(GATHER_ENV, GATHER_SHA)?;
        let gather_fn = gather_module.function(c"_gather_kernel")?;
        let markov = layer0::PinnedHeadGemm::load(MARKOV_ENV, MARKOV_SHA, MARKOV_BYTES, REQUESTS)?;
        let variant = main.rope_variant(R11_DRAFT_FIRST_LAYER);
        if (1..DRAFT_LAYERS).any(|layer| main.rope_variant(R11_DRAFT_FIRST_LAYER + layer) != variant) {
            return Err("DSpark draft layers require one RoPE variant".into());
        }
        let rope_rows = max_context + ROPE_SLACK;
        let rope = layer0::r11_owned_rope_table(variant, rope_rows)?;
        let last = R11_DRAFT_FIRST_LAYER + DRAFT_LAYERS - 1;
        let markov_embed = weights.resident_tensor(&format!("layers.{last}.markov_head.embed.weight"),
            &[geo.vocab, MARKOV_RANK], dtype::BF16)?
            .ok_or("The DSpark draft requires the resident markov_head.embed")?;
        let markov_head = weights.resident_tensor(&format!("layers.{last}.markov_head.head.weight"),
            &[geo.vocab, MARKOV_RANK], dtype::BF16)?
            .ok_or("The DSpark draft requires the resident markov_head.head")?;
        let i32s = |n: usize| Buffer::zeros(&[n], dtype::I32);
        // One upload: the inputs are I32 views of one block at their offsets (the seeds' view is
        // read as bytes); otherwise each is its own buffer, allocated where it always was.
        let block = draft_one_upload()?.then(|| Buffer::zeros(&[INPUT_BLOCK_BYTES / 4], dtype::I32));
        let input = |index: usize, own: &dyn Fn() -> Buffer| match &block {
            Some(block) => Buffer::reinterpreted_at(block, INPUT_OFFSETS[index], &[INPUT_CAPACITY[index] / 4], &[1]),
            None => own(),
        };
        Ok(Self {
            get_input_module,
            get_input_fn,
            gather_module,
            gather_fn,
            markov,
            rope,
            rope_rows,
            markov_embed,
            markov_head,
            ftp: input(0, &|| i32s(REQUESTS)),
            last_valid_offset: input(1, &|| i32s(REQUESTS)),
            in_positions: input(2, &|| i32s(REQUESTS)),
            in_slots: input(3, &|| i32s(REQUESTS)),
            newx_slots: i32s(ROWS),
            positions: i32s(ROWS),
            input_ids: i32s(ROWS),
            valid: Buffer::zeros(&[ROWS, 1], dtype::U8),
            force_random: Buffer::zeros(&[ROWS, 1], dtype::U8),
            kv_index: Buffer::zeros(&[ROWS, KV_INDEX_WIDTH], dtype::I32),
            residual: Buffer::zeros(&[ROWS, geo.hidden], dtype::BF16),
            golden: input(5, &|| i32s(REQUESTS)),
            sample_positions: input(6, &|| i32s(BLOCK * REQUESTS)),
            // The sampler reads aligned uint64_t seeds.
            seeds: input(7, &|| Buffer::zeros(&[REQUESTS, size_of::<u64>()], dtype::U8)),
            tokens: i32s(BLOCK * REQUESTS),
            markov_rows: Buffer::zeros(&[REQUESTS, MARKOV_RANK], dtype::BF16),
            logits: Buffer::zeros(&[ROWS, geo.vocab], dtype::F32),
            lse: Buffer::zeros(&[REQUESTS, 2], dtype::F32),
            logprobs: Buffer::zeros(&[if reject_sampling() { BLOCK * REQUESTS } else { REQUESTS }, geo.vocab], dtype::F32),
            embed_ids: input(4, &|| i32s(ROWS)),
            row_params: reject_sampling().then(|| Buffer::zeros(&[ROW_PARAM_BLOCK_BYTES / 4], dtype::I32)),
            generation: 0,
            pool: None,
            // The device block starts zeroed, as the eight buffers do.
            input_block: block.map(|block| (block, vec![0; INPUT_BLOCK_BYTES])),
            graphs: BTreeMap::new(),
            geo,
            workspace: super::decode_batch_graph::next_workspace(),
            steps: 0,
        })
    }

    /// Every per-step input of D0, D1 and D4, as stream-ordered staged copies ahead of the
    /// device walk (which then issues no host copy, eager or replayed): one copy of the input
    /// block (`DS41F_HOSTGAP_DRAFT_ONE_UPLOAD`, default), or one per input buffer.
    fn upload_inputs(&mut self, inputs: &DraftInputs) -> Result<(), String> {
        let ids = inputs.ids.iter().map(|&id| i32::try_from(id).ok().filter(|_| id < self.geo.vocab))
            .collect::<Option<Vec<i32>>>().ok_or("Draft input token is outside the vocabulary")?;
        if let Some(block) = self.row_params.as_mut() {
            let image = row_param_image(&inputs.row_params)?;
            let _copies = crate::copystage::StepRegion::begin();
            block.upload_at(0, &image)?;
        }
        if let Some((block, image)) = self.input_block.as_mut() {
            // One copy of the whole block: each input's bytes, and what the rest held already.
            stage_inputs(image, &input_bytes(inputs, &ids))?;
            let _copies = crate::copystage::StepRegion::begin();
            return block.upload_at(0, image);
        }
        let seeds: Vec<u8> = inputs.seeds.iter().flat_map(|seed| seed.to_le_bytes()).collect();
        let _copies = crate::copystage::StepRegion::begin();
        self.ftp.upload_at(0, &i32_le(&inputs.ftp))?;
        self.last_valid_offset.upload_at(0, &i32_le(&inputs.last_valid_offset))?;
        self.in_positions.upload_at(0, &i32_le(&inputs.positions))?;
        self.in_slots.upload_at(0, &i32_le(&inputs.slots))?;
        self.embed_ids.upload_at(0, &i32_le(&ids))?;
        self.golden.upload_at(0, &i32_le(&inputs.golden))?;
        self.sample_positions.upload_at(0, &i32_le(&inputs.sample_positions))?;
        self.seeds.upload_at(0, &seeds)
    }

    /// D0: the pinned `get_fused_dflash_get_input` over this step's request inputs.
    fn metadata(&self, bucket: usize) -> Result<(), String> {
        let mut ftp = self.ftp.tensor.data;
        let mut gate_force_random_out = self.force_random.tensor.data;
        let mut input_ids_out = self.input_ids.tensor.data;
        let mut kv_index_out = self.kv_index.tensor.data;
        let mut last_valid_offset = self.last_valid_offset.tensor.data;
        let mut newx_slot_mapping_out = self.newx_slots.tensor.data;
        let mut positions = self.in_positions.tensor.data;
        let mut positions_out = self.positions.tensor.data;
        let mut slot_mapping_swa = self.in_slots.tensor.data;
        let mut valid_token_mask_out = self.valid.tensor.data;
        let mut dflash_block_size = BLOCK as i32;
        let mut kv_index_out_shape0 = (bucket * BLOCK) as i32;
        let mut kv_len = (WINDOW + BLOCK) as i32;
        let mut real_cnt = bucket as i32;
        let mut total_q = bucket as i32;
        let mut window_size = WINDOW as i32;
        self.get_input_module.launch_grid(
            self.get_input_fn, get_input_grid(bucket), 32, 0,
            &mut args![
                ftp, gate_force_random_out, input_ids_out, kv_index_out, last_valid_offset,
                newx_slot_mapping_out, positions, positions_out, slot_mapping_swa,
                valid_token_mask_out, dflash_block_size, kv_index_out_shape0, kv_len, real_cnt,
                total_q, window_size,
            ],
            "DSpark get_fused_dflash_get_input",
        )
    }

    /// D2: the three DFlash layers through the step table (logical layers 40..42).
    #[allow(clippy::too_many_arguments)]
    fn layers(
        &self,
        topo: &Topology,
        rings: &[SwaCache],
        native: &NativeDecodeKv,
        weights: &mut Weights,
        ids: &[usize],
        n: usize,
    ) -> Result<Scratch, String> {
        let geo = &self.geo;
        let residual = Buffer::prefix(&self.residual, &[n, geo.hidden]);
        let positions = Buffer::prefix(&self.positions, &[n]);
        let newx_slots = Buffer::prefix(&self.newx_slots, &[n]);
        if rings.len() != DRAFT_LAYERS || topo.layers != R11_DRAFT_FIRST_LAYER {
            return Err("The DSpark draft requires three draft rings after the 40 main layers".into());
        }
        let mut scratch = Scratch::default();
        // Padding requests route nowhere (DeepInfer passes `valid_token_mask` to the gate).
        scratch.insert("moe_valid_tokens", Buffer::prefix(&self.valid, &[n, 1]));
        let native_mhc = super::super::native_mhc_decode::admit(false)?;
        let mut walk = native_mhc.then(|| model40::mhc_boundary::Walk::decode(DRAFT_LAYERS));
        let no_taps = Taps::default();
        let mut shares = ShareCache::new(Vec::new(), Vec::new());
        let scopes = layer0::LayerScopes::default();
        for (index, ring) in rings.iter().enumerate() {
            let layer = R11_DRAFT_FIRST_LAYER + index;
            weights.set_layer(layer);
            let plan = match &mut walk {
                Some(walk) => walk.begin(index, false, false)?,
                None => model40::mhc_boundary::Plan { native_input: false, defer_tail: false },
            };
            if plan.native_input {
                layer0::mega_mhc_attn_execute(geo, n, weights, &mut scratch, false)
                    .map_err(|error| format!("DSpark draft layer {layer} mega mHC: {error}"))?;
            }
            // The first draft layer is a model's first layer (`s1_expand`, the shifted HC's
            // identity pre-mix `s2d`); the others start from the previous layer's trunk.
            for step in model40::layer_steps(usize::from(index != 0), &scopes) {
                let result = match step.id {
                    "s0_input" => Ok(()),
                    "s19_tail_post_mix" if plan.defer_tail => Ok(()),
                    "s2a_hc_prenorm" | "s2b_hc_mix_reduce" | "s2c_hc_split_sinkhorn" if plan.native_input => Ok(()),
                    // `forward_drafts`: the block keys go to the draft positions' ring slots.
                    "s7_kv_norm_rope" => layer0::scratch_get(&scratch, "kv_proj").and_then(|kv| {
                        let norm = weights.kv_norm_weight()?;
                        native.store_swa(ring, kv, &norm, &self.rope, &positions, &newx_slots)
                    }),
                    // `decode_mla_mqa_sparse(..., dflash_kv_index, key_cache_extra=None)`.
                    "s11_attention" => self.attention(weights, &mut scratch, ring, n),
                    _ => model40::execute_row(
                        step, geo, n, ids, weights, &no_taps,
                        (step.id == "s1_expand").then_some(layer0::ResidualRows::Staged(&residual)),
                        &mut scratch, &mut shares, false, Handoff::Scratch,
                    ).map(|_| ()),
                };
                result.map_err(|error| format!("DSpark draft layer {layer} {}: {error}", step.id))?;
            }
            if let Some(walk) = &mut walk {
                walk.finish(index)?;
            }
            if index + 1 < DRAFT_LAYERS && !plan.defer_tail {
                model40::hand_off(&mut scratch)?;
            }
        }
        if let Some(walk) = &walk {
            walk.complete()?;
        }
        Ok(scratch)
    }

    fn attention(&self, weights: &mut Weights, scratch: &mut Scratch, ring: &SwaCache, n: usize) -> Result<(), String> {
        let geo = &self.geo;
        let sink = resident(weights, "layers.0.attn.attn_sink", &[geo.heads], dtype::F32)?;
        let q = layer0::scratch_get(scratch, "q_b_permuted")?;
        let positions = Buffer::prefix(&self.positions, &[n]);
        let (fp8, sf, lse) = layer0::mla_decode_call_permuted_with_lse(
            geo, n, ring, q, Buffer::prefix(&self.kv_index, &[n, KV_INDEX_WIDTH]), &sink, &positions,
            &self.rope, self.rope_rows, None, true, false,
        )?;
        scratch.insert("context_fp8", fp8);
        scratch.insert("context_sf", sf);
        scratch.insert("context_lse", lse);
        Ok(())
    }

    /// D4: five sequential Markov-corrected samples.
    fn sample(&self, sampler: &NativeSampler, bucket: usize) -> Result<(), String> {
        let vocab = self.geo.vocab;
        let markov_rows = Buffer::prefix(&self.markov_rows, &[bucket, MARKOV_RANK]);
        let row_bytes = vocab * size_of::<f32>();
        // Sampled drafts: each request's parameters, and each step's logprobs in its own rows.
        let params = self.row_params.as_ref().map(|block| {
            let at = |index: usize| block.tensor.data.cast::<u8>().wrapping_add(ROW_PARAM_OFFSETS[index]).cast::<c_void>();
            DraftRowParams { temperatures: at(0), top_ps: at(1), top_ks: at(2) }
        });
        for step in 0..BLOCK {
            // `markov_w1(draft_token_ids)`: the golden token, then the previous step's draft.
            let mut index = if step == 0 {
                self.golden.tensor.data
            } else {
                self.tokens.tensor.data.cast::<u8>().wrapping_add((step - 1) * bucket * 4).cast::<c_void>()
            };
            let mut x = self.markov_embed.tensor.data;
            let mut y = self.markov_rows.tensor.data;
            let mut m = bucket as i32;
            let mut rows = vocab as i32;
            self.gather_module.launch_grid(
                self.gather_fn, gather_grid(bucket), 256, 0,
                &mut args![index, x, y, m, rows],
                "DSpark markov gather",
            )?;
            // `markov_w2(w1, out_acc=logits[step::5])`.
            let logits = self.logits.tensor.data.cast::<u8>().wrapping_add(step * row_bytes).cast::<c_void>();
            let mut rows_view = self.logits.view(&[bucket, vocab], &[(BLOCK * vocab) as i64, 1]);
            rows_view.data = logits;
            self.markov.launch(&markov_rows, &self.markov_head, &rows_view)
                .map_err(|error| format!("DSpark markov step {step}: {error}"))?;
            let positions = Buffer::reinterpreted_at(&self.sample_positions, step * bucket * 4, &[bucket], &[1]);
            let tokens = self.tokens.tensor.data.cast::<u8>().wrapping_add(step * bucket * 4).cast::<c_void>();
            let logprobs_row = if params.is_some() { step * bucket } else { 0 };
            sampler.launch_rows_strided(logits, BLOCK * vocab, bucket, &positions, &self.seeds,
                MTP_SEED_OFFSET, tokens, &self.lse, &self.logprobs, logprobs_row, params)
                .map_err(|error| format!("DSpark draft sample step {step}: {error}"))?;
        }
        Ok(())
    }

    /// The step's one host barrier: the `[BLOCK, bucket]` drafts.
    fn read_drafts(&self, bucket: usize) -> Result<Vec<[usize; BLOCK]>, String> {
        let vocab = self.geo.vocab;
        let bytes = self.tokens.download()?;
        let tokens: Vec<i32> = bytes.chunks_exact(4).map(|word| i32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect();
        let mut drafts = Vec::with_capacity(bucket);
        for r in 0..bucket {
            let mut draft = [0usize; BLOCK];
            for (step, token) in draft.iter_mut().enumerate() {
                let value = tokens[step * bucket + r];
                *token = usize::try_from(value).ok().filter(|&token| token < vocab)
                    .ok_or_else(|| format!("DSpark draft sampler returned invalid token {value}"))?;
            }
            drafts.push(draft);
        }
        Ok(drafts)
    }

    /// `DS41F_R11_DSPARK_DRAFT_TRACE=1`: the first draft steps' inputs, metadata and outputs,
    /// for a later comparison with a DeepInfer dump.
    fn trace(&self, inputs: &DraftInputs, requests: usize, drafts: &[[usize; BLOCK]]) -> Result<(), String> {
        let read_i32 = |buffer: &Buffer| -> Result<Vec<i32>, String> {
            Ok(buffer.download()?.chunks_exact(4).map(|w| i32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect())
        };
        let positions = read_i32(&self.positions)?;
        let slots = read_i32(&self.newx_slots)?;
        let index = read_i32(&self.kv_index)?;
        let live = |row: usize| index[row * KV_INDEX_WIDTH..(row + 1) * KV_INDEX_WIDTH].iter().filter(|&&v| v >= 0).count();
        let logits = Buffer::reinterpreted_at(&self.logits, 0, &[BLOCK, self.geo.vocab], &[self.geo.vocab as i64, 1]).download()?;
        eprintln!(
            "DS41F_R11_DSPARK_DRAFT_TRACE step={} requests={requests} ftp0={} pos_in0={} lvo0={} golden0={} \
             positions0={:?} slots0={:?} kv_live0={} kv_first0={:?} logits0_sha={} drafts0={:?} drafts_last={:?}",
            self.steps, inputs.ftp[0], inputs.positions[0], inputs.last_valid_offset[0], inputs.golden[0],
            &positions[..BLOCK], &slots[..BLOCK], live(0), &index[..4],
            &crate::tapio::sha256_hex(&logits)[..16], drafts.first(), drafts.get(requests.saturating_sub(1)),
        );
        Ok(())
    }
}

impl NativeDecodeBatch {
    /// One eager DSpark draft step over `requests` (at most 32, the rest
    /// padding), after their verify step. Every EP rank runs exactly one per decode step,
    /// with an empty request list when it has no live rows: the draft MoE is three
    /// collectives. Returns the five drafts of each request, in request order.
    /// Allocates the draft's persistent state once. Called from the first prefill or decode
    /// forward of a draft-mode engine, before any decode graph warms: these allocations
    /// live forever in the shared size-class pool, and made later than a graph's warm walk
    /// they take the blocks its capture expects to reuse (CUDA error 900 inside the capture,
    /// seen in two device runs).
    pub(in crate::decode40) fn ensure_draft_state(&mut self, geo: &Geo, weights: &mut Weights) -> Result<(), String> {
        if self.draft.is_some() || self.draft_swa.len() != DRAFT_LAYERS {
            return Ok(());
        }
        if cudamem::capture_active() {
            return Err("DSpark draft state must be allocated outside graph capture".into());
        }
        let state = crate::allocpool::in_graph_workspace(0, || {
            crate::allocpool::outside_slots(|| DsparkDraft::load(geo, weights, self.max_context))
        })?;
        eprintln!(
            "DS41F_R11_DSPARK_DRAFT_READY rows={ROWS} experts={} topk={} get_input_sha={} gather_sha={} markov_sha={} rope_rows={}",
            state.geo.n_routed, state.geo.topk, &GET_INPUT_SHA[..12], &GATHER_SHA[..12], &MARKOV_SHA[..12],
            state.rope_rows,
        );
        self.draft = Some(Box::new(state));
        Ok(())
    }

    pub(in crate::decode40) fn step_draft(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        sampler: &NativeSampler,
        requests: &[DraftRequest],
    ) -> Result<Vec<[usize; BLOCK]>, String> {
        self.launch_draft(geo, topo, weights, sampler, requests)?;
        self.finish_draft()
    }

    /// Enqueue one draft step; `finish_draft` reads its drafts back. No other
    /// dispatch of this engine may run in between (`draft_pending` guards it).
    pub(in crate::decode40) fn launch_draft(
        &mut self,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        sampler: &NativeSampler,
        requests: &[DraftRequest],
    ) -> Result<(), String> {
        if self.failed || self.historical.is_some() || self.draft_swa.len() != DRAFT_LAYERS
            || first_diff::enabled() || cudamem::capture_active() || self.draft_pending.is_some()
        {
            return Err("DSpark drafts require the eager draft-ring decode owner and no pending draft".into());
        }
        for request in requests {
            let committed = self.positions.get(request.slot).copied().flatten()
                .ok_or("DSpark draft request has no live slot")?;
            if committed != request.position + request.accepted + 1 {
                return Err("DSpark draft request does not follow its committed verify step".into());
            }
        }
        self.ensure_draft_state(geo, weights)?;
        let mut draft = self.draft.take().expect("the draft state was just bound");
        let swa_geo = self.swa_geo.clone();
        let result = crate::allocpool::in_graph_workspace(draft.workspace, || {
            // One outer step scope: every transient allocation of the draft step takes this
            // workspace's slots. Outside a step they would come from the shared size-class
            // pool and could hold the block the verify graph's capture reuses from its warm
            // walk (a cudaMalloc inside the capture fails with CUDA error 900; seen
            // at layer0 ue8m0_sf_i32_to_f32_device [192, 160]).
            let _scope = crate::allocpool::enter_step("r11_dspark_draft");
            draft.launch(geo, topo, weights, sampler, requests, &self.draft_swa,
                self.native_kv.as_ref().ok_or("DSpark drafts require the native decode KV store")?, &swa_geo,
                self.verify_rank)
        });
        self.draft = Some(draft);
        match result {
            Ok(pending) => {
                self.draft_pending = Some(pending);
                Ok(())
            }
            Err(error) => {
                self.failed = true;
                Err(error)
            }
        }
    }

    /// The drafts of the launched step, or `None` when none is pending.
    pub(in crate::decode40) fn finish_draft(&mut self) -> Result<Vec<[usize; BLOCK]>, String> {
        let pending = self.draft_pending.take().ok_or("No DSpark draft step is pending")?;
        let draft = self.draft.as_mut().ok_or("DSpark draft state is missing")?;
        let result = draft.complete(pending);
        if result.is_err() {
            self.failed = true;
        }
        result
    }

    pub(in crate::decode40) fn draft_pending(&self) -> bool {
        self.draft_pending.is_some()
    }

    /// Sampled drafts (`DS41F_DSPARK_REJECT_SAMPLING=1`): the logprobs pool of the last draft
    /// launch; `None` with the switch off or before the first launch.
    pub(in crate::decode40) fn draft_pool(&self) -> Option<DraftPool> {
        self.draft.as_ref().and_then(|draft| draft.pool)
    }
}

impl DsparkDraft {
    /// Everything up to the drafts' readback: the uploads and the device walk (a replay is
    /// only launched). `complete` reads the drafts back.
    #[allow(clippy::too_many_arguments)]
    fn launch(
        &mut self,
        main: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        sampler: &NativeSampler,
        requests: &[DraftRequest],
        rings: &[SwaCache],
        native: &NativeDecodeKv,
        swa_geo: &SwaGeometry,
        rank: Option<i32>,
    ) -> Result<PendingDraft, String> {
        let bucket = draft_bucket(requests.len());
        let inputs = draft_inputs(requests, swa_geo.ring,
            |slot| Ok(super::resident_graph::swa_seed_state_slot(swa_geo, slot)? * swa_geo.ring), self.rope_rows,
            bucket)?;
        if swa_geo.ring != 134 || swa_geo.window != WINDOW {
            return Err("The DSpark draft index requires the ring-134 SWA geometry".into());
        }
        self.upload_inputs(&inputs)?;
        // The walk overwrites the logprobs pool: the drafts of earlier launches no longer have theirs.
        self.generation += 1;
        self.pool = None;
        let ids = &inputs.ids;
        let replayed = if draft_graph_enabled() {
            let rank = rank.ok_or("DSpark draft graphs require the verify graph's EP rank")?;
            let mut graph = self.graphs.remove(&bucket).unwrap_or_else(DraftGraph::new);
            let result = self.graph_walk(&mut graph, rank, main, topo, weights, sampler, ids, rings, native, bucket);
            let replayed = graph.replay.is_some() && graph.replays > 0;
            self.graphs.insert(bucket, graph);
            result?;
            replayed
        } else {
            drop(self.walk(main, topo, weights, sampler, ids, rings, native, bucket)?);
            false
        };
        self.pool = self.row_params.is_some()
            .then(|| DraftPool { address: self.logprobs.address(), bucket, generation: self.generation });
        Ok(PendingDraft { bucket, requests: requests.len(), replayed, inputs })
    }

    /// The step's one host barrier: the drafts of a launched draft step.
    fn complete(&mut self, pending: PendingDraft) -> Result<Vec<[usize; BLOCK]>, String> {
        let mut drafts = self.read_drafts(pending.bucket)?;
        if pending.replayed {
            self.graphs.get_mut(&pending.bucket).and_then(|graph| graph.replay.as_mut())
                .ok_or("Launched DSpark draft graph is missing")?
                .tail_barrier_completed()?;
        }
        if trace_enabled() && self.steps < TRACE_STEPS {
            self.trace(&pending.inputs, pending.requests, &drafts)?;
        }
        self.steps += 1;
        drafts.truncate(pending.requests);
        Ok(drafts)
    }

    /// D0 to D4 on the device, with no host copy: eager, a warm walk or a capture.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &self,
        main: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        sampler: &NativeSampler,
        ids: &[usize],
        rings: &[SwaCache],
        native: &NativeDecodeKv,
        bucket: usize,
    ) -> Result<Scratch, String> {
        let n = bucket * BLOCK;
        // D0, D1.
        self.metadata(bucket)?;
        weights.gather_graph_token_embedding(main, self.embed_ids.tensor.data, n,
            &Buffer::prefix(&self.residual, &[n, main.hidden]))?;
        // D2 on the draft's own MegaMoE session; the main session is restored on every path.
        let saved = (weights.layer(), weights.decode_mode(), weights.forward_capacity());
        let layers = (|| {
            let mut scope = weights.r11_draft_session_scope()?;
            let weights: &mut Weights = &mut scope;
            weights.set_decode_mode(true);
            weights.set_forward_capacity(ROWS);
            self.layers(topo, rings, native, weights, ids, n)
        })();
        weights.set_layer(saved.0);
        weights.set_decode_mode(saved.1);
        weights.set_forward_capacity(saved.2);
        let mut scratch = layers?;
        // D3: the shifted HC tail is the last layer's s19; then `mtp.2.norm` and the head.
        let last = R11_DRAFT_FIRST_LAYER + DRAFT_LAYERS - 1;
        let tail = layer0::scratch_get(&scratch, "tail_mixed")?;
        let hidden = layer0::r11_norm_rows(main, tail, n, &format!("layers.{last}.norm.weight"), weights)?;
        layer0::lm_head_device_into(main, n, weights, &hidden, &Buffer::prefix(&self.logits, &[n, main.vocab]))?;
        scratch.insert("r11_draft_hidden", hidden);
        // D4.
        self.sample(sampler, bucket)?;
        Ok(scratch)
    }

    /// This bucket's first call warms, its second captures and replays, later
    /// ones replay. Every call executes exactly one draft.
    #[allow(clippy::too_many_arguments)]
    fn graph_walk(
        &self,
        graph: &mut DraftGraph,
        rank: i32,
        main: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        sampler: &NativeSampler,
        ids: &[usize],
        rings: &[SwaCache],
        native: &NativeDecodeKv,
        bucket: usize,
    ) -> Result<(), String> {
        if !crate::allocpool::slots_enabled() || !crate::allocpool::workspace_free_enabled() {
            return Err("DSpark draft graphs require allocation slots and per-workspace free lists".into());
        }
        crate::allocpool::in_graph_workspace(graph.workspace, || {
            let _scope = crate::allocpool::enter_step("r11_dspark_draft_graph");
            if graph.replay.is_none() && graph.warm_owner.is_none() {
                let owner = TorchModelOwner::new(rank)?;
                owner.warm_begin()?;
                crate::copystage::begin_pin_plan();
                let warm = self.walk(main, topo, weights, sampler, ids, rings, native, bucket);
                crate::copystage::end_pin_plan();
                let warm = warm.map_err(|error| format!("DSpark draft graph warm walk bucket {bucket}: {error}"))?;
                owner.warm_end()?;
                drop(warm);
                graph.copy_plan = crate::copystage::pin_plan_entries_with_calls();
                graph.warm_owner = Some(owner);
                return Ok(());
            }
            if let Some(owner) = graph.warm_owner.take() {
                if !graph.copy_plan.is_empty() {
                    let pinned = crate::graphprobe::prebind_pages(&graph.copy_plan, 1);
                    if pinned["failed"] != 0 {
                        return Err(format!("DSpark draft graph copy binding: {pinned}"));
                    }
                }
                let mut captured = None;
                let replay = ReplayGraph::capture_on_torch(&graph.copy_plan, owner, |_| {
                    captured = Some(self.walk(main, topo, weights, sampler, ids, rings, native, bucket)?);
                    Ok(())
                }).map_err(|error| format!("DSpark draft graph capture bucket {bucket}: {error}"))?;
                let binds = crate::copystage::take_capture_binds();
                if !binds.is_empty() {
                    return Err(format!("DSpark draft graph bucket {bucket} captured {} host uploads", binds.len()));
                }
                graph.captured = captured;
                graph.replay = Some(replay);
            }
            graph.replay.as_mut().ok_or("Missing DSpark draft graph")?.launch_ordered_model()?;
            graph.replays += 1;
            Ok(())
        })
    }

    /// One receipt per draft bucket graph; destroys the captured owners.
    fn finish_graphs(&mut self) -> Result<Value, String> {
        let mut receipts = Vec::new();
        for (&bucket, graph) in &mut self.graphs {
            let (nodes, owner) = match graph.replay.as_mut() {
                Some(replay) => (replay.nodes(), replay.finish_torch_model()?),
                None => (None, None),
            };
            receipts.push(json!({
                "bucket": bucket, "rows": bucket * BLOCK, "graph_nodes": nodes,
                "warm_eager_steps": u64::from(graph.replay.is_some() || graph.warm_owner.is_some()),
                "replays": graph.replays, "owner": owner,
                "captured_uploads": graph.copy_plan.len(),
            }));
        }
        Ok(json!(receipts))
    }
}

impl NativeDecodeBatch {
    /// The draft graph receipts (`DS41F_R11_DRAFT_GRAPH=1`), or `None`.
    pub(in crate::decode40) fn finish_draft_graphs(&mut self) -> Result<Option<Value>, String> {
        if !draft_graph_enabled() {
            return Ok(None);
        }
        self.draft.as_mut().map(|draft| draft.finish_graphs()).transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(slot: usize, position: usize, accepted: usize) -> DraftRequest {
        DraftRequest { slot, position, accepted, golden: 1000 + slot, seed: 77 + slot as u64, params: RowParams::GREEDY }
    }

    #[test]
    fn r11_draft_inputs_size_to_the_bucket() {
        let ring = 134;
        let inputs = draft_inputs(&[request(3, 8200, 2)], ring, |slot| Ok(slot * ring), 9300, 1).unwrap();
        assert_eq!((inputs.ftp.len(), inputs.ids.len(), inputs.sample_positions.len()), (1, BLOCK, BLOCK));
        assert_eq!(inputs.sample_positions[1], 8202 + 2 + 1);
        let two = [request(3, 8200, 2), request(0, 8192, 5)];
        let inputs = draft_inputs(&two, ring, |slot| Ok(slot * ring), 9300, 2).unwrap();
        assert_eq!(inputs.sample_positions[2 + 1], (8197 + 2 + 1) as i32);
        assert!(draft_inputs(&two, ring, |slot| Ok(slot * ring), 9300, 1).is_err());
    }

    #[test]
    fn draft_inputs_follow_deepinfer_metadata_and_sampling_positions() {
        let ring = 134;
        let base = |slot: usize| Ok(slot * ring);
        let requests = [request(3, 8200, 2), request(0, 8192, 5)];
        let inputs = draft_inputs(&requests, ring, base, 9300, REQUESTS).unwrap();
        assert_eq!(&inputs.ftp[..3], &[0, 1, -1]);
        assert!(inputs.ftp[2..].iter().all(|&ftp| ftp == -1));
        assert_eq!(&inputs.last_valid_offset[..2], &[2, 5]);
        assert_eq!(&inputs.positions[..2], &[8200, 8192]);
        assert_eq!(inputs.slots[0], (3 * ring + 8200 % ring) as i32);
        assert_eq!(inputs.slots[1], (8192 % ring) as i32);
        // Block rows: the golden token, then the noise token.
        assert_eq!(&inputs.ids[..BLOCK], &[1003, NOISE_TOKEN, NOISE_TOKEN, NOISE_TOKEN, NOISE_TOKEN]);
        assert_eq!(inputs.ids[BLOCK], 1000);
        assert_eq!(inputs.ids[2 * BLOCK], 0);
        // Step i samples the token at acc + 2 + i: the RNG position is its context length.
        for step in 0..BLOCK {
            assert_eq!(inputs.sample_positions[step * REQUESTS], (8202 + 2 + step) as i32);
            assert_eq!(inputs.sample_positions[step * REQUESTS + 1], (8197 + 2 + step) as i32);
            assert_eq!(inputs.sample_positions[step * REQUESTS + 2], 1);
        }
        assert_eq!(&inputs.seeds[..3], &[80, 77, 0]);
        assert!(draft_inputs(&[request(0, 1, 0), request(0, 2, 0)], ring, base, 100, REQUESTS).is_err());
        assert!(draft_inputs(&[request(0, 95, 0)], ring, base, 100, REQUESTS).is_err());
        assert!(draft_inputs(&vec![request(0, 1, 0); REQUESTS + 1], ring, base, 100, REQUESTS).is_err());
        let empty = draft_inputs(&[], ring, base, 100, REQUESTS).unwrap();
        assert!(empty.ftp.iter().all(|&ftp| ftp == -1) && empty.ids.iter().step_by(BLOCK).all(|&id| id == 0));
    }

    /// Sampled drafts: the row parameters are a block of their own, three 256-byte-aligned
    /// arrays with one entry per request (greedy past the launch's requests), so the input
    /// block keeps its layout; each request's parameters reach its entry.
    #[test]
    fn draft_row_parameter_block_sits_beside_the_unchanged_input_block() {
        assert_eq!(ROW_PARAM_OFFSETS, [0, 256, 512]);
        assert_eq!(ROW_PARAM_BLOCK_BYTES, 768);
        assert!(ROW_PARAM_OFFSETS.iter().all(|offset| offset % INPUT_ALIGN == 0));
        assert_eq!(INPUT_BLOCK_BYTES, 3072, "the input block's layout");
        let sampled = RowParams::new(0.7, 0.9, 40).unwrap();
        let image = row_param_image(&[sampled, RowParams::GREEDY]).unwrap();
        assert_eq!(image.len(), ROW_PARAM_BLOCK_BYTES);
        let word = |offset: usize| -> [u8; 4] { image[offset..offset + 4].try_into().unwrap() };
        let (f, i) = (|offset| f32::from_le_bytes(word(offset)), |offset| i32::from_le_bytes(word(offset)));
        assert_eq!((f(0), f(256), i(512)), (0.7, 0.9, 40));
        for r in 1..REQUESTS {
            let greedy = RowParams::GREEDY;
            assert_eq!((f(4 * r), f(256 + 4 * r), i(512 + 4 * r)), (greedy.temperature, greedy.top_p, greedy.top_k), "row {r}");
        }
        assert!(row_param_image(&vec![sampled; REQUESTS + 1]).is_err());
        let mut first = request(3, 8200, 2);
        first.params = sampled;
        let inputs = draft_inputs(&[first, request(0, 8192, 5)], 134, |slot| Ok(slot * 134), 9300, 4).unwrap();
        assert_eq!(inputs.row_params, [sampled, RowParams::GREEDY, RowParams::GREEDY, RowParams::GREEDY]);
        // Each step's logprobs go to the pool rows `step * bucket + r`, where its tokens go.
        let source = include_str!("dspark_draft.rs");
        assert!(source.contains("let logprobs_row = if params.is_some() { step * bucket } else { 0 };"));
        assert!(source.contains("let tokens = self.tokens.tensor.data.cast::<u8>().wrapping_add(step * bucket * 4)"));
    }

    /// The one-upload block: every input at a 256-byte boundary, in upload order, with its own
    /// buffer's capacity, none overlapping; the seeds' view 8-byte aligned.
    #[test]
    fn draft_input_block_slices_hold_the_eight_buffers() {
        assert_eq!(INPUT_CAPACITY, [128, 128, 128, 128, 640, 128, 640, 256]);
        assert_eq!(INPUT_OFFSETS, [0, 256, 512, 768, 1024, 1792, 2048, 2816]);
        assert_eq!(INPUT_BLOCK_BYTES, 3072);
        for index in 0..INPUTS {
            assert_eq!(INPUT_OFFSETS[index] % INPUT_ALIGN, 0);
            assert_eq!(INPUT_CAPACITY[index] % 4, 0, "an I32 view");
            assert!(INPUT_OFFSETS[index] + INPUT_CAPACITY[index] <= INPUT_BLOCK_BYTES);
            if index > 0 {
                assert!(INPUT_OFFSETS[index - 1] + INPUT_CAPACITY[index - 1] <= INPUT_OFFSETS[index]);
            }
        }
        assert_eq!(INPUT_OFFSETS[7] % 8, 0);
        // The views the engine reads: an I32 block, each view its input's bytes at its offset.
        let block = Buffer::zeros(&[INPUT_BLOCK_BYTES / 4], dtype::I32);
        for index in 0..INPUTS {
            let view = Buffer::reinterpreted_at(&block, INPUT_OFFSETS[index], &[INPUT_CAPACITY[index] / 4], &[1]);
            assert_eq!(view.address(), block.address() + INPUT_OFFSETS[index]);
            assert_eq!((view.bytes_len(), view.dtype), (INPUT_CAPACITY[index], dtype::I32));
        }
    }

    /// Staging a step into the block's image writes exactly what the eight per-buffer copies
    /// write, at each input's offset: a smaller bucket after a larger one leaves the larger
    /// one's tail as the input's own buffer keeps it, and the padding is never written.
    #[test]
    fn staging_draft_inputs_matches_the_eight_buffer_copies() {
        let ring = 134;
        let base = |slot: usize| Ok(slot * ring);
        let mut image = vec![0xa5u8; INPUT_BLOCK_BYTES];
        let mut buffers: Vec<Vec<u8>> = INPUT_CAPACITY.iter().map(|&bytes| vec![0xa5u8; bytes]).collect();
        let wide: Vec<DraftRequest> = (0..20).map(|slot| request(slot, 8000 + 7 * slot, slot % 6)).collect();
        for (requests, bucket) in [(&wide[..], 32), (&wide[..1], 1), (&wide[..3], 4), (&[][..], 32), (&wide[..17], 24)] {
            let inputs = draft_inputs(requests, ring, base, 9300, bucket).unwrap();
            let ids: Vec<i32> = inputs.ids.iter().map(|&id| id as i32).collect();
            let bytes = input_bytes(&inputs, &ids);
            stage_inputs(&mut image, &bytes).unwrap();
            for (buffer, bytes) in buffers.iter_mut().zip(&bytes) {
                buffer[..bytes.len()].copy_from_slice(bytes);
            }
            for (index, buffer) in buffers.iter().enumerate() {
                let at = INPUT_OFFSETS[index];
                assert_eq!(&image[at..at + buffer.len()], &buffer[..], "input {index} after bucket {bucket}");
            }
            for index in 0..INPUTS {
                let end = INPUT_OFFSETS[index] + INPUT_CAPACITY[index];
                let next = INPUT_OFFSETS.get(index + 1).copied().unwrap_or(INPUT_BLOCK_BYTES);
                assert!(image[end..next].iter().all(|&b| b == 0xa5), "padding after input {index}");
            }
        }
        // The bytes of one bucket-32 step in the eight buffers' upload order.
        let inputs = draft_inputs(&wide[..2], ring, base, 9300, REQUESTS).unwrap();
        let bytes = input_bytes(&inputs, &[7; ROWS]);
        assert_eq!(bytes[0], i32_le(&inputs.ftp));
        assert_eq!(bytes[4], i32_le(&[7; ROWS]));
        assert_eq!(bytes[7][..8], inputs.seeds[0].to_le_bytes());
        assert!(stage_inputs(&mut image[1..], &bytes).is_err());
        let mut over = bytes.clone();
        over[0] = vec![0; INPUT_CAPACITY[0] + 4];
        assert!(stage_inputs(&mut image, &over).is_err());
    }

    #[test]
    fn draft_launch_extents_match_the_tilelang_host_launches() {
        // get_fused_dflash_get_input: grid (real_cnt, dflash_block_size), 32 threads.
        assert_eq!(get_input_grid(REQUESTS), [32, 5, 1]);
        assert_eq!(get_input_grid(1), [1, 5, 1]);
        // gather_tl: ((m + 31) >> 5) CTAs of 256 threads.
        assert_eq!(gather_grid(32), [1, 1, 1]);
        assert_eq!(gather_grid(33), [2, 1, 1]);
        assert_eq!(KV_INDEX_WIDTH, (WINDOW + BLOCK).div_ceil(64) * 64);
        assert_eq!((REQUESTS, ROWS), (32, 160));
        // The fused sampler requires 8-element-aligned logits strides.
        assert_eq!((BLOCK * 129_280) % 8, 0);
        assert!(MTP_SEED_OFFSET > 0);
    }

    /// The D0 kernel's arithmetic, transcribed from the pinned device source of ad6d897a, on
    /// the inputs `draft_inputs` builds: the request's five rows see 128 main keys and the
    /// five block keys, and padding rows see nothing.
    #[test]
    fn draft_index_rows_cover_the_window_and_the_block() {
        let ring = 134;
        let inputs = draft_inputs(&[request(2, 8200, 3)], ring, |slot| Ok(slot * ring), 9300, REQUESTS).unwrap();
        let so = inputs.slots[0] - inputs.positions[0] % ring as i32;
        let ap = inputs.positions[0] + inputs.last_valid_offset[0];
        let row: Vec<i32> = (0..KV_INDEX_WIDTH as i32).map(|col| {
            let valid = col < (WINDOW + BLOCK) as i32 && col + ap - WINDOW as i32 >= -1;
            if valid { so + (col + ap + 1 - WINDOW as i32) % ring as i32 } else { -1 }
        }).collect();
        let live: Vec<_> = row.iter().copied().filter(|&v| v >= 0).collect();
        assert_eq!(live.len(), WINDOW + BLOCK);
        let expected: Vec<i32> = (ap - 127..=ap + 5).map(|p| so + p % ring as i32).collect();
        assert_eq!(live, expected);
        assert_eq!(so, 2 * ring as i32);
        let newx: Vec<i32> = (0..BLOCK as i32).map(|bx| so + (ap + 1 + bx) % ring as i32).collect();
        assert!(newx.iter().all(|slot| live.contains(slot)));
    }
}
