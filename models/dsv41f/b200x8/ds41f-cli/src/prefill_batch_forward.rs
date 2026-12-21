//! Packed prefill using the native decode batch's cache owners.

use super::*;
use crate::decode40::prefill_batch_kernels::{NativePrefillKernels, NativePrefillMetadata};
use crate::decode40::prefill_batch_metadata::{
    prepare_prefill_batch, yoco_consumer_swa_pivots, PrefillGeometry, PrefillSegment,
};
use crate::decode40::decode_scheduler::{r11_yoco_keep, yoco_tail_rows, YOCO_BOUNDARY_LAYER};
use std::collections::BTreeSet;
use std::ops::Range;
use std::rc::Rc;

const N16_PROMPT_ROWS: usize = 16;
const HISTORICAL_N512_ROWS: usize = 512;
const HISTORICAL_N512_WIDTH: usize = 2;

struct HistoricalN512Capture {
    lanes: [PrefillCapture; HISTORICAL_N512_WIDTH],
    native_tail_differences: Vec<Value>,
    legacy: Option<HistoricalN512LegacyAttention>,
}

struct HistoricalN512LegacyAttention {
    lanes: [(ShareCache, Scratch); HISTORICAL_N512_WIDTH],
    calls: [Vec<String>; HISTORICAL_N512_WIDTH],
}

impl HistoricalN512LegacyAttention {
    fn new(topo: &Topology) -> Self {
        Self {
            lanes: std::array::from_fn(|_| {
                (ShareCache::new(topo.kv_sources.clone(), topo.index_sources.clone()), Scratch::new())
            }),
            calls: std::array::from_fn(|_| Vec::new()),
        }
    }

    fn uses_lane_local_entry(step: &str) -> bool {
        matches!(step,
            "s7_kv_norm_rope" | "c1_compress_kv" | "c1b_compress_kv_ratio1" |
            "i1_indexer_qk_pack" | "i2_indexer_select" | "cand1_select_blocks" |
            "cand2_topk_in_candidates" | "s11_attention" | "i3_indexer_sparse_attn" |
            "c2_shared_kv_attn" | "s12_context")
    }

    fn is_attention(step: &str) -> bool {
        matches!(step, "s11_attention" | "i3_indexer_sparse_attn" | "c2_shared_kv_attn")
    }

    fn execute(
        &mut self, captures: &mut [PrefillCapture; HISTORICAL_N512_WIDTH],
        step: &layer0::Step, geo: &Geo, topo: &Topology, weights: &mut Weights,
        ids: &[usize], scratch: &mut Scratch,
    ) -> Result<(), String> {
        let layer = weights.layer();
        let inputs: &[&str] = match step.id {
            "s7_kv_norm_rope" => &["kv_proj"],
            "c1_compress_kv" | "c1b_compress_kv_ratio1" | "i2_indexer_select" => &["attn_normed"],
            "i1_indexer_qk_pack" => &["q_a_cast", "q_a_cast_sf"],
            id if Self::is_attention(id) => &["q_b_permuted"],
            _ => &[],
        };
        for (lane, ((shares, local), capture)) in self.lanes.iter_mut().zip(captures).enumerate() {
            let rows = historical_n512_lane_rows(lane, 1)?;
            for &name in inputs {
                let parent = layer0::scratch_get(scratch, name)?;
                local.insert(name, historical_n512_device_lane(parent, &rows, name)?);
            }
            let taps = with_historical_c8_real_policy(true, || crate::allocpool::outside_slots(|| {
                model40::execute_row(
                    step, geo, HISTORICAL_N512_ROWS, &ids[rows], weights,
                    &Taps::new(), None, local, shares, true, Handoff::Scratch,
                )
            }));
            for &name in inputs {
                local.remove(name);
            }
            let taps = taps.map_err(|error| format!("A132 prefill lane {lane}: {error}"))?;
            for tap in &taps.0 {
                capture.record_historical_tap_bytes(tap.name, tap.bytes.len());
            }
            if matches!(step.id, "c1_compress_kv" | "c1b_compress_kv_ratio1") {
                capture.observe_layer(layer, step, topo, &taps, local, shares)?;
            }
            if Self::is_attention(step.id) {
                self.calls[lane].push(format!("L{layer:02}:{}", step.id));
            }
        }
        if step.id == "s12_context" {
            self.join_context(geo, scratch)?;
            for (_, local) in &mut self.lanes {
                // The ShareCache still owns the four published KV sources and
                // lane-local selections. Other operands were layer-local.
                local.clear();
            }
        }
        Ok(())
    }

    fn join_context(&self, geo: &Geo, scratch: &mut Scratch) -> Result<(), String> {
        let n = HISTORICAL_N512_ROWS;
        let total = n * HISTORICAL_N512_WIDTH;
        let groups = geo.o_groups;
        let group_width = geo.heads * geo.head_dim / groups;
        let words = group_width / 128;
        let context_shape = [n, groups, group_width];
        let scale_shape = [n, groups, words];
        let (stride, scale_stride) = (historical_n512_scale_stride(n, words),
            historical_n512_scale_stride(total, words));
        let mut context = Buffer::overwritten(&[total, groups, group_width], dtype::FP8_E4M3);
        let scale = Buffer::strided_overwritten(&[total, groups, words], &scale_stride, dtype::I32);
        let stream = cudamem::copy_stream();
        for (lane, (_, local)) in self.lanes.iter().enumerate() {
            let input = layer0::scratch_get(local, "context_fp8")?;
            let sf = layer0::scratch_get(local, "context_sf")?;
            if input.shape != context_shape || !input.is_contiguous() || !input.is_device()
                || input.dtype != context.dtype || input.bytes_len() != n * groups * group_width
                || sf.shape != scale_shape || !sf.is_device() || sf.dtype != dtype::I32
                || sf.tensor.stride[..3] != stride || sf.bytes_len() != n * groups * words * size_of::<i32>()
            {
                return Err("A132 lane FlashMLA output cannot be joined for the packed WV projection".into());
            }
            context.copy_from(input, 0, lane * input.bytes_len(), input.bytes_len())?;
            let width = n * size_of::<i32>();
            // The checked scale allocation has a column-major token axis.
            // Copy each lane's scale words into its columns of that axis.
            cudamem::d2d_2d_async(
                (scale.address() + lane * width) as *mut _, width * HISTORICAL_N512_WIDTH,
                sf.address() as *const _, width, width, groups * words, stream,
            )?;
        }
        scratch.insert("context_fp8", context);
        scratch.insert("context_sf", scale);
        Ok(())
    }
}

fn historical_n512_scale_stride(rows: usize, words: usize) -> [i64; 3] {
    [1, (rows * words) as i64, rows as i64]
}

fn historical_n512_device_lane(
    owner: &Buffer, rows: &Range<usize>, name: &str,
) -> Result<Buffer, String> {
    let total = HISTORICAL_N512_ROWS * HISTORICAL_N512_WIDTH;
    if owner.shape.first() != Some(&total) || !owner.is_contiguous() || !owner.is_device()
        || rows.end > total || rows.len() != HISTORICAL_N512_ROWS
        || owner.bytes_len() % total != 0
    {
        return Err(format!("A132 lane operand {name} has invalid packed layout {:?}/{:?}",
            owner.shape, owner.tensor.stride));
    }
    let mut shape = owner.shape.clone();
    shape[0] = rows.len();
    Ok(Buffer::reinterpreted_at(owner, rows.start * (owner.bytes_len() / total),
        &shape, &owner.tensor.stride[..shape.len()]))
}

fn historical_n512_tap_rows(tap: &tapio::Tap) -> Result<usize, String> {
    let total = HISTORICAL_N512_ROWS * HISTORICAL_N512_WIDTH;
    let width = match tap.dtype {
        "u8" => 1,
        "bf16" => 2,
        "f32" | "i32" => 4,
        other => return Err(format!("A132 packed tap {} has unexpected dtype {other}", tap.name)),
    };
    let bytes = tap.shape.iter().try_fold(width, |span: usize, &extent| span.checked_mul(extent));
    if tap.shape.first() != Some(&total) || tap.bytes.is_empty() || bytes != Some(tap.bytes.len()) {
        return Err(format!("A132 packed tap {} has no full token-major layout {:?}", tap.name, tap.shape));
    }
    Ok(tap.bytes.len() / HISTORICAL_N512_WIDTH)
}

impl HistoricalN512Capture {
    fn legacy_taps(&mut self, layer: Option<usize>, taps: &Taps) -> Result<(), String> {
        for tap in &taps.0 {
            let lane_bytes = historical_n512_tap_rows(tap)?;
            for (lane, capture) in self.lanes.iter_mut().enumerate() {
                capture.record_historical_tap_bytes(tap.name, lane_bytes);
                if matches!(tap.name, "t05_kv_swa" | "t13_out_norm" | "t14_logits") {
                    let data = tap.bytes[lane * lane_bytes..(lane + 1) * lane_bytes].to_vec();
                    match tap.name {
                        "t05_kv_swa" => {
                            capture.kv_swa.insert(layer.ok_or("SWA tap has no model layer")?, data);
                        }
                        "t13_out_norm" => capture.out_norm = Some(data),
                        "t14_logits" => capture.logits = Some(data),
                        _ => unreachable!(),
                    }
                }
            }
        }
        Ok(())
    }
}
const PREFILL_KV_REUSE_ROWS: usize = 1024;

fn direct_prefill_moe_requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R10_PREFILL_MOE_DIRECT_SYM_INPUTS").as_deref() == Ok("1"))
}

fn prefill_kv_reuse_requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R10_PREFILL_REUSE_GATHERED_KV").as_deref() == Ok("1"))
}

fn original_prefill_cache_views_requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R10_ORIGINAL_PREFILL_CACHE_VIEWS").as_deref() == Ok("1"))
}

fn prefill_strided_swa_requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R10_PREFILL_STRIDED_SWA").as_deref() == Ok("1"))
}

fn prefill_native_mla_requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R10_PREFILL_MLA_REUSE_NATIVE_CONTEXT").as_deref() == Ok("1"))
}

/// Native MLA context (`DS41F_R11_PREFILL_MLA_NATIVE_CONTEXT=1`, default off): S13 consumes
/// FlashMLA's own prefill outputs (DeepInfer passes them on, no copy) at any packed row count,
/// YOCO included. Prefill only: decode keeps its path (`DS41F_R10_ORIGINAL_MLA_OWNERS` also
/// changes decode).
fn r11_prefill_native_mla_requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R11_PREFILL_MLA_NATIVE_CONTEXT").as_deref() == Ok("1"))
}

fn original_prefill_embed_order_requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R10_ORIGINAL_PREFILL_EMBED_ORDER").as_deref() == Ok("1"))
}

fn prefill_embedding_before_engram_requested() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DS41F_R10_PREFILL_EMBED_BEFORE_ENGRAM").as_deref() == Ok("1")
    })
}

fn is_single_full_n1024(requests: &[PackedPrefillRequest<'_>]) -> bool {
    matches!(requests, [request] if request.prompt.len() == 1024 && request.tokens == (0..1024))
}

/// Whether a dispatch takes the single-N1024 embedding-before-Engram order
/// (`DS41F_R10_PREFILL_EMBED_BEFORE_ENGRAM`, which the release environment sets).
///
/// That order belongs to the single-N1024 experiment, which YOCO truncation does not
/// admit. Under YOCO a lone 1024-token prompt admitted whole (a short-prompt tail) used to
/// select it, and the dispatch then failed the YOCO check and took the backend down with
/// it. Such a dispatch now runs in the order every other prompt length uses.
fn single_n1024_embedding_first(requested: bool, requests: &[PackedPrefillRequest<'_>], yoco: YocoDispatch) -> bool {
    requested && yoco == YocoDispatch::Off && is_single_full_n1024(requests)
}

fn validate_embedding_before_engram(
    diagnostic: bool,
    native_embedding: bool,
    native_hash: Option<&Value>,
) -> Result<(), String> {
    if diagnostic
        || !native_embedding
        || !native_hash.is_some_and(|hash| hash["comparison_enabled"].as_bool() == Some(false))
    {
        return Err("Embedding before Engram requires native embedding and device hash without diagnostics".into());
    }
    Ok(())
}

/// One image of a request: the first prompt row of its span and the front
/// end's RGB pixels at their delivered size.
#[derive(Clone)]
pub(in crate::decode40) struct RequestImage {
    pub(in crate::decode40) start: usize,
    pub(in crate::decode40) rgb: std::sync::Arc<Vec<u8>>,
    pub(in crate::decode40) width: usize,
    pub(in crate::decode40) height: usize,
    /// The source image's size (DeepInfer's declared `image_sizes`), which the layout is
    /// planned from; `width x height` is what the front end delivered for it.
    pub(in crate::decode40) source: (usize, usize),
}

/// The image rows of one packed dispatch.
/// The vision tower's output of each image a later dispatch of its request still needs, keyed by
/// (request, the image's first prompt row): a producer chunk that meets an image runs it through the
/// tower once, and the request's later dispatches (the next chunk, or the tail when the YOCO tail
/// boundary falls inside the image) take their rows from here instead of running the tower again
/// (vLLM's encoder cache; DeepInfer encodes an image once per chunk batch). An entry goes when the
/// dispatch that covers the image's last row has used it, or with the request. Bounded by `cap`
/// bytes (`DS41F_P4_IMAGE_CACHE_MB`, default 512 MiB per rank; the buffers come from the allocation
/// pool): an image that does not fit is not kept, and its later dispatch runs the tower again (the
/// old behaviour). A large image is about 8 MiB (about 1,000 rows x 4096 x 2 B), so 32 requests with
/// one cut image each need about 0.3 GiB.
pub(in crate::decode40) struct ImageEncodings<T> {
    entries: std::collections::HashMap<(usize, usize), (Rc<T>, usize)>,
    bytes: usize,
    cap: usize,
}

impl<T> ImageEncodings<T> {
    pub(in crate::decode40) fn new(cap: usize) -> Self {
        Self { entries: std::collections::HashMap::new(), bytes: 0, cap }
    }

    pub(in crate::decode40) fn from_env() -> Self {
        let mib = std::env::var("DS41F_P4_IMAGE_CACHE_MB").ok()
            .map(|text| text.trim().parse::<usize>()
                .unwrap_or_else(|_| panic!("DS41F_P4_IMAGE_CACHE_MB must be a size in MiB, got {text}")))
            .unwrap_or(512);
        Self::new(mib << 20)
    }

    pub(in crate::decode40) fn get(&self, request: usize, start: usize) -> Option<Rc<T>> {
        self.entries.get(&(request, start)).map(|(value, _)| Rc::clone(value))
    }

    /// Keep `value` (`bytes` long) for a later dispatch; false when it does not fit under the cap.
    pub(in crate::decode40) fn insert(&mut self, request: usize, start: usize, value: Rc<T>, bytes: usize) -> bool {
        self.remove(request, start);
        if self.bytes + bytes > self.cap {
            return false;
        }
        self.bytes += bytes;
        self.entries.insert((request, start), (value, bytes));
        true
    }

    pub(in crate::decode40) fn remove(&mut self, request: usize, start: usize) {
        if let Some((_, bytes)) = self.entries.remove(&(request, start)) {
            self.bytes -= bytes;
        }
    }

    /// Every entry of `request` (its prompt is done, or it was stopped).
    pub(in crate::decode40) fn forget(&mut self, request: usize) {
        let keys: Vec<_> = self.entries.keys().filter(|(r, _)| *r == request).copied().collect();
        for (r, start) in keys {
            self.remove(r, start);
        }
    }

    pub(in crate::decode40) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(in crate::decode40) fn len(&self) -> usize {
        self.entries.len()
    }
}

pub(in crate::decode40) struct PackedImages {
    /// `(first dispatch row, the image's span rows, the span rows this dispatch covers)`.
    copies: Vec<(usize, Rc<Buffer>, Range<usize>)>,
    /// One byte per dispatch row, 1 for an image row (the MoE and Engram gates' mask).
    mask: Vec<u8>,
}

/// DeepInfer embeds the prompt first and then replaces the image rows
/// (`deepseek_vl.py:194-224`); the gather saw id 0 at those rows.
fn splice_images(images: Option<&PackedImages>, embedding: &mut Buffer, hidden: usize) -> Result<(), String> {
    let Some(images) = images else { return Ok(()) };
    let row_bytes = hidden * 2;
    for (row, span, rows) in &images.copies {
        embedding.copy_from(&**span, rows.start * row_bytes, row * row_bytes, rows.len() * row_bytes)?;
        // Diagnostics (`DS41F_P4_DUMP_VISION=DIR`): the residual rows after the splice.
        if let Ok(dir) = std::env::var("DS41F_P4_DUMP_VISION") {
            let rank = std::env::var("DS41F_RANK").unwrap_or_default();
            let bytes = embedding.download_at(row * row_bytes, rows.len() * row_bytes)?;
            let path = std::path::Path::new(&dir)
                .join(format!("rank{rank}_spliced_row{row}_span{}-{}_of{}.bf16", rows.start, rows.end, embedding.shape[0]));
            std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&path, bytes))
                .map_err(|err| format!("dump {}: {err}", path.display()))?;
            eprintln!("DS41F-P4-SPLICE rank={rank} row={row} span_rows={}..{} dispatch_rows={}",
                      rows.start, rows.end, embedding.shape[0]);
        }
    }
    Ok(())
}

fn gather_packed_embedding(geo: &Geo, weights: &mut Weights, ids: &[usize]) -> Result<Buffer, String> {
    let output = Buffer::overwritten(&[ids.len(), geo.hidden], dtype::BF16);
    weights.gather_native_token_embedding(geo, ids, &output)?;
    Ok(output)
}

#[derive(Clone, Copy)]
enum PackedPrefillTail<'a> {
    FinalLogits,
    NativeSample(&'a NativeSampler, &'a [SamplingRow]),
    FullLogitsHostTop2,
}

#[derive(Clone, Copy)]
enum PrefillStage {
    Metadata,
    FetchAndEmbedding,
    Transformer,
    EngramL1,
    EngramL14,
    FinalNormAndGather,
    EngramL1Wait,
    EngramL1Projection,
    EngramL14Wait,
    EngramL14Projection,
}

impl PrefillStage {
    const BASE_COUNT: usize = Self::FinalNormAndGather as usize + 1;
    const NAMES: [&'static str; 10] = [
        "metadata_and_windows",
        "engram_fetch_and_embedding",
        "transformer_including_engram_projections",
        "engram_l1_receive_and_projection",
        "engram_l14_receive_and_projection",
        "final_norm_and_gather",
        "engram_l1_wait",
        "engram_l1_projection",
        "engram_l14_wait",
        "engram_l14_projection",
    ];
}

/// Diagnostic (`DS41F_R11_PREFILL_SPLIT_EVENTS=1`, off by default): device time of
/// layers 0..19 versus 20..39 of every packed prefill dispatch, from CUDA events on the
/// forward stream. A dispatch's events are read at the start of the next dispatch, after
/// the previous one already crossed its own stream synchronization, so this adds no wait.
#[cfg(feature = "cuda-mem")]
struct R11LayerSplit {
    pairs: [cudamem::DeviceEventPair; 2],
    pending: bool,
    sums_ms: [f64; 2],
    blocks: u64,
}

#[cfg(feature = "cuda-mem")]
thread_local! {
    static R11_LAYER_SPLIT: std::cell::RefCell<Option<R11LayerSplit>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(feature = "cuda-mem")]
fn r11_layer_split_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R11_PREFILL_SPLIT_EVENTS").as_deref() == Ok("1"))
}

/// Mark 0 = dispatch start, 1 = first consumer layer, 2 = after the last layer.
#[cfg(feature = "cuda-mem")]
fn r11_layer_split_mark(mark: usize) -> Result<(), String> {
    if !r11_layer_split_enabled() || cudamem::capture_active() {
        return Ok(());
    }
    let stream = cudamem::copy_stream();
    R11_LAYER_SPLIT.with(|cell| -> Result<(), String> {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(R11LayerSplit {
                pairs: [cudamem::DeviceEventPair::new()?, cudamem::DeviceEventPair::new()?],
                pending: false,
                sums_ms: [0.0; 2],
                blocks: 0,
            });
        }
        let split = slot.as_mut().unwrap();
        match mark {
            0 => {
                if split.pending {
                    split.pending = false;
                    if let (Ok(a), Ok(b)) = (split.pairs[0].elapsed_ms(), split.pairs[1].elapsed_ms()) {
                        split.sums_ms[0] += a;
                        split.sums_ms[1] += b;
                        split.blocks += 1;
                        if split.blocks % 64 == 0 {
                            eprintln!(
                                "DS41F_R11_PREFILL_SPLIT blocks={} producer_ms_mean={:.3} consumer_ms_mean={:.3}",
                                split.blocks,
                                split.sums_ms[0] / split.blocks as f64,
                                split.sums_ms[1] / split.blocks as f64,
                            );
                        }
                    }
                }
                split.pairs[0].record_start(stream)
            }
            1 => {
                split.pairs[0].record_end(stream)?;
                split.pairs[1].record_start(stream)
            }
            _ => {
                split.pairs[1].record_end(stream)?;
                split.pending = true;
                Ok(())
            }
        }
    })
}

#[cfg(not(feature = "cuda-mem"))]
fn r11_layer_split_mark(_mark: usize) -> Result<(), String> {
    Ok(())
}

/// Diagnostic: `DS41F_R12_PREFILL_HOST_TIMING=1` adds `host_timing` to a packed prefill's
/// work receipt (no effect on what runs).
fn r12_prefill_host_timing() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R12_PREFILL_HOST_TIMING").as_deref() == Ok("1"))
}

struct PrefillStageProfile {
    stream: *mut core::ffi::c_void,
    #[cfg(feature = "cuda-mem")]
    events: Vec<cudamem::DeviceEventPair>,
    starts: [Option<Instant>; PrefillStage::NAMES.len()],
    walls: [Option<u128>; PrefillStage::NAMES.len()],
    split_engram: bool,
    sampler_wall_ns: Option<u128>,
}

impl PrefillStageProfile {
    fn enabled_for_rank() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            let selected = std::env::var("DS41F_R10_PACKED_PREFILL_PROFILE_RANK");
            let rank = std::env::var("DS41F_RANK");
            matches!((selected, rank), (Ok(selected), Ok(rank))
                if selected == rank && matches!(rank.as_str(), "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7"))
        })
    }

    fn new() -> Result<Self, String> {
        #[cfg(feature = "cuda-mem")]
        {
            let stream = cudamem::copy_stream();
            if stream.is_null()
                || stream != ds41f_shim::stream::current()
                || cudamem::capture_active()
            {
                return Err("Packed prefill profile needs the installed eager forward stream".into());
            }
            let split_engram = std::env::var("DS41F_R10_PACKED_PREFILL_PROFILE_ENGRAM_SPLIT")
                .as_deref() == Ok("1");
            let stages = if split_engram { PrefillStage::NAMES.len() } else { PrefillStage::BASE_COUNT };
            let events = (0..stages)
                .map(|_| cudamem::DeviceEventPair::new())
                .collect::<Result<_, _>>()?;
            Ok(Self {
                stream,
                events,
                starts: [None; PrefillStage::NAMES.len()],
                walls: [None; PrefillStage::NAMES.len()],
                split_engram,
                sampler_wall_ns: None,
            })
        }
        #[cfg(not(feature = "cuda-mem"))]
        Err("Packed prefill profile requires CUDA timing events".into())
    }

    fn mark(profile: &mut Option<&mut Self>, stage: PrefillStage, start: bool) -> Result<(), String> {
        let Some(profile) = profile.as_deref_mut() else {
            return Ok(());
        };
        if profile.stream != cudamem::copy_stream()
            || profile.stream != ds41f_shim::stream::current()
            || cudamem::capture_active()
        {
            return Err("Packed prefill profile stream changed".into());
        }
        let index = stage as usize;
        if start {
            #[cfg(feature = "cuda-mem")]
            profile.events[index].record_start(profile.stream)?;
            profile.starts[index] = Some(Instant::now());
        } else {
            let started = profile.starts[index].take().ok_or("Packed prefill stage was not started")?;
            profile.walls[index] = Some(started.elapsed().as_nanos());
            #[cfg(feature = "cuda-mem")]
            profile.events[index].record_end(profile.stream)?;
        }
        Ok(())
    }

    /// The last recorded event precedes native sampling's existing ID download.
    fn receipt(&self) -> Result<Value, String> {
        let mut stages = serde_json::Map::new();
        let mut split = serde_json::Map::new();
        let count = if self.split_engram { PrefillStage::NAMES.len() } else { PrefillStage::BASE_COUNT };
        for (index, name) in PrefillStage::NAMES.into_iter().take(count).enumerate() {
            let wall = self.walls[index].ok_or("Packed prefill profile omitted a stage")?;
            #[cfg(feature = "cuda-mem")]
            let device_ms = self.events[index]
                .elapsed_ms()
                .map_err(|error| format!("Packed prefill profile {name}: {error}"))?;
            #[cfg(not(feature = "cuda-mem"))]
            let device_ms: Option<f64> = None;
            let values = json!({ "host_wall_ns": wall, "stream_span_ms": device_ms });
            if index < PrefillStage::BASE_COUNT {
                stages.insert(name.into(), values);
            } else {
                split.insert(name.into(), values);
            }
        }
        let mut receipt = json!({
            "completion_boundary": "existing_native_sampler_id_download",
            "stages": stages,
            "native_sampler_to_ids_host_wall_ns": self.sampler_wall_ns
                .ok_or("Packed prefill profile omitted the native sampler")?,
        });
        if self.split_engram {
            receipt["engram_wait_vs_gemm"] = json!(split);
        }
        Ok(receipt)
    }
}

/// One host capture per completed prompt, in dispatch completion order.
struct PackedFingerprintRows<'a> {
    rows: &'a [usize],
    captures: &'a mut [PrefillCapture],
}

impl PackedFingerprintRows<'_> {
    fn bf16(
        &mut self,
        layer: Option<usize>,
        name: &'static str,
        source: layer0::ResidualRows<'_>,
        n: usize,
        hidden: usize,
    ) -> Result<(), String> {
        let row_bytes = hidden * size_of::<u16>();
        for (&row, capture) in self.rows.iter().zip(&mut *self.captures) {
            let bits = match source {
                layer0::ResidualRows::Bf16(bits) if bits.len() == n * row_bytes => {
                    bits[row * row_bytes..(row + 1) * row_bytes].to_vec()
                }
                layer0::ResidualRows::Staged(buffer)
                    if buffer.dtype == dtype::BF16 && buffer.shape == [n, hidden]
                        && buffer.bytes_len() == n * row_bytes && buffer.is_contiguous() =>
                {
                    buffer.download_at(row * row_bytes, row_bytes)?
                }
                _ => return Err(format!("Packed fingerprint {name} requires {n} contiguous BF16 rows")),
            };
            let bytes = tapio::bf16_as_f32_tap(name, &[1, hidden], &bits).bytes;
            if let Some(layer) = layer {
                capture.layers.entry(layer).or_default().insert(name, bytes);
            } else {
                capture.out_norm = Some(bytes);
            }
        }
        Ok(())
    }

    fn layer_output(
        &mut self,
        layer: usize,
        step: &str,
        n: usize,
        geo: &Geo,
        scratch: &Scratch,
    ) -> Result<(), String> {
        let (name, key) = match step {
            "s3_attn_norm" => ("t01_mhc_pre_out", "attn_normed"),
            "s14_out_proj" => ("t11_attn_out", "attn_out"),
            "s18_moe" => ("t12_moe_out", "moe_out"),
            "s12_context" => {
                let context = layer0::scratch_get(scratch, "context_fp8")?;
                let group_width = layer0::MlaPlan::group_size(geo) * geo.head_dim;
                let row_bytes = geo.o_groups * group_width;
                if context.dtype != dtype::FP8_E4M3
                    || context.shape != [n, geo.o_groups, group_width]
                    || context.bytes_len() != n * row_bytes
                    || !context.is_contiguous()
                {
                    return Err("Packed fingerprint context is not the original storage-order FP8 tap".into());
                }
                for (&row, capture) in self.rows.iter().zip(&mut *self.captures) {
                    let bytes = context.download_at(row * row_bytes, row_bytes)?;
                    capture.layers.entry(layer).or_default().insert("t09_context", bytes);
                }
                return Ok(());
            }
            _ => return Ok(()),
        };
        self.bf16(
            Some(layer),
            name,
            layer0::ResidualRows::Staged(layer0::scratch_get(scratch, key)?),
            n,
            geo.hidden,
        )
    }
}

fn historical_n512_lane_rows(lane: usize, ratio: usize) -> Result<Range<usize>, String> {
    if lane >= HISTORICAL_N512_WIDTH || !matches!(ratio, 1 | 2) {
        return Err("Invalid historical N512 lane or compressor ratio".into());
    }
    let rows = HISTORICAL_N512_ROWS / ratio;
    Ok(lane * rows..(lane + 1) * rows)
}

fn historical_n512_bf16_rows(
    buffer: &Buffer, lane: usize, ratio: usize, columns: usize,
) -> Result<Vec<u8>, String> {
    let rows = historical_n512_lane_rows(lane, ratio)?;
    let total = HISTORICAL_N512_WIDTH * HISTORICAL_N512_ROWS / ratio;
    if buffer.dtype != dtype::BF16 || buffer.shape != [total, columns]
        || !buffer.is_device() || !buffer.is_contiguous()
    {
        return Err("Historical N512 capture requires the original contiguous BF16 rows".into());
    }
    let stride = columns * size_of::<u16>();
    buffer.download_at(rows.start * stride, rows.len() * stride)
}

fn historical_n512_pre_rope_bytes(
    host: Vec<u8>, device: Option<Buffer>, rows: usize,
) -> Result<Vec<u8>, String> {
    let want = rows.checked_mul(KV_HEAD_DIM * size_of::<u16>())
        .ok_or("Historical compressor pre-RoPE byte count overflow")?;
    let bytes = match (host, device) {
        // Reference arithmetic returns the old entry's host readback.
        (host, None) => host,
        (host, Some(buffer)) if host.is_empty()
            && buffer.shape == [rows, KV_HEAD_DIM] && buffer.dtype == dtype::BF16
            && buffer.is_device() && buffer.is_contiguous() && buffer.bytes_len() == want =>
        {
            buffer.download()?
        }
        _ => return Err("Historical compressor has inconsistent pre-RoPE ownership or layout".into()),
    };
    if want == 0 || bytes.len() != want {
        return Err(format!("Historical compressor pre-RoPE has {} bytes, expected {want}", bytes.len()));
    }
    Ok(bytes)
}

fn full_logits_host_top2(
    logits: &[u8],
    rows: usize,
    vocab: usize,
    completed_rows: &[usize],
) -> Result<Vec<usize>, String> {
    let row_bytes = vocab
        .checked_mul(size_of::<f32>())
        .filter(|&bytes| bytes != 0)
        .ok_or("Invalid packed FP32 logits row size")?;
    if rows.checked_mul(row_bytes) != Some(logits.len()) {
        return Err("Packed FP32 logits readback did not cover the dispatch".into());
    }
    completed_rows
        .iter()
        .map(|&row| {
            if row >= rows {
                return Err("Completed prompt row is outside the packed logits".into());
            }
            let top = top2_row(&logits[row * row_bytes..(row + 1) * row_bytes])?;
            if top.nonfinite != 0 {
                return Err("Completed prompt contains nonfinite FP32 logits".into());
            }
            Ok(top.top1)
        })
        .collect()
}

pub(in crate::decode40) struct PackedPrefillRequest<'a> {
    pub(in crate::decode40) request: usize,
    pub(in crate::decode40) slot: usize,
    pub(in crate::decode40) prompt: &'a [usize],
    pub(in crate::decode40) tokens: Range<usize>,
}

/// The YOCO role of one packed prefill dispatch under `DS41F_R11_YOCO_KEEP`.
/// `Producer` rows lie before each prompt's keep rectangle and run layers 0..19 plus the
/// boundary layer's shared-KV write; `Tail` rows are exactly the rectangle and run all
/// layers, with the consumer layers' SWA visibility bounded by the rectangle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum YocoDispatch {
    Off,
    Producer,
    Tail,
}

/// Request id of a placeholder prefill row (a rank without prompt work joining an
/// elected prefill round on its private placeholder engine).
pub(in crate::decode40) const R11_PLACEHOLDER_REQUEST: usize = usize::MAX;

thread_local! {
    /// The YOCO kind elected for the current prefill round across the DP8 group
    /// (`Some(true)` = every rank producer-only). `None` outside continuous batching.
    static R11_YOCO_ELECTION: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

pub(in crate::decode40) fn set_r11_yoco_election(producer_only: Option<bool>) {
    R11_YOCO_ELECTION.with(|cell| cell.set(producer_only));
}

/// The rank-local kind. A placeholder round counts as producer-only, so it never forces
/// the group into a full dispatch.
fn yoco_local(requests: &[PackedPrefillRequest<'_>], keep: usize) -> Result<YocoDispatch, String> {
    if keep == 0 {
        return Ok(YocoDispatch::Off);
    }
    if requests.iter().any(|request| request.request == R11_PLACEHOLDER_REQUEST) {
        return if requests.len() == 1 {
            Ok(YocoDispatch::Producer)
        } else {
            Err("A placeholder prefill must be alone in its dispatch".into())
        };
    }
    let (mut producer, mut tail) = (0, 0);
    for request in requests {
        let len = request.prompt.len();
        // A short prompt is all tail (split 0) when admitted.
        let split = match len.checked_sub(yoco_tail_rows(keep)).filter(|&split| split > 0) {
            Some(split) => split,
            None if crate::decode40::decode_scheduler::r11_short_prompt_tail() => 0,
            None => return Err("YOCO truncation needs a prompt longer than the tail".into()),
        };
        // Prefix cache (`DecodeScheduler::submit_cached`): a tail may start at the page boundary
        // below `split`. Its extra rows lie before the keep rectangle (`len - keep`), as the
        // tail's own first rows do: the kept rows and decode's window never read their consumer
        // rows, and their shared KV is the producer's.
        let page_start = split / crate::layer0::KV_ALLOCATION_PAGE * crate::layer0::KV_ALLOCATION_PAGE;
        if request.tokens.end <= split {
            producer += 1;
        } else if request.tokens == (split..len) || request.tokens == (page_start..len)
            // `DS41F_OSS_SHORT_PROMPT_MAX`: a prompt up to that length runs whole as its tail.
            || (request.tokens == (0..len) && crate::decode40::decode_scheduler::r11_short_prompt_tail()
                && len <= crate::decode40::decode_scheduler::r11_short_prompt_max())
        {
            tail += 1;
        } else {
            return Err("YOCO packed prefill rows straddle the keep rectangle".into());
        }
    }
    match (producer, tail) {
        (1.., 0) => Ok(YocoDispatch::Producer),
        (0, 1..) => Ok(YocoDispatch::Tail),
        _ => Err("YOCO packed prefill dispatch mixes producer-only and tail rows".into()),
    }
}

/// The kind this rank executes. When some rank needs a full dispatch, producer rows run
/// all 40 layers (`Off`): their shared KV is the same and the consumer ring rows they add
/// are overwritten by the prompt's own tail before any kept row could read them.
fn yoco_dispatch(requests: &[PackedPrefillRequest<'_>], keep: usize) -> Result<YocoDispatch, String> {
    let local = yoco_local(requests, keep)?;
    let placeholder = requests.iter().any(|request| request.request == R11_PLACEHOLDER_REQUEST);
    match (R11_YOCO_ELECTION.with(std::cell::Cell::get), local) {
        (_, YocoDispatch::Off) => Ok(YocoDispatch::Off),
        (None, _) if placeholder => Err("A placeholder prefill needs an elected YOCO kind".into()),
        (None, kind) => Ok(kind),
        (Some(true), YocoDispatch::Producer) => Ok(YocoDispatch::Producer),
        (Some(true), YocoDispatch::Tail) => Err("Elected producer-only YOCO kind but this rank has a tail".into()),
        (Some(false), YocoDispatch::Producer) => Ok(YocoDispatch::Off),
        (Some(false), YocoDispatch::Tail) => Ok(YocoDispatch::Tail),
    }
}

/// The DP8 vote flag: every rank must agree, because a producer-only dispatch runs only
/// 20 of the 40 EP8 MoE collectives.
pub(in crate::decode40) fn yoco_producer_only(requests: &[PackedPrefillRequest<'_>]) -> Result<bool, String> {
    Ok(yoco_local(requests, r11_yoco_keep()?)? == YocoDispatch::Producer)
}

struct PartialPrefill {
    request: usize,
    rows: usize,
    prompt_rows: usize,
    /// The hash of `prompt[..rows]` the next chunk's `validate` compares its prefix against.
    prefix_hash: PrefixHash,
    /// Rows at the front of the prompt whose token ids `validate` has already checked against
    /// the vocabulary (`rows` after a committed chunk; 0 after a cache install, whose prefix no
    /// dispatch of this request has checked).
    checked: usize,
}

#[derive(Default)]
pub(in crate::decode40) struct PackedPrefillProgress {
    pending: BTreeMap<usize, PartialPrefill>,
    stage_profile: Option<PrefillStageProfile>,
}

impl PackedPrefillProgress {
    /// Abort: drop the partial prefill of `slot` (its request was
    /// aborted while waiting); true when there was one.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(in crate::decode40) fn forget(&mut self, slot: usize) -> bool {
        self.pending.remove(&slot).is_some()
    }

    fn validate(
        &self,
        requests: &[PackedPrefillRequest<'_>],
        slots: usize,
        max_context: usize,
        vocab: usize,
    ) -> Result<(), String> {
        if requests.is_empty() || requests.len() > slots {
            return Err("Packed prefill has no usable request batch".into());
        }
        let mut ids = BTreeSet::new();
        let mut owners = BTreeSet::new();
        for request in requests {
            let range = &request.tokens;
            // A continuation's earlier rows were checked by the dispatches that ran them, and the
            // prefix hash below says they are unchanged: only the rows not checked yet are scanned,
            // so over a prompt's chunks the scan is linear in its length, not quadratic.
            let checked = self
                .pending
                .get(&request.slot)
                .filter(|pending| pending.request == request.request)
                .map_or(0, |pending| pending.checked.min(range.end));
            if request.slot >= slots
                || range.start >= range.end
                || range.end > request.prompt.len()
                || request.prompt.len() >= max_context
                || request.prompt[checked..range.end].iter().any(|&id| id >= vocab && !crate::layer0::is_image_id(id))
                || !ids.insert(request.request)
                || !owners.insert(request.slot)
            {
                return Err("Invalid packed prefill request or aliased request slot".into());
            }
            if let Some(pending) = self.pending.get(&request.slot) {
                if pending.request != request.request
                    || pending.rows != range.start
                    || pending.prompt_rows != request.prompt.len()
                    || pending.prefix_hash != PrefixHash::of(&request.prompt[..range.start])
                {
                    return Err(
                        "Packed prefill continuation differs from its cached request prefix".into(),
                    );
                }
            } else if range.start != 0
                || self
                    .pending
                    .values()
                    .any(|pending| pending.request == request.request)
            {
                return Err(
                    "Packed prefill continuation must use the slot that owns its prefix".into(),
                );
            }
        }
        Ok(())
    }

    fn commit(&mut self, requests: &[PackedPrefillRequest<'_>]) {
        for request in requests {
            if request.tokens.end == request.prompt.len() {
                self.pending.remove(&request.slot);
            } else {
                // `validate` has just matched the slot's hash against `[..tokens.start]`, so a
                // continuation extends it by this chunk alone; a first chunk hashes from the start.
                let prefix_hash = match self.pending.get(&request.slot) {
                    Some(pending) if pending.request == request.request && pending.rows == request.tokens.start => {
                        pending.prefix_hash.extend(request.tokens.start, &request.prompt[request.tokens.clone()])
                    }
                    _ => PrefixHash::of(&request.prompt[..request.tokens.end]),
                };
                self.pending.insert(
                    request.slot,
                    PartialPrefill {
                        request: request.request,
                        rows: request.tokens.end,
                        prompt_rows: request.prompt.len(),
                        prefix_hash,
                        checked: request.tokens.end,
                    },
                );
            }
        }
    }
}

/// Cache-hit check (`DS41F_OSS_SNAPSHOT_REPLAY`, experiment only): what a replayed
/// request receives from the snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::decode40) enum OssInstall {
    /// The C3 cache components `[Full, State]`: the main-KV and index-K pages of `[0, H)` of
    /// the four source layers, and the producer layers' (`0..YOCO_BOUNDARY_LAYER`) SWA rings.
    Spec,
    /// Negative control: the same pages; the producer rings are cleared.
    NoRing,
    /// Diagnostic superset: also the consumer rings and the ratio-2 compressor states.
    Full,
    /// Second negative control: the same pages; B's rings are left as the slot had them.
    Stale,
}

impl OssInstall {
    fn label(self) -> &'static str {
        match self {
            Self::Spec => "spec",
            Self::NoRing => "noring",
            Self::Full => "full",
            Self::Stale => "stale",
        }
    }
}

/// Cache-hit check: one request's cache state at a forced producer cut H, held outside
/// the engine's slots (the slot itself keeps prefilling past H).
pub(in crate::decode40) struct OssSnapshot {
    request: usize,
    slot: usize,
    rows: usize,
    prefix_hash: PrefixHash,
    /// Per source layer: the `[0, H)` main-KV pages and index-K pages.
    pages: BTreeMap<usize, (Buffer, Buffer)>,
    /// Every layer's SWA state block at H.
    rings: Vec<Buffer>,
    /// The ratio-2 sources' compressor state rows at H.
    compressors: BTreeMap<usize, Buffer>,
}

/// Copy `len` bytes into a fresh device buffer outside the slot pools.
fn oss_capture(source: &Buffer, offset: usize, len: usize) -> Result<Buffer, String> {
    let mut copy = crate::allocpool::outside_slots(|| Buffer::zeros(&[len], dtype::U8));
    if !copy.is_device() || !source.is_device() {
        return Err("OSS snapshot buffers must be device buffers".into());
    }
    copy.copy_from(source, offset, 0, len)?;
    Ok(copy)
}

fn oss_span(source: &Buffer, target: &Buffer, offset: usize, len: usize) -> Result<ds41f_shim::DeviceByteSpan, String> {
    Ok(ds41f_shim::DeviceByteSpan {
        source: source.address() as *const _,
        target: (target.address() + offset) as *const _,
        bytes: i64::try_from(len).map_err(|error| error.to_string())?,
    })
}

impl NativeDecodeBatch {
    /// Cache-hit check: capture a slot's state right after its prefill chunk ended at
    /// `prompt.len()` (a forced cut H, a multiple of 128): the `[0, H)` pages of every source
    /// layer, every layer's SWA state block and the ratio-2 compressor states.
    pub(in crate::decode40) fn oss_take_snapshot(
        &self,
        slot: usize,
        request: usize,
        prefix: &[usize],
    ) -> Result<OssSnapshot, String> {
        let rows = prefix.len();
        let pages = rows / layer0::KV_ALLOCATION_PAGE;
        if self.prefill_baseline.is_some()
            || slot >= self.positions.len()
            || rows == 0
            || rows % layer0::KV_ALLOCATION_PAGE != 0
            || pages > self.pages_per_slot
        {
            return Err("An OSS snapshot needs a slot whose chunk ended at a 128-aligned cut".into());
        }
        let state = crate::decode40::resident_graph::swa_seed_state_slot(&self.swa_geo, slot)?;
        cudamem::device_sync()?;
        let first = slot * self.pages_per_slot;
        let mut page_copies = BTreeMap::new();
        let mut compressors = BTreeMap::new();
        for (&layer, source) in &self.sources {
            let main = oss_capture(&source.main.bytes, first * source.main.block_stride, pages * source.main.block_stride)?;
            let stride = source.index_stride();
            let index = oss_capture(&source.index, first * stride, pages * stride)?;
            page_copies.insert(layer, (main, index));
            if let Some(compressor) = &source.compressor {
                let len = compressor.bytes_len() / self.positions.len();
                compressors.insert(layer, oss_capture(compressor, slot * len, len)?);
            }
        }
        let rings = self
            .swa
            .iter()
            .map(|cache| oss_capture(&cache.bytes, state * cache.geo.block_stride, cache.geo.block_stride))
            .collect::<Result<Vec<_>, String>>()?;
        cudamem::device_sync()?;
        Ok(OssSnapshot {
            request,
            slot,
            rows,
            prefix_hash: PrefixHash::of(prefix),
            pages: page_copies,
            rings,
            compressors,
        })
    }

    /// Cache-hit check: install a snapshot into `slot` for `request`, whose prompt starts
    /// with the snapshot's prefix; its prefill then continues at H on that slot.
    pub(in crate::decode40) fn oss_install_snapshot(
        &mut self,
        snapshot: &OssSnapshot,
        slot: usize,
        request: usize,
        prompt: &[usize],
        mode: OssInstall,
        progress: &mut PackedPrefillProgress,
    ) -> Result<Value, String> {
        let rows = snapshot.rows;
        let pages = rows / layer0::KV_ALLOCATION_PAGE;
        if slot >= self.positions.len()
            || progress.pending.contains_key(&slot)
            || progress.pending.values().any(|pending| pending.request == request)
            || prompt.len() <= rows
            || PrefixHash::of(&prompt[..rows]) != snapshot.prefix_hash
            || !snapshot.pages.keys().eq(self.sources.keys())
            || snapshot.rings.len() != self.swa.len()
        {
            return Err("An OSS snapshot install needs a free slot and the snapshot's own prompt prefix".into());
        }
        let state = crate::decode40::resident_graph::swa_seed_state_slot(&self.swa_geo, slot)?;
        // KV arena: the copied pages must be mapped before the copy.
        self.grow_kv_slot(slot, rows)?;
        cudamem::device_sync()?;
        let first = slot * self.pages_per_slot;
        let mut spans = Vec::new();
        let (mut page_bytes, mut ring_bytes, mut cleared_ring_bytes, mut compressor_bytes) = (0, 0, 0, 0);
        let mut ring_layers = Vec::new();
        for (&layer, target) in &mut self.sources {
            let (main, index) = &snapshot.pages[&layer];
            let main_offset = first * target.main.block_stride;
            let index_stride = target.index_stride();
            let index_offset = first * index_stride;
            if main.bytes_len() != pages * target.main.block_stride
                || index.bytes_len() != pages * index_stride
            {
                return Err(format!("OSS snapshot pages differ in size at layer {layer}"));
            }
            target.main.bytes.copy_from(main, 0, main_offset, main.bytes_len())?;
            target.index.copy_from(index, 0, index_offset, index.bytes_len())?;
            spans.push(oss_span(main, &target.main.bytes, main_offset, main.bytes_len())?);
            spans.push(oss_span(index, &target.index, index_offset, index.bytes_len())?);
            page_bytes += main.bytes_len() + index.bytes_len();
            if mode == OssInstall::Full {
                if let (Some(target), Some(saved)) = (&mut target.compressor, snapshot.compressors.get(&layer)) {
                    let offset = slot * saved.bytes_len();
                    target.copy_from(saved, 0, offset, saved.bytes_len())?;
                    spans.push(oss_span(saved, target, offset, saved.bytes_len())?);
                    compressor_bytes += saved.bytes_len();
                }
            }
        }
        for (layer, (cache, saved)) in self.swa.iter_mut().zip(&snapshot.rings).enumerate() {
            let stride = cache.geo.block_stride;
            let offset = state * stride;
            let producer = layer < YOCO_BOUNDARY_LAYER;
            match (mode, producer) {
                (OssInstall::NoRing, true) => {
                    clear_device_span(&cache.bytes, offset, stride)?;
                    cleared_ring_bytes += stride;
                }
                (OssInstall::Full, _) | (OssInstall::Spec, true) => {
                    cache.bytes.copy_from(saved, 0, offset, stride)?;
                    spans.push(oss_span(saved, &cache.bytes, offset, stride)?);
                    ring_bytes += stride;
                    ring_layers.push(layer);
                }
                _ => {}
            }
        }
        let stream = cudamem::copy_stream();
        if !unsafe { ds41f_shim::device_bytes_equal(&spans, stream) }? {
            return Err("OSS snapshot install changed copied bytes".into());
        }
        cudamem::device_sync()?;
        progress.pending.insert(
            slot,
            PartialPrefill {
                request,
                rows,
                prompt_rows: prompt.len(),
                prefix_hash: snapshot.prefix_hash,
                checked: 0,
            },
        );
        self.positions[slot] = None;
        Ok(json!({
            "mode": mode.label(),
            "split_at": rows,
            "a_index": snapshot.request,
            "a_slot": snapshot.slot,
            "b_index": request,
            "b_slot": slot,
            "pages_copied": pages * self.sources.len(),
            "page_bytes": page_bytes,
            "ring_layers": ring_layers,
            "ring_bytes": ring_bytes,
            // Rows of all copied rings (serve-prep's judge: 20 x 134 = 2680 for mode 1).
            "ring_rows_copied": ring_layers.len() * self.swa_geo.ring,
            "cleared_ring_bytes": cleared_ring_bytes,
            "compressor_bytes": compressor_bytes,
            "verified_spans": spans.len(),
            "all_bytes_exact": true,
        }))
    }
}

impl NativeDecodeBatch {
    /// Prefix cache: the `(destination, source, bytes)` copies between `slot`'s
    /// first pages and the cache pages `cache_pages` (main KV and index-K of every source layer,
    /// runs of consecutive pages merged), and between the slot's producer SWA rings and the
    /// snapshot slot. `into_slot` picks the direction.
    fn prefix_cache_copies(
        &self, slot: usize, cache_pages: &[u32], state_slot: u32, into_slot: bool,
    ) -> Result<Vec<(usize, usize, usize)>, String> {
        self.prefix_cache_copies_from(slot, cache_pages, 0, state_slot, into_slot)
    }

    /// `prefix_cache_copies` for the pages from `from` on only (`cache_pages[from..]`, the slot's
    /// pages at the same places): the pages before `from` are not touched.
    fn prefix_cache_copies_from(
        &self, slot: usize, cache_pages: &[u32], from: usize, state_slot: u32, into_slot: bool,
    ) -> Result<Vec<(usize, usize, usize)>, String> {
        let store = self.prefix_cache.as_ref().ok_or("This engine holds no prefix cache (reserve_prefix_cache)")?;
        let geometry = store.geometry;
        if slot >= self.positions.len() || cache_pages.len() > self.pages_per_slot
            || cache_pages.iter().any(|&page| page as usize >= geometry.pages)
            || state_slot as usize >= geometry.state_slots || from > cache_pages.len()
        {
            return Err("Prefix cache pages or snapshot slot out of range".into());
        }
        let first = slot * self.pages_per_slot;
        let mut copies = Vec::new();
        let mut push = |slot_base: usize, cache_base: usize, len: usize| {
            copies.push(if into_slot { (slot_base, cache_base, len) } else { (cache_base, slot_base, len) });
        };
        for (&layer, source) in &self.sources {
            let (main, stride) = store.main.get(&layer).ok_or("Prefix cache has no pool for a source layer")?;
            let (index, index_stride) = store.index.get(&layer).ok_or("Prefix cache has no pool for a source layer")?;
            if *stride != source.main.block_stride || *index_stride != source.index_stride() {
                return Err(format!("Prefix cache page stride differs at layer {layer}"));
            }
            let index_stride = *index_stride;
            let mut page = from;
            while page < cache_pages.len() {
                let mut run = 1;
                while page + run < cache_pages.len() && cache_pages[page + run] == cache_pages[page] + run as u32 {
                    run += 1;
                }
                let cache_page = cache_pages[page] as usize;
                push(source.main.bytes.address() + (first + page) * stride, main.address() + cache_page * stride, run * stride);
                push(source.index.address() + (first + page) * index_stride, index.address() + cache_page * index_stride,
                     run * index_stride);
                page += run;
            }
        }
        let state = crate::decode40::resident_graph::swa_seed_state_slot(&self.swa_geo, slot)?;
        for (layer, ring) in store.rings.iter().enumerate() {
            let cache = self.swa.get(layer).ok_or("Prefix cache ring layer outside the engine")?;
            if cache.geo.block_stride != store.ring_stride {
                return Err("Prefix cache ring stride differs from the engine's SWA rings".into());
            }
            push(cache.bytes.address() + state * store.ring_stride, ring.address() + state_slot as usize * store.ring_stride,
                 store.ring_stride);
        }
        Ok(copies)
    }

    /// One `cudaMemcpyBatchAsync` for all of an install's or capture's copies (pages of every
    /// source layer's two pools, and the rings), which are independent by construction; the
    /// host cost was one call per copy (pcgate v1: up to 32 ms per producer dispatch with
    /// fragmented cache pages). `d2d_batch_async` falls back to ordered copies if they are not.
    fn prefix_cache_launch(copies: &[(usize, usize, usize)]) -> Result<(), String> {
        let stream = cudamem::copy_stream();
        if stream.is_null() || cudamem::capture_active() {
            return Err("Prefix cache copies run on the installed model stream, outside a capture".into());
        }
        let started = std::time::Instant::now();
        let submitted = cudamem::d2d_batch_async(copies, stream);
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        crate::kv_arena::note_host_cost(|cost| {
            cost.calls += 1;
            cost.entries += copies.len() as u64;
            cost.copy_ns += ns;
        });
        submitted
    }

    /// Prefix cache (hit install): before `request`'s first prefill row on `slot`,
    /// copy the cache pages holding its prompt rows `[0, hit)` (`hit = 128 x cache_pages.len()`)
    /// into the slot's pages and the snapshot slot into the slot's producer SWA rings, ordered on
    /// the model stream (no device sync), and record the slot's prefill as resumed at `hit` (the
    /// scheduler's `submit_cached` / `submit_resumed` continues it there).
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(in crate::decode40) fn install_prefix(
        &mut self,
        slot: usize,
        request: usize,
        prompt: &[usize],
        cache_pages: &[u32],
        state_slot: u32,
        progress: &mut PackedPrefillProgress,
    ) -> Result<(), String> {
        let hit = cache_pages.len() * layer0::KV_ALLOCATION_PAGE;
        // As for any slot the scheduler grants: the previous occupant's decode position may still
        // be recorded (it is reset below); only a partial prefill on the slot or of the request
        // makes the install invalid.
        if hit == 0 || prompt.len() <= hit || slot >= self.positions.len()
            || progress.pending.contains_key(&slot)
            || progress.pending.values().any(|pending| pending.request == request)
        {
            return Err("A prefix-cache install needs a slot without a partial prefill, a new request and a prompt longer \
                        than the hit".into());
        }
        // KV arena: the slot's pages must be mapped before the copy.
        self.grow_kv_slot(slot, hit)?;
        let copies = self.prefix_cache_copies(slot, cache_pages, state_slot, true)?;
        Self::prefix_cache_launch(&copies)?;
        if let Some(point) = self.prefix_cache.as_mut().and_then(|store| store.generated_point.get_mut(slot)) {
            *point = None;
        }
        progress.pending.insert(slot, PartialPrefill {
            request,
            rows: hit,
            prompt_rows: prompt.len(),
            prefix_hash: PrefixHash::of(&prompt[..hit]),
            checked: 0,
        });
        self.positions[slot] = None;
        Ok(())
    }

    /// Prefix cache (capture): after the dispatch that ended `slot`'s prefill
    /// chunk at `point` (`point = 128 x cache_pages.len()`), copy the slot's pages `[0, point)`
    /// into `cache_pages` and its producer SWA rings into `state_slot`, ordered on the model
    /// stream (no device sync): later work on the stream sees the copies done.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(in crate::decode40) fn capture_prefix(
        &self,
        slot: usize,
        point: usize,
        cache_pages: &[u32],
        state_slot: u32,
        progress: &PackedPrefillProgress,
    ) -> Result<(), String> {
        if point == 0 || point != cache_pages.len() * layer0::KV_ALLOCATION_PAGE
            || progress.pending.get(&slot).is_none_or(|pending| pending.rows != point)
        {
            return Err("A prefix-cache capture needs a slot whose prefill chunk ended at the point".into());
        }
        let copies = self.prefix_cache_copies(slot, cache_pages, state_slot, false)?;
        Self::prefix_cache_launch(&copies)
    }

    /// Prefix cache (continued capture): `capture_prefix` on top of a prefix the tree already
    /// holds up to `from` (128-aligned), the request's own earlier capture or another request's
    /// of the same tokens: copies only the slot's pages `[from, point)` into `cache_pages[from /
    /// 128..]` and its rings into `state_slot`, never into the tree's pages before `from`.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(in crate::decode40) fn capture_prefix_past(
        &self,
        slot: usize,
        point: usize,
        from: usize,
        cache_pages: &[u32],
        state_slot: u32,
        progress: &PackedPrefillProgress,
    ) -> Result<(), String> {
        if point == 0 || point != cache_pages.len() * layer0::KV_ALLOCATION_PAGE
            || from == 0 || !from.is_multiple_of(layer0::KV_ALLOCATION_PAGE) || from >= point
            || progress.pending.get(&slot).is_none_or(|pending| pending.rows != point)
        {
            return Err("A continued prefix-cache capture needs a slot whose prefill chunk ended at the point, past \
                        a page boundary below it".into());
        }
        let copies = self.prefix_cache_copies_from(slot, cache_pages, from / layer0::KV_ALLOCATION_PAGE, state_slot, false)?;
        Self::prefix_cache_launch(&copies)
    }

    /// Prefix cache, generated tokens (interface E2): call right after the verify step that took
    /// `slot`'s request past the 128-aligned `point`, before the next step is launched. Copies the
    /// slot's producer SWA rings into its staged ring on the model stream, so the copy runs after
    /// this step's ring writes and before the next step's.
    ///
    /// Why the staged ring is the state at `point`: the ring holds `window + backtracking` rows
    /// (128 + 6), a verify step writes rows for at most `backtracking` positions starting below
    /// `point`, so the 128 rows before `point` are all still there; rows at `point` and after
    /// (accepted or rejected candidates) are rewritten by a later request's prefill from
    /// `point` before it reads them. The ratio-2 compressor has no pending row at an even point,
    /// as at a prefill snapshot point, so nothing else is needed.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(in crate::decode40) fn snapshot_generated(&mut self, slot: usize, point: usize) -> Result<(), String> {
        check_generated_point(point, slot, self.positions.len())?;
        let store = self.prefix_cache.as_ref().ok_or("This engine holds no prefix cache (reserve_prefix_cache)")?;
        let state = crate::decode40::resident_graph::swa_seed_state_slot(&self.swa_geo, slot)?;
        let mut copies = Vec::with_capacity(store.generated.len());
        for (layer, staged) in store.generated.iter().enumerate() {
            let cache = self.swa.get(layer).ok_or("Prefix cache ring layer outside the engine")?;
            if cache.geo.block_stride != store.ring_stride {
                return Err("Prefix cache ring stride differs from the engine's SWA rings".into());
            }
            copies.push((staged.address() + slot * store.ring_stride, cache.bytes.address() + state * store.ring_stride,
                         store.ring_stride));
        }
        Self::prefix_cache_launch(&copies)?;
        if let Some(staged) = self.prefix_cache.as_mut().and_then(|store| store.generated_point.get_mut(slot)) {
            *staged = Some(point);
        }
        Ok(())
    }

    /// Prefix cache, generated tokens (interface E2): when `slot`'s request ends (before the slot
    /// is released), copy its pages `[from, point)` into `cache_pages[from / 128..]` as
    /// `capture_prefix_past` does (the pages before `from` are the tree's, which holds those
    /// tokens already; `from` may be 0), and the ring staged at `point` (`snapshot_generated`)
    /// into `state_slot`. `point` must be the slot's staged point and `128 x cache_pages.len()`.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(in crate::decode40) fn capture_generated(
        &self, slot: usize, point: usize, from: usize, cache_pages: &[u32], state_slot: u32,
    ) -> Result<(), String> {
        let store = self.prefix_cache.as_ref().ok_or("This engine holds no prefix cache (reserve_prefix_cache)")?;
        if point != cache_pages.len() * layer0::KV_ALLOCATION_PAGE
            || store.generated_point.get(slot).copied().flatten() != Some(point)
            || !from.is_multiple_of(layer0::KV_ALLOCATION_PAGE) || from > point
        {
            return Err("A generated-token capture needs the point the slot's ring was staged at, from a page \
                        boundary at or below it".into());
        }
        let mut copies =
            self.prefix_cache_copies_from(slot, cache_pages, from / layer0::KV_ALLOCATION_PAGE, state_slot, false)?;
        // prefix_cache_copies puts the ring copies last, one per producer layer; take the staged
        // rings instead of the live ones, which have moved on since `point`.
        let rings = store.rings.len();
        if copies.len() < rings {
            return Err("Prefix cache copies without their ring copies".into());
        }
        copies.truncate(copies.len() - rings);
        for (layer, staged) in store.generated.iter().enumerate() {
            copies.push((store.rings[layer].address() + state_slot as usize * store.ring_stride,
                         staged.address() + slot * store.ring_stride, store.ring_stride));
        }
        Self::prefix_cache_launch(&copies)
    }
}

/// The checks of `snapshot_generated` that need no device: a nonzero 128-aligned point and a slot
/// of the engine.
fn check_generated_point(point: usize, slot: usize, slots: usize) -> Result<(), String> {
    if point == 0 || point % layer0::KV_ALLOCATION_PAGE != 0 {
        return Err(format!("A generated-token snapshot point must be a nonzero multiple of {} (got {point})",
                           layer0::KV_ALLOCATION_PAGE));
    }
    if slot >= slots {
        return Err(format!("Slot {slot} is outside the engine's {slots} slots"));
    }
    Ok(())
}

#[cfg(test)]
mod generated_tests {
    use super::check_generated_point;

    #[test]
    fn a_generated_snapshot_point_is_a_nonzero_page_multiple_on_a_slot_of_the_engine() {
        assert!(check_generated_point(128, 0, 32).is_ok());
        assert!(check_generated_point(8192, 31, 32).is_ok());
        assert!(check_generated_point(0, 0, 32).is_err());
        assert!(check_generated_point(130, 0, 32).is_err());
        assert!(check_generated_point(256, 32, 32).is_err());
    }
}

/// A running 64-bit hash of a prompt prefix: the continuation check of a chunked prefill
/// (`PackedPrefillProgress`) and of the cache installs that start one. `commit` extends it by
/// each chunk; `validate` recomputes it over the caller's prefix and compares.
///
/// It replaced a SHA-256 of the whole prefix (the ids copied to bytes first) taken twice per
/// chunk, which is quadratic in the prompt: at 2,048-row producer chunks a 1M-token request
/// hashed about 2.1 GB, 10 s of host time with the device idle. This is an
/// internal consistency check, not an integrity one, so a 64-bit fold is enough: each step
/// `(h ^ id) * K` is a bijection of `h`, so two prefixes of the same length that differ in one
/// id always hash differently (the lengths are checked separately, `rows` and `prompt_rows`).
/// Four lanes by absolute position (the id at position `p` folds into lane `p % 4`) keep four
/// multiplies in flight and let a hash be extended from any position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrefixHash([u64; 4]);

impl PrefixHash {
    const EMPTY: Self = Self([0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344, 0xa409_3822_299f_31d0, 0x082e_fa98_ec4e_6c89]);
    /// Odd, so the multiply is a bijection.
    const K: u64 = 0x9e37_79b9_7f4a_7c15;

    fn of(ids: &[usize]) -> Self {
        Self::EMPTY.extend(0, ids)
    }

    /// The hash of `prefix ++ ids`, where `self` is the hash of a `prefix` of `start` ids.
    fn extend(self, start: usize, ids: &[usize]) -> Self {
        let mut lanes = self.0;
        let head = ((4 - start % 4) % 4).min(ids.len());
        for (i, &id) in ids[..head].iter().enumerate() {
            let lane = (start + i) % 4;
            lanes[lane] = (lanes[lane] ^ id as u64).wrapping_mul(Self::K);
        }
        let mut quads = ids[head..].chunks_exact(4);
        for quad in &mut quads {
            for lane in 0..4 {
                lanes[lane] = (lanes[lane] ^ quad[lane] as u64).wrapping_mul(Self::K);
            }
        }
        for (lane, &id) in quads.remainder().iter().enumerate() {
            lanes[lane] = (lanes[lane] ^ id as u64).wrapping_mul(Self::K);
        }
        Self(lanes)
    }
}

fn append_engram_windows(
    request: &PackedPrefillRequest<'_>,
    token_map: &crate::engram_token_map::TokenMap,
    target: &mut Vec<i64>,
) -> Result<(), String> {
    // Keep only the predecessor rows the pinned n-gram hash can see.
    let begin = request.tokens.start.saturating_sub(et::MAX_NGRAM - 1);
    let windows = model40::ngram_windows(&request.prompt[begin..request.tokens.end], token_map)?;
    let skip = (request.tokens.start - begin) * et::MAX_NGRAM;
    target.extend_from_slice(&windows[skip..]);
    Ok(())
}

/// First-logprobs diagnostic (`DS41F_P4_FIRST_LOGPROBS=<dir>`, default off): the top-20
/// logprobs (L1, T = 1) of each prompt's first token sampled at the end of the packed prefill,
/// one JSON line per prompt appended to `<dir>/rank<R>.jsonl`, keyed by the prompt's sha256 (u32
/// LE ids, the probe's `input_sha256`). The logits-level gate against DeepInfer's `top_logprobs`.
fn p4_first_logprobs_dir() -> Option<&'static str> {
    static DIR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var("DS41F_P4_FIRST_LOGPROBS").ok().filter(|dir| !dir.is_empty()))
        .as_deref()
}

thread_local! {
    /// The prompts behind the completed rows of the dispatch in flight (first-logprobs diagnostic).
    static P4_FIRST_LOGPROB_KEYS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn p4_prompt_key(prompt: &[usize]) -> String {
    let bytes: Vec<u8> = prompt.iter().flat_map(|&id| (id as u32).to_le_bytes()).collect();
    crate::tapio::sha256_hex(&bytes)
}

fn finished_rows(requests: &[PackedPrefillRequest<'_>]) -> Vec<usize> {
    let mut merged = 0;
    requests
        .iter()
        .filter_map(|request| {
            merged += request.tokens.len();
            (request.tokens.end == request.prompt.len()).then_some(merged - 1)
        })
        .collect()
}

struct RatioRows {
    positions: Buffer,
    slots: Buffer,
    start: Buffer,
    end: Buffer,
}

fn bf16_rows(buffer: &Buffer, start: usize, rows: usize) -> Buffer {
    Buffer::reinterpreted_at(
        buffer,
        start * KV_HEAD_DIM * 2,
        &[rows, KV_HEAD_DIM],
        &[KV_HEAD_DIM as i64, 1],
    )
}

fn ca_suffix_copy_bytes(ca_ratio_one_rows: usize, ca_ratio_two_rows: usize) -> usize {
    (20 * ca_ratio_one_rows + 18 * ca_ratio_two_rows) * KV_HEAD_DIM * size_of::<u16>()
}

fn prefill_kv_reuse_topology(geo: &Geo, topo: &Topology) -> bool {
    topo.layers == 40
        && topo.kv_sources == [2, 8, 14, 20]
        && geo.head_dim == KV_HEAD_DIM
        && (0..40)
            .map(|layer| geo.ratio(layer))
            .eq([0; 2].into_iter().chain([2; 18]).chain([1; 20]))
        && topo.compress_ratios.get(..40) == geo.compress_ratios.get(..40)
}

#[derive(Default)]
struct PrefillKvReuseWork {
    ca_gathers: usize,
    copies_skipped: usize,
    bytes_skipped: usize,
    segment_sources: Vec<usize>,
}

pub(in crate::decode40) fn packed_prefill_baseline_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var("DS41F_R10_PACKED_PREFILL_BASELINE").as_deref() == Ok("1"))
}

/// Request-disjoint staging rows. Decode graph bindings always refer to the
/// engine's other, independent allocation.
pub(super) struct PackedPrefillCache {
    swa: Vec<SwaCache>,
    sources: BTreeMap<usize, BatchSource>,
}

impl PackedPrefillCache {
    fn clear_slot(&mut self, slot: usize, slots: usize, pages_per_slot: usize) -> Result<(), String> {
        for cache in &self.swa {
            let bytes = cache.geo.block_stride;
            clear_device_span(&cache.bytes, slot * bytes, bytes)?;
        }
        for cache in self.sources.values() {
            let main = pages_per_slot * cache.main.block_stride;
            let index = pages_per_slot * cache.index_stride();
            clear_device_span(&cache.main.bytes, slot * main, main)?;
            clear_device_span(&cache.index, slot * index, index)?;
            if let Some(state) = &cache.compressor {
                let bytes = state.bytes_len() / slots;
                clear_device_span(state, slot * bytes, bytes)?;
            }
        }
        Ok(())
    }

    fn install_full_slot(
        &self, target: &mut NativeDecodeBatch, slot: usize,
    ) -> Result<Value, String> {
        if slot >= target.positions.len()
            || self.swa.len() != target.swa.len()
            || !self.sources.keys().eq(target.sources.keys())
        {
            return Err("Full packed seed reset requires matching, independent cache topology".into());
        }
        let mut bytes = 0;
        let mut spans = 0;
        let started = Instant::now();
        let mut copy = |dst: &mut Buffer, src: &Buffer, len: usize| -> Result<(), String> {
            let offset = slot.checked_mul(len).ok_or("Packed full-slot offset overflow")?;
            let end = offset.checked_add(len).ok_or("Packed full-slot span overflow")?;
            let before = dst.address();
            if len == 0
                || !dst.is_device()
                || !src.is_device()
                || !dst.is_contiguous()
                || !src.is_contiguous()
                || dst.shape != src.shape
                || dst.dtype != src.dtype
                || dst.bytes_len() != src.bytes_len()
                || end > dst.bytes_len()
                || before.abs_diff(src.address()) < dst.bytes_len()
            {
                return Err("Full packed seed source and destination are aliased or incompatible".into());
            }
            let expected = src.download_at(offset, len)?;
            dst.copy_from(src, offset, offset, len)?;
            let actual = dst.download_at(offset, len)?;
            if actual != expected || dst.address() != before {
                return Err("Full packed seed reset changed bytes or the decode address".into());
            }
            bytes += len;
            spans += 1;
            Ok(())
        };
        for (src, dst) in self.swa.iter().zip(&mut target.swa) {
            if src.geo != dst.geo {
                return Err("Full packed seed SWA geometry changed".into());
            }
            let len = dst.geo.block_stride;
            copy(&mut dst.bytes, &src.bytes, len)?;
        }
        for (&layer, dst) in &mut target.sources {
            let src = &self.sources[&layer];
            if src.ratio != dst.ratio
                || src.main.page != dst.main.page
                || src.main.block_stride != dst.main.block_stride
                || src.main.num_blocks != dst.main.num_blocks
            {
                return Err(format!("Full packed seed geometry changed at layer {layer}"));
            }
            let main = target.pages_per_slot * dst.main.block_stride;
            let index = target.pages_per_slot * dst.index_stride();
            copy(&mut dst.main.bytes, &src.main.bytes, main)?;
            copy(&mut dst.index, &src.index, index)?;
            match (&mut dst.compressor, &src.compressor) {
                (Some(dst), Some(src)) => {
                    let len = dst.bytes_len() / target.positions.len();
                    copy(dst, src, len)?;
                }
                (None, None) => {}
                _ => return Err(format!("Full packed seed state changed at layer {layer}")),
            }
        }
        Ok(json!({
            "policy": "packed_full_slot_host_compare_after_publication",
            "slot": slot,
            "copied_bytes": bytes,
            "comparison_d2h_bytes": 2 * bytes,
            "verified_spans": spans,
            "all_seed_bytes_exact": true,
            "all_seed_addresses_retained": true,
            "elapsed_ns": started.elapsed().as_nanos(),
            "formal_a132_compatibility": false,
        }))
    }

    fn new(geo: &Geo, decode: &NativeDecodeBatch) -> Result<Self, String> {
        crate::allocpool::outside_slots(|| {
            let swa = decode
                .swa
                .iter()
                .map(|cache| SwaCache::new(cache.geo.clone()))
                .collect();
            let sources = decode
                .sources
                .iter()
                .map(|(&layer, source)| {
                    Ok((
                        layer,
                        BatchSource {
                            ratio: source.ratio,
                            main: PackedCache::for_rows(
                                geo,
                                source.ratio,
                                source.main.num_blocks * source.main.page,
                            )?,
                            index: Buffer::zeros(&source.index.shape, source.index.dtype),
                            compressor: source
                                .compressor
                                .as_ref()
                                .map(|buffer| Buffer::zeros(&buffer.shape, buffer.dtype)),
                        },
                    ))
                })
                .collect::<Result<_, String>>()?;
            Ok(Self { swa, sources })
        })
    }

    fn install_completed(
        &self,
        decode: &mut NativeDecodeBatch,
        requests: &[&PackedPrefillRequest<'_>],
    ) -> Result<Value, String> {
        if self.swa.len() != decode.swa.len() || !self.sources.keys().eq(decode.sources.keys()) {
            return Err("Packed baseline cache topology differs from decode owner".into());
        }
        let stream = cudamem::copy_stream();
        if stream.is_null() {
            return Err("Packed baseline handoff requires the installed copy stream".into());
        }
        let mut spans = Vec::new();
        let mut bytes = 0;
        let started = Instant::now();
        let result = (|| {
            for (source, target) in self.swa.iter().zip(&mut decode.swa) {
                if source.geo != target.geo {
                    return Err("Packed baseline SWA geometry differs".into());
                }
                for request in requests {
                    let offset = request.slot * target.geo.block_stride;
                    let len = request.prompt.len().min(target.geo.ring) * target.geo.token_bytes;
                    bytes +=
                        copy_cache_span(&mut target.bytes, &source.bytes, offset, len, &mut spans)?;
                }
            }
            for (&layer, target) in &mut decode.sources {
                let source = &self.sources[&layer];
                let page = target.main.page;
                let stride = target.index_stride();
                if target.ratio != source.ratio
                    || target.main.page != source.main.page
                    || target.main.block_stride != source.main.block_stride
                    || target.main.num_blocks != source.main.num_blocks
                    || page == 0
                    || target.main.block_stride != page * PACKED_KV_BYTES_PER_TOKEN
                    || target.index.shape != [target.main.num_blocks, stride]
                {
                    return Err(format!(
                        "Packed baseline cache geometry differs at layer {layer}"
                    ));
                }
                for request in requests {
                    let rows = request.prompt.len() / target.ratio;
                    if rows.div_ceil(page) > decode.pages_per_slot {
                        return Err(format!("Packed baseline cache exceeds slot at layer {layer}"));
                    }
                    let first = request.slot * decode.pages_per_slot;
                    let main = first * target.main.block_stride;
                    bytes += copy_cache_span(
                        &mut target.main.bytes,
                        &source.main.bytes,
                        main,
                        rows * PACKED_KV_BYTES_PER_TOKEN,
                        &mut spans,
                    )?;
                    for span in index_cache_ranges(first, page, stride, rows) {
                        bytes += copy_cache_span(
                            &mut target.index,
                            &source.index,
                            span.start,
                            span.len(),
                            &mut spans,
                        )?;
                    }
                    match (&mut target.compressor, &source.compressor) {
                        (Some(target), Some(source)) => {
                            let row_bytes = target.bytes_len() / decode.positions.len();
                            bytes += copy_cache_span(
                                target,
                                source,
                                request.slot * row_bytes,
                                row_bytes,
                                &mut spans,
                            )?;
                        }
                        (None, None) => {}
                        _ => {
                            return Err(format!(
                                "Packed baseline compressor differs at layer {layer}"
                            ))
                        }
                    }
                }
            }
            // The original comparison reads the same stream after all D2D
            // copies. Both independent owners remain live through its result.
            if !unsafe { ds41f_shim::device_bytes_equal(&spans, stream) }? {
                return Err("Packed baseline cache handoff changed copied bytes".into());
            }
            Ok(json!({
                "policy": "independent_prefill_checked_copy",
                "requests": requests.len(),
                "copied_bytes": bytes,
                "verified_spans": spans.len(),
                "comparison_d2h_bytes": 1,
                "elapsed_ns": started.elapsed().as_nanos(),
                "all_seed_bytes_exact": true,
                "all_seed_addresses_retained": true,
                "formal_a132_compatibility": false,
            }))
        })();
        if let Err(error) = result {
            return match cudamem::stream_synchronize(stream) {
                Ok(()) => Err(error),
                Err(drain) => Err(format!("{error}; packed baseline copy drain: {drain}")),
            };
        }
        result
    }
}

fn clear_device_span(buffer: &Buffer, offset: usize, len: usize) -> Result<(), String> {
    if !buffer.is_device() || len == 0
        || offset.checked_add(len).is_none_or(|end| end > buffer.bytes_len())
    {
        return Err("Packed seed clear is outside its source device slot".into());
    }
    cudamem::memset((buffer.address() + offset) as *mut _, 0, len)
}

pub(in crate::decode40) fn packed_prefill_post_publication_reset_enabled() -> bool {
    std::env::var("DS41F_R10_PACKED_PREFILL_POST_PUBLICATION_RESET").as_deref() == Ok("1")
}

/// The written bytes of the index-K pages from `first_page` on that hold `rows` rows: per page
/// its live rows' values, then their scales (the page stride is `stride`).
fn index_cache_ranges(
    first_page: usize,
    page_rows: usize,
    stride: usize,
    rows: usize,
) -> impl Iterator<Item = Range<usize>> {
    (0..rows.div_ceil(page_rows)).flat_map(move |page| {
        let live = (rows - page * page_rows).min(page_rows);
        let values = (first_page + page) * stride;
        let scales = values + page_rows * 64;
        [values..values + live * 64, scales..scales + live * 4]
    })
}

fn copy_cache_span(
    target: &mut Buffer,
    source: &Buffer,
    offset: usize,
    len: usize,
    spans: &mut Vec<ds41f_shim::DeviceByteSpan>,
) -> Result<usize, String> {
    let end = offset
        .checked_add(len)
        .ok_or("Packed baseline cache span overflow")?;
    let (a, b) = (target.address(), source.address());
    if len == 0
        || !target.is_device()
        || !source.is_device()
        || a == 0
        || b == 0
        || a.abs_diff(b) < target.bytes_len()
        || target.dtype != source.dtype
        || target.shape != source.shape
        || !target.is_contiguous()
        || !source.is_contiguous()
        || target.bytes_len() != source.bytes_len()
        || end > target.bytes_len()
    {
        return Err("Packed baseline cache span is aliased or incompatible".into());
    }
    target.copy_from(source, offset, offset, len)?;
    if target.address() != a {
        return Err("Packed baseline cache handoff changed the decode allocation".into());
    }
    spans.push(ds41f_shim::DeviceByteSpan {
        source: (b + offset) as *const _,
        target: (a + offset) as *const _,
        bytes: i64::try_from(len).map_err(|error| error.to_string())?,
    });
    Ok(len)
}

impl NativeDecodeBatch {
    /// Each item is a fresh prompt assigned to one physical request slot.
    /// A failed forward leaves the batch poisoned until its owner replaces it.
    pub(in crate::decode40) fn prefill_packed_n16(
        &mut self,
        model: &mut GenerationModel,
        requests: &[BatchDecodeRequest<'_>],
    ) -> Result<(Vec<u8>, Instant, Value), String> {
        if requests
            .iter()
            .any(|request| request.ids.len() != N16_PROMPT_ROWS)
        {
            return Err("Packed N16 prefill requires 16 tokens per request".into());
        }
        let packed: Vec<_> = requests
            .iter()
            .enumerate()
            .map(|(request, row)| PackedPrefillRequest {
                request,
                slot: row.slot,
                prompt: row.ids,
                tokens: 0..N16_PROMPT_ROWS,
            })
            .collect();
        self.prefill_packed(model, &packed, &mut PackedPrefillProgress::default())
    }

    /// Apply one scheduler work unit. Final logits rows follow completed request order.
    pub(in crate::decode40) fn prefill_packed(
        &mut self,
        model: &mut GenerationModel,
        requests: &[PackedPrefillRequest<'_>],
        progress: &mut PackedPrefillProgress,
    ) -> Result<(Vec<u8>, Instant, Value), String> {
        let (output, finished, work) =
            self.prefill_packed_output(model, requests, progress, PackedPrefillTail::FinalLogits, None, None)?;
        Ok((output.logits()?, finished, work))
    }

    /// The rows supplied to the sampler correspond only to completed requests.
    pub(in crate::decode40) fn prefill_packed_sampled(
        &mut self,
        model: &mut GenerationModel,
        requests: &[PackedPrefillRequest<'_>],
        progress: &mut PackedPrefillProgress,
        sampler: &NativeSampler,
        sampling_rows: &[SamplingRow],
    ) -> Result<(Vec<usize>, Instant, Value), String> {
        let (output, finished, work) = self.prefill_packed_output(
            model,
            requests,
            progress,
            PackedPrefillTail::NativeSample(sampler, sampling_rows),
            None,
            None,
        )?;
        match output {
            DecodeBatchOutput::Tokens(tokens) => Ok((tokens, finished, work)),
            _ => Err("Expected native packed prefill sampler tokens".into()),
        }
    }

    /// Diagnostic: read all logits for this dispatch and select only finished prompts.
    pub(in crate::decode40) fn prefill_packed_full_logits(
        &mut self,
        model: &mut GenerationModel,
        requests: &[PackedPrefillRequest<'_>],
        progress: &mut PackedPrefillProgress,
    ) -> Result<(Vec<usize>, Instant, Value, Vec<PrefillCapture>), String> {
        let mut captures = Vec::new();
        let (output, finished, work) = self.prefill_packed_output(
            model,
            requests,
            progress,
            PackedPrefillTail::FullLogitsHostTop2,
            packed_prefill_post_publication_reset_enabled().then_some(&mut captures),
            None,
        )?;
        match output {
            DecodeBatchOutput::Tokens(tokens) => Ok((tokens, finished, work, captures)),
            _ => Err("Expected packed prefill host top2 tokens".into()),
        }
    }

    /// Capture the original seed inputs for two complete N512 requests in a
    /// single forward. This private diagnostic does not feed the packed cache
    /// to the old decoder.
    pub(in crate::decode40) fn prefill_historical_n512(
        &mut self,
        model: &mut GenerationModel,
        requests: &[PackedPrefillRequest<'_>; HISTORICAL_N512_WIDTH],
        original_attention: bool,
    ) -> Result<(Vec<usize>, Instant, Value, [PrefillCapture; HISTORICAL_N512_WIDTH]), String> {
        if self.graph.is_some()
            || self.positions.as_slice() != [None; HISTORICAL_N512_WIDTH]
            || self.max_context != HISTORICAL_N512_ROWS + 16
            || model.topo.kv_sources != [2, 8, 14, 20] || model.topo.layers != 40
            || requests.iter().enumerate().any(|(lane, request)| {
                request.slot != lane || request.request != lane
                    || request.prompt.len() != HISTORICAL_N512_ROWS
                    || request.tokens != (0..HISTORICAL_N512_ROWS)
            })
        {
            return Err("Historical N512 packed prefill requires two complete ordered requests in fresh slots".into());
        }
        if original_attention {
            let stream = ds41f_shim::stream::current();
            if (model.geo.hidden, model.geo.heads, model.geo.head_dim, model.geo.o_groups)
                != (5120, 64, 512, 8) || model.topo.index_sources != [2, 8, 14, 20, 24, 28, 32, 36]
                || model.weights.prefill_start != 0 || layer0::packed_sf_gemm_enabled()
                || crate::decbuf::prefill_any_named() || crate::decbuf::enabled()
                || !layer0::logits_full() || !cudamem::device_mode()
                || stream.is_null() || stream != cudamem::copy_stream()
                || cudamem::stream_is_capturing(stream)?
            {
                return Err("A132 packed diagnostic requires eager N512, original scales and full logits".into());
            }
        }
        let mut capture = HistoricalN512Capture {
            lanes: std::array::from_fn(|_| {
                let mut lane = PrefillCapture::new(HISTORICAL_N512_ROWS, HISTORICAL_N512_ROWS - 1);
                if original_attention {
                    lane.historical_taps = Some(Default::default());
                }
                lane
            }),
            native_tail_differences: Vec::new(),
            legacy: original_attention.then(|| HistoricalN512LegacyAttention::new(&model.topo)),
        };
        let (output, finished, mut work) = self.prefill_packed_output(
            model,
            requests,
            &mut PackedPrefillProgress::default(),
            PackedPrefillTail::FullLogitsHostTop2,
            None,
            Some(&mut capture),
        )?;
        work["native_tail_differences"] = json!(capture.native_tail_differences);
        if let Some(legacy) = capture.legacy.take() {
            work["legacy_attention_steps"] = json!(legacy.calls);
        }
        match output {
            DecodeBatchOutput::Tokens(tokens) if tokens.len() == HISTORICAL_N512_WIDTH =>
                Ok((tokens, finished, work, capture.lanes)),
            _ => Err("Historical N512 packed prefill did not return two tokens".into()),
        }
    }

    /// Register the images of `request` before its prompt is prefilled; the
    /// prefill that completes the prompt forgets them.
    #[allow(dead_code)] // called by the image paths of the closed loop and serve_rank
    pub(in crate::decode40) fn set_request_images(&mut self, request: usize, images: Vec<RequestImage>) {
        if images.is_empty() {
            self.request_images.remove(&request);
            self.image_encodings.forget(request);
        } else {
            self.request_images.insert(request, images);
        }
    }

    /// The image rows the dispatch covers: each image whose span meets a
    /// request's rows is run through the vision tower (the whole image, also when the YOCO tail
    /// boundary cuts it) and contributes the rows inside the dispatch.
    fn packed_images(
        &mut self, model: &mut GenerationModel, requests: &[PackedPrefillRequest<'_>],
    ) -> Result<Option<PackedImages>, String> {
        if requests.iter().all(|request| !self.request_images.contains_key(&request.request)) {
            return Ok(None);
        }
        let vision = model.vision.as_mut().ok_or("An image request needs DS41F_P4_IMAGES=1")?;
        let n: usize = requests.iter().map(|request| request.tokens.len()).sum();
        let mut images = PackedImages { copies: Vec::new(), mask: vec![0; n] };
        let mut offset = 0;
        for request in requests {
            for image in self.request_images.get(&request.request).into_iter().flatten() {
                let span = image.start..image.start + vision.span_rows(image.source.0, image.source.1);
                let start = span.start.max(request.tokens.start);
                let end = span.end.min(request.tokens.end);
                if start >= end {
                    continue;
                }
                // Diagnostics (`DS41F_P4_VISION_OVERRIDE=DIR`): take the span rows from
                // DIR/span_{width}x{height}.bf16 (e.g. DeepInfer's own encoding) instead of the tower.
                let cached = self.image_encodings.get(request.request, image.start);
                let rows = if let Some(rows) = &cached {
                    Rc::clone(rows)
                } else { Rc::new(match std::env::var("DS41F_P4_VISION_OVERRIDE") {
                    Ok(dir) => {
                        let path = std::path::Path::new(&dir).join(format!("span_{}x{}.bf16", image.width, image.height));
                        let bytes = std::fs::read(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
                        let span_rows = span.end - span.start;
                        if bytes.len() != span_rows * model.geo.hidden * 2 {
                            return Err(format!("{}: {} bytes for {span_rows} rows", path.display(), bytes.len()));
                        }
                        Buffer::from_bytes(&[span_rows, model.geo.hidden], dtype::BF16, bytes)
                    }
                    Err(_) => {
                        // Diagnostics (`DS41F_P4_VISION_TIMING=1`): one line per image the tower runs, keyed by
                        // the rank-local request index and the image's first prompt row.
                        let timed = std::env::var("DS41F_P4_VISION_TIMING").as_deref() == Ok("1");
                        let started = if timed {
                            crate::cudamem::stream_synchronize(ds41f_shim::stream::current())?;
                            Some(Instant::now())
                        } else {
                            None
                        };
                        let rows = vision.encode(image.rgb.as_ref().clone(), image.width, image.height, image.source)?;
                        if let Some(started) = started {
                            crate::cudamem::stream_synchronize(ds41f_shim::stream::current())?;
                            let line = format!(
                                "DS41F-P4-VISION-IMAGE rank={} request={} start={} size={}x{} span_rows={} dispatch_rows={}..{} ms={:.1}\n",
                                std::env::var("DS41F_RANK").unwrap_or_default(), request.request, image.start,
                                image.width, image.height, span.end - span.start, request.tokens.start, request.tokens.end,
                                started.elapsed().as_secs_f64() * 1e3
                            );
                            use std::io::Write;
                            let _ = std::io::stderr().lock().write_all(line.as_bytes());
                        }
                        rows
                    }
                }) };
                // A later dispatch of this request still covers rows of the image: keep it (once).
                if end < span.end {
                    if cached.is_none() {
                        let bytes = rows.bytes_len();
                        self.image_encodings.insert(request.request, image.start, Rc::clone(&rows), bytes);
                    }
                } else if cached.is_some() {
                    self.image_encodings.remove(request.request, image.start);
                }
                // Diagnostics (`DS41F_P4_DUMP_VISION=DIR`): the span rows of each image, bf16.
                if let Ok(dir) = std::env::var("DS41F_P4_DUMP_VISION") {
                    let bytes = rows.download_at(0, rows.bytes_len())?;
                    let rank = std::env::var("DS41F_RANK").unwrap_or_default();
                    let path = std::path::Path::new(&dir).join(format!("rank{rank}_request{}_start{}.bf16", request.request, image.start));
                    std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&path, bytes))
                        .map_err(|err| format!("dump {}: {err}", path.display()))?;
                }
                let row = offset + start - request.tokens.start;
                images.mask[row..row + end - start].fill(1);
                images.copies.push((row, rows, start - span.start..end - span.start));
            }
            offset += request.tokens.len();
        }
        for request in requests.iter().filter(|request| request.tokens.end == request.prompt.len()) {
            self.request_images.remove(&request.request);
            self.image_encodings.forget(request.request);
        }
        Ok(Some(images))
    }

    fn prefill_packed_output(
        &mut self,
        model: &mut GenerationModel,
        requests: &[PackedPrefillRequest<'_>],
        progress: &mut PackedPrefillProgress,
        tail: PackedPrefillTail<'_>,
        captures: Option<&mut Vec<PrefillCapture>>,
        historical: Option<&mut HistoricalN512Capture>,
    ) -> Result<(DecodeBatchOutput, Instant, Value), String> {
        if self.draft_pending() {
            return Err("A packed prefill cannot run before the pending draft step is read back".into());
        }
        // The dispatch's context geometry: a long prompt's chunks (the scheduler runs them alone)
        // select over the process tier, every other dispatch over the short tier as on that tier.
        let _geometry = layer0::PrefillGeometry::enter(layer0::Geometry::for_context(
            requests.iter().map(|request| request.prompt.len()).max().unwrap_or(0),
        ));
        // A prefill between a graph's warm walk and its capture voids the warm.
        super::decode_batch_graph::bump_dispatch_epoch();
        // The allocation pool's hot reserve (`DS41F_ALLOC_POOL_KEEP_HOT_MB`, a no-op when off):
        // the blocks this dispatch hands out are the ones it may keep beyond its ceiling.
        crate::allocpool::begin_producer_dispatch();
        // KV arena: map each request's pages through the rows this dispatch writes.
        for request in requests {
            // DS41F_KV_ARENA_MAP_PROMPT: the whole prompt's pages on the first chunk.
            let rows = if super::kv_arena_map_prompt() { request.prompt.len() } else { request.tokens.end };
            self.grow_kv_slot(request.slot, rows)?;
        }
        if self.failed
            || model.retained_graph.is_some()
            || self.native_kv.is_none()
            || std::env::var("DS41F_R10_BATCH_FIRST_DIFF").as_deref() == Ok("1")
            || (historical.is_none() && !model40::native_decode_index_k_enabled())
            || !layer0::session_lifetime_enabled()
        {
            return Err(
                "Packed prefill requires a native eager batch and a resident EP session".into(),
            );
        }
        // Bind the DSpark feature state before any staging or copy region.
        let dspark = self.bind_dspark(&mut model.weights)?;
        // The draft's persistent state is allocated here, at the first prefill,
        // before any decode graph's warm walk (see `ensure_draft_state`).
        self.ensure_draft_state(&model.geo, &mut model.weights)?;
        if dspark.is_some()
            && (packed_prefill_baseline_enabled() || packed_prefill_post_publication_reset_enabled()
                || historical.is_some())
        {
            return Err("DSpark draft rings require the shared packed prefill/decode cache owner".into());
        }
        progress.validate(
            requests,
            self.positions.len(),
            self.max_context,
            model.geo.vocab,
        )?;
        let baseline = packed_prefill_baseline_enabled();
        let defer_reset = packed_prefill_post_publication_reset_enabled();
        if super::prefill_batch_kernels::original_ca_requested()?
            && (baseline || defer_reset || historical.is_some())
        {
            return Err("Original CA pages require the packed prefill/decode shared cache owner".into());
        }
        if historical.is_some() && (baseline || defer_reset || captures.is_some()) {
            return Err("Historical N512 needs its own full capture".into());
        }
        if defer_reset && (baseline || !matches!(tail, PackedPrefillTail::FullLogitsHostTop2)) {
            return Err("Post-publication reset requires the packed full-logits diagnostic".into());
        }
        let completed = finished_rows(requests);
        if p4_first_logprobs_dir().is_some() {
            let keys = requests.iter().filter(|request| request.tokens.end == request.prompt.len())
                .map(|request| p4_prompt_key(request.prompt)).collect();
            P4_FIRST_LOGPROB_KEYS.with(|cell| *cell.borrow_mut() = keys);
        }
        let fingerprints = captures.filter(|_| !completed.is_empty()).map(|captures| {
            captures.resize_with(completed.len(), || PrefillCapture::new(1, 0));
            PackedFingerprintRows { rows: &completed, captures }
        });
        if let PackedPrefillTail::NativeSample(_, rows) = tail {
            let expected = requests
                .iter()
                .filter(|request| request.tokens.end == request.prompt.len());
            if rows.len() != completed.len()
                || rows
                    .iter()
                    .zip(expected)
                    .any(|(row, request)| row.context_len != request.prompt.len())
            {
                return Err(
                    "Packed prefill sampler rows must match completed prompt order and lengths"
                        .into(),
                );
            }
        }
        let profiling = matches!(tail, PackedPrefillTail::NativeSample(..))
            && PrefillStageProfile::enabled_for_rank()
            && matches!(requests, [request] if request.prompt.len() == 1024 && request.tokens == (0..1024))
            && !baseline
            && model.weights.native_engram().is_some()
            && model.topo.engram.as_slice() == et::LAYERS.as_slice();
        if profiling && progress.stage_profile.is_none() {
            progress.stage_profile = Some(PrefillStageProfile::new()?);
        }
        let mut profile = if profiling {
            progress.stage_profile.as_mut()
        } else {
            None
        };
        PrefillStageProfile::mark(&mut profile, PrefillStage::Metadata, true)?;
        // Each request's pages through the end of this dispatch's rows: the metadata reads no
        // further, and its alias check walks every listed page. Listing the slot's whole range
        // (8,192 pages a request at 1M against 256 at 32K) cost 3.5-15.6 ms of host time per
        // dispatch of 8-32 requests in that check alone, plus the dispatch report below.
        let tables: Vec<Vec<i32>> = requests
            .iter()
            .map(|request| {
                let base = request.slot * self.pages_per_slot;
                let pages = request.tokens.end.div_ceil(layer0::KV_ALLOCATION_PAGE).min(self.pages_per_slot);
                (base..base + pages)
                    .map(|page| page as i32)
                    .collect()
            })
            .collect();
        let segments: Vec<_> = requests
            .iter()
            .zip(&tables)
            .map(|(request, pages)| PrefillSegment {
                tokens: request.tokens.clone(),
                state_block: request.slot,
                swa_valid_start: 0,
                page_table: pages,
            })
            .collect();
        let metadata = prepare_prefill_batch(
            &segments,
            &PrefillGeometry {
                page_rows: layer0::KV_ALLOCATION_PAGE,
                page_count: self.positions.len() * self.pages_per_slot,
                state_count: self.swa_geo.num_state_slots,
                swa_ring: self.swa_geo.ring,
                swa_window: self.swa_geo.window,
                dense_ratios: &[],
                sparse_ratios: &[1, 2],
            },
        )?;
        let yoco = yoco_dispatch(requests, r11_yoco_keep()?)?;
        let mut work = json!({
            "requests": requests.len(),
            "yoco": format!("{yoco:?}"),
            "total_q": metadata.positions.len(),
            "finished_prompt_rows": completed,
            "cu_seqlens_q": metadata.cu_seqlens_q,
            "cu_seqlens_k": metadata.cu_seqlens_k,
            "physical_slots": metadata.state_block_idx,
            "physical_page_tables": tables,
            "swa_history_rows": metadata.swa_history.total_k,
            "swa_written_rows": metadata.slot_mapping_store_swa.iter().filter(|&&slot| slot >= 0).count(),
            "compressed_spans": metadata.by_ratio.iter().map(|(&ratio, row)| json!({
                "ratio": ratio,
                "gather_rows": row.gather.total_k,
                "cu_compressed_seqlens_q": row.cu_compressed_seqlens_q,
                "store_rows": row.slot_mapping_store_ca.iter().filter(|&&slot| slot >= 0).count(),
            })).collect::<Vec<_>>(),
        });
        if self.prefill_kernels.is_none() {
            self.prefill_kernels = Some(Rc::new(NativePrefillKernels::load()?));
        }
        // Kernel symbols and static layouts are shared across work sizes. The
        // same CUDA context owns the batch; each dispatch stages its own metadata
        // and checks that uploads and launches use its installed stream.
        let kernels = Rc::clone(self.prefill_kernels.as_ref().unwrap());
        let original_ca_before = kernels.original_ca_enqueues();
        let pinned_io = std::env::var("DS41F_R10_PREFILL_PINNED_IO").as_deref() == Ok("1");
        let copies_before = pinned_io.then(crate::copystage::stats);
        let _copy_region = pinned_io.then(crate::copystage::StepRegion::begin);
        let native = NativePrefillMetadata::stage(&metadata)?;
        let positions = i32_buffer(&metadata.positions);
        let ratio_rows = metadata
            .by_ratio
            .iter()
            .map(|(&ratio, row)| {
                let bounds = row
                    .sparse
                    .as_ref()
                    .ok_or("Packed prefill requires sparse CA bounds")?;
                let (start, end) = model40::stage_indexer_bounds(&bounds.ks, &bounds.ke)?;
                Ok((
                    ratio,
                    RatioRows {
                        positions: i32_buffer(&row.positions_c),
                        slots: i32_buffer(&row.slot_mapping_store_ca),
                        start,
                        end,
                    },
                ))
            })
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        let indices_swa = kernels.expand_swa(&native)?;
        // The tail's consumer layers see only the keep rectangle (no SWA history).
        // `DS41F_R11_YOCO_NEGATIVE_FULL_WINDOW=1` is a negative control only: the
        // tail keeps the full window, so consumer layers read SWA ring rows never written
        // for this prompt.
        let negative_full_window = std::env::var("DS41F_R11_YOCO_NEGATIVE_FULL_WINDOW").as_deref() == Ok("1");
        if negative_full_window {
            work["yoco_negative_full_window"] = json!(true);
        }
        let consumer_swa = if yoco == YocoDispatch::Tail && !negative_full_window {
            let keep = r11_yoco_keep()?;
            // A prompt no longer than `keep` sees its whole self (DeepInfer's
            // truncation is the identity when N <= keep).
            let rect: Vec<usize> = requests.iter().map(|request| request.prompt.len().saturating_sub(keep)).collect();
            let pivots = yoco_consumer_swa_pivots(&segments, self.swa_geo.window, &rect)?;
            Some(kernels.expand_swa_pivots(&native, &metadata.kv_swa_full_index_pivots, &pivots)?)
        } else {
            None
        };
        // The dispatch's image rows, run through the vision tower; the gather
        // reads id 0 at them (DeepInfer zeroes out-of-vocabulary embedding rows).
        // Diagnostics (`DS41F_P4_VISION_TIMING=1`, default off): the dispatch's vision work, timed with a
        // stream synchronize before and after (so the time is the tower's own), one line per dispatch.
        let vision_timing = std::env::var("DS41F_P4_VISION_TIMING").as_deref() == Ok("1")
            && requests.iter().any(|request| self.request_images.contains_key(&request.request));
        let vision_started = if vision_timing {
            crate::cudamem::stream_synchronize(ds41f_shim::stream::current())?;
            Some(Instant::now())
        } else {
            None
        };
        let images = self.packed_images(model, requests)?;
        if let Some(started) = vision_started {
            crate::cudamem::stream_synchronize(ds41f_shim::stream::current())?;
            let (count, rows) = images.as_ref().map_or((0, 0), |i| (i.copies.len(), i.mask.iter().filter(|&&m| m != 0).count()));
            let line = format!(
                "DS41F-P4-VISION-TIMING rank={} requests={} images={} span_rows={} cached_images={} cached_mib={} resident_mib={} scratch_mib={} ms={:.1}\n",
                std::env::var("DS41F_RANK").unwrap_or_default(), requests.len(), count, rows,
                self.image_encodings.len(), self.image_encodings.bytes() >> 20,
                model.vision.as_ref().map_or(0, |v| v.device_bytes().0 >> 20), model.vision.as_ref().map_or(0, |v| v.device_bytes().1 >> 20),
                started.elapsed().as_secs_f64() * 1e3
            );
            use std::io::Write;
            let _ = std::io::stderr().lock().write_all(line.as_bytes());
        }
        let vocab = model.geo.vocab;
        let input: Vec<_> = requests
            .iter()
            .flat_map(|r| r.prompt[r.tokens.clone()].iter().copied())
            .map(|id| if images.is_some() && id >= vocab { 0 } else { id })
            .collect();
        let token_map = crate::engram_token_map::TokenMap::cached()?;
        let mut engram_windows = Vec::new();
        for request in requests {
            append_engram_windows(request, token_map, &mut engram_windows)?;
        }
        PrefillStageProfile::mark(&mut profile, PrefillStage::Metadata, false)?;
        let trace = match requests {
            [request] => model40::prefill_trace_digest(request.prompt)
                .map(|digest| model40::PrefillChunkTrace::new(
                    "packed", &model.weights, &digest, request.tokens.start,
                ))
                .transpose()?.flatten(),
            _ => None,
        };
        let original_embed_order = original_prefill_embed_order_requested();
        let embedding_before_engram = original_embed_order
            || single_n1024_embedding_first(prefill_embedding_before_engram_requested(), requests, yoco);
        if embedding_before_engram {
            let native_hash = model.weights.native_engram().and_then(|owner| owner.borrow().hash_report());
            validate_embedding_before_engram(
                baseline || defer_reset || historical.is_some() || trace.is_some()
                    || fingerprints.is_some() || layer0::prefill_diag_enabled()
                    || matches!(tail, PackedPrefillTail::FullLogitsHostTop2),
                model.weights.has_native_token_embedding(),
                native_hash.as_ref(),
            )?;
            let stream = ds41f_shim::stream::current();
            if model.topo.engram.as_slice() != et::LAYERS.as_slice()
                || !crate::copystage::async_enabled() || crate::copystage::restage_active()
                || stream.is_null() || stream != cudamem::copy_stream()
                || cudamem::stream_is_capturing(stream)?
            {
                return Err("Embedding before Engram requires the packed model stream and pinned token IDs".into());
            }
        }
        let original_moe = historical.is_none() && layer0::original_moe_sym_handoff_requested();
        if original_moe && (model.topo.layers != 40 || baseline || defer_reset || trace.is_some() || fingerprints.is_some()) {
            return Err("Original MegaMoE prefill requires the pinned packed model without diagnostics".into());
        }
        let direct_moe = original_moe || direct_prefill_moe_requested();
        if direct_moe && !original_moe
            && (!matches!(requests, [request] if request.prompt.len() == 1024 && request.tokens == (0..1024))
                || model.topo.layers != 40 || baseline || defer_reset || trace.is_some() || fingerprints.is_some())
        {
            return Err("Direct MegaMoE prefill requires one complete packed N1024 prompt without taps".into());
        }
        let reuse_gathered_kv = prefill_kv_reuse_requested();
        if reuse_gathered_kv {
            let stream = ds41f_shim::stream::current();
            if !matches!(requests, [request] if request.prompt.len() == PREFILL_KV_REUSE_ROWS
                && request.tokens == (0..PREFILL_KV_REUSE_ROWS))
                || !prefill_kv_reuse_topology(&model.geo, &model.topo)
                || baseline || defer_reset || matches!(tail, PackedPrefillTail::FullLogitsHostTop2)
                || trace.is_some() || fingerprints.is_some() || layer0::prefill_diag_enabled()
                || stream.is_null() || stream != cudamem::copy_stream()
                || cudamem::stream_is_capturing(stream)?
            {
                return Err("Gathered KV reuse requires one complete eager packed N1024 prompt on the primary stream without taps".into());
            }
        }
        let original_mla_owners = layer0::original_mla_owners_requested();
        let r11_native_mla_requested = r11_prefill_native_mla_requested();
        let legacy_native_mla = original_mla_owners || prefill_native_mla_requested();
        let mut r11_native_mla = false;
        if legacy_native_mla || r11_native_mla_requested {
            let stream = ds41f_shim::stream::current();
            // The original ABI validates dynamic row counts and their aligned
            // FP8 scale strides. Only the older experiment limits the prompt.
            let rows_refused = if original_mla_owners {
                !(1..=layer0::ENGINE_MAX_TOKENS).contains(&input.len())
            } else if r11_native_mla_requested {
                // A packed dispatch holds up to the prefill budget.
                !(1..=layer0::r11_prefill_capacity()).contains(&input.len())
            } else {
                !is_single_full_n1024(requests)
            };
            let refusal = if rows_refused {
                Some("row count")
            } else if (model.topo.layers, model.geo.heads, model.geo.head_dim, model.geo.o_groups) != (40, 64, 512, 8) {
                Some("geometry")
            } else if !cudamem::device_mode() {
                Some("host mode")
            } else if baseline || defer_reset {
                Some("baseline or deferred reset")
            } else if matches!(tail, PackedPrefillTail::FullLogitsHostTop2) {
                Some("host top-2 tail")
            } else if trace.is_some() || fingerprints.is_some() || layer0::prefill_diag_enabled() {
                Some("taps")
            } else if stream.is_null() || stream != cudamem::copy_stream() {
                Some("stream")
            } else {
                None
            };
            match refusal {
                Some(reason) if legacy_native_mla => {
                    return Err(format!("Native FlashMLA context requires an admitted eager packed prefill without taps ({reason})"));
                }
                // A dispatch the owned outputs cannot serve keeps the copying path.
                Some(reason) => {
                    static NOTED: std::sync::Once = std::sync::Once::new();
                    NOTED.call_once(|| eprintln!("DS41F_R11_PREFILL_MLA_NATIVE_CONTEXT fallback: {reason}"));
                }
                None => r11_native_mla = r11_native_mla_requested,
            }
        }
        let reuse_native_mla = legacy_native_mla || r11_native_mla;
        let strided_swa = prefill_strided_swa_requested();
        if strided_swa {
            let stream = ds41f_shim::stream::current();
            let rows = layer0::PREFILL_SWA_STRIDED_ROWS;
            if !matches!(requests, [request] if request.prompt.len() == rows && request.tokens == (0..rows))
                || (model.topo.layers, model.geo.hidden, model.geo.q_lora, model.geo.head_dim) != (40, 5120, 1280, 512)
                || !layer0::qkv_merge_enabled() || !cudamem::device_mode() || baseline || defer_reset
                || matches!(tail, PackedPrefillTail::FullLogitsHostTop2)
                || historical.is_some() || trace.is_some() || fingerprints.is_some() || layer0::prefill_diag_enabled()
                || stream.is_null() || stream != cudamem::copy_stream()
                || cudamem::stream_is_capturing(stream)?
            {
                return Err("Strided SWA requires one complete eager packed N1024 prompt and merged S5 without taps".into());
            }
        }
        let original_cache_views = original_prefill_cache_views_requested();
        if original_cache_views {
            let stream = ds41f_shim::stream::current();
            if !layer0::original_i32_sf_requested() || original_ca_before.is_none()
                || !prefill_kv_reuse_topology(&model.geo, &model.topo)
                || !layer0::qkv_merge_enabled() || !cudamem::device_mode()
                || baseline || defer_reset || reuse_gathered_kv || strided_swa
                || historical.is_some() || trace.is_some() || fingerprints.is_some()
                || layer0::prefill_diag_enabled() || stream.is_null()
                || stream != cudamem::copy_stream() || cudamem::stream_is_capturing(stream)?
            {
                return Err("Original prefill cache views require original I32 and CA on the packed model stream".into());
            }
        }
        if (baseline || defer_reset) && self.prefill_baseline.is_none() {
            self.prefill_baseline = Some(PackedPrefillCache::new(&model.geo, self)?);
        }
        self.failed = true;
        if defer_reset {
            let cache = self.prefill_baseline.as_mut().ok_or("Missing independent packed seed cache")?;
            for request in requests.iter().filter(|request| request.tokens.start == 0) {
                cache.clear_slot(request.slot, self.positions.len(), self.pages_per_slot)?;
            }
        }
        if std::env::var("DS41F_R10_PREFILL_ENGRAM_CPU_PREFETCH").as_deref() == Ok("1")
            && self.prefill_engram_workers.is_none()
        {
            if model.weights.native_engram().is_some()
                || model.weights.engram_resident().is_some()
                || model.topo.engram.as_slice() != et::LAYERS.as_slice()
            {
                return Err("Packed prefill CPU workers require the two checkpoint Engram layers".into());
            }
            self.prefill_engram_workers = Some(model40::EngramCheckpointWorkers::open(&mut model.weights)?);
        }
        if let Some(workers) = self.prefill_engram_workers.as_mut() {
            // Resolve the same n-gram rows before the layer walk so each
            // layer can collect its own checkpoint read at the original fetch.
            workers.start(std::array::from_fn(|position| {
                model40::engram_hash_rows(&engram_windows, position)
            }))?;
            work["engram_checkpoint_workers"] = json!(et::LAYERS.len());
        }
        let isolate_workspace = self.graph.is_some();
        let native_kv = self.native_kv.as_ref().ok_or("Missing native KV store")?;
        let draft = dspark.map(|feature| (feature, self.draft_swa.as_slice()));
        let (swa, sources) = match self.prefill_baseline.as_mut() {
            Some(cache) => (&mut cache.swa, &mut cache.sources),
            None => (&mut self.swa, &mut self.sources),
        };
        // DeepInfer consumes FlashMLA's own outputs (no copy into engine buffers). The
        // original owners path validates dynamic row counts, so it is admitted under YOCO; the
        // older single-N1024 experiment is not.
        if yoco != YocoDispatch::Off
            && (original_moe || direct_moe || reuse_gathered_kv || (reuse_native_mla && !(original_mla_owners || r11_native_mla))
                || strided_swa
                || original_cache_views || embedding_before_engram || baseline || defer_reset
                || historical.is_some() || trace.is_some() || fingerprints.is_some()
                || layer0::original_i32_sf_requested()
                || std::env::var("DS41F_R10_PREFILL_S14_PACKED_SF").as_deref() == Ok("1")
                || crate::native_prefill_projection::requested()
                || !matches!(tail, PackedPrefillTail::NativeSample(..))
                || model.topo.layers != 40
                || model.topo.kv_sources.last() != Some(&YOCO_BOUNDARY_LAYER)
                || model.geo.ratio(YOCO_BOUNDARY_LAYER - 1) != 2
                || (YOCO_BOUNDARY_LAYER..40).any(|layer| model.geo.ratio(layer) != 1))
        {
            return Err("YOCO truncation supports only the production native-sampled packed prefill".into());
        }
        let mut direct_moe_layers = 0;
        let mut kv_reuse_work = PrefillKvReuseWork::default();
        let mut native_mla_layers = 0;
        let mut strided_swa_layers = 0;
        // Diagnostic (`DS41F_R12_PREFILL_HOST_TIMING=1`, default off): where the host time
        // of this call goes (the forward walk, then the receipts and hand-offs up to `finished`)
        // and how many pool requests reached the driver in each part.
        let host_timing = r12_prefill_host_timing().then(|| (Instant::now(), crate::allocpool::stats()));
        // The dispatch runs on the packed prefill MegaMoE session when one is open.
        let forward = || Self::forward_packed(
            self.max_context,
            native_kv,
            swa,
            sources,
            &model.geo,
            &model.topo,
            &mut model.weights.r11_prefill_session_scope(),
            &input,
            &engram_windows,
            self.prefill_engram_workers.as_mut(),
            &positions,
            &ratio_rows,
            &native,
            &kernels,
            &indices_swa,
            consumer_swa.as_ref().map(|(indices, _)| indices),
            yoco,
            &completed,
            tail,
            fingerprints,
            historical,
            trace,
            &mut profile,
            direct_moe.then_some(&mut direct_moe_layers),
            (reuse_gathered_kv || original_cache_views).then_some(&mut kv_reuse_work),
            reuse_native_mla.then_some(&mut native_mla_layers),
            (strided_swa || original_cache_views).then_some(&mut strided_swa_layers),
            original_cache_views,
            embedding_before_engram,
            draft,
            images.as_ref(),
        );
        let result = if isolate_workspace {
            crate::decbuf::in_resident_prefill(forward)
        } else {
            forward()
        }?;
        let host_timing = host_timing.map(|(start, before)| (start, before, Instant::now(), crate::allocpool::stats()));
        if direct_moe {
            if direct_moe_layers != model.topo.layers {
                return Err("Direct MegaMoE packed prefill did not cover all layers".into());
            }
            if original_moe {
                model.weights.finish_original_moe_step()?;
                work["original_moe_sym_handoff"] = json!({
                    "completed_layers": direct_moe_layers,
                    "token_rows": input.len(),
                    "capacity": layer0::ENGINE_MAX_TOKENS,
                    "shared_sf_pitch": ds41f_weights::moe_layout::num_max_shared_sf_tokens(layer0::ENGINE_MAX_TOKENS),
                });
            } else {
                work["direct_moe_inputs"] = json!({
                    "completed_layers": direct_moe_layers,
                    "staging_copies_skipped": 4 * direct_moe_layers,
                    "token_rows": input.len(),
                    "capacity": layer0::ENGINE_MAX_TOKENS,
                });
            }
        }
        if reuse_gathered_kv {
            if kv_reuse_work.ca_gathers != 4 || kv_reuse_work.copies_skipped != 38
                || kv_reuse_work.bytes_skipped != 30_408_704
            {
                return Err("Gathered KV reuse did not cover the pinned layer schedule".into());
            }
            work["gathered_kv_reuse"] = json!({
                "ca_gathers": kv_reuse_work.ca_gathers,
                "ca_copies_skipped": kv_reuse_work.copies_skipped,
                "ca_bytes_skipped": kv_reuse_work.bytes_skipped,
                "token_rows": input.len(),
            });
        }
        if reuse_native_mla {
            // A YOCO producer dispatch runs attention on layers 0..YOCO_BOUNDARY_LAYER only; the
            // boundary layer stops at its shared-KV write.
            let attention_layers = if yoco == YocoDispatch::Producer { YOCO_BOUNDARY_LAYER } else { model.topo.layers };
            if native_mla_layers != attention_layers {
                return Err("Native FlashMLA context did not cover every packed prefill layer".into());
            }
            let fp8_bytes = input.len() * model.geo.heads * model.geo.head_dim;
            let sf_bytes = fp8_bytes / 32;
            let lse_bytes = input.len() * model.geo.heads * size_of::<f32>();
            let key = if original_mla_owners { "original_prefill_mla_owners" } else { "native_mla_context" };
            work[key] = json!({
                "completed_layers": native_mla_layers,
                "output_copies_skipped": native_mla_layers * 3,
                "fp8_copy_bytes_skipped": native_mla_layers * fp8_bytes,
                "sf_copy_bytes_skipped": native_mla_layers * sf_bytes,
                "lse_copy_bytes_skipped": native_mla_layers * lse_bytes,
            });
        }
        if strided_swa {
            if strided_swa_layers != model.topo.layers {
                return Err("Strided SWA did not consume all merged prefill projections".into());
            }
            work["strided_swa"] = json!({
                "completed_layers": strided_swa_layers,
                "kv_copies_skipped": strided_swa_layers,
                "kv_copy_bytes_skipped": strided_swa_layers * input.len() * KV_HEAD_DIM * size_of::<u16>(),
                "input_row_stride_elements": layer0::PREFILL_SWA_PROJECTION_STRIDE,
            });
        }
        if original_cache_views {
            let ca_r1 = kernels.ca_rows(&native, 1)?;
            let ca_r2 = kernels.ca_rows(&native, 2)?;
            let expected_bytes = ca_suffix_copy_bytes(ca_r1, ca_r2);
            if kv_reuse_work.segment_sources != model.topo.kv_sources
                || kv_reuse_work.ca_gathers != 4 || kv_reuse_work.copies_skipped != 38
                || kv_reuse_work.bytes_skipped != expected_bytes
                || strided_swa_layers != model.topo.layers
            {
                return Err("Original prefill cache views did not cover all SWA and CA consumers".into());
            }
            work["original_prefill_cache_views"] = json!({
                "swa_rows": input.len(),
                "swa_layers": strided_swa_layers,
                "swa_input_stride_elements": layer0::PREFILL_SWA_PROJECTION_STRIDE,
                "ca_segment_sources": kv_reuse_work.segment_sources,
                "ca_gathers": kv_reuse_work.ca_gathers,
                "ca_copies_skipped": kv_reuse_work.copies_skipped,
                "ca_bytes_skipped": kv_reuse_work.bytes_skipped,
                "main_offset_rows": kernels.swa_history_rows(&native) + input.len(),
                "ca_rows_ratio_one": ca_r1,
                "ca_rows_ratio_two": ca_r2,
            });
        }
        if embedding_before_engram {
            let key = if original_embed_order { "original_prefill_embed_order" } else { "embedding_before_engram" };
            work[key] = json!({
                "token_rows": input.len(),
                "token_index_pinned_h2d": 1,
                "token_index_pinned_h2d_bytes": input.len() * size_of::<i32>(),
                "engram_fetch_after_embedding": true,
            });
        }
        if let Some(before) = original_ca_before {
            work["native_original_ca"] = kernels.original_ca_receipt(before)?;
        }
        if layer0::original_i32_sf_requested() {
            work["original_i32_sf"] = json!({"rows": input.len(), "completed_layers": model.topo.layers});
        }
        if matches!(tail, PackedPrefillTail::FullLogitsHostTop2) {
            work["full_logits_readback"] = json!({
                "dtype": "f32",
                "rows": input.len(),
                "bytes": input.len() * model.geo.vocab * size_of::<f32>(),
                "host_top2_rows": completed,
            });
        }
        if !defer_reset && !completed.is_empty() {
            if let Some(cache) = self.prefill_baseline.take() {
                let finished: Vec<_> = requests
                    .iter()
                    .filter(|request| request.tokens.end == request.prompt.len())
                    .collect();
                let installed = cache.install_completed(self, &finished);
                self.prefill_baseline = Some(cache);
                work["cache_handoff"] = installed?;
            }
        }
        if let Some(before) = copies_before {
            let after = crate::copystage::stats();
            work["prefill_copies"] = json!({
                "pinned_h2d": after.async_h2d_calls - before.async_h2d_calls,
                "pageable_h2d": after.sync_h2d_calls - before.sync_h2d_calls,
                "staging_waits": after.staging_waits - before.staging_waits,
            });
        }
        progress.commit(requests);
        for request in requests {
            self.positions[request.slot] =
                (!defer_reset && request.tokens.end == request.prompt.len()).then_some(request.tokens.end);
        }
        let finished = Instant::now();
        if let Some((start, before, forward_done, middle)) = host_timing {
            let after = crate::allocpool::stats();
            work["host_timing"] = json!({
                "forward_call_ns": forward_done.duration_since(start).as_nanos() as u64,
                "after_forward_ns": finished.duration_since(forward_done).as_nanos() as u64,
                "pool_forward": {"requests": middle.requests - before.requests, "fresh": middle.fresh - before.fresh,
                                 "evicted": middle.evicted - before.evicted},
                "pool_after_forward": {"requests": after.requests - middle.requests, "fresh": after.fresh - middle.fresh,
                                       "evicted": after.evicted - middle.evicted},
                "pool_retained_gib": after.retained_bytes as f64 / (1u64 << 30) as f64,
                "pool_live_gib": after.live_bytes as f64 / (1u64 << 30) as f64,
            });
        }
        if let Some(profile) = progress.stage_profile.as_ref().filter(|_| profiling) {
            work["prefill_stage_profile"] = profile.receipt()?;
        }
        self.failed = false;
        Ok((result, finished, work))
    }

    pub(in crate::decode40) fn install_published_packed_seed(
        &mut self, slot: usize, prompt_tokens: usize,
    ) -> Result<Value, String> {
        if self.failed || slot >= self.positions.len() || self.positions[slot].is_some()
            || prompt_tokens == 0 || prompt_tokens >= self.max_context
        {
            return Err("Published packed seed cannot be installed in the decode slot".into());
        }
        let cache = self.prefill_baseline.take().ok_or("Missing independent packed seed cache")?;
        self.failed = true;
        let result = cache.install_full_slot(self, slot);
        self.prefill_baseline = Some(cache);
        let result = result?;
        self.positions[slot] = Some(prompt_tokens);
        self.failed = false;
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_packed(
        max_context: usize,
        native_kv: &NativeDecodeKv,
        swa_cache: &mut [SwaCache],
        sources: &mut BTreeMap<usize, BatchSource>,
        geo: &Geo,
        topo: &Topology,
        weights: &mut Weights,
        ids: &[usize],
        engram_windows: &[i64],
        mut checkpoint_workers: Option<&mut model40::EngramCheckpointWorkers>,
        positions: &Buffer,
        ratio_rows: &BTreeMap<usize, RatioRows>,
        meta: &NativePrefillMetadata,
        kernels: &NativePrefillKernels,
        indices_swa: &Buffer,
        indices_swa_consumer: Option<&Buffer>,
        yoco: YocoDispatch,
        completed_rows: &[usize],
        tail: PackedPrefillTail<'_>,
        mut fingerprints: Option<PackedFingerprintRows<'_>>,
        mut historical: Option<&mut HistoricalN512Capture>,
        mut trace: Option<model40::PrefillChunkTrace>,
        profile: &mut Option<&mut PrefillStageProfile>,
        mut direct_moe_layers: Option<&mut usize>,
        mut kv_reuse_work: Option<&mut PrefillKvReuseWork>,
        mut native_mla_layers: Option<&mut usize>,
        mut strided_swa_layers: Option<&mut usize>,
        original_cache_views: bool,
        embedding_before_engram: bool,
        dspark: Option<(&super::dspark_feature::DsparkFeature, &[SwaCache])>,
        images: Option<&PackedImages>,
    ) -> Result<DecodeBatchOutput, String> {
        let n = ids.len();
        if images.is_some_and(|images| images.mask.len() != n) {
            return Err("The dispatch's image rows do not match its token rows".into());
        }
        let legacy_attention = historical.as_ref().is_some_and(|capture| capture.legacy.is_some());
        if crate::native_prefill_projection::requested() && historical.is_some() {
            return Err("Original current-hidden projection cannot use historical prefill".into());
        }
        let original_sf = layer0::original_i32_sf_requested();
        if original_sf && (historical.is_some() || fingerprints.is_some() || trace.is_some()
            || layer0::prefill_diag_enabled() || n == 0 || n > layer0::ENGINE_MAX_TOKENS)
        {
            return Err("Original I32 SF requires a production packed prefill without historical or tap diagnostics".into());
        }
        let packed_s14 = !original_sf
            && std::env::var("DS41F_R10_PREFILL_S14_PACKED_SF").as_deref() == Ok("1");
        if packed_s14 && (n != 1024 || topo.layers != 40 || geo.hidden != 5120
            || geo.wv_width() != 8192 || !cudamem::device_mode() || !layer0::sf_device_enabled()
            || layer0::packed_sf_gemm_enabled() || trace.is_some() || layer0::prefill_diag_enabled())
        {
            return Err("Packed prefill S14 requires N1024, device scales and a trace-free forward".into());
        }
        let mut packed_s14_layers = 0;
        let mut original_sf_steps = [0; 3];
        PrefillStageProfile::mark(profile, PrefillStage::FetchAndEmbedding, true)?;
        // DeepInfer submits embedding before hash/fetch. Stage only its token-ID
        // upload here so the host can enqueue the original fetch on the same stream.
        let early_embedding = if embedding_before_engram {
            let _copies = crate::copystage::StepRegion::begin();
            let copy_before = original_prefill_embed_order_requested().then(crate::copystage::stats);
            let mut embedding = gather_packed_embedding(geo, weights, ids)?;
            splice_images(images, &mut embedding, geo.hidden)?;
            if let Some(before) = copy_before {
                let after = crate::copystage::stats();
                if after.async_h2d_calls - before.async_h2d_calls != 1
                    || after.sync_h2d_calls != before.sync_h2d_calls
                {
                    return Err("Original prefill embedding did not stage one pinned token-ID tensor".into());
                }
            }
            Some(embedding)
        } else {
            None
        };
        let owner = weights.native_engram();
        let mut owner = owner.as_ref().map(|owner| owner.borrow_mut());
        let mut native_engram = owner
            .as_deref_mut()
            .map(|owner| owner.begin_windows(n, engram_windows))
            .transpose()?;
        // Match prefill's index Q and K producer. The decode table is staged
        // independently, while this table uses the same resident YaRN variant
        // and capacity as the other prefill consumers.
        let index_rope = weights.kv_norm_resident_mut().cos_sin(
            model40::indexer_rope_variant(geo),
            max_context,
            max_context,
        )?;
        weights.set_decode_mode(true);
        // Every prefill dispatch (producer, tail or placeholder) uses the packed
        // prefill view, so all ranks of one dispatch agree on the MegaMoE config.
        weights.set_forward_capacity(layer0::r11_prefill_capacity());
        let direct_moe = direct_moe_layers.as_ref().map(|_| {
            if historical.is_none() && layer0::original_moe_sym_handoff_requested() {
                layer0::DirectMoeInputs::for_original(geo, weights, n)
            } else {
                layer0::DirectMoeInputs::for_packed_prefill(geo, weights)
            }
        }).transpose()?;
        let input_bits;
        let input_device = match early_embedding {
            Some(output) => Some(output),
            None if weights.has_native_token_embedding() => {
                let mut embedding = gather_packed_embedding(geo, weights, ids)?;
                splice_images(images, &mut embedding, geo.hidden)?;
                Some(embedding)
            }
            None => None,
        };
        let residual = if let Some(output) = &input_device {
            layer0::ResidualRows::Staged(output)
        } else {
            input_bits = model40::embedding_bits(weights, ids, geo.vocab, geo.hidden)?;
            layer0::ResidualRows::Bf16(&input_bits)
        };
        PrefillStageProfile::mark(profile, PrefillStage::FetchAndEmbedding, false)?;
        PrefillStageProfile::mark(profile, PrefillStage::Transformer, true)?;
        let layer_taps = Taps::new();
        let mut scratch = Scratch::new();
        if historical.is_none() && layer0::original_moe_sym_handoff_requested() {
            // The fixed reference supplies Bool force_random once per prefill
            // dispatch. CP1 prefill does not supply the decoder padding mask.
            let routing = Buffer::from_bytes(&[n, 1], dtype::U8, vec![0; n]);
            scratch.insert("moe_force_random", routing);
            // The pinned multimodal checkpoint also supplies a Bool image
            // mask for pure-text prefill. It is absent for decoder forwards.
            let image_tokens = Buffer::from_bytes(&[n, 1], dtype::U8, vec![0; n]);
            scratch.insert("moe_image_tokens", image_tokens);
        }
        // The image rows of this dispatch, for the MoE and Engram gates.
        if let Some(images) = images.filter(|_| !layer0::p4_diag_disabled("V4")) {
            scratch.insert("moe_image_tokens", Buffer::from_bytes(&[n, 1], dtype::U8, images.mask.clone()));
        }
        let _image_rows = model40::set_image_row_spans(images.map(|images| {
            images.copies.iter().map(|(row, _, rows)| (*row, row + rows.len())).collect()
        }).unwrap_or_default());
        let mut shares = ShareCache::new(topo.kv_sources.clone(), topo.index_sources.clone());
        let scopes = topo.scopes();
        let cached = kernels.swa_history_rows(meta);
        let main_offset = cached + n;
        let trial_shared_kv = if kv_reuse_work.is_some() && !original_cache_views {
            let ca_rows = kernels.ca_rows(meta, 1)?;
            if cached != 128 || ca_rows != n || kernels.ca_rows(meta, 2)? != n / 2 {
                return Err("Gathered KV reuse received unexpected SWA or CA row counts".into());
            }
            // The attention views stay within this dispatch's owner, even when
            // the ratio changes. Same-stream writes to the SWA prefix follow
            // the preceding FlashMLA read. Only a KV source writes the suffix.
            Some(crate::allocpool::outside_slots(|| {
                Buffer::overwritten(&[main_offset + ca_rows, KV_HEAD_DIM], dtype::BF16)
            }))
        } else {
            None
        };
        let mut original_ca_segment = None;
        let mut gathered_source = None;
        let mut loaded_ca = None;
        let mut loaded_index = None;
        let mut selection = None;
        let mut candidates = None;
        // A producer-only dispatch walks layers 0..=20 and stops at the boundary
        // layer's shared-KV write, so its mHC walk ends there without a deferred tail.
        let walk_layers = if yoco == YocoDispatch::Producer { YOCO_BOUNDARY_LAYER + 1 } else { topo.layers };

        let mut mhc =
            model40::mhc_boundary::Walk::new(layer0::mega_mhc_attn_enabled(), n, walk_layers);
        if dspark.is_some() && (historical.is_some() || fingerprints.is_some()) {
            return Err("DSpark draft features require the production packed prefill".into());
        }
        let mut dspark_inputs = 0;

        r11_layer_split_mark(0)?;
        for layer in 0..walk_layers {
            // This layer's intermediates skip or poison their zero fill under
            // `DS41F_R11_TRANSIENT_ZEROS` (`DS41F_R11_PREFILL_TRANSIENT_ZEROS=1`).
            let _transient = crate::allocpool::enter_prefill_transient();
            if layer == 20 {
                r11_layer_split_mark(1)?;
            }
            weights.set_layer(layer);
            let plan = mhc.begin(
                layer,
                topo.engram.contains(&layer),
                topo.engram.contains(&(layer + 1)),
            )?;
            if plan.native_input {
                layer0::mega_mhc_attn_execute(geo, n, weights, &mut scratch,
                    fingerprints.is_some() || legacy_attention)?;
            }
            // Every row that runs a DSpark target layer (YOCO tail and full
            // dispatches) stores its attention-input HC trunk.
            if let (Some((feature, _)), Some(index)) = (dspark, super::dspark_feature::target_index(layer)) {
                if index != dspark_inputs || topo.engram.contains(&layer) {
                    return Err(format!("DSpark target layer {layer} is out of order or an Engram layer"));
                }
                feature.store_input(layer0::scratch_get(&scratch, "trunk_attn")?, n, index)
                    .map_err(|error| format!("packed prefill layer {layer} DSpark input: {error}"))?;
                dspark_inputs += 1;
            }
            if let Some(capture) = historical.as_mut().filter(|_| legacy_attention) {
                let input = if layer == 0 {
                    match residual {
                        layer0::ResidualRows::F32(_) => {
                            return Err("A132 packed original embedding must be BF16".into());
                        }
                        layer0::ResidualRows::Bf16(bits) => tapio::bf16_as_f32_tap(
                            "t00_residual_in", &[n, geo.hidden], bits,
                        ),
                        layer0::ResidualRows::Staged(buffer) => tapio::bf16_as_f32_tap(
                            "t00_residual_in", &[n, geo.hidden], &buffer.read_dense()?,
                        ),
                    }
                } else {
                    tapio::bf16_as_f32_tap("t00_residual_in", &[n, geo.hidden],
                        &layer0::scratch_get(&scratch, "layer_input_attn")?.read_dense()?)
                };
                capture.legacy_taps(Some(layer), &Taps(vec![input]))?;
            }
            if let Some(fingerprints) = &mut fingerprints {
                let input = if layer == 0 {
                    residual
                } else {
                    layer0::ResidualRows::Staged(layer0::scratch_get(&scratch, "layer_input_attn")?)
                };
                fingerprints.bf16(Some(layer), "t00_residual_in", input, n, geo.hidden)?;
            }
            let source = shares.kv_source_for(layer).unwrap_or(layer);
            let ratio = geo.ratio(layer);
            let shared_kv = if original_cache_views && ratio != 0 {
                let rows = main_offset + kernels.ca_rows(meta, ratio)?;
                if layer == source {
                    // All consumers share the single model stream. The previous
                    // segment's last attention read is already ordered before writes.
                    drop(original_ca_segment.take());
                    let owner = crate::allocpool::outside_slots(|| {
                        Buffer::overwritten(&[rows, KV_HEAD_DIM], dtype::BF16)
                    });
                    original_ca_segment = Some((source, owner));
                    kv_reuse_work.as_deref_mut().ok_or("Missing original CA coverage")?
                        .segment_sources.push(source);
                }
                let (_, owner) = original_ca_segment.as_ref()
                    .filter(|(layer, owner)| *layer == source && owner.shape == [rows, KV_HEAD_DIM])
                    .ok_or("Missing original prefill CA segment owner")?;
                Some(owner)
            } else {
                trial_shared_kv.as_ref()
            };
            let rope = weights.kv_norm_resident_mut().cos_sin(
                geo.rope_variant(layer),
                max_context,
                max_context,
            )?;
            let mut swa = None;
            let mut mla_context: Option<layer0::NativeMlaContext> = None;
            let mut current_hidden = None;
            let producer_boundary = yoco == YocoDispatch::Producer && layer == YOCO_BOUNDARY_LAYER;
            let mut boundary_kv_stored = false;
            for step in crate::native_prefill_projection::ordered_attention_steps(
                model40::layer_steps(layer, &scopes))? {
                if producer_boundary {
                    if boundary_kv_stored {
                        break;
                    }
                    if !matches!(step.id, "s0_input" | "s2a_hc_prenorm" | "s2b_hc_mix_reduce"
                        | "s2c_hc_split_sinkhorn" | "s2d_hc_apply_mix" | "s3_attn_norm"
                        | "c1b_compress_kv_ratio1")
                    {
                        return Err(format!("YOCO producer boundary reached {} before its KV write", step.id));
                    }
                }
                let swa_indices = match indices_swa_consumer {
                    Some(consumer) if yoco == YocoDispatch::Tail && layer >= YOCO_BOUNDARY_LAYER => consumer,
                    _ => indices_swa,
                };
                if step.id == "s5_q_a_kv_proj" {
                    current_hidden = crate::native_prefill_projection::CurrentHiddenProjection::prepare(
                        geo, weights, &scratch, n)?;
                }
                let result = (|| -> Result<(), String> {
                    if step.id == "s13_wv_einsum" && mla_context.as_ref()
                        .is_some_and(|owner| !owner.is_on_current_stream())
                    {
                        return Err("FlashMLA prefill context consumer stream changed".into());
                    }
                    if legacy_attention && HistoricalN512LegacyAttention::uses_lane_local_entry(step.id) {
                        let capture = historical.as_mut().unwrap();
                        return capture.legacy.as_mut().unwrap().execute(
                            &mut capture.lanes, step, geo, topo, weights, ids, &mut scratch,
                        );
                    }
                    match step.id {
                        "s19_tail_post_mix" if plan.defer_tail => {}
                        "s2c_hc_split_sinkhorn" if plan.native_input && legacy_attention => {
                            let taps = layer0::mega_mhc_attn_coeff_taps(n, &scratch, true)?;
                            historical.as_mut().unwrap().legacy_taps(Some(layer), &taps)?;
                        }
                        "s2a_hc_prenorm" | "s2b_hc_mix_reduce" | "s2c_hc_split_sinkhorn"
                            if plan.native_input => {}
                        "s0_input"
                        | "i3_indexer_sparse_attn"
                        | "c2_shared_kv_attn"
                        | "cand1_select_blocks"
                        | "cand2_topk_in_candidates" => {}
                        "e1_engram_hash" | "e2_engram_fetch" if native_engram.is_some() => {}
                        "e3_engram_kv_proj" if native_engram.is_some() => {
                            use crate::native_engram::ProjectionBoundary;
                            let (stage, wait, projection) = if layer == et::LAYERS[0] {
                                (PrefillStage::EngramL1, PrefillStage::EngramL1Wait,
                                 PrefillStage::EngramL1Projection)
                            } else {
                                (PrefillStage::EngramL14, PrefillStage::EngramL14Wait,
                                 PrefillStage::EngramL14Projection)
                            };
                            PrefillStageProfile::mark(profile, stage, true)?;
                            let fetch = native_engram.as_mut().unwrap();
                            if profile.as_ref().is_some_and(|profile| profile.split_engram) {
                                fetch.project_observed(layer, &mut scratch, |boundary| {
                                    match boundary {
                                        ProjectionBoundary::BeforeWait =>
                                            PrefillStageProfile::mark(profile, wait, true),
                                        ProjectionBoundary::AfterWait => {
                                            PrefillStageProfile::mark(profile, wait, false)?;
                                            PrefillStageProfile::mark(profile, projection, true)
                                        }
                                        ProjectionBoundary::AfterProjection =>
                                            PrefillStageProfile::mark(profile, projection, false),
                                    }
                                })?;
                            } else {
                                fetch.project(layer, &mut scratch)?;
                            }
                            PrefillStageProfile::mark(profile, stage, false)?;
                        }
                        "e1_engram_hash" if checkpoint_workers.is_some() => {}
                        "e2_engram_fetch" if checkpoint_workers.is_some() => {
                            let (weight, scale) = checkpoint_workers.as_mut().unwrap()
                                .stage_layer(weights, layer, n)?;
                            scratch.insert("engram_fetched", weight);
                            scratch.insert("engram_fetched_sf", scale);
                        }
                        "e1_engram_hash" => {
                            let hook = et::LAYERS
                                .iter()
                                .position(|&l| l == layer)
                                .ok_or("Packed prefill Engram layer lacks a hash table")?;
                            let hashes = model40::engram_hash_rows(engram_windows, hook);
                            let mut buffer = Buffer::host(&[n, et::ENTRIES_PER_TOKEN], dtype::I32);
                            buffer.upload(&i32_bytes(&hashes))?;
                            scratch.insert("engram_rows", buffer);
                        }
                        "s5_q_a_kv_proj" if original_sf => {
                            layer0::execute_original_i32_s5(step, geo, weights, &mut scratch, n,
                                strided_swa_layers.is_some())?;
                            original_sf_steps[0] += 1;
                        }
                        "s8_q_a_norm" if original_sf => {
                            layer0::execute_original_i32_qa_norm(geo, weights, &mut scratch, n)?;
                            original_sf_steps[1] += 1;
                        }
                        "s5_q_a_kv_proj" if strided_swa_layers.is_some() => {
                            layer0::execute_strided_swa_projection(step, geo, weights, &mut scratch)?;
                        }
                        "s7_kv_norm_rope" => {
                            let extra = if ratio == 0 {
                                0
                            } else {
                                kernels.ca_rows(meta, ratio)?
                            };
                            let packed = match shared_kv {
                                Some(owner) => bf16_rows(owner, 0, main_offset + extra),
                                None => Buffer::overwritten(
                                    &[main_offset + extra, KV_HEAD_DIM],
                                    dtype::BF16,
                                ),
                            };
                            let mut history = bf16_rows(&packed, 0, cached);
                            let mut current = bf16_rows(&packed, cached, n);
                            let projection = layer0::scratch_get(&scratch, "kv_proj")?;
                            let dense;
                            let projected = if strided_swa_layers.is_some() {
                                projection
                            } else {
                                dense = bf16_rows(projection, 0, n);
                                &dense
                            };
                            if let Some(historical) = &mut historical {
                                for (lane, capture) in historical.lanes.iter_mut().enumerate() {
                                    let bits = historical_n512_bf16_rows(&projected, lane, 1, KV_HEAD_DIM)?;
                                    let bytes = tapio::bf16_as_f32_tap(
                                        "t05_kv_swa", &[HISTORICAL_N512_ROWS, 1, KV_HEAD_DIM], &bits,
                                    ).bytes;
                                    capture.kv_swa.insert(layer, bytes);
                                }
                            }
                            let norm = weights.kv_norm_weight()?;
                            kernels.cast_back_swa(
                                meta,
                                projected,
                                &norm,
                                &rope,
                                positions,
                                &mut current,
                                strided_swa_layers.is_some(),
                            )?;
                            if let Some(covered) = strided_swa_layers.as_deref_mut() {
                                *covered += 1;
                            }
                            kernels.load_swa(meta, &swa_cache[layer], &mut history)?;
                            kernels.store_swa(meta, &mut swa_cache[layer], &current)?;
                            if let Some(trace) = trace.as_mut()
                                .filter(|_| model40::PrefillChunkTrace::detailed(layer))
                            {
                                trace.full(layer, "swa_history", &history)?;
                                trace.full(layer, "swa_current", &current)?;
                            }
                            swa = Some(packed);
                        }
                        "c1_compress_kv" | "c1b_compress_kv_ratio1" => {
                            let pool = sources
                                .get_mut(&layer)
                                .ok_or("Missing packed prefill cache owner")?;
                            store_main_and_index(
                                geo,
                                weights,
                                &scratch,
                                n,
                                native_kv,
                                kernels,
                                meta,
                                pool,
                                &ratio_rows[&ratio],
                                &rope,
                                &index_rope,
                                historical.as_deref_mut().map(|capture| (capture, max_context.div_ceil(layer0::KV_ALLOCATION_PAGE))),
                                current_hidden.as_ref(),
                            )?;
                            if producer_boundary {
                                // Only the shared main/index KV is needed from this dispatch.
                                return Ok(());
                            }
                            let ca_rows = kernels.ca_rows(meta, ratio)?;
                            let mut gathered = if let Some(owner) = shared_kv {
                                // The CA suffix is disjoint from the SWA views.
                                // The original path fills it after S7 and S10.
                                bf16_rows(owner, main_offset, ca_rows)
                            } else {
                                Buffer::overwritten(&[ca_rows, KV_HEAD_DIM], dtype::BF16)
                            };
                            kernels.load_ca(meta, &pool.main, &mut gathered)?;
                            if let Some(work) = kv_reuse_work.as_deref_mut() {
                                gathered_source = Some((source, ca_rows));
                                work.ca_gathers += 1;
                            }
                            let (k, sf) = kernels.load_index_k(meta, ratio, &pool.index)?;
                            if let Some(trace) = trace.as_mut()
                                .filter(|_| model40::PrefillChunkTrace::detailed(layer))
                            {
                                trace.full(layer, "ca", &gathered)?;
                                trace.full(layer, "index_k", &k)?;
                                trace.full(layer, "index_k_sf", &sf)?;
                            }
                            if shared_kv.is_none() {
                                loaded_ca = Some((source, gathered));
                            }
                            loaded_index = Some((source, k, sf));
                        }
                        "i1_indexer_qk_pack" => {
                            index_query(
                                geo,
                                weights,
                                &mut scratch,
                                positions,
                                &index_rope,
                                n,
                                if original_sf { IndexQueryMode::PrefillOriginalSf }
                                else { IndexQueryMode::Prefill },
                            )?;
                            if let Some(trace) = trace.as_mut()
                                .filter(|_| model40::PrefillChunkTrace::detailed(layer))
                            {
                                trace.index_rope(layer, &index_rope, n)?;
                            }
                        }
                        "i2_indexer_select" => {
                            let (_, k, k_sf) = loaded_index
                                .as_ref()
                                .filter(|(owner, _, _)| *owner == source)
                                .ok_or("Missing packed prefill index-K gather")?;
                            let q = layer0::scratch_get(&scratch, "index_q")?;
                            let q_sf = layer0::scratch_get(&scratch, "index_q_sf")?;
                            let index_weights = if let Some(projection) = &current_hidden {
                                projection.index_weights_view()?
                            } else if crate::native_prefill_projection::requested() {
                                return Err("Original prefill index projection was not prepared".into());
                            } else {
                            let weight = resident(
                                weights,
                                "layers.0.attn.indexer.weights_proj.weight",
                                &[32, geo.hidden],
                                dtype::BF16,
                            )?;
                            let normed = layer0::scratch_get(&scratch, "attn_normed")?
                                .view(&[n, geo.hidden], &[geo.hidden as i64, 1]);
                            gemm_nt_bf16_desc_m(
                                &normed,
                                &weight,
                                n,
                                geo.hidden,
                                32,
                                "batch.prefill_index_weights",
                                n,
                                "indexer.weights_proj",
                                r11_prefill_gemm_dynamic_m(),
                            )?
                            };
                            let selected = if topo.is_candidate_consumer(layer) {
                                let state: &model40::NativePrefillCandidates = candidates
                                    .as_ref()
                                    .ok_or("Missing packed prefill candidate state")?;
                                state.select(q, q_sf, k, k_sf, &index_weights, n, None)?
                            } else {
                                let bounds = &ratio_rows[&ratio];
                                let (indices, state) = model40::native_packed_prefill_select(
                                    q,
                                    q_sf,
                                    k,
                                    k_sf,
                                    &index_weights,
                                    &bounds.start,
                                    &bounds.end,
                                    ratio,
                                    topo.is_candidate_source(layer),
                                )?;
                                if state.is_some() {
                                    candidates = state;
                                }
                                indices
                            };
                            if let Some(trace) = trace.as_mut()
                                .filter(|_| model40::PrefillChunkTrace::detailed(layer))
                            {
                                trace.full(layer, "selected", &selected)?;
                            }
                            selection = Some((layer, selected));
                        }
                        "s15_mhc_post_pre" if direct_moe.is_some() => {
                            layer0::mega_mhc_ffn_execute_direct(
                                geo, weights, &mut scratch, direct_moe.as_ref().unwrap(),
                            )?;
                        }
                        "s17_moe_gate" | "s18_moe" if direct_moe.is_some() => {
                            layer0::execute_direct_moe_step(
                                step, geo, weights, &mut scratch, direct_moe.as_ref().unwrap(),
                            )?;
                            if step.id == "s18_moe" {
                                let covered = direct_moe_layers.as_deref_mut().expect("direct prefill coverage");
                                if *covered != layer {
                                    return Err("Direct MegaMoE prefill missed a layer".into());
                                }
                                *covered += 1;
                            }
                        }
                        "s11_attention" => {
                            let mut packed = swa.take().ok_or("Missing packed SWA operand")?;
                            let mut indices = if ratio == 0 {
                                Buffer::reinterpreted(swa_indices, &[n, 128], &[128, 1])
                            } else {
                                let byte_offset = main_offset * KV_HEAD_DIM * size_of::<u16>();
                                if let Some(work) = kv_reuse_work.as_deref_mut() {
                                    let ca_rows = packed.shape[0] - main_offset;
                                    if gathered_source != Some((source, ca_rows)) {
                                        return Err("Missing shared packed prefill CA suffix".into());
                                    }
                                    work.copies_skipped += 1;
                                    work.bytes_skipped += packed.bytes_len() - byte_offset;
                                } else {
                                    let (_, ca) = loaded_ca
                                        .as_ref()
                                        .filter(|(owner, _)| *owner == source)
                                        .ok_or("Missing packed prefill CA gather")?;
                                    packed.copy_from(ca, 0, byte_offset, ca.bytes_len())?;
                                }
                                let index_layer = shares
                                    .index_source_for(layer)
                                    .ok_or("Missing packed prefill index owner")?;
                                let (_, selected) = selection
                                    .as_ref()
                                    .filter(|(owner, _)| *owner == index_layer)
                                    .ok_or("Missing packed prefill index selection")?;
                                kernels.cat_index(meta, swa_indices, selected)?
                            };
                            let cols = if ratio == 0 { 128 } else { 640 };
                            indices.reshape(&[n, 1, cols]);
                            let sink = resident(
                                weights,
                                "layers.0.attn.attn_sink",
                                &[geo.heads],
                                dtype::F32,
                            )?;
                            let q = layer0::scratch_get(&scratch, "q_b_permuted")?;
                            let (context, scale, lse) = if native_mla_layers.is_some() {
                                let (owner, context, scale, lse) = layer0::mla_prefill_call_native_context(
                                    geo, n, q, &packed, &indices, &sink, positions, &rope,
                                )?;
                                mla_context = Some(owner);
                                (context, scale, lse)
                            } else {
                                layer0::mla_prefill_call_permuted(
                                    step.id, geo, n, q, &packed, indices, &sink, positions, &rope,
                                )?
                            };
                            scratch.insert("context_fp8", context);
                            scratch.insert("context_sf", scale);
                            scratch.insert("context_lse", lse);
                        }
                        "s14_out_proj" if packed_s14 || original_sf => {
                            layer0::execute_s14_out_proj(geo, n, weights, &mut scratch, false,
                                packed_s14, original_sf)?;
                            packed_s14_layers += usize::from(packed_s14);
                            original_sf_steps[2] += usize::from(original_sf);
                        }
                        _ => {
                            let taps = model40::execute_row(
                                step, geo, n, ids, weights, &layer_taps,
                                (layer == 0 && step.id == "s1_expand").then_some(residual),
                                &mut scratch, &mut shares, legacy_attention, Handoff::Scratch,
                            )?;
                            if let Some(capture) = historical.as_mut().filter(|_| legacy_attention) {
                                capture.legacy_taps(Some(layer), &taps)?;
                                if step.id == "s3_attn_norm" && topo.kv_sources.contains(&layer) {
                                    let input = layer0::scratch_get(&scratch, "attn_normed")?;
                                    for (lane, capture) in capture.lanes.iter_mut().enumerate() {
                                        capture.attn_normed.insert(layer, historical_n512_bf16_rows(
                                            input, lane, 1, geo.hidden,
                                        )?);
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })();
                result.map_err(|error| {
                    format!("packed prefill layer {layer} {}: {error}", step.id)
                })?;
                if producer_boundary && step.id == "c1b_compress_kv_ratio1" {
                    boundary_kv_stored = true;
                }
                if step.id == "s13_wv_einsum" {
                    if let Some(owner) = mla_context.take() {
                        scratch.remove("context_fp8");
                        scratch.remove("context_sf");
                        scratch.remove("context_lse");
                        owner.release()?;
                        *native_mla_layers.as_deref_mut().expect("native MLA coverage") += 1;
                    }
                }
                if let Some(fingerprints) = &mut fingerprints {
                    fingerprints.layer_output(layer, step.id, n, geo, &scratch)?;
                }
                if let Some(trace) = trace.as_mut() {
                    trace.observe(layer, step, &scratch)?;
                }
            }
            if mla_context.is_some() {
                return Err(format!("Packed prefill layer {layer} did not consume its FlashMLA context"));
            }
            if producer_boundary && !boundary_kv_stored {
                return Err("YOCO producer boundary layer did not write its shared KV".into());
            }
            mhc.finish(layer)?;
            if layer + 1 < walk_layers && !plan.defer_tail {
                model40::hand_off(&mut scratch)?;
            }
        }
        mhc.complete()?;
        // The prompt rows' main keys enter the draft rings at the main
        // model's SWA slots. A producer-only dispatch never reaches the target layers.
        if let Some((feature, rings)) = dspark {
            match dspark_inputs {
                0 if walk_layers < topo.layers => {}
                super::dspark_feature::FEATURE_LAYERS => {
                    let rope = super::dspark_feature::draft_rope(geo, weights, max_context)?;
                    feature.project_and_store(geo, n, native_kv, rings, &rope, positions,
                        meta.swa_slot_mapping())?;
                }
                _ => return Err("Packed prefill did not store every DSpark target-layer feature".into()),
            }
        }
        r11_layer_split_mark(2)?;
        if original_sf && original_sf_steps != [topo.layers; 3] {
            return Err("Original I32 SF did not execute S5, S8 and S14 on every packed prefill layer".into());
        }
        if packed_s14 {
            if packed_s14_layers != topo.layers {
                return Err("Packed prefill S14 did not cover every layer".into());
            }
            eprintln!("DS41F_R10_OBSERVED_PREFILL_S14_PACKED_SF rows=1024 layers=40");
        }
        if let Some(trace) = trace {
            trace.finish()?;
        }

        if let Some(native) = native_engram {
            native.finish()?;
        }
        PrefillStageProfile::mark(profile, PrefillStage::Transformer, false)?;
        if completed_rows.is_empty() && !matches!(tail, PackedPrefillTail::FullLogitsHostTop2) {
            // The dispatch owns its metadata and modules. Wait for its writes
            // before retiring them at a chunk boundary with no logits readback.
            cudamem::stream_synchronize(cudamem::copy_stream())?;
            return Ok(if matches!(tail, PackedPrefillTail::NativeSample(..)) {
                DecodeBatchOutput::Tokens(Vec::new())
            } else {
                DecodeBatchOutput::Logits(Vec::new())
            });
        }
        PrefillStageProfile::mark(profile, PrefillStage::FinalNormAndGather, true)?;
        let steps = model40::tail_steps();
        if let Some(capture) = historical.as_mut().filter(|_| legacy_attention) {
            let _full_logits = layer0::LogitsRowScope::enter(true);
            let mut norms = Taps::new();
            let mut tokens = None;
            for step in steps {
                let taps = layer0::execute(step, geo, n, weights, &norms, None, &mut scratch,
                    true, Handoff::Scratch)?;
                capture.legacy_taps(None, &taps)?;
                if step.id == "s21_lm_head" {
                    let logits = taps.0.iter().find(|tap| tap.name == "t14_logits")
                        .ok_or("A132 packed LM head omitted full logits")?;
                    tokens = Some(full_logits_host_top2(&logits.bytes, n, geo.vocab, completed_rows)?);
                } else {
                    norms = taps;
                }
            }
            return Ok(DecodeBatchOutput::Tokens(tokens.ok_or("A132 packed tail omitted LM head")?));
        }
        let norm = steps
            .first()
            .filter(|s| s.id == "s20_out_norm")
            .ok_or("Missing packed prefill final norm")?;
        layer0::execute(
            norm,
            geo,
            n,
            weights,
            &layer_taps,
            None,
            &mut scratch,
            false,
            Handoff::Scratch,
        )?;
        let normed = layer0::scratch_get(&scratch, layer0::OUT_NORM_BF16)?;
        if let Some(fingerprints) = &mut fingerprints {
            fingerprints.bf16(None, "t13_out_norm", layer0::ResidualRows::Staged(normed), n, geo.hidden)?;
        }
        if matches!(tail, PackedPrefillTail::FullLogitsHostTop2) {
            let logits = layer0::lm_head_device(geo, n, weights, normed)?;
            if logits.dtype != dtype::F32
                || logits.shape != [n, geo.vocab]
                || !logits.is_device()
                || !logits.is_contiguous()
            {
                return Err("Packed prefill full readback requires contiguous device FP32 logits".into());
            }
            let bytes = logits.download()?;
            let tokens = full_logits_host_top2(&bytes, n, geo.vocab, completed_rows)?;
            if let Some(historical) = historical {
                let row_bytes = geo.vocab * size_of::<f32>();
                for (lane, capture) in historical.lanes.iter_mut().enumerate() {
                    let rows = historical_n512_lane_rows(lane, 1)?;
                    capture.logits = Some(bytes[rows.start * row_bytes..rows.end * row_bytes].to_vec());
                }
            }
            if let Some(fingerprints) = fingerprints {
                let row_bytes = geo.vocab * size_of::<f32>();
                for (&row, capture) in fingerprints.rows.iter().zip(fingerprints.captures) {
                    capture.logits = Some(bytes[row * row_bytes..(row + 1) * row_bytes].to_vec());
                }
            }
            return Ok(DecodeBatchOutput::Tokens(tokens));
        }
        let row_bytes = geo.hidden * 2;
        let requests = completed_rows.len();
        let mut last = Buffer::overwritten(&[requests, geo.hidden], dtype::BF16);
        for (row, &source) in completed_rows.iter().enumerate() {
            last.copy_from(normed, source * row_bytes, row * row_bytes, row_bytes)?;
        }
        if let PackedPrefillTail::NativeSample(sampler, rows) = tail {
            PrefillStageProfile::mark(profile, PrefillStage::FinalNormAndGather, false)?;
            let sampler_started = profile.is_some().then(Instant::now);
            let Some(dir) = p4_first_logprobs_dir() else {
                let ids = sampler.sample_prompt_rows(geo, weights, &last, rows)?;
                if let (Some(profile), Some(started)) = (profile.as_deref_mut(), sampler_started) {
                    profile.sampler_wall_ns = Some(started.elapsed().as_nanos());
                }
                return Ok(DecodeBatchOutput::Tokens(ids));
            };
            // The first-logprobs diagnostic: `sample_prompt_rows` split in its two calls, and the FP32
            // logits read back for a host log-softmax (T = 1) and top-20 per row. With
            // `DS41F_P4_FIRST_LOGPROBS_L1=1` the same launch also asks L1's device path for its
            // top-20 (`l1_top` beside the host `top`): the GPU check of the sampler logprobs.
            use std::io::Write;
            let l1 = std::env::var("DS41F_P4_FIRST_LOGPROBS_L1").as_deref() == Ok("1");
            let logits = layer0::lm_head_device(geo, requests, weights, &last)?;
            if l1 {
                sampler.set_logprob_rows(&vec![20; requests]);
            }
            let ids = sampler.sample(&logits, rows)?;
            let l1_rows = if l1 { sampler.take_logprobs() } else { Vec::new() };
            let keys = P4_FIRST_LOGPROB_KEYS.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
            let bytes = logits.download()?;
            let row_bytes = geo.vocab * size_of::<f32>();
            if logits.dtype != dtype::F32 || keys.len() != ids.len() || bytes.len() != requests * row_bytes {
                return Err(format!("First logprobs: {} keys, {} ids, {} logit bytes", keys.len(), ids.len(), bytes.len()));
            }
            std::fs::create_dir_all(dir).map_err(|err| format!("First logprobs {dir}: {err}"))?;
            let rank = std::env::var("DS41F_RANK").unwrap_or_default();
            let path = std::path::Path::new(dir).join(format!("rank{rank}.jsonl"));
            let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path)
                .map_err(|err| format!("First logprobs {}: {err}", path.display()))?;
            for (row, (key, &id)) in keys.iter().zip(&ids).enumerate() {
                let values: Vec<f32> = bytes[row * row_bytes..(row + 1) * row_bytes].as_chunks::<4>().0
                    .iter().map(|word| f32::from_le_bytes(*word)).collect();
                let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = max + values.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
                let mut order: Vec<usize> = (0..values.len()).collect();
                order.select_nth_unstable_by(19, |&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
                order.truncate(20);
                order.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
                let top: Vec<Value> = order.iter().map(|&token| json!([token, values[token] as f64 - lse])).collect();
                let mut line = json!({"prompt_sha256": key, "sampled": id, "token_logprob": values[id] as f64 - lse, "top": top});
                if l1 {
                    let row = l1_rows.get(row).cloned().flatten().ok_or("First logprobs: L1 returned no row")?;
                    line["l1_token"] = json!(row.token);
                    line["l1_top"] = json!(row.top.iter().map(|&(token, logprob)| json!([token, logprob])).collect::<Vec<_>>());
                }
                writeln!(file, "{line}").map_err(|err| format!("First logprobs {}: {err}", path.display()))?;
            }
            if let (Some(profile), Some(started)) = (profile.as_deref_mut(), sampler_started) {
                profile.sampler_wall_ns = Some(started.elapsed().as_nanos());
            }
            return Ok(DecodeBatchOutput::Tokens(ids));
        }
        let logits = layer0::lm_head_device(geo, requests, weights, &last)?;
        let logits =
            layer0::head_logits_tap(logits.dtype, &[requests, geo.vocab], &logits.read_dense()?)?;
        Ok(DecodeBatchOutput::Logits(logits.bytes))
    }
}

#[allow(clippy::too_many_arguments)]
fn store_main_and_index(
    geo: &Geo,
    weights: &mut Weights,
    scratch: &Scratch,
    n: usize,
    native: &NativeDecodeKv,
    kernels: &NativePrefillKernels,
    metadata: &NativePrefillMetadata,
    pool: &mut BatchSource,
    rows: &RatioRows,
    main_rope: &Buffer,
    index_rope: &Buffer,
    historical: Option<(&mut HistoricalN512Capture, usize)>,
    projection: Option<&crate::native_prefill_projection::CurrentHiddenProjection>,
) -> Result<(), String> {
    if crate::native_prefill_projection::requested() && projection.is_none() {
        return Err("Original prefill compressor input was not prepared".into());
    }
    let input = layer0::scratch_get(scratch, "attn_normed")?;
    let kv = if pool.ratio == 2 {
        let (score, latent) = if let Some(projection) = projection {
            projection.compressor_parts()?
        } else {
            (layer0::decoder_compressor_projection_device(geo, n, weights, "wgate", input)?,
             layer0::decoder_compressor_projection_device(geo, n, weights, "wkv", input)?)
        };
        let state = pool
            .compressor
            .as_mut()
            .ok_or("Missing native compressor state owner")?;
        kernels.compress_r2(metadata, &score, &latent, state)?
    } else if let Some(projection) = projection {
        projection.shared_kv()?
    } else {
        let weight = resident(
            weights,
            "layers.0.attn.compressor.wkv.weight",
            &[KV_HEAD_DIM, geo.hidden],
            dtype::BF16,
        )?;
        let input = input.view(&[n, geo.hidden], &[geo.hidden as i64, 1]);
        gemm_nt_bf16_desc_m(
            &input,
            &weight,
            n,
            geo.hidden,
            KV_HEAD_DIM,
            "batch.prefill_compress_r1",
            n,
            "compressor.wkv",
            r11_prefill_gemm_dynamic_m(),
        )?
    };
    let norm = resident(
        weights,
        "layers.0.attn.compressor.norm.weight",
        &[KV_HEAD_DIM],
        dtype::BF16,
    )?;
    let pre_rope = native.store_main(
        &pool.main,
        &kv,
        &norm,
        main_rope,
        &rows.positions,
        &rows.slots,
    )?;
    if let Some((historical, pages_per_slot)) = historical {
        let layer = weights.layer();
        let (ratio, page) = (pool.ratio, pool.main.page);
        if !matches!((layer, ratio), (2 | 8 | 14, 2) | (20, 1))
            || pages_per_slot != 5 || pool.main.num_blocks != HISTORICAL_N512_WIDTH * pages_per_slot
            || pool.main.block_stride != page * PACKED_KV_BYTES_PER_TOKEN
            || page != layer0::KV_ALLOCATION_PAGE / ratio
            || kv.dtype != dtype::BF16 || !kv.is_contiguous() || !kv.is_device()
            || kv.shape != [HISTORICAL_N512_WIDTH * HISTORICAL_N512_ROWS / ratio, KV_HEAD_DIM]
        {
            return Err("Historical N512 packed compressor output does not match the original sources".into());
        }
        let original_norm = weights.get("layers.0.attn.compressor.norm.weight")?;
        for (lane, capture) in historical.lanes.iter_mut().enumerate() {
            let live = historical_n512_lane_rows(lane, ratio)?;
            let projected = bf16_rows(&kv, live.start, live.len());
            // The packed page is already quantized. The old tail supplies
            // its pre-store BF16 dense rows for the independent bound.
            let original = model40::compressor_rows_device(
                geo, live.len(), ratio, &projected, &original_norm.bytes, HISTORICAL_N512_ROWS,
            )?;
            let record_bytes = live.len() * PACKED_KV_BYTES_PER_TOKEN;
            let native_store = pool.main.bytes.download_at(lane * pages_per_slot * pool.main.block_stride,
                record_bytes)?;
            let native_pre_rope = historical_n512_bf16_rows(&pre_rope, lane, ratio, KV_HEAD_DIM)?;
            let store = original.store_page_buffer.download_at(0, record_bytes)?;
            let pre_rope = historical_n512_pre_rope_bytes(
                original.pre_rope, original.pre_rope_device, live.len(),
            )?;
            if native_store != store || native_pre_rope != pre_rope {
                let (store_different, store_first) = crate::decode40::bit_diff(&store, &native_store);
                let (pre_rope_different, pre_rope_first) = crate::decode40::bit_diff(&pre_rope, &native_pre_rope);
                historical.native_tail_differences.push(json!({
                    "lane": lane, "layer": layer, "ratio": ratio,
                    "store_different_bytes": store_different, "store_first_byte": store_first,
                    "pre_rope_different_bytes": pre_rope_different, "pre_rope_first_byte": pre_rope_first,
                }));
            }
            capture.attn_normed.insert(layer, historical_n512_bf16_rows(input, lane, 1, geo.hidden)?);
            capture.sources.insert(layer, model40::SourceRows {
                ratio, positions: original.positions, store, dense: original.dense_device.download()?, pre_rope,
            });
        }
    }
    let weight = resident(
        weights,
        "layers.0.attn.indexer.wk.weight",
        &[128, KV_HEAD_DIM],
        dtype::BF16,
    )?;
    let norm = resident(
        weights,
        "layers.0.attn.indexer.k_norm.weight",
        &[128],
        dtype::BF16,
    )?;
    let count = rows.positions.shape[0];
    let projected = gemm_nt_bf16_m(
        &pre_rope,
        &weight,
        count,
        KV_HEAD_DIM,
        128,
        "batch.prefill_index_k",
        count,
        "indexer.wk",
        r11_prefill_gemm_dynamic_m(),
    )?;
    model40::native_store_index_k(
        pool.ratio,
        &projected,
        &norm,
        index_rope,
        &rows.positions,
        &rows.slots,
        &pool.index,
    )
}
#[cfg(test)]
mod tests {
    use super::*;

    /// `DS41F_P4_VISION_TIMING` (diagnostics, default off): every timing line is built only inside a
    /// block that checks the switch, and goes to stderr (one write per line), never to stdout.
    #[test]
    fn vision_timing_lines_are_off_by_default_and_never_on_stdout() {
        let source = include_str!("prefill_batch_forward.rs");
        let body = &source[..source.find("#[cfg(test)]\nmod tests {").unwrap()];
        // `eprintln!` contains `println!`: stdout prints are the difference.
        assert_eq!(body.matches("println!").count(), body.matches("eprintln!").count(), "the forward path prints to stdout");
        for tag in ["\"DS41F-P4-VISION-TIMING ", "\"DS41F-P4-VISION-IMAGE "] {
            let at = body.find(tag).unwrap_or_else(|| panic!("{tag} missing"));
            let before = &body[at.saturating_sub(1800)..at];
            assert!(before.contains("std::env::var(\"DS41F_P4_VISION_TIMING\").as_deref() == Ok(\"1\")"), "{tag} not behind the switch");
            assert!(before.rfind("if let Some(started)").is_some(), "{tag} not inside the switched block");
            let after = &body[at..(at + 700).min(body.len())];
            assert!(after.contains("std::io::stderr().lock().write_all"), "{tag} not written to stderr");
        }
    }

    /// The per-request image encodings: kept under the cap, refused over it (the later dispatch then
    /// runs the tower again), dropped one by one or with their request, the byte count exact.
    #[test]
    fn image_encodings_keep_under_the_cap_and_forget_with_the_request() {
        let mut cache: ImageEncodings<Vec<u8>> = ImageEncodings::new(100);
        assert!(cache.insert(1, 10, Rc::new(vec![0; 40]), 40));
        assert!(cache.insert(1, 500, Rc::new(vec![1; 40]), 40));
        // Over the cap: not kept, nothing else changes.
        assert!(!cache.insert(2, 10, Rc::new(vec![2; 40]), 40));
        assert_eq!((cache.len(), cache.bytes()), (2, 80));
        assert!(cache.get(2, 10).is_none());
        assert_eq!(cache.get(1, 500).unwrap()[0], 1);
        // Re-inserting a key replaces it (no double count).
        assert!(cache.insert(1, 10, Rc::new(vec![3; 30]), 30));
        assert_eq!((cache.len(), cache.bytes()), (2, 70));
        cache.remove(1, 10);
        assert_eq!((cache.len(), cache.bytes()), (1, 40));
        assert!(cache.insert(2, 10, Rc::new(vec![2; 60]), 60));
        cache.forget(1);
        assert_eq!((cache.len(), cache.bytes()), (1, 60));
        assert!(cache.get(1, 500).is_none() && cache.get(2, 10).is_some());
        cache.forget(2);
        assert_eq!((cache.len(), cache.bytes()), (0, 0));
        // A zero cap keeps nothing (every later dispatch encodes again).
        let mut none: ImageEncodings<Vec<u8>> = ImageEncodings::new(0);
        assert!(!none.insert(1, 0, Rc::new(vec![0; 1]), 1));
    }

    fn row(
        request: usize,
        slot: usize,
        prompt: &[usize],
        tokens: Range<usize>,
    ) -> PackedPrefillRequest<'_> {
        PackedPrefillRequest {
            request,
            slot,
            prompt,
            tokens,
        }
    }

    #[test]
    fn historical_n512_packed_taps_keep_seed_bytes_and_census_lane_local() {
        let mut capture = HistoricalN512Capture {
            lanes: std::array::from_fn(|_| {
                let mut lane = PrefillCapture::new(512, 511);
                lane.historical_taps = Some(Default::default());
                lane
            }),
            native_tail_differences: Vec::new(),
            legacy: None,
        };
        let bytes = [vec![0x15; 512 * 4], vec![0x26; 512 * 4]].concat();
        let tap = tapio::raw_tap("t05_kv_swa", &[1024, 1, 1], "f32", &bytes);
        capture.legacy_taps(Some(4), &Taps(vec![tap])).unwrap();
        for (lane, capture) in capture.lanes.iter().enumerate() {
            let expected = if lane == 0 { 0x15 } else { 0x26 };
            assert_eq!(capture.kv_swa[&4], vec![expected; 512 * 4]);
            assert_eq!(capture.historical_taps.as_ref().unwrap()["t05_kv_swa"], [1, 512 * 4]);
        }
        for bad_shape in [[512, 2, 1], [1024, 2, 1]] {
            let wrong = tapio::raw_tap("t05_kv_swa", &bad_shape, "f32", &bytes);
            assert!(capture.legacy_taps(Some(4), &Taps(vec![wrong])).is_err());
        }
    }

    #[test]
    fn historical_n512_joined_scale_rows_do_not_spill_between_lanes() {
        let (lane_rows, packed_rows, groups, words) = (512, 1024, 8, 32);
        let [s0, s1, s2] = historical_n512_scale_stride(lane_rows, words);
        let [d0, d1, d2] = historical_n512_scale_stride(packed_rows, words);
        for group in 0..groups {
            for word in 0..words {
                let column = group * words + word;
                for row in [0, lane_rows - 1] {
                    let source = group as i64 * s1 + word as i64 * s2 + row as i64 * s0;
                    assert_eq!(source, (column * lane_rows + row) as i64);
                    for lane in 0..HISTORICAL_N512_WIDTH {
                        let dest = group as i64 * d1 + word as i64 * d2
                            + (lane * lane_rows + row) as i64 * d0;
                        assert_eq!(dest, (column * packed_rows + lane * lane_rows + row) as i64);
                        assert!(dest < (packed_rows * groups * words) as i64);
                    }
                }
            }
        }
    }

    #[test]
    fn historical_n512_capture_accepts_the_original_reference_pre_rope_readback() {
        let row_bytes = KV_HEAD_DIM * size_of::<u16>();
        let host = vec![7; 256 * row_bytes];
        let original_address = host.as_ptr();
        let got = historical_n512_pre_rope_bytes(host, None, 256).unwrap();
        assert_eq!(got.as_ptr(), original_address);
        assert!(got.iter().all(|&byte| byte == 7));
        assert!(historical_n512_pre_rope_bytes(Vec::new(), None, 256).is_err());
        assert!(historical_n512_pre_rope_bytes(vec![0; 255 * row_bytes], None, 256).is_err());
        let invalid_device = Buffer::host(&[256, KV_HEAD_DIM], dtype::BF16);
        assert!(historical_n512_pre_rope_bytes(Vec::new(), Some(invalid_device), 256).is_err());
    }

    #[test]
    fn historical_n512_capture_keeps_both_actual_batch_lanes_separate() {
        assert_eq!(historical_n512_lane_rows(0, 1).unwrap(), 0..512);
        assert_eq!(historical_n512_lane_rows(1, 1).unwrap(), 512..1024);
        assert_eq!(historical_n512_lane_rows(0, 2).unwrap(), 0..256);
        assert_eq!(historical_n512_lane_rows(1, 2).unwrap(), 256..512);
        assert!(historical_n512_lane_rows(2, 1).is_err());
        assert!(historical_n512_lane_rows(0, 0).is_err());

        let prompts = [vec![1; 512], vec![2; 512]];
        let requests = std::array::from_fn::<_, 2, _>(|lane| PackedPrefillRequest {
            request: lane, slot: lane, prompt: &prompts[lane], tokens: 0..512,
        });
        let completed = finished_rows(&requests);
        assert_eq!(completed, [511, 1023]);
        let mut logits = vec![0u8; 1024 * 3 * size_of::<f32>()];
        for (token, offset) in [1, 2].into_iter().zip(completed.iter().map(|row| row * 12)) {
            let at = offset + token * size_of::<f32>();
            logits[at..at + size_of::<f32>()].copy_from_slice(&1f32.to_le_bytes());
        }
        assert_eq!(full_logits_host_top2(&logits, 1024, 3, &completed).unwrap(), [1, 2]);
    }

    #[test]
    fn original_ca_segment_sizes_cover_the_packed_prefix_and_full_history() {
        for (lanes, query, end) in [(1usize, 16usize, 16usize), (32, 16, 16), (2, 512, 512), (1, 1024, 8192)] {
            let lanes_and_positions = (0..lanes).collect::<Vec<_>>();
            let pages_per_lane = end.div_ceil(128usize);
            let pages = (0..lanes * pages_per_lane).map(|page| page as i32).collect::<Vec<_>>();
            let segments = lanes_and_positions.iter().map(|&lane| PrefillSegment {
                tokens: end - query..end,
                state_block: lane,
                swa_valid_start: (end - query).saturating_sub(128),
                page_table: &pages[lane * pages_per_lane..(lane + 1) * pages_per_lane],
            }).collect::<Vec<_>>();
            let metadata = prepare_prefill_batch(&segments, &PrefillGeometry {
                page_rows: 128, page_count: pages.len(), state_count: lanes,
                swa_ring: 129, swa_window: 128, dense_ratios: &[], sparse_ratios: &[1, 2],
            }).unwrap();
            let ratio_rows = |ratio| metadata.by_ratio[&ratio].gather.total_k as usize;
            assert_eq!((ratio_rows(1), ratio_rows(2)), (lanes * end, lanes * (end / 2)));
            let main_offset = usize::try_from(metadata.swa_history.total_k).unwrap() + metadata.positions.len();
            assert_eq!(main_offset, lanes * (128 + query));
            let total: usize = [0, 2, 1].into_iter().map(|ratio| {
                let ca = if ratio == 0 { 0 } else { ratio_rows(ratio) };
                let owner = Buffer::host(&[main_offset + ca, KV_HEAD_DIM], dtype::BF16);
                assert_eq!(bf16_rows(&owner, 0, main_offset).bytes_len(), main_offset * 1024);
                if ratio != 0 {
                    let suffix = bf16_rows(&owner, main_offset, ca);
                    assert_eq!(suffix.address(), owner.address() + main_offset * 1024);
                    assert_eq!(suffix.address() + suffix.bytes_len(), owner.address() + owner.bytes_len());
                    return suffix.bytes_len() * if ratio == 1 { 20 } else { 18 };
                }
                0
            }).sum();
            assert_eq!(ca_suffix_copy_bytes(ratio_rows(1), ratio_rows(2)), total);
        }
    }

    #[test]
    fn prefill_kv_reuse_exposes_only_the_current_ratio_rows() {
        let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
        let geo = Geo::from_json(config).unwrap();
        let mut topo = Topology::from_json(config).unwrap();
        assert!(prefill_kv_reuse_topology(&geo, &topo));
        topo.kv_sources[3] += 1;
        assert!(!prefill_kv_reuse_topology(&geo, &topo));
        topo.kv_sources[3] -= 1;
        topo.compress_ratios[19] -= 1;
        assert!(!prefill_kv_reuse_topology(&geo, &topo));
        let topo = Topology::from_json(config).unwrap();
        let scopes = topo.scopes();

        let pages = (0..8).collect::<Vec<_>>();
        let metadata = prepare_prefill_batch(
            &[PrefillSegment {
                tokens: 0..PREFILL_KV_REUSE_ROWS,
                state_block: 0,
                swa_valid_start: 0,
                page_table: &pages,
            }],
            &PrefillGeometry {
                page_rows: 128,
                page_count: pages.len(),
                state_count: 1,
                swa_ring: 129,
                swa_window: 128,
                dense_ratios: &[],
                sparse_ratios: &[1, 2],
            },
        )
        .unwrap();
        let row_bytes = KV_HEAD_DIM * size_of::<u16>();
        let cached = usize::try_from(metadata.swa_history.total_k).unwrap();
        assert_eq!(cached, 128);
        let main_offset = cached + metadata.positions.len();
        let buffer = Buffer::host(&[main_offset + PREFILL_KV_REUSE_ROWS, KV_HEAD_DIM], dtype::BF16);
        let mut copies_skipped = 0;
        let mut bytes_skipped = 0;
        let mut gathered = None;
        let mut gathers = 0;
        for layer in 0..40 {
            let ratio = geo.ratio(layer);
            let ca_rows = metadata.by_ratio.get(&ratio)
                .map_or(0, |rows| usize::try_from(rows.gather.total_k).unwrap());
            assert_eq!(ca_rows, PREFILL_KV_REUSE_ROWS.checked_div(ratio).unwrap_or(0));
            let steps = model40::layer_steps(layer, &scopes);
            let swa = steps.iter().position(|step| step.id == "s7_kv_norm_rope").unwrap();
            let attn = steps.iter().position(|step| step.id == "s11_attention").unwrap();
            assert!(swa < attn);
            if let Some(source_step) = steps.iter().position(|step| {
                matches!(step.id, "c1_compress_kv" | "c1b_compress_kv_ratio1")
            }) {
                assert!(source_step < swa);
                let suffix = bf16_rows(&buffer, main_offset, ca_rows);
                gathered = Some((layer, suffix.address(), suffix.bytes_len()));
                gathers += 1;
            }
            let packed = bf16_rows(&buffer, 0, main_offset + ca_rows);
            assert_eq!(packed.address(), buffer.address());
            assert_eq!(packed.bytes_len(), (main_offset + ca_rows) * row_bytes);
            let history = bf16_rows(&packed, 0, cached);
            let current = bf16_rows(&packed, cached, PREFILL_KV_REUSE_ROWS);
            assert_eq!(history.address() + history.bytes_len(), current.address());
            assert_eq!(history.bytes_len() + current.bytes_len(), main_offset * row_bytes);
            if ratio != 0 {
                let suffix = bf16_rows(&packed, main_offset, ca_rows);
                assert_eq!(suffix.address(), current.address() + current.bytes_len());
                assert_eq!(suffix.bytes_len(), ca_rows * row_bytes);
                let source = ShareCache::nearest_source(layer, &topo.kv_sources).unwrap();
                assert_eq!(gathered, Some((source, suffix.address(), suffix.bytes_len())));
                assert_eq!(suffix.address() + suffix.bytes_len(), packed.address() + packed.bytes_len());
                copies_skipped += 1;
                bytes_skipped += suffix.bytes_len();
            }
        }
        assert_eq!((gathers, copies_skipped, bytes_skipped), (4, 38, 30_408_704));
    }

    #[test]
    fn prefill_batch_baseline_copies_only_live_index_planes() {
        for compact in [false, true] {
            let (c2, c1) = (model40::index_k_page_stride_of(64, compact), model40::index_k_page_stride_of(128, compact));
            assert_eq!(
                index_cache_ranges(7, 64, c2, N16_PROMPT_ROWS / 2).collect::<Vec<_>>(),
                [7 * c2..7 * c2 + 512, 7 * c2 + 4096..7 * c2 + 4128]
            );
            assert_eq!(
                index_cache_ranges(7, 128, c1, N16_PROMPT_ROWS).collect::<Vec<_>>(),
                [7 * c1..7 * c1 + 1024, 7 * c1 + 8192..7 * c1 + 8256]
            );
            assert_eq!(
                index_cache_ranges(8, 64, c2, N16_PROMPT_ROWS / 2).collect::<Vec<_>>(),
                [8 * c2..8 * c2 + 512, 8 * c2 + 4096..8 * c2 + 4128]
            );
        }
    }

    #[test]
    fn prefill_batch_baseline_copies_full_and_partial_index_pages_without_padding() {
        for compact in [false, true] {
            for page_rows in [64, 128] {
                let stride = model40::index_k_page_stride_of(page_rows, compact);
                let spans: Vec<_> = index_cache_ranges(65, page_rows, stride, page_rows + 1).collect();
                let start = 65 * stride;
                let next = start + stride;
                assert_eq!(
                    spans,
                    [
                        start..start + page_rows * 64,
                        start + page_rows * 64..start + page_rows * 68,
                        next..next + 64,
                        next + page_rows * 64..next + page_rows * 64 + 4,
                    ]
                );
                // A full page writes all of its compact page.
                if compact {
                    assert_eq!(spans[1].end, next, "a full compact page has no gap");
                }
            }
            for prompt in [512, 1024, 8192] {
                for ratio in [1, 2] {
                    let pages = prompt / layer0::KV_ALLOCATION_PAGE;
                    let stride_slots = pages + 1;
                    let page_rows = layer0::KV_ALLOCATION_PAGE / ratio;
                    let stride = model40::index_k_page_stride_of(page_rows, compact);
                    let first = 3 * stride_slots;
                    let spans: Vec<_> = index_cache_ranges(first, page_rows, stride, prompt / ratio).collect();
                    assert_eq!(spans.len(), 2 * pages);
                    assert_eq!(spans.iter().map(Range::len).sum::<usize>(), (prompt / ratio) * 68);
                    assert_eq!(spans[0].start, first * stride);
                    assert!(spans.last().unwrap().end <= (first + pages) * stride);
                }
            }
        }
    }

    #[test]
    fn embedding_before_engram_applies_to_one_complete_n1024_prompt() {
        let prompt = vec![1; 1024];
        let longer = vec![2; 2048];
        assert!(is_single_full_n1024(&[row(5, 1, &prompt, 0..1024)]));
        assert!(!is_single_full_n1024(&[row(5, 1, &prompt, 1..1024)]));
        assert!(!is_single_full_n1024(&[row(5, 1, &longer, 0..1024)]));
        assert!(!is_single_full_n1024(&[row(5, 1, &longer, 1024..2048)]));
        assert!(!is_single_full_n1024(&[
            row(5, 1, &prompt[..512], 0..512),
            row(9, 2, &prompt[..512], 0..512),
        ]));
    }

    /// A lone 1024-token prompt under YOCO (a short-prompt tail admitted whole) keeps the
    /// usual order: the single-N1024 order is refused by the YOCO check, which used to fail
    /// the dispatch and the backend with it.
    #[test]
    fn a_lone_n1024_prompt_under_yoco_keeps_the_usual_order() {
        let prompt = vec![1; 1024];
        let lone = [row(5, 1, &prompt, 0..1024)];
        assert!(single_n1024_embedding_first(true, &lone, YocoDispatch::Off));
        assert!(!single_n1024_embedding_first(true, &lone, YocoDispatch::Tail));
        assert!(!single_n1024_embedding_first(true, &lone, YocoDispatch::Producer));
        assert!(!single_n1024_embedding_first(false, &lone, YocoDispatch::Off));
        assert!(!single_n1024_embedding_first(true, &[row(5, 1, &prompt, 1..1024)], YocoDispatch::Off));
    }

    #[test]
    fn embedding_before_engram_requires_untapped_native_producers() {
        let native_hash = json!({"comparison_enabled": false});
        let compared_hash = json!({"comparison_enabled": true});
        assert!(validate_embedding_before_engram(false, true, Some(&native_hash)).is_ok());
        assert!(validate_embedding_before_engram(true, true, Some(&native_hash)).is_err());
        assert!(validate_embedding_before_engram(false, false, Some(&native_hash)).is_err());
        assert!(validate_embedding_before_engram(false, true, None).is_err());
        assert!(validate_embedding_before_engram(false, true, Some(&compared_hash)).is_err());
    }

    #[test]
    fn prefill_batch_finishes_only_terminal_segments() {
        let n16 = vec![1; 16];
        let n512 = vec![2; 512];
        let n8192 = vec![3; 8192];
        let requests = [
            row(5, 1, &n512, 0..512),
            row(9, 2, &n8192, 7680..8192),
            row(7, 3, &n16, 0..1),
        ];
        assert_eq!(finished_rows(&requests), [511, 1023]);
        assert!(finished_rows(&[row(8, 0, &n8192, 0..1024)]).is_empty());
        assert_eq!(
            finished_rows(&[row(8, 0, &n16, 0..16), row(9, 1, &n16, 0..16)]),
            [15, 31]
        );
    }

    #[test]
    fn packed_fingerprint_retains_original_taps_for_finished_offsets() {
        let geo = Geo::from_json(include_str!("../../ds41f-model/tests/fixtures/config.json")).unwrap();
        let n = 3;
        let hidden = geo.hidden;
        let group_width = layer0::MlaPlan::group_size(&geo) * geo.head_dim;
        let context_bytes = geo.o_groups * group_width;
        let residual: Vec<_> = (0..n)
            .flat_map(|row| std::iter::repeat_n(0x3f80u16 + row as u16, hidden))
            .flat_map(u16::to_le_bytes)
            .collect();
        let context: Vec<_> = (0..n)
            .flat_map(|row| std::iter::repeat_n(0xa0 + row as u8, context_bytes))
            .collect();
        let mut scratch = Scratch::new();
        for key in ["attn_normed", "attn_out", "moe_out"] {
            let mut buffer = Buffer::host(&[n, hidden], dtype::BF16);
            buffer.upload(&residual).unwrap();
            scratch.insert(key, buffer);
        }
        let mut buffer = Buffer::host(&[n, geo.o_groups, group_width], dtype::FP8_E4M3);
        buffer.upload(&context).unwrap();
        scratch.insert("context_fp8", buffer);

        let mut captures = [PrefillCapture::new(1, 0), PrefillCapture::new(1, 0)];
        let mut packed = PackedFingerprintRows { rows: &[0, 2], captures: &mut captures };
        packed.bf16(Some(0), "t00_residual_in", layer0::ResidualRows::Bf16(&residual), n, hidden).unwrap();
        for step in ["s3_attn_norm", "s12_context", "s14_out_proj", "s18_moe"] {
            packed.layer_output(0, step, n, &geo, &scratch).unwrap();
        }
        packed.bf16(None, "t13_out_norm", layer0::ResidualRows::Staged(&scratch["attn_normed"]), n, hidden).unwrap();
        let original_norm = tapio::bf16_as_f32_tap("t13_out_norm", &[n, hidden], &residual);
        for (row, capture) in [0, 2].into_iter().zip(&mut captures) {
            let expected_norm = &original_norm.bytes[row * hidden * 4..(row + 1) * hidden * 4];
            let expected_context = &context[row * context_bytes..(row + 1) * context_bytes];
            let expected_logits: Vec<_> = [2.0f32, 1.0].into_iter().flat_map(f32::to_le_bytes).collect();
            capture.logits = Some(expected_logits.clone());
            let mut expected = Vec::new();
            for name in PrefillCapture::LAYER_TAPS {
                expected.extend_from_slice(if name == "t09_context" { expected_context } else { expected_norm });
            }
            let proof = row_fingerprint(capture, 0, 1).unwrap();
            assert_eq!(proof["cells"], 5);
            assert_eq!(proof["taps_sha256"], tapio::sha256_hex(&expected));
            assert_eq!(proof["tail_norm_sha256"], tapio::sha256_hex(expected_norm));
            assert_eq!(proof["logits_sha256"], tapio::sha256_hex(&expected_logits));
        }
    }

    #[test]
    fn full_prefill_readback_checks_partial_chunks_and_samples_finished_offsets() {
        let bytes: Vec<_> = [
            9.0f32, 0.0, 1.0,
            1.0, 2.0, 8.0,
            1.0, 8.0, 8.0,
        ]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
        assert!(full_logits_host_top2(&bytes, 3, 3, &[]).unwrap().is_empty());
        assert_eq!(full_logits_host_top2(&bytes, 3, 3, &[1, 2]).unwrap(), [2, 1]);
        assert!(full_logits_host_top2(&bytes[..24], 3, 3, &[]).is_err());
        assert!(full_logits_host_top2(&bytes, 3, 3, &[3]).is_err());
        let mut nonfinite = bytes;
        nonfinite[12..16].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(full_logits_host_top2(&nonfinite, 3, 3, &[1]).is_err());
    }

    #[test]
    fn prefill_batch_continuation_tracks_slot_request_and_prefix() {
        let prompt = vec![3; 8192];
        let mut progress = PackedPrefillProgress::default();
        assert!(progress
            .validate(&[row(5, 0, &prompt, 1..1024)], 2, 8208, 5)
            .is_err());
        let first = [row(5, 0, &prompt, 0..1024)];
        progress.validate(&first, 2, 8208, 5).unwrap();
        progress.commit(&first);
        for invalid in [
            row(5, 1, &prompt, 0..1024),
            row(5, 0, &prompt, 1025..2048),
            row(6, 0, &prompt, 1024..2048),
        ] {
            assert!(progress.validate(&[invalid], 2, 8208, 5).is_err());
        }
        let mut stale = prompt.clone();
        stale[1023] = 4;
        assert!(progress
            .validate(&[row(5, 0, &stale, 1024..2048)], 2, 8208, 5)
            .is_err());
        for begin in (1024..8192).step_by(1024) {
            let chunk = [row(5, 0, &prompt, begin..begin + 1024)];
            progress.validate(&chunk, 2, 8208, 5).unwrap();
            progress.commit(&chunk);
        }
        assert!(progress.pending.is_empty());
        assert!(progress
            .validate(&[row(6, 0, &prompt, 0..1024)], 2, 8208, 5)
            .is_ok());
    }

    /// The prefix hash: extended chunk by chunk from any cut it equals the hash of
    /// the whole prefix, and one changed id at any position changes it.
    #[test]
    fn prefix_hash_extends_like_the_whole_prefix_and_catches_one_changed_id() {
        let ids: Vec<usize> = (0..10_000).map(|i| (i * 7919) % 129_280).collect();
        let whole = PrefixHash::of(&ids);
        for cut in [0, 1, 2, 3, 4, 5, 2048, 4097, 9_999, 10_000] {
            assert_eq!(PrefixHash::of(&ids[..cut]).extend(cut, &ids[cut..]), whole, "cut {cut}");
        }
        let mut chunked = PrefixHash::EMPTY;
        let mut at = 0;
        for size in [1, 2, 3, 2048, 5, 7000, 941] {
            chunked = chunked.extend(at, &ids[at..at + size]);
            at += size;
        }
        assert_eq!(at, ids.len());
        assert_eq!(chunked, whole);
        for position in [0, 1, 2, 3, 4, 5000, 9_998, 9_999] {
            let mut changed = ids.clone();
            changed[position] ^= 1;
            assert_ne!(PrefixHash::of(&changed), whole, "position {position}");
        }
    }

    /// A continuation scans only the rows no dispatch has checked: an out-of-vocabulary id in
    /// the new chunk is refused, a committed chunk records its rows as checked, and the prefix
    /// of a cache install (checked by no dispatch of this request) is scanned by the next chunk.
    #[test]
    fn prefill_batch_continuation_checks_each_row_against_the_vocabulary_once() {
        let prompt = vec![3; 4096];
        let mut progress = PackedPrefillProgress::default();
        let first = [row(5, 0, &prompt, 0..1024)];
        progress.validate(&first, 2, 8208, 5).unwrap();
        progress.commit(&first);
        assert_eq!((progress.pending[&0].rows, progress.pending[&0].checked), (1024, 1024));
        assert_eq!(progress.pending[&0].prefix_hash, PrefixHash::of(&prompt[..1024]));
        let mut bad_chunk = prompt.clone();
        bad_chunk[1500] = 9;
        assert!(progress.validate(&[row(5, 0, &bad_chunk, 1024..2048)], 2, 8208, 5).is_err());
        let second = [row(5, 0, &prompt, 1024..2048)];
        progress.validate(&second, 2, 8208, 5).unwrap();
        progress.commit(&second);
        assert_eq!(progress.pending[&0].checked, 2048);
        assert_eq!(progress.pending[&0].prefix_hash, PrefixHash::of(&prompt[..2048]), "extended by the chunk");

        let mut hit = prompt.clone();
        hit[10] = 9;
        let mut installed = PackedPrefillProgress::default();
        installed.pending.insert(0, PartialPrefill {
            request: 5, rows: 1024, prompt_rows: 4096, prefix_hash: PrefixHash::of(&hit[..1024]), checked: 0,
        });
        assert!(installed.validate(&[row(5, 0, &hit, 1024..2048)], 2, 8208, 5).is_err(), "install prefix scanned");
        installed.pending.insert(0, PartialPrefill {
            request: 5, rows: 1024, prompt_rows: 4096, prefix_hash: PrefixHash::of(&prompt[..1024]), checked: 0,
        });
        installed.validate(&[row(5, 0, &prompt, 1024..2048)], 2, 8208, 5).unwrap();
    }

    /// Prefix cache (reservation, hit install and capture) on the fake device: the reservation is
    /// allocated with the engine, consecutive cache pages merge into one copy, capture is the
    /// reverse of install, an install accepts a granted slot whose previous occupant's decode
    /// position is still recorded (the first device gate stopped there), and the copied bytes
    /// land where the engine reads them.
    #[test]
    fn prefix_cache_install_and_capture_copy_pages_and_rings() {
        let _device = crate::cudamem::fake::enter_device();
        let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
        let geo = Geo::from_json(config).unwrap();
        let topo = Topology::from_json(config).unwrap();
        reserve_prefix_cache(4, 2);
        let built = NativeDecodeBatch::new(&geo, &topo, 8, 640);
        reserve_prefix_cache(0, 0);
        let mut engine = built.unwrap();
        let geometry = engine.prefix_cache_geometry().expect("reserved");
        assert_eq!((geometry.pages, geometry.state_slots), (4, 2));
        assert_eq!(geometry.state_slot_bytes, YOCO_BOUNDARY_LAYER * engine.swa_geo.block_stride);
        let sources = engine.sources.len();
        assert!(sources > 0);
        let install = engine.prefix_cache_copies(1, &[2, 3], 1, true).unwrap();
        assert_eq!(install.len(), 2 * sources + YOCO_BOUNDARY_LAYER, "pages 2 and 3 merge");
        let capture = engine.prefix_cache_copies(1, &[2, 3], 1, false).unwrap();
        assert!(install.iter().zip(&capture).all(|(i, c)| (i.0, i.1, i.2) == (c.1, c.0, c.2)));
        assert_eq!(engine.prefix_cache_copies(1, &[3, 2], 1, true).unwrap().len(), 4 * sources + YOCO_BOUNDARY_LAYER);
        assert!(engine.prefix_cache_copies(1, &[4], 0, true).is_err(), "page outside the cache");
        assert!(engine.prefix_cache_copies(1, &[0], 2, true).is_err(), "snapshot slot outside the cache");
        // Continued capture: the pages before `from` are left alone, the rings still copied.
        let past = engine.prefix_cache_copies_from(1, &[2, 3], 1, 1, false).unwrap();
        assert_eq!(past.len(), capture.len(), "page 3 alone: one copy per pool, as the merged pair");
        let rings = YOCO_BOUNDARY_LAYER;
        assert_eq!(past[past.len() - rings..], capture[capture.len() - rings..]);
        assert!(past[..past.len() - rings].iter().zip(&capture).all(|(p, c)| p.2 * 2 == c.2 && p.0 > c.0 && p.1 > c.1));
        assert!(engine.prefix_cache_copies_from(1, &[2, 3], 3, 1, false).is_err(), "from past the pages");

        // Slot 0, cache page 0 and snapshot slot 0: every copy starts at a buffer's base address,
        // which is what the fake device's copy resolves.
        let _stream = ds41f_shim::stream::install(1 as *mut core::ffi::c_void).unwrap();
        let (&layer, source) = engine.sources.iter().next().unwrap();
        let stride = source.main.block_stride;
        let slot_main = source.main.bytes.address();
        let cache_main = engine.prefix_cache.as_ref().unwrap().main[&layer].0.address();
        let ring_stride = engine.swa_geo.block_stride;
        let slot_ring = engine.swa[0].bytes.address();
        let cache_ring = engine.prefix_cache.as_ref().unwrap().rings[0].address();
        let pattern = |seed: u8, len: usize| (0..len).map(|i| seed.wrapping_add(i as u8)).collect::<Vec<u8>>();
        let read = |address: usize, len: usize| {
            let mut bytes = vec![0; len];
            crate::cudamem::download_raw(&mut bytes, address as *const _).unwrap();
            bytes
        };
        crate::cudamem::upload_raw(cache_main as *mut _, &pattern(7, stride)).unwrap();
        crate::cudamem::upload_raw(cache_ring as *mut _, &pattern(9, ring_stride)).unwrap();
        let prompt: Vec<usize> = (0..300).collect();
        let mut progress = PackedPrefillProgress::default();
        engine.positions[0] = Some(511);
        assert!(engine.install_prefix(0, 7, &prompt[..128], &[0], 0, &mut progress).is_err(), "prompt not past the hit");
        engine.install_prefix(0, 7, &prompt, &[0], 0, &mut progress).unwrap();
        assert_eq!(progress.pending[&0].rows, 128);
        assert_eq!(progress.pending[&0].request, 7);
        assert_eq!(engine.positions[0], None);
        assert_eq!(read(slot_main, stride), pattern(7, stride));
        assert_eq!(read(slot_ring, ring_stride), pattern(9, ring_stride));
        assert!(engine.install_prefix(0, 8, &prompt, &[0], 0, &mut progress).is_err(), "slot has a partial prefill");
        assert!(engine.install_prefix(1, 7, &prompt, &[0], 0, &mut progress).is_err(), "request already resumed");

        // Capture after the slot's chunk ended at the point: the cache receives the slot's bytes.
        crate::cudamem::upload_raw(slot_main as *mut _, &pattern(21, stride)).unwrap();
        crate::cudamem::upload_raw(slot_ring as *mut _, &pattern(23, ring_stride)).unwrap();
        assert!(engine.capture_prefix(0, 256, &[0, 1], 0, &progress).is_err(), "chunk ended at 128, not 256");
        engine.capture_prefix(0, 128, &[0], 0, &progress).unwrap();
        assert_eq!(read(cache_main, stride), pattern(21, stride));
        assert_eq!(read(cache_ring, ring_stride), pattern(23, ring_stride));
    }

    /// Prefix cache with fragmented cache pages: slot 1's two pages captured into cache pages
    /// [3, 1] (not consecutive, descending) and installed back into slot 2. Every source
    /// layer's main KV and index-K pages and every ring land where the ordered copies put them,
    /// through one batch call per install or capture (`cudaMemcpyBatchAsync` on the device).
    #[test]
    fn prefix_cache_fragmented_pages_round_trip_in_one_batch() {
        let _device = crate::cudamem::fake::enter_device();
        // Real host memory behind every allocation: the fake's default handles are 4 KiB apart
        // whatever the size, so the pools' address ranges would overlap and the copies would
        // not look independent (on the device, allocations never overlap).
        crate::cudamem::fake::host_backed_device_memory(true);
        let config = include_str!("../../ds41f-model/tests/fixtures/config.json");
        let geo = Geo::from_json(config).unwrap();
        let topo = Topology::from_json(config).unwrap();
        reserve_prefix_cache(4, 2);
        let built = NativeDecodeBatch::new(&geo, &topo, 8, 640);
        reserve_prefix_cache(0, 0);
        let mut engine = built.unwrap();
        let _stream = ds41f_shim::stream::install(1 as *mut core::ffi::c_void).unwrap();
        let pattern = |seed: usize, len: usize| (0..len).map(|i| (seed * 31 + i * 7) as u8).collect::<Vec<u8>>();
        let read = |address: usize, len: usize| {
            let mut bytes = vec![0; len];
            crate::cudamem::download_raw(&mut bytes, address as *const _).unwrap();
            bytes
        };
        let per_slot = engine.pages_per_slot;
        // Fill the slot pools up to the end of slot 2 and the cache pools, one pattern per buffer.
        let store = engine.prefix_cache.as_ref().unwrap();
        // (layer, slot main, slot index, cache main, cache index, main stride, index stride)
        let mut buffers = Vec::new();
        for (k, (&layer, source)) in engine.sources.iter().enumerate() {
            let stride = source.main.block_stride;
            let index_stride = source.index_stride();
            assert_eq!(store.index[&layer].1, index_stride, "the cache pages have the slot pages' stride");
            let (slot_main, slot_index) = (source.main.bytes.address(), source.index.address());
            let (cache_main, cache_index) = (store.main[&layer].0.address(), store.index[&layer].0.address());
            crate::cudamem::upload_raw(slot_main as *mut _, &pattern(4 * k, 3 * per_slot * stride)).unwrap();
            crate::cudamem::upload_raw(slot_index as *mut _, &pattern(4 * k + 1, 3 * per_slot * index_stride)).unwrap();
            crate::cudamem::upload_raw(cache_main as *mut _, &pattern(4 * k + 2, 4 * stride)).unwrap();
            crate::cudamem::upload_raw(cache_index as *mut _, &pattern(4 * k + 3, 4 * index_stride)).unwrap();
            buffers.push((layer, slot_main, slot_index, cache_main, cache_index, stride, index_stride));
        }
        let ring_stride = engine.swa_geo.block_stride;
        let state = crate::decode40::resident_graph::swa_seed_state_slot(&engine.swa_geo, 1).unwrap();
        let state2 = crate::decode40::resident_graph::swa_seed_state_slot(&engine.swa_geo, 2).unwrap();
        let rings: Vec<(usize, usize)> = (0..YOCO_BOUNDARY_LAYER)
            .map(|layer| (engine.swa[layer].bytes.address(), store.rings[layer].address())).collect();
        for (layer, &(slot_ring, cache_ring)) in rings.iter().enumerate() {
            crate::cudamem::upload_raw(slot_ring as *mut _, &pattern(1000 + layer, (state.max(state2) + 1) * ring_stride)).unwrap();
            crate::cudamem::upload_raw(cache_ring as *mut _, &pattern(2000 + layer, 2 * ring_stride)).unwrap();
        }
        let page_of = |base: usize, stride: usize, page: usize, total: usize| read(base, total)[page * stride..(page + 1) * stride].to_vec();

        // Capture: slot 1's prefill chunk ended at 256 rows.
        let mut progress = PackedPrefillProgress::default();
        progress.pending.insert(1, PartialPrefill { request: 3, rows: 256, prompt_rows: 300, prefix_hash: PrefixHash::EMPTY, checked: 0 });
        engine.capture_prefix(1, 256, &[3, 1], 0, &progress).unwrap();
        let copies = 4 * buffers.len() + YOCO_BOUNDARY_LAYER; // two runs per pool, one copy per ring
        assert_eq!(crate::cudamem::fake::batch_counts(), (1, copies), "one batch call");
        for (k, &(layer, slot_main, slot_index, cache_main, cache_index, stride, index_stride)) in buffers.iter().enumerate() {
            for (slot_page, cache_page) in [(0, 3), (1, 1)] {
                assert_eq!(page_of(cache_main, stride, cache_page, 4 * stride),
                           page_of(slot_main, stride, per_slot + slot_page, 3 * per_slot * stride), "layer {layer} main");
                assert_eq!(page_of(cache_index, index_stride, cache_page, 4 * index_stride),
                           page_of(slot_index, index_stride, per_slot + slot_page, 3 * per_slot * index_stride),
                           "layer {layer} index-K");
            }
            // Cache pages 0 and 2 keep their bytes.
            for page in [0, 2] {
                assert_eq!(page_of(cache_main, stride, page, 4 * stride), pattern(4 * k + 2, 4 * stride)[page * stride..(page + 1) * stride],
                           "layer {layer} main cache page {page} untouched");
                assert_eq!(page_of(cache_index, index_stride, page, 4 * index_stride),
                           pattern(4 * k + 3, 4 * index_stride)[page * index_stride..(page + 1) * index_stride],
                           "layer {layer} index-K cache page {page} untouched");
            }
        }
        for (layer, &(slot_ring, cache_ring)) in rings.iter().enumerate() {
            assert_eq!(page_of(cache_ring, ring_stride, 0, 2 * ring_stride),
                       page_of(slot_ring, ring_stride, state, (state + 1) * ring_stride), "ring {layer}");
            assert_eq!(page_of(cache_ring, ring_stride, 1, 2 * ring_stride), pattern(2000 + layer, 2 * ring_stride)[ring_stride..],
                       "snapshot slot 1 untouched (ring {layer})");
        }

        // Install the two cache pages into slot 2: its pages 0 and 1 get slot 1's.
        let prompt: Vec<usize> = (0..300).collect();
        engine.install_prefix(2, 9, &prompt, &[3, 1], 0, &mut progress).unwrap();
        assert_eq!(crate::cudamem::fake::batch_counts(), (2, 2 * copies));
        for &(layer, slot_main, slot_index, _, _, stride, index_stride) in &buffers {
            for page in 0..2 {
                assert_eq!(page_of(slot_main, stride, 2 * per_slot + page, 3 * per_slot * stride),
                           page_of(slot_main, stride, per_slot + page, 3 * per_slot * stride), "layer {layer} main page {page}");
                assert_eq!(page_of(slot_index, index_stride, 2 * per_slot + page, 3 * per_slot * index_stride),
                           page_of(slot_index, index_stride, per_slot + page, 3 * per_slot * index_stride),
                           "layer {layer} index-K page {page}");
            }
        }
        for (layer, &(slot_ring, _)) in rings.iter().enumerate() {
            let total = (state.max(state2) + 1) * ring_stride;
            assert_eq!(page_of(slot_ring, ring_stride, state2, total), page_of(slot_ring, ring_stride, state, total), "ring {layer}");
        }
    }
}
