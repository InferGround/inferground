//! Persistent Pro attention over the selected P2 primitives and explicit caches.
use super::*;
use crate::{ProHcGates, ProIndexKeys, ProRotaryCache, ProRotaryRows};
use crate::real::pro_prep::ProStepRotaryRows;
use std::ops::Range;
use std::rc::Rc;

#[path = "pro_attention_output_b32.rs"]
mod output_b32;
pub(in crate::real) use output_b32::{ProB32AttentionOutput, ProB32AttentionOutputInputs};

/// SGLang TopK v2 returns the ascending causal prefix directly when it fits.
/// Keep the fallback for prefixes whose final query still needs score ranking.
/// Whether [`c4_causal_prefix`] covers these rows (it returns `Some` exactly then).
fn c4_causal_prefix_fits(start: usize, rows: usize, width: usize) -> bool {
    start.checked_add(rows).is_some_and(|end| {
        rows != 0 && matches!(width, 128 | 256 | 384 | 512 | 640 | 768 | 896 | 1024) && end / 4 <= width
    })
}

std::thread_local! {
    /// H5 check mode: (layer calls, differing elements, elements, max BF16 steps).
    static VARLEN_QUERY_CHECKS: std::cell::Cell<(u64, u64, u64, i32)> = const { std::cell::Cell::new((0, 0, 0, 0)) };
}

fn c4_causal_prefix(start: usize, rows: usize, width: usize) -> Option<Vec<i32>> {
    if !c4_causal_prefix_fits(start, rows, width) {
        return None;
    }
    let mut ids = vec![-1; rows.checked_mul(width)?];
    for (index, row) in ids.chunks_exact_mut(width).enumerate() {
        let visible = (start + index + 1) / 4;
        for (logical, value) in row[..visible].iter_mut().enumerate() {
            *value = logical as i32;
        }
    }
    Some(ids)
}

fn state_tables(
    start: usize,
    m: usize,
    ratio: usize,
    selection: Option<(&[i32], usize)>,
) -> Result<PrefixTables> {
    if !matches!(m, 1 | 8 | 64 | 128)
        || !matches!(ratio, 0 | 4 | 128)
        || start.checked_add(m).is_none_or(|n| n > crate::pro_geometry::position_cap(16384))
    {
        return Err("Pro state table extent invalid".into());
    }
    if (ratio == 4) != selection.is_some() {
        return Err("Pro state table index role mismatch".into());
    }
    if let Some((ids, stride)) = selection {
        if stride < 128 || stride > 1024 || ids.len() != m * stride {
            return Err("Pro state selection extent invalid".into());
        }
    }
    let total = if ratio == 0 { 0 } else { (start + m) / ratio };
    let limit = if ratio == 4 { 1024 } else { usize::MAX };
    let width = if total == 0 {
        128
    } else if total.min(limit) <= 128 {
        256
    } else {
        1152
    };
    let mut pages = vec![-1; m * width];
    let mut lengths = Vec::with_capacity(m);
    for row in 0..m {
        let pos = start + row;
        let begin = (pos + 1).saturating_sub(128);
        for (j, id) in (begin..=pos).enumerate() {
            pages[row * width + j] = id as i32;
        }
        let live = if ratio == 0 { 0 } else { (pos + 1) / ratio };
        let selected = if let Some((ids, stride)) = selection {
            let values = &ids[row * stride..(row + 1) * stride];
            if values.iter().any(|&v| v < -1) {
                return Err("Pro state selection padding invalid".into());
            }
            values
                .iter()
                .copied()
                .filter(|&v| v >= 0)
                .collect::<Vec<_>>()
        } else {
            (0..live as i32).collect()
        };
        let unique: std::collections::BTreeSet<_> = selected.iter().copied().collect();
        if selected.len() != live.min(limit)
            || unique.len() != selected.len()
            || selected.iter().any(|&id| id as usize >= live)
        {
            return Err("Pro state selection is noncausal, duplicate or incomplete".into());
        }
        for (j, id) in selected.into_iter().enumerate() {
            pages[row * width + 128 + j] = id;
        }
        lengths.push((128 + live.min(limit)) as i32);
    }
    Ok(PrefixTables {
        width,
        pages,
        seq: (start + 1..=start + m).map(|n| n as i32).collect(),
        cumq: (0..=m as i32).collect(),
        lengths,
    })
}
fn append(target: &mut ProBf16Activation, offset: usize, value: &ProBf16Activation) -> Result<()> {
    target.owner.check()?;
    value.owner.check()?;
    if target.cols != value.cols
        || target.owner.device != value.owner.device
        || offset
            .checked_add(value.rows)
            .and_then(|n| n.checked_mul(value.cols * 2))
            .is_none_or(|n| n > target.data.bytes())
    {
        return Err("Pro KV append exceeds resident owner".into());
    }
    let call = ig_kernels::copy_d2d_async(
        &mut target.data,
        offset * value.cols * 2,
        value.buffer(),
        0,
        value.rows * value.cols * 2,
    );
    let done = ig_kernels::sync_per_thread();
    call?;
    done?;
    Ok(())
}
/// Reproduce the resident eager index-key consumer from original F32 pooled
/// values. The packed FP8 page has already discarded information this FP4 QAT
/// path needs.
/// Rotary rows of the C4 index windows `first..first + count` (positions 4w).
fn pooled_index_rotary_rows(
    base: &ProPrefixAttention, rotary: &ProRotaryCache, first: usize, count: usize,
) -> Result<ProRotaryRows> {
    let positions = (first..first + count).map(|window| (window * 4) as u32).collect::<Vec<_>>();
    let coefficients = rotary.packed_attention_rows(4, &positions)?;
    base.prep.packed_attention_rotary_rows(&positions, &coefficients)
}

/// `rows` may carry the precomputed rotary rows of these windows.
fn append_pooled_index_shadow(
    base: &ProPrefixAttention, rotary: &ProRotaryCache, norm: &ProRmsNorm,
    keys: &mut ProIndexKeys, first: usize, pooled: &crate::ProF32Activation,
    rows: Option<&ProRotaryRows>,
) -> Result<()> {
    let scorer = base.index.as_ref().ok_or("Full C4 index operator is absent")?;
    let bf16 = pooled.round_bf16()?;
    let norm = norm.apply_packed_attention(&bf16)?;
    let computed;
    let rows = match rows {
        Some(rows) => rows,
        None => {
            computed = pooled_index_rotary_rows(base, rotary, first, pooled.rows)?;
            &computed
        }
    };
    let rotated = base.prep.rope_packed_attention(&norm, rows, ProRopeRole::IndexKv)?;
    let hadamard = base.prep.hadamard_packed_c4_keys(&rotated)?;
    let value = base.prep.qat_packed_c4_keys(&hadamard)?.into_activation();
    scorer.append_packed_keys(keys, first, &value)
}

/// The rotary rows of `positions` from `ratio`'s table (`wide`: the packed
/// admission). In a prefill step (`step` given) they are the step's rows,
/// gathered and uploaded once for all its layers (H1); without one (decode,
/// the legacy path) a fresh gather and upload, as before.
fn rotary_rows(
    base: &ProPrefixAttention, rotary: &Arc<ProRotaryCache>, step: Option<&mut ProStepRotaryRows>,
    ratio: usize, positions: &[u32], wide: bool,
) -> Result<ProRotaryRows> {
    match step {
        Some(step) => base.prep.step_rotary_rows(step, rotary, ratio, positions, wide),
        None if wide => base.prep.packed_attention_rotary_rows(positions, &rotary.packed_attention_rows(ratio, positions)?),
        None => base.prep.rotary_rows(positions, &rotary.rows(ratio, positions)?),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AttentionCachePath {
    Legacy,
    Packed,
}

struct AttentionCursor {
    next: usize,
    path: Option<AttentionCachePath>,
    healthy: bool,
}

impl Default for AttentionCursor {
    fn default() -> Self {
        Self {
            next: 0,
            path: None,
            healthy: true,
        }
    }
}

impl AttentionCursor {
    fn begin(&mut self, start: usize, path: AttentionCachePath) -> Result<()> {
        if !self.healthy || self.next != start || self.path.is_some_and(|active| active != path) {
            return Err("Pro attention slot position/cache path invalid or state poisoned".into());
        }
        self.path = Some(path);
        self.healthy = false;
        Ok(())
    }

    fn commit(&mut self, start: usize, end: usize, path: AttentionCachePath) -> Result<()> {
        if self.healthy || self.next != start || end <= start || self.path != Some(path) {
            return Err("Pro attention slot has no matching prepared span".into());
        }
        self.next = end;
        self.healthy = true;
        Ok(())
    }
}

struct LegacyAttentionCaches {
    swa: ProBf16Activation,
    dense: ProBf16Activation,
}

pub struct ProAttentionRuntime {
    base: Rc<ProPrefixAttention>,
    compressor: Option<ProCompressor>,
    index_compressor: Option<ProCompressor>,
    legacy: Option<LegacyAttentionCaches>,
    index_keys: Option<ProIndexKeys>,
    /// R2 E-5 (`IG_PRO_C4_NO_SHADOW=1`): the BF16 index shadow missed writes
    /// since the last reset; no reader may use it until the slot resets.
    index_shadow_stale: bool,
    rotary: Arc<ProRotaryCache>,
    max_context: usize,
    cursor: AttentionCursor,
    direct_c4_prefix: bool,
}

/// R2 E-5 (`IG_PRO_C4_NO_SHADOW=1`): eager decode scores C4 through the paged
/// FP8 cache (SGLang's only index cache), so the BF16 index shadow is no
/// longer written in prefill, decode or graph handoff on layers with score
/// assets. A shadow read after a skipped write fails loudly.
pub(in crate::real) fn c4_no_shadow() -> bool {
    static NO_SHADOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NO_SHADOW.get_or_init(|| std::env::var("IG_PRO_C4_NO_SHADOW").as_deref() == Ok("1"))
}

struct PreparedAttention<'slot, 'input> {
    slot: &'slot mut ProAttentionRuntime,
    path: AttentionCachePath,
    start: usize,
    end: usize,
    live_compressed: usize,
    query: ProBf16Activation,
    rows: ProRotaryRows,
    gates: ProHcGates<'input>,
    selection: Option<(Vec<i32>, usize)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum C4IndexPath {
    Existing,
    MaintainCache,
    DirectPrefix,
    PagedScore,
}

#[derive(Clone, Copy)]
pub(crate) struct C4IndexMode {
    pub(crate) path: C4IndexPath,
    pub(crate) fused_k: bool,
}

impl C4IndexMode {
    const LEGACY: Self = Self { path: C4IndexPath::Existing, fused_k: false };
}

/// Fixed B32 coefficient owners, refreshed once per common decode step.
pub(in crate::real) struct ProB32Rotary {
    batch: ProRotaryRows,
    scalar: [ProRotaryRows; 32],
    compressed: bool,
}

impl ProB32Rotary {
    pub(in crate::real) fn new(
        prep: &ProPreparationContext,
        cache: &ProRotaryCache,
        ratio: usize,
        positions: &[u32],
    ) -> Result<Self> {
        let bytes = b32_rotary_bytes(cache, ratio, positions)?;
        let batch = prep.rotary_rows(positions, &bytes)?;
        let scalar = positions
            .iter()
            .zip(bytes.chunks_exact(256))
            .map(|(&position, coeff)| prep.rotary_rows(&[position], coeff))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| "Pro B32 rotary scalar row count differs")?;
        Ok(Self { batch, scalar, compressed: ratio != 0 })
    }

    pub(in crate::real) fn refresh(
        &mut self,
        prep: &ProPreparationContext,
        cache: &ProRotaryCache,
        ratio: usize,
        positions: &[u32],
    ) -> Result<()> {
        if self.compressed != (ratio != 0) {
            return Err("Pro B32 rotary workspace table role differs".into());
        }
        let bytes = b32_rotary_bytes(cache, ratio, positions)?;
        prep.rewrite_rotary_rows(&mut self.batch, positions, &bytes)?;
        for ((row, &position), coeff) in self.scalar.iter_mut().zip(positions).zip(bytes.chunks_exact(256)) {
            prep.rewrite_rotary_rows(row, &[position], coeff)?;
        }
        Ok(())
    }
}

pub(in crate::real) fn b32_rotary_bytes(cache: &ProRotaryCache, ratio: usize, positions: &[u32]) -> Result<Vec<u8>> {
    if positions.len() != 32 {
        return Err("Pro B32 rotary staging needs exactly 32 packed positions".into());
    }
    cache.rows(ratio, positions)
}

/// Full prefill projections produced from one post-normalization owner.
struct FullPrefillProjection {
    qkv: ProBf16Activation,
    index_query: Option<ProBf16Activation>,
    index_weights: Option<ProBf16Activation>,
    main_compressor: Option<crate::ProF32Activation>,
    index_compressor: Option<crate::ProF32Activation>,
}

impl ProAttentionRuntime {
    pub(in crate::real) fn load_full_q_lora_weight(
        &self, kernel: &crate::real::pro_packed_attention::ProPackedQLora8192,
    ) -> Result<DeviceBuf> {
        kernel.load_weight(self.base.layer, &self.base.q_norm)
    }

    #[allow(clippy::too_many_arguments)]
    fn project_full_prefill(
        &self,
        ctx: &ProDeepGemmContext,
        runtime: &crate::ProPackedAttentionRank,
        q_lora_kernel: &crate::real::pro_packed_attention::ProPackedQLora8192,
        q_lora_weight: &DeviceBuf,
        q_kernel: &crate::real::pro_packed_attention::ProPackedFullQuery,
        compressor: &crate::ProCompressorJoined8192,
        hidden: &ProBf16Activation,
        pre_query: &mut DeviceBuf,
        query: &mut DeviceBuf,
        mega: bool,
        mut observe: impl FnMut(&'static str, &DeviceBuf, usize) -> Result<()>,
    ) -> Result<FullPrefillProjection> {
        self.base.owner.check()?;
        hidden.owner.check()?;
        crate::real::pro_ops::idle_probe()?;
        const ROWS: usize = 8192;
        if ctx.rank() != self.base.rank || hidden.owner.device != self.base.owner.device
            || (hidden.rows, hidden.cols) != (ROWS, 7168) || self.max_context != 9472
        {
            return Err("Full attention projection requires its own rank and post-norm M8192 input".into());
        }
        let qkv = self.base.packed_qkv.as_ref().ok_or("Full prefill requires fused WQKV weights")?
            .apply_full_prefill(ctx, hidden)?;
        let q_lora = q_lora_kernel.apply(self.base.rank, &qkv, q_lora_weight)?;
        observe("q_lora_norm", q_lora.buffer(), q_lora.cols * 2)?;
        // R3 FP4 stage A: MXFP4 WQ_B takes the MXFP4 activation; the FP8 copy is only for the
        // indexer projection (or a FP8 WQ_B).
        let q_b_fp4 = self.base.q_b.is_fp4();
        let quantized = (!q_b_fp4 || self.base.index_q.is_some())
            .then(|| q_lora.quantize_fp8(1, ROWS)).transpose()?;
        let query_cols = crate::real::pro_packed_attention::ProPackedFullQuery::ROW_COLUMNS;
        if self.base.q_b.n() != query_cols {
            return Err("Full attention query projection has an unexpected column count".into());
        }
        if q_b_fp4 {
            self.base.q_b.apply_bf16_into(ctx, &q_lora, pre_query)?;
        } else {
            self.base.q_b.apply_into(ctx, quantized.as_ref().ok_or("Full attention FP8 Q LoRA is absent")?, pre_query)?;
        }
        observe("wq_b", pre_query, query_cols * 2)?;
        // Both spans are rank-owned and survive the enclosing layer and wave drains,
        // including an error from this launch or a later projection.
        // R3 9.25: the fused attention applies the head norm and RoPE itself and reads the
        // permuted raw Q in place.
        if !mega {
            unsafe {
                q_kernel.enqueue_full_into(runtime, pre_query, query, self.base.ratio, self.base.q_norm.epsilon())?;
            }
        }
        let (index_query, index_weights) = if let Some((projection, index)) = self.base.index_q.as_ref()
            .zip(self.base.index.as_ref())
        {
            (Some(projection.apply(ctx, quantized.as_ref().ok_or("Full attention FP8 Q LoRA is absent")?)?),
             Some(index.full_prefill_raw_head_weights(compressor, hidden)?))
        } else {
            if self.base.ratio == 4 {
                return Err("Full C4 index projection is absent".into());
            }
            (None, None)
        };
        let (main_compressor, index_compressor) = if self.base.ratio == 0 {
            (None, None)
        } else {
            let (main, index) = self.project_joined_compressors_8192(compressor, hidden)?;
            (Some(main), index)
        };
        Ok(FullPrefillProjection { qkv, index_query, index_weights, main_compressor, index_compressor })
    }
}

struct AttentionPreProjection<'input> {
    hidden: ProBf16Activation,
    query_lora: Option<ProBf16Activation>,
    query: ProBf16Activation,
    swa_projection: ProBf16Activation,
    index_query: Option<ProBf16Activation>,
    index_weights: Option<ProBf16Activation>,
    gates: ProHcGates<'input>,
}

impl ProPrefixAttention {
    fn pre_projection<'input>(
        &self, ctx: &ProDeepGemmContext, input: &'input ProBf16Activation, rows: &ProRotaryRows,
        verify: bool, compute_index: bool, c4_path: C4IndexPath,
    ) -> Result<AttentionPreProjection<'input>> {
        let pre = self.hc.pre(input)?;
        let hidden = self.norm.apply_bf16(&pre.activation)?;
        let hidden_fp8 = hidden.quantize_fp8(1, input.rows)?;
        let qa = self.q_a.apply(ctx, &hidden_fp8)?;
        let qr = self.q_norm.apply_bf16(&qa)?;
        let qr_fp8 = qr.quantize_fp8(1, input.rows)?;
        let qb = self.q_b.apply(ctx, &qr_fp8)?;
        let qn = self.query_norm.apply(&qb)?;
        let query = self.prep.rope(&qn, rows, ProRopeRole::Query)?;
        let swa_projection = self.wkv.apply(ctx, &hidden_fp8)?;
        let index_query = self.index_q.as_ref().filter(|_| compute_index).map(|matrix| -> Result<_> {
            let iq = matrix.apply(ctx, &qr_fp8)?;
            if c4_path == C4IndexPath::PagedScore {
                return Ok(iq);
            }
            let iq = self.prep.rope(&iq, rows, ProRopeRole::IndexQuery)?;
            let iq = self.prep.hadamard(&iq, ProIndexPrepRole::Query)?;
            Ok(self.prep.qat_index(&iq, ProIndexPrepRole::Query)?.into_activation())
        }).transpose()?;
        let index_weights = self.index.as_ref()
            .filter(|_| c4_path == C4IndexPath::PagedScore)
            .map(|index| index.raw_head_weights(&hidden)).transpose()?;
        Ok(AttentionPreProjection {
            hidden, query_lora: verify.then_some(qr), query, swa_projection, index_query, index_weights,
            gates: pre.gates,
        })
    }
}

struct PackedAttentionValues {
    swa_projection: ProBf16Activation,
    compressed: Option<(usize, ProBf16Activation)>,
    c4_index_write: Option<(usize, ProBf16Activation)>,
    c4_index_write_f32: Option<crate::real::pro_compressor::ProF32CompressionBatch>,
    c4_index_input: Option<(ProBf16Activation, ProBf16Activation)>,
}

/// Prepared device values for one slot. Dropping this value without a
/// successful finish leaves the slot unavailable until reset.
pub struct ProPackedAttentionPrepared<'slot, 'input> {
    step: PreparedAttention<'slot, 'input>,
    values: PackedAttentionValues,
}

/// A rank's variable prefill spans prepared over their packed
/// aggregate (`ProAttentionRuntime::prepare_packed_spans`).
pub(crate) struct ProSpanPreparedAttention<'slot, 'input> {
    pub(crate) slots: Vec<ProPackedAttentionPrepared<'slot, 'input>>,
    pub(crate) packed: ProPackedSpanValues,
}

/// The packed aggregate's device values. Each span's prepared
/// query, SWA projection and paged-score index inputs are row views into these, so
/// this value lives until the spans finish (`finish`).
pub(crate) struct ProPackedSpanValues {
    layout: PackedSpanLayout,
    base: Rc<ProPrefixAttention>,
    rows: ProRotaryRows,
    query: ProBf16Activation,
    swa_projection: ProBf16Activation,
    _held: Vec<ProBf16Activation>,
    /// Varlen prefill: the batched compressed rows the spans' values view.
    _held_buffers: Vec<DeviceBuf>,
}

pub(crate) struct ProB32PreparedAttention<'slot, 'input> {
    pub(crate) slots: Vec<ProPackedAttentionPrepared<'slot, 'input>>,
    pub(crate) packed_query: ProBf16Activation,
    pub(crate) packed_swa_projection: ProBf16Activation,
    pub(crate) proof: Option<serde_json::Value>,
}

impl ProAttentionRuntime {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        source: Arc<ProCheckpoint>,
        context: &ProDeepGemmContext,
        rank: ProRank,
        layer: usize,
        device: i32,
        reserve: u64,
        max_context: usize,
        rotary: Arc<ProRotaryCache>,
    ) -> Result<Self> {
        Self::load_with_woa(source, context, rank, layer, device, reserve, max_context, rotary, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_with_woa(
        source: Arc<ProCheckpoint>,
        context: &ProDeepGemmContext,
        rank: ProRank,
        layer: usize,
        device: i32,
        reserve: u64,
        max_context: usize,
        rotary: Arc<ProRotaryCache>,
        woa_fp8: Option<&Rc<super::super::pro_woa_fp8::ProWoaFp8Runtime>>,
    ) -> Result<Self> {
        if max_context == 0
            || max_context > 16384
            || !max_context.is_multiple_of(128)
            || max_context > rotary.max_context
        {
            return Err("Pro runtime context needs aligned resident capacity up to 16384".into());
        }
        let base = Rc::new(ProPrefixAttention::load_with_woa(
            Arc::clone(&source),
            context,
            rank,
            layer,
            device,
            reserve,
            woa_fp8,
        )?);
        let ratio = base.ratio;
        let compressor = if ratio > 0 {
            Some(ProCompressor::load_production(
                Arc::clone(&source),
                rank,
                layer,
                ProCompressRole::Attention,
                max_context,
                device,
                reserve,
            )?)
        } else {
            None
        };
        let index_compressor = if ratio == 4 {
            Some(ProCompressor::load_production(
                source,
                rank,
                layer,
                ProCompressRole::Indexer,
                max_context,
                device,
                reserve,
            )?)
        } else {
            None
        };
        Self::with_empty_caches(base, compressor, index_compressor, rotary, max_context, true)
    }

    pub(in crate::real) fn register_r3_mega(&self) -> Result<()> {
        self.base.register_r3_mega()
    }

    pub(in crate::real) fn load_packed_fused_wqkv(&mut self, context: &ProDeepGemmContext) -> Result<()> {
        Rc::get_mut(&mut self.base)
            .ok_or("Pro packed fused WQKV must load before slots are allocated")?
            .load_packed_fused_wqkv(context)
    }

    /// Share immutable layer weights while giving the slot fresh device buffers.
    pub(crate) fn allocate_slot(&self) -> Result<Self> {
        self.allocate_slot_caches(true)
    }

    /// Packed slots use their rank/layer arena for attention KV and retain
    /// only live compressor windows and the indexer's request history.
    pub fn allocate_packed_slot(&self) -> Result<Self> {
        self.allocate_slot_caches(false)
    }

    fn allocate_slot_caches(&self, legacy: bool) -> Result<Self> {
        self.base.owner.check()?;
        let allocate_state = if legacy {
            ProCompressor::allocate_slot
        } else if crate::real::pro_compressor::paged_compressor_state() {
            // Paged compressor state: the decode graph's paged raw layout is the state.
            ProCompressor::allocate_paged_slot
        } else {
            ProCompressor::allocate_ring_slot
        };
        let compressor = self.compressor.as_ref().map(allocate_state).transpose()?;
        let index_compressor = self.index_compressor.as_ref().map(allocate_state).transpose()?;
        Self::with_empty_caches(
            Rc::clone(&self.base),
            compressor,
            index_compressor,
            Arc::clone(&self.rotary),
            self.max_context,
            legacy,
        )
    }

    fn with_empty_caches(
        base: Rc<ProPrefixAttention>,
        compressor: Option<ProCompressor>,
        index_compressor: Option<ProCompressor>,
        rotary: Arc<ProRotaryCache>,
        max_context: usize,
        legacy: bool,
    ) -> Result<Self> {
        // Both are sized for the short geometry (`static_context`): positions past it are
        // served by the paged caches only, and an append past these rows fails.
        let caches = if legacy {
            let (swa_rows, dense_rows) = crate::real::pro_static_sizing::legacy_cache_rows(max_context, base.ratio);
            Some(LegacyAttentionCaches {
                swa: pad_rows(None, swa_rows, 512, &base.owner)?,
                dense: pad_rows(None, dense_rows, 512, &base.owner)?,
            })
        } else {
            None
        };
        let index_keys = if let Some(index) = &base.index {
            Some(index.keys(pad_rows(
                None,
                crate::real::pro_static_sizing::index_key_rows(max_context),
                128,
                &base.owner,
            )?)?)
        } else {
            None
        };
        Ok(Self {
            base,
            compressor,
            index_compressor,
            legacy: caches,
            index_keys,
            index_shadow_stale: false,
            rotary,
            max_context,
            cursor: AttentionCursor::default(),
            direct_c4_prefix: std::env::var("IG_PRO_PACKED_C4_PREFIX").as_deref() == Ok("1"),
        })
    }
    pub(crate) fn slot_cache_witness(&self) -> Result<serde_json::Value> {
        self.base.owner.check()?;
        if !self.cursor.healthy {
            return Err("Pro slot cache state is poisoned".into());
        }
        if self.cursor.path == Some(AttentionCachePath::Packed) {
            return Err("Pro packed slot cache belongs to the external arena".into());
        }
        let caches = self.legacy.as_ref().ok_or("Pro slot has no legacy KV buffers")?;
        let extent = |buf: &ig_kernels::DeviceBuf| [buf.ptr() as usize, buf.bytes()];
        Ok(serde_json::json!({
            "position": self.cursor.next,
            "swa": extent(&caches.swa.data),
            "dense": extent(&caches.dense.data),
            "index": self.index_keys.as_ref().map(|keys| extent(keys.activation().buffer())),
        }))
    }

    /// Paged compressor state: make this fresh slot's compressors use the paged raw
    /// layout (their eager buffers are freed).
    pub(in crate::real) fn enter_paged_compressor_state(&mut self) -> Result<()> {
        self.base.owner.check()?;
        for compressor in [&mut self.compressor, &mut self.index_compressor].into_iter().flatten() {
            compressor.enter_paged_state()?;
        }
        Ok(())
    }

    /// Paged compressor state: bind this slot's next append (`mapped`'s span) to the
    /// layer's paged raw state. Layers without a compressor have nothing to
    /// arm.
    pub(in crate::real) fn arm_paged_compression(
        &mut self, layer: &mut crate::ProPackedAttentionLayer, mapped: &crate::pro_paged_kv::SpanPages<'_>,
        positions: std::ops::Range<usize>,
    ) -> Result<()> {
        use crate::pro_flashmla_v4::Compression;

        let compression = match self.base.ratio {
            0 => return Ok(()),
            4 => Compression::C4,
            128 => Compression::C128,
            _ => return Err("Pro paged compressor arming needs C4 or C128".into()),
        };
        for (role, compressor) in [
            (crate::ProCompressRole::Attention, &mut self.compressor),
            (crate::ProCompressRole::Indexer, &mut self.index_compressor),
        ] {
            if let Some(compressor) = compressor {
                let binding = layer.paged_compression_binding(
                    &self.base.source, self.base.layer, compression, role, mapped, positions.clone(),
                )?;
                compressor.arm_paged(binding)?;
            }
        }
        Ok(())
    }

    /// Keep the future graph's unbiased raw tail for a fresh packed slot.
    pub(in crate::real) fn enable_b32_raw_tracking(&mut self) -> Result<()> {
        self.base.owner.check()?;
        if self.cursor.next != 0 || !self.cursor.healthy || !matches!(self.base.ratio, 4 | 128) {
            return Err("Pro B32 raw tracking needs a fresh C4 or C128 attention slot".into());
        }
        for compressor in [&mut self.compressor, &mut self.index_compressor].into_iter().flatten() {
            compressor.enable_b32_raw_tracking()?;
        }
        Ok(())
    }

    /// Stage the graph representation from a drained eager slot. The prepared
    /// page view identifies both the live generation and the backing arena.
    /// The model retains both owners until the per-thread stream drains.
    pub(in crate::real) fn enqueue_b32_raw_reseed(
        &self, layer: &mut crate::ProPackedAttentionLayer, cursor: usize,
        mapped: &crate::pro_paged_kv::SpanPages<'_>,
    ) -> Result<()> {
        use crate::pro_flashmla_v4::Compression;
        use crate::pro_paged_kv::CachePool;

        self.base.owner.check()?;
        if !self.cursor.healthy || self.cursor.next != cursor
            || self.cursor.path != Some(AttentionCachePath::Packed)
        {
            return Err("Pro B32 raw reseed requires a drained packed slot".into());
        }
        let (compression, pool) = match self.base.ratio {
            4 => (Compression::C4, CachePool::C4),
            128 => (Compression::C128, CachePool::C128),
            _ => return Err("Pro B32 raw reseed needs C4 or C128".into()),
        };
        let rows = mapped.b32_compression_resume_rows(pool)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let main = self.compressor.as_ref().ok_or("Pro B32 raw reseed lacks the main compressor")?;
        main.enqueue_b32_raw_reseed(cursor,
            layer.b32_raw_state_mut(&self.base.source, self.base.layer, compression, crate::ProCompressRole::Attention)?,
            &rows)?;
        if compression == Compression::C4 {
            let index = self.index_compressor.as_ref().ok_or("Pro B32 raw reseed lacks the index compressor")?;
            index.enqueue_b32_raw_reseed(cursor,
                layer.b32_raw_state_mut(&self.base.source, self.base.layer, compression, crate::ProCompressRole::Indexer)?,
                &rows)?;
        }
        Ok(())
    }

    /// Rejoin eager packed execution at the coordinator's committed cursor.
    /// The caller must own the exact slot generation and have drained the
    /// graph streams before accessing either resident representation.
    #[allow(dead_code)] // The mixed handoff owner binds this after graph drain.
    pub(in crate::real) fn restore_b32_eager_compressors(
        &mut self, layer: &crate::ProPackedAttentionLayer, previous: usize, cursor: usize,
        rows: &[crate::pro_paged_kv::CompressionResumeRow],
    ) -> Result<()> {
        use crate::pro_flashmla_v4::Compression;

        self.base.owner.check()?;
        let compression = match self.base.ratio {
            4 => Compression::C4,
            128 => Compression::C128,
            _ => return Err("Pro B32 eager compressor handoff needs C4 or C128".into()),
        };
        if previous >= cursor || cursor > crate::pro_geometry::position_cap(self.max_context) || self.compressor.is_none()
            || (compression == Compression::C4) != self.index_compressor.is_some()
        {
            return Err("Pro B32 eager handoff cursor or compressor role differs".into());
        }
        self.cursor.begin(previous, AttentionCachePath::Packed)?;
        for (role, compressor) in [
            (crate::ProCompressRole::Attention, &mut self.compressor),
            (crate::ProCompressRole::Indexer, &mut self.index_compressor),
        ] {
            if let Some(compressor) = compressor {
                let raw = layer.b32_raw_state(&self.base.source, self.base.layer, compression, role)?;
                compressor.restore_b32_raw(previous, cursor, raw, rows)?;
            }
        }
        self.cursor.commit(previous, cursor, AttentionCachePath::Packed)
    }

    /// R2 E-4 F3: plan this slot's eager compressor restore for one batched
    /// segment copy across layers and slots; finish it with
    /// [`Self::finish_b32_eager_restore`] after the copy.
    pub(in crate::real) fn plan_b32_eager_restore(
        &mut self, layer: &crate::ProPackedAttentionLayer, previous: usize, cursor: usize,
        rows: &[crate::pro_paged_kv::CompressionResumeRow], segments: &mut Vec<ig_kernels::CopySeg>,
    ) -> Result<[Option<crate::real::pro_compressor::B32RawRestore>; 2]> {
        use crate::pro_flashmla_v4::Compression;

        self.base.owner.check()?;
        let compression = match self.base.ratio {
            4 => Compression::C4,
            128 => Compression::C128,
            _ => return Err("Pro B32 eager compressor handoff needs C4 or C128".into()),
        };
        if previous >= cursor || cursor > crate::pro_geometry::position_cap(self.max_context) || self.compressor.is_none()
            || (compression == Compression::C4) != self.index_compressor.is_some()
        {
            return Err("Pro B32 eager handoff cursor or compressor role differs".into());
        }
        self.cursor.begin(previous, AttentionCachePath::Packed)?;
        let mut plans = [None, None];
        for ((role, compressor), plan) in [
            (crate::ProCompressRole::Attention, &mut self.compressor),
            (crate::ProCompressRole::Indexer, &mut self.index_compressor),
        ].into_iter().zip(&mut plans) {
            if let Some(compressor) = compressor {
                let raw = layer.b32_raw_state(&self.base.source, self.base.layer, compression, role)?;
                *plan = Some(compressor.plan_b32_raw_restore(previous, cursor, raw, rows, segments)?);
            }
        }
        Ok(plans)
    }

    /// R2 E-4 F3: after the batched copy, enqueue each role's APE adds and
    /// commit the slot cursor (the caller drains once afterwards).
    pub(in crate::real) fn finish_b32_eager_restore(
        &mut self, plans: [Option<crate::real::pro_compressor::B32RawRestore>; 2], previous: usize, cursor: usize,
    ) -> Result<()> {
        self.base.owner.check()?;
        for (compressor, plan) in [&mut self.compressor, &mut self.index_compressor].into_iter().zip(plans) {
            match (compressor, plan) {
                (Some(compressor), Some(plan)) => compressor.apply_b32_raw_restore(plan)?,
                (None, None) => {}
                _ => return Err("Pro B32 eager handoff plan differs from the slot's compressors".into()),
            }
        }
        self.cursor.commit(previous, cursor, AttentionCachePath::Packed)
    }

    /// Call only for a completed C4 window with the drained original F32
    /// pooled row (or its byte-identical device journal copy).
    pub(in crate::real) fn append_b32_index_shadow(
        &mut self, logical: usize, pooled: &DeviceBuf, row: usize,
    ) -> Result<()> {
        self.append_b32_index_shadow_rows(logical, pooled, row, 1)
    }

    /// R2 E-5: a graph handoff skipped this slot's shadow rebuild.
    pub(in crate::real) fn mark_index_shadow_stale(&mut self) {
        self.index_shadow_stale = true;
    }

    pub(in crate::real) fn append_b32_index_shadow_rows(
        &mut self, logical: usize, pooled: &DeviceBuf, row: usize, count: usize,
    ) -> Result<()> {
        const BYTES: usize = 128 * size_of::<f32>();
        self.base.owner.check()?;
        if self.base.ratio != 4 || !self.cursor.healthy
            || self.cursor.path != Some(AttentionCachePath::Packed)
            || !(1..=256).contains(&count)
            || logical.checked_add(count).is_none_or(|end| end > self.cursor.next / 4)
            || row.checked_add(count).is_none_or(|end| end > pooled.bytes() / BYTES)
            || !pooled.bytes().is_multiple_of(BYTES)
            || pooled.is_pinned() || pooled.device() != self.base.owner.device
        {
            return Err("Pro B32 index shadow requires a resident completed F32 C4 row".into());
        }
        let index = self.index_compressor.as_ref().ok_or("Pro B32 index compressor is absent")?;
        let keys = self.index_keys.as_mut().ok_or("Pro B32 index shadow is absent")?;
        let tile = crate::ProF32Activation {
            data: DeviceBuf::from_dev_ptr(pooled.ptr_at(row * BYTES).cast_mut(), count * BYTES),
            rows: count,
            cols: 128,
            owner: self.base.owner.child(),
        };
        self.cursor.healthy = false;
        append_pooled_index_shadow(&self.base, &self.rotary, &index.full_c4_norm(), keys, logical, &tile, None)?;
        self.cursor.healthy = true;
        Ok(())
    }

    pub fn next_position(&self) -> usize {
        self.cursor.next
    }

    /// Prefix cache: arm this C4 slot's compressors (attention
    /// and indexer) to write the page-scoped rows of `boundaries`
    /// (`(b, swa_page(b - 1) * 16)`) into this layer's B32 raw rings during
    /// the next eager append. Other ratios have nothing to snapshot.
    pub(in crate::real) fn arm_page_tail_snapshots(
        &mut self, layer: &mut crate::ProPackedAttentionLayer, boundaries: &[(usize, usize)],
    ) -> Result<()> {
        use crate::pro_flashmla_v4::Compression;

        if self.base.ratio != 4 || boundaries.is_empty() {
            return Ok(());
        }
        for (role, compressor) in [
            (crate::ProCompressRole::Attention, &mut self.compressor),
            (crate::ProCompressRole::Indexer, &mut self.index_compressor),
        ] {
            let compressor = compressor.as_mut().ok_or("Pro C4 page-tail snapshot lacks a compressor")?;
            let raw = layer.b32_raw_state_mut(&self.base.source, self.base.layer, Compression::C4, role)?;
            compressor.set_page_tail_snapshot(raw, boundaries.to_vec())?;
        }
        Ok(())
    }

    /// Prefix cache: start this freshly reset slot at the
    /// 256-aligned prefix `cursor` its request adopted from the tree. A layer
    /// without a compressor only moves its cursor; a C4 / C128 layer restores
    /// its eager compressor state from the page-scoped raw ring (`c4_rows`:
    /// positions `cursor - 4 .. cursor` of the hit's last SWA page; C128
    /// reads none at an aligned cursor) through the B32 raw restore.
    pub(in crate::real) fn adopt_cached_prefix(
        &mut self, layer: &crate::ProPackedAttentionLayer, cursor: usize,
        c4_rows: &[crate::pro_paged_kv::CompressionResumeRow],
    ) -> Result<()> {
        if self.compressor.is_none() && self.index_compressor.is_none() {
            return self.adopt_prefix_cursor(cursor);
        }
        let rows: &[crate::pro_paged_kv::CompressionResumeRow] = match self.base.ratio {
            4 => c4_rows,
            128 => &[],
            _ => return Err("Pro cached prefix adoption needs C4 or C128 compressors".into()),
        };
        let mut segments = Vec::new();
        let plans = self.plan_b32_eager_restore(layer, 0, cursor, rows, &mut segments)?;
        ig_kernels::copy_segments_now(&segments)?;
        self.finish_b32_eager_restore(plans, 0, cursor)
    }

    /// Prefix cache: start a fresh slot of a layer without a
    /// compressor at the 256-aligned prefix `cursor` its request adopted from
    /// the prefix-cache tree. Such a layer reads only the paged SWA KV, whose
    /// window before `cursor` came with the hit. Compressed layers move their
    /// cursor through the B32 raw restore instead.
    pub(in crate::real) fn adopt_prefix_cursor(&mut self, cursor: usize) -> Result<()> {
        self.base.owner.check()?;
        if self.compressor.is_some() || self.index_compressor.is_some()
            || cursor == 0 || cursor > crate::pro_geometry::position_cap(self.max_context)
        {
            return Err("Pro prefix cursor adoption needs a fresh layer without a compressor".into());
        }
        self.cursor.begin(0, AttentionCachePath::Packed)?;
        self.cursor.commit(0, cursor, AttentionCachePath::Packed)
    }

    /// R2 D (MTP): drop a rejected draft row. SWA, compressed KV, indexer keys
    /// and compressor rows are all positional, so moving the cursors back one
    /// row makes the next verify rewrite them in place.
    pub(in crate::real) fn rewind_to(&mut self, end: usize) -> Result<()> {
        self.base.owner.check()?;
        if !self.cursor.healthy || self.cursor.path != Some(AttentionCachePath::Packed)
            || end > self.cursor.next || end + 1 < self.cursor.next
        {
            return Err("Pro attention rewind needs a healthy packed one-row step back".into());
        }
        for compressor in [&mut self.compressor, &mut self.index_compressor].into_iter().flatten() {
            compressor.rewind_to(end)?;
        }
        self.cursor.next = end;
        Ok(())
    }

    /// R2 D (MTP): place a compressor-free (NextN SWA) cursor at `position`
    /// when it missed steps; its window rows there are rewritten as it runs.
    pub(in crate::real) fn reposition_swa(&mut self, position: usize) -> Result<()> {
        self.base.owner.check()?;
        if !self.cursor.healthy || self.cursor.path == Some(AttentionCachePath::Legacy)
            || self.compressor.is_some() || self.index_compressor.is_some()
            || position > crate::pro_geometry::position_cap(self.max_context)
        {
            return Err("Pro SWA reposition needs a healthy compressor-free packed slot".into());
        }
        self.cursor.next = position;
        self.cursor.path = Some(AttentionCachePath::Packed);
        Ok(())
    }
    pub fn compressed_rows(&self) -> usize {
        if self.base.ratio == 0 {
            0
        } else {
            self.cursor.next / self.base.ratio
        }
    }
    pub fn reset(&mut self) -> Result<()> {
        self.base.owner.check()?;
        self.cursor.healthy = false;
        if let Some(caches) = &mut self.legacy {
            for cache in [&mut caches.swa, &mut caches.dense] {
                let n = cache.data.bytes();
                ig_kernels::zero_async(&mut cache.data, n)?;
                cache.rows = 0;
            }
        }
        // R2 E-18: inside the slot reset's relaxed scope the reset ops stay in stream order.
        ig_kernels::sync_unless_relaxed()?;
        if let Some(c) = &mut self.compressor {
            c.reset()?;
        }
        if let Some(c) = &mut self.index_compressor {
            c.reset()?;
        }
        if let (Some(index), Some(keys)) = (&self.base.index, &mut self.index_keys) {
            index.clear_keys(keys)?;
        }
        self.index_shadow_stale = false;
        self.cursor = AttentionCursor::default();
        Ok(())
    }
    /// Same-M reference for the start-zero graph; never used on the hot path.
    pub fn prefix_reference(
        &self,
        ctx: &ProDeepGemmContext,
        input: &ProBf16Activation,
    ) -> Result<ProPrefixAttentionOutput> {
        let positions = (0..input.rows as u32).collect::<Vec<_>>();
        self.base
            .run(ctx, input, &self.rotary.rows(self.base.ratio, &positions)?)
    }
    pub fn run(
        &mut self,
        ctx: &ProDeepGemmContext,
        input: &ProBf16Activation,
        start: usize,
    ) -> Result<ProBf16Activation> {
        let (prepared, _) = self.prepare(ctx, input, start, AttentionCachePath::Legacy, C4IndexMode::LEGACY)?;
        let attended = prepared.apply_legacy()?;
        prepared.finish(ctx, attended.activation())
    }

    pub fn prepare_packed<'slot, 'input>(
        &'slot mut self,
        ctx: &ProDeepGemmContext,
        input: &'input ProBf16Activation,
        start: usize,
    ) -> Result<ProPackedAttentionPrepared<'slot, 'input>> {
        self.prepare_packed_with_c4(ctx, input, start, C4IndexMode::LEGACY)
    }

    pub(crate) fn prepare_packed_with_c4<'slot, 'input>(
        &'slot mut self,
        ctx: &ProDeepGemmContext,
        input: &'input ProBf16Activation,
        start: usize,
        c4_mode: C4IndexMode,
    ) -> Result<ProPackedAttentionPrepared<'slot, 'input>> {
        self.prepare_packed_rows(ctx, input, start, input.rows, c4_mode, None)
    }

    /// Prepare a chunk whose first `real` rows are the prompt and
    /// the rest padding. Projections and RoPE run over every row (the GEMMs
    /// keep their bucket shapes); the cursor, the compressors and the cache
    /// writes take the real rows only.
    pub(crate) fn prepare_packed_rows<'slot, 'input>(
        &'slot mut self,
        ctx: &ProDeepGemmContext,
        input: &'input ProBf16Activation,
        start: usize,
        real: usize,
        c4_mode: C4IndexMode,
        step_rotary: Option<&mut ProStepRotaryRows>,
    ) -> Result<ProPackedAttentionPrepared<'slot, 'input>> {
        let (step, values) = self.prepare_rows(ctx, input, start, real, AttentionCachePath::Packed, c4_mode, step_rotary)?;
        Ok(ProPackedAttentionPrepared {
            step,
            values: values.ok_or("Pro packed attention preparation missing its device values")?,
        })
    }

    /// Materialize the official joined weight banks on the layer's primary
    /// slot before it shares compressor weights with refill slots.
    pub fn provision_joined_compressors_8192(
        &mut self,
        runtime: &crate::ProCompressorJoined8192,
    ) -> Result<()> {
        self.base.owner.check()?;
        for compressor in [&mut self.compressor, &mut self.index_compressor].into_iter().flatten() {
            compressor.provision_joined_8192(runtime)?;
        }
        Ok(())
    }

    /// Produce the full main projection and, in C4 layers, the independent
    /// full index projection from the same resident post-norm BF16 activation.
    pub fn project_joined_compressors_8192(
        &self,
        runtime: &crate::ProCompressorJoined8192,
        hidden: &ProBf16Activation,
    ) -> Result<(crate::ProF32Activation, Option<crate::ProF32Activation>)> {
        self.base.owner.check()?;
        let compressor = self.compressor.as_ref().ok_or("Layer has no attention compressor")?;
        let main = compressor.project_joined_8192(runtime, hidden)?;
        let index = self.index_compressor.as_ref()
            .map(|compressor| compressor.project_joined_8192(runtime, hidden))
            .transpose()?;
        Ok((main, index))
    }

    pub(in crate::real) fn b32_prefix(&self, compression: usize) -> Result<&super::ProPrefixAttention> {
        self.base.owner.check()?;
        if self.base.ratio != compression || self.max_context != 9472 {
            return Err("Pro B32 graph attention state differs from its packed role".into());
        }
        Ok(&self.base)
    }

    pub(in crate::real) fn b32_sink(&self) -> &DeviceBuf {
        self.base.attention.native_sink().buffer()
    }

    pub(in crate::real) fn b32_compressor(&self, role: crate::ProCompressRole) -> Result<&ProCompressor> {
        let compressor = match role {
            crate::ProCompressRole::Attention => &self.compressor,
            crate::ProCompressRole::Indexer => &self.index_compressor,
        };
        compressor.as_ref().ok_or("Pro B32 graph lacks its official compressor".into())
    }

    /// # Safety
    /// Keep the warmed bindings and output alive through graph destruction.
    pub(in crate::real) unsafe fn enqueue_b32_index_weights(
        &self, projection: &crate::real::ProB32CompressorProjection,
        hidden: &ProBf16Activation, output: &mut DeviceBuf, stream: &ig_kernels::SideStream,
    ) -> Result<()> {
        let scorer = self.base.index.as_ref().ok_or("Pro B32 graph lacks its C4 index weights")?;
        unsafe { scorer.enqueue_b32_raw_head_weights(projection, hidden, output, stream) }
    }

    /// Produce the official B32 compressor inputs on the bound graph stream.
    /// SWA has no compressor projection; C4 needs both compressor outputs
    /// and raw BF16 index weights, while C128 only needs the main output.
    ///
    /// # Safety
    /// Warm every launched shape and keep these weights, fixed buffers, the
    /// runtime and stream through completion and graph destruction. Abort
    /// capture or drain the stream on any failure before releasing them.
    #[allow(dead_code)]
    pub(in crate::real) unsafe fn enqueue_b32_compressor_projections(
        &self,
        runtime: &crate::real::ProB32CompressorProjection,
        hidden: &ProBf16Activation,
        outputs: crate::real::ProB32CompressorOutputs<'_>,
        stream: &ig_kernels::SideStream,
    ) -> Result<()> {
        self.base.owner.check()?;
        let main = self.compressor.as_ref().ok_or("B32 layer has no main compressor")?;
        match (
            self.base.ratio,
            self.index_compressor.as_ref(),
            self.base.index.as_ref(),
            outputs.index,
            outputs.index_weights,
        ) {
            (4, Some(index), Some(scorer), Some(index_output), Some(heads)) => unsafe {
                main.enqueue_joined_b32(runtime, hidden, outputs.main, stream)?;
                index.enqueue_joined_b32(runtime, hidden, index_output, stream)?;
                scorer.enqueue_b32_raw_head_weights(runtime, hidden, heads, stream)
            },
            (128, None, None, None, None) => unsafe {
                main.enqueue_joined_b32(runtime, hidden, outputs.main, stream)
            },
            _ => Err("B32 compressor projection roles or graph outputs differ".into()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::real) fn finish_full_prefill_output(
        &mut self,
        ctx: &ProDeepGemmContext,
        full: &mut crate::real::pro_packed_attention::ProFullPrefillAttention,
        runtime: &crate::ProPackedAttentionRank,
        layer: &mut crate::ProPackedAttentionLayer,
        pages: &crate::pro_paged_kv::PagedKv,
        step: crate::pro_schedule::StepId,
        hidden: &ProBf16Activation,
        output: &mut ProBf16Activation,
        mut observe: impl FnMut(&'static str, &DeviceBuf, usize) -> Result<()>,
    ) -> Result<()> {
        let weight = full.q_lora_weights.get(self.base.layer).ok_or("Full attention Q LoRA layer is absent")?;
        // R3 9.25: this layer's WQ_B / WoA are in the mega layout for this step.
        let mega = crate::real::pro_r3_mega::active(self.base.layer);
        let view = |buffer: &DeviceBuf| DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), buffer.bytes());
        full.workspace.set_mega(mega.as_ref().map(|registry| {
            let (cos_sin, cos_sin_rows) = registry.cos_sin(self.base.ratio);
            crate::real::pro_packed_attention::MegaLayerInputs {
                positions: view(registry.positions()),
                cos_sin: view(cos_sin),
                cos_sin_rows,
                rms_norm_eps: self.base.q_norm.epsilon() as f32,
            }
        }))?;
        let projections = self.project_full_prefill(
            ctx, runtime, &full.q_lora, weight, &full.query, &full.compressor, hidden,
            full.workspace.full_query_projection_scratch()?, &mut full.query_output, mega.is_some(), &mut observe,
        )?;
        observe("qkv_a", projections.qkv.buffer(), projections.qkv.cols * 2)?;
        let query_cols = crate::real::pro_packed_attention::ProPackedFullQuery::ROW_COLUMNS;
        observe("query", &full.query_output, query_cols * 2)?;
        if self.base.layer == 2 {
            let sink = self.base.attention.native_sink().buffer();
            observe("c4_sink", sink, sink.bytes())?;
        }
        let base = Rc::clone(&self.base);
        self.execute_full_prefill(
            layer, runtime, pages, step, &mut full.query, &mut full.c4_writer, &full.c4_selector,
            &mut full.c128_writer, &mut full.workspace, &mut full.query_output, &projections,
            |attended, scales, rope, scratch| {
                let mega = mega.as_deref().zip(scales);
                base.project_full_prefill_output(
                    ctx, runtime, rope, &full.woa, attended, mega, scratch, output, observe,
                )
            },
        )
    }

    /// Run one dispatched full prefill with the selected attention ratio.
    /// The caller retains projection owners and commits the model step after
    /// the full attention output chain succeeds.
    #[allow(clippy::too_many_arguments)]
    fn execute_full_prefill<T>(
        &mut self,
        layer: &mut crate::ProPackedAttentionLayer,
        runtime: &crate::ProPackedAttentionRank,
        pages: &crate::pro_paged_kv::PagedKv,
        step: crate::pro_schedule::StepId,
        q_kernel: &mut crate::real::pro_packed_attention::ProPackedFullQuery,
        c4_writer: &mut crate::ProC4FullCache,
        c4_selector: &crate::ProPackedC4FullPrefill,
        c128_writer: &mut crate::ProC128FullPrefill,
        workspace: &mut crate::ProPackedBf16Prefill,
        query: &mut DeviceBuf,
        projections: &FullPrefillProjection,
        finish: impl FnOnce(
            &mut DeviceBuf, Option<DeviceBuf>, &crate::real::pro_packed_attention::ProPackedFullQuery, &mut DeviceBuf,
        ) -> Result<T>,
    ) -> Result<T> {
        self.base.owner.check()?;
        if self.max_context != 9472 || workspace.query_cap() != 8192 {
            return Err("Full packed attention needs a 9472-context M8192 rank workspace".into());
        }
        let attended = match self.base.ratio {
            0 => {
                self.cursor.begin(0, AttentionCachePath::Packed)?;
                layer.execute_swa_full_prefill(
                    runtime, pages, step, q_kernel, workspace, query,
                    projections.qkv.buffer(), self.base.attention.native_sink().buffer(),
                )?
            }
            4 => {
                let base = Rc::clone(&self.base);
                let cached = crate::ProC4FullCacheInputs {
                    qkv_a_bf16: projections.qkv.buffer(),
                    main_joined_f32: projections.main_compressor.as_ref()
                        .ok_or("Full C4 main F32 projection is absent")?.buffer(),
                    index_joined_f32: projections.index_compressor.as_ref()
                        .ok_or("Full C4 index F32 projection is absent")?.buffer(),
                };
                let inputs = crate::ProPackedC4FullPrefillInputs {
                    query_bf16: query,
                    index_query_bf16: projections.index_query.as_ref()
                        .ok_or("Full C4 index BF16 query is absent")?.buffer(),
                    index_weights_bf16: projections.index_weights.as_ref()
                        .ok_or("Full C4 BF16 weights are absent")?.buffer(),
                    index_weight_stride: 64,
                    attention_sink_f32: base.attention.native_sink().buffer(),
                };
                self.attend_c4_full_prefill(
                    layer, runtime, pages, step, c4_writer, c4_selector, workspace, cached, inputs,
                )?
            }
            128 => {
                let inputs = crate::ProC128FullPrefillInputs {
                    query_bf16: query,
                    qkv_a_bf16: projections.qkv.buffer(),
                    joined_compressor_f32: projections.main_compressor.as_ref()
                        .ok_or("Full C128 joined F32 projection is absent")?.buffer(),
                };
                self.attend_c128_full_prefill(
                    layer, runtime, pages, step, c128_writer, workspace, inputs,
                )?
            }
            _ => return Err("Unsupported Pro full packed attention ratio".into()),
        };
        // FlashMLA has drained and the shared Q borrow is over. Its backing
        // storage can now serve the output projection for this same layer.
        // R3 9.25: the fused path's output is FP8 with packed per-32 scales; both stay
        // retained by the workspace until its next launch.
        let mut attended = DeviceBuf::from_dev_ptr(attended.ptr().cast_mut(), attended.bytes());
        let scales = workspace.mega_scales_view();
        let done = finish(&mut attended, scales, q_kernel, query);
        self.finish_full_prefill_step(done)
    }

    fn finish_full_prefill_step<T>(&mut self, done: Result<T>) -> Result<T> {
        if let Err(error) = crate::real::pro_ops::prefill_drain() {
            if self.base.ratio == 0 {
                eprintln!("Full SWA output stream could not drain: {error}");
                std::process::abort();
            }
            eprintln!("Full C{} output stream could not drain: {error}", self.base.ratio);
            std::process::exit(1);
        }
        let output = done?;
        self.cursor.commit(0, 8192, AttentionCachePath::Packed)?;
        Ok(output)
    }

    /// Execute the exact C128 packed prefill leaf before finishing its output
    /// with the caller's full-prompt projection and residual operators.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_c128_full_prefill<T>(
        &mut self,
        layer: &mut crate::ProPackedAttentionLayer,
        runtime: &crate::ProPackedAttentionRank,
        pages: &crate::pro_paged_kv::PagedKv,
        step: crate::pro_schedule::StepId,
        writer: &mut crate::ProC128FullPrefill,
        workspace: &mut crate::ProPackedBf16Prefill,
        inputs: crate::ProC128FullPrefillInputs<'_>,
        finish: impl FnOnce(&mut ig_kernels::DeviceBuf) -> Result<T>,
    ) -> Result<T> {
        workspace.stage_full_dense(runtime, pages, step)?;
        let attended = self.attend_c128_full_prefill(
            layer, runtime, pages, step, writer, workspace, inputs,
        )?;
        self.finish_full_prefill_step(finish(attended))
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_c128_full_prefill<'workspace>(
        &mut self,
        layer: &mut crate::ProPackedAttentionLayer,
        runtime: &crate::ProPackedAttentionRank,
        pages: &crate::pro_paged_kv::PagedKv,
        step: crate::pro_schedule::StepId,
        writer: &mut crate::ProC128FullPrefill,
        workspace: &'workspace mut crate::ProPackedBf16Prefill,
        inputs: crate::ProC128FullPrefillInputs<'_>,
    ) -> Result<&'workspace mut DeviceBuf> {
        self.base.owner.check()?;
        if self.base.ratio != 128 || self.max_context != 9472 {
            return Err("Full packed prefill requires the slot's own C128 attention inputs".into());
        }
        let compressor = self.compressor.as_mut().ok_or("Full C128 slot compressor is absent")?;
        self.cursor.begin(0, AttentionCachePath::Packed)?;
        layer.execute_c128_full_prefill(
            runtime, pages, step, compressor, writer, workspace, inputs,
            self.base.attention.native_sink().buffer(),
        )
    }

    /// Execute the full C4 cache, index and FlashMLA path for a fresh slot.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_c4_full_prefill<T>(
        &mut self,
        layer: &mut crate::ProPackedAttentionLayer,
        runtime: &crate::ProPackedAttentionRank,
        page_book: &crate::pro_paged_kv::PagedKv,
        step: crate::pro_schedule::StepId,
        writer: &mut crate::ProC4FullCache,
        selector: &crate::ProPackedC4FullPrefill,
        workspace: &mut crate::ProPackedBf16Prefill,
        cache: crate::ProC4FullCacheInputs<'_>,
        inputs: crate::ProPackedC4FullPrefillInputs<'_>,
        finish: impl FnOnce(&mut DeviceBuf) -> Result<T>,
    ) -> Result<T> {
        let attended = self.attend_c4_full_prefill(
            layer, runtime, page_book, step, writer, selector, workspace, cache, inputs,
        )?;
        self.finish_full_prefill_step(finish(attended))
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_c4_full_prefill<'workspace>(
        &mut self,
        layer: &mut crate::ProPackedAttentionLayer,
        runtime: &crate::ProPackedAttentionRank,
        page_book: &crate::pro_paged_kv::PagedKv,
        step: crate::pro_schedule::StepId,
        writer: &mut crate::ProC4FullCache,
        selector: &crate::ProPackedC4FullPrefill,
        workspace: &'workspace mut crate::ProPackedBf16Prefill,
        cache: crate::ProC4FullCacheInputs<'_>,
        inputs: crate::ProPackedC4FullPrefillInputs<'_>,
    ) -> Result<&'workspace mut DeviceBuf> {
        const ROWS: usize = 8192;
        const KEY_ROWS: usize = ROWS / 4;
        const HISTORY_TILE: usize = 256;
        self.base.owner.check()?;
        if self.base.ratio != 4
            || self.max_context != 9472
            || workspace.query_cap() != ROWS
            || !std::ptr::eq(inputs.attention_sink_f32, self.base.attention.native_sink().buffer())
        {
            return Err("Full packed C4 requires its own cache, attention sink and workspace".into());
        }
        let main = self.compressor.as_mut().ok_or("Full C4 main compressor is absent")?;
        let index = self.index_compressor.as_mut().ok_or("Full C4 index compressor is absent")?;
        let keys = self.index_keys.as_mut().ok_or("Full C4 BF16 index history is absent")?;
        let index_norm = index.full_c4_norm();
        // R2 E-5: decode scores this layer through the paged cache instead.
        let skip_shadow = c4_no_shadow() && layer.has_c4_score();
        self.cursor.begin(0, AttentionCachePath::Packed)?;
        crate::real::pro_prefill_marks::mark("c4.enter");
        writer.prepare_step(runtime, page_book, step, selector)?;
        crate::real::pro_prefill_marks::mark("c4.prepare_step");
        layer.write_c4_full_prefill(
            runtime,
            page_book,
            step,
            writer,
            main,
            index,
            cache,
            |pooled| {
                crate::real::pro_prefill_marks::mark("c4.write_index");
                if skip_shadow {
                    crate::real::pro_prefill_marks::mark("c4.bf16_shadow");
                    return Ok(());
                }
                // Preserve the existing BF16 fallback for short decode.
                // The reference nonpaged index reads only the packed FP8 cache.
                // The shadow is stream-ordered device work inside the prefill
                // block cache: drain and validate once for all tiles.
                let relaxed = (std::env::var("IG_PRO_PREFILL_RELAXED").as_deref() != Ok("0"))
                    .then(ig_kernels::device_pool::relaxed);
                for first in (0..KEY_ROWS).step_by(HISTORY_TILE) {
                    let bytes = HISTORY_TILE * 128 * 4;
                    let tile = crate::ProF32Activation {
                        data: DeviceBuf::from_dev_ptr(pooled.ptr_at(first * 128 * 4).cast_mut(), bytes),
                        rows: HISTORY_TILE,
                        cols: 128,
                        owner: self.base.owner.child(),
                    };
                    append_pooled_index_shadow(
                        &self.base, &self.rotary, &index_norm, keys, first, &tile, None,
                    )?;
                }
                if let Some(relaxed) = relaxed {
                    relaxed.finish()?;
                }
                crate::real::pro_prefill_marks::mark("c4.bf16_shadow");
                Ok(())
            },
        )?;
        crate::real::pro_prefill_marks::mark("c4.swa_write");
        if skip_shadow {
            self.index_shadow_stale = true;
        }
        // The three maps were obtained from this exact dispatched span and all
        // corresponding producer operations drained before the handoff.
        unsafe {
            layer.attend_staged_c4_full_prefill(
                runtime, page_book, step, selector, writer, workspace, inputs,
            )
        }
    }

    /// The current norm consumer stores a widened F32 weight. Packed SWA
    /// provisioning needs the original checkpoint BF16 bytes.
    pub(in crate::real) fn full_prefill_mhc(&self) -> &ProHcContext {
        &self.base.hc
    }

    pub(in crate::real) fn load_full_prefill_mhc_norm(&self) -> Result<DeviceBuf> {
        self.base.hc.load_m8192_mhc_norm(&self.base.norm, self.base.rank)
    }

    pub fn packed_swa_norm_source(&self) -> (&ProRmsNorm, ProRank) {
        (&self.base.kv_norm, self.base.rank)
    }

    pub(in crate::real) fn stage_b32_rotary(
        &self,
        slot: &mut Option<ProB32Rotary>,
        ratio: usize,
        positions: &[u32],
    ) -> Result<()> {
        if let Some(workspace) = slot {
            workspace.refresh(&self.base.prep, &self.rotary, ratio, positions)
        } else {
            *slot = Some(ProB32Rotary::new(&self.base.prep, &self.rotary, ratio, positions)?);
            Ok(())
        }
    }

    pub(crate) fn prepare_decode_b32<'slot, 'input>(
        slots: Vec<&'slot mut Self>,
        ctx: &ProDeepGemmContext,
        inputs: &'input [ProBf16Activation],
        positions: &[usize],
        rotary: &ProB32Rotary,
        verify: bool,
        c4_mode: C4IndexMode,
    ) -> Result<ProB32PreparedAttention<'slot, 'input>> {
        const ROWS: usize = 32;
        const RESIDUAL: usize = 28672;
        if slots.len() != ROWS || inputs.len() != ROWS || positions.len() != ROWS {
            return Err("Pro B32 attention prepare needs 32 owned M1 rows".into());
        }
        let base = Rc::clone(&slots[0].base);
        base.owner.check()?;
        if ctx.rank() != base.rank {
            return Err("Pro B32 attention prepare rank differs".into());
        }
        for ((slot, input), &start) in slots.iter().zip(inputs).zip(positions) {
            input.owner.check()?;
            if !Rc::ptr_eq(&base, &slot.base) || !Arc::ptr_eq(&slots[0].rotary, &slot.rotary)
                || input.rows != 1 || input.cols != RESIDUAL || input.data.bytes() != RESIDUAL * 2
                || input.data.device() != base.owner.device || input.data.is_pinned()
                || start >= crate::pro_geometry::position_cap(slot.max_context) || !slot.cursor.healthy || slot.cursor.next != start
                || slot.cursor.path.is_some_and(|path| path != AttentionCachePath::Packed)
            {
                return Err("Pro B32 attention prepare slot, position or input owner differs".into());
            }
        }
        let indices = positions.iter().map(|&position| position as u32).collect::<Vec<_>>();
        if rotary.batch.positions() != indices || rotary.compressed != (base.ratio != 0) {
            return Err("Pro B32 attention prepare has stale rotary positions".into());
        }
        let batch_start = verify.then(std::time::Instant::now);
        let mut input = allocate_bf16(&base.owner, ROWS, RESIDUAL)?;
        let copied = inputs.iter().enumerate().try_for_each(|(row, source)| -> Result<()> {
            ig_kernels::copy_d2d_async(&mut input.data, row * RESIDUAL * 2, source.buffer(), 0, RESIDUAL * 2)?;
            Ok(())
        });
        let drained = ig_kernels::sync_per_thread();
        copied?;
        drained?;

        // All-direct C4 batches have no score consumer. A mixed batch keeps
        // one batched index projection, then discards unused rows per owner.
        let c4_path = c4_mode.path;
        let compute_index = verify || c4_path == C4IndexPath::PagedScore || slots.iter().zip(positions).any(|(slot, &start)| {
            !slot.direct_c4_prefix || (start + 1) / 4 > 1024
        });
        let batch = base.pre_projection(ctx, &input, &rotary.batch, verify, compute_index, c4_path)?;
        let query_lora = batch.query_lora.as_ref().map(|qr| split_bf16(&base.owner, qr)).transpose()?;
        let mut query_lora = query_lora.map(Vec::into_iter);
        let hidden = split_bf16(&base.owner, &batch.hidden)?;
        let queries = split_bf16(&base.owner, &batch.query)?;
        let swa = split_bf16(&base.owner, &batch.swa_projection)?;
        let index = batch.index_query.as_ref().map(|query| split_bf16(&base.owner, query)).transpose()?;
        let mut weights = batch.index_weights.as_ref().map(|weights| split_bf16(&base.owner, weights))
            .transpose()?.map(Vec::into_iter);
        let gates = batch.gates.split_attention_rows(inputs)?;
        let local_rope = &rotary.scalar;
        let mut index = index.map(Vec::into_iter);
        let values = hidden.into_iter().zip(queries).zip(swa).zip(gates)
            .map(|(((hidden, query), swa_projection), gates)| AttentionPreProjection {
                hidden, query_lora: query_lora.as_mut().and_then(Iterator::next), query, swa_projection,
                gates, index_query: index.as_mut().and_then(Iterator::next),
                index_weights: weights.as_mut().and_then(Iterator::next),
            }).collect::<Vec<_>>();

        let proof = if let Some(started) = batch_start {
            let candidate_us = started.elapsed().as_secs_f64() * 1e6;
            let scalar_start = std::time::Instant::now();
            let control = inputs.iter().zip(local_rope)
                .map(|(input, row)| base.pre_projection(ctx, input, row, true, true, C4IndexPath::Existing))
                .collect::<Result<Vec<_>>>()?;
            let scalar_us = scalar_start.elapsed().as_secs_f64() * 1e6;
            Some(compare_pre_projection(&base, &values, &control, candidate_us, scalar_us)?)
        } else {
            None
        };

        // No cursor or compressor/indexer state was advanced by either
        // numerical arm. Only the selected values reach the request owner.
        let prepared = slots.into_iter().zip(positions).zip(local_rope.iter().cloned()).zip(values)
            .map(|(((slot, &start), rows), values)| {
                let path = AttentionCachePath::Packed;
                slot.cursor.begin(start, path)?;
                let (step, values) = slot.prepare_slot_state(
                    ctx, start, start + 1, path, vec![start as u32], rows, values, None, c4_mode,
                    BatchedSpanState::default(), None,
                )?;
                Ok(ProPackedAttentionPrepared {
                    step, values: values.ok_or("Pro B32 prepare lacks packed values")?,
                })
            }).collect::<Result<Vec<_>>>()?;
        Ok(ProB32PreparedAttention {
            slots: prepared,
            packed_query: batch.query,
            packed_swa_projection: batch.swa_projection,
            proof,
        })
    }

    /// Prepare a rank's variable prefill spans with the dense
    /// chain run once over their packed aggregate (`layout.rows()` rows, the tail zero):
    /// mHC pre, attention norm, the Q / KV projections, Q norm, query norm and RoPE at
    /// each row's own position, and in a paged-score C4 step the index projection and
    /// head weights. Each slot then advances its own state over its span's rows exactly
    /// as `prepare_packed_rows` does (cursor, compressors, index keys, C4 selection).
    /// The rotary rows come from `step_rotary`, the step's rows shared by its layers (H1).
    #[allow(clippy::too_many_arguments)]
    /// The packed block's query after the head norm and RoPE. H5 (`IG_PRO_VARLEN_FUSED_QUERY=1`,
    /// varlen only): SGLang's fused kernel (the decode and full prefill one: F32 statistics, the
    /// normalized row cast to BF16 before the RoPE) instead of the checkpoint-BF16 query norm and
    /// the BF16 RoPE; `check` runs both, continues with the two-kernel result and logs the
    /// difference.
    fn varlen_query(
        base: &ProPrefixAttention, qb: &ProBf16Activation, rows: &ProRotaryRows, positions: &[u32], ratio: usize,
        varlen: bool,
        fused_query: Option<(&crate::real::pro_packed_attention::ProPackedFullQuery, &crate::ProPackedAttentionRank)>,
    ) -> Result<ProBf16Activation> {
        use crate::real::pro_packed_attention::VarlenFusedQuery;
        let mode = if varlen { crate::real::pro_packed_attention::varlen_fused_query() } else { VarlenFusedQuery::Off };
        let two_kernels = || -> Result<ProBf16Activation> {
            if qb.rows <= crate::real::pro_packed_attention::varlen::VARLEN_PIECE_ROWS {
                let qn = base.query_norm.apply_packed_attention(qb)?;
                return base.prep.rope_packed_attention(&qn, rows, ProRopeRole::Query);
            }
            // Varlen 2048 without the fused query: the query norm and RoPE of each 1024-row
            // piece (both act row by row), joined.
            let mut joined = allocate_bf16(&base.owner, qb.rows, qb.cols)?;
            let row_bytes = qb.cols * 2;
            for piece in crate::real::pro_packed_attention::varlen::big_varlen_pieces(qb.rows)? {
                let qn = base.query_norm.apply_packed_attention(&qb.row_view(piece.clone())?)?;
                let piece_rows = base.prep.slice_rotary_rows(rows, piece.start, piece.len())?;
                let rotated = base.prep.rope_packed_attention(&qn, &piece_rows, ProRopeRole::Query)?;
                let copied = ig_kernels::copy_d2d_async(&mut joined.data, piece.start * row_bytes, rotated.buffer(), 0,
                                                        piece.len() * row_bytes);
                crate::real::pro_packed_attention::varlen::layer_drain(copied.is_err())?;
                copied?;
            }
            Ok(joined)
        };
        if mode == VarlenFusedQuery::Off {
            return two_kernels();
        }
        let (full, runtime) = fused_query.ok_or("Pro varlen fused query needs the full prefill query module")?;
        if qb.rows != positions.len() || qb.cols != 128 * 512 {
            return Err("Pro varlen fused query input differs from the block's rows".into());
        }
        let mut fused = allocate_bf16(&base.owner, qb.rows, qb.cols)?;
        full.enqueue_varlen(runtime, &qb.data, &mut fused.data, positions, ratio, base.query_norm.epsilon())?;
        if mode == VarlenFusedQuery::On {
            return Ok(fused);
        }
        let reference = two_kernels()?;
        let bytes = qb.rows * qb.cols * 2;
        let (mut a, mut b) = (vec![0u8; bytes], vec![0u8; bytes]);
        fused.data.read(0, &mut a)?;
        reference.data.read(0, &mut b)?;
        let (mut differ, mut worst) = (0u64, 0i32);
        for (x, y) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
            let (x, y) = (u16::from_le_bytes([x[0], x[1]]), u16::from_le_bytes([y[0], y[1]]));
            if x != y {
                differ += 1;
                // Distance in BF16 steps (sign-magnitude to a monotone integer).
                let key = |v: u16| if v & 0x8000 != 0 { -i32::from(v & 0x7fff) } else { i32::from(v) };
                worst = worst.max((key(x) - key(y)).abs());
            }
        }
        VARLEN_QUERY_CHECKS.with(|cell| {
            let (calls, total, elements, max) = cell.get();
            let next = (calls + 1, total + differ, elements + (bytes / 2) as u64, max.max(worst));
            cell.set(next);
            if next.0 % 61 == 0 {
                eprintln!("PRO_VARLEN_FUSED_QUERY_CHECK {}", serde_json::json!({"calls": next.0, "elements": next.2,
                    "differ": next.1, "max_bf16_steps": next.3}));
            }
        });
        Ok(reference)
    }

    pub(in crate::real) fn prepare_packed_spans<'slot, 'input>(
        slots: Vec<&'slot mut Self>,
        ctx: &ProDeepGemmContext,
        inputs: &'input [ProBf16Activation],
        layout: &PackedSpanLayout,
        c4_mode: C4IndexMode,
        varlen: bool,
        layer: usize,
        step_rotary: &mut ProStepRotaryRows,
        // H5: the full prefill's query module and its rank, for the fused head norm + RoPE.
        fused_query: Option<(&crate::real::pro_packed_attention::ProPackedFullQuery, &crate::ProPackedAttentionRank)>,
    ) -> Result<ProSpanPreparedAttention<'slot, 'input>> {
        const RESIDUAL: usize = 28672;
        let spans = layout.spans();
        if slots.is_empty() || slots.len() != spans.len() || inputs.len() != spans.len() {
            return Err("Pro packed span prepare needs one slot and residual per span".into());
        }
        let base = Rc::clone(&slots[0].base);
        base.owner.check()?;
        if ctx.rank() != base.rank {
            return Err("Pro packed span prepare rank differs".into());
        }
        for ((slot, input), span) in slots.iter().zip(inputs).zip(spans) {
            input.owner.check()?;
            if !Rc::ptr_eq(&base, &slot.base) || !Arc::ptr_eq(&slots[0].rotary, &slot.rotary)
                || input.rows != span.width || input.cols != RESIDUAL
                || input.data.bytes() != span.width * RESIDUAL * 2
                || input.owner.device != base.owner.device || input.data.is_pinned()
                || span.start.checked_add(span.width).is_none_or(|end| end > crate::pro_geometry::position_cap(slot.max_context))
            {
                return Err("Pro packed span prepare slot, position or input owner differs".into());
            }
        }
        let (m, total, wide, ratio) = (layout.rows(), layout.total(), layout.wide(), base.ratio);
        let row_bytes = RESIDUAL * 2;
        let mut input = allocate_bf16(&base.owner, m, RESIDUAL)?;
        let copied = inputs.iter().zip(spans).try_for_each(|(source, span)| -> Result<()> {
            ig_kernels::copy_d2d_async(&mut input.data, span.offset * row_bytes, source.buffer(), 0, span.width * row_bytes)?;
            Ok(())
        }).and_then(|()| -> Result<()> {
            if total < m {
                ig_kernels::zero_async_at(&mut input.data, total * row_bytes, (m - total) * row_bytes)?;
            }
            Ok(())
        });
        // H2a: the packed rows are read on this stream only and go back to the stream-ordered
        // pool; the span residuals' next writer (FFN split) queues behind these copies.
        let drained = crate::real::pro_packed_attention::varlen::layer_drain(copied.is_err());
        copied?;
        drained?;
        crate::real::pro_prefill_marks::mark("v8.pack");

        // H1: every layer of the step has these positions; the step gathers and
        // uploads each table's rows once (the first layer of each table role).
        let positions = layout.positions();
        let rows = rotary_rows(&base, &slots[0].rotary, Some(&mut *step_rotary), ratio, &positions, wide)?;
        crate::real::pro_prefill_marks::mark("v8.rotary");
        // Varlen prefill: a block with an mHC plan (256 / 512 / 1024 rows) runs SGLang's
        // split-K prenorm and the fused pre + attention norm, as the official M8192 plan does.
        let planned = if varlen { crate::real::pro_packed_attention::varlen::varlen_mhc_pre(&base.hc, &input, layer, false) } else { None };
        let (hidden, pre_gates) = match planned {
            Some(result) => {
                let (hidden, post, comb) = result?;
                (hidden, base.hc.gates_from_parts(&input, post, comb)?)
            }
            None => {
                let pre = if wide { base.hc.pre_packed_attention(&input)? } else { base.hc.pre(&input)? };
                (base.norm.apply_packed_attention(&pre.activation)?, pre.gates)
            }
        };
        // Varlen 2048: a block above 1024 rows quantizes and projects in 1024-row pieces,
        // each the M1024 launch of a 1024-row block (no M2048 DeepGEMM kernel).
        let big = m > crate::real::pro_packed_attention::varlen::VARLEN_PIECE_ROWS;
        let dense = |matrix: &ProFp8Matrix, x: &ProBf16Activation| {
            if big { matrix.apply_bf16_pieces(ctx, x) } else { matrix.apply(ctx, &x.quantize_fp8(1, m)?) }
        };
        let (qa, fused_kv) = match &base.packed_qkv {
            Some(qkv) if wide => {
                let (query, kv) = if big {
                    qkv.apply_bf16_pieces(ctx, &hidden)?
                } else {
                    qkv.apply(ctx, &hidden.quantize_fp8(1, m)?)?
                };
                (query, Some(kv))
            }
            _ => (dense(&base.q_a, &hidden)?, None),
        };
        let qr = base.q_norm.apply_packed_attention(&qa)?;
        let qb = dense(&base.q_b, &qr)?;
        let query = Self::varlen_query(&base, &qb, &rows, &positions, ratio, varlen, fused_query)?;
        let swa_projection = match fused_kv {
            Some(kv) => kv,
            None => dense(&base.wkv, &hidden)?,
        };
        crate::real::pro_prefill_marks::mark("v8.dense");
        let index = match (&base.index, &base.index_q) {
            (Some(index), Some(matrix)) if c4_mode.path == C4IndexPath::PagedScore =>
                Some((dense(matrix, &qr)?, index.raw_packed_head_weights(&hidden)?)),
            _ => None,
        };
        crate::real::pro_prefill_marks::mark("v8.index");
        let offsets = spans.iter().map(|span| span.offset).collect::<Vec<_>>();
        let gates = pre_gates.split_attention_spans(inputs, &offsets)?;
        crate::real::pro_prefill_marks::mark("v8.gates");
        let mut slots = slots;
        let (mut batched, held_buffers) = if varlen {
            let batch = Self::compress_packed_spans(&mut slots, &hidden, spans, c4_mode, &mut *step_rotary)?;
            crate::real::pro_prefill_marks::mark("varlen.compress");
            batch
        } else {
            ((0..spans.len()).map(|_| BatchedSpanState::default()).collect(), Vec::new())
        };

        let prepared = slots.into_iter().zip(spans).zip(gates).zip(batched.drain(..)).map(|(((slot, span), gates), batched)| {
            let path = AttentionCachePath::Packed;
            let positions = (span.start..span.start + span.width).map(|p| p as u32).collect::<Vec<_>>();
            let span_rows = base.prep.slice_rotary_rows(&rows, span.offset, span.width)?;
            let values = AttentionPreProjection {
                hidden: packed_span_rows(&hidden, span)?,
                query_lora: None,
                query: packed_span_rows(&query, span)?,
                swa_projection: packed_span_rows(&swa_projection, span)?,
                index_query: index.as_ref().map(|(raw, _)| packed_span_rows(raw, span)).transpose()?,
                index_weights: index.as_ref().map(|(_, weights)| packed_span_rows(weights, span)).transpose()?,
                gates,
            };
            let qr = packed_span_rows(&qr, span)?;
            slot.cursor.begin(span.start, path)?;
            let (step, values) = slot.prepare_slot_state(
                ctx, span.start, span.start + span.real, path, positions, span_rows, values, Some(&qr), c4_mode,
                batched, Some(&mut *step_rotary),
            )?;
            crate::real::pro_prefill_marks::mark("v8.state");
            Ok(ProPackedAttentionPrepared {
                step, values: values.ok_or("Pro packed span prepare lacks packed values")?,
            })
        }).collect::<Result<Vec<_>>>()?;
        let mut held = vec![hidden, qr];
        if let Some((raw, weights)) = index {
            held.extend([raw, weights]);
        }
        Ok(ProSpanPreparedAttention {
            slots: prepared,
            packed: ProPackedSpanValues {
                layout: layout.clone(), base, rows, query, swa_projection, _held: held, _held_buffers: held_buffers,
            },
        })
    }

    /// Varlen prefill: compress every span's real rows of the packed hidden rows
    /// at once, per role: one projection over the packed rows, one paged reduce
    /// launch for all spans, then (main compressor) one norm and key RoPE over
    /// all completed windows. Each span gets row views of the results; the
    /// returned buffers back those views. The C4 index compressor takes the
    /// fused-K path with the stale BF16 shadow (its raw F32 rows go to the fused
    /// writer); any other C4 index mode is refused before a reduce consumes an
    /// arming. With `IG_PRO_C4_NO_SHADOW=1` (the production configuration) and a
    /// paged-scored layer (prefill path PagedScore or DirectPrefix), the shadow is
    /// marked stale here, as the official full prefill does (`skip_shadow`): decode
    /// scores the layer through the paged cache and this prefill reads no shadow,
    /// while the fused-K rows written are the same raw F32 rows either way.
    fn compress_packed_spans(
        slots: &mut [&mut Self],
        hidden: &ProBf16Activation,
        spans: &[PackedSpanRows],
        c4_mode: C4IndexMode,
        step_rotary: &mut ProStepRotaryRows,
    ) -> Result<(Vec<BatchedSpanState>, Vec<DeviceBuf>)> {
        let mut states = (0..spans.len()).map(|_| BatchedSpanState::default()).collect::<Vec<_>>();
        let mut held = Vec::new();
        let indexed = slots[0].index_compressor.is_some() && slots[0].base.index.is_some();
        // R2 E-5 as in the official full prefill: no BF16 shadow for a paged-scored layer.
        let skip_shadow = crate::real::pro_block_attention::c4_no_shadow()
            && matches!(c4_mode.path, C4IndexPath::PagedScore | C4IndexPath::DirectPrefix);
        if indexed && c4_mode.fused_k && skip_shadow {
            for slot in slots.iter_mut() {
                slot.index_shadow_stale = true;
            }
        }
        if indexed && !(c4_mode.fused_k && slots.iter().all(|slot| slot.index_shadow_stale)) {
            return Err("Pro varlen prefill needs the fused-K C4 index path with the stale BF16 shadow".into());
        }
        if slots.iter().any(|slot| slot.compressor.is_some() != slots[0].compressor.is_some()
            || (slot.index_compressor.is_some() && slot.base.index.is_some()) != indexed)
        {
            return Err("Pro varlen prefill spans differ in their compressors".into());
        }
        if slots[0].compressor.is_some() {
            let (kv, score) = slots[0].compressor.as_ref().expect("checked").project_packed(hidden)?;
            let output = Self::reduce_role(slots, spans, &kv, &score, false, |slot| slot.compressor.as_mut())?;
            let ratio = slots[0].compressor.as_ref().expect("checked").compression_ratio();
            let total = output.spans.iter().flatten().map(|(range, _)| range.len()).sum::<usize>();
            if total == 0 {
                for state in &mut states {
                    state.compressed = Some(None);
                }
            } else {
                let mut starts = Vec::with_capacity(total);
                for (slot, span) in slots.iter().zip(&output.spans) {
                    if let Some((_, step)) = span {
                        starts.extend(slot.compressor.as_ref().expect("checked").step_window_starts(step));
                    }
                }
                let pooled = ProBf16Activation {
                    data: output.pooled, rows: total, cols: slots[0].compressor.as_ref().expect("checked").compressed_cols(), owner: hidden.owner.child(),
                };
                let rot = slots[0].rope_compressed_windows(&pooled, &starts, ratio, step_rotary)?;
                for ((state, span), rows) in states.iter_mut().zip(spans).zip(&output.spans) {
                    state.compressed = Some(match rows {
                        Some((range, _)) => Some((span.start / ratio, activation_rows(&rot, range.clone())?)),
                        None => None,
                    });
                }
                held.push(rot.data);
            }
        }
        if indexed {
            let (kv, score) = slots[0].index_compressor.as_ref().expect("checked").project_packed(hidden)?;
            let output = Self::reduce_role(slots, spans, &kv, &score, true, |slot| slot.index_compressor.as_mut())?;
            let cols = slots[0].index_compressor.as_ref().expect("checked").compressed_cols();
            for ((state, slot), rows) in states.iter_mut().zip(slots.iter()).zip(&output.spans) {
                let ic = slot.index_compressor.as_ref().expect("checked");
                state.index_raw = Some(rows.as_ref().map(|(range, step)| -> Result<_> {
                    let row_bytes = cols * 4;
                    // SAFETY: in bounds of the pooled rows, which the packed span values hold.
                    let ptr = unsafe { output.pooled.ptr().cast::<u8>().add(range.start * row_bytes) };
                    Ok(crate::real::pro_compressor::ProF32CompressionBatch {
                        pooled: crate::ProF32Activation {
                            data: DeviceBuf::from_dev_ptr(ptr.cast_mut().cast(), range.len() * row_bytes),
                            rows: range.len(), cols, owner: hidden.owner.child(),
                        },
                        window_starts: ic.step_window_starts(step),
                        norm: Rc::clone(ic.compressed_norm()),
                    })
                }).transpose()?);
            }
            held.push(output.pooled);
        }
        Ok((states, held))
    }

    /// One role's batched paged reduce over every span.
    fn reduce_role(
        slots: &mut [&mut Self],
        spans: &[PackedSpanRows],
        kv: &crate::ProF32Activation,
        score: &crate::ProF32Activation,
        output_f32: bool,
        role: impl Fn(&mut Self) -> Option<&mut ProCompressor>,
    ) -> Result<crate::real::pro_compressor::PagedBatchOutput> {
        let mut appends = slots.iter_mut().zip(spans).map(|(slot, span)| {
            Ok(crate::real::pro_compressor::PagedSpanAppend {
                compressor: role(slot).ok_or("Pro varlen prefill span lacks its compressor")?,
                offset: span.offset,
                start: span.start,
                real: span.real,
            })
        }).collect::<Result<Vec<_>>>()?;
        ProCompressor::reduce_paged_spans(&mut appends, kv, score, output_f32)
    }

    /// Norm and key RoPE over a step's compressed rows (each at its window's
    /// first position), in the admitted row counts: up to 128 rows at once, else
    /// 256-row chunks (the last one zero-padded, its pad rows at position 0).
    /// The window rows' coefficients come from the step's shared rows (H1).
    fn rope_compressed_windows(
        &self, pooled: &ProBf16Activation, starts: &[u32], ratio: usize, step_rotary: &mut ProStepRotaryRows,
    ) -> Result<ProBf16Activation> {
        let compressor = self.compressor.as_ref().ok_or("Pro varlen compressed rows lack a compressor")?;
        let mut one = |rows: &ProBf16Activation, positions: &[u32]| -> Result<ProBf16Activation> {
            let norm = compressor.compressed_norm().apply_packed_attention(rows)?;
            let rot = rotary_rows(&self.base, &self.rotary, Some(&mut *step_rotary), ratio, positions, true)?;
            self.base.prep.rope_packed_attention(&norm, &rot, ProRopeRole::Kv)
        };
        let total = pooled.rows;
        if starts.len() != total {
            return Err("Pro varlen compressed rows and window starts differ".into());
        }
        if total <= 128 || total == COMPRESSED_CHUNK {
            return one(pooled, starts);
        }
        let row_bytes = pooled.cols * 2;
        let mut output = allocate_bf16(&self.base.owner, total, pooled.cols)?;
        let mut done = 0;
        while done < total {
            let count = (total - done).min(COMPRESSED_CHUNK);
            let rows = if count <= 128 { count } else { COMPRESSED_CHUNK };
            let mut chunk = allocate_bf16(&self.base.owner, rows, pooled.cols)?;
            ig_kernels::copy_d2d_async(&mut chunk.data, 0, &pooled.data, done * row_bytes, count * row_bytes)?;
            if count < rows {
                ig_kernels::zero_async_at(&mut chunk.data, count * row_bytes, (rows - count) * row_bytes)?;
            }
            let mut positions = starts[done..done + count].to_vec();
            positions.resize(rows, 0);
            let rot = one(&chunk, &positions)?;
            ig_kernels::copy_d2d_async(&mut output.data, done * row_bytes, &rot.data, 0, count * row_bytes)?;
            // H2a: the chunk and its rotated rows go back to the stream-ordered pool (the
            // coefficient rows come up from pageable memory, staged before the copy returns).
            crate::real::pro_packed_attention::varlen::layer_drain(false)?;
            done += count;
        }
        Ok(output)
    }

    fn prepare<'slot, 'input>(
        &'slot mut self,
        ctx: &ProDeepGemmContext,
        input: &'input ProBf16Activation,
        start: usize,
        path: AttentionCachePath,
        c4_mode: C4IndexMode,
    ) -> Result<(
        PreparedAttention<'slot, 'input>,
        Option<PackedAttentionValues>,
    )> {
        self.prepare_rows(ctx, input, start, input.rows, path, c4_mode, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_rows<'slot, 'input>(
        &'slot mut self,
        ctx: &ProDeepGemmContext,
        input: &'input ProBf16Activation,
        start: usize,
        real: usize,
        path: AttentionCachePath,
        c4_mode: C4IndexMode,
        mut step_rotary: Option<&mut ProStepRotaryRows>,
    ) -> Result<(
        PreparedAttention<'slot, 'input>,
        Option<PackedAttentionValues>,
    )> {
        self.base.owner.check()?;
        input.owner.check()?;
        let m = input.rows;
        if real == 0 || real > m || (real < m && path != AttentionCachePath::Packed) {
            return Err("Pro attention padded rows need a packed chunk with real rows".into());
        }
        let ratio = self.base.ratio;
        let wide = m == crate::pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS;
        if !attention_rows_admitted(m, path == AttentionCachePath::Packed)
            || (wide && ratio == 4 && (!c4_mode.fused_k
                || !matches!(c4_mode.path, C4IndexPath::DirectPrefix | C4IndexPath::PagedScore)))
            || input.cols != 28672
            || input.data.bytes() != m * 28672 * 2
            || input.owner.device != self.base.owner.device
            || ctx.rank() != self.base.rank
            || start.checked_add(m).is_none_or(|n| n > crate::pro_geometry::position_cap(self.max_context))
        {
            return Err("Pro attention owner, batch or context differs".into());
        }
        if path == AttentionCachePath::Legacy && self.legacy.is_none() {
            return Err("Pro packed-only attention slot cannot use the legacy KV path".into());
        }
        self.cursor.begin(start, path)?;
        let end = start + m;
        let positions = (start..end).map(|p| p as u32).collect::<Vec<_>>();
        let rows = rotary_rows(&self.base, &self.rotary, step_rotary.as_deref_mut(), ratio, &positions, wide)?;
        let pre = if wide { self.base.hc.pre_packed_attention(input)? } else { self.base.hc.pre(input)? };
        let hidden = self.base.norm.apply_packed_attention(&pre.activation)?;
        crate::real::pro_parity_trace::row("attn_pre", pre.activation.buffer(), 7168 * 2, true)?;
        crate::real::pro_parity_trace::row("attn_hidden", hidden.buffer(), 7168 * 2, true)?;
        let dense = |matrix: &ProFp8Matrix, x: &ProBf16Activation| {
            matrix.apply(ctx, &x.quantize_fp8(1, m)?)
        };
        let (qa, fused_kv) = match &self.base.packed_qkv {
            Some(qkv) if wide => {
                let (query, kv) = qkv.apply(ctx, &hidden.quantize_fp8(1, m)?)?;
                (query, Some(kv))
            }
            _ => (dense(&self.base.q_a, &hidden)?, None),
        };
        let qr = self.base.q_norm.apply_packed_attention(&qa)?;
        let qb = dense(&self.base.q_b, &qr)?;
        let qn = self.base.query_norm.apply_packed_attention(&qb)?;
        let query = self.base.prep.rope_packed_attention(&qn, &rows, ProRopeRole::Query)?;
        let swa_projection = match fused_kv {
            Some(kv) => kv,
            None => dense(&self.base.wkv, &hidden)?,
        };
        let values = AttentionPreProjection { hidden, query_lora: None, query, swa_projection,
                                             index_query: None, index_weights: None, gates: pre.gates };
        // State and cache writes end at the real rows.
        let end = start + real;
        self.prepare_slot_state(ctx, start, end, path, positions, rows, values, Some(&qr), c4_mode,
                                BatchedSpanState::default(), step_rotary)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_slot_state<'slot, 'input>(
        &'slot mut self,
        ctx: &ProDeepGemmContext,
        start: usize,
        end: usize,
        path: AttentionCachePath,
        positions: Vec<u32>,
        rows: ProRotaryRows,
        values: AttentionPreProjection<'input>,
        scalar_qr: Option<&ProBf16Activation>,
        c4_mode: C4IndexMode,
        batched: BatchedSpanState,
        mut step_rotary: Option<&mut ProStepRotaryRows>,
    ) -> Result<(PreparedAttention<'slot, 'input>, Option<PackedAttentionValues>)> {
        let c4_path = c4_mode.path;
        let BatchedSpanState { compressed: batched_compressed, index_raw: batched_index_raw } = batched;
        // Varlen prefill: the step's packed rows were compressed once (`compress_packed_spans`).
        let varlen_step = batched_compressed.is_some();
        let AttentionPreProjection {
            hidden, query, swa_projection: projection, index_query, index_weights, gates, ..
        } = values;
        let ratio = self.base.ratio;
        let mut packed = match path {
            AttentionCachePath::Legacy => {
                let kv = self.base.kv_norm.apply_bf16(&projection)?;
                let kv = self.base.prep.rope(&kv, &rows, ProRopeRole::Kv)?;
                let kv = self.base.prep.qat_kv(&kv)?.into_activation();
                let swa = &mut self.legacy.as_mut().expect("validated legacy caches").swa;
                append(swa, start, &kv)?;
                swa.rows = end;
                None
            }
            AttentionCachePath::Packed => Some(PackedAttentionValues {
                swa_projection: projection,
                compressed: None,
                c4_index_write: None,
                c4_index_write_f32: None,
                c4_index_input: None,
            }),
        };
        let packed_compression = path == AttentionCachePath::Packed;
        if let Some(compressed) = batched_compressed {
            // Varlen prefill: the step's packed rows were compressed, normalized
            // and rotated once for every span.
            if let Some(values) = &mut packed {
                values.compressed = compressed;
            } else if compressed.is_some() {
                return Err("Pro batched compressed rows need a packed span".into());
            }
        } else if let Some(c) = &mut self.compressor {
            if let Some(batch) = c.advance_rows_with_path(&hidden, start, packed_compression, end - start)? {
                let starts = batch.window_starts();
                let rot = rotary_rows(&self.base, &self.rotary, step_rotary.as_deref_mut(), ratio, starts, true)?;
                let norm = c.normalize(&batch)?;
                let rot = self.base.prep.rope_packed_attention(&norm, &rot, ProRopeRole::Kv)?;
                let first_row = start / ratio;
                if let Some(values) = &mut packed {
                    values.compressed = Some((first_row, rot));
                } else {
                    let value = self.base.prep.qat_kv(&rot)?.into_activation();
                    let dense = &mut self.legacy.as_mut().expect("validated legacy caches").dense;
                    append(dense, first_row, &value)?;
                }
            }
        }
        let live = if ratio == 0 { 0 } else { end / ratio };
        if path == AttentionCachePath::Legacy {
            self.legacy.as_mut().expect("validated legacy caches").dense.rows = live;
        }
        let selection = if let (Some(index), Some(matrix), Some(ic), Some(keys)) = (
            &self.base.index,
            &self.base.index_q,
            &mut self.index_compressor,
            &mut self.index_keys,
        ) {
            let capacity = live.div_ceil(128).max(1) * 128;
            let width = capacity.min(1024);
            let direct_path = path == AttentionCachePath::Packed && (c4_path == C4IndexPath::DirectPrefix
                || (self.direct_c4_prefix && c4_path != C4IndexPath::PagedScore))
                && c4_causal_prefix_fits(start, end - start, width);
            // H4: a varlen step's C4 layers select on the device (B4), and nothing reads a
            // host selection unless the check asks: the direct path (no index query) stays,
            // its rows x width prefix is not built.
            let device_selects = varlen_step && crate::real::pro_packed_attention::c4_device::enabled()
                && !crate::real::pro_packed_attention::c4_device::check();
            let direct = (direct_path && !device_selects).then(|| c4_causal_prefix(start, end - start, width)).flatten();
            let query = if c4_path == C4IndexPath::PagedScore {
                let raw = match index_query {
                    Some(raw) => raw,
                    None => {
                        let qr = scalar_qr.ok_or("Pro C4 index projection is absent")?;
                        matrix.apply(ctx, &qr.quantize_fp8(1, qr.rows)?)?
                    }
                };
                let weights = match index_weights {
                    Some(weights) => weights,
                    None => index.raw_packed_head_weights(&hidden)?,
                };
                let values = packed.as_mut().ok_or("Pro paged C4 score requires a packed span")?;
                values.c4_index_input = Some((raw, weights));
                None
            } else if direct_path {
                None
            } else if let Some(query) = index_query {
                Some(query)
            } else {
                let qr = scalar_qr.ok_or("Pro attention index projection values are absent")?;
                let query = matrix.apply(ctx, &qr.quantize_fp8(1, qr.rows)?)?;
                let query = self.base.prep.rope(&query, &rows, ProRopeRole::IndexQuery)?;
                let query = self.base.prep.hadamard(&query, ProIndexPrepRole::Query)?;
                Some(self.base.prep.qat_index(&query, ProIndexPrepRole::Query)?.into_activation())
            };
            let mut raw_k = None;
            // R2 E-5: with a stale shadow the fused-K path needs only the raw
            // F32 rows; the BF16 chain below feeds the shadow alone.
            let shadow = !self.index_shadow_stale;
            let pooled = if c4_mode.fused_k {
                raw_k = match batched_index_raw {
                    Some(raw) => raw,
                    None => ic.advance_index_f32_rows(&hidden, start, packed_compression, end - start)?,
                };
                if !shadow && c4_path != C4IndexPath::Existing {
                    let values = packed.as_mut().ok_or("Pro C4 index write requires a packed span")?;
                    values.c4_index_write_f32 = raw_k.take();
                }
                raw_k.as_ref().map(|batch| -> Result<_> {
                    let bf16 = batch.pooled.round_bf16()?;
                    let norm = batch.norm.apply_packed_attention(&bf16)?;
                    Ok((norm, batch.window_starts.as_slice().to_vec()))
                }).transpose()?
            } else {
                if batched_index_raw.is_some() {
                    return Err("Pro batched C4 index compression needs the fused-K path".into());
                }
                ic.advance_rows_with_path(&hidden, start, packed_compression, end - start)?.map(|batch| -> Result<_> {
                    Ok((ic.normalize(&batch)?, batch.window_starts().to_vec()))
                }).transpose()?
            };
            if let Some((norm, starts)) = pooled {
                let rot = rotary_rows(&self.base, &self.rotary, step_rotary.as_deref_mut(), ratio, &starts, true)?;
                let rot = self.base.prep.rope_packed_attention(&norm, &rot, ProRopeRole::IndexKv)?;
                let h = self.base.prep.hadamard_packed_c4_keys(&rot)?;
                if shadow {
                    let value = self.base.prep.qat_packed_c4_keys(&h)?.into_activation();
                    index.append_packed_keys(keys, start / 4, &value)?;
                }
                if c4_path != C4IndexPath::Existing {
                    let values = packed.as_mut().ok_or("Pro C4 index write requires a packed span")?;
                    if c4_mode.fused_k {
                        values.c4_index_write_f32 = raw_k;
                    } else {
                        values.c4_index_write = Some((start / 4, h));
                    }
                }
            }
            if let Some(query) = query {
                if !shadow {
                    return Err("Pro C4 BF16 index shadow is stale (IG_PRO_C4_NO_SHADOW=1); this step needs paged scoring".into());
                }
                let mut active = pad_rows(None, capacity, 128, &self.base.owner)?;
                let copy = ig_kernels::copy_d2d_async(
                    &mut active.data,
                    0,
                    keys.activation().buffer(),
                    0,
                    capacity * 128 * 2,
                );
                let done = ig_kernels::sync_per_thread();
                copy?;
                done?;
                let active = index.keys(active)?;
                let weights = index.head_weights(&hidden)?;
                let meta = index.metadata(&positions, live as u32, capacity as u32, 0)?;
                let chosen = index.score(&query, &active, &weights, &meta)?.select()?;
                let stride = chosen.width;
                let ids = chosen
                    .read_bytes()?
                    .chunks_exact(4)
                    .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                    .collect::<Vec<_>>();
                Some((ids, stride))
            } else {
                direct.map(|ids| (ids, width))
            }
        } else {
            None
        };
        Ok((
            PreparedAttention {
                slot: self,
                path,
                start,
                end,
                live_compressed: live,
                query,
                rows,
                gates,
                selection,
            },
            packed,
        ))
    }
}

impl PreparedAttention<'_, '_> {
    fn apply_legacy(&self) -> Result<crate::ProSparseOutput> {
        let slot = &*self.slot;
        let caches = slot.legacy.as_ref().ok_or("Pro slot has no legacy KV buffers")?;
        let m = self.query.rows;
        let tables = state_tables(
            self.start,
            m,
            slot.base.ratio,
            self.selection.as_ref().map(|(ids, n)| (ids.as_slice(), *n)),
        )?;
        let swa = slot
            .base
            .attention
            .pool(&caches.swa, ProSparsePoolRole::Swa)?;
        let cp = if self.live_compressed > 0 {
            slot.base
                .attention
                .pool(&caches.dense, ProSparsePoolRole::Dense)?
        } else {
            slot.base.attention.empty_dense_pool()?
        };
        let geometry = ProSparseGeometry {
            m: m as u32,
            width: tables.width as u32,
            swa_rows: self.end as u32,
            dense_rows: self.live_compressed as u32,
        };
        let meta = slot.base.attention.tables(
            geometry,
            &tables.pages,
            &tables.seq,
            &tables.cumq,
            &tables.lengths,
        )?;
        slot.base.attention.apply(&self.query, &swa, &cp, &meta)
    }

    fn finish(
        self,
        ctx: &ProDeepGemmContext,
        attended: &ProBf16Activation,
    ) -> Result<ProBf16Activation> {
        let residual = self.finish_values(ctx, attended)?;
        self.commit()?;
        Ok(residual)
    }

    fn finish_values(
        &self,
        ctx: &ProDeepGemmContext,
        attended: &ProBf16Activation,
    ) -> Result<ProBf16Activation> {
        let base = &self.slot.base;
        let out = base.project_attention_output(ctx, attended, &self.rows)?;
        base.hc.post(&out, &self.gates)
    }

    fn commit(self) -> Result<()> {
        self.slot.cursor.commit(self.start, self.end, self.path)
    }
}

impl ProPackedAttentionPrepared<'_, '_> {
    pub fn query(&self) -> &ProBf16Activation {
        &self.step.query
    }

    /// Raw BF16 wkv projection before KV RMSNorm, RoPE and FP8 storage.
    pub fn swa_projection(&self) -> &ProBf16Activation {
        &self.values.swa_projection
    }

    /// First logical compressed row and BF16 values after RoPE, before QAT.
    pub fn compressed(&self) -> Option<(usize, &ProBf16Activation)> {
        self.values
            .compressed
            .as_ref()
            .map(|(row, value)| (*row, value))
    }

    pub fn c4_selection(&self) -> Option<(&[i32], usize)> {
        self.step
            .selection
            .as_ref()
            .map(|(ids, stride)| (ids.as_slice(), *stride))
    }

    pub(crate) fn c4_index_write(&self) -> Option<(usize, &ProBf16Activation)> {
        self.values.c4_index_write.as_ref().map(|(first, value)| (*first, value))
    }

    pub(crate) fn c4_index_write_f32(&self) -> Option<&crate::real::pro_compressor::ProF32CompressionBatch> {
        self.values.c4_index_write_f32.as_ref()
    }

    pub(crate) fn c4_index_input(&self) -> Option<(&ProBf16Activation, &ProBf16Activation)> {
        self.values.c4_index_input.as_ref().map(|(query, weights)| (query, weights))
    }

    pub fn positions(&self) -> std::ops::Range<usize> {
        self.step.start..self.step.end
    }

    pub fn ratio(&self) -> usize {
        self.step.slot.base.ratio
    }

    pub fn compressed_rows(&self) -> usize {
        self.step.live_compressed
    }

    pub fn attention_sink(&self) -> &DeviceBuf {
        self.step.slot.base.attention.native_sink().buffer()
    }

    pub(crate) fn packed_origin(&self) -> (&ProRmsNorm, ProRank) {
        self.step.slot.packed_swa_norm_source()
    }

    /// Finish the 32 M1 rows into one compact slab in packed output order.
    /// The comparison arm reads the candidate directly from this slab and
    /// uses the same prepared scalar gates before any slot cursor advances.
    pub(crate) fn finish_decode_b32(
        prepared: Vec<Self>, ctx: &ProDeepGemmContext, output: DeviceBuf,
        rotary: &ProB32Rotary, verify: bool,
        bridge: &crate::real::pro_flashmla_v4_bridge::FlashMlaV4Bridge,
    ) -> Result<(ProBf16Activation, Option<serde_json::Value>)> {
        const ROWS: usize = 32;
        const ATTENDED: usize = 128 * 512;
        const RESIDUAL: usize = 28672;
        if prepared.len() != ROWS {
            return Err("Pro B32 attention finish needs 32 prepared rows".into());
        }
        let first = &prepared[0].step;
        let base = Rc::clone(&first.slot.base);
        base.owner.check()?;
        if ctx.rank() != base.rank || output.device() != base.owner.device || output.is_pinned()
            || output.bytes() != ROWS * ATTENDED * 2
        {
            return Err("Pro B32 attention output geometry or owner differs".into());
        }
        let positions = prepared.iter().map(|prep| {
            let step = &prep.step;
            let cursor = &step.slot.cursor;
            if !Rc::ptr_eq(&base, &step.slot.base) || step.path != AttentionCachePath::Packed
                || step.end != step.start + 1 || step.query.rows != 1
                || step.rows.positions() != [step.start as u32] || cursor.healthy
                || cursor.next != step.start || cursor.path != Some(AttentionCachePath::Packed)
            {
                return Err("Pro B32 attention row does not own its prepared slot".into());
            }
            Ok(step.start as u32)
        }).collect::<Result<Vec<_>>>()?;
        if rotary.batch.positions() != positions || rotary.compressed != (base.ratio != 0) {
            return Err("Pro B32 attention finish has stale rotary positions".into());
        }
        let attended = ProBf16Activation {
            data: output,
            rows: ROWS,
            cols: ATTENDED,
            owner: base.owner.child(),
        };
        let candidate_start = verify.then(std::time::Instant::now);
        let projected = base.project_attention_output(ctx, &attended, &rotary.batch)?;
        let gates = prepared.iter().map(|prep| &prep.step.gates).collect::<Vec<_>>();
        let combined = base.hc.post_batched_attention(&projected, &gates)?;
        let candidate_us = candidate_start.map(|start| start.elapsed().as_secs_f64() * 1e6);
        let (combined, graph) = if verify && base.layer == 2
            && std::env::var("PRO_NATIVE_B32_ATTENTION_OUTPUT_GRAPH").as_deref() == Ok("1")
        {
            let (output, proof) = base.verify_b32_output_graph(
                ctx, bridge, &attended, &rotary.batch, &gates, &combined,
            )?;
            (output, Some(proof))
        } else {
            (combined, None)
        };
        let proof = if let Some(candidate_us) = candidate_us {
            let control_start = std::time::Instant::now();
            let mut control = Vec::with_capacity(ROWS);
            for (index, prep) in prepared.iter().enumerate() {
                base.owner.budget((ATTENDED * 2) as u64)?;
                let mut row = ProBf16Activation {
                    data: DeviceBuf::alloc(ATTENDED * 2)?,
                    rows: 1,
                    cols: ATTENDED,
                    owner: base.owner.child(),
                };
                let call = ig_kernels::copy_d2d_async(
                    &mut row.data, 0, attended.buffer(), index * ATTENDED * 2, ATTENDED * 2,
                );
                let done = ig_kernels::sync_per_thread();
                call?;
                done?;
                control.push(prep.step.finish_values(ctx, &row)?);
            }
            let control_us = control_start.elapsed().as_secs_f64() * 1e6;
            let mut difference = FinishDifference::default();
            let mut candidate = vec![0; RESIDUAL * 2];
            for (row, scalar) in control.iter().enumerate() {
                combined.buffer().read(row * RESIDUAL * 2, &mut candidate)?;
                difference.accumulate(&candidate, &scalar.read_bytes()?)?;
            }
            let relative_rms = (difference.diff_sq / difference.ref_sq.max(f64::MIN_POSITIVE)).sqrt();
            if relative_rms > 0.005 || difference.max_scaled > 0.02 {
                return Err(format!(
                    "Pro B32 attention finish drift layer={} rms={relative_rms} max_scaled={} bit_mismatches={}",
                    base.layer, difference.max_scaled, difference.bit_mismatches
                ).into());
            }
            Some(serde_json::json!({
                "layer":base.layer, "rows":ROWS, "compared_values":ROWS * RESIDUAL,
                "output_graph": graph,
                "candidate_us":candidate_us, "scalar_us":control_us,
                "bit_mismatches":difference.bit_mismatches, "relative_rms":relative_rms,
                "max_scaled_error":difference.max_scaled,
            }))
        } else {
            None
        };

        for prep in prepared {
            prep.step.commit()?;
        }
        Ok((combined, proof))
    }

    /// Finish this slot after the external packed writes and attention have
    /// succeeded. Advance the cursor only after output projection and mHC post.
    ///
    /// # Safety
    /// The caller must provide this span's completed BF16 attention output and
    /// order the packed cache writes and reads on the owner stream. Any failed
    /// or uncertain external launch must leave this prepared step unfinished.
    pub unsafe fn finish_packed(
        self,
        ctx: &ProDeepGemmContext,
        output: DeviceBuf,
    ) -> Result<ProBf16Activation> {
        let slot = &*self.step.slot;
        slot.base.owner.check()?;
        let rows = self.step.query.rows;
        let cols = 128 * 512;
        if ctx.rank() != slot.base.rank
            || output.device() != slot.base.owner.device
            || output.is_pinned()
            || output.bytes() != rows * cols * 2
        {
            return Err("Pro packed attention result geometry or owner differs".into());
        }
        let attended = ProBf16Activation {
            data: output,
            rows,
            cols,
            owner: slot.base.owner.child(),
        };
        self.step.finish(ctx, &attended)
    }

    /// Finish this span from its rows of the packed aggregate's output
    /// projection: mHC post over its residual, then the cursor.
    fn finish_projected(self, projected: &ProBf16Activation) -> Result<ProBf16Activation> {
        if projected.rows != self.step.query.rows || projected.cols != 7168 {
            return Err("Pro packed span projected output geometry differs".into());
        }
        let residual = self.step.slot.base.hc.post(projected, &self.step.gates)?;
        self.step.commit()?;
        Ok(residual)
    }
}

impl ProPackedSpanValues {
    pub(crate) fn layout(&self) -> &PackedSpanLayout {
        &self.layout
    }

    /// The attention plan's rows (`0..layout.total()`) of the aggregate's BF16 queries
    /// and raw BF16 SWA projection, as views that this value keeps alive.
    pub(crate) fn plan_inputs(&self) -> (DeviceBuf, DeviceBuf) {
        let total = self.layout.total();
        let view = |values: &ProBf16Activation| {
            DeviceBuf::from_dev_ptr(values.data.ptr().cast_mut(), total * values.cols * 2)
        };
        (view(&self.query), view(&self.swa_projection))
    }

    /// Finish every span: the output projection (output RoPE, WoA, WO_B) runs once over
    /// the aggregate, each span's padding rows and the tail zero as `finish_packed`
    /// zeroes a padded span's; then each span's mHC post and cursor.
    ///
    /// H3: when `attended` holds the bucket's rows (the 128 / 1024-row workspaces), those
    /// rows are zeroed on it in place and the projection reads its rows `0..rows()` as a
    /// view, as SGLang feeds the attention output to wo_a: no joined copy, no drain
    /// ([`PackedSpanLayout::output_plan`]). A narrower output keeps the drained copy.
    ///
    /// # Safety
    /// As `finish_packed`, for every span at once: `attended` holds the BF16 sparse
    /// attention output of the aggregate's rows `0..layout.total()` in the plan's row
    /// order, and the packed cache writes and reads are ordered on the owner stream.
    /// On the view path `attended`'s padding and tail rows become zero; every later
    /// writer of it (the next FlashMLA launch) and the projection's reads run on this
    /// per-thread stream, and nothing else reads it.
    pub(crate) unsafe fn finish(
        self,
        ctx: &ProDeepGemmContext,
        prepared: Vec<ProPackedAttentionPrepared<'_, '_>>,
        attended: &mut DeviceBuf,
    ) -> Result<Vec<ProBf16Activation>> {
        const COLS: usize = 128 * 512;
        let row_bytes = COLS * 2;
        let (m, total, spans) = (self.layout.rows(), self.layout.total(), self.layout.spans());
        self.base.owner.check()?;
        if ctx.rank() != self.base.rank || prepared.len() != spans.len()
            || attended.device() != self.base.owner.device || attended.is_pinned()
            || attended.bytes() < total * row_bytes || total > m
            || prepared.iter().zip(spans).any(|(prep, span)| !Rc::ptr_eq(&prep.step.slot.base, &self.base)
                || prep.step.start != span.start || prep.step.end != span.start + span.real
                || prep.step.query.rows != span.width)
        {
            return Err("Pro packed span finish owner, rows or spans differ".into());
        }
        let joined = match self.layout.output_plan(attended.bytes() / row_bytes) {
            PackedOutputPlan::View { rows, zero } => {
                // Queued on this stream after the FlashMLA writes, before the RoPE read.
                for range in zero {
                    ig_kernels::zero_async_at(attended, range.start * row_bytes, range.len() * row_bytes)?;
                }
                // The workspace owns the allocation; the output RoPE is this view's only
                // reader and writes its own buffer.
                ProBf16Activation {
                    data: DeviceBuf::from_dev_ptr(attended.ptr_mut(), rows * row_bytes),
                    rows,
                    cols: COLS,
                    owner: self.base.owner.child(),
                }
            }
            PackedOutputPlan::Copy { rows, copy, zero } => {
                let mut joined = allocate_bf16(&self.base.owner, rows, COLS)?;
                let copied = ig_kernels::copy_d2d_async(&mut joined.data, 0, attended, 0, copy * row_bytes)
                    .and_then(|()| zero.into_iter().try_for_each(|rows| {
                        ig_kernels::zero_async_at(&mut joined.data, rows.start * row_bytes, rows.len() * row_bytes)
                    }));
                if let Err(error) = ig_kernels::sync_per_thread() {
                    eprintln!("Pro packed span output copy could not drain: {error}");
                    // The resident attention output and the staging still belong to the stream.
                    std::process::exit(1);
                }
                copied?;
                joined
            }
        };
        // The view path charges only its zero enqueues here.
        crate::real::pro_prefill_marks::mark("v8.out_copy");
        let projected = self.base.project_attention_output(ctx, &joined, &self.rows)?;
        crate::real::pro_prefill_marks::mark("v8.out_proj");
        prepared.into_iter().zip(spans)
            .map(|(prep, span)| {
                let residual = prep.finish_projected(&packed_span_rows(&projected, span)?);
                crate::real::pro_prefill_marks::mark("v8.post");
                residual
            })
            .collect()
    }
}

/// One span's rows of a packed aggregate activation, as a view.
fn packed_span_rows(source: &ProBf16Activation, span: &PackedSpanRows) -> Result<ProBf16Activation> {
    source.owner.check()?;
    let row_bytes = source.cols * 2;
    if span.width == 0 || span.offset.checked_add(span.width).is_none_or(|end| end > source.rows)
        || source.data.bytes() != source.rows * row_bytes || source.data.is_pinned()
    {
        return Err("Pro packed span row view extent differs".into());
    }
    // SAFETY: in bounds of `source`, which the packed span values keep alive.
    let ptr = unsafe { source.data.ptr().cast::<u8>().add(span.offset * row_bytes) };
    Ok(ProBf16Activation {
        data: DeviceBuf::from_dev_ptr(ptr.cast_mut().cast(), span.width * row_bytes),
        rows: span.width,
        cols: source.cols,
        owner: source.owner.child(),
    })
}

fn allocate_bf16(owner: &ProOperatorOwner, rows: usize, cols: usize) -> Result<ProBf16Activation> {
    let bytes = rows * cols * 2;
    owner.budget(bytes as u64)?;
    Ok(ProBf16Activation {
        data: DeviceBuf::alloc(bytes)?,
        rows, cols, owner: owner.child(),
    })
}

fn split_bf16(owner: &ProOperatorOwner, source: &ProBf16Activation) -> Result<Vec<ProBf16Activation>> {
    source.owner.check()?;
    let bytes = source.cols * 2;
    if source.rows != 32 || source.data.bytes() != 32 * bytes
        || source.data.device() != owner.device || source.data.is_pinned()
    {
        return Err("Pro B32 attention split input geometry differs".into());
    }
    let mut rows = (0..source.rows).map(|_| allocate_bf16(owner, 1, source.cols)).collect::<Result<Vec<_>>>()?;
    let copied = rows.iter_mut().enumerate().try_for_each(|(index, row)| -> Result<()> {
        ig_kernels::copy_d2d_async(&mut row.data, 0, source.buffer(), index * bytes, bytes)?;
        Ok(())
    });
    let drained = ig_kernels::sync_per_thread();
    copied?;
    drained?;
    Ok(rows)
}

fn compare_pre_projection(
    base: &ProPrefixAttention, actual: &[AttentionPreProjection<'_>],
    expected: &[AttentionPreProjection<'_>], candidate_us: f64, scalar_us: f64,
) -> Result<serde_json::Value> {
    let mut metrics = std::collections::BTreeMap::new();
    for (a, b) in actual.iter().zip(expected) {
        for (stage, got, reference) in [
            ("hidden", &a.hidden, &b.hidden),
            ("query_lora", a.query_lora.as_ref().ok_or("Candidate Q LoRA evidence absent")?,
             b.query_lora.as_ref().ok_or("Scalar Q LoRA evidence absent")?),
            ("query", &a.query, &b.query),
            ("swa_projection", &a.swa_projection, &b.swa_projection),
        ] {
            metrics.entry(stage).or_insert_with(FinishDifference::default)
                .accumulate(&got.read_bytes()?, &reference.read_bytes()?)?;
        }
        match (&a.index_query, &b.index_query) {
            (Some(got), Some(reference)) => {
                metrics.entry("index_query").or_insert_with(FinishDifference::default)
                    .accumulate(&got.read_bytes()?, &reference.read_bytes()?)?;
            }
            (None, None) => {}
            _ => return Err("Pro B32 C4 index projection extent differs".into()),
        }
        for (stage, got, reference) in [
            ("hc_post", a.gates.post_buffer(), b.gates.post_buffer()),
            ("hc_comb", a.gates.comb_buffer(), b.gates.comb_buffer()),
        ] {
            let mut dst = vec![0u8; got.bytes()];
            let mut src = vec![0u8; reference.bytes()];
            got.read(0, &mut dst)?;
            reference.read(0, &mut src)?;
            metrics.entry(stage).or_insert_with(FinishDifference::default)
                .accumulate_f32(&dst, &src)?;
        }
    }
    let mut stages = serde_json::Map::new();
    for (name, difference) in metrics {
        let relative_rms = (difference.diff_sq / difference.ref_sq.max(f64::MIN_POSITIVE)).sqrt();
        if relative_rms > 0.02 || difference.max_scaled > 0.10 {
            return Err(format!(
                "Pro B32 attention prepare drift layer={} stage={name} rms={relative_rms} max_scaled={} bit_mismatches={}",
                base.layer, difference.max_scaled, difference.bit_mismatches
            ).into());
        }
        stages.insert(name.into(), serde_json::json!({
            "compared_values":difference.values, "bit_mismatches":difference.bit_mismatches,
            "relative_rms":relative_rms, "max_scaled_error":difference.max_scaled,
        }));
    }
    Ok(serde_json::json!({
        "layer":base.layer, "rows":actual.len(), "ratio":base.ratio,
        "candidate_us":candidate_us, "scalar_us":scalar_us, "stages":stages,
    }))
}

#[derive(Default)]
struct FinishDifference {
    values: usize,
    bit_mismatches: usize,
    diff_sq: f64,
    ref_sq: f64,
    max_scaled: f64,
}

impl FinishDifference {
    fn sample(&mut self, a: f64, b: f64, mismatch: bool) -> Result<()> {
        if !a.is_finite() || !b.is_finite() {
            return Err("Pro B32 attention comparison has nonfinite values".into());
        }
        self.values += 1;
        self.bit_mismatches += usize::from(mismatch);
        let difference = (a - b).abs();
        self.diff_sq += difference * difference;
        self.ref_sq += b * b;
        self.max_scaled = self.max_scaled.max(difference / b.abs().max(1.0));
        Ok(())
    }

    fn accumulate(&mut self, actual: &[u8], expected: &[u8]) -> Result<()> {
        if actual.len() != expected.len() || !actual.len().is_multiple_of(2) {
            return Err("Pro B32 BF16 comparison output extent differs".into());
        }
        for (got, reference) in actual.as_chunks::<2>().0.iter().zip(expected.as_chunks::<2>().0) {
            let value = |bits| f32::from_bits((u16::from_le_bytes(bits) as u32) << 16) as f64;
            self.sample(value(*got), value(*reference), got != reference)?;
        }
        Ok(())
    }

    fn accumulate_f32(&mut self, actual: &[u8], expected: &[u8]) -> Result<()> {
        if actual.len() != expected.len() || !actual.len().is_multiple_of(4) {
            return Err("Pro B32 F32 comparison output extent differs".into());
        }
        for (got, reference) in actual.as_chunks::<4>().0.iter().zip(expected.as_chunks::<4>().0) {
            self.sample(f32::from_le_bytes(*got) as f64, f32::from_le_bytes(*reference) as f64,
                        got != reference)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_c4_prefix_matches_the_upstream_causal_extent_and_padding() {
        let ids = c4_causal_prefix(0, 8, 128).unwrap();
        for (query, row) in ids.chunks_exact(128).enumerate() {
            let live = (query + 1) / 4;
            assert_eq!(row[..live], (0..live as i32).collect::<Vec<_>>());
            assert!(row[live..].iter().all(|&id| id == -1));
        }
        let near = c4_causal_prefix(4094, 2, 1024).unwrap();
        assert_eq!(near[1023], -1);
        assert_eq!(near[2047], 1023);
        assert!(c4_causal_prefix(4095, 5, 1024).is_none());
        assert!(c4_causal_prefix(usize::MAX, 1, 1024).is_none());
        assert!(c4_causal_prefix(0, 0, 128).is_none());
    }

    /// H4: the direct path's test (`c4_causal_prefix_fits`) holds exactly where the prefix is
    /// built, so a varlen step whose device selects keeps the same path without the prefix.
    #[test]
    fn the_direct_c4_extent_test_matches_the_prefix_builder() {
        for width in [0, 64, 128, 200, 256, 512, 896, 1024, 1152] {
            for start in [0, 1, 3, 4, 127, 508, 511, 512, 2040, 4000, 4092, 4095, 4096, usize::MAX - 2] {
                for rows in [0, 1, 2, 3, 4, 5, 8, 64, 1024] {
                    assert_eq!(c4_causal_prefix_fits(start, rows, width), c4_causal_prefix(start, rows, width).is_some(),
                               "start {start} rows {rows} width {width}");
                }
            }
        }
    }

    #[test]
    fn b32_finish_difference_records_bf16_mismatch_and_rejects_nonfinite() {
        let bytes = |bits: u16| bits.to_le_bytes();
        let mut difference = FinishDifference::default();
        difference.accumulate(&bytes(0x3f81), &bytes(0x3f80)).unwrap();
        assert_eq!(difference.bit_mismatches, 1);
        assert_eq!(difference.ref_sq, 1.0);
        assert_eq!(difference.diff_sq, 1.0 / (128.0 * 128.0));
        assert_eq!(difference.max_scaled, 1.0 / 128.0);
        assert!(difference.accumulate(&bytes(0x7f80), &bytes(0x3f80)).is_err());
        assert!(difference.accumulate(&[0], &bytes(0x3f80)).is_err());
    }

    #[test]
    fn prepared_slot_is_unavailable_until_finish_and_cannot_change_cache_path() {
        use AttentionCachePath::{Legacy, Packed};
        let mut cursor = AttentionCursor::default();
        assert!(cursor.commit(0, 1, Legacy).is_err());
        cursor.begin(0, Legacy).unwrap();
        assert_eq!(cursor.next, 0);
        assert!(cursor.begin(0, Legacy).is_err());
        assert!(cursor.commit(1, 2, Legacy).is_err());
        assert!(cursor.commit(0, 0, Legacy).is_err());
        assert!(cursor.commit(0, 1, Packed).is_err());
        assert!(!cursor.healthy);
        cursor.commit(0, 1, Legacy).unwrap();
        assert_eq!(cursor.next, 1);
        assert!(cursor.begin(1, Packed).is_err());
        cursor.begin(1, Legacy).unwrap();
        assert!(cursor.commit(1, 2, Packed).is_err());
        assert_eq!(cursor.next, 1);
        assert!(!cursor.healthy);
    }

    #[test]
    fn reset_allows_fresh_packed_slot_after_a_dropped_step() {
        use AttentionCachePath::{Legacy, Packed};
        let mut cursor = AttentionCursor::default();
        cursor.begin(0, Legacy).unwrap();
        assert!(!cursor.healthy);
        cursor = AttentionCursor::default();
        cursor.begin(0, Packed).unwrap();
        cursor.commit(0, 8, Packed).unwrap();
        assert_eq!(cursor.next, 8);
        assert!(cursor.begin(8, Legacy).is_err());
        cursor.begin(8, Packed).unwrap();
        cursor.commit(8, 9, Packed).unwrap();
        assert_eq!(cursor.next, 9);
    }
    #[test]
    fn start_zero_matches_the_frozen_prefix_tables() {
        for m in [1, 8, 64, 128] {
            for ratio in [4, 128] {
                let ids = (0..m)
                    .flat_map(|t| {
                        (0..128).map(move |i| if i < (t + 1) / ratio { i as i32 } else { -1 })
                    })
                    .collect::<Vec<_>>();
                let selected = if ratio == 4 {
                    Some((ids.as_slice(), 128))
                } else {
                    None
                };
                let a = state_tables(0, m, ratio, selected).unwrap();
                let b = prefix_tables(m, ratio, selected).unwrap();
                assert_eq!(
                    (a.width, a.pages, a.seq, a.cumq, a.lengths),
                    (b.width, b.pages, b.seq, b.cumq, b.lengths)
                );
            }
        }
    }
    #[test]
    fn persistent_swa_window_and_future_ids() {
        let a = state_tables(128, 1, 128, None).unwrap();
        assert_eq!(&a.pages[..128], &(1..129).collect::<Vec<_>>());
        assert_eq!(a.pages[128], 0);
        let mut ids = vec![-1; 128];
        for (i, v) in ids.iter_mut().take(32).enumerate() {
            *v = i as i32;
        }
        assert!(state_tables(128, 1, 4, Some((&ids, 128))).is_ok());
        ids[31] = 32;
        assert!(state_tables(128, 1, 4, Some((&ids, 128))).is_err());
        ids[31] = 0;
        assert!(state_tables(128, 1, 4, Some((&ids, 128))).is_err());
        assert!(state_tables(16384, 1, 128, None).is_err());
        assert!(state_tables(0, 1, 4, None).is_err());
    }
}


/// Row counts one prepared attention chunk accepts: the AOT GEMM buckets, and the
/// 1024-row wide chunk on the packed path (also checked by the CPU plan replay).
pub(crate) fn attention_rows_admitted(m: usize, packed: bool) -> bool {
    matches!(m, 1 | 8 | 64 | 128) || (packed && m == crate::pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS)
}

/// The dense-chain row buckets of a packed span aggregate
/// (the AOT GEMM, FP8 quantization, norm, RoPE and WoA shapes).
pub(crate) const PACKED_SPAN_ROWS: [usize; 6] = [8, 64, 128, 256, 512, 1024];

/// Varlen prefill: the wide row count of the compressed-row norm and key RoPE.
const COMPRESSED_CHUNK: usize = crate::real::pro_f32_ops::PRO_WIDE_PACKED_C4_KEY_ROWS;

/// A span's state results computed once for the step's packed rows (varlen
/// prefill). `None`: the span computes them itself; `Some(None)`: the batch
/// completed no window for it.
#[derive(Default)]
pub(crate) struct BatchedSpanState {
    compressed: Option<Option<(usize, ProBf16Activation)>>,
    index_raw: Option<Option<crate::real::pro_compressor::ProF32CompressionBatch>>,
}

/// Rows `range` of `source` as a view (no copy).
fn activation_rows(source: &ProBf16Activation, range: Range<usize>) -> Result<ProBf16Activation> {
    let row_bytes = source.cols * 2;
    if range.is_empty() || range.end > source.rows || source.data.bytes() < source.rows * row_bytes {
        return Err("Pro batched compressed row view extent differs".into());
    }
    // SAFETY: in bounds of `source`, which the packed span values keep alive.
    let ptr = unsafe { source.data.ptr().cast::<u8>().add(range.start * row_bytes) };
    Ok(ProBf16Activation {
        data: DeviceBuf::from_dev_ptr(ptr.cast_mut().cast(), range.len() * row_bytes),
        rows: range.len(),
        cols: source.cols,
        owner: source.owner.child(),
    })
}

/// One span's rows in a packed span aggregate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackedSpanRows {
    /// First aggregate row (the span's first row in the plan's flat token array).
    pub(crate) offset: usize,
    /// Rows, padding included (V6).
    pub(crate) width: usize,
    /// The span's first position.
    pub(crate) start: usize,
    /// Real (prompt) rows; the rest pad.
    pub(crate) real: usize,
}

/// A rank's variable prefill spans as one packed aggregate.
/// The spans tile the plan's flat token rows from row 0 in order, so the aggregate's
/// rows are the attention plan's rows; the dense chain runs over `rows()`, the
/// smallest bucket covering them, with the rows past the spans zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackedSpanLayout {
    rows: usize,
    spans: Vec<PackedSpanRows>,
}

impl PackedSpanLayout {
    /// From each span's (flat token rows, positions). `None` unless there are at least
    /// two spans (or one span of 256 / 512 rows, P2-f), they tile rows 0.. in order,
    /// each has 1..=width real rows, and the aggregate fits 1024 rows.
    pub(crate) fn new(spans: impl IntoIterator<Item = (Range<usize>, Range<usize>)>) -> Option<Self> {
        let mut next = 0;
        let mut rows = Vec::new();
        for (tokens, positions) in spans {
            let (width, real) = (tokens.len(), positions.len());
            if tokens.start != next || width == 0 || real == 0 || real > width {
                return None;
            }
            rows.push(PackedSpanRows { offset: next, width, start: positions.start, real });
            next = tokens.end;
        }
        let bucket = PACKED_SPAN_ROWS.into_iter().find(|&bucket| bucket >= next)?;
        let single_bucket = matches!(rows.as_slice(), [span] if matches!(span.width, 256 | 512));
        (rows.len() >= 2 || single_bucket).then_some(Self { rows: bucket, spans: rows })
    }

    /// Varlen prefill: the dense chain's aggregate of a varlen block, any number
    /// of spans (one included). The dense operators admit up to 1024 rows until
    /// the 2048 / 4096 / 8192 row artifacts are in; with the 2048-row variable prefill
    /// (`varlen::block_capacity`) a 2048-row block runs them in 1024-row pieces.
    pub(crate) fn from_varlen(block: &crate::real::pro_packed_attention::varlen::VarlenLayout) -> Result<Self> {
        let capacity = crate::real::pro_packed_attention::varlen::block_capacity();
        if block.rows() > capacity {
            return Err(format!("Pro varlen prefill block of {} rows exceeds the admitted {capacity}", block.rows()).into());
        }
        let spans = block.spans().iter()
            .map(|span| PackedSpanRows { offset: span.offset, width: span.width, start: span.start, real: span.real })
            .collect();
        Ok(Self { rows: block.rows(), spans })
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// The spans' rows (the attention plan's batch).
    pub(crate) fn total(&self) -> usize {
        self.spans.last().map_or(0, |span| span.offset + span.width)
    }

    pub(crate) fn spans(&self) -> &[PackedSpanRows] {
        &self.spans
    }

    /// Above 128 rows the chain takes the wide packed operators.
    pub(crate) fn wide(&self) -> bool {
        self.rows > 128
    }

    /// Each aggregate row's position: a span's rows continue from its start, padding
    /// rows too (as the span alone would run them); the tail rows take position 0.
    pub(crate) fn positions(&self) -> Vec<u32> {
        let mut positions = Vec::with_capacity(self.rows);
        for span in &self.spans {
            positions.extend((span.start..span.start + span.width).map(|p| p as u32));
        }
        positions.resize(self.rows, 0);
        positions
    }

    /// Rows whose attention output enters the output projection as zero: each span's
    /// padding rows (as `execute_chunk` zeroes a padded span's) and the tail.
    pub(crate) fn zero_rows(&self) -> Vec<Range<usize>> {
        let total = self.total();
        self.spans.iter()
            .filter(|span| span.real < span.width)
            .map(|span| span.offset + span.real..span.offset + span.width)
            .chain((total < self.rows).then_some(total..self.rows))
            .collect()
    }

    /// H3: how the output projection reads this aggregate's attention output from a
    /// resident output of `resident_rows` rows. The output's row order is the plan's and
    /// the aggregate's (the spans tile rows 0.. in order), so its rows `0..rows()` are the
    /// joined rows wherever it holds them all; either way the projection sees rows
    /// `0..total()` as attended and `zero_rows()` zero.
    pub(crate) fn output_plan(&self, resident_rows: usize) -> PackedOutputPlan {
        let (rows, zero) = (self.rows, self.zero_rows());
        if resident_rows >= rows {
            PackedOutputPlan::View { rows, zero }
        } else {
            PackedOutputPlan::Copy { rows, copy: self.total(), zero }
        }
    }
}

/// H3: the output projection's input for a packed span aggregate
/// ([`PackedSpanLayout::output_plan`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PackedOutputPlan {
    /// The resident output holds the bucket's rows: zero `zero` on it in place (the
    /// per-thread stream orders this after the FlashMLA writes and before the projection)
    /// and project its rows `0..rows` as a view.
    View { rows: usize, zero: Vec<Range<usize>> },
    /// The resident output is narrower than the bucket (e.g. the 32-row workspace under a
    /// 64-row bucket): copy its rows `0..copy` into a `rows`-row buffer, zero `zero`
    /// there, and drain before the copy's source is released.
    Copy { rows: usize, copy: usize, zero: Vec<Range<usize>> },
}

#[cfg(test)]
mod packed_span_tests {
    use super::*;

    #[test]
    fn layout_tiles_the_plan_rows_and_takes_the_covering_bucket() {
        // Four 128-row chunks and a one-token tail padded to 8: 520 rows run as 1024.
        let spans = [(0..128, 0..128), (128..256, 384..512), (256..384, 0..128), (384..512, 1024..1152),
                     (512..520, 77..78)];
        let layout = PackedSpanLayout::new(spans.iter().cloned()).unwrap();
        assert_eq!((layout.rows(), layout.total(), layout.wide()), (1024, 520, true));
        assert_eq!(layout.spans()[1], PackedSpanRows { offset: 128, width: 128, start: 384, real: 128 });
        assert_eq!(layout.spans()[4], PackedSpanRows { offset: 512, width: 8, start: 77, real: 1 });
        let positions = layout.positions();
        assert_eq!(positions.len(), 1024);
        assert_eq!(&positions[126..130], &[126, 127, 384, 385]);
        // The tail's padding rows continue the span's positions; the aggregate tail is 0.
        assert_eq!(&positions[511..522], &[1151, 77, 78, 79, 80, 81, 82, 83, 84, 0, 0]);
        assert_eq!(layout.zero_rows(), vec![513..520, 520..1024]);
        // Each span's view rows are its plan rows.
        for ((tokens, _), rows) in spans.iter().zip(layout.spans()) {
            assert_eq!(rows.offset..rows.offset + rows.width, tokens.clone());
        }
    }

    #[test]
    fn layout_buckets() {
        let two = |a: usize, b: usize| PackedSpanLayout::new([(0..a, 0..a), (a..a + b, 0..b)]);
        assert_eq!(two(1, 1).unwrap().rows(), 8);
        assert_eq!(two(8, 1).unwrap().rows(), 64);
        assert_eq!(two(64, 64).unwrap().rows(), 128);
        assert!(!two(64, 64).unwrap().wide());
        assert_eq!(two(128, 1).unwrap().rows(), 256);
        assert_eq!(two(128, 128).unwrap().rows(), 256);
        assert_eq!(two(128, 129).unwrap().rows(), 512);
        assert_eq!(two(512, 1).unwrap().rows(), 1024);
        assert_eq!(two(1023, 1).unwrap().rows(), 1024);
        assert!(two(1024, 1).is_none());
        assert!(two(128, 128).unwrap().zero_rows().is_empty());
    }

    #[test]
    fn layout_refuses_gaps_order_and_single_spans() {
        assert!(PackedSpanLayout::new([(0..8, 0..8)]).is_none());
        assert!(PackedSpanLayout::new([(0..1024, 0..600)]).is_none());
        assert!(PackedSpanLayout::new([(0..128, 0..100)]).is_none());
        // One span of a 256 / 512 bucket runs as its own aggregate.
        for width in [256, 512] {
            let layout = PackedSpanLayout::new([(0..width, 40..40 + width - 7)]).unwrap();
            assert_eq!((layout.rows(), layout.total(), layout.wide()), (width, width, true));
            assert_eq!(layout.zero_rows(), vec![width - 7..width]);
        }
        assert!(PackedSpanLayout::new([(0..8, 0..8), (9..17, 0..8)]).is_none());
        assert!(PackedSpanLayout::new([(8..16, 0..8), (0..8, 0..8)]).is_none());
        assert!(PackedSpanLayout::new([(0..8, 0..9), (8..16, 0..8)]).is_none());
        assert!(PackedSpanLayout::new([(0..8, 0..0), (8..16, 0..8)]).is_none());
        assert!(PackedSpanLayout::new(std::iter::empty()).is_none());
    }

    /// The old projection input: a fresh `rows()`-row buffer (`u32::MAX`: unwritten) with
    /// the resident output's rows `0..total()` copied in and `zero_rows()` zeroed.
    fn joined_rows(layout: &PackedSpanLayout, resident: &[u32]) -> Vec<u32> {
        let mut joined = vec![u32::MAX; layout.rows()];
        joined[..layout.total()].copy_from_slice(&resident[..layout.total()]);
        for rows in layout.zero_rows() {
            joined[rows].fill(0);
        }
        joined
    }

    /// What `finish` hands the output projection under `plan`, one value per row: the view
    /// zeroes its rows on the resident output and reads rows `0..rows` of it; the copy
    /// fills a fresh buffer as the old path did.
    fn projected_rows(plan: &PackedOutputPlan, resident: &mut [u32]) -> Vec<u32> {
        match plan {
            PackedOutputPlan::View { rows, zero } => {
                for range in zero {
                    resident[range.clone()].fill(0);
                }
                resident[..*rows].to_vec()
            }
            PackedOutputPlan::Copy { rows, copy, zero } => {
                let mut joined = vec![u32::MAX; *rows];
                joined[..*copy].copy_from_slice(&resident[..*copy]);
                for range in zero {
                    joined[range.clone()].fill(0);
                }
                joined
            }
        }
    }

    #[test]
    fn output_view_feeds_the_projection_exactly_the_joined_rows() {
        use crate::real::pro_packed_attention::varlen::VarlenLayout;
        // Varlen spans of (width, real rows), each on its own slot.
        let varlen = |spans: &[(usize, usize)]| {
            let mut next = 0;
            let parts: Vec<_> = spans.iter().enumerate().map(|(slot, &(width, real))| {
                next += width;
                (next - width..next, 40 * slot..40 * slot + real, slot, true)
            }).collect();
            let block = VarlenLayout::from_parts(parts).unwrap();
            let layout = PackedSpanLayout::from_varlen(&block).unwrap();
            assert_eq!(layout.zero_rows(), block.zero_rows());
            layout
        };
        let narrow = PackedSpanLayout::new([(0..64, 0..64), (64..104, 7..40)]).unwrap();
        let tiled = PackedSpanLayout::new([(0..128, 0..128), (128..256, 384..512), (256..384, 0..128),
                                           (384..512, 1024..1152), (512..520, 77..78)]).unwrap();
        // (case, layout, resident output rows, zero rows, view)
        let cases = [
            ("single span, exact 1024", varlen(&[(1024, 1024)]), 1024, vec![], true),
            ("single span, padded to 1024", varlen(&[(1024, 1000)]), 1024, vec![1000..1024], true),
            ("single span, bucket tail", varlen(&[(600, 600)]), 1024, vec![600..1024], true),
            ("single span, padding and tail", varlen(&[(600, 590)]), 1024, vec![590..600, 600..1024], true),
            ("multi-span varlen, padding and tail", varlen(&[(300, 280), (200, 200), (24, 1)]), 1024,
             vec![280..300, 501..524, 524..1024], true),
            ("multi-span varlen, exact 1024", varlen(&[(512, 512), (256, 200), (256, 256)]), 1024,
             vec![712..768], true),
            ("multi-span packed, padded tail", tiled.clone(), 1024, vec![513..520, 520..1024], true),
            ("single span, 512 bucket", varlen(&[(512, 505)]), 1024, vec![505..512], true),
            ("narrow, 128-row workspace", narrow.clone(), 128, vec![97..104, 104..128], true),
            ("narrow, 1024-row workspace", narrow, 1024, vec![97..104, 104..128], true),
            ("narrow, 8-row bucket", varlen(&[(3, 3)]), 128, vec![3..8], true),
            ("narrow, exact 128", varlen(&[(100, 100), (28, 20)]), 128, vec![120..128], true),
            // An output narrower than the bucket keeps the copy (64-row bucket, 32 rows).
            ("bucket wider than the output", PackedSpanLayout::new([(0..8, 0..8), (8..20, 0..12)]).unwrap(), 32,
             vec![20..64], false),
            ("bucket one row wider", tiled, 1023, vec![513..520, 520..1024], false),
        ];
        for (case, layout, resident_rows, zero, view) in cases {
            let plan = layout.output_plan(resident_rows);
            assert_eq!(layout.zero_rows(), zero, "{case}");
            match &plan {
                PackedOutputPlan::View { rows, zero: zeroed } => {
                    assert!(view, "{case}");
                    // The view covers exactly the old joined buffer's rows, inside the output.
                    assert!(*rows == layout.rows() && *rows <= resident_rows, "{case}");
                    assert_eq!(zeroed, &zero, "{case}");
                }
                PackedOutputPlan::Copy { rows, copy, zero: zeroed } => {
                    assert!(!view, "{case}");
                    assert_eq!((*rows, *copy), (layout.rows(), layout.total()), "{case}");
                    assert_eq!(zeroed, &zero, "{case}");
                }
            }
            // Every resident row nonzero: FlashMLA wrote rows 0..total() (padding rows
            // included), the rows past them hold an earlier launch's output.
            let written: Vec<u32> = (1..=resident_rows as u32).collect();
            let mut resident = written.clone();
            let projected = projected_rows(&plan, &mut resident);
            assert_eq!(projected, joined_rows(&layout, &written), "{case}");
            // A projected row is nonzero exactly when it is a span's real row, read as attended.
            for (row, &value) in projected.iter().enumerate() {
                let real = layout.spans().iter().any(|span| (span.offset..span.offset + span.real).contains(&row));
                assert_eq!(value, if real { written[row] } else { 0 }, "{case} row {row}");
            }
            // In place, the view touched only the zero rows.
            if view {
                for (row, (&now, &before)) in resident.iter().zip(&written).enumerate() {
                    let zeroed = zero.iter().any(|range| range.contains(&row));
                    assert_eq!(now, if zeroed { 0 } else { before }, "{case} row {row}");
                }
            } else {
                assert_eq!(resident, written, "{case}");
            }
        }
    }
}
