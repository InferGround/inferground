//! The cross-layer compressed-KV cache: one forward's shared main KV and top-k.
//!
//! Why this is not a layer step: `kv_source_layer_ids` names the layers that own
//! the compressed-KV projection (`attn.py:345-352` builds `PackedWkv` only on a
//! KV source; `:316` clears it on every consumer). A source writes the compressed
//! KV into the shared cache (`attn.py:545-552` hands the pre-RoPE latent through
//! `cross_layer_runtime`, `compress.py:31-40` says the compressed KV feeds the
//! sparse indexer and the main KV cache), and the layers after it read it. The
//! source of a consumer is always **the nearest source at or before it**
//! (`cross_layer.py:56-63`), which is the key this cache uses.
//!
//! Lifetime: one forward. Upstream the paged main KV cache persists across
//! forwards, but `cross_layer_runtime` (and therefore the handoff this driver
//! models) is constructed per forward (`deepseek.py:166-167`), and this driver
//! runs exactly one prefill forward. A cache built for one `--run` must not
//! outlive it; carrying it across forwards is a decode-path question.
//!
//! The order a consumer must use is pinned upstream: the paged SWA state prefix
//! comes first, the current SWA window after it, and the compressed KV last
//! (`attn.py:601-611`, `kv_index_cat`: the compressed indices are shifted by
//! `total_k_swa + total_k`, i.e. by every SWA row including the cached prefix).

use std::collections::BTreeMap;

use crate::layer0::{Buffer, PACKED_KV_BYTES_PER_TOKEN};
use ds41f_sys::abi::dtype;

/// One kv-source layer's compressed main KV for one forward.
///
/// `ratio` is 1 for the identity-compressed segment (one row per token) and 2 for
/// the window-compressed one (one row per compression window). The two cannot be
/// mixed: the row count and the position list follow the ratio.
pub struct CompressedKv {
    /// The layer that produced it; the cache key.
    pub source: usize,
    /// `compress_ratios[source]` (1 or 2; only >= 2 runs the compress entry).
    pub ratio: usize,
    /// `[total_c, head_dim]` bf16, post-compression and post-**norm**, pre-RoPE:
    /// the operand the indexer's k projection consumes (`compress.py:31-40`,
    /// `forward_store_kv_cache` returns the `norm` stage).
    pub pre_rope: Buffer,
    /// The same rows after the compress RoPE (trailing 64 columns, offset 448,
    /// `compress_rope_theta`) — the rows a consumer's attention reads.
    pub roped: Buffer,
    /// `[total_c]` i32, the token position each compressed row stands for.
    pub positions: Vec<i32>,
    /// The 288-byte record page the producer wrote, **as the device buffer**: the
    /// page is a whole number of blocks, so the `total_c` records are its prefix.
    /// `None` when the producer did not keep it. The decode ladder persists this
    /// page verbatim rather than re-deriving it from `roped`, so the decode's
    /// rows 0..total_c-1 are the prefill's own bytes; the capture downloads the
    /// prefix where it builds the ladder's host bytes, and a plain prefill
    /// forward never reads it.
    pub store: Option<Buffer>,
    /// The pre-store bf16 rows (`[total_c, 512]`), as the device buffer the FP4
    /// store read. `None` when not kept. The quantiser's independent bound
    /// compares this with `roped`; the pair is what makes that check independent
    /// of the store's own encoder. Read at the capture boundary, not here.
    pub dense: Option<Buffer>,
}

impl CompressedKv {
    /// Builds and checks the entry: the two row tensors must be `[total_c, d]`
    /// bf16 and the position list must be one per row.
    pub fn new(
        source: usize,
        ratio: usize,
        pre_rope: Buffer,
        roped: Buffer,
        positions: Vec<i32>,
    ) -> Result<Self, String> {
        if ratio < 1 {
            return Err(format!("kv cache: source {source} has ratio {ratio}, expected >= 1"));
        }
        if pre_rope.bytes_len() != roped.bytes_len() {
            return Err(format!(
                "kv cache: pre_rope {} bytes, roped {} bytes",
                pre_rope.bytes_len(),
                roped.bytes_len()
            ));
        }
        if positions.len() * 512 * 2 != pre_rope.bytes_len() {
            return Err(format!(
                "kv cache: {} rows of {positions:?} with {} bytes — expected [total_c, head_dim]",
                positions.len(),
                pre_rope.bytes_len()
            ));
        }
        Ok(Self { source, ratio, pre_rope, roped, positions, store: None, dense: None })
    }

    pub fn rows(&self) -> usize {
        self.positions.len()
    }
}

/// Copy the live packed records and dense rows into allocations owned by the
/// request. A prefill scratch role may be reused by the next source or block.
fn append_prefill_kv(prefix: Option<&CompressedKv>, suffix: CompressedKv) -> Result<CompressedKv, String> {
    let old_rows = prefix.map_or(0, CompressedKv::rows);
    let new_rows = suffix.rows();
    let first = old_rows.checked_mul(suffix.ratio).ok_or("Compressed prefix position overflow")?;
    if new_rows == 0
        || suffix.positions.first().copied() != i32::try_from(first).ok()
        || prefix.is_some_and(|old| old.ratio != suffix.ratio)
    {
        return Err(format!("Compressed source {} cannot append at row {old_rows}", suffix.source));
    }
    let rows = old_rows + new_rows;
    let row_bytes = 512 * 2;
    let join = |old: Option<&Buffer>, new: &Buffer, row_width, shape: &[usize], dt| {
        let old_bytes = old_rows * row_width;
        let new_bytes = new_rows * row_width;
        let mut dst = crate::allocpool::outside_slots(|| Buffer::zeros(shape, dt));
        if let Some(old) = old {
            dst.copy_from(old, 0, 0, old_bytes)?;
        } else if old_bytes != 0 {
            return Err("Missing compressed prefix plane".to_string());
        }
        dst.copy_from(new, 0, old_bytes, new_bytes)?;
        Ok(dst)
    };
    let pre_rope = join(prefix.map(|p| &p.pre_rope), &suffix.pre_rope, row_bytes, &[rows, 512], dtype::BF16)?;
    let roped = join(prefix.map(|p| &p.roped), &suffix.roped, row_bytes, &[rows, 512], dtype::BF16)?;
    let dense = join(prefix.and_then(|p| p.dense.as_ref()), suffix.dense.as_ref().ok_or("Missing dense compressed rows")?,
        row_bytes, &[rows, 512], dtype::BF16)?;
    let width = PACKED_KV_BYTES_PER_TOKEN;
    let store = join(prefix.and_then(|p| p.store.as_ref()), suffix.store.as_ref().ok_or("Missing packed compressed rows")?,
        width, &[rows * width], dtype::U8)?;
    let mut positions = Vec::with_capacity(rows);
    if let Some(prefix) = prefix {
        positions.extend_from_slice(&prefix.positions);
    }
    positions.extend(suffix.positions);
    let mut entry = CompressedKv::new(suffix.source, suffix.ratio, pre_rope, roped, positions)?;
    entry.dense = Some(dense);
    entry.store = Some(store);
    Ok(entry)
}

/// One candidate-source layer's block selection for one forward.
///
/// `blocks[r][slot]` is a block id (ascending, `-1` pads) over the compressed
/// token stream; `block_size` is in **compressed** tokens
/// (`candidate_block_size_before_compress // ratio`, `index_attn.py` in
/// `_get_candidate_inputs`), and `valid_blocks[r]` is how many of them are real
/// (`candidate_blocks.py:12-73`).
pub struct CandidateBlocks {
    pub source: usize,
    pub ratio: usize,
    pub block_size: usize,
    /// `[s_q, candidate_topk_blocks]` i32, ascending, `-1` pads. The width is the
    /// topology's bound, never a literal: the prefill arms still publish a
    /// 2048-wide row (`model40::cand1_step`, the hard-coded budget the IMPL notes
    /// as a prefill finding), the decode i2 publishes `topo.candidate_topk_blocks`.
    pub blocks: Buffer,
    pub valid_blocks: Vec<i32>,
    /// The same count on the device: a candidate consumer's chain reads it as an
    /// input (mode 1), so the decode path never reads it back.
    pub valid_blocks_device: Buffer,
}

/// One index-source layer's per-query top-k selection for one forward.
///
/// The index top-k is shared the same way the KV is: `index_source_layer_ids`
/// names the producers and a consumer reuses the nearest one's selection
/// (`attn.py:573-578` reads `cross_layer_runtime.topk_indices`).
pub struct TopkRows {
    pub source: usize,
    /// `[s_q, 512]` i32, ascending, `-1` pads (`d41f_abi_indexer.h:131-137`).
    pub rows: Buffer,
}

/// One forward's shares, keyed by the nearest source. The source lists are held
/// here so the arms cannot invent a different mapping.
pub struct ShareCache {
    kv_sources: Vec<usize>,
    index_sources: Vec<usize>,
    kv: BTreeMap<usize, CompressedKv>,
    topk: BTreeMap<usize, TopkRows>,
    prefill_prefix: Option<BTreeMap<usize, CompressedKv>>,
    prefill_index_keys: BTreeMap<usize, (Buffer, Buffer)>,
    pub(crate) native_index_capacity: Option<usize>,
    pub(crate) native_index_pages: BTreeMap<usize, Buffer>,
    pub(crate) native_prefill_candidates_enabled: bool,
    pub(crate) native_prefill_direct_source: Option<usize>,
    pub(crate) native_prefill_candidates: Option<crate::model40::NativePrefillCandidates>,
    /// The number of real entries in a source's published selection: the
    /// reference's `topk_lens`, passed next to the indices
    /// (`index_attn.py:467`, `:494-503`, `:508-513`). A candidate consumer's row
    /// holds `compact_lens` real entries, so this cannot be re-derived from the
    /// KV page's extent.
    topk_valid: BTreeMap<usize, i32>,
    candidates: BTreeMap<usize, CandidateBlocks>,
}

impl ShareCache {
    pub fn new(kv_sources: Vec<usize>, index_sources: Vec<usize>) -> Self {
        Self {
            kv_sources,
            index_sources,
            kv: BTreeMap::new(),
            topk: BTreeMap::new(),
            prefill_prefix: None,
            prefill_index_keys: BTreeMap::new(),
            native_index_capacity: None,
            native_index_pages: BTreeMap::new(),
            native_prefill_candidates_enabled: false,
            native_prefill_direct_source: None,
            native_prefill_candidates: None,
            topk_valid: BTreeMap::new(),
            candidates: BTreeMap::new(),
        }
    }

    /// The nearest source at or before `layer`, if any.
    pub fn nearest_source(layer: usize, sources: &[usize]) -> Option<usize> {
        sources.iter().copied().filter(|source| *source <= layer).max()
    }

    pub fn kv_source_for(&self, layer: usize) -> Option<usize> {
        Self::nearest_source(layer, &self.kv_sources)
    }

    pub fn is_index_source(&self, layer: usize) -> bool {
        self.index_sources.contains(&layer)
    }

    pub fn index_source_for(&self, layer: usize) -> Option<usize> {
        Self::nearest_source(layer, &self.index_sources)
    }

    /// Starts one decode step.
    ///
    /// The lifetime comment above says the handoff is per forward. A greedy
    /// sequence is a chain of one-token forwards, so each step publishes its own
    /// selection and the consumers must read that step's rows, not the previous
    /// step's. Clearing keeps the publish-twice guard meaningful inside a step
    /// instead of turning it into a once-per-sequence limit; the source lists
    /// and the layer-to-source mapping stay.
    pub fn begin_step(&mut self) {
        self.kv.clear();
        self.topk.clear();
        self.topk_valid.clear();
        self.candidates.clear();
        self.native_prefill_candidates = None;
    }

    /// Preserve only the sources' KV between prompt blocks. The top-k and
    /// candidate rows belong to the current queries and are rebuilt each time.
    pub(crate) fn begin_prefill_chunk(&mut self) -> Result<(), String> {
        if self.prefill_prefix.as_ref().is_some_and(|previous| !previous.is_empty()) {
            return Err("Prefill chunk did not publish all previous compressed sources".into());
        }
        self.prefill_prefix = Some(std::mem::take(&mut self.kv));
        self.begin_step();
        Ok(())
    }

    /// The source's packed K and scale rows, once all current keys are present.
    pub(crate) fn prefill_index_keys(&self, source: usize, rows: usize) -> Option<(Buffer, Buffer)> {
        let (keys, scales) = self.prefill_index_keys.get(&source)?;
        (keys.shape == [rows, 64] && scales.shape == [rows])
            .then(|| (Buffer::borrowed(keys), Buffer::borrowed(scales)))
    }

    pub(crate) fn append_prefill_index_keys(
        &mut self,
        source: usize,
        first: usize,
        keys: Buffer,
        scales: Buffer,
    ) -> Result<(Buffer, Buffer), String> {
        if self.prefill_prefix.is_none() && self.native_index_capacity.is_none() {
            return Ok((keys, scales));
        }
        let new_rows = scales.shape.first().copied().ok_or("Indexer scales have no row axis")?;
        let rows = first + new_rows;
        if keys.dtype != dtype::U8 || scales.dtype != dtype::I32
            || keys.shape != [new_rows, 64] || scales.shape != [new_rows]
            || !keys.is_contiguous() || !scales.is_contiguous()
        {
            return Err("Compressed indexer keys have an invalid packed layout".into());
        }
        let prior = self.prefill_index_keys.get(&source);
        if prior.map_or(0, |(keys, _)| keys.shape[0]) != first {
            return Err(format!("Indexer source {source} has no retained prefix of {first} rows"));
        }
        let (mut full_keys, mut full_scales) = crate::allocpool::outside_slots(|| {
            (Buffer::zeros(&[rows, 64], dtype::U8), Buffer::zeros(&[rows], dtype::I32))
        });
        if let Some((old_keys, old_scales)) = prior {
            full_keys.copy_from(old_keys, 0, 0, first * 64)?;
            full_scales.copy_from(old_scales, 0, 0, first * 4)?;
        }
        full_keys.copy_from(&keys, 0, first * 64, new_rows * 64)?;
        full_scales.copy_from(&scales, 0, first * 4, new_rows * 4)?;
        let views = (Buffer::borrowed(&full_keys), Buffer::borrowed(&full_scales));
        self.prefill_index_keys.insert(source, (full_keys, full_scales));
        Ok(views)
    }

    /// Publishes one source's compressed KV. A second publish for the same source
    /// in the same forward is a bug, not a refresh.
    pub fn publish_kv(&mut self, entry: CompressedKv) -> Result<(), String> {
        if self.kv.contains_key(&entry.source) {
            return Err("kv cache: a source published twice in one forward".to_string());
        }
        let entry = if let Some(previous) = self.prefill_prefix.as_mut() {
            let prefix = previous.remove(&entry.source);
            append_prefill_kv(prefix.as_ref(), entry)?
        } else {
            entry
        };
        self.kv.insert(entry.source, entry);
        Ok(())
    }

    pub fn publish_topk(&mut self, entry: TopkRows) -> Result<(), String> {
        if self.topk.insert(entry.source, entry).is_some() {
            return Err("topk cache: a source published twice in one forward".to_string());
        }
        Ok(())
    }

    /// Publishes one source's selection **and** its real length.
    ///
    /// The length is the reference's `topk_lens`: for a dense source it is
    /// `min(klen, top_k)`, for a candidate consumer `min(compact_lens, top_k)`
    /// (`index_attn.py:467`, `:494-503`). The two differ at the 512-token
    /// blocker (512 vs 505), so the attention's extra length must come from the
    /// publisher rather than from the page extent.
    pub fn publish_topk_valid(&mut self, entry: TopkRows, valid: i32) -> Result<(), String> {
        let source = entry.source;
        if valid < 0 {
            return Err(format!("topk cache: source {source} published {valid} valid entries"));
        }
        self.publish_topk(entry)?;
        self.topk_valid.insert(source, valid);
        Ok(())
    }

    pub(crate) fn take_prefill_index_keys(&mut self) -> BTreeMap<usize, (Buffer, Buffer)> {
        std::mem::take(&mut self.prefill_index_keys)
    }

    /// The compressed KV `layer` must read.
    pub fn kv_for(&self, layer: usize) -> Result<&CompressedKv, String> {
        let source = self.kv_source_for(layer).ok_or_else(|| {
            format!("kv cache: layer {layer} has no kv source at or before it")
        })?;
        self.kv.get(&source).ok_or_else(|| {
            format!("kv cache: layer {layer} maps to source {source}, which has not published")
        })
    }

    /// Publishes one candidate source's block selection.
    pub fn publish_candidates(&mut self, entry: CandidateBlocks) -> Result<(), String> {
        if self.candidates.insert(entry.source, entry).is_some() {
            return Err("candidate cache: a source published twice in one forward".to_string());
        }
        Ok(())
    }

    /// The candidate blocks `layer`'s selection is restricted to. The candidate
    /// source is the nearest one at or before the layer (`cross_layer.py:56-63`
    /// applies to this map too; `shared_topology.layer_candidate_source_map`).
    pub fn candidates_for(&self, layer: usize) -> Result<&CandidateBlocks, String> {
        // The candidate map is sparse (`cross_layer.py:83`): only the layers that
        // publish appear, and a consumer takes the nearest published source at or
        // before it. Using the index-source list here would pick the consumer
        // itself for candidate-source layers like 24, which is not a publisher.
        let source = self
            .candidates
            .keys()
            .copied()
            .filter(|source| *source <= layer)
            .max()
            .ok_or_else(|| format!("candidate cache: layer {layer} has no candidate source"))?;
        self.candidates.get(&source).ok_or_else(|| {
            format!("candidate cache: layer {layer} maps to source {source}, which has not published")
        })
    }

    /// The top-k `layer` must read.
    pub fn topk_for(&self, layer: usize) -> Result<&TopkRows, String> {
        let source = self.index_source_for(layer).ok_or_else(|| {
            format!("topk cache: layer {layer} has no index source at or before it")
        })?;
        self.topk.get(&source).ok_or_else(|| {
            format!("topk cache: layer {layer} maps to source {source}, which has not published")
        })
    }

    /// How many entries of the selection `layer` reads are real (the reference's
    /// `topk_lens`, `index_attn.py:467`, `:494-503`).
    ///
    /// Resolved through the same nearest-index-source mapping as [`Self::topk_for`],
    /// so a consumer layer and the selection it reads cannot disagree about which
    /// source's length applies. There is no fallback: a selection published
    /// without its length is an incomplete handoff, not a value to re-derive from
    /// the KV page.
    pub fn topk_valid_for(&self, layer: usize) -> Result<i32, String> {
        let source = self.index_source_for(layer).ok_or_else(|| {
            format!("topk cache: layer {layer} has no index source at or before it")
        })?;
        self.topk_valid.get(&source).copied().ok_or_else(|| {
            format!("topk cache: source {source} published a selection without its valid count")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds41f_sys::abi::dtype;

    fn rows(total: usize) -> Buffer {
        Buffer::zeros(&[total, 512], dtype::BF16)
    }

    #[test]
    fn the_key_is_the_nearest_source_at_or_before_the_layer() {
        let cache = ShareCache::new(vec![2, 8, 14, 20], vec![2, 8, 14, 20, 24, 28, 32, 36]);
        assert_eq!(cache.kv_source_for(1), None);
        assert_eq!(cache.kv_source_for(2), Some(2));
        assert_eq!(cache.kv_source_for(7), Some(2));
        assert_eq!(cache.kv_source_for(8), Some(8));
        assert_eq!(cache.kv_source_for(19), Some(14));
        assert_eq!(cache.kv_source_for(39), Some(20));
        assert_eq!(cache.index_source_for(7), Some(2));
        assert_eq!(cache.index_source_for(23), Some(20));
        assert_eq!(cache.index_source_for(26), Some(24));
        assert_eq!(cache.index_source_for(39), Some(36));
    }

    #[test]
    fn a_consumer_reads_the_source_it_maps_to_and_a_wrong_key_misses() {
        let mut cache = ShareCache::new(vec![2, 8], vec![2, 8]);
        cache
            .publish_kv(CompressedKv::new(2, 2, rows(2), rows(2), vec![0, 2]).expect("kv 2"))
            .expect("publish 2");
        cache
            .publish_kv(CompressedKv::new(8, 2, rows(2), rows(2), vec![0, 2]).expect("kv 8"))
            .expect("publish 8");
        assert_eq!(cache.kv_for(7).expect("layer 7").source, 2);
        assert_eq!(cache.kv_for(9).expect("layer 9").source, 8);
        // The negative: a layer before the source that produced a value cannot
        // read it, and asking for a source that never published is an error.
        assert!(cache.kv_for(1).is_err());
        assert!(cache.publish_kv(CompressedKv::new(2, 2, rows(2), rows(2), vec![0, 2]).unwrap()).is_err());
        // A row/position mismatch is refused at construction.
        assert!(CompressedKv::new(2, 2, rows(2), rows(2), vec![0]).is_err());
    }

    #[test]
    fn a_new_decode_step_republishes_its_selection() {
        // A decode sequence is a chain of one-token forwards: the publish-twice
        // guard is per step, and the previous step's rows must not survive into
        // the next one (a consumer would read a stale selection).
        let mut cache = ShareCache::new(vec![2], vec![2]);
        let make = || TopkRows { source: 2, rows: Buffer::zeros(&[1, 512], dtype::I32) };
        cache.publish_topk(make()).expect("first step publishes");
        assert!(cache.publish_topk(make()).is_err(), "one publish per step");
        assert!(cache.topk_for(2).is_ok());
        cache.begin_step();
        assert!(cache.topk_for(2).is_err(), "the previous step's selection is gone");
        cache.publish_topk(make()).expect("second step republishes");
        assert!(cache.topk_for(3).is_ok());
    }

    /// The selection's real length travels with it and is resolved through the
    /// same nearest-source map as the rows: a candidate consumer's row holds
    /// `compact_lens` entries, which the page extent cannot tell (the reference
    /// passes the same number as `topk_lens`, `index_attn.py:467`, `:494-503`).
    #[test]
    fn the_selection_length_travels_with_its_publisher() {
        let mut cache = ShareCache::new(vec![2, 8, 14, 20], vec![2, 8, 14, 20, 24, 28, 32, 36]);
        let make = |source: usize| TopkRows {
            source,
            rows: Buffer::zeros(&[1, 512], dtype::I32),
        };
        // A dense source: every entry it can name is real.
        cache.publish_topk_valid(make(20), 512).expect("dense publish");
        // A candidate consumer: 505 candidates at the 512-token blocker.
        cache.publish_topk_valid(make(24), 505).expect("candidate publish");
        assert_eq!(cache.topk_valid_for(20).expect("layer 20"), 512);
        assert_eq!(cache.topk_valid_for(23).expect("layer 23 reads 20"), 512);
        assert_eq!(cache.topk_valid_for(24).expect("layer 24"), 505);
        assert_eq!(cache.topk_valid_for(27).expect("layer 27 reads 24"), 505);
        // A negative count is rejected before the rows change, and one publish
        // per source per step still holds.
        assert!(cache.publish_topk_valid(make(28), -1).is_err());
        assert!(cache.topk_for(28).is_err(), "a rejected publish writes nothing");
        assert!(cache.publish_topk_valid(make(20), 1).is_err(), "the rows already published");
        cache.begin_step();
        assert!(cache.topk_valid_for(23).is_err(), "the previous step's length is gone");
    }
}
