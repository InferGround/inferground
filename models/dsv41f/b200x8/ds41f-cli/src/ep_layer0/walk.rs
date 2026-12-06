//! The four-layer walk: a consumer layer through the EP path -- the four-layer walk.
//!
//! Stages 3.1 and 3.2 each ran **one** layer, so neither exercised the thing
//! that makes this model a model: a layer whose KV operand is not its own. The
//! checkpoint's own config names the layers that own a compressor
//! (`kv_source_layer_ids` = `[2, 8, 14, 20]`, `compress_ratios` 2 at each) and
//! the layers that read one (`consumer_layers`: `compress_ratios >= 1` and not
//! a source). Text layer 3 is the first consumer, its source is the nearest
//! source at or before it -- layer 2 -- and the only way to have layer 2's rows
//! is to run layers 0, 1 and 2 first.
//!
//! So this module walks layers 0..3 twice over the same fixture: once with the
//! single-rank path of the layer-0 exercise (attention per source block, the O0 MoE order,
//! no transport) and once through the EP path (dispatch, per-rank grouped expert
//! stage, combine), and compares them **per layer** so a divergence can be
//! attributed to a layer instead of to the walk.
//!
//! The cross-layer cache, and which shape the reference has
//! --------------------------------------------------------
//! The reference driver (`model40::walk_model`) carries one `ShareCache` for a
//! whole forward, keyed by the **source layer**: a producer publishes under its
//! own layer id, and a consumer reads the nearest source at or before it
//! (`kvshare::ShareCache::nearest_source`, mirroring `cross_layer.py:56-63`).
//! That is correct for the reference because the reference process *is* one
//! rank holding the whole sequence.
//!
//! At EP8 the row set is no longer one rank's: attention is data parallel, so
//! rank `r`'s layer-2 compressor runs on rank `r`'s token block and its
//! compressed positions start at 0 **inside that block**. The rows a consumer
//! needs are therefore exactly the rows its own rank produced. The delivered
//! cache here is **rank-sharded**: the entry key is `(source layer, producer
//! rank)`, a producer writes only its own key, and a consumer's lookup names
//! its own rank. It is not replicated: the eight shards hold different rows,
//! and the test that proves it also proves a wrong-key read is detectable.
//!
//! Physically the shards live in one map, because this host exercise runs the
//! eight rank threads in one process (the same way the transport maps eight
//! segments into one process). The key carries the rank, so a rank reading
//! another rank's cache is a *different key*, not the same address -- which is
//! also what makes the defect expressible: `CacheRule::NeighbourShard` reads the
//! sibling's key and gets real, in-range, plausible rows.
//!
//! The four layers
//! ---------------
//! * **0** -- plain: attention, gate, routed mixture through the EP path, tail.
//!   The single-rank layer 0 is the stage-3.1 path unchanged, so its digest is
//!   still the pinned one (a test asserts the walk's layer 0 reproduces it).
//! * **1** -- the Engram layer of the layer-1 exercise: the same body plus the hook. The
//!   walk feeds it layer 0's output instead of the model input, so its bytes are
//!   *not* the layer-1 exercise's pinned figure; that exercise's own entry points are untouched
//!   and still run on the model input.
//! * **2** -- the first producer: the ratio-2 compressor of the checkpoint
//!   (`attn.compressor.{wgate,wkv,norm}`), run through the **delivered** entries
//!   (`d41f_compress_and_update_state_prefill` in the four 128-wide slices with a
//!   per-slice state slot, then the norm + compress-RoPE tail), and the indexer,
//!   whose `k_proj` reads the compressor's own post-norm, pre-RoPE rows and whose
//!   selection is published as the segment's top-k. Both publish into the cache.
//! * **3** -- the first consumer: its attention operand is
//!   `[SWA state prefix; its own sliding window; layer 2's compressed rows]`,
//!   built by the reference's own `model40::packed_attention_inputs` so the order
//!   and the index shift (`+ prefix + n`, every SWA row) are the reference's, not
//!   restated here.
//!
//! What the widths are, and the one place they do not reach
//! -------------------------------------------------------
//! The fixture is the layer-0 exercise's: `hidden` 64, `inter` 16, the real expert geometry
//! (384 routed, top-k 6, EP8 => 48 per rank) and the real compressed width 512
//! (`kv_lora_rank` 448 + `qk_rope_head_dim` 64), because the compress entry bakes
//! `DIM = 128` and the model's projection is four slices of it. The consumer's
//! KV operand is therefore 512 wide per row, exactly as in the model.
//!
//! The one tensor the reduced fixture cannot take from the checkpoint is the
//! consumer's **query**: the model's is 512 wide (it reads the 512-wide rows
//! directly), while the fixture's reduced attention width is `hidden`. Layer 3
//! therefore reads the same 512-wide rows through one declared projection
//! (`attn.wq_a` at `[512, hidden]`) and writes the attention result back with
//! `attn.wo_a` at `[hidden, 512]`. Those two are fixture tensors at the
//! checkpoint's reduced widths, stated here rather than implied, and the
//! equality this module claims is about **which rows, from which rank, in which
//! order** -- the same claim the layer-0 exercise makes about its reduced attention.
//!
//! Which implementation each test compares
//! ---------------------------------------
//! Three implementations exist in this tree; every test names its two sides.
//!
//! | # | Test | Left | Right |
//! | - | -- | -- | -- |
//! | 1 | `the_four_layer_walk_matches_the_single_rank_walk_layer_by_layer` | EP walk | single-rank walk, per layer |
//! | 2 | `the_walks_moe_matches_the_stage_2_1_reference_at_every_layer` | EP walk's MoE per layer | `moe_reference` |
//! | 3 | `the_consumer_reads_the_shard_its_own_rank_produced` | what consumer rank r read | what producer rank r published |
//! | 4 | `the_eight_shards_hold_different_rows` | the eight shards | each other |
//! | 5 | `a_rank_reading_another_ranks_shard_breaks_the_equality_and_restoring_heals_it` | EP walk with `CacheRule::NeighbourShard` | single-rank walk |
//! | 6 | `a_consumer_reading_a_previous_forwards_cache_breaks_the_equality_and_restoring_heals_it` | EP walk on input B reading input A's cache | single-rank walk on input B |
//! | 7 | `the_walks_layer_zero_is_the_pinned_layer_zero` | the walk's layer 0 | the stage-3.1 pinned digest |
//! | 8 | `one_rank_makes_the_walk_bitwise_identical` | EP walk at 1 rank | single-rank walk at 1 rank |
//! | 9 | `the_published_rows_carry_the_norm_and_the_rope_window_the_checkpoint_specifies` | the published bytes | a hand RMSNorm and the 448/64 rope window |
//! | 10 | `the_pinned_topology_is_the_checkpoints` | the constants here | the pinned `config.json` fixture |
//! | 11 | `the_walk_is_deterministic` | the walk, twice | itself |
//! | 12 | `the_layer_boundary_is_what_lets_the_chained_walk_hold_the_tolerance` | f32 chaining | the bf16 boundary the driver uses |
//!
//! Pair 1 is toleranced because the EP path re-associates the routed sum (rank
//! partials then rank order, versus per-expert ascending). Pair 2 adds the third
//! party: `moe_reference` is the host reference's independent order (slot order). Pair 9's
//! hand RMSNorm is the third party for the producer's bytes.
//!
//! Tolerance
//! ---------
//! The host reference's tolerances, reused rather than redefined: `IDENTITY_ABS_TOL` (1e-6) plus
//! `IDENTITY_REL_TOL` (1e-6) against `max(|got|, |want|)`.
//!
//! Not covered, stated rather than implied
//! --------------------------------------
//! * Layers 4..39, the MTP blocks, the visual tower, layer 14's forward,
//!   performance. This is layers 0..3 on the host transport.
//! * The indexer's **truncation**: at these lengths a rank's compressed stream is
//!   at most 8 rows and `index_topk` is 512, so the selection returns every
//!   causally visible row. The producer/consumer handoff of the top-k is
//!   exercised; the ranking that discards rows is not (it needs a block longer
//!   than 1024 tokens).
//! * The reference driver passes one end bound for the whole sequence
//!   (`model40::indexer_select_call` sets `end = s_kv` for every query). This
//!   walk passes the causal bound instead, because the consumer's mask **is** the
//!   selected index list; a test asserts no selected row is in the future.

// The walk's facts are its record, not a control path: the forward fills them in
// and the exercise's checks (and the `--walk` report) read them back, so in a
// build where the checks are compiled out the fields are written and never read.
// The same statement the Engram layer's facts carry.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use ds41f_sys::abi::dtype;
use serde_json::json;

use crate::kvshare::{CompressedKv, ShareCache, TopkRows};
use crate::layer0::{self, Buffer, Geo, RopeConfig};
use crate::model40::{
    compressor_prefill_call_with_state, compressor_rows, packed_attention_inputs, indexer_pack,
    indexer_rope_cache, indexer_select_call, COMPRESS_WIDTH,
};

use super::*;

// ---------------------------------------------------------------------------
// the checkpoint's topology, and the reduced geometry that carries it
// ---------------------------------------------------------------------------

/// `text_config.kv_source_layer_ids`: the layers that own a compressor.
pub const KV_SOURCE_LAYERS: [usize; 4] = [2, 8, 14, 20];
/// `text_config.index_source_layer_ids`: the layers that own an indexer.
pub const INDEX_SOURCE_LAYERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
/// `text_config.compress_ratios[0..4]`. A ratio of 2 runs the compress entry; 0
/// and 1 do not (`compress.py:90-93`).
pub const COMPRESS_RATIOS: [usize; 4] = [0, 0, 2, 2];
/// The layers this walk runs.
pub const WALK_LAYERS: usize = 4;

/// `text_config.rope_theta` and its YaRN block, `rms_norm_eps` and
/// `sliding_window`, pinned from the checkpoint config by
/// `the_pinned_topology_is_the_checkpoints`.
pub const ROPE_THETA: f32 = 10_000.0;
/// `text_config.compress_rope_theta`: the base a layer with packed heads builds its
/// rope at (`mla_attn.py:275-280`), pinned with the rest of the checkpoint config.
pub const COMPRESS_ROPE_THETA: f32 = 160_000.0;
pub const ROPE_FACTOR: f32 = 16.0;
pub const ROPE_BETA_FAST: f32 = 32.0;
pub const ROPE_BETA_SLOW: f32 = 1.0;
pub const ROPE_ORIG_MAX: f32 = 65_536.0;
pub const SLIDING_WINDOW: usize = 128;
pub const RMS_EPS: f32 = 1e-20;
/// `index_topk`: the per-query top-k of the sparse indexer (`mla_attn.py:111`).
/// One declaration for the whole crate: the packed attention's index width and
/// the walk's selection width must be the same number.
pub const INDEX_TOP_K: usize = crate::model40::INDEX_TOP_K;
/// Heads the indexer's q and k carry (`index_n_heads`, baked into the entry).
pub const INDEX_HEADS: usize = 32;
/// The indexer's per-head width (`index_head_dim`, baked into the entry).
pub const INDEX_HEAD_DIM: usize = 128;

/// What a text layer is, for this walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Attention and the routed mixture only.
    Plain,
    /// A KV source with a compressor: publishes its compressed rows and top-k.
    Producer,
    /// A compressed-KV consumer: its attention reads its source's rows.
    Consumer,
}

/// The role of `layer`, from the checkpoint's own lists.
pub fn role(layer: usize) -> Role {
    if KV_SOURCE_LAYERS.contains(&layer) && compress_ratio(layer) >= 2 {
        Role::Producer
    } else if compress_ratio(layer) >= 1 && !KV_SOURCE_LAYERS.contains(&layer) {
        Role::Consumer
    } else {
        Role::Plain
    }
}

/// `compress_ratios[layer]`, or 0 outside the walk.
pub fn compress_ratio(layer: usize) -> usize {
    COMPRESS_RATIOS.get(layer).copied().unwrap_or(0)
}

/// The KV source a consumer reads: the nearest source at or before it. This is
/// the reference's own resolution (`kvshare::ShareCache::nearest_source`,
/// `cross_layer.py:56-63`), not a second expression of it.
pub fn kv_source_of(layer: usize) -> Option<usize> {
    ShareCache::nearest_source(layer, &KV_SOURCE_LAYERS)
}

/// The index source a consumer reads its top-k from.
pub fn index_source_of(layer: usize) -> Option<usize> {
    ShareCache::nearest_source(layer, &INDEX_SOURCE_LAYERS)
}

/// The reduced `Geo` the delivered entries take: the fixture's widths, the
/// checkpoint's rope, epsilon, window and expert geometry.
pub fn fixture_geo(shape: &Shape) -> Geo {
    Geo {
        hidden: shape.hidden,
        // The fixture's own attention is four heads of `hidden / 4`; `head_dim`
        // below is the *compressed* KV width the entries read, which is the
        // checkpoint's (512 = 448 + 64) and not reduced.
        heads: 4,
        head_dim: COMPRESS_WIDTH,
        rope_dim: 64,
        q_lora: shape.hidden,
        o_lora: shape.inter,
        o_groups: 1,
        moe_inter: shape.inter,
        n_routed: shape.n_routed,
        topk: shape.topk,
        m: 1,
        shared_experts: 1,
        vocab: 32,
        window: SLIDING_WINDOW,
        routed_scale: ROUTED_SCALE,
        eps: RMS_EPS,
        // The fixture walks the four-layer table it declares, with no DFlash
        // layers; the decode state boundary needs these only on a decode run.
        layers: COMPRESS_RATIOS.len(),
        nextn: 0,
        compress_ratios: COMPRESS_RATIOS.to_vec(),
        rope: RopeConfig {
            theta: ROPE_THETA,
            compress_theta: COMPRESS_ROPE_THETA,
            factor: ROPE_FACTOR,
            beta_fast: ROPE_BETA_FAST,
            beta_slow: ROPE_BETA_SLOW,
            orig_max: ROPE_ORIG_MAX,
            scaled: true,
        },
    }
}

// ---------------------------------------------------------------------------
// the fixture's cross-layer tensors
// ---------------------------------------------------------------------------

/// Layer 2's compressor and indexer weights, at the checkpoint's tensor names.
///
/// Shapes follow the checkpoint; only the *input* width is reduced (`hidden`):
/// `compressor.wkv`/`wgate` map `hidden` to 512, the indexer's `wk` maps the
/// 512-wide compressed latent to its 128-wide key, and `wq_b` / `weights_proj`
/// map `hidden` to the geometry the entry bakes.
pub struct ProducerW {
    /// `[512, hidden]`, `PackedWkv.Gate`.
    pub wgate: Vec<f32>,
    /// `[512, hidden]`, `PackedWkv.A`.
    pub wkv: Vec<f32>,
    /// `[512]`, the compressor's own norm (`compress.py:121-125`).
    pub norm: Vec<f32>,
    /// `[128, 512]`, the indexer's k projection off the compressed latent.
    pub idx_wk: Vec<f32>,
    /// `[128]`, the indexer's k norm (`mla_attn.py:143-147`).
    pub idx_k_norm: Vec<f32>,
    /// `[32 * 128, hidden]`, the indexer's own query projection.
    pub idx_qb: Vec<f32>,
    /// `[32, hidden]`, `weights_proj` (`mla_attn.py:131-136`).
    pub idx_wproj: Vec<f32>,
}

/// Layer 3's own KV store and the reduced read-back maps.
pub struct ConsumerW {
    /// `[512, hidden]`, the layer's own `attn.wkv` store (the SWA rows).
    pub wkv: Vec<f32>,
    /// `[512]`, `attn.kv_norm.weight`.
    pub kv_norm: Vec<f32>,
    /// `[512, hidden]`, the query map (see the module docs: the one width bridge).
    pub wq: Vec<f32>,
    /// `[hidden, 512]`, the attention output map.
    pub wo: Vec<f32>,
}

/// One rank's cross-layer tensors, as its shard plan named them.
pub enum OwnedCross {
    Producer(ProducerW),
    Consumer(ConsumerW),
}

impl OwnedCross {
    pub fn producer(&self) -> Option<&ProducerW> {
        match self {
            Self::Producer(value) => Some(value),
            Self::Consumer(_) => None,
        }
    }

    pub fn consumer(&self) -> Option<&ConsumerW> {
        match self {
            Self::Consumer(value) => Some(value),
            Self::Producer(_) => None,
        }
    }
}

/// Every cross-layer tensor of the walk, plus the second forward's input.
pub struct CrossTensors {
    pub producer: ProducerW,
    pub consumer: ConsumerW,
    /// A second, deterministic forward input. The stale-cache red proof runs the
    /// walk on it and hands the consumer the previous forward's cache; the rows
    /// then have the right shape and the wrong tokens.
    pub stale_x: Vec<f32>,
}

impl CrossTensors {
    /// Generated after layer 1's streams, so no layer-0/1 byte moves.
    pub(super) fn generate(shape: &Shape, rng: &mut Lcg) -> Self {
        let h = shape.hidden;
        let dim = COMPRESS_WIDTH;
        let inv_h = 1.0 / (h as f32).sqrt();
        let producer = ProducerW {
            wgate: rng.vector(dim * h, 0.9 * inv_h),
            wkv: rng.vector(dim * h, 0.9 * inv_h),
            norm: rng.vector(dim, 0.15).iter().map(|v| bf16_round(1.0 + *v)).collect(),
            idx_wk: rng.vector(INDEX_HEAD_DIM * dim, 1.0 / (dim as f32).sqrt()),
            idx_k_norm: rng
                .vector(INDEX_HEAD_DIM, 0.15)
                .iter()
                .map(|v| bf16_round(1.0 + *v))
                .collect(),
            idx_qb: rng.vector(INDEX_HEADS * INDEX_HEAD_DIM * h, 0.9 * inv_h),
            idx_wproj: rng.vector(INDEX_HEADS * h, 0.9 * inv_h),
        };
        let consumer = ConsumerW {
            wkv: rng.vector(dim * h, 0.9 * inv_h),
            kv_norm: rng.vector(dim, 0.15).iter().map(|v| bf16_round(1.0 + *v)).collect(),
            wq: rng.vector(dim * h, 0.9 * inv_h),
            wo: rng.vector(h * dim, 1.4 / (dim as f32).sqrt()),
        };
        let mut stale_x = rng.vector(shape.tokens() * h, 1.5);
        // bf16-representable, like every other fixture value, so the two paths
        // read the same bytes without a rounding difference of their own.
        for value in stale_x.iter_mut() {
            *value = bf16_round(*value);
        }
        CrossTensors { producer, consumer, stale_x }
    }

    /// The tensors of the two cross-layer layers, in the checkpoint's names.
    pub(super) fn push_tensors(&self, out: &mut Vec<FixtureTensor>, shape: &Shape) {
        let h = shape.hidden;
        let dim = COMPRESS_WIDTH;
        let p = &self.producer;
        push_bf16(out, "layers.2.attn.compressor.wgate.weight".into(), vec![dim, h], &p.wgate);
        push_bf16(out, "layers.2.attn.compressor.wkv.weight".into(), vec![dim, h], &p.wkv);
        push_bf16(out, "layers.2.attn.compressor.norm.weight".into(), vec![dim], &p.norm);
        push_bf16(
            out,
            "layers.2.attn.indexer.wk.weight".into(),
            vec![INDEX_HEAD_DIM, dim],
            &p.idx_wk,
        );
        push_bf16(
            out,
            "layers.2.attn.indexer.k_norm.weight".into(),
            vec![INDEX_HEAD_DIM],
            &p.idx_k_norm,
        );
        push_bf16(
            out,
            "layers.2.attn.indexer.wq_b.weight".into(),
            vec![INDEX_HEADS * INDEX_HEAD_DIM, h],
            &p.idx_qb,
        );
        push_bf16(
            out,
            "layers.2.attn.indexer.weights_proj.weight".into(),
            vec![INDEX_HEADS, h],
            &p.idx_wproj,
        );
        let c = &self.consumer;
        push_bf16(out, "layers.3.attn.wkv.weight".into(), vec![dim, h], &c.wkv);
        push_bf16(out, "layers.3.attn.kv_norm.weight".into(), vec![dim], &c.kv_norm);
        push_bf16(out, "layers.3.attn.wq_a.weight".into(), vec![dim, h], &c.wq);
        push_bf16(out, "layers.3.attn.wo_a.weight".into(), vec![h, dim], &c.wo);
    }
}

// ---------------------------------------------------------------------------
// the cache: one shard per (source layer, producer rank)
// ---------------------------------------------------------------------------

/// One producer's published rows, as the cache holds them.
#[derive(Clone, Debug)]
pub struct CrossLayerEntry {
    /// The producing layer (`kv_source_layer_ids`).
    pub source: usize,
    /// The rank whose token block produced them.
    pub producer_rank: usize,
    /// `compress_ratios[source]`.
    pub ratio: usize,
    /// The token block's length, i.e. what the top-k rows are per query.
    pub tokens: usize,
    /// `[rows]`, the compressed position each row stands for (`k * ratio`,
    /// block-local, exactly as the reference's compressor publishes them).
    pub positions: Vec<i32>,
    /// `[rows, 512]` bf16, post-norm, pre-RoPE: the indexer's k operand.
    pub pre_rope: Vec<u8>,
    /// `[rows, 512]` bf16, post compress-RoPE: the consumer's attention operand.
    pub roped: Vec<u8>,
    /// `[tokens, index_topk]` i32, the source's selection, `-1` pads.
    pub topk: Vec<u8>,
}

impl CrossLayerEntry {
    pub fn rows(&self) -> usize {
        self.positions.len()
    }

    pub fn pre_rope_sha(&self) -> String {
        sha256_hex(&self.pre_rope)
    }

    pub fn roped_sha(&self) -> String {
        sha256_hex(&self.roped)
    }

    pub fn topk_sha(&self) -> String {
        sha256_hex(&self.topk)
    }

    /// The selected compressed row ids of one query, pads excluded.
    pub fn selected_of(&self, query: usize) -> Vec<i32> {
        let row = &self.topk[query * INDEX_TOP_K * 4..(query + 1) * INDEX_TOP_K * 4];
        row.chunks_exact(4)
            .map(|at| i32::from_le_bytes([at[0], at[1], at[2], at[3]]))
            .filter(|at| *at >= 0)
            .collect()
    }
}

/// A cache over `(source layer, producer rank)`.
///
/// One entry per key, published once per forward (the reference refuses a second
/// publish for the same source: `ShareCache::publish_kv`). The rank axis is what
/// makes it correct at EP8; see the module docs.
#[derive(Clone)]
pub struct CrossLayerCache {
    ranks: usize,
    entries: BTreeMap<(usize, usize), Arc<CrossLayerEntry>>,
}

impl CrossLayerCache {
    pub fn new(ranks: usize) -> Self {
        Self { ranks, entries: BTreeMap::new() }
    }

    pub fn ranks(&self) -> usize {
        self.ranks
    }

    /// Publishes one rank's shard. A second publish for the same key is a bug,
    /// not a refresh -- the same rule the reference applies per source.
    pub fn publish(&mut self, entry: CrossLayerEntry) -> Result<(), String> {
        if entry.producer_rank >= self.ranks {
            return Err(format!(
                "kv cache: rank {} published into a {}-rank cache",
                entry.producer_rank, self.ranks
            ));
        }
        let key = (entry.source, entry.producer_rank);
        if self.entries.insert(key, Arc::new(entry)).is_some() {
            return Err(format!(
                "kv cache: source {} rank {} published twice in one forward",
                key.0, key.1
            ));
        }
        Ok(())
    }

    pub fn keys(&self) -> Vec<(usize, usize)> {
        self.entries.keys().copied().collect()
    }

    pub fn get(&self, source: usize, producer_rank: usize) -> Option<&Arc<CrossLayerEntry>> {
        self.entries.get(&(source, producer_rank))
    }

    /// The shard `reader_rank` reads for `source`, and which rank produced it.
    ///
    /// The delivered rule names the reader's own rank. The fault rule names
    /// another shard; that is how the red proof reads real, in-range rows that
    /// another rank produced.
    pub fn read(
        &self,
        source: usize,
        reader_rank: usize,
        rule: CacheRule,
    ) -> Result<(usize, &Arc<CrossLayerEntry>), String> {
        let producer = match rule {
            CacheRule::OwnerShard => reader_rank,
            CacheRule::NeighbourShard(shift) => (reader_rank + shift) % self.ranks,
        };
        let entry = self.entries.get(&(source, producer)).ok_or_else(|| {
            format!(
                "kv cache: source {source} for rank {reader_rank} maps to shard ({source}, \
                 {producer}), which has not published; published keys {:?}",
                self.keys()
            )
        })?;
        Ok((producer, entry))
    }
}

/// Which shard a consumer reads. A value the caller passes, not an ambient
/// switch: the delivered rule is `CacheRule::OwnerShard`, and the red proof
/// passes the other one on the same code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheRule {
    /// Rank `r` reads the shard rank `r` produced.
    OwnerShard,
    /// Rank `r` reads rank `(r + shift) % ranks`'s shard: real rows, wrong
    /// tokens. The wrong-rank defect the Engram remap also had to exclude.
    NeighbourShard(usize),
}

/// What one rank's producer stage did.
#[derive(Clone, Debug)]
pub struct ProduceFacts {
    pub rank: usize,
    pub source: usize,
    pub tokens: usize,
    pub rows: usize,
    /// `ceil(tokens / ratio)`; the row count the compressor must publish.
    pub expected_rows: usize,
    pub positions: Vec<i32>,
    pub pre_rope_sha: String,
    pub roped_sha: String,
    pub topk_sha: String,
    pub selected: usize,
    /// The bytes, for the driver to insert under `(source, rank)`.
    pub entry: CrossLayerEntry,
}

/// What one rank's consumer stage read, and how far the read moved the layer.
#[derive(Clone, Debug)]
pub struct ConsumeFacts {
    pub rank: usize,
    pub source: usize,
    /// The rank that wrote the shard, as the cache records it.
    pub producer_rank: usize,
    pub rule: CacheRule,
    pub rows: usize,
    pub roped_sha: String,
    pub topk_sha: String,
    /// Selected compressed rows across all queries (pads excluded).
    pub selected: usize,
    /// Selected rows that are in the future of their query. Must be 0.
    pub future_rows: usize,
    /// The KV operand the reference's builder handed the attention.
    pub kv_rows: usize,
    pub index_cols: usize,
}

// ---------------------------------------------------------------------------
// the producer: projections -> delivered compress entry -> norm/rope -> publish
// ---------------------------------------------------------------------------

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for value in values {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// The layer boundary, as the delivered driver has it: the residual stream is
/// bf16 (`model40`'s boundary tap is a bf16 buffer and `weights.py` stores the
/// trunk in bf16), so each layer's f32 output is rounded once on the way to the
/// next layer. The walk's two paths both do it, which is what makes a chained
/// comparison a comparison of the *layers* rather than of their arithmetic
/// noise: a 1e-6 f32 difference is below the boundary's quantum and usually
/// disappears here.
fn boundary(values: &[f32]) -> Vec<f32> {
    values.iter().map(|value| bf16_round(*value)).collect()
}

fn bf16_round_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for value in values {
        out.extend_from_slice(&f32_to_bf16(*value).to_le_bytes());
    }
    out
}

/// One token block through the producer stages: the compressor, its publish, and
/// the indexer's selection.
///
/// The rank's own block is the whole input: in the single-rank path the caller
/// passes block `r` and rank `r`, and in the EP path rank `r`'s thread passes its
/// own block. Same function, same arguments, so the two paths cannot produce
/// different rows for the same block.
pub fn produce(
    layer: usize,
    rank: usize,
    tokens: usize,
    attn_normed: &[f32],
    p: &ProducerW,
    shape: &Shape,
    geo: &Geo,
) -> Result<ProduceFacts, String> {
    let hidden = shape.hidden;
    let dim = COMPRESS_WIDTH;
    let source =
        kv_source_of(layer).ok_or_else(|| format!("producer layer {layer} has no KV source"))?;
    if attn_normed.len() != tokens * hidden {
        return Err(format!(
            "producer rank {rank}: {} values for {tokens} x {hidden}",
            attn_normed.len()
        ));
    }
    let ratio = compress_ratio(source);
    if ratio < 2 {
        return Err(format!("producer: source {source} has ratio {ratio}, expected >= 2"));
    }
    let total_c = tokens.div_ceil(ratio);

    // 1. `PackedWkv.Gate` / `PackedWkv.A`: two 512-wide projections of the normed
    //    hidden. The reference runs them as bf16 GEMMs and widens the result; this
    //    build has no bf16 GEMM (`d41f_gemm_nt_bf16` is vendor-only), so the same
    //    expression is evaluated here and rounded to bf16 -- the value the
    //    reference's GEMM writes.
    let mut score = Vec::with_capacity(tokens * dim);
    let mut latent = Vec::with_capacity(tokens * dim);
    for t in 0..tokens {
        let row = &attn_normed[t * hidden..(t + 1) * hidden];
        for d in 0..dim {
            score.push(bf16_round(dot(&p.wgate[d * hidden..(d + 1) * hidden], row)));
            latent.push(bf16_round(dot(&p.wkv[d * hidden..(d + 1) * hidden], row)));
        }
    }
    let score = Buffer::from_bytes(&[tokens, dim], dtype::F32, f32_bytes(&score));
    let latent = Buffer::from_bytes(&[tokens, dim], dtype::F32, f32_bytes(&latent));

    // 2. The compression itself: the delivered entry, four 128-wide slices with a
    //    per-slice state slot (`model40::compressor_prefill_call_with_state`). The
    //    ratio is the source layer's own, not a fixture-wide 2.
    let compressed =
        compressor_prefill_call_with_state(&score, &latent, tokens, total_c, ratio, false)?.0;

    // 3. The norm + compress-RoPE tail, shared with the delivered driver.
    let norm_bytes = bf16_round_bytes(&p.norm);
    let rows =
        compressor_rows(geo, total_c, ratio, &compressed, &norm_bytes, tokens.max(geo.rope_dim))?;
    let want_positions: Vec<i32> = (0..total_c).map(|k| (k * ratio) as i32).collect();
    if rows.total_c != total_c || rows.positions != want_positions {
        return Err(format!(
            "producer rank {rank}: {total_c} rows published with positions {:?}",
            rows.positions
        ));
    }

    // 4. The indexer: its k is projected off the compressor's post-norm, pre-RoPE
    //    rows (`mla_attn.py:137-147`), its q off the same normed hidden the
    //    attention uses, and its weights are `weights_proj` of that hidden.
    let pre = Buffer::from_bytes(&[total_c, dim], dtype::BF16, rows.pre_rope.clone());
    let (k_pack, k_sf) = indexer_key(&pre, p, total_c, &rows.positions, tokens, geo)?;
    let (q_pack, q_sf) = indexer_query(attn_normed, p, tokens, hidden, geo)?;
    let index_weights = indexer_weights(attn_normed, p, tokens, hidden)?;
    // The causal bound: compressed row `k` covers tokens `[k*ratio, (k+1)*ratio)`,
    // so it is visible to query `t` iff `k * ratio <= t`. The reference driver
    // passes `s_kv` for every query; here the selection *is* the mask.
    // A compressed row k is visible to query t only once k's window is COMPLETE, so the count of
    // visible rows is (t + 1) / ratio - not t / ratio + 1, which at even t (ratio 2) would admit row
    // t/2 whose window [t, t+1] still contains the future token t+1. The two expressions agree at odd
    // t and at ratio 1, which is why the off-by-one is invisible to a `k * ratio <= t` test: the row
    // it wrongly admits STARTS at t rather than ending before it.
    let ends: Vec<i32> = (0..tokens).map(|t| total_c.min((t + 1) / ratio) as i32).collect();
    let (indices, _scores) = indexer_select_call(
        &q_pack,
        &q_sf,
        &k_pack,
        &k_sf,
        &index_weights,
        tokens,
        total_c,
        INDEX_TOP_K,
        Some(&ends),
        None,
        None,
    )?;
    let topk = indices.read()?;

    let entry = CrossLayerEntry {
        source,
        producer_rank: rank,
        ratio,
        tokens,
        positions: rows.positions.clone(),
        pre_rope: rows.pre_rope,
        roped: rows.roped,
        topk,
    };
    let selected: usize = (0..tokens).map(|t| entry.selected_of(t).len()).sum();
    Ok(ProduceFacts {
        rank,
        source,
        tokens,
        rows: entry.rows(),
        expected_rows: total_c,
        positions: entry.positions.clone(),
        pre_rope_sha: entry.pre_rope_sha(),
        roped_sha: entry.roped_sha(),
        topk_sha: entry.topk_sha(),
        selected,
        entry,
    })
}

/// The indexer's `k`: `k_proj` off the compressed latent, then norm + rope + the
/// MXFP4 pack. `heads = 1` (`mla_attn.py:143-147`), norm on, rope on.
fn indexer_key(
    pre_rope: &Buffer,
    p: &ProducerW,
    total_c: usize,
    positions: &[i32],
    tokens: usize,
    geo: &Geo,
) -> Result<(Buffer, Buffer), String> {
    let dim = COMPRESS_WIDTH;
    let bytes = pre_rope.read()?;
    let mut k = Vec::with_capacity(total_c * INDEX_HEAD_DIM * 2);
    for t in 0..total_c {
        let row: Vec<f32> = (0..dim)
            .map(|d| {
                let at = (t * dim + d) * 2;
                bf16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
            })
            .collect();
        for o in 0..INDEX_HEAD_DIM {
            let value = dot(&p.idx_wk[o * dim..(o + 1) * dim], &row);
            k.extend_from_slice(&f32_to_bf16(value).to_le_bytes());
        }
    }
    let x = Buffer::from_bytes(&[total_c, 1, INDEX_HEAD_DIM], dtype::BF16, k);
    let norm = Buffer::from_bytes(&[INDEX_HEAD_DIM], dtype::BF16, bf16_round_bytes(&p.idx_k_norm));
    let mut pos_bytes = Vec::with_capacity(total_c * 4);
    for at in positions {
        pos_bytes.extend_from_slice(&at.to_le_bytes());
    }
    let pos = Buffer::from_bytes(&[total_c], dtype::I32, pos_bytes);
    // The compress rope (theta 160,000): the same table the rows themselves were
    // rotated with. `indexer_rope_cache` overrides the main theta.
    let cos_sin = rope_table(geo, tokens.max(1), true)?;
    let (packed, sf) = indexer_pack(&x, total_c, 1, Some(&norm), Some(&pos), Some(&cos_sin), geo, None)?;
    // Re-rank to the shapes the select entry takes: k is `[s_kv, 64]` and its
    // scale words one per row, while the pack writes per-(row, head) extents.
    Ok((
        Buffer::from_bytes(&[total_c, INDEX_HEAD_DIM / 2], dtype::U8, packed.read()?),
        Buffer::from_bytes(&[total_c], dtype::I32, sf.read()?),
    ))
}

/// The indexer's `q`: its own `wq_b` projection, no q norm, rope on.
fn indexer_query(
    attn_normed: &[f32],
    p: &ProducerW,
    tokens: usize,
    hidden: usize,
    geo: &Geo,
) -> Result<(Buffer, Buffer), String> {
    let width = INDEX_HEADS * INDEX_HEAD_DIM;
    let mut q = Vec::with_capacity(tokens * width * 2);
    for t in 0..tokens {
        let row = &attn_normed[t * hidden..(t + 1) * hidden];
        for o in 0..width {
            let value = dot(&p.idx_qb[o * hidden..(o + 1) * hidden], row);
            q.extend_from_slice(&f32_to_bf16(value).to_le_bytes());
        }
    }
    let x = Buffer::from_bytes(&[tokens, INDEX_HEADS, INDEX_HEAD_DIM], dtype::BF16, q);
    let mut pos_bytes = Vec::with_capacity(tokens * 4);
    for t in 0..tokens {
        pos_bytes.extend_from_slice(&(t as i32).to_le_bytes());
    }
    let pos = Buffer::from_bytes(&[tokens], dtype::I32, pos_bytes);
    let cos_sin = rope_table(geo, tokens.max(1), true)?;
    let (packed, sf) = indexer_pack(&x, tokens, INDEX_HEADS, None, Some(&pos), Some(&cos_sin), geo, None)?;
    // q stays three-dimensional `[n, 32, 64]`; its scale words are `[n, 32]`.
    Ok((
        Buffer::from_bytes(
            &[tokens, INDEX_HEADS, INDEX_HEAD_DIM / 2],
            dtype::U8,
            packed.read()?,
        ),
        Buffer::from_bytes(&[tokens, INDEX_HEADS], dtype::I32, sf.read()?),
    ))
}

/// `weights_proj`: a bias-free bf16 linear on the normed hidden.
fn indexer_weights(
    attn_normed: &[f32],
    p: &ProducerW,
    tokens: usize,
    hidden: usize,
) -> Result<Buffer, String> {
    let mut weights = Vec::with_capacity(tokens * INDEX_HEADS * 2);
    for t in 0..tokens {
        let row = &attn_normed[t * hidden..(t + 1) * hidden];
        for h in 0..INDEX_HEADS {
            let value = dot(&p.idx_wproj[h * hidden..(h + 1) * hidden], row);
            weights.extend_from_slice(&f32_to_bf16(value).to_le_bytes());
        }
    }
    Ok(Buffer::from_bytes(&[tokens, INDEX_HEADS], dtype::BF16, weights))
}

/// A rope table as the entries take it: `[rows, 64]` f32. `compress` selects the
/// compress theta (160,000) over the checkpoint's main one (10,000); the main branch is
/// layer 0's table, whose `compress_ratios[0] == 0` makes it the base variant.
fn rope_table(geo: &Geo, rows: usize, compress: bool) -> Result<Buffer, String> {
    let values = if compress {
        indexer_rope_cache(geo, rows)?
    } else {
        geo.rope_cache_rows(0, rows)?
    };
    Ok(Buffer::from_bytes(&[rows, geo.rope_dim], dtype::F32, f32_bytes(&values)))
}

// ---------------------------------------------------------------------------
// the consumer: its own window store, the cache read, the reference's operand
// ---------------------------------------------------------------------------

/// One token block through the consumer stage: the SWA state prefix, the layer's
/// own sliding window, its source's compressed rows, and the attention over them.
///
/// The operand is built by the reference's
/// `model40::packed_attention_inputs`, so "prefix first, window second,
/// compressed after, compressed indices shifted past every SWA row" is that
/// function's rule and not a second statement of it. This function adds the two
/// things the reduced fixture needs: the query map (the width bridge in the module
/// docs) and the attention arithmetic, a single-head dot-product attention over
/// the 512-wide rows.
#[allow(clippy::too_many_arguments)]
pub fn consumer_attention(
    layer: usize,
    rank: usize,
    tokens: usize,
    attn_normed: &[f32],
    c: &ConsumerW,
    shape: &Shape,
    geo: &Geo,
    cache: &CrossLayerCache,
    rule: CacheRule,
) -> Result<(Vec<f32>, ConsumeFacts), String> {
    let hidden = shape.hidden;
    let dim = COMPRESS_WIDTH;
    if attn_normed.len() != tokens * hidden {
        return Err(format!(
            "consumer rank {rank}: {} values for {tokens} x {hidden}",
            attn_normed.len()
        ));
    }
    let source = kv_source_of(layer)
        .ok_or_else(|| format!("consumer rank {rank}: layer {layer} has no KV source"))?;

    // 1. The layer's own KV store: `attn.wkv` -> `attn.kv_norm.weight` -> the
    //    main rope, at positions 0..tokens (the SWA rows the consumer keeps).
    let mut store = Vec::with_capacity(tokens * dim);
    for t in 0..tokens {
        let row = &attn_normed[t * hidden..(t + 1) * hidden];
        for d in 0..dim {
            store.push(bf16_round(dot(&c.wkv[d * hidden..(d + 1) * hidden], row)));
        }
    }
    let positions: Vec<i32> = (0..tokens as i32).collect();
    // The SWA rows take the layer's own embedding: a compressed layer has packed heads,
    // so `Geo::rope_cache_rows` builds them at the compress theta (160,000) on the
    // compressed layer's YaRN schedule (`mla_attn.py:275-280`). The compressed rows
    // take the same compress base through the compress tail; the bases agree because
    // both sides read the layer's own embedding rather than restating a theta.
    let main_rope = geo.rope_cache_rows(layer, tokens.max(1))?;
    let window = crate::model40::kv_norm_rope_bytes(
        geo,
        &bf16_round_bytes(&store),
        &main_rope,
        &bf16_round_bytes(&c.kv_norm),
        &positions,
        dim,
    )?;

    // 2. The cache read. `rule` decides which shard; the entry records which rank
    //    wrote it, so "what the consumer read" and "who produced it" are both
    //    facts of the run rather than an assumption.
    let (producer_rank, entry) = cache.read(source, rank, rule)?;
    if entry.tokens != tokens {
        return Err(format!(
            "consumer rank {rank}: source {source} rank {producer_rank} published {} tokens, this \
             rank has {tokens}",
            entry.tokens
        ));
    }
    let pre_rope = Buffer::from_bytes(&[entry.rows(), dim], dtype::BF16, entry.pre_rope.clone());
    let roped = Buffer::from_bytes(&[entry.rows(), dim], dtype::BF16, entry.roped.clone());
    let shared =
        CompressedKv::new(entry.source, entry.ratio, pre_rope, roped, entry.positions.clone())?;
    let topk = TopkRows {
        source: entry.source,
        rows: Buffer::from_bytes(&[tokens, INDEX_TOP_K], dtype::I32, entry.topk.clone()),
    };
    let window_rows = Buffer::from_bytes(&[tokens, dim], dtype::BF16, window);
    let (kv, indices, cols) = packed_attention_inputs(geo, tokens, &window_rows, &shared, &topk)?;
    let padded = layer0::indices_row_stride(cols) as usize;
    let index_bytes = indices.read()?;

    // 3. The query and the attention. One head over the 512-wide rows: the same
    //    dot product the model's MLA takes, at the fixture's one-head reduction.
    let mut q = Vec::with_capacity(tokens * dim);
    for t in 0..tokens {
        let row = &attn_normed[t * hidden..(t + 1) * hidden];
        for d in 0..dim {
            q.push(dot(&c.wq[d * hidden..(d + 1) * hidden], row));
        }
    }
    let kv_bytes = kv.read()?;
    // The row count is the operand's, not a second sum of the segments: the packed
    // space is `[SWA state prefix; current rows; compressed rows]` and the walk's
    // old `tokens + entry.rows()` omitted the prefix, so every shifted index would
    // have named a row past the end it passed.
    let kv_rows = kv.bytes_len() / (dim * 2);
    let value = reduced_attention(
        tokens,
        kv_rows,
        &q,
        &kv_bytes,
        &index_bytes,
        padded,
        cols,
        dim,
    )?;
    let mut out = Vec::with_capacity(tokens * hidden);
    for t in 0..tokens {
        out.extend_from_slice(&project(&c.wo, hidden, dim, &value[t * dim..(t + 1) * dim]));
    }

    // 4. What the selection was, checked against causality where it is produced.
    let mut selected = 0usize;
    let mut future_rows = 0usize;
    for t in 0..tokens {
        for k in entry.selected_of(t) {
            let k = k as usize;
            selected += 1;
            if k * entry.ratio > t {
                future_rows += 1;
            }
        }
    }
    Ok((
        out,
        ConsumeFacts {
            rank,
            source,
            producer_rank,
            rule,
            rows: entry.rows(),
            roped_sha: entry.roped_sha(),
            topk_sha: entry.topk_sha(),
            selected,
            future_rows,
            kv_rows,
            index_cols: cols,
        },
    ))
}

/// Single-head dot-product attention over the reference's `kv` operand, driven by
/// its index list.
///
/// Row `r` of `kv` is a 512-wide bf16 row; `indices[t][j]` names the row query
/// `t` attends (`-1` is a pad). The mask *is* the index list, which is why the
/// producer's selection has to be causal.
#[allow(clippy::too_many_arguments)]
fn reduced_attention(
    tokens: usize,
    rows: usize,
    q: &[f32],
    kv: &[u8],
    indices: &[u8],
    padded: usize,
    cols: usize,
    dim: usize,
) -> Result<Vec<f32>, String> {
    let scale = 1.0 / (dim as f32).sqrt();
    // Decode the operand once: `rows` is the packed space the builder produced
    // (prefix + tokens + compressed rows), not a second sum of the segments.
    let mut table = vec![0.0f32; rows * dim];
    for row in 0..rows {
        for d in 0..dim {
            let at = (row * dim + d) * 2;
            table[row * dim + d] = bf16_to_f32(u16::from_le_bytes([kv[at], kv[at + 1]]));
        }
    }
    let mut out = vec![0.0f32; tokens * dim];
    let mut scores = vec![0.0f32; cols];
    for t in 0..tokens {
        let mut max = f32::NEG_INFINITY;
        for j in 0..cols {
            let at = j * 4 + t * padded * 4;
            if at + 4 > indices.len() {
                return Err(format!(
                    "consumer: index ({t}, {j}) is outside the {}-byte payload",
                    indices.len()
                ));
            }
            let raw = i32::from_le_bytes([
                indices[at],
                indices[at + 1],
                indices[at + 2],
                indices[at + 3],
            ]);
            if raw < 0 {
                scores[j] = f32::NEG_INFINITY;
                continue;
            }
            let row = raw as usize;
            if row >= rows {
                return Err(format!("consumer: query {t} names row {row}, the operand has {rows}"));
            }
            let mut acc = 0.0f32;
            for d in 0..dim {
                acc += q[t * dim + d] * table[row * dim + d];
            }
            let score = acc * scale;
            scores[j] = score;
            if score > max {
                max = score;
            }
        }
        if !max.is_finite() {
            return Err(format!("consumer: query {t} selected no row"));
        }
        let mut sum = 0.0f32;
        for j in 0..cols {
            scores[j] = (scores[j] - max).exp();
            sum += scores[j];
        }
        for j in 0..cols {
            let p = scores[j] / sum;
            if p == 0.0 {
                continue;
            }
            let at = j * 4 + t * padded * 4;
            let raw = i32::from_le_bytes([
                indices[at],
                indices[at + 1],
                indices[at + 2],
                indices[at + 3],
            ]);
            if raw < 0 {
                continue;
            }
            let row = raw as usize;
            for d in 0..dim {
                out[t * dim + d] += p * table[row * dim + d];
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// the walk: both paths, layer by layer
// ---------------------------------------------------------------------------

/// Which path a walk runs, so the shared driver cannot accidentally run both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkPath {
    SingleRank,
    Ep,
}

/// One path's result for one layer.
pub enum LayerOutput {
    Single(SingleRank),
    Ep(EpRun),
}

/// One path's whole walk.
pub struct PathWalk {
    pub path: WalkPath,
    pub layers: Vec<LayerOutput>,
    /// The input each layer received, in order.
    pub inputs: Vec<Vec<f32>>,
    /// `[tokens, hidden]` after the last layer.
    pub output: Vec<f32>,
    /// The cache as the forward left it. A consumer read the cache this forward
    /// published; a second forward handed this one is the stale-cache fault.
    pub cache: CrossLayerCache,
    /// `[layer][rank]`, the producer facts (empty on plain layers).
    pub produced: Vec<Vec<ProduceFacts>>,
    /// `[layer][rank]`, the consumer facts (empty on plain layers).
    pub consumed: Vec<Vec<ConsumeFacts>>,
}

impl PathWalk {
    pub fn single(&self, layer: usize) -> &SingleRank {
        match &self.layers[layer] {
            LayerOutput::Single(value) => value,
            LayerOutput::Ep(_) => panic!("layer {layer}: this walk is the EP path"),
        }
    }

    pub fn ep(&self, layer: usize) -> &EpRun {
        match &self.layers[layer] {
            LayerOutput::Ep(value) => value,
            LayerOutput::Single(_) => panic!("layer {layer}: this walk is the single-rank path"),
        }
    }
}

/// One layer compared.
pub struct LayerComparison {
    pub layer: usize,
    pub role: Role,
    /// The stage-3.1 checks on the two runs that consumed the **same** input.
    pub stats: Stats,
    /// The chained walks' difference at this layer: each path fed its own
    /// previous output. Reported per layer because it is not a property of one
    /// layer alone; see [`WalkComparison`].
    pub chained: Diff,
    pub chained_moe: Diff,
    pub produced: Vec<ProduceFacts>,
    pub consumed: Vec<ConsumeFacts>,
    /// The single-rank path's consumer facts: the same shard keys, read by block
    /// index instead of by rank. A comparison of the two is the check that the
    /// rank axis changed nothing.
    pub single_consumed: Vec<ConsumeFacts>,
}

/// Both paths over the same four layers, twice, because the two runs answer
/// different questions.
///
/// * `single` and `same_input_ep` are the **layer-attributable** comparison:
///   layer `L` of both paths consumed the identical bytes, so a difference at
///   `L` is the transport's, not the input's. The single-rank path's chain
///   supplies those bytes (a deterministic choice; the other would be the EP
///   chain's).
/// * `chained` runs each path on its **own** previous output -- the literal
///   four-layer walk. Both paths' layer outputs are rounded to bf16 at the
///   boundary, which is what the delivered driver does (`model40`'s boundary tap
///   is a bf16 buffer; the trunk is bf16). That rounding is load-bearing for the
///   comparison: a 1e-6 f32 difference is below the boundary's quantum and
///   disappears there, so the two chains hand layer `L` identical bytes and the
///   chained figure equals the layer-attributable one. Chaining in f32 instead
///   does not hold the tolerance, and the reason is instructive rather than
///   mysterious: every projection is rounded to bf16 and the KV store goes
///   through the prompt cast (e4m3, one ue8m0 scale per 32 channels,
///   `cast_back = 1`), so a sub-quantum input difference crosses a step and the
///   consumer's attention turns it into an O(1e-5) layer difference. See
///   `the_layer_boundary_is_what_lets_the_chained_walk_hold_the_tolerance`.
pub struct WalkComparison {
    pub single: PathWalk,
    pub same_input_ep: PathWalk,
    pub chained: PathWalk,
    pub layers: Vec<LayerComparison>,
}

impl WalkComparison {
    pub fn layer(&self, layer: usize) -> &LayerComparison {
        &self.layers[layer]
    }
}

/// The eight ranks' layer outputs, concatenated in rank order: the EP run's
/// `[tokens, hidden]` layer output.
fn reassemble_layer(ep: &EpRun, tokens: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * hidden];
    for rank in &ep.facts {
        let base = rank.token_base * hidden;
        out[base..base + rank.layer.len()].copy_from_slice(&rank.layer);
    }
    out
}

/// The single-rank path over layers 0..3, chaining each layer's output into the
/// next.
pub fn single_rank_walk(fixture: &Arc<Fixture>, input: &[f32]) -> Result<PathWalk, String> {
    let shape = &fixture.shape;
    let hidden = shape.hidden;
    if input.len() != shape.tokens() * hidden {
        return Err(format!(
            "single-rank walk: {} values for {} x {hidden}",
            input.len(),
            shape.tokens()
        ));
    }
    let mut cache = CrossLayerCache::new(shape.ranks);
    let mut current = input.to_vec();
    let mut layers = Vec::with_capacity(WALK_LAYERS);
    let mut inputs = Vec::with_capacity(WALK_LAYERS);
    let mut produced_all: Vec<Vec<ProduceFacts>> = Vec::with_capacity(WALK_LAYERS);
    let mut consumed_all: Vec<Vec<ConsumeFacts>> = Vec::with_capacity(WALK_LAYERS);
    for layer in 0..WALK_LAYERS {
        inputs.push(current.clone());
        let (single, produced, consumed) =
            single_rank_layer_on(fixture, layer, &current, Some(&cache))?;
        for row in &produced {
            cache.publish(row.entry.clone())?;
        }
        current = boundary(&single.layer);
        produced_all.push(produced);
        // The single-rank path's consumer facts are collected too: they are the
        // block-indexed readings the EP path's rank-indexed ones must equal, and
        // the comparison of the two is what rules out "the producer wrote the
        // same wrong rows for everyone".
        consumed_all.push(consumed);
        layers.push(LayerOutput::Single(single));
    }
    Ok(PathWalk {
        path: WalkPath::SingleRank,
        layers,
        inputs,
        output: current,
        cache,
        produced: produced_all,
        consumed: consumed_all,
    })
}

/// The EP path over layers 0..3.
///
/// `inputs` is the input of each layer, in order; `None` chains the EP path's
/// own outputs (the literal walk), starting from the fixture's model input.
/// `stale` replaces the cache a consumer reads without changing what the
/// producer publishes: the cache-lifetime fault.
pub fn ep_walk(
    fixture: &Arc<Fixture>,
    inputs: Option<&[Vec<f32>]>,
    first: &[f32],
    fault: Fault,
    rule: CacheRule,
    stale: Option<&CrossLayerCache>,
) -> Result<PathWalk, String> {
    let shape = &fixture.shape;
    let hidden = shape.hidden;
    let tokens = shape.tokens();
    if let Some(values) = inputs {
        if values.len() != WALK_LAYERS {
            return Err(format!("EP walk: {} layer inputs, expected {WALK_LAYERS}", values.len()));
        }
        for (layer, value) in values.iter().enumerate() {
            if value.len() != tokens * hidden {
                return Err(format!(
                    "EP walk: layer {layer} input is {} values for {tokens} x {hidden}",
                    value.len()
                ));
            }
        }
    }
    let mut cache = CrossLayerCache::new(shape.ranks);
    let mut layers = Vec::with_capacity(WALK_LAYERS);
    let mut used_inputs: Vec<Vec<f32>> = Vec::with_capacity(WALK_LAYERS);
    let mut produced_all: Vec<Vec<ProduceFacts>> = Vec::with_capacity(WALK_LAYERS);
    let mut consumed_all: Vec<Vec<ConsumeFacts>> = Vec::with_capacity(WALK_LAYERS);
    if first.len() != tokens * hidden {
        return Err(format!(
            "EP walk: the first input is {} values for {tokens} x {hidden}",
            first.len()
        ));
    }
    let mut current = first.to_vec();
    for layer in 0..WALK_LAYERS {
        if let Some(values) = inputs {
            current = values[layer].clone();
        }
        used_inputs.push(current.clone());
        // The cache a consumer sees is the one this forward has published so
        // far, unless a stale one is handed in.
        let read_from = match stale {
            Some(old) => Arc::new(old.clone()),
            None => Arc::new(cache.clone()),
        };
        let geo = fixture_geo(shape);
        let (ep, produced) = ep_run_layer_on(
            fixture,
            layer,
            &current,
            fault,
            layer1::GatherRule::Remapped,
            Some(read_from),
            rule,
            &geo,
        )?;
        for row in &produced {
            cache.publish(row.entry.clone())?;
        }
        let mut consumed = Vec::with_capacity(shape.ranks);
        for facts in &ep.facts {
            if let Some(facts) = facts.consumed.clone() {
                consumed.push(facts);
            }
        }
        current = boundary(&reassemble_layer(&ep, tokens, hidden));
        produced_all.push(produced);
        consumed_all.push(consumed);
        layers.push(LayerOutput::Ep(ep));
    }
    Ok(PathWalk {
        path: WalkPath::Ep,
        layers,
        inputs: used_inputs,
        output: current,
        cache,
        produced: produced_all,
        consumed: consumed_all,
    })
}

/// Both comparisons over the same fixture.
///
/// The layer-attributable one feeds layer `L` of **both** paths the single-rank
/// chain's input at `L`; the chained one lets each path use its own output. The
/// two answer different questions and the report prints both, because one
/// figure for "the walk agrees" would hide which of them it is.
pub fn compare_walk(
    fixture: &Arc<Fixture>,
    input: &[f32],
    options: WalkOptions,
    stale: Option<&CrossLayerCache>,
) -> Result<WalkComparison, String> {
    let single = single_rank_walk(fixture, input)?;
    let same_input_ep =
        ep_walk(fixture, Some(&single.inputs), input, options.fault, options.rule, stale)?;
    // The chained walk's EP side. The fault and the rule are not applied here: a
    // red proof is about the layer-attributable comparison, and mixing the two
    // would make the magnitude unattributable.
    let chained = ep_walk(fixture, None, input, Fault::None, CacheRule::OwnerShard, None)?;

    let mut layers = Vec::with_capacity(WALK_LAYERS);
    for layer in 0..WALK_LAYERS {
        let single_layer = single.single(layer);
        let ep_layer = same_input_ep.ep(layer);
        // The attention/routing bitwise checks are the transport's statement and
        // the same-input walk makes their precondition true at every layer, so
        // they run at every layer here -- that is the whole point of feeding both
        // paths the same bytes.
        let stats = verify_paths(
            fixture,
            ep_layer,
            layer,
            &PathView::of_ep(ep_layer),
            &PathView::of_single(single_layer),
            if options.strict { Checks::Strict } else { Checks::Measure },
        )?;
        let chained_layer = chained.ep(layer);
        layers.push(LayerComparison {
            layer,
            role: role(layer),
            stats,
            chained: diff(&chained_layer.layer, &single_layer.layer)?,
            chained_moe: diff(&chained_layer.moe, &single_layer.moe)?,
            produced: same_input_ep.produced[layer].clone(),
            consumed: same_input_ep.consumed[layer].clone(),
            single_consumed: single.consumed[layer].clone(),
        });
    }
    Ok(WalkComparison { single, same_input_ep, chained, layers })
}

/// The four-layer walk at the stage-3.1 fixture on both paths, layer by layer.
///
/// This is the stage-3.3 exercise's entry point.
pub fn compare(fixture: &Arc<Fixture>) -> Result<WalkComparison, String> {
    compare_walk(fixture, &fixture.x, WalkOptions::default(), None)
}

/// What a comparison run is allowed to be: the delivered behaviour, or one
/// typed defect. `strict` controls the attention/routing bitwise checks, which a
/// red proof must not run: a wrong cache necessarily changes the attention, and
/// failing there would report an error instead of the magnitude the proof is
/// about.
#[derive(Clone, Copy, Debug)]
pub struct WalkOptions {
    pub fault: Fault,
    pub rule: CacheRule,
    pub strict: bool,
}

impl Default for WalkOptions {
    fn default() -> Self {
        Self { fault: Fault::None, rule: CacheRule::OwnerShard, strict: true }
    }
}

// ---------------------------------------------------------------------------
// the report the subcommand prints
// ---------------------------------------------------------------------------

/// `ep-layer0 --walk`: run the four-layer walk, print the per-layer figures and
/// the cache facts, then the JSON report.
///
/// Two figures per layer on purpose. `same_input` is the layer-attributable one:
/// both paths consumed identical bytes, so the difference is the transport's.
/// `chained` is what a four-layer walk end to end shows, which is a different
/// question (the previous layer's difference is now the input's, and layer 2's
/// KV goes through a quantiser). A single number for the walk would hide which
/// of the two it was.
pub fn report(fixture: &Arc<Fixture>, json_out: Option<&Path>) -> Result<(), String> {
    let comparison = compare(fixture)?;
    let shape = &fixture.shape;
    let mut layer_json = Vec::with_capacity(WALK_LAYERS);
    for entry in &comparison.layers {
        println!(
            "WALK-LAYER layer={} role={:?} same_input max_abs={:e} max_rel={:e} \
             ep_moe_vs_reference max_abs={:e} single_moe_vs_reference max_abs={:e} \
             chained max_abs={:e} max_rel={:e} chained_moe max_abs={:e} rows={}",
            entry.layer,
            entry.role,
            entry.stats.ep_vs_single.max_abs,
            entry.stats.ep_vs_single.max_rel,
            entry.stats.ep_moe_vs_reference.max_abs,
            entry.stats.single_moe_vs_reference.max_abs,
            entry.chained.max_abs,
            entry.chained.max_rel,
            entry.chained_moe.max_abs,
            entry.stats.per_rank_rows.iter().sum::<usize>(),
        );
        layer_json.push(json!({
            "layer": entry.layer,
            "role": format!("{:?}", entry.role),
            "same_input": {
                "ep_vs_single_rank": entry.stats.ep_vs_single.to_json(),
                "ep_moe_vs_stage_2_1": entry.stats.ep_moe_vs_reference.to_json(),
                "single_rank_moe_vs_stage_2_1": entry.stats.single_moe_vs_reference.to_json(),
            },
            "chained": {
                "ep_vs_single_rank": entry.chained.to_json(),
                "moe": entry.chained_moe.to_json(),
            },
            "rows": {
                "expanded": entry.stats.per_rank_rows.iter().sum::<usize>(),
                "valid": entry.stats.covered_slots,
                "expected_slots": entry.stats.expected_slots,
                "padding_rows": entry.stats.padding_rows,
                "padding_touched": entry.stats.padding_touched,
            },
            "single_rank_sha256": single_rank_digest(&comparison.single.single(entry.layer)),
        }));
    }

    // The cross-layer cache, as the run used it: what each rank published, what
    // each consumer read, and who produced it.
    let mut produced_json = Vec::new();
    let mut consumed_json = Vec::new();
    for (layer, rows) in comparison.same_input_ep.produced.iter().enumerate() {
        for row in rows {
            println!(
                "CACHE-PUBLISH layer={layer} source={} rank={} rows={} expected_rows={} \
                 pre_sha={} roped_sha={} topk_sha={} selected={}",
                row.source,
                row.rank,
                row.rows,
                row.expected_rows,
                row.pre_rope_sha,
                row.roped_sha,
                row.topk_sha,
                row.selected,
            );
            produced_json.push(json!({
                "layer": layer,
                "source": row.source,
                "rank": row.rank,
                "rows": row.rows,
                "expected_rows": row.expected_rows,
                "positions": row.positions,
                "pre_rope_sha256": row.pre_rope_sha,
                "roped_sha256": row.roped_sha,
                "topk_sha256": row.topk_sha,
                "selected": row.selected,
            }));
        }
    }
    for (layer, rows) in comparison.same_input_ep.consumed.iter().enumerate() {
        for row in rows {
            println!(
                "CACHE-CONSUME layer={layer} source={} rank={} producer_rank={} rows={} \
                 selected={} future_rows={} kv_rows={} index_cols={} roped_sha={} topk_sha={}",
                row.source,
                row.rank,
                row.producer_rank,
                row.rows,
                row.selected,
                row.future_rows,
                row.kv_rows,
                row.index_cols,
                row.roped_sha,
                row.topk_sha,
            );
            consumed_json.push(json!({
                "layer": layer,
                "source": row.source,
                "rank": row.rank,
                "producer_rank": row.producer_rank,
                "rows": row.rows,
                "selected": row.selected,
                "future_rows": row.future_rows,
                "kv_rows": row.kv_rows,
                "index_cols": row.index_cols,
                "roped_sha256": row.roped_sha,
                "topk_sha256": row.topk_sha,
            }));
        }
    }
    let producer_shards: BTreeMap<(usize, usize), String> = comparison
        .same_input_ep
        .produced
        .iter()
        .flat_map(|rows| rows.iter().map(|row| ((row.source, row.rank), row.roped_sha.clone())))
        .collect();
    let distinct: std::collections::BTreeSet<&str> =
        producer_shards.values().map(String::as_str).collect();
    println!(
        "CACHE-SHARDS published={} distinct_roped={} ranks={}",
        producer_shards.len(),
        distinct.len(),
        shape.ranks
    );

    let report = json!({
        "producer": "ig-cli-v41f ep-layer0 --walk (host transport, layers 0..3)",
        "transport": format!("{:?}", ep::mode()),
        "geometry": {
            "ranks": shape.ranks,
            "hidden": shape.hidden,
            "inter": shape.inter,
            "n_routed": shape.n_routed,
            "topk": shape.topk,
            "tokens_per_rank": shape.tokens_per_rank,
            "compressed_width": COMPRESS_WIDTH,
            "index_top_k": INDEX_TOP_K,
        },
        "topology": {
            "kv_source_layers": KV_SOURCE_LAYERS,
            "index_source_layers": INDEX_SOURCE_LAYERS,
            "compress_ratios": COMPRESS_RATIOS,
            "layer_3_source": kv_source_of(3),
            "layer_3_index_source": index_source_of(3),
        },
        "paths": {
            "single_rank": "per-expert ascending accumulation (the O0 S17 order), no transport",
            "ep": "dispatch + per-rank grouped expert stage + combine (ds41f-shim file transport)",
            "reference": "ds41f_ops::ep_dispatch::moe_reference",
        },
        "tolerance": {
            "abs": IDENTITY_ABS_TOL,
            "rel": IDENTITY_REL_TOL,
            "criterion": "ds41f_ops::ep_dispatch::IDENTITY_ABS_TOL / IDENTITY_REL_TOL",
            "form": "|got - want| <= 1e-6 + 1e-6 * max(|got|, |want|), elementwise",
        },
        "cache": {
            "key": "(source layer, producer rank)",
            "design": "rank-sharded: a consumer reads the shard its own rank produced",
            "rule": "OwnerShard",
        },
        "layers": layer_json,
        "cache_publishes": produced_json,
        "cache_consumes": consumed_json,
        "cache_shards": {
            "published": producer_shards.len(),
            "distinct_roped": distinct.len(),
        },
        "fixture": fixture.dir.display().to_string(),
        "verdict": "pass",
    });
    let text = serde_json::to_string_pretty(&report)
        .map_err(|error| format!("serialise report: {error}"))?;
    match json_out {
        Some(path) => {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create {}: {e}", parent.display()))?;
            }
            std::fs::write(path, &text).map_err(|e| format!("write {}: {e}", path.display()))?;
            println!("EP-WALK report {}", path.display());
        }
        None => println!("{text}"),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ds41f_ops::ep_dispatch::close_enough;
    use std::sync::OnceLock;

    use super::super::tests::{fixture, SINGLE_RANK_DIGEST};

    fn comparison() -> Arc<WalkComparison> {
        static COMPARISON: OnceLock<Arc<WalkComparison>> = OnceLock::new();
        Arc::clone(COMPARISON.get_or_init(|| {
            Arc::new(compare(&fixture()).expect("stage-3.3 four-layer walk"))
        }))
    }

    /// A one-rank fixture: the control that makes "the 8-rank difference is the
    /// re-association" a statement rather than a hope.
    fn one_rank_fixture() -> Arc<Fixture> {
        static FIXTURE: OnceLock<Arc<Fixture>> = OnceLock::new();
        Arc::clone(FIXTURE.get_or_init(|| {
            let shape = Shape::uniform(1, 8, Shape::small().seed);
            Arc::new(Fixture::generate(&shape).expect("one-rank fixture"))
        }))
    }

    fn bytes_of(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f32_of(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn bf16_values(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    }

    /// Pairs the **EP walk** with the **single-rank walk**, layer by layer, on
    /// the *same* input at each layer. Layers 0..2 are the stage-3.1/3.2 bodies;
    /// layer 3 is the first consumer, whose attention operand is layer 2's
    /// compressed rows.
    #[test]
    fn the_four_layer_walk_matches_the_single_rank_walk_layer_by_layer() {
        let comparison = comparison();
        for entry in &comparison.layers {
            eprintln!(
                "[walk layer {}] same_input max_abs={:e} max_rel={:e} (tolerance {:e} + {:e} \
                 relative)",
                entry.layer,
                entry.stats.ep_vs_single.max_abs,
                entry.stats.ep_vs_single.max_rel,
                IDENTITY_ABS_TOL,
                IDENTITY_REL_TOL
            );
            let single = comparison.single.single(entry.layer);
            let ep = comparison.same_input_ep.ep(entry.layer);
            close_enough(&ep.layer, &single.layer, IDENTITY_ABS_TOL, IDENTITY_REL_TOL)
                .unwrap_or_else(|error| {
                    panic!("layer {}: EP walk vs single-rank walk: {error}", entry.layer)
                });
            assert!(
                entry.stats.ep_vs_single.max_abs > 0.0,
                "layer {}: the two paths produced identical bytes, so this layer never \
                 re-associates and the tolerance is not being exercised",
                entry.layer
            );
            assert_eq!(
                entry.stats.covered_slots, entry.stats.expected_slots,
                "layer {}: not every (token, slot) was dispatched exactly once",
                entry.layer
            );
        }
        // The walk really visited four layers, with the roles the checkpoint's
        // lists name, and the consumer is the fourth.
        assert_eq!(comparison.layers.len(), WALK_LAYERS);
        assert_eq!(comparison.layers[0].role, Role::Plain);
        assert_eq!(comparison.layers[1].role, Role::Plain);
        assert_eq!(comparison.layers[2].role, Role::Producer);
        assert_eq!(comparison.layers[3].role, Role::Consumer);
        assert_eq!(comparison.layers[3].consumed.len(), Shape::small().ranks);
    }

    /// Pairs **each path's MoE** with **the host reference** (`moe_reference`) on that
    /// path's own `ffn_in`, routing table and shared output. The reference is the
    /// third party: two paths that agreed with each other and were both wrong
    /// would still fail here.
    #[test]
    fn the_walks_moe_matches_the_stage_2_1_reference_at_every_layer() {
        let comparison = comparison();
        for entry in &comparison.layers {
            let single = comparison.single.single(entry.layer);
            let ep = comparison.same_input_ep.ep(entry.layer);
            let single_reference =
                reference_for(&fixture(), &PathView::of_single(single), entry.layer).expect("reference");
            let ep_reference =
                reference_for(&fixture(), &PathView::of_ep(ep), entry.layer).expect("reference");
            close_enough(&ep.moe, &ep_reference, IDENTITY_ABS_TOL, IDENTITY_REL_TOL)
                .unwrap_or_else(|error| panic!("layer {}: EP MoE vs the host reference: {error}", entry.layer));
            close_enough(&single.moe, &single_reference, IDENTITY_ABS_TOL, IDENTITY_REL_TOL)
                .unwrap_or_else(|error| {
                    panic!("layer {}: single-rank MoE vs the host reference: {error}", entry.layer)
                });
            eprintln!(
                "[walk layer {}] ep_moe_vs_reference max_abs={:e}; single_moe_vs_reference \
                 max_abs={:e}",
                entry.layer,
                entry.stats.ep_moe_vs_reference.max_abs,
                entry.stats.single_moe_vs_reference.max_abs
            );
        }
    }

    /// What the consumer read is what the producer wrote, per rank, with the
    /// producer's rank named -- and the single-rank path's block-indexed reads
    /// are the same bytes, which is the check that the rank axis changed nothing.
    #[test]
    fn the_consumer_reads_the_shard_its_own_rank_produced() {
        let comparison = comparison();
        let fixture = fixture();
        let shape = &fixture.shape;
        let layer = 3;
        let consumed = &comparison.same_input_ep.consumed[layer];
        let produced = &comparison.same_input_ep.produced[2];
        assert_eq!(consumed.len(), shape.ranks, "one consumer fact per rank");
        assert_eq!(produced.len(), shape.ranks, "one shard per rank");
        assert_eq!(
            comparison.same_input_ep.cache.keys().len(),
            shape.ranks,
            "the cache holds one shard per rank, not one shared entry"
        );
        for facts in consumed {
            let rank = facts.rank;
            assert_eq!(
                facts.producer_rank, rank,
                "rank {rank} read shard {} instead of its own",
                facts.producer_rank
            );
            let published = &produced[rank];
            assert_eq!(published.rank, rank);
            assert_eq!(published.source, 2, "layer 3's KV source is layer 2");
            assert_eq!(
                facts.roped_sha, published.roped_sha,
                "rank {rank} read rows that the rank that published them did not write"
            );
            assert_eq!(facts.topk_sha, published.topk_sha, "rank {rank}: top-k");
            assert_eq!(
                facts.rows,
                shape.tokens_per_rank[rank].div_ceil(compress_ratio(published.source)),
                "rank {rank}: the published row count is not ceil(tokens/ratio)"
            );
            assert_eq!(facts.future_rows, 0, "rank {rank} read a future compressed row");
            assert!(facts.selected > 0, "rank {rank} selected no compressed row");
            eprintln!(
                "[cache rank {rank}] producer_rank={} rows={} selected={} roped_sha={}",
                facts.producer_rank,
                facts.rows,
                facts.selected,
                &facts.roped_sha[..12]
            );
        }
        // The single-rank path reads the same shards, keyed by block index.
        let single_consumed = &comparison.layers[layer].single_consumed;
        assert_eq!(single_consumed.len(), shape.ranks);
        for facts in single_consumed {
            let published = &comparison.single.produced[2][facts.rank];
            assert_eq!(facts.producer_rank, facts.rank);
            assert_eq!(facts.roped_sha, published.roped_sha);
            assert_eq!(
                facts.roped_sha, comparison.same_input_ep.consumed[layer][facts.rank].roped_sha,
                "the single-rank and EP paths published different rows for block {}",
                facts.rank
            );
        }
    }

    /// The eight shards are **different rows**, not copies: a replicated cache
    /// would pass the read-back check above and still be wrong the moment two
    /// ranks' tokens differ. Two ranks here have the same token count, so the
    /// difference cannot come from the row count.
    #[test]
    fn the_eight_shards_hold_different_rows() {
        let comparison = comparison();
        let shape = &fixture().shape;
        let produced = &comparison.same_input_ep.produced[2];
        let roped: Vec<&str> = produced.iter().map(|row| row.roped_sha.as_str()).collect();
        let pre: Vec<&str> = produced.iter().map(|row| row.pre_rope_sha.as_str()).collect();
        let distinct_roped: std::collections::BTreeSet<&&str> = roped.iter().collect();
        let distinct_pre: std::collections::BTreeSet<&&str> = pre.iter().collect();
        eprintln!(
            "[cache shards] {} shards, {} distinct roped, {} distinct pre-rope",
            produced.len(),
            distinct_roped.len(),
            distinct_pre.len()
        );
        assert_eq!(distinct_roped.len(), produced.len(), "two ranks published the same rows");
        assert_eq!(distinct_pre.len(), produced.len(), "two ranks published the same pre-rope rows");
        let same_length: Vec<usize> = (0..produced.len())
            .filter(|rank| shape.tokens_per_rank[*rank] == shape.tokens_per_rank[1])
            .collect();
        assert!(
            same_length.len() > 1,
            "the fixture needs two ranks of equal length for this test to mean anything"
        );
        let other = same_length.iter().copied().find(|rank| *rank != 1).expect("a second rank");
        assert_eq!(
            produced[1].rows, produced[other].rows,
            "the two ranks' shards should have the same shape"
        );
        assert_ne!(
            produced[1].roped_sha, produced[other].roped_sha,
            "ranks 1 and {other} have the same token count but published identical rows"
        );
        // The cache refuses the two mistakes a cache can make on its own.
        let mut cache = CrossLayerCache::new(shape.ranks);
        cache.publish(produced[0].entry.clone()).expect("publish");
        assert!(
            cache.publish(produced[0].entry.clone()).is_err(),
            "a second publish for one key must be refused, not silently refresh"
        );
        let error = cache
            .read(KV_SOURCE_LAYERS[1], 0, CacheRule::OwnerShard)
            .expect_err("source 8 has not published");
        assert!(error.contains("has not published"), "{error}");
    }

    /// The wrong-rank red proof: rank `r`'s consumer reads rank `r+1`'s shard --
    /// real rows, in range, produced by the same weights from different tokens.
    /// The equality must fail, by how much is printed; restoring must heal it.
    /// Equal token counts on every rank: the only shape on which a wrong-rank
    /// read is **silent**. With ragged blocks the neighbouring shard has the wrong
    /// row count and the consumer's shape check refuses it -- loudly, which is the
    /// control this test also asserts.
    fn equal_length_fixture() -> Arc<Fixture> {
        static FIXTURE: OnceLock<Arc<Fixture>> = OnceLock::new();
        Arc::clone(FIXTURE.get_or_init(|| {
            let shape = Shape::uniform(8, 12, Shape::small().seed);
            Arc::new(Fixture::generate(&shape).expect("equal-length fixture"))
        }))
    }

    #[test]
    fn a_rank_reading_another_ranks_shard_breaks_the_equality_and_restoring_heals_it() {
        let equal = equal_length_fixture();
        let clean = compare_walk(&equal, &equal.x, WalkOptions::default(), None)
            .expect("the clean equal-length walk");
        let broken = compare_walk(
            &equal,
            &equal.x,
            WalkOptions { fault: Fault::None, rule: CacheRule::NeighbourShard(1), strict: false },
            None,
        )
        .expect("the wrong-shard walk still runs");
        // Every rank read its neighbour's shard, and it is a real shard with real
        // rows of the right shape.
        for facts in &broken.layers[3].consumed {
            assert_eq!(
                facts.producer_rank,
                (facts.rank + 1) % equal.shape.ranks,
                "rank {} did not read its neighbour's shard",
                facts.rank
            );
            assert!(facts.rows > 0);
        }
        let broken_diff = broken.layers[3].stats.ep_vs_single;
        let clean_diff = clean.layers[3].stats.ep_vs_single;
        eprintln!(
            "[red proof wrong-shard] layer 3: clean max_abs={:e}; neighbour shard max_abs={:e} \
             max_rel={:e} (tolerance {:e})",
            clean_diff.max_abs, broken_diff.max_abs, broken_diff.max_rel, IDENTITY_ABS_TOL
        );
        assert!(
            broken_diff.max_abs > 1e-3,
            "a wrong rank's shard moved the layer by only {:e}; the equality is not sensitive \
             to which rank produced the rows",
            broken_diff.max_abs
        );
        // The earlier layers are untouched: only layer 3 reads the cache.
        for layer in 0..3 {
            assert_eq!(
                broken.layers[layer].stats.ep_vs_single.max_abs,
                clean.layers[layer].stats.ep_vs_single.max_abs,
                "layer {layer} moved because of a fault in layer 3's cache read"
            );
        }
        assert!(
            close_enough(
                &broken.same_input_ep.ep(3).layer,
                &broken.single.single(3).layer,
                IDENTITY_ABS_TOL,
                IDENTITY_REL_TOL,
            )
            .is_err(),
            "the wrong-shard read passed the equality check, so the check is vacuous"
        );
        // Restore: the delivered rule on the same fixture and input.
        let restored = compare_walk(&equal, &equal.x, WalkOptions::default(), None)
            .expect("the clean walk");
        for entry in &restored.layers {
            close_enough(
                &restored.same_input_ep.ep(entry.layer).layer,
                &restored.single.single(entry.layer).layer,
                IDENTITY_ABS_TOL,
                IDENTITY_REL_TOL,
            )
            .unwrap_or_else(|error| panic!("layer {}: restore did not heal: {error}", entry.layer));
        }
        assert_eq!(
            restored.layers[3].stats.ep_vs_single.max_abs, clean_diff.max_abs,
            "restoring did not reproduce the clean figure"
        );
        // The ragged fixture is the loud control: there the neighbour's row count
        // differs and the consumer refuses the read by name.
        let ragged = fixture();
        let error = compare_walk(
            &ragged,
            &ragged.x,
            WalkOptions { fault: Fault::None, rule: CacheRule::NeighbourShard(1), strict: false },
            None,
        )
        .err()
        .expect("ragged blocks make the wrong-rank read a shape error");
        assert!(
            error.contains("published") && error.contains("tokens"),
            "the ragged control did not name the row-count mismatch: {error}"
        );
        eprintln!("[red proof wrong-shard] ragged control refuses the read: {error}");
    }

    /// The stale-forward red proof: the consumer reads the cache a **previous**
    /// forward published. The rows have the right shape, the right rank and the
    /// wrong tokens, which is the cache-lifetime bug the reference avoids by
    /// constructing `cross_layer_runtime` per forward.
    #[test]
    fn a_consumer_reading_a_previous_forwards_cache_breaks_the_equality_and_restoring_heals_it() {
        let fixture = fixture();
        let first = compare_walk(&fixture, &fixture.x, WalkOptions::default(), None)
            .expect("the first forward");
        let second_input = fixture.cross.stale_x.clone();
        let clean = compare_walk(&fixture, &second_input, WalkOptions::default(), None)
            .expect("the second forward, clean");
        let stale = compare_walk(
            &fixture,
            &second_input,
            WalkOptions {
                fault: Fault::None,
                rule: CacheRule::OwnerShard,
                strict: false,
            },
            Some(&first.same_input_ep.cache),
        )
        .expect("the second forward, stale cache");
        for facts in &stale.layers[3].consumed {
            let old = first
                .same_input_ep
                .cache
                .get(2, facts.rank)
                .expect("the first forward's shard");
            assert_eq!(
                facts.roped_sha,
                old.roped_sha(),
                "rank {} did not read the previous forward's rows",
                facts.rank
            );
        }
        let clean_diff = clean.layers[3].stats.ep_vs_single;
        let stale_diff = stale.layers[3].stats.ep_vs_single;
        eprintln!(
            "[red proof stale cache] layer 3: clean max_abs={:e}; previous forward's rows \
             max_abs={:e} max_rel={:e} (tolerance {:e})",
            clean_diff.max_abs, stale_diff.max_abs, stale_diff.max_rel, IDENTITY_ABS_TOL
        );
        assert!(
            stale_diff.max_abs > 1e-3,
            "a previous forward's cache moved the layer by only {:e}; the equality cannot see \
             staleness",
            stale_diff.max_abs
        );
        assert!(
            close_enough(
                &stale.same_input_ep.ep(3).layer,
                &stale.single.single(3).layer,
                IDENTITY_ABS_TOL,
                IDENTITY_REL_TOL,
            )
            .is_err(),
            "the stale read passed the equality check, so the check is vacuous"
        );
        for entry in &clean.layers {
            close_enough(
                &clean.same_input_ep.ep(entry.layer).layer,
                &clean.single.single(entry.layer).layer,
                IDENTITY_ABS_TOL,
                IDENTITY_REL_TOL,
            )
            .unwrap_or_else(|error| panic!("layer {}: clean second forward: {error}", entry.layer));
        }
    }

    /// The layer boundary is bf16, and that is what lets the chained walk hold
    /// the tolerance.
    ///
    /// The controlled experiment perturbs the fixture's input by `DELTA` on the
    /// element with the largest magnitude, then measures the *same* perturbation
    /// twice: through the delivered chain (each layer's output is rounded to
    /// bf16 at the handoff, `boundary`) and with that rounding removed (the
    /// literal walk if the boundary were f32). The tolerance the boundary is
    /// judged by is `DELTA` itself - a boundary must not return more than it was
    /// given - and `DELTA` is derived from the walk's own tolerance:
    /// `100 * IDENTITY_ABS_TOL` = 1e-4, a hundred times the figure the walk must
    /// hold, so a chain that amplified it could not hold that figure.
    ///
    /// Measured at this fixture: through the boundary the layer-0 output moves
    /// less than half a bf16 quantum, rounds to the same bytes, and the final
    /// output is unchanged (0); without the boundary the perturbation reaches
    /// 6.7494065e-4 at the final layer, 6.7x `DELTA`. The separation is a
    /// property of the boundary, not of how closely two implementations happen
    /// to agree: the earlier version of this test read its perturbation off the
    /// EP-vs-single difference, and when the Engram's n-grams were corrected
    /// from a modulo to the compressed map that incidental difference collapsed
    /// to sub-quantum (3.0x where the gate wanted 10x), so the gate was
    /// measuring the old wrong rows rather than the boundary. The perturbation
    /// here is an input the test creates.
    ///
    /// Red proof (run, not assumed): replacing `boundary`'s body with the
    /// identity makes the delivered chain reproduce the f32 chain's 6.7x
    /// amplification, and the `boundary returned more than it was given`
    /// assertion fails.
    ///
    /// The KV store is measured on the f32 chain's layer-3 inputs, where the
    /// perturbation has grown to 8.33e-4: it moves a handful of values by whole
    /// bf16 quanta (4 of 54,784, the largest step 9.765625e-4) rather than
    /// shifting every value smoothly.
    #[test]
    fn the_layer_boundary_is_what_lets_the_chained_walk_hold_the_tolerance() -> Result<(), String> {
        /// A hundred times the tolerance the walk must hold.
        const DELTA: f32 = 100.0 * IDENTITY_ABS_TOL;
        let fixture = fixture();
        let shape = &fixture.shape;
        let hidden = shape.hidden;
        let dim = COMPRESS_WIDTH;
        let geo = fixture_geo(shape);
        let comparison = compare(&fixture)?;
        // The delivered walk's own figure: EP vs single rank, chained end to end.
        close_enough(
            &comparison.chained.ep(3).layer,
            &comparison.single.single(3).layer,
            IDENTITY_ABS_TOL,
            IDENTITY_REL_TOL,
        )
        .map_err(|error| format!("the delivered chained walk failed the equality: {error}"))?;

        let x = fixture.x.clone();
        let at = x
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).expect("finite fixture input"))
            .expect("a non-empty fixture input")
            .0;
        let mut perturbed = x.clone();
        perturbed[at] += DELTA;

        // The literal walk if the boundary were f32: each layer's own output is
        // the next layer's input, with no rounding. Returns every layer's input
        // (the KV store is measured on layer 3's) and the last output.
        let f32_chain = |input: &[f32]| -> (Vec<Vec<f32>>, Vec<f32>) {
            let mut cache = CrossLayerCache::new(fixture.shape.ranks);
            let mut current = input.to_vec();
            let mut inputs = Vec::with_capacity(WALK_LAYERS);
            let mut last = Vec::new();
            for layer in 0..WALK_LAYERS {
                inputs.push(current.clone());
                let (single, produced, _consumed) =
                    single_rank_layer_on(&fixture, layer, &current, Some(&cache))
                        .expect("the f32 chain layer");
                for row in &produced {
                    cache.publish(row.entry.clone()).expect("the f32 chain cache");
                }
                last = single.layer.clone();
                current = single.layer;
            }
            (inputs, last)
        };
        let (plain_inputs, plain_f32) = f32_chain(&x);
        let (perturbed_inputs, perturbed_f32) = f32_chain(&perturbed);
        let plain = single_rank_walk(&fixture, &x)?;
        let perturbed_walk = single_rank_walk(&fixture, &perturbed)?;

        let boundary_held = diff(&plain.output, &perturbed_walk.output)?;
        let without_boundary = diff(&plain_f32, &perturbed_f32)?;
        eprintln!(
            "[boundary] a {DELTA:e} input perturbation: through the bf16 boundary {:e}, \
             without it {:e} (tolerance {DELTA:e})",
            boundary_held.max_abs, without_boundary.max_abs
        );
        assert!(
            boundary_held.max_abs <= DELTA,
            "the bf16 boundary returned more than it was given: {:e} for a {DELTA:e} \
             perturbation",
            boundary_held.max_abs
        );
        assert!(
            without_boundary.max_abs > DELTA,
            "the f32 chain did not amplify the perturbation ({:e} for {DELTA:e}); the \
             boundary comparison would be vacuous",
            without_boundary.max_abs
        );
        assert!(
            without_boundary.max_abs > IDENTITY_ABS_TOL,
            "the f32 chain held the walk tolerance ({:e}); the boundary explanation would \
             be moot",
            without_boundary.max_abs
        );

        // The step, measured on the consumer's window store: the f32 chain's
        // layer-3 inputs are the two whose difference is `layer3`.
        let layer3 = diff(&plain_inputs[3], &perturbed_inputs[3])?;
        let consumer = fixture.consumer(3).expect("consumer tensors");
        let weights = fixture.text(3).expect("layer 3");
        let store = |input: &[f32], rank: usize| -> Vec<u8> {
            let base = shape.token_base(rank);
            let tokens = shape.tokens_per_rank[rank];
            let block = &input[base * hidden..(base + tokens) * hidden];
            let normed = rms_norm_tokens(block, &weights.attn_norm, hidden);
            let mut projected = Vec::with_capacity(tokens * dim);
            for t in 0..tokens {
                let row = &normed[t * hidden..(t + 1) * hidden];
                for d in 0..dim {
                    projected
                        .push(bf16_round(dot(&consumer.wkv[d * hidden..(d + 1) * hidden], row)));
                }
            }
            let positions: Vec<i32> = (0..tokens as i32).collect();
            // The same table `consumer_attention` builds for this layer (it is layer 3).
            let rope = geo.rope_cache_rows(3, tokens.max(1)).expect("rope");
            crate::model40::kv_norm_rope_bytes(
                &geo,
                &bf16_round_bytes(&projected),
                &rope,
                &bf16_round_bytes(&consumer.kv_norm),
                &positions,
                dim,
            )
            .expect("window store")
        };
        let (mut moved, mut step_max, mut total) = (0usize, 0.0f32, 0usize);
        for rank in 0..shape.ranks {
            let a = store(&plain_inputs[3], rank);
            let b = store(&perturbed_inputs[3], rank);
            for (x, y) in bf16_values(&a).iter().zip(bf16_values(&b)) {
                total += 1;
                if *x != y {
                    moved += 1;
                    step_max = step_max.max((*x - y).abs());
                }
            }
        }
        eprintln!(
            "[window store] a layer-3 input difference of {:e} moved {moved}/{total} KV \
             values, max step {:e}",
            layer3.max_abs, step_max
        );
        assert!(
            layer3.max_abs > 0.0,
            "the perturbation did not reach layer 3 through the f32 chain"
        );
        assert!(moved > 0, "the f32 chain produced identical KV rows");
        assert!(
            moved * 100 < total,
            "a smooth shift would move every KV value, not {moved}/{total}"
        );
        assert!(
            step_max >= layer3.max_abs,
            "the KV store moved by {:e} for an input difference of {:e}: a damped shift, \
             not a quantisation step",
            step_max,
            layer3.max_abs
        );
        Ok(())
    }

    /// The walk's layer 0 is the **stage-3.1 layer 0**: the pinned digest of the
    /// single-rank path still describes the walk's first layer, so the walk did
    /// not perturb what the layer-0 exercise pinned. Layers 1..3 did not exist before, so
    /// they have no "today" to be identical to; they are printed.
    #[test]
    fn the_walks_layer_zero_is_the_pinned_layer_zero() {
        let comparison = comparison();
        let layer0 = comparison.single.single(0);
        let digest = single_rank_digest(layer0);
        eprintln!("[walk layer 0] single-rank sha256 = {digest}");
        assert_eq!(
            digest, SINGLE_RANK_DIGEST,
            "the walk's layer 0 is not the stage-3.1 layer 0"
        );
        let stage31 = single_rank(&fixture()).expect("stage-3.1 single rank");
        assert_eq!(
            single_rank_digest(&stage31),
            digest,
            "the stage-3.1 entry point and the walk's layer 0 disagree"
        );
        for layer in 1..WALK_LAYERS {
            eprintln!(
                "[walk layer {layer}] single-rank sha256 = {}",
                single_rank_digest(comparison.single.single(layer))
            );
        }
        // The layer-1 exercise's own entry point (layer 1 on the model input) still runs and
        // is deterministic; the walk's layer 1 receives layer 0's output instead.
        let layer1 = single_rank_layer(&fixture(), 1).expect("stage-3.2 layer 1");
        let again = single_rank_layer(&fixture(), 1).expect("stage-3.2 layer 1 again");
        assert_eq!(single_rank_digest(&layer1), single_rank_digest(&again));
    }

    /// At one rank the EP path is the single-rank path bit for bit: the transport
    /// has nothing to re-associate, and the cache has one shard. This is the
    /// control that makes the 8-rank figures attributable to the split, not to a
    /// second implementation of the layer.
    #[test]
    fn one_rank_makes_the_walk_bitwise_identical() {
        let fixture = one_rank_fixture();
        let comparison = compare_walk(&fixture, &fixture.x, WalkOptions::default(), None)
            .expect("the one-rank walk");
        assert_eq!(fixture.shape.ranks, 1);
        for entry in &comparison.layers {
            let single = comparison.single.single(entry.layer);
            let ep = comparison.same_input_ep.ep(entry.layer);
            assert_eq!(
                bytes_of(&ep.layer),
                bytes_of(&single.layer),
                "layer {}: one rank is not bitwise identical",
                entry.layer
            );
            assert_eq!(entry.stats.ep_vs_single.max_abs, 0.0);
            eprintln!("[one rank] layer {} bitwise identical", entry.layer);
        }
    }

    /// The producer's bytes, checked against hand arithmetic: the post-norm rows
    /// are `x * rstd(x) * norm_weight` of the delivered compress entry's output,
    /// and the two row sets differ only on the RoPE window (the trailing 64 of
    /// 512 columns, offset 448). Both are the checkpoint's rules, and both are
    /// restated here rather than trusted.
    #[test]
    fn the_published_rows_carry_the_norm_and_the_rope_window_the_checkpoint_specifies() {
        let comparison = comparison();
        let fixture = fixture();
        let shape = &fixture.shape;
        let geo = fixture_geo(shape);
        let hidden = shape.hidden;
        let dim = COMPRESS_WIDTH;
        let rank = 3usize;
        // Re-derive one rank's compressor input the way the layer does: the normed
        // residual of the input the walk gave layer 2.
        let input = &comparison.single.inputs[2];
        let base = shape.token_base(rank);
        let tokens = shape.tokens_per_rank[rank];
        let block = &input[base * hidden..(base + tokens) * hidden];
        let weights = fixture.text(2).expect("layer 2");
        let attn_normed = rms_norm_tokens(block, &weights.attn_norm, hidden);
        let producer = fixture.producer(2).expect("producer tensors");
        let produced = comparison
            .same_input_ep
            .produced[2]
            .iter()
            .find(|row| row.rank == rank)
            .expect("rank's publish");
        let entry = &produced.entry;

        // The compress entry's output, re-run in the test. Layer 2's ratio comes
        // from the fixture's own per-layer table, as the producer's does.
        let ratio = compress_ratio(2);
        let total_c = tokens.div_ceil(ratio);
        let mut score = Vec::with_capacity(tokens * dim);
        let mut latent = Vec::with_capacity(tokens * dim);
        for t in 0..tokens {
            let row = &attn_normed[t * hidden..(t + 1) * hidden];
            for d in 0..dim {
                score.push(bf16_round(dot(&producer.wgate[d * hidden..(d + 1) * hidden], row)));
                latent.push(bf16_round(dot(&producer.wkv[d * hidden..(d + 1) * hidden], row)));
            }
        }
        let score = Buffer::from_bytes(&[tokens, dim], dtype::F32, f32_bytes(&score));
        let latent = Buffer::from_bytes(&[tokens, dim], dtype::F32, f32_bytes(&latent));
        let compressed =
            compressor_prefill_call_with_state(&score, &latent, tokens, total_c, ratio, false)
                .expect("compress")
                .0
                .read()
                .expect("compressed bytes");
        // Hand RMSNorm, column by column, exactly as the entry's tail must do it.
        let norm = bf16_round_bytes(&producer.norm);
        let mut hand = Vec::with_capacity(total_c * dim * 2);
        for row in 0..total_c {
            let x: Vec<f32> = (0..dim)
                .map(|d| {
                    let at = (row * dim + d) * 2;
                    bf16_to_f32(u16::from_le_bytes([compressed[at], compressed[at + 1]]))
                })
                .collect();
            let mean = x.iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let rstd = 1.0 / (mean + geo.eps).sqrt();
            for d in 0..dim {
                let w = bf16_to_f32(u16::from_le_bytes([norm[d * 2], norm[d * 2 + 1]]));
                hand.extend_from_slice(&f32_to_bf16(x[d] * rstd * w).to_le_bytes());
            }
        }
        assert_eq!(
            entry.pre_rope, hand,
            "rank {rank}: the published post-norm rows are not the hand RMSNorm of the compress \
             entry's output"
        );
        // The RoPE window: the compress rope takes the trailing 64 columns
        // (offset 448). The delivered tail is run twice on the same rows with
        // two rope tables; the two outputs must agree byte for byte before the
        // window's offset and differ inside it. The comparison uses the
        // unquantised tail: the published rows then take the V41_FP4 store,
        // which quantises the whole row, so comparing the published rows with
        // the pre-RoPE ones would show the store on every column, not the rope.
        let compress_rope = indexer_rope_cache(&geo, tokens.max(1)).expect("compress rope");
        // The other table: layer 0's base rope. The published rows must be the compress
        // tail, not this one, and the two differ only inside the 64-wide window.
        let main_rope = geo.rope_cache_rows(0, tokens.max(1)).expect("main rope");
        let positions: Vec<i32> = (0..total_c).map(|k| (k * ratio) as i32).collect();
        let with_compress = crate::model40::kv_norm_rope_plain_bytes(
            &geo,
            &compressed,
            &compress_rope,
            &norm,
            &positions,
            dim,
        )
        .expect("compress rope tail");
        let with_main = crate::model40::kv_norm_rope_plain_bytes(
            &geo,
            &compressed,
            &main_rope,
            &norm,
            &positions,
            dim,
        )
        .expect("main rope tail");
        // The published rows are the V41_FP4 record's dequantisation of that
        // tail. Re-running the production store on the same rows pins the write
        // and read views together: record = [256 e2m1 | 32 e4m3] per row.
        let mut page =
            crate::layer0::PackedCache::for_rows(&geo, ratio, total_c).expect("store page");
        let dense = Buffer::from_bytes(&[total_c, dim], dtype::BF16, with_compress.clone());
        let stored = page
            .store_rows(&dense)
            .expect("V41_FP4 store")
            .read()
            .expect("dequantised rows");
        assert_eq!(
            page.block_stride,
            page.page * crate::model40::COMPRESS_RECORD_BYTES,
            "rank {rank}: the store's block stride is not page * 288"
        );
        assert_eq!(
            page.bytes.read().expect("store bytes").len(),
            page.num_blocks * page.block_stride,
            "rank {rank}: the store page is not a whole number of blocks"
        );
        assert_eq!(
            entry.roped, stored,
            "rank {rank}: the published rows are not the V41_FP4 record's dequantisation"
        );
        let rope_offset = dim - geo.rope_dim;
        let mut inside = 0usize;
        for row in 0..total_c {
            let a = &with_compress[row * dim * 2..(row + 1) * dim * 2];
            let b = &with_main[row * dim * 2..(row + 1) * dim * 2];
            assert_eq!(
                &a[..rope_offset * 2],
                &b[..rope_offset * 2],
                "row {row}: the rope moved a column before offset {rope_offset}"
            );
            inside += (rope_offset..dim).filter(|d| a[d * 2..d * 2 + 2] != b[d * 2..d * 2 + 2]).count();
        }
        assert!(inside > 0, "the two rope tables produced the same rows");
        eprintln!(
            "[producer rank {rank}] {} rows: hand RMSNorm matched byte for byte; the rope moved \
             {inside} values, all inside columns [{rope_offset}, {dim}); the published rows are \
             the {} -byte record's dequantisation",
            total_c,
            crate::model40::COMPRESS_RECORD_BYTES
        );
    }

    /// The topology and the constants this walk runs are the checkpoint's, read
    /// from the pinned config rather than restated here.
    #[test]
    fn the_pinned_topology_is_the_checkpoints() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../ds41f-model/tests/fixtures/config.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let topo = crate::model40::Topology::from_json(&text).expect("topology");
        let geo = Geo::from_json(&text).expect("geo");
        assert_eq!(topo.kv_sources, KV_SOURCE_LAYERS.to_vec(), "kv_source_layer_ids");
        assert_eq!(topo.index_sources, INDEX_SOURCE_LAYERS.to_vec(), "index_source_layer_ids");
        assert_eq!(
            topo.compress_ratios[..WALK_LAYERS].to_vec(),
            COMPRESS_RATIOS.to_vec(),
            "compress_ratios[0..4]"
        );
        assert_eq!(topo.compressor_layers(), vec![2, 8, 14], "the ratio-2 sources");
        assert!(topo.consumer_layers().contains(&3), "layer 3 is a consumer");
        assert!(!topo.consumer_layers().contains(&2), "layer 2 is a source, not a consumer");
        assert_eq!(kv_source_of(3), Some(2), "layer 3's source is the nearest at or before it");
        assert_eq!(index_source_of(3), Some(2));
        assert_eq!(role(0), Role::Plain);
        assert_eq!(role(1), Role::Plain);
        assert_eq!(role(2), Role::Producer);
        assert_eq!(role(3), Role::Consumer);
        // The rope, epsilon and window the entries take are the checkpoint's.
        assert_eq!(geo.rope.theta, ROPE_THETA);
        assert_eq!(geo.rope.compress_theta, COMPRESS_ROPE_THETA);
        assert_eq!(geo.rope.factor, ROPE_FACTOR);
        assert_eq!(geo.rope.beta_fast, ROPE_BETA_FAST);
        assert_eq!(geo.rope.beta_slow, ROPE_BETA_SLOW);
        assert_eq!(geo.rope.orig_max, ROPE_ORIG_MAX);
        assert!(geo.rope.scaled, "the checkpoint's rope is YaRN-scaled");
        assert_eq!(geo.eps, RMS_EPS);
        assert_eq!(geo.window, SLIDING_WINDOW);
        assert_eq!(geo.rope_dim, 64);
    }

    /// The walk, run twice, is byte-identical at every layer: the transport's
    /// sessions and the cache are per-run, so a stale segment or a reused ring
    /// would show up here.
    #[test]
    fn the_walk_is_deterministic() {
        let fixture = fixture();
        let comparison = comparison();
        let again = ep_walk(
            &fixture,
            Some(&comparison.single.inputs),
            &fixture.x,
            Fault::None,
            CacheRule::OwnerShard,
            None,
        )
        .expect("second EP walk");
        for entry in &comparison.layers {
            assert_eq!(
                bytes_of(&comparison.same_input_ep.ep(entry.layer).layer),
                bytes_of(&again.ep(entry.layer).layer),
                "layer {}: the walk is not deterministic",
                entry.layer
            );
        }
        assert_eq!(
            bytes_of(&comparison.same_input_ep.output),
            bytes_of(&again.output),
            "the walk's output is not deterministic"
        );
    }
}
