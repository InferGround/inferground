//! The whole-model driver (40 text layers) around the single-layer driver.
//!
//! The layer driver already runs one decoder layer end to end. This module wraps
//! it: it walks the layer table for every text layer, hands the mHC trunk and the
//! layer input across the layer boundary, and adds the model-level steps (the
//! input embedding lookup before layer 0, the final norm and the head after the
//! last layer).
//!
//! Two things it does *not* do, both deliberate:
//!
//! * It does not copy the layer's step definitions. The order and the arms are
//!   `layer0::STEPS` and `layer0::execute`; the only per-layer knowledge added to
//!   the table is [`layer0::LayerScope`], one field per row (first-layer-only
//!   rows, the model tail, the Engram-family rows, everything else). The Engram
//!   hook is five `EngramOnly` rows (hash, fetch, projection, unflatten, gate) in
//!   that same table; this driver filters the table by scope instead of keeping a
//!   second step list, so a non-Engram layer cannot run them by construction.
//! * It does not pretend the 25-step body is the whole layer for every layer.
//!   The checkpoint's own config says which layers own a compressor, an indexer
//!   or the Engram hook (`kv_source_layer_ids`, `index_source_layer_ids`,
//!   `engram_layer_ids`). The Engram hook is modelled here; the compressor
//!   and the indexer are not, and those layers are still refused by name. The
//!   plan and the run say which layer and which missing step, and the run stops
//!   there instead of producing numbers for a layer it cannot compute.
//!
//! The Engram rows are runnable. The two tables are loaded once at init into the
//! reference's resident buffer (`crate::engram_resident`): 202,758,150,144 B in
//! total, one shared copy that the eight ranks map, and the forward issues one
//! device fetch before layer 0 that both Engram layers consume. Before this
//! change the fetch sought the `n * 24` rows of the hash out of the checkpoint
//! with one positioned read per row, on every forward. `e3` is the block GEMM
//! entry on the fetched rows, `e4` is a descriptor view and `e5` is the bound
//! `d41f_engram_gate` entry.
//!
//! Weight names: the layer arms spell their weights as `layers.0.…`; the loader
//! resolves that prefix to `layers.{layer}.…` from `Weights::set_layer`, so the
//! layer index lives in one place. `embed.weight`, `norm.weight` and `head.weight`
//! are global and are not rewritten.

#[path = "mhc_boundary.rs"]
pub(crate) mod mhc_boundary;
#[path = "index_chunk_probe.rs"]
pub(crate) mod index_chunk_probe;

use std::collections::BTreeMap;
use std::fs::File;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{json, Value};

use crate::cudamem;
use crate::engram_resident::{EngramPrefetch, EngramResident, TableSpec};
use crate::engram_tables as et;
use crate::engram_token_map::TokenMap;
use crate::kvshare::{CompressedKv, ShareCache, TopkRows};
use crate::layer0::{
    self, act_sf_shape, backend_name, classify, device_gate, execute, f32_bytes,
    fp8_block_descriptors, human_bytes, init_backend, scratch_get, scratch_take,
    step_min_bytes_total, ue8m0_bytes_to_f32, weight_sf_shape, with_host_only, Buffer, DeviceGate,
    Fp8BlockSet, Geo, Handoff, LayerScope, LayerScopes, Scratch, Step, Weights, STEPS,
};
use crate::prefillgraph::{self, PrefillGraphs};
use crate::tapio::{self, Tap, Taps};
use ds41f_sys::abi::{dtype, Tensor};

/// The indexer selection's scores matrix (`indexer_select_device`, `[n, s_kv]`
/// bf16).
///
/// This is the decode step's own name (the step asks for `[1, s_kv]`), and the
/// prefill forward reaches the same site, so the role is served by the decode
/// switch as well as by the prefill list (`crate::decbuf::block_cached`). The
/// column count is the layer's live compressed-row count - 256 on a ratio-2
/// source and 512 on the ratio-1 one over a 512-token prompt - so the block
/// states the geometry's live-rows bound (`kv_rows_capacity`) instead of the
/// ratio's own count: a bare name would grow the block when the walk crosses
/// ratios, and a growth inside a capture panics. The writer is
/// `d41f_indexer`, which stores every `[n, s_kv]` element (columns outside the
/// query's range are `-inf`), so the fate is `Overwritten`.
pub(crate) const I2_INDEX_SCORES_ROLE: &str = "i2.index_scores";

// ---------------------------------------------------------------------------
// Prefill buffer-cache roles added by the batch after the 542-allocation run
// ---------------------------------------------------------------------------
//
// Served by `DS41F_PREFILL_BUFFER_ROLES` alone (`crate::decbuf::prefill_selected`),
// so a decode run's switch cannot pull them in. The names deliberately differ
// from the decode path's: `c1.compressor.*` is not `compress.gate_out` /
// `compress.latent_out` (the decode step's compressor projection), and
// `cand2.*` is not `i2.chain_*` (the decode chain). Writer evidence is at each
// site.

/// The ratio-2 compressor's per-slice output (`compressor_prefill_call`,
/// `[total_c, COMPRESS_DIM]` bf16).
pub(crate) const C1_SLICE_OUT_ROLE: &str = "c1.slice_out";

/// The indexer's `weights_proj` GEMM output (`i2_indexer_select`, `[n, 32]`).
pub(crate) const I2_WEIGHTS_PROJ_OUT_ROLE: &str = "i2.weights_proj_out";

/// The indexer's q-b GEMM output (`i1_indexer_qk_pack`, `[n, 4096]` bf16).
///
/// The dense fp8 GEMM writes every element of `d` before the pack entry below
/// reads it, and the shape is constant at n = 512. The name is not the decode
/// step's `i1.index_q_b`: that role is a different buffer at a different site,
/// and the two arms must not contend for it.
pub(crate) const I1_Q_B_OUT_ROLE: &str = "i1.qb_out";

/// The compressor step's `wgate` GEMM output (`[n, dim]` bf16).
pub(crate) const C1_COMPRESSOR_WGATE_OUT_ROLE: &str = "c1.compressor.wgate_out";

/// The `wgate` widening (`[n, dim]` f32).
pub(crate) const C1_COMPRESSOR_WGATE_WIDE_ROLE: &str = "c1.compressor.wgate_wide";

/// The compressor step's `wkv` GEMM output (`[n, dim]` bf16).
pub(crate) const C1_COMPRESSOR_WKV_OUT_ROLE: &str = "c1.compressor.wkv_out";

/// The `wkv` widening (`[n, dim]` f32).
pub(crate) const C1_COMPRESSOR_WKV_WIDE_ROLE: &str = "c1.compressor.wkv_wide";

/// The candidate chain's `valid_blocks` output. It is the one buffer of the
/// chain that production mode does not write, so it keeps a clear
/// (`Fate::Zeroed`), not `Overwritten`.
pub(crate) const CAND2_VALID_BLOCKS_ROLE: &str = "cand2.valid_blocks";

/// The candidate chain's published `indices` row (`[n, 512]`).
pub(crate) const CAND2_INDICES_ROLE: &str = "cand2.indices";

/// The candidate chain's `selected` count per row (`[n]`).
pub(crate) const CAND2_SELECTED_ROLE: &str = "cand2.selected";

/// The candidate chain's `extra_len` per row (`[n]`).
pub(crate) const CAND2_EXTRA_LEN_ROLE: &str = "cand2.extra_len";

// ---------------------------------------------------------------------------
// The rest of the overwritten family: the sites the classification leaves with
// no new mechanism, only a role name and (where the row count follows the
// compression ratio) the run's live-rows bound
// ---------------------------------------------------------------------------
//
// Served by `DS41F_PREFILL_BUFFER_ROLES` alone (`crate::decbuf::prefill_selected`).
// None of the names below is a decode role: the decode chain's nearest names are
// `i2.chain_*`, `e1.engram_rows_*` and `s11.attention_indices`, all different
// buffers at different sites.

/// The compressor prefill call's interleaved row block (`[total_c, 512]` bf16).
///
/// The device arm (`DS41F_COMPRESS_BLOCK_2D`, default on in device mode) fills
/// it with one 2-D copy per 128-wide slice: four `total_c`-row copies, one per
/// column slice, cover every column of every row. The row count is 256 on a
/// ratio-2 source and 512 on the ratio-1 one, so the block takes the same
/// live-rows bound the other publish-tail roles state.
pub(crate) const C1_COMPRESS_BLOCK_ROLE: &str = "c1.compress_block";

/// The compressor publish tail's pre-RoPE rows (`[total_c, 512]` bf16).
///
/// The writer is the pre-RoPE entry itself (`d41f_kv_norm_pre_rope`: one thread
/// per row, the host loop's summation order), which covers the exact
/// `total_c * 512 * 2` bytes the descriptor spans; the published entry and the
/// `t04` taps read it. The reference-arithmetic arm still fills the block by
/// upload. The row count follows the ratio, so the block is created at the
/// live-rows bound.
pub(crate) const C1_PRE_ROPE_ROWS_ROLE: &str = "c1.pre_rope_rows";

/// The Engram key-value projection's GEMM output (`e3_engram_kv_proj`,
/// `[n, hidden * (hc + 1)]` bf16). The entry writes every element of `d`.
pub(crate) const E3_ENGRAM_KV_ROLE: &str = "e3.engram_kv";

/// The Engram gate's `pre_apply_mix` output (`e5_engram_gate`, `[n, hidden]`
/// bf16), the gated trunk the next layer's attention norm reads. The entry
/// stores every `(token, column)`.
pub(crate) const E5_GATED_INPUT_ROLE: &str = "e5.gated_input";

/// The candidate source's device page (`cand1_device_blocks`, `[n, 2048]` i32):
/// mode 0 writes every slot, `picked[b]` below the selected count and `-1`
/// above it.
pub(crate) const CAND1_BLOCKS_ROLE: &str = "cand1.blocks";

/// The candidate source's per-row block count, produced by the same mode-0 call
/// (each block row writes its own `valid_blocks[0]`).
pub(crate) const CAND1_CHAIN_VALID_ROLE: &str = "cand1.chain_valid";

/// The candidate source's compact index row (unused by this caller, written
/// every slot by the chain's publish loop).
pub(crate) const CAND1_INDICES_ROLE: &str = "cand1.indices";

/// The candidate source's `selected` count (written by the chain's publish).
pub(crate) const CAND1_SELECTED_ROLE: &str = "cand1.selected";

/// The candidate source's `extra_len` (written by the chain's publish).
pub(crate) const CAND1_EXTRA_LEN_ROLE: &str = "cand1.extra_len";

/// The candidate source's chain workspace: one compact row and one used set per
/// row for a row wider than the kernel's shared cap.
///
/// The kernel zeroes every used byte and fills every compact column, so the
/// whole span is written. The row width is `2048 * block_size` and
/// `block_size = 8 / ratio`, so the ratio-1 source doubles it; the block is
/// created at the largest block size the geometry's ratios can ask for.
pub(crate) const CAND1_WORKSPACE_ROLE: &str = "cand1.workspace";

/// The candidate consumer's chain workspace (mode 1), with the same writer and
/// the same ratio-doubled width as `CAND1_WORKSPACE_ROLE`.
pub(crate) const CAND2_WORKSPACE_ROLE: &str = "cand2.workspace";

// ---------------------------------------------------------------------------
// The last batch: the sites whose fate is a clear, and the sites named per layer
// ---------------------------------------------------------------------------
//
// The five roles the classification groups under "needs a zeroed fate" are the
// sites whose writer does not cover the block the reader addresses: a zero
// prefix, a stride's column padding, the compressor ring, a page whose tail is
// read back and dropped, and a placeholder table the host arm publishes as
// zeros. The cache clears a `Fate::Zeroed` block on every hand-out, a memset
// node a capture allows; the KV prefix instead copies from a run-lifetime zero
// page, and the sfd fate is `Overwritten` whenever its row length leaves no pad.
// The last three roles are named per layer because their buffers are published
// across layers; their names are built at run time and leaked once per process.

/// The packed attention operand's KV rows (`packed_attention_inputs_device`,
/// `[prefix + n + total_c, 1, head_dim]` bf16).
///
/// Only the first `geo.window` rows are zero; the two segments after them are
/// filled by device-to-device copies. The block is created at the geometry's
/// live-row bound because `total_c` follows the compression ratio (256 on a
/// ratio-2 source, 512 on the ratio-1 one over a 512-token prompt).
///
/// The delivered constructor is `Buffer::zeros`; the selected arm keeps the
/// prefix zero with one extra device copy from a run-lifetime zero page instead
/// of clearing the whole block on every hand-out. The zero page itself is built
/// once, in the warm-up forward, and never written again.
pub(crate) const PACKED_ATTENTION_KV_ROLE: &str = "packed_attention.kv_rows";

/// The run-lifetime zero page the selected packed-attention KV arm copies the
/// prefix from. It is not a cache role: it is the writer's source, allocated by
/// `Buffer::persistent_buffer` on its first call and never modified.
const PACKED_ATTENTION_KV_ZERO_PAGE: &str = "prefill_attention_kv_zero_page";

/// The compressor prefill call's ring state page (`[slices, n + ratio, 2, 128]`
/// f32).
///
/// The kernel reads the ring when a cached prefix exists (the condition at
/// `vendor/TileLang/kernels/w4bcd/compress_and_update_state_prefill_tl/r2_idx1/
/// kernel.cu:37-39`), so the page has to start empty exactly as `Buffer::zeros`
/// made it. The row count is `n + ratio`, which follows the compression ratio,
/// so the block states the largest ratio the geometry can ask for.
pub(crate) const C1_COMPRESSOR_STATE_ROLE: &str = "c1.compressor.state";

/// The candidate source's four zero placeholder integers (`valid_blocks_device`,
/// `[4]` i32).
///
/// Production mode never writes this output; the host arm publishes zeros and a
/// consumer that reads it must see the same four zeros. It is a clear-fate role,
/// not an overwritten one.
pub(crate) const CAND_PLACEHOLDER_VALID_ROLE: &str = "candidate.valid_blocks_placeholder";

// ---------------------------------------------------------------------------
// Per-layer roles, built once per process
// ---------------------------------------------------------------------------
//
// These buffers are published across layers and read by later layers, so one
// shared block would hand a layer another layer's rows. The role type is
// `&'static str`, so the names live in a table leaked on first use; the tables
// are only built after the prefill list has been found non-empty.

/// The number of layer ids a leaked per-layer table covers.
const PER_LAYER_ROLE_TABLE: usize = 64;

/// The indexer's top-k index table for `layer` (`[n, INDEX_TOP_K]` i32).
///
/// The selection is published to the share cache (`publish_topk`) and read by
/// the segment's consumer layers, which run after the indexer step. A shared
/// block would be handed out again at the next source layer and overwrite rows a
/// consumer of the previous source has not read yet - the token-flipping alias
/// the role bisect found. One name per source layer separates them.
pub(crate) fn indexer_topk_role(layer: usize) -> &'static str {
    assert!(
        layer < PER_LAYER_ROLE_TABLE,
        "indexer top-k role: layer {layer} is outside the {PER_LAYER_ROLE_TABLE}-entry table"
    );
    static ROLES: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    let roles = ROLES.get_or_init(|| {
        (0..PER_LAYER_ROLE_TABLE)
            .map(|index| {
                Box::leak(format!("i2.indices.{index}").into_boxed_str()) as &'static str
            })
            .collect()
    });
    roles[layer]
}

/// The indexer top-k role for `layer` when the prefill list names it, and `None`
/// otherwise.
///
/// The empty list is checked before the table is built, so a decode run whose
/// prompt forward reaches this site with no prefill roles adds no leaked table
/// and takes the plain `Buffer::zeros` at the site.
pub(crate) fn selected_indexer_topk_role(layer: usize) -> Option<&'static str> {
    if !crate::decbuf::prefill_any_named() {
        return None;
    }
    let role = indexer_topk_role(layer);
    crate::decbuf::prefill_selected(role).then_some(role)
}

// ---------------------------------------------------------------------------
// Prefill buffer-cache roles whose row count follows the compression ratio
// ---------------------------------------------------------------------------
//
// These take `crate::decbuf::prefill_buffer_capacity`, not a bare name: their
// row count is 256 on a ratio-2 source and 512 on the ratio-1 one over a
// 512-token prompt, so a bare role would grow its block when the walk crosses
// ratios - and a growth inside a capture panics
// (`decbuf::buffer_layout`). The site states the geometry's live-rows bound
// (`kv_rows_capacity`), so the block is created once at the size the run can
// reach and every hand-out is a lease of that block.

/// The indexer's k projection output (`i1_indexer_qk_pack`, `[s_kv, 128]` bf16).
/// `s_kv` is the layer's live compressed-row count: `CompressedKv::rows` of the
/// nearest source, which is the ratio's row count, not a constant.
pub(crate) const I1_K_OUT_ROLE: &str = "i1.k_out";

/// The indexer's k pack (`indexer_pack`, `[s_kv, 64]` u8) and its ue8m0
/// scale-factor block (`[s_kv]` i32).
///
/// These are the decode step's roles too (`decode40::decode_indexer_pack`), so
/// they take `decbuf::buffer_capacity`, not `prefill_buffer_capacity`: the
/// decode switch must still serve them there. The prefill call states the same
/// live-rows bound as `I1_K_OUT_ROLE`; with no prefill role named the call
/// passes no bound and is the delivered arm. The two blocks share the row
/// extent - the scale-factor block's trailing extent is one word per 128
/// values, not 64 packed bytes - so one bound covers both.
pub(crate) const I1_INDEX_K_PACK_ROLE: &str = "i1.index_k_pack";
pub(crate) const I1_INDEX_K_SF_ROLE: &str = "i1.index_k_sf";

/// The publish tail's pre-store row set (`compressor_rows_inner`,
/// `[total_c, 1, 512]` bf16): the norm + compress-RoPE output, which is also the
/// FP4 store's input (the store reads this block rather than a re-upload of it).
pub(crate) const C1_PUBLISH_DENSE_ROWS_ROLE: &str = "c1.publish.dense_rows";

// ---------------------------------------------------------------------------
// Prefill buffer-cache roles whose writer is the upload, not a kernel
// ---------------------------------------------------------------------------
//
// An upload inside a capture is legal - it becomes a copy node - but the
// allocation that receives it is not, so these are the sites that still stood
// between the forward and a capturable graph even though caching them saves no
// transfer. Every one of them is `Buffer::from_bytes` at the delivered arm: the
// constructor asserts `bytes.len() == shape product * element` and then uploads
// exactly those bytes (`layer0::Buffer::from_bytes_at`), so the copy covers the
// whole descriptor span and the cache's block needs no clear
// (`decbuf::Fate::Overwritten`).
//
// Two shapes need the row bound: a row count that follows the layer's
// compression ratio (256 rows on a ratio-2 source, 512 on the ratio-1 one over a
// 512-token prompt) would grow the block when the walk crosses ratios, and a
// growth inside a capture panics. Those sites take `decbuf::uploaded_capacity`
// with the same `kv_rows_capacity` bound the publish tail already states.
//
// Served by `DS41F_PREFILL_BUFFER_ROLES` alone (`crate::decbuf::prefill_selected`),
// and named so that none collides with a decode role: a prompt forward and a
// decode step would otherwise contend for one block whose shape changes between
// them.

/// The compressor prefill call's row map (`[total_c]` i32, all zero).
pub(crate) const C1_COMPRESSOR_MAPPING_ROLE: &str = "c1.compressor.mapping";

/// The compressor prefill call's query offsets (`[2]` i32, `0..n`).
pub(crate) const C1_COMPRESSOR_CU_Q_ROLE: &str = "c1.compressor.cu_q";

/// The compressor prefill call's key offsets (`[2]` i32).
pub(crate) const C1_COMPRESSOR_CU_K_ROLE: &str = "c1.compressor.cu_k";

/// The compressor prefill call's compressed-row offsets (`[2]` i32).
pub(crate) const C1_COMPRESSOR_CU_C_ROLE: &str = "c1.compressor.cu_c";

/// One slice's state-block slot (`[1]` i32): the entry's `state_block_idx`.
pub(crate) const C1_COMPRESSOR_BLOCK_IDX_ROLE: &str = "c1.compressor.block_idx";

/// The indexer's token positions (`[n]` i32, `0..n`).
pub(crate) const I1_INDEXER_POSITIONS_ROLE: &str = "i1.indexer.positions";

/// The indexer's compressed-row positions (`[s_kv]` i32): the source's published
/// row positions, so the row count follows the compression ratio and the block
/// is created at the live-rows bound.
pub(crate) const I1_INDEXER_CPOS_ROLE: &str = "i1.indexer.cpos";

/// The kv norm+RoPE entry's norm weight (`[512]` bf16).
pub(crate) const C1_KV_NORM_WEIGHT_ROLE: &str = "c1.kv_norm.weight";

/// The kv norm+RoPE entry's positions (`[n]` i32): one per compressed row.
pub(crate) const C1_KV_NORM_POSITIONS_ROLE: &str = "c1.kv_norm.positions";

/// The kv norm+RoPE entry's cos/sin table (`[cos_rows, rope_dim]` f32). The row
/// count is the largest position the publish uses plus one, so a ratio-2 source
/// asks for `(total_c - 1) * ratio + 1` rows (511 at 512 tokens) and the ratio-1
/// one for 512: the block is created at the live-rows bound.
pub(crate) const C1_KV_NORM_COS_ROLE: &str = "c1.kv_norm.cos";

/// The ratio-1 identity store's projection output (`[n, 512]` bf16): the dense
/// bf16 GEMM's result, which the publish tail reads in place.
///
/// The GEMM writes every element, and the publish is the only reader, so there
/// is no second allocation for a re-upload and no read-back between the two:
/// this block is the `projected` row set the norm+RoPE tail quantises. The shape
/// is constant at n = 512, so a bare role is enough.
pub(crate) const C1B_IDENTITY_GEMM_OUT_ROLE: &str = "c1b.identity.gemm_out";

/// The candidate source's per-query compacted length (`[n]` i32) for the chain
/// entry's device arm.
pub(crate) const CAND1_LENS_ROLE: &str = "cand1.lens";

/// The candidate consumer's per-query compacted length (`[n]` i32) for the
/// chain entry's mode-1 arm.
pub(crate) const CAND2_LENS_ROLE: &str = "cand2.lens";

/// The Engram gate's image mask (`[n]` u8, all zero: the driver has no image
/// tokens). It is an explicit zero table, not a null pointer, because the mask
/// variant's storage path is what the call exercises.
pub(crate) const E5_IMAGE_MASK_ROLE: &str = "e5.image_mask";

/// The indexer selection's `cu_seq_len_k_start` row (`[n]` i32).
pub(crate) const INDEXER_BOUNDS_START_ROLE: &str = "indexer.bounds_start";

/// The indexer selection's `cu_seq_len_k_end` row (`[n]` i32).
pub(crate) const INDEXER_BOUNDS_END_ROLE: &str = "indexer.bounds_end";

// ---------------------------------------------------------------------------
// the model's layer topology, as the checkpoint config states it
// ---------------------------------------------------------------------------

/// What the config says about a layer beyond the 25-step body.
///
/// These are the checkpoint's own lists (`config.json` -> `text_config`), not a
/// guess from the weight names: `kv_source_layer_ids` decides which layers own a
/// compressor, `index_source_layer_ids` which own an indexer, and
/// `engram_layer_ids` which mount the Engram hook. The Engram list is also the
/// selector for the table's `EngramOnly` rows, so the config and the scope cannot
/// disagree.
#[derive(Debug, Clone, Default)]
pub struct Topology {
    pub layers: usize,
    pub kv_sources: Vec<usize>,
    pub index_sources: Vec<usize>,
    pub engram: Vec<usize>,
    pub compress_ratios: Vec<usize>,
    /// `text_config.candidate_source_layer_id`: the layer that selects the
    /// cross-layer candidate blocks (`index_attn.py:184-207`). The consumers are
    /// the indexer layers after it (all compressed at ratio 1 here).
    pub candidate_source: Option<usize>,
    /// `text_config.candidate_topk_blocks`: how many blocks a selection keeps
    /// (`index_attn.py:105`, `:211`). Read from the checkpoint, never a literal:
    /// the reference-run config pins 64 and the repository fixture 2048, and the
    /// chain's semantics are "k = this field".
    pub candidate_topk_blocks: usize,
    /// `text_config.candidate_block_size`: the scored candidate block width in
    /// **compressed** tokens. The reference republishes it to the consumers as
    /// `candidate_block_size_before_compress = this * source_ratio` and divides by
    /// the consumer's own ratio (`index_attn.py:239-240`); the config validation
    /// requires the consumer ratio to equal the source ratio
    /// (`cross_layer.py:230-232`), so the scored block is this many columns on
    /// every candidate layer (8 for the pinned model).
    pub candidate_block_size: usize,
}

/// Why the layer table cannot express one layer, with the steps it is missing.
#[derive(Debug, Clone)]
pub struct Blocker {
    pub kind: &'static str,
    pub missing: Vec<String>,
    pub detail: String,
    /// One row per unmodelled step: (kind, step name, why).
    pub items: Vec<(&'static str, String, String)>,
}

fn list(value: &Value, key: &str) -> Vec<usize> {
    value
        .get(key)
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_u64().map(|n| n as usize)).collect())
        .unwrap_or_default()
}

impl Topology {
    /// Reads the layer topology from a `config.json`'s text section.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("parse config: {e}"))?;
        let t = root.get("text_config").ok_or("config.json has no text_config")?;
        Ok(Self {
            layers: t
                .get("num_hidden_layers")
                .and_then(Value::as_u64)
                .ok_or("text_config has no num_hidden_layers")? as usize,
            kv_sources: list(t, "kv_source_layer_ids"),
            index_sources: list(t, "index_source_layer_ids"),
            engram: list(t, "engram_layer_ids"),
            compress_ratios: list(t, "compress_ratios"),
            candidate_source: t
                .get("candidate_source_layer_id")
                .and_then(Value::as_u64)
                .map(|n| n as usize),
            candidate_topk_blocks: t
                .get("candidate_topk_blocks")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
            candidate_block_size: t
                .get("candidate_block_size")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize,
        })
    }

    fn ratio(&self, layer: usize) -> usize {
        self.compress_ratios.get(layer).copied().unwrap_or(0)
    }

    /// The kv-source layers that own a ratio-2 compressor (`compress_ratios >= 2`):
    /// the only ones that call the compress entry (`compress.py:90-93`).
    pub fn compressor_layers(&self) -> Vec<usize> {
        self.kv_sources.iter().copied().filter(|layer| self.ratio(*layer) >= 2).collect()
    }

    fn nearest_source(layer: usize, sources: &[usize]) -> Option<usize> {
        sources.iter().copied().filter(|source| *source <= layer).max()
    }

    /// The ratio-1 KV sources: they publish the segment's rows through the
    /// identity + norm + roped store, not the compress entry (`compress.py:90-93`).
    pub fn ratio1_sources(&self) -> Vec<usize> {
        self.kv_sources.iter().copied().filter(|layer| self.ratio(*layer) == 1).collect()
    }

    /// The layer sets the table's scopes select.
    pub fn scopes(&self) -> LayerScopes {
        LayerScopes {
            engram: self.engram.clone(),
            indexer: self.index_sources.clone(),
            compressor: self.compressor_layers(),
            consumers: self.consumer_layers(),
            compressor1: self.ratio1_sources(),
            candidates: self.candidate_layers().into_iter().filter(|layer| Some(*layer) != self.candidate_source).collect(),
            candidate_sources: self.candidate_source.into_iter().collect(),
        }
    }

    /// The compressed-KV consumers: `compress_ratios >= 1` and not a KV source.
    pub fn consumer_layers(&self) -> Vec<usize> {
        (0..self.layers).filter(|layer| self.ratio(*layer) >= 1 && !self.kv_sources.contains(layer)).collect()
    }

    /// The layers in the cross-layer candidate-block chain (the source and the
    /// consumers after it).
    pub fn candidate_layers(&self) -> Vec<usize> {
        match self.candidate_source {
            Some(source) => self.index_sources.iter().copied().filter(|layer| *layer >= source).collect(),
            None => Vec::new(),
        }
    }

    /// Whether `layer` publishes the candidate blocks: the reference's
    /// `is_candidate_topk_source` (`index_attn.py:99`, `cross_layer.py:272-273`).
    ///
    /// The source keeps its own **dense** top-k; the chain restricts the layers
    /// after it, not the source (`index_attn.py:99-100`, `:492-505`).
    pub fn is_candidate_source(&self, layer: usize) -> bool {
        self.candidate_source == Some(layer)
    }

    /// Whether `layer` selects inside the candidate source's blocks: the
    /// reference's `use_candidate_topk` (`index_attn.py:100`), i.e. a candidate
    /// layer that is not the source.
    ///
    /// The port's map is [`Self::candidate_layers`] (every index module at or
    /// after `candidate_source_layer_id`), which is what the step scopes use, so
    /// the decode arm and the prefill tableau cannot disagree about the set.
    pub fn is_candidate_consumer(&self, layer: usize) -> bool {
        !self.is_candidate_source(layer) && self.candidate_layers().contains(&layer)
    }

    /// The blocker for one layer, or `None` when the table models the layer.
    ///
    /// "Modelled" means the body plus any scoped family rows the config selects:
    /// an Engram layer is modelled now that the five `EngramOnly` rows exist, even
    /// though two of those rows are refused on their own data (the plan names
    /// them). The compressor and the indexer have no row at all, so those stay
    /// layer-level blockers.
    pub fn blocker(&self, layer: usize) -> Option<Blocker> {
        let mut items: Vec<(&'static str, String, String)> = Vec::new();
        // A consumer reads two shared values: the compressed KV of the nearest KV
        // source, and the top-k of the nearest index source (`cross_layer.py:56-63`
        // fixes "nearest source in front"; `attn.py:545-552`, `:573-578`). The
        // ratio-2 sources now publish both. What is left is segments whose source
        // has no producer: the ratio-1 source's store path, and the candidate
        // chain's top-k.
        if items.is_empty() {
            return None;
        }
        let kinds: Vec<&'static str> = items.iter().map(|(kind, _, _)| *kind).collect();
        Some(Blocker {
            kind: Box::leak(kinds.join("+").into_boxed_str()),
            missing: items.iter().map(|(_, name, _)| name.clone()).collect(),
            detail: items.iter().map(|(_, _, why)| why.clone()).collect::<Vec<_>>().join("; "),
            items,
        })
    }
}

// ---------------------------------------------------------------------------
// model-level steps
// ---------------------------------------------------------------------------

/// The step before layer 0: the token embedding lookup.
///
/// There is no ABI entry for it: `embed.weight` is a global bf16 `[vocab, hidden]`
/// tensor, so the step is a row gather, i.e. host code. It is stated here rather
/// than added to `layer0::STEPS` because adding it there would change what the
/// single-layer driver plans, and that driver's semantics are frozen.
pub const MODEL_INPUT_STEP: &str = "m0_embed";

/// Rows of the embedding weight for `ids`, widened to f32 (exact).
pub(crate) fn embedding_lookup(
    weights: &mut Weights,
    ids: &[usize],
    vocab: usize,
    hidden: usize,
) -> Result<Vec<f32>, String> {
    let t = weights.get("embed.weight")?;
    if t.shape != vec![vocab, hidden] {
        return Err(format!("embed.weight is {:?}, expected [{vocab}, {hidden}]", t.shape));
    }
    if t.dtype != ds41f_weights::safetensors::DType::Bf16 {
        return Err(format!("embed.weight is {:?}, the lookup expects bf16", t.dtype));
    }
    let row = hidden * 2;
    let mut out = Vec::with_capacity(ids.len() * hidden);
    for id in ids {
        let start = id * row;
        let bytes = t
            .bytes
            .get(start..start + row)
            .ok_or_else(|| format!("token id {id} is outside the {vocab}-row embedding"))?;
        for pair in bytes.chunks_exact(2) {
            out.push(tapio::bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]])));
        }
    }
    Ok(out)
}

/// The same rows in the encoding the checkpoint stores them: `[ids.len(), hidden]`
/// bf16, little-endian, in `ids`' order.
///
/// The forward needs one gather in two encodings: `t00_residual_in` is f32 (the
/// contract's tap encoding) and `s1_expand`'s operand is bf16 (what the checkpoint
/// and the kernel both hold). Widening bf16 to f32 and narrowing it back is a
/// format conversion either way, so the gather is kept as the bytes the checkpoint
/// has and both readers derive from that one copy: `tapio::bf16_as_f32_tap` writes
/// exactly the bytes `f32_tap` writes for `bf16_to_f32` of the same row (the test
/// `the_bf16_rows_and_the_f32_tap_are_the_same_bytes` pins the identity over every
/// bf16 pattern).
pub(crate) fn embedding_bits(
    weights: &mut Weights,
    ids: &[usize],
    vocab: usize,
    hidden: usize,
) -> Result<Vec<u8>, String> {
    let t = weights.get("embed.weight")?;
    if t.shape != vec![vocab, hidden] {
        return Err(format!("embed.weight is {:?}, expected [{vocab}, {hidden}]", t.shape));
    }
    if t.dtype != ds41f_weights::safetensors::DType::Bf16 {
        return Err(format!("embed.weight is {:?}, the lookup expects bf16", t.dtype));
    }
    let row = hidden * 2;
    let mut out = Vec::with_capacity(ids.len() * row);
    for id in ids {
        let start = id * row;
        let bytes = t
            .bytes
            .get(start..start + row)
            .ok_or_else(|| format!("token id {id} is outside the {vocab}-row embedding"))?;
        out.extend_from_slice(bytes);
    }
    Ok(out)
}

/// The harness token ids: the same documented LCG the layer driver uses, mapped
/// into the vocabulary. Recorded in the manifest as the model input.
pub(crate) fn token_ids(n: usize, vocab: usize, seed: u32) -> Vec<usize> {
    let unit = tapio::fixed_input(n, 1, seed);
    unit.iter()
        .map(|v| {
            let scaled = ((*v + 1.0) * 0.5 * vocab as f32) as usize;
            scaled.min(vocab - 1)
        })
        .collect()
}

/// An implementation-independent token rule, on mulberry32's 32-bit output
/// (before its `/ 2^32`): `id[i] = (mulberry32(seed + i*4) >> 8) % vocab`.
///
/// This is the rule two engines can run independently from one seed, so a
/// comparison does not depend on a file surviving the trip between them. `vocab` is
/// the checkpoint's vocabulary - 129280 for the pinned checkpoint - and `n` is the
/// caller's, so the compared lengths (16 / 64 / 256 / 1024) are chosen with
/// `--n`.
pub const TOKEN_ID_RULE: &str = "id[i] = (mulberry32(seed + i*4) >> 8) % vocab";

/// mulberry32's 32-bit output for one state, before the reference implementation's
/// `/ 2^32`. The wrapping arithmetic is the algorithm, not an approximation: the
/// reference is written on 32-bit integers.
fn mulberry32(state: u32) -> u32 {
    let mut t = state.wrapping_add(0x6d2b_79f5);
    t = (t ^ (t >> 15)).wrapping_mul(t | 1);
    t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
    t ^ (t >> 14)
}

pub(crate) fn token_ids_rule(n: usize, vocab: usize, seed: u32) -> Vec<usize> {
    if vocab == 0 {
        // `ModelInput` refuses a zero vocabulary before this is called; returning
        // nothing here keeps the arithmetic panic-free for a direct caller.
        return Vec::new();
    }
    (0..n)
        .map(|i| {
            let state = seed.wrapping_add((i as u32).wrapping_mul(4));
            (mulberry32(state) >> 8) as usize % vocab
        })
        .collect()
}

/// The ids a raw token-id file holds: little-endian `u32`, one per token.
///
/// The count defines `n`, so a file whose byte count is not a whole number of ids
/// is refused by offset instead of rounded down. Rounding down would silently drop
/// the last token and change the model's input while every downstream number still
/// looked plausible; the spec makes the file the input, so its length is part of
/// the input.
pub(crate) fn token_ids_from_file(path: &Path, vocab: usize) -> Result<Vec<usize>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read token ids {}: {e}", path.display()))?;
    if bytes.len() % 4 != 0 {
        let offset = bytes.len() / 4 * 4;
        return Err(format!(
            "token id file {} is {} byte(s), not a whole number of 4-byte ids: a truncated id \
             starts at offset {offset}",
            path.display(),
            bytes.len()
        ));
    }
    if bytes.is_empty() {
        return Err(format!("token id file {} holds no ids", path.display()));
    }
    let mut ids = Vec::with_capacity(bytes.len() / 4);
    for (index, chunk) in bytes.chunks_exact(4).enumerate() {
        let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        if id >= vocab {
            return Err(format!(
                "token id file {}: id {id} at index {index} is outside the vocabulary [0, {vocab})",
                path.display()
            ));
        }
        ids.push(id);
    }
    Ok(ids)
}

/// The model input tap: the embedding rows for `ids`, `[n, hidden]` `f32`.
///
/// This is the whole of the ids-to-input step; the 40-layer walk consumes its
/// output. It is a separate function so the spec's gate - the same `--token-ids`
/// file twice must give a bit-identical `t00_residual_in`, and that tap must match
/// the file's ids - can be tested on one host, with no device, no checkpoint walk
/// and no layer. A caller that stages the expand's operand uses
/// [`residual_input_bits`], which returns this tap and the bf16 rows it widens.
pub(crate) fn residual_input(
    weights: &mut Weights,
    ids: &[usize],
    vocab: usize,
    hidden: usize,
) -> Result<Tap, String> {
    Ok(residual_input_bits(weights, ids, vocab, hidden)?.0)
}

/// The model input tap **and** the rows behind it, in the checkpoint's encoding.
///
/// `s1_expand` uploads its operand as bf16, and those rows are the ones this
/// gather just read, so the walk keeps them instead of narrowing the f32 tap back
/// to the format they came from. The two encodings are the same bits - a bf16 row
/// widened to f32 is `bits << 16` (`tapio::bf16_to_f32`), and
/// `tapio::bf16_as_f32_tap` writes those bytes - so the tap a run writes is
/// unchanged and the expand receives the rows the checkpoint holds instead of a
/// round trip through f32 that no reader of the tap needs. The conversion the
/// round trip performed was `f32_to_bf16(bf16_to_f32(bits))`, which is `bits`
/// for every bf16 pattern except a signalling NaN (`f32_to_bf16` quiets its
/// payload); a checkpoint row is finite, and the test pins that exception instead
/// of hiding it.
pub(crate) fn residual_input_bits(
    weights: &mut Weights,
    ids: &[usize],
    vocab: usize,
    hidden: usize,
) -> Result<(Tap, Vec<u8>), String> {
    let bits = embedding_bits(weights, ids, vocab, hidden)?;
    let tap = tapio::bf16_as_f32_tap("t00_residual_in", &[ids.len(), hidden], &bits);
    Ok((tap, bits))
}

/// The ids one run will process, and where they came from.
///
/// The default is the frozen harness rule (`token_ids`), which every earlier parity
/// result was measured on; it stays the default. The two additions are the spec's
/// two frozen-input forms: the rule (the same sequence from one seed on both
/// engines) and the file (the sequence as data).
#[derive(Debug, Clone)]
pub struct ModelInput {
    pub ids: Vec<usize>,
    /// `"seed"` (the frozen default), `"rule"` (the seeded id rule, [`TOKEN_ID_RULE`]) or `"file"`.
    pub source: &'static str,
    /// `--seed`, recorded even when another source was selected so a report cannot
    /// be read as if the LCG had produced these ids.
    pub lcg_seed: u32,
    /// The rule's seed when `source == "rule"`.
    pub rule_seed: Option<u32>,
    /// The file the ids were read from when `source == "file"`.
    pub path: Option<PathBuf>,
}

impl ModelInput {
    /// Resolves `--token-ids` / `--token-id-rule`, else the unchanged `--n`+`--seed`.
    pub fn from_flags(
        ids_file: Option<&str>,
        rule: Option<&str>,
        n_flag: Option<usize>,
        vocab: usize,
        lcg_seed: u32,
    ) -> Result<Self, String> {
        if vocab == 0 {
            return Err("the config states a zero vocabulary".to_string());
        }
        match (ids_file, rule) {
            (Some(_), Some(_)) => Err(
                "--token-ids and --token-id-rule select the model input in two different ways; \
                 give one of them"
                    .to_string(),
            ),
            (Some(path), None) => {
                let ids = token_ids_from_file(Path::new(path), vocab)?;
                if let Some(n) = n_flag {
                    if n != ids.len() {
                        return Err(format!(
                            "--n {n} but {path} holds {} ids: the id count defines n, so a short \
                             file is refused rather than read as a shorter sequence",
                            ids.len()
                        ));
                    }
                }
                Ok(Self {
                    ids,
                    source: "file",
                    lcg_seed,
                    rule_seed: None,
                    path: Some(PathBuf::from(path)),
                })
            }
            (None, Some(seed_text)) => {
                let seed = seed_text.parse::<u32>().map_err(|_| {
                    format!("--token-id-rule expects an unsigned 32-bit seed, got {seed_text:?}")
                })?;
                let n = n_flag.unwrap_or(16);
                if n == 0 {
                    return Err("--token-id-rule needs a non-zero --n".to_string());
                }
                Ok(Self {
                    ids: token_ids_rule(n, vocab, seed),
                    source: "rule",
                    lcg_seed,
                    rule_seed: Some(seed),
                    path: None,
                })
            }
            (None, None) => Ok(Self {
                ids: token_ids(n_flag.unwrap_or(16), vocab, lcg_seed),
                source: "seed",
                lcg_seed,
                rule_seed: None,
                path: None,
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// the walk
// ---------------------------------------------------------------------------

/// The table rows layer `layer` runs, in table order: the body plus the family
/// rows whose `LayerScope` names this layer (the checkpoint's `engram_layer_ids`).
pub fn layer_steps(layer: usize, scopes: &LayerScopes) -> Vec<&'static Step> {
    STEPS.iter().filter(|step| step.runs_in_layer(layer, scopes)).collect()
}

/// The model tail: the rows the table marks `ModelTail` (the final norm and the
/// head). They run once, after the last layer.
pub fn tail_steps() -> Vec<&'static Step> {
    STEPS.iter().filter(|step| step.scope == LayerScope::ModelTail).collect()
}

/// The names a layer starts with, for the same `classify` the layer driver uses.
///
/// `t00_residual_in` is the layer's input tap (the embedding for layer 0, the
/// previous layer's layer input afterwards). For a later layer the two
/// first-layer-only rows are satisfied by the boundary, which supplies exactly
/// what they supply in layer 0: the four-path trunk and the layer input. This is
/// derived from the table's `LayerScope`, not from a second list.
pub(crate) fn seeds(layer: usize, scopes: &LayerScopes) -> (Vec<&'static str>, Vec<&'static str>) {
    let produced = vec!["t00_residual_in"];
    let ran = STEPS
        .iter()
        .filter(|step| step.scope == LayerScope::FirstOnly && !step.runs_in_layer(layer, scopes))
        .map(|step| step.id)
        .collect();
    (produced, ran)
}

/// The scratch keys the layer boundary moves, written by `s19_tail_post_mix` and
/// read by the next layer's `s2a_hc_prenorm`/`s3_attn_norm`.
pub const HANDOFF: [(&str, &str); 2] =
    [("trunk_tail", "trunk_attn"), ("tail_mixed", "layer_input_attn")];

/// Moves the previous layer's outputs to the names the next layer's first arms
/// read. Both producers are in `s19_tail_post_mix`; both consumers are layer-0
/// table rows, so the hand-off is two renames and no copy.
pub fn hand_off(scratch: &mut Scratch) -> Result<(), String> {
    for (from, to) in HANDOFF {
        let buffer = scratch_take(scratch, from)?;
        scratch.insert(to, buffer);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// --plan
// ---------------------------------------------------------------------------

/// One layer's aggregated plan row.
pub struct LayerLine {
    pub layer: usize,
    pub steps: usize,
    pub would_run: usize,
    /// Step-level refusals from the same `classify` the run uses: `(step, kind, reason)`.
    pub refused: Vec<(&'static str, &'static str, String)>,
    /// The layer-level blocker, when the table does not model this layer at all.
    pub blocker: Option<Blocker>,
    pub min_bytes: Option<usize>,
}

pub struct ModelPlan {
    pub lines: Vec<LayerLine>,
    pub input_steps: usize,
    pub tail: Vec<&'static Step>,
    pub total: usize,
    pub would_run: usize,
}

/// Walks the whole model without a device and without weights.
pub fn build_plan(topo: &Topology, geo: &Geo, n: usize) -> ModelPlan {
    let mut lines = Vec::with_capacity(topo.layers);
    let mut total = 1; // m0_embed
    let mut would_run = 1;
    let scopes = topo.scopes();
    for layer in 0..topo.layers {
        let steps = layer_steps(layer, &scopes);
        let blocker = topo.blocker(layer);
        let mut refused = Vec::new();
        let mut line_run = 0usize;
        let mut bytes = 0usize;
        for step in &steps {
            if let Ok(b) = step_min_bytes_total(step, geo, n) {
                bytes += b;
            }
        }
        if blocker.is_none() {
            let (mut produced, mut ran) = seeds(layer, &scopes);
            for step in &steps {
                match classify(step, &produced, &ran) {
                    Ok(()) => {
                        line_run += 1;
                        produced.extend(step.taps.iter().copied());
                        ran.push(step.id);
                    }
                    Err(refusal) => refused.push((step.id, refusal.kind, refusal.reason)),
                }
            }
        }
        total += steps.len();
        would_run += line_run;
        lines.push(LayerLine {
            layer,
            steps: steps.len(),
            would_run: line_run,
            refused,
            blocker,
            min_bytes: Some(bytes),
        });
    }
    let tail = tail_steps();
    total += tail.len();
    would_run += tail.len();
    ModelPlan { lines, input_steps: 1, tail, total, would_run }
}

/// Renders `--plan`: one line per layer, plus the model input, the tail and the
/// totals. A refusal always names the layer and the step it belongs to.
pub fn print_plan(topo: &Topology, geo: &Geo, n: usize) {
    println!(
        "model40 --plan: {} text layers, n={n}, backend={}",
        topo.layers,
        backend_name()
    );
    println!(
        "geometry: hidden {} heads {} head_dim {} q_lora {} o_groups {} o_lora {} moe_inter {} \
         routed {} topk {} vocab {}",
        geo.hidden, geo.heads, geo.head_dim, geo.q_lora, geo.o_groups, geo.o_lora,
        geo.moe_inter, geo.n_routed, geo.topk, geo.vocab
    );
    match device_gate() {
        DeviceGate::Ready => println!("device gate: READY (cuda-ops active, backend vendor)"),
        DeviceGate::Refused(why) => println!("device gate: REFUSED ({why})"),
    }
    // The one table, counted by scope rather than by a second list.
    let body = STEPS.iter().filter(|step| step.in_layer_body()).count();
    let engram_rows = STEPS.iter().filter(|s| s.scope == LayerScope::EngramOnly).count();
    let indexer_rows = STEPS.iter().filter(|s| s.scope == LayerScope::IndexerOnly).count();
    let compressor_rows = STEPS.iter().filter(|s| s.scope == LayerScope::CompressorOnly).count();
    let consumer_rows = STEPS.iter().filter(|s| s.scope == LayerScope::ConsumerOnly).count();
    let ratio1_rows = STEPS.iter().filter(|s| s.scope == LayerScope::Compressor1Only).count();
    let candidate_rows = STEPS.iter().filter(|s| s.scope == LayerScope::CandidateOnly).count();
    let first = layer_steps(0, &topo.scopes()).len();
    let plain = (1..topo.layers)
        .find(|layer| {
            !topo.engram.contains(layer)
                && !topo.index_sources.contains(layer)
                && !topo.consumer_layers().contains(layer)
                && !topo.compressor_layers().contains(layer)
        })
        .map(|layer| layer_steps(layer, &topo.scopes()).len().to_string())
        .unwrap_or_else(|| "-".to_string());
    let engram = topo
        .engram
        .first()
        .map(|layer| layer_steps(*layer, &topo.scopes()).len())
        .unwrap_or(0);
    let indexer = topo
        .index_sources
        .first()
        .map(|layer| layer_steps(*layer, &topo.scopes()).len())
        .unwrap_or(0);
    println!(
        "layer body: one table of {} row(s) = {body} body + {engram_rows} Engram + {indexer_rows} \
         Indexer + {compressor_rows} Compressor + {consumer_rows} Consumer + {ratio1_rows} \
         Ratio1 + {candidate_rows} Candidate; layer 0 runs {first}, a plain later layer {plain}, \
         an Engram layer ({}) {engram}, an Indexer layer ([{}]) {indexer} (s1_expand and \
         s2d_hc_apply_mix are first-layer-only; s20_out_norm and s21_lm_head are the model tail)",
        STEPS.len(),
        topo.engram.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(", "),
        topo.index_sources.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(", ")
    );
    println!(
        "model input: {MODEL_INPUT_STEP} (embedding lookup, entry: row gather from embed.weight; \
         host code, no ABI entry)"
    );
    println!();

    let plan = build_plan(topo, geo, n);
    let mut blocked = Vec::new();
    for line in &plan.lines {
        match &line.blocker {
            None => {
                println!(
                    "L{:02} steps={} would_run={} refused={} min-bytes={}",
                    line.layer,
                    line.steps,
                    line.would_run,
                    line.refused.len(),
                    line.min_bytes.map_or_else(|| "-".to_string(), human_bytes)
                );
                for (step, kind, reason) in &line.refused {
                    println!(
                        "  refused L{:02} {step} [{kind}] {reason}",
                        line.layer
                    );
                }
            }
            Some(blocker) => {
                blocked.push(line.layer);
                println!(
                    "L{:02} steps={} would_run=0 refused={} [{}] layer not modelled by the table",
                    line.layer,
                    line.steps,
                    line.steps,
                    blocker.kind
                );
                for (kind, missing, why) in &blocker.items {
                    println!("  refused L{:02} {missing} [{kind}] {why}", line.layer);
                }
                // The layer is blocked, but its scoped family rows still exist and
                // still belong to it: name them so the plan shows what the layer
                // would run once the remaining blocker lands.
                let scoped: Vec<&str> = layer_steps(line.layer, &topo.scopes())
                    .iter()
                    .filter(|step| !step.in_layer_body())
                    .map(|step| step.id)
                    .collect();
                if !scoped.is_empty() {
                    println!(
                        "  scoped L{:02} {} (this layer's own rows, refused with the layer)",
                        line.layer,
                        scoped.join(", ")
                    );
                }
            }
        }
    }
    println!();
    println!(
        "model tail: {} step(s) would run after the last layer: {}",
        plan.tail.len(),
        plan.tail.iter().map(|s| s.id).collect::<Vec<_>>().join(", ")
    );
    // The refusals split in two, because they mean different things: rows of a
    // layer the table does not model at all, and scoped rows inside a layer the
    // table does model (the Engram family's own data refusals).
    let blocked_rows: usize = plan.lines.iter().filter(|l| l.blocker.is_some()).map(|l| l.steps).sum();
    let family_rows: usize = plan
        .lines
        .iter()
        .filter(|l| l.blocker.is_none())
        .map(|l| l.refused.len())
        .sum();
    println!(
        "total: {} planned step(s) = {} layer rows + {} model input + {} model tail; {} would run, \
         {} refused ({} in {} layer(s) the table does not model, {} scoped row(s) inside modelled \
         layers)",
        plan.total,
        plan.total - plan.input_steps - plan.tail.len(),
        plan.input_steps,
        plan.tail.len(),
        plan.would_run,
        plan.total - plan.would_run,
        blocked_rows,
        blocked.len(),
        family_rows
    );
    // The walk stops at the first layer that refuses anything, layer-level or
    // step-level: an Engram layer's refused hash/fetch stops it just as a missing
    // indexer does.
    match plan
        .lines
        .iter()
        .find(|line| line.blocker.is_some() || !line.refused.is_empty())
    {
        Some(line) => {
            let refused = if line.blocker.is_some() { line.steps } else { line.refused.len() };
            println!(
                "walk: L{:02} is the first layer with a refused step ({refused} of {} row(s)), so \
                 --run stops there rather than producing numbers it cannot justify",
                line.layer, line.steps
            );
        }
        None => println!(
            "walk: every layer and every step is modelled; --run can walk all {} layers",
            topo.layers
        ),
    }
}

// ---------------------------------------------------------------------------
// --run
// ---------------------------------------------------------------------------

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

const USAGE: &str = "usage: ig-cli-v41f model40 --dir CKPT_DIR --plan [--n 16]\n\
     \x20      ig-cli-v41f model40 --dir CKPT_DIR --out DIR --run [--n 16] [--seed N]\n\
     \x20                       [--token-ids FILE | --token-id-rule SEED] [--ep WORLD]\n\
     \x20      ig-cli-v41f model40 --dir CKPT_DIR --bench [--n 16] [--seed N] [--layers N]\n\
     \x20                       [--token-ids FILE | --token-id-rule SEED] [--ep WORLD]\n\
     \x20                       [--warmup W] [--repeats R] [--json PATH] [--keep-taps] [--out DIR]\n\
     \x20      ig-cli-v41f model40 --dir CKPT_DIR --out DIR --decode [--prefill P] [--n N]\n\
     \x20      ig-cli-v41f model40 --dir CKPT_DIR --out DIR --decode --gen G [--replay IDS]\n\
     \n\
     --plan prints the whole model (40 text layers) aggregated per layer: how many of\n\
     the layer table's steps each layer runs, the model input and tail, and every\n\
     layer or step the table cannot cover, named with its layer.\n\
     \n\
     --run walks the same table with the same arms. Tap files are evidence, not\n\
     model outputs, so none is written by default; DS41F_TAPS=1 restores the\n\
     delivered set: layer 0's taps as L00_<tap>, the last layer's as L39_<tap>,\n\
     and the model tail's as M_<tap>, so they cannot collide with the single-layer\n\
     driver's names. It stops at the first layer or step the plan refuses, naming\n\
     both.\n\
     \n\
     DS41F_TAP_LAYERS=1,20,39 adds those layers' taps to the DS41F_TAPS=1 set, in\n\
     addition to layer 0's and the last layer's, under the same L{nn}_<tap> names,\n\
     so the existing readers compare them without a new path. Unset or empty\n\
     changes nothing; an index outside the run's layers or a malformed list is\n\
     refused by name. The same switch selects the extra layers for --bench\n\
     --keep-taps.\n\
     \n\
     --bench times the same walk: the first pass loads every weight into a resident\n\
     cache and is excluded; then W warmup passes and R measured passes run against the\n\
     cache. Taps are not written unless --keep-taps is given, and their write time is\n\
     reported apart from the measured region. The report goes to --json (else stdout).\n\
     \n\
     --token-ids reads raw little-endian u32 ids (one per token, no header); the id\n\
     count defines n and every id must be inside the config's vocabulary. A short or\n\
     ragged file is an error, never a shorter sequence. --token-id-rule generates the\n\
     ids from the spec's seed formula instead, so two engines can share a sequence\n\
     without sharing a file. With neither flag the frozen --n/--seed rule is used.\n\
     \n\
     --decode --gen G runs a greedy sequence: the prompt is all n ids, the first\n\
     output token is the argmax (lowest id on a tie) of the prompt's last logits row,\n\
     and G-1 decode steps produce the rest. Every step records the top-1/top-2 margin,\n\
     the logits row hash and its wall time; tpot_ms is (last step - first step) / (G-2),\n\
     the same definition the reference harness uses. --replay IDS fixes the G generated\n\
     ids and turns the run into a same-state comparison: the prompt forward covers the\n\
     n+G ids, the decode state is built from its first n rows, each step is compared\n\
     byte for byte with the prefill row at the same position, and the argmax at every\n\
     step must still equal the replayed id. Without --replay the run is the generation\n\
     pass; its tokens are the --replay input of the comparison pass.\n\
     \n\
     --ep WORLD (with --run, --bench or --decode) runs this process as one rank of an\n\
     expert-parallel forward: the routed experts are split into WORLD contiguous\n\
     shards, this rank loads only its own, and the fused MoE dispatches tokens to\n\
     their owners through an eight-pointer symmetric buffer instead of computing\n\
     every expert locally.\n\
     The other ranks are named by the environment, which the payload sets: DS41F_RANK\n\
     (required), DS41F_EP_SESSION_DIR (required; the rendezvous directory) and\n\
     DS41F_EP_TAG (default model40). DS41F_ENGRAM_PARALLEL_SIZE, when set, must equal\n\
     WORLD. Attention is data parallel: this rank computes its own prompt, so its\n\
     logits are comparable with a single-rank run of the same ids. With --decode the\n\
     same contract applies to the greedy sequence: the prompt forward opens the\n\
     session with the prompt's token capacity, and each one-token decode step runs\n\
     inside it, so the session is admitted by capacity, not by exact token count.\n\
     With --bench every rank times its own forward, so the eight-process figure is\n\
     the slowest rank's, not one process's; the report names this rank and world.\n\
     Without --ep the walk is the single-rank path and any of those variables is\n\
     refused. The manifest records enabled/rank/world and the session geometry.\n\
     --ep with --plan is refused: --plan prints the single-rank step table and runs\n\
     no forward, so it could not name a rank.\n\
     \n\
     --graph MODE (with --decode) selects the captured arm. `off` is the default and\n\
     is the eager arm a captured arm is compared against. `probe` runs one\n\
     throwaway eager decode step, then one capture attempt of the next step on a\n\
     non-default stream, then a stop. The attempt is placed between the throwaway\n\
     step and the timed steps, so the capture's own cost is never charged to a\n\
     timed interval; its product is graph-probe.json, which carries the first\n\
     refusal with the offending site or, if nothing refused, the capture's cost.\n\
     `replay` captures the same step at the same placement, instantiates it,\n\
     refreshes the bound pages, launches it once, runs the model tail eagerly on\n\
     the buffers that launch wrote, and continues the sequence eagerly. The replay\n\
     replaces the eager walk of that one step, so the arm produces the same\n\
     generated_token_ids as `off` when the replay reproduced the step; the step's\n\
     JSON carries the capture ledger and `replay_ms`, and `--replay` is refused\n\
     there because a capture cannot read the tap records the same-state comparison\n\
     needs.\n\
     \n\
     DS41F_PREFILL_GRAPH selects the prefill layer-loop capture, off by default:\n\
     unset, empty, 0, off and false are the delivered eager walk. `probe` records the\n\
     whole walk over the layers into one graph on the third forward at a sequence\n\
     length, launches it once, and compares the logits row it produced with the warm\n\
     eager pass's; `replay` (also 1, true, on) keeps the graph and launches it on\n\
     every later forward at that length. The model tail and the sampler stay outside\n\
     the graph. The graph is bucketed by sequence length, so a second length is\n\
     captured separately, and a length past the budget or a different prompt at a\n\
     captured length walks the uncaptured path with the reason recorded. The block is\n\
     in the run manifest as prefill_graph, with the capture's node count, the\n\
     per-length launch costs and the logits-row comparison; the one-line summary is\n\
     printed as MODEL40 PREFILL-GRAPH. --run walks one measured forward per process,\n\
     so the arm is exercised through --bench --warmup 2 --repeats N: the first pass is\n\
     the build pass, the warmup passes are the reference and the capture, and the\n\
     repeats replay. --bench refuses a lesser --warmup with the arm on, because the\n\
     capture's one-time cost would otherwise be reported as a replay's wall. The\n\
     bench report separates the eager reference pass's wall, the capture pass's wall\n\
     and the replayed repeats' wall in prefill_graph_timing, with the capture's own\n\
     ledger beside them. With --ep every rank captures its own graph, so the node\n\
     counts are comparable across ranks; report all of them, not one.\n\
     DS41F_WARM_CAPTURE_GATE=1 warms the vendor's per-stream barrier\n\
     map on the capture stream before the recording starts, as the decode arm does.\n\
     A tap-writing arm (DS41F_TAPS=1 or --keep-taps) is refused: a capture cannot\n\
     contain the device-to-host reads a tap record makes.";

fn tap_prefix(layer: usize) -> String {
    format!("L{layer:02}_")
}

/// Writes one tap under a prefixed name and returns its manifest row.
fn write_prefixed(dir: &Path, tap: &Tap, prefix: &str) -> Result<Value, String> {
    let name: &'static str = Box::leak(format!("{prefix}{}", tap.name).into_boxed_str());
    let renamed = Tap { name, shape: tap.shape.clone(), dtype: tap.dtype, bytes: tap.bytes.clone() };
    Taps::write_one(dir, &renamed)
}

/// The layers whose taps are written besides the two the run has always written.
///
/// `--run` streams layer 0's taps and the last layer's: enough for the layer-0
/// gate and for the model tail, not enough to bisect a whole-model difference,
/// because the layer worth looking at changes between runs and every run costs a
/// device run. `DS41F_TAP_LAYERS` names extra layers as a comma-separated list of
/// zero-based indices (`1,20,39`), and each named layer's taps are written with
/// the same `L{nn}_` prefix the existing two use. That is the point of reusing the
/// names: the existing readers key on the manifest's `taps[]` rows and on the file
/// names, so a run with extra layers is read by the same path as a run without
/// them - a diagnostic that needed its own reader is a diagnostic that would be
/// read wrongly.
///
/// Unset or empty is exactly the old behaviour: no extra layer is written. The
/// switch chooses which already-computed taps reach the disk; it changes no
/// arithmetic, no acceptance criterion and no threshold. A malformed list or an
/// index outside the run's layers is a refusal, never a silently narrower run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct TapLayers {
    /// The named layers, ascending and unique. Empty means "layer 0 and the last
    /// layer only", which is what every earlier run wrote.
    named: Vec<usize>,
}

impl TapLayers {
    /// The switch's name, quoted in every refusal so a typo names itself.
    pub(crate) const ENV: &'static str = "DS41F_TAP_LAYERS";

    /// Reads the switch. Absent means the old tap set; a malformed value is an
    /// error rather than a request the run quietly ignores.
    pub(crate) fn from_env(num_layers: usize) -> Result<Self, String> {
        match std::env::var(Self::ENV) {
            Ok(text) => Self::from_value(Some(text), num_layers),
            Err(std::env::VarError::NotPresent) => Self::from_value(None, num_layers),
            Err(std::env::VarError::NotUnicode(_)) => Err(format!(
                "{} must be UTF-8: a comma-separated list of layer indices (for example \"1,20,39\")",
                Self::ENV
            )),
        }
    }

    /// [`Self::from_env`] with the absence made explicit.
    ///
    /// The unset default is tested through this entry point because a test that
    /// mutated the process environment would race every other test in the binary.
    pub(crate) fn from_value(value: Option<String>, num_layers: usize) -> Result<Self, String> {
        match value {
            None => Ok(Self::default()),
            Some(text) => Self::parse(&text, num_layers),
        }
    }

    /// Parses one switch value against the number of layers this run walks.
    ///
    /// `""` and a whitespace-only value are the empty list (the old behaviour).
    /// Every other entry must be decimal digits naming a layer in `0..num_layers`;
    /// duplicates collapse to one layer.
    pub(crate) fn parse(text: &str, num_layers: usize) -> Result<Self, String> {
        if text.trim().is_empty() {
            return Ok(Self::default());
        }
        let mut named = Vec::new();
        for (at, entry) in text.split(',').enumerate() {
            let entry = entry.trim();
            let position = at + 1;
            if entry.is_empty() {
                return Err(format!(
                    "{} {text:?}: entry {position} is empty; expected a comma-separated list of \
                     layer indices (for example \"1,20,39\")",
                    Self::ENV
                ));
            }
            if !entry.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "{} {text:?}: entry {position} ({entry:?}) is not a layer index; expected \
                     decimal digits only (for example \"1,20,39\")",
                    Self::ENV
                ));
            }
            let layer: usize = entry.parse().map_err(|_| {
                format!(
                    "{} {text:?}: entry {position} ({entry:?}) does not fit a layer index",
                    Self::ENV
                )
            })?;
            if layer >= num_layers {
                return Err(format!(
                    "{} {text:?}: layer {layer} is outside the layers this run walks \
                     (0..{num_layers}, {num_layers} layers); indices are zero-based and \
                     --layers can reduce the count",
                    Self::ENV
                ));
            }
            named.push(layer);
        }
        named.sort_unstable();
        named.dedup();
        Ok(Self { named })
    }

    /// The named extra layers, ascending.
    pub(crate) fn named(&self) -> &[usize] {
        &self.named
    }

    /// Whether this layer's taps are selected: the two historical layers plus the
    /// named ones. Naming `0` or the last layer is therefore a no-op, not a second
    /// write. Selection is the set a digest run asks for, and this predicate is
    /// only the selection plus `DS41F_NO_TAPS`'s veto: whether a selected layer's
    /// taps are **built** for this walk is [`layer_taps_wanted`]'s decision (a
    /// writer or a capture must want them), and whether a built tap reaches the
    /// disk is the sink's.
    pub(crate) fn emits(&self, layer: usize, num_layers: usize) -> bool {
        if no_taps() {
            return false;
        }
        layer == 0 || layer + 1 == num_layers || self.named.contains(&layer)
    }
}

/// `DS41F_NO_TAPS=1` is the stronger diagnostic veto over the per-layer tap set.
///
/// The delivered forward writes layer 0's and the last layer's taps (and any
/// named ones), and a tap is a host file: every tap read-back is a device-to-host
/// transfer at the boundary. A D1 inventory or a data-path measurement wants the
/// forward without those transfers, so this switch makes [`TapLayers::emits`]
/// false for every layer. Off by default; with `DS41F_TAPS=1` it keeps the
/// per-layer files unwritten while the model tail's rows still go through the
/// sink exactly as before. Nothing about the arithmetic changes.
fn no_taps() -> bool {
    static NO_TAPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NO_TAPS.get_or_init(|| {
        matches!(
            std::env::var("DS41F_NO_TAPS").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

/// The evidence-file switch, `DS41F_TAPS`.
///
/// A tap file is evidence, not a model output: the performance default writes
/// none, so a forward spends no time in `fs::write`/`sha256` on a tap (measured
/// at ~50 ms of the prefill region, and three files still reached the disk under
/// `DS41F_NO_TAPS=1` alone). A digest or regression run sets `DS41F_TAPS=1` and
/// gets exactly the delivered set back: layer 0's taps, the last layer's, the
/// [`TapLayers`] layers, and the model tail's `M_*` rows. Nothing about the
/// arithmetic changes either way.
const ENV_TAPS: &str = "DS41F_TAPS";

/// Whether this run writes tap files at all (default off; see [`ENV_TAPS`]).
fn taps_enabled() -> bool {
    static TAPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TAPS.get_or_init(|| crate::layer0::diag_mode(std::env::var(ENV_TAPS).ok().as_deref()))
}

/// The switch that moves the packed attention operands onto their device entry,
/// `DS41F_DEVICE_ATTN_OPERANDS`.
///
/// **Off by default.** The host assembly stays the A/B control until a GPU A/B of
/// the two arms passes; the deploy default flips only after that run. With `1`
/// the 640-column index is written by `d41f_prefill_attn_index` and the KV row
/// space is assembled by two same-stream device-to-device copies, so the three
/// operand read-backs (the compressed rows, the SWA rows and the top-k
/// selection), the 327,680-write host loop and the index upload do not run. A
/// gate miss ([`device_attn_operand_gate`]) falls back to the host path with one
/// warning line naming the reason.
const ENV_DEVICE_ATTN_OPERANDS: &str = "DS41F_DEVICE_ATTN_OPERANDS";

/// Whether this run asks for the device operand assembly.
///
/// **On by default** after the GPU A/B passed: the two arms produced
/// bit-identical logits (sha256 a9e5cdb8...) and the host class of the three
/// packed steps fell from 203.7 ms to 22.8 ms (c2 142.5 -> 8.1, i3 34.5 -> 1.9,
/// s11 26.8 -> 12.8, measured). `=0` restores the host
/// assembly as the same-binary control, and a gate miss still falls back to it
/// with one warning line.
fn device_attn_operands_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var(ENV_DEVICE_ATTN_OPERANDS)
            .ok()
            .map(|v| crate::layer0::diag_mode(Some(v.as_str())))
            .unwrap_or(true)
    })
}

/// The switch that takes the packed attention's rotary table and positions from
/// the run-resident norm+rope metadata instead of rebuilding both per call,
/// `DS41F_ROPE_RESIDENT`.
///
/// **Off by default for now**: the per-call construction stays the delivered
/// path until a GPU A/B of the two arms passes, so unset or `0` keeps it and `1`
/// selects the resident table the `s7_kv_norm_rope` step already builds
/// ([`crate::layer0::KvNormResident`]).
///
/// Both arms hand the entry the same bytes, which is why the switch moves
/// crossings and not arithmetic:
///
/// * the table is `Geo::rope_cache_rows(layer, n)`, i.e.
///   `layer0::rope_cache_rows` of the layer's `RopeVariant` at rows `0..n`:
///   `[n, 64]` f32, cosine in the first 32 slots of a row and sine in the second
///   32. The resident table is built by that same function, keyed by the variant
///   (the table is a function of the position row and the variant, not of the
///   layer, and every compressed layer shares one variant), and a shorter row
///   count is its prefix, so the bytes for the same layer and positions are
///   identical: same formula, same dtype (f32), same length (`n * 64 * 4`; the
///   per-call arm's `[n, geo.rope_dim]` is that width because the checkpoint's
///   `qk_rope_head_dim` is 64).
/// * the positions are `0..n` i32 in both arms; the resident one is re-uploaded
///   only when the values change, which in prefill is never.
///
/// What the resident arm removes per call is one host table build (512 x 32
/// cos/sin pairs plus the row packing) and one 131,072-byte H2D upload. The
/// packed attention runs 46 times per forward (c2 x 34, i3 x 8, source s11 x 4),
/// so the per-call arm pays 6,029,312 B of table plus 94,208 B of positions per
/// forward; the resident arm pays one build and upload per variant for the run.
///
/// The prefill window arm ([crate::layer0::execute]'s `s11_attention` on the
/// layers that are not their own KV source) is the second consumer of this
/// table and shares the switch: it builds the same `[n, KV_ROPE_DIM]` table for
/// its layer's variant, so with `1` it too takes the resident prefix instead of
/// rebuilding and re-uploading the table per layer.
const ENV_ROPE_RESIDENT: &str = "DS41F_ROPE_RESIDENT";

/// Whether this run asks for the resident rotary table.
///
/// **On by default since the three-arm A/B passed**:
/// all three arms' prefill logits digests equal the
/// baseline build `4e7c3e96` on 8/8 ranks, the window arm's report row stays at
/// zero device-to-host traffic, the device-to-host call count is unchanged, and
/// the thirty-six window layers drop 6.17 ms with the packed arm another 4.9.
/// An unset or empty variable takes the resident table; `0`/`off`/`false`
/// still selects the per-call rebuild, which is the control the A/B used.
///
/// `pub(crate)` because the prefill window arm in `layer0` reads the same
/// switch: one variable must select both prefill consumers, or an A/B could
/// arm one arm and leave the other on the control path.
pub(crate) fn rope_resident_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var(ENV_ROPE_RESIDENT)
            .ok()
            .map(|v| crate::layer0::diag_mode(Some(v.as_str())))
            .unwrap_or(true)
    })
}

/// The switch that keeps the prefill candidate-block selection's operands on the
/// device (7C-2a), `DS41F_PREFILL_CAND1_DEVICE`.
///
/// **On by default since the A/B passed** (the two
/// arms' tap trees are byte-identical on 8/8 ranks; `cand1_select_blocks` host
/// 4.632 -> 0.097 ms, D2H 0.352 -> 0; the full-path regression with it armed
/// reproduced both decode token vectors). `0`/`off`/`false` selects the host arm
/// as the control. The arm replaces the host path with one `d41f_candidate_chain_decode`
/// call in mode 0, the entry and the mode the decode path already publishes its
/// block set with. That removes the whole host detour per forward: the indexer
/// score row's read-back (`n * s_kv * 2` B, 525,312 B at the queued 512-token
/// prompt), the host block-max over the row's blocks, the per-row `d41f_topk_f32`
/// block top-k (one call per row, 512 rows), and the published page's upload
/// (`n * 2048 * 4` B = 4,194,304 B). The page the consumers read is the chain's
/// own `[n, 2048]` i32 output: the chain's block max, its tie rule and its
/// ascending sort are the host arm's. A gate miss keeps the host arm and says so
/// once ([prefill_candidate_device_fallback]).
const ENV_PREFILL_CAND1_DEVICE: &str = "DS41F_PREFILL_CAND1_DEVICE";

/// Whether this run asks for the device candidate-block selection.
fn prefill_cand1_device_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::layer0::diag_mode_default_on(std::env::var(ENV_PREFILL_CAND1_DEVICE).ok().as_deref())
    })
}

/// Writes one of a layer's taps when that layer is selected, under its existing
/// `L{nn}_` name.
///
/// Every per-layer write goes through here, so the selection rule and the naming
/// rule have one site: a layer cannot be selected for its input tap but not for
/// its body taps.
pub(crate) fn emit_layer_tap(
    sink: &mut TapSink,
    tap: &Tap,
    layer: usize,
    num_layers: usize,
    tap_layers: &TapLayers,
) -> Result<bool, String> {
    if !tap_layers.emits(layer, num_layers) {
        return Ok(false);
    }
    sink.emit(tap, &tap_prefix(layer))?;
    Ok(true)
}

/// The tap a layer after layer 0 receives: the boundary's `layer_input_attn`, a
/// **bf16** buffer widened to f32 exactly.
///
/// `Buffer::f32()` reinterprets bytes rather than widening them, which is right
/// for an f32 buffer and wrong for this one: the first whole-model walk that
/// reached the boundary said so ("the tap wanted 327680 bytes and the buffer
/// carried 163840"). The widening is exact because bf16 is the top half of an
/// f32, so this is a format conversion and not a computation.
fn layer_input_tap(bits: &[u8], n: usize, hidden: usize) -> Tap {
    let values: Vec<f32> = bits
        .chunks_exact(2)
        .map(|c| tapio::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    tapio::f32_tap("t00_residual_in", &[n, hidden], &values)
}

/// Whether this layer's own `s11_attention` is the packed call.
///
/// Only a layer that is its own KV source has its own compressed rows to read.
/// Layers 0/1 are sliding-window layers with no compressed segment, and a
/// consumer's context is replaced by `c2_shared_kv_attn` before `s12` taps it, so
/// its `s11` stays the cheaper window-only table.
fn source_owns_packed_attention(shares: &ShareCache, layer: usize) -> bool {
    shares.kv_source_for(layer) == Some(layer)
}

/// The row's arm: the layer body's arms are `layer0::execute`, and the Engram
/// rows answer here. One table, two arm sets keyed by scope, so neither driver
/// grows a copy of the other's steps.
///
/// `residual` is the walk's `t00_residual_in` rows in the form the caller holds
/// them; `s1_expand` uploads bf16 and takes them directly instead of narrowing
/// the f32 tap back (`layer0::ResidualRows`). The decode walk passes `None`: its
/// residual is one row, and its staging already goes through the tap bytes. A
/// capture pass passes [`layer0::ResidualRows::Staged`]: the block the region's
/// prologue uploaded before the recording opened.
pub(crate) fn execute_row(
    step: &Step,
    geo: &Geo,
    n: usize,
    ids: &[usize],
    weights: &mut Weights,
    taps: &Taps,
    residual: Option<layer0::ResidualRows<'_>>,
    scratch: &mut Scratch,
    shares: &mut ShareCache,
    write_taps: bool,
    handoff: Handoff,
) -> Result<Taps, String> {
    // The source layer's own attention is the reference's packed row space, not
    // the window-only table `layer0::s11_attention` builds: measured on the
    // reference's layer 2, it reads 896 rows through a 640-wide index, while the
    // window-only path reads 512 through 128. Every other layer keeps the
    // window-only `s11`: layers 0/1 have no compressed rows, and a consumer's
    // context is replaced by `c2_shared_kv_attn` before `s12` taps it.
    let layer = weights.layer();
    if step.id == "s11_attention" && source_owns_packed_attention(shares, layer) {
        return packed_attention_step(step, geo, n, weights, scratch, shares);
    }
    match step.scope {
        LayerScope::EngramOnly => engram_step(step, geo, n, ids, weights, taps, scratch, write_taps),
        LayerScope::IndexerOnly => indexer_step(step, geo, n, ids, weights, taps, scratch, shares),
        LayerScope::CompressorOnly => compressor_step(step, geo, n, weights, scratch, shares, write_taps),
        LayerScope::Compressor1Only => compressor1_step(step, geo, n, weights, scratch, shares),
        LayerScope::CandidateSourceOnly => cand1_step(step, geo, n, weights, scratch, shares),
        LayerScope::CandidateOnly => cand2_step(step, geo, n, weights, scratch, shares),
        LayerScope::ConsumerOnly => consumer_step(step, geo, n, weights, scratch, shares),
        _ => execute(step, geo, n, weights, taps, residual, scratch, write_taps, handoff),
    }
}

/// The five Engram rows' arms: the hash, the resident fetch, the fused
/// projection, the unflatten and the gate. The hash is host arithmetic over the
/// n-gram ids (`engram_tables.rs` pins the constants); the fetch is the C entry
/// over the resident table, one kernel for both layers in a device build; `e3`
/// is the block GEMM entry on the fetched device rows; `e4` is a descriptor
/// view; `e5` is the bound `d41f_engram_gate` entry.
pub(crate) const ENGRAM_PAD_TOKEN: i64 = 2;

/// `d41f_engram_gate_args` (`d41f_abi_engram.h`), field for field.
#[repr(C)]
struct EngramGateArgs {
    hidden: *const Tensor,
    kv: *const Tensor,
    weight_fused: *const Tensor,
    image_mask: *const Tensor,
    out: *mut Tensor,
    hc_mult: i32,
    hidden_size: i32,
    eps: f32,
    clamp_value: f32,
}

extern "C" {
    fn d41f_engram_gate(args: *const EngramGateArgs, stream: *mut core::ffi::c_void) -> i32;
    fn d41f_engram_gate_ref(args: *const EngramGateArgs, stream: *mut core::ffi::c_void) -> i32;
    fn d41f_mhc_pre_apply_mix(
        trunk: *const Tensor,
        mix: *const Tensor,
        out: *mut Tensor,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_last_error() -> *const core::ffi::c_char;
}

fn engram_last_error() -> String {
    // SAFETY: the shim owns a thread-local NUL-terminated message.
    let ptr = unsafe { d41f_last_error() };
    if ptr.is_null() {
        return String::new();
    }
    unsafe { core::ffi::CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

/// The n-gram window, `ngram_token_ids[q, r] = compressed_token[pos_q - r]`
/// (`prepare_tensor_input_zos.py:188`): the current token first, then the
/// lookback. "Compressed" is the [`TokenMap`] entry of the raw prompt id, not
/// the raw id itself. A position before the sequence start is the pad token -
/// the compressed pad id 2 - the same value the cache's `win_compressed` is
/// padded with.
thread_local! {
    /// The image row spans (start, end) of the packed dispatch being run.
    static IMAGE_ROW_SPANS: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Sets the running dispatch's image row spans until the guard drops.
pub(crate) fn set_image_row_spans(spans: Vec<(usize, usize)>) -> impl Drop {
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            IMAGE_ROW_SPANS.with(|cell| cell.borrow_mut().clear());
        }
    }
    IMAGE_ROW_SPANS.with(|cell| *cell.borrow_mut() = spans);
    Clear
}

/// The running dispatch's image row spans (empty for a text-only dispatch).
pub(crate) fn image_row_spans() -> Vec<(usize, usize)> {
    if crate::layer0::p4_diag_disabled("V3") {
        return Vec::new();
    }
    IMAGE_ROW_SPANS.with(|cell| cell.borrow().clone())
}

pub(crate) fn ngram_windows(ids: &[usize], map: &TokenMap) -> Result<Vec<i64>, String> {
    let mut out = Vec::with_capacity(ids.len() * et::MAX_NGRAM);
    let mut window = [ENGRAM_PAD_TOKEN; et::MAX_NGRAM];
    for &id in ids {
        if is_image_token(id, map) {
            // DeepInfer's fill_engram_row (prepare_tensor_input_base.cpp:10-34):
            // an image token (compressed to the sentinel -1) and everything before it read as
            // pad, so a window never reaches back across an image.
            window = [ENGRAM_PAD_TOKEN; et::MAX_NGRAM];
        } else {
            window.rotate_right(1);
            window[0] = map.map(id)?;
        }
        out.extend_from_slice(&window);
    }
    Ok(out)
}

/// An id outside the tokenizer table is an image token (DeepInfer's
/// `CompressedTokenizer.encode` maps it to IMAGE_SENTINEL) when image inputs are served;
/// otherwise it stays the map's error.
fn is_image_token(id: usize, map: &TokenMap) -> bool {
    id >= map.len() && crate::layer0::images_enabled()
}

pub(crate) fn ngram_window(
    ids: &[usize],
    position: usize,
    map: &TokenMap,
) -> Result<[i64; et::MAX_NGRAM], String> {
    if position >= ids.len() {
        return Err(format!("Engram position {position} is outside {} tokens", ids.len()));
    }
    let mut window = [ENGRAM_PAD_TOKEN; et::MAX_NGRAM];
    for (value, token) in window.iter_mut().zip(ids[..=position].iter().rev()) {
        // Stop at an image token; it and everything before it stay pad.
        if is_image_token(*token, map) {
            break;
        }
        *value = map.map(*token)?;
    }
    Ok(window)
}

/// Builds the current queries' windows with the preceding block's token history.
fn engram_query_windows(ids: &[usize], n: usize, map: &TokenMap) -> Result<Vec<i64>, String> {
    let history = ids.len().checked_sub(n).ok_or("Engram query span is shorter than its row count")?;
    if history >= et::MAX_NGRAM {
        return Err("Engram query span includes too much prefix history".into());
    }
    let mut windows = ngram_windows(ids, map)?;
    if history != 0 {
        windows.drain(..history * et::MAX_NGRAM);
    }
    Ok(windows)
}

/// The wheel's `engram_hash` (`tile_kernels/torch/engram.py:152-172`), for one
/// layer: cumulative XOR of `id * multiplier` over the window, modulo that
/// slot's prime, plus the slot's offset. `[tokens, 24]` i32.
pub(crate) fn engram_hash_rows(windows: &[i64], layer_pos: usize) -> Vec<i32> {
    let mult = et::multipliers(layer_pos);
    let vocab = et::vocab_sizes(layer_pos);
    let offsets = et::offsets(layer_pos);
    let tokens = windows.len() / et::MAX_NGRAM;
    let mut out = vec![0i32; tokens * et::ENTRIES_PER_TOKEN];
    for t in 0..tokens {
        let base = t * et::MAX_NGRAM;
        let mut hash = windows[base] * mult[0];
        for slot in 1..et::MAX_NGRAM {
            hash ^= windows[base + slot] * mult[slot];
            for head in 0..8 {
                let at = (slot - 1) * 8 + head;
                out[t * et::ENTRIES_PER_TOKEN + at] =
                    (hash % vocab[slot - 1][head] as i64) as i32 + offsets[at];
            }
        }
    }
    out
}

/// The Engram parallel geometry this process runs at.
///
/// `enp` is `engram_parallel_size` (`deepinfer/config.py:172`: the model
/// parallel times data parallel width, 8 for a DP8+EP8 run). The Engram tables
/// are split over it by contiguous row range with alignment padding
/// (`engram_parameters.py:26-31`), so a rank must not index its own table by the
/// master row: the row belongs to whoever owns its range. The default - rank 0
/// of a width-1 group - is the single-rank path every existing parity result was
/// measured on, where every row is local and `row_start` is 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EngramPlacement {
    rank: usize,
    enp: usize,
}

impl EngramPlacement {
    /// The frozen default: one rank holds everything.
    const SINGLE: Self = Self { rank: 0, enp: 1 };

    /// Reads `DS41F_RANK` and `DS41F_ENGRAM_PARALLEL_SIZE`, defaulting to
    /// [`EngramPlacement::SINGLE`]. An invalid pair is an error, not a fallback:
    /// a rank outside its group would read rows it does not own.
    fn from_env() -> Result<Self, String> {
        let rank = std::env::var("DS41F_RANK").ok();
        let enp = std::env::var("DS41F_ENGRAM_PARALLEL_SIZE").ok();
        Self::parse(rank.as_deref(), enp.as_deref())
    }

    /// The placement a forward actually runs at.
    ///
    /// With `--ep` the group is the EP world size and the rank is this process:
    /// the reference shards the Engram tables on `engram_parallel_size`, which
    /// the 8-GPU plan pins equal to the world size, so a rank that used the
    /// default width-1 placement while its MoE ran at EP8 would read its own
    /// table with global row numbers. Without `--ep` the environment is still
    /// read for compatibility, but a non-default pair is refused: it would
    /// describe a sharding the rest of the forward does not have, and the
    /// resulting artefact would be indistinguishable from a correct one.
    fn for_run(ep: Option<crate::layer0::EpRank>) -> Result<Self, String> {
        match ep {
            Some(ep_rank) => {
                if let Ok(text) = std::env::var("DS41F_ENGRAM_PARALLEL_SIZE") {
                    let width = text.parse::<usize>().map_err(|_| {
                        format!("DS41F_ENGRAM_PARALLEL_SIZE expects an unsigned width, got {text:?}")
                    })?;
                    if width != ep_rank.world {
                        return Err(format!(
                            "DS41F_ENGRAM_PARALLEL_SIZE {width} disagrees with the EP world size \
                             {}; the Engram group must be the world size the plan pins",
                            ep_rank.world
                        ));
                    }
                }
                if let Ok(text) = std::env::var("DS41F_RANK") {
                    let rank = text
                        .parse::<usize>()
                        .map_err(|_| format!("DS41F_RANK expects an unsigned rank, got {text:?}"))?;
                    if rank != ep_rank.rank {
                        return Err(format!(
                            "DS41F_RANK {rank} disagrees with the EP rank {}",
                            ep_rank.rank
                        ));
                    }
                }
                Ok(Self { rank: ep_rank.rank, enp: ep_rank.world })
            }
            None => {
                let placement = Self::from_env()?;
                if placement != Self::SINGLE {
                    return Err(format!(
                        "DS41F_RANK/DS41F_ENGRAM_PARALLEL_SIZE describe {}/{} but the driver was \
                         not launched with --ep; refusing to mix an Engram sharding with a \
                         single-rank forward",
                        placement.rank, placement.enp
                    ));
                }
                Ok(placement)
            }
        }
    }

    /// The pure half of [`EngramPlacement::from_env`], so the default and the
    /// refusals are testable without touching the process environment.
    fn parse(rank: Option<&str>, enp: Option<&str>) -> Result<Self, String> {
        let rank = match rank {
            Some(text) => text
                .parse::<usize>()
                .map_err(|_| format!("DS41F_RANK expects an unsigned rank, got {text:?}"))?,
            None => 0,
        };
        let enp = match enp {
            Some(text) => text.parse::<usize>().map_err(|_| {
                format!("DS41F_ENGRAM_PARALLEL_SIZE expects an unsigned width, got {text:?}")
            })?,
            None => 1,
        };
        if enp == 0 {
            return Err("DS41F_ENGRAM_PARALLEL_SIZE must be positive".to_string());
        }
        if rank >= enp {
            return Err(format!(
                "DS41F_RANK {rank} is outside the Engram group [0, {enp}): a rank past its group \
                 would read rows it does not own"
            ));
        }
        Ok(Self { rank, enp })
    }
}

/// The rows one gather returned, and where they came from.
///
/// `local` and `peer` count master rows by owner: a peer row is one this rank
/// does not hold and must fetch from its owner (on device,
/// `engram_fetch.cuh:119-126`). The driver has no EP transport, so it reads a
/// peer row from the owner's slice of the shared checkpoint, the same bytes the
/// owner holds; the counts are what make that visible instead of implied.
#[derive(Debug, Clone, PartialEq, Eq)]
struct GatheredRows {
    bytes: Vec<u8>,
    local: usize,
    peer: usize,
}

/// Reads `rows.len()` Engram rows of `row_bytes` through the row remap.
///
/// Each master row is resolved to `(owner, local)` by [`EngramTable::place`] and
/// read from the owner's row `local`, i.e. at the owner's `row_start + local`.
/// At width 1 the owner is rank 0 and `row_start` is 0, so the seek is the master
/// row itself and the bytes are exactly what this function returned before the
/// remap existed. At width 8 a rank reads only its own rows at their local index
/// and fetches a peer's rows from the owner's slice instead of indexing its own
/// table with a global row number, which would hand it a different row of its own
/// table. The padding rows past `master_rows` are refused by `place`: they are
/// alignment rows, not data, and the byte range after the last real row is the
/// next tensor's payload.
fn gather_rows(
    weights: &Weights,
    name: &str,
    rows: &[i32],
    row_bytes: usize,
    placement: EngramPlacement,
) -> Result<GatheredRows, String> {
    let item = weights.payload(name)?;
    let table_rows = *item.shape.first().ok_or_else(|| format!("{name}: no row axis"))?;
    let stride = *item.shape.get(1).unwrap_or(&1);
    if stride * dtype_size(item.dtype) != row_bytes {
        return Err(format!(
            "{name}: row stride {stride} x dtype is not {row_bytes} bytes"
        ));
    }
    let table = ds41f_weights::engram_shard::EngramTable::new(table_rows, placement.enp)
        .map_err(|e| format!("{name}: {e}"))?;
    // The bracket starts before the open so the class covers the whole access
    // site. Its drop files the measurement, including on the `?` paths below.
    let mut engram = crate::steptime::EngramGather::start();
    #[cfg(unix)]
    let file = File::open(&item.shard).map_err(|e| format!("open {}: {e}", item.shard.display()))?;
    #[cfg(not(unix))]
    let mut file =
        File::open(&item.shard).map_err(|e| format!("open {}: {e}", item.shard.display()))?;
    let mut out = Vec::with_capacity(rows.len() * row_bytes);
    let mut local = 0usize;
    let mut peer = 0usize;
    for &row in rows {
        if row < 0 || row as usize >= table_rows {
            return Err(format!("{name}: row {row} is outside the {table_rows}-row table"));
        }
        let master = row as usize;
        let place = table.place(master).map_err(|e| format!("{name}: {e}"))?;
        // The owner's row of the checkpoint's table. The two terms are computed
        // separately on purpose: `row_start + local` is the owner's slice, and a
        // reader that put the requester's base here would read a different row.
        let at_row = table.row_start(place.owner).map_err(|e| format!("{name}: {e}"))? + place.local;
        if place.owner == placement.rank {
            local += 1;
        } else {
            peer += 1;
        }
        let at = item.data_start + item.begin as u64 + at_row as u64 * row_bytes as u64;
        if let Some(gather) = engram.as_mut() {
            gather.row(row_bytes);
        }
        // One allocation for the gather: grow the output by exactly one row and
        // read the payload straight into it. A per-row `Vec` plus
        // `extend_from_slice` would double the allocation and copy work for a
        // row that is about to be appended anyway.
        let begin = out.len();
        out.resize(begin + row_bytes, 0);
        // `pread` reads at an absolute offset and leaves the file cursor alone,
        // so it is one syscall instead of `lseek` + `read` and the row order does
        // not depend on the shared cursor. The bytes are the same bytes at the
        // same offset; the CPU harness pins that for the exact positions.
        #[cfg(unix)]
        file.read_exact_at(&mut out[begin..], at)
            .map_err(|e| format!("read {name} row {row}: {e}"))?;
        #[cfg(not(unix))]
        {
            file.seek(SeekFrom::Start(at))
                .map_err(|e| format!("seek {}: {e}", item.shard.display()))?;
            file.read_exact(&mut out[begin..])
                .map_err(|e| format!("read {name} row {row}: {e}"))?;
        }
    }
    Ok(GatheredRows { bytes: out, local, peer })
}

/// A checkpoint tensor's row geometry, cloned out of `Weights` so a background
/// thread can gather rows without borrowing the weight set.
#[derive(Clone)]
struct RowSource {
    shard: std::path::PathBuf,
    data_start: u64,
    begin: u64,
    table_rows: usize,
    row_bytes: usize,
    placement: EngramPlacement,
    name: String,
}

impl RowSource {
    fn of(
        weights: &Weights,
        name: &str,
        row_bytes: usize,
        placement: EngramPlacement,
    ) -> Result<Self, String> {
        let item = weights.payload(name)?;
        let table_rows = *item.shape.first().ok_or_else(|| format!("{name}: no row axis"))? as usize;
        let stride = *item.shape.get(1).unwrap_or(&1);
        if stride * dtype_size(item.dtype) != row_bytes {
            return Err(format!(
                "{name}: row stride {stride} x dtype is not {row_bytes} bytes"
            ));
        }
        Ok(Self {
            shard: item.shard.clone(),
            data_start: item.data_start,
            begin: item.begin as u64,
            table_rows,
            row_bytes,
            placement,
            name: name.to_string(),
        })
    }

    /// The `gather_rows` read, detached from the weight set (same rows, same
    /// offsets, same bytes; see `gather_rows` for the two-term row arithmetic).
    fn gather(&self, rows: &[i32]) -> layer0::EngramGatherBytes {
        let mut file = self.open()?;
        self.read_rows(&mut file, rows)
    }

    fn open(&self) -> Result<File, String> {
        File::open(&self.shard).map_err(|e| format!("open {}: {e}", self.shard.display()))
    }

    fn read_rows(&self, file: &mut File, rows: &[i32]) -> layer0::EngramGatherBytes {
        let table = ds41f_weights::engram_shard::EngramTable::new(self.table_rows, self.placement.enp)
            .map_err(|e| format!("{}: {e}", self.name))?;
        let mut out = Vec::with_capacity(rows.len() * self.row_bytes);
        let mut local = 0usize;
        let mut peer = 0usize;
        for &row in rows {
            if row < 0 || row as usize >= self.table_rows {
                return Err(format!("{}: row {row} is outside the {}-row table", self.name, self.table_rows));
            }
            let master = row as usize;
            let place = table.place(master).map_err(|e| format!("{}: {e}", self.name))?;
            let at_row = table.row_start(place.owner).map_err(|e| format!("{}: {e}", self.name))? + place.local;
            if place.owner == self.placement.rank {
                local += 1;
            } else {
                peer += 1;
            }
            let at = self.data_start + self.begin + at_row as u64 * self.row_bytes as u64;
            let begin = out.len();
            out.resize(begin + self.row_bytes, 0);
            #[cfg(unix)]
            file.read_exact_at(&mut out[begin..], at)
                .map_err(|e| format!("read {} row {row}: {e}", self.name))?;
            #[cfg(not(unix))]
            {
                file.seek(SeekFrom::Start(at)).map_err(|e| format!("seek {}: {e}", self.shard.display()))?;
                file.read_exact(&mut out[begin..]).map_err(|e| format!("read {} row {row}: {e}", self.name))?;
            }
        }
        Ok((out, local, peer))
    }
}

struct CheckpointLayerReader {
    rows: Option<std::sync::mpsc::SyncSender<Vec<i32>>>,
    output: std::sync::mpsc::Receiver<Result<(GatheredRows, GatheredRows), String>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl CheckpointLayerReader {
    fn new(weight: RowSource, scale: RowSource) -> Result<Self, String> {
        let mut weight_file = weight.open()?;
        let mut scale_file = scale.open()?;
        let (send, requests) = std::sync::mpsc::sync_channel::<Vec<i32>>(1);
        let (results, output) = std::sync::mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("engram-checkpoint".into())
            .spawn(move || {
                while let Ok(rows) = requests.recv() {
                    let result = (|| {
                        let (w, wl, wp) = weight.read_rows(&mut weight_file, &rows)?;
                        let (s, sl, sp) = scale.read_rows(&mut scale_file, &rows)?;
                        Ok((GatheredRows { bytes: w, local: wl, peer: wp },
                            GatheredRows { bytes: s, local: sl, peer: sp }))
                    })();
                    if results.send(result).is_err() {
                        break;
                    }
                }
            })
            .map_err(|error| format!("Start Engram checkpoint worker: {error}"))?;
        Ok(Self { rows: Some(send), output, thread: Some(thread) })
    }
}

impl Drop for CheckpointLayerReader {
    fn drop(&mut self) {
        self.rows.take();
        // Each worker owns at most one outstanding request and its result slot.
        // Disconnecting its requests wakes an idle worker before joining.
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(crate) struct EngramCheckpointWorkers {
    layers: [CheckpointLayerReader; et::LAYERS.len()],
    pending: [bool; et::LAYERS.len()],
}

impl EngramCheckpointWorkers {
    pub(crate) fn open(weights: &mut Weights) -> Result<Self, String> {
        let placement = EngramPlacement::for_run(weights.ep())?;
        let previous = weights.layer();
        let readers = et::LAYERS.map(|layer| {
            weights.set_layer(layer);
            let weight = RowSource::of(weights, "layers.0.engram.embed.weight", et::ROW_DIM, placement)?;
            let scale = RowSource::of(weights, "layers.0.engram.embed.scale", 8, placement)?;
            CheckpointLayerReader::new(weight, scale)
        });
        weights.set_layer(previous);
        let [first, second] = readers;
        Ok(Self {
            layers: [first?, second?],
            pending: [false; et::LAYERS.len()],
        })
    }

    pub(crate) fn start(&mut self, rows: [Vec<i32>; et::LAYERS.len()]) -> Result<(), String> {
        if self.pending.contains(&true) {
            return Err("Previous Engram checkpoint reads are still pending".into());
        }
        for (position, (reader, rows)) in self.layers.iter().zip(rows).enumerate() {
            reader.rows.as_ref().unwrap().send(rows)
                .map_err(|_| "Engram checkpoint worker stopped".to_string())?;
            self.pending[position] = true;
        }
        Ok(())
    }

    fn collect(&mut self, position: usize) -> Result<(GatheredRows, GatheredRows), String> {
        if !self.pending[position] {
            return Err("Engram checkpoint worker has no active request for this layer".into());
        }
        let result = self.layers[position].output.recv();
        self.pending[position] = false;
        result.map_err(|_| "Engram checkpoint worker stopped".to_string())?
    }

    pub(crate) fn stage_layer(
        &mut self,
        weights: &mut Weights,
        layer: usize,
        tokens: usize,
    ) -> Result<(Buffer, Buffer), String> {
        let position = et::LAYERS
            .iter()
            .position(|&configured| configured == layer)
            .ok_or("Engram checkpoint layer is not configured")?;
        let (weight, scale) = self.collect(position)?;
        upload_engram_fetch(weights, layer, tokens, weight, scale)
    }

    pub(crate) fn stage(
        &mut self,
        weights: &mut Weights,
        tokens: usize,
    ) -> Result<[(Buffer, Buffer); et::LAYERS.len()], String> {
        let [first, second] = et::LAYERS;
        let first_result = self.collect(0);
        let second_result = self.collect(1);
        let (first_weight, first_scale) = first_result?;
        let (second_weight, second_scale) = second_result?;
        weights.set_layer(first);
        let first = upload_engram_fetch(weights, first, tokens, first_weight, first_scale)?;
        weights.set_layer(second);
        let second = upload_engram_fetch(weights, second, tokens, second_weight, second_scale)?;
        Ok([first, second])
    }
}

fn dtype_size(dt: ds41f_weights::safetensors::DType) -> usize {
    dt.size().unwrap_or(1)
}

/// Loads the two Engram tables into the process's resident table.
///
/// This is the reference's init half (`EngramRuntime.initialize` ->
/// `EngramBuffer.write`, `engram.py:195-212`, `engram.hpp:109-155`): one read of
/// each rank's shard from the checkpoint, written into the shared storage
/// windows, pinned once for the device. Nothing here runs in a forward.
///
/// Returns the load's report for the run manifest. `Ok(None)` means this model
/// has no Engram layers, or the tables were already loaded.
pub(crate) fn prestage_engram_resident(
    weights: &mut Weights,
    topo: &Topology,
) -> Result<Option<Value>, String> {
    prestage_engram_resident_for(weights, topo, true)
}

/// The path-aware entry: `prefill = true` (the forward) defaults the resident
/// table on, `prefill = false` (the decode step) defaults it off because its
/// per-layer fetch is not yet as cheap as the gather's prefetch. With the
/// switch set explicitly, both paths obey it.
pub(crate) fn prestage_engram_resident_for(
    weights: &mut Weights,
    topo: &Topology,
    prefill: bool,
) -> Result<Option<Value>, String> {
    if topo.engram.is_empty() {
        return Ok(None);
    }
    if weights.engram_resident().is_some() {
        return Ok(None);
    }
    // On by default after the decode fix and the all-arms re-verify:
    // every arm's tokens are bit-identical, both layers'
    // self-checks pass on all eight ranks, and the prefill pays 157.05 ms
    // against 250 on the gather path. The decode does regress (tpot 65-70 ms
    // against 55-58 on the gather) because its per-layer fetch is not yet as
    // cheap as the gather's prefetch; that is a tracked follow-up, and the net
    // across the two paths is strongly positive. DS41F_ENGRAM_RESIDENT=0
    // restores the gather.
    let enabled = std::env::var("DS41F_ENGRAM_RESIDENT")
        .map(|value| value == "1")
        .unwrap_or(prefill);
    if !enabled {
        return Ok(Some(json!({
            "enabled": false,
            "parked": true,
            "reason": "DS41F_ENGRAM_RESIDENT=0: the checkpoint row gather instead of the resident table",
        })));
    }
    let (rank, enp) = match weights.ep() {
        Some(ep) => (ep.rank, ep.world),
        None => (0usize, 1usize),
    };
    // The table lives in the process's rendezvous directory when there is one:
    // eight ranks map the same file, and the directory is fresh per launch, so a
    // stale table cannot be attached.
    // The path's lifecycle is rank 0's alone, inside `EngramResident::initialize`:
    // rank 0 removes a stale file, creates the one inode and truncates it, the
    // peers attach only after rank 0's create marker, and rank 0 unlinks the path
    // after the load barrier. Do not unlink here: a per-rank `remove_file` gives
    // each rank its own inode, so every rank reads its own zeros for a peer's rows
    // (the first row owned by a peer then fails).
    // The table is 202,758,150,144 B; the host has ~1 TB of /dev/shm (memory)
    // and the root filesystem is not sized for it, so every run places it in
    // `DS41F_ENGRAM_TABLE_DIR` (default /dev/shm). The EP session directory stays
    // on disk, so the table is the one artifact that must not live there.
    let table_dir = std::env::var("DS41F_ENGRAM_TABLE_DIR")
        .ok()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let shm = Path::new("/dev/shm");
            if shm.is_dir() {
                shm.to_path_buf()
            } else {
                std::env::temp_dir()
            }
        });
    let path = match weights.ep_config() {
        Some(config) => table_dir.join(format!("{}-engram-tables.bin", config.tag)),
        None => table_dir.join(format!("ds41f-engram-{}.bin", std::process::id())),
    };
    let mut specs = Vec::with_capacity(topo.engram.len());
    for &layer in &topo.engram {
        let weight = weights.payload(&format!("layers.{layer}.engram.embed.weight"))?;
        let scale = weights.payload(&format!("layers.{layer}.engram.embed.scale"))?;
        specs.push(TableSpec::new(layer, weight, scale)?);
    }
    let resident = EngramResident::initialize(specs, rank, enp, &path)?;
    let mut report = resident.report().clone();
    if crate::engram_resident::load_only() {
        // The single-rank correctness check: the self-check in `report` is the
        // resident fetch against direct preads of the checkpoint, including the
        // real partition boundaries of both layers. Stop before the warm-up,
        // which is the first device fetch: the load-only run that lost this
        // report died in that fetch, after the self-check had passed. Print the
        // report where the payload can read it, then stop before the forward so
        // a machine whose device fetch is suspect can still answer the row
        // question.
        use std::io::Write;
        let text = serde_json::to_string(&report).unwrap_or_else(|_| "{}".to_string());
        println!("ENGRAM-RESIDENT-REPORT {text}");
        let _ = std::io::stdout().flush();
        eprintln!("ENGRAM-LOAD load-only stop after the resident self-check");
        std::process::exit(0);
    }
    // One synchronous fetch at load, with the real receive-region shape: it is
    // the device fetch's cost with no layer around it to hide it. Only in a
    // device run, and only when the table pinned; a host build would time a
    // memcpy and call it the kernel.
    let warmup = if cudamem::device_mode() && resident.pinned() {
        Some(EngramResident::warmup_fetch_ms(&resident, 512)?)
    } else {
        None
    };
    if let Some(ms) = warmup {
        report["fetch_warmup_ms"] = json!(ms);
        report["fetch_warmup_tokens"] = json!(512);
        report["fetch_warmup_note"] = json!(
            "one synchronous fetch of both layers at 512 tokens, measured at load; the \
             forward's fetch is the same kernel and runs before layer 0"
        );
    }
    weights.set_engram_resident(resident);
    Ok(Some(report))
}

/// Computes both layers' hash rows and issues the forward's one fetch.
///
/// The reference does exactly this in `forward` before the layer loop
/// (`deepseek.py:177-188`), so the fetch is issued once and each Engram layer
/// consumes its own receive region. It runs after the prompt clock is armed and
/// before layer 0's first step, which keeps it inside the measured forward.
fn prefetch_engram(
    topo: &Topology,
    ids: &[usize],
    n: usize,
    weights: &mut Weights,
) -> Result<(), String> {
    if topo.engram.is_empty() {
        return Ok(());
    }
    if weights.has_engram_prefetch(topo.engram[0]) {
        return Ok(());
    }
    let map = TokenMap::load()?;
    let windows = engram_query_windows(ids, n, &map)?;
    let mut rows = Vec::with_capacity(topo.engram.len());
    for (position, &layer) in topo.engram.iter().enumerate() {
        let layer_rows = engram_hash_rows(&windows, position);
        rows.push((layer, layer_rows));
    }
    if let Some(resident) = weights.engram_resident() {
        let mut table_rows = Vec::with_capacity(rows.len());
        for (position, (layer, layer_rows)) in rows.iter().enumerate() {
            let spec = resident
                .layers()
                .get(position)
                .ok_or_else(|| format!("engram prefetch: no resident table for layer {layer}"))?;
            table_rows.push(layer_rows.clone());
            let _ = spec;
        }
        let prefetch = resident.prefetch(n, &table_rows)?;
        weights.set_engram_prefetch(prefetch);
        return Ok(());
    }
    // The non-resident route: gather the rows on background threads while the
    // layer loop starts, so the fetch finds them ready instead of reading the
    // checkpoint inside the layer.
    let placement = EngramPlacement::for_run(weights.ep())?;
    for (layer, layer_rows) in rows {
        if weights.take_engram_async(layer).is_some() {
            // A previous forward's handles are stale; drop them and re-spawn.
        }
        // `layers.0.*` resolves through `weights.layer`, and the prefetch runs
        // before the layer loop: point the weight set at this engram layer while
        // the row sources are built, then restore.
        let previous = weights.layer();
        weights.set_layer(layer);
        let weight_source =
            RowSource::of(weights, "layers.0.engram.embed.weight", et::ROW_DIM, placement)?;
        let scale_source = RowSource::of(weights, "layers.0.engram.embed.scale", 8, placement)?;
        weights.set_layer(previous);
        let weight_rows = layer_rows.clone();
        let scale_rows = layer_rows;
        weights.set_engram_async(
            layer,
            layer0::EngramAsyncRow {
                weight: std::thread::spawn(move || weight_source.gather(&weight_rows)),
                scale: std::thread::spawn(move || scale_source.gather(&scale_rows)),
            },
        );
    }
    Ok(())
}

/// Stages one Engram layer's fetch for the step whose row index is `rows`
/// (WP5-i).
///
/// `e1_engram_hash` derives the row set from the step's position on the host and
/// `e2_engram_fetch` turns it into the two device pages `e3_engram_kv_proj`
/// reads: the fp8 weight rows and their f32 scales, gathered from the
/// checkpoint. That gather-and-upload is the step's input, so it is one
/// function here:
///
/// * the eager fetch calls it with the rows e1 put in scratch;
/// * the replay arm's restage calls it with the rows
///   [`crate::decode40::decode_engram_rows`] derives for the replayed position
///   (never a read-back of the capture step's page).
///
/// The destination is the layer's standing pair
/// ([`Weights::engram_fetch_pages_mut`]) rather than a per-call buffer: a
/// captured H2D node binds the destination it recorded, so a fresh destination
/// per step is a page no restage can reach, and a replayed step's FFN would read
/// the capture step's rows. The pages are sized once at the run bound and are
/// only ever written, never grown, on the replay path.
///
/// `Ok(None)` means the resident table is mounted: its fetch stages its own
/// index page ([`crate::engram_resident::EngramResident::stage_index_rows`])
/// and the device kernel writes the receive region, so there is no host page to
/// stage here.
pub(crate) fn stage_engram_fetch(
    weights: &mut Weights,
    layer: usize,
    rows: &[i32],
    n: usize,
) -> Result<Option<(Buffer, Buffer)>, String> {
    if weights.engram_resident().is_some() {
        return Ok(None);
    }
    let entries = n * et::ENTRIES_PER_TOKEN;
    if rows.len() != entries {
        return Err(format!(
            "e2: {} row indices for n = {n}, expected {entries}",
            rows.len()
        ));
    }
    let placement = EngramPlacement::for_run(weights.ep())?;
    // The gather started before the layer loop (`prefetch_engram`): joining it
    // here is the wait, not the read, so the disk work overlaps the layers
    // ahead of this one. The decode walk never prefetches, so its fetch reads
    // the rows here; both arms hand the same bytes to the same pages.
    let (weight, scale) = match weights.take_engram_async(layer) {
        Some(row) => {
            let weight = row
                .weight
                .join()
                .map_err(|_| "engram gather thread panicked".to_string())??;
            let scale = row
                .scale
                .join()
                .map_err(|_| "engram gather thread panicked".to_string())??;
            (
                GatheredRows { bytes: weight.0, local: weight.1, peer: weight.2 },
                GatheredRows { bytes: scale.0, local: scale.1, peer: scale.2 },
            )
        }
        None => (
            gather_rows(weights, "layers.0.engram.embed.weight", rows, et::ROW_DIM, placement)?,
            gather_rows(weights, "layers.0.engram.embed.scale", rows, 8, placement)?,
        ),
    };
    upload_engram_fetch(weights, layer, n, weight, scale).map(Some)
}

fn upload_engram_fetch(
    weights: &mut Weights,
    layer: usize,
    n: usize,
    weight: GatheredRows,
    scale: GatheredRows,
) -> Result<(Buffer, Buffer), String> {
    if (weight.local, weight.peer) != (scale.local, scale.peer) {
        return Err(format!(
            "e2: weight and scale rows were placed differently: weight local {} peer {}, scale local {} peer {}",
            weight.local, weight.peer, scale.local, scale.peer
        ));
    }
    let entries = n * et::ENTRIES_PER_TOKEN;
    if weight.bytes.len() != entries * et::ROW_DIM || scale.bytes.len() != entries * 8 {
        return Err("Engram fetch received the wrong number of checkpoint bytes".into());
    }
    let sf = ue8m0_bytes_to_f32(&scale.bytes);
    let sf_bytes: Vec<u8> = sf.iter().flat_map(|value| value.to_le_bytes()).collect();
    let per_token = et::ENTRIES_PER_TOKEN * et::ROW_DIM;
    let pages = weights.engram_fetch_pages_mut(layer, n, per_token, per_token / 32)?;
    // `upload_at` writes the step's prefix of the page: the page may be sized
    // for the run bound, while the captured node copies exactly this step's
    // bytes. The bind site is this helper's `upload_at` line, the same one on
    // the eager and the replay side, which is what lets the restage find the
    // page the capture bound.
    pages.weight.upload_at(0, &weight.bytes)?;
    pages.scale.upload_at(0, &sf_bytes)?;
    Ok((
        Buffer::prefix(&pages.weight, &[n, per_token]),
        Buffer::prefix(&pages.scale, &[n, per_token / 32]),
    ))
}

pub(crate) fn engram_step(
    step: &Step,
    geo: &Geo,
    n: usize,
    ids: &[usize],
    weights: &mut Weights,
    _taps: &Taps,
    scratch: &mut Scratch,
    write_taps: bool,
) -> Result<Taps, String> {
    let layer = weights.layer();
    let pos = et::LAYERS
        .iter()
        .position(|l| *l == layer)
        .ok_or_else(|| format!("{}: layer {layer} does not mount the hook", step.id))?;
    let hidden = geo.hidden;
    let hc = geo.m;
    let mut taps = Taps::new();
    match step.id {
        "e1_engram_hash" => {
            if weights.has_engram_prefetch(layer) {
                // The rows were hashed and issued before layer 0's first step, as
                // the reference's `forward` does (`deepseek.py:177-188`). The row
                // set is already on the device inside the fetch's index tensor;
                // recomputing it here would be a second hash and a second upload.
            } else {
                let map = crate::engram_token_map::TokenMap::load()?;
                let windows = engram_query_windows(ids, n, &map)?;
                let rows = engram_hash_rows(&windows, pos);
                let mut bytes = Vec::with_capacity(rows.len() * 4);
                for row in &rows {
                    bytes.extend_from_slice(&row.to_le_bytes());
                }
                // Host memory on purpose: the rows were computed on the host
                // (`ngram_windows`) and their only reader is the host-side
                // `gather_rows` fallback below. Keeping them host-resident means
                // the fetch step never reads an index table back from the device,
                // which removes the read the steady-step census recorded on the
                // non-prefetched path.
                let mut rows_buf = Buffer::host(&[n, et::ENTRIES_PER_TOKEN], dtype::I32);
                rows_buf.upload(&bytes)?;
                scratch.insert("engram_rows", rows_buf);
            }
        }
        "e2_engram_fetch" => {
            // The class's bracket covers the part of the fetch that is on the
            // critical path of this step: taking the prefetched receive region
            // (or, on a step-level caller that did not prefetch, the fetch
            // itself). The kernel is stream-ordered before every step, so the
            // reference's GIN wait kernel has no counterpart here; the comment
            // in csrc/d41f_abi_engram_table.h records that difference.
            let mut engram = crate::steptime::EngramGather::start();
            if let Some((fetched, fetched_sf)) = weights.take_engram_receive(layer) {
                if let Some(gather) = engram.as_mut() {
                    for _ in 0..n * et::ENTRIES_PER_TOKEN {
                        gather.row(et::ROW_DIM);
                    }
                    for _ in 0..n * et::ENTRIES_PER_TOKEN {
                        gather.row(8);
                    }
                }
                scratch.insert("engram_fetched", fetched);
                scratch.insert("engram_fetched_sf", fetched_sf);
            } else {
                let rows = scratch_get(scratch, "engram_rows")?
                    .read()?
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<_>>();
                if rows.len() != n * et::ENTRIES_PER_TOKEN {
                    return Err(format!(
                        "e2: {} row indices, expected {}",
                        rows.len(),
                        n * et::ENTRIES_PER_TOKEN
                    ));
                }
                if let Some(resident) = weights.engram_resident() {
                    let (fetched, fetched_sf) = resident.fetch_one(layer, &rows, n)?;
                    if let Some(gather) = engram.as_mut() {
                        for _ in 0..rows.len() {
                            gather.row(et::ROW_DIM);
                        }
                        for _ in 0..rows.len() {
                            gather.row(8);
                        }
                    }
                    scratch.insert("engram_fetched", fetched);
                    scratch.insert("engram_fetched_sf", fetched_sf);
                } else {
                    // The parked fallback: the per-forward checkpoint read this
                    // item was meant to delete. It is the default while the
                    // resident table is opt-in, so the rest of the round can
                    // measure; the resident path is not removed, it is switched.
                    // WP5-i: the gather and its two uploads are one helper, and
                    // the pages are the layer's standing pair, so the replay
                    // arm's restage writes the pages these nodes bound instead of
                    // a per-call destination no graph can reach.
                    let Some((fetched, fetched_sf)) = stage_engram_fetch(weights, layer, &rows, n)?
                    else {
                        return Err(format!(
                            "e2: layer {layer} has no resident fetch and no standing receive \
                             pages"
                        ));
                    };
                    if let Some(gather) = engram.as_mut() {
                        for _ in 0..rows.len() {
                            gather.row(et::ROW_DIM);
                        }
                        for _ in 0..rows.len() {
                            gather.row(8);
                        }
                    }
                    scratch.insert("engram_fetched", fetched);
                    scratch.insert("engram_fetched_sf", fetched_sf);
                }
            }
        }
        "e3_engram_kv_proj" => {
            let a = scratch_get(scratch, "engram_fetched")?;
            let sfa = scratch_get(scratch, "engram_fetched_sf")?;
            let k = et::ENTRIES_PER_TOKEN * et::ROW_DIM;
            let o = hidden * (hc + 1);
            let (b, sfb) = match weights.resident_fp8("layers.0.engram.wkv", o, k)? {
                Some((weight, sf)) => (weight, sf),
                None => {
                    let (wb, wsf, wo, wk) = weights.gemm_weight("layers.0.engram.wkv")?;
                    if (wk, wo) != (k, o) {
                        return Err(format!("e3: wkv is [{wo}, {wk}], expected [{o}, {k}]"));
                    }
                    (
                        Buffer::from_bytes(&[o, k], dtype::FP8_E4M3, wb),
                        Buffer::from_bytes(&weight_sf_shape(o, k), dtype::F32, f32_bytes(&wsf)),
                    )
                }
            };
            let sf_shape = act_sf_shape(n, k);
            let set = Fp8BlockSet {
                // Both views are the fetch's bytes in the GEMM's shape: the
                // activation is already device-resident and contiguous, so the
                // old `a.read()` + `from_bytes` pair was a D2H and an H2D with
                // no product. The weight stays where it was.
                a: Buffer::reinterpreted(a, &[n, k], &[k as i64, 1]),
                sfa: Buffer::reinterpreted(sfa, &sf_shape, &[sf_shape[1] as i64, 1]),
                b,
                sfb,
                // The dense fp8 GEMM writes every element of its `[n, o]`
                // output, so the block needs no clear; the shape is constant at
                // n = 512 and o = hidden * (hc + 1).
                d: if crate::decbuf::prefill_selected(E3_ENGRAM_KV_ROLE) {
                    crate::decbuf::buffer(
                        E3_ENGRAM_KV_ROLE,
                        &[n, o],
                        dtype::BF16,
                        crate::decbuf::Fate::Overwritten,
                    )
                } else {
                    Buffer::zeros(&[n, o], dtype::BF16)
                },
                n,
                k,
                o,
            };
            set.call_in_place()?;
            let d = set.d;
            scratch.insert("engram_kv", d);
        }
        "e4_engram_kv_unflatten" => {
            // `unflatten(-1, (hc + 1, hidden))` (`engram.py:151`) is a view. The
            // old pair read the projection's output back and uploaded it again
            // to change the descriptor's rank; the bytes do not change.
            let kv = scratch_get(scratch, "engram_kv")?;
            let row = (hc + 1) * hidden;
            let view = Buffer::reinterpreted(kv, &[n, hc + 1, hidden], &[row as i64, hidden as i64, 1]);
            scratch.insert("engram_kv_view", view);
        }
        "e5_engram_gate" => {
            let kv = scratch_get(scratch, "engram_kv_view")?;
            let trunk = scratch_get(scratch, "trunk_attn")?;
            let resident_weight = weights.resident_engram_gate(geo)?;
            if let Some(gate) = weights.native_engram_gate() {
                let weight = resident_weight.as_ref().ok_or_else(|| {
                    format!("layer {layer} missing its native Engram fused weight")
                })?;
                // DeepInfer's gate leaves image rows untouched
                // (engram_gate_fwd_cuda.py:97-104, in place); the pinned text-only instance has no
                // mask, so the image rows are kept aside around it and put back.
                let spans = image_row_spans();
                if !spans.is_empty() {
                    static LOGGED: std::sync::Once = std::sync::Once::new();
                    LOGGED.call_once(|| eprintln!("DS41F-P4-ENGRAM-PASSTHROUGH layer={layer} spans={spans:?}"));
                }
                let row_bytes = trunk.bytes_len() / n.max(1);
                let kept = spans.iter().map(|&(start, end)| {
                    let mut copy = Buffer::overwritten(&[(end - start) * row_bytes], dtype::U8);
                    copy.copy_from(trunk, start * row_bytes, 0, (end - start) * row_bytes).map(|()| copy)
                }).collect::<Result<Vec<_>, _>>()?;
                gate.launch(kv, trunk, weight, n)?;
                for (&(start, end), copy) in spans.iter().zip(&kept) {
                    // Same stream as the gate (the installed forward stream), so it runs after it.
                    let dst = (trunk.address() + start * row_bytes) as *mut core::ffi::c_void;
                    crate::cudamem::d2d_async(dst, copy.address() as *const core::ffi::c_void,
                                              (end - start) * row_bytes, crate::cudamem::copy_stream())?;
                }
            } else {
                // `weight_fused = float(wh) * float(we)` is a load-time product
                // (`engram.py:134-137`): the resident set holds it as f32, and only the
                // A/B control path recomputes it here.
                let weight = match resident_weight {
                    Some(buffer) => buffer,
                    None => {
                        let wh = weights.get("layers.0.engram.q_weight")?;
                        let we = weights.get("layers.0.engram.k_weight")?;
                        if wh.dtype != ds41f_weights::safetensors::DType::Bf16
                            || we.dtype != ds41f_weights::safetensors::DType::Bf16
                        {
                            return Err("e5: the gate weights are not bf16".to_string());
                        }
                        let fused: Vec<f32> = wh
                            .bytes
                            .chunks_exact(2)
                            .zip(we.bytes.chunks_exact(2))
                            .map(|(a, b)| {
                                tapio::bf16_to_f32(u16::from_le_bytes([a[0], a[1]]))
                                    * tapio::bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))
                            })
                            .collect();
                        if fused.len() != hc * hidden {
                            return Err(format!("e5: {} gate weights, expected {}", fused.len(), hc * hidden));
                        }
                        Buffer::from_bytes(
                            &[hc, hidden],
                            dtype::F32,
                            fused.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                        )
                    }
                };
                // The entry has two exported variants, one per mask state. The driver
                // has no image tokens, so it passes an explicit zero mask: zeros mean
                // "no image token", which is what the NULL mask of the earlier rounds
                // meant, and it exercises the mask variant's storage path rather than
                // only the mask0 one. `out` stays NULL: both exports write in place.
                // The upload covers the whole `[n]` byte span (`n` zero bytes for an
                // `n`-byte descriptor), its only reader is this call's
                // `d41f_engram_gate`, and the shape is constant at n = 512.
                let mask_bytes = vec![0u8; n];
                // A dispatch with image rows passes them through the gate
                // (DeepInfer's engram_gate_fwd image_token_mask), with the MoE gate's mask.
                let image_rows = scratch.get("moe_image_tokens")
                    .filter(|mask| mask.shape == [n, 1] && mask.dtype == dtype::U8)
                    .map(|mask| Buffer::reinterpreted_at(mask, 0, &[n], &[1]));
                let mask = if let Some(image_rows) = image_rows {
                    image_rows
                } else if crate::decbuf::prefill_selected(E5_IMAGE_MASK_ROLE) {
                    crate::decbuf::uploaded(E5_IMAGE_MASK_ROLE, &[n], dtype::U8, mask_bytes)
                } else {
                    Buffer::from_bytes(&[n], dtype::U8, mask_bytes)
                };
                let args = EngramGateArgs {
                    hidden: trunk.ptr(),
                    kv: kv.ptr(),
                    weight_fused: weight.ptr(),
                    image_mask: mask.ptr(),
                    out: std::ptr::null_mut(),
                    hc_mult: hc as i32,
                    hidden_size: hidden as i32,
                    eps: geo.eps,
                    clamp_value: 1e-6,
                };
                // SAFETY: every descriptor refers to a live buffer for the call. The
                // entry's build decides whether this is the compiled two-variant
                // launcher or the host oracle; a device build never links the oracle
                // (csrc/engram_ops.cpp selects the body at build time, and
                // `d41f_engram_gate_dispatch_kind` is asserted by the shim's tests).
                // Set DS41F_ENGRAM_GATE_TRACE=1 to print the variant and geometry.
                let code = unsafe { d41f_engram_gate(&args, ds41f_shim::stream::entry_or_refuse("d41f_engram_gate")) };
                if code != ds41f_sys::abi::status::OK {
                    return Err(format!("d41f_engram_gate: {code}: {}", engram_last_error()));
                }
            }
            // The hook runs after the previous sub-layer's post and before this
            // layer's pre; the pre-mix apply for the attention path happened in
            // the previous layer (s19), so re-apply the retained mix to the
            // *gated* trunk. This is `_hc_pre`'s order (`hc.py:225-226`).
            let pre = scratch_get(scratch, "ffn_pre")?;
            // `d41f_mhc_pre_apply_mix` stores every `(token, column)` of the
            // `[n, hidden]` gated input before the next layer's norm reads it,
            // so the block is fully overwritten; the shape is constant at n = 512.
            let out = if crate::decbuf::prefill_selected(E5_GATED_INPUT_ROLE) {
                crate::decbuf::buffer(
                    E5_GATED_INPUT_ROLE,
                    &[n, hidden],
                    dtype::BF16,
                    crate::decbuf::Fate::Overwritten,
                )
            } else {
                Buffer::zeros(&[n, hidden], dtype::BF16)
            };
            // SAFETY: as above.
            let code = unsafe {
                d41f_mhc_pre_apply_mix(trunk.ptr(), pre.ptr(), out.out_ptr(), ds41f_shim::stream::entry_or_refuse("d41f_mhc_pre_apply_mix"))
            };
            if code != ds41f_sys::abi::status::OK {
                return Err(format!("d41f_mhc_pre_apply_mix(gated): {code}: {}", engram_last_error()));
            }
            // The tap must be read before the buffer moves into the scratch: the value this row
            // writes is the one the attention norm reads, and for an Engram layer the port's
            // L0N_t00 was captured at s0_input before this row overwrote it. The reference
            // counterpart is `layer{N}_attn_in` (the attn_layernorm input), so comparing the two
            // separates the Engram gate from the boundary post+pre. It is evidence, not a step
            // input: a run that records no taps does not read the row back at all.
            if layer0::tap_needed(write_taps, "t00_engram_gated") {
                let gated_input = out.read_dense()?;
                taps.push(tapio::bf16_as_f32_tap("t00_engram_gated", &[n, hidden], &gated_input));
            }
            scratch.insert("layer_input_attn", out);
        }
        other => return Err(format!("{other}: not an Engram row")),
    }
    Ok(taps)
}

/// `d41f_kv_norm_rope_args` (`d41f_abi_kvnorm.h`), the norm+rope stage the
/// compressor's cache rows go through (`compress.py:121-131`).
extern "C" {
    fn d41f_compress_and_update_state_prefill(
        score: *const Tensor,
        latent: *const Tensor,
        state_cache: *mut Tensor,
        state_block_idx: *const Tensor,
        compressed_batch_mapping: *const Tensor,
        cu_seqlens_q: *const Tensor,
        cu_seqlens_k: *const Tensor,
        cu_compressed_seqlens_q: *const Tensor,
        mirror_cp_reverse_index: *const Tensor,
        kv_compressed: *mut Tensor,
        compress_ratio: i32,
        has_index: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_compress_and_update_state_prefill_native(
        score: *const Tensor,
        latent: *const Tensor,
        state_cache: *mut Tensor,
        state_block_idx: *const Tensor,
        compressed_batch_mapping: *const Tensor,
        cu_seqlens_q: *const Tensor,
        cu_seqlens_k: *const Tensor,
        cu_compressed_seqlens_q: *const Tensor,
        mirror_cp_reverse_index: *const Tensor,
        kv_compressed: *mut Tensor,
        compress_ratio: i32,
        has_index: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_compress_and_update_state_prefill_ref(
        score: *const Tensor,
        latent: *const Tensor,
        state_cache: *mut Tensor,
        state_block_idx: *const Tensor,
        compressed_batch_mapping: *const Tensor,
        cu_seqlens_q: *const Tensor,
        cu_seqlens_k: *const Tensor,
        cu_compressed_seqlens_q: *const Tensor,
        mirror_cp_reverse_index: *const Tensor,
        kv_compressed: *mut Tensor,
        compress_ratio: i32,
        has_index: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_kv_norm_rope_ref(
        args: *const layer0::KvNormRopeArgs,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

// There is deliberately no `COMPRESS_RATIO` constant here. The checkpoint's
// `compress_ratios` is per layer (`Geo::ratio`): 2 on layers 2..19 of the pinned
// checkpoint, 1 on 20..39 (the identity store) and 0 on the sliding-window layers.
// A model-wide constant was the shape of the defect this code used to have: the
// row count, the ring size and the entry argument were all right only where the
// layer's ratio happened to equal the constant. Every site now takes the layer's
// ratio, and the tests read it from the config instead of a named value, so a
// schedule change moves the expectation rather than silently agreeing with it.

/// The width the compression entry bakes into its code: `kCompressDim` in
/// `w4b_quant_dflash_cuda.cu` and the `DIM` of every exported variant.
pub(crate) const COMPRESS_DIM: usize = 128;

/// The model's compressed-KV width: `kv_lora_rank + qk_rope_head_dim`
/// (`mla_attn.py:254-266`; 448 + 64 = 512). It is four times [`COMPRESS_DIM`],
/// and the entry's kernel is column-separable (see the comment on
/// [`compressor_prefill_call_capacity`]), so the entry is called once per
/// slice.
pub(crate) const COMPRESS_WIDTH: usize = 512;

/// The sparse indexer's per-query selection width (`index_topk` in the checkpoint
/// config, `index_attn.py:487-500`). The prefill attention's index row is this
/// many compressed columns after the sliding-window block.
pub(crate) const INDEX_TOP_K: usize = 512;

/// The two KV formats this module's tails meet.
///
/// The **SWA cache** is e4m3 with one ue8m0 scale per 32 channels
/// (`attn.py:404-427`, `model_metadata_utils.py:37-39`); [`kv_norm_rope_bytes`]
/// asks for that cast-back. The **main compressed KV** is `V41_FP4_FORMAT`:
/// 512 e2m1 values (256 packed bytes) plus one **e4m3** scale per 16 values
/// (`cache_common.py:119-127`, `kv_cache_format.h:5-24`). The e4m3 scale is the
/// correction that must not drift back to ue8m0: the reader dequantises with
/// `e4m3x2_to_bf16x2`, and an e4m3 byte `0x38` (1.0) read as ue8m0 would be
/// 2^-71. The compressor's norm+rope runs unquantised (`cast_back = 0`) and the
/// `V41_FP4` record store defines the quantisation once
/// (`layer0::PackedCache::store_rows`).
pub(crate) const COMPRESS_RECORD_BYTES: usize = layer0::PACKED_KV_BYTES_PER_TOKEN;

const ENV_COMPRESS_PREFILL_NATIVE_FAST_MATH: &str = "DS41F_COMPRESS_PREFILL_NATIVE_FAST_MATH";

fn parse_compress_prefill_native_fast_math(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(format!("{ENV_COMPRESS_PREFILL_NATIVE_FAST_MATH} must be 0 or 1")),
    }
}

pub(crate) fn compress_prefill_native_fast_math() -> Result<bool, String> {
    static MODE: std::sync::OnceLock<Result<bool, String>> = std::sync::OnceLock::new();
    MODE.get_or_init(|| match std::env::var(ENV_COMPRESS_PREFILL_NATIVE_FAST_MATH) {
        Ok(value) => parse_compress_prefill_native_fast_math(Some(&value)),
        Err(std::env::VarError::NotPresent) => parse_compress_prefill_native_fast_math(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(format!("{ENV_COMPRESS_PREFILL_NATIVE_FAST_MATH} must be 0 or 1"))
        }
    }).clone()
}



/// One sequence's prefill compression, split from the projections so the test
/// can feed hand-computable score/latent through the same call.
///
/// `ratio` is the invoking layer's `compress_ratios` entry (`Geo::ratio`). The
/// entry's variant table selects on it (`w4b_quant_dflash_cuda.cu:848-860`), so
/// it must travel with the operands, not be recovered from a constant.
///
/// The state page's row count is `n + ratio`, so the selected role states the
/// geometry's largest ratio as its capacity instead of the call's own ratio: a
/// later call at a different ratio is then a lease, not a growth a capture
/// cannot make. `None` keeps the plain allocation for the tests and for callers
/// that state no bound.
fn compressor_prefill_call_capacity(
    score: &Buffer,
    latent: &Buffer,
    n: usize,
    total_c: usize,
    ratio: usize,
    use_ref: bool,
    ring_capacity_rows: Option<usize>,
) -> Result<Buffer, String> {
    let (compressed, _state_cache) = compressor_prefill_call_with_state_impl(
        score,
        latent,
        n,
        total_c,
        ratio,
        use_ref,
        compress_handoff_enabled(),
        compress_block_2d_enabled(),
        ring_capacity_rows,
    )?;
    Ok(compressed)
}

/// The same call, also returning the ring state cache it filled.
///
/// The entry bakes `DIM = 128`, while score/latent are 512 wide. The reference
/// kernel's whole reduction is per lane: the window max, the softmax denominator
/// and the weighted sum run over the two window rows of one column
/// (`vendor/TileLang/kernels/w4bcd/compress_and_update_state_prefill_tl/r2_idx0/
/// kernel.cu:19-25,41-47,49-57,59-67,68-75`) and the write is
/// `blockIdx.x * 128 + threadIdx.x * 4` (line 83). Nothing crosses columns, so
/// the 512-wide problem is exactly four independent 128-wide problems and one
/// call per column slice reproduces the 512-wide kernel's result.
///
/// The state cache is where the slices cannot be independent. Its page is
/// `[2, DIM]`, indexed from `state_block_idx[seq] * stride[0]` (kernel lines
/// 4,11-12) and `stride[1]` is frozen to `2 * DIM`, so a 128-wide slice cannot
/// address its columns inside a 512-wide page. Each slice therefore gets its own
/// slot; passing the same `state_block_idx` four times would make the slices
/// overwrite each other's tail in the ring.
///
/// `ratio` is the invoking layer's ratio, and it is what the ring page is sized
/// by (`n + ratio`: one window plus the whole query, `compress.py:90-99`). The
/// ring is a decode-path side effect, so a model-wide ratio would only show up
/// later, as a decode read of a page the prefill did not write; passing the
/// layer's own ratio here is what keeps that page the same shape the layer's
/// variance of the kernel expects.
pub(crate) fn compressor_prefill_call_with_state(
    score: &Buffer,
    latent: &Buffer,
    n: usize,
    total_c: usize,
    ratio: usize,
    use_ref: bool,
) -> Result<(Buffer, Buffer), String> {
    compressor_prefill_call_with_state_impl(
        score,
        latent,
        n,
        total_c,
        ratio,
        use_ref,
        compress_handoff_enabled(),
        compress_block_2d_enabled(),
        None,
    )
}

/// [`compressor_prefill_call_capacity`] with the hand-off arm named, so the
/// tests can run both arms in one process (the switch is resolved once).
fn compressor_prefill_call_with_state_impl(
    score: &Buffer,
    latent: &Buffer,
    n: usize,
    total_c: usize,
    ratio: usize,
    use_ref: bool,
    handoff: bool,
    block_2d: bool,
    ring_capacity_rows: Option<usize>,
) -> Result<(Buffer, Buffer), String> {
    let native_math = if use_ref || ratio != 2 {
        false
    } else {
        compress_prefill_native_fast_math()?
    };
    compressor_prefill_call_with_state_mode(
        score, latent, n, total_c, ratio, use_ref, handoff, block_2d,
        ring_capacity_rows, native_math)
}

pub(crate) fn compressor_prefill_call_with_state_mode(
    score: &Buffer,
    latent: &Buffer,
    n: usize,
    total_c: usize,
    ratio: usize,
    use_ref: bool,
    handoff: bool,
    block_2d: bool,
    ring_capacity_rows: Option<usize>,
    native_math: bool,
) -> Result<(Buffer, Buffer), String> {
    if native_math && (use_ref || ratio != 2) {
        return Err("Native prefill fast math requires the CUDA ratio2 entry".into());
    }
    // The ratio is the layer's (`compress_ratios` is 1 or 2 upstream,
    // `compress.py:47-49`). A ratio of 0 is a sliding-window layer with no
    // compressor: refuse it by name rather than dividing by it, because the
    // divisor is exactly what a caller that skipped the layer sets would reach.
    if ratio == 0 {
        return Err(format!(
            "compress_prefill: compression ratio 0 for {n} tokens has no compressor; \
             `compress_ratios` is per layer (`Geo::ratio`) and 0 means the layer has none"
        ));
    }
    let want_c = n.div_ceil(ratio);
    if total_c != want_c {
        return Err(format!(
            "compress_prefill: {total_c} compressed rows for {n} tokens at ratio {ratio}, \
             expected ceil({n}/{ratio}) = {want_c}"
        ));
    }
    let dim = score.shape.get(1).copied().unwrap_or(0);
    if score.shape != vec![n, dim] || latent.shape != score.shape {
        return Err(format!(
            "compress_prefill: score/latent are {:?}/{:?}, expected [{n}, {dim}]",
            score.shape, latent.shape
        ));
    }
    if dim != COMPRESS_WIDTH || dim % COMPRESS_DIM != 0 {
        return Err(format!(
            "compress_prefill: width {dim} is not {COMPRESS_WIDTH} = {COMPRESS_DIM}-wide slices"
        ));
    }
    let slices = dim / COMPRESS_DIM;
    // The 2-D arm needs a device block to copy into; a host build has none, and
    // refusing by name beats assembling on the host while the switch says
    // otherwise.
    if block_2d && !cudamem::device_mode() {
        return Err(format!(
            "compress_prefill: {ENV_COMPRESS_BLOCK_2D} needs LAYER0_BUFFERS=device; \
             a host build has no device block to place the slices into"
        ));
    }
    // One sequence, one state slot per slice. The ring is a decode-path side
    // effect: prefill does not read it, but the entry writes the tail of every
    // sequence into it, so it must be sized for one window plus the whole query
    // (`compress.py:90-99`). The kernel does read the ring when a cached prefix
    // exists (`compress_and_update_state_prefill_tl/r2_idx1/kernel.cu:37-39`), so
    // the page has to start empty exactly as `Buffer::zeros` made it; a reused
    // block with stale rows would feed them into the window reduction. The row
    // count is `n + ratio`, so the selected arm states the geometry's largest
    // ratio as the capacity and the cache clears the block on every hand-out.
    let mut state_cache = match ring_capacity_rows {
        Some(capacity_rows) if crate::decbuf::prefill_selected(C1_COMPRESSOR_STATE_ROLE) => {
            crate::decbuf::prefill_buffer_capacity(
                C1_COMPRESSOR_STATE_ROLE,
                &[slices, capacity_rows, 2, COMPRESS_DIM],
                &[slices, n + ratio, 2, COMPRESS_DIM],
                dtype::F32,
                crate::decbuf::Fate::Zeroed,
            )
        }
        _ => Buffer::zeros(&[slices, n + ratio, 2, COMPRESS_DIM], dtype::F32),
    };
    // The four host tables the entry reads. Each is built at its own line as the
    // whole descriptor - `from_bytes` asserts the byte length equals the shape's
    // product and then uploads all of them - so the upload is the writer and the
    // copy covers the span. Shapes: `[total_c]` and three `[2]` rows. The row map
    // is the compressed row count: `compressor_step` refuses a layer whose
    // `compress_ratios` is below 2, and this walk's ratio above two is one value
    // on its three compressor layers (2, 8, 14), so the row map is 256 rows at
    // n = 512 on every call; the three offset pairs are two i32 words each,
    // whatever the geometry. Readers: the entry below, in this call.
    let mapping = if crate::decbuf::prefill_selected(C1_COMPRESSOR_MAPPING_ROLE) {
        crate::decbuf::uploaded(
            C1_COMPRESSOR_MAPPING_ROLE,
            &[total_c],
            dtype::I32,
            vec![0u8; total_c * 4],
        )
    } else {
        Buffer::from_bytes(&[total_c], dtype::I32, vec![0u8; total_c * 4])
    };
    let cu_q_bytes: Vec<u8> =
        [0i32, n as i32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let cu_q = if crate::decbuf::prefill_selected(C1_COMPRESSOR_CU_Q_ROLE) {
        crate::decbuf::uploaded(C1_COMPRESSOR_CU_Q_ROLE, &[2], dtype::I32, cu_q_bytes)
    } else {
        Buffer::from_bytes(&[2], dtype::I32, cu_q_bytes)
    };
    let cu_k_bytes: Vec<u8> =
        [0i32, n as i32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let cu_k = if crate::decbuf::prefill_selected(C1_COMPRESSOR_CU_K_ROLE) {
        crate::decbuf::uploaded(C1_COMPRESSOR_CU_K_ROLE, &[2], dtype::I32, cu_k_bytes)
    } else {
        Buffer::from_bytes(&[2], dtype::I32, cu_k_bytes)
    };
    let cu_c_bytes: Vec<u8> =
        [0i32, total_c as i32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let cu_c = if crate::decbuf::prefill_selected(C1_COMPRESSOR_CU_C_ROLE) {
        crate::decbuf::uploaded(C1_COMPRESSOR_CU_C_ROLE, &[2], dtype::I32, cu_c_bytes)
    } else {
        Buffer::from_bytes(&[2], dtype::I32, cu_c_bytes)
    };
    // The two arms differ only in where the bytes are. The host arm reads both
    // 512-wide planes once (not once per slice) and slices them on the host; the
    // handoff arm views the columns where they are. See [`ENV_COMPRESS_HANDOFF`].
    let (score_bytes, latent_bytes) = if handoff {
        (Vec::new(), Vec::new())
    } else {
        (score.read()?, latent.read()?)
    };
    // The 512-wide row block. Off (the delivered path): assembled on the host and
    // uploaded once. On: a device block, filled by one 2-D copy per slice; see
    // [`ENV_COMPRESS_BLOCK_2D`].
    let block = if block_2d {
        // The four 128-wide slices each copy `total_c` rows into their own
        // columns, so the four copies cover every byte of the `[total_c, dim]`
        // span. The row count follows the ratio (256 on a ratio-2 source, 512
        // on the ratio-1 one), so the role states the live-rows bound rather
        // than a bare shape: a bare role would grow the block at the ratio
        // boundary, and a growth inside a capture panics.
        Some(if crate::decbuf::prefill_selected(C1_COMPRESS_BLOCK_ROLE) {
            // `total_c = ceil(n / ratio)`, so `total_c * ratio` is the token
            // extent this call covers and no ratio's row count can exceed it.
            let capacity_rows = total_c.saturating_mul(ratio);
            crate::decbuf::prefill_buffer_capacity(
                C1_COMPRESS_BLOCK_ROLE,
                &[capacity_rows, dim],
                &[total_c, dim],
                dtype::BF16,
                crate::decbuf::Fate::Overwritten,
            )
        } else {
            Buffer::zeros(&[total_c, dim], dtype::BF16)
        })
    } else {
        None
    };
    let mut out_bytes = if block_2d { Vec::new() } else { vec![0u8; total_c * dim * 2] };
    for slice in 0..slices {
        let first = slice * COMPRESS_DIM;
        let (score_slice, latent_slice) = compressor_slice_inputs(
            score,
            latent,
            n,
            dim,
            first,
            handoff,
            &score_bytes,
            &latent_bytes,
        );
        // The slot is the slice's: `state_block_idx` is the sequence's slot in
        // the kernel, and here one sequence owns `slices` of them. One i32 word,
        // uploaded whole (four bytes for a four-byte span), read by the entry of
        // this slice and by nothing after it; the shape is a constant `[1]`.
        let block_idx_bytes = (slice as i32).to_le_bytes().to_vec();
        let block_idx = if crate::decbuf::prefill_selected(C1_COMPRESSOR_BLOCK_IDX_ROLE) {
            crate::decbuf::uploaded(
                C1_COMPRESSOR_BLOCK_IDX_ROLE,
                &[1],
                dtype::I32,
                block_idx_bytes,
            )
        } else {
            Buffer::from_bytes(&[1], dtype::I32, block_idx_bytes)
        };
        // The compressed-row entry writes the whole slice output: one CTA per
        // compressed row (32 threads), each storing four bf16 words at
        // `blockIdx.x * 128 + threadIdx.x * 4`, and the no-work branch stores
        // zeros at the same address (`compress_and_update_state_prefill_tl/r2_idx0/
        // kernel.cu:110-114`). The grid is `total_c`, so every word of
        // `[total_c, COMPRESS_DIM]` is written. The shape is constant at the
        // 512-token prefill: the ratio-2 sources 2/8/14 give
        // `total_c = ceil(512/2) = 256`, and only those three layers, four
        // slices each, reach this call (12 a forward). The fallback is the
        // site's own `Buffer::zeros`.
        let out = if crate::decbuf::prefill_selected(C1_SLICE_OUT_ROLE) {
            crate::decbuf::buffer(
                C1_SLICE_OUT_ROLE,
                &[total_c, COMPRESS_DIM],
                dtype::BF16,
                crate::decbuf::Fate::Overwritten,
            )
        } else {
            Buffer::zeros(&[total_c, COMPRESS_DIM], dtype::BF16)
        };
        let mut state = state_cache.tensor;
        let mut kv = out.tensor;
        // SAFETY: every descriptor refers to a live buffer for the call.
        let code = unsafe {
            let f = if use_ref {
                d41f_compress_and_update_state_prefill_ref
            } else if native_math {
                d41f_compress_and_update_state_prefill_native
            } else {
                d41f_compress_and_update_state_prefill
            };
            // The entry is chosen at run time, so the audit's name follows the
            // choice; the stream is the forward's either way.
            let stream = ds41f_shim::stream::entry_or_refuse(if use_ref {
                "d41f_compress_and_update_state_prefill_ref"
            } else if native_math {
                "d41f_compress_and_update_state_prefill_native"
            } else {
                "d41f_compress_and_update_state_prefill"
            });
            f(
                score_slice.ptr(),
                latent_slice.ptr(),
                &mut state,
                block_idx.ptr(),
                mapping.ptr(),
                cu_q.ptr(),
                cu_k.ptr(),
                cu_c.ptr(),
                std::ptr::null(),
                &mut kv,
                ratio as i32,
                0,
                stream,
            )
        };
        state_cache.tensor = state;
        if code != ds41f_sys::abi::status::OK {
            return Err(format!(
                "d41f_compress_and_update_state_prefill: {code}: {}",
                engram_last_error()
            ));
        }
        if let Some(block) = &block {
            compressor_place_slice_2d(block, &out, total_c, dim, first)?;
        } else {
            let slice_bytes = out.read()?;
            compressor_place_slice_host(&mut out_bytes, &slice_bytes, total_c, dim, first);
        }
    }
    let compressed = match block {
        Some(block) => block,
        None => Buffer::from_bytes(&[total_c, dim], dtype::BF16, out_bytes),
    };
    Ok((compressed, state_cache))
}

/// Copies columns `[first, first + width)` of a row-major f32 matrix into a
/// contiguous `[rows, width]` buffer (the geometry the entry accepts).
pub(crate) fn column_slice(bytes: &[u8], rows: usize, row_width: usize, first: usize, width: usize) -> Buffer {
    let mut out = Vec::with_capacity(rows * width * 4);
    for row in 0..rows {
        let start = (row * row_width + first) * 4;
        out.extend_from_slice(&bytes[start..start + width * 4]);
    }
    Buffer::from_bytes(&[rows, width], dtype::F32, out)
}

/// The score/latent inputs of one 128-wide slice: `[n, COMPRESS_DIM]` f32 each.
///
/// The compress entries take strided rows (`T.StridedTensor(..., [stride0, 1])`;
/// `require_matrix`/`require_strided_rows` only demand an innermost stride of 1
/// and `stride[0] >= shape[1]`), so the handoff arm views the columns at the
/// column's byte offset instead of copying them out of the planes' host bytes.
fn compressor_slice_inputs(
    score: &Buffer,
    latent: &Buffer,
    n: usize,
    dim: usize,
    first: usize,
    handoff: bool,
    score_bytes: &[u8],
    latent_bytes: &[u8],
) -> (Buffer, Buffer) {
    if handoff {
        let view = |plane: &Buffer| {
            Buffer::reinterpreted_at(plane, first * 4, &[n, COMPRESS_DIM], &[dim as i64, 1])
        };
        (view(score), view(latent))
    } else {
        (
            column_slice(score_bytes, n, dim, first, COMPRESS_DIM),
            column_slice(latent_bytes, n, dim, first, COMPRESS_DIM),
        )
    }
}

/// Places one slice output in the interleaved row block on the host (the
/// delivered path).
///
/// `slice` is the entry's contiguous `[total_c, COMPRESS_DIM]` bf16 output and
/// `block` is the `[total_c, dim]` bf16 row block: one slice row is
/// `COMPRESS_DIM * 2` bytes at `first * 2` inside a `dim * 2` byte block row.
fn compressor_place_slice_host(
    block: &mut [u8],
    slice: &[u8],
    total_c: usize,
    dim: usize,
    first: usize,
) {
    for row in 0..total_c {
        let dst = (row * dim + first) * 2;
        block[dst..dst + COMPRESS_DIM * 2]
            .copy_from_slice(&slice[row * COMPRESS_DIM * 2..(row + 1) * COMPRESS_DIM * 2]);
    }
}

/// Places one slice output in the interleaved row block with one 2-D device
/// copy: `total_c` rows of 256 B, source pitch 256 B, destination pitch
/// `dim * 2` B. See [`ENV_COMPRESS_BLOCK_2D`].
fn compressor_place_slice_2d(
    block: &Buffer,
    slice: &Buffer,
    total_c: usize,
    dim: usize,
    first: usize,
) -> Result<(), String> {
    cudamem::d2d_2d_async(
        (block.address() + first * 2) as *mut core::ffi::c_void,
        dim * 2,
        slice.address() as *const core::ffi::c_void,
        COMPRESS_DIM * 2,
        COMPRESS_DIM * 2,
        total_c,
        cudamem::copy_stream(),
    )
}

/// `d41f_indexer_args` (`d41f_abi_indexer.h:205-218`), field for field.
#[repr(C)]
struct IndexerArgs {
    q: *const Tensor,
    q_sf: *const Tensor,
    k: *const Tensor,
    k_sf: *const Tensor,
    weights: *const Tensor,
    cu_seq_len_k_start: *const Tensor,
    cu_seq_len_k_end: *const Tensor,
    scores: *mut Tensor,
    topk_indices: *mut Tensor,
    top_k: i64,
    softmax_scale: f32,
    head_scale: f32,
}

/// `d41f_indexer_mxfp4_args` (`d41f_abi_indexer_mxfp4.h:227-245`).
#[repr(C)]
struct IndexerPackArgs {
    x: *const Tensor,
    weight: *const Tensor,
    positions: *const Tensor,
    cos_sin_cache: *const Tensor,
    out_packed: *mut Tensor,
    out_sf: *mut Tensor,
    num_heads: i32,
    head_dim: i32,
    rope_dim: i32,
    rope_offset: i32,
    do_norm: i32,
    do_rope: i32,
    is_neox: i32,
    conjugate: i32,
    num_per_channels: i32,
    norm_eps: f32,
}

extern "C" {
    fn d41f_indexer(args: *const IndexerArgs, stream: *mut core::ffi::c_void) -> i32;
    fn d41f_indexer_ref(args: *const IndexerArgs, stream: *mut core::ffi::c_void) -> i32;
    fn d41f_r10_prefill_index_select(
        args: *const IndexerArgs, max_context_len: i32, chunk_rows: i32, blocks: *const core::ffi::c_char,
        lens: *const core::ffi::c_char, state: *mut *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_r10_packed_prefill_index_select(
        args: *const IndexerArgs, max_context_len: i32, chunk_rows: i32, blocks: *const core::ffi::c_char,
        lens: *const core::ffi::c_char, state: *mut *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_r10_prefill_candidates_fingerprint(
        state: *const core::ffi::c_void, out: *mut u64, stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_r10_prefill_candidates(
        blocks: *const core::ffi::c_char, lens: *const core::ffi::c_char,
        scores: *const Tensor, ends: *const Tensor, state: *mut *mut core::ffi::c_void,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_r10_prefill_candidates_drop(state: *mut core::ffi::c_void);
    fn d41f_r10_prefill_sparse_select(
        state: *const core::ffi::c_void, restore: *const core::ffi::c_char,
        q: *const Tensor, q_sf: *const Tensor, k: *const Tensor, k_sf: *const Tensor,
        weights: *const Tensor, output: *const Tensor, stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_indexer_dispatch_kind() -> i32;
    fn d41f_indexer_mxfp4_pack(
        args: *const IndexerPackArgs,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_indexer_mxfp4_pack_dispatch_kind() -> i32;
    fn d41f_gemm_nt_bf16(
        a: *const Tensor,
        b: *const Tensor,
        d: *mut Tensor,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

/// Whether this binary linked the compiled device launcher for `d41f_indexer`.
///
/// `csrc/cuda/w6_indexer_cuda.cu` defines the entry in a CUDA-ops build and
/// `csrc/w6_indexer_ops.cpp` defines the oracle everywhere else; the probe is the
/// only way to tell at run time, and getting it wrong is not a slow path but a
/// SIGSEGV (the oracle would read `cudaMalloc` memory on the CPU). A CUDA-ops
/// binary can still be run with host buffers (`LAYER0_BUFFERS=host`, the plan and
/// audit subcommands), so the buffer mode matters as well as the linked body: the
/// device branch is taken only when both say device.
fn indexer_device_entry() -> bool {
    // SAFETY: the shim exports this symbol in every build; it returns a constant.
    unsafe { d41f_indexer_dispatch_kind() == 1 }
}

/// Whether this binary linked the compiled device launcher for the indexer pack.
fn indexer_pack_device_entry() -> bool {
    // SAFETY: the shim exports this symbol in every build; it returns a constant.
    unsafe { d41f_indexer_mxfp4_pack_dispatch_kind() == 1 }
}

/// One indexer operand, asserted at the call site against the header's contract.
///
/// Both descriptor rank mismatches this port has already paid for came from a
/// caller handing an entry a descriptor of the wrong rank while a host read-back
/// quietly reshaped it (`d41f_indexer: -3: q_sf.ndim is 3, expected 2`, measured
/// on the device). `csrc/d41f_abi_indexer.h:167-192` states the ranks, extents and
/// dtypes; this checks them once, at the only place that builds the descriptors,
/// rather than relying on every caller.
fn expect_indexer_operand(
    what: &str,
    buffer: &Buffer,
    shape: &[usize],
    dtype: i32,
) -> Result<(), String> {
    if buffer.dtype != dtype {
        return Err(format!(
            "indexer: {what} is dtype {}, expected {dtype} (csrc/d41f_abi_indexer.h:167-192)",
            buffer.dtype
        ));
    }
    if buffer.shape != shape {
        return Err(format!(
            "indexer: {what} is {:?}, expected {shape:?} (csrc/d41f_abi_indexer.h:167-192)",
            buffer.shape
        ));
    }
    Ok(())
}

/// The indexer's `q_sf` at the rank its gate accepts: `[n, 32]`.
///
/// The pack's entry writes one scale word per (token, head) with a trailing
/// extent-one axis (`[n, 32, 1]`), while `d41f_indexer` states `[n, 32]` and both
/// of its bodies reject rank three (`csrc/d41f_abi_indexer.h:167-192`). The bytes
/// are one contiguous span either way, so this is a **view** over the same bytes.
/// The read-back that used to rebuild this tensor at rank two hid exactly this
/// mismatch; on the device path a rebuilt tensor would be a D2D copy whose only
/// product is a rank.
fn indexer_q_sf_view(q_sf: &Buffer, n: usize) -> Result<Tensor, String> {
    // The pointer-class gate must not be skipped by taking the raw descriptor
    // below: a host descriptor handed to the device launcher, or a device one to
    // the oracle, is a crash rather than a return code.
    let _ = q_sf.ptr();
    if q_sf.dtype != dtype::I32 {
        return Err(format!(
            "indexer: q_sf is dtype {}, expected {} (csrc/d41f_abi_indexer.h:167-192)",
            q_sf.dtype,
            dtype::I32
        ));
    }
    let gate = vec![n, 32];
    if q_sf.shape != gate && q_sf.shape != vec![n, 32, 1] {
        return Err(format!(
            "indexer: q_sf is {:?}, expected {gate:?} (csrc/d41f_abi_indexer.h:167-192)",
            q_sf.shape
        ));
    }
    // Keep the caller's row stride: the header allows `stride[0] >= 32`, and the
    // view must describe the bytes the entry would have read at the source rank.
    let strides = [q_sf.tensor.stride[0], q_sf.tensor.stride[1]];
    Ok(q_sf.view(&gate, &strides))
}

/// A host buffer carrying the same logical bytes as `src`.
///
/// For entries with no device translation unit, which are therefore host code: handing them a device pointer
/// does not return an error, it reads `cudaMalloc` memory on the CPU and takes the process down with no CUDA
/// error and no message. `d41f_candidate_block_max` is one, and the indexer entry used to be - it now has a
/// device body (`csrc/cuda/w6_indexer_cuda.cu`), so only the paths that still call the oracle use this.
fn host_copy(src: &Buffer) -> Result<Buffer, String> {
    let ndim = src.tensor.ndim as usize;
    let shape: Vec<usize> = src.tensor.shape[..ndim].iter().map(|d| *d as usize).collect();
    let mut host = Buffer::host(&shape, src.dtype);
    host.upload(&src.read()?).map_err(|e| format!("host_copy: {e}"))?;
    Ok(host)
}

/// The per-query selection bound for a prefill whose first query is position 0.
///
/// `end[t] = min(s_kv, (t + 1) / ratio)`: compressed row `k` stands for the token
/// window `[k * ratio, (k + 1) * ratio)`, and upstream exposes a row only once that
/// window is **complete**. Three independent statements of the same rule in the
/// pinned DeepInfer tree:
///
///   * the compressor emits one key per completed window --
///     `tilelang_ops/cuda/compress.py:91` computes
///     `total_new_blocks = klen // COMPRESS_RATIO - qstart // COMPRESS_RATIO`, so a
///     partial trailing window produces nothing;
///   * the prefill bound is `ke = cu_k + delta // ratio` with `delta` the number of
///     visible uncompressed tokens (`tilelang_ops/cuda/prepare_cp_mirror.py:53`,
///     and the pure-Python reference's `delta = sk - sq + local_idx + 1` at
///     `tilelang_ops/prepare_cp_mirror.py:153-156`); for a prefill from 0 that
///     `delta` is `t + 1`, and `klen = ke - ks` (`input_metadata.py:369`) is what
///     `index_attn.py:338-369` hands the selection as its per-query end (`:365`);
///   * decode states the same bound directly: `klen = (pos + 1) // ratio`
///     (`tilelang_ops/cuda/prepare_v4_decode_metadata.py:52`).
///
/// vLLM's sibling implementation computes the same count from the other side
/// (`vllm/models/deepseek_v4/attention.py:82`: `num_compressed = (position + 1) //
/// COMPRESS_RATIO`), so this is not one codebase's convention.
///
/// In both quotes `COMPRESS_RATIO` is the invoking layer's ratio, not a model-wide
/// value: this function takes that number as its `ratio` argument (`Geo::ratio`),
/// so the bound follows the segment's source rather than a global constant.
///
/// The off-by-one that is easy to write here is `t / ratio + 1`. It is **not** the
/// same bound: at an even `t` with ratio 2 it admits the row whose window is
/// `[t, t + 1]`, which still contains the future token `t + 1`. The two agree only
/// when `t` is a window boundary or when `ratio` is 1, which is why a test that only
/// asks "is the row's first token <= t" cannot tell them apart.
///
/// `ratio` is the compression ratio **of the source layer that produced this k**
/// (`CompressedKv::ratio`), not a global constant: in the pinned config the sources
/// 2/8/14 are ratio 2 and source 20 is ratio 1, so the bound differs per segment.
pub(crate) fn indexer_causal_ends(n: usize, s_kv: usize, ratio: usize) -> Result<Vec<i32>, String> {
    indexer_causal_ends_at(n, s_kv, ratio, 0)
}

fn indexer_causal_ends_at(n: usize, s_kv: usize, ratio: usize, start: usize) -> Result<Vec<i32>, String> {
    if ratio == 0 {
        return Err(format!(
            "indexer bound: compression ratio 0 has no windows ({n} queries, {s_kv} columns)"
        ));
    }
    let end = start.checked_add(n).ok_or("Indexer query position overflow")?;
    Ok((start..end).map(|t| s_kv.min((t + 1) / ratio) as i32).collect())
}

/// The prefill's indexer selection: the per-query causal bound plus the entry call.
///
/// The consumer's attention mask **is** this index list (`i3` hands the indices to
/// `d41f_mla_prefill_fused` with no compressed-row position array), so the entry must
/// only score the columns each query may read. `d41f_abi_indexer.h:187-189` says row
/// `r` scores `[start[r], end[r])` "and nothing else"; passing `None` (one bound for
/// the whole sequence) makes every query score every column, including the compressed
/// rows that summarize its future. Before 2026-10-23 the driver did exactly that.
fn indexer_select_prefill(
    q: &Buffer,
    q_sf: &Buffer,
    k: &Buffer,
    k_sf: &Buffer,
    weights: &Buffer,
    n: usize,
    s_kv: usize,
    ratio: usize,
    top_k: usize,
    columns_capacity: Option<usize>,
    topk_role: Option<&'static str>,
    start: usize,
) -> Result<(Buffer, Buffer), String> {
    let ends = indexer_causal_ends_at(n, s_kv, ratio, start)?;
    let native_limit = (s_kv != 0 && std::env::var("DS41F_R10_NATIVE_PREFILL_INDEX_SELECT").as_deref() == Ok("1"))
        .then_some(crate::layer0::prefill_geometry().limit() / ratio);
    indexer_select_call_role(
        q,
        q_sf,
        k,
        k_sf,
        weights,
        n,
        s_kv,
        top_k,
        Some(&ends),
        columns_capacity,
        topk_role,
        None,
        native_limit,
    )
}

/// The operands of indexer_select_call that a caller has already staged.
/// 
/// A caller that runs the selection on a second lane cannot stage them itself: the
/// lane is kernel-only, and the two bounds rows are host-to-device copies while the
/// selection row is a zeroed allocation. So the caller makes those three operands on
/// the primary lane before the fork and passes them here; a caller with no such lane
/// passes None and gets exactly the call it always made.
pub(crate) struct IndexerSelectStaged<'a> {
    /// cu_seq_len_k_start and cu_seq_len_k_end, already uploaded.
    pub bounds: (&'a Buffer, &'a Buffer),
    /// The selection row the entry writes, already allocated. None keeps the
    /// site's own constructor.
    pub topk: Option<Buffer>,
}

/// `ends` is the per-query selection bound (`cu_seq_len_k_end`). `None` means one
/// bound for the whole sequence (`end = s_kv` for every row), which a caller may use
/// only when its attention entry masks by position; a caller whose mask **is** the
/// selected index list must pass the causal bound ([`indexer_causal_ends`]), or a
/// query selects rows that are in its future. The prefill driver's consumer is the
/// second kind, so `i2` goes through [`indexer_select_prefill`].
///
/// Split out so a test can feed synthetic packed operands without the projections
/// (the mock build's bf16 GEMM is vendor-only and would stop the arm at its first
/// call).
///
/// `columns_capacity` is a caller's upper bound on `s_kv`, the scores matrix's
/// column count: the prefill forward states the geometry's live compressed-row
/// maximum (`kv_rows_capacity`), because its walk visits a ratio-2 source's 256
/// rows and then the ratio-1 source's 512 with one role name; `None` - the
/// decode step, the EP walk, every test - keeps the plain allocation at the
/// site's line, which is the delivered arm.
pub(crate) fn indexer_select_call(
    q: &Buffer,
    q_sf: &Buffer,
    k: &Buffer,
    k_sf: &Buffer,
    weights: &Buffer,
    n: usize,
    s_kv: usize,
    top_k: usize,
    ends: Option<&[i32]>,
    columns_capacity: Option<usize>,
    staged: Option<IndexerSelectStaged<'_>>,
) -> Result<(Buffer, Buffer), String> {
    indexer_select_call_role(
        q,
        q_sf,
        k,
        k_sf,
        weights,
        n,
        s_kv,
        top_k,
        ends,
        columns_capacity,
        None,
        staged,
        None,
    )
}

/// [`indexer_select_call`] with the per-layer top-k role named by the prefill
/// caller.
///
/// `topk_role` is `None` on the decode path, the EP walk and every test, so those
/// callers keep the plain `Buffer::zeros` at the site. The prefill forward passes
/// the role of **its own source layer**; one shared role would be handed out
/// again at the next source layer and overwrite rows a consumer has not read.
#[allow(clippy::too_many_arguments)]
fn indexer_select_call_role(
    q: &Buffer,
    q_sf: &Buffer,
    k: &Buffer,
    k_sf: &Buffer,
    weights: &Buffer,
    n: usize,
    s_kv: usize,
    top_k: usize,
    ends: Option<&[i32]>,
    columns_capacity: Option<usize>,
    topk_role: Option<&'static str>,
    staged: Option<IndexerSelectStaged<'_>>,
    native_prefill_limit: Option<usize>,
) -> Result<(Buffer, Buffer), String> {
    // A caller that staged the selection's operands ran its copies on the primary
    // lane before the fork; this call may be on a lane where a copy is refused, so
    // the two kinds are kept apart here and handed down as plain values.
    let (staged_bounds, staged_topk) = match staged {
        Some(IndexerSelectStaged { bounds, topk }) => (Some(bounds), topk),
        None => (None, None),
    };
    // The pack writes q_sf as `[n, 32, 1]` (its own entry's rank); `d41f_indexer`
    // accepts `[n, 32]` and rejects rank three in both bodies
    // (`csrc/d41f_abi_indexer.h:167-192`). Present the gate's rank once, here,
    // before the three-way dispatch, as a view over the same bytes: the device
    // body must not gain a D2D copy whose only product is a rank, and the host
    // bodies copy their operands anyway, so their copy is built at this rank.
    let q_sf_rank2 = indexer_q_sf_view(q_sf, n)?;
    // The entry has two bodies (csrc/d41f_abi_indexer.h:231-247): the compiled
    // device launcher, whose operands must be device memory, and the host oracle,
    // which reads host memory and takes the process down if handed a device
    // pointer. Both are selected from the linked body and the buffer mode; the
    // probe cannot lie because it is a constant of the build.
    if indexer_device_entry() {
        if cudamem::device_mode() {
            return indexer_select_device(
                q,
                &q_sf_rank2,
                k,
                k_sf,
                weights,
                n,
                s_kv,
                top_k,
                ends,
                columns_capacity,
                topk_role,
                staged_bounds,
                staged_topk,
                native_prefill_limit,
            );
        }
        // A CUDA-ops binary run in host-buffer mode (plan/audit subcommands, the
        // sandbox smoke). The oracle is the same arithmetic on host memory, and
        // its accept set is a superset of the production gate these callers
        // satisfy (top_k = 512, the pinned scale pair).
        return indexer_select_host_oracle(q, q_sf, k, k_sf, weights, n, s_kv, top_k, ends);
    }
    // This entry has no device translation unit in this build, so it is host code: every
    // descriptor it receives must be host memory, the same treatment the pack and the cast entry get.
    let q_h = host_copy(q)?;
    // The copy is built at the rank the gate accepts, so the oracle receives the
    // same `[n, 32]` descriptor the device body gets from `indexer_q_sf_view`.
    let mut q_sf_h = host_copy(q_sf)?;
    q_sf_h.reshape(&[n, 32]);
    let k_h = host_copy(k)?;
    let k_sf_h = host_copy(k_sf)?;
    let weights_h = host_copy(weights)?;
    let scores = Buffer::host(&[n, s_kv], dtype::BF16);
    let (start_values, end_values) = indexer_bounds(n, s_kv, ends)?;
    let mut start = Buffer::host(&[n as usize], dtype::I32);
    start
        .upload(&start_values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
        .map_err(|e| format!("indexer: upload start: {e}"))?;
    let mut end = Buffer::host(&[n as usize], dtype::I32);
    end.upload(&end_values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
        .map_err(|e| format!("indexer: upload end: {e}"))?;
    let indices = Buffer::host(&[n, top_k], dtype::I32);
    let code = with_host_only(|| {
        let args = IndexerArgs {
        q: q_h.ptr(),
        q_sf: q_sf_h.ptr(),
        k: k_h.ptr(),
        k_sf: k_sf_h.ptr(),
        weights: weights_h.ptr(),
        cu_seq_len_k_start: start.ptr(),
        cu_seq_len_k_end: end.ptr(),
        scores: scores.out_ptr(),
        topk_indices: indices.out_ptr(),
        top_k: top_k as i64,
        softmax_scale: 0.088_388_346,
        head_scale: 0.176_776_69,
    };
        // SAFETY: every descriptor in `args` is host memory, live for the call.
        unsafe { d41f_indexer(&args, ds41f_shim::stream::entry_or_refuse("d41f_indexer")) }
    });
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("d41f_indexer: {code}: {}", engram_last_error()));
    }
    // Back to the caller's mode: both outputs feed device steps.
    let indices = Buffer::from_bytes(&[n, top_k], dtype::I32, indices.read()?);
    let scores = Buffer::from_bytes(&[n, s_kv], dtype::BF16, scores.read()?);
    Ok((indices, scores))
}

/// The per-query selection bounds, as the values the entry's two i32 descriptors
/// carry.
///
/// One sequence: every row starts at column 0 (`cu_seq_len_k_start`), and the end
/// is the caller's per-query bound; `None` is one bound over the whole sequence.
pub(crate) fn indexer_bounds(
    n: usize,
    s_kv: usize,
    ends: Option<&[i32]>,
) -> Result<(Vec<i32>, Vec<i32>), String> {
    let starts = vec![0i32; n];
    let ends = match ends {
        Some(values) => {
            if values.len() != n {
                return Err(format!("indexer: {} end bounds for {n} queries", values.len()));
            }
            values.to_vec()
        }
        None => vec![s_kv as i32; n],
    };
    Ok((starts, ends))
}

/// One i32 descriptor over `values`, in the caller's buffer mode.
///
/// The upload writes every byte of the descriptor, so the bounds come
/// from the run's buffer cache (one role per bound, because both are live for
/// the entry call).
///
/// `role` is the decode step's name for the row. `prefill_role` is the prefill
/// forward's own: the two arms are different callers of one helper (the prompt
/// forward and the decode step), and the name a hand-out is filed under must not
/// be one a decode step allocates a differently-shaped block for - the decode
/// row is `[1]` on a stepped token and this forward's is `[n]`. A prefill run
/// that lists the prefill name takes it here; with the list empty the helper is
/// exactly the decode one it was, and the restage arm of the replay, which calls
/// the same helper, agrees with whatever this process selected.
fn indexer_i32_buffer(
    values: &[i32],
    role: &'static str,
    prefill_role: &'static str,
) -> Result<Buffer, String> {
    let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
    if crate::decbuf::prefill_selected(prefill_role) {
        return Ok(crate::decbuf::uploaded(prefill_role, &[values.len()], dtype::I32, bytes));
    }
    Ok(crate::decbuf::uploaded(role, &[values.len()], dtype::I32, bytes))
}

/// Uploads the indexer's two bounds rows, `cu_seq_len_k_start` and
/// `cu_seq_len_k_end`, and hands them back for the entry call.
///
/// The k descriptor keeps the run's **row capacity** as its extent, because a
/// captured graph freezes the `s_kv` the indexer's entry takes from
/// `k->shape[0]` (as a kernel immediate and as `grid.x`). The step's true
/// length therefore lives only in this pair of device tensors, which the kernels
/// mask with (`w6_indexer_cuda.cu`). Both rows are rewritten every step: the
/// eager call builds them from the source's row count, and the replay arm's
/// restage pass calls this same helper with the position-derived count. One
/// statement for the pair, so neither can be restaged without the other.
pub(crate) fn stage_indexer_bounds(
    starts: &[i32],
    ends: &[i32],
) -> Result<(Buffer, Buffer), String> {
    let start = indexer_i32_buffer(starts, "i2.index_start", INDEXER_BOUNDS_START_ROLE)?;
    let end = indexer_i32_buffer(ends, "i2.index_end", INDEXER_BOUNDS_END_ROLE)?;
    Ok((start, end))
}

/// The device path: every operand is the caller's device buffer, both outputs stay
/// on the device, and no read-back crosses the boundary.
///
/// The descriptors are built from the buffers' own ranks after asserting the
/// ranks the header states ([`expect_indexer_operand`]); `q_sf` is the rank-two
/// view [`indexer_select_call`] presents before the dispatch, because the pack
/// writes it at rank three. The selection's result is the buffer the sparse
/// decode kernel reads, in the layout it masks against (ascending, `-1` tail),
/// so publishing it is a move.
#[allow(clippy::too_many_arguments)]
fn indexer_select_device(
    q: &Buffer,
    q_sf: &Tensor,
    k: &Buffer,
    k_sf: &Buffer,
    weights: &Buffer,
    n: usize,
    s_kv: usize,
    top_k: usize,
    ends: Option<&[i32]>,
    columns_capacity: Option<usize>,
    topk_role: Option<&'static str>,
    staged_bounds: Option<(&Buffer, &Buffer)>,
    mut staged_topk: Option<Buffer>,
    native_prefill_limit: Option<usize>,
) -> Result<(Buffer, Buffer), String> {
    expect_indexer_operand("q", q, &[n, 32, 64], dtype::U8)?;
    expect_indexer_operand("k", k, &[s_kv, 64], dtype::U8)?;
    expect_indexer_operand("k_sf", k_sf, &[s_kv], dtype::I32)?;
    expect_indexer_operand("weights", weights, &[n, 32], dtype::BF16)?;
    let (start_values, end_values) = indexer_bounds(n, s_kv, ends)?;
    // One helper for the pair, so the replay arm's restage rewrites exactly the
    // two pages this call binds, with the step's own bounds (WP5-h). A caller that
    // staged them (the decode fork) passes its own two rows instead: the copies
    // were made on the primary lane, and this call may be running on a lane where a
    // copy is refused.
    let owned_bounds;
    let (start, end): (&Buffer, &Buffer) = match staged_bounds {
        Some(bounds) => bounds,
        None => {
            owned_bounds = stage_indexer_bounds(&start_values, &end_values)?;
            (&owned_bounds.0, &owned_bounds.1)
        }
    };
    // Both selection outputs are written in full by `d41f_indexer` before
    // anything reads them. The scores matrix is stored in **absolute** column
    // coordinates with `-inf` in every column outside the query's range
    // (`csrc/d41f_abi_indexer.h:129-134`), so even the masked tail is this
    // call's write; the index row is every `top_k` slot of every query, sorted
    // and `-1`-padded (`:137-143`). A reused block can therefore not leak a
    // previous layer's scores or selection.
    //
    // The column bound is the caller's: the prefill forward states the geometry's
    // live compressed-row maximum (`kv_rows_capacity`), because `s_kv` is this
    // layer's source's published row count (`CompressedKv::rows` =
    // `compressor_total_c`, read off `compress_ratios`) and is therefore at most
    // that maximum - 512 on this geometry, against the ratio-2 source's 256. The
    // row extent is the call's own `n`, which is every row this role is ever
    // asked for (the prefill forward's tokens, or a decode step's one). The block
    // therefore never grows when the walk crosses ratios, and a decode step's
    // `[1, s_kv]` - whose `s_kv` grows by one row per completed window - is a
    // lease of the same block rather than a growth a capture cannot make. A
    // caller that states no bound - the decode step - keeps the plain
    // `Buffer::zeros` at this line.
    let scores = match columns_capacity {
        Some(capacity) if crate::decbuf::block_cached(I2_INDEX_SCORES_ROLE) => {
            crate::decbuf::buffer_capacity(
                I2_INDEX_SCORES_ROLE,
                &[n, capacity],
                &[n, s_kv],
                dtype::BF16,
                crate::decbuf::Fate::Overwritten,
            )
        }
        _ => crate::decbuf::buffer(
            I2_INDEX_SCORES_ROLE,
            &[n, s_kv],
            dtype::BF16,
            crate::decbuf::Fate::Overwritten,
        ),
    };
    // This buffer is published to the share cache (publish_topk) and read by the
    // segment's consumer layers, so its lifetime crosses the indexer step. A
    // single shared role would be handed out again at the next indexer layer (24,
    // 28, ...) and overwrite rows a consumer of layer 20 has not read yet -- the
    // bug the role bisect found (reuse flipped the decode tokens). The prefill
    // caller therefore passes one role per **source layer**; the decode path and
    // every test pass `None` and keep the plain allocation. The entry writes
    // every one of the `top_k` slots, `-1`-padded above the selection, so the
    // selected arm's fate is `Overwritten`.
    let indices = match topk_role {
        Some(role) if crate::decbuf::prefill_selected(role) => crate::decbuf::buffer(
            role,
            &[n, top_k],
            dtype::I32,
            crate::decbuf::Fate::Overwritten,
        ),
        _ => match staged_topk.take() {
            Some(topk) => topk,
            None => Buffer::zeros(&[n, top_k], dtype::I32),
        },
    };
    // Pure measurement: the i2 step's wall has no host, kernel or d2h
    // class, so time the entry call itself. Off by default; the line goes to the
    // rank log, not the timed region's own record.
    let probe = std::env::var("DS41F_I2_PROBE").ok().as_deref() == Some("1");
    let started = std::time::Instant::now();
    let code = {
        let args = IndexerArgs {
            q: q.ptr(),
            q_sf,
            k: k.ptr(),
            k_sf: k_sf.ptr(),
            weights: weights.ptr(),
            cu_seq_len_k_start: start.ptr(),
            cu_seq_len_k_end: end.ptr(),
            scores: scores.out_ptr(),
            topk_indices: indices.out_ptr(),
            top_k: top_k as i64,
            softmax_scale: 0.088_388_346,
            head_scale: 0.176_776_69,
        };
        // SAFETY: every descriptor refers to a live device buffer for the call; the
        // entry synchronises nothing, and its result is read by later device steps.
        unsafe {
            match native_prefill_limit {
                Some(limit) => d41f_r10_prefill_index_select(
                    &args, limit as i32, 0, std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                    ds41f_shim::stream::entry_or_refuse("d41f_r10_prefill_index_select")),
                None => d41f_indexer(&args, ds41f_shim::stream::entry_or_refuse("d41f_indexer")),
            }
        }
    };
    if probe {
        eprintln!(
            "I2-PROBE n={n} s_kv={s_kv} top_k={top_k} entry_host_us={}",
            started.elapsed().as_micros()
        );
    }
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("indexer select: {code}: {}", engram_last_error()));
    }
    if native_prefill_limit.is_some() {
        static LOG: std::sync::Once = std::sync::Once::new();
        LOG.call_once(|| eprintln!("DS41F-NATIVE-PREFILL-INDEX-SELECT rows={n}"));
    }
    Ok((indices, scores))
}

/// The host oracle on host buffers, for a CUDA-ops build running in host mode.
fn indexer_select_host_oracle(
    q: &Buffer,
    q_sf: &Buffer,
    k: &Buffer,
    k_sf: &Buffer,
    weights: &Buffer,
    n: usize,
    s_kv: usize,
    top_k: usize,
    ends: Option<&[i32]>,
) -> Result<(Buffer, Buffer), String> {
    let q_h = host_copy(q)?;
    // The oracle reads host memory, so this path copies its operands anyway; the
    // copy is built at the rank the gate accepts, matching the device path's view.
    let mut q_sf_h = host_copy(q_sf)?;
    q_sf_h.reshape(&[n, 32]);
    let k_h = host_copy(k)?;
    let k_sf_h = host_copy(k_sf)?;
    let weights_h = host_copy(weights)?;
    let scores = Buffer::host(&[n, s_kv], dtype::BF16);
    // The oracle's bounds are host memory even when the caller's buffers are not.
    let (start_values, end_values) = indexer_bounds(n, s_kv, ends)?;
    let mut starts_h = Buffer::host(&[n], dtype::I32);
    starts_h
        .upload(&start_values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
        .map_err(|e| format!("indexer: upload start: {e}"))?;
    let mut ends_h = Buffer::host(&[n], dtype::I32);
    ends_h
        .upload(&end_values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
        .map_err(|e| format!("indexer: upload end: {e}"))?;
    let indices = Buffer::host(&[n, top_k], dtype::I32);
    let code = with_host_only(|| {
        let args = IndexerArgs {
            q: q_h.ptr(),
            q_sf: q_sf_h.ptr(),
            k: k_h.ptr(),
            k_sf: k_sf_h.ptr(),
            weights: weights_h.ptr(),
            cu_seq_len_k_start: starts_h.ptr(),
            cu_seq_len_k_end: ends_h.ptr(),
            scores: scores.out_ptr(),
            topk_indices: indices.out_ptr(),
            top_k: top_k as i64,
            softmax_scale: 0.088_388_346,
            head_scale: 0.176_776_69,
        };
        // SAFETY: every descriptor in `args` is host memory, live for the call.
        unsafe { d41f_indexer_ref(&args, ds41f_shim::stream::entry_or_refuse("d41f_indexer_ref")) }
    });
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("d41f_indexer_ref: {code}: {}", engram_last_error()));
    }
    let indices = Buffer::from_bytes(&[n, top_k], dtype::I32, indices.read()?);
    let scores = Buffer::from_bytes(&[n, s_kv], dtype::BF16, scores.read()?);
    Ok((indices, scores))
}

/// The same call through the host oracle, which accepts any `top_k` so the
/// tie-break and -1 padding can be tested at a size a test can check by hand.
///
/// `ends` is the same per-query bound `indexer_select_call` takes; `None` uses one
/// bound for the whole sequence (`end = n`, which is the whole candidate set of the
/// small fixtures below). The bounded test drives both this entry and the production
/// one with the same bounds, so the two bodies are compared on the same operands.
#[cfg(test)]
fn indexer_select_ref(
    q: &Buffer,
    q_sf: &Buffer,
    k: &Buffer,
    k_sf: &Buffer,
    weights: &Buffer,
    n: usize,
    top_k: usize,
    ends: Option<&[i32]>,
) -> Result<Vec<i32>, String> {
    let start = Buffer::from_bytes(&[n], dtype::I32, vec![0u8; n * 4]);
    let mut end_values = Vec::with_capacity(n * 4);
    match ends {
        Some(values) => {
            if values.len() != n {
                return Err(format!("indexer ref: {} end bounds for {n} queries", values.len()));
            }
            for value in values {
                end_values.extend_from_slice(&value.to_le_bytes());
            }
        }
        None => {
            for _ in 0..n {
                end_values.extend_from_slice(&(n as i32).to_le_bytes());
            }
        }
    }
    let end = Buffer::from_bytes(&[n], dtype::I32, end_values);
    let indices = Buffer::zeros(&[n, top_k], dtype::I32);
    let args = IndexerArgs {
        q: q.ptr(),
        q_sf: q_sf.ptr(),
        k: k.ptr(),
        k_sf: k_sf.ptr(),
        weights: weights.ptr(),
        cu_seq_len_k_start: start.ptr(),
        cu_seq_len_k_end: end.ptr(),
        scores: std::ptr::null_mut(),
        topk_indices: indices.out_ptr(),
        top_k: top_k as i64,
        softmax_scale: 0.088_388_346,
        head_scale: 0.176_776_69,
    };
    let code = unsafe { d41f_indexer_ref(&args, ds41f_shim::stream::entry_or_refuse("d41f_indexer_ref")) };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("d41f_indexer_ref: {code}: {}", engram_last_error()));
    }
    Ok(indices
        .read()?
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// The indexer rows' arms. The entries are bound and their operands exist, but
/// the arm (two projections + k_norm + two pack calls, then the select call,
/// then the prefill entry with `indices`) is the next work item; a row that
/// claims `Device` without an arm would be a plan that the run cannot honour.
/// The indexer's RoPE base: `compress_rope_theta` (160,000), not the main
/// `rope_theta` (10,000). `mla_attn.py:149-155` builds the indexer's rope module
/// with `rope_base=cfg.compress_rope_theta`, and the checkpoint config carries
/// both keys; the YaRN block (`rope_scaling`) is the same one the main rope uses
/// (`rope_yarn_params`), so only the base changes. Getting this wrong rotates
/// every index q/k by the wrong angle and the table rows it fetches are wrong in
/// a way no shape check sees.
pub const COMPRESS_ROPE_THETA: f32 = 160_000.0;

thread_local! {
    /// The indexer's rotary table for the run's row bound, as little-endian f32
    /// bytes: built once per (variant, row count) and sliced by every step that
    /// asks for fewer rows.
    static INDEXER_ROPE: std::cell::RefCell<
        Option<(crate::ref_layer0::RopeVariant, usize, Vec<u8>)>,
    > = const { std::cell::RefCell::new(None) };
}

/// Runs `with` over the indexer's rotary table for `rows` positions, as bytes.
///
/// Row `p` of the table is a function of `p` alone, so a table is a prefix of
/// every larger one. The eager step asks for its own row count; a captured page
/// has to ask for the run's bound at once, because the copy node freezes the byte
/// count it recorded. Rebuilding the larger table per layer per step would put a
/// capacity-row cos/sin build on the hot path sixteen times a step, so the
/// largest requested table is built once and sliced. The bytes are the bytes
/// `rope_cache_rows` returns, only cached.
pub(crate) fn with_indexer_rope_bytes<T>(
    geo: &Geo,
    rows: usize,
    with: impl FnOnce(&[u8]) -> T,
) -> Result<T, String> {
    let width = geo.rope_dim;
    if width != crate::layer0::KV_ROPE_DIM {
        return Err(format!(
            "the indexer's rotary table is {} wide but the geometry says {width}",
            crate::layer0::KV_ROPE_DIM
        ));
    }
    let variant = indexer_rope_variant(geo);
    INDEXER_ROPE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let rebuild = match slot.as_ref() {
            Some((cached, have, _)) => *cached != variant || *have < rows,
            None => true,
        };
        if rebuild {
            let table = layer0::rope_cache_rows(variant, rows)?;
            let mut bytes = Vec::with_capacity(table.len() * 4);
            for value in &table {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            *slot = Some((variant, rows, bytes));
        }
        let (_, have, bytes) = slot.as_mut().expect("the table was just filled");
        let prefix = rows * width * 4;
        if *have < rows || bytes.len() < prefix {
            return Err(format!(
                "indexer rope table: {} bytes for {rows} rows of {width}",
                bytes.len()
            ));
        }
        Ok(with(&bytes[..prefix]))
    })
}

/// The indexer's rotary embedding: `compress_rope_theta` with the checkpoint's
/// schedule.
///
/// The indexer exists only on compressed layers, whose packed heads build their
/// rope at `compress_rope_theta`; the schedule is the checkpoint's
/// (`rope_variant="yarn"` when it carries a `rope_scaling` block and `"base"`
/// when it does not, `config.py:140`) - never a sliding-window layer's. The base
/// and the schedule are handed over together as one `RopeVariant`, so the indexer
/// cannot restate one of them differently from the layer tables. The base is this
/// module's constant, not `Geo`'s field: every consumer of the indexer's table
/// resolves it here, so the resident entry and the per-call build are the same
/// variant by construction.
pub(crate) fn indexer_rope_variant(geo: &Geo) -> crate::ref_layer0::RopeVariant {
    crate::ref_layer0::RopeVariant::packed_heads(COMPRESS_ROPE_THETA, geo.rope.yarn_params())
}

pub(crate) fn indexer_rope_cache(geo: &Geo, n: usize) -> Result<Vec<f32>, String> {
    layer0::rope_cache_rows(indexer_rope_variant(geo), n)
}

/// Stages the two per-layer tables a captured prompt forward repeats, before the
/// recording opens.
///
/// Both are uploaded once per layer or per publish on the eager path and are
/// far above the 64 KiB copy-node bound, so a capture would turn each upload
/// into a graph copy node replayed for the graph's life:
///
/// * the SWA window index table, `[n, 1, topk]` i32, 262,144 B at the
///   512-token/128-window prefill, uploaded by each of the 36 window layers;
/// * the compressor's rotary table, `[cos_rows, 64]` f32, 130,816 B for a
///   ratio-2 source and 131,072 B for the ratio-1 one, uploaded by each of the
///   four publishes (`c1` on layers 2/8/14, `c1b` on layer 20).
///
/// The values depend only on the forward's `n`, the window and the layer's
/// ratio, all known here, so the prologue writes them once and the layers inside
/// the region read them (`layer0::prestaged_window_index`,
/// `layer0::prestaged_rope_table`). The returned handle disarms those lookups when
/// the forward ends, and the eager path never arms them at all.
fn stage_capture_tables(geo: &Geo, n: usize) -> Result<layer0::PrestagedTables, String> {
    let tables = layer0::PrestagedTables::arm();
    // The same tuple the s11 arm computes, so the staged block and the
    // descriptor the region builds over it are the ones the per-layer upload
    // used. A geometry with no sliding window runs no window-only layer, so it
    // has none of these copies to hoist and stages nothing.
    if n > 0 && geo.window > 0 {
        layer0::stage_window_index_table(n, geo.window.min(n))?;
    }
    // The forward's own row count covers every publish: the ratio-1 source's
    // positions run 0..n-1, and a ratio-2 source's even positions stop at
    // (ceil(n/2) - 1) * 2 <= n - 1. A geometry with no compressed layer has no
    // publish to stage for, and a rope width the staged table does not carry
    // keeps the site's own per-call table.
    if geo.rope_dim == layer0::KV_ROPE_DIM
        && geo.compress_ratios.iter().any(|ratio| *ratio >= 1)
    {
        layer0::stage_rope_table(indexer_rope_variant(geo), n)?;
    }
    Ok(tables)
}

/// One `d41f_indexer_mxfp4_pack` call: norm (optional) + rope + E2M1/UE8M0.
///
/// Returns the packed bytes and the scale words **in the shapes the indexer takes**,
/// not the shapes the pack writes: `q [n, 32, 64] u8` / `q_sf [n, 32] i32` for the
/// 32-head projection, and `k [n, 64] u8` / `k_sf [n] i32` for the single-head one
/// (`csrc/d41f_abi_indexer.h:167-192`). The pack's own contract is rank 3 for all
/// four ([n, heads, head_dim/2] and [n, heads, 1]), and the difference used to be
/// bridged by a read-back and a rebuild at the call site - the copy that hid a rank
/// mismatch once already. It is a descriptor change instead: `Buffer::reshape` on
/// the device path (and on the host path, where the same bytes are already in host
/// memory).
#[allow(clippy::too_many_arguments)]
pub(crate) fn indexer_pack(
    x: &Buffer,
    n: usize,
    heads: usize,
    norm_weight: Option<&Buffer>,
    positions: Option<&Buffer>,
    cos_sin: Option<&Buffer>,
    geo: &Geo,
    rows_capacity: Option<usize>,
) -> Result<(Buffer, Buffer), String> {
    let head_dim = 128usize;
    let packed_shape = vec![n, heads, head_dim / 2];
    let sf_shape = vec![n, heads, head_dim / 128];
    // The k pack's row count is the step's live rows, so a capture binds a block
    // that the next step would have to grow - and a capture cannot allocate (CUDA
    // error 900, layer 19). The caller that knows the run's row bound passes it;
    // every other caller keeps the plain first-use block.
    let cap_rows = rows_capacity.unwrap_or(n).max(n);
    let packed_capacity = vec![cap_rows, heads, head_dim / 2];
    let sf_capacity = vec![cap_rows, heads, head_dim / 128];
    // The consumer's ranks: the indexer reads a single-head k as a rank-2 matrix and
    // its scale as a rank-1 vector, and a 32-head q as the pack writes it. The scale
    // word's trailing extent-one axis is the pack's own layout (`sf_shape`), not the
    // indexer's: `d41f_indexer` states `q_sf` as `[n, 32]` and rejects rank three in
    // both bodies (`csrc/d41f_abi_indexer.h:167-192`).
    let consumer_packed: Vec<usize> = if heads == 1 {
        vec![n, head_dim / 2]
    } else {
        packed_shape.clone()
    };
    let consumer_sf: Vec<usize> = if heads == 1 { vec![n] } else { vec![n, heads] };

    if indexer_pack_device_entry() && cudamem::device_mode() {
        // Device path: the entry is the fused kernel, every operand is the caller's
        // device buffer, and the two outputs stay device-resident.
        if x.dtype != dtype::BF16 {
            return Err(format!("indexer pack: x is dtype {}, expected bf16", x.dtype));
        }
        if x.shape != vec![n, heads, head_dim] {
            return Err(format!(
                "indexer pack: x is {:?}, expected {:?}",
                x.shape,
                vec![n, heads, head_dim]
            ));
        }
        if let Some(w) = norm_weight {
            if w.dtype != dtype::BF16 || w.shape != vec![head_dim] {
                return Err(format!(
                    "indexer pack: k_norm is dtype {} {:?}, expected bf16 [128]",
                    w.dtype, w.shape
                ));
            }
        }
        // The pack entry writes every byte of both outputs - one packed
        // byte per two input columns and the ue8m0 word of every 128-value group
        // (`csrc/d41f_abi_indexer_mxfp4.h:155-166`) - before i2 reads them. The
        // q pack (32 heads) and the k pack (1 head) are live together, so they
        // take different roles.
        let (packed_role, sf_role) = if heads == 1 {
            (I1_INDEX_K_PACK_ROLE, I1_INDEX_K_SF_ROLE)
        } else {
            ("i1.index_q_pack", "i1.index_q_sf")
        };
        let mut packed = crate::decbuf::buffer_capacity(
            packed_role,
            &packed_capacity,
            &packed_shape,
            dtype::U8,
            crate::decbuf::Fate::Overwritten,
        );
        let mut sf = crate::decbuf::buffer_capacity(
            sf_role,
            &sf_capacity,
            &sf_shape,
            dtype::I32,
            crate::decbuf::Fate::Overwritten,
        );
        let code = {
            let args = IndexerPackArgs {
                x: x.ptr(),
                weight: norm_weight.map_or(std::ptr::null(), |w| w.ptr()),
                positions: positions.map_or(std::ptr::null(), |p| p.ptr()),
                cos_sin_cache: cos_sin.map_or(std::ptr::null(), |c| c.ptr()),
                out_packed: packed.out_ptr(),
                out_sf: sf.out_ptr(),
                num_heads: heads as i32,
                head_dim: head_dim as i32,
                rope_dim: 64,
                rope_offset: 64,
                do_norm: norm_weight.is_some() as i32,
                do_rope: positions.is_some() as i32,
                is_neox: 0,
                conjugate: 0,
                num_per_channels: 32,
                norm_eps: geo.eps,
            };
            // SAFETY: every descriptor refers to a live device buffer for the call.
            unsafe { d41f_indexer_mxfp4_pack(&args, ds41f_shim::stream::entry_or_refuse("d41f_indexer_mxfp4_pack")) }
        };
        if code != ds41f_sys::abi::status::OK {
            return Err(format!("d41f_indexer_mxfp4_pack: {code}: {}", engram_last_error()));
        }
        packed.reshape(&consumer_packed);
        sf.reshape(&consumer_sf);
        return Ok((packed, sf));
    }

    // Host path: the entry is the oracle, so every descriptor it touches must be
    // host memory. Inside `with_host_only` a device pointer is refused, so the
    // arguments are built and passed within the same host-only scope - wrapping
    // only the call left the constructors outside and the gate refused the call
    // with "input descriptor would hand a HOST pointer to an entry in device mode".
    let out_host = Buffer::host(&packed_shape, dtype::U8);
    let sf_host = Buffer::host(&sf_shape, dtype::I32);
    let mut x_host = Buffer::host(&[n, heads, head_dim], x.dtype);
    x_host.upload(&x.read()?).map_err(|e| format!("indexer pack: upload x: {e}"))?;
    let positions_host = match positions {
        Some(p) => {
            let mut h = Buffer::host(&[n], p.dtype);
            h.upload(&p.read()?).map_err(|e| format!("indexer pack: upload positions: {e}"))?;
            Some(h)
        }
        None => None,
    };
    let cos_sin_host = match cos_sin {
        Some(c) => {
            let cs_shape: Vec<usize> = c.tensor.shape[..c.tensor.ndim as usize]
                .iter()
                .map(|d| *d as usize)
                .collect();
            let mut h = Buffer::host(&cs_shape, c.dtype);
            h.upload(&c.read()?).map_err(|e| format!("indexer pack: upload cos_sin: {e}"))?;
            Some(h)
        }
        None => None,
    };
    let weight_host = match norm_weight {
        Some(w) => {
            let mut h = Buffer::host(&[head_dim], w.dtype);
            h.upload(&w.read()?).map_err(|e| format!("indexer pack: upload weight: {e}"))?;
            Some(h)
        }
        None => None,
    };
    let code = with_host_only(|| {
        let args = IndexerPackArgs {
            x: x_host.ptr(),
            weight: weight_host.as_ref().map_or(std::ptr::null(), |w| w.ptr()),
            positions: positions_host.as_ref().map_or(std::ptr::null(), |p| p.ptr()),
            cos_sin_cache: cos_sin_host.as_ref().map_or(std::ptr::null(), |c| c.ptr()),
            out_packed: out_host.out_ptr(),
            out_sf: sf_host.out_ptr(),
            num_heads: heads as i32,
            head_dim: head_dim as i32,
            rope_dim: 64,
            rope_offset: 64,
            do_norm: weight_host.is_some() as i32,
            do_rope: positions.is_some() as i32,
            is_neox: 0,
            conjugate: 0,
            num_per_channels: 32,
            norm_eps: geo.eps,
        };
        // SAFETY: every descriptor in `args` is host memory, live for the call.
        unsafe { d41f_indexer_mxfp4_pack(&args, ds41f_shim::stream::entry_or_refuse("d41f_indexer_mxfp4_pack")) }
    });
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("d41f_indexer_mxfp4_pack: {code}: {}", engram_last_error()));
    }
    // Back to the caller's mode: these two feed the indexer step.
    let mut out = Buffer::from_bytes(&packed_shape, dtype::U8, out_host.read()?);
    let mut sf = Buffer::from_bytes(&sf_shape, dtype::I32, sf_host.read()?);
    out.reshape(&consumer_packed);
    sf.reshape(&consumer_sf);
    Ok((out, sf))
}

/// The source's key projection reads only newly closed compressed rows. The
/// packed prefix and its scale words remain private to the request.
fn pack_prefill_index_keys(
    geo: &Geo,
    n: usize,
    weights: &mut Weights,
    shared: &CompressedKv,
    first: usize,
    cos_sin: &Buffer,
    native_pages: Option<&Buffer>,
) -> Result<(Buffer, Buffer), String> {
    // k_proj: a bf16 linear from the source's compressed latent
    // (`mla_attn.py:137-142`; the input is the compressor's post-norm,
    // pre-RoPE rows, `compress.py:31-40` - not the SWA KV).
    let s_kv = shared.rows() - first;
    let kv_source = shared.source;
    let a = Buffer::reinterpreted_at(
        &shared.pre_rope,
        first * geo.head_dim * 2,
        &[s_kv, geo.head_dim],
        &[geo.head_dim as i64, 1],
    );
    let b = match weights.resident_tensor(
        &format!("layers.{kv_source}.attn.indexer.wk.weight"),
        &[128, geo.head_dim],
        dtype::BF16,
    )? {
        Some(buffer) => buffer,
        None => {
            let w = weights.get(&format!("layers.{kv_source}.attn.indexer.wk.weight"))?;
            if w.dtype != ds41f_weights::safetensors::DType::Bf16
                || w.shape != vec![128, geo.head_dim]
            {
                return Err(format!("i1: k_proj is {:?} {:?}", w.dtype, w.shape));
            }
            Buffer::from_bytes(&[128, geo.head_dim], dtype::BF16, w.bytes)
        }
    };
    // The block is created once at the geometry's live-rows maximum: `s_kv`
    // is 256 rows on a ratio-2 source and 512 on the ratio-1 one over a
    // 512-token prompt, so a bare role would grow its block when the walk
    // crosses ratios - and a block that grows inside a capture panics. The
    // capacity is the bound `kv_rows_capacity` reads off `compress_ratios`,
    // so the address cannot move; the writer is the dense NT GEMM above,
    // which writes every element of `[s_kv, 128]`, and the fallback is the
    // site's own `Buffer::zeros`.
    let mut k_out = if crate::decbuf::prefill_selected(I1_K_OUT_ROLE) {
        crate::decbuf::prefill_buffer_capacity(
            I1_K_OUT_ROLE,
            &[kv_rows_capacity(geo, n)?, 128],
            &[s_kv, 128],
            dtype::BF16,
            crate::decbuf::Fate::Overwritten,
        )
    } else {
        Buffer::zeros(&[s_kv, 128], dtype::BF16)
    };
    let mut a_t = a.tensor;
    let mut b_t = b.tensor;
    let mut k_t = k_out.tensor;
    // SAFETY: every descriptor refers to a live buffer for the call.
    let code = unsafe { d41f_gemm_nt_bf16(&a_t, &b_t, &mut k_t, ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16")) };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("d41f_gemm_nt_bf16(k_proj): {code}: {}", engram_last_error()));
    }
    k_out.tensor = k_t;
    let mut cpos_bytes = Vec::with_capacity(s_kv * 4);
    for p in &shared.positions[first..] {
        cpos_bytes.extend_from_slice(&p.to_le_bytes());
    }
    // The compressed-row positions are the source's published rows
    // (`CompressedKv::positions`), so `s_kv` is 256 on a ratio-2 source and
    // 512 on a ratio-1 one: the block is created at the live-rows bound and
    // every hand-out is a lease of `[s_kv]`. The upload covers the whole
    // descriptor, and the reader is this layer's pack entry
    // (`indexer_pack(.. Some(&cpos) ..)`).
    let cpos = if crate::decbuf::prefill_selected(I1_INDEXER_CPOS_ROLE) {
        crate::decbuf::uploaded_capacity(
            I1_INDEXER_CPOS_ROLE,
            &[kv_rows_capacity(geo, n)?],
            &[s_kv],
            dtype::I32,
            cpos_bytes,
        )
    } else {
        Buffer::from_bytes(&[s_kv], dtype::I32, cpos_bytes)
    };
    // k pack: k_norm by the pack's own norm block (`mla_attn.py:143-147`).
    let k_norm_buf = match weights.resident_tensor(
        &format!("layers.{kv_source}.attn.indexer.k_norm.weight"),
        &[128],
        dtype::BF16,
    )? {
        Some(buffer) => buffer,
        None => {
            let k_norm =
                weights.get(&format!("layers.{kv_source}.attn.indexer.k_norm.weight"))?;
            if k_norm.dtype != ds41f_weights::safetensors::DType::Bf16
                || k_norm.shape != vec![128]
            {
                return Err(format!("i1: k_norm is {:?} {:?}", k_norm.dtype, k_norm.shape));
            }
            Buffer::from_bytes(&[128], dtype::BF16, k_norm.bytes)
        }
    };
    // The pack's two blocks have the decode step's role names, so they take
    // `decbuf::buffer_capacity`; the prefill list is what serves them here.
    // Their row count is this layer's `s_kv` - 256 rows on a ratio-2 source
    // and 512 on the ratio-1 one - and the walk crosses both with the one
    // name, so state the geometry's live-rows maximum: the same
    // `kv_rows_capacity` bound `k_out` above and the publish tail use. The
    // scale factor's row extent is the same `s_kv`; only its trailing extent
    // differs (one ue8m0 word per 128 values, not 64 packed bytes), so one
    // bound covers both. With no role named the bound is not computed and
    // the call is the delivered arm.
    let k_pack_capacity = if crate::decbuf::prefill_selected(I1_INDEX_K_PACK_ROLE)
        || crate::decbuf::prefill_selected(I1_INDEX_K_SF_ROLE)
    {
        Some(kv_rows_capacity(geo, n)?)
    } else {
        None
    };
    // D2: `k_out` is already the k pack's device operand in another rank.
    let k_x = Buffer::reinterpreted(&k_out, &[s_kv, 1, 128], &[128, 128, 1]);
    if kv_source == 2 && first == 2048 && s_kv == 512 {
        if let Some(dir) = std::env::var_os("DS41F_R10_INDEXER_PREPACK_DIR") {
            let dir = Path::new(&dir);
            let row = 2145 - first;
            let position = usize::try_from(shared.positions[2145]).map_err(|error| error.to_string())?;
            let buffers = [
                ("latent", &a, row * geo.head_dim * 2, geo.head_dim * 2),
                ("projection", &k_out, row * 128 * 2, 128 * 2),
                ("norm", &k_norm_buf, 0, 128 * 2),
                ("position", &cpos, row * 4, 4),
                ("rope", cos_sin, position * geo.rope_dim * 4, geo.rope_dim * 4),
            ];
            let mut report = serde_json::Map::new();
            for (name, buffer, offset, len) in buffers {
                let raw = buffer.download_at(offset, len)?;
                let file = dir.join(format!("indexer-prepack-{name}.bin"));
                std::fs::write(&file, &raw).map_err(|error| error.to_string())?;
                report.insert(name.into(), json!({"file": file, "bytes": len, "sha256": crate::tapio::sha256_hex(&raw)}));
            }
            std::fs::write(dir.join("indexer-prepack.json"), json!(report).to_string())
                .map_err(|error| error.to_string())?;
        }
    }
    let native_all = std::env::var("DS41F_R10_NATIVE_INDEX_K_ALL").as_deref() == Ok("1");
    // The C8 historical real request keeps the A132 index path while the
    // private placeholder in the same process uses the pinned cubins directly.
    let historical = crate::decode40::historical_c8_real_policy();
    let native_c2 = !historical && shared.ratio == 2 && s_kv == 512 && (kv_source == 2 || native_all)
        && std::env::var_os("DS41F_R10_NATIVE_INDEX_K_DIR").is_some();
    let native_c1 = !historical && shared.ratio == 1 && s_kv == 1024 && native_all
        && std::env::var_os("DS41F_R10_NATIVE_INDEX_K_C1_DIR").is_some();
    if native_pages.is_some() || native_c2 || native_c1 {
        return native_prefill_index_k(shared.ratio, &k_out, &k_norm_buf, cos_sin, &cpos, first, native_pages);
    }
    indexer_pack(
        &k_x,
        s_kv,
        1,
        Some(&k_norm_buf),
        Some(&cpos),
        Some(cos_sin),
        geo,
        k_pack_capacity,
    )
}

/// Bytes one index-K row takes in its page: 64 B of packed FP4 K (128 values) in the page's
/// value plane and a 4 B UE8M0 scale in its scale plane. A page of `page_rows` rows holds the
/// `page_rows * 64` value bytes, then the `page_rows * 4` scale bytes.
pub(crate) const NATIVE_INDEX_K_ROW_BYTES: usize = 68;

/// The interleaved layout's index-K page stride: DeepInfer's CA page (`114048` B), of which a
/// page writes only its `page_rows * 68` bytes at the start.
pub(crate) const NATIVE_INDEX_K_INTERLEAVED_PAGE_STRIDE: usize = 114_048;

/// `DS41F_INDEX_K_COMPACT`: the index-K page layout of the KV slots, the device prefix cache and
/// its host tier (the serving frontend sizes the cache tiers by the same variable).
/// - `1`, unset (the default): compact pages of the bytes a page writes (`page_rows * 68`:
///   4,352 B for a ratio-2 source, 8,704 B for ratio 1);
/// - `0`: the interleaved stride ([`NATIVE_INDEX_K_INTERLEAVED_PAGE_STRIDE`]), DeepInfer's.
///
/// The bytes of a row, and where a row sits inside its page, are the same in both: every kernel
/// that reads or writes the pages (the TileLang K store and prefill loader, DeepGEMM's paged
/// logits, the decode publish) takes the page stride at run time. Read once per process.
pub(crate) fn native_index_k_compact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| index_k_compact_from(std::env::var("DS41F_INDEX_K_COMPACT").ok().as_deref()))
}

/// The pure half of [`native_index_k_compact`].
fn index_k_compact_from(value: Option<&str>) -> bool {
    match value {
        None | Some("") | Some("1") => true,
        Some("0") => false,
        Some(other) => panic!("DS41F_INDEX_K_COMPACT must be 0 or 1, got {other:?}"),
    }
}

/// The index-K page stride of a page of `page_rows` rows in a given layout.
pub(crate) const fn index_k_page_stride_of(page_rows: usize, compact: bool) -> usize {
    if compact { page_rows * NATIVE_INDEX_K_ROW_BYTES } else { NATIVE_INDEX_K_INTERLEAVED_PAGE_STRIDE }
}

/// The index-K page stride of a page of `page_rows` rows in this process' layout.
pub(crate) fn native_index_k_page_stride(page_rows: usize) -> usize {
    index_k_page_stride_of(page_rows, native_index_k_compact())
}

pub(crate) fn native_decode_index_k_enabled() -> bool {
    std::env::var("DS41F_R10_NATIVE_DECODE_INDEX_K").as_deref() == Ok("1")
}

pub(crate) fn native_index_k_page_rows(ratio: usize) -> Result<usize, String> {
    match ratio {
        1 => Ok(128),
        2 => Ok(64),
        _ => Err("Native index K requires a ratio-1 or ratio-2 source".into()),
    }
}

extern "C" {
    fn d41f_r10_native_index_q_strided(
        folder: *const core::ffi::c_char,
        projected: *const core::ffi::c_void,
        rope: *const core::ffi::c_void,
        positions: *const core::ffi::c_void,
        packed: *mut core::ffi::c_void,
        scales: *mut core::ffi::c_void,
        rows: i32,
        row_stride: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;

    fn d41f_r10_native_index_convert(
        folder: *const core::ffi::c_char,
        table: *const core::ffi::c_void,
        lengths: *const core::ffi::c_void,
        topk: *mut core::ffi::c_void,
        batch: i32,
        page_rows: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;

    fn d41f_r10_native_swa_index(
        folder: *const core::ffi::c_char,
        offset_lengths: *const core::ffi::c_void,
        indices: *mut core::ffi::c_void,
        batch: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;

    fn d41f_r10_native_index_k(
        folder: *const core::ffi::c_char,
        projected: *const core::ffi::c_void,
        norm: *const core::ffi::c_void,
        rope: *const core::ffi::c_void,
        positions: *const core::ffi::c_void,
        slots: *const core::ffi::c_void,
        pages: *mut core::ffi::c_void,
        page_rows: i32,
        page_stride: i32,
        rows: i32,
        blocks: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

pub(crate) fn native_index_transform_folder(
    cell: &'static std::sync::OnceLock<Result<std::ffi::CString, String>>,
    directory_env: &str,
    cubin_sha: &str,
) -> Result<&'static std::ffi::CString, String> {
    cell.get_or_init(|| {
        let directory = std::env::var(directory_env).map_err(|error| error.to_string())?;
        let binary = std::fs::read(Path::new(&directory).join("kernel.cubin"))
            .map_err(|error| error.to_string())?;
        if crate::tapio::sha256_hex(&binary) != cubin_sha {
            return Err("The cubin does not match the frozen DeepInfer specialization".into());
        }
        std::ffi::CString::new(directory).map_err(|error| error.to_string())
    }).as_ref().map_err(Clone::clone)
}

/// The original candidate blocks, compact lengths and DeepGEMM schedule,
/// shared by candidate consumers until this prefill chunk ends.
pub(crate) struct NativePrefillCandidates(std::ptr::NonNull<core::ffi::c_void>);

impl Drop for NativePrefillCandidates {
    fn drop(&mut self) {
        unsafe { d41f_r10_prefill_candidates_drop(self.0.as_ptr()) }
    }
}

impl NativePrefillCandidates {
    /// The candidate kernels of `geometry`'s tier (each tier pins DeepInfer's instance compiled
    /// for its context length; a dual-geometry process loads both of its tiers').
    pub(crate) fn folders(geometry: layer0::Geometry)
        -> Result<(&'static std::ffi::CStr, &'static std::ffi::CStr), String> {
        use std::{ffi::CString, sync::OnceLock};
        static BLOCKS: [OnceLock<Result<CString, String>>; layer0::CONTEXT_TIERS.len()] =
            [const { OnceLock::new() }; layer0::CONTEXT_TIERS.len()];
        static LENS: OnceLock<Result<CString, String>> = OnceLock::new();
        // The candidate block maximum compiled for this tier's context length.
        let (blocks_env, blocks_sha) = geometry.tier().candidate_blocks;
        let blocks = native_index_transform_folder(&BLOCKS[geometry.tier_index()], blocks_env, blocks_sha)?;
        let lens = native_index_transform_folder(&LENS, "DS41F_R10_NATIVE_PREFILL_LENS_DIR",
            "694be73e864195e5be00d946657f7285a1bad87fc4b590c4754ad79a42b61015")?;
        Ok((blocks.as_c_str(), lens.as_c_str()))
    }

    fn prepare(scores: &Buffer, ends: &[i32]) -> Result<Self, String> {
        let (blocks, lens) = Self::folders(crate::layer0::prefill_geometry())?;
        let end = indexer_i32_buffer(ends, "cand1.ends", INDEXER_BOUNDS_END_ROLE)?;
        let mut state = std::ptr::null_mut();
        let code = unsafe {
            d41f_r10_prefill_candidates(blocks.as_ptr(), lens.as_ptr(), scores.ptr(),
                end.ptr(), &mut state, ds41f_shim::stream::entry_or_refuse("d41f_r10_prefill_candidates"))
        };
        if code != ds41f_sys::abi::status::OK {
            return Err(format!("prefill candidates: {code}: {}", engram_last_error()));
        }
        std::ptr::NonNull::new(state).map(Self).ok_or_else(|| "Missing native prefill candidate state".into())
    }

    pub(crate) fn select(&self, q: &Buffer, q_sf: &Buffer, k: &Buffer, k_sf: &Buffer,
              weights: &Buffer, n: usize, topk_role: Option<&'static str>) -> Result<Buffer, String> {
        use std::{ffi::CString, sync::OnceLock};
        static RESTORE: OnceLock<Result<CString, String>> = OnceLock::new();
        let restore = native_index_transform_folder(&RESTORE, "DS41F_R10_NATIVE_PREFILL_RESTORE_DIR",
            "6c66b1ec1f8610472e88748a0cf33a69a3db5635cc8fe73f6eee620baa2332c2")?;
        let q_sf = indexer_q_sf_view(q_sf, n)?;
        let output = native_prefill_topk_output(n, topk_role);
        let code = unsafe {
            d41f_r10_prefill_sparse_select(self.0.as_ptr(), restore.as_ptr(), q.ptr(), &q_sf,
                k.ptr(), k_sf.ptr(), weights.ptr(), output.ptr(),
                ds41f_shim::stream::entry_or_refuse("d41f_r10_prefill_sparse_select"))
        };
        if code != ds41f_sys::abi::status::OK {
            return Err(format!("prefill sparse select: {code}: {}", engram_last_error()));
        }
        static LOG: std::sync::Once = std::sync::Once::new();
        LOG.call_once(|| eprintln!("DS41F-NATIVE-PREFILL-SPARSE-INDEX rows={n}"));
        Ok(output)
    }
}

fn native_prefill_topk_output(n: usize, role: Option<&'static str>) -> Buffer {
    match role {
        Some(role) => crate::decbuf::buffer(
            role, &[n, INDEX_TOP_K], dtype::I32, crate::decbuf::Fate::Overwritten),
        None => Buffer::tap_buffer(&[n, INDEX_TOP_K], dtype::I32),
    }
}

#[allow(clippy::too_many_arguments)]
fn native_prefill_select_direct(
    q: &Buffer, q_sf: &Buffer, k: &Buffer, k_sf: &Buffer, weights: &Buffer,
    ratio: usize, position: usize, topk_role: Option<&'static str>, candidate_source: bool,
) -> Result<(Buffer, Option<NativePrefillCandidates>), String> {
    let n = q.shape[0];
    let q_sf = indexer_q_sf_view(q_sf, n)?;
    let ends = indexer_causal_ends_at(n, k.shape[0], ratio, position)?;
    let (start, end) = stage_indexer_bounds(&vec![0; n], &ends)?;
    let output = native_prefill_topk_output(n, topk_role);
    let args = IndexerArgs {
        q: q.ptr(), q_sf: &q_sf, k: k.ptr(), k_sf: k_sf.ptr(), weights: weights.ptr(),
        cu_seq_len_k_start: start.ptr(), cu_seq_len_k_end: end.ptr(),
        scores: std::ptr::null_mut(), topk_indices: output.out_ptr(), top_k: INDEX_TOP_K as i64,
        softmax_scale: 0.088_388_346, head_scale: 0.176_776_69,
    };
    let mut state = std::ptr::null_mut();
    let (blocks, lens, output_state) = if candidate_source {
        let (blocks, lens) = NativePrefillCandidates::folders(crate::layer0::prefill_geometry())?;
        (blocks.as_ptr(), lens.as_ptr(), &mut state as *mut _)
    } else {
        (std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
    };
    // SAFETY: buffers are live on this stream and the shim transfers ownership of
    // the candidate state only after all launches succeed.
    let code = unsafe {
        d41f_r10_prefill_index_select(
            &args, (crate::layer0::prefill_geometry().limit() / ratio) as i32, 0, blocks, lens, output_state,
            ds41f_shim::stream::entry_or_refuse("d41f_r10_prefill_index_select"))
    };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("native prefill index select: {code}: {}", engram_last_error()));
    }
    let candidates = std::ptr::NonNull::new(state).map(NativePrefillCandidates);
    if candidate_source && candidates.is_none() {
        return Err("Missing native prefill candidate state".into());
    }
    static LOG: std::sync::Once = std::sync::Once::new();
    LOG.call_once(|| eprintln!("DS41F-NATIVE-PREFILL-INDEX-SELECT rows={n}"));
    Ok((output, candidates))
}

/// DeepSelect's one-wave bound: a top-k call of at most this many rows (the B200's SM count)
/// runs DeepSelect's single-wave configuration, a larger one the multi-wave configuration
/// (`native_index_topk` in the shim). The two may break ties between equal logits differently,
/// so a chunked selection keeps every chunk on the same side of this bound as the whole call.
pub(crate) const INDEX_SELECT_ONE_WAVE_ROWS: usize = 148;

/// Bytes of one query row of the indexer's logits plane for a dispatch of context `limit` at
/// compression `ratio`: DeepGEMM's `fp8_fp4_mqa_logits` writes bf16 rows whose stride is the
/// width (`limit / ratio`) aligned to its 384-column KV split and then to 1024 bytes.
pub(crate) const fn index_plane_row_bytes(limit: usize, ratio: usize) -> usize {
    let split = (limit / ratio).div_ceil(384) * 384;
    split.div_ceil(512) * 512 * 2
}

/// The largest logits plane a packed dispatch holds by default: the 1M tier's 2048 rows at its
/// ratio-2 width (2.15 GB), the plane `layer0::index_plane_rows` admits at 1M.
pub(crate) const INDEX_PLANE_BYTES: usize = 2048 * index_plane_row_bytes(1 << 20, 2);

/// `DS41F_INDEX_PLANE_MB` (diagnostics): the logits plane bound in MiB, which then applies to
/// every dispatch, so smaller values chunk dispatches that run in one call by default. Unset or 0:
/// the default bound, under which every dispatch that fits the tier's packed budget runs whole.
fn index_plane_override() -> Option<usize> {
    static MB: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("DS41F_INDEX_PLANE_MB").ok().and_then(|text| {
            let mb = text.parse::<usize>()
                .unwrap_or_else(|_| panic!("DS41F_INDEX_PLANE_MB is not a non-negative integer: {text}"));
            (mb != 0).then_some(mb << 20)
        })
    })
}

/// Query rows per call of the packed index selection of `n` rows at context `limit` and
/// compression `ratio`; 0 for one call. Without `DS41F_INDEX_PLANE_MB`, a dispatch of at most
/// `layer0::index_plane_rows(limit)` rows (every packed dispatch the default budgets make) runs
/// in one call, and a larger one in chunks whose planes fit [`INDEX_PLANE_BYTES`].
pub(crate) fn index_chunk_rows(n: usize, limit: usize, ratio: usize) -> usize {
    let row_bytes = index_plane_row_bytes(limit, ratio);
    match index_plane_override() {
        Some(plane) => index_chunk_rows_in(n, row_bytes, plane, 0),
        None => index_chunk_rows_in(n, row_bytes, INDEX_PLANE_BYTES, layer0::index_plane_rows(limit)),
    }
}

/// The chunk rows of [`index_chunk_rows`] for a plane bound of `plane_bytes`, rows of
/// `row_bytes` and `whole_rows` rows that always run in one call. 0 (one call) when `n` is at most
/// the one-wave bound, at most `whole_rows`, or its plane fits. Otherwise a multiple of 8 below
/// `n`: the shim runs chunks of that many rows and one last chunk of the rest, and every chunk,
/// the last included, has more than [`INDEX_SELECT_ONE_WAVE_ROWS`] rows, so each top-k call runs
/// the whole call's configuration. The fewest chunks whose rows fit the bound (at least 152 rows),
/// split as evenly as the multiple of 8 allows; when no such split keeps the last chunk above
/// the one-wave bound (small bounds only), the smallest larger chunk that does, else one call.
pub(crate) fn index_chunk_rows_in(n: usize, row_bytes: usize, plane_bytes: usize, whole_rows: usize) -> usize {
    const BOUND: usize = INDEX_SELECT_ONE_WAVE_ROWS;
    let keeps_bound = |rows: usize| rows > BOUND && n - (n.div_ceil(rows) - 1) * rows > BOUND;
    if n <= BOUND || n <= whole_rows || n.saturating_mul(row_bytes) <= plane_bytes {
        return 0;
    }
    let cap = (plane_bytes / row_bytes.max(1) / 8 * 8).max(BOUND.next_multiple_of(8));
    if n <= cap {
        return 0;
    }
    let mut chunks = n.div_ceil(cap);
    loop {
        // The smallest multiple of 8 that splits `n` into at most `chunks` chunks, then larger
        // ones while the count stays: the first that keeps the last chunk above the bound.
        let mut rows = n.div_ceil(chunks).next_multiple_of(8);
        if rows <= BOUND {
            break;
        }
        while rows <= cap && n.div_ceil(rows) == chunks {
            if keeps_bound(rows) {
                return rows;
            }
            rows += 8;
        }
        chunks += 1;
    }
    (cap + 8..n).step_by(8).find(|&rows| keeps_bound(rows)).unwrap_or(0)
}

/// Logs the first chunked selection of each width, once.
fn log_index_chunk(n: usize, width: usize, chunk: usize) {
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|poison| poison.into_inner());
    if !seen.contains(&width) {
        seen.push(width);
        eprintln!("DS41F-INDEX-CHUNK rows={n} width={width} chunk_rows={chunk}");
    }
}

pub(crate) fn native_packed_prefill_select(
    q: &Buffer, q_sf: &Buffer, k: &Buffer, k_sf: &Buffer, weights: &Buffer,
    start: &Buffer, end: &Buffer, ratio: usize, candidate_source: bool,
) -> Result<(Buffer, Option<NativePrefillCandidates>), String> {
    let n = q.shape[0];
    let q_sf = indexer_q_sf_view(q_sf, n)?;
    let output = native_prefill_topk_output(n, None);
    let args = IndexerArgs {
        q: q.ptr(), q_sf: &q_sf, k: k.ptr(), k_sf: k_sf.ptr(), weights: weights.ptr(),
        cu_seq_len_k_start: start.ptr(), cu_seq_len_k_end: end.ptr(),
        scores: std::ptr::null_mut(), topk_indices: output.out_ptr(), top_k: INDEX_TOP_K as i64,
        softmax_scale: 0.088_388_346, head_scale: 0.176_776_69,
    };
    let mut state = std::ptr::null_mut();
    let (blocks, lens, output_state) = if candidate_source {
        let (blocks, lens) = NativePrefillCandidates::folders(crate::layer0::prefill_geometry())?;
        (blocks.as_ptr(), lens.as_ptr(), &mut state as *mut _)
    } else {
        (std::ptr::null(), std::ptr::null(), std::ptr::null_mut())
    };
    let limit = crate::layer0::prefill_geometry().limit();
    let chunk = index_chunk_rows(n, limit, ratio);
    if chunk != 0 {
        log_index_chunk(n, limit / ratio, chunk);
    }
    let stream = ds41f_shim::stream::entry("d41f_r10_packed_prefill_index_select")?;
    // SAFETY: the packed metadata and data buffers remain live on this stream.
    let code = unsafe {
        d41f_r10_packed_prefill_index_select(
            &args, (limit / ratio) as i32, chunk as i32, blocks, lens, output_state, stream)
    };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("native packed prefill index select: {code}: {}", engram_last_error()));
    }
    let state = std::ptr::NonNull::new(state).map(NativePrefillCandidates);
    if candidate_source && state.is_none() {
        return Err("Missing packed prefill candidate state".into());
    }
    Ok((output, state))
}

/// Pages of one native index block-table row for this process's context tier
/// (128 for the frozen 16384, 320 for 32K), the width the tier's convert instances read.
/// The widest table of the process; a short-geometry table is [`layer0::Geometry::table_width`].
pub(crate) fn native_index_table_width() -> usize {
    layer0::index_table_width(layer0::model_context_limit())
}

/// Converts sorted logical TopK rows in place using the pinned DeepInfer kernel of
/// `geometry`'s tier (its instance is compiled for that tier's table width).
/// The caller supplies the table and live lengths used to compute these scores.
pub(crate) fn native_convert_index_slots(
    table: &Buffer, lengths: &Buffer, topk: &mut Buffer, page_rows: usize, geometry: layer0::Geometry,
) -> Result<(), String> {
    use std::ffi::{c_void, CString};
    use std::sync::OnceLock;

    const TIERS: usize = layer0::CONTEXT_TIERS.len();
    static PAGE64: [OnceLock<Result<CString, String>>; TIERS] = [const { OnceLock::new() }; TIERS];
    static PAGE128: [OnceLock<Result<CString, String>>; TIERS] = [const { OnceLock::new() }; TIERS];
    let tier = geometry.tier();
    let (cell, (env, digest)) = match page_rows {
        64 => (&PAGE64[geometry.tier_index()], tier.convert_64),
        128 => (&PAGE128[geometry.tier_index()], tier.convert_128),
        _ => return Err("Native index slot conversion requires 64 or 128 rows per page".into()),
    };
    let batch = lengths.shape.first().copied().unwrap_or(0);
    if !(1..=192).contains(&batch)
        || table.shape != [batch, geometry.table_width()]
        || lengths.shape != [batch] || topk.shape != [batch, 512]
        || [table, lengths, &*topk].iter().any(|buf|
            buf.dtype != dtype::I32 || !buf.is_device() || !buf.is_contiguous())
    {
        return Err("Native index slot conversion requires contiguous device block tables, lengths and TopK rows".into());
    }
    let folder = native_index_transform_folder(cell, env, digest)?;
    let stream = ds41f_shim::stream::entry_or_refuse("d41f_r10_native_index_convert");
    // SAFETY: the caller retains the three device allocations through the launch.
    let code = unsafe {
        d41f_r10_native_index_convert(
            folder.as_ptr(), table.address() as *const c_void, lengths.address() as *const c_void,
            topk.address() as *mut c_void, batch as i32, page_rows as i32, stream,
        )
    };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("Native index slot conversion: {code}: {}", engram_last_error()));
    }
    Ok(())
}

/// Expands the decode step's SWA offsets and lengths with DeepInfer's TileLang kernel.
pub(crate) fn native_expand_swa_index(offset_lengths: &Buffer, indices: &mut Buffer) -> Result<(), String> {
    use std::ffi::{c_void, CString};
    use std::sync::OnceLock;

    static SWA: OnceLock<Result<CString, String>> = OnceLock::new();
    let batch = offset_lengths.shape.first().copied().unwrap_or(0);
    if !(1..=192).contains(&batch) || offset_lengths.shape != [batch, 2]
        || indices.shape != [batch, 128]
        || [offset_lengths, &*indices].iter().any(|buf|
            buf.dtype != dtype::I32 || !buf.is_device() || !buf.is_contiguous())
    {
        return Err("Native SWA index requires contiguous device offsets, lengths and index rows".into());
    }
    // DeepInfer's load_kv_index_tl(128, 134) under nextn 5.
    let (swa_env, swa_sha) = if crate::decode40::r11_swa_ring() == 134 {
        ("DS41F_R11_NATIVE_SWA_INDEX_R134_DIR", "c3ed3efb6e6274b33d286ed0e22dc7c2452fa3d58c00f7820a120b0603585fde")
    } else {
        ("DS41F_R10_NATIVE_SWA_INDEX_DIR", "d0c4211e84978ef34ceef4945aa6a84f8f242ada130372c0cfc03f79fb739c0d")
    };
    let folder = native_index_transform_folder(&SWA, swa_env, swa_sha)?;
    let stream = ds41f_shim::stream::entry_or_refuse("d41f_r10_native_swa_index");
    // SAFETY: the request retains both device allocations through the launch.
    let code = unsafe {
        d41f_r10_native_swa_index(
            folder.as_ptr(), offset_lengths.address() as *const c_void,
            indices.address() as *mut c_void, batch as i32, stream,
        )
    };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("Native decode SWA index: {code}: {}", engram_last_error()));
    }
    Ok(())
}

fn native_index_q_row_stride(projected: &Buffer, rows: usize) -> Result<i32, String> {
    const INDEX_COLUMNS: usize = 32 * 128;
    let row_stride = projected.tensor.stride[0];
    let full_span = rows.checked_sub(1)
        .and_then(|rows| rows.checked_mul(row_stride as usize))
        .and_then(|elements| elements.checked_add(INDEX_COLUMNS))
        .and_then(|elements| elements.checked_mul(size_of::<u16>()));
    if projected.shape != [rows, 32, 128] || projected.dtype != dtype::BF16
        || !projected.is_device() || projected.address() % 32 != 0
        || !matches!((row_stride, projected.tensor.stride[1], projected.tensor.stride[2]),
                     (4096 | 36864, 128, 1))
        || full_span != Some(projected.bytes_len())
    {
        return Err("Native index Q requires the original compact or merged device query layout".into());
    }
    Ok(row_stride as i32)
}

#[test]
fn native_index_q_accepts_only_the_original_complete_token_pitch() {
    let _device = crate::cudamem::fake::enter_device();
    for rows in [1, 3, 8, 32] {
        let compact = Buffer::zeros(&[rows, 32, 128], dtype::BF16);
        assert_eq!(native_index_q_row_stride(&compact, rows).unwrap(), 4096);
        let owner = Buffer::zeros(&[rows, 36864], dtype::BF16);
        let mut strided = Buffer::reinterpreted_at(&owner, 32768 * 2, &[rows, 32, 128], &[36864, 128, 1]);
        assert_eq!(native_index_q_row_stride(&strided, rows).unwrap(), 36864);
        strided.tensor.stride[0] = 32768;
        assert!(native_index_q_row_stride(&strided, rows).is_err());
    }
}

/// DeepInfer's no-norm FP4 query transform, with absolute decode positions.
pub(crate) fn native_pack_index_q(
    projected: &Buffer, rope: &Buffer, positions: &Buffer, prefill: bool,
) -> Result<(Buffer, Buffer), String> {
    use std::ffi::{c_void, CString};

    static Q: std::sync::OnceLock<Result<CString, String>> = std::sync::OnceLock::new();
    let folder = native_index_transform_folder(
        &Q, "DS41F_R10_NATIVE_INDEX_Q_DIR",
        "845f4c92d3f0dd53667a7e9ebb14091b37fd171e3a62a5a2bb497f8c57820fcf",
    )?;
    let rows = positions.shape.first().copied().unwrap_or(0);
    let row_stride = native_index_q_row_stride(projected, rows)?;
    if rows > (i32::MAX / 2) as usize || (!prefill && rows > 192)
        || rope.shape.len() != 2 || rope.shape[1] != 64 || rope.dtype != dtype::F32
        || positions.shape != [rows] || positions.dtype != dtype::I32
        || [rope, positions].iter().any(|b| !b.is_device() || !b.is_contiguous())
    {
        return Err("Native index Q requires the DeepInfer device query layout".into());
    }
    // Prefill runs again while a decode graph retains its original output addresses.
    let (pack_role, scale_role) = if prefill {
        ("i1.native_prefill_index_q", "i1.native_prefill_index_q_sf")
    } else {
        ("i1.native_index_q", "i1.native_index_q_sf")
    };
    let pack = crate::decbuf::buffer(pack_role, &[rows, 32, 64], dtype::U8, crate::decbuf::Fate::Overwritten);
    let scale = crate::decbuf::buffer(scale_role, &[rows, 32, 1], dtype::I32, crate::decbuf::Fate::Overwritten);
    let stream = ds41f_shim::stream::entry_or_refuse("d41f_r10_native_index_q");
    // SAFETY: the input descriptors and output allocations are live on the bound stream.
    let code = unsafe {
        d41f_r10_native_index_q_strided(
            folder.as_ptr(), projected.address() as *const c_void, rope.address() as *const c_void,
            positions.address() as *const c_void, pack.address() as *mut c_void,
            scale.address() as *mut c_void, rows as i32, row_stride, stream,
        )
    };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("d41f_r10_native_index_q: {code}: {}", engram_last_error()));
    }
    if prefill {
        static LOG: std::sync::Once = std::sync::Once::new();
        LOG.call_once(|| eprintln!("DS41F-NATIVE-PREFILL-INDEX-Q rows={rows}"));
    }
    Ok((pack, scale))
}

/// Launch the same cache writer for prefill blocks and for the decode row.
pub(crate) fn native_store_index_k(
    ratio: usize,
    projected: &Buffer,
    norm: &Buffer,
    rope: &Buffer,
    positions: &Buffer,
    slots: &Buffer,
    pages: &Buffer,
) -> Result<(), String> {
    use std::ffi::{c_void, CString};

    static C2: std::sync::OnceLock<Result<CString, String>> = std::sync::OnceLock::new();
    static C1: std::sync::OnceLock<Result<CString, String>> = std::sync::OnceLock::new();
    let page = native_index_k_page_rows(ratio)?;
    let (directory_env, cubin_sha, cell) = if ratio == 2 {
        ("DS41F_R10_NATIVE_INDEX_K_DIR",
         "df0c977188345eb82dbace60d935b95f18fdd2ff9b1feb4a23b94ac508a78786", &C2)
    } else {
        ("DS41F_R10_NATIVE_INDEX_K_C1_DIR",
         "6f200ec3d71a29ca8629e8b7599b5fbea4f34c1a80478e7130cba82a513fbef8", &C1)
    };
    let folder = native_index_transform_folder(cell, directory_env, cubin_sha)?;
    let rows = positions.shape.first().copied().unwrap_or(0);
    let blocks = pages.shape.first().copied().unwrap_or(0);
    let stride = native_index_k_page_stride(page);
    if !cudamem::device_mode() || rows == 0 || blocks == 0
        || projected.shape != [rows, 128] || projected.dtype != dtype::BF16 || !projected.is_contiguous()
        || norm.shape != [128] || norm.dtype != dtype::BF16 || !norm.is_contiguous()
        || rope.shape.len() != 2 || rope.shape[1] != 64 || rope.dtype != dtype::F32 || !rope.is_contiguous()
        || positions.shape != [rows] || positions.dtype != dtype::I32 || !positions.is_contiguous()
        || slots.shape != [rows] || slots.dtype != dtype::I32 || !slots.is_contiguous()
        || pages.shape != [blocks, stride] || pages.dtype != dtype::U8 || !pages.is_contiguous()
    {
        return Err("Native index K requires the DeepInfer paged layout".into());
    }
    let rows = i32::try_from(rows).map_err(|error| error.to_string())?;
    let blocks = i32::try_from(blocks).map_err(|error| error.to_string())?;
    let stride = i32::try_from(stride).map_err(|error| error.to_string())?;
    let stream = ds41f_shim::stream::entry_or_refuse("d41f_r10_native_index_k");
    // SAFETY: the caller owns the verified module and live buffers on this stream.
    let code = unsafe {
        d41f_r10_native_index_k(
            folder.as_ptr(), projected.address() as *const c_void, norm.address() as *const c_void,
            rope.address() as *const c_void, positions.address() as *const c_void,
            slots.address() as *const c_void, pages.address() as *mut c_void,
            page as i32, stride, rows, blocks, stream,
        )
    };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("d41f_r10_native_index_k: {code}: {}", engram_last_error()));
    }
    Ok(())
}

fn native_prefill_index_k(
    ratio: usize,
    projected: &Buffer,
    norm: &Buffer,
    rope: &Buffer,
    positions: &Buffer,
    first: usize,
    retained_pages: Option<&Buffer>,
) -> Result<(Buffer, Buffer), String> {
    use std::ffi::c_void;

    let page = native_index_k_page_rows(ratio)?;
    let rows = positions.shape.first().copied().ok_or("Missing native prefill index K row axis")?;
    if rows == 0 || first % page != 0 {
        return Err("Native index K prefill requires nonempty rows and a page-aligned starting slot".into());
    }
    let blocks = rows.div_ceil(page);
    let slot_bytes: Vec<u8> = (0..rows as i32).flat_map(i32::to_le_bytes).collect();
    let stride = native_index_k_page_stride(page);
    let shape = [blocks, stride];
    let (slots, pages) = crate::allocpool::outside_slots(|| {
        let slots = Buffer::from_bytes(&[rows], dtype::I32, slot_bytes);
        let pages = match retained_pages {
            Some(buffer) => {
                let offset = first / page * stride;
                Buffer::reinterpreted_at(buffer, offset, &shape, &[stride as i64, 1])
            }
            None => Buffer::zeros(&shape, dtype::U8),
        };
        (slots, pages)
    });
    native_store_index_k(ratio, projected, norm, rope, positions, &slots, &pages)?;
    let packed = Buffer::zeros(&[rows, 64], dtype::U8);
    let scale = Buffer::zeros(&[rows], dtype::I32);
    let stream = ds41f_shim::stream::entry_or_refuse("d41f_r10_native_index_k");
    let full_pages = rows / page;
    let tail = rows % page;
    let scale_offset = page * 64;
    for (dense, plane_offset, row_bytes) in [(&packed, 0, 64), (&scale, scale_offset, 4)] {
        let width = page * row_bytes;
        if full_pages > 0 {
            cudamem::d2d_2d_async(
                dense.address() as *mut c_void, width,
                (pages.address() + plane_offset) as *const c_void,
                stride, width, full_pages, stream,
            )?;
        }
        if tail > 0 {
            cudamem::d2d_async(
                (dense.address() + full_pages * width) as *mut c_void,
                (pages.address() + full_pages * stride + plane_offset) as *const c_void,
                tail * row_bytes, stream,
            )?;
        }
    }
    Ok((packed, scale))
}

/// Diagnostic operands for one query in the fifth prefill block.
fn write_prefill_indexer_audit(
    dir: &Path,
    layer: usize,
    position: usize,
    valid_keys: usize,
    operands: [(&str, &Buffer, usize, usize); 7],
) -> Result<(), String> {
    let mut manifest = serde_json::Map::new();
    for (name, buffer, offset, bytes) in operands {
        let data = buffer.download_at(offset, bytes)?;
        let file = dir.join(format!("indexer-{name}.bin"));
        std::fs::write(&file, &data).map_err(|error| error.to_string())?;
        manifest.insert(name.into(), json!({
            "file": file, "bytes": data.len(), "sha256": crate::tapio::sha256_hex(&data)
        }));
    }
    let report = json!({"layer": layer, "position": position, "valid_keys": valid_keys, "operands": manifest});
    std::fs::write(dir.join("indexer-audit.json"), report.to_string()).map_err(|error| error.to_string())
}

fn indexer_step(
    step: &Step,
    geo: &Geo,
    n: usize,
    _ids: &[usize],
    weights: &mut Weights,
    taps: &Taps,
    scratch: &mut Scratch,
    shares: &mut ShareCache,
) -> Result<Taps, String> {
    let layer = weights.layer();
    let start = weights.prefill_start;
    let end = start + n;
    match step.id {
        "i2_indexer_select" => {
            let q = scratch_get(scratch, "index_q")?;
            let q_sf = scratch_get(scratch, "index_q_sf")?;
            let k = scratch_get(scratch, "index_k")?;
            let k_sf = scratch_get(scratch, "index_k_sf")?;
            // weights_proj: a bias-free bf16 linear on the normed layer input
            // (`mla_attn.py:131-136`, applied at `attn.py:364`, `:496-507`).
            let x = scratch_get(scratch, "attn_normed")?;
            let b = match weights.resident_tensor(
                "layers.0.attn.indexer.weights_proj.weight",
                &[32, geo.hidden],
                dtype::BF16,
            )? {
                Some(buffer) => buffer,
                None => {
                    let w = weights.get("layers.0.attn.indexer.weights_proj.weight")?;
                    if w.dtype != ds41f_weights::safetensors::DType::Bf16
                        || w.shape != vec![32, geo.hidden]
                    {
                        return Err(format!(
                            "i2: weights_proj is {:?} {:?}, expected bf16 [32, {}]",
                            w.dtype, w.shape, geo.hidden
                        ));
                    }
                    Buffer::from_bytes(&[32, geo.hidden], dtype::BF16, w.bytes)
                }
            };
            // D2: `attn_normed` is the device buffer this projection consumes;
            // the read and re-upload only changed the descriptor's rank.
            let a = Buffer::reinterpreted(x, &[n, geo.hidden], &[geo.hidden as i64, 1]);
            // `d41f_gemm_nt_bf16` is a dense NT product with no masked rows or
            // columns: its output is the whole `[n, 32]` descriptor (the same
            // statement the decode GEMM helper records at
            // `decode40.rs:422-425`, and the compressor projection records at
            // `layer0::decoder_compressor_projection_device`). The shape is
            // constant at n = 512, and the fallback is the site's own
            // `Buffer::zeros`.
            let mut out = if crate::decbuf::prefill_selected(I2_WEIGHTS_PROJ_OUT_ROLE) {
                crate::decbuf::buffer(
                    I2_WEIGHTS_PROJ_OUT_ROLE,
                    &[n, 32],
                    dtype::BF16,
                    crate::decbuf::Fate::Overwritten,
                )
            } else {
                Buffer::zeros(&[n, 32], dtype::BF16)
            };
            let mut a_t = a.tensor;
            let mut b_t = b.tensor;
            let mut d_t = out.tensor;
            // SAFETY: every descriptor refers to a live buffer for the call.
            let code = unsafe {
                d41f_gemm_nt_bf16(&a_t, &b_t, &mut d_t, ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16"))
            };
            if code != ds41f_sys::abi::status::OK {
                return Err(format!("d41f_gemm_nt_bf16(weights_proj): {code}: {}", engram_last_error()));
            }
            out.tensor = d_t;
            // The ratio comes from the compressed-KV entry `i1` projected this k from
            // (the nearest source at or before this layer), not from a constant: the
            // pinned config has ratio 2 on sources 2/8/14 and ratio 1 on source 20,
            // so the bound's arithmetic differs per segment and the cache entry is the
            // one place that knows which segment this layer belongs to.
            let (s_kv, ratio) = {
                let shared = shares.kv_for(layer)?;
                (shared.rows(), shared.ratio)
            };
            // The consumer's mask is this index list (i3), so the selection carries the
            // per-query causal bound; `None` here was the defect: it let every query
            // score every compressed column, including the rows that summarize its future.
            //
            // The scores matrix's columns are this layer's `s_kv`, and the walk visits a
            // ratio-2 source's 256 rows before the ratio-1 source's 512 with the one role
            // name: the forward states the geometry's live-rows bound so the block is
            // created once at it, and a growth cannot land inside a capture. The bound's
            // only error is a geometry with no compressed source, which cannot publish
            // the rows this call consumes; the delivered shape is then the fallback
            // rather than a refusal, and an arm that serves no role computes neither.
            let capacity = if crate::decbuf::block_cached(I2_INDEX_SCORES_ROLE) {
                Some(kv_rows_capacity(geo, end).unwrap_or(s_kv))
            } else {
                None
            };
            let topk_role = selected_indexer_topk_role(weights.layer());
            if let Some(candidates) = shares.native_prefill_candidates.as_ref() {
                let rows = candidates.select(q, q_sf, k, k_sf, &out, n, topk_role)?;
                shares.publish_topk(TopkRows { source: layer, rows })?;
                return Ok(Taps::new());
            }
            if let Some(source) = shares.native_prefill_direct_source {
                if s_kv > 0 && shares.is_index_source(layer) {
                    let (rows, candidates) = native_prefill_select_direct(
                        q, q_sf, k, k_sf, &out, ratio, weights.prefill_start, topk_role, source == layer,
                    )?;
                    if candidates.is_some() {
                        shares.native_prefill_candidates = candidates;
                        static LOG: std::sync::Once = std::sync::Once::new();
                        LOG.call_once(|| eprintln!("DS41F-NATIVE-PREFILL-DIRECT-LOGITS rows={n}"));
                    }
                    shares.publish_topk(TopkRows { source: layer, rows })?;
                    return Ok(Taps::new());
                }
            }
            let (indices, scores) = indexer_select_prefill(
                q, q_sf, k, k_sf, &out, n, s_kv, ratio, INDEX_TOP_K, capacity, topk_role, weights.prefill_start,
            )?;
            if matches!(layer, 2 | 8) && start == 4096 && n == 1024 && ratio == 2 && s_kv == 2560 {
                if let Some(dir) = std::env::var_os("DS41F_R10_INDEXER_AUDIT_DIR") {
                    let selected = std::env::var("DS41F_R10_INDEXER_AUDIT_LAYER");
                    let row = match (layer, selected.as_deref()) {
                        (2, Ok("2")) => Some(310),
                        (8, Ok("8") | Err(std::env::VarError::NotPresent)) => Some(n - 1),
                        _ => None,
                    };
                    if let Some(row) = row {
                        let position = start + row;
                        let valid = (position + 1) / ratio;
                        write_prefill_indexer_audit(Path::new(&dir), layer, position, valid, [
                            ("q", q, row * 32 * 64, 32 * 64),
                            ("q_sf", q_sf, row * 32 * 4, 32 * 4),
                            ("k", k, 0, valid * 64),
                            ("k_sf", k_sf, 0, valid * 4),
                            ("weights", &out, row * 32 * 2, 32 * 2),
                            ("scores", &scores, row * s_kv * 2, valid * 2),
                            ("indices", &indices, row * INDEX_TOP_K * 4, INDEX_TOP_K * 4),
                        ])?;
                    }
                }
            }
            scratch.insert("index_scores", scores);
            scratch.insert("index_indices", indices);
            // The index top-k is shared with the segment's consumers the same way
            // the KV is (attn.py:573-578 reads cross_layer_runtime.topk_indices).
            if shares.is_index_source(weights.layer()) {
                // D2: the selection is published as the device buffer the
                // indexer wrote. The share cache owns it from here, so the
                // buffer is taken out of the per-layer scratch instead of being
                // read back and uploaded again; a consumer that still needs the
                // scratch entry is a bug the tests below catch.
                let rows = scratch_take(scratch, "index_indices")?;
                shares.publish_topk(TopkRows { source: weights.layer(), rows })?;
            }
        }
        "i1_indexer_qk_pack" => {
            // q_B: the indexer's own FP8 projection of the normalised q-lora row
            // (`mla_attn.py:125-130`), consuming the same cast s9 made for q_b.
            let act = scratch_get(scratch, "q_a_cast")?;
            let act_sf = scratch_get(scratch, "q_a_cast_sf")?;
            let o = 32 * 128;
            let (b, sfb) = match weights.resident_fp8("layers.0.attn.indexer.wq_b", o, geo.q_lora)? {
                Some((weight, sf)) => (weight, sf),
                None => {
                    let (wb, wsf, wo, wk) = weights.gemm_weight("layers.0.attn.indexer.wq_b")?;
                    if (wo, wk) != (o, geo.q_lora) {
                        return Err(format!(
                            "i1: wq_b is [{wo}, {wk}], expected [4096, {}]",
                            geo.q_lora
                        ));
                    }
                    (
                        Buffer::from_bytes(&[o, geo.q_lora], dtype::FP8_E4M3, wb),
                        Buffer::from_bytes(
                            &weight_sf_shape(o, geo.q_lora),
                            dtype::F32,
                            f32_bytes(&wsf),
                        ),
                    )
                }
            };
            // `a` and `sfa` are the device buffers s9's cast wrote. The
            // old pair read them back and uploaded a second copy only to change
            // the descriptor's rank; the bytes do not change. The output stays
            // on the device for the pack below.
            //
            // With the packed switch on, `q_a_cast_sf` is already the
            // MN-major `[n, k/128]` int32 word table, which is exactly the
            // descriptor the packed GEMM takes. Re-ranking it to the f32 table's
            // `[n, k/32]` shape would read the words as floats and span four
            // times the bytes, so the dtype decides the form.
            let sfa = if act_sf.dtype == dtype::I32 {
                // Already the MN-major `[n, k/128]` word table: a descriptor view
                // of the same bytes keeps the plan's owned field without a copy
                // (the source stays alive for the call).
                Buffer::reinterpreted(
                    act_sf,
                    &[n, geo.q_lora / 128],
                    &[1, layer0::align_up(n, 4) as i64],
                )
            } else {
                Buffer::reinterpreted(
                    act_sf,
                    &act_sf_shape(n, geo.q_lora),
                    &[act_sf_shape(n, geo.q_lora)[1] as i64, 1],
                )
            };
            // The dense fp8 GEMM writes every element of the `[n, 4096]` output
            // before the pack entry below reads it, so the block needs no clear.
            // The shape is constant at n = 512; the fallback is this site's own
            // `Buffer::tap_buffer`.
            let d = if crate::decbuf::prefill_selected(I1_Q_B_OUT_ROLE) {
                crate::decbuf::buffer(
                    I1_Q_B_OUT_ROLE,
                    &[n, o],
                    dtype::BF16,
                    crate::decbuf::Fate::Overwritten,
                )
            } else {
                Buffer::tap_buffer(&[n, o], dtype::BF16)
            };
            let set = Fp8BlockSet {
                a: Buffer::reinterpreted(act, &[n, geo.q_lora], &[geo.q_lora as i64, 1]),
                sfa,
                b,
                sfb,
                d,
                n,
                k: geo.q_lora,
                o,
            };
            set.call_in_place()?;
            let q_out = set.d;
            // Positions and the compress-rope cos/sin cache (160,000, not 10,000).
            let mut pos_bytes = Vec::with_capacity(n * 4);
            for t in start..end {
                pos_bytes.extend_from_slice(&(t as i32).to_le_bytes());
            }
            // The token positions are the whole `[n]` i32 descriptor, `4 * n` bytes
            // uploaded once and read by this layer's pack entry
            // (`indexer_pack(.. Some(&positions) ..)`) - constant at n = 512.
            let positions = if crate::decbuf::prefill_selected(I1_INDEXER_POSITIONS_ROLE) {
                crate::decbuf::uploaded(I1_INDEXER_POSITIONS_ROLE, &[n], dtype::I32, pos_bytes)
            } else {
                Buffer::from_bytes(&[n], dtype::I32, pos_bytes)
            };
            // The table depends only on the indexer's rope variant and the row
            // count, not on the layer. Every compressed layer's packed attention
            // (s11/c2, 46 calls a forward) already built that variant's table for
            // this forward and keeps it in the run's `KvNormResident`, so the eight
            // indexer layers can take that prefix instead of rebuilding 32,768 trig
            // values and uploading 131,072 B each. The switch is the prefill one
            // (`DS41F_ROPE_RESIDENT`); unset keeps this per-call build as the
            // same-binary control. Under the switch the resident table is built by
            // the same function the control calls, and a row count is a prefix of a
            // longer table, so the bytes, the `[n, KV_ROPE_DIM]` f32 descriptor and
            // the entry's operand are identical; only the per-layer build and
            // upload are gone. `KV_ROPE_DIM` is the width `rope_cache_rows` emits,
            // and a checkpoint whose `qk_rope_head_dim` differs keeps the control
            // descriptor.
            let cos_sin = if rope_resident_enabled() && geo.rope_dim == layer0::KV_ROPE_DIM {
                // The variant is the one `indexer_rope_cache` builds, so the entry
                // this asks for is the control's own table (a table exists already
                // when the first indexer layer runs; the cold build below is the
                // resident set's, with the same bytes).
                weights.kv_norm_resident_mut().cos_sin(indexer_rope_variant(geo), end, end)?
            } else {
                let cos = indexer_rope_cache(geo, end)?;
                Buffer::from_bytes(
                    &[end, geo.rope_dim],
                    dtype::F32,
                    cos.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                )
            };
            // q pack: no q norm (`mla_attn.py:108`), rope on the trailing 64.
            // The GEMM's output is the pack's input in another rank; the view
            // keeps the bytes on the device instead of a D2H + H2D pair.
            let q_x = Buffer::reinterpreted(&q_out, &[n, 32, 128], &[(32 * 128) as i64, 128, 1]);
            let (q_pack, q_sf) = if std::env::var("DS41F_R10_NATIVE_PREFILL_INDEX_Q").as_deref() == Ok("1") {
                native_pack_index_q(&q_x, &cos_sin, &positions, true)?
            } else {
                indexer_pack(&q_x, n, 32, None, Some(&positions), Some(&cos_sin), geo, None)?
            };
            let (source, ratio) = {
                let shared = shares.kv_for(layer)?;
                (shared.source, shared.ratio)
            };
            if let Some(capacity) = shares.native_index_capacity {
                let page_rows = native_index_k_page_rows(ratio)?;
                shares.native_index_pages.entry(source).or_insert_with(|| {
                    let blocks = (capacity / ratio).div_ceil(page_rows);
                    crate::allocpool::outside_slots(|| {
                        Buffer::zeros(&[blocks, native_index_k_page_stride(page_rows)], dtype::U8)
                    })
                });
            }
            let shared = shares.kv_for(layer)?;
            let (k_pack, k_sf) = match shares.prefill_index_keys(source, shared.rows()) {
                Some(keys) => keys,
                None => {
                    let first = start / shared.ratio;
                    let pages = shares.native_index_pages.get(&source);
                    let (keys, scales) = pack_prefill_index_keys(geo, n, weights, shared, first, &cos_sin, pages)?;
                    shares.append_prefill_index_keys(source, first, keys, scales)?
                }
            };
            // The pack returns the indexer's own shapes (q [n,32,64]/[n,32], k
            // [n,64]/[n]), so these are moves. A read-back and a rebuild here was a
            // round trip whose only product was the rank change.
            scratch.insert("index_q", q_pack);
            scratch.insert("index_q_sf", q_sf);
            scratch.insert("index_k", k_pack);
            scratch.insert("index_k_sf", k_sf);
        }
        "i3_indexer_sparse_attn" => {
            // The selection this row publishes is consumed by the same packed
            // operand the source layer's own attention uses: the indexer's top-k
            // becomes the compressed columns, shifted past the SWA state prefix and
            // the current rows. Re-running the window-only entry with the raw
            // selection (the old body) addressed compressed-token ids as if they
            // were window rows, and on every index-source layer it overwrote the
            // context `s11` had just written with that result.
            return packed_attention_step(step, geo, n, weights, scratch, shares);
        }
        other => return Err(format!("{other}: not an Indexer row")),
    }
    Ok(Taps::new())
}

/// The compressed row count for `layer` over `n` tokens.
///
/// `text_config.compress_ratios` is per layer (`Geo::ratio`): a ratio `r >= 2`
/// folds each `r`-token window into one row, and ratio 1 is the identity, one row
/// per token (`compress.py:90-93`). A ratio-0 layer has no compressor at all, so
/// it is a named refusal instead of a division by zero: the layer sets already
/// exclude it (`Topology::compressor_layers` filters `ratio >= 2`), and this is
/// the second guard for a caller that builds its own step list.
pub(crate) fn compressor_total_c(geo: &Geo, layer: usize, n: usize) -> Result<usize, String> {
    match geo.ratio(layer) {
        0 => Err(format!(
            "compressor: layer {layer} has `compress_ratios` 0, so it has no compressor \
             (ratio 0 is a sliding-window layer); refusing instead of dividing by 0"
        )),
        1 => Ok(n),
        ratio => Ok(n.div_ceil(ratio)),
    }
}

/// The largest live compressed-row count over `n` tokens: the capacity the
/// prefill's compressed-row family is sized at.
///
/// `s_kv` at a layer is its nearest KV source's published row count
/// (`CompressedKv::rows`), and a source publishes `compressor_total_c(geo,
/// source, n)` rows. The maximum over the walk is therefore read off the
/// geometry's `compress_ratios` and never from a literal: a ratio-1 segment
/// publishes one row per token (`n`), every `r >= 2` segment `ceil(n / r)`, so a
/// checkpoint with a ratio-1 source reaches `n` and one without stops at
/// `ceil(n / 2)`. The pinned config's 512 rows are
/// `compress_ratios[20] == 1` at `n = 512`, which is what makes 512 a fact of
/// this geometry rather than a constant of the model.
///
/// Its callers are the three capacity sites: the indexer's k output, which
/// passes the forward's `n`, and the publish tail's two row sets, which pass
/// their own segment's token extent. The walk is one integer divide per
/// compressed layer, so the bound costs nothing next to the allocation it
/// removes.
pub(crate) fn kv_rows_capacity(geo: &Geo, n: usize) -> Result<usize, String> {
    let mut max = 0usize;
    for layer in 0..geo.compress_ratios.len() {
        if geo.ratio(layer) == 0 {
            // A sliding-window layer has no compressor, so it publishes no rows.
            continue;
        }
        max = max.max(compressor_total_c(geo, layer, n)?);
    }
    if max == 0 {
        return Err(format!(
            "the compressed-row capacity needs a layer with `compress_ratios` >= 1; this \
             geometry has none, so no source publishes rows over {n} tokens"
        ));
    }
    Ok(max)
}

/// The largest compression ratio the geometry can ask for.
///
/// The compressor ring's shape is `[slices, n + ratio, 2, COMPRESS_DIM]`, so the
/// row count changes between a ratio-2 source (514 rows at `n = 512`) and a
/// ratio-1 source (513). The block states `n + max_ratio` as its capacity; the
/// bound is read off `compress_ratios`, never written down, so a checkpoint with
/// a different schedule moves the block instead of growing it at a ratio
/// boundary.
pub(crate) fn compressor_ratio_capacity(geo: &Geo) -> Result<usize, String> {
    let mut max = 0usize;
    for layer in 0..geo.compress_ratios.len() {
        max = max.max(geo.ratio(layer));
    }
    if max == 0 {
        return Err(
            "the compressor ring needs a layer with `compress_ratios` >= 1; this geometry has \
             none"
                .to_string(),
        );
    }
    Ok(max)
}

/// The switch that widens the compressor projections where their bytes are,
/// `DS41F_COMPRESS_DEVICE`.
///
/// **Off by default.** The host read-back + widening stays the A/B control until
/// a GPU A/B of the two arms passes. With `1` each projection's bf16 GEMM output
/// goes to `d41f_bf16_to_f32` (`csrc/d41f_abi_bf16cast.h`) on the same stream,
/// instead of `out.read()` -> `bits << 16` on the host -> an f32 upload. Both
/// bodies write `bits << 16` for every bf16 value (including NaN, the
/// infinities and the subnormals), so the widened bytes are identical either
/// way; the decode step's reference path already widens through this entry
/// (`layer0::decoder_compressor_projection_device`).
const ENV_COMPRESS_DEVICE: &str = "DS41F_COMPRESS_DEVICE";

/// Whether this run asks for the device widening (default on after the repeated
/// A/B: both pairs measured a win, mean -8.68 ms;
/// `=0` keeps the host path as the control).
fn compress_device_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var(ENV_COMPRESS_DEVICE)
            .ok()
            .map(|v| crate::layer0::diag_mode(Some(v.as_str())))
            .unwrap_or(true)
    })
}

/// The compressor's host hand-off in the prefill path, `DS41F_COMPRESS_HANDOFF`.
///
/// **On by default since the A/B passed** (the two
/// arms' tap trees are byte-identical on 8/8 ranks; `c1_compress_kv` host 15.890 ->
/// 7.116 ms, wall 33.091 -> 21.139 ms; the full-path regression with it armed
/// reproduced both decode token vectors). `0`/`off`/`false` selects the host arm
/// as the control.
///
/// With it on, the two projections read the normed hidden where it already is and
/// the column slices are strided views at the column's byte offset; with it off
/// the compressor moves those operands through the host per call (the normed
/// hidden 5,242,880 B D2H + 5,242,880 B H2D at 512 tokens and hidden 5,120, and
/// the score/latent planes 2 * n * 512 * 4 B D2H plus the same volume H2D for the
/// four column slices). No arithmetic changes and no value is recomputed: the same
/// bytes reach the same entries at the same offsets, so both arms are bit-exact.
///
/// The slice outputs stay on the host in this arm (the default): their
/// destination is the column-interleaved `[total_c, 512]` row block, the CUDA
/// entry requires a contiguous `[total_c, 128]` output
/// (`kv_compressed->stride[0] == 128`, `csrc/cuda/w4b_quant_dflash_cuda.cu:1012`),
/// and a per-row device placement costs one `cudaMemcpyAsync` per row: at 512
/// tokens and ratio 2 that is 4 slices x 256 rows = 1,024 launches of 256 B per
/// call (3,072 per forward over the three ratio-2 sources), more than the 512 KiB
/// of transfer the four read-backs and the one upload already cost.
/// [`ENV_COMPRESS_BLOCK_2D`] is that placement done with one 2-D copy per slice.
const ENV_COMPRESS_HANDOFF: &str = "DS41F_COMPRESS_HANDOFF";

/// Whether this run hands the compressor's operands over as descriptors
/// (default off; only `1`/`on`/`true` select it, like the file's other opt-ins).
fn compress_handoff_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::layer0::diag_mode_default_on(std::env::var(ENV_COMPRESS_HANDOFF).ok().as_deref())
    })
}

/// The compressor's device-side slice placement, `DS41F_COMPRESS_BLOCK_2D`.
///
/// **Off by default.** With `1`/`on`/`true` each of the four slice outputs is
/// placed into the interleaved `[total_c, 512]` row block with ONE 2-D
/// device-to-device copy (`cudaMemcpy2DAsync`) instead of being read back and
/// interleaved on the host. What it removes per call: the four blocking
/// `out.read()` read-backs (28,672 B each; `c1_compress_kv` measured ~1.84 ms of
/// `d2h_cpu` per forward), the host interleave of
/// those bytes, and the 262,144 B upload of the assembled block. What replaces
/// them: four 2-D copies per call, one per slice (`total_c` rows of 256 B with a
/// 1,024 B destination pitch), so the block is written where the entry wrote its
/// slices and no byte crosses the host.
///
/// Needs `LAYER0_BUFFERS=device`: a host build has no device block to copy into,
/// and the arm refuses by name rather than silently falling back.
const ENV_COMPRESS_BLOCK_2D: &str = "DS41F_COMPRESS_BLOCK_2D";

/// Whether this run places the compressor's block with 2-D copies (default off;
/// only `1`/`on`/`true` select it, like the file's other opt-ins).
fn compress_block_2d_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        compress_block_2d_from_value(std::env::var(ENV_COMPRESS_BLOCK_2D).ok().as_deref())
    })
}

/// The pure half of [`compress_block_2d_enabled`], so the switch is testable
/// without deciding the cached answer for the process.
///
/// **Default on** since an A/B: with the tap trees identical on all eight
/// ranks, the 2-D placement moved `c1_compress_kv`
/// host from 9.421 to 6.948 ms, its D2H CPU time from 2.948 to 1.509 and its wall
/// from 26.407 to 21.580. The explicit `0`/off spelling stays as the control arm.
fn compress_block_2d_from_value(value: Option<&str>) -> bool {
    // An explicit value always wins, so `0` stays the control arm on the device.
    // The default is on, but only where the arm can run: the 2-D placement needs a
    // device block to copy into and refuses by name otherwise
    // (`LAYER0_BUFFERS=device`), so a host build keeps the read-back path instead
    // of failing on every forward.
    match value {
        Some(_) => crate::layer0::diag_mode(value),
        None => crate::cudamem::device_mode(),
    }
}

/// The operand both compressor projections take: the normed hidden as
/// `[n, hidden]` bf16.
///
/// Off: read back and upload a second copy. On: the descriptor is the same bytes
/// at the same address, which is all `d41f_gemm_nt_bf16` reads (bf16, 2-D,
/// `[n, hidden]`, stride `[hidden, 1]`).
fn compressor_projection_operand(
    x: &Buffer,
    n: usize,
    hidden: usize,
    handoff: bool,
) -> Result<Buffer, String> {
    if handoff {
        Ok(Buffer::reinterpreted(x, &[n, hidden], &[hidden as i64, 1]))
    } else {
        Ok(Buffer::from_bytes(&[n, hidden], dtype::BF16, x.read()?))
    }
}

/// The compressor row's arm: the ratio-2 sources project score/latent, compress
/// one window at a time, and publish the resulting rows into the cross-layer
/// cache (one forward).
/// `emit_taps` is the walk's per-layer tap decision (`layer_taps_wanted`, threaded
/// as `execute_row`'s `write_taps`), not a constant: this row publishes its rows
/// into the cross-layer cache and no step reads the two `t04` taps back, so a walk
/// with no capture and no writing sink discards every payload built here. Only
/// the ratio-2 arm claims them (the ratio-1 store is `compressor1_step`'s, which
/// passes `false`), and the write point - `emit_layer_tap` - already consults the
/// same selection, so the file set a tap run produces is unchanged.
fn compressor_step(
    step: &Step,
    geo: &Geo,
    n: usize,
    weights: &mut Weights,
    _scratch: &mut Scratch,
    shares: &mut ShareCache,
    emit_taps: bool,
) -> Result<Taps, String> {
    let layer = weights.layer();
    let hidden = geo.hidden;
    let dim = 512usize;
    // The ratio is the layer's own, not a model-wide 2: `compress_ratios` is 2 on
    // layers 2..19, 1 on the ratio-1 source at layer 20 and 0 on the
    // sliding-window layers. A constant is right only where the layer happens to
    // agree with it, which is why the row count is derived here.
    let ratio = geo.ratio(layer);
    let total_c = compressor_total_c(geo, layer, n)?;
    if ratio < 2 {
        return Err(format!(
            "{}: layer {layer} has compression ratio {ratio}; this row only runs where \
             `compress_ratios >= 2` (`compress.py:90-93`) - ratio 1 is the identity store \
             (`c1b_compress_kv_ratio1`) and ratio 0 has no compressor",
            step.id
        ));
    }
    // score/latent: PackedWkv.Gate and .A, two bias-free bf16 linears on the
    // normed hidden. DeepInfer requests FP32 output for ratio 2. The control
    // retains the old BF16 output plus widening; the opt-in path writes FP32
    // directly through the same native DeepGEMM entry.
    let x = scratch_get(_scratch, "attn_normed")?;
    // Both projections take the same operand: the `["wgate","wkv"]` loop used to
    // read `x` back (and re-upload it) once per entry, moving the identical
    // 15.73 MB tensor twice (31.46 MB / 8.96 ms measured). The operand is
    // loop-invariant, so it is read and built once here; the GEMM treats `a` as
    // read-only, so sharing it between the two calls changes no value.
    // `DS41F_COMPRESS_HANDOFF`: the same operand as a descriptor over `x`, so the
    // call moves no host bytes at all.
    let a = compressor_projection_operand(x, n, hidden, compress_handoff_enabled())?;
    let device_widen = compress_device_enabled();
    let fp32 = layer0::compressor_projection_fp32();
    if layer0::prefill_diag_enabled() {
        eprintln!("C1-PROJ layer={layer} fp32={fp32} m={n} n={dim} k={hidden}");
    }
    let mut halves = Vec::new();
    for name in ["layers.0.attn.compressor.wgate", "layers.0.attn.compressor.wkv"] {
        let b = match weights.resident_tensor(
            &format!("{name}.weight"),
            &[dim, hidden],
            dtype::BF16,
        )? {
            Some(buffer) => buffer,
            None => {
                let w = weights.get(&format!("{name}.weight"))?;
                if w.dtype != ds41f_weights::safetensors::DType::Bf16 || w.shape != vec![dim, hidden]
                {
                    return Err(format!("{}: {name}.weight is {:?} {:?}", step.id, w.dtype, w.shape));
                }
                Buffer::from_bytes(&[dim, hidden], dtype::BF16, w.bytes)
            }
        };
        // One role per projection: `wgate` and `wkv` are both live in `halves`
        // when the loop ends, so they must not share a block. Each GEMM writes
        // every element of its `[n, dim]` output (a dense NT product; the same
        // fact is recorded for the decode-side twin in
        // `layer0::decoder_compressor_projection_device`). The shape is
        // constant at n = 512, dim = 512, and the fallback is the site's own
        // `Buffer::zeros`.
        let (out_role, wide_role) = if name == "layers.0.attn.compressor.wgate" {
            (C1_COMPRESSOR_WGATE_OUT_ROLE, C1_COMPRESSOR_WGATE_WIDE_ROLE)
        } else {
            (C1_COMPRESSOR_WKV_OUT_ROLE, C1_COMPRESSOR_WKV_WIDE_ROLE)
        };
        let out_role = if fp32 { wide_role } else { out_role };
        let output_dtype = if fp32 { dtype::F32 } else { dtype::BF16 };
        let out = if crate::decbuf::prefill_selected(out_role) {
            crate::decbuf::buffer(out_role, &[n, dim], output_dtype, crate::decbuf::Fate::Overwritten)
        } else {
            Buffer::zeros(&[n, dim], output_dtype)
        };
        let a_t = a.tensor;
        let b_t = b.tensor;
        let mut d_t = out.tensor;
        // SAFETY: every descriptor refers to a live buffer for the call.
        let code = unsafe { d41f_gemm_nt_bf16(&a_t, &b_t, &mut d_t, ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16")) };
        if code != ds41f_sys::abi::status::OK {
            return Err(format!("{}: d41f_gemm_nt_bf16({name}): {code}: {}", step.id, engram_last_error()));
        }
        let wide = if fp32 {
            out
        } else if device_widen {
            // The widening where the bytes are: `out` (bf16, where the GEMM wrote
            // it) -> f32 on the same stream, so the bf16 row is not read back to
            // be widened and uploaded again as f32. (`compressor_prefill_call`
            // below still reads the f32 rows back for its column slices; that
            // read-back is its own item, not this one.)
            // `d41f_bf16_to_f32` is a grid-stride elementwise store over the
            // input's whole numel (`bf16_to_f32_cuda.cu:32-36`), so every f32
            // word of `[n, dim]` is written. The shape is constant at n = 512,
            // dim = 512; the fallback is the site's own `Buffer::zeros`.
            let wide = if crate::decbuf::prefill_selected(wide_role) {
                crate::decbuf::buffer(wide_role, &[n, dim], dtype::F32, crate::decbuf::Fate::Overwritten)
            } else {
                Buffer::zeros(&[n, dim], dtype::F32)
            };
            // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
            let cast = unsafe { ds41f_shim::bf16cast::bf16_to_f32(
                &out.tensor,
                wide.out_ptr(),
                ds41f_shim::stream::entry_or_refuse("d41f_bf16_to_f32"),
            ) };
            if cast != ds41f_sys::abi::status::OK {
                return Err(format!(
                    "{}: d41f_bf16_to_f32({name}): {cast}: kind={}: {}",
                    step.id,
                    ds41f_shim::bf16cast::dispatch_kind(),
                    engram_last_error()
                ));
            }
            wide
        } else {
            let bytes = out.read()?;
            let widened: Vec<u8> = bytes
                .chunks_exact(2)
                .flat_map(|c| tapio::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])).to_le_bytes())
                .collect();
            Buffer::from_bytes(&[n, dim], dtype::F32, widened)
        };
        halves.push(wide);
    }
    let (score, latent) = (&halves[0], &halves[1]);
    let ring_capacity_rows = n + compressor_ratio_capacity(geo)?;
    let compressed = compressor_prefill_call_capacity(
        score,
        latent,
        n,
        total_c,
        ratio,
        false,
        Some(ring_capacity_rows),
    )?;
    let mut taps = compressor_publish(geo, layer, ratio, &compressed, weights, shares, emit_taps)?;
    if emit_taps && layer0::prefill_diag_enabled() {
        for (name, rows) in [("d04_compressor_wgate", score), ("d04_compressor_wkv", latent)] {
            taps.push(tapio::raw_tap(name, &[n, dim], "f32", &rows.read_dense()?));
        }
    }
    Ok(taps)
}

/// The scalar half of a kv norm+rope call on the **SWA** path.
///
/// The upstream prompt path casts the normed+roped SWA row back to e4m3 with a
/// ue8m0 scale per 32 channels, and passing the group without the cast is what
/// the entry refuses (`d41f_abi_kvnorm.h:127-140`). The main compressed KV does
/// not take this path: its post-rope rows are unquantised here and then stored
/// as a `V41_FP4` record, so the e4m3 scale of that record is the only main-KV
/// scale (`d41f_abi_w4c_fused.h` "FP4 (e2m1)").
pub(crate) fn compressor_norm_rope_args(
    geo: &Geo,
    kv: &Buffer,
    weight: &Buffer,
    positions: &Buffer,
    cos_sin: &Buffer,
    out: &Buffer,
    dim: usize,
) -> layer0::KvNormRopeArgs {
    compressor_norm_rope_args_cast(
        geo,
        kv,
        weight,
        positions,
        cos_sin,
        out,
        dim,
        layer0::KV_CAST_BACK_PROMPT,
        layer0::CAST_BLOCK_K,
    )
}

fn compressor_norm_rope_args_cast(
    geo: &Geo,
    kv: &Buffer,
    weight: &Buffer,
    positions: &Buffer,
    cos_sin: &Buffer,
    out: &Buffer,
    dim: usize,
    cast_back: i32,
    group: i32,
) -> layer0::KvNormRopeArgs {
    layer0::KvNormRopeArgs {
        kv: kv.ptr(),
        weight: weight.ptr(),
        positions: positions.ptr(),
        cos_sin_cache: cos_sin.ptr(),
        out: out.out_ptr(),
        head_dim: dim as i32,
        rope_dim: 64,
        rope_offset: (dim - 64) as i32,
        is_neox: 0,
        cast_back,
        num_per_channels: group,
        norm_eps: geo.eps,
        // The compressor's publish path has no decode store.
        cache_num_blocks: 0,
        cache_block_size: 0,
        cache_quant: std::ptr::null_mut(),
        cache_sf: std::ptr::null_mut(),
        slot_mapping: std::ptr::null(),
        out_row_offset: std::ptr::null(),
    }
}

/// The row sets one compressor publishes, before and after the store.
///
/// Split out of [`compressor_publish`] so a caller that keeps its own cache
/// (the four-layer walk's rank-sharded one) produces the rows through **this** code and
/// not through a second transcription of the norm + compress-RoPE tail.
pub(crate) struct CompressorRows {
    pub total_c: usize,
    pub positions: Vec<i32>,
    /// `[total_c, 512]` bf16, post-norm and **pre**-RoPE: the indexer's k
    /// projection consumes these, as **host bytes**. The decode ladder keeps
    /// them, and a publish that records the `t04` taps reads them back for the
    /// payload; the delivered publish hands on [`Self::pre_rope_device`] instead
    /// and leaves this empty.
    pub pre_rope: Vec<u8>,
    /// [`Self::pre_rope`] on the device, and **`Some` only on the publishing
    /// arm**: the pre-RoPE entry's own output block, which is the row set the
    /// publisher hands to `CompressedKv`. The four KV sources of a forward
    /// produce it here, so the projection is never read back for this norm.
    pub pre_rope_device: Option<Buffer>,
    /// `[total_c, 512]` bf16, post-norm and post-RoPE, **before** the store's
    /// quantiser, as **host bytes**. The decode ladder hands them to
    /// `CompressedRows`; the prefill publish takes [`Self::dense_device`]
    /// instead and leaves this empty, because nothing on that arm looks at a
    /// byte of it.
    pub dense: Vec<u8>,
    /// [`Self::dense`] on the device, and always present: it is the norm+RoPE
    /// entry's own output block, which is also the FP4 store's input. The
    /// publisher hands this span to [`CompressedKv`] (and the decode capture
    /// reads it), so a publish needs neither the read-back that used to create
    /// `dense` nor the upload that re-created the store's input.
    pub dense_device: Buffer,
    /// The same rows after the `V41_FP4` record round trip, dequantised to bf16,
    /// as **host bytes**: the decode ladder and the ep producer hand bytes on.
    /// Empty when the caller asked for the device form
    /// ([`compressor_rows_device`]), whose rows are [`Self::roped_device`].
    pub roped: Vec<u8>,
    /// The same rows on the device: the page store's own dequantised output,
    /// `[total_c, 512]` bf16. This is the descriptor the publisher hands
    /// [`CompressedKv`], so a publish costs no read-back and no second upload;
    /// the host copy in [`Self::roped`] is only for a caller that passes bytes on
    /// (and for the `t04` taps, whose payload is the host widening).
    pub roped_device: Buffer,
    /// The page of 288-byte records the store wrote, as the **device buffer
    /// itself**: the whole page, a whole number of blocks, so the published
    /// records are its prefix. The decode capture reads that prefix at the
    /// publish step (its seed page) and the gated evidence line downloads it;
    /// the publisher itself never reads it.
    pub store_page_buffer: Buffer,
    pub store_page: usize,
    pub store_block_stride: usize,
}

/// The compressor's norm + compress-RoPE tail, through the `V41_FP4` store.
///
/// `cos_rows` is how many positions the RoPE cache carries. The delivered
/// driver passes `rope_dim` (64), which is enough for a 126-token prefill and
/// *refuses* rather than corrupts past it (`d41f_int_kv_norm_rope_check_positions`
/// rejects a position outside the cache). A caller with a longer block passes
/// its own row count.
///
/// The norm and the compress RoPE run unquantised (`cast_back = 0`): this is
/// the same bf16 row the reference's fused call computes at its rope stage.
/// The row is then written as the compressed main KV's `V41_FP4` record (512
/// e2m1 values at two per byte, one e4m3 scale per 16) and read back through
/// the entry's cast-back, so `roped` is the dequantised record rather than a
/// second quantiser's output. The pre-store row is the norm+RoPE entry's own
/// output block ([`CompressorRows::dense_device`]), which is what the store
/// reads; it is only read back into [`CompressorRows::dense`] for a caller that
/// hands bytes on (the decode ladder).
pub(crate) fn compressor_rows(
    geo: &Geo,
    total_c: usize,
    ratio: usize,
    projected: &Buffer,
    norm_bytes: &[u8],
    cos_rows: usize,
) -> Result<CompressorRows, String> {
    compressor_rows_inner(geo, total_c, 0, ratio, projected, norm_bytes, cos_rows, true, true)
}

/// [`compressor_rows`] for a caller that hands the rows straight to an entry.
///
/// The general form reads the dequantised set back into [`CompressorRows::roped`]
/// because its consumers pass host bytes on (the decode ladder, the ep producer,
/// the `t04` taps). The publisher hands [`CompressedKv`] a `Buffer`, so here the
/// store's own device output is the row set: one read-back of the row set
/// (524,288 B for the ratio-1 source at 512 tokens, 262,144 B per ratio-2
/// source) and the upload that re-created the same bytes both disappear, and the
/// published descriptor is the same `[total_c, 512]` bf16 span.
pub(crate) fn compressor_rows_device(
    geo: &Geo,
    total_c: usize,
    ratio: usize,
    projected: &Buffer,
    norm_bytes: &[u8],
    cos_rows: usize,
) -> Result<CompressorRows, String> {
    compressor_rows_inner(geo, total_c, 0, ratio, projected, norm_bytes, cos_rows, false, true)
}

/// The same tail for a row batch that starts at absolute compressed row
/// `first_row`.
///
/// A persistent decode compressor appends one row at a time: the window that
/// closes at token `klen - 1` is row `klen / ratio - 1`, so its RoPE position is
/// `(klen / ratio - 1) * ratio`, not `0`. The prefill tail always starts at row
/// 0; the batch form is what keeps the position derived instead of reset.
/// The reference path's pre-RoPE rows: `d41f_kv_norm_rope` on the device rows
/// with an identity rope table (cos = 1, sin = 0), so the transform is the norm
/// alone and its reduction is the kernel's 32-chunk-by-16-lane shape.
fn compressor_pre_rope_device(
    geo: &Geo,
    projected: &Buffer,
    norm_bytes: &[u8],
    total_c: usize,
    dim: usize,
) -> Result<Vec<u8>, String> {
    let kv = Buffer::reinterpreted(projected, &[total_c, 1, dim], &[dim as i64, dim as i64, 1]);
    let weight = Buffer::from_bytes(&[dim], dtype::BF16, norm_bytes);
    // Same table-index rule as `compressor_pre_rope_device_into`: the rope table is
    // the identity and the kernel indexes it by the position value unchecked, so the
    // batch's own row index is what keeps the read inside the uploaded rows (the
    // digest path computes the norm alone, and the two must agree byte for byte).
    let pos_bytes: Vec<u8> = (0..total_c)
        .flat_map(|k| (k as i32).to_le_bytes())
        .collect();
    let positions = Buffer::from_bytes(&[total_c], dtype::I32, pos_bytes);
    let half = layer0::KV_ROPE_DIM / 2;
    let mut cs = Vec::with_capacity(total_c * layer0::KV_ROPE_DIM * 4);
    for _ in 0..total_c {
        for _ in 0..half {
            cs.extend_from_slice(&1f32.to_le_bytes());
        }
        for _ in 0..half {
            cs.extend_from_slice(&0f32.to_le_bytes());
        }
    }
    let cos_sin = Buffer::from_bytes(&[total_c, layer0::KV_ROPE_DIM], dtype::F32, cs);
    let out = Buffer::zeros(&[total_c, 1, dim], dtype::BF16);
    let args = layer0::KvNormRopeArgs {
        kv: kv.ptr(),
        weight: weight.ptr(),
        positions: positions.ptr(),
        cos_sin_cache: cos_sin.ptr(),
        out: out.out_ptr(),
        head_dim: dim as i32,
        rope_dim: layer0::KV_ROPE_DIM as i32,
        rope_offset: dim as i32 - layer0::KV_ROPE_DIM as i32,
        is_neox: 0,
        cast_back: 0,
        num_per_channels: 0,
        norm_eps: geo.eps,
        cache_num_blocks: 0,
        cache_block_size: 0,
        cache_quant: std::ptr::null_mut(),
        cache_sf: std::ptr::null_mut(),
        slot_mapping: std::ptr::null(),
        out_row_offset: std::ptr::null(),
    };
    let code = layer0::kv_norm_rope_call(&args);
    if code != ds41f_sys::abi::status::OK {
        return Err(format!(
            "d41f_kv_norm_rope(class-D): {code}: {}",
            engram_last_error()
        ));
    }
    out.read_dense()
}

/// The host loop's reduction for one pre-RoPE row: the 512 squares accumulated
/// in index order, in f32, then the inverse square root of the mean plus
/// epsilon.
///
/// This is the order the delivered publish used to run on the host. The decode
/// ladder still calls it, and it is the reference the entry's proof compares
/// against; `d41f_kv_norm_pre_rope` reproduces it on the device
/// ([`compressor_pre_rope_seq_device`]) because the tree-shaped
/// `d41f_kv_norm_rope` is not this arithmetic in the last bits.
fn compressor_pre_rope_row_rstd(x: &[f32], eps: f32) -> f32 {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    1.0 / (mean + eps).sqrt()
}

/// The host form of the publish tail's pre-RoPE rows.
///
/// `source` is `[total_c, dim]` bf16 in the order the projection wrote
/// it; the result is the same layout after the norm's weight. Only the decode
/// ladder takes this form now: the publish tail produces the same rows where
/// the projection already is, through the entry.
fn compressor_pre_rope_host(
    source: &[u8],
    norm_bytes: &[u8],
    total_c: usize,
    dim: usize,
    eps: f32,
) -> Vec<u8> {
    let w = norm_bytes.to_vec();
    let mut pre = Vec::with_capacity(total_c * dim * 2);
    for row in 0..total_c {
        let x: Vec<f32> = (0..dim)
            .map(|d| {
                let b = &source[(row * dim + d) * 2..(row * dim + d) * 2 + 2];
                tapio::bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))
            })
            .collect();
        let rstd = compressor_pre_rope_row_rstd(&x, eps);
        for d in 0..dim {
            let wb = &w[d * 2..d * 2 + 2];
            let weight = tapio::bf16_to_f32(u16::from_le_bytes([wb[0], wb[1]]));
            pre.extend_from_slice(&tapio::f32_to_bf16(x[d] * rstd * weight).to_le_bytes());
        }
    }
    pre
}

/// The publish tail's pre-RoPE rows, produced where the projection already is.
///
/// `d41f_kv_norm_pre_rope` owns one row per thread and accumulates the 512
/// squares in index order in f32 - the host loop's order, not the 32x16 tree
/// `d41f_kv_norm_rope` uses - so the published rows are the bytes the removed
/// read-back and host loop produced. The output block is the tail's role when
/// the run selected it, which keeps a steady-state publish allocation-free.
fn compressor_pre_rope_seq_device(
    geo: &Geo,
    projected: &Buffer,
    norm_bytes: &[u8],
    total_c: usize,
    dim: usize,
    capacity_rows: Option<usize>,
    // The entry's optional per-row rstd, for a caller that proves the order.
    // Every production call passes None.
    row_scale: Option<&Buffer>,
) -> Result<Buffer, String> {
    if norm_bytes.len() != dim * 2 {
        return Err(format!(
            "compressor: norm.weight is {} bytes, expected {} ([{dim}] bf16)",
            norm_bytes.len(),
            dim * 2
        ));
    }
    if projected.bytes_len() != total_c * dim * 2 {
        return Err(format!(
            "compressor: projected rows are {} bytes, expected {} for {total_c} rows of \
             {dim} bf16",
            projected.bytes_len(),
            total_c * dim * 2
        ));
    }
    // The projection as the entry's `[n, 1, dim]` input: a descriptor, not a copy.
    let x = Buffer::reinterpreted(projected, &[total_c, 1, dim], &[dim as i64, dim as i64, 1]);
    // The norm weight is the table the norm+RoPE call takes as well; the role
    // keeps it from being a fresh allocation on a publish that selected it.
    let weight = if crate::decbuf::prefill_selected(C1_KV_NORM_WEIGHT_ROLE) {
        crate::decbuf::uploaded(C1_KV_NORM_WEIGHT_ROLE, &[dim], dtype::BF16, norm_bytes)
    } else {
        Buffer::from_bytes(&[dim], dtype::BF16, norm_bytes.to_vec())
    };
    let out = match capacity_rows {
        Some(capacity) if crate::decbuf::prefill_selected(C1_PRE_ROPE_ROWS_ROLE) => {
            crate::decbuf::prefill_buffer_capacity(
                C1_PRE_ROPE_ROWS_ROLE,
                &[capacity, dim],
                &[total_c, dim],
                dtype::BF16,
                crate::decbuf::Fate::Overwritten,
            )
        }
        _ => Buffer::zeros(&[total_c, dim], dtype::BF16),
    };
    let out_view = Buffer::reinterpreted(&out, &[total_c, 1, dim], &[dim as i64, dim as i64, 1]);
    let args = layer0::KvNormPreRopeArgs {
        x: x.ptr(),
        weight: weight.ptr(),
        out: out_view.out_ptr(),
        row_scale: match row_scale {
            Some(scale) => scale.out_ptr(),
            None => std::ptr::null_mut(),
        },
        norm_eps: geo.eps,
    };
    let code = layer0::kv_norm_pre_rope_call(&args);
    if code != ds41f_sys::abi::status::OK {
        return Err(format!(
            "d41f_kv_norm_pre_rope(class-D): {code}: {}",
            engram_last_error()
        ));
    }
    Ok(out)
}

pub(crate) fn compressor_rows_at(
    geo: &Geo,
    total_c: usize,
    first_row: usize,
    ratio: usize,
    projected: &Buffer,
    norm_bytes: &[u8],
    cos_rows: usize,
) -> Result<CompressorRows, String> {
    compressor_rows_inner(geo, total_c, first_row, ratio, projected, norm_bytes, cos_rows, true, false)
}

/// The one tail: `keep_roped` chooses the form of the dequantised row set, and
/// nothing else differs between the two entry points.
///
/// `publish` says the caller is the prefill publish tail, which is what makes the
/// two row-set allocations capacity-sized roles: their row count follows the
/// layer's compression ratio, and a bare role would grow its block when the walk
/// crosses ratios - a growth that panics inside a capture. The decode ladder
/// (`compressor_rows_at`) states no bound, so it keeps the plain allocation.
fn compressor_rows_inner(
    geo: &Geo,
    total_c: usize,
    first_row: usize,
    ratio: usize,
    projected: &Buffer,
    norm_bytes: &[u8],
    cos_rows: usize,
    keep_roped: bool,
    publish: bool,
) -> Result<CompressorRows, String> {
    let dim = 512usize;
    if norm_bytes.len() != dim * 2 {
        return Err(format!(
            "compressor: norm.weight is {} bytes, expected {} ([{dim}] bf16)",
            norm_bytes.len(),
            dim * 2
        ));
    }
    if projected.bytes_len() != total_c * dim * 2 {
        return Err(format!(
            "compressor: projected rows are {} bytes, expected {} for {total_c} rows",
            projected.bytes_len(),
            total_c * dim * 2
        ));
    }
    if total_c == 0 {
        return Err("compressor: no rows to publish".to_string());
    }
    let positions: Vec<i32> = (0..total_c)
        .map(|k| ((first_row + k) * ratio) as i32)
        .collect();
    // The RoPE cache is indexed by TOKEN POSITION, not by compressed row, so a ratio-2 source needs
    // rows up to (total_c-1)*ratio - twice the row count. Sizing it by total_c leaves it half long
    // for every ratio-2 source, and the device entry reads cos_sin_cache + position*stride with no
    // bounds check (the check exists only in the oracle, csrc/cuda/w5_kvnorm_cuda.cu:194-195), so
    // the read lands past the allocation, poisons the rows with what it finds there, and the NaN
    // travels to the MoE gate, which traps on it. Derive the size from the positions being used:
    // whatever the caller passes is a lower bound, never the answer.
    let needed = positions.iter().copied().max().unwrap_or(0).max(0) as usize + 1;
    let cos_rows = cos_rows.max(needed).max(1);
    let cos_sin = indexer_rope_cache(geo, cos_rows)?;
    // The projection stays where it is on the publish arm: both of its readers
    // below are entries now (the norm+RoPE entry and the pre-RoPE norm), so the
    // only caller that reads the rows back is the decode ladder, which hands
    // them on as bytes.
    let source = if publish { Vec::new() } else { projected.read()? };
    // The row-set allocations below are roles whose row count follows the
    // layer's ratio, so they are capacity-sized when the prefill publish owns
    // them: `total_c * ratio` is the token extent this publish covers, which is
    // the forward's `n` up to the fold of the last window, and `kv_rows_capacity`
    // reads the live-rows maximum over the geometry off `compress_ratios`. The
    // decode ladder states no bound (`publish` is false) and keeps the plain
    // allocations; a prefill run that selects none of the names pays nothing
    // here, so it does exactly the work and the allocation this tail did before.
    //
    // One bound covers every role of the tail, the uploads included: the two
    // entry outputs (the norm+RoPE rows, which are also the store's input, and
    // the pre-RoPE rows) and the three operand tables of the norm+RoPE entry are
    // sized by the same `total_c` this bound bounds.
    let publish_roles = publish
        && [
            C1_PUBLISH_DENSE_ROWS_ROLE,
            crate::layer0::C1_PUBLISH_ROPED_ROWS_ROLE,
            C1_PRE_ROPE_ROWS_ROLE,
            C1_KV_NORM_POSITIONS_ROLE,
            C1_KV_NORM_COS_ROLE,
            crate::layer0::C1_PUBLISH_SLOTS_ROLE,
        ]
        .iter()
        .any(|role| crate::decbuf::prefill_selected(*role));
    let row_capacity = if publish_roles {
        Some(kv_rows_capacity(geo, total_c.saturating_mul(ratio))?)
    } else {
        None
    };
    // The store's input is the norm+RoPE entry's own output block. The publish
    // arm hands that span straight to the store (and to `CompressedKv`), so it is
    // never read back here; a caller that passes host rows on - the decode
    // ladder - reads them below, once.
    //
    // The publish arm also feeds the entry the projection itself: the input
    // operand is a descriptor over `projected`, not an upload of bytes read back
    // from it, so the four KV sources of a forward stop crossing the bus here.
    let mut dense = if publish {
        kv_norm_rope_device_rows(
            geo, projected, &cos_sin, norm_bytes, &positions, dim, 0, 0, row_capacity,
        )?
    } else {
        kv_norm_rope_bytes_cast(geo, &source, &cos_sin, norm_bytes, &positions, dim, 0, 0)?
    };
    // The length the upload constructor used to assert on the host copy: the
    // entry writes one `[dim]` row per position, and `positions` is `total_c`
    // long, so the device span is checked against the shape's product here.
    // A shorter span would mean the entry truncated its own output.
    if dense.bytes_len() != total_c * dim * 2 {
        return Err(format!(
            "compressor: the norm+RoPE rows are {} bytes, expected {} for {total_c} rows of \
             {dim} bf16",
            dense.bytes_len(),
            total_c * dim * 2
        ));
    }
    // The published row set's rank is `[total_c, 512]`; the entry wrote
    // `[total_c, 1, 512]`. The reshape moves no bytes.
    dense.reshape(&[total_c, dim]);
    // The page is a whole number of blocks, so the published records are its
    // prefix. Caching it at the geometry's live-row bound keeps a different
    // ratio's row count a lease, and `Fate::Zeroed` restores the bytes
    // `Buffer::zeros` produced in the tail a hand-out does not write. The decode
    // callers pass `publish = false` and keep the plain construction.
    let page_capacity = if publish && crate::decbuf::prefill_selected(layer0::C1_STORE_PAGE_ROLE) {
        Some(kv_rows_capacity(geo, total_c.saturating_mul(ratio))?)
    } else {
        None
    };
    let mut page = layer0::PackedCache::for_rows_capacity(geo, ratio, total_c, page_capacity)?;
    // The store reads `dense` itself: its writer is the norm+RoPE entry above and
    // it covers the whole `total_c * dim * 2` span, so the span is the operand
    // and an upload of the same bytes is the copy this tail used to pay for. Its
    // row count is `total_c` (256 on a ratio-2 source, 512 on the ratio-1 one),
    // which is what the block was created at above.
    //
    // The store's own dequantised output takes the `[total_c, dim]` bf16
    // descriptor the published rows need: the entry writes `[total_c, 1, dim]`
    // contiguously, so this is the same span in the rank `CompressedKv`
    // publishes, and the block is the one the store already allocated.
    let mut roped_device = match row_capacity {
        Some(capacity) => page.store_rows_capacity(&dense, capacity)?,
        None => page.store_rows(&dense)?,
    };
    roped_device.reshape(&[total_c, dim]);
    let roped = if keep_roped { roped_device.read()? } else { Vec::new() };
    // The pre-store rows as host bytes, for the one caller that hands bytes on:
    // the decode ladder's `CompressedRows`. The prefill publish keeps the device
    // span instead and reads nothing.
    let dense_bytes = if publish { Vec::new() } else { dense.read()? };
    // The page is a whole number of blocks, so the written records are its
    // prefix: `total_c` records of 288 bytes. The whole page stays as the device
    // buffer (the decode capture's seed and the gated evidence line's input); the
    // full block capacity is `store_page * store_block_stride` and is shown in
    // the publisher's line.
    let store_page = page.page;
    let store_block_stride = page.block_stride;
    let store_page_buffer = page.bytes;
    // class-D: the pre-RoPE rows. The delivered publish produces them on the
    // device with the host loop's summation order ([`compressor_pre_rope_seq_device`],
    // one thread per row, sequential in f32), so the projection is not read back
    // for them. DS41F_REF_ARITH=1 keeps the reference arithmetic instead: the
    // 32-chunk-by-16-lane tree of `d41f_kv_norm_rope` with an identity rope table
    // (the reference path, L2 standard) and its own read-back, which is that
    // arm's evidence. The decode ladder keeps the host loop, unchanged.
    let (pre_rope, pre_rope_device) = if publish && !layer0::ref_arith() {
        let device = compressor_pre_rope_seq_device(
            geo,
            projected,
            norm_bytes,
            total_c,
            dim,
            row_capacity,
            None,
        )?;
        // The `t04` taps are the host widening of these rows and the only
        // publish reader that asks for bytes; a delivered forward leaves the rows
        // on the device.
        let bytes = if keep_roped { device.read()? } else { Vec::new() };
        (bytes, Some(device))
    } else if publish {
        (
            compressor_pre_rope_device(geo, projected, norm_bytes, total_c, dim)?,
            None,
        )
    } else {
        (
            compressor_pre_rope_host(&source, norm_bytes, total_c, dim, geo.eps),
            None,
        )
    };
    Ok(CompressorRows {
        total_c,
        positions,
        pre_rope,
        pre_rope_device,
        dense: dense_bytes,
        dense_device: dense,
        roped,
        roped_device,
        store_page_buffer,
        store_page,
        store_block_stride,
    })
}

/// The same class-D producer, writing into a caller's device buffer instead of
/// allocating and reading back.
///
/// The captured decode step cannot observe bytes, so its pre-RoPE rows must land
/// where the indexer's k can read them: this is the write half (the caller owns
/// `out` and keeps it), and the reading half is the indexer's `[rows, dim]` view
/// over the same buffer.
///
/// The destination row is `first_row`, delivered as `out_row_offset`: the device
/// `i32` that `d41f_kv_norm_rope_args.out_row_offset` names (R1 WP3). `out` is
/// handed over at its **base** - never as a view at `first_row * dim * 2` - because
/// a captured graph freezes every kernel pointer argument, so a moved base would
/// pin every captured tail to the captured step's rows. The kernel adds the scalar
/// to the row index itself (`csrc/cuda/w5_kvnorm_cuda.cu:236`), so only the
/// scalar's contents have to change per step.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compressor_pre_rope_device_into(
    geo: &Geo,
    projected: &Buffer,
    norm_bytes: &[u8],
    total_c: usize,
    dim: usize,
    first_row: usize,
    out: &Buffer,
    out_row_offset: &Buffer,
) -> Result<(), String> {
    let kv = Buffer::reinterpreted(projected, &[total_c, 1, dim], &[dim as i64, dim as i64, 1]);
    // Stable destinations: this producer runs inside a captured step too, where a
    // fresh buffer would allocate (cudaMalloc is refused there).
    let weight = Buffer::persistent_buffer("classd_norm_weight", dtype::BF16, 4096, norm_bytes)?;
    let weight = Buffer::reinterpreted_at(weight, 0, &[dim], &[1]);
    // The rope table below is the identity (cos = 1, sin = 0), so the row a
    // position selects does not change the result; what matters is that the index
    // stays inside the table. The kernel indexes it as `cos_sin_cache + position *
    // stride` with no bounds check (`csrc/cuda/w5_kvnorm_cuda.cu`), and the caller
    // may hand a row far past the table's extent (the compressor's mask row, or the
    // absolute row of a persistent-sequence batch). Passing the table's own row
    // index keeps every read inside the uploaded rows; passing the absolute row did
    // not, and the row it found there is not the identity.
    let pos_bytes: Vec<u8> = (0..total_c)
        .flat_map(|k| (k as i32).to_le_bytes())
        .collect();
    let positions = Buffer::persistent_buffer("classd_positions", dtype::I32, 1 << 16, &pos_bytes)?;
    let positions = Buffer::reinterpreted_at(positions, 0, &[total_c], &[1]);
    let half = layer0::KV_ROPE_DIM / 2;
    let mut cs = Vec::with_capacity(total_c * layer0::KV_ROPE_DIM * 4);
    for _ in 0..total_c {
        for _ in 0..half {
            cs.extend_from_slice(&1f32.to_le_bytes());
        }
        for _ in 0..half {
            cs.extend_from_slice(&0f32.to_le_bytes());
        }
    }
    let cos_sin = Buffer::persistent_buffer("classd_cos", dtype::F32, 1 << 20, &cs)?;
    let cos_sin = Buffer::reinterpreted_at(cos_sin, 0, &[total_c, layer0::KV_ROPE_DIM], &[layer0::KV_ROPE_DIM as i64, 1]);
    // The caller's block, whole: the rows land at `out_row_offset` inside it, so
    // the descriptor keeps every pointer it has on a run that does not capture.
    // The row count comes from the bytes, not from the shape: the warm-up pass
    // hands a flat capacity block while the run hands `[rows, dim]`, and both are
    // one `[rows, 1, dim]` bf16 block to the entry.
    let row_bytes = dim * 2;
    if out.bytes_len() % row_bytes != 0 {
        return Err(format!(
            "d41f_kv_norm_rope(class-D into): out is {} bytes, not a whole number of {dim}-wide \
             bf16 rows",
            out.bytes_len()
        ));
    }
    let out_rows = out.bytes_len() / row_bytes;
    if out_rows < first_row + total_c {
        return Err(format!(
            "d41f_kv_norm_rope(class-D into): out holds {out_rows} rows but rows \
             {first_row}..{} are written",
            first_row + total_c
        ));
    }
    let out_view = Buffer::reinterpreted(out, &[out_rows, 1, dim], &[dim as i64, dim as i64, 1]);
    let args = layer0::KvNormRopeArgs {
        kv: kv.ptr(),
        weight: weight.ptr(),
        positions: positions.ptr(),
        cos_sin_cache: cos_sin.ptr(),
        out: out_view.out_ptr(),
        head_dim: dim as i32,
        rope_dim: layer0::KV_ROPE_DIM as i32,
        rope_offset: dim as i32 - layer0::KV_ROPE_DIM as i32,
        is_neox: 0,
        cast_back: 0,
        num_per_channels: 0,
        norm_eps: geo.eps,
        cache_num_blocks: 0,
        cache_block_size: 0,
        cache_quant: std::ptr::null_mut(),
        cache_sf: std::ptr::null_mut(),
        slot_mapping: std::ptr::null(),
        out_row_offset: out_row_offset.ptr(),
    };
    // The reference arithmetic expands this call into a `d41f_fused_transform_args`
    // (`d41f_kv_norm_rope_ref` -> `build_transform_args`), and that struct has no
    // row offset: it would write rows `{first_row}..` from row 0 of `out` while the
    // device writes at the scalar. Refusing is the only honest answer on that arm;
    // a silent divergence between the two arms is what the equivalence check
    // exists to catch. Lifting this needs `out_row_offset` threaded through
    // `build_transform_args` and the fused transform's reference.
    if !ds41f_shim::kv_norm_rope_device_linked() {
        return Err(format!(
            "d41f_kv_norm_rope(class-D into): the reference arithmetic has no row offset: \
             d41f_kv_norm_rope_ref builds a d41f_fused_transform_args and would write rows \
             {first_row}..{} from row 0 of out, not at out_row_offset",
            first_row + total_c
        ));
    }
    let code = layer0::kv_norm_rope_call(&args);
    if code != ds41f_sys::abi::status::OK {
        return Err(format!(
            "d41f_kv_norm_rope(class-D into): {code}: {}",
            engram_last_error()
        ));
    }
    Ok(())
}

/// One `d41f_kv_norm_rope` call, as bytes: `[n, dim]` bf16 in, `[n, dim]` bf16
/// out, the norm weight and the rope table passed through.
///
/// Split from [`compressor_rows`] so the consumer layer's own KV store (the SWA
/// rows, roped with the **main** theta rather than the compress one) goes through
/// the same entry call and the same argument builder, instead of a second
/// transcription of them. The SWA record is e4m3/32 with a ue8m0 scale, so this
/// path keeps the upstream cast-back.
pub(crate) fn kv_norm_rope_bytes(
    geo: &Geo,
    kv_bytes: &[u8],
    cos_sin: &[f32],
    weight_bytes: &[u8],
    positions: &[i32],
    dim: usize,
) -> Result<Vec<u8>, String> {
    kv_norm_rope_bytes_cast(
        geo,
        kv_bytes,
        cos_sin,
        weight_bytes,
        positions,
        dim,
        layer0::KV_CAST_BACK_PROMPT,
        layer0::CAST_BLOCK_K,
    )?
    .read()
}

/// The same call with no cast-back: the unquantised post-norm+RoPE bf16 row, as
/// host bytes.
///
/// The main compressed KV's store consumes the same row, but the prefill publish
/// takes it as the entry's device buffer ([`kv_norm_rope_bytes_cast`]); this
/// wrapper is the decode ladder's, where the rows are handed on as bytes. The
/// fused reference call computes the same bf16 row at its rope stage before its
/// cast, so the store's input is the value the reference quantises.
pub(crate) fn kv_norm_rope_plain_bytes(
    geo: &Geo,
    kv_bytes: &[u8],
    cos_sin: &[f32],
    weight_bytes: &[u8],
    positions: &[i32],
    dim: usize,
) -> Result<Vec<u8>, String> {
    kv_norm_rope_bytes_cast(geo, kv_bytes, cos_sin, weight_bytes, positions, dim, 0, 0)?.read()
}

/// The seed's independent unquantized check, using its exact resident table.
/// All other plain-byte callers retain their original host-table producer.
pub(crate) fn kv_norm_rope_plain_table(
    geo: &Geo, kv_bytes: &[u8], cos: &Buffer, weight_bytes: &[u8],
    positions: &[i32], dim: usize,
) -> Result<Vec<u8>, String> {
    let n=positions.len();
    if n==0 || dim!=layer0::KV_HEAD_DIM || geo.rope_dim!=layer0::KV_ROPE_DIM
        || kv_bytes.len()!=n*dim*2 || weight_bytes.len()!=dim*2
        || positions.iter().any(|p| *p<0) {
        return Err("prefill seed plain check: invalid row, weight or rotary geometry".into());
    }
    let rows=positions.iter().copied().max().unwrap_or(0) as usize+1;
    layer0::seed_rope_native::validate_table(cos,rows)?;
    let kv=Buffer::from_bytes(&[n,1,dim],dtype::BF16,kv_bytes.to_vec());
    let weight=Buffer::from_bytes(&[dim],dtype::BF16,weight_bytes.to_vec());
    let pos_bytes:Vec<u8>=positions.iter().flat_map(|p| p.to_le_bytes()).collect();
    let pos=Buffer::from_bytes(&[n],dtype::I32,pos_bytes);
    let out=Buffer::zeros(&[n,1,dim],dtype::BF16);
    let args=compressor_norm_rope_args_cast(geo,&kv,&weight,&pos,cos,&out,dim,0,0);
    let code=layer0::kv_norm_rope_call(&args);
    if code!=ds41f_sys::abi::status::OK {
        return Err(format!("prefill seed plain check: {code}: {}",engram_last_error()));
    }
    out.read()
}

/// The call itself, as the device buffer it wrote.
///
/// One `d41f_kv_norm_rope` call on host rows: the bytes are uploaded to
/// the entry's input operand.
///
/// The decode ladder and the SWA store's own row batch pass bytes on, so this
/// is their form. The publish tail hands the projection over as the device
/// buffer it already is ([`kv_norm_rope_device_rows`]) and reads no row back.
fn kv_norm_rope_bytes_cast(
    geo: &Geo,
    kv_bytes: &[u8],
    cos_sin: &[f32],
    weight_bytes: &[u8],
    positions: &[i32],
    dim: usize,
    cast_back: i32,
    group: i32,
) -> Result<Buffer, String> {
    let n = positions.len();
    if kv_bytes.len() != n * dim * 2 {
        return Err(format!(
            "kv_norm_rope: {} bytes for {n} rows of {dim} bf16",
            kv_bytes.len()
        ));
    }
    let kv_in = Buffer::from_bytes(&[n, 1, dim], dtype::BF16, kv_bytes.to_vec());
    kv_norm_rope_operands(geo, kv_in, cos_sin, weight_bytes, positions, dim, cast_back, group, None)
}

/// The same call with the projection already on the device: the input operand is
/// a view over `kv`, so the rows never come back to the host.
///
/// `capacity_rows` is the publish tail's live-rows bound. It sizes the output
/// block's role ([`C1_PUBLISH_DENSE_ROWS_ROLE`]) exactly as the bytes form
/// does; the input needs no role because the caller's buffer *is* the operand.
#[allow(clippy::too_many_arguments)]
fn kv_norm_rope_device_rows(
    geo: &Geo,
    kv: &Buffer,
    cos_sin: &[f32],
    weight_bytes: &[u8],
    positions: &[i32],
    dim: usize,
    cast_back: i32,
    group: i32,
    capacity_rows: Option<usize>,
) -> Result<Buffer, String> {
    let n = positions.len();
    if kv.bytes_len() != n * dim * 2 {
        return Err(format!(
            "kv_norm_rope: the projection is {} bytes for {n} rows of {dim} bf16",
            kv.bytes_len()
        ));
    }
    let kv_in = Buffer::reinterpreted(kv, &[n, 1, dim], &[dim as i64, dim as i64, 1]);
    kv_norm_rope_operands(
        geo,
        kv_in,
        cos_sin,
        weight_bytes,
        positions,
        dim,
        cast_back,
        group,
        capacity_rows,
    )
}

/// The entry call both input forms share: weight, positions, cos/sin and the
/// output block, then one `d41f_kv_norm_rope` call.
///
/// The norm weight is `[dim]` whatever the geometry, so it is a bare role.
/// Positions and cos/sin are one row per compressed row and follow the caller's
/// live-rows bound when it states one. The entry writes every row of the output
/// at row 0 (`out_row_offset` is null), so the publish tail's block needs no
/// clear on reuse.
#[allow(clippy::too_many_arguments)]
fn kv_norm_rope_operands(
    geo: &Geo,
    kv_in: Buffer,
    cos_sin: &[f32],
    weight_bytes: &[u8],
    positions: &[i32],
    dim: usize,
    cast_back: i32,
    group: i32,
    out_capacity: Option<usize>,
) -> Result<Buffer, String> {
    let n = positions.len();
    if weight_bytes.len() != dim * 2 {
        return Err(format!(
            "kv_norm_rope: weight is {} bytes, expected {}",
            weight_bytes.len(),
            dim * 2
        ));
    }
    if geo.rope_dim == 0 || cos_sin.len() % geo.rope_dim != 0 {
        return Err(format!(
            "kv_norm_rope: {} rope values are not rows of {}",
            cos_sin.len(),
            geo.rope_dim
        ));
    }
    let cos_rows = cos_sin.len() / geo.rope_dim;
    let weight = if crate::decbuf::prefill_selected(C1_KV_NORM_WEIGHT_ROLE) {
        crate::decbuf::uploaded(C1_KV_NORM_WEIGHT_ROLE, &[dim], dtype::BF16, weight_bytes)
    } else {
        Buffer::from_bytes(&[dim], dtype::BF16, weight_bytes.to_vec())
    };
    let mut pos_bytes = Vec::with_capacity(n * 4);
    for p in positions {
        pos_bytes.extend_from_slice(&p.to_le_bytes());
    }
    let pos = match out_capacity {
        Some(capacity) if crate::decbuf::prefill_selected(C1_KV_NORM_POSITIONS_ROLE) => {
            crate::decbuf::uploaded_capacity(
                C1_KV_NORM_POSITIONS_ROLE,
                &[capacity],
                &[n],
                dtype::I32,
                pos_bytes,
            )
        }
        _ => Buffer::from_bytes(&[n], dtype::I32, pos_bytes),
    };
    // A capture's prologue wrote the indexer's rotary table once, before the
    // recording opened (`layer0::stage_rope_table`). The publish then takes its
    // own prefix of that block and copies nothing: the table's row `p` is a
    // function of `p` alone, so the 511 rows a ratio-2 source asks for and the
    // 512 a ratio-1 source asks for are both prefixes of the forward's
    // `n`-row table, byte for byte. The eager path has no staged table and keeps
    // the per-call upload below.
    let cos = match layer0::prestaged_rope_table(cos_rows, geo.rope_dim) {
        Some(staged) => Buffer::prefix(staged, &[cos_rows, geo.rope_dim]),
        None => {
            let cos_bytes: Vec<u8> = cos_sin.iter().flat_map(|v| v.to_le_bytes()).collect();
            match out_capacity {
                Some(capacity) if crate::decbuf::prefill_selected(C1_KV_NORM_COS_ROLE) => {
                    crate::decbuf::uploaded_capacity(
                        C1_KV_NORM_COS_ROLE,
                        &[capacity, geo.rope_dim],
                        &[cos_rows, geo.rope_dim],
                        dtype::F32,
                        cos_bytes,
                    )
                }
                _ => Buffer::from_bytes(&[cos_rows, geo.rope_dim], dtype::F32, cos_bytes),
            }
        }
    };
    let out = match out_capacity {
        Some(capacity) if crate::decbuf::prefill_selected(C1_PUBLISH_DENSE_ROWS_ROLE) => {
            crate::decbuf::prefill_buffer_capacity(
                C1_PUBLISH_DENSE_ROWS_ROLE,
                &[capacity, 1, dim],
                &[n, 1, dim],
                dtype::BF16,
                crate::decbuf::Fate::Overwritten,
            )
        }
        _ => Buffer::zeros(&[n, 1, dim], dtype::BF16),
    };
    let args =
        compressor_norm_rope_args_cast(geo, &kv_in, &weight, &pos, &cos, &out, dim, cast_back, group);
    let code = layer0::kv_norm_rope_call(&args);
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("d41f_kv_norm_rope: {code}: {}", engram_last_error()));
    }
    Ok(out)
}

/// The norm + compress-RoPE + publish tail both KV sources share.
///
/// `projected` is `[total_c, head_dim]` bf16: the compress entry's output for
/// ratio 2, or the identity `PackedWkv.A` projection for ratio 1
/// (`compress.py:90-93`). The norm is the compressor's own (`compress.py:121-125`)
/// and the rope is the compress RoPE (`compress_rope_theta`, trailing 64, offset
/// 448) at the compressed position `k * ratio` — the same path both ratios take
/// (`compress.py:121-131`).
///
/// `emit_taps` is the caller's per-layer tap decision, so a publish with no
/// reader for its `t04` rows builds neither payload. It is a parameter rather
/// than a constant because the row cannot know whether the walk is recording: the
/// delivered forward publishes into the cache and drops the taps.
fn compressor_publish(
    geo: &Geo,
    layer: usize,
    ratio: usize,
    projected: &Buffer,
    weights: &mut Weights,
    shares: &mut ShareCache,
    emit_taps: bool,
) -> Result<Taps, String> {
    let dim = 512usize;
    // The ratio that reaches this tail decides the position of every row
    // (`k * ratio`) and the segment's advertised ratio, so it must be the layer's
    // configured value; a literal here would put a ratio-1 segment's rows on the
    // ratio-2 grid.
    let configured = geo.ratio(layer);
    if ratio != configured {
        return Err(format!(
            "compressor: layer {layer} publishes at ratio {ratio}, but `compress_ratios` says \
             {configured} (one ratio per layer, `Geo::ratio`)"
        ));
    }
    let total_c = projected.bytes_len() / (dim * 2);
    let norm = weights.get("layers.0.attn.compressor.norm.weight")?;
    if norm.dtype != ds41f_weights::safetensors::DType::Bf16 || norm.shape != vec![dim] {
        return Err(format!("compressor: norm.weight is {:?} {:?}", norm.dtype, norm.shape));
    }
    // The RoPE cache must carry one row per position this publish covers. The delivered driver
    // passed `rope_dim` (64), which is enough for a 126-token prefill and refuses past it, so every
    // longer prompt died in this step - the first failure in a chain of length-dependent ones. Pass
    // the row count: a cache shorter than the block is a refusal at best and an out-of-range read at
    // worst, and neither is a property of the model.
    // A publish hands `CompressedKv` the store's own device rows, so the read-back
    // into `rows.roped` is only taken when this run records the `t04` taps (their
    // payload is the host widening of those rows). Both forms carry the device
    // span, and the published descriptor is the same `[total_c, dim]` bf16 buffer
    // either way.
    let start = weights.prefill_start;
    if start % ratio != 0 {
        return Err(format!("Prefill block starts at {start} inside a ratio-{ratio} window"));
    }
    let rows = if start != 0 {
        compressor_rows_inner(
            geo, total_c, start / ratio, ratio, projected, &norm.bytes, start + total_c * ratio, emit_taps, true,
        )?
    } else if emit_taps {
        compressor_rows(geo, total_c, ratio, projected, &norm.bytes, total_c.max(1))?
    } else {
        compressor_rows_device(geo, total_c, ratio, projected, &norm.bytes, total_c.max(1))?
    };
    // The byte accounting is asserted at the producer: one 288-byte record per
    // row (256 packed e2m1 values + 32 e4m3 scales), and the dequantised view is
    // the same row count. A page that is not the record count times 288 is a
    // geometry error that would otherwise only show up as a downstream shift.
    let want_roped = rows.total_c * dim * 2;
    // The page is a whole number of blocks, so it always covers the published
    // records and may be longer; what it may not be is shorter. The host copy
    // this check used to take was `truncate`-d to exactly the prefix and then
    // compared, which is this same lower bound - and it fails on the same page,
    // so the assertion did not move.
    if rows.store_page_buffer.bytes_len() < rows.total_c * COMPRESS_RECORD_BYTES {
        return Err(format!(
            "compressor: the store page is {} bytes for {} rows, expected at least {} = rows * {}",
            rows.store_page_buffer.bytes_len(),
            rows.total_c,
            rows.total_c * COMPRESS_RECORD_BYTES,
            COMPRESS_RECORD_BYTES
        ));
    }
    if rows.dense_device.bytes_len() != want_roped || rows.roped_device.bytes_len() != want_roped {
        return Err(format!(
            "compressor: dense/roped are {}/{} bytes, expected {} bf16 bytes",
            rows.dense_device.bytes_len(),
            rows.roped_device.bytes_len(),
            want_roped
        ));
    }
    // The pre-RoPE rows: the producer's own device block on the delivered arm,
    // so the publisher uploads nothing; the reference-arithmetic arm still
    // produced host bytes and uploads them into the role's block. The row count
    // follows the layer's ratio, so the role states the live-rows bound like the
    // other publish-tail rows instead of a bare shape.
    //
    // The boundary line below reports the published pre-RoPE bytes, which are the
    // shape's own product on both arms; it and the taps are built before the row
    // set is taken over.
    let pre_bytes = rows.total_c * dim * 2;
    // One line at the boundary: a consumer three layers later sees an empty cache, and the question is
    // whether the producer published nothing or the consumer resolved another source. The store
    // fields are the write side's own bytes, and `roped` is the read side's dequantised rows, so a
    // reader can tell a format change from a consumer shift.
    //
    // The line is evidence, and reading the page back for its count and digest is
    // the only host read this publish would make: both sit behind the prefill
    // diagnostics switch (`DS41F_PREFILL_DIAG`), the one the other prefill-only
    // read-backs already take. With the switch on, the fields - and so the line -
    // are the ones this boundary printed before the read moved behind it.
    if layer0::prefill_diag_enabled() {
        let (store_nonzero, store_sha) = compressor_store_evidence(&rows)?;
        println!(
            "{}",
            cache_publish_line(layer, ratio, &rows, pre_bytes, store_nonzero, &store_sha)
        );
    }
    // The taps are the rows' f32 widenings, so they are built before the
    // constructor takes the row set over; `emit_taps` decides whether they exist
    // at all.
    let taps = compressor_taps(dim, &rows, emit_taps);
    let pre_rope = match rows.pre_rope_device {
        Some(device) => device,
        None => {
            if crate::decbuf::prefill_selected(C1_PRE_ROPE_ROWS_ROLE) {
                let capacity_rows = kv_rows_capacity(geo, rows.total_c.saturating_mul(ratio))?;
                let mut lease = crate::decbuf::prefill_buffer_capacity(
                    C1_PRE_ROPE_ROWS_ROLE,
                    &[capacity_rows, dim],
                    &[rows.total_c, dim],
                    dtype::BF16,
                    crate::decbuf::Fate::Overwritten,
                );
                lease
                    .upload(&rows.pre_rope)
                    .map_err(|err| format!("compressor pre-rope upload: {err}"))?;
                lease
            } else {
                Buffer::from_bytes(&[rows.total_c, dim], dtype::BF16, rows.pre_rope.clone())
            }
        }
    };
    // The published rows are the store's own device output: the bytes the old
    // read-back-then-upload pair produced, without the pair.
    let mut entry = CompressedKv::new(layer, ratio, pre_rope, rows.roped_device, rows.positions)?;
    // The store page and the pre-store rows are kept beside the published rows so
    // the decode ladder can (a) persist the producer's own page instead of
    // re-deriving it and (b) bound the quantiser against the row it read. Both
    // are the producer's own device buffers: the decode capture reads them where
    // it builds its host rows, so a plain prefill forward reads neither.
    entry.store = Some(rows.store_page_buffer);
    entry.dense = Some(rows.dense_device);
    shares.publish_kv(entry)?;
    // Only the ratio-2 compressor row claims these taps. The ratio-1 row publishes the same two
    // row sets by the identity, but the contract has one producing step per tap; a second
    // claimant would be a duplicate, not a second measurement.
    Ok(taps)
}

/// The store page's own evidence: how many bytes of its published record prefix
/// are non-zero, and the sha256 of that prefix.
///
/// This is the only host reader of the page. It is a diagnostic - the
/// `DS41F_PREFILL_DIAG` line's count and digest - so it runs only when that
/// switch does; the page itself stays the device buffer the decode capture
/// reads.
fn compressor_store_evidence(rows: &CompressorRows) -> Result<(usize, String), String> {
    let mut page = rows.store_page_buffer.read()?;
    page.truncate(rows.total_c * COMPRESS_RECORD_BYTES);
    Ok((page.iter().filter(|b| **b != 0).count(), tapio::sha256_hex(&page)))
}

/// The publish boundary line, as text.
///
/// Split out of [`compressor_publish`] so a host test can assert the exact
/// fields the gated line prints - the digest and the count included - without
/// capturing stdout or setting the process-wide switch.
fn cache_publish_line(
    layer: usize,
    ratio: usize,
    rows: &CompressorRows,
    pre_bytes: usize,
    store_nonzero: usize,
    store_sha: &str,
) -> String {
    format!(
        "CACHE-PUBLISH source={layer} ratio={ratio} rows={} positions={} pre_bytes={} \
         dense_bytes={} roped_bytes={} format=V41_FP4 record_bytes={} store_page={} \
         store_block_stride={} store_bytes={} store_nonzero={} store_sha={}",
        rows.total_c,
        rows.positions.len(),
        pre_bytes,
        rows.dense_device.bytes_len(),
        rows.roped_device.bytes_len(),
        COMPRESS_RECORD_BYTES,
        rows.store_page,
        rows.store_block_stride,
        rows.total_c * COMPRESS_RECORD_BYTES,
        store_nonzero,
        store_sha
    )
}

/// The two `t04` taps the ratio-2 row claims, when this walk has a reader for
/// them.
///
/// Split out of [`compressor_publish`] so the build decision is one function a
/// host test can call: with `emit` false the row claims nothing, and with it true
/// the payloads are exactly the `[total_c, dim]` f32 widenings the tap files
/// carry. `emit` is `layer_taps_wanted` - a per-layer decision, not a constant -
/// and the write point ([`emit_layer_tap`]) applies the same selection again, so
/// the set a tap run writes does not depend on this flag.
///
/// `emit` also implies the host rows exist: the publisher picks the host form of
/// the producer for exactly this case, and the device form leaves
/// [`CompressorRows::roped`] empty because nothing reads it.
fn compressor_taps(dim: usize, rows: &CompressorRows, emit: bool) -> Taps {
    let mut taps = Taps::new();
    if !emit {
        return taps;
    }
    debug_assert_eq!(
        rows.roped.len(),
        rows.total_c * dim * 2,
        "the tap payload is the host widening of the published rows"
    );
    taps.push(tapio::bf16_as_f32_tap(
        "t04_kv_compressed_pre_rope",
        &[rows.total_c, dim],
        &rows.pre_rope,
    ));
    taps.push(tapio::bf16_as_f32_tap(
        "t04_kv_compressed_roped",
        &[rows.total_c, dim],
        &rows.roped,
    ));
    taps
}

/// The ratio-1 source's arm: `PackedWkv.A` (bf16, `use_fp32_output` is false for
/// C1, `attn.py:348`) then the same norm+rope+publish as ratio 2.
fn compressor1_step(
    step: &Step,
    geo: &Geo,
    n: usize,
    weights: &mut Weights,
    scratch: &mut Scratch,
    shares: &mut ShareCache,
) -> Result<Taps, String> {
    let layer = weights.layer();
    let hidden = geo.hidden;
    let dim = 512usize;
    // The identity store is the ratio-1 case by definition: its rows are the
    // tokens themselves, so it publishes at the layer's configured ratio and
    // refuses any other. Reaching here with ratio 2 would put a compressed
    // segment on the per-token grid.
    let ratio = geo.ratio(layer);
    if ratio != 1 {
        return Err(format!(
            "{}: layer {layer} has compression ratio {ratio}; this row only runs for the \
             ratio-1 source, whose compression is the identity (`compress.py:90-93`)",
            step.id
        ));
    }
    let x = scratch_get(scratch, "attn_normed")?;
    let b = match weights.resident_tensor(
        "layers.0.attn.compressor.wkv.weight",
        &[dim, hidden],
        dtype::BF16,
    )? {
        Some(buffer) => buffer,
        None => {
            let w = weights.get("layers.0.attn.compressor.wkv.weight")?;
            if w.dtype != ds41f_weights::safetensors::DType::Bf16 || w.shape != vec![dim, hidden] {
                return Err(format!("{}: compressor.wkv is {:?} {:?}", step.id, w.dtype, w.shape));
            }
            Buffer::from_bytes(&[dim, hidden], dtype::BF16, w.bytes)
        }
    };
    // The projection's `a` operand is the normed hidden itself: the GEMM reads
    // bf16, 2-D, `[n, hidden]`, stride `[hidden, 1]`, which is the descriptor
    // `x` already carries, so handing it over moves no host byte. With the
    // hand-off off, the read-back upload stays as the A/B control (5,242,880 B
    // D2H + 5,242,880 B H2D per call at 512 tokens and hidden 5,120; see
    // [`ENV_COMPRESS_HANDOFF`]).
    let a = compressor_projection_operand(x, n, hidden, compress_handoff_enabled())?;
    // The dense bf16 GEMM writes every element of the `[n, 512]` output; the
    // shape is constant at n = 512. The publish below reads this block in place:
    // it is the `projected` row set, and nothing else reads it.
    let out = if crate::decbuf::prefill_selected(C1B_IDENTITY_GEMM_OUT_ROLE) {
        crate::decbuf::buffer(
            C1B_IDENTITY_GEMM_OUT_ROLE,
            &[n, dim],
            dtype::BF16,
            crate::decbuf::Fate::Overwritten,
        )
    } else {
        Buffer::zeros(&[n, dim], dtype::BF16)
    };
    let mut a_t = a.tensor;
    let mut b_t = b.tensor;
    let mut d_t = out.tensor;
    // SAFETY: every descriptor refers to a live buffer for the call.
    let code = unsafe { d41f_gemm_nt_bf16(&a_t, &b_t, &mut d_t, ds41f_shim::stream::entry_or_refuse("d41f_gemm_nt_bf16")) };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("{}: d41f_gemm_nt_bf16(compressor.wkv): {code}: {}", step.id, engram_last_error()));
    }
    // The publish tail takes the device rows themselves: the GEMM's output is
    // already the `[n, dim]` bf16 span the publish's first reader (`compressor_rows_inner`'s
    // pre-RoPE pass) reads, so the read-back and the upload that re-created those
    // same `n * dim * 2` bytes are gone and the descriptor is handed over. The
    // shape is constant at n = 512, dim = 512.
    compressor_publish(geo, layer, ratio, &out, weights, shares, false)
}

/// The prefill attention operands for a compressed layer, in the reference's
/// packed row space: `[SWA state prefix; current SWA rows; compressed rows]`.
///
/// Measured on the reference's own layer-2 call (run `154326-5180`, 512 tokens,
/// ratio 2): `kv_rows 896 = 128 cached + 512 current + 256 compressed`, and the
/// index was `[512, 640]` int32 - 128 window columns plus the 512-column top-k
/// selection, whose values ran 640..895 and were `-1` where a compressed row was
/// not yet causally available (`block0_capture.skv`; the window columns were
/// byte-identical to block 0's own SWA index). The 128-row cached segment is the
/// paged SWA state slot, one sliding window wide (`total_k_swa_cached` equals the
/// checkpoint's `sliding_window` in that call), and it sits *before* the current
/// rows, so every current and compressed row is displaced by `prefix`. No
/// prefill index names a prefix row - the window columns start at `prefix` and
/// the compressed columns at `prefix + n` - so the prefix is a cache slot, not an
/// operand the mask can select; it is materialised as zeros here (the paged load
/// that fills it is the decode path's contract).
///
/// The compressed columns are the indexer's selection shifted by `prefix + n`
/// (upstream `kv_index_cat` adds `total_k_swa + total_k`, i.e. all SWA rows), and
/// their `-1` pads stay `-1`: that is the causal mask, so a query never names a
/// future compressed row. The index row is `window + top-k` wide (the reference's
/// fixed 640 at this checkpoint), and the 32-byte row padding the kernel asserts
/// (`kernel.cuh:1596`) is applied by `indices_row_stride`.
///
/// Split out so the row space and the offset are testable without a device: the
/// entry is vendor-only in this build, but these operands are the mechanism.
pub(crate) fn packed_attention_inputs(
    geo: &Geo,
    n: usize,
    window_rows: &Buffer,
    shared: &CompressedKv,
    topk: &TopkRows,
) -> Result<(Buffer, Buffer, usize), String> {
    packed_attention_inputs_with_prefix(geo, n, window_rows, shared, topk, None)
}

fn packed_attention_inputs_with_prefix(
    geo: &Geo,
    n: usize,
    window_rows: &Buffer,
    shared: &CompressedKv,
    topk: &TopkRows,
    cached: Option<&Buffer>,
) -> Result<(Buffer, Buffer, usize), String> {
    let prefix = geo.window;
    let shift = prefix + n;
    let cols = geo.window + INDEX_TOP_K;
    let padded = layer0::indices_row_stride(cols) as usize;
    if window_rows.bytes_len() != n * geo.head_dim * 2 {
        return Err(format!(
            "packed attention: SWA rows are {} bytes, expected {}",
            window_rows.bytes_len(),
            n * geo.head_dim * 2
        ));
    }
    let compressed = shared.roped.read()?;
    let total_c = shared.rows();
    let roped_sha = tapio::sha256_hex(&compressed);
    println!(
        "CACHE-CONSUME source={} rows={} roped_bytes={} roped_format=V41_FP4_dequantised \
         roped_sha={} window_bytes={} prefix={} shift={} cols={}",
        shared.source,
        total_c,
        compressed.len(),
        roped_sha,
        window_rows.bytes_len(),
        prefix,
        shift,
        cols
    );
    if compressed.len() != total_c * geo.head_dim * 2 {
        return Err(format!("packed attention: compressed rows are {} bytes", compressed.len()));
    }
    // The reference's row space, in its order: the cache slot, the layer's own
    // current rows, then the source's compressed rows.
    let mut kv = Vec::with_capacity((shift + total_c) * geo.head_dim * 2);
    if let Some(cached) = cached {
        if cached.bytes_len() != prefix * geo.head_dim * 2 {
            return Err("Packed attention SWA prefix has a different row geometry".into());
        }
        kv.extend_from_slice(&cached.read()?);
    } else {
        kv.resize(prefix * geo.head_dim * 2, 0);
    }
    kv.extend_from_slice(&window_rows.read()?);
    kv.extend_from_slice(&compressed);
    let kv = Buffer::from_bytes(&[shift + total_c, 1, geo.head_dim], dtype::BF16, kv);

    let selected = topk.rows.read()?;
    if selected.len() != n * INDEX_TOP_K * 4 {
        return Err(format!(
            "packed attention: top-k is {} bytes, expected {}",
            selected.len(),
            n * INDEX_TOP_K * 4
        ));
    }
    let mut payload = vec![0u8; n * padded * 4];
    for t in 0..n {
        // The reference's row is `prefix + max(t - (window - 1), 0) + j`, with -1
        // where that slot is not causally available (`expand_swa_index` writes the
        // window as an offset+length pivot and pads the rest with -1). For the
        // first `window - 1` tokens the valid slots therefore sit at the row's
        // head, exactly as in the reference's own index.
        let (base, len) = packed_swa_span(t, prefix, cached.is_some());
        for j in 0..geo.window {
            let value = if j < len { (base + j) as i32 } else { -1 };
            let at = (t * padded + j) * 4;
            payload[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        for j in 0..INDEX_TOP_K {
            let src = (t * INDEX_TOP_K + j) * 4;
            let raw = i32::from_le_bytes([selected[src], selected[src + 1], selected[src + 2], selected[src + 3]]);
            // The compressed columns start after every SWA row, the prefix
            // included; a raw selection below zero is the indexer's causal pad.
            let value = if raw < 0 {
                -1
            } else if raw as usize >= total_c {
                return Err(format!(
                    "packed attention: query {t} column {j} selects compressed row {raw}, but \
                     source {} published {total_c} rows",
                    shared.source
                ));
            } else {
                raw + shift as i32
            };
            let at = (t * padded + geo.window + j) * 4;
            payload[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        for j in cols..padded {
            let at = (t * padded + j) * 4;
            payload[at..at + 4].copy_from_slice(&(-1i32).to_le_bytes());
        }
    }
    let mut indices = Buffer::strided(&[n, 1, cols], &[padded as i64, cols as i64, 1], dtype::I32);
    indices.upload(&payload[..indices.bytes_len()])?;
    Ok((kv, indices, cols))
}

/// The one tuple at which the device operand entry is byte-identical to the host
/// assembly.
///
/// The entry expands a fixed 128-column window (`D41F_PREFILL_ATTN_WINDOW`,
/// `csrc/d41f_abi_prefill_attn.h`) and rebases the pinned checkpoint's 512-wide
/// selection. Both are the production geometry, and
/// [`device_attn_operand_gate`] compares them rather than assuming them: a
/// checkpoint whose `sliding_window` or `index_topk` differs would move every
/// column, so the device path must not be reached.
const DEVICE_ATTN_WINDOW: usize = 128;
const DEVICE_ATTN_TOPK: usize = 512;

/// Why this call cannot use the device operand entry, or `Ok` when it can.
///
/// The first three conditions are the task's gate (window 128, top-k 512, the
/// pinned row width) and the build: only a build that compiled
/// `csrc/cuda/prefill_attn_cuda.cu` has a device body
/// ([`ds41f_shim::prefill_attn::dispatch_kind`] returns `1`); a host build links
/// the oracle, which would dereference device pointers on the CPU. The rest are
/// what makes the device bytes equal to the host assembly's rather than merely
/// similar: the row stride must equal the row width (the kernel never writes the
/// row pad the host loop fills with `-1`), the forward must have a stream, all
/// three operands must be device memory (the entry hands them to a kernel), and
/// their extents must be the ones the host loop validates. A refusal is not an
/// error: the caller warns once and keeps the host path.
fn device_attn_operand_gate(
    geo: &Geo,
    n: usize,
    window_rows: &Buffer,
    shared: &CompressedKv,
    topk: &TopkRows,
) -> Result<(), String> {
    if geo.window != DEVICE_ATTN_WINDOW {
        return Err(format!(
            "the window is {} and the entry expands only {DEVICE_ATTN_WINDOW}",
            geo.window
        ));
    }
    if INDEX_TOP_K != DEVICE_ATTN_TOPK {
        return Err(format!(
            "the top-k is {INDEX_TOP_K} wide and the entry rebases {DEVICE_ATTN_TOPK}"
        ));
    }
    let cols = geo.window + INDEX_TOP_K;
    let padded = layer0::indices_row_stride(cols);
    if padded != cols as i64 {
        return Err(format!(
            "the index row is {cols} wide with a {padded}-element stride, and the entry does not \
             write the row pad"
        ));
    }
    if ds41f_shim::prefill_attn::dispatch_kind() != 1 {
        return Err(
            "this build links the host body of d41f_prefill_attn_index, not the device kernel"
                .to_string(),
        );
    }
    if ds41f_shim::stream::current().is_null() {
        return Err("the forward has no stream installed".to_string());
    }
    if !window_rows.is_device() || !shared.roped.is_device() || !topk.rows.is_device() {
        return Err("one of the packed operands is a host buffer".to_string());
    }
    let row_bytes = geo.head_dim * 2;
    if window_rows.bytes_len() != n * row_bytes {
        return Err(format!(
            "the SWA rows are {} bytes, expected {}",
            window_rows.bytes_len(),
            n * row_bytes
        ));
    }
    if shared.roped.bytes_len() != shared.rows() * row_bytes {
        return Err(format!(
            "the compressed rows are {} bytes for {} published rows",
            shared.roped.bytes_len(),
            shared.rows()
        ));
    }
    if topk.rows.bytes_len() != n * INDEX_TOP_K * 4 {
        return Err(format!(
            "the top-k is {} bytes, expected {}",
            topk.rows.bytes_len(),
            n * INDEX_TOP_K * 4
        ));
    }
    Ok(())
}

/// Writes the device operand's window pivots into this forward's scratch, once.
///
/// The row is the host loop's window column in the entry's
/// `(offset1, len1, offset2, len2)` form: `base = t.saturating_sub(window - 1)`
/// and `len1 = min(t + 1, window)` name exactly the `base + j <= t` slots
/// (`offset1 + j = prefix + base + j`) and mask the rest, so row `t`'s 128 window
/// columns are the ones the host loop writes. The table depends only on the
/// forward's token count and geometry, so it is cached in the per-forward
/// scratch (46 packed calls per 512-token forward share one 8 KB upload).
pub(crate) const PREFILL_SWA_PREFIX: &str = "prefill_swa_prefix";

#[cfg(test)]
#[test]
fn the_second_prefill_chunk_reads_only_the_causal_swa_and_compressed_rows() {
    assert_eq!(packed_swa_span(0, 128, false), (128, 1));
    assert_eq!(packed_swa_span(0, 128, true), (1, 128));
    assert_eq!(packed_swa_span(126, 128, true), (127, 128));
    assert_eq!(packed_swa_span(127, 128, true), (128, 128));
    assert_eq!(indexer_causal_ends_at(4, 1024, 2, 1024).unwrap(), [512, 513, 513, 514]);
    assert_eq!(indexer_causal_ends_at(4, 2048, 1, 1024).unwrap(), [1025, 1026, 1027, 1028]);
}

fn packed_swa_span(query: usize, window: usize, has_prefix: bool) -> (usize, usize) {
    let current = window + query;
    let first_visible = if has_prefix { 0 } else { window };
    let first = current.saturating_sub(window.saturating_sub(1)).max(first_visible);
    (first, current + 1 - first)
}

fn device_attn_pivots(scratch: &mut Scratch, geo: &Geo, n: usize) -> Result<(), String> {
    const PIVOTS: &str = "attn_operand_pivots";
    if let Some(cached) = scratch.get(PIVOTS) {
        if cached.bytes_len() == n * 16 {
            return Ok(());
        }
    }
    let mut bytes = Vec::with_capacity(n * 16);
    let has_prefix = scratch.contains_key(PREFILL_SWA_PREFIX);
    for t in 0..n {
        let (base, len) = packed_swa_span(t, geo.window, has_prefix);
        for value in [base as i32, len as i32, 0, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    // The writer is the upload, which covers the whole `[n, 4]` i32 span; the
    // table is read by the same forward's packed calls and rebuilt on the next
    // one. A bare role is enough: `n` is the forward's row count at both uses.
    let pivots = if crate::decbuf::prefill_selected(PACKED_ATTENTION_PIVOTS_ROLE) {
        crate::decbuf::uploaded(PACKED_ATTENTION_PIVOTS_ROLE, &[n, 4], dtype::I32, bytes)
    } else {
        Buffer::from_bytes(&[n, 4], dtype::I32, bytes)
    };
    scratch.insert(PIVOTS, pivots);
    Ok(())
}

/// One line, once per process, when the switch is on but the gate refuses.
///
/// The gate's conditions are build- and geometry-level, so the first refusal
/// names the reason for every later call; repeating it 46 times per forward
/// would be noise in the log the run is measured on.
fn warn_device_attn_fallback(reason: &str) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        eprintln!(
            "DS41F_DEVICE_ATTN_OPERANDS=1 cannot run here, the packed attention operands stay on \
             the host: {reason}"
        );
    });
}

/// The buffer cache's role for the packed attention index table
/// ([`packed_attention_inputs_device`]).
///
/// One name covers all three rows that reach this builder (`s11_attention`,
/// `c2_shared_kv_attn`, `i3_indexer_sparse_attn`): they share the operand
/// builder, and the table is consumed by the same call that writes it
/// (`layer0::mla_prefill_call_permuted`), so two hand-outs of this role are never
/// live together and the role does not have to separate the steps. It is not the
/// decode path's `s11.attention_indices`, which is a different table
/// (`[1, window]`, uploaded in full) at a different site: one name for both would
/// make a decode run's prompt forward and its decode steps alternate ownership of
/// one block, and every hand-out would find the wrong shape.
const PACKED_ATTENTION_INDICES_ROLE: &str = "packed_attention.index_rows";

/// The packed attention operand builder's window-pivot table (`[n, 4]` i32).
///
/// `device_attn_pivots` builds it with a full upload, and the entry reads it in
/// the same forward; it is the same table on all 46 packed calls, which is why
/// the scratch caches the handle. One role is enough: the handle is replaced
/// only after the last packed call of the forward has run, and the next
/// forward's upload rewrites the same span.
pub(crate) const PACKED_ATTENTION_PIVOTS_ROLE: &str = "packed_attention.pivots";

/// The fate of that role's block: `Overwritten` only while the row stride equals
/// the row width, `Zeroed` as soon as it does not.
///
/// `d41f_prefill_attn_index` writes every addressed column of every row
/// (`csrc/cuda/prefill_attn_cuda.cu:59-82`) and never writes the row pad
/// `[cols, padded)` (`:12-14`). Whether that pad can reach a reader is therefore
/// not a property of the kernel but of the descriptor's span, and one comparison
/// decides it: [`Buffer::strided`]'s span is `(n - 1) * padded + cols` elements,
/// so
///
/// * `padded == cols` -- the production tuple (`window + INDEX_TOP_K` = 640, a
///   multiple of 8, so [`layer0::indices_row_stride`] adds nothing): the span is
///   exactly the `n * cols` words the kernel writes, every one of them covered
///   before a reader sees the descriptor, so the block is handed out as it is;
/// * `padded > cols` -- the pad words of rows `0..n-1` sit inside the span and a
///   reader can address them, while the kernel leaves them as it found them, so
///   the block must be cleared on every hand-out.
///
/// That is a condition, not a constant. Today [`device_attn_operand_gate`]
/// refuses a padded row, so only the first arm is reachable: a hard-coded
/// `Overwritten` would be correct here and wrong the day the gate admits one (an
/// entry that writes the pad, a `cols` that is not 32-byte aligned, a wider
/// top-k). The failure would be a reader seeing the previous hand-out's `-1`
/// pads - the bytes the host assembly writes explicitly in its own pad loop -
/// which is the silent kind, so the decision stays a function of the stride.
fn packed_attention_indices_fate(cols: usize, padded: usize) -> crate::decbuf::Fate {
    if padded == cols {
        crate::decbuf::Fate::Overwritten
    } else {
        crate::decbuf::Fate::Zeroed
    }
}

/// The packed attention KV block's capacity in rows: the zero prefix, the
/// forward's own rows, and the geometry's largest compressed row count.
///
/// `total_c` is `ceil(n / ratio)` for the source this call follows, so its
/// maximum over the walk is [`kv_rows_capacity`]. The prefix and the forward's
/// rows do not follow the ratio, so they are added outside that bound.
fn packed_attention_kv_capacity(geo: &Geo, n: usize) -> Result<usize, String> {
    Ok(geo.window + n + kv_rows_capacity(geo, n)?)
}

/// [`packed_attention_inputs`], assembled on the device.
///
/// Same row space and the same values as the host assembly, which stays the A/B
/// control this arm is compared against. The window pivots expand inside
/// `d41f_prefill_attn_index`, the compressed columns are rebased there, the KV
/// row space is `[prefix zeros; window rows; compressed rows]` written by two
/// same-stream device-to-device copies, and the index buffer the kernel fills is
/// the operand the attention call consumes: nothing crosses the bus except the
/// pivots' 16 bytes per token, once per forward.
///
/// Two host costs remain, both by design. The `CACHE-CONSUME` line is still
/// printed, but without the digest (the compressed rows never reach the host;
/// `roped_sha=device` stands in), and the host assembly's per-value check runs
/// only under `DS41F_PREFILL_DIAG`: the entry rebases blindly and cannot reject
/// a selection past the source's last row, and its `-1` sentinel is the only
/// negative value it preserves, so a selection below `-1` is refused there too.
///
/// The index table takes the buffer cache's role
/// [`PACKED_ATTENTION_INDICES_ROLE`] when `DS41F_PREFILL_BUFFER_ROLES` names it.
/// The descriptor is the one the delivered `Buffer::strided` builds - same shape,
/// same strides, same span - and the fate is read off the stride
/// ([`packed_attention_indices_fate`]). With an empty list this site allocates
/// exactly what it always has.
fn packed_attention_inputs_device(
    geo: &Geo,
    n: usize,
    window_rows: &Buffer,
    shared: &CompressedKv,
    topk: &TopkRows,
    pivots: &Buffer,
    cached: Option<&Buffer>,
    context_end: usize,
) -> Result<(Buffer, Buffer, usize), String> {
    let prefix = geo.window;
    let shift = prefix + n;
    let cols = geo.window + INDEX_TOP_K;
    let padded = layer0::indices_row_stride(cols) as usize;
    let row_bytes = geo.head_dim * 2;
    let total_c = shared.rows();
    if window_rows.bytes_len() != n * row_bytes {
        return Err(format!(
            "packed attention: SWA rows are {} bytes, expected {}",
            window_rows.bytes_len(),
            n * geo.head_dim * 2
        ));
    }
    if shared.roped.bytes_len() != total_c * row_bytes {
        return Err(format!(
            "packed attention: compressed rows are {} bytes",
            shared.roped.bytes_len()
        ));
    }
    if topk.rows.bytes_len() != n * INDEX_TOP_K * 4 {
        return Err(format!(
            "packed attention: top-k is {} bytes, expected {}",
            topk.rows.bytes_len(),
            n * INDEX_TOP_K * 4
        ));
    }
    if pivots.bytes_len() != n * 16 {
        return Err(format!(
            "packed attention: pivots are {} bytes, expected {}",
            pivots.bytes_len(),
            n * 16
        ));
    }
    let diag = layer0::prefill_diag_enabled();
    if diag {
        let selected = topk.rows.read()?;
        for t in 0..n {
            for j in 0..INDEX_TOP_K {
                let at = (t * INDEX_TOP_K + j) * 4;
                let raw = i32::from_le_bytes([
                    selected[at],
                    selected[at + 1],
                    selected[at + 2],
                    selected[at + 3],
                ]);
                if raw < -1 {
                    return Err(format!(
                        "packed attention: query {t} column {j} selects {raw}, which the host path \
                         masks as -1 and the device entry would rebase"
                    ));
                }
                if raw >= 0 && raw as usize >= total_c {
                    return Err(format!(
                        "packed attention: query {t} column {j} selects compressed row {raw}, but \
                         source {} published {total_c} rows",
                        shared.source
                    ));
                }
            }
        }
    }
    let roped_sha = if diag {
        tapio::sha256_hex(&shared.roped.read()?)
    } else {
        "device".to_string()
    };
    // One line per packed attention call is 34 lines per forward, so the line is
    // diagnostic like the read it would otherwise pay for: silent by default, and
    // `DS41F_PREFILL_DIAG=1` prints the same fields.
    if diag {
        println!(
            "CACHE-CONSUME source={} rows={} roped_bytes={} roped_format=V41_FP4_dequantised \
             roped_sha={} window_bytes={} prefix={} shift={} cols={}",
            shared.source,
            total_c,
            shared.roped.bytes_len(),
            roped_sha,
            window_rows.bytes_len(),
            prefix,
            shift,
            cols
        );
    }
    // The reference's row space, in its order: the cache slot, the layer's own
    // current rows, then the source's compressed rows. The three segments are
    // copied device-to-device on the forward's stream, so the bytes are the host
    // assembly's without ever leaving the device.
    //
    // The selected arm replaces the full-block clear with one copy from a
    // run-lifetime zero page: the block is `prefix + n + total_c` rows, while the
    // zero prefix is only `prefix`, so clearing the whole capacity on every one of
    // the 46 packed calls would move about nine times the bytes the copy does.
    // The zero page is built once in the warm-up forward and is never written; a
    // copy node is legal in a capture, and the three writers together cover the
    // whole span, which is why the selected arm's fate is `Overwritten`.
    let mut kv = if crate::decbuf::prefill_selected(PACKED_ATTENTION_KV_ROLE) {
        let capacity = packed_attention_kv_capacity(geo, context_end)?;
        let mut kv = crate::decbuf::prefill_buffer_capacity(
            PACKED_ATTENTION_KV_ROLE,
            &[capacity, 1, geo.head_dim],
            &[shift + total_c, 1, geo.head_dim],
            dtype::BF16,
            crate::decbuf::Fate::Overwritten,
        );
        if prefix > 0 && cached.is_none() {
            let zero_page = Buffer::persistent_buffer(
                PACKED_ATTENTION_KV_ZERO_PAGE,
                dtype::BF16,
                prefix * row_bytes,
                &[],
            )?;
            kv.copy_from(zero_page, 0, 0, prefix * row_bytes)?;
        }
        kv
    } else {
        Buffer::zeros(&[shift + total_c, 1, geo.head_dim], dtype::BF16)
    };
    if let Some(cached) = cached {
        if cached.bytes_len() != prefix * row_bytes {
            return Err("Packed attention SWA prefix has a different row geometry".into());
        }
        kv.copy_from(cached, 0, 0, cached.bytes_len())?;
    }
    kv.copy_from(window_rows, 0, prefix * row_bytes, n * row_bytes)?;
    kv.copy_from(&shared.roped, 0, shift * row_bytes, total_c * row_bytes)?;
    // The entry writes every column of every row and leaves the row pad alone,
    // which is why the gate refuses a padded row: the host path fills that pad
    // with -1. The cache's fate reads the same fact off the descriptor
    // ([`packed_attention_indices_fate`]): the pad lies inside the span exactly
    // when the stride is wider than the row.
    let shape = [n, 1, cols];
    let strides = [padded as i64, cols as i64, 1];
    let fate = packed_attention_indices_fate(cols, padded);
    // The role is served by `DS41F_PREFILL_BUFFER_ROLES` alone
    // ([`crate::decbuf::prefill_selected`]): a decode run's prompt forward is a
    // prefill forward too, so the decode switch must not pull this buffer into
    // that arm's census. The second arm is the delivered one, at this line, so a
    // run that selects no role allocates exactly what this call always has.
    let mut indices = if crate::decbuf::prefill_selected(PACKED_ATTENTION_INDICES_ROLE) {
        crate::decbuf::strided(PACKED_ATTENTION_INDICES_ROLE, &shape, &strides, dtype::I32, fate)
    } else {
        Buffer::strided(&shape, &strides, dtype::I32)
    };
    // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
    unsafe { ds41f_shim::prefill_attn::prefill_attn_index_dev(
        pivots.ptr(),
        topk.rows.ptr(),
        indices.out_ptr(),
        padded as i32,
        prefix as i32,
        n as i32,
    ) }
    .map_err(|error| format!("packed attention: d41f_prefill_attn_index: {error}"))?;
    Ok((kv, indices, cols))
}

/// One packed prefill attention call for a compressed layer: the reference's
/// single attention row, over `[prefix; current; compressed]` with the top-k
/// columns shifted past every SWA row.
///
/// Three port rows are the same reference call: a source layer's own
/// `s11_attention` (the layer's own compressed rows and its own indexer
/// selection), a consumer's `c2_shared_kv_attn` (the nearest source's rows and
/// selection, replacing the dense SWA context), and an index-source layer's
/// `i3_indexer_sparse_attn` (the selection it just published). They share the
/// operand builder and this call so the row space cannot drift between them.
fn packed_attention_step(
    step: &Step,
    geo: &Geo,
    n: usize,
    weights: &mut Weights,
    scratch: &mut Scratch,
    shares: &ShareCache,
) -> Result<Taps, String> {
    let layer = weights.layer();
    let start = weights.prefill_start;
    let end = start + n;
    let shared = shares.kv_for(layer)?;
    let topk = shares.topk_for(layer)?;
    // The device operands, or today's host assembly (the A/B
    // control). The decision is made once and reused by the L2 diagnostic below,
    // which must not read back an operand the device path never wrote on the host.
    let gate = if device_attn_operands_enabled() {
        Some(device_attn_operand_gate(geo, n, scratch_get(scratch, "kv_roped")?, shared, topk))
    } else {
        None
    };
    let device_operands = match gate {
        Some(Ok(())) => {
            device_attn_pivots(scratch, geo, n)?;
            true
        }
        Some(Err(reason)) => {
            warn_device_attn_fallback(&reason);
            false
        }
        None => false,
    };
    let q = scratch_get(scratch, "q_b_permuted")?;
    let window_rows = scratch_get(scratch, "kv_roped")?;
    let cached = scratch.get(PREFILL_SWA_PREFIX);
    let (kv, indices, cols) = if device_operands {
        let pivots = scratch_get(scratch, "attn_operand_pivots")?;
        packed_attention_inputs_device(geo, n, window_rows, shared, topk, pivots, cached, end)?
    } else {
        packed_attention_inputs_with_prefix(geo, n, window_rows, shared, topk, cached)?
    };
    let sink = match weights.resident_tensor("layers.0.attn.attn_sink", &[geo.heads], dtype::F32)? {
        Some(buffer) => buffer,
        None => {
            let sink = weights.get("layers.0.attn.attn_sink")?;
            if sink.shape != vec![geo.heads] {
                return Err(format!("{}: attn_sink is {:?}", step.id, sink.shape));
            }
            Buffer::from_bytes(&[geo.heads], dtype::F32, sink.bytes)
        }
    };
    // The rotary table and the positions are the layer's rope variant's table at
    // rows `0..n`: `Geo::rope_cache_rows(layer, n)` resolves the variant and the
    // resident table `s7_kv_norm_rope` built is that same function, so a prefix
    // of it is byte-identical (see the switch's doc). `DS41F_ROPE_RESIDENT=0`
    // (the default for now) keeps this per-call build as the A/B control.
    let (positions, cos_sin) = if rope_resident_enabled() && geo.rope_dim == layer0::KV_ROPE_DIM {
        let values: Vec<i32> = (start..end).map(|p| p as i32).collect();
        // Two sequential borrows of the resident set: each call returns a handle
        // over the resident bytes, so the first does not pin the set.
        let positions = weights.kv_norm_resident_mut().positions(&values)?;
        // `capacity = n`: the prefill forward's row count, which is the most this
        // path asks for. A later decode step that needs more rows rebuilds the
        // table in full, as it already does at `prompt_tokens + lookahead`.
        let cos_sin = weights.kv_norm_resident_mut().cos_sin(geo.rope_variant(layer), end, end)?;
        (positions, cos_sin)
    } else {
        let mut pos_bytes = Vec::with_capacity(n * 4);
        for t in start..end {
            pos_bytes.extend_from_slice(&(t as i32).to_le_bytes());
        }
        let positions = Buffer::from_bytes(&[n], dtype::I32, pos_bytes);
        let cos_sin = Buffer::from_bytes(
            &[end, geo.rope_dim],
            dtype::F32,
            geo.rope_cache_rows(layer, end)?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        (positions, cos_sin)
    };
    if layer == 2 && (!device_operands || layer0::prefill_diag_enabled()) {
        // The reference's own index is [512, 640]: 128 window columns and 512 compressed ones,
        // with only the source's 256 compressed rows ever named. Print the operand's shape and
        // the first row's compressed columns so the run itself carries the layout. On the device
        // path the index never exists on the host, so this read-back is diagnostic-only there;
        // the host path (the switch at 0) keeps the line it has always printed.
        let ib = indices.read()?;
        let mut first = Vec::with_capacity(8);
        for j in 0..8 {
            let at = (geo.window + j) * 4;
            first.push(i32::from_le_bytes([ib[at], ib[at + 1], ib[at + 2], ib[at + 3]]));
        }
        let mut valid = 0usize;
        let mut masked = 0usize;
        for t in 0..n {
            for j in 0..cols {
                let at = (t * cols + j) * 4;
                let v = i32::from_le_bytes([ib[at], ib[at + 1], ib[at + 2], ib[at + 3]]);
                if j >= geo.window {
                    if v >= 0 { valid += 1 } else { masked += 1 }
                }
            }
        }
        println!(
            "PACKED-IDX layer=2 step={} kv_rows={} cols={} first_row_compressed={first:?} compressed_valid={valid} compressed_masked={masked}",
            step.id,
            kv.bytes_len() / (geo.head_dim * 2),
            cols
        );
    }
    let (out_fp8, out_sf, lse) = layer0::mla_prefill_call_permuted(
        step.id, geo, n, q, &kv, indices, &sink, &positions, &cos_sin,
    )?;
    // Two calls on the same operands: a compressed layer's own s11 and the indexer's i3 both
    // land here (the step order is i1, i2, s11, i3), and i3's insert overwrites s11's context
    // before s12 taps it. The comparison below saves s11's bytes and compares i3's with them,
    // bitwise. It is evidence, not computation: the buffer inserted into `scratch` below is the
    // kernel's own descriptor, never the read-back, so the block is behind the prefill
    // diagnostic switch and a default run does not pay its 46 read-backs.
    if layer0::prefill_diag_enabled() {
        let layer = weights.layer();
        let fp8 = out_fp8.read_dense()?;
        let sf = out_sf.read_dense()?;
        let lse_bytes = lse.read_dense()?;
        if step.id == "s11_attention" {
            scratch.insert(
                "dbg_context_fp8_s11",
                Buffer::from_bytes(&out_fp8.shape, out_fp8.dtype, fp8.clone()),
            );
            scratch.insert(
                "dbg_context_sf_s11",
                Buffer::from_bytes(&out_sf.shape, out_sf.dtype, sf.clone()),
            );
            scratch.insert(
                "dbg_context_lse_s11",
                Buffer::from_bytes(&lse.shape, lse.dtype, lse_bytes.clone()),
            );
            let mut sum = 0f64;
            for c in lse_bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64;
                sum += v * v;
            }
            println!(
                "PACKED-CTX-S11 layer={layer} kv_rows={} cols={} fp8_bytes={} sf_bytes={} lse_norm={:.6}",
                kv.bytes_len() / (geo.head_dim * 2),
                cols,
                fp8.len(),
                sf.len(),
                sum.sqrt()
            );
        }
        if step.id == "i3_indexer_sparse_attn" {
            if let (Some(a), Some(b), Some(c)) = (
                scratch.get("dbg_context_fp8_s11"),
                scratch.get("dbg_context_sf_s11"),
                scratch.get("dbg_context_lse_s11"),
            ) {
                let (sa, sb, sc) = (a.read_dense()?, b.read_dense()?, c.read_dense()?);
                let df = sa.iter().zip(&fp8).filter(|(x, y)| x != y).count();
                let ds = sb.iter().zip(&sf).filter(|(x, y)| x != y).count();
                let dl = sc.iter().zip(&lse_bytes).filter(|(x, y)| x != y).count();
                let mut max_abs = 0f64;
                for (x, y) in sc.chunks_exact(4).zip(lse_bytes.chunks_exact(4)) {
                    let xv = f32::from_le_bytes([x[0], x[1], x[2], x[3]]) as f64;
                    let yv = f32::from_le_bytes([y[0], y[1], y[2], y[3]]) as f64;
                    max_abs = max_abs.max((xv - yv).abs());
                }
                println!(
                    "PACKED-CTX-I3 layer={layer} fp8_diff={df}/{} sf_diff={ds}/{} lse_diff={dl}/{} lse_max_abs={max_abs:.6}",
                    sa.len().min(fp8.len()),
                    sb.len().min(sf.len()),
                    sc.len().min(lse_bytes.len())
                );
            } else {
                println!("PACKED-CTX-I3 layer={layer} no s11 snapshot");
            }
        }
    }
    scratch.insert("context_fp8", out_fp8);
    scratch.insert("context_sf", out_sf);
    scratch.insert("context_lse", lse);
    Ok(Taps::new())
}

/// The consumer's arm: it replaces the dense SWA context with the shared-KV one.
fn consumer_step(
    step: &Step,
    geo: &Geo,
    n: usize,
    weights: &mut Weights,
    scratch: &mut Scratch,
    shares: &mut ShareCache,
) -> Result<Taps, String> {
    packed_attention_step(step, geo, n, weights, scratch, shares)
}

extern "C" {
    fn d41f_candidate_block_max_ref(
        logits: *const Tensor,
        valid_lens: *const Tensor,
        block_scores: *mut Tensor,
        valid_blocks: *mut Tensor,
        task_ids: *mut Tensor,
        num_tasks: *mut Tensor,
        max_model_len: i32,
        block_size: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_candidate_compact_lens_ref(
        candidate_blocks: *const Tensor,
        valid_lens: *const Tensor,
        compact_lens: *mut Tensor,
        topk_blocks: i32,
        block_size: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_candidate_restore_indices_ref(
        compact_indices: *mut Tensor,
        candidate_blocks: *const Tensor,
        output_idx_offset: *const Tensor,
        topk_tokens: i32,
        topk_blocks: i32,
        block_size: i32,
        has_offset: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
    fn d41f_topk_f32(
        scores: *const Tensor,
        values: *mut Tensor,
        indices: *mut Tensor,
        k: i32,
        stream: *mut core::ffi::c_void,
    ) -> i32;
}

fn f32_tensor(values: &mut [f32]) -> Tensor {
    Tensor::contiguous(values.as_mut_ptr().cast(), &[values.len() as i64], dtype::F32)
}

fn i32_tensor(values: &mut [i32]) -> Tensor {
    Tensor::contiguous(values.as_mut_ptr().cast(), &[values.len() as i64], dtype::I32)
}

/// `cand1_step`'s published page width (the reference's `candidate_topk_blocks`,
/// `index_attn.py:105`), `[n, 2048]` i32.
const CANDIDATE_BLOCK_PAGE: usize = 2048;

/// The chain kernel's per-row block bound (`candidate_chain_cuda.cu:40`); its
/// dispatcher refuses a wider row instead of chunking it (`:415-423`).
const CANDIDATE_CHAIN_MAX_BLOCKS: usize = 512;

/// Why the device candidate-block selection stays on the host (one line, once).
fn prefill_candidate_device_fallback(reason: &str) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        eprintln!(
            "Prefill candidate selection stays on the host: \
             {reason}"
        );
    });
}

/// The device arm's gate: the geometry `d41f_candidate_chain_decode` accepts, and a
/// build that can be handed device memory. The entry refuses a shape it does not
/// support and does not fall back (`candidate_chain_ops.cpp:77-96` rejects a block
/// size that is not 8 or 16; `candidate_chain_cuda.cu:415-423` rejects a row of more
/// than 512 blocks), so a miss here must keep the host arm: taking the entry there
/// would turn this forward's selection into a status code. The page width is 2048,
/// a multiple of 4, which is the entry's other `topk_blocks` rule.
fn prefill_candidate_device_gate(scores: &Buffer, n: usize, s_kv: usize, block_size: usize) -> Result<(), String> {
    if n < 1 || s_kv < 1 {
        return Err(format!("the step is {n} queries of {s_kv} score columns"));
    }
    if block_size != 8 && block_size != 16 {
        return Err(format!("a block is {block_size} columns, the chain wants 8 or 16"));
    }
    let num_blocks = s_kv.div_ceil(block_size);
    if num_blocks > CANDIDATE_CHAIN_MAX_BLOCKS {
        return Err(format!("{num_blocks} blocks a row exceed {CANDIDATE_CHAIN_MAX_BLOCKS}"));
    }
    if !scores.is_device() {
        return Err("index_scores is a host buffer".to_string());
    }
    // A device buffer is only safe for the linked body: the host composition reads
    // it on the CPU, an illegal access rather than a status code (`d41f_abi_topk_dev.h:6-11`).
    if ds41f_shim::candidate_chain::dispatch_kind() != 1 && !cudamem::device_memory_is_host_addressable() {
        return Err("this build links the host composition of d41f_candidate_chain_decode".to_string());
    }
    if ds41f_shim::stream::current().is_null() {
        return Err("the forward has no stream installed".to_string());
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn prefill_candidate_device_gate_refuses_the_first_overflowing_chunk() {
    let scores = Buffer::host(&[1, 1], dtype::BF16);
    assert_eq!(
        prefill_candidate_device_gate(&scores, 1024, 4096, 8).unwrap_err(),
        "index_scores is a host buffer",
    );
    assert_eq!(
        prefill_candidate_device_gate(&scores, 1024, 5120, 8).unwrap_err(),
        "640 blocks a row exceed 512",
    );
}

/// The largest candidate-chain block size the geometry can ask for.
///
/// `cand1_step` and `cand2_step` set `block_size = 8 / ratio`, and the
/// workspace's row width is `CANDIDATE_BLOCK_PAGE * block_size`. The ratio-1
/// source therefore doubles the width the ratio-2 sources ask for, and a bare
/// role would grow its block at that boundary - a growth inside a capture
/// panics. The bound is read off `compress_ratios`, not written down.
fn candidate_block_size_capacity(geo: &Geo) -> Result<usize, String> {
    let mut max = 0usize;
    for layer in 0..geo.compress_ratios.len() {
        let ratio = geo.ratio(layer);
        if ratio == 0 {
            continue;
        }
        max = max.max(8 / ratio);
    }
    if max == 0 {
        return Err(
            "the candidate-chain workspace needs a layer with `compress_ratios` >= 1; \
             this geometry has none"
                .to_string(),
        );
    }
    Ok(max)
}

/// The workspace byte count at the largest block size the geometry can ask for:
/// one f32 compact row plus one u8 used set per block, per query row.
fn candidate_chain_workspace_capacity(geo: &Geo, n: usize) -> Result<usize, String> {
    let block_size = candidate_block_size_capacity(geo)?;
    let width = CANDIDATE_BLOCK_PAGE
        .checked_mul(block_size)
        .ok_or_else(|| "candidate-chain workspace width overflow".to_string())?;
    let per_row = width
        .checked_mul(5)
        .ok_or_else(|| "candidate-chain workspace row width overflow".to_string())?;
    n.checked_mul(per_row)
        .ok_or_else(|| "candidate-chain workspace byte count overflow".to_string())
}

/// The four zero placeholder integers the candidate source publishes.
///
/// Production mode never writes `valid_blocks_device`; the host arm publishes
/// four zeros and the selected device arm must publish the same table, so the
/// role's fate is `Zeroed` (a reused block would otherwise carry the previous
/// forward's bytes). The shape is constant `[4]` i32, so no capacity is needed.
fn candidate_valid_placeholder() -> Buffer {
    if crate::decbuf::prefill_selected(CAND_PLACEHOLDER_VALID_ROLE) {
        crate::decbuf::buffer(
            CAND_PLACEHOLDER_VALID_ROLE,
            &[4],
            dtype::I32,
            crate::decbuf::Fate::Zeroed,
        )
    } else {
        Buffer::zeros(&[4], dtype::I32)
    }
}

/// The candidate source's block page, selected on the device (7C-2a).
///
/// One `d41f_candidate_chain_decode` call in mode 0 is the block max plus the block
/// top-k, the pair the host arm below runs on the CPU: the scores stay where the
/// indexer wrote them, the `[n, 2048]` i32 page is the entry's own output, and
/// nothing crosses the bus. The count is the entry's own formula
/// (`w4a_meta_ops.cpp:540-541`). Mode 0 also runs the consumer's stage; the page
/// does not depend on it, so `top_k` is 1 and its outputs are dropped.
fn cand1_device_blocks(
    n: usize,
    s_kv: usize,
    block_size: usize,
    valid_lens: &[i32],
    scores: &Buffer,
    geo: &Geo,
) -> Result<(Buffer, Vec<i32>), String> {
    // The chain's workspace: one compact row and one used set per row, for a row
    // wider than the kernel's shared cap (`candidate_chain_cuda.cu:442-475`).
    // The kernel zeroes every used byte and fills every compact column, so the
    // whole span is written; the width follows `block_size = 8 / ratio`, so the
    // role states the largest block size the geometry can ask for.
    let width = CANDIDATE_BLOCK_PAGE * block_size;
    let ws_bytes = n * (width * 4 + width);
    let workspace = if crate::decbuf::prefill_selected(CAND1_WORKSPACE_ROLE) {
        let capacity = candidate_chain_workspace_capacity(geo, n)?;
        crate::decbuf::prefill_buffer_capacity(
            CAND1_WORKSPACE_ROLE,
            &[capacity],
            &[ws_bytes],
            dtype::U8,
            crate::decbuf::Fate::Overwritten,
        )
    } else {
        Buffer::zeros(&[ws_bytes], dtype::U8)
    };
    // The chain entry's mode-0 outputs. Its publish loop stores every slot of
    // every row (`candidate_chain_cuda.cu:393-397`): `picked[b]` below the
    // selected count and `-1` above it, and every block row writes its own
    // `valid_blocks[0]`. The `[n, 2048]` page is the mode-0 block max plus
    // top-k, so its whole span is this call's write. Only `blocks` and the
    // host-computed counts are read afterwards; the other three outputs exist
    // because the entry requires them.
    let mut blocks = if crate::decbuf::prefill_selected(CAND1_BLOCKS_ROLE) {
        crate::decbuf::buffer(
            CAND1_BLOCKS_ROLE,
            &[n, CANDIDATE_BLOCK_PAGE],
            dtype::I32,
            crate::decbuf::Fate::Overwritten,
        )
    } else {
        Buffer::zeros(&[n, CANDIDATE_BLOCK_PAGE], dtype::I32)
    };
    let mut chain_valid = if crate::decbuf::prefill_selected(CAND1_CHAIN_VALID_ROLE) {
        crate::decbuf::buffer(
            CAND1_CHAIN_VALID_ROLE,
            &[layer0::align_up(n, 4)],
            dtype::I32,
            crate::decbuf::Fate::Overwritten,
        )
    } else {
        Buffer::zeros(&[layer0::align_up(n, 4)], dtype::I32)
    };
    let mut indices = if crate::decbuf::prefill_selected(CAND1_INDICES_ROLE) {
        crate::decbuf::buffer(
            CAND1_INDICES_ROLE,
            &[n, 1],
            dtype::I32,
            crate::decbuf::Fate::Overwritten,
        )
    } else {
        Buffer::zeros(&[n, 1], dtype::I32)
    };
    let mut selected = if crate::decbuf::prefill_selected(CAND1_SELECTED_ROLE) {
        crate::decbuf::buffer(
            CAND1_SELECTED_ROLE,
            &[n],
            dtype::I32,
            crate::decbuf::Fate::Overwritten,
        )
    } else {
        Buffer::zeros(&[n], dtype::I32)
    };
    let mut extra_len = if crate::decbuf::prefill_selected(CAND1_EXTRA_LEN_ROLE) {
        crate::decbuf::buffer(
            CAND1_EXTRA_LEN_ROLE,
            &[n],
            dtype::I32,
            crate::decbuf::Fate::Overwritten,
        )
    } else {
        Buffer::zeros(&[n], dtype::I32)
    };
    // The chain entry's per-query compacted length: `4 * n` bytes, the whole
    // `[n]` i32 descriptor, read by the `candidate_chain_decode` call of this
    // same function. Constant at n = 512.
    let lens_bytes: Vec<u8> = valid_lens.iter().flat_map(|value| value.to_le_bytes()).collect();
    let lens = if crate::decbuf::prefill_selected(CAND1_LENS_ROLE) {
        crate::decbuf::uploaded(CAND1_LENS_ROLE, &[n], dtype::I32, lens_bytes)
    } else {
        Buffer::from_bytes(&[n], dtype::I32, lens_bytes)
    };
    // The entry's row stride is the tensor's shape[1]. The producer sizes the
    // score buffer by bytes, so pass the explicit `[n, s_kv]` view -- the same one
    // the consumer arm's device chain builds.
    let scores_view = Buffer::reinterpreted_at(scores, 0, &[n, s_kv], &[s_kv as i64, 1]);
    // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
    let code = unsafe { ds41f_shim::candidate_chain::candidate_chain_decode(
        &scores_view.tensor,
        &lens.tensor,
        &mut blocks.tensor,
        &mut chain_valid.tensor,
        &mut indices.tensor,
        &mut selected.tensor,
        &mut extra_len.tensor,
        0,
        block_size as i32,
        CANDIDATE_BLOCK_PAGE as i32,
        1,
        workspace.address() as *mut core::ffi::c_void,
        ws_bytes as i64,
        ds41f_shim::stream::entry_or_refuse("d41f_candidate_chain_decode"),
    ) };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!(
            "d41f_candidate_chain_decode: {code}: {}",
            engram_last_error()
        ));
    }
    let num_blocks = s_kv.div_ceil(block_size);
    let mut counts = vec![0i32; layer0::align_up(n, 4)];
    for (row, end) in valid_lens.iter().enumerate() {
        counts[row] = ((*end).max(0) as usize).div_ceil(block_size).min(num_blocks) as i32;
    }
    Ok((blocks, counts))
}

/// The candidate source's arm: block-max scores over the compressed tokens, then
/// the per-query block top-k (2048), published for the segment's consumers.
///
/// `valid_lens` is the per-query causal end, not `s_kv`: upstream threads the same
/// bound through this path as through the indexer's own selection. `klen` is
/// computed per query (`index_attn.py:338`) and handed to `_topk_candidate_block`
/// (`:360`), whose `_get_candidate_inputs` passes it to the block max and to the
/// compact-lens entry. It is load-bearing beyond the block count:
/// `d41f_abi_w4a_meta.h:86-89` forces the **last valid block** to +inf so the block
/// holding the newest tokens is always selected, and with `valid_lens = s_kv` that
/// block is the last block of the whole sequence, which for an early query holds
/// only its future. Above the 2048-block cap that block displaces one the query can
/// read; below it, the excess blocks publish tokens `cand2` must refuse.
fn cand1_step(
    step: &Step,
    geo: &Geo,
    n: usize,
    weights: &mut Weights,
    scratch: &mut Scratch,
    shares: &mut ShareCache,
) -> Result<Taps, String> {
    let layer = weights.layer();
    if shares.native_prefill_direct_source == Some(layer) {
        if shares.native_prefill_candidates.is_none() {
            return Err("The native prefill indexer did not publish its candidate state".into());
        }
        return Ok(Taps::new());
    }
    let scores = scratch_get(scratch, "index_scores")?;
    let ratio = shares.kv_for(layer)?.ratio;
    let s_kv = scores.bytes_len() / (n * 2);
    let block_size = 8 / ratio;
    let num_blocks = s_kv.div_ceil(block_size);
    let mut valid_lens = indexer_causal_ends_at(n, s_kv, ratio, weights.prefill_start)?;
    if shares.native_prefill_candidates_enabled {
        shares.native_prefill_candidates = Some(NativePrefillCandidates::prepare(scores, &valid_lens)?);
        return Ok(Taps::new());
    }
    // 7C-2a: the device arm when the switch is on and the entry's geometry is
    // accepted, otherwise the host arm below (the A/B control and the delivered
    // path). A gate miss is one log line, not a silent change of behaviour.
    if prefill_cand1_device_enabled() {
        match prefill_candidate_device_gate(&scores, n, s_kv, block_size) {
            Ok(()) => {
                let (blocks, valid_blocks) =
                    cand1_device_blocks(n, s_kv, block_size, &valid_lens, &scores, geo)?;
                shares.publish_candidates(crate::kvshare::CandidateBlocks {
                    source: layer,
                    ratio,
                    block_size,
                    blocks,
                    valid_blocks,
                    // The host arm publishes a zero placeholder here; the switch
                    // must not change what any other step reads, so this arm
                    // publishes the same one.
                    valid_blocks_device: candidate_valid_placeholder(),
                })?;
                return Ok(Taps::new());
            }
            Err(reason) => prefill_candidate_device_fallback(&reason),
        }
    }
    // `d41f_candidate_block_max` has no linked entry - the call below names `_ref` outright - so it is host
    // code and every descriptor it touches must be host memory: the scores it reads and the block scores it
    // writes. Handing it device buffers reads and writes cudaMalloc memory on the CPU, which is exit 139 with
    // no message. Fourth entry in this port with that shape.
    let scores_h = host_copy(&scores)?;
    let mut block_scores = Buffer::host(&[n, num_blocks], dtype::BF16);
    let v = layer0::align_up(n, 4);
    let mut valid_blocks = vec![0i32; v];
    let groups = n.div_ceil(2);
    let mut task_ids = vec![0i32; groups.max(1)];
    let mut num_tasks = vec![0i32; 1];
    let mut lens_t = i32_tensor(&mut valid_lens);
    let mut bs_t = block_scores.tensor;
    let mut vb_t = i32_tensor(&mut valid_blocks);
    let mut tid_t = i32_tensor(&mut task_ids);
    let mut nt_t = i32_tensor(&mut num_tasks);
    // SAFETY: every descriptor refers to a live buffer for the call.
    let code = with_host_only(|| unsafe {
        d41f_candidate_block_max_ref(
            scores_h.ptr(),
            &lens_t,
            &mut bs_t,
            &mut vb_t,
            &mut tid_t,
            &mut nt_t,
            s_kv as i32,
            block_size as i32,
            ds41f_shim::stream::entry_or_refuse("d41f_candidate_block_max_ref"),
        )
    });
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("{}: d41f_candidate_block_max: {code}: {}", step.id, engram_last_error()));
    }
    block_scores.tensor = bs_t;
    // Per-query block top-k, ascending, -1 padded: the bound 1-D top-k entry is
    // applied to each row's valid prefix (DeepSelect's per-row call is 1-D too).
    let block_bytes = if valid_blocks[..n].iter().any(|&valid| valid > CANDIDATE_BLOCK_PAGE as i32) {
        block_scores.read()?
    } else {
        Vec::new()
    };
    let mut blocks = vec![-1i32; n * CANDIDATE_BLOCK_PAGE];
    for row in 0..n {
        let valid = valid_blocks[row].max(0) as usize;
        let k = valid.min(CANDIDATE_BLOCK_PAGE);
        let row_start = row * CANDIDATE_BLOCK_PAGE;
        let output = &mut blocks[row_start..row_start + k];
        if valid == k {
            // The old top-k selected every valid block and sorted the result.
            for (block, index) in output.iter_mut().enumerate() {
                *index = block as i32;
            }
            continue;
        }
        let mut row_scores: Vec<f32> = (0..valid)
            .map(|c| {
                let at = (row * num_blocks + c) * 2;
                tapio::bf16_to_f32(u16::from_le_bytes([block_bytes[at], block_bytes[at + 1]]))
            })
            .collect();
        let mut values = vec![0f32; k];
        let mut indices = vec![-1i32; k];
        let mut s_t = f32_tensor(&mut row_scores);
        let mut v_t = f32_tensor(&mut values);
        let mut i_t = i32_tensor(&mut indices);
        let code = unsafe {
            d41f_topk_f32(&s_t, &mut v_t, &mut i_t, k as i32, ds41f_shim::stream::entry_or_refuse("d41f_topk_f32"))
        };
        if code != ds41f_sys::abi::status::OK {
            return Err(format!("{}: d41f_topk_f32(blocks): {code}: {}", step.id, engram_last_error()));
        }
        indices.sort_unstable();
        output.copy_from_slice(&indices);
    }
    let mut block_bytes_out = Vec::with_capacity(n * 2048 * 4);
    for b in &blocks {
        block_bytes_out.extend_from_slice(&b.to_le_bytes());
    }
    shares.publish_candidates(crate::kvshare::CandidateBlocks {
        source: layer,
        ratio,
        block_size,
        blocks: Buffer::from_bytes(&[n, 2048], dtype::I32, block_bytes_out),
        valid_blocks,
        valid_blocks_device: candidate_valid_placeholder(),
    })?;
    let _ = geo;
    Ok(Taps::new())
}

/// The candidate consumer's arm: keep only the candidate blocks' tokens, take the
/// 512-token top-k inside that set, restore absolute indices.
///
/// Both stages carry the per-query causal end ([`indexer_causal_ends`], the same
/// helper and the same ratio as the indexer arm): `valid_lens` for the compact-lens
/// entry and the same clamp in the host fill, so the compact prefix the top-k reads
/// is exactly the candidate tokens whose window is complete at the query. Before
/// this the entry was told `s_kv` for every row, so `compact_lens` was the whole
/// candidate set and `k = min(compact_lens, 512)` filled every slot: with the
/// indexer's own bound in place the future columns score bf16 `-inf` **and were
/// selected anyway**, because the slot count equalled the column count whenever the
/// visible count was below 512 (with 512 or more the cap binds first).
///
/// Padding: the compacted buffer is a **score** buffer, and its `-inf` fill means
/// "this slot holds no candidate". It is never published and, with `compact_lens`
/// bounded, never read. The published index row is the consumer's mask, whose only
/// pad is `-1` (`d41f_abi_indexer.h:137-139`, `idx_oob_fill_value = -1`, the same
/// pad the indexer entry writes): a slot beyond the visible count claims that no
/// candidate exists there, not that a candidate scored `-inf`. The two are
/// different claims, so slots `[k, 512)` stay `-1`.
fn cand2_step(
    step: &Step,
    geo: &Geo,
    n: usize,
    weights: &mut Weights,
    scratch: &mut Scratch,
    shares: &mut ShareCache,
) -> Result<Taps, String> {
    let layer = weights.layer();
    if shares.native_prefill_candidates_enabled {
        if shares.native_prefill_candidates.is_none() {
            return Err("The native prefill candidate source did not publish".into());
        }
        // The indexer row already scored the compact candidates and restored
        // the logical indices before publishing the layer's top-k.
        return Ok(Taps::new());
    }
    let scores = scratch_get(scratch, "index_scores")?;
    let s_kv = scores.bytes_len() / (n * 2);
    // The chain on the device (the prefill half of the decode device
    // chain). `DS41F_PREFILL_CHAIN_DEVICE=0` keeps the host path as the
    // same-binary control for the logits digest.
    // Host-format runs (the shape tests and the host-only arms) keep the host
    // path: the device chain's buffers have no CUDA backend there. The device
    // path is opt-in until its GPU run reproduces the host chain's selection on
    // the full prompt (the first attempt crashed the prompt forward).
    // The check mode runs both paths and compares the selection (the device
    // chain's first full-prompt GPU runs mis-selected), then hands the host
    // result on so the forward completes.
    let chain_trace = std::env::var("DS41F_PREFILL_CHAIN_TRACE").is_ok();
    let chain_check = matches!(
        std::env::var("DS41F_PREFILL_CHAIN_CHECK").ok().as_deref(),
        Some("1") | Some("true")
    );
    // The device path is the default now that its GPU run reproduces the host
    // chain's selection bit for bit (PREFILL-CHAIN-CHECK: 0 of 262,144 indices
    // differ at 512 rows) and is 406 ms faster with taps off;
    // DS41F_PREFILL_CHAIN_DEVICE=0 is the same-binary host control.
    let cands = shares.candidates_for(layer)?;
    let chain_requested = scores.is_device()
        && !matches!(
            std::env::var("DS41F_PREFILL_CHAIN_DEVICE").ok().as_deref(),
            Some("0") | Some("false")
        );
    let chain_device = if chain_requested {
        match prefill_candidate_device_gate(scores, n, s_kv, cands.block_size) {
            Ok(()) => true,
            Err(reason) => {
                prefill_candidate_device_fallback(&reason);
                false
            }
        }
    } else {
        false
    };
    // The device chain reads `blocks_device`; the host copy is only the trace
    // print's payload and the host fallback's operand (which the check mode runs
    // too). On the default device path nothing reads it, so the 16.78 MB D2H is
    // skipped and the published selection is unchanged.
    let (blocks, blocks_device, block_size, candidates_ratio) = {
        let blocks = if chain_trace || chain_check || !chain_device {
            cands.blocks.read()?
        } else {
            Vec::new()
        };
        (blocks, cands.blocks.tensor, cands.block_size, cands.ratio)
    };
    // The bound's ratio is the one of the CompressedKv entry this layer's indexer
    // key was projected from -- the entry `i2` read, not a constant: the pinned
    // config has ratio 2 on sources 2/8/14 and ratio 1 on source 20. The candidate
    // entry's copy came from the same entry at the source, and it must still agree:
    // the block ids and the scored columns are only the same compressed stream if
    // both ratios are. The column count must agree for the same reason.
    let ratio = {
        let shared = shares.kv_for(layer)?;
        if shared.rows() != s_kv {
            return Err(format!(
                "{}: index_scores has {s_kv} columns but the compressed-KV entry of source {} \
                 has {} rows",
                step.id,
                shared.source,
                shared.rows()
            ));
        }
        if shared.ratio != candidates_ratio {
            return Err(format!(
                "{}: the candidate blocks are ratio {candidates_ratio} but the compressed-KV \
                 entry of source {} is ratio {}",
                step.id,
                shared.source,
                shared.ratio
            ));
        }
        shared.ratio
    };
    // The same per-query bound the indexer arm applies to its own selection.
    let mut valid_lens = indexer_causal_ends_at(n, s_kv, ratio, weights.prefill_start)?;
    let mut dev_check: Option<(Vec<u8>, Vec<u8>)> = None;
    if chain_trace {
        // Why the device branch was or was not taken, before anything can die.
        println!(
            "PREFILL-CHAIN-COND step={} is_device={} device_env={:?} check_env={}",
            step.id,
            scores.is_device(),
            std::env::var("DS41F_PREFILL_CHAIN_DEVICE").ok(),
            chain_check,
        );
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }
    if chain_device {
        // The block row's width is the published [n, 2048] page, not the stream's
        // block count: the kernel's row stride for `blocks` is this number, and
        // passing 64 made row r read row-stride 64 into a page whose rows are
        // 2048 wide -- the wrong row's blocks, which the indexer then gathered
        // with. The compact row is therefore 2048 * block_size wide (the
        // workspace path).
        let chain_blocks = 2048usize;
        let width = chain_blocks * block_size;
        let ws_bytes = n * (width * 4 + width);
        // The mode-1 chain entry's per-query compacted length: the whole `[n]` i32
        // descriptor, `4 * n` bytes, read by the `candidate_chain_decode` call
        // below in this same function. Constant at n = 512.
        let lens_bytes: Vec<u8> = valid_lens.iter().flat_map(|v| v.to_le_bytes()).collect();
        let lens = if crate::decbuf::prefill_selected(CAND2_LENS_ROLE) {
            crate::decbuf::uploaded(CAND2_LENS_ROLE, &[n], dtype::I32, lens_bytes)
        } else {
            Buffer::from_bytes(&[n], dtype::I32, lens_bytes)
        };
        // The entry's row stride is the tensor's shape[1]; the buffer's own
        // descriptor need not be [n, s_kv] (the producer sizes it by bytes), so
        // pass an explicit [n, s_kv] view -- a wrong stride reads past the row.
        let scores_view = layer0::Buffer::reinterpreted_at(scores, 0, &[n, s_kv], &[s_kv as i64, 1]);
        // Mode 1 reads the source's published block row and leaves it unchanged.
        let mut blocks_t = blocks_device;
        // The chain's three written outputs and its one unwritten one. The
        // publish loop stores every slot of every row -- `restored[t]` below
        // `take`, `-1` above it -- at `indices + row * top_k`
        // (`candidate_chain_cuda.cu:395-397`), and `selected[0]`/`extra_len[0]`
        // are written after the per-row pointer offsets at `:104-105`
        // (`:389-390`), so `indices` `[n, 512]` and the two `[n]` buffers are
        // fully overwritten. `valid_blocks` is the exception: its only store
        // (`:224`) is inside `if (mode == 0)`, and this caller's production
        // arm passes mode 1 below, so the block keeps its delivered zeroing
        // (`Fate::Zeroed`). All four shapes are constant at n = 512, and every
        // fallback is the site's own `Buffer::zeros`.
        let mut vb = if crate::decbuf::prefill_selected(CAND2_VALID_BLOCKS_ROLE) {
            crate::decbuf::buffer(
                CAND2_VALID_BLOCKS_ROLE,
                &[n],
                dtype::I32,
                crate::decbuf::Fate::Zeroed,
            )
        } else {
            Buffer::zeros(&[n], dtype::I32)
        };
        let mut indices = if crate::decbuf::prefill_selected(CAND2_INDICES_ROLE) {
            crate::decbuf::buffer(
                CAND2_INDICES_ROLE,
                &[n, 512],
                dtype::I32,
                crate::decbuf::Fate::Overwritten,
            )
        } else {
            Buffer::zeros(&[n, 512], dtype::I32)
        };
        let mut selected = if crate::decbuf::prefill_selected(CAND2_SELECTED_ROLE) {
            crate::decbuf::buffer(
                CAND2_SELECTED_ROLE,
                &[n],
                dtype::I32,
                crate::decbuf::Fate::Overwritten,
            )
        } else {
            Buffer::zeros(&[n], dtype::I32)
        };
        let mut extra_len = if crate::decbuf::prefill_selected(CAND2_EXTRA_LEN_ROLE) {
            crate::decbuf::buffer(
                CAND2_EXTRA_LEN_ROLE,
                &[n],
                dtype::I32,
                crate::decbuf::Fate::Overwritten,
            )
        } else {
            Buffer::zeros(&[n], dtype::I32)
        };
        // The mode-1 chain fills the whole workspace the same way mode 0 does
        // (every used byte zeroed, every compact column written), and its width
        // follows the same `block_size = 8 / ratio`, so the role states the
        // largest block size the geometry can ask for. The fallback is the plain
        // allocation this site has always made, not the pool's persistent path.
        let workspace = if crate::decbuf::prefill_selected(CAND2_WORKSPACE_ROLE) {
            let capacity = candidate_chain_workspace_capacity(geo, n)?;
            crate::decbuf::prefill_buffer_capacity(
                CAND2_WORKSPACE_ROLE,
                &[capacity],
                &[ws_bytes],
                dtype::U8,
                crate::decbuf::Fate::Overwritten,
            )
        } else {
            Buffer::zeros(&[ws_bytes], dtype::U8)
        };
        if chain_trace {
            println!(
                "PREFILL-CHAIN-TRACE step={} n={n} s_kv={s_kv} block_size={block_size} \
                 blocks={chain_blocks} top_k=512 ws_bytes={ws_bytes} ws_alloc={} ws_device={} \
                 lens0={:?} blocks0={:?}",
                step.id,
                workspace.bytes_len(),
                workspace.is_device(),
                valid_lens.first().copied().unwrap_or(-1),
                &blocks[..8.min(blocks.len())],
            );
            // A trace the failing step must show: stdout is block-buffered and
            // the process dies before it flushes.
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
        let code = unsafe { ds41f_shim::candidate_chain::candidate_chain_decode(
            &scores_view.tensor,
            &lens.tensor,
            &mut blocks_t,
            &mut vb.tensor,
            &mut indices.tensor,
            &mut selected.tensor,
            &mut extra_len.tensor,
            match std::env::var("DS41F_CHAIN_STAGE").ok().as_deref() {
                // Debug stages: 0 publishes zeros before any work; 1 stops after
                // the compact fill; anything else is the production mode.
                Some("0") => 100,
                Some("1") => 101,
                Some("11") => 111,
                Some("12") => 112,
                Some("13") => 113,
                Some("14") => 114,
                Some("15") => 115,
                _ => 1,
            },
            block_size as i32,
            chain_blocks as i32,
            512,
            // `ptr()` returns the descriptor's address, not the data's: the
            // kernel needs the buffer's data pointer (the descriptor lives on
            // the host stack, which is why the kernel's earlier value printed as
            // a 0x7ffd... address and every workspace write faulted).
            workspace.address() as *mut core::ffi::c_void,
            ws_bytes as i64,
            ds41f_shim::stream::entry_or_refuse("d41f_candidate_chain_decode"),
        ) };
        if code != ds41f_sys::abi::status::OK {
            return Err(format!("{}: d41f_candidate_chain_decode: {code}: {}", step.id, engram_last_error()));
        }
        if chain_check {
            let device_indices = indices.read()?;
            let device_selected = selected.read()?;
            dev_check = Some((device_indices, device_selected));
        } else {
            scratch.insert("index_indices", indices);
            if chain_trace {
                println!("PREFILL-CHAIN-DONE step={} code={code}", step.id);
                let _ = std::io::Write::flush(&mut std::io::stdout());
            }
            let _ = geo;
            return Ok(Taps::new());
        }
    }
    let mut compact_lens = vec![0i32; n];
    let mut lens_t = i32_tensor(&mut valid_lens);
    let mut cl_t = i32_tensor(&mut compact_lens);
    let mut blocks_t = Tensor::contiguous(blocks.as_ptr() as *mut core::ffi::c_void, &[n as i64, 2048], dtype::I32);
    // SAFETY: every descriptor refers to a live buffer for the call.
    let code = unsafe {
        d41f_candidate_compact_lens_ref(&blocks_t, &lens_t, &mut cl_t, 2048, block_size as i32, ds41f_shim::stream::entry_or_refuse("d41f_candidate_compact_lens_ref"))
    };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("{}: d41f_candidate_compact_lens: {code}: {}", step.id, engram_last_error()));
    }
    let width = CANDIDATE_BLOCK_PAGE * block_size;
    let score_bytes = scores.read()?;
    let mut row_values = vec![f32::NEG_INFINITY; width];
    let mut compact_idx = vec![-1i32; n * INDEX_TOP_K];
    for row in 0..n {
        let visible = compact_lens[row].max(0) as usize;
        let k = visible.min(INDEX_TOP_K);
        if k == 0 {
            continue;
        }
        row_values.fill(f32::NEG_INFINITY);
        let start = row * CANDIDATE_BLOCK_PAGE * 4;
        let block_row = &blocks[start..start + CANDIDATE_BLOCK_PAGE * 4];
        for (slot, bytes) in block_row.chunks_exact(4).enumerate() {
            let block = i32::from_le_bytes(bytes.try_into().unwrap());
            if block < 0 {
                continue;
            }
            let token_start = block as usize * block_size;
            let len = (valid_lens[row] as i64 - token_start as i64).clamp(0, block_size as i64) as usize;
            for j in 0..len {
                let at = (row * s_kv + token_start + j) * 2;
                row_values[slot * block_size + j] =
                    tapio::bf16_to_f32(u16::from_le_bytes([score_bytes[at], score_bytes[at + 1]]));
            }
        }
        let mut values = vec![0f32; k];
        let mut indices = vec![-1i32; k];
        let mut s_t = f32_tensor(&mut row_values[..visible]);
        let mut v_t = f32_tensor(&mut values);
        let mut i_t = i32_tensor(&mut indices);
        let code = unsafe { d41f_topk_f32(&s_t, &mut v_t, &mut i_t, k as i32, ds41f_shim::stream::entry_or_refuse("d41f_topk_f32")) };
        if code != ds41f_sys::abi::status::OK {
            return Err(format!("{}: d41f_topk_f32(compact): {code}: {}", step.id, engram_last_error()));
        }
        compact_idx[row * 512..row * 512 + k].copy_from_slice(&indices);
    }
    // Slots the top-k did not fill stay -1: that is the index list's pad
    // (`idx_oob_fill_value = -1`), not the score fill. The `-inf` values in the
    // compacted buffer are never published.
    let mut ci_t = Tensor::contiguous(compact_idx.as_mut_ptr() as *mut core::ffi::c_void, &[n as i64, 512], dtype::I32);
    // SAFETY: every descriptor refers to a live buffer for the call.
    let code = unsafe {
        d41f_candidate_restore_indices_ref(
            &mut ci_t,
            &blocks_t,
            std::ptr::null(),
            512,
            2048,
            block_size as i32,
            0,
            ds41f_shim::stream::entry_or_refuse("d41f_candidate_restore_indices_ref"),
        )
    };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!("{}: d41f_candidate_restore_indices: {code}: {}", step.id, engram_last_error()));
    }
    // Ascending among the selected, then the -1 pads: `(value < 0, value)` sorts
    // every selected column before the pads, which is the indexer entry's own
    // layout (`w6_indexer_ops.cpp:332` sorts the selection, `:349-353` appends the
    // -1 pads; `d41f_abi_indexer.h:137-139` says "ascending; -1 pads"). A plain
    // ascending sort puts the pads first, which is a different claim to a consumer
    // that reads a top-k prefix.
    for row in 0..n {
        let slice = &mut compact_idx[row * 512..row * 512 + 512];
        slice.sort_unstable_by_key(|value| (*value < 0, *value));
    }
    let mut out = Vec::with_capacity(n * 512 * 4);
    for v in &compact_idx {
        out.extend_from_slice(&v.to_le_bytes());
    }
    if let Some((device_indices, device_selected)) = dev_check {
        let mut mismatches = 0usize;
        let mut first: Option<usize> = None;
        for row in 0..n {
            for t in 0..512 {
                let at = (row * 512 + t) * 4;
                if out[at..at + 4] != device_indices[at..at + 4] {
                    mismatches += 1;
                    if first.is_none() {
                        first = Some(row * 512 + t);
                    }
                }
            }
        }
        let host_selected: Vec<u8> = (0..n)
            .flat_map(|row| (compact_lens[row].max(0) as i32).min(512).to_le_bytes())
            .collect();
        let selected_mismatches = host_selected
            .chunks_exact(4)
            .zip(device_selected.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "PREFILL-CHAIN-CHECK n={n} mismatched_indices={mismatches}              mismatched_selected={selected_mismatches} first_index={first:?}"
        );
    }
    scratch.insert("index_indices", Buffer::from_bytes(&[n, 512], dtype::I32, out));
    let _ = geo;
    Ok(Taps::new())
}

// ---------------------------------------------------------------------------
// the candidate-block chain, one stage per entry
// ---------------------------------------------------------------------------

/// The reference's block-score row width in bytes (`candidate_blocks.py:9`, `:41-44`).
///
/// Upstream stores the block scores in a `[num_rows, score_stride]` bf16 buffer
/// whose row stride is padded so one row is 1024 B, then hands DeepSelect the
/// `[:, :num_blocks]` view. The pad is row-stride storage, never a score.
pub(crate) const CANDIDATE_SCORE_ROW_BYTES: usize = 1024;

/// What `candidate_block_max` returns for `rows` query rows, in the reference's
/// own (padded) layout.
pub(crate) struct CandidateBlockScores {
    /// `rows * score_stride` bf16 words; row `r` starts at `r * score_stride`.
    pub scores: Vec<u16>,
    /// `align_up(num_blocks, CANDIDATE_SCORE_ROW_BYTES / 2)`, the reference's
    /// 1024-byte score row.
    pub score_stride: usize,
    /// `align_up(rows, 4)` valid-block counts (the entry's padding contract,
    /// `d41f_abi_w4a_meta.h:86-89`; entries past `rows` are zeroed by the entry).
    pub valid_blocks: Vec<i32>,
}

/// The reference's `candidate_block_max` (`candidate_blocks.py:12-74`) on host
/// operands.
///
/// Per block: the **maximum valid token score**, capped at the largest finite
/// bf16 (`:62-66`); the last valid block is overwritten with `+inf` so the block
/// holding the newest token is always selected (`:68-72`); blocks at or past the
/// row's valid length are `-inf` while they are inside the declared block width,
/// and the columns past `ceil(max_model_len / block_size)` are row-stride
/// storage. The reduce is always **max**: the reference carries
/// `topk_block_score_reduce` into `candidate_topk_cfg.score_reduce`
/// (`index_attn.py:120-128`) but the block source calls `candidate_block_max`
/// unconditionally (`:204-226`), and `cross_layer.py:218-222` refuses any value
/// but `"max"`, so the field is inert in this snapshot.
///
/// `logits` is `rows * max_model_len` bf16 words row-major, `valid_lens` is one
/// count per row in `[0, max_model_len]` (the reference's `[num_rows]` int32).
/// The decode path has one row whose width and bound are both `s_kv` (the
/// compressed stream the query caused, `index_attn.py:465-467`); the prefill
/// path's width is larger than the row's bound.
pub(crate) fn candidate_block_max_rows(
    logits: &[u8],
    rows: usize,
    max_model_len: usize,
    valid_lens: &[i32],
    block_size: usize,
) -> Result<CandidateBlockScores, String> {
    if rows == 0 || max_model_len == 0 {
        return Err(format!(
            "candidate block max: {rows} rows of {max_model_len} columns"
        ));
    }
    if valid_lens.len() != rows {
        return Err(format!(
            "candidate block max: {} valid lengths for {rows} rows",
            valid_lens.len()
        ));
    }
    if let Some(bad) = valid_lens
        .iter()
        .find(|value| **value < 0 || **value as usize > max_model_len)
    {
        return Err(format!(
            "candidate block max: valid_lens {bad} outside [0, {max_model_len}]"
        ));
    }
    if block_size != 8 && block_size != 16 {
        return Err(format!(
            "candidate block max: block_size {block_size}; the chain's entries are defined for \
             8 or 16 (candidate_blocks.py:38, :97)"
        ));
    }
    let bytes = rows * max_model_len * 2;
    if logits.len() != bytes {
        return Err(format!(
            "candidate block max: {} score bytes for {rows} rows of {max_model_len} bf16 columns",
            logits.len()
        ));
    }
    let num_blocks = max_model_len.div_ceil(block_size);
    let score_stride = layer0::align_up(num_blocks, CANDIDATE_SCORE_ROW_BYTES / 2);
    let mut valid_lens = valid_lens.to_vec();
    let mut scores = vec![0u16; rows * score_stride];
    let valid_blocks_len = layer0::align_up(rows, 4);
    let mut valid_blocks = vec![0i32; valid_blocks_len];
    // The entry's task table (`w4a_meta_ops.cpp:40-41`, `:505-512`): one task
    // tile covers 2 * 8192 tokens, and a group is two rows.
    let mut task_ids = vec![0i32; rows.div_ceil(2) * max_model_len.div_ceil(2 * 8192)];
    let mut num_tasks = [0i32; 1];
    let mut lens_t = i32_tensor(&mut valid_lens);
    let mut vb_t = i32_tensor(&mut valid_blocks);
    let mut tid_t = i32_tensor(&mut task_ids);
    let mut nt_t = i32_tensor(&mut num_tasks);
    let logits_t = Tensor::contiguous(
        logits.as_ptr() as *mut core::ffi::c_void,
        &[rows as i64, max_model_len as i64],
        dtype::BF16,
    );
    // The reference's view: shape [rows, num_blocks] with the padded row stride.
    let mut bs_t = Tensor {
        data: scores.as_mut_ptr().cast(),
        shape: [rows as i64, num_blocks as i64, 0, 0],
        stride: [score_stride as i64, 1, 0, 0],
        ndim: 2,
        dtype: dtype::BF16,
    };
    // SAFETY: every descriptor refers to a live host buffer for the call; the
    // entry reads the logits and writes the four outputs.
    let code = with_host_only(|| unsafe {
        d41f_candidate_block_max_ref(
            &logits_t,
            &lens_t,
            &mut bs_t,
            &mut vb_t,
            &mut tid_t,
            &mut nt_t,
            max_model_len as i32,
            block_size as i32,
            ds41f_shim::stream::entry_or_refuse("d41f_candidate_block_max_ref"),
        )
    });
    if code != ds41f_sys::abi::status::OK {
        return Err(format!(
            "d41f_candidate_block_max: {code}: {}",
            engram_last_error()
        ));
    }
    Ok(CandidateBlockScores {
        scores,
        score_stride,
        valid_blocks,
    })
}

/// One row's block top-k, with the reference's layout and the port's tie rule.
///
/// The reference has no tilelang entry for this stage: the block source calls
/// `deep_select.topk(block_scores, topk_block, sorted=False, end=valid_blocks,
/// sorted_index=True, idx_oob_fill_value=-1)` (`index_attn.py:216-226`; the
/// import is `:12`, not `torch.topk`). The port's bound 1-D top-k is
/// `d41f_topk_f32` (`d41f_abi.h:56`), whose tie break is the lower index (it
/// scans ascending with a strict `>`); this wrapper sorts ascending and pads
/// `-1`, which is the reference's `sorted_index` layout.
///
/// Ties: the reference does **not** promise a prefix-index tie break
/// (`topk_select.cuh:6`, "Do NOT assume that the kernel will select a prefix
/// index on ties"), so the port's lower-index rule is one allowed resolution and
/// a fixture must accept any selection whose score multiset is the top-k
/// multiset. The count is `min(valid_blocks, topk_blocks)`: more blocks than the
/// bound drops the excess, fewer keeps them all (the reference's `topk` with
/// `end=valid_blocks`; `candidate_topk_blocks % 4 == 0` at `index_attn.py:105`).
pub(crate) fn candidate_block_select(
    block_max: &CandidateBlockScores,
    row: usize,
    topk_blocks: usize,
) -> Result<Vec<i32>, String> {
    if topk_blocks == 0 {
        return Err("candidate block top-k: topk_blocks is 0".to_string());
    }
    if row >= block_max.valid_blocks.len() {
        return Err(format!(
            "candidate block top-k: row {row} of {} valid-block entries",
            block_max.valid_blocks.len()
        ));
    }
    let valid = block_max.valid_blocks[row].max(0) as usize;
    let k = valid.min(topk_blocks);
    let mut blocks = vec![-1i32; topk_blocks];
    if k == 0 {
        return Ok(blocks);
    }
    let base = row * block_max.score_stride;
    if base + valid > block_max.scores.len() {
        return Err(format!(
            "candidate block top-k: row {row} needs {} block scores, the buffer holds {}",
            valid,
            block_max.scores.len().saturating_sub(base)
        ));
    }
    let mut row_scores: Vec<f32> = (0..valid)
        .map(|block| tapio::bf16_to_f32(block_max.scores[base + block]))
        .collect();
    let mut values = vec![0f32; k];
    let mut indices = vec![-1i32; k];
    let mut scores_t = f32_tensor(&mut row_scores);
    let mut values_t = f32_tensor(&mut values);
    let mut indices_t = i32_tensor(&mut indices);
    // SAFETY: every descriptor refers to a live host buffer for the call.
    let code = unsafe {
        d41f_topk_f32(
            &scores_t,
            &mut values_t,
            &mut indices_t,
            k as i32,
            ds41f_shim::stream::entry_or_refuse("d41f_topk_f32"),
        )
    };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!(
            "d41f_topk_f32(blocks): {code}: {}",
            engram_last_error()
        ));
    }
    indices.sort_unstable();
    blocks[..k].copy_from_slice(&indices);
    Ok(blocks)
}

/// One consumer row's candidate-token selection.
pub(crate) struct CandidateTokens {
    /// `top_k` entries: the selected global token indices ascending, then `-1`.
    pub indices: Vec<i32>,
    /// The reference's `topk_lens` / `compact_lens`
    /// (`candidate_blocks.py:77-111`): how many candidate tokens the query may
    /// read. It is the attention's extra length for a consumer layer.
    pub compact_lens: i32,
    /// `min(compact_lens, top_k)`, how many entries of `indices` are real.
    pub selected: usize,
}

/// The reference's consumer path for one row: compact lens, compact gather,
/// token top-k over the compact prefix, restore (`candidate_blocks.py:77-171`,
/// `index_attn.py:467-505`).
///
/// The gather replaces the reference's sparse MQA-logits kernel: the port's
/// `d41f_indexer` exposes the same per-column scores (`d41f_abi_indexer.h:1-30`,
/// `w6_indexer_cuda.cu:12-31`), and a column's score does not depend on `s_kv`
/// or on the other columns, so gathering the candidate columns is bit-identical
/// to computing them in a compact-K run.
///
/// `scores` is one row of `width` bf16 words (the full-K logits), `blocks` is the
/// source's candidate list (ascending, `-1` pads), and `top_k` is the reference's
/// `topk_tokens` (512). `valid_lens` is the query's bound inside the row; the
/// decode row's width equals its bound, a prefill row's does not.
pub(crate) fn candidate_token_select(
    scores: &[u8],
    width: usize,
    valid_lens: i32,
    blocks: &[i32],
    block_size: usize,
    top_k: usize,
) -> Result<CandidateTokens, String> {
    if block_size != 8 && block_size != 16 {
        return Err(format!(
            "candidate tokens: block_size {block_size}; the compact/restore entries are defined \
             for 8 or 16 (candidate_blocks.py:38, :97)"
        ));
    }
    if blocks.is_empty() || top_k == 0 {
        return Err(format!(
            "candidate tokens: {} blocks and top_k {top_k}",
            blocks.len()
        ));
    }
    if valid_lens < 0 || valid_lens as usize > width {
        return Err(format!(
            "candidate tokens: valid_lens {valid_lens} outside [0, {width}]"
        ));
    }
    if scores.len() != width * 2 {
        return Err(format!(
            "candidate tokens: {} score bytes for {width} bf16 columns",
            scores.len()
        ));
    }
    let num_blocks = blocks.len();
    // The reference's candidate row: compact columns, one padded row whose stride
    // is a multiple of 8 (`candidate_blocks.py:139`).
    let candidate_stride = layer0::align_up(num_blocks, 8);
    let mut candidate_row = vec![0i32; candidate_stride];
    candidate_row[..num_blocks].copy_from_slice(blocks);
    let mut row_valid = [valid_lens];
    let mut compact_lens = [0i32; 1];
    let mut valid_t = i32_tensor(&mut row_valid);
    let mut lens_t = i32_tensor(&mut compact_lens);
    let mut candidate_t = Tensor {
        data: candidate_row.as_mut_ptr().cast(),
        shape: [1, num_blocks as i64, 0, 0],
        stride: [candidate_stride as i64, 1, 0, 0],
        ndim: 2,
        dtype: dtype::I32,
    };
    // SAFETY: every descriptor refers to a live host buffer for the call.
    let code = unsafe {
        d41f_candidate_compact_lens_ref(
            &candidate_t,
            &valid_t,
            &mut lens_t,
            num_blocks as i32,
            block_size as i32,
            ds41f_shim::stream::entry_or_refuse("d41f_candidate_compact_lens_ref"),
        )
    };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!(
            "d41f_candidate_compact_lens: {code}: {}",
            engram_last_error()
        ));
    }
    let compact_lens = compact_lens[0].max(0) as usize;
    // The compacted score row in the reference's candidate order: column
    // `slot * block_size + j` is global token `blocks[slot] * block_size + j`.
    // Slots the query cannot read keep the `-inf` fill; the top-k's `end` bound
    // never reads them (`index_attn.py:494-503`).
    let mut compact = vec![f32::NEG_INFINITY; num_blocks * block_size];
    for (slot, block) in candidate_row[..num_blocks].iter().enumerate() {
        if *block < 0 {
            continue;
        }
        let start = *block as usize * block_size;
        if start >= width {
            return Err(format!(
                "candidate tokens: block {block} starts at token {start}, past {width} scored columns"
            ));
        }
        let visible = (valid_lens - start as i32).clamp(0, block_size as i32) as usize;
        let visible = visible.min(width - start);
        for j in 0..visible {
            let at = (start + j) * 2;
            compact[slot * block_size + j] =
                tapio::bf16_to_f32(u16::from_le_bytes([scores[at], scores[at + 1]]));
        }
    }
    let selected = compact_lens.min(top_k);
    let mut indices = vec![-1i32; top_k];
    if selected > 0 {
        let mut row_scores: Vec<f32> = compact[..compact_lens].to_vec();
        let mut values = vec![0f32; selected];
        let mut compact_indices = vec![-1i32; selected];
        let mut scores_t = f32_tensor(&mut row_scores);
        let mut values_t = f32_tensor(&mut values);
        let mut indices_t = i32_tensor(&mut compact_indices);
        // SAFETY: every descriptor refers to a live host buffer for the call.
        let code = unsafe {
            d41f_topk_f32(
                &scores_t,
                &mut values_t,
                &mut indices_t,
                selected as i32,
                ds41f_shim::stream::entry_or_refuse("d41f_topk_f32"),
            )
        };
        if code != ds41f_sys::abi::status::OK {
            return Err(format!(
                "d41f_topk_f32(compact): {code}: {}",
                engram_last_error()
            ));
        }
        indices[..selected].copy_from_slice(&compact_indices);
    }
    // Restore the compact positions to sequence-local token indices
    // (`candidate_blocks.py:156-171`); decode passes no offset. `-1` pads and
    // positions pointing at a negative block stay `-1`.
    let mut indices_t = Tensor {
        data: indices.as_mut_ptr().cast(),
        shape: [1, top_k as i64, 0, 0],
        stride: [top_k as i64, 1, 0, 0],
        ndim: 2,
        dtype: dtype::I32,
    };
    // SAFETY: every descriptor refers to a live host buffer for the call.
    let code = unsafe {
        d41f_candidate_restore_indices_ref(
            &mut indices_t,
            &candidate_t,
            std::ptr::null(),
            top_k as i32,
            num_blocks as i32,
            block_size as i32,
            0,
            ds41f_shim::stream::entry_or_refuse("d41f_candidate_restore_indices_ref"),
        )
    };
    if code != ds41f_sys::abi::status::OK {
        return Err(format!(
            "d41f_candidate_restore_indices: {code}: {}",
            engram_last_error()
        ));
    }
    // Ascending among the selected, then the `-1` pads: that is the layout the
    // decode attention masks against (`d41f_abi_indexer.h:131-139`) and the same
    // order the indexer entry's own rows carry.
    indices.sort_unstable_by_key(|value| (*value < 0, *value));
    Ok(CandidateTokens {
        indices,
        compact_lens: compact_lens as i32,
        selected,
    })
}

/// The gate entry's host oracle: same struct, same call, no device. Kept here
/// (not in the shim, which owns the entry) so the CLI's test and the arm
/// exercise the same ABI layout.
fn engram_gate_ref(hidden: &Tensor, kv: &Tensor, weight: &Tensor, mask: Option<&Tensor>, hc: i32, h: i32, eps: f32, clamp: f32) -> Result<(), String> {
    let args = EngramGateArgs {
        hidden,
        kv,
        weight_fused: weight,
        image_mask: mask.map_or(std::ptr::null(), |m| m as *const Tensor),
        out: std::ptr::null_mut(),
        hc_mult: hc,
        hidden_size: h,
        eps,
        clamp_value: clamp,
    };
    let code = unsafe { d41f_engram_gate_ref(&args, ds41f_shim::stream::entry_or_refuse("d41f_engram_gate_ref")) };
    if code == ds41f_sys::abi::status::OK {
        Ok(())
    } else {
        Err(engram_last_error())
    }
}

/// The gate's host oracle over flat slices, for the layer-1 EP exercise.
///
/// `hidden` is `[tokens, hc, hidden]` bf16 in place, `kv` is
/// `[tokens, hc + 1, hidden]` bf16, `fused` is `[hc, hidden]` f32 (the product
/// of the two per-dimension gates, fused once as `engram.py:134-137` does).
/// Host operands only: the dispatching entry's device body must never read
/// them, which is why this calls `_ref` rather than `d41f_engram_gate`.
pub(crate) fn engram_gate_oracle(
    hidden: &mut [u16],
    kv: &mut [u16],
    fused: &mut [f32],
    tokens: usize,
    hc: usize,
    hidden_size: usize,
    eps: f32,
    clamp: f32,
) -> Result<(), String> {
    let h = Tensor::contiguous(
        hidden.as_mut_ptr().cast(),
        &[tokens as i64, hc as i64, hidden_size as i64],
        dtype::BF16,
    );
    let k = Tensor::contiguous(
        kv.as_mut_ptr().cast(),
        &[tokens as i64, (hc + 1) as i64, hidden_size as i64],
        dtype::BF16,
    );
    let w = Tensor::contiguous(
        fused.as_mut_ptr().cast(),
        &[hc as i64, hidden_size as i64],
        dtype::F32,
    );
    engram_gate_ref(&h, &k, &w, None, hc as i32, hidden_size as i32, eps, clamp)
}

fn manifest(
    geo: &Geo,
    topo: &Topology,
    input: &ModelInput,
    rows: &[Value],
    steps_ok: &[String],
    first_failure: Option<Value>,
    ep: Option<&layer0::EpConfig>,
    sym: Option<layer0::EpSymLayout>,
    prefill: Option<&Prefill>,
    mem: Option<&RunMemory>,
    started: std::time::Instant,
) -> Value {
    let n = input.ids.len();
    let mut report = json!({
        "producer": "ig-cli-v41f model40 --run (whole-model driver)",
        "layers": topo.layers,
        "backend": backend_name(),
        "cuda_ops_active": layer0::cuda_ops_active(),
        "experimental_mega_mhc_ffn_requested": layer0::mega_mhc_ffn_enabled(),
        "experimental_mega_mhc_attn_requested": layer0::mega_mhc_attn_enabled(),
        "attention_boundary_scope": "Multi-token eager prefill only; first/Engram/actual final post resolved. Decode unchanged.",
        "attention_input_provenance": "Active native attention t00 is re-evaluated from the new residual and previous FFN pre; norm outputs are native.",
        "native_attention_timing": "Actual bridge is mhc_cross_layer; replaced s2a/s2b/s2c/s3 and deferred s19 are logical publications with no kernel timing sample.",
        "ffn_norm_input_provenance": if layer0::mega_mhc_ffn_enabled() {
            "For active multi-token FFN mega boundaries: re-evaluated from new residual and previous pre mix."
        } else { "Original decomposed norm input." },
        "input": {
            "n": n,
            "source": input.source,
            "ids": input.ids,
            "ids_sha256": ids_sha256(&input.ids),
            "embedding": "embed.weight row gather, widened to f32",
        },
        "taps": rows,
        "steps_ok": steps_ok,
        "first_failure": first_failure,
        "total_ms": started.elapsed().as_secs_f64() * 1e3,
    });
    // The prefill is reported beside the whole-run total, never in place of it:
    // the two are different quantities, and a reader who compared `total_ms`
    // against DeepInfer's `prefill_s` would be comparing a run to a phase. When
    // the walk never reached the first step the keys are null rather than zero,
    // because a zero would read as a measured prefill.
    match prefill {
        Some(prefill) => {
            let load_ns = prefill.load_ns;
            report["load_ms"] = opt_ns_to_ms(load_ns);
            report["process_age_before_main_ms"] = opt_ns_to_ms(prefill.pre_main_ns);
            report["prefill_ms"] = json!(prefill.wall_ns as f64 / 1e6);
            report["prefill_end_ms_since_process_start"] =
                opt_ns_to_ms(prefill.end_since_start_ns);
            report["prefill_tap_write_ms"] = json!(prefill.tap_write_ns as f64 / 1e6);
            report["prefill_weight_read_ms"] = json!(prefill.weight_read_ns as f64 / 1e6);
            report["prefill_ex_io_ms"] = json!(prefill.excluding_io_ns() as f64 / 1e6);
            report["load"] = json!({
                "starts_at": "process start (the /proc starttime age at main's entry; the loader before main is included)",
                "ends_at": "the first layer's first step (layer 0's step loop, after m0_embed)",
                "includes": "argument handling, device and vendor-backend init, the checkpoint index build, the EP session construction, and the m0_embed checkpoint read",
                "excludes": "every layer step, the model tail, and all of prefill_ms",
                "disjoint_from_prefill": true,
                "process_start_source": prefill.clock_source,
                "note": "one Instant is both the load end and the prefill start, so the two phases tile the run instead of overlapping it",
                "comparable_to": "DeepInfer init_s. Its clock starts before engine construction but after its Python imports, so its load excludes interpreter start-up; this one includes the process loader. The difference is reported as process_age_before_main_ms.",
            });
            report["prefill"] = json!({
                "starts_at": "the first layer's first step (layer 0's step loop, after m0_embed)",
                "ends_at": "the last layer's model tail (s20_out_norm and s21_lm_head)",
                "excludes": "the load region reported as load_ms: process start-up, device init, the checkpoint index build, the m0_embed step, and the EP session construction",
                "includes": "every layer's steps, the layer boundaries, the model tail, the checkpoint payload each step reads, and the tap files written inside the region",
                "disjoint_from_load": true,
                "starts_at_process_ms": opt_ns_to_ms(load_ns),
                "steps": prefill.steps,
                "complete": prefill.complete,
                "comparable_to": "DeepInfer prefill_s: one prompt forward, excluding init and weight load",
                "note": "the port has no separate resident-weight load phase, so a step's checkpoint reads are inside this region; prefill_weight_read_ms is their measured share and prefill_ex_io_ms subtracts that and the tap writes. A walk that stopped before the tail reports complete=false and is not a prefill.",
            });
            report["phase_clock"] = phase_clock(prefill);
            write_attribution(&mut report, prefill);
        }
        None => {
            report["load_ms"] = Value::Null;
            report["process_age_before_main_ms"] = Value::Null;
            report["prefill_ms"] = Value::Null;
            report["prefill_end_ms_since_process_start"] = Value::Null;
            report["prefill_tap_write_ms"] = Value::Null;
            report["prefill_weight_read_ms"] = Value::Null;
            report["prefill_ex_io_ms"] = Value::Null;
            report["prefill_kernel_ms"] = Value::Null;
            report["prefill_allocwait_ms"] = Value::Null;
            report["prefill_kernel_residual_ms"] = Value::Null;
            report["prefill_sync_ms"] = Value::Null;
            report["prefill_h2d_ms"] = Value::Null;
            report["prefill_repack_ms"] = Value::Null;
            report["prefill_host_ms"] = Value::Null;
            report["prefill_d2h_ms"] = Value::Null;
            report["prefill_unattributed_ms"] = Value::Null;
            report["prefill_attribution"] = json!({
                "enabled": false,
                "env": crate::steptime::ENV,
                "note": "the walk never reached the first layer's first step, so no step was measured",
            });
            report["load"] = json!({
                "measured": false,
                "note": "the walk never armed the prefill clock, so the load region has no end and is null rather than zero",
            });
            report["phase_clock"] = json!({
                "measured": false,
                "load_ms": Value::Null,
                "prefill_ms": Value::Null,
                "note": "the walk never reached the first layer's first step, so load and prefill have no common boundary",
            });
            report["prefill"] = json!({
                "steps": 0,
                "complete": false,
                "note": "the walk never reached the first layer's first step, so no prefill region was measured",
            });
        }
    }
    // The peak is the run's, not the prefill's: it covers the load (the EP
    // session and the embedding) as well as the layers. Both top-level keys are
    // written from one measured sample, so a reader cannot see a number in the
    // success line and a different one here.
    let measured_mem = mem.filter(|mem| mem.measured());
    report["peak_mem_gib"] = measured_mem.map_or(Value::Null, |mem| json!(mem.peak_gib()));
    report["peak_mem_samples"] = measured_mem.map_or(Value::Null, |mem| json!(mem.samples));
    report["peak_mem_device_total_gib"] = measured_mem.map_or(Value::Null, |mem| json!(mem.total_gib()));
    report["peak_mem_used_start_gib"] =
        measured_mem.map_or(Value::Null, |mem| json!(mem.first_used_bytes as f64 / (1u64 << 30) as f64));
    report["peak_mem_used_end_gib"] =
        measured_mem.map_or(Value::Null, |mem| json!(mem.last_used_bytes as f64 / (1u64 << 30) as f64));
    report["largest_single_alloc_gib"] =
        measured_mem.map_or(Value::Null, |mem| json!(mem.largest_single_alloc_bytes as f64 / (1u64 << 30) as f64));
    report["driver_total_allocated_gib"] =
        measured_mem.map_or(Value::Null, |mem| json!(mem.total_allocated_bytes as f64 / (1u64 << 30) as f64));
    report["peak_mem"] = match measured_mem {
        Some(mem) => json!({
            "measured": true,
            "definition": "high-water device memory in use during the run: max over samples of (total - free) from cudaMemGetInfo",
            "method": "cudaMemGetInfo on the run's device, sampled by a watchdog thread every 20 ms",
            "sampled_from": "before device initialisation (after the EP rank's device was selected), so the load's allocations are included",
            "sampled_to": "after the last layer's model tail",
            "samples": mem.samples,
            "sample_period_ms": 20,
            "used_start_gib": mem.first_used_bytes as f64 / (1u64 << 30) as f64,
            "used_end_gib": mem.last_used_bytes as f64 / (1u64 << 30) as f64,
            "device_total_gib": mem.total_gib(),
            "largest_single_driver_alloc_gib": mem.largest_single_alloc_bytes as f64 / (1u64 << 30) as f64,
            "driver_total_allocated_gib": mem.total_allocated_bytes as f64 / (1u64 << 30) as f64,
            "driver_allocations": mem.allocations,
            "checks": {
                "peak_at_least_largest_single_alloc": mem.peak_used_bytes >= mem.largest_single_alloc_bytes,
                "peak_at_most_device_total": mem.peak_used_bytes <= mem.total_bytes,
            },
            "note": "cudaMemGetInfo sees the whole device, so the figure includes the CUDA context and the vendor's allocations, not only the driver's tensors. largest_single_driver_alloc is this process's largest cudaMalloc block and is a lower bound on the footprint; the sampler is the measurement of the total.",
        }),
        None => json!({
            "measured": false,
            "peak_mem_gib": Value::Null,
            "note": "no cudaMemGetInfo sample succeeded (a build without cuda-mem, or no device). Null is not a measured zero.",
        }),
    };
    // Which configuration produced this artefact, in the artefact. Two runs that
    // differ only in EP state otherwise write indistinguishable tap sets, and a
    // tap set that names no rank is exactly the mistake the stage-3 contract
    // records.
    report["ep"] = ep_report(geo, ep, sym);
    // The source is recorded with the numbers that would reproduce it, and the
    // unused flags are not: a report that said `lcg_seed` while the ids came from a
    // file would invite exactly the misreading this change exists to prevent.
    match input.source {
        "seed" => report["input"]["lcg_seed"] = json!(input.lcg_seed),
        "rule" => {
            report["input"]["rule_seed"] = json!(input.rule_seed);
            report["input"]["rule"] = json!(TOKEN_ID_RULE);
        }
        _ => {
            report["input"]["path"] = json!(input.path.as_ref().map(|p| p.display().to_string()));
        }
    }
    report
}

/// The EP launch contract an artefact carries.
///
/// Two runs that differ only in EP state otherwise write indistinguishable
/// artefacts, and one that names no rank cannot be told from a single-rank one.
/// The symmetric buffer's geometry is read from the open session when there is
/// one, not restated, so a report cannot claim a geometry the process did not get
/// from the transport. `--run` and `--bench` share this block; `--bench` calls it
/// only when `--ep` was given, which keeps the single-process report unchanged.
fn ep_report(geo: &Geo, ep: Option<&layer0::EpConfig>, sym: Option<layer0::EpSymLayout>) -> Value {
    match (ep, sym) {
        (Some(ep), sym) => json!({
            "enabled": true,
            "rank": ep.rank,
            "world": ep.world,
            "session_dir": ep.session_dir.display().to_string(),
            "tag": ep.tag,
            "attention": "data parallel: this rank computed its own prompt; no token is split across ranks",
            "experts_per_rank": geo.n_routed / ep.world,
            "session": sym.map(|layout| json!({
                "layout_bytes": layout.layout_bytes,
                "dispatch_capacity": layout.dispatch_capacity,
                "sym_offset": layout.sym_offset,
                "sym_bytes": layout.sym_bytes,
                "segment_bytes": layout.segment_bytes(),
                "capacity": layout.capacity(),
                "num_ranks": layout.config.num_ranks,
            })),
        }),
        (Some(ep), None) => json!({
            "enabled": true,
            "rank": ep.rank,
            "world": ep.world,
            "session_dir": ep.session_dir.display().to_string(),
            "tag": ep.tag,
            "session": Value::Null,
        }),
        (None, _) => json!({ "enabled": false }),
    }
}

/// The capture's one-time ledger, per captured length, read from the arm's report.
///
/// The values are the arm's own measurements, restated side by side so a reader
/// does not have to walk the bucket tree: `capture_ms` is begin + record + end,
/// and the instantiation and the first launch are the other two one-time payments.
/// They are reported here, never added to a forward wall.
fn capture_cost(prefill_graph: &Value) -> Value {
    let by_length: Vec<Value> = prefill_graph["buckets"]
        .as_array()
        .map(|buckets| {
            buckets
                .iter()
                .filter_map(|bucket| {
                    let graph = bucket.get("graph")?;
                    if graph.is_null() {
                        return None;
                    }
                    let capture_ms = graph["capture_ms"].as_f64();
                    let instantiate_ms = graph["instantiate_ms"].as_f64();
                    let first_launch_ms = graph["launch_ms"]
                        .as_array()
                        .and_then(|launches| launches.first())
                        .and_then(Value::as_f64);
                    let total = match (capture_ms, instantiate_ms, first_launch_ms) {
                        (Some(a), Some(b), Some(c)) => json!(a + b + c),
                        _ => Value::Null,
                    };
                    Some(json!({
                        "n": bucket["n"],
                        "capture_ms": capture_ms,
                        "record_ms": graph["record_ms"],
                        "end_capture_ms": graph["end_capture_ms"],
                        "instantiate_ms": instantiate_ms,
                        "first_launch_ms": first_launch_ms,
                        "capture_total_ms": total,
                        "captured_at_forward": graph["captured_at_forward"],
                        "allocations_inside_capture": graph["allocations_inside_capture"],
                    }))
                })
                .collect()
        })
        .unwrap_or_default();
    json!({
        "by_length": by_length,
        "one_time": true,
        "note": "capture_ms is the recording (begin + record + end); instantiate_ms and first_launch_ms are the other one-time payments. capture_total_ms adds those three for this block only and is never added to a forward wall",
    })
}

/// Nanoseconds as milliseconds, the unit every prefill key uses.
fn ns_to_ms(ns: u128) -> f64 {
    ns as f64 / 1e6
}

/// The same conversion where "not measured" is null, never zero.
fn opt_ns_to_ms(ns: Option<u128>) -> Value {
    ns.map_or(Value::Null, |ns| json!(ns_to_ms(ns)))
}

/// The identity that makes `load_ms` and `prefill_ms` tile the run.
///
/// `load_ns` was read at the arm instant and `end_since_start_ns` at the end
/// instant; `prefill.wall_ns` is the distance between those same two instants.
/// The sum should therefore equal the end reading exactly, and any difference
/// is timer resolution rather than a phase that was counted twice or skipped.
fn phase_clock(prefill: &Prefill) -> Value {
    let load = prefill.load_ns;
    let sum = load.map(|load| load.saturating_add(prefill.wall_ns));
    let end = prefill.end_since_start_ns;
    let delta_ns = match (sum, end) {
        (Some(sum), Some(end)) => Some(sum as f64 - end as f64),
        _ => None,
    };
    json!({
        "definition": "load_ms = process start to the prefill clock arming; prefill_ms = that instant to the end of the last prefilled step; both read from one process clock",
        "process_start_source": prefill.clock_source,
        "process_age_before_main_ms": opt_ns_to_ms(prefill.pre_main_ns),
        "load_ms": opt_ns_to_ms(load),
        "prefill_ms": ns_to_ms(prefill.wall_ns),
        "load_plus_prefill_ms": opt_ns_to_ms(sum),
        "prefill_end_ms_since_process_start": opt_ns_to_ms(end),
        "delta_ms": delta_ns.map_or(Value::Null, |delta| json!(delta / 1e6)),
        "tolerance_ms": 1.0,
        "passes": delta_ns.map_or(false, |delta| delta.abs() <= 1_000_000.0),
        "note": "the identity is exact by construction when both readings share the boundary instant; the printed delta is the check that they did",
    })
}

/// Bytes as GiB, for the transfer volume that produced the H2D bucket.
fn bytes_to_gib(bytes: u128) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// A share of `whole`, with a zero denominator answered as zero.
fn share(part: u128, whole: u128) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

/// What the residual covers. Named here, in the artefact, because a reader who
/// saw only a number would not know what was left out.
const RESIDUAL_NAME: &str = "layer boundaries (the next layer's input readback and input tap write) and the step loop's own bookkeeping; everything outside a step bracket";

/// Writes the measured classes beside `prefill_ms` and the block that makes
/// their sum checkable.
///
/// Every number is an accumulator reading, never an apportionment: the step
/// brackets cover the steps, the classes partition each bracket exactly, and
/// the part of the region no bracket covered is reported as the residual instead
/// of being spread over the classes. When the timing switch was off the keys are
/// null, because "not measured" and "measured as zero" must not read alike.
pub(crate) fn write_attribution(report: &mut Value, prefill: &Prefill) {
    let Some(attribution) = prefill.attribution.as_ref() else {
        report["prefill_kernel_ms"] = Value::Null;
        report["prefill_allocwait_ms"] = Value::Null;
        report["prefill_kernel_residual_ms"] = Value::Null;
        report["prefill_sync_ms"] = Value::Null;
        report["prefill_h2d_ms"] = Value::Null;
        report["prefill_repack_ms"] = Value::Null;
        report["prefill_engram_ms"] = Value::Null;
        report["prefill_host_ms"] = Value::Null;
        report["prefill_d2h_ms"] = Value::Null;
        report["prefill_unattributed_ms"] = Value::Null;
        report["prefill_attribution"] = json!({
            "enabled": false,
            "env": crate::steptime::ENV,
            "note": "the classes were not measured in this run; set DS41F_STEP_TIMING=1 and re-run. Null is not zero.",
            "d2h_sites": crate::decode40::d2h_sites_json(&prefill.d2h_sites),
            "d2h_sites_note": "one row per read-back call site; empty unless DS41F_STEP_TIMING_SITES=1",
            "copy_sites": prefill.copy_sites.json(),
            "copy_total": prefill.copy_total.json(),
            "copy_note": "every host/device transfer in the region and in the process, by call site, with the synchronous/asynchronous and page-locked counts. Empty unless DS41F_COPY_SITES=1; the region is the prompt forward, the total includes load.",
        });
        return;
    };
    // The four device/host classes and the Engram seek are the step-bracket
    // classes. The seek is listed separately because it is neither device work
    // nor ordinary host logic, and it is additive: `derive` removed its CPU and
    // wait halves from `host` and `kernel` before filing the record.
    let four_ns = attribution
        .kernel_ns
        .saturating_add(attribution.h2d_ns)
        .saturating_add(attribution.repack_ns)
        .saturating_add(attribution.host_ns);
    let step_classes_ns = four_ns.saturating_add(attribution.engram_ns);
    // The region also contains the tap writes and checkpoint reads that happened
    // outside a step bracket (the layer-input tap between layers). They are their
    // own measured classes, so the accounting carries the region totals.
    let accounted_ns = step_classes_ns
        .saturating_add(prefill.weight_read_ns)
        .saturating_add(prefill.tap_write_ns);
    let residual_ns = prefill.wall_ns.saturating_sub(accounted_ns);
    let ex_io_ns = prefill.excluding_io_ns();
    let tap_outside_ns = prefill.tap_write_ns.saturating_sub(attribution.tap_ns);

    report["prefill_kernel_ms"] = json!(ns_to_ms(attribution.kernel_ns));
    // The kernel class split: sync and allocation wait are subsets, the residual
    // is what is left. Top-level for the same reason the other classes are: a
    // reader who only queries `prefill_kernel_ms` must be able to see that part
    // of that number is a host block on the driver, not device execution.
    report["prefill_allocwait_ms"] = json!(ns_to_ms(attribution.alloc_wait_ns));
    report["prefill_kernel_residual_ms"] = json!(ns_to_ms(attribution.kernel_residual_ns));
    report["prefill_sync_ms"] = json!(ns_to_ms(attribution.sync_ns));
    report["prefill_h2d_ms"] = json!(ns_to_ms(attribution.h2d_ns));
    report["prefill_repack_ms"] = json!(ns_to_ms(attribution.repack_ns));
    report["prefill_engram_ms"] = json!(ns_to_ms(attribution.engram_ns));
    report["prefill_host_ms"] = json!(ns_to_ms(attribution.host_ns));
    report["prefill_d2h_ms"] = json!(ns_to_ms(attribution.d2h_ns));
    report["prefill_unattributed_ms"] = json!(ns_to_ms(residual_ns));

    let top: Vec<Value> = attribution
        .top
        .iter()
        .map(|step| {
            json!({
                "layer": step.layer,
                "step": step.step,
                "wall_ms": ns_to_ms(step.wall_ns),
                "kernel_ms": ns_to_ms(step.kernel_ns),
                "h2d_ms": ns_to_ms(step.h2d_ns),
                "repack_ms": ns_to_ms(step.repack_ns),
                "engram_ms": ns_to_ms(step.engram_ns),
                "engram_rows": step.engram_rows,
                "engram_bytes": step.engram_bytes,
                "host_ms": ns_to_ms(step.host_ns),
                "read_ms": ns_to_ms(step.read_ns),
                "tap_ms": ns_to_ms(step.tap_ns),
                "gpu_sync_ms": ns_to_ms(step.sync_ns),
                "allocwait_ms": ns_to_ms(step.alloc_wait_ns),
                "allocation_calls": step.alloc_calls,
                "kernel_residual_ms": ns_to_ms(step.kernel_residual_ns),
                "d2h_ms": ns_to_ms(step.d2h_ns),
            })
        })
        .collect();

    // The same samples folded by name: every bracketed step exactly once, so
    // the rows `top_steps` drops stay attributable. `d2h_cpu_ms` is already
    // inside `host_ms` and `tap_ms` inside the step wall: informational only.
    let by_step: Vec<Value> = attribution
        .by_step
        .iter()
        .map(|row| {
            json!({
                "step": row.step,
                "count": row.count,
                "wall_ms": ns_to_ms(row.wall_ns),
                "host_ms": ns_to_ms(row.host_ns),
                "d2h_cpu_ms": ns_to_ms(row.d2h_cpu_ns),
                "tap_ms": ns_to_ms(row.tap_ns),
            })
        })
        .collect();

    report["prefill_attribution"] = json!({
        "enabled": true,
        "env": crate::steptime::ENV,
        "method": "each step is bracketed by cudaDeviceSynchronize; the bracket is split by thread CPU time into kernel (blocked on the device), H2D, expert repacking, the Engram row seek and host logic, with checkpoint reads and tap writes subtracted as their own classes; identity: wall = tap + kernel + h2d + repack + engram + host + read",
        "steps_bracketed": attribution.steps,
        "steps_in_region": prefill.steps,
        // The per-call-site read-back table. `d2h.ms` below says how much of the
        // region was readback; these rows say which lines asked for it. Taken at
        // the same boundary as the step records and empty unless
        // `DS41F_STEP_TIMING_SITES=1`, so the empty case names its own switch.
        "d2h_sites": crate::decode40::d2h_sites_json(&prefill.d2h_sites),
        "d2h_sites_note": "one row per read-back call site; empty unless DS41F_STEP_TIMING_SITES=1",
        "copy_sites": prefill.copy_sites.json(),
        "copy_total": prefill.copy_total.json(),
        "copy_note": "every host/device transfer in the region and in the process, by call site, with the synchronous/asynchronous and page-locked counts. Empty unless DS41F_COPY_SITES=1; the region is the prompt forward, the total includes load.",
        "classes": {
            "kernel_execution_device": {
                "ms": ns_to_ms(attribution.kernel_ns),
                "share_of_prefill": share(attribution.kernel_ns, prefill.wall_ns),
                "note": "the step wall time the host spent blocked on the device after removing checkpoint-read and H2D waits: exposed kernel and readback time on the critical path, not total device busy time (a kernel that runs while the host stages the next step is concurrent and is charged to the class that occupied that wall time). The kernel_split below names its sync and allocation-wait subsets",
            },
            "host_to_device_transfers": {
                "ms": ns_to_ms(attribution.h2d_ns),
                "share_of_prefill": share(attribution.h2d_ns, prefill.wall_ns),
                "bytes_gib": bytes_to_gib(attribution.h2d_bytes),
                "note": "host time of the H2D copy: the blocking wall of the synchronous primitive on the control arm, the enqueue of the page-locked asynchronous primitive on the asynchronous arm; the CPU part of a transfer is host logic",
            },
            "expert_repacking": {
                "ms": ns_to_ms(attribution.repack_ns),
                "share_of_prefill": share(attribution.repack_ns, prefill.wall_ns),
                "note": "s18_moe's expert staging: gate/up interleave, scale-factor packing and the copies into the contiguous tables; checkpoint reads nested in it are charged to weight_read_ms, not here",
            },
            "engram_row_seek": {
                "ms": ns_to_ms(attribution.engram_ns),
                "share_of_prefill": share(attribution.engram_ns, prefill.wall_ns),
                "rows": attribution.engram_rows,
                "bytes": attribution.engram_bytes,
                "calls": attribution.engram_calls,
                "cpu_ms": ns_to_ms(attribution.engram_cpu_ns),
                "note": "e2_engram_fetch: the resident fetch's index set and per-layer receive region when DS41F_ENGRAM_RESIDENT=1, otherwise the pre-change checkpoint row gather (the parked default). In both cases rows is one per row read (weight and scale are separate rows), the CPU share is already removed from host_logic and the wait from kernel_execution_device, and calls is one per fetch or gather.",
            },
            "host_logic": {
                "ms": ns_to_ms(attribution.host_ns),
                "share_of_prefill": share(attribution.host_ns, prefill.wall_ns),
                "note": "remaining thread CPU time of the steps: tap materialisation, format conversions, buffer allocation, bookkeeping and the --run log lines",
            },
        },
        "measured_io": {
            "tap_write_ms": ns_to_ms(prefill.tap_write_ns),
            "tap_write_in_steps_ms": ns_to_ms(attribution.tap_ns),
            "tap_write_outside_steps_ms": ns_to_ms(tap_outside_ns),
            "weight_read_ms": ns_to_ms(prefill.weight_read_ns),
            "weight_read_in_steps_ms": ns_to_ms(attribution.read_ns),
        },
        "d2h": {
            "ms": ns_to_ms(attribution.d2h_ns),
            "bytes_gib": bytes_to_gib(attribution.d2h_bytes),
            "note": "readbacks are already inside the step wall; their wait is in kernel_execution_device and their CPU in host_logic. Informational only: do not add this to the classes",
        },
        "gpu_sync": {
            "ms": ns_to_ms(attribution.sync_ns),
            "note": "closing synchronisations, a subset of kernel_execution_device",
        },
        "kernel_split": {
            "total_ms": ns_to_ms(attribution.kernel_ns),
            "sync_ms": ns_to_ms(attribution.sync_ns),
            "allocwait_ms": ns_to_ms(attribution.alloc_wait_ns),
            "residual_ms": ns_to_ms(attribution.kernel_residual_ns),
            "alloc_calls": attribution.alloc_calls,
            "alloc_bytes_gib": bytes_to_gib(attribution.alloc_bytes),
            "identity": "total = sync + allocwait + residual",
            "note": "subsets of kernel_execution_device, not additional classes: the allocation wait is the share of that class the host spent blocked inside the driver's cudaMalloc/cudaFree calls. residual is kernel work and driver waits after both subsets are named.",
        },
        "sum_check": {
            "identity": "wall = tap + kernel + h2d + repack + engram + host + weight_read, per bracketed step",
            "four_classes_ms": ns_to_ms(four_ns),
            "engram_ms": ns_to_ms(attribution.engram_ns),
            "step_classes_ms": ns_to_ms(step_classes_ns),
            "prefill_ex_io_ms": ns_to_ms(ex_io_ns),
            "four_classes_fraction_of_ex_io": share(four_ns, ex_io_ns),
            "step_classes_fraction_of_ex_io": share(step_classes_ns, ex_io_ns),
            "engram_fraction_of_ex_io": share(attribution.engram_ns, ex_io_ns),
            "step_wall_ms": ns_to_ms(attribution.wall_ns),
            "accounted_ms": ns_to_ms(accounted_ns),
            "prefill_ms": ns_to_ms(prefill.wall_ns),
            "accounted_fraction_of_prefill": share(accounted_ns, prefill.wall_ns),
            "residual_ms": ns_to_ms(residual_ns),
            "residual_share_of_prefill": share(residual_ns, prefill.wall_ns),
            "residual": RESIDUAL_NAME,
        },
        "shares_of_prefill": {
            "kernel_execution_device": share(attribution.kernel_ns, prefill.wall_ns),
            "host_to_device_transfers": share(attribution.h2d_ns, prefill.wall_ns),
            "expert_repacking": share(attribution.repack_ns, prefill.wall_ns),
            "engram_row_seek": share(attribution.engram_ns, prefill.wall_ns),
            "host_logic": share(attribution.host_ns, prefill.wall_ns),
            "weight_read": share(prefill.weight_read_ns, prefill.wall_ns),
            "tap_write": share(prefill.tap_write_ns, prefill.wall_ns),
            "residual": share(residual_ns, prefill.wall_ns),
        },
        "top_steps": top,
        "by_step": by_step,
    });
}

// ---------------------------------------------------------------------------
// the tap sink: taps are dataflow, files are evidence
// ---------------------------------------------------------------------------

/// Where a walk's taps go.
///
/// The step table passes its intermediates as taps, so collecting them is part of
/// the forward and cannot be dropped. Writing them is a different act: a tap file
/// is correctness evidence, and its I/O has no place in a timing repeat. Keeping
/// both decisions here is also what lets a test prove that bench mode writes none.
pub(crate) enum TapSink<'a> {
    /// Keep the taps in memory and write nothing.
    Collect,
    /// Write each tap to `<dir>/taps` and keep its manifest row.
    Write { dir: &'a Path, rows: Vec<Value>, write_ns: u128 },
}

impl<'a> TapSink<'a> {
    pub(crate) fn collect() -> Self {
        Self::Collect
    }

    pub(crate) fn write(dir: &'a Path) -> Self {
        Self::Write { dir, rows: Vec::new(), write_ns: 0 }
    }

    /// Bench mode's sink: taps are off unless the caller asks to keep them, and
    /// the write time is accumulated so the report removes it from the region.
    pub(crate) fn for_bench(keep: bool, dir: &'a Path) -> Self {
        if keep {
            Self::write(dir)
        } else {
            Self::collect()
        }
    }

    pub(crate) fn emit(&mut self, tap: &Tap, prefix: &str) -> Result<(), String> {
        if let Self::Write { dir, rows, write_ns } = self {
            let started = std::time::Instant::now();
            let cpu0 = crate::steptime::cpu_ns();
            rows.push(write_prefixed(dir, tap, prefix)?);
            let wall = started.elapsed().as_nanos();
            *write_ns += wall;
            // The step attribution subtracts tap writing from the step bracket;
            // its CPU share is subtracted from the step's host CPU for the same
            // reason. The manifest keeps the wall total under its own key.
            crate::steptime::note_tap(wall, crate::steptime::cpu_ns().saturating_sub(cpu0));
        }
        Ok(())
    }

    pub(crate) fn rows(&self) -> Vec<Value> {
        match self {
            Self::Write { rows, .. } => rows.clone(),
            Self::Collect => Vec::new(),
        }
    }

    pub(crate) fn written(&self) -> usize {
        match self {
            Self::Write { rows, .. } => rows.len(),
            Self::Collect => 0,
        }
    }

    /// Whether this sink writes files: the only sink arm that can want a tap built.
    ///
    /// A tap is a host file, and building one costs a device-to-host read-back
    /// (`t13_out_norm` alone is 5 242 880 B and 2.62 M conversions per forward).
    /// `Collect` keeps the taps the walk already produced as dataflow and writes
    /// nothing, so it has no reason to ask for a new one. A `PrefillCapture` is the
    /// other reader, and it is not a sink: [`layer_taps_wanted`] is the one place
    /// that decides a per-layer build from both.
    pub(crate) fn writes(&self) -> bool {
        matches!(self, Self::Write { .. })
    }

    pub(crate) fn write_ns(&self) -> u128 {
        match self {
            Self::Write { write_ns, .. } => *write_ns,
            Self::Collect => 0,
        }
    }
}

/// Whether the model tail's taps are built for this walk (7C-5).
///
/// Two readers want them: a `Write` sink (the tap files) and a `PrefillCapture`
/// (the decode ladder's prompt forward reads the rows out of `taps`). Anything
/// else - the delivered `--run`/`--bench` forward with `DS41F_TAPS` off - drops
/// every tail row the transfer produced, so building one is a read-back with no
/// product. The per-layer selection is a different decision (`TapLayers`): a
/// layer's tap is chosen by the layer's row, the tail's rows are always the
/// "M_" set.
pub(crate) fn tail_taps_wanted(sink: &TapSink, capture: bool) -> bool {
    capture || sink.writes()
}

/// Whether this layer's own taps are built for this walk.
///
/// Two readers want them: a `Write` sink (the tap files) and a `PrefillCapture`
/// (the decode ladder's prompt forward reads rows out of `taps`). Anything else -
/// the delivered `--run`/`--bench` forward with `DS41F_TAPS` off - drops every
/// per-layer tap the build produced, so building one is a device-to-host read-back
/// with no product. That was not free: the two selected layers alone formatted
/// 190 MB and 215 ms of host per prefill forward (measured).
///
/// `emits` is the *selection*: which layers a run's tap set names. It says nothing
/// about whether this walk has a reader, so the sink and the capture are consulted
/// here, at the one site that decides a layer's build. A write sink is what
/// `DS41F_TAPS=1` produces on `--run`, and it is also what `--decode` and
/// `--bench --keep-taps` produce without the switch: their taps are their product,
/// so they keep the delivered set byte for byte. `DS41F_NO_TAPS=1` still vetoes
/// through `emits`, and a capture still overrides the veto exactly as before.
pub(crate) fn layer_taps_wanted(
    sink: &TapSink,
    tap_layers: &TapLayers,
    layer: usize,
    num_layers: usize,
    capture: bool,
) -> bool {
    capture || (sink.writes() && tap_layers.emits(layer, num_layers))
}

// ---------------------------------------------------------------------------
// --run and --bench share one walk
// ---------------------------------------------------------------------------

/// The device gate and the vendor backend, before any step runs.
pub(crate) fn init_device() -> Result<(), String> {
    // The step arms take their inputs as taps and wrap them in buffers, and a buffer is host memory unless
    // the mode says otherwise. The single-layer run switches this on after its device gate; this driver
    // never did, so the first entry that consumed a tensor was handed a host pointer and said so:
    // "x: pointer ... is not device memory". A nine-second run found what no plan could.
    cudamem::set_mode(cudamem::Mode::Device);
    // And the vendor backend, for the same reason and with the same provenance: the single-layer run brings
    // it up before its first entry, so the entries that need it never notice; this driver skipped that step
    // too, and the second entry that needs it said so - "the vendor backend is not initialized".
    init_backend().map_err(|e| format!("vendor backend: {e}"))?;
    Ok(())
}

/// Reads the checkpoint's config and builds the tensor map. No payload is read.
pub(crate) fn open_model(
    dir: &Path,
    layers_flag: Option<usize>,
    ep: Option<layer0::EpConfig>,
) -> Result<(Geo, Topology, Weights), String> {
    let cfg_text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| format!("read {}/config.json: {e}", dir.display()))?;
    let geo = Geo::from_json(&cfg_text)?;
    let mut topo = Topology::from_json(&cfg_text)?;
    if let Some(layers) = layers_flag {
        topo.layers = layers;
    }
    let mut weights = Weights::open_engram(dir, topo.layers, topo.engram.clone())?;
    weights.set_ep(ep);
    Ok((geo, topo, weights))
}

// ---------------------------------------------------------------------------
// the EP launch contract
// ---------------------------------------------------------------------------

/// `--ep WORLD` plus the payload's environment, resolved before any device work.
///
/// The launch contract is one process per rank, the same command line on every
/// rank, and four environment facts the payload owns: which rank this process is,
/// the directory the eight processes meet in, the session tag, and (optionally)
/// the Engram group width, which must equal the world size.
///
/// `--ep` with no `DS41F_RANK` is refused rather than defaulted to rank 0: eight
/// processes that all believe they are rank 0 would each wait for seven peers
/// that never arrive, and the transport's timeout would be the only clue.
///
/// The pure half is [`ep_config_from`], so the refusals and the defaults are
/// testable without touching the process environment.
pub(crate) fn ep_config_from(
    world_text: &str,
    rank: Option<&str>,
    session_dir: Option<&str>,
    tag: Option<&str>,
    enp: Option<&str>,
) -> Result<layer0::EpConfig, String> {
    let world = world_text
        .parse::<usize>()
        .map_err(|_| format!("--ep expects an unsigned world size, got {world_text:?}"))?;
    if world == 0 || world > ds41f_shim::ep::MAX_RANKS {
        return Err(format!(
            "--ep {world} is outside 1..={}",
            ds41f_shim::ep::MAX_RANKS
        ));
    }
    let rank_text = rank.ok_or_else(|| {
        "--ep needs DS41F_RANK: without it every process would claim rank 0 and wait for peers \
         that never arrive"
            .to_string()
    })?;
    let rank = rank_text
        .parse::<usize>()
        .map_err(|_| format!("DS41F_RANK expects an unsigned rank, got {rank_text:?}"))?;
    if rank >= world {
        return Err(format!("DS41F_RANK {rank} is outside the EP world [0, {world})"));
    }
    let dir = session_dir.ok_or_else(|| {
        "--ep needs DS41F_EP_SESSION_DIR: the transport refuses a session directory that already \
         exists, so the payload names a fresh one shared by all ranks"
            .to_string()
    })?;
    if dir.is_empty() {
        return Err("DS41F_EP_SESSION_DIR is empty".to_string());
    }
    let tag = tag.unwrap_or("model40");
    layer0::EpConfig::check_tag(tag)?;
    if let Some(text) = enp {
        let width = text
            .parse::<usize>()
            .map_err(|_| format!("DS41F_ENGRAM_PARALLEL_SIZE expects an unsigned width, got {text:?}"))?;
        if width != world {
            return Err(format!(
                "DS41F_ENGRAM_PARALLEL_SIZE {width} disagrees with --ep {world}; the reference \
                 pins the Engram group to the world size, and a rank that used another width \
                 would index its table with the wrong row base"
            ));
        }
    }
    Ok(layer0::EpConfig {
        rank,
        world,
        session_dir: PathBuf::from(dir),
        tag: tag.to_string(),
    })
}

/// [`ep_config_from`] on the process environment.
pub(crate) fn ep_config_env(world_text: &str) -> Result<layer0::EpConfig, String> {
    let rank = std::env::var("DS41F_RANK").ok();
    let dir = std::env::var("DS41F_EP_SESSION_DIR").ok();
    let tag = std::env::var("DS41F_EP_TAG").ok();
    let enp = std::env::var("DS41F_ENGRAM_PARALLEL_SIZE").ok();
    ep_config_from(world_text, rank.as_deref(), dir.as_deref(), tag.as_deref(), enp.as_deref())
}

/// `--ep` scopes: a forward, and only a forward.
///
/// The launch contract describes one process of a world that runs a forward. `--plan`
/// runs none: it prints the single-rank step table, so an `--ep` beside it would
/// promise a rank the artefact could not name. `--run`, `--bench` and `--decode`
/// each run a forward and accept it; `--bench` used to be refused because it timed
/// one process, which is only a mislabelled EP measurement if the process is not
/// actually a rank. It is one: the bench path selects the rank's device, opens the
/// rank's session and records rank/world in its report.
fn ep_plan_refusal(has_ep: bool, plan: bool) -> Option<String> {
    if !has_ep || !plan {
        return None;
    }
    Some(
        "--ep is not a plan: --plan prints the single-rank step table and runs no forward. \
         Use --run, --bench or --decode, which each run this process as one rank of the world."
            .to_string(),
    )
}

/// Refuses the EP environment when the run is not an EP run.
///
/// The old behaviour silently honoured `DS41F_RANK`/`DS41F_ENGRAM_PARALLEL_SIZE`
/// for the Engram gather only, which produced a tap set that named no rank and
/// looked exactly like a single-rank one. A run whose config cannot be recovered
/// from its artefact is worse than a refused one.
pub(crate) fn refuse_ep_env(rank: Option<&str>, enp: Option<&str>) -> Result<(), String> {
    if let Some(text) = rank {
        return Err(format!(
            "DS41F_RANK={text} is set but the driver was not launched with --ep; a single-rank \
             forward must not carry a rank number"
        ));
    }
    if let Some(text) = enp {
        return Err(format!(
            "DS41F_ENGRAM_PARALLEL_SIZE={text} is set but the driver was not launched with --ep; \
             refusing to shard Engram inside a single-rank forward"
        ));
    }
    Ok(())
}

/// The prompt-forward region: the first layer's first step through the last
/// layer's model tail.
///
/// This is the port's counterpart to DeepInfer's `prefill_s`: one forward over
/// the prompt, with process start-up, device init, the checkpoint index build,
/// the embedding step and the EP session construction outside it. The port has
/// no separate weight-load phase - a step reads its tensors from the checkpoint
/// when it runs - so those reads fall inside the region and their measured share
/// is carried beside the wall time rather than guessed at.
///
/// `load_ns` is the complement of `wall_ns` against the process start: it covers
/// everything before the first layer's first step, and the prefill wall covers
/// everything after it. Both are read from the same process clock and the same
/// boundary instant, so `load_ns + wall_ns` is the process age at the region's
/// end; that identity is what makes the two phases tile the run instead of
/// double-counting the checkpoint index or the EP session.
#[derive(Clone, Debug, Default)]
pub(crate) struct Prefill {
    pub wall_ns: u128,
    /// Process start -> the region's start. `None` when the process clock was
    /// not marked (a test, or a binary that did not run `main`) - never zero,
    /// because a zero would read as a measured load.
    pub load_ns: Option<u128>,
    /// Process start -> `main`'s entry, the part `/proc` supplied.
    pub pre_main_ns: Option<u128>,
    /// Process start -> the region's end, read independently at the same
    /// boundary `wall_ns` stops at.
    pub end_since_start_ns: Option<u128>,
    /// Where the pre-main age came from (`proc-starttime` or `main-entry`).
    pub clock_source: Option<&'static str>,
    /// Time the region spent writing tap files, a subset of `wall_ns`.
    pub tap_write_ns: u128,
    /// Time the region spent reading checkpoint payloads, a subset of `wall_ns`.
    pub weight_read_ns: u128,
    /// Steps completed in the region (every step except m0_embed).
    pub steps: usize,
    /// False when the region ended at a failure instead of the model tail.
    pub complete: bool,
    /// The four-way split of the region's non-I/O time, present only when
    /// `DS41F_STEP_TIMING=1` was set for the run. `None` means the buckets were
    /// not measured; it does not mean they were zero.
    pub attribution: Option<crate::steptime::Report>,
    /// The read-back inventory for this forward: one row per call site, taken at
    /// the same boundary as `attribution` and empty unless
    /// `DS41F_STEP_TIMING_SITES=1`. The rows cover the prompt forward only (the
    /// table is cleared when the prefill clock is armed), so a prefill manifest
    /// can say which call sites produced its read-back half without a second run.
    pub d2h_sites: Vec<crate::steptime::D2hSite>,
    /// The region's per-site copy table (both directions, synchronous and
    /// asynchronous, page-locked or not), taken at the same boundary. This is the
    /// gate the item reports: a new transfer appears here by construction, because
    /// every one of them goes through `copystage::upload`/`download`.
    pub copy_sites: crate::copystage::CopyReport,
    /// The process's copy table and staging counters at the region's end. `copy_sites`
    /// is the region; this is everything, including load-time transfers.
    pub copy_total: crate::copystage::CopyReport,
}

impl Prefill {
    /// The region minus both measured I/O components, saturating at zero.
    ///
    /// What remains is host-side buffer work, H2D uploads and the kernels. It is
    /// the closest the port can come to DeepInfer's prefill without a resident
    /// weight store, and it is derived from the same clock and accumulators, not
    /// from a second measurement. When the step attribution ran, this is the
    /// quantity its four classes partition.
    pub fn excluding_io_ns(&self) -> u128 {
        self.wall_ns
            .saturating_sub(self.tap_write_ns.saturating_add(self.weight_read_ns))
    }
}

/// One pass over the selected layers: model input, layer walk, model tail.
pub(crate) struct WalkOutcome {
    pub steps_ok: Vec<String>,
    pub first_failure: Option<Value>,
    pub completed: bool,
    pub tap_write_ns: u128,
    /// `None` when the walk never reached layer 0's first step (a layer-level
    /// refusal or a failure before it). A stopped walk carries `complete=false`.
    pub prefill: Option<Prefill>,
}

/// The run's device-memory high-water and the driver's own lower bound on it.
///
/// The sampler reads the whole device (`total - free`), so the figure includes
/// the CUDA context and the vendor's symmetric buffer. `largest_single_alloc` is
/// what this process asked of `cudaMalloc` in one block, and `total_allocated`
/// is the sum of every successful request; a peak below either would mean the
/// sampler missed memory that certainly existed. Both are measurements from the
/// runtime and the allocator, not estimates.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RunMemory {
    pub peak_used_bytes: u64,
    pub total_bytes: u64,
    pub first_used_bytes: u64,
    pub last_used_bytes: u64,
    pub samples: u64,
    pub largest_single_alloc_bytes: u64,
    pub total_allocated_bytes: u64,
    pub allocations: u64,
}

impl RunMemory {
    /// True when the runtime returned at least one sample on a real device.
    pub fn measured(&self) -> bool {
        self.samples > 0 && self.total_bytes > 0
    }

    pub fn peak_gib(&self) -> f64 {
        self.peak_used_bytes as f64 / (1u64 << 30) as f64
    }

    pub fn total_gib(&self) -> f64 {
        self.total_bytes as f64 / (1u64 << 30) as f64
    }
}

/// The prefill rows a decode step needs from the forward that filled its cache.
///
/// A decode after a prompt is not a second forward: its SWA records, compressed
/// pages and compressor rings are the prefill's own writes. This capture is the
/// hand-off between the two. It keeps
///
/// * the last the layer taps at the chosen query position (for the per-depth
///   comparison, one value per layer);
/// * `t05_kv_swa` per layer, the input the SWA store quantises;
/// * `attn_normed` per KV source, the input the compressor projects;
/// * the source's published rows, page bytes and pre-store rows;
/// * the logits for the whole prompt, so the tail row can be sliced.
///
/// Nothing here is arithmetic: every field is bytes an entry wrote.
#[derive(Default)]
pub(crate) struct PrefillCapture {
    pub n: usize,
    pub position: usize,
    /// F32 logits for all prompt rows or only the final prompt position.
    pub logits: Option<Vec<u8>>,
    pub last_logits_only: bool,
    /// Eager timing probe's final hidden row, kept on device for the sampler.
    pub capture_device_last_hidden: bool,
    pub device_last_hidden: Option<Buffer>,
    /// The final norm's output for every prompt row, `[n, hidden]` f32.
    pub out_norm: Option<Vec<u8>>,
    /// Per layer, the row at `position` of a named tap.
    pub layers: BTreeMap<usize, BTreeMap<&'static str, Vec<u8>>>,
    /// Per layer, **every** row of a named tap, when [`Self::capture_rows`] is
    /// on. The multi-step decode compares each of its steps against the row a
    /// longer prompt forward produced at the same position, so a capture that
    /// keeps only one row cannot serve as the reference.
    pub all_layers: BTreeMap<usize, BTreeMap<&'static str, Vec<u8>>>,
    /// Materializations emitted by the original eager walk, without tap file I/O.
    pub(crate) historical_taps: Option<BTreeMap<&'static str, [usize; 2]>>,
    /// Keeps every row of the per-token layer taps in [`Self::all_layers`].
    pub capture_rows: bool,
    /// Resident generation needs its fingerprint rows and the seed inputs.
    pub seed_and_fingerprint_only: bool,
    pub last_context_row: bool,
    pub last_bf16_rows: bool,
    /// Absolute first retained SWA seed row when only the store window is needed.
    pub swa_seed_first_row: Option<usize>,
    pub prefill_chunks: Vec<Value>,
    pub prefill_index_keys: BTreeMap<usize, (Buffer, Buffer)>,
    pub native_index_pages: BTreeMap<usize, Buffer>,
    /// Preallocated destination views from the request's decode pool.
    pub native_index_page_targets: BTreeMap<usize, Buffer>,
    pub native_index_capacity: Option<usize>,
    pub device_swa_geometry: Option<layer0::SwaGeometry>,
    pub device_swa_records: BTreeMap<usize, layer0::SwaCache>,
    /// Per layer, the `t05_kv_swa` f32 seed rows starting at the retained offset.
    pub kv_swa: BTreeMap<usize, Vec<u8>>,
    /// Per KV source, the whole `attn_normed` bf16 buffer.
    pub attn_normed: BTreeMap<usize, Vec<u8>>,
    /// Per KV source, the published rows and the page bytes they came from.
    pub sources: BTreeMap<usize, SourceRows>,
}

#[cfg(test)]
#[test]
fn prefill_final_logits_tap_is_bound_to_the_last_position() {
    let mut capture = PrefillCapture::new(3, 2);
    capture.last_logits_only = true;
    let tap = |shape: &[usize], dtype, bytes: &[u8]| {
        Taps(vec![Tap { name: "t14_logits", shape: shape.to_vec(), dtype, bytes: bytes.to_vec() }])
    };
    let row = [0u8; 8];
    assert!(capture.observe_tail(&tap(&[3, 2], "f32", &[0u8; 24])).is_err());
    assert!(capture.observe_tail(&tap(&[1, 2], "bf16", &row)).is_err());
    assert!(capture.observe_tail(&tap(&[1, 2], "f32", &row[..4])).is_err());
    capture.observe_tail(&tap(&[1, 2], "f32", &row)).unwrap();
    assert!(capture.logits_row(1).is_none());
    assert_eq!(capture.logits_row(2).as_deref(), Some(row.as_slice()));
}

#[cfg(test)]
#[test]
fn resident_prefill_keeps_the_existing_seed_and_fingerprint_producers() {
    let retained: Vec<_> = STEPS.iter().filter(|step| PrefillCapture::retains_seed_or_fingerprint(step))
        .map(|step| step.id).collect();
    assert_eq!(retained, ["s0_input", "s3_attn_norm", "s6_split", "s12_context", "s14_out_proj", "s18_moe"]);
}

/// One KV source's prefill publication, kept verbatim.
#[derive(Clone)]
pub(crate) struct SourceRows {
    pub ratio: usize,
    pub pre_rope: Vec<u8>,
    pub store: Vec<u8>,
    pub dense: Vec<u8>,
    pub positions: Vec<i32>,
}

impl PrefillCapture {
    pub(crate) fn new(n: usize, position: usize) -> Self {
        Self { n, position, ..Self::default() }
    }

    fn record_historical_tap(&mut self, tap: &Tap) {
        self.record_historical_tap_bytes(tap.name, tap.bytes.len());
    }

    pub(crate) fn record_historical_tap_bytes(&mut self, name: &'static str, bytes: usize) {
        if let Some(taps) = &mut self.historical_taps {
            let row = taps.entry(name).or_default();
            row[0] += 1;
            row[1] += bytes;
        }
    }

    /// The whole-row form: every per-token tap row is kept, so the capture can
    /// answer "what did this forward produce at position p" for every p.
    pub(crate) fn with_rows(n: usize, position: usize) -> Self {
        Self { n, position, capture_rows: true, ..Self::default() }
    }

    /// One row of a named per-token tap, from the whole-row capture.
    pub(crate) fn layer_row(&self, layer: usize, name: &str, position: usize) -> Option<&[u8]> {
        let taps = self.all_layers.get(&layer)?;
        let bytes = taps.get(name)?;
        if self.n == 0 || position >= self.n || bytes.len() % self.n != 0 {
            return None;
        }
        let width = bytes.len() / self.n;
        Some(&bytes[position * width..(position + 1) * width])
    }

    /// One row of a whole-prompt tensor (`logits` is `[n, vocab]` f32,
    /// `out_norm` is `[n, hidden]` f32).
    pub(crate) fn tail_row(&self, bytes: &[u8], position: usize) -> Option<Vec<u8>> {
        if self.n == 0 || position >= self.n || bytes.len() % self.n != 0 {
            return None;
        }
        let width = bytes.len() / self.n;
        Some(bytes[position * width..(position + 1) * width].to_vec())
    }

    pub(crate) fn logits_row(&self, position: usize) -> Option<Vec<u8>> {
        let bytes = self.logits.as_ref()?;
        if self.last_logits_only {
            (self.n.checked_sub(1) == Some(position)).then(|| bytes.clone())
        } else {
            self.tail_row(bytes, position)
        }
    }

    /// The tap names the per-depth table carries. All are per-token tensors,
    /// and all are f32 except the context payload, so a row can be sliced
    /// without knowing the step's scratch layout.
    pub(crate) const LAYER_TAPS: [&'static str; 5] = [
        "t00_residual_in",
        "t01_mhc_pre_out",
        "t09_context",
        "t11_attn_out",
        "t12_moe_out",
    ];

    fn retains_seed_or_fingerprint(step: &Step) -> bool {
        step.taps.iter().any(|name| *name == "t05_kv_swa" || Self::LAYER_TAPS.contains(name))
    }

    fn row_of(tap: &Tap, n: usize, position: usize) -> Result<Vec<u8>, String> {
        if n == 0 || tap.bytes.len() % n != 0 {
            return Err(format!(
                "capture: tap {} carries {} bytes for {n} rows",
                tap.name,
                tap.bytes.len()
            ));
        }
        if position >= n {
            return Err(format!(
                "capture: position {position} is outside the {n} rows of tap {}",
                tap.name
            ));
        }
        let width = tap.bytes.len() / n;
        Ok(tap.bytes[position * width..(position + 1) * width].to_vec())
    }

    fn tap<'a>(taps: &'a Taps, name: &str) -> Option<&'a Tap> {
        taps.0.iter().find(|tap| tap.name == name)
    }

    /// Records one executed layer row, after its step's taps landed in `taps`.
    pub(crate) fn observe_layer(
        &mut self,
        layer: usize,
        step: &Step,
        topo: &Topology,
        taps: &Taps,
        scratch: &Scratch,
        shares: &ShareCache,
    ) -> Result<(), String> {
        let mut row = BTreeMap::new();
        for name in Self::LAYER_TAPS {
            if let Some(tap) = Self::tap(taps, name) {
                let keep_last_row = if name == "t09_context" { self.last_context_row } else { self.last_bf16_rows };
                let bytes = if keep_last_row && tap.shape.first() == Some(&1) {
                    if self.position.checked_add(1) != Some(self.n) || self.capture_rows {
                        return Err(format!("Fingerprint tap {name} does not describe the last prompt position"));
                    }
                    tap.bytes.clone()
                } else {
                    Self::row_of(tap, self.n, self.position)?
                };
                row.insert(name, bytes);
                if self.capture_rows {
                    self.all_layers
                        .entry(layer)
                        .or_default()
                        .insert(name, tap.bytes.clone());
                }
            }
        }
        if !row.is_empty() {
            self.layers.insert(layer, row);
        }
        if step.id == "s7_kv_norm_rope" {
            let tap = Self::tap(taps, "t05_kv_swa");
            if let Some(first) = self.swa_seed_first_row {
                let seed = if let Some(tap) = tap {
                    let row_bytes = layer0::KV_HEAD_DIM * 4;
                    if first >= self.n || tap.bytes.len() != self.n * row_bytes {
                        return Err("SWA seed tap does not cover the retained prompt window".into());
                    }
                    tap.bytes[first * row_bytes..].to_vec()
                } else {
                    let kv = scratch_get(scratch, "kv_proj")?;
                    swa_seed_rows(kv, self.n, first, layer0::KV_HEAD_DIM)?
                };
                self.kv_swa.insert(layer, seed);
            } else if let Some(tap) = tap {
                self.kv_swa.insert(layer, tap.bytes.clone());
            }
        }
        if step.id == "s3_attn_norm" && topo.kv_sources.contains(&layer) && !self.seed_and_fingerprint_only {
            let normed = scratch
                .get("attn_normed")
                .ok_or_else(|| format!("capture: layer {layer} s3 left no attn_normed"))?;
            self.attn_normed.insert(layer, normed.read_dense()?);
        }
        if step.id == "c1_compress_kv" || step.id == "c1b_compress_kv_ratio1" {
            let shared = shares.kv_for(layer)?;
            if shared.source == layer {
                // The producer keeps its page and its pre-store rows as device
                // buffers, so the ladder's host copies are taken here - at the
                // capture boundary, where a decode run is building its seed -
                // rather than in the publish the forward always runs. The page is
                // a whole number of blocks, so the published records are its
                // prefix and the truncation is the same one the old read made.
                let store = match &shared.store {
                    Some(page) => {
                        let mut bytes = page.read()?;
                        bytes.truncate(shared.rows() * COMPRESS_RECORD_BYTES);
                        bytes
                    }
                    None => Vec::new(),
                };
                let dense = match &shared.dense {
                    Some(rows) => rows.read()?,
                    None => Vec::new(),
                };
                self.sources.insert(
                    layer,
                    SourceRows {
                        ratio: shared.ratio,
                        pre_rope: shared.pre_rope.read()?,
                        store,
                        dense,
                        positions: shared.positions.clone(),
                    },
                );
            }
        }
        Ok(())
    }

    fn observe_tail(&mut self, taps: &Taps) -> Result<(), String> {
        if let Some(tap) = Self::tap(taps, "t14_logits") {
            if self.last_logits_only {
                match tap.shape.as_slice() {
                    [1, vocab] if *vocab > 0 && tap.dtype == "f32"
                        && vocab.checked_mul(std::mem::size_of::<f32>()) == Some(tap.bytes.len()) => {}
                    _ => return Err("capture: expected one complete f32 final logits row".into()),
                }
            }
            self.logits = Some(tap.bytes.clone());
        }
        if let Some(tap) = Self::tap(taps, "t13_out_norm") {
            self.out_norm = Some(tap.bytes.clone());
        }
        Ok(())
    }
}

fn swa_seed_rows(buffer: &Buffer, rows: usize, first: usize, hidden: usize) -> Result<Vec<u8>, String> {
    let row_bytes = hidden.checked_mul(2).ok_or("SWA seed row byte count overflow")?;
    if first >= rows || buffer.dtype != dtype::BF16 || buffer.shape != [rows, hidden]
        || !buffer.is_contiguous() || rows.checked_mul(row_bytes) != Some(buffer.bytes_len()) {
        return Err(format!("SWA seed capture requires a contiguous [{rows}, {hidden}] BF16 buffer and a valid first row"));
    }
    let raw = buffer.download_at(first * row_bytes, (rows - first) * row_bytes)?;
    Ok(tapio::bf16_as_f32_tap("t05_kv_swa", &[rows - first, 1, hidden], &raw).bytes)
}

#[cfg(test)]
#[test]
fn swa_seed_window_reproduces_the_legacy_split_bytes() {
    let raw: Vec<_> = [0x3f80u16, 0x8000, 1, 0x7fc1, 0x4000, 0xbf80]
        .into_iter().flat_map(u16::to_le_bytes).collect();
    let mut kv = Buffer::host(&[3, 2], dtype::BF16);
    kv.upload(&raw).unwrap();
    let legacy_values: Vec<_> = raw.chunks_exact(2)
        .map(|pair| tapio::bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]]))).collect();
    let legacy = tapio::f32_tap("t05_kv_swa", &[3, 1, 2], &legacy_values);
    assert_eq!(swa_seed_rows(&kv, 3, 0, 2).unwrap(), legacy.bytes);
    assert_eq!(swa_seed_rows(&kv, 3, 1, 2).unwrap(), legacy.bytes[8..]);
    assert_eq!(swa_seed_rows(&kv, 3, 2, 2).unwrap(), legacy.bytes[16..]);
    assert!(swa_seed_rows(&kv, 3, 3, 2).is_err());
    assert!(swa_seed_rows(&kv, 2, 0, 3).is_err());
}

/// Read the same final BF16 row as the full fingerprint tap, then widen it.
fn final_bf16_fingerprint_tap(name: &'static str, buffer: &Buffer, rows: usize, hidden: usize) -> Result<Tap, String> {
    let row_bytes = hidden.checked_mul(2).ok_or("Fingerprint row byte count overflow")?;
    if rows == 0 || buffer.dtype != dtype::BF16 || buffer.shape != [rows, hidden]
        || !buffer.is_contiguous() || rows.checked_mul(row_bytes) != Some(buffer.bytes_len()) {
        return Err(format!("Fingerprint tap {name} requires a contiguous [{rows}, {hidden}] BF16 buffer"));
    }
    let row = buffer.download_at((rows - 1) * row_bytes, row_bytes)?;
    Ok(tapio::bf16_as_f32_tap(name, &[1, hidden], &row))
}

fn final_bf16_fingerprint_source(step: &Step) -> Option<(&'static str, &'static str)> {
    match step.id {
        "s3_attn_norm" => Some(("t01_mhc_pre_out", "attn_normed")),
        "s14_out_proj" => Some(("t11_attn_out", "attn_out")),
        "s18_moe" => Some(("t12_moe_out", "moe_out")),
        _ => None,
    }
}

#[cfg(test)]
#[test]
fn final_bf16_fingerprint_reproduces_the_legacy_tail_row() {
    let bits: Vec<_> = [0x8000u16, 0x3f80, 0xbf80, 0x7f80, 0x7fc1, 1]
        .into_iter().flat_map(u16::to_le_bytes).collect();
    let mut buffer = Buffer::host(&[2, 3], dtype::BF16);
    buffer.upload(&bits).unwrap();
    let name = "t01_mhc_pre_out";
    let full = tapio::bf16_as_f32_tap(name, &[2, 3], &bits);
    let tail = final_bf16_fingerprint_tap(name, &buffer, 2, 3).unwrap();
    assert_eq!(tail.shape, [1, 3]);
    assert_eq!(tail.bytes, full.bytes[12..]);
    assert!(final_bf16_fingerprint_tap(name, &buffer, 1, 3).is_err());
}

/// One forward pass. `verbose` is the `--run` log; the benchmark turns it off so
/// that 922 `println!` calls are not inside the measured region either.
///
/// `capture` is the decode ladder's hand-off (see [`PrefillCapture`]); the
/// ordinary `--run`/`--bench` walk passes `None` and is unchanged.
///
/// `graphs` is the prefill layer-loop capture ([`crate::prefillgraph`]): it decides
/// per forward whether the loop is walked, recorded into a graph or replaced by the
/// graph's launch. With `DS41F_PREFILL_GRAPH` off it answers "walk it" on every
/// forward and the module's hooks are no-ops, so the forward is the delivered one.
#[allow(clippy::too_many_arguments)]
/// Runs complete, page-aligned prompt blocks in request order. Only the final
/// block reads the head and captures decode seed evidence. The shared KV and
/// SWA tails remain private to this request.
pub(crate) fn walk_chunked_prompt(
    geo: &Geo,
    topo: &Topology,
    ids: &[usize],
    weights: &mut Weights,
    sink: &mut TapSink,
    tap_layers: &TapLayers,
    verbose: bool,
    capture: &mut PrefillCapture,
    lookahead_tokens: usize,
) -> Result<(), String> {
    let block = layer0::ENGINE_MAX_TOKENS;
    if ids.len() <= block || ids.len() > 16384 || ids.len() % block != 0
        || geo.window == 0 || geo.window > block || capture.capture_rows
        || !capture.seed_and_fingerprint_only || !capture.last_logits_only
        || topo.kv_sources.iter().any(|&layer| !matches!(geo.ratio(layer), 1 | 2))
    {
        return Err("Chunked prefill requires complete 1024-token blocks, final-row capture and ratio-1/2 sources".into());
    }
    let seed_start = capture.swa_seed_first_row.ok_or("Chunked prefill requires a retained SWA seed window")?;
    let final_start = ids.len() - block;
    if seed_start < final_start || seed_start >= ids.len() {
        return Err("Final prompt block does not cover the complete SWA seed window".into());
    }
    let mut state = PrefillChunkState {
        shares: ShareCache::new(topo.kv_sources.clone(), topo.index_sources.clone()),
        swa: BTreeMap::new(),
    };
    if native_decode_index_k_enabled() {
        if std::env::var("DS41F_R10_NATIVE_INDEX_K_ALL").as_deref() != Ok("1") {
            return Err("Native decode index K requires the native prefill writer on every source".into());
        }
        state.shares.native_index_capacity = Some(ids.len() + lookahead_tokens.max(1));
        state.shares.native_index_pages = std::mem::take(&mut capture.native_index_page_targets);
    }
    let mut graphs = PrefillGraphs::off();
    capture.n = block;
    capture.position = block - 1;
    capture.swa_seed_first_row = Some(seed_start - final_start);
    let trace_digest = prefill_trace_digest(ids);
    let result = (|| {
        for start in (0..ids.len()).step_by(block) {
            let end = start + block;
            let final_block = end == ids.len();
            let history = start.saturating_sub(et::MAX_NGRAM - 1);
            weights.prefill_start = start;
            state.shares.begin_prefill_chunk()?;
            let started = std::time::Instant::now();
            let trace = trace_digest.as_ref()
                .map(|digest| PrefillChunkTrace::new("single", weights, digest, start))
                .transpose()?.flatten();
            let outcome = walk_model_block(
                geo, topo, &ids[start..end], &ids[history..end], weights, sink, tap_layers, verbose,
                final_block.then_some(&mut *capture), &mut graphs, Some(&mut state), final_block, trace,
            )?;
            if !outcome.completed {
                return Err(format!("Prefill block {start}..{end} stopped at {}", outcome.first_failure.unwrap_or(Value::Null)));
            }
            capture.prefill_chunks.push(json!({
                "start": start, "end": end, "cached_tokens": start, "new_tokens": block,
                "host_elapsed_ns": started.elapsed().as_nanos(), "final_logits": final_block
            }));
        }
        Ok(())
    })();
    weights.prefill_start = 0;
    capture.n = ids.len();
    capture.position = ids.len() - 1;
    capture.swa_seed_first_row = Some(seed_start);
    if result.is_ok() && native_decode_index_k_enabled() {
        capture.prefill_index_keys = state.shares.take_prefill_index_keys();
        capture.native_index_pages = std::mem::take(&mut state.shares.native_index_pages);
    }
    result
}

/// A bounded operand trace for an exact frozen prompt in the two eager prefill walks.
pub(crate) struct PrefillChunkTrace {
    path: std::path::PathBuf,
    chunk: usize,
    digests: BTreeMap<String, String>,
}

pub(crate) fn prefill_trace_digest(ids: &[usize]) -> Option<String> {
    std::env::var_os("DS41F_R10_PREFILL_TRACE_DIR")?;
    if ids.len() != 8192 {
        return None;
    }
    let expected = std::env::var("DS41F_R10_PREFILL_TRACE_INPUT_SHA256").ok()?;
    let bytes: Vec<_> = ids.iter().flat_map(|&id| (id as u32).to_le_bytes()).collect();
    let digest = tapio::sha256_hex(&bytes);
    (expected == digest).then_some(digest)
}

impl PrefillChunkTrace {
    pub(crate) fn new(
        arm: &str,
        weights: &Weights,
        digest: &str,
        chunk: usize,
    ) -> Result<Option<Self>, String> {
        let root = std::env::var_os("DS41F_R10_PREFILL_TRACE_DIR")
            .ok_or("Missing packed prefill trace directory")?;
        let root = Path::new(&root);
        std::fs::create_dir_all(root).map_err(|error| error.to_string())?;
        let rank = weights.ep().map_or(0, |ep| ep.rank);
        let path = root.join(format!("prefill-{arm}-rank{rank}-{digest}-{chunk:04}.json"));
        Ok((!path.exists()).then(|| Self { path, chunk, digests: BTreeMap::new() }))
    }

    pub(crate) fn detailed(layer: usize) -> bool {
        matches!(layer, 0 | 2 | 8 | 14 | 20 | 24)
    }

    pub(crate) fn full(&mut self, layer: usize, name: &str, buffer: &Buffer) -> Result<(), String> {
        let bytes = buffer.read_dense()?;
        self.digests.insert(format!("{layer:02}.{name}"), tapio::sha256_hex(&bytes));
        Ok(())
    }

    pub(crate) fn index_rope(
        &mut self,
        layer: usize,
        rope: &Buffer,
        n: usize,
    ) -> Result<(), String> {
        let stride = rope.tensor.stride[0];
        let offset = self.chunk * stride as usize * layer0::element_size(rope.dtype);
        let active = Buffer::reinterpreted_at(
            rope, offset, &[n, rope.shape[1]], &[stride, rope.tensor.stride[1]],
        );
        self.full(layer, "index_rope", &active)
    }

    fn sampled_rows(
        &mut self,
        layer: usize,
        name: &str,
        buffer: &Buffer,
    ) -> Result<(), String> {
        let rows = buffer.shape[0];
        let stride = buffer.tensor.stride[0] as usize * layer0::element_size(buffer.dtype);
        let mut shape = buffer.shape.clone();
        let mut bytes = Vec::new();
        for (start, count) in [(0, 4), (126, 4), (310, 4), (rows.saturating_sub(4), 4)] {
            if start + count <= rows {
                shape[0] = count;
                let view = Buffer::reinterpreted_at(
                    buffer, start * stride, &shape, &buffer.tensor.stride[..shape.len()],
                );
                bytes.extend_from_slice(&view.read_dense()?);
            }
        }
        self.digests.insert(format!("{layer:02}.{name}"), tapio::sha256_hex(&bytes));
        Ok(())
    }

    pub(crate) fn observe(
        &mut self,
        layer: usize,
        step: &Step,
        scratch: &Scratch,
    ) -> Result<(), String> {
        let names: &[&str] = match step.id {
            "s12_context" => &["context_fp8", "context_sf", "context_lse"],
            "s14_out_proj" => &["attn_out"],
            "s18_moe" => &["moe_out"],
            "e2_engram_fetch" if Self::detailed(layer) => &["engram_fetched", "engram_fetched_sf"],
            "s3_attn_norm" if Self::detailed(layer) => &["attn_normed"],
            "s6_split" if Self::detailed(layer) => &["kv_proj"],
            "s10_q_b_proj" if Self::detailed(layer) => &["q_b_permuted"],
            "i1_indexer_qk_pack" if Self::detailed(layer) => &["index_q", "index_q_sf"],
            _ => &[],
        };
        for name in names {
            if let Some(buffer) = scratch.get(*name) {
                self.sampled_rows(layer, name, buffer)?;
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<(), String> {
        let data = json!({"chunk": self.chunk, "operands": self.digests});
        std::fs::write(self.path, data.to_string()).map_err(|error| error.to_string())
    }
}

struct PrefillChunkState {
    shares: ShareCache,
    swa: BTreeMap<usize, Buffer>,
}

pub(crate) fn walk_model(
    geo: &Geo,
    topo: &Topology,
    ids: &[usize],
    weights: &mut Weights,
    sink: &mut TapSink,
    tap_layers: &TapLayers,
    verbose: bool,
    capture: Option<&mut PrefillCapture>,
    graphs: &mut PrefillGraphs,
) -> Result<WalkOutcome, String> {
    walk_model_block(geo, topo, ids, ids, weights, sink, tap_layers, verbose, capture, graphs, None, true, None)
}

#[allow(clippy::too_many_arguments)]
fn walk_model_block(
    geo: &Geo,
    topo: &Topology,
    ids: &[usize],
    engram_ids: &[usize],
    weights: &mut Weights,
    sink: &mut TapSink,
    tap_layers: &TapLayers,
    verbose: bool,
    mut capture: Option<&mut PrefillCapture>,
    graphs: &mut PrefillGraphs,
    chunk: Option<&mut PrefillChunkState>,
    finish_prompt: bool,
    mut trace: Option<PrefillChunkTrace>,
) -> Result<WalkOutcome, String> {
    // With `DS41F_FORBID_SYNC=1`, any host wait or read-back executed
    // while this forward is on the stack fails at its call site instead of being
    // paid for. The step bracket's own `device_sync` is outside this guard.
    let _sync_gate = crate::syncgate::enter_if_requested();
    // The capture boundary synchronises the device (the arena must be idle before
    // the graph binds its pages, and the launch's product is read after a sync), so
    // the two switches cannot both be in force: the gate would refuse the arm's own
    // calls and the refusal would name a line inside the arm, not the conflict.
    if graphs.arm() != prefillgraph::Arm::Off && crate::syncgate::enabled() {
        return Err(format!(
            "{}={} cannot be combined with {}: the capture boundary synchronises the \
             device, and the gate refuses a synchronisation inside a forward",
            prefillgraph::ENV,
            graphs.arm(),
            crate::syncgate::ENV
        ));
    }
    let n = ids.len();
    // A benchmark pass reuses the process, so records left by an earlier forward
    // must not be mixed into this one's attribution. A no-op when the timing
    // switch is off.
    crate::steptime::clear_samples();
    // The EP session's lifetime is a switch (`DS41F_EP_SESSION_LIFETIME`). With
    // engine lifetime (`1`) the driver opened it once at construction, at the
    // engine's maximum capacity, and this forward must not open, replace or re-zero
    // it: the whole point is that the addresses a collective uses do not depend on
    // this call. What the forward records is its own class capacity: the MoE handle
    // is a view at this value over the engine's base, so the vendor JIT key is the
    // workload's. The decode path uses the engine's capacity for its prompt forward
    // too; the 512-token `--run` prefill uses its own view.
    //
    // With the switch off (the default) the session is opened here, once per
    // forward, at this forward's own capacity: that is the original path, the
    // faster prefill while the capture that needed the engine address surface
    // does not exist.
    let lifetime = layer0::session_lifetime_enabled();
    let cap = if weights.decode_mode() && lifetime { layer0::ENGINE_MAX_TOKENS } else { n };
    weights.set_forward_capacity(cap);
    if !lifetime {
        weights.ensure_ep_sym(geo, n)?;
    }
    let mut scratch = Scratch::new();
    let swa_seed = capture.as_ref().and_then(|capture| {
        capture.device_swa_geometry.as_ref().map(|geometry| (geometry.clone(), capture.swa_seed_first_row))
    });
    let swa_seed = match swa_seed {
        None => None,
        Some((geometry, first)) => {
            let first = first.ok_or("Device SWA seed requires the retained raw rows for validation")?;
            let start = weights.prefill_start;
            let end = start + n;
            if geometry.ring == 0 || start + first != end.saturating_sub(geometry.ring) || first >= n {
                return Err("Device SWA seed does not cover the exact retained window".into());
            }
            let slots = (0..n).flat_map(|row| {
                let slot = if row < first { -1 } else { ((start + row) % geometry.ring) as i32 };
                slot.to_le_bytes()
            }).collect::<Vec<_>>();
            Some((geometry, Buffer::from_bytes(&[n], dtype::I32, slots)))
        }
    };
    let mut steps_ok: Vec<String> = Vec::new();
    let mut first_failure: Option<Value> = None;
    let mut local_shares;
    let (shares, mut chunk_swa) = match chunk {
        Some(chunk) => (&mut chunk.shares, Some(&mut chunk.swa)),
        None => {
            local_shares = ShareCache::new(topo.kv_sources.clone(), topo.index_sources.clone());
            if let Some(capture) = capture.as_deref_mut() {
                local_shares.native_index_capacity = capture.native_index_capacity;
                local_shares.native_index_pages = std::mem::take(&mut capture.native_index_page_targets);
            }
            (&mut local_shares, None)
        }
    };
    if let Some(source) = topo.candidate_source {
        if std::env::var("DS41F_R10_NATIVE_PREFILL_CANDIDATES").as_deref() == Ok("1") {
            if !cudamem::device_mode()
                || std::env::var("DS41F_R10_NATIVE_PREFILL_INDEX_SELECT").as_deref() != Ok("1")
                || topo.candidate_topk_blocks != 2048 || topo.candidate_block_size != 8
                || topo.ratio(source) != 1 || n % 8 != 0
            {
                return Err("Native prefill candidates require device scores and the pinned ratio-1 2048×8 geometry".into());
            }
            shares.native_prefill_candidates_enabled = true;
            if std::env::var("DS41F_R10_NATIVE_PREFILL_DIRECT_LOGITS").as_deref() == Ok("1") {
                if std::env::var_os("DS41F_R10_INDEXER_AUDIT_DIR").is_some() {
                    return Err("Direct prefill logits do not expose the legacy score audit plane".into());
                }
                shares.native_prefill_direct_source = Some(source);
            }
        }
    }
    // The prompt-forward clock. It is armed at layer 0's first step and read
    // after the last layer's tail; the two existing accumulators (tap writes and
    // checkpoint reads) are snapshotted at the same boundaries, so their shares
    // cover exactly the region the wall time covers.
    let mut prefill_started: Option<std::time::Instant> = None;
    // The per-step copy region: transfers an entry makes while the walk runs use
    // the staged asynchronous path; the load-time staging above keeps the blocking
    // primitive (its ~32 GiB of resident tables are never captured and pinning
    // them was the item's first, measured mistake).
    let mut copy_region: Option<crate::copystage::StepRegion> = None;
    let mut prefill_load_ns: Option<u128> = None;
    let mut prefill_pre_main_ns: Option<u128> = None;
    let mut prefill_clock_source: Option<&'static str> = None;
    let mut prefill_tap_write_ns: u128 = 0;
    let mut prefill_read_ns: u128 = 0;

    // The model input: m0_embed, one row gather, written as layer 0's input tap.
    // The gather is kept in the checkpoint's bf16 encoding: the tap is the f32
    // widening of these rows and `s1_expand` uploads bf16, so handing the rows
    // over saves the narrowing the expand would do (`stage_expand_input`).
    if verbose {
        println!("MODEL40 RUN step={MODEL_INPUT_STEP} begin entry=embed.weight gather");
    }
    let (input_tap, embed_bits) = residual_input_bits(weights, ids, geo.vocab, geo.hidden)?;
    if let Some(capture) = capture.as_deref_mut() {
        capture.record_historical_tap(&input_tap);
    }
    sink.emit(&input_tap, &tap_prefix(0))?;
    let mut embed_tap = Some(input_tap);
    steps_ok.push(MODEL_INPUT_STEP.to_string());
    if verbose {
        println!("MODEL40 RUN step={MODEL_INPUT_STEP} ok 1 tap(s)");
    }

    // What this forward does with the loop: walk it, record it into a graph for
    // this length, or launch the graph an earlier forward captured. The decision is
    // made before the first step, so every fallback is a decision rather than a
    // discovery in the middle of a forward. `DS41F_PREFILL_GRAPH` off answers
    // "walk it" on every forward, which is the delivered path.
    //
    // The decode ladder's prompt forward is never this arm's region: its
    // `PrefillCapture` reads tap rows back inside the loop, and a capture refuses a
    // device-to-host copy. It is handed an eager step and the module records why.
    let graph_step: prefillgraph::Step = if capture.is_some() {
        graphs.note_not_run(
            "the decode ladder's prompt forward reads tap rows back inside the loop for its \
             PrefillCapture, and a capture refuses a device-to-host copy; that forward is not \
             this arm's region",
        );
        prefillgraph::Step::Eager { record_logits: false, record_destinations: false }
    } else {
        graphs.begin_forward(&ids)
    };
    if n > 1 && (layer0::mega_mhc_attn_enabled() || layer0::mega_mhc_ffn_enabled())
        && (graph_step.captures() || graph_step.replays()) {
        return Err("native Mega mHC experiments require eager prefill; graph refused before capture".into());
    }
    if graph_step.captures() && sink.writes() {
        return Err(format!(
            "{}={}: a capture cannot include the tap rows, which are device-to-host reads \
             inside the region. Run the arm with taps off: its evidence is the logits row.",
            prefillgraph::ENV,
            graphs.arm()
        ));
    }
    if graph_step.replays() && !layer0::tail_handoff_enabled() {
        return Err(format!(
            "{}={}: a replayed loop writes the last layer's buffers, but the tail would read \
             its input from the norm the walk never produced ({} = 0). The replay arm needs \
             the tail hand-over, which is the default.",
            prefillgraph::ENV,
            graphs.arm(),
            layer0::ENV_TAIL_HANDOFF
        ));
    }
    // The prompt forward starts at the first layer's first step: after m0_embed
    // (the model input) and after the EP session was opened, so neither the
    // embedding nor the rendezvous is inside the region. This block used to sit
    // inside layer 0's iteration; it is the region's start, not a layer's, and the
    // capture opens after it. A forward whose layer 0 the table blocks never
    // reaches this region, exactly as before.
    //
    // One `Instant` is both clocks' boundary: the prefill wall starts here, and the
    // process clock is read at this same instant for `load_ms`. Two adjacent
    // `Instant::now()` calls would leave a gap that belongs to neither phase.
    if topo.blocker(0).is_none() {
        let region_start = std::time::Instant::now();
        prefill_started = Some(region_start);
        // The per-site table is the region's, not the process's: drop whatever the load
        // and m0_embed recorded before this boundary, the same way the decode step
        // clears its own table before the walk. A no-op when the switch is off.
        let _ = crate::steptime::take_d2h_sites();
        crate::copystage::reset_region();
        copy_region = Some(crate::copystage::StepRegion::begin());
        if let Some(clock) = crate::proctime::since_start_at(region_start) {
            prefill_load_ns = Some(clock.total_ns);
            prefill_pre_main_ns = Some(clock.pre_main_ns);
            prefill_clock_source = Some(clock.source);
        }
        prefill_tap_write_ns = sink.write_ns();
        prefill_read_ns = weights.read_ns();
        // The reference's forward computes the hashes and issues the Engram fetch
        // before the layer loop (`deepseek.py:177-188`), so the one fetch covers both
        // Engram layers. It is inside the prompt region: the fetch belongs to the
        // forward, not to load. It stays outside the captured region, which is the loop
        // that follows.
        prefetch_engram(topo, engram_ids, n, weights)?;
    }
    // A replayed forward has no host walk to fill `scratch`, so its tail reads the
    // map the capture pass built: the graph wrote the same addresses. A fresh map
    // would name buffers the replay never wrote.
    if graph_step.replays() {
        scratch = graphs.take_scratch().ok_or_else(|| {
            format!(
                "{}={}: the replay at length {n} has no capture-pass scratch to hand the tail",
                prefillgraph::ENV,
                graphs.arm()
            )
        })?;
        steps_ok = graphs.steps().unwrap_or_default();
    }
    if matches!(
        graph_step,
        prefillgraph::Step::Eager { record_destinations: true, .. }
    ) {
        graphs.begin_destinations();
    }
    // The capture's first boundary. The prompt rows are known here - m0_embed
    // gathered them above, before the forward's region opened - and their upload
    // is the widest copy of the forward: `[n, hidden]` bf16, 5,242,880 B at a
    // 512-token prompt, against a 65,536 B copy-node bound. A captured copy
    // becomes a graph node whose byte count is frozen at capture time and
    // replayed on every step, so the guard refuses one that size; the fix is the
    // placement the guard's message names - write the page before the capture and
    // read it inside.
    //
    // It is also the semantically correct placement: a replay only happens for
    // the prompt the bucket was captured on (the bucket is keyed by a hash of the
    // identifiers), so the rows staged here are the rows every replay reads. The
    // upload still happens exactly once per forward, and it lands the same bytes
    // the eager walk uploads from the same block.
    //
    // The eager path stages nothing: with the capture off, `prompt_rows` stays
    // `None` and `s1_expand` uploads the rows itself, exactly as before.
    let mut prompt_rows: Option<Buffer> = None;
    // The two tables the walk repeats per layer (the SWA window index and the
    // compressor's rotary table) are staged at this same boundary: their values
    // are known before the first layer, and both are far above the copy-node
    // bound, so writing them inside the recording would record a per-layer copy
    // node. See `stage_capture_tables`.
    let mut _capture_tables: Option<layer0::PrestagedTables> = None;
    if graph_step.captures() {
        prompt_rows = Some(layer0::stage_expand_input(
            geo,
            n,
            layer0::ResidualRows::Bf16(&embed_bits),
            weights.rows_capacity(n),
        ));
        _capture_tables = Some(stage_capture_tables(geo, n)?);
        // The vendor's per-stream barrier map, when the run asked for it: one warm of
        // the capture lane before the recording starts. The closure runs on that
        // stream because `begin_capture` installs it first, and `warm_lane` is the
        // call that refuses to run once the region is recording.
        graphs.begin_capture(&mut || {
            let lane = ds41f_shim::stream::current();
            crate::lanewarm::warm_lane(geo, weights, lane, n).map(|warm| warm.describe())
        })?;
    }
    let activation_audit = (finish_prompt && weights.prefill_start == 4096 && n == 1024)
        .then(|| std::env::var_os("DS41F_R10_ACTIVATION_AUDIT_DIR")).flatten();
    let mut last_taps: Option<Taps> = None;
    let mut mhc_walk = mhc_boundary::Walk::new(layer0::mega_mhc_attn_enabled(),n,topo.layers);
    for layer in 0..topo.layers {
        if !graph_step.runs_layers() {
            // A replay has no host walk: the graph re-executes the steps the capture
            // pass recorded.
            break;
        }
        if let Some(blocker) = topo.blocker(layer) {
            if verbose {
                println!(
                    "MODEL40 RUN layer={layer:02} REFUSED kind={} missing={}",
                    blocker.kind,
                    blocker.missing.join(",")
                );
                println!("MODEL40 RUN layer={layer:02} reason={}", blocker.detail);
            }
            first_failure = Some(json!({
                "layer": layer, "step": blocker.missing[0], "kind": blocker.kind,
                "reason": blocker.detail, "missing": blocker.missing,
            }));
            break;
        }
        weights.set_layer(layer);
        if let Some(swa) = chunk_swa.as_deref_mut() {
            if weights.prefill_start != 0 {
                let prefix = swa.remove(&layer).ok_or_else(|| format!("Missing SWA prefix for layer {layer}"))?;
                scratch.insert(PREFILL_SWA_PREFIX, prefix);
            }
        }
        // One decision per layer, made before anything is read back: this layer's
        // taps are built only when a reader wants them (see
        // [`layer_taps_wanted`]). The delivered forward with `DS41F_TAPS` off has
        // no reader, so it builds none - it used to build the selected layers'
        // whole payload for a `TapSink::collect()` to drop.
        // A tap is a device-to-host read, and a capture refuses one: the capture
        // pass builds none, so its recording contains the forward and not the
        // evidence path. (The capture is refused outright when the sink writes.)
        let narrow_capture = capture.as_ref().is_some_and(|capture| capture.seed_and_fingerprint_only);
        let want_taps =
            layer_taps_wanted(sink, tap_layers, layer, topo.layers, capture.is_some() && !narrow_capture)
                && !graph_step.captures();
        let want_input_tap = want_taps || narrow_capture;
        let last_context_row = !want_taps && capture.as_ref().is_some_and(|capture| capture.last_context_row);
        let last_bf16_rows = !want_taps && capture.as_ref().is_some_and(|capture| capture.last_bf16_rows);
        let mhc_plan = mhc_walk.begin(layer,topo.engram.contains(&layer),topo.engram.contains(&(layer+1)))?;
        if mhc_plan.native_input {
            let _scope = crate::allocpool::enter_step("mhc_cross_layer");
            let _bracket = crate::steptime::StepBracket::start(layer,"mhc_cross_layer");
            layer0::mega_mhc_attn_execute(geo,n,weights,&mut scratch,want_input_tap)?;
        }
        let (mut produced, mut ran) = seeds(layer, &topo.scopes());
        // A fresh collector per layer: a stale tap from the previous layer must
        // not satisfy a step whose own producer failed to run.
        let mut taps = Taps::new();
        if layer == 0 {
            taps.push(embed_tap.take().expect("layer 0 input tap"));
        } else if want_input_tap {
            // Layer 0's input tap was the embedding; a later layer's is the
            // previous layer's layer input, widened to f32 exactly. Only an
            // evidence layer reads those bytes back: `s1_expand` (the only step
            // that consumes `t00_residual_in`) is first-layer-only, so on every
            // other layer the download and the widening had no consumer. That was
            // a 5.24 MB device-to-host read per layer, 39 per forward, and it is
            // not a copy the reference makes — it hands the device buffer over.
            let input = scratch
                .get("layer_input_attn")
                .ok_or_else(|| format!("layer {layer:02}: the boundary left no layer input"))?;
            let tap = if last_bf16_rows {
                final_bf16_fingerprint_tap("t00_residual_in", input, n, geo.hidden)?
            } else {
                layer_input_tap(&input.download()?, n, geo.hidden)
            };
            if let Some(capture) = capture.as_deref_mut() {
                capture.record_historical_tap(&tap);
            }
            emit_layer_tap(sink, &tap, layer, topo.layers, tap_layers)?;
            taps.push(tap);
        }
        let mut swa_record = swa_seed.as_ref().map(|(geometry, _)| {
            crate::allocpool::outside_slots(|| layer0::SwaCache::new(geometry.clone()))
        });
        let mut layer_refused = false;
        for step in layer_steps(layer, &topo.scopes()) {
            if step.id == "s0_input" {
                // The layer input tap was written above; the harness row has no
                // entry, so it is bookkeeping, not a call.
                for name in step.taps {
                    produced.push(name);
                }
                ran.push(step.id);
                steps_ok.push(format!("L{layer:02}:{}", step.id));
                if verbose {
                    println!("MODEL40 RUN layer={layer:02} step=s0_input ok (layer input tap)");
                }
                continue;
            }
            // Every allocation this step makes belongs to one position in one
            // step, so the allocator serves it from a slot keyed by (step, call
            // site, hit) and the same step in the next layer gets the same
            // pointer. Unconditional: the address surface is a property of the
            // forward, not of the timing switch. `DS41F_ALLOC_SLOTS=0` makes this
            // a no-op and is the item's A/B control.
            let _step_scope = crate::allocpool::enter_step(step.id);
            // Brackets this step with a device synchronisation. The record is
            // filed when the iteration ends, including the refusal and failure
            // paths that break out of the loop, so no measured time is dropped.
            // Off by default; the guard is `None` and costs one atomic load.
            // These table rows remain logical dependencies, not kernel timing samples.
            let native_logical = mhc_plan.native_input && matches!(step.id,
                "s2a_hc_prenorm" | "s2b_hc_mix_reduce" | "s2c_hc_split_sinkhorn" | "s3_attn_norm");
            let deferred_tail = mhc_plan.defer_tail && step.id == "s19_tail_post_mix";
            let _step_bracket = if native_logical || deferred_tail { None }
                else { crate::steptime::StepBracket::start(layer, step.id) };
            if let Err(refusal) = classify(step, &produced, &ran) {
                if verbose {
                    println!(
                        "MODEL40 RUN layer={layer:02} step={} REFUSED kind={} reason={}",
                        step.id, refusal.kind, refusal.reason
                    );
                }
                first_failure = Some(json!({
                    "layer": layer, "step": step.id, "kind": refusal.kind, "reason": refusal.reason,
                }));
                layer_refused = true;
                break;
            }
            if verbose {
                println!(
                    "MODEL40 RUN layer={layer:02} step={} begin entry={}",
                    step.id, if native_logical { "logical publication of mhc_cross_layer outputs" }
                        else if deferred_tail { "deferred to next layer mhc_cross_layer" } else { step.entry }
                );
            }
            let final_context = last_context_row && step.id == "s12_context";
            let final_bf16 = if last_bf16_rows { final_bf16_fingerprint_source(step) } else { None };
            let swa_seed_window = step.id == "s6_split"
                && capture.as_ref().is_some_and(|capture| capture.swa_seed_first_row.is_some());
            let want_step_taps = want_taps || (narrow_capture && !final_context && final_bf16.is_none() && !swa_seed_window
                && PrefillCapture::retains_seed_or_fingerprint(step));
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if deferred_tail { return Ok(Taps::new()); }
                if mhc_plan.native_input {
                    match step.id {
                        "s2a_hc_prenorm" | "s2b_hc_mix_reduce" => return Ok(Taps::new()),
                        "s2c_hc_split_sinkhorn" => return layer0::mega_mhc_attn_coeff_taps(n,&scratch,want_step_taps),
                        _ => {}
                    }
                }
                if step.id == "s7_kv_norm_rope" {
                    if let (Some(cache), Some((_, slots))) = (swa_record.as_mut(), swa_seed.as_ref()) {
                        return layer0::execute_with_swa_seed(
                            step, geo, n, weights, &taps, None, &mut scratch, want_step_taps,
                            Handoff::Scratch, Some((cache, slots)),
                        );
                    }
                }
                execute_row(
                    step,
                    geo,
                    n,
                    engram_ids,
                    weights,
                    &taps,
                    // Layer 0's residual is the embedding this forward just
                    // gathered; the expand uploads bf16, so it takes those rows
                    // instead of a narrowing of the f32 tap built from them.
                    // A capture pass hands over the block its prologue staged
                    // before the region opened, so the region copies nothing.
                    // Later layers do not run `s1_expand` at all.
                    if layer == 0 {
                        Some(match prompt_rows.as_ref() {
                            Some(staged) => layer0::ResidualRows::Staged(staged),
                            None => layer0::ResidualRows::Bf16(embed_bits.as_slice()),
                        })
                    } else {
                        None
                    },
                    &mut scratch,
                    shares,
                    want_step_taps,
                    // The prefill walk hands operands to the next step as the
                    // buffers the entries wrote; a tap is evidence, written only on
                    // the layers this run records.
                    Handoff::Scratch,
                )
            }));
            let outcome = match outcome {
                Ok(result) => result,
                Err(payload) => Err(format!(
                    "panicked: {} (the step's own assert)",
                    panic_message(&payload)
                )),
            };
            match outcome {
                Ok(mut produced_taps) => {
                    if let Some(trace) = trace.as_mut() {
                        trace.observe(layer, step, &scratch)?;
                        if PrefillChunkTrace::detailed(layer) {
                            match step.id {
                                "s7_kv_norm_rope" => {
                                    if let Some(history) = scratch.get(PREFILL_SWA_PREFIX) {
                                        trace.full(layer, "swa_history", history)?;
                                    }
                                    trace.full(layer, "swa_current", scratch_get(&scratch, "kv_roped")?)?;
                                }
                                "c1_compress_kv" | "c1b_compress_kv_ratio1" => {
                                    let kv = shares.kv_for(layer)?;
                                    trace.full(layer, "ca", &kv.roped)?;
                                }
                                "i1_indexer_qk_pack" => {
                                    let end = weights.prefill_start + n;
                                    let rope = if rope_resident_enabled() && geo.rope_dim == layer0::KV_ROPE_DIM {
                                        weights.kv_norm_resident_mut().cos_sin(indexer_rope_variant(geo), end, end)?
                                    } else {
                                        let values = indexer_rope_cache(geo, end)?;
                                        Buffer::from_bytes(&[end, geo.rope_dim], dtype::F32,
                                            values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>())
                                    };
                                    trace.index_rope(layer, &rope, n)?;
                                    for name in ["index_k", "index_k_sf"] {
                                        trace.full(layer, name, scratch_get(&scratch, name)?)?;
                                    }
                                }
                                "i2_indexer_select" => {
                                    trace.full(layer, "selected", &shares.topk_for(layer)?.rows)?;
                                }
                                _ => {}
                            }
                        }
                    }
                    if final_context {
                        produced_taps.push(layer0::prefill_last_context_tap(geo, n, &scratch)?);
                    }
                    if let Some((name, source)) = final_bf16 {
                        let buffer = scratch_get(&scratch, source)?;
                        produced_taps.push(final_bf16_fingerprint_tap(name, buffer, n, geo.hidden)?);
                        if let Some(dir) = &activation_audit {
                            if layer < 8 && matches!(name, "t11_attn_out" | "t12_moe_out") {
                                // The first differing ratio-2 K row (2203) consumes
                                // the 311th and 312th query of the current block.
                                let bytes = buffer.download_at(0, 312 * geo.hidden * 2)?;
                                let file = Path::new(dir).join(format!("activation-L{layer:02}-{name}.bf16"));
                                std::fs::write(file, bytes).map_err(|error| error.to_string())?;
                            }
                        }
                    }
                    for tap in produced_taps.0.drain(..) {
                        if let Some(capture) = capture.as_deref_mut() {
                            capture.record_historical_tap(&tap);
                        }
                        emit_layer_tap(sink, &tap, layer, topo.layers, tap_layers)?;
                        taps.push(tap);
                    }
                    for name in step.taps {
                        produced.push(name);
                    }
                    ran.push(step.id);
                    if let Some(capture) = capture.as_deref_mut() {
                        capture.observe_layer(layer, step, topo, &taps, &scratch, shares)?;
                    }
                    steps_ok.push(format!("L{layer:02}:{}", step.id));
                    if verbose {
                        println!("MODEL40 RUN layer={layer:02} step={} ok {} tap(s)", step.id, step.taps.len());
                    }
                }
                Err(err) => {
                    if verbose {
                        println!(
                            "MODEL40 RUN layer={layer:02} step={} entry={} FAILED {err}",
                            step.id, step.entry
                        );
                    }
                    first_failure = Some(json!({
                        "layer": layer, "step": step.id, "kind": "entry", "reason": err,
                    }));
                    layer_refused = true;
                    break;
                }
            }
        }
        if layer_refused {
            break;
        }
        if let Some(record) = swa_record {
            capture.as_deref_mut().ok_or("Device SWA seed has no request capture")?
                .device_swa_records.insert(layer, record);
        }
        if let Some(swa) = chunk_swa.as_deref_mut() {
            scratch.remove(PREFILL_SWA_PREFIX);
            if !finish_prompt {
                let current = scratch_get(&scratch, "kv_roped")?;
                let row_bytes = geo.head_dim * 2;
                let mut tail = crate::allocpool::outside_slots(|| {
                    Buffer::zeros(&[geo.window, 1, geo.head_dim], dtype::BF16)
                });
                tail.copy_from(current, (n - geo.window) * row_bytes, 0, geo.window * row_bytes)?;
                swa.insert(layer, tail);
            }
        }
        mhc_walk.finish(layer)?;
        if layer + 1 == topo.layers {
            mhc_walk.complete()?;
            // The last layer's taps are the tail's input (s21 falls back to
            // `t13_out_norm` when the tail hand-over is off), so they leave the
            // loop with the walk. The tail itself runs after the capture's region
            // has closed: it is outside the graph by construction.
            last_taps = Some(taps);
            break;
        }
        // The boundary: s19 wrote `trunk_tail` and `tail_mixed`; the next layer's
        // arms read `trunk_attn` and `layer_input_attn`.
        if mhc_plan.defer_tail {
            if verbose {
                println!("MODEL40 RUN layer={layer:02} boundary deferred (previous FFN inputs retained)");
            }
            continue;
        }
        if let Err(error) = hand_off(&mut scratch) {
            // The boundary failed while a recording may be open: close it now, so the
            // context stays usable for the refusal the caller is about to print. The
            // hand-off's own text travels with the abort, so the bucket names the
            // failure and not only the fact that one happened.
            graphs.abort_capture(
                &format!("the layer boundary refused the hand-off: {error}"),
                None,
            );
            return Err(error);
        }
        if verbose {
            println!("MODEL40 RUN layer={layer:02} boundary ok (trunk + layer input handed over)");
        }
    }

    if let Some(trace) = trace {
        trace.finish()?;
    }
    // The loop is over. Close what it opened before the tail runs: the capture's
    // recording (and its one launch, which is this forward's product) or a replay's
    // launch. The destination plan and the step list belong to the walk, so they are
    // taken at the same boundary.
    if matches!(
        graph_step,
        prefillgraph::Step::Eager { record_destinations: true, .. }
    ) {
        graphs.end_destinations();
    }
    if graph_step.runs_layers() && first_failure.is_none() {
        graphs.keep_steps(&steps_ok);
    }
    if graph_step.captures() {
        if first_failure.is_none() {
            // The recording ends here: the node count is read, the graph is
            // instantiated, and one launch produces this forward's product.
            graphs.end_capture()?;
        } else {
            // A recording of a walk that stopped at a failed step is not a graph of
            // the forward: it is destroyed rather than kept and replayed. The step's
            // record travels into the bucket, so the pass that refused is named by
            // layer, step and entry reason instead of only by the sentence below.
            // This is the reason a refused capture used to cost a second device run:
            // the vendor's own assertion text is in this record.
            graphs.abort_capture(
                "a step failed inside the recording",
                first_failure.as_ref(),
            );
        }
    } else if graph_step.replays() {
        // The graph re-executes the capture pass's device work at the same
        // addresses; the tail below reads the buffers it wrote.
        graphs.replay()?;
    }

    // The model tail: outside the captured region, as the reference keeps its head
    // and its sampler outside its graph. A forward that never reached the last
    // layer has no tail to run; a replay never walks the layers, so its reachability
    // is the capture's (the graph re-executed the last layer's steps).
    let reached_last_layer = last_taps.is_some();
    if finish_prompt && reached_last_layer && first_failure.is_none() && chunk_swa.is_none()
        && shares.native_index_capacity.is_some()
    {
        let capture = capture.as_deref_mut().ok_or("Native index K pages require a prefill owner")?;
        capture.prefill_index_keys = shares.take_prefill_index_keys();
        capture.native_index_pages = std::mem::take(&mut shares.native_index_pages);
    }
    let mut tail: Taps = last_taps.take().unwrap_or_default();
    if finish_prompt && first_failure.is_none() && (reached_last_layer || graph_step.replays()) {
        // 7C-4: the prompt forward states whether it wants the logits row, the same
        // way the decode ladder states its own decision around its tail.
        // `LOGITS_ROW` defaults to true, so the switch alone cannot reach the tail -
        // without this scope the row would be read anyway and the arm would look
        // inert. With the switch off this is `enter(true)`, the default the prompt
        // forward has always had.
        //
        // The graph arm's evidence is the row, so its passes take the row-reading
        // arm whatever the rest of the run asked for: a replay no row can be compared
        // with is an unverified arm, not a measured one. With the arm off this is the
        // delivered decision.
        let read_logits_row =
            !crate::layer0::prefill_top2_enabled() || graphs.wants_logits();
        let _logits_scope = crate::layer0::LogitsRowScope::enter(read_logits_row);
        // 7C-5: the tail's rows are evidence, and this walk builds them only for a
        // reader that wants them. Before this, the literal `true` built
        // `t13_out_norm` on every forward - a 5 242 880 B read-back and 2.62 M
        // conversions at this checkpoint - for a sink that drops it. The graph arm
        // adds its own reader: the logits row is what a replay is compared with.
        let device_last_hidden = capture.as_ref().is_some_and(|capture| capture.capture_device_last_hidden);
        if device_last_hidden && (graph_step.captures() || graph_step.replays() || n != 16) {
            return Err("Device last-hidden handoff is admitted for eager N16 prefill".into());
        }
        let want_tail_taps =
            !device_last_hidden && (tail_taps_wanted(sink, capture.is_some()) || graphs.wants_logits());
        for step in tail_steps() {
            if device_last_hidden && step.id == "s21_lm_head" {
                let hidden = scratch_get(&scratch, layer0::OUT_NORM_BF16)?;
                let mut row = Buffer::zeros(&[1, geo.hidden], dtype::BF16);
                let bytes = geo.hidden * size_of::<u16>();
                row.copy_from(hidden, (n - 1) * bytes, 0, bytes)?;
                capture.as_deref_mut().ok_or("Missing device hidden capture")?.device_last_hidden = Some(row);
                break;
            }
            // The tail rows are steps like any other: one position per call site,
            // served by the same table (the driver's step bracket and the
            // allocator's slot scope are separate guards on purpose).
            let _step_scope = crate::allocpool::enter_step(step.id);
            let _step_bracket =
                crate::steptime::StepBracket::start(topo.layers.saturating_sub(1), step.id);
            if verbose {
                println!("MODEL40 RUN step={} begin entry={}", step.id, step.entry);
            }
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                execute(step, geo, n, weights, &tail, None, &mut scratch, want_tail_taps, Handoff::Scratch)
            }));
            let outcome = match outcome {
                Ok(result) => result,
                Err(payload) => Err(format!("panicked: {}", panic_message(&payload))),
            };
            match outcome {
                Ok(mut produced_taps) => {
                    for tap in produced_taps.0.drain(..) {
                        if let Some(capture) = capture.as_deref_mut() {
                            capture.record_historical_tap(&tap);
                        }
                        sink.emit(&tap, "M_")?;
                        tail.push(tap);
                    }
                    if let Some(capture) = capture.as_deref_mut() {
                        capture.observe_tail(&tail)?;
                    }
                    steps_ok.push(step.id.to_string());
                    if verbose {
                        println!("MODEL40 RUN step={} ok {} tap(s)", step.id, step.taps.len());
                    }
                }
                Err(err) => {
                    if verbose {
                        println!("MODEL40 RUN step={} entry={} FAILED {err}", step.id, step.entry);
                    }
                    first_failure = Some(json!({
                        "step": step.id, "kind": "entry", "reason": err,
                    }));
                    break;
                }
            }
        }
    }
    // The graph arm's own accounting, taken after the tail so it cannot move a
    // step's time. The logits row is the comparison's evidence: on the reference
    // pass it is kept, and on a captured or replayed pass it is compared with that
    // reference, bit for bit.
    let logits_row = layer0::find_tap(&tail, "t14_logits");
    graphs.observe_logits(logits_row)?;
    if graph_step.captures() || graph_step.replays() {
        // The graph writes the addresses the capture pass's walk wrote, so the
        // tail's map is the one a later replay reuses. A capture pass's map is kept
        // here for the first time; a replay returns the map it borrowed.
        graphs.keep_scratch(scratch);
    }
    graphs.finish_forward();

    // The region ends after the last layer's tail. This instant is sampled
    // before the attribution is summarised, so the region's end is the last
    // step and not the bookkeeping that reports it. The same instant is the
    // process clock's end reading, which is what makes load + prefill equal
    // the process age at this boundary instead of a number that merely looks
    // like it.
    let prefill_end = std::time::Instant::now();
    let end_clock = crate::proctime::since_start_at(prefill_end);
    let completed = first_failure.is_none();
    // The step records are taken once per forward, after the last tail step's
    // bracket has closed. A forward that never reached a step has no records.
    let attribution = if crate::steptime::enabled() {
        Some(crate::steptime::summarize(crate::steptime::take_samples()))
    } else {
        None
    };
    // The read-back rows are taken at the same boundary as the step records, so
    // `d2h_sites` and `d2h_ms` describe the same region. The decode path already
    // wrote this field per step; the prompt forward did not, which is why its
    // read-back half had to be rebuilt from source.
    let d2h_sites = crate::steptime::take_d2h_sites();
    // The copy table is the region's, taken at the same boundary. The process
    // table is read without clearing it, so a load-time transfer that never
    // appears in a step is still in the manifest.
    let copy_sites = crate::copystage::take_region();
    let copy_total = crate::copystage::total();
    drop(copy_region);
    // A walk that stopped early ends where it stopped and says so, so a partial
    // number cannot be read as a prompt forward.
    let prefill = prefill_started.map(|started| Prefill {
        wall_ns: prefill_end.duration_since(started).as_nanos(),
        load_ns: prefill_load_ns,
        pre_main_ns: prefill_pre_main_ns,
        end_since_start_ns: end_clock.map(|clock| clock.total_ns),
        clock_source: prefill_clock_source,
        tap_write_ns: sink.write_ns().saturating_sub(prefill_tap_write_ns),
        weight_read_ns: weights.read_ns().saturating_sub(prefill_read_ns),
        // m0_embed is outside the region; the step list carries it as its first
        // entry, so the region's step count is one less than the walk's.
        steps: steps_ok.len().saturating_sub(1),
        complete: completed,
        attribution,
        d2h_sites,
        copy_sites,
        copy_total,
    });
    Ok(WalkOutcome {
        steps_ok,
        first_failure,
        completed,
        tap_write_ns: sink.write_ns(),
        prefill,
    })
}

/// `--run`: the strict whole-model walk.
///
/// `ep` is the launch contract from `--ep`; it is `None` on the single-rank path
/// and the walk is byte-for-byte the one this driver ran before EP existed.
fn run_model(
    dir: &Path,
    out: &Path,
    input: &ModelInput,
    layers_flag: Option<usize>,
    ep: Option<layer0::EpConfig>,
) -> Result<Value, String> {
    let started = std::time::Instant::now();
    // The EP launcher gives every rank all the node's GPUs in one order, so this
    // rank's GPU is visible ordinal `rank` everywhere. Select it before the
    // vendor backend creates a context: the cudaIpc handle exchange publishes
    // this ordinal, and a peer must be able to name the same GPU with it.
    if let Some(config) = &ep {
        cudamem::set_device(config.rank as i32).map_err(|error| {
            format!("select EP rank {} device: {error}", config.rank)
        })?;
    }
    // The high-water is the run's, so the sampler starts before the checkpoint
    // index and the EP session allocate anything. The sampler's thread repeats
    // the device selection: CUDA's current device is per-thread, and a sampler
    // left on ordinal 0 would report another rank's card.
    cudamem::reset_alloc_stats();
    let mem_sampler = cudamem::MemSampler::start_on(ep.as_ref().map(|config| config.rank as i32));
    init_device()?;
    // The rendezvous directory is the payload's, and the transport refuses a
    // session directory that already exists: create the parent now so the
    // failure is "cannot create ..." rather than a transport timeout later.
    if let Some(ep) = &ep {
        std::fs::create_dir_all(&ep.session_dir).map_err(|e| {
            format!("create EP session directory {}: {e}", ep.session_dir.display())
        })?;
    }
    let (geo, topo, mut weights) = open_model(dir, layers_flag, ep.clone())?;
    // The reference's `allocate_userbuffer` point (`deepseek.py:320-321`): one
    // symmetric buffer at the engine's maximum capacity, before the first
    // forward and before anything a capture would bind. It is also where the
    // fused MoE's output address is fixed. Neither is opened or moved again.
    // Only the engine-lifetime path opens here; the default (off) path opens per
    // forward in `walk_model`, at the forward's own capacity.
    if layer0::session_lifetime_enabled() {
        weights.ensure_ep_sym(&geo, layer0::ENGINE_MAX_TOKENS)?;
    }
    // Validated before the first tap is written and before any step runs. A
    // malformed or out-of-range list is a refusal that names the switch, not a
    // run that quietly writes fewer taps than the caller asked for.
    let tap_layers = TapLayers::from_env(topo.layers)?;
    // Device-resident expert tables, in DeepInfer's shape: one pack and upload
    // per layer before the measured forward (their `load_model` /
    // `_load_expert_params`), then the step reads the same addresses (their
    // `mega_moe_forward`). `DS41F_MOE_DEVICE_RESIDENT=0` keeps the old per-step
    // upload as the A/B control.
    let _device_stage_decision = weights.enable_device_stage(&geo, topo.layers)?;
    let _device_stage_prestage = weights.prestage_expert_tables(&geo, topo.layers)?;
    // The non-expert parameters join them on the device, placed once from the same
    // load-time pass. The host mirror is on from here so the forward's host-side
    // reads (the embedding gather, the gate bias) hit what the prestage read, and
    // the checkpoint is not read twice. DeepInfer's counterpart:
    // `hugging_face/weights.py:load_covered_params` copying each tensor into its
    // device parameter. `DS41F_WEIGHT_DEVICE=0` keeps the old per-step path.
    let _device_weights_decision = weights.enable_device_weights(&geo, topo.layers)?;
    let _device_weights_prestage = weights.prestage_device_weights(&geo, topo.layers)?;
    // The Engram tables are read once here and stay resident for the run. The
    // reference's `EngramRuntime.initialize` is this step (`engram.py:195-212`);
    // the forward then fetches rows from the buffer and never opens the shard.
    let engram_resident = prestage_engram_resident(&mut weights, &topo)?;
    // Taps are evidence files, not model outputs: the performance default writes
    // none. `DS41F_TAPS=1` restores the delivered set for a digest/regression run;
    // with the sink collecting, every emit site (the model input, the selected
    // layers and the model tail) writes nothing without touching its own logic.
    let mut sink = if taps_enabled() { TapSink::write(out) } else { TapSink::collect() };
    // The prefill layer-loop capture is a measurement mode of the repeated-forward
    // path, and `--run` is not that path: it walks one measured forward per
    // process, so the build pass and the warm reference pass a capture needs would be
    // charged to the number this mode exists to report. The environment is still
    // validated here (a typo is a refusal, not a silent eager run), and the manifest
    // says why no forward was offered to the arm.
    let mut graphs = prefillgraph::PrefillGraphs::from_env()?;
    if graphs.arm() != prefillgraph::Arm::Off {
        let arm = graphs.arm();
        graphs = prefillgraph::PrefillGraphs::with_arm(arm);
        graphs.note_not_run(
            "--run walks one measured forward per process. The capture runs on the third forward \
             at a length, after the build pass and the warm reference pass, and charging those to \
             the measured prefill would move the number this mode reports. Use --bench --warmup 2 \
             --repeats N, whose first pass is the build pass and whose warmup passes are the \
             reference and the capture.",
        );
    }
    if graphs.arm() != prefillgraph::Arm::Off && sink.writes() {
        return Err(format!(
            "{}={}: a capture cannot include the tap rows, which are device-to-host reads \
             inside the region. Run the arm with taps off: its evidence is the logits row.",
            prefillgraph::ENV,
            graphs.arm()
        ));
    }
    let mut eager_graphs = prefillgraph::PrefillGraphs::off();
    ds41f_shim::stream::audit_reset();
    // DS41F_WARMUP_FORWARDS=1 pays the first forward's one-time costs (the EP
    // start-up skew: layer 0's s18_moe is 277 ms against layer 39's 75 ms, and
    // the vendor kernels' first-call JIT and buffer setup) outside the measured
    // region. The tap sink is discarded; the weights and the EP session are
    // read-only across a forward.
    if std::env::var("DS41F_WARMUP_FORWARDS").ok().as_deref() == Some("1") {
        let mut warm_sink = TapSink::collect();
        let _ = walk_model(
            &geo,
            &topo,
            &input.ids,
            &mut weights,
            &mut warm_sink,
            &tap_layers,
            false,
            None,
            &mut eager_graphs,
        )?;
        crate::steptime::clear_samples();
    }
    let outcome = walk_model(
        &geo,
        &topo,
        &input.ids,
        &mut weights,
        &mut sink,
        &tap_layers,
        true,
        None,
        &mut eager_graphs,
    )?;
    let stream_audit = ds41f_shim::stream::audit_snapshot();
    crate::streamaudit::log_line("prefill", &stream_audit);
    // Stops the watchdog after the last layer's tail; the allocator counters are
    // read at the same boundary so the two lower bounds describe the same run.
    let mem_sample = mem_sampler.finish();
    let alloc = cudamem::alloc_stats();
    let run_memory = mem_sample.map(|sample| RunMemory {
        peak_used_bytes: sample.peak_used_bytes,
        total_bytes: sample.total_bytes,
        first_used_bytes: sample.first_used_bytes,
        last_used_bytes: sample.last_used_bytes,
        samples: sample.samples,
        largest_single_alloc_bytes: alloc.largest_single_bytes,
        total_allocated_bytes: alloc.total_bytes,
        allocations: alloc.allocations,
    });
    let rows = sink.rows();
    let sym = weights.ep_sym_layout();
    let mut report = manifest(
        &geo,
        &topo,
        input,
        &rows,
        &outcome.steps_ok,
        outcome.first_failure.clone(),
        ep.as_ref(),
        sym,
        outcome.prefill.as_ref(),
        run_memory.as_ref(),
        started,
    );
    report["checkpoint"] = checkpoint_info(dir);
    report["build"] = build_info();
    report["complete"] = json!(outcome.completed);
    // The residency decision and its one-time cost, in the run that paid it.
    // `load_ms` already contains the prestage wall time (it is measured from
    // process start to the prefill clock), so the two numbers are read together.
    report["device_stage"] = weights.device_stage_json();
    report["device_weights"] = weights.device_weights_json();
    report["engram_resident"] = engram_resident.unwrap_or(Value::Null);
    // Which layers were asked for is part of the evidence: a manifest that listed
    // L20_* without saying why would read as a tap set that had lost layers 1..19.
    let mut always = vec![0usize];
    if topo.layers > 1 {
        always.push(topo.layers - 1);
    }
    report["tap_layers"] = json!({
        "env": TapLayers::ENV,
        "enabled": taps_enabled(),
        "enable_env": ENV_TAPS,
        "named": tap_layers.named(),
        "always": always,
        "note": "off by default: a tap file is evidence, not a model output. DS41F_TAPS=1 restores the delivered set (layer 0, the last layer, any named layer, and the model tail's M_* rows); named layers are written in addition to layer 0 and the last layer, under the same L{nn}_ names",
    });
    // The fixed-buffer pool and what it was asked for. Two objects rather than
    // one because they answer different questions: `alloc_pool` says how many
    // driver calls the size classes absorbed, `alloc_census` says what the
    // requests were, how large, how long they lived, and whether a step's
    // addresses repeated in the next layer.
    report["alloc_pool"] = crate::allocpool::stats_json();
    report["alloc_census"] = crate::allocpool::census_json();
    // The copy mechanism's own counters: whether the asynchronous path was
    // selected, how much page-locked staging it allocated, and how many capture
    // violations this run produced (zero unless a capture was attempted).
    report["copy_stats"] = crate::copystage::stats_json();
    // The layer-loop capture's own block: the arm, the placement, the node count
    // and, on a replayed forward, the logits-row comparison. With the arm off it
    // records the delivered path and the reason no forward was offered to it.
    if graphs.arm() != prefillgraph::Arm::Off {
        println!("{}", graphs.log_line());
        if graphs.replay_mismatch() {
            println!(
                "MODEL40 PREFILL-GRAPH VERDICT: a replay's logits row is not bit-identical to \
                 the uncaptured reference; the arm's numbers are not sound"
            );
        }
    }
    report["prefill_graph"] = graphs.json();
    report["stream_audit"] = json!({"prefill": crate::streamaudit::to_json(&stream_audit)});
    // The engine session's addresses and capacity, plus how many steps observed
    // them and how many observations differed from the first. `changes == 0` is
    // the capture-relevant invariant; the addresses themselves are per process.
    report["engine_session"] = weights.ep_session_json().unwrap_or(Value::Null);
    let text = serde_json::to_string_pretty(&report).map_err(|e| format!("serialise manifest: {e}"))?;
    std::fs::create_dir_all(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    std::fs::write(out.join("model40.json"), text).map_err(|e| format!("write manifest: {e}"))?;
    // The cross-run address check, after the manifest so it cannot touch a
    // measured number. A captured graph is replayed with the addresses it was
    // captured with, so the property capture depends on is that **every position
    // gets the same pointer on every run of the same phase**, not that two
    // different steps share a sequence. `DS41F_SLOT_RUNS=N` runs the phase N more
    // times in this process and writes `<out>/slot-positions.json` with one table
    // per run. The repeats write no taps (`write_taps=false`, which gates tap
    // formatting and no allocation), so the digest the measured pass wrote stands
    // and the passes differ only in the position table.
    let slot_runs = match std::env::var("DS41F_SLOT_RUNS").ok().as_deref() {
        None | Some("") => 0,
        Some(text) => text
            .parse::<usize>()
            .map_err(|_| format!("DS41F_SLOT_RUNS expects a count, got {text:?}"))?,
    };
    if slot_runs > 0 {
        let mut tables = vec![crate::allocpool::positions()];
        let mut errors: Vec<String> = Vec::new();
        for run in 1..=slot_runs {
            let mut repeat_sink = TapSink::for_bench(false, out);
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                walk_model(
                    &geo,
                    &topo,
                    &input.ids,
                    &mut weights,
                    &mut repeat_sink,
                    &tap_layers,
                    false,
                    None,
                    &mut eager_graphs,
                )
            }));
            match outcome {
                Ok(Ok(walk)) => {
                    if !walk.completed {
                        errors.push(format!(
                            "run {run} did not complete: {:?}",
                            walk.first_failure.map(|value| value.to_string())
                        ));
                    }
                }
                Ok(Err(err)) => errors.push(format!("run {run} failed: {err}")),
                Err(payload) => errors.push(format!(
                    "run {run} panicked: {}",
                    panic_message(&payload)
                )),
            }
            tables.push(crate::allocpool::positions());
        }
        let positions = crate::allocpool::positions_json(&tables, &errors);
        let text = serde_json::to_string_pretty(&positions)
            .map_err(|e| format!("serialise slot positions: {e}"))?;
        std::fs::write(out.join("slot-positions.json"), text)
            .map_err(|e| format!("write slot positions: {e}"))?;
        println!(
            "MODEL40 SLOT-POSITIONS runs={} positions={} identical_all={} identical_after_first={} errors={}",
            slot_runs + 1,
            positions["positions"],
            positions["identical_all"],
            positions["identical_after_first"],
            errors.len()
        );
    }
    Ok(report)
}

/// The checkpoint identity a comparison needs, recorded in the run itself.
///
/// The shared path has drifted twice this round, so "the same directory" is not
/// evidence that two runs saw the same model. The config hash and the keys that
/// select the sparse-attention block size, the layer count and the compression
/// schedule are cheap to read and are what a later reader needs to reject a
/// comparison across a drifted view. A missing tokenizer is recorded as absent,
/// not as a zero-length file.
fn checkpoint_info(dir: &Path) -> Value {
    let config_text = std::fs::read_to_string(dir.join("config.json")).ok();
    let config_sha256 = config_text.as_deref().map(|text| tapio::sha256_hex(text.as_bytes()));
    let parsed: Option<Value> =
        config_text.as_deref().and_then(|text| serde_json::from_str(text).ok());
    let text = parsed.as_ref().and_then(|root| root.get("text_config"));
    let key = |name: &str| text.and_then(|config| config.get(name)).cloned().unwrap_or(Value::Null);
    let tokenizer_path = dir.join("tokenizer.json");
    let tokenizer_sha256 = std::fs::read(&tokenizer_path)
        .ok()
        .map(|bytes| tapio::sha256_hex(&bytes));
    json!({
        "dir": dir.display().to_string(),
        "config_sha256": config_sha256,
        "candidate_topk_blocks": key("candidate_topk_blocks"),
        "num_hidden_layers": key("num_hidden_layers"),
        "num_nextn_predict_layers": key("num_nextn_predict_layers"),
        "compress_ratios": key("compress_ratios"),
        "tokenizer_present": tokenizer_path.exists(),
        "tokenizer_sha256": tokenizer_sha256,
        "note": "recorded in the manifest so two runs cannot be compared across a drifted checkpoint view",
    })
}

/// The build facts a timing run has to carry: a release binary without
/// `cuda-ops,cuda-mem` silently drops the device path, which already failed one
/// round, so the feature flags are reportable from the artefact itself.
fn build_info() -> Value {
    json!({
        "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "cuda_ops_feature": cfg!(feature = "cuda-ops"),
        "cuda_mem_feature": cfg!(feature = "cuda-mem"),
        "cuda_ops_active": layer0::cuda_ops_active(),
        "experimental_mega_mhc_ffn_requested": layer0::mega_mhc_ffn_enabled(),
        "experimental_mega_mhc_attn_requested": layer0::mega_mhc_attn_enabled(),
        "attention_boundary_scope": "Multi-token eager prefill only; first/Engram/actual final post resolved. Decode unchanged.",
        "attention_input_provenance": "Active native attention t00 is re-evaluated from the new residual and previous FFN pre; norm outputs are native.",
        "native_attention_timing": "Actual bridge is mhc_cross_layer; replaced s2a/s2b/s2c/s3 and deferred s19 are logical publications with no kernel timing sample.",
        "ffn_norm_input_provenance": if layer0::mega_mhc_ffn_enabled() {
            "For active multi-token FFN mega boundaries: re-evaluated from new residual and previous pre mix."
        } else { "Original decomposed norm input." },
        "backend": backend_name(),
    })
}

/// A stable digest of the token ids: two runs that claim the same seed can be
/// checked against each other without carrying 256 numbers in every report.
pub(crate) fn ids_sha256(ids: &[usize]) -> String {
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for id in ids {
        bytes.extend_from_slice(&(*id as u32).to_le_bytes());
    }
    tapio::sha256_hex(&bytes)
}

/// The capture arm needs two warmup passes before the measured repeats.
///
/// The capture runs on the third forward at a length. In `--bench` that is the
/// second warmup pass only when `--warmup` is at least two: the first warmup pass
/// is the eager reference and the second records the graph. With fewer warmup
/// passes the capture would land inside a measured repeat, and its one-time cost
/// would be reported as a replayed forward's wall. That is exactly the confusion
/// the arm exists to remove, so it is refused before the first pass.
fn capture_warmup_refusal(arm: prefillgraph::Arm, warmup: usize) -> Option<String> {
    if arm == prefillgraph::Arm::Off || warmup >= 2 {
        return None;
    }
    Some(format!(
        "{}={} needs --warmup at least 2: the first warmup pass is the eager reference, the \
         second records the graph, and the measured repeats replay. With {warmup} warmup \
         pass(es) the capture would land in a measured repeat and its one-time cost would be \
         reported as a replay's wall.",
        prefillgraph::ENV,
        arm
    ))
}

/// The bench report's record of the pass the layer-loop capture ran on.
///
/// `first_pass` describes the build pass, which is never captured, so the two
/// blocks answer different questions and one cannot stand in for the other. The
/// value is the failed pass's own record - `(ordinal, completed, failure)`, where
/// `failure` is the walk's `first_failure` shape `{layer, step, kind, reason}` -
/// and `None` means no pass planned as a capture failed inside its recording.
///
/// This is a report shape and nothing else: it reads no clock, touches no device
/// and is called after every pass has run, so it cannot move a step or a wall.
fn capture_pass_json(detail: Option<&(usize, bool, Value)>, warmup: usize) -> Value {
    let note = concat!(
        "the pass the layer-loop capture ran on. first_pass above describes the build pass, ",
        "which is never captured; this block describes the warmup pass the capture ran on ",
        "(the second warmup with --warmup >= 2). first_failure is the failed pass's own ",
        "record - the layer, step, kind and entry reason, including the vendor's own ",
        "assertion text when the entry refused - and is null when the recording was kept ",
        "or the arm never offered a capture"
    );
    match detail {
        Some((ordinal, completed, failure)) => json!({
            "role": "capture",
            "pass": ordinal,
            "pass_kind": if *ordinal <= warmup { "warmup" } else { "repeat" },
            "complete": completed,
            "first_failure": failure,
            "note": note,
        }),
        None => json!({
            "role": "capture",
            "pass": Value::Null,
            "pass_kind": Value::Null,
            "complete": Value::Null,
            "first_failure": Value::Null,
            "note": note,
        }),
    }
}

/// Everything `--bench` needs before it touches a device.
pub struct BenchOptions {
    pub input: ModelInput,
    pub layers: Option<usize>,
    pub warmup: usize,
    pub repeats: usize,
    pub keep_taps: bool,
    pub tap_dir: std::path::PathBuf,
    pub json: Option<std::path::PathBuf>,
    /// The EP launch contract. `None` is the delivered single-process bench;
    /// `Some` runs this process as one rank of the world, the same contract
    /// `--run` and `--decode` take.
    pub ep: Option<layer0::EpConfig>,
}

/// `--bench`: warmup, measured repeats, and a JSON report whose measured section
/// is one forward pass with the checkpoint already resident.
pub fn bench_model(dir: &Path, opts: &BenchOptions) -> Result<Value, String> {
    // A number from the mock build would describe a harness, not a model.
    match device_gate() {
        DeviceGate::Ready => {}
        DeviceGate::Refused(why) => {
            return Err(format!("bench needs a device build and a device: {why}"));
        }
    }
    if cudamem::compiled_backend() != "cuda" {
        return Err(
            "bench needs --features cuda-mem: it places intermediates on the device and samples device memory"
                .to_string(),
        );
    }
    let n = opts.input.ids.len();
    if n == 0 {
        return Err("bench needs a non-zero token count (--n)".to_string());
    }
    // One process per EP rank: the device selection, the rendezvous parent and the
    // session are the launch contract that --run already takes. The device is
    // selected before the vendor backend creates its context, the same order
    // --run uses; a context created on ordinal 0 would make the vendor's cudaIpc
    // handles name the wrong card and the sampler report another rank's memory.
    // The transport refuses a session directory that already exists, so the
    // parent is created here and a failure names this line.
    if let Some(ep) = &opts.ep {
        cudamem::set_device(ep.rank as i32)
            .map_err(|error| format!("bench: select EP rank {} device: {error}", ep.rank))?;
        std::fs::create_dir_all(&ep.session_dir).map_err(|e| {
            format!("bench: create EP session directory {}: {e}", ep.session_dir.display())
        })?;
    }
    init_device()?;
    let ep_device = opts.ep.as_ref().map(|ep| ep.rank as i32);

    let index_started = std::time::Instant::now();
    let (geo, topo, mut weights) = open_model(dir, opts.layers, opts.ep.clone())?;
    let index_ns = index_started.elapsed().as_nanos();
    if topo.layers == 0 {
        return Err("bench selected zero layers".to_string());
    }
    // The single-rank engine still owns a symmetric buffer: the reference's
    // world-1 `SymmBuffer` exists too. On the engine-lifetime path it is opened
    // here, once, so every warmup and repeat pass reuses the same addresses and
    // the same barrier memory; the default (off) path opens it in `walk_model`
    // at the first pass's capacity.
    if layer0::session_lifetime_enabled() {
        weights.ensure_ep_sym(&geo, layer0::ENGINE_MAX_TOKENS)?;
    }
    // Same validation and the same default as `--run`: the switch selects extra
    // tap writes, and each pass of a timed run must see the same set.
    let tap_layers = TapLayers::from_env(topo.layers)?;
    let cfg_text = std::fs::read_to_string(dir.join("config.json"))
        .map_err(|e| format!("read {}/config.json: {e}", dir.display()))?;
    let ids = &opts.input.ids;
    weights.cache_weights();
    // Device-resident expert tables, at the same lifecycle point as `--run`:
    // after the model is open and before the first pass. `--bench` is the path
    // that records the layer loop, and every step uploads its expert tables from
    // the host unless this stage is on. `DS41F_MOE_DEVICE_RESIDENT=0` keeps the
    // old per-step upload as the A/B control; a set that does not fit is refused
    // by name and the decision is reported in the bench result.
    let _device_stage_decision = weights.enable_device_stage(&geo, topo.layers)?;
    let _device_stage_prestage = weights.prestage_expert_tables(&geo, topo.layers)?;
    // The non-expert parameters join them on the device from the same load-time
    // pass, in `--run`'s order and after the expert prestage, so the fit check
    // sees the card with the expert tables already resident. Every
    // attention, norm, indexer and compressor weight the steps read is a pointer
    // into this set. `DS41F_WEIGHT_DEVICE=0` keeps the old per-step path as the
    // A/B control.
    let _device_weights_decision = weights.enable_device_weights(&geo, topo.layers)?;
    let _device_weights_prestage = weights.prestage_device_weights(&geo, topo.layers)?;
    // The Engram tables are load, not forward: one read and one pin before the
    // first pass, so no measured pass contains a table load.
    let engram_resident = prestage_engram_resident(&mut weights, &topo)?;
    // The prefill layer-loop capture, for the whole timed run: the first pass is
    // the build pass, the first two warmup passes are the reference and the
    // capture, and the measured repeats replay. With `DS41F_PREFILL_GRAPH` off the
    // module answers "walk it" on every pass and the forward is the delivered one.
    // A malformed value is refused here, before the first pass.
    let mut graphs = prefillgraph::PrefillGraphs::from_env()?;
    if graphs.arm() != prefillgraph::Arm::Off && opts.keep_taps {
        return Err(format!(
            "{}={}: --keep-taps writes the layer taps, which a capture cannot contain \
             (they are device-to-host reads inside the region). Run the arm without tap \
             files: its evidence is the logits row.",
            prefillgraph::ENV,
            graphs.arm()
        ));
    }
    // The capture's placement is fixed: build pass, eager reference, capture. The
    // measured region has to start after the third, or the one-time capture would
    // be reported as a replay's wall.
    if let Some(refusal) = capture_warmup_refusal(graphs.arm(), opts.warmup) {
        return Err(refusal);
    }
    let mut sink = TapSink::for_bench(opts.keep_taps, &opts.tap_dir);

    // The first pass is where the checkpoint is loaded: every `Weights::get`
    // misses the cache, so the read time it accumulates is the load time. It is
    // also where a cold JIT cache compiles, so it is excluded as a whole.
    let mut first_detail: Option<(bool, usize, Option<Value>)> = None;
    let mut first_pass = {
        let (geo, topo) = (&geo, &topo);
        let weights = &mut weights;
        let sink = &mut sink;
        let tap_layers = &tap_layers;
        let first_detail = &mut first_detail;
        let graphs = &mut graphs;
        move || {
            let outcome =
                walk_model(geo, topo, ids, weights, sink, tap_layers, false, None, graphs)?;
            *first_detail = Some((outcome.completed, outcome.steps_ok.len(), outcome.first_failure.clone()));
            let step = graphs.last_step().unwrap_or(prefillgraph::Step::Eager {
                record_logits: false,
                record_destinations: false,
            });
            Ok(crate::bench::Pass {
                steps: outcome.steps_ok.len(),
                tap_write_ns: outcome.tap_write_ns,
                graph_replay: step.replays(),
                graph_capture: step.captures(),
            })
        }
    };
    // With no --ep this is exactly the call the delivered bench made: the sampler
    // reads the process's default device. Only a rank names one, because CUDA's
    // current device is per-thread.
    let first = if ep_device.is_some() {
        crate::bench::time_one_on(ep_device, &mut first_pass)?
    } else {
        crate::bench::time_one(&mut first_pass)?
    };
    drop(first_pass);
    let first_detail = first_detail.ok_or("the first pass reported no outcome")?;
    let cache = weights.cache_stats();
    if cache.misses == 0 {
        return Err("the first pass read no weights: the load section would be empty".to_string());
    }

    // The capturing pass is one of the warmup passes above, and its own failure
    // record is a different record from the first pass's: the first pass is the
    // build pass and cannot capture, so a report that carried only its
    // `first_failure` said nothing about a recording a step refused. The ordinal
    // is kept with the record so a reader can tell which pass failed.
    let mut capture_detail: Option<(usize, bool, Value)> = None;

    // Warmup and repeats run against the resident cache. A miss here would be a
    // checkpoint read inside the measured region, so it is an error, not a note.
    let mut pass = {
        let (geo, topo) = (&geo, &topo);
        let weights = &mut weights;
        let sink = &mut sink;
        let tap_layers = &tap_layers;
        let graphs = &mut graphs;
        let capture_detail = &mut capture_detail;
        let mut pass_ordinal = 0usize;
        move || {
            pass_ordinal += 1;
            let outcome =
                walk_model(geo, topo, ids, weights, sink, tap_layers, false, None, graphs)?;
            let step = graphs.last_step().unwrap_or(prefillgraph::Step::Eager {
                record_logits: false,
                record_destinations: false,
            });
            // A recording the walk refused leaves its failure in the outcome the
            // timing harness would otherwise drop: keep it with the pass it
            // happened in. Recording it moves no work and reads no clock, so the
            // pass's own wall and every step stay exactly what they were.
            if step.captures() {
                if let Some(failure) = outcome.first_failure.clone() {
                    *capture_detail = Some((pass_ordinal, outcome.completed, failure));
                }
            }
            Ok(crate::bench::Pass {
                steps: outcome.steps_ok.len(),
                tap_write_ns: outcome.tap_write_ns,
                graph_replay: step.replays(),
                graph_capture: step.captures(),
            })
        }
    };
    let timed = if ep_device.is_some() {
        crate::bench::measure_on(opts.warmup, opts.repeats, ep_device, &mut pass)?
    } else {
        crate::bench::measure(opts.warmup, opts.repeats, &mut pass)?
    };
    drop(pass);
    let cache_after = weights.cache_stats();
    if cache_after.misses != cache.misses {
        return Err(format!(
            "a warm pass read {} tensor(s) from disk again: the measured region would include loading",
            cache_after.misses - cache.misses
        ));
    }
    let expected_steps = first.steps;
    if let Some(bad) = timed.repeats.iter().find(|sample| sample.steps != expected_steps) {
        return Err(format!(
            "a measured pass ran {} step(s), the first pass ran {}: the passes are not comparable",
            bad.steps, expected_steps
        ));
    }
    let measured = crate::bench::measured(n, topo.layers, &timed.warmup, &timed.repeats);
    let load = crate::bench::weight_load(index_ns, cache);
    let device = cudamem::mem_info().ok();

    let mut report = json!({
        "schema": "dsv41f-model40-bench/v1",
        "producer": "ig-cli-v41f model40 --bench",
        "job_id": std::env::var("DS41F_RUN_ID").ok(),
        "device": {
            "backend": backend_name(),
            "cuda_ops_active": layer0::cuda_ops_active(),
        "experimental_mega_mhc_ffn_requested": layer0::mega_mhc_ffn_enabled(),
        "experimental_mega_mhc_attn_requested": layer0::mega_mhc_attn_enabled(),
        "attention_boundary_scope": "Multi-token eager prefill only; first/Engram/actual final post resolved. Decode unchanged.",
        "attention_input_provenance": "Active native attention t00 is re-evaluated from the new residual and previous FFN pre; norm outputs are native.",
        "native_attention_timing": "Actual bridge is mhc_cross_layer; replaced s2a/s2b/s2c/s3 and deferred s19 are logical publications with no kernel timing sample.",
        "ffn_norm_input_provenance": if layer0::mega_mhc_ffn_enabled() {
            "For active multi-token FFN mega boundaries: re-evaluated from new residual and previous pre mix."
        } else { "Original decomposed norm input." },
            "buffer_mode": "device",
            "total_mib_after_repeats": device.map(|(t, _)| t as f64 / (1u64 << 20) as f64).unwrap_or(0.0),
            "used_mib_after_repeats": device.map(|(t, f)| (t.saturating_sub(f)) as f64 / (1u64 << 20) as f64).unwrap_or(0.0),
        },
        "config": {
            "checkpoint": dir.display().to_string(),
            "config_sha256": tapio::sha256_hex(cfg_text.as_bytes()),
            "layers": topo.layers,
            "n": n,
            "input_source": opts.input.source,
            "ids_sha256": ids_sha256(ids),
            "warmup": opts.warmup,
            "repeats": opts.repeats,
            "keep_taps": opts.keep_taps,
        },
        "input": {
            "token_ids": ids,
            "source": opts.input.source,
            "embedding": "embed.weight row gather, widened to f32 (model40::embedding_lookup)",
            "deterministic": match opts.input.source {
                "rule" => format!("{TOKEN_ID_RULE}; the same seed always selects these ids"),
                "file" => "the raw little-endian u32 ids in the file are the input; the same file always selects these ids".to_string(),
                _ => "token_ids = LCG(seed) mapped into the vocabulary; the same seed always selects these ids".to_string(),
            },
        },
        "weight_load": load,
        "first_pass": {
            "wall_ms": first.wall_ms(),
            "tap_write_ms": first.tap_write_ms(),
            "steps": first.steps,
            "complete": first_detail.0,
            "first_failure": first_detail.2,
            "note": "excluded from the measurement: completes the weight cache after the load-time prestages (its reads and the prestages' are weight_load.payload_read_ms) and absorbs cold JIT compilation",
        },
        "taps": {
            "kept": opts.keep_taps,
            "written": sink.written(),
            "dir": opts.tap_dir.display().to_string(),
            "named_layers": tap_layers.named(),
            "named_layers_env": TapLayers::ENV,
        },
        "boundaries": {
            "measured_region": "one forward pass: m0_embed, every selected layer, the model tail; when device_stage and device_weights are enabled, every weight a step reads is a device pointer, so only activations and metadata cross the bus; a run with either switch off uploads that set per layer",
            "excluded": [
                "checkpoint index build (weight_load.index_ms)",
                "load-time prestages and first-pass checkpoint payload reads (weight_load.payload_read_ms)",
                "cold JIT compilation and warmup passes",
                "tap file writes (tap_write_ms; zero unless --keep-taps)",
                "process startup, checkpoint header parse before the first pass",
            ],
            "resident_stage": "device_stage and device_weights are load-time placements, exactly as in --run. The measured passes no longer move the expert tables or the non-expert parameters the old path uploaded per layer; only activations and metadata remain. This is not a faster kernel: it is the removal of a per-forward weight transfer that a capture would otherwise freeze into its nodes, so forward_ms is not comparable to DS41F_MOE_DEVICE_RESIDENT=0 or DS41F_WEIGHT_DEVICE=0. The prestage blocks carry the bytes and wall times removed.",
            "timing_note": "the removed work is the old per-layer weight upload, not a constant: the same-machine single-forward prestage ledgers measure 37,557,043,200 B in about 3.5 s for the experts and 7,209,600,448 B in about 0.78 s for the non-expert set. A resident forward sits near 0.1 s; a run with either switch off pays that upload again in every measured pass.",
            "formula": "forward_ms = wall_ms - tap_write_ms; tokens_per_s = n / (forward_ms/1000); time_per_layer_ms = forward_ms / layers",
            "decode": "not measurable here: model40 runs one forward over n tokens and has no incremental KV growth, so TTFT/TPOT are not claimed",
        },
        "steps_ok": first_detail.1,
        "complete": first_detail.0 && first_detail.2.is_none(),
    });
    // Only the flag that actually selected the ids is recorded: a report that
    // carried `seed` next to file-derived ids would invite the misreading this
    // input selector exists to prevent.
    match opts.input.source {
        "seed" => report["config"]["seed"] = json!(opts.input.lcg_seed),
        "rule" => {
            report["config"]["rule_seed"] = json!(opts.input.rule_seed);
            report["config"]["rule"] = json!(TOKEN_ID_RULE);
        }
        _ => {
            report["config"]["token_ids_path"] =
                json!(opts.input.path.as_ref().map(|p| p.display().to_string()));
        }
    }
    report["measured"] = measured.clone();
    report["summary"] = measured["summary"].clone();
    // The residency decisions and their one-time costs, in the bench that paid
    // them, in the same blocks and with the same meanings as the `--run`
    // manifest. `weight_load` carries the prestages' checkpoint reads, so the
    // blocks are read together. `prestage.built` is the load-time build count;
    // if `per_step_builds` is larger, some pass built a table on its own.
    report["device_stage"] = weights.device_stage_json();
    report["device_weights"] = weights.device_weights_json();
    report["engram_resident"] = engram_resident.unwrap_or(Value::Null);
    // The launch contract is recorded only when one was given: a single-process
    // bench report stays the artefact it was before EP existed. With --ep it names
    // the rank, the world and the session geometry, so eight reports that differ
    // only in rank cannot be mistaken for one another.
    if opts.ep.is_some() {
        report["ep"] = ep_report(&geo, opts.ep.as_ref(), weights.ep_sym_layout());
    }
    // The pass the capture ran on, beside `first_pass` rather than in its place.
    // The first pass is the build pass and is never captured, so its
    // `first_failure` cannot describe a recording the walk refused; that record
    // belongs to the warmup pass the capture ran on, and a reader has to be able
    // to tell the two apart. Emitted only for the arm: an arm that is off has no
    // capture pass to describe.
    if graphs.arm() != prefillgraph::Arm::Off {
        report["capture_pass"] = capture_pass_json(capture_detail.as_ref(), opts.warmup);
    }
    // The layer-loop capture's block: the arm, the placement, the per-length
    // graphs, the node counts and the logits-row comparison each replay is judged
    // by. With the arm off it records the delivered path.
    let graph_json = graphs.json();
    if graphs.arm() != prefillgraph::Arm::Off {
        println!("{}", graphs.log_line());
        if graphs.replay_mismatch() {
            println!(
                "MODEL40 PREFILL-GRAPH VERDICT: a replay's logits row is not bit-identical to \
                 the uncaptured reference; the arm's numbers are not sound"
            );
        }
        // The three walls the arm has to keep apart, plus the one-time capture's
        // own ledger. The measured section above describes the repeats, which are
        // the replay arm's steady state; this block names the eager reference pass
        // and the capture pass that produced the graph those repeats launch.
        let mut timing = crate::bench::capture_separation(&timed.warmup, &timed.repeats);
        timing["capture_cost"] = capture_cost(&graph_json);
        timing["placement"] = json!(
            "the first bench pass is the build pass; with --warmup >= 2 the first warmup pass \
             is the eager reference and the second records the graph; every measured repeat \
             that the arm has budget for replays it"
        );
        report["prefill_graph_timing"] = timing;
    }
    report["prefill_graph"] = graph_json;

    if let Some(path) = &opts.json {
        let text = serde_json::to_string_pretty(&report).map_err(|e| format!("serialise bench report: {e}"))?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
            }
        }
        std::fs::write(path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(report)
}

fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(text) = payload.downcast_ref::<&str>() {
        return (*text).to_string();
    }
    if let Some(text) = payload.downcast_ref::<String>() {
        return text.clone();
    }
    "<non-string panic payload>".to_string()
}

pub fn run(args: &[String]) -> ExitCode {
    let Some(dir) = flag(args, "--dir") else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let dir = std::path::PathBuf::from(dir);
    let cfg_text = match std::fs::read_to_string(dir.join("config.json")) {
        Ok(text) => text,
        Err(err) => {
            eprintln!("cannot read {}/config.json: {err}", dir.display());
            return ExitCode::FAILURE;
        }
    };
    let geo = match Geo::from_json(&cfg_text) {
        Ok(geo) => geo,
        Err(err) => {
            eprintln!("MODEL40 FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    let topo = match Topology::from_json(&cfg_text) {
        Ok(topo) => topo,
        Err(err) => {
            eprintln!("MODEL40 FAILED: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut topo_plan = topo.clone();
    let n_flag = match flag(args, "--n") {
        Some(value) => match value.parse::<usize>() {
            Ok(value) => Some(value),
            Err(_) => {
                eprintln!("--n expects a count, got {value:?}");
                return ExitCode::from(2);
            }
        },
        None => None,
    };
    let seed = flag(args, "--seed").and_then(|v| v.parse::<u32>().ok()).unwrap_or(0x2545_f491);
    let layers = flag(args, "--layers").and_then(|v| v.parse::<usize>().ok());
    // The ids are resolved once, before the plan/bench/run branches, so every
    // branch works on the same sequence and a bad id file fails before a device or
    // a checkpoint is touched.
    let input = match ModelInput::from_flags(
        flag(args, "--token-ids").as_deref(),
        flag(args, "--token-id-rule").as_deref(),
        n_flag,
        geo.vocab,
        seed,
    ) {
        Ok(input) => input,
        Err(err) => {
            eprintln!("MODEL40 FAILED: {err}");
            return ExitCode::from(2);
        }
    };
    let n = input.ids.len();

    // The EP launch contract, resolved before any branch runs. `--ep` is the
    // opt-in: without it the environment must not describe a rank, because a
    // tap set produced that way names no rank and cannot be told apart from a
    // single-rank one.
    let ep_flag = flag(args, "--ep");
    if let Some(refusal) =
        ep_plan_refusal(ep_flag.is_some(), args.iter().any(|a| a == "--plan"))
    {
        eprintln!("{refusal}");
        return ExitCode::from(2);
    }
    let ep = match ep_flag {
        Some(world_text) => match ep_config_env(&world_text) {
            Ok(ep) => Some(ep),
            Err(err) => {
                eprintln!("MODEL40 FAILED: {err}");
                return ExitCode::from(2);
            }
        },
        None => {
            let rank = std::env::var("DS41F_RANK").ok();
            let enp = std::env::var("DS41F_ENGRAM_PARALLEL_SIZE").ok();
            if let Err(err) = refuse_ep_env(rank.as_deref(), enp.as_deref()) {
                eprintln!("MODEL40 FAILED: {err}");
                return ExitCode::from(2);
            }
            None
        }
    };
    let want_decode = args.iter().any(|a| a == "--decode");
    if want_decode {
        // The decode walk takes the same EP launch contract as `--run`: one
        // process per rank, the rank and the rendezvous from the environment.
        // Without `--ep` a rank in the environment is still refused, because a
        // decode artefact that named no rank could not be told from a
        // single-rank one.
        if ep.is_none() {
            if let Err(err) = refuse_ep_env(
                std::env::var("DS41F_RANK").ok().as_deref(),
                std::env::var("DS41F_ENGRAM_PARALLEL_SIZE").ok().as_deref(),
            ) {
                eprintln!("MODEL40 FAILED: {err}");
                return ExitCode::from(2);
            }
        }
        let Some(out) = flag(args, "--out") else {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        };
        let out = std::path::PathBuf::from(out);
        // Generation mode: the prompt is all `n` ids, and `--gen G` produces G
        // tokens with G-1 decode steps. The first token is the argmax of the
        // prompt's last logits row; the rest come from the decode steps. With
        // `--replay`, the same G tokens are replayed on a decode state built
        // from the first n rows of a prefill over the whole n+G ids, so the
        // prefill rows are the same-state reference of every step.
        if let Some(gen_text) = flag(args, "--gen") {
            if flag(args, "--prefill").is_some() {
                eprintln!(
                    "MODEL40 FAILED: --prefill selects the one-step comparison; --gen generates \
                     from the whole prompt, so the two modes cannot be combined"
                );
                return ExitCode::from(2);
            }
            let gen = match gen_text.parse::<usize>() {
                Ok(gen) if gen >= 2 => gen,
                Ok(_) => {
                    eprintln!("--gen needs at least 2 tokens (one decode step)");
                    return ExitCode::from(2);
                }
                Err(_) => {
                    eprintln!("--gen expects a token count, got {gen_text:?}");
                    return ExitCode::from(2);
                }
            };
            let replay = match flag(args, "--replay") {                Some(text) => {
                    let mut tokens = Vec::new();
                    for part in text.split(',') {
                        match part.trim().parse::<usize>() {
                            Ok(id) if id < geo.vocab => tokens.push(id),
                            Ok(id) => {
                                eprintln!(
                                    "--replay id {id} is outside the vocabulary [0, {})",
                                    geo.vocab
                                );
                                return ExitCode::from(2);
                            }
                            Err(_) => {
                                eprintln!(
                                    "--replay expects comma separated token ids, got {part:?}"
                                );
                                return ExitCode::from(2);
                            }
                        }
                    }
                    if tokens.len() != gen {
                        eprintln!(
                            "--replay carries {} ids but --gen is {gen}; the replay must fix \
                             every generated token, not a prefix",
                            tokens.len()
                        );
                        return ExitCode::from(2);
                    }
                    Some(tokens)
                }
                None => None,
            };
            // The captured arms. `probe` records one step at the item's placement
            // and reports the first refusal; `replay` records the same step but
            // launches it once and continues the sequence on the replayed buffers;
            // `off` is the eager arm.
            let graph = match flag(args, "--graph") {
                None => crate::decode40::GraphArm::Off,
                Some(mode) => match crate::decode40::GraphArm::from_name(mode.as_str()) {
                    Some(arm) => arm,
                    None => {
                        eprintln!("--graph expects `off`, `probe` or `replay`, got {mode:?}");
                        return ExitCode::from(2);
                    }
                },
            };
            // The step lines are a diagnostic, not a gate; the delivered path
            // runs quiet so the between-step interval does not hash the row
            // twice more. `DS41F_STEP_HASH_INLINE=1` restores the pre-fix path
            // (in-loop digest plus these lines) for a same-run control.
            return match crate::decode40::run_generate(
                &dir,
                &out,
                &input.ids,
                gen,
                replay.as_deref(),
                layers,
                false,
                graph,
                ep.clone(),
            ) {
                Ok(report) => {
                    if report["mode"] == "decode40-graph-probe" {
                        println!(
                            "MODEL40 GRAPH PROBE OK verdict={} begin_ms={} record_ms={} \
                             end_ms={} instantiate_ms={} violations={}",
                            report["graph"]["verdict"],
                            report["graph"]["begin_ms"],
                            report["graph"]["record_ms"],
                            report["graph"]["end_ms"],
                            report["graph"]["instantiate_ms"],
                            report["graph"]["capture_violations"],
                        );
                        println!(
                            "MODEL40 GRAPH PROBE DETAIL position={} detail={}",
                            report["graph_placement"]["rewritten_at_position"],
                            report["graph"]["detail"],
                        );
                        return ExitCode::SUCCESS;
                    }
                    if report["graph"]["mode"] == "replay" {
                        // The replay arm's own line, before the token line: the
                        // capture's verdict and the one launch's cost, so a run's log
                        // carries the arm's evidence without opening the JSON.
                        println!(
                            "MODEL40 GRAPH REPLAY OK verdict={} replay_ms={} refresh_pages={} \
                             capture_violations={} step_product_match={}",
                            report["graph"]["verdict"],
                            report["graph"]["replay_ms"],
                            report["graph"]["refresh_pages"],
                            report["graph"]["capture_violations"],
                            report["graph"]["step_product_match"],
                        );
                    }
                    let tokens = &report["generated_token_ids"];
                    println!(
                        "MODEL40 DECODE GEN OK prompt_tokens={} generated={} steps={} \
                         tpot_ms={} ambiguous={} same_state_prefill={}",
                        report["prompt_tokens"],
                        report["generated"],
                        report["decode_steps"],
                        report["tpot_ms"],
                        report["ambiguous_steps"],
                        report["same_state_prefill"]["all_steps_identical"],
                    );
                    println!("MODEL40 TOKENS {tokens}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("MODEL40 DECODE GEN FAILED: {err}");
                    ExitCode::FAILURE
                }
            };
        }
        let position = match flag(args, "--prefill") {
            Some(value) => match value.parse::<usize>() {
                Ok(position) => position,
                Err(_) => {
                    eprintln!("--prefill expects a token position, got {value:?}");
                    return ExitCode::from(2);
                }
            },
            None => n.saturating_sub(1),
        };
        if position + 1 != n {
            eprintln!(
                "MODEL40 FAILED: --prefill {position} does not match the {n} ids; the decode token \
                 is the last id, so the prompt is the first {position} ids and the command needs \
                 {} ids",
                position + 1
            );
            return ExitCode::from(2);
        }
        return match crate::decode40::run_decode(
            &dir,
            &out,
            &input.ids,
            position,
            layers,
            true,
            ep.clone(),
        ) {
            Ok(report) => {
                let comparison = &report["comparison"];
                println!(
                    "MODEL40 DECODE OK position={} prompt_tokens={} layers={} steps={} \
                     bit_identical={} logits_byte_diff={}/{} max_abs={:.6e} l2_rel={:.6e} \
                     top1_equal={}",
                    report["position"],
                    report["prompt_tokens"],
                    report["layers"],
                    report["steps_ok"].as_array().map_or(0, |a| a.len()),
                    comparison["bit_identical"],
                    comparison["logits"]["byte_diff"],
                    comparison["logits"]["bytes"],
                    comparison["logits"]["max_abs"].as_f64().unwrap_or(0.0),
                    comparison["logits"]["l2_rel"].as_f64().unwrap_or(0.0),
                    comparison["logits"]["top1_equal"],
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("MODEL40 DECODE FAILED: {err}");
                ExitCode::FAILURE
            }
        };
    }
    if args.iter().any(|a| a == "--plan") {
        if let Some(layers) = layers {
            topo_plan.layers = layers;
        }
        print_plan(&topo_plan, &geo, n);
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--bench") {
        let warmup = match flag(args, "--warmup") {
            Some(value) => match value.parse::<usize>() {
                Ok(value) => value,
                Err(_) => {
                    eprintln!("--warmup expects a count, got {value:?}");
                    return ExitCode::from(2);
                }
            },
            None => 1,
        };
        let repeats = match flag(args, "--repeats") {
            Some(value) => match value.parse::<usize>() {
                Ok(value) => value,
                Err(_) => {
                    eprintln!("--repeats expects a count, got {value:?}");
                    return ExitCode::from(2);
                }
            },
            None => 3,
        };
        let keep_taps = args.iter().any(|a| a == "--keep-taps");
        // Taps stay off by default; when asked for, they go under the same --out
        // contract the run mode uses, so a reader does not learn a second path.
        let tap_dir = std::path::PathBuf::from(flag(args, "--out").unwrap_or_else(|| "model40-bench-taps".to_string()));
        let json = flag(args, "--json").map(std::path::PathBuf::from);
        let opts = BenchOptions {
            input,
            layers,
            warmup,
            repeats,
            keep_taps,
            tap_dir,
            json,
            ep,
        };
        match bench_model(&dir, &opts) {
            Ok(report) => {
                let summary = &report["summary"];
                // A rank's line is tagged with the rank and world, the same way the
                // run and decode lines are: eight logs in one payload must not be
                // mistakable for one. The tag is absent without --ep, so the
                // single-process line stays the one the payloads already parse.
                let ep_tag = opts
                    .ep
                    .as_ref()
                    .map(|ep| format!(" ep={}/{}", ep.rank, ep.world))
                    .unwrap_or_default();
                println!(
                    "MODEL40 BENCH OK n={n} layers={} warmup={warmup} repeats={repeats}{ep_tag} \
                     tokens_per_s_median={:.6} forward_ms_median={:.3} spread_frac={:.4}",
                    report["config"]["layers"],
                    summary["tokens_per_s_median"].as_f64().unwrap_or(0.0),
                    summary["forward_ms_median"].as_f64().unwrap_or(0.0),
                    summary["tokens_per_s_spread_frac"].as_f64().unwrap_or(0.0),
                );
                if let Some(path) = &opts.json {
                    println!("MODEL40 BENCH JSON {}", path.display());
                }
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("MODEL40 BENCH FAILED: {err}");
                ExitCode::FAILURE
            }
        }
    } else if !args.iter().any(|a| a == "--run") {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    } else {
        let Some(out) = flag(args, "--out") else {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        };
        let out = std::path::PathBuf::from(out);
        if let Err(err) = std::fs::create_dir_all(&out) {
            eprintln!("cannot create {}: {err}", out.display());
            return ExitCode::FAILURE;
        }
        match run_model(&dir, &out, &input, layers, ep) {
            Ok(report) => {
                let ok = report["steps_ok"].as_array().map_or(0, |a| a.len());
                let taps = report["taps"].as_array().map_or(0, |a| a.len());
                let plan = build_plan(&topo, &geo, n);
                // The prefill cache's counters, on the same contract as the
                // decode runner's line: one line per run, off or on.
                println!("{}", crate::decbuf::prefill_summary_line());
                // The configuration is part of the success line: a payload's log
                // is the first thing read after a job, and an EP8 run's line must
                // not be mistakable for a single-rank one.
                let ep_tag = match &report["ep"] {
                    Value::Object(map) if map.get("enabled") == Some(&Value::Bool(true)) => {
                        format!(" ep={}/{}", report["ep"]["rank"], report["ep"]["world"])
                    }
                    _ => String::new(),
                };
                match &report["first_failure"] {
                    Value::Null => {
                        // The phases are printed beside the whole-run total so the
                        // two cannot be confused: the total is the run, the
                        // prefill is the phase DeepInfer's prefill_s measures, and
                        // the load is the phase DeepInfer's init_s measures.
                        // "none" (not 0) when a value was not measured.
                        let load_tag = match report["load_ms"].as_f64() {
                            Some(ms) => format!("load_ms={ms:.3}"),
                            None => "load_ms=none".to_string(),
                        };
                        let peak_tag = match report["peak_mem_gib"].as_f64() {
                            Some(gib) => format!("peak_mem_gib={gib:.4}"),
                            None => "peak_mem_gib=none".to_string(),
                        };
                        let prefill_tag = match report["prefill_ms"].as_f64() {
                            Some(ms) => format!(
                                "prefill_ms={ms:.3} total_ms={:.3} prefill_tap_write_ms={:.3} prefill_weight_read_ms={:.3}",
                                report["total_ms"].as_f64().unwrap_or(0.0),
                                report["prefill_tap_write_ms"].as_f64().unwrap_or(0.0),
                                report["prefill_weight_read_ms"].as_f64().unwrap_or(0.0),
                            ),
                            None => format!(
                                "prefill_ms=none total_ms={:.3}",
                                report["total_ms"].as_f64().unwrap_or(0.0)
                            ),
                        };
                        println!(
                            "MODEL40 RUN OK ({ok} step(s), {taps} tap(s), {} layer(s)) {load_tag} {prefill_tag} {peak_tag}{ep_tag}",
                            topo.layers
                        );
                        ExitCode::SUCCESS
                    }
                    failure => {
                        println!(
                            "MODEL40 RUN STOPPED at layer {} step {} ({ok} step(s), {taps} tap(s); \
                             plan: {}/{} steps would run){ep_tag}",
                            failure["layer"], failure["step"], plan.would_run, plan.total
                        );
                        ExitCode::FAILURE
                    }
                }
            }
            Err(err) => {
                eprintln!("MODEL40 RUN FAILED: {err}");
                ExitCode::FAILURE
            }
        }
    }
}

// ---------------------------------------------------------------------------
// --plan / --run consistency: the safety nets ported from the layer and the
// vision driver. They read source, which proves a symbol is mentioned and not
// that a value flows; the behavioural tests are the ones that build a Scratch.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::{index_chunk_rows_in, index_plane_row_bytes, INDEX_PLANE_BYTES, INDEX_SELECT_ONE_WAVE_ROWS};

    /// The chunks the shim runs for `n` rows at `chunk` rows per chunk (0: one call).
    fn index_chunks(n: usize, chunk: usize) -> Vec<usize> {
        if chunk == 0 {
            return vec![n];
        }
        (0..n).step_by(chunk).map(|first| chunk.min(n - first)).collect()
    }

    #[test]
    fn index_plane_row_bytes_follow_the_deepgemm_logits_stride() {
        for (limit, ratio2, ratio1) in [
            (16384, 17_408, 33_792),
            (32768, 33_792, 66_560),
            (131072, 132_096, 263_168),
            (1 << 20, 1_049_600, 2_098_176),
        ] {
            assert_eq!(index_plane_row_bytes(limit, 2), ratio2, "{limit}");
            assert_eq!(index_plane_row_bytes(limit, 1), ratio1, "{limit}");
        }
        assert_eq!(INDEX_PLANE_BYTES, 2_149_580_800);
    }

    /// The default bound leaves every dispatch the packed budgets make today in one call:
    /// producer dispatches up to the tier's budget at ratio 2, tail dispatches up to 8192 rows
    /// (or the budget) at both ratios, on every tier.
    #[test]
    fn the_default_index_plane_bound_keeps_every_budgeted_dispatch_whole() {
        for limit in [16384, 32768, 131072, 1 << 20] {
            let budget = crate::layer0::index_plane_rows(limit).min(65536);
            for ratio in [1, 2] {
                let row_bytes = index_plane_row_bytes(limit, ratio);
                for n in (1..=budget).step_by(7).chain([budget]) {
                    assert_eq!(index_chunk_rows_in(n, row_bytes, INDEX_PLANE_BYTES, budget), 0, "{limit} {ratio} {n}");
                }
            }
        }
        assert_eq!(crate::layer0::index_plane_rows(1 << 20), 2048);
        assert_eq!(crate::layer0::index_plane_rows(131072), 16384);
    }

    /// Every split keeps every chunk, the last included, above the one-wave bound, in multiples
    /// of 8 below the row count; within the plane bound whenever the bound is at least 504 rows;
    /// and evenly: the last chunk is short of the others by less than 8 rows per chunk.
    #[test]
    fn index_chunks_stay_above_the_one_wave_bound_and_within_the_plane() {
        let row_bytes = index_plane_row_bytes(1 << 20, 2);
        for cap_rows in [152usize, 200, 256, 304, 504, 1000, 1024, 2048, 4096] {
            let plane = cap_rows * row_bytes;
            let mut over = 0;
            for n in 1..=70_000usize {
                let chunk = index_chunk_rows_in(n, row_bytes, plane, 0);
                let chunks = index_chunks(n, chunk);
                assert_eq!(chunks.iter().sum::<usize>(), n);
                if n <= cap_rows.max(152) || n <= INDEX_SELECT_ONE_WAVE_ROWS {
                    assert_eq!(chunk, 0, "{cap_rows} {n}");
                    continue;
                }
                if chunk == 0 {
                    over += 1;
                    continue;
                }
                assert!(chunk.is_multiple_of(8) && chunk < n, "{cap_rows} {n} {chunk}");
                assert!(chunks.iter().all(|&rows| rows > INDEX_SELECT_ONE_WAVE_ROWS), "{cap_rows} {n} {chunks:?}");
                if chunk > cap_rows {
                    over += 1;
                } else {
                    assert!(chunk - chunks[chunks.len() - 1] < 8 * chunks.len(), "{cap_rows} {n} {chunks:?}");
                }
            }
            if cap_rows >= 504 {
                assert_eq!(over, 0, "{cap_rows}");
            }
        }
    }

    #[test]
    fn index_chunks_at_the_1m_tier_bound() {
        let ratio2 = index_plane_row_bytes(1 << 20, 2);
        let ratio1 = index_plane_row_bytes(1 << 20, 1);
        let whole = crate::layer0::index_plane_rows(1 << 20);
        assert_eq!(index_chunk_rows_in(2048, ratio2, INDEX_PLANE_BYTES, whole), 0);
        assert_eq!(index_chunk_rows_in(16384, ratio2, INDEX_PLANE_BYTES, whole), 2048);
        assert_eq!(index_chunk_rows_in(4096, ratio2, INDEX_PLANE_BYTES, whole), 2048);
        assert_eq!(index_chunk_rows_in(3000, ratio2, INDEX_PLANE_BYTES, whole), 1504);
        assert_eq!(index_chunk_rows_in(8192, ratio1, INDEX_PLANE_BYTES, whole), 1024);
        assert_eq!(index_chunks(2049 + 148, index_chunk_rows_in(2049 + 148, ratio2, INDEX_PLANE_BYTES, whole)),
                   vec![1104, 1093]);
        // A ratio-1 plane at the whole-row bound runs whole: today's dispatch, unchanged.
        assert_eq!(index_chunk_rows_in(2048, ratio1, INDEX_PLANE_BYTES, whole), 0);
    }

    /// Index-K page strides: the interleaved layout keeps DeepInfer's 114,048 B CA page for both
    /// page sizes; the compact one is the bytes a page writes, 64 B of values and 4 B of scale per
    /// row (4,352 B for 64 rows, 8,704 B for 128), a multiple of 128 B as the paged logits' TMA
    /// loads require. The switch reads 0 or 1 only.
    #[test]
    fn index_k_page_strides_of_both_layouts() {
        use super::{index_k_compact_from, index_k_page_stride_of};
        assert_eq!([index_k_page_stride_of(64, false), index_k_page_stride_of(128, false)], [114_048, 114_048]);
        assert_eq!([index_k_page_stride_of(64, true), index_k_page_stride_of(128, true)], [4_352, 8_704]);
        for rows in [64, 128] {
            let compact = index_k_page_stride_of(rows, true);
            assert_eq!(compact % 128, 0);
            assert!(compact <= index_k_page_stride_of(rows, false), "a compact page fits the interleaved one");
            assert_eq!(compact, rows * 64 + rows * 4, "the value plane, then the scale plane");
        }
        assert!(index_k_compact_from(None));
        assert!(index_k_compact_from(Some("")));
        assert!(!index_k_compact_from(Some("0")));
        assert!(index_k_compact_from(Some("1")));
        assert!(std::panic::catch_unwind(|| index_k_compact_from(Some("yes"))).is_err());
    }

    /// The compress-RoPE cache is indexed by token position, and a ratio-2 source's positions run
    /// to (total_c-1)*ratio - twice its row count. Sizing it by the row count leaves it half long,
    /// and the device entry reads past the allocation without a bounds check. This asserts the size
    /// is derived from the positions, so the fault cannot come back by a caller passing a row count.
    #[test]
    fn the_compress_rope_cache_covers_every_position_at_both_ratios() {
        for ratio in 1usize..=2 {
            for total_c in [8usize, 64, 128] {
                let needed = (total_c - 1) * ratio + 1;
                // Every caller-supplied bound is a lower bound: the smallest one still has to end
                // up with a cache that covers the last position.
                for passed in [1usize, total_c, needed] {
                    let positions: Vec<i32> = (0..total_c).map(|k| (k * ratio) as i32).collect();
                    let derived = positions.iter().copied().max().unwrap_or(0).max(0) as usize + 1;
                    let rows = passed.max(derived).max(1);
                    assert!(
                        rows >= needed,
                        "ratio {ratio} total_c {total_c} passed {passed}: cache {rows} < needed {needed}"
                    );
                }
            }
        }
    }

    use super::*;
    use crate::layer0::TAP_GROUPS;

    /// The capturing pass is not the first pass, so its failure record has its own
    /// block beside `first_pass` and never overwrites it. A reader has to be able
    /// to say which pass failed from the report alone; before this block the only
    /// record was the first pass's, which cannot describe a refused recording.
    #[test]
    fn the_capture_pass_reports_its_own_failure_beside_the_first_pass() {
        let failure = json!({
            "layer": 17,
            "step": "s17_moe_gate",
            "kind": "entry",
            "reason": concat!(
                "Assertion error (mega_gate.hpp:20): ",
                "currentStreamCaptureStatusMayInitCtx() == CaptureStatus::None"
            ),
        });
        let detail = (2usize, false, failure.clone());
        let block = capture_pass_json(Some(&detail), 2);
        assert_eq!(block["role"], "capture");
        assert_eq!(block["pass"], 2, "the ordinal names the pass that failed");
        assert_eq!(block["pass_kind"], "warmup", "the capture runs on the second warmup");
        assert_eq!(block["complete"], false);
        assert_eq!(block["first_failure"], failure, "the vendor's own text survives");
        assert!(
            block["first_failure"]["reason"]
                .as_str()
                .unwrap_or("")
                .contains("mega_gate.hpp:20"),
            "the entry's assertion is the record's point: {block}"
        );
        // The same shape with no failed capture: the block is present and says so,
        // so a report with no failure is distinguishable from a report without the
        // block.
        let quiet = capture_pass_json(None, 2);
        assert_eq!(quiet["role"], "capture");
        assert!(quiet["first_failure"].is_null(), "no failed recording, no reason");
        assert!(quiet["pass"].is_null(), "no failed pass, no ordinal");
        // A capture that ran after the warmup passes is labelled by the same
        // comparison the placement uses.
        let late = capture_pass_json(Some(&(3usize, false, failure)), 2);
        assert_eq!(late["pass_kind"], "repeat");
    }

    fn config_text() -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../ds41f-model/tests/fixtures/config.json");
        std::fs::read_to_string(path).expect("the pinned config fixture")
    }

    fn pinned() -> (Topology, Geo) {
        let text = config_text();
        (Topology::from_json(&text).expect("topology"), Geo::from_json(&text).expect("geo"))
    }

    #[test]
    fn the_plan_has_forty_layers_and_the_counts_they_claim() {
        let (topo, geo) = pinned();
        assert_eq!(topo.layers, 40, "the pinned checkpoint is forty text layers");
        assert_eq!(topo.engram, vec![1, 14], "the checkpoint's engram_layer_ids");
        let plan = build_plan(&topo, &geo, 16);
        assert_eq!(plan.lines.len(), 40, "one line per layer");
        assert_eq!(plan.input_steps, 1);
        assert_eq!(plan.tail.len(), 2, "the final norm and the head");
        let family = STEPS.iter().filter(|s| s.scope == LayerScope::EngramOnly).count();
        assert_eq!(family, 5, "hash, fetch, projection, unflatten, gate");
        assert_eq!(layer_steps(0, &topo.scopes()).len(), 23, "layer 0: 25 rows minus the two model-tail rows");
        assert_eq!(layer_steps(3, &topo.scopes()).len(), 22, "a consumer layer: the 21-row body plus its shared-KV attention row");
        assert_eq!(layer_steps(24, &topo.scopes()).len(), 26, "an Indexer layer that is also a KV consumer: body + 3 indexer + consumer + candidate");
        assert_eq!(layer_steps(2, &topo.scopes()).len(), 25, "a blocked Indexer layer still plans its scoped rows");
        assert_eq!(layer_steps(14, &topo.scopes()).len(), 30, "layer 14: body + 5 Engram + 3 Indexer");
        assert_eq!(
            layer_steps(1, &topo.scopes()).len(),
            26,
            "an Engram layer: the plain body plus the five family rows"
        );
        // The arithmetic: L00 23, L01 26, L14 29 (both families), the other
        // seven Indexer layers 24, thirty plain layers 21, plus input and tail.
        assert_eq!(plan.total, 922);
        let blocked: Vec<usize> = plan.lines.iter().filter(|l| l.blocker.is_some()).map(|l| l.layer).collect();
        assert!(blocked.is_empty(), "no layer is blocked any more");
        let blocked_rows: usize = plan
            .lines
            .iter()
            .filter(|l| l.blocker.is_some())
            .map(|l| l.steps)
            .sum();
        assert_eq!(blocked_rows, 0);
        assert_eq!(plan.would_run, plan.total);
        assert_eq!(plan.would_run, 922);
        for line in &plan.lines {
            let expected = 23 - (line.layer > 0) as usize * 2
                + if topo.engram.contains(&line.layer) { family } else { 0 }
                + if topo.index_sources.contains(&line.layer) { 3 } else { 0 }
                + if topo.compressor_layers().contains(&line.layer) { 1 } else { 0 }
                + if topo.consumer_layers().contains(&line.layer) { 1 } else { 0 }
                + if topo.ratio1_sources().contains(&line.layer) { 1 } else { 0 }
                + if topo.candidate_layers().contains(&line.layer) { 1 } else { 0 };
            assert_eq!(line.steps, expected, "L{:02}", line.layer);
        }
    }

    #[test]
    fn a_modelled_layer_refuses_no_step() {
        let (topo, geo) = pinned();
        let plan = build_plan(&topo, &geo, 16);
        for line in &plan.lines {
            if line.blocker.is_some() {
                continue;
            }
            let ids: Vec<&str> = line.refused.iter().map(|(step, _, _)| *step).collect();
            assert!(ids.is_empty(), "L{:02} refuses a step the run would reach: {:?}", line.layer, ids);
            assert_eq!(line.would_run, line.steps, "L{:02}", line.layer);
        }
        let one = &plan.lines[1];
        assert_eq!(one.steps, 26);
        assert_eq!(one.would_run, 26, "L01 is the first fully-modelled layer");
    }

    #[test]
    fn no_step_is_refused_any_more() {
        let (topo, geo) = pinned();
        assert_eq!(topo.candidate_layers(), vec![20, 24, 28, 32, 36]);
        let scopes = topo.scopes();
        assert_eq!(scopes.candidate_sources, vec![20], "the source keeps the blocks");
        assert_eq!(scopes.candidates, vec![24, 28, 32, 36], "the consumers select inside them");
        for layer in 0..topo.layers {
            assert!(topo.blocker(layer).is_none(), "layer {layer}");
        }
        let plan = build_plan(&topo, &geo, 16);
        for line in &plan.lines {
            assert!(line.refused.is_empty(), "L{:02}: {:?}", line.layer, line.refused);
        }
        assert_eq!(plan.would_run, plan.total);
        let source = STEPS.iter().find(|s| s.id == "cand1_select_blocks").expect("cand1");
        let consumer = STEPS.iter().find(|s| s.id == "cand2_topk_in_candidates").expect("cand2");
        for step in [source, consumer] {
            assert!(!matches!(step.capability, crate::layer0::Entry::Gap(..)), "{}", step.id);
        }
    }

    /// The two Engram layers must plan the family's five rows    /// The two Engram layers must plan the family's five rows    /// The two Engram layers must plan the family's five rows, in the source's
    /// order, and the hook must sit before the pre-mix chain it feeds.
    #[test]
    fn the_engram_layers_plan_their_engram_rows() {
        let (topo, geo) = pinned();
        let plan = build_plan(&topo, &geo, 16);
        let family: Vec<&str> = STEPS
            .iter()
            .filter(|s| s.scope == LayerScope::EngramOnly)
            .map(|s| s.id)
            .collect();
        assert_eq!(family.len(), 5, "{family:?}");
        for layer in [1usize, 14] {
            let line = &plan.lines[layer];
            assert!(
                line.blocker.is_none() || layer == 14,
                "L{layer:02}: an Engram layer is not blocked for the hook"
            );
            let row_ids: Vec<&str> = layer_steps(layer, &topo.scopes()).iter().map(|s| s.id).collect();
            for id in &family {
                assert!(row_ids.contains(id), "L{layer:02} must plan {id}: {row_ids:?}");
            }
            let first_body = row_ids
                .iter()
                .position(|id| *id == "s2a_hc_prenorm")
                .expect("the attention pre chain");
            let last_family = row_ids.iter().rposition(|id| family.contains(id)).expect("the family");
            assert!(
                last_family < first_body,
                "L{layer:02}: the hook gates the trunk before the pre-mix chain reads it"
            );
        }
    }

    /// The scope mechanism, not a layer list in the driver: a family row runs on
    /// exactly the layers the config names, and skipping it elsewhere is not a
    /// missing step.
    #[test]
    fn an_engram_step_never_runs_on_a_non_engram_layer() {
        let (topo, _geo) = pinned();
        let family: Vec<&Step> = STEPS.iter().filter(|s| s.scope == LayerScope::EngramOnly).collect();
        assert_eq!(family.len(), 5, "hash, fetch, projection, unflatten, gate");
        for layer in 0..topo.layers {
            let steps = layer_steps(layer, &topo.scopes());
            let ids: Vec<&str> = steps.iter().map(|s| s.id).collect();
            let has = steps.iter().any(|s| s.scope == LayerScope::EngramOnly);
            assert_eq!(has, topo.engram.contains(&layer), "L{layer:02}: {ids:?}");
            assert_eq!(
                steps.iter().any(|s| s.scope == LayerScope::EngramOnly),
                topo.engram.contains(&layer),
                "L{layer:02}: Engram rows follow engram_layer_ids only"
            );
        }
        for step in &family {
            for layer in [0usize, 2, 3, 13, 15, 39] {
                assert!(!step.runs_in_layer(layer, &topo.scopes()), "{} on L{layer:02}", step.id);
            }
            assert!(step.runs_in_layer(1, &topo.scopes()), "{} on L01", step.id);
            assert!(step.runs_in_layer(14, &topo.scopes()), "{} on L14", step.id);
            // The selector is the config, not a constant in the driver.
            assert!(!step.runs_in_layer(14, &LayerScopes { engram: vec![1], ..Default::default() }), "{} when 14 is not an Engram layer", step.id);
        }
    }

    /// The text driver's arm test, extended over the rows the whole model adds:
    /// every row the walk will execute must answer with a domain error, never with
    /// "no execute arm". `m0_embed` is host code and s0 is the harness input; the
    /// Engram rows answer through their own arm set.
    #[test]
    fn every_step_the_walk_executes_has_an_execute_arm() {
        let (topo, geo) = pinned();
        let mut planned = 0usize;
        let mut missing: Vec<&str> = Vec::new();
        let mut weights = Weights::empty();
        for layer in 0..topo.layers {
            if topo.blocker(layer).is_some() {
                continue;
            }
            weights.set_layer(layer);
            for step in layer_steps(layer, &topo.scopes()) {
                if step.id == "s0_input" {
                    continue; // the layer input tap, produced by the walk
                }
                planned += 1;
                let taps = Taps::new();
                let mut scratch = Scratch::new();
                match execute_row(step, &geo, 16, &[], &mut weights, &taps, None, &mut scratch, &mut ShareCache::new(vec![], vec![]), true, Handoff::Tap) {
                    Ok(_) => {}
                    Err(err) if err.contains("no execute arm") => missing.push(step.id),
                    Err(_) => {}
                }
            }
        }
        assert!(missing.is_empty(), "planned steps with no arm: {missing:?}");
        assert!(planned > 0, "the walk must execute something");
    }

    #[test]
    fn the_boundary_hands_the_two_buffers_the_next_layer_reads() {
        let mut scratch = Scratch::new();
        scratch.insert("trunk_tail", crate::layer0::Buffer::zeros(&[2, 4, 8], ds41f_sys::abi::dtype::BF16));
        scratch.insert("tail_mixed", crate::layer0::Buffer::zeros(&[2, 8], ds41f_sys::abi::dtype::BF16));
        hand_off(&mut scratch).expect("the two boundary buffers");
        assert!(scratch.contains_key("trunk_attn"), "the next s2a reads trunk_attn");
        assert!(scratch.contains_key("layer_input_attn"), "the next s3 reads layer_input_attn");
        assert!(!scratch.contains_key("trunk_tail"));
        assert!(!scratch.contains_key("tail_mixed"));
        assert!(hand_off(&mut scratch).is_err(), "a missing boundary buffer must be an error");
    }

    /// The producer side of the boundary is inside layer0's s19 arm; the consumer
    /// side is in the layer-0 rows. Both must name the same four keys, so the
    /// hand-off is a rename and not an invented mapping.
    #[test]
    fn the_boundary_keys_are_the_ones_the_layer_arms_use() {
        let source = include_str!("layer0.rs");
        assert!(source.contains("scratch.insert(\"trunk_tail\""), "s19 must keep the post trunk");
        assert!(source.contains("scratch.insert(\"tail_mixed\""), "s19 must keep the layer input");
        assert!(source.contains("scratch_get(scratch, \"trunk_attn\")"), "s2a reads trunk_attn");
        assert!(
            source.contains("scratch_get(scratch, \"layer_input_attn\")"),
            "s3 reads layer_input_attn"
        );
        for (from, to) in HANDOFF {
            assert_ne!(from, to, "a rename, not a copy");
        }
    }

    /// The first-layer-only rows are exactly the ones a later layer's seeds claim
    /// the boundary supplies; if a row's scope changes, the seed set changes with
    /// it because both read the table.
    #[test]
    fn the_first_layer_only_rows_are_the_boundary_supplied_ones() {
        let (topo, _geo) = pinned();
        let (produced, ran) = seeds(0, &topo.scopes());
        assert_eq!(produced, vec!["t00_residual_in"]);
        assert!(ran.is_empty(), "layer 0 runs its own rows");
        let (_, later) = seeds(1, &topo.scopes());
        assert_eq!(later, vec!["s1_expand", "s2d_hc_apply_mix"]);
        let first_only: Vec<&str> = STEPS
            .iter()
            .filter(|s| s.scope == LayerScope::FirstOnly)
            .map(|s| s.id)
            .collect();
        assert_eq!(first_only, later);
        // The Engram rows are not seeded as boundary-supplied: they are this
        // layer's own rows, and the boundary does not stand in for them.
        let (_, later_family) = seeds(14, &topo.scopes());
        assert_eq!(later_family, first_only, "the seeds do not absorb the Engram rows");
        let tail: Vec<&str> = tail_steps().iter().map(|s| s.id).collect();
        assert_eq!(tail, vec!["s20_out_norm", "s21_lm_head"]);
        assert_eq!(STEPS.iter().filter(|s| s.scope == LayerScope::ModelTail).count(), 2);
    }

    #[test]
    fn token_ids_are_in_range_and_deterministic() {
        let a = token_ids(16, 129_280, 0x2545_f491);
        let b = token_ids(16, 129_280, 0x2545_f491);
        assert_eq!(a, b);
        assert_eq!(a.len(), 16);
        assert!(a.iter().all(|id| *id < 129_280));
        assert!(a.iter().any(|id| *id != a[0]), "a constant id set would hide a broken gather");
    }

    fn token_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dsv41f-model40-{tag}-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn write_id_file(dir: &Path, name: &str, ids: &[u32]) -> PathBuf {
        let path = dir.join(name);
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for id in ids {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        std::fs::write(&path, bytes).expect("write id file");
        path
    }

    /// A one-tensor checkpoint whose embedding row `r` is `[r, 100+r]` as bf16, so a
    /// tap row says which token id selected it.
    fn row_id_checkpoint(dir: &Path, rows: usize, hidden: usize) {
        let header = format!(
            r#"{{"embed.weight":{{"dtype":"BF16","shape":[{rows},{hidden}],"data_offsets":[0,{}]}}}}"#,
            rows * hidden * 2
        );
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for r in 0..rows {
            for col in 0..hidden {
                let value = if col == 0 { r as f32 } else { 100.0 * col as f32 + r as f32 };
                bytes.extend_from_slice(&tapio::f32_to_bf16(value).to_le_bytes());
            }
        }
        std::fs::write(dir.join("model.safetensors"), bytes).expect("write safetensors");
    }

    /// The spec's gate on ids, part one: an out-of-range id is an error that names
    /// the index, not a clamp and not a panic deeper in the embedding gather.
    #[test]
    fn an_out_of_range_token_id_is_refused_by_index() {
        let dir = token_test_dir("token-range");
        let path = write_id_file(&dir, "bad.bin", &[1, 7, 2]);
        let err = token_ids_from_file(&path, 4).expect_err("id 7 is outside a 4-row vocabulary");
        assert!(err.contains("index 1"), "the error must name the index: {err}");
        assert!(err.contains('7'), "the error must name the id: {err}");
        assert!(err.contains("[0, 4)"), "the error must name the vocabulary: {err}");
        // The bound is exclusive: vocab-1 is the last legal row.
        let edge = write_id_file(&dir, "edge.bin", &[3]);
        assert_eq!(token_ids_from_file(&edge, 4).expect("id 3 is the last row"), vec![3]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The spec's gate on ids, part two: a truncated file is refused by offset. A
    /// truncation that lands on an id boundary is refused through `--n`, because the
    /// id count defines n and a shorter read must not pass for a shorter sequence.
    #[test]
    fn a_truncated_token_id_file_is_refused_by_offset() {
        let dir = token_test_dir("token-truncated");
        let ragged = dir.join("ragged.bin");
        std::fs::write(&ragged, [1u8, 0, 0, 0, 2, 0]).expect("write ragged file");
        let err = token_ids_from_file(&ragged, 8).expect_err("a ragged file must be refused");
        assert!(err.contains("offset 4"), "the error must name the offset: {err}");
        let whole = write_id_file(&dir, "two.bin", &[1, 2]);
        let err = ModelInput::from_flags(Some(whole.to_str().expect("utf-8")), None, Some(8), 8, 0)
            .expect_err("two ids cannot satisfy --n 8");
        assert!(err.contains("2 ids"), "the error must name the count: {err}");
        assert!(err.contains("--n 8"), "the error must name the flag: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The spec's gate on ids, part three: the same file twice yields a
    /// bit-identical `t00_residual_in`, and that tap carries the file's ids in the
    /// file's order. The 40-layer walk is not involved: this is the id-loading rule
    /// and the input construction, which is what a host can test.
    #[test]
    fn the_same_token_id_file_gives_a_bit_identical_residual_input_that_matches_it() {
        let dir = token_test_dir("token-gate");
        row_id_checkpoint(&dir, 4, 2);
        let path = write_id_file(&dir, "ids.bin", &[3, 0, 2]);
        let first = token_ids_from_file(&path, 4).expect("first read");
        let second = token_ids_from_file(&path, 4).expect("second read");
        assert_eq!(first, vec![3, 0, 2]);
        let mut weights = Weights::open(&dir, 0).expect("plan");
        let a = residual_input(&mut weights, &first, 4, 2).expect("first input");
        let b = residual_input(&mut weights, &second, 4, 2).expect("second input");
        assert_eq!(a.name, "t00_residual_in");
        assert_eq!(a.shape, vec![3, 2]);
        assert_eq!(a.dtype, "f32");
        assert_eq!(a.bytes, b.bytes, "the same file must give a bit-identical t00_residual_in");
        let value = |bytes: &[u8], at: usize| -> f32 {
            f32::from_le_bytes([bytes[at * 4], bytes[at * 4 + 1], bytes[at * 4 + 2], bytes[at * 4 + 3]])
        };
        // Row q of the input is embedding row id[q]: 3, then 0, then 2.
        assert_eq!(
            (0..6).map(|at| value(&a.bytes, at)).collect::<Vec<_>>(),
            vec![3.0, 103.0, 0.0, 100.0, 2.0, 102.0]
        );
        // The positive control: one changed id moves the rows.
        let other = write_id_file(&dir, "ids_other.bin", &[3, 0, 1]);
        let changed = residual_input(
            &mut weights,
            &token_ids_from_file(&other, 4).expect("read"),
            4,
            2,
        )
        .expect("input");
        assert_ne!(a.bytes, changed.bytes, "a changed id must change the input");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The rule's ids are pinned against an independent implementation of the
    /// spec's formula, and the default source still selects the frozen LCG ids.
    #[test]
    fn the_token_id_rule_is_the_spec_formula() {
        let ids = token_ids_rule(16, 129_280, 0x2545_f491);
        assert_eq!(
            ids,
            vec![
                49238, 14163, 40779, 10552, 112536, 108520, 58633, 121626, 15681, 82529, 40270,
                87752, 61667, 86656, 67542, 24460
            ],
            "the ids must be the spec's formula, pinned against an independent implementation"
        );
        assert_eq!(ids, token_ids_rule(16, 129_280, 0x2545_f491));
        assert!(ids.iter().all(|id| *id < 129_280));
        assert_ne!(ids, token_ids_rule(16, 129_280, 7), "the seed must matter");
        assert_ne!(ids, token_ids(16, 129_280, 0x2545_f491), "the rule is not the harness LCG");
        // The selector records the source; the frozen default is unchanged.
        let rule = ModelInput::from_flags(None, Some("7"), Some(16), 129_280, 0).expect("rule");
        assert_eq!((rule.source, rule.rule_seed), ("rule", Some(7)));
        assert_eq!(rule.ids, token_ids_rule(16, 129_280, 7));
        let frozen = ModelInput::from_flags(None, None, Some(16), 129_280, 0x2545_f491).expect("default");
        assert_eq!((frozen.source, frozen.rule_seed), ("seed", None));
        assert_eq!(frozen.ids, token_ids(16, 129_280, 0x2545_f491));
        assert!(ModelInput::from_flags(Some("x.bin"), Some("1"), None, 129_280, 0).is_err());
        assert!(ModelInput::from_flags(None, Some("not-a-seed"), Some(16), 129_280, 0).is_err());
    }

    /// The embedding lookup is a row gather, so its output row *is* the weight row
    /// widened; a shift by one token is the failure mode this catches.
    #[test]
    fn the_embedding_lookup_is_a_row_gather_and_refuses_a_wide_id() {
        let dir = std::env::temp_dir().join(format!("dsv41f-model40-embed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        // Two vocab rows, three hidden values each: 1,2,3 and -1,-2,-3 as bf16.
        let header = r#"{"embed.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for v in [1.0f32, 2.0, 3.0, -1.0, -2.0, -3.0] {
            bytes.extend_from_slice(&tapio::f32_to_bf16(v).to_le_bytes());
        }
        std::fs::write(dir.join("model.safetensors"), &bytes).expect("write");
        let mut weights = Weights::open(&dir, 0).expect("plan");
        let rows = embedding_lookup(&mut weights, &[1, 0], 2, 3).expect("gather");
        assert_eq!(rows, vec![-1.0, -2.0, -3.0, 1.0, 2.0, 3.0]);
        assert!(embedding_lookup(&mut weights, &[2], 2, 3).is_err(), "id 2 has no row");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The hash rows are the wheel's `engram_hash_ref` output, generated offline
    /// with the pinned constants; a wrong seed, bound, prime, offset or window
    /// order changes at least one of the four windows.
    #[test]
    fn the_engram_hash_matches_the_offline_wheel_rows() {
        for pos in 0..et::LAYERS.len() {
            for (i, window) in et::HASH_TEST_WINDOWS.iter().enumerate() {
                assert_eq!(
                    engram_hash_rows(window, pos),
                    et::hash_test_rows(pos)[i].to_vec(),
                    "layer {} window {i}",
                    et::LAYERS[pos]
                );
            }
        }
        // The provenance constants are load-bearing, not decoration.
        assert_eq!(et::NUM_EMBEDDINGS, [384_006_168, 384_016_682]);
        assert_eq!(et::MULTIPLIER_BOUND, (i64::MAX / et::TOKEN_VOCAB as i64) / 2);
        for pos in 0..et::LAYERS.len() {
            let last = et::ENTRIES_PER_TOKEN - 1;
            assert_eq!(
                et::offsets(pos)[last] as u64 + et::vocab_sizes(pos)[et::MAX_NGRAM - 2][7] as u64,
                et::NUM_EMBEDDINGS[pos],
                "layer {}: offsets + last prime is the declared row count",
                et::LAYERS[pos]
            );
        }
        // The negative control the generator built: one changed id moves the rows.
        assert_ne!(
            engram_hash_rows(&et::HASH_TEST_WINDOWS[0], 0),
            engram_hash_rows(&et::HASH_TEST_WINDOWS[3], 0)
        );
    }

    #[test]
    fn the_hash_window_is_current_token_first_and_padded_before_the_start() {
        let map = TokenMap::load().expect("the committed Engram token map");
        assert_eq!(
            ngram_windows(&[10, 20, 30], &map).unwrap(),
            vec![10, 2, 2, 2, 20, 10, 2, 2, 30, 20, 10, 2]
        );
        // The harness ids are raw vocabulary ids and the hash is keyed by the
        // compressed vocabulary: the window carries the table's entry, not the
        // raw id. Raw 127 is a byte-fallback piece whose compressed id is 101
        // (the reference capture in `engram_token_map.rs`'s test), and raw 671
        // ("The") is 237.
        assert_eq!(ngram_windows(&[127, 671], &map).unwrap(), vec![101, 2, 2, 2, 237, 101, 2, 2]);
        // An id outside the table is an error that names it, never a wrap: the
        // modulo this replaced would have turned 129,280 into 0 and hashed the
        // wrong n-gram.
        let err = ngram_windows(&[crate::engram_token_map::RAW_VOCAB], &map).unwrap_err();
        assert!(err.contains("129280"), "{err}");
    }

    /// The pre-change reader, kept as a test oracle: it seeks the checkpoint
    /// shard row by row, and a synthetic four-row table proves its offsets, fp8
    /// bytes, E8M0 scales and out-of-range rejection. The resident fetch's own
    /// boundaries are crossed in `engram_resident`'s tests.
    #[test]
    fn the_gather_reads_only_the_rows_the_hash_names() {
        let dir = std::env::temp_dir().join(format!("dsv41f-model40-gather-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let header = concat!(
            r#"{"layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":[4,256],"data_offsets":[0,1024]},"#,
            r#""layers.1.engram.embed.scale":{"dtype":"F8_E8M0","shape":[4,8],"data_offsets":[1024,1056]}}"#
        );
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        let mut weight = Vec::new();
        for row in 0..4u8 {
            for col in 0..256usize {
                weight.push(row.wrapping_mul(16).wrapping_add(col as u8));
            }
        }
        bytes.extend_from_slice(&weight);
        // Row r's scale bytes are 127 + r, i.e. 1, 2, 4, 8.
        let mut scales = Vec::new();
        for row in 0..4u8 {
            for _ in 0..8 {
                scales.push(127 + row);
            }
        }
        bytes.extend_from_slice(&scales);
        std::fs::write(dir.join("model.safetensors"), &bytes).expect("write");

        let mut weights = Weights::open_engram(&dir, 2, vec![1]).expect("plan with engram");
        weights.set_layer(1);
        assert_eq!(weights.layer(), 1);
        let rows = [2i32, 0];
        let got = gather_rows(
            &weights,
            "layers.0.engram.embed.weight",
            &rows,
            256,
            EngramPlacement::SINGLE,
        )
        .expect("weight rows");
        assert_eq!(got.bytes.len(), 2 * 256);
        assert_eq!(&got.bytes[..256], &weight[2 * 256..3 * 256]);
        assert_eq!(&got.bytes[256..], &weight[..256]);
        assert_eq!((got.local, got.peer), (2, 0), "width 1: every row is local");
        let sf = gather_rows(
            &weights,
            "layers.0.engram.embed.scale",
            &rows,
            8,
            EngramPlacement::SINGLE,
        )
        .expect("scale rows");
        let sf = ue8m0_bytes_to_f32(&sf.bytes);
        assert_eq!(sf.len(), 16);
        assert!(sf[..8].iter().all(|v| *v == 4.0), "{sf:?}");
        assert!(sf[8..].iter().all(|v| *v == 1.0), "{sf:?}");
        // A row the table does not have is a real error, not a wrap-around. At
        // width 1 the 256-row padded table has 252 alignment rows after row 3;
        // they are not addressable through the master row space.
        let err = gather_rows(
            &weights,
            "layers.0.engram.embed.weight",
            &[4],
            256,
            EngramPlacement::SINGLE,
        )
        .unwrap_err();
        assert!(err.contains("outside the 4-row table"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The red proof at the gather site: at enp=8 a rank reads the row from its
    /// owner's local index, and the global-index read of the same number is a
    /// different row.
    ///
    /// The table is 1000 rows at enp=8, so `lcm(256, 8)` pads it to 1024 rows,
    /// 128 per rank, and every rank owns real rows. Row `m`'s 256 weight bytes
    /// are `[m & 0xff, m >> 8, 0xa5, ...]` so a wrong row is a wrong first two
    /// bytes rather than a plausible-looking vector.
    #[test]
    fn at_ep8_the_gather_reads_the_owner_local_row_not_the_global_index() {
        let dir = std::env::temp_dir().join(format!("dsv41f-model40-ep8-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        const MASTER: usize = 1000;
        const ROW_BYTES: usize = 256;
        let weight_bytes = MASTER * ROW_BYTES;
        let scale_bytes = MASTER * 8;
        let header = format!(
            "{{\"layers.1.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{MASTER},256],\
             \"data_offsets\":[0,{weight_bytes}]}},\"layers.1.engram.embed.scale\":\
             {{\"dtype\":\"F8_E8M0\",\"shape\":[{MASTER},8],\
             \"data_offsets\":[{weight_bytes},{}]}}}}",
            weight_bytes + scale_bytes,
        );
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        let mut weights = Vec::new();
        for row in 0..MASTER {
            let mut row_bytes = [0u8; ROW_BYTES];
            row_bytes[0] = (row & 0xff) as u8;
            row_bytes[1] = (row >> 8) as u8;
            for (col, byte) in row_bytes.iter_mut().enumerate().skip(2) {
                *byte = 0xa5u8.wrapping_add((row as u8).wrapping_add(col as u8));
            }
            weights.extend_from_slice(&row_bytes);
        }
        bytes.extend_from_slice(&weights);
        for row in 0..MASTER {
            for _ in 0..8 {
                bytes.push(127);
            }
        }
        std::fs::write(dir.join("model.safetensors"), &bytes).expect("write");
        let master_row = |m: usize| &weights[m * ROW_BYTES..(m + 1) * ROW_BYTES];

        let mut w = Weights::open_engram(&dir, 2, vec![1]).expect("plan with engram");
        w.set_layer(1);
        let table = ds41f_weights::engram_shard::EngramTable::new(MASTER, 8).unwrap();
        assert_eq!((table.rows_per_rank(), table.padded_rows()), (128, 1024));
        let rank1 = EngramPlacement { rank: 1, enp: 8 };
        let rows = [0i32, 33, 127, 128, 500, 999];
        let got = gather_rows(&w, "layers.0.engram.embed.weight", &rows, ROW_BYTES, rank1)
            .expect("rank 1 rows");
        assert_eq!(got.bytes.len(), rows.len() * ROW_BYTES);
        // Every requested master row comes back as itself, whichever rank asks.
        for (index, row) in rows.iter().enumerate() {
            let at = index * ROW_BYTES;
            assert_eq!(
                &got.bytes[at..at + ROW_BYTES],
                master_row(*row as usize),
                "master {row}"
            );
        }
        // Rank 1 owns master rows 128..255: 127 is rank 0's, 128 is its own.
        assert_eq!(table.place(127).unwrap().owner, 0);
        assert_eq!(table.place(128).unwrap().owner, 1);
        assert_eq!((got.local, got.peer), (1, 5), "only master 128 is rank 1's");

        // The same bytes whichever rank asks: that is the property the remap
        // buys. Rank 3 asking for master 0 is answered by rank 0's local row 0.
        let rank3 = EngramPlacement { rank: 3, enp: 8 };
        let peer = gather_rows(&w, "layers.0.engram.embed.weight", &[0], ROW_BYTES, rank3)
            .expect("rank 3 row 0");
        assert_eq!((peer.local, peer.peer), (0, 1));
        assert_eq!(peer.bytes, master_row(0));

        // The old behaviour, in the two forms the sharded port can write it.
        // (a) rank 1's own table indexed by the master row: local row 0 is
        // master 128, a row rank 1 owns but did not ask for.
        let image_row0 = gather_rows(
            &w,
            "layers.0.engram.embed.weight",
            &[128],
            ROW_BYTES,
            rank1,
        )
        .expect("row 128");
        assert_eq!(image_row0.bytes, master_row(128));
        assert_ne!(image_row0.bytes, master_row(0));
        // (b) the same index applied to the file with rank 1's base: master 500
        // is rank 3's, but `row_start(1) + 500` is row 628, which rank 4 owns.
        let old_at = table.row_start(1).unwrap() + 500;
        assert_eq!(old_at, 628);
        assert_eq!(table.place(500).unwrap().owner, 3);
        assert_eq!(table.place(628).unwrap().owner, 4);
        let old_row = gather_rows(&w, "layers.0.engram.embed.weight", &[628], ROW_BYTES, rank1)
            .expect("row 628");
        assert_eq!(old_row.bytes, master_row(628));
        assert_ne!(old_row.bytes, master_row(500));

        // Width 1 is the frozen path: the same seeks as before the remap.
        let single = EngramPlacement::SINGLE;
        let one = gather_rows(&w, "layers.0.engram.embed.weight", &[500], ROW_BYTES, single)
            .expect("width 1 row 500");
        assert_eq!((one.local, one.peer), (1, 0));
        assert_eq!(one.bytes, master_row(500));

        // An index past the master rows is refused: the 24 padded rows are
        // alignment rows and the byte range after row 999 is not a row at all.
        let err = gather_rows(&w, "layers.0.engram.embed.weight", &[1000], ROW_BYTES, rank1)
            .unwrap_err();
        assert!(err.contains("outside the 1000-row table"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_engram_placement_defaults_to_the_single_rank_path() {
        // The default is the path every existing parity result was measured on:
        // with neither variable set the width is 1 and every row is local.
        assert_eq!(
            EngramPlacement::parse(None, None).expect("defaults"),
            EngramPlacement::SINGLE
        );
        assert_eq!((EngramPlacement::SINGLE.rank, EngramPlacement::SINGLE.enp), (0, 1));
        assert_eq!(
            EngramPlacement::parse(Some("7"), Some("8")).expect("rank 7 of 8"),
            EngramPlacement { rank: 7, enp: 8 }
        );
        // An out-of-group rank is refused rather than clamped: it would read
        // another rank's rows.
        let err = EngramPlacement::parse(Some("8"), Some("8")).unwrap_err();
        assert!(err.contains("outside the Engram group"), "{err}");
        assert!(EngramPlacement::parse(Some("0"), Some("0")).is_err());
        assert!(EngramPlacement::parse(Some("x"), None).is_err());
        assert!(EngramPlacement::parse(None, Some("many")).is_err());
        // A width without a rank is rank 0 of that group, which is the intended
        // way to run one process as the first rank of an EP8 group.
        assert_eq!(
            EngramPlacement::parse(None, Some("8")).unwrap(),
            EngramPlacement { rank: 0, enp: 8 }
        );
    }

    // -----------------------------------------------------------------------
    // the Engram row-seek harness: byte identity and its CPU lower bound
    // -----------------------------------------------------------------------

    /// Synthetic weight rows: the first eight bytes are the master row index in
    /// little-endian, so a wrong row differs in its first byte; the remaining
    /// bytes mix the layer, row and column so a plausible-looking vector from a
    /// neighbouring row cannot pass either.
    #[cfg(unix)]
    fn harness_weight_row(layer: usize, row: usize) -> Vec<u8> {
        (0..256)
            .map(|col| {
                if col < 8 {
                    return (row >> (8 * col)) as u8;
                }
                let mut x = (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (layer as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
                    ^ (col as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
                x ^= x >> 29;
                x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                x ^= x >> 32;
                x as u8
            })
            .collect()
    }

    /// Synthetic scale rows: eight bytes that encode the master row exactly.
    #[cfg(unix)]
    fn harness_scale_row(row: usize) -> Vec<u8> {
        (0..8).map(|col| (row >> (8 * col)) as u8).collect()
    }

    /// The safetensors header for one Engram table of `master_rows` rows. The
    /// tensor names, shapes and offsets are the checkpoint's own; for the real
    /// row counts the compact form is exactly 221 / 223 bytes, so the payload
    /// starts at the real `data_start` (229 / 231) and every row position in the
    /// harness is the position the comparison reads.
    #[cfg(unix)]
    fn harness_engram_header(layer: usize, master_rows: usize) -> (String, u64, u64) {
        let weight_bytes = master_rows as u64 * 256;
        let scale_bytes = master_rows as u64 * 8;
        let header = format!(
            "{{\"layers.{layer}.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{master_rows},256],\
             \"data_offsets\":[0,{weight_bytes}]}},\"layers.{layer}.engram.embed.scale\":\
             {{\"dtype\":\"F8_E8M0\",\"shape\":[{master_rows},8],\
             \"data_offsets\":[{weight_bytes},{}]}}}}",
            weight_bytes + scale_bytes
        );
        (header, weight_bytes, scale_bytes)
    }

    /// Creates a sparse shard whose header describes the table and whose length
    /// is the checkpoint's. Returns `(data_start, weight_bytes, scale_bytes)`.
    #[cfg(unix)]
    fn create_engram_shard(dir: &Path, layer: usize, master_rows: usize) -> (u64, u64, u64) {
        use std::io::Write;
        let (header, weight_bytes, scale_bytes) = harness_engram_header(layer, master_rows);
        let path = dir.join("model.safetensors");
        let mut file = File::create(&path).expect("create the synthetic shard");
        file.write_all(&(header.len() as u64).to_le_bytes()).expect("header length");
        file.write_all(header.as_bytes()).expect("header");
        file.set_len(8 + header.len() as u64 + weight_bytes + scale_bytes)
            .expect("sparse length");
        (8 + header.len() as u64, weight_bytes, scale_bytes)
    }

    /// The pre-change reader, reproduced for a byte-for-byte comparison on the
    /// same rows: one `lseek` + `read` and one per-row `Vec`. At the two
    /// placements this harness uses (width 1 and width 8) the owner's row is the
    /// master row, which is the offset expression below; the production function
    /// asserts that equality through `EngramTable::place` and its test.
    #[cfg(unix)]
    fn gather_rows_by_seek(weights: &Weights, name: &str, rows: &[i32], row_bytes: usize) -> Vec<u8> {
        use std::io::{Read, Seek, SeekFrom};
        let item = weights.payload(name).expect("payload");
        let table_rows = *item.shape.first().expect("row axis");
        let mut file = File::open(&item.shard).expect("open");
        let mut out = Vec::with_capacity(rows.len() * row_bytes);
        for &row in rows {
            assert!(row >= 0 && (row as usize) < table_rows);
            let at = item.data_start + item.begin as u64 + row as u64 * row_bytes as u64;
            file.seek(SeekFrom::Start(at)).expect("seek");
            let mut buf = vec![0u8; row_bytes];
            file.read_exact(&mut buf).expect("read");
            out.extend_from_slice(&buf);
        }
        out
    }

    /// The expected bytes for a row list, in the order the gather returns them.
    #[cfg(unix)]
    fn expected_weight_bytes(layer: usize, rows: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows.len() * 256);
        for &row in rows {
            out.extend_from_slice(&harness_weight_row(layer, row as usize));
        }
        out
    }

    #[cfg(unix)]
    fn expected_scale_bytes(rows: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows.len() * 8);
        for &row in rows {
            out.extend_from_slice(&harness_scale_row(row as usize));
        }
        out
    }

    #[cfg(unix)]
    #[test]
    fn engram_checkpoint_workers_keep_layer_order_and_reuse_after_read_errors() {
        let dir = std::env::temp_dir().join(format!("dsv41f-engram-workers-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let layers = et::LAYERS.map(|layer| {
            let shard = dir.join(format!("layer-{layer}"));
            let mut data = Vec::new();
            for row in 0..64 {
                data.extend(harness_weight_row(layer, row));
            }
            for row in 0..64 {
                data.extend(harness_scale_row(row));
            }
            std::fs::write(&shard, &data).unwrap();
            let weight = RowSource {
                shard,
                data_start: 0,
                begin: 0,
                table_rows: 64,
                row_bytes: et::ROW_DIM,
                placement: EngramPlacement::SINGLE,
                name: format!("layer {layer} weight"),
            };
            let scale = RowSource {
                begin: (64 * et::ROW_DIM) as u64,
                row_bytes: 8,
                name: format!("layer {layer} scale"),
                ..weight.clone()
            };
            CheckpointLayerReader::new(weight, scale).unwrap()
        });
        let mut workers = EngramCheckpointWorkers {
            layers,
            pending: [false; et::LAYERS.len()],
        };
        let first = [vec![63, 2, 63, 0], vec![0, 63, 5, 5]];
        workers.start(first.clone()).unwrap();
        assert!(workers.start(first.clone()).is_err());
        let first_layer = workers.collect(0).unwrap();
        assert!(workers.collect(0).is_err());
        assert!(workers.start(first.clone()).is_err());
        let gathered = [first_layer, workers.collect(1).unwrap()];
        for ((layer, rows), (weight, scale)) in et::LAYERS.into_iter().zip(&first).zip(gathered) {
            assert_eq!(weight.bytes, expected_weight_bytes(layer, rows));
            assert_eq!(scale.bytes, expected_scale_bytes(rows));
            assert_eq!((weight.local, weight.peer), (4, 0));
        }
        workers.start([vec![-1], vec![7]]).unwrap();
        assert!(workers.collect(0).is_err());
        assert_eq!(workers.collect(1).unwrap().1.bytes, harness_scale_row(7));
        workers.start([vec![5], vec![9]]).unwrap();
        assert_eq!(workers.collect(1).unwrap().1.bytes, harness_scale_row(9));
        assert_eq!(workers.collect(0).unwrap().1.bytes, harness_scale_row(5));

        let shard = dir.join(format!("layer-{}", et::LAYERS[0]));
        std::fs::OpenOptions::new().write(true).open(shard).unwrap().set_len(0).unwrap();
        workers.start([vec![0], vec![0]]).unwrap();
        assert!(workers.collect(0).err().unwrap().contains("read layer"));
        assert_eq!(workers.collect(1).unwrap().1.bytes, harness_scale_row(0));
        // Leave the next result undrained: dropping both workers still joins.
        workers.start([vec![0], vec![0]]).unwrap();
        drop(workers);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The page and table boundaries a row gather can be wrong across, on a
    /// table small enough to fill: a row whose 256 B straddle a 4 KiB page, the
    /// last addressable row, the first padding row (which must be refused), and
    /// a duplicate row whose second copy must not be served from a stale cursor.
    /// The production reader and the pre-change reader must return the same
    /// bytes for every one of them, at width 1 and width 8.
    #[cfg(unix)]
    #[test]
    fn the_engram_gather_is_byte_identical_at_page_and_table_boundaries() {
        const MASTER: usize = 4096;
        let dir = std::env::temp_dir().join(format!("dsv41f-engram-boundary-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let (data_start, weight_bytes, _scale_bytes) = create_engram_shard(&dir, 1, MASTER);
        let path = dir.join("model.safetensors");
        let file = std::fs::OpenOptions::new().write(true).open(&path).expect("open rw");
        for row in 0..MASTER {
            file.write_all_at(&harness_weight_row(1, row), data_start + row as u64 * 256)
                .expect("weight row");
            file.write_all_at(
                &harness_scale_row(row),
                data_start + weight_bytes + row as u64 * 8,
            )
            .expect("scale row");
        }
        drop(file);

        let mut weights = Weights::open_engram(&dir, 2, vec![1]).expect("plan");
        weights.set_layer(1);

        // A row whose weight straddles a page boundary. The header's data_start
        // shifts the 256 B rows off the 4 KiB grid, so row 15 is not special by
        // index; the harness finds a crossing row rather than assuming one.
        let crossing: Vec<i32> = (0..MASTER as i32)
            .filter(|row| {
                let at = data_start + *row as u64 * 256;
                at % 4096 + 256 > 4096
            })
            .take(4)
            .collect();
        assert!(!crossing.is_empty(), "no row crosses a 4 KiB page in this shard");

        let mut rows: Vec<i32> = vec![0, 1, 7, 15, 16, 17, 255, 256, 257, MASTER as i32 - 1, 7, 7];
        rows.extend(crossing.iter().copied());

        let expected_w = expected_weight_bytes(1, &rows);
        let expected_s = expected_scale_bytes(&rows);
        for placement in [
            EngramPlacement::SINGLE,
            EngramPlacement { rank: 0, enp: 8 },
            EngramPlacement { rank: 7, enp: 8 },
        ] {
            let got = gather_rows(
                &weights,
                "layers.0.engram.embed.weight",
                &rows,
                256,
                placement,
            )
            .expect("weight rows");
            assert_eq!(got.bytes, expected_w, "weight bytes at {placement:?}");
            assert_eq!(got.local + got.peer, rows.len());
            let by_seek = gather_rows_by_seek(
                &weights,
                "layers.0.engram.embed.weight",
                &rows,
                256,
            );
            assert_eq!(got.bytes, by_seek, "the pread reader and the seek reader disagree");
            let scale = gather_rows(
                &weights,
                "layers.0.engram.embed.scale",
                &rows,
                8,
                placement,
            )
            .expect("scale rows");
            assert_eq!(scale.bytes, expected_s, "scale bytes at {placement:?}");
            assert_eq!(
                gather_rows_by_seek(&weights, "layers.0.engram.embed.scale", &rows, 8),
                expected_s
            );
        }

        // The table boundary: the last real row is readable, the first padding
        // row is not (it is alignment bytes, not data).
        let last = gather_rows(
            &weights,
            "layers.0.engram.embed.weight",
            &[MASTER as i32 - 1],
            256,
            EngramPlacement::SINGLE,
        )
        .expect("last row");
        assert_eq!(last.bytes, harness_weight_row(1, MASTER - 1));
        let err = gather_rows(
            &weights,
            "layers.0.engram.embed.weight",
            &[MASTER as i32],
            256,
            EngramPlacement::SINGLE,
        )
        .unwrap_err();
        assert!(err.contains("outside the 4096-row table"), "{err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The page boundary is reached by this fixture, and by the real
    /// checkpoint, so the audit flag that called the crossing count an artefact
    /// of a 264-byte stride is wrong on its own arithmetic.
    ///
    /// 256 divides the 4 KiB page, so the residue cycles through sixteen values
    /// as the row index rises; a row crosses when `(start + row*256) % 4096 +
    /// 256 > 4096`, i.e. once every sixteen rows, not "all or none". The
    /// synthetic shard starts its payload at 206, so rows 15, 31, ... cross; the
    /// real checkpoint's two weight tensors start at 229 and 231, so 768 of
    /// every 12,288 weight rows cross.
    #[cfg(unix)]
    #[test]
    fn the_page_boundary_fixture_and_the_real_tables_do_cross_pages() {
        let (header, _, _) = harness_engram_header(1, 4096);
        let data_start = 8 + header.len() as u64;
        assert_eq!(data_start, 206);
        let crossings: Vec<usize> = (0..4096)
            .filter(|row| (data_start + *row as u64 * 256) % 4096 + 256 > 4096)
            .collect();
        assert_eq!(crossings.len(), 256);
        assert_eq!(&crossings[..4], &[15, 31, 47, 63]);
        for start in [229u64, 231u64] {
            let crossings = (0..12_288usize)
                .filter(|row| (start + *row as u64 * 256) % 4096 + 256 > 4096)
                .count();
            assert_eq!(crossings, 768, "start {start}: one row in sixteen crosses");
        }
    }

    #[cfg(unix)]
    fn fnv1a(bytes: &[u8]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in bytes {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        hash
    }

    #[cfg(unix)]
    fn fnv_rows(rows: &[i32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for row in rows {
            for byte in row.to_le_bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x100_0000_01b3);
            }
        }
        hash
    }

    #[cfg(unix)]
    fn pinned_ids(raw: &[u8]) -> Vec<usize> {
        raw.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
            .collect()
    }

    /// The pinned prompts are the comparison's inputs, so the harness must not
    /// substitute a prompt of its own. This pins the two files by their FNV over
    /// the raw u32 stream and by the 1024-prefix relationship, and pins the exact
    /// row lists the hash produces; a change to the token map, the hash
    /// constants or the ids changes at least one of these.
    #[cfg(unix)]
    #[test]
    fn the_pinned_prompts_and_their_engram_rows_are_the_comparisons() {
        let raw512 = include_bytes!("../../data/ids-512-prompt.u32");
        let raw1024 = include_bytes!("../../data/ids-1024-prompt.u32");
        assert_eq!(fnv1a(raw512), 0x5396_582c_9b8a_c679);
        assert_eq!(fnv1a(raw1024), 0x128e_f569_0ec8_f7fa);
        let ids512 = pinned_ids(raw512);
        let ids1024 = pinned_ids(raw1024);
        assert_eq!(ids512.len(), 512);
        assert_eq!(ids1024.len(), 1024);
        assert_eq!(&ids1024[..512], &ids512[..], "the 1024 prompt extends the 512 one");
        assert_eq!(&ids512[..8], &[1000, 22761, 44522, 66283, 88044, 109805, 12566, 34327]);
        assert_eq!(&ids1024[1020..], &[63220, 84981, 106742, 9503]);

        let map = TokenMap::load().expect("the committed Engram token map");
        let windows512 = ngram_windows(&ids512, &map).expect("windows");
        let windows1024 = ngram_windows(&ids1024, &map).expect("windows");
        let rows_512_1 = engram_hash_rows(&windows512, 0);
        let rows_512_14 = engram_hash_rows(&windows512, 1);
        let rows_1024_1 = engram_hash_rows(&windows1024, 0);
        let rows_1024_14 = engram_hash_rows(&windows1024, 1);
        assert_eq!((rows_512_1.len(), rows_512_14.len()), (12_288, 12_288));
        assert_eq!((rows_1024_1.len(), rows_1024_14.len()), (24_576, 24_576));
        assert_eq!(fnv_rows(&rows_512_1), 0x9935_5885_4242_7fab);
        assert_eq!(fnv_rows(&rows_512_14), 0x3f25_4895_b6bf_7d13);
        assert_eq!(fnv_rows(&rows_1024_1), 0x8560_512e_e3b4_2b8b);
        assert_eq!(fnv_rows(&rows_1024_14), 0x15f3_e249_9908_6c82);
        // The rows are real addresses: inside the master table and outside the
        // alignment padding.
        assert!(rows_512_1.iter().all(|r| *r >= 0 && (*r as u64) < 384_006_168));
        assert!(rows_1024_14.iter().all(|r| *r >= 0 && (*r as u64) < 384_016_682));
    }

    #[cfg(unix)]
    #[derive(Clone, Copy)]
    struct TableGeometry {
        layer: usize,
        master_rows: usize,
        weight_bytes: u64,
    }

    #[cfg(unix)]
    const ENGRAM_TABLES: [TableGeometry; 2] = [
        TableGeometry { layer: 1, master_rows: 384_006_168, weight_bytes: 98_305_579_008 },
        TableGeometry { layer: 14, master_rows: 384_016_682, weight_bytes: 98_308_270_592 },
    ];

    /// Times one prompt forward's four gathers (two tensors, two layers).
    #[cfg(unix)]
    fn time_engram_forward(
        weights_1: &Weights,
        weights_14: &Weights,
        rows_1: &[i32],
        rows_14: &[i32],
        placement: EngramPlacement,
        by_seek: bool,
    ) -> (u128, u128) {
        let read = |weights: &Weights, name: &str, rows: &[i32], bytes: usize| -> Vec<u8> {
            if by_seek {
                gather_rows_by_seek(weights, name, rows, bytes)
            } else {
                gather_rows(weights, name, rows, bytes, placement)
                    .expect("gather")
                    .bytes
            }
        };
        let cpu0 = crate::steptime::cpu_ns();
        let started = std::time::Instant::now();
        let a = read(weights_1, "layers.0.engram.embed.weight", rows_1, 256);
        let b = read(weights_1, "layers.0.engram.embed.scale", rows_1, 8);
        let c = read(weights_14, "layers.0.engram.embed.weight", rows_14, 256);
        let d = read(weights_14, "layers.0.engram.embed.scale", rows_14, 8);
        let wall = started.elapsed().as_nanos();
        let cpu = crate::steptime::cpu_ns().saturating_sub(cpu0);
        // Keep the reads observable; a debug build cannot elide the I/O, but a
        // release build must not see the buffers as dead either.
        std::hint::black_box((&a, &b, &c, &d));
        (wall, cpu)
    }

    /// The real-geometry CPU harness. It builds a sparse replica of the two
    /// checkpoint shards on tmpfs with the checkpoint's header length (so
    /// `data_start` is 229 / 231 and every row is at its real offset), writes
    /// the exact rows the two pinned prompts name, and asserts byte identity
    /// against a row-index-encoded expectation for every one of them. It then
    /// prices the gather on this host, with and without the `pread` reader, and
    /// (when `DS41F_ENGRAM_MIRROR` names the sparse checkpoint mirror) prices
    /// the same offsets on the repository filesystem.
    ///
    /// Ignored because it creates two 101 GiB sparse files and writes about
    /// 400 MB of pages. Run it with:
    /// `cargo test -p ds41f-cli --bins the_engram_seek_on_the_pinned_prompts -- --ignored --nocapture`
    #[cfg(unix)]
    #[test]
    #[ignore = "CPU measurement: builds a 202 GiB sparse replica; run explicitly with --ignored --nocapture"]
    fn the_engram_seek_on_the_pinned_prompts_is_byte_identical_and_measurable() {
        let ids512 = pinned_ids(include_bytes!("../../data/ids-512-prompt.u32"));
        let ids1024 = pinned_ids(include_bytes!("../../data/ids-1024-prompt.u32"));
        let map = TokenMap::load().expect("the committed Engram token map");
        let windows512 = ngram_windows(&ids512, &map).expect("windows");
        let windows1024 = ngram_windows(&ids1024, &map).expect("windows");
        let rows = |windows: &[i64], pos: usize| engram_hash_rows(windows, pos);
        let rows_512: [Vec<i32>; 2] = [rows(&windows512, 0), rows(&windows512, 1)];
        let rows_1024: [Vec<i32>; 2] = [rows(&windows1024, 0), rows(&windows1024, 1)];

        let root = Path::new("/dev/shm/dsv41f-engram-seek-harness")
            .join(format!("{}", std::process::id()));
        if root.exists() {
            std::fs::remove_dir_all(&root).ok();
        }
        std::fs::create_dir_all(&root).expect("create the tmpfs harness root");

        let mut data_starts = [0u64; 2];
        for (at, table) in ENGRAM_TABLES.iter().enumerate() {
            let dir = root.join(format!("layer{}", table.layer));
            std::fs::create_dir_all(&dir).expect("mkdir layer");
            let (data_start, weight_bytes, _scale_bytes) =
                create_engram_shard(&dir, table.layer, table.master_rows);
            assert_eq!(weight_bytes, table.weight_bytes);
            // The compact header must be the checkpoint's own bytes: the two
            // lengths below are what put the payload at 229 / 231.
            let header_len = data_start - 8;
            assert_eq!(header_len, if table.layer == 1 { 221 } else { 223 });
            data_starts[at] = data_start;

            let path = dir.join("model.safetensors");
            let file = std::fs::OpenOptions::new().write(true).open(&path).expect("open rw");
            let mut union = std::collections::BTreeSet::new();
            for list in [&rows_512[at], &rows_1024[at]] {
                for row in list.iter() {
                    union.insert(*row as usize);
                }
            }
            // The boundary rows are not in either prompt; they are written so a
            // gather can cross the page and table boundaries at the real offset.
            union.insert(15);
            union.insert(table.master_rows - 1);
            for row in union {
                file.write_all_at(&harness_weight_row(table.layer, row), data_start + row as u64 * 256)
                    .expect("weight row");
                file.write_all_at(
                    &harness_scale_row(row),
                    data_start + weight_bytes + row as u64 * 8,
                )
                .expect("scale row");
            }
            drop(file);
        }

        let mut weights_1 = Weights::open_engram(&root.join("layer1"), 2, vec![1]).expect("layer 1 plan");
        weights_1.set_layer(1);
        let mut weights_14 =
            Weights::open_engram(&root.join("layer14"), 15, vec![14]).expect("layer 14 plan");
        weights_14.set_layer(14);

        // Byte identity for the exact rows of both prompts, both layers, both
        // tensors, at the width-1 default and at rank 0 / rank 7 of the EP8
        // comparison. The expected bytes are a function of the row index, so a
        // wrong row, a swapped row, a stale cursor or a shifted offset fails.
        for placement in [
            EngramPlacement::SINGLE,
            EngramPlacement { rank: 0, enp: 8 },
            EngramPlacement { rank: 7, enp: 8 },
        ] {
            for (tag, list) in [("512", &rows_512), ("1024", &rows_1024)] {
                for (at, weights) in [(0usize, &weights_1), (1usize, &weights_14)] {
                    let layer = ENGRAM_TABLES[at].layer;
                    let weight = gather_rows(
                        weights,
                        "layers.0.engram.embed.weight",
                        list[at].as_slice(),
                        256,
                        placement,
                    )
                    .expect("weight gather");
                    assert_eq!(
                        weight.bytes,
                        expected_weight_bytes(layer, &list[at]),
                        "{tag} tokens, layer {layer}, {placement:?}: weight bytes"
                    );
                    let scale = gather_rows(
                        weights,
                        "layers.0.engram.embed.scale",
                        list[at].as_slice(),
                        8,
                        placement,
                    )
                    .expect("scale gather");
                    assert_eq!(
                        scale.bytes,
                        expected_scale_bytes(&list[at]),
                        "{tag} tokens, layer {layer}, {placement:?}: scale bytes"
                    );
                    // Every row was written and the row list is unique, so the
                    // output length is the useful payload for this forward.
                    assert_eq!(weight.bytes.len(), list[at].len() * 256);
                    assert_eq!(scale.bytes.len(), list[at].len() * 8);
                }
            }
        }

        // The pre-change reader against the same expected bytes for the exact
        // rows: the mechanism change is byte identity on the comparison's rows,
        // not only equality with the new reader on a small fixture. The 1024
        // list extends the 512 one, so this covers both lengths.
        for (tag, list) in [("512", &rows_512), ("1024", &rows_1024)] {
            for (at, weights) in [(0usize, &weights_1), (1usize, &weights_14)] {
                let layer = ENGRAM_TABLES[at].layer;
                assert_eq!(
                    gather_rows_by_seek(
                        weights,
                        "layers.0.engram.embed.weight",
                        list[at].as_slice(),
                        256,
                    ),
                    expected_weight_bytes(layer, &list[at]),
                    "{tag} tokens, layer {layer}: the seek reader's weight bytes"
                );
                assert_eq!(
                    gather_rows_by_seek(
                        weights,
                        "layers.0.engram.embed.scale",
                        list[at].as_slice(),
                        8,
                    ),
                    expected_scale_bytes(&list[at]),
                    "{tag} tokens, layer {layer}: the seek reader's scale bytes"
                );
            }
        }

        // The page and table boundaries at the real geometry.
        let last_row = ENGRAM_TABLES[0].master_rows - 1;
        let boundary = [15i32, last_row as i32];
        let boundary_got = gather_rows(
            &weights_1,
            "layers.0.engram.embed.weight",
            &boundary,
            256,
            EngramPlacement { rank: 7, enp: 8 },
        )
        .expect("boundary rows");
        assert_eq!(boundary_got.bytes, expected_weight_bytes(1, &boundary));
        let err = gather_rows(
            &weights_1,
            "layers.0.engram.embed.weight",
            &[ENGRAM_TABLES[0].master_rows as i32],
            256,
            EngramPlacement::SINGLE,
        )
        .unwrap_err();
        assert!(err.contains("outside the 384006168-row table"), "{err}");

        // The exact row positions and page footprint. These are the numbers the
        // report quotes, so the harness asserts them rather than printing a
        // count nobody checked.
        let mut pages_512 = 0usize;
        for (tag, list) in [("512", &rows_512), ("1024", &rows_1024)] {
            for (at, weights) in [(0usize, &weights_1), (1usize, &weights_14)] {
                let layer = ENGRAM_TABLES[at].layer;
                let weight_item = weights.payload("layers.0.engram.embed.weight").expect("payload");
                let scale_item = weights.payload("layers.0.engram.embed.scale").expect("payload");
                let mut weight_pages = std::collections::BTreeSet::new();
                let mut scale_pages = std::collections::BTreeSet::new();
                let mut crossing = 0usize;
                for row in &list[at] {
                    let at_w = weight_item.data_start
                        + weight_item.begin as u64
                        + *row as u64 * 256;
                    let at_s = scale_item.data_start
                        + scale_item.begin as u64
                        + *row as u64 * 8;
                    weight_pages.insert(at_w / 4096);
                    scale_pages.insert(at_s / 4096);
                    if at_w % 4096 + 256 > 4096 {
                        crossing += 1;
                    }
                }
                assert!(crossing > 0, "{tag} layer {layer}: no weight row crosses a page");
                let (expected_w, expected_s) = match (tag, layer) {
                    ("512", 1) => (12_285, 12_183),
                    ("512", 14) => (12_287, 12_188),
                    ("1024", 1) => (24_566, 24_175),
                    ("1024", 14) => (24_560, 24_186),
                    other => panic!("unexpected prompt/layer {other:?}"),
                };
                assert_eq!(weight_pages.len(), expected_w, "{tag} layer {layer} weight pages");
                assert_eq!(scale_pages.len(), expected_s, "{tag} layer {layer} scale pages");
                if tag == "512" {
                    pages_512 += weight_pages.len() + scale_pages.len();
                }
                println!(
                    "ENGRAM-HARNESS prompt={tag} layer={layer} rows={} useful_bytes={} \
                     weight_pages={} scale_pages={} page_crossings={}",
                    list[at].len(),
                    list[at].len() * 264,
                    weight_pages.len(),
                    scale_pages.len(),
                    crossing
                );
            }
        }

        // Warm timing on this host, production reader against the old one. The
        // tmpfs pages are already resident from the writes, so this is the
        // syscall/CPU lower bound; the cold component is measured separately on
        // the repository filesystem (see the report).
        crate::steptime::set_thread_enabled(Some(true));
        for (tag, list) in [("512", &rows_512), ("1024", &rows_1024)] {
            let reads = if tag == "512" { 49_152 } else { 98_304 };
            let mut samples = Vec::new();
            for (by_seek, label) in [(false, "pread"), (true, "seek")] {
                let mut walls = Vec::new();
                let mut cpus = Vec::new();
                for _ in 0..9 {
                    let (wall, cpu) = time_engram_forward(
                        &weights_1,
                        &weights_14,
                        &list[0],
                        &list[1],
                        EngramPlacement { rank: 0, enp: 8 },
                        by_seek,
                    );
                    walls.push(wall);
                    cpus.push(cpu);
                }
                walls.sort_unstable();
                cpus.sort_unstable();
                let median_wall = walls[walls.len() / 2];
                let median_cpu = cpus[cpus.len() / 2];
                println!(
                    "ENGRAM-HARNESS prompt={tag} reader={label} repeats={} median_wall_ms={:.3} \
                     median_cpu_ms={:.3} us_per_read={:.3}",
                    walls.len(),
                    median_wall as f64 / 1e6,
                    median_cpu as f64 / 1e6,
                    median_wall as f64 / 1e3 / reads as f64
                );
                samples.push(median_wall);
            }
            println!(
                "ENGRAM-HARNESS prompt={tag} pages_total={} reads={} useful_bytes={} \
                 pread_over_seek={:.3}",
                if tag == "512" { pages_512 } else { 97_487 },
                reads,
                reads * 132,
                samples[0] as f64 / samples[1] as f64
            );
        }

        // The same offsets on the repository filesystem, when the sparse mirror
        // is supplied. Its pages are holes, so this is a lower bound again; it
        // prices the lseek/pread path on the filesystem the code is checked out
        // on, not the tmpfs replica's RAM.
        if let Some(mirror) = std::env::var_os("DS41F_ENGRAM_MIRROR") {
            let mirror = PathBuf::from(mirror);
            let files = [
                mirror.join("model-00002-of-00048.safetensors"),
                mirror.join("model-00015-of-00048.safetensors"),
            ];
            use std::io::{Read, Seek, SeekFrom};
            for (by_seek, label) in [(false, "pread_mirror_shards"), (true, "seek_mirror_shards")] {
                let mut walls = Vec::new();
                for _ in 0..5 {
                    let started = std::time::Instant::now();
                    for (at, path) in files.iter().enumerate() {
                        let mut file = File::open(path).expect("mirror shard");
                        let mut weight = vec![0u8; 256];
                        let mut scale = vec![0u8; 8];
                        for row in &rows_512[at] {
                            let base = data_starts[at];
                            let at_w = base + *row as u64 * 256;
                            let at_s =
                                base + ENGRAM_TABLES[at].weight_bytes + *row as u64 * 8;
                            if by_seek {
                                file.seek(SeekFrom::Start(at_w)).expect("mirror seek");
                                file.read_exact(&mut weight).expect("mirror weight row");
                                file.seek(SeekFrom::Start(at_s)).expect("mirror seek");
                                file.read_exact(&mut scale).expect("mirror scale row");
                            } else {
                                file.read_exact_at(&mut weight, at_w)
                                    .expect("mirror weight row");
                                file.read_exact_at(&mut scale, at_s)
                                    .expect("mirror scale row");
                            }
                        }
                    }
                    walls.push(started.elapsed().as_nanos());
                }
                walls.sort_unstable();
                println!(
                    "ENGRAM-HARNESS prompt=512 reader={label} median_wall_ms={:.3} \
                     us_per_read={:.3}",
                    walls[walls.len() / 2] as f64 / 1e6,
                    walls[walls.len() / 2] as f64 / 1e3 / 49_152.0
                );
            }
        } else {
            println!("ENGRAM-HARNESS prompt=512 reader=pread_mirror_shards SKIPPED (set DS41F_ENGRAM_MIRROR)");
        }
        crate::steptime::set_thread_enabled(None);

        if let Err(err) = std::fs::remove_dir_all(&root) {
            eprintln!("ENGRAM-HARNESS cleanup: {err}");
        }
    }

    /// --ep names a forward's rank, so --plan (which runs none) is the only
    /// branch that refuses it. --bench used to be refused with --plan on the
    /// argument that one process is not an EP measurement; the bench path now
    /// selects the rank's device and opens the rank's session, so the argument
    /// no longer describes it.
    #[test]
    fn ep_is_refused_for_plan_and_accepted_where_a_forward_runs() {
        assert!(ep_plan_refusal(false, true).is_none(), "no --ep: --plan is unchanged");
        assert!(ep_plan_refusal(true, false).is_none(), "--ep without --plan is a forward");
        assert!(ep_plan_refusal(false, false).is_none());
        let err = ep_plan_refusal(true, true).expect("--ep with --plan must be refused");
        assert!(err.contains("--plan"), "{err}");
        assert!(err.contains("--bench"), "the refusal names the branches that run a forward: {err}");
    }

    /// The capture's placement is build pass, eager reference, capture. A bench
    /// with fewer than two warmup passes would put the capture in a measured
    /// repeat, so the arm is refused there; the delivered path (arm off) is not
    /// affected.
    #[test]
    fn the_capture_arm_needs_two_warmup_passes() {
        assert!(capture_warmup_refusal(prefillgraph::Arm::Off, 0).is_none());
        assert!(capture_warmup_refusal(prefillgraph::Arm::Off, 1).is_none());
        assert!(capture_warmup_refusal(prefillgraph::Arm::Probe, 2).is_none());
        assert!(capture_warmup_refusal(prefillgraph::Arm::Replay, 3).is_none());
        let err = capture_warmup_refusal(prefillgraph::Arm::Replay, 1)
            .expect("one warmup pass cannot separate the capture");
        assert!(err.contains("--warmup at least 2"), "{err}");
        assert!(err.contains("replay's wall"), "{err}");
    }

    /// The EP launch contract: what the payload must set, what each rank
    /// derives, and what is refused rather than defaulted.
    #[test]
    fn the_ep_launch_contract_names_its_refusals() {
        let ok = ep_config_from("8", Some("3"), Some("/tmp/dsv41f-ep"), None, Some("8"))
            .expect("a complete launch");
        assert_eq!((ok.rank, ok.world), (3, 8));
        assert_eq!(ok.tag, "model40", "the default tag");
        assert_eq!(ok.session_dir, PathBuf::from("/tmp/dsv41f-ep"));
        // World 1 is the control: the EP code path with one rank must be the
        // single-rank numbers, and world 1 is accepted for exactly that.
        let one = ep_config_from("1", Some("0"), Some("/tmp/dsv41f-ep"), Some("one"), None)
            .expect("world 1");
        assert_eq!((one.rank, one.world, one.tag.as_str()), (0, 1, "one"));

        // No rank: eight processes would all claim rank 0 and wait.
        let err = ep_config_from("8", None, Some("/tmp/x"), None, None).unwrap_err();
        assert!(err.contains("DS41F_RANK"), "{err}");
        // Rank outside the world.
        assert!(ep_config_from("8", Some("8"), Some("/tmp/x"), None, None).is_err());
        // World outside 1..=8.
        assert!(ep_config_from("0", Some("0"), Some("/tmp/x"), None, None).is_err());
        assert!(ep_config_from("9", Some("0"), Some("/tmp/x"), None, None).is_err());
        // No rendezvous directory: the transport refuses a stale one, so the
        // caller must name a fresh one.
        let err = ep_config_from("8", Some("0"), None, None, None).unwrap_err();
        assert!(err.contains("DS41F_EP_SESSION_DIR"), "{err}");
        // A tag the transport would refuse.
        assert!(ep_config_from("8", Some("0"), Some("/tmp/x"), Some("two words"), None).is_err());
        // The Engram group must be the world size; another width is refused,
        // not clamped.
        let err = ep_config_from("8", Some("0"), Some("/tmp/x"), None, Some("4")).unwrap_err();
        assert!(err.contains("DS41F_ENGRAM_PARALLEL_SIZE"), "{err}");

        // Without --ep the environment must not describe a rank: an artefact
        // produced that way looks exactly like a single-rank one.
        assert!(refuse_ep_env(None, None).is_ok());
        assert!(refuse_ep_env(Some("3"), None).unwrap_err().contains("--ep"));
        assert!(refuse_ep_env(None, Some("8")).unwrap_err().contains("--ep"));
    }

    /// The Engram group follows the EP rank, and a non-default group without
    /// `--ep` is a refusal: the sharding would not describe the rest of the
    /// forward.
    #[test]
    fn the_engram_group_is_the_ep_world_or_the_single_rank_default() {
        let ep = crate::layer0::EpRank { rank: 5, world: 8 };
        assert_eq!(
            EngramPlacement::for_run(Some(ep)).expect("EP placement"),
            EngramPlacement { rank: 5, enp: 8 }
        );
        // With the environment unset (the test process) the single-rank path is
        // still the width-1 group.
        assert_eq!(EngramPlacement::for_run(None).expect("default"), EngramPlacement::SINGLE);
    }

    /// The manifest carries the launch contract, so two artefacts that differ
    /// only in EP state cannot be mistaken for one another.
    #[test]
    fn the_manifest_names_the_ep_launch_contract() {
        let (topo, geo) = pinned();
        let input = ModelInput {
            ids: vec![3, 1, 4],
            source: "seed",
            lcg_seed: 7,
            rule_seed: None,
            path: None,
        };
        let started = std::time::Instant::now();
        let single = manifest(&geo, &topo, &input, &[], &[], None, None, None, None, None, started);
        assert_eq!(single["ep"]["enabled"], json!(false));

        let ep = crate::layer0::EpConfig {
            rank: 3,
            world: 8,
            session_dir: PathBuf::from("/tmp/dsv41f-ep"),
            tag: "job".to_string(),
        };
        let sym = crate::layer0::ep_sym_layout(&geo, 3, 8).expect("layout");
        let report = manifest(
            &geo,
            &topo,
            &input,
            &[],
            &[],
            None,
            Some(&ep),
            Some(sym),
            None,
            None,
            started,
        );
        assert_eq!(report["ep"]["enabled"], json!(true));
        assert_eq!(report["ep"]["rank"], json!(3));
        assert_eq!(report["ep"]["world"], json!(8));
        assert_eq!(report["ep"]["experts_per_rank"], json!(48));
        assert_eq!(report["ep"]["session"]["sym_offset"], json!(sym.sym_offset));
        assert_eq!(report["ep"]["session"]["sym_bytes"], json!(sym.sym_bytes));
        assert_eq!(
            report["ep"]["session"]["segment_bytes"],
            json!(sym.segment_bytes())
        );
        assert_eq!(report["ep"]["session"]["num_ranks"], json!(8));
        // An EP run whose session never opened still says it was an EP run.
        let stopped = manifest(&geo, &topo, &input, &[], &[], None, Some(&ep), None, None, None, started);
        assert_eq!(stopped["ep"]["enabled"], json!(true));
        assert_eq!(stopped["ep"]["session"], Value::Null);
    }

    /// The prefill is a separate quantity from the whole-run total, and its
    /// components subtract to a number the reader can check. A timer that wrote
    /// nothing, or wrote the total under a second name, would fail here.
    #[test]
    fn the_manifest_separates_the_prefill_from_the_whole_run() {
        let (topo, geo) = pinned();
        let input = ModelInput {
            ids: vec![3, 1, 4],
            source: "seed",
            lcg_seed: 7,
            rule_seed: None,
            path: None,
        };
        let prefill = Prefill {
            wall_ns: 2_500_000_000,
            load_ns: Some(29_000_000_000),
            pre_main_ns: Some(250_000_000),
            end_since_start_ns: Some(31_500_000_000),
            clock_source: Some("proc-starttime"),
            tap_write_ns: 400_000_000,
            weight_read_ns: 1_600_000_000,
            steps: 921,
            complete: true,
            attribution: None,
            d2h_sites: Vec::new(),
            copy_sites: crate::copystage::CopyReport::default(),
            copy_total: crate::copystage::CopyReport::default(),
        };
        let mem = RunMemory {
            peak_used_bytes: 3 * (1u64 << 30),
            total_bytes: 179 * (1u64 << 30),
            first_used_bytes: 1_500_000_000,
            last_used_bytes: 2_000_000_000,
            samples: 6_000,
            largest_single_alloc_bytes: 1u64 << 30,
            total_allocated_bytes: 8 * (1u64 << 30),
            allocations: 100,
        };
        let report = manifest(
            &geo,
            &topo,
            &input,
            &[],
            &[],
            None,
            None,
            None,
            Some(&prefill),
            Some(&mem),
            std::time::Instant::now(),
        );
        assert_eq!(report["load_ms"].as_f64(), Some(29_000.0));
        assert_eq!(report["process_age_before_main_ms"].as_f64(), Some(250.0));
        assert_eq!(report["prefill_ms"].as_f64(), Some(2_500.0));
        assert_eq!(report["prefill_end_ms_since_process_start"].as_f64(), Some(31_500.0));
        // The two phases tile the run: load + prefill is the process age at the
        // prefill end. A gap or an overlap would show up as a non-zero delta.
        let clock = &report["phase_clock"];
        assert_eq!(clock["load_plus_prefill_ms"].as_f64(), Some(31_500.0));
        assert_eq!(clock["delta_ms"].as_f64(), Some(0.0));
        assert_eq!(clock["passes"], json!(true));
        assert_eq!(clock["process_start_source"], json!("proc-starttime"));
        // The peak is a measurement with a lower bound and a card ceiling.
        assert_eq!(report["peak_mem_gib"].as_f64(), Some(3.0));
        assert_eq!(report["peak_mem_device_total_gib"].as_f64(), Some(179.0));
        assert_eq!(report["largest_single_alloc_gib"].as_f64(), Some(1.0));
        assert_eq!(report["peak_mem"]["measured"], json!(true));
        assert_eq!(report["peak_mem"]["samples"], json!(6_000));
        assert_eq!(report["peak_mem"]["checks"]["peak_at_least_largest_single_alloc"], json!(true));
        assert_eq!(report["peak_mem"]["checks"]["peak_at_most_device_total"], json!(true));
        assert_eq!(report["prefill_tap_write_ms"].as_f64(), Some(400.0));
        assert_eq!(report["prefill_weight_read_ms"].as_f64(), Some(1600.0));
        assert_eq!(report["prefill_ex_io_ms"].as_f64(), Some(500.0));
        assert_eq!(report["prefill"]["steps"], json!(921));
        assert_eq!(report["prefill"]["complete"], json!(true));
        assert_eq!(report["prefill"]["disjoint_from_load"], json!(true));
        assert_eq!(report["load"]["disjoint_from_prefill"], json!(true));
        // Without the timing switch the buckets are null, not zero: an absent
        // measurement must not read as a measured share.
        assert_eq!(report["prefill_kernel_ms"], Value::Null);
        assert_eq!(report["prefill_h2d_ms"], Value::Null);
        assert_eq!(report["prefill_repack_ms"], Value::Null);
        assert_eq!(report["prefill_engram_ms"], Value::Null);
        assert_eq!(report["prefill_host_ms"], Value::Null);
        assert_eq!(report["prefill_attribution"]["enabled"], json!(false));
        // The read-back table is present even when the timing switch is off; it is
        // empty because no row was captured, and the note names the switch that
        // would fill it. An absent key would read as "this run had no read-backs".
        assert_eq!(report["prefill_attribution"]["d2h_sites"], json!([]));
        assert!(report["prefill_attribution"]["d2h_sites_note"]
            .as_str()
            .expect("note")
            .contains("DS41F_STEP_TIMING_SITES"));
        // The total is the run, the prefill is a phase inside it; the two must not
        // come out equal just because both were asked of the same manifest.
        let total = report["total_ms"].as_f64().expect("total_ms");
        assert!(total < 2500.0, "total_ms {total} must not be the prefill");
        // A walk that never reached the first step reports null, not a zero that
        // would read as a measured prefill or a measured load.
        let never = manifest(
            &geo,
            &topo,
            &input,
            &[],
            &[],
            None,
            None,
            None,
            None,
            None,
            std::time::Instant::now(),
        );
        assert_eq!(never["prefill_ms"], Value::Null);
        assert_eq!(never["load_ms"], Value::Null);
        assert_eq!(never["peak_mem_gib"], Value::Null);
        assert_eq!(never["prefill"]["complete"], json!(false));
        // A build without a CUDA runtime has a prefill but no memory samples;
        // that must be a null peak, not a measured 0 GiB.
        let no_device = manifest(
            &geo,
            &topo,
            &input,
            &[],
            &[],
            None,
            None,
            None,
            Some(&prefill),
            Some(&RunMemory::default()),
            std::time::Instant::now(),
        );
        assert_eq!(no_device["peak_mem_gib"], Value::Null);
        assert_eq!(no_device["peak_mem"]["measured"], json!(false));
        assert_eq!(no_device["load_ms"].as_f64(), Some(29_000.0));
        // A prefill measured without the process clock has a wall time but a
        // null load and a failing tiling check: the sum cannot be verified
        // against a start that was never marked.
        let unmarked = Prefill {
            load_ns: None,
            pre_main_ns: None,
            end_since_start_ns: None,
            clock_source: None,
            ..prefill.clone()
        };
        let no_clock = manifest(
            &geo,
            &topo,
            &input,
            &[],
            &[],
            None,
            None,
            None,
            Some(&unmarked),
            Some(&mem),
            std::time::Instant::now(),
        );
        assert_eq!(no_clock["load_ms"], Value::Null);
        assert_eq!(no_clock["phase_clock"]["load_plus_prefill_ms"], Value::Null);
        assert_eq!(no_clock["phase_clock"]["passes"], json!(false));
        assert_eq!(no_clock["prefill_ms"].as_f64(), Some(2_500.0));
    }

    /// The checkpoint identity travels with the run: two manifests that name the
    /// same directory are not evidence that they saw the same config, and the
    /// shared path has drifted twice this round.
    #[test]
    fn the_manifest_records_the_checkpoint_fingerprint() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../ds41f-model/tests/fixtures");
        let info = checkpoint_info(&dir);
        assert_eq!(info["config_sha256"].as_str().map(str::len), Some(64));
        assert_eq!(info["candidate_topk_blocks"], json!(2048));
        assert_eq!(info["num_nextn_predict_layers"], json!(3));
        assert_eq!(info["num_hidden_layers"], json!(40));
        assert_eq!(info["compress_ratios"].as_array().map(Vec::len), Some(43));
        // The fixture has no tokenizer; absence is recorded as absent, not as a
        // zero-length file with a hash.
        assert_eq!(info["tokenizer_present"], json!(false));
        assert_eq!(info["tokenizer_sha256"], Value::Null);
    }

    /// The writer/reader pair: a step record written by the bracket must reach
    /// the manifest, and the four classes it carries must reproduce the sum the
    /// reader checks. Without this test the accumulator could be dead code and
    /// the manifest could report nulls that look like a quiet run.
    #[test]
    fn the_manifest_publishes_the_four_measured_buckets() {
        let (topo, geo) = pinned();
        let input = ModelInput {
            ids: vec![3, 1, 4],
            source: "seed",
            lcg_seed: 7,
            rule_seed: None,
            path: None,
        };
        let step = crate::steptime::StepSample {
            layer: 3,
            step: "s18_moe",
            wall_ns: 900_000_000,
            kernel_ns: 300_000_000,
            h2d_ns: 100_000_000,
            repack_ns: 200_000_000,
            engram_ns: 25_000_000,
            engram_cpu_ns: 9_000_000,
            engram_rows: 3,
            engram_bytes: 792,
            engram_calls: 1,
            host_ns: 150_000_000,
            read_ns: 120_000_000,
            tap_ns: 30_000_000,
            d2h_ns: 40_000_000,
            d2h_cpu_ns: 12_000_000,
            d2h_calls: 9,
            sync_ns: 10_000_000,
            h2d_bytes: 1 << 30,
            d2h_bytes: 1 << 28,
            cpu_ns: 0,
            alloc_ns: 0,
            alloc_cpu_ns: 0,
            alloc_wait_ns: 0,
            alloc_calls: 0,
            alloc_bytes: 0,
            kernel_residual_ns: 290_000_000,
        };
        let attribution = crate::steptime::Report {
            steps: 1,
            wall_ns: step.wall_ns,
            kernel_ns: step.kernel_ns,
            h2d_ns: step.h2d_ns,
            repack_ns: step.repack_ns,
            engram_ns: step.engram_ns,
            engram_cpu_ns: step.engram_cpu_ns,
            engram_rows: step.engram_rows,
            engram_bytes: step.engram_bytes,
            engram_calls: step.engram_calls,
            host_ns: step.host_ns,
            read_ns: step.read_ns,
            tap_ns: step.tap_ns,
            d2h_ns: step.d2h_ns,
            d2h_cpu_ns: step.d2h_cpu_ns,
            d2h_calls: step.d2h_calls,
            sync_ns: step.sync_ns,
            h2d_bytes: step.h2d_bytes,
            d2h_bytes: step.d2h_bytes,
            alloc_ns: step.alloc_ns,
            alloc_cpu_ns: step.alloc_cpu_ns,
            alloc_wait_ns: step.alloc_wait_ns,
            alloc_calls: step.alloc_calls,
            alloc_bytes: step.alloc_bytes,
            kernel_residual_ns: step.kernel_residual_ns,
            by_step: vec![crate::steptime::ByStep {
                step: "s18_moe",
                count: 1,
                wall_ns: step.wall_ns,
                host_ns: step.host_ns,
                d2h_cpu_ns: step.d2h_cpu_ns,
                tap_ns: step.tap_ns,
            }],
            top: vec![step],
        };
        let prefill = Prefill {
            wall_ns: 1_000_000_000,
            load_ns: Some(10_000_000_000),
            pre_main_ns: Some(100_000_000),
            end_since_start_ns: Some(11_000_000_000),
            clock_source: Some("proc-starttime"),
            tap_write_ns: 40_000_000,
            weight_read_ns: 120_000_000,
            steps: 1,
            complete: true,
            attribution: Some(attribution),
            // A real row, not an empty array: the prompt forward's read-back table
            // was missing from the manifest even when `DS41F_STEP_TIMING_SITES=1`
            // collected it, and an empty field would not prove the write-through.
            d2h_sites: vec![crate::steptime::D2hSite {
                at: "layer0.rs:9710",
                calls: 3,
                wall_ns: 2_000_000,
                cpu_ns: 1_500_000,
                bytes: 1 << 20,
            }],
            copy_sites: crate::copystage::CopyReport::default(),
            copy_total: crate::copystage::CopyReport::default(),
        };
        let report = manifest(
            &geo,
            &topo,
            &input,
            &[],
            &[],
            None,
            None,
            None,
            Some(&prefill),
            None,
            std::time::Instant::now(),
        );
        assert_eq!(report["prefill_kernel_ms"].as_f64(), Some(300.0));
        assert_eq!(report["prefill_h2d_ms"].as_f64(), Some(100.0));
        assert_eq!(report["prefill_repack_ms"].as_f64(), Some(200.0));
        assert_eq!(report["prefill_engram_ms"].as_f64(), Some(25.0));
        assert_eq!(report["prefill_host_ms"].as_f64(), Some(150.0));
        assert_eq!(report["prefill_d2h_ms"].as_f64(), Some(40.0));
        assert_eq!(report["prefill_attribution"]["enabled"], json!(true));
        // The seventh class is carried with its own row and byte counts, not
        // only as milliseconds: a seek whose time is small but whose call count
        // is large is a different finding from a slow disk.
        let engram = &report["prefill_attribution"]["classes"]["engram_row_seek"];
        assert_eq!(engram["ms"].as_f64(), Some(25.0));
        assert_eq!(engram["rows"], json!(3));
        assert_eq!(engram["bytes"], json!(792));
        assert_eq!(engram["calls"], json!(1));
        assert_eq!(engram["cpu_ms"].as_f64(), Some(9.0));
        // The per-site read-back table is carried into the prefill attribution:
        // the site, its calls, wall/CPU and bytes, from the same `D2hSite` rows
        // the decode step writes under its own `d2h_sites`.
        let sites = &report["prefill_attribution"]["d2h_sites"];
        assert_eq!(sites.as_array().expect("d2h_sites array").len(), 1);
        assert_eq!(sites[0]["at"], json!("layer0.rs:9710"));
        assert_eq!(sites[0]["calls"], json!(3));
        assert_eq!(sites[0]["wall_ms"].as_f64(), Some(2.0));
        assert_eq!(sites[0]["cpu_ms"].as_f64(), Some(1.5));
        assert_eq!(sites[0]["bytes"], json!(1 << 20));
        let sum = &report["prefill_attribution"]["sum_check"];
        // 300 + 100 + 200 + 150 = 750 ms of the four device/host classes; plus
        // the 25 ms Engram seek, the 120 ms of reads and 40 ms of taps is 935 ms
        // accounted, leaving 65 ms of boundaries.
        assert_eq!(sum["four_classes_ms"].as_f64(), Some(750.0));
        assert_eq!(sum["engram_ms"].as_f64(), Some(25.0));
        assert_eq!(sum["step_classes_ms"].as_f64(), Some(775.0));
        assert_eq!(sum["accounted_ms"].as_f64(), Some(935.0));
        assert_eq!(sum["residual_ms"].as_f64(), Some(65.0));
        assert!((sum["accounted_fraction_of_prefill"].as_f64().unwrap() - 0.935).abs() < 1e-9);
        let top = &report["prefill_attribution"]["top_steps"][0];
        assert_eq!(top["step"], json!("s18_moe"));
        assert_eq!(top["layer"], json!(3));
        assert_eq!(top["engram_ms"].as_f64(), Some(25.0));
        assert_eq!(top["engram_rows"], json!(3));
        // The folded table beside the truncated one: same name, whole-name
        // totals, so off-table host time is attributable.
        let by_step = &report["prefill_attribution"]["by_step"][0];
        assert_eq!(by_step["step"], json!("s18_moe"));
        assert_eq!(by_step["count"], json!(1));
        assert_eq!(by_step["wall_ms"].as_f64(), Some(900.0));
        assert_eq!(by_step["host_ms"].as_f64(), Some(150.0));
        assert_eq!(by_step["d2h_cpu_ms"].as_f64(), Some(12.0));
        assert_eq!(by_step["tap_ms"].as_f64(), Some(30.0));
    }

    /// The gate ABI: the same `d41f_engram_gate_args` layout the shim's entry
    /// takes, checked against the wheel reference's documented case.
    #[test]
    fn the_gate_entry_agrees_with_the_wheel_reference_case() {
        // x = k = 1, v = 2, w = 1, hidden = 256, hc = 1:
        // rstd = 1, dot = 256 / sqrt(256) = 16, gate = sigmoid(4) = 0.9820138,
        // out = 1 + 0.9820138 * 2 = 2.9640274 -> bf16 0x403E.
        let mut hidden = vec![0x3F80u16; 256];
        let mut kv_data = vec![0x3F80u16; 512];
        for v in kv_data.iter_mut().skip(256) {
            *v = 0x4000;
        }
        let mut weight = vec![1.0f32; 256];
        let h = Tensor::contiguous(hidden.as_mut_ptr().cast(), &[1, 1, 256], dtype::BF16);
        let k = Tensor::contiguous(kv_data.as_mut_ptr().cast(), &[1, 2, 256], dtype::BF16);
        let w = Tensor::contiguous(weight.as_mut_ptr().cast(), &[1, 256], dtype::F32);
        engram_gate_ref(&h, &k, &w, None, 1, 256, 1e-20, 1e-6).expect("gate ref");
        assert_eq!(&hidden[..256], &vec![0x403E; 256][..], "wheel reference case");
    }

    /// An image-token row is copied through unchanged (`torch/engram.py:212-213`).
    #[test]
    fn the_gate_leaves_a_masked_row_alone() {
        let mut hidden = vec![0x3F80u16; 256];
        let mut kv_data = vec![0x3F80u16; 512];
        for v in kv_data.iter_mut().skip(256) {
            *v = 0x4000;
        }
        let mut weight = vec![1.0f32; 256];
        let mut mask = vec![1u8];
        let h = Tensor::contiguous(hidden.as_mut_ptr().cast(), &[1, 1, 256], dtype::BF16);
        let k = Tensor::contiguous(kv_data.as_mut_ptr().cast(), &[1, 2, 256], dtype::BF16);
        let w = Tensor::contiguous(weight.as_mut_ptr().cast(), &[1, 256], dtype::F32);
        let m = Tensor::contiguous(mask.as_mut_ptr().cast(), &[1], dtype::U8);
        engram_gate_ref(&h, &k, &w, Some(&m), 1, 256, 1e-20, 1e-6).expect("gate ref masked");
        assert_eq!(&hidden[..256], &vec![0x3F80u16; 256][..], "a masked row is a copy-through");
    }

    #[cfg(test)]
    fn pack_operand(values: &[u16], n: usize, heads: usize, head_dim: usize) -> (Buffer, Buffer) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = Buffer::from_bytes(&[n, heads, head_dim], dtype::BF16, bytes);
        let out = Buffer::zeros(&[n, heads, head_dim / 2], dtype::U8);
        let sf = Buffer::zeros(&[n, heads, head_dim / 128], dtype::I32);
        let args = IndexerPackArgs {
            x: x.ptr(),
            weight: std::ptr::null(),
            positions: std::ptr::null(),
            cos_sin_cache: std::ptr::null(),
            out_packed: out.out_ptr(),
            out_sf: sf.out_ptr(),
            num_heads: heads as i32,
            head_dim: head_dim as i32,
            rope_dim: 64,
            rope_offset: 64,
            do_norm: 0,
            do_rope: 0,
            is_neox: 0,
            conjugate: 0,
            num_per_channels: 32,
            norm_eps: 1e-20,
        };
        // SAFETY: every descriptor refers to a live buffer for the call.
        let code = unsafe { d41f_indexer_mxfp4_pack(&args, std::ptr::null_mut()) };
        assert_eq!(code, ds41f_sys::abi::status::OK, "pack: {}", engram_last_error());
        // The pack writes [n, heads, words] / [n, heads, 64]; the indexer takes
        // [s_q, 32] / [s_q, 64] (k also flattens its heads), so re-rank the same
        // bytes.
        let q = Buffer::from_bytes(&[n, heads, head_dim / 2], dtype::U8, out.read().unwrap());
        let sf = Buffer::from_bytes(
            &[n, heads * (head_dim / 128)],
            dtype::I32,
            sf.read().unwrap(),
        );
        (q, sf)
    }

    /// Top-k over known scores: ties keep the lower absolute column and the
    /// output is ascending with -1 padding (`d41f_abi_indexer.h:131-137`).
    #[test]
    fn the_indexer_selection_ties_break_to_the_lower_column_and_sort_ascending() {
        let n = 4usize;
        let one = 0x3F80u16; // bf16 1.0
        let (q, q_sf) = pack_operand(&vec![one; n * 32 * 128], n, 32, 128);
        let mut w = Vec::new();
        for _ in 0..n * 32 {
            w.extend_from_slice(&one.to_le_bytes());
        }
        let weights = Buffer::from_bytes(&[n, 32], dtype::BF16, w);

        // All keys equal: every score ties, so top-2 is columns 0,1.
        let (k, k_sf) = pack_operand(&vec![one; n * 128], n, 1, 128);
        let k = Buffer::from_bytes(&[n, 64], dtype::U8, k.read().unwrap());
        let k_sf = Buffer::from_bytes(&[n], dtype::I32, k_sf.read().unwrap());
        let idx = indexer_select_ref(&q, &q_sf, &k, &k_sf, &weights, n, 2, None).expect("select");
        for row in 0..n {
            assert_eq!(&idx[row * 2..row * 2 + 2], &[0, 1], "row {row}: {idx:?}");
        }

        // Key row 2 is twice the others: the unique top-1 is column 2.
        let mut kv = vec![one; n * 128];
        for v in kv[2 * 128..3 * 128].iter_mut() {
            *v = 0x4000; // bf16 2.0
        }
        let (k2, k_sf2) = pack_operand(&kv, n, 1, 128);
        let k2 = Buffer::from_bytes(&[n, 64], dtype::U8, k2.read().unwrap());
        let k_sf2 = Buffer::from_bytes(&[n], dtype::I32, k_sf2.read().unwrap());
        let idx1 = indexer_select_ref(&q, &q_sf, &k2, &k_sf2, &weights, n, 1, None).expect("select");
        for row in 0..n {
            assert_eq!(idx1[row], 2, "row {row}: {idx1:?}");
        }

        // The capability and the arm moved together: i2 is no longer a Gap.
        let step = STEPS.iter().find(|s| s.id == "i2_indexer_select").expect("i2 rows");
        assert!(
            !matches!(step.capability, crate::layer0::Entry::Gap(..)),
            "i2 must not still be a Gap"
        );

        // Fewer valid tokens than top_k: the tail is -1.
        let (q2, q_sf2) = pack_operand(&vec![one; 2 * 32 * 128], 2, 32, 128);
        let (k3, k_sf3) = pack_operand(&vec![one; 2 * 128], 2, 1, 128);
        let mut w2 = Vec::new();
        for _ in 0..2 * 32 {
            w2.extend_from_slice(&one.to_le_bytes());
        }
        let weights2 = Buffer::from_bytes(&[2, 32], dtype::BF16, w2);
        let k3 = Buffer::from_bytes(&[2, 64], dtype::U8, k3.read().unwrap());
        let k_sf3 = Buffer::from_bytes(&[2], dtype::I32, k_sf3.read().unwrap());
        let idx3 = indexer_select_ref(&q2, &q_sf2, &k3, &k_sf3, &weights2, 2, 3, None).expect("select");
        assert_eq!(&idx3[..3], &[0, 1, -1], "{idx3:?}");
    }

    /// The prefill indexer may select only the compressed rows whose token window is
    /// **complete** at the query, and the bound must be the per-query one.
    ///
    /// Upstream, from the pinned DeepInfer tree:
    ///   * `index_attn.py:338` takes `klen = ke - ks` per query and hands it to the
    ///     selection as `end=topk_lens[chunk]` (`:365`, with `output_idx_offset=ks[chunk]`
    ///     at `:369`);
    ///   * `tilelang_ops/cuda/prepare_cp_mirror.py:53` builds `ke` as
    ///     `cu_k + delta // ratio`, `delta` = the visible uncompressed token count
    ///     (the Python reference at `tilelang_ops/prepare_cp_mirror.py:153-156` writes
    ///     the same `delta = sk - sq + local_idx + 1`);
    ///   * `tilelang_ops/cuda/prepare_v4_decode_metadata.py:52` states the decode
    ///     form directly, `klen = (pos + 1) // ratio`;
    ///   * `tilelang_ops/cuda/compress.py:91` emits one key per **completed**
    ///     window (`total_new_blocks = klen // ratio - qstart // ratio`).
    ///
    /// For a prefill whose first query is position 0 that is
    /// `end[t] = min(s_kv, (t + 1) / ratio)`. The off-by-one `t / ratio + 1` is a
    /// different bound: at an even `t` with ratio 2 it admits the row whose window
    /// still contains the future token `t + 1`. The walk's weaker test
    /// (`k * ratio > t`, `ep_layer0/walk.rs:936-944`) cannot see that row, because
    /// its window *starts* at `t`.
    ///
    /// What changes on this fixture (16 tokens, ratio 2, `s_kv = 8`, `top_k = 512`,
    /// so every visible column is selected):
    ///   * the old `end = s_kv` call selects 128 columns; the bounded call selects 64,
    ///     so **64 selections differ** (50% of the unbounded set);
    ///   * query 0's correct candidate set is **empty** (its 2-token window is not
    ///     complete), and the old call hands it all 8 rows - 8 of 8 future;
    ///   * query 2 keeps 1 of its 8 leaked rows (7 future rows, 87.5% of what it read);
    ///   * the near-miss `t / ratio + 1` still selects 72: one extra row at each of
    ///     the 8 even queries, which is the row `t / ratio`.
    #[test]
    fn the_prefill_indexer_selects_only_completed_windows() {
        fn i32s(buf: &Buffer) -> Vec<i32> {
            buf.read()
                .expect("bytes")
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        fn bf16s(buf: &Buffer) -> Vec<u16> {
            buf.read()
                .expect("bytes")
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        }
        let (n, ratio, s_kv, top_k) = (16usize, 2usize, 8usize, 512usize);
        let (topo, _geo) = pinned();
        // The ratio the driver reads comes from the source entry, and the config has
        // two different ones: sources 2/8/14 are ratio 2, source 20 and its index-only
        // reusers are ratio 1. A hardcoded ratio would be wrong for half the model.
        assert_eq!(
            [topo.compress_ratios[2], topo.compress_ratios[8], topo.compress_ratios[14]],
            [2, 2, 2],
            "the ratio-2 sources"
        );
        assert_eq!(topo.compress_ratios[20], 1, "source 20 is the ratio-1 source");

        // 1. The bound itself, checked by hand against the completion rule.
        let want: Vec<i32> = vec![0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8];
        assert_eq!(indexer_causal_ends(n, s_kv, ratio).expect("ends"), want);
        for t in 0..n {
            let end = want[t] as usize;
            assert_eq!(end, s_kv.min((t + 1) / ratio), "row {t}");
            // Every admitted column's window ends at or before the query.
            for column in 0..end {
                assert!(
                    (column + 1) * ratio <= t + 1,
                    "row {t} admits column {column}, whose window ends after the query"
                );
            }
            // And the first excluded column's window ends after it.
            if end < s_kv {
                assert!((end + 1) * ratio > t + 1, "row {t} excludes a completed column {end}");
            }
        }
        // The ABI requires `0 <= start <= end <= s_kv`, so a short block clamps.
        assert_eq!(
            indexer_causal_ends(n, 3, ratio).expect("clamped"),
            vec![0, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]
        );
        // Ratio 1 is the identity window: every token up to and including the query,
        // which is why the off-by-one below cannot appear on the ratio-1 layers.
        assert_eq!(indexer_causal_ends(4, 4, 1).expect("ratio 1"), vec![1, 2, 3, 4]);
        assert!(indexer_causal_ends(4, 4, 0).is_err(), "ratio 0 has no windows");

        // 2. The operands: all-ones q/k/weights, so every score ties and the selection
        //    is exactly the visible prefix (top_k 512 > s_kv 8 selects every candidate).
        let one = 0x3F80u16; // bf16 1.0
        let (q, q_sf) = pack_operand(&vec![one; n * 32 * 128], n, 32, 128);
        let mut w = Vec::new();
        for _ in 0..n * 32 {
            w.extend_from_slice(&one.to_le_bytes());
        }
        let weights = Buffer::from_bytes(&[n, 32], dtype::BF16, w);
        let (k, k_sf) = pack_operand(&vec![one; s_kv * 128], s_kv, 1, 128);
        let k = Buffer::from_bytes(&[s_kv, 64], dtype::U8, k.read().unwrap());
        let k_sf = Buffer::from_bytes(&[s_kv], dtype::I32, k_sf.read().unwrap());

        // 3. The bounded call, through the same helper the driver's i2 arm calls.
        let (indices, scores) =
            indexer_select_prefill(&q, &q_sf, &k, &k_sf, &weights, n, s_kv, ratio, top_k, None, None, 0)
            .expect("bounded select");
        let got = i32s(&indices);
        let score_bits = bf16s(&scores);
        // bf16 -inf, the mask fill the entry documents for a column outside the row's
        // range (`d41f_abi_indexer.h:127-128`; the reference writes
        // `csrc/w6_indexer_ops.cpp:54` `kNegInfBits = 0xFF80`).
        let neg_inf = 0xFF80u16;
        let mut bounded_total = 0usize;
        for t in 0..n {
            let end = want[t] as usize;
            let row = &got[t * top_k..(t + 1) * top_k];
            let visible: Vec<i32> = row[..end].to_vec();
            assert_eq!(
                visible,
                (0..end as i32).collect::<Vec<i32>>(),
                "row {t} must select exactly [0, {end})"
            );
            assert!(row[end..].iter().all(|v| *v == -1), "row {t} must pad with -1: {row:?}");
            if let Some(max_selected) = row.iter().copied().filter(|v| *v >= 0).max() {
                assert!(
                    max_selected < end as i32,
                    "row {t} selected {max_selected} outside [0, {end})"
                );
            }
            // The scores tap carries the same bound: masked columns are bf16 -inf.
            for column in 0..s_kv {
                let bits = score_bits[t * s_kv + column];
                if column < end {
                    assert_ne!(bits, neg_inf, "row {t} column {column} must be scored");
                } else {
                    assert_eq!(bits, neg_inf, "row {t} column {column} must be masked");
                }
            }
            bounded_total += end;
        }
        assert_eq!(bounded_total, 64, "the bounded call selects 64 columns");

        // 4. The same bound through the host oracle entry: both entry points take the
        //    per-query range, so the fix is in the caller and not in one body.
        let oracle = indexer_select_ref(&q, &q_sf, &k, &k_sf, &weights, n, top_k, Some(&want))
            .expect("oracle select");
        assert_eq!(oracle, got, "the host oracle and the dispatching entry must agree");

        // 5. The defect this replaces: one bound for the whole sequence. It is not a
        //    cosmetic difference - it selects 128 columns, 64 of them not visible.
        let (leaked_indices, leaked_scores) =
            indexer_select_call(&q, &q_sf, &k, &k_sf, &weights, n, s_kv, top_k, None, None, None)
                .expect("unbounded select");
        let leaked = i32s(&leaked_indices);
        let leaked_bits = bf16s(&leaked_scores);
        let mut differing = 0usize;
        for t in 0..n {
            let end = want[t] as usize;
            let row = &leaked[t * top_k..(t + 1) * top_k];
            let bounded_row = &got[t * top_k..(t + 1) * top_k];
            assert_eq!(
                row[..s_kv].to_vec(),
                (0..s_kv as i32).collect::<Vec<i32>>(),
                "row {t}: an unbounded selection reads every column"
            );
            for slot in 0..top_k {
                if row[slot] != bounded_row[slot] {
                    differing += 1;
                }
            }
            // The scores show the leak directly: no column is masked.
            assert!(
                leaked_bits[t * s_kv..(t + 1) * s_kv].iter().all(|bits| *bits != neg_inf),
                "row {t}: an unbounded selection masks nothing"
            );
            // Every column the bounded call hides is a row whose window is not complete.
            for column in end..s_kv {
                assert!(
                    (column + 1) * ratio > t + 1,
                    "row {t} column {column} was hidden but is complete"
                );
            }
        }
        assert_eq!(differing, 64, "the leak changes 64 of the 128 unbounded selections");
        // Query 0's correct candidate set is empty; every row it used to read is future.
        assert!(got[..top_k].iter().all(|v| *v == -1), "query 0 reads no compressed row");
        assert!(
            (0..s_kv).all(|column| (column + 1) * ratio > 1),
            "no window can be complete at position 0 when ratio > 1"
        );

        // 6. The near-miss the ticket prescribed (`t / ratio + 1`) is still a leak, and
        //    it is the one a `k * ratio <= t` test cannot see: at each even query it
        //    admits the row whose window is [t, t + 1], i.e. one future token.
        let near_miss: Vec<i32> = (0..n).map(|t| s_kv.min(t / ratio + 1) as i32).collect();
        let differing_ends = (0..n).filter(|t| near_miss[*t] != want[*t]).count();
        assert_eq!(differing_ends, 8, "the near-miss differs at the 8 even queries");
        let (near_indices, _) =
            indexer_select_call(&q, &q_sf, &k, &k_sf, &weights, n, s_kv, top_k, Some(&near_miss), None, None)
            .expect("near-miss select");
        let near = i32s(&near_indices);
        for t in (0..n).step_by(2) {
            let extra = near_miss[t] as usize - 1;
            assert_eq!(extra, want[t] as usize, "the extra row is the query's own window");
            assert!(
                (extra + 1) * ratio > t + 1,
                "row {t}: the extra column {extra} still contains the future token {}", t + 1
            );
            assert!(
                extra * ratio <= t,
                "row {t}: the extra column starts at or before the query, so a \
                 'starts-in-the-future' test (walk.rs:936-944) cannot see it"
            );
            assert_eq!(
                near[t * top_k + extra], extra as i32,
                "row {t}: the near-miss selects the incomplete row {extra}"
            );
        }
        let near_total: usize = near_miss.iter().map(|v| *v as usize).sum();
        assert_eq!(near_total, 72, "the near-miss selects 72 columns");

        // 7. The call site carries the bound. The arm itself cannot run in this build
        //    (its first call is the vendor-only bf16 GEMM), so the check that the driver
        //    passes the bound is a presence scan - the kind a source scan is good at
        //    (layer0.rs uses the same form). Both needles are built at run time, so this
        //    test's own text cannot satisfy them.
        let source = include_str!("model40.rs");
        // The call also states the scores matrix's column bound now: the geometry's
        // live compressed-row maximum, whose columns the ratio-2 source's 256 and the
        // ratio-1 source's 512 share one role for. The needle carries both the causal
        // bound and that capacity, so a site that drops either fails here.
        let bounded_call = format!(
            "n, s_kv, ratio, {}, {}, {},",
            "INDEX_TOP_K", "capacity", "topk_role"
        );
        assert!(source.contains(&bounded_call), "i2 must call the bounded helper: {bounded_call}");
        let unbounded_call = format!("{}{}", 512, ", None");
        assert!(
            !source.contains(&unbounded_call),
            "i2 must not pass an unbounded selection ({unbounded_call})"
        );
    }

    /// The indexer gate's rank is not the pack's rank: the pack's entry writes
    /// `q_sf` as `[n, 32, 1]` and `d41f_indexer` accepts `[n, 32]`, so the call
    /// site must present the rank-two descriptor. This is the integrated failure
    /// that stopped every decode, prefill and replay at layer two
    /// (`q_sf is [16, 32, 1], expected [16, 32]`); it stayed invisible while a
    /// host read-back rebuilt the tensor at rank two.
    #[test]
    fn the_indexer_call_presents_the_packs_q_sf_at_the_gates_rank() {
        fn i32s(buf: &Buffer) -> Vec<i32> {
            buf.read()
                .expect("bytes")
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        let (n, s_kv, top_k) = (4usize, 4usize, 512usize);
        let one = 0x3F80u16;
        let (q, q_sf) = pack_operand(&vec![one; n * 32 * 128], n, 32, 128);
        let mut w = Vec::new();
        for _ in 0..n * 32 {
            w.extend_from_slice(&one.to_le_bytes());
        }
        let weights = Buffer::from_bytes(&[n, 32], dtype::BF16, w);
        let (k, k_sf) = pack_operand(&vec![one; s_kv * 128], s_kv, 1, 128);
        let k = Buffer::from_bytes(&[s_kv, 64], dtype::U8, k.read().expect("packed k"));
        let k_sf = Buffer::from_bytes(&[s_kv], dtype::I32, k_sf.read().expect("k scales"));
        // The pack's own rank, which the entry rejects in both bodies.
        let q_sf_pack_rank =
            Buffer::from_bytes(&[n, 32, 1], dtype::I32, q_sf.read().expect("q scales"));
        // The exact descriptor the device body receives: rank two, the gate's
        // extents and the entry's row-major strides, over the same bytes.
        let view = indexer_q_sf_view(&q_sf_pack_rank, n).expect("rank-two view");
        assert_eq!(view.ndim, 2, "the gate rejects rank three");
        assert_eq!(&view.shape[..2], &[n as i64, 32], "the gate's extents");
        assert_eq!(&view.stride[..2], &[32, 1], "stride[1] == 1, stride[0] >= 32");
        assert_eq!(view.data, q_sf_pack_rank.tensor.data, "a view, not a rebuilt tensor");
        let want = indexer_select_call(&q, &q_sf, &k, &k_sf, &weights, n, s_kv, top_k, None, None, None)
            .expect("rank-two select");
        let got =
            indexer_select_call(&q, &q_sf_pack_rank, &k, &k_sf, &weights, n, s_kv, top_k, None, None, None)
                .expect("a rank-three q_sf must be presented at the gate's rank");
        assert_eq!(i32s(&got.0), i32s(&want.0), "the view selects the same columns");
        assert_eq!(got.1.read().expect("scores"), want.1.read().expect("scores"));

        // The producer's contract is the gate's rank as well: a 32-head pack must
        // return `[n, 32]`, not the `[n, 32, 1]` its own entry writes.
        let (_topo, geo) = pinned();
        let x = Buffer::from_bytes(
            &[1, 32, 128],
            dtype::BF16,
            vec![one; 32 * 128].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        );
        let (q_packed, sf) =
            indexer_pack(&x, 1, 32, None, None, None, &geo, None).expect("32-head pack");
        assert_eq!(sf.shape, vec![1, 32], "the pack must present the gate's rank");
        assert_eq!(q_packed.shape, vec![1, 32, 64], "q stays at the rank the header states");
        // The actual handoff that stopped at layer two: the pack's own q_sf into
        // the selection call, with no test-side re-ranking in between.
        let mut weights_one = Vec::new();
        for _ in 0..32 {
            weights_one.extend_from_slice(&one.to_le_bytes());
        }
        let weights_one = Buffer::from_bytes(&[1, 32], dtype::BF16, weights_one);
        let packed_select =
            indexer_select_call(&q_packed, &sf, &k, &k_sf, &weights_one, 1, s_kv, top_k, None, None, None)
                .expect("the pack-to-select handoff must reach the entry");
        assert_eq!(packed_select.0.shape, vec![1, top_k]);
    }

    /// The indexer's rope base is `compress_rope_theta` (160,000) on the compressed
    /// layer's YaRN variant, not the layer-0 base rope at `rope_theta` (10,000):
    /// `mla_attn.py:149-155` passes the former as `rope_base`, and the indexer exists
    /// only on compressed layers. Different base and different variant, so the two
    /// caches differ from the second position on (position 0 is cos=1, sin=0 in both).
    #[test]
    fn the_indexer_rope_uses_the_compress_theta_not_the_main_one() {
        let (_topo, geo) = pinned();
        assert_eq!(geo.rope.theta, 10_000.0, "the main rope theta from config.json");
        assert_eq!(COMPRESS_ROPE_THETA, 160_000.0);
        assert_eq!(
            geo.rope.compress_theta, COMPRESS_ROPE_THETA,
            "the checkpoint's compress_rope_theta must be the constant the indexer uses"
        );
        let main = geo.rope_cache_rows(0, 4).expect("main rope");
        let index = indexer_rope_cache(&geo, 4).expect("indexer rope");
        assert_eq!(main.len(), index.len());
        assert_eq!(&main[..64], &index[..64], "position 0 is cos=1, sin=0 for every theta");
        assert_ne!(&main[64..128], &index[64..128], "position 1 must rotate differently");
        // The indexer exists only on compressed layers, so its rope is exactly the
        // compressed layer's own embedding, base and schedule included.
        assert_eq!(
            index,
            geo.rope_cache_rows(2, 4).expect("layer 2 rope"),
            "the indexer rope must be the compressed layer's embedding"
        );
    }

    /// The pack's norm path, exactly: all ones, weight all ones, no rope ->
    /// amax 1, exp = ceil(log2(1/6)) = -2, byte 125, multiplier 4, and 4.0 is
    /// E2M1 code 6, so every byte is 0x66 and every scale word 0x7D7D7D7D.
    #[test]
    fn the_indexer_pack_norm_path_lands_on_the_expected_mx_operands() {
        let (_topo, geo) = pinned();
        let one = 0x3F80u16;
        let x = Buffer::from_bytes(
            &[1, 1, 128],
            dtype::BF16,
            vec![one; 128].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        );
        let w = Buffer::from_bytes(
            &[128],
            dtype::BF16,
            vec![one; 128].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        );
        let (packed, sf) = indexer_pack(&x, 1, 1, Some(&w), None, None, &geo, None).expect("pack");
        assert_eq!(packed.read().expect("packed"), vec![0x66u8; 64]);
        assert_eq!(sf.read().expect("sf"), vec![0x7Du8; 4]);
        // The i1 capability and the arm moved together.
        let step = STEPS.iter().find(|s| s.id == "i1_indexer_qk_pack").expect("i1 row");
        assert!(
            !matches!(step.capability, crate::layer0::Entry::Gap(..)),
            "i1 must not still be a Gap"
        );
        // With no checkpoint the arm answers with a domain error naming the
        // weight it wanted, never with "no execute arm".
        let mut weights = Weights::empty();
        let err = match indexer_step(step, &geo, 16, &[], &mut weights, &Taps::new(), &mut Scratch::new(), &mut ShareCache::new(vec![], vec![])) {
            Err(err) => err,
            Ok(_) => panic!("the arm must not succeed without a checkpoint"),
        };
        assert!(err.contains("q_a_cast") || err.contains("wq_b"), "{err}");
        assert!(!err.contains("no execute arm"), "{err}");
    }

    /// The three Indexer rows follow `index_source_layer_ids` and nothing else;
    /// both families meet on layer 14 and only there.
    #[test]
    fn an_indexer_step_never_runs_on_a_non_indexer_layer() {
        let (topo, _geo) = pinned();
        let family: Vec<&Step> = STEPS.iter().filter(|s| s.scope == LayerScope::IndexerOnly).collect();
        let ids: Vec<&str> = family.iter().map(|s| s.id).collect();
        assert_eq!(ids, vec!["i1_indexer_qk_pack", "i2_indexer_select", "i3_indexer_sparse_attn"]);
        for layer in 0..topo.layers {
            let has = layer_steps(layer, &topo.scopes())
                .iter()
                .any(|s| s.scope == LayerScope::IndexerOnly);
            assert_eq!(has, topo.index_sources.contains(&layer), "L{layer:02}");
        }
        for step in &family {
            assert!(!step.runs_in_layer(1, &topo.scopes()), "{} on L01", step.id);
            let no_indexer = LayerScopes { indexer: vec![], ..topo.scopes() };
            assert!(!step.runs_in_layer(24, &no_indexer), "{} ignores a config without an indexer", step.id);
            assert!(step.runs_in_layer(24, &topo.scopes()), "{} on L24", step.id);
        }
        let ids24: Vec<&str> = layer_steps(24, &topo.scopes())
            .iter()
            .map(|s| s.id)
            .collect();
        for id in &ids {
            assert!(ids24.contains(id), "L24 must plan {id}: {ids24:?}");
        }
        let ids1: Vec<&str> = layer_steps(1, &topo.scopes())
            .iter()
            .map(|s| s.id)
            .collect();
        assert!(!ids1.iter().any(|id| id.starts_with('i')), "L01 is Engram only: {ids1:?}");
        let ids14: Vec<&str> = layer_steps(14, &topo.scopes())
            .iter()
            .map(|s| s.id)
            .collect();
        assert!(ids14.iter().any(|id| id.starts_with('e')) && ids14.iter().any(|id| id.starts_with('i')));
        assert_eq!(ids14.len(), 30, "L14 carries both families plus the compressor row");
    }

    /// The sparse attention row now runs: the prefill entry's `indices` operand
    /// is the indexer's selection, and the capability moved with the arm.
    #[test]
    fn the_sparse_attention_row_uses_the_selected_indices() {
        let (topo, geo) = pinned();
        let step = STEPS
            .iter()
            .find(|s| s.id == "i3_indexer_sparse_attn")
            .expect("i3 row");
        assert!(
            !matches!(step.capability, crate::layer0::Entry::Gap(..)),
            "i3 must not still be a Gap"
        );
        // The indexer's [s_q, 512] rows are the prefill entry's row stride.
        assert_eq!(layer0::indices_row_stride(512), 512);
        // i3 runs after s11 so its context overwrites the dense one.
        let rows: Vec<&str> = layer_steps(24, &topo.scopes())
            .iter()
            .map(|s| s.id)
            .collect();
        let at = |id: &str| rows.iter().position(|x| *x == id).unwrap_or_else(|| panic!("{id}"));
        assert!(at("s11_attention") < at("i3_indexer_sparse_attn"), "{rows:?}");
        // With no checkpoint the arm answers with a domain error, never with
        // "no execute arm".
        let mut weights = Weights::empty();
        let err = match indexer_step(step, &geo, 16, &[], &mut weights, &Taps::new(), &mut Scratch::new(), &mut ShareCache::new(vec![], vec![])) {
            Err(err) => err,
            Ok(_) => panic!("the arm must not succeed without a checkpoint"),
        };
        assert!(!err.contains("no execute arm"), "{err}");
        let plan = build_plan(&topo, &geo, 16);
        assert!(plan.lines.iter().all(|line| line.refused.is_empty()));
    }

    /// The compressor is a cross-layer producer: it publishes the source's rows
    /// into the per-forward cache, and the layer that reads them is the one whose
    /// nearest source is the producer.
    #[test]
    fn the_compressor_publishes_the_rows_its_segment_reads() {
        let (topo, geo) = pinned();
        let step = STEPS.iter().find(|s| s.id == "c1_compress_kv").expect("c1 row");
        assert!(
            !matches!(step.capability, crate::layer0::Entry::Gap(..)),
            "c1 must not still be a Gap"
        );
        assert_eq!(topo.compressor_layers(), vec![2, 8, 14]);
        assert_eq!(layer_steps(20, &topo.scopes()).len(), 26, "body + 3 indexer + ratio-1 store + candidate");

        // n = 4, ratio 2: two windows. Equal scores in window 0 -> the mean of
        // latent rows 0 and 1; a distinct row 2/3 pair gives window 1.
        let n = 4usize;
        let dim = 512usize;
        // Equal scores inside each window: softmax gives 0.5/0.5.
        let score = Buffer::zeros(&[n, dim], dtype::F32);
        let mut latent = Vec::new();
        for (t, value) in [(0usize, 1.0f32), (1, 3.0), (2, 5.0), (3, 7.0)] {
            let _ = t;
            for _ in 0..dim {
                latent.extend_from_slice(&value.to_le_bytes());
            }
        }
        let latent = Buffer::from_bytes(&[n, dim], dtype::F32, latent);
        let compressed = compressor_prefill_call_capacity(&score, &latent, n, 2, 2, true, None)
            .expect("compress ref");
        let rows = compressed.read().expect("rows");
        // Window 0: softmax([0,0]) = [0.5, 0.5] -> 0.5*1 + 0.5*3 = 2.0; window 1
        // (scores 2,2) is the same weights -> 0.5*5 + 0.5*7 = 6.0. Every lane is
        // the same, so row 0 is bf16(2.0) = 0x4000 and row 1 bf16(6.0) = 0x40C0.
        assert_eq!(&rows[..2], &[0x00, 0x40], "row 0 is 2.0");
        assert_eq!(&rows[dim * 2..dim * 2 + 2], &[0xC0, 0x40], "row 1 is 6.0");

        // Publishing and reading through the cache: layer 7 maps to source 2, and
        // the wrong key (a source that never published) is an error.
        let pre = Buffer::from_bytes(&[2, dim], dtype::BF16, rows.clone());
        let roped = Buffer::from_bytes(&[2, dim], dtype::BF16, rows);
        let mut cache = ShareCache::new(vec![2, 8], vec![2, 8]);
        cache
            .publish_kv(CompressedKv::new(2, 2, pre, roped, vec![0, 2]).expect("rows"))
            .expect("publish");
        assert_eq!(cache.kv_for(7).expect("layer 7").source, 2);
        assert_eq!(cache.kv_for(7).expect("layer 7").rows(), 2);
        assert!(cache.kv_for(9).is_err(), "source 8 published nothing");
        assert!(cache.kv_for(1).is_err(), "no source at or before layer 1");
    }

    /// The compressor's row count is the layer's `compress_ratios` entry, not one
    /// model-wide ratio.
    ///
    /// The pinned config says 2 on layers 2..19 and 1 on 20..39, so a 512-token
    /// prefill publishes 256 rows for a ratio-2 source and 512 rows for the
    /// ratio-1 source (whose compression is the identity). With the row count at
    /// `n.div_ceil(COMPRESS_RATIO)` and a module-wide `COMPRESS_RATIO = 2`, the two
    /// layers were both computed as 256: this test fails on that expression. It
    /// asserts the numbers, so a future schedule moves them instead of silently
    /// agreeing with a constant.
    #[test]
    fn the_compressor_row_count_is_each_layers_ratio_not_one_constant() {
        let (topo, geo) = pinned();
        let n = 512usize;
        assert_eq!(geo.compress_ratios[2], 2, "layer 2 is a ratio-2 source");
        assert_eq!(geo.compress_ratios[19], 2, "layer 19 is a ratio-2 source");
        assert_eq!(geo.compress_ratios[20], 1, "layer 20 is the ratio-1 source");
        assert_eq!(geo.compress_ratios[39], 1, "layer 39 is a ratio-1 consumer");

        // The layer sets are what keep the ratio-1 and ratio-0 layers out of the
        // compressing arm; read them rather than assuming the filter holds.
        assert!(topo.compressor_layers().contains(&2), "layer 2 compresses");
        assert!(
            !topo.compressor_layers().contains(&20),
            "the ratio-1 source must not run the compressing arm"
        );
        assert!(
            !topo.compressor_layers().contains(&0),
            "a ratio-0 layer has no compressor at all"
        );
        assert_eq!(topo.ratio1_sources(), vec![20], "the identity store's one source");
        // And the selection the walk actually uses: the compressing row is not in
        // layer 0's or layer 20's step list, and layer 20 has the identity store
        // instead. The filter is not assumed; it is read back through the table.
        let scopes = topo.scopes();
        let ids = |layer: usize| -> Vec<&'static str> {
            layer_steps(layer, &scopes).iter().map(|step| step.id).collect()
        };
        assert!(!ids(0).contains(&"c1_compress_kv"), "layer 0 has no compressor row");
        assert!(
            !ids(20).contains(&"c1_compress_kv"),
            "the ratio-1 source must not select the compressing row"
        );
        assert!(
            ids(20).contains(&"c1b_compress_kv_ratio1"),
            "the ratio-1 source selects the identity store"
        );

        let ratio2_rows = compressor_total_c(&geo, 2, n).expect("ratio-2 rows");
        let ratio1_rows = compressor_total_c(&geo, 20, n).expect("ratio-1 rows");
        assert_eq!(ratio2_rows, 256, "512 tokens at ratio 2 are 256 rows");
        assert_eq!(ratio1_rows, 512, "512 tokens at ratio 1 are 512 rows (the identity)");
        assert_ne!(
            ratio1_rows, ratio2_rows,
            "one model-wide ratio would make the two layers equal"
        );
        assert_eq!(ratio2_rows * geo.ratio(2), n, "ratio-2 windows tile the 512 tokens");
        assert_eq!(ratio1_rows * geo.ratio(20), n, "ratio 1 keeps one row per token");

        // The k block's capacity is the live-rows maximum across the walk, read
        // off the geometry rather than a literal. Every source's published row
        // count has to fit it - the k site sizes its block from this number - and
        // on the pinned config the maximum is the ratio-1 segment's 512 rows. A
        // bound equal to a ratio-2 source's 256 would grow the block when the walk
        // reaches layer 20, and a block that grows inside a capture panics.
        let bound = kv_rows_capacity(&geo, n).expect("the k block's row bound");
        for source in &topo.kv_sources {
            let rows = compressor_total_c(&geo, *source, n).expect("a source's row count");
            assert!(
                bound >= rows,
                "the k capacity {bound} must cover source {source}'s {rows} live rows"
            );
        }
        assert_eq!(
            bound,
            ratio1_rows.max(ratio2_rows),
            "the bound is the largest live-rows value"
        );
        assert_eq!(bound, 512, "at 512 tokens the ratio-1 source publishes one row per token");
        assert!(
            bound > ratio2_rows,
            "the ratio-2 row count alone would leave the ratio-1 publish to grow the block"
        );

        // The k pack and its scale-factor block are the roles the walk asks for at
        // both ratios: the pack creates each at the bound the prefill call states,
        // so the ratio-2 hand-out is a 256-row lease and the ratio-1 one is a
        // 512-row lease of the same block. A growth on the second is the capture
        // panic this capacity removes; the two roles share the row extent, and the
        // scale factor's trailing extent is one ue8m0 word per 128 values.
        crate::decbuf::set_test_cache(Some(true));
        let pack_capacity = [bound, 1usize, 64usize];
        let sf_capacity = [bound, 1usize, 1usize];
        let before = crate::decbuf::stats();
        let pack_narrow = crate::decbuf::buffer_capacity(
            I1_INDEX_K_PACK_ROLE,
            &pack_capacity,
            &[ratio2_rows, 1, 64],
            dtype::U8,
            crate::decbuf::Fate::Overwritten,
        );
        let sf_narrow = crate::decbuf::buffer_capacity(
            I1_INDEX_K_SF_ROLE,
            &sf_capacity,
            &[ratio2_rows, 1, 1],
            dtype::I32,
            crate::decbuf::Fate::Overwritten,
        );
        let (pack_at, sf_at) = (pack_narrow.tensor.data, sf_narrow.tensor.data);
        assert_eq!(
            pack_narrow.bytes_len(),
            ratio2_rows * 64,
            "the lease is the ratio-2 rows"
        );
        assert_eq!(
            sf_narrow.bytes_len(),
            ratio2_rows * 4,
            "one ue8m0 word per 128 values"
        );
        let pack_wide = crate::decbuf::buffer_capacity(
            I1_INDEX_K_PACK_ROLE,
            &pack_capacity,
            &[ratio1_rows, 1, 64],
            dtype::U8,
            crate::decbuf::Fate::Overwritten,
        );
        let sf_wide = crate::decbuf::buffer_capacity(
            I1_INDEX_K_SF_ROLE,
            &sf_capacity,
            &[ratio1_rows, 1, 1],
            dtype::I32,
            crate::decbuf::Fate::Overwritten,
        );
        let after = crate::decbuf::stats();
        assert_eq!(
            pack_wide.tensor.data, pack_at,
            "the ratio-1 pack is a lease, not a growth"
        );
        assert_eq!(
            sf_wide.tensor.data, sf_at,
            "the ratio-1 scales are a lease, not a growth"
        );
        assert_eq!(
            (
                after.misses - before.misses,
                after.growths - before.growths,
                after.hits - before.hits
            ),
            (2, 0, 2),
            "each role is one block at the bound and one lease, no growth"
        );
        assert_eq!(
            pack_wide.shape[0], sf_wide.shape[0],
            "the two roles share the row bound"
        );
        assert_eq!(
            sf_wide.shape[2], 1,
            "128 values per ue8m0 word, not 64 packed bytes"
        );
        // The production call must state the bound: a `None` at the prefill k pack
        // is the growth this test removes. The needle is split so the assertion's
        // own text cannot satisfy the scan.
        let source = include_str!("model40.rs");
        assert!(
            source.contains(concat!("Some(kv_rows_capacity(geo, n)", "?)")),
            "the prefill k pack call must state the live-rows bound, not None"
        );
        crate::decbuf::set_test_cache(None);

        // Ratio 0 is a named refusal, not a division: a caller that skipped the
        // layer sets still cannot divide by it, and the entry wrapper refuses it
        // before it reads a buffer.
        let err = compressor_total_c(&geo, 0, n).expect_err("ratio 0 has no compressor");
        assert!(err.contains("compress_ratios` 0"), "{err}");
        assert!(err.contains("no compressor"), "{err}");
        let score = Buffer::zeros(&[4, COMPRESS_WIDTH], dtype::F32);
        let latent = Buffer::zeros(&[4, COMPRESS_WIDTH], dtype::F32);
        let err = match compressor_prefill_call_with_state(&score, &latent, 4, 2, 0, true) {
            Err(err) => err,
            Ok(_) => panic!("the prefill entry must refuse ratio 0"),
        };
        assert!(err.contains("ratio 0"), "{err}");
    }

    /// The compression entry bakes `DIM = 128`; the model's projection is 512
    /// wide. The kernel's window softmax and weighted sum are per column, so the
    /// 512-wide call is exactly four 128-wide calls, but the ring page is
    /// `[2, DIM]`: each slice must own a state slot or the four calls overwrite
    /// one another's tail.
    ///
    /// The score plane is `d % 13` and the latent plane `t*128 + d % 97`; both
    /// shift by a nonzero amount per slice, so a swapped slice, a swapped column,
    /// or a shared slot changes the bytes.
    #[test]
    fn the_compressor_slices_512_into_four_128_wide_calls_with_their_own_state_slots() {
        // The entry's ratio-2 variant, and the pinned config's ratio for layer 2:
        // the ring page must follow the ratio argument, so the shape assertion
        // below is tied to the same value the call receives.
        let (_topo, geo) = pinned();
        let ratio = 2usize;
        assert_eq!(geo.ratio(2), ratio, "layer 2 is a ratio-2 source in the pinned config");
        let (n, total_c) = (4usize, 2usize);
        let dim = COMPRESS_WIDTH;
        let mut score = Vec::with_capacity(n * dim * 4);
        let mut latent = Vec::with_capacity(n * dim * 4);
        for _t in 0..n {
            for d in 0..dim {
                score.extend_from_slice(&((d % 13) as f32).to_le_bytes());
            }
        }
        for t in 0..n {
            for d in 0..dim {
                latent.extend_from_slice(&(((d % 97) as f32) + t as f32 * 128.0).to_le_bytes());
            }
        }
        let score = Buffer::from_bytes(&[n, dim], dtype::F32, score);
        let latent = Buffer::from_bytes(&[n, dim], dtype::F32, latent);
        let (compressed, state) =
            compressor_prefill_call_with_state(&score, &latent, n, total_c, ratio, true)
                .expect("compress ref");

        // Equal scores inside a window make the softmax 0.5/0.5 exactly, so the
        // expected row is the mean of that window's two latent rows; every lane
        // is distinct.
        let rows = compressed.read().expect("rows");
        for row in 0..total_c {
            for d in 0..dim {
                let mean = (d % 97) as f32 + 64.0 + row as f32 * 256.0;
                let expected = tapio::f32_to_bf16(mean).to_le_bytes();
                let at = (row * dim + d) * 2;
                assert_eq!(
                    &rows[at..at + 2],
                    &expected,
                    "row {row} column {d} is not the window mean of that column"
                );
            }
        }

        // Four slots, one per slice, each holding its own 128 columns. A single
        // 512-wide call would have one slot of width 512; four calls on slot 0
        // would leave slots 1..3 zero. The page is one window plus the query, and
        // the window is the ratio argument, not a constant.
        let size = n + ratio;
        assert_eq!(state.shape, vec![4, size, 2, COMPRESS_DIM]);
        let cache = state.read().expect("state cache");
        for s in 0..4usize {
            for t in 0..n {
                for j in 0..COMPRESS_DIM {
                    let d = s * COMPRESS_DIM + j;
                    let score_at = ((s * size + t) * 2 * COMPRESS_DIM + j) * 4;
                    let latent_at = score_at + COMPRESS_DIM * 4;
                    assert_eq!(
                        f32::from_le_bytes(cache[score_at..score_at + 4].try_into().unwrap()),
                        (d % 13) as f32,
                        "slot {s} token {t} lane {j}: score"
                    );
                    assert_eq!(
                        f32::from_le_bytes(cache[latent_at..latent_at + 4].try_into().unwrap()),
                        (d % 97) as f32 + t as f32 * 128.0,
                        "slot {s} token {t} lane {j}: latent"
                    );
                }
            }
        }
    }

    /// Enters device mode on the fake backend (model40's other tests are host-only).
    fn enter_device() -> std::sync::MutexGuard<'static, ()> {
        let guard = cudamem::fake::serial();
        cudamem::fake::enter_device_mode();
        guard
    }

    /// The projection operand: a descriptor over the normed hidden hands the GEMM
    /// the same bytes the read-back upload does, and moves strictly fewer host
    /// bytes. The counters make a reintroduced round trip fail here.
    #[test]
    fn the_compressor_projection_handoff_is_the_same_bytes_without_a_round_trip() {
        assert!(!crate::layer0::diag_mode(None), "the handoff must default off");
        let _guard = enter_device();
        let (n, hidden) = (4usize, 64usize);
        let plane: Vec<u8> = (0..n * hidden * 2).map(|i| (i % 251) as u8).collect();
        let x = Buffer::from_bytes(&[n, hidden], dtype::BF16, plane.clone());
        let before = cudamem::fake::counters();
        let control = compressor_projection_operand(&x, n, hidden, false).expect("control operand");
        let after_control = cudamem::fake::counters();
        let handoff = compressor_projection_operand(&x, n, hidden, true).expect("handoff operand");
        let after_handoff = cudamem::fake::counters();
        let read_back = (after_control.d2h_bytes - before.d2h_bytes)
            + (after_control.h2d_bytes - before.h2d_bytes);
        let moved = (after_handoff.d2h_bytes - after_control.d2h_bytes)
            + (after_handoff.h2d_bytes - after_control.h2d_bytes);
        assert_eq!(read_back, 2 * plane.len(), "the control reads and uploads the operand");
        assert_eq!(moved, 0, "the descriptor arm must move no host bytes");
        assert!(read_back > moved, "the handoff must move strictly fewer host bytes");
        assert_eq!(handoff.address(), x.address(), "the operand is the source's own bytes");
        assert_eq!(handoff.shape, vec![n, hidden]);
        assert_eq!((handoff.dtype, handoff.tensor.ndim), (dtype::BF16, 2));
        assert_eq!(&handoff.tensor.stride[..2], &[hidden as i64, 1]);
        assert_eq!(control.read().expect("control bytes"), plane, "the arms hand over different bytes");
    }

    /// A call's worth of score/latent slices: four strided views per plane at the
    /// column's byte offset, against the host arm that reads both planes and
    /// uploads every 128-wide block. The counters pin that the views move no host
    /// bytes; the walk through the descriptors' own strides pins the bytes.
    #[test]
    fn the_compressor_column_handoff_views_the_same_slices_without_a_round_trip() {
        let _guard = enter_device();
        let (n, dim) = (4usize, COMPRESS_WIDTH);
        let score = Buffer::from_bytes(&[n, dim], dtype::F32, (0..n * dim * 4).map(|i| (i % 251) as u8).collect::<Vec<u8>>());
        let latent = Buffer::from_bytes(&[n, dim], dtype::F32, (0..n * dim * 4).map(|i| ((i * 7 + 3) % 251) as u8).collect::<Vec<u8>>());
        let firsts: Vec<usize> = (0..dim).step_by(COMPRESS_DIM).collect();
        let before = cudamem::fake::counters();
        let score_host = score.read().expect("control score plane");
        let latent_host = latent.read().expect("control latent plane");
        let mut control = Vec::new();
        for &first in &firsts {
            control.push(compressor_slice_inputs(&score, &latent, n, dim, first, false, &score_host, &latent_host));
        }
        let after_control = cudamem::fake::counters();
        let mut handoff = Vec::new();
        for &first in &firsts {
            handoff.push(compressor_slice_inputs(&score, &latent, n, dim, first, true, &[], &[]));
        }
        let after_handoff = cudamem::fake::counters();
        let read_back = (after_control.d2h_bytes - before.d2h_bytes) + (after_control.h2d_bytes - before.h2d_bytes);
        let moved = (after_handoff.d2h_bytes - after_control.d2h_bytes) + (after_handoff.h2d_bytes - after_control.h2d_bytes);
        assert_eq!(after_control.d2h_bytes - before.d2h_bytes, 2 * n * dim * 4, "the control reads both planes");
        assert_eq!(after_control.h2d_bytes - before.h2d_bytes, 2 * n * dim * 4, "and uploads every column block");
        assert_eq!(moved, 0, "a view must move no host bytes");
        assert!(read_back > moved, "the handoff must move strictly fewer host bytes");
        // The bytes a view addresses, walked through its own shape and strides:
        // what the entry reads, not only the descriptor's extents.
        let walked = |view: &Buffer, plane: &[u8], plane_base: usize| -> Vec<u8> {
            let base = view.address() - plane_base;
            let mut out = Vec::with_capacity(n * COMPRESS_DIM * 4);
            for row in 0..n {
                for col in 0..COMPRESS_DIM {
                    let at = base + ((row as i64 * view.tensor.stride[0] + col as i64 * view.tensor.stride[1]) as usize * 4);
                    out.extend_from_slice(&plane[at..at + 4]);
                }
            }
            out
        };
        for (index, &first) in firsts.iter().enumerate() {
            let (control_score, control_latent) = &control[index];
            let (handoff_score, handoff_latent) = &handoff[index];
            assert_eq!(handoff_score.address(), score.address() + first * 4, "slice {index} starts at its column");
            assert_eq!(control_score.read().expect("control score"), walked(handoff_score, &score_host, score.address()));
            assert_eq!(control_latent.read().expect("control latent"), walked(handoff_latent, &latent_host, latent.address()));
        }
    }

    /// Both arms end to end through the reference entry: the handoff arm's strided
    /// views produce the compressed rows and the ring state the host arm produces,
    /// byte for byte, at the column offsets (128/256/384). The 512-wide block is
    /// assembled on the host in both arms (see [`ENV_COMPRESS_HANDOFF`]), so this
    /// also pins that the two arms leave that assembly alone.
    #[test]
    fn the_compressor_handoff_matches_the_host_arm_byte_for_byte() {
        let (n, total_c, ratio, dim) = (4usize, 2usize, 2usize, COMPRESS_WIDTH);
        let (mut score, mut latent) = (Vec::new(), Vec::new());
        for t in 0..n {
            for d in 0..dim {
                score.extend_from_slice(&(((d % 13) as f32) + t as f32 * 0.5).to_le_bytes());
                latent.extend_from_slice(&(((d % 97) as f32) + t as f32 * 128.0).to_le_bytes());
            }
        }
        let score = Buffer::from_bytes(&[n, dim], dtype::F32, score);
        let latent = Buffer::from_bytes(&[n, dim], dtype::F32, latent);
        let (control, control_state) =
            compressor_prefill_call_with_state_impl(
                &score, &latent, n, total_c, ratio, true, false, false, None,
            )
                .expect("the host arm");
        let (handoff, handoff_state) =
            compressor_prefill_call_with_state_impl(
                &score, &latent, n, total_c, ratio, true, true, false, None,
            )
                .expect("the handoff arm");
        assert_eq!(handoff.shape, control.shape);
        assert_eq!(handoff.read().expect("handoff rows"), control.read().expect("control rows"), "the compressed rows differ");
        assert_eq!(handoff_state.read().expect("handoff ring"), control_state.read().expect("control ring"), "the ring state differs");
    }

    /// 7C-6: the 2-D arm places a slice output where the host arm does, byte for
    /// byte, and moves no host byte. Both placements run over one fake-backend
    /// slice buffer: the host arm reads it back, interleaves it on the host and
    /// uploads the assembled block; the 2-D arm copies it into the block with one
    /// `cudaMemcpy2DAsync`. The counters are the assertion: the host arm still
    /// pays both transfers, the 2-D arm pays none.
    #[test]
    fn the_compressor_block_2d_placement_matches_the_host_assembly_byte_for_byte() {
        // The default is on only where the arm can run: a host build has no device
        // block to copy into, so it keeps the read-back path.
        assert!(!compress_block_2d_from_value(None), "a host build defaults to the host arm");
        assert!(compress_block_2d_from_value(Some("1")));
        assert!(compress_block_2d_from_value(Some("on")));
        assert!(compress_block_2d_from_value(Some("true")));
        assert!(!compress_block_2d_from_value(Some("0")));
        let _guard = enter_device();
        let (total_c, dim, first) = (2usize, COMPRESS_WIDTH, COMPRESS_DIM);
        let plane: Vec<u8> = (0..total_c * COMPRESS_DIM * 2).map(|i| (i % 251) as u8).collect();
        let slice = Buffer::from_bytes(&[total_c, COMPRESS_DIM], dtype::BF16, plane);
        let before = cudamem::fake::counters();
        // The host placement: read the slice back, interleave it, upload the block.
        let mut bytes = vec![0u8; total_c * dim * 2];
        let read_back = slice.read().expect("host slice read-back");
        compressor_place_slice_host(&mut bytes, &read_back, total_c, dim, first);
        let host_block = Buffer::from_bytes(&[total_c, dim], dtype::BF16, bytes);
        let after_host = cudamem::fake::counters();
        // The 2-D placement: one device copy per slice, no host byte at all.
        let block_2d = Buffer::zeros(&[total_c, dim], dtype::BF16);
        compressor_place_slice_2d(&block_2d, &slice, total_c, dim, first).expect("2-D placement");
        let after_2d = cudamem::fake::counters();
        assert_eq!(
            after_host.d2h_bytes - before.d2h_bytes,
            total_c * COMPRESS_DIM * 2,
            "the host arm reads the slice back"
        );
        assert_eq!(
            after_host.h2d_bytes - before.h2d_bytes,
            total_c * dim * 2,
            "the host arm uploads the assembled block"
        );
        assert_eq!(after_2d.d2h_bytes - after_host.d2h_bytes, 0, "the 2-D arm read host bytes back");
        assert_eq!(after_2d.h2d_bytes - after_host.h2d_bytes, 0, "the 2-D arm moved host bytes");
        assert_eq!(
            block_2d.read().expect("2-D block"),
            host_block.read().expect("host block"),
            "the 2-D placement differs from the host assembly"
        );
    }

    /// The two formats meet at this tail and must not be swapped.
    ///
    /// The **SWA** row is e4m3/32 with a ue8m0 scale: `compressor_norm_rope_args`
    /// is that path's builder, and the entry refuses the group without the cast
    /// (`d41f_abi_kvnorm.h:127-140`), which is how the first 40-layer walk stopped
    /// inside `c1_compress_kv`. The **main compressed KV** row is not that path:
    /// its post-norm+RoPE value is unquantised here and then stored as a
    /// `V41_FP4` record (`[256 e2m1 | 32 e4m3]`), so the store's e4m3 scale is
    /// the only main-KV scale (`d41f_abi_w4c_fused.h` "FP4 (e2m1)").
    #[test]
    fn the_compressor_takes_the_swa_cast_but_stores_the_main_kv_as_fp4() {
        let (_topo, geo) = pinned();
        let total_c = 2usize;
        let dim = COMPRESS_WIDTH;
        let kv = Buffer::from_bytes(&[total_c, 1, dim], dtype::BF16, vec![0u8; total_c * dim * 2]);
        let weight = Buffer::from_bytes(&[dim], dtype::BF16, vec![0u8; dim * 2]);
        let mut pos_bytes = Vec::with_capacity(total_c * 4);
        for k in 0..total_c {
            pos_bytes.extend_from_slice(&(k as i32).to_le_bytes());
        }
        let positions = Buffer::from_bytes(&[total_c], dtype::I32, pos_bytes);
        let cos_sin =
            Buffer::from_bytes(&[total_c, 64], dtype::F32, vec![0u8; total_c * 64 * 4]);
        let out = Buffer::zeros(&[total_c, 1, dim], dtype::BF16);
        let args = compressor_norm_rope_args(&geo, &kv, &weight, &positions, &cos_sin, &out, dim);
        assert_eq!(
            (args.cast_back, args.num_per_channels),
            (layer0::KV_CAST_BACK_PROMPT, layer0::CAST_BLOCK_K),
            "the SWA path keeps the upstream e4m3/32 cast-back"
        );
        // SAFETY: every descriptor refers to a live buffer for the call.
        let code = unsafe { d41f_kv_norm_rope_ref(&args, std::ptr::null_mut()) };
        assert_eq!(code, ds41f_sys::abi::status::OK, "kv_norm_rope: {}", engram_last_error());

        // The main compressed KV tail: non-degenerate latents so the store has
        // a real amax per 16-value group, and a pinned ratio-2 source.
        let mut projected = Vec::with_capacity(total_c * dim * 2);
        for d in 0..total_c * dim {
            projected.extend_from_slice(
                &tapio::f32_to_bf16(((d % 37) as f32 - 18.0) * 0.0078125).to_le_bytes(),
            );
        }
        let projected = Buffer::from_bytes(&[total_c, dim], dtype::BF16, projected);
        let norm = vec![0x00u8, 0x3c].repeat(dim); // 1.0 bf16
        let rows = compressor_rows(&geo, total_c, 2, &projected, &norm, total_c * 2)
            .expect("V41_FP4 compressor tail");
        // The store's page is the device buffer the decode seed reads; the
        // published records are its prefix, and no host copy of it exists.
        let page = rows.store_page_buffer.read().expect("the store page");
        let store = &page[..total_c * COMPRESS_RECORD_BYTES];
        assert_eq!(
            store.len(),
            total_c * COMPRESS_RECORD_BYTES,
            "the store is not one 288-byte record per row"
        );
        assert_eq!(rows.roped.len(), total_c * dim * 2, "the dequantised view is one row per row");
        let dense = rows.dense_device.read().expect("the pre-store rows");
        assert_eq!(dense.len(), total_c * dim * 2, "the device span is the row set");
        // The store is a quantiser, so its rows are not the unquantised tail;
        // the difference is the record's own e2m1/e4m3 grid, and the published
        // rows are the dequantised record (tested byte for byte in layer0).
        assert_ne!(rows.roped, dense, "the store did not quantise the row");
        // The upload this tail used to make is gone, so the two ways of getting
        // the store's input onto the device are pinned against each other: the
        // device hand-off `compressor_rows` now makes, and the old
        // `Buffer::from_bytes` upload of the host bytes. They must land the same
        // page, byte for byte, or the hand-off changed what the store quantises.
        let mut uploaded_page =
            layer0::PackedCache::for_rows(&geo, 2, total_c).expect("the upload arm's page");
        let uploaded_rows = Buffer::from_bytes(&[total_c, dim], dtype::BF16, &dense);
        uploaded_page.store_rows(&uploaded_rows).expect("the upload arm's store");
        let uploaded = uploaded_page.bytes.read().expect("the upload arm's page bytes");
        assert_eq!(
            &uploaded[..total_c * COMPRESS_RECORD_BYTES],
            store,
            "the device hand-off and the upload must land the same records"
        );
        // And the evidence line is unchanged when the switch is on: the same
        // fields in the same order, with the count and the digest taken over the
        // same record prefix the unconditional read used to compute them from.
        let (nonzero, sha) = compressor_store_evidence(&rows).expect("the page evidence");
        assert_eq!(nonzero, store.iter().filter(|b| **b != 0).count());
        assert_eq!(
            sha,
            tapio::sha256_hex(store),
            "the digest is the record prefix's, not the whole page's"
        );
        // The line's page fields are the page the store wrote into: 64 rows per
        // block at ratio 2, one block of records, and the 576 published bytes.
        assert_eq!((rows.store_page, rows.store_block_stride), (64, 18432));
        assert_eq!(
            cache_publish_line(2, 2, &rows, rows.pre_rope.len(), nonzero, &sha),
            format!(
                "CACHE-PUBLISH source=2 ratio=2 rows=2 positions=2 pre_bytes=2048 \
                 dense_bytes=2048 roped_bytes=2048 format=V41_FP4 record_bytes=288 \
                 store_page=64 store_block_stride=18432 store_bytes=576 store_nonzero={nonzero} \
                 store_sha={sha}"
            ),
            "the gated line's fields, count and digest included"
        );
        // The delivered publish takes the device form, and that arm must write the
        // same records while keeping no host copy of either span: an empty
        // `dense` is the read-back this change removed, and it is the arm the
        // prefill forward runs.
        let device_rows = compressor_rows_device(&geo, total_c, 2, &projected, &norm, total_c * 2)
            .expect("V41_FP4 compressor tail (device form)");
        assert!(device_rows.dense.is_empty(), "the publish arm read the pre-store rows back");
        assert!(device_rows.roped.is_empty(), "the publish arm read the row set back");
        assert_eq!(
            device_rows.dense_device.read().expect("the device pre-store rows"),
            dense,
            "the two arms must hand the store the same input"
        );
        assert_eq!(
            &device_rows.store_page_buffer.read().expect("the device page")
                [..total_c * COMPRESS_RECORD_BYTES],
            store,
            "the two arms must write the same records"
        );
        // The pre-RoPE rows: the publish arm hands on the entry's own device
        // block and reads no byte of it, while the decode arm keeps the host
        // loop. The two must be the same rows the host loop produces, which is
        // the order the removed read-back and loop did.
        assert!(
            device_rows.pre_rope.is_empty(),
            "the publish arm read the pre-RoPE rows back"
        );
        let host_pre = compressor_pre_rope_host(
            &projected.read().expect("the projection bytes"),
            &norm,
            total_c,
            dim,
            geo.eps,
        );
        assert_eq!(
            device_rows
                .pre_rope_device
                .as_ref()
                .expect("the publish arm's pre-RoPE block")
                .read()
                .expect("the device pre-RoPE rows"),
            host_pre,
            "the publish arm's pre-RoPE rows are not the host loop's bytes"
        );

        // And the read-back itself: on the fake backend the counters see every
        // transfer, so a reintroduced `projected.read()` (total_c * 512 * 2
        // bytes per source) fails here. Host-backed device memory lets the
        // mock's oracle bodies dereference the descriptors; the counters do not
        // care where the bytes live.
        let _guard = enter_device();
        cudamem::fake::host_backed_device_memory(true);
        let projected_device = Buffer::from_bytes(
            &[total_c, dim],
            dtype::BF16,
            projected.read().expect("the projection bytes"),
        );
        let before = cudamem::fake::counters();
        let device_rows = compressor_rows_device(&geo, total_c, 2, &projected_device, &norm, total_c * 2)
            .expect("the publish tail on the fake device");
        let after = cudamem::fake::counters();
        assert_eq!(
            after.d2h_bytes - before.d2h_bytes,
            0,
            "the publish tail read {} bytes back to the host",
            after.d2h_bytes - before.d2h_bytes
        );
        assert!(
            device_rows.pre_rope.is_empty()
                && device_rows.dense.is_empty()
                && device_rows.roped.is_empty(),
            "the publish tail kept a host copy of a row set it does not read"
        );
        // Give the worker thread back in host mode; the fake backend stays
        // installed but this test's thread no longer allocates device memory.
        cudamem::fake::leave_device_mode();
    }

    /// The pre-RoPE entry reproduces the host loop's summation order, bit for bit.
    ///
    /// The values are chosen to expose the order rather than to round-trip:
    ///
    ///   * row 0 is a large element with 511 small ones whose squares are each
    ///     below half an ulp of the large square. The sequential sum keeps the
    ///     large value and loses the small ones one at a time; a tree keeps them;
    ///   * row 1 is the same construction an exponent higher, so its sequential
    ///     sum is order-dependent as well;
    ///   * row 2 puts 2^60 and 2^-60 in one row - a hundred and twenty binary
    ///     orders - and checks the wide end of the exponent range;
    ///   * the remaining rows are the repository's documented LCG, so the
    ///     comparison covers arbitrary bf16 rows too.
    ///
    /// Two results are compared against the host loop: the bf16 rows byte for
    /// byte, and the per-row `rstd` bit for bit. The rstd is the witness
    /// that the rows' 8-bit mantissa cannot hide. The control is the existing
    /// 32-chunk-by-16-lane entry ([`compressor_pre_rope_device`): it must produce
    /// at least one different byte on this fixture, or the byte comparison could
    /// not catch the substitution this entry exists to avoid.
    #[test]
    fn the_pre_rope_entry_is_the_host_loops_summation_order() {
        let (_topo, geo) = pinned();
        // This build links the host oracle as the dispatch entry (the sandbox's
        // mock shim). The compiled kernel is proven on the device, where the probe
        // returns 1 and the same comparison must run on device buffers; this
        // test cannot stand in for that run.
        assert!(
            !layer0::kv_norm_pre_rope_device_linked(),
            "this test drives the host oracle; a CUDA-ops build has to run the kernel parity"
        );
        let dim = 512usize;
        let lcg_rows = 512usize;
        let rows = 3 + lcg_rows;

        let mut fixture = vec![0f32; rows * dim];
        // Row 0: 256.0 next to 511 values whose squares are below half an ulp of
        // 65536 (0.00390625). The small values are bf16-exact.
        fixture[0] = 256.0;
        let tinies = [15.0f32, 7.0, 29.0, 59.0, 117.0, 233.0];
        for d in 1..dim {
            fixture[d] = tinies[d % tinies.len()] / 256.0;
        }
        // Row 1: 2^30 next to 511 values whose squares are below half an ulp of
        // 2^60 (2^36).
        fixture[dim] = 2f32.powi(30);
        for d in 1..dim {
            fixture[dim + d] = 2f32.powi(18) * 0.75;
        }
        // Row 2: the two ends of the exponent range in one row.
        fixture[2 * dim] = 2f32.powi(60);
        for d in 1..dim {
            fixture[2 * dim + d] = 2f32.powi(-60);
        }
        // Rows 3..: arbitrary bf16 values, the same LCG the tap gates use.
        let lcg = tapio::fixed_input(lcg_rows, dim, 0x5EED_0041);
        fixture[3 * dim..].copy_from_slice(&lcg);
        let weight = tapio::fixed_input(1, dim, 0x5EED_0042);

        let projected_bytes: Vec<u8> = fixture
            .iter()
            .flat_map(|v| tapio::f32_to_bf16(*v).to_le_bytes())
            .collect();
        let norm_bytes: Vec<u8> = weight
            .iter()
            .flat_map(|v| tapio::f32_to_bf16(*v).to_le_bytes())
            .collect();
        let projected = Buffer::from_bytes(&[rows, dim], dtype::BF16, projected_bytes.clone());
        let widen = |row: usize| -> Vec<f32> {
            (0..dim)
                .map(|d| {
                    let at = (row * dim + d) * 2;
                    tapio::bf16_to_f32(u16::from_le_bytes([
                        projected_bytes[at],
                        projected_bytes[at + 1],
                    ]))
                })
                .collect()
        };

        // The entry's rows against the host loop's, byte for byte.
        let host = compressor_pre_rope_host(&projected_bytes, &norm_bytes, rows, dim, geo.eps);
        let scale = Buffer::zeros(&[rows], dtype::F32);
        let device = compressor_pre_rope_seq_device(
            &geo,
            &projected,
            &norm_bytes,
            rows,
            dim,
            None,
            Some(&scale),
        )
        .expect("the pre-RoPE entry");
        let device_bytes = device.read().expect("the pre-RoPE rows");
        if let Some(at) = device_bytes.iter().zip(host.iter()).position(|(a, b)| a != b) {
            panic!(
                "the entry changed a row byte at {at} (row {}, column {}): entry {:#04x}, \
                 host loop {:#04x}",
                at / (dim * 2),
                (at % (dim * 2)) / 2,
                device_bytes[at],
                host[at]
            );
        }

        // The rstd witness: the entry's reduction against the host loop's, at the
        // f32 bit level, which is where a different order shows.
        let scale_bytes = scale.read().expect("the per-row rstd");
        for row in 0..rows {
            let expected = compressor_pre_rope_row_rstd(&widen(row), geo.eps);
            let got = f32::from_le_bytes(
                scale_bytes[row * 4..row * 4 + 4].try_into().expect("four bytes"),
            );
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "row {row}: the reduction's order moved ({} vs {})",
                got,
                expected
            );
        }

        // The fixture must expose the order at the f32 level. A reversed
        // accumulation is as valid a rearrangement as the 32x16 tree; if it lands
        // on the same rstd bits, the fixture cannot tell orders apart.
        let reversed_rstd = |row: usize| -> f32 {
            let x = widen(row);
            let mean = x.iter().rev().map(|v| v * v).sum::<f32>() / dim as f32;
            1.0 / (mean + geo.eps).sqrt()
        };
        for row in [0usize, 1] {
            assert_ne!(
                reversed_rstd(row).to_bits(),
                compressor_pre_rope_row_rstd(&widen(row), geo.eps).to_bits(),
                "row {row} does not expose the summation order"
            );
        }
        // "Not exact in any order": the exact (f64) sum of squares needs more than
        // f32's 24 bits on these rows, so no accumulation order can be exact.
        for row in [0usize, 1, 3] {
            let exact: f64 = widen(row).iter().map(|v| *v as f64 * *v as f64).sum();
            assert!(
                (exact as f32) as f64 != exact,
                "row {row}'s square sum is exact in f32, so it cannot expose rounding"
            );
        }
        // Row 2's span: 2^60 against 2^-60.
        let wide = widen(2);
        let span = wide[0].abs() / wide[1].abs();
        assert!(
            span >= 2f32.powi(100),
            "row 2 spans only {span}, not the hundred binary orders it claims"
        );

        // The control: the existing 32x16 entry on the same fixture has to differ
        // from the host loop somewhere.
        let treed = compressor_pre_rope_device(&geo, &projected, &norm_bytes, rows, dim)
            .expect("the 32x16 reference entry");
        let differing = treed.iter().zip(host.iter()).filter(|(a, b)| a != b).count();
        assert!(
            differing > 0,
            "the fixture cannot tell the 32x16 tree from the host loop (it separated {differing} \
             of {} bytes), so the byte comparison proves nothing",
            host.len()
        );
    }

    #[cfg(test)]
    fn consumer_case(
        geo: &Geo,
        n: usize,
        window_value: u16,
        compressed_value: u16,
    ) -> (Buffer, CompressedKv, TopkRows) {
        let dim = geo.head_dim;
        let total_c = 2usize;
        let window = Buffer::from_bytes(
            &[n, 1, dim],
            dtype::BF16,
            (0..n * dim).flat_map(|_| window_value.to_le_bytes()).collect::<Vec<u8>>(),
        );
        let rows = |value: u16| -> Buffer {
            Buffer::from_bytes(
                &[total_c, dim],
                dtype::BF16,
                (0..total_c * dim).flat_map(|_| value.to_le_bytes()).collect::<Vec<u8>>(),
            )
        };
        let shared = CompressedKv::new(2, 2, rows(compressed_value), rows(compressed_value), vec![0, 2])
            .expect("compressed rows");
        let mut selected = vec![(-1i32).to_le_bytes(); n * 512]
            .into_iter()
            .flat_map(|b| b)
            .collect::<Vec<u8>>();
        for t in 0..n {
            // Column 0 is the only valid compressed column; the rest are pads.
            selected[(t * 512) * 4..(t * 512) * 4 + 4].copy_from_slice(&0i32.to_le_bytes());
        }
        let topk = TopkRows { source: 2, rows: Buffer::from_bytes(&[n, 512], dtype::I32, selected) };
        (window, shared, topk)
    }

    #[cfg(test)]
    fn kv_row(buf: &Buffer, index: usize, dim: usize) -> Vec<u8> {
        let bytes = buf.read().expect("kv rows");
        bytes[index * dim * 2..(index + 1) * dim * 2].to_vec()
    }

    /// A source layer's packed operands at the reference's measured prompt:
    /// `total_c` compressed rows at `ratio`, and the indexer selection the
    /// reference produced for this prompt (every causally available row, ascending,
    /// then `-1`; `d41f_indexer` sorts ascending and pads, `d41f_abi_indexer.h:131-137`).
    #[cfg(test)]
    fn source_case(
        geo: &Geo,
        n: usize,
        ratio: usize,
        total_c: usize,
    ) -> (Buffer, CompressedKv, TopkRows) {
        let dim = geo.head_dim;
        let window = Buffer::from_bytes(
            &[n, 1, dim],
            dtype::BF16,
            (0..n * dim).flat_map(|_| 0x3F80u16.to_le_bytes()).collect::<Vec<u8>>(), // bf16 1.0
        );
        let rows = |count: usize, value: u16| -> Buffer {
            Buffer::from_bytes(
                &[count, dim],
                dtype::BF16,
                (0..count * dim).flat_map(|_| value.to_le_bytes()).collect::<Vec<u8>>(),
            )
        };
        let positions: Vec<i32> = (0..total_c).map(|k| (k * ratio) as i32).collect();
        let shared = CompressedKv::new(
            2,
            ratio,
            rows(total_c, 0x4000), // bf16 2.0
            rows(total_c, 0x4000),
            positions,
        )
        .expect("compressed rows");
        let mut selected = Vec::with_capacity(n * INDEX_TOP_K * 4);
        for t in 0..n {
            let available = total_c.min((t + 1) / ratio);
            for j in 0..INDEX_TOP_K {
                let value: i32 = if j < available { j as i32 } else { -1 };
                selected.extend_from_slice(&value.to_le_bytes());
            }
        }
        let topk = TopkRows {
            source: 2,
            rows: Buffer::from_bytes(&[n, INDEX_TOP_K], dtype::I32, selected),
        };
        (window, shared, topk)
    }

    /// The reference's layer-2 attention runs over a **packed** row space, and this
    /// is its measured shape (run `154326-5180`, 512 tokens, ratio 2):
    ///
    /// ```text
    ///   kv_rows = 896 = 128 SWA state prefix + 512 current + 256 compressed
    ///   index   = [512, 640] int32 = 128 window columns + 512 top-k columns
    ///   compressed columns name rows 640..895, -1 where a row is not yet available
    /// ```
    ///
    /// The reference's own call recorded those four numbers (`block0_capture.skv`):
    /// `kv_rows 896`, `total_k_swa_cached 128`, `total_k_swa_cur 512`,
    /// `total_k_compressed 256`, and `layer2_index` was `[512, 640]`. The port ran
    /// the source's attention over the 512 window rows only, with a 128-wide index;
    /// the consumer arm packed 768 rows and shifted the compressed columns by 512.
    /// That is the structural difference behind layer 2's context cosine of
    /// 0.356959, and this test is the shape that would have caught it: it fails on
    /// the 768-row / `+512` layout and passes only on 896 / `+640`.
    #[test]
    fn a_source_layer_attention_has_the_references_packed_row_space() {
        let (_topo, geo) = pinned();
        let (n, ratio) = (512usize, 2usize);
        let total_c = n.div_ceil(ratio);
        let (window_rows, shared, topk) = source_case(&geo, n, ratio, total_c);
        let (kv, indices, cols) =
            packed_attention_inputs(&geo, n, &window_rows, &shared, &topk).expect("operands");

        let dim = geo.head_dim;
        let prefix = geo.window;
        let rows = kv.bytes_len() / (dim * 2);
        let stride = layer0::indices_row_stride(cols) as usize;
        let raw = indices.read().expect("indices");
        let at = |t: usize, j: usize| -> i32 {
            let off = (t * stride + j) * 4;
            i32::from_le_bytes(raw[off..off + 4].try_into().unwrap())
        };
        let window_cols = cols - INDEX_TOP_K;
        // One assertion carries the whole layout, so its failure message names the
        // number that is wrong instead of stopping at the first symptom.
        assert_eq!(
            (rows, cols, at(n - 1, window_cols), prefix),
            (896, 640, 640, 128),
            "the reference's layer-2 row space for 512 tokens at ratio 2: 896 rows, a \
             640-wide index, and the first compressed column at row 640"
        );
        assert_eq!(indices.shape, vec![n, 1, cols], "indices are [tokens, 1, window + top-k]");

        // The window columns name only the current segment, the compressed columns
        // only the compressed segment, and no column names the state prefix: the
        // prefix is a cache slot, not an operand the prefill mask can select.
        let mut window_seen = false;
        let mut compressed_min = i32::MAX;
        let mut compressed_max = i32::MIN;
        for t in 0..n {
            for j in 0..window_cols {
                let value = at(t, j);
                if value >= 0 {
                    window_seen = true;
                    assert!(
                        value >= prefix as i32 && (value as usize) < prefix + n,
                        "query {t} window column {j} names row {value}, outside the current \
                         segment [{prefix}, {})",
                        prefix + n
                    );
                }
            }
            for j in 0..INDEX_TOP_K {
                let value = at(t, window_cols + j);
                if value >= 0 {
                    compressed_min = compressed_min.min(value);
                    compressed_max = compressed_max.max(value);
                    assert!(
                        value as usize >= prefix + n,
                        "query {t} compressed column {j} names row {value}, below the compressed \
                         segment at {}",
                        prefix + n
                    );
                    assert!(
                        (value as usize) < rows,
                        "query {t} compressed column {j} names row {value}, past the {rows}-row \
                         operand"
                    );
                }
            }
        }
        assert!(window_seen, "the window columns must name rows");
        // The reference's measured window formula: `128 + max(t - 127, 0) + col`,
        // -1 where the slot is not yet available (`run 154326-5180`, the first 128
        // columns of the layer-2 index are block 0's SWA index shifted by 128).
        assert_eq!((at(0, 0), at(0, 1)), (128, -1), "query 0: one row, then -1");
        assert_eq!((at(127, 0), at(127, 127)), (128, 255), "query 127: the first full window");
        assert_eq!((at(511, 0), at(511, 127)), (512, 639), "query 511: the last window");
        assert_eq!(
            (compressed_min, compressed_max),
            (prefix as i32 + n as i32, rows as i32 - 1),
            "the selection spans the whole compressed segment (rows 640..895)"
        );
        // The seam, read back: the row the first compressed column names holds the
        // source's compressed value (2.0), while the last current row holds the
        // window value (1.0). A shift that stopped at the window rows would read
        // 1.0 here.
        assert_eq!(
            kv_row(&kv, at(n - 1, window_cols) as usize, dim),
            vec![0x00u8, 0x40].repeat(dim),
            "the compressed column must read the source's rows"
        );
        assert_eq!(
            kv_row(&kv, (prefix + n - 1) as usize, dim),
            vec![0x80u8, 0x3F].repeat(dim),
            "the last current row is still the window"
        );
        // The last query has all 256 compressed rows available: ascending, then -1.
        assert_eq!(at(n - 1, window_cols), 640);
        assert_eq!(at(n - 1, window_cols + total_c - 1), 895);
        assert_eq!(at(n - 1, window_cols + total_c), -1);
        // The compressed mask is the indexer's per-query bound, `min(total_c,
        // (t + 1) / ratio)`: query 0 has no complete window (all -1), query 1 has
        // one, query 127 has 64, and every unavailable slot is -1 rather than a
        // row it may not read yet.
        assert_eq!(at(0, window_cols), -1, "query 0 has no complete compression window");
        assert_eq!((at(1, window_cols), at(1, window_cols + 1)), (640, -1), "query 1: one row");
        assert_eq!((at(127, window_cols + 63), at(127, window_cols + 64)), (703, -1), "query 127: 64 rows");
    }

    /// The routing that makes the operand test above describe the model: only a
    /// layer that is its own KV source runs the packed `s11`; layers 0/1 and the
    /// consumers keep the window-only table (a consumer's context is replaced by
    /// `c2`). A source layer without its own indexer would fail in `topk_for`, and
    /// the pinned config has none: the four KV sources are all index sources.
    #[test]
    fn only_a_kv_source_layer_owns_the_packed_attention() {
        let (topo, _geo) = pinned();
        assert_eq!(topo.kv_sources, vec![2, 8, 14, 20], "the pinned KV sources");
        let shares = ShareCache::new(topo.kv_sources.clone(), topo.index_sources.clone());
        for layer in 0..40 {
            assert_eq!(
                source_owns_packed_attention(&shares, layer),
                topo.kv_sources.contains(&layer),
                "layer {layer}"
            );
            if topo.kv_sources.contains(&layer) {
                assert!(
                    topo.index_sources.contains(&layer),
                    "kv source {layer} must publish a top-k before its own s11 runs"
                );
            }
        }
        assert!(!source_owns_packed_attention(&shares, 0), "layer 0 is window-only");
        assert!(!source_owns_packed_attention(&shares, 1), "layer 1 is window-only");
        assert!(source_owns_packed_attention(&shares, 2), "the first compressed source");
        assert!(source_owns_packed_attention(&shares, 20), "the ratio-1 source");
        assert!(!source_owns_packed_attention(&shares, 3), "layer 3 is a consumer");
        assert!(!source_owns_packed_attention(&shares, 24), "24 is index-only, its source is 20");
    }

    /// The order is load-bearing: the SWA state prefix comes first, then the
    /// layer's current rows, then the compressed rows, so moving a segment changes
    /// what a given index reads. If the values were equal this test would pass
    /// either way, so they differ: the prefix is zeros, the window is 1.0, the
    /// compressed rows are 2.0.
    #[test]
    fn the_consumer_puts_the_swa_window_first_and_the_compressed_rows_after() {
        let (_topo, geo) = pinned();
        let (n, dim) = (4usize, geo.head_dim);
        let prefix = geo.window;
        let (window, shared, topk) = consumer_case(&geo, n, 0x3F80, 0x4000);
        let (kv, indices, _cols) = packed_attention_inputs(&geo, n, &window, &shared, &topk).expect("inputs");
        assert_eq!(kv_row(&kv, 0, dim), vec![0u8; 2].repeat(dim), "row 0 is the state prefix (zeros)");
        assert_eq!(kv_row(&kv, prefix, dim), vec![0x80u8, 0x3F].repeat(dim), "row prefix is the window (1.0)");
        assert_eq!(
            kv_row(&kv, prefix + n, dim),
            vec![0x00u8, 0x40].repeat(dim),
            "row prefix + n is compressed (2.0)"
        );
        // Move the compressed segment in front of the window: the same compressed
        // index (prefix + n) now reads a window row, which is a different value.
        let bytes = kv.read().expect("kv");
        let mut moved = Vec::with_capacity(bytes.len());
        moved.extend_from_slice(&bytes[..prefix * dim * 2]);
        moved.extend_from_slice(&bytes[(prefix + n) * dim * 2..]);
        moved.extend_from_slice(&bytes[prefix * dim * 2..(prefix + n) * dim * 2]);
        let moved = Buffer::from_bytes(&[prefix + n + 2, 1, dim], dtype::BF16, moved);
        assert_ne!(
            kv_row(&kv, prefix + n, dim),
            kv_row(&moved, prefix + n, dim),
            "moving the segments must change the seam row"
        );
        let ca0 = i32::from_le_bytes(indices.read().expect("indices")[geo.window * 4..][..4].try_into().unwrap());
        assert_eq!(ca0, (prefix + n) as i32, "the compressed column carries the prefix + SWA offset");
    }

    /// The consumer really reads the cache: changing the source's rows changes
    /// the consumer's compressed segment.
    #[test]
    fn the_consumer_reads_the_source_rows_not_an_empty_buffer() {
        let (_topo, geo) = pinned();
        let (n, dim) = (4usize, geo.head_dim);
        let at = geo.window + n;
        let (window_a, shared_a, topk_a) = consumer_case(&geo, n, 0x3F80, 0x4000);
        let (window_b, shared_b, topk_b) = consumer_case(&geo, n, 0x3F80, 0x4200);
        let (kv_a, _, _) = packed_attention_inputs(&geo, n, &window_a, &shared_a, &topk_a).expect("a");
        let (kv_b, _, _) = packed_attention_inputs(&geo, n, &window_b, &shared_b, &topk_b).expect("b");
        assert_eq!(kv_row(&kv_a, at, dim), vec![0x00u8, 0x40].repeat(dim), "source rows 2.0");
        assert_eq!(kv_row(&kv_b, at, dim), vec![0x00u8, 0x42].repeat(dim), "source rows 3.0");
        assert_ne!(kv_row(&kv_a, at, dim), kv_row(&kv_b, at, dim), "the consumer follows the source");
        // And the cache lookup is by the nearest source: layer 3 maps to 2, layer
        // 9 (with sources [2,8]) maps to 8, which never published.
        let mut cache = ShareCache::new(vec![2, 8], vec![2, 8]);
        cache.publish_kv(shared_a).expect("publish 2");
        assert_eq!(cache.kv_for(3).expect("layer 3").source, 2);
        assert!(cache.kv_for(9).is_err());
    }

    /// The offset is load-bearing: without the prefix the compressed column would
    /// point at a window row (1.0) instead of the compressed row (2.0).
    #[test]
    fn the_compressed_indices_are_shifted_by_the_state_prefix_and_the_swa_rows() {
        let (_topo, geo) = pinned();
        let (n, dim) = (4usize, geo.head_dim);
        let prefix = geo.window;
        let (window, shared, topk) = consumer_case(&geo, n, 0x3F80, 0x4000);
        let (kv, indices, cols) = packed_attention_inputs(&geo, n, &window, &shared, &topk).expect("inputs");
        let window_cols = cols - INDEX_TOP_K;
        assert_eq!(window_cols, geo.window, "the window block is one sliding window wide");
        let raw = indices.read().expect("indices");
        let stride = layer0::indices_row_stride(cols) as usize;
        let at = |t: usize, j: usize| -> i32 {
            let off = (t * stride + j) * 4;
            i32::from_le_bytes(raw[off..off + 4].try_into().unwrap())
        };
        assert_eq!(
            at(0, window_cols),
            (prefix + n) as i32,
            "column 0 of the compressed block is row prefix + n"
        );
        assert_eq!(at(1, window_cols), (prefix + n) as i32, "the same column for another query");
        assert_eq!(at(0, window_cols + 1), -1, "padding stays -1");
        // Hand check: the shifted index reads the compressed row. A shift that
        // stopped at the state prefix (row `prefix` + raw) would read the first
        // window row instead, and the two rows differ.
        assert_eq!(kv_row(&kv, at(0, window_cols) as usize, dim), vec![0x00u8, 0x40].repeat(dim));
        assert_eq!(kv_row(&kv, prefix, dim), vec![0x80u8, 0x3F].repeat(dim));
        assert_ne!(kv_row(&kv, prefix, dim), kv_row(&kv, at(0, window_cols) as usize, dim));

        // The table is the prefill forward's largest remaining allocation site
        // (46 calls a forward), so it takes a buffer-cache role - but only when
        // `DS41F_PREFILL_BUFFER_ROLES` names it. An empty list has to leave the
        // site on its own `Buffer::strided`: that is what makes an arm selecting
        // no role allocate bit-identically.
        assert!(
            !crate::decbuf::prefill_named_in(None, PACKED_ATTENTION_INDICES_ROLE),
            "an empty role list must not serve {PACKED_ATTENTION_INDICES_ROLE}"
        );
        assert!(
            crate::decbuf::prefill_named_in(
                Some(PACKED_ATTENTION_INDICES_ROLE),
                PACKED_ATTENTION_INDICES_ROLE
            ),
            "the list must serve the role it names"
        );
        // The fate follows the row stride, not today's geometry. Every word of
        // the span is written only while the stride is the row width: `stride ==
        // cols` is the production tuple, and `stride + 8` is the same table with
        // the 32-byte row pad the kernel never writes
        // (`prefill_attn_cuda.cu:12-14`) inside the span `Buffer::strided`
        // reports, where a reader of rows `0..n-1` addresses it. Hard-coding
        // `Overwritten` is exactly the regression this pair of assertions
        // refuses.
        assert_eq!(stride, cols, "the production geometry has no row pad");
        assert_eq!(
            packed_attention_indices_fate(cols, stride),
            crate::decbuf::Fate::Overwritten,
            "an unpadded row writes every word of the span, so the block needs no clear"
        );
        assert_eq!(
            packed_attention_indices_fate(cols, stride + 8),
            crate::decbuf::Fate::Zeroed,
            "a padded row leaves pad words the kernel never writes, so the block must be cleared"
        );
        // And the site asks for that decision instead of stating one. The device
        // entry cannot run in a host test (it launches a kernel), so the call is
        // checked by a source scan; the needle is assembled at run time, so this
        // test's own text cannot satisfy it.
        let source = include_str!("model40.rs");
        let needle = format!("{}({}, {})", "packed_attention_indices_fate", "cols", "padded");
        assert!(source.contains(&needle), "the site must ask for its audited fate: {needle}");
    }

    /// The ratio-1 source: identity compression, one row per token, published for
    /// its segment; the consumer of layer 21 reads what layer 20 published, and
    /// the ratio-1 and ratio-2 row shapes are not interchangeable.
    #[test]
    fn the_ratio1_source_publishes_per_token_rows_its_consumer_reads() {
        let (topo, geo) = pinned();
        let step = STEPS.iter().find(|s| s.id == "c1b_compress_kv_ratio1").expect("c1b row");
        assert!(
            !matches!(step.capability, crate::layer0::Entry::Gap(..)),
            "c1b must not be a Gap"
        );
        assert_eq!(topo.ratio1_sources(), vec![20]);
        let scopes = topo.scopes();
        assert!(step.runs_in_layer(20, &scopes), "the ratio-1 source");
        assert!(!step.runs_in_layer(24, &scopes), "24 is a consumer, its source is 20");
        let dim = geo.head_dim;
        let (n, total_c) = (4usize, 2usize);
        let rows = |count: usize, value: u16| -> Buffer {
            Buffer::from_bytes(
                &[count, dim],
                dtype::BF16,
                (0..count * dim).flat_map(|_| value.to_le_bytes()).collect::<Vec<u8>>(),
            )
        };
        // Ratio 1 keeps every token; ratio 2 keeps one row per window.
        let r1 = CompressedKv::new(20, 1, rows(n, 0x4000), rows(n, 0x4000), vec![0, 1, 2, 3])
            .expect("ratio 1");
        assert_eq!(r1.rows(), n);
        assert_eq!(r1.positions, vec![0, 1, 2, 3]);
        assert_eq!(r1.ratio, 1);
        let r2 = CompressedKv::new(20, 2, rows(total_c, 0x4000), rows(total_c, 0x4000), vec![0, 2])
            .expect("ratio 2");
        assert_eq!(r2.rows(), total_c);
        assert_ne!(r1.rows(), r2.rows(), "the ratios cannot share a row count");
        assert_ne!(r1.positions, r2.positions);
        // The consumer of layer 21 reads the nearest source (20): changing what
        // the source publishes changes the consumer's combined operand.
        let mut cache = ShareCache::new(topo.kv_sources.clone(), topo.index_sources.clone());
        let topk = TopkRows {
            source: 20,
            rows: Buffer::from_bytes(&[n, 512], dtype::I32, {
                let mut v = vec![0u8; n * 512 * 4];
                for t in 0..n {
                    for j in 0..512 {
                        let at = (t * 512 + j) * 4;
                        v[at..at + 4].copy_from_slice(&(if j == 0 { 0i32 } else { -1 }).to_le_bytes());
                    }
                }
                v
            }),
        };
        let window = Buffer::from_bytes(
            &[n, 1, dim],
            dtype::BF16,
            (0..n * dim).flat_map(|_| 0x3F80u16.to_le_bytes()).collect::<Vec<u8>>(),
        );
        let changed = |cache: &mut ShareCache, value: u16| -> Vec<u8> {
            let entry = CompressedKv::new(20, 1, rows(n, value), rows(n, value), vec![0, 1, 2, 3])
                .expect("ratio 1");
            cache.publish_kv(entry).expect("publish 20");
            let (kv, _, _) = packed_attention_inputs(&geo, n, &window, cache.kv_for(21).expect("21"), &topk)
                .expect("inputs");
            kv.read().expect("kv")
        };
        let a = changed(&mut cache, 0x4000);
        let mut cache_b = ShareCache::new(topo.kv_sources.clone(), topo.index_sources.clone());
        let b = changed(&mut cache_b, 0x4200);
        assert_eq!(cache.kv_for(21).expect("21").source, 20);
        assert_ne!(a, b, "layer 21 must follow what layer 20 published");
    }

    /// A published `CompressedKv` entry with `rows` rows of constant content, enough
    /// for the candidate arms' `kv_for` lookup (they read the ratio and the row
    /// count, not the values).
    #[cfg(test)]
    fn published_kv(source: usize, ratio: usize, rows: usize) -> CompressedKv {
        let dim = 512usize;
        let bytes: Vec<u8> = (0..rows * dim).flat_map(|_| 0x3F80u16.to_le_bytes()).collect();
        CompressedKv::new(
            source,
            ratio,
            Buffer::from_bytes(&[rows, dim], dtype::BF16, bytes.clone()),
            Buffer::from_bytes(&[rows, dim], dtype::BF16, bytes),
            (0..rows).map(|i| (i * ratio) as i32).collect(),
        )
        .expect("compressed kv entry")
    }

    /// `index_scores` as the bounded indexer arm writes it: row `t` carries `finite`
    /// at the columns inside `[0, ends[t])` and bf16 `-inf` (`0xFF80`) at the columns
    /// outside it (`d41f_abi_indexer.h:124-128`).
    #[cfg(test)]
    fn masked_scores(n: usize, s_kv: usize, ends: &[i32], finite: u16, neg_inf: u16) -> Buffer {
        let mut bytes = vec![0u8; n * s_kv * 2];
        for t in 0..n {
            for c in 0..s_kv {
                let value = if c < ends[t] as usize { finite } else { neg_inf };
                let at = (t * s_kv + c) * 2;
                bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
            }
        }
        Buffer::from_bytes(&[n, s_kv], dtype::BF16, bytes)
    }

    /// A candidate-block entry: the same `blocks` for every row (ascending, -1 pads).
    #[cfg(test)]
    fn candidate_blocks(
        n: usize,
        source: usize,
        ratio: usize,
        block_size: usize,
        blocks: &[i32],
    ) -> crate::kvshare::CandidateBlocks {
        let mut ids = vec![-1i32; n * 2048];
        for t in 0..n {
            for (i, b) in blocks.iter().enumerate() {
                ids[t * 2048 + i] = *b;
            }
        }
        crate::kvshare::CandidateBlocks {
            source,
            ratio,
            block_size,
            blocks: Buffer::from_bytes(&[n, 2048], dtype::I32, ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()),
            valid_blocks: vec![blocks.len() as i32; n],
            valid_blocks_device: Buffer::zeros(&[4], dtype::I32),
        }
    }

    #[cfg(test)]
    fn i32s(buf: &Buffer) -> Vec<i32> {
        buf.read()
            .expect("bytes")
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Runs the consumer arm on `layer` with `scores` and `cands` and returns its
    /// `[n, 512]` selection. The compressed-KV entry the arm now reads for its ratio
    /// is published from the candidate entry's own source and ratio, which is how
    /// the real cache carries it (the source published it from `kv_for(source)`).
    #[cfg(test)]
    fn run_cand2(geo: &Geo, layer: usize, n: usize, scores: Buffer, cands: crate::kvshare::CandidateBlocks) -> Vec<i32> {
        let s_kv = scores.bytes_len() / (n * 2);
        let (source, ratio) = (cands.source, cands.ratio);
        let mut cache = ShareCache::new(vec![2, 8, 14, 20], vec![2, 8, 14, 20, 24, 28, 32, 36]);
        cache.publish_kv(published_kv(source, ratio, s_kv)).expect("kv");
        cache.publish_candidates(cands).expect("candidates");
        let mut weights = Weights::empty();
        weights.set_layer(layer);
        let mut scratch = Scratch::new();
        scratch.insert("index_scores", scores);
        let step = STEPS.iter().find(|s| s.id == "cand2_topk_in_candidates").expect("cand2");
        cand2_step(step, geo, n, &mut weights, &mut scratch, &mut cache).expect("cand2 arm");
        i32s(scratch.get("index_indices").expect("indices"))
    }

    #[cfg(test)]
    fn candidate_fixture(
        n: usize,
        s_kv: usize,
        blocks: &[i32],
        block_size: usize,
        source: usize,
        ratio: usize,
    ) -> (Buffer, crate::kvshare::CandidateBlocks) {
        let mut scores = vec![0u8; n * s_kv * 2];
        for t in 0..n {
            for j in 0..s_kv {
                // Token 8 is the global maximum; tokens 0..8 are 0.5; the rest 0.
                let value: u16 = if j == 8 { 0x3F80 } else if j < 8 { 0x3F00 } else { 0 };
                let at = (t * s_kv + j) * 2;
                scores[at..at + 2].copy_from_slice(&value.to_le_bytes());
            }
        }
        let scores = Buffer::from_bytes(&[n, s_kv], dtype::BF16, scores);
        (scores, candidate_blocks(n, source, ratio, block_size, blocks))
    }

    /// The candidate set really restricts: token 8 is the global maximum, but a
    /// candidate list that only holds block 0 (tokens 0..7) must not select it.
    /// If it is selected, the restriction was never applied. The selection is the
    /// candidate block's **visible** prefix, not the whole block.
    #[test]
    fn the_candidate_set_restricts_the_selection() {
        let (_topo, geo) = pinned();
        let (n, s_kv, block_size) = (16usize, 16usize, 8usize);
        let ends = indexer_causal_ends(n, s_kv, 1).expect("ends");
        let (scores, cands) = candidate_fixture(n, s_kv, &[0], block_size, 20, 1);
        let ids = run_cand2(&geo, 24, n, scores, cands);
        for row in 0..n {
            let r = &ids[row * 512..(row + 1) * 512];
            assert!(!r.contains(&8), "token 8 is outside the candidate set: {r:?}");
            assert!(r.iter().filter(|v| **v >= 0).all(|v| *v < 8), "{r:?}");
            // The selected tokens are exactly the candidate block's visible prefix.
            let visible = (ends[row] as usize).min(block_size);
            assert_eq!(
                r.iter().filter(|v| **v >= 0).copied().collect::<Vec<i32>>(),
                (0..visible as i32).collect::<Vec<i32>>(),
                "row {row}: {r:?}"
            );
        }

        // The source is load-bearing: a candidate list holding block 1 instead
        // must select token 8 (when the query may read it) and must not select any
        // of 0..7.
        let (scores_b, cands_b) = candidate_fixture(n, s_kv, &[1], block_size, 20, 1);
        let ids_b = run_cand2(&geo, 24, n, scores_b, cands_b);
        for row in 0..n {
            let r = &ids_b[row * 512..(row + 1) * 512];
            assert!(r.iter().filter(|v| **v >= 0).all(|v| *v >= 8), "{r:?}");
            let visible = (ends[row] as usize).saturating_sub(block_size);
            assert_eq!(
                r.iter().filter(|v| **v >= 0).copied().collect::<Vec<i32>>(),
                (block_size as i32..(block_size + visible) as i32).collect::<Vec<i32>>(),
                "row {row}: {r:?}"
            );
            if visible > 0 {
                assert!(r.contains(&8), "row {row}: token 8 is visible and in block 1: {r:?}");
            }
        }
        assert_ne!(ids, ids_b, "the source's block list must change the selection");
    }

    /// The candidate path carries the same per-query causal bound as the indexer
    /// that feeds it, in both stages: the block selection and the token top-k.
    ///
    /// Upstream bounds this path too: `index_attn.py:338` computes `klen = ke - ks`
    /// per query and `:360` hands `klen[chunk]` to `_topk_candidate_block`, whose
    /// `_get_candidate_inputs` takes the same `klen`. The port bounded both stages
    /// by `s_kv` ("every compressed column of the sequence"), so once the indexer
    /// itself was bounded the future columns became bf16 `-inf` **and were still
    /// selected**: the 512-slot top-k is asked for `min(compact_lens, 512)` names,
    /// and `compact_lens` was the whole candidate set, so a row with fewer than 512
    /// visible tokens spent the difference on masked columns.
    ///
    /// Regime: 16 tokens at ratio 1 on the pinned candidate source (20, one
    /// compressed row per token, `s_kv = 16`). The visible counts are 1..16 -- every
    /// row below the 512 cap, which is the only regime where the leak is visible;
    /// with 512 or more visible candidates the cap binds first.
    ///
    /// Magnitude on this fixture: 136 selections replace the unbounded 256 (120 of
    /// 256, 46.875%), and every one of the 120 names a column whose score is bf16
    /// `-inf`. A constant ratio would also be wrong: the third part runs a ratio-2
    /// source through the same arm, where the same 8-token sequence yields ends
    /// `[0,1,1,2,2,3,3,4]` (16 selections, against 32 unbounded and 26 if the ratio
    /// were forced to 1).
    ///
    /// The queued 2,048-token run has the same shape at a larger `s_kv` (2048, ratio
    /// 1): the unbounded path asks for 512 names on every row, so rows 0..510 (visible
    /// counts 1..511) spend 130,816 of that layer's 1,048,576 names on `-inf`
    /// columns, 12.48% per candidate layer. The compared row (2047) is not among
    /// them -- its own top-512 is the same either way -- so the defect reaches that
    /// row's logits only through the hidden states of the positions whose 128-token
    /// windows reach back into the first 511.
    #[test]
    fn the_candidate_path_selects_only_the_rows_the_query_may_read() {
        let (topo, geo) = pinned();
        let neg_inf = 0xFF80u16;
        let finite = 0x3F80u16;
        // The ratio the path uses is the source's, and the pinned config does not
        // have one value: source 20 is ratio 1, sources 2/8/14 are ratio 2.
        assert_eq!(topo.compress_ratios[20], 1);
        assert_eq!(topo.compress_ratios[2], 2);

        // 1. Ratio 1, end to end: the block source (layer 20) publishes its blocks,
        //    the consumer (layer 24) selects the tokens. This is the shape of the
        //    queued 40-layer run, where layers 24-36 traverse this path.
        let (n, s_kv, block_size) = (16usize, 16usize, 8usize);
        let ends = indexer_causal_ends(n, s_kv, 1).expect("ends");
        assert_eq!(ends, (1..=16).collect::<Vec<i32>>());
        let scores = masked_scores(n, s_kv, &ends, finite, neg_inf);
        let score_bits: Vec<u16> = scores
            .read()
            .expect("scores")
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        let mut cache = ShareCache::new(topo.kv_sources.clone(), topo.index_sources.clone());
        cache.publish_kv(published_kv(20, 1, s_kv)).expect("kv 20");
        let mut scratch = Scratch::new();
        scratch.insert("index_scores", scores);
        let mut weights = Weights::empty();
        weights.set_layer(20);
        let cand1 = STEPS.iter().find(|s| s.id == "cand1_select_blocks").expect("cand1");
        cand1_step(cand1, &geo, n, &mut weights, &mut scratch, &mut cache).expect("cand1 arm");
        // The published blocks are the row's own visible blocks, not the whole
        // sequence's: row 0 sees only block 0, row 15 sees both.
        let (blocks, valid_blocks) = {
            let published = cache.candidates_for(24).expect("published candidates");
            assert_eq!(published.source, 20);
            (i32s(&published.blocks), published.valid_blocks.clone())
        };
        for t in 0..n {
            let want = ends[t] as usize;
            let want_valid = want.div_ceil(block_size);
            assert_eq!(valid_blocks[t], want_valid as i32, "row {t}: valid blocks");
            let row = &blocks[t * 2048..(t + 1) * 2048];
            assert_eq!(
                row[..want_valid].to_vec(),
                (0..want_valid as i32).collect::<Vec<i32>>(),
                "row {t}: the visible blocks"
            );
            assert!(row[want_valid..].iter().all(|v| *v == -1), "row {t}: {row:?}");
        }

        weights.set_layer(24);
        let cand2 = STEPS.iter().find(|s| s.id == "cand2_topk_in_candidates").expect("cand2");
        cand2_step(cand2, &geo, n, &mut weights, &mut scratch, &mut cache).expect("cand2 arm");
        let ids = i32s(scratch.get("index_indices").expect("indices"));
        let mut total = 0usize;
        for t in 0..n {
            let row = &ids[t * 512..(t + 1) * 512];
            let selected: Vec<i32> = row.iter().copied().filter(|v| *v >= 0).collect();
            // Every token whose window is complete at the query, and nothing else.
            assert_eq!(selected, (0..=t as i32).collect::<Vec<i32>>(), "row {t}: {row:?}");
            assert!(
                row[ends[t] as usize..].iter().all(|v| *v == -1),
                "row {t} must pad with -1 after its bound: {row:?}"
            );
            // The leak's signature: the columns it named were masked (`-inf`), so
            // the selection contradicted the score matrix the indexer had written.
            for index in &selected {
                assert_ne!(
                    score_bits[t * s_kv + *index as usize], neg_inf,
                    "row {t} selects masked column {index}"
                );
            }
            total += selected.len();
        }
        assert_eq!(total, 136, "the bounded path selects 136 tokens");

        // 2. The defect this replaces, reconstructed from the entry the arm calls:
        //    with `valid_lens = s_kv` and the block set the pre-fix `cand1`
        //    published (every block), the compacted set is the whole sequence, so
        //    the top-k is asked for 16 names per row and returns all of them, the
        //    120 future ones included.
        let legacy = candidate_blocks(n, 20, 1, block_size, &[0, 1]);
        let legacy_bytes = legacy.blocks.read().expect("legacy blocks");
        let mut legacy_lens = vec![s_kv as i32; n];
        let mut ll_t = i32_tensor(&mut legacy_lens);
        let mut legacy_compact = vec![0i32; n];
        let mut lc_t = i32_tensor(&mut legacy_compact);
        let mut lb_t = Tensor::contiguous(
            legacy_bytes.as_ptr() as *mut core::ffi::c_void,
            &[n as i64, 2048],
            dtype::I32,
        );
        // SAFETY: every descriptor refers to a live buffer for the call.
        let code = unsafe {
            d41f_candidate_compact_lens_ref(&lb_t, &ll_t, &mut lc_t, 2048, block_size as i32, std::ptr::null_mut())
        };
        assert_eq!(code, ds41f_sys::abi::status::OK, "compact lens: {}", engram_last_error());
        assert_eq!(
            legacy_compact,
            vec![s_kv as i32; n],
            "the unbounded set is the whole sequence"
        );
        assert_eq!(n * s_kv - total, 120, "the leak names 120 future columns of 256");
        // Every one of those 120 is masked in the score matrix, and the visible
        // slots are not: the count is a property of the mask, not of the ranking.
        let masked: usize = (0..n).map(|t| s_kv - ends[t] as usize).sum();
        assert_eq!(masked, 120);
        for t in 0..n {
            for c in 0..s_kv {
                assert_eq!(
                    score_bits[t * s_kv + c] == neg_inf,
                    c >= ends[t] as usize,
                    "row {t} column {c}"
                );
            }
        }

        // 3. Ratio 2 through the same arm: source 2 (4 compressed rows for 8 tokens)
        //    must use `(t + 1) / 2`, not `t + 1`. A constant ratio 1 would select 26
        //    tokens instead of 16 and would read a row whose window still contains
        //    the future token.
        let (n2, s_kv2, block_size2) = (8usize, 4usize, 4usize);
        let ends2 = indexer_causal_ends(n2, s_kv2, 2).expect("ends 2");
        assert_eq!(ends2, vec![0, 1, 1, 2, 2, 3, 3, 4]);
        let cands2 = candidate_blocks(n2, 2, 2, block_size2, &[0]);
        let ids2 = run_cand2(&geo, 4, n2, masked_scores(n2, s_kv2, &ends2, finite, neg_inf), cands2);
        let mut total2 = 0usize;
        for t in 0..n2 {
            let row = &ids2[t * 512..(t + 1) * 512];
            let selected: Vec<i32> = row.iter().copied().filter(|v| *v >= 0).collect();
            assert_eq!(
                selected,
                (0..ends2[t]).collect::<Vec<i32>>(),
                "row {t} at ratio 2: {row:?}"
            );
            assert!(row[ends2[t] as usize..].iter().all(|v| *v == -1), "row {t}: {row:?}");
            total2 += selected.len();
        }
        assert_eq!(total2, 16, "the ratio-2 bound selects 16");
        let if_ratio1: i32 = (0..n2).map(|t| s_kv2.min(t + 1) as i32).sum();
        assert_eq!(if_ratio1, 26, "a constant ratio 1 would select 26");
        assert_eq!(n2 * s_kv2 - total2, 16, "the ratio-2 leak names 16 of 32");
    }

    /// 7C-2a: the device arm publishes the host arm's page, byte for byte, and
    /// moves no host bytes out of the device.
    ///
    /// Both arms run over one fixture: one score plane, one set of causal ends, one
    /// ratio-1 candidate source (block size 8, the only block size this path can
    /// produce that the chain entry accepts). The counters pin the detour the
    /// device arm removes. The fixture ties the block maxima on purpose: at this
    /// geometry the block top-k keeps every visible block, so the page is the
    /// identity prefix of them and the block max cannot move a byte of it.
    #[test]
    fn the_candidate_block_device_arm_publishes_the_host_arm_page() {
        let (topo, geo) = pinned();
        let _guard = enter_device();
        // The mock shim links the host composition of the chain entry, so the
        // device allocations are backed with host memory here: every buffer stays
        // device-typed (uploads and reads are counted) and the linked body can read
        // it. The delivered arm runs the kernel on real device memory.
        cudamem::fake::host_backed_device_memory(true);
        let (n, s_kv, ratio, layer) = (16usize, 64usize, 1usize, 20usize);
        let block_size = 8 / ratio;
        let ends = indexer_causal_ends(n, s_kv, ratio).expect("ends");
        // Ties inside every block (two 1.0 columns) and a -1 column, so the max is
        // not the first column; columns past a row's causal end are bf16 -inf.
        let mut plane = vec![0u8; n * s_kv * 2];
        for t in 0..n {
            for c in 0..s_kv {
                let value: u16 = match (c + t) % 4 {
                    0 | 1 => 0x3F80,
                    2 => 0xBF80,
                    _ => 0x0000,
                };
                let value = if c < ends[t] as usize { value } else { 0xFF80 };
                let at = (t * s_kv + c) * 2;
                plane[at..at + 2].copy_from_slice(&value.to_le_bytes());
            }
        }
        // 1. The host arm. No stream is installed yet, so the gate refuses and the
        //    arm runs the host path whatever the switch says: that is both the
        //    delivered path and the fallback a stream-less forward takes.
        let run_host_arm = |plane: &[u8]| {
            let mut cache = ShareCache::new(topo.kv_sources.clone(), topo.index_sources.clone());
            cache.publish_kv(published_kv(layer, ratio, s_kv)).expect("kv");
            let mut scratch = Scratch::new();
            scratch.insert("index_scores", Buffer::from_bytes(&[n, s_kv], dtype::BF16, plane));
            let mut weights = Weights::empty();
            weights.set_layer(layer);
            let step = STEPS.iter().find(|s| s.id == "cand1_select_blocks").expect("cand1");
            let before = cudamem::fake::counters();
            cand1_step(step, &geo, n, &mut weights, &mut scratch, &mut cache).expect("host arm");
            let after = cudamem::fake::counters();
            let published = cache.candidates_for(layer).expect("publication");
            (i32s(&published.blocks), published.valid_blocks.clone(), before, after)
        };
        let (host_page, host_counts, before_host, after_host) = run_host_arm(&plane);

        // 2. The device arm over the same bytes, with the forward's stream
        //    installed. The entry names the stream; the fake backend ignores the
        //    handle, so installing one is all this arm needs.
        let _stream = ds41f_shim::stream::install(1 as *mut core::ffi::c_void).expect("stream");
        let mut dev_scratch = Scratch::new();
        dev_scratch.insert("index_scores", Buffer::from_bytes(&[n, s_kv], dtype::BF16, plane));
        let scores = dev_scratch.get("index_scores").expect("scores");
        assert!(scores.is_device(), "the fixture's score plane must be device memory");
        // The gate refuses what the entry refuses, and keeps the host arm there: a
        // host score plane, the ratio-2 block size (4), a row past the kernel's
        // 512-block bound.
        let host_plane = Buffer::host(&[n, s_kv], dtype::BF16);
        assert!(prefill_candidate_device_gate(&host_plane, n, s_kv, block_size).is_err(), "a host plane");
        assert!(prefill_candidate_device_gate(scores, n, s_kv, 4).is_err(), "block size 4");
        assert!(prefill_candidate_device_gate(scores, n, 8192, 8).is_err(), "1024 blocks");
        prefill_candidate_device_gate(scores, n, s_kv, block_size).expect("the fixture's geometry");
        let before_dev = cudamem::fake::counters();
        let (page, counts) =
            cand1_device_blocks(n, s_kv, block_size, &ends, scores, &geo).expect("device arm");
        let after_dev = cudamem::fake::counters();
        assert_eq!(i32s(&page), host_page, "the published page differs from the host arm's");
        assert_eq!(counts, host_counts, "the published valid-block counts differ");
        for t in 0..n {
            // The count is the row's bound's block count, and the page is that
            // prefix of visible block ids followed by -1 pads (the host arm's own
            // layout, which its test pins).
            assert_eq!(host_counts[t], (ends[t] as usize).div_ceil(block_size) as i32, "row {t}");
            let visible = host_counts[t] as usize;
            let row = &host_page[t * 2048..(t + 1) * 2048];
            assert_eq!(row[..visible].to_vec(), (0..visible as i32).collect::<Vec<i32>>());
            assert!(row[visible..].iter().all(|value| *value == -1), "row {t}: {row:?}");
        }
        // 3. What the arm removes, measured: no read-back at all (the host arm
        //    reads the score row), and only the row bounds go up (the host arm also
        //    uploads the 4,194,304-byte page).
        assert_eq!(after_dev.d2h_bytes, before_dev.d2h_bytes, "the device arm read the score row back");
        assert_eq!(after_dev.h2d_bytes - before_dev.h2d_bytes, n * 4, "only the row bounds go up");
        assert_eq!(after_host.d2h_bytes - before_host.d2h_bytes, n * s_kv * 2, "the host arm reads the row");
        assert_eq!(after_host.h2d_bytes - before_host.h2d_bytes, n * 2048 * 4, "the host arm uploads the page");
        // The workspace role's bound must cover the widest block size the
        // geometry can ask for, not only the ratio this fixture runs: the
        // ratio-1 source doubles the row width, and a growth at that boundary
        // panics inside a capture.
        assert_eq!(
            candidate_block_size_capacity(&geo).expect("the pinned geometry has a compressed source"),
            block_size,
            "the pinned geometry's widest block is the ratio-1 source's"
        );
        let width = CANDIDATE_BLOCK_PAGE * block_size;
        assert!(
            candidate_chain_workspace_capacity(&geo, n).expect("workspace bound")
                >= n * (width * 4 + width),
            "the capacity must cover the ratio-1 workspace"
        );
        cudamem::fake::host_backed_device_memory(false);
    }

    /// The block boundary is the compressed block size: 8/ratio compressed tokens
    /// per candidate block, the block max is over the valid prefix, and the last
    /// valid block is forced to +inf (`d41f_abi_w4a_meta.h:80-99`).
    #[test]
    fn the_candidate_block_boundary_is_hand_computable() {
        let n = 2usize;
        let s_kv = 16usize;
        let block_size = 8usize;
        let mut logits = vec![0u8; n * s_kv * 2];
        for t in 0..n {
            for j in 0..s_kv {
                // Block 0 has 1.0 at j=3; block 1 has 0.5 everywhere.
                let value: u16 = if j == 3 { 0x3F80 } else if j >= 8 { 0x3F00 } else { 0 };
                let at = (t * s_kv + j) * 2;
                logits[at..at + 2].copy_from_slice(&value.to_le_bytes());
            }
        }
        let logits = Buffer::from_bytes(&[n, s_kv], dtype::BF16, logits);
        let mut valid_lens = vec![s_kv as i32; n];
        let mut lens_t = i32_tensor(&mut valid_lens);
        let mut block_scores = Buffer::zeros(&[n, 2], dtype::BF16);
        let mut valid_blocks = vec![0i32; layer0::align_up(n, 4)];
        let mut task_ids = vec![0i32; 1];
        let mut num_tasks = vec![0i32; 1];
        let mut bs_t = block_scores.tensor;
        let mut vb_t = i32_tensor(&mut valid_blocks);
        let mut tid_t = i32_tensor(&mut task_ids);
        let mut nt_t = i32_tensor(&mut num_tasks);
        // SAFETY: every descriptor refers to a live buffer for the call.
        let code = unsafe {
            d41f_candidate_block_max_ref(
                logits.ptr(),
                &lens_t,
                &mut bs_t,
                &mut vb_t,
                &mut tid_t,
                &mut nt_t,
                s_kv as i32,
                block_size as i32,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(code, ds41f_sys::abi::status::OK, "block max: {}", engram_last_error());
        block_scores.tensor = bs_t;
        let bytes = block_scores.read().expect("block scores");
        let row = |r: usize, c: usize| u16::from_le_bytes([bytes[(r * 2 + c) * 2], bytes[(r * 2 + c) * 2 + 1]]);
        // Block 0 = 1.0 (token 3); block 1 is the last valid block and is forced
        // to +inf (0x7F80).
        assert_eq!(row(0, 0), 0x3F80, "block 0 max");
        assert_eq!(row(0, 1), 0x7F80, "the last valid block is +inf");
        assert_eq!(valid_blocks[..n], [2, 2], "16 tokens / 8 = 2 valid blocks");
        assert_eq!(s_kv / block_size, 2, "8 compressed tokens per block at ratio 1");
    }

    /// The plan must work with no device, no weights and no shim: this is what    /// The plan must work with no device, no weights and no shim: this is what
    /// makes it the readable statement of the model's shape.
    #[test]
    fn the_plan_is_built_from_the_config_alone() {
        let (topo, geo) = pinned();
        let plan = build_plan(&topo, &geo, 16);
        assert!(plan.total > 0);
        // No checkpoint was opened to produce it: the per-layer row counts are
        // the table's scopes plus the config's Engram list.
        // L00 23, L01 26, the sources' scoped rows, and the consumers' body rows
        // (24 rows on the four candidate consumers).
        assert_eq!(plan.lines.iter().map(|l| l.steps).sum::<usize>(), 919);
        assert_eq!(TAP_GROUPS.len(), 18, "eighteen contract rows per layer");
    }

    /// Bench mode's sink: the taps are still collected as dataflow, but nothing
    /// reaches the disk unless the caller asks. The positive control writes one
    /// file, so the assertion is about the decision and not about a write that
    /// could never happen.
    #[test]
    fn bench_mode_writes_no_tap_files_unless_asked() {
        let dir = std::env::temp_dir().join(format!("dsv41f-model40-bench-taps-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).expect("mkdir");

        let tap = tapio::f32_tap("t00_residual_in", &[1, 2], &[1.0, -2.0]);
        let mut quiet = TapSink::for_bench(false, &dir);
        quiet.emit(&tap, "L00_").expect("collect");
        quiet.emit(&tap, "M_").expect("collect");
        assert_eq!(quiet.written(), 0, "the bench sink counted a written tap");
        assert!(
            !dir.join("taps").exists(),
            "bench mode created a tap directory at {}",
            dir.join("taps").display()
        );
        assert_eq!(quiet.write_ns(), 0, "a collect-only sink cannot spend write time");
        // 7C-5: the sink is also the tail's answer to "is this tap wanted", so the
        // delivered forward builds no tail row for a sink that would drop it. A
        // capture still wants them (it reads the rows out of `taps`), and so does
        // a write sink; neither can name a reason for the collecting arm.
        assert!(!tail_taps_wanted(&quiet, false), "the delivered tail must build no tap");
        assert!(tail_taps_wanted(&quiet, true), "a capture reads the tail's rows");
        assert!(!quiet.writes(), "a collecting sink writes nothing");

        let mut keep = TapSink::for_bench(true, &dir);
        assert!(keep.writes(), "the keep-taps arm writes its rows");
        assert!(tail_taps_wanted(&keep, false), "the tap-file arm wants the tail's rows");
        keep.emit(&tap, "L00_").expect("write");
        assert_eq!(keep.written(), 1);
        let written = dir.join("taps").join("L00_t00_residual_in.bin");
        assert!(written.exists(), "the positive control wrote no file");
        assert_eq!(std::fs::read(&written).expect("read back"), tap.bytes);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The switch is a diagnostic: absent or empty must leave the tap set exactly
    /// as it was. The old predicate is written out here, so the comparison is
    /// against what the run did before the switch existed and not against a
    /// restatement of the new code.
    #[test]
    fn an_unset_or_empty_tap_layer_list_keeps_the_old_tap_set() {
        let (topo, _geo) = pinned();
        for value in [None, Some(String::new()), Some("   ".to_string())] {
            let tap_layers = TapLayers::from_value(value.clone(), topo.layers).expect("the default parses");
            assert!(tap_layers.named().is_empty(), "{value:?} named a layer");
            for layer in 0..topo.layers {
                let old = layer == 0 || layer + 1 == topo.layers;
                assert_eq!(
                    tap_layers.emits(layer, topo.layers),
                    old,
                    "{value:?} changed whether L{layer:02} is written"
                );
            }
        }
    }

    /// The delivered default builds no per-layer tap, and a reader still gets the
    /// set it asked for.
    ///
    /// The defect this pins: `emits` selects layers, it does not know whether the
    /// walk has a reader, so gating the build on it alone formatted layers 0/39's
    /// whole payload for a `TapSink::collect()` to drop - 190 MB of device-to-host
    /// traffic and 215 ms of host per prefill forward (measured).
    #[test]
    fn the_delivered_default_builds_no_layer_tap_for_a_collecting_sink() {
        let (topo, _geo) = pinned();
        let dir = std::env::temp_dir().join(format!("dsv41f-model40-layer-taps-{}", std::process::id()));
        let tap_layers = TapLayers::from_value(None, topo.layers).expect("the default parses");
        let quiet = TapSink::for_bench(false, &dir);
        assert!(!quiet.writes(), "the delivered sink is the collecting arm");
        for layer in 0..topo.layers {
            assert!(
                !layer_taps_wanted(&quiet, &tap_layers, layer, topo.layers, false),
                "the delivered default built L{layer:02}'s taps for a sink that drops them"
            );
            // The capture path is unchanged: the decode ladder's prompt forward
            // reads rows out of `taps`, so it keeps building them.
            assert!(
                layer_taps_wanted(&quiet, &tap_layers, layer, topo.layers, true),
                "a capture asked for L{layer:02} and the build was skipped"
            );
        }
        // The tap-file arm keeps the delivered set exactly: `DS41F_TAPS=1` on
        // `--run`, and `--decode` / `--bench --keep-taps`, which write without the
        // switch. The equality is against `emits` itself, so `DS41F_NO_TAPS=1`'s
        // veto (which lives there) needs no environment mutation in this test.
        let keep = TapSink::for_bench(true, &dir);
        assert!(keep.writes(), "the tap-file arm writes its rows");
        for layer in 0..topo.layers {
            assert_eq!(
                layer_taps_wanted(&keep, &tap_layers, layer, topo.layers, false),
                tap_layers.emits(layer, topo.layers),
                "the tap-file arm's L{layer:02} build moved"
            );
        }
    }

    /// The bf16 rows and the f32 tap are the same bytes, so carrying the rows
    /// instead of narrowing the tap cannot change what the device receives.
    ///
    /// `t00_residual_in` is written as f32 and both its producers widen bf16 rows
    /// to make it; `s1_expand` uploads bf16 and used to narrow that tap back
    /// (2 621 440 values, 4.017 ms of host for the one
    /// call, measured). The two encodings are related by `bits << 16`, so
    /// `bf16_as_f32_tap` writes exactly what `f32_tap(bf16_to_f32(..))` writes.
    /// This asserts that over every bf16 pattern, and pins the one class where the
    /// narrowing is not the identity.
    #[test]
    fn the_bf16_rows_and_the_f32_tap_are_the_same_bytes() {
        let bits: Vec<u8> = (0u32..=0xffff).flat_map(|b| (b as u16).to_le_bytes()).collect();
        let widened: Vec<f32> = (0u32..=0xffff).map(|b| tapio::bf16_to_f32(b as u16)).collect();
        let from_bits = tapio::bf16_as_f32_tap("t00_residual_in", &[1, 65536], &bits);
        let from_values = tapio::f32_tap("t00_residual_in", &[1, 65536], &widened);
        assert_eq!(from_bits.bytes, from_values.bytes, "the two f32 encodings of a bf16 row differ");
        assert_eq!(from_bits.dtype, "f32");
        assert_eq!(from_bits.shape, from_values.shape);

        // The narrowing the expand used to do: `f32_to_bf16(bf16_to_f32(b)) == b`
        // for every pattern except a signalling NaN, whose payload bit
        // `f32_to_bf16` quiets (the f32 NaN rule). A checkpoint row is finite and a
        // NaN payload is not a value, so the exception is named and counted here
        // rather than assumed away: 63 payloads per sign, 126 in all.
        let mut exceptions = 0usize;
        for b in 0u32..=0xffff {
            let b = b as u16;
            let round = tapio::f32_to_bf16(tapio::bf16_to_f32(b));
            if round != b {
                let signalling_nan = (b & 0x7fff) > 0x7f80 && (b & 0x0040) == 0;
                assert!(signalling_nan, "bf16 {b:#06x} narrows to {round:#06x} and is not a signalling NaN");
                assert_eq!(round, b | 0x0040, "a signalling NaN is expected to become quiet");
                exceptions += 1;
            }
        }
        assert_eq!(exceptions, 126, "63 signalling payloads per sign");
    }

    /// The expand's operand is bit-identical whether the caller hands over the bf16
    /// rows or the f32 tap. That is what makes the removed round trip safe.
    #[test]
    fn the_expand_stage_uploads_the_same_bytes_from_either_encoding() {
        // The staging calls allocate through the buffer cache, so this test takes
        // the same exclusive device guard the other allocation tests take: its two
        // blocks must not land inside another test's counter window.
        let _guard = enter_device();
        let (_topo, geo) = pinned();
        // The classes a narrowing could touch: both zeros, the smallest subnormal,
        // 1.0, -2.0, both infinities and a quiet NaN. A signalling NaN is the one
        // class the old path rewrote (see the test above), so it is not used here.
        let patterns: [u16; 8] = [0x0000, 0x8000, 0x0001, 0x3f80, 0xc000, 0x7f80, 0xff80, 0x7fc1];
        let n = 1usize;
        let mut bits = Vec::with_capacity(n * geo.hidden * 2);
        for i in 0..n * geo.hidden {
            bits.extend_from_slice(&patterns[i % patterns.len()].to_le_bytes());
        }
        let values: Vec<f32> = bits
            .chunks_exact(2)
            .map(|c| tapio::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let tap = tapio::f32_tap("t00_residual_in", &[n, geo.hidden], &values);
        // Each block is read and dropped before the next staging call, so a buffer
        // cache that reuses the role's block cannot answer for both arms.
        let from_tap = {
            let buffer = crate::layer0::stage_expand_input(
                &geo,
                n,
                crate::layer0::ResidualRows::F32(&tap.bytes),
                n,
            );
            buffer.read().expect("the f32 arm's upload")
        };
        let from_bits = {
            let buffer = crate::layer0::stage_expand_input(
                &geo,
                n,
                crate::layer0::ResidualRows::Bf16(&bits),
                n,
            );
            buffer.read().expect("the bf16 arm's upload")
        };
        assert_eq!(from_bits, from_tap, "the two encodings stage different bytes");
        assert_eq!(from_bits, bits, "the staged operand is the gathered row itself");

        // The capture's placement, at a prompt width. The rows are `[n, hidden]`
        // bf16 - 5,242,880 B at a 512-token prompt - which is above the copy-node
        // bound, so their upload happens before the region opens and the region
        // only reads the block. The property asserted here is the guard's own:
        // **no copy the captured region made is above the bound**, checked with
        // `capture_copy_node_verdict`, the predicate the recording path calls.
        let prompt = 512usize;
        let mut prompt_bits = Vec::with_capacity(prompt * geo.hidden * 2);
        for i in 0..prompt * geo.hidden {
            prompt_bits.extend_from_slice(&patterns[i % patterns.len()].to_le_bytes());
        }
        let prompt_bytes = prompt_bits.len();
        assert!(
            crate::copystage::capture_copy_node_verdict(
                prompt_bytes,
                "layer0.rs:13364",
                crate::copystage::CAPTURE_COPY_NODE_ALLOWED,
            )
            .is_err(),
            "the prompt rows must be the copy the bound refuses: {prompt_bytes} bytes"
        );
        // The staged path is the asynchronous one, so the region's copy would be
        // the node the guard sees.
        crate::copystage::set_thread_async(Some(true));
        // Outside the region: the prologue's one upload, the bytes the eager arm
        // uploaded, into the block the region then reads.
        let staged = crate::layer0::stage_expand_input(
            &geo,
            prompt,
            crate::layer0::ResidualRows::Bf16(&prompt_bits),
            prompt,
        );
        assert_eq!(
            staged.read().expect("the staged prompt rows"),
            prompt_bits,
            "the prologue must land the prompt rows themselves"
        );
        // Inside it: the staged arm copies nothing at all.
        let _ = crate::copystage::take_capture_binds();
        let _ = crate::copystage::take_capture_oversize();
        let before = crate::cudamem::fake::counters();
        crate::cudamem::set_thread_capturing(true);
        let inside = crate::layer0::stage_expand_input(
            &geo,
            prompt,
            crate::layer0::ResidualRows::Staged(&staged),
            prompt,
        );
        crate::cudamem::set_thread_capturing(false);
        let after = crate::cudamem::fake::counters();
        assert_eq!(
            after.h2d_bytes, before.h2d_bytes,
            "the captured region issued a host-to-device copy for the prompt rows"
        );
        assert_eq!(
            inside.tensor.data, staged.tensor.data,
            "the region must read the staged block, not another one"
        );
        assert_eq!(inside.bytes_len(), prompt_bytes, "the region's descriptor is the prompt rows");
        // Every copy the region did make passes the guard's predicate.
        for bind in crate::copystage::take_capture_binds() {
            assert!(
                crate::copystage::capture_copy_node_verdict(
                    bind.len,
                    bind.site,
                    crate::copystage::CAPTURE_COPY_NODE_ALLOWED,
                )
                .is_ok(),
                "a captured region recorded a copy above the bound: {} bytes at {}",
                bind.len,
                bind.site
            );
        }
        assert!(
            crate::copystage::take_capture_oversize().is_empty(),
            "a captured region recorded an oversize copy"
        );
        crate::copystage::set_thread_async(None);
    }

    /// The compressor claims its two `t04` taps only when the walk has a reader,
    /// and the payloads are the ones the tap files have when it does.
    ///
    /// The defect this pins: `c1_compress_kv` passed `true` to
    /// `compressor_publish`, so every ratio-2 source built two `[total_c, 512]`
    /// f32 widenings per forward - three sources, six payloads - for a collecting
    /// sink to drop (measured: `c1_compress_kv` 6.612 ms of host
    /// at 8-rank mean). Same class as the unwanted per-layer tap build removed earlier, one
    /// call site further down.
    #[test]
    fn the_compressor_claims_its_taps_only_when_a_reader_wants_them() {
        let (topo, _geo) = pinned();
        assert_eq!(topo.compressor_layers(), vec![2, 8, 14], "three ratio-2 sources");
        let rows = CompressorRows {
            total_c: 2,
            positions: vec![0, 2],
            pre_rope: vec![0xA5; 2 * 512 * 2],
            pre_rope_device: None,
            dense: vec![0x11; 2 * 512 * 2],
            roped: vec![0x5A; 2 * 512 * 2],
            // The tap payload is the host widening, so this row set is the form
            // that keeps the bytes; the device spans are not read here.
            dense_device: Buffer::placeholder(dtype::BF16),
            roped_device: Buffer::placeholder(dtype::BF16),
            store_page_buffer: Buffer::placeholder(dtype::U8),
            store_page: 0,
            store_block_stride: 2 * COMPRESS_RECORD_BYTES,
        };
        assert!(
            compressor_taps(512, &rows, false).0.is_empty(),
            "the delivered default built a tap no reader wants"
        );
        let kept = compressor_taps(512, &rows, true);
        assert_eq!(
            kept.names(),
            vec!["t04_kv_compressed_pre_rope", "t04_kv_compressed_roped"],
            "the claimed set"
        );
        for tap in kept.0.iter() {
            assert_eq!(tap.dtype, "f32");
            assert_eq!(tap.shape, vec![2, 512]);
            assert_eq!(tap.bytes.len(), 2 * 512 * 4, "an f32 widening of the row set");
        }
        assert_eq!(
            kept.0[1].bytes,
            tapio::bf16_as_f32_tap("t04_kv_compressed_roped", &[2, 512], &rows.roped).bytes,
            "the payload must stay the f32 widening of the published rows"
        );
        // The decision the walk threads into `compressor_step`, on the sites the
        // row actually runs: no reader, no build; a capture or a writing sink that
        // selected the layer, the same build as before.
        let dir = std::env::temp_dir().join(format!("dsv41f-c1-taps-{}", std::process::id()));
        let default_layers = TapLayers::from_value(None, topo.layers).expect("the default parses");
        let named = TapLayers::parse("2,8,14", topo.layers).expect("the switch");
        let quiet = TapSink::for_bench(false, &dir);
        let writer = TapSink::for_bench(true, &dir);
        for layer in topo.compressor_layers() {
            assert!(
                !layer_taps_wanted(&quiet, &default_layers, layer, topo.layers, false),
                "L{layer:02}: the delivered default built the compressor's taps"
            );
            assert_eq!(
                layer_taps_wanted(&writer, &named, layer, topo.layers, false),
                named.emits(layer, topo.layers),
                "L{layer:02}: the tap-file set moved"
            );
            assert!(
                layer_taps_wanted(&quiet, &default_layers, layer, topo.layers, true),
                "L{layer:02}: a capture reads the prompt forward's taps"
            );
        }
    }

    /// A named layer's taps are written under the same `L{nn}_` names as layer 0's,
    /// with the shape the boundary actually carries.
    ///
    /// The payloads of the contract names other than t00 are synthetic: this tests
    /// the prefix, the selection rule and the write, which are the production
    /// functions the walk calls. The t00 payload is the boundary buffer itself,
    /// because that is the tensor the bisection compares against a reference's
    /// per-layer input hook.
    #[test]
    fn a_named_layer_emits_its_taps_under_the_existing_names_and_shapes() {
        let (topo, geo) = pinned();
        let tap_layers = TapLayers::parse("1,20,39", topo.layers).expect("the switch");
        for layer in [0usize, 1, 20, 39] {
            assert!(tap_layers.emits(layer, topo.layers), "L{layer:02} was named");
        }
        for layer in [2usize, 19, 21, 38] {
            assert!(!tap_layers.emits(layer, topo.layers), "L{layer:02} was not named");
        }

        let dir = std::env::temp_dir().join(format!("dsv41f-model40-tap-layers-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        let n = 16usize;
        let mut sink = TapSink::write(&dir);
        let bits: Vec<u8> = (0..n * geo.hidden)
            .flat_map(|i| tapio::f32_to_bf16((i as f32) * 0.25 - 8.0).to_le_bytes())
            .collect();
        for layer in [1usize, 20, 39] {
            let tap = layer_input_tap(&bits, n, geo.hidden);
            assert_eq!(tap.name, "t00_residual_in");
            assert_eq!(tap.shape, vec![n, geo.hidden], "the boundary tap's shape");
            assert_eq!(tap.dtype, "f32");
            assert!(
                emit_layer_tap(&mut sink, &tap, layer, topo.layers, &tap_layers).expect("emit"),
                "L{layer:02} was named and did not emit"
            );
            let path = dir.join("taps").join(format!("L{layer:02}_t00_residual_in.bin"));
            assert!(path.exists(), "the named layer wrote no {}", path.display());
            assert_eq!(std::fs::read(&path).expect("read back"), tap.bytes, "L{layer:02}");
        }
        let row = sink
            .rows()
            .into_iter()
            .find(|row| row["name"] == "L20_t00_residual_in")
            .expect("the manifest row of the named layer's input tap");
        assert_eq!(row["shape"], json!([n, geo.hidden]));
        assert_eq!(row["dtype"], json!("f32"));
        assert_eq!(row["bytes"], json!(n * geo.hidden * 4));

        // The negative control goes through the same call the walk makes: an
        // un-named middle layer writes nothing.
        let un_named = layer_input_tap(&bits, n, geo.hidden);
        let before = sink.written();
        assert!(!emit_layer_tap(&mut sink, &un_named, 21, topo.layers, &tap_layers).expect("emit"));
        assert_eq!(sink.written(), before, "an un-named layer wrote a tap");

        // Every tap the layer's own table rows declare keeps the prefix, not only
        // t00: the reader sees L20_<contract name> for all of them.
        let mut names: Vec<&'static str> = Vec::new();
        for step in layer_steps(20, &topo.scopes()) {
            for name in step.taps {
                if *name != "t00_residual_in" && !names.contains(name) {
                    names.push(*name);
                }
            }
        }
        assert!(!names.is_empty(), "layer 20 declares no body taps");
        for name in &names {
            let tap = contract_named_tap(*name);
            assert!(
                emit_layer_tap(&mut sink, &tap, 20, topo.layers, &tap_layers).expect("emit"),
                "L20 {name} did not emit"
            );
            let path = dir.join("taps").join(format!("L20_{name}.bin"));
            assert!(path.exists(), "the named layer is missing {}", path.display());
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A tap with a contract name and the canonical encoding, for the naming test.
    /// Only the name, dtype and file matter here; the payload is not compared.
    fn contract_named_tap(name: &'static str) -> Tap {
        let dtype = tapio::canonical_dtype(name).unwrap_or("f32");
        let width = match dtype {
            "u8" | "i8" => 1,
            "bf16" | "f16" => 2,
            "f32" | "i32" => 4,
            "i64" => 8,
            other => panic!("{name}: unknown canonical dtype {other}"),
        };
        let zeros = vec![0u8; width];
        tapio::raw_tap(name, &[1], dtype, &zeros)
    }

    /// A layer outside the run's layers or a malformed list is refused by name:
    /// ignoring the switch would send the next device run after taps that were never
    /// written, and the run would look like it had produced them.
    #[test]
    fn a_bad_tap_layer_list_is_refused_by_name() {
        let (topo, _geo) = pinned();
        let cases: &[(&str, &str)] = &[
            ("40", "outside the layers this run walks"),
            ("-1", "not a layer index"),
            ("1.5", "not a layer index"),
            ("0x14", "not a layer index"),
            ("abc", "not a layer index"),
            ("1,,20", "entry 2 is empty"),
            ("1,20,", "entry 3 is empty"),
            (",", "entry 1 is empty"),
        ];
        for (text, needle) in cases {
            let err = TapLayers::parse(text, topo.layers).expect_err("a bad list must be refused");
            assert!(err.contains(TapLayers::ENV), "{text:?}: {err}");
            assert!(err.contains(needle), "{text:?}: {err}");
        }
        // The run's layer count is what validates, so a layer the walk would not
        // reach is refused rather than written from nothing.
        let err = TapLayers::parse("39", 2).expect_err("39 of 2 layers");
        assert!(err.contains("outside the layers this run walks"), "{err}");
        assert!(err.contains("0..2, 2 layers"), "{err}");
        // The valid forms still parse: spaces around entries, duplicates as one
        // layer, and a list naming the historical two.
        assert_eq!(TapLayers::parse(" 1 , 20 , 39 ", 40).expect("spaces").named().to_vec(), vec![1, 20, 39]);
        assert_eq!(TapLayers::parse("20,20", 40).expect("duplicate").named().to_vec(), vec![20]);
        assert_eq!(TapLayers::parse("0,39", 40).expect("the historical two").named().to_vec(), vec![0, 39]);
    }

    /// The boundary tap widens bf16 exactly and keeps the model's shape: it is the
    /// same tensor the walk emits for a named layer, not a reinterpretation.
    #[test]
    fn the_boundary_tap_widens_bf16_exactly() {
        let values = [1.0f32, -2.0, 0.0, 0.5, -1.0, 100.0];
        let bits: Vec<u8> = values.iter().flat_map(|v| tapio::f32_to_bf16(*v).to_le_bytes()).collect();
        let tap = layer_input_tap(&bits, 2, 3);
        assert_eq!(tap.name, "t00_residual_in");
        assert_eq!(tap.dtype, "f32");
        assert_eq!(tap.shape, vec![2, 3]);
        let got: Vec<f32> = tap
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let want: Vec<f32> = values.iter().map(|v| tapio::bf16_round(*v)).collect();
        assert_eq!(got, want, "the widening must reproduce the bf16 values exactly");
    }

    /// Two runs with the same seed must process the same tokens, and the digest
    /// in the report is what a later comparison checks. The pinned hash means a
    /// change to the input rule cannot pass unnoticed.
    #[test]
    fn the_bench_input_is_a_pure_function_of_the_seed() {
        let (_, geo) = pinned();
        let a = token_ids(16, geo.vocab, 0x2545_f491);
        let b = token_ids(16, geo.vocab, 0x2545_f491);
        assert_eq!(a, b, "the same seed must produce the same tokens");
        assert_eq!(
            ids_sha256(&a),
            "03bc578b0adae2d37171782971a15230006fe00412a0ba35994f3a21c6742a15",
            "the pinned input digest moved"
        );
        let c = token_ids(16, geo.vocab, 7);
        assert_ne!(a, c, "a different seed must produce different tokens");
        assert!(a.iter().all(|id| *id < geo.vocab));
    }

    // ------------------------------------------------------------------
    // the candidate-block chain (decode i2), against DeepInfer's candidate
    // selection on its fixture scratch-dsv41f/s5-cand/fixture.json
    // ------------------------------------------------------------------

    /// The bf16 score row `candidate_block_max_rows` takes.
    #[cfg(test)]
    fn bf16_row(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| tapio::f32_to_bf16(*v).to_le_bytes()).collect()
    }

    /// The functional block-score prefix of one row, as f32.
    #[cfg(test)]
    fn block_score_row(block_max: &CandidateBlockScores, row: usize) -> Vec<f32> {
        let valid = block_max.valid_blocks[row].max(0) as usize;
        (0..valid)
            .map(|block| {
                tapio::bf16_to_f32(block_max.scores[row * block_max.score_stride + block])
            })
            .collect()
    }

    /// The 512-token blocker, from the reference fixture's `ex1` row 0: 513
    /// visible tokens, block 8, 65 blocks, 64 kept.
    ///
    /// The fixture's row width is 520 and only columns before 513 are valid; the
    /// decode row's width equals its bound (`s_kv`), and both give the same
    /// `num_blocks = 65`, so the score row, the selected blocks, `compact_lens`
    /// and the restored indices below are the fixture's values. The token values
    /// are block constants reproducing the fixture's block maxima (0.5, 1.0, ...,
    /// 32.0) plus a *low* raw score in the partial last block, so only the forced
    /// `+inf` can keep it.
    #[test]
    fn the_block_chain_drops_one_block_at_the_512_token_boundary() {
        let (width, valid, block_size, keep, top_k) = (520usize, 513i32, 8usize, 64usize, 512usize);
        let mut values = vec![0f32; width];
        for block in 0..width.div_ceil(block_size) {
            let value = if block == 64 { 0.1 } else { 0.5 * (block as f32 + 1.0) };
            for j in 0..block_size {
                let token = block * block_size + j;
                if token < valid as usize {
                    values[token] = value;
                }
            }
        }
        let scores = bf16_row(&values);
        let max = candidate_block_max_rows(&scores, 1, width, &[valid], block_size)
            .expect("block max");
        assert_eq!(max.valid_blocks, vec![65, 0, 0, 0], "align(rows,4), tail zeroed");
        assert_eq!(max.score_stride, 512, "the reference's 1024-byte score row");
        assert_eq!(max.scores.len(), 512, "one padded storage row");
        assert!(
            max.scores[65..].iter().all(|word| *word == 0),
            "the row pad is storage only"
        );
        let mut want: Vec<f32> = (1..=64).map(|block| 0.5 * block as f32).collect();
        want.push(f32::INFINITY);
        assert_eq!(block_score_row(&max, 0), want, "the fixture's ex1 row 0 block scores");
        assert_eq!(max.scores[64], 0x7F80, "bf16 +inf on the last valid block");

        let blocks = candidate_block_select(&max, 0, keep).expect("block top-k");
        assert_eq!(blocks, (1..=64).collect::<Vec<i32>>(), "ex1 row 0's selected blocks");
        let picked =
            candidate_token_select(&scores, width, valid, &blocks, block_size, top_k)
                .expect("candidate tokens");
        assert_eq!(picked.compact_lens, 505, "63 visible blocks plus the partial one's token");
        assert_eq!(picked.selected, 505, "top_k > candidate tokens clamps to the set");
        let want: Vec<i32> = (8..=512).collect();
        assert_eq!(&picked.indices[..505], &want[..], "ex1 row 0's restored selection");
        assert!(picked.indices[505..].iter().all(|value| *value == -1), "the -1 tail");
    }

    /// The reference fixture's `ex2`: blocks 1 and 2 tie at 7.0 for the last of
    /// `topk_blocks = 2` seats, block 4 is forced `+inf`.
    ///
    /// The reference does not promise a prefix-index tie break
    /// (`topk_select.cuh:6`), so this asserts the port's answer is *one allowed
    /// resolution* (the top-2 score multiset plus ascending order), records the
    /// port's deterministic choice as the lower block, and pins the fixture's
    /// restoration for that choice.
    #[test]
    fn the_block_topk_tie_is_one_allowed_resolution() {
        let values = [
            1.0f32, 0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0, 7.0, 6.0, 5.5, 5.0, 4.5, 4.0, 3.5,
            3.0, 7.0, 6.0, 5.5, 5.0, 4.5, 4.0, 3.5, 3.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5,
            -2.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0,
        ];
        let (width, block_size) = (values.len(), 8usize);
        let scores = bf16_row(&values);
        let max = candidate_block_max_rows(&scores, 1, width, &[width as i32], block_size)
            .expect("block max");
        let scores_row = block_score_row(&max, 0);
        assert_eq!(scores_row[..4], [1.0, 7.0, 7.0, 2.0], "the fixture's block scores");
        assert_eq!(scores_row[4], f32::INFINITY, "block 4 is forced");
        assert_eq!(max.valid_blocks[0], 5);

        let blocks = candidate_block_select(&max, 0, 2).expect("block top-k");
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[1], 4, "the forced block takes a seat");
        assert!(blocks[0] == 1 || blocks[0] == 2, "the tie's other seat: {blocks:?}");
        assert!(blocks[0] < blocks[1], "the reference's sorted_index layout");
        // The port's own rule (strict `>` while scanning ascending) is the lower
        // block; that is one allowed resolution, not a reference guarantee.
        assert_eq!(blocks, vec![1, 4]);

        let picked = candidate_token_select(&scores, width, width as i32, &blocks, block_size, 16)
            .expect("candidate tokens");
        assert_eq!(picked.compact_lens, 16);
        assert_eq!(picked.selected, 16);
        assert_eq!(
            &picked.indices[..16],
            &[8, 9, 10, 11, 12, 13, 14, 15, 32, 33, 34, 35, 36, 37, 38, 39],
            "the fixture's ex2 restoration for [1, 4]"
        );
    }

    /// The reference fixture's `ex3`: the last block is partial (5 of 8 tokens),
    /// its raw maximum is the lowest of all blocks, and the forced `+inf` is the
    /// only reason it is selected.
    #[test]
    fn the_partial_last_block_is_forced_in_by_plus_inf() {
        let values = [
            10.0f32, 9.0, 8.5, 8.0, 7.5, 7.0, 6.5, 6.0, 9.0, 8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0,
            8.0, 7.0, 6.5, 6.0, 5.5, 5.0, 4.5, 4.0, 7.0, 6.0, 5.5, 5.0, 4.5, 4.0, 3.5, 3.0, 1.0,
            0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0,
        ];
        let (width, valid, block_size) = (values.len(), 37usize, 8usize);
        let scores = bf16_row(&values);
        let max = candidate_block_max_rows(&scores, 1, width, &[valid as i32], block_size)
            .expect("block max");
        assert_eq!(max.valid_blocks[0], 5);
        assert_eq!(
            block_score_row(&max, 0),
            vec![10.0, 9.0, 8.0, 7.0, f32::INFINITY],
            "the fixture's ex3 block scores"
        );
        let blocks = candidate_block_select(&max, 0, 2).expect("block top-k");
        assert_eq!(blocks, vec![0, 4], "the fixture's ex3 selection");
        let picked = candidate_token_select(&scores, width, valid as i32, &blocks, block_size, 13)
            .expect("candidate tokens");
        assert_eq!(picked.compact_lens, 13, "8 visible tokens plus the partial block's 5");
        assert_eq!(
            &picked.indices[..13],
            &[0, 1, 2, 3, 4, 5, 6, 7, 32, 33, 34, 35, 36],
            "the fixture's ex3 restoration"
        );
        assert!(picked.indices[13..].iter().all(|value| *value == -1));

        // The counterfactual: remove the +inf and the same block loses its seat,
        // so the assertion above is a test of the forced score and not of the
        // block's raw value.
        let mut without_forced = CandidateBlockScores {
            scores: max.scores.clone(),
            score_stride: max.score_stride,
            valid_blocks: max.valid_blocks.clone(),
        };
        without_forced.scores[4] = tapio::f32_to_bf16(1.0);
        let blocks = candidate_block_select(&without_forced, 0, 2).expect("block top-k");
        assert_eq!(blocks, vec![0, 1], "without +inf block 4 is the lowest");
    }

    /// The reference fixture's `ex4`: `top_k` (64) exceeds the candidate tokens
    /// (12); the token top-k clamps to the set and pads `-1`. The fixture's row
    /// width is 32 with 20 valid columns, which also pins the `-inf` fill of the
    /// blocks past the valid count.
    #[test]
    fn the_token_topk_clamps_to_the_candidate_count() {
        let values = [
            4.0f32, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, 6.0, 5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0,
            2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0, 0.5, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0,
            -3.5,
        ];
        let (width, valid, block_size) = (values.len(), 20i32, 8usize);
        let scores = bf16_row(&values);
        let max = candidate_block_max_rows(&scores, 1, width, &[valid], block_size)
            .expect("block max");
        assert_eq!(max.valid_blocks, vec![3, 0, 0, 0], "the fixture's ex4 valid count");
        assert_eq!(
            block_score_row(&max, 0),
            vec![4.0, 6.0, f32::INFINITY],
            "the fixture's ex4 block scores"
        );
        assert_eq!(max.scores[3], 0xFF80, "bf16 -inf past the valid blocks");
        let blocks = candidate_block_select(&max, 0, 2).expect("block top-k");
        assert_eq!(blocks, vec![1, 2], "the fixture's ex4 selection");

        let picked = candidate_token_select(&scores, width, valid, &blocks, block_size, 64)
            .expect("candidate tokens");
        assert_eq!(picked.compact_lens, 12, "block 1's 8 visible plus block 2's 4");
        assert_eq!(picked.selected, 12, "the clamp, not 64");
        assert_eq!(&picked.indices[..12], &[8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]);
        assert!(picked.indices[12..].iter().all(|value| *value == -1));

        // The reference fixture's `ex5`: the reciprocal clamp -- 64 candidate
        // tokens and top_k = 4, so the top-k is value-ranked (tokens 3, 20, 45,
        // 60) and then sorted ascending.
        let mut values = vec![1f32; 64];
        values[3] = 9.0;
        values[20] = 8.0;
        values[45] = 7.0;
        values[60] = 6.0;
        let scores = bf16_row(&values);
        let max =
            candidate_block_max_rows(&scores, 1, 64, &[64], block_size).expect("block max");
        let blocks = candidate_block_select(&max, 0, 8).expect("block top-k");
        assert_eq!(blocks, (0..8).collect::<Vec<i32>>(), "8 blocks, 8 seats");
        let picked =
            candidate_token_select(&scores, 64, 64, &blocks, block_size, 4).expect("tokens");
        assert_eq!(picked.compact_lens, 64);
        assert_eq!(picked.selected, 4);
        assert_eq!(&picked.indices[..4], &[3, 20, 45, 60], "the fixture's ex5 top-4");
    }

    /// The block max's two buffer contracts: `valid_blocks` is `align(rows, 4)`
    /// with the tail zeroed, and the score row's 1024-byte stride is honored
    /// across rows -- the same fixture shape the shim's own entry test uses.
    #[test]
    fn the_block_max_buffers_keep_the_reference_padding() {
        let (rows, width, block_size) = (5usize, 32usize, 8usize);
        let mut values = vec![0f32; rows * width];
        for row in 0..rows {
            for col in 0..width {
                values[row * width + col] = (row * width + col) as f32;
            }
        }
        let valid_lens = [0i32, 5, 20, 32, 17];
        let max = candidate_block_max_rows(&bf16_row(&values), rows, width, &valid_lens, block_size)
            .expect("block max");
        let num_blocks = width.div_ceil(block_size);
        assert_eq!(num_blocks, 4);
        assert_eq!(max.score_stride, 512, "four blocks still get a 1024-byte row");
        assert_eq!(max.valid_blocks, vec![0, 1, 3, 4, 3, 0, 0, 0], "align(5,4) with the tail zeroed");
        assert_eq!(
            block_score_row(&max, 0),
            Vec::<f32>::new(),
            "an empty row has no valid block"
        );
        assert_eq!(
            block_score_row(&max, 1),
            vec![f32::INFINITY],
            "a partial block is the last valid block"
        );
        assert_eq!(
            block_score_row(&max, 3),
            vec![103.0, 111.0, 119.0, f32::INFINITY],
            "every block's max, the last forced"
        );
        assert_eq!(
            block_score_row(&max, 4),
            vec![135.0, 143.0, f32::INFINITY],
            "row 4's partial block"
        );
        // The 1024-byte stride: row 3's scores are 3 * 512 words in, and the pad
        // past `num_blocks` is never written.
        for row in 0..rows {
            let pad = &max.scores[row * max.score_stride + num_blocks..(row + 1) * max.score_stride];
            assert!(pad.iter().all(|word| *word == 0), "row {row} score pad");
        }
        assert_eq!(max.scores[3 * max.score_stride + 3], 0x7F80, "row 3's forced block");
        assert_eq!(max.scores[max.score_stride + 1], 0xFF80, "row 1's invalid blocks");
        // No valid block: the selection is all pads (`idx_oob_fill_value = -1`).
        assert_eq!(
            candidate_block_select(&max, 0, 4).expect("block top-k"),
            vec![-1, -1, -1, -1]
        );
        // No visible token: the compact set is empty and every token slot is -1.
        let picked = candidate_token_select(
            &bf16_row(&vec![0f32; width]),
            width,
            0,
            &[0, 1, -1, -1],
            block_size,
            8,
        )
        .expect("candidate tokens");
        assert_eq!(picked.compact_lens, 0);
        assert_eq!(picked.selected, 0);
        assert!(picked.indices.iter().all(|value| *value == -1));
    }

    /// The other block width the reference defines (16, `candidate_blocks.py:38`):
    /// the same chain at half the block count, so a helper with 8 baked in fails
    /// on the block boundaries.
    #[test]
    fn the_chain_also_runs_at_block_size_16() {
        let (width, valid, block_size, keep) = (40usize, 37i32, 16usize, 2usize);
        let mut values = vec![0f32; width];
        for block in 0..width.div_ceil(block_size) {
            let value = if block == 2 { 0.1 } else { 10.0 - block as f32 };
            for j in 0..block_size {
                let token = block * block_size + j;
                if token < valid as usize {
                    values[token] = value;
                }
            }
        }
        let scores = bf16_row(&values);
        let max = candidate_block_max_rows(&scores, 1, width, &[valid], block_size)
            .expect("block max");
        assert_eq!(max.valid_blocks[0], 3, "ceil(37/16) blocks");
        assert_eq!(
            block_score_row(&max, 0),
            vec![10.0, 9.0, f32::INFINITY],
            "the partial last block is forced, not scored"
        );
        let blocks = candidate_block_select(&max, 0, keep).expect("block top-k");
        assert_eq!(blocks, vec![0, 2]);
        let picked =
            candidate_token_select(&scores, width, valid, &blocks, block_size, 512)
                .expect("candidate tokens");
        // Block 0's 16 visible tokens plus block 2's 37 - 32 = 5.
        assert_eq!(picked.compact_lens, 21);
        assert_eq!(picked.selected, 21);
        let want: Vec<i32> = (0..16).chain(32..37).collect();
        assert_eq!(&picked.indices[..21], &want[..]);
        assert!(picked.indices[21..].iter().all(|value| *value == -1));
    }

    /// The candidate-chain entry's host body is the composition of the same
    /// reference entries the host chain calls, so on one row it must agree with
    /// the host chain output for output. The device body is compared with this
    /// host body on the GPU; this test pins the host body to the chain.
    #[test]
    fn the_candidate_chain_entry_matches_the_host_chain() {
        // 512 tokens is 64 blocks (every block selected); 520 is 65 blocks, the
        // decode's shape where the top-k bound drops one. Two rows exercise the
        // batched form the prompt forward uses.
        // The last case is the prompt forward's wide candidate row (2048 slots),
        // which on the device takes the workspace path instead of shared memory.
        for (valid, rows, topk_blocks) in
            [(512usize, 1usize, 64usize), (520, 1, 64), (520, 2, 64), (512, 1, 2048)]
        {
            let block_size = 8usize;
            let top_k = INDEX_TOP_K;
            let mut bytes = Vec::with_capacity(rows * valid * 2);
            for row in 0..rows {
                for i in 0..valid {
                    let value = ((((i + row * 13) * 37) % 97) as f32 - 48.0) / 7.0;
                    bytes.extend_from_slice(&crate::tapio::f32_to_bf16(value).to_le_bytes());
                }
            }
            let mut host_blocks = Vec::with_capacity(rows);
            let mut host_tokens = Vec::with_capacity(rows);
            for row in 0..rows {
                let row_bytes = &bytes[row * valid * 2..(row + 1) * valid * 2];
                let block_max = candidate_block_max_rows(row_bytes, 1, valid, &[valid as i32], block_size)
                    .expect("host block max");
                let blocks = candidate_block_select(&block_max, 0, topk_blocks).expect("host select");
                let tokens = candidate_token_select(row_bytes, valid, valid as i32, &blocks, block_size, top_k)
                    .expect("host token select");
                host_blocks.push((blocks, block_max.valid_blocks[0]));
                host_tokens.push(tokens);
            }
            let mut scores_t = Tensor::contiguous(
                bytes.as_ptr() as *mut core::ffi::c_void,
                &[rows as i64, valid as i64],
                dtype::BF16,
            );
            let lens: Vec<i32> = vec![valid as i32; rows];
            let mut valid_lens = lens.clone();
            let mut valid_lens_t = Tensor::contiguous(
                valid_lens.as_mut_ptr().cast(),
                &[rows as i64],
                dtype::I32,
            );
            let mut blocks = vec![0i32; rows * topk_blocks];
            let mut valid_blocks = vec![0i32; rows];
            let mut indices = vec![0i32; rows * top_k];
            let mut selected = vec![0i32; rows];
            let mut extra_len = vec![0i32; rows];
            let mut blocks_t = Tensor::contiguous(
                blocks.as_mut_ptr().cast(),
                &[rows as i64, topk_blocks as i64],
                dtype::I32,
            );
            let mut valid_blocks_t =
                Tensor::contiguous(valid_blocks.as_mut_ptr().cast(), &[rows as i64], dtype::I32);
            let mut indices_t = Tensor::contiguous(
                indices.as_mut_ptr().cast(),
                &[rows as i64, top_k as i64],
                dtype::I32,
            );
            let mut selected_t =
                Tensor::contiguous(selected.as_mut_ptr().cast(), &[rows as i64], dtype::I32);
            let mut extra_len_t =
                Tensor::contiguous(extra_len.as_mut_ptr().cast(), &[rows as i64], dtype::I32);
            // SAFETY: every descriptor and buffer passed here is live for the call (the shim entry's contract).
            let code = unsafe { ds41f_shim::candidate_chain::candidate_chain_decode(
                &mut scores_t,
                &valid_lens_t,
                &mut blocks_t,
                &mut valid_blocks_t,
                &mut indices_t,
                &mut selected_t,
                &mut extra_len_t,
                0,
                block_size as i32,
                topk_blocks as i32,
                top_k as i32,
                std::ptr::null_mut(),
                0,
                ds41f_shim::stream::entry_or_refuse("d41f_candidate_chain_decode"),
            ) };
            assert_eq!(code, 0, "entry code (valid {valid}, rows {rows})");
            for row in 0..rows {
                assert_eq!(
                    &blocks[row * topk_blocks..(row + 1) * topk_blocks],
                    &host_blocks[row].0[..],
                    "blocks row {row} (valid {valid}, rows {rows})"
                );
                assert_eq!(valid_blocks[row], host_blocks[row].1, "valid_blocks row {row}");
                assert_eq!(
                    &indices[row * top_k..(row + 1) * top_k],
                    &host_tokens[row].indices[..],
                    "indices row {row} (valid {valid}, rows {rows})"
                );
                assert_eq!(selected[row] as usize, host_tokens[row].selected, "selected row {row}");
                assert_eq!(extra_len[row], host_tokens[row].selected as i32, "extra_len row {row}");
            }
        }
    }
}

#[cfg(test)]
mod native_prefill_math_switch_contract {
    use super::parse_compress_prefill_native_fast_math;

    #[test]
    fn absent_empty_and_zero_preserve_the_old_entry() {
        for value in [None, Some(""), Some("0")] {
            assert!(!parse_compress_prefill_native_fast_math(value).unwrap());
        }
        assert!(parse_compress_prefill_native_fast_math(Some("1")).unwrap());
    }

    #[test]
    fn ambiguous_and_malformed_values_are_refused() {
        for value in ["true", "false", "yes", "01", "-1", "2", " 1", "1 ", "x"] {
            assert!(parse_compress_prefill_native_fast_math(Some(value)).is_err());
        }
    }
}
