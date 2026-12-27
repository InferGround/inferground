//! Hy4f (`hy_v4`, Tencent Hy4f's text model) forward engine over the `hy4f-kernels` primitives,
//! derived from another line's engine (a renamed copy, then adapted to Hy4f).
//!
//! # Scope of this skeleton
//!
//! A shell: the crate boundary, the model identity pinned by Phase 0, and an
//! explicit "not implemented" load path. The forward graph, the weight loader and
//! the kernel waves are Phase 3 deliverables, so [`Model::try_load`]
//! fails loudly instead of pretending to load a model.
//!
//! # Why this crate does not implement the host `NextLogits` trait
//!
//! The concept of "produce logits for the next token" is owned by the host
//! workspace (`crates/inferground-engine`), which also holds the `NextLogits`
//! *adapter* for each model. Two rules keep this crate out of that:
//!
//! * the host workspace takes an **optional path dependency on this crate** (the
//!   `model-hy4f` arm of the model-selection axis), so a dependency in the other
//!   direction would be a package cycle;
//! * a trait implementation for a foreign type is barred by the orphan rule
//!   anyway.
//!
//! So the split is: this crate owns the engine and its state; the host workspace
//! owns the adapter that turns it into `NextLogits`.

// clippy 1.98 added `chunks_exact_to_as_chunks`; the existing byte readers use
// `chunks_exact(N)` and mechanically switching them to `as_chunks::<N>()` changes
// the slice types at several call sites. E5 touched none of them, so the lint is
// allowed crate-wide here to keep the `-D warnings` gate meaningful for new code.
// `unknown_lints` lets an older clippy (which does not know the name) still pass.
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

use std::path::{Path, PathBuf};

use crate::config::Hy4fConfig;
use crate::forward::DecodeState;
use crate::lifecycle::Lifecycle;
use crate::weights::{LoadPlan, PlanEntry, PlanOptions, SafetensorsIndex};

/// The `model_type` / architecture name of the checkpoint this engine targets.
/// Acts as the load-time and reporting identity; it is also what the Phase 0
/// profile, the operator contract table and the Oracle all cite.
pub const MODEL_ID: &str = "hy_v4_flash";

/// The official `config.json` contract (rope/indexer parameters, full layers).
/// The CUDA architectures the kernels of this build target (`hy4f_kernels::CUDA_ARCHS`).
pub const KERNEL_CUDA_ARCHS: &str = hy4f_kernels::CUDA_ARCHS;

pub mod config;
/// The Hy4f model contract: the checkpoint's numbers, checked at start.
pub mod hy4f_contract;
/// Hy4f's attention sinks: read from the checkpoint as the competitor reads them, passed to the
/// sparse MLA kernel by the packed decoder (P3 S1).
pub mod attention_sinks;
/// Hy4f Host-Pinned Engram residency (118 GiB shared mmap + THP + 4-layer relay prefetch).
pub mod engram_resident;
/// Hy4f Compressed Indexer (IndexPool) 4x dense paged group cache + 16-slot circular tail ring.
pub mod indexpool;
/// Hy4f Sliding-Window Attention 576-slot circular ring buffer allocator (30 SWA layers).
pub mod swa_ring;
/// Hy4f's iHC weights (the pre sets of every layer and the head set): read from the checkpoint's
/// shards, validated and held on the host (iHC stage A); not wired into the forward yet.
pub mod ihc_weights;

/// Weight loading: safetensors parsing, the key registry and the load plan.
/// Pure host -- a plan over the full checkpoint reads headers only.
pub mod weights;

/// The device weight-residency plan derived from [`weights::LoadPlan`] --
/// which tensors stay resident, which experts stream layer by layer, the arena
/// slot layout and the byte ledger. Pure host arithmetic plus a thin arena over
/// [`hy4f_kernels::DeviceBuf`].
pub mod resident;

/// KV layout, capacity, paging and the host twin of the cache (compressed MLA
/// latents plus the 21 per-full-layer indexer K buffers).
pub mod kv;

/// The layered KV host tier -- the host slot table, LFRU eviction, the
/// capture-window and step-window mover guards and the queue-integrity self-check.
/// Management bits only: block ids, mappings and offsets still come from `KvTables`.
pub mod kv_tier;

/// The 1M single-sequence capacity plus tiering exercise. Owns the
/// exact 1M capacity arithmetic, the `hy4f-kv-tier` named line
/// and the driver that materialises, spills, fills and byte-checks the overflow.
pub mod kv_tier_1m;

/// The per-rank KV / indexer-K byte ledger and the per-rank tier budget.
/// One row per rank of the same `RankPlan` B6 judges, recomputed from the KV row
/// geometry (656 B MLA rows, 132 B indexer-K rows, 21 full layers) and refused by
/// name -- device, host or total tier -- when a rank would over-subscribe it.
pub mod kv_ledger;

/// The tiered-KV ladder: the 128K -> 256K interim for the real 1M tiered-KV forward. Each
/// rung runs the eager KV append loop with `KvTier` wired in -- device rows first, the
/// overflow spilled into the host tier -- and the split is decided by B7's
/// `RankTierBudget::place`, never by a local rule. A rung above 256K is refused by name
/// until an approved long lease admits the deferred 256K -> 1M segment.
pub mod p5d2_ladder;

/// Per-request block ownership -- the reference-counted physical block
/// pool, the request -> block-set map and the generation-handle check. The ownership
/// source of truth is `owned[slot].blocks`; `ref_cnt` is a block counter only
/// (allocation precondition plus write protection).
pub mod ownership;

/// The EP8 plan layer -- the per-`(layer, expert)` owner table, the per-card
/// residency ledger and the all-to-all wire plan. Pure host arithmetic; the owner
/// table is derived from the residency plan's expert geometry, never retyped.
pub mod ep8;

/// Request -> rank ownership for data-parallel attention -- the single
/// source of the mapping, the cross-rank KV read gate and the shared-layer top-k
/// provenance stamp. Pure host logic over a small device-read trait.
pub mod dp_attn;

/// Per-rank KV arena placement -- the `BlockPool` <-> device row
/// bridge (`RankArena::attach/alloc`). The bridge is the only translator between
/// the pool's local block ids and the global request-row/block id space; the
/// placement gate is the frozen `ReqOwnership::gate_read` and runs first.
pub mod rank_arena;

/// Packed DP8 request rows over retained rank-local ownership.
pub mod serving_batch;
/// mRoPE positions of requests with images (host only).
pub mod mrope;

/// Actor-local bridge to the qualified packed MLA KV writer.
pub mod serving_kv;
pub mod serving_rope;
pub mod serving_dsa;
pub mod serving_mla;
/// Wire format of the Rust capacity service (byte-identical to the Python service).
pub mod serve_wire;
/// Per-rank scheduler of the Rust capacity service (compatible policy).
pub mod serve_scheduler;
/// Pooled prompt planning across ranks (context-parallel prefill; off by default).
pub mod cp_exchange;
pub mod cp_plan;
pub mod cp_runtime;
/// The service side of a pooled step: descriptors, the shared decision, and a rank's part.
pub mod cp_step;
/// The pooled plan's shared-memory descriptors and prompt store.
pub mod cp_sync;
pub mod dsa_groups;
/// Cross-rank step synchronization over shared memory.
pub mod serve_sync;
/// OSS M-HY4F: the eight service workers from compiled-in defaults.
pub mod serve_launch;
/// HTTP/SSE front end that launches the service-mode rank workers.
pub mod serve_front;
/// P6 image requests: the front-to-worker image contract, the per-rank encode step and cache,
/// and the embedding rows copied from it.
pub mod serve_vision;

/// Fixed-owner attention DP8 with one shared EP8 group.
pub mod dp8_moe;

/// The rank binding, the per-rank execution body (attention +
/// top-k over that body's own arena) and the one-card-one-process launcher that
/// starts one OS process per bound rank and collects the per-rank evidence lines
/// into the lane log. The per-rank KV byte ledger is B7's subject and is a named
/// refusal here.
pub mod dp_launcher;

/// The eight-card lease producer -- the symmetric dispatch/combine data
/// plane compared byte for byte against the per-segment fallback, the wire
/// communication observation and the device-memory closing ledger. The
/// equivalence legs refuse by name because the eight-card eager forward is not
/// wired in this tree.
pub mod p5b_device;

/// The eight-card **sharded routed-expert step** -- the one-layer partition
/// of the global router selection by the owner table, the owned-only per-card
/// expert compute over the landed grouped GEMM / SwiGLU kernels, and the combine
/// walk back into the home card's accumulator in router slot order. The attention
/// half and the shared expert stay replicated (DP-attention's device half is
/// G-P5B-15).
pub mod ep8_moe;

/// The layer table, the same-forward top-k chain and the `T` bucket arithmetic the
/// captured decode step is parameterised by.
pub mod graph;

/// The MTP head (layer 78) -- tensor contract, the `index_share` state machine and the
/// greedy-equivalence harness.
pub mod mtp;

/// The device MTP draft step -- draft slots from the target request's
/// block table, the resident-slot weight source and the write-path entry that refuses a
/// rejected token's padding slot by name.
pub mod mtp_device;

/// The layer-78 MTP host twin (the oracle) -- the eight-operator draft chain with
/// the explicit `ConcatOrder`, the `Enorm` position-0 mask, the residual fused into
/// `shared_head.norm`, the post-norm recycle and the `MtpHead` / `trunk_hidden` /
/// device-hidden seam the frozen `DraftSource` could not carry.
pub mod mtp_head;

/// The layer-78 MTP device execution step -- the eight-op device step plan over the
/// existing entries, the forced-`Publish` indexer pin, the two legs' digests and the
/// `hy4f-p5a2-mtp78` evidence contract the `e5` lease judge consumes.
pub mod mtp78_device;

/// The host decode step -- one token through the 78 trunk layers to f32 logits.
pub mod forward;

/// E4: the device decode step -- one captured graph for the KV/indexer core, replayed
/// with `valid_len` (and the request/position) travelling in the device parameter slot.
pub mod device_step;

/// The eager full device forward -- the cold-start resident upload,
/// the per-layer `upload -> compute -> release` loop over the streamed arena, the
/// pinned staging ring on a dedicated copy stream, the residency ledger and the
/// device-side block mover. Reuses the existing device entries verbatim.
pub mod forward_device;
pub mod expert_cache;

/// "Lane slimming": the **host** decode path's cross-step weight residency -- a
/// bounded byte cache of each layer's non-expert tensors and the routed experts the router
/// selected, so a second decode reads neither again. The device twin is [`expert_cache`];
/// the host path had no arena to hook that one into.
pub mod host_residency;

/// The two opt-in w8a8 switches (`HY4F_W8A8`, `HY4F_W8A8_GEMM`), their decision
/// table, and the quantise -> dequantise bridge in front of the **unchanged** grouped GEMM.
/// Both switches default to off (HD2: w8a8 is always opt-in), and the switch-off path is the
/// pre-w8a8 path bit for bit.
pub mod w8a8;

/// G-P5A1-9: the in-process device-memory reconciliation. Pure arithmetic over the
/// `cudaMemGetInfo` readings and the named device allocations, plus the
/// `hy4f-device-mem` / `hy4f-device-mem-capacity` named lines. No CUDA here, so
/// the identity gate is sandbox-judgeable.
pub mod device_mem;

/// Chat-template rendering for the text + reasoning subset, plus the decode-side
/// split of generated text into `reasoning_content` and `content`. The checkpoint's own
/// `chat_template.jinja` is the authority; unsupported constructs (tools, tool turns,
/// multi-part content) are refused by name.
pub mod chat;

/// Host sampling over f32 logits -- official `temperature=1.0` / `top_p=0.95`
/// defaults, a deterministic in-house PRNG, and the greedy / top-k / top-p arms.
pub mod sampling;

/// The explicit lifecycle state machine, the fail-fast refusal matrix and the narrow
/// dual-track (`LoadMode`) switch. See the module docs for the state diagram and the table
/// of refused combinations.
pub mod lifecycle;

pub use chat::{ChatMessage, ChatParams, GeneratedSplit};
pub use device_step::{EngineDeviceStep, DeviceStepInputs, StepScratch};
pub use lifecycle::{
    DecodeBackend, IndexerEvidence, IndexerTrack, LifecycleState, LoadMode, MAX_CONTEXT_TOKENS,
};
pub use resident::{
    expected_by_label_selfcheck, check_by_label, check_layer_grid, validate_arena_slots,
    ExpertSlot, LayerPlan, ResidencyLedger, ResidencyPlan, StreamingPolicy, TensorSlot,
    WeightArena, EXPECTED_BY_LABEL,
};
pub use kv_tier::{
    lfru_score, select_lfru_victim, BlockMover, HostLevel, HostSlot, HostTwinArena, KvTier,
    KvTierConfig, KvTierLedger, LfruEntry, MoveBatch, ResidentBitmap, RetentionPriority,
    StepWindow,
};
pub use ownership::{
    check_ownership_ingredients, BlockPool, BlockSet, OwnershipIngredients, OwnershipLine,
    OWNERSHIP_LINE_TAG,
};
pub use kv_ledger::{
    check_witness_line, CheckedLedgerRow, LedgerGeometry, PerRankKvLedger, RankKvRows,
    RankTierBudget, RequestKv, SpillPolicy, TierPlacement, GIB_BYTES, LEDGER_ONE_M_TOKENS,
    LEDGER_TRUNK_LAYERS,
};
pub use rank_arena::{
    joint_table_stride, rank_base, ArenaBridge, ArenaDevice, AttentionScopeWitness,
    PlacementWitness, RankArena, RankGeometry,
};
pub use dp_launcher::{
    aggregate_group_cpu, aggregate_rank_readings, arm_dp_attention_kv, assemble_rank_geometries,
    check_host_parallel_judgement, judge_host_parallel, parse_rank_pass_reading,
    per_rank_kv_bytes, worker_main, worker_main_with, CardLauncher, GroupCoresBusy,
    HostParallelWindow, LaneLog, LauncherRun, PassCpuWindow, RankBinding, RankExecutionBody,
    RankPassReading, RankPlan, WorkerProgram, MIN_PARALLEL_EXECUTORS, SERIAL_CEILING_CORES_BUSY,
    WORKER_CARDS_ENV, WORKER_RANK_ENV,
};
pub use forward_device::{
    capture_move_refusal, check_reuse_surface, upload_async, ComputeMode, DeviceBlockMover,
    EagerForwardDevice, ForwardDeviceConfig, ForwardRunReport, ForwardTransferPlan, HostBytes,
    LayerTrace, LayerTransfer, RopeResidency, ShapeIndex, TensorShape, UploadRing, ZeroHostBytes,
    COPY_RING_DEPTH, DEVICE_ENTRIES, GROUPED_GEMM_KIND, GROUPED_GEMM_PLAIN,
};
pub use sampling::{Sampler, SamplingParams};
pub use device_mem::{
    check_device_mem_reconciliation, marker_ok, DeviceMemItem, DeviceMemReconciliation,
    B200_DEVICE_BYTES as DEVICE_MEM_B200_DEVICE_BYTES, NVIDIA_SMI_B200_TOTAL_MIB, REQUIRED_ITEMS,
    RUNTIME_OVERHEAD_ITEM,
};

/// Error type for the engine surface.
#[derive(Debug)]
pub struct Error {
    message: String,
}

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// A kernel-crate failure carried as an engine failure. Every kernel entry point
/// returns the kernel crate's error type; a caller that is not a few lines from
/// the entry point should surface it rather than matching it by name.
impl From<hy4f_kernels::Error> for Error {
    fn from(e: hy4f_kernels::Error) -> Self {
        Self::new(e.0.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Routed top-k from the operator contract (O7: 256+1 experts, top-8). The checkpoint also
/// carries `num_experts_per_tok`, which this crate does not parse yet; when it does, the
/// constant must become a config read (and the streaming budget test pins the two together on the
/// real checkpoint).
pub const ROUTED_TOP_K: u16 = 8;

/// One B200's HBM (the card reports 183 359 MiB; 180 GB is the nominal figure) and the 90%
/// usable line the per-card memory budget is planned against.
pub const B200_DEVICE_BYTES: u64 = 180_000_000_000;
pub const DEVICE_USABLE_FRACTION: f64 = 0.90;

/// One layer's raw tensor bytes, read from the checkpoint shards.
///
/// `bytes` is the IO this layer cost, which is the other side of the memory/IO trade-off:
/// on a single card the routed experts cannot stay resident, so every
/// forward pass reads them again and the ledger has to show it.
#[derive(Debug, Clone)]
pub struct LayerBytes {
    pub layer: u16,
    pub tensors: Vec<(String, Vec<u8>)>,
    pub bytes: u64,
}

impl LayerBytes {
    /// Tensor names in the order they were read.
    pub fn names(&self) -> Vec<&str> {
        self.tensors.iter().map(|(n, _)| n.as_str()).collect()
    }

    /// Raw bytes of one tensor of this layer.
    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.tensors
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, b)| b.as_slice())
    }
}

/// What the loader would place on a device, computed from the plan rather than guessed.
///
/// The numbers are the per-card memory accounting in code form: non-expert weights are
/// resident, routed experts are streamed per layer (or per selected expert), and the whole
/// model never fits one card - which is why `fits_single_card` is an assertion, not a hope.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryBudget {
    pub resident_bytes: u64,
    pub expert_bytes_per_layer: u64,
    pub expert_bytes_topk: u64,
    pub mtp_bytes: u64,
    pub model_bytes_total: u64,
    pub device_capacity_bytes: u64,
    pub device_usable_bytes: u64,
    pub fits_single_card: bool,
    pub num_experts: u16,
    pub top_k: u16,
    pub layers_with_experts: u16,
}

/// A loaded GLM-5.3 engine: the checkpoint directory, the official config, the index and the
/// strict load plan. Weights themselves are not held here -- the engine streams a layer (or a
/// set of experts) on demand, because the full FP8 model is 693 GiB against a 180 GB card.
///
/// `decode` is the host decode state (KV arena + layer table + rope table). It is `None`
/// until [`Model::init_decode`] is called, and `forward_decode` refuses to run without it
/// rather than inventing an arena size.
///
/// `lifecycle` is the lifecycle state machine (`crate::lifecycle`) that makes the legal order
/// machine-checkable and records the load-time dual-track switch.
#[derive(Debug)]
pub struct Model {
    dir: PathBuf,
    config: Hy4fConfig,
    index: SafetensorsIndex,
    plan: LoadPlan,
    decode: Option<DecodeState>,
    lifecycle: Lifecycle,
    /// Checkpoint tensor reads performed through this engine (`weight + scale` each count
    /// once) and the bytes they returned. Instrumentation only: it is bumped after a read
    /// succeeds and no arithmetic reads it. It is what lets the residency witness state the
    /// **measured** before/after read count instead of a projected one.
    checkpoint_reads: std::sync::atomic::AtomicU64,
    checkpoint_bytes: std::sync::atomic::AtomicU64,
    /// Name -> first plan entry index, built on first lookup (a plan has ~10^5 entries and
    /// a cold start looks up every resident and expert tensor).
    entry_index: std::sync::OnceLock<std::collections::HashMap<String, usize>>,
    /// The load-time BF16 -> FP8 casts in flight (each tensor cast once for its two halves).
    casts: weights::cast::CastCache,
}

/// A path that names a remote model (HF repo id or URL) rather than a local directory.
///
/// The engine never fetches weights (U1: weights are not redistributed; the node is offline),
/// so this has to fail with a sentence that says so instead of a missing-directory error.
fn looks_like_remote(path: &str) -> bool {
    path.contains("://") || (!path.starts_with('/') && path.contains('/') && !Path::new(path).exists())
}

impl Model {
    /// Load a GLM-5.3 checkpoint from a **local directory** (index + shards + `config.json`).
    ///
    /// Strict by design: a missing shard, config, index or an unknown
    /// tensor name is a named error, never a silently smaller model. This is
    /// [`LoadMode::Strict`]; [`Model::try_load_with_mode`] is the explicit dual-track
    /// entrance.
    pub fn try_load(path: &str) -> Result<Self> {
        Self::try_load_with_mode(path, LoadMode::Strict)
    }

    /// Load with an explicit [`LoadMode`].
    ///
    /// `LoadMode::AllowPartial` is the legacy opt-in for the download lane: a shard the index
    /// references but disk does not carry is recorded in `plan.missing_shards` instead of
    /// failing the load. The model is then **incomplete**, and its decode entrances refuse to
    /// run, so the relaxed load can never turn into a silently degraded forward.
    pub fn try_load_with_mode(path: &str, mode: LoadMode) -> Result<Self> {
        if looks_like_remote(path) {
            return Err(Error::new(format!(
                "checkpoint path '{path}' is not an existing local directory \
                 (remote weight fetching - HF repo id or URL - is out of Phase 4 scope)"
            )));
        }
        let dir = PathBuf::from(path);
        if !dir.exists() {
            return Err(Error::new(format!(
                "checkpoint directory does not exist: {}",
                dir.display()
            )));
        }
        if !dir.is_dir() {
            return Err(Error::new(format!(
                "checkpoint path is not a directory: {}",
                dir.display()
            )));
        }
        let index_path = dir.join("model.safetensors.index.json");
        if !index_path.is_file() {
            return Err(Error::new(format!(
                "checkpoint index is missing: {}",
                index_path.display()
            )));
        }
        let config_path = dir.join("config.json");
        if !config_path.is_file() {
            return Err(Error::new(format!(
                "checkpoint config is missing: {}",
                config_path.display()
            )));
        }
        let config = Hy4fConfig::load(&config_path)?;
        let index = weights::load_index(&index_path)?;
        let require_all_shards = matches!(mode, LoadMode::Strict);
        let options = PlanOptions {
            require_all_shards,
            ..Default::default()
        };
        let store = weights::merge_shards(&dir, &index, options.require_all_shards)?;
        weights::verify_index_count(&index, &store)?;
        let plan = weights::build_plan(&index, &store, &options)?;
        Ok(Self {
            dir,
            config,
            index,
            plan,
            decode: None,
            lifecycle: Lifecycle::new(mode),
            checkpoint_reads: std::sync::atomic::AtomicU64::new(0),
            checkpoint_bytes: std::sync::atomic::AtomicU64::new(0),
            entry_index: std::sync::OnceLock::new(),
            casts: weights::cast::CastCache::default(),
        })
    }

    /// `(tensor_reads, bytes)` this engine has performed through the checkpoint reader.
    ///
    /// One "read" is one `read_tensor_bytes` / `read_tensor_range` call, so an FP8 weight
    /// and its block-scale sibling are two; the load path itself reads headers only, so a
    /// freshly loaded model reports `(0, 0)`.
    pub fn checkpoint_reads(&self) -> (u64, u64) {
        (
            self.checkpoint_reads
                .load(std::sync::atomic::Ordering::Relaxed),
            self.checkpoint_bytes
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Book one completed tensor read (instrumentation, no arithmetic).
    fn note_checkpoint_read(&self, reads: u64, bytes: u64) {
        use std::sync::atomic::Ordering;
        self.checkpoint_reads
            .fetch_add(reads, Ordering::Relaxed);
        self.checkpoint_bytes
            .fetch_add(bytes, Ordering::Relaxed);
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn config(&self) -> &Hy4fConfig {
        &self.config
    }

    pub fn plan(&self) -> &LoadPlan {
        &self.plan
    }

    /// The parsed `model.safetensors.index.json` (name -> shard).
    pub fn index(&self) -> &SafetensorsIndex {
        &self.index
    }

    pub fn id(&self) -> &'static str {
        MODEL_ID
    }

    /// Routed experts the checkpoint actually carries (derived from the plan, not assumed).
    pub fn num_experts(&self) -> u16 {
        let mut max: Option<u16> = None;
        for e in &self.plan.entries {
            if let weights::TensorRole::Fp8Expert { expert, .. } = e.role {
                max = Some(max.map_or(expert, |m: u16| m.max(expert)));
            }
        }
        max.map_or(0, |m| m.saturating_add(1))
    }

    /// Last layer index the checkpoint carries: the trunk `0..num_hidden_layers`, then
    /// `num_nextn_predict_layers` MTP layers after it (Hy4f has none: 77).
    pub fn last_layer(&self) -> u16 {
        let layers = self.config.num_hidden_layers + self.config.num_nextn_predict_layers;
        u16::try_from(layers.saturating_sub(1)).unwrap_or(u16::MAX)
    }

    /// The layer index an MTP head would carry (the first index after the trunk); the
    /// speculative path looks for its tensors there. Hy4f's checkpoint has none.
    pub fn mtp_head_layer(&self) -> u16 {
        u16::try_from(self.config.num_hidden_layers).unwrap_or(u16::MAX)
    }

    /// Every planned tensor of one layer (attention, indexer, experts, norms, router).
    pub fn layer_entries(&self, layer: u16) -> Result<Vec<&PlanEntry>> {
        if layer > self.last_layer() {
            return Err(Error::new(format!(
                "layer {layer} is out of range (checkpoint has layers 0..={})",
                self.last_layer()
            )));
        }
        let v: Vec<&PlanEntry> = self
            .plan
            .entries
            .iter()
            .filter(|e| e.role.layer() == Some(layer))
            .collect();
        if v.is_empty() {
            return Err(Error::new(format!(
                "layer {layer} has no planned tensors (checkpoint layers 0..={})",
                self.last_layer()
            )));
        }
        Ok(v)
    }

    /// The planned tensors of one routed expert of one layer (weight + its scale).
    pub fn expert_entries(&self, layer: u16, expert: u16) -> Result<Vec<&PlanEntry>> {
        let n = self.num_experts();
        if expert >= n {
            return Err(Error::new(format!(
                "expert {expert} is out of range (0..{n})"
            )));
        }
        let v: Vec<&PlanEntry> = self
            .plan
            .entries
            .iter()
            .filter(|e| {
                matches!(
                    e.role,
                    weights::TensorRole::Fp8Expert { layer: l, expert: ex, .. } if l == layer && ex == expert
                )
            })
            .collect();
        if v.is_empty() {
            return Err(Error::new(format!(
                "layer {layer} has no planned tensors for expert {expert}"
            )));
        }
        Ok(v)
    }

    /// Read one weight tensor by name, or the block-scale sibling of one.
    ///
    /// A scale is not its own plan entry (the plan hangs it off the weight as `ScaleInfo`), so
    /// a scale name is accepted when its weight is planned - which is what the caller means by
    /// "read the fp8 weight and its scale".
    /// The first plan entry named `name` (the same entry the former linear search found).
    fn entry_named(&self, name: &str) -> Option<&PlanEntry> {
        let index = self.entry_index.get_or_init(|| {
            let mut map = std::collections::HashMap::with_capacity(self.plan.entries.len());
            for (position, entry) in self.plan.entries.iter().enumerate() {
                map.entry(entry.name.clone()).or_insert(position);
            }
            map
        });
        index.get(name).map(|&position| &self.plan.entries[position])
    }

    /// The first plan entry named `base` that carries a scale.
    fn scaled_entry_named(&self, base: &str) -> Option<&PlanEntry> {
        match self.entry_named(base) {
            Some(entry) if entry.scale.is_some() => Some(entry),
            // A later duplicate could carry the scale; keep the original search order.
            Some(_) => self
                .plan
                .entries
                .iter()
                .find(|e| e.name == base && e.scale.is_some()),
            None => None,
        }
    }

    /// The half `half` of the cast entry `entry`; `note` counts the checkpoint read.
    ///
    /// An indexer tensor's rows are permuted (see [`Self::served_bytes`]) in BF16, before the
    /// cast, as SGLang permutes the checkpoint tensor; both halves of the cast come from the
    /// permuted rows.
    fn read_cast(&self, entry: &PlanEntry, half: weights::cast::CastHalf, note: bool) -> Result<Vec<u8>> {
        weights::cast::read_cast_entry(&self.casts, entry, half, || {
            let raw = weights::read_tensor_bytes(&self.dir.join(&entry.shard), &entry.name)?;
            if note {
                self.note_checkpoint_read(1, raw.len() as u64);
            }
            self.served_bytes(&entry.name, raw)
        })
    }

    /// `raw`, the checkpoint bytes of the planned tensor `name` (a weight or the block scale of
    /// one), as the engine serves them. The DSA indexer's `wq_b` (each head), `wk` and `k_norm`
    /// (weight and bias) get each head's RoPE half moved to the front, as SGLang's loader does:
    /// the checkpoint stores a head as `[content | rope]` and the indexer kernels rotate the first
    /// `qk_rope_head_dim` dims ([`weights::indexer_layout`]; the MTP layer's indexer included). A
    /// head-aligned block scale and every other tensor are served as stored.
    fn served_bytes(&self, name: &str, raw: Vec<u8>) -> Result<Vec<u8>> {
        if weights::indexer_layout::rope_groups(name, 1).is_none() {
            return Ok(raw);
        }
        let shape = match self.entry_named(name) {
            Some(entry) => Some(&entry.shape),
            None => weights::scale_base_name(name)
                .and_then(|base| self.scaled_entry_named(base))
                .and_then(|entry| entry.scale.as_ref())
                .map(|scale| &scale.shape),
        };
        let rows = shape
            .and_then(|s| s.first().copied())
            .ok_or_else(|| Error::new(format!("indexer tensor '{name}' has no planned shape")))?;
        let c = &self.config;
        weights::indexer_layout::IndexerLayout::new(c.index_n_heads, c.index_head_dim, c.qk_rope_head_dim)?
            .apply(name, rows as usize, raw)
    }

    pub fn read_entry(&self, name: &str) -> Result<Vec<u8>> {
        if let Some(entry) = self.entry_named(name) {
            if entry.cast_from.is_some() {
                return self.read_cast(entry, weights::cast::CastHalf::Weight, true);
            }
            let raw = weights::read_tensor_bytes(&self.dir.join(&entry.shard), name)?;
            self.note_checkpoint_read(1, raw.len() as u64);
            Self::check_row_finiteness(entry, &raw)?;
            return self.served_bytes(name, raw);
        }
        if let Some(base) = weights::scale_base_name(name) {
            if let Some(entry) = self.scaled_entry_named(base) {
                if entry.cast_from.is_some() {
                    return self.read_cast(entry, weights::cast::CastHalf::Scale, true);
                }
                let shard = self
                    .index
                    .weight_map
                    .get(name)
                    .map(String::as_str)
                    .unwrap_or(&entry.shard);
                let raw = weights::read_tensor_bytes(&self.dir.join(shard), name)?;
                self.note_checkpoint_read(1, raw.len() as u64);
                let raw = if entry.scale.as_ref().is_some_and(|s| s.dtype == weights::Dtype::BF16) {
                    let mut f32_bytes = Vec::with_capacity(raw.len() * 2);
                    for c in raw.chunks_exact(2) {
                        let v = hy4f_kernels::fp8::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                        f32_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    f32_bytes
                } else {
                    raw
                };
                return self.served_bytes(name, raw);
            }
        }
        Err(Error::new(format!(
            "tensor '{name}' is not in the load plan ({} planned entries)",
            self.plan.entries.len()
        )))
    }

    /// Refuse a non-finite full-precision checkpoint row **at load time**.
    ///
    /// The roles [`weights::TensorRole::scans_row_finiteness`] selects (the router gate,
    /// the correction bias, the norms, the indexer `weights_proj`) are consumed at their
    /// declared precision, so a non-finite value in them cannot be a widening artifact:
    /// it is the checkpoint's own row. Naming the tensor and the first offending element
    /// here is what separates a checkpoint finding from a device or upload defect; the
    /// router's NaN refusal stays in place as the second net, but it can no longer be
    /// the *first* place such a defect appears.
    fn check_row_finiteness(entry: &PlanEntry, raw: &[u8]) -> Result<()> {
        if !entry.role.scans_row_finiteness() {
            return Ok(());
        }
        let scan = weights::scan_non_finite(&entry.dtype, raw)?;
        if scan.is_finite() {
            return Ok(());
        }
        Err(weights::non_finite_row_refusal(
            &entry.name,
            &entry.dtype,
            &scan,
        ))
    }

    /// The plan entry for `name`, or the entry whose scale is `name`.
    ///
    /// The host decode forward uses this for the shape/dtype contract checks, so a projection whose
    /// declared shape disagrees with the config is named instead of being silently sliced.
    pub fn planned_entry(&self, name: &str) -> Option<&PlanEntry> {
        if let Some(entry) = self.entry_named(name) {
            return Some(entry);
        }
        let base = weights::scale_base_name(name)?;
        self.scaled_entry_named(base)
    }

    /// Read a byte range of one planned tensor.
    ///
    /// The whole-tensor reader would be wrong for `embed_tokens` (1.9 GiB) and `lm_head`
    /// (1.9 GiB): a decode step needs one embedding row and a stream of `lm_head` row
    /// chunks, so the offset arithmetic lives in the loader rather than in the caller.
    pub fn read_entry_range(&self, name: &str, start: u64, len: u64) -> Result<Vec<u8>> {
        if let Some(entry) = self.planned_entry(name) {
            if entry.cast_from.is_some() {
                return Err(Error::new(format!(
                    "tensor '{name}' is cast to FP8 at load; it is read whole, not by byte range"
                )));
            }
            if weights::indexer_layout::rope_groups(name, 1).is_some() {
                return Err(Error::new(format!(
                    "tensor '{name}' is served with each indexer head's RoPE half moved to the front; \
                     it is read whole, not by byte range"
                )));
            }
            let shard = self.index.weight_map.get(name).map(String::as_str).unwrap_or(&entry.shard);
            let raw = weights::read_tensor_range(&self.dir.join(shard), name, start, len)?;
            self.note_checkpoint_read(1, raw.len() as u64);
            return Ok(raw);
        }
        if weights::skipped_family(name) {
            let shard = self.index.weight_map.get(name).ok_or_else(|| {
                Error::new(format!("skipped-family tensor '{name}' is missing from checkpoint index"))
            })?;
            let raw = weights::read_tensor_range(&self.dir.join(shard), name, start, len)?;
            self.note_checkpoint_read(1, raw.len() as u64);
            return Ok(raw);
        }
        Err(Error::new(format!(
            "tensor '{name}' is not in the load plan ({} planned entries)",
            self.plan.entries.len()
        )))
    }

    /// Read every planned tensor of one layer (the correctness baseline of the layer read path).
    pub fn read_layer(&self, layer: u16) -> Result<LayerBytes> {
        let entries: Vec<&PlanEntry> = self.layer_entries(layer)?;
        self.read_entries(layer, entries)
    }

    /// Read one layer's tensors **except** the routed experts (the host decode's resident set).
    ///
    /// This is the set the host decode keeps resident for the whole process: attention,
    /// norms, the indexer, the router gate/bias, the shared expert and (on a dense layer) the
    /// dense MLP. The routed experts are read separately after the router picks them, which is
    /// the whole point of [`Model::read_experts`].
    pub fn read_layer_without_experts(&self, layer: u16) -> Result<LayerBytes> {
        let entries: Vec<&PlanEntry> = self
            .layer_entries(layer)?
            .into_iter()
            .filter(|e| !matches!(e.role, weights::TensorRole::Fp8Expert { .. }))
            .collect();
        self.read_entries(layer, entries)
    }

    /// Read only the listed experts of one layer (the default path the host decode and prefill use).
    pub fn read_experts(&self, layer: u16, experts: &[u16]) -> Result<LayerBytes> {
        let mut entries: Vec<&PlanEntry> = Vec::new();
        for expert in experts {
            entries.extend(self.expert_entries(layer, *expert)?);
        }
        self.read_entries(layer, entries)
    }

    /// Read a set of plan entries, each FP8 weight *with* its block-scale sibling.
    ///
    /// The scale is not optional in practice: a device cannot dequantize the weight without
    /// it, and the first version of this function read weights only, which the layer
    /// fingerprint test caught by disagreeing with the checkpoint scanner on tensor count.
    ///
    /// **The per-tensor reads are split over workers.** The 78-layer host
    /// reference spent 732.7 s in one leg (a GLM-5.3 end-to-end lane), and every
    /// layer of every pass re-reads its own shards: the reads of one layer are independent
    /// (each opens its shard and reads its own range), so they go through the project's
    /// checked staging helper [`crate::ep8_moe::stage_keys_parallel`] (the
    /// `MULTI_CARD_HOST_RULE` split: `std::thread::scope`, bounded chunks) instead of a
    /// serial loop. The staged bytes are put back into the plan's own tensor order, so the
    /// returned [`LayerBytes`] is byte-for-byte and order-for-order the serial loop's, and no
    /// downstream value can move.
    fn read_entries(&self, layer: u16, entries: Vec<&PlanEntry>) -> Result<LayerBytes> {
        // One key per read the serial loop performed, in the same order: the weight, then its
        // scale when the plan hangs one off it.
        // A cast entry's two keys are served from one read and one cast (weights::cast).
        type Key<'e> = (std::path::PathBuf, String, Option<(&'e PlanEntry, weights::cast::CastHalf)>);
        let mut keys: Vec<Key<'_>> = Vec::with_capacity(entries.len());
        for e in &entries {
            let cast = |half| e.cast_from.as_ref().map(|_| (*e, half));
            keys.push((self.dir.join(&e.shard), e.name.clone(), cast(weights::cast::CastHalf::Weight)));
            if e.scale.is_some() {
                keys.push((
                    self.dir.join(&e.shard),
                    format!("{}{}", e.name, weights::SCALE_SUFFIX),
                    cast(weights::cast::CastHalf::Scale),
                ));
            }
        }
        let workers = crate::ep8_moe::host_parallel_workers(keys.len());
        let staged = crate::ep8_moe::stage_keys_parallel(&keys, workers, |key| match key.2 {
            Some((entry, half)) => self.read_cast(entry, half, false),
            None => weights::read_tensor_bytes(key.0.as_path(), key.1.as_str())
                .and_then(|raw| self.served_bytes(key.1.as_str(), raw)),
        })?;
        let mut tensors = Vec::with_capacity(staged.len());
        let mut bytes = 0u64;
        for ((_, name, _), raw) in keys.into_iter().zip(staged) {
            bytes = bytes.saturating_add(raw.len() as u64);
            tensors.push((name, raw));
        }
        self.note_checkpoint_read(tensors.len() as u64, bytes);
        Ok(LayerBytes {
            layer,
            tensors,
            bytes,
        })
    }

    /// The per-card memory accounting, recomputed from the real plan against one nominal
    /// B200 (`B200_DEVICE_BYTES`, 90% usable).
    pub fn budget(&self) -> MemoryBudget {
        self.budget_with_capacity(B200_DEVICE_BYTES)
    }

    /// The same accounting against a caller-supplied device capacity.
    ///
    /// The capacity is given by the caller; this is that entrance. A
    /// caller that knows the real usable size (another SKU, a MIG slice, a test that wants to
    /// exercise `fits_single_card` on both sides) injects it here instead of editing the
    /// constant, so the nominal figure stays a default and not a hidden assumption.
    pub fn budget_with_capacity(&self, device_capacity_bytes: u64) -> MemoryBudget {
        let mut resident = 0u64;
        let mut total = 0u64;
        let mut mtp = 0u64;
        let mut per_layer: std::collections::BTreeMap<u16, u64> = std::collections::BTreeMap::new();
        let num_experts = self.num_experts();
        for e in &self.plan.entries {
            let bytes = e.resident_bytes();
            total = total.saturating_add(bytes);
            // The resident/streamed split has exactly one source of truth:
            // `TensorRole::is_streamed` (review finding F8). Keep the MTP
            // artifacts on the resident side *and* in `mtp_bytes`, in that
            // order, so this accounting is unchanged by the refactor.
            if e.role.is_streamed() {
                let layer = e.role.layer().unwrap_or(u16::MAX);
                *per_layer.entry(layer).or_insert(0) += bytes;
            } else {
                if matches!(e.role, weights::TensorRole::Bf16MtpArtifact { .. }) {
                    mtp = mtp.saturating_add(bytes);
                }
                resident = resident.saturating_add(bytes);
            }
        }
        let expert_bytes_per_layer = per_layer.values().copied().max().unwrap_or(0);
        let per_expert = if num_experts == 0 {
            0
        } else {
            expert_bytes_per_layer / u64::from(num_experts)
        };
        let usable = (device_capacity_bytes as f64 * DEVICE_USABLE_FRACTION) as u64;
        MemoryBudget {
            resident_bytes: resident,
            expert_bytes_per_layer,
            expert_bytes_topk: per_expert.saturating_mul(u64::from(ROUTED_TOP_K)),
            mtp_bytes: mtp,
            model_bytes_total: total,
            device_capacity_bytes,
            device_usable_bytes: usable,
            fits_single_card: total <= usable,
            num_experts,
            top_k: ROUTED_TOP_K,
            layers_with_experts: u16::try_from(per_layer.len()).unwrap_or(u16::MAX),
        }
    }
}

/// True when the kernel FFI surface is the declarations-only build (no usable CUDA
/// toolchain). Re-exported so a CLI or lane helper can report it without reaching
/// into the kernels crate.
pub fn kernels_are_stub() -> bool {
    hy4f_kernels::is_stub_build()
}

/// Instance-owned immutable conversion resources for opt-in converted-weight execution.
pub mod r2_views;

pub mod r2_history;

pub mod r3_request;
pub mod r3_resident;
pub mod r3_workspace;
/// Layer-major prefill CPU batch metadata; GPU integration remains separately gated.
pub mod r4_batch;
pub mod r4_group_plan;

pub(crate) mod r4_grouped_moe;
pub(crate) mod r4_resident_bank;
pub(crate) mod r4_device_protocol;
pub(crate) mod r4_qualified_library;
mod r5_native_dense;
mod r5_native_graph;
mod r7_status_reset;
mod r7_bf16_chain;
mod r7_shared_fork;
mod r5_native_mla;
pub mod r5_native_moe;
/// Hy4f's stage A kernel group: SGLang's per-token iHC pre / post and
/// fused_sigmoid_mul as Triton AOT cubins with their host launch wrapper.
#[allow(dead_code)] // loaded and launched only once the output gate and the iHC runtime wire it
pub(crate) mod r5_native_stage_a;
/// Hy4f's hpc iHC kernel group: hpc-ops' CUDA iHC (pre, fused post_pre, head) behind its host shell,
/// used with `[scheduler] ihc_hpc` on.
pub(crate) mod r5_ihc_hpc;
pub mod verify_graph;
pub(crate) mod r4_device_library_ids;
pub(crate) mod r4_device_atlas;
pub(crate) mod r4_route_producer;
pub(crate) mod r4_device_ops;
pub(crate) mod r4_device_scope;
mod r4_local_control;
mod r4_local_transaction;
mod r4_local_phase;
pub(crate) mod r4_dense;
pub(crate) mod r4_dense3;
pub(crate) mod r4_router;
pub(crate) mod r4_router_budget;
// Prepared explicit API; production admission awaits the fixed GPU qualification.
#[allow(dead_code)]
pub(crate) mod r4_dense_batch;
// CPU transaction primitives await the separately gated matrix consumer.
#[allow(dead_code)]
mod r4_prefill_state;
// Logical role admission precedes the separately qualified matrix consumer.
#[allow(dead_code)]
mod r4_prefill_workspace;
// Lossless matrix layout glue awaits the qualified prefill consumer.
#[allow(dead_code)]
mod r4_row_layout;

#[cfg(all(test, target_os = "linux", hy4f_internal))]
mod r4_graph_capture_device_tests;

#[cfg(all(test, target_os = "linux", hy4f_internal))]
mod r4_return_frame_device_tests;

pub(crate) mod r4_decode_param_view;
pub(crate) mod r4_attention_rope_frame;

/// Strict opt-in query; constructing a native router remains model-private.
pub fn r4_mature_router_requested()->Result<bool> {r4_router::requested()}

#[cfg(all(test, target_os = "linux", hy4f_internal))]
mod r4_local_graph_device_tests;

mod r4_local_mode;
mod r4_local_completion;
mod r4_local_snapshot;

#[cfg(test)]
mod r4_local_s5_measurement;

#[cfg(all(test, target_os = "linux", hy4f_internal))]
extern crate self as hy4f_engine;

#[cfg(all(test, target_os = "linux", hy4f_internal))]
#[allow(dead_code)]
#[path = "bin/ig_cli_hy4f.rs"]
mod r4_integrated_s5_cli;

pub(crate) mod r4_layer_graph_frame;
pub(crate) mod r4_layer_graph;

/// The internal cfg follows the checkout being built. A build script output reused from
/// another checkout that shares the target directory would break this (build.rs).
#[cfg(test)]
#[test]
fn the_internal_cfg_follows_this_checkout() {
    let listed = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("INTERNAL-ONLY.txt").is_file();
    assert_eq!(
        cfg!(hy4f_internal),
        listed,
        "hy4f_internal does not match INTERNAL-ONLY.txt here: a stale build script output from another \
         checkout sharing this target directory; `cargo clean -p hy4f-engine`"
    );
}
