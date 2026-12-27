//! Native eager DSA chain over real packed request pages and exact upstream leaves.
//! Projection and MLA attention remain caller-owned and need independent qualification.
use crate::config::Glm53fConfig;
use crate::forward_device::sync_kernel_writes;
use crate::r4_qualified_library::{Identity, Module};
use crate::rank_arena::ArenaDevice;
use crate::serving_batch::{decode_context, CollectiveMode, DsaMetadata, PackedBatch};
use crate::serving_rope::FullCache;
use crate::{Error, Result};
use glm53f_kernels::host::{current_device_index, h2d_async, DeviceBuf, Event, Stream};
use glm53f_kernels::CaptureGuard;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

type Raw = *mut c_void;
const MAX_ROWS: usize = crate::serving_batch::MAX_STEP_ROWS;
pub(crate) const MAX_DSA_SEQUENCES_PER_STEP: usize = 32;
/// Scored units per step: a decode epoch scores each row as its own sequence, and a
/// decode-mode step has at most `MAX_DECODE_ROWS` rows (a bonus row and three draft rows for
/// 32 requests). An extend epoch scores a request's rows as one sequence.
const MAX_DSA_UNITS_PER_STEP: usize = crate::serving_batch::MAX_DECODE_ROWS;
const _: () = assert!(MAX_DSA_UNITS_PER_STEP >= 4 * MAX_DSA_SEQUENCES_PER_STEP);
const TOPK: usize = crate::flash_contract::INDEX_TOPK_BUF;
/// Max local request slots supported by the per-layer 16-slot kpool tail ring.
const KPOOL_MAX_REQ_SLOTS: usize = 256;
/// Max group pages per sequence (4096 * 64 groups * 4 tokens = 1,048,576 tokens = 1M context).
const KPOOL_MAX_GROUP_PAGES: usize = 4096;
/// Max rows scored per `mqa_paged` chunk (`sms = 148` on B200).
const KPOOL_MQA_CHUNK_ROWS: usize = 148;
/// Metadata staging: page tables plus kpool=4 compression and group-page metadata.
const STAGE_BYTES: usize = 12 << 20;
/// Test-only (the sticky-error gate): the next DSA step of this process starts with its sticky
/// physical-mapping status already set, as a failing mapping kernel would leave it.
#[cfg(feature = "fault-injection")]
static STATUS_FAULT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(feature = "fault-injection")]
pub(crate) fn arm_status_fault() {
    STATUS_FAULT.store(true, std::sync::atomic::Ordering::SeqCst);
}
fn initial_status() -> [u8; 4] {
    #[cfg(feature = "fault-injection")]
    if STATUS_FAULT.swap(false, std::sync::atomic::Ordering::SeqCst) {
        return [1, 0, 0, 0];
    }
    [0; 4]
}
const CONFIG_SHA: &str = crate::flash_contract::CONFIG_SHA;
fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("serving-dsa: {message}"))
}
fn alloc(bytes: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes).map_err(error)
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Buffer {
    data: Raw,
    bytes: u64,
}
fn buffer(b: &DeviceBuf) -> Buffer {
    Buffer {
        data: b.ptr().cast_mut().cast(),
        bytes: b.bytes() as u64,
    }
}
fn slice(b: &DeviceBuf, offset: usize) -> Buffer {
    assert!(offset <= b.bytes());
    Buffer {
        data: unsafe { b.ptr().add(offset).cast_mut().cast() },
        bytes: (b.bytes() - offset) as u64,
    }
}
#[repr(C)]
struct KArgs {
    stream: Raw,
    rows: u32,
    context: u32,
    cache_tokens: u32,
    reserved: u32,
    projection: Buffer,
    cache: Buffer,
    locations: Buffer,
    positions: Buffer,
    gamma: Buffer,
    beta: Buffer,
    rope: Buffer,
}
#[repr(C)]
struct QArgs {
    stream: Raw,
    rows: u32,
    context: u32,
    query: Buffer,
    gates: Buffer,
    positions: Buffer,
    rope: Buffer,
    query_fp8: Buffer,
    weights_f32: Buffer,
}
#[repr(C)]
struct GatherArgs {
    stream: Raw,
    sequences: u32,
    total_keys: u32,
    max_length: u32,
    page_stride: u32,
    cache_tokens: u32,
    reserved: u32,
    cache: Buffer,
    pages: Buffer,
    cu_key: Buffer,
    keys: Buffer,
    scales: Buffer,
}
#[repr(C)]
struct ScoreArgs {
    stream: Raw,
    rows: u32,
    key_tokens: u32,
    budget: u64,
    query: Buffer,
    keys: Buffer,
    scales: Buffer,
    weights: Buffer,
    starts: Buffer,
    ends: Buffer,
    schedule: Buffer,
    logits: Buffer,
}
#[repr(C)]
struct SelectArgs {
    stream: Raw,
    rows: u32,
    key_tokens: u32,
    score_stride: u32,
    sequences: u32,
    page_stride: u32,
    cache_tokens: u32,
    scores: Buffer,
    lengths: Buffer,
    starts: Buffer,
    zero: Buffer,
    row_to_sequence: Buffer,
    pages: Buffer,
    raw: Buffer,
    physical: Buffer,
    status: Buffer,
}
/// `Glm53fMqaPaged` in `native/capacity/mqa_paged.h`.
#[repr(C)]
struct PagedArgs {
    stream: Raw,
    rows: u32,
    max_context: u32,
    page_stride: u32,
    cache_pages: u32,
    budget: u64,
    query: Buffer,
    weights: Buffer,
    context_lens: Buffer,
    pages: Buffer,
    cache: Buffer,
    schedule: Buffer,
    logits: Buffer,
}
type Preload = unsafe extern "C" fn(i32) -> i32;
type K = unsafe extern "C" fn(*const KArgs) -> i32;
type Q = unsafe extern "C" fn(*const QArgs) -> i32;
type Gather = unsafe extern "C" fn(*const GatherArgs) -> i32;
type Score = unsafe extern "C" fn(*const ScoreArgs) -> i32;
type Select = unsafe extern "C" fn(*const SelectArgs) -> i32;
type Paged = unsafe extern "C" fn(*const PagedArgs) -> i32;
type PagedStride = unsafe extern "C" fn(u32) -> u32;
/// Bytes of the paged scorer's `[149, 2]` i32 SM schedule, rounded up.
const PAGED_SCHEDULE_BYTES: usize = 1280;

/// Identity from the immutable, hash-verified qualification manifest.
pub struct Library {
    pub directory: PathBuf,
    pub bytes: usize,
    pub fnv1a64: u64,
}
pub struct Assets {
    pub qk: Library,
    pub score: Library,
    pub exact: Library,
    /// Paged decode scorer. Without it every step gathers keys first.
    pub paged: Option<Library>,
}
fn module(lib: &Library, file: &'static str) -> Result<Module> {
    Module::open(
        &lib.directory,
        Identity {
            file,
            bytes: lib.bytes,
            fnv1a64: lib.fnv1a64,
        },
    )
}
struct Ops {
    k: K,
    q: Q,
    gather: Gather,
    score: Score,
    score_stride: PagedStride,
    select: Select,
}

#[derive(Clone, Debug)]
struct KpoolGatherChunk {
    rows: std::ops::Range<usize>,
    first_group: usize,
    window_groups: u32,
    stride: u32,
}

#[derive(Clone, Debug)]
struct KpoolGatherPlan {
    sequences: u32,
    total_groups: u32,
    max_seq_groups: u32,
    chunks: Vec<KpoolGatherChunk>,
}
struct PagedOps {
    // Declared before the module so the entry points never outlive it.
    score: Paged,
    stride: PagedStride,
    _module: Module,
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct Prefix {
    request: u32,
    epoch: u32,
    blocks: Vec<u32>,
    length: u32,
}
/// Committed prefixes per request slot. A verify step (MTP) commits its draft row
/// speculatively: the next step of the same generation may resume at most that many
/// positions earlier (the rejected row is then overwritten in place).
#[derive(Default)]
struct Ledger(BTreeMap<u32, Prefix>, BTreeMap<u32, u32>);
impl Ledger {
    fn check(&self, slot: u32, incoming: &Prefix) -> Result<()> {
        if let Some(old) = self.0.get(&slot) {
            if incoming.epoch < old.epoch {
                return Err(error("request epoch moved backwards"));
            }
            if old.epoch == incoming.epoch {
                let floor = self.1.get(&slot).copied().unwrap_or(old.length);
                if old.request != incoming.request
                    || !(floor..=old.length).contains(&incoming.length)
                    || !incoming.blocks.starts_with(&old.blocks)
                {
                    return Err(error(
                        "request generation, committed prefix or resident pages changed",
                    ));
                }
                return Ok(());
            }
        }
        if incoming.length != 0 {
            return Err(error("history has no successful GPU prefix proof"));
        }
        Ok(())
    }
    #[cfg(test)]
    fn commit(&mut self, slot: u32, incoming: Prefix, length: u32) {
        self.commit_speculative(slot, incoming, length, 0);
    }
    /// Prefix cache hit: a new generation
    /// of `slot` starts at a prefix the cache proved, `incoming.length` tokens held in the
    /// leading blocks of its table. Its first step may then resume exactly there; every
    /// other nonzero start of a new generation stays refused by `check`.
    fn adopt(&mut self, slot: u32, incoming: Prefix) -> Result<()> {
        if let Some(old) = self.0.get(&slot) {
            if incoming.epoch <= old.epoch {
                return Err(error("an adopted prefix needs a new request generation"));
            }
        }
        let length = incoming.length;
        if length == 0 || !length.is_multiple_of(128) || (incoming.blocks.len() as u64) * 128 <= u64::from(length) {
            return Err(error("an adopted prefix must be whole pages inside the request's table"));
        }
        self.commit_speculative(slot, incoming, length, 0);
        Ok(())
    }
    fn commit_speculative(&mut self, slot: u32, mut incoming: Prefix, length: u32, speculative: u32) {
        incoming.length = length;
        self.0.insert(slot, incoming);
        self.1.insert(slot, length.saturating_sub(speculative));
    }
}
struct Layer {
    cache: DeviceBuf,
    /// Per-arena-block mirror (`[num_arena_blocks, 32 * 132]` = 4224 B/block) for O(1) prefix-cache restore.
    block_kpool: DeviceBuf,
    tail_k: DeviceBuf,
    tail_gate: DeviceBuf,
    ledger: Ledger,
}
struct Workspace {
    locations: DeviceBuf,
    positions: DeviceBuf,
    cu_key: DeviceBuf,
    starts: DeviceBuf,
    ends: DeviceBuf,
    lengths: DeviceBuf,
    zero: DeviceBuf,
    owners: DeviceBuf,
    /// Exact selection's row -> request sequence map and per-sequence pages.
    sequence_of_row: DeviceBuf,
    sequence_pages: DeviceBuf,
    pages: DeviceBuf,
    query: DeviceBuf,
    weights: DeviceBuf,
    keys: DeviceBuf,
    scales: DeviceBuf,
    schedule: DeviceBuf,
    logits: DeviceBuf,
    raw: DeviceBuf,
    physical: DeviceBuf,
    status: DeviceBuf,
    paged_schedule: DeviceBuf,
    /// Compressed indexer (`kpool=4`) per-step buffers.
    kpool_group_srcs: DeviceBuf,
    kpool_group_dsts: DeviceBuf,
    kpool_mirror_dsts: DeviceBuf,
    kpool_tail_srcs: DeviceBuf,
    kpool_tail_dsts: DeviceBuf,
    kpool_group_counts: DeviceBuf,
    kpool_mqa_lens: DeviceBuf,
    kpool_seq_pages: DeviceBuf,
    kpool_chunk_pages: DeviceBuf,
    kpool_restore_blocks: DeviceBuf,
    kpool_restore_pages: DeviceBuf,
    stage: DeviceBuf,
}
pub struct Runtime {
    // Drop drains before these fields can release allocations or unload modules.
    modules: [Module; 3],
    ops: Ops,
    paged: Option<PagedOps>,
    rope: Rc<FullCache>,
    _stream: Arc<Mutex<Stream>>,
    pointer: usize,
    rank: u8,
    actor: ThreadId,
    cache_tokens: u32,
    kpool_total_pages: u32,
    kpool_alloc: crate::kpool_indexer::KpoolAllocator,
    kpool_slot_owner: BTreeMap<u32, (u32, u32)>,
    budget: u64,
    schedule: Vec<Option<usize>>,
    layers: Vec<Layer>,
    work: Workspace,
    /// Recorded after the uploads that read `work.stage`.
    staged: Event,
    staged_pending: bool,
    arena_identity: Option<(usize, usize)>,
    serial: u64,
    active_plan: usize,
    poisoned: bool,
}
impl Runtime {
    /// Device base address of every indexer layer's key rows (token slot `s` at
    /// `base + s * 132`: 128 FP8 bytes and an f32 scale), and the row size: the host tier
    /// copies whole pages of them.
    pub fn layer_bases(&self) -> (Vec<u64>, u32) {
        // Mirror buffer is indexed 1:1 by 128-token arena block: 32 compressed groups * 132 B
        // = 4,224 B/block = 33 B/token (4,224 is 16-byte aligned for kvio transfers).
        (self.layers.iter().map(|layer| layer.block_kpool.ptr() as u64).collect(), 33)
    }
    /// Immediately release a retiring request's private 64-group kpool pages so high-concurrency
    /// shared-prefix sessions never leak kpool pages across retired slots.
    pub fn release_request(&mut self, request: u32) {
        self.kpool_alloc.release(u64::from(request));
        self.kpool_slot_owner.retain(|_, &mut (req, _)| req != request);
    }

    /// Prefix cache: every layer's ledger adopts `length` cache-proven tokens as the start
    /// of `slot`'s new generation (see `Ledger::adopt`), and restores the mirrored `kpool=4`
    /// compressed group blocks into this sequence's paged kpool cache across all DSA layers.
    pub fn adopt_prefix(&mut self, slot: u32, request: u32, epoch: u32, blocks: &[u32], length: u32) -> Result<()> {
        for layer in &mut self.layers {
            layer.ledger.adopt(slot, Prefix { request, epoch, blocks: blocks.to_vec(), length })?;
        }
        let num_blocks = (length / 128) as usize;
        if num_blocks > 0 {
            if let Some(&(old_req, old_epoch)) = self.kpool_slot_owner.get(&slot) {
                if old_req != request || old_epoch != epoch {
                    self.kpool_alloc.release(u64::from(old_req));
                }
            }
            self.kpool_slot_owner.insert(slot, (request, epoch));
            let pages: Vec<i32> = self
                .kpool_alloc
                .ensure_capacity(u64::from(request), length as usize)?
                .group_pages
                .clone();
            let borrowed_i32: Vec<u8> = blocks[..num_blocks]
                .iter()
                .flat_map(|&b| (b as i32).to_le_bytes())
                .collect();
            let pages_bytes: Vec<u8> = pages.iter().flat_map(|&p| p.to_le_bytes()).collect();
            self.wait_staged();
            let stream = self._stream.lock().map_err(error)?;
            let mut offset = 0usize;
            h2d_async(&mut self.work.kpool_restore_blocks, 0, &borrowed_i32, &self.work.stage, offset, &stream)
                .map_err(error)?;
            offset = (offset + borrowed_i32.len()).next_multiple_of(16);
            h2d_async(&mut self.work.kpool_restore_pages, 0, &pages_bytes, &self.work.stage, offset, &stream)
                .map_err(error)?;
            for layer in &mut self.layers {
                glm53f_kernels::glm53f::flash_ops::kpool_restore_from_blocks(
                    &stream,
                    &layer.block_kpool,
                    &self.work.kpool_restore_blocks,
                    &self.work.kpool_restore_pages,
                    &mut layer.cache,
                    num_blocks,
                )
                .map_err(error)?;
            }
            self.staged.record(&stream).map_err(error)?;
            self.staged_pending = true;
        }
        Ok(())
    }
    /// Prepare the opt-in deterministic profile on its actual owning eager stream.
    ///
    /// # Safety
    /// The Arc must retain the actual owning Stream, whose value must not be
    /// replaced until this runtime is dropped. Do not hold its mutex here.
    /// Assets must be the exact independently qualified leaf libraries, verified
    /// against their full SHA manifests before their FNV identities are supplied.
    pub unsafe fn open(
        assets: Assets,
        rope_directory: &Path,
        checkpoint: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: u8,
        cache_tokens: u32,
        budget: u64,
    ) -> Result<Self> {
        unsafe {
            Self::open_with_mtp(
                assets,
                rope_directory,
                checkpoint,
                stream,
                rank,
                cache_tokens,
                budget,
                false,
            )
        }
    }
    /// [`Self::open`], plus the MTP layer 78 as a 79th layer when `mtp` is set. The
    /// MTP layer runs its own indexer (SGLang's NextN rule) and publishes into index cache
    /// slot 21, after the trunk's 21 full layers; it never enters the trunk schedule.
    ///
    /// # Safety
    /// As [`Self::open`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_with_mtp(
        assets: Assets,
        rope_directory: &Path,
        checkpoint: &Path,
        stream: Arc<Mutex<Stream>>,
        rank: u8,
        cache_tokens: u32,
        budget: u64,
        mtp: bool,
    ) -> Result<Self> {
        if glm53f_kernels::is_stub_build() {
            return Err(error("a CUDA build is required"));
        }
        if rank >= 8
            || cache_tokens == 0
            || !cache_tokens.is_multiple_of(128)
            || cache_tokens > 16 * 1_048_576
            || budget == 0
            || budget > 512 << 20
        {
            return Err(error("invalid rank, physical cache extent or score budget"));
        }
        let bytes = std::fs::read(checkpoint).map_err(error)?;
        if crate::mtp_head::sha256_hex(&bytes) != CONFIG_SHA {
            return Err(error("checkpoint SHA changed"));
        }
        let cfg = Glm53fConfig::from_json(&bytes)?;
        let raw: serde_json::Value = serde_json::from_slice(&bytes).map_err(error)?;
        let flash_cfg = crate::flash_config::Glm53fFlashConfig::from_value(&raw)?;
        crate::flash_contract::check(&flash_cfg)?;
        let text_raw = raw.get("text_config").filter(|v| v.is_object()).unwrap_or(&raw);
        for name in ["index_init_tokens", "index_local_tokens"] {
            if !text_raw[name].is_null() && text_raw[name].as_u64() != Some(0) {
                return Err(error("forced index token masking is outside this profile"));
            }
        }
        let full_count = cfg.full_layers().len();
        if cfg.num_hidden_layers != crate::flash_contract::LAYERS
            || full_count != crate::flash_contract::FULL_LAYERS.len()
        {
            return Err(error("expected 11 full DSA and 34 linear KDA layers"));
        }
        let count = full_count + usize::from(mtp);
        let schedule: Vec<Option<usize>> = (0..count).map(Some).collect();
        let rope =
            Rc::new(unsafe { FullCache::open(rope_directory, checkpoint, stream.clone(), rank)? });
        let guard = stream.lock().map_err(error)?;
        let pointer = guard.as_raw() as usize;
        // FullCache already verifies the actual stream's CUDA device.
        let modules = [
            module(&assets.qk, "libpacked_dsa.so")?,
            module(&assets.score, "libmqa_score.so")?,
            module(&assets.exact, "libdsa_exact.so")?,
        ];
        for (m, name) in [
            (&modules[0], b"glm53f_capacity_dsa_k_preload\0".as_slice()),
            (&modules[0], b"glm53f_capacity_dsa_q_preload\0".as_slice()),
            (&modules[1], b"glm53f_capacity_mqa_preload\0".as_slice()),
            (&modules[2], b"glm53f_capacity_gather_preload\0".as_slice()),
            (
                &modules[2],
                b"glm53f_capacity_exact_select_preload\0".as_slice(),
            ),
        ] {
            let f = unsafe { std::mem::transmute::<Raw, Preload>(m.symbol(name)?) };
            let status = unsafe { f(i32::from(rank)) };
            if status != 0 {
                return Err(error(format!("cold leaf preload returned {status}")));
            }
        }
        let ops = unsafe {
            Ops {
                k: std::mem::transmute::<Raw, K>(modules[0].symbol(b"glm53f_capacity_dsa_k\0")?),
                q: std::mem::transmute::<Raw, Q>(modules[0].symbol(b"glm53f_capacity_dsa_q\0")?),
                gather: std::mem::transmute::<Raw, Gather>(
                    modules[2].symbol(b"glm53f_capacity_dsa_gather\0")?,
                ),
                score: std::mem::transmute::<Raw, Score>(
                    modules[1].symbol(b"glm53f_capacity_mqa_score\0")?,
                ),
                score_stride: std::mem::transmute::<Raw, PagedStride>(
                    modules[1].symbol(b"glm53f_capacity_mqa_logits_stride\0")?,
                ),
                select: std::mem::transmute::<Raw, Select>(
                    modules[2].symbol(b"glm53f_capacity_dsa_select_exact\0")?,
                ),
            }
        };
        let paged = match &assets.paged {
            None => None,
            Some(library) => {
                let module = module(library, "libmqa_paged.so")?;
                let preload = unsafe {
                    std::mem::transmute::<Raw, Preload>(
                        module.symbol(b"glm53f_capacity_mqa_paged_preload\0")?,
                    )
                };
                let status = unsafe { preload(i32::from(rank)) };
                if status != 0 {
                    return Err(error(format!("cold paged scorer preload returned {status}")));
                }
                Some(unsafe {
                    PagedOps {
                        score: std::mem::transmute::<Raw, Paged>(
                            module.symbol(b"glm53f_capacity_mqa_paged\0")?,
                        ),
                        stride: std::mem::transmute::<Raw, PagedStride>(
                            module.symbol(b"glm53f_capacity_mqa_paged_logits_stride\0")?,
                        ),
                        _module: module,
                    }
                })
            }
        };
        // Over-provision per-rank 64-group kpool pages to at least 32,768 pages (8.38M tokens/rank
        // = 32 x 256K concurrent contexts, ~3.09 GiB across 12 DSA layers) at 1M-3M resident_tokens
        // so up to 32 concurrent shared-prefix long agent sessions per rank never exhaust private
        // kpool pages while keeping fixed VRAM footprint when expanding L1 KV to 3M tokens/rank.
        let kpool_total_pages = if cache_tokens <= 1_048_576 {
            ((cache_tokens as usize) / crate::kpool_indexer::POOL_PAGE_TOKENS).max(64) * 8
        } else {
            (((cache_tokens as usize) / crate::kpool_indexer::POOL_PAGE_TOKENS) * 2).max(32_768)
        };
        let arena_blocks = ((cache_tokens as usize) / 128).max(128);
        let block_kpool_bytes = arena_blocks * 32 * 132;
        let tail_ring_bytes =
            KPOOL_MAX_REQ_SLOTS * crate::kpool_indexer::TAIL_RING_SLOTS * crate::flash_contract::INDEX_HEAD_DIM * 2;
        let layers = (0..count)
            .map(|_| {
                Ok(Layer {
                    cache: alloc(kpool_total_pages * crate::kpool_indexer::PAGE_BYTES_TOTAL)?,
                    block_kpool: alloc(block_kpool_bytes)?,
                    tail_k: alloc(tail_ring_bytes)?,
                    tail_gate: alloc(tail_ring_bytes)?,
                    ledger: Ledger::default(),
                })
            })
            .collect::<Result<_>>()?;
        let kpool_gather_cap = ((cache_tokens as usize) / 4).max(4096);
        let work = Workspace {
            locations: alloc(MAX_ROWS * 8)?,
            positions: alloc(MAX_ROWS * 8)?,
            cu_key: alloc((MAX_DSA_UNITS_PER_STEP + 1) * 4)?,
            starts: alloc(MAX_ROWS * 4)?,
            ends: alloc(MAX_ROWS * 4)?,
            lengths: alloc(MAX_ROWS * 4)?,
            zero: alloc(MAX_ROWS * 4)?,
            owners: alloc(MAX_ROWS * 4)?,
            sequence_of_row: alloc(MAX_ROWS * 4)?,
            sequence_pages: alloc(MAX_DSA_SEQUENCES_PER_STEP * 16384 * 4)?,
            pages: alloc(MAX_DSA_UNITS_PER_STEP * 16384 * 4)?,
            query: alloc(MAX_ROWS * 32 * 128)?,
            weights: alloc(MAX_ROWS * 32 * 4)?,
            keys: alloc(kpool_gather_cap * 128)?,
            scales: alloc(kpool_gather_cap * 4)?,
            schedule: alloc((446 + 2 * MAX_ROWS.div_ceil(4)) * 4)?,
            logits: alloc(budget as usize)?,
            raw: alloc(MAX_ROWS * TOPK * 4)?,
            physical: alloc(MAX_ROWS * TOPK * 4)?,
            status: alloc(4)?,
            paged_schedule: alloc(PAGED_SCHEDULE_BYTES)?,
            kpool_group_srcs: alloc((MAX_ROWS + 128) * 4 * 4)?,
            kpool_group_dsts: alloc((MAX_ROWS + 128) * 4)?,
            kpool_mirror_dsts: alloc((MAX_ROWS + 128) * 4)?,
            kpool_tail_srcs: alloc(MAX_DSA_SEQUENCES_PER_STEP * crate::kpool_indexer::TAIL_RING_SLOTS * 4)?,
            kpool_tail_dsts: alloc(MAX_DSA_SEQUENCES_PER_STEP * crate::kpool_indexer::TAIL_RING_SLOTS * 4)?,
            kpool_group_counts: alloc(MAX_ROWS * 4)?,
            kpool_mqa_lens: alloc(MAX_ROWS * 4)?,
            kpool_seq_pages: alloc(MAX_DSA_SEQUENCES_PER_STEP * KPOOL_MAX_GROUP_PAGES * 4)?,
            kpool_chunk_pages: alloc(KPOOL_MQA_CHUNK_ROWS * KPOOL_MAX_GROUP_PAGES * 4)?,
            kpool_restore_blocks: alloc(arena_blocks * 4)?,
            kpool_restore_pages: alloc(kpool_total_pages * 4)?,
            stage: DeviceBuf::alloc_pinned(STAGE_BYTES).map_err(error)?,
        };
        drop(guard);
        Ok(Self {
            modules,
            ops,
            paged,
            rope,
            _stream: stream,
            pointer,
            rank,
            actor: thread::current().id(),
            cache_tokens,
            kpool_total_pages: kpool_total_pages as u32,
            kpool_alloc: crate::kpool_indexer::KpoolAllocator::new(kpool_total_pages),
            kpool_slot_owner: BTreeMap::new(),
            budget,
            schedule,
            layers,
            work,
            staged: Event::new_disable_timing().map_err(error)?,
            staged_pending: false,
            arena_identity: None,
            serial: 0,
            active_plan: 0,
            poisoned: false,
        })
    }
    /// Share the exact immutable table within the same actor and owning stream.
    pub fn full_rope(&self) -> Rc<FullCache> {
        Rc::clone(&self.rope)
    }

    fn check(&self, stream: &Stream) -> Result<()> {
        if self.poisoned
            || current_device_index() != i32::from(self.rank)
            || thread::current().id() != self.actor
            || stream.as_raw() as usize != self.pointer
            || CaptureGuard::refuses(stream).map_err(error)?
        {
            return Err(error("poisoned, foreign or captured DSA owner"));
        }
        for m in &self.modules {
            m.check_owner()?;
        }
        Ok(())
    }
    /// The pinned stage may be rewritten once the uploads that read it have run.
    /// Wait for exactly those (an event recorded right after them), not for the stream:
    /// a drain here would also wait for every kernel queued since, so the host would lose
    /// its lead over the device at the start of every step.
    fn wait_staged(&mut self) {
        if self.staged_pending {
            if let Err(e) = self.staged.sync() {
                eprintln!("serving-dsa: unknown staged upload completion ({e}); aborting with all owners live");
                std::process::abort();
            }
            self.staged_pending = false;
        }
    }
    /// Complete the staged-upload wait now (before a verify-graph capture, which must not wait).
    pub fn settle_staged(&mut self) {
        self.wait_staged();
    }
    fn mark_staged(&mut self, stream: &Stream) -> Result<()> {
        if CaptureGuard::registered() {
            self.staged_pending = false;
            return Ok(());
        }
        self.staged.record(stream).map_err(error)?;
        self.staged_pending = true;
        Ok(())
    }
    fn drain(&self, stream: &Stream) {
        // Inside a registered verify-graph capture nothing has executed and a wait is illegal; a
        // step dropped there fails, and its graph is discarded with the capture.
        if CaptureGuard::registered() {
            return;
        }
        if let Err(e) = sync_kernel_writes(stream, "DSA final reader") {
            eprintln!("serving-dsa: unknown completion ({e}); aborting with all owners live");
            std::process::abort();
        }
    }
    /// [`Self::begin`] for a step of the MTP layer alone: the step starts at the last
    /// layer, so it appends to and reads only that layer's cache.
    ///
    /// # Safety
    /// As [`Self::begin`].
    pub unsafe fn begin_last<'r, 'p, 'a, D: ArenaDevice>(
        &'r mut self,
        stream: &'p Stream,
        plan: &'p PackedBatch<'a, D>,
    ) -> Result<Step<'r, 'p, 'a, D>> {
        unsafe { self.begin_last_staged(stream, plan, 0) }
    }
    /// Bind the MTP-only last layer using pinned stage slot `0` (normal) or `1` (chained second
    /// pass starting at `STAGE_BYTES / 2` so both passes coexist in one CUDA graph capture).
    ///
    /// # Safety
    /// As [`Self::begin`].
    pub unsafe fn begin_last_staged<'r, 'p, 'a, D: ArenaDevice>(
        &'r mut self,
        stream: &'p Stream,
        plan: &'p PackedBatch<'a, D>,
        stage_slot: usize,
    ) -> Result<Step<'r, 'p, 'a, D>> {
        let last = self.schedule.len()
            .checked_sub(1)
            .filter(|&last| last > 0)
            .ok_or_else(|| error("a last-layer step needs more than one layer"))?;
        let mut step = unsafe { self.begin_staged(stream, plan, stage_slot)? };
        step.next_layer = last;
        Ok(step)
    }
    /// Begin a step on the permanently bound real arena and ownership objects.
    ///
    /// # Safety
    /// These actual arena and ownership objects must remain alive at stable
    /// addresses until the runtime is dropped. They may be mutated between
    /// steps only through the real pool's generation and ownership protocol.
    /// Replacing an allocator with a same-shaped object is forbidden.
    pub unsafe fn begin<'r, 'p, 'a, D: ArenaDevice>(
        &'r mut self,
        stream: &'p Stream,
        plan: &'p PackedBatch<'a, D>,
    ) -> Result<Step<'r, 'p, 'a, D>> {
        unsafe { self.begin_staged(stream, plan, 0) }
    }
    unsafe fn begin_staged<'r, 'p, 'a, D: ArenaDevice>(
        &'r mut self,
        stream: &'p Stream,
        plan: &'p PackedBatch<'a, D>,
        stage_slot: usize,
    ) -> Result<Step<'r, 'p, 'a, D>> {
        self.check(stream)?;
        if stage_slot == 0 {
            self.wait_staged();
        }
        let arena = plan.arena(usize::from(self.rank))?;
        let identity = (
            std::ptr::from_ref(arena) as usize,
            std::ptr::from_ref(plan.ownership()) as usize,
        );
        if let Some(bound) = self.arena_identity {
            if bound != identity {
                return Err(error("actual arena or ownership object was replaced"));
            }
        } else {
            self.arena_identity = Some(identity);
        }
        if arena.geometry().blocks.checked_mul(128) != Some(self.cache_tokens) {
            return Err(error(
                "actual arena and owned indexer cache have different physical extents",
            ));
        }
        let metadata = DsaMetadata::build(plan, self.rank, self.budget)?;
        if metadata.cu_key().len() > MAX_DSA_UNITS_PER_STEP + 1 {
            return Err(error("step exceeds the qualified DSA sequence limit"));
        }
        let keys = *metadata.cu_key().last().expect("initial key offset");
        // GLM-5.3-Flash scores kpool=4 compressed keys via paged MQA (`kpool_mqa_paged`) on
        // decode/verify and via `kpool_gather` (which guards `total_g * 128 <= work.keys.bytes()`
        // and falls back to paged MQA when shared prefixes exceed the gather scratch) on extend.
        // So `cu_key` only needs to fit the per-step unit-count x model-context envelope.
        let bound = (MAX_DSA_UNITS_PER_STEP as u64) * crate::serve_scheduler::MODEL_CONTEXT;
        if keys < 0 || keys as u64 > bound {
            return Err(error("gathered keys exceed the real pool extent"));
        }
        self.serial = self
            .serial
            .checked_add(1)
            .ok_or_else(|| error("step serial exhausted"))?;
        let row_range = plan.rank_rows()[usize::from(self.rank)].clone();
        let rows = &plan.rows()[row_range.clone()];
        let locations: Vec<i64> = rows.iter().map(|r| i64::from(r.local_token_location)).collect();
        let positions: Vec<i64> = rows.iter().map(|r| i64::from(r.position)).collect();
        #[cfg(target_endian = "little")]
        #[inline]
        fn slice_le_bytes<T: Copy>(s: &[T]) -> &[u8] {
            // SAFETY: little-endian POD integer slice viewed as raw bytes for pinned H2D staging.
            unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
        }
        // Build per-step kpool=4 compression and tail-ring metadata shared across all DSA layers.
        let sequences = &plan.sequences()[plan.rank_sequences()[usize::from(self.rank)].clone()];
        let mut kpool_group_srcs = Vec::<i32>::new();
        let mut kpool_group_dsts = Vec::<i32>::new();
        let mut kpool_mirror_dsts = Vec::<i32>::new();
        let mut kpool_tail_srcs = Vec::<i32>::new();
        let mut kpool_tail_dsts = Vec::<i32>::new();
        let mut max_group_pages = 1usize;
        for seq in sequences {
            if seq.slot as usize >= KPOOL_MAX_REQ_SLOTS {
                return Err(error("request slot exceeds kpool tail ring capacity"));
            }
            if let Some(&(old_req, old_epoch)) = self.kpool_slot_owner.get(&seq.slot) {
                if old_req != seq.request_id || old_epoch != seq.epoch {
                    self.kpool_alloc.release(u64::from(old_req));
                }
            }
            self.kpool_slot_owner.insert(seq.slot, (seq.request_id, seq.epoch));
            let end_tokens = plan.rows()[seq.rows.end - 1].causal_len as usize;
            let state = self.kpool_alloc.ensure_capacity(u64::from(seq.request_id), end_tokens)?;
            max_group_pages = max_group_pages.max(state.group_pages.len());

            let first_pos = plan.rows()[seq.rows.start].position;
            let last_pos = plan.rows()[seq.rows.end - 1].position;
            let seq_local_start = seq.rows.start - row_range.start;
            for pos in first_pos..=last_pos {
                if pos % 4 == 3 {
                    let g = (pos / 4) as usize;
                    let phys = state.group_physical_slot(g)?;
                    for r in 0..4u32 {
                        let t_pos = pos - 3 + r;
                        if t_pos >= first_pos {
                            let local_r = seq_local_start + (t_pos - first_pos) as usize;
                            kpool_group_srcs.push(local_r as i32);
                        } else {
                            let tail_idx = (seq.slot as usize) * crate::kpool_indexer::TAIL_RING_SLOTS
                                + ((t_pos as usize) % crate::kpool_indexer::TAIL_RING_SLOTS);
                            kpool_group_srcs.push(-((tail_idx as i32) + 1));
                        }
                    }
                    kpool_group_dsts.push(phys);
                    let g_row_idx = seq.rows.start + (pos - first_pos) as usize;
                    let arena_blk = plan.rows()[g_row_idx].local_token_location / 128;
                    let blk_group = (pos % 128) / 4;
                    kpool_mirror_dsts.push((arena_blk * 32 + blk_group) as i32);
                }
            }
            let seq_len = seq.rows.end - seq.rows.start;
            let save_count = seq_len.min(crate::kpool_indexer::TAIL_RING_SLOTS);
            for k in (seq_len - save_count)..seq_len {
                let g_idx = seq.rows.start + k;
                let local_r = (g_idx - row_range.start) as i32;
                let pos = plan.rows()[g_idx].position as usize;
                let tail_idx = (seq.slot as usize) * crate::kpool_indexer::TAIL_RING_SLOTS
                    + (pos % crate::kpool_indexer::TAIL_RING_SLOTS);
                kpool_tail_srcs.push(local_r);
                kpool_tail_dsts.push(tail_idx as i32);
            }
        }
        let bounded_decode = plan.mode() == CollectiveMode::Decode
            && !rows.is_empty()
            && rows.iter().all(|r| r.causal_len <= crate::serving_batch::DECODE_CONTEXT_BOUND);
        if bounded_decode {
            // Pad decode/verify kpool metadata to fixed per-row extents so CUDA graph capture
            // and replay share one H2D layout and one kernel launch topology regardless of how
            // many 4-token groups complete on a given step.
            while kpool_group_dsts.len() < rows.len() {
                kpool_group_dsts.push(-1);
                kpool_mirror_dsts.push(-1);
                kpool_group_srcs.extend_from_slice(&[0; 4]);
            }
            while kpool_tail_srcs.len() < rows.len() {
                kpool_tail_srcs.push(-1);
                kpool_tail_dsts.push(-1);
            }
        }
        let kpool_page_stride = if bounded_decode {
            // Fixed stride for bounded decode/verify/MTP-only CUDA graph capture and replay:
            // all rows have causal_len <= DECODE_CONTEXT_BOUND so only group pages 0..128 are
            // ever addressed, even if a sequence previously rolled back from > DECODE_CONTEXT_BOUND.
            ((crate::serving_batch::DECODE_CONTEXT_BOUND as usize) / (64 * 4))
                .min(KPOOL_MAX_GROUP_PAGES)
        } else {
            max_group_pages.min(KPOOL_MAX_GROUP_PAGES)
        };
        let mut kpool_seq_pages = Vec::<i32>::with_capacity(sequences.len() * kpool_page_stride);
        for seq in sequences {
            let pages = &self.kpool_alloc.get(u64::from(seq.request_id)).expect("allocated").group_pages;
            for p in 0..kpool_page_stride {
                kpool_seq_pages.push(pages.get(p).copied().unwrap_or(0));
            }
        }
        let kpool_group_counts: Vec<i32> = metadata.causal_lengths().iter().map(|&l| l / 4).collect();
        let kpool_mqa_lens: Vec<i32> = kpool_group_counts.iter().map(|&g| g.max(1)).collect();
        let kpool_num_groups = kpool_group_dsts.len();
        let kpool_num_tail = kpool_tail_srcs.len();

        // For prefill/extend steps with rows > KPOOL_MQA_CHUNK_ROWS (148), prepare a gathered
        // DeepGEMM SM100 Tensor Core FP8 MQA plan (`ops.gather` + `ops.score` in <=4 chunks of 1024
        // instead of 28 serial `mqa_paged` chunks). Bounded decode/verify keeps `mqa_paged` unchanged.
        let mut kpool_gather: Option<KpoolGatherPlan> = None;
        let mut kpool_cu_group_bytes: Option<Vec<u8>> = None;
        let mut kpool_win_starts_bytes: Option<Vec<u8>> = None;
        let mut kpool_win_ends_bytes: Option<Vec<u8>> = None;
        if plan.mode() != CollectiveMode::Decode
            && rows.len() > KPOOL_MQA_CHUNK_ROWS
            && !sequences.is_empty()
            && sequences.len() <= 32
        {
            let mut cu_g = Vec::with_capacity(sequences.len() + 1);
            cu_g.push(0i32);
            let mut max_sg = 0u32;
            for seq in sequences {
                let sg = (plan.rows()[seq.rows.end - 1].causal_len as i32) / 4;
                max_sg = max_sg.max(sg as u32);
                cu_g.push(*cu_g.last().unwrap() + sg);
            }
            let total_g = *cu_g.last().unwrap() as u32;
            if total_g > 0
                && max_sg > 0
                && (total_g as usize) * 128 <= self.work.keys.bytes()
                && kpool_page_stride >= (max_sg as usize).div_ceil(64)
            {
                let seq_of_row = metadata.sequence_of_row();
                let mut win_starts = vec![0i32; rows.len()];
                let mut win_ends = vec![0i32; rows.len()];
                let mut chunks = Vec::new();
                let mut start = 0usize;
                let mut ok = true;
                while start < rows.len() {
                    let mut len = (rows.len() - start).min(1024);
                    let mut chosen: Option<(usize, u32, u32)> = None;
                    for _ in 0..4 {
                        let end = start + len;
                        let mut min_s = i32::MAX;
                        let mut max_e = 0i32;
                        for i in start..end {
                            let base = cu_g[seq_of_row[i] as usize];
                            min_s = min_s.min(base);
                            max_e = max_e.max(base + kpool_group_counts[i]);
                        }
                        let fg = ((min_s.max(0) as usize) & !3)
                            .min((total_g as usize).saturating_sub(1) & !3);
                        let wg = ((max_e.max(0) as usize).saturating_sub(fg))
                            .max(1)
                            .min((total_g as usize) - fg) as u32;
                        let stride = unsafe { (self.ops.score_stride)(wg) };
                        if stride == 0 {
                            ok = false;
                            break;
                        }
                        let padded_rows = (len + 3) / 4 * 4;
                        let bytes = (padded_rows as u64) * u64::from(stride) * 4;
                        if bytes <= self.budget {
                            chosen = Some((fg, wg, stride));
                            break;
                        }
                        let max_fit = ((self.budget / (u64::from(stride) * 4)) as usize) & !3;
                        if max_fit == 0 {
                            ok = false;
                            break;
                        }
                        len = len.min(max_fit);
                    }
                    let Some((fg, wg, stride)) = chosen else {
                        ok = false;
                        break;
                    };
                    let end = start + len;
                    for i in start..end {
                        let base = cu_g[seq_of_row[i] as usize] - fg as i32;
                        win_starts[i] = base;
                        win_ends[i] = base + kpool_group_counts[i];
                    }
                    chunks.push(KpoolGatherChunk {
                        rows: start..end,
                        first_group: fg,
                        window_groups: wg,
                        stride,
                    });
                    start = end;
                }
                if ok && !chunks.is_empty() {
                    let to_b = |v: &[i32]| -> Vec<u8> {
                        v.iter().flat_map(|n| n.to_le_bytes()).collect()
                    };
                    kpool_cu_group_bytes = Some(to_b(&cu_g));
                    kpool_win_starts_bytes = Some(to_b(&win_starts));
                    kpool_win_ends_bytes = Some(to_b(&win_ends));
                    kpool_gather = Some(KpoolGatherPlan {
                        sequences: sequences.len() as u32,
                        total_groups: total_g,
                        max_seq_groups: max_sg,
                        chunks,
                    });
                }
            }
        }

        let zeros = vec![0_u8; rows.len() * 4];
        let status = initial_status();
        let status_dirty = status != [0; 4];
        let mut stage_offset = if stage_slot == 0 { 0 } else { STAGE_BYTES / 2 };
        let w = &mut self.work;
        let cu_key_slice = kpool_cu_group_bytes.as_deref().unwrap_or(slice_le_bytes(metadata.cu_key()));
        let starts_slice = kpool_win_starts_bytes.as_deref().unwrap_or(slice_le_bytes(metadata.window_starts()));
        let ends_slice = kpool_win_ends_bytes.as_deref().unwrap_or(slice_le_bytes(metadata.window_ends()));
        let status_slice: &[u8] = if stage_slot == 0 { status.as_slice() } else { &[] };
        let result = (|| {
            for (target, body) in [
                (&mut w.locations, slice_le_bytes(&locations)),
                (&mut w.positions, slice_le_bytes(&positions)),
                (&mut w.cu_key, cu_key_slice),
                (&mut w.starts, starts_slice),
                (&mut w.ends, ends_slice),
                (&mut w.lengths, slice_le_bytes(metadata.causal_lengths())),
                (&mut w.owners, slice_le_bytes(metadata.token_to_sequence())),
                (&mut w.pages, slice_le_bytes(metadata.page_table_64())),
                (&mut w.sequence_of_row, slice_le_bytes(metadata.sequence_of_row())),
                (&mut w.sequence_pages, slice_le_bytes(metadata.sequence_pages_64())),
                (&mut w.zero, zeros.as_slice()),
                (&mut w.status, status_slice),
                (&mut w.kpool_group_srcs, slice_le_bytes(&kpool_group_srcs)),
                (&mut w.kpool_group_dsts, slice_le_bytes(&kpool_group_dsts)),
                (&mut w.kpool_mirror_dsts, slice_le_bytes(&kpool_mirror_dsts)),
                (&mut w.kpool_tail_srcs, slice_le_bytes(&kpool_tail_srcs)),
                (&mut w.kpool_tail_dsts, slice_le_bytes(&kpool_tail_dsts)),
                (&mut w.kpool_group_counts, slice_le_bytes(&kpool_group_counts)),
                (&mut w.kpool_mqa_lens, slice_le_bytes(&kpool_mqa_lens)),
                (&mut w.kpool_seq_pages, slice_le_bytes(&kpool_seq_pages)),
            ] {
                if body.is_empty() {
                    continue;
                }
                h2d_async(target, 0, body, &w.stage, stage_offset, stream).map_err(error)?;
                stage_offset = (stage_offset + body.len()).next_multiple_of(16);
            }
            Ok(())
        })();
        if let Err(e) = result.and_then(|()| self.mark_staged(stream)) {
            eprintln!("serving-dsa: rank={} begin staging failed before drain: {e}", self.rank);
            // A failed async copy may still leave earlier uploads in flight.
            self.drain(stream);
            self.poisoned = true;
            return Err(e);
        }
        self.active_plan = std::ptr::from_ref(plan) as usize;
        Ok(Step {
            runtime: self,
            stream,
            plan,
            metadata,
            kpool_num_groups,
            kpool_num_tail,
            kpool_page_stride,
            kpool_gather,
            next_layer: 0,
            last_full: None,
            status_dirty,
            finished: false,
        })
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        let stream = Stream::from_raw(self.pointer as Raw);
        if current_device_index() != i32::from(self.rank) || thread::current().id() != self.actor {
            eprintln!("serving-dsa: foreign final owner; aborting with owners live");
            std::process::abort();
        }
        self.drain(&stream);
    }
}

/// Sequential full/shared layer protocol retaining the actual immutable arena plan.
pub struct Step<'r, 'p, 'a, D> {
    runtime: &'r mut Runtime,
    stream: &'p Stream,
    plan: &'p PackedBatch<'a, D>,
    metadata: DsaMetadata<'p, 'a, D>,
    kpool_num_groups: usize,
    kpool_num_tail: usize,
    kpool_page_stride: usize,
    kpool_gather: Option<KpoolGatherPlan>,
    next_layer: usize,
    last_full: Option<usize>,
    status_dirty: bool,
    finished: bool,
}
/// Caller-owned projected BF16 tensors and F32 normalization parameters.
/// Score observer: the chunk's rows, its logits row stride, its key window's first gathered-key
/// column (logits column 0) and the logits.
pub type ScoreObserver<'a> =
    dyn FnMut(std::ops::Range<usize>, u32, u32, &DeviceBuf) -> Result<()> + 'a;

pub struct Projection<'a> {
    pub query: &'a DeviceBuf,
    pub key_and_gates: &'a DeviceBuf,
    pub gamma: &'a DeviceBuf,
    pub beta: &'a DeviceBuf,
}
/// GLM-5.3-Flash Compressed Indexer (`kpool=4`, NoPE, FP32 head weights) inputs for one DSA layer.
pub struct KpoolProjection<'a> {
    pub query: &'a DeviceBuf,
    pub k_norm: &'a DeviceBuf,
    pub weights_f32: &'a DeviceBuf,
    pub compress_gate: &'a DeviceBuf,
    pub compress_ape: &'a DeviceBuf,
}
pub struct Selection<'s> {
    runtime: &'s Runtime,
    rows: usize,
    layer: u16,
    full_layer: u16,
    serial: u64,
}
impl Selection<'_> {
    pub(crate) fn batch_identity(&self) -> usize {
        self.runtime.active_plan
    }
    pub(crate) fn cache_tokens(&self) -> u32 {
        self.runtime.cache_tokens
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn layer(&self) -> u16 {
        self.layer
    }
    pub fn full_layer(&self) -> u16 {
        self.full_layer
    }
    pub fn serial(&self) -> u64 {
        self.serial
    }
    /// # Safety
    /// Submit consumers only on this exact stream, obey actual rows and retain
    /// the runtime. No retained graph or write access is permitted. The next
    /// mutable step call drains all readers before reusing these allocations.
    pub unsafe fn buffers(&self, stream: &Stream) -> Result<(&DeviceBuf, &DeviceBuf, &DeviceBuf)> {
        self.runtime.check(stream)?;
        if self.rows == 0 {
            return Err(error("idle selections have no consumer rows"));
        }
        Ok((
            &self.runtime.work.raw,
            &self.runtime.work.physical,
            &self.runtime.work.lengths,
        ))
    }
}
impl<D: ArenaDevice> Step<'_, '_, '_, D> {
    fn check_layer(&self, layer: u16) -> Result<()> {
        self.runtime.check(self.stream)?;
        if usize::from(layer) != self.next_layer || self.next_layer >= self.runtime.schedule.len() {
            return Err(error("full/shared layer order differs from the checkpoint"));
        }
        Ok(())
    }
    fn selection(&self, layer: u16) -> Selection<'_> {
        Selection {
            runtime: self.runtime,
            rows: self.metadata.causal_lengths().len(),
            layer,
            full_layer: self.last_full.expect("successful full layer") as u16,
            serial: self.runtime.serial,
        }
    }
    pub fn shared(&mut self, layer: u16) -> Result<Selection<'_>> {
        self.check_layer(layer)?;
        if self.runtime.schedule[self.next_layer].is_some() || self.last_full.is_none() {
            return Err(error("shared selection has no same-step full producer"));
        }
        self.next_layer += 1;
        Ok(self.selection(layer))
    }
    pub fn idle(&mut self, layer: u16) -> Result<()> {
        self.check_layer(layer)?;
        if !self.metadata.causal_lengths().is_empty() {
            return Err(error("idle advance has real rows"));
        }
        if self.runtime.schedule[self.next_layer].is_some() {
            self.last_full = Some(self.next_layer);
        }
        self.next_layer += 1;
        Ok(())
    }
    /// Run the real post-projection K/Q, gather, score, exact selection and mapping.
    ///
    /// # Safety
    /// Projection buffers must own initialized, nonaliasing allocations on this
    /// rank, with the exact checkpoint weights and BF16 projection semantics.
    /// Retain them unchanged until every launch of this method has run on the owner
    /// stream; the method returns without waiting for them. This method does not
    /// qualify projections or downstream attention numerics.
    pub unsafe fn full(&mut self, layer: u16, input: Projection<'_>) -> Result<Selection<'_>> {
        unsafe { self.full_observed(layer, input, None) }
    }

    /// Run GLM-5.3-Flash Compressed Indexer (`kpool=4`, NoPE, FP32 head weights, exact Top-512
    /// groups + unconditional 0..3 tail -> 2176 physical KV indices).
    ///
    /// # Safety
    /// Input buffers must be initialized, non-aliasing device buffers on this rank's stream.
    pub unsafe fn full_kpool(
        &mut self,
        layer: u16,
        input: KpoolProjection<'_>,
    ) -> Result<Selection<'_>> {
        self.check_layer(layer)?;
        let index = self.runtime.schedule[self.next_layer]
            .ok_or_else(|| error("checkpoint expects a shared layer"))?;
        let rows = self.metadata.causal_lengths().len();
        if rows == 0 {
            return Err(error("use idle advance for a rank without user rows"));
        }
        if input.query.bytes() < rows * 32 * 128 * 2
            || input.k_norm.bytes() < rows * 128 * 2
            || input.weights_f32.bytes() < rows * 32 * 4
            || input.compress_gate.bytes() < rows * 128 * 2
            || input.compress_ape.bytes() < 4 * 128 * 4
        {
            return Err(error("kpool projection buffers are too short"));
        }
        self.status_dirty = true;
        let prefixes = self.checked_prefixes(index)?;
        let max_length = self
            .metadata
            .causal_lengths()
            .iter()
            .copied()
            .max()
            .unwrap_or(0) as u32;
        let page_table_stride = self.metadata.page_table_stride();
        let num_groups = self.kpool_num_groups;
        let num_tail = self.kpool_num_tail;
        let group_page_stride = self.kpool_page_stride;
        let stream = self.stream;
        let operation = (|| -> Result<()> {
            let r = &mut self.runtime;
            let w = &mut r.work;
            let layer_state = &mut r.layers[index];

            // 1. Always compress completed 4-token groups into the dense 64-group paged cache,
            //    even when max_length <= 2048 so future steps beyond 2048 have full group history.
            if num_groups > 0 {
                glm53f_kernels::glm53f::flash_ops::kpool_compress_indexed_paged(
                    stream,
                    input.k_norm,
                    input.compress_gate,
                    &layer_state.tail_k,
                    &layer_state.tail_gate,
                    input.compress_ape,
                    &w.kpool_group_srcs,
                    &w.kpool_group_dsts,
                    &mut layer_state.cache,
                    Some(&w.kpool_mirror_dsts),
                    Some(&mut layer_state.block_kpool),
                    num_groups,
                )
                .map_err(error)?;
            }
            // 2. Always persist last <=16 tokens per sequence into the circular tail ring.
            if num_tail > 0 {
                glm53f_kernels::glm53f::flash_ops::kpool_save_tail(
                    stream,
                    input.k_norm,
                    input.compress_gate,
                    &w.kpool_tail_srcs,
                    &w.kpool_tail_dsts,
                    &mut layer_state.tail_k,
                    &mut layer_state.tail_gate,
                    num_tail,
                )
                .map_err(error)?;
            }

            let mut phys = DeviceBuf::from_dev_ptr(w.physical.ptr().cast_mut(), rows * TOPK * 4);
            if max_length <= crate::flash_contract::INDEX_TOPK as u32 {
                // Short-sequence fast path: attend all causal tokens [0..seq_len), padded to 2176.
                glm53f_kernels::glm53f::flash_ops::kpool_expand_topk_seq(
                    stream,
                    &w.raw,
                    &w.lengths,
                    &w.sequence_of_row,
                    &w.sequence_pages,
                    page_table_stride,
                    64,
                    &mut phys,
                    rows,
                )
                .map_err(error)?;
                return Ok(());
            }

            // Long-sequence path (>2048 tokens): FWHT-128 Q -> FP8 MQA logits -> exact Top-512 -> expand + tail.
            glm53f_kernels::glm53f::flash_ops::kpool_q_fwht_fp8(
                stream,
                input.query,
                input.weights_f32,
                &mut w.query,
                &mut w.weights,
                rows,
            )
            .map_err(error)?;
            if let Some(gp) = &self.kpool_gather {
                let gather_args = GatherArgs {
                    stream: stream.as_raw(),
                    sequences: gp.sequences,
                    total_keys: gp.total_groups,
                    max_length: gp.max_seq_groups,
                    page_stride: group_page_stride as u32,
                    cache_tokens: r.kpool_total_pages * 64,
                    reserved: 0,
                    cache: buffer(&layer_state.cache),
                    pages: buffer(&w.kpool_seq_pages),
                    cu_key: buffer(&w.cu_key),
                    keys: buffer(&w.keys),
                    scales: buffer(&w.scales),
                };
                let status = unsafe { (r.ops.gather)(&gather_args) };
                if status != 0 {
                    return Err(error(format!("kpool prefill gather returned {status}")));
                }
                for chunk in &gp.chunks {
                    let chunk_len = chunk.rows.len();
                    let score_args = ScoreArgs {
                        stream: stream.as_raw(),
                        rows: chunk_len as u32,
                        key_tokens: chunk.window_groups,
                        budget: r.budget,
                        query: slice(&w.query, chunk.rows.start * 32 * 128),
                        keys: slice(&w.keys, chunk.first_group * 128),
                        scales: slice(&w.scales, chunk.first_group * 4),
                        weights: slice(&w.weights, chunk.rows.start * 32 * 4),
                        starts: slice(&w.starts, chunk.rows.start * 4),
                        ends: slice(&w.ends, chunk.rows.start * 4),
                        schedule: buffer(&w.schedule),
                        logits: buffer(&w.logits),
                    };
                    let status = unsafe { (r.ops.score)(&score_args) };
                    if status != 0 {
                        return Err(error(format!("kpool prefill DeepGEMM MQA score returned {status}")));
                    }
                    let gc_slice = DeviceBuf::from_dev_ptr(
                        w.kpool_group_counts.ptr_at(chunk.rows.start * 4).cast_mut(),
                        chunk_len * 4,
                    );
                    let starts_slice = DeviceBuf::from_dev_ptr(
                        w.starts.ptr_at(chunk.rows.start * 4).cast_mut(),
                        chunk_len * 4,
                    );
                    let mut raw_slice = DeviceBuf::from_dev_ptr(
                        w.raw.ptr_at(chunk.rows.start * 512 * 4).cast_mut(),
                        chunk_len * 512 * 4,
                    );
                    glm53f_kernels::glm53f::flash_ops::kpool_select_top512_offset(
                        stream,
                        &w.logits,
                        &gc_slice,
                        &starts_slice,
                        chunk.stride as usize,
                        &mut raw_slice,
                        chunk_len,
                    )
                    .map_err(error)?;
                }
            } else {
                let paged_ops = r
                    .paged
                    .as_ref()
                    .ok_or_else(|| error("kpool long-context scoring requires libmqa_paged.so"))?;
                let max_groups = if self.plan.mode() == CollectiveMode::Decode
                    && max_length <= crate::serving_batch::DECODE_CONTEXT_BOUND
                {
                    (crate::serving_batch::DECODE_CONTEXT_BOUND / 4).max(1)
                } else {
                    (max_length / 4).max(1)
                };
                let stride = unsafe { (paged_ops.stride)(max_groups) };
                if stride == 0 {
                    return Err(error("mqa_paged logits stride is zero"));
                }
                let chunk_cap = KPOOL_MQA_CHUNK_ROWS.min(((r.budget as usize) / (stride as usize * 4)).max(1));
                let mut start = 0usize;
                while start < rows {
                    let chunk_len = (rows - start).min(chunk_cap);
                    let row_to_seq_slice = DeviceBuf::from_dev_ptr(
                        w.sequence_of_row.ptr_at(start * 4).cast_mut(),
                        chunk_len * 4,
                    );
                    glm53f_kernels::glm53f::flash_ops::kpool_gather_row_pages(
                        stream,
                        &w.kpool_seq_pages,
                        &row_to_seq_slice,
                        &mut w.kpool_chunk_pages,
                        chunk_len,
                        group_page_stride,
                    )
                    .map_err(error)?;
                    let paged_args = PagedArgs {
                        stream: stream.as_raw(),
                        rows: chunk_len as u32,
                        max_context: max_groups,
                        page_stride: group_page_stride as u32,
                        cache_pages: r.kpool_total_pages,
                        budget: r.budget,
                        query: slice(&w.query, start * 32 * 128),
                        weights: slice(&w.weights, start * 32 * 4),
                        context_lens: slice(&w.kpool_mqa_lens, start * 4),
                        pages: buffer(&w.kpool_chunk_pages),
                        cache: buffer(&layer_state.cache),
                        schedule: buffer(&w.paged_schedule),
                        logits: buffer(&w.logits),
                    };
                    let status = unsafe { (paged_ops.score)(&paged_args) };
                    if status != 0 {
                        return Err(error(format!("kpool paged FP8 MQA score returned {status}")));
                    }
                    let gc_slice = DeviceBuf::from_dev_ptr(
                        w.kpool_group_counts.ptr_at(start * 4).cast_mut(),
                        chunk_len * 4,
                    );
                    let mut raw_slice = DeviceBuf::from_dev_ptr(
                        w.raw.ptr_at(start * 512 * 4).cast_mut(),
                        chunk_len * 512 * 4,
                    );
                    glm53f_kernels::glm53f::flash_ops::kpool_select_top512(
                        stream,
                        &w.logits,
                        &gc_slice,
                        stride as usize,
                        &mut raw_slice,
                        chunk_len,
                    )
                    .map_err(error)?;
                    start += chunk_len;
                }
            }
            glm53f_kernels::glm53f::flash_ops::kpool_expand_topk_seq(
                stream,
                &w.raw,
                &w.lengths,
                &w.sequence_of_row,
                &w.sequence_pages,
                page_table_stride,
                64,
                &mut phys,
                rows,
            )
            .map_err(error)?;
            Ok(())
        })();
        if let Err(e) = operation {
            self.runtime.poisoned = true;
            return Err(e);
        }
        for (slot, prefix, end, speculative) in prefixes {
            self.runtime.layers[index]
                .ledger
                .commit_speculative(slot, prefix, end, speculative);
        }
        self.last_full = Some(self.next_layer);
        self.next_layer += 1;
        Ok(self.selection(layer))
    }

    /// The same eager operation with optional read-only qualification observation.
    /// An observer forces completion before reading each full physical score chunk.
    ///
    /// # Safety
    /// Obey `full`'s allocation contract. The observer must not write, retain
    /// buffers, change CUDA state or enqueue asynchronous consumers.
    pub unsafe fn full_observed(
        &mut self,
        layer: u16,
        input: Projection<'_>,
        mut observer: Option<&mut ScoreObserver<'_>>,
    ) -> Result<Selection<'_>> {
        self.check_layer(layer)?;
        let index = self.runtime.schedule[self.next_layer]
            .ok_or_else(|| error("checkpoint expects a shared layer"))?;
        let rows = self.metadata.causal_lengths().len();
        if rows == 0 {
            return Err(error("use idle advance for a rank without user rows"));
        }
        if input.query.bytes() < rows * 32 * 128 * 2
            || input.key_and_gates.bytes() < rows * 160 * 2
            || input.gamma.bytes() < 128 * 4
            || input.beta.bytes() < 128 * 4
        {
            return Err(error("projection or normalization buffers are too short"));
        }
        self.status_dirty = true;
        let prefixes = self.checked_prefixes(index)?;
        let rank = usize::from(self.runtime.rank);
        let sequences = &self.plan.sequences()[self.plan.rank_sequences()[rank].clone()];
        let r = &self.runtime;
        let w = &r.work;
        let stream = self.stream.as_raw();
        let rope = buffer(unsafe { r.rope.device_table(self.stream)? });
        let k = KArgs {
            stream,
            rows: rows as u32,
            context: r.rope.positions(),
            cache_tokens: r.cache_tokens,
            reserved: 0,
            projection: buffer(input.key_and_gates),
            cache: buffer(&r.layers[index].cache),
            locations: buffer(&w.locations),
            positions: buffer(&w.positions),
            gamma: buffer(input.gamma),
            beta: buffer(input.beta),
            rope,
        };
        let q = QArgs {
            stream,
            rows: rows as u32,
            context: r.rope.positions(),
            query: buffer(input.query),
            gates: slice(input.key_and_gates, 128 * 2),
            positions: buffer(&w.positions),
            rope,
            query_fp8: buffer(&w.query),
            weights_f32: buffer(&w.weights),
        };
        let keys = *self.metadata.cu_key().last().expect("initial key offset") as u32;
        // Scored units: the sequences of an extend epoch, the rows of a decode epoch.
        let units = (self.metadata.cu_key().len() - 1) as u32;
        let max_length = self
            .metadata
            .cu_key()
            .windows(2)
            .map(|a| (a[1] - a[0]) as u32)
            .max()
            .expect("active sequence");
        let gather = GatherArgs {
            stream,
            sequences: units,
            total_keys: keys,
            max_length,
            page_stride: self.metadata.page_table_stride() as u32,
            cache_tokens: r.cache_tokens,
            reserved: 0,
            cache: buffer(&r.layers[index].cache),
            pages: buffer(&w.pages),
            cu_key: buffer(&w.cu_key),
            keys: buffer(&w.keys),
            scales: buffer(&w.scales),
        };
        // When every sequence has exactly one row and that row sees its whole history
        // (a decode step), score straight from the paged cache without gathering keys.
        let paged = match (&r.paged, observer.is_none()) {
            (Some(ops), true) => {
                let cu = self.metadata.cu_key();
                let m = &self.metadata;
                let one_row_each = rows == units as usize
                    && cu.len() == rows + 1
                    && (0..rows).all(|i| {
                        m.token_to_sequence()[i] == i as i32
                            && m.row_starts()[i] == cu[i]
                            && m.row_ends()[i] == cu[i + 1]
                            && m.causal_lengths()[i] == cu[i + 1] - cu[i]
                    });
                let context = decode_context(self.plan.mode(), max_length);
                let stride = unsafe { (ops.stride)(context) };
                let bytes = rows as u64 * u64::from(stride) * 4;
                if one_row_each && stride != 0 && bytes <= r.budget {
                    Some(PagedArgs {
                        stream,
                        rows: rows as u32,
                        max_context: context,
                        page_stride: self.metadata.page_table_stride() as u32,
                        cache_pages: r.cache_tokens / 64,
                        budget: r.budget,
                        query: buffer(&w.query),
                        weights: buffer(&w.weights),
                        context_lens: buffer(&w.lengths),
                        pages: buffer(&w.pages),
                        cache: buffer(&r.layers[index].cache),
                        schedule: buffer(&w.paged_schedule),
                        logits: buffer(&w.logits),
                    })
                } else if self.plan.mode() == CollectiveMode::Decode {
                    // A decode plan always has this shape; anything else is a planning bug,
                    // not a reason to fall back silently.
                    return Err(error("decode step without one full-history row per sequence"));
                } else {
                    None
                }
            }
            _ => None,
        };
        let operation = (|| -> Result<()> {
            if max_length <= crate::flash_contract::INDEX_TOPK as u32 && observer.is_none() {
                // GLM-5.3-Flash kpool=4 short-sequence exact path (seq_len <= 2048):
                // attend all causal tokens [0..seq_len) padded to INDEX_TOPK_BUF (2176) with -1.
                let mut phys = DeviceBuf::from_dev_ptr(w.physical.ptr().cast_mut(), rows * TOPK * 4);
                glm53f_kernels::glm53f::flash_ops::kpool_expand_topk_seq(
                    self.stream,
                    &w.raw,
                    &w.lengths,
                    &w.sequence_of_row,
                    &w.sequence_pages,
                    self.metadata.page_table_stride(),
                    64,
                    &mut phys,
                    rows,
                )
                .map_err(error)?;
                return Ok(());
            }
            let call = |status: i32, label: &str| {
                if status == 0 {
                    Ok(())
                } else {
                    Err(error(format!("{label} returned {status}")))
                }
            };
            call(unsafe { (r.ops.k)(&k) }, "K store")?;
            call(unsafe { (r.ops.q)(&q) }, "Q quantization")?;
            if let (Some(args), Some(ops)) = (&paged, &r.paged) {
                call(unsafe { (ops.score)(args) }, "paged FP8 decode score")?;
                let select = SelectArgs {
                    stream,
                    rows: rows as u32,
                    key_tokens: args.max_context,
                    score_stride: unsafe { (ops.stride)(args.max_context) },
                    // Selection maps each row to its request's pages (a verify
                    // request's two rows share them).
                    sequences: sequences.len() as u32,
                    page_stride: self.metadata.page_table_stride() as u32,
                    cache_tokens: r.cache_tokens,
                    scores: buffer(&w.logits),
                    lengths: buffer(&w.lengths),
                    starts: buffer(&w.zero),
                    zero: buffer(&w.zero),
                    row_to_sequence: buffer(&w.sequence_of_row),
                    pages: buffer(&w.sequence_pages),
                    raw: buffer(&w.raw),
                    physical: buffer(&w.physical),
                    status: buffer(&w.status),
                };
                return call(
                    unsafe { (r.ops.select)(&select) },
                    "deterministic exact selection",
                );
            }
            let keys = *self.metadata.cu_key().last().expect("initial key offset");
            if keys < 0 || (keys as u64) * 128 > w.keys.bytes() as u64 {
                return Err(error("gathered keys exceed the real pool extent"));
            }
            call(
                unsafe { (r.ops.gather)(&gather) },
                "same-stream historical K gather",
            )?;
            let m = &self.metadata;
            let windows = m.logits_keys().iter().zip(m.logits_strides());
            for (chunk, (window, &stride)) in m.logits_chunks().iter().zip(windows) {
                // The chunk's own key window: keys and scales from its first column on, and
                // row bounds (uploaded) relative to it.
                let first_key = window.start as usize;
                let window_keys = (window.end - window.start) as u32;
                let score = ScoreArgs {
                    stream,
                    rows: chunk.len() as u32,
                    key_tokens: window_keys,
                    budget: r.budget,
                    query: slice(&w.query, chunk.start * 32 * 128),
                    keys: slice(&w.keys, first_key * 128),
                    scales: slice(&w.scales, first_key * 4),
                    weights: slice(&w.weights, chunk.start * 32 * 4),
                    starts: slice(&w.starts, chunk.start * 4),
                    ends: slice(&w.ends, chunk.start * 4),
                    schedule: buffer(&w.schedule),
                    logits: buffer(&w.logits),
                };
                call(
                    unsafe { (r.ops.score)(&score) },
                    "ordinary FP8 historical score",
                )?;
                if let Some(observe) = observer.as_mut() {
                    r.drain(self.stream);
                    observe(chunk.clone(), stride, window.start as u32, &w.logits)?;
                }
                let select = SelectArgs {
                    stream,
                    rows: chunk.len() as u32,
                    key_tokens: window_keys,
                    score_stride: stride,
                    sequences: sequences.len() as u32,
                    page_stride: self.metadata.page_table_stride() as u32,
                    cache_tokens: r.cache_tokens,
                    scores: buffer(&w.logits),
                    lengths: slice(&w.lengths, chunk.start * 4),
                    starts: slice(&w.starts, chunk.start * 4),
                    zero: slice(&w.zero, chunk.start * 4),
                    row_to_sequence: slice(&w.sequence_of_row, chunk.start * 4),
                    pages: buffer(&w.sequence_pages),
                    raw: slice(&w.raw, chunk.start * TOPK * 4),
                    physical: slice(&w.physical, chunk.start * TOPK * 4),
                    status: buffer(&w.status),
                };
                call(
                    unsafe { (r.ops.select)(&select) },
                    "deterministic exact selection",
                )?;
            }
            Ok(())
        })();
        if let Err(e) = operation {
            self.runtime.poisoned = true;
            return Err(e);
        }
        // The physical mapping status word is sticky for the whole step; `finish` reads it
        // once after the final drain and fails the step (poisoning the runtime) if set.
        for (slot, prefix, end, speculative) in prefixes {
            self.runtime.layers[index]
                .ledger
                .commit_speculative(slot, prefix, end, speculative);
        }
        self.last_full = Some(self.next_layer);
        self.next_layer += 1;
        Ok(self.selection(layer))
    }
    /// Every local sequence's ledger prefix for the full layer `index`, checked.
    fn checked_prefixes(&self, index: usize) -> Result<Vec<(u32, Prefix, u32, u32)>> {
        let rank = usize::from(self.runtime.rank);
        let sequences = &self.plan.sequences()[self.plan.rank_sequences()[rank].clone()];
        let mut prefixes = Vec::new();
        for sequence in sequences {
            let live = self
                .plan
                .arena(rank)?
                .pool()
                .owned(sequence.slot)
                .ok_or_else(|| error("missing live request slot"))?;
            let incoming = Prefix {
                request: sequence.request_id,
                epoch: sequence.epoch,
                blocks: live.blocks.clone(),
                length: sequence.prefix_len,
            };
            self.runtime.layers[index]
                .ledger
                .check(sequence.slot, &incoming)?;
            let end = self.plan.rows()[sequence.rows.end - 1].causal_len;
            let speculative = sequence.speculative_rows();
            prefixes.push((sequence.slot, incoming, end, speculative));
        }
        Ok(prefixes)
    }
    /// The host side of [`Self::full`] / [`Self::shared`] for a replayed verify-graph step:
    /// the same layer order, full-layer ledger check and commit and producer bookkeeping,
    /// with the device work already in the graph.
    pub fn settle_layer(&mut self, layer: u16) -> Result<()> {
        self.check_layer(layer)?;
        // A rank without rows advances as `idle` does.
        if self.metadata.causal_lengths().is_empty() {
            if self.runtime.schedule[self.next_layer].is_some() {
                self.last_full = Some(self.next_layer);
            }
            self.next_layer += 1;
            return Ok(());
        }
        match self.runtime.schedule[self.next_layer] {
            Some(index) => {
                for (slot, prefix, end, speculative) in self.checked_prefixes(index)? {
                    self.runtime.layers[index]
                        .ledger
                        .commit_speculative(slot, prefix, end, speculative);
                }
                self.last_full = Some(self.next_layer);
            }
            None if self.last_full.is_none() => {
                return Err(error("shared selection has no same-step full producer"));
            }
            None => {}
        }
        self.next_layer += 1;
        Ok(())
    }
    /// Record the staged-upload event after a verify-graph launch, as in the main cache.
    pub fn mark_replayed(&mut self) -> Result<()> {
        self.runtime.mark_staged(self.stream)
    }
    pub fn finish(mut self) -> Result<()> {
        if self.next_layer != self.runtime.schedule.len() {
            return Err(error("incomplete DSA full/shared step"));
        }
        self.runtime.drain(self.stream);
        self.finished = true;
        self.check_status()
    }
    /// Finish after the caller has already synchronized `self.stream` (skips duplicate sync,
    /// and skips reading `work.status` on `full_kpool` steps that never touch `work.status`).
    pub fn finish_drained(mut self) -> Result<()> {
        if self.next_layer != self.runtime.schedule.len() {
            return Err(error("incomplete DSA full/shared step"));
        }
        self.finished = true;
        self.check_status()
    }
    /// Complete an intermediate pass in a chained MTP graph without synchronizing; the
    /// final pass checks sticky `status` after the single stream drain.
    pub fn finish_chained(mut self) -> Result<()> {
        if self.next_layer != self.runtime.schedule.len() {
            return Err(error("incomplete DSA full/shared step"));
        }
        self.finished = true;
        Ok(())
    }
    fn check_status(&mut self) -> Result<()> {
        if !self.status_dirty {
            return Ok(());
        }
        let mut status = [0_u8; 4];
        if let Err(e) = self.runtime.work.status.read(0, &mut status) {
            self.runtime.poisoned = true;
            return Err(error(e));
        }
        if status != [0; 4] {
            self.runtime.poisoned = true;
            return Err(error("sticky physical mapping status is nonzero in this step"));
        }
        Ok(())
    }
}
impl<D> Drop for Step<'_, '_, '_, D> {
    fn drop(&mut self) {
        if !self.finished {
            self.runtime.drain(self.stream);
        }
        if self.next_layer != self.runtime.schedule.len() {
            self.runtime.poisoned = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sealed_c_layouts_match_the_leaf_headers() {
        assert_eq!(std::mem::size_of::<Buffer>(), 16);
        assert_eq!(std::mem::size_of::<KArgs>(), 136);
        assert_eq!(std::mem::size_of::<QArgs>(), 112);
        assert_eq!(std::mem::size_of::<GatherArgs>(), 112);
        assert_eq!(std::mem::size_of::<ScoreArgs>(), 152);
        assert_eq!(std::mem::size_of::<SelectArgs>(), 176);
        assert_eq!(std::mem::size_of::<PagedArgs>(), 144);
        assert_eq!(std::mem::offset_of!(PagedArgs, query), 32);
        assert_eq!(std::mem::offset_of!(SelectArgs, scores), 32);
        assert_eq!(std::mem::offset_of!(KArgs, projection), 24);
        assert_eq!(std::mem::offset_of!(ScoreArgs, query), 24);
    }
    #[test]
    fn a_new_generation_may_start_only_at_an_adopted_cache_prefix() {
        let mut ledger = Ledger::default();
        // Generation 1 of slot 0 ran and committed 300 tokens.
        let old = Prefix { request: 4, epoch: 1, blocks: vec![1, 2, 3], length: 0 };
        ledger.check(0, &old).unwrap();
        ledger.commit(0, old.clone(), 300);
        // Generation 2 without an adopted prefix: only a start at 0 is accepted.
        let fresh = |length| Prefix { request: 9, epoch: 2, blocks: vec![5, 6, 7], length };
        assert!(ledger.check(0, &fresh(0)).is_ok());
        assert!(ledger.check(0, &fresh(256)).is_err());
        // Adopting 256 cache-proven tokens: the first step resumes exactly there.
        ledger.adopt(0, fresh(256)).unwrap();
        assert!(ledger.check(0, &fresh(256)).is_ok());
        for other in [0, 128, 255, 257, 300] {
            assert!(ledger.check(0, &fresh(other)).is_err(), "start {other}");
        }
        // Refusals: an old generation, a partial page, a prefix covering the whole table.
        assert!(ledger.adopt(0, Prefix { epoch: 2, ..fresh(128) }).is_err());
        assert!(ledger.adopt(1, Prefix { request: 9, epoch: 1, blocks: vec![5, 6], length: 100 }).is_err());
        assert!(ledger.adopt(1, Prefix { request: 9, epoch: 1, blocks: vec![5, 6], length: 256 }).is_err());
        assert!(ledger.adopt(1, Prefix { request: 9, epoch: 1, blocks: vec![5, 6], length: 128 }).is_ok());
    }
    #[test]
    fn a_speculative_verify_row_may_be_rolled_back_by_exactly_one_position() {
        let mut ledger = Ledger::default();
        let p = Prefix {
            request: 8,
            epoch: 1,
            blocks: vec![3, 7],
            length: 0,
        };
        ledger.check(0, &p).unwrap();
        // A verify step wrote rows 200 and 201; the draft row 201 is speculative.
        ledger.commit_speculative(0, p.clone(), 202, 1);
        for (length, ok) in [(200, false), (201, true), (202, true), (203, false)] {
            let next = Prefix { length, ..p.clone() };
            assert_eq!(ledger.check(0, &next).is_ok(), ok, "length {length}");
        }
        // A plain commit restores the exact-continuity rule.
        ledger.commit(0, p.clone(), 202);
        assert!(ledger.check(0, &Prefix { length: 201, ..p.clone() }).is_err());
        ledger.check(0, &Prefix { length: 202, ..p }).unwrap();
    }
    #[test]
    fn prefix_requires_successful_contiguous_same_generation_history() {
        let mut ledger = Ledger::default();
        let p = Prefix {
            request: 8,
            epoch: 1,
            blocks: vec![3, 7],
            length: 0,
        };
        ledger.check(0, &p).unwrap();
        let mut missing = p.clone();
        missing.length = 1;
        assert!(ledger.check(0, &missing).is_err());
        ledger.commit(0, p.clone(), 128);
        assert!(ledger.check(0, &p).is_err());
        let mut next = p.clone();
        next.length = 128;
        ledger.check(0, &next).unwrap();
        next.blocks.push(9);
        ledger.check(0, &next).unwrap();
        next.blocks.swap(0, 1);
        assert!(ledger.check(0, &next).is_err());
        next = p.clone();
        next.length = 128;
        next.request = 16;
        assert!(ledger.check(0, &next).is_err());
        next = p.clone();
        next.epoch = 2;
        ledger.check(0, &next).unwrap();
        next.length = 128;
        assert!(ledger.check(0, &next).is_err());
        next = p.clone();
        next.epoch = 0;
        assert!(ledger.check(0, &next).is_err());
    }
    #[test]
    fn stub_refuses_runtime_before_any_asset_or_gpu_access() {
        if !glm53f_kernels::is_stub_build() {
            return;
        }
        let library = || Library {
            directory: PathBuf::from("/unopened"),
            bytes: 1,
            fnv1a64: crate::forward_device::fnv1a64_bytes(b"x"),
        };
        let assets = Assets {
            qk: library(),
            score: library(),
            exact: library(),
            paged: Some(library()),
        };
        let result = unsafe {
            Runtime::open(
                assets,
                Path::new("/unopened"),
                Path::new("/unopened"),
                Arc::new(Mutex::new(Stream::from_raw(std::ptr::null_mut()))),
                0,
                128,
                1 << 20,
            )
        };
        assert!(result.is_err());
    }
}

#[doc(hidden)]
pub mod qualification;
