//! Native eager DSA chain over real packed request pages and exact upstream leaves.
//! Projection and MLA attention remain caller-owned and need independent qualification.
use crate::config::Hy4fConfig;
use crate::cp_plan::CP_MAX_SEQUENCES;
use crate::dsa_groups;
use crate::forward_device::sync_kernel_writes;
use crate::r4_qualified_library::{Identity, Module};
use crate::rank_arena::ArenaDevice;
use crate::serving_batch::{decode_context, DsaMetadata, PackedBatch};
use crate::serving_rope::{FullCache, RopeSource};
use crate::{Error, Result};
use hy4f_kernels::host::{current_device_index, h2d_async, DeviceBuf, Event, Stream};
use hy4f_kernels::CaptureGuard;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

type Raw = *mut c_void;
const MAX_ROWS: usize = crate::serving_batch::MAX_STEP_ROWS;
pub(crate) const MAX_DSA_SEQUENCES_PER_STEP: usize = 32;
/// Request sequences a rank holds at most in one step: a pooled prefill step may hold more than
/// one call takes, and runs its gather and selection per group (`dsa_groups`).
const MAX_STEP_SEQUENCES: usize = CP_MAX_SEQUENCES;
/// Scored units per step: a decode epoch scores each row as its own sequence, and a
/// decode-mode step has at most `MAX_DECODE_ROWS` rows (a bonus row and three draft rows for
/// 32 requests). An extend epoch scores a request's rows as one sequence.
const MAX_DSA_UNITS_PER_STEP: usize = crate::serving_batch::MAX_DECODE_ROWS;
const _: () = assert!(MAX_DSA_UNITS_PER_STEP >= 4 * MAX_DSA_SEQUENCES_PER_STEP);
const TOPK: usize = 2048;
/// Metadata staging: two page tables (scored units and request sequences) at most.
const STAGE_BYTES: usize = 8 << 20;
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
#[derive(Clone, Copy)]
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
#[derive(Clone, Copy)]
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
/// `Hy4fMqaPaged` in `native/capacity/mqa_paged.h`.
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
    select: Select,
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
    /// Per-DSA-layer circular tail ring (`[MAX_ACTIVE_PER_RANK + MAX_STEP_SEQUENCES, 16, 128]` BF16)
    /// holding normalized token keys for incomplete 4-token groups across steps & DFly2 rollbacks.
    tail_ring: DeviceBuf,
    ledger: Ledger,
}
const INDEXPOOL_PAGE_BYTES: usize = 32 * 128 + 32 * 4; // 4224 B per 128-token arena page (33 B/tok)
const INDEXPOOL_RING_SLOTS: usize = crate::serving_batch::MAX_ACTIVE_PER_RANK as usize + MAX_STEP_SEQUENCES;
const INDEXPOOL_CHUNK_MAX_ROWS: usize = 148;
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
    /// A step of more than one sequence group: each group's key offsets rebased to its first
    /// sequence, and each row's sequence within its group (`dsa_groups`). Unused otherwise.
    grouped_cu_key: DeviceBuf,
    grouped_sequence_of_row: DeviceBuf,
    pages: DeviceBuf,
    query: DeviceBuf,
    weights: DeviceBuf,
    /// Hy4f IndexPool scratch buffers.
    norm_tk: DeviceBuf,
    rope_pos_i32: DeviceBuf,
    seq_pos_i32: DeviceBuf,
    score_groups_i32: DeviceBuf,
    group_src_idx: DeviceBuf,
    group_first_pos: DeviceBuf,
    group_dst_slots: DeviceBuf,
    tail_src_rows: DeviceBuf,
    tail_dst_slots: DeviceBuf,
    seq_arena_pages: DeviceBuf,
    chunk_row_pages: DeviceBuf,
    logits: DeviceBuf,
    raw: DeviceBuf,
    physical: DeviceBuf,
    status: DeviceBuf,
    paged_schedule: DeviceBuf,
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
    /// The allocation's last slots kept for a pooled prefill's foreign rows, outside the arena
    /// (0 when pooling is off: the allocation is then exactly the arena's).
    scratch_tokens: u32,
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
    /// Device base address of every indexer layer's page32 rows (128-token arena page `p` at
    /// `base + p * 4224`: 32x128 FP8 pooled keys + 32 F32 scales = 33 B/token), so the L2/L3
    /// host tier copies whole arena pages identically to MLA KV.
    pub fn layer_bases(&self) -> (Vec<u64>, u32) {
        (self.layers.iter().map(|layer| layer.cache.ptr() as u64).collect(), 33)
    }
    /// Prefix cache: every layer's ledger adopts `length` cache-proven tokens as the start
    /// of `slot`'s new generation (see `Ledger::adopt`). Host bookkeeping only.
    pub fn adopt_prefix(&mut self, slot: u32, request: u32, epoch: u32, blocks: &[u32], length: u32) -> Result<()> {
        for layer in &mut self.layers {
            layer.ledger.adopt(slot, Prefix { request, epoch, blocks: blocks.to_vec(), length })?;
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
        if hy4f_kernels::is_stub_build() {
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
        // The Hy4f model contract: every listed item (expected and actual named), then the sha.
        let cfg = crate::hy4f_contract::check_config_bytes(&bytes)?;
        let raw: serde_json::Value = serde_json::from_slice(&bytes).map_err(error)?;
        for name in ["index_init_tokens", "index_local_tokens"] {
            if !raw[name].is_null() && raw[name].as_u64() != Some(0) {
                return Err(error("forced index token masking is outside this profile"));
            }
        }
        let mut schedule = Vec::with_capacity(crate::hy4f_contract::LAYERS as usize);
        let mut count = 0usize;
        for l in 0..crate::hy4f_contract::LAYERS as usize {
            if crate::hy4f_contract::is_dsa_layer(l) {
                schedule.push(Some(count));
                count += 1;
            } else {
                schedule.push(None);
            }
        }
        let _ = (&cfg, mtp);
        if schedule.len() != crate::hy4f_contract::LAYERS as usize
            || count != crate::hy4f_contract::FULL_LAYERS.len()
        {
            return Err(error("expected 12 DSA layers in 42-layer Hy4f schedule"));
        }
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
            (&modules[0], b"hy4f_capacity_dsa_k_preload\0".as_slice()),
            (&modules[0], b"hy4f_capacity_dsa_q_preload\0".as_slice()),
            (&modules[1], b"hy4f_capacity_mqa_preload\0".as_slice()),
            (&modules[2], b"hy4f_capacity_gather_preload\0".as_slice()),
            (
                &modules[2],
                b"hy4f_capacity_exact_select_preload\0".as_slice(),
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
                k: std::mem::transmute::<Raw, K>(modules[0].symbol(b"hy4f_capacity_dsa_k\0")?),
                q: std::mem::transmute::<Raw, Q>(modules[0].symbol(b"hy4f_capacity_dsa_q\0")?),
                gather: std::mem::transmute::<Raw, Gather>(
                    modules[2].symbol(b"hy4f_capacity_dsa_gather\0")?,
                ),
                score: std::mem::transmute::<Raw, Score>(
                    modules[1].symbol(b"hy4f_capacity_mqa_score\0")?,
                ),
                select: std::mem::transmute::<Raw, Select>(
                    modules[2].symbol(b"hy4f_capacity_dsa_select_exact\0")?,
                ),
            }
        };
        let paged = match &assets.paged {
            None => None,
            Some(library) => {
                let module = module(library, "libmqa_paged.so")?;
                let preload = unsafe {
                    std::mem::transmute::<Raw, Preload>(
                        module.symbol(b"hy4f_capacity_mqa_paged_preload\0")?,
                    )
                };
                let status = unsafe { preload(i32::from(rank)) };
                if status != 0 {
                    return Err(error(format!("cold paged scorer preload returned {status}")));
                }
                Some(unsafe {
                    PagedOps {
                        score: std::mem::transmute::<Raw, Paged>(
                            module.symbol(b"hy4f_capacity_mqa_paged\0")?,
                        ),
                        stride: std::mem::transmute::<Raw, PagedStride>(
                            module.symbol(b"hy4f_capacity_mqa_paged_logits_stride\0")?,
                        ),
                        _module: module,
                    }
                })
            }
        };
        let arena_pages = (cache_tokens as usize) / 128;
        let layers = (0..count)
            .map(|_| {
                Ok(Layer {
                    cache: alloc(arena_pages * INDEXPOOL_PAGE_BYTES)?,
                    tail_ring: alloc(INDEXPOOL_RING_SLOTS * 16 * 128 * 2)?,
                    ledger: Ledger::default(),
                })
            })
            .collect::<Result<_>>()?;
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
            sequence_pages: alloc(MAX_STEP_SEQUENCES * 16384 * 4)?,
            grouped_cu_key: alloc((MAX_STEP_SEQUENCES + 1 + dsa_groups::groups(MAX_STEP_SEQUENCES).len()) * 4)?,
            grouped_sequence_of_row: alloc(MAX_ROWS * 4)?,
            pages: alloc(MAX_DSA_UNITS_PER_STEP * 16384 * 4)?,
            query: alloc(MAX_ROWS * 32 * 128)?,
            weights: alloc(MAX_ROWS * 32 * 4)?,
            norm_tk: alloc(MAX_ROWS * 128 * 2)?,
            rope_pos_i32: alloc(MAX_ROWS * 4)?,
            seq_pos_i32: alloc(MAX_ROWS * 4)?,
            score_groups_i32: alloc(MAX_ROWS * 4)?,
            group_src_idx: alloc(MAX_ROWS * 4 * 4)?,
            group_first_pos: alloc(MAX_ROWS * 4)?,
            group_dst_slots: alloc(MAX_ROWS * 4)?,
            tail_src_rows: alloc(MAX_STEP_SEQUENCES * 16 * 4)?,
            tail_dst_slots: alloc(MAX_STEP_SEQUENCES * 16 * 4)?,
            seq_arena_pages: alloc(MAX_STEP_SEQUENCES * 8192 * 4)?,
            chunk_row_pages: alloc(INDEXPOOL_CHUNK_MAX_ROWS * 8192 * 4)?,
            logits: alloc(budget as usize)?,
            raw: alloc(MAX_ROWS * TOPK * 4)?,
            physical: alloc(MAX_ROWS * TOPK * 4)?,
            status: alloc(4)?,
            paged_schedule: alloc(PAGED_SCHEDULE_BYTES)?,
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
            scratch_tokens: 0,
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
    /// Keeps the allocation's last `tokens` slots as the scratch region of a pooled prefill: the
    /// arena then has the slots before them. Only before the first step; never called with
    /// pooling off.
    pub(crate) fn set_scratch_tokens(&mut self, tokens: u32) -> Result<()> {
        if self.arena_identity.is_some() || !crate::cp_plan::scratch_fits(tokens, self.cache_tokens) {
            return Err(error("the indexer cache's scratch region is refused"));
        }
        self.scratch_tokens = tokens;
        Ok(())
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
            if self.staged.sync().is_err() {
                eprintln!("serving-dsa: unknown staged upload completion; aborting with all owners live");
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
        let last = self.schedule.len()
            .checked_sub(1)
            .filter(|&last| last > 0)
            .ok_or_else(|| error("a last-layer step needs more than one layer"))?;
        let mut step = unsafe { self.begin(stream, plan)? };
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
        unsafe { self.begin_with_graph_pad(stream, plan, None) }
    }

    /// [`Self::begin`] with optional fixed CUDA-graph padding for Mega MoE decode graphs:
    /// pads IndexPool group/tail arrays with `-1` sentinels and fixes `kv_page_stride`,
    /// `arena_page_stride`, and `score_bucket` so every replayed step has identical device
    /// kernel topology and launch parameters.
    ///
    /// # Safety
    /// As [`Self::begin`].
    pub unsafe fn begin_with_graph_pad<'r, 'p, 'a, D: ArenaDevice>(
        &'r mut self,
        stream: &'p Stream,
        plan: &'p PackedBatch<'a, D>,
        graph_pad: Option<GraphPad>,
    ) -> Result<Step<'r, 'p, 'a, D>> {
        self.check(stream)?;
        self.wait_staged();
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
        if !crate::cp_plan::cache_extent_matches(arena.geometry().blocks, self.scratch_tokens, self.cache_tokens) {
            return Err(error(
                "actual arena and owned indexer cache have different physical extents",
            ));
        }
        let metadata = DsaMetadata::build_paged(plan, self.rank, self.budget)?;
        if metadata.cu_key().len() > MAX_DSA_UNITS_PER_STEP + 1 {
            return Err(error("step exceeds the qualified DSA sequence limit"));
        }
        let rank_sequences = plan.rank_sequences()[usize::from(self.rank)].len();
        if rank_sequences > MAX_STEP_SEQUENCES {
            return Err(error("step exceeds the per-rank sequence limit"));
        }
        let units = metadata.cu_key().len() - 1;
        // More than one call's sequences: the groups' rebased arrays (none otherwise, so a step
        // within the limit stages exactly what it did without grouping).
        let grouped = units > MAX_DSA_SEQUENCES_PER_STEP || rank_sequences > MAX_DSA_SEQUENCES_PER_STEP;
        let (grouped_cu, grouped_rows) = if grouped {
            (dsa_groups::rebased_cu(metadata.cu_key()), dsa_groups::local_sequence_of_row(metadata.sequence_of_row()))
        } else {
            (Vec::new(), Vec::new())
        };
        let keys = *metadata.cu_key().last().expect("initial key offset");
        // Hy4f Compressed IndexPool scores every step (Extend and Decode) directly from
        // the paged 4x-compressed arena via libmqa_paged.so without gathering keys into a
        // flat pool-sized buffer. With prefix caching, concurrent requests share physical
        // pages so the logical sum of causal lengths across rows can legitimately exceed
        // both `self.cache_tokens` and `MAX_DSA_UNITS_PER_STEP * DECODE_CONTEXT_BOUND`.
        let bound = (MAX_DSA_UNITS_PER_STEP as u64) * u64::from(crate::serving_mla::MAX_POOL_TOKENS);
        if keys < 0 || keys as u64 > bound {
            return Err(error("gathered keys exceed the real pool extent"));
        }
        let row_range = plan.rank_rows()[usize::from(self.rank)].clone();
        let rows = &plan.rows()[row_range.clone()];
        // The rope position of each row, apart from its KV location: the sequence position for
        // text (the same bytes as before mRoPE), plus the request's delta after an image; a step
        // with an image pad row reads the step's own table at `arange(rows)`, staged once in the
        // shared RoPE owner (the main runtime's `begin` of the same step has staged it already).
        if rows.iter().any(|r| r.rope.iter().any(|&p| p >= self.rope.positions())) {
            return Err(error("plan rope position exceeds the full RoPE table"));
        }
        let rope = unsafe { self.rope.stage_step(stream, rows, plan.mode())? };
        let positions = rope.positions;
        self.serial = self
            .serial
            .checked_add(1)
            .ok_or_else(|| error("step serial exhausted"))?;
        let locations: Vec<_> = rows
            .iter()
            .flat_map(|r| i64::from(r.local_token_location).to_le_bytes())
            .collect();
        // Hy4f Compressed IndexPool per-step host metadata (reused across all 12 DSA layers).
        let rope_pos_i32: Vec<i32> = match rope.source {
            RopeSource::Full => rows.iter().map(|r| r.rope[0] as i32).collect(),
            RopeSource::Step { .. } => (0..rows.len() as i32).collect(),
        };
        let seq_pos_i32: Vec<i32> = rows.iter().map(|r| (r.causal_len - 1) as i32).collect();
        let score_groups_i32: Vec<i32> = seq_pos_i32
            .iter()
            .map(|&p| crate::indexpool::ReqIndexPoolState::deepgemm_score_groups(p.max(0) as usize))
            .collect();
        let max_seq_pos = seq_pos_i32.iter().copied().max().unwrap_or(0).max(0) as u32;
        let max_score_groups = (max_seq_pos / 4).max(1);
        let arena_page_stride = match graph_pad {
            Some(pad) => pad.arena_page_stride.max(max_score_groups.div_ceil(32).max(1) as usize),
            None => max_score_groups.div_ceil(32).max(1) as usize,
        };
        let kv_page_stride = match graph_pad {
            Some(pad) => pad.kv_page_stride.max(metadata.page_table_stride()),
            None => metadata.page_table_stride(),
        };
        let rank_seqs = &plan.sequences()[plan.rank_sequences()[usize::from(self.rank)].clone()];
        let all_rows = plan.rows();
        let mut group_src_idx: Vec<i32> = Vec::new();
        let mut group_first_pos: Vec<i32> = Vec::new();
        let mut group_dst_slots: Vec<i32> = Vec::new();
        let mut tail_src_rows: Vec<i32> = Vec::new();
        let mut tail_dst_slots: Vec<i32> = Vec::new();
        let mut seq_arena_pages: Vec<i32> = vec![0i32; rank_seqs.len() * arena_page_stride];
        let mut foreign_idx = 0usize;
        for (seq_i, seq) in rank_seqs.iter().enumerate() {
            let (ring_slot, blocks): (i32, Option<&[u32]>) = if seq.foreign.is_none() {
                let blks = arena
                    .pool()
                    .owned(seq.slot)
                    .ok_or_else(|| error("indexpool: missing live request slot"))?
                    .blocks
                    .as_slice();
                let copy_len = blks.len().min(arena_page_stride);
                for p in 0..copy_len {
                    seq_arena_pages[seq_i * arena_page_stride + p] = blks[p] as i32;
                }
                (seq.slot as i32, Some(blks))
            } else if let Some(foreign) = seq.foreign {
                let s = (crate::serving_batch::MAX_ACTIVE_PER_RANK as usize + foreign_idx) as i32;
                foreign_idx += 1;
                let seq_end = all_rows
                    .get(seq.rows.end.saturating_sub(1))
                    .map_or(0, |r| r.causal_len as usize);
                fill_foreign_arena_pages(
                    &mut seq_arena_pages[seq_i * arena_page_stride..(seq_i + 1) * arena_page_stride],
                    arena.geometry().blocks,
                    foreign.region,
                    seq_end,
                );
                (s, None)
            } else {
                unreachable!("seq.foreign checked above")
            };
            for global_row in seq.rows.clone() {
                let local_row = (global_row - row_range.start) as i32;
                let seq_pos = (all_rows[global_row].causal_len - 1) as usize;
                if seq_pos % 4 == 3 {
                    let p0 = seq_pos - 3;
                    for r in 0..4usize {
                        let back = 3 - r;
                        if global_row >= seq.rows.start + back {
                            group_src_idx.push((global_row - back - row_range.start) as i32);
                        } else {
                            let ring_pos = ((p0 + r) & 15) as i32;
                            group_src_idx.push(-1 - (ring_slot * 16 + ring_pos));
                        }
                    }
                    let first_rope = if global_row >= seq.rows.start + 3 {
                        rope_pos_i32[global_row - 3 - row_range.start]
                    } else {
                        (rope_pos_i32[local_row as usize] - 3).max(0)
                    };
                    group_first_pos.push(first_rope);
                    let dst_slot = if let Some(blks) = blocks {
                        let page = p0 / 128;
                        let off = (p0 % 128) / 4;
                        (blks[page] as usize * 32 + off) as i32
                    } else {
                        ((all_rows[global_row].local_token_location - 3) / 4) as i32
                    };
                    group_dst_slots.push(dst_slot);
                }
            }
            let tail_start = seq.rows.end.saturating_sub(16).max(seq.rows.start);
            for global_row in tail_start..seq.rows.end {
                let local_row = (global_row - row_range.start) as i32;
                let seq_pos = (all_rows[global_row].causal_len - 1) as usize;
                tail_src_rows.push(local_row);
                tail_dst_slots.push(ring_slot * 16 + ((seq_pos & 15) as i32));
            }
        }
        if let Some(pad) = graph_pad {
            if group_first_pos.len() > pad.max_groups || tail_src_rows.len() > pad.max_tail {
                return Err(error("graph_pad capacity smaller than step IndexPool group/tail count"));
            }
            while group_first_pos.len() < pad.max_groups {
                group_src_idx.extend_from_slice(&[0, 0, 0, 0]);
                group_first_pos.push(0);
                group_dst_slots.push(-1);
            }
            while tail_src_rows.len() < pad.max_tail {
                tail_src_rows.push(-1);
                tail_dst_slots.push(-1);
            }
        }
        let num_groups = group_first_pos.len();
        let num_tail = tail_src_rows.len();
        let padded_seq_pages: Vec<i32>;
        let seq_pages_slice: &[i32] = if kv_page_stride > metadata.page_table_stride() {
            let old_stride = metadata.page_table_stride();
            let raw_pages = metadata.sequence_pages_64();
            let n_seqs = if old_stride > 0 { raw_pages.len() / old_stride } else { 0 };
            padded_seq_pages = {
                let mut v = vec![0i32; n_seqs * kv_page_stride];
                for s in 0..n_seqs {
                    v[s * kv_page_stride..s * kv_page_stride + old_stride]
                        .copy_from_slice(&raw_pages[s * old_stride..(s + 1) * old_stride]);
                }
                v
            };
            padded_seq_pages.as_slice()
        } else {
            metadata.sequence_pages_64()
        };
        let arrays: [&[i32]; 19] = [
            metadata.cu_key(),
            metadata.row_starts(),
            metadata.row_ends(),
            metadata.causal_lengths(),
            metadata.token_to_sequence(),
            metadata.page_table_64(),
            metadata.sequence_of_row(),
            seq_pages_slice,
            grouped_cu.as_slice(),
            grouped_rows.as_slice(),
            rope_pos_i32.as_slice(),
            seq_pos_i32.as_slice(),
            score_groups_i32.as_slice(),
            group_src_idx.as_slice(),
            group_first_pos.as_slice(),
            group_dst_slots.as_slice(),
            tail_src_rows.as_slice(),
            tail_dst_slots.as_slice(),
            seq_arena_pages.as_slice(),
        ];
        let encoded: Vec<Vec<u8>> = arrays
            .iter()
            .map(|a| a.iter().flat_map(|n| n.to_le_bytes()).collect())
            .collect();
        let zeros = vec![0_u8; rows.len() * 4];
        let status = initial_status();
        let mut stage_offset = 0;
        let w = &mut self.work;
        let result = (|| {
            for (target, body) in [
                (&mut w.locations, locations.as_slice()),
                (&mut w.positions, positions.as_slice()),
                (&mut w.cu_key, encoded[0].as_slice()),
                (&mut w.starts, encoded[1].as_slice()),
                (&mut w.ends, encoded[2].as_slice()),
                (&mut w.lengths, encoded[3].as_slice()),
                (&mut w.owners, encoded[4].as_slice()),
                (&mut w.pages, encoded[5].as_slice()),
                (&mut w.sequence_of_row, encoded[6].as_slice()),
                (&mut w.sequence_pages, encoded[7].as_slice()),
                (&mut w.grouped_cu_key, encoded[8].as_slice()),
                (&mut w.grouped_sequence_of_row, encoded[9].as_slice()),
                (&mut w.rope_pos_i32, encoded[10].as_slice()),
                (&mut w.seq_pos_i32, encoded[11].as_slice()),
                (&mut w.score_groups_i32, encoded[12].as_slice()),
                (&mut w.group_src_idx, encoded[13].as_slice()),
                (&mut w.group_first_pos, encoded[14].as_slice()),
                (&mut w.group_dst_slots, encoded[15].as_slice()),
                (&mut w.tail_src_rows, encoded[16].as_slice()),
                (&mut w.tail_dst_slots, encoded[17].as_slice()),
                (&mut w.seq_arena_pages, encoded[18].as_slice()),
                (&mut w.zero, zeros.as_slice()),
                (&mut w.status, status.as_slice()),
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
            next_layer: 0,
            last_full: None,
            rope_source: rope.source,
            num_groups,
            num_tail,
            max_seq_pos,
            kv_page_stride,
            arena_page_stride,
            graph_score_bucket: graph_pad.map(|p| p.score_bucket),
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

/// Fixed per-shape padding for CUDA-graph-captured Mega MoE decode steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphPad {
    pub max_groups: usize,
    pub max_tail: usize,
    pub kv_page_stride: usize,
    pub arena_page_stride: usize,
    /// `1` = short-context fast path (`max_seq_pos < 2048`), else fixed `mqa_paged` `max_groups`
    /// power-of-two bucket (`512, 1024, 2048, 4096, 8192`).
    pub score_bucket: u32,
}

/// Sequential full/shared layer protocol retaining the actual immutable arena plan.
pub struct Step<'r, 'p, 'a, D> {
    runtime: &'r mut Runtime,
    stream: &'p Stream,
    plan: &'p PackedBatch<'a, D>,
    metadata: DsaMetadata<'p, 'a, D>,
    next_layer: usize,
    last_full: Option<usize>,
    /// The table this step's K store and Q quantizer read (the full table, or the step's own).
    rope_source: RopeSource,
    /// Hy4f IndexPool step counts.
    num_groups: usize,
    num_tail: usize,
    max_seq_pos: u32,
    kv_page_stride: usize,
    arena_page_stride: usize,
    graph_score_bucket: Option<u32>,
}
/// Caller-owned projected BF16 tensors and F32 normalization parameters.
pub type ScoreObserver<'a> = dyn FnMut(std::ops::Range<usize>, u32, &DeviceBuf) -> Result<()> + 'a;

pub struct Projection<'a> {
    pub query: &'a DeviceBuf,
    pub key_and_gates: &'a DeviceBuf,
    pub token_key_norm: &'a DeviceBuf,
    pub w_val: &'a DeviceBuf,
    pub w_gate: &'a DeviceBuf,
    pub ape: &'a DeviceBuf,
    pub key_norm: &'a DeviceBuf,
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
impl<'p, 'a, D: ArenaDevice> Step<'_, 'p, 'a, D> {
    /// The step's row metadata, read only (the index dump records its dumped rows' layout).
    pub(crate) fn metadata(&self) -> &DsaMetadata<'p, 'a, D> {
        &self.metadata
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
    /// A view of the indexer cache allocation (not owning it) `layer` stores into, when `layer` is
    /// a full layer; for the pooled exchange of that layer.
    pub(crate) fn key_cache_view(&self, layer: u16) -> Option<DeviceBuf> {
        let index = (*self.runtime.schedule.get(usize::from(layer))?)?;
        let cache = &self.runtime.layers[index].cache;
        Some(DeviceBuf::from_dev_ptr(cache.ptr().cast_mut(), cache.bytes()))
    }
    pub fn idle(&mut self, layer: u16) -> Result<()> {
        self.check_layer(layer)?;
        if !self.metadata.causal_lengths().is_empty() {
            return Err(error("idle advance has real rows"));
        }
        if let Some(index) = self.runtime.schedule[self.next_layer] {
            // A rank without rows may still receive rows of its prompts in a pooled step.
            for (slot, prefix, end, speculative) in self.checked_prefixes(index)? {
                self.runtime.layers[index].ledger.commit_speculative(slot, prefix, end, speculative);
            }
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
        unsafe { self.full_inner(layer, input, None, None) }
    }

    /// [`Self::full`] with `exchange` run on the stream right after the K store, before anything
    /// reads the indexer cache (a pooled step's exchange, given the layer's indexer cache).
    ///
    /// # Safety
    /// As [`Self::full`]; `exchange` enqueues only on this step's stream and writes the indexer
    /// cache only at rows of this step's plan.
    pub unsafe fn full_exchanged(
        &mut self,
        layer: u16,
        input: Projection<'_>,
        exchange: &mut dyn FnMut(&DeviceBuf) -> Result<()>,
    ) -> Result<Selection<'_>> {
        unsafe { self.full_inner(layer, input, None, Some(exchange)) }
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
        observer: Option<&mut ScoreObserver<'_>>,
    ) -> Result<Selection<'_>> {
        unsafe { self.full_inner(layer, input, observer, None) }
    }

    unsafe fn full_inner(
        &mut self,
        layer: u16,
        input: Projection<'_>,
        mut observer: Option<&mut ScoreObserver<'_>>,
        mut exchange: Option<&mut dyn FnMut(&DeviceBuf) -> Result<()>>,
    ) -> Result<Selection<'_>> {
        self.check_layer(layer)?;
        let index = self.runtime.schedule[self.next_layer]
            .ok_or_else(|| error("checkpoint expects a shared layer"))?;
        let rows = self.metadata.causal_lengths().len();
        if rows == 0 {
            return Err(error("use idle advance for a rank without user rows"));
        }
        if input.query.bytes() < rows * 16 * 128 * 2
            || input.key_and_gates.bytes() < rows * 144 * 2
            || input.token_key_norm.bytes() < 128 * 2
            || input.w_val.bytes() < 128 * 128 * 4
            || input.w_gate.bytes() < 128 * 128 * 4
            || input.ape.bytes() < 4 * 128 * 4
            || input.key_norm.bytes() < 128 * 4
        {
            return Err(error("compressed_indexer projection or parameter buffers are too short"));
        }
        let prefixes = self.checked_prefixes(index)?;
        let r = &self.runtime;
        let w = &r.work;
        let stream = self.stream;
        let (table, _context) = unsafe { r.rope.kernel_table(stream, self.rope_source)? };
        let cos_sin_ptr = table.ptr().cast::<f32>();
        let eps = crate::hy4f_contract::RMS_NORM_EPS as f32;
        let kv_page_stride = self.kv_page_stride as i32;
        let num_groups = self.num_groups;
        let num_tail = self.num_tail;
        let max_seq_pos = self.max_seq_pos;
        let arena_page_stride = self.arena_page_stride;

        let operation = (|| -> Result<()> {
            // 1. token_key RMSNorm: [rows, 128] BF16 -> norm_tk [rows, 128] BF16.
            unsafe {
                hy4f_kernels::hy4f::indexpool::launch_token_key_norm_bf16(
                    input.key_and_gates.ptr(),
                    input.token_key_norm.ptr(),
                    w.norm_tk.ptr().cast_mut(),
                    rows as i32,
                    eps,
                    stream,
                )
                .map_err(error)?;
            }
            // 2. 4x gated pooling + key_norm + BF16 round + trailing-64 RoPE + FWHT-128 + pow2 FP8 -> page32 cache.
            if num_groups > 0 {
                unsafe {
                    hy4f_kernels::hy4f::indexpool::launch_pool_ring_to_page32_fp8(
                        w.norm_tk.ptr(),
                        r.layers[index].tail_ring.ptr(),
                        w.group_src_idx.ptr().cast::<i32>(),
                        input.w_val.ptr().cast::<f32>(),
                        input.w_gate.ptr().cast::<f32>(),
                        input.ape.ptr().cast::<f32>(),
                        input.key_norm.ptr().cast::<f32>(),
                        w.group_first_pos.ptr().cast::<i32>(),
                        cos_sin_ptr,
                        w.group_dst_slots.ptr().cast::<i32>(),
                        r.layers[index].cache.ptr().cast_mut(),
                        num_groups as i32,
                        eps,
                        stream,
                    )
                    .map_err(error)?;
                }
            }
            // 3. Scatter up to 16 trailing tokens per sequence into the circular tail ring.
            if num_tail > 0 {
                unsafe {
                    hy4f_kernels::hy4f::indexpool::launch_scatter_tail_bf16(
                        w.norm_tk.ptr(),
                        w.tail_src_rows.ptr().cast::<i32>(),
                        w.tail_dst_slots.ptr().cast::<i32>(),
                        r.layers[index].tail_ring.ptr().cast_mut(),
                        num_tail as i32,
                        stream,
                    )
                    .map_err(error)?;
                }
            }
            if let Some(exchange) = exchange.as_mut() {
                exchange(&r.layers[index].cache)?;
            }
            // Fast path: when every row has pos < 2048, select_expand_2048 maps full causal prefix directly.
            let use_fast_path = match self.graph_score_bucket {
                Some(1) => true,
                Some(_) => false,
                None => max_seq_pos < TOPK as u32,
            };
            if use_fast_path && observer.is_none() {
                unsafe {
                    hy4f_kernels::hy4f::indexpool::launch_select_expand_2048(
                        w.logits.ptr().cast::<f32>(),
                        w.seq_pos_i32.ptr().cast::<i32>(),
                        w.sequence_of_row.ptr().cast::<i32>(),
                        w.sequence_pages.ptr().cast::<i32>(),
                        w.physical.ptr().cast_mut().cast::<i32>(),
                        rows as i32,
                        1,
                        kv_page_stride,
                        stream,
                    )
                    .map_err(error)?;
                }
                return Ok(());
            }
            // 4. Query RoPE + FWHT-128 + pow2 FP8 (padded 16 -> 32H) + scaled head weights.
            unsafe {
                hy4f_kernels::hy4f::indexpool::launch_q_rope_fwht_fp8(
                    input.query.ptr(),
                    input.key_and_gates.ptr_at(rows * 128 * 2),
                    w.rope_pos_i32.ptr().cast::<i32>(),
                    cos_sin_ptr,
                    w.query.ptr().cast_mut(),
                    w.weights.ptr().cast_mut().cast::<f32>(),
                    rows as i32,
                    stream,
                )
                .map_err(error)?;
            }
            // 5. Paged DeepGEMM MQA scoring (H=32, D=128, PAGE_KV=32) + strictly-prior Top-511 -> 2048 expansion.
            let ops = r
                .paged
                .as_ref()
                .ok_or_else(|| error("Hy4f IndexPool requires libmqa_paged.so"))?;
            let max_groups = match self.graph_score_bucket {
                Some(b) => b,
                None => decode_context(self.plan.mode(), (max_seq_pos / 4).max(1)),
            };
            let stride = unsafe { (ops.stride)(max_groups) };
            if stride == 0 {
                return Err(error("mqa_paged returned zero logits stride"));
            }
            let chunk_limit = (r.budget / (u64::from(stride) * 4))
                .min(INDEXPOOL_CHUNK_MAX_ROWS as u64)
                .max(1) as usize;
            let cache_pages = r.cache_tokens / 128;
            for start in (0..rows).step_by(chunk_limit) {
                let cnt = (rows - start).min(chunk_limit);
                unsafe {
                    hy4f_kernels::hy4f::indexpool::launch_gather_page_table(
                        w.seq_arena_pages.ptr().cast::<i32>(),
                        w.sequence_of_row.ptr_at(start * 4).cast::<i32>(),
                        w.chunk_row_pages.ptr().cast_mut().cast::<i32>(),
                        cnt as i32,
                        arena_page_stride as i32,
                        stream,
                    )
                    .map_err(error)?;
                }
                let args = PagedArgs {
                    stream: stream.as_raw(),
                    rows: cnt as u32,
                    max_context: max_groups,
                    page_stride: arena_page_stride as u32,
                    cache_pages,
                    budget: r.budget,
                    query: slice(&w.query, start * 32 * 128),
                    weights: slice(&w.weights, start * 32 * 4),
                    context_lens: slice(&w.score_groups_i32, start * 4),
                    pages: buffer(&w.chunk_row_pages),
                    cache: buffer(&r.layers[index].cache),
                    schedule: buffer(&w.paged_schedule),
                    logits: buffer(&w.logits),
                };
                let status = unsafe { (ops.score)(&args) };
                if status != 0 {
                    return Err(error(format!("paged IndexPool MQA score returned {status}")));
                }
                if let Some(observe) = observer.as_mut() {
                    r.drain(stream);
                    observe(start..start + cnt, stride, &w.logits)?;
                }
                unsafe {
                    hy4f_kernels::hy4f::indexpool::launch_select_expand_2048(
                        w.logits.ptr().cast::<f32>(),
                        w.seq_pos_i32.ptr_at(start * 4).cast::<i32>(),
                        w.sequence_of_row.ptr_at(start * 4).cast::<i32>(),
                        w.sequence_pages.ptr().cast::<i32>(),
                        w.physical.ptr_at(start * TOPK * 4).cast_mut().cast::<i32>(),
                        cnt as i32,
                        stride as i32,
                        kv_page_stride,
                        stream,
                    )
                    .map_err(error)?;
                }
            }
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
    /// Every local sequence's ledger prefix for the full layer `index`, checked.
    fn checked_prefixes(&self, index: usize) -> Result<Vec<(u32, Prefix, u32, u32)>> {
        let rank = usize::from(self.runtime.rank);
        let sequences = &self.plan.sequences()[self.plan.rank_sequences()[rank].clone()];
        let mut prefixes = Vec::new();
        // A pooled step's foreign sequences hold no slot here (their keys go to the scratch region,
        // which no ledger tracks); a local sequence that received rows starts from its committed
        // prefix.
        for sequence in sequences.iter().filter(|s| s.foreign.is_none()) {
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
                length: sequence.committed(),
            };
            self.runtime.layers[index]
                .ledger
                .check(sequence.slot, &incoming)?;
            let end = self.plan.rows()[sequence.rows.end - 1].causal_len;
            let speculative = sequence.speculative_rows();
            prefixes.push((sequence.slot, incoming, end, speculative));
        }
        // Local requests that only received rows in a pooled step.
        for span in self.plan.received_only() {
            let live = self
                .plan
                .arena(rank)?
                .pool()
                .owned(span.slot)
                .ok_or_else(|| error("missing live request slot"))?;
            let incoming = Prefix { request: span.request_id, epoch: span.epoch, blocks: live.blocks.clone(), length: span.from };
            self.runtime.layers[index].ledger.check(span.slot, &incoming)?;
            prefixes.push((span.slot, incoming, span.to, 0));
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
    pub fn finish(self) -> Result<()> {
        if self.next_layer != self.runtime.schedule.len() {
            return Err(error("incomplete DSA full/shared step"));
        }
        self.runtime.drain(self.stream);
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
        self.runtime.drain(self.stream);
        if self.next_layer != self.runtime.schedule.len() {
            self.runtime.poisoned = true;
        }
    }
}

fn fill_foreign_arena_pages(
    dst: &mut [i32],
    arena_blocks: u32,
    foreign_region: u32,
    seq_end: usize,
) {
    debug_assert_eq!(foreign_region % 128, 0);
    let base_page = (arena_blocks + foreign_region / 128) as i32;
    let copy_len = seq_end.div_ceil(128).min(dst.len());
    for (p, slot) in dst.iter_mut().take(copy_len).enumerate() {
        *slot = base_page + p as i32;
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
        if !hy4f_kernels::is_stub_build() {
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
    #[test]
    fn foreign_arena_pages_start_at_scratch_region_page_zero() {
        // Pooled-prefill foreign slice at positions 2304..2688 inside a scratch region starting at
        // offset 256 (page +2 after `arena_blocks` = 7000): logical page 0 must map to the start of
        // the foreign prompt's scratch region (7002), not to the slice's first-row page (7020).
        let mut pages = vec![0i32; 24];
        fill_foreign_arena_pages(&mut pages, 7000, 256, 2688);
        assert_eq!(pages[0], 7002);
        assert_eq!(pages[18], 7020);
        assert_eq!(pages[20], 7022);
        // Trailing entries past ceil(2688 / 128) == 21 remain 0.
        assert_eq!(&pages[21..], &[0, 0, 0]);
    }
}

#[doc(hidden)]
pub mod qualification;
