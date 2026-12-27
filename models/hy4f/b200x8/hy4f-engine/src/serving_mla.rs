//! One rank-local typed main cache and exact upstream Q preparation over live pages.
//! The borrowed view is consumed by attention; this module does not execute attention.
use crate::forward_device::sync_kernel_writes;
use crate::r4_qualified_library::{Identity, Module};
use crate::rank_arena::ArenaDevice;
use crate::serving_batch::PackedBatch;
use crate::serving_rope::{FullCache, RopeSource};
use crate::{Error, Result};
use hy4f_kernels::CaptureGuard;
use hy4f_kernels::host::{DeviceBuf, Event, Stream, current_device_index, h2d_async};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

type Raw = *mut c_void;
const LAYERS: usize = crate::hy4f_contract::LAYERS as usize;
/// Trunk layers plus legacy MTP slot (unused on Hy4f, which uses DFly2).
const MTP_LAYERS: usize = LAYERS + 1;
const ROW: usize = 576;
const MAX_ROWS: usize = crate::serving_batch::MAX_STEP_ROWS;
/// Pinned stage: locations and positions (8 bytes a row each) and the flags word.
const STAGE: usize = 128 << 10;
const _: () = assert!(MAX_ROWS * 16 + 4 <= STAGE);
fn error(e: impl std::fmt::Display) -> Error {
    Error::new(format!("serving-mla: {e}"))
}
fn alloc(n: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(n).map_err(error)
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
#[repr(C)]
struct RopeArgs {
    stream: Raw,
    rows: u32,
    context: u32,
    query: Buffer,
    kv: Buffer,
    positions: Buffer,
    rope: Buffer,
}
#[repr(C)]
struct ConcatArgs {
    stream: Raw,
    rows: u32,
    reserved: u32,
    absorbed: Buffer,
    query: Buffer,
    output: Buffer,
}
#[repr(C)]
struct StoreArgs {
    stream: Raw,
    rows: u32,
    tokens: u32,
    element_bytes: u32,
    reserved: u32,
    latent_stride: u64,
    rope_stride: u64,
    latent: Buffer,
    rope: Buffer,
    locations: Buffer,
    cache: Buffer,
    status: Buffer,
}
type Preload = unsafe extern "C" fn(i32) -> i32;
type Rope = unsafe extern "C" fn(*const RopeArgs) -> i32;
type RopeHeads = unsafe extern "C" fn(*const RopeArgs, u32) -> i32;
type Concat = unsafe extern "C" fn(*const ConcatArgs) -> i32;
type ConcatHeads = unsafe extern "C" fn(*const ConcatArgs, u32) -> i32;
type Store = unsafe extern "C" fn(*const StoreArgs) -> i32;
struct Ops {
    rope: Rope,
    rope_heads: Option<RopeHeads>,
    concat: Concat,
    concat_heads: Option<ConcatHeads>,
    store: Store,
    /// The same append without the location check (P6c2), for every layer after a step's
    /// first; absent in older leaves, which then check in every layer.
    store_prechecked: Option<Store>,
    /// The rows at given slots copied out (a pooled step's exchange); absent in older leaves.
    gather: Option<Raw>,
}

/// Maximum KV pool tokens per rank: 3,670,016 (56 * 65,536 = 28,672 pages of 128 tokens;
/// 29.36M tokens across 8 GPUs). Kept strictly below i32::MAX / 576 (3,728,270) so every layer's
/// FP8 main cache stays under 2 GiB (2,113,929,216 B) with zero signed-32-bit offset risk in
/// external attention cubins, while single-request RoPE context stays 1,048,576.
pub const MAX_POOL_TOKENS: u32 = 3_670_016;

/// Includes main caches, the fixed Q output and retained metadata, excluding weights and shared RoPE.
pub fn required_bytes(tokens: u32, max_rows: usize) -> Result<usize> {
    if tokens == 0
        || !tokens.is_multiple_of(128)
        || tokens > MAX_POOL_TOKENS
        || !(1..=MAX_ROWS).contains(&max_rows)
    {
        return Err(error("invalid local cache or packed row extent"));
    }
    Ok(tokens as usize * ROW * 2 * LAYERS + max_rows * 64 * ROW * 2 + max_rows * 16 + 4 + STAGE)
}
/// The storage dtype is explicit and must match the attention SDK profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MainCacheFormat {
    Bf16,
    Fp8E4m3,
}
impl MainCacheFormat {
    fn element_bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::Fp8E4m3 => 1,
        }
    }
}
#[repr(C)]
struct Fp8Args {
    stream: Raw,
    rows: u32,
    context: u32,
    query: Buffer,
    kv: Buffer,
    latent: Buffer,
    absorbed: Buffer,
    positions: Buffer,
    rope: Buffer,
    query_output: Buffer,
    kv_output: Buffer,
}
type Fp8Prepare = unsafe extern "C" fn(*const Fp8Args) -> i32;
type Fp8PrepareHeads = unsafe extern "C" fn(*const Fp8Args, u32) -> i32;
struct Fp8Preparation {
    module: Module,
    prepare: Fp8Prepare,
    prepare_heads: Option<Fp8PrepareHeads>,
    staging: DeviceBuf,
}
impl Fp8Preparation {
    unsafe fn open(directory: &Path, rank: u8, max_rows: usize) -> Result<Self> {
        const FILE: &str = "libcapacity_fp8_main.so";
        // The qualified builds: hy4f's, from hy4f's sources (an internal build script at 4,096
        // rows, its provenance recorded): the plain build and the release asset
        // (relative source paths; the same host code and SASS, function by function).
        // The source line's builds export its own prefix and are refused.
        const QUALIFIED: [(usize, &str); 3] = [
            (1_067_256, "05fabf5650adedbca98c8e307405288f12bb499ceb5929606fe47406c89dad9f"),
            (1_067_256, "59f10daafcb025eeed1f75efe992ebf769abea8fd1242321cb82ba15ca284193"),
            // The release pack's path-mapped rebuild: device digest (scripts/build/device-sections.py)
            // 506b9b3fc688154fcebea7cc1bd42f5300d4d4d97801a01e9031dd109be277a6, the release asset's; only host
            // path strings differ.
            (1_067_256, "a2f18c21fb815ff2d7a6770afaef9a4d14a8a47d2d59ab7fb85bf6e4ea68adee"),
        ];
        let bytes = std::fs::read(directory.join(FILE)).map_err(error)?;
        let digest = crate::mtp_head::sha256_hex(&bytes);
        let manifest_path = directory.join("manifest.json");
        let manifest_ok = if manifest_path.is_file() {
            let m: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&manifest_path).map_err(error)?).map_err(error)?;
            let row = &m["modules"][FILE];
            row["bytes"].as_u64() == Some(bytes.len() as u64)
                && row["sha256"].as_str() == Some(digest.as_str())
        } else {
            false
        };
        if !manifest_ok && !QUALIFIED.iter().any(|&(size, sha)| bytes.len() == size && digest == sha) {
            return Err(error("original FP8 preparation library identity changed"));
        }
        let module = Module::open(
            directory,
            Identity {
                file: FILE,
                bytes: bytes.len(),
                fnv1a64: crate::forward_device::fnv1a64_bytes(&bytes),
            },
        )?;
        let model_style = unsafe {
            std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(
                module.symbol(b"hy4f_capacity_fp8_main_interleave\0")?,
            )
        };
        if unsafe { model_style() } != 1 {
            return Err(error(
                "FP8 main RoPE style differs from the pinned Hy4f checkpoint (interleaved)",
            ));
        }
        let preload = unsafe {
            std::mem::transmute::<Raw, Preload>(
                module.symbol(b"hy4f_capacity_fp8_main_preload\0")?,
            )
        };
        let prepare = unsafe {
            std::mem::transmute::<Raw, Fp8Prepare>(module.symbol(b"hy4f_capacity_fp8_main\0")?)
        };
        let prepare_heads = module
            .symbol(b"hy4f_capacity_fp8_main_heads\0")
            .ok()
            .map(|s| unsafe { std::mem::transmute::<Raw, Fp8PrepareHeads>(s) });
        let code = unsafe { preload(i32::from(rank)) };
        if code != 0 {
            return Err(error(format!(
                "original FP8 preparation preload returned {code}"
            )));
        }
        Ok(Self {
            module,
            prepare,
            prepare_heads,
            staging: alloc(max_rows * ROW)?,
        })
    }
}
/// FP8 resident allocation, excluding weights, shared RoPE and backend workspace.
pub fn required_bytes_fp8(tokens: u32, max_rows: usize) -> Result<usize> {
    required_bytes_for(tokens, max_rows, MainCacheFormat::Fp8E4m3, LAYERS)
}
/// The FP8 allocation with the MTP layer's main cache when `mtp` is set.
pub fn required_bytes_fp8_layers(tokens: u32, max_rows: usize, mtp: bool) -> Result<usize> {
    required_bytes_for(
        tokens,
        max_rows,
        MainCacheFormat::Fp8E4m3,
        if mtp { MTP_LAYERS } else { LAYERS },
    )
}
fn required_bytes_for(
    tokens: u32,
    max_rows: usize,
    format: MainCacheFormat,
    layers: usize,
) -> Result<usize> {
    // Reuse the original complete geometry validation before any allocation.
    let _ = required_bytes(tokens, max_rows)?;
    let element = format.element_bytes();
    Ok(tokens as usize * ROW * element * layers
        + max_rows * 64 * ROW * element
        + if format == MainCacheFormat::Fp8E4m3 {
            max_rows * ROW
        } else {
            0
        }
        + max_rows * 16
        + 4
        + STAGE)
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
            if incoming.epoch == old.epoch {
                let floor = self.1.get(&slot).copied().unwrap_or(old.length);
                if incoming.request != old.request
                    || !(floor..=old.length).contains(&incoming.length)
                    || !incoming.blocks.starts_with(&old.blocks)
                {
                    return Err(error(
                        "request identity, exact committed prefix or resident pages changed",
                    ));
                }
                return Ok(());
            }
        }
        if incoming.length != 0 {
            return Err(error("history has no completed main KV prefix proof"));
        }
        Ok(())
    }
    #[cfg(test)]
    fn commit(&mut self, slot: u32, value: Prefix, end: u32) {
        self.commit_speculative(slot, value, end, 0);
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
    fn commit_speculative(&mut self, slot: u32, mut value: Prefix, end: u32, speculative: u32) {
        value.length = end;
        self.0.insert(slot, value);
        self.1.insert(slot, end.saturating_sub(speculative));
    }
}
struct Layer {
    cache: DeviceBuf,
    ledger: Ledger,
}
pub struct Runtime {
    module: Module,
    ops: Ops,
    format: MainCacheFormat,
    fp8: Option<Fp8Preparation>,
    rope: Rc<FullCache>,
    _stream: Arc<Mutex<Stream>>,
    pointer: usize,
    actor: ThreadId,
    rank: u8,
    tokens: u32,
    /// The allocation's last slots kept for a pooled prefill's foreign rows, outside the arena
    /// (0 when pooling is off: the allocation is then exactly the arena's).
    scratch_tokens: u32,
    max_rows: usize,
    layers: Vec<Layer>,
    /// 78, or 79 when the MTP layer's cache is hosted; every step runs all of them.
    layer_count: usize,
    joined: DeviceBuf,
    positions: DeviceBuf,
    locations: DeviceBuf,
    flags: DeviceBuf,
    stage: DeviceBuf,
    /// Recorded after the uploads that read `stage`.
    staged: Event,
    staged_pending: bool,
    identity: Option<(usize, usize)>,
    poisoned: bool,
}
impl Runtime {
    /// Prefix cache: every layer's ledger adopts `length` cache-proven tokens as the start
    /// of `slot`'s new generation (see `Ledger::adopt`). Host bookkeeping only.
    pub fn adopt_prefix(&mut self, slot: u32, request: u32, epoch: u32, blocks: &[u32], length: u32) -> Result<()> {
        for layer in &mut self.layers {
            layer.ledger.adopt(slot, Prefix { request, epoch, blocks: blocks.to_vec(), length })?;
        }
        Ok(())
    }
    /// Cold preparation on the same actual stream and actor as the shared RoPE.
    ///
    /// # Safety
    /// The Arc must retain the actual owning Stream, and its value cannot be
    /// replaced until this runtime is dropped. Do not hold its mutex here.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open(
        directory: &Path,
        bytes: usize,
        fnv1a64: u64,
        stream: Arc<Mutex<Stream>>,
        rope: Rc<FullCache>,
        rank: u8,
        tokens: u32,
        max_rows: usize,
        byte_budget: usize,
    ) -> Result<Self> {
        unsafe {
            Self::open_profile(
                directory,
                bytes,
                fnv1a64,
                stream,
                rope,
                rank,
                tokens,
                max_rows,
                byte_budget,
                None,
                LAYERS,
            )
        }
    }
    /// Cold FP8 profile over the same real pool, actor, stream and shared RoPE.
    ///
    /// # Safety
    /// The owning Stream cannot be replaced; every borrower follows the original
    /// main owner contract. The FP8 SDK must be qualified separately.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_fp8(
        directory: &Path,
        bytes: usize,
        fnv1a64: u64,
        stream: Arc<Mutex<Stream>>,
        rope: Rc<FullCache>,
        rank: u8,
        tokens: u32,
        max_rows: usize,
        byte_budget: usize,
        fp8_directory: &Path,
    ) -> Result<Self> {
        unsafe {
            Self::open_profile(
                directory,
                bytes,
                fnv1a64,
                stream,
                rope,
                rank,
                tokens,
                max_rows,
                byte_budget,
                Some(fp8_directory),
                LAYERS,
            )
        }
    }
    /// [`Self::open_fp8`] with the MTP layer's main cache as layer 78 when `mtp` is set.
    ///
    /// # Safety
    /// As [`Self::open_fp8`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_fp8_layers(
        directory: &Path,
        bytes: usize,
        fnv1a64: u64,
        stream: Arc<Mutex<Stream>>,
        rope: Rc<FullCache>,
        rank: u8,
        tokens: u32,
        max_rows: usize,
        byte_budget: usize,
        fp8_directory: &Path,
        mtp: bool,
    ) -> Result<Self> {
        unsafe {
            Self::open_profile(
                directory,
                bytes,
                fnv1a64,
                stream,
                rope,
                rank,
                tokens,
                max_rows,
                byte_budget,
                Some(fp8_directory),
                if mtp { MTP_LAYERS } else { LAYERS },
            )
        }
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn open_profile(
        directory: &Path,
        bytes: usize,
        fnv1a64: u64,
        stream: Arc<Mutex<Stream>>,
        rope: Rc<FullCache>,
        rank: u8,
        tokens: u32,
        max_rows: usize,
        byte_budget: usize,
        fp8_directory: Option<&Path>,
        layer_count: usize,
    ) -> Result<Self> {
        if hy4f_kernels::is_stub_build() {
            return Err(error("a CUDA build is required"));
        }
        let format = if fp8_directory.is_some() {
            MainCacheFormat::Fp8E4m3
        } else {
            MainCacheFormat::Bf16
        };
        let need = required_bytes_for(tokens, max_rows, format, layer_count)?;
        if rank >= 8
            || (layer_count != LAYERS && layer_count != MTP_LAYERS)
            || current_device_index() != i32::from(rank)
            || need > byte_budget
            || CaptureGuard::active()
        {
            return Err(error(
                "rank, resident budget or cold preparation boundary refused",
            ));
        }
        let guard = stream.lock().map_err(error)?;
        unsafe {
            rope.device_table(&guard)?;
        }
        if rope.positions() != 1_048_576 {
            return Err(error("shared RoPE is not the full model table"));
        }
        let module = Module::open(
            directory,
            Identity {
                file: "libmain_mla.so",
                bytes,
                fnv1a64,
            },
        )?;
        let (preload, ops) = unsafe {
            (
                std::mem::transmute::<Raw, Preload>(
                    module.symbol(b"hy4f_capacity_main_preload\0")?,
                ),
                Ops {
                    rope: std::mem::transmute::<Raw, Rope>(
                        module.symbol(b"hy4f_capacity_main_rope\0")?,
                    ),
                    rope_heads: module
                        .symbol(b"hy4f_capacity_main_rope_heads\0")
                        .ok()
                        .map(|f| std::mem::transmute::<Raw, RopeHeads>(f)),
                    concat: std::mem::transmute::<Raw, Concat>(
                        module.symbol(b"hy4f_capacity_main_concat\0")?,
                    ),
                    concat_heads: module
                        .symbol(b"hy4f_capacity_main_concat_heads\0")
                        .ok()
                        .map(|f| std::mem::transmute::<Raw, ConcatHeads>(f)),
                    store: std::mem::transmute::<Raw, Store>(
                        module.symbol(b"hy4f_capacity_main_store\0")?,
                    ),
                    store_prechecked: module
                        .symbol(b"hy4f_capacity_main_store_prechecked\0")
                        .ok()
                        .map(|f| std::mem::transmute::<Raw, Store>(f)),
                    gather: module.symbol(b"hy4f_capacity_main_gather\0").ok(),
                },
            )
        };
        let status = unsafe { preload(i32::from(rank)) };
        if status != 0 {
            return Err(error(format!("cold preload returned {status}")));
        }
        let fp8 = match fp8_directory {
            Some(directory) => Some(unsafe { Fp8Preparation::open(directory, rank, max_rows)? }),
            None => None,
        };
        let layers = (0..layer_count)
            .map(|_| {
                Ok(Layer {
                    cache: alloc(tokens as usize * ROW * format.element_bytes())?,
                    ledger: Ledger::default(),
                })
            })
            .collect::<Result<_>>()?;
        let value = Self {
            pointer: guard.as_raw() as usize,
            actor: thread::current().id(),
            rank,
            tokens,
            scratch_tokens: 0,
            max_rows,
            module,
            ops,
            format,
            fp8,
            rope,
            _stream: stream.clone(),
            layers,
            layer_count,
            joined: alloc(max_rows * 64 * ROW * format.element_bytes())?,
            positions: alloc(max_rows * 8)?,
            locations: alloc(max_rows * 8)?,
            flags: alloc(4)?,
            stage: DeviceBuf::alloc_pinned(STAGE).map_err(error)?,
            staged: Event::new_disable_timing().map_err(error)?,
            staged_pending: false,
            identity: None,
            poisoned: false,
        };
        drop(guard);
        Ok(value)
    }
    fn check(&self, stream: &Stream) -> Result<()> {
        self.module.check_owner()?;
        if let Some(fp8) = &self.fp8 {
            fp8.module.check_owner()?;
        }
        if self.poisoned
            || current_device_index() != i32::from(self.rank)
            || self.actor != thread::current().id()
            || self.pointer != stream.as_raw() as usize
            || CaptureGuard::refuses(stream).map_err(error)?
        {
            return Err(error("poisoned, foreign or captured main cache owner"));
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
                eprintln!("serving-mla: unknown staged upload completion; aborting with all owners live");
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
        if sync_kernel_writes(stream, "main MLA final reader").is_err() {
            eprintln!("serving-mla: unknown completion; aborting with all owners live");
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
        let last = self.layer_count
            .checked_sub(1)
            .filter(|&last| last > 0)
            .ok_or_else(|| error("a last-layer step needs more than one layer"))?;
        let mut step = unsafe { self.begin(stream, plan)? };
        step.next_layer = last;
        Ok(step)
    }
    /// Bind one exact immutable plan to the actual resident pool.
    ///
    /// # Safety
    /// The actual arena and ownership objects must stay alive at stable addresses
    /// until this runtime is dropped. Only their real generation protocol may
    /// mutate them between steps. Every reader must be submitted on this stream.
    pub unsafe fn begin<'r, 'p, 'a, D: ArenaDevice>(
        &'r mut self,
        stream: &'p Stream,
        plan: &'p PackedBatch<'a, D>,
    ) -> Result<Step<'r, 'p, 'a, D>> {
        let rope_source = unsafe { self.stage_plan(stream, plan)? };
        Ok(Step {
            runtime: self,
            stream,
            plan,
            next_layer: 0,
            rope_source,
        })
    }
    /// A DFly draft pass over `plan` (one draft block per request): it appends the draft
    /// layers' KV rows into the caches of `layers` (the target layers whose KV each draft layer
    /// shares, in draft-layer order) at the block's positions, past every committed prefix, and
    /// commits nothing (the next step overwrites those rows).
    ///
    /// # Safety
    /// As [`Self::begin`].
    pub unsafe fn begin_draft<'r, 'p, 'a, D: ArenaDevice>(
        &'r mut self,
        stream: &'p Stream,
        plan: &'p PackedBatch<'a, D>,
        layers: &[u16],
    ) -> Result<DraftStep<'r, 'p, 'a, D>> {
        draft_layers_ok(layers, self.layer_count)?;
        let rank = usize::from(self.rank);
        if plan.rank_rows()[rank].is_empty()
            || plan.sequences()[plan.rank_sequences()[rank].clone()]
                .iter()
                .any(|s| s.phase != crate::serving_batch::RequestPhase::DraftBlock)
        {
            return Err(error("a draft pass runs draft blocks only, and at least one"));
        }
        let rope_source = unsafe { self.stage_plan(stream, plan)? };
        Ok(DraftStep {
            runtime: self,
            stream,
            plan,
            layers: layers.to_vec(),
            next: 0,
            rope_source,
        })
    }
    /// The host half of a step's start: the plan's locations, positions and the status word
    /// staged on `stream`, the arena identity bound. Returns the RoPE table the step reads.
    unsafe fn stage_plan<D: ArenaDevice>(&mut self, stream: &Stream, plan: &PackedBatch<'_, D>) -> Result<RopeSource> {
        self.check(stream)?;
        self.wait_staged();
        let arena = plan.arena(usize::from(self.rank))?;
        let identity = (
            std::ptr::from_ref(arena) as usize,
            std::ptr::from_ref(plan.ownership()) as usize,
        );
        if self.identity.is_some_and(|old| old != identity) {
            return Err(error("actual arena or ownership object was replaced"));
        }
        if arena.geometry().block_tokens != 128
            || !crate::cp_plan::cache_extent_matches(arena.geometry().blocks, self.scratch_tokens, self.tokens)
        {
            return Err(error(
                "actual local arena and main cache physical extents differ",
            ));
        }
        let rows = &plan.rows()[plan.rank_rows()[usize::from(self.rank)].clone()];
        if rows.len() > self.max_rows {
            return Err(error("plan exceeds cold query row capacity"));
        }
        for row in rows {
            if row.position >= self.rope.positions()
                || row.rope.iter().any(|&p| p >= self.rope.positions())
                || row.local_token_location >= self.tokens
            {
                return Err(error(
                    "plan position or local token location exceeds backing allocation",
                ));
            }
        }
        let locations: Vec<_> = rows
            .iter()
            .flat_map(|x| i64::from(x.local_token_location).to_le_bytes())
            .collect();
        // The rope position of each row, apart from its KV location: the sequence position for
        // text (the same bytes as before mRoPE), plus the request's delta after an image; a step
        // with an image pad row reads the step's own table at `arange(rows)`, staged once in the
        // shared RoPE owner for this runtime and the DSA runtime. Either way `rows * 8` bytes.
        let rope = unsafe { self.rope.stage_step(stream, rows, plan.mode())? };
        let positions = rope.positions;
        let result = (|| {
            if !rows.is_empty() {
                h2d_async(&mut self.locations, 0, &locations, &self.stage, 0, stream)
                    .map_err(error)?;
                h2d_async(
                    &mut self.positions,
                    0,
                    &positions,
                    &self.stage,
                    MAX_ROWS * 8,
                    stream,
                )
                .map_err(error)?;
            }
            h2d_async(
                &mut self.flags,
                0,
                &[0; 4],
                &self.stage,
                MAX_ROWS * 16,
                stream,
            )
            .map_err(error)?;
            Ok(())
        })();
        if let Err(e) = result.and_then(|()| self.mark_staged(stream)) {
            // A failed async copy may still leave earlier uploads in flight.
            self.drain(stream);
            self.poisoned = true;
            return Err(e);
        }
        self.identity = Some(identity);
        Ok(rope.source)
    }
    pub fn cache_tokens(&self) -> u32 {
        self.tokens
    }
    /// Keeps the allocation's last `tokens` slots as the scratch region of a pooled prefill: the
    /// arena then has the slots before them. Only before the first step; never called with
    /// pooling off.
    pub(crate) fn set_scratch_tokens(&mut self, tokens: u32) -> Result<()> {
        if self.identity.is_some() || !crate::cp_plan::scratch_fits(tokens, self.tokens) {
            return Err(error("the main cache's scratch region is refused"));
        }
        self.scratch_tokens = tokens;
        Ok(())
    }
    /// The row copies of a pooled step's exchange (`cp_runtime`): the FP8 cache's gather and its
    /// checked and prechecked stores, at most the runtime's rows a call. Refused without the gather
    /// or the prechecked store, or for a BF16 cache.
    pub(crate) fn exchange_copies(&self) -> Result<crate::cp_runtime::MainCopies> {
        match (self.ops.gather, self.ops.store_prechecked, self.format) {
            (Some(gather), Some(prechecked), MainCacheFormat::Fp8E4m3) => Ok(crate::cp_runtime::MainCopies {
                gather: gather as usize,
                store: self.ops.store as usize,
                store_prechecked: prechecked as usize,
                max_rows: self.max_rows,
            }),
            _ => Err(error("the pooled exchange needs the FP8 cache, its gather and its prechecked store")),
        }
    }
    /// Device base address of every layer's KV rows (token slot `s` at `base + s * row_bytes`),
    /// and the row size: the host tier copies whole pages of them.
    pub fn layer_bases(&self) -> (Vec<u64>, u32) {
        let bases = self.layers.iter().map(|layer| layer.cache.ptr() as u64).collect();
        (bases, (ROW * self.format.element_bytes()) as u32)
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        if self.actor != thread::current().id() || current_device_index() != i32::from(self.rank) {
            eprintln!("serving-mla: foreign final owner; aborting with all owners live");
            std::process::abort();
        }
        self.drain(&Stream::from_raw(self.pointer as Raw));
    }
}
pub struct Step<'r, 'p, 'a, D> {
    runtime: &'r mut Runtime,
    stream: &'p Stream,
    plan: &'p PackedBatch<'a, D>,
    next_layer: usize,
    /// The table this step's RoPE consumers read (the full table, or the step's own).
    rope_source: RopeSource,
}
/// Caller-owned projection results, before main RoPE is applied.
pub struct Projection<'a> {
    pub query: &'a mut DeviceBuf,
    pub kv_projection: &'a mut DeviceBuf,
    pub normalized_latent: &'a DeviceBuf,
    /// Head-major `[64, rows, 512]`, exactly the existing absorbed-Q BMM layout.
    pub absorbed_nope: &'a DeviceBuf,
}
/// Read-only same-stream inputs for the actual attention consumer.
pub struct View<'a> {
    owner: &'a Runtime,
    plan_identity: usize,
    cache: &'a DeviceBuf,
    query: &'a DeviceBuf,
    stream: usize,
    rows: usize,
    layer: u16,
}
impl View<'_> {
    pub(crate) fn batch_identity(&self) -> usize {
        self.plan_identity
    }
    pub(crate) fn format(&self) -> MainCacheFormat {
        self.owner.format
    }
    pub(crate) fn cache_tokens(&self) -> u32 {
        self.owner.tokens
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn layer(&self) -> u16 {
        self.layer
    }
    /// # Safety
    /// Submit every consumer on this exact stream before releasing the view.
    /// Neither non-owning buffers nor retained graphs may escape this borrow.
    pub unsafe fn buffers(&self, stream: &Stream) -> Result<(&DeviceBuf, &DeviceBuf)> {
        self.owner.check(stream)?;
        if stream.as_raw() as usize != self.stream {
            return Err(error("foreign attention consumer stream"));
        }
        Ok((self.cache, self.query))
    }
}
fn projections_heads(rows: usize, heads: usize, buffers: [&DeviceBuf; 4], device: i32) -> Result<()> {
    let sizes = [
        rows * heads * 256 * 2,
        rows * 576 * 2,
        rows * 512 * 2,
        rows * heads * 512 * 2,
    ];
    let mut extents = Vec::with_capacity(4);
    for (b, size) in buffers.into_iter().zip(sizes) {
        let p = b.ptr() as usize;
        if b.device() != device || b.bytes() < size || p == 0 || !p.is_multiple_of(16) {
            return Err(error("projection extent, alignment or device refused"));
        }
        let end = p
            .checked_add(b.bytes())
            .ok_or_else(|| error("projection pointer extent overflow"))?;
        if extents.iter().any(|&(a, z)| p < z && a < end) {
            return Err(error("projection inputs overlap before the first launch"));
        }
        extents.push((p, end));
    }
    Ok(())
}
#[cfg(test)]
fn projections(rows: usize, buffers: [&DeviceBuf; 4], device: i32) -> Result<()> {
    projections_heads(rows, 64, buffers, device)
}
/// The device half of one layer's append: the main RoPE (or the fused FP8 Q/K preparation)
/// over the step's rows and the cache append of their KV into `layer`'s cache at the staged
/// locations. `prechecked_locations`: an earlier append of the same step already checked the
/// locations (the cheaper append without the check, when the leaf has it). A failure poisons
/// the runtime.
///
/// # Safety
/// As [`Step::layer`].
unsafe fn append(
    runtime: &mut Runtime,
    stream: &Stream,
    rope_source: RopeSource,
    layer: u16,
    rows: usize,
    input: &Projection<'_>,
    prechecked_locations: bool,
) -> Result<()> {
    // No wait before the fused RoPE quantizer: it is launched with programmatic
    // dependent launch, and the prebuilt kernel's third SASS instruction (after two
    // constant-bank loads, no global access) is ACQBULK, i.e. griddepcontrol.wait, so
    // it reads nothing before its predecessor has completed (leaf sha fa2c44c8).
    let r = &*runtime;
    let heads = if usize::from(layer) >= LAYERS || crate::hy4f_contract::is_dsa_layer(usize::from(layer)) {
        crate::hy4f_contract::DSA_HEADS
    } else {
        crate::hy4f_contract::SWA_HEADS
    };
    let (table, context) = unsafe { r.rope.kernel_table_for_layer(stream, rope_source, layer)? };
    let rope = buffer(table);
    let args = RopeArgs {
        stream: stream.as_raw(),
        rows: rows as u32,
        context,
        query: buffer(input.query),
        kv: buffer(input.kv_projection),
        positions: buffer(&r.positions),
        rope,
    };
    let concat = ConcatArgs {
        stream: args.stream,
        rows: args.rows,
        reserved: 0,
        absorbed: buffer(input.absorbed_nope),
        query: args.query,
        output: buffer(&r.joined),
    };
    let raw = buffer(input.kv_projection);
    let mut store = StoreArgs {
        stream: args.stream,
        rows: args.rows,
        tokens: r.tokens,
        element_bytes: 2,
        reserved: 0,
        latent_stride: 512,
        rope_stride: 576,
        latent: buffer(input.normalized_latent),
        rope: Buffer {
            data: unsafe { raw.data.cast::<u8>().add(1024).cast() },
            bytes: raw.bytes - 1024,
        },
        locations: buffer(&r.locations),
        cache: buffer(&r.layers[usize::from(layer)].cache),
        status: buffer(&r.flags),
    };
    if let Some(fp8) = &r.fp8 {
        let base = buffer(&fp8.staging);
        store.element_bytes = 1;
        store.latent_stride = 512;
        store.rope_stride = 64;
        store.latent = Buffer {
            data: base.data,
            bytes: (rows * 512) as u64,
        };
        store.rope = Buffer {
            data: unsafe { base.data.cast::<u8>().add(rows * 512).cast() },
            bytes: (rows * 64) as u64,
        };
    }
    let result = (|| {
        if let Some(fp8) = &r.fp8 {
            let fp8_args = Fp8Args {
                stream: args.stream,
                rows: args.rows,
                context: args.context,
                query: args.query,
                kv: args.kv,
                latent: buffer(input.normalized_latent),
                absorbed: buffer(input.absorbed_nope),
                positions: args.positions,
                rope: args.rope,
                query_output: buffer(&r.joined),
                kv_output: buffer(&fp8.staging),
            };
            let code = if let Some(prepare_heads) = fp8.prepare_heads {
                unsafe { prepare_heads(&fp8_args, heads) }
            } else if heads == 64 {
                unsafe { (fp8.prepare)(&fp8_args) }
            } else {
                return Err(error("libcapacity_fp8_main.so lacks hy4f_capacity_fp8_main_heads for 32-head layers"));
            };
            if code != 0 {
                return Err(error(format!("original fused FP8 Q/K returned {code}")));
            }
        } else {
            let code = if let Some(rope_heads) = r.ops.rope_heads {
                unsafe { rope_heads(&args, heads) }
            } else if heads == 64 {
                unsafe { (r.ops.rope)(&args) }
            } else {
                return Err(error("libmain_mla.so lacks hy4f_capacity_main_rope_heads for 32-head layers"));
            };
            if code != 0 {
                return Err(error(format!("main RoPE returned {code}")));
            }
            let code = if let Some(concat_heads) = r.ops.concat_heads {
                unsafe { concat_heads(&concat, heads) }
            } else if heads == 64 {
                unsafe { (r.ops.concat)(&concat) }
            } else {
                return Err(error("libmain_mla.so lacks hy4f_capacity_main_concat_heads for 32-head layers"));
            };
            if code != 0 {
                return Err(error(format!("absorbed Q concat returned {code}")));
            }
        }
        let store_append = match r.ops.store_prechecked {
            Some(prechecked) if prechecked_locations => prechecked,
            _ => r.ops.store,
        };
        let code = unsafe { store_append(&store) };
        if code != 0 {
            return Err(error(format!("cache append returned {code}")));
        }
        Ok(())
    })();
    // No wait after the append: its readers (DSA K store, sparse decode) run on the
    // same stream, and the sparse decode is preceded by its own drain.
    if let Err(e) = result {
        runtime.poisoned = true;
        return Err(e);
    }
    Ok(())
}
/// Every local sequence's ledger prefix for `layer`, checked against the ledger: (slot,
/// prefix, end, speculative rows) for the commit after the append.
fn checked_prefixes<D: ArenaDevice>(
    runtime: &Runtime,
    plan: &PackedBatch<'_, D>,
    layer: u16,
) -> Result<Vec<(u32, Prefix, u32, u32)>> {
    let rank = usize::from(runtime.rank);
    let mut prefixes = Vec::new();
    // A pooled step's foreign sequences hold no slot here: their rows go to the scratch region,
    // which no ledger tracks. A local sequence that received rows starts from its committed prefix.
    for sequence in plan.sequences()[plan.rank_sequences()[rank].clone()].iter().filter(|s| s.foreign.is_none()) {
        let live = plan
            .arena(rank)?
            .pool()
            .owned(sequence.slot)
            .ok_or_else(|| error("missing live request slot"))?;
        let prefix = Prefix {
            request: sequence.request_id,
            epoch: sequence.epoch,
            blocks: live.blocks.clone(),
            length: sequence.committed(),
        };
        runtime.layers[usize::from(layer)]
            .ledger
            .check(sequence.slot, &prefix)?;
        let end = plan.rows()[sequence.rows.end - 1].causal_len;
        let speculative = sequence.speculative_rows();
        prefixes.push((sequence.slot, prefix, end, speculative));
    }
    // Local requests that only received rows in a pooled step.
    for span in plan.received_only() {
        let live = plan
            .arena(rank)?
            .pool()
            .owned(span.slot)
            .ok_or_else(|| error("missing live request slot"))?;
        let prefix = Prefix { request: span.request_id, epoch: span.epoch, blocks: live.blocks.clone(), length: span.from };
        runtime.layers[usize::from(layer)].ledger.check(span.slot, &prefix)?;
        prefixes.push((span.slot, prefix, span.to, 0));
    }
    Ok(prefixes)
}
impl<D: ArenaDevice> Step<'_, '_, '_, D> {
    /// A view of `layer`'s main cache allocation (not owning it) and its slots, for the pooled
    /// exchange of that layer.
    pub(crate) fn cache_view(&self, layer: u16) -> Result<(DeviceBuf, u32)> {
        let cache = &self.runtime.layers.get(usize::from(layer)).ok_or_else(|| error("no such main cache layer"))?.cache;
        Ok((DeviceBuf::from_dev_ptr(cache.ptr().cast_mut(), cache.bytes()), self.runtime.tokens))
    }
    /// Prepare one actual model layer and publish only a completed cache append.
    ///
    /// # Safety
    /// The inputs and their complete backing allocations must stay alive until
    /// this method completes. They must contain the actual upstream projection,
    /// RMS-normalized latent and absorbed-Q results for this plan's packed rows.
    /// Apply once: BF16 rotates Q/KV in place; FP8 preserves the unrotated inputs.
    pub unsafe fn layer(&mut self, layer: u16, input: Projection<'_>) -> Result<View<'_>> {
        self.runtime.check(self.stream)?;
        if usize::from(layer) != self.next_layer || self.next_layer >= self.runtime.layer_count {
            return Err(error("main layers must execute once in checkpoint order"));
        }
        let rank = usize::from(self.runtime.rank);
        let rows = self.plan.rank_rows()[rank].len();
        if rows == 0 {
            // A rank without rows may still receive rows of its prompts in a pooled step.
            for (slot, prefix, end, speculative) in checked_prefixes(self.runtime, self.plan, layer)? {
                self.runtime.layers[usize::from(layer)].ledger.commit_speculative(slot, prefix, end, speculative);
            }
            self.next_layer += 1;
            return Ok(View {
                owner: self.runtime,
                plan_identity: std::ptr::from_ref(self.plan) as usize,
                cache: &self.runtime.layers[usize::from(layer)].cache,
                query: &self.runtime.joined,
                stream: self.runtime.pointer,
                rows,
                layer,
            });
        }
        let heads = crate::hy4f_contract::layer_heads(usize::from(layer));
        projections_heads(
            rows,
            heads,
            [
                input.query,
                input.kv_projection,
                input.normalized_latent,
                input.absorbed_nope,
            ],
            i32::from(self.runtime.rank),
        )?;
        let prefixes = checked_prefixes(self.runtime, self.plan, layer)?;
        // Every layer of a step appends the same locations into the same status word, so
        // the first layer's append checks them for the whole step.
        unsafe { append(self.runtime, self.stream, self.rope_source, layer, rows, &input, layer != 0)? };
        // The append status word is reset once per step and only ever set by the append
        // kernels, so it is read once in `finish`: any failure still fails this step and
        // poisons the runtime, which then refuses every later step.
        for (slot, prefix, end, speculative) in prefixes {
            self.runtime.layers[usize::from(layer)]
                .ledger
                .commit_speculative(slot, prefix, end, speculative);
        }
        self.next_layer += 1;
        Ok(View {
            owner: self.runtime,
            plan_identity: std::ptr::from_ref(self.plan) as usize,
            cache: &self.runtime.layers[usize::from(layer)].cache,
            query: &self.runtime.joined,
            stream: self.runtime.pointer,
            rows,
            layer,
        })
    }
    /// The host side of [`Self::layer`] for a replayed verify-graph step: the same layer
    /// order and ledger check and commit, with the device work already in the graph.
    pub fn settle_layer(&mut self, layer: u16) -> Result<()> {
        self.runtime.check(self.stream)?;
        if usize::from(layer) != self.next_layer || self.next_layer >= self.runtime.layer_count {
            return Err(error("main layers must settle once in checkpoint order"));
        }
        let rank = usize::from(self.runtime.rank);
        if !self.plan.rank_rows()[rank].is_empty() {
            for (slot, prefix, end, speculative) in checked_prefixes(self.runtime, self.plan, layer)? {
                self.runtime.layers[usize::from(layer)]
                    .ledger
                    .commit_speculative(slot, prefix, end, speculative);
            }
        }
        self.next_layer += 1;
        Ok(())
    }
    /// Record the staged-upload event after a verify-graph launch: the captured record is
    /// a graph node, so the next step must wait for this one instead.
    pub fn mark_replayed(&mut self) -> Result<()> {
        self.runtime.mark_staged(self.stream)
    }
    pub fn finish(self) -> Result<()> {
        if self.next_layer != self.runtime.layer_count {
            return Err(error("incomplete main model layer sequence"));
        }
        self.runtime.drain(self.stream);
        let mut flags = [0; 4];
        if let Err(e) = self.runtime.flags.read(0, &mut flags) {
            self.runtime.poisoned = true;
            return Err(error(e));
        }
        if flags != [0; 4] {
            self.runtime.poisoned = true;
            return Err(error(format!(
                "invalid physical KV append status {} in this step",
                u32::from_le_bytes(flags)
            )));
        }
        Ok(())
    }
}
impl<D> Drop for Step<'_, '_, '_, D> {
    fn drop(&mut self) {
        self.runtime.drain(self.stream);
        if self.next_layer != self.runtime.layer_count {
            self.runtime.poisoned = true;
        }
    }
}

/// The draft layers a draft pass appends to: distinct cache layers of this runtime, one to
/// eight of them.
fn draft_layers_ok(layers: &[u16], layer_count: usize) -> Result<()> {
    if layers.is_empty()
        || layers.len() > 8
        || layers.iter().any(|&layer| usize::from(layer) >= layer_count)
        || layers.iter().enumerate().any(|(i, layer)| layers[..i].contains(layer))
    {
        return Err(error("draft layers must be one to eight distinct cache layers"));
    }
    Ok(())
}
/// A DFly draft pass over the main caches ([`Runtime::begin_draft`]): draft layer `i` appends
/// its KV rows into the cache of `layers[i]`, in order, each once. The ledgers are checked
/// (every block starts at its request's committed prefix) and never committed: the rows lie
/// past every committed prefix and the next step overwrites them.
pub struct DraftStep<'r, 'p, 'a, D> {
    runtime: &'r mut Runtime,
    stream: &'p Stream,
    plan: &'p PackedBatch<'a, D>,
    layers: Vec<u16>,
    next: usize,
    rope_source: RopeSource,
}
impl<D: ArenaDevice> DraftStep<'_, '_, '_, D> {
    /// The rank this pass runs on (its rows are the plan's rows of this rank).
    pub fn rank(&self) -> u8 {
        self.runtime.rank
    }
    /// Draft layer `next`'s append into the cache of `layer` (`layers[next]`), and the view
    /// its sparse attention reads.
    ///
    /// # Safety
    /// As [`Step::layer`].
    pub unsafe fn layer(&mut self, layer: u16, input: Projection<'_>) -> Result<View<'_>> {
        self.runtime.check(self.stream)?;
        if self.layers.get(self.next) != Some(&layer) {
            return Err(error("draft layers must execute once in their given order"));
        }
        let rank = usize::from(self.runtime.rank);
        let rows = self.plan.rank_rows()[rank].len();
        let heads = crate::hy4f_contract::DSA_HEADS as usize;
        projections_heads(
            rows,
            heads,
            [input.query, input.kv_projection, input.normalized_latent, input.absorbed_nope],
            i32::from(self.runtime.rank),
        )?;
        // Checked only: a block starts at its request's committed prefix (or a speculative
        // position the ledger still admits), never inside committed history.
        let _ = checked_prefixes(self.runtime, self.plan, layer)?;
        // The first append of the pass checks the locations for every later one.
        unsafe { append(self.runtime, self.stream, self.rope_source, layer, rows, &input, self.next != 0)? };
        self.next += 1;
        Ok(View {
            owner: self.runtime,
            plan_identity: std::ptr::from_ref(self.plan) as usize,
            cache: &self.runtime.layers[usize::from(layer)].cache,
            query: &self.runtime.joined,
            stream: self.runtime.pointer,
            rows,
            layer,
        })
    }
    /// Host-side layer counter advance for a replayed DFly2 draft CUDA graph.
    pub fn settle_draft_layers(&mut self) {
        self.next = self.layers.len();
    }
    /// After every draft layer: the final drain and the pass's append status.
    pub fn finish(self) -> Result<()> {
        if self.next != self.layers.len() {
            return Err(error("incomplete draft layer sequence"));
        }
        self.runtime.drain(self.stream);
        let mut flags = [0; 4];
        if let Err(e) = self.runtime.flags.read(0, &mut flags) {
            self.runtime.poisoned = true;
            return Err(error(e));
        }
        if flags != [0; 4] {
            self.runtime.poisoned = true;
            return Err(error(format!(
                "invalid physical KV append status {} in this draft pass",
                u32::from_le_bytes(flags)
            )));
        }
        Ok(())
    }
}
impl<D> Drop for DraftStep<'_, '_, '_, D> {
    fn drop(&mut self) {
        self.runtime.drain(self.stream);
        if self.next != self.layers.len() {
            self.runtime.poisoned = true;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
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
    fn abi_and_resident_budget_are_exact() {
        assert_eq!(std::mem::size_of::<RopeArgs>(), 80);
        assert_eq!(std::mem::size_of::<ConcatArgs>(), 64);
        assert_eq!(std::mem::size_of::<StoreArgs>(), 120);
        assert_eq!(
            required_bytes(8192, 1024).unwrap(),
            8192 * 576 * 2 * LAYERS + 1024 * 64 * 576 * 2 + 1024 * 16 + 4 + STAGE
        );
        for (tokens, rows) in [(0, 1), (127, 1), (MAX_POOL_TOKENS + 128, 1), (128, 0), (128, MAX_ROWS + 1)] {
            assert!(required_bytes(tokens, rows).is_err());
        }
    }
    #[test]
    fn fp8_budget_and_abi_preserve_one_resident_cache() {
        assert_eq!(std::mem::size_of::<Fp8Args>(), 144);
        assert_eq!(std::mem::offset_of!(Fp8Args, query), 16);
        for (tokens, rows) in [(128, 1), (8192, 1024), (1048576, 1024)] {
            let metadata = rows * 16 + 4 + STAGE;
            let expected = tokens as usize * 576 * LAYERS + rows * 64 * 576 + rows * 576 + metadata;
            assert_eq!(required_bytes_fp8(tokens, rows).unwrap(), expected);
            assert_eq!(
                required_bytes(tokens, rows).unwrap(),
                required_bytes_for(tokens, rows, MainCacheFormat::Bf16, LAYERS).unwrap()
            );
            assert!(
                required_bytes_fp8(tokens, rows).unwrap() < required_bytes(tokens, rows).unwrap()
            );
        }
        for (tokens, rows) in [(0, 1), (127, 1), (MAX_POOL_TOKENS + 128, 1), (128, 0), (128, MAX_ROWS + 1)] {
            assert!(required_bytes_fp8(tokens, rows).is_err());
        }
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
    /// A DFly draft block starts at the anchor, the prefix the verify before it committed
    /// (its bonus row and 0 to 5 accepted drafts); a draft pass only checks the ledger, so
    /// the next verify at that same anchor is still admitted, as after a prefill step.
    #[test]
    fn a_draft_block_at_the_anchor_passes_the_ledger_and_leaves_it_unchanged() {
        let mut ledger = Ledger::default();
        let p = Prefix { request: 8, epoch: 1, blocks: vec![3, 7], length: 0 };
        // A verify of [bonus, five drafts] wrote rows 200..206; its five drafts are speculative.
        ledger.commit_speculative(0, p.clone(), 206, 5);
        for accepted in 0..=5u32 {
            let anchor = 201 + accepted;
            let block = Prefix { length: anchor, ..p.clone() };
            ledger.check(0, &block).unwrap();
            // Nothing committed by the draft pass: the next verify at the anchor still passes.
            ledger.check(0, &block).unwrap();
        }
        assert!(ledger.check(0, &Prefix { length: 200, ..p.clone() }).is_err());
        assert!(ledger.check(0, &Prefix { length: 207, ..p.clone() }).is_err());
        // After a prefill of 300 rows (nothing speculative) the block starts at 300 only.
        ledger.commit(0, p.clone(), 300);
        ledger.check(0, &Prefix { length: 300, ..p.clone() }).unwrap();
        assert!(ledger.check(0, &Prefix { length: 299, ..p }).is_err());
        // The draft layers: distinct cache layers of the runtime, one to eight.
        draft_layers_ok(&[61, 65, 69, 73, 77], 78).unwrap();
        assert!(draft_layers_ok(&[], 78).is_err());
        assert!(draft_layers_ok(&[61, 61], 78).is_err());
        assert!(draft_layers_ok(&[78], 78).is_err());
        assert!(draft_layers_ok(&[0, 1, 2, 3, 4, 5, 6, 7, 8], 78).is_err());
    }
    #[test]
    fn prefix_proof_requires_exact_continuity_and_preserves_old_pages() {
        let mut ledger = Ledger::default();
        let first = Prefix {
            request: 7,
            epoch: 1,
            blocks: vec![4, 9],
            length: 0,
        };
        assert!(
            ledger
                .check(
                    2,
                    &Prefix {
                        length: 1,
                        ..first.clone()
                    }
                )
                .is_err()
        );
        ledger.check(2, &first).unwrap();
        ledger.commit(2, first.clone(), 128);
        let grow = Prefix {
            length: 128,
            blocks: vec![4, 9, 12],
            ..first.clone()
        };
        ledger.check(2, &grow).unwrap();
        for bad in [
            Prefix {
                length: 127,
                ..grow.clone()
            },
            Prefix {
                length: 129,
                ..grow.clone()
            },
            Prefix {
                blocks: vec![9, 4, 12],
                ..grow.clone()
            },
            Prefix {
                request: 8,
                ..grow.clone()
            },
            Prefix {
                epoch: 0,
                ..grow.clone()
            },
            Prefix {
                epoch: 2,
                ..grow.clone()
            },
        ] {
            assert!(ledger.check(2, &bad).is_err());
        }
        ledger
            .check(
                2,
                &Prefix {
                    epoch: 2,
                    length: 0,
                    request: 8,
                    ..first
                },
            )
            .unwrap();
    }
}

#[doc(hidden)]
pub mod qualification;

#[doc(hidden)]
pub mod attention_qualification;

/// Broker-only real-weight projection qualification; no entire model is executed.
///
/// # Safety
/// The process exclusively owns its leased rank for the duration of this call.
pub unsafe fn qualify_projection(
    directory: &Path,
    checkpoint: &Path,
    rank: u8,
    out: &Path,
    hash_library: &Path,
    hash_library_sha: &str,
) -> Result<serde_json::Value> {
    unsafe {
        crate::r5_native_mla::projection::qualification::run(
            directory,
            checkpoint,
            rank,
            out,
            hash_library,
            hash_library_sha,
            0..78,
        )
    }
}
/// CPU-only identity, padding and throughput check for qualification hashing.
pub fn qualify_projection_hash(library: &Path, sha: &str) -> Result<serde_json::Value> {
    crate::r5_native_mla::projection::cpu_hash::preflight(library, sha)
}

/// Run one explicit interval of the full real-weight qualification matrix.
///
/// # Safety
/// The process exclusively owns its leased rank throughout this interval.
pub unsafe fn qualify_projection_interval(
    directory: &Path,
    checkpoint: &Path,
    rank: u8,
    out: &Path,
    hash_library: &Path,
    hash_library_sha: &str,
    selected: std::ops::Range<usize>,
) -> Result<serde_json::Value> {
    unsafe {
        crate::r5_native_mla::projection::qualification::run(
            directory,
            checkpoint,
            rank,
            out,
            hash_library,
            hash_library_sha,
            selected,
        )
    }
}
