//! The device side of a pooled step's per-layer KV exchange ([`crate::cp_exchange`]): a communicator
//! split from the MoE's, one allocation of exchange buffers, and per layer one group of NCCL
//! point-to-point transfers between two kinds of copies, none of them a kernel of this module:
//!
//! - main cache rows (576 B a token) by slot: `libmain_mla.so`'s gather (into the pack buffer) and
//!   store (from staging), the main runtime's own loaded library;
//! - indexer pages and parts of pages: one `cudaMemcpyBatchAsync` call each way.
//!
//! Every copy is a byte copy on the compute stream, ordered after the layer's KV writes and before
//! its readers; nothing is computed. NCCL comes from the `libnccl.so.2` the MoE transport already
//! loaded, the batched copy from the CUDA runtime the process links; both are looked up when the
//! switch is on, so a build or host without them refuses the switch at startup, not a step.
use crate::cp_exchange::{self, Buf, Msg, Piece, RankPlan, PACK_PAGES, PACK_ROWS, PAGE_BYTES, ROW_BYTES, STAGE_PAGES, STAGE_ROWS};
use crate::cp_plan::CP_RANKS;
use crate::serve_sync::{StepSync, StepWord, SyncError};
use crate::{Error, Result};
use hy4f_kernels::host::{d2h_async, device_memory_info, h2d_async, DeviceBuf, Event, Stream};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::time::Duration;

fn error(e: impl std::fmt::Display) -> Error {
    Error::new(format!("cp-runtime: {e}"))
}

extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;
const RTLD_NOLOAD: c_int = 4;

/// A symbol of a library the process has already loaded (`library`), or of the process's global
/// scope (`None`).
fn loaded_symbol(library: Option<&CStr>, name: &CStr) -> Result<*mut c_void> {
    let handle = unsafe {
        dlerror();
        dlopen(library.map_or(std::ptr::null(), CStr::as_ptr), RTLD_NOW | RTLD_NOLOAD)
    };
    let what = library.map_or("the process".to_string(), |l| l.to_string_lossy().into_owned());
    if handle.is_null() {
        return Err(error(format!("{what} is not loaded")));
    }
    let symbol = unsafe { dlsym(handle, name.as_ptr()) };
    if symbol.is_null() {
        return Err(error(format!("{what} has no {}", name.to_string_lossy())));
    }
    Ok(symbol)
}

type Comm = *mut c_void;
type NcclSend = unsafe extern "C" fn(*const c_void, usize, c_int, c_int, Comm, *mut c_void) -> c_int;
type NcclRecv = unsafe extern "C" fn(*mut c_void, usize, c_int, c_int, Comm, *mut c_void) -> c_int;
type NcclGroup = unsafe extern "C" fn() -> c_int;
type NcclSplit = unsafe extern "C" fn(Comm, c_int, c_int, *mut Comm, *mut c_void) -> c_int;
type NcclAbort = unsafe extern "C" fn(Comm) -> c_int;
type NcclAsyncError = unsafe extern "C" fn(Comm, *mut c_int) -> c_int;
/// `ncclInProgress`: a non-blocking communicator's call has not finished yet.
const NCCL_IN_PROGRESS: c_int = 7;
/// [`Exchange::retire`]'s bound on `ncclCommFinalize` and `ncclCommDestroy` together.
pub const RETIRE_TIMEOUT: Duration = Duration::from_secs(60);

/// The step-sync region of this worker's service ([`crate::serve_sync`]), handed over before the
/// runtime opens. A start that falls back meets the other ranks there after its retire: on the
/// host, with no device memory and no communicator of its own. Unset outside the service.
static STARTUP_SYNC: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// Hands the service's step-sync region to a start that may fall back ([`startup_sync`]).
pub fn set_startup_sync(path: &std::path::Path) {
    let _ = STARTUP_SYNC.set(path.to_path_buf());
}

/// This rank's view of the step-sync region for the startup agreement. The agreement's two meetings
/// advance every rank's generation alike, so the service's step exchanges stay in step after it.
pub fn startup_sync(rank: u8) -> Result<StepSync> {
    let path = STARTUP_SYNC
        .get()
        .ok_or_else(|| error("no step-sync region for the startup agreement (pooled prefill falls back under the service only)"))?;
    StepSync::open(path, usize::from(rank), Duration::from_secs(1)).map_err(error)
}

/// One meeting of the startup agreement that did not bring every rank's word.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Missed {
    /// Not every rank arrived within the limit.
    TimedOut,
    /// That rank declared the group failed.
    Failed(u32),
    /// No region to meet in.
    Error(String),
}

/// One word to and from every rank over the step-sync region within `limit`: the startup agreement's
/// meeting (every rank calls it at the same point, the same number of times).
pub fn meet(sync: &mut StepSync, value: u64, limit: Duration) -> std::result::Result<[u64; CP_RANKS], Missed> {
    const _: () = assert!(CP_RANKS == crate::serve_sync::RANKS);
    let word = StepWord { reserved: [value as u32, (value >> 32) as u32, 0, 0], ..StepWord::default() };
    let words = sync.exchange_within(word, limit).map_err(|e| match e {
        SyncError::Timeout { .. } => Missed::TimedOut,
        SyncError::Fatal(rank) => Missed::Failed(rank),
    })?;
    Ok(std::array::from_fn(|r| u64::from(words[r].reserved[0]) | (u64::from(words[r].reserved[1]) << 32)))
}

/// Ends the process at once, without unwinding: a start that falls back and does not go on must
/// not drop the MoE transport, whose teardown waits in a barrier for every rank (some of which
/// may have gone on); the caller has written its lines to stderr.
pub fn exit_now() -> ! {
    unsafe { _exit(1) }
}

extern "C" {
    fn _exit(status: c_int) -> !;
}

/// How [`retire_steps`] ended: the device could not be set (no NCCL call was made), or the last
/// NCCL call it made with that call's status.
#[derive(Debug, PartialEq)]
enum RetireEnd {
    Device(String),
    Nccl(&'static str, c_int),
}

/// The retire thread's calls, in order. This rank's device comes first: a thread of its own
/// targets device 0 until told otherwise, and NCCL's blocking calls save the current device and
/// restore it on the way out, which on device 0 creates a context there for every rank but rank 0
/// (hundreds of MiB each, more with eager module loading), taken from rank 0's free memory. Then
/// `finalize`, polled with `async_error` while it is in progress, and `destroy` once it succeeded.
fn retire_steps(
    device: i32,
    set_device: impl FnOnce(i32) -> std::result::Result<(), String>,
    finalize: impl FnOnce() -> c_int,
    mut async_error: impl FnMut(&mut c_int) -> c_int,
    destroy: impl FnOnce() -> c_int,
) -> RetireEnd {
    if let Err(e) = set_device(device) {
        return RetireEnd::Device(e);
    }
    let mut status = finalize();
    while status == NCCL_IN_PROGRESS {
        std::thread::sleep(Duration::from_millis(1));
        let mut state: c_int = 0;
        let got = async_error(&mut state);
        if got != 0 {
            return RetireEnd::Nccl("ncclCommGetAsyncError", got);
        }
        status = state;
    }
    if status != 0 {
        return RetireEnd::Nccl("ncclCommFinalize", status);
    }
    RetireEnd::Nccl("ncclCommDestroy", destroy())
}

/// Runs `f` on a thread of its own and waits at most `limit` for its value: `None` when it has
/// not finished by then (the thread is left running; the caller ends the process).
fn bounded<T: Send + 'static>(limit: Duration, f: impl FnOnce() -> T + Send + 'static) -> Result<Option<T>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("cp-retire".into())
        .spawn(move || {
            let _ = tx.send(f());
        })
        .map_err(error)?;
    Ok(rx.recv_timeout(limit).ok())
}
type NcclErrorString = unsafe extern "C" fn(c_int) -> *const c_char;
type NcclGetVersion = unsafe extern "C" fn(*mut c_int) -> c_int;
/// `ncclUint8`.
const NCCL_BYTES: c_int = 1;

/// `struct cudaMemcpyAttributes` (CUDA 13): the source access order, the source and destination
/// location hints (type, id) and the flags.
#[repr(C)]
#[derive(Clone, Copy)]
struct CopyAttributes {
    src_access_order: u32,
    src_hint: [i32; 2],
    dst_hint: [i32; 2],
    flags: u32,
}
const _: () = assert!(std::mem::size_of::<CopyAttributes>() == 24);
/// `cudaMemcpySrcAccessOrderStream`: the sources are read in stream order.
const ACCESS_IN_STREAM_ORDER: u32 = 1;
type CopyBatch = unsafe extern "C" fn(
    *const *mut c_void,
    *const *const c_void,
    *const usize,
    usize,
    *mut CopyAttributes,
    *mut usize,
    usize,
    *mut c_void,
) -> c_int;

struct Nccl {
    send: NcclSend,
    recv: NcclRecv,
    group_start: NcclGroup,
    group_end: NcclGroup,
    split: NcclSplit,
    abort: NcclAbort,
    error_string: NcclErrorString,
}

impl Nccl {
    fn open() -> Result<Self> {
        let lib = Some(c"libnccl.so.2");
        unsafe {
            Ok(Self {
                send: std::mem::transmute::<*mut c_void, NcclSend>(loaded_symbol(lib, c"ncclSend")?),
                recv: std::mem::transmute::<*mut c_void, NcclRecv>(loaded_symbol(lib, c"ncclRecv")?),
                group_start: std::mem::transmute::<*mut c_void, NcclGroup>(loaded_symbol(lib, c"ncclGroupStart")?),
                group_end: std::mem::transmute::<*mut c_void, NcclGroup>(loaded_symbol(lib, c"ncclGroupEnd")?),
                split: std::mem::transmute::<*mut c_void, NcclSplit>(loaded_symbol(lib, c"ncclCommSplit")?),
                abort: std::mem::transmute::<*mut c_void, NcclAbort>(loaded_symbol(lib, c"ncclCommAbort")?),
                error_string: std::mem::transmute::<*mut c_void, NcclErrorString>(loaded_symbol(lib, c"ncclGetErrorString")?),
            })
        }
    }
    fn check(&self, status: c_int, what: &str) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        let text = unsafe { CStr::from_ptr((self.error_string)(status)) }.to_string_lossy().into_owned();
        Err(error(format!("{what}: NCCL {status} ({text})")))
    }
}

/// `Hy4fDsaBuffer`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Buffer {
    data: *mut c_void,
    bytes: u64,
}
/// `Hy4fMainGather` (`native/capacity/main_mla.h`).
#[repr(C)]
struct GatherArgs {
    stream: *mut c_void,
    rows: u32,
    cache_tokens: u32,
    element_bytes: u32,
    reserved: u32,
    locations: Buffer,
    cache: Buffer,
    output: Buffer,
    status: Buffer,
}
/// `Hy4fMainStore` (`native/capacity/main_mla.h`).
#[repr(C)]
struct StoreArgs {
    stream: *mut c_void,
    rows: u32,
    cache_tokens: u32,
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
const _: () = assert!(std::mem::size_of::<GatherArgs>() == 88 && std::mem::size_of::<StoreArgs>() == 120);
type Gather = unsafe extern "C" fn(*const GatherArgs) -> i32;
type Store = unsafe extern "C" fn(*const StoreArgs) -> i32;

/// The main runtime's row copies (`serving_mla::Runtime::exchange_copies`): the gather, the
/// checked store and the store without its location check (for every layer after a step's first,
/// whose check already went into the same status word), and the rows one call takes.
#[derive(Clone, Copy)]
pub struct MainCopies {
    pub gather: usize,
    pub store: usize,
    pub store_prechecked: usize,
    pub max_rows: usize,
}

/// The FP8 main cache: one byte per element.
const FP8: u32 = 1;
/// Bytes of the warm-up message to and from every peer at startup.
const WARM_BYTES: usize = 1 << 20;
/// Where the status word comes down in the pinned stage, after the slot lists' room.
const STATUS_AT: usize = (PACK_ROWS + STAGE_ROWS) as usize * 8;
/// Debug-only: with this set to 1, every layer's exchange is bracketed by two timing events and
/// each pooled step reports their sum ([`Exchange::take_timing`]). Events order nothing and copy
/// nothing, so the numbers are the same with it or without.
pub const TIMING_ENV: &str = "HY4F_DEBUG_POOLED_EXCHANGE_TIMING";

/// The split communicator's `ncclConfig_t` fields with the switch on: at most four channels. Its
/// connections' buffers grow with the channels (about 92 MiB a channel per rank, measured; NCCL's
/// default of about 32 channels takes 3.3 GB), and four keep the exchange's measured time near the
/// default's. The bytes come out of the room the pool's rounding leaves under the startup bound;
/// a start without that room falls back to pooled prefill off (`capacity_forward`).
pub const FIXED_COMM_CONFIG: &str = "max_ctas=4";
/// Debug-only: fields of the split communicator's `ncclConfig_t`, as comma-separated `key=value`
/// with keys from [`COMM_CONFIG_KEYS`] (for example `max_ctas=4,split_share=1`), in place of
/// [`FIXED_COMM_CONFIG`]; fields not given are NCCL's defaults. `default` passes no configuration
/// (NCCL's defaults for every field). Unset, [`FIXED_COMM_CONFIG`] applies. Read only when the
/// switch is on; an unknown key, a bad value or an NCCL other than the layout's refuses the start.
pub const COMM_CONFIG_ENV: &str = "HY4F_DEBUG_POOLED_EXCHANGE_COMM";
/// The [`COMM_CONFIG_ENV`] value that passes no configuration.
pub const COMM_CONFIG_DEFAULT: &str = "default";
/// The keys [`COMM_CONFIG_ENV`] takes, each an `ncclConfig_t` field of the same meaning.
pub const COMM_CONFIG_KEYS: [&str; 6] = ["min_ctas", "max_ctas", "split_share", "max_p2p_peers", "cta_policy", "nvls_ctas"];

/// `ncclConfig_t` of NCCL 2.30.7 (`ncclConfig_v23000` in its `nccl.h`), the version the runtime pins.
#[repr(C)]
struct NcclConfig {
    size: usize,
    magic: u32,
    version: u32,
    blocking: c_int,
    cga_cluster_size: c_int,
    min_ctas: c_int,
    max_ctas: c_int,
    net_name: *const c_char,
    split_share: c_int,
    traffic_class: c_int,
    comm_name: *const c_char,
    collnet_enable: c_int,
    cta_policy: c_int,
    shrink_share: c_int,
    nvls_ctas: c_int,
    n_channels_per_net_peer: c_int,
    nvlink_centric_sched: c_int,
    graph_usage_mode: c_int,
    num_rma_ctx: c_int,
    max_p2p_peers: c_int,
    graph_stream_ordering: c_int,
}
const _: () = assert!(std::mem::size_of::<NcclConfig>() == 96);
/// `NCCL_API_MAGIC`.
const NCCL_API_MAGIC: u32 = 0xcafe_beef;
/// `NCCL_VERSION_CODE` of the NCCL whose `ncclConfig_t` [`NcclConfig`] is.
const NCCL_CONFIG_VERSION: u32 = 23007;
/// `NCCL_CONFIG_UNDEF_INT`.
const NCCL_UNDEF_INT: c_int = c_int::MIN;

impl NcclConfig {
    /// `NCCL_CONFIG_INITIALIZER`: every field NCCL's default.
    fn undefined() -> Self {
        Self {
            size: std::mem::size_of::<Self>(),
            magic: NCCL_API_MAGIC,
            version: NCCL_CONFIG_VERSION,
            blocking: NCCL_UNDEF_INT,
            cga_cluster_size: NCCL_UNDEF_INT,
            min_ctas: NCCL_UNDEF_INT,
            max_ctas: NCCL_UNDEF_INT,
            net_name: std::ptr::null(),
            split_share: NCCL_UNDEF_INT,
            traffic_class: NCCL_UNDEF_INT,
            comm_name: std::ptr::null(),
            collnet_enable: NCCL_UNDEF_INT,
            cta_policy: NCCL_UNDEF_INT,
            shrink_share: NCCL_UNDEF_INT,
            nvls_ctas: NCCL_UNDEF_INT,
            n_channels_per_net_peer: NCCL_UNDEF_INT,
            nvlink_centric_sched: NCCL_UNDEF_INT,
            graph_usage_mode: NCCL_UNDEF_INT,
            num_rma_ctx: NCCL_UNDEF_INT,
            max_p2p_peers: NCCL_UNDEF_INT,
            graph_stream_ordering: NCCL_UNDEF_INT,
        }
    }
}

/// The parsed [`COMM_CONFIG_ENV`]: the fields it sets, in the order given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommConfig {
    fields: Vec<(&'static str, i32)>,
}

impl CommConfig {
    /// Parses `key=value,...`: keys from [`COMM_CONFIG_KEYS`], each once; values non-negative
    /// integers (`split_share` 0 or 1).
    pub fn parse(text: &str) -> std::result::Result<Self, String> {
        let mut fields: Vec<(&'static str, i32)> = Vec::new();
        for item in text.split(',') {
            let (key, value) = item.trim().split_once('=').ok_or_else(|| format!("{COMM_CONFIG_ENV}: '{item}' is not key=value"))?;
            let key = COMM_CONFIG_KEYS
                .iter()
                .find(|k| **k == key.trim())
                .ok_or_else(|| format!("{COMM_CONFIG_ENV}: unknown key '{}' (keys: {})", key.trim(), COMM_CONFIG_KEYS.join(", ")))?;
            let value: i32 = value.trim().parse().map_err(|_| format!("{COMM_CONFIG_ENV}: {key} = '{}' is not an integer", value.trim()))?;
            if value < 0 || (*key == "split_share" && value > 1) {
                return Err(format!("{COMM_CONFIG_ENV}: {key} = {value} is out of range"));
            }
            if fields.iter().any(|(k, _)| k == key) {
                return Err(format!("{COMM_CONFIG_ENV}: {key} given twice"));
            }
            fields.push((key, value));
        }
        Ok(Self { fields })
    }

    fn apply(&self, config: &mut NcclConfig) {
        for &(key, value) in &self.fields {
            let field = match key {
                "min_ctas" => &mut config.min_ctas,
                "max_ctas" => &mut config.max_ctas,
                "split_share" => &mut config.split_share,
                "max_p2p_peers" => &mut config.max_p2p_peers,
                "cta_policy" => &mut config.cta_policy,
                "nvls_ctas" => &mut config.nvls_ctas,
                _ => unreachable!("parse admits only COMM_CONFIG_KEYS"),
            };
            *field = value;
        }
    }

    /// The fields as `key=value,...`, for the startup line.
    pub fn label(&self) -> String {
        self.fields.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(",")
    }
}

/// The split's configuration from [`COMM_CONFIG_ENV`]'s value (`None`: unset): the knob's fields,
/// none for [`COMM_CONFIG_DEFAULT`], else [`FIXED_COMM_CONFIG`].
pub fn comm_config(knob: Option<&str>) -> std::result::Result<Option<CommConfig>, String> {
    match knob {
        Some(text) if text.trim() == COMM_CONFIG_DEFAULT => Ok(None),
        Some(text) => CommConfig::parse(text).map(Some),
        None => CommConfig::parse(FIXED_COMM_CONFIG).map(Some),
    }
}

/// One rank's exchange: its communicator, buffers and the current step's plan.
pub struct Exchange {
    nccl: Nccl,
    comm: usize,
    rank: usize,
    /// The device the communicator was split on (this rank's, current on the opening thread):
    /// [`Self::retire`]'s thread targets it before its first NCCL call.
    device: i32,
    /// Bound once the main runtime opens ([`Self::bind`]).
    copies: Option<MainCopies>,
    batch: CopyBatch,
    /// [`cp_exchange::buffer_parts`]: main pack, main staging, indexer pack, indexer staging, gather
    /// slots, store slots.
    buffers: DeviceBuf,
    status: DeviceBuf,
    /// Pinned: the step's slot lists on the way up, then the status word on the way down.
    stage: DeviceBuf,
    plan: RankPlan,
    /// The next step's plan ([`Self::stage_plan`]), uploaded by [`Self::begin_step`].
    pending: Option<RankPlan>,
    /// Whether this step's first store (with its location check) has run.
    checked: bool,
    layers: u32,
    /// Debug-only ([`TIMING_ENV`]): a pair of timing events per exchanged layer, and the last pooled
    /// step's sum of their spans (ms) with its layer count.
    timing: Option<Vec<(Event, Event)>>,
    last_timing: Option<(f64, u32)>,
}

impl Drop for Exchange {
    fn drop(&mut self) {
        if self.comm != 0 && unsafe { (self.nccl.abort)(self.comm as Comm) } != 0 {
            eprintln!("cp-runtime: retiring the exchange communicator failed");
            std::process::abort();
        }
    }
}

fn part(buffers: &DeviceBuf, k: usize) -> (*mut c_void, u64) {
    let (offset, bytes) = cp_exchange::buffer_parts()[k];
    (buffers.ptr_at(offset as usize).cast_mut(), bytes)
}

impl Exchange {
    /// The exchange of rank `rank`: splits a communicator of the eight ranks off `moe_comm` (a
    /// collective: every rank opens it at the same point of its startup), allocates the buffers and
    /// sends a warm-up message to and from every peer, so NCCL's connections and their buffers exist
    /// before the startup bound reads free memory. Logs the buffers' bytes and the device memory
    /// the rest took (the communicator, its connections and the allocations' rounding). The main
    /// cache's row copies come later ([`Self::bind`]).
    ///
    /// # Safety
    /// `moe_comm` is the live `ncclComm_t` of the eight ranks on this rank's device and thread.
    pub unsafe fn open(moe_comm: usize, rank: u8, stream: &Stream) -> Result<Self> {
        if moe_comm == 0 || usize::from(rank) >= CP_RANKS {
            return Err(error("no MoE communicator or a rank out of range"));
        }
        let nccl = Nccl::open()?;
        let batch = unsafe { std::mem::transmute::<*mut c_void, CopyBatch>(loaded_symbol(None, c"cudaMemcpyBatchAsync")?) };
        let comm_config = match std::env::var(COMM_CONFIG_ENV) {
            Ok(text) => comm_config(Some(&text)).map_err(error)?,
            Err(std::env::VarError::NotPresent) => comm_config(None).map_err(error)?,
            Err(e) => return Err(error(format!("{COMM_CONFIG_ENV}: {e}"))),
        };
        let mut config = NcclConfig::undefined();
        let config_ptr = match &comm_config {
            Some(c) => {
                let get_version = unsafe { std::mem::transmute::<*mut c_void, NcclGetVersion>(loaded_symbol(Some(c"libnccl.so.2"), c"ncclGetVersion")?) };
                let mut version: c_int = 0;
                nccl.check(unsafe { get_version(&mut version) }, "ncclGetVersion")?;
                if version as u32 != NCCL_CONFIG_VERSION {
                    return Err(error(format!("{COMM_CONFIG_ENV} needs NCCL {NCCL_CONFIG_VERSION}'s ncclConfig_t; the loaded NCCL is {version}")));
                }
                c.apply(&mut config);
                (&mut config as *mut NcclConfig).cast::<c_void>()
            }
            None => std::ptr::null_mut(),
        };
        let (free_before, _) = device_memory_info().map_err(error)?;
        let mut comm: Comm = std::ptr::null_mut();
        nccl.check(unsafe { (nccl.split)(moe_comm as Comm, 0, c_int::from(rank), &mut comm, config_ptr) }, "ncclCommSplit")?;
        let mut exchange = Self {
            nccl,
            comm: comm as usize,
            rank: usize::from(rank),
            device: hy4f_kernels::host::current_device_index(),
            copies: None,
            batch,
            buffers: DeviceBuf::alloc(cp_exchange::buffer_bytes() as usize).map_err(error)?,
            status: DeviceBuf::alloc(4).map_err(error)?,
            stage: DeviceBuf::alloc_pinned(STATUS_AT + 16).map_err(error)?,
            plan: RankPlan::default(),
            pending: None,
            checked: false,
            layers: 0,
            timing: (std::env::var(TIMING_ENV).as_deref() == Ok("1")).then(Vec::new),
            last_timing: None,
        };
        exchange.warm(stream)?;
        let (free_after, _) = device_memory_info().map_err(error)?;
        eprintln!(
            "HY4F_POOLED_PREFILL_EXCHANGE rank={rank} buffer_bytes={} communicator_bytes={} timing={} comm_config={}",
            cp_exchange::buffer_bytes(),
            free_before.saturating_sub(free_after).saturating_sub(cp_exchange::buffer_bytes() + 4),
            u8::from(exchange.timing.is_some()),
            comm_config.as_ref().map_or_else(|| "default".to_string(), CommConfig::label)
        );
        Ok(exchange)
    }

    /// The main cache's row copies.
    ///
    /// # Safety
    /// `copies` are `libmain_mla.so` entries of the main runtime, which outlives the exchange.
    pub unsafe fn bind(&mut self, copies: MainCopies) -> Result<()> {
        if copies.max_rows == 0 || self.copies.is_some() {
            return Err(error("no main copy rows, or the copies are bound already"));
        }
        self.copies = Some(copies);
        Ok(())
    }

    /// Drops the current and the next step's plans (a step that is not pooled, or one that failed).
    pub fn clear(&mut self) {
        self.plan = RankPlan::default();
        self.pending = None;
    }

    /// The next step's plan, uploaded when that step begins on its stream.
    pub fn stage_plan(&mut self, plan: RankPlan) {
        self.pending = Some(plan);
    }

    /// Retires the communicator together with the other ranks, after the same decision on every
    /// rank (the startup bound's agreed fallback). `ncclCommFinalize` returns once the communicator
    /// is quiet on every rank, so that no rank frees its part while a peer's last exchange still
    /// runs; `ncclCommDestroy` then frees this rank's part. The drop's `ncclCommAbort` stays for
    /// the error and exit paths, where a peer may never get here. `Ok(false)`: the two calls have
    /// not returned within `limit` (a rank that never got here); the communicator is left to the
    /// running call and the caller ends the process. A failed finalize leaves the communicator to
    /// the drop. The three entry points are looked up here, so a start that fits never touches them.
    /// The calls run on a thread of their own, which targets this rank's device before anything
    /// else ([`retire_steps`]); a device that cannot be set leaves the communicator to the drop.
    pub fn retire(mut self, limit: Duration) -> Result<bool> {
        let lib = Some(c"libnccl.so.2");
        let (finalize, destroy, async_error) = unsafe {
            (
                std::mem::transmute::<*mut c_void, NcclAbort>(loaded_symbol(lib, c"ncclCommFinalize")?),
                std::mem::transmute::<*mut c_void, NcclAbort>(loaded_symbol(lib, c"ncclCommDestroy")?),
                std::mem::transmute::<*mut c_void, NcclAsyncError>(loaded_symbol(lib, c"ncclCommGetAsyncError")?),
            )
        };
        let (comm, device) = (self.comm, self.device);
        let finished = bounded(limit, move || {
            let comm = comm as Comm;
            retire_steps(
                device,
                |d| hy4f_kernels::host::set_device(d).map_err(|e| e.to_string()),
                || unsafe { finalize(comm) },
                |state| unsafe { async_error(comm, state) },
                || unsafe { destroy(comm) },
            )
        })?;
        match finished {
            None => {
                // The running call still holds the communicator: no abort under it.
                self.comm = 0;
                Ok(false)
            }
            Some(RetireEnd::Device(e)) => Err(error(format!("the retire thread's cudaSetDevice({device}): {e}"))),
            Some(RetireEnd::Nccl(call, status)) => {
                if call == "ncclCommDestroy" {
                    self.comm = 0;
                }
                self.nccl.check(status, call).map(|()| true)
            }
        }
    }

    /// Every rank's shortfall under its startup bound with the exchange in place (0: it fits),
    /// in rank order, this rank's `short` included: one group of eight bytes to and from every
    /// peer, waited for. A collective: every rank calls it at the same point of its startup, after
    /// reading free memory against the bound.
    pub fn share_shortfall(&mut self, stream: &Stream, short: u64) -> Result<[u64; CP_RANKS]> {
        let (send_at, _) = cp_exchange::buffer_parts()[0];
        let (recv_at, _) = cp_exchange::buffer_parts()[1];
        let (send, _) = part(&self.buffers, 0);
        let (recv, _) = part(&self.buffers, 1);
        let s = stream.as_raw();
        h2d_async(&mut self.buffers, send_at as usize, &short.to_le_bytes(), &self.stage, 0, stream).map_err(error)?;
        let n = &self.nccl;
        let comm = self.comm as Comm;
        n.check(unsafe { (n.group_start)() }, "ncclGroupStart")?;
        let mut posted = Ok(());
        for peer in (0..CP_RANKS).filter(|&p| p != self.rank) {
            let at = unsafe { recv.cast::<u8>().add(peer * 8) }.cast();
            let peer = peer as c_int;
            posted = posted
                .and_then(|()| n.check(unsafe { (n.send)(send, 8, NCCL_BYTES, peer, comm, s) }, "ncclSend"))
                .and_then(|()| n.check(unsafe { (n.recv)(at, 8, NCCL_BYTES, peer, comm, s) }, "ncclRecv"));
        }
        let ended = n.check(unsafe { (n.group_end)() }, "ncclGroupEnd");
        posted.and(ended)?;
        d2h_async(&self.stage, 0, &self.buffers, recv_at as usize, CP_RANKS * 8, stream).map_err(error)?;
        crate::forward_device::sync_kernel_writes(stream, "the pooled exchange's startup fit").map_err(error)?;
        let bytes = self.stage.host_bytes().ok_or_else(|| error("the pinned stage has no host view"))?;
        let mut all = [0u64; CP_RANKS];
        for (r, v) in all.iter_mut().enumerate() {
            *v = if r == self.rank { short } else { u64::from_le_bytes(bytes[r * 8..r * 8 + 8].try_into().unwrap()) };
        }
        Ok(all)
    }

    /// One group of a message to and from every peer, waited for.
    fn warm(&mut self, stream: &Stream) -> Result<()> {
        let (send, _) = part(&self.buffers, 0);
        let (recv, _) = part(&self.buffers, 1);
        let s = stream.as_raw();
        let n = &self.nccl;
        let comm = self.comm as Comm;
        n.check(unsafe { (n.group_start)() }, "ncclGroupStart")?;
        let mut posted = Ok(());
        // Each peer's message lands in its own part of the staging rows.
        const _: () = assert!(CP_RANKS * WARM_BYTES <= STAGE_ROWS as usize * ROW_BYTES as usize);
        for peer in (0..CP_RANKS).filter(|&p| p != self.rank) {
            let at = unsafe { recv.cast::<u8>().add(peer * WARM_BYTES) }.cast();
            let peer = peer as c_int;
            posted = posted
                .and_then(|()| n.check(unsafe { (n.send)(send, WARM_BYTES, NCCL_BYTES, peer, comm, s) }, "ncclSend"))
                .and_then(|()| n.check(unsafe { (n.recv)(at, WARM_BYTES, NCCL_BYTES, peer, comm, s) }, "ncclRecv"));
        }
        let ended = n.check(unsafe { (n.group_end)() }, "ncclGroupEnd");
        posted.and(ended)?;
        crate::forward_device::sync_kernel_writes(stream, "the pooled exchange's warm-up").map_err(error)
    }

    /// Begins a step on `stream` with the staged plan (none: the step moves nothing): uploads its
    /// slot lists and clears the status word. A plan beyond the buffers is refused (the planner
    /// never makes one, [`cp_exchange::fits`]).
    pub fn begin_step(&mut self, stream: &Stream) -> Result<()> {
        let plan = self.pending.take().unwrap_or_default();
        self.checked = false;
        self.layers = 0;
        if plan.is_empty() {
            self.plan = plan;
            return Ok(());
        }
        if plan.gather.len() > PACK_ROWS as usize
            || plan.store.len() > STAGE_ROWS as usize
            || plan.k_pack_bytes > u64::from(PACK_PAGES) * PAGE_BYTES
            || plan.k_stage_bytes > u64::from(STAGE_PAGES) * PAGE_BYTES
        {
            return Err(error("a step's exchange beyond its buffers"));
        }
        let encode = |slots: &[u32]| slots.iter().flat_map(|&s| i64::from(s).to_le_bytes()).collect::<Vec<u8>>();
        let (gather, store) = (encode(&plan.gather), encode(&plan.store));
        let (g_at, _) = cp_exchange::buffer_parts()[4];
        let (s_at, _) = cp_exchange::buffer_parts()[5];
        let mut at = 0;
        for (offset, body) in [(g_at as usize, gather.as_slice()), (s_at as usize, store.as_slice())] {
            if !body.is_empty() {
                h2d_async(&mut self.buffers, offset, body, &self.stage, at, stream).map_err(error)?;
                at = (at + body.len()).next_multiple_of(16);
            }
        }
        h2d_async(&mut self.status, 0, &[0; 4], &self.stage, at, stream).map_err(error)?;
        self.plan = plan;
        Ok(())
    }

    /// Whether this step moves anything on this rank.
    pub fn is_active(&self) -> bool {
        !self.plan.is_empty()
    }

    /// One layer's exchange on `stream`: gather and pack, one group of transfers, store and unpack.
    /// `main` is the layer's main cache (`cache_tokens` slots), `keys` its indexer cache on a full
    /// layer.
    ///
    /// # Safety
    /// `main` and `keys` are this rank's live caches of the layer, with every row this rank sends
    /// already written on `stream`; nothing else writes them before the layer's readers.
    pub unsafe fn layer(&mut self, stream: &Stream, main: &DeviceBuf, cache_tokens: u32, keys: Option<&DeviceBuf>) -> Result<()> {
        if self.plan.is_empty() {
            return Ok(());
        }
        if main.bytes() as u64 != u64::from(cache_tokens) * ROW_BYTES {
            return Err(error("main cache extent differs from its slots"));
        }
        if let Some(timing) = self.timing.as_mut() {
            let at = self.layers as usize;
            if timing.len() <= at {
                timing.push((Event::new_timing().map_err(error)?, Event::new_timing().map_err(error)?));
            }
            timing[at].0.record(stream).map_err(error)?;
        }
        let s = stream.as_raw();
        let (pack, pack_bytes) = part(&self.buffers, 0);
        let (stage, stage_bytes) = part(&self.buffers, 1);
        let (k_pack, _) = part(&self.buffers, 2);
        let (k_stage, _) = part(&self.buffers, 3);
        let (g_slots, _) = part(&self.buffers, 4);
        let (s_slots, _) = part(&self.buffers, 5);
        let status = Buffer { data: self.status.ptr().cast_mut(), bytes: 4 };
        let cache = Buffer { data: main.ptr().cast_mut(), bytes: main.bytes() as u64 };
        let call = |rc: i32, what: &str| if rc == 0 { Ok(()) } else { Err(error(format!("{what} returned {rc}"))) };
        let copies = self.copies.ok_or_else(|| error("the main cache's row copies are not bound"))?;
        let max = copies.max_rows;
        // Gather: the owner's prefixes into the pack buffer.
        let gather = unsafe { std::mem::transmute::<usize, Gather>(copies.gather) };
        for first in (0..self.plan.gather.len()).step_by(max) {
            let rows = (self.plan.gather.len() - first).min(max);
            let args = GatherArgs {
                stream: s,
                rows: rows as u32,
                cache_tokens,
                element_bytes: FP8,
                reserved: 0,
                locations: Buffer { data: unsafe { g_slots.cast::<u8>().add(first * 8) }.cast(), bytes: rows as u64 * 8 },
                cache,
                output: Buffer {
                    data: unsafe { pack.cast::<u8>().add(first * ROW_BYTES as usize) }.cast(),
                    bytes: rows as u64 * ROW_BYTES,
                },
                status,
            };
            call(unsafe { gather(&args) }, "main cache gather")?;
        }
        if let Some(keys) = keys {
            self.page_copies(stream, &self.plan.k_pack, keys, k_pack, k_stage)?;
        }
        // One group: main rows, then indexer pages, each in transfer order.
        let n = &self.nccl;
        let comm = self.comm as Comm;
        let main_at = |m: &Msg| -> Result<*mut c_void> {
            let (base, extent) = match m.buf {
                Buf::Cache => (main.ptr().cast_mut(), main.bytes() as u64),
                Buf::Pack => (pack, pack_bytes),
                Buf::Stage => (stage, stage_bytes),
            };
            if m.offset + m.bytes > extent {
                return Err(error("a main message beyond its buffer"));
            }
            Ok(unsafe { base.cast::<u8>().add(m.offset as usize) }.cast())
        };
        let key_at = |m: &Msg| -> Result<*mut c_void> {
            let keys = keys.ok_or_else(|| error("indexer messages on a layer without an indexer cache"))?;
            let (base, extent) = match m.buf {
                Buf::Cache => (keys.ptr().cast_mut(), keys.bytes() as u64),
                Buf::Pack => (k_pack, u64::from(PACK_PAGES) * PAGE_BYTES),
                Buf::Stage => (k_stage, u64::from(STAGE_PAGES) * PAGE_BYTES),
            };
            if m.offset + m.bytes > extent {
                return Err(error("an indexer message beyond its buffer"));
            }
            Ok(unsafe { base.cast::<u8>().add(m.offset as usize) }.cast())
        };
        n.check(unsafe { (n.group_start)() }, "ncclGroupStart")?;
        let posted = (|| -> Result<()> {
            let post = |sends: &[Msg], recvs: &[Msg], at: &dyn Fn(&Msg) -> Result<*mut c_void>| -> Result<()> {
                for m in sends {
                    n.check(unsafe { (n.send)(at(m)?, m.bytes as usize, NCCL_BYTES, m.peer as c_int, comm, s) }, "ncclSend")?;
                }
                for m in recvs {
                    n.check(unsafe { (n.recv)(at(m)?, m.bytes as usize, NCCL_BYTES, m.peer as c_int, comm, s) }, "ncclRecv")?;
                }
                Ok(())
            };
            post(&self.plan.sends, &self.plan.recvs, &main_at)?;
            if keys.is_some() {
                post(&self.plan.k_sends, &self.plan.k_recvs, &key_at)?;
            }
            Ok(())
        })();
        let ended = n.check(unsafe { (n.group_end)() }, "ncclGroupEnd");
        posted.and(ended)?;
        // Store: the owner's received rows from staging into its slots.
        let store = unsafe { std::mem::transmute::<usize, Store>(if self.checked { copies.store_prechecked } else { copies.store }) };
        for first in (0..self.plan.store.len()).step_by(max) {
            let rows = (self.plan.store.len() - first).min(max);
            let at = unsafe { stage.cast::<u8>().add(first * ROW_BYTES as usize) };
            let args = StoreArgs {
                stream: s,
                rows: rows as u32,
                cache_tokens,
                element_bytes: FP8,
                reserved: 0,
                latent_stride: ROW_BYTES,
                rope_stride: ROW_BYTES,
                latent: Buffer { data: at.cast(), bytes: rows as u64 * ROW_BYTES },
                rope: Buffer { data: unsafe { at.add(512) }.cast(), bytes: rows as u64 * ROW_BYTES - 512 },
                locations: Buffer { data: unsafe { s_slots.cast::<u8>().add(first * 8) }.cast(), bytes: rows as u64 * 8 },
                cache,
                status,
            };
            call(unsafe { store(&args) }, "main cache store")?;
        }
        if !self.plan.store.is_empty() {
            self.checked = true;
        }
        if let Some(keys) = keys {
            self.page_copies(stream, &self.plan.k_unpack, keys, k_pack, k_stage)?;
        }
        if let Some(timing) = self.timing.as_ref() {
            timing[self.layers as usize].1.record(stream).map_err(error)?;
        }
        self.layers += 1;
        Ok(())
    }

    /// One batched call of `pieces` between the indexer cache and the indexer pack or staging.
    fn page_copies(&self, stream: &Stream, pieces: &[Piece], keys: &DeviceBuf, k_pack: *mut c_void, k_stage: *mut c_void) -> Result<()> {
        if pieces.is_empty() {
            return Ok(());
        }
        let at = |b: Buf, offset: u64, bytes: u64| -> Result<*mut c_void> {
            let (base, extent) = match b {
                Buf::Cache => (keys.ptr().cast_mut(), keys.bytes() as u64),
                Buf::Pack => (k_pack, u64::from(PACK_PAGES) * PAGE_BYTES),
                Buf::Stage => (k_stage, u64::from(STAGE_PAGES) * PAGE_BYTES),
            };
            if offset + bytes > extent {
                return Err(error("an indexer copy beyond its buffer"));
            }
            Ok(unsafe { base.cast::<u8>().add(offset as usize) }.cast())
        };
        let mut dsts = Vec::with_capacity(pieces.len());
        let mut srcs = Vec::with_capacity(pieces.len());
        let mut sizes = Vec::with_capacity(pieces.len());
        for p in pieces {
            dsts.push(at(p.dst, p.dst_offset, p.bytes)?);
            srcs.push(at(p.src, p.src_offset, p.bytes)?.cast_const());
            sizes.push(p.bytes as usize);
        }
        let mut attributes = [CopyAttributes { src_access_order: ACCESS_IN_STREAM_ORDER, src_hint: [0; 2], dst_hint: [0; 2], flags: 0 }];
        let mut index = [0usize];
        let rc = unsafe {
            (self.batch)(dsts.as_ptr(), srcs.as_ptr(), sizes.as_ptr(), pieces.len(), attributes.as_mut_ptr(), index.as_mut_ptr(), 1, stream.as_raw())
        };
        if rc != 0 {
            return Err(error(format!("cudaMemcpyBatchAsync of {} indexer copies returned {rc}", pieces.len())));
        }
        Ok(())
    }

    /// Queues the step's status word into the pinned stage; read it with [`Self::check_after_sync`]
    /// once the stream has completed.
    pub fn end_step(&mut self, stream: &Stream) -> Result<()> {
        if self.plan.is_empty() {
            return Ok(());
        }
        d2h_async(&self.stage, STATUS_AT, &self.status, 0, 4, stream).map_err(error)
    }

    /// After the step's final wait: the copies' status word must be clear (a slot outside the cache
    /// or a duplicate stored slot set it, and the copies after it did nothing). Clears the plan.
    pub fn check_after_sync(&mut self) -> Result<()> {
        let active = !self.plan.is_empty();
        self.plan = RankPlan::default();
        if !active {
            return Ok(());
        }
        if let Some(timing) = self.timing.as_ref() {
            let mut ms = 0.0;
            for (start, end) in &timing[..self.layers as usize] {
                ms += f64::from(end.elapsed_ms(start).map_err(error)?);
            }
            self.last_timing = Some((ms, self.layers));
        }
        let bytes = self.stage.host_bytes().ok_or_else(|| error("the pinned stage has no host view"))?;
        let word = u32::from_le_bytes([bytes[STATUS_AT], bytes[STATUS_AT + 1], bytes[STATUS_AT + 2], bytes[STATUS_AT + 3]]);
        if word != 0 {
            return Err(error(format!("the pooled exchange's copies reported status {word:#x}")));
        }
        Ok(())
    }

    /// Layers exchanged since [`Self::begin_step`].
    pub fn layers(&self) -> u32 {
        self.layers
    }

    /// Debug-only ([`TIMING_ENV`]): the last pooled step's exchange time (the sum of its layers'
    /// spans on the stream, ms) and its layer count; taken, so a step that moved nothing reports
    /// none.
    pub fn take_timing(&mut self) -> Option<(f64, u32)> {
        self.last_timing.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    /// The retire's bound: a call that finishes in time gives its value, one that does not gives
    /// `None` within the limit (the startup then ends with its line instead of waiting on).
    #[test]
    fn a_retire_that_does_not_finish_in_time_is_cut_off() {
        assert_eq!(bounded(Duration::from_secs(5), || 7).unwrap(), Some(7));
        let t0 = std::time::Instant::now();
        let late = bounded(Duration::from_millis(50), || {
            std::thread::sleep(Duration::from_millis(2_000));
            7
        });
        assert_eq!(late.unwrap(), None);
        assert!(t0.elapsed() < Duration::from_millis(1_500));
        assert_eq!(RETIRE_TIMEOUT, Duration::from_secs(60));
    }

    /// The retire thread targets this rank's device before its first NCCL call, polls a finalize in
    /// progress, destroys only after a finalize that succeeded, and makes no NCCL call at all when
    /// the device cannot be set.
    #[test]
    fn the_retire_thread_sets_its_device_before_any_nccl_call() {
        use std::cell::RefCell;
        let run = |set: std::result::Result<(), String>, finalize: c_int, polls: Vec<(c_int, c_int)>| {
            let calls = RefCell::new(Vec::new());
            let mut polls = polls.into_iter();
            let end = retire_steps(
                3,
                |d| {
                    calls.borrow_mut().push(format!("set_device({d})"));
                    set
                },
                || {
                    calls.borrow_mut().push("finalize".into());
                    finalize
                },
                |state| {
                    calls.borrow_mut().push("async_error".into());
                    let (got, now) = polls.next().unwrap();
                    *state = now;
                    got
                },
                || {
                    calls.borrow_mut().push("destroy".into());
                    0
                },
            );
            (end, calls.into_inner())
        };
        let (end, calls) = run(Ok(()), NCCL_IN_PROGRESS, vec![(0, NCCL_IN_PROGRESS), (0, 0)]);
        assert_eq!(end, RetireEnd::Nccl("ncclCommDestroy", 0));
        assert_eq!(calls, ["set_device(3)", "finalize", "async_error", "async_error", "destroy"]);
        let (end, calls) = run(Ok(()), 0, vec![]);
        assert_eq!(end, RetireEnd::Nccl("ncclCommDestroy", 0));
        assert_eq!(calls, ["set_device(3)", "finalize", "destroy"]);
        let (end, calls) = run(Ok(()), 3, vec![]);
        assert_eq!(end, RetireEnd::Nccl("ncclCommFinalize", 3));
        assert_eq!(calls, ["set_device(3)", "finalize"]);
        let (end, calls) = run(Ok(()), NCCL_IN_PROGRESS, vec![(5, 0)]);
        assert_eq!(end, RetireEnd::Nccl("ncclCommGetAsyncError", 5));
        assert_eq!(calls, ["set_device(3)", "finalize", "async_error"]);
        let (end, calls) = run(Err("no device".into()), 0, vec![]);
        assert_eq!(end, RetireEnd::Device("no device".into()));
        assert_eq!(calls, ["set_device(3)"]);
    }

    /// The startup agreement's meeting: every rank gets every rank's 64-bit word, in rank order, and
    /// meets again in step; a meeting some rank never comes to ends within its limit, and a rank that
    /// declares the group failed ends the others' waits at once.
    #[test]
    fn the_startup_meeting_hands_every_rank_every_word() {
        let path = std::path::PathBuf::from(format!("/dev/shm/hy4f-cp-meet-test-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        crate::serve_sync::create(&path).unwrap();
        let value = |r: usize, round: u64| (r as u64 + 1) * 10_000_000_000 + round;
        let handles: Vec<_> = (0..CP_RANKS)
            .map(|r| {
                let path = path.clone();
                std::thread::spawn(move || {
                    let mut sync = StepSync::open(&path, r, Duration::from_secs(1)).unwrap();
                    let first = meet(&mut sync, value(r, 1), Duration::from_secs(30)).unwrap();
                    let second = meet(&mut sync, value(r, 2), Duration::from_secs(30)).unwrap();
                    (first, second, sync.generation())
                })
            })
            .collect();
        for h in handles {
            let (first, second, generation) = h.join().unwrap();
            assert_eq!(first, std::array::from_fn(|r| value(r, 1)));
            assert_eq!(second, std::array::from_fn(|r| value(r, 2)));
            assert_eq!(generation, 2);
        }
        // Rank 7 does not come: rank 0's next meeting ends within its limit.
        let mut lone = StepSync::open(&path, 0, Duration::from_secs(1)).unwrap();
        let t0 = std::time::Instant::now();
        assert_eq!(meet(&mut lone, 1, Duration::from_millis(200)), Err(Missed::TimedOut));
        assert!(t0.elapsed() < Duration::from_secs(5));
        // A rank that declares the group failed ends the other waits with its rank.
        let other = StepSync::open(&path, 4, Duration::from_secs(1)).unwrap();
        other.fail();
        assert_eq!(meet(&mut lone, 1, Duration::from_secs(30)), Err(Missed::Failed(4)));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn the_config_layout_is_ncclconfig_v23000() {
        // Offsets of NCCL 2.30.7's ncclConfig_t, read from its nccl.h with offsetof.
        let offsets = [
            (offset_of!(NcclConfig, blocking), 16),
            (offset_of!(NcclConfig, min_ctas), 24),
            (offset_of!(NcclConfig, max_ctas), 28),
            (offset_of!(NcclConfig, net_name), 32),
            (offset_of!(NcclConfig, split_share), 40),
            (offset_of!(NcclConfig, comm_name), 48),
            (offset_of!(NcclConfig, cta_policy), 60),
            (offset_of!(NcclConfig, nvls_ctas), 68),
            (offset_of!(NcclConfig, max_p2p_peers), 88),
            (offset_of!(NcclConfig, graph_stream_ordering), 92),
        ];
        for (got, want) in offsets {
            assert_eq!(got, want);
        }
        let c = NcclConfig::undefined();
        assert_eq!((c.size, c.magic, c.version, c.max_ctas, c.split_share), (96, 0xcafe_beef, 23007, i32::MIN, i32::MIN));
    }

    #[test]
    fn the_comm_config_knob_sets_only_the_named_fields() {
        let k = CommConfig::parse("max_ctas=4, split_share=1").unwrap();
        assert_eq!(k.label(), "max_ctas=4,split_share=1");
        let mut c = NcclConfig::undefined();
        k.apply(&mut c);
        assert_eq!((c.max_ctas, c.split_share), (4, 1));
        assert_eq!((c.min_ctas, c.max_p2p_peers, c.cta_policy, c.nvls_ctas, c.blocking), (i32::MIN, i32::MIN, i32::MIN, i32::MIN, i32::MIN));
        let k = CommConfig::parse("min_ctas=1,max_ctas=2,max_p2p_peers=7,cta_policy=1,nvls_ctas=0").unwrap();
        let mut c = NcclConfig::undefined();
        k.apply(&mut c);
        assert_eq!((c.min_ctas, c.max_ctas, c.max_p2p_peers, c.cta_policy, c.nvls_ctas, c.split_share), (1, 2, 7, 1, 0, i32::MIN));
        for bad in ["", "max_ctas", "max_ctas=x", "max_ctas=-1", "split_share=2", "max_ctas=1,max_ctas=2", "buffsize=4"] {
            assert!(CommConfig::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_split_takes_four_channels_unless_the_knob_says_otherwise() {
        let fixed = comm_config(None).unwrap().unwrap();
        assert_eq!(fixed.label(), "max_ctas=4");
        let mut c = NcclConfig::undefined();
        fixed.apply(&mut c);
        assert_eq!((c.max_ctas, c.min_ctas, c.split_share), (4, i32::MIN, i32::MIN));
        assert_eq!(comm_config(Some("default")).unwrap(), None);
        assert_eq!(comm_config(Some(" default ")).unwrap(), None);
        assert_eq!(comm_config(Some("split_share=1")).unwrap().unwrap().label(), "split_share=1");
        assert!(comm_config(Some("")).is_err());
        assert!(comm_config(Some("defaults")).is_err());
    }
}
