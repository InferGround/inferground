//! Rank-local DeepSeek-V4-Pro MegaMoE runtime using the pinned native bridge.
pub use super::pro_megamoe_weights::{ProMegaMoeMode, ProMegaMoeWeightScratch};
use super::{
    pro_block_ffn::{ProFfnPackedInputs, ProFfnPackedOutput},
    pro_expert_balance::{Balance, Placement as ExpertPlacement, Policy as BalancePolicy, Remap},
    pro_nccl::ProNccl,
    pro_megamoe_abi::{
        checked, path_cstring, pt_stream, verified_elf, ErrorFn, Library, PeerMap, Plan, Producer,
        Session, Tensor, Vmm, Weights, BF16, EP_RANKS, F32, I32, I64, INPUT_VIEWS,
    },
    pro_megamoe_weights::{
        expected_w4a4_expert0, requantize_shared_fp8, ProHybridShared, ProMegaMoeL1Converter, ProMegaMoeL1Handle, ProMegaMoeRoutedLayer,
        ProMegaMoeSharedA8,
        ProSharedOps, WeightApi,
    },
    pro_layout_switch::SwitchClock,
    pro_ops::ProOperatorOwner,
    DeviceBuf, ProBf16Activation, ProDeviceExpertLayer, ProDeviceTensor, ProF32Activation, ProRank,
    Result,
};
use std::{
    cell::{Cell, RefCell},
    ffi::{c_char, c_void, OsStr},
    fs::File,
    io::Read,
    path::Path,
    ptr::{null_mut, NonNull},
    rc::Rc,
    sync::OnceLock,
};

const HIDDEN: usize = 7168;
const INTERMEDIATE: usize = 3072;
const TOPK: usize = 6;
const EXPERTS: usize = 384;
const VOCAB: usize = 129280;
pub(super) const FULL_PREFILL_ROWS: usize = 8192;
const MAX_TOKENS: usize = FULL_PREFILL_ROWS + 128;

fn validate_full_prefill(capacity: usize, local_rows: usize) -> Result<()> {
    if capacity != MAX_TOKENS || !matches!(local_rows, 0 | FULL_PREFILL_ROWS) {
        return Err("Pro MegaMoE eager full prefill requires an 8320-token session and M8192 or idle".into());
    }
    Ok(())
}
const DEEP_GEMM_SHA: &str = "481bbb33419a4ddd5c29aee9c955425058429651b6adb5225df0317fd5d31fcc";
const TORCH_HANDLE_ENV: &str = "DG_USE_PYTORCH_CUBLASLT_HANDLE";
static WORKER_INITIALIZED: OnceLock<()> = OnceLock::new();

type OpenFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const c_char,
    i32,
    i32,
    i32,
    *mut *mut Session,
    *mut Plan,
) -> i32;
type BindFn = unsafe extern "C" fn(*mut Session, *const PeerMap) -> i32;
type ViewsFn = unsafe extern "C" fn(*mut Session, *mut Tensor) -> i32;
type BlockFn = unsafe extern "C" fn(*mut Session, i32, *mut i32) -> i32;
type HintFn = unsafe extern "C" fn(*mut Session, i32, i64) -> i32;
type A4Fn = unsafe extern "C" fn(
    *mut Session,
    *const Tensor,
    *const Tensor,
    *const Tensor,
    i32,
    *mut c_void,
) -> i32;
type LaunchFn =
    unsafe extern "C" fn(*mut Session, *const Weights, *const Tensor, i32, *mut c_void) -> i32;
type GateFn =
    unsafe extern "C" fn(*mut Session, *const Tensor, *const Tensor, *const Tensor, *mut c_void) -> i32;
type ScoreLoadFn = unsafe extern "C" fn(*mut Session, *const c_void, usize) -> i32;
type ScoreFn = unsafe extern "C" fn(
    *mut Session, *const Tensor, *const Tensor, *const Tensor, *const Tensor, *const Tensor,
    f32, *mut c_void,
) -> i32;
type HashFn = unsafe extern "C" fn(
    *mut Session, *const Tensor, *const Tensor, *const Tensor, *const Tensor, *const Tensor,
    f32, *mut c_void,
) -> i32;
type SharedAddFn =
    unsafe extern "C" fn(*mut Session, *const Tensor, *const Tensor, *mut c_void) -> i32;
type CloseFn = unsafe extern "C" fn(*mut Session);
type OpenSecondaryFn = unsafe extern "C" fn(*mut Session, i32, *mut *mut Session, *mut Plan) -> i32;
type JoinFn = unsafe extern "C" fn(
    *const Plan,
    i32,
    *const i32,
    *const c_char,
    *mut c_void,
    i32,
    *mut *mut Vmm,
    *mut PeerMap,
) -> i32;
type VmmCloseFn = unsafe extern "C" fn(*mut Vmm) -> i32;
type A8OpenFn = unsafe extern "C" fn(*const c_char, *mut *mut Producer) -> i32;
type A8Fn = unsafe extern "C" fn(
    *mut Producer,
    *const Tensor,
    *const Tensor,
    *const Tensor,
    *const Tensor,
    i32,
    i32,
    *mut c_void,
) -> i32;
type A8CloseFn = unsafe extern "C" fn(*mut Producer);

struct Api {
    open: OpenFn,
    bind: BindFn,
    views: ViewsFn,
    block: BlockFn,
    token_hint: Option<HintFn>,
    a4: A4Fn,
    launch: LaunchFn,
    full_prefill_gate: Option<GateFn>,
    full_prefill_hash: Option<HashFn>,
    full_prefill_score_load: Option<ScoreLoadFn>,
    full_prefill_score: Option<ScoreFn>,
    full_prefill_shared_add: Option<SharedAddFn>,
    close: CloseFn,
    open_secondary: Option<OpenSecondaryFn>,
    error: ErrorFn,
    join: JoinFn,
    join_error: ErrorFn,
    vmm_close: VmmCloseFn,
    vmm_error: ErrorFn,
    a8_open: A8OpenFn,
    a8: A8Fn,
    a8_close: A8CloseFn,
    a8_error: ErrorFn,
    weights: WeightApi,
    library: Rc<Library>,
}

impl Api {
    fn load(artifact: &ProMegaMoeArtifact<'_>, full_prefill: bool, token_hint: bool) -> Result<Self> {
        let path = verified_elf(artifact.path, artifact.sha256)?;
        let library = Library::open(&path)?;
        // Each signature is the exact export from native-megamoe-abi.h.
        let api = unsafe {
            Self {
                open: library.symbol(c"ds_mm_open")?,
                bind: library.symbol(c"ds_mm_bind")?,
                views: library.symbol(c"ds_mm_input_views")?,
                block: library.symbol(c"ds_mm_block_m")?,
                token_hint: token_hint.then(|| library.symbol(c"ds_mm_set_token_hint")).transpose()?,
                a4: library.symbol(c"ds_mm_predispatch_w4a4")?,
                launch: library.symbol(c"ds_mm_launch_prepared")?,
                full_prefill_gate: full_prefill
                    .then(|| library.symbol(c"ds_mm_full_prefill_gate"))
                    .transpose()?,
                full_prefill_hash: full_prefill
                    .then(|| library.symbol(c"ds_mm_full_prefill_hash"))
                    .transpose()?,
                full_prefill_score_load: full_prefill
                    .then(|| library.symbol(c"ds_mm_full_prefill_score_load"))
                    .transpose()?,
                full_prefill_score: full_prefill
                    .then(|| library.symbol(c"ds_mm_full_prefill_score"))
                    .transpose()?,
                full_prefill_shared_add: full_prefill
                    .then(|| library.symbol(c"ds_mm_full_prefill_shared_add"))
                    .transpose()?,
                close: library.symbol(c"ds_mm_close")?,
                open_secondary: library.symbol(c"ds_mm_open_secondary").ok(),
                error: library.symbol(c"ds_mm_last_error")?,
                join: library.symbol(c"ds_mm_vmm_join")?,
                join_error: library.symbol(c"ds_mm_vmm_join_last_error")?,
                vmm_close: library.symbol(c"ds_mm_vmm_close")?,
                vmm_error: library.symbol(c"ds_mm_vmm_last_error")?,
                a8_open: library.symbol(c"ds_mm_a8_open")?,
                a8: library.symbol(c"ds_mm_a8_predispatch")?,
                a8_close: library.symbol(c"ds_mm_a8_close")?,
                a8_error: library.symbol(c"ds_mm_a8_last_error")?,
                weights: WeightApi::load(&library)?,
                library: Rc::new(library),
            }
        };
        Ok(api)
    }
}

/// An absolute artifact and its SHA256 from the frozen preparation receipt.
thread_local! {
    /// R2 E (prefill timing only): the armed launch mark of the MegaMoE
    /// interval being enqueued, and whether it was recorded.
    static LAUNCH_MARK: std::cell::Cell<Option<*const ig_kernels::XTimeEvent>> = const { std::cell::Cell::new(None) };
    static LAUNCH_MARKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// R3 measurement only: reroute full-prefill rows to this rank's own experts.
fn r3_local_route() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("IG_PRO_R3_LOCAL_ROUTE").as_deref() == Ok("1"))
}

/// R3 measurement only (`IG_PRO_R3_ROUTE_DUMP=<absolute dir>`): record the
/// expert ids of every decode-size MegaMoE call (rows <= 64) into a device ring
/// of the last ROUTE_STEPS steps, written to the directory at MegaMoE shutdown
/// for offline replay. The model output is unchanged.
fn r3_route_dump() -> Option<&'static Path> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        std::env::var_os("IG_PRO_R3_ROUTE_DUMP").map(std::path::PathBuf::from).filter(|p| p.is_absolute())
    })
    .as_deref()
}

const ROUTE_STEPS: usize = 1024;

/// R3 decode tiles (`IG_PRO_R3_DECODE_GLOBAL_TOKENS=N`): the bridge passes N as DeepGEMM's
/// `global_num_tokens` to the block-M query and the launch of MegaMoE calls with at most
/// DECODE_HINT_ROWS rows (decode; the 8192-row prefill keeps its heuristic). DeepGEMM uses it
/// only for the tile choice and expects N * 6 / 384 tokens per expert; real decode routes are
/// skewed (hottest expert ~146 of 3072 routes per layer), so N in 641..=1536 selects BLOCK_M 32
/// instead of the uniform-routing 16. Replaying recorded decode routes, BLOCK_M 32 took the MoE
/// part of a step from 17.97 to 15.88 ms (all 61 layers faster); on the official benchmark the
/// decode step went from 31.0 to 28.8 ms. Unset: no hint, identical to before.
fn r3_decode_global_tokens() -> Result<Option<i64>> {
    if std::env::var_os("IG_PRO_R3_DECODE_TILES").is_some() {
        return Err("IG_PRO_R3_DECODE_TILES was replaced by IG_PRO_R3_DECODE_GLOBAL_TOKENS".into());
    }
    match std::env::var("IG_PRO_R3_DECODE_GLOBAL_TOKENS") {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Ok(value) => match value.parse::<i64>() {
            Ok(tokens) if tokens > 0 => Ok(Some(tokens)),
            _ => Err("IG_PRO_R3_DECODE_GLOBAL_TOKENS must be a positive token count".into()),
        },
        Err(_) => Err("IG_PRO_R3_DECODE_GLOBAL_TOKENS must be a positive token count".into()),
    }
}

/// Rows of the largest decode-size MegaMoE call: the verify graph's (64, or 128 with four
/// lanes, R3 9.38). Larger calls are prefill.
const DECODE_ROWS: usize = crate::pro_schedule::MTP_VERIFY_LANES * 32;
const DECODE_HINT_ROWS: i32 = DECODE_ROWS as i32;

/// Varlen 2048 (`variable_prefill_rows = 2048`): the `global_num_tokens` the bridge hands
/// DeepGEMM for a varlen prefill MegaMoE call of 1025..=2048 rows, so it takes the tile
/// config a 1024-row call takes today and needs no other (sealed) JIT kernel.
///
/// Why 8192: the bridge's `ds_mm_block_m` and `ds_mm_launch_prepared` pass DeepGEMM
/// `num_tokens = max(rows, 1)` and a hint only for calls of at most the hint's rows (here the
/// decode hint's 128, or none). Without a hint `get_block_config_for_mega_moe`
/// (sgl-deep-gemm 0.2.3.post2, `csrc/jit_kernels/heuristics/mega_moe.hpp`; its kernel
/// headers match the pinned wheel's sha256) takes `num_tokens * num_ranks` global tokens, so
/// a 1024-row call sees 1024 * 8 = 8192: 8192 * 6 / 384 = 128 expected tokens per expert,
/// 139.3 with its one-sigma margin, one block of at most 240 rows -> BLOCK_M 192 (store 48).
/// The hint is DeepGEMM's only per-call input to that choice (block_m feeds the JIT key; the
/// launch's num_tokens is a run-time argument), so 8192 gives a 2048-row call exactly that
/// config. (The same heuristic would also pick 192 for 2048 * 8 = 16384 tokens, two blocks
/// of 192; the hint keeps the choice pinned whatever the heuristic does for other counts.)
///
/// Ranks need not agree: in a varlen step every rank calls with its own row count, and
/// DeepGEMM's MegaMoE is pull based: each rank lays out its received tokens in its own
/// pool with its own BLOCK_M (dispatch writes source token-topk ids and counts by slot,
/// combine writes back by token index), and the session's ring is sized for every candidate
/// BLOCK_M. Steps already mix tiles today: 8-, 128- and 1024-row prefill ranks take BLOCK_M
/// 16, 32 and 192, and mixed steps run hinted decode ranks beside prefill ranks.
///
/// `IG_PRO_VARLEN_2048_MOE_TOKENS` overrides the count (a diagnostic; positive, at most the
/// session's aligned tokens times the eight ranks, which the bridge checks).
pub(super) const BIG_VARLEN_MOE_TOKENS: i64 = (crate::pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS * EP_RANKS) as i64;

fn big_varlen_moe_tokens() -> Result<i64> {
    match std::env::var("IG_PRO_VARLEN_2048_MOE_TOKENS") {
        Err(std::env::VarError::NotPresent) => Ok(BIG_VARLEN_MOE_TOKENS),
        Ok(value) => match value.parse::<i64>() {
            Ok(tokens) if tokens > 0 => Ok(tokens),
            _ => Err("IG_PRO_VARLEN_2048_MOE_TOKENS must be a positive token count".into()),
        },
        Err(_) => Err("IG_PRO_VARLEN_2048_MOE_TOKENS must be a positive token count".into()),
    }
}

/// The hinted calls: a varlen prefill call above the 1024-row block, up to 2048 rows (the
/// official 8192-row prefill and every 1024-row-or-smaller call keep their own choice).
pub(crate) fn big_varlen_hinted(rows: usize) -> bool {
    (crate::pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS + 1..=crate::pro_schedule::BIG_VARLEN_PREFILL_ROWS).contains(&rows)
}

/// Long prefill blocks: the further hinted calls, a long block's varlen call of 2049..=8192 rows
/// (the 4096 / 8192 buckets). Unhinted, DeepGEMM would pick BLOCK_M 192 or 240 by the row count;
/// the hint gives every one the 1024-row call's config, as the 2048-row calls take. Only calls
/// through the packed entry ([`ProMegaMoeRuntime::enqueue_packed`]) are hinted: the official
/// M8192 prefill's 8192-row calls ([`ProMegaMoeRuntime::enqueue_full_prefill`]) keep their own.
pub(crate) fn long_varlen_hinted(rows: usize) -> bool {
    (crate::pro_schedule::BIG_VARLEN_PREFILL_ROWS + 1..=crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS).contains(&rows)
}

/// Hybrid prefill (`IG_PRO_R3_PREFILL_W4A4=1`; official benchmark +6.2%, GSM8K-1000 0.955
/// against 0.957 for W4A8 alone, McNemar p = 0.82): a W4A8 runtime also opens a
/// W4A4 routed-only session bound to the same workspace (MegaMoE keeps its control signals at
/// the workspace base and cleans the rest after every launch) and serves the M8192 full prefill
/// with it; the separate shared FP8 branch reads the W4A8 shared weights. One copy of the routed
/// weights serves both: the gate/up layout is converted in place, lazily, when an eager call or
/// a decode graph replay needs the other mode.
struct Hybrid {
    session: NonNull<Session>,
    ops: ProSharedOps,
    layout: Rc<HybridLayout>,
    // Set per step: every rank runs the M8192 full prefill in this step.
    step: Cell<bool>,
}

/// The resident routed gate/up layout of all layers and its in-place switch. Registered on the
/// worker thread so decode graph replays, which do not pass through the runtime, can restore
/// the W4A8 layout first (`ensure_decode_layout`).
struct HybridLayout {
    converter: ProMegaMoeL1Converter,
    layers: RefCell<Vec<ProMegaMoeL1Handle>>,
    layout: Cell<ProMegaMoeMode>,
    switches: Cell<u32>,
    switch_us: Cell<u64>,
    // `IG_PRO_LAYOUT_SWITCH_LEGACY` unset: the faster kernels (pro_layout_switch).
    fast: bool,
    clock: SwitchClock,
}

impl HybridLayout {
    /// Drains the device before and after: the conversion is in place and decode graphs replay
    /// on other streams. Graph capture happens at startup, before any prefill, so a capture never
    /// reaches the conversion; the bridge also refuses a capturing stream.
    fn set(&self, target: ProMegaMoeMode) -> Result<()> {
        if self.layout.get() == target {
            return Ok(());
        }
        let started = std::time::Instant::now();
        ig_kernels::sync()?;
        unsafe { self.enqueue(target)? };
        ig_kernels::sync()?;
        self.clock.account()?;
        self.switch_us.set(self.switch_us.get() + started.elapsed().as_micros() as u64);
        Ok(())
    }

    /// Enqueue the conversion of every layer to `target` (no-op when already there) and take
    /// the new layout as current.
    ///
    /// # Safety
    /// The device is drained: nothing that reads the routed weights is pending on any stream.
    /// The caller drains again before any such work and then calls `clock.account`.
    unsafe fn enqueue(&self, target: ProMegaMoeMode) -> Result<bool> {
        if self.layout.get() == target {
            return Ok(false);
        }
        self.clock.begin()?;
        for layer in self.layers.borrow().iter() {
            if self.fast {
                unsafe { layer.convert_fast(target, pt_stream())? };
            } else {
                unsafe { layer.convert(&self.converter, target, pt_stream())? };
            }
        }
        self.clock.finish()?;
        self.layout.set(target);
        self.switches.set(self.switches.get() + 1);
        Ok(true)
    }
}

/// Combined switches (`switch_layouts`): count and host time, drains included.
#[derive(Default)]
struct CombinedSwitches {
    switches: u32,
    host_us: u64,
}

thread_local! {
    static HYBRID_LAYOUT: RefCell<Option<Rc<HybridLayout>>> = const { RefCell::new(None) };
    static COMBINED: RefCell<CombinedSwitches> = RefCell::new(CombinedSwitches::default());
}

/// Bring the attention layout (`r3_mega`: the R3 9.25 mega layout, when registered) and the
/// routed gate/up layout (`hybrid`, when the hybrid is open) to the given targets. With the
/// faster switch both conversions share one drain before and one after; the legacy switch
/// converts them one after the other, each between its own drains.
pub(in crate::real) fn switch_layouts(r3_mega: bool, hybrid: ProMegaMoeMode) -> Result<()> {
    let layout = HYBRID_LAYOUT.with(|slot| slot.borrow().clone());
    if !crate::real::pro_layout_switch::fast()? {
        crate::real::pro_r3_mega::set(r3_mega)?;
        return layout.map_or(Ok(()), |layout| layout.set(hybrid));
    }
    let hybrid_due = layout.as_ref().is_some_and(|layout| layout.layout.get() != hybrid);
    if !crate::real::pro_r3_mega::switch_due(r3_mega) && !hybrid_due {
        return Ok(());
    }
    let started = std::time::Instant::now();
    ig_kernels::sync()?;
    unsafe {
        crate::real::pro_r3_mega::enqueue_switch(r3_mega)?;
        if let Some(layout) = layout.as_ref() {
            layout.enqueue(hybrid)?;
        }
    }
    ig_kernels::sync()?;
    crate::real::pro_r3_mega::account()?;
    if let Some(layout) = layout.as_ref() {
        layout.clock.account()?;
    }
    COMBINED.with(|combined| {
        let mut combined = combined.borrow_mut();
        combined.switches += 1;
        combined.host_us += started.elapsed().as_micros() as u64;
    });
    Ok(())
}

/// R3 hybrid prefill: restore the W4A8 routed layout before replaying a decode graph that
/// contains MegaMoE (a no-op without the hybrid or when already W4A8).
pub fn ensure_decode_layout() -> Result<()> {
    // R3 9.25: the attention WQ_B / WoA layouts follow the same switch points.
    switch_layouts(false, ProMegaMoeMode::W4A8)
}

/// Expert placement: the static table (`IG_PRO_R3_EXPERT_PLACEMENT`, measurement) and the
/// online balance (`IG_PRO_R3_EXPERT_BALANCE`, pro_expert_balance). Either one makes every MegaMoE
/// call consume remapped ids; the balance starts from the static table when both are set.
fn open_expert_placement(rank: ProRank) -> Result<(Option<Remap>, Option<Balance>)> {
    let fixed = super::pro_native::r3_expert_placement()?;
    let policy = BalancePolicy::parse(std::env::var("IG_PRO_R3_EXPERT_BALANCE").ok().as_deref())?;
    if fixed.is_none() && policy.is_none() {
        return Ok((None, None));
    }
    if fixed.is_some() && policy.is_some() {
        // The balance moves router rows with the experts and starts from the checkpoint order.
        return Err("IG_PRO_R3_EXPERT_PLACEMENT and IG_PRO_R3_EXPERT_BALANCE exclude each other".into());
    }
    let start = match fixed {
        Some(placement) => ExpertPlacement::from_rows(placement.rows())?,
        None => ExpertPlacement::identity(),
    };
    let remap = Remap::open(&start)?;
    let balance = policy
        .map(|policy| Balance::open(policy, rank.rank(), start, super::pro_megamoe_weights::SLOT_BYTES))
        .transpose()?;
    Ok((Some(remap), balance))
}

fn r3_prefill_w4a4() -> bool {
    std::env::var("IG_PRO_R3_PREFILL_W4A4").as_deref() == Ok("1")
}

struct RouteLog {
    ring: DeviceBuf,
    rows: DeviceBuf,
    counter: DeviceBuf,
    // Prefill calls (rows > ROUTE_ROWS): per-layer expert counts over the run.
    hist: DeviceBuf,
    // The same counts per prefill step ([PREFILL_HIST_STEPS][layers][384]; later steps share the
    // last entry) and, per step, the wall clock (Unix microseconds) and row count of its layer-0
    // call: ranks align their steps by time.
    step_hist: DeviceBuf,
    prefill_steps: Vec<(u64, u32)>,
}

const PREFILL_HIST_STEPS: usize = 480;

impl RouteLog {
    fn open() -> Result<Self> {
        let (ring_bytes, rows_bytes) = ig_kernels::pro_r3_probe::route_ring_bytes(ROUTE_STEPS);
        let mut log = Self {
            ring: DeviceBuf::alloc(ring_bytes)?,
            rows: DeviceBuf::alloc(rows_bytes)?,
            counter: DeviceBuf::alloc(4)?,
            hist: DeviceBuf::alloc(ig_kernels::pro_r3_probe::route_hist_bytes())?,
            step_hist: DeviceBuf::alloc(PREFILL_HIST_STEPS * ig_kernels::pro_r3_probe::route_hist_bytes())?,
            prefill_steps: Vec::new(),
        };
        ig_kernels::zero(&mut log.hist, ig_kernels::pro_r3_probe::route_hist_bytes())?;
        ig_kernels::zero(&mut log.step_hist, PREFILL_HIST_STEPS * ig_kernels::pro_r3_probe::route_hist_bytes())?;
        ig_kernels::zero(&mut log.ring, ring_bytes)?;
        ig_kernels::zero(&mut log.rows, rows_bytes)?;
        ig_kernels::zero(&mut log.counter, 4)?;
        Ok(log)
    }

    /// Write `routes-rank<r>.json` (geometry) and `.bin` (I32 row counts
    /// [steps][64], then I32 ids [steps][64][64][6]); the device must be idle.
    fn dump(&self, dir: &Path, rank: ProRank) -> Result<()> {
        // The small prefill histogram first: the group may tear the process down soon after quit.
        std::fs::create_dir_all(dir)?;
        let mut hist = vec![0u8; self.hist.bytes()];
        self.hist.read(0, &mut hist)?;
        std::fs::write(dir.join(format!("prefill-hist-rank{}.bin", rank.rank())), hist)?;
        let used = self.prefill_steps.len().min(PREFILL_HIST_STEPS);
        let mut steps = vec![0u8; used * ig_kernels::pro_r3_probe::route_hist_bytes()];
        self.step_hist.read(0, &mut steps)?;
        std::fs::write(dir.join(format!("prefill-steps-rank{}.bin", rank.rank())), steps)?;
        let mut counter = [0u8; 4];
        self.counter.read(0, &mut counter)?;
        let mut rows = vec![0u8; self.rows.bytes()];
        self.rows.read(0, &mut rows)?;
        let mut ring = vec![0u8; self.ring.bytes()];
        self.ring.read(0, &mut ring)?;
        std::fs::create_dir_all(dir)?;
        let stem = dir.join(format!("routes-rank{}", rank.rank()));
        let mut bin = rows;
        bin.extend_from_slice(&ring);
        std::fs::write(stem.with_extension("bin"), bin)?;
        let meta = serde_json::json!({
            "rank": rank.rank(), "first_expert": rank.first_expert(), "steps_logged": u32::from_le_bytes(counter),
            "ring_steps": ROUTE_STEPS, "layers": ig_kernels::pro_r3_probe::ROUTE_LAYERS,
            "rows_max": ig_kernels::pro_r3_probe::ROUTE_ROWS, "topk": TOPK,
            "prefill_hist": format!("prefill-hist-rank{}.bin (U32 [{}][384], logical ids)", rank.rank(),
                                    ig_kernels::pro_r3_probe::ROUTE_LAYERS),
            "prefill_step_hist": format!("prefill-steps-rank{}.bin (U32 [steps][{}][384]; steps past {} share the last)",
                                         rank.rank(), ig_kernels::pro_r3_probe::ROUTE_LAYERS, PREFILL_HIST_STEPS),
            "prefill_steps": self.prefill_steps,
        });
        std::fs::write(stem.with_extension("json"), serde_json::to_vec_pretty(&meta)?)?;
        Ok(())
    }
}

/// R2 E: arm (or disarm) the event recorded right before the next routed-expert launch.
pub(in crate::real) fn arm_launch_mark(event: Option<*const ig_kernels::XTimeEvent>) {
    LAUNCH_MARK.with(|mark| mark.set(event));
}

/// R2 E: whether the armed mark was recorded since the last call.
pub(in crate::real) fn take_launch_marked() -> bool {
    LAUNCH_MARKED.with(|marked| marked.replace(false))
}

fn record_launch_mark() -> Result<()> {
    if let Some(event) = LAUNCH_MARK.with(|mark| mark.take()) {
        // SAFETY: the timing caller keeps the event alive while the mark is armed.
        unsafe { &*event }.record()?;
        LAUNCH_MARKED.with(|marked| marked.set(true));
    }
    Ok(())
}

pub struct ProMegaMoeArtifact<'a> {
    pub path: &'a Path,
    pub sha256: &'a str,
}

pub struct ProMegaMoeConfig<'a> {
    pub rank: ProRank,
    pub device: i32,
    pub peer_devices: [i32; EP_RANKS],
    pub mode: ProMegaMoeMode,
    pub max_rows: usize,
    pub reserve_bytes: u64,
    pub rendezvous: &'a Path,
    pub rendezvous_timeout_ms: i32,
    pub bridge: ProMegaMoeArtifact<'a>,
    pub deep_gemm_package: &'a Path,
    pub cuda_home: &'a Path,
    pub w4a8_producer: Option<ProMegaMoeArtifact<'a>>,
}

pub struct ProMegaMoeSharedInputs {
    pub gate: ProDeviceTensor,
    pub up: ProDeviceTensor,
    pub down: ProDeviceTensor,
    /// True if the pinned dense reference loader requantizes these matrices.
    pub requantize_for_reference: bool,
}

pub struct ProMegaMoeLayer {
    routed: ProMegaMoeRoutedLayer,
    shared: Option<ProMegaMoeSharedA8>,
    rank: ProRank,
    mode: ProMegaMoeMode,
}

impl ProMegaMoeLayer {
    pub fn layer(&self) -> usize {
        self.routed.layer()
    }
}

/// The actual prompt IDs, uploaded once for all three hash layers. The
/// upstream CUDA HashTopK uses I64 tokens and the official I32 tid2eid table.
pub struct ProMegaMoeFullPrefillTokens {
    data: DeviceBuf,
    score_bound: DeviceBuf,
}

fn score_bound_bytes() -> [u8; 32] {
    // Local num_token_non_padded occupies the first I32. An independent
    // placeholder at byte 16 supplies Triton's disabled packed output.
    let mut bytes = [0; 32];
    bytes[..4].copy_from_slice(&(FULL_PREFILL_ROWS as i32).to_le_bytes());
    bytes
}

fn read_score_cubin(artifact: &ProMegaMoeArtifact<'_>) -> Result<Vec<u8>> {
    const MAX_CUBIN_SIZE: usize = 2 << 20;
    path_cstring(artifact.path)?;
    let file = File::open(artifact.path)?;
    if !file.metadata()?.is_file() {
        return Err("Pro full-prefill score cubin requires a regular file".into());
    }
    let mut data = Vec::new();
    file.take((MAX_CUBIN_SIZE + 1) as u64).read_to_end(&mut data)?;
    let digest = ring::digest::digest(&ring::digest::SHA256, &data);
    let hex: String = digest.as_ref().iter().map(|byte| format!("{byte:02x}")).collect();
    if !(64..=MAX_CUBIN_SIZE).contains(&data.len()) || !data.starts_with(b"\x7fELF")
        || hex != artifact.sha256
    {
        return Err("Pro full-prefill score cubin identity differs".into());
    }
    Ok(data)
}

fn encode_full_prefill_tokens(tokens: &[i32]) -> Result<Vec<u8>> {
    if tokens.len() != FULL_PREFILL_ROWS
        || tokens.iter().any(|&id| !(0..VOCAB as i32).contains(&id))
    {
        return Err("Pro eager HashTopK requires 8192 valid prompt token IDs".into());
    }
    Ok(tokens.iter().flat_map(|&id| i64::from(id).to_le_bytes()).collect())
}

/// Compact rank-local [8192,6] routing ready for the eager producer.
pub struct ProMegaMoeFullPrefillRoutes {
    ids: DeviceBuf,
    weights: DeviceBuf,
    device: i32,
}

impl ProMegaMoeFullPrefillRoutes {
    pub(super) fn allocate(owner: &ProOperatorOwner) -> Result<Self> {
        let bytes = FULL_PREFILL_ROWS * TOPK * 4;
        owner.budget((2 * bytes) as u64)?;
        Ok(Self {
            ids: DeviceBuf::alloc(bytes)?,
            weights: DeviceBuf::alloc(bytes)?,
            device: owner.device,
        })
    }

    pub fn packed<'a>(&'a self, hidden: &'a ProBf16Activation) -> Result<ProFfnPackedInputs<'a>> {
        if hidden.rows != FULL_PREFILL_ROWS || hidden.cols != HIDDEN
            || hidden.buffer().device() != self.device
        {
            return Err("Pro eager full-prefill hidden rows differ from the compact routing owner".into());
        }
        Ok(ProFfnPackedInputs {
            logical_rows: FULL_PREFILL_ROWS,
            device: self.device,
            hidden_bf16: hidden.buffer(),
            expert_ids_i32: &self.ids,
            route_weights_f32: &self.weights,
        })
    }
}

/// One native worker thread and CUDA device. One mapped EP workspace is reused
/// for every prepared layer in the worker. The native scheduler orders calls.
pub struct ProMegaMoeRuntime {
    owner: ProOperatorOwner,
    api: Api,
    shared_ops: Option<ProSharedOps>,
    rank: ProRank,
    mode: ProMegaMoeMode,
    max_rows: usize,
    workspace_bytes: u64,
    session: Option<NonNull<Session>>,
    producer: Option<NonNull<Producer>>,
    vmm: Option<NonNull<Vmm>>,
    published: bool,
    group_drained: bool,
    route_log: Option<RouteLog>,
    hybrid: Option<Hybrid>,
    remap: Option<Remap>,
    balance: Option<Balance>,
    /// The session's standing token hint (the decode one: `(max rows, tokens)`), restored
    /// after each varlen 2048 call; `None`: no hint (`(-1, 0)` in the bridge).
    decode_hint: Option<(i32, i64)>,
    /// Varlen 2048: the global tokens of the 1025..=2048-row calls ([`BIG_VARLEN_MOE_TOKENS`]).
    big_varlen_hint: Option<i64>,
    /// Long prefill blocks: the varlen calls of 2049..=8192 rows take the same hint
    /// ([`long_varlen_hinted`]); the official M8192 prefill keeps its own choice.
    long_varlen_hint: bool,
}

impl ProMegaMoeRuntime {
    pub fn open(config: ProMegaMoeConfig<'_>) -> Result<Self> {
        // The worker launcher exports this before starting the process. Never
        // change the environment after a DeepGEMM runtime can be initialized.
        if std::env::var_os(TORCH_HANDLE_ENV).as_deref() != Some(OsStr::new("1")) {
            return Err("MegaMoE worker must start with DG_USE_PYTORCH_CUBLASLT_HANDLE=1".into());
        }
        if !(1..=MAX_TOKENS).contains(&config.max_rows)
            || !(1..=300_000).contains(&config.rendezvous_timeout_ms)
            || config.rank.rank() >= EP_RANKS
            || config.peer_devices[config.rank.rank()] != config.device
            || config
                .peer_devices
                .iter()
                .enumerate()
                .any(|(i, device)| *device < 0 || config.peer_devices[..i].contains(device))
        {
            return Err("Invalid MegaMoE startup rank, device order, row cap, or timeout".into());
        }
        let owner = ProOperatorOwner::new(config.device, config.reserve_bytes)?;
        let package = path_cstring(config.deep_gemm_package)?;
        let plugin = verified_elf(&config.deep_gemm_package.join("_C.so"), DEEP_GEMM_SHA)?;
        let cuda = path_cstring(config.cuda_home)?;
        let directory = path_cstring(config.rendezvous)?;
        let producer = if config.mode == ProMegaMoeMode::W4A8 {
            let artifact = config
                .w4a8_producer
                .as_ref()
                .ok_or("W4A8 JIT producer is absent")?;
            Some(verified_elf(artifact.path, artifact.sha256)?)
        } else {
            None
        };
        let full_prefill = config.max_rows == MAX_TOKENS;
        let decode_tokens = r3_decode_global_tokens()?;
        let api = Api::load(&config.bridge, full_prefill, decode_tokens.is_some())?;
        let shared_ops = match std::env::var("IG_PRO_W4A4_UPSTREAM_SHARED").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => None,
            Ok("1") if config.mode == ProMegaMoeMode::W4A4 && !super::pro_parity_trace::requested()? => {
                Some(ProSharedOps::load(Rc::clone(&api.library))?)
            }
            _ => return Err("Pinned upstream shared experts require W4A4 without frozen parity trace".into()),
        };
        if full_prefill && config.mode == ProMegaMoeMode::W4A4 && shared_ops.is_none() {
            return Err("An 8320-token W4A4 MegaMoE session requires the pinned separate shared branch".into());
        }
        let mut runtime = Self {
            owner,
            api,
            shared_ops,
            rank: config.rank,
            mode: config.mode,
            max_rows: config.max_rows,
            workspace_bytes: 0,
            session: None,
            producer: None,
            vmm: None,
            published: false,
            group_drained: false,
            route_log: if r3_route_dump().is_some() {
                if DECODE_ROWS != ig_kernels::pro_r3_probe::ROUTE_ROWS {
                    return Err("IG_PRO_R3_ROUTE_DUMP records the two-lane verify graph only".into());
                }
                Some(RouteLog::open()?)
            } else {
                None
            },
            hybrid: None,
            remap: None,
            balance: None,
            decode_hint: None,
            big_varlen_hint: None,
            long_varlen_hint: false,
        };
        (runtime.remap, runtime.balance) = open_expert_placement(config.rank)?;
        // The DeepGEMM package uses process-wide initialization and mode.
        WORKER_INITIALIZED
            .set(())
            .map_err(|_| "MegaMoE worker already initialized a precision mode")?;
        let mut session = null_mut();
        let mut plan = Plan::default();
        let status = unsafe {
            (runtime.api.open)(
                plugin.as_ptr(),
                package.as_ptr(),
                cuda.as_ptr(),
                config.device,
                config.mode.abi(),
                config.max_rows as i32,
                &mut session,
                &mut plan,
            )
        };
        runtime.session = NonNull::new(session);
        checked(status, runtime.api.error, "session startup")?;
        if let Some(operators) = &runtime.shared_ops {
            operators.configure(config.device)?;
        }
        if runtime.session.is_none()
            || plan.device != config.device
            || plan.mode != config.mode.abi()
            || plan.requested_tokens != config.max_rows as i32
            || plan.aligned_tokens < plan.requested_tokens
            || plan.workspace_bytes == 0
            || plan.num_shared != i32::from(config.mode == ProMegaMoeMode::W4A8)
        {
            return Err("MegaMoE workspace plan differs from frozen worker configuration".into());
        }
        if let (Some(tokens), Some(hint)) = (decode_tokens, runtime.api.token_hint) {
            let session = runtime.session.ok_or("MegaMoE session is closed")?.as_ptr();
            let rows = DECODE_HINT_ROWS.min(plan.requested_tokens);
            checked(unsafe { hint(session, rows, tokens) }, runtime.api.error, "decode token hint")?;
            runtime.decode_hint = Some((rows, tokens));
        }
        runtime.owner.budget(plan.workspace_bytes)?;
        if let Some(path) = producer {
            let mut handle = null_mut();
            let status = unsafe { (runtime.api.a8_open)(path.as_ptr(), &mut handle) };
            runtime.producer = NonNull::new(handle);
            checked(status, runtime.api.a8_error, "W4A8 producer startup")?;
            if runtime.producer.is_none() {
                return Err("MegaMoE W4A8 producer returned a null owner".into());
            }
        }

        let mut vmm = null_mut();
        let mut peers = PeerMap::default();
        let status = unsafe {
            (runtime.api.join)(
                &plan,
                config.rank.rank() as i32,
                config.peer_devices.as_ptr(),
                directory.as_ptr(),
                pt_stream(),
                config.rendezvous_timeout_ms,
                &mut vmm,
                &mut peers,
            )
        };
        runtime.vmm = NonNull::new(vmm);
        checked(status, runtime.api.join_error, "EP workspace join")?;
        runtime.published = true;
        if runtime.vmm.is_none()
            || peers.ep_rank != config.rank.rank() as i32
            || peers.device != config.device
            || peers.mapped_bytes < plan.workspace_bytes
            || peers.addresses.contains(&0)
        {
            return Err("MegaMoE joined workspace differs from the planned rank owner".into());
        }
        checked(
            unsafe { (runtime.api.bind)(session, &peers) },
            runtime.api.error,
            "bind workspace",
        )?;
        runtime.workspace_bytes = plan.workspace_bytes;
        if let Some(balance) = runtime.balance.as_mut() {
            balance.bind_workspace(peers.addresses, plan.workspace_bytes)?;
        }
        if r3_prefill_w4a4() {
            if config.mode != ProMegaMoeMode::W4A8 || !full_prefill || !runtime.api.weights.supports_hybrid() {
                return Err("R3 hybrid prefill needs a W4A8 8320-row session and a bridge with the hybrid exports".into());
            }
            let open_secondary = runtime.api.open_secondary.ok_or("MegaMoE bridge lacks ds_mm_open_secondary")?;
            let ops = ProSharedOps::load(Rc::clone(&runtime.api.library))?;
            ops.configure_keep_pdl(config.device)?;
            let mut second = null_mut();
            let mut second_plan = Plan::default();
            let status = unsafe {
                open_secondary(session, ProMegaMoeMode::W4A4.abi(), &mut second, &mut second_plan)
            };
            checked(status, runtime.api.error, "hybrid W4A4 session")?;
            let second = NonNull::new(second).ok_or("Hybrid W4A4 MegaMoE session is null")?;
            let layout = Rc::new(HybridLayout {
                converter: runtime.api.weights.l1_converter().ok_or("MegaMoE bridge lacks ds_mm_convert_routed_l1")?,
                layers: RefCell::new(Vec::new()),
                layout: Cell::new(ProMegaMoeMode::W4A8),
                switches: Cell::new(0),
                switch_us: Cell::new(0),
                fast: crate::real::pro_layout_switch::fast()?,
                clock: SwitchClock::new()?,
            });
            HYBRID_LAYOUT.with(|slot| *slot.borrow_mut() = Some(Rc::clone(&layout)));
            runtime.hybrid = Some(Hybrid { session: second, ops, layout, step: Cell::new(false) });
            if second_plan.mode != ProMegaMoeMode::W4A4.abi()
                || second_plan.num_shared != 0
                || second_plan.workspace_bytes == 0
                || second_plan.workspace_bytes > plan.workspace_bytes
                || second_plan.aligned_tokens != plan.aligned_tokens
            {
                return Err("Hybrid W4A4 MegaMoE plan differs from the shared workspace".into());
            }
            checked(
                unsafe { (runtime.api.bind)(second.as_ptr(), &peers) },
                runtime.api.error,
                "bind hybrid W4A4 workspace",
            )?;
            if let Some(balance) = runtime.balance.as_mut() {
                // The staging area must lie inside both sessions' extents.
                balance.bind_workspace(peers.addresses, second_plan.workspace_bytes)?;
            }
            eprintln!(
                "PRO_R3_HYBRID {{\"rank\":{},\"w4a8_workspace\":{},\"w4a4_workspace\":{}}}",
                config.rank.rank(), plan.workspace_bytes, second_plan.workspace_bytes
            );
        }
        if full_prefill && crate::real::pro_r3_mega::enabled() {
            let ops = ProSharedOps::load(Rc::clone(&runtime.api.library))?;
            crate::real::pro_r3_mega::bind_ops(&ops, config.device)?;
        }
        Ok(runtime)
    }

    /// R3 hybrid prefill is configured (the full prefill workspace provisions the separate
    /// shared branch).
    pub fn hybrid_prefill(&self) -> bool {
        self.hybrid.is_some()
    }

    /// Set at the start of every step: all eight ranks run the M8192 full prefill in it.
    pub fn set_hybrid_step(&self, all_full_prefill: bool) {
        if let Some(hybrid) = self.hybrid.as_ref() {
            hybrid.step.set(all_full_prefill);
        }
    }

    /// This step's full prefill runs the W4A4 session (routed-only plus separate shared).
    pub fn hybrid_step(&self) -> bool {
        self.hybrid.as_ref().is_some_and(|hybrid| hybrid.step.get())
    }

    /// The separate shared FP8 branch of the hybrid prefill.
    pub(super) fn hybrid_shared_ops(&self) -> Option<&ProSharedOps> {
        self.hybrid.as_ref().map(|hybrid| &hybrid.ops)
    }

    /// Restore the canonical shared [W1; W3] rows of `layer` into `out` and return the operands of
    /// the separate shared branch.
    /// # Safety
    /// Keep `out` resident until the stream drains.
    pub(super) unsafe fn hybrid_shared<'a>(
        &self,
        layer: &'a ProMegaMoeLayer,
        out: &mut DeviceBuf,
        stream: *mut c_void,
    ) -> Result<ProHybridShared<'a>> {
        let shared = layer.shared.as_ref().filter(|_| self.hybrid_step())
            .ok_or("Hybrid prefill shared experts are absent")?;
        let operands = shared.hybrid().ok_or("Hybrid prefill shared scales were not retained")?;
        unsafe { shared.unpack_gate_up(&self.api.weights, out, stream)? };
        Ok(operands)
    }

    /// Bring the resident routed gate/up layout to `target` (no-op without the hybrid or when
    /// already there). Drains the device first and after: the conversion is in place and decode
    /// graphs replay on other streams.
    pub fn set_hybrid_layout(&self, target: ProMegaMoeMode) -> Result<()> {
        match self.hybrid.as_ref() {
            Some(hybrid) => {
                self.owner.check()?;
                hybrid.layout.set(target)
            }
            None => Ok(()),
        }
    }

    /// R3 online expert balance: every rank calls this when a step starts (a slot step, or the
    /// first replay of a decode episode) with the same `all_full_prefill`, before the step issues
    /// work. When an update is due the ranks bring their routed weights to the layout the step
    /// needs anyway, drain, and trade expert slots (`Balance::update`).
    pub fn balance_step(&mut self, all_full_prefill: bool, transport: &ProNccl) -> Result<()> {
        let Some(balance) = self.balance.as_mut() else { return Ok(()) };
        if balance.due(all_full_prefill) {
            self.owner.check()?;
            if let Some(hybrid) = self.hybrid.as_ref() {
                hybrid.layout.set(if all_full_prefill { ProMegaMoeMode::W4A4 } else { ProMegaMoeMode::W4A8 })?;
            }
            ig_kernels::sync()?;
            let remap = self.remap.as_mut().ok_or("Pro expert balance lost its id table")?;
            balance.update(transport, remap)?;
            ig_kernels::sync()?;
        }
        balance.note_step(all_full_prefill);
        Ok(())
    }

    pub fn mode(&self) -> ProMegaMoeMode {
        self.mode
    }

    pub fn output_kind(&self) -> ProFfnPackedOutput {
        match self.mode {
            ProMegaMoeMode::W4A8 => ProFfnPackedOutput::RoutedAndShared,
            ProMegaMoeMode::W4A4 => ProFfnPackedOutput::RoutedOnly,
        }
    }

    pub(super) fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// Varlen 2048: hint the 1025..=2048-row calls ([`BIG_VARLEN_MOE_TOKENS`]). Needs the
    /// W4A8 session (its output carries the shared experts; the separate shared branch has
    /// no 2048-row bucket) and the bridge's `ds_mm_set_token_hint`.
    pub(super) fn enable_big_varlen_hint(&mut self) -> Result<()> {
        self.owner.check()?;
        if self.mode != ProMegaMoeMode::W4A8 || self.max_rows < crate::pro_schedule::BIG_VARLEN_PREFILL_ROWS {
            return Err("Pro varlen 2048 needs the W4A8 MegaMoE session with at least 2048 rows".into());
        }
        if self.api.token_hint.is_none() {
            // SAFETY: the exact export of native-megamoe-abi.h, resolved as `Api::load` does.
            self.api.token_hint = Some(unsafe { self.api.library.symbol(c"ds_mm_set_token_hint")? });
        }
        self.big_varlen_hint = Some(big_varlen_moe_tokens()?);
        Ok(())
    }

    /// Long prefill blocks: hint the packed entry's 2049..=8192-row calls too
    /// ([`long_varlen_hinted`]). Needs the varlen 2048 hint and a session of 8192 rows.
    pub(super) fn enable_long_varlen_hint(&mut self) -> Result<()> {
        self.owner.check()?;
        if self.big_varlen_hint.is_none() || self.max_rows < crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS {
            return Err("Pro long prefill blocks need the varlen 2048 hint and 8192 MegaMoE rows".into());
        }
        self.long_varlen_hint = true;
        Ok(())
    }

    pub(super) fn shared_operators(&self) -> Option<ProSharedOps> {
        self.shared_ops.clone()
    }

    pub fn uses_upstream_shared(&self) -> bool {
        self.shared_ops.is_some()
    }

    pub fn workspace_bytes(&self) -> u64 {
        self.workspace_bytes
    }

    pub(super) fn requantize_w4a4_shared(
        &self,
        rank: ProRank,
        weights: &mut ProDeviceTensor,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        self.owner.check()?;
        if self.mode != ProMegaMoeMode::W4A4 || rank != self.rank
            || self.session.is_none() || self.group_drained
        {
            return Err("W4A4 shared FP8 requantization requires its active MegaMoE owner".into());
        }
        requantize_shared_fp8(&self.api.weights, weights, rows, cols)
    }

    pub fn weight_scratch(&self) -> Result<ProMegaMoeWeightScratch> {
        if self.session.is_none() || self.group_drained {
            return Err("MegaMoE session is closed".into());
        }
        self.owner.budget(ProMegaMoeWeightScratch::bytes() as u64)?;
        ProMegaMoeWeightScratch::new()
    }

    /// Consumes one native layer and converts its resident storage in place.
    /// The input shared weights belong to the same checkpoint layer and rank.
    pub fn prepare_layer(
        &self,
        resident: ProDeviceExpertLayer,
        shared: Option<ProMegaMoeSharedInputs>,
        scratch: &mut ProMegaMoeWeightScratch,
    ) -> Result<ProMegaMoeLayer> {
        self.owner.check()?;
        if self.session.is_none()
            || self.group_drained
            || resident.rank != self.rank
            || resident.layer > crate::real::pro_native::PRO_NEXTN_LAYER
            || shared.is_some() != (self.mode == ProMegaMoeMode::W4A8)
        {
            return Err("MegaMoE weight layer, shared owner, or worker mode differs".into());
        }
        let routed =
            ProMegaMoeRoutedLayer::repack(&self.api.weights, resident, self.mode, scratch)?;
        let shared = if let Some(mut input) = shared {
            if input.requantize_for_reference {
                requantize_shared_fp8(&self.api.weights, &mut input.gate, INTERMEDIATE, HIDDEN)?;
                requantize_shared_fp8(&self.api.weights, &mut input.up, INTERMEDIATE, HIDDEN)?;
                requantize_shared_fp8(&self.api.weights, &mut input.down, HIDDEN, INTERMEDIATE)?;
            }
            Some(ProMegaMoeSharedA8::from_block_fp8(
                &self.api.weights,
                input.gate,
                input.up,
                input.down,
                self.hybrid.is_some(),
                self.hybrid.is_some() && routed.layer() == 0,
            )?)
        } else {
            None
        };
        if let Some(balance) = self.balance.as_ref() {
            balance.register(routed.layer(), routed.slot_pieces()?)?;
        }
        if let Some(hybrid) = self.hybrid.as_ref() {
            let handle = routed.l1_handle()?;
            if routed.layer() == 0 {
                // Startup self-check: W4A8 -> W4A4 -> W4A8 restores expert 0 bit for bit.
                // Checks the conversion in use (the faster one unless IG_PRO_LAYOUT_SWITCH_LEGACY=1).
                let convert = |to: ProMegaMoeMode| -> Result<()> {
                    unsafe {
                        if hybrid.layout.fast {
                            handle.convert_fast(to, pt_stream())?;
                        } else {
                            handle.convert(&hybrid.layout.converter, to, pt_stream())?;
                        }
                        ig_kernels::sync_per_thread()?;
                    }
                    Ok(())
                };
                let before = routed.read_expert0()?;
                convert(ProMegaMoeMode::W4A4)?;
                let converted = routed.read_expert0()?;
                convert(ProMegaMoeMode::W4A8)?;
                if converted != expected_w4a4_expert0(&before)? {
                    return Err("R3 hybrid: W4A4 gate/up layout differs from the CPU reference".into());
                }
                if routed.read_expert0()? != before {
                    return Err("R3 hybrid: routed gate/up layout round trip failed".into());
                }
                eprintln!(
                    "PRO_R3_HYBRID_CHECK {{\"routed_l1_w4a4_vs_cpu\":\"bitwise\",\"round_trip\":\"bitwise\",\"bytes\":{},\"fast\":{}}}",
                    before.len(), hybrid.layout.fast
                );
            }
            if crate::real::pro_layout_switch::verify()? {
                // Every layer: legacy and faster conversion, both directions, same bytes.
                use crate::real::pro_layout_switch::{require_same, Digest};
                let started = std::time::Instant::now();
                let digest = || -> Result<Digest> { Ok(Digest::new().add(&routed.read_gate_up()?)) };
                let run = |fast: bool, to: ProMegaMoeMode| -> Result<Digest> {
                    unsafe {
                        if fast {
                            handle.convert_fast(to, pt_stream())?;
                        } else {
                            handle.convert(&hybrid.layout.converter, to, pt_stream())?;
                        }
                        ig_kernels::sync_per_thread()?;
                    }
                    digest()
                };
                let original = digest()?;
                let legacy = run(false, ProMegaMoeMode::W4A4)?;
                let legacy_back = run(false, ProMegaMoeMode::W4A8)?;
                let fast = run(true, ProMegaMoeMode::W4A4)?;
                let fast_back = run(true, ProMegaMoeMode::W4A8)?;
                require_same("Pro routed gate/up", original, legacy, legacy_back, fast, fast_back)?;
                eprintln!(
                    "PRO_LAYOUT_SWITCH_CHECK {{\"part\":\"routed_gate_up\",\"layer\":{},\"legacy_vs_fast\":\"same\",\"round_trip\":\"same\",\"digest\":\"{:016x}\",\"ms\":{}}}",
                    routed.layer(), fast.value(), started.elapsed().as_millis()
                );
            }
            hybrid.layout.layers.borrow_mut().push(handle);
        }
        Ok(ProMegaMoeLayer {
            routed,
            shared,
            rank: self.rank,
            mode: self.mode,
        })
    }

    /// Enqueue one layer on the current worker's native per-thread stream.
    ///
    /// Safety: the caller keeps all input, output, and prepared weight owners
    /// alive until this stream drains. Captured graphs must also be destroyed
    /// before dropping those owners or closing this runtime. All EP ranks,
    /// including idle ranks, must enter the same layer and precision in order.
    /// The current packed FFN closure drains the stream before returning.
    pub unsafe fn enqueue_packed(
        &mut self,
        layer: &ProMegaMoeLayer,
        input: ProFfnPackedInputs<'_>,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        // R3 hybrid: every W4A8 call needs the W4A8 gate/up layout (refused inside capture).
        self.set_hybrid_layout(ProMegaMoeMode::W4A8)?;
        unsafe { self.enqueue_packed_impl(layer, input, output, pt_stream(), false, true) }
    }

    pub(super) fn check_full_prefill_rank(&self, rank: ProRank) -> Result<()> {
        if self.rank != rank {
            return Err("Pro MegaMoE eager full prefill belongs to another rank".into());
        }
        Ok(())
    }

    /// Use this layer's official BF16 router weight with the pinned eager GEMM.
    /// The caller keeps the input, weight, and output logits resident until
    /// the per-thread stream drains, including if CUDA has accepted a launch.
    pub(super) unsafe fn full_prefill_gate_logits(
        &self,
        input: &ProBf16Activation,
        gate_weight: &DeviceBuf,
        logits: &mut ProF32Activation,
    ) -> Result<()> {
        self.owner.check()?;
        input.owner.check()?;
        logits.owner.check()?;
        validate_full_prefill(self.max_rows, input.rows)?;
        if (input.rows, input.cols) != (FULL_PREFILL_ROWS, HIDDEN)
            || (logits.rows, logits.cols) != (FULL_PREFILL_ROWS, EXPERTS) || self.group_drained
        {
            return Err("Pro MegaMoE eager MoEGate requires live resident M8192 input and output".into());
        }
        let session = self.session.ok_or("MegaMoE session is closed")?.as_ptr();
        let gate = self.api.full_prefill_gate.ok_or("MegaMoE full prefill gate is absent")?;
        let device = self.owner.device;
        let hidden = compact(input.buffer(), FULL_PREFILL_ROWS, HIDDEN, 2, BF16, device)?;
        let weight = compact(gate_weight, EXPERTS, HIDDEN, 2, BF16, device)?;
        let bytes = FULL_PREFILL_ROWS * EXPERTS * 4;
        // ATen's result is temporary. The output allocation belongs to the stream's workspace.
        self.owner.budget(bytes as u64)?;
        let output = compact(logits.buffer(), FULL_PREFILL_ROWS, EXPERTS, 4, F32, device)?;
        let launched = checked(
            unsafe { gate(session, &hidden, &weight, &output, pt_stream()) },
            self.api.error,
            "M8192 MoEGate",
        );
        drain_failed_full_prefill(launched)
    }

    pub fn upload_full_prefill_tokens(&self, tokens: &[i32]) -> Result<ProMegaMoeFullPrefillTokens> {
        self.owner.check()?;
        validate_full_prefill(self.max_rows, tokens.len())?;
        if self.session.is_none() || self.group_drained {
            return Err("Pro full-prefill token owner requires an active MegaMoE session".into());
        }
        let bytes = encode_full_prefill_tokens(tokens)?;
        let bound = score_bound_bytes();
        self.owner.budget((bytes.len() + bound.len()) as u64)?;
        let mut data = DeviceBuf::alloc(bytes.len())?;
        let mut score_bound = DeviceBuf::alloc(bound.len())?;
        data.write(0, &bytes)?;
        score_bound.write(0, &bound)?;
        Ok(ProMegaMoeFullPrefillTokens { data, score_bound })
    }

    /// The official layer hash table and token owner remain live until drain.
    pub(super) unsafe fn full_prefill_hash_routes(
        &self,
        logits: &ProF32Activation,
        tokens: &ProMegaMoeFullPrefillTokens,
        table: &DeviceBuf,
        scale: f32,
        routes: &mut ProMegaMoeFullPrefillRoutes,
    ) -> Result<()> {
        self.owner.check()?;
        logits.owner.check()?;
        validate_full_prefill(self.max_rows, logits.rows)?;
        if logits.rows != FULL_PREFILL_ROWS || logits.cols != EXPERTS
            || self.group_drained || !scale.is_finite() || scale <= 0.0
        {
            return Err("Pro eager HashTopK requires compact M8192 logits and finite scaling".into());
        }
        let session = self.session.ok_or("MegaMoE session is closed")?.as_ptr();
        let hash = self.api.full_prefill_hash.ok_or("MegaMoE full prefill HashTopK is absent")?;
        let device = self.owner.device;
        let logits = compact(logits.buffer(), FULL_PREFILL_ROWS, EXPERTS, 4, F32, device)?;
        let mut tokens = compact(&tokens.data, FULL_PREFILL_ROWS, 1, 8, I64, device)?;
        tokens.ndim = 1;
        tokens.sizes[1] = 0;
        tokens.strides[1] = 0;
        let table = compact(table, VOCAB, TOPK, 4, I32, device)?;
        let ids_view = compact(&routes.ids, FULL_PREFILL_ROWS, TOPK, 4, I32, device)?;
        let weights_view = compact(&routes.weights, FULL_PREFILL_ROWS, TOPK, 4, F32, device)?;
        let launched = checked(
            unsafe { hash(session, &logits, &tokens, &table, &weights_view, &ids_view, scale, pt_stream()) },
            self.api.error,
            "M8192 HashTopK",
        );
        drain_failed_full_prefill(launched)
    }

    /// Bind one CPU-prebuilt, SHA256-verified Triton score kernel per rank.
    /// The owning session unloads it after the collective is drained.
    pub fn load_full_prefill_score(&mut self, artifact: ProMegaMoeArtifact<'_>) -> Result<()> {
        self.owner.check()?;
        validate_full_prefill(self.max_rows, FULL_PREFILL_ROWS)?;
        if self.group_drained {
            return Err("Pro full-prefill score requires an active MegaMoE session".into());
        }
        let session = self.session.ok_or("MegaMoE session is closed")?.as_ptr();
        let load = self.api.full_prefill_score_load.ok_or("MegaMoE full prefill score loader is absent")?;
        let cubin = read_score_cubin(&artifact)?;
        checked(
            unsafe { load(session, cubin.as_ptr().cast(), cubin.len()) },
            self.api.error,
            "load M8192 score cubin",
        )
    }

    pub(super) unsafe fn full_prefill_score_routes(
        &self,
        logits: &ProF32Activation,
        tokens: &ProMegaMoeFullPrefillTokens,
        bias: &DeviceBuf,
        scale: f32,
        routes: &mut ProMegaMoeFullPrefillRoutes,
    ) -> Result<()> {
        self.owner.check()?;
        logits.owner.check()?;
        validate_full_prefill(self.max_rows, logits.rows)?;
        if logits.rows != FULL_PREFILL_ROWS || logits.cols != EXPERTS
            || self.group_drained || !scale.is_finite() || scale <= 0.0
        {
            return Err("Pro eager score route requires compact M8192 logits and finite scaling".into());
        }
        let session = self.session.ok_or("MegaMoE session is closed")?.as_ptr();
        let score = self.api.full_prefill_score.ok_or("MegaMoE full prefill score is absent")?;
        let device = self.owner.device;
        let logits = compact(logits.buffer(), FULL_PREFILL_ROWS, EXPERTS, 4, F32, device)?;
        let bias = compact(bias, 1, EXPERTS, 4, F32, device)?;
        let bound = compact(&tokens.score_bound, 1, 8, 4, I32, device)?;
        let ids_view = compact(&routes.ids, FULL_PREFILL_ROWS, TOPK, 4, I32, device)?;
        let weights_view = compact(&routes.weights, FULL_PREFILL_ROWS, TOPK, 4, F32, device)?;
        let launched = checked(
            unsafe { score(session, &logits, &bias, &bound, &weights_view, &ids_view, scale, pt_stream()) },
            self.api.error,
            "M8192 score TopK",
        );
        drain_failed_full_prefill(launched)
    }

    /// Add the normalized layer's separate shared output with the same
    /// in-place BF16 add as the pinned W4A4 eager path.
    ///
    /// # Safety
    /// Retain both CUDA owners through the per-thread stream drain. Call after
    /// the routed launch on the same stream, outside CUDA graph capture.
    pub unsafe fn add_full_prefill_shared(
        &self,
        routed: &mut DeviceBuf,
        shared: &ProBf16Activation,
    ) -> Result<()> {
        self.owner.check()?;
        shared.owner.check()?;
        validate_full_prefill(self.max_rows, shared.rows)?;
        let w4a4 = (self.mode == ProMegaMoeMode::W4A4 && self.shared_ops.is_some()) || self.hybrid_step();
        if !w4a4 || self.group_drained || shared.rows != FULL_PREFILL_ROWS || shared.cols != HIDDEN {
            return Err("Pro MegaMoE eager shared add requires W4A4 and exact M8192".into());
        }
        let session = match self.hybrid.as_ref().filter(|hybrid| hybrid.step.get()) {
            Some(hybrid) => hybrid.session.as_ptr(),
            None => self.session.ok_or("MegaMoE session is closed")?.as_ptr(),
        };
        let add = self.api.full_prefill_shared_add.ok_or("MegaMoE full prefill shared add is absent")?;
        let device = self.owner.device;
        let routed = compact(routed, FULL_PREFILL_ROWS, HIDDEN, 2, BF16, device)?;
        let shared = compact(shared.buffer(), FULL_PREFILL_ROWS, HIDDEN, 2, BF16, device)?;
        if overlaps(routed, shared) {
            return Err("Pro MegaMoE eager routed and shared outputs overlap".into());
        }
        checked(
            unsafe { add(session, &routed, &shared, pt_stream()) },
            self.api.error,
            "M8192 W4A4 shared add",
        )
    }

    /// Run the pinned eager producer and expert kernel over compact M8192
    /// rows, or join the same layer with a zero-row rank. The caller supplies
    /// ordinary eager routing (six I32 IDs and scaled F32 weights per row).
    /// W4A4 output requires the separately computed replicated shared branch.
    ///
    /// # Safety
    /// The caller keeps the input, output, and weights resident until the
    /// per-thread stream drains. Every EP rank calls the same layer in order.
    /// The caller must enter this method outside CUDA graph capture.
    pub unsafe fn enqueue_full_prefill(
        &mut self,
        layer: &ProMegaMoeLayer,
        input: ProFfnPackedInputs<'_>,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        validate_full_prefill(self.max_rows, input.logical_rows)?;
        if self.mode == ProMegaMoeMode::W4A4 && self.shared_ops.is_none() {
            return Err("Pro MegaMoE eager W4A4 full prefill requires the pinned separate shared branch".into());
        }
        // R3 measurement only (`IG_PRO_R3_LOCAL_ROUTE=1`): every row goes to six
        // of this rank's own experts, so the fused kernel moves nothing over
        // NVLink; the step time it loses is the cross-rank transfer. The
        // output is wrong by construction.
        if r3_local_route() {
            unsafe {
                ig_kernels::pro_r3_probe::local_route_on(
                    input.expert_ids_i32, input.logical_rows, self.rank.first_expert(),
                    self.rank.end_expert() - self.rank.first_expert(), pt_stream(),
                )?;
            }
        }
        if self.hybrid_step() {
            self.set_hybrid_layout(ProMegaMoeMode::W4A4)?;
            return unsafe { self.enqueue_packed_impl(layer, input, output, pt_stream(), true, false) };
        }
        unsafe { self.enqueue_packed_on(layer, input, output, pt_stream()) }
    }

    /// Enqueue on a borrowed CUDA stream on the worker's device. All eight
    /// owners must submit this layer in the same order and keep the session,
    /// weights and spans alive until the stream drains and graph is destroyed.
    pub(super) unsafe fn enqueue_packed_on(
        &mut self,
        layer: &ProMegaMoeLayer,
        input: ProFfnPackedInputs<'_>,
        output: &mut DeviceBuf,
        stream: *mut c_void,
    ) -> Result<()> {
        // R3 hybrid: every W4A8 call needs the W4A8 gate/up layout (refused inside capture).
        self.set_hybrid_layout(ProMegaMoeMode::W4A8)?;
        unsafe { self.enqueue_packed_impl(layer, input, output, stream, false, false) }
    }

    /// `hybrid_w4a4`: run the W4A4 routed-only session over the W4A4-layout routed weights.
    /// `packed_entry`: the call came through [`Self::enqueue_packed`] (eager packed steps, the
    /// varlen blocks among them), whose long blocks' calls take the long varlen hint.
    unsafe fn enqueue_packed_impl(
        &mut self,
        layer: &ProMegaMoeLayer,
        input: ProFfnPackedInputs<'_>,
        output: &mut DeviceBuf,
        stream: *mut c_void,
        hybrid_w4a4: bool,
        packed_entry: bool,
    ) -> Result<()> {
        self.owner.check()?;
        if stream.is_null() {
            return Err("Pro MegaMoE needs an explicit worker stream".into());
        }
        let (session, mode) = match (hybrid_w4a4, self.hybrid.as_ref()) {
            (false, _) => (self.session.ok_or("MegaMoE session is closed")?.as_ptr(), self.mode),
            (true, Some(hybrid)) if hybrid.layout.layout.get() == ProMegaMoeMode::W4A4 => {
                (hybrid.session.as_ptr(), ProMegaMoeMode::W4A4)
            }
            _ => return Err("Hybrid W4A4 call without the W4A4 session and layout".into()),
        };
        if self.group_drained
            || layer.rank != self.rank
            || layer.mode != self.mode
            || input.device != self.owner.device
            || input.logical_rows > self.max_rows
        {
            return Err("MegaMoE layer, precision, device, or packed row extent differs".into());
        }
        let rows = input.logical_rows;
        let hidden = compact(input.hidden_bf16, rows, HIDDEN, 2, BF16, input.device)?;
        let ids = compact(input.expert_ids_i32, rows, TOPK, 4, I32, input.device)?;
        let weights = compact(input.route_weights_f32, rows, TOPK, 4, F32, input.device)?;
        let output = compact(output, rows.max(1), HIDDEN, 2, BF16, input.device)?;
        if [hidden, ids, weights]
            .into_iter()
            .any(|source| overlaps(source, output))
        {
            return Err("MegaMoE packed output aliases an input allocation".into());
        }
        if let Some(log) = self.route_log.as_mut().filter(|_| rows > 0) {
            let slot = layer.layer() % ig_kernels::pro_r3_probe::ROUTE_LAYERS;
            unsafe {
                if rows <= ig_kernels::pro_r3_probe::ROUTE_ROWS {
                    ig_kernels::pro_r3_probe::route_log_on(
                        input.expert_ids_i32, rows, &mut log.ring, &mut log.rows, &mut log.counter, ROUTE_STEPS,
                        slot, stream,
                    )?;
                } else {
                    ig_kernels::pro_r3_probe::route_hist_on(input.expert_ids_i32, rows, &mut log.hist, slot, stream)?;
                    if slot == 0 {
                        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?;
                        log.prefill_steps.push((now.as_micros() as u64, rows as u32));
                    }
                    let step = log.prefill_steps.len().clamp(1, PREFILL_HIST_STEPS) - 1;
                    ig_kernels::pro_r3_probe::route_hist_step_on(
                        input.expert_ids_i32, rows, &mut log.step_hist, step, PREFILL_HIST_STEPS, slot, stream,
                    )?;
                }
            }
        }
        // R3 online expert balance: count the routed tokens of prefill calls by logical expert.
        if let Some(balance) = self.balance.as_mut().filter(|_| rows > DECODE_ROWS) {
            unsafe { balance.count(input.expert_ids_i32, rows, layer.layer(), stream)? };
        }
        // R3 expert placement: the operator consumes physical ids from the remapped buffer.
        // With the online balance the score routers emit physical ids themselves.
        let native = self.balance.is_some() && super::pro_expert_balance::native_ids(layer.layer());
        let ids = match self.remap.as_mut().filter(|_| rows > 0 && !native) {
            Some(remap) => {
                let remapped = unsafe { remap.apply(input.expert_ids_i32, rows, layer.layer(), stream)? };
                compact(remapped, rows, TOPK, 4, I32, input.device)?
            }
            None => ids,
        };
        let prepared = if hybrid_w4a4 {
            layer.routed.views_hybrid_w4a4()?
        } else {
            layer.routed.views(layer.shared.as_ref())?
        };
        let logical = rows as i32;
        // Varlen 2048: a 1025..=2048-row call takes a 1024-row call's tile config: the hint
        // stands for this call's block-M query and launch (both read it on this thread, inside
        // their calls) and the session's own hint comes back right after, failed or not.
        let long_hint = packed_entry && self.long_varlen_hint && long_varlen_hinted(rows);
        let big_hint = self.big_varlen_hint.filter(|_| !hybrid_w4a4 && (big_varlen_hinted(rows) || long_hint));
        if let Some(tokens) = big_hint {
            let hint = self.api.token_hint.ok_or("Pro varlen 2048 MegaMoE hint is not loaded")?;
            checked(unsafe { hint(session, logical, tokens) }, self.api.error, "varlen 2048 token hint")?;
        }
        let launched = unsafe {
            self.enqueue_packed_launch(session, mode, &prepared, [hidden, ids, weights, output], logical, input.device, stream)
        };
        if big_hint.is_some() {
            let hint = self.api.token_hint.ok_or("Pro varlen 2048 MegaMoE hint is not loaded")?;
            let (rows, tokens) = self.decode_hint.unwrap_or((-1, 0));
            let restored = checked(unsafe { hint(session, rows, tokens) }, self.api.error, "restore token hint");
            launched?;
            return restored;
        }
        launched
    }

    /// The predispatch and launch of [`Self::enqueue_packed_impl`] (`[hidden, ids, weights,
    /// output]` its checked compact tensors).
    unsafe fn enqueue_packed_launch(
        &mut self,
        session: *mut Session,
        mode: ProMegaMoeMode,
        prepared: &Weights,
        [hidden, ids, weights, output]: [Tensor; 4],
        logical: i32,
        device: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        match mode {
            ProMegaMoeMode::W4A4 => checked(
                unsafe { (self.api.a4)(session, &hidden, &ids, &weights, logical, stream) },
                self.api.error,
                "W4A4 predispatch",
            )?,
            ProMegaMoeMode::W4A8 => {
                let producer = self.producer.ok_or("W4A8 producer is closed")?.as_ptr();
                let mut views = [Tensor::empty(); INPUT_VIEWS];
                let mut block_m = 0;
                checked(
                    unsafe { (self.api.views)(session, views.as_mut_ptr()) },
                    self.api.error,
                    "W4A8 workspace views",
                )?;
                checked(
                    unsafe { (self.api.block)(session, logical, &mut block_m) },
                    self.api.error,
                    "W4A8 block M",
                )?;
                checked(
                    unsafe {
                        (self.api.a8)(
                            producer,
                            &hidden,
                            &ids,
                            &weights,
                            views.as_ptr(),
                            device,
                            block_m,
                            stream,
                        )
                    },
                    self.api.a8_error,
                    "W4A8 predispatch",
                )?;
            }
        }
        // R2 E (prefill timing only): split predispatch from the kernel.
        if stream == pt_stream() {
            record_launch_mark()?;
        }
        checked(
            unsafe { (self.api.launch)(session, prepared, &output, logical, stream) },
            self.api.error,
            "routed expert launch",
        )
    }

    /// Stop issuing work and destroy the caller's captured graphs before this
    /// call. All ranks pass the same group barrier as after_local_drain.
    pub fn shutdown(&mut self, after_local_drain: impl FnOnce() -> Result<()>) -> Result<()> {
        if self.session.is_none() && self.producer.is_none() && self.vmm.is_none() {
            return Ok(());
        }
        self.owner.check()?;
        ig_kernels::sync_per_thread()?;
        if let (Some(log), Some(dir)) = (self.route_log.as_ref(), r3_route_dump()) {
            ig_kernels::sync()?;
            if let Err(error) = log.dump(dir, self.rank) {
                eprintln!("MegaMoE rank {} route dump: {error}", self.rank.rank());
            }
        }
        if self.published && !self.group_drained {
            after_local_drain()?;
            self.group_drained = true;
        }
        self.close_local()
    }

    fn close_local(&mut self) -> Result<()> {
        crate::real::pro_r3_mega::report();
        if let Some(balance) = self.balance.as_ref() {
            balance.report();
        }
        crate::real::pro_r3_mega::uninstall();
        crate::real::pro_r3_fp4_sim::report_activations();
        if let Some(hybrid) = self.hybrid.take() {
            HYBRID_LAYOUT.with(|slot| slot.borrow_mut().take());
            eprintln!(
                "PRO_R3_HYBRID_SWITCHES {{\"rank\":{},\"switches\":{},\"switch_ms\":{:.1},\"gpu_ms\":{:.1},\"fast\":{}}}",
                self.rank.rank(), hybrid.layout.switches.get(), hybrid.layout.switch_us.get() as f64 / 1e3,
                hybrid.layout.clock.gpu_ms(), hybrid.layout.fast
            );
            COMBINED.with(|combined| {
                let combined = combined.borrow();
                eprintln!(
                    "PRO_LAYOUT_SWITCHES {{\"rank\":{},\"combined\":{},\"host_ms\":{:.1}}}",
                    self.rank.rank(), combined.switches, combined.host_us as f64 / 1e3
                );
            });
            unsafe { (self.api.close)(hybrid.session.as_ptr()) };
        }
        if let Some(session) = self.session.take() {
            unsafe { (self.api.close)(session.as_ptr()) };
        }
        if let Some(producer) = self.producer.take() {
            unsafe { (self.api.a8_close)(producer.as_ptr()) };
        }
        if let Some(vmm) = self.vmm {
            checked(
                unsafe { (self.api.vmm_close)(vmm.as_ptr()) },
                self.api.vmm_error,
                "workspace release",
            )?;
            self.vmm = None;
        }
        Ok(())
    }
}

impl Drop for ProMegaMoeRuntime {
    fn drop(&mut self) {
        if self.session.is_none() && self.producer.is_none() && self.vmm.is_none() {
            return;
        }
        if self.published && !self.group_drained {
            // A failed peer must not tear down a published workspace while
            // another rank may still use it. The worker group owns error exit.
            eprintln!(
                "MegaMoE rank {} dropped before group shutdown",
                self.rank.rank()
            );
            return;
        }
        let closed = self.owner.check().and_then(|()| self.close_local());
        if let Err(error) = closed {
            eprintln!("MegaMoE rank {} cleanup: {error}", self.rank.rank());
        }
    }
}

fn drain_failed_full_prefill(launched: Result<()>) -> Result<()> {
    if launched.is_err() {
        // Release new outputs only after a possibly enqueued launch drains.
        if let Err(error) = ig_kernels::sync_per_thread() {
            eprintln!("Pro MegaMoE full prefill error drain failed: {error}");
            std::process::exit(1);
        }
    }
    launched
}

#[cfg(test)]
mod full_prefill_tests {
    use super::*;

    #[test]
    fn upstream_score_bound_covers_all_rows_with_a_distinct_aligned_dummy() {
        let bytes = score_bound_bytes();
        assert_eq!(i32::from_le_bytes(bytes[..4].try_into().unwrap()), 8192);
        assert_eq!(bytes.len(), 32);
        assert_eq!(&bytes[16..20], &[0; 4]);
    }

    #[test]
    fn upstream_hash_uses_full_span_i64_token_ids() {
        let mut ids = vec![0; 8192];
        ids[8191] = 129279;
        let bytes = encode_full_prefill_tokens(&ids).unwrap();
        assert_eq!(bytes.len(), 8192 * 8);
        assert_eq!(&bytes[8191 * 8..], &129279i64.to_le_bytes());
        ids[4096] = -1;
        assert!(encode_full_prefill_tokens(&ids).is_err());
        ids[4096] = 129280;
        assert!(encode_full_prefill_tokens(&ids).is_err());
        assert!(encode_full_prefill_tokens(&ids[..8191]).is_err());
    }

    #[test]
    fn full_prefill_uses_real_rows_and_reference_session_capacity() {
        assert!(validate_full_prefill(8320, 8192).is_ok());
        assert!(validate_full_prefill(8320, 0).is_ok());
        for rows in [1, 32, 128, 1024, 8191, 8193, 8320] {
            assert!(validate_full_prefill(8320, rows).is_err());
        }
        for capacity in [0, 128, 1024, 8192, 8319, 8321, 9600] {
            assert!(validate_full_prefill(capacity, 8192).is_err());
            assert!(validate_full_prefill(capacity, 0).is_err());
        }
    }
}

#[cfg(test)]
mod big_varlen_hint_tests {
    use super::*;

    /// DeepGEMM's MegaMoE BLOCK_M choice (sgl-deep-gemm 0.2.3.post2,
    /// `get_block_config_for_mega_moe`, the block_m part) for this model's 8 ranks, 384
    /// experts and top-6, as the bridge calls it: `num_tokens = max(rows, 1)` and the hint,
    /// if any, as `global_num_tokens` (a CPU transcription for these tests).
    fn deepgemm_block_m(rows: usize, global_num_tokens: Option<i64>) -> usize {
        let (ranks, experts, topk) = (EP_RANKS as f32, 384f32, 6f32);
        let total = global_num_tokens.map_or(rows.max(1) as f32 * ranks, |tokens| tokens as f32);
        let expected = total * topk / experts;
        let covered = expected + expected.sqrt();
        let mut block_m = if expected <= 10.0 { 16 } else { 32 };
        if expected > 24.0 {
            let mut blocks = (covered / 240.0).ceil() as usize;
            if blocks == 1 && covered > 192.0 && 384 / EP_RANKS < 14 {
                blocks = 2;
            }
            for candidate in [64, 128, 192, 240] {
                block_m = candidate;
                if (blocks * candidate) as f32 >= covered {
                    break;
                }
            }
        }
        block_m
    }

    #[test]
    fn the_varlen_2048_hint_gives_the_1024_row_tile_config() {
        // The hint: what a 1024-row call implies with no hint (1024 rows on each of 8 ranks).
        assert_eq!(BIG_VARLEN_MOE_TOKENS, 8192);
        assert_eq!(BIG_VARLEN_MOE_TOKENS, (crate::pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS * EP_RANKS) as i64);
        let wide = deepgemm_block_m(1024, None);
        assert_eq!(wide, 192);
        // Every hinted call (1025..=2048 rows) takes exactly that BLOCK_M.
        for rows in [1025, 1500, 2047, 2048] {
            assert!(big_varlen_hinted(rows), "{rows}");
            assert_eq!(deepgemm_block_m(rows, Some(BIG_VARLEN_MOE_TOKENS)), wide, "{rows}");
        }
        // (This heuristic would pick 192 for an unhinted 2048-row call too; the hint pins it.)
        assert_eq!(deepgemm_block_m(2048, None), 192);
        // Calls of at most 1024 rows, the official 8192-row prefill and the decode calls keep
        // their own choice (unhinted here; decode under its own 1024-token hint).
        for rows in [0, 1, 8, 32, 128, 256, 512, 1024, 2049, 4096, 8192] {
            assert!(!big_varlen_hinted(rows), "{rows}");
        }
        assert_eq!([8, 64, 128, 256, 512].map(|rows| deepgemm_block_m(rows, None)), [16, 16, 32, 64, 128]);
        assert_eq!(deepgemm_block_m(8192, None), 240);
        assert_eq!(deepgemm_block_m(32, Some(1024)), 32, "the decode hint selects BLOCK_M 32");
        // The bridge's own bound: at most the session's aligned tokens (8320) times the ranks.
        assert!(BIG_VARLEN_MOE_TOKENS <= (MAX_TOKENS * EP_RANKS) as i64);
    }

    /// Long prefill blocks: the 2049..=8192-row varlen calls take the same hint, so every long
    /// block call has the 1024-row call's BLOCK_M (unhinted the heuristic would switch between
    /// 192 and 240 by the row count); the official prompt's 8192-row calls are never hinted by
    /// this rule (the full prefill entry passes no packed flag).
    #[test]
    fn long_blocks_take_the_1024_row_tile_config() {
        let wide = deepgemm_block_m(1024, None);
        for rows in [2049, 3000, 4096, 6000, 8191, 8192] {
            assert!(long_varlen_hinted(rows) && !big_varlen_hinted(rows), "{rows}");
            assert_eq!(deepgemm_block_m(rows, Some(BIG_VARLEN_MOE_TOKENS)), wide, "{rows}");
        }
        assert_eq!([3000, 4096, 6000, 8192].map(|rows| deepgemm_block_m(rows, None)), [240, 192, 240, 240]);
        for rows in [0, 1, 128, 1024, 1025, 2048, 8193] {
            assert!(!long_varlen_hinted(rows), "{rows}");
        }
        const _: () = assert!(crate::pro_schedule::LONG_VARLEN_PREFILL_ROWS <= MAX_TOKENS);
    }
}

fn compact(
    buffer: &DeviceBuf,
    rows: usize,
    cols: usize,
    element_bytes: usize,
    dtype: i32,
    device: i32,
) -> Result<Tensor> {
    let bytes = rows.max(1) * cols * element_bytes;
    let data = buffer.ptr().cast_mut();
    if data.is_null() || buffer.bytes() != bytes || buffer.is_pinned() || buffer.device() != device
    {
        return Err(
            "MegaMoE packed input or output must be an exact resident device buffer".into(),
        );
    }
    Ok(Tensor {
        data,
        bytes: bytes as u64,
        sizes: [rows as i64, cols as i64, 0],
        strides: [cols as i64, 1, 0],
        ndim: 2,
        dtype,
    })
}

fn overlaps(a: Tensor, b: Tensor) -> bool {
    let ap = a.data.addr();
    let bp = b.data.addr();
    match (
        ap.checked_add(a.bytes as usize),
        bp.checked_add(b.bytes as usize),
    ) {
        (Some(ae), Some(be)) => ap < be && bp < ae,
        _ => true,
    }
}
