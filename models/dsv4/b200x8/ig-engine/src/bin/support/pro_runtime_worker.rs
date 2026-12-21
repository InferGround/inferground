//! Process-owned native runtime protocol; all eight peers participate in EP.
use ig_engine::{
    pro_schedule::{MAX_PACKED_BF16_PREFILL_ROWS, MAX_PLANNER_SLOTS_PER_OWNER, MAX_SLOTS_PER_OWNER, WIDE_PACKED_BF16_PREFILL_ROWS},
    *,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    io::{BufRead, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
type R<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[path = "pro_runtime_slots.rs"]
mod slot_protocol;
#[path = "pro_runtime_c128_graph_probe.rs"]
mod c128_graph_probe;
#[path = "pro_runtime_planner.rs"]
mod planner;
#[path = "pro_cpu_pin.rs"]
mod cpu_pin;
#[path = "pro_spin_lines.rs"]
mod spin_lines;
#[path = "pro_runtime_full_prefill.rs"]
mod full_prefill;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedArtifact {
    path: PathBuf,
    sha256: String,
}

/// Device memory the engine leaves free for allocations it does not budget itself (the
/// bridges' Torch temporaries, NCCL, cuBLASLt): 16 GiB. `IG_PRO_R3_HBM_RESERVE_MIB` lowers it
/// for measurement recipes whose graphs hold more resident buffers (R3 9.40: the four-lane
/// verify graph takes about 0.6 GiB more than the two-lane one).
///
/// Long geometry: a worker with a long region (`IG_PRO_LONG_POOL_PAGES` > 0) keeps 8 GiB by
/// default: its long pool (5.8 GB at 1M), long verify graph (4.07 GB) and long workspaces leave
/// the caching allocator about 3.3 GB under 16 GiB, and every long prefill step then trimmed and
/// reallocated it (measured: thousands of trims a rank, a 32K prompt five times slower; at 8 GiB
/// none, with a peak of 166.3 GiB of 178.4). `IG_PRO_LONG_HBM_RESERVE_MIB` sets it
/// (8192..=16384) and has no effect without a long region; `IG_PRO_R3_HBM_RESERVE_MIB` wins over
/// both. Without a long region: 16 GiB, as before.
fn hbm_reserve() -> u64 {
    static RESERVE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *RESERVE.get_or_init(|| {
        let long = ig_engine::pro_geometry::long_pool_pages().is_ok_and(|pages| pages > 0);
        let r3 = std::env::var("IG_PRO_R3_HBM_RESERVE_MIB").ok();
        let long_env = std::env::var("IG_PRO_LONG_HBM_RESERVE_MIB").ok();
        hbm_reserve_mib(r3, long_env, long).unwrap_or_else(|message| panic!("{message}")) << 20
    })
}

/// Long geometry's default reserve of a worker with a long region (`hbm_reserve`).
const LONG_HBM_RESERVE_MIB: u64 = 8192;

/// [`hbm_reserve`]'s MiB from its two settings and whether the worker has a long region.
fn hbm_reserve_mib(r3: Option<String>, long_env: Option<String>, long: bool) -> std::result::Result<u64, String> {
    let parse = |name: &str, value: String| value.parse::<u64>().ok().filter(|mib| (8192..=16384).contains(mib))
        .ok_or_else(|| format!("{name} must be 8192..=16384, not {value}"));
    match (r3, long_env) {
        (Some(value), _) => parse("IG_PRO_R3_HBM_RESERVE_MIB", value),
        (None, Some(value)) if long => parse("IG_PRO_LONG_HBM_RESERVE_MIB", value),
        _ if long => Ok(LONG_HBM_RESERVE_MIB),
        _ => Ok(16384),
    }
}

impl PackedArtifact {
    fn borrow(&self) -> R<ProPackedArtifact<'_>> {
        if !self.path.is_absolute()
            || self.sha256.len() != 64
            || !self.sha256.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err("Pro packed artifact requires an absolute path and lowercase SHA256".into());
        }
        Ok(ProPackedArtifact { path: &self.path, sha256: &self.sha256 })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedArtifacts {
    schema: u32,
    writer_bridge: PackedArtifact,
    swa_module: PackedArtifact,
    c4_module: PackedArtifact,
    c128_module: PackedArtifact,
    flash_bridge: PackedArtifact,
    flash_legacy_elf: PathBuf,
    c4_index: Option<PackedC4Index>,
    /// Long geometry: the long FlashMLA bridge and the long paged C4 index set; needed when
    /// IG_PRO_LONG_POOL_PAGES > 0, absent otherwise.
    #[serde(default)]
    long: Option<PackedLongArtifacts>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedLongArtifacts {
    flash_bridge: PackedArtifact,
    c4_index: PackedC4Index,
    /// The long nonpaged C4 indexer (loaded unless IG_PRO_LONG_NONPAGED_INDEXER=0).
    #[serde(default)]
    c4_nonpaged: Option<PackedC4NonpagedLong>,
    /// The long C128 layers' device index combine (loaded unless IG_PRO_LONG_C128_DEVICE=0).
    #[serde(default)]
    c128_combine: Option<PackedC128Combine>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedC128Combine {
    launcher: PackedArtifact,
    search_steps: u32,
    kernels: Vec<PackedC128Kernel>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedC128Kernel {
    width: usize,
    cubin: PackedArtifact,
}

impl PackedC128Combine {
    fn borrow(&self) -> R<ProC128CombineArtifacts<'_>> {
        Ok(ProC128CombineArtifacts {
            launcher: self.launcher.borrow()?,
            search_steps: self.search_steps,
            kernels: self.kernels.iter().map(|kernel| Ok((kernel.width, kernel.cubin.borrow()?))).collect::<R<Vec<_>>>()?,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedC4NonpagedLong {
    bridge: PackedArtifact,
    gather: PackedArtifact,
    gather_kernel: String,
    gather_shared_bytes: u32,
}

impl PackedC4NonpagedLong {
    fn borrow(&self) -> R<ProC4NonpagedLongArtifacts<'_>> {
        Ok(ProC4NonpagedLongArtifacts {
            bridge: self.bridge.borrow()?,
            gather: self.gather.borrow()?,
            gather_kernel: &self.gather_kernel,
            gather_shared_bytes: self.gather_shared_bytes,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedC4Index {
    store: PackedArtifact,
    fused_k: Option<PackedArtifact>,
    score: Option<PackedC4Score>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackedC4Score {
    query: PackedArtifact,
    mqa: PackedArtifact,
    cubin: PackedArtifact,
    metadata: PackedArtifact,
}

impl PackedC4Index {
    fn borrow(&self) -> R<ProPackedC4IndexArtifacts<'_>> {
        let score = self.score.as_ref().map(|score| -> R<_> {
            Ok(ProPackedC4ScoreArtifacts {
                query: score.query.borrow()?, mqa: score.mqa.borrow()?,
                cubin: score.cubin.borrow()?, metadata: score.metadata.borrow()?,
            })
        }).transpose()?;
        Ok(ProPackedC4IndexArtifacts {
            store: self.store.borrow()?, score,
            fused_k: self.fused_k.as_ref().map(PackedArtifact::borrow).transpose()?,
        })
    }
}

impl PackedArtifacts {
    fn borrow(&self) -> R<ProPackedArtifacts<'_>> {
        if self.schema != 1 || !self.flash_legacy_elf.is_absolute() {
            return Err("Pro packed artifact schema or legacy ELF path differs".into());
        }
        Ok(ProPackedArtifacts {
            writer_bridge: self.writer_bridge.borrow()?,
            swa_module: self.swa_module.borrow()?,
            c4_module: Some(self.c4_module.borrow()?),
            c128_module: Some(self.c128_module.borrow()?),
            flash_bridge: self.flash_bridge.borrow()?,
            c4_index: self.c4_index.as_ref().map(PackedC4Index::borrow).transpose()?,
            flash_legacy_elf: &self.flash_legacy_elf,
            long: self.long.as_ref().map(|long| -> R<_> {
                Ok(ProPackedLongArtifacts {
                    flash_bridge: long.flash_bridge.borrow()?, c4_index: long.c4_index.borrow()?,
                    c4_nonpaged: long.c4_nonpaged.as_ref().map(PackedC4NonpagedLong::borrow).transpose()?,
                    c128_combine: long.c128_combine.as_ref().map(PackedC128Combine::borrow).transpose()?,
                })
            }).transpose()?,
        })
    }
}

fn packed_artifacts(args: &[String], enable_slots: bool) -> R<Option<PackedArtifacts>> {
    if !args.iter().any(|arg| arg == "--packed-slot-artifacts") {
        return Ok(None);
    }
    if !enable_slots || args.iter().filter(|arg| *arg == "--packed-slot-artifacts").count() != 1 {
        return Err("Pro packed slot manifest requires --enable-slot-steps and exactly one path".into());
    }
    let path = Path::new(arg(args, "--packed-slot-artifacts")?);
    if !path.is_absolute() {
        return Err("Pro packed slot manifest requires an absolute path".into());
    }
    let manifest: PackedArtifacts = serde_json::from_slice(&std::fs::read(path)?)?;
    manifest.borrow()?;
    Ok(Some(manifest))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WoaFp8Assets {
    schema: u32,
    quant: PackedArtifact,
    launch: PackedArtifact,
    cubin: PackedArtifact,
}

fn woa_fp8_requested(packed: bool, megamoe: bool) -> R<Option<WoaFp8Assets>> {
    let Some(path) = std::env::var_os("PRO_NATIVE_WOA_FP8_MANIFEST") else { return Ok(None); };
    let path = PathBuf::from(path);
    if !packed || !megamoe || !path.is_absolute() {
        return Err("Pro FP8 WoA requires packed MegaMoE and an absolute artifact manifest".into());
    }
    let assets: WoaFp8Assets = serde_json::from_slice(&std::fs::read(path)?)?;
    if assets.schema != 1 { return Err("Pro FP8 WoA artifact schema differs".into()); }
    Ok(Some(assets))
}

fn b32_attention_requested(args: &[String], flag: &str, megamoe: bool, slots: usize) -> R<Option<bool>> {
    let count = args.iter().filter(|arg| *arg == flag).count();
    if count == 0 {
        return Ok(None);
    }
    if count != 1 || !megamoe || slots != MAX_PLANNER_SLOTS_PER_OWNER {
        return Err("Pro B32 attention batching requires one mode and 32 packed MegaMoE slots".into());
    }
    match arg(args, flag)? {
        "batched" => Ok(Some(false)),
        "verify" => Ok(Some(true)),
        _ => Err("Pro B32 attention mode must be batched or verify".into()),
    }
    }

/// Eight non-empty, distinct entries: one device per rank.
fn eight_visible_devices(visible: &str) -> bool {
    let ids: Vec<&str> = visible.split(',').map(str::trim).collect();
    ids.len() == 8 && ids.iter().all(|id| !id.is_empty())
        && ids.iter().collect::<std::collections::HashSet<_>>().len() == 8
}

fn tp_bf16_head_requested(args: &[String], has_packed_megamoe: bool) -> R<bool> {
    let count = args.iter().filter(|arg| *arg == "--tp-bf16-head").count();
    if count > 1 || (count == 1 && !has_packed_megamoe) {
        return Err("Pro TP8 BF16 head requires one flag and packed MegaMoE assets".into());
    }
    Ok(count == 1)
}

fn packed_bf16_prefill_requested(args: &[String], has_packed_megamoe: bool) -> R<bool> {
    let count = args.iter().filter(|arg| *arg == "--packed-bf16-prefill").count();
    if count > 1 || (count == 1 && !has_packed_megamoe) {
        return Err("Pro BF16 sparse prefill requires one flag and packed MegaMoE assets".into());
    }
    Ok(count == 1)
}

fn packed_bf16_prefill_rows(args: &[String], enabled: bool, megamoe_rows: usize) -> R<usize> {
    let flag = "--packed-bf16-prefill-rows";
    let count = args.iter().filter(|arg| *arg == flag).count();
    if count == 0 {
        return Ok(MAX_PLANNER_SLOTS_PER_OWNER);
    }
    let rows = arg(args, flag)?.parse::<usize>()?;
    if count != 1 || !enabled || rows > megamoe_rows
        || !matches!(rows, MAX_PACKED_BF16_PREFILL_ROWS | WIDE_PACKED_BF16_PREFILL_ROWS)
    {
        return Err("Pro BF16 prefill row override requires matching 128 or 1024 MegaMoE capacity".into());
    }
    Ok(rows)
}

fn packed_slot_limit(args: &[String], has_artifacts: bool, megamoe_rows: usize) -> R<usize> {
    let count = args.iter().filter(|arg| *arg == "--packed-slot-limit").count();
    if count == 0 {
        return Ok(MAX_SLOTS_PER_OWNER);
    }
    if !has_artifacts || count != 1 {
        return Err("Pro packed slot limit requires one flag and packed slot artifacts".into());
    }
    let limit: usize = arg(args, "--packed-slot-limit")?.parse()?;
    let full_megamoe = limit == MAX_PLANNER_SLOTS_PER_OWNER && megamoe_rows >= limit;
    if !matches!(limit, MAX_SLOTS_PER_OWNER | PRO_PACKED_MASKED_SLOTS_PER_OWNER) && !full_megamoe {
        return Err("Pro packed slots require two, eight, or MegaMoE thirty-two-row capacity".into());
    }
    Ok(limit)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MegaMoeArtifacts {
    schema: u32,
    bridge: PackedArtifact,
    deep_gemm_package: PathBuf,
    cuda_home: PathBuf,
    w4a8_producer: Option<PackedArtifact>,
    max_rows: usize,
}

impl MegaMoeArtifacts {
    fn load(args: &[String], packed_attention: bool) -> R<Option<(ProMegaMoeMode, Self)>> {
        let mode_count = args.iter().filter(|arg| *arg == "--expert-mode").count();
        let manifest_count = args.iter().filter(|arg| *arg == "--megamoe-artifacts").count();
        if mode_count == 0 && manifest_count == 0 {
            return Ok(None);
        }
        if !packed_attention || mode_count != 1 || manifest_count != 1 {
            return Err("Pro MegaMoE requires packed attention, one mode and one manifest".into());
        }
        let mode = match arg(args, "--expert-mode")? {
            "w4a4" => ProMegaMoeMode::W4A4,
            "w4a8" => ProMegaMoeMode::W4A8,
            _ => return Err("Pro expert mode must be w4a4 or w4a8".into()),
        };
        let path = Path::new(arg(args, "--megamoe-artifacts")?);
        if !path.is_absolute() || std::fs::metadata(path)?.len() > 65536 {
            return Err("Pro MegaMoE requires an absolute manifest path with a bounded size".into());
        }
        let manifest: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        if manifest.schema != 1
            || !manifest.deep_gemm_package.is_absolute()
            || !manifest.cuda_home.is_absolute()
            || manifest.max_rows == 0
            || manifest.max_rows > 8320
            || manifest.w4a8_producer.is_some() != (mode == ProMegaMoeMode::W4A8)
        {
            return Err("Pro MegaMoE manifest does not match the selected runtime mode".into());
        }
        Ok(Some((mode, manifest)))
    }

    fn config<'a>(
        &'a self, mode: ProMegaMoeMode, rank: ProRank, rendezvous: &'a Path,
    ) -> R<ProMegaMoeConfig<'a>> {
        let artifact = |entry: &'a PackedArtifact| {
            entry.borrow().map(|artifact| ProMegaMoeArtifact {
                path: artifact.path,
                sha256: artifact.sha256,
            })
        };
        Ok(ProMegaMoeConfig {
            rank,
            device: rank.rank() as i32,
            peer_devices: [0, 1, 2, 3, 4, 5, 6, 7],
            mode,
            max_rows: self.max_rows,
            reserve_bytes: hbm_reserve(),
            rendezvous,
            rendezvous_timeout_ms: 120_000,
            bridge: artifact(&self.bridge)?,
            deep_gemm_package: &self.deep_gemm_package,
            cuda_home: &self.cuda_home,
            w4a8_producer: self.w4a8_producer.as_ref().map(artifact).transpose()?,
        })
    }
}

fn arg<'a>(args: &'a [String], name: &str) -> R<&'a str> {
    let i = args
        .iter()
        .position(|v| v == name)
        .ok_or_else(|| format!("argument {name} absent"))?;
    Ok(args.get(i + 1).ok_or("argument value absent")?)
}
fn option<'a>(args: &'a [String], name: &str, default: &'a str) -> &'a str {
    arg(args, name).unwrap_or(default)
}
pub fn emit(v: &Value) -> R<()> {
    let mut out = std::io::stdout().lock();
    serde_json::to_writer(&mut out, v)?;
    writeln!(out)?;
    out.flush()?;
    Ok(())
}
fn rendezvous(library: &Path, root: &Path, rank: usize) -> R<Vec<u8>> {
    if !root.is_dir() {
        return Err("Pro rendezvous directory absent".into());
    }
    let file = root.join("nccl-id.bin");
    if rank == 0 {
        if file.exists() {
            return Err("stale Pro communicator rendezvous".into());
        }
        let id = ProNccl::unique_id(library)?;
        let tmp = root.join("nccl-id.partial");
        std::fs::write(&tmp, &id)?;
        std::fs::rename(tmp, &file)?;
        Ok(id)
    } else {
        let deadline = Instant::now() + Duration::from_secs(120);
        while !file.is_file() {
            if Instant::now() > deadline {
                return Err("Pro rendezvous timed out".into());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let id = std::fs::read(file)?;
        if id.len() != 128 {
            return Err("Pro communicator UID extent differs".into());
        }
        Ok(id)
    }
}
pub fn run() -> R<()> {
    run_with(std::env::args().collect())
}

/// [`run`] with an explicit command line (`args[0]` is the program name): the
/// `inferground worker` entry of `dsv4pro-serve` passes the worker flags it built.
pub fn run_args(args: Vec<String>) -> std::result::Result<(), String> {
    run_with(args).map_err(|error| error.to_string())
}

fn run_with(args: Vec<String>) -> R<()> {
    if args.get(1).is_some_and(|arg| arg == "--plan-slots") {
        return planner::run(
            arg(&args, "--epoch")?.parse()?,
            arg(&args, "--max-context")?.parse()?,
            arg(&args, "--prefill-rows")?.parse()?,
            args.iter().any(|flag| flag == "--variable-full-prefill"),
        );
    }
    if args.iter().any(|v| v == "--help") {
        println!("ig-pro-runtime --rank R --rendezvous DIR --nccl-library LIB --frequency-cache DIR --runtime DIR --model DIR [--max-context N] [--enable-slot-steps [--packed-slot-artifacts JSON [--packed-slot-limit 8|32] [--packed-bf16-prefill [--packed-bf16-prefill-rows 128|1024]]]] [--expert-mode w4a4|w4a8 --megamoe-artifacts JSON [--tp-bf16-head] [--b32-attention-finish batched|verify] [--b32-attention-prepare batched|verify]]; NDJSON reset/step/describe/quit protocol");
        return Ok(());
    }
    if args.iter().any(|value| value == "--c128-resident-graph-probe") {
        return c128_graph_probe::run(&args);
    }
    if args.iter().any(|value| value == "--host-prefetch-check") {
        if std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|value| !value.is_empty())
            || [
                "--runtime",
                "--rendezvous",
                "--nccl-library",
                "--device",
                "--collective-probe",
                "--state-probe",
                "--enable-slot-steps",
                "--packed-slot-artifacts",
                "--packed-slot-limit",
                "--packed-bf16-prefill",
                "--packed-bf16-prefill-rows",
                "--variable-full-prefill",
                "--b32-attention-finish",
                "--b32-attention-prepare",
                "--tp-bf16-head",
                "--expert-mode",
                "--megamoe-artifacts",
            ]
            .iter()
            .any(|flag| args.iter().any(|value| value == flag))
        {
            return Err(
                "CPU host-prefetch-check requires hidden CUDA devices and no GPU options".into(),
            );
        }
        let rank: usize = option(&args, "--rank", "0").parse()?;
        let rank = ProRank::new(rank, 8)?;
        let layers = arg(&args, "--layers")?
            .split(',')
            .map(str::parse)
            .collect::<std::result::Result<Vec<usize>, _>>()?;
        let threads: usize = option(&args, "--load-threads", "4").parse()?;
        let source = ProCheckpoint::open(&PathBuf::from(arg(&args, "--model")?))?;
        emit(&source.host_prefetch_check(rank, &layers, threads)?)?;
        return Ok(());
    }
    let rank: usize = arg(&args, "--rank")?.parse()?;
    let owner = ProRank::new(rank, 8)?;
    // R2 D-3e: `IG_PRO_MAIN_CPUS` (one CPU per rank): every thread starts on that
    // CPU's NUMA node; `begin_slots` then pins the control thread to the CPU.
    if let Some(cpu) = cpu_pin::listed_cpu("IG_PRO_MAIN_CPUS", rank) {
        let node = cpu_pin::without_reserved(
            cpu_pin::node_cpus(cpu).ok_or("IG_PRO_MAIN_CPUS names a CPU outside every NUMA node")?);
        cpu_pin::pin_current_thread(&node)?;
        eprintln!("PRO_CPU_PIN {}", json!({"rank": rank, "main_cpu": cpu, "node_cpus": node.len()}));
    }
    // R2 D-3e (`IG_PRO_DISCARD=1`, off by default: glibc cross-thread frees
    // contend for the control thread's arena during staging).
    if std::env::var("IG_PRO_DISCARD").as_deref() == Ok("1") {
        slot_protocol::start_discard()?;
    }
    let enable_slots = args.iter().any(|value| value == "--enable-slot-steps");
    let packed = packed_artifacts(&args, enable_slots)?;
    let megamoe = MegaMoeArtifacts::load(&args, packed.is_some())?;
    let full_prefill = full_prefill::load(&args)?;
    let b32_padding = std::env::var("PRO_R1_NATIVE_B32_PADDED_LIVE").as_deref() == Ok("1");
    if b32_padding && full_prefill.is_none() {
        return Err("Padded B32 live requires the fixed full prefill worker".into());
    }
    let megamoe_rows = megamoe.as_ref().map_or(0, |(_, manifest)| manifest.max_rows);
    let slot_limit = packed_slot_limit(&args, packed.is_some(), megamoe_rows)?;
    let bf16_prefill = packed_bf16_prefill_requested(&args, megamoe.is_some())?;
    let bf16_prefill_rows = packed_bf16_prefill_rows(&args, bf16_prefill, megamoe_rows)?;
    let variable = args.iter().any(|flag| flag == "--variable-full-prefill");
    if variable && (full_prefill.is_none() || !bf16_prefill || bf16_prefill_rows != 128) {
        return Err("Pro variable full prefill also requires sparse BF16 M128 support".into());
    }
    let b32_finish = b32_attention_requested(&args, "--b32-attention-finish", megamoe.is_some(), slot_limit)?;
    let b32_prepare = b32_attention_requested(&args, "--b32-attention-prepare", megamoe.is_some(), slot_limit)?;
    let tp_head = tp_bf16_head_requested(&args, megamoe.is_some())?;
    let max_context: usize = option(&args, "--max-context", "8320").parse()?;
    if full_prefill.is_some()
        && (megamoe_rows != full_prefill::CAPACITY
            || bf16_prefill != variable || slot_limit != MAX_PLANNER_SLOTS_PER_OWNER
            || max_context != 9472
            || std::env::var("IG_PRO_FUSED_PACKED_WQKV").as_deref() != Ok("1"))
    {
        return Err("Full prefill requires its manifest, fused WQKV, 32 slots, context 9472 and MegaMoE 8320".into());
    }
    if megamoe.is_some() && args.iter().any(|arg| matches!(arg.as_str(), "--collective-probe" | "--state-probe")) {
        return Err("Pro MegaMoE mode requires native packed slot execution".into());
    }
    // serve passes its own CUDA_VISIBLE_DEVICES on, or 0-7 when it has none
    // (dsv4pro-serve launch.rs, default_visible_devices).
    let visible = std::env::var("CUDA_VISIBLE_DEVICES")?;
    if !eight_visible_devices(&visible) {
        return Err("Pro worker requires eight distinct visible devices in CUDA_VISIBLE_DEVICES".into());
    }
    ig_kernels::set_device(rank as i32)?;
    let library = PathBuf::from(arg(&args, "--nccl-library")?);
    let rendezvous_root = PathBuf::from(arg(&args, "--rendezvous")?);
    let uid = rendezvous(&library, &rendezvous_root, rank)?;
    if args.iter().any(|v| v == "--collective-probe") {
        return super::runtime_probe::collective(
            &library,
            &uid,
            owner,
            &PathBuf::from(arg(&args, "--out")?),
        );
    }
    let checkpoint = PathBuf::from(arg(&args, "--model")?);
    let runtime = PathBuf::from(arg(&args, "--runtime")?);
    let frequencies = PathBuf::from(arg(&args, "--frequency-cache")?);
    if args.iter().any(|v| v == "--state-probe") {
        return super::runtime_probe::state(
            &checkpoint,
            &runtime,
            &frequencies,
            owner,
            max_context,
            &PathBuf::from(arg(&args, "--fixtures")?),
            &PathBuf::from(arg(&args, "--out")?),
        );
    }
    let megamoe_root = rendezvous_root.join("megamoe");
    let megamoe_config = megamoe.as_ref()
        .map(|(mode, manifest)| manifest.config(*mode, owner, &megamoe_root))
        .transpose()?;
    let woa_assets = woa_fp8_requested(packed.is_some(), megamoe_config.is_some())?;
    let woa = woa_assets.as_ref().map(|assets| -> R<_> {
        Ok(ig_engine::ProWoaFp8Artifacts {
            quant: assets.quant.borrow()?, launch: assets.launch.borrow()?, cubin: assets.cubin.borrow()?,
        })
    }).transpose()?;
    let mut model = ProModel::load_with_options(
        &checkpoint,
        &runtime,
        &frequencies,
        &library,
        &uid,
        owner,
        rank as i32,
        max_context,
        hbm_reserve(),
        megamoe_config,
        woa,
        tp_head,
    )?;
    let post_model_load_start = Instant::now();
    if let Some(packed) = &packed {
        if let Some(full) = &full_prefill {
            model.enable_full_prefill_attention(&frequencies, packed.borrow()?, full.borrow()?, hbm_reserve(), b32_padding)?;
        } else if bf16_prefill_rows == WIDE_PACKED_BF16_PREFILL_ROWS {
            model.enable_packed_slot_attention_for_prefill(
                &frequencies, packed.borrow()?, hbm_reserve(), slot_limit, bf16_prefill_rows,
            )?;
        } else {
            model.enable_packed_slot_attention_with_limit(
                &frequencies, packed.borrow()?, hbm_reserve(), slot_limit,
            )?;
        }
        if variable {
            // The variable chunks' rows per owner and step (128 or 1024; or 2048, the
            // varlen block of whole spans).
            let rows = match ig_engine::pro_host::settings::var("IG_PRO_VARIABLE_PREFILL_ROWS").as_deref() {
                None | Some("128") => MAX_PACKED_BF16_PREFILL_ROWS,
                Some("1024") => WIDE_PACKED_BF16_PREFILL_ROWS,
                Some("2048") => ig_engine::pro_schedule::BIG_VARLEN_PREFILL_ROWS,
                Some(other) => return Err(format!("IG_PRO_VARIABLE_PREFILL_ROWS={other}: expected 128, 1024 or 2048").into()),
            };
            model.enable_variable_full_prefill_rows(packed.flash_bridge.borrow()?, rows)?;
            // Varlen prefill: the row buckets' mHC plans, when the manifest carries them.
            if ig_engine::pro_host::settings::on("IG_PRO_VARLEN_PREFILL") {
                match full_prefill.as_ref().map(|full| full.varlen_mhc()).transpose()?.flatten() {
                    Some(buckets) => model.enable_varlen_mhc(buckets)?,
                    // The 2048-row block runs the 1024 bucket's plan per piece; the generic HC
                    // operators take at most 1024 rows.
                    None if rows == ig_engine::pro_schedule::BIG_VARLEN_PREFILL_ROWS => {
                        return Err("IG_PRO_VARIABLE_PREFILL_ROWS=2048 needs the full-prefill manifest's varlen mHC plans".into());
                    }
                    None => {}
                }
                // Item B4: the C4 layers' device selection needs SGLang's combine cubins.
                if ig_engine::pro_host::settings::on("IG_PRO_C4_DEVICE_PLAN") {
                    let combine = full_prefill.as_ref().map(|full| full.varlen_c4_combine()).transpose()?.flatten()
                        .ok_or("IG_PRO_C4_DEVICE_PLAN needs the full-prefill manifest's varlen_c4_combine")?;
                    model.enable_c4_device_plan(&combine)?;
                }
            }
        } else if bf16_prefill {
            model.enable_packed_bf16_prefill_with_rows(
                packed.flash_bridge.borrow()?, bf16_prefill_rows,
            )?;
        }
    }
    if let Some(verify) = b32_finish {
        model.enable_b32_attention_finish(verify)?;
    }
    if let Some(verify) = b32_prepare {
        model.enable_b32_attention_prepare(verify)?;
    }
    match std::env::var("IG_PRO_RESIDENT_B32_HEAD").as_deref() {
        Ok("1") => model.enable_b32_sampled_head(false)?,
        Ok("verify") => model.enable_b32_sampled_head(true)?,
        Ok("0") | Err(std::env::VarError::NotPresent) => (),
        _ => return Err("Pro B32 sampled head selector must be 0, 1, or verify".into()),
    }
    let post_model_load_seconds = post_model_load_start.elapsed().as_secs_f64();
    let mut ready = json!({"type":"ready","rank":rank,"model":model.descriptor()?});
    ready["model"]["post_model_load_seconds"] = json!(post_model_load_seconds);
    if let Some(assets) = woa_assets {
        ready["model"]["woa_fp8"] = json!({"quant_sha256":assets.quant.sha256,
            "launch_sha256":assets.launch.sha256,"cubin_sha256":assets.cubin.sha256});
    }
    if let Some(mode) = model.b32_attention_prepare_mode() {
        ready["model"]["b32_attention_prepare"] = json!(mode);
    }
    if let Some(mode) = model.b32_attention_finish_mode() {
        ready["model"]["b32_attention_finish"] = json!(mode);
    }
    if model.packed_slot_attention_enabled() {
        ready["slot_attention_backend"] = json!("packed_flashmla_v4_eager");
    }
    if let Some(prefill) = model.packed_bf16_prefill_backend() {
        ready["slot_prefill_backend"] = json!(prefill);
        let rows = if full_prefill.is_some() { full_prefill::PREFILL } else { bf16_prefill_rows };
        ready["slot_prefill_max_rows"] = json!(rows);
        if variable {
            ready["model"]["variable_full_prefill"] = json!(true);
        }
    }
    if b32_padding {
        ready["b32_padded_live"] = json!(true);
    }
    if let Some(mode) = model.megamoe_mode() {
        ready["slot_expert_backend"] = json!(mode.name());
        if full_prefill.is_some() {
            ready["slot_expert_requested_rows"] = json!(megamoe_rows);
        }
    }
    let mut slots = slot_protocol::SlotProtocol::default();
    let stdin = std::io::stdin();
    let trace_root = args
        .iter()
        .position(|a| a == "--trace-dir")
        .map(|i| PathBuf::from(&args[i + 1]));
    model.enable_w4a4_parity_trace(trace_root.as_deref())?;
    model.enable_padding_dump()?;
    model.enable_crash_diag()?;
    emit(&ready)?;
    // R2 D-3e (`IG_PRO_SPIN_WAIT=1`): spin on the command pipe so the control
    // core keeps its frequency between steps (see `pro_spin_lines.rs`).
    let mut lines: Box<slot_protocol::CommandLines<'_>> = if spin_lines::enabled("IG_PRO_SPIN_WAIT") {
        Box::new(spin_lines::SpinLines::new(std::io::stdin())?)
    } else {
        Box::new(std::io::BufReader::new(stdin).lines())
    };
    // R2 E-19b: the command a chained prefill already read and parsed.
    let mut ahead: Option<Option<slot_protocol::Ahead>> = None;
    loop {
        let (packet, checked) = match ahead.take() {
            Some(None) => break,
            Some(Some(next)) => (next.packet, next.plan),
            None => {
                let Some(line) = lines.next() else { break };
                let line = line?;
                let parse = slot_protocol::prepare_timing::enabled().then(Instant::now);
                let packet: Value = serde_json::from_str(&line)?;
                if let Some(clock) = parse {
                    slot_protocol::prepare_timing::parsed(line.len(), clock.elapsed());
                }
                (packet, None)
            }
        };
        let id = packet["id"].as_u64().ok_or("Pro command ID absent")?;
        match packet["op"].as_str().ok_or("Pro operation absent")? {
            "reset" => {
                if slots.active() {
                    return Err("Pro legacy reset cannot replace an active slot epoch".into());
                }
                let epoch = packet["epoch"].as_u64().ok_or("Pro epoch absent")?;
                let start = Instant::now();
                model.reset(epoch)?;
                emit(
                    &json!({"type":"reset","rank":rank,"id":id,"epoch":epoch,"seconds":start.elapsed().as_secs_f64()}),
                )?;
            }
            "describe" => {
                emit(&json!({"type":"describe","rank":rank,"id":id,"model":model.descriptor()?}))?
            }
            "enable_b32_graph_live" => {
                if slots.active() || !enable_slots {
                    return Err("Pro B32 live graph needs an inactive configured slot epoch".into());
                }
                model.enable_b32_eager_reseed()?;
                emit(&json!({"type":"enable_b32_graph_live","id":id,"rank":rank,
                             "max_replays":ig_engine::B32_LIVE_MAX_REPLAYS}))?;
            }
            "enable_b32_graph_witness" => {
                if slots.active() {
                    return Err("Pro B32 witness needs an inactive slot epoch".into());
                }
                model.enable_b32_graph_raw_state()?;
                emit(&json!({"type":"enable_b32_graph_witness","id":id,"rank":rank}))?;
            }
            "verify_b32_terminal_graph" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct TerminalAssets {
                    bridge: PackedArtifact,
                    mhc: PackedArtifact,
                    rms: PackedArtifact,
                }
                if slots.active() {
                    return Err("Pro terminal graph needs an inactive slot epoch".into());
                }
                let assets: TerminalAssets = serde_json::from_value(packet["assets"].clone())?;
                let proof = model.verify_b32_terminal_graph(
                    assets.bridge.borrow()?, assets.mhc.borrow()?, assets.rms.borrow()?,
                )?;
                emit(&json!({"type":"verify_b32_terminal_graph", "id":id, "rank":rank, "proof":proof}))?;
            }
            "verify_b32_score_graph" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Assets {
                    bridge: PackedArtifact,
                    cubin: PackedArtifact,
                }
                if slots.active() {
                    return Err("Pro B32 Score graph needs an inactive slot epoch".into());
                }
                let assets: Assets = serde_json::from_value(packet["assets"].clone())?;
                let proof = model.verify_b32_score_graph(assets.bridge.borrow()?, assets.cubin.borrow()?)?;
                emit(&json!({"type":"verify_b32_score_graph", "id":id, "rank":rank, "proof":proof}))?;
            }
            command @ ("verify_w4a8_b32_ffn_tail_graph" | "verify_w4a8_b32_hash_ffn_graph"
                       | "verify_w4a4_b32_shared_ffn_graph") => {
                if slots.active() {
                    return Err("Pro FFN graph needs an inactive slot epoch".into());
                }
                let proof = if command == "verify_w4a8_b32_hash_ffn_graph" {
                    model.verify_w4a8_b32_hash_ffn_graph()?
                } else if command == "verify_w4a4_b32_shared_ffn_graph" {
                    model.verify_w4a4_b32_shared_ffn_graph()?
                } else {
                    model.verify_w4a8_b32_ffn_tail_graph()?
                };
                emit(&json!({"type":command,"rank":rank,"id":id,"proof":proof}))?;
            }
            "expert_batch_mode" => {
                let epoch = packet["epoch"]
                    .as_u64()
                    .ok_or("Pro diagnostic epoch absent")?;
                let enabled = packet["enabled"]
                    .as_bool()
                    .ok_or("Pro diagnostic mode absent")?;
                model.set_gathered_expert_batch_for_diagnostic(epoch, enabled)?;
                emit(
                    &json!({"type":"expert_batch_mode","rank":rank,"id":id,"epoch":epoch,"enabled":enabled}),
                )?;
            }
            "step" => {
                let epoch = packet["epoch"].as_u64().ok_or("Pro epoch absent")?;
                let inputs: Vec<Vec<i32>> = serde_json::from_value(packet["inputs"].clone())?;
                let needs: Vec<bool> = serde_json::from_value(packet["need_logits"].clone())?;
                if needs.len() != 8 {
                    return Err("Pro logits descriptor needs eight entries".into());
                }
                let result = model.forward(epoch, &inputs, needs[rank])?;
                let mut token = None;
                let mut logprob: Option<f64> = None;
                let mut trace = None;
                if let Some(logits) = &result.logits {
                    let mut best = 0;
                    for i in 1..logits.len() {
                        if logits[i] > logits[best] {
                            best = i;
                        }
                    }
                    token = Some(best);
                    if packet["logprobs"].as_bool().unwrap_or(false) {
                        let max = logits[best] as f64;
                        let denominator = logits
                            .iter()
                            .map(|&v| ((v as f64) - max).exp())
                            .sum::<f64>();
                        logprob = Some(-denominator.ln());
                    }
                    if packet["trace"].as_bool().unwrap_or(false) {
                        let root = trace_root
                            .as_ref()
                            .ok_or("Pro logits trace directory absent")?;
                        let file = root.join(format!("epoch-{epoch}-step-{id}-rank-{rank}.f32"));
                        if file.exists() {
                            return Err("Pro logits trace already exists".into());
                        }
                        let bytes = logits
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>();
                        std::fs::write(&file, &bytes)?;
                        trace = Some(
                            json!({"file":file,"bytes":bytes.len(),"sha256":pro_file_sha256(&file)?}),
                        );
                    }
                }
                emit(
                    &json!({"type":"step","rank":rank,"id":id,"epoch":epoch,"position":result.position,
                    "input_tokens":inputs[rank].len(),"owned_pairs":result.owned_pairs,"seconds":result.seconds,
                    "token":token,"logprob":logprob,"logits_trace":trace}),
                )?;
            }
            "start_b32_graph_epoch" | "start_b32_graph_mixed_epoch" | "start_b32_graph_live_epoch" => {
                if !enable_slots {
                    return Err("Pro resident FULL requires --enable-slot-steps".into());
                }
                slots.run_b32_epoch(&mut model, &packet, id, (rank, b32_padding), &mut lines)?;
            }
            "chain_prefill" => {
                if !enable_slots {
                    return Err("Pro slot protocol requires --enable-slot-steps".into());
                }
                let read_ahead = slot_protocol::chain_read_ahead().then_some(&mut *lines);
                ahead = slots.chain_prefill(&mut model, &packet, checked, id, rank, read_ahead)?;
            }
            op @ ("begin_slots"
            | "prime_b32_slot_graph"
            | "prepare_slots"
            | "prepare_rank_local_slots"
            | "launch_slots"
            | "launch_slots_b32_graph"
            | "commit_slots"
            | "discard_prepared_slots"
            | "match_prefix"
            | "look_up_prefixes"
            | "flush_prefix_cache"
            | "settle_prefix_backups"
            | "release_prefix_matches"
            | "retire_slots") => {
                if !enable_slots {
                    return Err("Pro slot protocol requires --enable-slot-steps".into());
                }
                slots.handle(&mut model, op, &packet, id, rank, max_context)?;
            }
            "quit" => {
                model.shutdown_megamoe()?;
                emit(&json!({"type":"quit","id":id,"rank":rank}))?;
                return Ok(());
            }
            _ => return Err("unknown Pro runtime operation".into()),
        }
    }
    if model.megamoe_mode().is_some() {
        return Err("Pro MegaMoE workers require an explicit collective quit".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The long assets' nonpaged C4 entry parses into the long nonpaged indexer's artifacts
    /// (the pinned gather kernel and its AOT shared extent); a long section without it still
    /// parses, with no nonpaged indexer.
    #[test]
    fn the_long_assets_carry_the_nonpaged_c4_indexer() {
        let text = include_str!("../../../../dsv4pro-serve/launch/long-assets.json").replace("{kernels}", "/kernels");
        let long: PackedLongArtifacts = serde_json::from_str(&text).unwrap();
        let nonpaged = long.c4_nonpaged.as_ref().expect("the long assets list the nonpaged C4 indexer");
        let artifacts = nonpaged.borrow().unwrap();
        assert_eq!(artifacts.gather_kernel, "_get_k_and_s_triton_kernel");
        assert!(artifacts.gather_shared_bytes <= 48 << 10);
        // The bridge of the 8192-row long prefill blocks beside the earlier one; the gather is unchanged.
        for (artifact, dir, name) in [(artifacts.bridge, "long/s3", "libnative-pro_c4_nonpaged_long.so"),
                                      (artifacts.gather, "long", "pro_c4_nonpaged_long_gather.cubin")] {
            assert_eq!(artifact.path, Path::new("/kernels/dsv4pro/packed-attention/run/packed-build").join(dir).join(name));
            assert_eq!(artifact.sha256.len(), 64);
        }
        let mut value: Value = serde_json::from_str(&text).unwrap();
        value.as_object_mut().unwrap().remove("c4_nonpaged");
        let without: PackedLongArtifacts = serde_json::from_value(value).unwrap();
        assert!(without.c4_nonpaged.is_none());
    }

    /// The long assets' C128 combine entry parses into the device combine's artifacts: the
    /// release's Triton launch library, SEARCH_STEPS 6 and one cubin per width 256..=8320; a long
    /// section without it still parses, with no device combine.
    #[test]
    fn the_long_assets_carry_the_c128_combine() {
        let text = include_str!("../../../../dsv4pro-serve/launch/long-assets.json").replace("{kernels}", "/kernels");
        let long: PackedLongArtifacts = serde_json::from_str(&text).unwrap();
        let artifacts = long.c128_combine.as_ref().expect("the long assets list the C128 combine").borrow().unwrap();
        assert_eq!(artifacts.search_steps, 6);
        assert_eq!(artifacts.launcher.path, Path::new("/kernels/dsv4pro/verify-graph/triton/libnative-pro-triton-launch.so"));
        let widths: Vec<usize> = artifacts.kernels.iter().map(|(width, _)| *width).collect();
        assert_eq!(widths, (2..=65).map(|step| step * 128).collect::<Vec<_>>());
        for (width, cubin) in &artifacts.kernels {
            assert_eq!(cubin.path, Path::new("/kernels/dsv4pro/packed-attention/run/packed-build/long/c128-combine")
                .join(format!("combine-c128-w{width}.cubin")));
        }
        let mut value: Value = serde_json::from_str(&text).unwrap();
        value.as_object_mut().unwrap().remove("c128_combine");
        let without: PackedLongArtifacts = serde_json::from_value(value).unwrap();
        assert!(without.c128_combine.is_none());
    }

    #[test]
    fn hbm_reserve_is_8_gib_with_a_long_region_and_16_without_unless_set() {
        let set = |value: &str| Some(value.to_string());
        // Without a long region: 16 GiB, the long setting has no effect, the R3 one does.
        assert_eq!(hbm_reserve_mib(None, None, false), Ok(16384));
        assert_eq!(hbm_reserve_mib(None, set("8192"), false), Ok(16384));
        assert_eq!(hbm_reserve_mib(set("12288"), None, false), Ok(12288));
        // With one: 8 GiB by default, the long setting next, the R3 one over both.
        assert_eq!(hbm_reserve_mib(None, None, true), Ok(8192));
        assert_eq!(hbm_reserve_mib(None, set("12288"), true), Ok(12288));
        assert_eq!(hbm_reserve_mib(set("16384"), set("12288"), true), Ok(16384));
        // Out of range or not a number: refused, never silently defaulted.
        assert!(hbm_reserve_mib(None, set("4096"), true).is_err());
        assert!(hbm_reserve_mib(set("20000"), None, false).is_err());
        assert!(hbm_reserve_mib(None, set("8 GiB"), true).is_err());
    }

    #[test]
    fn b32_attention_finish_requires_explicit_mode_and_capacity() {
        let args = ["--b32-attention-finish".to_string(), "verify".to_string()];
        assert_eq!(b32_attention_requested(&[], "--b32-attention-finish", true, 32).unwrap(), None);
        assert_eq!(b32_attention_requested(&args, "--b32-attention-finish", true, 32).unwrap(), Some(true));
        assert!(b32_attention_requested(&args, "--b32-attention-finish", true, 2).is_err());
        assert!(b32_attention_requested(&args, "--b32-attention-finish", false, 32).is_err());
        assert!(b32_attention_requested(&args[..1], "--b32-attention-finish", true, 32).is_err());
    }

    #[test]
    fn tp_bf16_head_is_explicit_and_requires_packed_megamoe() {
        let flag = "--tp-bf16-head".to_string();
        assert!(!tp_bf16_head_requested(&[], true).unwrap());
        assert!(tp_bf16_head_requested(std::slice::from_ref(&flag), true).unwrap());
        assert!(tp_bf16_head_requested(std::slice::from_ref(&flag), false).is_err());
        assert!(tp_bf16_head_requested(&[flag.clone(), flag], true).is_err());
    }

    #[test]
    fn bf16_prefill_requires_packed_megamoe_and_one_explicit_flag() {
        let flag = "--packed-bf16-prefill".to_owned();
        assert!(!packed_bf16_prefill_requested(&[], false).unwrap());
        assert!(!packed_bf16_prefill_requested(&[], true).unwrap());
        assert!(packed_bf16_prefill_requested(std::slice::from_ref(&flag), false).is_err());
        assert!(packed_bf16_prefill_requested(std::slice::from_ref(&flag), true).unwrap());
        assert!(packed_bf16_prefill_requested(&[flag.clone(), flag], true).is_err());
    }

    #[test]
    fn wide_bf16_prefill_requires_explicit_capacity_and_matching_megamoe_rows() {
        let rows = |value: &str| vec!["--packed-bf16-prefill-rows".into(), value.into()];
        assert_eq!(packed_bf16_prefill_rows(&[], true, 128).unwrap(), 32);
        assert_eq!(packed_bf16_prefill_rows(&rows("128"), true, 128).unwrap(), 128);
        assert_eq!(packed_bf16_prefill_rows(&rows("1024"), true, 1024).unwrap(), 1024);
        assert!(packed_bf16_prefill_rows(&rows("1024"), true, 1023).is_err());
        assert!(packed_bf16_prefill_rows(&rows("128"), false, 128).is_err());
        assert!(packed_bf16_prefill_rows(&rows("128"), true, 127).is_err());
        assert!(packed_bf16_prefill_rows(&rows("64"), true, 128).is_err());
        assert!(packed_bf16_prefill_rows(&rows("129"), true, 256).is_err());
        assert!(packed_bf16_prefill_rows(&rows("128")[..1], true, 128).is_err());
        let duplicate = [rows("128"), rows("128")].concat();
        assert!(packed_bf16_prefill_rows(&duplicate, true, 128).is_err());
    }

    #[test]
    fn masked_slot_limit_is_explicit_and_bound_to_packed_artifacts() {
        let args = |values: &[&str]| values.iter().map(|value| (*value).to_owned()).collect::<Vec<_>>();
        assert_eq!(packed_slot_limit(&[], false, 0).unwrap(), 2);
        assert_eq!(packed_slot_limit(&[], true, 0).unwrap(), 2);
        assert_eq!(packed_slot_limit(&args(&["--packed-slot-limit", "2"]), true, 0).unwrap(), 2);
        assert_eq!(packed_slot_limit(&args(&["--packed-slot-limit", "8"]), true, 0).unwrap(), 8);
        assert!(packed_slot_limit(&args(&["--packed-slot-limit", "8"]), false, 0).is_err());
        assert_eq!(packed_slot_limit(&args(&["--packed-slot-limit", "32"]), true, 32).unwrap(), 32);
        assert!(packed_slot_limit(&args(&["--packed-slot-limit", "32"]), true, 31).is_err());
        for limit in ["0", "3", "9", "32", "eight"] {
            assert!(packed_slot_limit(&args(&["--packed-slot-limit", limit]), true, 0).is_err());
        }
        assert!(packed_slot_limit(&args(&["--packed-slot-limit"]), true, 0).is_err());
        assert!(packed_slot_limit(
            &args(&["--packed-slot-limit", "8", "--packed-slot-limit", "8"]), true, 0,
        ).is_err());
    }

    #[test]
    fn worker_needs_eight_distinct_visible_devices() {
        assert!(eight_visible_devices("0,1,2,3,4,5,6,7"));
        assert!(eight_visible_devices("7,6,5,4,3,2,1,0"));
        assert!(!eight_visible_devices("0,1,2,3,4,5,6"));
        assert!(!eight_visible_devices("0,1,2,3,4,5,6,7,8"));
        assert!(!eight_visible_devices("0,1,2,3,4,5,6,6"));
        assert!(!eight_visible_devices("0,1,2,3,4,5,6,"));
        assert!(!eight_visible_devices(""));
    }
}
