//! The serving worker of one rank: the S5 rank (weights, per-layer KV pools, batched prefill, the decode
//! graphs, the batch sampler) driven by requests the front end sends, in lockstep with the other ranks.
//!
//! `ig-mimo26f-serve worker --config C --out O`: C is the rank's JSON configuration (below); O is where the
//! report goes when the worker stops, before it releases its memory. The worker reads front-end lines on stdin
//! and writes events on stdout: first `{"event":"ready","rank","reservation_extra":0,"memory":{..},"graphs":{..}}` once every rank has
//! loaded, joined the collectives and captured every decode graph up to `max_running` rows (the memory
//! figures include the graphs and their capture arena; `graphs` gives each key's capture), then `step`,
//! `retired` and finally `stopped` (see [`crate::mimo::device::serve`]).
//! Everything else goes to stderr: before anything is loaded the worker keeps a duplicate of stdout for its
//! events and points file descriptor 1 at stderr, so what a loaded library prints on stdout (the fused MoE's
//! one-line launch note on its first cooperative launch, for one) cannot break the line protocol.
//!
//! Configuration (`kind` `MIMO26F_SERVE_RANK`): `rank`, `backend` (`device` or `fake-device`), `kit` (an S5
//! kit; device only), `weights`, `rdv` (the rendezvous directory every rank shares), `last_layer`, `pool_pages`,
//! `swa_pool_pages`, `workspace_bytes`, `load_threads`, `rdv_deadline_s`, `load_deadline_s`, `max_running`
//! (requests per rank at once, at most 32), `max_positions` (the longest prompt plus output served: the rows of
//! the RoPE tables, computed at the start), `idle_sleep_us`, `hold` (optional, default false: the front end holds
//! submissions in waves; a submission waits until its wave's `release` has reached every rank, so every rank
//! queues a wave at the same step), `grammar_wait_us` (optional, default 20000: how long a rank waits for
//! the next masks of its constrained requests before it plans without them), `prefix_cache` (optional,
//! default false: requests reuse the KV pages of cached prefixes), `test_hooks` (optional, default
//! false: cache salts name the prefix cache's test hooks, and every sampled logits row is copied to the host
//! and checked for non-finite values; without it they are counted from the sampler's logprobs), `swa_keys`
//! (optional, default 129: the keys a sliding-window query reads, itself included; 128 is the checkpoint's own
//! reading, see [`crate::mimo::layer0::check_swa_keys`]), `prefill_decode_interval` (optional, default 0:
//! SGLang's `--prefill-decode-interval`, the plans after a step in which any rank extended that take no prompt
//! piece, see [`crate::mimo::device::serve::ServeSched::with_prefill_interval`]),
//! `schedule_policy` (optional, default `fcfs`, or `shortest-prefill-first`: SGLang's `--schedule-policy`, see
//! [`crate::mimo::device::serve::ServeSched::with_queue_policy`]),
//! `prefill_delayer_max_delay_passes` (optional, default 0: SGLang's prefill delayer with that many passes, see
//! [`crate::mimo::device::delayer`]) with `prefill_delayer_low_watermark` (optional: its low watermark, 0 to 1), `mtp`
//! (optional, default false: MTP decoding with the checkpoint's three draft heads, see
//! [`crate::mimo::device::serve`]; the kit must hold the verify and accept kernels) and `host_ga_pages` with
//! `host_swa_units` (optional, default 0, both set or neither, and only with `prefix_cache`: the prefix cache's
//! host tier, that many full-attention host pages and sliding-window host units, see
//! [`crate::mimo::device::host_tier`]; when the rank cannot pin them, at half or a quarter either, or its device
//! has no host-tier copies, it logs why and runs the device tier alone; with the tier the rank sends `tiers`
//! events). With `mtp` the ready event
//! has `reservation_extra` 3 (the positions past prompt plus output cap a request's pages cover), `mtp` true and
//! the verify graphs' captures in `verify_graphs` (`graphs` is empty: every decode step is a verify).

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use inferground_cache::host_size::{host_tier_log_line, HostTierPlan};
use serde_json::{json, Value};

use super::checkpoint::Checkpoint;
use super::device::backend::{DeviceLayer0, Layer0Config};
use super::device::delayer::MAX_DELAY_PASSES;
use super::device::cuda::{guard_counts, refuse_compilers, CudaDevice};
use super::device::{cubin_dir, cubins_served};
use super::device::fake::FakeDevice;
use super::device::host_tier::{self, HostTier};
use super::device::kit::Kit;
use super::device::rdv::Rendezvous;
use super::device::s2::{load_moe_layer, Arms, Combine, S2Config, S2Rank, LAYERS, WORLD};
use super::device::mtp::{HostMtpHead, MtpHeads, MTP_HEADS};
use super::device::s5::{Exchange, S5Config, S5Rank, MAX_ROWS};
use super::device::serve::{serve_loop, LoopConfig, QueuePolicy, ServeSched, MTP_EXTRA_POSITIONS};
use super::device::{BlasPath, Comm, Device, Entry, Stage};
use super::layer0::{AttnShape, Layer0Weights};
use super::num::Sha256;

const KIND: &str = "MIMO26F_SERVE_RANK";
const ROPE_DIM: usize = 64;

/// One rank's configuration.
#[derive(Clone, Debug)]
pub struct RankConfig {
    pub rank: usize,
    pub device: bool,
    pub kit: Option<PathBuf>,
    pub weights: PathBuf,
    pub rdv: PathBuf,
    pub last_layer: usize,
    pub pool_pages: usize,
    pub swa_pool_pages: usize,
    pub workspace_bytes: usize,
    pub load_threads: usize,
    pub rdv_deadline: Duration,
    pub load_deadline: Duration,
    pub max_running: usize,
    pub max_positions: usize,
    pub idle_sleep: Duration,
    pub hold: bool,
    pub grammar_wait: Duration,
    pub prefix_cache: bool,
    pub test_hooks: bool,
    pub mtp: bool,
    /// Keys a sliding-window query reads, itself included.
    pub swa_keys: usize,
    /// SGLang's `--prefill-decode-interval`; 0 never defers a prefill.
    pub prefill_interval: usize,
    /// SGLang's `--schedule-policy`.
    pub policy: QueuePolicy,
    /// SGLang's `--prefill-delayer-max-delay-passes`; 0 leaves the prefill delayer out.
    pub delay_passes: usize,
    /// SGLang's `--prefill-delayer-token-usage-low-watermark`; `None`: no watermark.
    pub delay_watermark: Option<f64>,
    /// The prefix cache's host tier: full-attention host pages and sliding-window host units (both 0: none).
    pub host_ga_pages: u32,
    pub host_swa_units: u32,
}

/// The largest `prefill_decode_interval`.
pub const MAX_PREFILL_INTERVAL: usize = 1000;

/// The default of `grammar_wait_us`.
pub const GRAMMAR_WAIT_US: u64 = 20_000;

impl RankConfig {
    pub fn parse(v: &Value) -> Result<RankConfig, String> {
        if v["kind"] != KIND {
            return Err(format!("a rank configuration has kind {KIND}"));
        }
        let num = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| format!("config: {k} must be an unsigned integer"));
        let path = |k: &str| -> Result<Option<PathBuf>, String> {
            match &v[k] {
                Value::Null => Ok(None),
                Value::String(s) if Path::new(s).is_absolute() => Ok(Some(PathBuf::from(s))),
                _ => Err(format!("config: {k} must be an absolute path")),
            }
        };
        let flag = |k: &str| match &v[k] {
            Value::Null => Ok(false),
            Value::Bool(b) => Ok(*b),
            _ => Err(format!("config: {k} must be true or false")),
        };
        let host_count = |k: &str| -> Result<u32, String> {
            match &v[k] {
                Value::Null => Ok(0),
                x => x.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| format!("config: {k} must be an unsigned 32-bit integer")),
            }
        };
        let device = match v["backend"].as_str() {
            Some("device") => true,
            Some("fake-device") => false,
            other => return Err(format!("config: backend {other:?}: device or fake-device")),
        };
        let c = RankConfig {
            rank: num("rank")?,
            device,
            kit: path("kit")?,
            weights: path("weights")?.ok_or("config: weights is required")?,
            rdv: path("rdv")?.ok_or("config: rdv is required")?,
            last_layer: num("last_layer")?,
            pool_pages: num("pool_pages")?,
            swa_pool_pages: num("swa_pool_pages")?,
            workspace_bytes: num("workspace_bytes")?,
            load_threads: num("load_threads")?,
            rdv_deadline: Duration::from_secs(num("rdv_deadline_s")? as u64),
            load_deadline: Duration::from_secs(num("load_deadline_s")? as u64),
            max_running: num("max_running")?,
            max_positions: num("max_positions")?,
            idle_sleep: Duration::from_micros(num("idle_sleep_us")? as u64),
            hold: flag("hold")?,
            grammar_wait: match &v["grammar_wait_us"] {
                Value::Null => Duration::from_micros(GRAMMAR_WAIT_US),
                x => Duration::from_micros(x.as_u64().filter(|&us| us <= 1_000_000).ok_or("config: grammar_wait_us must be at most 1000000")?),
            },
            prefix_cache: flag("prefix_cache")?,
            test_hooks: flag("test_hooks")?,
            mtp: flag("mtp")?,
            swa_keys: match &v["swa_keys"] {
                Value::Null => super::layer0::SWA_KEYS,
                x => x.as_u64().ok_or_else(|| "config: swa_keys must be an unsigned integer".to_string()).and_then(|k| {
                    super::layer0::check_swa_keys(k as usize).map_err(|m| format!("config: {m}"))
                })?,
            },
            prefill_interval: match &v["prefill_decode_interval"] {
                Value::Null => 0,
                x => x
                    .as_u64()
                    .map(|k| k as usize)
                    .filter(|&k| k <= MAX_PREFILL_INTERVAL)
                    .ok_or_else(|| format!("config: prefill_decode_interval must be an integer in 0..={MAX_PREFILL_INTERVAL}"))?,
            },
            policy: match &v["schedule_policy"] {
                Value::Null => QueuePolicy::Fcfs,
                x => x
                    .as_str()
                    .and_then(QueuePolicy::of)
                    .ok_or_else(|| format!("config: schedule_policy {x}: one of {}", QueuePolicy::NAMES.join(", ")))?,
            },
            delay_passes: match &v["prefill_delayer_max_delay_passes"] {
                Value::Null => 0,
                x => x
                    .as_u64()
                    .map(|k| k as usize)
                    .filter(|&k| k <= MAX_DELAY_PASSES)
                    .ok_or_else(|| format!("config: prefill_delayer_max_delay_passes must be an integer in 0..={MAX_DELAY_PASSES}"))?,
            },
            delay_watermark: match &v["prefill_delayer_low_watermark"] {
                Value::Null => None,
                x => Some(x.as_f64().filter(|w| (0.0..=1.0).contains(w)).ok_or("config: prefill_delayer_low_watermark must be in 0..=1")?),
            },
            host_ga_pages: host_count("host_ga_pages")?,
            host_swa_units: host_count("host_swa_units")?,
        };
        if c.rank >= WORLD {
            return Err(format!("config: rank {} outside 0..{WORLD}", c.rank));
        }
        if c.last_layer == 0 || c.last_layer >= LAYERS {
            return Err(format!("config: last_layer {}: 1..{}", c.last_layer, LAYERS - 1));
        }
        if !(1..=MAX_ROWS).contains(&c.max_running) {
            return Err(format!("config: max_running {}: 1..{MAX_ROWS}", c.max_running));
        }
        if c.device && c.kit.is_none() {
            return Err("config: the device backend needs kit".into());
        }
        if c.max_positions == 0 || c.pool_pages < 2 || c.swa_pool_pages < 2 {
            return Err("config: max_positions, pool_pages and swa_pool_pages must be set".into());
        }
        if (c.host_ga_pages == 0) != (c.host_swa_units == 0) {
            return Err("config: host_ga_pages and host_swa_units are both set or neither".into());
        }
        if c.host_ga_pages > 0 && !c.prefix_cache {
            return Err("config: the host tier (host_ga_pages) needs prefix_cache".into());
        }
        Ok(c)
    }
}

/// The worker's debug switches, from its environment (the front end passes `IG_MIMO26F_DEBUG_*` on).
#[derive(Clone, Debug, PartialEq)]
struct Switches {
    /// `IG_MIMO26F_DEBUG_STEP_POOL`: whether a step's memory comes from a pool ([`Device::use_step_pool`]): `on`
    /// (the default), `fill` (on, every block overwritten with 0xff bytes when handed out), or `off`, an
    /// allocation and a free per buffer.
    step_pool: Option<bool>,
    /// `IG_MIMO26F_DEBUG_EMBEDDING`: `map` (the default) maps the table once, `file` reads each embedding row
    /// from the weight file.
    map_embedding: bool,
    /// `IG_MIMO26F_DEBUG_GRAPH_DUMP`: `on` captures the decode graphs with their dump copies, as the harness
    /// does ([`S5Config::graph_dump`]); `off` (the default) without.
    graph_dump: bool,
    /// `IG_MIMO26F_DEBUG_STEP_LOG`: how many steps the report times part by part (default 0).
    step_log: usize,
    /// `IG_MIMO26F_DEBUG_DRAFT_GRAPH`: with MTP, `on` (the default) runs the draft extend after a graph verify in
    /// its own graph, chained to the verify and the accept step; `off` runs it eagerly, head by head; `check` as
    /// `on`, then the eager draft extend again over the same rows, the drafts that differ counted in the report.
    /// None: off; Some(check).
    draft_graph: Option<bool>,
    /// `IG_MIMO26F_DEBUG_VERIFY_EDITS`: with MTP, `off` (the default) or `check`: every accept step compares its
    /// logit edits and logprobs with the host reference, counted in the report ([`EditCheck`]).
    verify_edits: bool,
    /// `IG_MIMO26F_DEBUG_COMBINE`: how the EP combine sums the ranks' partial MoE outputs, `reduce_scatter` (the
    /// default) or `all_reduce`, whose sums do not depend on the rank that serves a request ([`Combine`]).
    combine: Combine,
}

impl Default for Switches {
    fn default() -> Switches {
        Switches {
            step_pool: Some(false),
            map_embedding: true,
            graph_dump: false,
            step_log: 0,
            draft_graph: Some(false),
            verify_edits: false,
            combine: Combine::ReduceScatter,
        }
    }
}

impl Switches {
    fn from_env() -> Result<Switches, String> {
        Switches::parse(|k| std::env::var(k).ok())
    }

    fn parse(var: impl Fn(&str) -> Option<String>) -> Result<Switches, String> {
        let of = |k: &str| var(&format!("IG_MIMO26F_DEBUG_{k}"));
        let no = |k: &str, v: &str, want: &str| Err(format!("IG_MIMO26F_DEBUG_{k}={v}: {want}"));
        Ok(Switches {
            step_pool: match of("STEP_POOL").as_deref() {
                None | Some("on") => Some(false),
                Some("off") => None,
                Some("fill") => Some(true),
                Some(v) => return no("STEP_POOL", v, "off, on or fill"),
            },
            map_embedding: match of("EMBEDDING").as_deref() {
                None | Some("map") => true,
                Some("file") => false,
                Some(v) => return no("EMBEDDING", v, "file or map"),
            },
            graph_dump: match of("GRAPH_DUMP").as_deref() {
                None | Some("off") => false,
                Some("on") => true,
                Some(v) => return no("GRAPH_DUMP", v, "off or on"),
            },
            step_log: match of("STEP_LOG") {
                None => 0,
                Some(v) => match v.parse() {
                    Ok(n) => n,
                    Err(_) => return no("STEP_LOG", &v, "a number of steps"),
                },
            },
            draft_graph: match of("DRAFT_GRAPH").as_deref() {
                None | Some("on") => Some(false),
                Some("off") => None,
                Some("check") => Some(true),
                Some(v) => return no("DRAFT_GRAPH", v, "off, on or check"),
            },
            verify_edits: match of("VERIFY_EDITS").as_deref() {
                None | Some("off") => false,
                Some("check") => true,
                Some(v) => return no("VERIFY_EDITS", v, "off or check"),
            },
            combine: match of("COMBINE").as_deref() {
                None | Some("reduce_scatter") => Combine::ReduceScatter,
                Some("all_reduce") => Combine::AllReduce,
                Some(v) => return no("COMBINE", v, "reduce_scatter or all_reduce"),
            },
        })
    }

    fn json(&self) -> Value {
        json!({"step_pool": match self.step_pool { None => "off", Some(false) => "on", Some(true) => "fill" },
               "embedding": if self.map_embedding { "map" } else { "file" },
               "graph_dump": if self.graph_dump { "on" } else { "off" }, "step_log": self.step_log,
               "draft_graph": match self.draft_graph { None => "off", Some(false) => "on", Some(true) => "check" },
               "verify_edits": if self.verify_edits { "check" } else { "off" }, "combine": self.combine.name()})
    }
}

/// The recorded RoPE tables, as the competitor's `RotaryEmbedding` computes them on the card: a number of rows and
/// the sha256 of that many first rows (bf16, little-endian), of the full-attention layers' table and of the
/// sliding-window layers'. The last are the whole tables, a row for each of the model's positions.
const ROPE_PINS: [(usize, [&str; 2]); 2] = [
    (
        32_933,
        [
            "83f9a5f8c2ed2678726b4112c03294779f44b61d5586b4bcba97e487e7924040",
            "3ae1d4651a9bddb6810c5eafbe14010bf29d13f45563003e6a363c435477ff38",
        ],
    ),
    (
        1 << 20,
        [
            "a6406db619cb6999115f27101f7d94cfd96f1e5969045266471a024a05ea8a08",
            "53429ab96a66c08b54de695c32d7d813ace75d403844e37145563b1b8f8f2a34",
        ],
    ),
];
/// The rows every device table is checked over, whatever it serves.
const ROPE_PINNED_ROWS: usize = ROPE_PINS[0].0;

fn rope_sha(rows: &[u16]) -> String {
    let mut h = Sha256::new();
    h.update(&rows.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    h.finish_hex()
}

/// Whether the table starts with the recorded rows: those of every entry of `pins` (rows, sha256) it is long
/// enough for, the first entry's always.
fn check_rope(table: &[u16], what: &str, pins: &[(usize, &str)]) -> Result<(), String> {
    for (i, &(rows, pin)) in pins.iter().enumerate() {
        let Some(head) = table.get(..rows * ROPE_DIM) else {
            if i == 0 {
                return Err(format!("{what} has {} rows, not {rows} or more", table.len() / ROPE_DIM));
            }
            continue;
        };
        let got = rope_sha(head);
        if got != pin {
            return Err(format!("{what} is not the recorded one: its first {rows} rows have sha256 {got}, not {pin}"));
        }
    }
    Ok(())
}

/// The RoPE tables of `max_positions` rows, the full-attention layers' and the sliding-window layers', computed on
/// the device. A card whose tables are not the recorded ones does not serve.
fn rope_tables<D: Device>(c: &RankConfig, dev: &mut D) -> Result<[Vec<u16>; 2], String> {
    let mut table = |i: usize| -> Result<Vec<u16>, String> {
        let theta = AttnShape::of_layer(i).rope_theta as f64;
        let rows = if c.device { c.max_positions.max(ROPE_PINNED_ROWS) } else { c.max_positions };
        let mut t = dev.rope_table(rows, ROPE_DIM, theta).map_err(|e| e.to_string())?;
        if c.device {
            check_rope(&t, &format!("the RoPE table at base {theta}"), &ROPE_PINS.map(|(rows, pins)| (rows, pins[i])))?;
        }
        t.truncate(c.max_positions * ROPE_DIM);
        t.shrink_to_fit();
        Ok(t)
    };
    Ok([table(0)?, table(1)?])
}

/// The libraries MTP needs of a device kit (`dir`): the verify's fused RoPE / value scale / KV store and the greedy
/// and sampled verify, the installed build's kernel group mtp. The error names the first one missing.
pub fn mtp_libraries(kit: &Kit, dir: &Path) -> Result<(), String> {
    for entry in [Entry::RopeScaleStore, Entry::VerifyTreeGreedy, Entry::TreeSampling] {
        kit.library(&entry.role()).map_err(|x| format!("{}: MTP needs {}: {x}", dir.display(), entry.role()))?;
    }
    Ok(())
}

/// Runs one rank until the front end stops it; the report is written to `out`.
pub fn run(config: &Path, out: &Path) -> Result<(), String> {
    let text = std::fs::read_to_string(config).map_err(|e| format!("read {}: {e}", config.display()))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", config.display()))?;
    let c = RankConfig::parse(&v)?;
    let mut events = std::io::LineWriter::new(event_channel()?);
    println!("mimo26f-worker: rank {}: stdout goes to stderr; events have their own channel", c.rank);
    let rdv = Rendezvous::new(&c.rdv, c.rank, WORLD, c.rdv_deadline).map_err(|e| e.to_string())?;
    let result = (|| -> Result<(), String> {
        let t = Instant::now();
        if c.device {
            let dir = c.kit.as_ref().expect("checked");
            let kit = Kit::open(dir).map_err(|e| e.to_string())?;
            if kit.stage != Stage::S5 {
                return Err(format!("{}: a {} kit, not an s5 kit", dir.display(), kit.stage.name()));
            }
            if c.mtp {
                mtp_libraries(&kit, dir)?;
            }
            let dev = CudaDevice::open(&kit, c.rank as i32).map_err(|e| e.to_string())?;
            if refuse_compilers().map_err(|e| e.to_string())? {
                println!("mimo26f-worker: rank {}: no program can be started from here on", c.rank);
            }
            rdv.barrier("opened").map_err(|e| e.to_string())?;
            serve(&c, dev, &rdv, t, &mut events, out)
        } else {
            rdv.barrier("opened").map_err(|e| e.to_string())?;
            let mut dev = FakeDevice::with_virtual_weights();
            dev.symmetric = true;
            serve(&c, dev, &rdv, t, &mut events, out)
        }
    })();
    match result {
        Ok(()) => Ok(()),
        Err(e) => {
            rdv.abort(&e);
            let _ = std::fs::write(out, format!("{}\n", json!({"verdict": "FAILED", "rank": c.rank, "error": e})));
            Err(e)
        }
    }
}

/// The events' channel: a duplicate of the process's stdout. File descriptor 1 is then pointed at stderr, so
/// anything else written to stdout (by this process or a library it loads) lands in stderr.
fn event_channel() -> Result<std::fs::File, String> {
    use std::os::fd::FromRawFd;
    extern "C" {
        fn dup(fd: i32) -> i32;
        fn dup2(old: i32, new: i32) -> i32;
    }
    let _ = std::io::stdout().flush();
    let fd = unsafe { dup(1) };
    if fd < 0 {
        return Err(format!("duplicate stdout: {}", std::io::Error::last_os_error()));
    }
    if unsafe { dup2(2, 1) } < 0 {
        return Err(format!("point stdout at stderr: {}", std::io::Error::last_os_error()));
    }
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

fn secs(t: Instant) -> f64 {
    (t.elapsed().as_secs_f64() * 1000.0).round() / 1000.0
}

fn serve<D: Device + Comm>(
    c: &RankConfig,
    mut dev: D,
    rdv: &Rendezvous,
    t_open: Instant,
    events: &mut dyn Write,
    out: &Path,
) -> Result<(), String> {
    let e = |x: crate::Error| x.to_string();
    let switches = Switches::from_env()?;
    if switches.verify_edits && !c.mtp {
        return Err("IG_MIMO26F_DEBUG_VERIFY_EDITS=check needs MTP".to_string());
    }
    let [rope_ga, rope_swa] = rope_tables(c, &mut dev)?;
    let rope_sha = json!({"rows": c.max_positions, "ga": rope_sha(&rope_ga), "swa": rope_sha(&rope_swa)});
    let arms = Arms::any(BlasPath::GemmEx);
    let open_s = secs(t_open);
    let t_load = Instant::now();
    let ck = Checkpoint::open(&c.weights).map_err(e)?;
    let w0 = Layer0Weights::load(&ck).map_err(e)?;
    let cfg0 = Layer0Config {
        pool_pages: c.pool_pages,
        swa_keys: c.swa_keys,
        oproj: BlasPath::GemmEx,
        workspace_bytes: c.workspace_bytes,
        device_id: c.rank as i32,
        rope_table: rope_ga,
    };
    let l0 = DeviceLayer0::new(dev, &ck, &w0, cfg0).map_err(e)?;
    drop(w0);
    let cfg = S2Config { rank: c.rank, last_layer: c.last_layer, swa_pool_pages: c.swa_pool_pages, swa_rope_table: rope_swa, arms: arms.clone() };
    let s2 = S2Rank::new(l0, cfg).map_err(e)?;
    let s5cfg = S5Config { arms_eager: arms.clone(), arms_graph: arms, check_logits: c.test_hooks, swa_apart: true, graph_controls: false, graph_dump: switches.graph_dump, max_rows: c.max_running };
    let mut s5 = S5Rank::new(s2, s5cfg).map_err(e)?;
    s5.s2.l0.sites_off = true;
    // Before any graph is captured: the captured layers keep the combine they were captured with.
    s5.s2.combine = switches.combine;
    for layer in 1..=c.last_layer {
        if t_load.elapsed() > c.load_deadline {
            return Err(format!("LOAD_DEADLINE: the weight load passed {:?} at layer {layer}", c.load_deadline));
        }
        let h = load_moe_layer(&ck, layer, c.rank, c.load_threads).map_err(e)?;
        s5.s2.upload_layer(&h).map_err(e)?;
        if layer % 8 == 0 {
            eprintln!("mimo26f-worker: rank {} layer {layer} loaded ({:.0} s)", c.rank, t_load.elapsed().as_secs_f64());
        }
    }
    s5.s2.upload_head(&ck).map_err(e)?;
    if c.mtp {
        // The draft heads' pools have the sliding-window pool's pages (its page numbers index them).
        let mut heads = MtpHeads::new(c.swa_pool_pages).map_err(e)?;
        for k in 0..MTP_HEADS {
            let h = HostMtpHead::load(&ck, k).map_err(e)?;
            heads.upload(&mut s5.s2.l0.dev, &h).map_err(e)?;
        }
        s5.mtp_setup(heads, Arms::any(BlasPath::GemmEx), c.max_running).map_err(e)?;
        if let Some(check) = switches.draft_graph {
            s5.draft_graph_setup(check).map_err(e)?;
        }
        if switches.verify_edits {
            s5.verify_edit_check_setup().map_err(e)?;
        }
    }
    s5.s2.l0.dev.sync().map_err(e)?;
    // The prefix cache's host tier, pinned before the ranks meet: a rank that cannot pin it, or whose device has
    // no host-tier copies, logs why and serves with the device tier alone.
    let tier = (c.host_ga_pages > 0).then(|| {
        let t_pin = Instant::now();
        let pinned = s5.host_regions().map_err(e).and_then(|regions| {
            host_tier::pin_host_tier(c.host_ga_pages, c.host_swa_units, c.mtp, |ga, swa| s5.s2.l0.dev.host_copier(&regions, ga, swa, c.mtp))
        });
        let asked = u64::from(c.host_ga_pages) * host_tier::ga_page_bytes() + u64::from(c.host_swa_units) * host_tier::swa_unit_bytes(c.mtp);
        let plan = HostTierPlan { total: asked * WORLD as u64, per_rank: asked, available: 0, off_reason: pinned.as_ref().err().cloned() };
        let bytes = pinned.as_ref().map_or(0, HostTier::pinned_bytes);
        eprintln!("{}", host_tier_log_line(c.rank as u32, &plan, "user", None, bytes, t_pin.elapsed().as_millis() as u64));
        pinned.ok()
    });
    let load_s = secs(t_load);
    rdv.barrier("loaded").map_err(e)?;
    s5.s2.l0.dev.comm_init(rdv).map_err(e)?;
    // The row sampler's buffers (sampled requests, greedy requests with logit edits) count in the ready memory;
    // with MTP its penalty slots include a scratch slot per verifying request.
    let sampler_rows = ServeSched::penalty_slots(c.max_running);
    let sampler_slots = ServeSched::sampler_slots(c.max_running, c.mtp) as u32;
    let row_sampler_bytes = s5.s2.l0.dev.bind_row_sampler(sampler_rows, sampler_slots).map_err(e)?;
    if switches.map_embedding {
        s5.s2.l0.map_embedding().map_err(e)?;
    }
    let step_pool_bytes = match switches.step_pool {
        Some(fill) => s5.s2.l0.dev.use_step_pool(fill).map_err(e)?,
        None => 0,
    };
    // Every decode graph up to max_running is captured now, on every rank in the same order, so the
    // service never captures while serving and the ready memory includes the graphs and their arena.
    let t_capture = Instant::now();
    let (graphs, verify_graphs, draft_graphs) = if c.mtp {
        let verify = s5.capture_verify_keys(c.max_running).map_err(e)?;
        let draft = if s5.draft_graph_on() { s5.capture_draft_keys(c.max_running).map_err(e)? } else { Value::Null };
        (json!({}), verify, draft)
    } else {
        (s5.capture_keys().map_err(e)?, Value::Null, Value::Null)
    };
    let capture_s = secs(t_capture);
    let mut ex = Exchange::open(rdv, c.rdv_deadline).map_err(e)?;
    let arena = s5.s2.l0.dev.graph_report()["capture_arena_peak_bytes"].clone();
    let memory = if c.device {
        match mimo26f_kernels::host::device_memory_info() {
            Ok((free, total)) => json!({"free_bytes": free, "total_bytes": total, "kv_pool_bytes": s5.kv_bytes, "capture_arena_peak_bytes": arena,
                                        "row_sampler_bytes": row_sampler_bytes, "step_pool_bytes": step_pool_bytes}),
            Err(x) => json!({"error": x.to_string(), "kv_pool_bytes": s5.kv_bytes, "capture_arena_peak_bytes": arena,
                             "row_sampler_bytes": row_sampler_bytes, "step_pool_bytes": step_pool_bytes}),
        }
    } else {
        json!({"kv_pool_bytes": s5.kv_bytes, "capture_arena_peak_bytes": arena, "row_sampler_bytes": row_sampler_bytes, "step_pool_bytes": step_pool_bytes})
    };
    let mut ready = json!({"event": "ready", "rank": c.rank, "reservation_extra": 0, "memory": memory,
                           "max_positions": c.max_positions, "max_running": c.max_running, "graphs": graphs,
                           "phases": {"open_s": open_s, "load_s": load_s, "capture_s": capture_s}});
    if c.mtp {
        ready["reservation_extra"] = json!(MTP_EXTRA_POSITIONS);
        ready["mtp"] = json!(true);
        ready["verify_graphs"] = verify_graphs;
        ready["draft_graphs"] = draft_graphs;
    }
    writeln!(events, "{ready}").and_then(|_| events.flush()).map_err(|x| format!("write the ready event: {x}"))?;

    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::Builder::new()
        .name("mimo26f-worker-in".into())
        .spawn(move || {
            for line in std::io::stdin().lock().lines() {
                match line {
                    Ok(l) if l.trim().is_empty() => {}
                    Ok(l) => {
                        if tx.send(l).is_err() {
                            return;
                        }
                    }
                    Err(_) => return,
                }
            }
        })
        .map_err(|x| format!("start the input thread: {x}"))?;
    let mut sched = ServeSched::new(c.pool_pages, c.swa_pool_pages, c.max_running)
        .with_max_positions(c.max_positions)
        .with_prefill_interval(c.prefill_interval)
        .with_queue_policy(c.policy)
        .with_prefill_delayer(c.delay_passes, c.delay_watermark)
        .with_swa_keys(c.swa_keys)
        .map_err(e)?;
    if c.mtp {
        sched = sched.with_mtp().map_err(e)?;
    }
    if c.prefix_cache {
        sched = sched.with_prefix_cache().map_err(e)?;
    }
    if let Some(tier) = tier.flatten() {
        sched = sched.with_host_tier(tier).map_err(e)?;
    }
    if c.test_hooks {
        eprintln!("mimo26f-worker: rank {}: cache salts name test hooks", c.rank);
        sched = sched.with_test_hooks();
    }
    let t_serve = Instant::now();
    let loop_config = LoopConfig { idle_sleep: c.idle_sleep, grammar_wait: c.grammar_wait, hold: c.hold, step_log: switches.step_log, tiers: sched.has_host_tier() };
    let rep = serve_loop(&mut s5, &mut ex, &mut sched, &rx, events, &loop_config).map_err(e)?;
    let step_ms: serde_json::Map<String, Value> = rep.step_ms.iter().map(|(k, t)| (k.clone(), t.json())).collect();
    let mut v = json!({"verdict": "SERVED", "rank": c.rank, "rounds": rep.rounds, "steps": rep.steps, "served": rep.served,
              "refused": rep.refused, "nonfinite_logits": rep.nonfinite, "serve_s": secs(t_serve), "load_s": load_s,
              "graphs": s5.graphs_report(), "counts": s5.counts, "blas_used": s5.blas_used_json(), "rope_sha256": rope_sha,
              "max_gathered_rows": s5.max_gathered, "kv_pool_bytes": s5.kv_bytes,
              "step_block": {"rounds": ex.rounds(), "longest_wait_ms": ex.longest_wait.as_millis() as u64},
              "step_ms": step_ms,
              "slow_steps": rep.slow_steps.iter().map(|(t, k, ms)| json!([t, k, ms])).collect::<Vec<_>>(),
              "row_sampler": {"rows": rep.rows_sampled, "failures": rep.row_failures},
              "grammar": {"waits": rep.grammar_waits, "wait_ms": rep.grammar_wait_ms.round(), "late": rep.grammar_late,
                          "masks_dropped": rep.masks_dropped},
              "prefix_cache": sched.cache_json(), "pages": sched.pages_json(),
              "switches": switches.json(), "step_pool": s5.s2.l0.dev.step_pool_report(), "step_log": rep.step_log,
              "streams": s5.s2.l0.dev.streams_report(), "graph": s5.s2.l0.dev.graph_report(),
              "first_run": first_run_json()});
    if c.test_hooks {
        v["outputs"] = sched.outputs_json();
    }
    if c.mtp {
        v["mtp"] = json!({"scheduler": sched.mtp_stats.json(), "rank": s5.mtp_json(), "verify_graphs": s5.graphs_report_verify()});
    }
    if c.prefill_interval > 0 {
        v["prefill_decode_interval"] = json!({"interval": c.prefill_interval, "deferred": sched.defer_stats.json()});
    }
    if c.policy != QueuePolicy::Fcfs {
        v["schedule_policy"] = json!({"policy": c.policy.name(), "order": sched.order_stats.json()});
    }
    if let Some(d) = sched.delay_stats() {
        v["prefill_delayer"] = json!({"max_delay_passes": c.delay_passes, "low_watermark": c.delay_watermark, "passes": d.json()});
    }
    if c.host_ga_pages > 0 {
        // The tier's pools and counts are in `prefix_cache.host` when it is on.
        v["host_tier"] = json!({"asked": [c.host_ga_pages, c.host_swa_units], "on": sched.has_host_tier()});
    }
    // Written while the rank still holds its pools: releasing a large host tier takes tens of seconds, and the
    // front end kills a worker that is not gone when its shutdown wait ends.
    std::fs::write(out, format!("{v}\n")).map_err(|e| format!("write {}: {e}", out.display()))
}

/// What an installed build's first start is checked by: the compiler-refusal guard's counters (null without
/// it), the FlashInfer cubins served (directory, loads, those served, distinct names, the names not served) and
/// the DeepGEMM cache the runtime was given.
fn first_run_json() -> Value {
    let served = cubins_served();
    let names: std::collections::BTreeSet<&str> = served.iter().map(|(n, _, _)| n.as_str()).collect();
    let missed: std::collections::BTreeSet<&str> = served.iter().filter(|x| !x.2).map(|(n, _, _)| n.as_str()).collect();
    json!({"guard": guard_counts(),
           "cubins": {"dir": cubin_dir().map(|d| d.display().to_string()), "loads": served.len(),
                      "served": served.iter().filter(|x| x.2).count(), "names": names.len(),
                      "not_served": missed.iter().take(8).collect::<Vec<_>>()},
           "deepgemm_cache": std::env::var("DG_JIT_CACHE_DIR").ok()})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Value {
        json!({"kind": KIND, "rank": 3, "backend": "fake-device", "weights": "/w", "rdv": "/r", "last_layer": 2,
               "pool_pages": 3826, "swa_pool_pages": 3064, "workspace_bytes": 1, "load_threads": 8, "rdv_deadline_s": 600,
               "load_deadline_s": 1080, "max_running": 8, "max_positions": 4096, "idle_sleep_us": 1000})
    }

    #[test]
    fn the_debug_switches_parse() {
        let parse = |pairs: &[(&str, &str)]| {
            Switches::parse(|k| pairs.iter().find(|(n, _)| k == format!("IG_MIMO26F_DEBUG_{n}")).map(|(_, v)| v.to_string()))
        };
        assert_eq!(parse(&[]).unwrap(), Switches::default());
        assert_eq!(parse(&[("STEP_POOL", "on"), ("EMBEDDING", "map"), ("GRAPH_DUMP", "off"), ("STEP_LOG", "0")]).unwrap(), Switches::default());
        let s = parse(&[("STEP_POOL", "off"), ("EMBEDDING", "file")]).unwrap();
        assert_eq!(s, Switches { step_pool: None, map_embedding: false, ..Switches::default() });
        let s = parse(&[("STEP_POOL", "fill"), ("EMBEDDING", "map"), ("GRAPH_DUMP", "on"), ("STEP_LOG", "400"), ("DRAFT_GRAPH", "off")]).unwrap();
        assert_eq!(s, Switches { step_pool: Some(true), map_embedding: true, graph_dump: true, step_log: 400, draft_graph: None, ..Switches::default() });
        assert_eq!(
            s.json(),
            json!({"step_pool": "fill", "embedding": "map", "graph_dump": "on", "step_log": 400, "draft_graph": "off", "verify_edits": "off",
                   "combine": "reduce_scatter"})
        );
        assert_eq!(parse(&[("DRAFT_GRAPH", "on")]).unwrap(), Switches::default());
        assert_eq!(parse(&[("DRAFT_GRAPH", "check")]).unwrap().json()["draft_graph"], json!("check"));
        assert_eq!(parse(&[("VERIFY_EDITS", "off")]).unwrap(), Switches::default());
        assert_eq!(parse(&[("VERIFY_EDITS", "check")]).unwrap().json()["verify_edits"], json!("check"));
        assert_eq!(parse(&[("COMBINE", "reduce_scatter")]).unwrap(), Switches::default());
        assert_eq!(parse(&[("COMBINE", "all_reduce")]).unwrap(), Switches { combine: Combine::AllReduce, ..Switches::default() });
        assert_eq!(parse(&[("COMBINE", "all_reduce")]).unwrap().json()["combine"], json!("all_reduce"));
        for bad in [("STEP_POOL", "1"), ("STEP_POOL", ""), ("EMBEDDING", "gpu"), ("GRAPH_DUMP", "1"), ("STEP_LOG", "all"), ("STEP_LOG", "-1"), ("DRAFT_GRAPH", "1"), ("VERIFY_EDITS", "on"), ("COMBINE", "nccl"), ("COMBINE", "")] {
            assert!(parse(&[bad]).unwrap_err().contains(bad.0), "{bad:?}");
        }
    }

    #[test]
    fn configurations_parse_and_refuse_what_cannot_serve() {
        let c = RankConfig::parse(&base()).unwrap();
        assert_eq!((c.rank, c.device, c.max_running), (3, false, 8));
        let mut v = base();
        assert!(!RankConfig::parse(&v).unwrap().hold);
        v["max_running"] = json!(32);
        v["hold"] = json!(true);
        let c = RankConfig::parse(&v).unwrap();
        assert_eq!((c.max_running, c.hold, c.grammar_wait), (32, true, Duration::from_micros(GRAMMAR_WAIT_US)));
        assert!(!c.prefix_cache && !c.test_hooks);
        v["prefix_cache"] = json!(true);
        assert!(RankConfig::parse(&v).unwrap().prefix_cache);
        v["grammar_wait_us"] = json!(5000);
        assert_eq!(RankConfig::parse(&v).unwrap().grammar_wait, Duration::from_millis(5));
        for (k, bad) in [
            ("kind", json!("X")),
            ("rank", json!(8)),
            ("max_running", json!(33)),
            ("max_running", json!(0)),
            ("hold", json!(1)),
            ("prefix_cache", json!("on")),
            ("test_hooks", json!(1)),
            ("grammar_wait_us", json!(2_000_000)),
            ("grammar_wait_us", json!("20ms")),
            ("last_layer", json!(0)),
            ("weights", json!("relative")),
            ("backend", json!("cpu")),
        ] {
            let mut v = base();
            v[k] = bad;
            assert!(RankConfig::parse(&v).is_err(), "{k}");
        }
        let mut v = base();
        v["backend"] = json!("device");
        assert!(RankConfig::parse(&v).unwrap_err().contains("needs kit"));
        // Keys of the older configurations (the RoPE table files, the cuBLAS paths) are not read.
        v["kit"] = json!("/k");
        v["rope_ga"] = json!("/no/such/file");
        v["arms_fallback"] = json!("gemmex");
        assert!(RankConfig::parse(&v).is_ok());
    }

    #[test]
    fn the_host_tier_keys_come_in_pairs_behind_the_prefix_cache() {
        let c = RankConfig::parse(&base()).unwrap();
        assert_eq!((c.host_ga_pages, c.host_swa_units), (0, 0), "no host tier by default");
        let mut v = base();
        v["prefix_cache"] = json!(true);
        v["host_ga_pages"] = json!(16_384);
        v["host_swa_units"] = json!(1_024);
        let c = RankConfig::parse(&v).unwrap();
        assert_eq!((c.host_ga_pages, c.host_swa_units), (16_384, 1_024));
        for (k, bad) in [("host_swa_units", json!(0)), ("host_swa_units", Value::Null), ("host_ga_pages", json!(-1)), ("host_ga_pages", json!(1u64 << 32)), ("prefix_cache", json!(false))] {
            let mut w = v.clone();
            w[k] = bad;
            assert!(RankConfig::parse(&w).is_err(), "{k}");
        }
    }

    #[test]
    fn the_rope_tables_must_be_the_recorded_ones() {
        let t = vec![0x3f80u16; ROPE_PINNED_ROWS * ROPE_DIM];
        let own = rope_sha(&t);
        let first = [(ROPE_PINNED_ROWS, own.as_str())];
        check_rope(&t, "a table", &first).unwrap();
        let mut off = t.clone();
        *off.last_mut().unwrap() ^= 1;
        assert!(check_rope(&off, "a table", &first).unwrap_err().contains("not the recorded one"));
        // Rows past the recorded ones are not part of the check; fewer rows are refused.
        let more: Vec<u16> = t.iter().copied().chain([7; ROPE_DIM]).collect();
        check_rope(&more, "a table", &first).unwrap();
        assert!(check_rope(&t[..t.len() - ROPE_DIM], "a table", &first).is_err());
        // A longer record counts for a table long enough for it.
        let whole = rope_sha(&more);
        let both = [first[0], (ROPE_PINNED_ROWS + 1, whole.as_str())];
        check_rope(&t, "a table", &both).unwrap();
        check_rope(&more, "a table", &both).unwrap();
        let mut off = more.clone();
        *off.last_mut().unwrap() ^= 1;
        check_rope(&off, "a table", &first).unwrap();
        assert!(check_rope(&off, "a table", &both).unwrap_err().contains("its first 32934 rows"));
        assert_eq!(ROPE_PINS[1].0, crate::mimo::launch::MAX_POSITIONS);
    }

    #[test]
    fn the_rope_tables_have_the_configured_rows() {
        let mut v = base();
        v["max_positions"] = json!(300);
        let c = RankConfig::parse(&v).unwrap();
        let mut dev = FakeDevice::with_virtual_weights();
        let [ga, swa] = rope_tables(&c, &mut dev).unwrap();
        assert_eq!((ga.len(), swa.len()), (300 * ROPE_DIM, 300 * ROPE_DIM));
        assert!(ga != swa, "two bases, two tables");
    }
}
