//! The documented scheduler tunables of the DSV41F backend.
//!
//! The official configuration is ~120 engine switches (`official::OFFICIAL_ENV`);
//! the few that are real deployment choices are exposed as `[scheduler]` keys
//! of the model x hardware default configuration (`defaults/b200x8.toml`) and
//! of the user's `--config`, and are mapped back to the engine's `DS41F_*`
//! variables in each worker. Everything else stays a fixed, compiled-in
//! constant. A `DS41F_*` variable the user exports wins over both (a debug
//! switch, reported as `DEBUG_ENV_SET`).

use inferground_backend::ConfigTable;
use serde_json::Value;

use crate::geometry::{tail_rows, YOCO_KEEP};

/// The model x hardware default configuration compiled into the binary.
#[cfg(feature = "hw-b200x8")]
pub const DEFAULT_CONFIG: &str = include_str!("../defaults/b200x8.toml");
#[cfg(not(feature = "hw-b200x8"))]
pub const DEFAULT_CONFIG: &str = "";

/// One tunable: its `[scheduler]` key, official value and engine variable.
struct Tunable {
    key: &'static str,
    official: Official,
    env: &'static str,
}

enum Official {
    Int(u64),
    Bool(bool),
}

const TUNABLES: &[Tunable] = &[
    Tunable { key: "speculative_nextn", official: Official::Int(5), env: "DS41F_R11_NEXTN" },
    Tunable { key: "yoco_keep", official: Official::Int(YOCO_KEEP as u64), env: "DS41F_R11_YOCO_KEEP" },
    Tunable { key: "prefill_budget_tokens", official: Official::Int(65_536), env: "DS41F_R11_PREFILL_BUDGET_TOKENS" },
    Tunable { key: "verify_buckets", official: Official::Bool(true), env: "DS41F_R11_VERIFY_BUCKETS" },
    Tunable { key: "draft_buckets", official: Official::Bool(true), env: "DS41F_R11_DRAFT_BUCKETS" },
    Tunable { key: "draft_graph", official: Official::Bool(true), env: "DS41F_R11_DRAFT_GRAPH" },
    // DSpark drafts sampled at each request's temperature, top-p and top-k and verified by
    // DeepInfer's rejection sampling (its reject-sampling sampler instance); greedy requests,
    // and every launch without a sampled request, keep greedy drafts verified by equality.
    // Off: greedy drafts and equality for every request. On by default: under the
    // long-conversation load at 256 concurrent the tokens per verify step went from 2.86 to 3.27
    // and the total from 1.05 to 1.12 of SGLang's; greedy launches run exactly as with it off.
    Tunable { key: "dspark_reject_sampling", official: Official::Bool(true), env: "DS41F_DSPARK_REJECT_SAMPLING" },
    // The non-deterministic backend by default (DeepInfer's
    // default, ~4% faster); `true` gives bit-identical results across batch
    // compositions and chunk boundaries.
    Tunable { key: "deterministic", official: Official::Bool(false), env: "DS41F_R11_BACKEND_DETERMINISTIC" },
    // The Engram tables in host memory on every tier by default, as
    // DeepInfer keeps them; they are read from host NUMA memory over PCIe with the same DeepInfer
    // fetch kernel (token for token identical, <= ~1% slower, measured), and the 16K / 32K tiers
    // get 24.6 GB per GPU back. `true` keeps them in device memory on the 16K / 32K tiers (the
    // longer tiers keep them in host memory unless DS41F_R11_ENGRAM_GPU_STORAGE=force).
    Tunable { key: "engram_gpu_storage", official: Official::Bool(false), env: "DS41F_R11_ENGRAM_GPU_STORAGE" },
    // Mixed-load defaults: on in serving, each can be turned off.
    // Where the allocation pool's geometric classes start, MiB (1..=64; 64 is the engine's own
    // classes, one per 64 KiB below 64 MiB).
    Tunable { key: "alloc_pool_geometric_min_mb", official: Official::Int(1), env: "DS41F_ALLOC_POOL_GEOMETRIC_MIN_MB" },
    // Prompts of up to this many tokens run whole as one tail dispatch (0..=8192; 0 is off).
    Tunable { key: "short_prompt_max", official: Official::Int(2048), env: "DS41F_OSS_SHORT_PROMPT_MAX" },
    // One more producer dispatch after a tail dispatch when a rank still has producer work.
    Tunable { key: "producer_after_tail", official: Official::Bool(true), env: "DS41F_OSS_PRODUCER_AFTER_TAIL" },
    // Mixed-load refill: on in serving, each can be turned off.
    // A rank with at least this many free slots asks for a tail-only refill round between the
    // prefill votes (0..=192; 0 is off).
    Tunable { key: "refill_slots", official: Official::Int(8), env: "DS41F_OSS_REFILL_SLOTS" },
    // A tail dispatch keeps free slots for the waiting prompts ahead of it that need producer rows.
    Tunable { key: "producer_slot_reserve", official: Official::Bool(true), env: "DS41F_OSS_PRODUCER_SLOT_RESERVE" },
    // The packed prefill's row-count GEMMs use the run-time-M kernel (no JIT per new row count).
    Tunable { key: "prefill_gemm_dynamic_m", official: Official::Bool(true), env: "DS41F_OSS_PREFILL_GEMM_DYNAMIC_M" },
    // On a KV-arena tier the packed prefill maps a prompt's KV pages on
    // its first chunk (a few access calls instead of one per chunk).
    Tunable { key: "kv_arena_map_prompt", official: Official::Bool(true), env: "DS41F_KV_ARENA_MAP_PROMPT" },
    // Above the 32K tier (two geometries): full-length requests of the served tier the KV arena
    // holds beside every slot at the 32K tier's full length (at least 1, so a request of the whole
    // context stays admissible), as DeepSeek-V4-Pro's `long_kv_requests`.
    Tunable { key: "long_kv_requests", official: Official::Int(1), env: "DS41F_LONG_KV_REQUESTS" },
    // Above the 32K tier: decode steps per 2,048 rows of a long prompt's prefill while requests
    // decode, in DeepSeek-V4-Pro's `long_prefill_interval` unit (1 is Pro's pace of 4 decode
    // passes after each 8,192-row long block). 0: no wait, the long prompt's chunks take the
    // ordinary prefill votes; each rank counting its own pace held the group's prefill back
    // under the long-conversation load (1, 8 and 16 gave 0.89, 0.78 and 0.50 of the reference).
    Tunable { key: "long_prefill_interval", official: Official::Int(0), env: "DS41F_LONG_PREFILL_INTERVAL" },
    // Above the 32K tier: rows of one long prefill dispatch (0: the tier's index plane bound,
    // 2048 rows on the 1M tier; else a multiple of 1024 in 2048..=16384), the index selection
    // chunked by query rows within the plane. The interval keeps its per-2,048-row unit. 16384 by
    // default: with the two packing keys below and the compact index-K pages, the long-conversation
    // load at 256 concurrent ran at 1.05 of SGLang's total, against 0.26 with all four off.
    Tunable { key: "long_dispatch_rows", official: Official::Int(LONG_DISPATCH_ROWS_DEFAULT), env: LONG_DISPATCH_ROWS_ENV },
    // Above the 32K tier: a long dispatch takes the waiting long prompts in order, within its rows
    // and DS41F_LONG_PREFILL_MAX_SUM_K prompt tokens (off: one long prompt per dispatch).
    Tunable { key: "long_pack", official: Official::Bool(true), env: "DS41F_LONG_PACK" },
    // Above the 32K tier: one tail dispatch takes every ready long tail (off: one at a time).
    Tunable { key: "long_tails_packed", official: Official::Bool(true), env: "DS41F_LONG_TAILS_PACKED" },
    // Lazy long reservations: a long request is admitted while the free KV chunks cover it and
    // every waiting upgrade (off: one spare chunk, the waiting upgrades not counted).
    Tunable { key: "upgrade_headroom", official: Official::Bool(false), env: "DS41F_UPGRADE_HEADROOM" },
    // Above the 32K tier: a rank with short prompts' rows ready dispatches them ahead of its long
    // prompts' chunks (off: a long prompt that has waited its pace runs first, always at
    // long_prefill_interval 0, and short prompts wait for each of its chunks).
    Tunable { key: "short_prefill_first", official: Official::Bool(false), env: "DS41F_SHORT_PREFILL_FIRST" },
    // Prefix cache: a prompt whose prefix the cache holds without a snapshot at its end (another
    // conversation's prompt that shares it) is also captured there, at the branch point, before
    // its own last page boundary before the tail. Off: only the latter. Nothing without a prefix
    // cache.
    Tunable { key: "cache_branch_snapshot", official: Official::Bool(true), env: "DS41F_CACHE_BRANCH_SNAPSHOT" },
];

/// `[scheduler] prefix_cache_mb`: device memory per rank for the prefix cache's pages and
/// snapshot slots, reserved at start-up before the KV arena is sized; 0 turns
/// the cache off. Not an engine variable: the worker passes it to the engine itself.
pub const PREFIX_CACHE_MB_KEY: &str = "prefix_cache_mb";
/// Off by default: with 1024 MiB the official benchmark read 9,495 tok/s against 19,753 with
/// the cache off (testkit perf.official), far beyond the 2% gate; off until the cause is fixed.
pub const PREFIX_CACHE_MB_DEFAULT: u64 = 0;
/// Upper bound of `prefix_cache_mb`. The official configuration and testkit's cache-on launch use
/// at most 16,384; a larger cache is for long-conversation launches that move device memory from the
/// allocation pool (`alloc_pool_mb`) to cached prefixes, and only fits beside a matching pool.
const PREFIX_CACHE_MB_MAX: u64 = 65_536;

/// The merged table's `prefix_cache_mb` (validated).
pub fn prefix_cache_mb(sched: &ConfigTable) -> u64 {
    sched.get(PREFIX_CACHE_MB_KEY).and_then(Value::as_u64).unwrap_or(PREFIX_CACHE_MB_DEFAULT)
}

/// `[scheduler] alloc_pool_mb`: the device allocation pool per rank, MiB. `0` (the default)
/// picks by context tier and prefix cache, see [`alloc_pool`]; any other value is used as set.
pub const ALLOC_POOL_MB_KEY: &str = "alloc_pool_mb";
/// The default: pick the pool by context tier and prefix cache.
pub const ALLOC_POOL_MB_AUTO: u64 = 0;
/// The pool of the 32K tier and shorter with the prefix cache off:
/// larger than 40960, and it leaves the Engram buffers room that 61440 (the freeze recipe's
/// value) did not (out of memory in one run of four with the cache off).
pub const ALLOC_POOL_MB_SHORT: u64 = 46_080;
/// The pool of the longer tiers, and of any tier with the prefix cache on: with the prefix
/// cache's snapshots a larger pool leaves no room for the Engram buffers (out of memory),
/// and on the 128K / 1M tiers a larger pool shrinks the KV block pool (1M: 7 full-length
/// requests per rank at 61440 against 11 at 40960).
pub const ALLOC_POOL_MB_LONG: u64 = 40_960;
/// The pool sizes tested in serving, MiB; an explicit value outside them logs a warning
/// (61440 is left out: it ran out of memory in one run of four).
pub const ALLOC_POOL_MB_MEASURED: &[u64] = &[ALLOC_POOL_MB_LONG, ALLOC_POOL_MB_SHORT];
/// The longest engine model length that still gets [`ALLOC_POOL_MB_SHORT`] (the 32K tier;
/// the same line keeps the Engram tables in device memory).
pub const ALLOC_POOL_SHORT_TIER_MAX: u32 = 32_768;
/// The engine variable the pool size reaches the engine through.
pub const ALLOC_POOL_ENV: &str = "DS41F_ALLOC_POOL_MB";

/// Where the pool size of a launch comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocPoolSource {
    /// `alloc_pool_mb = 0`: picked by context tier and prefix cache.
    Auto,
    /// An explicit `[scheduler] alloc_pool_mb`.
    User,
    /// An exported `DS41F_ALLOC_POOL_MB` (a debug switch; wins over both).
    Env,
}

/// The pool size of a launch and what it was picked from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllocPool {
    /// The value the engine gets, MiB (as exported for `Env`).
    pub mb: String,
    pub source: AllocPoolSource,
    /// The engine model length the tier is read from.
    pub model_len: u32,
    pub prefix_cache_mb: u64,
    /// `[scheduler] vision`: the vision tower's resident weights and per-image buffers need the
    /// room the short-tier pool would take.
    pub vision: bool,
}

/// The allocation pool of a launch: an exported `DS41F_ALLOC_POOL_MB` (`env_override`) wins, then
/// an explicit `alloc_pool_mb`; at `0` the pool is [`ALLOC_POOL_MB_SHORT`] for an engine model
/// length up to [`ALLOC_POOL_SHORT_TIER_MAX`] with the prefix cache and vision off, else
/// [`ALLOC_POOL_MB_LONG`].
pub fn alloc_pool(sched: &ConfigTable, model_len: u32, env_override: Option<&str>) -> AllocPool {
    let prefix_cache_mb = prefix_cache_mb(sched);
    let vision = vision(sched);
    let set = sched.get(ALLOC_POOL_MB_KEY).and_then(Value::as_u64).unwrap_or(ALLOC_POOL_MB_AUTO);
    let (mb, source) = match env_override.filter(|v| !v.is_empty()) {
        Some(value) => (value.to_string(), AllocPoolSource::Env),
        None if set != ALLOC_POOL_MB_AUTO => (set.to_string(), AllocPoolSource::User),
        None if model_len <= ALLOC_POOL_SHORT_TIER_MAX && prefix_cache_mb == 0 && !vision => {
            (ALLOC_POOL_MB_SHORT.to_string(), AllocPoolSource::Auto)
        }
        None => (ALLOC_POOL_MB_LONG.to_string(), AllocPoolSource::Auto),
    };
    AllocPool { mb, source, model_len, prefix_cache_mb, vision }
}

impl AllocPool {
    /// What the value was picked from: the tier comparison for `Auto`, else the length and cache.
    pub fn basis(&self) -> String {
        match self.source {
            AllocPoolSource::Auto => {
                let tier = if self.model_len <= ALLOC_POOL_SHORT_TIER_MAX { "<=" } else { ">" };
                format!("max_model_len {} {tier} {ALLOC_POOL_SHORT_TIER_MAX}, prefix_cache_mb {}, vision {}", self.model_len, self.prefix_cache_mb, self.vision)
            }
            _ => format!("max_model_len {}, prefix_cache_mb {}, vision {}", self.model_len, self.prefix_cache_mb, self.vision),
        }
    }

    /// `auto`, `user` or `env`.
    pub fn source_name(&self) -> &'static str {
        match self.source {
            AllocPoolSource::Auto => "auto",
            AllocPoolSource::User => "user",
            AllocPoolSource::Env => "env",
        }
    }

    /// The `"derived"` entries of `serve --print-config` and `/get_server_info`: the value in
    /// effect (a number; an exported value that is not one stays a string), its source and basis.
    pub fn derived(&self) -> ConfigTable {
        let value = self.mb.parse::<u64>().map(Value::from).unwrap_or_else(|_| Value::from(self.mb.clone()));
        let mut out = ConfigTable::new();
        out.insert(ALLOC_POOL_MB_KEY.into(), value);
        out.insert(format!("{ALLOC_POOL_MB_KEY}_source"), Value::from(self.source_name()));
        out.insert(format!("{ALLOC_POOL_MB_KEY}_basis"), Value::from(self.basis()));
        out
    }

    /// The start-up log lines: the value, what it was picked from, and a warning for an
    /// explicit value other than the measured ones.
    pub fn log_lines(&self) -> Vec<String> {
        let basis = self.basis();
        let mut lines = vec![match self.source {
            AllocPoolSource::Auto => format!("inferground: dsv41f alloc_pool_mb = {} (auto: {basis})", self.mb),
            AllocPoolSource::User => format!("inferground: dsv41f alloc_pool_mb = {} (user; {basis})", self.mb),
            AllocPoolSource::Env => format!("inferground: dsv41f alloc_pool_mb = {} (env override {ALLOC_POOL_ENV}; {basis})", self.mb),
        }];
        if self.source != AllocPoolSource::Auto && !self.mb.parse::<u64>().is_ok_and(|mb| ALLOC_POOL_MB_MEASURED.contains(&mb)) {
            lines.push(format!(
                "inferground: WARN alloc_pool_mb {} is untested (measured: {}): a smaller pool is slower, \
                 a larger one can run out of memory and shrinks the KV block pool on the long tiers",
                self.mb,
                ALLOC_POOL_MB_MEASURED.iter().map(u64::to_string).collect::<Vec<_>>().join(", ")
            ));
        }
        lines
    }
}

/// The engine variable of the hot-block reserve: MiB a rank may keep beyond the pool size for
/// the large blocks the latest producer dispatch handed out, instead of returning them to the
/// driver (`0`: off, the pool as before). Serving sets it per launch ([`keep_hot`]); an
/// exported value wins in every worker (`0` turns the reserve off).
pub const ALLOC_POOL_KEEP_HOT_ENV: &str = "DS41F_ALLOC_POOL_KEEP_HOT_MB";
/// The reserve serving sets on the one launch it was measured on, MiB: the default launch (the
/// 1M tier, prefix cache off, vision on) with the 40960 pool. Under the official load the
/// largest hot set beyond that pool reached 15,872 MiB at a 16,384 budget, and one more 4 GiB
/// block needed 20,480; the worst case (the measured peak plus the whole reserve) still leaves
/// 7,083 MiB free on the tightest GPU, and one more 1 GiB block would leave less than 6 GiB.
pub const ALLOC_POOL_KEEP_HOT_MB_MEASURED: u64 = 20_480;
/// The engine model length the reserve was measured at (the 1M tier).
pub const ALLOC_POOL_KEEP_HOT_TIER: u32 = crate::geometry::ENGINE_MAX_MODEL_LEN;

/// The reserve serving picks for a launch's pool: [`ALLOC_POOL_KEEP_HOT_MB_MEASURED`] on the
/// measured launch (engine model length [`ALLOC_POOL_KEEP_HOT_TIER`], prefix cache off, vision
/// on, a pool of [`ALLOC_POOL_MB_LONG`] from any source), `0` on every other: the 32K and 128K
/// tiers, the prefix cache on, vision off and any other pool size were not measured with it.
pub fn keep_hot_auto(pool: &AllocPool) -> u64 {
    let measured = pool.model_len == ALLOC_POOL_KEEP_HOT_TIER
        && pool.prefix_cache_mb == 0
        && pool.vision
        && pool.mb == ALLOC_POOL_MB_LONG.to_string();
    if measured {
        ALLOC_POOL_KEEP_HOT_MB_MEASURED
    } else {
        0
    }
}

/// The hot-block reserve of a launch and what it was picked from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeepHot {
    /// The value the engine gets, MiB (as exported when `exported`).
    pub mb: String,
    /// `true`: an exported [`ALLOC_POOL_KEEP_HOT_ENV`]; `false`: [`keep_hot_auto`].
    pub exported: bool,
    /// The launch values the automatic pick reads.
    pub basis: String,
}

/// The reserve of a launch: an exported [`ALLOC_POOL_KEEP_HOT_ENV`] (`env_override`) wins,
/// else [`keep_hot_auto`] of the pool in effect (an exported pool size included).
pub fn keep_hot(pool: &AllocPool, env_override: Option<&str>) -> KeepHot {
    let basis = format!(
        "max_model_len {}, prefix_cache_mb {}, vision {}, alloc_pool_mb {}",
        pool.model_len, pool.prefix_cache_mb, pool.vision, pool.mb
    );
    match env_override.filter(|v| !v.is_empty()) {
        Some(value) => KeepHot { mb: value.to_string(), exported: true, basis },
        None => KeepHot { mb: keep_hot_auto(pool).to_string(), exported: false, basis },
    }
}

impl KeepHot {
    /// The value as a whole number of MiB, checked before any worker starts: a refusal for an
    /// exported value that is not one (the engine refuses it too, once per rank). The reserve is
    /// not part of the KV arena's sizing (free memory less the pool and 16 GiB): its bytes come
    /// out of that margin.
    pub fn check(&self) -> Result<u64, String> {
        self.mb
            .parse::<u64>()
            .map_err(|_| format!("{ALLOC_POOL_KEEP_HOT_ENV} must be a whole number of MiB, got {:?}", self.mb))
    }

    /// `auto` or `env`.
    pub fn source_name(&self) -> &'static str {
        if self.exported {
            "env"
        } else {
            "auto"
        }
    }

    /// The start-up line: the value, its source and the launch it was picked for.
    pub fn log_line(&self) -> String {
        let (mb, basis) = (&self.mb, &self.basis);
        if self.exported {
            format!("inferground: dsv41f alloc_pool_keep_hot_mb = {mb} (env {ALLOC_POOL_KEEP_HOT_ENV}; {basis})")
        } else if mb != "0" {
            format!("inferground: dsv41f alloc_pool_keep_hot_mb = {mb} (auto: the measured launch, {basis}; kept beyond alloc_pool_mb)")
        } else {
            format!(
                "inferground: dsv41f alloc_pool_keep_hot_mb = 0 (auto: off, measured only at max_model_len \
                 {ALLOC_POOL_KEEP_HOT_TIER}, prefix_cache_mb 0, vision true, alloc_pool_mb {ALLOC_POOL_MB_LONG}; {basis})"
            )
        }
    }

    /// The `"derived"` entries: the value in effect (a number; an exported value that is not one
    /// stays a string), its source and basis.
    pub fn derived(&self) -> ConfigTable {
        let value = self.mb.parse::<u64>().map(Value::from).unwrap_or_else(|_| Value::from(self.mb.clone()));
        let mut out = ConfigTable::new();
        out.insert("alloc_pool_keep_hot_mb".into(), value);
        out.insert("alloc_pool_keep_hot_mb_source".into(), Value::from(self.source_name()));
        out.insert("alloc_pool_keep_hot_mb_basis".into(), Value::from(self.basis.clone()));
        out
    }
}

/// `long_dispatch_rows` by default. The merged table does not say whether a key was written, so
/// this value written out counts as the default.
pub const LONG_DISPATCH_ROWS_DEFAULT: u64 = 16_384;
/// The smallest `long_dispatch_rows` other than 0.
const LONG_DISPATCH_ROWS_MIN: u64 = 2048;
/// The engine variable of `long_dispatch_rows`.
pub const LONG_DISPATCH_ROWS_ENV: &str = "DS41F_LONG_DISPATCH_ROWS";
const PREFILL_BUDGET_ENV: &str = "DS41F_R11_PREFILL_BUDGET_TOKENS";

/// A launch's `long_dispatch_rows` against its prefill budget, when it cannot run as set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LongDispatchRows {
    /// The default does not fit the budget: `rows` is what the engine gets.
    Lowered { rows: u64, basis: String },
    /// Another value that does not fit the budget: the engine would refuse it at the worker's
    /// start, so `launch` refuses it first, by the keys' names.
    Refused(String),
}

/// One long dispatch must fit the prefill budget. `None`: the key goes to the engine as set. That
/// is every launch the engine itself accepts: the engine reads the key only with two geometries
/// (a tier above 32K), and a variable exported by the user (`env`) wins over its key in every
/// worker, so it is the engine's to check. Otherwise the default follows the budget down (0, the
/// tier's own bound, for a budget below the smallest value) and any other value is refused.
pub fn long_dispatch_rows(sched: &ConfigTable, model_len: u32, env: &dyn Fn(&str) -> Option<String>) -> Option<LongDispatchRows> {
    let int = |key: &str, default: u64| sched.get(key).and_then(Value::as_u64).unwrap_or(default);
    let len = env("DS41F_OSS_MAX_MODEL_LEN").map_or(Some(model_len), |v| v.parse().ok())?;
    let one_geometry = len <= ALLOC_POOL_SHORT_TIER_MAX
        || env("DS41F_SHORT_GEOMETRY").as_deref() == Some("0")
        || env("DS41F_R11_PACKED_PREFILL").is_some_and(|v| v != "1");
    if one_geometry || env(LONG_DISPATCH_ROWS_ENV).is_some() {
        return None;
    }
    let budget = env(PREFILL_BUDGET_ENV).map_or(Some(int("prefill_budget_tokens", 65_536)), |v| v.parse().ok())?;
    let rows = int("long_dispatch_rows", LONG_DISPATCH_ROWS_DEFAULT);
    if rows <= budget {
        return None;
    }
    Some(if rows == LONG_DISPATCH_ROWS_DEFAULT {
        LongDispatchRows::Lowered {
            rows: if budget < LONG_DISPATCH_ROWS_MIN { 0 } else { budget },
            basis: format!("the default {rows} is above prefill_budget_tokens {budget}, max_model_len {len}"),
        }
    } else {
        LongDispatchRows::Refused(format!(
            "[scheduler] long_dispatch_rows ({rows}) is above prefill_budget_tokens ({budget}): lower long_dispatch_rows \
             (0: the tier's own bound) or raise prefill_budget_tokens"
        ))
    })
}

impl LongDispatchRows {
    /// The `"derived"` entries: the value in effect, or null with the reason `launch` refuses.
    pub fn derived(&self) -> ConfigTable {
        let (rows, source, basis) = match self {
            Self::Lowered { rows, basis } => (Value::from(*rows), "auto", basis),
            Self::Refused(why) => (Value::Null, "refused", why),
        };
        let mut out = ConfigTable::new();
        out.insert("long_dispatch_rows".into(), rows);
        out.insert("long_dispatch_rows_source".into(), Value::from(source));
        out.insert("long_dispatch_rows_basis".into(), Value::from(basis.clone()));
        out
    }
}

/// `[scheduler] persistent_jit`: where serve's own DeepGEMM / DeepEP JIT compiles land.
/// `true` (default): `<--cache-dir>/dsv41f/serve-jit`, which survives restarts; the start-up
/// preload loads what earlier launches compiled before the server reports ready. `false`:
/// the launch's session directory, removed at shutdown, so a shape the pre-compiled list
/// misses is compiled again on every start. Not an engine variable: the frontend picks
/// the directory.
pub const PERSISTENT_JIT_KEY: &str = "persistent_jit";
/// On by default.
pub const PERSISTENT_JIT_DEFAULT: bool = true;

/// The merged table's `persistent_jit` (validated).
pub fn persistent_jit(sched: &ConfigTable) -> bool {
    sched.get(PERSISTENT_JIT_KEY).and_then(Value::as_bool).unwrap_or(PERSISTENT_JIT_DEFAULT)
}

/// `[scheduler] vision`: image input. `true` puts the MoE gates' image biases on the device in
/// every worker and loads the vision tower on a worker's first image (`DS41F_P4_IMAGES=1`;
/// about 0.35 GiB more on that GPU, measured) and reports `capabilities.vision`, so the frontend takes image parts; `false` refuses them
/// (400) and leaves the engine as it was. Image requests use the prefix cache for their text
/// before the first image.
pub const VISION_KEY: &str = "vision";
/// On by default, with the 40960 pool (the pool rule gives every tier 40960 while vision is
/// on). `false` serves text only and lets the 32K tier and shorter have the 46080 pool.
pub const VISION_DEFAULT: bool = true;
/// The engine variable that opens the image path.
pub const VISION_ENV: &str = "DS41F_P4_IMAGES";

/// The merged table's `vision` (validated).
pub fn vision(sched: &ConfigTable) -> bool {
    sched.get(VISION_KEY).and_then(Value::as_bool).unwrap_or(VISION_DEFAULT)
}

/// Upper bound of `short_prompt_max`: the engine's tail dispatch row cap.
const SHORT_PROMPT_MAX_LIMIT: u64 = 8192;

/// Upper bound of `refill_slots`: the engine's decode slots per rank.
const REFILL_SLOTS_LIMIT: u64 = 192;

/// Engine variables that only make sense with DSpark on.
const DSPARK_ENV: [&str; 5] = [
    "DS41F_R11_DSPARK_DRAFT",
    "DS41F_R11_VERIFY_BUCKETS",
    "DS41F_R11_DRAFT_BUCKETS",
    "DS41F_R11_DRAFT_GRAPH",
    "DS41F_DSPARK_REJECT_SAMPLING",
];

/// The tunables with their official values, for `ModelProfile.sched_defaults`.
pub fn defaults() -> ConfigTable {
    let mut table: ConfigTable = TUNABLES
        .iter()
        .map(|t| {
            let value = match t.official {
                Official::Int(v) => Value::from(v),
                Official::Bool(v) => Value::from(v),
            };
            (t.key.to_string(), value)
        })
        .collect();
    table.insert(PREFIX_CACHE_MB_KEY.into(), Value::from(PREFIX_CACHE_MB_DEFAULT));
    table.insert(ALLOC_POOL_MB_KEY.into(), Value::from(ALLOC_POOL_MB_AUTO));
    table.insert(PERSISTENT_JIT_KEY.into(), Value::from(PERSISTENT_JIT_DEFAULT));
    table.insert(VISION_KEY.into(), Value::from(VISION_DEFAULT));
    table
}

/// Check the merged `[scheduler]` table against what the engine accepts.
pub fn validate(sched: &ConfigTable) -> Result<(), String> {
    let int = |key: &str| -> Result<Option<u64>, String> {
        match sched.get(key) {
            None => Ok(None),
            Some(v) => v.as_u64().map(Some).ok_or_else(|| format!("[scheduler] {key} must be a non-negative integer")),
        }
    };
    for t in TUNABLES {
        if let (Official::Bool(_), Some(v)) = (&t.official, sched.get(t.key)) {
            if !v.is_boolean() {
                return Err(format!("[scheduler] {} must be true or false", t.key));
            }
        }
    }
    if sched.get(VISION_KEY).is_some_and(|v| !v.is_boolean()) {
        return Err(format!("[scheduler] {VISION_KEY} must be true or false"));
    }
    if sched.get(PERSISTENT_JIT_KEY).is_some_and(|v| !v.is_boolean()) {
        return Err(format!("[scheduler] {PERSISTENT_JIT_KEY} must be true or false"));
    }
    if let Some(n) = int("speculative_nextn")? {
        if n != 0 && n != 5 {
            return Err("[scheduler] speculative_nextn must be 0 (off) or 5 (DSpark block size)".into());
        }
    }
    if let Some(k) = int("yoco_keep")? {
        let rows = tail_rows(k as u32) as u64;
        if k < 140 || k % 2 != 0 || rows > 1024 {
            return Err("[scheduler] yoco_keep must be an even count in 140..=1024 (window 128 + 12 backtracking)".into());
        }
    }
    if let Some(mb) = int(PREFIX_CACHE_MB_KEY)? {
        if mb > PREFIX_CACHE_MB_MAX {
            return Err(format!("[scheduler] {PREFIX_CACHE_MB_KEY} must be at most {PREFIX_CACHE_MB_MAX} (MiB per GPU; 0 turns it off)"));
        }
    }
    // Any non-negative integer: 0 picks by tier, an explicit value is used as set (no
    // correctness bound: a graph workspace block is kept whatever the cap).
    int(ALLOC_POOL_MB_KEY)?;
    if let Some(mb) = int("alloc_pool_geometric_min_mb")? {
        if !(1..=64).contains(&mb) {
            return Err("[scheduler] alloc_pool_geometric_min_mb must be 1..=64 (MiB; 64 restores the engine's own pool classes)".into());
        }
    }
    if let Some(rows) = int("short_prompt_max")? {
        if rows > SHORT_PROMPT_MAX_LIMIT {
            return Err(format!("[scheduler] short_prompt_max must be at most {SHORT_PROMPT_MAX_LIMIT} tokens (0 turns it off)"));
        }
    }
    if let Some(slots) = int("refill_slots")? {
        if slots > REFILL_SLOTS_LIMIT {
            return Err(format!("[scheduler] refill_slots must be at most {REFILL_SLOTS_LIMIT} free slots (0 turns it off)"));
        }
    }
    if int("long_kv_requests")? == Some(0) {
        return Err("[scheduler] long_kv_requests must be at least 1 (full-length requests of the served tier)".into());
    }
    int("long_prefill_interval")?;
    if let Some(rows) = int("long_dispatch_rows")? {
        if rows != 0 && (rows % 1024 != 0 || !(2048..=16_384).contains(&rows)) {
            return Err("[scheduler] long_dispatch_rows must be 0 (the index plane's bound) or a multiple of 1024 in 2048..=16384".into());
        }
    }
    if let Some(b) = int("prefill_budget_tokens")? {
        if b < 1024 || b % 1024 != 0 || b > 65_536 {
            return Err("[scheduler] prefill_budget_tokens must be a multiple of 1024 in 1024..=65536".into());
        }
    }
    Ok(())
}

/// Turn the merged table (and the frontend's speculative switch) into engine
/// variables, in the order the worker applies them. `model_len` is the engine model
/// length (the allocation pool's tier).
pub fn engine_env(sched: &ConfigTable, speculative_enabled: bool, model_len: u32) -> Vec<(&'static str, String)> {
    let pool = alloc_pool(sched, model_len, None);
    // Always set: the official constants carry the default launch's reserve, so off must
    // override it.
    let keep_hot_mb = keep_hot_auto(&pool).to_string();
    let mut out = vec![(ALLOC_POOL_ENV, pool.mb), (ALLOC_POOL_KEEP_HOT_ENV, keep_hot_mb)];
    // Always set: the official constants carry the default (on), so off must override it.
    out.push((VISION_ENV, if vision(sched) { "1" } else { "0" }.into()));
    for t in TUNABLES {
        let value = match (sched.get(t.key), &t.official) {
            (Some(v), Official::Int(_)) => v.as_u64().map(|v| v.to_string()),
            (Some(v), Official::Bool(_)) => v.as_bool().map(|v| if v { "1".to_string() } else { "0".to_string() }),
            (None, Official::Int(v)) => Some(v.to_string()),
            (None, Official::Bool(v)) => Some(if *v { "1".into() } else { "0".into() }),
        };
        if let Some(value) = value {
            out.push((t.env, value));
        }
    }
    let nextn_off = !speculative_enabled || sched.get("speculative_nextn").and_then(Value::as_u64) == Some(0);
    if nextn_off {
        out.retain(|(env, _)| *env != "DS41F_R11_NEXTN" && !DSPARK_ENV.contains(env));
        out.push(("DS41F_R11_NEXTN", "0".into()));
        out.extend(DSPARK_ENV.iter().map(|env| (*env, "0".to_string())));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(text: &str) -> ConfigTable {
        serde_json::from_str(text).unwrap()
    }

    /// The default deployment's engine model length (the 1M tier).
    const DEFAULT_LEN: u32 = crate::geometry::DEFAULT_MAX_MODEL_LEN;
    /// The 32K tier, the longest that can get the short-tier pool (an explicit `--max-model-len`).
    const TIER_32K: u32 = 32_768;

    /// The allocation pool by tier: 46080 on the 32K tier and shorter
    /// with the prefix cache and vision off, 40960 on the longer tiers, with the cache or with
    /// vision on; an explicit
    /// value wins over the tier, an exported variable wins over both.
    #[test]
    fn alloc_pool_follows_the_tier_and_the_prefix_cache() {
        use AllocPoolSource::*;
        let pick = |sched: &ConfigTable, len: u32, env: Option<&str>| {
            let p = alloc_pool(sched, len, env);
            (p.mb, p.source)
        };
        let s = |mb: &str, source| (mb.to_string(), source);
        let short = ALLOC_POOL_MB_SHORT.to_string();
        assert_eq!(short, "46080", "the approved short-tier value");
        let cache_on = table(r#"{"prefix_cache_mb": 1024, "alloc_pool_mb": 0}"#);
        let text_only = table(r#"{"vision": false}"#);
        // No arguments: the 1M tier with vision on gets 40960, and so does the 32K tier (vision
        // is on by default).
        assert_eq!(pick(&defaults(), DEFAULT_LEN, None), s("40960", Auto));
        assert_eq!(pick(&table(r#"{"vision": false}"#), DEFAULT_LEN, None), s("40960", Auto));
        assert_eq!(pick(&defaults(), TIER_32K, None), s("40960", Auto));
        // Text only (vision = false): the 32K tier and shorter with the cache off.
        assert_eq!(pick(&text_only, TIER_32K, None), s(&short, Auto));
        assert_eq!(pick(&text_only, 16_384, None), s(&short, Auto));
        assert_eq!(pick(&text_only, 1024, None), s(&short, Auto));
        // The cache on: 40960 on every tier.
        assert_eq!(pick(&cache_on, TIER_32K, None), s("40960", Auto));
        assert_eq!(pick(&cache_on, 16_384, None), s("40960", Auto));
        assert_eq!(pick(&cache_on, 1 << 20, None), s("40960", Auto));
        // Vision on: 40960 on the 32K tier with the cache off too, and on the longer tiers and
        // with the cache on as without it.
        let vision_on = table(r#"{"vision": true, "alloc_pool_mb": 0}"#);
        assert_eq!(pick(&vision_on, TIER_32K, None), s("40960", Auto));
        assert_eq!(pick(&vision_on, 131_072, None), s("40960", Auto));
        assert_eq!(pick(&table(r#"{"vision": true, "prefix_cache_mb": 1024}"#), TIER_32K, None), s("40960", Auto));
        assert_eq!(pick(&table(r#"{"vision": true, "alloc_pool_mb": 46080}"#), TIER_32K, None), s("46080", User));
        assert_eq!(alloc_pool(&vision_on, TIER_32K, None).basis(), "max_model_len 32768 <= 32768, prefix_cache_mb 0, vision true");
        // Longer tiers: a length between two tiers runs the longer one.
        for len in [32_768 + 128, 65_536, 131_072, 1 << 20] {
            assert_eq!(pick(&defaults(), len, None), s("40960", Auto), "{len}");
        }
        // An explicit value is used as set, on any tier and with the cache on or off.
        for (sched, len) in [(r#"{"alloc_pool_mb": 40960}"#, TIER_32K), (r#"{"alloc_pool_mb": 61440}"#, 1 << 20),
                             (r#"{"alloc_pool_mb": 50000, "prefix_cache_mb": 1024}"#, TIER_32K)] {
            let set = table(sched)["alloc_pool_mb"].as_u64().unwrap().to_string();
            assert_eq!(pick(&table(sched), len, None), (set, User), "{sched}");
        }
        // An exported DS41F_ALLOC_POOL_MB wins over both; an empty one is unset.
        assert_eq!(pick(&table(r#"{"alloc_pool_mb": 40960}"#), TIER_32K, Some("30000")), s("30000", Env));
        assert_eq!(pick(&defaults(), 1 << 20, Some("61440")), s("61440", Env));
        assert_eq!(pick(&text_only, TIER_32K, Some("")), s(&short, Auto));
        // The engine variable carries the picked value.
        let env = |sched: &ConfigTable, len| engine_env(sched, true, len).into_iter().find(|(k, _)| *k == ALLOC_POOL_ENV).unwrap().1;
        assert_eq!(env(&defaults(), TIER_32K), "40960");
        assert_eq!(env(&text_only, TIER_32K), short);
        assert_eq!(env(&defaults(), 131_072), "40960");
        assert_eq!(env(&defaults(), 1 << 20), "40960");
        assert_eq!(env(&cache_on, TIER_32K), "40960");
        assert_eq!(env(&table(r#"{"alloc_pool_mb": 61440}"#), TIER_32K), "61440");
        // Any non-negative integer is valid.
        assert!(validate(&table(r#"{"alloc_pool_mb": 0}"#)).is_ok());
        assert!(validate(&table(r#"{"alloc_pool_mb": 1}"#)).is_ok());
        assert!(validate(&table(r#"{"alloc_pool_mb": -1}"#)).is_err());
        assert!(validate(&table(r#"{"alloc_pool_mb": "auto"}"#)).is_err());
    }

    /// The start-up line names the value, the length and cache it was picked from, and its source;
    /// an explicit value other than the measured ones adds a warning.
    #[test]
    fn alloc_pool_log_names_value_basis_and_source() {
        let default = alloc_pool(&defaults(), DEFAULT_LEN, None).log_lines();
        assert_eq!(default, ["inferground: dsv41f alloc_pool_mb = 40960 (auto: max_model_len 1048576 > 32768, prefix_cache_mb 0, vision true)"]);
        let auto = alloc_pool(&defaults(), TIER_32K, None).log_lines();
        assert_eq!(auto, ["inferground: dsv41f alloc_pool_mb = 40960 (auto: max_model_len 32768 <= 32768, prefix_cache_mb 0, vision true)"]);
        let text = alloc_pool(&table(r#"{"vision": false}"#), TIER_32K, None).log_lines();
        assert_eq!(text, [format!("inferground: dsv41f alloc_pool_mb = {ALLOC_POOL_MB_SHORT} (auto: max_model_len 32768 <= 32768, prefix_cache_mb 0, vision false)")]);
        let long = alloc_pool(&defaults(), 131_072, None).log_lines();
        assert_eq!(long, ["inferground: dsv41f alloc_pool_mb = 40960 (auto: max_model_len 131072 > 32768, prefix_cache_mb 0, vision true)"]);
        let user = alloc_pool(&table(r#"{"alloc_pool_mb": 40960, "prefix_cache_mb": 1024}"#), TIER_32K, None).log_lines();
        assert_eq!(user, ["inferground: dsv41f alloc_pool_mb = 40960 (user; max_model_len 32768, prefix_cache_mb 1024, vision true)"]);
        let env = alloc_pool(&defaults(), TIER_32K, Some("50000")).log_lines();
        assert_eq!(env[0], "inferground: dsv41f alloc_pool_mb = 50000 (env override DS41F_ALLOC_POOL_MB; max_model_len 32768, prefix_cache_mb 0, vision true)");
        for (mb, warns) in [(20_480, true), (40_960, false), (46_080, false), (50_000, true), (61_440, true), (81_920, true)] {
            let lines = alloc_pool(&table(&format!(r#"{{"alloc_pool_mb": {mb}}}"#)), TIER_32K, None).log_lines();
            assert_eq!(lines.len() == 2 && lines[1].contains("WARN"), warns, "{mb}: {lines:?}");
        }
        assert_eq!(alloc_pool(&defaults(), TIER_32K, Some("x")).log_lines().len(), 2);
    }

    /// The hot-block reserve is on (20480) only on the measured launch, whatever source its 40960
    /// pool came from; off on the shorter tiers, with the prefix cache on, vision off or another
    /// pool size. An exported value wins (`0`: off); one that is not a whole number of MiB is
    /// refused before a worker starts.
    #[test]
    fn keep_hot_is_on_only_on_the_measured_launch() {
        let auto = |sched: &ConfigTable, len: u32, pool_env: Option<&str>| {
            let k = keep_hot(&alloc_pool(sched, len, pool_env), None);
            assert!(!k.exported);
            k.mb
        };
        assert_eq!(auto(&defaults(), DEFAULT_LEN, None), "20480");
        assert_eq!(auto(&table(r#"{"alloc_pool_mb": 40960}"#), DEFAULT_LEN, None), "20480");
        assert_eq!(auto(&defaults(), DEFAULT_LEN, Some("40960")), "20480");
        assert_eq!(auto(&defaults(), TIER_32K, None), "0");
        assert_eq!(auto(&defaults(), 131_072, None), "0");
        assert_eq!(auto(&table(r#"{"prefix_cache_mb": 1024}"#), DEFAULT_LEN, None), "0");
        assert_eq!(auto(&table(r#"{"vision": false}"#), DEFAULT_LEN, None), "0");
        assert_eq!(auto(&table(r#"{"alloc_pool_mb": 46080}"#), DEFAULT_LEN, None), "0");
        assert_eq!(auto(&defaults(), DEFAULT_LEN, Some("46080")), "0");
        let pool = alloc_pool(&defaults(), DEFAULT_LEN, None);
        for (env, mb) in [("0", 0), ("8192", 8192)] {
            let k = keep_hot(&pool, Some(env));
            assert_eq!((k.exported, k.check()), (true, Ok(mb)), "{env}");
        }
        let empty = keep_hot(&pool, Some(""));
        assert_eq!((empty.exported, empty.check()), (false, Ok(20_480)));
        for bad in ["abc", "-1", "1.5", " 8192", "8192 ", "8G", "0x10"] {
            assert_eq!(
                keep_hot(&pool, Some(bad)).check(),
                Err(format!("DS41F_ALLOC_POOL_KEEP_HOT_MB must be a whole number of MiB, got {bad:?}")),
                "{bad}"
            );
        }
        let engine = |sched: &ConfigTable, len| {
            engine_env(sched, true, len).into_iter().find(|(k, _)| *k == ALLOC_POOL_KEEP_HOT_ENV).map(|(_, v)| v)
        };
        assert_eq!(engine(&defaults(), DEFAULT_LEN).as_deref(), Some("20480"));
        assert_eq!(engine(&defaults(), TIER_32K).as_deref(), Some("0"));
        assert_eq!(engine(&table(r#"{"prefix_cache_mb": 1024}"#), DEFAULT_LEN).as_deref(), Some("0"));
    }

    /// The start-up line and the `"derived"` entries name the value, its source and the launch.
    #[test]
    fn keep_hot_log_and_derived_name_value_source_and_basis() {
        let measured = "max_model_len 1048576, prefix_cache_mb 0, vision true, alloc_pool_mb 40960";
        let on = keep_hot(&alloc_pool(&defaults(), DEFAULT_LEN, None), None);
        assert_eq!(
            on.log_line(),
            format!("inferground: dsv41f alloc_pool_keep_hot_mb = 20480 (auto: the measured launch, {measured}; kept beyond alloc_pool_mb)")
        );
        let off = keep_hot(&alloc_pool(&defaults(), TIER_32K, None), None);
        assert_eq!(
            off.log_line(),
            format!(
                "inferground: dsv41f alloc_pool_keep_hot_mb = 0 (auto: off, measured only at {measured}; \
                 max_model_len 32768, prefix_cache_mb 0, vision true, alloc_pool_mb 40960)"
            )
        );
        let env = keep_hot(&alloc_pool(&defaults(), DEFAULT_LEN, None), Some("0"));
        assert_eq!(
            env.log_line(),
            format!("inferground: dsv41f alloc_pool_keep_hot_mb = 0 (env DS41F_ALLOC_POOL_KEEP_HOT_MB; {measured})")
        );
        let d = |k: &KeepHot| serde_json::Value::Object(k.derived());
        assert_eq!(
            d(&on),
            serde_json::json!({"alloc_pool_keep_hot_mb": 20480, "alloc_pool_keep_hot_mb_source": "auto",
                               "alloc_pool_keep_hot_mb_basis": measured})
        );
        assert_eq!((d(&env)["alloc_pool_keep_hot_mb"].as_u64(), d(&env)["alloc_pool_keep_hot_mb_source"].as_str()), (Some(0), Some("env")));
        assert_eq!(d(&keep_hot(&alloc_pool(&defaults(), DEFAULT_LEN, None), Some("x")))["alloc_pool_keep_hot_mb"], "x");
    }

    /// The `"derived"` map reads back the value in effect, its source and basis.
    #[test]
    fn alloc_pool_derived_reads_back_the_value_in_effect() {
        let d = |sched: &ConfigTable, len, env| serde_json::Value::Object(alloc_pool(sched, len, env).derived());
        assert_eq!(d(&defaults(), TIER_32K, None), serde_json::json!({
            "alloc_pool_mb": 40960, "alloc_pool_mb_source": "auto",
            "alloc_pool_mb_basis": "max_model_len 32768 <= 32768, prefix_cache_mb 0, vision true"}));
        assert_eq!(d(&table(r#"{"vision": false}"#), TIER_32K, None)["alloc_pool_mb"], ALLOC_POOL_MB_SHORT);
        assert_eq!(d(&defaults(), 1 << 20, None)["alloc_pool_mb_basis"], "max_model_len 1048576 > 32768, prefix_cache_mb 0, vision true");
        assert_eq!(d(&table(r#"{"alloc_pool_mb": 61440}"#), TIER_32K, None)["alloc_pool_mb_source"], "user");
        let env = d(&defaults(), TIER_32K, Some("50000"));
        assert_eq!((env["alloc_pool_mb"].as_u64(), env["alloc_pool_mb_source"].as_str()), (Some(50_000), Some("env")));
        assert_eq!(d(&defaults(), TIER_32K, Some("x"))["alloc_pool_mb"], "x");
    }

    /// The default launch (the 1M tier: the pool's and the hot reserve's tier-dependent values)
    /// sets what the official table carries.
    #[test]
    fn official_values_match_the_official_env() {
        for (env, value) in engine_env(&defaults(), true, DEFAULT_LEN) {
            let official = crate::official::OFFICIAL_ENV.iter().find(|(k, _)| *k == env).map(|(_, v)| *v);
            assert_eq!(official, Some(value.as_str()), "{env}");
        }
    }

    #[test]
    fn disabling_speculation_turns_dspark_off_entirely() {
        let env: std::collections::BTreeMap<_, _> = engine_env(&defaults(), false, TIER_32K).into_iter().collect();
        assert_eq!(env["DS41F_R11_NEXTN"], "0");
        for key in DSPARK_ENV {
            assert_eq!(env[key], "0", "{key}");
        }
        let off: std::collections::BTreeMap<_, _> =
            engine_env(&table(r#"{"speculative_nextn": 0}"#), true, TIER_32K).into_iter().collect();
        assert_eq!(off, env);
    }

    #[test]
    fn validation_refuses_what_the_engine_rejects() {
        assert!(validate(&defaults()).is_ok());
        assert!(validate(&table(r#"{"speculative_nextn": 3}"#)).is_err());
        assert!(validate(&table(r#"{"yoco_keep": 139}"#)).is_err());
        assert!(validate(&table(r#"{"yoco_keep": 141}"#)).is_err());
        assert!(validate(&table(r#"{"prefill_budget_tokens": 1000}"#)).is_err());
        assert!(validate(&table(r#"{"verify_buckets": 1}"#)).is_err());
        assert!(validate(&table(r#"{"yoco_keep": 256, "prefill_budget_tokens": 8192}"#)).is_ok());
        assert!(validate(&table(r#"{"prefix_cache_mb": 0}"#)).is_ok());
        assert!(validate(&table(r#"{"prefix_cache_mb": 40960}"#)).is_ok());
        assert!(validate(&table(r#"{"prefix_cache_mb": 65537}"#)).is_err());
        assert!(validate(&table(r#"{"prefix_cache_mb": -1}"#)).is_err());
        assert_eq!(prefix_cache_mb(&defaults()), PREFIX_CACHE_MB_DEFAULT);
        assert!(validate(&table(r#"{"persistent_jit": 1}"#)).is_err());
        assert!(validate(&table(r#"{"persistent_jit": true}"#)).is_ok());
        assert_eq!(persistent_jit(&defaults()), PERSISTENT_JIT_DEFAULT);
        // Vision: on by default, which exports the engine switch; off overrides it with 0.
        let env = |sched: &ConfigTable| engine_env(sched, true, TIER_32K).into_iter().find(|(k, _)| *k == VISION_ENV).map(|(_, v)| v);
        assert!(vision(&defaults()));
        assert_eq!(env(&defaults()).as_deref(), Some("1"));
        assert_eq!(env(&table(r#"{"vision": false}"#)).as_deref(), Some("0"));
        assert_eq!(env(&table(r#"{"vision": true}"#)).as_deref(), Some("1"));
        assert!(validate(&table(r#"{"vision": 1}"#)).is_err());
        assert!(persistent_jit(&table(r#"{"persistent_jit": true}"#)));
        assert_eq!(prefix_cache_mb(&table(r#"{"prefix_cache_mb": 0}"#)), 0);
    }

    /// The three mixed-load defaults reach the engine on, and each
    /// turns off from `[scheduler]`.
    #[test]
    fn mixed_load_defaults_are_on_and_each_turns_off() {
        let env = |sched: &ConfigTable| -> std::collections::BTreeMap<&str, String> { engine_env(sched, true, TIER_32K).into_iter().collect() };
        let on = env(&defaults());
        assert_eq!(on["DS41F_ALLOC_POOL_GEOMETRIC_MIN_MB"], "1");
        assert_eq!(on["DS41F_OSS_SHORT_PROMPT_MAX"], "2048");
        assert_eq!(on["DS41F_OSS_PRODUCER_AFTER_TAIL"], "1");
        let off = env(&table(r#"{"alloc_pool_geometric_min_mb": 64, "short_prompt_max": 0, "producer_after_tail": false}"#));
        assert_eq!(off["DS41F_ALLOC_POOL_GEOMETRIC_MIN_MB"], "64");
        assert_eq!(off["DS41F_OSS_SHORT_PROMPT_MAX"], "0");
        assert_eq!(off["DS41F_OSS_PRODUCER_AFTER_TAIL"], "0");
        // Each alone: the others keep their defaults.
        let one = env(&table(r#"{"short_prompt_max": 0}"#));
        assert_eq!((one["DS41F_OSS_SHORT_PROMPT_MAX"].as_str(), one["DS41F_OSS_PRODUCER_AFTER_TAIL"].as_str()), ("0", "1"));
        assert!(validate(&table(r#"{"alloc_pool_geometric_min_mb": 0}"#)).is_err());
        assert!(validate(&table(r#"{"alloc_pool_geometric_min_mb": 65}"#)).is_err());
        assert!(validate(&table(r#"{"short_prompt_max": 8193}"#)).is_err());
        assert!(validate(&table(r#"{"short_prompt_max": 8192, "alloc_pool_geometric_min_mb": 64}"#)).is_ok());
        assert!(validate(&table(r#"{"producer_after_tail": 1}"#)).is_err());
    }

    /// The three mixed-load refill defaults reach the engine on, and each
    /// key turns off alone.
    #[test]
    fn serving_combination_is_on_and_each_turns_off() {
        let env = |sched: &ConfigTable| -> std::collections::BTreeMap<&str, String> { engine_env(sched, true, TIER_32K).into_iter().collect() };
        let on = env(&defaults());
        assert_eq!(on["DS41F_OSS_REFILL_SLOTS"], "8");
        assert_eq!(on["DS41F_OSS_PRODUCER_SLOT_RESERVE"], "1");
        assert_eq!(on["DS41F_OSS_PREFILL_GEMM_DYNAMIC_M"], "1");
        assert!(!on.contains_key("DS41F_OSS_REFILL_OVERTAKE") && !on.contains_key("DS41F_OSS_PREFILL_INTERVAL"));
        let off = env(&table(r#"{"refill_slots": 0, "producer_slot_reserve": false, "prefill_gemm_dynamic_m": false}"#));
        assert_eq!(off["DS41F_OSS_REFILL_SLOTS"], "0");
        assert_eq!(off["DS41F_OSS_PRODUCER_SLOT_RESERVE"], "0");
        assert_eq!(off["DS41F_OSS_PREFILL_GEMM_DYNAMIC_M"], "0");
        let one = env(&table(r#"{"refill_slots": 0}"#));
        assert_eq!((one["DS41F_OSS_REFILL_SLOTS"].as_str(), one["DS41F_OSS_PRODUCER_SLOT_RESERVE"].as_str()), ("0", "1"));
        assert!(validate(&table(r#"{"refill_slots": 193}"#)).is_err());
        assert!(validate(&table(r#"{"refill_slots": 192}"#)).is_ok());
        assert!(validate(&table(r#"{"producer_slot_reserve": 1}"#)).is_err());
        assert!(validate(&table(r#"{"prefill_gemm_dynamic_m": "1"}"#)).is_err());
    }

    /// The KV arena maps a prompt's pages on its first chunk by
    /// default; `kv_arena_map_prompt = false` turns it off, alone; anything but a bool is refused.
    #[test]
    fn kv_arena_map_prompt_is_on_by_default_and_turns_off() {
        let env = |sched: &ConfigTable| -> std::collections::BTreeMap<&str, String> { engine_env(sched, true, TIER_32K).into_iter().collect() };
        assert_eq!(env(&defaults())["DS41F_KV_ARENA_MAP_PROMPT"], "1");
        let off = env(&table(r#"{"kv_arena_map_prompt": false}"#));
        assert_eq!(off["DS41F_KV_ARENA_MAP_PROMPT"], "0");
        assert_eq!(off["DS41F_OSS_PRODUCER_SLOT_RESERVE"], "1");
        assert!(validate(&table(r#"{"kv_arena_map_prompt": 1}"#)).is_err());
        assert!(validate(&table(r#"{"kv_arena_map_prompt": true}"#)).is_ok());
    }

    /// The two long-geometry keys: one full-length long request and 1 decode step per 2,048 long
    /// prompt rows by default, each settable; `long_kv_requests` is at least 1.
    #[test]
    fn long_geometry_keys_default_and_override() {
        let env = |sched: &ConfigTable| -> std::collections::BTreeMap<&str, String> { engine_env(sched, true, DEFAULT_LEN).into_iter().collect() };
        let d = env(&defaults());
        assert_eq!((d["DS41F_LONG_KV_REQUESTS"].as_str(), d["DS41F_LONG_PREFILL_INTERVAL"].as_str()), ("1", "0"));
        let set = env(&table(r#"{"long_kv_requests": 3, "long_prefill_interval": 1}"#));
        assert_eq!((set["DS41F_LONG_KV_REQUESTS"].as_str(), set["DS41F_LONG_PREFILL_INTERVAL"].as_str()), ("3", "1"));
        assert!(validate(&table(r#"{"long_kv_requests": 0}"#)).is_err());
        assert!(validate(&table(r#"{"long_kv_requests": 2}"#)).is_ok());
        assert!(validate(&table(r#"{"long_prefill_interval": -1}"#)).is_err());
        assert!(validate(&table(r#"{"long_prefill_interval": true}"#)).is_err());
        assert!(validate(&table(r#"{"long_prefill_interval": 0}"#)).is_ok());
    }

    /// Rejection sampling of sampled DSpark drafts: off by default, on when set, a boolean only,
    /// and off whenever speculation is.
    #[test]
    fn dspark_reject_sampling_defaults_on_and_follows_speculation() {
        let env = |sched: &ConfigTable, speculative: bool| -> std::collections::BTreeMap<&str, String> {
            engine_env(sched, speculative, DEFAULT_LEN).into_iter().collect()
        };
        let key = "DS41F_DSPARK_REJECT_SAMPLING";
        assert_eq!(env(&defaults(), true)[key], "1");
        assert_eq!(env(&defaults(), false)[key], "0", "no speculation, no drafts to verify");
        assert_eq!(env(&table(r#"{"dspark_reject_sampling": false}"#), true)[key], "0");
        let on = table(r#"{"dspark_reject_sampling": true}"#);
        assert!(validate(&on).is_ok());
        assert_eq!(env(&on, true)[key], "1");
        assert_eq!(env(&on, false)[key], "0", "no speculation, no drafts to verify");
        assert_eq!(env(&table(r#"{"dspark_reject_sampling": true, "speculative_nextn": 0}"#), true)[key], "0");
        assert!(validate(&table(r#"{"dspark_reject_sampling": 1}"#)).is_err());
        assert_eq!(defaults().get("dspark_reject_sampling").and_then(Value::as_bool), Some(true));
    }

    /// The long-dispatch keys: 16384-row dispatches packing the waiting long prompts and the ready
    /// tails by default, no upgrade headroom, short prompts not first; each settable alone.
    #[test]
    fn long_dispatch_keys_defaults_and_override() {
        let env = |sched: &ConfigTable| -> std::collections::BTreeMap<&str, String> { engine_env(sched, true, DEFAULT_LEN).into_iter().collect() };
        let names = ["DS41F_LONG_DISPATCH_ROWS", "DS41F_LONG_PACK", "DS41F_LONG_TAILS_PACKED", "DS41F_UPGRADE_HEADROOM",
            "DS41F_SHORT_PREFILL_FIRST"];
        let d = env(&defaults());
        assert_eq!(names.map(|n| d[n].as_str()), ["16384", "1", "1", "0", "0"]);
        let set = env(&table(r#"{"long_dispatch_rows": 0, "long_pack": false, "long_tails_packed": false, "upgrade_headroom": true, "short_prefill_first": true}"#));
        assert_eq!(names.map(|n| set[n].as_str()), ["0", "0", "0", "1", "1"]);
        assert!(validate(&table(r#"{"short_prefill_first": 1}"#)).is_err());
        for ok in [0, 2048, 8192, 16384] {
            assert!(validate(&table(&format!(r#"{{"long_dispatch_rows": {ok}}}"#))).is_ok(), "{ok}");
        }
        for bad in ["1024", "3000", "17408", "-2048", "true"] {
            assert!(validate(&table(&format!(r#"{{"long_dispatch_rows": {bad}}}"#))).is_err(), "{bad}");
        }
        assert!(validate(&table(r#"{"long_pack": 1}"#)).is_err());
        assert!(validate(&table(r#"{"upgrade_headroom": false}"#)).is_ok());
    }

    /// The engine's own rule at a worker's start, the one before `long_dispatch_rows` was
    /// adjusted here (`decode_scheduler::long_dispatch_rows_of`): with two geometries the rows are
    /// 0 or a multiple of 1024 in 2048..=16384 within the budget; one geometry never reads them.
    fn engine_starts(len: u32, budget: u64, rows: u64) -> bool {
        len <= 32_768 || rows == 0 || (rows.is_multiple_of(1024) && (2048..=16_384).contains(&rows) && rows <= budget)
    }

    /// Tier by tier, over every budget and every long dispatch: a launch the engine accepts is
    /// passed on unchanged and shows nothing in `derived`, the default follows a smaller budget to a
    /// value the engine accepts, and only a launch the engine refuses is refused, by both keys'
    /// names. The configuration check (which does not know the tier) refuses none of them.
    #[test]
    fn a_small_prefill_budget_starts_on_every_tier_it_started_on() {
        let none = |_: &str| None;
        let (mut unchanged, mut lowered, mut refused) = (0, 0, 0);
        for len in [1024, 16_384, 16_512, 32_768, 32_896, 131_072, 131_200, 1 << 20] {
            for budget in (1..=64).map(|k| k * 1024) {
                for rows in std::iter::once(0).chain((2..=16).map(|k| k * 1024)) {
                    let mut sched = defaults();
                    sched.insert("prefill_budget_tokens".into(), budget.into());
                    sched.insert("long_dispatch_rows".into(), rows.into());
                    let at = format!("len {len} budget {budget} rows {rows}");
                    assert_eq!(validate(&sched), Ok(()), "{at}");
                    match long_dispatch_rows(&sched, len, &none) {
                        None => {
                            assert!(engine_starts(len, budget, rows), "{at}");
                            unchanged += 1;
                        }
                        Some(LongDispatchRows::Lowered { rows: to, .. }) => {
                            assert!(!engine_starts(len, budget, rows) && rows == LONG_DISPATCH_ROWS_DEFAULT, "{at}");
                            assert!(engine_starts(len, budget, to), "{at}: lowered to {to}");
                            assert_eq!(to, if budget < 2048 { 0 } else { budget }, "{at}");
                            lowered += 1;
                        }
                        Some(LongDispatchRows::Refused(e)) => {
                            assert!(!engine_starts(len, budget, rows) && rows != LONG_DISPATCH_ROWS_DEFAULT, "{at}");
                            assert!(e.contains("long_dispatch_rows") && e.contains("prefill_budget_tokens") && !e.contains("DS41F_"), "{e}");
                            refused += 1;
                        }
                    }
                }
            }
        }
        // Four of the eight lengths have two geometries. Of 64 budgets, 15 are below 16384 (the
        // default lowered); the other rows (2048..=15360) are above 1 to 14 of them.
        assert_eq!((lowered, refused), (4 * 15, 4 * (1..=14).sum::<i32>()));
        assert_eq!(unchanged + lowered + refused, 8 * 64 * 16);
        assert_eq!(long_dispatch_rows(&defaults(), DEFAULT_LEN, &none), None, "the default launch is as set");
    }

    /// An exported variable wins over its key in every worker, so a launch that starts only
    /// because of one is left alone.
    #[test]
    fn exported_variables_keep_a_small_prefill_budget_as_it_was() {
        let small = table(r#"{"prefill_budget_tokens": 8192}"#);
        let explicit = table(r#"{"prefill_budget_tokens": 4096, "long_dispatch_rows": 8192}"#);
        let with = |sched: &ConfigTable, name: &'static str, value: &'static str| {
            long_dispatch_rows(sched, DEFAULT_LEN, &move |n| (n == name).then(|| value.to_string()))
        };
        for sched in [&small, &explicit] {
            assert!(with(sched, "OTHER", "1").is_some());
            for (name, value) in [("DS41F_LONG_DISPATCH_ROWS", "0"), ("DS41F_R11_PREFILL_BUDGET_TOKENS", "65536"),
                                  ("DS41F_SHORT_GEOMETRY", "0"), ("DS41F_R11_PACKED_PREFILL", "0"), ("DS41F_OSS_MAX_MODEL_LEN", "32768")] {
                assert_eq!(with(sched, name, value), None, "{name}={value}");
            }
        }
        // An exported budget below the default's rows lowers them as the key does.
        assert!(matches!(with(&defaults(), "DS41F_R11_PREFILL_BUDGET_TOKENS", "4096"), Some(LongDispatchRows::Lowered { rows: 4096, .. })));
        let shown = long_dispatch_rows(&small, DEFAULT_LEN, &|_| None).unwrap().derived();
        assert_eq!((shown["long_dispatch_rows"].as_u64(), shown["long_dispatch_rows_source"].as_str()), (Some(8192), Some("auto")));
        assert_eq!(shown["long_dispatch_rows_basis"], "the default 16384 is above prefill_budget_tokens 8192, max_model_len 1048576");
        let shown = long_dispatch_rows(&explicit, DEFAULT_LEN, &|_| None).unwrap().derived();
        assert_eq!((shown["long_dispatch_rows"].is_null(), shown["long_dispatch_rows_source"].as_str()), (true, Some("refused")));
    }

    /// The branch-point capture: on by default, off with the key.
    #[test]
    fn cache_branch_snapshot_defaults_on_and_turns_off() {
        let env = |sched: &ConfigTable| -> std::collections::BTreeMap<&str, String> { engine_env(sched, true, DEFAULT_LEN).into_iter().collect() };
        assert_eq!(env(&defaults())["DS41F_CACHE_BRANCH_SNAPSHOT"], "1");
        assert_eq!(env(&table(r#"{"cache_branch_snapshot": false}"#))["DS41F_CACHE_BRANCH_SNAPSHOT"], "0");
        assert!(validate(&table(r#"{"cache_branch_snapshot": 1}"#)).is_err());
    }

    #[cfg(feature = "hw-b200x8")]
    #[test]
    fn default_config_keys_are_known_tunables() {
        let known = defaults();
        let mut in_scheduler = false;
        for line in DEFAULT_CONFIG.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            if line.starts_with('[') {
                in_scheduler = line == "[scheduler]";
                continue;
            }
            let key = line.split('=').next().unwrap().trim();
            if in_scheduler {
                assert!(known.contains_key(key), "unknown [scheduler] key {key}");
            } else {
                assert!(["max-model-len", "max-queued-requests", "kv-host-cache-size", "shutdown-timeout"].contains(&key), "{key}");
            }
        }
    }

    /// The default context length is the profile's limit, so a default deployment runs the 1M
    /// tier and the shorter tiers are an explicit `--max-model-len`.
    #[cfg(feature = "hw-b200x8")]
    #[test]
    fn the_default_model_length_is_the_1m_tier_at_the_limit() {
        use crate::geometry::{DEFAULT_MAX_MODEL_LEN, ENGINE_MAX_MODEL_LEN};
        let value = DEFAULT_CONFIG.lines().find_map(|line| line.trim().strip_prefix("max-model-len"))
            .and_then(|rest| rest.trim().strip_prefix('='))
            .map(|v| v.trim().parse::<u32>().unwrap());
        assert_eq!(value, Some(DEFAULT_MAX_MODEL_LEN));
        assert_eq!(DEFAULT_MAX_MODEL_LEN, ENGINE_MAX_MODEL_LEN);
    }
}
